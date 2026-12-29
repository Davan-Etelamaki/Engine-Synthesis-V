module replay

import draft.store
import math

// D6-05: Single-block GDN speculative replay ring (conv-window & prefix-cache migration)
// & embedded 32K + dynamic 16K context draft shortlist with 4-stage multi-CTA radix Top-K 1024.

pub const gdn_conv_width = 4
pub const default_shortlist_static_cap = 32768
pub const default_shortlist_dynamic_cap = 16384
pub const default_radix_topk = 1024

pub struct GdnReplaySlot {
pub mut:
	seq_pos     int = -1
	token_id    u32
	state_epoch u64
	conv_window [4]f32
	valid       bool
	migrated    bool
}

pub struct GdnReplayRing {
pub:
	capacity int // power of 2
pub mut:
	slots         []GdnReplaySlot
	committed_pos int = -1
	head_pos      int = -1
	epoch         u64 = 1
	conv_state    [4]f32
	rollbacks     u64
	migrations    u64
}

pub fn new_gdn_replay_ring(capacity int) GdnReplayRing {
	cap := store.next_pow2_cap(if capacity >= 8 { capacity } else { 64 })
	return GdnReplayRing{
		capacity: cap
		slots:    []GdnReplaySlot{len: cap}
	}
}

@[inline]
fn (r &GdnReplayRing) slot_index(seq_pos int) int {
	return seq_pos & (r.capacity - 1)
}

// push_spec_step records a speculative GDN step and shifts the 4-tap conv window.
// Guards against arbitrary seq_pos jumps so stale r.conv_state is never carried across discontinuities.
pub fn (mut r GdnReplayRing) push_spec_step(seq_pos int, token_id u32, conv_sample f32) bool {
	if seq_pos < 0 {
		return false
	}
	if r.head_pos >= 0 && seq_pos != r.head_pos + 1 {
		// Non-contiguous jump: try restoring exact predecessor conv_state from ring,
		// otherwise reject stale history by clearing the ring and resetting conv_state.
		mut restored := false
		if seq_pos > 0 {
			prev_pos := seq_pos - 1
			pidx := r.slot_index(prev_pos)
			prev := r.slots[pidx]
			if prev.valid && prev.seq_pos == prev_pos && prev.state_epoch == r.epoch {
				r.conv_state = prev.conv_window
				restored = true
			}
		}
		if !restored {
			for i := 0; i < r.slots.len; i++ {
				r.slots[i].valid = false
			}
			r.conv_state = [4]f32{}
			r.committed_pos = -1
		}
	}
	// Shift 4-tap conv window left and insert new sample at tail.
	mut next_win := [4]f32{}
	next_win[0] = r.conv_state[1]
	next_win[1] = r.conv_state[2]
	next_win[2] = r.conv_state[3]
	next_win[3] = conv_sample
	r.conv_state = next_win

	idx := r.slot_index(seq_pos)
	r.slots[idx] = GdnReplaySlot{
		seq_pos:     seq_pos
		token_id:    token_id
		state_epoch: r.epoch
		conv_window: next_win
		valid:       true
		migrated:    false
	}
	r.head_pos = seq_pos
	return true
}

// commit_up_to advances the committed watermark after target verification.
pub fn (mut r GdnReplayRing) commit_up_to(accepted_pos int) bool {
	if accepted_pos < r.committed_pos || accepted_pos > r.head_pos {
		return false
	}
	idx := r.slot_index(accepted_pos)
	s := r.slots[idx]
	if !s.valid || s.seq_pos != accepted_pos || s.state_epoch != r.epoch {
		return false
	}
	r.committed_pos = accepted_pos
	return true
}

// rollback_to restores the exact conv_window and head_pos at `accepted_pos`,
// invalidating all speculative slots strictly beyond `accepted_pos`.
pub fn (mut r GdnReplayRing) rollback_to(accepted_pos int) bool {
	if accepted_pos < -1 || accepted_pos > r.head_pos {
		return false
	}
	if accepted_pos == -1 {
		for i := 0; i < r.slots.len; i++ {
			r.slots[i].valid = false
		}
		r.conv_state = [4]f32{}
		r.head_pos = -1
		r.committed_pos = -1
		r.rollbacks++
		return true
	}
	idx := r.slot_index(accepted_pos)
	target := r.slots[idx]
	if !target.valid || target.seq_pos != accepted_pos || target.state_epoch != r.epoch {
		return false
	}
	// Invalidate speculative tail slots (accepted_pos + 1 .. head_pos),
	// capped at a full ring scan to prevent unbounded loops after large seq_pos jumps.
	span := r.head_pos - accepted_pos
	if span >= r.capacity {
		for i := 0; i < r.slots.len; i++ {
			if r.slots[i].state_epoch == r.epoch && r.slots[i].seq_pos > accepted_pos {
				r.slots[i].valid = false
			}
		}
	} else {
		for p := accepted_pos + 1; p <= r.head_pos; p++ {
			pidx := r.slot_index(p)
			if r.slots[pidx].seq_pos == p && r.slots[pidx].state_epoch == r.epoch {
				r.slots[pidx].valid = false
			}
		}
	}
	r.conv_state = target.conv_window
	r.head_pos = accepted_pos
	if r.committed_pos > accepted_pos {
		r.committed_pos = accepted_pos
	}
	r.rollbacks++
	return true
}

// migrate_prefix_cache rebases ring slots when a prefix-cache hit shifts the prefix boundary.
// Entries overlapping the retained tail `[old_prefix_len - retain_len .. old_prefix_len)`
// are remapped to `[new_prefix_len - retain_len .. new_prefix_len)` under `new_epoch`,
// preserving conv-window continuity while invalidating stale entries.
pub fn (mut r GdnReplayRing) migrate_prefix_cache(old_prefix_len int, new_prefix_len int, new_epoch u64) int {
	if old_prefix_len < 0 || new_prefix_len < 0 || new_epoch <= r.epoch {
		return 0
	}
	delta := new_prefix_len - old_prefix_len
	mut snapshot := []GdnReplaySlot{cap: r.capacity}
	for s in r.slots {
		if s.valid && s.state_epoch == r.epoch && s.seq_pos >= 0 && s.seq_pos <= r.head_pos {
			new_pos := s.seq_pos + delta
			if new_pos >= 0 {
				snapshot << GdnReplaySlot{
					seq_pos:     new_pos
					token_id:    s.token_id
					state_epoch: new_epoch
					conv_window: s.conv_window
					valid:       true
					migrated:    true
				}
			}
		}
	}
	// Clear ring before writing migrated slots to avoid aliasing collisions.
	for i := 0; i < r.slots.len; i++ {
		r.slots[i] = GdnReplaySlot{}
	}
	mut migrated_cnt := 0
	mut max_pos := -1
	r.conv_state = [4]f32{}
	for s in snapshot {
		idx := r.slot_index(s.seq_pos)
		r.slots[idx] = s
		migrated_cnt++
		if s.seq_pos > max_pos {
			max_pos = s.seq_pos
			r.conv_state = s.conv_window
		}
	}
	r.epoch = new_epoch
	r.head_pos = max_pos
	if r.committed_pos >= 0 {
		nc := r.committed_pos + delta
		r.committed_pos = if nc >= 0 && nc <= max_pos { nc } else { max_pos }
	}
	r.migrations++
	return migrated_cnt
}

// DynamicDraftShortlist: embedded 32K static base + dynamic 16K context shortlist.
// Maintains strict bijection full_id <-> short_id; static base entries are never evicted.
pub struct DynamicDraftShortlist {
pub:
	static_cap  int = default_shortlist_static_cap
	dynamic_cap int = default_shortlist_dynamic_cap
pub mut:
	static_ids  []u32
	dynamic_ids []u32
	full_to_idx map[u32]int
	dyn_cursor  int
	evictions   u64
}

pub fn new_dynamic_draft_shortlist(static_base []u32, static_cap int, dynamic_cap int) DynamicDraftShortlist {
	sc := if static_cap > 0 { static_cap } else { default_shortlist_static_cap }
	dc := if dynamic_cap > 0 { dynamic_cap } else { default_shortlist_dynamic_cap }
	mut s_ids := []u32{cap: if static_base.len < sc { static_base.len } else { sc }}
	mut f2i := map[u32]int{}
	for tok in static_base {
		if s_ids.len >= sc {
			break
		}
		if tok in f2i {
			continue
		}
		f2i[tok] = s_ids.len
		s_ids << tok
	}
	return DynamicDraftShortlist{
		static_cap:  sc
		dynamic_cap: dc
		static_ids:  s_ids
		dynamic_ids: []u32{cap: dc}
		full_to_idx: f2i
	}
}

pub fn (s &DynamicDraftShortlist) len() int {
	return s.static_ids.len + s.dynamic_ids.len
}

pub fn (s &DynamicDraftShortlist) contains(full_id u32) bool {
	return full_id in s.full_to_idx
}

pub fn (s &DynamicDraftShortlist) to_short_id(full_id u32) int {
	return s.full_to_idx[full_id] or { -1 }
}

pub fn (s &DynamicDraftShortlist) to_full_id(short_id int) ?u32 {
	if short_id < 0 {
		return none
	}
	if short_id < s.static_ids.len {
		return s.static_ids[short_id]
	}
	didx := short_id - s.static_ids.len
	if didx >= 0 && didx < s.dynamic_ids.len {
		return s.dynamic_ids[didx]
	}
	return none
}

// ingest_context_tokens inserts unseen context tokens into the dynamic 16K region,
// using ring eviction within the dynamic region while never evicting static base IDs.
pub fn (mut s DynamicDraftShortlist) ingest_context_tokens(tokens []u32) int {
	if s.dynamic_cap > 0 && s.dynamic_ids.len > s.dynamic_cap {
		s.dynamic_ids.trim(s.dynamic_cap)
	}
	mut added := 0
	for tok in tokens {
		if s.contains(tok) {
			continue
		}
		if s.dynamic_ids.len < s.dynamic_cap {
			short_idx := s.static_ids.len + s.dynamic_ids.len
			s.dynamic_ids << tok
			s.full_to_idx[tok] = short_idx
			added++
		} else if s.dynamic_cap > 0 {
			evict_slot := s.dyn_cursor % s.dynamic_cap
			old_tok := s.dynamic_ids[evict_slot]
			s.full_to_idx.delete(old_tok)
			s.dynamic_ids[evict_slot] = tok
			s.full_to_idx[tok] = s.static_ids.len + evict_slot
			s.dyn_cursor = (evict_slot + 1) % s.dynamic_cap
			s.evictions++
			added++
		}
	}
	return added
}

pub struct ScoredToken {
pub:
	id    u32
	score f32
}

// f32_to_sortable_u32 maps IEEE-754 f32 to an order-preserving u32 key.
// NaN values are mapped to 0 so they sort below all finite/-inf numbers.
@[inline]
pub fn f32_to_sortable_u32(v f32) u32 {
	if math.is_nan(f64(v)) {
		return u32(0)
	}
	bits := math.f32_bits(v)
	if (bits & 0x80000000) != 0 {
		return ~bits
	}
	return bits ^ 0x80000000
}

// radix_topk_1024_4stage performs an exact 4-stage multi-CTA radix Top-K selection:
//   Stage 1: Partition input across `num_ctas` CTAs; per-CTA 256-bin 8-bit MSB radix histogram.
//   Stage 2: Cross-CTA prefix reduction to locate threshold bucket and exact `rem` count.
//   Stage 3: Per-CTA compaction of strictly-greater elements + pivot-bucket candidates.
//   Stage 4: Final deterministic sort (score desc, id asc) over compacted candidates -> exact top-K.
pub fn radix_topk_1024_4stage(scores []f32, ids []u32, k int, num_ctas int) []ScoredToken {
	n := if scores.len < ids.len { scores.len } else { ids.len }
	if n == 0 || k <= 0 {
		return []ScoredToken{}
	}
	target_k := if k < n { k } else { n }
	ctas := if num_ctas > 0 {
		if num_ctas < n { num_ctas } else { n }
	} else {
		1
	}

	// Precompute sortable keys once.
	mut keys := []u32{len: n}
	for i := 0; i < n; i++ {
		keys[i] = f32_to_sortable_u32(scores[i])
	}

	// Stage 1: Per-CTA 8-bit MSB histogram (256 buckets).
	mut cta_hists := [][]int{len: ctas, init: []int{len: 256}}
	chunk := (n + ctas - 1) / ctas
	for c := 0; c < ctas; c++ {
		lo := c * chunk
		hi := if lo + chunk < n { lo + chunk } else { n }
		for i := lo; i < hi; i++ {
			b := int(keys[i] >> 24)
			cta_hists[c][b]++
		}
	}

	// Stage 2: Cross-CTA reduction from bucket 255 down to 0 to find threshold bucket.
	mut global_hist := []int{len: 256}
	for c := 0; c < ctas; c++ {
		for b := 0; b < 256; b++ {
			global_hist[b] += cta_hists[c][b]
		}
	}
	mut accum := 0
	mut pivot_bucket := 0
	for b := 255; b >= 0; b-- {
		if accum + global_hist[b] >= target_k {
			pivot_bucket = b
			break
		}
		accum += global_hist[b]
	}

	// Stage 3: Per-CTA compaction of elements with bucket > pivot_bucket and bucket == pivot_bucket.
	mut gt_items := []ScoredToken{cap: target_k}
	mut eq_items := []ScoredToken{cap: global_hist[pivot_bucket]}
	for c := 0; c < ctas; c++ {
		lo := c * chunk
		hi := if lo + chunk < n { lo + chunk } else { n }
		for i := lo; i < hi; i++ {
			b := int(keys[i] >> 24)
			if b > pivot_bucket {
				gt_items << ScoredToken{
					id:    ids[i]
					score: scores[i]
				}
			} else if b == pivot_bucket {
				eq_items << ScoredToken{
					id:    ids[i]
					score: scores[i]
				}
			}
		}
	}

	// Stage 4: Final deterministic merge/sort of compacted candidates (score desc, id asc).
	mut merged := []ScoredToken{cap: gt_items.len + eq_items.len}
	merged << gt_items
	merged << eq_items
	merged.sort_with_compare(fn (a &ScoredToken, b &ScoredToken) int {
		ka := f32_to_sortable_u32(a.score)
		kb := f32_to_sortable_u32(b.score)
		if ka > kb {
			return -1
		}
		if ka < kb {
			return 1
		}
		if a.id < b.id {
			return -1
		}
		if a.id > b.id {
			return 1
		}
		return 0
	})
	if merged.len > target_k {
		return merged[..target_k].clone()
	}
	return merged
}
