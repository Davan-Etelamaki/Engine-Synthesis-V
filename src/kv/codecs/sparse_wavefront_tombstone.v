module codecs

import math

pub const wavefront_default_coherence_tau = f64(0.65)
pub const wavefront_entropy_scale = f64(2.2)
pub const wavefront_entropy_min_budget = 40
pub const rpa_far_field_log_scale = f64(0.25)

// compute_entropy_adaptive_kv_budget returns clamp(ceil(2.2 * exp(entropy)), 40, kb_cap),
// capping the lower bound at kb_cap when kb_cap < 40 and rejecting non-finite/negative entropy.
pub fn compute_entropy_adaptive_kv_budget(entropy f64, kb_cap int) !int {
	if kb_cap <= 0 {
		return error('compute_entropy_adaptive_kv_budget: kb_cap must be > 0, got ${kb_cap}')
	}
	if math.is_nan(entropy) || math.is_inf(entropy, 0) || entropy < 0.0 {
		return error('compute_entropy_adaptive_kv_budget: invalid entropy ${entropy}')
	}
	min_b := if kb_cap < wavefront_entropy_min_budget { kb_cap } else { wavefront_entropy_min_budget }
	sat_h := math.log(f64(kb_cap) / wavefront_entropy_scale)
	if entropy >= sat_h {
		return kb_cap
	}
	raw := int(math.ceil(wavefront_entropy_scale * math.exp(entropy)))
	if raw < min_b {
		return min_b
	}
	if raw > kb_cap {
		return kb_cap
	}
	return raw
}

// damped_rpa_far_field_bias returns 0.25 * ln(cnt_tok) for far-field multipole summaries.
pub fn damped_rpa_far_field_bias(cnt_tok int) !f64 {
	if cnt_tok <= 0 {
		return error('damped_rpa_far_field_bias: cnt_tok must be > 0, got ${cnt_tok}')
	}
	return rpa_far_field_log_scale * math.log(f64(cnt_tok))
}

// compute_far_field_attn_score adds the damped RPA far-field bias to a finite base attention score.
pub fn compute_far_field_attn_score(dot_score f64, cnt_tok int) !f64 {
	if math.is_nan(dot_score) || math.is_inf(dot_score, 0) {
		return error('compute_far_field_attn_score: non-finite dot_score')
	}
	return dot_score + damped_rpa_far_field_bias(cnt_tok)!
}

// ClusterExclusionMask is a dynamically sized per-head leaf-cluster exclusion bitmask.
pub struct ClusterExclusionMask {
pub:
	num_clusters int
mut:
	words []u64
}

pub fn new_cluster_exclusion_mask(num_clusters int) !ClusterExclusionMask {
	if num_clusters <= 0 {
		return error('new_cluster_exclusion_mask: num_clusters must be > 0, got ${num_clusters}')
	}
	n_words := int((u64(num_clusters) + u64(63)) / u64(64))
	return ClusterExclusionMask{
		num_clusters: num_clusters
		words:        []u64{len: n_words}
	}
}

pub fn (mut m ClusterExclusionMask) exclude(cluster_id int) ! {
	if cluster_id < 0 || cluster_id >= m.num_clusters {
		return error('ClusterExclusionMask.exclude: cluster_id ${cluster_id} out of range [0, ${m.num_clusters})')
	}
	m.words[cluster_id >> 6] |= u64(1) << u64(cluster_id & 63)
}

pub fn (mut m ClusterExclusionMask) include(cluster_id int) ! {
	if cluster_id < 0 || cluster_id >= m.num_clusters {
		return error('ClusterExclusionMask.include: cluster_id ${cluster_id} out of range [0, ${m.num_clusters})')
	}
	m.words[cluster_id >> 6] &= ~(u64(1) << u64(cluster_id & 63))
}

pub fn (m &ClusterExclusionMask) is_excluded(cluster_id int) bool {
	if cluster_id < 0 || cluster_id >= m.num_clusters {
		return false
	}
	return (m.words[cluster_id >> 6] & (u64(1) << u64(cluster_id & 63))) != 0
}

fn cosine_sim_f64_checked(a []f32, b []f32) !f64 {
	if a.len == 0 || a.len != b.len {
		return error('cosine_sim_f64_checked: mismatched or empty key dims (${a.len} vs ${b.len})')
	}
	mut dot := f64(0.0)
	mut na := f64(0.0)
	mut nb := f64(0.0)
	for i := 0; i < a.len; i++ {
		av := f64(a[i])
		bv := f64(b[i])
		if math.is_nan(av) || math.is_inf(av, 0) || math.is_nan(bv) || math.is_inf(bv, 0) {
			return error('cosine_sim_f64_checked: non-finite key component at dim ${i}')
		}
		dot += av * bv
		na += av * av
		nb += bv * bv
	}
	if na == 0.0 || nb == 0.0 {
		return 0.0
	}
	return dot / (math.sqrt(na) * math.sqrt(nb))
}

struct WavefrontCursor {
mut:
	cur    int
	dir    int
	active bool
}

pub struct WavefrontExpansionResult {
pub:
	selected_blocks []int
	boundary_stops  int
	excluded_skips  int
}

// expand_coherence_wavefront performs deterministic round-robin expansion from seed_blocks
// across contiguous semantic blocks while cosine similarity >= coherence_tau (default 0.65),
// skipping blocks whose leaf cluster is excluded in excluded.
pub fn expand_coherence_wavefront(block_keys [][]f32, seed_blocks []int, budget int, coherence_tau f64, excluded &ClusterExclusionMask, block_clusters []int) !WavefrontExpansionResult {
	if budget < 0 {
		return error('expand_coherence_wavefront: negative budget ${budget}')
	}
	if math.is_nan(coherence_tau) || math.is_inf(coherence_tau, 0)
		|| coherence_tau < -1.0 || coherence_tau > 1.0 {
		return error('expand_coherence_wavefront: invalid coherence_tau ${coherence_tau}')
	}
	if block_keys.len == 0 || budget == 0 || seed_blocks.len == 0 {
		return WavefrontExpansionResult{}
	}
	dim := block_keys[0].len
	if dim == 0 {
		return error('expand_coherence_wavefront: empty block key vector')
	}
	if block_clusters.len > 0 && block_clusters.len != block_keys.len {
		return error('expand_coherence_wavefront: block_clusters len ${block_clusters.len} != block_keys len ${block_keys.len}')
	}
	for i, k in block_keys {
		if k.len != dim {
			return error('expand_coherence_wavefront: block key dim mismatch at ${i}')
		}
	}
	mut seen := []bool{len: block_keys.len}
	mut selected := []int{cap: budget}
	mut frontiers := []WavefrontCursor{cap: seed_blocks.len * 2}
	mut excluded_skips := 0
	for s in seed_blocks {
		if s < 0 || s >= block_keys.len {
			return error('expand_coherence_wavefront: seed block ${s} out of range [0, ${block_keys.len})')
		}
		if excluded != unsafe { nil } && block_clusters.len > 0 && excluded.is_excluded(block_clusters[s]) {
			excluded_skips++
			continue
		}
		if seen[s] {
			continue
		}
		seen[s] = true
		if selected.len < budget {
			selected << s
			frontiers << WavefrontCursor{
				cur:    s
				dir:    -1
				active: true
			}
			frontiers << WavefrontCursor{
				cur:    s
				dir:    1
				active: true
			}
		}
		if selected.len >= budget {
			break
		}
	}
	mut boundary_stops := 0
	mut progress := true
	for selected.len < budget && progress {
		progress = false
		for i := 0; i < frontiers.len && selected.len < budget; i++ {
			if !frontiers[i].active {
				continue
			}
			next_idx := frontiers[i].cur + frontiers[i].dir
			if next_idx < 0 || next_idx >= block_keys.len || seen[next_idx] {
				frontiers[i].active = false
				continue
			}
			if excluded != unsafe { nil } && block_clusters.len > 0
				&& excluded.is_excluded(block_clusters[next_idx]) {
				frontiers[i].active = false
				excluded_skips++
				continue
			}
			sim := cosine_sim_f64_checked(block_keys[frontiers[i].cur], block_keys[next_idx])!
			if sim < coherence_tau {
				frontiers[i].active = false
				boundary_stops++
				continue
			}
			seen[next_idx] = true
			selected << next_idx
			frontiers[i].cur = next_idx
			progress = true
		}
	}
	return WavefrontExpansionResult{
		selected_blocks: selected
		boundary_stops:  boundary_stops
		excluded_skips:  excluded_skips
	}
}

pub enum TombstoneTier {
	live
	spilled
}

pub struct ThinkTombstone {
pub:
	start_pos int
	end_pos   int
	tier      TombstoneTier
}

// ThinkTombstoneLedger tracks closed </think> erasure intervals across both live
// and spilled KV tiers and computes hole-free Survival-Time RoPE positions from birth_id.
pub struct ThinkTombstoneLedger {
pub mut:
	open_start            int = -1
	open_depth            int
	spans                 []ThinkTombstone
	live_erased_tokens    i64
	spilled_erased_tokens i64
}

pub fn new_think_tombstone_ledger() ThinkTombstoneLedger {
	return ThinkTombstoneLedger{
		open_start: -1
		spans:      []ThinkTombstone{}
	}
}

pub fn (l &ThinkTombstoneLedger) is_tombstoned(birth_id int) bool {
	if birth_id < 0 {
		return false
	}
	for sp in l.spans {
		if birth_id >= sp.start_pos && birth_id < sp.end_pos {
			return true
		}
	}
	return false
}

pub fn (mut l ThinkTombstoneLedger) mark_think_open(pos int) ! {
	if pos < 0 {
		return error('ThinkTombstoneLedger.mark_think_open: negative pos ${pos}')
	}
	if l.is_tombstoned(pos) {
		return error('ThinkTombstoneLedger.mark_think_open: pos ${pos} lies inside existing tombstone')
	}
	if l.open_depth == 0 {
		l.open_start = pos
	}
	l.open_depth++
}

// record_tombstone_span inserts a sorted non-overlapping half-open [start_pos, end_pos) tombstone.
pub fn (mut l ThinkTombstoneLedger) record_tombstone_span(start_pos int, end_pos int, tier TombstoneTier) ! {
	if start_pos < 0 || end_pos <= start_pos {
		return error('ThinkTombstoneLedger.record_tombstone_span: invalid span [${start_pos}, ${end_pos})')
	}
	mut insert_at := l.spans.len
	for i, sp in l.spans {
		if start_pos < sp.end_pos && end_pos > sp.start_pos {
			return error('ThinkTombstoneLedger.record_tombstone_span: [${start_pos}, ${end_pos}) overlaps [${sp.start_pos}, ${sp.end_pos})')
		}
		if end_pos <= sp.start_pos && insert_at == l.spans.len {
			insert_at = i
		}
	}
	l.spans.insert(insert_at, ThinkTombstone{
		start_pos: start_pos
		end_pos:   end_pos
		tier:      tier
	})
	span_len := i64(end_pos - start_pos)
	match tier {
		.live { l.live_erased_tokens += span_len }
		.spilled { l.spilled_erased_tokens += span_len }
	}
}

// mark_think_close closes a matching <think> block and records [open_start, pos) as tombstoned.
// Unmatched closes return false without mutating the ledger.
pub fn (mut l ThinkTombstoneLedger) mark_think_close(pos int, tier TombstoneTier) !bool {
	if l.open_depth == 0 {
		return false
	}
	if pos <= l.open_start {
		return error('ThinkTombstoneLedger.mark_think_close: close pos ${pos} <= open_start ${l.open_start}')
	}
	l.open_depth--
	if l.open_depth > 0 {
		return false
	}
	start := l.open_start
	l.open_start = -1
	l.record_tombstone_span(start, pos, tier)!
	return true
}

// spill_live_tombstones transitions all live tombstones ending at or before cutoff_pos to spilled.
pub fn (mut l ThinkTombstoneLedger) spill_live_tombstones(cutoff_pos int) int {
	mut moved := 0
	for i := 0; i < l.spans.len; i++ {
		if l.spans[i].tier == .live && l.spans[i].end_pos <= cutoff_pos {
			span_len := i64(l.spans[i].end_pos - l.spans[i].start_pos)
			l.spans[i] = ThinkTombstone{
				start_pos: l.spans[i].start_pos
				end_pos:   l.spans[i].end_pos
				tier:      .spilled
			}
			l.live_erased_tokens -= span_len
			l.spilled_erased_tokens += span_len
			moved++
		}
	}
	return moved
}

// survival_rope_position maps a surviving token's immutable birth_id onto a hole-free
// Survival-Time RoPE coordinate by subtracting all live and spilled erased tokens strictly before it.
pub fn (l &ThinkTombstoneLedger) survival_rope_position(birth_id int) !int {
	if birth_id < 0 {
		return error('ThinkTombstoneLedger.survival_rope_position: negative birth_id ${birth_id}')
	}
	mut erased_before := i64(0)
	for sp in l.spans {
		if birth_id >= sp.start_pos && birth_id < sp.end_pos {
			return error('ThinkTombstoneLedger.survival_rope_position: birth_id ${birth_id} is tombstoned in [${sp.start_pos}, ${sp.end_pos})')
		}
		if sp.end_pos <= birth_id {
			erased_before += i64(sp.end_pos - sp.start_pos)
		}
	}
	return int(i64(birth_id) - erased_before)
}

pub const novelty_reservoir_default_cap = 512

// NoveltyReservoir maintains a bounded pool (default 512) of diverse past keys
// for sparse attention recall, preferring keys with low cosine similarity to
// existing entries and evicting the most redundant entry once at capacity.
pub struct NoveltyReservoir {
pub:
	cap int
	dim int
pub mut:
	keys [][]f32
	ids  []int
}

pub fn new_novelty_reservoir(cap int, dim int) !NoveltyReservoir {
	eff_cap := if cap > 0 { cap } else { novelty_reservoir_default_cap }
	if dim <= 0 {
		return error('new_novelty_reservoir: dim must be > 0, got ${dim}')
	}
	return NoveltyReservoir{
		cap:  eff_cap
		dim:  dim
		keys: [][]f32{cap: eff_cap}
		ids:  []int{cap: eff_cap}
	}
}

pub fn (mut r NoveltyReservoir) consider_key(id int, key []f32, min_novelty_dist f64) !bool {
	if key.len != r.dim {
		return error('NoveltyReservoir.consider_key: dim ${key.len} != ${r.dim}')
	}
	if math.is_nan(min_novelty_dist) || math.is_inf(min_novelty_dist, 0)
		|| min_novelty_dist < 0.0 || min_novelty_dist > 2.0 {
		return error('NoveltyReservoir.consider_key: invalid min_novelty_dist ${min_novelty_dist}')
	}
	for i, v in key {
		if math.is_nan(f64(v)) || math.is_inf(f64(v), 0) {
			return error('NoveltyReservoir.consider_key: non-finite key at dim ${i}')
		}
	}
	if r.keys.len < r.cap {
		r.keys << key.clone()
		r.ids << id
		return true
	}
	mut max_sim := f64(-2.0)
	mut worst_idx := 0
	for i := 0; i < r.keys.len; i++ {
		sim := cosine_sim_f64_checked(key, r.keys[i])!
		if sim > max_sim {
			max_sim = sim
			worst_idx = i
		}
	}
	novelty_dist := 1.0 - max_sim
	if novelty_dist < min_novelty_dist {
		return false
	}
	r.keys[worst_idx] = key.clone()
	r.ids[worst_idx] = id
	return true
}
