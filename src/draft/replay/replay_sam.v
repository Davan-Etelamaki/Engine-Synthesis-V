module replay

import contracts
import draft.store

pub const default_sam_window = 262144
pub const suffix_ring_ways = 16
pub const suffix_short_k = 3
pub const suffix_long_k = 8
pub const suffix_min_match = 6
pub const suffix_max_match = 128
pub const suffix_policy_buckets = 5
pub const suffix_index_max_keys = 65536
pub const suffix_index_gen_max_keys = suffix_index_max_keys / 2

pub struct ReplayConfig {
pub:
	hybrid_tokens int  = 8
	max_tokens    int  = 127
	gate_rounds   int  = 1
	relax_veto    bool = true
	skip_mtp      bool = true
	batch_cap     bool = true
	ramp_cap      bool = true
	hyst          bool = true
	anchor_chunk  bool = true
}

pub struct ReplayBandit {
pub mut:
	streak           int
	full_copy_streak int
	reject_streak    int
	width            int = 8
	cap              int = 8
	armed            bool
	replay_cap       int = 8
	replay_streak    int
	vetoes           u64
	accepts          u64
	proposals        u64
}

pub struct SuffixMatch {
pub:
	matched      int
	draft        []u32
	match_pos    int = -1
	n_tot        u32
	u_mode       f32
	u_latest     f32
	exact_counts bool = true
}

pub struct SuffixRingBucket {
pub mut:
	pos   [16]int
	head  int
	count int
}

@[inline]
fn (mut rb SuffixRingBucket) push(end_idx int) {
	rb.pos[rb.head] = end_idx
	rb.head = (rb.head + 1) & (suffix_ring_ways - 1)
	if rb.count < suffix_ring_ways {
		rb.count++
	}
}

pub struct SuffixIndex {
pub:
	ngram_len int = suffix_long_k
	min_match int = suffix_min_match
	max_match int = suffix_max_match
pub mut:
	short_table map[u64]SuffixRingBucket
	long_table  map[u64]SuffixRingBucket
	prev_short  map[u64]SuffixRingBucket
	prev_long   map[u64]SuffixRingBucket
	epoch       u64
	indexed     int
}

// 5-bucket Beta-geometric empirical survival policy keyed by match_len:
// buckets: <6, <12, <24, <48, >=48.
pub struct SuffixPolicy {
pub mut:
	alpha        [5]f64 = [f64(1.0), 3.0, 6.0, 12.0, 20.0]!
	beta         [5]f64 = [f64(3.0), 2.0, 2.0, 2.0, 2.0]!
	observations [5]u64
	min_margin   f64 = 0.03
}

pub fn new_suffix_policy() SuffixPolicy {
	return SuffixPolicy{}
}

pub fn suffix_policy_bucket(match_len int) int {
	if match_len < 6 {
		return 0
	}
	if match_len < 12 {
		return 1
	}
	if match_len < 24 {
		return 2
	}
	if match_len < 48 {
		return 3
	}
	return 4
}

pub fn (sp &SuffixPolicy) survival_prob(match_len int) f64 {
	b := suffix_policy_bucket(match_len)
	denom := sp.alpha[b] + sp.beta[b]
	if denom <= 0.0 {
		return 0.5
	}
	p := sp.alpha[b] / denom
	if p < 0.0 {
		return 0.0
	}
	if p > 0.995 {
		return 0.995
	}
	return p
}

// Expected emitted tokens (1 bonus + geometric sum of accepted draft tokens) for width k.
pub fn (sp &SuffixPolicy) expected_tokens(match_len int, k int) f64 {
	if k <= 0 {
		return 1.0
	}
	p := sp.survival_prob(match_len)
	mut sum := 1.0
	mut prod := 1.0
	for _ in 0 .. k {
		prod *= p
		sum += prod
	}
	return sum
}

// Expected throughput per base decode step: E[tok] / (1 + rc * k).
pub fn (sp &SuffixPolicy) expected_throughput(match_len int, k int, rc f64) f64 {
	eff_k := if k > 0 { k } else { 0 }
	eff_rc := if rc > 0.0 { rc } else { 0.0 }
	cost := 1.0 + eff_rc * f64(eff_k)
	return sp.expected_tokens(match_len, eff_k) / cost
}

// Selects suffix replay over neural draft only when expected throughput beats neural_tps by >= min_margin (default 3%).
pub fn (sp &SuffixPolicy) should_select_suffix(match_len int, suffix_k int, neural_tps f64, rc f64) bool {
	if suffix_k <= 0 {
		return false
	}
	suffix_tps := sp.expected_throughput(match_len, suffix_k, rc)
	margin := if sp.min_margin > 0.0 { sp.min_margin } else { 0.03 }
	return suffix_tps >= neural_tps * (1.0 + margin)
}

pub fn (mut sp SuffixPolicy) observe(match_len int, proposed int, accepted int) {
	if proposed <= 0 {
		return
	}
	b := suffix_policy_bucket(match_len)
	acc := if accepted < 0 { 0 } else if accepted > proposed { proposed } else { accepted }
	if sp.alpha[b] + sp.beta[b] > 200.0 {
		sp.alpha[b] *= 0.9
		sp.beta[b] *= 0.9
	}
	sp.alpha[b] += f64(acc)
	if acc < proposed {
		sp.beta[b] += 1.0
	}
	sp.observations[b]++
}

pub struct SamState {
pub mut:
	len          int
	link         int = -1
	last_pos     int = -1
	prev_pos     int = -1
	raw_pos      int = -1
	p1           int = -1
	n_tot        u32
	u_mode       f32
	u_latest     f32
	exact_counts bool = true
	next         map[u32]int
}

pub struct ReplaySAM {
pub:
	max_window int = default_sam_window
pub mut:
	states          []SamState
	last            int
	tokens          []u32
	ingested        int
	follow_pos      int = -1
	follow_base_pos int = -1
	follow_streak   int
	stats_dirty     bool
	dirty_steps     int
	anchor_idx      map[u64]SamAnchorBucket
	warm_sam        &ReplaySAM = unsafe { nil }
}

pub enum DraftSource {
	none
	replay
	gs_mtp_ride
	mtp
	ngram
}

pub struct RowDraftState {
pub mut:
	row_id          int
	bandit          ReplayBandit
	cfg             ReplayConfig
	gs_mtp_ride     bool = true
	gs_union        bool = true
	matched         int
	n_replay_rows   int
	total_rows      int
	replay_cap      int
	replay_streak   int
	replay_ramp_cap      bool = true
	replay_relax_veto    bool = true
	replay_batch_cap     bool = true
	replay_skip_mtp      bool = true
	suffix_policy_active bool
	sticky_relock_active bool
}

pub struct MergedDraft {
pub:
	tokens       []u32
	source       DraftSource
	used_replay  bool
	used_gs_ride bool
	used_mtp     bool
	used_ngram   bool
	target_width int
	mtp_agreed   bool = true
}

pub fn new_suffix_index(ngram_len int) SuffixIndex {
	min_m := if ngram_len > 0 && ngram_len < suffix_min_match { ngram_len } else { suffix_min_match }
	return SuffixIndex{
		ngram_len: if ngram_len > 0 { ngram_len } else { suffix_long_k }
		min_match: min_m
		max_match: suffix_max_match
		short_table: map[u64]SuffixRingBucket{}
		long_table: map[u64]SuffixRingBucket{}
	}
}

@[inline]
fn hash_slice(tokens []u32, end_idx int, k int) u64 {
	mut h := u64(0xcbf29ce484222325)
	for i := end_idx - k + 1; i <= end_idx; i++ {
		h ^= u64(tokens[i])
		h *= 0x100000001b3
	}
	return h
}

fn (mut si SuffixIndex) rotate_epoch() {
	si.prev_short = si.short_table
	si.prev_long = si.long_table
	si.short_table = map[u64]SuffixRingBucket{}
	si.long_table = map[u64]SuffixRingBucket{}
	si.epoch++
}

pub fn (mut si SuffixIndex) update(tokens []u32) {
	if tokens.len < si.indexed {
		si.short_table = map[u64]SuffixRingBucket{}
		si.long_table = map[u64]SuffixRingBucket{}
		si.prev_short = map[u64]SuffixRingBucket{}
		si.prev_long = map[u64]SuffixRingBucket{}
		si.epoch = 0
		si.indexed = 0
	}
	if tokens.len <= suffix_short_k {
		return
	}
	start := if si.indexed > suffix_short_k - 1 { si.indexed } else { suffix_short_k - 1 }
	for end_idx := start; end_idx < tokens.len - 1; end_idx++ {
		h3 := hash_slice(tokens, end_idx, suffix_short_k)
		is_new_h3 := h3 !in si.short_table
		mut need_rotate := is_new_h3 && si.short_table.len >= suffix_index_gen_max_keys
		mut h8 := u64(0)
		has_h8 := end_idx >= suffix_long_k - 1
		if has_h8 {
			h8 = hash_slice(tokens, end_idx, suffix_long_k)
			if h8 !in si.long_table && si.long_table.len >= suffix_index_gen_max_keys {
				need_rotate = true
			}
		}
		if need_rotate {
			si.rotate_epoch()
		}
		mut b3 := si.short_table[h3]
		b3.push(end_idx)
		si.short_table[h3] = b3
		if has_h8 {
			mut b8 := si.long_table[h8]
			b8.push(end_idx)
			si.long_table[h8] = b8
		}
	}
	si.indexed = tokens.len - 1
}

@[inline]
fn scan_ring_bucket(tokens []u32, rb SuffixRingBucket, min_m int, max_m int, best_m_in int, best_end_in int) (int, int) {
	n := tokens.len
	mut best_m := best_m_in
	mut best_end := best_end_in
	for step := 0; step < rb.count; step++ {
		slot := (rb.head - 1 - step + suffix_ring_ways) & (suffix_ring_ways - 1)
		prev_end := rb.pos[slot]
		if prev_end < min_m - 1 || prev_end >= n - 1 {
			continue
		}
		mut m := 0
		for m < max_m && prev_end - m >= 0 && tokens[prev_end - m] == tokens[n - 1 - m] {
			m++
		}
		if m >= min_m {
			if m > best_m || (m == best_m && prev_end > best_end) {
				best_m = m
				best_end = prev_end
			}
		}
	}
	return best_m, best_end
}

// Dual-table (3-gram + 8-gram) 16-way recency-ring suffix lookup selecting the
// longest matching span up to max_match (128), breaking ties by recency.
pub fn (mut si SuffixIndex) match_fast(tokens []u32, want int) SuffixMatch {
	n := tokens.len
	min_m := if si.min_match > 0 { si.min_match } else { suffix_min_match }
	max_m := if si.max_match > 0 { si.max_match } else { suffix_max_match }
	if n < min_m + 1 || want <= 0 {
		return SuffixMatch{}
	}
	si.update(tokens)
	mut best_m := 0
	mut best_end := -1
	if n >= suffix_long_k {
		h8 := hash_slice(tokens, n - 1, suffix_long_k)
		if rb8 := si.long_table[h8] {
			best_m, best_end = scan_ring_bucket(tokens, rb8, min_m, max_m, best_m, best_end)
		}
		if best_m < max_m {
			if rb8p := si.prev_long[h8] {
				best_m, best_end = scan_ring_bucket(tokens, rb8p, min_m, max_m, best_m, best_end)
			}
		}
	}
	if best_m < suffix_long_k && n >= suffix_short_k {
		h3 := hash_slice(tokens, n - 1, suffix_short_k)
		if rb3 := si.short_table[h3] {
			best_m, best_end = scan_ring_bucket(tokens, rb3, min_m, max_m, best_m, best_end)
		}
		if best_m < suffix_long_k {
			if rb3p := si.prev_short[h3] {
				best_m, best_end = scan_ring_bucket(tokens, rb3p, min_m, max_m, best_m, best_end)
			}
		}
	}
	if best_end < 0 {
		return SuffixMatch{}
	}
	best_start := best_end + 1
	avail := n - best_start
	if avail <= 0 {
		return SuffixMatch{}
	}
	take := if want < avail { want } else { avail }
	mut out := []u32{cap: take}
	for i := 0; i < take; i++ {
		out << tokens[best_start + i]
	}
	return SuffixMatch{
		matched: best_m
		draft: out
		match_pos: best_start
	}
}

pub fn new_replay_sam(max_window int) ReplaySAM {
	win := if max_window > 0 { max_window } else { default_sam_window }
	mut states := []SamState{cap: 1024}
	states << SamState{
		len:      0
		link:     -1
		last_pos: -1
		prev_pos: -1
		raw_pos:  -1
		p1:       -1
		next:     map[u32]int{}
	}
	return ReplaySAM{
		max_window: win
		states:     states
		last:       0
		tokens:     []u32{cap: 1024}
		anchor_idx: map[u64]SamAnchorBucket{}
		warm_sam:   unsafe { nil }
	}
}

pub fn (mut sam ReplaySAM) reset() {
	sam.states.clear()
	sam.states << SamState{
		len:      0
		link:     -1
		last_pos: -1
		prev_pos: -1
		raw_pos:  -1
		p1:       -1
		next:     map[u32]int{}
	}
	sam.last = 0
	sam.tokens.clear()
	sam.ingested = 0
	sam.follow_pos = -1
	sam.follow_base_pos = -1
	sam.follow_streak = 0
	sam.stats_dirty = false
	sam.dirty_steps = 0
	sam.anchor_idx = map[u64]SamAnchorBucket{}
	sam.warm_sam = unsafe { nil }
}

fn (mut sam ReplaySAM) link_with_pos(child int, target int, pos int) {
	sam.states[child].link = target
	if target > 0 && pos > sam.states[target].last_pos {
		if sam.states[target].last_pos >= 0 {
			sam.states[target].prev_pos = sam.states[target].last_pos
		}
		sam.states[target].last_pos = pos
	}
}

pub fn (mut sam ReplaySAM) extend(tok u32) {
	if sam.tokens.len >= sam.max_window * 2 {
		if sam.warm_sam != unsafe { nil } && sam.warm_sam.tokens.len >= sam.max_window {
			sam.swap_in_warm_sam()
		} else {
			keep := sam.tokens[sam.tokens.len - sam.max_window..].clone()
			sam.reset()
			for t in keep {
				sam.extend_raw(t)
			}
		}
	}
	sam.extend_raw(tok)
	if sam.tokens.len > sam.max_window {
		if sam.warm_sam == unsafe { nil } {
			sam.alloc_warm_sam()
		}
		sam.warm_sam.extend_raw(tok)
	}
}

fn (mut sam ReplaySAM) extend_raw(tok u32) {
	pos := sam.tokens.len
	sam.tokens << tok
	sam.ingested = sam.tokens.len
	sam.stats_dirty = true
	sam.record_anchor_positions(pos)

	cur := sam.states.len
	sam.states << SamState{
		len:      sam.states[sam.last].len + 1
		link:     0
		last_pos: pos
		prev_pos: -1
		raw_pos:  pos
		p1:       -1
		next:     map[u32]int{}
	}

	mut p := sam.last
	mut q := -1
	for p != -1 {
		if nxt := sam.states[p].next[tok] {
			q = nxt
			break
		}
		sam.states[p].next[tok] = cur
		p = sam.states[p].link
	}

	if p == -1 {
		sam.states[cur].link = 0
	} else {
		if sam.states[p].len + 1 == sam.states[q].len {
			sam.link_with_pos(cur, q, pos)
		} else {
			clone := sam.states.len
			sam.states << SamState{
				len:      sam.states[p].len + 1
				link:     sam.states[q].link
				last_pos: sam.states[q].last_pos
				prev_pos: sam.states[q].prev_pos
				raw_pos:  -1
				p1:       -1
				next:     sam.states[q].next.clone()
			}
			for p != -1 && (sam.states[p].next[tok] or { -1 }) == q {
				sam.states[p].next[tok] = clone
				p = sam.states[p].link
			}
			sam.states[q].link = clone
			sam.link_with_pos(cur, clone, pos)
		}
	}
	sam.last = cur
}

pub fn (mut sam ReplaySAM) ingest(tokens []u32) {
	if tokens.len < sam.ingested {
		sam.reset()
	}
	prev_ingested := sam.ingested
	for i := sam.ingested; i < tokens.len; i++ {
		sam.extend(tokens[i])
	}
	added := tokens.len - prev_ingested
	if added > 0 {
		sam.dirty_steps += added
	}
	if sam.stats_dirty && (sam.tokens.len <= 8192 || added > 16 || sam.dirty_steps >= 64) {
		sam.propagate_endpos_and_counts()
	}
}

pub fn (mut sam ReplaySAM) rewind_to(tokens []u32) {
	sam.reset()
	start := if tokens.len > sam.max_window { tokens.len - sam.max_window } else { 0 }
	for i := start; i < tokens.len; i++ {
		sam.extend_raw(tokens[i])
	}
	sam.propagate_endpos_and_counts()
}

// While stats_dirty is true (amortized long-context ingest), prev_end falls back
// to last_pos/prev_pos and count/confidence fields are zeroed with exact_counts=false
// so callers never observe stale statistics from prior propagation passes.
pub fn (sam &ReplaySAM) match_suffix_sam_with_pos(min_match int, want int, tile_periodic bool) (SuffixMatch, int) {
	n := sam.tokens.len
	if n < min_match + 1 || want <= 0 || sam.last <= 0 {
		return SuffixMatch{}, -1
	}
	mut s := sam.states[sam.last].link
	for s > 0 {
		if sam.states[s].len < min_match {
			return SuffixMatch{}, -1
		}
		prev_end := if !sam.stats_dirty {
			sam.states[s].p1
		} else if sam.states[s].last_pos < n - 1 && sam.states[s].last_pos >= 0 {
			sam.states[s].last_pos
		} else {
			sam.states[s].prev_pos
		}
		if prev_end >= min_match - 1 && prev_end < n - 1 {
			best_start := prev_end + 1
			avail := n - best_start
			if avail > 0 {
				st_s := sam.states[s]
				if tile_periodic && avail < want && st_s.len >= avail {
					mut out := []u32{cap: want}
					for i := 0; i < want; i++ {
						out << sam.tokens[best_start + (i % avail)]
					}
					return SuffixMatch{
						matched:      st_s.len
						draft:        out
						n_tot:        if sam.stats_dirty { u32(0) } else { st_s.n_tot }
						u_mode:       if sam.stats_dirty { f32(0.0) } else { st_s.u_mode }
						u_latest:     if sam.stats_dirty { f32(0.0) } else { st_s.u_latest }
						exact_counts: if sam.stats_dirty { false } else { st_s.exact_counts }
					}, best_start
				}
				take := if want < avail { want } else { avail }
				mut out := []u32{cap: take}
				for i := 0; i < take; i++ {
					out << sam.tokens[best_start + i]
				}
				return SuffixMatch{
					matched:      st_s.len
					draft:        out
					n_tot:        if sam.stats_dirty { u32(0) } else { st_s.n_tot }
					u_mode:       if sam.stats_dirty { f32(0.0) } else { st_s.u_mode }
					u_latest:     if sam.stats_dirty { f32(0.0) } else { st_s.u_latest }
					exact_counts: if sam.stats_dirty { false } else { st_s.exact_counts }
				}, best_start
			}
		}
		s = sam.states[s].link
	}
	return SuffixMatch{}, -1
}

// Seeds follow_pos / follow_base_pos from a suffix hit position.
pub fn (mut s ReplaySAM) seed_follow(best_start int) {
	if best_start >= 0 && best_start < s.tokens.len {
		s.follow_base_pos = best_start
		s.follow_pos = best_start
		if s.follow_streak == 0 {
			s.follow_streak = 1
		}
	}
}

// Advances sticky follow cursor strictly by accepted token count on commit.
pub fn (mut s ReplaySAM) commit_follow(accepted int) {
	if s.follow_base_pos < 0 {
		return
	}
	if accepted > 0 {
		next_pos := s.follow_base_pos + accepted
		if next_pos < s.tokens.len {
			s.follow_pos = next_pos
			s.follow_base_pos = next_pos
		} else {
			s.follow_pos = -1
			s.follow_base_pos = -1
			s.follow_streak = 0
		}
	} else {
		s.follow_pos = -1
		s.follow_base_pos = -1
		s.follow_streak = 0
	}
}

// Runs match_suffix_sam_tiled and seeds follow_pos on hit so subsequent rounds can follow.
pub fn (mut s ReplaySAM) match_suffix_sam_tiled_seeded(min_match int, want int) SuffixMatch {
	sm, best_start := s.match_suffix_sam_with_pos(min_match, want, true)
	if sm.draft.len > 0 && best_start >= 0 {
		s.seed_follow(best_start)
	}
	return sm
}

@[inline]
pub fn matches_recent_tail(tokens []u32, recent []u32, cand int, anchor_len int) bool {
	if anchor_len <= 0 || cand < anchor_len || cand >= tokens.len || recent.len < anchor_len {
		return false
	}
	r_base := recent.len - anchor_len
	t_base := cand - anchor_len
	for i := 0; i < anchor_len; i++ {
		if tokens[t_base + i] != recent[r_base + i] {
			return false
		}
	}
	return true
}

@[inline]
fn matched_backward_count(tokens []u32, recent []u32, cand int) int {
	mut m := 0
	for m < cand && m < recent.len && tokens[cand - 1 - m] == recent[recent.len - 1 - m] {
		m++
	}
	return m
}

// Sticky follow-place matching with 4-token +/-96 edit re-lock and progressive ladder burst up to max_draft.
pub fn (mut s ReplaySAM) match_sticky_follow(recent []u32, max_draft int) SuffixMatch {
	if max_draft <= 0 || recent.len == 0 || s.tokens.len == 0 {
		return SuffixMatch{}
	}
	anchor_len := if recent.len >= 4 { 4 } else { recent.len }

	// 1. Try sticky follow_pos directly, then +/-96 edit re-lock window.
	if s.follow_pos >= 0 {
		mut hit_pos := -1
		if matches_recent_tail(s.tokens, recent, s.follow_pos, anchor_len) {
			hit_pos = s.follow_pos
		} else {
			for delta := 1; delta <= 96; delta++ {
				fwd := s.follow_pos + delta
				if matches_recent_tail(s.tokens, recent, fwd, anchor_len) {
					hit_pos = fwd
					break
				}
				bwd := s.follow_pos - delta
				if matches_recent_tail(s.tokens, recent, bwd, anchor_len) {
					hit_pos = bwd
					break
				}
			}
		}
		if hit_pos >= 0 {
			s.follow_streak++
			burst := if max_draft >= 1023 {
				if s.follow_streak >= 4 {
					1023
				} else if s.follow_streak == 3 {
					511
				} else if s.follow_streak == 2 {
					255
				} else {
					63
				}
			} else if max_draft >= 511 {
				if s.follow_streak >= 3 {
					511
				} else if s.follow_streak == 2 {
					255
				} else {
					63
				}
			} else if s.follow_streak >= 4 {
				255
			} else if s.follow_streak == 3 {
				127
			} else if s.follow_streak == 2 {
				63
			} else {
				31
			}
			want := if max_draft < burst { max_draft } else { burst }
			avail := s.tokens.len - hit_pos
			take := if want < avail { want } else { avail }
			mut out := []u32{cap: take}
			for i := 0; i < take; i++ {
				out << s.tokens[hit_pos + i]
			}
			matched := matched_backward_count(s.tokens, recent, hit_pos)
			s.follow_base_pos = hit_pos
			s.follow_pos = hit_pos + take
			return SuffixMatch{
				matched: matched
				draft:   out
				match_pos: hit_pos
			}
		}
	}

	// 2. Fallback to standard suffix automaton match and seed follow_pos on hit.
	init_want := if max_draft < 63 { max_draft } else { 63 }
	sm, best_start := s.match_suffix_sam_with_pos(anchor_len, init_want, false)
	if sm.draft.len > 0 && best_start >= 0 && matches_recent_tail(s.tokens, recent, best_start, anchor_len) {
		s.follow_base_pos = best_start
		s.follow_pos = best_start + sm.draft.len
		s.follow_streak = 1
		return SuffixMatch{
			matched: sm.matched
			draft: sm.draft
			match_pos: best_start
		}
	}

	// 3. Indexed anchor-bucket fallback when `recent` was not appended to `s.tokens` (corpus-only SAM).
	fb_hits := s.lookup_anchor_candidates(recent, anchor_len, anchor_len, 1)
	if fb_hits.len > 0 {
		cand := fb_hits[0]
		avail := s.tokens.len - cand
		take := if init_want < avail { init_want } else { avail }
		mut out := []u32{cap: take}
		for i := 0; i < take; i++ {
			out << s.tokens[cand + i]
		}
		matched := matched_backward_count(s.tokens, recent, cand)
		s.follow_base_pos = cand
		s.follow_pos = cand + take
		s.follow_streak = 1
		return SuffixMatch{
			matched:   matched
			draft:     out
			match_pos: cand
		}
	}

	s.follow_pos = -1
	s.follow_base_pos = -1
	s.follow_streak = 0
	return SuffixMatch{}
}

pub fn new_replay_bandit(hybrid_tokens int) ReplayBandit {
	return ReplayBandit{
		width: hybrid_tokens
		cap: hybrid_tokens
		replay_cap: hybrid_tokens
	}
}

// Longest suffix match in history (reversed scan) returning up to `want` continuation tokens.
pub fn match_suffix(tokens []u32, min_match int, want int) SuffixMatch {
	n := tokens.len
	if n < min_match + 1 || want <= 0 {
		return SuffixMatch{}
	}
	mut best_len := 0
	mut best_start := -1
	max_scan := if min_match < 16 { min_match } else { 16 }
	// Scan backward for the most recent occurrence of the current suffix
	for pos := n - 2; pos >= min_match - 1; pos-- {
		mut m := 0
		for m < pos + 1 && m < max_scan && tokens[pos - m] == tokens[n - 1 - m] {
			m++
		}
		if m >= min_match && m > best_len {
			best_len = m
			best_start = pos + 1
			if m >= max_scan {
				break
			}
		}
	}
	if best_start < 0 {
		return SuffixMatch{}
	}
	avail := n - best_start
	if avail <= 0 {
		return SuffixMatch{}
	}
	take := if want < avail { want } else { avail }
	mut out := []u32{cap: take}
	for i := 0; i < take; i++ {
		out << tokens[best_start + i]
	}
	return SuffixMatch{
		matched: best_len
		draft: out
	}
}

@[inline]
fn next_replay_ladder_width(cur int, max_tokens int) int {
	if max_tokens < 1 {
		return 0
	}
	c := if cur < 0 { 0 } else { cur }
	m := if max_tokens > 4096 { 4096 } else { max_tokens }
	return contracts.next_replay_ladder_width(c, m)
}

pub fn (mut b ReplayBandit) reset_non_replay(hybrid_tokens int) {
	b.streak = 0
	b.full_copy_streak = 0
	b.replay_streak = 0
	b.cap = hybrid_tokens
	b.width = hybrid_tokens
	b.replay_cap = hybrid_tokens
}

pub fn (b &ReplayBandit) target_width(cfg ReplayConfig, matched int, n_replay_rows int, total_rows int) int {
	if matched < cfg.hybrid_tokens || b.reject_streak > 0 {
		return cfg.hybrid_tokens
	}
	eff_r := store.effective_replay_cap(cfg.max_tokens, cfg.hybrid_tokens, n_replay_rows, total_rows, cfg.batch_cap)
	eff_streak := if b.replay_streak > b.streak { b.replay_streak } else { b.streak }
	if eff_streak == 0 && b.proposals >= 32 && b.accepts * 4 < b.proposals {
		return cfg.hybrid_tokens
	}
	if eff_streak < cfg.gate_rounds && !(cfg.hyst && b.cap > cfg.hybrid_tokens) {
		if matched >= 16 {
			mut w0 := if 31 > cfg.hybrid_tokens { 31 } else { cfg.hybrid_tokens }
			if w0 > eff_r {
				w0 = eff_r
			}
			if w0 >= 7 && eff_r >= 7 {
				cap_r := if eff_r > 4096 { 4096 } else { eff_r }
				return contracts.snap_replay_width_to_bucket(w0, cap_r)
			}
			return w0
		}
		if matched >= 12 {
			fast_w := if matched * 2 < 31 { matched * 2 } else { 31 }
			mut w0 := if fast_w > cfg.hybrid_tokens { fast_w } else { cfg.hybrid_tokens }
			if w0 > eff_r {
				w0 = eff_r
			}
			if w0 >= 7 && eff_r >= 7 {
				cap_r := if eff_r > 4096 { 4096 } else { eff_r }
				return contracts.snap_replay_width_to_bucket(w0, cap_r)
			}
			return w0
		}
		return cfg.hybrid_tokens
	}
	bandit_cap := if b.replay_cap > 0 && b.replay_cap < b.cap { b.replay_cap } else { b.cap }
	mut w := if cfg.anchor_chunk {
		if b.full_copy_streak >= 1 && b.armed {
			bandit_cap
		} else {
			init_cap := if eff_r < 31 { eff_r } else { 31 }
			if b.armed && bandit_cap < init_cap { bandit_cap } else { init_cap }
		}
	} else if b.armed {
		bandit_cap
	} else {
		store.ramp_initial_cap(eff_r, matched, cfg.ramp_cap)
	}
	if cfg.anchor_chunk {
		match_cap := if b.full_copy_streak >= 1 && matched >= 64 { matched * 8 } else { matched * 4 }
		if w > match_cap {
			w = match_cap
		}
	} else if matched < 16 && !b.armed {
		weak_cap := cfg.hybrid_tokens * 2
		if w > weak_cap {
			w = weak_cap
		}
	}
	if w > eff_r {
		w = eff_r
	}
	if w < cfg.hybrid_tokens {
		w = cfg.hybrid_tokens
	}
	if w >= 7 && eff_r >= 7 {
		cap_r := if eff_r > 4096 { 4096 } else { eff_r }
		w = contracts.snap_replay_width_to_bucket(w, cap_r)
	}
	return w
}

pub fn (b &ReplayBandit) mtp_agrees(cfg ReplayConfig, mtp_short []u32, replay_draft []u32, matched int) bool {
	if mtp_short.len == 0 || replay_draft.len == 0 {
		return true
	}
	if matched >= 24 && b.reject_streak == 0 {
		return true
	}
	if cfg.relax_veto && b.reject_streak == 0 && (b.streak >= cfg.gate_rounds || matched >= 12) {
		return replay_draft[0] == mtp_short[0]
	}
	mut lim := if mtp_short.len < replay_draft.len { mtp_short.len } else { replay_draft.len }
	if lim > 3 {
		lim = 3
	}
	for i := 0; i < lim; i++ {
		if replay_draft[i] != mtp_short[i] {
			return false
		}
	}
	return true
}

pub fn (mut b ReplayBandit) observe(cfg ReplayConfig, proposed int, accepted int) {
	if proposed <= 0 {
		return
	}
	was_armed := b.armed
	b.armed = true
	b.proposals += u64(proposed)
	b.accepts += u64(if accepted > 0 { accepted } else { 0 })
	if accepted >= proposed {
		b.streak++
		b.full_copy_streak++
		b.reject_streak = 0
		if cfg.anchor_chunk {
			base := if !was_armed {
				proposed
			} else if b.cap > proposed {
				b.cap
			} else {
				proposed
			}
			mut next_w := next_replay_ladder_width(base, cfg.max_tokens)
			if cfg.max_tokens >= 511 && b.streak >= 1 && base >= 63 && next_w < 255 {
				next_w = 255
			}
			clamped := if next_w > cfg.hybrid_tokens { next_w } else { cfg.hybrid_tokens }
			b.cap = clamped
			b.width = clamped
		} else {
			b.width = if proposed * 2 < cfg.max_tokens { proposed * 2 } else { cfg.max_tokens }
			next_cap := b.cap * 2
			b.cap = if next_cap < cfg.max_tokens { next_cap } else { cfg.max_tokens }
			if b.cap < b.width {
				b.cap = b.width
			}
		}
	} else {
		b.streak = 0
		b.full_copy_streak = 0
		if accepted <= 0 {
			b.reject_streak++
			b.width = cfg.hybrid_tokens
			b.cap = cfg.hybrid_tokens
		} else if cfg.anchor_chunk && cfg.hyst {
			half := if proposed / 2 > cfg.hybrid_tokens { proposed / 2 } else { cfg.hybrid_tokens }
			b.width = half
			b.reject_streak = 0
			if accepted >= 16 {
				keep_w := if accepted * 2 > 63 { accepted * 2 } else { 63 }
				clamped_k := if keep_w < proposed { keep_w } else { proposed }
				b.cap = if clamped_k > cfg.hybrid_tokens { clamped_k } else { cfg.hybrid_tokens }
				b.width = b.cap
			} else if accepted < proposed / 4 {
				b.cap = half
			} else {
				b.cap = if proposed > cfg.hybrid_tokens { proposed } else { cfg.hybrid_tokens }
			}
		} else {
			b.reject_streak = 0
			half := proposed / 2
			b.width = if half > cfg.hybrid_tokens { half } else { cfg.hybrid_tokens }
			if accepted < proposed / 4 {
				b.cap = b.width
			} else {
				scaled := accepted + (accepted + 1) / 2
				clamped := if scaled < proposed { scaled } else { proposed }
				b.cap = if clamped > cfg.hybrid_tokens { clamped } else { cfg.hybrid_tokens }
			}
		}
	}
	b.replay_cap = b.cap
	b.replay_streak = b.streak
}

pub fn (mut b ReplayBandit) record_veto() {
	b.vetoes++
	b.streak = 0
	b.full_copy_streak = 0
	b.replay_streak = 0
}

// Unified draft merger: union priority replay -> GS-MTP-ride -> MTP -> ngram.
pub fn merge_drafts(mtp_tokens []u32, gs_tokens []u32, sam_tokens []u32, row_state RowDraftState) MergedDraft {
	mut cfg := row_state.cfg
	if cfg.max_tokens <= 0 {
		cfg = ReplayConfig{
			hybrid_tokens: 8
			max_tokens: 127
			gate_rounds: 1
			relax_veto: row_state.replay_relax_veto
			skip_mtp: row_state.replay_skip_mtp
			batch_cap: row_state.replay_batch_cap
			ramp_cap: row_state.replay_ramp_cap
			hyst: true
			anchor_chunk: true
		}
	}
	// 1. Replay SAM candidate
	if (row_state.matched >= cfg.hybrid_tokens || row_state.matched >= 16
		|| (row_state.sticky_relock_active && row_state.matched >= 4)) && sam_tokens.len > 0 {
		skip_allowed := row_state.matched >= cfg.hybrid_tokens && row_state.replay_skip_mtp
			&& row_state.suffix_policy_active
			&& row_state.bandit.full_copy_streak >= 1 && row_state.bandit.reject_streak == 0
		agrees := if skip_allowed {
			true
		} else {
			row_state.bandit.mtp_agrees(cfg, mtp_tokens, sam_tokens, row_state.matched)
		}
		if agrees {
			eff_matched := if row_state.sticky_relock_active && row_state.matched >= 4
				&& row_state.matched < cfg.hybrid_tokens {
				cfg.hybrid_tokens
			} else {
				row_state.matched
			}
			mut eff_bandit := row_state.bandit
			if row_state.replay_streak > eff_bandit.replay_streak {
				eff_bandit.replay_streak = row_state.replay_streak
			}
			if row_state.replay_cap > 0
				&& (eff_bandit.replay_cap <= 0 || row_state.replay_cap < eff_bandit.replay_cap) {
				eff_bandit.replay_cap = row_state.replay_cap
			}
			w := eff_bandit.target_width(cfg, eff_matched, row_state.n_replay_rows, row_state.total_rows)
			lim := if w < sam_tokens.len { w } else { sam_tokens.len }
			if row_state.gs_union && gs_tokens.len > lim && lim < w {
				// Extend tail only if gs_tokens matches the overlap prefix
				mut prefix_ok := true
				for i := 0; i < lim; i++ {
					if gs_tokens[i] != sam_tokens[i] {
						prefix_ok = false
						break
					}
				}
				if prefix_ok {
					ext := if w < gs_tokens.len { w } else { gs_tokens.len }
					return MergedDraft{
						tokens: gs_tokens[..ext].clone()
						source: .replay
						used_replay: true
						used_ngram: true
						target_width: w
						mtp_agreed: true
					}
				}
			}
			return MergedDraft{
				tokens: sam_tokens[..lim].clone()
				source: .replay
				used_replay: true
				target_width: w
				mtp_agreed: true
			}
		}
	}

	// 2. GS-MTP-ride: GS n-gram chain agrees with MTP head or extends MTP tail
	if row_state.gs_mtp_ride && gs_tokens.len > 0 && mtp_tokens.len > 0 {
		if gs_tokens[0] == mtp_tokens[0] {
			mut use_gs := false
			if gs_tokens.len > mtp_tokens.len {
				// Verify prefix agreement up to mtp_tokens.len before riding GS further
				mut agrees_all := true
				for i := 1; i < mtp_tokens.len; i++ {
					if gs_tokens[i] != mtp_tokens[i] {
						agrees_all = false
						break
					}
				}
				use_gs = agrees_all
			}
			out := if use_gs { gs_tokens.clone() } else { mtp_tokens.clone() }
			return MergedDraft{
				tokens: out
				source: .gs_mtp_ride
				used_gs_ride: true
				used_mtp: true
				used_ngram: true
				target_width: out.len
				mtp_agreed: true
			}
		}
	}

	// 3. MTP standalone (or unioned with GS continuation if gs_union)
	if mtp_tokens.len > 0 {
		if row_state.gs_union && gs_tokens.len > mtp_tokens.len {
			mut prefix_match := true
			for i in 0 .. mtp_tokens.len {
				if gs_tokens[i] != mtp_tokens[i] {
					prefix_match = false
					break
				}
			}
			if prefix_match {
				want_len := if gs_tokens.len < cfg.hybrid_tokens {
					gs_tokens.len
				} else if mtp_tokens.len > cfg.hybrid_tokens {
					mtp_tokens.len
				} else {
					cfg.hybrid_tokens
				}
				mut out := []u32{cap: want_len}
				out << mtp_tokens
				for tok in gs_tokens[mtp_tokens.len..] {
					if out.len >= cfg.hybrid_tokens {
						break
					}
					out << tok
				}
				return MergedDraft{
					tokens: out
					source: .mtp
					used_mtp: true
					used_ngram: true
					target_width: out.len
					mtp_agreed: true
				}
			}
		}
		return MergedDraft{
			tokens: mtp_tokens.clone()
			source: .mtp
			used_mtp: true
			target_width: mtp_tokens.len
			mtp_agreed: true
		}
	}

	// 4. N-gram (GSMMAP01) fallback
	if gs_tokens.len > 0 {
		return MergedDraft{
			tokens: gs_tokens.clone()
			source: .ngram
			used_ngram: true
			target_width: gs_tokens.len
			mtp_agreed: true
		}
	}

	return MergedDraft{
		tokens: []u32{}
		source: .none
		mtp_agreed: false
	}
}

pub struct EvDraftController {
pub mut:
	alpha          f64 = 0.2
	target_step_ms f64 = 10.0
	draft_step_ms  f64 = 1.0
	depth_accepts  []f64
	depth_trials   []f64
	enabled        bool
}

pub fn new_ev_draft_controller(max_depth int, enabled bool) EvDraftController {
	d := if max_depth > 0 { max_depth } else { 16 }
	return EvDraftController{
		alpha: 0.2
		target_step_ms: 6.0
		draft_step_ms: 0.4
		depth_accepts: []f64{len: d, init: 0.5}
		depth_trials: []f64{len: d, init: 1.0}
		enabled: enabled
	}
}

pub fn (mut c EvDraftController) observe_latency(target_ms f64, draft_ms f64) {
	if target_ms > 0.0 {
		c.target_step_ms = c.alpha * target_ms + (1.0 - c.alpha) * c.target_step_ms
	}
	if draft_ms > 0.0 {
		c.draft_step_ms = c.alpha * draft_ms + (1.0 - c.alpha) * c.draft_step_ms
	}
}

pub fn (mut c EvDraftController) observe_accept(proposed int, accepted int) {
	if proposed <= 0 || c.depth_trials.len == 0 {
		return
	}
	lim := if proposed < c.depth_trials.len { proposed } else { c.depth_trials.len }
	for d := 0; d < lim; d++ {
		hit := if d < accepted { 1.0 } else { 0.0 }
		c.depth_trials[d] = c.depth_trials[d] * (1.0 - c.alpha) + 1.0
		c.depth_accepts[d] = c.depth_accepts[d] * (1.0 - c.alpha) + hit
		if d >= accepted {
			break
		}
	}
}

pub fn (c &EvDraftController) cond_accept_prob(depth int) f64 {
	if depth < 0 || depth >= c.depth_trials.len || c.depth_trials[depth] <= 0.0 {
		return 0.5
	}
	p := c.depth_accepts[depth] / c.depth_trials[depth]
	if p < 0.0 {
		return 0.0
	}
	if p > 1.0 {
		return 1.0
	}
	return p
}

pub fn (c &EvDraftController) expected_accepted(k int) f64 {
	mut ev := 1.0
	mut prod := 1.0
	for i := 0; i < k; i++ {
		prod *= c.cond_accept_prob(i)
		ev += prod
	}
	return ev
}

pub fn (c &EvDraftController) step_cost(k int) f64 {
	cost := c.target_step_ms + f64(k) * c.draft_step_ms
	return if cost > 1e-6 { cost } else { 1e-6 }
}

pub fn (c &EvDraftController) optimal_width(max_w int) int {
	if max_w <= 0 {
		return 0
	}
	lim := if c.depth_trials.len > 0 && max_w > c.depth_trials.len {
		c.depth_trials.len
	} else {
		max_w
	}
	mut best_k := 1
	mut ev := c.expected_accepted(1)
	mut prod := ev - 1.0
	mut best_score := ev / c.step_cost(1)
	for k := 2; k <= lim; k++ {
		prod *= c.cond_accept_prob(k - 1)
		ev += prod
		score := ev / c.step_cost(k)
		if score > best_score {
			best_score = score
			best_k = k
		}
	}
	return best_k
}

pub struct SmartTreeController {
pub mut:
	base_verify_cost f32 = 1.0
	per_tok_cost     f32 = 0.08
	batch_penalty    f32 = 0.15
	enabled          bool
}

pub fn new_smart_tree_controller(enabled bool) SmartTreeController {
	return SmartTreeController{
		enabled: enabled
	}
}

pub fn (c &SmartTreeController) marginal_gain(depth int, batch_size int, accept_prob f32) f32 {
	if depth < 0 || accept_prob <= 0.0 {
		return -1.0
	}
	b := if batch_size > 1 { f32(batch_size - 1) } else { f32(0.0) }
	marginal_cost := c.per_tok_cost * (1.0 + c.batch_penalty * b) * (1.0 + f32(depth) * 0.05)
	norm_cost := if c.base_verify_cost > 1e-6 {
		marginal_cost / c.base_verify_cost
	} else {
		marginal_cost
	}
	return accept_prob - norm_cost
}

pub fn (c &SmartTreeController) should_expand(depth int, batch_size int, accept_prob f32) bool {
	return c.marginal_gain(depth, batch_size, accept_prob) > 0.0
}

// match_consensus finds the longest invariant continuation scaffold prefix agreed upon by >=2
// prior occurrences of the trailing anchor of `tokens`, stopping before the first varying token.
pub fn (s &ReplaySAM) match_consensus(tokens []u32, max_draft int) []u32 {
	if max_draft <= 0 || tokens.len < 2 || s.tokens.len < 4 {
		return []u32{}
	}
	max_anchor := if tokens.len < 6 { tokens.len } else { 6 }
	win_lo_base := if s.tokens.len > 2048 { s.tokens.len - 2048 } else { 0 }
	for alen := max_anchor; alen >= 2; alen-- {
		win_lo := if win_lo_base > alen { win_lo_base } else { alen }
		hits := s.lookup_anchor_candidates(tokens, alen, win_lo, 6)
		if hits.len < 2 {
			continue
		}
		mut out := []u32{cap: max_draft}
		for off := 0; off < max_draft; off++ {
			p0 := hits[0] + off
			if p0 >= s.tokens.len {
				break
			}
			tok0 := s.tokens[p0]
			mut all_agree := true
			for hi := 1; hi < hits.len; hi++ {
				pi := hits[hi] + off
				if pi >= s.tokens.len || s.tokens[pi] != tok0 {
					all_agree = false
					break
				}
			}
			if !all_agree {
				break
			}
			out << tok0
		}
		if out.len > 0 {
			return out
		}
	}
	return []u32{}
}
