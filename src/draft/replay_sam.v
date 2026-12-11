module draft

pub const default_sam_window = 262144

pub struct ReplayConfig {
pub:
	hybrid_tokens int  = 8
	max_tokens    int  = 256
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
	streak        int
	reject_streak int
	width         int = 8
	cap           int = 8
	armed         bool
	replay_cap    int = 8
	replay_streak int
	vetoes        u64
	accepts       u64
	proposals     u64
}

pub struct SuffixMatch {
pub:
	matched int
	draft   []u32
}

pub struct SuffixIndex {
pub:
	ngram_len int = 8
pub mut:
	last_pos map[u64]int
	indexed  int
}

pub struct SamState {
pub mut:
	len      int
	link     int = -1
	last_pos int = -1
	prev_pos int = -1
	next     map[u32]int
}

pub struct ReplaySAM {
pub:
	max_window int = default_sam_window
pub mut:
	states        []SamState
	last          int
	tokens        []u32
	ingested      int
	follow_pos    int = -1
	follow_streak int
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
	replay_cap      int = 8
	replay_streak   int
	replay_ramp_cap bool = true
	replay_relax_veto bool = true
	replay_batch_cap bool = true
	replay_skip_mtp bool = true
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
	return SuffixIndex{
		ngram_len: ngram_len
		last_pos: map[u64]int{}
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

pub fn (mut si SuffixIndex) update(tokens []u32) {
	k := si.ngram_len
	if tokens.len < k {
		return
	}
	mut start := if si.indexed > k - 1 { si.indexed } else { k - 1 }
	for end_idx := start; end_idx < tokens.len - 1; end_idx++ {
		h := hash_slice(tokens, end_idx, k)
		si.last_pos[h] = end_idx
	}
	si.indexed = tokens.len - 1
}

// O(1) rolling-hash suffix lookup returning up to `want` continuation tokens.
pub fn (mut si SuffixIndex) match_fast(tokens []u32, want int) SuffixMatch {
	k := si.ngram_len
	n := tokens.len
	if n < k + 1 || want <= 0 {
		return SuffixMatch{}
	}
	si.update(tokens)
	h := hash_slice(tokens, n - 1, k)
	prev_end := si.last_pos[h] or { return SuffixMatch{} }
	if prev_end >= n - 1 {
		return SuffixMatch{}
	}
	// Verify exact match of the k-gram + extend up to 16 tokens backward
	mut m := 0
	for m < 16 && prev_end - m >= 0 && tokens[prev_end - m] == tokens[n - 1 - m] {
		m++
	}
	if m < k {
		return SuffixMatch{}
	}
	best_start := prev_end + 1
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
		matched: m
		draft: out
	}
}

pub fn new_replay_sam(max_window int) ReplaySAM {
	win := if max_window > 0 { max_window } else { default_sam_window }
	mut states := []SamState{cap: 1024}
	states << SamState{
		len: 0
		link: -1
		last_pos: -1
		prev_pos: -1
		next: map[u32]int{}
	}
	return ReplaySAM{
		max_window: win
		states: states
		last: 0
		tokens: []u32{}
	}
}

pub fn (mut sam ReplaySAM) reset() {
	sam.states = [SamState{
		len: 0
		link: -1
		last_pos: -1
		prev_pos: -1
		next: map[u32]int{}
	}]
	sam.last = 0
	sam.tokens = []u32{}
	sam.ingested = 0
	sam.follow_pos = -1
	sam.follow_streak = 0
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
		keep := sam.tokens[sam.tokens.len - sam.max_window..].clone()
		sam.reset()
		for t in keep {
			sam.extend_raw(t)
		}
	}
	sam.extend_raw(tok)
}

fn (mut sam ReplaySAM) extend_raw(tok u32) {
	pos := sam.tokens.len
	sam.tokens << tok
	sam.ingested = sam.tokens.len

	cur := sam.states.len
	sam.states << SamState{
		len: sam.states[sam.last].len + 1
		link: 0
		last_pos: pos
		prev_pos: -1
		next: map[u32]int{}
	}

	mut p := sam.last
	for p != -1 && !(tok in sam.states[p].next) {
		sam.states[p].next[tok] = cur
		p = sam.states[p].link
	}

	if p == -1 {
		sam.states[cur].link = 0
	} else {
		q := sam.states[p].next[tok] or { 0 }
		if sam.states[p].len + 1 == sam.states[q].len {
			sam.link_with_pos(cur, q, pos)
		} else {
			clone := sam.states.len
			sam.states << SamState{
				len: sam.states[p].len + 1
				link: sam.states[q].link
				last_pos: sam.states[q].last_pos
				prev_pos: sam.states[q].prev_pos
				next: sam.states[q].next.clone()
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
	for i := sam.ingested; i < tokens.len; i++ {
		sam.extend(tokens[i])
	}
}

pub fn (mut sam ReplaySAM) rewind_to(tokens []u32) {
	sam.reset()
	start := if tokens.len > sam.max_window { tokens.len - sam.max_window } else { 0 }
	for i := start; i < tokens.len; i++ {
		sam.extend_raw(tokens[i])
	}
}

fn (sam &ReplaySAM) match_suffix_sam_with_pos(min_match int, want int, tile_periodic bool) (SuffixMatch, int) {
	n := sam.tokens.len
	if n < min_match + 1 || want <= 0 || sam.last <= 0 {
		return SuffixMatch{}, -1
	}
	mut s := sam.states[sam.last].link
	for s > 0 {
		if sam.states[s].len < min_match {
			return SuffixMatch{}, -1
		}
		prev_end := if sam.states[s].last_pos < n - 1 && sam.states[s].last_pos >= 0 {
			sam.states[s].last_pos
		} else {
			sam.states[s].prev_pos
		}
		if prev_end >= min_match - 1 && prev_end < n - 1 {
			best_start := prev_end + 1
			avail := n - best_start
			if avail > 0 {
				if tile_periodic && avail < want && sam.states[s].len >= avail {
					mut out := []u32{cap: want}
					for i := 0; i < want; i++ {
						out << sam.tokens[best_start + (i % avail)]
					}
					return SuffixMatch{
						matched: sam.states[s].len
						draft: out
					}, best_start
				}
				take := if want < avail { want } else { avail }
				mut out := []u32{cap: take}
				for i := 0; i < take; i++ {
					out << sam.tokens[best_start + i]
				}
				return SuffixMatch{
					matched: sam.states[s].len
					draft: out
				}, best_start
			}
		}
		s = sam.states[s].link
	}
	return SuffixMatch{}, -1
}

pub fn (sam &ReplaySAM) match_suffix_sam(min_match int, want int) SuffixMatch {
	sm, _ := sam.match_suffix_sam_with_pos(min_match, want, false)
	return sm
}

pub fn (sam &ReplaySAM) match_suffix_sam_tiled(min_match int, want int) SuffixMatch {
	sm, _ := sam.match_suffix_sam_with_pos(min_match, want, true)
	return sm
}

@[inline]
fn matches_recent_tail(tokens []u32, recent []u32, cand int, anchor_len int) bool {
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

// Sticky follow-place matching with 4-token +/-48 edit re-lock and adaptive 24/63 copy-row burst.
pub fn (mut s ReplaySAM) match_sticky_follow(recent []u32, max_draft int) SuffixMatch {
	if max_draft <= 0 || recent.len == 0 || s.tokens.len == 0 {
		return SuffixMatch{}
	}
	anchor_len := if recent.len >= 4 { 4 } else { recent.len }

	// 1. Try sticky follow_pos directly, then +/-48 edit re-lock window.
	if s.follow_pos >= 0 {
		mut hit_pos := -1
		if matches_recent_tail(s.tokens, recent, s.follow_pos, anchor_len) {
			hit_pos = s.follow_pos
		} else {
			for delta := 1; delta <= 48; delta++ {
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
			burst := if s.follow_streak >= 3 { 63 } else { 24 }
			want := if max_draft < burst { max_draft } else { burst }
			avail := s.tokens.len - hit_pos
			take := if want < avail { want } else { avail }
			mut out := []u32{cap: take}
			for i := 0; i < take; i++ {
				out << s.tokens[hit_pos + i]
			}
			matched := matched_backward_count(s.tokens, recent, hit_pos)
			s.follow_pos = hit_pos + take
			return SuffixMatch{
				matched: matched
				draft:   out
			}
		}
	}

	// 2. Fallback to standard suffix automaton match and seed follow_pos on hit.
	init_want := if max_draft < 24 { max_draft } else { 24 }
	sm, best_start := s.match_suffix_sam_with_pos(anchor_len, init_want, false)
	if sm.draft.len > 0 && best_start >= 0 && matches_recent_tail(s.tokens, recent, best_start, anchor_len) {
		s.follow_pos = best_start + sm.draft.len
		s.follow_streak = 1
		return sm
	}

	// 3. Fallback scan when `recent` was not appended to `s.tokens` (corpus-only SAM).
	for cand := s.tokens.len - 1; cand >= anchor_len; cand-- {
		if matches_recent_tail(s.tokens, recent, cand, anchor_len) {
			avail := s.tokens.len - cand
			take := if init_want < avail { init_want } else { avail }
			mut out := []u32{cap: take}
			for i := 0; i < take; i++ {
				out << s.tokens[cand + i]
			}
			matched := matched_backward_count(s.tokens, recent, cand)
			s.follow_pos = cand + take
			s.follow_streak = 1
			return SuffixMatch{
				matched: matched
				draft:   out
			}
		}
	}

	s.follow_pos = -1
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

pub fn (b &ReplayBandit) target_width(cfg ReplayConfig, matched int, n_replay_rows int, total_rows int) int {
	if matched < cfg.hybrid_tokens || b.reject_streak > 0 {
		return cfg.hybrid_tokens
	}
	if b.streak < cfg.gate_rounds && !(cfg.hyst && b.cap > cfg.hybrid_tokens) {
		return cfg.hybrid_tokens
	}
	eff_r := effective_replay_cap(cfg.max_tokens, cfg.hybrid_tokens, n_replay_rows, total_rows, cfg.batch_cap)
	mut w := if cfg.anchor_chunk {
		if b.armed {
			b.cap
		} else {
			eff_r
		}
	} else if b.armed {
		b.cap
	} else {
		ramp_initial_cap(eff_r, matched, cfg.ramp_cap)
	}
	if !cfg.anchor_chunk && matched < 16 && !b.armed {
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
	return w
}

pub fn (b &ReplayBandit) mtp_agrees(cfg ReplayConfig, mtp_short []u32, replay_draft []u32, matched int) bool {
	if mtp_short.len == 0 || replay_draft.len == 0 {
		return true
	}
	if cfg.relax_veto && (b.streak >= cfg.gate_rounds || matched >= 16) {
		return replay_draft[0] == mtp_short[0]
	}
	lim := if mtp_short.len < replay_draft.len { mtp_short.len } else { replay_draft.len }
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
		b.reject_streak = 0
		if cfg.anchor_chunk {
			if !was_armed {
				b.cap = cfg.max_tokens
				b.width = cfg.max_tokens
			} else {
				c4 := b.cap * 4
				p2 := proposed * 2
				next_cap := if c4 > p2 { c4 } else { p2 }
				b.cap = if next_cap < cfg.max_tokens { next_cap } else { cfg.max_tokens }
				w2 := if p2 > cfg.hybrid_tokens { p2 } else { cfg.hybrid_tokens }
				b.width = if w2 < cfg.max_tokens { w2 } else { cfg.max_tokens }
			}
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
		if cfg.anchor_chunk && cfg.hyst {
			half := if proposed / 2 > cfg.hybrid_tokens { proposed / 2 } else { cfg.hybrid_tokens }
			b.width = half
			if accepted <= 0 {
				if b.cap > cfg.hybrid_tokens && proposed > cfg.hybrid_tokens {
					b.cap = half
					if b.cap <= cfg.hybrid_tokens {
						b.reject_streak++
					} else {
						b.reject_streak = 0
					}
				} else {
					b.reject_streak++
					b.cap = cfg.hybrid_tokens
					b.width = cfg.hybrid_tokens
				}
			} else if accepted < proposed / 4 {
				b.reject_streak = 0
				b.cap = half
			} else {
				b.reject_streak = 0
				b.cap = if proposed > cfg.hybrid_tokens { proposed } else { cfg.hybrid_tokens }
			}
		} else if accepted <= 0 {
			b.reject_streak++
			b.width = cfg.hybrid_tokens
			b.cap = cfg.hybrid_tokens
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
	b.replay_streak = 0
}

// Unified draft merger: union priority replay -> GS-MTP-ride -> MTP -> ngram.
pub fn merge_drafts(mtp_tokens []u32, gs_tokens []u32, sam_tokens []u32, row_state RowDraftState) MergedDraft {
	mut cfg := row_state.cfg
	if cfg.max_tokens <= 0 {
		cfg = ReplayConfig{
			hybrid_tokens: 8
			max_tokens: 256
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
	if (row_state.matched >= cfg.hybrid_tokens || row_state.matched >= 16) && sam_tokens.len > 0 {
		agrees := if row_state.bandit.reject_streak > 0 && mtp_tokens.len > 0 {
			sam_tokens[0] == mtp_tokens[0]
		} else if row_state.matched >= 16
			|| (row_state.replay_skip_mtp && (row_state.bandit.streak >= cfg.gate_rounds
				|| (cfg.hyst && row_state.bandit.cap > cfg.hybrid_tokens))) {
			true
		} else {
			row_state.bandit.mtp_agrees(cfg, mtp_tokens, sam_tokens, row_state.matched)
		}
		if agrees {
			w := row_state.bandit.target_width(cfg, row_state.matched, row_state.n_replay_rows, row_state.total_rows)
			lim := if w < sam_tokens.len { w } else { sam_tokens.len }
			mut out := sam_tokens[..lim].clone()
			if row_state.gs_union && gs_tokens.len > out.len && out.len < w {
				// Extend tail only if gs_tokens matches the overlap prefix
				mut prefix_ok := true
				for i := 0; i < out.len; i++ {
					if gs_tokens[i] != out[i] {
						prefix_ok = false
						break
					}
				}
				if prefix_ok {
					ext := if w < gs_tokens.len { w } else { gs_tokens.len }
					out = gs_tokens[..ext].clone()
					return MergedDraft{
						tokens: out
						source: .replay
						used_replay: true
						used_ngram: true
						target_width: w
						mtp_agreed: true
					}
				}
			}
			return MergedDraft{
				tokens: out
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
			mut out := mtp_tokens.clone()
			if gs_tokens.len > out.len {
				// Verify prefix agreement up to mtp_tokens.len before riding GS further
				mut agrees_all := true
				for i := 0; i < mtp_tokens.len; i++ {
					if gs_tokens[i] != mtp_tokens[i] {
						agrees_all = false
						break
					}
				}
				if agrees_all {
					out = gs_tokens.clone()
				}
			}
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
		if row_state.gs_union && gs_tokens.len > 0 {
			mut out := mtp_tokens.clone()
			for tok in gs_tokens {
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
	mut best_score := c.expected_accepted(1) / c.step_cost(1)
	for k := 2; k <= lim; k++ {
		score := c.expected_accepted(k) / c.step_cost(k)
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
