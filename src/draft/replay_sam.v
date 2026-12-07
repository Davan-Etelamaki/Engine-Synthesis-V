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
	hyst          bool
}

pub struct ReplayBandit {
pub mut:
	streak        int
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
	states   []SamState
	last     int
	tokens   []u32
	ingested int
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
	mut out := []u32{cap: want}
	for i := 0; i < want; i++ {
		out << tokens[best_start + (i % avail)]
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

pub fn (sam &ReplaySAM) match_suffix_sam(min_match int, want int) SuffixMatch {
	n := sam.tokens.len
	if n < min_match + 1 || want <= 0 || sam.last <= 0 {
		return SuffixMatch{}
	}
	mut s := sam.states[sam.last].link
	for s > 0 {
		if sam.states[s].len < min_match {
			return SuffixMatch{}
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
				mut out := []u32{cap: want}
				for i := 0; i < want; i++ {
					out << sam.tokens[best_start + (i % avail)]
				}
				return SuffixMatch{
					matched: sam.states[s].len
					draft: out
				}
			}
		}
		s = sam.states[s].link
	}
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
	mut out := []u32{cap: want}
	for i := 0; i < want; i++ {
		out << tokens[best_start + (i % avail)]
	}
	return SuffixMatch{
		matched: best_len
		draft: out
	}
}

pub fn (b &ReplayBandit) target_width(cfg ReplayConfig, matched int, n_replay_rows int, total_rows int) int {
	if matched < cfg.hybrid_tokens {
		return cfg.hybrid_tokens
	}
	if b.streak < cfg.gate_rounds && !(cfg.hyst && b.cap > cfg.hybrid_tokens) {
		return cfg.hybrid_tokens
	}
	eff_r := effective_replay_cap(cfg.max_tokens, cfg.hybrid_tokens, n_replay_rows, total_rows, cfg.batch_cap)
	mut w := if b.armed {
		b.cap
	} else {
		ramp_initial_cap(eff_r, matched, cfg.ramp_cap)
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
	b.armed = true
	b.proposals += u64(if proposed > 0 { proposed } else { 0 })
	b.accepts += u64(if accepted > 0 { accepted } else { 0 })
	if accepted >= proposed {
		b.streak++
		b.width = if proposed * 2 < cfg.max_tokens { proposed * 2 } else { cfg.max_tokens }
		next_cap := b.cap * 4
		b.cap = if next_cap < cfg.max_tokens { next_cap } else { cfg.max_tokens }
		if b.cap < b.width {
			b.cap = b.width
		}
	} else {
		b.streak = 0
		half := proposed / 2
		b.width = if half > cfg.hybrid_tokens { half } else { cfg.hybrid_tokens }
		if accepted < proposed / 4 {
			b.cap = b.width
		} else {
			b.cap = if proposed > cfg.hybrid_tokens { proposed } else { cfg.hybrid_tokens }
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
		}
	}
	// 1. Replay SAM candidate
	if row_state.matched >= cfg.hybrid_tokens && sam_tokens.len > 0 {
		agrees := if row_state.replay_skip_mtp && row_state.bandit.streak >= cfg.gate_rounds {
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
