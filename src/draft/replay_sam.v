module draft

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
	streak int
	width  int = 8
	cap    int = 8
	armed  bool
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

pub fn new_replay_bandit(hybrid_tokens int) ReplayBandit {
	return ReplayBandit{
		width: hybrid_tokens
		cap: hybrid_tokens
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
}
