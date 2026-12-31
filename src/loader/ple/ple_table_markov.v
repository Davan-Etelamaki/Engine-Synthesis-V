module ple

struct MarkovPair {
	cnt u32
	tok u32
}

const markov_max_keys = 4096
const markov_max_succ_per_key = 64

pub fn (mut p PleTable) update_markov(prev_tok u32, next_tok u32) {
	if !p.markov_active {
		return
	}
	if p.state_mu != unsafe { nil } {
		p.state_mu.lock()
		defer {
			p.state_mu.unlock()
		}
	}
	if prev_tok !in p.markov_counts && p.markov_counts.len >= markov_max_keys {
		// Evict one existing key deterministically to cap memory usage.
		for k, _ in p.markov_counts {
			p.markov_counts.delete(k)
			p.markov_top.delete(k)
			break
		}
	}
	if prev_tok !in p.markov_counts {
		p.markov_counts[prev_tok] = map[u32]u32{}
	}
	if next_tok !in p.markov_counts[prev_tok]
		&& p.markov_counts[prev_tok].len >= markov_max_succ_per_key {
		mut min_tok := u32(0)
		mut min_cnt := u32(0xffffffff)
		mut found := false
		for tok, cnt in p.markov_counts[prev_tok] {
			if !found || cnt < min_cnt || (cnt == min_cnt && tok < min_tok) {
				min_tok = tok
				min_cnt = cnt
				found = true
			}
		}
		if found {
			p.markov_counts[prev_tok].delete(min_tok)
		}
	}
	cur_cnt := p.markov_counts[prev_tok][next_tok] or { u32(0) }
	p.markov_counts[prev_tok][next_tok] = if cur_cnt < u32(0xffffffff) {
		cur_cnt + 1
	} else {
		cur_cnt
	}

	// Recompute top-4 highest-frequency successors
	mut pairs := []MarkovPair{cap: p.markov_counts[prev_tok].len}
	for tok, cnt in p.markov_counts[prev_tok] {
		pairs << MarkovPair{
			cnt: cnt
			tok: tok
		}
	}
	pairs.sort_with_compare(fn (a &MarkovPair, b &MarkovPair) int {
		if a.cnt > b.cnt {
			return -1
		}
		if a.cnt < b.cnt {
			return 1
		}
		if a.tok < b.tok {
			return -1
		}
		if a.tok > b.tok {
			return 1
		}
		return 0
	})
	limit := if pairs.len < 4 { pairs.len } else { 4 }
	mut top := []u32{cap: limit}
	for i := 0; i < limit; i++ {
		top << pairs[i].tok
	}
	p.markov_top[prev_tok] = top
}

pub fn (p &PleTable) predict_top4(prev_tok u32) []u32 {
	if p.state_mu != unsafe { nil } {
		p.state_mu.lock()
		defer {
			p.state_mu.unlock()
		}
	}
	top := p.markov_top[prev_tok] or { return []u32{} }
	return top.clone()
}
