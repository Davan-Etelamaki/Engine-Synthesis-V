module loader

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
	mut cmap := if prev_tok in p.markov_counts {
		unsafe { p.markov_counts[prev_tok].clone() }
	} else {
		map[u32]u32{}
	}
	if next_tok !in cmap && cmap.len >= markov_max_succ_per_key {
		mut min_tok := u32(0)
		mut min_cnt := u32(0xffffffff)
		mut found := false
		for tok, cnt in cmap {
			if !found || cnt < min_cnt {
				min_tok = tok
				min_cnt = cnt
				found = true
			}
		}
		if found {
			cmap.delete(min_tok)
		}
	}
	cmap[next_tok] = (cmap[next_tok] or { u32(0) }) + 1
	p.markov_counts[prev_tok] = cmap.clone()

	// Recompute top-4 highest-frequency successors
	mut pairs := []MarkovPair{cap: cmap.len}
	for tok, cnt in cmap {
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
	return p.markov_top[prev_tok] or { []u32{} }
}
