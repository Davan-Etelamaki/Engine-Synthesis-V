module main

struct AcMatch {
	pat_idx int
	start   int
	end     int
}

struct AhoCorasick {
	next             []int
	out_head         []int
	out_pat          []int
	out_next         []int
	pat_lens         []int
	case_insensitive bool
}

@[inline]
fn ac_norm(b u8, ci bool) u8 {
	if ci && b >= `A` && b <= `Z` {
		return b + 32
	}
	return b
}

fn new_aho_corasick(patterns []string, case_insensitive bool) AhoCorasick {
	mut next := []int{len: 256, init: -1}
	mut out_head := []int{len: 1, init: -1}
	mut out_pat := []int{}
	mut out_next := []int{}
	mut pat_lens := []int{cap: patterns.len}
	mut n_states := 1

	for p_idx, pat in patterns {
		pat_lens << pat.len
		if pat.len == 0 {
			continue
		}
		mut state := 0
		for j := 0; j < pat.len; j++ {
			ch := int(ac_norm(pat[j], case_insensitive))
			idx := state * 256 + ch
			mut nxt := next[idx]
			if nxt == -1 {
				nxt = n_states
				n_states++
				next[idx] = nxt
				for _ in 0 .. 256 {
					next << -1
				}
				out_head << -1
			}
			state = nxt
		}
		node_idx := out_pat.len
		out_pat << p_idx
		out_next << out_head[state]
		out_head[state] = node_idx
	}

	// Build failure links + complete DFA transition table via BFS.
	mut fail := []int{len: n_states, init: 0}
	mut queue := []int{cap: n_states}

	for c := 0; c < 256; c++ {
		nxt := next[c]
		if nxt != -1 {
			fail[nxt] = 0
			queue << nxt
		} else {
			next[c] = 0
		}
	}

	mut qh := 0
	for qh < queue.len {
		u := queue[qh]
		qh++
		fu := fail[u]
		// Merge dictionary suffix outputs from fail[u] into u.
		mut f_out := out_head[fu]
		for f_out != -1 {
			node_idx := out_pat.len
			out_pat << out_pat[f_out]
			out_next << out_head[u]
			out_head[u] = node_idx
			f_out = out_next[f_out]
		}
		u_base := u * 256
		fu_base := fu * 256
		for c := 0; c < 256; c++ {
			v := next[u_base + c]
			if v != -1 {
				fail[v] = next[fu_base + c]
				queue << v
			} else {
				next[u_base + c] = next[fu_base + c]
			}
		}
	}

	return AhoCorasick{
		next:             next
		out_head:         out_head
		out_pat:          out_pat
		out_next:         out_next
		pat_lens:         pat_lens
		case_insensitive: case_insensitive
	}
}

fn (ac &AhoCorasick) find_all(data []u8) []AcMatch {
	mut hits := []AcMatch{}
	mut state := 0
	ci := ac.case_insensitive
	n := data.len
	for i := 0; i < n; i++ {
		ch := int(ac_norm(data[i], ci))
		state = ac.next[state * 256 + ch]
		mut o := ac.out_head[state]
		for o != -1 {
			p := ac.out_pat[o]
			plen := ac.pat_lens[p]
			hits << AcMatch{
				pat_idx: p
				start:   i + 1 - plen
				end:     i + 1
			}
			o = ac.out_next[o]
		}
	}
	return hits
}
