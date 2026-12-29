// Scope: Flat-edge suffix tree structural and branching invariants.
// Targets: SuffixTreeDrafter longest-suffix selection, confidence threshold gating, and node cap.
// Invariants: parallel array conservation, deterministic first-inserted tie-breaks, and max_nodes ceiling.
module replay

fn test_flat_edge_suffix_tree_longest_suffix_and_branching_invariants() {
	mut st := new_suffix_tree_drafter(8, 4096)

	// Ingest sequences with overlapping suffixes and controlled branch frequencies:
	// Short suffix [20, 30] is followed by 99 three times, while longer suffix [10, 20, 30]
	// is followed by 40, 50 once. Longest-suffix match MUST prefer [10, 20, 30] -> [40, 50].
	st.ingest([u32(10), 20, 30, 40, 50])
	st.ingest([u32(77), 20, 30, 99, 100])
	st.ingest([u32(78), 20, 30, 99, 100])
	st.ingest([u32(79), 20, 30, 99, 100])

	// Flat-edge parallel array conservation invariant.
	assert st.edge_tok.len == st.edge_dst.len
	assert st.edge_tok.len == st.edge_next.len
	assert st.edge_tok.len == st.nodes.len - 1

	// Longest-suffix match for [10, 20, 30] -> [40, 50].
	long_draft := st.draft([u32(10), 20, 30], 4, 0.5)
	assert long_draft == [u32(40), 50]

	// Shorter context [20, 30] -> highest-count branch [99, 100] (3/4 = 0.75 >= 0.5).
	short_draft := st.draft([u32(20), 30], 4, 0.5)
	assert short_draft == [u32(99), 100]

	// Confidence threshold invariant: 3/4 = 0.75 < 0.80 -> must refuse to draft.
	low_conf := st.draft([u32(20), 30], 4, 0.80)
	assert low_conf.len == 0

	// Branching tie-break determinism: equal counts pick lowest child_idx (first inserted).
	mut st_tie := new_suffix_tree_drafter(6, 1024)
	st_tie.ingest([u32(1), 2, 100])
	st_tie.ingest([u32(1), 2, 200])
	assert st_tie.draft([u32(1), 2], 1, 0.4) == [u32(100)]

	// Node-cap invariant: never exceed max_nodes.
	mut st_cap := new_suffix_tree_drafter(8, 12)
	st_cap.ingest([u32(1), 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])
	assert st_cap.nodes.len <= 12
	assert st_cap.edge_tok.len == st_cap.nodes.len - 1
}

fn brute_force_max_endpos_excl(tokens []u32, target_state int, sam &ReplaySAM) int {
	n := tokens.len
	// Find a representative string ending at target_state of length states[target_state].len.
	// Compute via BFS from state 0 with exact state id match.
	mut best := -1
	for end_i := 0; end_i < n - 1; end_i++ {
		// Walk backward by suffix length up to states[target_state].len.
		mut st := 0
		max_back := sam.states[target_state].len
		start_i := if end_i + 1 >= max_back { end_i + 1 - max_back } else { 0 }
		for pos := start_i; pos <= end_i; pos++ {
			st = sam.states[st].next[tokens[pos]] or { -1 }
			if st < 0 {
				break
			}
		}
		if st == target_state && end_i > best {
			best = end_i
		}
	}
	return best
}

fn test_replay_sam_endpos_propagation_and_sabotage() {
	// Forces suffix-link depth >= 3 and state cloning: A B X A B Y C B Z A B W
	a := u32(1)
	b := u32(2)
	x := u32(10)
	y := u32(20)
	c := u32(3)
	z := u32(30)
	w := u32(40)
	seq := [a, b, x, a, b, y, c, b, z, a, b, w]
	mut sam := new_replay_sam(1024)
	sam.ingest(seq)

	// Structural bounds: |Q| <= 2t - 1 and |E| <= 3t - 4.
	assert sam.states.len <= 2 * seq.len - 1
	mut edge_cnt := 0
	for st in sam.states {
		edge_cnt += st.next.len
	}
	assert edge_cnt <= 3 * seq.len - 4

	// Exact propagated p1(u) == brute-force max(endpos_{<t-1}(u)) on EVERY state u > 0.
	mut saw_depth_ge_3 := false
	for u := 1; u < sam.states.len; u++ {
		mut d := 0
		mut cur := u
		for cur > 0 {
			cur = sam.states[cur].link
			d++
		}
		if d >= 3 {
			saw_depth_ge_3 = true
		}
		oracle_p1 := brute_force_max_endpos_excl(seq, u, &sam)
		assert sam.states[u].p1 == oracle_p1, 'state=${u} got p1=${sam.states[u].p1} oracle=${oracle_p1}'
	}
	assert saw_depth_ge_3, 'test string must exercise suffix-link depth >= 3'

	// Overwrite confidence separation: k=1 x3 then k=2 x1 -> u_mode=0.75, u_latest=0.25.
	ow := [u32(7), 8, 1, 9, 7, 8, 1, 9, 7, 8, 1, 9, 7, 8, 2, 99]
	mut sam_ow := new_replay_sam(1024)
	sam_ow.ingest(ow)
	s7 := sam_ow.states[0].next[u32(7)] or { panic('missing 7') }
	s78 := sam_ow.states[s7].next[u32(8)] or { panic('missing 7,8') }
	assert sam_ow.states[s78].n_tot == 4
	assert sam_ow.states[s78].u_mode > 0.74 && sam_ow.states[s78].u_mode < 0.76
	assert sam_ow.states[s78].u_latest > 0.24 && sam_ow.states[s78].u_latest < 0.26
	assert sam_ow.states[s78].u_latest != sam_ow.states[s78].u_mode

	// Sabotage control: unpropagated direct last_pos/prev_pos disagrees with oracle on at least one ancestor.
	mut raw_mismatch := false
	for u := 1; u < sam.states.len; u++ {
		raw_p1 := if sam.states[u].last_pos < seq.len - 1 && sam.states[u].last_pos >= 0 {
			sam.states[u].last_pos
		} else {
			sam.states[u].prev_pos
		}
		if raw_p1 != sam.states[u].p1 {
			raw_mismatch = true
			break
		}
	}
	assert raw_mismatch, 'sabotage control: raw unpropagated endpos must diverge from propagated p1'
}

fn test_replay_sam_periodic_linear_scaling() {
	// Verify periodic AB * N build scales linearly (states <= 2n-1, no quadratic blowup).
	mut seq1 := []u32{cap: 4096}
	for i := 0; i < 2048; i++ {
		seq1 << u32(1)
		seq1 << u32(2)
	}
	mut seq2 := []u32{cap: 8192}
	for i := 0; i < 4096; i++ {
		seq2 << u32(1)
		seq2 << u32(2)
	}
	mut s1 := new_replay_sam(16384)
	s1.ingest(seq1)
	mut s2 := new_replay_sam(16384)
	s2.ingest(seq2)
	ratio := f64(s2.states.len) / f64(s1.states.len)
	assert ratio <= 2.6, 'expected linear state growth <= 2.6x, got ${ratio}'
	assert s2.states.len <= 2 * seq2.len - 1
}
