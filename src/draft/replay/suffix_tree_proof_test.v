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

struct SamOracleStats {
	p1           int
	n_tot        u32
	u_mode       f32
	u_latest     f32
	exact_counts bool
}

fn naive_substring_stats_for_state(tokens []u32, target_state int, sam &ReplaySAM) SamOracleStats {
	n := tokens.len
	// Collect a representative substring for target_state by matching exact state id.
	mut rep := []u32{}
	target_len := sam.states[target_state].len
	for end_i := target_len - 1; end_i < n; end_i++ {
		mut st := 0
		start_i := end_i + 1 - target_len
		for pos := start_i; pos <= end_i; pos++ {
			st = sam.states[st].next[tokens[pos]] or { -1 }
			if st < 0 {
				break
			}
		}
		if st == target_state {
			rep = tokens[start_i..end_i + 1].clone()
			break
		}
	}
	assert rep.len == target_len, 'failed to find representative substring for state ${target_state}'
	// Independent brute-force scan over raw tokens (does not touch SAM links or raw_pos).
	mut p1 := -1
	mut tot := u32(0)
	mut counts := map[u32]u32{}
	for end_i := target_len - 1; end_i < n - 1; end_i++ {
		start_i := end_i + 1 - target_len
		mut eq := true
		for k := 0; k < target_len; k++ {
			if tokens[start_i + k] != rep[k] {
				eq = false
				break
			}
		}
		if eq {
			if end_i > p1 {
				p1 = end_i
			}
			tot++
			nxt := tokens[end_i + 1]
			counts[nxt] = (counts[nxt] or { u32(0) }) + 1
		}
	}
	mut max_c := u32(0)
	for _, c in counts {
		if c > max_c {
			max_c = c
		}
	}
	mut latest_c := u32(0)
	if p1 >= 0 && p1 + 1 < n {
		latest_c = counts[tokens[p1 + 1]] or { u32(0) }
	}
	return SamOracleStats{
		p1:           p1
		n_tot:        tot
		u_mode:       if tot > 0 { f32(max_c) / f32(tot) } else { f32(0.0) }
		u_latest:     if tot > 0 { f32(latest_c) / f32(tot) } else { f32(0.0) }
		exact_counts: counts.len <= sam_hh_cap
	}
}

fn test_replay_sam_zero_map_propagate_oracle_and_overflow() {
	// Multi-branch repeating and non-repeating sequences across alphabet sizes.
	mut seed := u64(0x243f6a8885a308d3)
	for trial := 0; trial < 8; trial++ {
		alpha := u32(if trial % 2 == 0 { 3 } else { 5 })
		mut seq := []u32{cap: 96}
		for i := 0; i < 96; i++ {
			seed = seed * 6364136223846793005 + 1442695040888963407
			if i >= 12 && i % 16 < 5 {
				seq << seq[i - 12]
			} else {
				seq << u32((seed >> 33) % u64(alpha)) + 1
			}
		}
		mut sam := new_replay_sam(1024)
		sam.ingest(seq)
		assert !sam.stats_dirty
		assert sam.dirty_steps == 0
		for u := 1; u < sam.states.len; u++ {
			oracle := naive_substring_stats_for_state(seq, u, &sam)
			st := sam.states[u]
			assert st.p1 == oracle.p1, 'trial=${trial} u=${u} p1=${st.p1} oracle=${oracle.p1}'
			assert st.n_tot == oracle.n_tot, 'trial=${trial} u=${u} n_tot=${st.n_tot} oracle=${oracle.n_tot}'
			assert st.exact_counts == oracle.exact_counts, 'trial=${trial} u=${u} exact=${st.exact_counts} oracle=${oracle.exact_counts}'
			if oracle.exact_counts {
				assert st.u_mode == oracle.u_mode, 'trial=${trial} u=${u} u_mode=${st.u_mode} oracle=${oracle.u_mode}'
				assert st.u_latest == oracle.u_latest, 'trial=${trial} u=${u} u_latest=${st.u_latest} oracle=${oracle.u_latest}'
			}
		}
	}

	// Overflow test: > 16 distinct following tokens directly AND via pool-to-pool merge.
	mut ov := []u32{cap: 160}
	for i := 0; i < 10; i++ {
		ov << [u32(1), 2, u32(10 + i), 999]
	}
	for i := 0; i < 10; i++ {
		ov << [u32(3), 2, u32(30 + i), 999]
	}
	// Repeat an overlapping follower across both sub-buckets so existing-key bump runs on merge.
	ov << [u32(1), 2, u32(10), 999, 3, 2, u32(10), 999]
	// Direct single-state overflow (> 16 distinct followers for [100, 101]).
	for i := 0; i < 18; i++ {
		ov << [u32(100), 101, u32(200 + i), 888]
	}
	// Exact sibling state [200, 201] -> [5, 6] must stay exact_counts == true.
	ov << [u32(500), 501, 5, 777, 500, 501, 6, 777]
	mut sam_ov := new_replay_sam(4096)
	sam_ov.ingest(ov)

	s1 := sam_ov.states[0].next[u32(1)] or { panic('missing 1') }
	s12 := sam_ov.states[s1].next[u32(2)] or { panic('missing 1,2') }
	s3 := sam_ov.states[0].next[u32(3)] or { panic('missing 3') }
	s32 := sam_ov.states[s3].next[u32(2)] or { panic('missing 3,2') }
	s2 := sam_ov.states[0].next[u32(2)] or { panic('missing 2') }
	s100 := sam_ov.states[0].next[u32(100)] or { panic('missing 100') }
	s100101 := sam_ov.states[s100].next[u32(101)] or { panic('missing 100,101') }
	s500 := sam_ov.states[0].next[u32(500)] or { panic('missing 500') }
	s500501 := sam_ov.states[s500].next[u32(501)] or { panic('missing 500,501') }

	assert sam_ov.states[s12].exact_counts && sam_ov.states[s12].n_tot == 11
	assert sam_ov.states[s32].exact_counts && sam_ov.states[s32].n_tot == 11
	assert !sam_ov.states[s2].exact_counts && sam_ov.states[s2].n_tot == 22
	assert !sam_ov.states[s100101].exact_counts && sam_ov.states[s100101].n_tot == 18
	assert sam_ov.states[s500501].exact_counts && sam_ov.states[s500501].n_tot == 2
	assert sam_ov.states[s500501].u_mode == f32(0.5)
	assert sam_ov.states[s500501].u_latest == f32(0.5)

	// Verify every state of sam_ov matches brute-force p1, n_tot, and exact_counts.
	for u in [s12, s32, s2, s100101, s500501] {
		oracle := naive_substring_stats_for_state(ov, u, &sam_ov)
		st := sam_ov.states[u]
		assert st.p1 == oracle.p1
		assert st.n_tot == oracle.n_tot
		assert st.exact_counts == oracle.exact_counts
		if oracle.exact_counts {
			assert st.u_mode == oracle.u_mode
			assert st.u_latest == oracle.u_latest
		}
	}
}

fn test_sam_anchor_bucket_ring_wrap_and_max_keys_cap() {
	// Ring wrap-around: > 16 occurrences of [7, 8, 9] keep newest 16 newest-first.
	mut seq := []u32{cap: 120}
	mut expected_positions := []int{cap: 25}
	for i := 0; i < 25; i++ {
		seq << [u32(7), 8, 9]
		expected_positions << seq.len
		seq << u32(100 + i)
	}
	mut sam := new_replay_sam(1024)
	sam.ingest(seq)
	got := sam.lookup_anchor_candidates([u32(7), 8, 9], 3, 3, 20)
	assert got.len == sam_anchor_bucket_cap
	for i := 0; i < sam_anchor_bucket_cap; i++ {
		exp_pos := expected_positions[expected_positions.len - 1 - i]
		assert got[i] == exp_pos, 'idx=${i} got=${got[i]} exp=${exp_pos}'
	}

	// Key cap: attempting > sam_anchor_max_keys distinct keys stays <= sam_anchor_max_keys.
	mut sam_cap := new_replay_sam(1024)
	// First record a known anchor key before filling capacity.
	sam_cap.tokens = [u32(1), 2, 3, 4]
	sam_cap.record_anchor_positions(3)
	existing_key := hash_anchor_key([u32(1), 2, 3], 3, 3)
	total_pos := 24000
	for p := 4; p < total_pos; p++ {
		sam_cap.tokens << u32(p + 10)
		sam_cap.record_anchor_positions(p)
	}
	assert sam_cap.anchor_idx.len == sam_anchor_max_keys, 'got len=${sam_cap.anchor_idx.len}'
	// Existing key must still accept ring updates even when anchor_idx is at capacity.
	prev_bucket := sam_cap.anchor_idx[existing_key] or { panic('existing key evicted') }
	assert prev_bucket.len == 1
	sam_cap.tokens << [u32(1), 2, 3]
	new_pos := sam_cap.tokens.len
	sam_cap.tokens << u32(99)
	sam_cap.record_anchor_positions(new_pos)
	assert sam_cap.anchor_idx.len == sam_anchor_max_keys
	upd_bucket := sam_cap.anchor_idx[existing_key] or { panic('existing key lost') }
	assert upd_bucket.len == 2
	hits := sam_cap.lookup_anchor_candidates([u32(1), 2, 3], 3, 3, 4)
	assert hits.len == 2 && hits[0] == new_pos && hits[1] == 3
}

fn test_replay_sam_ingest_amortization_long_context() {
	mut sam := new_replay_sam(16384)
	mut seq := []u32{cap: 8300}
	for i := 0; i < 8192; i++ {
		seq << u32(i % 13)
	}
	// At tokens.len == 8192, propagation runs immediately.
	sam.ingest(seq)
	assert !sam.stats_dirty
	assert sam.dirty_steps == 0

	// Past 8192 tokens, single-token ingest defers propagation until dirty_steps >= 64.
	for step := 1; step < 64; step++ {
		seq << u32(seq.len % 13)
		sam.ingest(seq)
		assert sam.stats_dirty, 'expected stats_dirty=true at dirty_steps=${step}'
		assert sam.dirty_steps == step, 'expected dirty_steps=${step}, got ${sam.dirty_steps}'
		if step == 1 {
			sm_dirty, pos_dirty := sam.match_suffix_sam_with_pos(3, 8, false)
			assert pos_dirty >= 0 && sm_dirty.draft.len > 0
			assert !sm_dirty.exact_counts && sm_dirty.n_tot == 0
			assert sm_dirty.u_mode == f32(0.0) && sm_dirty.u_latest == f32(0.0)
			sm_dt, pos_dt := sam.match_suffix_sam_with_pos(3, 16384, true)
			assert pos_dt >= 0 && sm_dt.draft.len == 16384
			assert !sm_dt.exact_counts && sm_dt.n_tot == 0
			assert sm_dt.u_mode == f32(0.0) && sm_dt.u_latest == f32(0.0)
		}
	}
	seq << u32(seq.len % 13)
	sam.ingest(seq)
	assert !sam.stats_dirty, 'expected stats_dirty=false at dirty_steps=64'
	assert sam.dirty_steps == 0
	sm_clean, pos_clean := sam.match_suffix_sam_with_pos(3, 8, false)
	assert pos_clean >= 0 && sm_clean.draft.len > 0
	assert sm_clean.exact_counts && sm_clean.n_tot > 0 && sm_clean.u_mode > f32(0.0)
	sm_ct, pos_ct := sam.match_suffix_sam_with_pos(3, 16384, true)
	assert pos_ct >= 0 && sm_ct.draft.len == 16384
	assert sm_ct.exact_counts && sm_ct.n_tot > 0 && sm_ct.u_mode > f32(0.0)

	// Batch append (> 16 tokens) past 8192 flushes immediately.
	seq << u32(99)
	sam.ingest(seq)
	assert sam.stats_dirty && sam.dirty_steps == 1
	for j := 0; j < 17; j++ {
		seq << u32(200 + j)
	}
	sam.ingest(seq)
	assert !sam.stats_dirty
	assert sam.dirty_steps == 0

	// reset() and swap_in_warm_sam() clear dirty_steps.
	seq << u32(77)
	sam.ingest(seq)
	assert sam.dirty_steps == 1
	sam.alloc_warm_sam()
	sam.swap_in_warm_sam()
	assert sam.dirty_steps == 0
	assert sam.stats_dirty
	sam.dirty_steps = 5
	sam.reset()
	assert sam.dirty_steps == 0
	assert !sam.stats_dirty
}

fn test_dual_hash_suffix_index_tokens_bounded_at_max() {
	mut idx := DualHashSuffixIndex{}
	chunk := []u32{len: 2048, init: u32(index + 1)}
	for _ in 0 .. 24 {
		idx.ingest(chunk)
		assert idx.tokens.len <= suffix_dh_max_tokens, 'DualHashSuffixIndex.tokens exceeded cap: ${idx.tokens.len} > ${suffix_dh_max_tokens}'
	}
	assert idx.tokens.len > 0 && idx.tokens.len <= suffix_dh_max_tokens
	// Post-trim probe_bucket lookup & sentinel-boundary checks (disjoint token ranges).
	mut trim_idx := DualHashSuffixIndex{}
	evicted_head := [u32(90001), 90002, 90003, 90004, 90005, 90006, 90007, 90008, 90009, 90010]
	trim_idx.ingest(evicted_head)
	filler := []u32{len: suffix_dh_max_tokens - 20, init: u32(index + 100)}
	trim_idx.ingest(filler)
	tail_a := [u32(70001), 70002, 70003, 70004, 70005, 70006, 70007, 70008, 70009, 70010]
	tail_b := [u32(80001), 80002, 80003, 80004, 80005, 80006, 80007, 80008, 80009, 80010]
	trim_idx.ingest(tail_a)
	trim_idx.ingest(tail_b)
	assert trim_idx.tokens.len <= suffix_dh_max_tokens
	assert trim_idx.probe_bucket(evicted_head[..8], 8, 4, 0.5).len == 0, 'evicted head must not remain probeable after trim'
	assert trim_idx.probe_bucket(tail_a[..8], 8, 4, 0.5) == [u32(70009), 70010], 'retained trailing 8-gram must still match after trim'
	assert trim_idx.probe_bucket(tail_b[..3], 3, 2, 0.5) == [u32(80004), 80005], 'retained trailing 3-gram must still match after trim'
	cross_sent := [u32(70008), 70009, 70010, 80001, 80002, 80003, 80004, 80005]
	assert trim_idx.probe_bucket(cross_sent, 8, 2, 0.5).len == 0, 'probe_bucket must never match across sentinel boundary'
	// Single ingest larger than suffix_dh_max_tokens keeps trailing window only.
	huge := []u32{len: suffix_dh_max_tokens + 1024, init: u32(index + 100)}
	idx.ingest(huge)
	assert idx.tokens.len == suffix_dh_max_tokens
	assert idx.tokens[idx.tokens.len - 1] == huge[huge.len - 1]
	// SuffixIndex uses two-generation atomic epoch rotation (<= 65536 total keys per table)
	// so recent keys stay searchable across rotation without mid-update full-table wipes.
	mut si := new_suffix_index(8)
	mut uniq := []u32{cap: 70000}
	for i := 0; i < 70000; i++ {
		uniq << u32(i + 1)
	}
	si.update(uniq)
	assert si.epoch > 0, 'expected epoch rotation past suffix_index_gen_max_keys'
	assert si.short_table.len + si.prev_short.len <= suffix_index_max_keys, 'short tables exceeded cap'
	assert si.long_table.len + si.prev_long.len <= suffix_index_max_keys, 'long tables exceeded cap'
	assert si.short_table.len <= suffix_index_gen_max_keys
	assert si.long_table.len <= suffix_index_gen_max_keys
	latest_h3 := hash_slice(uniq, uniq.len - 2, suffix_short_k)
	latest_h8 := hash_slice(uniq, uniq.len - 2, suffix_long_k)
	assert latest_h3 in si.short_table, 'short_table must retain newest key after epoch rotation'
	assert latest_h8 in si.long_table, 'long_table must retain newest key after epoch rotation'
	// Verify a key from the previous generation (prior to last rotation) remains searchable in prev_*.
	assert si.prev_short.len > 0 && si.prev_long.len > 0, 'previous generation must retain keys across rotation'
	mut probe := uniq.clone()
	probe << uniq[uniq.len - 20..uniq.len - 10]
	pm := si.match_fast(probe, 4)
	assert pm.matched >= 8 && pm.draft.len == 4, 'recent key must remain matchable after rotation'
}

fn test_suffix_tree_total_ingested_and_replay_bandit_row_fields() {
	// Empty SuffixTreeDrafter short-circuits on total_ingested == 0 before drafting after ingest.
	mut st := new_suffix_tree_drafter(8, 64)
	assert st.total_ingested == 0
	assert st.draft([u32(1)], 4, 0.0).len == 0
	st.ingest([u32(1), 2, 3])
	assert st.total_ingested == 3
	assert st.draft([u32(1)], 2, 0.0) == [u32(2), 3]

	cfg := ReplayConfig{
		hybrid_tokens: 8
		max_tokens:    127
		gate_rounds:   1
		relax_veto:    true
		skip_mtp:      true
		batch_cap:     true
		ramp_cap:      true
		hyst:          true
		anchor_chunk:  true
	}
	// ReplayBandit accepts/proposals poor-history clamp boundaries.
	b_bad := ReplayBandit{
		armed:            true
		cap:              63
		replay_cap:       63
		full_copy_streak: 1
		proposals:        32
		accepts:          7
	}
	assert b_bad.target_width(cfg, 16, 1, 1) == 8
	b_ok_rate := ReplayBandit{
		armed:            true
		cap:              63
		replay_cap:       63
		full_copy_streak: 1
		proposals:        32
		accepts:          8
	}
	assert b_ok_rate.target_width(cfg, 16, 1, 1) == 63
	b_short := ReplayBandit{
		armed:            true
		cap:              63
		replay_cap:       63
		full_copy_streak: 1
		proposals:        31
		accepts:          0
	}
	assert b_short.target_width(cfg, 16, 1, 1) == 63
	b_streak_bypass := ReplayBandit{
		armed:            true
		cap:              63
		replay_cap:       63
		replay_streak:    1
		full_copy_streak: 1
		proposals:        32
		accepts:          0
	}
	assert b_streak_bypass.target_width(cfg, 16, 1, 1) == 63

	// ReplayBandit replay_cap tightens only when > 0 and < cap; replay_streak lifts eff_streak.
	b_rcap := ReplayBandit{
		armed:            true
		cap:              63
		replay_cap:       15
		streak:           1
		replay_streak:    1
		full_copy_streak: 1
	}
	assert b_rcap.target_width(cfg, 16, 1, 1) == 15
	b_rzero := ReplayBandit{
		armed:            true
		cap:              63
		replay_cap:       0
		streak:           1
		replay_streak:    1
		full_copy_streak: 1
	}
	assert b_rzero.target_width(cfg, 16, 1, 1) == 63
	b_req := ReplayBandit{
		armed:            true
		cap:              63
		replay_cap:       63
		streak:           0
		replay_streak:    1
		full_copy_streak: 1
	}
	assert b_req.target_width(cfg, 16, 1, 1) == 63

	// RowDraftState replay_cap and replay_streak propagate through merge_drafts.
	sam := []u32{len: 64, init: u32(index + 10)}
	b_base := ReplayBandit{
		armed:            true
		cap:              63
		replay_cap:       63
		streak:           1
		replay_streak:    1
		full_copy_streak: 1
	}
	m_tight := merge_drafts([]u32{}, []u32{}, sam, RowDraftState{
		cfg:           cfg
		bandit:        b_base
		matched:       16
		n_replay_rows: 1
		total_rows:    1
		replay_cap:    15
	})
	assert m_tight.target_width == 15
	m_unset := merge_drafts([]u32{}, []u32{}, sam, RowDraftState{
		cfg:           cfg
		bandit:        b_base
		matched:       16
		n_replay_rows: 1
		total_rows:    1
	})
	assert m_unset.target_width == 63
	m_eq := merge_drafts([]u32{}, []u32{}, sam, RowDraftState{
		cfg:           cfg
		bandit:        b_base
		matched:       16
		n_replay_rows: 1
		total_rows:    1
		replay_cap:    63
	})
	assert m_eq.target_width == 63
	b_zero_rcap := ReplayBandit{
		armed:            true
		cap:              63
		replay_cap:       0
		streak:           1
		replay_streak:    1
		full_copy_streak: 1
	}
	m_override_zero := merge_drafts([]u32{}, []u32{}, sam, RowDraftState{
		cfg:           cfg
		bandit:        b_zero_rcap
		matched:       16
		n_replay_rows: 1
		total_rows:    1
		replay_cap:    15
	})
	assert m_override_zero.target_width == 15
	m_keep_zero := merge_drafts([]u32{}, []u32{}, sam, RowDraftState{
		cfg:           cfg
		bandit:        b_zero_rcap
		matched:       16
		n_replay_rows: 1
		total_rows:    1
		replay_cap:    0
	})
	assert m_keep_zero.target_width == 63

	b_row_st := ReplayBandit{
		armed:            true
		cap:              63
		replay_cap:       63
		full_copy_streak: 1
		proposals:        40
		accepts:          0
	}
	m_row_lift := merge_drafts([]u32{}, []u32{}, sam, RowDraftState{
		cfg:           cfg
		bandit:        b_row_st
		matched:       16
		n_replay_rows: 1
		total_rows:    1
		replay_streak: 2
	})
	assert m_row_lift.target_width == 63
	m_keep_bandit_st := merge_drafts([]u32{}, []u32{}, sam, RowDraftState{
		cfg:           cfg
		bandit:        b_streak_bypass
		matched:       16
		n_replay_rows: 1
		total_rows:    1
		replay_streak: 0
	})
	assert m_keep_bandit_st.target_width == 63
}
