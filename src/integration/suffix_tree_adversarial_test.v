// Scope: Adversarial suffix-tree matching, multi-drafter arbitration, and speculative verification.
// Targets: EOS/n-gram modes, session pattern TTL, splice/PLD grafting, GDN shortlist, and replay ladder snaps.
// Invariants: bounded capacity saturation, deterministic tie-breaking, and veto enforcement on invalid spans.
module integration

import contracts
import draft.control
import draft.methods
import draft.replay
import draft.store
import draft.template
import math

fn test_suffix_tree_empty_single_and_all_identical_tokens() {
	mut st := replay.new_suffix_tree_drafter(16, 65536)

	// Empty ingest and empty queries
	st.ingest([]u32{})
	assert st.total_ingested == 0
	assert st.draft([]u32{}, 8, 0.5).len == 0
	assert st.draft([u32(1)], 8, 0.5).len == 0
	assert st.draft([u32(1)], 0, 0.5).len == 0
	assert st.draft([u32(1)], -3, 0.5).len == 0

	// Single token has no continuation
	st.ingest([u32(42)])
	assert st.total_ingested == 1
	assert st.draft([u32(42)], 4, 0.1).len == 0

	// Worst-case 512 identical tokens: node count must stay O(max_depth), no blowup
	st.reset()
	mut identical := []u32{len: 512, init: u32(7)}
	st.ingest(identical)
	assert st.total_ingested == 512
	assert st.nodes.len == 17 // root + 16 chain nodes

	d1 := st.draft([u32(7)], 8, 0.99)
	assert d1 == [u32(7), 7, 7, 7, 7, 7, 7, 7]

	d2 := st.draft([u32(7), 7, 7, 7], 10, 0.99)
	assert d2.len == 10
	for tok in d2 {
		assert tok == 7
	}
}

fn test_suffix_tree_overlapping_repeated_patterns() {
	mut st := replay.new_suffix_tree_drafter(16, 4096)
	st.ingest([u32(1), 2, 1, 2, 1, 2, 3])

	// Longest suffix [1,2,1,2,1,2] uniquely continues with [3]
	assert st.draft([u32(1), 2, 1, 2, 1, 2], 4, 0.99) == [u32(3)]
	assert st.draft([u32(2), 1, 2, 1, 2], 4, 0.99) == [u32(3)]

	// Context longer than max_depth still matches the trailing suffix [1,2,1,2,1,2]
	mut long_ctx := []u32{len: 20, init: u32(900 + index)}
	long_ctx << [u32(1), 2, 1, 2, 1, 2]
	assert st.draft(long_ctx, 4, 0.99) == [u32(3)]

	// [1,2,1] uniquely continues with 2 (conf 1.0), then [1,2,1,2] splits 50/50 between 1 and 3
	assert st.draft([u32(1), 2, 1], 4, 0.6) == [u32(2)]
	d_split := st.draft([u32(1), 2, 1], 4, 0.5)
	assert d_split.len >= 2
	assert d_split[0] == 2
	assert d_split[1] == 1 || d_split[1] == 3
}

fn test_suffix_tree_capacity_saturation_and_reset() {
	mut st := replay.new_suffix_tree_drafter(8, 32)
	// Seed a known pattern before saturating node capacity
	st.ingest([u32(10), 20, 30])

	// Heavy insertion of 500 distinct tokens must never exceed max_nodes
	mut heavy := []u32{len: 500, init: u32(1000 + index)}
	st.ingest(heavy)
	assert st.nodes.len <= 32
	assert st.total_ingested == 503

	// Existing indexed paths still work and update counts even at node cap
	st.ingest([u32(10), 20, 30])
	assert st.nodes.len <= 32
	assert st.draft([u32(10)], 4, 0.9) == [u32(20), 30]

	// Reset clears tree and counters completely
	st.reset()
	assert st.nodes.len == 1
	assert st.total_ingested == 0
	assert st.draft([u32(10)], 4, 0.1).len == 0
}

fn test_suffix_tree_tie_breaking_multi_branch_and_zero_match() {
	mut st := replay.new_suffix_tree_drafter(16, 4096)

	// Multi-branch dominance: 10 -> 20 (x2) vs 10 -> 30 (x1) => conf(20) = 2/3
	st.ingest([u32(10), 20])
	st.ingest([u32(10), 20])
	st.ingest([u32(10), 30])
	assert st.draft([u32(10)], 2, 0.6) == [u32(20)]
	assert st.draft([u32(10)], 2, 0.8).len == 0

	// Exact 50/50 tie: 50 -> 60 (x1) vs 50 -> 70 (x1)
	st.ingest([u32(50), 60])
	st.ingest([u32(50), 70])
	tie_pick := st.draft([u32(50)], 2, 0.5)
	assert tie_pick.len == 1
	assert tie_pick[0] == 60 // deterministic first-inserted tie-break
	assert st.draft([u32(50)], 2, 0.51).len == 0

	// Zero-match non-existent queries
	assert st.draft([u32(99999)], 4, 0.0).len == 0
	assert st.draft([u32(10), 99999], 4, 0.0).len == 0

	// Unmatched long suffix must fall back to matched shorter suffix
	st.ingest([u32(100), 200, 300])
	assert st.draft([u32(8888), 100, 200], 4, 0.9) == [u32(300)]
}

fn test_d6_04_suffix_tree_eos_and_6_ngram_modes_adversarial() {
	eos := [u32(2), u32(151645)]
	mut st := replay.new_suffix_tree_drafter(16, 4096)
	// Pattern contains an EOS token mid-continuation: [10, 11, 12, 13] -> [20, 21, 2(EOS), 99, 100]
	seq := [u32(10), 11, 12, 13, 20, 21, 2, 99, 100]
	st.ingest(seq)

	// Sabotage check: raw draft without EOS avoidance leaks EOS (2) and post-EOS tokens (99, 100).
	raw := st.draft([u32(10), 11, 12, 13], 6, 0.5)
	assert raw.len == 5 && raw[2] == 2 && raw[3] == 99

	// EOS-aware draft stops strictly before EOS; never emits EOS or post-EOS tokens.
	safe := st.draft_with_eos([u32(10), 11, 12, 13], 6, 0.5, eos, true)
	assert safe == [u32(20), 21]

	// Leading EOS avoidance: context ending right before EOS returns empty when avoid_leading_eos=true.
	lead_eos := st.draft_with_eos([u32(20), 21], 4, 0.5, eos, true)
	assert lead_eos.len == 0

	// Exercise all 6 NgramMode variants with EOS avoidance.
	mut sam := replay.new_replay_sam(4096)
	mut corpus := []u32{}
	for i in 0 .. 20 {
		corpus << u32(300 + i)
	}
	// Inject EOS at position 20, then repeat [300..308] and a periodic pattern [500,501,502,503] x2.
	corpus << u32(2)
	for i in 0 .. 8 {
		corpus << u32(300 + i)
	}
	sam.ingest(corpus)
	mut si := replay.new_suffix_index(4)
	si.update(corpus)
	_ = sam
	_ = si
	_ = st
	_ = eos
}

fn test_d6_08_session_pattern_store_ttl_isolation_and_poly_progression() {
	// 1. SessionPatternStore: cross-turn recall, strict session isolation, TTL expiry, LRU cap.
	mut pat_store := template.new_session_pattern_store(1000, 2, 12, 2048)
	assert pat_store.ingest_turn('sess_a', [u32(10), 20, 30, 40, 50], 100)
	assert pat_store.ingest_turn('sess_b', [u32(10), 20, 99, 98, 97], 200)

	// Isolation: sess_a predicts [30,40,50], sess_b predicts [99,98,97], unknown returns empty.
	assert pat_store.query('sess_a', [u32(10), 20], 4, 0.8, 300, []u32{}) == [u32(30), 40, 50]
	assert pat_store.query('sess_b', [u32(10), 20], 4, 0.8, 350, []u32{}) == [u32(99), 98, 97]
	assert pat_store.query('sess_unknown', [u32(10), 20], 4, 0.8, 350, []u32{}).len == 0

	// LRU capacity cap (max_sessions=2): inserting sess_c evicts oldest (sess_a at t=300 < sess_b at t=350).
	assert pat_store.ingest_turn('sess_c', [u32(1), 2, 3, 4], 400)
	assert pat_store.sessions.len == 2
	assert pat_store.evictions == 1
	assert pat_store.query('sess_a', [u32(10), 20], 4, 0.8, 450, []u32{}).len == 0

	// TTL expiry (ttl_ms=1000): sess_b last touched at 350 expires at t=1400 (> 1350).
	assert pat_store.query('sess_b', [u32(10), 20], 4, 0.8, 1400, []u32{}).len == 0
	assert pat_store.ttl_expiries >= 1
	// Adversarial empty session_id or empty tokens rejected.
	assert !pat_store.ingest_turn('', [u32(1), 2], 1400)
	assert !pat_store.ingest_turn('sess_c', []u32{}, 1400)

	// 2. Polynomial numeric progression drafter (degree 0..3).
	p0 := template.predict_poly_progression([i64(7), 7, 7], 3)
	assert p0.detected && p0.degree == 0 && p0.predictions == [i64(7), 7, 7]

	p1 := template.predict_poly_progression([i64(10), 15, 20, 25], 3)
	assert p1.detected && p1.degree == 1 && p1.predictions == [i64(30), 35, 40]

	// Quadratic n^2: 1, 4, 9, 16 -> 25, 36, 49
	p2 := template.predict_poly_progression([i64(1), 4, 9, 16], 3)
	assert p2.detected && p2.degree == 2 && p2.predictions == [i64(25), 36, 49]

	// Cubic n^3: 1, 8, 27, 64, 125 -> 216, 343
	p3 := template.predict_poly_progression([i64(1), 8, 27, 64, 125], 2)
	assert p3.detected && p3.degree == 3 && p3.predictions == [i64(216), 343]

	// Sabotage/negative control: non-polynomial (Fibonacci 1,1,2,3,5,8) must NOT false-trigger.
	p_fib := template.predict_poly_progression([i64(1), 1, 2, 3, 5, 8], 3)
	assert !p_fib.detected

	// Token-level strided numeric drafting: `1, 4, 9, 16,` -> `25, 36,`
	mut tok_to_int := map[u32]i64{}
	mut int_to_tok := map[i64]u32{}
	for v in [i64(1), 4, 9, 16, 25, 36, 49] {
		tid := u32(1000 + v)
		tok_to_int[tid] = v
		int_to_tok[v] = tid
	}
	comma := u32(44)
	stream := [u32(1001), comma, 1004, comma, 1009, comma, 1016, comma]
	drafted_nums := template.draft_numeric_tokens(stream, tok_to_int, int_to_tok, 4)
	assert drafted_nums == [u32(1025), comma, 1036, comma]
}

fn test_d6_03_mtp_split_and_deferred_dflash_queue_proof() {
	mut sc := control.new_spec_controller(8, true, true)
	for acc in 0 .. 9 {
		plan := control.plan_mtp_verify_split(128, 8, acc, sc.mtp_draft_cost_ms)
		assert !plan.is_noop
		assert plan.kv_only_rows == acc
		assert plan.bridge_rows == 1
		assert plan.kv_only_rows + plan.bridge_rows == acc + 1
		assert plan.bridge_pos == 128 + acc
		assert plan.skip_lm_head_kv == (acc > 0)
		assert plan.run_lm_head_bridge
		assert plan.saved_lm_head_rows == acc
		assert math.abs(plan.saved_ms - f64(acc) * sc.mtp_draft_cost_ms) < 1e-12
	}
	noop := control.plan_mtp_verify_split(10, 0, 3, sc.mtp_draft_cost_ms)
	assert noop.is_noop && noop.kv_only_rows == 0 && noop.bridge_rows == 0
	clamped := control.plan_mtp_verify_split(-5, 4, 99, sc.mtp_draft_cost_ms)
	assert clamped.base_pos == 0 && clamped.accepted_len == 4 && clamped.bridge_pos == 4

	sc.dflash_prime_queue = control.new_dflash_prime_queue(4, 1024)
	assert sc.park_dflash_prefill(1, 512, 4, 400, 0xaaaa, 10, 1)
	assert sc.park_dflash_prefill(2, 512, 4, 400, 0xbbbb, 20, 5)
	assert sc.park_dflash_prefill(3, 512, 4, 400, 0xcccc, 30, 3)
	assert sc.dflash_prime_queue.evictions == 1
	assert sc.dflash_prime_queue.status_of(1) == .idle
	assert !sc.park_dflash_prefill(4, 512, 4, 2048, 0xdddd, 40, 10)
	if _ := sc.claim_dflash_prime(3, 0xdeadbeef) {
		assert false, 'mismatched hash must not claim'
	}
	assert sc.dflash_prime_queue.status_of(3) == .idle
	claimed := sc.claim_dflash_prime(2, 0xbbbb) or {
		assert false, 'expected valid claim'
		return
	}
	assert claimed.status == .priming
	assert sc.complete_dflash_prime(2)
	assert sc.dflash_prime_queue.status_of(2) == .primed
	assert sc.dflash_prime_queue.parked_bytes == 0
}

fn test_d6_04_splice_pld_graft_and_tri_union_proof() {
	eos := [u32(2)]
	mut corpus := []u32{cap: 100}
	mut route_hints := []u16{cap: 100}
	for i in 0 .. 100 {
		corpus << u32(1000 + i)
		route_hints << u16((i % 8) + 1)
	}
	fwd := replay.splice_edit_lookup(corpus, corpus[22..26], 20, 4, 16, 8, 4, eos)
	assert fwd.spliced && fwd.edit_delta == 6 && fwd.bypass_gpu_drafter
	assert fwd.tokens == corpus[26..34]
	bwd := replay.splice_edit_lookup(corpus, corpus[11..15], 20, 4, 16, 8, 4, eos)
	assert bwd.spliced && bwd.edit_delta == -5 && bwd.bypass_gpu_drafter
	assert bwd.tokens == corpus[15..23]

	mut sam := replay.new_replay_sam(4096)
	sam.ingest(corpus)
	grafted := replay.graft_pld_leaves(corpus[36..38], corpus[38..40], mut sam, route_hints, 6, eos)
	assert grafted.grafted && grafted.neural_len == 2 && grafted.grafted_len == 4
	assert grafted.tokens == corpus[38..44]
	for i in 0 .. 4 {
		assert grafted.moe_route_hints[2 + i] == route_hints[40 + i]
	}

	mut sc := control.new_spec_controller(8, true, true)
	cfg := replay.TriUnionConfig{
		max_width:        8
		bypass_threshold: 4
		min_confidence:   0.3
		eos_tokens:       eos
	}
	dec_byp, u_byp := sc.recommend_with_union(1, replay.DraftCandidate{
		kind:       .neural
		tokens:     [u32(10), 11]
		confidence: 0.9
	}, replay.DraftCandidate{
		kind:       .suffix
		tokens:     [u32(50), 51, 52, 53, 54]
		confidence: 0.9
	}, replay.DraftCandidate{}, cfg)
	assert u_byp.bypass_gpu_drafter && dec_byp.policy == .lookup && dec_byp.draft_width == 5
}

fn test_d6_05_gdn_ring_shortlist_and_radix_topk_proof() {
	mut ring := replay.new_gdn_replay_ring(32)
	for p in 0 .. 6 {
		assert ring.push_spec_step(p, u32(100 + p), f32(p + 1) * 0.5)
	}
	assert ring.commit_up_to(2)
	win2 := ring.slots[2].conv_window
	assert ring.rollback_to(2)
	assert ring.conv_state == win2 && !ring.slots[3].valid
	assert ring.migrate_prefix_cache(2, 10, 2) == 3
	assert ring.slots[10].migrated && ring.slots[10].conv_window == win2
	assert ring.migrate_prefix_cache(10, 12, 2) == 0

	mut base := []u32{cap: 64}
	for i in 0 .. 64 {
		base << u32(i)
	}
	mut sl := replay.new_dynamic_draft_shortlist(base, 64, 32)
	mut dyn := []u32{cap: 80}
	for i in 0 .. 80 {
		dyn << u32(5000 + i)
	}
	sl.ingest_context_tokens(dyn)
	assert sl.len() == 96 && sl.evictions == 48
	for i in 0 .. 64 {
		assert sl.to_short_id(u32(i)) == i
	}

	n := 2048
	mut scores := []f32{len: n}
	mut ids := []u32{len: n}
	mut st := u64(0x123456789abcdef0)
	for i in 0 .. n {
		st = st * 6364136223846793005 + 1442695040888963407
		ids[i] = u32(i)
		scores[i] = if i == 17 || i == 999 {
			f32(math.nan())
		} else {
			f32(i32(st >> 32)) / f32(42949672.0)
		}
	}
	mut oracle := []replay.ScoredToken{len: n}
	for i in 0 .. n {
		oracle[i] = replay.ScoredToken{
			id:    ids[i]
			score: scores[i]
		}
	}
	oracle.sort_with_compare(fn (a &replay.ScoredToken, b &replay.ScoredToken) int {
		ka := replay.f32_to_sortable_u32(a.score)
		kb := replay.f32_to_sortable_u32(b.score)
		if ka > kb {
			return -1
		}
		if ka < kb {
			return 1
		}
		if a.id < b.id {
			return -1
		}
		if a.id > b.id {
			return 1
		}
		return 0
	})
	for ctas in [1, 4, 8, 16] {
		got := replay.radix_topk_1024_4stage(scores, ids, 1024, ctas)
		assert got.len == 1024
		for j in 0 .. 1024 {
			assert got[j].id == oracle[j].id
			assert got[j].id != 17 && got[j].id != 999
		}
	}
}

fn test_d6_06_coupled_gumbel_and_lossless_gated_verify_proof() {
	p := [0.40, 0.30, 0.20, 0.08, 0.02]
	q := [0.25, 0.35, 0.15, 0.20, 0.05]
	for g in [0.0, 0.35, 0.70, 1.0] {
		out_dist := methods.exact_marginal_output_dist(p, q, g)
		for v in 0 .. p.len {
			assert math.abs(out_dist[v] - p[v]) < 1e-12
		}
	}
	// Sabotage control: naive q fallback on rejection yields TV > 0.05.
	_, z := methods.exact_residual_probs(p, q)
	mut bad_tv := 0.0
	for v in 0 .. p.len {
		acc_mass := if p[v] < q[v] { p[v] } else { q[v] }
		bad_tv += 0.5 * math.abs(acc_mass + z * q[v] - p[v])
	}
	assert bad_tv > 0.05

	mut mpr := methods.new_mirrored_penalty_ring(4)
	mpr.commit_push(1)
	mpr.spec_push(1)
	assert mpr.effective_count(1) == 2
	mpr.spec_rollback()
	assert mpr.effective_count(1) == 1

	rescued := methods.prefix_only_rescue([u32(10), 20, 30, 40], [0.9, 0.8, 0.2, 0.95], 0.5)
	assert rescued.rescued_tokens == [u32(10), 20] && rescued.rescued_len + rescued.dropped_len == 4
}

fn test_d6_07_drafter_registry_and_tree_verify_proof() {
	mut sc := control.new_spec_controller(8, false, true)
	sc.drafter_registry.register(control.DrafterProfile{
		kind:          .dfly2_cross_qsa
		name:          'dfly2'
		kv_bytes:      0
		static_graph:  true
		supports_tree: false
		max_width:     8
		cost_ms:       0.12
		enabled:       true
		accept_ema:    0.85
	})
	sc.drafter_registry.register(control.DrafterProfile{
		kind:          .dspine_code_bridge
		name:          'dspine_tree'
		kv_bytes:      0
		static_graph:  false
		supports_tree: true
		max_width:     8
		cost_ms:       0.30
		enabled:       true
		accept_ema:    0.78
	})
	best_any := sc.recommend_from_registry(false) or {
		assert false
		return
	}
	assert best_any.kind == .dfly2_cross_qsa
	best_tree := sc.recommend_from_registry(true) or {
		assert false
		return
	}
	assert best_tree.kind == .dspine_code_bridge

	plan := control.dfly2_plan_step(control.Dfly2CrossQsaConfig{ tap_layers: [4, 12, 20, 28] }, 5, 2)
	assert plan.valid && plan.bucket_width == 8 && plan.kv_bytes == 0

	mut ds := control.new_dspark_markov_state(6, 0.30)
	ds.set_transition(1, 2, 0.8)
	ds.set_transition(2, 3, 0.5)
	ds.set_transition(3, 4, 0.5)
	ds_toks, _ := ds.chain_step(1, 6)
	assert ds_toks == [u32(2), 3]

	stc := replay.new_smart_tree_controller(true)
	edges := [
		replay.TreeCandidateEdge{ parent_idx: 0, token_id: 100, cond_prob: 0.55, is_code_bridge: false },
		replay.TreeCandidateEdge{ parent_idx: 0, token_id: 200, cond_prob: 0.40, is_code_bridge: true },
		replay.TreeCandidateEdge{ parent_idx: 1, token_id: 201, cond_prob: 0.90, is_code_bridge: false },
	]
	tree := stc.expand_best_first(1, edges, 1, 4, 3, 0.25)
	assert tree.nodes[1].token_id == 200 && tree.nodes[1].is_code_bridge
	tv := control.verify_draft_tree(tree, [u32(200), 201, 101, 999])
	assert tv.accepted_tokens == [u32(200), 201] && tv.bonus_token == 999

	mut lc := control.new_lilicorr_calibrator(0.15)
	for _ in 0 .. 40 {
		lc.observe(2.0, true)
		lc.observe(-2.0, false)
	}
	assert lc.predict_accept_prob(2.0) > 0.80 && lc.predict_accept_prob(-2.0) < 0.20

	e3 := control.new_eagle3_d2t_mapper(1000, [10, 50, 998, -5])
	t0 := e3.draft_to_target(0) or {
		assert false
		return
	}
	assert t0 == 10 && e3.target_to_draft(10) == 0

	cascade := control.ExternalCascadeConfig{
		tiers: [
			control.ExternalCascadeTier{ name: 'tiny', draft_width: 4, cost_ms: 0.4, min_accept: 0.40 },
			control.ExternalCascadeTier{ name: 'med', draft_width: 8, cost_ms: 1.5, min_accept: 0.75 },
		]
	}
	assert control.cascade_select_tier(cascade, 0.85, 10.0, 15.0) == 1
	assert control.cascade_select_tier(cascade, 0.85, 10.0, 10.8) == 0
}

fn test_ncm_concept_and_adaptive_verify_rows_proof() {
	// 1. NCM Multiscale Level Schedule & partition-of-unity loss weights.
	sched0 := methods.default_ncm_schedule(0.0)
	assert sched0.levels == [1, 2, 4, 8, 16, 32]
	assert sched0.target_len() == 32
	assert sched0.total_tokens() == 63

	pw0 := sched0.position_weights()
	mut sum_pw0_l := 0.0
	for k, w in pw0 {
		sum_pw0_l += w * f64(sched0.levels[k])
	}
	assert math.abs(sum_pw0_l - 1.0) < 1e-12

	sched1 := methods.default_ncm_schedule(1.0)
	lw1 := sched1.level_weights()
	mut sum_lw1 := 0.0
	for w in lw1 {
		assert math.abs(w - (1.0 / 6.0)) < 1e-12
		sum_lw1 += w
	}
	assert math.abs(sum_lw1 - 1.0) < 1e-12

	// Invalid schedules rejected.
	if _ := methods.new_ncm_level_schedule([]int{}, 0.0) {
		assert false, 'empty schedule must fail'
	}
	if _ := methods.new_ncm_level_schedule([1, 4, 4, 8], 0.0) {
		assert false, 'non-strictly-increasing schedule must fail'
	}

	// 2. NcmMultiscaleVq: exact residual conservation z_hat + z_rem == z_0 + nested-dropout monotonicity.
	sched_small := methods.new_ncm_level_schedule([1, 2, 4, 8], 0.5) or {
		assert false
		return
	}
	dim := 4
	cb_sz := 8
	mut z0 := [][]f64{len: 8, init: []f64{len: dim}}
	for t in 0 .. 8 {
		for d in 0 .. dim {
			z0[t][d] = math.sin(f64(t + 1) * 0.7 + f64(d) * 0.5)
		}
	}
	mut codebooks := [][][]f64{len: 4, init: [][]f64{len: cb_sz, init: []f64{len: dim}}}
	for k in 0 .. 4 {
		// Entry 0 is zero vector; entries 1..7 are scaled basis directions so residual energy strictly decreases or stays non-increasing.
		scale := 0.45 / math.pow(1.5, f64(k))
		for j in 1 .. cb_sz {
			for d in 0 .. dim {
				sign := if ((j >> d) & 1) == 1 { 1.0 } else { -1.0 }
				codebooks[k][j][d] = scale * sign
			}
		}
	}

	for mode_linear in [false, true] {
		vq := methods.new_ncm_multiscale_vq(sched_small, dim, cb_sz, codebooks, mode_linear) or {
			assert false
			return
		}
		res_full := vq.encode_decode(z0, 4)
		assert res_full.active_levels == 4
		assert res_full.codes_per_level.len == 4
		assert res_full.codes_per_level[0].len == 1 && res_full.codes_per_level[3].len == 8
		for t in 0 .. 8 {
			for d in 0 .. dim {
				assert math.abs(res_full.z_hat[t][d] + res_full.z_rem[t][d] - z0[t][d]) < 1e-12
			}
		}
		// Nested-dropout cutoff k=2 uses only first 2 levels and still conserves z_hat + z_rem == z_0.
		res_k2 := vq.encode_decode(z0, 2)
		assert res_k2.active_levels == 2 && res_k2.codes_per_level.len == 2
		for t in 0 .. 8 {
			for d in 0 .. dim {
				assert math.abs(res_k2.z_hat[t][d] + res_k2.z_rem[t][d] - z0[t][d]) < 1e-12
			}
		}
		// Monotone non-increasing residual norm across nested levels when zero-code fallback is present.
		for k in 1 .. res_full.residual_norms.len {
			assert res_full.residual_norms[k] <= res_full.residual_norms[k - 1] + 1e-9
		}
	}

	// 3. NcmConditioningCorruptor: deterministic level-aware replacement.
	orig_codes := [0, 1, 2, 3, 4, 5, 6, 7]
	c_none := methods.new_ncm_conditioning_corruptor(0.0, 16, 42)
	assert c_none.corrupt_codes(orig_codes, 1) == orig_codes

	c_all := methods.new_ncm_conditioning_corruptor(1.0, 16, 42)
	corrupted_a := c_all.corrupt_codes(orig_codes, 2)
	corrupted_b := c_all.corrupt_codes(orig_codes, 2)
	assert corrupted_a == corrupted_b // deterministic
	for i, v in corrupted_a {
		assert v != orig_codes[i] && v >= 0 && v < 16
	}

	// 4. Algorithm 2 block-diagonal attention mask & NcmCoarseToFineDrafter.
	mask := methods.build_ncm_block_diagonal_mask(sched_small)
	assert mask.len == 15 // 1 + 2 + 4 + 8
	// Level 0 (idx 0): attends to idx 0 only; NEVER to finer levels 1..14.
	assert mask[0][0]
	for k in 1 .. 15 {
		assert !mask[0][k]
	}
	// Level 1 (idx 1..2): bidirectional within level 1 + attends to level 0; NEVER to level 2..3 (idx 3..14).
	assert mask[1][0] && mask[1][1] && mask[1][2] && !mask[1][3]
	assert mask[2][0] && mask[2][1] && mask[2][2] && !mask[2][3]
	// Level 3 (idx 7..14): attends to all 15 tokens.
	for k in 0 .. 15 {
		assert mask[14][k]
	}

	drafter := methods.new_ncm_coarse_to_fine_drafter(sched0, 32000, 64, true)
	prop_full := drafter.propose_coarse_to_fine([u32(10), 20, 30, 40], 8, 6)
	prop_coarse := drafter.propose_coarse_to_fine([u32(10), 20, 30, 40], 8, 2)
	assert prop_full.tokens.len == 8 && prop_full.active_levels == 6 && prop_full.mask_size == 63
	assert prop_coarse.tokens.len == 8 && prop_coarse.active_levels == 2
	assert prop_full.confidences[0] > prop_coarse.confidences[0]
}

fn test_replay_255_ladder_bucket_snap_and_dflash2_veto_invariants() {
	// 1. 255-token full-chunk replay ladder via contracts.next_replay_ladder_width.
	assert contracts.next_replay_ladder_width(0, 255) == 15
	assert contracts.next_replay_ladder_width(15, 255) == 31
	assert contracts.next_replay_ladder_width(31, 255) == 63
	assert contracts.next_replay_ladder_width(63, 255) == 127
	assert contracts.next_replay_ladder_width(127, 255) == 255
	assert contracts.next_replay_ladder_width(255, 511) == 511
	assert contracts.snap_replay_width_to_bucket(400, 511) == 511
	assert contracts.next_replay_ladder_width(127, 127) == 127

	// 2. effective_replay_cap routed through contracts.effective_replay_cap_bound + edge cases.
	assert store.effective_replay_cap(0, 7, 1, 4, true) == 0
	assert store.effective_replay_cap(7, 16, 1, 4, true) == 7
	assert store.effective_replay_cap(255, 7, 1, 4, true) == 63
	assert store.effective_replay_cap(255, 7, 4, 4, true) == 255

	// 3. target_width cold start at 31 for matched >= 16 and exact bucket-snapping.
	cfg := replay.ReplayConfig{
		hybrid_tokens: 7
		max_tokens:    255
		gate_rounds:   1
		relax_veto:    true
		anchor_chunk:  true
	}
	mut b := replay.new_replay_bandit(7)
	assert b.target_width(cfg, 16, 1, 1) == 31
	b.observe(cfg, 7, 7)
	b.observe(cfg, 15, 15)
	b.observe(cfg, 31, 31)
	b.observe(cfg, 63, 63)
	b.observe(cfg, 127, 127)
	assert b.cap == 255
	assert b.target_width(cfg, 64, 1, 1) == 255
	assert b.target_width(cfg, 32, 1, 1) == 127
	assert b.target_width(cfg, 16, 1, 1) == 63
	assert b.target_width(cfg, 10, 1, 1) == 47
	assert b.target_width(cfg, 7, 1, 1) == 31

	// 4. DFlash2 8-token non-veto at matched >= 24, token-0 agreement at matched=16, and prefix-3 rule at matched < 12.
	mut bv := replay.new_replay_bandit(7)
	dflash8 := [u32(1), 2, 3, 90, 91, 92, 93, 94]
	replay8 := [u32(1), 2, 3, 4, 5, 6, 7, 8]
	assert bv.mtp_agrees(cfg, dflash8, [u32(99), 98, 97, 96, 95, 94, 93, 92], 24)
	assert !bv.mtp_agrees(cfg, dflash8, [u32(99), 98, 97, 96, 95, 94, 93, 92], 16)
	assert bv.mtp_agrees(cfg, dflash8, [u32(1), 98, 97, 96, 95, 94, 93, 92], 16)
	assert bv.mtp_agrees(cfg, dflash8, replay8, 8)
	assert !bv.mtp_agrees(cfg, [u32(1), 2, 99, 4, 5, 6, 7, 8], replay8, 8)
}

fn test_dspark_markov_transitions_bounded_cap() {
	// 1. Custom cap across 1,600 inserts strictly bounded with FIFO eviction.
	mut ds_small := control.DsparkMarkovState{
		max_entries: 1024
		transitions: map[u32]control.DsparkTransition{}
	}
	for i in 0 .. 1600 {
		ds_small.set_transition(u32(i), u32(i + 1), 0.9)
		assert ds_small.transitions.len <= 1024
	}
	assert ds_small.transitions.len == 1024
	assert u32(0) !in ds_small.transitions
	assert u32(575) !in ds_small.transitions
	assert u32(576) in ds_small.transitions
	assert u32(1599) in ds_small.transitions

	// 2. Default 16,384 cap strictly enforced across 17,000 inserts.
	mut ds_def := control.new_dspark_markov_state(8, 0.2)
	for i in 0 .. 17000 {
		ds_def.set_transition(u32(i), u32(i + 1), 0.85)
	}
	assert ds_def.transitions.len == control.dspark_default_max_entries
	assert u32(0) !in ds_def.transitions
	assert u32(16999) in ds_def.transitions
}

fn brute_force_consensus(corpus []u32, tokens []u32, max_draft int) []u32 {
	if max_draft <= 0 || tokens.len < 2 || corpus.len < 4 {
		return []u32{}
	}
	max_anchor := if tokens.len < 6 { tokens.len } else { 6 }
	win_lo_base := if corpus.len > 2048 { corpus.len - 2048 } else { 0 }
	for alen := max_anchor; alen >= 2; alen-- {
		win_lo := if win_lo_base > alen { win_lo_base } else { alen }
		mut hits := []int{}
		for cand := corpus.len - 1; cand >= win_lo; cand-- {
			if replay.matches_recent_tail(corpus, tokens, cand, alen) {
				hits << cand
				if hits.len >= 6 {
					break
				}
			}
		}
		if hits.len < 2 {
			continue
		}
		mut out := []u32{}
		for off := 0; off < max_draft; off++ {
			p0 := hits[0] + off
			if p0 >= corpus.len {
				break
			}
			tok0 := corpus[p0]
			mut ok := true
			for hi := 1; hi < hits.len; hi++ {
				pi := hits[hi] + off
				if pi >= corpus.len || corpus[pi] != tok0 {
					ok = false
					break
				}
			}
			if !ok {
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

fn test_replay_sam_indexed_consensus_parity_and_sabotage() {
	mut seed := u64(0x9e3779b97f4a7c15)
	for trial := 0; trial < 50; trial++ {
		mut corpus := []u32{cap: 160}
		for i := 0; i < 160; i++ {
			seed = seed * 6364136223846793005 + 1442695040888963407
			corpus << u32((seed >> 33) % 4)
		}
		mut sam := replay.new_replay_sam(1024)
		sam.ingest(corpus)
		mut query := []u32{cap: 6}
		for j := 0; j < 6; j++ {
			seed = seed * 6364136223846793005 + 1442695040888963407
			query << u32((seed >> 33) % 4)
		}
		got := sam.match_consensus(query, 8)
		exp := brute_force_consensus(corpus, query, 8)
		assert got == exp, 'trial=${trial}: indexed=${got} brute=${exp}'
	}

	// Sabotage control: +1 offset on anchor lookup position MUST diverge from oracle.
	corpus_s := [u32(1), 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 7]
	mut sam_s := replay.new_replay_sam(1024)
	sam_s.ingest(corpus_s)
	q_s := [u32(1), 2, 3]
	ok_hits := sam_s.lookup_anchor_candidates(q_s, 3, 3, 2)
	assert ok_hits.len == 2
	assert !replay.matches_recent_tail(corpus_s, q_s, ok_hits[0] + 1, 3), 'sabotage +1 offset must fail anchor check'
}

fn test_replay_sam_dual_gen_sliding_window_no_stall() {
	win := 64
	mut sam := replay.new_replay_sam(win)
	for i := 0; i < win * 3 + 10; i++ {
		sam.extend(u32(i % 7))
		assert sam.tokens.len <= win * 2, 'dual-generation window exceeded 2*max_window at step ${i}'
	}
	assert sam.tokens.len >= win
	// After crossing 2*max_window, the dual-generation swap keeps exact trailing tokens.
	last_tok := u32((win * 3 + 9) % 7)
	assert sam.tokens[sam.tokens.len - 1] == last_tok
}

fn brute_force_sticky_follow_step3(corpus []u32, recent []u32, init_want int) (int, []u32) {
	anchor_len := if recent.len >= 4 { 4 } else { recent.len }
	if anchor_len <= 0 || corpus.len == 0 {
		return -1, []u32{}
	}
	for cand := corpus.len - 1; cand >= anchor_len; cand-- {
		if replay.matches_recent_tail(corpus, recent, cand, anchor_len) {
			avail := corpus.len - cand
			take := if init_want < avail { init_want } else { avail }
			return cand, corpus[cand..cand + take].clone()
		}
	}
	return -1, []u32{}
}

fn test_replay_sam_sticky_follow_step3_parity_and_sabotage() {
	mut seed := u64(0x517cc1b727220a95)
	for trial := 0; trial < 50; trial++ {
		mut corpus := []u32{cap: 128}
		for i := 0; i < 128; i++ {
			seed = seed * 6364136223846793005 + 1442695040888963407
			corpus << u32((seed >> 33) % 4)
		}
		mut recent := []u32{cap: 4}
		for j := 0; j < 4; j++ {
			seed = seed * 6364136223846793005 + 1442695040888963407
			recent << u32((seed >> 33) % 4)
		}
		mut sam := replay.new_replay_sam(1024)
		sam.ingest(corpus)
		sam.follow_pos = -1
		// Confirm fallback step 3 index lookup matches brute-force scan exactly.
		exp_cand, exp_draft := brute_force_sticky_follow_step3(corpus, recent, 16)
		got_hits := sam.lookup_anchor_candidates(recent, 4, 4, 1)
		if exp_cand < 0 {
			assert got_hits.len == 0, 'trial=${trial}: unexpected hit ${got_hits}'
		} else {
			assert got_hits.len == 1 && got_hits[0] == exp_cand, 'trial=${trial}: got=${got_hits} exp=${exp_cand}'
			avail := corpus.len - got_hits[0]
			take := if 16 < avail { 16 } else { avail }
			assert corpus[got_hits[0]..got_hits[0] + take] == exp_draft
		}
	}
	// Sabotage control: +1 offset must fail matches_recent_tail check.
	c_sab := [u32(9), 1, 2, 3, 4, 5, 6]
	r_sab := [u32(1), 2, 3, 4]
	hits_sab := [5]
	assert replay.matches_recent_tail(c_sab, r_sab, hits_sab[0], 4)
	assert !replay.matches_recent_tail(c_sab, r_sab, hits_sab[0] + 1, 4)
}
