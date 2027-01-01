// Scope: Stall-proof speculative metacontroller primitives and SpeculationController wiring.
// Targets: MarginalCostRing, AdaptiveDepthController, staircase_verify_cut, admit_batch_spec_candidates,
//          classify_prompt_spec_strategy, LatencyDebtGuard, VerifyModeChooser, and .meta_plan dispatch.
// Invariants: stall outliers rejected by median-of-5, One-SE prevents premature parking, 2-round probes
//             isolate catch-up latency, batch admission crosses tile cliffs, and debt cooldown/retire holds.
module control

import draft.replay
import math

fn test_asymmetric_cost_ema_and_marginal_cost_ring_stall_rejection() {
	mut ema := AsymmetricCostEma{
		alpha_up:   0.2
		alpha_down: 0.5
	}
	assert math.abs(ema.update(10.0) - 10.0) < 1e-9
	// Upward spike uses alpha_up=0.2 -> 0.8*10 + 0.2*20 = 12.0.
	assert math.abs(ema.update(20.0) - 12.0) < 1e-9
	// Downward recovery uses alpha_down=0.5 -> 0.5*12 + 0.5*10 = 11.0.
	assert math.abs(ema.update(10.0) - 11.0) < 1e-9
	// Invalid samples are ignored.
	assert math.abs(ema.update(-5.0) - 11.0) < 1e-9
	assert math.abs(ema.update(math.nan()) - 11.0) < 1e-9

	mut ring := new_marginal_cost_ring()
	// Push non-comparable context key (log2_ctx=11) with wild slope 50 ms/unit; must not pollute (10, 4, 2).
	ring.push_and_estimate(11, 4, 2, 0, 10.0)
	ring.push_and_estimate(11, 4, 2, 2, 110.0)

	// Push 5 comparable rounds for (log2_ctx=10, rows=4, concurrency=2) with true slope 0.5 ms/unit,
	// including 1 massive +80 ms GPU stall on units=0.
	ring.push_and_estimate(10, 4, 2, 0, 10.0)
	ring.push_and_estimate(10, 4, 2, 2, 11.0)
	ring.push_and_estimate(10, 4, 2, 0, 90.0) // +80 ms GPU stall outlier
	ring.push_and_estimate(10, 4, 2, 4, 12.0)
	ring.push_and_estimate(10, 4, 2, 6, 13.0)

	// New clean round at units=8, ms=14.0 pairs with the last 5 comparable rounds:
	// deltas: (14-13)/2=0.5, (14-12)/4=0.5, (14-90)/8=-9.5 (outlier), (14-11)/6=0.5, (14-10)/8=0.5.
	// Median of [-9.5, 0.5, 0.5, 0.5, 0.5] == 0.5 exactly.
	med, ok := ring.push_and_estimate(10, 4, 2, 8, 14.0)
	assert ok
	assert math.abs(med - 0.5) < 1e-9, 'expected stall-proof median 0.5, got ${med}'

	// Wrap-around past 32 slots remains stable.
	for i in 0 .. 40 {
		u := (i % 4) * 2
		m, valid := ring.push_and_estimate(10, 4, 2, u, 10.0 + 0.5 * f64(u))
		assert valid
		assert math.abs(m - 0.5) < 1e-9
	}
	assert ring.count == marginal_cost_ring_cap
}

fn test_adaptive_depth_one_se_parking_two_round_probe_and_reprice() {
	mut ctrl := new_adaptive_depth_controller(6)
	ctrl.observe(0, 0, 10.0)
	// With high cost at k=1..6 and low alpha=0.10, small trials=1 gives alpha_upper = 0.10 + 0.30 = 0.40,
	// so speculation still beats plain at alpha_upper and must NOT park prematurely.
	for k in 1 .. 7 {
		ctrl.depth_cost_ema[k].update(10.0 + 2.5 * f64(k))
	}
	ctrl.alpha_ema = 0.10
	ctrl.trials = 1
	assert ctrl.alpha_upper_bound() > 0.39
	k_small_n := ctrl.decide()
	assert !ctrl.parked && k_small_n >= 1

	// Once enough trials accumulate (trials=100), alpha_upper = 0.10 + 0.03 = 0.13 loses even at
	// upper bound -> parks cleanly at K=0.
	ctrl.trials = 100
	assert ctrl.alpha_upper_bound() < 0.14
	k_park := ctrl.decide()
	assert ctrl.parked && k_park == 0

	// 15 parked decisions stay at K=0; 16th triggers 2-round steady probe at max_depth (round 1).
	for _ in 0 .. 15 {
		assert ctrl.decide() == 0
	}
	assert ctrl.decide() == 6
	assert ctrl.probe_round == 1

	// Round 1 absorbs a huge 80 ms catch-up stall without polluting depth_cost_ema[6].
	cost_before := ctrl.depth_cost_ema[6].value
	ctrl.observe(6, 0, 80.0)
	assert ctrl.probe_round == 2
	assert math.abs(ctrl.depth_cost_ema[6].value - cost_before) < 1e-9

	// Round 2 measures steady-state cost (25.0 ms, 0 accepted) -> stays parked and backs off 16 -> 32.
	assert ctrl.decide() == 6
	ctrl.observe(6, 0, 25.0)
	assert ctrl.parked
	assert ctrl.probe_round == 0
	assert ctrl.park_interval == 32
	assert math.abs(ctrl.depth_cost_ema[6].value - 25.0) < 1e-9

	// Exponential backoff: 32 -> 64 -> 128 -> capped at 128.
	for expected_iv in [32, 64, 128, 128] {
		assert ctrl.park_interval == expected_iv
		for _ in 0 .. (expected_iv - 1) {
			assert ctrl.decide() == 0
		}
		assert ctrl.decide() == 6
		ctrl.observe(6, 0, 50.0) // round 1 catch-up
		assert ctrl.decide() == 6
		ctrl.observe(6, 0, 25.0) // round 2 steady-state still loses
		assert ctrl.parked
	}
	assert ctrl.park_interval == 128

	// Winning steady-state round 2 unparks and resets interval to 16.
	for _ in 0 .. 127 {
		assert ctrl.decide() == 0
	}
	assert ctrl.decide() == 6
	ctrl.observe(6, 1, 40.0) // round 1 catch-up
	assert ctrl.decide() == 6
	ctrl.observe(6, 6, 12.0) // round 2 steady-state wins: 7/12 = 0.583 > 1/10 = 0.1
	assert !ctrl.parked
	assert ctrl.park_interval == adaptive_probe_min_interval

	// Stalest-depth re-pricing every 256 active decisions.
	mut rep := new_adaptive_depth_controller(4)
	rep.alpha_ema = 0.85
	rep.trials = 50
	rep.observe(0, 0, 10.0)
	rep.decisions = 255
	// Mark depths 1, 2, 4 as recently seen; leave depth 3 stalest (last_seen=0).
	rep.depth_last_seen[1] = 250
	rep.depth_last_seen[2] = 251
	rep.depth_last_seen[3] = 0
	rep.depth_last_seen[4] = 254
	assert rep.decide() == 3
}

fn test_staircase_verify_cut_tile_boundaries_and_q_calibration() {
	mut qcal := new_q_calibration()
	// Empty tree returns single root row.
	empty := staircase_verify_cut([]f64{}, &qcal, StaircaseCutConfig{})
	assert empty.tile_rows == 1 && empty.kept_draft_nodes == 0

	// 31 high-probability draft nodes with gently rising tile latencies -> selects tile 32 (31 nodes).
	high_probs := []f64{len: 31, init: 0.75}
	flat_cfg := StaircaseCutConfig{
		verify_ms: [10.0, 10.3, 10.7, 11.1]!
		draft_ms:  0.4
		commit_ms: 0.2
	}
	cut_high := staircase_verify_cut(high_probs, &qcal, flat_cfg)
	assert cut_high.tile_rows == 32
	assert cut_high.kept_draft_nodes == 31
	expected_high_tps := (1.0 + 31.0 * 0.75) / (11.1 + 0.4 + 0.2)
	assert math.abs(cut_high.tokens_per_ms - expected_high_tps) < 1e-9

	// Steep latency jump after tile 16 and weak tail -> selects tile 16 (15 nodes).
	mut decaying := []f64{len: 31, init: 0.05}
	for i in 0 .. 15 {
		decaying[i] = 0.80
	}
	cliff_cfg := StaircaseCutConfig{
		verify_ms: [10.0, 10.4, 18.0, 26.0]!
		draft_ms:  0.4
		commit_ms: 0.2
	}
	cut_mid := staircase_verify_cut(decaying, &qcal, cliff_cfg)
	assert cut_mid.tile_rows == 16
	assert cut_mid.kept_draft_nodes == 15

	// Online QCalibration penalizes overconfident predictions -> shifts cut from tile 16 down to tile 8.
	steep_cfg := StaircaseCutConfig{
		verify_ms: [10.0, 19.0, 30.0, 45.0]!
		draft_ms:  0.4
		commit_ms: 0.2
	}
	cut_before_cal := staircase_verify_cut(high_probs, &qcal, steep_cfg)
	assert cut_before_cal.tile_rows == 16
	for _ in 0 .. 25 {
		qcal.observe(10.0, 2.0)
	}
	assert qcal.scale < 0.30
	cut_cal := staircase_verify_cut(high_probs, &qcal, steep_cfg)
	assert cut_cal.tile_rows == 8
	assert cut_cal.kept_draft_nodes == 7
}

fn test_admit_batch_spec_candidates_crosses_tile_cliff() {
	// 4 requests, each with 4 draft positions.
	// Step-function GPU tile cliff:
	//   B <= 8  -> 100.0 steps/sec
	//   9..16   ->  74.0 steps/sec (dip at B=9, flat across 9..16)
	//   B > 16  ->  35.0 steps/sec
	req_probs := [
		[0.95, 0.90, 0.85, 0.20],
		[0.92, 0.88, 0.84, 0.15],
		[0.90, 0.86, 0.82, 0.10],
		[0.88, 0.84, 0.80, 0.10],
	]
	sps_cliff := fn (b int) f64 {
		if b <= 8 {
			return 100.0
		}
		if b <= 16 {
			return 74.0
		}
		return 35.0
	}

	res := admit_batch_spec_candidates(req_probs, sps_cliff)
	// At B=8 (4 drafts admitted): tau ~ 4 + 0.95+0.92+0.90+0.88 = 7.65, tput = 765.0.
	// At B=9 (5 drafts): tau ~ 8.505, tput = 8.505 * 74 = 629.37 (DIP! Early-break would stop at B=8).
	// At B=16 (12 drafts): tau ~ 13.09, tput = 13.09 * 74 = 968.6 > 765.0!
	assert res.total_batch_rows == 16, 'must cross B=9 cliff to reach B=16, got ${res.total_batch_rows}'
	assert res.admitted.len == 12
	assert res.throughput > 950.0
	// Every request must have a valid prefix depth (3 drafts each from the top 12 survival candidates).
	for r in 0 .. 4 {
		assert res.per_req_depth[r] == 3
	}

	// Tie-breaking check: identical c=1.0 across positions must still admit pos=0 before pos=1.
	ties := [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
	res_tie := admit_batch_spec_candidates(ties, fn (b int) f64 {
		return if b <= 4 { 100.0 } else { 1.0 }
	})
	assert res_tie.admitted.len == 2
	for c in res_tie.admitted {
		assert c.pos == 0
	}
}

fn test_prompt_spec_strategy_sketch_and_latency_debt_cooldown_retire() {
	// 1. Repetitive boilerplate -> .ngram.
	mut rep_toks := []u32{cap: 128}
	pattern := [u32(400), 401, 402, 403, 404, 405, 406, 407]
	for i in 0 .. 128 {
		rep_toks << pattern[i % pattern.len]
	}
	f_ngram := classify_prompt_spec_strategy(rep_toks)
	assert f_ngram.strategy == .ngram
	assert f_ngram.bigram_hit_rate > 0.80
	assert f_ngram.repeat_ratio > 0.85

	// 2. High-entropy dense digit/punctuation noise -> .plain.
	mut noise_toks := []u32{cap: 40}
	// Distinct ASCII digit/punct IDs in 33..64 (32 unique) + 91..96 (6 unique) + 123..126 (4 unique) = 42 unique.
	for id := u32(33); id <= 64; id++ {
		noise_toks << id
	}
	for id := u32(91); id <= 96; id++ {
		noise_toks << id
	}
	f_plain := classify_prompt_spec_strategy(noise_toks)
	assert f_plain.strategy == .plain
	assert f_plain.digit_punct_density > 0.95
	assert f_plain.bigram_hit_rate < 0.05

	// 3. Diverse prose (> 512 tokens to exercise trailing-512 cap) -> .draft.
	mut prose := []u32{cap: 700}
	for i in 0 .. 700 {
		prose << u32(2000 + i)
	}
	f_draft := classify_prompt_spec_strategy(prose)
	assert f_draft.sampled_tokens == prompt_sketch_max_tokens
	assert f_draft.strategy == .draft

	// 4. LatencyDebtGuard: 3-round cooldown, debt payoff, and retire on second strike.
	mut g := new_latency_debt_guard()
	assert g.should_allow_spec()
	// Plain step = 1000 us. Spec step = 1500 us with 0 matched -> +500 us debt per round.
	g.observe(1500.0, 0, 1000.0)
	assert math.abs(g.debt_us - 500.0) < 1e-9
	assert g.should_allow_spec()
	g.observe(1500.0, 0, 1000.0)
	assert math.abs(g.debt_us - 1000.0) < 1e-9
	assert g.should_allow_spec()
	g.observe(1500.0, 0, 1000.0)
	assert math.abs(g.debt_us - 1500.0) < 1e-9
	assert !g.retired
	// 3-round cooldown blocks 3 calls, then re-enables.
	assert !g.should_allow_spec()
	assert !g.should_allow_spec()
	assert !g.should_allow_spec()
	assert g.should_allow_spec()

	// Profitable round (3 matched => 4*1000 = 4000 us budget vs 1600 us elapsed) pays off debt.
	g.observe(1600.0, 3, 1000.0)
	assert g.debt_us == 0.0
	assert g.debt_streak == 0

	// Second 3-round debt streak triggers permanent retire.
	for _ in 0 .. 3 {
		g.observe(1800.0, 0, 1000.0)
	}
	assert g.retired
	assert !g.should_allow_spec()
	assert !g.should_allow_spec()
}

fn test_verify_mode_chooser_per_bit_length_bucket_explore_and_sliding_window() {
	mut chooser := new_verify_mode_chooser()
	// First EXPLORE=16 probes in bucket bit_length(4)=3 alternate single_block / multi_block_hier.
	for i in 0 .. verify_mode_explore {
		expected_mode := if (i & 1) == 0 {
			VerifyMode.single_block
		} else {
			VerifyMode.multi_block_hier
		}
		m := chooser.choose(4)
		assert m == expected_mode
		tps := if m == .multi_block_hier { 1400.0 } else { 900.0 }
		chooser.observe(5, m, tps) // 4 and 5 share bit_length == 3
	}
	// After 16 probes, bucket 3 picks multi_block_hier; bucket 1 (batch_n=1) is still exploring.
	assert chooser.choose(6) == .multi_block_hier
	assert chooser.choose(1) == .single_block

	// Sliding window W=32: push 32 new single_block wins (1800 tps) and 32 slower multi_block (950 tps).
	for _ in 0 .. verify_mode_window {
		chooser.observe(4, .single_block, 1800.0)
		chooser.observe(4, .multi_block_hier, 950.0)
	}
	assert chooser.choose(7) == .single_block
}

fn test_spec_controller_metacontroller_integration() {
	mut sc := new_spec_controller(8, true, true)
	mut sam := replay.new_replay_sam(1024)
	// Feed plain and spec observations through SpeculationController.observe.
	sc.observe(.plain, 0, 0, 10.0)
	sc.observe(.dflash, 4, 4, 12.0)
	sc.observe(.plain, 0, 0, 10.0)
	sc.observe(.dflash, 6, 5, 13.0)
	assert sc.last_marginal_cost_ms > 0.0
	assert sc.q_cal.observations >= 2

	// Dispatch .meta_plan through SpeculationController.execute_pipeline_mode.
	mut prompt := []u32{cap: 64}
	for i in 0 .. 64 {
		prompt << u32(100 + (i % 6))
	}
	out := sc.execute_pipeline_mode(DraftPipelineRequest{
		mode:            .meta_plan
		prompt_tokens:   prompt
		tree_node_probs: []f64{len: 16, init: 0.8}
		staircase_cfg:   StaircaseCutConfig{}
		batch_req_probs: [[0.9, 0.8], [0.85, 0.7]]
	}, mut sam) or { panic(err) }
	assert out.executed
	assert out.mode == .meta_plan
	assert out.meta_plan.prompt_sketch.strategy == .ngram
	assert sc.prompt_strategy == .ngram
	assert out.meta_plan.adaptive_depth >= 1
	assert out.meta_plan.staircase.tile_rows in [8, 16, 24, 32]
	assert out.meta_plan.batch_admission.total_batch_rows >= 2
	assert out.meta_plan.debt_allows_spec
	assert out.meta_plan.marginal_cost_ms > 0.0

	// High-entropy digit/punct prompt classifies to .plain, disabling debt_allows_spec
	// and persisting across an empty-prompt follow-up .meta_plan call.
	mut noise := []u32{cap: 38}
	for id := u32(33); id <= 64; id++ {
		noise << id
	}
	for id := u32(91); id <= 96; id++ {
		noise << id
	}
	out_plain := sc.execute_pipeline_mode(DraftPipelineRequest{
		mode:          .meta_plan
		prompt_tokens: noise
	}, mut sam) or { panic(err) }
	assert sc.prompt_strategy == .plain
	assert !out_plain.meta_plan.debt_allows_spec
	out_follow := sc.execute_pipeline_mode(DraftPipelineRequest{
		mode: .meta_plan
	}, mut sam) or { panic(err) }
	assert sc.prompt_strategy == .plain
	assert !out_follow.meta_plan.debt_allows_spec

	// VerifyModeChooser.choose reads cached VerifyModeBucket.active_mode post-explore.
	mut vc := new_verify_mode_chooser()
	for i in 0 .. verify_mode_explore {
		if (i & 1) == 0 {
			vc.observe(4, .single_block, 100.0)
		} else {
			vc.observe(4, .multi_block_hier, 250.0)
		}
	}
	b := verify_bucket_idx(4)
	assert vc.buckets[b].active_mode == .multi_block_hier
	assert vc.choose(4) == .multi_block_hier
	vc.buckets[b].active_mode = .single_block
	assert vc.choose(4) == .single_block
}
