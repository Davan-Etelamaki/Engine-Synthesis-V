// Scope: Speculative controller hysteresis, sticky replay follow, and staircut tree merging.
// Targets: SpecController Schmitt trigger, probe budget, sticky follow bursts up to 1023, and template reset.
// Invariants: high acceptance stays armed, low acceptance probes boundedly, and relock survives appends.
module control

import draft.replay
import draft.template
import math

fn test_spec_controller_high_accept_stays_armed() {
	mut sc := new_spec_controller(8, true, true)
	assert sc.spec_armed

	// Establish plain decode baseline D ~ 10 ms.
	for _ in 0 .. 10 {
		sc.observe(.plain, 0, 0, 10.0)
	}
	// High acceptance on DFlash keeps speculation armed and selects wide draft.
	for _ in 0 .. 20 {
		sc.observe(.dflash, 6, 6, 13.5)
	}
	assert sc.spec_armed
	dec := sc.recommend(1, false, 0)
	assert dec.policy == .dflash
	assert dec.draft_width >= 4 && dec.draft_width <= 8
	assert dec.expected_tok_per_ms > (1.0 / sc.base_decode_ms)

	// MTP-only controller selects .mtp when armed.
	mut sc_mtp := new_spec_controller(6, false, true)
	for _ in 0 .. 15 {
		sc_mtp.observe(.mtp, 4, 4, 12.5)
	}
	dec_mtp := sc_mtp.recommend(1, false, 0)
	assert dec_mtp.policy == .mtp
	assert dec_mtp.draft_width >= 2 && dec_mtp.draft_width <= 6
}

fn test_spec_controller_low_accept_schmitt_trigger_and_probe_budget() {
	mut sc := new_spec_controller(8, false, true)
	for _ in 0 .. 5 {
		sc.observe(.plain, 0, 0, 10.0)
	}
	// Repeated zero-accept steps drop E_acc below 0.90 * e* -> Schmitt trigger disarms.
	for _ in 0 .. 25 {
		sc.observe(.mtp, 4, 0, 14.0)
	}
	assert !sc.spec_armed

	// Over 500 disarmed recommend calls, probe budget must stay <= 0.4% (<= 2 probes).
	mut probes := 0
	mut plains := 0
	for _ in 0 .. 500 {
		dec := sc.recommend(1, false, 0)
		if dec.policy == .plain {
			assert dec.draft_width == 0
			plains++
		} else {
			assert dec.policy == .mtp
			assert dec.draft_width == 1
			probes++
		}
	}
	assert probes == 2, 'expected exactly 2 probes in 500 steps (0.4%), got ${probes}'
	assert plains == 498

	// Recovery: observing high acceptance pushes E_acc >= 1.10 * e* -> re-arms.
	for _ in 0 .. 25 {
		sc.observe(.mtp, 4, 4, 12.0)
	}
	assert sc.spec_armed
	dec_rec := sc.recommend(1, false, 0)
	assert dec_rec.policy == .mtp
	assert dec_rec.draft_width >= 2
}

fn test_spec_controller_lookup_burst_and_plain_only() {
	mut sc := new_spec_controller(8, false, true)
	// Even when neural speculation is disarmed, a lookup match selects .lookup.
	for _ in 0 .. 25 {
		sc.observe(.mtp, 4, 0, 14.0)
	}
	assert !sc.spec_armed
	dec_l := sc.recommend(1, true, 24)
	assert dec_l.policy == .lookup
	assert dec_l.draft_width == 8
	assert dec_l.expected_tok_per_ms > (1.0 / sc.base_decode_ms)

	mut sc_wide := new_spec_controller(128, false, true)
	dec_w := sc_wide.recommend(1, true, 100)
	assert dec_w.policy == .lookup
	assert dec_w.draft_width == 63

	// No drafters and no lookup match -> .plain.
	mut sc_none := new_spec_controller(8, false, false)
	dec_p := sc_none.recommend(1, false, 0)
	assert dec_p.policy == .plain
	assert dec_p.draft_width == 0
}

fn test_replay_sam_sticky_follow_relock_and_burst() {
	mut sam := replay.new_replay_sam(4096)
	mut corpus := []u32{cap: 640}
	for i in 0 .. 640 {
		corpus << u32(1000 + i)
	}
	sam.ingest(corpus)

	// 1. Cold hit with 4-token anchor corpus[16..20] -> proposes up to 63 tokens (corpus[20..83]).
	m1 := sam.match_sticky_follow(corpus[16..20], 255)
	assert m1.matched == 4
	assert m1.draft.len == 63
	assert m1.draft[0] == u32(1020)
	assert m1.draft[62] == u32(1082)
	assert sam.follow_streak == 1
	assert sam.follow_pos == 83

	// 2. Sticky continuation #2: follow_streak == 2 -> 63-token burst (83..146).
	m2 := sam.match_sticky_follow(corpus[79..83], 255)
	assert m2.draft.len == 63
	assert m2.draft[0] == u32(1083)
	assert m2.draft[62] == u32(1145)
	assert sam.follow_streak == 2
	assert sam.follow_pos == 146

	// 3. Sticky continuation #3: follow_streak == 3 -> ramps to 127-token copy-row burst (146..273).
	m3 := sam.match_sticky_follow(corpus[142..146], 255)
	assert m3.draft.len == 127
	assert m3.draft[0] == u32(1146)
	assert m3.draft[126] == u32(1272)
	assert sam.follow_streak == 3
	assert sam.follow_pos == 273

	// 4. Sticky continuation #4: follow_streak == 4 -> ramps to 255-token copy-row burst (273..528).
	m4 := sam.match_sticky_follow(corpus[269..273], 255)
	assert m4.draft.len == 255
	assert m4.draft[0] == u32(1273)
	assert m4.draft[254] == u32(1527)
	assert sam.follow_streak == 4
	assert sam.follow_pos == 528

	// 5. Forward edit re-lock within +96: jump +60 tokens ahead to 588 (anchor 584..588).
	m5 := sam.match_sticky_follow(corpus[584..588], 64)
	assert m5.draft.len == 52
	assert m5.draft[0] == u32(1588)
	assert sam.follow_streak == 5
	assert sam.follow_pos == 640

	// 6. Backward edit re-lock within -96: jump -80 tokens back to 560 (anchor 556..560).
	m6 := sam.match_sticky_follow(corpus[556..560], 64)
	assert m6.draft.len == 64
	assert m6.draft[0] == u32(1560)
	assert sam.follow_streak == 6
	assert sam.follow_pos == 624

	// 7. Miss on unseen tokens resets follow_pos and follow_streak.
	miss := sam.match_sticky_follow([u32(99991), 99992, 99993, 99994], 64)
	assert miss.draft.len == 0
	assert sam.follow_pos == -1
	assert sam.follow_streak == 0
}

fn test_replay_sam_sticky_follow_appended_stream() {
	mut sam := replay.new_replay_sam(4096)
	mut seq := []u32{cap: 160}
	for i in 0 .. 120 {
		seq << u32(2000 + i)
	}
	// Append a 6-token suffix matching offset 10..16 -> SAM hits at 16.
	for i in 10 .. 16 {
		seq << u32(2000 + i)
	}
	sam.ingest(seq)
	m1 := sam.match_sticky_follow(seq[seq.len - 6..], 32)
	assert m1.matched >= 6
	assert m1.draft.len == 32
	assert m1.draft[0] == u32(2016)
	assert sam.follow_streak == 1
	assert sam.follow_pos == 48
}

fn test_prob_deciles_and_staircut_merged_tree() {
	mut pd := new_prob_deciles()
	// Prior midpoint for bin 8 (~0.85)
	p0 := pd.calibrate(f32(0.85))
	assert p0 > f32(0.8) && p0 < f32(0.9)
	// Observe 20 rejections in bin 8 -> calibrated hit rate drops sharply
	for _ in 0 .. 20 {
		pd.observe(f32(0.85), false)
	}
	assert pd.calibrate(f32(0.85)) < f32(0.25)

	// Fresh deciles for merged DFlash2-spine + sibling + suffix admission
	pd2 := new_prob_deciles()
	plan := staircut_admit_merged_tree(
		[u32(10), 11, 12],
		[f32(0.95), 0.85, 0.75],
		[u32(20), 21],
		[i32(0), 1],
		[f32(0.45), 0.05],
		[u32(30), 31],
		f32(0.85),
		&pd2,
		f32(0.08),
		15,
	)
	// Spine (3) + high-EV sibling (1) + suffix chain (2) = 6 nodes; low-EV 0.05 sibling rejected
	assert plan.tokens.len == 6
	assert plan.tokens[0] == u32(10)
	assert plan.tokens[3] == u32(20)
	assert plan.tokens[4] == u32(30)
	assert plan.ev > f32(1.0)

	// Sibling with parent == toks.len (3) must be rejected (kills >= -> > boundary mutant).
	plan_oob := staircut_admit_merged_tree(
		[u32(10), 11, 12],
		[f32(0.95), 0.85, 0.75],
		[u32(99)],
		[i32(3)],
		[f32(0.95)],
		[]u32{},
		f32(0.0),
		&pd2,
		f32(0.05),
		15,
	)
	assert plan_oob.tokens.len == 3 && u32(99) !in plan_oob.tokens
}

fn test_template_extrap_tensorfold_exp_doubling_and_reset() {
	mut te := template.TemplateExtrapolator{
		cap: 63
	}
	// 100% accept ramps cleanly and doubles 255 -> 511 -> 1023
	te.observe(63, 63, 1023)
	assert te.cap == 511 && te.streak == 1
	te.observe(255, 255, 1023)
	assert te.cap == 511 && te.streak == 2
	te.observe(511, 511, 1023)
	assert te.cap == 1023 && te.streak == 3
	// Mismatch on 1023 (acc=755) must NOT stay at 1023: clamps to 255
	te.observe(1023, 755, 1023)
	assert te.cap == 255 && te.streak == 1
	// Small mismatch resets cleanly to 63
	te.observe(255, 17, 1023)
	assert te.cap == 63 && te.streak == 0
}

fn test_replay_sam_sticky_follow_1023_burst() {
	mut sam := replay.new_replay_sam(4096)
	mut corpus := []u32{cap: 2500}
	for i in 0 .. 2500 {
		corpus << u32(5000 + i)
	}
	sam.ingest(corpus)
	// Seed follow_pos at 20 -> streak 1
	m1 := sam.match_sticky_follow(corpus[16..20], 1023)
	assert m1.draft.len == 63 && sam.follow_streak == 1
	// streak 2 -> 255
	m2 := sam.match_sticky_follow(corpus[79..83], 1023)
	assert m2.draft.len == 255 && sam.follow_streak == 2
	// streak 3 -> 511
	m3 := sam.match_sticky_follow(corpus[334..338], 1023)
	assert m3.draft.len == 511 && sam.follow_streak == 3
	// streak 4 -> 1023
	m4 := sam.match_sticky_follow(corpus[845..849], 1023)
	assert m4.draft.len == 1023 && sam.follow_streak == 4
}

fn test_spec_controller_zero_stale_probe_interval_never_probes() {
	// stale_probe_interval == 0 disables stale probing entirely. Armed mode with
	// best_w < max_width must increment the below-max counter and keep best_w,
	// not reset the counter and force best_w + 1.
	mut sc := new_spec_controller(4, false, true)
	sc.q = []f64{len: 4, init: 0.05}
	sc.stale_probe_interval = 0
	assert sc.spec_armed
	dec := sc.recommend(1, false, 0)
	assert dec.policy == .mtp
	assert dec.draft_width == 1, 'zero stale interval must keep best width 1, got ${dec.draft_width}'
	assert sc.steps_below_max_width == 1
	assert dec.expected_tok_per_ms == (1.0 + sc.expected_extra_tokens(1)) / sc.predict_step_ms(.mtp, 1, 1)

	// Positive interval still probes at the exact boundary: interval 2 yields
	// width 1 on the first step and probes width 2 on the second.
	mut sc2 := new_spec_controller(4, false, true)
	sc2.q = []f64{len: 4, init: 0.05}
	sc2.stale_probe_interval = 2
	d1 := sc2.recommend(1, false, 0)
	assert d1.policy == .mtp && d1.draft_width == 1
	assert sc2.steps_below_max_width == 1
	d2 := sc2.recommend(1, false, 0)
	assert d2.policy == .mtp && d2.draft_width == 2
	assert sc2.steps_below_max_width == 0
}

fn test_spec_controller_base_decode_ms_floor_clamp() {
	// Plain EMA updates must clamp base_decode_ms at the 0.1 ms floor when
	// tiny step latencies pull the EMA below 0.1, while leaving normal >0.1 ms
	// latencies unclamped.
	mut sc := new_spec_controller(4, false, true)
	sc.base_decode_ms = 0.10
	sc.observe(.plain, 0, 0, 0.05)
	assert sc.base_decode_ms == 0.1, 'expected base_decode_ms floor clamp 0.1, got ${sc.base_decode_ms}'

	mut sc_hi := new_spec_controller(4, false, true)
	sc_hi.base_decode_ms = 10.0
	sc_hi.observe(.plain, 0, 0, 10.0)
	assert sc_hi.base_decode_ms > 9.9 && sc_hi.base_decode_ms < 10.1

	// Exact max_width boundary: when all positions have 1.0 acceptance and low
	// marginal verify cost, best_neural_width must evaluate and pick w == max_width.
	mut sc_max := new_spec_controller(4, true, false)
	sc_max.base_decode_ms = 10.0
	sc_max.gamma = 0.01
	sc_max.dflash_draft_cost_ms = 0.01
	sc_max.q = [1.0, 1.0, 1.0, 1.0]
	dec_max := sc_max.recommend(1, false, 0)
	assert dec_max.policy == .dflash && dec_max.draft_width == 4
}

fn test_row_cost_learner_boundaries() {
	// Decay boundary: decay == 0.5 must fall back to 0.96, not use 0.5.
	mut r_dec := RowCostLearner{
		decay: 0.5
	}
	assert r_dec.observe(0, 10.0)
	assert r_dec.observe(0, 10.0)
	// With d=0.96: w_sum = 1.0*0.96 + 1.0 = 1.96 (with d=0.5 it would be 1.5).
	assert r_dec.w_sum > 1.90 && r_dec.w_sum < 2.0

	// Zero-slope boundary: constant latency across x=0 and x=4 yields beta==0, se_beta==0;
	// strict beta > 0.0 gate must keep ols_valid == false.
	mut r_flat := RowCostLearner{}
	for _ in 0 .. 4 {
		assert r_flat.observe(0, 10.0)
	}
	for _ in 0 .. 4 {
		assert r_flat.observe(4, 10.0)
	}
	assert !r_flat.ols_valid

	// claim_dflash_prime must return none when has_dflash==true but spec_armed==false
	// (kills || -> && mutation on !sc.has_dflash || !sc.spec_armed).
	mut sc_df := new_spec_controller(4, true, false)
	assert sc_df.park_dflash_prefill(1, 32, 4, u64(1024), u64(0x1234), i64(100), 1)
	sc_df.spec_armed = false
	assert sc_df.claim_dflash_prime(1, u64(0x1234)) == none
}

fn test_spec_controller_econ_gate_and_latency_debt_live_parking_and_reprobe() {
	// 1. SpecEconGate 64-round >5% loss parks live recommend() to width 0, then re-probes after 64 off-rounds.
	mut sc := new_spec_controller(8, true, true)
	for _ in 0 .. 16 {
		sc.observe(.plain, 0, 0, 10.0)
	}
	// Feed 64 losing rounds (18 ms for 1 token vs 10 ms W=1 baseline) while keeping spec_armed=true
	// so we isolate the live econ_gate parking path.
	for _ in 0 .. 64 {
		sc.observe(.dflash, 4, 0, 18.0)
		if sc.econ_gate.state == .disabled {
			break
		}
	}
	sc.spec_armed = true
	assert sc.econ_gate.state == .disabled
	dec_park := sc.recommend(1, false, 0)
	assert dec_park.policy == .plain && dec_park.draft_width == 0
	dec_det_park := sc.recommend_deterministic(1, false, 0)
	assert dec_det_park.policy == .plain && dec_det_park.draft_width == 0

	// Reset latency debt and advance 64 off-rounds -> econ_gate transitions to .probing and resumes drafting.
	sc.latency_debt = new_latency_debt_guard()
	sc.adaptive_depth.parked = false
	sc.adaptive_depth.alpha_ema = 0.85
	for _ in 0 .. econ_gate_off_rounds {
		sc.observe(.plain, 0, 0, 10.0)
	}
	assert sc.econ_gate.state == .probing
	dec_probe := sc.recommend(1, false, 0)
	assert dec_probe.policy == .dflash && dec_probe.draft_width >= 1

	// 2. LatencyDebtGuard 3-round cooldown parks live recommend() to width 0, then resumes.
	mut sc_debt := new_spec_controller(8, true, true)
	for _ in 0 .. 10 {
		sc_debt.observe(.plain, 0, 0, 10.0)
	}
	for _ in 0 .. 3 {
		sc_debt.observe(.dflash, 4, 0, 15.0)
	}
	sc_debt.spec_armed = true
	sc_debt.adaptive_depth.parked = false
	assert sc_debt.latency_debt.cooldown_rounds == 3
	for _ in 0 .. 3 {
		d_cd := sc_debt.recommend(1, false, 0)
		assert d_cd.policy == .plain && d_cd.draft_width == 0
	}
	// After 3 cooldown rounds expire, live recommend() resumes drafting.
	d_resume := sc_debt.recommend(1, false, 0)
	assert d_resume.policy == .dflash && d_resume.draft_width >= 1

	// 3. AdaptiveDepthController parked state in recommend_deterministic:
	//    probe_round == 0 must park to .plain (width 0); probe_round == 1 must allow probing.
	sc_debt.adaptive_depth.parked = true
	sc_debt.adaptive_depth.probe_round = 0
	d_ad_park := sc_debt.recommend_deterministic(1, false, 0)
	assert d_ad_park.policy == .plain && d_ad_park.draft_width == 0
	sc_debt.adaptive_depth.probe_round = 1
	d_ad_probe := sc_debt.recommend_deterministic(1, false, 0)
	assert d_ad_probe.policy == .dflash && d_ad_probe.draft_width >= 1
}

fn test_spec_controller_marginal_ring_staircase_and_decision_metadata() {
	// 1. Tile-boundary refinement via marginal_ring + staircase_verify_cut.
	mut sc := new_spec_controller(12, true, true)
	for _ in 0 .. 8 {
		sc.observe(.plain, 0, 0, 10.0)
		sc.observe(.dflash, 4, 4, 14.0) // marginal slope = 1.0 ms/row -> steep tile-16 cost
	}
	assert sc.marginal_ring.ema.initialized && sc.marginal_ring.count >= 6
	// Strong positions 0..6, weak tail 7..11: crossing tile 8 (7 nodes) to tile 16 (15 rows) loses throughput.
	sc.q = [0.95, 0.92, 0.90, 0.88, 0.85, 0.82, 0.80, 0.05, 0.05, 0.05, 0.05, 0.05]
	sc.spec_armed = true
	// After 16 observations, econ_gate is on an anchor calibration round (rounds % 16 == 0):
	// recommend() must return .plain with draft_width == 0 so calibration probes run.
	anchor_dec := sc.recommend(1, false, 0)
	assert anchor_dec.policy == .plain && anchor_dec.draft_width == 0
	sc.observe(.plain, 0, 0, 10.0)
	dec := sc.recommend(1, false, 0)
	assert dec.policy == .dflash
	assert dec.draft_width <= 7

	// 2. Live SpecDecision exposes verify_mode_chooser and drafter_arb decisions without .meta_plan.
	v_rows := 1 + dec.draft_width
	for _ in 0 .. verify_mode_explore {
		m := sc.verify_mode_chooser.choose(v_rows)
		tps := if m == .multi_block_hier { 1600.0 } else { 800.0 }
		sc.verify_mode_chooser.observe(v_rows, m, tps)
	}
	for _ in 0 .. 5 {
		sc.drafter_arb.observe(2200, .cheap, 1.0)
	}
	assert sc.drafter_arb.trigger_shadow_probe(2200)
	for _ in 0 .. arb_shadow_probe_steps {
		sc.drafter_arb.observe(2200, .mtp, 1.4)
	}
	dec_meta := sc.recommend_deterministic(1, false, 0)
	assert dec_meta.verify_mode == .multi_block_hier
	assert dec_meta.drafter_kind == .mtp
}

fn test_spec_controller_nan_inf_guards_and_anchor_round() {
	mut rcl := RowCostLearner{}
	assert rcl.observe(0, 10.0)
	assert !rcl.observe(2, math.nan())
	assert !rcl.observe(2, math.inf(1))
	assert !rcl.observe(2, math.inf(-1))
	assert !math.is_nan(rcl.w_sum) && !math.is_nan(rcl.wy_sum) && !math.is_nan(rcl.plain_ema_ms)

	mut sc := new_spec_controller(8, true, true)
	sc.spec_armed = true
	for _ in 0 .. 16 {
		sc.observe(.dflash, 2, 2, 10.0)
	}
	// Round 16 is an econ_gate anchor round: mutating recommend() calibrates with .plain,
	// while frozen recommend_deterministic() must not deadlock on transient anchor state.
	assert sc.recommend(1, false, 0).policy == .plain
	assert sc.recommend_deterministic(1, false, 0).policy == .dflash
	// Advance past round-16 anchor before checking latency_debt cooldown/retired and econ disabled.
	sc.observe(.dflash, 2, 2, 10.0)
	sc.latency_debt.cooldown_rounds = 3
	sc.latency_debt.retired = false
	assert sc.recommend(1, false, 0).policy == .plain
	assert sc.recommend_deterministic(1, false, 0).policy == .dflash
	sc.latency_debt.retired = true
	assert sc.recommend(1, false, 0).policy == .plain
	assert sc.recommend_deterministic(1, false, 0).policy == .plain
	sc.latency_debt.retired = false
	sc.latency_debt.cooldown_rounds = 0
	prev_econ_state := sc.econ_gate.state
	sc.econ_gate.state = .disabled
	assert sc.recommend(1, false, 0).policy == .plain
	assert sc.recommend_deterministic(1, false, 0).policy == .plain
	sc.econ_gate.state = prev_econ_state

	// NaN and +/-Inf step_ms must not poison base_decode_ms, gamma, or row_cost_learner.
	sc.observe(.plain, 0, 0, math.nan())
	sc.observe(.dflash, 2, 1, math.inf(1))
	sc.observe(.dflash, 2, 1, math.inf(-1))
	assert !math.is_nan(sc.base_decode_ms) && !math.is_inf(sc.base_decode_ms, 0)
	assert !math.is_nan(sc.gamma) && !math.is_inf(sc.gamma, 0)

	// NaN and +/-Inf probabilities must be rejected in update_calibration and calibrate_prob.
	sc.update_calibration([math.nan(), math.inf(1), math.inf(-1), 0.7], 3)
	assert !math.is_nan(sc.obs_pred_ema) && !math.is_nan(sc.bi_cal.platt_a)
		&& !math.is_nan(sc.bi_cal.platt_b)
	assert sc.calibrate_prob(math.nan()) == 0.0
	assert sc.calibrate_prob(math.inf(1)) == 0.0
	assert sc.calibrate_prob(math.inf(-1)) == 0.0

	// Zero-proposed lookup observation must NOT enter the proposed > 0 branch (0/0 NaN guard).
	prev_lkp := sc.lookup_accept_ema
	sc.observe(.lookup, 0, 0, 10.0)
	assert !math.is_nan(sc.lookup_accept_ema) && sc.lookup_accept_ema == prev_lkp

	// Zero step_ms must be ignored by the latency model (step_ms > 0.0 guard).
	prev_base := sc.base_decode_ms
	sc.observe(.plain, 0, 0, 0.0)
	assert sc.base_decode_ms == prev_base
}

fn test_spec_controller_observe_at_pos_and_draft_cost_ema() {
	mut sc := new_spec_controller(8, true, true)
	sc.observe_at_pos(.mtp, 4, 3, 12.0, 128)
	assert sc.observations == 1
	assert sc.last_seq_pos == 128
	sc.observe_at_pos(.mtp, 4, 2, 10.0, -1)
	assert sc.observations == 2
	assert sc.last_seq_pos == 128

	// Invalid draft cost inputs are ignored.
	sc.observe_draft_cost(.mtp, 0.0, 4)
	sc.observe_draft_cost(.mtp, 4.0, 0)
	sc.observe_draft_cost(.mtp, math.nan(), 4)
	assert !sc.mtp_cost_measured

	// First valid sample seeds EMA directly; second blends with alpha=0.20.
	sc.observe_draft_cost(.mtp, 4.0, 2)
	assert sc.mtp_cost_measured
	assert math.abs(sc.mtp_draft_cost_ms - 2.0) < 1e-9
	sc.observe_draft_cost(.mtp, 14.0, 2)
	assert math.abs(sc.mtp_draft_cost_ms - 3.0) < 1e-9

	sc.observe_draft_cost(.dflash, 6.0, 3)
	assert sc.dflash_cost_measured && math.abs(sc.dflash_draft_cost_ms - 2.0) < 1e-9
	sc.observe_draft_cost(.lookup, 2.0, 4)
	assert sc.lookup_cost_measured && math.abs(sc.lookup_draft_cost_ms - 0.5) < 1e-9
}

fn test_spec_controller_record_tie_fallback_counters() {
	mut sc := new_spec_controller(4, true, false)
	// needs_fallback == false is a strict no-op.
	sc.record_tie_fallback(LogitTieCheck{
		needs_fallback: false
		is_nonfinite:   true
	})
	assert sc.tie_fallbacks == 0 && sc.tie_nonfinite_fallbacks == 0

	// Near-tie increments tie_fallbacks only.
	sc.record_tie_fallback(LogitTieCheck{
		needs_fallback: true
		is_nonfinite:   false
		delta:          0.05
	})
	assert sc.tie_fallbacks == 1 && sc.tie_nonfinite_fallbacks == 0

	// Non-finite increments both tie_fallbacks and tie_nonfinite_fallbacks.
	sc.record_tie_fallback(LogitTieCheck{
		needs_fallback: true
		is_nonfinite:   true
	})
	assert sc.tie_fallbacks == 2 && sc.tie_nonfinite_fallbacks == 1

	// compute_logit_tie_margin honors tie_guard_enabled=false even with close logits and tie_eps>0.
	close_logits := [f32(1.00), 0.99]
	chk_off := compute_logit_tie_margin(close_logits, false, f32(0.15))
	assert !chk_off.needs_fallback
	chk_on := compute_logit_tie_margin(close_logits, true, f32(0.15))
	assert chk_on.needs_fallback
	chk_nan := compute_logit_tie_margin([f32(1.0), 0.0], true, f32(math.nan()))
	assert chk_nan.is_nonfinite && chk_nan.needs_fallback
	chk_inf := compute_logit_tie_margin([f32(1.0), 0.0], true, f32(math.inf(1)))
	assert chk_inf.is_nonfinite && chk_inf.needs_fallback

	// Exact tie on top2 must preserve the first index (kills v > top2_v -> >= mutant).
	chk_tie2 := compute_logit_tie_margin([f32(5.0), 3.0, 3.0], true, f32(0.15))
	assert chk_tie2.top1_idx == 0 && chk_tie2.top2_idx == 1 && chk_tie2.delta == f32(2.0)

	// Exact boundary marginal_ring.count == 6 must trigger tile-boundary refinement (kills < 6 -> <= 6 mutant).
	mut sc_b := new_spec_controller(12, true, true)
	sc_b.observations = 8
	sc_b.q = [0.95, 0.92, 0.90, 0.88, 0.85, 0.82, 0.80, 0.05, 0.05, 0.05, 0.05, 0.05]
	sc_b.marginal_ring.ema.update(1.0)
	sc_b.marginal_ring.count = 6
	assert sc_b.refine_width_tile_boundary(.dflash, 12, 1) < 12
	sc_b.marginal_ring.count = 5
	assert sc_b.refine_width_tile_boundary(.dflash, 12, 1) == 12

	// Batch scaling must increase predicted step latency for batch_size > 1 (kills + 0.05 -> - 0.05 mutant).
	mut sc_bs := new_spec_controller(8, true, false)
	sc_bs.base_decode_ms = 10.0
	sc_bs.gamma = 0.06
	sc_bs.dflash_draft_cost_ms = 0.20
	ms_b1 := sc_bs.predict_step_ms(.dflash, 4, 1)
	ms_b3 := sc_bs.predict_step_ms(.dflash, 4, 3)
	assert ms_b3 > ms_b1
	assert math.abs(ms_b3 - 13.44) < 1e-9

	// Canonicalize -0.0 and clamp out-of-range ratios strictly to [+0.0, 1.0].
	mut pd_nz := new_prob_deciles()
	pd_nz.total[0] = f32(1.0)
	pd_nz.hits[0] = f32(-0.0)
	res_nz := pd_nz.calibrate(f32(0.0))
	assert res_nz == f32(0.0) && !math.signbit(f64(res_nz))
	pd_nz.hits[0] = f32(-0.1)
	assert pd_nz.calibrate(f32(0.0)) == f32(0.0)
	pd_nz.hits[0] = f32(1.5)
	assert pd_nz.calibrate(f32(0.0)) == f32(1.0)
}

fn test_execute_pipeline_mode_meta_plan_debt_and_strategy() {
	mut sam := replay.new_replay_sam(1024)
	mut sc := new_spec_controller(8, true, true)

	// Cell 1: allow=true, prompt_strategy=.draft -> debt_allows_spec=true (kills != -> ==).
	sc.prompt_strategy = .draft
	out1 := sc.execute_pipeline_mode(DraftPipelineRequest{
		mode: .meta_plan
	}, mut sam) or {
		assert false, err.msg()
		return
	}
	assert out1.executed && out1.mode == .meta_plan && out1.meta_plan.debt_allows_spec

	// Cell 2: allow=true, prompt_strategy=.plain -> debt_allows_spec=false (kills != -> == and && -> ||).
	sc.prompt_strategy = .plain
	out2 := sc.execute_pipeline_mode(DraftPipelineRequest{
		mode: .meta_plan
	}, mut sam) or {
		assert false, err.msg()
		return
	}
	assert !out2.meta_plan.debt_allows_spec

	// Cell 3: allow=false (retired), prompt_strategy=.draft -> debt_allows_spec=false (kills && -> ||).
	sc.prompt_strategy = .draft
	sc.latency_debt.retired = true
	out3 := sc.execute_pipeline_mode(DraftPipelineRequest{
		mode: .meta_plan
	}, mut sam) or {
		assert false, err.msg()
		return
	}
	assert !out3.meta_plan.debt_allows_spec

	// Cell 4: non-empty prompt classifying as .plain overrides .draft while allow=true.
	sc.latency_debt.retired = false
	sc.prompt_strategy = .draft
	mut noise := []u32{cap: 38}
	for id := u32(33); id <= 64; id++ {
		noise << id
	}
	for id := u32(91); id <= 96; id++ {
		noise << id
	}
	out4 := sc.execute_pipeline_mode(DraftPipelineRequest{
		mode:          .meta_plan
		prompt_tokens: noise
	}, mut sam) or {
		assert false, err.msg()
		return
	}
	assert out4.meta_plan.prompt_sketch.strategy == .plain
	assert sc.prompt_strategy == .plain
	assert !out4.meta_plan.debt_allows_spec
}
