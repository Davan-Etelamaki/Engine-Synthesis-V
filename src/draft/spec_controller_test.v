// Scope: Speculative controller hysteresis, sticky replay follow, and staircut tree merging.
// Targets: SpecController Schmitt trigger, probe budget, sticky follow bursts up to 1023, and template reset.
// Invariants: high acceptance stays armed, low acceptance probes boundedly, and relock survives appends.
module draft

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
	mut sam := new_replay_sam(4096)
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
	mut sam := new_replay_sam(4096)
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
}

fn test_template_extrap_tensorfold_exp_doubling_and_reset() {
	mut te := TemplateExtrapolator{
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
	mut sam := new_replay_sam(4096)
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
