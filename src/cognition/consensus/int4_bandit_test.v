// Pure-integer 832-byte int4 contextual-bandit MLP unit & oracle proofs.
// Targets: int4_bandit_byte_size, new_int4_contextual_bandit, infer_scores,
// select_arm, update_reward, encode_consensus_bandit_features, and live wiring
// via evaluate_lexical_consensus / evaluate_lexical_consensus_with_bandit.
module consensus

fn test_int4_bandit_fits_832_byte_l1_budget() {
	sz := int4_bandit_byte_size()
	assert sz > 0
	assert sz <= bandit_max_struct_bytes
	assert bandit_w1_bytes + bandit_w2_bytes + bandit_w3_bytes == 480
}

fn test_int4_nibble_pack_unpack_roundtrip_and_clamp() {
	mut b := new_int4_contextual_bandit()
	// Verify every int4 value in [-8..+7] across even and odd nibble slots.
	for i := 0; i < 16; i++ {
		w := i8(i - 8)
		b.set_w1(0, i, w)
		assert b.get_w1(0, i) == i32(w)
		b.set_w2(0, i, w)
		assert b.get_w2(0, i) == i32(w)
		b.set_w3(0, i, w)
		assert b.get_w3(0, i) == i32(w)
	}
	// Verify saturation clamping outside [-8..+7].
	b.set_w3(1, 0, i8(-120))
	b.set_w3(1, 1, i8(120))
	assert b.get_w3(1, 0) == i32(-8)
	assert b.get_w3(1, 1) == i32(7)
}

fn test_int4_bandit_matches_independent_integer_oracle() {
	b := new_int4_contextual_bandit()
	feats := [i8(90), 80, 70, 127, 10, 5, 20, 0, 75, 60, 32, 16, 70, -112, 107, 64]!

	// Independent reference calculation of 16 -> 24 -> 16 -> 12 integer MLP.
	mut ref_h1 := [24]i8{}
	for o := 0; o < 24; o++ {
		mut acc := i64(b.b1[o])
		for i := 0; i < 16; i++ {
			flat := o * 16 + i
			bv := b.w1[flat >> 1]
			nib := if (flat & 1) != 0 { (bv >> 4) & u8(0x0f) } else { bv & u8(0x0f) }
			acc += i64(i32(nib) - 8) * i64(feats[i])
		}
		if acc <= 0 {
			ref_h1[o] = 0
		} else {
			sc := (acc * i64(b.m1)) >> b.s1
			ref_h1[o] = if sc >= 127 { i8(127) } else { i8(sc) }
		}
	}
	mut ref_h2 := [16]i8{}
	for o := 0; o < 16; o++ {
		mut acc := i64(b.b2[o])
		for i := 0; i < 24; i++ {
			flat := o * 24 + i
			bv := b.w2[flat >> 1]
			nib := if (flat & 1) != 0 { (bv >> 4) & u8(0x0f) } else { bv & u8(0x0f) }
			acc += i64(i32(nib) - 8) * i64(ref_h1[i])
		}
		if acc <= 0 {
			ref_h2[o] = 0
		} else {
			sc := (acc * i64(b.m2)) >> b.s2
			ref_h2[o] = if sc >= 127 { i8(127) } else { i8(sc) }
		}
	}
	mut ref_scores := [12]i32{}
	for a := 0; a < 12; a++ {
		mut acc := i64(b.b3[a])
		for i := 0; i < 16; i++ {
			flat := a * 16 + i
			bv := b.w3[flat >> 1]
			nib := if (flat & 1) != 0 { (bv >> 4) & u8(0x0f) } else { bv & u8(0x0f) }
			acc += i64(i32(nib) - 8) * i64(ref_h2[i])
		}
		ref_scores[a] = i32(acc)
	}

	got := b.infer_scores(feats)
	for a := 0; a < 12; a++ {
		assert got[a] == ref_scores[a]
	}

	// Deterministic argmax with lowest-index tie-breaker.
	dec := b.select_arm(feats)
	assert dec.arm >= 0 && dec.arm < 12
	assert dec.score == got[dec.arm]
	for a := 0; a < 12; a++ {
		assert dec.score >= got[a]
		if a < dec.arm {
			assert dec.score > got[a]
		}
	}
}

fn test_int4_bandit_tie_break_and_online_reward_learning() {
	mut b := new_int4_contextual_bandit()
	// Zero out w3 and b3 to verify deterministic lowest-index tie-break -> arm 0.
	for i := 0; i < bandit_w3_bytes; i++ {
		b.w3[i] = u8(0x88)
	}
	for a := 0; a < bandit_num_arms; a++ {
		b.b3[a] = 0
	}
	feats := encode_consensus_bandit_features(4, 1, 4, 0, 0, 1000, false)
	assert b.select_arm(feats).arm == 0

	// Reward arm 7 strongly -> w3 weights and arm 7 score increase (kills `dw != 0` -> `==` on int4_bandit.v:297).
	mut w3_before_7 := [16]i32{}
	for i := 0; i < bandit_hidden2_dim; i++ {
		w3_before_7[i] = b.get_w3(7, i)
	}
	before_7 := b.infer_scores(feats)[7]
	for _ in 0 .. 12 {
		b.update_reward(feats, 7, 127) or { panic(err) }
	}
	mut w3_changed := false
	for i := 0; i < bandit_hidden2_dim; i++ {
		if b.get_w3(7, i) != w3_before_7[i] {
			w3_changed = true
		}
	}
	assert w3_changed, 'expected at least one arm-7 w3 weight to update when dw != 0'
	after_7 := b.infer_scores(feats)[7]
	assert after_7 > before_7
	assert b.select_arm(feats).arm == 7
	assert b.arm_counts[7] == 12
	assert b.total_updates == 12

	// Penalize arm 7 strongly -> score drops strictly below after_7.
	for _ in 0 .. 20 {
		b.update_reward(feats, 7, -127) or { panic(err) }
	}
	penalized_7 := b.infer_scores(feats)[7]
	assert penalized_7 < after_7

	// Fail-closed on invalid arm index.
	mut bad_low := false
	b.update_reward(feats, -1, 10) or { bad_low = true }
	assert bad_low
	mut bad_high := false
	b.update_reward(feats, 12, 10) or { bad_high = true }
	assert bad_high
}

fn test_int4_bandit_live_wired_into_lexical_consensus() {
	samples_agree := ['Paris', 'paris.', '  PARIS  ', 'Paris']
	res1 := evaluate_lexical_consensus(samples_agree, 0.5, 0.25) or { panic(err) }
	assert res1.bandit_arm >= 0 && res1.bandit_arm < bandit_num_arms

	mut bandit := new_int4_contextual_bandit()
	res2 := evaluate_lexical_consensus_with_bandit(samples_agree, 0.5, 0.25, mut bandit,
		i32(100)) or { panic(err) }
	assert res2.bandit_arm >= 0 && res2.bandit_arm < bandit_num_arms
	assert bandit.total_updates == 1
	assert bandit.arm_counts[res2.bandit_arm] == 1
}

fn test_int4_bandit_exploration_cvar_ddqn_and_per_replay() {
	mut b := new_int4_contextual_bandit()
	assert int4_bandit_byte_size() <= bandit_max_struct_bytes
	assert b.per_beta_q8 == bandit_per_beta_start_q8
	feats := encode_consensus_bandit_features(4, 2, 3, 250, 400, 750, true)

	// 1. UCB exploration favors unpulled arms over heavily pulled arm 0.
	for i := 0; i < bandit_w3_bytes; i++ {
		b.w3[i] = u8(0x88)
	}
	for a := 0; a < bandit_num_arms; a++ {
		b.b3[a] = 0
	}
	b.arm_counts[0] = 50
	b.total_updates = 50
	b.explore_cfg = bandit_explore_ucb_bit | u8(0x20)
	ucb_dec := b.select_arm(feats)
	assert ucb_dec.arm != 0, 'expected UCB exploration to prefer unpulled arm over arm 0'
	assert ucb_dec.scores[ucb_dec.arm] > ucb_dec.scores[0]

	// 2. Deterministic epsilon-greedy exploration diverges from greedy argmax arm 0 reproducibly.
	for i := 0; i < bandit_w3_bytes; i++ {
		b.w3[i] = u8(0x88)
	}
	for a := 0; a < bandit_num_arms; a++ {
		b.b3[a] = 0
	}
	b.b3[0] = 500
	b.explore_cfg = 0
	assert b.select_arm(feats).arm == 0, 'greedy argmax must pick arm 0'
	b.explore_cfg = bandit_explore_eps_bit | u8(0xf0) // eps_q8 = 240
	mut found_div := false
	for s := u32(1); s < u32(64); s++ {
		roll := xorshift32_pure(s ^ b.total_updates) & u32(0xff)
		pick := int(xorshift32_pure(s + b.total_updates + 1) % u32(bandit_num_arms))
		if roll < u32(240) && pick != 0 {
			b.rng_state = s
			found_div = true
			break
		}
	}
	assert found_div, 'failed to find epsilon-greedy seed diverging from arm 0'
	eps_a := b.select_arm(feats).arm
	eps_b := b.select_arm(feats).arm
	assert eps_a == eps_b && eps_a != 0 && eps_a < bandit_num_arms, 'expected deterministic explore != 0, got ${eps_a}/${eps_b}'

	// 3. Optional CVaR_alpha tail-risk selection penalizes arm with severe downside tail.
	b.explore_cfg = 0
	b.b3[0] = 40
	b.b3[1] = 35
	b.arm_tail_q7[0] = i8(-120)
	b.arm_tail_q7[1] = i8(0)
	b.cvar_alpha_q8 = 0
	assert b.select_arm(feats).arm == 0, 'risk-neutral mode must pick higher raw score arm 0'
	b.cvar_alpha_q8 = u8(128)
	assert b.select_arm(feats).arm == 1, 'CVaR tail-risk mode must avoid catastrophic-tail arm 0'
	b.update_reward(feats, 2, -127) or { panic(err) }
	assert b.arm_tail_q7[2] < 0, 'downside reward must lower arm tail tracker'

	// 4. Overflow-safe int_isqrt_u64 + PER IS weight monotonicity (0.4 -> 1.0) and exact endpoints.
	assert int_isqrt_u64(u64(0xffffffffffffffff)) == u64(4294967295)
	assert compute_per_is_weight_q8(100, 100, 102) == u16(256)
	assert compute_per_is_weight_q8(100, 10, 0) == u16(256)
	w_low_beta := compute_per_is_weight_q8(100, 10, bandit_per_beta_start_q8)
	w_high_beta := compute_per_is_weight_q8(100, 10, bandit_per_beta_end_q8)
	assert w_low_beta > w_high_beta && w_high_beta >= 1 && w_low_beta <= 256
	assert w_high_beta == u16((10 * 256) / 100)

	// 5. Analytical Double-DQN decoupling oracle (gamma_q8=0 vs gamma_q8=128).
	next_f := encode_consensus_bandit_features(4, 1, 4, 0, 0, 1000, false)
	mut b_d := new_int4_contextual_bandit()
	for i := 0; i < bandit_w3_bytes; i++ {
		b_d.w3[i] = u8(0x88)
	}
	for a := 0; a < bandit_num_arms; a++ {
		b_d.b3[a] = 0
	}
	b_d.b3[3] = 960 // online argmax picks arm 3 (Q=60)
	mut rep_d := &Int4BanditReplayState{
		next_features:      next_f
		has_next_features:  true
		target_initialized: true
		gamma_q8:           u8(0)
		replay_batch:       u8(0)
	}
	for i := 0; i < bandit_w3_bytes; i++ {
		rep_d.target_w3[i] = u8(0x88)
	}
	rep_d.target_b3[3] = 640 // target evaluates online arm 3 -> q_next_q7 = 40
	rep_d.target_b3[5] = 1600 // decoy arm 5 proves decoupled online selection
	b_d.replay = rep_d
	t_gamma0 := b_d.compute_ddqn_target_q7(20, next_f, rep_d)
	assert t_gamma0 == 20, 'gamma=0 must yield exact reward 20, got ${t_gamma0}'
	b_d.update_reward(feats, 0, 20) or { panic(err) }
	// Reset online head so call 1's arm-0 learning cannot overtake online arm-3 selection.
	for i := 0; i < bandit_w3_bytes; i++ {
		b_d.w3[i] = u8(0x88)
	}
	for a := 0; a < bandit_num_arms; a++ {
		b_d.b3[a] = 0
	}
	b_d.b3[3] = 960
	rep_d.gamma_q8 = u8(128) // 0.5 -> boot = (128 * 40) >> 8 = 20
	t_gamma128 := b_d.compute_ddqn_target_q7(20, next_f, rep_d)
	assert t_gamma128 == 40, 'DDQN oracle mismatch: want 40 (20 + 0.5*40), got ${t_gamma128}'
	b_d.update_reward(feats, 0, 20) or { panic(err) }
	assert b_d.b3[0] == 10, 'expected online bias update from DDQN target 40 (err=40>>2=10), got ${b_d.b3[0]}'

	// 6. Bounded PER replay ring buffer wrap/overwrite + beta annealing.
	mut b2 := new_int4_contextual_bandit()
	mut rep := &Int4BanditReplayState{
		gamma_q8:     u8(128)
		replay_batch: u8(4)
	}
	rep.next_features = next_f
	rep.has_next_features = true
	b2.replay = rep
	b2.ddqn_sync_mod = u8(4)
	for step := 0; step < bandit_per_capacity + 1; step++ {
		b2.update_reward(feats, step % bandit_num_arms, i32(step + 1)) or { panic(err) }
	}
	assert int(b2.per_len) == bandit_per_capacity, 'PER ring buffer must stay bounded at capacity'
	assert rep.entries[0].reward_q7 == i8(bandit_per_capacity + 1), 'expected slot 0 overwrite on wrap, got ${rep.entries[0].reward_q7}'
	assert rep.target_initialized && rep.sync_count > 0, 'DDQN target head must sync periodically'
	assert rep.replay_updates > 0
	assert compute_per_is_weight_q8(100, 10, b2.per_beta_q8) < w_low_beta
	assert b2.per_beta_q8 > bandit_per_beta_start_q8, 'PER beta must anneal upward from 0.4'
	for _ in 0 .. 300 {
		b2.update_reward(feats, 0, 50) or { panic(err) }
	}
	assert b2.per_beta_q8 == bandit_per_beta_end_q8, 'PER beta must reach 1.0 after anneal steps'
}
