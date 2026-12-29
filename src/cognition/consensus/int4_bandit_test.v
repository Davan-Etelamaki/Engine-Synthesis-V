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
