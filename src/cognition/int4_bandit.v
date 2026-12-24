module cognition

// 832-byte L1-cache-resident pure-integer int4 contextual-bandit MLP.
// Architecture: 16 -> 24 -> 16 -> 12 with offset-binary nibble-packed int4
// weights (w + 8 in [0..15], representing [-8..+7]), i32 biases, fixed-point
// ReLU requantization ((acc * M) >> S).clamp(0, 127), deterministic argmax arm
// selection, and pure-integer online reward updates (zero floats in inference
// or update paths).

pub const bandit_input_dim = 16
pub const bandit_hidden1_dim = 24
pub const bandit_hidden2_dim = 16
pub const bandit_num_arms = 12
pub const bandit_max_struct_bytes = 832

pub const bandit_w1_bytes = (bandit_hidden1_dim * bandit_input_dim) / 2 // 192
pub const bandit_w2_bytes = (bandit_hidden2_dim * bandit_hidden1_dim) / 2 // 192
pub const bandit_w3_bytes = (bandit_num_arms * bandit_hidden2_dim) / 2 // 96

const bandit_bias_clamp = i32(32767)
const bandit_reward_clamp = i32(1048576)

pub struct Int4ContextualBandit {
pub mut:
	w1            [192]u8
	w2            [192]u8
	w3            [96]u8
	b1            [24]i32
	b2            [16]i32
	b3            [12]i32
	m1            i32
	m2            i32
	arm_reward_q7 [12]i32
	arm_counts    [12]u32
	total_updates u32
	s1            u8
	s2            u8
	lr_shift      u8
	flags         u8
}

pub struct BanditDecision {
pub:
	arm    int
	score  i32
	scores [12]i32
}

@[inline]
fn int4_bandit_byte_size() int {
	return int(sizeof(Int4ContextualBandit))
}

@[inline]
fn clamp_int4(w int) i8 {
	if w < -8 {
		return i8(-8)
	}
	if w > 7 {
		return i8(7)
	}
	return i8(w)
}

@[inline]
fn clamp_i8_q7(v int) i8 {
	if v < -127 {
		return i8(-127)
	}
	if v > 127 {
		return i8(127)
	}
	return i8(v)
}

@[inline]
fn clamp_i32_range(v i64, lo i32, hi i32) i32 {
	if v < i64(lo) {
		return lo
	}
	if v > i64(hi) {
		return hi
	}
	return i32(v)
}

@[inline]
fn requant_relu_q7(acc i64, mult i32, shift u8) i8 {
	if acc <= 0 {
		return i8(0)
	}
	sh := if shift > 30 { u8(30) } else { shift }
	scaled := (acc * i64(mult)) >> sh
	if scaled <= 0 {
		return i8(0)
	}
	if scaled >= 127 {
		return i8(127)
	}
	return i8(scaled)
}

@[inline]
fn read_nibble_s4(byte_val u8, odd bool) i32 {
	raw := if odd { (byte_val >> 4) & u8(0x0f) } else { byte_val & u8(0x0f) }
	return i32(raw) - i32(8)
}

@[inline]
fn write_nibble_s4(byte_val u8, odd bool, w i8) u8 {
	enc := u8(int(clamp_int4(int(w))) + 8) & u8(0x0f)
	if odd {
		return (byte_val & u8(0x0f)) | (enc << 4)
	}
	return (byte_val & u8(0xf0)) | enc
}

@[inline]
fn (b &Int4ContextualBandit) get_w1(out_idx int, in_idx int) i32 {
	flat := out_idx * bandit_input_dim + in_idx
	return read_nibble_s4(b.w1[flat >> 1], (flat & 1) != 0)
}

@[inline]
fn (mut b Int4ContextualBandit) set_w1(out_idx int, in_idx int, w i8) {
	flat := out_idx * bandit_input_dim + in_idx
	b.w1[flat >> 1] = write_nibble_s4(b.w1[flat >> 1], (flat & 1) != 0, w)
}

@[inline]
fn (b &Int4ContextualBandit) get_w2(out_idx int, in_idx int) i32 {
	flat := out_idx * bandit_hidden1_dim + in_idx
	return read_nibble_s4(b.w2[flat >> 1], (flat & 1) != 0)
}

@[inline]
fn (mut b Int4ContextualBandit) set_w2(out_idx int, in_idx int, w i8) {
	flat := out_idx * bandit_hidden1_dim + in_idx
	b.w2[flat >> 1] = write_nibble_s4(b.w2[flat >> 1], (flat & 1) != 0, w)
}

@[inline]
fn (b &Int4ContextualBandit) get_w3(arm_idx int, in_idx int) i32 {
	flat := arm_idx * bandit_hidden2_dim + in_idx
	return read_nibble_s4(b.w3[flat >> 1], (flat & 1) != 0)
}

@[inline]
fn (mut b Int4ContextualBandit) set_w3(arm_idx int, in_idx int, w i8) {
	flat := arm_idx * bandit_hidden2_dim + in_idx
	b.w3[flat >> 1] = write_nibble_s4(b.w3[flat >> 1], (flat & 1) != 0, w)
}

// Creates a default-initialized 832-byte pure-integer int4 contextual bandit
// with structured orthogonalized hidden projections and balanced arm priors.
pub fn new_int4_contextual_bandit() Int4ContextualBandit {
	if int4_bandit_byte_size() > bandit_max_struct_bytes {
		panic('Int4ContextualBandit exceeded 832-byte L1 budget')
	}
	mut b := Int4ContextualBandit{
		m1:       i32(256)
		m2:       i32(256)
		s1:       u8(10)
		s2:       u8(10)
		lr_shift: u8(2)
		flags:    u8(1)
	}
	// Initialize all packed nibbles to zero weight (offset-binary 0x88 => 0, 0).
	for i := 0; i < bandit_w1_bytes; i++ {
		b.w1[i] = u8(0x88)
	}
	for i := 0; i < bandit_w2_bytes; i++ {
		b.w2[i] = u8(0x88)
	}
	for i := 0; i < bandit_w3_bytes; i++ {
		b.w3[i] = u8(0x88)
	}
	// Layer 1: direct pass-through + paired contrast detectors across 16 inputs.
	for o := 0; o < bandit_hidden1_dim; o++ {
		if o < bandit_input_dim {
			b.set_w1(o, o, i8(4))
			b.set_w1(o, (o + 1) % bandit_input_dim, i8(1))
			b.b1[o] = i32(32)
		} else {
			k := o - bandit_input_dim
			b.set_w1(o, k * 2, i8(3))
			b.set_w1(o, (k * 2 + 1) % bandit_input_dim, i8(-3))
			b.b1[o] = i32(48)
		}
	}
	// Layer 2: 24 -> 16 feature-mixing projections.
	for o := 0; o < bandit_hidden2_dim; o++ {
		b.set_w2(o, o, i8(4))
		b.set_w2(o, (o + 8) % bandit_hidden1_dim, i8(2))
		b.set_w2(o, (o + 16) % bandit_hidden1_dim, i8(-1))
		b.b2[o] = i32(16)
	}
	// Layer 3: 16 -> 12 arm Q-heads mapping context features to distinct policy arms.
	// Arm 0 favors low-risk/high-dominance; higher arms favor higher uncertainty/diversity.
	for a := 0; a < bandit_num_arms; a++ {
		b.set_w3(a, a % bandit_hidden2_dim, i8(3))
		b.set_w3(a, (a + 4) % bandit_hidden2_dim, i8(2))
		b.b3[a] = i32(0)
	}
	return b
}

// Forward pass returning both the final layer-2 hidden activations (for online
// updates) and the 12 raw integer arm scores. Strictly integer-only.
fn (b &Int4ContextualBandit) forward_hidden_and_scores(features [16]i8) ([16]i8, [12]i32) {
	mut h1 := [24]i8{}
	for o := 0; o < bandit_hidden1_dim; o++ {
		mut acc := i64(b.b1[o])
		for i := 0; i < bandit_input_dim; i++ {
			acc += i64(b.get_w1(o, i)) * i64(features[i])
		}
		h1[o] = requant_relu_q7(acc, b.m1, b.s1)
	}

	mut h2 := [16]i8{}
	for o := 0; o < bandit_hidden2_dim; o++ {
		mut acc := i64(b.b2[o])
		for i := 0; i < bandit_hidden1_dim; i++ {
			acc += i64(b.get_w2(o, i)) * i64(h1[i])
		}
		h2[o] = requant_relu_q7(acc, b.m2, b.s2)
	}

	mut scores := [12]i32{}
	for a := 0; a < bandit_num_arms; a++ {
		mut acc := i64(b.b3[a])
		for i := 0; i < bandit_hidden2_dim; i++ {
			acc += i64(b.get_w3(a, i)) * i64(h2[i])
		}
		scores[a] = clamp_i32_range(acc, -bandit_reward_clamp, bandit_reward_clamp)
	}
	return h2, scores
}

// Pure-integer forward inference returning Q-scores for all 12 policy arms.
pub fn (b &Int4ContextualBandit) infer_scores(features [16]i8) [12]i32 {
	_, scores := b.forward_hidden_and_scores(features)
	return scores
}

// Deterministic argmax arm selection (lowest arm index wins exact ties).
pub fn (b &Int4ContextualBandit) select_arm(features [16]i8) BanditDecision {
	scores := b.infer_scores(features)
	mut best_arm := 0
	mut best_score := scores[0]
	for a := 1; a < bandit_num_arms; a++ {
		if scores[a] > best_score {
			best_score = scores[a]
			best_arm = a
		}
	}
	return BanditDecision{
		arm:    best_arm
		score:  best_score
		scores: scores
	}
}

// Pure-integer online reward update for a chosen arm given integer Q7 reward
// in [-127..127]. Updates output-layer int4 weights (nibble-repacked with
// [-8..+7] saturation) and output bias without any floating-point operations.
pub fn (mut b Int4ContextualBandit) update_reward(features [16]i8, arm int, reward_q7 i32) ! {
	if arm < 0 || arm >= bandit_num_arms {
		return error('int4 bandit arm index out of range: ${arm}')
	}
	clamped_r := clamp_i32_range(i64(reward_q7), -127, 127)
	h2, scores := b.forward_hidden_and_scores(features)
	pred_q7 := clamp_i32_range(i64(scores[arm]) >> 4, -127, 127)
	err := clamp_i32_range(i64(clamped_r) - i64(pred_q7), -127, 127)
	sh := if b.lr_shift > 7 { u8(7) } else { b.lr_shift }

	// Bias update with minimum 1-unit step when error is non-zero.
	mut db := err >> sh
	if db == 0 && err != 0 {
		db = if err > 0 { i32(1) } else { i32(-1) }
	}
	b.b3[arm] = clamp_i32_range(i64(b.b3[arm]) + i64(db), -bandit_bias_clamp, bandit_bias_clamp)

	// Output-layer int4 weight update scaled by active hidden units.
	for i := 0; i < bandit_hidden2_dim; i++ {
		hi := i32(h2[i])
		if hi == 0 {
			continue
		}
		prod := i64(err) * i64(hi)
		mut dw := int(prod >> (sh + u8(7)))
		if dw == 0 && prod != 0 {
			if err >= 16 || err <= -16 {
				dw = if prod > 0 { 1 } else { -1 }
			}
		}
		if dw != 0 {
			cur := int(b.get_w3(arm, i))
			b.set_w3(arm, i, clamp_int4(cur + dw))
		}
	}

	b.arm_reward_q7[arm] = clamp_i32_range(i64(b.arm_reward_q7[arm]) + i64(clamped_r),
		-bandit_reward_clamp, bandit_reward_clamp)
	b.arm_counts[arm]++
	b.total_updates++
}

// Extracts 16 pure-integer Q7 context features from integer consensus summary
// counts (zero floating-point operations).
pub fn encode_consensus_bandit_features(sample_count int, cluster_count int, winning_count int, risk_milli int, entropy_milli int, dominance_milli int, uncertain bool) [16]i8 {
	sc := if sample_count > 0 { sample_count } else { 1 }
	cc := if cluster_count > 0 { cluster_count } else { 1 }
	wc := if winning_count > 0 { winning_count } else { 0 }
	risk_q7 := clamp_i8_q7((risk_milli * 127) / 1000)
	ent_q7 := clamp_i8_q7((entropy_milli * 127) / 1000)
	dom_q7 := clamp_i8_q7((dominance_milli * 127) / 1000)
	inv_risk_q7 := clamp_i8_q7(127 - int(risk_q7))
	cluster_ratio_q7 := clamp_i8_q7((cc * 127) / sc)
	win_ratio_q7 := clamp_i8_q7((wc * 127) / sc)
	spread_q7 := clamp_i8_q7(int(dom_q7) - int(ent_q7))
	unc_q7 := if uncertain { i8(127) } else { i8(0) }
	cert_q7 := if uncertain { i8(0) } else { i8(127) }
	sample_cap_q7 := clamp_i8_q7(sc * 8)
	cluster_cap_q7 := clamp_i8_q7(cc * 16)
	margin_q7 := clamp_i8_q7(((wc * 2 - sc) * 127) / sc)
	return [
		inv_risk_q7,
		dom_q7,
		win_ratio_q7,
		cert_q7,
		risk_q7,
		ent_q7,
		cluster_ratio_q7,
		unc_q7,
		spread_q7,
		margin_q7,
		sample_cap_q7,
		cluster_cap_q7,
		clamp_i8_q7(int(dom_q7) - int(risk_q7)),
		clamp_i8_q7(int(ent_q7) + int(risk_q7) - 127),
		clamp_i8_q7(127 - int(cluster_ratio_q7)),
		i8(64),
	]!
}
