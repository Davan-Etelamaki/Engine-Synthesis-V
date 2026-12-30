module consensus

// 832-byte L1-cache-resident pure-integer int4 contextual-bandit MLP.
// Architecture: 16 -> 24 -> 16 -> 12 with offset-binary nibble-packed int4
// weights (w + 8 in [0..15], representing [-8..+7]), i32 biases, fixed-point
// ReLU requantization ((acc * M) >> S).clamp(0, 127), optional integer UCB1 /
// deterministic epsilon-greedy exploration, optional CVaR_alpha lower-tail
// risk adjustment, optional attached Double-DQN target head + bounded PER
// surprise replay (beta: 0.4 -> 1.0 in Q8), and zero floating-point ops.

pub const bandit_input_dim = 16
pub const bandit_hidden1_dim = 24
pub const bandit_hidden2_dim = 16
pub const bandit_num_arms = 12
pub const bandit_max_struct_bytes = 832

pub const bandit_w1_bytes = (bandit_hidden1_dim * bandit_input_dim) / 2 // 192
pub const bandit_w2_bytes = (bandit_hidden2_dim * bandit_hidden1_dim) / 2 // 192
pub const bandit_w3_bytes = (bandit_num_arms * bandit_hidden2_dim) / 2 // 96

pub const bandit_per_capacity = 32
pub const bandit_per_beta_start_q8 = u8(102) // ~0.40 * 255
pub const bandit_per_beta_end_q8 = u8(255) // 1.00 * 255
pub const bandit_per_anneal_steps = u32(256)
pub const bandit_explore_ucb_bit = u8(0x01)
pub const bandit_explore_eps_bit = u8(0x02)

const bandit_bias_clamp = i32(32767)
const bandit_reward_clamp = i32(1048576)

pub struct BanditReplayEntry {
pub mut:
	features      [16]i8
	next_features [16]i8
	arm           u8
	reward_q7     i8
	has_next      u8
	pad           u8
	priority      u16
	pad2          u16
}

@[heap]
pub struct Int4BanditReplayState {
pub mut:
	target_w3          [96]u8
	target_b3          [12]i32
	entries            [32]BanditReplayEntry
	next_features      [16]i8
	has_next_features  bool
	target_initialized bool
	gamma_q8           u8
	replay_batch       u8 = u8(4)
	replay_updates     u32
	sync_count         u32
}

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
	replay        &Int4BanditReplayState = unsafe { nil }
	arm_tail_q7   [12]i8
	explore_cfg   u8
	cvar_alpha_q8 u8
	per_beta_q8   u8
	ddqn_sync_mod u8
	rng_state     u32
	per_cursor    u16
	per_len       u16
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

@[inline]
fn xorshift32_pure(state u32) u32 {
	mut x := if state == 0 { u32(0x9e3779b9) } else { state }
	x ^= x << 13
	x ^= x >> 17
	x ^= x << 5
	return x
}

@[inline]
fn int_log2_floor(v u32) u32 {
	if v <= 1 {
		return 0
	}
	mut x := v
	mut r := u32(0)
	for x > 1 {
		x >>= 1
		r++
	}
	return r
}

@[inline]
fn int_isqrt_u64(n u64) u64 {
	if n <= 1 {
		return n
	}
	mut x := n
	mut y := (x >> 1) + (x & 1)
	for y < x {
		x = y
		q := n / x
		y = (x >> 1) + (q >> 1) + ((x & q) & 1)
	}
	return x
}

@[inline]
fn anneal_per_beta_q8(total_updates u32) u8 {
	if total_updates >= bandit_per_anneal_steps {
		return bandit_per_beta_end_q8
	}
	span := u32(bandit_per_beta_end_q8) - u32(bandit_per_beta_start_q8)
	return u8(u32(bandit_per_beta_start_q8) + (span * total_updates) / bandit_per_anneal_steps)
}

// Pure-integer normalized PER importance-sampling weight in Q8 [1..256]:
// w_norm(i) = (p_min / p_i)^(beta_q8 / 256), with beta_q8 >= 255 treated as exact 1.0.
// Exact at beta_q8=0 (256), 128 (sqrt(p_min/p_i)), and >=255 (p_min/p_i).
fn compute_per_is_weight_q8(prio u16, min_prio u16, beta_q8 u8) u16 {
	p := if prio > 0 { u64(prio) } else { u64(1) }
	pm := if min_prio > 0 && u64(min_prio) <= p { u64(min_prio) } else { p }
	if pm == p || beta_q8 == 0 {
		return u16(256)
	}
	if beta_q8 >= 255 {
		return u16(clamp_i32_range((i64(pm) * 256) / i64(p), 1, 256))
	}
	mut r_pow := u64(clamp_i32_range((i64(pm) * 65536) / i64(p), 1, 65536))
	mut acc_q16 := u64(65536)
	mut bit := u8(128)
	for bit > 0 {
		r_pow = int_isqrt_u64(r_pow << 16)
		if (beta_q8 & bit) != 0 {
			acc_q16 = (acc_q16 * r_pow) >> 16
		}
		bit >>= 1
	}
	return u16(clamp_i32_range(i64((acc_q16 + 128) >> 8), 1, 256))
}

fn (b &Int4ContextualBandit) apply_cvar_tail_penalty(scores [12]i32) [12]i32 {
	if b.cvar_alpha_q8 == 0 {
		return scores
	}
	mut out := scores
	alpha := i64(b.cvar_alpha_q8)
	for a := 0; a < bandit_num_arms; a++ {
		tail := i64(b.arm_tail_q7[a])
		if tail < 0 {
			pen := ((-tail) * alpha) >> 5
			out[a] = clamp_i32_range(i64(out[a]) - pen, -bandit_reward_clamp, bandit_reward_clamp)
		}
	}
	return out
}

fn (b &Int4ContextualBandit) apply_exploration_policy(scores [12]i32) (int, [12]i32) {
	mut adj := scores
	if (b.explore_cfg & bandit_explore_ucb_bit) != 0 {
		nibble := int(b.explore_cfg >> 4)
		scale := if nibble > 0 { i64(nibble) * 8 } else { i64(16) }
		log_t := u64(if int_log2_floor(b.total_updates + 2) > 0 {
			int_log2_floor(b.total_updates + 2)
		} else {
			u32(1)
		})
		for a := 0; a < bandit_num_arms; a++ {
			denom := u64(b.arm_counts[a]) + 1
			u_q6 := int_isqrt_u64((log_t << 12) / denom)
			bonus := (scale * i64(u_q6)) >> 6
			adj[a] = clamp_i32_range(i64(adj[a]) + bonus, -bandit_reward_clamp, bandit_reward_clamp)
		}
	}
	if (b.explore_cfg & bandit_explore_eps_bit) != 0 {
		nibble := int(b.explore_cfg >> 4)
		eps_q8 := u32(if nibble > 0 { nibble * 16 } else { 32 })
		roll := xorshift32_pure(b.rng_state ^ b.total_updates) & u32(0xff)
		if roll < eps_q8 {
			exp_arm := int(xorshift32_pure(b.rng_state + b.total_updates + 1) % u32(bandit_num_arms))
			return exp_arm, adj
		}
	}
	mut best_arm := 0
	mut best_score := adj[0]
	for a := 1; a < bandit_num_arms; a++ {
		if adj[a] > best_score {
			best_score = adj[a]
			best_arm = a
		}
	}
	return best_arm, adj
}

fn (mut b Int4ContextualBandit) update_tail_risk_q7(arm int, reward_q7 i32) {
	cur := i32(b.arm_tail_q7[arm])
	if reward_q7 < cur {
		diff := cur - reward_q7
		step := if diff >= 2 { diff >> 1 } else { i32(1) }
		b.arm_tail_q7[arm] = clamp_i8_q7(int(cur - step))
	} else if reward_q7 > cur {
		diff := reward_q7 - cur
		step := diff >> 4
		if step > 0 {
			b.arm_tail_q7[arm] = clamp_i8_q7(int(cur + step))
		}
	}
}

fn target_scores_for_hidden(rep &Int4BanditReplayState, h2 [16]i8) [12]i32 {
	mut scores := [12]i32{}
	for a := 0; a < bandit_num_arms; a++ {
		mut acc := i64(rep.target_b3[a])
		for i := 0; i < bandit_hidden2_dim; i++ {
			flat := a * bandit_hidden2_dim + i
			w := read_nibble_s4(rep.target_w3[flat >> 1], (flat & 1) != 0)
			acc += i64(w) * i64(h2[i])
		}
		scores[a] = clamp_i32_range(acc, -bandit_reward_clamp, bandit_reward_clamp)
	}
	return scores
}

fn (mut b Int4ContextualBandit) apply_w3_b3_update(h2 [16]i8, arm int, err i32, is_weight_q8 u16) {
	sh := if b.lr_shift > 7 { u8(7) } else { b.lr_shift }
	iw := i64(clamp_i32_range(i64(is_weight_q8), 1, 256))
	scaled_err := i32((i64(err) * iw) >> 8)
	mut db := scaled_err >> sh
	if db == 0 && err != 0 && iw >= 64 {
		db = if err > 0 { i32(1) } else { i32(-1) }
	}
	b.b3[arm] = clamp_i32_range(i64(b.b3[arm]) + i64(db), -bandit_bias_clamp, bandit_bias_clamp)

	for i := 0; i < bandit_hidden2_dim; i++ {
		hi := i32(h2[i])
		if hi == 0 {
			continue
		}
		prod := (i64(err) * iw * i64(hi)) >> 8
		mut dw := int(prod >> (sh + u8(7)))
		if dw == 0 && prod != 0 {
			if scaled_err >= 16 || scaled_err <= -16 {
				dw = if prod > 0 { 1 } else { -1 }
			}
		}
		if dw != 0 {
			cur := int(b.get_w3(arm, i))
			b.set_w3(arm, i, clamp_int4(cur + dw))
		}
	}
}

fn (b &Int4ContextualBandit) compute_ddqn_target_q7(clamped_r i32, next_features [16]i8, rep &Int4BanditReplayState) i32 {
	if rep == unsafe { nil } || !rep.target_initialized || rep.gamma_q8 == 0 {
		return clamped_r
	}
	nh2, n_online := b.forward_hidden_and_scores(next_features)
	mut na := 0
	for a := 1; a < bandit_num_arms; a++ {
		if n_online[a] > n_online[na] {
			na = a
		}
	}
	nt := target_scores_for_hidden(rep, nh2)
	nq := clamp_i32_range(i64(nt[na]) >> 4, -127, 127)
	return clamp_i32_range(i64(clamped_r) + ((i64(rep.gamma_q8) * i64(nq)) >> 8), -127, 127)
}

fn (mut b Int4ContextualBandit) per_ddqn_update(features [16]i8, arm int, clamped_r i32, err i32) {
	mut rep := b.replay
	if rep == unsafe { nil } {
		return
	}
	if !rep.target_initialized {
		rep.target_w3 = b.w3
		rep.target_b3 = b.b3
		rep.target_initialized = true
	}

	abs_err := if err < 0 { -err } else { err }
	prio := u16(clamp_i32_range(i64(abs_err) + 1, 1, 1024))
	slot := int(b.per_cursor) % bandit_per_capacity
	rep.entries[slot] = BanditReplayEntry{
		features:      features
		next_features: rep.next_features
		arm:           u8(arm)
		reward_q7:     i8(clamped_r)
		has_next:      if rep.has_next_features { u8(1) } else { u8(0) }
		priority:      prio
	}
	b.per_cursor = u16((slot + 1) % bandit_per_capacity)
	if int(b.per_len) < bandit_per_capacity {
		b.per_len++
	}

	n_entries := int(b.per_len)
	if n_entries == 0 {
		return
	}
	mut prio_sum := u64(0)
	mut min_prio := u16(65535)
	for i := 0; i < n_entries; i++ {
		ep := if rep.entries[i].priority > 0 { rep.entries[i].priority } else { u16(1) }
		prio_sum += u64(ep)
		if ep < min_prio {
			min_prio = ep
		}
	}
	batch_n := if int(rep.replay_batch) > 0 {
		if int(rep.replay_batch) < n_entries { int(rep.replay_batch) } else { n_entries }
	} else {
		0
	}
	for _ in 0 .. batch_n {
		if prio_sum == 0 {
			break
		}
		b.rng_state = xorshift32_pure(b.rng_state)
		pick := u64(b.rng_state) % prio_sum
		mut running := u64(0)
		mut idx := 0
		for i := 0; i < n_entries; i++ {
			ep := if rep.entries[i].priority > 0 { u64(rep.entries[i].priority) } else { u64(1) }
			running += ep
			if pick < running {
				idx = i
				break
			}
		}
		ent := rep.entries[idx]
		r_arm := int(ent.arm)
		if r_arm < 0 || r_arm >= bandit_num_arms {
			continue
		}
		rh2, r_scores := b.forward_hidden_and_scores(ent.features)
		r_target := if ent.has_next != 0 {
			b.compute_ddqn_target_q7(i32(ent.reward_q7), ent.next_features, rep)
		} else {
			i32(ent.reward_q7)
		}
		r_pred := clamp_i32_range(i64(r_scores[r_arm]) >> 4, -127, 127)
		r_err := clamp_i32_range(i64(r_target) - i64(r_pred), -127, 127)
		is_w := compute_per_is_weight_q8(ent.priority, min_prio, b.per_beta_q8)
		b.apply_w3_b3_update(rh2, r_arm, r_err, is_w)
		r_abs := if r_err < 0 { -r_err } else { r_err }
		new_p := u16(clamp_i32_range(i64(r_abs) + 1, 1, 1024))
		old_p := if ent.priority > 0 { u64(ent.priority) } else { u64(1) }
		prio_sum = prio_sum - old_p + u64(new_p)
		rep.entries[idx].priority = new_p
		if new_p < min_prio {
			min_prio = new_p
		} else if old_p == u64(min_prio) && u64(new_p) > old_p {
			min_prio = u16(65535)
			for i := 0; i < n_entries; i++ {
				ep := if rep.entries[i].priority > 0 { rep.entries[i].priority } else { u16(1) }
				if ep < min_prio {
					min_prio = ep
				}
			}
		}
		rep.replay_updates++
	}

	sync_mod := if b.ddqn_sync_mod > 0 { u32(b.ddqn_sync_mod) } else { u32(8) }
	if (b.total_updates + 1) % sync_mod == 0 {
		rep.target_w3 = b.w3
		rep.target_b3 = b.b3
		rep.sync_count++
	}
}

// Creates a default-initialized 832-byte pure-integer int4 contextual bandit
// with structured orthogonalized hidden projections and balanced arm priors.
pub fn new_int4_contextual_bandit() Int4ContextualBandit {
	if int4_bandit_byte_size() > bandit_max_struct_bytes {
		panic('Int4ContextualBandit exceeded 832-byte L1 budget')
	}
	mut b := Int4ContextualBandit{
		m1:            i32(256)
		m2:            i32(256)
		s1:            u8(10)
		s2:            u8(10)
		lr_shift:      u8(2)
		flags:         u8(1)
		per_beta_q8:   bandit_per_beta_start_q8
		ddqn_sync_mod: u8(8)
		rng_state:     u32(0x9e3779b9)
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

// Pure-integer arm selection with optional CVaR_alpha lower-tail penalty and
// optional UCB1 / deterministic epsilon-greedy exploration (lowest arm index
// wins exact ties; default config preserves pure deterministic argmax).
pub fn (b &Int4ContextualBandit) select_arm(features [16]i8) BanditDecision {
	raw_scores := b.infer_scores(features)
	risk_scores := b.apply_cvar_tail_penalty(raw_scores)
	best_arm, eff_scores := b.apply_exploration_policy(risk_scores)
	return BanditDecision{
		arm:    best_arm
		score:  eff_scores[best_arm]
		scores: eff_scores
	}
}

// Pure-integer online reward update for a chosen arm given integer Q7 reward
// in [-127..127]. Updates output-layer int4 weights (nibble-repacked with
// [-8..+7] saturation), output bias, lower-tail CVaR tracker, PER beta
// schedule (0.4 -> 1.0 in Q8), and optional Double-DQN + PER replay when
// `b.replay` is attached (zero floating-point operations).
pub fn (mut b Int4ContextualBandit) update_reward(features [16]i8, arm int, reward_q7 i32) ! {
	if arm < 0 || arm >= bandit_num_arms {
		return error('int4 bandit arm index out of range: ${arm}')
	}
	clamped_r := clamp_i32_range(i64(reward_q7), -127, 127)
	h2, scores := b.forward_hidden_and_scores(features)
	pred_q7 := clamp_i32_range(i64(scores[arm]) >> 4, -127, 127)
	target_q7 := if b.replay != unsafe { nil } && b.replay.has_next_features {
		b.compute_ddqn_target_q7(clamped_r, b.replay.next_features, b.replay)
	} else {
		clamped_r
	}
	err := clamp_i32_range(i64(target_q7) - i64(pred_q7), -127, 127)
	b.apply_w3_b3_update(h2, arm, err, u16(256))
	b.update_tail_risk_q7(arm, clamped_r)
	if b.replay != unsafe { nil } {
		b.per_ddqn_update(features, arm, clamped_r, err)
	}
	if b.explore_cfg != 0 {
		b.rng_state = xorshift32_pure(b.rng_state)
	}
	b.arm_reward_q7[arm] = clamp_i32_range(i64(b.arm_reward_q7[arm]) + i64(clamped_r),
		-bandit_reward_clamp, bandit_reward_clamp)
	b.arm_counts[arm]++
	b.total_updates++
	b.per_beta_q8 = anneal_per_beta_q8(b.total_updates)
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
