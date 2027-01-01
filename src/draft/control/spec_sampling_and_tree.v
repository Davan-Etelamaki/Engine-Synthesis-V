// Drafter-invariant deterministic T>0 sampling, top-p lower-bound pre-filter,
// one-uniform point-mass rejection, OLS economics gate, dual-drafter arbitrator,
// greedy expected-acceptance tree builder, order-8 suffix table, lossless MoE
// leaf pruner, and exactly-once step verdict deduplication cache.
module control

import math

pub const rng_stream_target = u32(0x0000_0000)
pub const rng_stream_mtp = u32(0x4000_0000)
pub const rng_stream_cheap = u32(0xC000_0000)

pub const econ_gate_anchor_period = u64(16)
pub const econ_gate_window = 64
pub const econ_gate_loss_threshold = 0.05
pub const econ_gate_off_rounds = 64
pub const econ_gate_probe_rounds = 8

pub const arb_default_window_edge_pos = 2048
pub const arb_ewma_decay = 0.88
pub const arb_shadow_probe_steps = 6
pub const arb_hysteresis_margin = 0.03
pub const arb_cooldown_steps = 24

pub const suffix_max_order = 8

// philox4x32_10 computes the 10-round Philox-4x32 counter-based PRNG bijection.
// Counter layout for drafter-invariant sampling: [block_id, pos, stream_tag, word_group].
pub fn philox4x32_10(ctr [4]u32, key [2]u32) [4]u32 {
	m0 := u32(0xD2511F53)
	m1 := u32(0xCD9E8D57)
	w0 := u32(0x9E3779B9)
	w1 := u32(0xBB67AE85)
	mut c0 := ctr[0]
	mut c1 := ctr[1]
	mut c2 := ctr[2]
	mut c3 := ctr[3]
	mut k0 := key[0]
	mut k1 := key[1]
	for _ in 0 .. 10 {
		p0 := u64(m0) * u64(c0)
		p1 := u64(m1) * u64(c2)
		hi0 := u32(p0 >> 32)
		lo0 := u32(p0)
		hi1 := u32(p1 >> 32)
		lo1 := u32(p1)
		c0 = hi1 ^ c1 ^ k0
		c1 = lo1
		c2 = hi0 ^ c3 ^ k1
		c3 = lo0
		k0 += w0
		k1 += w1
	}
	return [c0, c1, c2, c3]!
}

// philox_u32_to_unit_f32 maps a 32-bit uniform word to u = (2*(w>>9)+1)*2^-24,
// strictly inside (0, 1) and exact in IEEE-754 binary32 (never 0.0 or 1.0).
fn philox_u32_to_unit_f32(w u32) f32 {
	odd := (w >> 9) * u32(2) + u32(1)
	return f32(odd) * math.f32_from_bits(0x3380_0000) // 2^-24
}

// eval_log1p_reduced_f32 evaluates log(1 + r) for r in [-0.29289322, 0.41421356]
// using a frozen hex-exact 10-term odd-series polynomial in s = r / (2 + r).
fn eval_log1p_reduced_f32(r f32) f32 {
	s := r / (math.f32_from_bits(0x4000_0000) + r)
	s2 := s * s
	// Frozen IEEE-754 binary32 coefficients c_k = 1 / (2k + 1) for k = 0..9.
	c9 := math.f32_from_bits(0x3D57_9436) // 1/19
	c8 := math.f32_from_bits(0x3D70_F0F1) // 1/17
	c7 := math.f32_from_bits(0x3D88_8889) // 1/15
	c6 := math.f32_from_bits(0x3D9D_89D9) // 1/13
	c5 := math.f32_from_bits(0x3DBA_2E8C) // 1/11
	c4 := math.f32_from_bits(0x3DE3_8E39) // 1/9
	c3 := math.f32_from_bits(0x3E12_4925) // 1/7
	c2 := math.f32_from_bits(0x3E4C_CCCD) // 1/5
	c1 := math.f32_from_bits(0x3EAA_AAAB) // 1/3
	c0 := math.f32_from_bits(0x3F80_0000) // 1/1
	mut p := c9
	p = p * s2 + c8
	p = p * s2 + c7
	p = p * s2 + c6
	p = p * s2 + c5
	p = p * s2 + c4
	p = p * s2 + c3
	p = p * s2 + c2
	p = p * s2 + c1
	p = p * s2 + c0
	return math.f32_from_bits(0x4000_0000) * s * p
}

// exact_log1p_f32 computes log(1 + x) in frozen hex-exact FP32 arithmetic
// independent of platform libm so CPU and GPU produce bit-identical results.
pub fn exact_log1p_f32(x f32) f32 {
	if x != x || x < f32(-1.0) {
		return math.f32_from_bits(0x7FC0_0000)
	}
	if x == f32(-1.0) {
		return math.f32_from_bits(0xFF80_0000)
	}
	if x == f32(0.0) {
		return x
	}
	lo_bound := math.f32_from_bits(0xBE95_F61A) // sqrt(0.5) - 1
	hi_bound := math.f32_from_bits(0x3ED4_13CD) // sqrt(2.0) - 1
	if x >= lo_bound && x <= hi_bound {
		return eval_log1p_reduced_f32(x)
	}
	y := math.f32_from_bits(0x3F80_0000) + x
	return exact_log_pos_f32(y)
}

// exact_log_pos_f32 computes log(y) for y > 0 using frozen hex-exact FP32 ops.
fn exact_log_pos_f32(y f32) f32 {
	if y != y || y < f32(0.0) {
		return math.f32_from_bits(0x7FC0_0000)
	}
	if y == f32(0.0) {
		return math.f32_from_bits(0xFF80_0000)
	}
	inv_sqrt2 := math.f32_from_bits(0x3F35_04F3)
	sqrt2 := math.f32_from_bits(0x3FB5_04F3)
	if y >= inv_sqrt2 && y <= sqrt2 {
		return exact_log1p_f32(y - math.f32_from_bits(0x3F80_0000))
	}
	bits := math.f32_bits(y)
	mut exp := int((bits >> 23) & u32(0xFF)) - 127
	mut mant := math.f32_from_bits((bits & u32(0x007F_FFFF)) | u32(0x3F80_0000))
	if mant > sqrt2 {
		mant *= math.f32_from_bits(0x3F00_0000) // 0.5
		exp++
	}
	r := mant - math.f32_from_bits(0x3F80_0000)
	poly := eval_log1p_reduced_f32(r)
	ln2_hi := math.f32_from_bits(0x3F31_7200)
	ln2_lo := math.f32_from_bits(0x35BF_BE8E)
	ef := f32(exp)
	return ef * ln2_hi + (poly + ef * ln2_lo)
}

// gumbel_max_sample_f32 performs drafter-invariant deterministic T>0 Gumbel-Max
// sampling keyed by (block_id, pos, stream_tag, word_group) and 64-bit seed.
pub fn gumbel_max_sample_f32(logits []f32, temperature f32, block_id u32, pos u32, stream_tag u32, seed u64) int {
	if logits.len == 0 {
		return -1
	}
	if temperature <= f32(0.0) {
		mut best_idx := 0
		mut best_val := math.f32_from_bits(0xFF80_0000)
		for i, v in logits {
			if v == v && v > best_val {
				best_val = v
				best_idx = i
			}
		}
		return best_idx
	}
	inv_t := math.f32_from_bits(0x3F80_0000) / temperature
	key := [u32(seed), u32(seed >> 32)]!
	mut best_idx := 0
	mut best_score := math.f32_from_bits(0xFF80_0000)
	mut i := 0
	for i < logits.len {
		words := philox4x32_10([block_id, pos, stream_tag, u32(i >> 2)]!, key)
		for lane in 0 .. 4 {
			idx := i + lane
			if idx >= logits.len {
				break
			}
			l := logits[idx]
			if l != l {
				continue
			}
			u := philox_u32_to_unit_f32(words[lane])
			neg_log_u := -exact_log_pos_f32(u)
			gumbel := -exact_log_pos_f32(neg_log_u)
			score := l * inv_t + gumbel
			if score > best_score {
				best_score = score
				best_idx = idx
			}
		}
		i += 4
	}
	return best_idx
}

// top_p_lower_bound_filter_f32 filters out tokens provably excluded from the
// top-p nucleus before sorting using floor = (1 - top_p) * sum / vocab.
pub fn top_p_lower_bound_filter_f32(probs []f32, top_p f32) []int {
	if probs.len == 0 {
		return []int{}
	}
	mut sum := f32(0.0)
	mut max_idx := 0
	mut max_val := f32(-1.0)
	for i, p in probs {
		if p == p && p > f32(0.0) {
			sum += p
			if p > max_val {
				max_val = p
				max_idx = i
			}
		}
	}
	if sum <= f32(0.0) {
		return [max_idx]
	}
	if top_p <= f32(0.0) {
		return [max_idx]
	}
	clamped_p := if top_p > f32(1.0) { f32(1.0) } else { top_p }
	floor := (f32(1.0) - clamped_p) * sum / f32(probs.len)
	mut kept := []int{cap: probs.len}
	for i, p in probs {
		if p == p && p > f32(0.0) && p >= floor {
			kept << i
		}
	}
	if kept.len == 0 {
		kept << max_idx
	}
	return kept
}

// filter_top_p_nucleus_f32 performs exact CPU/fallback top-p nucleus filtering using
// top_p_lower_bound_filter_f32 as a mathematically lossless pre-filter before sorting
// only the surviving candidates. Returns (renormalized_probs, nucleus_indices).
pub fn filter_top_p_nucleus_f32(probs []f32, top_p f32) ([]f32, []int) {
	if probs.len == 0 {
		return []f32{}, []int{}
	}
	candidates := top_p_lower_bound_filter_f32(probs, top_p)
	if candidates.len == 0 {
		return []f32{}, []int{}
	}
	mut sum := f32(0.0)
	for p in probs {
		if p == p && p > f32(0.0) {
			sum += p
		}
	}
	if sum <= f32(0.0) {
		mut out := []f32{len: probs.len}
		out[candidates[0]] = f32(1.0)
		return out, [candidates[0]]
	}
	clamped_p := if top_p <= f32(0.0) {
		f32(0.0)
	} else if top_p > f32(1.0) {
		f32(1.0)
	} else {
		top_p
	}
	mut sorted := candidates.clone()
	sorted.sort_with_compare(fn [probs] (a &int, b &int) int {
		pa := probs[*a]
		pb := probs[*b]
		if pa > pb {
			return -1
		}
		if pa < pb {
			return 1
		}
		if *a < *b {
			return -1
		}
		if *a > *b {
			return 1
		}
		return 0
	})
	target_mass := clamped_p * sum
	mut nucleus := []int{cap: sorted.len}
	mut acc := f32(0.0)
	for idx in sorted {
		p := probs[idx]
		if p != p || p <= f32(0.0) {
			continue
		}
		nucleus << idx
		acc += p
		if acc >= target_mass {
			break
		}
	}
	if nucleus.len == 0 {
		nucleus << sorted[0]
		acc = if probs[sorted[0]] > f32(0.0) { probs[sorted[0]] } else { f32(1.0) }
	}
	mut out := []f32{len: probs.len}
	inv_acc := f32(1.0) / acc
	for idx in nucleus {
		out[idx] = probs[idx] * inv_acc
	}
	return out, nucleus
}

pub struct PointMassVerifyResult {
pub:
	accepted     bool
	emitted_tok  int
	uniform_used f32
}

// point_mass_reject_verify_f32 performs exact lossless speculative verification
// for a point-mass draft token using a single Philox uniform per verify row.
pub fn point_mass_reject_verify_f32(target_probs []f32, draft_tok int, block_id u32, pos u32, seed u64) PointMassVerifyResult {
	if target_probs.len == 0 {
		return PointMassVerifyResult{
			accepted:    false
			emitted_tok: -1
		}
	}
	words := philox4x32_10([block_id, pos, rng_stream_target, u32(0)]!, [u32(seed), u32(seed >> 32)]!)
	u := philox_u32_to_unit_f32(words[0])
	mut total := f32(0.0)
	mut fallback_tok := 0
	mut max_p := f32(-1.0)
	for i, p in target_probs {
		if p == p && p > f32(0.0) {
			total += p
			if p > max_p {
				max_p = p
				fallback_tok = i
			}
		}
	}
	if total <= f32(0.0) {
		return PointMassVerifyResult{
			accepted:     false
			emitted_tok:  fallback_tok
			uniform_used: u
		}
	}
	valid_draft := draft_tok >= 0 && draft_tok < target_probs.len && target_probs[draft_tok] == target_probs[draft_tok] && target_probs[draft_tok] > f32(0.0)
	p_draft := if valid_draft { target_probs[draft_tok] / total } else { f32(0.0) }
	if valid_draft && u < p_draft {
		return PointMassVerifyResult{
			accepted:     true
			emitted_tok:  draft_tok
			uniform_used: u
		}
	}
	// Reuse the same uniform rescaled to the residual mass (1 - p_draft).
	rem_target := (u - p_draft) * total
	mut acc := f32(0.0)
	mut last_pos := fallback_tok
	for i, p in target_probs {
		if i == draft_tok || p != p || p <= f32(0.0) {
			continue
		}
		last_pos = i
		acc += p
		if acc >= rem_target {
			return PointMassVerifyResult{
				accepted:     false
				emitted_tok:  i
				uniform_used: u
			}
		}
	}
	return PointMassVerifyResult{
		accepted:     false
		emitted_tok:  last_pos
		uniform_used: u
	}
}

pub enum SpecEconState {
	enabled
	disabled
	probing
}

// SpecEconGate fits plain W=1 decode pace via online linear least squares over
// (verify_rows, verify_us) with periodic anchor-only calibration (rounds % 16 == 0),
// disables drafting on >5% loss over a 64-round window, and runs 8-round probes
// every 64 off-rounds.
pub struct SpecEconGate {
pub mut:
	decay             f64 = 0.98
	w_sum             f64
	wx_sum            f64
	wy_sum            f64
	wxx_sum           f64
	wxy_sum           f64
	slope_us          f64
	intercept_us      f64
	w1_pace_us        f64
	ols_valid         bool
	anchor_ema_us     f64
	anchor_obs        u64
	win_actual_us     [64]f64
	win_tokens        [64]int
	win_head          int
	win_count         int
	state             SpecEconState = .enabled
	rounds            u64
	off_rounds        int
	probe_rounds_left int
	probe_actual_us   f64
	probe_tokens      int
}

pub fn new_spec_econ_gate() SpecEconGate {
	return SpecEconGate{}
}

pub fn (g &SpecEconGate) is_anchor_round() bool {
	return g.state == .enabled && g.rounds > 0 && (g.rounds % econ_gate_anchor_period) == 0
}

pub fn (g &SpecEconGate) should_draft() bool {
	if g.state == .disabled {
		return false
	}
	if g.is_anchor_round() {
		return false
	}
	return true
}

pub fn (g &SpecEconGate) fitted_w1_us() f64 {
	if g.ols_valid {
		ols_w1 := g.intercept_us + g.slope_us
		if ols_w1 > 0.0 {
			return ols_w1
		}
	}
	if g.w1_pace_us > 0.0 {
		return g.w1_pace_us
	}
	if g.anchor_obs > 0 && g.anchor_ema_us > 0.0 {
		return g.anchor_ema_us
	}
	return 0.0
}

pub fn (mut g SpecEconGate) observe(verify_rows int, accepted_tokens int, verify_us f64) {
	if verify_rows < 1 || math.is_nan(verify_us) || math.is_inf(verify_us, 0) || verify_us <= 0.0 {
		return
	}
	toks := if accepted_tokens < 1 { 1 } else { accepted_tokens }
	x := f64(verify_rows)
	y := verify_us

	if verify_rows == 1 {
		if g.anchor_obs == 0 {
			g.anchor_ema_us = y
		} else {
			g.anchor_ema_us = 0.85 * g.anchor_ema_us + 0.15 * y
		}
		g.anchor_obs++
	}

	d := if g.decay > 0.5 && g.decay < 1.0 { g.decay } else { 0.98 }
	g.w_sum = g.w_sum * d + 1.0
	g.wx_sum = g.wx_sum * d + x
	g.wy_sum = g.wy_sum * d + y
	g.wxx_sum = g.wxx_sum * d + x * x
	g.wxy_sum = g.wxy_sum * d + x * y

	if g.w_sum >= 4.0 {
		mean_x := g.wx_sum / g.w_sum
		mean_y := g.wy_sum / g.w_sum
		s_xx := g.wxx_sum - g.w_sum * mean_x * mean_x
		if s_xx > 1e-6 {
			s_xy := g.wxy_sum - g.w_sum * mean_x * mean_y
			beta := s_xy / s_xx
			alpha := mean_y - beta * mean_x
			w1 := alpha + beta
			if beta >= 0.0 && w1 > 0.0 {
				g.slope_us = beta
				g.intercept_us = alpha
				g.w1_pace_us = w1
				g.ols_valid = true
			}
		}
	}
	if !g.ols_valid && g.anchor_obs > 0 {
		g.w1_pace_us = g.anchor_ema_us
	}

	g.rounds++
	match g.state {
		.enabled {
			g.win_actual_us[g.win_head] = verify_us
			g.win_tokens[g.win_head] = toks
			g.win_head = (g.win_head + 1) % econ_gate_window
			if g.win_count < econ_gate_window {
				g.win_count++
			}
			w1_us := g.fitted_w1_us()
			if g.win_count == econ_gate_window && w1_us > 0.0 {
				mut sum_us := 0.0
				mut sum_toks := 0
				for i in 0 .. econ_gate_window {
					sum_us += g.win_actual_us[i]
					sum_toks += g.win_tokens[i]
				}
				baseline_us := f64(sum_toks) * w1_us
				if baseline_us > 0.0 && sum_us > baseline_us * (1.0 + econ_gate_loss_threshold) {
					g.state = .disabled
					g.off_rounds = 0
					g.win_count = 0
					g.win_head = 0
				}
			}
		}
		.disabled {
			g.off_rounds++
			if g.off_rounds >= econ_gate_off_rounds {
				g.state = .probing
				g.probe_rounds_left = econ_gate_probe_rounds
				g.probe_actual_us = 0.0
				g.probe_tokens = 0
			}
		}
		.probing {
			g.probe_actual_us += verify_us
			g.probe_tokens += toks
			g.probe_rounds_left--
			if g.probe_rounds_left <= 0 {
				w1_us := g.fitted_w1_us()
				baseline_us := f64(g.probe_tokens) * w1_us
				if w1_us > 0.0 && g.probe_actual_us <= baseline_us * (1.0 + econ_gate_loss_threshold) {
					g.state = .enabled
					g.win_count = 0
					g.win_head = 0
				} else {
					g.state = .disabled
					g.off_rounds = 0
				}
			}
		}
	}
}

pub enum ArbDrafterKind {
	cheap
	mtp
}

// HybridDrafterArbitrator reactively arbitrates a cheap sliding-window drafter
// against full-context MTP past window_edge_pos=2048 using EWMA (decay=0.88),
// 6-step shadow probes, 3% hysteresis, and a 24-step switch cooldown.
pub struct HybridDrafterArbitrator {
pub mut:
	window_edge_pos    int            = arb_default_window_edge_pos
	decay              f64            = arb_ewma_decay
	hysteresis         f64            = arb_hysteresis_margin
	cooldown_steps     int            = arb_cooldown_steps
	probe_len          int            = arb_shadow_probe_steps
	active             ArbDrafterKind = .cheap
	cheap_tps_ewma     f64
	mtp_tps_ewma       f64
	cheap_init         bool
	mtp_init           bool
	cooldown_remaining int
	probe_steps_left   int
	probe_sum_tps      f64
	probe_count        int
	switches           u64
}

pub fn new_hybrid_drafter_arbitrator(window_edge_pos int) HybridDrafterArbitrator {
	edge := if window_edge_pos > 0 { window_edge_pos } else { arb_default_window_edge_pos }
	return HybridDrafterArbitrator{
		window_edge_pos: edge
	}
}

fn (a &HybridDrafterArbitrator) inactive_kind() ArbDrafterKind {
	return if a.active == .cheap { ArbDrafterKind.mtp } else { ArbDrafterKind.cheap }
}

pub fn (a &HybridDrafterArbitrator) select_drafter(seq_pos int) ArbDrafterKind {
	if seq_pos < a.window_edge_pos {
		return .cheap
	}
	if a.probe_steps_left > 0 {
		return a.inactive_kind()
	}
	return a.active
}

pub fn (mut a HybridDrafterArbitrator) trigger_shadow_probe(seq_pos int) bool {
	if seq_pos < a.window_edge_pos || a.cooldown_remaining > 0 || a.probe_steps_left > 0 {
		return false
	}
	a.probe_steps_left = a.probe_len
	a.probe_sum_tps = 0.0
	a.probe_count = 0
	return true
}

pub fn (mut a HybridDrafterArbitrator) observe(seq_pos int, drafter ArbDrafterKind, tok_per_ms f64) ArbDrafterKind {
	if math.is_nan(tok_per_ms) || math.is_inf(tok_per_ms, 0) || tok_per_ms <= 0.0 {
		return a.select_drafter(seq_pos)
	}
	d := if a.decay > 0.0 && a.decay < 1.0 { a.decay } else { arb_ewma_decay }
	if drafter == .cheap {
		if !a.cheap_init {
			a.cheap_tps_ewma = tok_per_ms
			a.cheap_init = true
		} else {
			a.cheap_tps_ewma = d * a.cheap_tps_ewma + (1.0 - d) * tok_per_ms
		}
	} else {
		if !a.mtp_init {
			a.mtp_tps_ewma = tok_per_ms
			a.mtp_init = true
		} else {
			a.mtp_tps_ewma = d * a.mtp_tps_ewma + (1.0 - d) * tok_per_ms
		}
	}
	if seq_pos < a.window_edge_pos {
		a.probe_steps_left = 0
		a.active = .cheap
		return .cheap
	}
	if a.probe_steps_left > 0 {
		a.probe_sum_tps += tok_per_ms
		a.probe_count++
		a.probe_steps_left--
		if a.probe_steps_left == 0 {
			cand_tps := a.probe_sum_tps / f64(a.probe_count)
			act_tps := if a.active == .cheap { a.cheap_tps_ewma } else { a.mtp_tps_ewma }
			if act_tps <= 0.0 || cand_tps > act_tps * (1.0 + a.hysteresis) {
				a.active = a.inactive_kind()
				a.switches++
			}
			a.cooldown_remaining = a.cooldown_steps
		}
		return a.active
	}
	if a.cooldown_remaining > 0 {
		a.cooldown_remaining--
		return a.active
	}
	if a.cheap_init && a.mtp_init {
		act_tps := if a.active == .cheap { a.cheap_tps_ewma } else { a.mtp_tps_ewma }
		alt_tps := if a.active == .cheap { a.mtp_tps_ewma } else { a.cheap_tps_ewma }
		if alt_tps > act_tps * (1.0 + a.hysteresis) {
			a.active = a.inactive_kind()
			a.switches++
			a.cooldown_remaining = a.cooldown_steps
		}
	}
	return a.active
}

pub struct SpecTreeNode {
pub:
	parent   int
	depth    int
	rank     int
	survival f64
}

// SpecTreeBuilder constructs a greedy expected-acceptance-optimal draft tree
// given per-rank marginal acceptance probabilities.
pub struct SpecTreeBuilder {
pub:
	max_nodes     int = 16
	max_depth     int = 8
	branch_factor int = 4
}

struct TreeFrontierCand {
	parent   int
	depth    int
	rank     int
	survival f64
}

pub fn (b &SpecTreeBuilder) build(rank_probs []f64) []SpecTreeNode {
	if b.max_nodes <= 0 {
		return []SpecTreeNode{}
	}
	mut nodes := []SpecTreeNode{cap: b.max_nodes}
	nodes << SpecTreeNode{
		parent:   -1
		depth:    0
		rank:     0
		survival: 1.0
	}
	if b.max_nodes == 1 || b.max_depth <= 0 || rank_probs.len == 0 {
		return nodes
	}
	bf := if b.branch_factor > 0 && b.branch_factor < rank_probs.len {
		b.branch_factor
	} else {
		rank_probs.len
	}
	mut frontier := []TreeFrontierCand{cap: b.max_nodes * bf}
	for r in 0 .. bf {
		p := rank_probs[r]
		if !math.is_nan(p) && p > 0.0 {
			clamped := if p > 1.0 { 1.0 } else { p }
			frontier << TreeFrontierCand{
				parent:   0
				depth:    1
				rank:     r
				survival: clamped
			}
		}
	}
	for nodes.len < b.max_nodes && frontier.len > 0 {
		mut best_i := 0
		for i := 1; i < frontier.len; i++ {
			a := frontier[i]
			c := frontier[best_i]
			ap := a.parent
			cp := c.parent
			if a.survival > c.survival || (a.survival == c.survival && (a.depth < c.depth
				|| (a.depth == c.depth && (ap < cp || (ap == cp && a.rank < c.rank))))) {
				best_i = i
			}
		}
		pick := frontier[best_i]
		frontier[best_i] = frontier[frontier.len - 1]
		frontier.pop()
		new_idx := nodes.len
		nodes << SpecTreeNode{
			parent:   pick.parent
			depth:    pick.depth
			rank:     pick.rank
			survival: pick.survival
		}
		if pick.depth < b.max_depth {
			for r in 0 .. bf {
				p := rank_probs[r]
				if !math.is_nan(p) && p > 0.0 {
					clamped := if p > 1.0 { 1.0 } else { p }
					frontier << TreeFrontierCand{
						parent:   new_idx
						depth:    pick.depth + 1
						rank:     r
						survival: pick.survival * clamped
					}
				}
			}
		}
	}
	return nodes
}

pub fn spec_tree_expected_tokens(nodes []SpecTreeNode) f64 {
	mut total := 0.0
	for i := 1; i < nodes.len; i++ {
		total += nodes[i].survival
	}
	return total
}

struct SuffixSlot {
mut:
	tag      u64
	next_tok u32
	order    u8
	valid    bool
}

// SuffixDraftTable is an order-8 rolling-hash continuation table for O(1)
// longest-suffix speculative drafting with fixed bounded memory.
pub struct SuffixDraftTable {
pub mut:
	slots []SuffixSlot
	mask  u64
}

pub fn new_suffix_draft_table(capacity int) SuffixDraftTable {
	mut cap_pow2 := 64
	target := if capacity > 64 { capacity } else { 64 }
	for cap_pow2 < target {
		cap_pow2 <<= 1
	}
	return SuffixDraftTable{
		slots: []SuffixSlot{len: cap_pow2}
		mask:  u64(cap_pow2 - 1)
	}
}

pub fn (mut t SuffixDraftTable) ingest(tokens []u32) {
	if tokens.len < 2 || t.slots.len == 0 {
		return
	}
	for i := 1; i < tokens.len; i++ {
		max_k := if i < suffix_max_order { i } else { suffix_max_order }
		mut h := u64(0xCBF2_9CE4_8422_2325)
		for k := 1; k <= max_k; k++ {
			tok := tokens[i - k]
			h = (h ^ u64(tok)) * u64(0x0000_0100_0000_01B3)
			base := (h ^ (h >> 32)) & t.mask
			mut target_idx := int(base)
			mut min_order := u8(255)
			for probe := u64(0); probe < 4; probe++ {
				idx := int((base + probe) & t.mask)
				s := t.slots[idx]
				if !s.valid || (s.tag == h && s.order == u8(k)) {
					target_idx = idx
					break
				}
				if s.order < min_order {
					min_order = s.order
					target_idx = idx
				}
			}
			t.slots[target_idx] = SuffixSlot{
				tag:      h
				next_tok: tokens[i]
				order:    u8(k)
				valid:    true
			}
		}
	}
}

pub fn (t &SuffixDraftTable) propose(context []u32, max_len int) []u32 {
	if context.len == 0 || max_len <= 0 || t.slots.len == 0 {
		return []u32{}
	}
	mut buf := []u32{cap: context.len + max_len}
	buf << context
	mut out := []u32{cap: max_len}
	for _ in 0 .. max_len {
		max_k := if buf.len < suffix_max_order { buf.len } else { suffix_max_order }
		mut hashes := [8]u64{}
		mut h := u64(0xCBF2_9CE4_8422_2325)
		for k := 1; k <= max_k; k++ {
			tok := buf[buf.len - k]
			h = (h ^ u64(tok)) * u64(0x0000_0100_0000_01B3)
			hashes[k - 1] = h
		}
		mut found := false
		mut next_tok := u32(0)
		for k := max_k; k >= 1; k-- {
			hk := hashes[k - 1]
			base := (hk ^ (hk >> 32)) & t.mask
			for probe := u64(0); probe < 4; probe++ {
				slot := t.slots[int((base + probe) & t.mask)]
				if slot.valid && slot.tag == hk && int(slot.order) == k {
					next_tok = slot.next_tok
					found = true
					break
				}
			}
			if found {
				break
			}
		}
		if !found {
			break
		}
		out << next_tok
		buf << next_tok
	}
	return out
}

pub struct MoePruneResult {
pub:
	nodes              []SpecTreeNode
	kept_indices       []int
	pruned_count       int
	unique_experts     int
	best_chain_experts int
}

// prune_moe_tree_leaves losslessly prunes low-survival leaves that free the most
// unique MoE experts until total unique experts <= max_expert_ratio * best_chain_experts.
pub fn prune_moe_tree_leaves(nodes []SpecTreeNode, node_experts [][]int, max_expert_ratio f64) MoePruneResult {
	n := nodes.len
	if n == 0 {
		return MoePruneResult{}
	}
	ratio := if max_expert_ratio >= 1.0 { max_expert_ratio } else { 2.0 }
	mut child_count := []int{len: n}
	for i := 1; i < n; i++ {
		p := nodes[i].parent
		if p >= 0 && p < n {
			child_count[p]++
		}
	}
	// Compute cumulative chain survival from root to find the best chain.
	mut chain_score := []f64{len: n}
	chain_score[0] = nodes[0].survival
	mut best_leaf := 0
	for i := 1; i < n; i++ {
		p := nodes[i].parent
		base := if p >= 0 && p < n { chain_score[p] } else { 0.0 }
		chain_score[i] = base + nodes[i].survival
		if chain_score[i] > chain_score[best_leaf] {
			best_leaf = i
		}
	}
	mut on_best_chain := []bool{len: n}
	mut cur := best_leaf
	for cur >= 0 && cur < n {
		on_best_chain[cur] = true
		cur = nodes[cur].parent
	}
	// Deduplicate experts per node and build reference counts.
	mut uniq_per_node := [][]int{len: n}
	mut refcount := map[int]int{}
	mut chain_exp_set := map[int]bool{}
	for i in 0 .. n {
		if i < node_experts.len {
			mut seen := map[int]bool{}
			for e in node_experts[i] {
				if e !in seen {
					seen[e] = true
					uniq_per_node[i] << e
					refcount[e] = refcount[e] + 1
					if on_best_chain[i] {
						chain_exp_set[e] = true
					}
				}
			}
		}
	}
	best_chain_exp := chain_exp_set.len
	mut total_unique := refcount.len
	budget := if best_chain_exp > 0 {
		int(math.floor(ratio * f64(best_chain_exp)))
	} else {
		0
	}
	mut alive := []bool{len: n, init: true}
	mut pruned := 0
	for total_unique > budget {
		mut pick := -1
		mut pick_score := -1.0
		mut pick_freed := 0
		for i := 1; i < n; i++ {
			if !alive[i] || child_count[i] > 0 || on_best_chain[i] {
				continue
			}
			mut freed := 0
			for e in uniq_per_node[i] {
				if refcount[e] == 1 {
					freed++
				}
			}
			if freed == 0 {
				continue
			}
			score := f64(freed) / (nodes[i].survival + 1e-9)
			if pick < 0 || score > pick_score
				|| (score == pick_score && freed > pick_freed) {
				pick = i
				pick_score = score
				pick_freed = freed
			}
		}
		if pick < 0 {
			break
		}
		alive[pick] = false
		pruned++
		p := nodes[pick].parent
		if p >= 0 && p < n {
			child_count[p]--
		}
		for e in uniq_per_node[pick] {
			refcount[e] = refcount[e] - 1
			if refcount[e] == 0 {
				total_unique--
			}
		}
	}
	mut remap := []int{len: n, init: -1}
	mut out_nodes := []SpecTreeNode{cap: n - pruned}
	mut kept := []int{cap: n - pruned}
	for i in 0 .. n {
		if !alive[i] {
			continue
		}
		remap[i] = out_nodes.len
		new_parent := if nodes[i].parent < 0 { -1 } else { remap[nodes[i].parent] }
		out_nodes << SpecTreeNode{
			parent:   new_parent
			depth:    nodes[i].depth
			rank:     nodes[i].rank
			survival: nodes[i].survival
		}
		kept << i
	}
	return MoePruneResult{
		nodes:              out_nodes
		kept_indices:       kept
		pruned_count:       pruned
		unique_experts:     total_unique
		best_chain_experts: best_chain_exp
	}
}

pub struct StepVerdict {
pub:
	step_id        u64
	accepted_count int
	bonus_token    u32
	drafter_tag    u32
}

// StepVerdictDedup enforces exactly-once speculative step verdict application
// with a bounded circular ring keyed by step_id.
pub struct StepVerdictDedup {
pub mut:
	entries  []StepVerdict
	occupied []bool
	index    map[u64]int
	head     int
	cap      int
	hits     u64
	inserts  u64
}

pub fn new_step_verdict_dedup(capacity int) StepVerdictDedup {
	c := if capacity > 0 { capacity } else { 256 }
	return StepVerdictDedup{
		entries:  []StepVerdict{len: c}
		occupied: []bool{len: c}
		cap:      c
	}
}

pub fn (mut d StepVerdictDedup) lookup(step_id u64) ?StepVerdict {
	if slot := d.index[step_id] {
		d.hits++
		return d.entries[slot]
	}
	return none
}

pub fn (mut d StepVerdictDedup) commit_once(v StepVerdict) (StepVerdict, bool) {
	if slot := d.index[v.step_id] {
		d.hits++
		return d.entries[slot], false
	}
	if d.occupied[d.head] {
		old_id := d.entries[d.head].step_id
		d.index.delete(old_id)
	}
	d.entries[d.head] = v
	d.occupied[d.head] = true
	d.index[v.step_id] = d.head
	d.head = (d.head + 1) % d.cap
	d.inserts++
	return v, true
}

// ---- H263 (W10C1-16): trim_reasoning_for_advance ----

// ReasoningDialect tracks which reasoning delimiter pair is currently open so
// cross-dialect closing tags (e.g. [/THINK] inside <think>) never close early.
pub enum ReasoningDialect {
	none
	xml_think
	bracket_think
}

// ReasoningAdvanceInput describes the speculative verification step state for
// trimming reasoning tokens prior to advancing structured-output grammar state.
pub struct ReasoningAdvanceInput {
pub:
	all_token_ids             []u32
	token_pieces              []string
	delta_text                string
	reasoning_end_token_index int = -1
	in_reasoning              bool
	dialect                   ReasoningDialect = .none
	reasoning_ended           bool
	should_fill_bitmask       bool
	apply_bitmask             bool
	is_diffusion_llm          bool
}

// ReasoningAdvanceResult reports trimmed tokens, updated reasoning flags, and
// whether the bonus token must apply the structured-output bitmask.
pub struct ReasoningAdvanceResult {
pub:
	trimmed_token_ids    []u32
	dropped_count        int
	reasoning_ended      bool
	in_reasoning         bool
	active_dialect       ReasoningDialect = .none
	bonus_apply_bitmask  bool
	end_token_index      int = -1
	used_full_delta_fb   bool
	has_partial_open_tag bool
}

fn find_earliest_open_marker(buf string) (int, int, ReasoningDialect) {
	xml_idx := buf.index('<think>') or { -1 }
	br_idx := buf.index('[THINK]') or { -1 }
	if xml_idx >= 0 && (br_idx < 0 || xml_idx < br_idx) {
		return xml_idx, 7, .xml_think
	}
	if br_idx >= 0 {
		return br_idx, 7, .bracket_think
	}
	return -1, 0, .none
}

fn find_earliest_close_marker(buf string, dialect ReasoningDialect) (int, int) {
	match dialect {
		.xml_think {
			idx := buf.index('</think>') or { return -1, 0 }
			return idx, 8
		}
		.bracket_think {
			idx := buf.index('[/THINK]') or { return -1, 0 }
			return idx, 8
		}
		.none {
			xml_idx := buf.index('</think>') or { -1 }
			br_idx := buf.index('[/THINK]') or { -1 }
			if xml_idx >= 0 && (br_idx < 0 || xml_idx < br_idx) {
				return xml_idx, 8
			}
			if br_idx >= 0 {
				return br_idx, 8
			}
			return -1, 0
		}
	}
}

fn close_markers_for_dialect(dialect ReasoningDialect) []string {
	return match dialect {
		.xml_think { ['</think>'] }
		.bracket_think { ['[/THINK]'] }
		.none { ['</think>', '[/THINK]'] }
	}
}

fn has_partial_marker_prefix(buf string, markers []string) bool {
	if buf.len == 0 {
		return false
	}
	max_start := if buf.len > 7 { buf.len - 7 } else { 0 }
	for start := max_start; start < buf.len; start++ {
		tail := buf[start..]
		for m in markers {
			if tail.len < m.len && m.starts_with(tail) {
				return true
			}
		}
	}
	return false
}

// valid_utf8_prefix_len skips any incomplete trailing multi-byte UTF-8 sequence
// so tail-window trimming never slices inside a multi-byte character.
fn valid_utf8_prefix_len(s string) int {
	n := s.len
	if n == 0 {
		return 0
	}
	mut i := n - 1
	mut cont := 0
	for i >= 0 && cont < 4 && (s[i] & 0xc0) == 0x80 {
		cont++
		i--
	}
	if i < 0 {
		return n
	}
	b := s[i]
	if b < 0x80 {
		return n
	}
	expected := if (b & 0xe0) == 0xc0 {
		2
	} else if (b & 0xf0) == 0xe0 {
		3
	} else if (b & 0xf8) == 0xf0 {
		4
	} else {
		return n
	}
	if cont + 1 < expected {
		return i
	}
	return n
}

// trim_reasoning_for_advance implements the H263 / W10C1-16 contract:
//   - Drops reasoning tokens through reasoning_end_token_index (inclusive),
//     falling back to len(all_token_ids) - 1 when a multi-token close marker
//     only triggers on delta_text.
//   - Enforces matching reasoning delimiter dialects (<think>/</think> vs
//     [THINK]/[/THINK]) and carries piece-scan end state into delta_text fallback.
//   - Computes bonus_apply_bitmask = should_fill_bitmask || apply_bitmask so
//     the bonus token stays constrained before reasoning_ended persists.
//   - Always skips bonus bitmask when is_diffusion_llm is true.
pub fn trim_reasoning_for_advance(inp ReasoningAdvanceInput) ReasoningAdvanceResult {
	open_markers := ['<think>', '[THINK]']
	bonus_apply := if inp.is_diffusion_llm {
		false
	} else {
		inp.should_fill_bitmask || inp.apply_bitmask
	}
	if inp.all_token_ids.len == 0 && inp.token_pieces.len == 0 && inp.delta_text.len == 0 {
		return ReasoningAdvanceResult{
			trimmed_token_ids:   []u32{}
			reasoning_ended:     inp.reasoning_ended
			in_reasoning:        inp.in_reasoning
			active_dialect:      inp.dialect
			bonus_apply_bitmask: bonus_apply
		}
	}
	if inp.reasoning_ended {
		return ReasoningAdvanceResult{
			trimmed_token_ids:   inp.all_token_ids.clone()
			reasoning_ended:     true
			in_reasoning:        false
			active_dialect:      .none
			bonus_apply_bitmask: bonus_apply
		}
	}
	if inp.reasoning_end_token_index >= 0 {
		if inp.all_token_ids.len == 0 {
			return ReasoningAdvanceResult{
				trimmed_token_ids:   []u32{}
				reasoning_ended:     true
				in_reasoning:        false
				active_dialect:      .none
				bonus_apply_bitmask: bonus_apply
			}
		}
		end_idx := if inp.reasoning_end_token_index >= inp.all_token_ids.len {
			inp.all_token_ids.len - 1
		} else {
			inp.reasoning_end_token_index
		}
		return ReasoningAdvanceResult{
			trimmed_token_ids:   inp.all_token_ids[end_idx + 1..].clone()
			dropped_count:       end_idx + 1
			reasoning_ended:     true
			in_reasoning:        false
			active_dialect:      .none
			bonus_apply_bitmask: bonus_apply
			end_token_index:     end_idx
		}
	}
	mut in_think := inp.in_reasoning
	mut active_dialect := inp.dialect
	mut rolling := ''
	mut end_idx := -1
	if inp.token_pieces.len > 0 {
		limit := if inp.all_token_ids.len > 0 && inp.token_pieces.len > inp.all_token_ids.len {
			inp.all_token_ids.len
		} else {
			inp.token_pieces.len
		}
		for i := 0; i < limit; i++ {
			rolling += inp.token_pieces[i]
			for {
				if in_think {
					c_idx, c_len := find_earliest_close_marker(rolling, active_dialect)
					if c_idx >= 0 {
						in_think = false
						active_dialect = .none
						end_idx = i
						rolling = rolling[c_idx + c_len..]
						break
					}
					// Keep only enough UTF-8-aligned tail bytes to match a split close marker.
					if rolling.len > 7 {
						cut := valid_utf8_prefix_len(rolling[..rolling.len - 7])
						rolling = rolling[cut..]
					}
					break
				}
				o_idx, o_len, o_dial := find_earliest_open_marker(rolling)
				if o_idx >= 0 {
					in_think = true
					active_dialect = o_dial
					rolling = rolling[o_idx + o_len..]
					continue
				}
				if rolling.len > 6 {
					cut := valid_utf8_prefix_len(rolling[..rolling.len - 6])
					rolling = rolling[cut..]
				}
				break
			}
			if end_idx >= 0 {
				break
			}
		}
	}
	if end_idx >= 0 {
		drop_n := if inp.all_token_ids.len == 0 {
			0
		} else if end_idx >= inp.all_token_ids.len {
			inp.all_token_ids.len
		} else {
			end_idx + 1
		}
		trimmed := if drop_n >= inp.all_token_ids.len {
			[]u32{}
		} else {
			inp.all_token_ids[drop_n..].clone()
		}
		return ReasoningAdvanceResult{
			trimmed_token_ids:   trimmed
			dropped_count:       drop_n
			reasoning_ended:     true
			in_reasoning:        false
			active_dialect:      .none
			bonus_apply_bitmask: bonus_apply
			end_token_index:     if inp.all_token_ids.len > 0 { drop_n - 1 } else { end_idx }
		}
	}
	// Multi-token fallback: initialize from end state of token_pieces scan, not stale input.
	mut used_fb := false
	mut scan_in_think := in_think
	mut scan_dialect := active_dialect
	if inp.delta_text.len > 0 {
		mut cursor := inp.delta_text
		for {
			if scan_in_think {
				c_idx, _ := find_earliest_close_marker(cursor, scan_dialect)
				if c_idx >= 0 {
					used_fb = true
					scan_in_think = false
					scan_dialect = .none
					break
				}
				break
			}
			o_idx, o_len, o_dial := find_earliest_open_marker(cursor)
			if o_idx >= 0 {
				scan_in_think = true
				scan_dialect = o_dial
				cursor = cursor[o_idx + o_len..]
				continue
			}
			break
		}
		if used_fb {
			fb_idx := if inp.all_token_ids.len > 0 { inp.all_token_ids.len - 1 } else { -1 }
			return ReasoningAdvanceResult{
				trimmed_token_ids:   []u32{}
				dropped_count:       inp.all_token_ids.len
				reasoning_ended:     true
				in_reasoning:        false
				active_dialect:      .none
				bonus_apply_bitmask: bonus_apply
				end_token_index:     fb_idx
				used_full_delta_fb:  true
			}
		}
		in_think = scan_in_think
		active_dialect = scan_dialect
	}
	tail_src := if inp.token_pieces.len > 0 { rolling } else { inp.delta_text }
	partial := if in_think {
		has_partial_marker_prefix(tail_src, close_markers_for_dialect(active_dialect))
	} else {
		has_partial_marker_prefix(tail_src, open_markers)
	}
	return ReasoningAdvanceResult{
		trimmed_token_ids:    inp.all_token_ids.clone()
		dropped_count:        0
		reasoning_ended:      false
		in_reasoning:         in_think
		active_dialect:       active_dialect
		bonus_apply_bitmask:  bonus_apply
		end_token_index:      -1
		has_partial_open_tag: partial
	}
}
