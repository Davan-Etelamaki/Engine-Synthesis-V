module policy

import math

// Looped-model gear control, spectral damping, and gauge equilibration:
// - 3-gear Fast-Slow routed-MoE bypass controller + rank-32 SkipGatedCompensator.
// - Riccati spectral-radius damper (rho < 0.618) + EchoLock burst-lock halting.
// - G1-G3 gauge equilibration normalizer that explicitly skips G4 on gated attention.

pub const fast_slow_comp_rank = 32
pub const fast_slow_default_think_window = 4096
pub const riccati_golden_rho_bound = f64(0.6180339887498949)
pub const echolock_burst_trigger = f64(0.35)
pub const echolock_halt_sr_thresh = f64(0.25)
pub const echolock_halt_cos_thresh = f64(0.85)
pub const echolock_min_passes = 2

// ============================================================================
// 3-Gear Fast-Slow Routed-MoE Bypass + Rank-32 SkipGatedCompensator
// ============================================================================

pub enum DepthGear {
	fast
	normal
	slow
}

pub struct SkipGatedCompensator {
pub:
	hidden_dim int
	rank       int
	scale      f64
	rms_eps    f64
	down_w     []f64 // [rank * hidden_dim]
	up_w       []f64 // [hidden_dim * rank]
}

pub fn new_skip_gated_compensator(hidden_dim int, rank int, scale f64, down_w []f64, up_w []f64) !SkipGatedCompensator {
	if hidden_dim <= 0 {
		return error('hidden_dim must be positive, got ${hidden_dim}')
	}
	if rank <= 0 {
		return error('rank must be positive, got ${rank}')
	}
	if math.is_nan(scale) || math.is_inf(scale, 0) {
		return error('scale must be finite, got ${scale}')
	}
	if down_w.len != rank * hidden_dim {
		return error('down_w length mismatch: ${down_w.len} != ${rank * hidden_dim}')
	}
	if up_w.len != hidden_dim * rank {
		return error('up_w length mismatch: ${up_w.len} != ${hidden_dim * rank}')
	}
	return SkipGatedCompensator{
		hidden_dim: hidden_dim
		rank:       rank
		scale:      scale
		rms_eps:    1e-6
		down_w:     down_w.clone()
		up_w:       up_w.clone()
	}
}

fn silu_f64(v f64) f64 {
	return v / (1.0 + math.exp(-v))
}

// apply computes y = x + (1 - gate_g) * scale * up(silu(down(rms(x)))).
// When gate_g == 1.0 (normal/slow gear), (1 - gate_g) == 0.0 -> exact 0.0 drift.
pub fn (c &SkipGatedCompensator) apply(x []f64, gate_g f64) ![]f64 {
	if x.len != c.hidden_dim {
		return error('input length mismatch: ${x.len} != ${c.hidden_dim}')
	}
	if math.is_nan(gate_g) || math.is_inf(gate_g, 0) || gate_g < 0.0 || gate_g > 1.0 {
		return error('gate_g must be finite and in [0, 1], got ${gate_g}')
	}
	bypass_coeff := (1.0 - gate_g) * c.scale
	if bypass_coeff == 0.0 {
		return x.clone()
	}
	mut sum_sq := f64(0.0)
	for v in x {
		sum_sq += v * v
	}
	rms := math.sqrt(sum_sq / f64(c.hidden_dim) + c.rms_eps)
	mut x_norm := []f64{len: c.hidden_dim}
	for i := 0; i < c.hidden_dim; i++ {
		x_norm[i] = x[i] / rms
	}
	mut mid := []f64{len: c.rank}
	for r := 0; r < c.rank; r++ {
		row_off := r * c.hidden_dim
		mut acc := f64(0.0)
		for j := 0; j < c.hidden_dim; j++ {
			acc += c.down_w[row_off + j] * x_norm[j]
		}
		mid[r] = silu_f64(acc)
	}
	mut out := []f64{len: c.hidden_dim}
	for i := 0; i < c.hidden_dim; i++ {
		row_off := i * c.rank
		mut acc := f64(0.0)
		for r := 0; r < c.rank; r++ {
			acc += c.up_w[row_off + r] * mid[r]
		}
		out[i] = x[i] + bypass_coeff * acc
	}
	return out
}

pub struct FastSlowGearConfig {
pub:
	num_layers         int
	bypass_start_layer int
	bypass_end_layer   int
	slow_think_window  int
	slow_loop_passes   int
}

pub struct FastSlowGearDecision {
pub:
	gear                DepthGear
	loop_passes         int
	bypass_routed_moe   bool
	compensator_gate    f64
	keep_gdn_qsa_shared bool
}

pub fn select_fast_slow_gear(cfg FastSlowGearConfig, in_think bool, think_tokens_emitted int, post_think_answer bool, layer_idx int) FastSlowGearDecision {
	if post_think_answer {
		in_bypass_band := layer_idx >= cfg.bypass_start_layer && layer_idx <= cfg.bypass_end_layer
		return FastSlowGearDecision{
			gear:                .fast
			loop_passes:         1
			bypass_routed_moe:   in_bypass_band
			compensator_gate:    if in_bypass_band { 0.0 } else { 1.0 }
			keep_gdn_qsa_shared: true
		}
	}
	if in_think && think_tokens_emitted < cfg.slow_think_window {
		passes := if cfg.slow_loop_passes > 1 { cfg.slow_loop_passes } else { 3 }
		return FastSlowGearDecision{
			gear:                .slow
			loop_passes:         passes
			bypass_routed_moe:   false
			compensator_gate:    1.0
			keep_gdn_qsa_shared: true
		}
	}
	return FastSlowGearDecision{
		gear:                .normal
		loop_passes:         1
		bypass_routed_moe:   false
		compensator_gate:    1.0
		keep_gdn_qsa_shared: true
	}
}

// ============================================================================
// Riccati Spectral-Radius Damper (rho < 0.618) + EchoLock Halting
// ============================================================================

pub struct RiccatiDampResult {
pub:
	damped_state []f64
	raw_ratio    f64
	final_ratio  f64
	was_damped   bool
}

fn l2_norm_f64(v []f64) f64 {
	mut sum_sq := f64(0.0)
	for x in v {
		sum_sq += x * x
	}
	return math.sqrt(sum_sq)
}

// riccati_damp_step enforces the contractive golden-ratio bound
// ||h_cand - h_prev|| / ||prev_delta|| <= rho_guard < 1/phi (0.618034)
// on deep interior passes (pass_idx >= 3).
pub fn riccati_damp_step(h_prev []f64, h_cand []f64, prev_delta []f64, pass_idx int, rho_guard f64) !RiccatiDampResult {
	if h_prev.len == 0 || h_prev.len != h_cand.len || h_prev.len != prev_delta.len {
		return error('vector length mismatch in riccati_damp_step')
	}
	if rho_guard <= 0.0 || rho_guard >= riccati_golden_rho_bound {
		return error('rho_guard=${rho_guard} must be strictly in (0, ${riccati_golden_rho_bound})')
	}
	mut cand_delta := []f64{len: h_prev.len}
	for i := 0; i < h_prev.len; i++ {
		cand_delta[i] = h_cand[i] - h_prev[i]
	}
	prev_norm := l2_norm_f64(prev_delta)
	cand_norm := l2_norm_f64(cand_delta)
	raw_ratio := if prev_norm > 1e-12 { cand_norm / prev_norm } else { 0.0 }
	if pass_idx >= 3 && prev_norm > 1e-12 && raw_ratio > rho_guard {
		scale := rho_guard / raw_ratio
		mut damped := []f64{len: h_prev.len}
		for i := 0; i < h_prev.len; i++ {
			damped[i] = h_prev[i] + scale * cand_delta[i]
		}
		return RiccatiDampResult{
			damped_state: damped
			raw_ratio:    raw_ratio
			final_ratio:  rho_guard
			was_damped:   true
		}
	}
	return RiccatiDampResult{
		damped_state: h_cand.clone()
		raw_ratio:    raw_ratio
		final_ratio:  raw_ratio
		was_damped:   false
	}
}

pub struct EchoLockState {
pub:
	t_min           int
	sr_burst_thresh f64
	sr_halt_thresh  f64
	exit_cos_thresh f64
	ema_alpha       f64
pub mut:
	passes_run int
	burst_lock int
	innov_ema  f64
	halted     bool
}

pub struct EchoLockStepResult {
pub:
	should_halt bool
	sr_clean    f64
	exit_cos    f64
	innov_ema   f64
	burst_lock  int
}

pub fn new_echolock_state(t_min int, ema_alpha f64) !EchoLockState {
	if t_min <= 0 {
		return error('t_min must be positive, got ${t_min}')
	}
	if ema_alpha <= 0.0 || ema_alpha > 1.0 {
		return error('ema_alpha must be in (0, 1], got ${ema_alpha}')
	}
	return EchoLockState{
		t_min:           t_min
		sr_burst_thresh: echolock_burst_trigger
		sr_halt_thresh:  echolock_halt_sr_thresh
		exit_cos_thresh: echolock_halt_cos_thresh
		ema_alpha:       ema_alpha
	}
}

// observe_pass computes outlier-cleaned step ratio sr_clean = ||df_clean|| / (||pf_clean|| + eps),
// updates burst_lock hysteresis (setting burst_lock=2 on innovation spikes > 0.35),
// and halts only when passes_run >= t_min && burst_lock == 0 && sr_clean < 0.25 && exit_cos >= 0.85.
pub fn (mut st EchoLockState) observe_pass(df []f64, pf []f64, exit_cos f64, outlier_mult f64) !EchoLockStepResult {
	if df.len == 0 || df.len != pf.len {
		return error('df and pf must be non-empty with equal length')
	}
	if outlier_mult <= 0.0 {
		return error('outlier_mult must be positive, got ${outlier_mult}')
	}
	if st.halted {
		return EchoLockStepResult{
			should_halt: true
			sr_clean:    0.0
			exit_cos:    exit_cos
			innov_ema:   st.innov_ema
			burst_lock:  st.burst_lock
		}
	}
	mut pf_sq := f64(0.0)
	for v in pf {
		pf_sq += v * v
	}
	pf_rms := math.sqrt(pf_sq / f64(pf.len))
	outlier_cap := outlier_mult * pf_rms
	mut df_clean_sq := f64(0.0)
	mut pf_clean_sq := f64(0.0)
	for i := 0; i < pf.len; i++ {
		if math.abs(pf[i]) <= outlier_cap {
			df_clean_sq += df[i] * df[i]
			pf_clean_sq += pf[i] * pf[i]
		}
	}
	sr_clean := math.sqrt(df_clean_sq) / (math.sqrt(pf_clean_sq) + 1e-12)
	if st.passes_run == 0 {
		st.innov_ema = sr_clean
	} else {
		st.innov_ema = st.ema_alpha * sr_clean + (1.0 - st.ema_alpha) * st.innov_ema
	}
	st.passes_run++
	if sr_clean > st.sr_burst_thresh || st.innov_ema > st.sr_burst_thresh {
		st.burst_lock = 2
	} else if st.burst_lock > 0 {
		st.burst_lock--
	}
	should_halt := st.passes_run >= st.t_min && st.burst_lock == 0
		&& sr_clean < st.sr_halt_thresh && exit_cos >= st.exit_cos_thresh
	if should_halt {
		st.halted = true
	}
	return EchoLockStepResult{
		should_halt: should_halt
		sr_clean:    sr_clean
		exit_cos:    exit_cos
		innov_ema:   st.innov_ema
		burst_lock:  st.burst_lock
	}
}

// ============================================================================
// G1-G3 Gauge Equilibration Normalizer (Explicitly Skips G4)
// ============================================================================

pub enum GaugeGroup {
	g1_rmsnorm_linear
	g2_rope_qk_pair
	g3_lora_conjugation
	g4_vo_hadamard
}

pub struct GaugeEquilibrationReport {
pub:
	g1_applied bool
	g2_applied bool
	g3_applied bool
	g4_skipped bool
}

// is_gauge_group_allowed_for_gated_attn allows G1-G3 and explicitly rejects G4
// (v <-> o Hadamard) because gated attention SDPA * sigmoid(gate) breaks commutation.
pub fn is_gauge_group_allowed_for_gated_attn(group GaugeGroup) bool {
	return match group {
		.g1_rmsnorm_linear, .g2_rope_qk_pair, .g3_lora_conjugation { true }
		.g4_vo_hadamard { false }
	}
}

// equilibrate_g1_rmsnorm_linear transforms gamma' = gamma / s and W' = W * diag(s)
// preserving (x * gamma') @ W'^T == (x * gamma) @ W^T identically.
pub fn equilibrate_g1_rmsnorm_linear(gamma []f64, weight_rows [][]f64, scale []f64) !([]f64, [][]f64) {
	if gamma.len == 0 || gamma.len != scale.len {
		return error('gamma and scale must be non-empty with equal length')
	}
	for s in scale {
		if s <= 0.0 || math.is_nan(s) || math.is_inf(s, 0) {
			return error('G1 scale must be positive and finite, got ${s}')
		}
	}
	mut new_gamma := []f64{len: gamma.len}
	for j := 0; j < gamma.len; j++ {
		new_gamma[j] = gamma[j] / scale[j]
	}
	mut new_w := [][]f64{len: weight_rows.len}
	for r := 0; r < weight_rows.len; r++ {
		if weight_rows[r].len != gamma.len {
			return error('weight row ${r} length mismatch: ${weight_rows[r].len} != ${gamma.len}')
		}
		mut row := []f64{len: gamma.len}
		for j := 0; j < gamma.len; j++ {
			row[j] = weight_rows[r][j] * scale[j]
		}
		new_w[r] = row
	}
	return new_gamma, new_w
}

// equilibrate_g2_rope_qk_pair scales 2D RoPE pairs (2p, 2p+1) by s_p on Q and
// 1/s_p on K so 2D rotation commutes and <R(theta) q', R(theta) k'> == <R(theta) q, R(theta) k>.
pub fn equilibrate_g2_rope_qk_pair(q []f64, k []f64, pair_scales []f64) !([]f64, []f64) {
	if q.len == 0 || q.len != k.len || (q.len % 2) != 0 {
		return error('q and k must have equal non-zero even length')
	}
	if pair_scales.len != q.len / 2 {
		return error('pair_scales length mismatch: ${pair_scales.len} != ${q.len / 2}')
	}
	mut new_q := []f64{len: q.len}
	mut new_k := []f64{len: k.len}
	for p := 0; p < pair_scales.len; p++ {
		s := pair_scales[p]
		if s <= 0.0 || math.is_nan(s) || math.is_inf(s, 0) {
			return error('G2 pair scale must be positive and finite, got ${s}')
		}
		i0 := 2 * p
		i1 := i0 + 1
		new_q[i0] = q[i0] * s
		new_q[i1] = q[i1] * s
		new_k[i0] = k[i0] / s
		new_k[i1] = k[i1] / s
	}
	return new_q, new_k
}

// conjugate_g3_lora_a applies A' = A @ diag(scale) to preserve LoRA output
// invariance under G1 diagonal scaling.
pub fn conjugate_g3_lora_a(lora_a [][]f64, scale []f64) ![][]f64 {
	if scale.len == 0 {
		return error('scale must be non-empty')
	}
	for s in scale {
		if s <= 0.0 || math.is_nan(s) || math.is_inf(s, 0) {
			return error('G3 scale must be positive and finite, got ${s}')
		}
	}
	mut out := [][]f64{len: lora_a.len}
	for r := 0; r < lora_a.len; r++ {
		if lora_a[r].len != scale.len {
			return error('lora_a row ${r} length mismatch: ${lora_a[r].len} != ${scale.len}')
		}
		mut row := []f64{len: scale.len}
		for j := 0; j < scale.len; j++ {
			row[j] = lora_a[r][j] * scale[j]
		}
		out[r] = row
	}
	return out
}

// validate_gauge_policy verifies that only G1-G3 are enabled and G4 is explicitly
// skipped; returns an error if G4 is present.
pub fn validate_gauge_policy(groups []GaugeGroup) !GaugeEquilibrationReport {
	mut g1 := false
	mut g2 := false
	mut g3 := false
	for grp in groups {
		if !is_gauge_group_allowed_for_gated_attn(grp) {
			return error('G4 (v <-> o Hadamard) gauge equilibration is forbidden on gated attention')
		}
		match grp {
			.g1_rmsnorm_linear { g1 = true }
			.g2_rope_qk_pair { g2 = true }
			.g3_lora_conjugation { g3 = true }
			.g4_vo_hadamard {}
		}
	}
	return GaugeEquilibrationReport{
		g1_applied: g1
		g2_applied: g2
		g3_applied: g3
		g4_skipped: true
	}
}
