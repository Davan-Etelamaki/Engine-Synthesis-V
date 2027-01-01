// Reference FP64 implementations of diffusion guidance, noise-schedule,
// preconditioning, ODE/SDE integrators, and activation/branch caching:
//   1. Perturbed-attention guidance (https://arxiv.org/abs/2403.17377)
//   2. Normalized attention guidance (https://arxiv.org/abs/2505.21179)
//   3. Zero-terminal-SNR beta rescaling (https://arxiv.org/abs/2305.08891)
//   4. Sigma-based denoiser preconditioning (https://arxiv.org/abs/2206.00364)
//   5. Deterministic/stochastic eta-step sampler (https://arxiv.org/abs/2010.02502)
//   6. Log-SNR 3rd-order multistep integrator (https://arxiv.org/abs/2211.01095)
//   7. First-block residual relative-L1 cache gate
//   8. Finite-difference Taylor feature forecaster (https://arxiv.org/abs/2503.06923)
//   9. UNet skip-branch reuse controller (https://arxiv.org/abs/2312.00858)
//
// All entrypoints fail closed (default-DENY) on empty slices, shape mismatches,
// invalid hyperparameters, non-finite inputs/outputs, or out-of-order transitions.
module guidance

import math
import diffusion.core

const max_forecast_order = 4
const multistep_taylor_switch_h = 0.05
const multistep_taylor_terms = 16
const max_safe_int = 0x7fffffff

// ============================================================================
// 1. Perturbed-Attention Guidance (https://arxiv.org/abs/2403.17377)
// ============================================================================

// PerturbedGuidanceConfig configures dual-term guidance combining standard CFG
// with a self-attention perturbation contrast term.
pub struct PerturbedGuidanceConfig {
pub:
	cfg_scale       f64
	perturbed_scale f64 = 1.0
}

fn check_triple_finite_f64(a []f64, b []f64, c []f64, label string) ! {
	if a.len == 0 || b.len == 0 || c.len == 0 {
		return error('${label}: all input slices must be non-empty')
	}
	if a.len != b.len || a.len != c.len {
		return error('${label}: length mismatch a=${a.len} b=${b.len} c=${c.len}')
	}
	check_finite_slice_f64(a, '${label}.cond')!
	check_finite_slice_f64(b, '${label}.uncond')!
	check_finite_slice_f64(c, '${label}.perturbed')!
}

// identity_attention_passthrough_f64 returns the output of replacing a layer's
// self-attention map with the identity matrix I, so A * V = I * V = V.
// Returns an independent copy after validating shape and finiteness.
pub fn identity_attention_passthrough_f64(values []f64, seq_len int, head_dim int) ![]f64 {
	if seq_len <= 0 || head_dim <= 0 {
		return error('perturbed_guidance: seq_len=${seq_len} and head_dim=${head_dim} must be > 0')
	}
	if seq_len > max_safe_int / head_dim {
		return error('perturbed_guidance: shape overflow seq_len=${seq_len} head_dim=${head_dim}')
	}
	expected := seq_len * head_dim
	if values.len != expected {
		return error('perturbed_guidance: values length ${values.len} != seq_len*head_dim (${expected})')
	}
	check_finite_slice_f64(values, 'perturbed_guidance.values')!
	return values.clone()
}

// apply_perturbed_guidance_single_f64 computes:
//   v_out = cond + perturbed_scale * (cond - perturbed)
pub fn apply_perturbed_guidance_single_f64(cond []f64, perturbed []f64, perturbed_scale f64) ![]f64 {
	check_pair_finite_f64(cond, perturbed, 'perturbed_guidance_single')!
	if !is_finite_f64(perturbed_scale) {
		return error('perturbed_guidance_single: perturbed_scale must be finite')
	}
	mut out := []f64{len: cond.len}
	for i in 0 .. cond.len {
		v := cond[i] + perturbed_scale * (cond[i] - perturbed[i])
		if !is_finite_f64(v) {
			return error('perturbed_guidance_single: non-finite output at index ${i}')
		}
		out[i] = v
	}
	return out
}

// apply_perturbed_guidance_f64 computes:
//   v_out = cond + (cfg_scale - 1.0) * (cond - uncond) + perturbed_scale * (cond - perturbed)
// so cfg_scale = 1.0 is the exact no-CFG identity (reduces to single-term PAG).
pub fn apply_perturbed_guidance_f64(cond []f64, uncond []f64, perturbed []f64, cfg PerturbedGuidanceConfig) ![]f64 {
	check_triple_finite_f64(cond, uncond, perturbed, 'perturbed_guidance')!
	if !is_finite_f64(cfg.cfg_scale) {
		return error('perturbed_guidance: cfg_scale must be finite')
	}
	if !is_finite_f64(cfg.perturbed_scale) {
		return error('perturbed_guidance: perturbed_scale must be finite')
	}
	mut out := []f64{len: cond.len}
	for i in 0 .. cond.len {
		v := cond[i] + (cfg.cfg_scale - 1.0) * (cond[i] - uncond[i]) +
			cfg.perturbed_scale * (cond[i] - perturbed[i])
		if !is_finite_f64(v) {
			return error('perturbed_guidance: non-finite output at index ${i}')
		}
		out[i] = v
	}
	return out
}

// ============================================================================
// 2. Normalized Attention Guidance (https://arxiv.org/abs/2505.21179)
// ============================================================================

// AttnGuidanceNormMode selects the vector norm used for attention-space clipping.
pub enum AttnGuidanceNormMode {
	l1
	l2
}

// AttnGuidanceConfig configures attention-space negative guidance extrapolation,
// norm ratio clipping, and convex blending back toward the positive branch.
//
// Guidance-scale convention (matching https://arxiv.org/abs/2505.21179 Eq. 1):
//   z_tilde = phi * pos - (phi - 1) * neg = pos + (phi - 1) * (pos - neg)
// Here phi = 1.0 is the exact no-guidance identity (corresponding to zero negative
// delta weight w = phi - 1 = 0.0), NOT phi = 0.0. Values phi < 1.0 are rejected.
//
// Norm convention: .l1 (default) uses per-token vector L1 norm sum(|v_i|). Use
// apply_normalized_attn_guidance_tokens_f64 for multi-token [seq_len, dim] buffers
// so each token is clipped independently. norm_eps guards near-zero denominators
// (pos_norm <= norm_eps clamps scale to 0.0; denom = max(tilde_norm, norm_eps)).
pub struct AttnGuidanceConfig {
pub:
	phi       f64                  = 1.0
	tau       f64                  = 1.0
	alpha     f64                  = 1.0
	norm_mode AttnGuidanceNormMode = .l1
	norm_eps  f64                  = 1e-8
}

fn vector_norm_f64(vals []f64, mode AttnGuidanceNormMode) f64 {
	if mode == .l1 {
		mut sum := 0.0
		for v in vals {
			sum += math.abs(v)
		}
		return sum
	}
	mut sum_sq := 0.0
	for v in vals {
		sum_sq += v * v
	}
	return math.sqrt(sum_sq)
}

fn validate_attn_guidance_cfg(cfg AttnGuidanceConfig) ! {
	if !is_finite_f64(cfg.phi) || cfg.phi < 1.0 {
		return error('normalized_attn_guidance: phi must be finite and >= 1.0 (1.0 is identity)')
	}
	if !is_finite_f64(cfg.tau) || cfg.tau <= 0.0 {
		return error('normalized_attn_guidance: tau must be finite and > 0.0')
	}
	if !is_finite_f64(cfg.alpha) || cfg.alpha < 0.0 || cfg.alpha > 1.0 {
		return error('normalized_attn_guidance: alpha must be finite and in [0.0, 1.0]')
	}
	if !is_finite_f64(cfg.norm_eps) || cfg.norm_eps <= 0.0 {
		return error('normalized_attn_guidance: norm_eps must be finite and > 0.0')
	}
}

// apply_normalized_attn_guidance_f64 computes NAG for a single vector/token:
//   z_tilde   = phi * pos - (phi - 1) * neg   (phi = 1.0 is exact identity: z_tilde = pos)
//   z_clipped = z_tilde * min(1, tau * ||pos|| / max(||z_tilde||, norm_eps))
//   z_out     = alpha * z_clipped + (1 - alpha) * pos
// When ||pos|| <= norm_eps and ||z_tilde|| > tau * ||pos||, scale clamps to 0.0.
pub fn apply_normalized_attn_guidance_f64(pos []f64, neg []f64, cfg AttnGuidanceConfig) ![]f64 {
	check_pair_finite_f64(pos, neg, 'normalized_attn_guidance')!
	validate_attn_guidance_cfg(cfg)!

	mut z_tilde := []f64{len: pos.len}
	phi_minus_1 := cfg.phi - 1.0
	for i in 0 .. pos.len {
		v := if phi_minus_1 == 0.0 {
			pos[i]
		} else {
			cfg.phi * pos[i] - phi_minus_1 * neg[i]
		}
		if !is_finite_f64(v) {
			return error('normalized_attn_guidance: non-finite extrapolation at index ${i}')
		}
		z_tilde[i] = v
	}

	pos_norm := vector_norm_f64(pos, cfg.norm_mode)
	tilde_norm := vector_norm_f64(z_tilde, cfg.norm_mode)
	if !is_finite_f64(pos_norm) || !is_finite_f64(tilde_norm) {
		return error('normalized_attn_guidance: non-finite norm during clipping')
	}

	limit := cfg.tau * pos_norm
	if !is_finite_f64(limit) {
		return error('normalized_attn_guidance: non-finite clipping limit')
	}
	mut scale := 1.0
	if tilde_norm > limit {
		if pos_norm <= cfg.norm_eps {
			scale = 0.0
		} else {
			denom := math.max(tilde_norm, cfg.norm_eps)
			scale = limit / denom
		}
	}
	if !is_finite_f64(scale) {
		return error('normalized_attn_guidance: non-finite clip scale')
	}

	one_minus_alpha := 1.0 - cfg.alpha
	mut out := []f64{len: pos.len}
	for i in 0 .. pos.len {
		z_clipped := z_tilde[i] * scale
		v := cfg.alpha * z_clipped + one_minus_alpha * pos[i]
		if !is_finite_f64(v) {
			return error('normalized_attn_guidance: non-finite output at index ${i}')
		}
		out[i] = v
	}
	return out
}

// apply_normalized_attn_guidance_tokens_f64 applies NAG independently per token row
// for a contiguous [seq_len, dim] buffer, ensuring each token's L1/L2 norm clipping
// is completely isolated from all other tokens (matching https://arxiv.org/abs/2505.21179).
pub fn apply_normalized_attn_guidance_tokens_f64(pos []f64, neg []f64, seq_len int, dim int, cfg AttnGuidanceConfig) ![]f64 {
	if seq_len <= 0 || dim <= 0 {
		return error('normalized_attn_guidance_tokens: seq_len=${seq_len} and dim=${dim} must be > 0')
	}
	if seq_len > max_safe_int / dim {
		return error('normalized_attn_guidance_tokens: shape overflow seq_len=${seq_len} dim=${dim}')
	}
	expected := seq_len * dim
	if pos.len != expected || neg.len != expected {
		return error('normalized_attn_guidance_tokens: length mismatch pos=${pos.len} neg=${neg.len} expected=${expected}')
	}
	validate_attn_guidance_cfg(cfg)!
	mut out := []f64{cap: expected}
	for t in 0 .. seq_len {
		off := t * dim
		row := apply_normalized_attn_guidance_f64(pos[off..off + dim], neg[off..off + dim], cfg)!
		out << row
	}
	return out
}

// ============================================================================
// 3. Zero-Terminal-SNR Beta Rescaling (https://arxiv.org/abs/2305.08891)
// ============================================================================

// enforce_zero_terminal_snr rescales a variance schedule betas so that
// sqrt(alpha_bar_0) is preserved and sqrt(alpha_bar_{T-1}) == 0.0 exactly,
// returning the recomputed betas in (0, 1].
pub fn enforce_zero_terminal_snr(betas []f64) ![]f64 {
	if betas.len < 2 {
		return error('zero_terminal_snr: betas length ${betas.len} must be >= 2')
	}
	t_len := betas.len
	mut sqrt_ab := []f64{len: t_len}
	mut alpha_bar := 1.0
	for i in 0 .. t_len {
		b := betas[i]
		if !is_finite_f64(b) || b <= 0.0 || b > 1.0 {
			return error('zero_terminal_snr: beta[${i}]=${b} must be finite and in (0, 1]')
		}
		if i < t_len - 1 && b == 1.0 {
			return error('zero_terminal_snr: intermediate beta[${i}]=1.0 collapses schedule before final step')
		}
		alpha_bar *= (1.0 - b)
		if !is_finite_f64(alpha_bar) || alpha_bar < 0.0 {
			return error('zero_terminal_snr: invalid cumulative alpha at index ${i}')
		}
		if i < t_len - 1 && alpha_bar == 0.0 {
			return error('zero_terminal_snr: cumulative alpha underflowed to 0 before final step at index ${i}')
		}
		sqrt_ab[i] = math.sqrt(alpha_bar)
	}

	s0 := sqrt_ab[0]
	s_t := sqrt_ab[t_len - 1]
	denom := s0 - s_t
	if !is_finite_f64(denom) || denom <= 0.0 {
		return error('zero_terminal_snr: schedule must have strictly positive decay (s0=${s0}, sT=${s_t})')
	}

	mut ab_new := []f64{len: t_len}
	for i in 0 .. t_len {
		mut s_new := 0.0
		if i == 0 {
			s_new = s0
		} else if i == t_len - 1 {
			s_new = 0.0
		} else {
			s_new = ((sqrt_ab[i] - s_t) / denom) * s0
		}
		ab_val := s_new * s_new
		if !is_finite_f64(ab_val) || ab_val < 0.0 || ab_val > 1.0 {
			return error('zero_terminal_snr: rescaled alpha_bar out of [0, 1] at index ${i}')
		}
		if i < t_len - 1 && ab_val == 0.0 {
			return error('zero_terminal_snr: rescaled alpha_bar collapsed to 0 before final step at index ${i}')
		}
		ab_new[i] = ab_val
	}

	mut out := []f64{len: t_len}
	out[0] = 1.0 - ab_new[0]
	for i in 1 .. t_len {
		alpha_i := ab_new[i] / ab_new[i - 1]
		beta_i := 1.0 - alpha_i
		if !is_finite_f64(beta_i) || beta_i <= 0.0 || beta_i > 1.0 {
			return error('zero_terminal_snr: recomputed beta[${i}]=${beta_i} out of (0, 1]')
		}
		out[i] = beta_i
	}
	if !is_finite_f64(out[0]) || out[0] <= 0.0 || out[0] >= 1.0 {
		return error('zero_terminal_snr: recomputed beta[0]=${out[0]} out of (0, 1)')
	}
	// Guarantee exact terminal zero-SNR value.
	out[t_len - 1] = 1.0
	return out
}

// ============================================================================
// 4. Sigma-Based Denoiser Preconditioning (https://arxiv.org/abs/2206.00364)
// ============================================================================

// PrecondCoeffs holds the four network-wrapper preconditioning scalars.
pub struct PrecondCoeffs {
pub:
	c_skip  f64
	c_out   f64
	c_in    f64
	c_noise f64
}

fn validate_sigma_pair(sigma f64, sigma_data f64, label string) ! {
	if !is_finite_f64(sigma) || sigma <= 0.0 {
		return error('${label}: sigma must be finite and > 0.0')
	}
	if !is_finite_f64(sigma_data) || sigma_data <= 0.0 {
		return error('${label}: sigma_data must be finite and > 0.0')
	}
}

// precond_c_skip returns sigma_data^2 / (sigma^2 + sigma_data^2).
pub fn precond_c_skip(sigma f64, sigma_data f64) !f64 {
	validate_sigma_pair(sigma, sigma_data, 'c_skip')!
	sd2 := sigma_data * sigma_data
	denom_sq := sigma * sigma + sd2
	val := sd2 / denom_sq
	if !is_finite_f64(val) {
		return error('c_skip: non-finite result')
	}
	return val
}

// precond_c_out returns (sigma * sigma_data) / sqrt(sigma^2 + sigma_data^2).
pub fn precond_c_out(sigma f64, sigma_data f64) !f64 {
	validate_sigma_pair(sigma, sigma_data, 'c_out')!
	denom := math.hypot(sigma, sigma_data)
	val := (sigma * sigma_data) / denom
	if !is_finite_f64(val) {
		return error('c_out: non-finite result')
	}
	return val
}

// precond_c_in returns 1 / sqrt(sigma^2 + sigma_data^2).
pub fn precond_c_in(sigma f64, sigma_data f64) !f64 {
	validate_sigma_pair(sigma, sigma_data, 'c_in')!
	denom := math.hypot(sigma, sigma_data)
	val := 1.0 / denom
	if !is_finite_f64(val) {
		return error('c_in: non-finite result')
	}
	return val
}

// precond_c_noise returns 0.25 * ln(sigma).
pub fn precond_c_noise(sigma f64) !f64 {
	if !is_finite_f64(sigma) || sigma <= 0.0 {
		return error('c_noise: sigma must be finite and > 0.0')
	}
	val := 0.25 * math.log(sigma)
	if !is_finite_f64(val) {
		return error('c_noise: non-finite result')
	}
	return val
}

// compute_precond_coeffs computes all four preconditioning scalars together.
pub fn compute_precond_coeffs(sigma f64, sigma_data f64) !PrecondCoeffs {
	return PrecondCoeffs{
		c_skip:  precond_c_skip(sigma, sigma_data)!
		c_out:   precond_c_out(sigma, sigma_data)!
		c_in:    precond_c_in(sigma, sigma_data)!
		c_noise: precond_c_noise(sigma)!
	}
}

// apply_precond_denoiser_f64 evaluates the preconditioned denoiser wrapper:
//   D(x; sigma) = c_skip * x + c_out * model(c_in * x, c_noise)
pub fn apply_precond_denoiser_f64(x []f64, sigma f64, sigma_data f64, model fn ([]f64, f64) ![]f64) ![]f64 {
	check_finite_slice_f64(x, 'precond_denoiser.x')!
	coeffs := compute_precond_coeffs(sigma, sigma_data)!
	mut scaled_in := []f64{len: x.len}
	for i in 0 .. x.len {
		v := coeffs.c_in * x[i]
		if !is_finite_f64(v) {
			return error('precond_denoiser: non-finite scaled input at index ${i}')
		}
		scaled_in[i] = v
	}
	raw_out := model(scaled_in, coeffs.c_noise)!
	if raw_out.len != x.len {
		return error('precond_denoiser: model output len ${raw_out.len} != input len ${x.len}')
	}
	check_finite_slice_f64(raw_out, 'precond_denoiser.model_out')!
	mut out := []f64{len: x.len}
	for i in 0 .. x.len {
		v := coeffs.c_skip * x[i] + coeffs.c_out * raw_out[i]
		if !is_finite_f64(v) {
			return error('precond_denoiser: non-finite output at index ${i}')
		}
		out[i] = v
	}
	return out
}

// ============================================================================
// 5. Eta-Step Implicit Sampler (https://arxiv.org/abs/2010.02502, Eq. 12 & 16)
// ============================================================================

fn validate_ddim_params(alpha_bar_t f64, alpha_bar_prev f64, eta f64) ! {
	if !is_finite_f64(alpha_bar_t) || alpha_bar_t <= 0.0 || alpha_bar_t >= 1.0 {
		return error('ddim_step: alpha_bar_t=${alpha_bar_t} must be finite and in (0, 1)')
	}
	if !is_finite_f64(alpha_bar_prev) || alpha_bar_prev <= 0.0 || alpha_bar_prev > 1.0 {
		return error('ddim_step: alpha_bar_prev=${alpha_bar_prev} must be finite and in (0, 1]')
	}
	if alpha_bar_prev < alpha_bar_t {
		return error('ddim_step: alpha_bar_prev=${alpha_bar_prev} must be >= alpha_bar_t=${alpha_bar_t}')
	}
	if !is_finite_f64(eta) || eta < 0.0 || eta > 1.0 {
		return error('ddim_step: eta=${eta} must be finite and in [0, 1]')
	}
}

// ddim_sigma_f64 computes the transition standard deviation (Eq. 16):
//   sigma_t = eta * sqrt(((1 - alpha_bar_prev) / (1 - alpha_bar_t)) * (1 - alpha_bar_t / alpha_bar_prev))
pub fn ddim_sigma_f64(alpha_bar_t f64, alpha_bar_prev f64, eta f64) !f64 {
	validate_ddim_params(alpha_bar_t, alpha_bar_prev, eta)!
	ratio_1 := (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)
	ratio_2 := 1.0 - alpha_bar_t / alpha_bar_prev
	var := ratio_1 * ratio_2
	if !is_finite_f64(var) || var < -1e-15 {
		return error('ddim_sigma: invalid variance term ${var}')
	}
	clamped_var := if var < 0.0 { 0.0 } else { var }
	sigma_t := eta * math.sqrt(clamped_var)
	if !is_finite_f64(sigma_t) {
		return error('ddim_sigma: non-finite sigma_t')
	}
	return sigma_t
}

// ddim_step_f64 executes one reverse transition step (Eq. 12 & Eq. 16).
// When eta == 0.0 the transition is deterministic ODE; when eta == 1.0 it matches
// the exact DDPM posterior reverse transition.
pub fn ddim_step_f64(x_t []f64, eps_pred []f64, alpha_bar_t f64, alpha_bar_prev f64, eta f64, noise []f64) ![]f64 {
	check_pair_finite_f64(x_t, eps_pred, 'ddim_step')!
	sigma_t := ddim_sigma_f64(alpha_bar_t, alpha_bar_prev, eta)!

	if sigma_t > 0.0 {
		if noise.len != x_t.len {
			return error('ddim_step: noise length ${noise.len} != x_t length ${x_t.len}')
		}
		check_finite_slice_f64(noise, 'ddim_step.noise')!
	} else if noise.len > 0 {
		if noise.len != x_t.len {
			return error('ddim_step: noise length ${noise.len} != x_t length ${x_t.len}')
		}
		check_finite_slice_f64(noise, 'ddim_step.noise')!
	}

	sqrt_ab_t := math.sqrt(alpha_bar_t)
	sqrt_one_minus_ab_t := math.sqrt(1.0 - alpha_bar_t)
	sqrt_ab_prev := math.sqrt(alpha_bar_prev)

	dir_var := 1.0 - alpha_bar_prev - sigma_t * sigma_t
	if !is_finite_f64(dir_var) || dir_var < -1e-12 {
		return error('ddim_step: negative direction variance ${dir_var}')
	}
	dir_coeff := math.sqrt(if dir_var < 0.0 { 0.0 } else { dir_var })

	mut out := []f64{len: x_t.len}
	for i in 0 .. x_t.len {
		pred_x0 := (x_t[i] - sqrt_one_minus_ab_t * eps_pred[i]) / sqrt_ab_t
		noise_term := if sigma_t > 0.0 { sigma_t * noise[i] } else { 0.0 }
		v := sqrt_ab_prev * pred_x0 + dir_coeff * eps_pred[i] + noise_term
		if !is_finite_f64(v) {
			return error('ddim_step: non-finite output at index ${i}')
		}
		out[i] = v
	}
	return out
}

// ============================================================================
// 6. Log-SNR 3rd-Order Multistep Integrator (https://arxiv.org/abs/2211.01095)
// ============================================================================

// MultistepSolverState tracks the sliding window of up to 3 recent clean-data
// model predictions and their log-SNR values lambda = ln(alpha / sigma).
pub struct MultistepSolverState {
pub mut:
	model_outputs [][]f64
	lambdas       []f64
	expected_len  int
	last_order    int
	step_count    int
}

// reset clears all multistep history so a new trajectory starts at order 1.
pub fn (mut s MultistepSolverState) reset() {
	s.model_outputs = [][]f64{}
	s.lambdas = []f64{}
	s.expected_len = 0
	s.last_order = 0
	s.step_count = 0
}

// current_order returns the number of cached evaluations (0..3) available for order ramp.
pub fn (s &MultistepSolverState) current_order() int {
	return s.lambdas.len
}

// compute_log_snr_f64 computes lambda = ln(alpha / sigma).
pub fn compute_log_snr_f64(alpha f64, sigma f64) !f64 {
	if !is_finite_f64(alpha) || alpha <= 0.0 {
		return error('log_snr: alpha must be finite and > 0.0')
	}
	if !is_finite_f64(sigma) || sigma <= 0.0 {
		return error('log_snr: sigma must be finite and > 0.0')
	}
	val := math.log(alpha / sigma)
	if !is_finite_f64(val) {
		return error('log_snr: non-finite lambda')
	}
	return val
}

// exp_integral_weights_f64 computes the exact exponential integral weights:
//   I_k(h) = int_0^h exp(u - h) * u^k du   for k = 0, 1, 2
// Uses convergent Taylor series for small h < 0.05 to avoid catastrophic cancellation.
fn exp_integral_weights_f64(h f64) (f64, f64, f64) {
	if math.abs(h) < multistep_taylor_switch_h {
		// I_0 = sum_{n=1} (-1)^{n-1} h^n / n!
		// I_1 = sum_{n=2} (-1)^n     h^n / n!
		// I_2 = 2 * sum_{n=3} (-1)^{n-1} h^n / n!
		mut term := h
		mut i0 := term
		mut i1 := 0.0
		mut i2 := 0.0
		for n := 2; n <= multistep_taylor_terms; n++ {
			term = -term * h / f64(n)
			i0 += term
			i1 -= term
			if n >= 3 {
				i2 += 2.0 * term
			}
		}
		return i0, i1, i2
	}
	neg_expm1 := -math.expm1(-h)
	i0 := neg_expm1
	i1 := h - i0
	i2 := h * h - 2.0 * i1
	return i0, i1, i2
}

// step_f64 advances the data-prediction probability flow ODE from (alpha_s, sigma_s)
// to (alpha_t, sigma_t) using exact log-SNR exponential multistep integration with
// automatic 1M -> 2M -> 3M order ramping.
pub fn (mut s MultistepSolverState) step_f64(x_s []f64, model_x0 []f64, alpha_s f64, sigma_s f64, alpha_t f64, sigma_t f64) ![]f64 {
	check_pair_finite_f64(x_s, model_x0, 'multistep_3m')!
	if s.expected_len > 0 && x_s.len != s.expected_len {
		return error('multistep_3m: vector len ${x_s.len} != expected ${s.expected_len}')
	}
	if !is_finite_f64(alpha_t) || alpha_t <= 0.0 {
		return error('multistep_3m: alpha_t must be finite and > 0.0')
	}
	if !is_finite_f64(sigma_t) || sigma_t < 0.0 {
		return error('multistep_3m: sigma_t must be finite and >= 0.0')
	}
	lambda_s := compute_log_snr_f64(alpha_s, sigma_s)!
	if s.lambdas.len > 0 && lambda_s <= s.lambdas[s.lambdas.len - 1] {
		return error('multistep_3m: lambda_s=${lambda_s} must strictly exceed previous lambda=${s.lambdas[s.lambdas.len - 1]} (last_order=${s.last_order})')
	}

	// Exact terminal limit when sigma_t == 0.0 (lambda_t -> +inf).
	if sigma_t == 0.0 {
		mut out_final := []f64{len: x_s.len}
		for i in 0 .. x_s.len {
			v := alpha_t * model_x0[i]
			if !is_finite_f64(v) {
				return error('multistep_3m: non-finite terminal output at index ${i}')
			}
			out_final[i] = v
		}
		s.push_history(model_x0, lambda_s, x_s.len)
		s.last_order = 1
		s.step_count++
		return out_final
	}

	lambda_t := compute_log_snr_f64(alpha_t, sigma_t)!
	h := lambda_t - lambda_s
	if !is_finite_f64(h) || h <= 0.0 {
		return error('multistep_3m: step size h=${h} must be finite and > 0.0 (lambda_t > lambda_s)')
	}

	sigma_ratio := sigma_t / sigma_s
	i0, i1, i2 := exp_integral_weights_f64(h)
	hist_len := s.lambdas.len
	order := if hist_len >= 2 {
		3
	} else if hist_len == 1 {
		2
	} else {
		1
	}

	mut out := []f64{len: x_s.len}
	if order == 1 {
		for i in 0 .. x_s.len {
			v := sigma_ratio * x_s[i] + alpha_t * (i0 * model_x0[i])
			if !is_finite_f64(v) {
				return error('multistep_3m: non-finite 1M output at index ${i}')
			}
			out[i] = v
		}
	} else if order == 2 {
		m1 := s.model_outputs[hist_len - 1]
		h0 := lambda_s - s.lambdas[hist_len - 1]
		for i in 0 .. x_s.len {
			d10 := (model_x0[i] - m1[i]) / h0
			v := sigma_ratio * x_s[i] + alpha_t * (i0 * model_x0[i] + i1 * d10)
			if !is_finite_f64(v) {
				return error('multistep_3m: non-finite 2M output at index ${i}')
			}
			out[i] = v
		}
	} else {
		m1 := s.model_outputs[hist_len - 1]
		m2 := s.model_outputs[hist_len - 2]
		h0 := lambda_s - s.lambdas[hist_len - 1]
		h1 := s.lambdas[hist_len - 1] - s.lambdas[hist_len - 2]
		h01 := h0 + h1
		for i in 0 .. x_s.len {
			d10 := (model_x0[i] - m1[i]) / h0
			d11 := (m1[i] - m2[i]) / h1
			d2 := (d10 - d11) / h01
			d1_at_s := d10 + h0 * d2
			v := sigma_ratio * x_s[i] + alpha_t * (i0 * model_x0[i] + i1 * d1_at_s + i2 * d2)
			if !is_finite_f64(v) {
				return error('multistep_3m: non-finite 3M output at index ${i}')
			}
			out[i] = v
		}
	}

	s.push_history(model_x0, lambda_s, x_s.len)
	s.last_order = order
	s.step_count++
	return out
}

fn (mut s MultistepSolverState) push_history(model_x0 []f64, lambda_s f64, vec_len int) {
	s.expected_len = vec_len
	s.model_outputs << model_x0.clone()
	s.lambdas << lambda_s
	if s.lambdas.len > 3 {
		s.model_outputs.delete(0)
		s.lambdas.delete(0)
	}
}

// ============================================================================
// 7. First-Block Residual Relative-L1 Cache Gate
// ============================================================================

// FirstBlockCacheConfig configures block-0 residual threshold gating for skipping
// remaining transformer blocks and reusing the cached tail residual.
pub struct FirstBlockCacheConfig {
pub:
	rel_l1_thresh        f64
	total_steps          int
	force_first_steps    int  = 1
	force_last_step      bool = true
	max_consecutive_hits int
	norm_eps             f64 = 1e-8
}

// FirstBlockCacheDecision reports whether the tail blocks may reuse their cached residual.
pub struct FirstBlockCacheDecision {
pub:
	reuse  bool
	rel_l1 f64
	reason string
}

// FirstBlockCacheState tracks block-0 anchor residuals and the cached tail residual.
pub struct FirstBlockCacheState {
pub mut:
	prev_first_res   []f64
	cached_tail_res  []f64
	has_prev         bool
	has_tail         bool
	awaiting_tail    bool
	last_step_index  int = -1
	consecutive_hits int
	recompute_count  int
	reuse_count      int
}

// reset clears all cached residuals, step history, and counters.
pub fn (mut s FirstBlockCacheState) reset() {
	s.prev_first_res = []f64{}
	s.cached_tail_res = []f64{}
	s.has_prev = false
	s.has_tail = false
	s.awaiting_tail = false
	s.last_step_index = -1
	s.consecutive_hits = 0
	s.recompute_count = 0
	s.reuse_count = 0
}

fn validate_first_block_cache_cfg(cfg FirstBlockCacheConfig) ! {
	if !is_finite_f64(cfg.rel_l1_thresh) || cfg.rel_l1_thresh < 0.0 {
		return error('first_block_cache: rel_l1_thresh must be finite and >= 0.0')
	}
	if cfg.total_steps < 1 {
		return error('first_block_cache: total_steps must be >= 1')
	}
	if cfg.force_first_steps < 1 {
		return error('first_block_cache: force_first_steps must be >= 1')
	}
	if cfg.max_consecutive_hits < 0 {
		return error('first_block_cache: max_consecutive_hits must be >= 0')
	}
	if !is_finite_f64(cfg.norm_eps) || cfg.norm_eps <= 0.0 {
		return error('first_block_cache: norm_eps must be finite and > 0.0')
	}
}

// needs_force_recompute reports whether step_index must skip relative-L1 comparison
// (first/last step guards, cold cache, or consecutive-hit cap).
pub fn (s &FirstBlockCacheState) needs_force_recompute(step_index int, cfg FirstBlockCacheConfig) bool {
	return step_index < cfg.force_first_steps
		|| (cfg.force_last_step && step_index == cfg.total_steps - 1)
		|| !s.has_prev || !s.has_tail
		|| (cfg.max_consecutive_hits > 0 && s.consecutive_hits >= cfg.max_consecutive_hits)
}

// step_rel_l1 evaluates whether the tail blocks should be recomputed or reused
// from a precomputed relative L1 change (CPU or GPU).
// When reuse == false, the caller must invoke mark_tail_committed before the next step.
pub fn (mut s FirstBlockCacheState) step_rel_l1(step_index int, rel_l1 f64, zero_to_nonzero bool, cfg FirstBlockCacheConfig) !FirstBlockCacheDecision {
	validate_first_block_cache_cfg(cfg)!
	if step_index < 0 || step_index >= cfg.total_steps {
		return error('first_block_cache: step_index=${step_index} out of [0, ${cfg.total_steps})')
	}
	if s.awaiting_tail {
		return error('first_block_cache: previous recompute step missing commit_tail_residual call')
	}
	if step_index <= s.last_step_index {
		return error('first_block_cache: step_index=${step_index} must strictly advance past ${s.last_step_index}')
	}
	if !is_finite_f64(rel_l1) || rel_l1 < 0.0 {
		return error('first_block_cache: rel_l1 must be finite and >= 0.0')
	}

	mut force_reason := ''
	if step_index < cfg.force_first_steps {
		force_reason = 'force_first_step'
	} else if cfg.force_last_step && step_index == cfg.total_steps - 1 {
		force_reason = 'force_last_step'
	} else if !s.has_prev || !s.has_tail {
		force_reason = 'cold_cache'
	} else if zero_to_nonzero {
		force_reason = 'zero_anchor_transition'
	} else if cfg.max_consecutive_hits > 0 && s.consecutive_hits >= cfg.max_consecutive_hits {
		force_reason = 'max_consecutive_hits'
	} else if rel_l1 >= cfg.rel_l1_thresh {
		force_reason = 'threshold_exceeded'
	}

	s.last_step_index = step_index
	if force_reason.len > 0 {
		s.has_prev = true
		s.awaiting_tail = true
		s.consecutive_hits = 0
		s.recompute_count++
		return FirstBlockCacheDecision{
			reuse:  false
			rel_l1: rel_l1
			reason: force_reason
		}
	}

	s.consecutive_hits++
	s.reuse_count++
	return FirstBlockCacheDecision{
		reuse:  true
		rel_l1: rel_l1
		reason: 'cache_hit'
	}
}

// mark_tail_committed completes a pending recompute transition for GPU-resident caches.
pub fn (mut s FirstBlockCacheState) mark_tail_committed() ! {
	if !s.awaiting_tail {
		return error('first_block_cache: commit_tail_residual called without pending recompute')
	}
	s.has_tail = true
	s.awaiting_tail = false
}

// ============================================================================
// 8. Finite-Difference Taylor Feature Forecaster (https://arxiv.org/abs/2503.06923)
// ============================================================================

// FeatureForecastConfig configures the N-th order (1 <= order <= 4) finite-difference
// Taylor polynomial feature forecaster.
pub struct FeatureForecastConfig {
pub:
	order       int = 2
	feature_dim int
}

pub fn validate_feature_forecast_cfg(cfg FeatureForecastConfig) ! {
	if cfg.order < 1 || cfg.order > max_forecast_order {
		return error('feature_forecast: order=${cfg.order} must be in [1, ${max_forecast_order}]')
	}
	if cfg.feature_dim < 1 {
		return error('feature_forecast: feature_dim=${cfg.feature_dim} must be >= 1')
	}
}

// ============================================================================
// 9. UNet Skip-Branch Reuse Controller (https://arxiv.org/abs/2312.00858)
// ============================================================================

// SkipBranchCacheConfig configures high-level UNet skip-branch reuse across steps.
pub struct SkipBranchCacheConfig {
pub:
	total_steps           int
	num_branches          int
	branch_depth          int
	interval              int = 2
	use_non_uniform       bool
	center_ratio          f64 = 0.5
	non_uniform_power     f64 = 3.0
	custom_keyframe_steps []int
	force_first_step      bool = true
	force_last_step       bool = true
}

// SkipBranchDecision reports whether the full deep UNet branch must be executed.
pub struct SkipBranchDecision {
pub:
	recompute    bool
	branch_depth int
	reason       string
}

// SkipBranchCacheState tracks cached high-level skip-branch activations and schedule state.
pub struct SkipBranchCacheState {
pub:
	keyframe_steps []int
pub mut:
	cached_features     []f64
	cached_branch_depth int = -1
	cached_at_step      int = -1
	last_step_index     int = -1
	has_cached          bool
	awaiting_store      bool
	invalidated         bool
	recompute_count     int
	reuse_count         int
}

fn validate_skip_branch_cfg(cfg &SkipBranchCacheConfig) ! {
	if cfg.total_steps < 1 {
		return error('skip_branch_cache: total_steps must be >= 1')
	}
	if cfg.num_branches < 1 {
		return error('skip_branch_cache: num_branches must be >= 1')
	}
	if cfg.branch_depth < 0 || cfg.branch_depth >= cfg.num_branches {
		return error('skip_branch_cache: branch_depth=${cfg.branch_depth} out of [0, ${cfg.num_branches})')
	}
	if cfg.interval < 1 {
		return error('skip_branch_cache: interval must be >= 1')
	}
	if !is_finite_f64(cfg.center_ratio) || cfg.center_ratio < 0.0 || cfg.center_ratio > 1.0 {
		return error('skip_branch_cache: center_ratio must be finite and in [0.0, 1.0]')
	}
	if !is_finite_f64(cfg.non_uniform_power) || cfg.non_uniform_power < 1.0 {
		return error('skip_branch_cache: non_uniform_power must be finite and >= 1.0')
	}
	if cfg.custom_keyframe_steps.len > 0 {
		mut prev := -1
		for idx, st in cfg.custom_keyframe_steps {
			if st < 0 || st >= cfg.total_steps {
				return error('skip_branch_cache: custom_keyframe_steps[${idx}]=${st} out of [0, ${cfg.total_steps})')
			}
			if st <= prev {
				return error('skip_branch_cache: custom_keyframe_steps must be strictly increasing')
			}
			prev = st
		}
	}
}

fn insert_unique_sorted_step(mut steps []int, val int) {
	if steps.len == 0 || val > steps[steps.len - 1] {
		steps << val
		return
	}
	for i in 0 .. steps.len {
		if steps[i] == val {
			return
		}
		if val < steps[i] {
			steps.insert(i, val)
			return
		}
	}
}

// build_skip_branch_schedule returns the sorted unique keyframe step indices
// where the deep UNet skip branch must be recomputed.
pub fn build_skip_branch_schedule(cfg &SkipBranchCacheConfig) ![]int {
	validate_skip_branch_cfg(cfg)!
	last_step := cfg.total_steps - 1
	mut steps := []int{}

	if cfg.custom_keyframe_steps.len > 0 {
		steps = cfg.custom_keyframe_steps.clone()
	} else if last_step == 0 {
		steps << 0
	} else if cfg.interval == 1 {
		for s in 0 .. cfg.total_steps {
			steps << s
		}
	} else if cfg.use_non_uniform {
		t_max := f64(last_step)
		num_kf := int(math.ceil(t_max / f64(cfg.interval))) + 1
		center := cfg.center_ratio * t_max
		inv_p := 1.0 / cfg.non_uniform_power
		a := -math.pow(center, inv_p)
		b := math.pow(t_max - center, inv_p)
		for i in 0 .. num_kf {
			frac := if num_kf > 1 { f64(i) / f64(num_kf - 1) } else { 0.0 }
			w := a + frac * (b - a)
			signed_pow := if w < 0.0 {
				-math.pow(-w, cfg.non_uniform_power)
			} else {
				math.pow(w, cfg.non_uniform_power)
			}
			raw := center + signed_pow
			mut st := int(math.round(raw))
			if st < 0 {
				st = 0
			} else if st > last_step {
				st = last_step
			}
			insert_unique_sorted_step(mut steps, st)
		}
	} else {
		for s := 0; s < cfg.total_steps; s += cfg.interval {
			steps << s
		}
	}

	if cfg.force_first_step {
		insert_unique_sorted_step(mut steps, 0)
	}
	if cfg.force_last_step {
		insert_unique_sorted_step(mut steps, last_step)
	}
	return steps
}

// new_skip_branch_cache_state creates a validated skip-branch reuse controller.
pub fn new_skip_branch_cache_state(cfg &SkipBranchCacheConfig) !SkipBranchCacheState {
	schedule := build_skip_branch_schedule(cfg)!
	return SkipBranchCacheState{
		keyframe_steps: schedule
	}
}

// reset clears all state and counters for a new denoising trajectory.
pub fn (mut s SkipBranchCacheState) reset() {
	s.cached_features = []f64{}
	s.cached_branch_depth = -1
	s.cached_at_step = -1
	s.last_step_index = -1
	s.has_cached = false
	s.awaiting_store = false
	s.invalidated = false
	s.recompute_count = 0
	s.reuse_count = 0
}

fn contains_step(steps []int, target int) bool {
	for s in steps {
		if s == target {
			return true
		}
	}
	return false
}

// begin_step decides whether step_index recomputes the deep branch past cfg.branch_depth
// or reuses the previously stored skip-branch features.
pub fn (mut s SkipBranchCacheState) begin_step(step_index int, cfg &SkipBranchCacheConfig) !SkipBranchDecision {
	validate_skip_branch_cfg(cfg)!
	expected_sched := build_skip_branch_schedule(cfg)!
	if expected_sched != s.keyframe_steps {
		return error('skip_branch_cache: cfg schedule ${expected_sched} does not match state schedule ${s.keyframe_steps}')
	}
	if step_index < 0 || step_index >= cfg.total_steps {
		return error('skip_branch_cache: step_index=${step_index} out of [0, ${cfg.total_steps})')
	}
	if s.awaiting_store {
		return error('skip_branch_cache: previous recompute step missing store_features call')
	}
	if step_index <= s.last_step_index {
		return error('skip_branch_cache: step_index=${step_index} must strictly advance past ${s.last_step_index}')
	}

	mut reason := ''
	if s.invalidated {
		reason = 'invalidated'
	} else if cfg.force_first_step && step_index == 0 {
		reason = 'force_first_step'
	} else if cfg.force_last_step && step_index == cfg.total_steps - 1 {
		reason = 'force_last_step'
	} else if !s.has_cached {
		reason = 'cold_cache'
	} else if s.cached_branch_depth != cfg.branch_depth {
		reason = 'branch_depth_changed'
	} else if s.cached_at_step < 0 || s.cached_at_step >= step_index {
		reason = 'stale_cache_step'
	} else if contains_step(s.keyframe_steps, step_index) {
		reason = 'scheduled_keyframe'
	}

	s.last_step_index = step_index
	if reason.len > 0 {
		s.invalidated = false
		s.awaiting_store = true
		s.recompute_count++
		return SkipBranchDecision{
			recompute:    true
			branch_depth: cfg.branch_depth
			reason:       reason
		}
	}

	s.reuse_count++
	return SkipBranchDecision{
		recompute:    false
		branch_depth: cfg.branch_depth
		reason:       'cache_hit'
	}
}

// store_features stores the computed skip-branch features for the pending recompute step.
pub fn (mut s SkipBranchCacheState) store_features(step_index int, branch_depth int, features []f64) ! {
	if !s.awaiting_store {
		return error('skip_branch_cache: store_features called without pending recompute')
	}
	if step_index != s.last_step_index {
		return error('skip_branch_cache: step_index=${step_index} != active step ${s.last_step_index}')
	}
	if branch_depth < 0 {
		return error('skip_branch_cache: branch_depth=${branch_depth} must be >= 0')
	}
	check_finite_slice_f64(features, 'skip_branch_cache.features')!
	if s.has_cached && s.cached_branch_depth == branch_depth
		&& features.len != s.cached_features.len {
		return error('skip_branch_cache: features len ${features.len} != cached len ${s.cached_features.len}')
	}
	s.cached_features = features.clone()
	s.cached_branch_depth = branch_depth
	s.cached_at_step = step_index
	s.has_cached = true
	s.awaiting_store = false
}

// ============================================================================
// 10. Spatial-Blur Attention Contrast Guidance
// ============================================================================

// apply_blur_contrast_guidance_f32 computes a separable 2D box-blurred baseline
// per channel and pushes high-frequency detail away from that baseline inside
// regions where normalized L2 channel energy meets cfg.thresh.
// scale == 0.0 or blur_radius == 0 returns an exact clone of cond.
pub fn apply_blur_contrast_guidance_f32(cond []f32, ch int, h int, w int, cfg core.BlurContrastGuidanceConfig) ![]f32 {
	if ch <= 0 || h <= 0 || w <= 0 {
		return error('blur_contrast_guidance: invalid dims ${ch}x${h}x${w}')
	}
	if ch > max_safe_int / h || ch * h > max_safe_int / w {
		return error('blur_contrast_guidance: shape overflow ${ch}x${h}x${w}')
	}
	hw := h * w
	expected := ch * hw
	if cond.len != expected {
		return error('blur_contrast_guidance: cond length ${cond.len} != ${expected}')
	}
	if !is_finite_f64(cfg.scale) || cfg.scale < 0.0 {
		return error('blur_contrast_guidance: scale must be finite and >= 0.0, got ${cfg.scale}')
	}
	if cfg.blur_radius < 0 || cfg.blur_radius > 64 {
		return error('blur_contrast_guidance: blur_radius=${cfg.blur_radius} out of [0, 64]')
	}
	if !is_finite_f64(cfg.thresh) || cfg.thresh < 0.0 || cfg.thresh > 1.0 {
		return error('blur_contrast_guidance: thresh must be finite in [0.0, 1.0], got ${cfg.thresh}')
	}
	for i, v in cond {
		if !core.is_finite_f32(v) {
			return error('blur_contrast_guidance: non-finite cond value at index ${i}')
		}
	}
	if cfg.scale == 0.0 || cfg.blur_radius == 0 {
		return cond.clone()
	}

	// Compute normalized per-pixel L2 activation energy for attention masking.
	mut energy := []f64{len: hw}
	mut e_min := math.inf(1)
	mut e_max := math.inf(-1)
	for p := 0; p < hw; p++ {
		mut sum_sq := 0.0
		for c := 0; c < ch; c++ {
			v := f64(cond[c * hw + p])
			sum_sq += v * v
		}
		e := math.sqrt(sum_sq)
		energy[p] = e
		if e < e_min {
			e_min = e
		}
		if e > e_max {
			e_max = e
		}
	}
	e_span := e_max - e_min
	mut mask := []f64{len: hw}
	for p := 0; p < hw; p++ {
		e_norm := if e_span > 1e-12 { (energy[p] - e_min) / e_span } else { 0.0 }
		mask[p] = if e_norm >= cfg.thresh { 1.0 } else { 0.0 }
	}

	// Separable 2D box blur baseline per channel with replicate borders.
	r := cfg.blur_radius
	win := f64(2 * r + 1)
	mut tmp := []f64{len: hw}
	mut out := []f32{len: expected}
	for c := 0; c < ch; c++ {
		off := c * hw
		for y := 0; y < h; y++ {
			row := y * w
			for x := 0; x < w; x++ {
				mut acc := 0.0
				for k := -r; k <= r; k++ {
					sx := if x + k < 0 {
						0
					} else if x + k >= w {
						w - 1
					} else {
						x + k
					}
					acc += f64(cond[off + row + sx])
				}
				tmp[row + x] = acc / win
			}
		}
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				mut acc := 0.0
				for k := -r; k <= r; k++ {
					sy := if y + k < 0 {
						0
					} else if y + k >= h {
						h - 1
					} else {
						y + k
					}
					acc += tmp[sy * w + x]
				}
				p := y * w + x
				orig := f64(cond[off + p])
				blurred := acc / win
				guided := orig + cfg.scale * mask[p] * (orig - blurred)
				val := f32(guided)
				if !core.is_finite_f32(val) {
					return error('blur_contrast_guidance: non-finite output at ch=${c} (${x},${y})')
				}
				out[off + p] = val
			}
		}
	}
	return out
}
