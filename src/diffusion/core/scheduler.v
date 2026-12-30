module core

import math

const philox_m0 = u32(0xD2511F53)
const philox_m1 = u32(0xCD9E8D57)
const philox_w0 = u32(0x9E3779B9)
const philox_w1 = u32(0xBB67AE85)

// compute_dynamic_mu linearly maps packed latent sequence length to log-shift mu.
pub fn compute_dynamic_mu(seq_len int, base_seq_len int, max_seq_len int, base_shift f64, max_shift f64) f64 {
	if max_seq_len <= base_seq_len {
		return base_shift
	}
	m := (max_shift - base_shift) / f64(max_seq_len - base_seq_len)
	b := base_shift - m * f64(base_seq_len)
	mut mu := f64(seq_len) * m + b
	if mu < base_shift {
		mu = base_shift
	} else if mu > max_shift {
		mu = max_shift
	}
	return mu
}

pub fn build_flow_match_sigmas(steps int, shift f64, dynamic_mu f64) ![]f64 {
	if steps < 1 || steps > 1000 {
		return error('flow_match steps=${steps} out of bounds [1, 1000]')
	}
	if shift <= 0.0 || math.is_nan(shift) || math.is_inf(shift, 0) {
		return error('flow_match shift must be finite and > 0')
	}
	if math.is_nan(dynamic_mu) || math.is_inf(dynamic_mu, 0) {
		return error('flow_match dynamic_mu must be finite')
	}
	mut sigmas := []f64{len: steps + 1}
	use_mu := dynamic_mu != 0.0
	exp_mu := if use_mu { math.exp(dynamic_mu) } else { 1.0 }
	for i := 0; i < steps; i++ {
		t := 1.0 - f64(i) / f64(steps)
		if t >= 1.0 {
			sigmas[i] = 1.0
		} else if t <= 0.0 {
			sigmas[i] = 0.0
		} else if use_mu {
			sigmas[i] = exp_mu / (exp_mu + (1.0 / t - 1.0))
		} else {
			sigmas[i] = (shift * t) / (1.0 + (shift - 1.0) * t)
		}
	}
	sigmas[steps] = 0.0
	return sigmas
}

pub const turbo_8_step_sigmas = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568,
	0.0]

pub fn build_flow_match_turbo_sigmas(steps int) ![]f64 {
	if steps < 1 || steps > 1000 {
		return error('flow_match_turbo steps=${steps} out of bounds [1, 1000]')
	}
	if steps == 8 {
		return turbo_8_step_sigmas.clone()
	}
	return build_flow_match_sigmas(steps, 3.0, 0.0)
}

pub fn build_karras_sigmas(steps int, sigma_min f64, sigma_max f64, rho f64) ![]f64 {
	if steps < 1 || steps > 1000 {
		return error('karras steps=${steps} out of bounds [1, 1000]')
	}
	if sigma_min <= 0.0 || sigma_max <= sigma_min || math.is_nan(sigma_min)
		|| math.is_nan(sigma_max) || math.is_inf(sigma_min, 0) || math.is_inf(sigma_max, 0) {
		return error('karras requires finite 0 < sigma_min < sigma_max')
	}
	if rho <= 0.0 || math.is_nan(rho) || math.is_inf(rho, 0) {
		return error('karras rho must be finite and > 0')
	}
	mut sigmas := []f64{len: steps + 1}
	if steps == 1 {
		sigmas[0] = sigma_max
		sigmas[1] = 0.0
		return sigmas
	}
	min_inv_rho := math.pow(sigma_min, 1.0 / rho)
	max_inv_rho := math.pow(sigma_max, 1.0 / rho)
	for i := 0; i < steps; i++ {
		ramp := f64(i) / f64(steps - 1)
		sigmas[i] = math.pow(max_inv_rho + ramp * (min_inv_rho - max_inv_rho), rho)
	}
	sigmas[steps] = 0.0
	return sigmas
}

pub fn build_ddim_sigmas(steps int, beta_start f64, beta_end f64, num_train_timesteps int) ![]f64 {
	if steps < 1 || steps > 1000 {
		return error('ddim steps=${steps} out of bounds [1, 1000]')
	}
	if num_train_timesteps < 2 || num_train_timesteps > 10000 {
		return error('ddim num_train_timesteps=${num_train_timesteps} out of bounds [2, 10000]')
	}
	if math.is_nan(beta_start) || math.is_inf(beta_start, 0) || math.is_nan(beta_end)
		|| math.is_inf(beta_end, 0) || beta_start <= 0.0 || beta_end <= beta_start
		|| beta_end >= 1.0 {
		return error('ddim requires finite 0 < beta_start < beta_end < 1')
	}
	sqrt_start := math.sqrt(beta_start)
	sqrt_end := math.sqrt(beta_end)
	mut alpha_cumprod := []f64{len: num_train_timesteps}
	mut prod := 1.0
	for t := 0; t < num_train_timesteps; t++ {
		frac := f64(t) / f64(num_train_timesteps - 1)
		sb := sqrt_start + frac * (sqrt_end - sqrt_start)
		beta := sb * sb
		prod *= (1.0 - beta)
		alpha_cumprod[t] = prod
	}

	mut sigmas := []f64{len: steps + 1}
	for i := 0; i < steps; i++ {
		ts := if steps == 1 {
			num_train_timesteps - 1
		} else {
			int(math.round(f64(steps - 1 - i) * f64(num_train_timesteps - 1) / f64(steps - 1)))
		}
		ac := alpha_cumprod[ts]
		sigmas[i] = math.sqrt((1.0 - ac) / ac)
	}
	sigmas[steps] = 0.0
	return sigmas
}

fn build_base_sigma_table(beta_start f64, beta_end f64, num_train_timesteps int) ![]f64 {
	if num_train_timesteps < 2 || num_train_timesteps > 10000 {
		return error('sigma_table num_train_timesteps=${num_train_timesteps} out of bounds [2, 10000]')
	}
	if math.is_nan(beta_start) || math.is_inf(beta_start, 0) || math.is_nan(beta_end)
		|| math.is_inf(beta_end, 0) || beta_start <= 0.0 || beta_end <= beta_start
		|| beta_end >= 1.0 {
		return error('sigma_table requires finite 0 < beta_start < beta_end < 1')
	}
	sqrt_start := math.sqrt(beta_start)
	sqrt_end := math.sqrt(beta_end)
	mut table := []f64{len: num_train_timesteps}
	mut prod := 1.0
	for t := 0; t < num_train_timesteps; t++ {
		frac := f64(t) / f64(num_train_timesteps - 1)
		sb := sqrt_start + frac * (sqrt_end - sqrt_start)
		beta := sb * sb
		prod *= (1.0 - beta)
		table[t] = math.sqrt((1.0 - prod) / prod)
	}
	return table
}

fn interp_sigma_table(table []f64, pos f64) f64 {
	max_i := table.len - 1
	if pos <= 0.0 {
		return table[0]
	}
	if pos >= f64(max_i) {
		return table[max_i]
	}
	lo := int(math.floor(pos))
	hi := if lo < max_i { lo + 1 } else { max_i }
	w := pos - f64(lo)
	return table[lo] * (1.0 - w) + table[hi] * w
}

fn betacf_f64(a f64, b f64, x f64) f64 {
	fpmin := 1e-30
	qab := a + b
	qap := a + 1.0
	qam := a - 1.0
	mut c := 1.0
	mut d := 1.0 - qab * x / qap
	if math.abs(d) < fpmin {
		d = fpmin
	}
	d = 1.0 / d
	mut h := d
	for m := 1; m <= 200; m++ {
		mf := f64(m)
		m2 := 2.0 * mf
		aa1 := mf * (b - mf) * x / ((qam + m2) * (a + m2))
		d = 1.0 + aa1 * d
		if math.abs(d) < fpmin {
			d = fpmin
		}
		c = 1.0 + aa1 / c
		if math.abs(c) < fpmin {
			c = fpmin
		}
		d = 1.0 / d
		h *= d * c
		aa2 := -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2))
		d = 1.0 + aa2 * d
		if math.abs(d) < fpmin {
			d = fpmin
		}
		c = 1.0 + aa2 / c
		if math.abs(c) < fpmin {
			c = fpmin
		}
		d = 1.0 / d
		del := d * c
		h *= del
		if math.abs(del - 1.0) < 1e-12 {
			break
		}
	}
	return h
}

fn beta_inc_f64(x f64, a f64, b f64) f64 {
	if x <= 0.0 {
		return 0.0
	}
	if x >= 1.0 {
		return 1.0
	}
	bt := math.exp(math.log_gamma(a + b) - math.log_gamma(a) - math.log_gamma(b) + a * math.log(x) +
		b * math.log(1.0 - x))
	if x < (a + 1.0) / (a + b + 2.0) {
		return bt * betacf_f64(a, b, x) / a
	}
	return 1.0 - bt * betacf_f64(b, a, 1.0 - x) / b
}

fn beta_ppf_f64(u f64, a f64, b f64) f64 {
	if u <= 0.0 {
		return 0.0
	}
	if u >= 1.0 {
		return 1.0
	}
	mut lo := 0.0
	mut hi := 1.0
	for iter := 0; iter < 64; iter++ {
		mid := 0.5 * (lo + hi)
		if beta_inc_f64(mid, a, b) < u {
			lo = mid
		} else {
			hi = mid
		}
	}
	return 0.5 * (lo + hi)
}

fn build_beta_sigmas(steps int, alpha f64, beta f64) ![]f64 {
	if steps < 1 || steps > 1000 {
		return error('beta steps=${steps} out of bounds [1, 1000]')
	}
	if alpha <= 0.0 || beta <= 0.0 || math.is_nan(alpha) || math.is_nan(beta)
		|| math.is_inf(alpha, 0) || math.is_inf(beta, 0) {
		return error('beta requires finite alpha > 0 and beta > 0')
	}
	table := build_base_sigma_table(0.00085, 0.012, 1000)!
	max_i := f64(table.len - 1)
	mut sigmas := []f64{len: steps + 1}
	for i := 0; i < steps; i++ {
		u := 1.0 - f64(i) / f64(steps)
		q := beta_ppf_f64(u, alpha, beta)
		sigmas[i] = interp_sigma_table(table, q * max_i)
	}
	sigmas[steps] = 0.0
	return sigmas
}

fn build_sgm_uniform_sigmas(steps int) ![]f64 {
	if steps < 1 || steps > 1000 {
		return error('sgm_uniform steps=${steps} out of bounds [1, 1000]')
	}
	table := build_base_sigma_table(0.00085, 0.012, 1000)!
	max_i := f64(table.len - 1)
	mut sigmas := []f64{len: steps + 1}
	for i := 0; i < steps; i++ {
		pos := f64(steps - i) * max_i / f64(steps)
		sigmas[i] = interp_sigma_table(table, pos)
	}
	sigmas[steps] = 0.0
	return sigmas
}

fn build_normal_sigmas(steps int) ![]f64 {
	if steps < 1 || steps > 1000 {
		return error('normal steps=${steps} out of bounds [1, 1000]')
	}
	table := build_base_sigma_table(0.00085, 0.012, 1000)!
	max_i := f64(table.len - 1)
	mut sigmas := []f64{len: steps + 1}
	for i := 0; i < steps; i++ {
		pos := if steps == 1 {
			max_i
		} else {
			f64(steps - 1 - i) * max_i / f64(steps - 1)
		}
		sigmas[i] = interp_sigma_table(table, pos)
	}
	sigmas[steps] = 0.0
	return sigmas
}

pub fn build_sigmas(kind SchedulerKind, steps int, seq_len int) ![]f64 {
	return match kind {
		.flow_match {
			mu := compute_dynamic_mu(seq_len, 256, 4096, 0.5, 1.15)
			build_flow_match_sigmas(steps, 1.0, mu)
		}
		.flow_match_turbo {
			build_flow_match_turbo_sigmas(steps)
		}
		.flow_map_klein {
			build_flow_match_sigmas(steps, 6.93, 0.0)
		}
		.karras {
			build_karras_sigmas(steps, 0.0292, 14.6146, 7.0)
		}
		.ddim {
			build_ddim_sigmas(steps, 0.00085, 0.012, 1000)
		}
		.beta {
			build_beta_sigmas(steps, 0.6, 0.6)
		}
		.sgm_uniform {
			build_sgm_uniform_sigmas(steps)
		}
		.normal {
			build_normal_sigmas(steps)
		}
	}
}

pub fn slice_std_f64(x []f64) f64 {
	if x.len == 0 {
		return 0.0
	}
	mut mean := 0.0
	for v in x {
		mean += v
	}
	mean /= f64(x.len)
	mut var := 0.0
	for v in x {
		d := v - mean
		var += d * d
	}
	return math.sqrt(var / f64(x.len))
}

// apply_cfg_norm_f64 clamps combined CFG velocity L2 norm to the conditional
// velocity L2 norm when norm_g > norm_c > 0 (canonical Qwen-Image cfg_norm):
//   if ||v_comb||_2 > ||v_cond||_2 > 0: v_comb *= ||v_cond||_2 / ||v_comb||_2.
pub fn apply_cfg_norm_f64(mut comb []f64, cond []f64) {
	if comb.len == 0 || comb.len != cond.len {
		return
	}
	mut sum_c := 0.0
	mut sum_g := 0.0
	for i := 0; i < comb.len; i++ {
		cv := cond[i]
		gv := comb[i]
		sum_c += cv * cv
		sum_g += gv * gv
	}
	if sum_c <= 0.0 || sum_g <= sum_c {
		return
	}
	scale := math.sqrt(sum_c / sum_g)
	for i := 0; i < comb.len; i++ {
		comb[i] *= scale
	}
}

// apply_cfg_norm_f32 clamps combined CFG velocity L2 norm to the conditional
// velocity L2 norm when norm_g > norm_c > 0 (canonical Qwen-Image cfg_norm,
// accumulated in FP64):
//   if ||v_comb||_2 > ||v_cond||_2 > 0: v_comb *= ||v_cond||_2 / ||v_comb||_2.
pub fn apply_cfg_norm_f32(mut comb []f32, cond []f32) {
	if comb.len == 0 || comb.len != cond.len {
		return
	}
	mut sum_c := 0.0
	mut sum_g := 0.0
	for i := 0; i < comb.len; i++ {
		cv := f64(cond[i])
		gv := f64(comb[i])
		sum_c += cv * cv
		sum_g += gv * gv
	}
	if sum_c <= 0.0 || sum_g <= sum_c {
		return
	}
	scale := math.sqrt(sum_c / sum_g)
	for i := 0; i < comb.len; i++ {
		comb[i] = f32(f64(comb[i]) * scale)
	}
}

// apply_cfg_rescale_f64 applies canonical zero-origin Lin et al. CFG rescaling in-place:
//   rescaled = out * (std(cond) / std(out))
//   out      = phi * rescaled + (1 - phi) * out
// Leaves out unchanged when rescale_phi <= 0, len <= 1, or std(out) <= 1e-12 / std(cond) <= 0.
pub fn apply_cfg_rescale_f64(mut out []f64, cond []f64, rescale_phi f64) {
	if rescale_phi <= 0.0 || out.len <= 1 || out.len != cond.len {
		return
	}
	std_cond := slice_std_f64(cond)
	std_cfg := slice_std_f64(out)
	if std_cfg > 1e-12 && std_cond > 0.0 {
		factor := std_cond / std_cfg
		for i := 0; i < out.len; i++ {
			rescaled := out[i] * factor
			out[i] = rescale_phi * rescaled + (1.0 - rescale_phi) * out[i]
		}
	}
}

pub fn cfg_combine_f64(uncond []f64, cond []f64, cfg_scale f64, rescale_phi f64) ![]f64 {
	if uncond.len != cond.len {
		return error('cfg_combine length mismatch: uncond=${uncond.len} cond=${cond.len}')
	}
	if math.is_nan(cfg_scale) || math.is_inf(cfg_scale, 0) {
		return error('cfg_scale must be finite')
	}
	if math.is_nan(rescale_phi) || math.is_inf(rescale_phi, 0) || rescale_phi < 0.0
		|| rescale_phi > 1.0 {
		return error('rescale_phi must be finite in [0.0, 1.0]')
	}
	mut out := []f64{len: cond.len}
	for i := 0; i < cond.len; i++ {
		if math.is_nan(uncond[i]) || math.is_inf(uncond[i], 0) || math.is_nan(cond[i])
			|| math.is_inf(cond[i], 0) {
			return error('cfg_combine: non-finite input at index ${i}')
		}
		out[i] = uncond[i] + cfg_scale * (cond[i] - uncond[i])
	}
	apply_cfg_rescale_f64(mut out, cond, rescale_phi)
	return out
}

pub fn flow_euler_step_f64(sample []f64, model_out []f64, sigma f64, sigma_next f64) ![]f64 {
	if sample.len != model_out.len {
		return error('flow_euler_step length mismatch: sample=${sample.len} model_out=${model_out.len}')
	}
	dt := sigma_next - sigma
	mut out := []f64{len: sample.len}
	for i := 0; i < sample.len; i++ {
		out[i] = sample[i] + dt * model_out[i]
	}
	return out
}

pub fn heun_step_f64(sample []f64, model_out_1 []f64, model_out_2 []f64, sigma f64, sigma_next f64) ![]f64 {
	if sample.len != model_out_1.len || sample.len != model_out_2.len {
		return error('heun_step length mismatch')
	}
	dt := sigma_next - sigma
	mut out := []f64{len: sample.len}
	for i := 0; i < sample.len; i++ {
		out[i] = sample[i] + 0.5 * dt * (model_out_1[i] + model_out_2[i])
	}
	return out
}

// heun_predictor_corrector_step_f64 matches diffusers HeunDiscreteScheduler:
// on the terminal step (sigma_next == 0.0) it takes a 1st-order Euler step;
// otherwise it averages the predictor and corrector derivatives.
pub fn heun_predictor_corrector_step_f64(sample []f64, model_out_1 []f64, model_out_2 []f64, sigma f64, sigma_next f64) ![]f64 {
	if math.is_nan(sigma) || math.is_inf(sigma, 0) || math.is_nan(sigma_next)
		|| math.is_inf(sigma_next, 0) || sigma < 0.0 || sigma_next < 0.0 {
		return error('heun_predictor_corrector_step requires finite non-negative sigmas')
	}
	if sigma_next > sigma {
		return error('heun_predictor_corrector_step requires sigma_next (${sigma_next}) <= sigma (${sigma})')
	}
	if sample.len != model_out_1.len || (sigma_next > 0.0 && sample.len != model_out_2.len) {
		return error('heun_predictor_corrector_step length mismatch')
	}
	if sigma_next == 0.0 {
		return flow_euler_step_f64(sample, model_out_1, sigma, sigma_next)
	}
	return heun_step_f64(sample, model_out_1, model_out_2, sigma, sigma_next)
}

// euler_a_step_f64 matches Karras/diffusers EulerAncestralDiscreteScheduler.
// Reduces identically to deterministic Euler when eta == 0 or sigma_next == 0.
pub fn euler_a_step_f64(sample []f64, model_out []f64, sigma f64, sigma_next f64, noise []f64, eta f64) ![]f64 {
	if sample.len != model_out.len {
		return error('euler_a_step length mismatch: sample=${sample.len} model_out=${model_out.len}')
	}
	if math.is_nan(sigma) || math.is_inf(sigma, 0) || math.is_nan(sigma_next)
		|| math.is_inf(sigma_next, 0) || sigma < 0.0 || sigma_next < 0.0 {
		return error('euler_a_step requires finite non-negative sigmas')
	}
	if math.is_nan(eta) || math.is_inf(eta, 0) || eta < 0.0 {
		return error('euler_a_step eta must be finite and >= 0, got ${eta}')
	}
	if sigma == 0.0 || sigma_next == 0.0 || eta == 0.0 {
		return flow_euler_step_f64(sample, model_out, sigma, sigma_next)
	}
	if sigma_next > sigma {
		return error('euler_a_step requires sigma_next (${sigma_next}) <= sigma (${sigma})')
	}
	var_ratio := (sigma_next * sigma_next) * (sigma * sigma - sigma_next * sigma_next) / (sigma * sigma)
	sigma_up := math.min(sigma_next, eta * math.sqrt(math.max(0.0, var_ratio)))
	sigma_down := math.sqrt(math.max(0.0, sigma_next * sigma_next - sigma_up * sigma_up))
	if sigma_up > 0.0 && noise.len != sample.len {
		return error('euler_a_step noise length mismatch: got ${noise.len}, expected ${sample.len}')
	}
	dt := sigma_down - sigma
	mut out := []f64{len: sample.len}
	for i := 0; i < sample.len; i++ {
		n := if sigma_up > 0.0 { sigma_up * noise[i] } else { 0.0 }
		out[i] = sample[i] + dt * model_out[i] + n
	}
	return out
}

// sde_noise_scale_f64 returns the ancestral/SDE noise injection amplitude for
// sde-dpmsolver++ at step sigma -> sigma_next with stochasticity eta >= 0.
pub fn sde_noise_scale_f64(sigma f64, sigma_next f64, eta f64) f64 {
	if sigma <= 0.0 || sigma_next <= 0.0 || eta <= 0.0 || sigma_next >= sigma {
		return 0.0
	}
	h := math.log(sigma / sigma_next)
	return sigma_next * math.sqrt(math.max(0.0, -math.expm1(-2.0 * h * eta)))
}

// dpmpp_2m_sde_step_f64 implements diffusers DPMSolverMultistepScheduler
// algorithm_type="sde-dpmsolver++" in log-SNR coordinates (t = -log(sigma)).
// Supports solver_type="midpoint" (default) and "heun". Reduces to deterministic
// DPM++ 2M in log-SNR when eta == 0 and returns denoised directly at sigma_next == 0.
pub fn dpmpp_2m_sde_step_f64(sample []f64, denoised []f64, prev_denoised []f64, sigma f64, sigma_next f64, sigma_prev f64, noise []f64, eta f64, solver_type string) ![]f64 {
	if sample.len != denoised.len {
		return error('dpmpp_2m_sde_step length mismatch: sample=${sample.len} denoised=${denoised.len}')
	}
	if math.is_nan(sigma) || math.is_inf(sigma, 0) || math.is_nan(sigma_next)
		|| math.is_inf(sigma_next, 0) || sigma < 0.0 || sigma_next < 0.0 {
		return error('dpmpp_2m_sde_step requires finite non-negative sigmas')
	}
	if math.is_nan(eta) || math.is_inf(eta, 0) || eta < 0.0 {
		return error('dpmpp_2m_sde_step eta must be finite and >= 0, got ${eta}')
	}
	st := solver_type.trim_space().to_lower()
	if st != 'midpoint' && st != 'heun' {
		return error('dpmpp_2m_sde_step unsupported solver_type=${solver_type} (expected midpoint or heun)')
	}
	if sigma == 0.0 || sigma_next == 0.0 {
		return denoised.clone()
	}
	if sigma_next > sigma {
		return error('dpmpp_2m_sde_step requires sigma_next (${sigma_next}) <= sigma (${sigma})')
	}
	t := -math.log(sigma)
	t_next := -math.log(sigma_next)
	h := t_next - t
	if h <= 1e-12 {
		return sample.clone()
	}
	h_eta := h * (eta + 1.0)
	one_minus_decay := -math.expm1(-h_eta)
	alpha_x := (sigma_next / sigma) * math.exp(-h * eta)
	noise_scale := sde_noise_scale_f64(sigma, sigma_next, eta)
	if noise_scale > 0.0 && noise.len != sample.len {
		return error('dpmpp_2m_sde_step noise length mismatch: got ${noise.len}, expected ${sample.len}')
	}
	if prev_denoised.len > 0 && prev_denoised.len != denoised.len {
		return error('dpmpp_2m_sde_step prev_denoised length mismatch: got ${prev_denoised.len}, expected ${denoised.len}')
	}

	use_prev := sigma_prev > sigma && prev_denoised.len == denoised.len
	mut r := 0.0
	mut c2 := 0.0
	if use_prev {
		t_prev := -math.log(sigma_prev)
		h_last := t - t_prev
		r = h_last / h
		if math.abs(r) > 1e-12 {
			c2 = if st == 'heun' {
				1.0 - one_minus_decay / h_eta
			} else {
				0.5 * one_minus_decay
			}
		}
	}

	mut out := []f64{len: sample.len}
	for i := 0; i < sample.len; i++ {
		mut val := alpha_x * sample[i] + one_minus_decay * denoised[i]
		if c2 != 0.0 {
			d1 := (denoised[i] - prev_denoised[i]) / r
			val += c2 * d1
		}
		if noise_scale > 0.0 {
			val += noise_scale * noise[i]
		}
		out[i] = val
	}
	return out
}

// rf_inv_sq_moments computes the normalized 1/tau^2 quadrature moments (M1, M2) of
// p = (tau - sigma) / (sigma_next - sigma) over p in [0, 1] for the rectified-flow
// ODE dx/ds = (x - d(s))/s  <=>  d/ds(x/s) = -d(s)/s^2.
//   M_k = integral_0^1 (p^k / (1 + eps*p)^2) dp / integral_0^1 (1 / (1 + eps*p)^2) dp
// where eps = (sigma_next - sigma) / sigma. Uses convergent power series for |eps| < 0.25
// to avoid catastrophic cancellation near small steps.
fn rf_inv_sq_moments(sigma f64, sigma_next f64) (f64, f64) {
	alpha_ratio := sigma_next / sigma
	eps := alpha_ratio - 1.0
	if math.abs(eps) < 0.25 {
		mut m1 := 0.0
		mut m2 := 0.0
		mut pow := 1.0
		for k := 0; k < 32; k++ {
			kf := f64(k)
			m1 += pow / ((kf + 1.0) * (kf + 2.0))
			m2 += 2.0 * pow / ((kf + 2.0) * (kf + 3.0))
			pow *= -eps
		}
		return m1, m2
	}
	ar_ln := alpha_ratio * math.log(alpha_ratio)
	eps2 := eps * eps
	m1 := (ar_ln - eps) / eps2
	m2 := (eps * (2.0 + eps) - 2.0 * ar_ln) / (eps2 * eps)
	return m1, m2
}

// dpmpp_2m_coeffs computes (alpha_ratio, b1, b2) for exact rectified-flow 1/sigma^2
// 2nd-order multistep quadrature over the ODE d/ds(x/s) = -d(s)/s^2.
// For x_next = alpha_ratio * x + (1 - alpha_ratio) * (b1 * d_curr + b2 * d_prev),
// b1 + b2 == 1.0 integrates constant d(s) exactly and linear d(s) = a + b*s exactly.
pub fn dpmpp_2m_coeffs(sigma f64, sigma_next f64, sigma_prev f64) (f64, f64, f64) {
	if sigma <= 0.0 {
		return 0.0, 1.0, 0.0
	}
	alpha_ratio := sigma_next / sigma
	if sigma_next <= 0.0 || sigma_prev <= sigma {
		return alpha_ratio, 1.0, 0.0
	}
	h := sigma_next - sigma
	h_last := sigma - sigma_prev
	r := h_last / h
	if math.abs(r) < 1e-12 {
		return alpha_ratio, 1.0, 0.0
	}
	m1, _ := rf_inv_sq_moments(sigma, sigma_next)
	inv_r := m1 / r
	return alpha_ratio, 1.0 + inv_r, -inv_r
}

pub fn dpmpp_2m_step_f64(sample []f64, denoised []f64, prev_denoised []f64, sigma f64, sigma_next f64, sigma_prev f64) ![]f64 {
	if sample.len != denoised.len {
		return error('dpmpp_2m_step length mismatch: sample=${sample.len} denoised=${denoised.len}')
	}
	if prev_denoised.len > 0 && prev_denoised.len != denoised.len {
		return error('dpmpp_2m_step prev_denoised length mismatch: got ${prev_denoised.len}, expected ${denoised.len}')
	}
	if math.is_nan(sigma) || math.is_inf(sigma, 0) || math.is_nan(sigma_next)
		|| math.is_inf(sigma_next, 0) || sigma < 0.0 || sigma_next < 0.0 {
		return error('dpmpp_2m_step requires finite non-negative sigmas')
	}
	if sigma_next > sigma {
		return error('dpmpp_2m_step requires sigma_next (${sigma_next}) <= sigma (${sigma})')
	}
	if sigma == 0.0 || sigma_next == 0.0 {
		return denoised.clone()
	}
	if sigma_next == sigma {
		return sample.clone()
	}
	use_prev := sigma_prev > sigma && prev_denoised.len == denoised.len
	alpha_ratio, b1, b2 := dpmpp_2m_coeffs(sigma, sigma_next, if use_prev {
		sigma_prev
	} else {
		0.0
	})
	one_minus := 1.0 - alpha_ratio
	mut out := []f64{len: sample.len}
	for i := 0; i < sample.len; i++ {
		d_eff := if use_prev { b1 * denoised[i] + b2 * prev_denoised[i] } else { denoised[i] }
		out[i] = alpha_ratio * sample[i] + one_minus * d_eff
	}
	return out
}

// unipc_corrector_step_f64 executes a UniC-2 (BH2) corrector using exact rectified-flow
// 1/sigma^2 quadrature over the degree-2 Lagrange interpolant at (sigma_prev, sigma, sigma_next).
// Exact for constant, linear, and quadratic d(sigma) under d/ds(x/s) = -d(s)/s^2, and exact
// for constant and linear d(sigma) on the first step without history.
pub fn unipc_corrector_step_f64(sample []f64, denoised []f64, prev_denoised []f64, denoised_next []f64, sigma f64, sigma_next f64, sigma_prev f64) ![]f64 {
	if sample.len != denoised.len || sample.len != denoised_next.len {
		return error('unipc_corrector_step length mismatch')
	}
	if prev_denoised.len > 0 && prev_denoised.len != denoised.len {
		return error('unipc_corrector_step prev_denoised length mismatch: got ${prev_denoised.len}, expected ${denoised.len}')
	}
	if math.is_nan(sigma) || math.is_inf(sigma, 0) || math.is_nan(sigma_next)
		|| math.is_inf(sigma_next, 0) || sigma < 0.0 || sigma_next < 0.0 {
		return error('unipc_corrector_step requires finite non-negative sigmas')
	}
	if sigma_next > sigma {
		return error('unipc_corrector_step requires sigma_next (${sigma_next}) <= sigma (${sigma})')
	}
	if sigma == 0.0 || sigma_next == 0.0 {
		return denoised.clone()
	}
	if sigma_next == sigma {
		return sample.clone()
	}
	alpha_ratio := sigma_next / sigma
	one_minus := 1.0 - alpha_ratio
	m1, m2 := rf_inv_sq_moments(sigma, sigma_next)
	use_prev := sigma_prev > sigma && prev_denoised.len == denoised.len
	if !use_prev {
		mut out := []f64{len: sample.len}
		for i := 0; i < sample.len; i++ {
			d_avg := (1.0 - m1) * denoised[i] + m1 * denoised_next[i]
			out[i] = alpha_ratio * sample[i] + one_minus * d_avg
		}
		return out
	}
	h := sigma_next - sigma
	h_last := sigma - sigma_prev
	r := h_last / h
	if math.abs(r) < 1e-12 || math.abs(r + 1.0) < 1e-12 {
		mut out := []f64{len: sample.len}
		for i := 0; i < sample.len; i++ {
			d_avg := (1.0 - m1) * denoised[i] + m1 * denoised_next[i]
			out[i] = alpha_ratio * sample[i] + one_minus * d_avg
		}
		return out
	}
	// Exact 1/tau^2 weighted integral over p in [0, 1] of Lagrange interpolant at p = -r, 0, 1.
	w0 := (m2 - m1) / (r * (r + 1.0))
	w2 := (m2 + r * m1) / (1.0 + r)
	w1 := 1.0 - w0 - w2
	mut out := []f64{len: sample.len}
	for i := 0; i < sample.len; i++ {
		d_eff := w0 * prev_denoised[i] + w1 * denoised[i] + w2 * denoised_next[i]
		out[i] = alpha_ratio * sample[i] + one_minus * d_eff
	}
	return out
}

// unipc_step_f64 performs the canonical 2nd-order UniP-2 (BH1/BH2) predictor step in
// log-SNR coordinates (lambda = -ln(sigma)) for the rectified-flow data-prediction ODE.
// For order 2, the single-difference BH1 (B(h)=-h) and BH2 (B(h)=expm1(-h)) formulations
// simplify algebraically to the same phi_2(-h) = (h - 1 + exp(-h)) / h coefficient, which
// is exact for constant and linear d(lambda). Falls back to 1st-order UniP-1 without history.
// Note: the UniC-2 corrector requires a second denoiser NFE (denoised_next) and is not
// invoked inside this single-call predictor helper; use unipc_corrector_step_f64 for UniPC.
pub fn unipc_step_f64(sample []f64, denoised []f64, prev_denoised []f64, sigma f64, sigma_next f64, sigma_prev f64) ![]f64 {
	if sample.len != denoised.len {
		return error('unipc_step length mismatch: sample=${sample.len} denoised=${denoised.len}')
	}
	if prev_denoised.len > 0 && prev_denoised.len != denoised.len {
		return error('unipc_step prev_denoised length mismatch: got ${prev_denoised.len}, expected ${denoised.len}')
	}
	if math.is_nan(sigma) || math.is_inf(sigma, 0) || math.is_nan(sigma_next)
		|| math.is_inf(sigma_next, 0) || sigma < 0.0 || sigma_next < 0.0 {
		return error('unipc_step requires finite non-negative sigmas')
	}
	if sigma_next > sigma {
		return error('unipc_step requires sigma_next (${sigma_next}) <= sigma (${sigma})')
	}
	if sigma == 0.0 || sigma_next == 0.0 {
		return denoised.clone()
	}
	if sigma_next == sigma {
		return sample.clone()
	}
	alpha_ratio := sigma_next / sigma
	one_minus := 1.0 - alpha_ratio
	h := math.log(sigma / sigma_next)
	use_prev := !math.is_nan(sigma_prev) && !math.is_inf(sigma_prev, 0) && sigma_prev > sigma
		&& prev_denoised.len == denoised.len
	if !use_prev {
		mut out := []f64{len: sample.len}
		for i := 0; i < sample.len; i++ {
			out[i] = alpha_ratio * sample[i] + one_minus * denoised[i]
		}
		return out
	}
	h_last := math.log(sigma_prev / sigma)
	r1 := h_last / h
	if math.abs(r1) < 1e-12 {
		mut out := []f64{len: sample.len}
		for i := 0; i < sample.len; i++ {
			out[i] = alpha_ratio * sample[i] + one_minus * denoised[i]
		}
		return out
	}
	// phi_2(-h) = (h - 1 + exp(-h)) / h; use Taylor series for small h to prevent cancellation.
	phi2 := if math.abs(h) < 1e-3 {
		h * (0.5 + h * (-1.0 / 6.0 + h * (1.0 / 24.0 + h * (-1.0 / 120.0 + h / 720.0))))
	} else {
		1.0 - one_minus / h
	}
	w1 := phi2 / r1
	mut out := []f64{len: sample.len}
	for i := 0; i < sample.len; i++ {
		d_diff := denoised[i] - prev_denoised[i]
		out[i] = alpha_ratio * sample[i] + one_minus * denoised[i] + w1 * d_diff
	}
	return out
}

// PredictionType identifies the parameterization predicted by the denoiser network.
pub enum PredictionType {
	eps
	v_prediction
	flow
}

// convert_pred_to_x0_f64 converts a model prediction at noise level sigma into denoised x0.
//   .eps:          sample = x0 + sigma * eps              => x0 = sample - sigma * eps
//   .flow:         sample = (1 - sigma) * x0 + sigma * eps => x0 = sample - sigma * v
//   .v_prediction: VP v = sqrt(a)*eps - sqrt(1-a)*x0 with a = 1/(1+sigma^2) and sample = x0 + sigma*eps
//                  => x0 = (sample - sigma * sqrt(1 + sigma^2) * v) / (1 + sigma^2)
pub fn convert_pred_to_x0_f64(sample []f64, model_out []f64, sigma f64, pred_type PredictionType) ![]f64 {
	if sample.len != model_out.len || sample.len == 0 {
		return error('convert_pred_to_x0_f64: non-empty matching lengths required')
	}
	if math.is_nan(sigma) || math.is_inf(sigma, 0) || sigma < 0.0 {
		return error('convert_pred_to_x0_f64: sigma must be finite and >= 0')
	}
	mut out := []f64{len: sample.len}
	match pred_type {
		.eps, .flow {
			for i := 0; i < sample.len; i++ {
				if math.is_nan(sample[i]) || math.is_inf(sample[i], 0)
					|| math.is_nan(model_out[i]) || math.is_inf(model_out[i], 0) {
					return error('convert_pred_to_x0_f64: non-finite input at ${i}')
				}
				out[i] = sample[i] - sigma * model_out[i]
			}
		}
		.v_prediction {
			denom := 1.0 + sigma * sigma
			sqrt_denom := math.sqrt(denom)
			for i := 0; i < sample.len; i++ {
				if math.is_nan(sample[i]) || math.is_inf(sample[i], 0)
					|| math.is_nan(model_out[i]) || math.is_inf(model_out[i], 0) {
					return error('convert_pred_to_x0_f64: non-finite input at ${i}')
				}
				out[i] = (sample[i] - sigma * sqrt_denom * model_out[i]) / denom
			}
		}
	}
	return out
}

// build_trailing_sigmas subsamples a descending base_sigmas schedule (ending in 0.0)
// using trailing timestep spacing (Diffusers timestep_spacing="trailing", used by
// Lightning/Hyper-SD distilled models).
pub fn build_trailing_sigmas(steps int, base_sigmas []f64) ![]f64 {
	if steps < 1 || base_sigmas.len < 2 {
		return error('build_trailing_sigmas: steps must be >= 1 and base_sigmas.len >= 2')
	}
	n := base_sigmas.len - 1
	if steps > n {
		return error('build_trailing_sigmas: steps (${steps}) > base schedule length (${n})')
	}
	if base_sigmas[n] != 0.0 {
		return error('build_trailing_sigmas: base_sigmas must terminate with 0.0')
	}
	for i := 0; i < n; i++ {
		if math.is_nan(base_sigmas[i]) || math.is_inf(base_sigmas[i], 0) || base_sigmas[i] <= 0.0 {
			return error('build_trailing_sigmas: invalid sigma at ${i}')
		}
		if i > 0 && base_sigmas[i] >= base_sigmas[i - 1] {
			return error('build_trailing_sigmas: base_sigmas must be strictly descending')
		}
	}
	step_ratio := f64(n) / f64(steps)
	mut out := []f64{len: steps + 1}
	for i := 0; i < steps; i++ {
		mut idx := n - int(math.round(f64(n) - f64(i) * step_ratio))
		if idx < 0 {
			idx = 0
		} else if idx >= n {
			idx = n - 1
		}
		out[i] = base_sigmas[idx]
	}
	out[steps] = 0.0
	return out
}

// ============================================================================
// Seed-Deterministic Philox4x32-10 Gaussian Noise Generator
// ============================================================================

fn mul_hi_lo_u32(a u32, b u32) (u32, u32) {
	p := u64(a) * u64(b)
	return u32(p >> 32), u32(p)
}

fn philox4x32_10(ctr_in [4]u32, key_in [2]u32) [4]u32 {
	mut c0 := ctr_in[0]
	mut c1 := ctr_in[1]
	mut c2 := ctr_in[2]
	mut c3 := ctr_in[3]
	mut k0 := key_in[0]
	mut k1 := key_in[1]
	for _ in 0 .. 10 {
		hi0, lo0 := mul_hi_lo_u32(philox_m0, c0)
		hi1, lo1 := mul_hi_lo_u32(philox_m1, c2)
		n0 := hi1 ^ c1 ^ k0
		n1 := lo1
		n2 := hi0 ^ c3 ^ k1
		n3 := lo0
		c0 = n0
		c1 = n1
		c2 = n2
		c3 = n3
		k0 += philox_w0
		k1 += philox_w1
	}
	return [c0, c1, c2, c3]!
}

fn u32_to_uniform_open01(x u32) f64 {
	// Maps u32 into (0, 1] avoiding exact 0.0 for log().
	return (f64(x) + 0.5) / 4294967296.0
}

pub fn philox_randn_f32(seed u64, count int) []f32 {
	if count <= 0 {
		return []f32{}
	}
	mut out := []f32{len: count}
	key := [u32(seed & 0xFFFFFFFF), u32(seed >> 32)]!
	mut i := 0
	mut block_idx := u64(0)
	two_pi := 2.0 * math.pi
	for i < count {
		ctr := [u32(block_idx & 0xFFFFFFFF), u32(block_idx >> 32), u32(0), u32(0)]!
		r := philox4x32_10(ctr, key)
		u1 := u32_to_uniform_open01(r[0])
		u2 := u32_to_uniform_open01(r[1])
		mag1 := math.sqrt(-2.0 * math.log(u1))
		z0 := f32(mag1 * math.cos(two_pi * u2))
		z1 := f32(mag1 * math.sin(two_pi * u2))
		out[i] = z0
		if i + 1 < count {
			out[i + 1] = z1
		}
		if i + 2 < count {
			u3 := u32_to_uniform_open01(r[2])
			u4 := u32_to_uniform_open01(r[3])
			mag2 := math.sqrt(-2.0 * math.log(u3))
			out[i + 2] = f32(mag2 * math.cos(two_pi * u4))
			if i + 3 < count {
				out[i + 3] = f32(mag2 * math.sin(two_pi * u4))
			}
		}
		i += 4
		block_idx++
	}
	return out
}

// slerp_noise_f32 performs exact FP64 spherical linear interpolation between
// main_noise and var_noise. Preserves main_noise bit-exact at strength == 0,
// var_noise bit-exact at strength == 1, and preserves main_noise's L2 norm
// across intermediate strengths (with safe handling for collinear/antipodal inputs).
pub fn slerp_noise_f32(main_noise []f32, var_noise []f32, strength f32) ![]f32 {
	if !is_finite_f32(strength) || strength < 0.0 || strength > 1.0 {
		return error('slerp_noise_f32: strength must be finite in [0.0, 1.0], got ${strength}')
	}
	if main_noise.len == 0 || var_noise.len == 0 {
		return error('slerp_noise_f32: noise slices must be non-empty')
	}
	if main_noise.len != var_noise.len {
		return error('slerp_noise_f32: length mismatch main=${main_noise.len} var=${var_noise.len}')
	}
	for i := 0; i < main_noise.len; i++ {
		if !is_finite_f32(main_noise[i]) || !is_finite_f32(var_noise[i]) {
			return error('slerp_noise_f32: non-finite input at index ${i}')
		}
	}
	if strength == 0.0 {
		return main_noise.clone()
	}
	if strength == 1.0 {
		return var_noise.clone()
	}
	n := main_noise.len
	mut norm0_sq := 0.0
	mut norm1_sq := 0.0
	for i := 0; i < n; i++ {
		a := f64(main_noise[i])
		b := f64(var_noise[i])
		norm0_sq += a * a
		norm1_sq += b * b
	}
	norm0 := math.sqrt(norm0_sq)
	norm1 := math.sqrt(norm1_sq)
	if !math.is_finite(norm0) || !math.is_finite(norm1) {
		return error('slerp_noise_f32: non-finite input or norm')
	}
	t := f64(strength)
	if norm0 == 0.0 || norm1 == 0.0 {
		mut lin := []f32{len: n}
		for i := 0; i < n; i++ {
			v := (1.0 - t) * f64(main_noise[i]) + t * f64(var_noise[i])
			if !math.is_finite(v) || !is_finite_f32(f32(v)) {
				return error('slerp_noise_f32: non-finite output at index ${i}')
			}
			lin[i] = f32(v)
		}
		return lin
	}
	mut diff_sq := 0.0
	mut sum_sq := 0.0
	for i := 0; i < n; i++ {
		u0 := f64(main_noise[i]) / norm0
		u1 := f64(var_noise[i]) / norm1
		d := u0 - u1
		s := u0 + u1
		diff_sq += d * d
		sum_sq += s * s
	}
	diff_norm := math.sqrt(diff_sq)
	sum_norm := math.sqrt(sum_sq)
	// Kahan angle formula preserves full 53-bit FP64 accuracy on [0, pi],
	// avoiding acos cancellation near +/-1.
	omega := 2.0 * math.atan2(diff_norm, sum_norm)
	delta := 2.0 * math.atan2(sum_norm, diff_norm)
	if !math.is_finite(omega) || !math.is_finite(delta) {
		return error('slerp_noise_f32: non-finite angle omega')
	}
	mut out := []f32{len: n}
	if omega < 1e-12 {
		// Nearly identical direction: normalize linear blend and scale to norm0.
		mut blended_sq := 0.0
		mut tmp := []f64{len: n}
		for i := 0; i < n; i++ {
			v := (1.0 - t) * (f64(main_noise[i]) / norm0) + t * (f64(var_noise[i]) / norm1)
			tmp[i] = v
			blended_sq += v * v
		}
		blended_norm := math.sqrt(blended_sq)
		scale := if blended_norm > 0.0 { norm0 / blended_norm } else { 0.0 }
		for i := 0; i < n; i++ {
			v := tmp[i] * scale
			if !math.is_finite(v) || !is_finite_f32(f32(v)) {
				return error('slerp_noise_f32: non-finite output at index ${i}')
			}
			out[i] = f32(v)
		}
		return out
	}
	if delta < 1e-12 {
		// Antipodal unit vectors: rotate through a deterministic orthogonal unit vector.
		if n == 1 {
			return error('slerp_noise_f32: cannot slerp 1D antipodal vectors without orthogonal axis')
		}
		mut pivot := 0
		mut min_abs := math.abs(f64(main_noise[0]) / norm0)
		for i := 1; i < n; i++ {
			av := math.abs(f64(main_noise[i]) / norm0)
			if av < min_abs {
				min_abs = av
				pivot = i
			}
		}
		u0_pivot := f64(main_noise[pivot]) / norm0
		mut perp := []f64{len: n}
		mut perp_sq := 0.0
		for i := 0; i < n; i++ {
			basis := if i == pivot { 1.0 } else { 0.0 }
			v := basis - u0_pivot * (f64(main_noise[i]) / norm0)
			perp[i] = v
			perp_sq += v * v
		}
		perp_norm := math.sqrt(perp_sq)
		if perp_norm == 0.0 || !math.is_finite(perp_norm) {
			return error('slerp_noise_f32: non-finite orthogonal axis norm')
		}
		angle := t * math.pi
		c_a := math.cos(angle) * norm0
		s_a := (math.sin(angle) / perp_norm) * norm0
		for i := 0; i < n; i++ {
			u0 := f64(main_noise[i]) / norm0
			v := c_a * u0 + s_a * perp[i]
			if !math.is_finite(v) || !is_finite_f32(f32(v)) {
				return error('slerp_noise_f32: non-finite output at index ${i}')
			}
			out[i] = f32(v)
		}
		return out
	}
	if delta < 1e-4 {
		// Near-antipodal: Gram-Schmidt on u0 + u1 avoids cancellation from dividing by sin(delta).
		mut sum_dot := 0.0
		for i := 0; i < n; i++ {
			u0 := f64(main_noise[i]) / norm0
			u1 := f64(var_noise[i]) / norm1
			sum_dot += u0 * (u0 + u1)
		}
		mut perp := []f64{len: n}
		mut perp_sq := 0.0
		for i := 0; i < n; i++ {
			u0 := f64(main_noise[i]) / norm0
			u1 := f64(var_noise[i]) / norm1
			v := (u0 + u1) - sum_dot * u0
			perp[i] = v
			perp_sq += v * v
		}
		perp_norm := math.sqrt(perp_sq)
		if perp_norm == 0.0 || !math.is_finite(perp_norm) {
			return error('slerp_noise_f32: degenerate near-antipodal orthogonal axis')
		}
		angle := t * omega
		c_a := math.cos(angle) * norm0
		s_a := (math.sin(angle) / perp_norm) * norm0
		for i := 0; i < n; i++ {
			u0 := f64(main_noise[i]) / norm0
			v := c_a * u0 + s_a * perp[i]
			if !math.is_finite(v) || !is_finite_f32(f32(v)) {
				return error('slerp_noise_f32: non-finite output at index ${i}')
			}
			out[i] = f32(v)
		}
		return out
	}
	sin_omega := if omega <= math.pi * 0.5 { math.sin(omega) } else { math.sin(delta) }
	if sin_omega == 0.0 || !math.is_finite(sin_omega) {
		return error('slerp_noise_f32: non-finite sin(omega)')
	}
	w0 := math.sin((1.0 - t) * omega) / sin_omega
	w1 := math.sin(t * omega) / sin_omega
	for i := 0; i < n; i++ {
		u0 := f64(main_noise[i]) / norm0
		u1 := f64(var_noise[i]) / norm1
		v := (w0 * u0 + w1 * u1) * norm0
		if !math.is_finite(v) || !is_finite_f32(f32(v)) {
			return error('slerp_noise_f32: non-finite output at index ${i}')
		}
		out[i] = f32(v)
	}
	return out
}

// mix_initial_noise_f32 generates main Philox Gaussian noise and optionally
// mixes in variation-seed noise via exact SLERP when var_seed >= 0 and strength > 0.
pub fn mix_initial_noise_f32(main_seed u64, var_seed i64, stage_idx int, strength f32, count int) ![]f32 {
	main_noise := philox_randn_f32(main_seed, count)
	if var_seed < 0 || strength == 0.0 {
		if !is_finite_f32(strength) || strength < 0.0 || strength > 1.0 {
			return error('mix_initial_noise_f32: strength must be finite in [0.0, 1.0], got ${strength}')
		}
		return main_noise
	}
	if stage_idx < 0 {
		return error('mix_initial_noise_f32: stage_idx must be >= 0, got ${stage_idx}')
	}
	var_noise := philox_randn_f32(u64(var_seed) + u64(stage_idx), count)
	return slerp_noise_f32(main_noise, var_noise, strength)
}
