// Independent FP64 oracle tests for guidance, noise-schedule, preconditioning,
// ODE/SDE integrators, and activation/branch caches in guidance_attn_cache.v.
// Covers exact algebraic/polynomial oracles, boundary limits (eta=0/1, zero-SNR,
// order ramps, Taylor/closed-form seam), and default-DENY error rejections.
// Run: timeout 30 v -stats test src/diffusion/guidance_attn_cache_test.v
module guidance

import math
import diffusion.core

fn assert_close_f64(got f64, want f64, tol f64, msg string) {
	diff := math.abs(got - want)
	assert diff <= tol, '${msg}: got=${got} want=${want} diff=${diff} tol=${tol}'
}

fn assert_slice_close_f64(got []f64, want []f64, tol f64, msg string) {
	assert got.len == want.len, '${msg}: len got=${got.len} want=${want.len}'
	for i in 0 .. want.len {
		diff := math.abs(got[i] - want[i])
		assert diff <= tol, '${msg}[${i}]: got=${got[i]} want=${want[i]} diff=${diff} tol=${tol}'
	}
}

// ============================================================================
// 1. Perturbed-Attention Guidance
// ============================================================================

fn test_perturbed_guidance_identity_and_combine_oracle() {
	values := [1.0, -2.0, 3.5, 4.25, -5.5, 6.0]
	seq_len := 3
	head_dim := 2

	// Independent identity-matrix matmul oracle: out = I_N * V
	mut want_id := []f64{len: values.len}
	for r in 0 .. seq_len {
		for c in 0 .. head_dim {
			mut acc := 0.0
			for k in 0 .. seq_len {
				eye := if r == k { 1.0 } else { 0.0 }
				acc += eye * values[k * head_dim + c]
			}
			want_id[r * head_dim + c] = acc
		}
	}
	mut got_id := identity_attention_passthrough_f64(values, seq_len, head_dim) or {
		panic('unexpected err: ${err}')
	}
	assert_slice_close_f64(got_id, want_id, 0.0, 'identity_passthrough')
	got_id[0] = 999.0
	assert values[0] == 1.0

	cond := [2.0, -1.0, 0.5, 3.0]
	uncond := [0.5, 1.0, -0.5, 2.0]
	pert := [1.25, -0.25, 1.5, 1.0]

	single := apply_perturbed_guidance_single_f64(cond, pert, 3.0) or {
		panic('unexpected err: ${err}')
	}
	want_single := [
		2.0 + 3.0 * (2.0 - 1.25),
		-1.0 + 3.0 * (-1.0 - -0.25),
		0.5 + 3.0 * (0.5 - 1.5),
		3.0 + 3.0 * (3.0 - 1.0),
	]
	assert_slice_close_f64(single, want_single, 1e-14, 'perturbed_single')

	dual_zero_cfg := apply_perturbed_guidance_f64(cond, uncond, pert, PerturbedGuidanceConfig{
		cfg_scale:       1.0
		perturbed_scale: 3.0
	}) or { panic('unexpected err: ${err}') }
	assert_slice_close_f64(dual_zero_cfg, single, 1e-14, 'perturbed_dual_no_cfg_identity')

	dual := apply_perturbed_guidance_f64(cond, uncond, pert, PerturbedGuidanceConfig{
		cfg_scale:       5.0
		perturbed_scale: 2.5
	}) or { panic('unexpected err: ${err}') }
	mut want_dual := []f64{len: cond.len}
	for i in 0 .. cond.len {
		want_dual[i] = cond[i] + (5.0 - 1.0) * (cond[i] - uncond[i]) + 2.5 * (cond[i] - pert[i])
	}
	assert_slice_close_f64(dual, want_dual, 1e-14, 'perturbed_dual')

	// Default-DENY checks
	if _ := identity_attention_passthrough_f64(values, 0, 2) {
		assert false
	}
	if _ := identity_attention_passthrough_f64(values, 2, 2) {
		assert false
	}
	if _ := identity_attention_passthrough_f64(values, 1000000, 1000000) {
		assert false
	}
	if _ := identity_attention_passthrough_f64([math.nan(), 1.0], 1, 2) {
		assert false
	}
	if _ := apply_perturbed_guidance_single_f64(cond, [1.0], 1.0) {
		assert false
	}
	if _ := apply_perturbed_guidance_single_f64(cond, pert, math.inf(1)) {
		assert false
	}
	if _ := apply_perturbed_guidance_f64(cond, uncond, [1.0], PerturbedGuidanceConfig{}) {
		assert false
	}
	if _ := apply_perturbed_guidance_f64(cond, uncond, pert, PerturbedGuidanceConfig{
		cfg_scale:       math.nan()
		perturbed_scale: 1.0
	}) {
		assert false
	}
}

// ============================================================================
// 2. Normalized Attention Guidance
// ============================================================================

fn test_normalized_attn_guidance_l1_l2_and_limits() {
	pos := [1.0, -2.0, 0.5]
	neg := [-3.0, 4.0, -1.5]

	// phi=1 returns exact pos regardless of neg
	id_phi := apply_normalized_attn_guidance_f64(pos, neg, AttnGuidanceConfig{
		phi:       1.0
		tau:       2.0
		alpha:     1.0
		norm_mode: .l1
	}) or { panic('unexpected err: ${err}') }
	assert_slice_close_f64(id_phi, pos, 1e-14, 'nag_phi_1')

	// alpha=0 returns exact pos even under large phi
	id_alpha := apply_normalized_attn_guidance_f64(pos, neg, AttnGuidanceConfig{
		phi:       8.0
		tau:       1.5
		alpha:     0.0
		norm_mode: .l2
	}) or { panic('unexpected err: ${err}') }
	assert_slice_close_f64(id_alpha, pos, 1e-14, 'nag_alpha_0')

	// L1 clipped oracle
	cfg_l1 := AttnGuidanceConfig{
		phi:       5.0
		tau:       2.0
		alpha:     0.6
		norm_mode: .l1
	}
	got_l1 := apply_normalized_attn_guidance_f64(pos, neg, cfg_l1) or {
		panic('unexpected err: ${err}')
	}
	zt := [
		5.0 * pos[0] - 4.0 * neg[0],
		5.0 * pos[1] - 4.0 * neg[1],
		5.0 * pos[2] - 4.0 * neg[2],
	]
	pos_l1 := math.abs(pos[0]) + math.abs(pos[1]) + math.abs(pos[2])
	zt_l1 := math.abs(zt[0]) + math.abs(zt[1]) + math.abs(zt[2])
	assert zt_l1 > cfg_l1.tau * pos_l1
	s_l1 := (cfg_l1.tau * pos_l1) / zt_l1
	mut want_l1 := []f64{len: 3}
	for i in 0 .. 3 {
		want_l1[i] = cfg_l1.alpha * (zt[i] * s_l1) + (1.0 - cfg_l1.alpha) * pos[i]
	}
	assert_slice_close_f64(got_l1, want_l1, 1e-14, 'nag_l1_clipped')

	// Verify exact clipped L1 norm when alpha=1.0
	clip_only_l1 := apply_normalized_attn_guidance_f64(pos, neg, AttnGuidanceConfig{
		phi:       5.0
		tau:       2.0
		alpha:     1.0
		norm_mode: .l1
	}) or { panic('unexpected err: ${err}') }
	got_clip_l1 := math.abs(clip_only_l1[0]) + math.abs(clip_only_l1[1]) + math.abs(clip_only_l1[2])
	assert_close_f64(got_clip_l1, 2.0 * pos_l1, 1e-13, 'nag_l1_norm_cap')

	// L2 clipped oracle + norm cap invariant
	clip_only_l2 := apply_normalized_attn_guidance_f64(pos, neg, AttnGuidanceConfig{
		phi:       5.0
		tau:       1.5
		alpha:     1.0
		norm_mode: .l2
	}) or { panic('unexpected err: ${err}') }
	pos_l2 := math.sqrt(pos[0] * pos[0] + pos[1] * pos[1] + pos[2] * pos[2])
	got_clip_l2 := math.sqrt(clip_only_l2[0] * clip_only_l2[0] +
		clip_only_l2[1] * clip_only_l2[1] + clip_only_l2[2] * clip_only_l2[2])
	assert_close_f64(got_clip_l2, 1.5 * pos_l2, 1e-13, 'nag_l2_norm_cap')

	// Zero pos vector yields exact zeros without NaN
	zero_out := apply_normalized_attn_guidance_f64([0.0, 0.0], [1.0, -2.0], AttnGuidanceConfig{
		phi:       3.0
		tau:       1.5
		alpha:     1.0
		norm_mode: .l2
	}) or { panic('unexpected err: ${err}') }
	assert_slice_close_f64(zero_out, [0.0, 0.0], 0.0, 'nag_zero_pos')

	// norm_eps active guard: pos_norm <= norm_eps clamps scale to 0.0 instead of exploding.
	sub_eps_out := apply_normalized_attn_guidance_f64([1e-10, -1e-10], [5.0, -5.0], AttnGuidanceConfig{
		phi:       3.0
		tau:       1.0
		alpha:     1.0
		norm_mode: .l1
		norm_eps:  1e-8
	}) or { panic('unexpected err: ${err}') }
	assert_slice_close_f64(sub_eps_out, [0.0, 0.0], 0.0, 'nag_sub_norm_eps_clamp')

	// Custom large norm_eps actively gates clipping behavior.
	gated_out := apply_normalized_attn_guidance_f64([0.5, 0.0], [-2.0, 0.0], AttnGuidanceConfig{
		phi:       3.0
		tau:       1.0
		alpha:     0.5
		norm_mode: .l1
		norm_eps:  1.0
	}) or { panic('unexpected err: ${err}') }
	assert_slice_close_f64(gated_out, [0.25, 0.0], 1e-14, 'nag_large_norm_eps_gate')

	// Extreme finite pos/neg with phi=1.0 returns exact pos without overflow/NaN.
	extreme_pos := [1e307, -1e307]
	extreme_neg := [-1e307, 1e307]
	id_ext := apply_normalized_attn_guidance_f64(extreme_pos, extreme_neg, AttnGuidanceConfig{
		phi:       1.0
		tau:       1.0
		alpha:     1.0
		norm_mode: .l1
	}) or { panic('unexpected err: ${err}') }
	assert_slice_close_f64(id_ext, extreme_pos, 0.0, 'nag_phi_1_extreme_identity')

	// Multi-token per-token L1 norm independence (including zero-norm row).
	tok_pos_a := [1.0, -2.0, 0.0, 0.0, 3.0, 1.0]
	tok_neg_a := [-3.0, 4.0, 2.0, -5.0, 1.0, -2.0]
	tok_cfg := AttnGuidanceConfig{
		phi:       4.0
		tau:       1.5
		alpha:     0.8
		norm_mode: .l1
	}
	mt_a := apply_normalized_attn_guidance_tokens_f64(tok_pos_a, tok_neg_a, 3, 2, tok_cfg) or {
		panic('unexpected err: ${err}')
	}
	// Token 1 is zero-norm -> exact zero row.
	assert_slice_close_f64(mt_a[2..4], [0.0, 0.0], 0.0, 'nag_mt_zero_row')
	// Token 0 & 2 match single-token calls bit-for-bit.
	r0 := apply_normalized_attn_guidance_f64(tok_pos_a[0..2], tok_neg_a[0..2], tok_cfg) or {
		panic('unexpected err: ${err}')
	}
	r2 := apply_normalized_attn_guidance_f64(tok_pos_a[4..6], tok_neg_a[4..6], tok_cfg) or {
		panic('unexpected err: ${err}')
	}
	assert_slice_close_f64(mt_a[0..2], r0, 0.0, 'nag_mt_row0_match')
	assert_slice_close_f64(mt_a[4..6], r2, 0.0, 'nag_mt_row2_match')
	// Perturbing token 0 must NOT change tokens 1 or 2.
	tok_pos_b := [100.0, -200.0, 0.0, 0.0, 3.0, 1.0]
	mt_b := apply_normalized_attn_guidance_tokens_f64(tok_pos_b, tok_neg_a, 3, 2, tok_cfg) or {
		panic('unexpected err: ${err}')
	}
	assert_slice_close_f64(mt_b[2..6], mt_a[2..6], 0.0, 'nag_mt_independence')

	// Default-DENY checks (including phi=0.0 rejection: identity is phi=1.0).
	if _ := apply_normalized_attn_guidance_f64(pos, neg, AttnGuidanceConfig{ phi: 0.0 }) {
		assert false
	}
	if _ := apply_normalized_attn_guidance_f64(pos, neg, AttnGuidanceConfig{ phi: 0.9 }) {
		assert false
	}
	if _ := apply_normalized_attn_guidance_tokens_f64(tok_pos_a, tok_neg_a, 0, 2, tok_cfg) {
		assert false
	}
	if _ := apply_normalized_attn_guidance_tokens_f64(tok_pos_a, tok_neg_a, 2, 2, tok_cfg) {
		assert false
	}
	if _ := apply_normalized_attn_guidance_f64(pos, neg, AttnGuidanceConfig{ tau: 0.0 }) {
		assert false
	}
	if _ := apply_normalized_attn_guidance_f64(pos, neg, AttnGuidanceConfig{ alpha: 1.1 }) {
		assert false
	}
	if _ := apply_normalized_attn_guidance_f64(pos, neg, AttnGuidanceConfig{ alpha: -0.1 }) {
		assert false
	}
	if _ := apply_normalized_attn_guidance_f64(pos, neg, AttnGuidanceConfig{ norm_eps: 0.0 }) {
		assert false
	}
	if _ := apply_normalized_attn_guidance_f64(pos, [1.0], AttnGuidanceConfig{}) {
		assert false
	}
	if _ := apply_normalized_attn_guidance_f64([math.nan(), 1.0], [1.0, 2.0], AttnGuidanceConfig{}) {
		assert false
	}
}

// ============================================================================
// 3. Zero-Terminal-SNR Beta Rescaling
// ============================================================================

fn test_enforce_zero_terminal_snr_oracle_and_rejects() {
	steps := 50
	mut betas := []f64{len: steps}
	for i in 0 .. steps {
		frac := f64(i) / f64(steps - 1)
		betas[i] = 0.00085 + frac * (0.012 - 0.00085)
	}

	// Independent cumulative sqrt(alpha_bar) oracle
	mut orig_sqrt_ab := []f64{len: steps}
	mut prod := 1.0
	for i in 0 .. steps {
		prod *= (1.0 - betas[i])
		orig_sqrt_ab[i] = math.sqrt(prod)
	}
	s0 := orig_sqrt_ab[0]
	s_last := orig_sqrt_ab[steps - 1]
	assert s_last > 0.0

	rescaled := enforce_zero_terminal_snr(betas) or { panic('unexpected err: ${err}') }
	assert rescaled.len == steps
	assert rescaled[steps - 1] == 1.0

	mut new_prod := 1.0
	for i in 0 .. steps {
		assert rescaled[i] > 0.0 && rescaled[i] <= 1.0
		new_prod *= (1.0 - rescaled[i])
		got_s := math.sqrt(new_prod)
		want_s := ((orig_sqrt_ab[i] - s_last) / (s0 - s_last)) * s0
		assert_close_f64(got_s, want_s, 1e-14, 'zero_snr_sqrt_ab[${i}]')
	}
	assert_close_f64(math.sqrt(1.0 - rescaled[0]), s0, 1e-15, 'zero_snr_preserve_s0')
	assert new_prod == 0.0

	// Idempotence: applying twice is unchanged
	twice := enforce_zero_terminal_snr(rescaled) or { panic('unexpected err: ${err}') }
	assert_slice_close_f64(twice, rescaled, 1e-14, 'zero_snr_idempotent')

	// Default-DENY checks
	if _ := enforce_zero_terminal_snr([0.1]) {
		assert false
	}
	if _ := enforce_zero_terminal_snr([0.0, 0.1]) {
		assert false
	}
	if _ := enforce_zero_terminal_snr([0.1, 1.01]) {
		assert false
	}
	if _ := enforce_zero_terminal_snr([1.0, 0.5]) {
		assert false
	}
	if _ := enforce_zero_terminal_snr([0.1, 1.0, 0.2]) {
		assert false
	}
	if _ := enforce_zero_terminal_snr([0.1, math.nan(), 0.2]) {
		assert false
	}
}

// ============================================================================
// 4. Sigma-Based Denoiser Preconditioning
// ============================================================================

fn test_preconditioning_coeffs_identities_and_wrapper() {
	sigma_data := 0.5
	sigmas := [0.002, 0.1, 0.5, 2.0, 80.0]

	for sigma in sigmas {
		coeffs := compute_precond_coeffs(sigma, sigma_data) or {
			panic('unexpected err: ${err}')
		}
		denom_sq := sigma * sigma + sigma_data * sigma_data
		denom := math.sqrt(denom_sq)
		assert_close_f64(coeffs.c_skip, (sigma_data * sigma_data) / denom_sq, 1e-15, 'c_skip')
		assert_close_f64(coeffs.c_out, (sigma * sigma_data) / denom, 1e-15, 'c_out')
		assert_close_f64(coeffs.c_in, 1.0 / denom, 1e-15, 'c_in')
		assert_close_f64(coeffs.c_noise, 0.25 * math.log(sigma), 1e-15, 'c_noise')
		// Exact algebraic identities
		assert_close_f64(coeffs.c_in * denom, 1.0, 1e-15, 'c_in_identity')
		assert_close_f64(coeffs.c_out * coeffs.c_out, coeffs.c_skip * sigma * sigma, 1e-14, 'c_out_c_skip_identity')
	}

	// Asymptotics
	cs_tiny := precond_c_skip(1e-6, sigma_data) or { panic('unexpected err: ${err}') }
	co_tiny := precond_c_out(1e-6, sigma_data) or { panic('unexpected err: ${err}') }
	co_huge := precond_c_out(1e6, sigma_data) or { panic('unexpected err: ${err}') }
	assert cs_tiny > 0.999999
	assert co_tiny < 1e-5
	assert_close_f64(co_huge, sigma_data, 1e-10, 'c_out_large_sigma')

	// Wrapper oracle with affine model F(u, c_n) = 2*u + c_n
	x := [1.0, -2.0, 3.0]
	sigma := 1.25
	coeffs := compute_precond_coeffs(sigma, sigma_data) or { panic('unexpected err: ${err}') }
	got := apply_precond_denoiser_f64(x, sigma, sigma_data, fn (u []f64, cn f64) ![]f64 {
		mut y := []f64{len: u.len}
		for i in 0 .. u.len {
			y[i] = 2.0 * u[i] + cn
		}
		return y
	}) or { panic('unexpected err: ${err}') }
	mut want := []f64{len: x.len}
	for i in 0 .. x.len {
		want[i] = coeffs.c_skip * x[i] + coeffs.c_out * (2.0 * coeffs.c_in * x[i] + coeffs.c_noise)
	}
	assert_slice_close_f64(got, want, 1e-14, 'precond_wrapper')

	// Default-DENY checks
	if _ := precond_c_skip(0.0, 0.5) {
		assert false
	}
	if _ := precond_c_out(1.0, -0.5) {
		assert false
	}
	if _ := precond_c_in(math.nan(), 0.5) {
		assert false
	}
	if _ := precond_c_noise(0.0) {
		assert false
	}
	if _ := apply_precond_denoiser_f64(x, sigma, sigma_data, fn (u []f64, cn f64) ![]f64 {
		return [1.0]
	}) {
		assert false
	}
	if _ := apply_precond_denoiser_f64(x, sigma, sigma_data, fn (u []f64, cn f64) ![]f64 {
		return [math.nan(), 0.0, 0.0]
	}) {
		assert false
	}
}

// ============================================================================
// 5. DDIM eta-step integrator (Eq. 12 & Eq. 16)
// ============================================================================

fn test_ddim_step_ode_and_ddpm_limits() {
	x0 := [1.5, -0.75, 2.25]
	eps := [-0.5, 1.2, 0.4]
	noise := [0.3, -0.8, 1.1]
	ab_t := 0.42
	ab_prev := 0.65

	mut x_t := []f64{len: 3}
	for i in 0 .. 3 {
		x_t[i] = math.sqrt(ab_t) * x0[i] + math.sqrt(1.0 - ab_t) * eps[i]
	}

	// eta = 0.0 exact deterministic ODE recovery
	got_ode := ddim_step_f64(x_t, eps, ab_t, ab_prev, 0.0, []f64{}) or {
		panic('unexpected err: ${err}')
	}
	mut want_ode := []f64{len: 3}
	for i in 0 .. 3 {
		want_ode[i] = math.sqrt(ab_prev) * x0[i] + math.sqrt(1.0 - ab_prev) * eps[i]
	}
	assert_slice_close_f64(got_ode, want_ode, 1e-14, 'ddim_eta_0_ode')

	// eta = 1.0 matches exact independent DDPM posterior reverse formula
	alpha_step := ab_t / ab_prev
	beta_step := 1.0 - alpha_step
	beta_tilde := ((1.0 - ab_prev) / (1.0 - ab_t)) * beta_step
	got_ddpm := ddim_step_f64(x_t, eps, ab_t, ab_prev, 1.0, noise) or {
		panic('unexpected err: ${err}')
	}
	mut want_ddpm := []f64{len: 3}
	for i in 0 .. 3 {
		want_ddpm[i] = (1.0 / math.sqrt(alpha_step)) * (x_t[i] - (beta_step / math.sqrt(1.0 - ab_t)) * eps[i]) + math.sqrt(beta_tilde) * noise[i]
	}
	assert_slice_close_f64(got_ddpm, want_ddpm, 1e-14, 'ddim_eta_1_ddpm_limit')

	// Intermediate eta = 0.5 matches direct Eq. 12/16 scalar check
	sigma_half := ddim_sigma_f64(ab_t, ab_prev, 0.5) or { panic('unexpected err: ${err}') }
	assert_close_f64(sigma_half, 0.5 * math.sqrt(beta_tilde), 1e-15, 'ddim_sigma_half')
	got_half := ddim_step_f64(x_t, eps, ab_t, ab_prev, 0.5, noise) or {
		panic('unexpected err: ${err}')
	}
	dir_half := math.sqrt(1.0 - ab_prev - sigma_half * sigma_half)
	mut want_half := []f64{len: 3}
	for i in 0 .. 3 {
		want_half[i] = math.sqrt(ab_prev) * x0[i] + dir_half * eps[i] + sigma_half * noise[i]
	}
	assert_slice_close_f64(got_half, want_half, 1e-14, 'ddim_eta_half')

	// Final step ab_prev = 1.0 yields exact x0 even with eta = 1.0 and empty noise
	got_final := ddim_step_f64(x_t, eps, ab_t, 1.0, 1.0, []f64{}) or {
		panic('unexpected err: ${err}')
	}
	assert_slice_close_f64(got_final, x0, 1e-14, 'ddim_final_x0')

	// Default-DENY checks
	if _ := ddim_step_f64(x_t, eps, 0.0, 0.5, 0.0, []f64{}) {
		assert false
	}
	if _ := ddim_step_f64(x_t, eps, 1.0, 1.0, 0.0, []f64{}) {
		assert false
	}
	if _ := ddim_step_f64(x_t, eps, 0.7, 0.5, 0.0, []f64{}) {
		assert false
	}
	if _ := ddim_step_f64(x_t, eps, ab_t, ab_prev, 1.1, noise) {
		assert false
	}
	if _ := ddim_step_f64(x_t, eps, ab_t, ab_prev, -0.1, noise) {
		assert false
	}
	if _ := ddim_step_f64(x_t, eps, ab_t, ab_prev, 0.5, []f64{}) {
		assert false
	}
	if _ := ddim_step_f64(x_t, eps, ab_t, ab_prev, 0.0, [1.0]) {
		assert false
	}
}

// ============================================================================
// 6. Log-SNR 3rd-Order Multistep Integrator
// ============================================================================

fn vp_pair_from_lambda(lam f64) (f64, f64) {
	// Variance-preserving schedule: alpha^2 + sigma^2 = 1, alpha/sigma = exp(lam)
	alpha := 1.0 / math.sqrt(1.0 + math.exp(-2.0 * lam))
	sigma := math.exp(-lam) * alpha
	return alpha, sigma
}

fn exact_ode_poly_step(x_s f64, a0 f64, a1 f64, a2 f64, lam_s f64, lam_t f64) f64 {
	// Exact integral: (sigma_t/sigma_s)*x_s + alpha_t * int_{lam_s}^{lam_t} exp(l - lam_t)*(a0 + a1*l + a2*l^2) dl
	alpha_s, sigma_s := vp_pair_from_lambda(lam_s)
	alpha_t, sigma_t := vp_pair_from_lambda(lam_t)
	_ = alpha_s
	antideriv := fn (l f64, b0 f64, b1 f64, b2 f64) f64 {
		// d/dl [exp(l) * (b2*l^2 + (b1 - 2*b2)*l + (b0 - b1 + 2*b2))] = exp(l)*(b0 + b1*l + b2*l^2)
		return math.exp(l) * (b2 * l * l + (b1 - 2.0 * b2) * l + (b0 - b1 + 2.0 * b2))
	}
	integral := math.exp(-lam_t) * (antideriv(lam_t, a0, a1, a2) - antideriv(lam_s, a0, a1, a2))
	return (sigma_t / sigma_s) * x_s + alpha_t * integral
}

fn test_multistep_3m_order_ramp_and_exact_polynomials() {
	mut st := MultistepSolverState{}
	assert st.current_order() == 0

	// Non-uniform log-SNR nodes
	lams := [-1.5, -0.9, -0.1, 0.85, 1.9]
	a0 := 1.25
	a1 := -0.7
	a2 := 0.45

	// Step 1: constant x0(lam) = a0 is exact at 1M
	as0, ss0 := vp_pair_from_lambda(lams[0])
	at0, st0 := vp_pair_from_lambda(lams[1])
	x0_start := [0.8, -0.4]
	got_1m := st.step_f64(x0_start, [a0, a0], as0, ss0, at0, st0) or {
		panic('unexpected err: ${err}')
	}
	want_1m := exact_ode_poly_step(x0_start[0], a0, 0.0, 0.0, lams[0], lams[1])
	want_1m_b := exact_ode_poly_step(x0_start[1], a0, 0.0, 0.0, lams[0], lams[1])
	assert st.last_order == 1
	assert st.current_order() == 1
	assert_slice_close_f64(got_1m, [want_1m, want_1m_b], 1e-14, 'multistep_1m_const')

	// Reset and verify exact quadratic ODE on 3M (order ramp 1 -> 2 -> 3)
	st.reset()
	assert st.current_order() == 0
	assert st.step_count == 0
	poly := fn (l f64, c0 f64, c1 f64, c2 f64) f64 {
		return c0 + c1 * l + c2 * l * l
	}
	// Seed first 2 steps with linear function first to test 2M exactness
	lin_x := [0.5]
	m_lin_0 := poly(lams[0], a0, a1, 0.0)
	m_lin_1 := poly(lams[1], a0, a1, 0.0)
	a_s0, s_s0 := vp_pair_from_lambda(lams[0])
	a_s1, s_s1 := vp_pair_from_lambda(lams[1])
	a_s2, s_s2 := vp_pair_from_lambda(lams[2])
	x_after_1 := st.step_f64(lin_x, [m_lin_0], a_s0, s_s0, a_s1, s_s1) or {
		panic('unexpected err: ${err}')
	}
	assert st.last_order == 1
	got_2m := st.step_f64(x_after_1, [m_lin_1], a_s1, s_s1, a_s2, s_s2) or {
		panic('unexpected err: ${err}')
	}
	want_2m := exact_ode_poly_step(x_after_1[0], a0, a1, 0.0, lams[1], lams[2])
	assert st.last_order == 2
	assert st.current_order() == 2
	assert_close_f64(got_2m[0], want_2m, 1e-13, 'multistep_2m_linear_exact')

	// Reset and test 3M exactness for quadratic x0(lambda) across non-uniform steps
	st.reset()
	mut x_cur := [0.3]
	for idx := 0; idx < 4; idx++ {
		a_s, s_s := vp_pair_from_lambda(lams[idx])
		a_t, s_t := vp_pair_from_lambda(lams[idx + 1])
		m_val := poly(lams[idx], a0, a1, a2)
		x_next := st.step_f64(x_cur, [m_val], a_s, s_s, a_t, s_t) or {
			panic('unexpected err: ${err}')
		}
		if idx == 2 || idx == 3 {
			assert st.last_order == 3
			want_3m := exact_ode_poly_step(x_cur[0], a0, a1, a2, lams[idx], lams[idx + 1])
			assert_close_f64(x_next[0], want_3m, 1e-12, 'multistep_3m_quad_exact[${idx}]')
		}
		x_cur = x_next.clone()
	}
	assert st.current_order() == 3

	// Seam continuity between Taylor branch (h < 0.05) and closed-form branch (h >= 0.05)
	i0_a, i1_a, i2_a := exp_integral_weights_f64(0.0499999)
	i0_b, i1_b, i2_b := exp_integral_weights_f64(0.0500001)
	assert_close_f64(i0_a, i0_b, 1e-6, 'exp_weight_i0_seam')
	assert_close_f64(i1_a, i1_b, 1e-6, 'exp_weight_i1_seam')
	assert_close_f64(i2_a, i2_b, 1e-6, 'exp_weight_i2_seam')

	// Terminal step sigma_t == 0.0 returns alpha_t * model_x0
	a_end, s_end := vp_pair_from_lambda(lams[4])
	got_end := st.step_f64(x_cur, [2.5], a_end, s_end, 1.0, 0.0) or {
		panic('unexpected err: ${err}')
	}
	assert_close_f64(got_end[0], 2.5, 1e-15, 'multistep_terminal')

	// Strong exception safety + default-DENY checks
	prev_hist_len := st.current_order()
	if _ := st.step_f64([1.0, 2.0], [1.0, 2.0], 0.9, 0.1, 0.95, 0.05) {
		assert false
	}
	if _ := st.step_f64([1.0], [1.0], a_end, s_end, 0.99, 0.01) {
		assert false
	}
	if _ := st.step_f64([1.0], [math.nan()], 0.99, 0.01, 0.999, 0.001) {
		assert false
	}
	if _ := st.step_f64([1.0], [1.0], 0.99, 0.01, 0.98, 0.02) {
		assert false
	}
	assert st.current_order() == prev_hist_len
}

// ============================================================================
// 7. First-Block Residual Cache
// ============================================================================

fn test_first_block_cache_state_machine_and_rejects() {
	cfg := FirstBlockCacheConfig{
		rel_l1_thresh:        0.10
		total_steps:          6
		force_first_steps:    1
		force_last_step:      true
		max_consecutive_hits: 2
		norm_eps:             1e-8
	}
	mut cache := TestFirstBlockCacheOracle{}

	// Step 0: force first step
	d0 := helper_fb_begin_step(mut cache, 0, [1.0, 2.0], cfg) or {
		panic('unexpected err: ${err}')
	}
	assert !d0.reuse && d0.reason == 'force_first_step'
	// Missing commit rejects next begin_step
	if _ := helper_fb_begin_step(mut cache, 1, [1.0, 2.0], cfg) {
		assert false
	}
	helper_fb_commit_tail_residual(mut cache, [0.5, -0.5]) or {
		panic('unexpected err: ${err}')
	}

	// Step 1: small delta (rel_l1 = 0.05 / (3.0 + norm_eps) < 0.10) -> hit 1
	d1 := helper_fb_begin_step(mut cache, 1, [1.05, 2.0], cfg) or {
		panic('unexpected err: ${err}')
	}
	assert d1.reuse && d1.reason == 'cache_hit'
	assert_close_f64(d1.rel_l1, 0.05 / (3.0 + cfg.norm_eps), 1e-14, 'fb_rel_l1_step1')
	applied := helper_fb_apply_cached_tail(&cache, [2.0, 3.0]) or {
		panic('unexpected err: ${err}')
	}
	assert_slice_close_f64(applied, [2.5, 2.5], 1e-14, 'fb_apply_tail')

	// Clone isolation
	mut tail_copy := helper_fb_cached_tail_copy(&cache) or { panic('unexpected err: ${err}') }
	tail_copy[0] = 999.0
	applied2 := helper_fb_apply_cached_tail(&cache, [2.0, 3.0]) or {
		panic('unexpected err: ${err}')
	}
	assert_slice_close_f64(applied2, [2.5, 2.5], 1e-14, 'fb_clone_isolation')

	// Step 2: hit 2
	d2 := helper_fb_begin_step(mut cache, 2, [1.02, 2.0], cfg) or {
		panic('unexpected err: ${err}')
	}
	assert d2.reuse && d2.reason == 'cache_hit'

	// Step 3: max_consecutive_hits reached -> recompute
	d3 := helper_fb_begin_step(mut cache, 3, [1.0, 2.0], cfg) or {
		panic('unexpected err: ${err}')
	}
	assert !d3.reuse && d3.reason == 'max_consecutive_hits'
	helper_fb_commit_tail_residual(mut cache, [1.0, -1.0]) or {
		panic('unexpected err: ${err}')
	}

	// Step 4: exact equality with threshold -> strict '<' forces recompute
	exact_thresh_cfg := FirstBlockCacheConfig{
		rel_l1_thresh:        0.3 / (3.0 + cfg.norm_eps)
		total_steps:          cfg.total_steps
		force_first_steps:    cfg.force_first_steps
		force_last_step:      cfg.force_last_step
		max_consecutive_hits: cfg.max_consecutive_hits
		norm_eps:             cfg.norm_eps
	}
	d4 := helper_fb_begin_step(mut cache, 4, [1.3, 2.0], exact_thresh_cfg) or {
		panic('unexpected err: ${err}')
	}
	assert !d4.reuse && d4.reason == 'threshold_exceeded'
	assert_close_f64(d4.rel_l1, exact_thresh_cfg.rel_l1_thresh, 1e-14, 'fb_exact_thresh')
	helper_fb_commit_tail_residual(mut cache, [0.2, 0.2]) or {
		panic('unexpected err: ${err}')
	}

	// Step 5: force last step even with zero delta
	d5 := helper_fb_begin_step(mut cache, 5, [1.3, 2.0], cfg) or {
		panic('unexpected err: ${err}')
	}
	assert !d5.reuse && d5.reason == 'force_last_step'
	helper_fb_commit_tail_residual(mut cache, [0.1, 0.1]) or {
		panic('unexpected err: ${err}')
	}

	assert cache.state.recompute_count == 4
	assert cache.state.reuse_count == 2

	// Default-DENY checks
	if _ := helper_fb_begin_step(mut cache, 5, [1.3, 2.0], cfg) {
		assert false
	}
	if _ := helper_fb_commit_tail_residual(mut cache, [0.1, 0.1]) {
		assert false
	}
	if _ := helper_fb_apply_cached_tail(&cache, [1.0]) {
		assert false
	}
	cache.reset()
	if _ := helper_fb_cached_tail_copy(&cache) {
		assert false
	}
	if _ := helper_fb_begin_step(mut cache, 0, [1.0, 2.0], cfg) {
		helper_fb_commit_tail_residual(mut cache, [1.0]) or {}
		if _ := helper_fb_begin_step(mut cache, 1, [1.0], cfg) {
			assert false
		}
	}

	// Zero-anchor transition guard: [0, 0] -> tiny non-zero forces recompute even with large threshold.
	cache.reset()
	huge_cfg := FirstBlockCacheConfig{
		rel_l1_thresh:     1e9
		total_steps:       4
		force_first_steps: 1
		force_last_step:   true
		norm_eps:          1e-8
	}
	dz0 := helper_fb_begin_step(mut cache, 0, [0.0, 0.0], huge_cfg) or {
		panic('unexpected err: ${err}')
	}
	assert !dz0.reuse
	helper_fb_commit_tail_residual(mut cache, [0.1, 0.1]) or {
		panic('unexpected err: ${err}')
	}
	dz1 := helper_fb_begin_step(mut cache, 1, [1e-9, 0.0], huge_cfg) or {
		panic('unexpected err: ${err}')
	}
	assert !dz1.reuse && dz1.reason == 'zero_anchor_transition'

	// Kills guidance_attn_cache.v:755 (|| -> && and <= -> <) on each norm_eps arm individually.
	for bad_eps in [0.0, -1.0, math.nan(), math.inf(1)] {
		mut eps_rejected := false
		validate_first_block_cache_cfg(FirstBlockCacheConfig{
			rel_l1_thresh:     0.1
			total_steps:       4
			force_first_steps: 1
			norm_eps:          bad_eps
		}) or { eps_rejected = true }
		assert eps_rejected, 'expected norm_eps=${bad_eps} to be rejected'
	}
}

// ============================================================================
// 8. Finite-Difference Taylor Feature Forecaster
// ============================================================================

fn eval_poly(coeffs []f64, t f64) f64 {
	mut acc := 0.0
	mut p := 1.0
	for c in coeffs {
		acc += c * p
		p *= t
	}
	return acc
}

fn eval_poly_deriv(coeffs []f64, order_k int, t f64) f64 {
	mut acc := 0.0
	for i := order_k; i < coeffs.len; i++ {
		mut coeff := coeffs[i]
		for j := 0; j < order_k; j++ {
			coeff *= f64(i - j)
		}
		acc += coeff * math.pow(t, f64(i - order_k))
	}
	return acc
}

fn test_feature_forecast_exact_polynomials_orders_1_to_4() {
	coeffs := [2.0, -0.5, 0.3, -0.04, 0.002]
	non_uniform_steps := [0, 2, 5, 9, 12]

	for ord := 1; ord <= 4; ord++ {
		mut cache := new_feature_forecast_cache(FeatureForecastConfig{
			order:       ord
			feature_dim: 2
		}) or { panic('unexpected err: ${err}') }

		sub_coeffs := coeffs[0..ord + 1]
		for idx := 0; idx <= ord; idx++ {
			st := non_uniform_steps[idx]
			val := eval_poly(sub_coeffs, f64(st))
			cache.record_step(st, [val, -3.0 * val + 1.0]) or { panic('unexpected err: ${err}') }
			assert cache.effective_order() == idx
		}

		anchor := non_uniform_steps[ord]
		// Verify exact derivative estimates at anchor_step
		for k := 0; k <= ord; k++ {
			got_dk := helper_ff_derivative_at(&cache, k) or { panic('unexpected err: ${err}') }
			want_d0 := eval_poly_deriv(sub_coeffs, k, f64(anchor))
			want_d1 := if k == 0 { -3.0 * want_d0 + 1.0 } else { -3.0 * want_d0 }
			assert_close_f64(got_dk[0], want_d0, 1e-9, 'taylor_deriv_ord${ord}_k${k}')
			assert_close_f64(got_dk[1], want_d1, 1e-9, 'taylor_deriv_dim1_ord${ord}_k${k}')
		}

		// Verify exact extrapolation at future target steps
		for target in [anchor, anchor + 1, anchor + 3, anchor + 6] {
			res := cache.forecast_step(target) or { panic('unexpected err: ${err}') }
			assert res.effective_order == ord
			assert res.anchor_step == anchor
			want0 := eval_poly(sub_coeffs, f64(target))
			want1 := -3.0 * want0 + 1.0
			assert_slice_close_f64(res.values, [want0, want1], 1e-9, 'taylor_forecast_ord${ord}_t${target}')
		}

		cache.reset()
		assert cache.effective_order() == 0
	}

	// Default-DENY checks
	if _ := new_feature_forecast_cache(FeatureForecastConfig{ order: 0, feature_dim: 2 }) {
		assert false
	}
	if _ := new_feature_forecast_cache(FeatureForecastConfig{ order: 5, feature_dim: 2 }) {
		assert false
	}
	if _ := new_feature_forecast_cache(FeatureForecastConfig{ order: 2, feature_dim: 0 }) {
		assert false
	}
	mut c := new_feature_forecast_cache(FeatureForecastConfig{ order: 2, feature_dim: 2 }) or {
		panic('unexpected err: ${err}')
	}
	if _ := c.forecast_step(0) {
		assert false
	}
	if _ := c.record_step(-1, [1.0, 2.0]) {
		assert false
	}
	if _ := c.record_step(0, [1.0]) {
		assert false
	}
	if _ := c.record_step(0, [math.nan(), 1.0]) {
		assert false
	}
	c.record_step(2, [1.0, 2.0]) or { panic('unexpected err: ${err}') }
	if _ := c.record_step(2, [1.0, 2.0]) {
		assert false
	}
	if _ := c.forecast_step(1) {
		assert false
	}
	if _ := helper_ff_derivative_at(&c, 1) {
		assert false
	}
}

// ============================================================================
// 9. UNet Skip-Branch Reuse Controller
// ============================================================================

fn test_skip_branch_schedules_lifecycle_and_rejects() {
	// Uniform schedule
	cfg_uni := SkipBranchCacheConfig{
		total_steps:      10
		num_branches:     4
		branch_depth:     1
		interval:         3
		use_non_uniform:  false
		force_first_step: true
		force_last_step:  true
	}
	uni_sched := build_skip_branch_schedule(&cfg_uni) or { panic('unexpected err: ${err}') }
	assert uni_sched == [0, 3, 6, 9]

	// Non-uniform schedule clusters more tightly around center_ratio=0.5
	cfg_nonuni := SkipBranchCacheConfig{
		total_steps:       21
		num_branches:      4
		branch_depth:      2
		interval:          4
		use_non_uniform:   true
		center_ratio:      0.5
		non_uniform_power: 3.0
		force_first_step:  true
		force_last_step:   true
	}
	nu_sched := build_skip_branch_schedule(&cfg_nonuni) or { panic('unexpected err: ${err}') }
	assert nu_sched.len >= 4
	assert nu_sched[0] == 0
	assert nu_sched[nu_sched.len - 1] == 20
	for i := 1; i < nu_sched.len; i++ {
		assert nu_sched[i] > nu_sched[i - 1]
	}
	// Edge gaps must be strictly larger than center gap
	edge_gap := nu_sched[1] - nu_sched[0]
	mid_idx := nu_sched.len / 2
	center_gap := nu_sched[mid_idx] - nu_sched[mid_idx - 1]
	assert edge_gap > center_gap

	// Lifecycle with uniform schedule + explicit invalidate + branch depth change
	mut st := new_skip_branch_cache_state(&cfg_uni) or { panic('unexpected err: ${err}') }
	d0 := st.begin_step(0, &cfg_uni) or { panic('unexpected err: ${err}') }
	assert d0.recompute && d0.reason == 'force_first_step'
	st.store_features(0, 1, [1.0, 2.0, 3.0]) or { panic('unexpected err: ${err}') }

	d1 := st.begin_step(1, &cfg_uni) or { panic('unexpected err: ${err}') }
	assert !d1.recompute && d1.reason == 'cache_hit'
	mut cf := helper_sb_cached_features_copy(&st, 1) or { panic('unexpected err: ${err}') }
	assert_slice_close_f64(cf, [1.0, 2.0, 3.0], 0.0, 'sb_cached_features')
	cf[0] = -99.0
	cf2 := helper_sb_cached_features_copy(&st, 1) or { panic('unexpected err: ${err}') }
	assert cf2[0] == 1.0

	// Wrong depth read fails closed
	if _ := helper_sb_cached_features_copy(&st, 2) {
		assert false
	}

	// Explicit invalidate forces recompute on step 2 even though step 2 is not a keyframe
	helper_sb_invalidate(mut st)
	if _ := helper_sb_cached_features_copy(&st, 1) {
		assert false
	}
	d2 := st.begin_step(2, &cfg_uni) or { panic('unexpected err: ${err}') }
	assert d2.recompute && d2.reason == 'invalidated'
	st.store_features(2, 1, [4.0, 5.0, 6.0]) or { panic('unexpected err: ${err}') }

	// Step 3 scheduled keyframe
	d3 := st.begin_step(3, &cfg_uni) or { panic('unexpected err: ${err}') }
	assert d3.recompute && d3.reason == 'scheduled_keyframe'
	st.store_features(3, 1, [7.0, 8.0, 9.0]) or { panic('unexpected err: ${err}') }

	// Changing branch_depth forces recompute on step 4
	cfg_depth2 := SkipBranchCacheConfig{
		...cfg_uni
		branch_depth: 2
	}
	d4 := st.begin_step(4, &cfg_depth2) or { panic('unexpected err: ${err}') }
	assert d4.recompute && d4.reason == 'branch_depth_changed'
	st.store_features(4, 2, [10.0, 11.0]) or { panic('unexpected err: ${err}') }

	// Step 9 force last step
	d9 := st.begin_step(9, &cfg_depth2) or { panic('unexpected err: ${err}') }
	assert d9.recompute && d9.reason == 'force_last_step'
	st.store_features(9, 2, [12.0, 13.0]) or { panic('unexpected err: ${err}') }
	assert st.recompute_count == 5
	assert st.reuse_count == 1

	// Custom schedule validation
	cfg_custom := SkipBranchCacheConfig{
		total_steps:           8
		num_branches:          3
		branch_depth:          0
		custom_keyframe_steps: [0, 2, 5, 7]
	}
	assert (build_skip_branch_schedule(&cfg_custom) or { panic('unexpected err: ${err}') }) == [
		0,
		2,
		5,
		7,
	]

	// Default-DENY checks
	if _ := build_skip_branch_schedule(&SkipBranchCacheConfig{
		total_steps:  8
		num_branches: 2
		branch_depth: 2
	}) {
		assert false
	}
	if _ := build_skip_branch_schedule(&SkipBranchCacheConfig{
		total_steps:  8
		num_branches: 2
		branch_depth: 0
		interval:     0
	}) {
		assert false
	}
	if _ := build_skip_branch_schedule(&SkipBranchCacheConfig{
		total_steps:           8
		num_branches:          2
		branch_depth:          0
		custom_keyframe_steps: [0, 4, 4, 7]
	}) {
		assert false
	}
	// Mismatched schedule config must fail closed.
	cfg_bad_sched := SkipBranchCacheConfig{
		...cfg_uni
		interval: 2
	}
	if _ := st.begin_step(9, &cfg_bad_sched) {
		assert false
	}
	if _ := st.begin_step(9, &cfg_depth2) {
		assert false
	}
	if _ := st.store_features(9, 2, [1.0]) {
		assert false
	}
}

fn test_skip_branch_cache_rejects_stale_cached_at_step() {
	cfg := SkipBranchCacheConfig{
		total_steps:      10
		num_branches:     4
		branch_depth:     1
		interval:         10
		use_non_uniform:  false
		force_first_step: true
		force_last_step:  true
	}
	mut st := new_skip_branch_cache_state(&cfg) or { panic('unexpected err: ${err}') }
	d0 := st.begin_step(0, &cfg) or { panic('unexpected err: ${err}') }
	assert d0.recompute && d0.reason == 'force_first_step'
	st.store_features(0, 1, [1.0, 2.0]) or { panic('unexpected err: ${err}') }

	// cached_at_step == 0 < step_index == 1 must hit (kills `< 0 -> <= 0` and `>= -> <=`).
	d1 := st.begin_step(1, &cfg) or { panic('unexpected err: ${err}') }
	assert !d1.recompute && d1.reason == 'cache_hit'

	// Negative cached_at_step must recompute (kills `|| -> &&`).
	st.cached_at_step = -1
	d2 := st.begin_step(2, &cfg) or { panic('unexpected err: ${err}') }
	assert d2.recompute && d2.reason == 'stale_cache_step'
	st.store_features(2, 1, [3.0, 4.0]) or { panic('unexpected err: ${err}') }

	// cached_at_step == step_index must recompute (kills `>= -> >` and `|| -> &&`).
	st.cached_at_step = 4
	d4 := st.begin_step(4, &cfg) or { panic('unexpected err: ${err}') }
	assert d4.recompute && d4.reason == 'stale_cache_step'
	st.store_features(4, 1, [5.0, 6.0]) or { panic('unexpected err: ${err}') }

	// Future cached_at_step > step_index must recompute (kills `>= -> ==` and `|| -> &&`).
	st.cached_at_step = 7
	d5 := st.begin_step(5, &cfg) or { panic('unexpected err: ${err}') }
	assert d5.recompute && d5.reason == 'stale_cache_step'
	st.store_features(5, 1, [7.0, 8.0]) or { panic('unexpected err: ${err}') }

	// Restored valid cached_at_step == 5 < step_index == 6 must hit again.
	d6 := st.begin_step(6, &cfg) or { panic('unexpected err: ${err}') }
	assert !d6.recompute && d6.reason == 'cache_hit'
	assert st.recompute_count == 4
	assert st.reuse_count == 2
}

fn test_compute_log_snr_f64_values_and_guards() {
	l_eq := compute_log_snr_f64(1.0, 1.0) or { panic(err) }
	assert math.abs(l_eq) < 1e-12
	l_pos := compute_log_snr_f64(math.e, 1.0) or { panic(err) }
	assert math.abs(l_pos - 1.0) < 1e-12
	l_neg := compute_log_snr_f64(1.0, math.e) or { panic(err) }
	assert math.abs(l_neg + 1.0) < 1e-12
	l_ratio := compute_log_snr_f64(0.6, 0.8) or { panic(err) }
	assert math.abs(l_ratio - math.log(0.75)) < 1e-12

	// Invalid alpha/sigma inputs must fail closed.
	for pair in [[0.0, 1.0], [-0.5, 1.0], [1.0, 0.0], [1.0, -0.5], [math.nan(), 1.0],
		[1.0, math.nan()], [math.inf(1), 1.0], [1.0, math.inf(1)]] {
		mut rejected := false
		_ = compute_log_snr_f64(pair[0], pair[1]) or {
			rejected = true
			0.0
		}
		assert rejected, 'expected error for alpha=${pair[0]} sigma=${pair[1]}'
	}
}

struct TestFirstBlockCacheOracle {
mut:
	state           FirstBlockCacheState
	prev_first_res  []f64
	cached_tail_res []f64
}

fn (mut o TestFirstBlockCacheOracle) reset() {
	o.state.reset()
	o.prev_first_res = []f64{}
	o.cached_tail_res = []f64{}
}

fn helper_fb_begin_step(mut s TestFirstBlockCacheOracle, step_index int, first_block_residual []f64, cfg FirstBlockCacheConfig) !FirstBlockCacheDecision {
	validate_first_block_cache_cfg(cfg)!
	check_finite_slice_f64(first_block_residual, 'first_block_cache.residual')!
	if s.state.has_prev && first_block_residual.len != s.prev_first_res.len {
		return error('first_block_cache: residual length ${first_block_residual.len} != cached ${s.prev_first_res.len}')
	}
	mut rel_l1 := 0.0
	mut zero_to_nonzero := false
	if s.state.has_prev {
		mut diff_l1 := 0.0
		mut prev_l1 := 0.0
		for i := 0; i < first_block_residual.len; i++ {
			diff_l1 += math.abs(first_block_residual[i] - s.prev_first_res[i])
			prev_l1 += math.abs(s.prev_first_res[i])
		}
		if !is_finite_f64(diff_l1) || !is_finite_f64(prev_l1) {
			return error('first_block_cache: non-finite L1 norm')
		}
		if prev_l1 == 0.0 && diff_l1 > 0.0 {
			zero_to_nonzero = true
			rel_l1 = 1.0
		} else {
			rel_l1 = if diff_l1 == 0.0 { 0.0 } else { diff_l1 / (prev_l1 + cfg.norm_eps) }
			if !is_finite_f64(rel_l1) {
				return error('first_block_cache: non-finite relative L1 distance')
			}
		}
	}
	dec := s.state.step_rel_l1(step_index, rel_l1, zero_to_nonzero, cfg)!
	if !dec.reuse {
		s.prev_first_res = first_block_residual.clone()
	}
	return dec
}

fn helper_fb_commit_tail_residual(mut s TestFirstBlockCacheOracle, tail_residual []f64) ! {
	if !s.state.awaiting_tail {
		return error('first_block_cache: commit_tail_residual called without pending recompute')
	}
	check_finite_slice_f64(tail_residual, 'first_block_cache.tail_residual')!
	if tail_residual.len != s.prev_first_res.len {
		return error('first_block_cache: tail_residual len ${tail_residual.len} != block0 len ${s.prev_first_res.len}')
	}
	if s.state.has_tail && tail_residual.len != s.cached_tail_res.len {
		return error('first_block_cache: tail_residual len ${tail_residual.len} != cached len ${s.cached_tail_res.len}')
	}
	s.cached_tail_res = tail_residual.clone()
	s.state.mark_tail_committed()!
}

fn helper_fb_apply_cached_tail(s &TestFirstBlockCacheOracle, after_first_block []f64) ![]f64 {
	if !s.state.has_tail || s.state.awaiting_tail {
		return error('first_block_cache: no valid cached tail residual available')
	}
	check_finite_slice_f64(after_first_block, 'first_block_cache.after_first_block')!
	if after_first_block.len != s.cached_tail_res.len {
		return error('first_block_cache: input len ${after_first_block.len} != cached tail len ${s.cached_tail_res.len}')
	}
	mut out := []f64{len: after_first_block.len}
	for i in 0 .. after_first_block.len {
		v := after_first_block[i] + s.cached_tail_res[i]
		if !is_finite_f64(v) {
			return error('first_block_cache: non-finite output at index ${i}')
		}
		out[i] = v
	}
	return out
}

fn helper_fb_cached_tail_copy(s &TestFirstBlockCacheOracle) ![]f64 {
	if !s.state.has_tail || s.state.awaiting_tail {
		return error('first_block_cache: no valid cached tail residual available')
	}
	return s.cached_tail_res.clone()
}

// FeatureForecastResult holds a forecasted feature vector and its effective order.
struct FeatureForecastResult {
	values          []f64
	effective_order int
	anchor_step     int
}

// FeatureForecastCache maintains keyframe feature history and precomputed
// finite-difference Taylor derivatives f^{(k)}(anchor_step) at the latest keyframe.
struct FeatureForecastCache {
	cfg FeatureForecastConfig
mut:
	steps       []int
	features    [][]f64
	derivatives [][]f64
	eff_order   int
	anchor_step int = -1
}

fn new_feature_forecast_cache(cfg FeatureForecastConfig) !FeatureForecastCache {
	validate_feature_forecast_cfg(cfg)!
	return FeatureForecastCache{
		cfg: cfg
	}
}

fn (mut c FeatureForecastCache) reset() {
	c.steps = []int{}
	c.features = [][]f64{}
	c.derivatives = [][]f64{}
	c.eff_order = 0
	c.anchor_step = -1
}

fn (c &FeatureForecastCache) effective_order() int {
	return c.eff_order
}

fn factorial_f64(k int) f64 {
	mut prod := 1.0
	for i := 2; i <= k; i++ {
		prod *= f64(i)
	}
	return prod
}

fn (mut c FeatureForecastCache) record_step(step_index int, features []f64) ! {
	validate_feature_forecast_cfg(c.cfg)!
	if step_index < 0 {
		return error('feature_forecast: step_index=${step_index} must be >= 0')
	}
	if c.steps.len > 0 && step_index <= c.steps[c.steps.len - 1] {
		return error('feature_forecast: step_index=${step_index} must strictly advance past ${c.steps[c.steps.len - 1]}')
	}
	if features.len != c.cfg.feature_dim {
		return error('feature_forecast: features len ${features.len} != feature_dim ${c.cfg.feature_dim}')
	}
	check_finite_slice_f64(features, 'feature_forecast.features')!

	// Build candidate history without mutating state until all derivatives verify finite.
	mut next_steps := c.steps.clone()
	mut next_feats := c.features.clone()
	next_steps << step_index
	next_feats << features.clone()
	max_hist := c.cfg.order + 1
	if next_steps.len > max_hist {
		next_steps.delete(0)
		next_feats.delete(0)
	}

	n := next_steps.len
	p := n - 1
	dim := c.cfg.feature_dim
	// Order nodes newest-first: t_0 = step_index, t_1 = prev, ..., t_p = oldest.
	mut nodes := []f64{len: n}
	mut shifts := []f64{len: n}
	for k in 0 .. n {
		nodes[k] = f64(next_steps[n - 1 - k])
		shifts[k] = nodes[0] - nodes[k]
	}

	mut derivs := [][]f64{len: n}
	for k in 0 .. n {
		derivs[k] = []f64{len: dim}
	}

	mut table := []f64{len: n}
	mut newton_a := []f64{len: n}
	mut power_c := []f64{len: n}

	for d in 0 .. dim {
		for k in 0 .. n {
			table[k] = next_feats[n - 1 - k][d]
		}
		newton_a[0] = table[0]
		for j := 1; j < n; j++ {
			for k := 0; k < n - j; k++ {
				denom := nodes[k] - nodes[k + j]
				if denom == 0.0 {
					return error('feature_forecast: duplicate keyframe step detected')
				}
				val := (table[k] - table[k + 1]) / denom
				if !is_finite_f64(val) {
					return error('feature_forecast: non-finite divided difference at dim=${d} order=${j}')
				}
				table[k] = val
			}
			newton_a[j] = table[0]
		}

		// Convert Newton basis at (t_0, ..., t_p) to Taylor coefficients at t_0:
		//   P(t_0 + u) = sum_{m=0}^{p} c_m * u^m
		for m in 0 .. n {
			power_c[m] = 0.0
		}
		power_c[0] = newton_a[p]
		for k := p - 1; k >= 0; k-- {
			dk := shifts[k]
			for m := p; m >= 1; m-- {
				power_c[m] = power_c[m - 1] + dk * power_c[m]
			}
			power_c[0] = newton_a[k] + dk * power_c[0]
		}

		for m in 0 .. n {
			deriv_val := power_c[m] * factorial_f64(m)
			if !is_finite_f64(deriv_val) {
				return error('feature_forecast: non-finite derivative at dim=${d} order=${m}')
			}
			derivs[m][d] = deriv_val
		}
	}

	c.steps = next_steps
	c.features = next_feats
	c.derivatives = derivs
	c.eff_order = p
	c.anchor_step = step_index
}

fn (c &FeatureForecastCache) forecast_step(target_step int) !FeatureForecastResult {
	if c.steps.len == 0 || c.derivatives.len == 0 {
		return error('feature_forecast: cannot forecast from empty cache')
	}
	if target_step < c.anchor_step {
		return error('feature_forecast: target_step=${target_step} precedes anchor_step=${c.anchor_step}')
	}
	delta := f64(target_step - c.anchor_step)
	dim := c.cfg.feature_dim
	p := c.eff_order
	mut out := []f64{len: dim}

	for d in 0 .. dim {
		mut acc := 0.0
		mut pow_delta := 1.0
		mut fact := 1.0
		for k := 0; k <= p; k++ {
			if k > 0 {
				pow_delta *= delta
				fact *= f64(k)
			}
			acc += (c.derivatives[k][d] / fact) * pow_delta
		}
		if !is_finite_f64(acc) {
			return error('feature_forecast: non-finite forecast at dim=${d} target_step=${target_step}')
		}
		out[d] = acc
	}
	return FeatureForecastResult{
		values:          out
		effective_order: p
		anchor_step:     c.anchor_step
	}
}

fn helper_ff_derivative_at(c &FeatureForecastCache, order_k int) ![]f64 {
	if c.derivatives.len == 0 {
		return error('feature_forecast: cache is empty')
	}
	if order_k < 0 || order_k > c.eff_order {
		return error('feature_forecast: requested order_k=${order_k} outside [0, ${c.eff_order}]')
	}
	return c.derivatives[order_k].clone()
}

fn helper_sb_invalidate(mut s SkipBranchCacheState) {
	s.cached_features = []f64{}
	s.cached_branch_depth = -1
	s.cached_at_step = -1
	s.has_cached = false
	s.awaiting_store = false
	s.invalidated = true
}

fn helper_sb_cached_features_copy(s &SkipBranchCacheState, branch_depth int) ![]f64 {
	if !s.has_cached || s.awaiting_store || s.invalidated {
		return error('skip_branch_cache: no valid cached branch features available')
	}
	if branch_depth != s.cached_branch_depth {
		return error('skip_branch_cache: branch_depth=${branch_depth} != cached ${s.cached_branch_depth}')
	}
	return s.cached_features.clone()
}

fn test_blur_contrast_guidance_f32_oracle_and_guards() {
	// 1x5x5 impulse at center (2, 2) = 10.0, background = 0.0.
	mut cond := []f32{len: 25}
	cond[12] = 10.0

	// scale == 0 and blur_radius == 0 return bit-exact clones.
	zero_s := apply_blur_contrast_guidance_f32(cond, 1, 5, 5, core.BlurContrastGuidanceConfig{
		scale:       0.0
		blur_radius: 1
		thresh:      0.5
	})!
	assert zero_s == cond
	zero_r := apply_blur_contrast_guidance_f32(cond, 1, 5, 5, core.BlurContrastGuidanceConfig{
		scale:       2.0
		blur_radius: 0
		thresh:      0.5
	})!
	assert zero_r == cond

	// Positive scale amplifies high-frequency peak above blurred baseline while keeping background untouched.
	guided := apply_blur_contrast_guidance_f32(cond, 1, 5, 5, core.BlurContrastGuidanceConfig{
		scale:       1.5
		blur_radius: 1
		thresh:      0.5
	})!
	assert guided[12] > cond[12], 'expected impulse peak amplification'
	assert guided[0] == 0.0, 'expected unmasked background untouched'

	// Constant tensor stays exact under blur contrast guidance.
	flat := []f32{len: 16, init: 3.0}
	flat_out := apply_blur_contrast_guidance_f32(flat, 1, 4, 4, core.BlurContrastGuidanceConfig{
		scale:       2.0
		blur_radius: 1
		thresh:      0.0
	})!
	for v in flat_out {
		assert math.abs(f64(v) - 3.0) < 1e-6
	}

	// Default-DENY invalid inputs.
	if _ := apply_blur_contrast_guidance_f32(cond, 1, 4, 4, core.BlurContrastGuidanceConfig{
		scale: 1.0
	}) {
		assert false, 'expected shape mismatch rejection'
	}
	if _ := apply_blur_contrast_guidance_f32(cond, 1, 5, 5, core.BlurContrastGuidanceConfig{
		scale: -1.0
	}) {
		assert false, 'expected negative scale rejection'
	}
	if _ := apply_blur_contrast_guidance_f32(cond, 1, 5, 5, core.BlurContrastGuidanceConfig{
		scale:  1.0
		thresh: 1.5
	}) {
		assert false, 'expected thresh > 1 rejection'
	}
}
