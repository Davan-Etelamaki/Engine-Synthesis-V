// Unit tests for diffusion sigma schedules, CPU FP64 reference sampler steps,
// CFG combination with variance rescale, and Philox4x32-10 Gaussian noise RNG.
// Verifies monotonicity/endpoints, Turbo 8-step values, Heun vs Euler ODE order,
// DPM++ 2M exactness on constant velocity, and Philox determinism + N(0,1) stats.
module core

import math

fn assert_strictly_descending(sigmas []f64, expected_len int, label string) {
	assert sigmas.len == expected_len, '${label}: len=${sigmas.len} expected=${expected_len}'
	for i := 0; i + 1 < sigmas.len; i++ {
		assert sigmas[i] > sigmas[i + 1], '${label}: not strictly descending at ${i}: ${sigmas[i]} vs ${sigmas[i + 1]}'
	}
	assert sigmas[sigmas.len - 1] == 0.0, '${label}: terminal sigma must be 0.0'
}

fn test_all_four_schedules_monotonic_and_endpoints() {
	fm := build_flow_match_sigmas(12, 1.0, 0.8) or { panic(err) }
	assert_strictly_descending(fm, 13, 'flow_match')
	assert math.abs(fm[0] - 1.0) < 1e-12

	turbo8 := build_flow_match_turbo_sigmas(8) or { panic(err) }
	assert_strictly_descending(turbo8, 9, 'flow_match_turbo_8')
	expected_turbo := [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568,
		0.0]
	for i, exp in expected_turbo {
		assert math.abs(turbo8[i] - exp) < 1e-12, 'turbo8[${i}]=${turbo8[i]} expected=${exp}'
	}

	turbo_custom := build_flow_match_turbo_sigmas(4) or { panic(err) }
	assert_strictly_descending(turbo_custom, 5, 'flow_match_turbo_4')

	karras := build_karras_sigmas(10, 0.0292, 14.6146, 7.0) or { panic(err) }
	assert_strictly_descending(karras, 11, 'karras')
	assert math.abs(karras[0] - 14.6146) < 1e-9

	ddim := build_ddim_sigmas(15, 0.00085, 0.012, 1000) or { panic(err) }
	assert_strictly_descending(ddim, 16, 'ddim')
	assert ddim[0] > 1.0

	// Dispatch with dynamic resolution shift.
	s_low := build_sigmas(.flow_match, 10, 256) or { panic(err) }
	s_high := build_sigmas(.flow_match, 10, 4096) or { panic(err) }
	assert_strictly_descending(s_low, 11, 'dispatch_low')
	assert_strictly_descending(s_high, 11, 'dispatch_high')
	// Higher resolution shifts intermediate sigmas upward.
	assert s_high[5] > s_low[5]
}

fn test_philox_determinism_and_gaussian_stats() {
	a := philox_randn_f32(123456789, 20000)
	b := philox_randn_f32(123456789, 20000)
	c := philox_randn_f32(987654321, 20000)
	assert a == b
	assert a != c

	mut sum := 0.0
	for v in a {
		assert !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0)
		sum += f64(v)
	}
	mean := sum / f64(a.len)
	mut var := 0.0
	for v in a {
		d := f64(v) - mean
		var += d * d
	}
	std := math.sqrt(var / f64(a.len))
	assert math.abs(mean) < 0.03, 'Philox mean out of range: ${mean}'
	assert math.abs(std - 1.0) < 0.03, 'Philox std out of range: ${std}'
}

fn test_heun_beats_euler_on_linear_ode() {
	// dx/ds = x starting from x(1.0) = 1.0 down to s = 0.0; exact solution x(s) = exp(s - 1).
	exact := math.exp(-1.0)
	steps := 8
	sigmas := build_flow_match_sigmas(steps, 1.0, 0.0) or { panic(err) }

	mut x_euler := [1.0]
	mut x_heun := [1.0]
	for i := 0; i < steps; i++ {
		s := sigmas[i]
		sn := sigmas[i + 1]
		x_euler = flow_euler_step_f64(x_euler, x_euler, s, sn) or { panic(err) }
		v1 := x_heun.clone()
		x_pred := flow_euler_step_f64(x_heun, v1, s, sn) or { panic(err) }
		x_heun = heun_step_f64(x_heun, v1, x_pred, s, sn) or { panic(err) }
	}
	err_euler := math.abs(x_euler[0] - exact)
	err_heun := math.abs(x_heun[0] - exact)
	assert err_heun < err_euler * 0.1, 'expected Heun (${err_heun}) to beat Euler (${err_euler})'
}

fn test_dpmpp_2m_exact_on_constant_velocity() {
	// Constant velocity v = eps - x0 => denoised d == x0 for every step.
	x0 := [2.5, -1.25, 0.75, 4.0]
	eps := [-1.0, 3.0, -2.0, 0.5]
	sigmas := build_flow_match_turbo_sigmas(8) or { panic(err) }

	mut x := eps.clone()
	mut prev_d := []f64{}
	mut prev_sigma := 0.0
	for i := 0; i + 1 < sigmas.len; i++ {
		s := sigmas[i]
		sn := sigmas[i + 1]
		x = dpmpp_2m_step_f64(x, x0, prev_d, s, sn, prev_sigma) or { panic(err) }
		prev_d = x0.clone()
		prev_sigma = s
	}
	for j := 0; j < x0.len; j++ {
		assert math.abs(x[j] - x0[j]) < 1e-12, 'DPM++ 2M drifted at ${j}: ${x[j]} vs ${x0[j]}'
	}

	// Verify UniPC matches exact x0 on constant velocity as well.
	mut xu := eps.clone()
	prev_d = []f64{}
	prev_sigma = 0.0
	for i := 0; i + 1 < sigmas.len; i++ {
		s := sigmas[i]
		sn := sigmas[i + 1]
		xu = unipc_step_f64(xu, x0, prev_d, s, sn, prev_sigma) or { panic(err) }
		prev_d = x0.clone()
		prev_sigma = s
	}
	for j := 0; j < x0.len; j++ {
		assert math.abs(xu[j] - x0[j]) < 1e-12, 'UniPC drifted at ${j}: ${xu[j]} vs ${x0[j]}'
	}
}

fn test_unipc_p2_log_snr_exact_and_boundaries() {
	// Linear in log-SNR: d(sigma) = a + b * lambda, where lambda = -ln(sigma).
	a := 1.4
	b := -0.75
	d_lam := fn [a, b] (s f64) f64 {
		return a + b * (-math.log(s))
	}
	// Test both standard step (|h| >= 1e-3) and small step (|h| < 1e-3, Taylor branch).
	cases := [
		[0.95, 0.70, 0.45],
		[0.8006, 0.8003, 0.8000],
	]
	for c in cases {
		sp, sc, sn := c[0], c[1], c[2]
		h := math.log(sc / sn)
		lam := -math.log(sc)
		ar := sn / sc
		want := ar * 2.1 + (1.0 - ar) * (a + b * lam) + b * (h - 1.0 + ar)
		got := unipc_step_f64([2.1], [d_lam(sc)], [d_lam(sp)], sc, sn, sp) or { panic(err) }
		assert !math.is_nan(got[0]) && !math.is_inf(got[0], 0)
		assert math.abs(got[0] - want) < 1e-12, 'UniP-2 log-SNR linear drift (${sc}->${sn}): ${got[0]} vs ${want}'
		if h > 0.1 {
			// Verify UniP-2 is genuinely distinct from sigma-space dpmpp_2m_step_f64.
			dpm := dpmpp_2m_step_f64([2.1], [d_lam(sc)], [d_lam(sp)], sc, sn, sp) or { panic(err) }
			assert math.abs(got[0] - dpm[0]) > 1e-4, 'expected UniP-2 to differ from DPM++ 2M on d(lambda): ${got[0]} vs ${dpm[0]}'
		}
	}
	// First step without history falls back to exact 1st-order UniP-1.
	got1 := unipc_step_f64([2.0], [0.5], []f64{}, 0.8, 0.4, 0.0) or { panic(err) }
	assert math.abs(got1[0] - (0.5 * 2.0 + 0.5 * 0.5)) < 1e-12
	// Terminal sigma_next == 0.0 returns denoised; sigma_next == sigma returns sample.
	term := unipc_step_f64([2.0], [0.75], [0.25], 0.4, 0.0, 0.8) or { panic(err) }
	assert term == [0.75]
	same := unipc_step_f64([2.0], [0.75], [0.25], 0.4, 0.4, 0.8) or { panic(err) }
	assert same == [2.0]
	// Error guards.
	mut rejected := false
	unipc_step_f64([1.0], [1.0, 2.0], []f64{}, 0.8, 0.4, 0.0) or { rejected = true }
	assert rejected
	rejected = false
	unipc_step_f64([1.0], [1.0], []f64{}, 0.4, 0.8, 0.0) or { rejected = true }
	assert rejected
	rejected = false
	unipc_step_f64([1.0], [1.0], []f64{}, math.nan(), 0.4, 0.0) or { rejected = true }
	assert rejected
	rejected = false
	unipc_step_f64([1.0], [1.0], []f64{}, 0.8, -0.1, 0.0) or { rejected = true }
	assert rejected
}

fn test_cfg_combine_and_rescale() {
	uncond := [0.0, 0.0, 0.0, 0.0]
	cond := [1.0, -1.0, 2.0, -2.0]
	pure_cfg := cfg_combine_f64(uncond, cond, 3.0, 0.0) or { panic(err) }
	for i := 0; i < cond.len; i++ {
		assert math.abs(pure_cfg[i] - 3.0 * cond[i]) < 1e-12
	}
	// With rescale_phi = 1.0, std matches cond's std exactly.
	rescaled := cfg_combine_f64(uncond, cond, 3.0, 1.0) or { panic(err) }
	std_cond := slice_std_f64(cond)
	std_rescaled := slice_std_f64(rescaled)
	assert math.abs(std_rescaled - std_cond) < 1e-12
}

fn test_euler_a_heun_pc_unipc_bh2_and_dpmpp_2m_sde() {
	// 1. Heun predictor-corrector reduces to Euler at terminal sigma_next=0.0.
	x_h := [1.5, -0.5]
	v1 := [2.0, -4.0]
	v2_ignored := [999.0, -999.0]
	ht := heun_predictor_corrector_step_f64(x_h, v1, v2_ignored, 0.5, 0.0) or { panic(err) }
	eu := flow_euler_step_f64(x_h, v1, 0.5, 0.0) or { panic(err) }
	assert ht == eu

	// 2. Euler-A reduces to Euler when eta=0, adds exact sigma_up * noise when eta>0.
	noise := [1.0, -2.0]
	ea0 := euler_a_step_f64(x_h, v1, 1.0, 0.5, noise, 0.0) or { panic(err) }
	eu0 := flow_euler_step_f64(x_h, v1, 1.0, 0.5) or { panic(err) }
	assert ea0 == eu0

	ea1 := euler_a_step_f64(x_h, v1, 1.0, 0.5, noise, 1.0) or { panic(err) }
	expected_up := math.sqrt(0.25 * (1.0 - 0.25) / 1.0)
	expected_down := math.sqrt(0.25 - expected_up * expected_up)
	for i := 0; i < 2; i++ {
		want := x_h[i] + (expected_down - 1.0) * v1[i] + expected_up * noise[i]
		assert math.abs(ea1[i] - want) < 1e-12, 'euler_a mismatch at ${i}: ${ea1[i]} vs ${want}'
	}

	// Reject negative eta or noise length mismatch.
	mut ea_bad := false
	euler_a_step_f64(x_h, v1, 1.0, 0.5, noise, -0.5) or { ea_bad = true }
	assert ea_bad
	ea_bad = false
	euler_a_step_f64(x_h, v1, 1.0, 0.5, [1.0], 1.0) or { ea_bad = true }
	assert ea_bad

	// 3. UniC-2 (BH2) corrector is exact on quadratic trajectory d(s) = a + b*s + c*s^2
	//    under the exact rectified-flow 1/s^2 ODE d/ds(x/s) = -d(s)/s^2.
	s_prev := 0.9
	s_cur := 0.7
	s_next := 0.4
	d_fn := fn (s f64) f64 {
		return 1.2 - 2.5 * s + 3.0 * s * s
	}
	// Exact integral of (a + b*s + c*s^2)/s^2 over [s_next, s_cur]:
	//   a*(1/s_next - 1/s_cur) + b*ln(s_cur/s_next) + c*(s_cur - s_next)
	rf_int := 1.2 * (1.0 / s_next - 1.0 / s_cur) + (-2.5) * math.log(s_cur / s_next) +
		3.0 * (s_cur - s_next)
	alpha_r := s_next / s_cur
	want_u := alpha_r * 2.0 + s_next * rf_int
	got_u := unipc_corrector_step_f64([2.0], [d_fn(s_cur)], [d_fn(s_prev)], [d_fn(s_next)],
		s_cur, s_next, s_prev) or { panic(err) }
	assert math.abs(got_u[0] - want_u) < 1e-12, 'UniC-2 BH2 RF quadratic drift: ${got_u[0]} vs ${want_u}'

	// 3b. DPM++ 2M and first-step UniC are exact on linear d(s) = a + b*s under 1/s^2 RF ODE
	//     and cross-check the Taylor branch (|eps| < 0.25) vs closed-form branch.
	d_lin := fn (s f64) f64 {
		return 1.5 - 2.2 * s
	}
	for pair in [[0.8, 0.75, 0.9], [0.8, 0.35, 0.95]] {
		sc, sn, sp := pair[0], pair[1], pair[2]
		rf_lin := 1.5 * (1.0 / sn - 1.0 / sc) + (-2.2) * math.log(sc / sn)
		want_lin := (sn / sc) * 1.7 + sn * rf_lin
		got_dpm := dpmpp_2m_step_f64([1.7], [d_lin(sc)], [d_lin(sp)], sc, sn, sp) or { panic(err) }
		assert math.abs(got_dpm[0] - want_lin) < 1e-12, 'DPM++ 2M RF linear drift (${sc}->${sn}): ${got_dpm[0]} vs ${want_lin}'
		got_uc1 := unipc_corrector_step_f64([1.7], [d_lin(sc)], []f64{}, [d_lin(sn)], sc, sn, 0.0) or {
			panic(err)
		}
		assert math.abs(got_uc1[0] - want_lin) < 1e-12, 'UniC-1 RF linear drift (${sc}->${sn}): ${got_uc1[0]} vs ${want_lin}'
	}

	// 3c. Verify exact RF 1/s^2 quadrature error drops sharply vs high-step RF reference
	//     on non-polynomial d(s) = cos(2*s) + 0.5*exp(-s) from s=1.0 to s=0.1,
	//     and confirm 2nd-order convergence rate as step count doubles.
	d_np := fn (s f64) f64 {
		return math.cos(2.0 * s) + 0.5 * math.exp(-s)
	}
	// Reference: 20000-step midpoint quadrature of d(s)/s^2 over [0.1, 1.0].
	n_ref := 20000
	mut ref_int := 0.0
	ds_ref := (1.0 - 0.1) / f64(n_ref)
	for i := 0; i < n_ref; i++ {
		sm := 0.1 + (f64(i) + 0.5) * ds_ref
		ref_int += (d_np(sm) / (sm * sm)) * ds_ref
	}
	x_exact_end := 0.1 * 1.0 + 0.1 * ref_int
	n_steps := 16
	mut grid := []f64{len: n_steps + 1}
	for i := 0; i <= n_steps; i++ {
		grid[i] = 1.0 - f64(i) * (0.9 / f64(n_steps))
	}
	mut x_eu := [1.0]
	mut x_d2 := [1.0]
	mut x_uc := [1.0]
	mut prev_d_rf := []f64{}
	mut prev_s_rf := 0.0
	for i := 0; i < n_steps; i++ {
		sc, sn := grid[i], grid[i + 1]
		dc, dn := [d_np(sc)], [d_np(sn)]
		x_eu = [(sn / sc) * x_eu[0] + (1.0 - sn / sc) * dc[0]]
		x_d2 = dpmpp_2m_step_f64(x_d2, dc, prev_d_rf, sc, sn, prev_s_rf) or { panic(err) }
		x_uc = unipc_corrector_step_f64(x_uc, dc, prev_d_rf, dn, sc, sn, prev_s_rf) or { panic(err) }
		prev_d_rf = dc.clone()
		prev_s_rf = sc
	}
	err_eu := math.abs(x_eu[0] - x_exact_end)
	err_d2 := math.abs(x_d2[0] - x_exact_end)
	err_uc := math.abs(x_uc[0] - x_exact_end)
	assert err_d2 < err_eu * 0.1, 'expected RF DPM++ 2M (${err_d2}) to beat Euler (${err_eu})'
	assert err_uc < err_d2 * 0.25, 'expected RF UniC-2 BH2 (${err_uc}) to beat DPM++ 2M (${err_d2})'

	// 4. DPM++ 2M SDE: exact constant-velocity convergence (eta=0) for both midpoint and heun,
	//    exact stochastic amplitude (eta=1), and terminal sigma_next=0 return.
	x0 := [2.5, -1.25]
	eps := [-1.0, 3.0]
	sigmas := build_flow_match_turbo_sigmas(8) or { panic(err) }
	for solver in ['midpoint', 'heun'] {
		mut xs := eps.clone()
		mut prev_d := []f64{}
		mut prev_s := 0.0
		for i := 0; i + 1 < sigmas.len; i++ {
			xs = dpmpp_2m_sde_step_f64(xs, x0, prev_d, sigmas[i], sigmas[i + 1], prev_s,
				[]f64{}, 0.0, solver) or { panic(err) }
			prev_d = x0.clone()
			prev_s = sigmas[i]
		}
		for j := 0; j < 2; j++ {
			assert math.abs(xs[j] - x0[j]) < 1e-12, 'dpmpp_2m_sde(${solver}) drifted: ${xs[j]} vs ${x0[j]}'
		}
	}
	ns := sde_noise_scale_f64(0.8, 0.4, 1.0)
	assert ns > 0.0
	sde_no_noise := dpmpp_2m_sde_step_f64(x_h, x0, x0, 0.8, 0.4, 0.95, [0.0, 0.0], 1.0,
		'midpoint') or { panic(err) }
	sde_with_noise := dpmpp_2m_sde_step_f64(x_h, x0, x0, 0.8, 0.4, 0.95, [1.0, -1.0], 1.0,
		'midpoint') or { panic(err) }
	assert math.abs((sde_with_noise[0] - sde_no_noise[0]) - ns) < 1e-12
	assert math.abs((sde_with_noise[1] - sde_no_noise[1]) + ns) < 1e-12

	// Reject unknown solver_type.
	mut sde_bad := false
	dpmpp_2m_sde_step_f64(x_h, x0, []f64{}, 0.8, 0.4, 0.0, []f64{}, 0.0, 'bogus') or {
		sde_bad = true
	}
	assert sde_bad

	// Reject NaN/Inf in DDIM beta bounds and mismatched prev_denoised in DPM++ 2M / SDE.
	if _ := build_ddim_sigmas(10, math.nan(), 0.012, 1000) {
		assert false, 'expected NaN beta_start rejection'
	}
	if _ := build_ddim_sigmas(10, 0.00085, math.inf(1), 1000) {
		assert false, 'expected Inf beta_end rejection'
	}
	if _ := dpmpp_2m_step_f64(x_h, x0, [1.0], 0.8, 0.4, 0.95) {
		assert false, 'expected prev_denoised length mismatch rejection'
	}
	if _ := dpmpp_2m_sde_step_f64(x_h, x0, [1.0], 0.8, 0.4, 0.95, []f64{}, 0.0, 'midpoint') {
		assert false, 'expected SDE prev_denoised length mismatch rejection'
	}
	// Terminal sigma_next=0 returns exact denoised in dpmpp_2m_step_f64.
	term := dpmpp_2m_step_f64(x_h, x0, []f64{}, 0.5, 0.0, 0.0) or { panic(err) }
	assert term == x0

	// Negative dynamic_mu actually shifts flow-match schedule instead of falling back to shift.
	fm_neg := build_flow_match_sigmas(8, 1.0, -0.8) or { panic(err) }
	fm_zero := build_flow_match_sigmas(8, 1.0, 0.0) or { panic(err) }
	assert fm_neg[4] < fm_zero[4]

	// convert_pred_to_x0_f64 exact algebraic oracles for eps, flow, and v_prediction.
	s_val := 1.5
	x0_true := [2.0, -1.0]
	eps_true := [-0.5, 3.0]
	sample_s := [x0_true[0] + s_val * eps_true[0], x0_true[1] + s_val * eps_true[1]]
	got_eps := convert_pred_to_x0_f64(sample_s, eps_true, s_val, .eps) or { panic(err) }
	assert math.abs(got_eps[0] - x0_true[0]) < 1e-12 && math.abs(got_eps[1] - x0_true[1]) < 1e-12
	got_flow := convert_pred_to_x0_f64([0.4 * x0_true[0] + 0.6 * eps_true[0],
		0.4 * x0_true[1] + 0.6 * eps_true[1]],
		[eps_true[0] - x0_true[0], eps_true[1] - x0_true[1]], 0.6, .flow) or { panic(err) }
	assert math.abs(got_flow[0] - x0_true[0]) < 1e-12 && math.abs(got_flow[1] - x0_true[1]) < 1e-12
	inv_sd := 1.0 / math.sqrt(1.0 + s_val * s_val)
	v_true := [(eps_true[0] - s_val * x0_true[0]) * inv_sd,
		(eps_true[1] - s_val * x0_true[1]) * inv_sd]
	got_v := convert_pred_to_x0_f64(sample_s, v_true, s_val, .v_prediction) or { panic(err) }
	assert math.abs(got_v[0] - x0_true[0]) < 1e-12 && math.abs(got_v[1] - x0_true[1]) < 1e-12

	// Trailing schedule builder (Lightning/Hyper-SD spacing).
	base_s := build_flow_match_sigmas(100, 1.0, 0.0) or { panic(err) }
	tr4 := build_trailing_sigmas(4, base_s) or { panic(err) }
	assert_strictly_descending(tr4, 5, 'trailing_4')
	assert math.abs(tr4[0] - base_s[0]) < 1e-12
	assert math.abs(tr4[1] - base_s[25]) < 1e-12
	assert math.abs(tr4[2] - base_s[50]) < 1e-12
	assert math.abs(tr4[3] - base_s[75]) < 1e-12
}

fn test_slerp_noise_f32_exact_endpoints_norm_and_guards() {
	main_n := philox_randn_f32(u64(42), 1024)
	var_n := philox_randn_f32(u64(999), 1024)

	// Endpoints are bit-exact identical.
	z0 := slerp_noise_f32(main_n, var_n, f32(0.0))!
	assert z0 == main_n
	z1 := slerp_noise_f32(main_n, var_n, f32(1.0))!
	assert z1 == var_n

	// Intermediate strengths preserve main L2 norm within 1e-5 and rotate monotonically.
	mut main_norm_sq := 0.0
	for v in main_n {
		main_norm_sq += f64(v) * f64(v)
	}
	main_norm := math.sqrt(main_norm_sq)
	for frac in [f32(0.25), f32(0.5), f32(0.75)] {
		mixed := slerp_noise_f32(main_n, var_n, frac)!
		mut norm_sq := 0.0
		for v in mixed {
			norm_sq += f64(v) * f64(v)
		}
		rel := math.abs(math.sqrt(norm_sq) - main_norm) / main_norm
		assert rel < 1e-5, 'slerp norm drift=${rel} at strength=${frac}'
	}

	// Orthogonal unit vectors oracle at t=0.5 -> [sqrt(0.5), sqrt(0.5)].
	ortho := slerp_noise_f32([f32(1.0), 0.0], [f32(0.0), 1.0], f32(0.5))!
	s2 := math.sqrt(0.5)
	assert math.abs(f64(ortho[0]) - s2) < 1e-6 && math.abs(f64(ortho[1]) - s2) < 1e-6

	// Collinear and antipodal vectors remain finite and norm-preserving.
	same := slerp_noise_f32([f32(3.0), 4.0], [f32(6.0), 8.0], f32(0.5))!
	assert math.abs(math.sqrt(f64(same[0]) * f64(same[0]) + f64(same[1]) * f64(same[1])) - 5.0) < 1e-5
	anti := slerp_noise_f32([f32(3.0), 0.0], [f32(-3.0), 0.0], f32(0.5))!
	assert math.abs(math.sqrt(f64(anti[0]) * f64(anti[0]) + f64(anti[1]) * f64(anti[1])) - 3.0) < 1e-5

	// mix_initial_noise_f32 matches philox when disabled.
	assert mix_initial_noise_f32(u64(42), -1, 0, f32(0.5), 64)! == philox_randn_f32(u64(42), 64)
	assert mix_initial_noise_f32(u64(42), 999, 0, f32(0.0), 64)! == philox_randn_f32(u64(42), 64)

	// Default-DENY invalid inputs.
	if _ := slerp_noise_f32(main_n, var_n, f32(-0.1)) {
		assert false, 'expected negative strength rejection'
	}
	if _ := slerp_noise_f32(main_n, var_n, f32(1.1)) {
		assert false, 'expected >1 strength rejection'
	}
	if _ := slerp_noise_f32(main_n, [f32(1.0)], f32(0.5)) {
		assert false, 'expected length mismatch rejection'
	}
	if _ := slerp_noise_f32([f32(math.nan()), 0.0], [f32(0.0), 1.0], f32(0.5)) {
		assert false, 'expected NaN input rejection'
	}
}

fn test_slerp_noise_f32_kahan_near_singular_precision_and_guards() {
	// Near-0 and near-pi angles where acos(cos_theta) suffers severe FP64 cancellation.
	angles := [1e-8, 1e-6, 1e-4, math.pi - 1e-6, math.pi - 1e-8]
	ts := [f32(0.1), f32(0.25), f32(0.5), f32(0.75), f32(0.9)]
	u0 := [f32(1.0), 0.0]
	for theta in angles {
		u1 := if theta <= math.pi * 0.5 {
			[f32(math.cos(theta)), f32(math.sin(theta))]
		} else {
			delta := math.pi - theta
			[f32(-math.cos(delta)), f32(math.sin(delta))]
		}
		// Independent 2D exact angle oracle derived directly from represented f32 inputs.
		theta_eff := math.atan2(f64(u1[1]), f64(u1[0]))
		assert theta_eff > 0.0 && theta_eff < math.pi
		mut prev_angle := -1.0
		for t_f32 in ts {
			out := slerp_noise_f32(u0, u1, t_f32)!
			t := f64(t_f32)
			ref_x := math.cos(t * theta_eff)
			ref_y := math.sin(t * theta_eff)
			got_x := f64(out[0])
			got_y := f64(out[1])
			assert !math.is_nan(got_x) && !math.is_inf(got_x, 0)
			assert !math.is_nan(got_y) && !math.is_inf(got_y, 0)
			// Unit-norm preservation.
			norm := math.sqrt(got_x * got_x + got_y * got_y)
			assert math.abs(norm - 1.0) < 1e-6, 'theta=${theta} t=${t}: norm=${norm}'
			// Component accuracy against independent exact trig oracle (relative for tiny y).
			assert math.abs(got_x - ref_x) < 1e-6, 'theta=${theta} t=${t}: got_x=${got_x} ref_x=${ref_x}'
			y_tol := math.max(1e-12, math.abs(ref_y) * 1e-6)
			assert math.abs(got_y - ref_y) <= y_tol, 'theta=${theta} t=${t}: got_y=${got_y} ref_y=${ref_y}'
			// Strict angle monotonicity across t in (0, 1).
			got_angle := math.atan2(got_y, got_x)
			assert got_angle > prev_angle, 'theta=${theta} t=${t}: non-monotonic angle ${got_angle} <= ${prev_angle}'
			prev_angle = got_angle
		}
	}
	// Reject NaN/Inf inputs and strength, plus f32 output overflow in rotated norm.
	if _ := slerp_noise_f32([f32(math.inf(1)), 0.0], [f32(0.0), 1.0], f32(0.5)) {
		assert false, 'expected +Inf input rejection'
	}
	if _ := slerp_noise_f32([f32(math.inf(-1)), 0.0], [f32(0.0), 1.0], f32(0.5)) {
		assert false, 'expected -Inf input rejection'
	}
	if _ := slerp_noise_f32([f32(1.0), 0.0], [f32(0.0), 1.0], f32(math.nan())) {
		assert false, 'expected NaN strength rejection'
	}
	if _ := slerp_noise_f32([f32(1.0), 0.0], [f32(0.0), 1.0], f32(math.inf(1))) {
		assert false, 'expected +Inf strength rejection'
	}
	if _ := slerp_noise_f32([f32(3e38), f32(3e38)], [f32(3e38), f32(-3e38)], f32(0.5)) {
		assert false, 'expected f32 overflow rejection'
	}

	// Oblique 3D near-antipodal vectors with unequal norms (norm0 != norm1) preserve norm0.
	base3 := [0.48, -0.64, 0.60] // Exact unit vector (0.2304 + 0.4096 + 0.36 = 1.0).
	orth3 := [0.80, 0.60, 0.0] // Orthogonal unit vector (dot = 0.384 - 0.384 = 0.0).
	d3 := 2e-5
	scale0 := 5.0
	scale1 := 1.7
	ob0 := [f32(scale0 * base3[0]), f32(scale0 * base3[1]), f32(scale0 * base3[2])]
	ob1 := [
		f32(scale1 * (-math.cos(d3) * base3[0] + math.sin(d3) * orth3[0])),
		f32(scale1 * (-math.cos(d3) * base3[1] + math.sin(d3) * orth3[1])),
		f32(scale1 * (-math.cos(d3) * base3[2] + math.sin(d3) * orth3[2])),
	]
	mut ob0_sq := 0.0
	mut ob1_sq := 0.0
	mut ob_dot := 0.0
	for i := 0; i < 3; i++ {
		a := f64(ob0[i])
		b := f64(ob1[i])
		ob0_sq += a * a
		ob1_sq += b * b
		ob_dot += a * b
	}
	ob0_norm := math.sqrt(ob0_sq)
	ob1_norm := math.sqrt(ob1_sq)
	// Derive exact span normal and angle directly from the represented f32 inputs.
	cx := f64(ob0[1]) * f64(ob1[2]) - f64(ob0[2]) * f64(ob1[1])
	cy := f64(ob0[2]) * f64(ob1[0]) - f64(ob0[0]) * f64(ob1[2])
	cz := f64(ob0[0]) * f64(ob1[1]) - f64(ob0[1]) * f64(ob1[0])
	cnorm := math.sqrt(cx * cx + cy * cy + cz * cz)
	assert cnorm > 0.0
	theta_ob := math.atan2(cnorm, ob_dot)
	assert math.pi - theta_ob > 1e-6 && math.pi - theta_ob < 1e-4
	nx, ny, nz := cx / cnorm, cy / cnorm, cz / cnorm
	for t_f32 in [f32(0.25), f32(0.5), f32(0.75)] {
		got3 := slerp_noise_f32(ob0, ob1, t_f32)!
		mut g_sq := 0.0
		mut g_dot0 := 0.0
		for i := 0; i < 3; i++ {
			gv := f64(got3[i])
			assert !math.is_nan(gv) && !math.is_inf(gv, 0)
			g_sq += gv * gv
			g_dot0 += gv * (f64(ob0[i]) / ob0_norm)
		}
		rel_n := math.abs(math.sqrt(g_sq) - ob0_norm) / ob0_norm
		assert rel_n < 1e-6, 'oblique 3D near-antipodal norm drift=${rel_n} at t=${t_f32}'
		oop := math.abs(f64(got3[0]) * nx + f64(got3[1]) * ny + f64(got3[2]) * nz) / ob0_norm
		assert oop < 1e-6, 'oblique 3D output left represented plane: ${oop}'
		ref_cos := math.cos(f64(t_f32) * theta_ob)
		assert math.abs(g_dot0 / ob0_norm - ref_cos) < 1e-6, 'oblique 3D angle mismatch at t=${t_f32}: got=${g_dot0 / ob0_norm} ref=${ref_cos}'
	}
	assert ob1_norm > 0.0

	// Continuity across the delta = 1e-4 branch boundary (Gram-Schmidt vs general Kahan).
	d_lo := 0.99e-4
	d_hi := 1.01e-4
	v_lo := [f32(-math.cos(d_lo)), f32(math.sin(d_lo))]
	v_hi := [f32(-math.cos(d_hi)), f32(math.sin(d_hi))]
	for t_f32 in [f32(0.25), f32(0.5), f32(0.75)] {
		o_lo := slerp_noise_f32(u0, v_lo, t_f32)!
		o_hi := slerp_noise_f32(u0, v_hi, t_f32)!
		diff_x := math.abs(f64(o_lo[0]) - f64(o_hi[0]))
		diff_y := math.abs(f64(o_lo[1]) - f64(o_hi[1]))
		assert diff_x < 5e-6 && diff_y < 5e-6, 'branch discontinuity at t=${t_f32}: dx=${diff_x} dy=${diff_y}'
	}
}

// Test: test_beta_sgm_uniform_normal_schedulers
// Purpose: Verify beta, sgm_uniform, and normal sigma schedules are finite, strictly decreasing,
// and match expected endpoint conventions (sigma_max start, 0.0 end).
// Invariants: len == steps + 1, finite values, s[i] > s[i+1], s[steps] == 0.0.
fn test_beta_sgm_uniform_normal_schedulers() {
	table := build_base_sigma_table(0.00085, 0.012, 1000) or { panic(err) }
	sigma_min := table[0]
	sigma_max := table[table.len - 1]
	for kind in [SchedulerKind.beta, .sgm_uniform, .normal] {
		for steps in [1, 4, 12, 30] {
			s := build_sigmas(kind, steps, 1024) or { panic(err) }
			assert s.len == steps + 1
			assert s[steps] == 0.0
			assert math.abs(s[0] - sigma_max) < 1e-9, '${kind} steps=${steps} s[0]=${s[0]} != ${sigma_max}'
			for i := 0; i < steps; i++ {
				assert !math.is_nan(s[i]) && !math.is_inf(s[i], 0)
				assert s[i] > s[i + 1], '${kind} steps=${steps} not strictly decreasing at ${i}: ${s[i]} <= ${s[i + 1]}'
			}
		}
	}
	// normal hits sigma_min on its last non-zero step; sgm_uniform stays strictly above sigma_min.
	n12 := build_sigmas(.normal, 12, 1024) or { panic(err) }
	s12 := build_sigmas(.sgm_uniform, 12, 1024) or { panic(err) }
	b12 := build_sigmas(.beta, 12, 1024) or { panic(err) }
	assert math.abs(n12[11] - sigma_min) < 1e-9
	assert s12[11] > sigma_min
	// Schedules must be mathematically distinct at interior steps.
	assert math.abs(s12[6] - n12[6]) > 1e-4
	assert math.abs(b12[6] - n12[6]) > 1e-4
	// Default-DENY invalid parameters.
	if _ := build_beta_sigmas(0, 0.6, 0.6) {
		assert false, 'expected steps=0 error'
	}
	if _ := build_beta_sigmas(8, 0.0, 0.6) {
		assert false, 'expected alpha=0 error'
	}
	if _ := build_sgm_uniform_sigmas(-1) {
		assert false, 'expected negative steps error'
	}
	if _ := build_normal_sigmas(1001) {
		assert false, 'expected steps>1000 error'
	}
}

fn test_compute_dynamic_mu_signed_zero_boundary() {
	neg_zero := math.copysign(0.0, -1.0)
	got := compute_dynamic_mu(-1, 0, 1, neg_zero, 0.0)
	assert got == 0.0
	assert (math.f64_bits(got) >> 63) == u64(1), 'expected -0.0 preservation when mu == max_shift (+0.0)'
}
