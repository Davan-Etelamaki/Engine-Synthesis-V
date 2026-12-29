// Scope: End-to-end analytical proofs for all 7 selectable diffusion samplers in live
//        runtime coordinates and independent external specification checks for presets.
// Targets: build_sigmas, multi_init_latent_for_arch, convert_pred_to_x0_f64, ddim_ve_vp_scales,
//          dpmpp_2m_coeffs, flow_euler_step_f64, euler_a_step_f64, heun_predictor_corrector_step_f64,
//          dpmpp_2m_step_f64, dpmpp_2m_sde_step_f64, unipc_step_f64, unipc_corrector_step_f64, and model configs.
module integration

import math
import diffusion.core
import diffusion.cpu_arch
import diffusion.cpu_arch_te
import diffusion.gpu_pipeline

const proof_oracle_x0 = [0.75, -1.25, 0.4, 2.1, -0.6, 0.0, 1.35, -0.95]

fn proof_f64_from_f32(xs []f32) []f64 {
	mut out := []f64{len: xs.len}
	for i, v in xs {
		out[i] = f64(v)
	}
	return out
}

fn proof_max_abs_err(got []f64, want []f64) f64 {
	assert got.len == want.len
	mut mx := 0.0
	for i := 0; i < got.len; i++ {
		d := math.abs(got[i] - want[i])
		if d > mx {
			mx = d
		}
	}
	return mx
}

fn proof_assert_all_finite_bounded(xs []f64, bound f64, label string) {
	for i, v in xs {
		assert !math.is_nan(v) && !math.is_inf(v, 0), '${label}: non-finite at ${i}: ${v}'
		assert math.abs(v) < bound, '${label}: exploded at ${i}: |${v}| >= ${bound}'
	}
}

fn proof_oracle_pred(sample []f64, x0 []f64, sigma f64, pred_type core.PredictionType) []f64 {
	mut out := []f64{len: sample.len}
	match pred_type {
		.eps, .flow {
			for i := 0; i < sample.len; i++ {
				out[i] = (sample[i] - x0[i]) / sigma
			}
		}
		.v_prediction {
			a := 1.0 / (1.0 + sigma * sigma)
			sqrt_a := math.sqrt(a)
			sqrt_1ma := math.sqrt(1.0 - a)
			for i := 0; i < sample.len; i++ {
				eps := (sample[i] - x0[i]) / sigma
				out[i] = sqrt_a * eps - sqrt_1ma * x0[i]
			}
		}
	}
	return out
}

fn proof_run_sampler_loop(sampler core.SamplerKind, arch core.DiffusionArch, sched core.SchedulerKind, pred_type core.PredictionType, steps int, eta f64, seed u64) !([]f64, []f64) {
	sigmas := core.build_sigmas(sched, steps, 1024)!
	x0_f32 := [f32(0.75), f32(-1.25), f32(0.4), f32(2.1), f32(-0.6), f32(0.0), f32(1.35), f32(-0.95)]
	x0 := proof_f64_from_f32(x0_f32)
	is_flow := arch != .sd15 && arch != .sdxl
	noise_f32 := core.philox_randn_f32(seed, x0.len)
	mut x_init_f32 := gpu_pipeline.multi_init_latent_for_arch(arch, x0_f32, noise_f32, sigmas[0], true)!
	mut x := proof_f64_from_f32(x_init_f32)
	mut prev_d := []f64{}
	mut sigma_prev := 0.0

	for i := 0; i < steps; i++ {
		sigma := sigmas[i]
		sigma_next := sigmas[i + 1]
		pred := proof_oracle_pred(x, x0, sigma, pred_type)
		denoised := core.convert_pred_to_x0_f64(x, pred, sigma, pred_type)!
		// Exact velocity/epsilon derivative dx/dsigma for ODE solvers.
		mut deriv := []f64{len: x.len}
		for j := 0; j < x.len; j++ {
			deriv[j] = (x[j] - denoised[j]) / sigma
		}
		step_noise := proof_f64_from_f32(core.philox_randn_f32(seed + u64(i + 1) * 97, x.len))

		match sampler {
			.euler {
				x = core.flow_euler_step_f64(x, deriv, sigma, sigma_next)!
			}
			.euler_a {
				x = core.euler_a_step_f64(x, deriv, sigma, sigma_next, step_noise, eta)!
			}
			.heun {
				x_pred := core.flow_euler_step_f64(x, deriv, sigma, sigma_next)!
				mut deriv_next := deriv.clone()
				if sigma_next > 0.0 {
					pred_next := proof_oracle_pred(x_pred, x0, sigma_next, pred_type)
					den_next := core.convert_pred_to_x0_f64(x_pred, pred_next, sigma_next, pred_type)!
					for j := 0; j < x.len; j++ {
						deriv_next[j] = (x_pred[j] - den_next[j]) / sigma_next
					}
				}
				x = core.heun_predictor_corrector_step_f64(x, deriv, deriv_next, sigma, sigma_next)!
			}
			.dpmpp_2m {
				// Verify coefficient invariant b1 + b2 == 1.0 in live loop.
				_, b1, b2 := core.dpmpp_2m_coeffs(sigma, sigma_next, sigma_prev)
				assert math.abs((b1 + b2) - 1.0) < 1e-12
				x = core.dpmpp_2m_step_f64(x, denoised, prev_d, sigma, sigma_next, sigma_prev)!
				prev_d = denoised.clone()
			}
			.dpmpp_2m_sde {
				if eta > 0.0 && sigma_next > 0.0 {
					assert core.sde_noise_scale_f64(sigma, sigma_next, eta) > 0.0
				}
				x = core.dpmpp_2m_sde_step_f64(x, denoised, prev_d, sigma, sigma_next, sigma_prev,
					step_noise, eta, 'midpoint')!
				prev_d = denoised.clone()
			}
			.unipc {
				x_pred := core.unipc_step_f64(x, denoised, prev_d, sigma, sigma_next, sigma_prev)!
				if sigma_next > 0.0 {
					pred_next := proof_oracle_pred(x_pred, x0, sigma_next, pred_type)
					den_next := core.convert_pred_to_x0_f64(x_pred, pred_next, sigma_next, pred_type)!
					x = core.unipc_corrector_step_f64(x, denoised, prev_d, den_next, sigma, sigma_next,
						sigma_prev)!
				} else {
					x = x_pred.clone()
				}
				prev_d = denoised.clone()
			}
			.ddim {
				ab_t, ab_n, sqrt_ab_t, inv_sqrt_ab_n := gpu_pipeline.ddim_ve_vp_scales(sigma, sigma_next)!
				assert !is_flow || sigma <= 1.0 + 1e-6
				c_x := math.sqrt(f64(ab_n) / f64(ab_t))
				c_eps := math.sqrt(math.max(1.0 - f64(ab_n), 0.0)) -
					c_x * math.sqrt(math.max(1.0 - f64(ab_t), 0.0))
				mut x_next := []f64{len: x.len}
				for j := 0; j < x.len; j++ {
					x_vp := f64(sqrt_ab_t) * x[j]
					x_vp_next := c_x * x_vp + c_eps * deriv[j]
					x_next[j] = f64(inv_sqrt_ab_n) * x_vp_next
				}
				x = x_next.clone()
			}
		}
		sigma_prev = sigma
	}
	return x, x0
}

fn test_proof_all_7_samplers_deterministic_and_stochastic_live_coords() {
	all_samplers := [
		core.SamplerKind.euler,
		core.SamplerKind.euler_a,
		core.SamplerKind.heun,
		core.SamplerKind.dpmpp_2m,
		core.SamplerKind.dpmpp_2m_sde,
		core.SamplerKind.unipc,
		core.SamplerKind.ddim,
	]
	assert all_samplers.len == 7

	// Deterministic VE (eps & v_prediction) and flow paths must recover exact x0 < 1e-3.
	for sampler in all_samplers {
		// SD1.5 VE coordinate path with eps prediction on Karras schedule.
		got_eps, want_eps := proof_run_sampler_loop(sampler, .sd15, .karras, .eps, 12, 0.0, 42)!
		err_eps := proof_max_abs_err(got_eps, want_eps)
		assert err_eps < 1e-3, 'sampler=${sampler} eps max_abs=${err_eps}'

		// SDXL VE coordinate path with v_prediction on DDIM schedule.
		got_v, want_v := proof_run_sampler_loop(sampler, .sdxl, .ddim, .v_prediction, 12, 0.0, 99)!
		err_v := proof_max_abs_err(got_v, want_v)
		assert err_v < 1e-3, 'sampler=${sampler} v_prediction max_abs=${err_v}'

		// Flow-matching coordinate path (Qwen/Flux) with velocity v = x1 - x0.
		got_f, want_f := proof_run_sampler_loop(sampler, .qwen_image_21, .flow_match, .flow, 10,
			0.0, 7)!
		err_f := proof_max_abs_err(got_f, want_f)
		assert err_f < 1e-3, 'sampler=${sampler} flow max_abs=${err_f}'
	}

	// Stochastic eta=1.0 paths must remain finite, non-exploding, and differ from det before final step.
	stochastic := [core.SamplerKind.euler_a, core.SamplerKind.dpmpp_2m_sde]
	for sampler in stochastic {
		got_s, _ := proof_run_sampler_loop(sampler, .sd15, .karras, .eps, 12, 1.0, 1234)!
		proof_assert_all_finite_bounded(got_s, 100.0, 'stochastic.${sampler}')
		// Check intermediate noise injection at sigma_next > 0.
		sigmas := core.build_sigmas(.karras, 12, 1024)!
		x0 := proof_oracle_x0.clone()
		noise := proof_f64_from_f32(core.philox_randn_f32(777, x0.len))
		mut x_s := []f64{len: x0.len}
		mut deriv := []f64{len: x0.len}
		for i := 0; i < x0.len; i++ {
			x_s[i] = x0[i] + sigmas[0] * noise[i]
			deriv[i] = noise[i]
		}
		step_n := proof_f64_from_f32(core.philox_randn_f32(888, x0.len))
		det_out, sto_out := match sampler {
			.euler_a {
				core.euler_a_step_f64(x_s, deriv, sigmas[0], sigmas[1], step_n, 0.0)!, core.euler_a_step_f64(x_s, deriv, sigmas[0], sigmas[1], step_n, 1.0)!
			}
			.dpmpp_2m_sde {
				core.dpmpp_2m_sde_step_f64(x_s, x0, [], sigmas[0], sigmas[1], 0.0, step_n, 0.0,
					'midpoint')!, core.dpmpp_2m_sde_step_f64(x_s, x0, [], sigmas[0], sigmas[1], 0.0, step_n, 1.0,
					'midpoint')!
			}
			else {
				[]f64{}, []f64{}
			}
		}
		proof_assert_all_finite_bounded(sto_out, 100.0, 'stochastic_mid.${sampler}')
		assert proof_max_abs_err(sto_out, det_out) > 1e-2, 'stochastic ${sampler} eta=1.0 injected no noise'
	}
}

fn test_proof_ddim_ve_vp_round_trip_and_unscaled_divergence() {
	x0 := 0.85
	eps := -1.15
	pairs := [
		[14.6146, 8.2],
		[8.2, 3.5],
		[3.5, 1.0],
		[1.0, 0.3],
		[0.3, 0.0],
	]
	mut max_unscaled_div := 0.0
	for p in pairs {
		sigma_t := p[0]
		sigma_next := p[1]
		x_ve := x0 + sigma_t * eps
		ab_t, ab_n, sqrt_ab_t, inv_sqrt_ab_n := gpu_pipeline.ddim_ve_vp_scales(sigma_t, sigma_next)!
		c_x := math.sqrt(f64(ab_n) / f64(ab_t))
		c_eps := math.sqrt(math.max(1.0 - f64(ab_n), 0.0)) -
			c_x * math.sqrt(math.max(1.0 - f64(ab_t), 0.0))

		// Properly scaled VE -> VP -> DDIM -> VE step matches analytical x0 + sigma_next * eps.
		x_vp := f64(sqrt_ab_t) * x_ve
		x_vp_next := c_x * x_vp + c_eps * eps
		x_ve_next := f64(inv_sqrt_ab_n) * x_vp_next
		expected := x0 + sigma_next * eps
		scaled_err := math.abs(x_ve_next - expected)
		assert scaled_err < 1e-5, 'ddim VE<->VP round-trip s=${sigma_t}->${sigma_next} err=${scaled_err}'

		// Sabotage arm: skipping VE<->VP scaling must diverge strongly (> 1.0 at high sigma).
		unscaled_next := c_x * x_ve + c_eps * eps
		div := math.abs(unscaled_next - expected)
		if div > max_unscaled_div {
			max_unscaled_div = div
		}
	}
	assert max_unscaled_div > 1.0, 'expected unscaled DDIM VE/VP bug to diverge > 1.0, got ${max_unscaled_div}'
}

fn test_proof_external_spec_presets() {
	// SD1.5 UNet2DConditionModel upstream specification.
	sd15 := cpu_arch.sd15_unet_config()
	sd15.validate()!
	assert sd15.num_attention_heads == 8
	assert sd15.context_dim == 768
	assert !sd15.use_micro_cond
	s15_h1, s15_d1 := sd15.resolve_attn_heads_and_dim(320)!
	assert s15_h1 == 8 && s15_d1 == 40
	s15_h2, s15_d2 := sd15.resolve_attn_heads_and_dim(640)!
	assert s15_h2 == 8 && s15_d2 == 80
	s15_h3, s15_d3 := sd15.resolve_attn_heads_and_dim(1280)!
	assert s15_h3 == 8 && s15_d3 == 160

	// SDXL UNet2DConditionModel upstream specification.
	sdxl := cpu_arch.sdxl_unet_config()
	sdxl.validate()!
	assert sdxl.context_dim == 2048
	assert sdxl.use_micro_cond
	sx_h1, sx_d1 := sdxl.resolve_attn_heads_and_dim(320)!
	assert sx_h1 == 5 && sx_d1 == 64
	sx_h2, sx_d2 := sdxl.resolve_attn_heads_and_dim(640)!
	assert sx_h2 == 10 && sx_d2 == 64
	sx_h3, sx_d3 := sdxl.resolve_attn_heads_and_dim(1280)!
	assert sx_h3 == 20 && sx_d3 == 64

	// AutoencoderKL canonical latent channel and scaling_factor specifications.
	v_sd15 := cpu_arch.vae_kl_sd15_4ch_config()
	assert v_sd15.z_channels == 4
	assert math.abs(f64(v_sd15.scaling_factor) - 0.18215) < 1e-6

	v_sdxl := cpu_arch.vae_kl_sdxl_4ch_config()
	assert v_sdxl.z_channels == 4
	assert math.abs(f64(v_sdxl.scaling_factor) - 0.13025) < 1e-6

	v_flux := cpu_arch.vae_kl_flux_16ch_config()
	assert v_flux.z_channels == 16
	assert math.abs(f64(v_flux.scaling_factor) - 0.3611) < 1e-6

	// CLIP-L and CLIP-G text encoder upstream specifications.
	cl := cpu_arch_te.clip_l_config()
	assert cl.quick_gelu
	assert cl.vocab_size == 49408
	assert cl.max_position_embeddings == 77
	assert cl.hidden_size == 768

	cg := cpu_arch_te.clip_g_config()
	assert !cg.quick_gelu
	assert cg.hidden_size == 1280
	assert cg.max_position_embeddings == 77

	// Flux3 Klein default tap layers.
	assert gpu_pipeline.flux3_klein_default_tap_layers == [4, 8, 12, 16, 20, 24, 28, 32]
}

// Nonlinear curved ODE: dx/dsigma = a * x => x(sigma) = x_target * exp(a * sigma).
// Exact denoised predictor x0_hat(x, sigma) = x - sigma * (dx/dsigma) = x * (1 - a * sigma).
// Unlike constant-x0 (linear), this strictly separates 2nd-order solvers (O(h^2)) from 1st-order Euler (O(h)).
fn run_curved_ode_err(sampler core.SamplerKind, steps int, corrupt_prev bool) !f64 {
	a := 0.9
	x_target := 1.2
	mut sigmas := []f64{len: steps + 1}
	for i := 0; i <= steps; i++ {
		sigmas[i] = 1.0 - f64(i) / f64(steps)
	}
	mut x := [x_target * math.exp(a * sigmas[0])]
	mut prev_d := []f64{}
	mut sigma_prev := 0.0

	for i := 0; i < steps; i++ {
		sigma := sigmas[i]
		sigma_next := sigmas[i + 1]
		deriv := [a * x[0]]
		denoised := [x[0] * (1.0 - a * sigma)]
		hist := if corrupt_prev && i > 0 { [0.0] } else { prev_d }
		match sampler {
			.euler {
				x = core.flow_euler_step_f64(x, deriv, sigma, sigma_next)!
			}
			.heun {
				xp := core.flow_euler_step_f64(x, deriv, sigma, sigma_next)!
				dn := [a * xp[0]]
				x = core.heun_predictor_corrector_step_f64(x, deriv, dn, sigma, sigma_next)!
			}
			.dpmpp_2m {
				x = core.dpmpp_2m_step_f64(x, denoised, hist, sigma, sigma_next, sigma_prev)!
				prev_d = denoised.clone()
			}
			.unipc {
				xp := core.unipc_step_f64(x, denoised, hist, sigma, sigma_next, sigma_prev)!
				if sigma_next > 0.0 {
					dn_x0 := [xp[0] * (1.0 - a * sigma_next)]
					x = core.unipc_corrector_step_f64(x, denoised, hist, dn_x0, sigma, sigma_next, sigma_prev)!
				} else {
					x = xp.clone()
				}
				prev_d = denoised.clone()
			}
			else {
				return error('unsupported curved ODE sampler: ${sampler}')
			}
		}
		sigma_prev = sigma
	}
	return math.abs(x[0] - x_target)
}

fn test_proof_curved_ode_convergence_order_and_sabotage() {
	e_euler_16 := run_curved_ode_err(.euler, 16, false)!
	e_euler_32 := run_curved_ode_err(.euler, 32, false)!
	r_euler := e_euler_32 / e_euler_16
	assert r_euler > 0.42 && r_euler < 0.58, 'Euler must be O(h): ratio=${r_euler}'

	e_heun_16 := run_curved_ode_err(.heun, 16, false)!
	e_heun_32 := run_curved_ode_err(.heun, 32, false)!
	r_heun := e_heun_32 / e_heun_16
	assert r_heun > 0.18 && r_heun < 0.32, 'Heun must be O(h^2): ratio=${r_heun}'
	assert e_heun_32 < e_euler_32 * 0.1, 'Heun must strongly beat Euler on curved ODE'

	// DPM++ 2M with real history must beat Euler and degrade sharply when prev_d is corrupted.
	e_dpm_32 := run_curved_ode_err(.dpmpp_2m, 32, false)!
	e_dpm_bad := run_curved_ode_err(.dpmpp_2m, 32, true)!
	assert e_dpm_32 < e_euler_32 * 0.5, 'DPM++ 2M err=${e_dpm_32} should beat Euler err=${e_euler_32}'
	assert e_dpm_bad > e_dpm_32 * 5.0, 'corrupted prev_d sabotage must degrade DPM++ 2M (${e_dpm_bad} vs ${e_dpm_32})'

	// UniPC with real history must beat Euler and degrade sharply when prev_d is corrupted.
	e_uni_32 := run_curved_ode_err(.unipc, 32, false)!
	e_uni_bad := run_curved_ode_err(.unipc, 32, true)!
	assert e_uni_32 < e_euler_32 * 0.5, 'UniPC err=${e_uni_32} should beat Euler err=${e_euler_32}'
	assert e_uni_bad > e_uni_32 * 5.0, 'corrupted prev_d sabotage must degrade UniPC (${e_uni_bad} vs ${e_uni_32})'
}
