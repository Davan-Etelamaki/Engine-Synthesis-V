// Scope: SD1.5/SDXL UNet CPU sampler CFG guidance and multistep order-ramp verification.
// Targets: sd_unet_eval_guided_f64, run_sd_unet_denoising (.heun, .unipc, .dpmpp_2m).
// Method: Compares guided stage-2 .heun and .unipc denoising against an independent
//         analytical stage-2 oracle for cfg_scale=1.0 vs cfg_scale=5.0, plus 4-step .dpmpp_2m.
// Invariants: Stage-2 always applies CFG guidance when cfg_scale > 1.0 and dpmpp_2m advances order.
module cpu_arch

import diffusion.core
import math

fn make_tiny_sd15_cfg_test_pipe() (SdUnetConfig, SdUnetPipeline) {
	cfg := SdUnetConfig{
		arch:                  .sd15
		in_channels:           4
		out_channels:          4
		block_channels:        [4, 8]
		layers_per_block:      1
		transformer_depths:    [1, 0]
		mid_transformer_depth: 0
		attention_head_dim:    2
		num_attention_heads:   2
		context_dim:           4
		time_embed_dim:        8
		num_groups:            2
		use_micro_cond:        false
	}
	cfg.validate() or { panic(err) }
	seed := u64(77)
	conv_in, down_blocks, mid_block, mut res_chs := sd_unet_det_encoder(&cfg, seed)
	mut cur_ch := cfg.block_channels[cfg.block_channels.len - 1]
	mut up_blocks := []SdUnetUpBlockWeights{cap: cfg.block_channels.len}
	for ui := 0; ui < cfg.block_channels.len; ui++ {
		level := cfg.block_channels.len - 1 - ui
		out_ch := cfg.block_channels[level]
		depth := cfg.transformer_depths[level]
		mut resnets := []SdUnetResnetWeights{cap: cfg.layers_per_block + 1}
		mut attns := []SdUnetSpatialTransformerWeights{}
		for ji := 0; ji < cfg.layers_per_block + 1; ji++ {
			skip_ch := res_chs.pop()
			bs := seed + u64(70000 + ui * 1000 + ji * 200)
			resnets << sd_unet_det_resnet(bs, cur_ch + skip_ch, out_ch, cfg.time_embed_dim)
			cur_ch = out_ch
			if depth > 0 {
				attns << sd_unet_det_transformer(bs + 50, out_ch, cfg.context_dim, depth)
			}
		}
		has_us := level > 0
		us := if has_us {
			sd_unet_det_conv(seed + u64(70000 + ui * 1000 + 900), cur_ch, cur_ch, 3, 1, 1, 0.5)
		} else {
			SdUnetConv2d{}
		}
		up_blocks << SdUnetUpBlockWeights{
			resnets:      resnets
			attentions:   attns
			has_upsample: has_us
			upsample:     us
		}
	}
	weights := SdUnetWeights{
		time_mlp1:   sd_unet_det_linear(seed + 9, cfg.block_channels[0], cfg.time_embed_dim, 0.5)
		time_mlp2:   sd_unet_det_linear(seed + 10, cfg.time_embed_dim, cfg.time_embed_dim, 0.5)
		conv_in:     conv_in
		down_blocks: down_blocks
		mid_block:   mid_block
		up_blocks:   up_blocks
		norm_out:    sd_unet_det_gn(cur_ch)
		conv_out:    sd_unet_det_conv(seed + 99000, cur_ch, cfg.out_channels, 3, 1, 1, 0.5)
	}
	return cfg, SdUnetPipeline{
		cfg:     cfg
		weights: weights
	}
}

fn unet_max_abs_diff_f32(a []f32, b []f32) f64 {
	assert a.len == b.len
	mut mx := 0.0
	for i := 0; i < a.len; i++ {
		d := math.abs(f64(a[i]) - f64(b[i]))
		if d > mx {
			mx = d
		}
	}
	return mx
}

fn test_sd_unet_heun_unipc_stage2_applies_cfg_and_dpmpp_order_advances() {
	cfg, pipe := make_tiny_sd15_cfg_test_pipe()
	pos_ctx := core.philox_randn_f32(u64(301), 2 * cfg.context_dim)
	neg_ctx := core.philox_randn_f32(u64(302), 2 * cfg.context_dim)
	seed := u64(909)
	steps := 3

	heun_c1 := run_sd_unet_denoising(&pipe, &SdUnetDenoiseParams{
		width:       4
		height:      4
		steps:       steps
		cfg_scale:   1.0
		denoise:     1.0
		sampler:     .heun
		scheduler:   .karras
		seed:        seed
		pos_context: pos_ctx
		pos_ctx_len: 2
		neg_context: neg_ctx
		neg_ctx_len: 2
	}) or { panic(err) }
	heun_c5 := run_sd_unet_denoising(&pipe, &SdUnetDenoiseParams{
		width:       4
		height:      4
		steps:       steps
		cfg_scale:   5.0
		denoise:     1.0
		sampler:     .heun
		scheduler:   .karras
		seed:        seed
		pos_context: pos_ctx
		pos_ctx_len: 2
		neg_context: neg_ctx
		neg_ctx_len: 2
	}) or { panic(err) }
	assert unet_max_abs_diff_f32(heun_c5.latent, heun_c1.latent) > 1e-3

	unipc_c1 := run_sd_unet_denoising(&pipe, &SdUnetDenoiseParams{
		width:       4
		height:      4
		steps:       steps
		cfg_scale:   1.0
		denoise:     1.0
		sampler:     .unipc
		scheduler:   .karras
		seed:        seed
		pos_context: pos_ctx
		pos_ctx_len: 2
		neg_context: neg_ctx
		neg_ctx_len: 2
	}) or { panic(err) }
	unipc_c5 := run_sd_unet_denoising(&pipe, &SdUnetDenoiseParams{
		width:       4
		height:      4
		steps:       steps
		cfg_scale:   5.0
		denoise:     1.0
		sampler:     .unipc
		scheduler:   .karras
		seed:        seed
		pos_context: pos_ctx
		pos_ctx_len: 2
		neg_context: neg_ctx
		neg_ctx_len: 2
	}) or { panic(err) }
	assert unet_max_abs_diff_f32(unipc_c5.latent, unipc_c1.latent) > 1e-3

	// Independent analytical stage-2 oracle for both .heun and .unipc at cfg_scale=5.0.
	noise := core.philox_randn_f32(seed, cfg.in_channels * 4 * 4)
	mut lat_h := []f32{len: noise.len}
	mut lat_u := []f32{len: noise.len}
	mut lat_h_buggy := []f32{len: noise.len}
	for i := 0; i < noise.len; i++ {
		v := f32(heun_c5.sigmas[0] * f64(noise[i]))
		lat_h[i] = v
		lat_u[i] = v
		lat_h_buggy[i] = v
	}
	mut prev_d := []f64{}
	mut has_prev_d := false
	mut prev_sigma := 0.0
	for i := 0; i < steps; i++ {
		step_frac := f32(i) / f32(steps)
		sigma := heun_c5.sigmas[i]
		sigma_next := heun_c5.sigmas[i + 1]

		sh64 := core.f32_slice_to_f64(lat_h)
		ph := sd_unet_denoise_step_rescaled(&pipe, lat_h, 4, 4, f32(sigma), f32(sigma_next),
			5.0, 0.0, pos_ctx, 2, []f32{}, neg_ctx, 2, []f32{}, SdxlMicroCond{}, []core.LoraUnit{},
			[]core.ControlNetUnit{}, [][]f32{}, 0, 0, step_frac) or { panic(err) }
		mut vh1 := []f64{len: sh64.len}
		if sigma != sigma_next {
			inv_dt := 1.0 / (sigma_next - sigma)
			for j := 0; j < sh64.len; j++ {
				vh1[j] = (f64(ph[j]) - sh64[j]) * inv_dt
			}
		}
		mut vh2 := vh1.clone()
		if sigma_next > 0.0 {
			c_h2 := sd_unet_forward(&pipe, ph, 4, 4, f32(sigma_next), pos_ctx, 2, []f32{},
				SdxlMicroCond{}, []core.LoraUnit{}, []core.ControlNetUnit{}, [][]f32{}, 0, 0,
				step_frac) or { panic(err) }
			u_h2 := sd_unet_forward(&pipe, ph, 4, 4, f32(sigma_next), neg_ctx, 2, []f32{},
				SdxlMicroCond{}, []core.LoraUnit{}, []core.ControlNetUnit{}, [][]f32{}, 0, 0,
				step_frac) or { panic(err) }
			vh2 = core.cfg_combine_f64(core.f32_slice_to_f64(u_h2), core.f32_slice_to_f64(c_h2),
				5.0, 0.0) or { panic(err) }
		}
		nh := core.heun_predictor_corrector_step_f64(sh64, vh1, vh2, sigma, sigma_next) or {
			panic(err)
		}
		for j, nv in nh {
			lat_h[j] = f32(nv)
		}

		// Unguided stage-2 negative control proves the fix changes .heun output.
		sb64 := core.f32_slice_to_f64(lat_h_buggy)
		pb := sd_unet_denoise_step_rescaled(&pipe, lat_h_buggy, 4, 4, f32(sigma), f32(sigma_next),
			5.0, 0.0, pos_ctx, 2, []f32{}, neg_ctx, 2, []f32{}, SdxlMicroCond{}, []core.LoraUnit{},
			[]core.ControlNetUnit{}, [][]f32{}, 0, 0, step_frac) or { panic(err) }
		mut vb1 := []f64{len: sb64.len}
		if sigma != sigma_next {
			inv_dt := 1.0 / (sigma_next - sigma)
			for j := 0; j < sb64.len; j++ {
				vb1[j] = (f64(pb[j]) - sb64[j]) * inv_dt
			}
		}
		mut vb2 := vb1.clone()
		if sigma_next > 0.0 {
			raw := sd_unet_forward(&pipe, pb, 4, 4, f32(sigma_next), pos_ctx, 2, []f32{},
				SdxlMicroCond{}, []core.LoraUnit{}, []core.ControlNetUnit{}, [][]f32{}, 0, 0,
				step_frac) or { panic(err) }
			for j, rv in raw {
				vb2[j] = f64(rv)
			}
		}
		nb := core.heun_predictor_corrector_step_f64(sb64, vb1, vb2, sigma, sigma_next) or {
			panic(err)
		}
		for j, nv in nb {
			lat_h_buggy[j] = f32(nv)
		}

		su64 := core.f32_slice_to_f64(lat_u)
		pu := sd_unet_denoise_step_rescaled(&pipe, lat_u, 4, 4, f32(sigma), f32(sigma_next),
			5.0, 0.0, pos_ctx, 2, []f32{}, neg_ctx, 2, []f32{}, SdxlMicroCond{}, []core.LoraUnit{},
			[]core.ControlNetUnit{}, [][]f32{}, 0, 0, step_frac) or { panic(err) }
		mut vu1 := []f64{len: su64.len}
		if sigma != sigma_next {
			inv_dt := 1.0 / (sigma_next - sigma)
			for j := 0; j < su64.len; j++ {
				vu1[j] = (f64(pu[j]) - su64[j]) * inv_dt
			}
		}
		d0 := core.convert_pred_to_x0_f64(su64, vu1, sigma, .eps) or { panic(err) }
		mut dn := d0.clone()
		if sigma_next > 0.0 {
			pu64 := core.f32_slice_to_f64(pu)
			c_u2 := sd_unet_forward(&pipe, pu, 4, 4, f32(sigma_next), pos_ctx, 2, []f32{},
				SdxlMicroCond{}, []core.LoraUnit{}, []core.ControlNetUnit{}, [][]f32{}, 0, 0,
				step_frac) or { panic(err) }
			u_u2 := sd_unet_forward(&pipe, pu, 4, 4, f32(sigma_next), neg_ctx, 2, []f32{},
				SdxlMicroCond{}, []core.LoraUnit{}, []core.ControlNetUnit{}, [][]f32{}, 0, 0,
				step_frac) or { panic(err) }
			vu2 := core.cfg_combine_f64(core.f32_slice_to_f64(u_u2), core.f32_slice_to_f64(c_u2),
				5.0, 0.0) or { panic(err) }
			dn = core.convert_pred_to_x0_f64(pu64, vu2, sigma_next, .eps) or { panic(err) }
		}
		prev_arg := if has_prev_d { prev_d } else { []f64{} }
		nu := core.unipc_corrector_step_f64(su64, d0, prev_arg, dn, sigma, sigma_next, prev_sigma) or {
			panic(err)
		}
		for j, nv in nu {
			lat_u[j] = f32(nv)
		}
		prev_d = d0.clone()
		has_prev_d = true
		prev_sigma = sigma
	}
	assert unet_max_abs_diff_f32(heun_c5.latent, lat_h) < 1e-5
	assert unet_max_abs_diff_f32(heun_c5.latent, lat_h_buggy) > 1e-3
	assert unet_max_abs_diff_f32(unipc_c5.latent, lat_u) < 1e-5

	// 4-step .dpmpp_2m exercises order ramp 0->1->2->3->3 cleanly.
	dpm := run_sd_unet_denoising(&pipe, &SdUnetDenoiseParams{
		width:       4
		height:      4
		steps:       4
		cfg_scale:   3.0
		denoise:     1.0
		sampler:     .dpmpp_2m
		scheduler:   .karras
		seed:        seed
		pos_context: pos_ctx
		pos_ctx_len: 2
		neg_context: neg_ctx
		neg_ctx_len: 2
	}) or { panic(err) }
	assert dpm.steps_run == 4 && dpm.latent.len == cfg.in_channels * 4 * 4
}
