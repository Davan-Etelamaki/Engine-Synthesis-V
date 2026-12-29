// Scope: FLUX.3 Image Klein EXL3 config, 258-layer manifest, flow-map schedule, and 4D RoPE.
// Targets: FP64 4D RoPE parity, target_timestep delta, cond branch, LoRA & ControlNet identity.
// Invariants: exact 258 EXL3 layer keys, strict manifest reject, weight=0 ControlNet identity.
module cpu_arch

import math
import diffusion.core

fn f3_det_f32(seed u64, n int, scale f64) []f32 {
	mut out := []f32{len: n}
	mut s := seed
	for i := 0; i < n; i++ {
		s = s * u64(6364136223846793005) + u64(1442695040888963407)
		val := f64(i64(s >> 33) - i64(1 << 30)) / f64(1 << 30)
		out[i] = f32(val * scale)
	}
	return out
}

fn f3_make_block(h int, hd int, inter int, seed u64) Flux3StreamBlockWeights {
	return Flux3StreamBlockWeights{
		mod_w:    f3_det_f32(seed + 1, 6 * h * h, 0.1)
		mod_b:    f3_det_f32(seed + 2, 6 * h, 0.02)
		to_q_w:   f3_det_f32(seed + 3, h * h, 0.15)
		to_k_w:   f3_det_f32(seed + 4, h * h, 0.15)
		to_v_w:   f3_det_f32(seed + 5, h * h, 0.15)
		to_out_w: f3_det_f32(seed + 6, h * h, 0.15)
		q_norm_w: []f32{len: hd, init: f32(1.0)}
		k_norm_w: []f32{len: hd, init: f32(1.0)}
		ff_in_w:  f3_det_f32(seed + 7, inter * h, 0.15)
		ff_out_w: f3_det_f32(seed + 8, h * inter, 0.15)
	}
}

fn f3_make_mlp2(in_d int, hid int, out_d int, seed u64) FluxMlp2Weights {
	return FluxMlp2Weights{
		in_dim:     in_d
		hidden_dim: hid
		out_dim:    out_d
		w1:         f3_det_f32(seed + 1, hid * in_d, 0.15)
		b1:         f3_det_f32(seed + 2, hid, 0.02)
		w2:         f3_det_f32(seed + 3, out_d * hid, 0.15)
		b2:         f3_det_f32(seed + 4, out_d, 0.02)
	}
}

fn f3_make_tiny_model() Flux3KleinModel {
	cfg := Flux3KleinConfig{
		variant:             'tiny_flux3_klein'
		num_layers:          2
		num_single_layers:   2
		num_attention_heads: 2
		attention_head_dim:  8
		hidden_size:         16
		mlp_ratio:           3.0
		eps:                 f32(1e-6)
		rope_theta:          10000.0
		timestep_channels:   8
		in_channels:         8
		cond_in_channels:    8
		joint_attention_dim: 12
		axes_dims_rope:      [2, 2, 2, 2]
		flow_map:            true
		default_steps:       16
		default_shift:       6.93
		exl3_bits:           5
		exl3_mcg:            false
		exl3_mul1:           false
		exl3_bias:           false
	}
	h := 16
	hd := 8
	inter := 48
	w := Flux3KleinWeights{
		img_in_w:        f3_det_f32(1, h * 8, 0.2)
		cond_in_w:       f3_det_f32(2, h * 8, 0.2)
		txt_in_w:        f3_det_f32(3, h * 12, 0.2)
		time_mlp:        f3_make_mlp2(8, 16, h, 10)
		target_time_mlp: f3_make_mlp2(8, 16, h, 20)
		img_blocks:      [f3_make_block(h, hd, inter, 100), f3_make_block(h, hd, inter, 120)]
		cond_blocks:     [f3_make_block(h, hd, inter, 200), f3_make_block(h, hd, inter, 220)]
		txt_blocks:      [f3_make_block(h, hd, inter, 300), f3_make_block(h, hd, inter, 320)]
		single_blocks:   [f3_make_block(h, hd, inter, 400), f3_make_block(h, hd, inter, 420)]
		final_mod_w:     f3_det_f32(501, 2 * h * h, 0.1)
		final_mod_b:     f3_det_f32(502, 2 * h, 0.02)
		final_out_w:     f3_det_f32(503, 8 * h, 0.15)
	}
	return new_flux3_klein_model(&cfg, &w) or { panic(err) }
}

fn test_flux3_klein_config_exl3_258_manifest_and_flow_map_schedule() {
	cfg := flux3_klein_default_config()
	assert cfg.num_layers == 5 && cfg.num_single_layers == 28
	assert cfg.num_attention_heads == 24 && cfg.attention_head_dim == 128 && cfg.hidden_size == 3072
	assert cfg.mlp_ratio == f32(3.0) && cfg.in_channels == 128 && cfg.cond_in_channels == 128
	assert cfg.joint_attention_dim == 20480 && cfg.axes_dims_rope == [32, 32, 32, 32]
	assert cfg.flow_map && cfg.default_steps == 16 && math.abs(cfg.default_shift - 6.93) < 1e-9
	assert cfg.exl3_bits == 5 && !cfg.exl3_mcg && !cfg.exl3_mul1 && !cfg.exl3_bias

	keys := flux3_klein_expected_exl3_keys(&cfg)
	assert keys.len == 258
	flux3_klein_validate_exl3_manifest(keys, &cfg) or { panic(err) }

	// Missing key fails default-DENY
	mut miss_err := false
	flux3_klein_validate_exl3_manifest(keys[1..], &cfg) or { miss_err = true }
	assert miss_err

	// Extra unexpected key fails default-DENY
	mut extra := keys.clone()
	extra << 'unexpected.layer.0'
	mut extra_err := false
	flux3_klein_validate_exl3_manifest(extra, &cfg) or { extra_err = true }
	assert extra_err

	// Official 16-step shift=6.93 flow-map schedule
	pairs := flux3_klein_flow_map_sigmas(16, 6.93) or { panic(err) }
	assert pairs.len == 16
	assert math.abs(pairs[0].t - 1.0) < 1e-12
	assert pairs[15].target_t == 0.0
	for i, pr in pairs {
		assert pr.t > pr.target_t
		if i > 0 {
			assert math.abs(pr.t - pairs[i - 1].target_t) < 1e-12
		}
	}
}

fn test_flux3_klein_4d_rope_fp64_parity() {
	seq := 3
	nh := 2
	hd := 8
	axes := [2, 2, 2, 2]
	theta := f32(10000.0)
	pos := [0, 1, 2, 3, 1, 0, 4, 2, 2, 5, 1, 7]
	orig := f3_det_f32(777, seq * nh * hd, 1.0)
	mut got := orig.clone()
	flux3_apply_rope_4d(mut got, pos, seq, nh, hd, axes, theta) or { panic(err) }

	// Independent FP64 4D rotation reference
	h := nh * hd
	for s := 0; s < seq; s++ {
		for hi := 0; hi < nh; hi++ {
			base := s * h + hi * hd
			mut ax_off := 0
			for ai := 0; ai < 4; ai++ {
				ad := axes[ai]
				pv := f64(pos[s * 4 + ai])
				for p := 0; p < ad / 2; p++ {
					ang := pv / math.pow(f64(theta), f64(2 * p) / f64(ad))
					cs := math.cos(ang)
					sn := math.sin(ang)
					i0 := base + ax_off + 2 * p
					x0 := f64(orig[i0])
					x1 := f64(orig[i0 + 1])
					ref0 := x0 * cs - x1 * sn
					ref1 := x0 * sn + x1 * cs
					assert math.abs(f64(got[i0]) - ref0) < 1e-5
					assert math.abs(f64(got[i0 + 1]) - ref1) < 1e-5
				}
				ax_off += ad
			}
		}
	}

	// Axis sum mismatch rejected loudly
	mut bad_err := false
	flux3_apply_rope_4d(mut got, pos, seq, nh, hd, [2, 2, 2, 4], theta) or { bad_err = true }
	assert bad_err
}

fn test_flux3_klein_forward_target_time_lora_and_controlnet() {
	m := f3_make_tiny_model()
	img := f3_det_f32(101, 4 * 8, 0.4)
	cond := f3_det_f32(202, 4 * 8, 0.4)
	txt := f3_det_f32(303, 2 * 12, 0.4)

	base := m.forward_flow_map(img, 2, 2, cond, 2, 2, txt, 2, f32(0.8), f32(0.4), f32(0.5), unsafe { nil }, []Flux3KleinControlInput{}) or { panic(err) }
	// Changing target_timestep alters flow-map output
	diff_tt := m.forward_flow_map(img, 2, 2, cond, 2, 2, txt, 2, f32(0.8), f32(0.1), f32(0.5), unsafe { nil }, []Flux3KleinControlInput{}) or { panic(err) }
	assert diff_tt != base

	// Changing image_cond branch alters output
	cond2 := f3_det_f32(299, 4 * 8, 0.4)
	diff_cond := m.forward_flow_map(img, 2, 2, cond2, 2, 2, txt, 2, f32(0.8), f32(0.4), f32(0.5), unsafe { nil }, []Flux3KleinControlInput{}) or { panic(err) }
	assert diff_cond != base

	// Non-destructive LoRA A -> B -> none exact baseline identity
	lora_a := FluxLoraBundle{
		layers: {
			'mode_blocks.image.0.attn.to_q': [
				core.RuntimeLoraLayer{
					a_weights: f3_det_f32(601, 2 * 16, 0.3)
					b_weights: f3_det_f32(602, 16 * 2, 0.3)
					rank: 2, in_dim: 16, out_dim: 16, scale: f32(1.0),
				},
			]
		}
	}
	lora_b := FluxLoraBundle{
		layers: {
			'single_transformer_blocks.0.ff.linear_out': [
				core.RuntimeLoraLayer{
					a_weights: f3_det_f32(603, 2 * 48, 0.3)
					b_weights: f3_det_f32(604, 16 * 2, 0.3)
					rank: 2, in_dim: 48, out_dim: 16, scale: f32(1.0),
				},
			]
		}
	}
	oa := m.forward_flow_map(img, 2, 2, cond, 2, 2, txt, 2, f32(0.8), f32(0.4), f32(0.5), &lora_a, []Flux3KleinControlInput{}) or { panic(err) }
	ob := m.forward_flow_map(img, 2, 2, cond, 2, 2, txt, 2, f32(0.8), f32(0.4), f32(0.5), &lora_b, []Flux3KleinControlInput{}) or { panic(err) }
	on := m.forward_flow_map(img, 2, 2, cond, 2, 2, txt, 2, f32(0.8), f32(0.4), f32(0.5), unsafe { nil }, []Flux3KleinControlInput{}) or { panic(err) }
	assert oa != base && ob != base && oa != ob
	assert on == base

	// ControlNet weight=0 exact identity, weight>0 delta
	res0 := f3_det_f32(701, 4 * 16, 0.5)
	cn_zero := m.forward_flow_map(img, 2, 2, cond, 2, 2, txt, 2, f32(0.8), f32(0.4), f32(0.5), unsafe { nil }, [
		Flux3KleinControlInput{
			unit: core.ControlNetUnit{model: 'cn', weight: f32(0.0), guidance_start: 0.0, guidance_end: 1.0}
			block_residuals_img: [res0]
		},
	]) or { panic(err) }
	assert cn_zero == base

	cn_pos := m.forward_flow_map(img, 2, 2, cond, 2, 2, txt, 2, f32(0.8), f32(0.4), f32(0.5), unsafe { nil }, [
		Flux3KleinControlInput{
			unit: core.ControlNetUnit{model: 'cn', weight: f32(1.0), guidance_start: 0.0, guidance_end: 1.0}
			block_residuals_img: [res0]
		},
	]) or { panic(err) }
	assert cn_pos != base
}

fn test_cpu_arch_wave5_pub_fn_coverage() {
	// flux3_build_4d_pos layout count: (txt_len + cond_h*cond_w + img_h*img_w) * 4 coords.
	pos := flux3_build_4d_pos(2, 2, 2, 2, 2)
	assert pos.len == (2 + 4 + 4) * 4

	// Architecture config builders.
	vcfg := build_arch_vae_kl_config(.sdxl) or { panic(err) }
	assert vcfg.out_channels == 3
	ucfg := build_arch_unet_config(.sdxl) or { panic(err) }
	assert ucfg.in_channels == 4
	scfg := build_arch_sd35_config('medium') or { panic(err) }
	assert scfg.hidden_size > 0
	fcfg := build_arch_flux_config(.flux1, true) or { panic(err) }
	assert fcfg.hidden_size > 0

	// sd_unet_self_attn_with_tome fails cleanly on mismatched/empty block weights.
	blk := SdUnetTransformerBlockWeights{}
	if _ := sd_unet_self_attn_with_tome([f32(1.0), 0.0, 0.0, 1.0], 2, 2, &blk, 1, 2, 'b0', []SdUnetLoraAdapter{}, []core.LoraUnit{}, f32(0.0)) {
		assert false, 'empty block weights must fail sd_unet_self_attn_with_tome'
	}

	// vae_kl helpers.
	vae_kl_assert_finite([f32(0.25), -0.5], 'ok') or { panic(err) }
	if _ := vae_kl_assert_finite([f32(math.inf(1))], 'inf') {
		assert false, 'inf must fail vae_kl_assert_finite'
	}
	ts := vae_kl_tile_starts(128, 64, 16)
	assert ts.len >= 2 && ts[0] == 0
	w_mid := vae_kl_blend_weight(32, 32, 64, 64, 16, true, true, true, true)
	assert w_mid == 1.0

	// vae_qwen21 helpers.
	assert blend_weight_1d(32, 64, 8, 8, .linear) == f32(1.0)
	assert blend_weight_1d(0, 64, 8, 8, .linear) < f32(1.0)
	src_nchw := [f32(1), 2, 3, 4]
	cropped := crop_nchw(src_nchw, 1, 2, 2, 1, 1, 1, 1)
	assert cropped == [f32(4)]
	nchw := pixels_u8_to_nchw_f32([u8(255), 0, 128], 1, 1, 3, 3) or { panic(err) }
	assert nchw.len == 3 && math.abs(f64(nchw[0]) - 1.0) < 0.01
}
