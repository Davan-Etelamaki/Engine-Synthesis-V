// Scope: AutoencoderKLQwenImage21 and Qwen-Image v1 VAE presets, 2D-only guards, tiling parity, RGBA preservation.
// Targets: config JSON parsing, 5D weight rejection, latents mean/std round-trip, tiled vs untiled parity, NaN reject.
// Invariants: zero 5D weights accepted, alpha channel preserved when output_channels=4, non-finite inputs fail default-DENY.
module cpu_arch

import math
import os
import diffusion.core

fn tiny_qwen21_vae_cfg(preset QwenVaePreset) QwenVaeConfig {
	z := if preset == .qwen_image_21 { 4 } else { 3 }
	ch := if preset == .qwen_image_21 { 4 } else { 3 }
	sf := if preset == .qwen_image_21 { 2 } else { 2 }
	mut mean := []f32{len: z}
	mut std := []f32{len: z}
	for i := 0; i < z; i++ {
		mean[i] = f32(0.1 * f64(i + 1))
		std[i] = f32(0.5 + 0.25 * f64(i))
	}
	return QwenVaeConfig{
		preset:               preset
		base_dim:             8
		decoder_base_dim:     8
		dim_mult:             [1, 2]
		in_channels:          ch
		out_channels:         ch
		z_dim:                z
		scale_factor_spatial: sf
		num_res_blocks:       1
		use_channel_rmsnorm:  preset == .qwen_image_21
		time_conv_2d:         preset == .qwen_image_21
		expected_2d_keys:     0
		eps:                  1e-6
		latents_mean:         mean
		latents_std:          std
		has_calibrated_stats: true
	}
}

fn test_qwen21_vae_presets_config_and_2d_key_guard() {
	p21 := qwen_vae_preset(.qwen_image_21)
	p21.validate() or { panic(err) }
	assert p21.base_dim == 96
	assert p21.decoder_base_dim == 144
	assert p21.dim_mult == [1, 2, 4, 8, 8]
	assert p21.in_channels == 4
	assert p21.out_channels == 4
	assert p21.z_dim == 64
	assert p21.scale_factor_spatial == 16
	assert p21.num_res_blocks == 2
	assert p21.expected_2d_keys == 238
	assert p21.latents_mean.len == 64
	assert p21.latents_std.len == 64
	assert p21.use_channel_rmsnorm
	assert p21.time_conv_2d

	pv1 := qwen_vae_preset(.qwen_image_v1)
	pv1.validate() or { panic(err) }
	assert pv1.z_dim == 16
	assert pv1.in_channels == 3
	assert pv1.out_channels == 3
	assert pv1.scale_factor_spatial == 8

	// Validate 2D-only key contract accepts valid 2D shapes and rejects any 5D weight.
	good_shapes := {
		'encoder.conv_in.weight':          [i64(96), 4, 3, 3]
		'encoder.conv_out.weight':         [i64(128), 768, 3, 3]
		'quant_conv.weight':               [i64(128), 128, 1, 1]
		'post_quant_conv.weight':          [i64(64), 64, 1, 1]
		'decoder.conv_in.weight':          [i64(1152), 64, 3, 3]
		'decoder.conv_out.weight':         [i64(4), 144, 3, 3]
		'encoder.down.0.time_conv.weight': [i64(96), 96, 1, 1]
		'encoder.norm_out.gamma':          [i64(768)]
	}
	cnt := validate_qwen21_vae_tensor_shapes(good_shapes, &p21) or { panic(err) }
	assert cnt == 8

	bad_5d := {
		'encoder.conv_in.weight': [i64(96), 4, 1, 3, 3]
		'encoder.norm_out.gamma': [i64(768)]
	}
	mut rejected_5d := false
	validate_qwen21_vae_tensor_shapes(bad_5d, &p21) or { rejected_5d = true }
	assert rejected_5d

	// v1 causal 5D tensors are permitted on .qwen_image_v1.
	v1_5d := {
		'encoder.conv_in.weight': [i64(pv1.base_dim), i64(pv1.in_channels), 3, 3]
		'encoder.down.0.time_conv.weight': [i64(96), 96, 1, 1]
		'encoder.mid.0.conv1.weight': [i64(384), 384, 3, 3, 3]
	}
	v1_ok := validate_qwen21_vae_tensor_shapes(v1_5d, &pv1) or { panic(err) }
	assert v1_ok == 3

	// Custom dim_mult.last() drives encoder.conv_out / decoder.conv_in channel multiplier.
	p21_m4 := QwenVaeConfig{
		...p21
		dim_mult: [1, 2, 4]
	}
	m4_shapes := {
		'encoder.conv_in.weight':  [i64(p21_m4.base_dim), i64(p21_m4.in_channels), 3, 3]
		'encoder.conv_out.weight': [i64(2 * p21_m4.z_dim), i64(p21_m4.base_dim * 4), 3, 3]
		'decoder.conv_in.weight':  [i64(p21_m4.decoder_base_dim * 4), i64(p21_m4.z_dim), 3, 3]
		'encoder.norm_out.gamma':  [i64(p21_m4.base_dim * 4)]
	}
	m4_ok := validate_qwen21_vae_tensor_shapes(m4_shapes, &p21_m4) or { panic(err) }
	assert m4_ok == 4

	// Test local JSON loading.
	tmp_dir := os.join_path(os.temp_dir(), 'qwen21_vae_cfg_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	cfg_json := '{"base_dim":96,"decoder_base_dim":144,"in_channels":4,"out_channels":4,"z_dim":4,"scale_factor_spatial":16,"latents_mean":[0.1,0.2,0.3,0.4],"latents_std":[1.1,1.2,1.3,1.4]}'
	parsed := parse_qwen21_vae_config_json(cfg_json) or { panic(err) }
	assert parsed.has_calibrated_stats
	assert parsed.latents_mean[2] == f32(0.3)
	os.write_file(os.join_path(tmp_dir, 'config.json'), cfg_json) or { panic(err) }
	loaded := load_qwen21_vae_config_local(tmp_dir) or { panic(err) }
	assert loaded.z_dim == 4

	// Missing latents_mean or latents_std, or mismatched length, must default-DENY.
	for bad_json in [
		'{"z_dim":4,"in_channels":4,"out_channels":4}',
		'{"z_dim":4,"latents_mean":[0.1,0.2,0.3,0.4]}',
		'{"z_dim":4,"latents_std":[1.0,1.0,1.0,1.0]}',
		'{"z_dim":4,"latents_mean":[0.1,0.2],"latents_std":[1.0,1.0,1.0,1.0]}',
		'{"z_dim":4,"latents_mean":[0.1,0.2,0.3,0.4],"latents_std":[1.0,1.0]}',
	] {
		mut rejected := false
		parse_qwen21_vae_config_json(bad_json) or { rejected = true }
		assert rejected, 'expected reject for invalid vae config: ${bad_json}'
	}
}

fn test_qwen21_vae_norm_roundtrip_and_tiled_parity() {
	cfg := tiny_qwen21_vae_cfg(.qwen_image_21)
	// kernel_size=1 + enable_mid_attn=false isolates per-location transforms so tiled == untiled bit-accurately.
	w := vq_init_qwen21_vae_weights_deterministic(&cfg, u64(17), 1) or { panic(err) }
	untiled := new_qwen21_vae(&cfg, &w, 0, 0, .cosine, false) or { panic(err) }
	tiled_cos := new_qwen21_vae(&cfg, &w, 4, 2, .cosine, false) or { panic(err) }
	tiled_lin := new_qwen21_vae(&cfg, &w, 4, 2, .linear, false) or { panic(err) }
	assert untiled.spatial_factor() == 2

	// Per-channel normalize / denormalize exact round-trip.
	raw_lat := core.philox_randn_f32(u64(31), cfg.z_dim * 4 * 4)
	norm_lat := untiled.normalize_latents_f32(raw_lat, 4, 4) or { panic(err) }
	rt_lat := untiled.denormalize_latents_f32(norm_lat, 4, 4) or { panic(err) }
	for i := 0; i < raw_lat.len; i++ {
		assert math.abs(f64(raw_lat[i] - rt_lat[i])) < 1e-5
	}

	// Build 8x8 RGBA test image with varying alpha channel.
	width := 8
	height := 8
	mut pixels := []u8{len: width * height * 4}
	for y := 0; y < height; y++ {
		for x := 0; x < width; x++ {
			off := (y * width + x) * 4
			pixels[off] = u8((x * 31) % 256)
			pixels[off + 1] = u8((y * 29) % 256)
			pixels[off + 2] = u8(((x + y) * 17) % 256)
			pixels[off + 3] = u8((x * 35) % 256)
		}
	}
	z_u, lw_u, lh_u := untiled.encode(pixels, width, height, 4) or { panic(err) }
	z_c, lw_c, lh_c := tiled_cos.encode(pixels, width, height, 4) or { panic(err) }
	z_l, _, _ := tiled_lin.encode(pixels, width, height, 4) or { panic(err) }
	assert lw_u == 4 && lh_u == 4
	assert lw_c == 4 && lh_c == 4
	for i := 0; i < z_u.len; i++ {
		assert math.abs(f64(z_u[i] - z_c[i])) < 1e-5
		assert math.abs(f64(z_u[i] - z_l[i])) < 1e-5
	}

	px_u := untiled.decode(z_u, lw_u, lh_u, 4) or { panic(err) }
	px_c := tiled_cos.decode(z_u, lw_u, lh_u, 4) or { panic(err) }
	px_l := tiled_lin.decode(z_u, lw_u, lh_u, 4) or { panic(err) }
	assert px_u.len == width * height * 4
	assert px_c == px_u
	assert px_l == px_u
}

fn test_qwen21_vae_rgba_alpha_preservation_mid_attn_and_nan_reject() {
	cfg := tiny_qwen21_vae_cfg(.qwen_image_21)
	w := vq_init_qwen21_vae_weights_deterministic(&cfg, u64(55), 3) or { panic(err) }
	vae := new_qwen21_vae(&cfg, &w, 0, 0, .cosine, true) or { panic(err) }

	// Two RGBA images identical in RGB but distinct in alpha must produce distinct latents and outputs.
	mut img_opaque := []u8{len: 8 * 8 * 4}
	mut img_transp := []u8{len: 8 * 8 * 4}
	for i := 0; i < 64; i++ {
		off := i * 4
		img_opaque[off] = 120
		img_opaque[off + 1] = 80
		img_opaque[off + 2] = 200
		img_opaque[off + 3] = 255
		img_transp[off] = 120
		img_transp[off + 1] = 80
		img_transp[off + 2] = 200
		img_transp[off + 3] = 0
	}
	z_op, lw, lh := vae.encode(img_opaque, 8, 8, 4) or { panic(err) }
	z_tr, _, _ := vae.encode(img_transp, 8, 8, 4) or { panic(err) }
	mut lat_delta := 0.0
	for i := 0; i < z_op.len; i++ {
		lat_delta += math.abs(f64(z_op[i] - z_tr[i]))
	}
	assert lat_delta > 1e-4

	dec_op := vae.decode(z_op, lw, lh, 4) or { panic(err) }
	dec_tr := vae.decode(z_tr, lw, lh, 4) or { panic(err) }
	mut alpha_delta := 0
	for i := 0; i < 64; i++ {
		d := int(dec_op[i * 4 + 3]) - int(dec_tr[i * 4 + 3])
		alpha_delta += if d >= 0 { d } else { -d }
	}
	assert alpha_delta > 0 && alpha_delta <= 255 * 64

	// Reject NaN/Inf latent at decode boundary.
	mut bad_lat := z_op.clone()
	bad_lat[0] = f32(math.nan())
	mut nan_rejected := false
	vae.decode(bad_lat, lw, lh, 4) or { nan_rejected = true }
	assert nan_rejected

	mut inf_lat := z_op.clone()
	inf_lat[1] = f32(math.inf(1))
	mut inf_rejected := false
	vae.decode(inf_lat, lw, lh, 4) or { inf_rejected = true }
	assert inf_rejected
}

fn vq_scaled_philox_vec(seed u64, count int, scale f32) []f32 {
	mut v := core.philox_randn_f32(seed, count)
	for i := 0; i < v.len; i++ {
		v[i] *= scale
	}
	return v
}

fn vq_init_conv2d_det(seed u64, c_out int, c_in int, kh int, kw int) QwenVaeConv2d {
	scale := f32(0.5 / math.sqrt(f64(c_in * kh * kw)))
	return QwenVaeConv2d{
		weight: vq_scaled_philox_vec(seed, c_out * c_in * kh * kw, scale)
		bias:   []f32{len: c_out, init: f32(0.0)}
		c_out:  c_out
		c_in:   c_in
		kh:     kh
		kw:     kw
	}
}

fn vq_init_res_block_det(seed u64, c_in int, c_out int, kh int, kw int, with_time bool) QwenVaeResBlock {
	has_short := c_in != c_out
	short := if has_short {
		vq_init_conv2d_det(seed ^ u64(51), c_out, c_in, 1, 1)
	} else {
		QwenVaeConv2d{}
	}
	tconv := if with_time {
		vq_init_conv2d_det(seed ^ u64(73), c_out, c_out, 1, 1)
	} else {
		QwenVaeConv2d{}
	}
	return QwenVaeResBlock{
		norm1_gamma: []f32{len: c_in, init: f32(1.0)}
		conv1:       vq_init_conv2d_det(seed ^ u64(11), c_out, c_in, kh, kw)
		norm2_gamma: []f32{len: c_out, init: f32(1.0)}
		conv2:       vq_init_conv2d_det(seed ^ u64(23), c_out, c_out, kh, kw)
		shortcut:    short
		has_short:   has_short
		time_conv:   tconv
		has_time:    with_time
	}
}

fn vq_init_mid_attn_det(seed u64, c int) QwenVaeMidAttn {
	return QwenVaeMidAttn{
		norm_gamma: []f32{len: c, init: f32(1.0)}
		to_q:       vq_init_conv2d_det(seed ^ u64(101), c, c, 1, 1)
		to_k:       vq_init_conv2d_det(seed ^ u64(103), c, c, 1, 1)
		to_v:       vq_init_conv2d_det(seed ^ u64(107), c, c, 1, 1)
		to_out:     vq_init_conv2d_det(seed ^ u64(109), c, c, 1, 1)
	}
}

// vq_init_qwen21_vae_weights_deterministic constructs compact 2D-only FP32 weights
// matching cfg for CPU reference, RGBA preservation, and tiling proofs.
fn vq_init_qwen21_vae_weights_deterministic(cfg &QwenVaeConfig, seed u64, kernel_size int) !QwenVaeWeights {
	cfg.validate()!
	if kernel_size != 1 && kernel_size != 3 {
		return error('vae kernel_size must be 1 or 3, got ${kernel_size}')
	}
	eb := cfg.base_dim
	db := cfg.decoder_base_dim
	z := cfg.z_dim
	mut enc_blocks := []QwenVaeResBlock{cap: cfg.num_res_blocks}
	for i := 0; i < cfg.num_res_blocks; i++ {
		enc_blocks << vq_init_res_block_det(seed ^ u64(200 + i * 31), eb, eb, kernel_size, kernel_size, cfg.time_conv_2d)
	}
	mut dec_blocks := []QwenVaeResBlock{cap: cfg.num_res_blocks}
	for i := 0; i < cfg.num_res_blocks; i++ {
		dec_blocks << vq_init_res_block_det(seed ^ u64(600 + i * 31), db, db, kernel_size, kernel_size, cfg.time_conv_2d)
	}
	return QwenVaeWeights{
		enc_conv_in:     vq_init_conv2d_det(seed ^ u64(1), eb, cfg.in_channels, kernel_size, kernel_size)
		enc_blocks:      enc_blocks
		enc_mid_attn:    vq_init_mid_attn_det(seed ^ u64(400), eb)
		enc_norm_out:    []f32{len: eb, init: f32(1.0)}
		enc_conv_out:    vq_init_conv2d_det(seed ^ u64(2), 2 * z, eb, kernel_size, kernel_size)
		quant_conv:      vq_init_conv2d_det(seed ^ u64(3), 2 * z, 2 * z, 1, 1)
		post_quant_conv: vq_init_conv2d_det(seed ^ u64(4), z, z, 1, 1)
		dec_conv_in:     vq_init_conv2d_det(seed ^ u64(5), db, z, kernel_size, kernel_size)
		dec_mid_attn:    vq_init_mid_attn_det(seed ^ u64(800), db)
		dec_blocks:      dec_blocks
		dec_norm_out:    []f32{len: db, init: f32(1.0)}
		dec_conv_out:    vq_init_conv2d_det(seed ^ u64(6), cfg.out_channels, db, kernel_size, kernel_size)
	}
}

fn test_qwen21_vae_staged_layout_and_time_conv_residual() {
	mut cfg := tiny_qwen21_vae_cfg(.qwen_image_21)
	cfg = QwenVaeConfig{
		...cfg
		base_dim:             4
		decoder_base_dim:     4
		dim_mult:             [1, 2]
		scale_factor_spatial: 2
		num_res_blocks:       1
		time_conv_2d:         true
	}
	assert helper_qwen_vae_stage_channels(&cfg, false) == [4, 8]
	assert helper_qwen_vae_stage_channels(&cfg, true) == [8, 4]
	p21 := qwen_vae_preset(.qwen_image_21)
	assert helper_qwen_vae_stage_channels(&p21, false) == [96, 192, 384, 768, 768]
	assert helper_qwen_vae_stage_channels(&p21, true) == [1152, 1152, 576, 288, 144]

	make_staged := fn (cfg &QwenVaeConfig, with_time bool) QwenVaeWeights {
		enc_chs := helper_qwen_vae_stage_channels(cfg, false)
		dec_chs := helper_qwen_vae_stage_channels(cfg, true)
		mut enc_stages := []QwenVaeStage{cap: enc_chs.len}
		mut cur_c := enc_chs[0]
		for si, ch in enc_chs {
			mut resnets := []QwenVaeResBlock{cap: cfg.num_res_blocks}
			for ri := 0; ri < cfg.num_res_blocks; ri++ {
				resnets << vq_init_res_block_det(u64(1000 + si * 100 + ri * 17), cur_c, ch,
					3, 3, with_time)
				cur_c = ch
			}
			has_ds := si + 1 < enc_chs.len
			ds_conv := if has_ds {
				vq_init_conv2d_det(u64(1500 + si), ch, ch, 3, 3)
			} else {
				QwenVaeConv2d{}
			}
			enc_stages << QwenVaeStage{
				resnets:       resnets
				has_resample:  has_ds
				resample_conv: ds_conv
			}
		}
		enc_last_c := enc_chs[enc_chs.len - 1]
		dec_first_c := dec_chs[0]
		mut dec_stages := []QwenVaeStage{cap: dec_chs.len}
		mut dcur_c := dec_first_c
		for si, ch in dec_chs {
			mut resnets := []QwenVaeResBlock{cap: cfg.num_res_blocks}
			for ri := 0; ri < cfg.num_res_blocks; ri++ {
				resnets << vq_init_res_block_det(u64(2000 + si * 100 + ri * 17), dcur_c,
					ch, 3, 3, with_time)
				dcur_c = ch
			}
			has_us := si + 1 < dec_chs.len
			us_conv := if has_us {
				vq_init_conv2d_det(u64(2500 + si), ch, ch, 3, 3)
			} else {
				QwenVaeConv2d{}
			}
			dec_stages << QwenVaeStage{
				resnets:       resnets
				has_resample:  has_us
				resample_conv: us_conv
			}
		}
		dec_last_c := dec_chs[dec_chs.len - 1]
		return QwenVaeWeights{
			enc_conv_in:     vq_init_conv2d_det(u64(11), enc_chs[0], cfg.in_channels, 3, 3)
			enc_down_stages: enc_stages
			enc_mid_attn:    vq_init_mid_attn_det(u64(400), enc_last_c)
			enc_norm_out:    []f32{len: enc_last_c, init: f32(1.0)}
			enc_conv_out:    vq_init_conv2d_det(u64(12), 2 * cfg.z_dim, enc_last_c, 3, 3)
			quant_conv:      vq_init_conv2d_det(u64(13), 2 * cfg.z_dim, 2 * cfg.z_dim, 1, 1)
			post_quant_conv: vq_init_conv2d_det(u64(14), cfg.z_dim, cfg.z_dim, 1, 1)
			dec_conv_in:     vq_init_conv2d_det(u64(15), dec_first_c, cfg.z_dim, 3, 3)
			dec_mid_attn:    vq_init_mid_attn_det(u64(800), dec_first_c)
			dec_up_stages:   dec_stages
			dec_norm_out:    []f32{len: dec_last_c, init: f32(1.0)}
			dec_conv_out:    vq_init_conv2d_det(u64(16), cfg.out_channels, dec_last_c, 3, 3)
		}
	}

	w_with_tc := make_staged(&cfg, true)
	w_no_tc := make_staged(&cfg, false)
	v_with_tc := new_qwen21_vae(&cfg, &w_with_tc, 0, 0, .cosine, true) or { panic(err) }
	v_no_tc := new_qwen21_vae(&cfg, &w_no_tc, 0, 0, .cosine, true) or { panic(err) }

	mut img := []u8{len: 8 * 8 * 4}
	for i := 0; i < img.len; i++ {
		img[i] = u8((i * 37 + 13) % 256)
	}
	z_tc, lw, lh := v_with_tc.encode(img, 8, 8, 4) or { panic(err) }
	z_no, lw2, lh2 := v_no_tc.encode(img, 8, 8, 4) or { panic(err) }
	assert lw == 4 && lh == 4 && lw2 == 4 && lh2 == 4
	assert z_tc.len == cfg.z_dim * 4 * 4
	mut tc_delta := 0.0
	for i := 0; i < z_tc.len; i++ {
		tc_delta += math.abs(f64(z_tc[i] - z_no[i]))
	}
	assert tc_delta > 1e-4, 'time_conv residual branch must alter output when active'

	px_tc := v_with_tc.decode(z_tc, lw, lh, 4) or { panic(err) }
	px_no := v_no_tc.decode(z_tc, lw, lh, 4) or { panic(err) }
	assert px_tc.len == 8 * 8 * 4 && px_no.len == 8 * 8 * 4
	mut px_delta := 0
	for i := 0; i < px_tc.len; i++ {
		d := int(px_tc[i]) - int(px_no[i])
		px_delta += if d >= 0 { d } else { -d }
	}
	assert px_delta > 0 && px_delta <= 255 * 8 * 8 * 4, 'decoder time_conv residual branch must affect decoded pixels (got ${px_delta})'

	// Staged spatial factor mismatch must fail-fast.
	bad_cfg := QwenVaeConfig{
		...cfg
		scale_factor_spatial: 4
	}
	v_bad := new_qwen21_vae(&bad_cfg, &w_with_tc, 0, 0, .cosine, true) or { panic(err) }
	mut rejected_enc := false
	_, _, _ = v_bad.encode(img, 8, 8, 4) or {
		rejected_enc = true
		[]f32{}, 0, 0
	}
	assert rejected_enc
	mut rejected_dec := false
	_ = v_bad.decode(z_tc, lw, lh, 4) or {
		rejected_dec = true
		[]u8{}
	}
	assert rejected_dec
}

fn helper_qwen_vae_stage_channels(cfg &QwenVaeConfig, is_decoder bool) []int {
	if cfg.dim_mult.len == 0 {
		return []int{}
	}
	base := if is_decoder { cfg.decoder_base_dim } else { cfg.base_dim }
	mut out := []int{len: cfg.dim_mult.len}
	if is_decoder {
		for i := 0; i < cfg.dim_mult.len; i++ {
			out[i] = base * cfg.dim_mult[cfg.dim_mult.len - 1 - i]
		}
	} else {
		for i := 0; i < cfg.dim_mult.len; i++ {
			out[i] = base * cfg.dim_mult[i]
		}
	}
	return out
}

fn test_qwen21_vae_residual_config_and_dup_up_avg_down_routing() {
	// 1. Parse is_residual and temperal_downsample from config JSON.
	cfg_res_json := '{"base_dim":96,"decoder_base_dim":144,"dim_mult":[1,2,4,8,8],"in_channels":4,"out_channels":4,"z_dim":4,"scale_factor_spatial":16,"is_residual":true,"temperal_downsample":[false,true,true,true],"latents_mean":[0.0,0.0,0.0,0.0],"latents_std":[1.0,1.0,1.0,1.0]}'
	parsed_res := parse_qwen21_vae_config_json(cfg_res_json) or { panic(err) }
	assert parsed_res.is_residual
	assert parsed_res.temperal_downsample == [false, true, true, true]
	assert (qwen_vae_stage_factor_t(&parsed_res, 0, false) or { panic(err) }) == 1
	assert (qwen_vae_stage_factor_t(&parsed_res, 1, false) or { panic(err) }) == 2
	assert (qwen_vae_stage_factor_t(&parsed_res, 0, true) or { panic(err) }) == 2
	assert (qwen_vae_stage_factor_t(&parsed_res, 1, true) or { panic(err) }) == 2
	assert (qwen_vae_stage_factor_t(&parsed_res, 2, true) or { panic(err) }) == 2
	assert (qwen_vae_stage_factor_t(&parsed_res, 3, true) or { panic(err) }) == 1

	// Omitted temperal_downsample defaults to [false, true, true, true] when is_residual=true.
	cfg_def_json := '{"base_dim":96,"decoder_base_dim":144,"dim_mult":[1,2,4,8,8],"in_channels":4,"out_channels":4,"z_dim":4,"scale_factor_spatial":16,"is_residual":true,"latents_mean":[0.0,0.0,0.0,0.0],"latents_std":[1.0,1.0,1.0,1.0]}'
	parsed_def := parse_qwen21_vae_config_json(cfg_def_json) or { panic(err) }
	assert parsed_def.is_residual
	assert parsed_def.temperal_downsample == [false, true, true, true]

	// Omitted is_residual defaults to false (preserving synthetic test configs).
	cfg_off_json := '{"base_dim":96,"decoder_base_dim":144,"in_channels":4,"out_channels":4,"z_dim":4,"scale_factor_spatial":16,"latents_mean":[0.0,0.0,0.0,0.0],"latents_std":[1.0,1.0,1.0,1.0]}'
	parsed_off := parse_qwen21_vae_config_json(cfg_off_json) or { panic(err) }
	assert !parsed_off.is_residual

	// Invalid temperal_downsample length or non-bool element must fail closed.
	for bad_json in [
		'{"z_dim":4,"dim_mult":[1,2,4],"is_residual":true,"temperal_downsample":[true],"latents_mean":[0,0,0,0],"latents_std":[1,1,1,1]}',
		'{"z_dim":4,"dim_mult":[1,2],"is_residual":true,"temperal_downsample":[1],"latents_mean":[0,0,0,0],"latents_std":[1,1,1,1]}',
	] {
		mut rejected := false
		parse_qwen21_vae_config_json(bad_json) or { rejected = true }
		assert rejected, 'expected reject for bad temperal_downsample: ${bad_json}'
	}

	// 2. Exact DupUp3D channel/spatial routing for all 4 decoder stage shapes (1x1 input).
	// Stage 0/1: in=4 -> out=4, ft=2, fs=2, repeats=8 => out[c, dy, dx] = x[c].
	x4 := [f32(10.0), 20.0, 30.0, 40.0]
	mut o_same := []f32{len: 4 * 2 * 2, init: f32(1.0)}
	vae_qwen21_dup_up_3d_add(mut o_same, x4, 4, 4, 1, 1, 2, 2) or { panic(err) }
	for oc := 0; oc < 4; oc++ {
		for p := 0; p < 4; p++ {
			assert o_same[oc * 4 + p] == f32(1.0) + x4[oc]
		}
	}

	// Stage 2: in=4 -> out=2, ft=2, fs=2, repeats=4 => out[c, dy, dx] = x[2*c + 1] (odd channels).
	mut o_odd := []f32{len: 2 * 2 * 2, init: f32(0.0)}
	vae_qwen21_dup_up_3d_add(mut o_odd, x4, 4, 2, 1, 1, 2, 2) or { panic(err) }
	for oc := 0; oc < 2; oc++ {
		for p := 0; p < 4; p++ {
			assert o_odd[oc * 4 + p] == x4[2 * oc + 1]
		}
	}

	// Stage 3: in=4 -> out=2, ft=1, fs=2, repeats=2 => dy=0 -> x[2*c], dy=1 -> x[2*c + 1].
	mut o_row := []f32{len: 2 * 2 * 2, init: f32(0.0)}
	vae_qwen21_dup_up_3d_add(mut o_row, x4, 4, 2, 1, 1, 1, 2) or { panic(err) }
	for oc := 0; oc < 2; oc++ {
		assert o_row[oc * 4 + 0] == x4[2 * oc]
		assert o_row[oc * 4 + 1] == x4[2 * oc]
		assert o_row[oc * 4 + 2] == x4[2 * oc + 1]
		assert o_row[oc * 4 + 3] == x4[2 * oc + 1]
	}

	// Verify real Qwen-Image 2.1 stage widths (1152->1152 ft=2, 1152->576 ft=2, 576->288 ft=1).
	mut x_1152 := []f32{len: 1152}
	for i := 0; i < 1152; i++ {
		x_1152[i] = f32(i + 1)
	}
	mut o_s0 := []f32{len: 1152 * 4, init: f32(0.0)}
	vae_qwen21_dup_up_3d_add(mut o_s0, x_1152, 1152, 1152, 1, 1, 2, 2) or { panic(err) }
	assert o_s0[7 * 4 + 3] == x_1152[7]
	assert o_s0[1151 * 4 + 0] == x_1152[1151]

	mut o_s2 := []f32{len: 576 * 4, init: f32(0.0)}
	vae_qwen21_dup_up_3d_add(mut o_s2, x_1152, 1152, 576, 1, 1, 2, 2) or { panic(err) }
	assert o_s2[5 * 4 + 2] == x_1152[11]
	assert o_s2[575 * 4 + 3] == x_1152[1151]

	mut o_s3 := []f32{len: 288 * 4, init: f32(0.0)}
	vae_qwen21_dup_up_3d_add(mut o_s3, x_1152[..576], 576, 288, 1, 1, 1, 2) or { panic(err) }
	assert o_s3[3 * 4 + 0] == x_1152[6]
	assert o_s3[3 * 4 + 2] == x_1152[7]

	// 3. Exact AvgDown3D routing for ft=1 (group_size=2) and ft=2 (group_size=4, leading zero frame).
	// Input [in_c=2, H=2, W=2]: ch0 = [1, 2; 3, 4], ch1 = [10, 20; 30, 40].
	x_enc := [f32(1.0), 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0]
	// ft=1, in_c=2 -> out_c=4, group_size=2: oc=0 -> mean(1,2)=1.5, oc=1 -> mean(3,4)=3.5, oc=2 -> 15, oc=3 -> 35.
	mut o_ad1 := []f32{len: 4, init: f32(0.0)}
	vae_qwen21_avg_down_3d_add(mut o_ad1, x_enc, 2, 4, 2, 2, 1, 2) or { panic(err) }
	assert o_ad1 == [f32(1.5), 3.5, 15.0, 35.0]

	// ft=2, in_c=2 -> out_c=4, group_size=4: t_sub=0 (zero), t_sub=1 (live).
	// oc=0 has t_sub=0 (all zeros) => 0; oc=1 has t_sub=1 (ch0: 1,2,3,4) => (1+2+3+4)/4 = 2.5;
	// oc=2 has t_sub=0 => 0; oc=3 has t_sub=1 (ch1: 10,20,30,40) => 25.0.
	mut o_ad2 := []f32{len: 4, init: f32(0.0)}
	vae_qwen21_avg_down_3d_add(mut o_ad2, x_enc, 2, 4, 2, 2, 2, 2) or { panic(err) }
	assert o_ad2 == [f32(0.0), 2.5, 0.0, 25.0]

	// Fail-closed divisibility checks.
	mut bad_out := []f32{len: 4 * 4, init: f32(0.0)}
	mut dup_err := false
	vae_qwen21_dup_up_3d_add(mut bad_out, [f32(1.0), 2.0, 3.0], 3, 2, 1, 1, 1, 2) or {
		dup_err = true
	}
	assert dup_err
	mut avg_err := false
	vae_qwen21_avg_down_3d_add(mut bad_out, x_enc, 2, 3, 2, 2, 1, 2) or { avg_err = true }
	assert avg_err
}

fn test_tile_axis_starts_checked_rejects_invalid_tile_and_overlap() {
	ok := tile_axis_starts_checked(100, 64, 8) or { panic(err) }
	assert ok == [0, 36]
	single := tile_axis_starts_checked(32, 64, 8) or { panic(err) }
	assert single == [0]
	bad_cases := [
		[100, 0, 0],
		[100, -4, 0],
		[100, 16, -1],
		[100, 16, 16],
		[100, 16, 20],
		[32, 64, -1],
		[32, 64, 64],
	]
	for bad in bad_cases {
		mut rejected := false
		_ = tile_axis_starts_checked(bad[0], bad[1], bad[2]) or {
			rejected = true
			[]int{}
		}
		assert rejected, 'expected tile_axis_starts_checked(${bad[0]}, ${bad[1]}, ${bad[2]}) to fail'
	}
	assert blend_weight_1d(-1, 8, 0, 0, .linear) == f32(1.0)
}
