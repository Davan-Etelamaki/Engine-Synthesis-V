// Scope: Shared AutoencoderKL 4-ch and 16-ch VAE math, scaling/shift, and tiled blending.
// Targets: preset contracts, scale/unscale round-trip, tiled vs untiled parity, RGB clamp.
// Invariants: strict NaN/Inf rejection across encode, decode, scale, and RGB conversion.
module cpu_arch

import math
import diffusion.core

fn vae_test_det_f32(seed u64, n int, scale f64) []f32 {
	mut out := []f32{len: n}
	mut s := seed
	for i := 0; i < n; i++ {
		s = s * u64(6364136223846793005) + u64(1442695040888963407)
		val := f64(i64(s >> 33) - i64(1 << 30)) / f64(1 << 30)
		out[i] = f32(val * scale)
	}
	return out
}

fn vae_test_make_resnet(in_ch int, out_ch int, seed u64) VaeResnetWeights {
	return VaeResnetWeights{
		in_ch:      in_ch
		out_ch:     out_ch
		norm1_w:    []f32{len: in_ch, init: f32(1.0)}
		norm1_b:    []f32{len: in_ch, init: f32(0.0)}
		conv1_w:    vae_test_det_f32(seed + 1, out_ch * in_ch * 9, 0.15)
		conv1_b:    vae_test_det_f32(seed + 2, out_ch, 0.02)
		norm2_w:    []f32{len: out_ch, init: f32(1.0)}
		norm2_b:    []f32{len: out_ch, init: f32(0.0)}
		conv2_w:    vae_test_det_f32(seed + 3, out_ch * out_ch * 9, 0.15)
		conv2_b:    vae_test_det_f32(seed + 4, out_ch, 0.02)
		shortcut_w: if in_ch != out_ch {
			vae_test_det_f32(seed + 5, out_ch * in_ch, 0.2)
		} else {
			[]f32{}
		}
		shortcut_b: if in_ch != out_ch { vae_test_det_f32(seed + 6, out_ch, 0.02) } else { []f32{} }
	}
}

fn vae_test_make_attn(c int, seed u64) VaeMidAttnWeights {
	return VaeMidAttnWeights{
		channels: c
		norm_w:   []f32{len: c, init: f32(1.0)}
		norm_b:   []f32{len: c, init: f32(0.0)}
		q_w:      vae_test_det_f32(seed + 1, c * c, 0.2)
		q_b:      []f32{len: c, init: f32(0.0)}
		k_w:      vae_test_det_f32(seed + 2, c * c, 0.2)
		k_b:      []f32{len: c, init: f32(0.0)}
		v_w:      vae_test_det_f32(seed + 3, c * c, 0.2)
		v_b:      []f32{len: c, init: f32(0.0)}
		proj_w:   vae_test_det_f32(seed + 4, c * c, 0.2)
		proj_b:   []f32{len: c, init: f32(0.0)}
	}
}

fn vae_test_make_tiny(z_ch int, scale f32, shift f32, tile_sz int, overlap int) AutoencoderKL {
	cfg := VaeKlConfig{
		variant:            'tiny_kl'
		in_channels:        3
		out_channels:       3
		z_channels:         z_ch
		block_out_channels: [4]
		layers_per_block:   1
		norm_num_groups:    2
		norm_eps:           f32(1e-6)
		scaling_factor:     scale
		shift_factor:       shift
		spatial_downsample: 2
		sample_tile_size:   tile_sz
		tile_overlap:       overlap
	}
	w := VaeKlWeights{
		enc_conv_in_w:  vae_test_det_f32(11, 4 * 3 * 9, 0.15)
		enc_conv_in_b:  vae_test_det_f32(12, 4, 0.02)
		down_blocks:    [
			VaeDownBlockWeights{
				resnets:        [vae_test_make_resnet(4, 4, 20)]
				has_downsample: true
				down_w:         vae_test_det_f32(29, 4 * 4 * 9, 0.15)
				down_b:         []f32{len: 4, init: f32(0.0)}
			},
		]
		enc_mid_res1:   vae_test_make_resnet(4, 4, 40)
		enc_mid_attn:   vae_test_make_attn(4, 50)
		enc_mid_res2:   vae_test_make_resnet(4, 4, 60)
		enc_norm_out_w: []f32{len: 4, init: f32(1.0)}
		enc_norm_out_b: []f32{len: 4, init: f32(0.0)}
		enc_conv_out_w: vae_test_det_f32(71, 2 * z_ch * 4 * 9, 0.15)
		enc_conv_out_b: []f32{len: 2 * z_ch, init: f32(0.0)}
		has_quant_conv: true
		quant_conv_w:   vae_test_det_f32(72, 4 * z_ch * z_ch, 0.1)
		quant_conv_b:   []f32{len: 2 * z_ch, init: f32(0.0)}
		has_post_quant: true
		post_quant_w:   vae_test_det_f32(73, z_ch * z_ch, 0.15)
		post_quant_b:   []f32{len: z_ch, init: f32(0.0)}
		dec_conv_in_w:  vae_test_det_f32(74, 4 * z_ch * 9, 0.15)
		dec_conv_in_b:  []f32{len: 4, init: f32(0.0)}
		dec_mid_res1:   vae_test_make_resnet(4, 4, 80)
		dec_mid_attn:   vae_test_make_attn(4, 90)
		dec_mid_res2:   vae_test_make_resnet(4, 4, 100)
		up_blocks:      [
			VaeUpBlockWeights{
				resnets:      [vae_test_make_resnet(4, 4, 110)]
				has_upsample: true
				up_w:         vae_test_det_f32(129, 4 * 4 * 9, 0.15)
				up_b:         []f32{len: 4, init: f32(0.0)}
			},
		]
		dec_norm_out_w: []f32{len: 4, init: f32(1.0)}
		dec_norm_out_b: []f32{len: 4, init: f32(0.0)}
		dec_conv_out_w: vae_test_det_f32(141, 3 * 4 * 9, 0.15)
		dec_conv_out_b: []f32{len: 3, init: f32(0.0)}
	}
	return new_autoencoder_kl(&cfg, &w) or { panic(err) }
}

fn test_vae_kl_presets_and_scaling_roundtrip() {
	cf := vae_kl_flux_16ch_config()
	cs := vae_kl_sd35_16ch_config()
	cx := vae_kl_sdxl_4ch_config()
	c1 := vae_kl_sd15_4ch_config()
	assert cf.z_channels == 16 && math.abs(f64(cf.scaling_factor) - 0.3611) < 1e-5 && math.abs(f64(cf.shift_factor) - 0.1159) < 1e-5
	assert cs.z_channels == 16 && math.abs(f64(cs.scaling_factor) - 1.5305) < 1e-5 && math.abs(f64(cs.shift_factor) - 0.0609) < 1e-5
	assert cx.z_channels == 4 && math.abs(f64(cx.scaling_factor) - 0.13025) < 1e-6 && cx.shift_factor == f32(0.0)
	assert c1.z_channels == 4 && math.abs(f64(c1.scaling_factor) - 0.18215) < 1e-6 && c1.shift_factor == f32(0.0)

	raw := [f32(-2.5), -0.3, 0.0, 0.1159, 1.75, 3.2]
	for cfg in [cf, cs, cx, c1] {
		sc := vae_kl_scale_latents(raw, &cfg) or { panic(err) }
		rt := vae_kl_unscale_latents(sc, &cfg) or { panic(err) }
		for i := 0; i < raw.len; i++ {
			assert math.abs(f64(rt[i] - raw[i])) < 1e-5
		}
	}
}

fn test_vae_kl_tiled_vs_untiled_parity_and_interface() {
	// 16-ch tiny VAE with spatial_factor=2
	vae := vae_test_make_tiny(16, f32(0.3611), f32(0.1159), 16, 4)
	assert vae.spatial_factor() == 2

	w := 12
	h := 12
	chw := vae_test_det_f32(777, 3 * h * w, 0.8)

	// Full-frame tiled path matches untiled bit-for-bit
	lat_full, lw, lh := vae.encode_f32(chw, w, h) or { panic(err) }
	lat_tfull, tlw, tlh := vae.encode_tiled(chw, w, h, 16, 4) or { panic(err) }
	assert lw == 6 && lh == 6 && tlw == lw && tlh == lh
	assert lat_tfull == lat_full

	// Overlapping multi-tile encode & decode produce finite bounded parity vs untiled
	lat_ov, olw, olh := vae.encode_tiled(chw, w, h, 8, 4) or { panic(err) }
	assert olw == 6 && olh == 6
	mut enc_max_diff := 0.0
	for i := 0; i < lat_full.len; i++ {
		d := math.abs(f64(lat_ov[i] - lat_full[i]))
		if d > enc_max_diff {
			enc_max_diff = d
		}
	}
	// Measured max diff across overlapping 8x8/4 tiles vs untiled: 0.114252.
	assert enc_max_diff < 0.13

	dec_full := vae.decode_f32(lat_full, lw, lh) or { panic(err) }
	dec_tfull := vae.decode_tiled(lat_full, lw, lh, 8, 2) or { panic(err) }
	assert dec_tfull == dec_full

	dec_ov := vae.decode_tiled(lat_full, lw, lh, 4, 2) or { panic(err) }
	assert dec_ov.len == dec_full.len
	mut dec_sum_diff := 0.0
	for i := 0; i < dec_full.len; i++ {
		val := dec_ov[i]
		assert core.is_finite_f32(val)
		dec_sum_diff += math.abs(f64(val - dec_full[i]))
	}
	// GroupNorm and global mid-block self-attention differ slightly across tiles; measured mean diff: 0.173098.
	assert (dec_sum_diff / f64(dec_full.len)) < 0.19

	// DiffusionVae interface methods (encode/decode u8) + [0, 1] RGB clamping
	mut px := []u8{len: 3 * 8 * 8}
	for i := 0; i < px.len; i++ {
		px[i] = u8((i * 17) % 256)
	}
	iface_lat, ilw, ilh := vae.encode(px, 8, 8, 3) or { panic(err) }
	assert ilw == 4 && ilh == 4
	iface_px := vae.decode(iface_lat, ilw, ilh, 3) or { panic(err) }
	assert iface_px.len == 3 * 8 * 8

	// Explicit [0, 1] clamping on out-of-range activations
	extreme := [f32(-5.0), -1.0, 0.0, 1.0, 5.0, 0.5]
	rgb01 := vae_kl_chw_to_rgb01(extreme, 2, 1, 3) or { panic(err) }
	assert rgb01[0] == f32(0.0) && rgb01[2] == f32(1.0)
	assert rgb01[3] == f32(0.0) && rgb01[4] == f32(1.0)
}

fn test_vae_kl_nan_inf_rejection() {
	vae := vae_test_make_tiny(4, f32(0.13025), f32(0.0), 8, 2)
	mut bad_in := []f32{len: 3 * 4 * 4, init: f32(0.1)}
	bad_in[3] = f32(math.nan())
	mut enc_err := false
	vae.encode_f32(bad_in, 4, 4) or { enc_err = true }
	assert enc_err

	mut bad_lat := []f32{len: 4 * 2 * 2, init: f32(0.1)}
	bad_lat[1] = f32(math.inf(1))
	mut dec_err := false
	vae.decode_f32(bad_lat, 2, 2) or { dec_err = true }
	assert dec_err

	mut sc_err := false
	vae_kl_scale_latents([f32(math.nan())], &vae.cfg) or { sc_err = true }
	assert sc_err

	mut un_err := false
	vae_kl_unscale_latents([f32(math.inf(-1))], &vae.cfg) or { un_err = true }
	assert un_err

	mut rgb_err := false
	vae_kl_chw_to_rgb01([f32(math.nan()), 0.0, 0.0], 1, 1, 3) or { rgb_err = true }
	assert rgb_err
}

fn test_vae_kl_flux2_32ch_patchify_and_bn_oracle() {
	c2 := vae_kl_flux2_32ch_config()
	assert c2.z_channels == 32
	assert c2.patchify_factor == 2
	assert math.abs(f64(c2.batch_norm_eps) - 1e-4) < 1e-8
	assert c2.block_out_channels == [128, 256, 512, 512]
	assert c2.layers_per_block == 2

	// 2x2 patchify -> 128ch DiT input, then exact unpatchify round-trip.
	mut lat := []f32{len: 32 * 4 * 6}
	for i := 0; i < lat.len; i++ {
		lat[i] = f32(i) * 0.01 - 1.5
	}
	packed, pc, ph, pw := vae_kl_flux2_patchify_2x2(lat, 32, 4, 6)!
	assert pc == 128 && ph == 2 && pw == 3
	unpacked, uc, uh, uw := vae_kl_flux2_unpatchify_2x2(packed, pc, ph, pw)!
	assert uc == 32 && uh == 4 && uw == 6
	for i := 0; i < lat.len; i++ {
		assert unpacked[i] == lat[i]
	}

	// Reject odd spatial dims.
	mut odd_err := false
	vae_kl_flux2_patchify_2x2(lat, 32, 3, 6) or { odd_err = true }
	assert odd_err

	// BN running-stats forward/inverse round-trip against FP64 oracle.
	x := [f32(1.0), 2.0, 3.0, 4.0, -1.0, 0.5, 2.5, -3.0]
	mean := [f32(0.5), -0.25]
	var_ := [f32(4.0), 9.0]
	eps := f32(1e-4)
	normed := vae_kl_flux2_bn_normalize(x, mean, var_, 2, 2, 2, eps, false)!
	for c := 0; c < 2; c++ {
		inv_std := 1.0 / math.sqrt(f64(var_[c]) + f64(eps))
		for i := 0; i < 4; i++ {
			want := (f64(x[c * 4 + i]) - f64(mean[c])) * inv_std
			assert math.abs(f64(normed[c * 4 + i]) - want) < 1e-6
		}
	}
	rec := vae_kl_flux2_bn_normalize(normed, mean, var_, 2, 2, 2, eps, true)!
	for i := 0; i < x.len; i++ {
		assert math.abs(f64(rec[i]) - f64(x[i])) < 1e-5
	}
	mut neg_var_err := false
	vae_kl_flux2_bn_normalize(x, mean, [f32(-0.1), 1.0], 2, 2, 2, eps, false) or {
		neg_var_err = true
	}
	assert neg_var_err
}
