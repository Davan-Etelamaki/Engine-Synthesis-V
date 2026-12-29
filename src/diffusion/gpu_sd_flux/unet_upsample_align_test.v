// Unit tests for odd-latent UNet decoder upsample alignment.
// Targets: check_upsample_target_dims, crop_nchw_f32_cpu, maybe_crop_upsample_f32_cpu,
// maybe_crop_upsample_bf16_gpu (identity/fail-closed), sd_unet_forward.
// GPU differential parity tests live in unet_upsample_align_gpu_test.v.
module gpu_sd_flux

import cuda
import math
import diffusion.core
import diffusion.cpu_arch
import diffusion.gpu_weights

fn ua_det_linear(seed u64, in_dim int, out_dim int, scale f32) cpu_arch.SdUnetLinear {
	raw := core.philox_randn_f32(seed, out_dim * in_dim)
	mut wt := []f32{len: raw.len}
	denom := f32(math.sqrt(f64(in_dim)))
	for i, v in raw {
		wt[i] = v * scale / denom
	}
	return cpu_arch.SdUnetLinear{
		weight:  wt
		bias:    []f32{len: out_dim}
		in_dim:  in_dim
		out_dim: out_dim
	}
}

fn ua_det_conv(seed u64, in_ch int, out_ch int, k int, stride int, pad int, scale f32) cpu_arch.SdUnetConv2d {
	raw := core.philox_randn_f32(seed, out_ch * in_ch * k * k)
	mut wt := []f32{len: raw.len}
	denom := f32(math.sqrt(f64(in_ch * k * k)))
	for i, v in raw {
		wt[i] = v * scale / denom
	}
	return cpu_arch.SdUnetConv2d{
		weight:   wt
		bias:     []f32{len: out_ch}
		in_ch:    in_ch
		out_ch:   out_ch
		kh:       k
		kw:       k
		stride_h: stride
		stride_w: stride
		pad_h:    pad
		pad_w:    pad
	}
}

fn ua_det_gn(ch int) cpu_arch.SdUnetGroupNorm {
	return cpu_arch.SdUnetGroupNorm{
		gamma: []f32{len: ch, init: f32(1.0)}
		beta:  []f32{len: ch}
	}
}

fn ua_det_resnet(seed u64, in_ch int, out_ch int, time_dim int) cpu_arch.SdUnetResnetWeights {
	has_sc := in_ch != out_ch
	return cpu_arch.SdUnetResnetWeights{
		in_ch:         in_ch
		out_ch:        out_ch
		norm1:         ua_det_gn(in_ch)
		conv1:         ua_det_conv(seed + 1, in_ch, out_ch, 3, 1, 1, 0.5)
		time_proj:     ua_det_linear(seed + 2, time_dim, out_ch, 0.3)
		norm2:         ua_det_gn(out_ch)
		conv2:         ua_det_conv(seed + 3, out_ch, out_ch, 3, 1, 1, 0.5)
		has_shortcut:  has_sc
		conv_shortcut: if has_sc {
			ua_det_conv(seed + 4, in_ch, out_ch, 1, 1, 0, 0.5)
		} else {
			cpu_arch.SdUnetConv2d{}
		}
	}
}

fn ua_tiny_odd_unet_cfg() cpu_arch.SdUnetConfig {
	return cpu_arch.SdUnetConfig{
		arch:                  .sd15
		in_channels:           4
		out_channels:          4
		block_channels:        [4, 4, 4, 4]
		layers_per_block:      1
		transformer_depths:    [0, 0, 0, 0]
		mid_transformer_depth: 0
		attention_head_dim:    2
		num_attention_heads:   2
		context_dim:           4
		time_embed_dim:        8
		num_groups:            2
		norm_eps:              1e-5
		use_micro_cond:        false
	}
}

fn ua_build_tiny_unet_weights(cfg cpu_arch.SdUnetConfig, seed u64) cpu_arch.SdUnetWeights {
	conv_in := ua_det_conv(seed + 100, cfg.in_channels, cfg.block_channels[0], 3, 1, 1,
		0.5)
	mut cur_ch := cfg.block_channels[0]
	mut res_chs := [cur_ch]
	mut down_blocks := []cpu_arch.SdUnetDownBlockWeights{cap: cfg.block_channels.len}
	for li, out_ch in cfg.block_channels {
		mut resnets := []cpu_arch.SdUnetResnetWeights{cap: cfg.layers_per_block}
		for ji in 0 .. cfg.layers_per_block {
			resnets << ua_det_resnet(seed + u64(1000 + li * 100 + ji * 10), cur_ch, out_ch,
				cfg.time_embed_dim)
			cur_ch = out_ch
			res_chs << cur_ch
		}
		has_ds := li < cfg.block_channels.len - 1
		ds := if has_ds {
			ua_det_conv(seed + u64(2000 + li * 10), cur_ch, cur_ch, 3, 2, 1, 0.5)
		} else {
			cpu_arch.SdUnetConv2d{}
		}
		if has_ds {
			res_chs << cur_ch
		}
		down_blocks << cpu_arch.SdUnetDownBlockWeights{
			resnets:        resnets
			has_downsample: has_ds
			downsample:     ds
		}
	}
	mid_block := cpu_arch.SdUnetMidBlockWeights{
		resnet1:       ua_det_resnet(seed + 5000, cur_ch, cur_ch, cfg.time_embed_dim)
		has_attention: false
		resnet2:       ua_det_resnet(seed + 5100, cur_ch, cur_ch, cfg.time_embed_dim)
	}
	mut up_blocks := []cpu_arch.SdUnetUpBlockWeights{cap: cfg.block_channels.len}
	for ui in 0 .. cfg.block_channels.len {
		level := cfg.block_channels.len - 1 - ui
		out_ch := cfg.block_channels[level]
		mut resnets := []cpu_arch.SdUnetResnetWeights{cap: cfg.layers_per_block + 1}
		for ji in 0 .. cfg.layers_per_block + 1 {
			sk_ch := res_chs.pop()
			resnets << ua_det_resnet(seed + u64(6000 + ui * 100 + ji * 10), cur_ch + sk_ch,
				out_ch, cfg.time_embed_dim)
			cur_ch = out_ch
		}
		has_up := level > 0
		us := if has_up {
			ua_det_conv(seed + u64(7000 + ui * 10), cur_ch, cur_ch, 3, 1, 1, 0.5)
		} else {
			cpu_arch.SdUnetConv2d{}
		}
		up_blocks << cpu_arch.SdUnetUpBlockWeights{
			resnets:      resnets
			has_upsample: has_up
			upsample:     us
		}
	}
	return cpu_arch.SdUnetWeights{
		time_mlp1:   ua_det_linear(seed + 10, cfg.block_channels[0], cfg.time_embed_dim, 0.4)
		time_mlp2:   ua_det_linear(seed + 11, cfg.time_embed_dim, cfg.time_embed_dim, 0.4)
		conv_in:     conv_in
		down_blocks: down_blocks
		mid_block:   mid_block
		up_blocks:   up_blocks
		norm_out:    ua_det_gn(cur_ch)
		conv_out:    ua_det_conv(seed + 9000, cur_ch, cfg.out_channels, 3, 1, 1, 0.5)
	}
}

fn ua_assert_all_finite(vals []f32, label string) {
	for i, v in vals {
		assert core.is_finite_f32(v), '${label}: non-finite value at ${i}: ${v}'
	}
}

fn test_check_upsample_target_dims_and_fail_closed() {
	assert cpu_arch.check_upsample_target_dims(41, 26, 41, 26, 'exact')! == false
	assert cpu_arch.check_upsample_target_dims(82, 52, 81, 51, 'both')! == true
	assert cpu_arch.check_upsample_target_dims(10, 6, 9, 6, 'h_only')! == true
	assert cpu_arch.check_upsample_target_dims(10, 6, 10, 5, 'w_only')! == true

	if _ := cpu_arch.check_upsample_target_dims(83, 52, 81, 51, 'dh_gt_1') {
		assert false, 'delta h > 1 must fail closed'
	}
	if _ := cpu_arch.check_upsample_target_dims(82, 53, 81, 51, 'dw_gt_1') {
		assert false, 'delta w > 1 must fail closed'
	}
	if _ := cpu_arch.check_upsample_target_dims(80, 51, 81, 51, 'undersized') {
		assert false, 'up < target must fail closed'
	}
	if _ := cpu_arch.check_upsample_target_dims(0, 51, 0, 51, 'zero') {
		assert false, 'zero dims must fail closed'
	}
	if _ := cpu_arch.check_upsample_target_dims(-2, 10, -2, 10, 'neg') {
		assert false, 'negative dims must fail closed'
	}

	// Direct maybe_crop_upsample_bf16_gpu coverage (identity pass-through + fail-closed).
	mut scope := gpu_weights.GpuBufScope{}
	sentinel := unsafe { voidptr(u64(0x1000)) }
	got_ptr, got_h, got_w := maybe_crop_upsample_bf16_gpu(mut scope, sentinel, 2, 3, 41,
		26, 41, 26, unsafe { nil }, 'gpu_id')!
	assert got_ptr == sentinel && got_h == 41 && got_w == 26
	if _, _, _ := maybe_crop_upsample_bf16_gpu(mut scope, sentinel, 2, 3, 83, 52, 81, 51,
		unsafe { nil }, 'gpu_dh_gt_1')
	{
		assert false, 'delta h > 1 must fail closed in maybe_crop_upsample_bf16_gpu'
	}
	if _, _, _ := maybe_crop_upsample_bf16_gpu(mut scope, sentinel, 2, 3, 80, 51, 81, 51,
		unsafe { nil }, 'gpu_undersized')
	{
		assert false, 'undersized must fail closed in maybe_crop_upsample_bf16_gpu'
	}
	if _, _, _ := maybe_crop_upsample_bf16_gpu(mut scope, sentinel, 2, 3, 0, 0, 1, 1,
		unsafe { nil }, 'gpu_zero')
	{
		assert false, 'zero dims must fail closed in maybe_crop_upsample_bf16_gpu'
	}
}

fn test_crop_nchw_f32_cpu_exact_and_errors() {
	// Reproduce 82x52 -> 81x51 crop across batch=2, channels=3.
	b := 2
	c := 3
	sh := 82
	sw := 52
	dh := 81
	dw := 51
	mut src := []f32{len: b * c * sh * sw}
	for p in 0 .. b * c {
		for r in 0 .. sh {
			for col in 0 .. sw {
				src[(p * sh + r) * sw + col] = f32(p * 10000 + r * 100 + col)
			}
		}
	}
	cropped, oh, ow := cpu_arch.maybe_crop_upsample_f32_cpu(src, b, c, sh, sw, dh, dw, 'cpu_82x52')!
	assert oh == dh && ow == dw && cropped.len == b * c * dh * dw
	for p in 0 .. b * c {
		for r in 0 .. dh {
			for col in 0 .. dw {
				got := cropped[(p * dh + r) * dw + col]
				exp := f32(p * 10000 + r * 100 + col)
				assert got == exp, 'mismatch p=${p} r=${r} col=${col}: ${got} != ${exp}'
			}
		}
	}
	// Identity path.
	id, ih, iw := cpu_arch.maybe_crop_upsample_f32_cpu(cropped, b, c, dh, dw, dh, dw, 'cpu_id')!
	assert ih == dh && iw == dw && id == cropped

	// Height-only crop path.
	h_src := []f32{len: 2 * 10 * 6, init: f32(1.0)}
	h_out, hh, hw := cpu_arch.maybe_crop_upsample_f32_cpu(h_src, 1, 2, 10, 6, 9, 6, 'cpu_h')!
	assert hh == 9 && hw == 6 && h_out.len == 2 * 9 * 6

	// Fail-closed error checks.
	if _ := cpu_arch.crop_nchw_f32_cpu(src, b, c, sh, sw, sh + 1, dw) {
		assert false, 'dst_h > src_h must fail'
	}
	if _ := cpu_arch.crop_nchw_f32_cpu(src[..10], b, c, sh, sw, dh, dw) {
		assert false, 'short src len must fail'
	}
	if _ := cpu_arch.crop_nchw_f32_cpu(src, 0, c, sh, sw, dh, dw) {
		assert false, 'zero batch must fail'
	}
}

fn test_sd_unet_forward_odd_latent_17x11_cpu() {
	cfg := ua_tiny_odd_unet_cfg()
	cfg.validate()!
	w := ua_build_tiny_unet_weights(cfg, 4242)
	pipe := cpu_arch.SdUnetPipeline{
		cfg:     cfg
		weights: w
	}
	lat_w := 11
	lat_h := 17
	lat := core.philox_randn_f32(99, cfg.in_channels * lat_h * lat_w)
	ctx := core.philox_randn_f32(101, 2 * cfg.context_dim)
	out := cpu_arch.sd_unet_forward(&pipe, lat, lat_w, lat_h, 1.0, ctx, 2, []f32{}, cpu_arch.SdxlMicroCond{},
		[], [], [][]f32{}, 0, 0, 0.5)!
	assert out.len == cfg.out_channels * lat_h * lat_w
	ua_assert_all_finite(out, 'sd_unet_forward_17x11')
}

fn test_gpu_sd_flux_wave5_pub_fn_coverage() {
	d2_check_rc(0, 'ok') or { panic(err) }
	if _ := d2_check_rc(-1, 'fail') {
		assert false, 'non-zero rc must fail d2_check_rc'
	}
	mut w := gpu_weights.GpuModelWeights{}
	assert (strip_diffusion_model_prefix(mut w) or { panic(err) }) == 0
	assert (canonicalize_sd35_gpu_weights(mut w) or { panic(err) }) == 0
	assert (canonicalize_ldm_gpu_weights(mut w, .sdxl, cuda.Stream{}) or { panic(err) }) == 0

	mut scratch := FluxScratch{}
	cfg := cpu_arch.Flux3KleinConfig{}
	if _ := gpu_flux3_klein_forward_into_ex(mut w, &cfg, mut scratch, unsafe { nil }, 0, 0, unsafe { nil }, 0, f32(0.5), f32(0.0), map[string][]gpu_weights.GpuLoraAdapter{}, false, unsafe { nil }, unsafe { nil }, cuda.Stream{}) {
		assert false, 'nil flux3 forward must fail'
	}
}
