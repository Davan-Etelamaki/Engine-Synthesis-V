// Unit and GPU differential tests for odd-latent UNet decoder upsample alignment.
// Targets: check_upsample_target_dims, crop_nchw_f32_cpu, maybe_crop_upsample_f32_cpu,
// crop_nchw_bf16_gpu, maybe_crop_upsample_bf16_gpu, sd_unet_forward,
// gpu_unet_sd_forward_with_scope, gpu_unet_forward_cfg_batched.
module diffusion

import cuda
import math

fn ua_f32_to_bf16(x f32) u16 {
	u := math.f32_bits(x)
	if (u & 0x7f800000) == 0x7f800000 && (u & 0x007fffff) != 0 {
		return u16((u >> 16) | 0x0040)
	}
	bias := u32(0x00007fff) + ((u >> 16) & 1)
	return u16((u + bias) >> 16)
}

fn ua_bf16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

fn ua_det_linear(seed u64, in_dim int, out_dim int, scale f32) SdUnetLinear {
	raw := philox_randn_f32(seed, out_dim * in_dim)
	mut wt := []f32{len: raw.len}
	denom := f32(math.sqrt(f64(in_dim)))
	for i, v in raw {
		wt[i] = v * scale / denom
	}
	return SdUnetLinear{
		weight:  wt
		bias:    []f32{len: out_dim}
		in_dim:  in_dim
		out_dim: out_dim
	}
}

fn ua_det_conv(seed u64, in_ch int, out_ch int, k int, stride int, pad int, scale f32) SdUnetConv2d {
	raw := philox_randn_f32(seed, out_ch * in_ch * k * k)
	mut wt := []f32{len: raw.len}
	denom := f32(math.sqrt(f64(in_ch * k * k)))
	for i, v in raw {
		wt[i] = v * scale / denom
	}
	return SdUnetConv2d{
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

fn ua_det_gn(ch int) SdUnetGroupNorm {
	return SdUnetGroupNorm{
		gamma: []f32{len: ch, init: f32(1.0)}
		beta:  []f32{len: ch}
	}
}

fn ua_det_resnet(seed u64, in_ch int, out_ch int, time_dim int) SdUnetResnetWeights {
	has_sc := in_ch != out_ch
	return SdUnetResnetWeights{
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
			SdUnetConv2d{}
		}
	}
}

fn ua_tiny_odd_unet_cfg() SdUnetConfig {
	return SdUnetConfig{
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

fn ua_build_tiny_unet_weights(cfg SdUnetConfig, seed u64) SdUnetWeights {
	conv_in := ua_det_conv(seed + 100, cfg.in_channels, cfg.block_channels[0], 3, 1, 1,
		0.5)
	mut cur_ch := cfg.block_channels[0]
	mut res_chs := [cur_ch]
	mut down_blocks := []SdUnetDownBlockWeights{cap: cfg.block_channels.len}
	for li, out_ch in cfg.block_channels {
		mut resnets := []SdUnetResnetWeights{cap: cfg.layers_per_block}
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
			SdUnetConv2d{}
		}
		if has_ds {
			res_chs << cur_ch
		}
		down_blocks << SdUnetDownBlockWeights{
			resnets:        resnets
			has_downsample: has_ds
			downsample:     ds
		}
	}
	mid_block := SdUnetMidBlockWeights{
		resnet1:       ua_det_resnet(seed + 5000, cur_ch, cur_ch, cfg.time_embed_dim)
		has_attention: false
		resnet2:       ua_det_resnet(seed + 5100, cur_ch, cur_ch, cfg.time_embed_dim)
	}
	mut up_blocks := []SdUnetUpBlockWeights{cap: cfg.block_channels.len}
	for ui in 0 .. cfg.block_channels.len {
		level := cfg.block_channels.len - 1 - ui
		out_ch := cfg.block_channels[level]
		mut resnets := []SdUnetResnetWeights{cap: cfg.layers_per_block + 1}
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
			SdUnetConv2d{}
		}
		up_blocks << SdUnetUpBlockWeights{
			resnets:      resnets
			has_upsample: has_up
			upsample:     us
		}
	}
	return SdUnetWeights{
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
		assert is_finite_f32(v), '${label}: non-finite value at ${i}: ${v}'
	}
}

fn test_check_upsample_target_dims_and_fail_closed() {
	assert check_upsample_target_dims(41, 26, 41, 26, 'exact')! == false
	assert check_upsample_target_dims(82, 52, 81, 51, 'both')! == true
	assert check_upsample_target_dims(10, 6, 9, 6, 'h_only')! == true
	assert check_upsample_target_dims(10, 6, 10, 5, 'w_only')! == true

	if _ := check_upsample_target_dims(83, 52, 81, 51, 'dh_gt_1') {
		assert false, 'delta h > 1 must fail closed'
	}
	if _ := check_upsample_target_dims(82, 53, 81, 51, 'dw_gt_1') {
		assert false, 'delta w > 1 must fail closed'
	}
	if _ := check_upsample_target_dims(80, 51, 81, 51, 'undersized') {
		assert false, 'up < target must fail closed'
	}
	if _ := check_upsample_target_dims(0, 51, 0, 51, 'zero') {
		assert false, 'zero dims must fail closed'
	}
	if _ := check_upsample_target_dims(-2, 10, -2, 10, 'neg') {
		assert false, 'negative dims must fail closed'
	}

	// Direct maybe_crop_upsample_bf16_gpu coverage (identity pass-through + fail-closed).
	mut scope := GpuBufScope{}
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
	cropped, oh, ow := maybe_crop_upsample_f32_cpu(src, b, c, sh, sw, dh, dw, 'cpu_82x52')!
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
	id, ih, iw := maybe_crop_upsample_f32_cpu(cropped, b, c, dh, dw, dh, dw, 'cpu_id')!
	assert ih == dh && iw == dw && id == cropped

	// Height-only crop path.
	h_src := []f32{len: 2 * 10 * 6, init: f32(1.0)}
	h_out, hh, hw := maybe_crop_upsample_f32_cpu(h_src, 1, 2, 10, 6, 9, 6, 'cpu_h')!
	assert hh == 9 && hw == 6 && h_out.len == 2 * 9 * 6

	// Fail-closed error checks.
	if _ := crop_nchw_f32_cpu(src, b, c, sh, sw, sh + 1, dw) {
		assert false, 'dst_h > src_h must fail'
	}
	if _ := crop_nchw_f32_cpu(src[..10], b, c, sh, sw, dh, dw) {
		assert false, 'short src len must fail'
	}
	if _ := crop_nchw_f32_cpu(src, 0, c, sh, sw, dh, dw) {
		assert false, 'zero batch must fail'
	}
}

fn test_sd_unet_forward_odd_latent_17x11_cpu() {
	cfg := ua_tiny_odd_unet_cfg()
	cfg.validate()!
	w := ua_build_tiny_unet_weights(cfg, 4242)
	pipe := SdUnetPipeline{
		cfg:     cfg
		weights: w
	}
	lat_w := 11
	lat_h := 17
	lat := philox_randn_f32(99, cfg.in_channels * lat_h * lat_w)
	ctx := philox_randn_f32(101, 2 * cfg.context_dim)
	out := sd_unet_forward(&pipe, lat, lat_w, lat_h, 1.0, ctx, 2, []f32{}, SdxlMicroCond{},
		[], [], [][]f32{}, 0, 0, 0.5)!
	assert out.len == cfg.out_channels * lat_h * lat_w
	ua_assert_all_finite(out, 'sd_unet_forward_17x11')
}

fn test_crop_nchw_bf16_gpu_and_odd_unet_gpu() {
	$if cuda ? {
		stream := cuda.stream_create_non_blocking()
		assert stream != unsafe { nil }
		defer {
			cuda.stream_destroy(stream)
		}
		// 1. Exact bit-level GPU crop for 82x52 -> 81x51, height-only 10x6 -> 9x6, and identity.
		b := 2
		c := 3
		sh := 82
		sw := 52
		dh := 81
		dw := 51
		mut host_src := []u16{len: b * c * sh * sw}
		for p in 0 .. b * c {
			for r in 0 .. sh {
				for col in 0 .. sw {
					host_src[(p * sh + r) * sw + col] = ua_f32_to_bf16(f32(p * 256 + (r % 64) * 4 + (col % 4)))
				}
			}
		}
		src_bytes := u64(host_src.len) * 2
		dst_bytes := u64(b * c * dh * dw) * 2
		d_src := cuda.malloc_device(src_bytes) or { panic(err) }
		d_dst := cuda.malloc_device(dst_bytes) or { panic(err) }
		d_id := cuda.malloc_device(src_bytes) or { panic(err) }
		defer {
			cuda.free_device(d_src)
			cuda.free_device(d_dst)
			cuda.free_device(d_id)
		}
		assert cuda.memcpy_async(d_src, host_src.data, src_bytes, cuda.cuda_memcpy_host_to_device,
			stream) == 0
		crop_nchw_bf16_gpu(d_src, d_dst, b, c, sh, sw, dh, dw, stream)!
		crop_nchw_bf16_gpu(d_src, d_id, b, c, sh, sw, sh, sw, stream)!
		mut align_scope := GpuBufScope{}
		defer {
			align_scope.free_all()
		}
		d_sc_dst, sc_h, sc_w := maybe_crop_upsample_bf16_gpu(mut align_scope, d_src, b,
			c, sh, sw, dh, dw, stream, 'gpu_scoped_82x52')!
		assert sc_h == dh && sc_w == dw
		assert cuda.stream_synchronize(stream) == 0
		mut got_dst := []u16{len: b * c * dh * dw}
		mut got_sc_dst := []u16{len: b * c * dh * dw}
		mut got_id := []u16{len: host_src.len}
		assert cuda.memcpy_sync(got_dst.data, d_dst, dst_bytes, cuda.cuda_memcpy_device_to_host) == 0
		assert cuda.memcpy_sync(got_sc_dst.data, d_sc_dst, dst_bytes, cuda.cuda_memcpy_device_to_host) == 0
		assert cuda.memcpy_sync(got_id.data, d_id, src_bytes, cuda.cuda_memcpy_device_to_host) == 0
		assert got_id == host_src
		assert got_sc_dst == got_dst
		for p in 0 .. b * c {
			for r in 0 .. dh {
				for col in 0 .. dw {
					assert got_dst[(p * dh + r) * dw + col] == host_src[(p * sh + r) * sw + col]
				}
			}
		}
		// Height-only crop 10x6 -> 9x6 (contiguous plane memcpy path).
		mut h_host := []u16{len: 2 * 10 * 6}
		for i in 0 .. h_host.len {
			h_host[i] = u16(i + 1)
		}
		d_hs := cuda.malloc_device(u64(h_host.len) * 2) or { panic(err) }
		d_hd := cuda.malloc_device(u64(2 * 9 * 6) * 2) or { panic(err) }
		defer {
			cuda.free_device(d_hs)
			cuda.free_device(d_hd)
		}
		assert cuda.memcpy_async(d_hs, h_host.data, u64(h_host.len) * 2,
			cuda.cuda_memcpy_host_to_device, stream) == 0
		crop_nchw_bf16_gpu(d_hs, d_hd, 1, 2, 10, 6, 9, 6, stream)!
		assert cuda.stream_synchronize(stream) == 0
		mut got_hd := []u16{len: 2 * 9 * 6}
		assert cuda.memcpy_sync(got_hd.data, d_hd, u64(got_hd.len) * 2,
			cuda.cuda_memcpy_device_to_host) == 0
		for p in 0 .. 2 {
			for i in 0 .. 9 * 6 {
				assert got_hd[p * 54 + i] == h_host[p * 60 + i]
			}
		}
		// Fail-closed guards.
		if _ := crop_nchw_bf16_gpu(unsafe { nil }, d_dst, 1, 1, 4, 4, 3, 3, stream) {
			assert false, 'nil src must fail'
		}
		if _ := crop_nchw_bf16_gpu(d_src, d_src, 1, 1, 4, 4, 3, 3, stream) {
			assert false, 'in-place crop must fail'
		}
		if _ := crop_nchw_bf16_gpu(d_src, d_dst, 1, 1, 4, 4, 5, 4, stream) {
			assert false, 'dst > src must fail'
		}

		// 2. Full odd-latent 17x11 UNet forward on GPU (single + CFG-batched) vs CPU oracle.
		cfg := ua_tiny_odd_unet_cfg()
		w := ua_build_tiny_unet_weights(cfg, 4242)
		mut gw := GpuModelWeights{
			arch: .sd15
		}
		ua_upload_unet(mut gw, &w, stream)
		defer {
			free_gpu_weights(mut gw)
		}
		lat_w := 11
		lat_h := 17
		lat := philox_randn_f32(99, cfg.in_channels * lat_h * lat_w)
		pos_ctx := philox_randn_f32(101, 2 * cfg.context_dim)
		neg_ctx := philox_randn_f32(202, 2 * cfg.context_dim)
		pipe := SdUnetPipeline{
			cfg:     cfg
			weights: w
		}
		ref_pos := sd_unet_forward(&pipe, lat, lat_w, lat_h, 1.0, pos_ctx, 2, []f32{},
			SdxlMicroCond{}, [], [], [][]f32{}, 0, 0, 0.5)!
		ref_neg := sd_unet_forward(&pipe, lat, lat_w, lat_h, 1.0, neg_ctx, 2, []f32{},
			SdxlMicroCond{}, [], [], [][]f32{}, 0, 0, 0.5)!
		d_lat := ua_upload_bf16(lat, stream)
		d_pctx := ua_upload_bf16(pos_ctx, stream)
		d_nctx := ua_upload_bf16(neg_ctx, stream)
		d_out_s := cuda.malloc_device(u64(lat.len) * 2) or { panic(err) }
		d_out_p := cuda.malloc_device(u64(lat.len) * 2) or { panic(err) }
		d_out_n := cuda.malloc_device(u64(lat.len) * 2) or { panic(err) }
		d_nf := cuda.malloc_device(4) or { panic(err) }
		defer {
			cuda.free_device(d_lat)
			cuda.free_device(d_pctx)
			cuda.free_device(d_nctx)
			cuda.free_device(d_out_s)
			cuda.free_device(d_out_p)
			cuda.free_device(d_out_n)
			cuda.free_device(d_nf)
		}
		zero_i := int(0)
		assert cuda.memcpy_async(d_nf, &zero_i, 4, cuda.cuda_memcpy_host_to_device, stream) == 0
		mut scope := GpuBufScope{}
		defer {
			scope.free_all()
		}
		gpu_unet_sd_forward_with_scope(&cfg, mut gw, mut scope, GpuSdUnetForwardParams{
			d_latent:    d_lat
			width:       lat_w
			height:      lat_h
			sigma:       1.0
			d_context:   d_pctx
			ctx_len:     2
			d_out_eps:   d_out_s
			step_frac:   0.5
			d_nonfinite: unsafe { &int(d_nf) }
		}, stream)!
		scope.reset()
		gpu_unet_forward_cfg_batched(&cfg, mut gw, mut scope, GpuSdUnetCfgBatchedParams{
			d_latent:    d_lat
			width:       lat_w
			height:      lat_h
			sigma:       1.0
			d_pos_ctx:   d_pctx
			pos_ctx_len: 2
			d_neg_ctx:   d_nctx
			neg_ctx_len: 2
			d_out_pos:   d_out_p
			d_out_neg:   d_out_n
			step_frac:   0.5
			d_nonfinite: unsafe { &int(d_nf) }
		}, stream)!
		assert cuda.stream_synchronize(stream) == 0
		mut nf_val := int(1)
		assert cuda.memcpy_sync(&nf_val, d_nf, 4, cuda.cuda_memcpy_device_to_host) == 0
		assert nf_val == 0
		got_s := ua_download_bf16(d_out_s, lat.len, stream)
		got_p := ua_download_bf16(d_out_p, lat.len, stream)
		got_n := ua_download_bf16(d_out_n, lat.len, stream)
		ua_assert_rel_l2(got_s, ref_pos, 0.03, 'gpu_unet_sd_17x11')
		ua_assert_rel_l2(got_p, ref_pos, 0.03, 'gpu_unet_b2_pos_17x11')
		ua_assert_rel_l2(got_n, ref_neg, 0.03, 'gpu_unet_b2_neg_17x11')
		ua_assert_rel_l2(got_p, got_s, 1e-2, 'gpu_unet_b2_vs_single_17x11')
	}
}

fn ua_upload_bf16(vals []f32, stream cuda.Stream) voidptr {
	mut bf := []u16{len: vals.len}
	for i, v in vals {
		bf[i] = ua_f32_to_bf16(v)
	}
	bytes := u64(bf.len) * 2
	ptr := cuda.malloc_device(bytes) or { panic(err) }
	assert cuda.memcpy_async(ptr, bf.data, bytes, cuda.cuda_memcpy_host_to_device, stream) == 0
	assert cuda.stream_synchronize(stream) == 0
	return ptr
}

fn ua_download_bf16(ptr voidptr, count int, stream cuda.Stream) []f32 {
	assert cuda.stream_synchronize(stream) == 0
	mut bf := []u16{len: count}
	assert cuda.memcpy_sync(bf.data, ptr, u64(count) * 2, cuda.cuda_memcpy_device_to_host) == 0
	mut out := []f32{len: count}
	for i, b in bf {
		out[i] = ua_bf16_to_f32(b)
	}
	return out
}

fn ua_upload_vec(mut gw GpuModelWeights, key string, data []f32, shape []i64, stream cuda.Stream) {
	ptr := ua_upload_bf16(data, stream)
	gw.dense_tensors[key] = GpuTensorBuf{
		name:    key
		dev_ptr: ptr
		bytes:   u64(data.len) * 2
		shape:   shape
		dtype:   'BF16'
	}
}

fn ua_upload_linear(mut gw GpuModelWeights, key string, l &SdUnetLinear, stream cuda.Stream) {
	ua_upload_vec(mut gw, '${key}.weight', l.weight, [i64(l.out_dim), i64(l.in_dim)], stream)
	if l.bias.len > 0 {
		ua_upload_vec(mut gw, '${key}.bias', l.bias, [i64(l.out_dim)], stream)
	}
}

fn ua_upload_conv(mut gw GpuModelWeights, key string, c &SdUnetConv2d, stream cuda.Stream) {
	ua_upload_vec(mut gw, '${key}.weight', c.weight, [i64(c.out_ch), i64(c.in_ch), i64(c.kh),
		i64(c.kw)], stream)
	if c.bias.len > 0 {
		ua_upload_vec(mut gw, '${key}.bias', c.bias, [i64(c.out_ch)], stream)
	}
}

fn ua_upload_gn(mut gw GpuModelWeights, key string, gn &SdUnetGroupNorm, stream cuda.Stream) {
	ua_upload_vec(mut gw, '${key}.gamma', gn.gamma, [i64(gn.gamma.len)], stream)
	ua_upload_vec(mut gw, '${key}.beta', gn.beta, [i64(gn.beta.len)], stream)
}

fn ua_upload_resnet(mut gw GpuModelWeights, key string, r &SdUnetResnetWeights, stream cuda.Stream) {
	ua_upload_gn(mut gw, '${key}.norm1', &r.norm1, stream)
	ua_upload_conv(mut gw, '${key}.conv1', &r.conv1, stream)
	ua_upload_linear(mut gw, '${key}.time_proj', &r.time_proj, stream)
	ua_upload_gn(mut gw, '${key}.norm2', &r.norm2, stream)
	ua_upload_conv(mut gw, '${key}.conv2', &r.conv2, stream)
	if r.has_shortcut {
		ua_upload_conv(mut gw, '${key}.conv_shortcut', &r.conv_shortcut, stream)
	}
}

fn ua_upload_unet(mut gw GpuModelWeights, w &SdUnetWeights, stream cuda.Stream) {
	ua_upload_linear(mut gw, 'time_mlp1', &w.time_mlp1, stream)
	ua_upload_linear(mut gw, 'time_mlp2', &w.time_mlp2, stream)
	ua_upload_conv(mut gw, 'conv_in', &w.conv_in, stream)
	for li, blk in w.down_blocks {
		for ji, rn in blk.resnets {
			ua_upload_resnet(mut gw, 'down_blocks.${li}.resnets.${ji}', &rn, stream)
		}
		if blk.has_downsample {
			ua_upload_conv(mut gw, 'down_blocks.${li}.downsample', &blk.downsample, stream)
		}
	}
	ua_upload_resnet(mut gw, 'mid_block.resnet1', &w.mid_block.resnet1, stream)
	ua_upload_resnet(mut gw, 'mid_block.resnet2', &w.mid_block.resnet2, stream)
	for ui, blk in w.up_blocks {
		for ji, rn in blk.resnets {
			ua_upload_resnet(mut gw, 'up_blocks.${ui}.resnets.${ji}', &rn, stream)
		}
		if blk.has_upsample {
			ua_upload_conv(mut gw, 'up_blocks.${ui}.upsample', &blk.upsample, stream)
		}
	}
	ua_upload_gn(mut gw, 'norm_out', &w.norm_out, stream)
	ua_upload_conv(mut gw, 'conv_out', &w.conv_out, stream)
}

fn ua_assert_rel_l2(got []f32, ref []f32, max_rel_l2 f64, label string) {
	assert got.len == ref.len, '${label}: len mismatch ${got.len} != ${ref.len}'
	mut err_sq := 0.0
	mut ref_sq := 0.0
	for i in 0 .. ref.len {
		assert is_finite_f32(got[i]), '${label}: non-finite got[${i}]'
		assert is_finite_f32(ref[i]), '${label}: non-finite ref[${i}]'
		d := f64(got[i]) - f64(ref[i])
		err_sq += d * d
		ref_sq += f64(ref[i]) * f64(ref[i])
	}
	rel_l2 := if ref_sq > 1e-24 { math.sqrt(err_sq / ref_sq) } else { math.sqrt(err_sq) }
	assert rel_l2 < max_rel_l2, '${label}: rel_l2=${rel_l2:.6f} >= ${max_rel_l2:.6f}'
}
