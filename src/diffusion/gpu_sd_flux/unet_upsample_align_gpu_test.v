// GPU differential parity tests for odd-latent UNet decoder upsample alignment.
// Targets: crop_nchw_bf16_gpu, maybe_crop_upsample_bf16_gpu,
// gpu_unet_sd_forward_with_scope, gpu_unet_forward_cfg_batched.
// Invariants: fail-closed CUDA check; exact BF16 crop parity; rel_l2 < 0.03 vs CPU oracle;
// zero NaN/Inf (d_nonfinite == 0); zero leaked VRAM.
module gpu_sd_flux

import cuda
import math
import diffusion.core
import diffusion.cpu_arch
import diffusion.gpu_weights

fn uag_f32_to_bf16(x f32) u16 {
	u := math.f32_bits(x)
	if (u & 0x7f800000) == 0x7f800000 && (u & 0x007fffff) != 0 {
		return u16((u >> 16) | 0x0040)
	}
	bias := u32(0x00007fff) + ((u >> 16) & 1)
	return u16((u + bias) >> 16)
}

fn uag_bf16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

fn uag_det_linear(seed u64, in_dim int, out_dim int, scale f32) cpu_arch.SdUnetLinear {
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

fn uag_det_conv(seed u64, in_ch int, out_ch int, k int, stride int, pad int, scale f32) cpu_arch.SdUnetConv2d {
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

fn uag_det_gn(ch int) cpu_arch.SdUnetGroupNorm {
	return cpu_arch.SdUnetGroupNorm{
		gamma: []f32{len: ch, init: f32(1.0)}
		beta:  []f32{len: ch}
	}
}

fn uag_det_resnet(seed u64, in_ch int, out_ch int, time_dim int) cpu_arch.SdUnetResnetWeights {
	has_sc := in_ch != out_ch
	return cpu_arch.SdUnetResnetWeights{
		in_ch:         in_ch
		out_ch:        out_ch
		norm1:         uag_det_gn(in_ch)
		conv1:         uag_det_conv(seed + 1, in_ch, out_ch, 3, 1, 1, 0.5)
		time_proj:     uag_det_linear(seed + 2, time_dim, out_ch, 0.3)
		norm2:         uag_det_gn(out_ch)
		conv2:         uag_det_conv(seed + 3, out_ch, out_ch, 3, 1, 1, 0.5)
		has_shortcut:  has_sc
		conv_shortcut: if has_sc {
			uag_det_conv(seed + 4, in_ch, out_ch, 1, 1, 0, 0.5)
		} else {
			cpu_arch.SdUnetConv2d{}
		}
	}
}

fn uag_tiny_odd_unet_cfg() cpu_arch.SdUnetConfig {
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

fn uag_build_tiny_unet_weights(cfg cpu_arch.SdUnetConfig, seed u64) cpu_arch.SdUnetWeights {
	conv_in := uag_det_conv(seed + 100, cfg.in_channels, cfg.block_channels[0], 3, 1, 1,
		0.5)
	mut cur_ch := cfg.block_channels[0]
	mut res_chs := [cur_ch]
	mut down_blocks := []cpu_arch.SdUnetDownBlockWeights{cap: cfg.block_channels.len}
	for li, out_ch in cfg.block_channels {
		mut resnets := []cpu_arch.SdUnetResnetWeights{cap: cfg.layers_per_block}
		for ji in 0 .. cfg.layers_per_block {
			resnets << uag_det_resnet(seed + u64(1000 + li * 100 + ji * 10), cur_ch, out_ch,
				cfg.time_embed_dim)
			cur_ch = out_ch
			res_chs << cur_ch
		}
		has_ds := li < cfg.block_channels.len - 1
		ds := if has_ds {
			uag_det_conv(seed + u64(2000 + li * 10), cur_ch, cur_ch, 3, 2, 1, 0.5)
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
		resnet1:       uag_det_resnet(seed + 5000, cur_ch, cur_ch, cfg.time_embed_dim)
		has_attention: false
		resnet2:       uag_det_resnet(seed + 5100, cur_ch, cur_ch, cfg.time_embed_dim)
	}
	mut up_blocks := []cpu_arch.SdUnetUpBlockWeights{cap: cfg.block_channels.len}
	for ui in 0 .. cfg.block_channels.len {
		level := cfg.block_channels.len - 1 - ui
		out_ch := cfg.block_channels[level]
		mut resnets := []cpu_arch.SdUnetResnetWeights{cap: cfg.layers_per_block + 1}
		for ji in 0 .. cfg.layers_per_block + 1 {
			sk_ch := res_chs.pop()
			resnets << uag_det_resnet(seed + u64(6000 + ui * 100 + ji * 10), cur_ch + sk_ch,
				out_ch, cfg.time_embed_dim)
			cur_ch = out_ch
		}
		has_up := level > 0
		us := if has_up {
			uag_det_conv(seed + u64(7000 + ui * 10), cur_ch, cur_ch, 3, 1, 1, 0.5)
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
		time_mlp1:   uag_det_linear(seed + 10, cfg.block_channels[0], cfg.time_embed_dim, 0.4)
		time_mlp2:   uag_det_linear(seed + 11, cfg.time_embed_dim, cfg.time_embed_dim, 0.4)
		conv_in:     conv_in
		down_blocks: down_blocks
		mid_block:   mid_block
		up_blocks:   up_blocks
		norm_out:    uag_det_gn(cur_ch)
		conv_out:    uag_det_conv(seed + 9000, cur_ch, cfg.out_channels, 3, 1, 1, 0.5)
	}
}

fn uag_upload_bf16(vals []f32, stream cuda.Stream) voidptr {
	mut bf := []u16{len: vals.len}
	for i, v in vals {
		bf[i] = uag_f32_to_bf16(v)
	}
	bytes := u64(bf.len) * 2
	ptr := cuda.malloc_device(bytes) or { panic(err) }
	assert cuda.memcpy_async(ptr, bf.data, bytes, cuda.cuda_memcpy_host_to_device, stream) == 0
	assert cuda.stream_synchronize(stream) == 0
	return ptr
}

fn uag_download_bf16(ptr voidptr, count int, stream cuda.Stream) []f32 {
	assert cuda.stream_synchronize(stream) == 0
	mut bf := []u16{len: count}
	assert cuda.memcpy_sync(bf.data, ptr, u64(count) * 2, cuda.cuda_memcpy_device_to_host) == 0
	mut out := []f32{len: count}
	for i, b in bf {
		out[i] = uag_bf16_to_f32(b)
	}
	return out
}

fn uag_upload_vec(mut gw gpu_weights.GpuModelWeights, key string, data []f32, shape []i64, stream cuda.Stream) {
	ptr := uag_upload_bf16(data, stream)
	gw.dense_tensors[key] = gpu_weights.GpuTensorBuf{
		name:    key
		dev_ptr: ptr
		bytes:   u64(data.len) * 2
		shape:   shape
		dtype:   'BF16'
	}
}

fn uag_upload_linear(mut gw gpu_weights.GpuModelWeights, key string, l &cpu_arch.SdUnetLinear, stream cuda.Stream) {
	uag_upload_vec(mut gw, '${key}.weight', l.weight, [i64(l.out_dim), i64(l.in_dim)], stream)
	if l.bias.len > 0 {
		uag_upload_vec(mut gw, '${key}.bias', l.bias, [i64(l.out_dim)], stream)
	}
}

fn uag_upload_conv(mut gw gpu_weights.GpuModelWeights, key string, c &cpu_arch.SdUnetConv2d, stream cuda.Stream) {
	uag_upload_vec(mut gw, '${key}.weight', c.weight, [i64(c.out_ch), i64(c.in_ch), i64(c.kh),
		i64(c.kw)], stream)
	if c.bias.len > 0 {
		uag_upload_vec(mut gw, '${key}.bias', c.bias, [i64(c.out_ch)], stream)
	}
}

fn uag_upload_gn(mut gw gpu_weights.GpuModelWeights, key string, gn &cpu_arch.SdUnetGroupNorm, stream cuda.Stream) {
	uag_upload_vec(mut gw, '${key}.gamma', gn.gamma, [i64(gn.gamma.len)], stream)
	uag_upload_vec(mut gw, '${key}.beta', gn.beta, [i64(gn.beta.len)], stream)
}

fn uag_upload_resnet(mut gw gpu_weights.GpuModelWeights, key string, r &cpu_arch.SdUnetResnetWeights, stream cuda.Stream) {
	uag_upload_gn(mut gw, '${key}.norm1', &r.norm1, stream)
	uag_upload_conv(mut gw, '${key}.conv1', &r.conv1, stream)
	uag_upload_linear(mut gw, '${key}.time_proj', &r.time_proj, stream)
	uag_upload_gn(mut gw, '${key}.norm2', &r.norm2, stream)
	uag_upload_conv(mut gw, '${key}.conv2', &r.conv2, stream)
	if r.has_shortcut {
		uag_upload_conv(mut gw, '${key}.conv_shortcut', &r.conv_shortcut, stream)
	}
}

fn uag_upload_unet(mut gw gpu_weights.GpuModelWeights, w &cpu_arch.SdUnetWeights, stream cuda.Stream) {
	uag_upload_linear(mut gw, 'time_mlp1', &w.time_mlp1, stream)
	uag_upload_linear(mut gw, 'time_mlp2', &w.time_mlp2, stream)
	uag_upload_conv(mut gw, 'conv_in', &w.conv_in, stream)
	for li, blk in w.down_blocks {
		for ji, rn in blk.resnets {
			uag_upload_resnet(mut gw, 'down_blocks.${li}.resnets.${ji}', &rn, stream)
		}
		if blk.has_downsample {
			uag_upload_conv(mut gw, 'down_blocks.${li}.downsample', &blk.downsample, stream)
		}
	}
	uag_upload_resnet(mut gw, 'mid_block.resnet1', &w.mid_block.resnet1, stream)
	uag_upload_resnet(mut gw, 'mid_block.resnet2', &w.mid_block.resnet2, stream)
	for ui, blk in w.up_blocks {
		for ji, rn in blk.resnets {
			uag_upload_resnet(mut gw, 'up_blocks.${ui}.resnets.${ji}', &rn, stream)
		}
		if blk.has_upsample {
			uag_upload_conv(mut gw, 'up_blocks.${ui}.upsample', &blk.upsample, stream)
		}
	}
	uag_upload_gn(mut gw, 'norm_out', &w.norm_out, stream)
	uag_upload_conv(mut gw, 'conv_out', &w.conv_out, stream)
}

fn uag_assert_rel_l2(got []f32, ref []f32, max_rel_l2 f64, label string) {
	assert got.len == ref.len, '${label}: len mismatch ${got.len} != ${ref.len}'
	mut err_sq := 0.0
	mut ref_sq := 0.0
	for i in 0 .. ref.len {
		assert core.is_finite_f32(got[i]), '${label}: non-finite got[${i}]'
		assert core.is_finite_f32(ref[i]), '${label}: non-finite ref[${i}]'
		d := f64(got[i]) - f64(ref[i])
		err_sq += d * d
		ref_sq += f64(ref[i]) * f64(ref[i])
	}
	rel_l2 := if ref_sq > 1e-24 { math.sqrt(err_sq / ref_sq) } else { math.sqrt(err_sq) }
	assert rel_l2 < max_rel_l2, '${label}: rel_l2=${rel_l2:.6f} >= ${max_rel_l2:.6f}'
}

fn test_crop_nchw_bf16_gpu_and_odd_unet_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for unet_upsample_align_gpu_test'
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
				host_src[(p * sh + r) * sw + col] = uag_f32_to_bf16(f32(p * 256 + (r % 64) * 4 + (col % 4)))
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
	mut align_scope := gpu_weights.GpuBufScope{}
	defer {
		align_scope.free_all()
	}
	d_sc_dst, sc_h, sc_w := maybe_crop_upsample_bf16_gpu(mut align_scope, d_src, b, c, sh,
		sw, dh, dw, stream, 'gpu_scoped_82x52')!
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
	assert cuda.memcpy_async(d_hs, h_host.data, u64(h_host.len) * 2, cuda.cuda_memcpy_host_to_device,
		stream) == 0
	crop_nchw_bf16_gpu(d_hs, d_hd, 1, 2, 10, 6, 9, 6, stream)!
	assert cuda.stream_synchronize(stream) == 0
	mut got_hd := []u16{len: 2 * 9 * 6}
	assert cuda.memcpy_sync(got_hd.data, d_hd, u64(got_hd.len) * 2, cuda.cuda_memcpy_device_to_host) == 0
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
	cfg := uag_tiny_odd_unet_cfg()
	w := uag_build_tiny_unet_weights(cfg, 4242)
	mut gw := gpu_weights.GpuModelWeights{
		arch: .sd15
	}
	uag_upload_unet(mut gw, &w, stream)
	defer {
		gpu_weights.free_gpu_weights(mut gw)
	}
	lat_w := 11
	lat_h := 17
	lat := core.philox_randn_f32(99, cfg.in_channels * lat_h * lat_w)
	pos_ctx := core.philox_randn_f32(101, 2 * cfg.context_dim)
	neg_ctx := core.philox_randn_f32(202, 2 * cfg.context_dim)
	pipe := cpu_arch.SdUnetPipeline{
		cfg:     cfg
		weights: w
	}
	ref_pos := cpu_arch.sd_unet_forward(&pipe, lat, lat_w, lat_h, 1.0, pos_ctx, 2, []f32{}, cpu_arch.SdxlMicroCond{},
		[], [], [][]f32{}, 0, 0, 0.5)!
	ref_neg := cpu_arch.sd_unet_forward(&pipe, lat, lat_w, lat_h, 1.0, neg_ctx, 2, []f32{}, cpu_arch.SdxlMicroCond{},
		[], [], [][]f32{}, 0, 0, 0.5)!
	d_lat := uag_upload_bf16(lat, stream)
	d_pctx := uag_upload_bf16(pos_ctx, stream)
	d_nctx := uag_upload_bf16(neg_ctx, stream)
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
	mut scope := gpu_weights.GpuBufScope{}
	defer {
		scope.free_all()
	}
	gpu_unet_sd_forward_with_scope(&cfg, mut gw, mut scope, &GpuSdUnetForwardParams{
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
	gpu_unet_forward_cfg_batched(&cfg, mut gw, mut scope, &GpuSdUnetCfgBatchedParams{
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
	got_s := uag_download_bf16(d_out_s, lat.len, stream)
	got_p := uag_download_bf16(d_out_p, lat.len, stream)
	got_n := uag_download_bf16(d_out_n, lat.len, stream)
	uag_assert_rel_l2(got_s, ref_pos, 0.03, 'gpu_unet_sd_17x11')
	uag_assert_rel_l2(got_p, ref_pos, 0.03, 'gpu_unet_b2_pos_17x11')
	uag_assert_rel_l2(got_n, ref_neg, 0.03, 'gpu_unet_b2_neg_17x11')
	uag_assert_rel_l2(got_p, got_s, 1e-2, 'gpu_unet_b2_vs_single_17x11')
}
