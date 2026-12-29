// Scope: Live CUDA differential parity test for per-request UNet cross-attention
//        K/V caching across multiple denoising steps.
// Targets: GpuUnetCrossKvCache, unet_cross_kv_get_or_project_ns, gpu_unet_sd_forward.
// Invariants: cached vs uncached rel_l2 < 1e-4 across all steps; cache hit/miss
//             counters confirm reuse; mismatched d_context fails fast; 0 VRAM leaks.
module gpu_pipeline

import cuda
import math
import diffusion.core
import diffusion.cpu_arch
import diffusion.gpu_sd_flux
import diffusion.gpu_weights

// Process-local tracked device allocation counters (immune to shared-GPU
// concurrent VRAM allocations from other processes that jitter cudaMemGetInfo).
fn C.cuda_host_live_device_bytes() u64
fn C.cuda_host_live_device_count() u64

fn ukv_live_device_bytes() u64 {
	return C.cuda_host_live_device_bytes()
}

fn ukv_live_device_count() u64 {
	return C.cuda_host_live_device_count()
}

fn ukv_f32_to_bf16(x f32) u16 {
	u := math.f32_bits(x)
	if (u & 0x7f800000) == 0x7f800000 && (u & 0x007fffff) != 0 {
		return u16((u >> 16) | 0x0040)
	}
	bias := u32(0x00007fff) + ((u >> 16) & 1)
	return u16((u + bias) >> 16)
}

fn ukv_bf16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

fn ukv_rand(seed u64, n int, scale f32) []f32 {
	raw := core.philox_randn_f32(seed, n)
	mut out := []f32{len: n}
	for i, v in raw {
		out[i] = v * scale
	}
	return out
}

fn ukv_upload_bf16_vec(mut w gpu_weights.GpuModelWeights, key string, data []f32, shape []i64, stream cuda.Stream) {
	mut bf := []u16{len: data.len}
	for i, v in data {
		bf[i] = ukv_f32_to_bf16(v)
	}
	bytes := u64(bf.len) * 2
	ptr := cuda.malloc_device(bytes) or { panic('malloc ${key}: ${err}') }
	assert cuda.memcpy_async(ptr, bf.data, bytes, cuda.cuda_memcpy_host_to_device, stream) == 0
	assert cuda.stream_synchronize(stream) == 0
	w.dense_tensors[key] = gpu_weights.GpuTensorBuf{
		name:    key
		dev_ptr: ptr
		bytes:   bytes
		dtype:   'BF16'
		shape:   shape
	}
	w.total_vram_bytes += bytes
}

fn ukv_upload_bf16_buf(data []f32, stream cuda.Stream) voidptr {
	mut bf := []u16{len: data.len}
	for i, v in data {
		bf[i] = ukv_f32_to_bf16(v)
	}
	bytes := u64(bf.len) * 2
	ptr := cuda.malloc_device(bytes) or { panic(err) }
	assert cuda.memcpy_async(ptr, bf.data, bytes, cuda.cuda_memcpy_host_to_device, stream) == 0
	assert cuda.stream_synchronize(stream) == 0
	return ptr
}

fn ukv_download_bf16_buf(ptr voidptr, count int, stream cuda.Stream) []f32 {
	assert cuda.stream_synchronize(stream) == 0
	mut bf := []u16{len: count}
	assert cuda.memcpy_sync(bf.data, ptr, u64(count) * 2, cuda.cuda_memcpy_device_to_host) == 0
	mut out := []f32{len: count}
	for i, b in bf {
		out[i] = ukv_bf16_to_f32(b)
	}
	return out
}

fn ukv_build_unet_weights(cfg cpu_arch.SdUnetConfig, seed u64) cpu_arch.SdUnetWeights {
	conv_in, down_blocks, mid_block, mut res_chs := cpu_arch.sd_unet_det_encoder(&cfg, seed)
	mut cur_ch := cfg.block_channels[cfg.block_channels.len - 1]
	mut up_blocks := []cpu_arch.SdUnetUpBlockWeights{cap: cfg.block_channels.len}
	for ui := 0; ui < cfg.block_channels.len; ui++ {
		level := cfg.block_channels.len - 1 - ui
		out_ch := cfg.block_channels[level]
		depth := cfg.transformer_depths[level]
		mut resnets := []cpu_arch.SdUnetResnetWeights{cap: cfg.layers_per_block + 1}
		mut attns := []cpu_arch.SdUnetSpatialTransformerWeights{}
		for ji := 0; ji < cfg.layers_per_block + 1; ji++ {
			sk_ch := res_chs.pop()
			bs := seed + u64(70000 + ui * 1000 + ji * 200)
			resnets << cpu_arch.sd_unet_det_resnet(bs, cur_ch + sk_ch, out_ch, cfg.time_embed_dim)
			cur_ch = out_ch
			if depth > 0 {
				attns << cpu_arch.sd_unet_det_transformer(bs + 50, out_ch, cfg.context_dim, depth)
			}
		}
		has_up := level > 0
		up_blocks << cpu_arch.SdUnetUpBlockWeights{
			resnets:      resnets
			attentions:   attns
			has_upsample: has_up
			upsample:     if has_up {
				cpu_arch.sd_unet_det_conv(seed + u64(80000 + ui * 17), cur_ch, cur_ch, 3, 1, 1, 0.5)
			} else {
				cpu_arch.SdUnetConv2d{}
			}
		}
	}
	return cpu_arch.SdUnetWeights{
		time_mlp1:   cpu_arch.sd_unet_det_linear(seed + 10, cfg.block_channels[0], cfg.time_embed_dim, 0.4)
		time_mlp2:   cpu_arch.sd_unet_det_linear(seed + 11, cfg.time_embed_dim, cfg.time_embed_dim, 0.4)
		add_linear1: cpu_arch.sd_unet_det_linear(seed + 12, cfg.projection_dim, cfg.time_embed_dim, 0.4)
		add_linear2: cpu_arch.sd_unet_det_linear(seed + 13, cfg.time_embed_dim, cfg.time_embed_dim, 0.4)
		conv_in:     conv_in
		down_blocks: down_blocks
		mid_block:   mid_block
		up_blocks:   up_blocks
		norm_out:    cpu_arch.sd_unet_det_gn(cur_ch)
		conv_out:    cpu_arch.sd_unet_det_conv(seed + 99000, cur_ch, cfg.out_channels, 3, 1, 1, 0.5)
	}
}

fn ukv_upload_lin(mut gw gpu_weights.GpuModelWeights, key string, l &cpu_arch.SdUnetLinear, stream cuda.Stream) {
	ukv_upload_bf16_vec(mut gw, '${key}.weight', l.weight, [i64(l.out_dim), i64(l.in_dim)],
		stream)
	if l.bias.len > 0 {
		ukv_upload_bf16_vec(mut gw, '${key}.bias', l.bias, [i64(l.out_dim)], stream)
	}
}

fn ukv_upload_conv(mut gw gpu_weights.GpuModelWeights, key string, c &cpu_arch.SdUnetConv2d, stream cuda.Stream) {
	ukv_upload_bf16_vec(mut gw, '${key}.weight', c.weight, [i64(c.out_ch), i64(c.in_ch), i64(c.kh),
		i64(c.kw)], stream)
	if c.bias.len > 0 {
		ukv_upload_bf16_vec(mut gw, '${key}.bias', c.bias, [i64(c.out_ch)], stream)
	}
}

fn ukv_upload_gn(mut gw gpu_weights.GpuModelWeights, key string, gn &cpu_arch.SdUnetGroupNorm, stream cuda.Stream) {
	ukv_upload_bf16_vec(mut gw, '${key}.gamma', gn.gamma, [i64(gn.gamma.len)], stream)
	ukv_upload_bf16_vec(mut gw, '${key}.beta', gn.beta, [i64(gn.beta.len)], stream)
}

fn ukv_upload_ln(mut gw gpu_weights.GpuModelWeights, key string, ln &cpu_arch.SdUnetLayerNorm, stream cuda.Stream) {
	ukv_upload_bf16_vec(mut gw, '${key}.gamma', ln.gamma, [i64(ln.gamma.len)], stream)
	ukv_upload_bf16_vec(mut gw, '${key}.beta', ln.beta, [i64(ln.beta.len)], stream)
}

fn ukv_upload_resnet(mut gw gpu_weights.GpuModelWeights, key string, r &cpu_arch.SdUnetResnetWeights, stream cuda.Stream) {
	ukv_upload_gn(mut gw, '${key}.norm1', &r.norm1, stream)
	ukv_upload_conv(mut gw, '${key}.conv1', &r.conv1, stream)
	ukv_upload_lin(mut gw, '${key}.time_proj', &r.time_proj, stream)
	ukv_upload_gn(mut gw, '${key}.norm2', &r.norm2, stream)
	ukv_upload_conv(mut gw, '${key}.conv2', &r.conv2, stream)
	if r.has_shortcut {
		ukv_upload_conv(mut gw, '${key}.conv_shortcut', &r.conv_shortcut, stream)
	}
}

fn ukv_upload_tr(mut gw gpu_weights.GpuModelWeights, key string, tr &cpu_arch.SdUnetSpatialTransformerWeights, stream cuda.Stream) {
	ukv_upload_gn(mut gw, '${key}.norm', &tr.norm, stream)
	ukv_upload_conv(mut gw, '${key}.proj_in', &tr.proj_in, stream)
	for bi, blk in tr.blocks {
		bp := '${key}.transformer_blocks.${bi}'
		ukv_upload_ln(mut gw, '${bp}.norm1', &blk.norm1, stream)
		ukv_upload_lin(mut gw, '${bp}.attn1.to_q', &blk.attn1_q, stream)
		ukv_upload_lin(mut gw, '${bp}.attn1.to_k', &blk.attn1_k, stream)
		ukv_upload_lin(mut gw, '${bp}.attn1.to_v', &blk.attn1_v, stream)
		ukv_upload_lin(mut gw, '${bp}.attn1.to_out', &blk.attn1_o, stream)
		ukv_upload_ln(mut gw, '${bp}.norm2', &blk.norm2, stream)
		ukv_upload_lin(mut gw, '${bp}.attn2.to_q', &blk.attn2_q, stream)
		ukv_upload_lin(mut gw, '${bp}.attn2.to_k', &blk.attn2_k, stream)
		ukv_upload_lin(mut gw, '${bp}.attn2.to_v', &blk.attn2_v, stream)
		ukv_upload_lin(mut gw, '${bp}.attn2.to_out', &blk.attn2_o, stream)
		ukv_upload_ln(mut gw, '${bp}.norm3', &blk.norm3, stream)
		ukv_upload_lin(mut gw, '${bp}.ff.net.0', &blk.ff_proj1, stream)
		ukv_upload_lin(mut gw, '${bp}.ff.net.2', &blk.ff_proj2, stream)
	}
	ukv_upload_conv(mut gw, '${key}.proj_out', &tr.proj_out, stream)
}

fn ukv_upload_unet_model(mut gw gpu_weights.GpuModelWeights, w &cpu_arch.SdUnetWeights, stream cuda.Stream) {
	ukv_upload_lin(mut gw, 'time_mlp1', &w.time_mlp1, stream)
	ukv_upload_lin(mut gw, 'time_mlp2', &w.time_mlp2, stream)
	ukv_upload_lin(mut gw, 'add_linear1', &w.add_linear1, stream)
	ukv_upload_lin(mut gw, 'add_linear2', &w.add_linear2, stream)
	ukv_upload_conv(mut gw, 'conv_in', &w.conv_in, stream)
	for li, blk in w.down_blocks {
		for ji, rn in blk.resnets {
			ukv_upload_resnet(mut gw, 'down_blocks.${li}.resnets.${ji}', &rn, stream)
			if ji < blk.attentions.len {
				ukv_upload_tr(mut gw, 'down_blocks.${li}.attentions.${ji}', &blk.attentions[ji],
					stream)
			}
		}
		if blk.has_downsample {
			ukv_upload_conv(mut gw, 'down_blocks.${li}.downsample', &blk.downsample, stream)
		}
	}
	ukv_upload_resnet(mut gw, 'mid_block.resnet1', &w.mid_block.resnet1, stream)
	if w.mid_block.has_attention {
		ukv_upload_tr(mut gw, 'mid_block.attentions.0', &w.mid_block.attention, stream)
	}
	ukv_upload_resnet(mut gw, 'mid_block.resnet2', &w.mid_block.resnet2, stream)
	for ui, blk in w.up_blocks {
		for ji, rn in blk.resnets {
			ukv_upload_resnet(mut gw, 'up_blocks.${ui}.resnets.${ji}', &rn, stream)
			if ji < blk.attentions.len {
				ukv_upload_tr(mut gw, 'up_blocks.${ui}.attentions.${ji}', &blk.attentions[ji],
					stream)
			}
		}
		if blk.has_upsample {
			ukv_upload_conv(mut gw, 'up_blocks.${ui}.upsample', &blk.upsample, stream)
		}
	}
	ukv_upload_gn(mut gw, 'norm_out', &w.norm_out, stream)
	ukv_upload_conv(mut gw, 'conv_out', &w.conv_out, stream)
}

fn ukv_rel_l2_and_max(got []f32, ref []f32) (f64, f64) {
	assert got.len == ref.len
	mut num := 0.0
	mut den := 0.0
	mut max_abs := 0.0
	for i in 0 .. got.len {
		d := f64(got[i]) - f64(ref[i])
		num += d * d
		den += f64(ref[i]) * f64(ref[i])
		ad := math.abs(d)
		if ad > max_abs {
			max_abs = ad
		}
	}
	rel := if den > 1e-24 { math.sqrt(num / den) } else { math.sqrt(num) }
	return rel, max_abs
}

fn test_unet_cross_attn_kv_cache_parity_and_guards_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	defer {
		cuda.free_device(d_nf)
		cuda.stream_destroy(stream)
	}

	sdxl_cfg := cpu_arch.SdUnetConfig{
		arch:               .sdxl
		in_channels:        4
		out_channels:       4
		block_channels:     [4, 8]
		layers_per_block:   1
		transformer_depths: [1, 1]
		attention_head_dim: 4
		context_dim:        8
		time_embed_dim:     8
		add_time_proj_dim:  4
		projection_dim:     8 + 6 * 4
		pooled_dim:         8
		num_groups:         2
		norm_eps:           1e-5
		use_micro_cond:     true
	}
	sdxl_w := ukv_build_unet_weights(sdxl_cfg, 8101)
	mut g_sdxl := gpu_weights.GpuModelWeights{
		arch: .sdxl
	}
	ukv_upload_unet_model(mut g_sdxl, &sdxl_w, stream)
	defer {
		gpu_weights.free_gpu_weights(mut g_sdxl)
	}

	lat_elems := 4 * 4 * 4
	ctx_len := 3
	ctx := ukv_rand(8201, ctx_len * 8, 0.4)
	ctx_other := ukv_rand(8202, ctx_len * 8, 0.4)
	pooled := ukv_rand(8203, 8, 0.4)
	micro := cpu_arch.SdxlMicroCond{
		orig_h:   512.0
		orig_w:   512.0
		target_h: 512.0
		target_w: 512.0
	}
	sdxl_pipe := cpu_arch.SdUnetPipeline{
		cfg:     sdxl_cfg
		weights: sdxl_w
	}
	sigmas := [f32(1.0), 0.55, 0.15]
	mut host_lats := [][]f32{cap: sigmas.len}
	mut d_lats := []voidptr{cap: sigmas.len}
	for i in 0 .. sigmas.len {
		hl := ukv_rand(u64(8300 + i), lat_elems, 0.4)
		host_lats << hl
		d_lats << ukv_upload_bf16_buf(hl, stream)
	}
	d_ctx := ukv_upload_bf16_buf(ctx, stream)
	d_ctx_other := ukv_upload_bf16_buf(ctx_other, stream)
	d_pool := ukv_upload_bf16_buf(pooled, stream)
	d_out_uncached := cuda.malloc_device(u64(lat_elems) * 2) or { panic(err) }
	d_out_cached := cuda.malloc_device(u64(lat_elems) * 2) or { panic(err) }
	defer {
		for p in d_lats {
			cuda.free_device(p)
		}
		cuda.free_device(d_ctx)
		cuda.free_device(d_ctx_other)
		cuda.free_device(d_pool)
		cuda.free_device(d_out_uncached)
		cuda.free_device(d_out_cached)
	}

	// Warm CUDA / cuBLAS handles before strict 0-byte VRAM leak check.
	mut ukv_scope := gpu_weights.GpuBufScope{}
	defer { ukv_scope.free_all() }
	gpu_sd_flux.gpu_unet_sd_forward_with_scope(&sdxl_cfg, mut g_sdxl, mut ukv_scope, &gpu_sd_flux.GpuSdUnetForwardParams{
		d_latent:    d_lats[0]
		width:       4
		height:      4
		sigma:       sigmas[0]
		d_context:   d_ctx
		ctx_len:     ctx_len
		d_pooled:    d_pool
		micro_cond:  micro
		d_out_eps:   d_out_uncached
		step_frac:   0.0
		d_nonfinite: unsafe { &int(d_nf) }
	}, stream) or { panic(err) }
	assert cuda.stream_synchronize(stream) == 0

	live_bytes_before := ukv_live_device_bytes()
	live_count_before := ukv_live_device_count()
	mut kv_cache := gpu_sd_flux.GpuUnetCrossKvCache{}
	for si, sigma in sigmas {
		sf := f32(si) / f32(sigmas.len - 1)
		gpu_sd_flux.gpu_unet_sd_forward_with_scope(&sdxl_cfg, mut g_sdxl, mut ukv_scope, &gpu_sd_flux.GpuSdUnetForwardParams{
			d_latent:    d_lats[si]
			width:       4
			height:      4
			sigma:       sigma
			d_context:   d_ctx
			ctx_len:     ctx_len
			d_pooled:    d_pool
			micro_cond:  micro
			d_out_eps:   d_out_uncached
			step_frac:   sf
			d_nonfinite: unsafe { &int(d_nf) }
		}, stream) or { panic(err) }
		got_unc := ukv_download_bf16_buf(d_out_uncached, lat_elems, stream)

		gpu_sd_flux.gpu_unet_sd_forward_with_scope(&sdxl_cfg, mut g_sdxl, mut ukv_scope, &gpu_sd_flux.GpuSdUnetForwardParams{
			d_latent:    d_lats[si]
			width:       4
			height:      4
			sigma:       sigma
			d_context:   d_ctx
			ctx_len:     ctx_len
			d_pooled:    d_pool
			micro_cond:  micro
			d_out_eps:   d_out_cached
			step_frac:   sf
			cross_kv:    &kv_cache
			d_nonfinite: unsafe { &int(d_nf) }
		}, stream) or { panic(err) }
		got_cac := ukv_download_bf16_buf(d_out_cached, lat_elems, stream)

		rel, max_abs := ukv_rel_l2_and_max(got_cac, got_unc)
		println('PARITY unet_cross_kv step=${si} sigma=${sigma} rel_l2=${rel:.6e} max_abs=${max_abs:.6e} hits=${kv_cache.hits} misses=${kv_cache.misses}')
		assert rel < 1e-4, 'unet cross-KV parity failed step=${si}: rel_l2=${rel} max_abs=${max_abs}'
	}
	assert kv_cache.misses > 0, 'positive control: expected non-zero cross-KV cache misses on step 0'
	assert kv_cache.hits == kv_cache.misses * u64(sigmas.len - 1), 'expected exact hit count=${kv_cache.misses * u64(sigmas.len - 1)}, got=${kv_cache.hits}'

	// Negative control: reusing a bound cache with a different d_context must fail fast.
	mut mismatch_err := false
	gpu_sd_flux.gpu_unet_sd_forward_with_scope(&sdxl_cfg, mut g_sdxl, mut ukv_scope, &gpu_sd_flux.GpuSdUnetForwardParams{
		d_latent:    d_lats[0]
		width:       4
		height:      4
		sigma:       sigmas[0]
		d_context:   d_ctx_other
		ctx_len:     ctx_len
		d_pooled:    d_pool
		micro_cond:  micro
		d_out_eps:   d_out_cached
		step_frac:   0.0
		cross_kv:    &kv_cache
		d_nonfinite: unsafe { &int(d_nf) }
	}, stream) or { mismatch_err = true }
	assert mismatch_err, 'mismatched d_context into bound GpuUnetCrossKvCache must fail fast'

	// Positive control: populated kv_cache must hold live tracked device allocations.
	live_bytes_populated := ukv_live_device_bytes()
	live_count_populated := ukv_live_device_count()
	assert live_bytes_populated > live_bytes_before && live_count_populated > live_count_before, 'positive control: expected populated GpuUnetCrossKvCache to hold live tracked device bytes/count: before=(${live_bytes_before}, ${live_count_before}) populated=(${live_bytes_populated}, ${live_count_populated})'

	// Verify per-request cleanup frees 100% of VRAM (idempotent free) + independent CPU oracle check.
	kv_cache.free()
	kv_cache.free()
	assert kv_cache.ctx_ptr == unsafe { nil } && kv_cache.hits == 0 && kv_cache.misses == 0
	assert cuda.stream_synchronize(stream) == 0
	ref_cpu := cpu_arch.sd_unet_forward(&sdxl_pipe, host_lats[0], 4, 4, sigmas[0], ctx, ctx_len,
		pooled, micro, [], [], [][]f32{}, 8, 8, 0.0) or { panic(err) }
	gpu_sd_flux.gpu_unet_sd_forward_with_scope(&sdxl_cfg, mut g_sdxl, mut ukv_scope, &gpu_sd_flux.GpuSdUnetForwardParams{
		d_latent:    d_lats[0]
		width:       4
		height:      4
		sigma:       sigmas[0]
		d_context:   d_ctx
		ctx_len:     ctx_len
		d_pooled:    d_pool
		micro_cond:  micro
		d_out_eps:   d_out_uncached
		step_frac:   0.0
		d_nonfinite: unsafe { &int(d_nf) }
	}, stream) or { panic(err) }
	got_ref_gpu := ukv_download_bf16_buf(d_out_uncached, lat_elems, stream)
	rel_cpu, max_cpu := ukv_rel_l2_and_max(got_ref_gpu, ref_cpu)
	println('PARITY unet_cross_kv_cpu_ref rel_l2=${rel_cpu:.6e} max_abs=${max_cpu:.6e}')
	assert rel_cpu < 0.02 && max_cpu < 0.05 && got_ref_gpu.len == ref_cpu.len
	live_bytes_after := ukv_live_device_bytes()
	live_count_after := ukv_live_device_count()
	assert live_bytes_after == live_bytes_before && live_count_after == live_count_before, 'VRAM leak in UNet cross-KV cache: before=(${live_bytes_before} B, ${live_count_before} allocs) after=(${live_bytes_after} B, ${live_count_after} allocs)'
}
