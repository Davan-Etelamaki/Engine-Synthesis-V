// Scope: GPU fast-path differential parity and lifecycle tests for SDXL/SD1.5 UNet:
//        batched CFG (bsz=2 + KV cache + FreeU/PAG/LoRA), CUDA Graph capture/replay,
//        and Token Merging (ToMe) identity/active delta.
// Invariants: rel_l2 < 1e-3 vs sequential/eager; ToMe 0.0 bit-exact identity;
//             strict zero NaN/Inf; fail-fast on aliasing/bad ratio/CN+ToMe graph.
module gpu_pipeline

import cuda
import math
import diffusion.core
import diffusion.cpu_arch
import diffusion.gpu_sd_flux
import diffusion.gpu_weights

fn gsdf_warmup_cuda() {
	s := cuda.stream_create_non_blocking()
	if s != unsafe { nil } {
		p := cuda.malloc_device(256) or {
			cuda.stream_destroy(s)
			panic('warmup malloc failed: ${err}')
		}
		cuda.free_device(p)
		cuda.stream_destroy(s)
	}
}

fn gsdf_f32_to_bf16(x f32) u16 {
	u := math.f32_bits(x)
	if (u & 0x7f800000) == 0x7f800000 && (u & 0x007fffff) != 0 {
		return u16((u >> 16) | 0x0040)
	}
	bias := u32(0x00007fff) + ((u >> 16) & 1)
	return u16((u + bias) >> 16)
}

fn gsdf_bf16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

fn gsdf_upload_bf16_vec(mut w gpu_weights.GpuModelWeights, key string, data []f32, shape []i64, stream cuda.Stream) {
	mut bf16 := []u16{len: data.len}
	for i, v in data {
		bf16[i] = gsdf_f32_to_bf16(v)
	}
	bytes := u64(bf16.len) * 2
	ptr := cuda.malloc_device(bytes) or { panic('malloc ${key} failed: ${err}') }
	assert cuda.memcpy_async(ptr, bf16.data, bytes, cuda.cuda_memcpy_host_to_device, stream) == 0
	assert cuda.stream_synchronize(stream) == 0
	w.dense_tensors[key] = gpu_weights.GpuTensorBuf{
		name:    key
		dev_ptr: ptr
		bytes:   bytes
		dtype:   'BF16'
		shape:   shape.clone()
	}
	w.total_vram_bytes += bytes
}

fn gsdf_upload_bf16_buf(data []f32, stream cuda.Stream) voidptr {
	mut bf16 := []u16{len: data.len}
	for i, v in data {
		bf16[i] = gsdf_f32_to_bf16(v)
	}
	bytes := u64(bf16.len) * 2
	ptr := cuda.malloc_device(bytes) or { panic('malloc buf failed: ${err}') }
	assert cuda.memcpy_async(ptr, bf16.data, bytes, cuda.cuda_memcpy_host_to_device, stream) == 0
	assert cuda.stream_synchronize(stream) == 0
	return ptr
}

fn gsdf_download_bf16_buf(ptr voidptr, count int, stream cuda.Stream) []f32 {
	assert cuda.stream_synchronize(stream) == 0
	mut bf16 := []u16{len: count}
	bytes := u64(count) * 2
	assert cuda.memcpy_sync(bf16.data, ptr, bytes, cuda.cuda_memcpy_device_to_host) == 0
	mut out := []f32{len: count}
	for i, b in bf16 {
		out[i] = gsdf_bf16_to_f32(b)
	}
	return out
}

fn gsdf_assert_parity(got []f32, ref []f32, max_rel_l2 f64, max_abs_lim f64, label string) {
	assert got.len == ref.len, '${label}: len mismatch got=${got.len} ref=${ref.len}'
	mut err_sq := 0.0
	mut ref_sq := 0.0
	mut max_abs := 0.0
	for i := 0; i < ref.len; i++ {
		g := f64(got[i])
		r := f64(ref[i])
		assert core.is_finite_f32(got[i]), '${label}: non-finite GPU output at ${i}'
		assert core.is_finite_f32(ref[i]), '${label}: non-finite CPU ref at ${i}'
		d := g - r
		ad := math.abs(d)
		if ad > max_abs {
			max_abs = ad
		}
		err_sq += d * d
		ref_sq += r * r
	}
	rel_l2 := if ref_sq > 1e-24 { math.sqrt(err_sq / ref_sq) } else { math.sqrt(err_sq) }
	eprintln('PARITY ${label}: rel_l2=${rel_l2:.6f} max_abs=${max_abs:.6f} (n=${ref.len})')
	assert rel_l2 < max_rel_l2, '${label}: rel_l2=${rel_l2:.6f} >= ${max_rel_l2:.6f}'
	assert max_abs < max_abs_lim, '${label}: max_abs=${max_abs:.6f} >= ${max_abs_lim:.6f}'
}

fn gsdf_rand(seed u64, n int, scale f32) []f32 {
	raw := core.philox_randn_f32(seed, n)
	mut out := []f32{len: n}
	for i, v in raw {
		out[i] = v * scale
	}
	return out
}

fn gsdf_make_gpu_lora(a []f32, b []f32, in_dim int, out_dim int, rank int, scale f32, stream cuda.Stream) (gpu_weights.GpuLoraAdapter, []voidptr) {
	d_a := gsdf_upload_bf16_buf(a, stream)
	d_b := gsdf_upload_bf16_buf(b, stream)
	d_tmp := cuda.malloc_device(u64(rank) * 4) or { panic(err) }
	return gpu_weights.GpuLoraAdapter{
		a_mat:    d_a
		b_mat:    d_b
		in_dim:   in_dim
		out_dim:  out_dim
		rank:     rank
		scale:    scale
		tmp_rank: unsafe { &f32(d_tmp) }
	}, [d_a, d_b, d_tmp]
}

fn gsdf_free_ptrs(ptrs []voidptr) {
	for p in ptrs {
		if p != unsafe { nil } {
			cuda.free_device(p)
		}
	}
}

fn gsdf_build_unet_weights(cfg cpu_arch.SdUnetConfig, seed u64) cpu_arch.SdUnetWeights {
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
		add_linear1: if cfg.use_micro_cond {
			cpu_arch.sd_unet_det_linear(seed + 12, cfg.projection_dim, cfg.time_embed_dim, 0.4)
		} else {
			cpu_arch.SdUnetLinear{}
		}
		add_linear2: if cfg.use_micro_cond {
			cpu_arch.sd_unet_det_linear(seed + 13, cfg.time_embed_dim, cfg.time_embed_dim, 0.4)
		} else {
			cpu_arch.SdUnetLinear{}
		}
		conv_in:     conv_in
		down_blocks: down_blocks
		mid_block:   mid_block
		up_blocks:   up_blocks
		norm_out:    cpu_arch.sd_unet_det_gn(cur_ch)
		conv_out:    cpu_arch.sd_unet_det_conv(seed + 99000, cur_ch, cfg.out_channels, 3, 1, 1, 0.5)
	}
}

fn gsdf_upload_unet_linear(mut gw gpu_weights.GpuModelWeights, key string, l &cpu_arch.SdUnetLinear, stream cuda.Stream) {
	gsdf_upload_bf16_vec(mut gw, '${key}.weight', l.weight, [i64(l.out_dim), i64(l.in_dim)],
		stream)
	if l.bias.len > 0 {
		gsdf_upload_bf16_vec(mut gw, '${key}.bias', l.bias, [i64(l.out_dim)], stream)
	}
}

fn gsdf_upload_unet_conv(mut gw gpu_weights.GpuModelWeights, key string, c &cpu_arch.SdUnetConv2d, stream cuda.Stream) {
	gsdf_upload_bf16_vec(mut gw, '${key}.weight', c.weight, [i64(c.out_ch), i64(c.in_ch), i64(c.kh),
		i64(c.kw)], stream)
	if c.bias.len > 0 {
		gsdf_upload_bf16_vec(mut gw, '${key}.bias', c.bias, [i64(c.out_ch)], stream)
	}
}

fn gsdf_upload_unet_gn(mut gw gpu_weights.GpuModelWeights, key string, gn &cpu_arch.SdUnetGroupNorm, stream cuda.Stream) {
	gsdf_upload_bf16_vec(mut gw, '${key}.gamma', gn.gamma, [i64(gn.gamma.len)], stream)
	gsdf_upload_bf16_vec(mut gw, '${key}.beta', gn.beta, [i64(gn.beta.len)], stream)
}

fn gsdf_upload_unet_ln(mut gw gpu_weights.GpuModelWeights, key string, ln &cpu_arch.SdUnetLayerNorm, stream cuda.Stream) {
	gsdf_upload_bf16_vec(mut gw, '${key}.gamma', ln.gamma, [i64(ln.gamma.len)], stream)
	gsdf_upload_bf16_vec(mut gw, '${key}.beta', ln.beta, [i64(ln.beta.len)], stream)
}

fn gsdf_upload_unet_resnet(mut gw gpu_weights.GpuModelWeights, key string, r &cpu_arch.SdUnetResnetWeights, stream cuda.Stream) {
	gsdf_upload_unet_gn(mut gw, '${key}.norm1', &r.norm1, stream)
	gsdf_upload_unet_conv(mut gw, '${key}.conv1', &r.conv1, stream)
	gsdf_upload_unet_linear(mut gw, '${key}.time_proj', &r.time_proj, stream)
	gsdf_upload_unet_gn(mut gw, '${key}.norm2', &r.norm2, stream)
	gsdf_upload_unet_conv(mut gw, '${key}.conv2', &r.conv2, stream)
	if r.has_shortcut {
		gsdf_upload_unet_conv(mut gw, '${key}.conv_shortcut', &r.conv_shortcut, stream)
	}
}

fn gsdf_upload_unet_tr(mut gw gpu_weights.GpuModelWeights, key string, tr &cpu_arch.SdUnetSpatialTransformerWeights, stream cuda.Stream) {
	gsdf_upload_unet_gn(mut gw, '${key}.norm', &tr.norm, stream)
	gsdf_upload_unet_conv(mut gw, '${key}.proj_in', &tr.proj_in, stream)
	for bi, blk in tr.blocks {
		bp := '${key}.transformer_blocks.${bi}'
		gsdf_upload_unet_ln(mut gw, '${bp}.norm1', &blk.norm1, stream)
		gsdf_upload_unet_linear(mut gw, '${bp}.attn1.to_q', &blk.attn1_q, stream)
		gsdf_upload_unet_linear(mut gw, '${bp}.attn1.to_k', &blk.attn1_k, stream)
		gsdf_upload_unet_linear(mut gw, '${bp}.attn1.to_v', &blk.attn1_v, stream)
		gsdf_upload_unet_linear(mut gw, '${bp}.attn1.to_out', &blk.attn1_o, stream)
		gsdf_upload_unet_ln(mut gw, '${bp}.norm2', &blk.norm2, stream)
		gsdf_upload_unet_linear(mut gw, '${bp}.attn2.to_q', &blk.attn2_q, stream)
		gsdf_upload_unet_linear(mut gw, '${bp}.attn2.to_k', &blk.attn2_k, stream)
		gsdf_upload_unet_linear(mut gw, '${bp}.attn2.to_v', &blk.attn2_v, stream)
		gsdf_upload_unet_linear(mut gw, '${bp}.attn2.to_out', &blk.attn2_o, stream)
		gsdf_upload_unet_ln(mut gw, '${bp}.norm3', &blk.norm3, stream)
		gsdf_upload_unet_linear(mut gw, '${bp}.ff.net.0', &blk.ff_proj1, stream)
		gsdf_upload_unet_linear(mut gw, '${bp}.ff.net.2', &blk.ff_proj2, stream)
	}
	gsdf_upload_unet_conv(mut gw, '${key}.proj_out', &tr.proj_out, stream)
}

fn gsdf_upload_unet_model(mut gw gpu_weights.GpuModelWeights, w &cpu_arch.SdUnetWeights, use_micro bool, stream cuda.Stream) {
	gsdf_upload_unet_linear(mut gw, 'time_mlp1', &w.time_mlp1, stream)
	gsdf_upload_unet_linear(mut gw, 'time_mlp2', &w.time_mlp2, stream)
	if use_micro {
		gsdf_upload_unet_linear(mut gw, 'add_linear1', &w.add_linear1, stream)
		gsdf_upload_unet_linear(mut gw, 'add_linear2', &w.add_linear2, stream)
	}
	gsdf_upload_unet_conv(mut gw, 'conv_in', &w.conv_in, stream)
	for li, blk in w.down_blocks {
		for ji, rn in blk.resnets {
			gsdf_upload_unet_resnet(mut gw, 'down_blocks.${li}.resnets.${ji}', &rn, stream)
			if ji < blk.attentions.len {
				gsdf_upload_unet_tr(mut gw, 'down_blocks.${li}.attentions.${ji}',
					&blk.attentions[ji], stream)
			}
		}
		if blk.has_downsample {
			gsdf_upload_unet_conv(mut gw, 'down_blocks.${li}.downsample', &blk.downsample, stream)
		}
	}
	gsdf_upload_unet_resnet(mut gw, 'mid_block.resnet1', &w.mid_block.resnet1, stream)
	if w.mid_block.has_attention {
		gsdf_upload_unet_tr(mut gw, 'mid_block.attentions.0', &w.mid_block.attention, stream)
	}
	gsdf_upload_unet_resnet(mut gw, 'mid_block.resnet2', &w.mid_block.resnet2, stream)
	for ui, blk in w.up_blocks {
		for ji, rn in blk.resnets {
			gsdf_upload_unet_resnet(mut gw, 'up_blocks.${ui}.resnets.${ji}', &rn, stream)
			if ji < blk.attentions.len {
				gsdf_upload_unet_tr(mut gw, 'up_blocks.${ui}.attentions.${ji}',
					&blk.attentions[ji], stream)
			}
		}
		if blk.has_upsample {
			gsdf_upload_unet_conv(mut gw, 'up_blocks.${ui}.upsample', &blk.upsample, stream)
		}
	}
	gsdf_upload_unet_gn(mut gw, 'norm_out', &w.norm_out, stream)
	gsdf_upload_unet_conv(mut gw, 'conv_out', &w.conv_out, stream)
}

fn gsdf_tiny_sdxl_cfg() cpu_arch.SdUnetConfig {
	return cpu_arch.SdUnetConfig{
		arch:               .sdxl
		in_channels:        4
		out_channels:       4
		block_channels:     [4, 8]
		layers_per_block:   1
		transformer_depths: [0, 1]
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
}

fn gsdf_tiny_sd15_cfg() cpu_arch.SdUnetConfig {
	return cpu_arch.SdUnetConfig{
		arch:               .sd15
		in_channels:        4
		out_channels:       4
		block_channels:     [4, 8]
		layers_per_block:   1
		transformer_depths: [1, 1]
		attention_head_dim: 4
		context_dim:        8
		time_embed_dim:     8
		num_groups:         2
		norm_eps:           1e-5
		use_micro_cond:     false
	}
}

fn gsdf_diff_metrics(got []f32, ref []f32, label string) (f64, f64) {
	assert got.len == ref.len
	mut err_sq := 0.0
	mut ref_sq := 0.0
	mut max_abs := 0.0
	for i := 0; i < ref.len; i++ {
		assert core.is_finite_f32(got[i]), '${label}: non-finite at ${i}'
		d := math.abs(f64(got[i]) - f64(ref[i]))
		if d > max_abs {
			max_abs = d
		}
		err_sq += d * d
		ref_sq += f64(ref[i]) * f64(ref[i])
	}
	return if ref_sq > 1e-24 { math.sqrt(err_sq / ref_sq) } else { math.sqrt(err_sq) }, max_abs
}

// Scope: Differential parity for batched CFG (bsz=2) vs sequential bsz=1 (SDXL + SD1.5).
// Targets: gpu_unet_forward_cfg_batched, GpuUnetCrossKvCache reuse, FreeU, PAG, LoRA.
// Invariants: rel_l2 < 1e-3 on both branches; zero NaN/Inf; aliasing fails fast.
fn test_unet_fast_batched_cfg_parity() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	gsdf_warmup_cuda()
	stream := cuda.stream_create_non_blocking()
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	defer {
		cuda.free_device(d_nf)
		cuda.stream_destroy(stream)
	}
	gpu_weights.reset_nonfinite_count(unsafe { &int(d_nf) }, stream) or { panic(err) }
	sdxl_cfg := gsdf_tiny_sdxl_cfg()
	sdxl_w := gsdf_build_unet_weights(sdxl_cfg, 11001)
	mut g_sdxl := gpu_weights.GpuModelWeights{
		arch: .sdxl
	}
	gsdf_upload_unet_model(mut g_sdxl, &sdxl_w, true, stream)
	defer {
		gpu_weights.free_gpu_weights(mut g_sdxl)
	}
	lora_key := 'mid_block.attentions.0.transformer_blocks.0.attn2.to_q'
	gl, gl_ptrs := gsdf_make_gpu_lora(gsdf_rand(11101, 16, 0.2), gsdf_rand(11102, 16, 0.2), 8, 8,
		2, 0.65, stream)
	defer {
		gsdf_free_ptrs(gl_ptrs)
	}
	lat := gsdf_rand(12001, 64, 0.4)
	micro := cpu_arch.SdxlMicroCond{
		orig_h:   512.0
		orig_w:   512.0
		target_h: 512.0
		target_w: 512.0
	}
	sb := core.SpectralBalanceConfig{
		b1: 1.2
		b2: 1.1
		s1: 0.9
		s2: 0.85
	}
	d_lat := gsdf_upload_bf16_buf(lat, stream)
	d_pctx := gsdf_upload_bf16_buf(gsdf_rand(12002, 24, 0.4), stream)
	d_nctx := gsdf_upload_bf16_buf(gsdf_rand(12003, 40, 0.4), stream)
	d_ppool := gsdf_upload_bf16_buf(gsdf_rand(12004, 8, 0.4), stream)
	d_npool := gsdf_upload_bf16_buf(gsdf_rand(12005, 8, 0.4), stream)
	d_seq_p := cuda.malloc_device(u64(lat.len) * 2) or { panic(err) }
	d_seq_n := cuda.malloc_device(u64(lat.len) * 2) or { panic(err) }
	d_bat_p := cuda.malloc_device(u64(lat.len) * 2) or { panic(err) }
	d_bat_n := cuda.malloc_device(u64(lat.len) * 2) or { panic(err) }
	defer {
		gsdf_free_ptrs([d_lat, d_pctx, d_nctx, d_ppool, d_npool, d_seq_p, d_seq_n, d_bat_p, d_bat_n])
	}
	mut scope := gpu_weights.GpuBufScope{}
	mut kv_p := gpu_sd_flux.GpuUnetCrossKvCache{}
	mut kv_n := gpu_sd_flux.GpuUnetCrossKvCache{}
	defer {
		kv_p.free()
		kv_n.free()
		scope.free_all()
	}
	loras := {
		lora_key: [gl]
	}
	scope.reset()
	gpu_sd_flux.gpu_unet_sd_forward_with_scope(&sdxl_cfg, mut g_sdxl, mut scope, &gpu_sd_flux.GpuSdUnetForwardParams{
		d_latent:         d_lat
		width:            4
		height:           4
		sigma:            0.85
		d_context:        d_pctx
		ctx_len:          3
		d_pooled:         d_ppool
		micro_cond:       micro
		d_out_eps:        d_seq_p
		step_frac:        0.35
		loras_by_key:     loras
		cross_kv:         &kv_p
		d_nonfinite:      unsafe { &int(d_nf) }
		spectral_balance: sb
	}, stream) or { panic(err) }
	scope.reset()
	gpu_sd_flux.gpu_unet_sd_forward_with_scope(&sdxl_cfg, mut g_sdxl, mut scope, &gpu_sd_flux.GpuSdUnetForwardParams{
		d_latent:         d_lat
		width:            4
		height:           4
		sigma:            0.85
		d_context:        d_nctx
		ctx_len:          5
		d_pooled:         d_npool
		micro_cond:       micro
		d_out_eps:        d_seq_n
		step_frac:        0.35
		loras_by_key:     loras
		cross_kv:         &kv_n
		d_nonfinite:      unsafe { &int(d_nf) }
		spectral_balance: sb
	}, stream) or { panic(err) }
	hp0, hn0 := kv_p.hits, kv_n.hits
	scope.reset()
	gpu_sd_flux.gpu_unet_forward_cfg_batched(&sdxl_cfg, mut g_sdxl, mut scope, &gpu_sd_flux.GpuSdUnetCfgBatchedParams{
		d_latent:         d_lat
		width:            4
		height:           4
		sigma:            0.85
		d_pos_ctx:        d_pctx
		pos_ctx_len:      3
		d_pos_pool:       d_ppool
		d_neg_ctx:        d_nctx
		neg_ctx_len:      5
		d_neg_pool:       d_npool
		micro_cond:       micro
		d_out_pos:        d_bat_p
		d_out_neg:        d_bat_n
		step_frac:        0.35
		loras_by_key:     loras
		cross_kv_pos:     &kv_p
		cross_kv_neg:     &kv_n
		d_nonfinite:      unsafe { &int(d_nf) }
		spectral_balance: sb
	}, stream) or { panic(err) }
	assert kv_p.hits > hp0 && kv_n.hits > hn0, 'batched CFG must reuse GpuUnetCrossKvCache'
	gsdf_assert_parity(gsdf_download_bf16_buf(d_bat_p, lat.len, stream), gsdf_download_bf16_buf(d_seq_p,
		lat.len, stream), 1e-3, 1e-2, 'unet_b2_sdxl_pos')
	gsdf_assert_parity(gsdf_download_bf16_buf(d_bat_n, lat.len, stream), gsdf_download_bf16_buf(d_seq_n,
		lat.len, stream), 1e-3, 1e-2, 'unet_b2_sdxl_neg')
	// SD1.5: shared time_proj + PAG mid perturbation.
	sd15_cfg := gsdf_tiny_sd15_cfg()
	sd15_w := gsdf_build_unet_weights(sd15_cfg, 13001)
	mut g_sd15 := gpu_weights.GpuModelWeights{
		arch: .sd15
	}
	gsdf_upload_unet_model(mut g_sd15, &sd15_w, false, stream)
	defer {
		gpu_weights.free_gpu_weights(mut g_sd15)
	}
	scope.reset()
	gpu_sd_flux.gpu_unet_sd_forward_with_scope(&sd15_cfg, mut g_sd15, mut scope, &gpu_sd_flux.GpuSdUnetForwardParams{
		d_latent:        d_lat
		width:           4
		height:          4
		sigma:           0.55
		d_context:       d_pctx
		ctx_len:         3
		d_out_eps:       d_seq_p
		step_frac:       0.4
		d_nonfinite:     unsafe { &int(d_nf) }
		pag_perturb_mid: true
	}, stream) or { panic(err) }
	scope.reset()
	gpu_sd_flux.gpu_unet_sd_forward_with_scope(&sd15_cfg, mut g_sd15, mut scope, &gpu_sd_flux.GpuSdUnetForwardParams{
		d_latent:        d_lat
		width:           4
		height:          4
		sigma:           0.55
		d_context:       d_nctx
		ctx_len:         5
		d_out_eps:       d_seq_n
		step_frac:       0.4
		d_nonfinite:     unsafe { &int(d_nf) }
		pag_perturb_mid: true
	}, stream) or { panic(err) }
	scope.reset()
	gpu_sd_flux.gpu_unet_forward_cfg_batched(&sd15_cfg, mut g_sd15, mut scope, &gpu_sd_flux.GpuSdUnetCfgBatchedParams{
		d_latent:        d_lat
		width:           4
		height:          4
		sigma:           0.55
		d_pos_ctx:       d_pctx
		pos_ctx_len:     3
		d_neg_ctx:       d_nctx
		neg_ctx_len:     5
		d_out_pos:       d_bat_p
		d_out_neg:       d_bat_n
		step_frac:       0.4
		d_nonfinite:     unsafe { &int(d_nf) }
		pag_perturb_mid: true
	}, stream) or { panic(err) }
	gsdf_assert_parity(gsdf_download_bf16_buf(d_bat_p, lat.len, stream), gsdf_download_bf16_buf(d_seq_p,
		lat.len, stream), 1e-3, 1e-2, 'unet_b2_sd15_pag_pos')
	gsdf_assert_parity(gsdf_download_bf16_buf(d_bat_n, lat.len, stream), gsdf_download_bf16_buf(d_seq_n,
		lat.len, stream), 1e-3, 1e-2, 'unet_b2_sd15_pag_neg')
	mut alias_err := false
	gpu_sd_flux.gpu_unet_forward_cfg_batched(&sd15_cfg, mut g_sd15, mut scope, &gpu_sd_flux.GpuSdUnetCfgBatchedParams{
		d_latent:    d_lat
		width:       4
		height:      4
		sigma:       0.5
		d_pos_ctx:   d_pctx
		pos_ctx_len: 3
		d_neg_ctx:   d_nctx
		neg_ctx_len: 5
		d_out_pos:   d_bat_p
		d_out_neg:   d_bat_p
		step_frac:   0.4
	}, stream) or { alias_err = true }
	assert alias_err, 'aliasing d_out_pos == d_out_neg must fail fast'
	// Regression: distinct fresh zero-initialized GpuUnetCrossKvCache{} structs must NOT
	// be treated as aliased pointers (V struct == compares contents instead of addresses).
	mut fresh_kv_p := gpu_sd_flux.GpuUnetCrossKvCache{}
	mut fresh_kv_n := gpu_sd_flux.GpuUnetCrossKvCache{}
	defer {
		fresh_kv_p.free()
		fresh_kv_n.free()
	}
	scope.reset()
	gpu_sd_flux.gpu_unet_forward_cfg_batched(&sd15_cfg, mut g_sd15, mut scope, &gpu_sd_flux.GpuSdUnetCfgBatchedParams{
		d_latent:        d_lat
		width:           4
		height:          4
		sigma:           0.55
		d_pos_ctx:       d_pctx
		pos_ctx_len:     3
		d_neg_ctx:       d_nctx
		neg_ctx_len:     5
		d_out_pos:       d_bat_p
		d_out_neg:       d_bat_n
		step_frac:       0.4
		d_nonfinite:     unsafe { &int(d_nf) }
		pag_perturb_mid: true
		cross_kv_pos:    &fresh_kv_p
		cross_kv_neg:    &fresh_kv_n
	}, stream) or { panic('fresh distinct cross_kv caches must succeed: ${err}') }
	gsdf_assert_parity(gsdf_download_bf16_buf(d_bat_p, lat.len, stream), gsdf_download_bf16_buf(d_seq_p,
		lat.len, stream), 1e-3, 1e-2, 'unet_b2_sd15_fresh_kv_pos')
	gsdf_assert_parity(gsdf_download_bf16_buf(d_bat_n, lat.len, stream), gsdf_download_bf16_buf(d_seq_n,
		lat.len, stream), 1e-3, 1e-2, 'unet_b2_sd15_fresh_kv_neg')
	mut kv_alias_err := ''
	scope.reset()
	gpu_sd_flux.gpu_unet_forward_cfg_batched(&sd15_cfg, mut g_sd15, mut scope, &gpu_sd_flux.GpuSdUnetCfgBatchedParams{
		d_latent:     d_lat
		width:        4
		height:       4
		sigma:        0.55
		d_pos_ctx:    d_pctx
		pos_ctx_len:  3
		d_neg_ctx:    d_nctx
		neg_ctx_len:  5
		d_out_pos:    d_bat_p
		d_out_neg:    d_bat_n
		step_frac:    0.4
		cross_kv_pos: &fresh_kv_p
		cross_kv_neg: &fresh_kv_p
	}, stream) or { kv_alias_err = err.msg() }
	assert kv_alias_err.contains('cannot alias'), 'same-address cross_kv alias must fail closed (got: ${kv_alias_err})'
	gpu_weights.flush_nonfinite_count(unsafe { &int(d_nf) }, 'test_unet_fast_batched_cfg_parity', stream) or {
		panic(err)
	}
}

// Scope: Differential parity and lifecycle proof for GpuUnetStepGraph CUDA Graph capture/replay.
// Targets: gpu_unet_graph_step, Rule 33 cache-key invalidation, >= 2 replays, free_on_stream.
// Invariants: rel_l2 < 1e-3 vs eager across changing sigma/latents/context; default-deny on CN/ToMe.
fn test_unet_fast_step_graph_parity_and_lifecycle() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	gsdf_warmup_cuda()
	stream := cuda.stream_create_non_blocking()
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	defer {
		cuda.free_device(d_nf)
		cuda.stream_destroy(stream)
	}
	gpu_weights.reset_nonfinite_count(unsafe { &int(d_nf) }, stream) or { panic(err) }
	sdxl_cfg := gsdf_tiny_sdxl_cfg()
	sdxl_w := gsdf_build_unet_weights(sdxl_cfg, 14001)
	mut g_sdxl := gpu_weights.GpuModelWeights{
		arch: .sdxl
	}
	gsdf_upload_unet_model(mut g_sdxl, &sdxl_w, true, stream)
	defer {
		gpu_weights.free_gpu_weights(mut g_sdxl)
	}
	micro := cpu_arch.SdxlMicroCond{
		orig_h:   512.0
		orig_w:   512.0
		target_h: 512.0
		target_w: 512.0
	}
	d_lat1 := gsdf_upload_bf16_buf(gsdf_rand(14101, 64, 0.4), stream)
	d_lat2 := gsdf_upload_bf16_buf(gsdf_rand(14102, 64, 0.35), stream)
	d_lat3 := gsdf_upload_bf16_buf(gsdf_rand(14103, 64, 0.45), stream)
	d_ctx := gsdf_upload_bf16_buf(gsdf_rand(14104, 24, 0.4), stream)
	d_ctx2 := gsdf_upload_bf16_buf(gsdf_rand(14105, 24, 0.35), stream)
	d_pool := gsdf_upload_bf16_buf(gsdf_rand(14106, 8, 0.4), stream)
	d_eager := cuda.malloc_device(128) or { panic(err) }
	d_graph := cuda.malloc_device(128) or { panic(err) }
	defer {
		gsdf_free_ptrs([d_lat1, d_lat2, d_lat3, d_ctx, d_ctx2, d_pool, d_eager, d_graph])
	}
	mut scope := gpu_weights.GpuBufScope{}
	mut kv := gpu_sd_flux.GpuUnetCrossKvCache{}
	mut gr := gpu_sd_flux.GpuUnetStepGraph{}
	defer {
		gr.free_on_stream(stream)
		gr.free_on_stream(stream)
		kv.free()
		scope.free_all()
	}
	steps_lat := [d_lat1, d_lat2, d_lat3]
	steps_sig := [f32(1.1), f32(0.7), f32(0.25)]
	for si in 0 .. 3 {
		p_g := gpu_sd_flux.GpuSdUnetForwardParams{
			d_latent:    steps_lat[si]
			width:       4
			height:      4
			sigma:       steps_sig[si]
			d_context:   d_ctx
			ctx_len:     3
			d_pooled:    d_pool
			micro_cond:  micro
			d_out_eps:   d_graph
			step_frac:   f32(si) * 0.3
			cross_kv:    &kv
			d_nonfinite: unsafe { &int(d_nf) }
		}
		gpu_sd_flux.gpu_unet_graph_step(mut gr, &sdxl_cfg, mut g_sdxl, mut scope, &p_g, stream) or { panic(err) }
		assert gr.captured && gr.replays == u64(si + 1)
		got := gsdf_download_bf16_buf(d_graph, 64, stream)
		scope.reset()
		gpu_sd_flux.gpu_unet_sd_forward_with_scope(&sdxl_cfg, mut g_sdxl, mut scope, &gpu_sd_flux.GpuSdUnetForwardParams{
			...p_g
			d_out_eps: d_eager
		}, stream) or { panic(err) }
		gsdf_assert_parity(got, gsdf_download_bf16_buf(d_eager, 64, stream), 1e-3, 1e-2,
			'unet_graph_sdxl_step_${si}')
	}
	// Cache-key invalidation: flipping pag_perturb_mid recaptures (replays resets to 1).
	p_pag := gpu_sd_flux.GpuSdUnetForwardParams{
		d_latent:        d_lat2
		width:           4
		height:          4
		sigma:           0.5
		d_context:       d_ctx
		ctx_len:         3
		d_pooled:        d_pool
		micro_cond:      micro
		d_out_eps:       d_graph
		step_frac:       0.5
		cross_kv:        &kv
		d_nonfinite:     unsafe { &int(d_nf) }
		pag_perturb_mid: true
	}
	gpu_sd_flux.gpu_unet_graph_step(mut gr, &sdxl_cfg, mut g_sdxl, mut scope, &p_pag, stream) or { panic(err) }
	assert gr.captured && gr.replays == 1
	got_pag := gsdf_download_bf16_buf(d_graph, 64, stream)
	scope.reset()
	gpu_sd_flux.gpu_unet_sd_forward_with_scope(&sdxl_cfg, mut g_sdxl, mut scope, &gpu_sd_flux.GpuSdUnetForwardParams{
		...p_pag
		d_out_eps: d_eager
	}, stream) or { panic(err) }
	gsdf_assert_parity(got_pag, gsdf_download_bf16_buf(d_eager, 64, stream), 1e-3, 1e-2,
		'unet_graph_sdxl_pag_recapture')
	// Non-KV mode: updating d_context across replay stays exact without recapture.
	gpu_sd_flux.gpu_unet_graph_step(mut gr, &sdxl_cfg, mut g_sdxl, mut scope, &gpu_sd_flux.GpuSdUnetForwardParams{
		d_latent:    d_lat1
		width:       4
		height:      4
		sigma:       0.6
		d_context:   d_ctx
		ctx_len:     3
		d_pooled:    d_pool
		micro_cond:  micro
		d_out_eps:   d_graph
		step_frac:   0.5
		d_nonfinite: unsafe { &int(d_nf) }
	}, stream) or { panic(err) }
	assert gr.replays == 1
	p_nokv := gpu_sd_flux.GpuSdUnetForwardParams{
		d_latent:    d_lat2
		width:       4
		height:      4
		sigma:       0.4
		d_context:   d_ctx2
		ctx_len:     3
		d_pooled:    d_pool
		micro_cond:  micro
		d_out_eps:   d_graph
		step_frac:   0.5
		d_nonfinite: unsafe { &int(d_nf) }
	}
	gpu_sd_flux.gpu_unet_graph_step(mut gr, &sdxl_cfg, mut g_sdxl, mut scope, &p_nokv, stream) or {
		panic(err)
	}
	assert gr.replays == 2
	got_nokv := gsdf_download_bf16_buf(d_graph, 64, stream)
	scope.reset()
	gpu_sd_flux.gpu_unet_sd_forward_with_scope(&sdxl_cfg, mut g_sdxl, mut scope, &gpu_sd_flux.GpuSdUnetForwardParams{
		...p_nokv
		d_out_eps: d_eager
	}, stream) or { panic(err) }
	gsdf_assert_parity(got_nokv, gsdf_download_bf16_buf(d_eager, 64, stream), 1e-3, 1e-2,
		'unet_graph_sdxl_nokv_replay')
	mut tome_err := false
	gpu_sd_flux.gpu_unet_graph_step(mut gr, &sdxl_cfg, mut g_sdxl, mut scope, &gpu_sd_flux.GpuSdUnetForwardParams{
		d_latent:   d_lat1
		width:      4
		height:     4
		sigma:      0.5
		d_context:  d_ctx
		ctx_len:    3
		d_pooled:   d_pool
		micro_cond: micro
		d_out_eps:  d_graph
		tome_ratio: 0.25
	}, stream) or { tome_err = true }
	assert tome_err, 'gpu_unet_graph_step must reject tome_ratio > 0'
	mut cn_err := false
	gpu_sd_flux.gpu_unet_graph_step(mut gr, &sdxl_cfg, mut g_sdxl, mut scope, &gpu_sd_flux.GpuSdUnetForwardParams{
		d_latent:      d_lat1
		width:         4
		height:        4
		sigma:         0.5
		d_context:     d_ctx
		ctx_len:       3
		d_pooled:      d_pool
		micro_cond:    micro
		d_out_eps:     d_graph
		step_frac:     0.5
		control_units: [
			core.ControlNetUnit{
				model:          'cn_dummy'
				enabled:        true
				weight:         0.5
				guidance_start: 0.0
				guidance_end:   1.0
			},
		]
		control_hints: [d_lat1]
	}, stream) or { cn_err = true }
	assert cn_err, 'gpu_unet_graph_step must reject active ControlNet'
	gr.free_on_stream(stream)
	assert !gr.captured && gr.replays == 0
	gpu_weights.flush_nonfinite_count(unsafe { &int(d_nf) }, 'test_unet_fast_step_graph_parity_and_lifecycle',
		stream) or { panic(err) }
}

// Scope: GPU Token Merging (ToMe) identity at ratio=0.0 and finite non-zero delta at ratio=0.25.
// Targets: gpu_unet_apply_tome_self_attn, gpu_unet_sd_forward_with_scope, gpu_unet_forward_cfg_batched.
// Invariants: ratio=0.0 is exact identity; ratio=0.25 finite bounded non-zero delta; bad ratio errors.
fn test_unet_fast_tome_identity_and_active_delta() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	gsdf_warmup_cuda()
	stream := cuda.stream_create_non_blocking()
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	defer {
		cuda.free_device(d_nf)
		cuda.stream_destroy(stream)
	}
	gpu_weights.reset_nonfinite_count(unsafe { &int(d_nf) }, stream) or { panic(err) }
	sd15_cfg := gsdf_tiny_sd15_cfg()
	sd15_w := gsdf_build_unet_weights(sd15_cfg, 15001)
	mut g_sd15 := gpu_weights.GpuModelWeights{
		arch: .sd15
	}
	gsdf_upload_unet_model(mut g_sd15, &sd15_w, false, stream)
	defer {
		gpu_weights.free_gpu_weights(mut g_sd15)
	}
	// 8x8 latent -> hw=64 at level 0 and hw=16 at mid block (target_remove >= 4 at ratio=0.25).
	lat := gsdf_rand(15101, 256, 0.45)
	d_lat := gsdf_upload_bf16_buf(lat, stream)
	d_pctx := gsdf_upload_bf16_buf(gsdf_rand(15102, 32, 0.4), stream)
	d_nctx := gsdf_upload_bf16_buf(gsdf_rand(15103, 32, 0.35), stream)
	d_out0 := cuda.malloc_device(512) or { panic(err) }
	d_out25 := cuda.malloc_device(512) or { panic(err) }
	d_out_n := cuda.malloc_device(512) or { panic(err) }
	d_bat_p := cuda.malloc_device(512) or { panic(err) }
	d_bat_n := cuda.malloc_device(512) or { panic(err) }
	defer {
		gsdf_free_ptrs([d_lat, d_pctx, d_nctx, d_out0, d_out25, d_out_n, d_bat_p, d_bat_n])
	}
	mut scope := gpu_weights.GpuBufScope{}
	defer {
		scope.free_all()
	}
	base_p := gpu_sd_flux.GpuSdUnetForwardParams{
		d_latent:    d_lat
		width:       8
		height:      8
		sigma:       0.75
		d_context:   d_pctx
		ctx_len:     4
		d_out_eps:   d_out0
		step_frac:   0.5
		d_nonfinite: unsafe { &int(d_nf) }
	}
	scope.reset()
	gpu_sd_flux.gpu_unet_sd_forward_with_scope(&sd15_cfg, mut g_sd15, mut scope, &gpu_sd_flux.GpuSdUnetForwardParams{
		...base_p
		tome_ratio: 0.0
	}, stream) or { panic(err) }
	out0 := gsdf_download_bf16_buf(d_out0, lat.len, stream)
	scope.reset()
	gpu_sd_flux.gpu_unet_sd_forward_with_scope(&sd15_cfg, mut g_sd15, mut scope, &gpu_sd_flux.GpuSdUnetForwardParams{
		...base_p
		d_out_eps: d_out25
	}, stream) or { panic(err) }
	out_def := gsdf_download_bf16_buf(d_out25, lat.len, stream)
	for i := 0; i < out0.len; i++ {
		assert math.f32_bits(out0[i]) == math.f32_bits(out_def[i]), 'tome_ratio=0.0 must be bit-exact identity at ${i}'
	}
	scope.reset()
	gpu_sd_flux.gpu_unet_sd_forward_with_scope(&sd15_cfg, mut g_sd15, mut scope, &gpu_sd_flux.GpuSdUnetForwardParams{
		...base_p
		d_out_eps:  d_out25
		tome_ratio: 0.25
	}, stream) or { panic(err) }
	out25 := gsdf_download_bf16_buf(d_out25, lat.len, stream)
	rel_l2, max_abs := gsdf_diff_metrics(out25, out0, 'tome_025_vs_000')
	eprintln('TOME_DELTA ratio=0.25: rel_l2=${rel_l2:.6f} max_abs=${max_abs:.6f} (n=${out0.len})')
	assert max_abs > 1e-5 && rel_l2 < 1.0, 'ToMe 0.25 delta out of range: rel_l2=${rel_l2} max_abs=${max_abs}'
	scope.reset()
	gpu_sd_flux.gpu_unet_sd_forward_with_scope(&sd15_cfg, mut g_sd15, mut scope, &gpu_sd_flux.GpuSdUnetForwardParams{
		...base_p
		d_context:  d_nctx
		d_out_eps:  d_out_n
		tome_ratio: 0.25
	}, stream) or { panic(err) }
	out_n25 := gsdf_download_bf16_buf(d_out_n, lat.len, stream)
	scope.reset()
	gpu_sd_flux.gpu_unet_forward_cfg_batched(&sd15_cfg, mut g_sd15, mut scope, &gpu_sd_flux.GpuSdUnetCfgBatchedParams{
		d_latent:    d_lat
		width:       8
		height:      8
		sigma:       0.75
		d_pos_ctx:   d_pctx
		pos_ctx_len: 4
		d_neg_ctx:   d_nctx
		neg_ctx_len: 4
		d_out_pos:   d_bat_p
		d_out_neg:   d_bat_n
		step_frac:   0.5
		d_nonfinite: unsafe { &int(d_nf) }
		tome_ratio:  0.25
	}, stream) or { panic(err) }
	gsdf_assert_parity(gsdf_download_bf16_buf(d_bat_p, lat.len, stream), out25, 1e-3, 1e-2,
		'unet_b2_tome25_pos')
	gsdf_assert_parity(gsdf_download_bf16_buf(d_bat_n, lat.len, stream), out_n25, 1e-3, 1e-2,
		'unet_b2_tome25_neg')
	mut bad_err := false
	gpu_sd_flux.gpu_unet_sd_forward_with_scope(&sd15_cfg, mut g_sd15, mut scope, &gpu_sd_flux.GpuSdUnetForwardParams{
		...base_p
		tome_ratio: 0.9
	}, stream) or { bad_err = true }
	assert bad_err, 'tome_ratio=0.9 must fail fast'
	gpu_weights.flush_nonfinite_count(unsafe { &int(d_nf) }, 'test_unet_fast_tome_identity_and_active_delta',
		stream) or { panic(err) }
}

fn gsdf_f32_to_f16(x f32) u16 {
	u := math.f32_bits(x)
	sign := u16((u >> 16) & 0x8000)
	exp := int((u >> 23) & 0xff) - 127 + 15
	mant := u & 0x007fffff
	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		m := mant | 0x00800000
		shift := u32(14 - exp)
		mut half := m >> shift
		rem := m & ((u32(1) << shift) - 1)
		mid := u32(1) << (shift - 1)
		if rem > mid || (rem == mid && (half & 1) == 1) {
			half++
		}
		return sign | u16(half)
	}
	if exp >= 31 {
		if (u & 0x7f800000) == 0x7f800000 && mant != 0 {
			return sign | 0x7e00
		}
		return sign | 0x7c00
	}
	mut half_exp := u32(exp) << 10
	mut half_mant := mant >> 13
	rem := mant & 0x1fff
	if rem > 0x1000 || (rem == 0x1000 && (half_mant & 1) == 1) {
		half_mant++
		if half_mant == 0x400 {
			half_mant = 0
			half_exp += 0x400
			if half_exp >= 0x7c00 {
				return sign | 0x7c00
			}
		}
	}
	return sign | u16(half_exp | half_mant)
}

fn gsdf_convert_dense_to_f16(mut gw gpu_weights.GpuModelWeights, stream cuda.Stream) {
	keys := gw.dense_tensors.keys()
	for k in keys {
		buf := gw.dense_tensors[k] or { continue }
		elems := int(buf.bytes / 2)
		vals := gsdf_download_bf16_buf(buf.dev_ptr, elems, stream)
		mut f16 := []u16{len: vals.len}
		for i, v in vals {
			f16[i] = gsdf_f32_to_f16(v)
		}
		new_ptr := cuda.malloc_device(buf.bytes) or { panic('f16 malloc ${k} failed: ${err}') }
		assert cuda.memcpy_async(new_ptr, f16.data, buf.bytes, cuda.cuda_memcpy_host_to_device,
			stream) == 0
		assert cuda.stream_synchronize(stream) == 0
		cuda.free_device(buf.dev_ptr)
		gw.dense_tensors[k] = gpu_weights.GpuTensorBuf{
			name:    buf.name
			dev_ptr: new_ptr
			bytes:   buf.bytes
			dtype:   'F16'
			shape:   buf.shape.clone()
		}
	}
}

fn gsdf_swap_weight_and_expect_reject(mut gw gpu_weights.GpuModelWeights, swap_key string, label string, stream cuda.Stream, call fn () !) {
	orig := gw.dense_tensors[swap_key] or { panic('${label}: missing ${swap_key}') }
	d_merged := cuda.malloc_device(orig.bytes) or { panic(err) }
	assert cuda.memset_async(d_merged, 0, orig.bytes, stream) == 0
	assert cuda.stream_synchronize(stream) == 0
	gw.dense_tensors[swap_key] = gpu_weights.GpuTensorBuf{
		name:    orig.name
		dev_ptr: d_merged
		bytes:   orig.bytes
		dtype:   orig.dtype
		shape:   orig.shape.clone()
	}
	mut got_err := ''
	call() or { got_err = err.msg() }
	gw.dense_tensors[swap_key] = orig
	cuda.free_device(d_merged)
	assert got_err.contains('cross_kv') && got_err.contains('mismatch'), '${label}: d_merged swap must fail closed (got: ${got_err})'
}

// Scope: Regression test for lazy F16->BF16 promotion during step 0 with GpuUnetCrossKvCache.
// Targets: gpu_unet_forward_cfg_batched, gpu_unet_sd_forward_with_scope, gpu_unet_graph_step.
// Invariants: Step 0+1 succeed on fresh F16 weights with KV reuse; d_merged swap still fails closed.
fn test_unet_fast_f16_lazy_promote_cross_kv_and_swap() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	gsdf_warmup_cuda()
	stream := cuda.stream_create_non_blocking()
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	defer {
		cuda.free_device(d_nf)
		cuda.stream_destroy(stream)
	}
	gpu_weights.reset_nonfinite_count(unsafe { &int(d_nf) }, stream) or { panic(err) }
	sd15_cfg := gsdf_tiny_sd15_cfg()
	sd15_w := gsdf_build_unet_weights(sd15_cfg, 16001)
	d_lat1 := gsdf_upload_bf16_buf(gsdf_rand(16101, 64, 0.4), stream)
	d_lat2 := gsdf_upload_bf16_buf(gsdf_rand(16102, 64, 0.35), stream)
	d_pctx := gsdf_upload_bf16_buf(gsdf_rand(16103, 24, 0.4), stream)
	d_nctx := gsdf_upload_bf16_buf(gsdf_rand(16104, 40, 0.35), stream)
	d_out_p := cuda.malloc_device(128) or { panic(err) }
	d_out_n := cuda.malloc_device(128) or { panic(err) }
	defer {
		gsdf_free_ptrs([d_lat1, d_lat2, d_pctx, d_nctx, d_out_p, d_out_n])
	}
	swap_key := 'mid_block.attentions.0.transformer_blocks.0.attn2.to_k.weight'
	mut scope := gpu_weights.GpuBufScope{}
	defer {
		scope.free_all()
	}

	// 1. Batched CFG (bsz=2) on fresh F16 weights across step 0 and step 1.
	mut g_bat := gpu_weights.GpuModelWeights{
		arch: .sd15
	}
	gsdf_upload_unet_model(mut g_bat, &sd15_w, false, stream)
	gsdf_convert_dense_to_f16(mut g_bat, stream)
	mut kv_p := gpu_sd_flux.GpuUnetCrossKvCache{}
	mut kv_n := gpu_sd_flux.GpuUnetCrossKvCache{}
	defer {
		kv_p.free()
		kv_n.free()
		gpu_weights.free_gpu_weights(mut g_bat)
	}
	pre_bat_ep := gpu_sd_flux.unet_weights_epoch(&g_bat)
	pre_swap_buf := g_bat.dense_tensors[swap_key] or { panic('missing ${swap_key}') }
	assert pre_swap_buf.dtype == 'F16'
	for si, lat_ptr in [d_lat1, d_lat2] {
		scope.reset()
		gpu_sd_flux.gpu_unet_forward_cfg_batched(&sd15_cfg, mut g_bat, mut scope, &gpu_sd_flux.GpuSdUnetCfgBatchedParams{
			d_latent:     lat_ptr
			width:        4
			height:       4
			sigma:        if si == 0 { f32(0.8) } else { f32(0.4) }
			d_pos_ctx:    d_pctx
			pos_ctx_len:  3
			d_neg_ctx:    d_nctx
			neg_ctx_len:  5
			d_out_pos:    d_out_p
			d_out_neg:    d_out_n
			step_frac:    f32(si) * 0.5
			cross_kv_pos: &kv_p
			cross_kv_neg: &kv_n
			d_nonfinite:  unsafe { &int(d_nf) }
		}, stream) or { panic('f16 batched CFG step ${si} failed: ${err}') }
		if si == 0 {
			assert gpu_sd_flux.unet_weights_epoch(&g_bat) != pre_bat_ep, 'positive control: step 0 must promote F16->BF16'
			post_swap_buf := g_bat.dense_tensors[swap_key] or { panic('missing ${swap_key}') }
			assert gpu_weights.is_bf16_dtype(post_swap_buf.dtype)
		}
	}
	assert kv_p.hits > 0 && kv_n.hits > 0, 'batched CFG step 1 must reuse promoted cross_kv'
	gsdf_swap_weight_and_expect_reject(mut g_bat, swap_key, 'batched_cfg', stream, fn [sd15_cfg, mut g_bat, mut scope, d_lat2, d_pctx, d_nctx, d_out_p, d_out_n, mut kv_p, mut kv_n, stream] () ! {
		gpu_sd_flux.gpu_unet_forward_cfg_batched(&sd15_cfg, mut g_bat, mut scope, &gpu_sd_flux.GpuSdUnetCfgBatchedParams{
			d_latent:     d_lat2
			width:        4
			height:       4
			sigma:        0.3
			d_pos_ctx:    d_pctx
			pos_ctx_len:  3
			d_neg_ctx:    d_nctx
			neg_ctx_len:  5
			d_out_pos:    d_out_p
			d_out_neg:    d_out_n
			step_frac:    0.7
			cross_kv_pos: &kv_p
			cross_kv_neg: &kv_n
		}, stream)!
	})

	// 2. Single-branch SD1.5 forward on fresh F16 weights across step 0 and step 1.
	mut g_seq := gpu_weights.GpuModelWeights{
		arch: .sd15
	}
	gsdf_upload_unet_model(mut g_seq, &sd15_w, false, stream)
	gsdf_convert_dense_to_f16(mut g_seq, stream)
	mut kv_s := gpu_sd_flux.GpuUnetCrossKvCache{}
	defer {
		kv_s.free()
		gpu_weights.free_gpu_weights(mut g_seq)
	}
	pre_seq_ep := gpu_sd_flux.unet_weights_epoch(&g_seq)
	for si, lat_ptr in [d_lat1, d_lat2] {
		scope.reset()
		gpu_sd_flux.gpu_unet_sd_forward_with_scope(&sd15_cfg, mut g_seq, mut scope, &gpu_sd_flux.GpuSdUnetForwardParams{
			d_latent:    lat_ptr
			width:       4
			height:      4
			sigma:       if si == 0 { f32(0.8) } else { f32(0.4) }
			d_context:   d_pctx
			ctx_len:     3
			d_out_eps:   d_out_p
			step_frac:   f32(si) * 0.5
			cross_kv:    &kv_s
			d_nonfinite: unsafe { &int(d_nf) }
		}, stream) or { panic('f16 seq step ${si} failed: ${err}') }
		if si == 0 {
			assert gpu_sd_flux.unet_weights_epoch(&g_seq) != pre_seq_ep
		}
	}
	assert kv_s.hits > 0
	gsdf_swap_weight_and_expect_reject(mut g_seq, swap_key, 'seq_sd', stream, fn [sd15_cfg, mut g_seq, mut scope, d_lat2, d_pctx, d_out_p, mut kv_s, stream] () ! {
		gpu_sd_flux.gpu_unet_sd_forward_with_scope(&sd15_cfg, mut g_seq, mut scope, &gpu_sd_flux.GpuSdUnetForwardParams{
			d_latent:  d_lat2
			width:     4
			height:    4
			sigma:     0.3
			d_context: d_pctx
			ctx_len:   3
			d_out_eps: d_out_p
			step_frac: 0.7
			cross_kv:  &kv_s
		}, stream)!
	})

	// 3. CUDA Graph step on fresh F16 weights across step 0 and step 1 (no recapture).
	mut g_gr := gpu_weights.GpuModelWeights{
		arch: .sd15
	}
	gsdf_upload_unet_model(mut g_gr, &sd15_w, false, stream)
	gsdf_convert_dense_to_f16(mut g_gr, stream)
	mut kv_g := gpu_sd_flux.GpuUnetCrossKvCache{}
	mut gr := gpu_sd_flux.GpuUnetStepGraph{}
	defer {
		gr.free_on_stream(stream)
		kv_g.free()
		gpu_weights.free_gpu_weights(mut g_gr)
	}
	for si, lat_ptr in [d_lat1, d_lat2] {
		gpu_sd_flux.gpu_unet_graph_step(mut gr, &sd15_cfg, mut g_gr, mut scope, &gpu_sd_flux.GpuSdUnetForwardParams{
			d_latent:    lat_ptr
			width:       4
			height:      4
			sigma:       if si == 0 { f32(0.8) } else { f32(0.4) }
			d_context:   d_pctx
			ctx_len:     3
			d_out_eps:   d_out_p
			step_frac:   f32(si) * 0.5
			cross_kv:    &kv_g
			d_nonfinite: unsafe { &int(d_nf) }
		}, stream) or { panic('f16 graph step ${si} failed: ${err}') }
		assert gr.captured && gr.replays == u64(si + 1)
	}
	gsdf_swap_weight_and_expect_reject(mut g_gr, swap_key, 'graph_step', stream, fn [mut gr, sd15_cfg, mut g_gr, mut scope, d_lat2, d_pctx, d_out_p, mut kv_g, stream] () ! {
		gpu_sd_flux.gpu_unet_graph_step(mut gr, &sd15_cfg, mut g_gr, mut scope, &gpu_sd_flux.GpuSdUnetForwardParams{
			d_latent:  d_lat2
			width:     4
			height:    4
			sigma:     0.3
			d_context: d_pctx
			ctx_len:   3
			d_out_eps: d_out_p
			step_frac: 0.7
			cross_kv:  &kv_g
		}, stream)!
	})
	gpu_weights.flush_nonfinite_count(unsafe { &int(d_nf) }, 'test_unet_fast_f16_lazy_promote_cross_kv_and_swap',
		stream) or { panic(err) }
}

// Scope: Regression test proving dynamic workspace growth does not churn unet_weights_epoch
//        or break unet_verify_promoted_epoch / cross_kv reuse, while weight mutations still fail RED.
// Targets: unet_weights_epoch, unet_capture_prom_snap, unet_verify_promoted_epoch, unet_bind_cross_kv.
// Invariants: Pure workspace delta keeps epoch identical; dev_ptr or weights_vram skew fails closed.
fn test_unet_fast_workspace_growth_preserves_weights_epoch() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	gsdf_warmup_cuda()
	stream := cuda.stream_create_non_blocking()
	defer {
		cuda.stream_destroy(stream)
	}
	sd15_cfg := gsdf_tiny_sd15_cfg()
	sd15_w := gsdf_build_unet_weights(sd15_cfg, 17001)
	d_ctx := gsdf_upload_bf16_buf(gsdf_rand(17101, 24, 0.4), stream)
	defer {
		cuda.free_device(d_ctx)
	}
	mut gw := gpu_weights.GpuModelWeights{
		arch: .sd15
	}
	gsdf_upload_unet_model(mut gw, &sd15_w, false, stream)
	mut ck := gpu_sd_flux.GpuUnetCrossKvCache{}
	defer {
		ck.free()
		gpu_weights.free_gpu_weights(mut gw)
	}
	pre_ep := gpu_sd_flux.unet_weights_epoch(&gw)
	snap := gpu_sd_flux.unet_capture_prom_snap(&gw, pre_ep)
	assert !snap.has_non_bf16, 'positive control: all uploaded weights must be BF16'
	unsafe {
		gpu_sd_flux.unet_bind_cross_kv(&ck, voidptr(&gw), pre_ep, d_ctx, 3, sd15_cfg.context_dim, stream) or {
			panic('initial bind failed: ${err}')
		}
	}
	ck.ctx_ptr = d_ctx
	ck.ctx_len = 3
	ck.weights_ptr = voidptr(&gw)
	ck.weights_epoch = pre_ep

	// Simulate workspace growth (256x256 -> 1024x1024): both workspace_bytes and total_vram_bytes grow identically.
	ws_delta := u64(65536)
	gw.workspace_bytes += ws_delta
	gw.total_vram_bytes += ws_delta
	post_ep := gpu_sd_flux.unet_weights_epoch(&gw)
	assert post_ep == pre_ep, 'workspace growth mutated unet_weights_epoch (${pre_ep} -> ${post_ep})'
	ok_ws, ver_ep := gpu_sd_flux.unet_verify_promoted_epoch(&gw, &snap)
	assert ok_ws && ver_ep == pre_ep, 'unet_verify_promoted_epoch rejected pure workspace growth'
	unsafe {
		gpu_sd_flux.unet_bind_cross_kv(&ck, voidptr(&gw), post_ep, d_ctx, 3, sd15_cfg.context_dim, stream) or {
			panic('cross_kv rebind after workspace growth failed: ${err}')
		}
	}

	// Simulate EXL3 FWHT-128 BF16 cache growth: __exl3_had_bf16__:* entry + both counters grow identically.
	exl3_key := '__exl3_had_bf16__:test'
	exl3_delta := u64(32768)
	d_exl3_fake := cuda.malloc_device(exl3_delta) or { panic(err) }
	gw.bf16_cache[exl3_key] = gpu_weights.GpuTensorBuf{
		name:    exl3_key
		dev_ptr: d_exl3_fake
		bytes:   exl3_delta
		dtype:   'BF16'
		shape:   [i64(128), i64(128)]
	}
	gw.exl3_had_cache_bytes += exl3_delta
	gw.total_vram_bytes += exl3_delta
	post_exl3_ep := gpu_sd_flux.unet_weights_epoch(&gw)
	assert post_exl3_ep == pre_ep, 'EXL3 cache growth mutated unet_weights_epoch (${pre_ep} -> ${post_exl3_ep})'
	ok_exl3, ver_exl3_ep := gpu_sd_flux.unet_verify_promoted_epoch(&gw, &snap)
	assert ok_exl3 && ver_exl3_ep == pre_ep, 'unet_verify_promoted_epoch rejected derived EXL3 cache growth'
	unsafe {
		gpu_sd_flux.unet_bind_cross_kv(&ck, voidptr(&gw), post_exl3_ep, d_ctx, 3, sd15_cfg.context_dim, stream) or {
			panic('cross_kv rebind after EXL3 cache growth failed: ${err}')
		}
	}

	// Negative 1: weights_vram skew (total_vram_bytes changes without workspace_bytes/exl3_had_cache_bytes) must fail RED.
	gw.total_vram_bytes += 4096
	assert gpu_sd_flux.unet_weights_epoch(&gw) != pre_ep, 'weights_vram skew must change unet_weights_epoch'
	ok_skew, _ := gpu_sd_flux.unet_verify_promoted_epoch(&gw, &snap)
	assert !ok_skew, 'unet_verify_promoted_epoch must reject weights_vram skew'
	gw.total_vram_bytes -= 4096

	// Negative 2: actual weight pointer mutation must change epoch and fail cross_kv + promoted verify RED.
	swap_key := 'mid_block.attentions.0.transformer_blocks.0.attn2.to_k.weight'
	orig := gw.dense_tensors[swap_key] or { panic('missing ${swap_key}') }
	d_alt := cuda.malloc_device(orig.bytes) or { panic(err) }
	gw.dense_tensors[swap_key] = gpu_weights.GpuTensorBuf{
		name:    orig.name
		dev_ptr: d_alt
		bytes:   orig.bytes
		dtype:   orig.dtype
		shape:   orig.shape.clone()
	}
	mut_ep := gpu_sd_flux.unet_weights_epoch(&gw)
	assert mut_ep != pre_ep, 'dev_ptr swap must change unet_weights_epoch'
	ok_swap, _ := gpu_sd_flux.unet_verify_promoted_epoch(&gw, &snap)
	assert !ok_swap, 'unet_verify_promoted_epoch must reject dev_ptr swap'
	mut swap_err := ''
	unsafe {
		gpu_sd_flux.unet_bind_cross_kv(&ck, voidptr(&gw), mut_ep, d_ctx, 3, sd15_cfg.context_dim, stream) or {
			swap_err = err.msg()
		}
	}
	gw.dense_tensors[swap_key] = orig
	cuda.free_device(d_alt)
	assert swap_err.contains('cross_kv') && swap_err.contains('mismatch'), 'cross_kv must reject mutated weight pointer (got: ${swap_err})'
}

// Scope: Real -d cuda multi-chunk GpuBufScope 1.2 GiB/step arena test (zero graveyard).
// Targets: GpuBufScope.alloc, reset, reset_and_trim, free_all, save_mark, restore_mark, total_vram_bytes.
// Invariants: chunks <= 64 MiB; total_vram_bytes <= 1536 MiB (zero 5.9 GiB graveyard);
//             zero grows on steps 1..24 with exact pointer reuse; total_vram_bytes == 0 after free_all().
fn test_gpu_buf_scope_multistep_real_cuda() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	gsdf_warmup_cuda()
	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }, 'stream_create_non_blocking returned nil'
	mut s := gpu_weights.GpuBufScope{}
	defer {
		s.reset_and_trim(stream)
		s.free_all()
		cuda.stream_destroy(stream)
	}
	chunk_bytes := u64(40) << 20
	allocs_per_step := 30 // 30 x 40 MiB = 1.2 GiB/step
	steps := 25
	mut prev_grows := 0
	mut grows_after_step0 := 0
	mut step1_ptrs := []voidptr{cap: allocs_per_step}
	for step := 0; step < steps; step++ {
		for ai := 0; ai < allocs_per_step; ai++ {
			ptr := s.alloc(chunk_bytes) or {
				panic('step=${step} alloc=${ai} cudaMalloc failed: ${err}')
			}
			assert ptr != unsafe { nil }, 'step=${step} alloc=${ai} returned nil ptr'
			assert u64(ptr) % gpu_weights.gpu_buf_arena_align == 0, 'step=${step} alloc=${ai} unaligned ptr'
			if s.grow_count > prev_grows {
				if step > 0 {
					grows_after_step0 += s.grow_count - prev_grows
				}
				prev_grows = s.grow_count
			}
			if step == 1 {
				step1_ptrs << ptr
			} else if step > 1 {
				assert ptr == step1_ptrs[ai], 'step=${step} alloc=${ai} did not reuse steady-state arena ptr'
			}
		}
		s.reset()
		assert s.offset == 0
		assert s.cur_idx == 0
	}
	assert s.total_vram_bytes() <= u64(1536) << 20, 'total VRAM ${s.total_vram_bytes()} exceeded 1536 MiB'
	assert s.total_vram_bytes() == u64(1200) << 20, 'expected exact 1200 MiB, got ${s.total_vram_bytes()}'
	assert s.retired.len == 0, 'multi-chunk arena must have 0 retired blocks, got ${s.retired.len}'
	assert s.blocks.len == 30, 'expected 30 reusable chunks, got ${s.blocks.len}'
	for bi, b in s.blocks {
		assert b.capacity <= gpu_weights.gpu_buf_arena_max_chunk, 'chunk ${bi} capacity ${b.capacity} exceeded 64 MiB cap'
	}
	assert s.grow_count == 30, 'expected 30 warmup grows, got ${s.grow_count}'
	assert grows_after_step0 == 0, 'expected 0 grows on steps 1..24, got ${grows_after_step0}'
	assert s.alloc_count == steps * allocs_per_step

	// Verify save_mark / restore_mark across chunk boundaries.
	p0 := s.alloc(chunk_bytes) or { panic(err) }
	mark := s.save_mark()
	_ = s.alloc(chunk_bytes) or { panic(err) }
	_ = s.alloc(chunk_bytes) or { panic(err) }
	s.restore_mark(mark)
	assert s.cur_idx == 0 && s.offset == chunk_bytes
	assert s.blocks[1].offset == 0 && s.blocks[2].offset == 0
	assert p0 == step1_ptrs[0]

	s.reset_and_trim(stream)
	assert s.offset == 0
	assert s.cur_idx == 0
	assert s.retired.len == 0
	assert s.retired_caps.len == 0
	assert s.total_vram_bytes() == u64(1200) << 20

	s.free_all()
	assert s.total_vram_bytes() == 0
	assert s.capacity == 0
	assert s.offset == 0
	assert s.cur_idx == 0
	assert s.active == unsafe { nil }
	assert s.blocks.len == 0
	assert s.retired.len == 0
	assert s.retired_caps.len == 0
}
