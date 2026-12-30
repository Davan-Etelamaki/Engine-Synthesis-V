// Scope: Gate 25b full-graph GPU-vs-CPU numerical oracle parity for SDXL, SD1.5,
//        Classic Multi-ControlNet + LoRA, CLIP-L/G + T5-XXL (+TI splice), and
//        AutoencoderKL (4-ch/16-ch encode+decode).
// Invariants: Identical deterministic weights on CPU & GPU; rel_l2 < 0.02 & max_abs bounded;
//             strict zero NaN/Inf; zero leaked VRAM across load -> forward -> free.
module gpu_pipeline

import cuda
import math
import diffusion.core
import diffusion.cpu_arch
import diffusion.cpu_arch_te
import diffusion.gpu_sd_flux
import diffusion.gpu_weights

// Process-local tracked device allocation counters (immune to shared-GPU
// concurrent VRAM allocations from other processes that jitter cudaMemGetInfo).
fn C.cuda_host_live_device_bytes() u64
fn C.cuda_host_live_device_count() u64

struct GsdVramBaseline {
	device_bytes u64
	device_count u64
	workspace    u64
	lt_handles   u32
}

fn gsd_vram_baseline() GsdVramBaseline {
	return GsdVramBaseline{
		device_bytes: C.cuda_host_live_device_bytes()
		device_count: C.cuda_host_live_device_count()
		workspace:    cuda.es_diff_live_workspace_bytes(unsafe { nil })
		lt_handles:   cuda.es_diff_live_lt_handle_count(unsafe { nil })
	}
}

fn gsd_assert_zero_vram_leak(label string, base GsdVramBaseline, peak_bytes u64, peak_count u64, stream cuda.Stream) {
	assert peak_bytes > base.device_bytes && peak_count > base.device_count, '${label}: positive control failed (base=${base.device_bytes}/${base.device_count} peak=${peak_bytes}/${peak_count})'
	cur_bytes := C.cuda_host_live_device_bytes()
	cur_count := C.cuda_host_live_device_count()
	ws_stream := cuda.es_diff_live_workspace_bytes(stream)
	lt_stream := cuda.es_diff_live_lt_handle_count(stream)
	cur_ws := cuda.es_diff_live_workspace_bytes(unsafe { nil })
	cur_lt := cuda.es_diff_live_lt_handle_count(unsafe { nil })
	assert cur_bytes == base.device_bytes && cur_count == base.device_count, '${label}: tracked device alloc leak: bytes ${base.device_bytes}->${cur_bytes}, count ${base.device_count}->${cur_count}'
	assert ws_stream == 0 && lt_stream == 0, '${label}: residual stream workspace=${ws_stream} handles=${lt_stream}'
	assert cur_ws == base.workspace && cur_lt == base.lt_handles, '${label}: diffusion workspace/handle leak: ws ${base.workspace}->${cur_ws}, lt ${base.lt_handles}->${cur_lt}'
}

fn gsd_warmup_cuda() {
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

fn gsd_f32_to_bf16(x f32) u16 {
	u := math.f32_bits(x)
	if (u & 0x7f800000) == 0x7f800000 && (u & 0x007fffff) != 0 {
		return u16((u >> 16) | 0x0040)
	}
	bias := u32(0x00007fff) + ((u >> 16) & 1)
	return u16((u + bias) >> 16)
}

fn gsd_bf16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

fn gsd_upload_bf16_vec(mut w gpu_weights.GpuModelWeights, key string, data []f32, shape []i64, stream cuda.Stream) {
	mut bf16 := []u16{len: data.len}
	for i, v in data {
		bf16[i] = gsd_f32_to_bf16(v)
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

fn gsd_upload_bf16_buf(data []f32, stream cuda.Stream) voidptr {
	mut bf16 := []u16{len: data.len}
	for i, v in data {
		bf16[i] = gsd_f32_to_bf16(v)
	}
	bytes := u64(bf16.len) * 2
	ptr := cuda.malloc_device(bytes) or { panic('malloc buf failed: ${err}') }
	assert cuda.memcpy_async(ptr, bf16.data, bytes, cuda.cuda_memcpy_host_to_device, stream) == 0
	assert cuda.stream_synchronize(stream) == 0
	return ptr
}

fn gsd_download_bf16_buf(ptr voidptr, count int, stream cuda.Stream) []f32 {
	assert cuda.stream_synchronize(stream) == 0
	mut bf16 := []u16{len: count}
	bytes := u64(count) * 2
	assert cuda.memcpy_sync(bf16.data, ptr, bytes, cuda.cuda_memcpy_device_to_host) == 0
	mut out := []f32{len: count}
	for i, b in bf16 {
		out[i] = gsd_bf16_to_f32(b)
	}
	return out
}

fn gsd_assert_parity(got []f32, ref []f32, max_rel_l2 f64, max_abs_lim f64, label string) {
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

fn gsd_rand(seed u64, n int, scale f32) []f32 {
	raw := core.philox_randn_f32(seed, n)
	mut out := []f32{len: n}
	for i, v in raw {
		out[i] = v * scale
	}
	return out
}

fn gsd_ones(n int) []f32 {
	mut out := []f32{len: n}
	for i := 0; i < n; i++ {
		out[i] = 1.0
	}
	return out
}

fn gsd_zeros(n int) []f32 {
	return []f32{len: n}
}

fn gsd_make_gpu_lora(a []f32, b []f32, in_dim int, out_dim int, rank int, scale f32, stream cuda.Stream) (gpu_weights.GpuLoraAdapter, []voidptr) {
	d_a := gsd_upload_bf16_buf(a, stream)
	d_b := gsd_upload_bf16_buf(b, stream)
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

fn gsd_free_ptrs(ptrs []voidptr) {
	for p in ptrs {
		if p != unsafe { nil } {
			cuda.free_device(p)
		}
	}
}

fn gsd_build_unet_weights(cfg cpu_arch.SdUnetConfig, seed u64) cpu_arch.SdUnetWeights {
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

fn gsd_upload_unet_linear(mut gw gpu_weights.GpuModelWeights, key string, l &cpu_arch.SdUnetLinear, stream cuda.Stream) {
	gsd_upload_bf16_vec(mut gw, '${key}.weight', l.weight, [i64(l.out_dim), i64(l.in_dim)],
		stream)
	if l.bias.len > 0 {
		gsd_upload_bf16_vec(mut gw, '${key}.bias', l.bias, [i64(l.out_dim)], stream)
	}
}

fn gsd_upload_unet_conv(mut gw gpu_weights.GpuModelWeights, key string, c &cpu_arch.SdUnetConv2d, stream cuda.Stream) {
	gsd_upload_bf16_vec(mut gw, '${key}.weight', c.weight, [i64(c.out_ch), i64(c.in_ch), i64(c.kh),
		i64(c.kw)], stream)
	if c.bias.len > 0 {
		gsd_upload_bf16_vec(mut gw, '${key}.bias', c.bias, [i64(c.out_ch)], stream)
	}
}

fn gsd_upload_unet_gn(mut gw gpu_weights.GpuModelWeights, key string, gn &cpu_arch.SdUnetGroupNorm, stream cuda.Stream) {
	gsd_upload_bf16_vec(mut gw, '${key}.gamma', gn.gamma, [i64(gn.gamma.len)], stream)
	gsd_upload_bf16_vec(mut gw, '${key}.beta', gn.beta, [i64(gn.beta.len)], stream)
}

fn gsd_upload_unet_ln(mut gw gpu_weights.GpuModelWeights, key string, ln &cpu_arch.SdUnetLayerNorm, stream cuda.Stream) {
	gsd_upload_bf16_vec(mut gw, '${key}.gamma', ln.gamma, [i64(ln.gamma.len)], stream)
	gsd_upload_bf16_vec(mut gw, '${key}.beta', ln.beta, [i64(ln.beta.len)], stream)
}

fn gsd_upload_unet_resnet(mut gw gpu_weights.GpuModelWeights, key string, r &cpu_arch.SdUnetResnetWeights, stream cuda.Stream) {
	gsd_upload_unet_gn(mut gw, '${key}.norm1', &r.norm1, stream)
	gsd_upload_unet_conv(mut gw, '${key}.conv1', &r.conv1, stream)
	gsd_upload_unet_linear(mut gw, '${key}.time_proj', &r.time_proj, stream)
	gsd_upload_unet_gn(mut gw, '${key}.norm2', &r.norm2, stream)
	gsd_upload_unet_conv(mut gw, '${key}.conv2', &r.conv2, stream)
	if r.has_shortcut {
		gsd_upload_unet_conv(mut gw, '${key}.conv_shortcut', &r.conv_shortcut, stream)
	}
}

fn gsd_upload_unet_tr(mut gw gpu_weights.GpuModelWeights, key string, tr &cpu_arch.SdUnetSpatialTransformerWeights, stream cuda.Stream) {
	gsd_upload_unet_gn(mut gw, '${key}.norm', &tr.norm, stream)
	gsd_upload_unet_conv(mut gw, '${key}.proj_in', &tr.proj_in, stream)
	for bi, blk in tr.blocks {
		bp := '${key}.transformer_blocks.${bi}'
		gsd_upload_unet_ln(mut gw, '${bp}.norm1', &blk.norm1, stream)
		gsd_upload_unet_linear(mut gw, '${bp}.attn1.to_q', &blk.attn1_q, stream)
		gsd_upload_unet_linear(mut gw, '${bp}.attn1.to_k', &blk.attn1_k, stream)
		gsd_upload_unet_linear(mut gw, '${bp}.attn1.to_v', &blk.attn1_v, stream)
		gsd_upload_unet_linear(mut gw, '${bp}.attn1.to_out', &blk.attn1_o, stream)
		gsd_upload_unet_ln(mut gw, '${bp}.norm2', &blk.norm2, stream)
		gsd_upload_unet_linear(mut gw, '${bp}.attn2.to_q', &blk.attn2_q, stream)
		gsd_upload_unet_linear(mut gw, '${bp}.attn2.to_k', &blk.attn2_k, stream)
		gsd_upload_unet_linear(mut gw, '${bp}.attn2.to_v', &blk.attn2_v, stream)
		gsd_upload_unet_linear(mut gw, '${bp}.attn2.to_out', &blk.attn2_o, stream)
		gsd_upload_unet_ln(mut gw, '${bp}.norm3', &blk.norm3, stream)
		gsd_upload_unet_linear(mut gw, '${bp}.ff.net.0', &blk.ff_proj1, stream)
		gsd_upload_unet_linear(mut gw, '${bp}.ff.net.2', &blk.ff_proj2, stream)
	}
	gsd_upload_unet_conv(mut gw, '${key}.proj_out', &tr.proj_out, stream)
}

fn gsd_upload_unet_model(mut gw gpu_weights.GpuModelWeights, w &cpu_arch.SdUnetWeights, use_micro bool, stream cuda.Stream) {
	gsd_upload_unet_linear(mut gw, 'time_mlp1', &w.time_mlp1, stream)
	gsd_upload_unet_linear(mut gw, 'time_mlp2', &w.time_mlp2, stream)
	if use_micro {
		gsd_upload_unet_linear(mut gw, 'add_linear1', &w.add_linear1, stream)
		gsd_upload_unet_linear(mut gw, 'add_linear2', &w.add_linear2, stream)
	}
	gsd_upload_unet_conv(mut gw, 'conv_in', &w.conv_in, stream)
	for li, blk in w.down_blocks {
		for ji, rn in blk.resnets {
			gsd_upload_unet_resnet(mut gw, 'down_blocks.${li}.resnets.${ji}', &rn, stream)
			if ji < blk.attentions.len {
				gsd_upload_unet_tr(mut gw, 'down_blocks.${li}.attentions.${ji}',
					&blk.attentions[ji], stream)
			}
		}
		if blk.has_downsample {
			gsd_upload_unet_conv(mut gw, 'down_blocks.${li}.downsample', &blk.downsample, stream)
		}
	}
	gsd_upload_unet_resnet(mut gw, 'mid_block.resnet1', &w.mid_block.resnet1, stream)
	if w.mid_block.has_attention {
		gsd_upload_unet_tr(mut gw, 'mid_block.attentions.0', &w.mid_block.attention, stream)
	}
	gsd_upload_unet_resnet(mut gw, 'mid_block.resnet2', &w.mid_block.resnet2, stream)
	for ui, blk in w.up_blocks {
		for ji, rn in blk.resnets {
			gsd_upload_unet_resnet(mut gw, 'up_blocks.${ui}.resnets.${ji}', &rn, stream)
			if ji < blk.attentions.len {
				gsd_upload_unet_tr(mut gw, 'up_blocks.${ui}.attentions.${ji}',
					&blk.attentions[ji], stream)
			}
		}
		if blk.has_upsample {
			gsd_upload_unet_conv(mut gw, 'up_blocks.${ui}.upsample', &blk.upsample, stream)
		}
	}
	gsd_upload_unet_gn(mut gw, 'norm_out', &w.norm_out, stream)
	gsd_upload_unet_conv(mut gw, 'conv_out', &w.conv_out, stream)
}

fn gsd_upload_classic_cn(mut gw gpu_weights.GpuModelWeights, cn &cpu_arch.ClassicControlNet, stream cuda.Stream) {
	for ci, c in cn.cond_embed_convs {
		gsd_upload_unet_conv(mut gw, 'cond_embed_convs.${ci}', &c, stream)
	}
	gsd_upload_unet_conv(mut gw, 'conv_in', &cn.conv_in, stream)
	for li, blk in cn.down_blocks {
		for ji, rn in blk.resnets {
			gsd_upload_unet_resnet(mut gw, 'down_blocks.${li}.resnets.${ji}', &rn, stream)
			if ji < blk.attentions.len {
				gsd_upload_unet_tr(mut gw, 'down_blocks.${li}.attentions.${ji}',
					&blk.attentions[ji], stream)
			}
		}
		if blk.has_downsample {
			gsd_upload_unet_conv(mut gw, 'down_blocks.${li}.downsample', &blk.downsample, stream)
		}
	}
	gsd_upload_unet_resnet(mut gw, 'mid_block.resnet1', &cn.mid_block.resnet1, stream)
	if cn.mid_block.has_attention {
		gsd_upload_unet_tr(mut gw, 'mid_block.attentions.0', &cn.mid_block.attention, stream)
	}
	gsd_upload_unet_resnet(mut gw, 'mid_block.resnet2', &cn.mid_block.resnet2, stream)
	for k, zc in cn.down_zero_convs {
		gsd_upload_unet_conv(mut gw, 'down_zero_convs.${k}', &zc, stream)
	}
	gsd_upload_unet_conv(mut gw, 'mid_zero_conv', &cn.mid_zero_conv, stream)
}

// Scope: Oracle parity for SDXL, SD1.5, Classic Multi-ControlNet (2 stacked units), and LoRA.
// Targets: gpu_unet_sd_forward & gpu_controlnet_sd_forward vs unet_sd.v CPU reference.
// Invariants: rel_l2 < 0.02, bounded max_abs, fail-fast on missing CN weights, zero NaN/Inf.
fn test_oracle_parity_sdxl_sd15_and_classic_multi_controlnet() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	gsd_warmup_cuda()
	stream := cuda.stream_create_non_blocking()
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	defer {
		cuda.free_device(d_nf)
		cuda.stream_destroy(stream)
	}

	// --- SDXL + Classic Multi-ControlNet + LoRA ---
	sdxl_cfg := cpu_arch.SdUnetConfig{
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
	sdxl_w := gsd_build_unet_weights(sdxl_cfg, 3001)
	cn1 := cpu_arch.init_classic_controlnet_deterministic(&sdxl_cfg, 'cn_canny', 4001, [2], 0.2) or {
		panic(err)
	}
	cn2 := cpu_arch.init_classic_controlnet_deterministic(&sdxl_cfg, 'cn_depth', 4501, [2], 0.15) or {
		panic(err)
	}
	lora_key := 'mid_block.attentions.0.transformer_blocks.0.attn2.to_q'
	la := gsd_rand(5101, 2 * 8, 0.2)
	lb := gsd_rand(5102, 8 * 2, 0.2)
	sdxl_pipe := cpu_arch.SdUnetPipeline{
		cfg:           sdxl_cfg
		weights:       sdxl_w
		lora_adapters: [
			cpu_arch.SdUnetLoraAdapter{
				name:   'style'
				layers: {
					lora_key: core.RuntimeLoraLayer{
						a_weights: la
						b_weights: lb
						rank:      2
						in_dim:    8
						out_dim:   8
						scale:     1.0
					}
				}
			},
		]
		controlnets:   [cn1, cn2]
	}
	lat := gsd_rand(6001, 4 * 4 * 4, 0.4)
	ctx := gsd_rand(6002, 3 * 8, 0.4)
	pooled := gsd_rand(6003, 8, 0.4)
	hint1 := gsd_rand(6004, 3 * 8 * 8, 0.3)
	hint2 := gsd_rand(6005, 3 * 8 * 8, 0.3)
	micro := cpu_arch.SdxlMicroCond{
		orig_h:   512.0
		orig_w:   512.0
		target_h: 512.0
		target_w: 512.0
	}
	cn_u1 := core.ControlNetUnit{
		model:          'cn_canny'
		image_b64:      'inline'
		weight:         0.8
		guidance_start: 0.0
		guidance_end:   1.0
		control_mode:   .control_priority
	}
	cn_u2 := core.ControlNetUnit{
		model:          'cn_depth'
		image_b64:      'inline'
		weight:         0.5
		guidance_start: 0.0
		guidance_end:   1.0
		control_mode:   .prompt_priority
	}

	mut g_sdxl := gpu_weights.GpuModelWeights{
		arch: .sdxl
	}
	mut g_cn1 := gpu_weights.GpuModelWeights{
		arch: .sdxl
	}
	mut g_cn2 := gpu_weights.GpuModelWeights{
		arch: .sdxl
	}
	gsd_upload_unet_model(mut g_sdxl, &sdxl_w, true, stream)
	gsd_upload_classic_cn(mut g_cn1, &cn1, stream)
	gsd_upload_classic_cn(mut g_cn2, &cn2, stream)
	defer {
		gpu_weights.free_gpu_weights(mut g_sdxl)
		gpu_weights.free_gpu_weights(mut g_cn1)
		gpu_weights.free_gpu_weights(mut g_cn2)
	}
	d_lat := gsd_upload_bf16_buf(lat, stream)
	d_ctx := gsd_upload_bf16_buf(ctx, stream)
	d_pool := gsd_upload_bf16_buf(pooled, stream)
	d_h1 := gsd_upload_bf16_buf(hint1, stream)
	d_h2 := gsd_upload_bf16_buf(hint2, stream)
	d_out := cuda.malloc_device(u64(lat.len) * 2) or { panic(err) }
	gl, gl_ptrs := gsd_make_gpu_lora(la, lb, 8, 8, 2, 0.75, stream)
	defer {
		gsd_free_ptrs([d_lat, d_ctx, d_pool, d_h1, d_h2, d_out])
		gsd_free_ptrs(gl_ptrs)
	}

	mut unet_scope := gpu_weights.GpuBufScope{}
	defer { unet_scope.free_all() }
	ref_sdxl := cpu_arch.sd_unet_forward(&sdxl_pipe, lat, 4, 4, 0.7, ctx, 3, pooled, micro, [],
		[], [][]f32{}, 8, 8, 0.5) or { panic(err) }
	gpu_sd_flux.gpu_unet_sd_forward_with_scope(&sdxl_cfg, mut g_sdxl, mut unet_scope, &gpu_sd_flux.GpuSdUnetForwardParams{
		d_latent:    d_lat
		width:       4
		height:      4
		sigma:       0.7
		d_context:   d_ctx
		ctx_len:     3
		d_pooled:    d_pool
		micro_cond:  micro
		d_out_eps:   d_out
		step_frac:   0.5
		d_nonfinite: unsafe { &int(d_nf) }
	}, stream) or { panic(err) }
	gsd_assert_parity(gsd_download_bf16_buf(d_out, lat.len, stream), ref_sdxl, 0.02,
		0.05, 'sdxl_base')

	ref_mcn := cpu_arch.sd_unet_forward(&sdxl_pipe, lat, 4, 4, 0.7, ctx, 3, pooled, micro, [
		core.LoraUnit{
			name:   'style'
			weight: 0.75
		},
	], [cn_u1, cn_u2], [hint1, hint2], 8, 8, 0.5) or { panic(err) }
	gpu_sd_flux.gpu_unet_sd_forward_with_scope(&sdxl_cfg, mut g_sdxl, mut unet_scope, &gpu_sd_flux.GpuSdUnetForwardParams{
		d_latent:      d_lat
		width:         4
		height:        4
		sigma:         0.7
		d_context:     d_ctx
		ctx_len:       3
		d_pooled:      d_pool
		micro_cond:    micro
		d_out_eps:     d_out
		step_frac:     0.5
		loras_by_key:  {
			lora_key: [gl]
		}
		control_units: [cn_u1, cn_u2]
		control_hints: [d_h1, d_h2]
		hint_h:        8
		hint_w:        8
		controlnets:   [
			gpu_sd_flux.GpuClassicControlNet{
				name:         'cn_canny'
				hint_strides: [2]
				weights:      &g_cn1
			},
			gpu_sd_flux.GpuClassicControlNet{
				name:         'cn_depth'
				hint_strides: [2]
				weights:      &g_cn2
			},
		]
		d_nonfinite:   unsafe { &int(d_nf) }
	}, stream) or { panic(err) }
	gsd_assert_parity(gsd_download_bf16_buf(d_out, lat.len, stream), ref_mcn, 0.02, 0.05,
		'sdxl_multi_controlnet_lora')

	// --- SD1.5 ---
	sd15_cfg := cpu_arch.SdUnetConfig{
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
	sd15_w := gsd_build_unet_weights(sd15_cfg, 7001)
	sd15_pipe := cpu_arch.SdUnetPipeline{
		cfg:     sd15_cfg
		weights: sd15_w
	}
	mut g_sd15 := gpu_weights.GpuModelWeights{
		arch: .sd15
	}
	gsd_upload_unet_model(mut g_sd15, &sd15_w, false, stream)
	defer {
		gpu_weights.free_gpu_weights(mut g_sd15)
	}
	ref_sd15 := cpu_arch.sd_unet_forward(&sd15_pipe, lat, 4, 4, 0.7, ctx, 3, []f32{}, cpu_arch.SdxlMicroCond{},
		[], [], [][]f32{}, 8, 8, 0.5) or { panic(err) }
	gpu_sd_flux.gpu_unet_sd_forward_with_scope(&sd15_cfg, mut g_sd15, mut unet_scope, &gpu_sd_flux.GpuSdUnetForwardParams{
		d_latent:    d_lat
		width:       4
		height:      4
		sigma:       0.7
		d_context:   d_ctx
		ctx_len:     3
		d_out_eps:   d_out
		step_frac:   0.5
		d_nonfinite: unsafe { &int(d_nf) }
	}, stream) or { panic(err) }
	gsd_assert_parity(gsd_download_bf16_buf(d_out, lat.len, stream), ref_sd15, 0.02,
		0.05, 'sd15_base')
}

// Scope: Oracle parity for CLIP-L (QuickGELU), CLIP-G (GELU+proj), and T5-XXL + TI splice.
// Targets: gpu_clip_encode_prompt & gpu_t5_encode_prompt vs CPU ClipTextEncoder / T5TextEncoder.
// Invariants: rel_l2 < 0.02, bounded max_abs, zero NaN/Inf, returned device buffers freed cleanly.
fn test_oracle_parity_text_encoder_clip_t5_and_ti() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	gsd_warmup_cuda()
	stream := cuda.stream_create_non_blocking()
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	defer {
		cuda.free_device(d_nf)
		cuda.stream_destroy(stream)
	}

	// CLIP-L (QuickGELU) + CLIP-G (GELU + text_projection)
	for is_g in [false, true] {
		h := 16
		inter := 32
		vocab := 16
		max_pos := 8
		cfg := cpu_arch_te.ClipEncoderConfig{
			variant:                 if is_g { 'clip_g' } else { 'clip_l' }
			hidden_size:             h
			num_layers:              2
			num_heads:               2
			head_dim:                8
			intermediate_size:       inter
			max_position_embeddings: max_pos
			vocab_size:              vocab
			layer_norm_eps:          1e-5
			quick_gelu:              !is_g
			has_projection:          is_g
			projection_dim:          h
			bos_token_id:            1
			eos_token_id:            2
			pad_token_id:            2
		}
		tok_emb := gsd_rand(101, vocab * h, 0.25)
		pos_emb := gsd_rand(102, max_pos * h, 0.1)
		mut layers := []cpu_arch_te.ClipLayerWeights{cap: 2}
		mut gw := gpu_weights.GpuModelWeights{
			arch: .sdxl
		}
		gsd_upload_bf16_vec(mut gw, 'text_model.embeddings.token_embedding.weight', tok_emb,
			[i64(vocab), i64(h)], stream)
		gsd_upload_bf16_vec(mut gw, 'text_model.embeddings.position_embedding.weight', pos_emb,
			[i64(max_pos), i64(h)], stream)
		for li in 0 .. 2 {
			sd := u64(200 + li * 50)
			lw := cpu_arch_te.ClipLayerWeights{
				ln1_w: gsd_ones(h)
				ln1_b: gsd_zeros(h)
				q_w:   gsd_rand(sd + 1, h * h, 0.2)
				q_b:   gsd_rand(sd + 2, h, 0.05)
				k_w:   gsd_rand(sd + 3, h * h, 0.2)
				k_b:   gsd_rand(sd + 4, h, 0.05)
				v_w:   gsd_rand(sd + 5, h * h, 0.2)
				v_b:   gsd_rand(sd + 6, h, 0.05)
				o_w:   gsd_rand(sd + 7, h * h, 0.2)
				o_b:   gsd_rand(sd + 8, h, 0.05)
				ln2_w: gsd_ones(h)
				ln2_b: gsd_zeros(h)
				fc1_w: gsd_rand(sd + 9, inter * h, 0.2)
				fc1_b: gsd_rand(sd + 10, inter, 0.05)
				fc2_w: gsd_rand(sd + 11, h * inter, 0.2)
				fc2_b: gsd_rand(sd + 12, h, 0.05)
			}
			layers << lw
			lp := 'text_model.encoder.layers.${li}'
			gsd_upload_bf16_vec(mut gw, '${lp}.layer_norm1.weight', lw.ln1_w, [i64(h)], stream)
			gsd_upload_bf16_vec(mut gw, '${lp}.layer_norm1.bias', lw.ln1_b, [i64(h)], stream)
			gsd_upload_bf16_vec(mut gw, '${lp}.self_attn.q_proj.weight', lw.q_w, [
				i64(h),
				i64(h),
			], stream)
			gsd_upload_bf16_vec(mut gw, '${lp}.self_attn.q_proj.bias', lw.q_b, [i64(h)], stream)
			gsd_upload_bf16_vec(mut gw, '${lp}.self_attn.k_proj.weight', lw.k_w, [
				i64(h),
				i64(h),
			], stream)
			gsd_upload_bf16_vec(mut gw, '${lp}.self_attn.k_proj.bias', lw.k_b, [i64(h)], stream)
			gsd_upload_bf16_vec(mut gw, '${lp}.self_attn.v_proj.weight', lw.v_w, [
				i64(h),
				i64(h),
			], stream)
			gsd_upload_bf16_vec(mut gw, '${lp}.self_attn.v_proj.bias', lw.v_b, [i64(h)], stream)
			gsd_upload_bf16_vec(mut gw, '${lp}.self_attn.out_proj.weight', lw.o_w, [
				i64(h),
				i64(h),
			], stream)
			gsd_upload_bf16_vec(mut gw, '${lp}.self_attn.out_proj.bias', lw.o_b, [i64(h)], stream)
			gsd_upload_bf16_vec(mut gw, '${lp}.layer_norm2.weight', lw.ln2_w, [i64(h)], stream)
			gsd_upload_bf16_vec(mut gw, '${lp}.layer_norm2.bias', lw.ln2_b, [i64(h)], stream)
			gsd_upload_bf16_vec(mut gw, '${lp}.mlp.fc1.weight', lw.fc1_w, [i64(inter), i64(h)], stream)
			gsd_upload_bf16_vec(mut gw, '${lp}.mlp.fc1.bias', lw.fc1_b, [i64(inter)], stream)
			gsd_upload_bf16_vec(mut gw, '${lp}.mlp.fc2.weight', lw.fc2_w, [i64(h), i64(inter)], stream)
			gsd_upload_bf16_vec(mut gw, '${lp}.mlp.fc2.bias', lw.fc2_b, [i64(h)], stream)
		}
		fln_w := gsd_ones(h)
		fln_b := gsd_zeros(h)
		proj_w := if is_g { gsd_rand(399, h * h, 0.25) } else { []f32{} }
		gsd_upload_bf16_vec(mut gw, 'text_model.final_layer_norm.weight', fln_w, [i64(h)], stream)
		gsd_upload_bf16_vec(mut gw, 'text_model.final_layer_norm.bias', fln_b, [i64(h)], stream)
		if is_g {
			gsd_upload_bf16_vec(mut gw, 'text_projection.weight', proj_w, [i64(h), i64(h)], stream)
		}
		enc := cpu_arch_te.new_clip_encoder(&cfg, cpu_arch_te.ClipTextWeights{
			token_emb:   tok_emb
			pos_emb:     pos_emb
			layers:      layers
			final_ln_w:  fln_w
			final_ln_b:  fln_b
			text_proj_w: proj_w
		}) or { panic(err) }
		patch := core.PromptEmbeddingPatch{
			hidden_dim: h
			slices:     [
				core.EmbeddingPatchSlice{
					token_pos:  1
					trigger:    'ti_tok'
					weight:     1.0
					vectors:    gsd_rand(501, h, 0.3)
					num_tokens: 1
					hidden_dim: h
				},
			]
		}
		ids_u32 := [u32(1), 4, 7, 2]
		ids_int := [1, 4, 7, 2]
		ref := enc.forward_ids(ids_u32, &patch) or { panic(err) }
		gh, gp := gpu_sd_flux.gpu_clip_encode_prompt_ext(mut gw, &cfg, ids_int, &patch, '', 0, false, true,
			unsafe { &int(d_nf) }, stream) or { panic(err) }
		gsd_assert_parity(gsd_download_bf16_buf(gh.dev_ptr, ref.hidden_states.len, stream),
			ref.hidden_states, 0.02, 0.05, '${cfg.variant}_hidden')
		gsd_assert_parity(gsd_download_bf16_buf(gp.dev_ptr, ref.pooled_output.len, stream),
			ref.pooled_output, 0.02, 0.05, '${cfg.variant}_pooled')

		// Verify gpu_clip_encode_prompt_ext: nil guards, clip_skip=0 parity, and penultimate capture.
		mut nil_cfg_err := false
		if _, _ := gpu_sd_flux.gpu_clip_encode_prompt_ext(mut gw, unsafe { nil }, ids_int, &patch, '', 0,
			false, true, unsafe { &int(d_nf) }, stream)
		{
			assert false, 'nil cfg must fail'
		} else {
			nil_cfg_err = true
		}
		assert nil_cfg_err
		mut nil_nf_err := false
		if _, _ := gpu_sd_flux.gpu_clip_encode_prompt_ext(mut gw, &cfg, ids_int, &patch, '', 0, false, true,
			unsafe { nil }, stream)
		{
			assert false, 'nil d_nonfinite must fail'
		} else {
			nil_nf_err = true
		}
		assert nil_nf_err

		gh_ext0, gp_ext0 := gpu_sd_flux.gpu_clip_encode_prompt_ext(mut gw, &cfg, ids_int, &patch, '', 0,
			false, true, unsafe { &int(d_nf) }, stream) or { panic(err) }
		gsd_assert_parity(gsd_download_bf16_buf(gh_ext0.dev_ptr, ref.hidden_states.len, stream),
			ref.hidden_states, 0.02, 0.05, '${cfg.variant}_ext0_hidden')
		gsd_assert_parity(gsd_download_bf16_buf(gp_ext0.dev_ptr, ref.pooled_output.len, stream),
			ref.pooled_output, 0.02, 0.05, '${cfg.variant}_ext0_pooled')
		cuda.free_device(gh_ext0.dev_ptr)
		cuda.free_device(gp_ext0.dev_ptr)

		gh_pen, gp_pen := gpu_sd_flux.gpu_clip_encode_prompt_ext(mut gw, &cfg, ids_int, &patch, '', 1,
			true, true, unsafe { &int(d_nf) }, stream) or { panic(err) }
		pen_h := gsd_download_bf16_buf(gh_pen.dev_ptr, ref.hidden_states.len, stream)
		fin_h := gsd_download_bf16_buf(gh.dev_ptr, ref.hidden_states.len, stream)
		mut pen_diff := 0.0
		for pi in 0 .. pen_h.len {
			assert core.is_finite_f32(pen_h[pi])
			d := math.abs(f64(pen_h[pi]) - f64(fin_h[pi]))
			if d > pen_diff {
				pen_diff = d
			}
		}
		assert pen_diff > 1e-4, '${cfg.variant}_penultimate hidden must differ from final-LN output'
		gsd_assert_parity(gsd_download_bf16_buf(gp_pen.dev_ptr, ref.pooled_output.len, stream),
			ref.pooled_output, 0.02, 0.05, '${cfg.variant}_pen_pooled')
		cuda.free_device(gh_pen.dev_ptr)
		cuda.free_device(gp_pen.dev_ptr)

		// Regression: need_pooled=false with penultimate capture skips pooled output and matches hidden states.
		gh_np, gp_np := gpu_sd_flux.gpu_clip_encode_prompt_ext(mut gw, &cfg, ids_int, &patch, '', 1,
			true, false, unsafe { &int(d_nf) }, stream) or { panic(err) }
		assert gp_np.dev_ptr == unsafe { nil }, '${cfg.variant}_need_pooled_false must return nil pooled buffer'
		gsd_assert_parity(gsd_download_bf16_buf(gh_np.dev_ptr, ref.hidden_states.len, stream),
			pen_h, 1e-6, 1e-6, '${cfg.variant}_need_pooled_false_hidden')
		cuda.free_device(gh_np.dev_ptr)

		// Regression: clip_skip=2 with use_penultimate=false (SD1.5) MUST apply final_layer_norm
		// to hidden_states[-2], while use_penultimate=true (SDXL/SD3.5) keeps raw unnormed states.
		gh_cs2_raw, gp_cs2_raw := gpu_sd_flux.gpu_clip_encode_prompt_ext(mut gw, &cfg, ids_int, &patch, '',
			2, true, true, unsafe { &int(d_nf) }, stream) or { panic(err) }
		gh_cs2_norm, gp_cs2_norm := gpu_sd_flux.gpu_clip_encode_prompt_ext(mut gw, &cfg, ids_int, &patch, '',
			2, false, true, unsafe { &int(d_nf) }, stream) or { panic(err) }
		cs2_raw_h := gsd_download_bf16_buf(gh_cs2_raw.dev_ptr, ref.hidden_states.len, stream)
		cs2_norm_h := gsd_download_bf16_buf(gh_cs2_norm.dev_ptr, ref.hidden_states.len, stream)
		mut cs2_expected := []f32{len: cs2_raw_h.len}
		cs2_rows := cs2_raw_h.len / h
		for r in 0 .. cs2_rows {
			off := r * h
			mut mean := 0.0
			for c in 0 .. h {
				mean += f64(cs2_raw_h[off + c])
			}
			mean /= f64(h)
			mut vr := 0.0
			for c in 0 .. h {
				d := f64(cs2_raw_h[off + c]) - mean
				vr += d * d
			}
			inv := 1.0 / math.sqrt(vr / f64(h) + f64(cfg.layer_norm_eps))
			for c in 0 .. h {
				cs2_expected[off + c] = f32((f64(cs2_raw_h[off + c]) - mean) * inv * f64(fln_w[c]) +
					f64(fln_b[c]))
			}
		}
		gsd_assert_parity(cs2_norm_h, cs2_expected, 0.02, 0.05, '${cfg.variant}_cs2_norm_vs_fln_oracle')
		gsd_assert_parity(gsd_download_bf16_buf(gp_cs2_norm.dev_ptr, ref.pooled_output.len, stream),
			ref.pooled_output, 0.02, 0.05, '${cfg.variant}_cs2_norm_pooled')
		gsd_assert_parity(gsd_download_bf16_buf(gp_cs2_raw.dev_ptr, ref.pooled_output.len, stream),
			ref.pooled_output, 0.02, 0.05, '${cfg.variant}_cs2_raw_pooled')
		mut cs2_raw_vs_norm := 0.0
		mut cs2_vs_fin := 0.0
		for pi in 0 .. cs2_norm_h.len {
			d1 := math.abs(f64(cs2_raw_h[pi]) - f64(cs2_norm_h[pi]))
			d2 := math.abs(f64(cs2_norm_h[pi]) - f64(fin_h[pi]))
			if d1 > cs2_raw_vs_norm {
				cs2_raw_vs_norm = d1
			}
			if d2 > cs2_vs_fin {
				cs2_vs_fin = d2
			}
		}
		assert cs2_raw_vs_norm > 1e-3, '${cfg.variant}_cs2: use_penultimate=true must skip final_layer_norm (diff=${cs2_raw_vs_norm})'
		assert cs2_vs_fin > 1e-3, '${cfg.variant}_cs2: clip_skip=2 must differ from final layer output (diff=${cs2_vs_fin})'
		cuda.free_device(gh_cs2_raw.dev_ptr)
		cuda.free_device(gp_cs2_raw.dev_ptr)
		cuda.free_device(gh_cs2_norm.dev_ptr)
		cuda.free_device(gp_cs2_norm.dev_ptr)

		cuda.free_device(gh.dev_ptr)
		cuda.free_device(gp.dev_ptr)
		gpu_weights.free_gpu_weights(mut gw)
	}

	// T5-XXL (bidirectional + relative pos bias + GeGLU)
	th := 16
	tinter := 32
	tvocab := 16
	tcfg := cpu_arch_te.T5EncoderConfig{
		variant:               't5_tiny'
		hidden_size:           th
		num_layers:            2
		num_heads:             2
		head_dim:              8
		intermediate_size:     tinter
		max_length:            16
		vocab_size:            tvocab
		rms_eps:               1e-6
		rel_bias_num_buckets:  8
		rel_bias_max_distance: 16
		eos_token_id:          1
		pad_token_id:          0
	}
	t_emb := gsd_rand(801, tvocab * th, 0.25)
	t_rel := gsd_rand(802, tcfg.rel_bias_num_buckets * tcfg.num_heads, 0.1)
	mut tlayers := []cpu_arch_te.T5LayerWeights{cap: 2}
	mut tgw := gpu_weights.GpuModelWeights{
		arch: .flux1
	}
	gsd_upload_bf16_vec(mut tgw, 'shared.weight', t_emb, [i64(tvocab), i64(th)], stream)
	gsd_upload_bf16_vec(mut tgw, 'encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight',
		t_rel, [i64(tcfg.rel_bias_num_buckets), i64(tcfg.num_heads)], stream)
	for li in 0 .. 2 {
		sd := u64(900 + li * 40)
		lw := cpu_arch_te.T5LayerWeights{
			ln1_w:  gsd_ones(th)
			q_w:    gsd_rand(sd + 1, th * th, 0.2)
			k_w:    gsd_rand(sd + 2, th * th, 0.2)
			v_w:    gsd_rand(sd + 3, th * th, 0.2)
			o_w:    gsd_rand(sd + 4, th * th, 0.2)
			ln2_w:  gsd_ones(th)
			wi_0_w: gsd_rand(sd + 5, tinter * th, 0.2)
			wi_1_w: gsd_rand(sd + 6, tinter * th, 0.2)
			wo_w:   gsd_rand(sd + 7, th * tinter, 0.2)
		}
		tlayers << lw
		bp := 'encoder.block.${li}'
		gsd_upload_bf16_vec(mut tgw, '${bp}.layer.0.layer_norm.weight', lw.ln1_w, [i64(th)], stream)
		gsd_upload_bf16_vec(mut tgw, '${bp}.layer.0.SelfAttention.q.weight', lw.q_w, [
			i64(th),
			i64(th),
		], stream)
		gsd_upload_bf16_vec(mut tgw, '${bp}.layer.0.SelfAttention.k.weight', lw.k_w, [
			i64(th),
			i64(th),
		], stream)
		gsd_upload_bf16_vec(mut tgw, '${bp}.layer.0.SelfAttention.v.weight', lw.v_w, [
			i64(th),
			i64(th),
		], stream)
		gsd_upload_bf16_vec(mut tgw, '${bp}.layer.0.SelfAttention.o.weight', lw.o_w, [
			i64(th),
			i64(th),
		], stream)
		gsd_upload_bf16_vec(mut tgw, '${bp}.layer.1.layer_norm.weight', lw.ln2_w, [i64(th)], stream)
		gsd_upload_bf16_vec(mut tgw, '${bp}.layer.1.DenseReluDense.wi_0.weight', lw.wi_0_w, [
			i64(tinter),
			i64(th),
		], stream)
		gsd_upload_bf16_vec(mut tgw, '${bp}.layer.1.DenseReluDense.wi_1.weight', lw.wi_1_w, [
			i64(tinter),
			i64(th),
		], stream)
		gsd_upload_bf16_vec(mut tgw, '${bp}.layer.1.DenseReluDense.wo.weight', lw.wo_w, [
			i64(th),
			i64(tinter),
		], stream)
	}
	t_fln := gsd_ones(th)
	gsd_upload_bf16_vec(mut tgw, 'encoder.final_layer_norm.weight', t_fln, [i64(th)], stream)
	defer {
		gpu_weights.free_gpu_weights(mut tgw)
	}
	t_enc := cpu_arch_te.new_t5_encoder(&tcfg, cpu_arch_te.T5TextWeights{
		token_emb:  t_emb
		rel_bias:   t_rel
		layers:     tlayers
		final_ln_w: t_fln
	}) or { panic(err) }
	t_ref := t_enc.forward_ids([u32(3), 5, 7, 1], unsafe { &core.PromptEmbeddingPatch(nil) }) or {
		panic(err)
	}
	t_gpu := gpu_sd_flux.gpu_t5_encode_prompt(mut tgw, &tcfg, [3, 5, 7, 1], unsafe { &core.PromptEmbeddingPatch(nil) },
		'', unsafe { &int(d_nf) }, stream) or { panic(err) }
	defer {
		cuda.free_device(t_gpu.dev_ptr)
	}
	gsd_assert_parity(gsd_download_bf16_buf(t_gpu.dev_ptr, t_ref.hidden_states.len, stream),
		t_ref.hidden_states, 0.02, 0.05, 't5_xxl')
}

fn gsd_upload_vae_res(mut gw gpu_weights.GpuModelWeights, p string, r &cpu_arch.VaeResnetWeights, stream cuda.Stream) {
	gsd_upload_bf16_vec(mut gw, '${p}.norm1.weight', r.norm1_w, [i64(r.in_ch)], stream)
	gsd_upload_bf16_vec(mut gw, '${p}.norm1.bias', r.norm1_b, [i64(r.in_ch)], stream)
	gsd_upload_bf16_vec(mut gw, '${p}.conv1.weight', r.conv1_w, [i64(r.out_ch), i64(r.in_ch), 3,
		3], stream)
	gsd_upload_bf16_vec(mut gw, '${p}.conv1.bias', r.conv1_b, [i64(r.out_ch)], stream)
	gsd_upload_bf16_vec(mut gw, '${p}.norm2.weight', r.norm2_w, [i64(r.out_ch)], stream)
	gsd_upload_bf16_vec(mut gw, '${p}.norm2.bias', r.norm2_b, [i64(r.out_ch)], stream)
	gsd_upload_bf16_vec(mut gw, '${p}.conv2.weight', r.conv2_w, [i64(r.out_ch), i64(r.out_ch),
		3, 3], stream)
	gsd_upload_bf16_vec(mut gw, '${p}.conv2.bias', r.conv2_b, [i64(r.out_ch)], stream)
	if r.in_ch != r.out_ch {
		gsd_upload_bf16_vec(mut gw, '${p}.conv_shortcut.weight', r.shortcut_w, [
			i64(r.out_ch),
			i64(r.in_ch),
			1,
			1,
		], stream)
		gsd_upload_bf16_vec(mut gw, '${p}.conv_shortcut.bias', r.shortcut_b, [i64(r.out_ch)], stream)
	}
}

fn gsd_upload_vae_attn(mut gw gpu_weights.GpuModelWeights, p string, a &cpu_arch.VaeMidAttnWeights, stream cuda.Stream) {
	c := a.channels
	gsd_upload_bf16_vec(mut gw, '${p}.group_norm.weight', a.norm_w, [i64(c)], stream)
	gsd_upload_bf16_vec(mut gw, '${p}.group_norm.bias', a.norm_b, [i64(c)], stream)
	gsd_upload_bf16_vec(mut gw, '${p}.to_q.weight', a.q_w, [i64(c), i64(c), 1, 1], stream)
	gsd_upload_bf16_vec(mut gw, '${p}.to_q.bias', a.q_b, [i64(c)], stream)
	gsd_upload_bf16_vec(mut gw, '${p}.to_k.weight', a.k_w, [i64(c), i64(c), 1, 1], stream)
	gsd_upload_bf16_vec(mut gw, '${p}.to_k.bias', a.k_b, [i64(c)], stream)
	gsd_upload_bf16_vec(mut gw, '${p}.to_v.weight', a.v_w, [i64(c), i64(c), 1, 1], stream)
	gsd_upload_bf16_vec(mut gw, '${p}.to_v.bias', a.v_b, [i64(c)], stream)
	gsd_upload_bf16_vec(mut gw, '${p}.to_out.0.weight', a.proj_w, [i64(c), i64(c), 1, 1], stream)
	gsd_upload_bf16_vec(mut gw, '${p}.to_out.0.bias', a.proj_b, [i64(c)], stream)
}

fn gsd_make_vae_res(seed u64, cin int, cout int) cpu_arch.VaeResnetWeights {
	return cpu_arch.VaeResnetWeights{
		in_ch:      cin
		out_ch:     cout
		norm1_w:    gsd_ones(cin)
		norm1_b:    gsd_zeros(cin)
		conv1_w:    gsd_rand(seed + 1, cout * cin * 9, 0.2)
		conv1_b:    gsd_rand(seed + 2, cout, 0.05)
		norm2_w:    gsd_ones(cout)
		norm2_b:    gsd_zeros(cout)
		conv2_w:    gsd_rand(seed + 3, cout * cout * 9, 0.2)
		conv2_b:    gsd_rand(seed + 4, cout, 0.05)
		shortcut_w: if cin != cout { gsd_rand(seed + 5, cout * cin, 0.25) } else { []f32{} }
		shortcut_b: if cin != cout { gsd_rand(seed + 6, cout, 0.05) } else { []f32{} }
	}
}

fn gsd_make_vae_attn(seed u64, c int) cpu_arch.VaeMidAttnWeights {
	return cpu_arch.VaeMidAttnWeights{
		channels: c
		norm_w:   gsd_ones(c)
		norm_b:   gsd_zeros(c)
		q_w:      gsd_rand(seed + 1, c * c, 0.2)
		q_b:      gsd_rand(seed + 2, c, 0.05)
		k_w:      gsd_rand(seed + 3, c * c, 0.2)
		k_b:      gsd_rand(seed + 4, c, 0.05)
		v_w:      gsd_rand(seed + 5, c * c, 0.2)
		v_b:      gsd_rand(seed + 6, c, 0.05)
		proj_w:   gsd_rand(seed + 7, c * c, 0.2)
		proj_b:   gsd_rand(seed + 8, c, 0.05)
	}
}

// Scope: Oracle parity for AutoencoderKL 4-ch and 16-ch full encode and decode.
// Targets: gpu_vae_kl_encode & gpu_vae_kl_decode vs vae_kl.v CPU AutoencoderKL.
// Invariants: rel_l2 < 0.02, bounded max_abs, zero NaN/Inf across both 4-ch and 16-ch.
fn test_oracle_parity_vae_kl_4ch_and_16ch() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	gsd_warmup_cuda()
	stream := cuda.stream_create_non_blocking()
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	defer {
		cuda.free_device(d_nf)
		cuda.stream_destroy(stream)
	}
	for zc in [4, 16] {
		cfg := cpu_arch.VaeKlConfig{
			variant:            'vae_${zc}ch'
			in_channels:        3
			out_channels:       3
			z_channels:         zc
			block_out_channels: [4, 8]
			layers_per_block:   1
			norm_num_groups:    2
			norm_eps:           1e-6
			scaling_factor:     if zc == 4 { f32(0.18215) } else { f32(0.3611) }
			shift_factor:       if zc == 4 { f32(0.0) } else { f32(0.1159) }
			spatial_downsample: 2
			sample_tile_size:   64
			tile_overlap:       8
		}
		vw := cpu_arch.VaeKlWeights{
			enc_conv_in_w:  gsd_rand(11, 4 * 3 * 9, 0.2)
			enc_conv_in_b:  gsd_rand(12, 4, 0.05)
			down_blocks:    [
				cpu_arch.VaeDownBlockWeights{
					resnets:        [gsd_make_vae_res(20, 4, 4)]
					has_downsample: true
					down_w:         gsd_rand(29, 4 * 4 * 9, 0.2)
					down_b:         gsd_rand(30, 4, 0.05)
				},
				cpu_arch.VaeDownBlockWeights{
					resnets:        [gsd_make_vae_res(40, 4, 8)]
					has_downsample: false
				},
			]
			enc_mid_res1:   gsd_make_vae_res(60, 8, 8)
			enc_mid_attn:   gsd_make_vae_attn(70, 8)
			enc_mid_res2:   gsd_make_vae_res(80, 8, 8)
			enc_norm_out_w: gsd_ones(8)
			enc_norm_out_b: gsd_zeros(8)
			enc_conv_out_w: gsd_rand(91, 2 * zc * 8 * 9, 0.2)
			enc_conv_out_b: gsd_rand(92, 2 * zc, 0.05)
			dec_conv_in_w:  gsd_rand(101, 8 * zc * 9, 0.2)
			dec_conv_in_b:  gsd_rand(102, 8, 0.05)
			dec_mid_res1:   gsd_make_vae_res(110, 8, 8)
			dec_mid_attn:   gsd_make_vae_attn(120, 8)
			dec_mid_res2:   gsd_make_vae_res(130, 8, 8)
			up_blocks:      [
				cpu_arch.VaeUpBlockWeights{
					resnets:      [gsd_make_vae_res(140, 8, 8)]
					has_upsample: true
					up_w:         gsd_rand(149, 8 * 8 * 9, 0.2)
					up_b:         gsd_rand(150, 8, 0.05)
				},
				cpu_arch.VaeUpBlockWeights{
					resnets:      [gsd_make_vae_res(160, 8, 4)]
					has_upsample: false
				},
			]
			dec_norm_out_w: gsd_ones(4)
			dec_norm_out_b: gsd_zeros(4)
			dec_conv_out_w: gsd_rand(171, 3 * 4 * 9, 0.2)
			dec_conv_out_b: gsd_rand(172, 3, 0.05)
		}
		mut gw := gpu_weights.GpuModelWeights{
			arch: if zc == 4 { core.DiffusionArch.sd15 } else { core.DiffusionArch.flux1 }
		}
		gsd_upload_bf16_vec(mut gw, 'encoder.conv_in.weight', vw.enc_conv_in_w, [
			i64(4),
			3,
			3,
			3,
		], stream)
		gsd_upload_bf16_vec(mut gw, 'encoder.conv_in.bias', vw.enc_conv_in_b, [i64(4)], stream)
		gsd_upload_vae_res(mut gw, 'encoder.down_blocks.0.resnets.0', &vw.down_blocks[0].resnets[0], stream)
		gsd_upload_bf16_vec(mut gw, 'encoder.down_blocks.0.downsamplers.0.conv.weight', vw.down_blocks[0].down_w, [
			i64(4),
			4,
			3,
			3,
		], stream)
		gsd_upload_bf16_vec(mut gw, 'encoder.down_blocks.0.downsamplers.0.conv.bias', vw.down_blocks[0].down_b, [i64(4)], stream)
		gsd_upload_vae_res(mut gw, 'encoder.down_blocks.1.resnets.0', &vw.down_blocks[1].resnets[0], stream)
		gsd_upload_vae_res(mut gw, 'encoder.mid_block.resnets.0', &vw.enc_mid_res1, stream)
		gsd_upload_vae_attn(mut gw, 'encoder.mid_block.attentions.0', &vw.enc_mid_attn, stream)
		gsd_upload_vae_res(mut gw, 'encoder.mid_block.resnets.1', &vw.enc_mid_res2, stream)
		gsd_upload_bf16_vec(mut gw, 'encoder.conv_norm_out.weight', vw.enc_norm_out_w, [i64(8)], stream)
		gsd_upload_bf16_vec(mut gw, 'encoder.conv_norm_out.bias', vw.enc_norm_out_b, [i64(8)], stream)
		gsd_upload_bf16_vec(mut gw, 'encoder.conv_out.weight', vw.enc_conv_out_w, [
			i64(2 * zc),
			8,
			3,
			3,
		], stream)
		gsd_upload_bf16_vec(mut gw, 'encoder.conv_out.bias', vw.enc_conv_out_b, [i64(2 * zc)], stream)
		gsd_upload_bf16_vec(mut gw, 'decoder.conv_in.weight', vw.dec_conv_in_w, [
			i64(8),
			i64(zc),
			3,
			3,
		], stream)
		gsd_upload_bf16_vec(mut gw, 'decoder.conv_in.bias', vw.dec_conv_in_b, [i64(8)], stream)
		gsd_upload_vae_res(mut gw, 'decoder.mid_block.resnets.0', &vw.dec_mid_res1, stream)
		gsd_upload_vae_attn(mut gw, 'decoder.mid_block.attentions.0', &vw.dec_mid_attn, stream)
		gsd_upload_vae_res(mut gw, 'decoder.mid_block.resnets.1', &vw.dec_mid_res2, stream)
		gsd_upload_vae_res(mut gw, 'decoder.up_blocks.0.resnets.0', &vw.up_blocks[0].resnets[0], stream)
		gsd_upload_bf16_vec(mut gw, 'decoder.up_blocks.0.upsamplers.0.conv.weight', vw.up_blocks[0].up_w, [
			i64(8),
			8,
			3,
			3,
		], stream)
		gsd_upload_bf16_vec(mut gw, 'decoder.up_blocks.0.upsamplers.0.conv.bias', vw.up_blocks[0].up_b, [i64(8)], stream)
		gsd_upload_vae_res(mut gw, 'decoder.up_blocks.1.resnets.0', &vw.up_blocks[1].resnets[0], stream)
		gsd_upload_bf16_vec(mut gw, 'decoder.conv_norm_out.weight', vw.dec_norm_out_w, [i64(4)], stream)
		gsd_upload_bf16_vec(mut gw, 'decoder.conv_norm_out.bias', vw.dec_norm_out_b, [i64(4)], stream)
		gsd_upload_bf16_vec(mut gw, 'decoder.conv_out.weight', vw.dec_conv_out_w, [
			i64(3),
			4,
			3,
			3,
		], stream)
		gsd_upload_bf16_vec(mut gw, 'decoder.conv_out.bias', vw.dec_conv_out_b, [i64(3)], stream)

		vae_cpu := cpu_arch.new_autoencoder_kl(&cfg, &vw) or { panic(err) }
		mut px := []u8{len: 8 * 8 * 3}
		for i := 0; i < px.len; i++ {
			px[i] = u8((i * 19 + 7) & 0xff)
		}
		img := core.DecodedPixels{
			pixels:   px
			width:    8
			height:   8
			channels: 3
			mime:     'image/png'
		}
		ref_lat, ref_lw, ref_lh := vae_cpu.encode(px, 8, 8, 3) or { panic(err) }
		got_lat, got_lw, got_lh := gpu_sd_flux.gpu_vae_kl_encode(mut gw, &cfg, &img, unsafe { &int(d_nf) },
			stream) or { panic(err) }
		assert got_lw == ref_lw && got_lh == ref_lh
		gsd_assert_parity(got_lat, ref_lat, 0.02, 0.05, 'vae_${zc}ch_encode')

		ref_dec := vae_cpu.decode_f32(ref_lat, ref_lw, ref_lh) or { panic(err) }
		d_lat := gsd_upload_bf16_buf(ref_lat, stream)
		got_dec, _, _, _ := gpu_sd_flux.gpu_vae_kl_decode(mut gw, &cfg, d_lat, ref_lh, ref_lw,
			unsafe { &int(d_nf) }, stream) or { panic(err) }
		cuda.free_device(d_lat)
		gsd_assert_parity(got_dec, ref_dec, 0.02, 0.05, 'vae_${zc}ch_decode')
		gpu_weights.free_gpu_weights(mut gw)
	}
}

fn test_gpu_t5_large_activation_prescale_and_exl3_parity() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	gsd_warmup_cuda()
	stream := cuda.stream_create_non_blocking()
	defer {
		release_diffusion_stream(stream)
	}
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	defer {
		cuda.free_device(d_nf)
	}

	// 1. Direct prescale/unscale kernel parity across huge (>FP16 max 65504), small, and zero rows.
	rows := 4
	cols := 16
	mut h_in := []f32{len: rows * cols}
	for c in 0 .. cols {
		h_in[0 * cols + c] = if (c & 1) == 0 { f32(120000.0 + f32(c) * 4096.0) } else { f32(-85000.0 - f32(c) * 2048.0) }
		h_in[1 * cols + c] = f32(c - 8) * f32(0.5)
		h_in[2 * cols + c] = f32(0.0)
		h_in[3 * cols + c] = f32(-500000.0 + f32(c) * 10000.0)
	}
	d_in := gsd_upload_bf16_buf(h_in, stream)
	defer {
		cuda.free_device(d_in)
	}
	d_f16 := cuda.malloc_device(u64(rows * cols * 2)) or { panic(err) }
	defer {
		cuda.free_device(d_f16)
	}
	d_out := cuda.malloc_device(u64(rows * cols * 2)) or { panic(err) }
	defer {
		cuda.free_device(d_out)
	}
	d_exp := cuda.malloc_device(u64(rows * sizeof(i32))) or { panic(err) }
	defer {
		cuda.free_device(d_exp)
	}
	assert cuda.diff_bf16_to_f16_row_prescale(d_in, d_f16, unsafe { &i32(d_exp) }, i32(rows),
		i32(cols), stream) == 0
	assert cuda.diff_f16_to_bf16_row_unscale(d_f16, d_out, unsafe { &i32(d_exp) }, i32(rows),
		i32(cols), stream) == 0
	assert cuda.stream_synchronize(stream) == 0
	mut h_exp := []i32{len: rows}
	assert cuda.memcpy_sync(h_exp.data, d_exp, u64(rows * sizeof(i32)),
		cuda.cuda_memcpy_device_to_host) == 0
	assert h_exp[0] > 0
	assert h_exp[1] == 0
	assert h_exp[2] == 0
	assert h_exp[3] > 0
	got_rt := gsd_download_bf16_buf(d_out, rows * cols, stream)
	for i, v in got_rt {
		assert core.is_finite_f32(v), 'prescale/unscale round-trip non-finite at ${i}'
	}
	gsd_assert_parity(got_rt, h_in, 0.01, 2048.0, 'bf16_f16_row_prescale_unscale')

	// 2. EXL3 mul24 (codebook_id=5 -> FP16 EXL3 path) linearity on >65504 activations.
	// Before row prescaling, |x| = 131072 overflowed cast_bf16_f16 to +Inf -> NaN.
	k_dim := 128
	n_dim := 128
	exl_rows := 16
	bpw := 4
	trellis_bytes := u64((k_dim / 16) * (n_dim / 16) * 256 * bpw / 8)
	mut h_trellis := []u8{len: int(trellis_bytes)}
	for i in 0 .. h_trellis.len {
		h_trellis[i] = u8((i * 73 + 19) & 0xff)
	}
	d_trellis := cuda.malloc_device(trellis_bytes) or { panic(err) }
	defer {
		cuda.free_device(d_trellis)
	}
	assert cuda.memcpy_sync(d_trellis, h_trellis.data, trellis_bytes,
		cuda.cuda_memcpy_host_to_device) == 0
	mut h_suh := []u16{len: k_dim, init: u16(0x3c00)} // 1.0 in FP16
	mut h_svh := []u16{len: n_dim, init: u16(0x3c00)} // 1.0 in FP16
	d_suh := cuda.malloc_device(u64(k_dim * 2)) or { panic(err) }
	defer {
		cuda.free_device(d_suh)
	}
	d_svh := cuda.malloc_device(u64(n_dim * 2)) or { panic(err) }
	defer {
		cuda.free_device(d_svh)
	}
	assert cuda.memcpy_sync(d_suh, h_suh.data, u64(k_dim * 2),
		cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(d_svh, h_svh.data, u64(n_dim * 2),
		cuda.cuda_memcpy_host_to_device) == 0

	mut h_x_unit := []f32{len: exl_rows * k_dim}
	mut h_x_huge := []f32{len: exl_rows * k_dim}
	scale_huge := f32(65536.0)
	for i in 0 .. h_x_unit.len {
		u := f32(((i * 17) % 13) - 6) * f32(0.25)
		h_x_unit[i] = u
		h_x_huge[i] = u * scale_huge // absmax = 98,304 > FP16 max 65,504
	}
	d_x_unit := gsd_upload_bf16_buf(h_x_unit, stream)
	defer {
		cuda.free_device(d_x_unit)
	}
	d_x_huge := gsd_upload_bf16_buf(h_x_huge, stream)
	defer {
		cuda.free_device(d_x_huge)
	}
	d_y_unit := cuda.malloc_device(u64(exl_rows * n_dim * 2)) or { panic(err) }
	defer {
		cuda.free_device(d_y_unit)
	}
	d_y_huge := cuda.malloc_device(u64(exl_rows * n_dim * 2)) or { panic(err) }
	defer {
		cuda.free_device(d_y_huge)
	}
	mut exl_ws := gpu_weights.GpuModelWeights{
		arch: .flux1
	}
	defer {
		gpu_weights.free_gpu_weights(mut exl_ws)
	}
	exl_layer := gpu_weights.GpuExl3Layer{
		name:         't5_mul24_wo'
		trellis:      d_trellis
		suh:          d_suh
		svh:          d_svh
		in_features:  k_dim
		out_features: n_dim
		bits:         bpw
		codebook_id:  5
	}
	gpu_weights.gpu_linear_bf16(d_x_unit, exl_layer, none, d_y_unit, exl_rows, k_dim, n_dim, mut exl_ws,
		[]gpu_weights.GpuLoraAdapter{}, stream) or { panic(err) }
	gpu_weights.gpu_linear_bf16(d_x_huge, exl_layer, none, d_y_huge, exl_rows, k_dim, n_dim, mut exl_ws,
		[]gpu_weights.GpuLoraAdapter{}, stream) or { panic(err) }
	y_unit := gsd_download_bf16_buf(d_y_unit, exl_rows * n_dim, stream)
	y_huge := gsd_download_bf16_buf(d_y_huge, exl_rows * n_dim, stream)
	mut y_expected := []f32{len: y_unit.len}
	for i, v in y_huge {
		assert core.is_finite_f32(v), 'exl3 mul24 huge activation produced non-finite at ${i}'
		y_expected[i] = y_unit[i] * scale_huge
	}
	gsd_assert_parity(y_huge, y_expected, 0.02, 512.0, 'exl3_mul24_huge_act_linearity')

	// 3. Full gpu_t5_encode_prompt with large T5-XXL-magnitude FFN/residual activations (>65504)
	// and padded tokens [3, 5, 7, 1, 0, 0, 0, 0] vs CPU T5TextEncoder oracle across 3 stream cycles.
	// Iter 0 warms CUDA's one-time 2 MiB cuBLASLt context heap slab; iters 1..2 verify 0 steady-state leak.
	th := 16
	tinter := 32
	tcfg := cpu_arch_te.T5EncoderConfig{
		variant:               't5_xxl'
		hidden_size:           th
		num_layers:            2
		num_heads:             2
		head_dim:              8
		intermediate_size:     tinter
		max_length:            8
		vocab_size:            32
		rms_eps:               f32(1e-6)
		rel_bias_num_buckets:  8
		rel_bias_max_distance: 16
		eos_token_id:          1
		pad_token_id:          0
		weight_format:         .exl3
	}
	t_emb := gsd_rand(1701, tcfg.vocab_size * th, 50.0)
	t_rel := gsd_rand(1702, tcfg.rel_bias_num_buckets * tcfg.num_heads, 0.5)
	mut tlayers := []cpu_arch_te.T5LayerWeights{cap: 2}
	for li in 0 .. 2 {
		sd := u64(1800 + li * 40)
		// Large ln2_w=120.0 pushes wi_0/wi_1 -> GeGLU product > 65,504 (real T5-XXL regime).
		mut ln2_big := []f32{len: th, init: f32(120.0)}
		tlayers << cpu_arch_te.T5LayerWeights{
			ln1_w:  gsd_ones(th)
			q_w:    gsd_rand(sd + 1, th * th, 0.4)
			k_w:    gsd_rand(sd + 2, th * th, 0.4)
			v_w:    gsd_rand(sd + 3, th * th, 0.4)
			o_w:    gsd_rand(sd + 4, th * th, 0.4)
			ln2_w:  ln2_big
			wi_0_w: gsd_rand(sd + 5, tinter * th, 0.6)
			wi_1_w: gsd_rand(sd + 6, tinter * th, 0.6)
			wo_w:   gsd_rand(sd + 7, th * tinter, 0.4)
		}
	}
	t_fln := gsd_ones(th)
	t_enc := cpu_arch_te.new_t5_encoder(&tcfg, cpu_arch_te.T5TextWeights{
		token_emb:  t_emb
		rel_bias:   t_rel
		layers:     tlayers
		final_ln_w: t_fln
	}) or { panic(err) }
	tok_ids_u32 := [u32(3), 5, 7, 1, 0, 0, 0, 0]
	tok_ids_int := [3, 5, 7, 1, 0, 0, 0, 0]
	t_ref := t_enc.forward_ids(tok_ids_u32, unsafe { &core.PromptEmbeddingPatch(nil) }) or {
		panic(err)
	}
	vram_base := gsd_vram_baseline()
	for iter in 0 .. 3 {
		t5_stream := cuda.stream_create_non_blocking()
		mut tgw := gpu_weights.GpuModelWeights{
			arch: .flux1
		}
		gsd_upload_bf16_vec(mut tgw, 'shared.weight', t_emb, [i64(tcfg.vocab_size), i64(th)],
			t5_stream)
		gsd_upload_bf16_vec(mut tgw, 'encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight',
			t_rel, [i64(tcfg.rel_bias_num_buckets), i64(tcfg.num_heads)], t5_stream)
		for li in 0 .. 2 {
			lw := tlayers[li]
			bp := 'encoder.block.${li}'
			gsd_upload_bf16_vec(mut tgw, '${bp}.layer.0.layer_norm.weight', lw.ln1_w, [i64(th)],
				t5_stream)
			gsd_upload_bf16_vec(mut tgw, '${bp}.layer.0.SelfAttention.q.weight', lw.q_w, [
				i64(th),
				i64(th),
			], t5_stream)
			gsd_upload_bf16_vec(mut tgw, '${bp}.layer.0.SelfAttention.k.weight', lw.k_w, [
				i64(th),
				i64(th),
			], t5_stream)
			gsd_upload_bf16_vec(mut tgw, '${bp}.layer.0.SelfAttention.v.weight', lw.v_w, [
				i64(th),
				i64(th),
			], t5_stream)
			gsd_upload_bf16_vec(mut tgw, '${bp}.layer.0.SelfAttention.o.weight', lw.o_w, [
				i64(th),
				i64(th),
			], t5_stream)
			gsd_upload_bf16_vec(mut tgw, '${bp}.layer.1.layer_norm.weight', lw.ln2_w, [i64(th)],
				t5_stream)
			gsd_upload_bf16_vec(mut tgw, '${bp}.layer.1.DenseReluDense.wi_0.weight', lw.wi_0_w, [
				i64(tinter),
				i64(th),
			], t5_stream)
			gsd_upload_bf16_vec(mut tgw, '${bp}.layer.1.DenseReluDense.wi_1.weight', lw.wi_1_w, [
				i64(tinter),
				i64(th),
			], t5_stream)
			gsd_upload_bf16_vec(mut tgw, '${bp}.layer.1.DenseReluDense.wo.weight', lw.wo_w, [
				i64(th),
				i64(tinter),
			], t5_stream)
		}
		gsd_upload_bf16_vec(mut tgw, 'encoder.final_layer_norm.weight', t_fln, [i64(th)],
			t5_stream)
		t_gpu := gpu_sd_flux.gpu_t5_encode_prompt(mut tgw, &tcfg, tok_ids_int, unsafe { &core.PromptEmbeddingPatch(nil) },
			'', unsafe { &int(d_nf) }, t5_stream) or { panic(err) }
		t_got := gsd_download_bf16_buf(t_gpu.dev_ptr, t_ref.hidden_states.len, t5_stream)
		cuda.free_device(t_gpu.dev_ptr)
		for i, v in t_got {
			assert core.is_finite_f32(v), 'gpu_t5_encode_prompt large-act non-finite at ${i}'
		}
		if iter == 0 {
			gsd_assert_parity(t_got, t_ref.hidden_states, 0.03, 0.2, 't5_xxl_large_act_padded')
		}
		peak_bytes := C.cuda_host_live_device_bytes()
		peak_count := C.cuda_host_live_device_count()
		gpu_weights.free_gpu_weights(mut tgw)
		release_diffusion_stream(t5_stream)
		gsd_assert_zero_vram_leak('t5_xxl iter=${iter}', vram_base, peak_bytes, peak_count,
			t5_stream)
	}
}
