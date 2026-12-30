// Scope: Gate 25b full-graph GPU-vs-CPU numerical oracle parity for FLUX.3 Klein,
//        Flux.1, Flux.2, and SD3.5 (dual+non-dual, LoRA stack, ControlNet).
// Invariants: Identical deterministic weights on CPU & GPU; rel_l2 < 0.02 & max_abs bounded;
//             strict zero NaN/Inf; zero leaked VRAM across load -> forward -> free.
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

struct GopVramBaseline {
	device_bytes u64
	device_count u64
	workspace    u64
	lt_handles   u32
}

fn gop_vram_baseline() GopVramBaseline {
	return GopVramBaseline{
		device_bytes: C.cuda_host_live_device_bytes()
		device_count: C.cuda_host_live_device_count()
		workspace:    cuda.es_diff_live_workspace_bytes(unsafe { nil })
		lt_handles:   cuda.es_diff_live_lt_handle_count(unsafe { nil })
	}
}

fn gop_assert_zero_vram_leak(label string, base GopVramBaseline, peak_bytes u64, peak_count u64, stream cuda.Stream) {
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

// gpu_flux_forward_into is a test-only single-batch eager wrapper delegating to gpu_flux_forward_core.
fn gpu_flux_forward_into(mut w gpu_weights.GpuModelWeights, cfg &cpu_arch.FluxConfig, mut scratch gpu_sd_flux.FluxScratch, d_latent_bf16 voidptr, lat_h int, lat_w int, d_txt_bf16 voidptr, txt_len int, d_pooled_bf16 voidptr, t_val f32, guidance_val f32, loras map[string][]gpu_weights.GpuLoraAdapter, d_out_target voidptr, d_nonfinite &int, stream cuda.Stream) !gpu_weights.GpuTensorBuf {
	return gpu_sd_flux.gpu_flux_forward_core(mut w, cfg, mut scratch, 1, false, false, unsafe { nil },
		unsafe { nil }, d_latent_bf16, lat_h, lat_w, d_txt_bf16, unsafe { nil }, txt_len,
		d_pooled_bf16, unsafe { nil }, t_val, guidance_val, unsafe { nil }, unsafe { nil },
		loras, d_out_target, unsafe { nil }, unsafe { nil }, unsafe { nil }, d_nonfinite,
		stream)
}

fn gop_warmup_cuda() {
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

fn gop_f32_to_bf16(x f32) u16 {
	u := math.f32_bits(x)
	if (u & 0x7f800000) == 0x7f800000 && (u & 0x007fffff) != 0 {
		return u16((u >> 16) | 0x0040)
	}
	bias := u32(0x00007fff) + ((u >> 16) & 1)
	return u16((u + bias) >> 16)
}

fn gop_bf16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

fn gop_upload_bf16_vec(mut w gpu_weights.GpuModelWeights, key string, data []f32, shape []i64, stream cuda.Stream) {
	mut bf16 := []u16{len: data.len}
	for i, v in data {
		bf16[i] = gop_f32_to_bf16(v)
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

fn gop_upload_bf16_buf(data []f32, stream cuda.Stream) voidptr {
	mut bf16 := []u16{len: data.len}
	for i, v in data {
		bf16[i] = gop_f32_to_bf16(v)
	}
	bytes := u64(bf16.len) * 2
	ptr := cuda.malloc_device(bytes) or { panic('malloc buf failed: ${err}') }
	assert cuda.memcpy_async(ptr, bf16.data, bytes, cuda.cuda_memcpy_host_to_device, stream) == 0
	assert cuda.stream_synchronize(stream) == 0
	return ptr
}

fn gop_download_bf16_buf(ptr voidptr, count int, stream cuda.Stream) []f32 {
	assert cuda.stream_synchronize(stream) == 0
	mut bf16 := []u16{len: count}
	bytes := u64(count) * 2
	assert cuda.memcpy_sync(bf16.data, ptr, bytes, cuda.cuda_memcpy_device_to_host) == 0
	mut out := []f32{len: count}
	for i, b in bf16 {
		out[i] = gop_bf16_to_f32(b)
	}
	return out
}

fn gop_assert_parity(got []f32, ref []f32, max_rel_l2 f64, max_abs_lim f64, label string) {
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

fn gop_rand(seed u64, n int, scale f32) []f32 {
	raw := core.philox_randn_f32(seed, n)
	mut out := []f32{len: n}
	for i, v in raw {
		out[i] = v * scale
	}
	return out
}

fn gop_ones(n int) []f32 {
	mut out := []f32{len: n}
	for i := 0; i < n; i++ {
		out[i] = 1.0
	}
	return out
}

fn gop_zeros(n int) []f32 {
	return []f32{len: n}
}

fn gop_make_gpu_lora(a []f32, b []f32, in_dim int, out_dim int, rank int, scale f32, stream cuda.Stream) (gpu_weights.GpuLoraAdapter, []voidptr) {
	d_a := gop_upload_bf16_buf(a, stream)
	d_b := gop_upload_bf16_buf(b, stream)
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

fn gop_free_ptrs(ptrs []voidptr) {
	for p in ptrs {
		if p != unsafe { nil } {
			cuda.free_device(p)
		}
	}
}

fn gop_build_sd35_weights(cfg cpu_arch.Sd35Config, seed u64) cpu_arch.Sd35ModelWeights {
	h := cfg.hidden_size
	m := cfg.mlp_dim()
	in_patch := cfg.in_channels * cfg.patch_size * cfg.patch_size
	out_patch := cfg.out_channels * cfg.patch_size * cfg.patch_size
	mut blocks := []cpu_arch.Sd35JointBlockWeights{cap: cfg.depth}
	for i := 0; i < cfg.depth; i++ {
		blocks << cpu_arch.sd35_det_block(&cfg, seed + u64((i + 1) * 100), cfg.has_dual_attn(i))
	}
	return cpu_arch.Sd35ModelWeights{
		patch_proj:     cpu_arch.sd35_det_linear(seed + 1, in_patch, h, 0.5, true)
		context_proj:   cpu_arch.sd35_det_linear(seed + 2, cfg.joint_attention_dim, h, 0.5, true)
		time_mlp1:      cpu_arch.sd35_det_linear(seed + 3, cfg.time_freq_dim, h, 0.5, true)
		time_mlp2:      cpu_arch.sd35_det_linear(seed + 4, h, h, 0.5, true)
		pooled_mlp1:    cpu_arch.sd35_det_linear(seed + 5, cfg.pooled_projection_dim, h, 0.5, true)
		pooled_mlp2:    cpu_arch.sd35_det_linear(seed + 6, h, h, 0.5, true)
		blocks:         blocks
		final_ada_proj: cpu_arch.sd35_det_linear(seed + 7, h, 2 * h, 0.4, true)
		final_proj:     cpu_arch.sd35_det_linear(seed + 8, h, out_patch, 0.5, true)
	}
}

fn gop_upload_sd35_linear(mut gw gpu_weights.GpuModelWeights, key string, l &cpu_arch.Sd35Linear, stream cuda.Stream) {
	gop_upload_bf16_vec(mut gw, '${key}.weight', l.weight, [i64(l.out_dim), i64(l.in_dim)],
		stream)
	if l.bias.len > 0 {
		gop_upload_bf16_vec(mut gw, '${key}.bias', l.bias, [i64(l.out_dim)], stream)
	}
}

fn gop_upload_sd35_block(mut gw gpu_weights.GpuModelWeights, prefix string, blk &cpu_arch.Sd35JointBlockWeights, hd int, stream cuda.Stream) {
	gop_upload_sd35_linear(mut gw, '${prefix}.img_ada_proj', &blk.img_ada_proj, stream)
	gop_upload_sd35_linear(mut gw, '${prefix}.txt_ada_proj', &blk.txt_ada_proj, stream)
	gop_upload_sd35_linear(mut gw, '${prefix}.img_qkv', &blk.img_qkv, stream)
	gop_upload_bf16_vec(mut gw, '${prefix}.img_q_norm', blk.img_q_norm, [i64(hd)], stream)
	gop_upload_bf16_vec(mut gw, '${prefix}.img_k_norm', blk.img_k_norm, [i64(hd)], stream)
	gop_upload_sd35_linear(mut gw, '${prefix}.img_proj', &blk.img_proj, stream)
	gop_upload_sd35_linear(mut gw, '${prefix}.txt_qkv', &blk.txt_qkv, stream)
	gop_upload_bf16_vec(mut gw, '${prefix}.txt_q_norm', blk.txt_q_norm, [i64(hd)], stream)
	gop_upload_bf16_vec(mut gw, '${prefix}.txt_k_norm', blk.txt_k_norm, [i64(hd)], stream)
	gop_upload_sd35_linear(mut gw, '${prefix}.txt_proj', &blk.txt_proj, stream)
	if blk.has_dual_attn {
		gop_upload_sd35_linear(mut gw, '${prefix}.dual_qkv', &blk.dual_qkv, stream)
		gop_upload_bf16_vec(mut gw, '${prefix}.dual_q_norm', blk.dual_q_norm, [i64(hd)], stream)
		gop_upload_bf16_vec(mut gw, '${prefix}.dual_k_norm', blk.dual_k_norm, [i64(hd)], stream)
		gop_upload_sd35_linear(mut gw, '${prefix}.dual_proj', &blk.dual_proj, stream)
	}
	gop_upload_sd35_linear(mut gw, '${prefix}.img_mlp_fc1', &blk.img_mlp_fc1, stream)
	gop_upload_sd35_linear(mut gw, '${prefix}.img_mlp_fc2', &blk.img_mlp_fc2, stream)
	gop_upload_sd35_linear(mut gw, '${prefix}.txt_mlp_fc1', &blk.txt_mlp_fc1, stream)
	gop_upload_sd35_linear(mut gw, '${prefix}.txt_mlp_fc2', &blk.txt_mlp_fc2, stream)
}

fn gop_upload_sd35_model(mut gw gpu_weights.GpuModelWeights, w &cpu_arch.Sd35ModelWeights, hd int, stream cuda.Stream) {
	gop_upload_sd35_linear(mut gw, 'patch_proj', &w.patch_proj, stream)
	gop_upload_sd35_linear(mut gw, 'context_proj', &w.context_proj, stream)
	gop_upload_sd35_linear(mut gw, 'time_mlp1', &w.time_mlp1, stream)
	gop_upload_sd35_linear(mut gw, 'time_mlp2', &w.time_mlp2, stream)
	gop_upload_sd35_linear(mut gw, 'pooled_mlp1', &w.pooled_mlp1, stream)
	gop_upload_sd35_linear(mut gw, 'pooled_mlp2', &w.pooled_mlp2, stream)
	for i, blk in w.blocks {
		gop_upload_sd35_block(mut gw, 'joint_blocks.${i}', &blk, hd, stream)
	}
	gop_upload_sd35_linear(mut gw, 'final_ada_proj', &w.final_ada_proj, stream)
	gop_upload_sd35_linear(mut gw, 'final_proj', &w.final_proj, stream)
}

// Scope: Oracle parity for SD3.5 full-graph MMDiT (dual-attn + non-dual + LoRA stack + ControlNet).
// Targets: gpu_sd35_forward vs dit_sd3.v sd35_forward across identical deterministic weights.
// Invariants: rel_l2 < 0.02, bounded max_abs, zero NaN/Inf, zero VRAM leaks on free.
fn test_oracle_parity_sd35_lora_and_controlnet() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	gop_warmup_cuda()
	cfg := cpu_arch.Sd35Config{
		variant:               'tiny'
		depth:                 2
		hidden_size:           16
		num_heads:             2
		head_dim:              8
		patch_size:            2
		in_channels:           4
		out_channels:          4
		joint_attention_dim:   12
		pooled_projection_dim: 8
		time_freq_dim:         8
		mlp_ratio:             2.0
		dual_attention_layers: [0]
		pos_embed_max_size:    16
		norm_eps:              1e-6
		qk_norm_eps:           1e-6
	}
	weights := gop_build_sd35_weights(cfg, 1001)
	cn_cpu := cpu_arch.init_sd35_controlnet_deterministic(&cfg, 'cn_edge', 5001, 2, 0.25) or { panic(err) }
	h := cfg.hidden_size
	rank := 4
	la_a := gop_rand(6101, rank * h, 0.2)
	la_b := gop_rand(6102, 3 * h * rank, 0.2)
	lb_a := gop_rand(6103, rank * h, 0.15)
	lb_b := gop_rand(6104, 3 * h * rank, 0.15)
	lora_key := 'joint_blocks.0.img_qkv'
	cpu_adapters := [
		cpu_arch.Sd35LoraAdapter{
			name:   'la'
			layers: {
				lora_key: core.RuntimeLoraLayer{
					a_weights: la_a
					b_weights: la_b
					rank:      rank
					in_dim:    h
					out_dim:   3 * h
					scale:     1.0
				}
			}
		},
		cpu_arch.Sd35LoraAdapter{
			name:   'lb'
			layers: {
				lora_key: core.RuntimeLoraLayer{
					a_weights: lb_a
					b_weights: lb_b
					rank:      rank
					in_dim:    h
					out_dim:   3 * h
					scale:     0.8
				}
			}
		},
	]
	pipe := cpu_arch.Sd35Pipeline{
		cfg:           cfg
		weights:       weights
		lora_adapters: cpu_adapters
		controlnets:   [cn_cpu]
	}

	latent := gop_rand(2001, 4 * 4 * 4, 0.5)
	ctx := gop_rand(2002, 3 * 12, 0.5)
	pooled := gop_rand(2003, 8, 0.5)
	ctrl_map := gop_rand(2004, 4 * 4 * 4, 0.4)
	cn_unit := core.ControlNetUnit{
		model:          'cn_edge'
		image_b64:      'inline'
		weight:         0.75
		guidance_start: 0.0
		guidance_end:   1.0
	}
	lora_units := [
		core.LoraUnit{
			name:   'la'
			weight: 0.6
		},
		core.LoraUnit{
			name:   'lb'
			weight: 0.5
		},
	]

	vram_base := gop_vram_baseline()
	for iter in 0 .. 3 {
		stream := cuda.stream_create_non_blocking()
		d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
		mut gw := gpu_weights.GpuModelWeights{
			arch: .sd35
		}
		mut cn_gw := gpu_weights.GpuModelWeights{
			arch: .sd35
		}
		gop_upload_sd35_model(mut gw, &weights, cfg.head_dim, stream)
		gop_upload_sd35_linear(mut cn_gw, 'control_proj', &cn_cpu.control_proj, stream)
		for bi, blk in cn_cpu.blocks {
			gop_upload_sd35_block(mut cn_gw, 'joint_blocks.${bi}', &blk, cfg.head_dim, stream)
			gop_upload_sd35_linear(mut cn_gw, 'zero_out_projs.${bi}', &cn_cpu.zero_out_projs[bi],
				stream)
		}

		d_lat := gop_upload_bf16_buf(latent, stream)
		d_ctx := gop_upload_bf16_buf(ctx, stream)
		d_pool := gop_upload_bf16_buf(pooled, stream)
		d_ctrl := gop_upload_bf16_buf(ctrl_map, stream)
		d_out := cuda.malloc_device(u64(latent.len) * 2) or { panic(err) }
		la_gpu, la_ptrs := gop_make_gpu_lora(la_a, la_b, h, 3 * h, rank, 0.6, stream)
		lb_gpu, lb_ptrs := gop_make_gpu_lora(lb_a, lb_b, h, 3 * h, rank, 0.4, stream)
		mut sd35_scope := gpu_weights.GpuBufScope{}

		// Base SD3.5 parity
		assert cuda.memset_async(d_nf, 0, u64(sizeof(int)), stream) == 0, 'pre-sd35 memset failed'
		gpu_sd_flux.gpu_sd35_forward_with_scope(&cfg, mut gw, mut sd35_scope, &gpu_sd_flux.GpuSd35ForwardParams{
			d_latent:    d_lat
			width:       4
			height:      4
			sigma:       0.5
			d_context:   d_ctx
			txt_len:     3
			d_pooled:    d_pool
			d_out_vel:   d_out
			step_frac:   0.5
			d_nonfinite: unsafe { &int(d_nf) }
		}, stream) or { panic(err) }
		if iter == 0 {
			ref_base := cpu_arch.sd35_forward(&pipe, latent, 4, 4, 0.5, ctx, 3, pooled, [], [], [][]f32{},
				0.5) or { panic(err) }
			got_base := gop_download_bf16_buf(d_out, latent.len, stream)
			gop_assert_parity(got_base, ref_base, 0.02, 0.05, 'sd35_base')
		}

		// Multi-LoRA + ControlNet parity
		gpu_sd_flux.gpu_sd35_forward_with_scope(&cfg, mut gw, mut sd35_scope, &gpu_sd_flux.GpuSd35ForwardParams{
			d_latent:      d_lat
			width:         4
			height:        4
			sigma:         0.5
			d_context:     d_ctx
			txt_len:       3
			d_pooled:      d_pool
			d_out_vel:     d_out
			step_frac:     0.5
			loras_by_key:  {
				lora_key: [la_gpu, lb_gpu]
			}
			control_units: [cn_unit]
			control_maps:  [d_ctrl]
			controlnets:   [
				gpu_sd_flux.GpuSd35ControlNet{
					name:       'cn_edge'
					num_blocks: 2
					weights:    &cn_gw
				},
			]
			d_nonfinite:   unsafe { &int(d_nf) }
		}, stream) or { panic(err) }
		if iter == 0 {
			ref_full := cpu_arch.sd35_forward(&pipe, latent, 4, 4, 0.5, ctx, 3, pooled, lora_units,
				[cn_unit], [ctrl_map], 0.5) or { panic(err) }
			got_full := gop_download_bf16_buf(d_out, latent.len, stream)
			gop_assert_parity(got_full, ref_full, 0.02, 0.05, 'sd35_lora_controlnet')

			// Fail-fast if ControlNet requested without loaded weights
			mut failed_missing_cn := false
			gpu_sd_flux.gpu_sd35_forward_with_scope(&cfg, mut gw, mut sd35_scope, &gpu_sd_flux.GpuSd35ForwardParams{
				d_latent:      d_lat
				width:         4
				height:        4
				sigma:         0.5
				d_context:     d_ctx
				txt_len:       3
				d_pooled:      d_pool
				d_out_vel:     d_out
				step_frac:     0.5
				control_units: [cn_unit]
				control_maps:  [d_ctrl]
			}, stream) or { failed_missing_cn = true }
			assert failed_missing_cn, 'sd35 must fail-fast when ControlNet requested without weights'
		}
		peak_bytes := C.cuda_host_live_device_bytes()
		peak_count := C.cuda_host_live_device_count()
		sd35_scope.free_all()
		gop_free_ptrs([d_lat, d_ctx, d_pool, d_ctrl, d_out])
		gop_free_ptrs(la_ptrs)
		gop_free_ptrs(lb_ptrs)
		gpu_weights.free_gpu_weights(mut gw)
		gpu_weights.free_gpu_weights(mut cn_gw)
		cuda.free_device(d_nf)
		release_diffusion_stream(stream)
		gop_assert_zero_vram_leak('sd35 iter=${iter}', vram_base, peak_bytes, peak_count,
			stream)
	}
}

// Scope: Oracle parity for FLUX.3 Klein, Flux.1, and Flux.2 full multi-block DiTs on GPU.
// Targets: gpu_flux3_klein_forward & gpu_flux_forward vs dit_flux3_klein.v / dit_flux.v.
// Invariants: rel_l2 < 0.02, bounded max_abs, zero NaN/Inf, zero VRAM leaks on free.
fn test_oracle_parity_flux3_klein_flux1_and_flux2() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	gop_warmup_cuda()
	stream := cuda.stream_create_non_blocking()
	mut stream_open := true
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	mut nf_open := true
	defer {
		if nf_open {
			cuda.free_device(d_nf)
		}
		if stream_open {
			release_diffusion_stream(stream)
		}
	}

	// --- FLUX.3 Klein (1 mode layer + 1 single layer) ---
	f3_cfg := cpu_arch.Flux3KleinConfig{
		variant:             'tiny_f3'
		num_layers:          1
		num_single_layers:   1
		num_attention_heads: 2
		attention_head_dim:  8
		hidden_size:         16
		mlp_ratio:           2.0
		eps:                 1e-6
		rope_theta:          10000.0
		timestep_channels:   8
		in_channels:         8
		cond_in_channels:    8
		joint_attention_dim: 12
		axes_dims_rope:      [2, 2, 2, 2]
		flow_map:            true
	}
	h3 := f3_cfg.hidden_size
	inter3 := 32
	mk_f3_blk := fn [h3, inter3] (sd u64) cpu_arch.Flux3StreamBlockWeights {
		return cpu_arch.Flux3StreamBlockWeights{
			mod_w:    gop_rand(sd + 1, 6 * h3 * h3, 0.15)
			mod_b:    gop_rand(sd + 2, 6 * h3, 0.02)
			to_q_w:   gop_rand(sd + 3, h3 * h3, 0.2)
			to_k_w:   gop_rand(sd + 4, h3 * h3, 0.2)
			to_v_w:   gop_rand(sd + 5, h3 * h3, 0.2)
			to_out_w: gop_rand(sd + 6, h3 * h3, 0.2)
			q_norm_w: gop_ones(8)
			k_norm_w: gop_ones(8)
			ff_in_w:  gop_rand(sd + 7, inter3 * h3, 0.2)
			ff_out_w: gop_rand(sd + 8, h3 * inter3, 0.2)
		}
	}
	f3_w := cpu_arch.Flux3KleinWeights{
		img_in_w:        gop_rand(1, h3 * 8, 0.25)
		cond_in_w:       gop_rand(2, h3 * 8, 0.25)
		txt_in_w:        gop_rand(3, h3 * 12, 0.25)
		time_mlp:        cpu_arch.FluxMlp2Weights{
			in_dim:     8
			hidden_dim: h3
			out_dim:    h3
			w1:         gop_rand(4, h3 * 8, 0.2)
			b1:         gop_zeros(h3)
			w2:         gop_rand(5, h3 * h3, 0.2)
			b2:         gop_zeros(h3)
		}
		target_time_mlp: cpu_arch.FluxMlp2Weights{
			in_dim:     8
			hidden_dim: h3
			out_dim:    h3
			w1:         gop_rand(6, h3 * 8, 0.2)
			b1:         gop_zeros(h3)
			w2:         gop_rand(7, h3 * h3, 0.2)
			b2:         gop_zeros(h3)
		}
		img_blocks:      [mk_f3_blk(100)]
		cond_blocks:     [mk_f3_blk(200)]
		txt_blocks:      [mk_f3_blk(300)]
		single_blocks:   [mk_f3_blk(400)]
		final_mod_w:     gop_rand(501, 2 * h3 * h3, 0.15)
		final_mod_b:     gop_rand(502, 2 * h3, 0.02)
		final_out_w:     gop_rand(503, 8 * h3, 0.25)
	}
	mut gf3 := gpu_weights.GpuModelWeights{
		arch: .flux3_klein
	}
	gop_upload_bf16_vec(mut gf3, 'x_embedders.image.weight', f3_w.img_in_w, [i64(h3), 8], stream)
	gop_upload_bf16_vec(mut gf3, 'x_embedders.image_cond.weight', f3_w.cond_in_w, [
		i64(h3),
		8,
	], stream)
	gop_upload_bf16_vec(mut gf3, 'context_embedder.weight', f3_w.txt_in_w, [i64(h3), 12], stream)
	gop_upload_bf16_vec(mut gf3, 'time_text_embed.timestep_embedder.linear_1.weight', f3_w.time_mlp.w1, [
		i64(h3),
		8,
	], stream)
	gop_upload_bf16_vec(mut gf3, 'time_text_embed.timestep_embedder.linear_2.weight', f3_w.time_mlp.w2, [
		i64(h3),
		i64(h3),
	], stream)
	gop_upload_bf16_vec(mut gf3, 'time_text_embed.target_timestep_embedder.linear_1.weight', f3_w.target_time_mlp.w1, [
		i64(h3),
		8,
	], stream)
	gop_upload_bf16_vec(mut gf3, 'time_text_embed.target_timestep_embedder.linear_2.weight', f3_w.target_time_mlp.w2, [
		i64(h3),
		i64(h3),
	], stream)
	f3_prefixes := ['mode_blocks.image.0', 'mode_blocks.image_cond.0', 'txt_mode_blocks.0',
		'single_transformer_blocks.0']
	f3_blks := [f3_w.img_blocks[0], f3_w.cond_blocks[0], f3_w.txt_blocks[0], f3_w.single_blocks[0]]
	for bi, bp in f3_prefixes {
		b := f3_blks[bi]
		gop_upload_bf16_vec(mut gf3, '${bp}.norm.linear.weight', b.mod_w, [
			i64(6 * h3),
			i64(h3),
		], stream)
		gop_upload_bf16_vec(mut gf3, '${bp}.norm.linear.bias', b.mod_b, [i64(6 * h3)], stream)
		gop_upload_bf16_vec(mut gf3, '${bp}.attn.to_q.weight', b.to_q_w, [i64(h3), i64(h3)], stream)
		gop_upload_bf16_vec(mut gf3, '${bp}.attn.to_k.weight', b.to_k_w, [i64(h3), i64(h3)], stream)
		gop_upload_bf16_vec(mut gf3, '${bp}.attn.to_v.weight', b.to_v_w, [i64(h3), i64(h3)], stream)
		gop_upload_bf16_vec(mut gf3, '${bp}.attn.to_out.0.weight', b.to_out_w, [
			i64(h3),
			i64(h3),
		], stream)
		gop_upload_bf16_vec(mut gf3, '${bp}.attn.norm_q.weight', b.q_norm_w, [i64(8)], stream)
		gop_upload_bf16_vec(mut gf3, '${bp}.attn.norm_k.weight', b.k_norm_w, [i64(8)], stream)
		gop_upload_bf16_vec(mut gf3, '${bp}.ff.linear_in.weight', b.ff_in_w, [
			i64(inter3),
			i64(h3),
		], stream)
		gop_upload_bf16_vec(mut gf3, '${bp}.ff.linear_out.weight', b.ff_out_w, [
			i64(h3),
			i64(inter3),
		], stream)
	}
	gop_upload_bf16_vec(mut gf3, 'norm_out.linear.weight', f3_w.final_mod_w, [
		i64(2 * h3),
		i64(h3),
	], stream)
	gop_upload_bf16_vec(mut gf3, 'norm_out.linear.bias', f3_w.final_mod_b, [i64(2 * h3)], stream)
	gop_upload_bf16_vec(mut gf3, 'proj_out.weight', f3_w.final_out_w, [i64(8), i64(h3)], stream)
	f3_model := cpu_arch.new_flux3_klein_model(&f3_cfg, &f3_w) or { panic(err) }
	f3_img := gop_rand(601, 4 * 8, 0.4)
	f3_txt := gop_rand(602, 2 * 12, 0.4)
	f3_ref := f3_model.forward_flow_map(f3_img, 2, 2, gop_zeros(4 * 8), 2, 2, f3_txt, 2, 0.8,
		0.4, 0.5, &cpu_arch.FluxLoraBundle{}, []cpu_arch.Flux3KleinControlInput{}) or { panic(err) }
	d_f3i := gop_upload_bf16_buf(f3_img, stream)
	d_f3t := gop_upload_bf16_buf(f3_txt, stream)
	mut f3_scratch := gpu_sd_flux.FluxScratch{}
	defer { f3_scratch.free() }
	gpu_weights.reset_nonfinite_count(unsafe { &int(d_nf) }, stream) or { panic(err) }
	f3_out := gpu_sd_flux.gpu_flux3_klein_forward_into(mut gf3, &f3_cfg, mut f3_scratch, d_f3i, 2, 2,
		d_f3t, 2, 0.8, 0.4, map[string][]gpu_weights.GpuLoraAdapter{}, unsafe { nil }, unsafe { &int(d_nf) }, stream) or {
		panic(err)
	}
	gpu_weights.flush_nonfinite_count(unsafe { &int(d_nf) }, 'gpu_flux3_klein_forward_into', stream) or {
		panic(err)
	}
	gop_assert_parity(gop_download_bf16_buf(f3_out.dev_ptr, f3_ref.len, stream), f3_ref, 0.02,
		0.05, 'flux3_klein')
	cuda.free_device(f3_out.dev_ptr)
	gop_free_ptrs([d_f3i, d_f3t])
	gpu_weights.free_gpu_weights(mut gf3)

	// --- Flux.1 and Flux.2 (1 double block + 1 single block each) ---
	for is_f2 in [false, true] {
		fc := cpu_arch.FluxConfig{
			variant:           if is_f2 { 'tiny_f2' } else { 'tiny_f1' }
			arch:              if is_f2 { core.DiffusionArch.flux2 } else { core.DiffusionArch.flux1 }
			in_channels:       16
			out_channels:      16
			hidden_size:       16
			num_heads:         2
			head_dim:          8
			mlp_ratio:         2.0
			context_in_dim:    12
			pooled_in_dim:     8
			num_double_blocks: 1
			num_single_blocks: 1
			axes_dims_rope:    [2, 2, 4]
			rope_theta:        10000.0
			guidance_embeds:   true
			shared_modulation: is_f2
			patch_size:        2
			norm_eps:          1e-6
			time_embed_dim:    8
		}
		fh := 16
		fm := 32
		mk_dbl := fn [fh, fm] (sd u64) cpu_arch.FluxDoubleBlockWeights {
			return cpu_arch.FluxDoubleBlockWeights{
				img_mod_w:     gop_rand(sd + 1, 6 * fh * fh, 0.15)
				img_mod_b:     gop_rand(sd + 2, 6 * fh, 0.02)
				img_qkv_w:     gop_rand(sd + 3, 3 * fh * fh, 0.2)
				img_qkv_b:     gop_rand(sd + 4, 3 * fh, 0.02)
				img_q_norm_w:  gop_ones(8)
				img_k_norm_w:  gop_ones(8)
				img_proj_w:    gop_rand(sd + 5, fh * fh, 0.2)
				img_proj_b:    gop_rand(sd + 6, fh, 0.02)
				img_mlp_fc1_w: gop_rand(sd + 7, fm * fh, 0.2)
				img_mlp_fc1_b: gop_rand(sd + 8, fm, 0.02)
				img_mlp_fc2_w: gop_rand(sd + 9, fh * fm, 0.2)
				img_mlp_fc2_b: gop_rand(sd + 10, fh, 0.02)
				txt_mod_w:     gop_rand(sd + 11, 6 * fh * fh, 0.15)
				txt_mod_b:     gop_rand(sd + 12, 6 * fh, 0.02)
				txt_qkv_w:     gop_rand(sd + 13, 3 * fh * fh, 0.2)
				txt_qkv_b:     gop_rand(sd + 14, 3 * fh, 0.02)
				txt_q_norm_w:  gop_ones(8)
				txt_k_norm_w:  gop_ones(8)
				txt_proj_w:    gop_rand(sd + 15, fh * fh, 0.2)
				txt_proj_b:    gop_rand(sd + 16, fh, 0.02)
				txt_mlp_fc1_w: gop_rand(sd + 17, fm * fh, 0.2)
				txt_mlp_fc1_b: gop_rand(sd + 18, fm, 0.02)
				txt_mlp_fc2_w: gop_rand(sd + 19, fh * fm, 0.2)
				txt_mlp_fc2_b: gop_rand(sd + 20, fh, 0.02)
			}
		}
		sb := cpu_arch.FluxSingleBlockWeights{
			mod_w:     gop_rand(81, 3 * fh * fh, 0.15)
			mod_b:     gop_rand(82, 3 * fh, 0.02)
			linear1_w: gop_rand(83, (3 * fh + fm) * fh, 0.2)
			linear1_b: gop_rand(84, 3 * fh + fm, 0.02)
			q_norm_w:  gop_ones(8)
			k_norm_w:  gop_ones(8)
			linear2_w: gop_rand(85, fh * (fh + fm), 0.2)
			linear2_b: gop_rand(86, fh, 0.02)
		}
		db := mk_dbl(40)
		fw := cpu_arch.FluxModelWeights{
			img_in_w:       gop_rand(1, fh * 16, 0.25)
			img_in_b:       gop_rand(2, fh, 0.02)
			txt_in_w:       gop_rand(3, fh * 12, 0.25)
			txt_in_b:       gop_rand(4, fh, 0.02)
			time_mlp:       cpu_arch.FluxMlp2Weights{8, fh, fh, gop_rand(5, fh * 8, 0.2), gop_zeros(fh), gop_rand(6, fh * fh, 0.2), gop_zeros(fh)}
			vector_mlp:     cpu_arch.FluxMlp2Weights{8, fh, fh, gop_rand(7, fh * 8, 0.2), gop_zeros(fh), gop_rand(8, fh * fh, 0.2), gop_zeros(fh)}
			guidance_mlp:   cpu_arch.FluxMlp2Weights{8, fh, fh, gop_rand(9, fh * 8, 0.2), gop_zeros(fh), gop_rand(10, fh * fh, 0.2), gop_zeros(fh)}
			double_blocks:  [db]
			single_blocks:  [sb]
			final_mod_w:    gop_rand(91, 2 * fh * fh, 0.15)
			final_mod_b:    gop_rand(92, 2 * fh, 0.02)
			final_linear_w: gop_rand(93, 16 * fh, 0.25)
			final_linear_b: gop_rand(94, 16, 0.02)
		}
		mut gf := gpu_weights.GpuModelWeights{
			arch: fc.arch
		}
		gop_upload_bf16_vec(mut gf, 'img_in.weight', fw.img_in_w, [i64(fh), 16], stream)
		gop_upload_bf16_vec(mut gf, 'img_in.bias', fw.img_in_b, [i64(fh)], stream)
		gop_upload_bf16_vec(mut gf, 'txt_in.weight', fw.txt_in_w, [i64(fh), 12], stream)
		gop_upload_bf16_vec(mut gf, 'txt_in.bias', fw.txt_in_b, [i64(fh)], stream)
		gop_upload_bf16_vec(mut gf, 'time_in.in_layer.weight', fw.time_mlp.w1, [
			i64(fh),
			8,
		], stream)
		gop_upload_bf16_vec(mut gf, 'time_in.out_layer.weight', fw.time_mlp.w2, [
			i64(fh),
			i64(fh),
		], stream)
		gop_upload_bf16_vec(mut gf, 'vector_in.in_layer.weight', fw.vector_mlp.w1, [
			i64(fh),
			8,
		], stream)
		gop_upload_bf16_vec(mut gf, 'vector_in.out_layer.weight', fw.vector_mlp.w2, [
			i64(fh),
			i64(fh),
		], stream)
		gop_upload_bf16_vec(mut gf, 'guidance_in.in_layer.weight', fw.guidance_mlp.w1, [
			i64(fh),
			8,
		], stream)
		gop_upload_bf16_vec(mut gf, 'guidance_in.out_layer.weight', fw.guidance_mlp.w2, [
			i64(fh),
			i64(fh),
		], stream)
		dp := 'double_blocks.0'
		gop_upload_bf16_vec(mut gf, '${dp}.img_mod.lin.weight', db.img_mod_w, [
			i64(6 * fh),
			i64(fh),
		], stream)
		gop_upload_bf16_vec(mut gf, '${dp}.img_mod.lin.bias', db.img_mod_b, [i64(6 * fh)], stream)
		gop_upload_bf16_vec(mut gf, '${dp}.img_attn.qkv.weight', db.img_qkv_w, [
			i64(3 * fh),
			i64(fh),
		], stream)
		gop_upload_bf16_vec(mut gf, '${dp}.img_attn.qkv.bias', db.img_qkv_b, [i64(3 * fh)], stream)
		gop_upload_bf16_vec(mut gf, '${dp}.img_attn.norm.query_norm.scale', db.img_q_norm_w, [i64(8)], stream)
		gop_upload_bf16_vec(mut gf, '${dp}.img_attn.norm.key_norm.scale', db.img_k_norm_w, [i64(8)], stream)
		gop_upload_bf16_vec(mut gf, '${dp}.img_attn.proj.weight', db.img_proj_w, [
			i64(fh),
			i64(fh),
		], stream)
		gop_upload_bf16_vec(mut gf, '${dp}.img_attn.proj.bias', db.img_proj_b, [i64(fh)], stream)
		gop_upload_bf16_vec(mut gf, '${dp}.img_mlp.0.weight', db.img_mlp_fc1_w, [
			i64(fm),
			i64(fh),
		], stream)
		gop_upload_bf16_vec(mut gf, '${dp}.img_mlp.0.bias', db.img_mlp_fc1_b, [i64(fm)], stream)
		gop_upload_bf16_vec(mut gf, '${dp}.img_mlp.2.weight', db.img_mlp_fc2_w, [
			i64(fh),
			i64(fm),
		], stream)
		gop_upload_bf16_vec(mut gf, '${dp}.img_mlp.2.bias', db.img_mlp_fc2_b, [i64(fh)], stream)
		gop_upload_bf16_vec(mut gf, '${dp}.txt_mod.lin.weight', db.txt_mod_w, [
			i64(6 * fh),
			i64(fh),
		], stream)
		gop_upload_bf16_vec(mut gf, '${dp}.txt_mod.lin.bias', db.txt_mod_b, [i64(6 * fh)], stream)
		gop_upload_bf16_vec(mut gf, '${dp}.txt_attn.qkv.weight', db.txt_qkv_w, [
			i64(3 * fh),
			i64(fh),
		], stream)
		gop_upload_bf16_vec(mut gf, '${dp}.txt_attn.qkv.bias', db.txt_qkv_b, [i64(3 * fh)], stream)
		gop_upload_bf16_vec(mut gf, '${dp}.txt_attn.norm.query_norm.scale', db.txt_q_norm_w, [i64(8)], stream)
		gop_upload_bf16_vec(mut gf, '${dp}.txt_attn.norm.key_norm.scale', db.txt_k_norm_w, [i64(8)], stream)
		gop_upload_bf16_vec(mut gf, '${dp}.txt_attn.proj.weight', db.txt_proj_w, [
			i64(fh),
			i64(fh),
		], stream)
		gop_upload_bf16_vec(mut gf, '${dp}.txt_attn.proj.bias', db.txt_proj_b, [i64(fh)], stream)
		gop_upload_bf16_vec(mut gf, '${dp}.txt_mlp.0.weight', db.txt_mlp_fc1_w, [
			i64(fm),
			i64(fh),
		], stream)
		gop_upload_bf16_vec(mut gf, '${dp}.txt_mlp.0.bias', db.txt_mlp_fc1_b, [i64(fm)], stream)
		gop_upload_bf16_vec(mut gf, '${dp}.txt_mlp.2.weight', db.txt_mlp_fc2_w, [
			i64(fh),
			i64(fm),
		], stream)
		gop_upload_bf16_vec(mut gf, '${dp}.txt_mlp.2.bias', db.txt_mlp_fc2_b, [i64(fh)], stream)
		sp := 'single_blocks.0'
		gop_upload_bf16_vec(mut gf, '${sp}.modulation.lin.weight', sb.mod_w, [
			i64(3 * fh),
			i64(fh),
		], stream)
		gop_upload_bf16_vec(mut gf, '${sp}.modulation.lin.bias', sb.mod_b, [i64(3 * fh)], stream)
		gop_upload_bf16_vec(mut gf, '${sp}.linear1.weight', sb.linear1_w, [
			i64(3 * fh + fm),
			i64(fh),
		], stream)
		gop_upload_bf16_vec(mut gf, '${sp}.linear1.bias', sb.linear1_b, [i64(3 * fh + fm)], stream)
		gop_upload_bf16_vec(mut gf, '${sp}.norm.query_norm.scale', sb.q_norm_w, [i64(8)], stream)
		gop_upload_bf16_vec(mut gf, '${sp}.norm.key_norm.scale', sb.k_norm_w, [i64(8)], stream)
		gop_upload_bf16_vec(mut gf, '${sp}.linear2.weight', sb.linear2_w, [i64(fh), i64(fh + fm)], stream)
		gop_upload_bf16_vec(mut gf, '${sp}.linear2.bias', sb.linear2_b, [i64(fh)], stream)
		gop_upload_bf16_vec(mut gf, 'final_layer.adaLN_modulation.1.weight', fw.final_mod_w, [
			i64(2 * fh),
			i64(fh),
		], stream)
		gop_upload_bf16_vec(mut gf, 'final_layer.adaLN_modulation.1.bias', fw.final_mod_b, [i64(2 * fh)], stream)
		gop_upload_bf16_vec(mut gf, 'final_layer.linear.weight', fw.final_linear_w, [
			i64(16),
			i64(fh),
		], stream)
		gop_upload_bf16_vec(mut gf, 'final_layer.linear.bias', fw.final_linear_b, [i64(16)], stream)

		fm_model := cpu_arch.new_flux_model(&fc, &fw) or { panic(err) }
		f_lat := gop_rand(701, 4 * 4 * 4, 0.4)
		f_txt := gop_rand(702, 2 * 12, 0.4)
		f_pool := gop_rand(703, 8, 0.4)
		f_ref := fm_model.forward_step(f_lat, 4, 4, 0.5, 3.5, 0.5, f_txt, 2, f_pool,
			&cpu_arch.FluxLoraBundle{}, []cpu_arch.FluxControlInput{}) or { panic(err) }
		d_fl := gop_upload_bf16_buf(f_lat, stream)
		d_ft := gop_upload_bf16_buf(f_txt, stream)
		d_fp := gop_upload_bf16_buf(f_pool, stream)
		mut f_scratch := gpu_sd_flux.FluxScratch{}
		defer { f_scratch.free() }
		gpu_weights.reset_nonfinite_count(unsafe { &int(d_nf) }, stream) or { panic(err) }
		f_out := gpu_flux_forward_into(mut gf, &fc, mut f_scratch, d_fl, 4, 4, d_ft, 2, d_fp,
			0.5, 3.5, map[string][]gpu_weights.GpuLoraAdapter{}, unsafe { nil }, unsafe { &int(d_nf) }, stream) or {
			panic(err)
		}
		gpu_weights.flush_nonfinite_count(unsafe { &int(d_nf) }, 'gpu_flux_forward_into', stream) or {
			panic(err)
		}
		gop_assert_parity(gop_download_bf16_buf(f_out.dev_ptr, f_ref.len, stream), f_ref,
			0.02, 0.05, if is_f2 { 'flux2' } else { 'flux1' })
		cuda.free_device(f_out.dev_ptr)
		gop_free_ptrs([d_fl, d_ft, d_fp])
		gpu_weights.free_gpu_weights(mut gf)
	}
}

fn gop_l2_delta(a []f32, b []f32, label string) f64 {
	assert a.len == b.len, '${label}: len mismatch ${a.len} vs ${b.len}'
	mut err_sq := 0.0
	for i := 0; i < a.len; i++ {
		assert core.is_finite_f32(a[i]) && core.is_finite_f32(b[i]), '${label}: non-finite at ${i}'
		d := f64(a[i]) - f64(b[i])
		err_sq += d * d
	}
	return math.sqrt(err_sq)
}

fn gop_up_lin(mut gf gpu_weights.GpuModelWeights, key string, out_d int, in_d int, scale f32, sd u64, stream cuda.Stream) {
	gop_upload_bf16_vec(mut gf, '${key}.weight', gop_rand(sd, out_d * in_d, scale), [i64(out_d), i64(in_d)], stream)
	gop_upload_bf16_vec(mut gf, '${key}.bias', gop_rand(sd + 10000, out_d, 0.02), [i64(out_d)], stream)
}

fn gop_upload_flux_test_model(mut gf gpu_weights.GpuModelWeights, fh int, fm int, n_dbl int, n_sgl int, seed u64, stream cuda.Stream) {
	gop_up_lin(mut gf, 'img_in', fh, 16, 0.25, seed + 1, stream)
	gop_up_lin(mut gf, 'txt_in', fh, 12, 0.25, seed + 3, stream)
	for name in ['time_in', 'vector_in', 'guidance_in'] {
		gop_upload_bf16_vec(mut gf, '${name}.in_layer.weight', gop_rand(seed + 5, fh * 8, 0.2), [i64(fh), 8], stream)
		gop_upload_bf16_vec(mut gf, '${name}.out_layer.weight', gop_rand(seed + 6, fh * fh, 0.2), [i64(fh), i64(fh)], stream)
	}
	for bi := 0; bi < n_dbl; bi++ {
		sd := seed + u64((bi + 1) * 100)
		dp := 'double_blocks.${bi}'
		for side in ['img', 'txt'] {
			off := if side == 'img' { u64(0) } else { u64(10) }
			gop_up_lin(mut gf, '${dp}.${side}_mod.lin', 6 * fh, fh, 0.15, sd + off + 1, stream)
			gop_up_lin(mut gf, '${dp}.${side}_attn.qkv', 3 * fh, fh, 0.2, sd + off + 3, stream)
			gop_upload_bf16_vec(mut gf, '${dp}.${side}_attn.norm.query_norm.scale', gop_ones(8), [i64(8)], stream)
			gop_upload_bf16_vec(mut gf, '${dp}.${side}_attn.norm.key_norm.scale', gop_ones(8), [i64(8)], stream)
			gop_up_lin(mut gf, '${dp}.${side}_attn.proj', fh, fh, 0.2, sd + off + 5, stream)
			gop_up_lin(mut gf, '${dp}.${side}_mlp.0', fm, fh, 0.2, sd + off + 7, stream)
			gop_up_lin(mut gf, '${dp}.${side}_mlp.2', fh, fm, 0.2, sd + off + 9, stream)
		}
	}
	for si := 0; si < n_sgl; si++ {
		sd := seed + u64((si + 1) * 1000)
		sp := 'single_blocks.${si}'
		gop_up_lin(mut gf, '${sp}.modulation.lin', 3 * fh, fh, 0.15, sd + 1, stream)
		gop_up_lin(mut gf, '${sp}.linear1', 3 * fh + fm, fh, 0.2, sd + 3, stream)
		gop_upload_bf16_vec(mut gf, '${sp}.norm.query_norm.scale', gop_ones(8), [i64(8)], stream)
		gop_upload_bf16_vec(mut gf, '${sp}.norm.key_norm.scale', gop_ones(8), [i64(8)], stream)
		gop_up_lin(mut gf, '${sp}.linear2', fh, fh + fm, 0.2, sd + 5, stream)
	}
	gop_up_lin(mut gf, 'final_layer.adaLN_modulation.1', 2 * fh, fh, 0.15, seed + 91, stream)
	gop_up_lin(mut gf, 'final_layer.linear', 16, fh, 0.25, seed + 93, stream)
}

// Scope: Differential parity for Flux text KV cache (multi-step + hash invalidation),
//        batched CFG bsz=2 (equal + unequal txt_len), GpuFluxStepGraph (>=2 replays + teardown),
//        and mid-depth PAG identity-attention perturbation.
// Invariants: rel_l2 < 1e-3 across all equivalence proofs; finite non-zero PAG delta; idempotent free_gpu.
fn test_flux_text_kv_cfg_graph_and_pag_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	gop_warmup_cuda()
	stream := cuda.stream_create_non_blocking()
	mut stream_open := true
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	mut nf_open := true
	defer {
		if nf_open {
			cuda.free_device(d_nf)
		}
		if stream_open {
			release_diffusion_stream(stream)
		}
	}
	fc := cpu_arch.FluxConfig{
		variant:           'tiny_f1_sota'
		arch:              .flux1
		in_channels:       16
		out_channels:      16
		hidden_size:       16
		num_heads:         2
		head_dim:          8
		mlp_ratio:         2.0
		context_in_dim:    12
		pooled_in_dim:     8
		num_double_blocks: 2
		num_single_blocks: 1
		axes_dims_rope:    [2, 2, 4]
		rope_theta:        10000.0
		guidance_embeds:   true
		shared_modulation: false
		patch_size:        2
		norm_eps:          1e-6
		time_embed_dim:    8
	}
	mut gf := gpu_weights.GpuModelWeights{
		arch: .flux1
	}
	gop_upload_flux_test_model(mut gf, 16, 32, 2, 1, 9001, stream)
	defer { gpu_weights.free_gpu_weights(mut gf) }

	lat_elems := 4 * 4 * 4
	lat0 := gop_rand(3001, lat_elems, 0.4)
	lat1 := gop_rand(3002, lat_elems, 0.45)
	lat2 := gop_rand(3003, lat_elems, 0.35)
	txt_c := gop_rand(3011, 2 * 12, 0.4)
	txt_u := gop_rand(3012, 2 * 12, 0.35)
	txt_u3 := gop_rand(3013, 3 * 12, 0.35)
	txt_c_mut := gop_rand(3014, 2 * 12, 0.5)
	pool_c := gop_rand(3021, 8, 0.4)
	pool_u := gop_rand(3022, 8, 0.3)

	d_lat0 := gop_upload_bf16_buf(lat0, stream)
	d_lat1 := gop_upload_bf16_buf(lat1, stream)
	d_lat2 := gop_upload_bf16_buf(lat2, stream)
	d_tc := gop_upload_bf16_buf(txt_c, stream)
	d_tu := gop_upload_bf16_buf(txt_u, stream)
	d_tu3 := gop_upload_bf16_buf(txt_u3, stream)
	d_pc := gop_upload_bf16_buf(pool_c, stream)
	d_pu := gop_upload_bf16_buf(pool_u, stream)
	d_out_c := cuda.malloc_device(u64(lat_elems) * 2) or { panic(err) }
	d_out_u := cuda.malloc_device(u64(lat_elems) * 2) or { panic(err) }
	d_ref_c := cuda.malloc_device(u64(lat_elems) * 2) or { panic(err) }
	d_ref_u := cuda.malloc_device(u64(lat_elems) * 2) or { panic(err) }
	defer {
		gop_free_ptrs([d_lat0, d_lat1, d_lat2, d_tc, d_tu, d_tu3, d_pc, d_pu, d_out_c, d_out_u,
			d_ref_c, d_ref_u])
	}

	mut sc := gpu_sd_flux.FluxScratch{}
	defer { sc.free() }
	mut kv_c := gpu_sd_flux.GpuFluxTextKvCache{}
	mut kv_u := gpu_sd_flux.GpuFluxTextKvCache{}
	defer {
		kv_c.free_gpu(stream)
		kv_u.free_gpu(stream)
	}
	empty_l := map[string][]gpu_weights.GpuLoraAdapter{}

	// 1. Text KV cache parity across >= 2 steps + same-t latent reuse + content-hash invalidation.
	gpu_weights.reset_nonfinite_count(unsafe { &int(d_nf) }, stream) or { panic(err) }
	_ = gpu_flux_forward_into(mut gf, &fc, mut sc, d_lat0, 4, 4, d_tc, 2, d_pc, 0.8, 3.5,
		empty_l, d_ref_c, unsafe { &int(d_nf) }, stream) or { panic(err) }
	ref_s0 := gop_download_bf16_buf(d_ref_c, lat_elems, stream)
	_ = gpu_sd_flux.gpu_flux_forward_core(mut gf, &fc, mut sc, 1, false, false, &kv_c, unsafe { nil },
		d_lat0, 4, 4, d_tc, unsafe { nil }, 2, d_pc, unsafe { nil }, 0.8, 3.5, unsafe { nil },
		unsafe { nil }, empty_l, d_out_c, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { &int(d_nf) }, stream) or { panic(err) }
	got_s0 := gop_download_bf16_buf(d_out_c, lat_elems, stream)
	gop_assert_parity(got_s0, ref_s0, 1e-3, 1e-3, 'flux_kv_step0_miss')
	assert kv_c.proj_misses == 1 && kv_c.kv0_misses == 1

	_ = gpu_flux_forward_into(mut gf, &fc, mut sc, d_lat1, 4, 4, d_tc, 2, d_pc, 0.4, 3.5,
		empty_l, d_ref_c, unsafe { &int(d_nf) }, stream) or { panic(err) }
	ref_s1 := gop_download_bf16_buf(d_ref_c, lat_elems, stream)
	_ = gpu_sd_flux.gpu_flux_forward_core(mut gf, &fc, mut sc, 1, false, false, &kv_c, unsafe { nil },
		d_lat1, 4, 4, d_tc, unsafe { nil }, 2, d_pc, unsafe { nil }, 0.4, 3.5, unsafe { nil },
		unsafe { nil }, empty_l, d_out_c, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { &int(d_nf) }, stream) or { panic(err) }
	got_s1 := gop_download_bf16_buf(d_out_c, lat_elems, stream)
	gop_assert_parity(got_s1, ref_s1, 1e-3, 1e-3, 'flux_kv_step1_proj_hit_t_change')
	assert kv_c.proj_hits == 1 && kv_c.kv0_misses == 2

	_ = gpu_flux_forward_into(mut gf, &fc, mut sc, d_lat2, 4, 4, d_tc, 2, d_pc, 0.4, 3.5,
		empty_l, d_ref_c, unsafe { &int(d_nf) }, stream) or { panic(err) }
	ref_s2 := gop_download_bf16_buf(d_ref_c, lat_elems, stream)
	_ = gpu_sd_flux.gpu_flux_forward_core(mut gf, &fc, mut sc, 1, false, false, &kv_c, unsafe { nil },
		d_lat2, 4, 4, d_tc, unsafe { nil }, 2, d_pc, unsafe { nil }, 0.4, 3.5, unsafe { nil },
		unsafe { nil }, empty_l, d_out_c, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { &int(d_nf) }, stream) or { panic(err) }
	got_s2 := gop_download_bf16_buf(d_out_c, lat_elems, stream)
	gop_assert_parity(got_s2, ref_s2, 1e-3, 1e-3, 'flux_kv_step2_kv0_hit')
	assert kv_c.proj_hits == 2 && kv_c.kv0_hits == 1

	// In-place content mutation on same pointer must invalidate cache (Rule 33).
	mut mut_bf16 := []u16{len: txt_c_mut.len}
	for i, v in txt_c_mut {
		mut_bf16[i] = gop_f32_to_bf16(v)
	}
	assert cuda.memcpy_sync(d_tc, mut_bf16.data, u64(mut_bf16.len) * 2,
		cuda.cuda_memcpy_host_to_device) == 0
	prev_gen := kv_c.gen_id
	_ = gpu_sd_flux.gpu_flux_forward_core(mut gf, &fc, mut sc, 1, false, false, &kv_c, unsafe { nil },
		d_lat2, 4, 4, d_tc, unsafe { nil }, 2, d_pc, unsafe { nil }, 0.4, 3.5, unsafe { nil },
		unsafe { nil }, empty_l, d_out_c, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { &int(d_nf) }, stream) or { panic(err) }
	assert kv_c.gen_id != prev_gen && kv_c.proj_misses == 1
	// Restore original txt_c bytes.
	for i, v in txt_c {
		mut_bf16[i] = gop_f32_to_bf16(v)
	}
	assert cuda.memcpy_sync(d_tc, mut_bf16.data, u64(mut_bf16.len) * 2,
		cuda.cuda_memcpy_host_to_device) == 0

	// 2. Batched CFG bsz=2 vs sequential bsz=1 (equal txt_len and unequal txt_len).
	_ = gpu_flux_forward_into(mut gf, &fc, mut sc, d_lat0, 4, 4, d_tc, 2, d_pc, 0.6, 3.5,
		empty_l, d_ref_c, unsafe { &int(d_nf) }, stream) or { panic(err) }
	_ = gpu_flux_forward_into(mut gf, &fc, mut sc, d_lat0, 4, 4, d_tu, 2, d_pu, 0.6, 3.5,
		empty_l, d_ref_u, unsafe { &int(d_nf) }, stream) or { panic(err) }
	ref_cfg_c := gop_download_bf16_buf(d_ref_c, lat_elems, stream)
	ref_cfg_u := gop_download_bf16_buf(d_ref_u, lat_elems, stream)
	gpu_sd_flux.gpu_flux_forward_cfg_batched(mut gf, &fc, mut sc, &kv_c, &kv_u, d_lat0, 4, 4, d_tc,
		2, d_pc, d_tu, 2, d_pu, 0.6, 3.5, false, empty_l, d_out_c, d_out_u,
		unsafe { &int(d_nf) }, stream) or { panic(err) }
	gop_assert_parity(gop_download_bf16_buf(d_out_c, lat_elems, stream), ref_cfg_c, 1e-3, 1e-3,
		'flux_cfg_b2_cond')
	gop_assert_parity(gop_download_bf16_buf(d_out_u, lat_elems, stream), ref_cfg_u, 1e-3, 1e-3,
		'flux_cfg_b2_uncond')

	// Unequal txt_len fallback (cond=2, uncond=3).
	_ = gpu_flux_forward_into(mut gf, &fc, mut sc, d_lat0, 4, 4, d_tu3, 3, d_pu, 0.6, 3.5,
		empty_l, d_ref_u, unsafe { &int(d_nf) }, stream) or { panic(err) }
	ref_cfg_u3 := gop_download_bf16_buf(d_ref_u, lat_elems, stream)
	gpu_sd_flux.gpu_flux_forward_cfg_batched(mut gf, &fc, mut sc, &kv_c, &kv_u, d_lat0, 4, 4, d_tc,
		2, d_pc, d_tu3, 3, d_pu, 0.6, 3.5, false, empty_l, d_out_c, d_out_u,
		unsafe { &int(d_nf) }, stream) or { panic(err) }
	gop_assert_parity(gop_download_bf16_buf(d_out_u, lat_elems, stream), ref_cfg_u3, 1e-3, 1e-3,
		'flux_cfg_unequal_uncond')

	// 3. CUDA Graph capture & >= 2 replays (bsz=2 + PAG recapture).
	mut gr := gpu_sd_flux.GpuFluxStepGraph{}
	defer { gr.free_gpu(stream) }
	// Warm eager bsz=2 shape so scratch.arena and kv_c/kv_u are ready for capture.
	gpu_sd_flux.gpu_flux_forward_cfg_batched(mut gf, &fc, mut sc, &kv_c, &kv_u, d_lat0, 4, 4, d_tc,
		2, d_pc, d_tu, 2, d_pu, 0.8, 3.5, false, empty_l, d_ref_c, d_ref_u,
		unsafe { &int(d_nf) }, stream) or { panic(err) }
	gref_c0 := gop_download_bf16_buf(d_ref_c, lat_elems, stream)
	gref_u0 := gop_download_bf16_buf(d_ref_u, lat_elems, stream)
	gpu_sd_flux.gpu_flux_graph_step(mut gr, mut gf, &fc, mut sc, 2, false, &kv_c, &kv_u, d_lat0, 4, 4,
		d_tc, d_tu, 2, d_pc, d_pu, 0.8, 3.5, empty_l, d_out_c, d_out_u, unsafe { &int(d_nf) },
		stream) or { panic(err) }
	assert gr.captured && gr.replays == 1
	gop_assert_parity(gop_download_bf16_buf(d_out_c, lat_elems, stream), gref_c0, 1e-3, 1e-3,
		'flux_graph_r0_cond')
	gop_assert_parity(gop_download_bf16_buf(d_out_u, lat_elems, stream), gref_u0, 1e-3, 1e-3,
		'flux_graph_r0_uncond')

	// Replay with different latent, timestep, and guidance (must NOT recapture).
	prev_exec := gr.exec
	gpu_sd_flux.gpu_flux_graph_step(mut gr, mut gf, &fc, mut sc, 2, false, &kv_c, &kv_u, d_lat1, 4, 4,
		d_tc, d_tu, 2, d_pc, d_pu, 0.4, 2.0, empty_l, d_out_c, d_out_u, unsafe { &int(d_nf) },
		stream) or { panic(err) }
	assert gr.replays == 2 && gr.exec == prev_exec
	ggot_c1 := gop_download_bf16_buf(d_out_c, lat_elems, stream)
	ggot_u1 := gop_download_bf16_buf(d_out_u, lat_elems, stream)
	gpu_sd_flux.gpu_flux_forward_cfg_batched(mut gf, &fc, mut sc, &kv_c, &kv_u, d_lat1, 4, 4, d_tc,
		2, d_pc, d_tu, 2, d_pu, 0.4, 2.0, false, empty_l, d_ref_c, d_ref_u,
		unsafe { &int(d_nf) }, stream) or { panic(err) }
	gop_assert_parity(ggot_c1, gop_download_bf16_buf(d_ref_c, lat_elems, stream), 1e-3, 1e-3,
		'flux_graph_r1_cond')
	gop_assert_parity(ggot_u1, gop_download_bf16_buf(d_ref_u, lat_elems, stream), 1e-3, 1e-3,
		'flux_graph_r1_uncond')

	// 4. Mid-depth PAG perturbation produces finite non-zero delta & triggers graph recapture.
	gpu_sd_flux.gpu_flux_graph_step(mut gr, mut gf, &fc, mut sc, 2, true, &kv_c, &kv_u, d_lat1, 4, 4,
		d_tc, d_tu, 2, d_pc, d_pu, 0.4, 2.0, empty_l, d_out_c, d_out_u, unsafe { &int(d_nf) },
		stream) or { panic(err) }
	assert gr.replays == 1 && gr.pag_perturb_mid
	pag_c1 := gop_download_bf16_buf(d_out_c, lat_elems, stream)
	pag_delta := gop_l2_delta(pag_c1, ggot_c1, 'flux_pag_delta')
	eprintln('PARITY flux_pag_delta=${pag_delta:.6f}')
	assert pag_delta > 1e-4, 'flux PAG perturbation produced zero delta=${pag_delta}'
	// Regression: distinct fresh zero-initialized GpuFluxTextKvCache{} structs must succeed,
	// while true same-address aliasing for distinct contexts must fail closed.
	mut fkv_c := gpu_sd_flux.GpuFluxTextKvCache{}
	mut fkv_u := gpu_sd_flux.GpuFluxTextKvCache{}
	defer { fkv_c.free_gpu(stream); fkv_u.free_gpu(stream) }
	gpu_sd_flux.gpu_flux_forward_cfg_batched(mut gf, &fc, mut sc, &fkv_c, &fkv_u, d_lat0, 4, 4, d_tc,
		2, d_pc, d_tu, 2, d_pu, 0.6, 3.5, false, empty_l, d_out_c, d_out_u,
		unsafe { &int(d_nf) }, stream) or { panic('fresh distinct flux text_kv must succeed: ${err}') }
	mut fkv_alias_err := ''
	gpu_sd_flux.gpu_flux_forward_cfg_batched(mut gf, &fc, mut sc, &fkv_c, &fkv_c, d_lat0, 4, 4, d_tc,
		2, d_pc, d_tu, 2, d_pu, 0.6, 3.5, false, empty_l, d_out_c, d_out_u,
		unsafe { &int(d_nf) }, stream) or { fkv_alias_err = err.msg() }
	assert fkv_alias_err.contains('cannot alias'), 'flux same-address kv alias must fail closed (got: ${fkv_alias_err})'

	gpu_weights.flush_nonfinite_count(unsafe { &int(d_nf) }, 'test_flux_text_kv_cfg_graph_and_pag_gpu',
		stream) or { panic(err) }

	// Idempotent teardown.
	gr.free_gpu(stream)
	gr.free_gpu(stream)
	kv_c.free_gpu(stream)
	kv_c.free_gpu(stream)
	assert !gr.captured && gr.replays == 0 && !kv_c.valid && kv_c.gen_id == 0
}

// Scope: Differential parity for SD3.5 text KV cache (multi-step + hash invalidation),
//        batched CFG bsz=2 (equal + unequal txt_len), GpuSd35StepGraph (>=2 replays + ControlNet
//        rejection + teardown), and mid-depth PAG identity-attention perturbation.
// Invariants: rel_l2 < 1e-3 across all equivalence proofs; finite non-zero PAG delta; idempotent free_gpu.
fn test_sd35_text_kv_cfg_graph_and_pag_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	gop_warmup_cuda()
	stream := cuda.stream_create_non_blocking()
	mut stream_open := true
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	mut nf_open := true
	defer {
		if nf_open {
			cuda.free_device(d_nf)
		}
		if stream_open {
			release_diffusion_stream(stream)
		}
	}
	cfg := cpu_arch.Sd35Config{
		variant:               'tiny_sota'
		depth:                 2
		hidden_size:           16
		num_heads:             2
		head_dim:              8
		patch_size:            2
		in_channels:           4
		out_channels:          4
		joint_attention_dim:   12
		pooled_projection_dim: 8
		time_freq_dim:         8
		mlp_ratio:             2.0
		dual_attention_layers: [0]
		pos_embed_max_size:    16
		norm_eps:              1e-6
		qk_norm_eps:           1e-6
	}
	weights := gop_build_sd35_weights(cfg, 4101)
	mut gw := gpu_weights.GpuModelWeights{
		arch: .sd35
	}
	gop_upload_sd35_model(mut gw, &weights, cfg.head_dim, stream)
	defer { gpu_weights.free_gpu_weights(mut gw) }

	lat_elems := 4 * 4 * 4
	lat0 := gop_rand(5101, lat_elems, 0.45)
	lat1 := gop_rand(5102, lat_elems, 0.4)
	lat2 := gop_rand(5103, lat_elems, 0.35)
	ctx_c := gop_rand(5111, 3 * 12, 0.45)
	ctx_u := gop_rand(5112, 3 * 12, 0.35)
	ctx_u2 := gop_rand(5113, 2 * 12, 0.35)
	ctx_c_mut := gop_rand(5114, 3 * 12, 0.5)
	pool_c := gop_rand(5121, 8, 0.45)
	pool_u := gop_rand(5122, 8, 0.3)

	d_lat0 := gop_upload_bf16_buf(lat0, stream)
	d_lat1 := gop_upload_bf16_buf(lat1, stream)
	d_lat2 := gop_upload_bf16_buf(lat2, stream)
	d_cc := gop_upload_bf16_buf(ctx_c, stream)
	d_cu := gop_upload_bf16_buf(ctx_u, stream)
	d_cu2 := gop_upload_bf16_buf(ctx_u2, stream)
	d_pc := gop_upload_bf16_buf(pool_c, stream)
	d_pu := gop_upload_bf16_buf(pool_u, stream)
	d_out_c := cuda.malloc_device(u64(lat_elems) * 2) or { panic(err) }
	d_out_u := cuda.malloc_device(u64(lat_elems) * 2) or { panic(err) }
	d_ref_c := cuda.malloc_device(u64(lat_elems) * 2) or { panic(err) }
	d_ref_u := cuda.malloc_device(u64(lat_elems) * 2) or { panic(err) }
	defer {
		gop_free_ptrs([d_lat0, d_lat1, d_lat2, d_cc, d_cu, d_cu2, d_pc, d_pu, d_out_c, d_out_u,
			d_ref_c, d_ref_u])
	}

	mut scope := gpu_weights.GpuBufScope{}
	defer { scope.free_all() }
	mut kv_c := gpu_sd_flux.GpuSd35TextKvCache{}
	mut kv_u := gpu_sd_flux.GpuSd35TextKvCache{}
	defer {
		kv_c.free_gpu(stream)
		kv_u.free_gpu(stream)
	}

	// 1. Text KV cache parity across >= 2 steps + same-sigma latent reuse + hash invalidation.
	mk_sp := fn [d_nf] (d_lat voidptr, sig f32, d_ctx voidptr, tl int, d_pool voidptr, d_out voidptr, sf f32, pag bool, kv &gpu_sd_flux.GpuSd35TextKvCache) &gpu_sd_flux.GpuSd35ForwardParams {
		return &gpu_sd_flux.GpuSd35ForwardParams{
			d_latent: d_lat, width: 4, height: 4, sigma: sig, d_context: d_ctx, txt_len: tl,
			d_pooled: d_pool, d_out_vel: d_out, step_frac: sf, pag_perturb_mid: pag,
			text_kv: kv, d_nonfinite: unsafe { &int(d_nf) },
		}
	}
	gpu_weights.reset_nonfinite_count(unsafe { &int(d_nf) }, stream) or { panic(err) }
	gpu_sd_flux.gpu_sd35_forward_with_scope(&cfg, mut gw, mut scope, mk_sp(d_lat0, 0.8, d_cc, 3, d_pc, d_ref_c, 0.2, false, unsafe { nil }), stream) or { panic(err) }
	ref_s0 := gop_download_bf16_buf(d_ref_c, lat_elems, stream)
	gpu_sd_flux.gpu_sd35_forward_with_scope(&cfg, mut gw, mut scope, mk_sp(d_lat0, 0.8, d_cc, 3, d_pc, d_out_c, 0.2, false, &kv_c), stream) or { panic(err) }
	gop_assert_parity(gop_download_bf16_buf(d_out_c, lat_elems, stream), ref_s0, 1e-3, 1e-3, 'sd35_kv_step0_miss')
	assert kv_c.proj_misses == 1 && kv_c.kv0_misses == 1

	gpu_sd_flux.gpu_sd35_forward_with_scope(&cfg, mut gw, mut scope, mk_sp(d_lat1, 0.4, d_cc, 3, d_pc, d_ref_c, 0.6, false, unsafe { nil }), stream) or { panic(err) }
	ref_s1 := gop_download_bf16_buf(d_ref_c, lat_elems, stream)
	gpu_sd_flux.gpu_sd35_forward_with_scope(&cfg, mut gw, mut scope, mk_sp(d_lat1, 0.4, d_cc, 3, d_pc, d_out_c, 0.6, false, &kv_c), stream) or { panic(err) }
	gop_assert_parity(gop_download_bf16_buf(d_out_c, lat_elems, stream), ref_s1, 1e-3, 1e-3, 'sd35_kv_step1_proj_hit_sigma_change')
	assert kv_c.proj_hits == 1 && kv_c.kv0_misses == 2

	gpu_sd_flux.gpu_sd35_forward_with_scope(&cfg, mut gw, mut scope, mk_sp(d_lat2, 0.4, d_cc, 3, d_pc, d_ref_c, 0.6, false, unsafe { nil }), stream) or { panic(err) }
	ref_s2 := gop_download_bf16_buf(d_ref_c, lat_elems, stream)
	gpu_sd_flux.gpu_sd35_forward_with_scope(&cfg, mut gw, mut scope, mk_sp(d_lat2, 0.4, d_cc, 3, d_pc, d_out_c, 0.6, false, &kv_c), stream) or { panic(err) }
	gop_assert_parity(gop_download_bf16_buf(d_out_c, lat_elems, stream), ref_s2, 1e-3, 1e-3, 'sd35_kv_step2_kv0_hit')
	assert kv_c.proj_hits == 2 && kv_c.kv0_hits == 1

	// In-place content mutation on same pointer must invalidate cache.
	mut mut_bf16 := []u16{len: ctx_c_mut.len}
	for i, v in ctx_c_mut { mut_bf16[i] = gop_f32_to_bf16(v) }
	assert cuda.memcpy_sync(d_cc, mut_bf16.data, u64(mut_bf16.len) * 2, cuda.cuda_memcpy_host_to_device) == 0
	prev_gen := kv_c.gen_id
	gpu_sd_flux.gpu_sd35_forward_with_scope(&cfg, mut gw, mut scope, mk_sp(d_lat2, 0.4, d_cc, 3, d_pc, d_out_c, 0.6, false, &kv_c), stream) or { panic(err) }
	assert kv_c.gen_id != prev_gen && kv_c.proj_misses == 1
	for i, v in ctx_c { mut_bf16[i] = gop_f32_to_bf16(v) }
	assert cuda.memcpy_sync(d_cc, mut_bf16.data, u64(mut_bf16.len) * 2, cuda.cuda_memcpy_host_to_device) == 0

	// 2. Batched CFG bsz=2 vs sequential bsz=1 (equal + unequal txt_len).
	gpu_sd_flux.gpu_sd35_forward_with_scope(&cfg, mut gw, mut scope, mk_sp(d_lat0, 0.6, d_cc, 3, d_pc, d_ref_c, 0.4, false, unsafe { nil }), stream) or { panic(err) }
	gpu_sd_flux.gpu_sd35_forward_with_scope(&cfg, mut gw, mut scope, mk_sp(d_lat0, 0.6, d_cu, 3, d_pu, d_ref_u, 0.4, false, unsafe { nil }), stream) or { panic(err) }
	ref_cfg_c := gop_download_bf16_buf(d_ref_c, lat_elems, stream)
	ref_cfg_u := gop_download_bf16_buf(d_ref_u, lat_elems, stream)
	p_cb := mk_sp(d_lat0, 0.6, d_cc, 3, d_pc, d_out_c, 0.4, false, &kv_c)
	gpu_sd_flux.gpu_sd35_forward_cfg_batched(&cfg, mut gw, mut scope, p_cb, d_cu, 3, d_pu, d_out_u, &kv_u, stream) or { panic(err) }
	gop_assert_parity(gop_download_bf16_buf(d_out_c, lat_elems, stream), ref_cfg_c, 1e-3, 1e-3, 'sd35_cfg_b2_cond')
	gop_assert_parity(gop_download_bf16_buf(d_out_u, lat_elems, stream), ref_cfg_u, 1e-3, 1e-3, 'sd35_cfg_b2_uncond')

	// Unequal txt_len fallback (cond=3, uncond=2).
	gpu_sd_flux.gpu_sd35_forward_with_scope(&cfg, mut gw, mut scope, mk_sp(d_lat0, 0.6, d_cu2, 2, d_pu, d_ref_u, 0.4, false, unsafe { nil }), stream) or { panic(err) }
	ref_cfg_u2 := gop_download_bf16_buf(d_ref_u, lat_elems, stream)
	gpu_sd_flux.gpu_sd35_forward_cfg_batched(&cfg, mut gw, mut scope, p_cb, d_cu2, 2, d_pu, d_out_u, &kv_u, stream) or { panic(err) }
	gop_assert_parity(gop_download_bf16_buf(d_out_u, lat_elems, stream), ref_cfg_u2, 1e-3, 1e-3, 'sd35_cfg_unequal_uncond')

	// 3. CUDA Graph capture & >= 2 replays (bsz=2 + PAG recapture + ControlNet reject).
	mut gr := gpu_sd_flux.GpuSd35StepGraph{}
	defer { gr.free_gpu(stream) }
	gpu_sd_flux.gpu_sd35_forward_cfg_batched(&cfg, mut gw, mut scope, mk_sp(d_lat0, 0.8, d_cc, 3, d_pc, d_ref_c, 0.2, false, &kv_c), d_cu, 3, d_pu, d_ref_u, &kv_u, stream) or { panic(err) }
	gref_c0 := gop_download_bf16_buf(d_ref_c, lat_elems, stream)
	gref_u0 := gop_download_bf16_buf(d_ref_u, lat_elems, stream)

	gpu_sd_flux.gpu_sd35_graph_step(mut gr, &cfg, mut gw, mut scope, 2, mk_sp(d_lat0, 0.8, d_cc, 3, d_pc, d_out_c, 0.2, false, &kv_c), d_cu, d_pu, d_out_u, &kv_u, stream) or { panic(err) }
	assert gr.captured && gr.replays == 1
	gop_assert_parity(gop_download_bf16_buf(d_out_c, lat_elems, stream), gref_c0, 1e-3, 1e-3, 'sd35_graph_r0_cond')
	gop_assert_parity(gop_download_bf16_buf(d_out_u, lat_elems, stream), gref_u0, 1e-3, 1e-3, 'sd35_graph_r0_uncond')

	prev_exec := gr.exec
	gpu_sd_flux.gpu_sd35_graph_step(mut gr, &cfg, mut gw, mut scope, 2, mk_sp(d_lat1, 0.4, d_cc, 3, d_pc, d_out_c, 0.6, false, &kv_c), d_cu, d_pu, d_out_u, &kv_u, stream) or { panic(err) }
	assert gr.replays == 2 && gr.exec == prev_exec
	ggot_c1 := gop_download_bf16_buf(d_out_c, lat_elems, stream)
	ggot_u1 := gop_download_bf16_buf(d_out_u, lat_elems, stream)
	gpu_sd_flux.gpu_sd35_forward_cfg_batched(&cfg, mut gw, mut scope, mk_sp(d_lat1, 0.4, d_cc, 3, d_pc, d_ref_c, 0.6, false, &kv_c), d_cu, 3, d_pu, d_ref_u, &kv_u, stream) or { panic(err) }
	gop_assert_parity(ggot_c1, gop_download_bf16_buf(d_ref_c, lat_elems, stream), 1e-3, 1e-3, 'sd35_graph_r1_cond')
	gop_assert_parity(ggot_u1, gop_download_bf16_buf(d_ref_u, lat_elems, stream), 1e-3, 1e-3, 'sd35_graph_r1_uncond')

	// ControlNet rejected inside graph capture.
	mut cn_rejected := false
	gpu_sd_flux.gpu_sd35_graph_step(mut gr, &cfg, mut gw, mut scope, 1, &gpu_sd_flux.GpuSd35ForwardParams{
		d_latent: d_lat1, width: 4, height: 4, sigma: 0.4, d_context: d_cc, txt_len: 3,
		d_pooled: d_pc, d_out_vel: d_out_c, step_frac: 0.6, d_nonfinite: unsafe { &int(d_nf) },
		control_units: [core.ControlNetUnit{ model: 'cn_edge', weight: 0.5, guidance_start: 0.0, guidance_end: 1.0 }],
	}, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, stream) or { cn_rejected = true }
	assert cn_rejected, 'sd35 graph capture must reject dynamic ControlNet'

	// 4. Mid-depth PAG perturbation produces finite non-zero delta & triggers graph recapture.
	gpu_sd_flux.gpu_sd35_graph_step(mut gr, &cfg, mut gw, mut scope, 2, mk_sp(d_lat1, 0.4, d_cc, 3, d_pc, d_out_c, 0.6, true, &kv_c), d_cu, d_pu, d_out_u, &kv_u, stream) or { panic(err) }
	assert gr.replays == 1 && gr.pag_perturb_mid
	pag_c1 := gop_download_bf16_buf(d_out_c, lat_elems, stream)
	pag_delta := gop_l2_delta(pag_c1, ggot_c1, 'sd35_pag_delta')
	eprintln('PARITY sd35_pag_delta=${pag_delta:.6f}')
	assert pag_delta > 1e-4, 'sd35 PAG perturbation produced zero delta=${pag_delta}'
	// Regression: distinct fresh zero-initialized GpuSd35TextKvCache{} structs must succeed,
	// while true same-address aliasing for distinct contexts must fail closed.
	mut skv_c := gpu_sd_flux.GpuSd35TextKvCache{}
	mut skv_u := gpu_sd_flux.GpuSd35TextKvCache{}
	defer { skv_c.free_gpu(stream); skv_u.free_gpu(stream) }
	gpu_sd_flux.gpu_sd35_forward_cfg_batched(&cfg, mut gw, mut scope, mk_sp(d_lat0, 0.6, d_cc, 3, d_pc, d_out_c, 0.4, false, &skv_c), d_cu, 3, d_pu, d_out_u, &skv_u, stream) or { panic('fresh distinct sd35 text_kv must succeed: ${err}') }
	mut skv_alias_err := ''
	gpu_sd_flux.gpu_sd35_forward_cfg_batched(&cfg, mut gw, mut scope, mk_sp(d_lat0, 0.6, d_cc, 3, d_pc, d_out_c, 0.4, false, &skv_c), d_cu, 3, d_pu, d_out_u, &skv_c, stream) or { skv_alias_err = err.msg() }
	assert skv_alias_err.contains('cannot alias'), 'sd35 same-address kv alias must fail closed (got: ${skv_alias_err})'

	gpu_weights.flush_nonfinite_count(unsafe { &int(d_nf) }, 'test_sd35_text_kv_cfg_graph_and_pag_gpu',
		stream) or { panic(err) }

	// Idempotent teardown.
	gr.free_gpu(stream)
	gr.free_gpu(stream)
	kv_c.free_gpu(stream)
	kv_c.free_gpu(stream)
	assert !gr.captured && gr.replays == 0 && !kv_c.valid && kv_c.gen_id == 0
}
