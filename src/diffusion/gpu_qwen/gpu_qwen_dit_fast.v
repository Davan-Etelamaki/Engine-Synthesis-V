module gpu_qwen

import cuda
import diffusion.core
import diffusion.cpu_arch
import diffusion.gpu_weights

// GpuQwenStepGraph owns a request-local CUDA Graph capturing the steady Qwen-Image
// DiT denoising step (fixed persistent arena addresses + pre-populated prefix KV).
// Strictly per-request: always release via free() (defer) before request exit.
pub struct GpuQwenStepGraph {
pub mut:
	graph                cuda.Graph
	exec                 cuda.GraphExec
	captured             bool
	stream               cuda.Stream
	kv_cond_ptr          voidptr
	kv_uncond_ptr        voidptr
	kv_cond_gen          u64
	kv_uncond_gen        u64
	dit_weights_ptr      voidptr
	d_nonfinite_ptr      voidptr
	has_ctrl             bool
	lat_h                int
	lat_w                int
	cond_len             int
	bsz                  int
	lora_epoch           u64
	lat_bytes            u64
	scratch_in_lat       i64
	scratch_out_lat      i64
	scratch_in_p         i64
	scratch_out_p        i64
	scratch_img_tok      i64
	scratch_mlp          i64
	scratch_hidden       int
	scratch_sinu_dim     int
	attn_backend         core.AttentionBackend = .fa3_bf16
	use_hadamard         bool
	pag_perturb_blk      int = -1
	scratch_x_ptr        voidptr
	scratch_proj_ptr     voidptr
	scratch_lat_bf16_ptr voidptr
	scratch_out_lat_ptr  voidptr
	d_lat_in             voidptr
	d_cond_out           voidptr
	d_uncond_out         voidptr
	replays              u64
}

// free syncs the capture stream (when set), destroys the captured CUDA Graph/GraphExec
// pair, and frees the fixed request-local input/output device buffers. Idempotent.
pub fn (mut g GpuQwenStepGraph) free() {
	if g.stream != unsafe { nil } {
		core.sync_stream_log(g.stream, 'GpuQwenStepGraph.free')
		g.stream = unsafe { nil }
	}
	cuda.graph_destroy_pair(g.graph, g.exec)
	g.graph = unsafe { nil }
	g.exec = unsafe { nil }
	if g.d_lat_in != unsafe { nil } {
		cuda.free_device(g.d_lat_in)
		g.d_lat_in = unsafe { nil }
	}
	if g.d_cond_out != unsafe { nil } {
		cuda.free_device(g.d_cond_out)
		g.d_cond_out = unsafe { nil }
	}
	if g.d_uncond_out != unsafe { nil } {
		cuda.free_device(g.d_uncond_out)
		g.d_uncond_out = unsafe { nil }
	}
	g.captured = false
	g.kv_cond_ptr = unsafe { nil }
	g.kv_uncond_ptr = unsafe { nil }
	g.kv_cond_gen = 0
	g.kv_uncond_gen = 0
	g.dit_weights_ptr = unsafe { nil }
	g.d_nonfinite_ptr = unsafe { nil }
	g.has_ctrl = false
	g.lat_h = 0
	g.lat_w = 0
	g.cond_len = 0
	g.bsz = 0
	g.lora_epoch = 0
	g.lat_bytes = 0
	g.scratch_in_lat = 0
	g.scratch_out_lat = 0
	g.scratch_in_p = 0
	g.scratch_out_p = 0
	g.scratch_img_tok = 0
	g.scratch_mlp = 0
	g.scratch_hidden = 0
	g.scratch_sinu_dim = 0
	g.attn_backend = .fa3_bf16
	g.use_hadamard = false
	g.pag_perturb_blk = -1
	g.replays = 0
}

fn qwen_dit_cache_matches(c &GpuQwenPrefixKvCache, cfg &cpu_arch.QwenDitConfig, cond_ptr voidptr, cond_len int, cond_hash u64, lora_epoch u64) bool {
	return c.valid && c.cond_ptr == cond_ptr && c.cond_len == cond_len
		&& c.cond_hash == cond_hash && c.num_layers == cfg.num_layers
		&& c.hidden_size == cfg.hidden_size && c.lora_epoch == lora_epoch
		&& c.k_prefix.len == cfg.num_layers && c.v_prefix.len == cfg.num_layers
}

fn qwen_dit_cache_meta_matches(c &GpuQwenPrefixKvCache, cfg &cpu_arch.QwenDitConfig, cond_len int, lora_epoch u64) bool {
	return c.valid && c.gen_id != 0 && c.cond_len == cond_len
		&& c.num_layers == cfg.num_layers && c.hidden_size == cfg.hidden_size
		&& c.lora_epoch == lora_epoch && c.k_prefix.len == cfg.num_layers
		&& c.v_prefix.len == cfg.num_layers
}

// qwen_dit_forward_cfg_batched_with_hash avoids per-step conditioning D2H hashing
// using precomputed 64-bit hashes and supports deferred end-of-stage finite flush.
pub fn qwen_dit_forward_cfg_batched_with_hash(mut dit_weights gpu_weights.GpuModelWeights, cfg &cpu_arch.QwenDitConfig, d_latent_f32 voidptr, lat_h int, lat_w int, sigma f32, d_cond_bf16 voidptr, cond_len int, cond_hash u64, d_uncond_bf16 voidptr, uncond_hash u64, mut kv_cond GpuQwenPrefixKvCache, mut kv_uncond GpuQwenPrefixKvCache, use_prefix_kv bool, defer_finite_flush bool, loras map[string][]gpu_weights.GpuLoraAdapter, lora_epoch u64, ctrl &GpuQwenDitControlInput, d_cond_vel_out voidptr, d_uncond_vel_out voidptr, d_nonfinite &int, stream cuda.Stream) ! {
	if use_prefix_kv {
		if !qwen_dit_cache_matches(&kv_cond, cfg, d_cond_bf16, cond_len, cond_hash, lora_epoch) {
			kv_cond.free()
			kv_cond = gpu_qwen_dit_build_prefix_kv(mut dit_weights, cfg, d_cond_bf16, cond_len,
				loras, lora_epoch, d_nonfinite, stream)!
		}
		if !qwen_dit_cache_matches(&kv_uncond, cfg, d_uncond_bf16, cond_len, uncond_hash,
			lora_epoch) {
			kv_uncond.free()
			kv_uncond = gpu_qwen_dit_build_prefix_kv(mut dit_weights, cfg, d_uncond_bf16,
				cond_len, loras, lora_epoch, d_nonfinite, stream)!
		}
		mut unc_ptr := &kv_uncond
		qwen_dit_forward_core(mut dit_weights, cfg, d_latent_f32, lat_h, lat_w, sigma,
			cond_len, mut kv_cond, mut unc_ptr, 2, false, defer_finite_flush, loras, ctrl,
			d_cond_vel_out, d_uncond_vel_out, d_nonfinite, stream)!
		return
	}
	mut tmp_c := gpu_qwen_dit_build_prefix_kv(mut dit_weights, cfg, d_cond_bf16, cond_len,
		loras, lora_epoch, d_nonfinite, stream)!
	defer { tmp_c.free() }
	mut tmp_u := gpu_qwen_dit_build_prefix_kv(mut dit_weights, cfg, d_uncond_bf16, cond_len,
		loras, lora_epoch, d_nonfinite, stream)!
	defer { tmp_u.free() }
	mut unc_ptr := &tmp_u
	qwen_dit_forward_core(mut dit_weights, cfg, d_latent_f32, lat_h, lat_w, sigma, cond_len,
		mut tmp_c, mut unc_ptr, 2, false, defer_finite_flush, loras, ctrl, d_cond_vel_out,
		d_uncond_vel_out, d_nonfinite, stream)!
}

// gpu_qwen_dit_graph_step captures (on first call for a request shape) and replays
// the steady Qwen-Image DiT denoising step inside a request-local CUDA Graph.
// Updates d_lat_in (via D2D memcpy_async) and d_sinu (for the current step's sigma)
// before each graph launch so every step uses exact runtime inputs with zero stale state.
// Requires pre-warmed kv_cond (and kv_uncond when bsz==2) and warmed tensor cache/arena.
pub fn gpu_qwen_dit_graph_step(mut g GpuQwenStepGraph, mut dit_weights gpu_weights.GpuModelWeights, cfg &cpu_arch.QwenDitConfig, d_latent_f32 voidptr, lat_h int, lat_w int, sigma f32, cond_len int, mut kv_cond GpuQwenPrefixKvCache, mut kv_uncond &GpuQwenPrefixKvCache, bsz int, loras map[string][]gpu_weights.GpuLoraAdapter, lora_epoch u64, ctrl &GpuQwenDitControlInput, d_cond_vel_out voidptr, d_uncond_vel_out voidptr, d_nonfinite &int, stream cuda.Stream) ! {
	cfg.validate()!
	if bsz != 1 && bsz != 2 {
		return error('gpu_qwen_dit_graph_step: invalid bsz=${bsz} (expected 1 or 2)')
	}
	if d_latent_f32 == unsafe { nil } || d_cond_vel_out == unsafe { nil }
		|| d_nonfinite == unsafe { nil } {
		return error('gpu_qwen_dit_graph_step: required device pointers must be non-nil')
	}
	if bsz == 2 && (kv_uncond == unsafe { nil } || d_uncond_vel_out == unsafe { nil }) {
		return error('gpu_qwen_dit_graph_step: bsz=2 requires non-nil kv_uncond and d_uncond_vel_out')
	}
	if !core.is_finite_f32(sigma) {
		return error('gpu_qwen_dit_graph_step: non-finite sigma=${sigma}')
	}
	if !qwen_dit_cache_meta_matches(&kv_cond, cfg, cond_len, lora_epoch) {
		return error('gpu_qwen_dit_graph_step: kv_cond must be pre-populated for cond_len=${cond_len} lora_epoch=${lora_epoch}')
	}
	if bsz == 2 && !qwen_dit_cache_meta_matches(kv_uncond, cfg, cond_len, lora_epoch) {
		return error('gpu_qwen_dit_graph_step: kv_uncond must be pre-populated for cond_len=${cond_len} lora_epoch=${lora_epoch}')
	}
	ps := cfg.patch_size
	ph := lat_h / ps
	pw := lat_w / ps
	img_len := ph * pw
	rows := bsz * img_len
	in_lat_elems := i64(cfg.in_channels) * i64(lat_h) * i64(lat_w)
	out_lat_elems := i64(cfg.out_channels) * i64(lat_h) * i64(lat_w) * i64(bsz)
	in_patch_elems := i64(img_len) * i64(cfg.in_channels * ps * ps)
	out_patch_elems := i64(img_len) * i64(cfg.out_channels * ps * ps) * i64(bsz)
	img_tok_elems := i64(rows) * i64(cfg.hidden_size)
	mlp_elems := i64(rows) * i64(cfg.intermediate_size)
	sinu_dim := qwen_dit_sinu_dim(&dit_weights, cfg)
	blk_mod_cap := if cfg.arch == .qwen_image_v1 {
		6 * cfg.hidden_size
	} else {
		4 * cfg.hidden_size
	}

	sc_ok := kv_cond.scratch.d_lat_bf16 != unsafe { nil }
		&& kv_cond.scratch.d_sinu != unsafe { nil }
		&& kv_cond.scratch.d_t_val != unsafe { nil } && kv_cond.scratch.bsz == bsz
		&& kv_cond.scratch.in_lat == in_lat_elems && kv_cond.scratch.out_lat == out_lat_elems
		&& kv_cond.scratch.in_patch == in_patch_elems
		&& kv_cond.scratch.out_patch == out_patch_elems
		&& kv_cond.scratch.img_tok == img_tok_elems && kv_cond.scratch.mlp == mlp_elems
		&& kv_cond.scratch.hidden == cfg.hidden_size && kv_cond.scratch.sinu_dim == sinu_dim
		&& kv_cond.scratch.blk_mod_cap == blk_mod_cap
	if !sc_ok {
		return error('gpu_qwen_dit_graph_step: scratch arena must be pre-warmed with exact shape for bsz=${bsz} before capture')
	}
	if bsz == 1 && (kv_cond.d_k_all == unsafe { nil } || kv_cond.d_v_all == unsafe { nil }
		|| kv_cond.k_prefix.len != cfg.num_layers || kv_cond.v_prefix.len != cfg.num_layers
		|| kv_cond.kv_lat_h != lat_h || kv_cond.kv_lat_w != lat_w || kv_cond.kv_patch_size != ps) {
		return error('gpu_qwen_dit_graph_step: kv_cond.d_k_all/d_v_all must be pre-warmed for ${lat_w}x${lat_h} before capture')
	}
	if bsz == 2 && (kv_cond.d_k_b2_all == unsafe { nil } || kv_cond.d_v_b2_all == unsafe { nil }
		|| kv_cond.k_prefix.len != cfg.num_layers || kv_cond.v_prefix.len != cfg.num_layers
		|| kv_uncond.k_prefix.len != cfg.num_layers || kv_uncond.v_prefix.len != cfg.num_layers
		|| kv_cond.b2_uncond_gen != kv_uncond.gen_id || kv_cond.b2_lat_h != lat_h
		|| kv_cond.b2_lat_w != lat_w || kv_cond.b2_patch_size != ps) {
		return error('gpu_qwen_dit_graph_step: kv_cond.d_k_b2_all/d_v_b2_all must be pre-warmed for ${lat_w}x${lat_h} before capture')
	}
	pos_ok := kv_cond.d_img_pos != unsafe { nil } && kv_cond.pos_prefix_len == cond_len
		&& kv_cond.pos_lat_h == lat_h && kv_cond.pos_lat_w == lat_w
		&& kv_cond.pos_patch_size == ps
	if !pos_ok {
		return error('gpu_qwen_dit_graph_step: kv_cond.d_img_pos must be pre-warmed for cond_len=${cond_len} ${lat_w}x${lat_h} before capture')
	}
	if bsz == 2 && (kv_cond.d_img_pos_b2 == unsafe { nil } || kv_cond.pos_b2_lat_h != lat_h
		|| kv_cond.pos_b2_lat_w != lat_w || kv_cond.pos_b2_patch != ps) {
		return error('gpu_qwen_dit_graph_step: kv_cond.d_img_pos_b2 must be pre-warmed for ${lat_w}x${lat_h} before capture')
	}
	lat_bytes := core.checked_mul_u64(u64(in_lat_elems), u64(sizeof(f32)))!
	has_ctrl := ctrl != unsafe { nil }
		&& (ctrl.block_residuals.len > 0 || ctrl.fun_ctrl_weights != unsafe { nil })
	if has_ctrl {
		return error('gpu_qwen_dit_graph_step: ControlNet dynamic residuals are rejected inside CUDA Graph capture')
	}
	kv_c_ptr := voidptr(&kv_cond)
	kv_u_ptr := voidptr(kv_uncond)
	kv_u_gen := if bsz == 2 { kv_uncond.gen_id } else { u64(0) }
	dw_ptr := voidptr(&dit_weights)
	nf_ptr := voidptr(d_nonfinite)

	shape_match := g.captured && g.kv_cond_ptr == kv_c_ptr && g.kv_uncond_ptr == kv_u_ptr
		&& g.kv_cond_gen == kv_cond.gen_id && g.kv_uncond_gen == kv_u_gen
		&& g.dit_weights_ptr == dw_ptr && g.d_nonfinite_ptr == nf_ptr
		&& g.has_ctrl == has_ctrl
		&& g.scratch_in_lat == in_lat_elems && g.scratch_out_lat == out_lat_elems
		&& g.scratch_in_p == in_patch_elems && g.scratch_out_p == out_patch_elems
		&& g.scratch_img_tok == img_tok_elems && g.scratch_mlp == mlp_elems
		&& g.scratch_hidden == cfg.hidden_size && g.scratch_sinu_dim == sinu_dim
		&& g.attn_backend == kv_cond.attn_backend && g.use_hadamard == kv_cond.use_hadamard
		&& g.pag_perturb_blk == kv_cond.pag_perturb_blk
		&& g.scratch_x_ptr == kv_cond.scratch.d_x
		&& g.scratch_proj_ptr == kv_cond.scratch.d_proj
		&& g.scratch_lat_bf16_ptr == kv_cond.scratch.d_lat_bf16
		&& g.scratch_out_lat_ptr == kv_cond.scratch.d_out_lat
		&& g.lat_h == lat_h && g.lat_w == lat_w && g.cond_len == cond_len && g.bsz == bsz
		&& g.lora_epoch == lora_epoch && g.lat_bytes == lat_bytes
	if !shape_match {
		g.free()
		g.stream = stream
		g.d_lat_in = cuda.malloc_device(lat_bytes)!
		g.d_cond_out = cuda.malloc_device(lat_bytes) or {
			g.free()
			return err
		}
		if bsz == 2 {
			g.d_uncond_out = cuda.malloc_device(lat_bytes) or {
				g.free()
				return err
			}
		}
		g.kv_cond_ptr = kv_c_ptr
		g.kv_uncond_ptr = kv_u_ptr
		g.kv_cond_gen = kv_cond.gen_id
		g.kv_uncond_gen = kv_u_gen
		g.dit_weights_ptr = dw_ptr
		g.d_nonfinite_ptr = nf_ptr
		g.has_ctrl = has_ctrl
		g.scratch_in_lat = in_lat_elems
		g.scratch_out_lat = out_lat_elems
		g.scratch_in_p = in_patch_elems
		g.scratch_out_p = out_patch_elems
		g.scratch_img_tok = img_tok_elems
		g.scratch_mlp = mlp_elems
		g.scratch_hidden = cfg.hidden_size
		g.scratch_sinu_dim = sinu_dim
		g.attn_backend = kv_cond.attn_backend
		g.use_hadamard = kv_cond.use_hadamard
		g.pag_perturb_blk = kv_cond.pag_perturb_blk
		g.scratch_x_ptr = kv_cond.scratch.d_x
		g.scratch_proj_ptr = kv_cond.scratch.d_proj
		g.scratch_lat_bf16_ptr = kv_cond.scratch.d_lat_bf16
		g.scratch_out_lat_ptr = kv_cond.scratch.d_out_lat
		g.lat_h = lat_h
		g.lat_w = lat_w
		g.cond_len = cond_len
		g.bsz = bsz
		g.lora_epoch = lora_epoch
		g.lat_bytes = lat_bytes

		// Update fixed step inputs outside capture so every replay takes fresh latent & sigma.
		qwen_dit_checked_ok(cuda.memcpy_async(g.d_lat_in, d_latent_f32, lat_bytes,
			cuda.cuda_memcpy_device_to_device, stream), 'graph.init_lat_copy')!
		qwen_dit_write_sinu(cfg.arch, sigma, kv_cond.scratch.d_t_val,
			kv_cond.scratch.h_t_pinned, kv_cond.scratch.d_sinu, sinu_dim, stream)!
		qwen_dit_checked_ok(cuda.stream_synchronize(stream), 'graph.pre_capture_sync')!

		rc_begin := cuda.stream_begin_capture(stream)
		if rc_begin != 0 {
			g.free()
			return error('gpu_qwen_dit_graph_step: stream_begin_capture failed rc=${rc_begin}')
		}
		qwen_dit_forward_core(mut dit_weights, cfg, g.d_lat_in, lat_h, lat_w, sigma, cond_len,
			mut kv_cond, mut kv_uncond, bsz, true, true, loras, ctrl, g.d_cond_out,
			g.d_uncond_out, d_nonfinite, stream) or {
			mut tmp_gr := cuda.Graph(unsafe { nil })
			mut tmp_ex := cuda.GraphExec(unsafe { nil })
			rc_abort := cuda.stream_end_capture_and_instantiate(stream, &tmp_gr, &tmp_ex)
			cuda.graph_destroy_pair(tmp_gr, tmp_ex)
			g.free()
			return error('gpu_qwen_dit_graph_step: capture body failed (${err}; abort_rc=${rc_abort})')
		}
		mut gr := cuda.Graph(unsafe { nil })
		mut ex := cuda.GraphExec(unsafe { nil })
		rc_end := cuda.stream_end_capture_and_instantiate(stream, &gr, &ex)
		if rc_end != 0 {
			g.free()
			return error('gpu_qwen_dit_graph_step: stream_end_capture_and_instantiate failed rc=${rc_end}')
		}
		g.graph = gr
		g.exec = ex
		g.captured = true
	} else {
		qwen_dit_checked_ok(cuda.memcpy_async(g.d_lat_in, d_latent_f32, lat_bytes,
			cuda.cuda_memcpy_device_to_device, stream), 'graph.lat_update')!
		qwen_dit_write_sinu(cfg.arch, sigma, kv_cond.scratch.d_t_val,
			kv_cond.scratch.h_t_pinned, kv_cond.scratch.d_sinu, sinu_dim, stream)!
	}

	rc_launch := cuda.graph_launch(g.exec, stream)
	if rc_launch != 0 {
		return error('gpu_qwen_dit_graph_step: graph_launch failed rc=${rc_launch}')
	}
	// Deferred finite-check: caller resets d_nonfinite before stage and flushes once at end-of-stage.
	g.replays++
	qwen_dit_checked_ok(cuda.memcpy_async(d_cond_vel_out, g.d_cond_out, lat_bytes,
		cuda.cuda_memcpy_device_to_device, stream), 'graph.cond_out_copy')!
	if bsz == 2 {
		qwen_dit_checked_ok(cuda.memcpy_async(d_uncond_vel_out, g.d_uncond_out, lat_bytes,
			cuda.cuda_memcpy_device_to_device, stream), 'graph.uncond_out_copy')!
	}
}
