// Device-resident Qwen-Image denoising stage runner:
//   - GpuStageLatent keeps latents strictly on device across stages -> VAE decode
//   - GpuBufScope manages all per-stage device buffers (zero leak, zero churn)
//   - GPU kernels for EDM preconditioning, DDIM x0->eps, inpaint blending, and
//     device-resident cache buffers (TeaCache/FBCache/TaylorSeer/DeepCache)
//   - Batched CFG wired into Heun step 2; CUDA Graph replay enabled for any patch_size >= 1
//   - Deferred end-of-stage non-finite check (single flush per stage)
module gpu_pipeline

import cuda
import math
import diffusion.core
import diffusion.gpu_qwen
import diffusion.gpu_weights
import diffusion.guidance
import diffusion.imaging

// GpuStageLatent represents a device-resident FP32 latent [1, z_dim, h, w].
// Ownership of ptr transfers cleanly between stages and into VAE decode.
struct GpuStageLatent {
mut:
	ptr   voidptr
	elems int
	h     int
	w     int
}

const qp_h2d_ring_slots = 2

$if cuda ? {
const qp_pinned_dma_threshold_bytes = u64(1024 * 1024)
const qp_vmemcpy_chunk_bytes = u64(512 * 1024 * 1024)
const qp_h2d_max_overalloc_bytes = u64(64 * 1024 * 1024)
}

struct QpPinnedH2dSlot {
mut:
	ptr     voidptr
	cap     u64
	ev      cuda.Event
	has_ev  bool
	pending bool
	stream  cuda.Stream
}

// QpPinnedH2dStage owns a reusable 2-slot pinned host ring for async H2D uploads.
// Heap-backed and pointer-owned: never copy by value; call free() on teardown.
@[heap]
struct QpPinnedH2dStage {
mut:
	slots   [2]QpPinnedH2dSlot
	cursor  int
	allocs  u64
	reuses  u64
	uploads u64
}

fn new_qp_pinned_h2d_stage() &QpPinnedH2dStage {
	return &QpPinnedH2dStage{}
}

$if cuda ? {
fn qp_copy_host_bytes(dst voidptr, src voidptr, nbytes u64) {
	mut off := u64(0)
	for off < nbytes {
		rem := nbytes - off
		chunk := if rem > qp_vmemcpy_chunk_bytes { qp_vmemcpy_chunk_bytes } else { rem }
		unsafe {
			vmemcpy(voidptr(u64(dst) + off), voidptr(u64(src) + off), int(chunk))
		}
		off += chunk
	}
}
}

// sync_slot_strict awaits DMA completion on slot idx. Keeps pending = true if
// both event and stream sync fail so pinned host memory is never overwritten or freed in flight.
fn (mut s QpPinnedH2dStage) sync_slot_strict(idx int) ! {
	if idx < 0 || idx >= qp_h2d_ring_slots || !s.slots[idx].pending {
		return
	}
	$if cuda ? {
		if s.slots[idx].has_ev {
			ev_rc := cuda.event_synchronize(s.slots[idx].ev)
			if ev_rc == 0 {
				s.slots[idx].pending = false
				return
			}
			st_rc := cuda.stream_synchronize(s.slots[idx].stream)
			if st_rc == 0 {
				s.slots[idx].pending = false
				return error('QpPinnedH2dStage: event_synchronize failed (rc=${ev_rc}), recovered via stream_synchronize')
			}
			return error('QpPinnedH2dStage: event_synchronize failed (rc=${ev_rc}) and stream_synchronize failed (rc=${st_rc})')
		}
		st_rc := cuda.stream_synchronize(s.slots[idx].stream)
		if st_rc != 0 {
			return error('QpPinnedH2dStage: stream_synchronize failed (rc=${st_rc})')
		}
	}
	s.slots[idx].pending = false
}

fn (mut s QpPinnedH2dStage) sync_all() ! {
	mut first_err := ''
	for i := 0; i < qp_h2d_ring_slots; i++ {
		s.sync_slot_strict(i) or {
			if first_err.len == 0 {
				first_err = err.msg()
			}
		}
	}
	if first_err.len > 0 {
		return error(first_err)
	}
}

fn (mut s QpPinnedH2dStage) ensure_slot(idx int, nbytes u64) !bool {
	s.sync_slot_strict(idx)!
	$if cuda ? {
		if !s.slots[idx].has_ev {
			ev := cuda.event_create_blocking()!
			s.slots[idx].ev = ev
			s.slots[idx].has_ev = true
		}
		if s.slots[idx].ptr != unsafe { nil } && s.slots[idx].cap >= nbytes {
			return true
		}
		mut new_cap := nbytes
		if s.slots[idx].cap > 0 {
			grow_cap := if s.slots[idx].cap <= qp_h2d_max_overalloc_bytes {
				if s.slots[idx].cap <= (max_u64 >> 1) { s.slots[idx].cap * 2 } else { max_u64 }
			} else if s.slots[idx].cap <= max_u64 - qp_h2d_max_overalloc_bytes {
				s.slots[idx].cap + qp_h2d_max_overalloc_bytes
			} else {
				max_u64
			}
			if grow_cap > new_cap {
				max_for_req := if nbytes <= max_u64 - qp_h2d_max_overalloc_bytes {
					nbytes + qp_h2d_max_overalloc_bytes
				} else {
					max_u64
				}
				new_cap = if grow_cap < max_for_req { grow_cap } else { max_for_req }
			}
		}
		new_ptr := cuda.malloc_host_pinned(new_cap)!
		if new_ptr == unsafe { nil } {
			return error('QpPinnedH2dStage: malloc_host_pinned returned nil for ${new_cap} bytes')
		}
		if s.slots[idx].ptr != unsafe { nil } {
			cuda.free_host_pinned(s.slots[idx].ptr)
		}
		s.slots[idx].ptr = new_ptr
		s.slots[idx].cap = new_cap
		s.allocs++
	}
	return false
}

fn (mut s QpPinnedH2dStage) upload_bytes(dst voidptr, src voidptr, nbytes u64, stream cuda.Stream, label string) ! {
	if nbytes == 0 {
		return
	}
	if dst == unsafe { nil } || src == unsafe { nil } {
		return error('${label}: nil pointer for H2D staging (${nbytes} bytes)')
	}
	$if !cuda ? {
		_ = stream
		return
	}
	$if cuda ? {
		idx := s.cursor
		reused := s.ensure_slot(idx, nbytes)!
		qp_copy_host_bytes(s.slots[idx].ptr, src, nbytes)
		rc := cuda.memcpy_async(dst, s.slots[idx].ptr, nbytes, cuda.cuda_memcpy_host_to_device,
			stream)
		if rc != 0 {
			st_rc := cuda.stream_synchronize(stream)
			if st_rc != 0 {
				s.slots[idx].stream = stream
				s.slots[idx].pending = true
				return error('${label}: pinned H2D memcpy_async failed (rc=${rc}) and stream_synchronize failed (rc=${st_rc})')
			}
			return error('${label}: pinned H2D memcpy_async failed (rc=${rc})')
		}
		ev_rc := cuda.event_record(s.slots[idx].ev, stream)
		if ev_rc != 0 {
			s.slots[idx].stream = stream
			st_rc := cuda.stream_synchronize(stream)
			if st_rc != 0 {
				s.slots[idx].pending = true
				return error('${label}: event_record failed (rc=${ev_rc}) and stream_synchronize failed (rc=${st_rc})')
			}
			s.slots[idx].pending = false
			return error('${label}: event_record after pinned H2D failed (rc=${ev_rc})')
		}
		s.slots[idx].pending = true
		s.slots[idx].stream = stream
		if reused {
			s.reuses++
		}
		s.cursor = (idx + 1) % qp_h2d_ring_slots
		s.uploads++
	}
}

fn (mut s QpPinnedH2dStage) upload_f32(dst voidptr, host []f32, stream cuda.Stream, label string) ! {
	if host.len == 0 {
		return
	}
	bytes := core.checked_mul_u64(u64(host.len), u64(sizeof(f32)))!
	s.upload_bytes(dst, unsafe { voidptr(host.data) }, bytes, stream, label)!
}

// free waits on all in-flight DMA events via sync_slot_strict before destroying
// events and releasing pinned host buffers. Retains any slot whose sync fails.
fn (mut s QpPinnedH2dStage) free() {
	$if cuda ? {
		for i := 0; i < qp_h2d_ring_slots; i++ {
			if s.slots[i].pending {
				s.sync_slot_strict(i) or {
					eprintln('ERROR: QpPinnedH2dStage.free retaining pinned slot ${i}: ${err}')
					continue
				}
			}
			if s.slots[i].has_ev {
				cuda.event_destroy(s.slots[i].ev)
				s.slots[i].has_ev = false
			}
			if s.slots[i].ptr != unsafe { nil } {
				cuda.free_host_pinned(s.slots[i].ptr)
				s.slots[i].ptr = unsafe { nil }
			}
			s.slots[i].cap = 0
			s.slots[i].stream = unsafe { nil }
		}
	}
	s.cursor = 0
}

$if cuda ? {
fn qp_h2d_bytes_pinned_sync(dst voidptr, src voidptr, bytes u64, stream cuda.Stream, label string) ! {
	if bytes == 0 {
		return
	}
	if dst == unsafe { nil } || src == unsafe { nil } {
		return error('${label}: nil pointer for H2D staging (${bytes} bytes)')
	}
	pinned := cuda.malloc_host_pinned(bytes)!
	if pinned == unsafe { nil } {
		return error('${label}: malloc_host_pinned returned nil for ${bytes} bytes')
	}
	mut dma_safe_to_free := true
	defer {
		if dma_safe_to_free {
			cuda.free_host_pinned(pinned)
		}
	}
	qp_copy_host_bytes(pinned, src, bytes)
	rc := cuda.memcpy_async(dst, pinned, bytes, cuda.cuda_memcpy_host_to_device, stream)
	st_rc := cuda.stream_synchronize(stream)
	if st_rc != 0 {
		// Retain pinned buffer when sync fails so in-flight DMA never reads freed memory.
		dma_safe_to_free = false
		if rc != 0 {
			return error('${label}: pinned H2D memcpy_async failed (rc=${rc}) and stream_synchronize failed (rc=${st_rc})')
		}
		return error('${label}: stream_synchronize after pinned H2D failed (rc=${st_rc})')
	}
	if rc != 0 {
		return error('${label}: pinned H2D memcpy_async failed (rc=${rc})')
	}
}
}

fn qp_h2d_f32(ptr voidptr, host []f32, stream cuda.Stream, label string) ! {
	if host.len == 0 {
		return
	}
	bytes := core.checked_mul_u64(u64(host.len), u64(sizeof(f32)))!
	$if cuda ? {
		if bytes >= qp_pinned_dma_threshold_bytes {
			qp_h2d_bytes_pinned_sync(ptr, unsafe { voidptr(host.data) }, bytes, stream, label)!
			return
		}
	}
	if cuda.memcpy_async(ptr, unsafe { voidptr(host.data) }, bytes,
		cuda.cuda_memcpy_host_to_device, stream) != 0 {
		core.sync_stream_log(stream, 'qp_h2d_f32.err_cleanup')
		return error('${label}: H2D copy failed')
	}
	if cuda.stream_synchronize(stream) != 0 {
		return error('${label}: stream sync after H2D failed')
	}
}

// resolve_denoise_sigmas_tail slices the on-grid sigma schedule tail for img2img/inpaint
// when denoise < 0.999. Never rescales anchors off-grid: step-distilled models (e.g.
// Qwen-Image-2.1-Turbo) expect exact trained anchor sigmas, so it starts at the first
// anchor with sigmas[i] <= denoise (guaranteeing at least [sigma_last_nonzero, 0.0]).
pub fn resolve_denoise_sigmas_tail(sigmas []f64, denoise f32, steps int) []f64 {
	_ = steps
	if denoise >= f32(0.999) || sigmas.len < 2 {
		return sigmas.clone()
	}
	d := math.max(0.0, math.min(1.0, f64(denoise)))
	max_start := sigmas.len - 2
	mut start_idx := max_start
	for i := 0; i <= max_start; i++ {
		if sigmas[i] <= d {
			start_idx = i
			break
		}
	}
	return sigmas[start_idx..].clone()
}

// qwen_step_frac maps step_idx in [0, total_steps - 1] onto [0.0, 1.0].
pub fn qwen_step_frac(step_idx int, total_steps int) f32 {
	if total_steps <= 1 {
		return f32(0.0)
	}
	return f32(step_idx) / f32(total_steps - 1)
}

fn (mut rt GpuQwenImageRuntime) run_qwen_stage_gpu(plan &core.WorkflowPlan, stage &core.WorkflowStage, stage_idx int, stage_seed i64, stage_w int, stage_h int, lat_w int, lat_h int, cond_buf gpu_weights.GpuTensorBuf, cond_hash u64, uncond_buf gpu_weights.GpuTensorBuf, uncond_hash u64, use_cfg bool, prev_lat GpuStageLatent, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, control_maps []core.EncodedImage, loras map[string][]gpu_weights.GpuLoraAdapter, lora_epoch u64, emb_patch &core.PromptEmbeddingPatch, use_prefix_kv bool) !GpuStageLatent {
	ps := rt.dit_cfg.patch_size
	z_dim := rt.vae_cfg.z_dim
	ph := lat_h / ps
	pw := lat_w / ps
	tok_len := ph * pw
	lat_elems := z_dim * lat_h * lat_w
	lat_bytes := core.checked_mul_u64(u64(lat_elems), u64(sizeof(f32)))!
	n64 := i64(lat_elems)
	d_nf := unsafe { &int(rt.d_nonfinite) }
	cond_len := int(cond_buf.shape[0])
	uncond_len := if use_cfg { int(uncond_buf.shape[0]) } else { 0 }

	steps := if stage.steps > 0 { stage.steps } else { 8 }
	mut sigmas := if stage.scheduler == .flow_match_turbo {
		core.build_flow_match_turbo_sigmas(steps)!
	} else {
		core.build_sigmas(stage.scheduler, steps, tok_len)!
	}
	if plan.enforce_zero_snr {
		sigmas = qp_apply_zero_snr_sigmas(sigmas)!
	}
	has_prev := prev_lat.ptr != unsafe { nil } && prev_lat.elems > 0 && prev_lat.w > 0
		&& prev_lat.h > 0
	has_source := has_prev || init_image != none
	start_idx := 0
	if has_source && stage.denoise < f32(0.999) {
		sigmas = resolve_denoise_sigmas_tail(sigmas, stage.denoise, steps)
	}

	// Build reusable per-stage device arena and pinned H2D staging ring.
	mut step_scope := gpu_weights.GpuBufScope{}
	mut h2d_stage := new_qp_pinned_h2d_stage()
	defer {
		h2d_stage.free()
		core.sync_stream_log(rt.stream, 'run_qwen_stage_gpu.defer')
		step_scope.free_all()
	}
	mut cur_lat := step_scope.alloc(lat_bytes)!
	mut nxt_lat := step_scope.alloc(lat_bytes)!
	d_cond_vel := step_scope.alloc(lat_bytes)!
	d_uncond_vel := step_scope.alloc(lat_bytes)!
	d_cfg := step_scope.alloc(lat_bytes)!
	mut cur_x0 := step_scope.alloc(lat_bytes)!
	mut prev_d := step_scope.alloc(lat_bytes)!
	mut d_aux := step_scope.alloc(lat_bytes)!
	eff_cache_mode := resolve_taylorseer_cache_mode(plan.cache_mode, stage.sampler)
	use_pag := plan.guidance_mode == .pag && plan.pag_scale != 0.0
	d_pert_vel := if use_pag { step_scope.alloc(lat_bytes)! } else { voidptr(unsafe { nil }) }
	d_cache_buf := if eff_cache_mode != .none {
		step_scope.alloc(lat_bytes)!
	} else {
		voidptr(unsafe { nil })
	}
	use_rel_l1_cache := eff_cache_mode == .teacache || eff_cache_mode == .fbcache
	d_cache_prev_x := if use_rel_l1_cache {
		step_scope.alloc(lat_bytes)!
	} else {
		voidptr(unsafe { nil })
	}
	d_cache_rel_l1 := if use_rel_l1_cache {
		step_scope.alloc(u64(sizeof(f32)))!
	} else {
		voidptr(unsafe { nil })
	}
	d_cache_pair := if use_rel_l1_cache {
		step_scope.alloc(u64(2) * u64(sizeof(f64)))!
	} else {
		voidptr(unsafe { nil })
	}
	d_guidance_pair := if plan.guidance_mode == .cfg_zero_star && lat_elems > 65536 {
		unsafe { &f64(step_scope.alloc(u64(2) * u64(sizeof(f64)))!) }
	} else {
		unsafe { &f64(nil) }
	}

	// Build initial FP32 latent on device (prefer device-resident prev_lat when same shape).
	eps_init := core.mix_initial_noise_f32(u64(stage_seed), plan.variation_seed, stage_idx,
		plan.variation_strength, lat_elems)!
	mut d_z_init := voidptr(unsafe { nil })
	mut d_eps_init := voidptr(unsafe { nil })
	mut d_lat_mask := voidptr(unsafe { nil })
	mut d_known := voidptr(unsafe { nil })
	mut have_z_init := false
	use_fun_ctrl := control_maps.len > 0 && rt.has_controlnet
		&& gpu_qwen.is_qwen21_fun_controlnet_weights(rt.controlnet_weights)
	mut host_init_lat := []f32{}
	mut host_raw_mask := []f32{}
	use_ref_req := plan.reference_guide.weight > f32(0.0)

	if has_prev && stage.denoise < 1.0 {
		s0 := f32(sigmas[start_idx])
		one_minus := f32(1.0) - s0
		if prev_lat.h == lat_h && prev_lat.w == lat_w && prev_lat.elems == lat_elems {
			d_z_init = step_scope.alloc(lat_bytes)!
			d_eps_init = step_scope.alloc(lat_bytes)!
			gpu_qwen.qwen_dit_checked_ok(cuda.memcpy_async(d_z_init, prev_lat.ptr, lat_bytes,
				cuda.cuda_memcpy_device_to_device, rt.stream), 'stage.prev_lat_d2d')!
			h2d_stage.upload_f32(d_eps_init, eps_init, rt.stream, 'stage.eps_init')!
			gpu_qwen.qwen_dit_checked_ok(cuda.diff_edm_precond_f32(unsafe { &f32(d_z_init) },
				unsafe { &f32(d_eps_init) }, unsafe { &f32(cur_lat) }, n64, one_minus, s0,
				rt.stream), 'stage.init_blend_d2d')!
			have_z_init = true
		} else {
			// Device-resident NCHW bilinear resize (zero PCIe bounce between stages).
			d_z_init = step_scope.alloc(lat_bytes)!
			d_eps_init = step_scope.alloc(lat_bytes)!
			gpu_qwen.qwen_dit_checked_ok(cuda.diff_resize_nchw_bilinear_f32(unsafe { &f32(prev_lat.ptr) },
				unsafe { &f32(d_z_init) }, i32(z_dim), i32(prev_lat.h), i32(prev_lat.w),
				i32(lat_h), i32(lat_w), rt.stream), 'stage.prev_lat_resize_gpu')!
			h2d_stage.upload_f32(d_eps_init, eps_init, rt.stream, 'stage.eps_init')!
			gpu_qwen.qwen_dit_checked_ok(cuda.diff_edm_precond_f32(unsafe { &f32(d_z_init) },
				unsafe { &f32(d_eps_init) }, unsafe { &f32(cur_lat) }, n64, one_minus, s0,
				rt.stream), 'stage.init_blend_resized')!
			have_z_init = true
		}
	} else {
		// Preserve original init_image latent for spatial inpaint blending even when
		// stage_idx > 0 && stage.denoise >= 1.0 (avoid silently skipping use_inpaint_blend).
		if stage_idx == 0 || mask != none {
			if init_img := init_image {
				if stage.denoise < 1.0 || mask != none {
					keep_rgba := rt.vae_cfg.in_channels == 4 && plan.background == .transparent
					resized := normalize_init_image_for_vae(&init_img, stage_w, stage_h, keep_rgba)!
					init_lat, enc_h, enc_w := gpu_qwen.gpu_qwen_vae_encode(mut rt.vae_weights, &rt.vae_cfg,
						&resized, d_nf, rt.stream)!
					if enc_w != lat_w || enc_h != lat_h || init_lat.len != lat_elems {
						return error('generate_gpu: VAE encode latent shape mismatch (${enc_w}x${enc_h}, len=${init_lat.len})')
					}
					d_z_init = step_scope.alloc(lat_bytes)!
					d_eps_init = step_scope.alloc(lat_bytes)!
					h2d_stage.upload_f32(d_z_init, init_lat, rt.stream, 'stage.z_init_vae')!
					h2d_stage.upload_f32(d_eps_init, eps_init, rt.stream, 'stage.eps_init')!
					if use_fun_ctrl || use_ref_req {
						host_init_lat = init_lat.clone()
					}
					have_z_init = true
					if stage.denoise < 1.0 {
						s0 := f32(sigmas[start_idx])
						one_minus := f32(1.0) - s0
						gpu_qwen.qwen_dit_checked_ok(cuda.diff_edm_precond_f32(unsafe { &f32(d_z_init) },
							unsafe { &f32(d_eps_init) }, unsafe { &f32(cur_lat) }, n64, one_minus,
							s0, rt.stream), 'stage.init_blend_vae')!
					} else {
						gpu_qwen.qwen_dit_checked_ok(cuda.memcpy_async(cur_lat, d_eps_init, lat_bytes,
							cuda.cuda_memcpy_device_to_device, rt.stream), 'stage.init_noise_copy')!
					}
				}
			}
		}
		if !have_z_init {
			h2d_stage.upload_f32(cur_lat, eps_init, rt.stream, 'generate_gpu.init_lat')!
		}
	}

	// Upload compact 1-channel [lat_h, lat_w] latent inpaint mask once per stage (zero 64x broadcast).
	mut use_inpaint_blend := false
	if m := mask {
		if have_z_init {
			raw_mask := qp_downsample_mask_to_latent(&m, lat_h, lat_w)
			if use_fun_ctrl {
				host_raw_mask = raw_mask.clone()
			}
			mask_bytes := core.checked_mul_u64(u64(lat_h * lat_w), u64(sizeof(f32)))!
			d_lat_mask = step_scope.alloc(mask_bytes)!
			d_known = step_scope.alloc(lat_bytes)!
			h2d_stage.upload_f32(d_lat_mask, raw_mask, rt.stream, 'stage.inpaint_mask_1ch')!
			use_inpaint_blend = true
			// Blend known latent before step 0 when stage.denoise == 1.0 so unmasked regions start consistent.
			if stage.denoise >= 1.0 {
				s0 := f32(sigmas[start_idx])
				gpu_qwen.qwen_dit_checked_ok(cuda.diff_edm_precond_f32(unsafe { &f32(d_z_init) },
					unsafe { &f32(d_eps_init) }, unsafe { &f32(d_known) }, n64, f32(1.0) - s0, s0,
					rt.stream), 'inpaint.init_known')!
				gpu_qwen.qwen_dit_checked_ok(cuda.diff_inpaint_blend_spatial_f32(unsafe { &f32(cur_lat) },
					unsafe { &f32(d_known) }, unsafe { &f32(d_lat_mask) }, unsafe { &f32(d_aux) },
					i32(z_dim), i32(lat_h * lat_w), 0, f32(0.0), f32(0.0), f32(0.0), f32(1.0),
					rt.stream), 'inpaint.init_blend')!
				cur_lat, d_aux = d_aux, cur_lat
			}
		}
	}

	mut d_fun_ctrl_129 := voidptr(unsafe { nil })
	mut ctrl_residuals := []voidptr{}
	mut has_ctrl := false
	mut use_fun_multi := false
	mut fun_multi_maps := []core.DecodedPixels{}
	mut fun_multi_units := []core.ControlNetUnit{}
	mut fun_multi_has_window := false
	mut last_fun_sig := ''
	if use_fun_ctrl {
		mut enabled_units := []core.ControlNetUnit{}
		for u in stage.controlnets {
			if u.enabled {
				enabled_units << u
			}
		}
		if enabled_units.len == 0 {
			return error('generate_gpu: control_maps requested without enabled stage.controlnets unit')
		}
		if control_maps.len == 1 {
			raw_ctrl_img := imaging.decode_image(control_maps[0].data) or {
				return error('generate_gpu: failed to decode control_maps[0]: ${err}')
			}
			ctrl_img := qp_normalize_control_map_rgb(&raw_ctrl_img, stage_w, stage_h,
				enabled_units[0].resize_mode)!
			u0 := enabled_units[0]
			d_fun_ctrl_129 = qwen21_fun_prepare_control_129_device(mut rt, &u0,
				&ctrl_img, stage_w, stage_h, lat_h, lat_w, host_raw_mask, host_init_lat,
				mut step_scope)!
		} else {
			if enabled_units.len != control_maps.len {
				return error('generate_gpu: multi-unit Fun-ControlNet count mismatch maps=${control_maps.len} enabled_units=${enabled_units.len}')
			}
			mut decoded_maps := []core.DecodedPixels{cap: control_maps.len}
			for idx, cm in control_maps {
				raw_img := imaging.decode_image(cm.data) or {
					return error('generate_gpu: failed to decode control_maps[${idx}]: ${err}')
				}
				img := qp_normalize_control_map_rgb(&raw_img, stage_w, stage_h,
					enabled_units[idx].resize_mode)!
				decoded_maps << img
			}
			mut has_diff_win := false
			g0 := enabled_units[0].guidance_start
			g1 := enabled_units[0].guidance_end
			for u in enabled_units {
				if u.guidance_start != g0 || u.guidance_end != g1 {
					has_diff_win = true
					break
				}
			}
			fun_multi_maps = decoded_maps.clone()
			fun_multi_units = enabled_units.clone()
			fun_multi_has_window = has_diff_win
			if !has_diff_win {
				blended_ctrl := blend_multi_control_maps_f32(decoded_maps, enabled_units, stage_w,
					stage_h, f32(0.5))!
				fusion_unit := core.ControlNetUnit{
					model:       enabled_units[0].model
					enabled:     true
					weight:      1.0
					resize_mode: .just_resize
				}
				d_fun_ctrl_129 = qwen21_fun_prepare_control_129_device(mut rt, &fusion_unit,
					&blended_ctrl, stage_w, stage_h, lat_h, lat_w, host_raw_mask, host_init_lat,
					mut step_scope)!
			}
			use_fun_multi = true
		}
		has_ctrl = true
	} else {
		ctrl_residuals, has_ctrl = qp_prepare_controlnet_residuals(mut rt, stage, control_maps, ph,
			pw, mut step_scope)!
	}

	if cuda.memset_async(prev_d, 0, lat_bytes, rt.stream) != 0 {
		return error('generate_gpu: d_prev memset failed')
	}
	gpu_weights.reset_nonfinite_count(d_nf, rt.stream)!

	mut kv_cond := gpu_qwen.GpuQwenPrefixKvCache{
		attn_backend: plan.attn_backend
		use_hadamard: plan.use_hadamard
	}
	defer { kv_cond.free() }
	mut kv_uncond := gpu_qwen.GpuQwenPrefixKvCache{
		attn_backend: plan.attn_backend
		use_hadamard: plan.use_hadamard
	}
	defer { kv_uncond.free() }
	mut step_graph := gpu_qwen.GpuQwenStepGraph{}
	defer { step_graph.free() }

	mut apg_state := guidance.ProjectedGuidanceState{}
	defer {
		apg_state.reset()
	}
	total_steps := sigmas.len - 1 - start_idx
	eff_loras := if rt.has_control_lora && rt.control_loras.len > 0 {
		qp_merge_lora_maps(loras, rt.control_loras)
	} else {
		loras
	}
	eff_lora_epoch := qp_effective_lora_epoch(lora_epoch, rt.control_loras, rt.has_control_lora)
	use_ctrl_hint := rt.has_control_lora && rt.control_hint.len > 0
	mut d_ctrl_hint := voidptr(unsafe { nil })
	mut d_ctrl_in := voidptr(unsafe { nil })
	if use_ctrl_hint {
		if rt.control_hint.len != lat_elems {
			return error('generate_gpu: Control-LoRA control_hint len ${rt.control_hint.len} != latent elems ${lat_elems}')
		}
		if !core.is_finite_f32(rt.control_lora_scale) || rt.control_lora_scale < f32(-4.0)
			|| rt.control_lora_scale > f32(4.0) {
			return error('generate_gpu: Control-LoRA scale out of bounds: ${rt.control_lora_scale}')
		}
		d_ctrl_hint = step_scope.alloc(lat_bytes)!
		d_ctrl_in = step_scope.alloc(lat_bytes)!
		h2d_stage.upload_f32(d_ctrl_hint, rt.control_hint, rt.stream, 'control_lora.hint_h2d')!
	}

	// Per-stage prompt embedding cache for prompt_schedule and regional_zones (zero leaks).
	mut prompt_cache := QwenPromptEmbCache{}
	defer {
		prompt_cache.free_all(rt.stream)
	}
	prompt_cache.seed_borrowed_keyed(plan.prompt, emb_patch, &plan.attribute_cutoff,
		plan.token_merge_ratio, cond_buf, cond_hash, cond_len)
	stage_prompt_sched := qp_compile_stage_prompt_schedule(plan, total_steps)!
	has_prompt_switch := stage_prompt_sched.len > 1
		|| (stage_prompt_sched.len == 1 && stage_prompt_sched[0].prompt != plan.prompt)

	// Prepare regional prompt masks and warm per-zone conditioning caches + KV caches.
	use_regional := plan.regional_zones.len > 0
	mut zone_masks := [][]f32{}
	mut zone_entries := []QwenPromptEmbCacheEntry{}
	mut zone_kvs := []gpu_qwen.GpuQwenPrefixKvCache{}
	mut d_zone_vel := voidptr(unsafe { nil })
	defer {
		for mut zkv in zone_kvs {
			zkv.free()
		}
	}
	if use_regional {
		zone_masks = core.build_zone_spatial_masks(plan.regional_zones, lat_w, lat_h)!
		d_zone_vel = step_scope.alloc(lat_bytes)!
		for z in plan.regional_zones {
			ze := prompt_cache.get_or_encode(mut rt, z.prompt, emb_patch, &plan.attribute_cutoff,
				plan.token_merge_ratio)!
			zone_entries << ze
			zone_kvs << gpu_qwen.GpuQwenPrefixKvCache{
				attn_backend: plan.attn_backend
				use_hadamard: plan.use_hadamard
			}
		}
	}

	// Prepare reference latent for AdaIN style guidance (reuses stage-0 VAE encode when present).
	mut host_ref_lat := host_init_lat.clone()
	if use_ref_req && host_ref_lat.len == 0 {
		if init_img := init_image {
			resized_ref := normalize_init_image_rgb(&init_img, stage_w, stage_h)!
			enc_ref, eh_ref, ew_ref := gpu_qwen.gpu_qwen_vae_encode(mut rt.vae_weights, &rt.vae_cfg,
				&resized_ref, d_nf, rt.stream)!
			if ew_ref != lat_w || eh_ref != lat_h || enc_ref.len != lat_elems {
				return error('generate_gpu: reference_guide VAE encode shape mismatch (${ew_ref}x${eh_ref}, len=${enc_ref.len})')
			}
			host_ref_lat = enc_ref.clone()
		}
	}
	if use_ref_req && plan.reference_images_b64.len > 0 {
		mut extra_lats := [][]f32{cap: plan.reference_images_b64.len}
		for rb in plan.reference_images_b64 {
			ref_rgb := decode_resize_ref_rgb(rb, stage_w, stage_h)!
			enc_r, eh_r, ew_r := gpu_qwen.gpu_qwen_vae_encode(mut rt.vae_weights, &rt.vae_cfg, &ref_rgb,
				d_nf, rt.stream)!
			if ew_r != lat_w || eh_r != lat_h || enc_r.len != lat_elems {
				return error('generate_gpu: reference_images_b64 VAE encode shape mismatch (${ew_r}x${eh_r}, len=${enc_r.len})')
			}
			extra_lats << enc_r.clone()
		}
		host_ref_lat = blend_reference_latents_f32(host_ref_lat, extra_lats)!
	}
	if use_ref_req && host_ref_lat.len != lat_elems {
		return error('generate_gpu: reference_guide.weight=${plan.reference_guide.weight} requires a reference latent (init_image, reference_images_b64, or prior stage latent)')
	}
	use_ref_adain := use_ref_req
	cache_thresh := if plan.cache_thresh > 0.0 { f64(plan.cache_thresh) } else { 0.15 }
	cache_interval := if plan.cache_interval > 0 { plan.cache_interval } else { 2 }
	cache_order := if plan.cache_order >= 1 && plan.cache_order <= 4 { plan.cache_order } else { 2 }
	tea_cfg := guidance.ResidualCacheConfig{
		rel_l1_thresh: cache_thresh
		poly_coeffs:   [1.0, 0.0]
		total_steps:   if total_steps > 0 { total_steps } else { 1 }
	}
	fb_cfg := guidance.FirstBlockCacheConfig{
		rel_l1_thresh: cache_thresh
		total_steps:   if total_steps > 0 { total_steps } else { 1 }
	}
	mut tea_state := guidance.ResidualCacheState{}
	mut fb_state := guidance.FirstBlockCacheState{}
	defer {
		tea_state.reset()
		fb_state.reset()
	}
	mut d_taylor_ring := voidptr(unsafe { nil })
	mut taylor_valid_ord := -1
	mut taylor_last_kf := -1
	mut taylor_last_gap := 0
	mut taylor_cond := TaylorSeerCondSnapshot{}
	if eff_cache_mode == .taylorseer {
		guidance.validate_feature_forecast_cfg(guidance.FeatureForecastConfig{
			order:       cache_order
			feature_dim: lat_elems
		})!
		ring_bytes := core.checked_mul_u64(u64(cache_order + 1), lat_bytes)!
		d_taylor_ring = step_scope.alloc(ring_bytes)!
		gpu_qwen.qwen_dit_checked_ok(cuda.memset_async(d_taylor_ring, 0, ring_bytes, rt.stream),
			'taylor.zero')!
	}
	deep_cfg := guidance.SkipBranchCacheConfig{
		total_steps:  if total_steps > 0 { total_steps } else { 1 }
		num_branches: 1
		branch_depth: 0
		interval:     cache_interval
	}
	mut deep_cache := if eff_cache_mode == .deepcache {
		guidance.new_skip_branch_cache_state(&deep_cfg)!
	} else {
		guidance.SkipBranchCacheState{}
	}
	defer {
		deep_cache.reset()
	}

	can_batch_cfg := use_cfg && cond_len == uncond_len
	graph_bsz := if can_batch_cfg { 2 } else { 1 }
	// Arbitrary patch_size >= 1 is now graph-capturable via diff_patchify_bf16 / diff_unpatchify_bf16.
	use_graph_replay := use_prefix_kv && (!use_cfg || can_batch_cfg) && !has_ctrl
		&& total_steps > 1 && stage.sampler != .heun && eff_cache_mode == .none
		&& !plan.edm_precond && plan.guidance_mode != .pag && !has_prompt_switch
		&& !use_regional && !use_ref_adain && !use_ctrl_hint
	mut h_prev := f64(0.0)
	mut have_prev_d := false
	empty_f32 := []f32{}
	mut zone_preds := [][]f32{cap: zone_entries.len}

	for si := start_idx; si < sigmas.len - 1; si++ {
		if rt.cancel_check != unsafe { nil } && rt.cancel_check() {
			return error('generate_gpu: cancelled by caller')
		}
		step_idx := si - start_idx
		step_prompt := qp_resolve_scheduled_prompt(stage_prompt_sched, plan.prompt, step_idx)
		step_cond := prompt_cache.get_or_encode(mut rt, step_prompt, emb_patch,
			&plan.attribute_cutoff, plan.token_merge_ratio)!
		step_cond_buf := step_cond.buf
		step_cond_hash := step_cond.hash
		step_cond_len := step_cond.length
		can_batch_cfg_step := use_cfg && step_cond_len == uncond_len
		sigma := sigmas[si]
		sigma_next := sigmas[si + 1]
		dt := f32(sigma_next - sigma)
		sigma_prev := if si > start_idx { sigmas[si - 1] } else { 0.0 }
		step_frac := qwen_step_frac(step_idx, total_steps)
		if use_fun_multi && fun_multi_has_window {
			mut sig := ''
			for u in fun_multi_units {
				sig += if step_frac >= u.guidance_start && step_frac <= u.guidance_end {
					'1'
				} else {
					'0'
				}
			}
			if sig != last_fun_sig || d_fun_ctrl_129 == unsafe { nil } {
				blended_step := blend_multi_control_maps_f32(fun_multi_maps, fun_multi_units,
					stage_w, stage_h, step_frac)!
				fusion_u := core.ControlNetUnit{
					model:       fun_multi_units[0].model
					enabled:     true
					weight:      1.0
					resize_mode: .just_resize
				}
				d_fun_ctrl_129 = qwen21_fun_prepare_control_129_device(mut rt, &fusion_u,
					&blended_step, stage_w, stage_h, lat_h, lat_w, host_raw_mask, host_init_lat,
					mut step_scope)!
				last_fun_sig = sig
			}
		}
		ctrl_input := if has_ctrl && use_fun_ctrl {
			bw := if use_fun_multi {
				qp_fun_control_weights_for_step(stage, rt.dit_cfg.num_layers, step_frac)!
			} else {
				qp_control_weights_for_step(stage, rt.dit_cfg.num_layers, step_frac)!
			}
			gpu_qwen.GpuQwenDitControlInput{
				block_weights:    bw
				fun_ctrl_weights: rt.controlnet_weights
				fun_control_129:  d_fun_ctrl_129
			}
		} else if has_ctrl {
			gpu_qwen.GpuQwenDitControlInput{
				block_residuals: ctrl_residuals
				block_weights:   qp_control_weights_for_step(stage, rt.dit_cfg.num_layers,
					step_frac)!
			}
		} else {
			gpu_qwen.GpuQwenDitControlInput{}
		}

		// Optional Control-LoRA latent hint residual + EDM preconditioning on DiT input.
		mut d_model_in := cur_lat
		if use_ctrl_hint {
			qp_apply_control_hint_device(cur_lat, d_ctrl_hint, d_ctrl_in, lat_elems,
				rt.control_lora_scale, rt.stream)!
			d_model_in = d_ctrl_in
		}
		mut edm_skip := f32(0.0)
		mut edm_out := f32(1.0)
		if plan.edm_precond && sigma > 0.0 {
			pc := guidance.compute_precond_coeffs(math.max(sigma, 1e-6), 0.5)!
			edm_skip = f32(pc.c_skip)
			edm_out = f32(pc.c_out)
			gpu_qwen.qwen_dit_checked_ok(cuda.diff_edm_precond_f32(unsafe { &f32(d_model_in) },
				unsafe { &f32(d_model_in) }, unsafe { &f32(d_aux) }, n64, f32(pc.c_in), f32(0.0),
				rt.stream), 'edm.in')!
			d_model_in = d_aux
		}

		// Flush TaylorSeer ring on prompt switch, Fun-ControlNet signature flip,
		// inpaint mask boundary transition, CFG scale jump, or cache interval change.
		if eff_cache_mode == .taylorseer {
			mask_phase := if !use_inpaint_blend {
				0
			} else if plan.soft_blend.enabled && step_idx > 0 {
				2
			} else {
				1
			}
			cur_taylor_cfg := if use_cfg { stage.cfg_scale } else { f32(1.0) }
			cur_cond := TaylorSeerCondSnapshot{
				initialized: true
				prompt:      step_prompt
				fun_sig:     last_fun_sig
				mask_phase:  mask_phase
				cfg_scale:   cur_taylor_cfg
				interval:    cache_interval
			}
			if taylorseer_cond_changed(&taylor_cond, &cur_cond) {
				taylorseer_flush_ring_gpu(d_taylor_ring, cache_order, lat_bytes, rt.stream,
					'taylor.flush_cond')!
				taylor_valid_ord = -1
				taylor_last_kf = -1
				taylor_last_gap = 0
			}
			taylor_cond = cur_cond
		}

		// Optional step cache decision (device-resident residual/feature buffers).
		mut reused_cache := false
		if eff_cache_mode != .none {
			match eff_cache_mode {
				.teacache {
					mut rel_l1 := 0.0
					if !tea_state.needs_force_recompute(step_idx, tea_cfg) {
						gpu_qwen.qwen_dit_checked_ok(cuda.diff_rel_l1_delta_f32(unsafe { &f32(cur_lat) },
							unsafe { &f32(d_cache_prev_x) }, n64, tea_cfg.norm_eps,
							unsafe { &f32(d_cache_rel_l1) }, unsafe { &f64(d_cache_pair) },
							rt.stream), 'teacache.rel_l1')!
						rel_host := qp_d2h_f32(d_cache_rel_l1, 1, rt.stream, 'teacache.rel_l1_h')!
						rel_l1 = f64(rel_host[0])
						if !guidance.is_finite_f64(rel_l1) {
							return error('teacache: non-finite relative L1 delta from GPU')
						}
					}
					should_calc := tea_state.step_rel_l1(step_idx, rel_l1, false, tea_cfg)!
					gpu_qwen.qwen_dit_checked_ok(cuda.memcpy_async(d_cache_prev_x, cur_lat, lat_bytes,
						cuda.cuda_memcpy_device_to_device, rt.stream), 'teacache.save_x')!
					tea_state.has_prev = true
					if !should_calc {
						gpu_qwen.qwen_dit_checked_ok(cuda.diff_edm_precond_f32(unsafe { &f32(cur_lat) },
							unsafe { &f32(d_cache_buf) }, unsafe { &f32(d_cfg) }, n64, f32(1.0),
							f32(1.0), rt.stream), 'teacache.hit')!
						reused_cache = true
					}
				}
				.fbcache {
					mut rel_l1 := 0.0
					if !fb_state.needs_force_recompute(step_idx, fb_cfg) {
						gpu_qwen.qwen_dit_checked_ok(cuda.diff_rel_l1_delta_f32(unsafe { &f32(cur_lat) },
							unsafe { &f32(d_cache_prev_x) }, n64, fb_cfg.norm_eps,
							unsafe { &f32(d_cache_rel_l1) }, unsafe { &f64(d_cache_pair) },
							rt.stream), 'fbcache.rel_l1')!
						rel_host := qp_d2h_f32(d_cache_rel_l1, 1, rt.stream, 'fbcache.rel_l1_h')!
						rel_l1 = f64(rel_host[0])
						if !guidance.is_finite_f64(rel_l1) {
							return error('fbcache: non-finite relative L1 delta from GPU')
						}
					}
					dec := fb_state.step_rel_l1(step_idx, rel_l1, false, fb_cfg)!
					if !dec.reuse {
						gpu_qwen.qwen_dit_checked_ok(cuda.memcpy_async(d_cache_prev_x, cur_lat, lat_bytes,
							cuda.cuda_memcpy_device_to_device, rt.stream), 'fbcache.save_x')!
					} else {
						gpu_qwen.qwen_dit_checked_ok(cuda.diff_edm_precond_f32(unsafe { &f32(cur_lat) },
							unsafe { &f32(d_cache_buf) }, unsafe { &f32(d_cfg) }, n64, f32(1.0),
							f32(1.0), rt.stream), 'fbcache.hit')!
						reused_cache = true
					}
				}
				.taylorseer {
					is_kf := step_idx == 0 || step_idx == total_steps - 1
						|| (step_idx % cache_interval == 0)
					if !is_kf && taylor_valid_ord >= 0 && d_taylor_ring != unsafe { nil } {
						delta := step_idx - taylor_last_kf
						if delta < 0 {
							return error('taylorseer: negative forecast delta ${delta}')
						}
						gpu_qwen.qwen_dit_checked_ok(cuda.diff_taylorseer_forecast_f32(unsafe { &f32(d_taylor_ring) },
							unsafe { &f32(d_cfg) }, i32(taylor_valid_ord), i32(delta), n64,
							rt.stream), 'taylor.forecast')!
						reused_cache = true
					}
				}
				.deepcache {
					dec := deep_cache.begin_step(step_idx, &deep_cfg)!
					if !dec.recompute {
						gpu_qwen.qwen_dit_checked_ok(cuda.memcpy_async(d_cfg, d_cache_buf, lat_bytes,
							cuda.cuda_memcpy_device_to_device, rt.stream), 'deepcache.hit')!
						reused_cache = true
					}
				}
				.none {}
			}
		}

		if !reused_cache {
			if use_graph_replay && si > start_idx {
				mut unc_kv_ptr := if graph_bsz == 2 {
					&kv_uncond
				} else {
					unsafe { &gpu_qwen.GpuQwenPrefixKvCache(nil) }
				}
				unc_vel_ptr := if graph_bsz == 2 { d_uncond_vel } else { unsafe { nil } }
				gpu_qwen.gpu_qwen_dit_graph_step(mut step_graph, mut rt.dit_weights, &rt.dit_cfg,
					d_model_in, lat_h, lat_w, f32(sigma), step_cond_len, mut kv_cond,
					mut unc_kv_ptr, graph_bsz, eff_loras, eff_lora_epoch, &ctrl_input, d_cond_vel,
					unc_vel_ptr, d_nf, rt.stream)!
			} else if can_batch_cfg_step {
				gpu_qwen.qwen_dit_forward_cfg_batched_with_hash(mut rt.dit_weights, &rt.dit_cfg,
					d_model_in, lat_h, lat_w, f32(sigma), step_cond_buf.dev_ptr, step_cond_len,
					step_cond_hash, uncond_buf.dev_ptr, uncond_hash, mut kv_cond, mut kv_uncond,
					use_prefix_kv, true, eff_loras, eff_lora_epoch, &ctrl_input, d_cond_vel,
					d_uncond_vel, d_nf, rt.stream)!
			} else {
				gpu_qwen.qwen_dit_forward_with_hash(mut rt.dit_weights, &rt.dit_cfg, d_model_in, lat_h,
					lat_w, f32(sigma), step_cond_buf.dev_ptr, step_cond_len, step_cond_hash,
					mut kv_cond, use_prefix_kv, true, eff_loras, eff_lora_epoch, &ctrl_input,
					d_cond_vel, d_nf, rt.stream)!
				if use_cfg {
					gpu_qwen.qwen_dit_forward_with_hash(mut rt.dit_weights, &rt.dit_cfg, d_model_in,
						lat_h, lat_w, f32(sigma), uncond_buf.dev_ptr, uncond_len, uncond_hash,
						mut kv_uncond, use_prefix_kv, true, eff_loras, eff_lora_epoch,
						&ctrl_input, d_uncond_vel, d_nf, rt.stream)!
				}
			}
			if use_pag {
				kv_cond.pag_perturb_blk = rt.dit_cfg.num_layers / 2
				gpu_qwen.qwen_dit_forward_with_hash(mut rt.dit_weights, &rt.dit_cfg, d_model_in, lat_h,
					lat_w, f32(sigma), step_cond_buf.dev_ptr, step_cond_len, step_cond_hash,
					mut kv_cond, use_prefix_kv, true, eff_loras, eff_lora_epoch, &ctrl_input,
					d_pert_vel, d_nf, rt.stream)!
				kv_cond.pag_perturb_blk = -1
			}
			if use_regional {
				base_cond_h := qp_d2h_f32(d_cond_vel, lat_elems, rt.stream, 'regional.base_cond')!
				zone_preds.clear()
				for zi, ze in zone_entries {
					gpu_qwen.qwen_dit_forward_with_hash(mut rt.dit_weights, &rt.dit_cfg, d_model_in,
						lat_h, lat_w, f32(sigma), ze.buf.dev_ptr, ze.length, ze.hash,
						mut zone_kvs[zi], use_prefix_kv, true, eff_loras, eff_lora_epoch,
						&ctrl_input, d_zone_vel, d_nf, rt.stream)!
					zone_preds << qp_d2h_f32(d_zone_vel, lat_elems, rt.stream, 'regional.zone_${zi}')!
				}
				blended_cond := core.blend_regional_latents_f32(base_cond_h, zone_preds, zone_masks,
					z_dim, lat_h, lat_w)!
				h2d_stage.upload_f32(d_cond_vel, blended_cond, rt.stream, 'regional.blended_cond')!
			}
			if use_ref_adain && sigma > 1e-6 {
				lat_h_ref := qp_d2h_f32(cur_lat, lat_elems, rt.stream, 'ref_adain.lat')!
				c_h_ref := qp_d2h_f32(d_cond_vel, lat_elems, rt.stream, 'ref_adain.cond')!
				u_h_ref := if use_cfg {
					qp_d2h_f32(d_uncond_vel, lat_elems, rt.stream, 'ref_adain.uncond')!
				} else {
					empty_f32
				}
				adj_c, adj_u := qp_apply_reference_adain_flow_f32(c_h_ref, u_h_ref, lat_h_ref,
					host_ref_lat, z_dim, lat_h * lat_w, f32(sigma), use_cfg, plan.reference_guide)!
				h2d_stage.upload_f32(d_cond_vel, adj_c, rt.stream, 'ref_adain.cond_out')!
				if use_cfg {
					h2d_stage.upload_f32(d_uncond_vel, adj_u, rt.stream, 'ref_adain.uncond_out')!
				}
			}
			eff_guidance := if use_cfg { stage.cfg_scale } else { f32(1.0) }
			qp_apply_guidance_gpu(plan, d_cond_vel, d_uncond_vel, d_pert_vel, d_cfg, lat_elems,
				z_dim, lat_h * lat_w, lat_h, lat_w, eff_guidance, use_cfg, step_idx, mut apg_state,
				d_guidance_pair, rt.stream)!
			if plan.edm_precond && sigma > 0.0 {
				gpu_qwen.qwen_dit_checked_ok(cuda.diff_edm_precond_f32(unsafe { &f32(cur_lat) },
					unsafe { &f32(d_cfg) }, unsafe { &f32(d_aux) }, n64, edm_skip, edm_out,
					rt.stream), 'edm.out')!
				gpu_qwen.qwen_dit_checked_ok(cuda.memcpy_async(d_cfg, d_aux, lat_bytes,
					cuda.cuda_memcpy_device_to_device, rt.stream), 'edm.out_copy')!
			}
			if eff_cache_mode != .none {
				match eff_cache_mode {
					.teacache {
						gpu_qwen.qwen_dit_checked_ok(cuda.diff_edm_precond_f32(unsafe { &f32(d_cfg) },
							unsafe { &f32(cur_lat) }, unsafe { &f32(d_cache_buf) }, n64, f32(1.0),
							f32(-1.0), rt.stream), 'teacache.store_gpu')!
						tea_state.mark_residual_stored()!
					}
					.fbcache {
						gpu_qwen.qwen_dit_checked_ok(cuda.diff_edm_precond_f32(unsafe { &f32(d_cfg) },
							unsafe { &f32(cur_lat) }, unsafe { &f32(d_cache_buf) }, n64, f32(1.0),
							f32(-1.0), rt.stream), 'fbcache.store_gpu')!
						fb_state.mark_tail_committed()!
					}
					.taylorseer {
						prev_last_kf := taylor_last_kf
						prev_last_gap := taylor_last_gap
						rec_order, gap, next_last_gap := taylorseer_next_record_params(taylor_valid_ord,
							prev_last_kf, prev_last_gap, cache_order, step_idx)!
						if taylorseer_is_gap_change(prev_last_gap, prev_last_kf, step_idx) {
							taylorseer_flush_ring_gpu(d_taylor_ring, cache_order, lat_bytes,
								rt.stream, 'taylor.reset_gap')!
						}
						gpu_qwen.qwen_dit_checked_ok(cuda.diff_taylorseer_record_f32(unsafe { &f32(d_cfg) },
							unsafe { &f32(d_taylor_ring) }, i32(rec_order), i32(gap), n64,
							rt.stream), 'taylor.record')!
						taylor_valid_ord = rec_order
						taylor_last_kf = step_idx
						taylor_last_gap = next_last_gap
					}
					.deepcache {
						gpu_qwen.qwen_dit_checked_ok(cuda.memcpy_async(d_cache_buf, d_cfg, lat_bytes,
							cuda.cuda_memcpy_device_to_device, rt.stream), 'deepcache.store_gpu')!
						deep_cache.store_features(step_idx, 0, [0.0])!
					}
					.none {}
				}
			}
		}

		// Dispatch all 7 GPU samplers cleanly; convert v -> x0 for data-prediction multistep solvers.
		match stage.sampler {
			.euler {
				gpu_weights.flow_euler_step_f32(unsafe { &f32(cur_lat) }, unsafe { &f32(d_cfg) },
					unsafe { &f32(nxt_lat) }, n64, dt, rt.stream)!
			}
			.euler_a {
				// Rectified-flow ancestral transition preserving (1-sn)*x0 + sd*eps + su*z marginals.
				sf := sigma
				st := sigma_next
				mut su := 0.0
				mut sd := st
				if st > 0.0 && sf > 0.0 {
					sf2 := sf * sf
					st2 := st * st
					raw_up := math.sqrt(math.max(st2 * (sf2 - st2) / sf2, 0.0))
					su = if raw_up < st { raw_up } else { st }
					sd = math.sqrt(math.max(st2 - su * su, 0.0))
				}
				gpu_qwen.qwen_dit_checked_ok(cuda.diff_velocity_to_x0_f32(unsafe { &f32(cur_lat) },
					unsafe { &f32(d_cfg) }, unsafe { &f32(cur_x0) }, n64, f32(sf),
					rt.stream), 'euler_a.velocity_to_x0')!
				gpu_qwen.qwen_dit_checked_ok(cuda.diff_euler_a_step_f32(unsafe { &f32(cur_lat) },
					unsafe { &f32(d_cfg) }, unsafe { &f32(d_aux) }, n64, f32(sf),
					f32(st), f32(1.0), u64(stage_seed), u32(step_idx), rt.stream),
					'sampler.euler_a')!
				gpu_qwen.qwen_dit_checked_ok(cuda.diff_edm_precond_f32(unsafe { &f32(d_aux) },
					unsafe { &f32(cur_x0) }, unsafe { &f32(nxt_lat) }, n64, f32(1.0),
					f32(sd - st), rt.stream), 'euler_a.flow_corr')!
			}
			.heun {
				gpu_weights.flow_euler_step_f32(unsafe { &f32(cur_lat) }, unsafe { &f32(d_cfg) },
					unsafe { &f32(d_aux) }, n64, dt, rt.stream)!
				// Skip redundant step-2 DiT evaluation on TaylorSeer cache hits (uses Euler predictor).
				if !heun_should_skip_corrector(reused_cache, eff_cache_mode, sigma_next) {
					mut d_heun_in := d_aux
					if use_ctrl_hint {
						qp_apply_control_hint_device(d_aux, d_ctrl_hint, d_ctrl_in, lat_elems,
							rt.control_lora_scale, rt.stream)!
						d_heun_in = d_ctrl_in
					}
					mut edm2_skip := f32(0.0)
					mut edm2_out := f32(1.0)
					if plan.edm_precond {
						pc2 := guidance.compute_precond_coeffs(math.max(sigma_next, 1e-6), 0.5)!
						edm2_skip = f32(pc2.c_skip)
						edm2_out = f32(pc2.c_out)
						gpu_qwen.qwen_dit_checked_ok(cuda.diff_edm_precond_f32(unsafe { &f32(d_heun_in) },
							unsafe { &f32(d_heun_in) }, unsafe { &f32(cur_x0) }, n64,
							f32(pc2.c_in), f32(0.0), rt.stream), 'heun.edm_in')!
						d_heun_in = cur_x0
					}
					if can_batch_cfg_step {
						gpu_qwen.qwen_dit_forward_cfg_batched_with_hash(mut rt.dit_weights, &rt.dit_cfg,
							d_heun_in, lat_h, lat_w, f32(sigma_next), step_cond_buf.dev_ptr,
							step_cond_len, step_cond_hash, uncond_buf.dev_ptr, uncond_hash,
							mut kv_cond, mut kv_uncond, use_prefix_kv, true, eff_loras,
							eff_lora_epoch, &ctrl_input, d_cond_vel, d_uncond_vel, d_nf,
							rt.stream)!
					} else {
						gpu_qwen.qwen_dit_forward_with_hash(mut rt.dit_weights, &rt.dit_cfg, d_heun_in,
							lat_h, lat_w, f32(sigma_next), step_cond_buf.dev_ptr, step_cond_len,
							step_cond_hash, mut kv_cond, use_prefix_kv, true, eff_loras,
							eff_lora_epoch, &ctrl_input, d_cond_vel, d_nf, rt.stream)!
						if use_cfg {
							gpu_qwen.qwen_dit_forward_with_hash(mut rt.dit_weights, &rt.dit_cfg, d_heun_in,
								lat_h, lat_w, f32(sigma_next), uncond_buf.dev_ptr, uncond_len,
								uncond_hash, mut kv_uncond, use_prefix_kv, true, eff_loras,
								eff_lora_epoch, &ctrl_input, d_uncond_vel, d_nf, rt.stream)!
						}
					}
					if use_pag {
						kv_cond.pag_perturb_blk = rt.dit_cfg.num_layers / 2
						gpu_qwen.qwen_dit_forward_with_hash(mut rt.dit_weights, &rt.dit_cfg, d_heun_in,
							lat_h, lat_w, f32(sigma_next), step_cond_buf.dev_ptr, step_cond_len,
							step_cond_hash, mut kv_cond, use_prefix_kv, true, eff_loras,
							eff_lora_epoch, &ctrl_input, d_pert_vel, d_nf, rt.stream)!
						kv_cond.pag_perturb_blk = -1
					}
					if use_regional {
						base_c2 := qp_d2h_f32(d_cond_vel, lat_elems, rt.stream, 'regional.h2_base')!
						zone_preds.clear()
						for zi, ze in zone_entries {
							gpu_qwen.qwen_dit_forward_with_hash(mut rt.dit_weights, &rt.dit_cfg, d_heun_in,
								lat_h, lat_w, f32(sigma_next), ze.buf.dev_ptr, ze.length, ze.hash,
								mut zone_kvs[zi], use_prefix_kv, true, eff_loras, eff_lora_epoch,
								&ctrl_input, d_zone_vel, d_nf, rt.stream)!
							zone_preds << qp_d2h_f32(d_zone_vel, lat_elems, rt.stream,
								'regional.h2_zone_${zi}')!
						}
						bc2 := core.blend_regional_latents_f32(base_c2, zone_preds, zone_masks, z_dim, lat_h,
							lat_w)!
						h2d_stage.upload_f32(d_cond_vel, bc2, rt.stream, 'regional.h2_out')!
					}
					if use_ref_adain && sigma_next > 1e-6 {
						lat_h2 := qp_d2h_f32(d_aux, lat_elems, rt.stream, 'ref_adain.h2_lat')!
						c_h2 := qp_d2h_f32(d_cond_vel, lat_elems, rt.stream, 'ref_adain.h2_cond')!
						u_h2 := if use_cfg {
							qp_d2h_f32(d_uncond_vel, lat_elems, rt.stream, 'ref_adain.h2_uncond')!
						} else {
							empty_f32
						}
						ac2, au2 := qp_apply_reference_adain_flow_f32(c_h2, u_h2, lat_h2,
							host_ref_lat, z_dim, lat_h * lat_w, f32(sigma_next), use_cfg,
							plan.reference_guide)!
						h2d_stage.upload_f32(d_cond_vel, ac2, rt.stream, 'ref_adain.h2_cond_out')!
						if use_cfg {
							h2d_stage.upload_f32(d_uncond_vel, au2, rt.stream, 'ref_adain.h2_uncond_out')!
						}
					}
					eff_g := if use_cfg { stage.cfg_scale } else { f32(1.0) }
					// Snapshot APG momentum so the corrector evaluation does not double-mutate state.
					mut apg_snap := apg_state
					qp_apply_guidance_gpu(plan, d_cond_vel, d_uncond_vel, d_pert_vel, cur_x0,
						lat_elems, z_dim, lat_h * lat_w, lat_h, lat_w, eff_g, use_cfg, step_idx,
						mut apg_snap, d_guidance_pair, rt.stream)!
					if plan.edm_precond {
						gpu_qwen.qwen_dit_checked_ok(cuda.diff_edm_precond_f32(unsafe { &f32(d_aux) },
							unsafe { &f32(cur_x0) }, unsafe { &f32(d_cond_vel) }, n64, edm2_skip,
							edm2_out, rt.stream), 'heun.edm_out')!
						gpu_qwen.qwen_dit_checked_ok(cuda.diff_heun_step_f32(unsafe { &f32(cur_lat) },
							unsafe { &f32(d_cfg) }, unsafe { &f32(d_cond_vel) },
							unsafe { &f32(nxt_lat) }, n64, dt, rt.stream), 'sampler.heun')!
					} else {
						gpu_qwen.qwen_dit_checked_ok(cuda.diff_heun_step_f32(unsafe { &f32(cur_lat) },
							unsafe { &f32(d_cfg) }, unsafe { &f32(cur_x0) },
							unsafe { &f32(nxt_lat) }, n64, dt, rt.stream), 'sampler.heun')!
					}
				} else {
					gpu_qwen.qwen_dit_checked_ok(cuda.memcpy_async(nxt_lat, d_aux, lat_bytes,
						cuda.cuda_memcpy_device_to_device, rt.stream), 'sampler.heun_last')!
				}
			}
			.dpmpp_2m {
				gpu_qwen.qwen_dit_checked_ok(cuda.diff_velocity_to_x0_f32(unsafe { &f32(cur_lat) },
					unsafe { &f32(d_cfg) }, unsafe { &f32(cur_x0) }, n64, f32(sigma),
					rt.stream), 'dpmpp_2m.velocity_to_x0')!
				alpha_r, b1, b2 := core.dpmpp_2m_coeffs(sigma, sigma_next, sigma_prev)
				one_minus := 1.0 - alpha_r
				gpu_weights.dpmpp_2m_step_f32(unsafe { &f32(cur_lat) }, unsafe { &f32(cur_x0) },
					unsafe { &f32(prev_d) }, unsafe { &f32(nxt_lat) }, n64, f32(alpha_r),
					f32(one_minus * b1), f32(one_minus * b2), rt.stream)!
				prev_d, cur_x0 = cur_x0, prev_d
				have_prev_d = true
			}
			.dpmpp_2m_sde {
				gpu_qwen.qwen_dit_checked_ok(cuda.diff_velocity_to_x0_f32(unsafe { &f32(cur_lat) },
					unsafe { &f32(d_cfg) }, unsafe { &f32(cur_x0) }, n64, f32(sigma),
					rt.stream), 'dpmpp_2m_sde.velocity_to_x0')!
				prev_ptr := if have_prev_d && h_prev != 0.0 {
					unsafe { &f32(prev_d) }
				} else {
					unsafe { &f32(nil) }
				}
				gpu_qwen.qwen_dit_checked_ok(cuda.diff_dpmpp_2m_sde_step_f32(unsafe { &f32(cur_lat) },
					unsafe { &f32(cur_x0) }, prev_ptr, unsafe { &f32(d_aux) }, n64,
					f32(sigma), f32(sigma_next), f32(h_prev), f32(1.0), u64(stage_seed),
					u32(step_idx), rt.stream), 'sampler.dpmpp_2m_sde')!
				// Adjust x0 coeff from VE (1 - sc^2/sp) to Flow Matching (1 - sc) with exact variance.
				if sigma_next > 0.0 && sigma > 0.0 {
					delta_x0 := f32(sigma_next * (sigma_next / sigma - 1.0))
					gpu_qwen.qwen_dit_checked_ok(cuda.diff_edm_precond_f32(unsafe { &f32(d_aux) },
						unsafe { &f32(cur_x0) }, unsafe { &f32(nxt_lat) }, n64, f32(1.0),
						delta_x0, rt.stream), 'dpmpp_2m_sde.flow_corr')!
					h_prev = -math.log(sigma_next / sigma)
				} else {
					gpu_qwen.qwen_dit_checked_ok(cuda.memcpy_async(nxt_lat, d_aux, lat_bytes,
						cuda.cuda_memcpy_device_to_device, rt.stream), 'dpmpp_2m_sde.last')!
				}
				prev_d, cur_x0 = cur_x0, prev_d
				have_prev_d = true
			}
			.unipc {
				gpu_qwen.qwen_dit_checked_ok(cuda.diff_velocity_to_x0_f32(unsafe { &f32(cur_lat) },
					unsafe { &f32(d_cfg) }, unsafe { &f32(cur_x0) }, n64, f32(sigma),
					rt.stream), 'unipc.velocity_to_x0')!
				if sigma_next > 0.0 && sigma > 0.0 && sigma < 1.0 && sigma_next < 1.0 {
					ap := 1.0 - sigma
					ac := 1.0 - sigma_next
					h_cur := math.log(ac / sigma_next) - math.log(ap / sigma)
					use_prev := have_prev_d && h_prev != 0.0 && ((h_prev > 0.0) == (h_cur > 0.0))
					prev_ptr := if use_prev {
						unsafe { &f32(prev_d) }
					} else {
						unsafe { &f32(nil) }
					}
					gpu_qwen.qwen_dit_checked_ok(cuda.diff_unipc_bh2_step_f32(unsafe { &f32(cur_lat) },
						unsafe { &f32(cur_x0) }, prev_ptr, unsafe { &f32(nxt_lat) }, n64,
						f32(ap), f32(sigma), f32(ac), f32(sigma_next), f32(h_prev), 0,
						rt.stream), 'sampler.unipc')!
					h_prev = h_cur
				} else {
					gpu_weights.flow_euler_step_f32(unsafe { &f32(cur_lat) }, unsafe { &f32(d_cfg) },
						unsafe { &f32(nxt_lat) }, n64, dt, rt.stream)!
				}
				prev_d, cur_x0 = cur_x0, prev_d
				have_prev_d = true
			}
			.ddim {
				// Exact deterministic Flow ODE step: x_next = (1 - sn) * x0 + sn * eps.
				gpu_qwen.qwen_dit_checked_ok(cuda.diff_velocity_to_x0_f32(unsafe { &f32(cur_lat) },
					unsafe { &f32(d_cfg) }, unsafe { &f32(cur_x0) }, n64, f32(sigma),
					rt.stream), 'ddim.velocity_to_x0')!
				if sigma <= 1e-6 || sigma_next <= 0.0 {
					gpu_weights.flow_euler_step_f32(unsafe { &f32(cur_lat) }, unsafe { &f32(d_cfg) },
						unsafe { &f32(nxt_lat) }, n64, dt, rt.stream)!
				} else if sigma >= 1.0 - 1e-6 {
					// At sigma == 1.0, x_t == eps directly; avoid division blowup.
					gpu_qwen.qwen_dit_checked_ok(cuda.diff_edm_precond_f32(unsafe { &f32(cur_x0) },
						unsafe { &f32(cur_lat) }, unsafe { &f32(nxt_lat) }, n64,
						f32(1.0 - sigma_next), f32(sigma_next), rt.stream), 'ddim.flow_s1')!
				} else {
					gpu_qwen.qwen_dit_checked_ok(cuda.diff_ddim_x0_to_eps_f32(unsafe { &f32(cur_lat) },
						unsafe { &f32(cur_x0) }, unsafe { &f32(d_aux) }, n64,
						f32(1.0 - sigma), f32(sigma), rt.stream), 'ddim.flow_x0_to_eps')!
					gpu_qwen.qwen_dit_checked_ok(cuda.diff_edm_precond_f32(unsafe { &f32(cur_x0) },
						unsafe { &f32(d_aux) }, unsafe { &f32(nxt_lat) }, n64,
						f32(1.0 - sigma_next), f32(sigma_next), rt.stream), 'ddim.flow_step')!
				}
			}
		}

		// Device-resident 1-channel spatial inpaint + soft-blend kernel (zero CPU recompute / H2D sync).
		if use_inpaint_blend {
			sn := f32(sigma_next)
			one_m := f32(1.0) - sn
			gpu_qwen.qwen_dit_checked_ok(cuda.diff_edm_precond_f32(unsafe { &f32(d_z_init) },
				unsafe { &f32(d_eps_init) }, unsafe { &f32(d_known) }, n64, one_m, sn,
				rt.stream), 'inpaint.known')!
			soft_en := if plan.soft_blend.enabled { i32(1) } else { i32(0) }
			step_frac_next := if total_steps > 0 {
				f32(math.min(1.0, f64(step_idx + 1) / f64(total_steps)))
			} else {
				f32(1.0)
			}
			gpu_qwen.qwen_dit_checked_ok(cuda.diff_inpaint_blend_spatial_f32(unsafe { &f32(nxt_lat) },
				unsafe { &f32(d_known) }, unsafe { &f32(d_lat_mask) }, unsafe { &f32(d_aux) },
				i32(z_dim), i32(lat_h * lat_w), soft_en, step_frac_next,
				plan.soft_blend.schedule_bias, plan.soft_blend.transition_contrast,
				plan.soft_blend.preservation_strength, rt.stream), 'inpaint.blend_spatial')!
			nxt_lat, d_aux = d_aux, nxt_lat
		}

		cur_lat, nxt_lat = nxt_lat, cur_lat
		if rt.preview_cb != unsafe { nil }
			&& qp_should_emit_preview(step_idx, total_steps, rt.preview_interval) {
			prev_host := qp_d2h_f32(cur_lat, lat_elems, rt.stream, 'preview.latent')!
			_ = qp_emit_latent_preview(prev_host, z_dim, lat_h, lat_w, step_idx, total_steps,
				rt.preview_interval, rt.preview_cb) or {
				eprintln('WARN: qwen latent preview failed at step ${step_idx + 1}/${total_steps}: ${err}')
				false
			}
		}
		if rt.progress_cb != unsafe { nil } {
			rt.progress_cb(step_idx + 1, total_steps)
		}
	}

	// Single end-of-stage non-finite flush covering all eager and graph-replayed steps.
	gpu_weights.flush_nonfinite_count(d_nf, 'generate_gpu.stage_${stage_idx}', rt.stream)!
	// Drain any pending staged H2D uploads and surface sync errors before returning.
	h2d_stage.sync_all()!

	// Keep final latent device-resident for next stage or direct VAE decode.
	d_out := cuda.malloc_device(lat_bytes)!
	gpu_qwen.qwen_dit_checked_ok(cuda.memcpy_async(d_out, cur_lat, lat_bytes,
		cuda.cuda_memcpy_device_to_device, rt.stream), 'stage.out_lat_d2d') or {
		core.sync_stream_log(rt.stream, 'run_qwen_stage_gpu.out_lat_err_cleanup')
		cuda.free_device(d_out)
		return err
	}
	return GpuStageLatent{
		ptr:   d_out
		elems: lat_elems
		h:     lat_h
		w:     lat_w
	}
}

// qp_normalize_control_map_rgb converts a decoded control map (c=1..4) to
// validated 3-channel RGB at exact (stage_w, stage_h), respecting resize_mode.
pub fn qp_normalize_control_map_rgb(img &core.DecodedPixels, stage_w int, stage_h int, resize_mode core.ControlResizeMode) !core.DecodedPixels {
	if img == unsafe { nil } {
		return error('generate_gpu: control map image must be non-nil')
	}
	if stage_w <= 0 || stage_h <= 0 {
		return error('generate_gpu: invalid control map target dims ${stage_w}x${stage_h}')
	}
	if resize_mode == .just_resize {
		return normalize_init_image_rgb(img, stage_w, stage_h)
	}
	rgb := normalize_init_image_rgb(img, img.width, img.height)!
	return imaging.resize_pixels_with_mode(&rgb, stage_w, stage_h, resize_mode)
}

// blend_multi_control_maps_f32 fuses multiple enabled ControlNet unit maps into
// a single normalized weighted RGB map for Qwen Fun-ControlNet conditioning.
// Validates matching lengths, positive dimensions, and finite non-negative weights.
pub fn blend_multi_control_maps_f32(imgs []core.DecodedPixels, units []core.ControlNetUnit, target_w int, target_h int, step_frac f32) !core.DecodedPixels {
	if imgs.len == 0 || units.len == 0 {
		return error('blend_multi_control_maps_f32: imgs and units must be non-empty')
	}
	if imgs.len != units.len {
		return error('blend_multi_control_maps_f32: imgs (${imgs.len}) != units (${units.len})')
	}
	if target_w <= 0 || target_h <= 0 {
		return error('blend_multi_control_maps_f32: invalid target dims ${target_w}x${target_h}')
	}
	if !core.is_finite_f32(step_frac) || step_frac < 0.0 || step_frac > 1.0 {
		return error('blend_multi_control_maps_f32: invalid step_frac ${step_frac}')
	}
	mut weights := []f64{len: units.len}
	mut sum_w := 0.0
	for i, u in units {
		if !core.is_finite_f32(u.weight) || u.weight < 0.0 || u.weight > 4.0 {
			return error('blend_multi_control_maps_f32: unit[${i}] invalid weight ${u.weight}')
		}
		if !u.enabled || u.weight == 0.0 || step_frac < u.guidance_start
			|| step_frac > u.guidance_end {
			weights[i] = 0.0
			continue
		}
		eff := f64(core.controlnet_effective_weight(&u, step_frac, 0, 1))
		if !guidance.is_finite_f64(eff) || eff < 0.0 {
			return error('blend_multi_control_maps_f32: unit[${i}] invalid effective weight ${eff}')
		}
		weights[i] = eff
		sum_w += eff
	}
	out_elems := target_w * target_h * 3
	if sum_w == 0.0 {
		return core.DecodedPixels{
			pixels:   []u8{len: out_elems}
			width:    target_w
			height:   target_h
			channels: 3
			mime:     'image/png'
		}
	}
	mut accum := []f64{len: out_elems}
	for i, img in imgs {
		nw := weights[i] / sum_w
		if nw == 0.0 {
			continue
		}
		resized := qp_normalize_control_map_rgb(&img, target_w, target_h, units[i].resize_mode)!
		ch := resized.channels
		if ch != 3 || resized.pixels.len != target_w * target_h * ch {
			return error('blend_multi_control_maps_f32: invalid decoded map[${i}] channels=${ch}')
		}
		hw := target_w * target_h
		for p := 0; p < hw; p++ {
			src_off := p * ch
			dst_off := p * 3
			accum[dst_off] += nw * f64(resized.pixels[src_off])
			accum[dst_off + 1] += nw * f64(resized.pixels[src_off + 1])
			accum[dst_off + 2] += nw * f64(resized.pixels[src_off + 2])
		}
	}
	mut out := []u8{len: out_elems}
	for i, v in accum {
		rounded := int(math.round(v))
		out[i] = if rounded < 0 {
			u8(0)
		} else if rounded > 255 {
			u8(255)
		} else {
			u8(rounded)
		}
	}
	return core.DecodedPixels{
		pixels:   out
		width:    target_w
		height:   target_h
		channels: 3
		mime:     'image/png'
	}
}

pub fn qp_fun_control_weights_for_step(stage &core.WorkflowStage, num_layers int, step_frac f32) ![]f32 {
	mut enabled := []core.ControlNetUnit{}
	for u in stage.controlnets {
		if u.enabled {
			enabled << u
		}
	}
	if enabled.len == 0 {
		return error('qp_fun_control_weights_for_step: missing enabled stage.controlnets unit')
	}
	mut weights := []f32{len: num_layers}
	for l := 0; l < num_layers; l++ {
		mut sum := 0.0
		for u in enabled {
			sum += f64(core.controlnet_effective_weight(&u, step_frac, l, num_layers))
		}
		if sum > 4.0 {
			sum = 4.0
		}
		weights[l] = f32(sum)
	}
	return weights
}
