module gpu_sd_flux

import cuda
import math
import diffusion.core
import diffusion.cpu_arch
import diffusion.gpu_weights

// gpu_flux_forward_core is the canonical single-source Flux.1/Flux.2 forward pass for
// bsz in {1, 2}. Supports optional per-branch GpuFluxTextKvCache (step-invariant txt_in
// projection + block-0 post-QK-norm text Q/K/V reuse), mid-depth identity-attention PAG
// perturbation, and CUDA Graph capture (in_graph=true with pre-allocated d_t_val/d_g_val).
pub fn gpu_flux_forward_core(mut w gpu_weights.GpuModelWeights, cfg &cpu_arch.FluxConfig, mut scratch FluxScratch, bsz int, pag_perturb_mid bool, in_graph bool, kv_cond &GpuFluxTextKvCache, kv_uncond &GpuFluxTextKvCache, d_latent_bf16 voidptr, lat_h int, lat_w int, d_txt_cond_bf16 voidptr, d_txt_uncond_bf16 voidptr, txt_len int, d_pooled_cond_bf16 voidptr, d_pooled_uncond_bf16 voidptr, t_val f32, guidance_val f32, d_t_val voidptr, d_g_val voidptr, loras map[string][]gpu_weights.GpuLoraAdapter, d_cond_out_target voidptr, d_uncond_out_target voidptr, d_cond_txt_hash_in voidptr, d_uncond_txt_hash_in voidptr, d_nonfinite &int, stream cuda.Stream) !gpu_weights.GpuTensorBuf {
	_ = d_cond_txt_hash_in
	_ = d_uncond_txt_hash_in
	if bsz != 1 && bsz != 2 {
		return error('gpu_flux_forward_core: invalid bsz=${bsz} (expected 1 or 2)')
	}
	if cfg == unsafe { nil } || d_latent_bf16 == unsafe { nil }
		|| d_txt_cond_bf16 == unsafe { nil } || d_pooled_cond_bf16 == unsafe { nil }
		|| d_nonfinite == unsafe { nil } {
		return error('gpu_flux_forward: required pointers must be non-nil')
	}
	if bsz == 2 && (d_txt_uncond_bf16 == unsafe { nil } || d_pooled_uncond_bf16 == unsafe { nil }
		|| d_cond_out_target == unsafe { nil } || d_uncond_out_target == unsafe { nil }) {
		return error('gpu_flux_forward: bsz=2 requires non-nil uncond inputs and output targets')
	}
	if bsz == 2 && kv_cond != unsafe { nil } && voidptr(kv_cond) == voidptr(kv_uncond)
		&& (d_txt_cond_bf16 != d_txt_uncond_bf16 || d_pooled_cond_bf16 != d_pooled_uncond_bf16) {
		return error('gpu_flux_forward: bsz=2 cannot alias kv_cond and kv_uncond when cond/uncond inputs differ')
	}
	if in_graph && (d_t_val == unsafe { nil } || (cfg.guidance_embeds && d_g_val == unsafe { nil })) {
		return error('gpu_flux_forward: in_graph requires non-nil d_t_val (and d_g_val when guidance_embeds)')
	}
	if lat_h <= 0 || lat_w <= 0 || lat_h % 2 != 0 || lat_w % 2 != 0 || txt_len <= 0 {
		return error('gpu_flux_forward: invalid dims lat=${lat_h}x${lat_w} (must be even) txt_len=${txt_len}')
	}
	if cfg.axes_dims_rope.len != 3 {
		return error('gpu_flux_forward: axes_dims_rope must have 3 entries')
	}
	if !core.is_finite_f32(t_val) || !core.is_finite_f32(guidance_val) {
		return error('gpu_flux_forward: non-finite t=${t_val} or guidance=${guidance_val}')
	}
	gfl_validate_loras(loras)!
	scratch.arena.reset()

	h := cfg.hidden_size
	mlp_h := int(math.round(f64(h) * f64(cfg.mlp_ratio)))
	lat_c := cfg.in_channels / 4
	out_c := cfg.out_channels / 4
	ph := lat_h / 2
	pw := lat_w / 2
	img_len := ph * pw
	total_len := txt_len + img_len
	row_bytes := core.checked_mul_u64(u64(h), u64(2))!
	img_bytes := core.checked_mul_u64(u64(img_len), row_bytes)!
	txt_bytes := core.checked_mul_u64(u64(txt_len), row_bytes)!
	t_bits := math.f32_bits(t_val)
	g_bits := math.f32_bits(guidance_val)
	lora_ep := gfl_flux_kv_lora_epoch(loras)

	// On-device 2x2 patchify CHW latent [lat_c, lat_h, lat_w] -> [img_len, in_channels].
	d_packed, _ := gfl_arena_bf16(mut scratch.arena, img_len, cfg.in_channels)!
	d2_check_rc(cuda.diff_patchify_bf16(d_latent_bf16, d_packed, 1, lat_c, lat_h, lat_w, 2,
		stream), 'flux.patchify_bf16')!

	// Image projection runs once and replicates into batch slot 1 when bsz==2.
	d_img, _ := gfl_arena_bf16(mut scratch.arena, bsz * img_len, h)!
	gfl_run_linear(mut w, mut scratch.arena, ['img_in', 'x_embedder'], d_packed, d_img, img_len,
		cfg.in_channels, h, true, loras, 'flux.img_in', stream)!
	if bsz == 2 {
		d2_check_rc(cuda.memcpy_async(gfl_ptr_off(d_img, img_bytes), d_img, img_bytes,
			cuda.cuda_memcpy_device_to_device, stream), 'flux.img_b2_dup')!
	}

	// Text projections (reuse GpuFluxTextKvCache when provided; copy to mutable arena buf).
	d_txt, _ := gfl_arena_bf16(mut scratch.arena, bsz * txt_len, h)!
	mut kv0_hit_b0 := false
	mut kv0_hit_b1 := false
	mut kv0_update := false
	mut pool_hash_b0 := u64(0)
	mut pool_hash_b1 := u64(0)
	txt_in_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(txt_len), u64(cfg.context_in_dim))!,
		u64(2))!
	pool_bytes := core.checked_mul_u64(u64(cfg.pooled_in_dim), u64(2))!

	w_epoch := if kv_cond != unsafe { nil } || (bsz == 2 && kv_uncond != unsafe { nil }) {
		unet_weights_epoch(&w)
	} else {
		u64(0)
	}
	mut th0 := u64(0)
	mut th1 := u64(0)
	if kv_cond != unsafe { nil } {
		mut c0 := unsafe { &GpuFluxTextKvCache(kv_cond) }
		if in_graph {
			if !c0.valid || c0.d_txt_proj == unsafe { nil } || c0.weights_ptr != voidptr(&w)
				|| c0.weights_epoch != w_epoch || c0.arch != cfg.arch || c0.hidden_size != h
				|| c0.context_in_dim != cfg.context_in_dim || c0.num_heads != cfg.num_heads
				|| c0.head_dim != cfg.head_dim || c0.norm_eps != cfg.norm_eps
				|| c0.lora_epoch != lora_ep || c0.txt_ptr != d_txt_cond_bf16
				|| c0.txt_len != txt_len {
				return error('gpu_flux_forward: kv_cond must be pre-populated before graph capture')
			}
		} else {
			th0 = gpu_weights.qwen_dit_hash_bf16_device(d_txt_cond_bf16, txt_in_bytes, stream)!
			pool_hash_b0 = gpu_weights.qwen_dit_hash_bf16_device(d_pooled_cond_bf16, pool_bytes, stream)!
			p0 := gfl_flux_kv_ensure_proj(mut c0, mut w, mut scratch.arena, cfg, d_txt_cond_bf16,
				txt_len, th0, w_epoch, lora_ep, loras, stream)!
			if p0 == unsafe { nil } {
				return error('gpu_flux_forward: gfl_flux_kv_ensure_proj returned nil for cond')
			}
			kv0_hit_b0 = c0.kv0_valid && c0.d_tq0 != unsafe { nil } && c0.kv0_t_bits == t_bits
				&& c0.kv0_g_bits == g_bits && c0.kv0_guid_emb == cfg.guidance_embeds
				&& c0.kv0_pool_ptr == d_pooled_cond_bf16 && c0.kv0_pool_hash == pool_hash_b0
		}
		d2_check_rc(cuda.memcpy_async(d_txt, c0.d_txt_proj, txt_bytes,
			cuda.cuda_memcpy_device_to_device, stream), 'flux.txt_kv.copy_b0')!
	} else {
		gfl_run_linear(mut w, mut scratch.arena, ['txt_in', 'context_embedder'], d_txt_cond_bf16,
			d_txt, txt_len, cfg.context_in_dim, h, true, loras, 'flux.txt_in', stream)!
	}

	if bsz == 2 {
		d_txt_b1 := gfl_ptr_off(d_txt, txt_bytes)
		if kv_uncond != unsafe { nil } {
			mut c1 := unsafe { &GpuFluxTextKvCache(kv_uncond) }
			if in_graph {
				if !c1.valid || c1.d_txt_proj == unsafe { nil } || c1.weights_ptr != voidptr(&w)
					|| c1.weights_epoch != w_epoch || c1.arch != cfg.arch || c1.hidden_size != h
					|| c1.context_in_dim != cfg.context_in_dim || c1.num_heads != cfg.num_heads
					|| c1.head_dim != cfg.head_dim || c1.norm_eps != cfg.norm_eps
					|| c1.lora_epoch != lora_ep || c1.txt_ptr != d_txt_uncond_bf16
					|| c1.txt_len != txt_len {
					return error('gpu_flux_forward: kv_uncond must be pre-populated before graph capture')
				}
			} else {
				th1 = gpu_weights.qwen_dit_hash_bf16_device(d_txt_uncond_bf16, txt_in_bytes, stream)!
				pool_hash_b1 = gpu_weights.qwen_dit_hash_bf16_device(d_pooled_uncond_bf16, pool_bytes, stream)!
				if kv_cond != unsafe { nil } && voidptr(kv_cond) == voidptr(kv_uncond)
					&& (th0 != th1 || pool_hash_b0 != pool_hash_b1) {
					return error('gpu_flux_forward: bsz=2 cannot alias kv_cond and kv_uncond when cond/uncond inputs differ')
				}
				p1 := gfl_flux_kv_ensure_proj(mut c1, mut w, mut scratch.arena, cfg,
					d_txt_uncond_bf16, txt_len, th1, w_epoch, lora_ep, loras, stream)!
				if p1 == unsafe { nil } {
					return error('gpu_flux_forward: gfl_flux_kv_ensure_proj returned nil for uncond')
				}
				kv0_hit_b1 = c1.kv0_valid && c1.d_tq0 != unsafe { nil }
					&& c1.kv0_t_bits == t_bits && c1.kv0_g_bits == g_bits
					&& c1.kv0_guid_emb == cfg.guidance_embeds
					&& c1.kv0_pool_ptr == d_pooled_uncond_bf16 && c1.kv0_pool_hash == pool_hash_b1
			}
			d2_check_rc(cuda.memcpy_async(d_txt_b1, c1.d_txt_proj, txt_bytes,
				cuda.cuda_memcpy_device_to_device, stream), 'flux.txt_kv.copy_b1')!
		} else {
			gfl_run_linear(mut w, mut scratch.arena, ['txt_in', 'context_embedder'],
				d_txt_uncond_bf16, d_txt_b1, txt_len, cfg.context_in_dim, h, true, loras,
				'flux.txt_in_u', stream)!
		}
	}
	if !in_graph && (kv_cond != unsafe { nil } || (bsz == 2 && kv_uncond != unsafe { nil })) {
		all_hit := if bsz == 1 { kv0_hit_b0 } else { kv0_hit_b0 && kv0_hit_b1 }
		kv0_update = !all_hit
	}

	// Time + pooled vector + optional guidance conditioning per batch item.
	d_temb, _ := gfl_arena_bf16(mut scratch.arena, 1, cfg.time_embed_dim)!
	d_t_vec, _ := gfl_arena_bf16(mut scratch.arena, 1, h)!
	d_g_vec, _ := gfl_arena_bf16(mut scratch.arena, 1, h)!
	d_vec, _ := gfl_arena_bf16(mut scratch.arena, bsz, h)!
	d_vec_tmp, _ := gfl_arena_bf16(mut scratch.arena, 1, h)!

	if in_graph {
		d2_check_rc(cuda.diff_sinusoidal_embed_ex_bf16(unsafe { &f32(d_t_val) }, d_temb, 1,
			i32(cfg.time_embed_dim), f32(10000.0), 1, 0, stream), 'flux.sinu_t_ex')!
	} else {
		d2_check_rc(cuda.diff_sinusoidal_embed_bf16(t_val, d_temb, cfg.time_embed_dim,
			f32(10000.0), f32(1000.0), 1, stream), 'flux.sinu_t')!
	}
	gfl_run_mlp2(mut w, mut scratch.arena, ['time_in', 'time_text_embed.timestep_embedder'],
		d_temb, d_t_vec, cfg.time_embed_dim, h, loras, 'flux.time_in', stream)!
	if cfg.guidance_embeds {
		if in_graph {
			d2_check_rc(cuda.diff_sinusoidal_embed_ex_bf16(unsafe { &f32(d_g_val) }, d_temb, 1,
				i32(cfg.time_embed_dim), f32(10000.0), 1, 0, stream), 'flux.sinu_g_ex')!
		} else {
			d2_check_rc(cuda.diff_sinusoidal_embed_bf16(guidance_val, d_temb, cfg.time_embed_dim,
				f32(10000.0), f32(1000.0), 1, stream), 'flux.sinu_g')!
		}
		gfl_run_mlp2(mut w, mut scratch.arena, [
			'guidance_in',
			'time_text_embed.guidance_embedder',
		], d_temb, d_g_vec, cfg.time_embed_dim, h, loras, 'flux.guidance_in', stream)!
		d2_check_rc(cuda.diff_add_bias_bf16(d_t_vec, d_g_vec, d_t_vec, 1, h, 0, f32(1.0),
			stream), 'flux.time_guid_add')!
	}
	for b := 0; b < bsz; b++ {
		d_pool_b := if b == 0 { d_pooled_cond_bf16 } else { d_pooled_uncond_bf16 }
		d_vec_b := gfl_ptr_off(d_vec, u64(b) * row_bytes)
		gfl_run_mlp2(mut w, mut scratch.arena, ['vector_in', 'time_text_embed.text_embedder'],
			d_pool_b, d_vec_tmp, cfg.pooled_in_dim, h, loras, 'flux.vector_in', stream)!
		d2_check_rc(cuda.diff_add_bias_bf16(d_t_vec, d_vec_tmp, d_vec_b, 1, h, 0, f32(1.0),
			stream), 'flux.vector_in_add')!
	}
	d2_check_rc(cuda.diff_act_bf16(d_vec, d_vec, i64(bsz) * i64(h), 0, stream),
		'flux.vec_silu')!

	// Reuse cached 3D RoPE position IDs (in_graph requires pre-warmed d_pos3).
	if in_graph && (!scratch.pos3_valid || scratch.d_pos3 == unsafe { nil }
		|| scratch.pos3_txt_len != txt_len || scratch.pos3_ph != ph || scratch.pos3_pw != pw) {
		return error('gpu_flux_forward: pos3 cache must be pre-warmed before graph capture')
	}
	d_pos := scratch.get_pos3(txt_len, ph, pw, stream)!

	// Allocate reusable bsz-scaled workspace buffers once from arena.
	rows := bsz * total_len
	d_imod, _ := gfl_arena_bf16(mut scratch.arena, bsz, 6 * h)!
	d_tmod, _ := gfl_arena_bf16(mut scratch.arena, bsz, 6 * h)!
	d_smod, _ := gfl_arena_bf16(mut scratch.arena, bsz, 3 * h)!
	d_norm, _ := gfl_arena_bf16(mut scratch.arena, rows, h)!
	d_lin1, _ := gfl_arena_bf16(mut scratch.arena, rows, 3 * h + mlp_h)!
	jq_cols := if mlp_h > h { mlp_h } else { h }
	d_jq, _ := gfl_arena_bf16(mut scratch.arena, rows, jq_cols)!
	d_jk, _ := gfl_arena_bf16(mut scratch.arena, rows, h)!
	d_jv, _ := gfl_arena_bf16(mut scratch.arena, rows, h)!
	d_ja, _ := gfl_arena_bf16(mut scratch.arena, rows, h)!
	d_cat, _ := gfl_arena_bf16(mut scratch.arena, rows, h + mlp_h)!

	// Dual-stream blocks (mid-depth PAG hook matches gpu_unet_sd.v).
	mid_dbl := cfg.num_double_blocks / 2
	for bi := 0; bi < cfg.num_double_blocks; bi++ {
		gfl_flux_run_double_block_b(mut w, mut scratch.arena, cfg, bi, bsz,
			pag_perturb_mid && bi == mid_dbl, d_img, d_txt, img_len, txt_len, d_vec, d_pos,
			d_imod, d_tmod, d_norm, d_lin1, d_jq, d_jk, d_jv, d_ja, d_cat, loras, kv_cond,
			kv_uncond, bi == 0 && kv0_hit_b0, bi == 0 && kv0_hit_b1, bi == 0 && kv0_update,
			t_bits, g_bits, d_pooled_cond_bf16, pool_hash_b0, d_pooled_uncond_bf16,
			pool_hash_b1, stream)!
	}

	// Pack [txt, img] per batch item into joint sequence buffer [bsz, total_len, h].
	d_joint, _ := gfl_arena_bf16(mut scratch.arena, rows, h)!
	total_bytes := core.checked_mul_u64(u64(total_len), row_bytes)!
	for b := 0; b < bsz; b++ {
		jb := gfl_ptr_off(d_joint, u64(b) * total_bytes)
		d2_check_rc(cuda.memcpy_async(jb, gfl_ptr_off(d_txt, u64(b) * txt_bytes), txt_bytes,
			cuda.cuda_memcpy_device_to_device, stream), 'flux.joint_pack_txt')!
		d2_check_rc(cuda.memcpy_async(gfl_ptr_off(jb, txt_bytes),
			gfl_ptr_off(d_img, u64(b) * img_bytes), img_bytes,
			cuda.cuda_memcpy_device_to_device, stream), 'flux.joint_pack_img')!
	}

	mid_sgl := cfg.num_single_blocks / 2
	mut has_shared_mod := false
	for si := 0; si < cfg.num_single_blocks; si++ {
		pag_sgl := pag_perturb_mid && cfg.num_double_blocks == 0 && si == mid_sgl
		has_shared_mod = gfl_flux_run_single_block_b(mut w, mut scratch.arena, cfg, si, bsz,
			pag_sgl, has_shared_mod, d_joint, total_len, d_vec, d_pos, d_smod, d_norm, d_lin1,
			d_jq, d_jk, d_jv, d_ja, d_cat, loras, stream)!
	}

	// Final layer on image slice + unpatchify 2x2 back to CHW [out_c, lat_h, lat_w].
	d_fmod, _ := gfl_arena_bf16(mut scratch.arena, bsz, 2 * h)!
	gfl_run_linear(mut w, mut scratch.arena, [
		'final_layer.adaLN_modulation.1',
		'norm_out.linear',
	], d_vec, d_fmod, bsz, h, 2 * h, true, loras, 'flux.final_mod', stream)!
	mod2_bytes := core.checked_mul_u64(row_bytes, u64(2))!
	for b := 0; b < bsz; b++ {
		fm_b := gfl_ptr_off(d_fmod, u64(b) * mod2_bytes)
		gpu_weights.adaln_modulate_bf16(gfl_ptr_off(d_joint, u64(b) * total_bytes + txt_bytes), fm_b,
			gfl_ptr_off(fm_b, row_bytes), gfl_ptr_off(d_norm, u64(b) * img_bytes), img_len, h,
			cfg.norm_eps, stream)!
	}

	d_pred_packed, _ := gfl_arena_bf16(mut scratch.arena, bsz * img_len, cfg.out_channels)!
	gfl_run_linear(mut w, mut scratch.arena, ['final_layer.linear', 'proj_out'], d_norm,
		d_pred_packed, bsz * img_len, h, cfg.out_channels, true, loras, 'flux.final_linear',
		stream)!
	gpu_weights.check_finite_bf16_accum(d_pred_packed, i64(bsz * img_len) * i64(cfg.out_channels),
		d_nonfinite, stream)!

	out_elems := core.checked_mul_u64(core.checked_mul_u64(u64(out_c), u64(lat_h))!, u64(lat_w))!
	out_bytes := core.checked_mul_u64(out_elems, u64(2))!
	pred_batch_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(img_len), u64(cfg.out_channels))!,
		u64(2))!
	use_caller_out := d_cond_out_target != unsafe { nil }
	d_out_c := if use_caller_out { d_cond_out_target } else { cuda.malloc_device(out_bytes)! }
	d2_check_rc(cuda.diff_unpatchify_bf16(d_pred_packed, d_out_c, 1, out_c, lat_h, lat_w, 2,
		stream), 'flux.unpatchify_cond') or {
		if !use_caller_out {
			cuda.free_device(d_out_c)
		}
		return err
	}
	if bsz == 2 {
		d2_check_rc(cuda.diff_unpatchify_bf16(gfl_ptr_off(d_pred_packed, pred_batch_bytes),
			d_uncond_out_target, 1, out_c, lat_h, lat_w, 2, stream), 'flux.unpatchify_uncond')!
	}
	return gpu_weights.GpuTensorBuf{
		name:    'flux_velocity'
		dev_ptr: d_out_c
		bytes:   out_bytes
		dtype:   'BF16'
		shape:   [i64(out_c), i64(lat_h), i64(lat_w)]
	}
}

// gpu_flux_forward_cfg_batched runs conditional and unconditional Flux CFG passes.
// When cond_txt_len == uncond_txt_len, both branches execute together in a single bsz=2
// forward through the canonical gpu_flux_forward_core path; otherwise it falls back cleanly
// to two bsz=1 calls through the same canonical helper.
pub fn gpu_flux_forward_cfg_batched(mut w gpu_weights.GpuModelWeights, cfg &cpu_arch.FluxConfig, mut scratch FluxScratch, kv_cond &GpuFluxTextKvCache, kv_uncond &GpuFluxTextKvCache, d_latent_bf16 voidptr, lat_h int, lat_w int, d_cond_txt_bf16 voidptr, cond_txt_len int, d_cond_pooled_bf16 voidptr, d_uncond_txt_bf16 voidptr, uncond_txt_len int, d_uncond_pooled_bf16 voidptr, t_val f32, guidance_val f32, pag_perturb_mid bool, loras map[string][]gpu_weights.GpuLoraAdapter, d_cond_out voidptr, d_uncond_out voidptr, d_nonfinite &int, stream cuda.Stream) ! {
	if cond_txt_len == uncond_txt_len {
		out := gpu_flux_forward_core(mut w, cfg, mut scratch, 2, pag_perturb_mid, false, kv_cond,
			kv_uncond, d_latent_bf16, lat_h, lat_w, d_cond_txt_bf16, d_uncond_txt_bf16,
			cond_txt_len, d_cond_pooled_bf16, d_uncond_pooled_bf16, t_val, guidance_val,
			unsafe { nil }, unsafe { nil }, loras, d_cond_out, d_uncond_out, unsafe { nil },
			unsafe { nil }, d_nonfinite, stream)!
		if out.dev_ptr == unsafe { nil } || out.bytes == 0 {
			return error('gpu_flux_forward_cfg_batched: bsz=2 returned empty output buffer')
		}
		return
	}
	out_c := gpu_flux_forward_core(mut w, cfg, mut scratch, 1, pag_perturb_mid, false, kv_cond,
		unsafe { nil }, d_latent_bf16, lat_h, lat_w, d_cond_txt_bf16, unsafe { nil },
		cond_txt_len, d_cond_pooled_bf16, unsafe { nil }, t_val, guidance_val, unsafe { nil },
		unsafe { nil }, loras, d_cond_out, unsafe { nil }, unsafe { nil }, unsafe { nil },
		d_nonfinite, stream)!
	if out_c.dev_ptr == unsafe { nil } || out_c.bytes == 0 {
		return error('gpu_flux_forward_cfg_batched: cond bsz=1 returned empty output buffer')
	}
	out_u := gpu_flux_forward_core(mut w, cfg, mut scratch, 1, pag_perturb_mid, false, kv_uncond,
		unsafe { nil }, d_latent_bf16, lat_h, lat_w, d_uncond_txt_bf16, unsafe { nil },
		uncond_txt_len, d_uncond_pooled_bf16, unsafe { nil }, t_val, guidance_val, unsafe { nil },
		unsafe { nil }, loras, d_uncond_out, unsafe { nil }, unsafe { nil }, unsafe { nil },
		d_nonfinite, stream)!
	if out_u.dev_ptr == unsafe { nil } || out_u.bytes == 0 {
		return error('gpu_flux_forward_cfg_batched: uncond bsz=1 returned empty output buffer')
	}
}

// gpu_sd35_forward_cfg_core is the canonical single-source SD3.5 forward pass for bsz==2
// CFG (cond + uncond sharing joint MMDiT blocks and batched GEMMs/QK-RMSNorm/MLP kernels).
fn gpu_sd35_forward_cfg_core(cfg &cpu_arch.Sd35Config, mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, params_cond &GpuSd35ForwardParams, d_uncond_ctx voidptr, d_uncond_pooled voidptr, d_uncond_out voidptr, kv_uncond &GpuSd35TextKvCache, uncond_ctx_hash u64, uncond_pool_hash u64, stream cuda.Stream) ! {
	cfg.validate()!
	if params_cond.d_latent == unsafe { nil } || params_cond.d_context == unsafe { nil }
		|| params_cond.d_pooled == unsafe { nil } || params_cond.d_out_vel == unsafe { nil }
		|| d_uncond_ctx == unsafe { nil } || d_uncond_pooled == unsafe { nil }
		|| d_uncond_out == unsafe { nil } {
		return error('gpu_sd35_forward_cfg_core: required pointers must be non-nil')
	}
	if params_cond.text_kv != unsafe { nil }
		&& voidptr(params_cond.text_kv) == voidptr(kv_uncond)
		&& (params_cond.d_context != d_uncond_ctx || params_cond.d_pooled != d_uncond_pooled
			|| (params_cond.ctx_hash != 0 && uncond_ctx_hash != 0 && params_cond.ctx_hash != uncond_ctx_hash)
			|| (params_cond.pooled_hash != 0 && uncond_pool_hash != 0 && params_cond.pooled_hash != uncond_pool_hash)) {
		return error('gpu_sd35_forward_cfg_core: bsz=2 cannot alias kv_cond and kv_uncond when cond/uncond inputs differ')
	}
	if params_cond.control_units.len > 0 {
		return error('gpu_sd35_forward_cfg_core: ControlNet requires bsz=1 sequential path')
	}
	if params_cond.width <= 0 || params_cond.height <= 0
		|| params_cond.width % cfg.patch_size != 0 || params_cond.height % cfg.patch_size != 0 {
		return error('gpu_sd35_forward_cfg_core: invalid latent dims ${params_cond.width}x${params_cond.height}')
	}
	if params_cond.txt_len <= 0 {
		return error('gpu_sd35_forward_cfg_core: txt_len must be >= 1')
	}
	if !core.is_finite_f32(params_cond.sigma) || !core.is_finite_f32(params_cond.step_frac) {
		return error('gpu_sd35_forward_cfg_core: non-finite sigma or step_frac')
	}

	h := cfg.hidden_size
	h_p := params_cond.height / cfg.patch_size
	w_p := params_cond.width / cfg.patch_size
	img_len := h_p * w_p
	txt_len := params_cond.txt_len
	img_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(img_len), u64(h))!, u64(2))!
	txt_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(txt_len), u64(h))!, u64(2))!
	sig_bits := math.f32_bits(params_cond.sigma)
	lora_ep := sd35_kv_lora_epoch(params_cond.loras_by_key)

	// 1. Patchify + 2D Conv + pos embed once, replicate into batch slot 1.
	mut d_img := scope.alloc(img_bytes * 2)!
	sd35_patchify_conv_gpu(mut w, mut scope, 'patch_proj', params_cond.d_latent,
		cfg.in_channels, params_cond.height, params_cond.width, h, cfg.patch_size, d_img,
		stream)!
	if params_cond.in_graph {
		cache_key := '${h_p}x${w_p}x${h}x${cfg.pos_embed_max_size}'
		if cached := w.pos_embed_cache[cache_key] {
			if cached.dev_ptr == unsafe { nil } || cached.bytes < img_bytes {
				return error('gpu_sd35_forward_cfg_core: pos_embed cache invalid for graph capture')
			}
		} else {
			return error('gpu_sd35_forward_cfg_core: pos_embed must be pre-warmed before graph capture')
		}
	}
	d_pos := sd35_load_or_build_pos_embed(mut w, mut scope, h_p, w_p, h, cfg.pos_embed_max_size,
		stream)!
	d2_check_rc(cuda.diff_add_bias_bf16(d_img, d_pos, d_img, img_len, h, 0, 1.0, stream),
		'sd35.cfg.add_pos_embed')!
	d2_check_rc(cuda.memcpy_async(d2_slice_bf16(d_img, img_len * h), d_img, img_bytes,
		cuda.cuda_memcpy_device_to_device, stream), 'sd35.cfg.img_dup')!

	// 2. Context projections (with optional per-branch GpuSd35TextKvCache).
	mut d_txt := scope.alloc(txt_bytes * 2)!
	mut kv0_hit_b0 := false
	mut kv0_hit_b1 := false
	mut kv0_update := false
	mut pool_hash_b0 := params_cond.pooled_hash
	mut pool_hash_b1 := uncond_pool_hash
	ctx_in_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(txt_len),
		u64(cfg.joint_attention_dim))!, u64(2))!
	pool_bytes := core.checked_mul_u64(u64(cfg.pooled_projection_dim), u64(2))!

	w_epoch := if params_cond.text_kv != unsafe { nil } || kv_uncond != unsafe { nil } {
		unet_weights_epoch(&w)
	} else {
		u64(0)
	}
	mut ch0 := u64(0)
	mut ch1 := u64(0)
	if params_cond.text_kv != unsafe { nil } {
		mut c0 := unsafe { &GpuSd35TextKvCache(params_cond.text_kv) }
		if params_cond.in_graph {
			if !c0.valid || c0.d_txt_proj == unsafe { nil } || c0.weights_ptr != voidptr(&w)
				|| c0.weights_epoch != w_epoch || c0.hidden_size != h
				|| c0.joint_dim != cfg.joint_attention_dim || c0.num_heads != cfg.num_heads
				|| c0.head_dim != cfg.head_dim || c0.norm_eps != cfg.norm_eps
				|| c0.qk_norm_eps != cfg.qk_norm_eps || c0.lora_epoch != lora_ep
				|| c0.ctx_ptr != params_cond.d_context || c0.txt_len != txt_len {
				return error('gpu_sd35_forward_cfg_core: kv_cond must be pre-populated before graph capture')
			}
		} else {
			ch0 = if params_cond.ctx_hash != 0 {
				params_cond.ctx_hash
			} else {
				gpu_weights.qwen_dit_hash_bf16_device(params_cond.d_context, ctx_in_bytes, stream)!
			}
			if pool_hash_b0 == 0 {
				pool_hash_b0 = gpu_weights.qwen_dit_hash_bf16_device(params_cond.d_pooled, pool_bytes,
					stream)!
			}
			p0 := sd35_kv_ensure_proj(mut c0, mut w, mut scope, cfg, params_cond.d_context,
				txt_len, ch0, w_epoch, lora_ep, stream)!
			if p0 == unsafe { nil } {
				return error('gpu_sd35_forward_cfg_core: sd35_kv_ensure_proj returned nil for cond')
			}
			kv0_hit_b0 = c0.kv0_valid && c0.d_tq0 != unsafe { nil } && c0.kv0_sig_bits == sig_bits
				&& c0.kv0_pool_ptr == params_cond.d_pooled && c0.kv0_pool_hash == pool_hash_b0
		}
		d2_check_rc(cuda.memcpy_async(d_txt, c0.d_txt_proj, txt_bytes,
			cuda.cuda_memcpy_device_to_device, stream), 'sd35.cfg.txt_kv_b0')!
	} else {
		d2_linear_bf16(mut w, mut scope, 'context_proj', params_cond.d_context, d_txt, txt_len,
			cfg.joint_attention_dim, h, []gpu_weights.GpuLoraAdapter{}, stream)!
	}

	d_txt_b1 := d2_slice_bf16(d_txt, txt_len * h)
	if kv_uncond != unsafe { nil } {
		mut c1 := unsafe { &GpuSd35TextKvCache(kv_uncond) }
		if params_cond.in_graph {
			if !c1.valid || c1.d_txt_proj == unsafe { nil } || c1.weights_ptr != voidptr(&w)
				|| c1.weights_epoch != w_epoch || c1.hidden_size != h
				|| c1.joint_dim != cfg.joint_attention_dim || c1.num_heads != cfg.num_heads
				|| c1.head_dim != cfg.head_dim || c1.norm_eps != cfg.norm_eps
				|| c1.qk_norm_eps != cfg.qk_norm_eps || c1.lora_epoch != lora_ep
				|| c1.ctx_ptr != d_uncond_ctx || c1.txt_len != txt_len {
				return error('gpu_sd35_forward_cfg_core: kv_uncond must be pre-populated before graph capture')
			}
		} else {
			ch1 = if uncond_ctx_hash != 0 {
				uncond_ctx_hash
			} else {
				gpu_weights.qwen_dit_hash_bf16_device(d_uncond_ctx, ctx_in_bytes, stream)!
			}
			if pool_hash_b1 == 0 {
				pool_hash_b1 = gpu_weights.qwen_dit_hash_bf16_device(d_uncond_pooled, pool_bytes, stream)!
			}
			if params_cond.text_kv != unsafe { nil }
				&& voidptr(params_cond.text_kv) == voidptr(kv_uncond)
				&& (ch0 != ch1 || pool_hash_b0 != pool_hash_b1) {
				return error('gpu_sd35_forward_cfg_core: bsz=2 cannot alias kv_cond and kv_uncond when cond/uncond inputs differ')
			}
			p1 := sd35_kv_ensure_proj(mut c1, mut w, mut scope, cfg, d_uncond_ctx, txt_len, ch1,
				w_epoch, lora_ep, stream)!
			if p1 == unsafe { nil } {
				return error('gpu_sd35_forward_cfg_core: sd35_kv_ensure_proj returned nil for uncond')
			}
			kv0_hit_b1 = c1.kv0_valid && c1.d_tq0 != unsafe { nil } && c1.kv0_sig_bits == sig_bits
				&& c1.kv0_pool_ptr == d_uncond_pooled && c1.kv0_pool_hash == pool_hash_b1
		}
		d2_check_rc(cuda.memcpy_async(d_txt_b1, c1.d_txt_proj, txt_bytes,
			cuda.cuda_memcpy_device_to_device, stream), 'sd35.cfg.txt_kv_b1')!
	} else {
		d2_linear_bf16(mut w, mut scope, 'context_proj', d_uncond_ctx, d_txt_b1, txt_len,
			cfg.joint_attention_dim, h, []gpu_weights.GpuLoraAdapter{}, stream)!
	}
	if !params_cond.in_graph && (params_cond.text_kv != unsafe { nil }
		|| kv_uncond != unsafe { nil }) {
		kv0_update = !(kv0_hit_b0 && kv0_hit_b1)
	}

	// 3. Per-branch conditioning vectors [2, h].
	d_cond := scope.alloc(u64(2 * h) * 2)!
	sd35_compute_cond_vec_gpu_mode(cfg, mut w, mut scope, params_cond.sigma,
		params_cond.d_t_val, params_cond.in_graph, params_cond.d_pooled, d_cond, stream)!
	sd35_compute_cond_vec_gpu_mode(cfg, mut w, mut scope, params_cond.sigma,
		params_cond.d_t_val, params_cond.in_graph, d_uncond_pooled, d2_slice_bf16(d_cond, h),
		stream)!
	d_c_silu := scope.alloc(u64(2 * h) * 2)!
	d2_check_rc(cuda.diff_act_bf16(d_cond, d_c_silu, i64(2 * h), 0, stream),
		'sd35.cfg.cond_silu')!

	// 4. Dual-stream joint MMDiT blocks (bsz=2 canonical helper).
	mut d_img_next := scope.alloc(img_bytes * 2)!
	mut d_txt_next := scope.alloc(txt_bytes * 2)!
	mid_blk := cfg.depth / 2
	for bi in 0 .. cfg.depth {
		sd35_joint_block_gpu_b(cfg, mut w, mut scope, bi, 2, cfg.has_dual_attn(bi),
			params_cond.pag_perturb_mid && bi == mid_blk, d_img, img_len, d_txt, txt_len,
			d_c_silu, d_img_next, d_txt_next, params_cond.loras_by_key, params_cond.text_kv,
			kv_uncond, bi == 0 && kv0_hit_b0, bi == 0 && kv0_hit_b1, bi == 0 && kv0_update,
			sig_bits, params_cond.d_pooled, pool_hash_b0, d_uncond_pooled, pool_hash_b1,
			stream)!
		d_img, d_img_next = d_img_next, d_img
		d_txt, d_txt_next = d_txt_next, d_txt
	}

	// 5. Final AdaLN modulation (batched [2, 2*h]), final_proj (batched), unpatchify per branch.
	d_final_mod := scope.alloc(u64(2 * 2 * h) * 2)!
	d2_linear_bf16(mut w, mut scope, 'final_ada_proj', d_c_silu, d_final_mod, 2, h, 2 * h,
		[]gpu_weights.GpuLoraAdapter{}, stream)!
	d_norm_out := scope.alloc(img_bytes * 2)!
	for b := 0; b < 2; b++ {
		fm_b := d2_slice_bf16(d_final_mod, b * 2 * h)
		gpu_weights.adaln_modulate_bf16(d2_slice_bf16(d_img, b * img_len * h), fm_b,
			d2_slice_bf16(fm_b, h), d2_slice_bf16(d_norm_out, b * img_len * h), img_len, h,
			cfg.norm_eps, stream)!
	}
	tok_out_dim := cfg.out_channels * cfg.patch_size * cfg.patch_size
	d_tok_out := scope.alloc(u64(2 * img_len * tok_out_dim) * 2)!
	d2_linear_bf16(mut w, mut scope, 'final_proj', d_norm_out, d_tok_out, 2 * img_len, h,
		tok_out_dim, []gpu_weights.GpuLoraAdapter{}, stream)!
	sd35_unpatchify_gpu(d_tok_out, cfg.out_channels, h_p, w_p, cfg.patch_size,
		params_cond.d_out_vel, stream)!
	sd35_unpatchify_gpu(d2_slice_bf16(d_tok_out, img_len * tok_out_dim), cfg.out_channels, h_p,
		w_p, cfg.patch_size, d_uncond_out, stream)!

	if params_cond.d_nonfinite != unsafe { nil } {
		vel_elems := i64(cfg.out_channels) * i64(params_cond.height) * i64(params_cond.width)
		gpu_weights.check_finite_bf16_accum(params_cond.d_out_vel, vel_elems, params_cond.d_nonfinite,
			stream)!
		gpu_weights.check_finite_bf16_accum(d_uncond_out, vel_elems, params_cond.d_nonfinite, stream)!
	}
}

// gpu_sd35_forward_cfg_batched runs conditional and unconditional SD3.5 MMDiT CFG passes.
// Uses single bsz=2 batched execution when cond_txt_len == uncond_txt_len and no dynamic
// ControlNet is attached; otherwise falls back to two bsz=1 calls to gpu_sd35_forward_with_scope.
pub fn gpu_sd35_forward_cfg_batched(cfg &cpu_arch.Sd35Config, mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, params_cond &GpuSd35ForwardParams, d_uncond_ctx voidptr, uncond_txt_len int, d_uncond_pooled voidptr, d_uncond_out voidptr, kv_uncond &GpuSd35TextKvCache, stream cuda.Stream) ! {
	if params_cond.txt_len == uncond_txt_len && params_cond.control_units.len == 0 {
		gpu_sd35_forward_cfg_core(cfg, mut w, mut scope, params_cond, d_uncond_ctx,
			d_uncond_pooled, d_uncond_out, kv_uncond, 0, 0, stream)!
		return
	}
	gpu_sd35_forward_with_scope(cfg, mut w, mut scope, params_cond, stream)!
	params_unc := GpuSd35ForwardParams{
		d_latent:        params_cond.d_latent
		width:           params_cond.width
		height:          params_cond.height
		sigma:           params_cond.sigma
		d_context:       d_uncond_ctx
		txt_len:         uncond_txt_len
		d_pooled:        d_uncond_pooled
		d_out_vel:       d_uncond_out
		step_frac:       params_cond.step_frac
		loras_by_key:    params_cond.loras_by_key
		control_units:   params_cond.control_units
		control_maps:    params_cond.control_maps
		controlnets:     params_cond.controlnets
		d_nonfinite:     params_cond.d_nonfinite
		pag_perturb_mid: params_cond.pag_perturb_mid
		text_kv:         kv_uncond
		in_graph:        params_cond.in_graph
		d_t_val:         params_cond.d_t_val
	}
	gpu_sd35_forward_with_scope(cfg, mut w, mut scope, &params_unc, stream)!
}

// GpuFluxStepGraph owns a request-local CUDA Graph capturing the steady Flux.1/Flux.2
// denoising step (fixed persistent arena/text-KV addresses; dynamic latent/t/guidance).
// Strictly per-request: always call free(stream) before request exit.
pub struct GpuFluxStepGraph {
pub mut:
	graph             cuda.Graph
	exec              cuda.GraphExec
	captured          bool
	stream            cuda.Stream
	weights_ptr       voidptr
	weights_epoch     u64
	arch              core.DiffusionArch
	hidden_size       int
	num_heads         int
	head_dim          int
	num_double_blocks int
	num_single_blocks int
	in_channels       int
	out_channels      int
	context_in_dim    int
	pooled_in_dim     int
	guidance_embeds   bool
	shared_modulation bool
	lat_h             int
	lat_w             int
	txt_len           int
	bsz               int
	use_cfg           bool
	pag_perturb_mid   bool
	has_kv_cache      bool
	kv_cond_ptr       voidptr
	kv_cond_gen       u64
	kv_uncond_ptr     voidptr
	kv_uncond_gen     u64
	cond_txt_ptr      voidptr
	uncond_txt_ptr    voidptr
	cond_txt_hash     u64
	uncond_txt_hash   u64
	cond_pool_ptr     voidptr
	uncond_pool_ptr   voidptr
	cond_pool_hash    u64
	uncond_pool_hash  u64
	lora_epoch        u64
	d_nonfinite_ptr   voidptr
	arena_ptr         voidptr
	arena_cap         u64
	lat_bytes         u64
	out_bytes         u64
	d_lat_in          voidptr
	d_t_val           voidptr
	d_g_val           voidptr
	d_cond_out        voidptr
	d_uncond_out      voidptr
	replays           u64
}

// free_gpu synchronizes stream (or g.stream), destroys the CUDA Graph/GraphExec pair, and
// releases all fixed request-local device buffers. Idempotent.
pub fn (mut g GpuFluxStepGraph) free_gpu(stream cuda.Stream) {
	if stream != unsafe { nil } {
		core.sync_stream_log(stream, 'GpuFluxStepGraph.free_gpu')
	} else if g.stream != unsafe { nil } {
		core.sync_stream_log(g.stream, 'GpuFluxStepGraph.free_gpu')
	}
	cuda.graph_destroy_pair(g.graph, g.exec)
	g.graph = unsafe { nil }
	g.exec = unsafe { nil }
	for p in [g.d_lat_in, g.d_t_val, g.d_g_val, g.d_cond_out, g.d_uncond_out] {
		if p != unsafe { nil } {
			cuda.free_device(p)
		}
	}
	g.d_lat_in = unsafe { nil }
	g.d_t_val = unsafe { nil }
	g.d_g_val = unsafe { nil }
	g.d_cond_out = unsafe { nil }
	g.d_uncond_out = unsafe { nil }
	g.captured = false
	g.stream = unsafe { nil }
	g.weights_ptr = unsafe { nil }
	g.weights_epoch = 0
	g.arch = .flux1
	g.hidden_size = 0
	g.num_heads = 0
	g.head_dim = 0
	g.num_double_blocks = 0
	g.num_single_blocks = 0
	g.in_channels = 0
	g.out_channels = 0
	g.context_in_dim = 0
	g.pooled_in_dim = 0
	g.guidance_embeds = false
	g.shared_modulation = false
	g.lat_h = 0
	g.lat_w = 0
	g.txt_len = 0
	g.bsz = 0
	g.use_cfg = false
	g.pag_perturb_mid = false
	g.has_kv_cache = false
	g.kv_cond_ptr = unsafe { nil }
	g.kv_cond_gen = 0
	g.kv_uncond_ptr = unsafe { nil }
	g.kv_uncond_gen = 0
	g.cond_txt_ptr = unsafe { nil }
	g.uncond_txt_ptr = unsafe { nil }
	g.cond_txt_hash = 0
	g.uncond_txt_hash = 0
	g.cond_pool_ptr = unsafe { nil }
	g.uncond_pool_ptr = unsafe { nil }
	g.cond_pool_hash = 0
	g.uncond_pool_hash = 0
	g.lora_epoch = 0
	g.d_nonfinite_ptr = unsafe { nil }
	g.arena_ptr = unsafe { nil }
	g.arena_cap = 0
	g.lat_bytes = 0
	g.out_bytes = 0
	g.replays = 0
}

// gpu_flux_graph_step captures (on first call or cache-key mismatch) and replays a Flux
// denoising step inside a request-local CUDA Graph. Requires pre-warmed scratch (and
// kv_cond/kv_uncond + weight bf16_cache) via one eager call of the same shape/bsz.
pub fn gpu_flux_graph_step(mut g GpuFluxStepGraph, mut w gpu_weights.GpuModelWeights, cfg &cpu_arch.FluxConfig, mut scratch FluxScratch, bsz int, pag_perturb_mid bool, kv_cond &GpuFluxTextKvCache, kv_uncond &GpuFluxTextKvCache, d_latent_bf16 voidptr, lat_h int, lat_w int, d_txt_cond_bf16 voidptr, d_txt_uncond_bf16 voidptr, txt_len int, d_pooled_cond_bf16 voidptr, d_pooled_uncond_bf16 voidptr, t_val f32, guidance_val f32, loras map[string][]gpu_weights.GpuLoraAdapter, d_cond_out voidptr, d_uncond_out voidptr, d_nonfinite &int, stream cuda.Stream) ! {
	if bsz != 1 && bsz != 2 {
		return error('gpu_flux_graph_step: invalid bsz=${bsz} (expected 1 or 2)')
	}
	if cfg == unsafe { nil } || d_latent_bf16 == unsafe { nil }
		|| d_txt_cond_bf16 == unsafe { nil } || d_pooled_cond_bf16 == unsafe { nil }
		|| d_cond_out == unsafe { nil } || d_nonfinite == unsafe { nil } {
		return error('gpu_flux_graph_step: required pointers must be non-nil')
	}
	if bsz == 2 && (d_txt_uncond_bf16 == unsafe { nil } || d_pooled_uncond_bf16 == unsafe { nil }
		|| d_uncond_out == unsafe { nil }) {
		return error('gpu_flux_graph_step: bsz=2 requires non-nil uncond inputs and output')
	}
	if txt_len <= 0 || cfg.context_in_dim <= 0 || cfg.pooled_in_dim <= 0 {
		return error('gpu_flux_graph_step: invalid text/pooled dims txt_len=${txt_len} ctx=${cfg.context_in_dim} pool=${cfg.pooled_in_dim}')
	}
	if bsz == 2 && kv_cond != unsafe { nil } && voidptr(kv_cond) == voidptr(kv_uncond)
		&& (d_txt_cond_bf16 != d_txt_uncond_bf16 || d_pooled_cond_bf16 != d_pooled_uncond_bf16) {
		return error('gpu_flux_graph_step: bsz=2 cannot alias kv_cond and kv_uncond when cond/uncond inputs differ')
	}
	if !core.is_finite_f32(t_val) || !core.is_finite_f32(guidance_val) {
		return error('gpu_flux_graph_step: non-finite t=${t_val} or guidance=${guidance_val}')
	}
	if scratch.arena.active == unsafe { nil } {
		return error('gpu_flux_graph_step: scratch.arena must be pre-warmed with one eager step before capture')
	}
	lat_c := cfg.in_channels / 4
	out_c := cfg.out_channels / 4
	lat_bytes := core.checked_mul_u64(core.checked_mul_u64(core.checked_mul_u64(u64(lat_c), u64(lat_h))!,
		u64(lat_w))!, u64(2))!
	out_bytes := core.checked_mul_u64(core.checked_mul_u64(core.checked_mul_u64(u64(out_c), u64(lat_h))!,
		u64(lat_w))!, u64(2))!
	txt_in_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(txt_len), u64(cfg.context_in_dim))!,
		u64(2))!
	pool_bytes := core.checked_mul_u64(u64(cfg.pooled_in_dim), u64(2))!
	// Always hash device conditioning buffers when no explicit immutable caller hash exists,
	// so in-place overwrites at the same pointer can never replay a stale graph.
	c_txt_hash := gpu_weights.qwen_dit_hash_bf16_device(d_txt_cond_bf16, txt_in_bytes, stream)!
	c_pool_hash := gpu_weights.qwen_dit_hash_bf16_device(d_pooled_cond_bf16, pool_bytes, stream)!
	u_txt_hash := if bsz == 2 {
		gpu_weights.qwen_dit_hash_bf16_device(d_txt_uncond_bf16, txt_in_bytes, stream)!
	} else {
		u64(0)
	}
	u_pool_hash := if bsz == 2 {
		gpu_weights.qwen_dit_hash_bf16_device(d_pooled_uncond_bf16, pool_bytes, stream)!
	} else {
		u64(0)
	}
	if bsz == 2 && kv_cond != unsafe { nil } && voidptr(kv_cond) == voidptr(kv_uncond)
		&& (c_txt_hash != u_txt_hash || c_pool_hash != u_pool_hash) {
		return error('gpu_flux_graph_step: bsz=2 cannot alias kv_cond and kv_uncond when cond/uncond inputs differ')
	}
	lora_ep := gfl_flux_kv_lora_epoch(loras)
	has_kv := kv_cond != unsafe { nil } && (bsz == 1 || kv_uncond != unsafe { nil })
	kv_c_gen := if kv_cond != unsafe { nil } { kv_cond.gen_id } else { u64(0) }
	kv_u_gen := if bsz == 2 && kv_uncond != unsafe { nil } { kv_uncond.gen_id } else { u64(0) }
	use_cfg := bsz == 2
	w_ptr := voidptr(&w)
	w_epoch := unet_weights_epoch(&w)
	nf_ptr := voidptr(d_nonfinite)

	key_match := g.captured && g.stream == stream && g.weights_ptr == w_ptr && g.weights_epoch == w_epoch
		&& g.arch == cfg.arch && g.hidden_size == cfg.hidden_size && g.num_heads == cfg.num_heads
		&& g.head_dim == cfg.head_dim && g.num_double_blocks == cfg.num_double_blocks
		&& g.num_single_blocks == cfg.num_single_blocks && g.in_channels == cfg.in_channels
		&& g.out_channels == cfg.out_channels && g.context_in_dim == cfg.context_in_dim
		&& g.pooled_in_dim == cfg.pooled_in_dim && g.guidance_embeds == cfg.guidance_embeds
		&& g.shared_modulation == cfg.shared_modulation && g.lat_h == lat_h && g.lat_w == lat_w
		&& g.txt_len == txt_len && g.bsz == bsz && g.use_cfg == use_cfg
		&& g.pag_perturb_mid == pag_perturb_mid && g.has_kv_cache == has_kv
		&& g.kv_cond_ptr == voidptr(kv_cond) && g.kv_cond_gen == kv_c_gen
		&& g.kv_uncond_ptr == voidptr(kv_uncond) && g.kv_uncond_gen == kv_u_gen
		&& g.cond_txt_ptr == d_txt_cond_bf16 && g.uncond_txt_ptr == d_txt_uncond_bf16
		&& g.cond_txt_hash == c_txt_hash && g.uncond_txt_hash == u_txt_hash
		&& g.cond_pool_ptr == d_pooled_cond_bf16 && g.uncond_pool_ptr == d_pooled_uncond_bf16
		&& g.cond_pool_hash == c_pool_hash && g.uncond_pool_hash == u_pool_hash
		&& g.lora_epoch == lora_ep && g.d_nonfinite_ptr == nf_ptr
		&& g.arena_ptr == scratch.arena.active && g.arena_cap == scratch.arena.capacity
		&& g.lat_bytes == lat_bytes && g.out_bytes == out_bytes

	if !key_match {
		g.free_gpu(stream)
		g.stream = stream
		g.d_lat_in = cuda.malloc_device(lat_bytes)!
		g.d_t_val = cuda.malloc_device(u64(sizeof(f32))) or {
			g.free_gpu(stream)
			return err
		}
		g.d_g_val = cuda.malloc_device(u64(sizeof(f32))) or {
			g.free_gpu(stream)
			return err
		}
		g.d_cond_out = cuda.malloc_device(out_bytes) or {
			g.free_gpu(stream)
			return err
		}
		if bsz == 2 {
			g.d_uncond_out = cuda.malloc_device(out_bytes) or {
				g.free_gpu(stream)
				return err
			}
		}
		g.weights_ptr = w_ptr
		g.weights_epoch = w_epoch
		g.arch = cfg.arch
		g.hidden_size = cfg.hidden_size
		g.num_heads = cfg.num_heads
		g.head_dim = cfg.head_dim
		g.num_double_blocks = cfg.num_double_blocks
		g.num_single_blocks = cfg.num_single_blocks
		g.in_channels = cfg.in_channels
		g.out_channels = cfg.out_channels
		g.context_in_dim = cfg.context_in_dim
		g.pooled_in_dim = cfg.pooled_in_dim
		g.guidance_embeds = cfg.guidance_embeds
		g.shared_modulation = cfg.shared_modulation
		g.lat_h = lat_h
		g.lat_w = lat_w
		g.txt_len = txt_len
		g.bsz = bsz
		g.use_cfg = use_cfg
		g.pag_perturb_mid = pag_perturb_mid
		g.has_kv_cache = has_kv
		g.kv_cond_ptr = voidptr(kv_cond)
		g.kv_cond_gen = kv_c_gen
		g.kv_uncond_ptr = voidptr(kv_uncond)
		g.kv_uncond_gen = kv_u_gen
		g.cond_txt_ptr = d_txt_cond_bf16
		g.uncond_txt_ptr = d_txt_uncond_bf16
		g.cond_txt_hash = c_txt_hash
		g.uncond_txt_hash = u_txt_hash
		g.cond_pool_ptr = d_pooled_cond_bf16
		g.uncond_pool_ptr = d_pooled_uncond_bf16
		g.cond_pool_hash = c_pool_hash
		g.uncond_pool_hash = u_pool_hash
		g.lora_epoch = lora_ep
		g.d_nonfinite_ptr = nf_ptr
		g.arena_ptr = scratch.arena.active
		g.arena_cap = scratch.arena.capacity
		g.lat_bytes = lat_bytes
		g.out_bytes = out_bytes

		d2_check_rc(cuda.memcpy_async(g.d_lat_in, d_latent_bf16, lat_bytes,
			cuda.cuda_memcpy_device_to_device, stream), 'flux_graph.init_lat') or {
			g.free_gpu(stream)
			return err
		}
		d2_check_rc(cuda.diff_broadcast_f32(unsafe { &f32(g.d_t_val) }, t_val * f32(1000.0), 1,
			stream), 'flux_graph.init_t') or {
			g.free_gpu(stream)
			return err
		}
		d2_check_rc(cuda.diff_broadcast_f32(unsafe { &f32(g.d_g_val) },
			guidance_val * f32(1000.0), 1, stream), 'flux_graph.init_g') or {
			g.free_gpu(stream)
			return err
		}
		d2_check_rc(cuda.stream_synchronize(stream), 'flux_graph.pre_capture_sync') or {
			g.free_gpu(stream)
			return err
		}

		rc_begin := cuda.stream_begin_capture(stream)
		if rc_begin != 0 {
			g.free_gpu(stream)
			return error('gpu_flux_graph_step: stream_begin_capture failed rc=${rc_begin}')
		}
		cap_out := gpu_flux_forward_core(mut w, cfg, mut scratch, bsz, pag_perturb_mid, true, kv_cond,
			kv_uncond, g.d_lat_in, lat_h, lat_w, d_txt_cond_bf16, d_txt_uncond_bf16, txt_len,
			d_pooled_cond_bf16, d_pooled_uncond_bf16, t_val, guidance_val, g.d_t_val,
			g.d_g_val, loras, g.d_cond_out, g.d_uncond_out, unsafe { nil }, unsafe { nil },
			d_nonfinite, stream) or {
			mut tmp_gr := cuda.Graph(unsafe { nil })
			mut tmp_ex := cuda.GraphExec(unsafe { nil })
			rc_ab := cuda.stream_end_capture_and_instantiate(stream, &tmp_gr, &tmp_ex)
			cuda.graph_destroy_pair(tmp_gr, tmp_ex)
			g.free_gpu(stream)
			return error('gpu_flux_graph_step: capture body failed (${err}; abort_rc=${rc_ab})')
		}
		if cap_out.dev_ptr == unsafe { nil } || cap_out.bytes == 0 {
			mut tmp_gr := cuda.Graph(unsafe { nil })
			mut tmp_ex := cuda.GraphExec(unsafe { nil })
			rc_ab := cuda.stream_end_capture_and_instantiate(stream, &tmp_gr, &tmp_ex)
			cuda.graph_destroy_pair(tmp_gr, tmp_ex)
			g.free_gpu(stream)
			return error('gpu_flux_graph_step: capture body returned empty output (abort_rc=${rc_ab})')
		}
		mut gr := cuda.Graph(unsafe { nil })
		mut ex := cuda.GraphExec(unsafe { nil })
		rc_end := cuda.stream_end_capture_and_instantiate(stream, &gr, &ex)
		if rc_end != 0 {
			g.free_gpu(stream)
			return error('gpu_flux_graph_step: stream_end_capture failed rc=${rc_end}')
		}
		if scratch.arena.active != g.arena_ptr || scratch.arena.capacity != g.arena_cap {
			cuda.graph_destroy_pair(gr, ex)
			g.free_gpu(stream)
			return error('gpu_flux_graph_step: scratch arena reallocated during capture')
		}
		g.graph = gr
		g.exec = ex
		g.captured = true
	} else {
		d2_check_rc(cuda.memcpy_async(g.d_lat_in, d_latent_bf16, lat_bytes,
			cuda.cuda_memcpy_device_to_device, stream), 'flux_graph.upd_lat')!
		d2_check_rc(cuda.diff_broadcast_f32(unsafe { &f32(g.d_t_val) }, t_val * f32(1000.0), 1,
			stream), 'flux_graph.upd_t')!
		d2_check_rc(cuda.diff_broadcast_f32(unsafe { &f32(g.d_g_val) },
			guidance_val * f32(1000.0), 1, stream), 'flux_graph.upd_g')!
	}

	rc_launch := cuda.graph_launch(g.exec, stream)
	if rc_launch != 0 {
		return error('gpu_flux_graph_step: graph_launch failed rc=${rc_launch}')
	}
	g.replays++
	d2_check_rc(cuda.memcpy_async(d_cond_out, g.d_cond_out, out_bytes,
		cuda.cuda_memcpy_device_to_device, stream), 'flux_graph.out_cond')!
	if bsz == 2 {
		d2_check_rc(cuda.memcpy_async(d_uncond_out, g.d_uncond_out, out_bytes,
			cuda.cuda_memcpy_device_to_device, stream), 'flux_graph.out_uncond')!
	}
}

// GpuSd35StepGraph owns a request-local CUDA Graph capturing the steady SD3.5 MMDiT
// denoising step (fixed persistent arena/text-KV addresses; dynamic latent/sigma).
// Strictly per-request: always call free(stream) before request exit.
pub struct GpuSd35StepGraph {
pub mut:
	graph                 cuda.Graph
	exec                  cuda.GraphExec
	captured              bool
	stream                cuda.Stream
	weights_ptr           voidptr
	weights_epoch         u64
	depth                 int
	hidden_size           int
	num_heads             int
	head_dim              int
	patch_size            int
	in_channels           int
	out_channels          int
	joint_attention_dim   int
	pooled_projection_dim int
	width                 int
	height                int
	txt_len               int
	bsz                   int
	use_cfg               bool
	pag_perturb_mid       bool
	has_kv_cache          bool
	has_controlnet        bool
	kv_cond_ptr           voidptr
	kv_cond_gen           u64
	kv_uncond_ptr         voidptr
	kv_uncond_gen         u64
	cond_ctx_ptr          voidptr
	uncond_ctx_ptr        voidptr
	cond_ctx_hash         u64
	uncond_ctx_hash       u64
	cond_pool_ptr         voidptr
	uncond_pool_ptr       voidptr
	cond_pool_hash        u64
	uncond_pool_hash      u64
	lora_epoch            u64
	d_nonfinite_ptr       voidptr
	arena_ptr             voidptr
	arena_cap             u64
	lat_bytes             u64
	out_bytes             u64
	d_lat_in              voidptr
	d_t_val               voidptr
	d_cond_out            voidptr
	d_uncond_out          voidptr
	replays               u64
}

// free_gpu synchronizes stream (or g.stream), destroys the CUDA Graph/GraphExec pair, and
// releases all fixed request-local device buffers. Idempotent.
pub fn (mut g GpuSd35StepGraph) free_gpu(stream cuda.Stream) {
	if stream != unsafe { nil } {
		core.sync_stream_log(stream, 'GpuSd35StepGraph.free_gpu')
	} else if g.stream != unsafe { nil } {
		core.sync_stream_log(g.stream, 'GpuSd35StepGraph.free_gpu')
	}
	cuda.graph_destroy_pair(g.graph, g.exec)
	g.graph = unsafe { nil }
	g.exec = unsafe { nil }
	for p in [g.d_lat_in, g.d_t_val, g.d_cond_out, g.d_uncond_out] {
		if p != unsafe { nil } {
			cuda.free_device(p)
		}
	}
	g.d_lat_in = unsafe { nil }
	g.d_t_val = unsafe { nil }
	g.d_cond_out = unsafe { nil }
	g.d_uncond_out = unsafe { nil }
	g.captured = false
	g.stream = unsafe { nil }
	g.weights_ptr = unsafe { nil }
	g.weights_epoch = 0
	g.depth = 0
	g.hidden_size = 0
	g.num_heads = 0
	g.head_dim = 0
	g.patch_size = 0
	g.in_channels = 0
	g.out_channels = 0
	g.joint_attention_dim = 0
	g.pooled_projection_dim = 0
	g.width = 0
	g.height = 0
	g.txt_len = 0
	g.bsz = 0
	g.use_cfg = false
	g.pag_perturb_mid = false
	g.has_kv_cache = false
	g.has_controlnet = false
	g.kv_cond_ptr = unsafe { nil }
	g.kv_cond_gen = 0
	g.kv_uncond_ptr = unsafe { nil }
	g.kv_uncond_gen = 0
	g.cond_ctx_ptr = unsafe { nil }
	g.uncond_ctx_ptr = unsafe { nil }
	g.cond_ctx_hash = 0
	g.uncond_ctx_hash = 0
	g.cond_pool_ptr = unsafe { nil }
	g.uncond_pool_ptr = unsafe { nil }
	g.cond_pool_hash = 0
	g.uncond_pool_hash = 0
	g.lora_epoch = 0
	g.d_nonfinite_ptr = unsafe { nil }
	g.arena_ptr = unsafe { nil }
	g.arena_cap = 0
	g.lat_bytes = 0
	g.out_bytes = 0
	g.replays = 0
}

// gpu_sd35_graph_step captures (on first call or cache-key mismatch) and replays an SD3.5
// MMDiT denoising step inside a request-local CUDA Graph. Dynamic ControlNet is rejected.
pub fn gpu_sd35_graph_step(mut g GpuSd35StepGraph, cfg &cpu_arch.Sd35Config, mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, bsz int, params_cond &GpuSd35ForwardParams, d_uncond_ctx voidptr, d_uncond_pooled voidptr, d_uncond_out voidptr, kv_uncond &GpuSd35TextKvCache, stream cuda.Stream) ! {
	if bsz != 1 && bsz != 2 {
		return error('gpu_sd35_graph_step: invalid bsz=${bsz} (expected 1 or 2)')
	}
	if cfg == unsafe { nil } || params_cond.d_latent == unsafe { nil }
		|| params_cond.d_context == unsafe { nil } || params_cond.d_pooled == unsafe { nil }
		|| params_cond.d_out_vel == unsafe { nil } {
		return error('gpu_sd35_graph_step: required pointers must be non-nil')
	}
	if params_cond.control_units.len > 0 {
		return error('gpu_sd35_graph_step: dynamic ControlNet residuals are rejected inside CUDA Graph capture')
	}
	if bsz == 2 && (d_uncond_ctx == unsafe { nil } || d_uncond_pooled == unsafe { nil }
		|| d_uncond_out == unsafe { nil }) {
		return error('gpu_sd35_graph_step: bsz=2 requires non-nil uncond inputs and output')
	}
	if params_cond.txt_len <= 0 || cfg.joint_attention_dim <= 0
		|| cfg.pooled_projection_dim <= 0 {
		return error('gpu_sd35_graph_step: invalid context/pooled dims txt_len=${params_cond.txt_len} joint=${cfg.joint_attention_dim} pool=${cfg.pooled_projection_dim}')
	}
	if bsz == 2 && params_cond.text_kv != unsafe { nil }
		&& voidptr(params_cond.text_kv) == voidptr(kv_uncond)
		&& (params_cond.d_context != d_uncond_ctx || params_cond.d_pooled != d_uncond_pooled) {
		return error('gpu_sd35_graph_step: bsz=2 cannot alias kv_cond and kv_uncond when cond/uncond inputs differ')
	}
	if !core.is_finite_f32(params_cond.sigma) || !core.is_finite_f32(params_cond.step_frac) {
		return error('gpu_sd35_graph_step: non-finite sigma or step_frac')
	}
	if scope.active == unsafe { nil } {
		return error('gpu_sd35_graph_step: scope arena must be pre-warmed with one eager step before capture')
	}
	lat_bytes := core.checked_mul_u64(core.checked_mul_u64(core.checked_mul_u64(u64(cfg.in_channels),
		u64(params_cond.height))!, u64(params_cond.width))!, u64(2))!
	out_bytes := core.checked_mul_u64(core.checked_mul_u64(core.checked_mul_u64(u64(cfg.out_channels),
		u64(params_cond.height))!, u64(params_cond.width))!, u64(2))!
	ctx_in_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(params_cond.txt_len),
		u64(cfg.joint_attention_dim))!, u64(2))!
	pool_bytes := core.checked_mul_u64(u64(cfg.pooled_projection_dim), u64(2))!
	lora_ep := sd35_kv_lora_epoch(params_cond.loras_by_key)
	w_ptr := voidptr(&w)
	w_epoch := unet_weights_epoch(&w)
	// Skip D2H+sync hashing only for explicit caller-supplied immutable hashes when
	// weights, epoch, LoRA epoch, and context_in_dim (joint_attention_dim) all match.
	cond_meta_match := (params_cond.text_kv == unsafe { nil }
		|| (params_cond.text_kv.weights_ptr == w_ptr
			&& params_cond.text_kv.weights_epoch == w_epoch
			&& params_cond.text_kv.lora_epoch == lora_ep
			&& params_cond.text_kv.joint_dim == cfg.joint_attention_dim))
		&& (!g.captured || (g.weights_ptr == w_ptr && g.weights_epoch == w_epoch
			&& g.lora_epoch == lora_ep
			&& g.joint_attention_dim == cfg.joint_attention_dim))
	c_ctx_hash := if params_cond.ctx_hash != 0 && cond_meta_match {
		params_cond.ctx_hash
	} else {
		gpu_weights.qwen_dit_hash_bf16_device(params_cond.d_context, ctx_in_bytes, stream)!
	}
	c_pool_hash := if params_cond.pooled_hash != 0 && cond_meta_match {
		params_cond.pooled_hash
	} else {
		gpu_weights.qwen_dit_hash_bf16_device(params_cond.d_pooled, pool_bytes, stream)!
	}
	u_ctx_hash := if bsz == 2 {
		gpu_weights.qwen_dit_hash_bf16_device(d_uncond_ctx, ctx_in_bytes, stream)!
	} else {
		u64(0)
	}
	u_pool_hash := if bsz == 2 {
		gpu_weights.qwen_dit_hash_bf16_device(d_uncond_pooled, pool_bytes, stream)!
	} else {
		u64(0)
	}
	if bsz == 2 && params_cond.text_kv != unsafe { nil }
		&& voidptr(params_cond.text_kv) == voidptr(kv_uncond)
		&& (c_ctx_hash != u_ctx_hash || c_pool_hash != u_pool_hash) {
		return error('gpu_sd35_graph_step: bsz=2 cannot alias kv_cond and kv_uncond when cond/uncond inputs differ')
	}
	has_kv := params_cond.text_kv != unsafe { nil } && (bsz == 1 || kv_uncond != unsafe { nil })
	kv_c_gen := if params_cond.text_kv != unsafe { nil } {
		params_cond.text_kv.gen_id
	} else {
		u64(0)
	}
	kv_u_gen := if bsz == 2 && kv_uncond != unsafe { nil } { kv_uncond.gen_id } else { u64(0) }
	use_cfg := bsz == 2
	nf_ptr := voidptr(params_cond.d_nonfinite)

	key_match := g.captured && g.stream == stream && g.weights_ptr == w_ptr && g.weights_epoch == w_epoch
		&& g.depth == cfg.depth && g.hidden_size == cfg.hidden_size && g.num_heads == cfg.num_heads
		&& g.head_dim == cfg.head_dim && g.patch_size == cfg.patch_size
		&& g.in_channels == cfg.in_channels && g.out_channels == cfg.out_channels
		&& g.joint_attention_dim == cfg.joint_attention_dim
		&& g.pooled_projection_dim == cfg.pooled_projection_dim
		&& g.width == params_cond.width && g.height == params_cond.height
		&& g.txt_len == params_cond.txt_len && g.bsz == bsz && g.use_cfg == use_cfg
		&& g.pag_perturb_mid == params_cond.pag_perturb_mid && g.has_kv_cache == has_kv
		&& g.has_controlnet == false && g.kv_cond_ptr == voidptr(params_cond.text_kv)
		&& g.kv_cond_gen == kv_c_gen && g.kv_uncond_ptr == voidptr(kv_uncond)
		&& g.kv_uncond_gen == kv_u_gen && g.cond_ctx_ptr == params_cond.d_context
		&& g.uncond_ctx_ptr == d_uncond_ctx && g.cond_ctx_hash == c_ctx_hash
		&& g.uncond_ctx_hash == u_ctx_hash && g.cond_pool_ptr == params_cond.d_pooled
		&& g.uncond_pool_ptr == d_uncond_pooled && g.cond_pool_hash == c_pool_hash
		&& g.uncond_pool_hash == u_pool_hash && g.lora_epoch == lora_ep
		&& g.d_nonfinite_ptr == nf_ptr && g.arena_ptr == scope.active
		&& g.arena_cap == scope.capacity && g.lat_bytes == lat_bytes && g.out_bytes == out_bytes

	if !key_match {
		g.free_gpu(stream)
		g.stream = stream
		g.d_lat_in = cuda.malloc_device(lat_bytes)!
		g.d_t_val = cuda.malloc_device(u64(sizeof(f32))) or {
			g.free_gpu(stream)
			return err
		}
		g.d_cond_out = cuda.malloc_device(out_bytes) or {
			g.free_gpu(stream)
			return err
		}
		if bsz == 2 {
			g.d_uncond_out = cuda.malloc_device(out_bytes) or {
				g.free_gpu(stream)
				return err
			}
		}
		g.weights_ptr = w_ptr
		g.weights_epoch = w_epoch
		g.depth = cfg.depth
		g.hidden_size = cfg.hidden_size
		g.num_heads = cfg.num_heads
		g.head_dim = cfg.head_dim
		g.patch_size = cfg.patch_size
		g.in_channels = cfg.in_channels
		g.out_channels = cfg.out_channels
		g.joint_attention_dim = cfg.joint_attention_dim
		g.pooled_projection_dim = cfg.pooled_projection_dim
		g.width = params_cond.width
		g.height = params_cond.height
		g.txt_len = params_cond.txt_len
		g.bsz = bsz
		g.use_cfg = use_cfg
		g.pag_perturb_mid = params_cond.pag_perturb_mid
		g.has_kv_cache = has_kv
		g.has_controlnet = false
		g.kv_cond_ptr = voidptr(params_cond.text_kv)
		g.kv_cond_gen = kv_c_gen
		g.kv_uncond_ptr = voidptr(kv_uncond)
		g.kv_uncond_gen = kv_u_gen
		g.cond_ctx_ptr = params_cond.d_context
		g.uncond_ctx_ptr = d_uncond_ctx
		g.cond_ctx_hash = c_ctx_hash
		g.uncond_ctx_hash = u_ctx_hash
		g.cond_pool_ptr = params_cond.d_pooled
		g.uncond_pool_ptr = d_uncond_pooled
		g.cond_pool_hash = c_pool_hash
		g.uncond_pool_hash = u_pool_hash
		g.lora_epoch = lora_ep
		g.d_nonfinite_ptr = nf_ptr
		g.arena_ptr = scope.active
		g.arena_cap = scope.capacity
		g.lat_bytes = lat_bytes
		g.out_bytes = out_bytes

		d2_check_rc(cuda.memcpy_async(g.d_lat_in, params_cond.d_latent, lat_bytes,
			cuda.cuda_memcpy_device_to_device, stream), 'sd35_graph.init_lat') or {
			g.free_gpu(stream)
			return err
		}
		d2_check_rc(cuda.diff_broadcast_f32(unsafe { &f32(g.d_t_val) },
			params_cond.sigma * f32(1000.0), 1, stream), 'sd35_graph.init_t') or {
			g.free_gpu(stream)
			return err
		}
		d2_check_rc(cuda.stream_synchronize(stream), 'sd35_graph.pre_capture_sync') or {
			g.free_gpu(stream)
			return err
		}

		gp := GpuSd35ForwardParams{
			d_latent:        g.d_lat_in
			width:           params_cond.width
			height:          params_cond.height
			sigma:           params_cond.sigma
			d_context:       params_cond.d_context
			txt_len:         params_cond.txt_len
			d_pooled:        params_cond.d_pooled
			d_out_vel:       g.d_cond_out
			step_frac:       params_cond.step_frac
			loras_by_key:    params_cond.loras_by_key
			d_nonfinite:     params_cond.d_nonfinite
			pag_perturb_mid: params_cond.pag_perturb_mid
			text_kv:         params_cond.text_kv
			ctx_hash:        c_ctx_hash
			pooled_hash:     c_pool_hash
			in_graph:        true
			d_t_val:         g.d_t_val
		}
		rc_begin := cuda.stream_begin_capture(stream)
		if rc_begin != 0 {
			g.free_gpu(stream)
			return error('gpu_sd35_graph_step: stream_begin_capture failed rc=${rc_begin}')
		}
		scope.reset()
		if bsz == 1 {
			gpu_sd35_forward_with_scope(cfg, mut w, mut scope, &gp, stream) or {
				mut tmp_gr := cuda.Graph(unsafe { nil })
				mut tmp_ex := cuda.GraphExec(unsafe { nil })
				rc_ab := cuda.stream_end_capture_and_instantiate(stream, &tmp_gr, &tmp_ex)
				cuda.graph_destroy_pair(tmp_gr, tmp_ex)
				g.free_gpu(stream)
				return error('gpu_sd35_graph_step: capture body failed (${err}; abort_rc=${rc_ab})')
			}
		} else {
			gpu_sd35_forward_cfg_core(cfg, mut w, mut scope, &gp, d_uncond_ctx, d_uncond_pooled,
				g.d_uncond_out, kv_uncond, u_ctx_hash, u_pool_hash, stream) or {
				mut tmp_gr := cuda.Graph(unsafe { nil })
				mut tmp_ex := cuda.GraphExec(unsafe { nil })
				rc_ab := cuda.stream_end_capture_and_instantiate(stream, &tmp_gr, &tmp_ex)
				cuda.graph_destroy_pair(tmp_gr, tmp_ex)
				g.free_gpu(stream)
				return error('gpu_sd35_graph_step: capture bsz=2 body failed (${err}; abort_rc=${rc_ab})')
			}
		}
		mut gr := cuda.Graph(unsafe { nil })
		mut ex := cuda.GraphExec(unsafe { nil })
		rc_end := cuda.stream_end_capture_and_instantiate(stream, &gr, &ex)
		if rc_end != 0 {
			g.free_gpu(stream)
			return error('gpu_sd35_graph_step: stream_end_capture failed rc=${rc_end}')
		}
		if scope.active != g.arena_ptr || scope.capacity != g.arena_cap {
			cuda.graph_destroy_pair(gr, ex)
			g.free_gpu(stream)
			return error('gpu_sd35_graph_step: scope arena reallocated during capture')
		}
		g.graph = gr
		g.exec = ex
		g.captured = true
	} else {
		d2_check_rc(cuda.memcpy_async(g.d_lat_in, params_cond.d_latent, lat_bytes,
			cuda.cuda_memcpy_device_to_device, stream), 'sd35_graph.upd_lat')!
		d2_check_rc(cuda.diff_broadcast_f32(unsafe { &f32(g.d_t_val) },
			params_cond.sigma * f32(1000.0), 1, stream), 'sd35_graph.upd_t')!
	}

	rc_launch := cuda.graph_launch(g.exec, stream)
	if rc_launch != 0 {
		return error('gpu_sd35_graph_step: graph_launch failed rc=${rc_launch}')
	}
	g.replays++
	d2_check_rc(cuda.memcpy_async(params_cond.d_out_vel, g.d_cond_out, out_bytes,
		cuda.cuda_memcpy_device_to_device, stream), 'sd35_graph.out_cond')!
	if bsz == 2 {
		d2_check_rc(cuda.memcpy_async(d_uncond_out, g.d_uncond_out, out_bytes,
			cuda.cuda_memcpy_device_to_device, stream), 'sd35_graph.out_uncond')!
	}
}
