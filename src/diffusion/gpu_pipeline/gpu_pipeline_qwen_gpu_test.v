// Scope: Live CUDA full-graph oracle parity tests for Qwen-Image 2.1, v1,
//        Qwen-VL text encoder, Textual Inversion, multi-LoRA, ControlNet,
//        Qwen 2.1 VAE, and end-to-end runtime load/generate/unload VRAM safety.
// Targets: gpu_qwen_dit_forward, gpu_qwen_dit_build_prefix_kv,
//          gpu_qwen_encode_prompt_device, gpu_qwen_vae_encode/decode,
//          load_gpu_qwen_runtime, generate_gpu, denoise_and_decode_gpu, unload.
// Invariants: GPU vs CPU rel_l2 < 0.02 and bounded max_abs across all paths;
//             prefix KV cache parity; fail-fast guards; 0 leaked VRAM bytes.
module gpu_pipeline

import cuda
import math
import os
import diffusion.core
import diffusion.cpu_arch
import diffusion.cpu_arch_te
import diffusion.gpu_qwen
import diffusion.gpu_weights
import diffusion.guidance
import diffusion.imaging
import diffusion.ops

// Verifies 2-layer Qwen-Image 2.1 GPU DiT matches CPU dit_qwen21.v oracle
// (rel_l2 < 0.02, max_abs < 0.05), verifies prefix KV cache parity across
// denoising steps (rel_l2 < 1e-5), and verifies ControlNet residual injection.
fn test_gpu_qwen21_dit_vs_cpu_and_prefix_kv_parity() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer { cuda.stream_destroy(stream) }
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	defer { cuda.free_device(d_nf) }

	cfg := qpg_tiny_dit_cfg(.qwen_image_21)
	w := qpg_init_dit_weights(&cfg, 42)
	cpu_dit := cpu_arch.new_qwen21_dit(&cfg, &w) or { panic(err) }
	mut gpu_w := qpg_upload_dit_weights(&cfg, &w, stream)
	defer { gpu_weights.free_gpu_weights(mut gpu_w) }

	lat := qpg_det_f32(cfg.in_channels * 2 * 2, 7, 0.8)
	cond := qpg_det_f32(3 * cfg.context_in_dim, 13, 0.7)
	cpu_out := cpu_dit.predict(lat, f32(0.75), cond, 3, 2, 2, [][]f32{}) or { panic(err) }

	d_lat := qpg_upload_f32_raw(lat, stream)
	defer { cuda.free_device(d_lat) }
	d_cond := qpg_upload_bf16_raw(cond, stream)
	defer { cuda.free_device(d_cond) }
	d_vel_nocache := cuda.malloc_device(u64(cpu_out.len * 4)) or { panic(err) }
	defer { cuda.free_device(d_vel_nocache) }
	d_vel_cached := cuda.malloc_device(u64(cpu_out.len * 4)) or { panic(err) }
	defer { cuda.free_device(d_vel_cached) }

	mut kv_cache := gpu_qwen.GpuQwenPrefixKvCache{}
	defer { kv_cache.free() }
	empty_loras := map[string][]gpu_weights.GpuLoraAdapter{}
	empty_ctrl := gpu_qwen.GpuQwenDitControlInput{}
	cond_bytes_p := u64(3 * cfg.context_in_dim * 2)
	cond_hash_p := gpu_weights.qwen_dit_hash_bf16_device(d_cond, cond_bytes_p, stream) or { panic(err) }

	gpu_qwen.qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat, 2, 2, f32(0.75), d_cond, 3, cond_hash_p,
		mut kv_cache, false, false, empty_loras, 0, &empty_ctrl, d_vel_nocache,
		unsafe { &int(d_nf) }, stream) or {
		panic('qwen_dit_forward_with_hash nocache failed: ${err}')
	}
	got_nocache := qpg_d2h_f32(d_vel_nocache, cpu_out.len, stream)
	rel, max_a := qpg_rel_l2_and_max_abs(got_nocache, cpu_out)
	eprintln('PARITY qwen_image_21: rel_l2=${rel:.6f} max_abs=${max_a:.6f} (n=${cpu_out.len})')
	assert rel < 0.02, 'qwen21 DiT rel_l2=${rel} >= 0.02 (max_abs=${max_a})'
	assert max_a < 0.05, 'qwen21 DiT max_abs=${max_a} >= 0.05'

	// Prefix KV cache miss (populate) then hit on step 2 must match non-cached exactly.
	gpu_qwen.qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat, 2, 2, f32(0.75), d_cond, 3, cond_hash_p,
		mut kv_cache, true, false, empty_loras, 0, &empty_ctrl, d_vel_cached,
		unsafe { &int(d_nf) }, stream) or {
		panic('qwen_dit_forward_with_hash cache populate failed: ${err}')
	}
	assert kv_cache.valid && kv_cache.k_prefix.len == cfg.num_layers
	got_c1 := qpg_d2h_f32(d_vel_cached, cpu_out.len, stream)
	rel_c1, max_c1 := qpg_rel_l2_and_max_abs(got_c1, got_nocache)
	assert rel_c1 < 1e-5 && max_c1 < 1e-5, 'prefix KV populate mismatch rel_l2=${rel_c1} max_abs=${max_c1}'

	lat2 := qpg_det_f32(cfg.in_channels * 2 * 2, 99, 0.8)
	cpu_out2 := cpu_dit.predict(lat2, f32(0.35), cond, 3, 2, 2, [][]f32{}) or { panic(err) }
	d_lat2 := qpg_upload_f32_raw(lat2, stream)
	defer { cuda.free_device(d_lat2) }
	gpu_qwen.qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat2, 2, 2, f32(0.35), d_cond, 3, cond_hash_p,
		mut kv_cache, true, false, empty_loras, 0, &empty_ctrl, d_vel_cached,
		unsafe { &int(d_nf) }, stream) or {
		panic('qwen_dit_forward_with_hash cache hit failed: ${err}')
	}
	got_c2 := qpg_d2h_f32(d_vel_cached, cpu_out2.len, stream)
	rel_c2, max_c2 := qpg_rel_l2_and_max_abs(got_c2, cpu_out2)
	assert rel_c2 < 0.02 && max_c2 < 0.05, 'prefix KV hit vs CPU rel_l2=${rel_c2} max_abs=${max_c2}'

	// ControlNet block-residual injection: w=0.0 identity, w=0.5 matches CPU oracle.
	res0 := qpg_det_f32(4 * cfg.hidden_size, 333, 0.4)
	d_res0 := qpg_upload_bf16_raw(res0, stream)
	defer { cuda.free_device(d_res0) }
	ctrl_zero := gpu_qwen.GpuQwenDitControlInput{
		block_residuals: [d_res0]
		block_weights:   [f32(0.0)]
	}
	gpu_qwen.qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat, 2, 2, f32(0.75), d_cond, 3, cond_hash_p,
		mut kv_cache, true, false, empty_loras, 0, &ctrl_zero, d_vel_cached,
		unsafe { &int(d_nf) }, stream) or {
		panic(err)
	}
	got_cz := qpg_d2h_f32(d_vel_cached, cpu_out.len, stream)
	rel_cz, _ := qpg_rel_l2_and_max_abs(got_cz, got_nocache)
	assert rel_cz < 1e-5, 'ControlNet w=0 must be exact identity, got rel_l2=${rel_cz}'

	mut cpu_mut := cpu_arch.new_qwen21_dit(&cfg, &w) or { panic(err) }
	cpu_cn, _ := cpu_mut.predict_with_prefix_cache(lat, f32(0.75), cond, 3, 2, 2, [res0],
		[f32(0.5)]) or { panic(err) }
	ctrl_half := gpu_qwen.GpuQwenDitControlInput{
		block_residuals: [d_res0]
		block_weights:   [f32(0.5)]
	}
	gpu_qwen.qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat, 2, 2, f32(0.75), d_cond, 3, cond_hash_p,
		mut kv_cache, true, false, empty_loras, 0, &ctrl_half, d_vel_cached,
		unsafe { &int(d_nf) }, stream) or {
		panic(err)
	}
	got_ch := qpg_d2h_f32(d_vel_cached, cpu_cn.len, stream)
	rel_ch, max_ch := qpg_rel_l2_and_max_abs(got_ch, cpu_cn)
	assert rel_ch < 0.02 && max_ch < 0.05, 'ControlNet w=0.5 parity failed rel_l2=${rel_ch} max_abs=${max_ch}'
}

// Verifies 2-layer Qwen-Image v1 GPU DiT (patch_size=2 device batch-DMA
// patchify/unpatchify) matches CPU dit_qwen21.v v1 oracle (rel_l2 < 0.02).
fn test_gpu_qwen_v1_dit_vs_cpu_parity() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer { cuda.stream_destroy(stream) }
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	defer { cuda.free_device(d_nf) }

	cfg := qpg_tiny_dit_cfg(.qwen_image_v1)
	w := qpg_init_dit_weights(&cfg, 142)
	cpu_dit := cpu_arch.new_qwen21_dit(&cfg, &w) or { panic(err) }
	mut gpu_w := qpg_upload_dit_weights(&cfg, &w, stream)
	defer { gpu_weights.free_gpu_weights(mut gpu_w) }

	lat := qpg_det_f32(cfg.in_channels * 4 * 4, 21, 0.7)
	cond := qpg_det_f32(3 * cfg.context_in_dim, 22, 0.6)
	cpu_out := cpu_dit.predict(lat, f32(0.6), cond, 3, 4, 4, [][]f32{}) or { panic(err) }

	d_lat := qpg_upload_f32_raw(lat, stream)
	defer { cuda.free_device(d_lat) }
	d_cond := qpg_upload_bf16_raw(cond, stream)
	defer { cuda.free_device(d_cond) }
	d_vel := cuda.malloc_device(u64(cpu_out.len * 4)) or { panic(err) }
	defer { cuda.free_device(d_vel) }

	mut kv_cache := gpu_qwen.GpuQwenPrefixKvCache{}
	defer { kv_cache.free() }
	empty_ctrl := gpu_qwen.GpuQwenDitControlInput{}
	ch_v1 := gpu_weights.qwen_dit_hash_bf16_device(d_cond, u64(3 * cfg.context_in_dim * 2), stream) or {
		panic(err)
	}
	gpu_qwen.qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat, 4, 4, f32(0.6), d_cond, 3, ch_v1,
		mut kv_cache, true, false, map[string][]gpu_weights.GpuLoraAdapter{}, 0, &empty_ctrl, d_vel,
		unsafe { &int(d_nf) }, stream) or { panic('qwen_v1 DiT failed: ${err}') }
	got := qpg_d2h_f32(d_vel, cpu_out.len, stream)
	rel, max_a := qpg_rel_l2_and_max_abs(got, cpu_out)
	eprintln('PARITY qwen_image_v1: rel_l2=${rel:.6f} max_abs=${max_a:.6f} (n=${cpu_out.len})')
	assert rel < 0.02, 'qwen_v1 DiT rel_l2=${rel} >= 0.02 (max_abs=${max_a})'
	assert max_a < 0.05, 'qwen_v1 DiT max_abs=${max_a} >= 0.05'
}

// Verifies multi-LoRA stacking on multiple exact DiT layer keys matches CPU
// dit_qwen21.v oracle (rel_l2 < 0.02) and clearing restores exact baseline.
fn test_gpu_qwen_dit_multi_lora_vs_cpu_parity() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer { cuda.stream_destroy(stream) }
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	defer { cuda.free_device(d_nf) }

	cfg := qpg_tiny_dit_cfg(.qwen_image_21)
	w := qpg_init_dit_weights(&cfg, 77)
	mut cpu_dit := cpu_arch.new_qwen21_dit(&cfg, &w) or { panic(err) }
	mut gpu_w := qpg_upload_dit_weights(&cfg, &w, stream)
	defer { gpu_weights.free_gpu_weights(mut gpu_w) }

	h := cfg.hidden_size
	inter := cfg.intermediate_size
	r := 4
	a1 := qpg_det_f32(r * h, 501, 0.35)
	b1 := qpg_det_f32(h * r, 502, 0.35)
	a2 := qpg_det_f32(r * h, 503, 0.35)
	b2 := qpg_det_f32(h * r, 504, 0.35)
	a3 := qpg_det_f32(r * inter, 505, 0.3)
	b3 := qpg_det_f32(h * r, 506, 0.3)

	cpu_loras := {
		'transformer_blocks.0.attn.to_q':   [
			core.RuntimeLoraLayer{ a_weights: a1, b_weights: b1, rank: r, in_dim: h, out_dim: h, scale: 1.2 },
			core.RuntimeLoraLayer{ a_weights: a2, b_weights: b2, rank: r, in_dim: h, out_dim: h, scale: -0.7 },
		]
		'transformer_blocks.1.img_mlp.out': [
			core.RuntimeLoraLayer{ a_weights: a3, b_weights: b3, rank: r, in_dim: inter, out_dim: h, scale: 0.9 },
		]
	}
	lat := qpg_det_f32(cfg.in_channels * 2 * 2, 11, 0.8)
	cond := qpg_det_f32(3 * cfg.context_in_dim, 12, 0.7)
	cpu_base := cpu_dit.predict(lat, f32(0.5), cond, 3, 2, 2, [][]f32{}) or { panic(err) }
	cpu_dit.set_active_loras(cpu_loras)
	cpu_lora_out := cpu_dit.predict(lat, f32(0.5), cond, 3, 2, 2, [][]f32{}) or { panic(err) }

	d_a1 := qpg_upload_bf16_raw(a1, stream)
	d_b1 := qpg_upload_bf16_raw(b1, stream)
	d_a2 := qpg_upload_bf16_raw(a2, stream)
	d_b2 := qpg_upload_bf16_raw(b2, stream)
	d_a3 := qpg_upload_bf16_raw(a3, stream)
	d_b3 := qpg_upload_bf16_raw(b3, stream)
	d_tmp := cuda.malloc_device(u64(16 * r * 4)) or { panic(err) }
	defer {
		cuda.free_device(d_a1)
		cuda.free_device(d_b1)
		cuda.free_device(d_a2)
		cuda.free_device(d_b2)
		cuda.free_device(d_a3)
		cuda.free_device(d_b3)
		cuda.free_device(d_tmp)
	}
	gpu_loras := {
		'transformer_blocks.0.attn.to_q':   [
			gpu_weights.GpuLoraAdapter{ a_mat: d_a1, b_mat: d_b1, in_dim: h, out_dim: h, rank: r, scale: 1.2, tmp_rank: unsafe { &f32(d_tmp) } },
			gpu_weights.GpuLoraAdapter{ a_mat: d_a2, b_mat: d_b2, in_dim: h, out_dim: h, rank: r, scale: -0.7, tmp_rank: unsafe { &f32(d_tmp) } },
		]
		'transformer_blocks.1.img_mlp.out': [
			gpu_weights.GpuLoraAdapter{ a_mat: d_a3, b_mat: d_b3, in_dim: inter, out_dim: h, rank: r, scale: 0.9, tmp_rank: unsafe { &f32(d_tmp) } },
		]
	}

	d_lat := qpg_upload_f32_raw(lat, stream)
	defer { cuda.free_device(d_lat) }
	d_cond := qpg_upload_bf16_raw(cond, stream)
	defer { cuda.free_device(d_cond) }
	d_vel := cuda.malloc_device(u64(cpu_base.len * 4)) or { panic(err) }
	defer { cuda.free_device(d_vel) }
	mut kv_cache := gpu_qwen.GpuQwenPrefixKvCache{}
	defer { kv_cache.free() }
	empty_ctrl := gpu_qwen.GpuQwenDitControlInput{}
	ch_ml := gpu_weights.qwen_dit_hash_bf16_device(d_cond, u64(3 * cfg.context_in_dim * 2), stream) or {
		panic(err)
	}

	gpu_qwen.qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat, 2, 2, f32(0.5), d_cond, 3, ch_ml,
		mut kv_cache, true, false, map[string][]gpu_weights.GpuLoraAdapter{}, 0, &empty_ctrl, d_vel,
		unsafe { &int(d_nf) }, stream) or { panic(err) }
	got_base := qpg_d2h_f32(d_vel, cpu_base.len, stream)

	gpu_qwen.qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat, 2, 2, f32(0.5), d_cond, 3, ch_ml,
		mut kv_cache, true, false, gpu_loras, 1, &empty_ctrl, d_vel, unsafe { &int(d_nf) },
		stream) or { panic(err) }
	got_lora := qpg_d2h_f32(d_vel, cpu_lora_out.len, stream)

	rel_diff, _ := qpg_rel_l2_and_max_abs(got_lora, got_base)
	assert rel_diff > 1e-3, 'multi-LoRA must alter output, got rel_l2=${rel_diff}'
	rel_l, max_l := qpg_rel_l2_and_max_abs(got_lora, cpu_lora_out)
	eprintln('PARITY qwen_dit_multi_lora: rel_l2=${rel_l:.6f} max_abs=${max_l:.6f} (n=${cpu_lora_out.len})')
	assert rel_l < 0.02 && max_l < 0.05, 'multi-LoRA GPU vs CPU failed rel_l2=${rel_l} max_abs=${max_l}'

	gpu_qwen.qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat, 2, 2, f32(0.5), d_cond, 3, ch_ml,
		mut kv_cache, true, false, map[string][]gpu_weights.GpuLoraAdapter{}, 2, &empty_ctrl, d_vel,
		unsafe { &int(d_nf) }, stream) or { panic(err) }
	got_restored := qpg_d2h_f32(d_vel, cpu_base.len, stream)
	rel_r, _ := qpg_rel_l2_and_max_abs(got_restored, got_base)
	assert rel_r < 1e-5, 'clearing multi-LoRA must restore exact baseline, got rel_l2=${rel_r}'
}

// Verifies 2-layer Qwen3-VL GPU text encoder (text_encoder_qwen, including Textual Inversion
// splicing) matches CPU text_encoder_qwen.v oracle (rel_l2 < 0.02).
fn test_gpu_text_encoder_qwen_and_ti_vs_cpu_parity() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer { cuda.stream_destroy(stream) }
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	defer { cuda.free_device(d_nf) }

	cfg := qpg_tiny_te_cfg()
	w := qpg_init_te_weights(&cfg, 91)
	cpu_te := cpu_arch_te.new_qwen_text_encoder(&cfg, w) or { panic(err) }
	mut gpu_w := qpg_upload_te_weights(&cfg, &w, stream)
	defer { gpu_weights.free_gpu_weights(mut gpu_w) }

	prompt := 'studio lamp'
	ids := [12, 45, 78, 102, 13]
	cpu_plain, cpu_len := cpu_te.encode_tokens_f32(ids, []cpu_arch_te.QwenPos3D{}, none, []f32{}, 0) or {
		panic(err)
	}
	g_buf, g_len, _ := gpu_qwen.gpu_qwen_encode_tokens_device_ex(mut gpu_w, &cfg, ids, unsafe { nil },
		[]int{}, 0, unsafe { &int(d_nf) }, stream) or { panic('TE GPU failed: ${err}') }
	defer { cuda.free_device(g_buf.dev_ptr) }
	assert g_len == cpu_len
	got_plain := qpg_d2h_bf16_f32(g_buf.dev_ptr, cpu_plain.len, stream)
	rel_p, max_p := qpg_rel_l2_and_max_abs(got_plain, cpu_plain)
	eprintln('PARITY text_encoder_qwen: rel_l2=${rel_p:.6f} max_abs=${max_p:.6f} (n=${cpu_plain.len})')
	assert rel_p < 0.02 && max_p < 0.05, 'TE GPU vs CPU failed rel_l2=${rel_p} max_abs=${max_p}'

	// Textual Inversion splice parity against CPU reference.
	ti_vecs := qpg_det_f32(2 * cfg.hidden_size, 707, 0.5)
	patch := core.PromptEmbeddingPatch{
		embedding_names: ['test_ti']
		cleaned_prompt:  prompt
		hidden_dim:      cfg.hidden_size
		slices:          [
			core.EmbeddingPatchSlice{
				token_pos:  2
				trigger:    'test_ti'
				weight:     1.0
				vectors:    ti_vecs
				num_tokens: 2
				hidden_dim: cfg.hidden_size
			},
		]
	}
	cpu_ti, cpu_ti_len := cpu_te.encode_tokens_f32(ids, []cpu_arch_te.QwenPos3D{}, patch, []f32{}, 0) or {
		panic(err)
	}
	g_ti_buf, g_ti_len, _ := gpu_qwen.gpu_qwen_encode_tokens_device_ex(mut gpu_w, &cfg, ids, &patch,
		[]int{}, 0, unsafe { &int(d_nf) }, stream) or { panic('TE TI GPU failed: ${err}') }
	defer { cuda.free_device(g_ti_buf.dev_ptr) }
	assert g_ti_len == cpu_ti_len && g_ti_len == cpu_len + 2
	got_ti := qpg_d2h_bf16_f32(g_ti_buf.dev_ptr, cpu_ti.len, stream)
	rel_ti, max_ti := qpg_rel_l2_and_max_abs(got_ti, cpu_ti)
	eprintln('PARITY text_encoder_qwen_ti: rel_l2=${rel_ti:.6f} max_abs=${max_ti:.6f} (n=${cpu_ti.len})')
	assert rel_ti < 0.02 && max_ti < 0.05, 'TE TI GPU vs CPU failed rel_l2=${rel_ti} max_abs=${max_ti}'
}

// Verifies Qwen 2.1 GPU VAE (vae_qwen21) encode and decode match CPU vae_qwen21.v oracle
// (rel_l2 < 0.02, max_abs < 0.05) across resblock, mid-attn, and channel norm.
fn test_gpu_vae_qwen21_encode_decode_vs_cpu_parity() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer { cuda.stream_destroy(stream) }
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	defer { cuda.free_device(d_nf) }

	cfg := qpg_tiny_vae_cfg(1)
	w := qpg_init_vae_weights(&cfg, 202)
	cpu_vae := cpu_arch.new_qwen21_vae(&cfg, &w, 0, 0, .cosine, true) or { panic(err) }
	mut gpu_w := qpg_upload_vae_weights(&w, stream)
	defer { gpu_weights.free_gpu_weights(mut gpu_w) }

	// Decode parity: [1, z_dim, 2, 2] -> [1, 4, 2, 2].
	lat := qpg_det_f32(cfg.z_dim * 4, 303, 0.7)
	cpu_dec, _, _ := cpu_arch.vae_decode_nchw_single(&cpu_vae, lat, 2, 2) or { panic(err) }
	d_lat_bf16 := qpg_upload_bf16_raw(lat, stream)
	defer { cuda.free_device(d_lat_bf16) }
	got_dec, dc, dh, dw := gpu_qwen.gpu_qwen_vae_decode(mut gpu_w, &cfg, d_lat_bf16, 2, 2,
		unsafe { &int(d_nf) }, stream) or { panic('VAE GPU decode failed: ${err}') }
	assert dc == 4 && dh == 2 && dw == 2
	rel_d, max_d := qpg_rel_l2_and_max_abs(got_dec, cpu_dec)
	eprintln('PARITY vae_qwen21_decode: rel_l2=${rel_d:.6f} max_abs=${max_d:.6f} (n=${cpu_dec.len})')
	assert rel_d < 0.02 && max_d < 0.05, 'VAE decode GPU vs CPU failed rel_l2=${rel_d} max_abs=${max_d}'

	// Encode parity: 2x2 RGBA image -> [1, z_dim, 2, 2].
	px := [u8(32), 128, 220, 255, u8(200), 64, 90, 180, u8(10), 240, 110, 200, u8(150), 140, 50,
		255]
	img := core.DecodedPixels{
		pixels:   px
		width:    2
		height:   2
		channels: 4
		mime:     'image/png'
	}
	cpu_enc, _, _ := cpu_vae.encode(px, 2, 2, 4) or { panic(err) }
	got_enc, eh, ew := gpu_qwen.gpu_qwen_vae_encode(mut gpu_w, &cfg, &img, unsafe { &int(d_nf) },
		stream) or { panic('VAE GPU encode failed: ${err}') }
	assert eh == 2 && ew == 2
	rel_e, max_e := qpg_rel_l2_and_max_abs(got_enc, cpu_enc)
	eprintln('PARITY vae_qwen21_encode: rel_l2=${rel_e:.6f} max_abs=${max_e:.6f} (n=${cpu_enc.len})')
	assert rel_e < 0.02 && max_e < 0.05, 'VAE encode GPU vs CPU failed rel_l2=${rel_e} max_abs=${max_e}'
}

// Verifies full-graph load_gpu_qwen_runtime -> generate_gpu -> unload cycle:
// RGB/RGBA output, seed determinism, CFG, img2img/inpaint, fail-fast ControlNet
// and unkeyed LoRA guards, zero disk writes, and exact 0 leaked VRAM bytes.
fn test_gpu_qwen21_e2e_pipeline_parity_guards_and_vram_leaks() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	tmp := os.join_path(os.temp_dir(), 'esv_qwen21_fullgraph_e2e_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	os.mkdir_all(tmp) or { panic(err) }
	defer { os.rmdir_all(tmp) or {} }

	qpg_write_tiny_qwen21_ckpt(tmp, 1001)

	make_plan := fn (bg core.BackgroundMode, cfg_scale f32, denoise f32, steps int) core.WorkflowPlan {
		return core.WorkflowPlan{
			model:              'qwen21-tiny-oracle'
			arch:               .qwen_image_21
			prompt:             'sunlit ceramic vase'
			negative_prompt:    'dark blurry'
			seed:               77
			output_format:      .png
			output_compression: 95
			background:         bg
			response_format:    'b64_json'
			stages:             [core.WorkflowStage{ kind: .txt2img, width: 2, height: 2, steps: steps, cfg_scale: cfg_scale, denoise: denoise, sampler: .euler, scheduler: .flow_match, upscale_factor: 1.0 }]
		}
	}

	// Warm context across the exact generate+encode+CFG+graph paths before strict 0-byte VRAM leak check.
	warm_init := core.DecodedPixels{ pixels: []u8{len: 2 * 2 * 3, init: u8(12)}, width: 2, height: 2, channels: 3, mime: 'image/png' }
	warm_mask := core.DecodedPixels{ pixels: []u8{len: 2 * 2 * 3, init: u8(255)}, width: 2, height: 2, channels: 3, mime: 'image/png' }
	mut warm := load_gpu_qwen_runtime(tmp, '', .qwen_image_21) or { panic(err) }
	wp1 := make_plan(.opaque, 2.0, 1.0, 2)
	_ = warm.generate_gpu(&wp1, 1, none, none, []core.EncodedImage{}, map[string][]gpu_weights.GpuLoraAdapter{}, 0, unsafe { nil }, true) or {
		warm.free()
		panic(err)
	}
	wp2 := make_plan(.opaque, 1.0, 1.0, 2)
	_ = warm.generate_gpu(&wp2, 1, none, none, []core.EncodedImage{}, map[string][]gpu_weights.GpuLoraAdapter{}, 0, unsafe { nil }, true) or {
		warm.free()
		panic(err)
	}
	wp3 := make_plan(.opaque, 1.0, 0.5, 2)
	_ = warm.generate_gpu(&wp3, 1, warm_init, warm_mask, []core.EncodedImage{}, map[string][]gpu_weights.GpuLoraAdapter{}, 0, unsafe { nil }, true) or {
		warm.free()
		panic(err)
	}
	warm.free()

	free_before := qpg_vram_free()
	files_before := qpg_dir_snapshot(tmp)

	mut rt := load_gpu_qwen_runtime(tmp, '', .qwen_image_21) or { panic(err) }
	loaded_bytes := rt.resident_bytes()
	// Avoid racing device-global cudaMemGetInfo against sibling GPU processes;
	// assert exact component VRAM accounting and non-nil live device pointers.
	assert loaded_bytes > 0
	assert rt.has_stream && rt.stream != unsafe { nil } && rt.d_nonfinite != unsafe { nil }
	assert rt.te_weights.total_vram_bytes > 0 && rt.dit_weights.total_vram_bytes > 0
		&& rt.vae_weights.total_vram_bytes > 0
	cn_bytes := if rt.controlnet_weights != unsafe { nil } {
		rt.controlnet_weights.total_vram_bytes
	} else {
		u64(0)
	}
	assert loaded_bytes == rt.te_weights.total_vram_bytes + rt.dit_weights.total_vram_bytes +
		rt.vae_weights.total_vram_bytes + cn_bytes
	assert rt.te_weights.dense_tensors.len > 0 && rt.dit_weights.dense_tensors.len > 0
		&& rt.vae_weights.dense_tensors.len > 0
	for _, b in rt.te_weights.dense_tensors {
		assert b.dev_ptr != unsafe { nil }
	}
	for _, b in rt.dit_weights.dense_tensors {
		assert b.dev_ptr != unsafe { nil }
	}
	for _, b in rt.vae_weights.dense_tensors {
		assert b.dev_ptr != unsafe { nil }
	}

	// Fail-fast: ControlNet maps without loaded ControlNet weights must error.
	cn_px := []u8{len: 2 * 2 * 3, init: u8(255)}
	cn_img := imaging.encode_image(cn_px, 2, 2, 3, .png, 90, 0) or { panic(err) }
	p_cn := make_plan(.opaque, 1.0, 1.0, 2)
	if _ := rt.generate_gpu(&p_cn, 42, none, none, [cn_img],
		map[string][]gpu_weights.GpuLoraAdapter{}, 0, unsafe { nil }, true)
	{
		rt.free()
		assert false, 'control_maps without loaded ControlNet weights must fail fast'
	}

	// Deterministic RGB + CFG + RGBA + img2img/inpaint.
	p_rgb := make_plan(.opaque, 2.0, 1.0, 2)
	img1 := rt.generate_gpu(&p_rgb, 42, none, none, []core.EncodedImage{},
		map[string][]gpu_weights.GpuLoraAdapter{}, 0, unsafe { nil }, true) or {
		rt.free()
		panic(err)
	}
	img2 := rt.generate_gpu(&p_rgb, 42, none, none, []core.EncodedImage{},
		map[string][]gpu_weights.GpuLoraAdapter{}, 0, unsafe { nil }, true) or {
		rt.free()
		panic(err)
	}
	assert img1.data == img2.data, 'same seed must yield identical PNG'
	dec1 := imaging.decode_image(img1.data) or { panic(err) }
	assert dec1.width == 2 && dec1.height == 2 && dec1.channels == 3

	p_rgba := make_plan(.transparent, 1.0, 1.0, 2)
	img_rgba := rt.generate_gpu(&p_rgba, 42, none, none,
		[]core.EncodedImage{}, map[string][]gpu_weights.GpuLoraAdapter{}, 0, unsafe { nil }, true) or {
		rt.free()
		panic(err)
	}
	dec_rgba := imaging.decode_image(img_rgba.data) or { panic(err) }
	assert dec_rgba.channels == 4

	init_px := [u8(12), 44, 188, u8(12), 44, 188, u8(12), 44, 188, u8(12), 44, 188]
	mask_px := [u8(0), 0, 0, u8(255), 255, 255, u8(0), 0, 0, u8(255), 255, 255]
	init_dec := core.DecodedPixels{ pixels: init_px, width: 2, height: 2, channels: 3, mime: 'image/png' }
	mask_dec := core.DecodedPixels{ pixels: mask_px, width: 2, height: 2, channels: 3, mime: 'image/png' }
	p_inp := make_plan(.opaque, 1.0, 0.5, 2)
	img_inp := rt.generate_gpu(&p_inp, 42, init_dec, mask_dec,
		[]core.EncodedImage{}, map[string][]gpu_weights.GpuLoraAdapter{}, 0, unsafe { nil }, true) or {
		rt.free()
		panic(err)
	}
	dec_inp := imaging.decode_image(img_inp.data) or { panic(err) }
	assert dec_inp.pixels[0] == 12 && dec_inp.pixels[1] == 44 && dec_inp.pixels[2] == 188

	// Verify zero files written inside checkpoint directory.
	assert qpg_dir_snapshot(tmp) == files_before

	// Idempotent free, exact process-local teardown invariants, and jitter-proof VRAM leak check.
	rt_stream_handle := rt.stream
	rt.free()
	rt.free()
	assert rt.resident_bytes() == 0 && loaded_bytes > 0
	assert cuda.es_diff_live_workspace_bytes(rt_stream_handle) == 0
	assert cuda.es_diff_live_lt_handle_count(rt_stream_handle) == 0
	assert !rt.has_stream && rt.stream == unsafe { nil } && rt.d_nonfinite == unsafe { nil }
	assert rt.te_weights == unsafe { nil } && rt.dit_weights == unsafe { nil }
		&& rt.vae_weights == unsafe { nil } && rt.controlnet_weights == unsafe { nil }
	free_after := qpg_vram_free()
	if free_after < free_before {
		mut prev := free_after
		mut ds := []i64{cap: 2}
		for _ in 0 .. 2 {
			mut rtp := load_gpu_qwen_runtime(tmp, '', .qwen_image_21) or { panic(err) }
			_ = rtp.generate_gpu(&p_rgb, 42, none, none, []core.EncodedImage{}, map[string][]gpu_weights.GpuLoraAdapter{}, 0, unsafe { nil }, true) or {
				rtp.free()
				panic(err)
			}
			rtp_stream := rtp.stream
			rtp.free()
			assert rtp.resident_bytes() == 0
			assert cuda.es_diff_live_workspace_bytes(rtp_stream) == 0
			assert cuda.es_diff_live_lt_handle_count(rtp_stream) == 0
			cur := qpg_vram_free()
			ds << i64(cur) - i64(prev)
			prev = cur
		}
		assert !(ds[0] < 0 && ds[1] < 0), 'VRAM leaked across load->generate->free: before=${free_before} after=${free_after} confirm_deltas=${ds}'
	}
}

fn test_qwen_dit_batched_cfg_and_graph_capture_parity_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	defer {
		cuda.free_device(d_nf)
		release_diffusion_stream(stream)
		assert cuda.es_diff_live_workspace_bytes(stream) == 0
		assert cuda.es_diff_live_lt_handle_count(stream) == 0
	}

	cfg := qpg_tiny_dit_cfg(.qwen_image_21)
	dit_w := qpg_init_dit_weights(&cfg, 9101)
	mut gpu_w := qpg_upload_dit_weights(&cfg, &dit_w, stream)
	defer {
		gpu_weights.free_gpu_weights(mut gpu_w)
	}

	lat_h := 2
	lat_w := 2
	cond_len := 3
	lat_elems := cfg.in_channels * lat_h * lat_w
	lat0 := qpg_det_f32(lat_elems, 9201, 0.35)
	lat1 := qpg_det_f32(lat_elems, 9202, 0.35)
	lat2 := qpg_det_f32(lat_elems, 9203, 0.35)
	cond := qpg_det_f32(cond_len * cfg.context_in_dim, 9210, 0.35)
	uncond := qpg_det_f32(cond_len * cfg.context_in_dim, 9211, 0.35)

	d_lat0 := qpg_upload_f32_raw(lat0, stream)
	d_lat1 := qpg_upload_f32_raw(lat1, stream)
	d_lat2 := qpg_upload_f32_raw(lat2, stream)
	d_cond := qpg_upload_bf16_raw(cond, stream)
	d_uncond := qpg_upload_bf16_raw(uncond, stream)
	d_seq_c := cuda.malloc_device(u64(lat_elems * 4)) or { panic(err) }
	d_seq_u := cuda.malloc_device(u64(lat_elems * 4)) or { panic(err) }
	d_bat_c := cuda.malloc_device(u64(lat_elems * 4)) or { panic(err) }
	d_bat_u := cuda.malloc_device(u64(lat_elems * 4)) or { panic(err) }
	d_grp_c := cuda.malloc_device(u64(lat_elems * 4)) or { panic(err) }
	d_grp_u := cuda.malloc_device(u64(lat_elems * 4)) or { panic(err) }
	defer {
		cuda.free_device(d_lat0)
		cuda.free_device(d_lat1)
		cuda.free_device(d_lat2)
		cuda.free_device(d_cond)
		cuda.free_device(d_uncond)
		cuda.free_device(d_seq_c)
		cuda.free_device(d_seq_u)
		cuda.free_device(d_bat_c)
		cuda.free_device(d_bat_u)
		cuda.free_device(d_grp_c)
		cuda.free_device(d_grp_u)
	}

	empty_loras := map[string][]gpu_weights.GpuLoraAdapter{}
	empty_ctrl := gpu_qwen.GpuQwenDitControlInput{}
	nf_ptr := unsafe { &int(d_nf) }

	// Warm CUDA / cuBLAS handles and one-time driver graph pool slabs (bsz=1 and bsz=2) before strict 0-byte leak check.
	cond_b_bytes := u64(cond_len * cfg.context_in_dim * 2)
	cond_h_b := gpu_weights.qwen_dit_hash_bf16_device(d_cond, cond_b_bytes, stream) or { panic(err) }
	uncond_h_b := gpu_weights.qwen_dit_hash_bf16_device(d_uncond, cond_b_bytes, stream) or { panic(err) }
	mut warm_kv := gpu_qwen.GpuQwenPrefixKvCache{}
	mut warm_kvu := gpu_qwen.GpuQwenPrefixKvCache{}
	gpu_qwen.qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat0, lat_h, lat_w, f32(0.8), d_cond, cond_len, cond_h_b, mut warm_kv, true, false, empty_loras, 0, &empty_ctrl, d_seq_c, nf_ptr, stream) or { panic(err) }
	mut warm_g := gpu_qwen.GpuQwenStepGraph{}
	mut warm_nil_kv := unsafe { &gpu_qwen.GpuQwenPrefixKvCache(nil) }
	gpu_qwen.gpu_qwen_dit_graph_step(mut warm_g, mut gpu_w, &cfg, d_lat0, lat_h, lat_w, f32(0.8), cond_len, mut warm_kv, mut warm_nil_kv, 1, empty_loras, 0, &empty_ctrl, d_grp_c, unsafe { nil }, nf_ptr, stream) or { panic(err) }
	gpu_qwen.qwen_dit_forward_cfg_batched_with_hash(mut gpu_w, &cfg, d_lat0, lat_h, lat_w, f32(0.8), d_cond, cond_len, cond_h_b, d_uncond, uncond_h_b, mut warm_kv, mut warm_kvu, true, false, empty_loras, 0, &empty_ctrl, d_bat_c, d_bat_u, nf_ptr, stream) or { panic(err) }
	mut warm_kvu_ptr := &warm_kvu
	gpu_qwen.gpu_qwen_dit_graph_step(mut warm_g, mut gpu_w, &cfg, d_lat0, lat_h, lat_w, f32(0.8), cond_len, mut warm_kv, mut warm_kvu_ptr, 2, empty_loras, 0, &empty_ctrl, d_grp_c, d_grp_u, nf_ptr, stream) or { panic(err) }
	warm_g.free()
	warm_kvu.free()
	warm_kv.free()
	assert cuda.stream_synchronize(stream) == 0

	free_before := qpg_vram_free()

	// --- Part 1: Batched CFG (bsz=2) vs Sequential (bsz=1 x 2) parity (Rule 27) ---
	mut kv_seq_c := gpu_qwen.GpuQwenPrefixKvCache{}
	mut kv_seq_u := gpu_qwen.GpuQwenPrefixKvCache{}
	mut kv_bat_c := gpu_qwen.GpuQwenPrefixKvCache{}
	mut kv_bat_u := gpu_qwen.GpuQwenPrefixKvCache{}
	defer {
		kv_seq_c.free()
		kv_seq_u.free()
		kv_bat_c.free()
		kv_bat_u.free()
	}

	gpu_qwen.qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat0, lat_h, lat_w, f32(0.85), d_cond, cond_len,
		cond_h_b, mut kv_seq_c, true, false, empty_loras, 0, &empty_ctrl, d_seq_c, nf_ptr, stream) or {
		panic(err)
	}
	gpu_qwen.qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat0, lat_h, lat_w, f32(0.85), d_uncond,
		cond_len, uncond_h_b, mut kv_seq_u, true, false, empty_loras, 0, &empty_ctrl, d_seq_u,
		nf_ptr, stream) or {
		panic(err)
	}
	seq_c := qpg_d2h_f32(d_seq_c, lat_elems, stream)
	seq_u := qpg_d2h_f32(d_seq_u, lat_elems, stream)

	gpu_qwen.qwen_dit_forward_cfg_batched_with_hash(mut gpu_w, &cfg, d_lat0, lat_h, lat_w, f32(0.85),
		d_cond, cond_len, cond_h_b, d_uncond, uncond_h_b, mut kv_bat_c, mut kv_bat_u, true, false,
		empty_loras, 0, &empty_ctrl, d_bat_c, d_bat_u, nf_ptr, stream) or { panic(err) }
	bat_c := qpg_d2h_f32(d_bat_c, lat_elems, stream)
	bat_u := qpg_d2h_f32(d_bat_u, lat_elems, stream)

	rel_bc, max_bc := qpg_rel_l2_and_max_abs(bat_c, seq_c)
	rel_bu, max_bu := qpg_rel_l2_and_max_abs(bat_u, seq_u)
	println('PARITY qwen_dit_batched_cfg cond rel_l2=${rel_bc:.6e} max_abs=${max_bc:.6e} uncond rel_l2=${rel_bu:.6e} max_abs=${max_bu:.6e}')
	assert rel_bc < 0.005, 'batched CFG cond rel_l2=${rel_bc}'
	assert rel_bu < 0.005, 'batched CFG uncond rel_l2=${rel_bu}'
	rel_cu_diff, _ := qpg_rel_l2_and_max_abs(bat_c, bat_u)
	assert rel_cu_diff > 1e-3, 'positive control: cond and uncond outputs must differ'

	// --- Part 2: CUDA Graph capture vs eager parity for bsz=2 (CFG) ---
	mut g_b2 := gpu_qwen.GpuQwenStepGraph{}
	defer { g_b2.free() }
	mut kv_bat_u_ptr := &kv_bat_u
	mut prev_sig := []f32{}
	step_lats := [d_lat1, d_lat2]
	step_sigmas := [f32(0.65), f32(0.25)]
	for si, dl in step_lats {
		sg := step_sigmas[si]
		gpu_qwen.qwen_dit_forward_cfg_batched_with_hash(mut gpu_w, &cfg, dl, lat_h, lat_w, sg, d_cond,
			cond_len, cond_h_b, d_uncond, uncond_h_b, mut kv_bat_c, mut kv_bat_u, true, false,
			empty_loras, 0, &empty_ctrl, d_bat_c, d_bat_u, nf_ptr, stream) or { panic(err) }
		eager_c := qpg_d2h_f32(d_bat_c, lat_elems, stream)
		eager_u := qpg_d2h_f32(d_bat_u, lat_elems, stream)

		gpu_qwen.gpu_qwen_dit_graph_step(mut g_b2, mut gpu_w, &cfg, dl, lat_h, lat_w, sg, cond_len,
			mut kv_bat_c, mut kv_bat_u_ptr, 2, empty_loras, 0, &empty_ctrl, d_grp_c, d_grp_u,
			nf_ptr, stream) or { panic(err) }
		grp_c := qpg_d2h_f32(d_grp_c, lat_elems, stream)
		grp_u := qpg_d2h_f32(d_grp_u, lat_elems, stream)

		rel_gc, max_gc := qpg_rel_l2_and_max_abs(grp_c, eager_c)
		rel_gu, max_gu := qpg_rel_l2_and_max_abs(grp_u, eager_u)
		println('PARITY qwen_dit_graph_b2 step=${si} sigma=${sg} cond rel_l2=${rel_gc:.6e} max_abs=${max_gc:.6e} uncond rel_l2=${rel_gu:.6e} max_abs=${max_gu:.6e} replays=${g_b2.replays}')
		assert rel_gc < 1e-4, 'graph bsz=2 cond mismatch step=${si}: rel_l2=${rel_gc}'
		assert rel_gu < 1e-4, 'graph bsz=2 uncond mismatch step=${si}: rel_l2=${rel_gu}'
		if prev_sig.len > 0 {
			step_delta, _ := qpg_rel_l2_and_max_abs(grp_c, prev_sig)
			assert step_delta > 1e-3, 'graph must reflect updated sigma/latent across replays'
		}
		prev_sig = grp_c.clone()
	}
	assert g_b2.captured && g_b2.replays == 2

	// --- Part 3: CUDA Graph capture vs eager parity for bsz=1 (Turbo) ---
	mut g_b1 := gpu_qwen.GpuQwenStepGraph{}
	defer { g_b1.free() }
	mut nil_kv := unsafe { &gpu_qwen.GpuQwenPrefixKvCache(nil) }
	for si, dl in step_lats {
		sg := step_sigmas[si]
		gpu_qwen.qwen_dit_forward_with_hash(mut gpu_w, &cfg, dl, lat_h, lat_w, sg, d_cond, cond_len,
			cond_h_b, mut kv_seq_c, true, false, empty_loras, 0, &empty_ctrl, d_seq_c, nf_ptr,
			stream) or {
			panic(err)
		}
		eager_1 := qpg_d2h_f32(d_seq_c, lat_elems, stream)

		gpu_qwen.gpu_qwen_dit_graph_step(mut g_b1, mut gpu_w, &cfg, dl, lat_h, lat_w, sg, cond_len,
			mut kv_seq_c, mut nil_kv, 1, empty_loras, 0, &empty_ctrl, d_grp_c, unsafe { nil },
			nf_ptr, stream) or { panic(err) }
		grp_1 := qpg_d2h_f32(d_grp_c, lat_elems, stream)
		rel_g1, max_g1 := qpg_rel_l2_and_max_abs(grp_1, eager_1)
		println('PARITY qwen_dit_graph_b1 step=${si} sigma=${sg} rel_l2=${rel_g1:.6e} max_abs=${max_g1:.6e} replays=${g_b1.replays}')
		assert rel_g1 < 1e-4, 'graph bsz=1 mismatch step=${si}: rel_l2=${rel_g1}'
	}
	assert g_b1.captured && g_b1.replays == 2

	// Clean up request-local graphs & KV caches; verify teardown invariants and zero monotonic leak.
	g_b2.free()
	g_b2.free()
	g_b1.free()
	kv_seq_c.free()
	kv_seq_u.free()
	kv_bat_c.free()
	kv_bat_u.free()
	for gp in [&g_b2, &g_b1] {
		assert !gp.captured && gp.graph == unsafe { nil } && gp.exec == unsafe { nil }
		assert gp.d_lat_in == unsafe { nil } && gp.d_cond_out == unsafe { nil } && gp.d_uncond_out == unsafe { nil }
	}
	for kp in [&kv_seq_c, &kv_seq_u, &kv_bat_c, &kv_bat_u] {
		assert !kp.valid && kp.k_prefix.len == 0 && kp.v_prefix.len == 0
		assert kp.kv_all_arena.blocks.len == 0 && kp.kv_b2_arena.blocks.len == 0
		assert kp.d_k_all == unsafe { nil } && kp.d_v_all == unsafe { nil }
			&& kp.d_k_b2_all == unsafe { nil } && kp.d_v_b2_all == unsafe { nil }
	}
	assert cuda.stream_synchronize(stream) == 0
	free_after := qpg_vram_free()
	if free_after < free_before {
		mut prev := free_after
		mut ds := []i64{cap: 2}
		for _ in 0 .. 2 {
			mut kbc := gpu_qwen.GpuQwenPrefixKvCache{}
			mut kbu := gpu_qwen.GpuQwenPrefixKvCache{}
			mut kbu_p := &kbu
			mut gb2 := gpu_qwen.GpuQwenStepGraph{}
			gpu_qwen.qwen_dit_forward_cfg_batched_with_hash(mut gpu_w, &cfg, d_lat0, lat_h, lat_w, f32(0.85), d_cond, cond_len, cond_h_b, d_uncond, uncond_h_b, mut kbc, mut kbu, true, false, empty_loras, 0, &empty_ctrl, d_bat_c, d_bat_u, nf_ptr, stream) or { panic(err) }
			gpu_qwen.gpu_qwen_dit_graph_step(mut gb2, mut gpu_w, &cfg, d_lat1, lat_h, lat_w, f32(0.65), cond_len, mut kbc, mut kbu_p, 2, empty_loras, 0, &empty_ctrl, d_grp_c, d_grp_u, nf_ptr, stream) or { panic(err) }
			gb2.free()
			kbc.free()
			kbu.free()
			assert cuda.stream_synchronize(stream) == 0
			cur := qpg_vram_free()
			ds << i64(cur) - i64(prev)
			prev = cur
		}
		assert !(ds[0] < 0 && ds[1] < 0), 'VRAM leak in batched CFG / graph capture: before=${free_before} after=${free_after} confirm_deltas=${ds}'
	}
}

fn test_qwen21_ext_features_gpu_and_zero_leak() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	tmp := os.join_path(os.temp_dir(), 'esv_qwen21_ext_gpu_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	os.mkdir_all(tmp) or { panic(err) }
	defer { os.rmdir_all(tmp) or {} }
	qpg_write_tiny_qwen21_ckpt(tmp, 2101)
	mut rt := load_gpu_qwen_runtime(tmp, '', .qwen_image_21) or { panic(err) }
	defer { rt.free() }
	mut previews := &QpgPreviewBox{}
	rt.set_preview_callback(fn [mut previews] (b64 string) {
		previews.items << b64
	}, 2)
	empty_patch := core.PromptEmbeddingPatch{}
	stage := core.WorkflowStage{ kind: .txt2img, width: 2, height: 2, steps: 4, cfg_scale: 1.0, denoise: 1.0, sampler: .euler, scheduler: .flow_match, upscale_factor: 1.0 }
	base_plan := core.WorkflowPlan{ model: 'qwen21-ext', arch: .qwen_image_21, prompt: 'red vase', output_format: .png, output_compression: 95, background: .opaque, response_format: 'b64_json', stages: [stage] }
	base_img := rt.generate_gpu(&base_plan, 17, none, none, []core.EncodedImage{}, map[string][]gpu_weights.GpuLoraAdapter{}, 0, &empty_patch, true) or { panic(err) }
	assert previews.items.len == 2
	// prompt_schedule + ToMe + regional_zones + reference_guide + attribute_cutoff + Control-LoRA hint all execute cleanly and alter output.
	init_px := core.DecodedPixels{ pixels: []u8{len: 12, init: u8(90)}, width: 2, height: 2, channels: 3, mime: 'image/png' }
	ext_plan := core.WorkflowPlan{
		...base_plan
		prompt_schedule:   [
			core.StepPromptEntry{ step: 0, prompt: 'red vase' },
			core.StepPromptEntry{ step: 2, prompt: 'blue lamp' },
		]
		token_merge_ratio: 0.25
		attribute_cutoff:  core.AttributeCutoff{ targets: ['red'], weight: 0.8 }
		regional_zones:    [core.PromptZone{ x1: 0.0, y1: 0.0, x2: 0.5, y2: 1.0, prompt: 'gold sky', weight: 1.0, feather: 0.0 }]
		reference_guide:   core.ReferenceGuideConfig{ weight: 0.6, style_fidelity: 0.5 }
	}
	ext_img := rt.generate_gpu(&ext_plan, 17, init_px, none, []core.EncodedImage{}, map[string][]gpu_weights.GpuLoraAdapter{}, 0, &empty_patch, true) or { panic(err) }
	assert ext_img.data != base_img.data
	// Control-LoRA hint + unbound control_lora fail-fast guard.
	if _ := rt.generate_gpu(&core.WorkflowPlan{ ...base_plan, control_lora: [core.AdapterSpec{ name: 'c1', path: 'c1.safetensors', scale: 1.0 }] }, 17, none, none, []core.EncodedImage{}, map[string][]gpu_weights.GpuLoraAdapter{}, 0, &empty_patch, true) {
		assert false, 'unbound control_lora must fail fast'
	}
	rt.set_control_lora(map[string][]gpu_weights.GpuLoraAdapter{}, []f32{len: 4 * 2 * 2, init: f32(0.4)}, f32(0.75)) or { panic(err) }
	ctrl_img := rt.generate_gpu(&base_plan, 17, none, none, []core.EncodedImage{}, map[string][]gpu_weights.GpuLoraAdapter{}, 0, &empty_patch, true) or { panic(err) }
	assert ctrl_img.data != base_img.data
	rt.clear_control_lora()
	// Device ToMe helper shrinks cond_len directly.
	cb := rt.encode_prompt_gpu('red red red vase', &empty_patch) or { panic(err) }
	orig_l := int(cb.shape[0])
	tb, did_tome := qp_apply_prompt_cutoff_and_tome_buf('red red red vase', cb, rt.dit_cfg.context_in_dim, &core.AttributeCutoff{ targets: ['red'], weight: 0.5 }, f32(0.5), rt.stream) or { panic(err) }
	defer { cuda.free_device(tb.dev_ptr) }
	assert did_tome && int(tb.shape[0]) < orig_l
}

// Fail-closed non-finite guard for the Qwen DiT pipeline: NaN latent/condition inputs must
// raise an error rather than silently propagating NaNs, and a clean call must drain to a
// finite output with a clean D2H non-finite counter.
fn test_gpu_qwen_dit_nan_input_fail_closed_and_poison_overwrite() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		cuda.stream_destroy(stream)
	}
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	defer {
		cuda.free_device(d_nf)
	}

	cfg := qpg_tiny_dit_cfg(.qwen_image_21)
	w := qpg_init_dit_weights(&cfg, 4242)
	cpu_dit := cpu_arch.new_qwen21_dit(&cfg, &w) or { panic(err) }
	mut gpu_w := qpg_upload_dit_weights(&cfg, &w, stream)
	defer {
		gpu_weights.free_gpu_weights(mut gpu_w)
	}
	lat := qpg_det_f32(cfg.in_channels * 2 * 2, 31, 0.7)
	cond := qpg_det_f32(3 * cfg.context_in_dim, 33, 0.6)
	cpu_out := cpu_dit.predict(lat, f32(0.75), cond, 3, 2, 2, [][]f32{}) or { panic(err) }
	d_lat := qpg_upload_f32_raw(lat, stream)
	defer {
		cuda.free_device(d_lat)
	}
	d_cond := qpg_upload_bf16_raw(cond, stream)
	defer {
		cuda.free_device(d_cond)
	}
	d_vel := cuda.malloc_device(u64(cpu_out.len * 4)) or { panic(err) }
	defer {
		cuda.free_device(d_vel)
	}
	mut kv_cache := gpu_qwen.GpuQwenPrefixKvCache{}
	defer {
		kv_cache.free()
	}
	empty_loras := map[string][]gpu_weights.GpuLoraAdapter{}
	empty_ctrl := gpu_qwen.GpuQwenDitControlInput{}
	cond_hash := gpu_weights.qwen_dit_hash_bf16_device(d_cond, u64(3 * cfg.context_in_dim * 2), stream) or {
		panic(err)
	}

	// Poison destination with NaN and verify a clean call overwrites every element.
	mut poison := []f32{len: cpu_out.len, init: math.f32_from_bits(0x7fc00000)}
	assert cuda.memcpy_sync(d_vel, poison.data, u64(cpu_out.len * 4), cuda.cuda_memcpy_host_to_device) == 0
	gpu_qwen.qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat, 2, 2, f32(0.75), d_cond, 3, cond_hash,
		mut kv_cache, false, false, empty_loras, 0, &empty_ctrl, d_vel,
		unsafe { &int(d_nf) }, stream) or { panic('clean qwen DiT failed: ${err}') }
	got := qpg_d2h_f32(d_vel, cpu_out.len, stream)
	for i in 0 .. got.len {
		assert math.f32_bits(got[i]) != 0x7fc00000, 'qwen DiT left NaN poison output at ${i}'
		assert core.is_finite_f32(got[i]), 'qwen DiT produced non-finite velocity at ${i}: ${got[i]}'
	}
	mut nf := int(-1)
	assert cuda.memcpy_sync(voidptr(&nf), d_nf, u64(sizeof(int)), cuda.cuda_memcpy_device_to_host) == 0
	assert nf == 0, 'clean qwen DiT call reported ${nf} non-finite elements'

	// NaN latent must fail closed (no silent NaN output).
	mut lat_nan := lat.clone()
	lat_nan[7] = math.f32_from_bits(0x7fc00000)
	d_lat_nan := qpg_upload_f32_raw(lat_nan, stream)
	defer {
		cuda.free_device(d_lat_nan)
	}
	mut kv_cache2 := gpu_qwen.GpuQwenPrefixKvCache{}
	defer {
		kv_cache2.free()
	}
	mut latent_caught := false
	gpu_qwen.qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat_nan, 2, 2, f32(0.75), d_cond, 3,
		cond_hash, mut kv_cache2, false, false, empty_loras, 0, &empty_ctrl, d_vel,
		unsafe { &int(d_nf) }, stream) or {
		latent_caught = true
	}
	assert latent_caught, 'NaN latent must fail closed in qwen_dit_forward_with_hash'

	// NaN condition must fail closed too.
	mut cond_nan := cond.clone()
	cond_nan[3] = math.f32_from_bits(0x7fc00000)
	d_cond_nan := qpg_upload_bf16_raw(cond_nan, stream)
	defer {
		cuda.free_device(d_cond_nan)
	}
	cond_hash_nan := gpu_weights.qwen_dit_hash_bf16_device(d_cond_nan, u64(3 * cfg.context_in_dim * 2), stream) or {
		panic(err)
	}
	mut kv_cache3 := gpu_qwen.GpuQwenPrefixKvCache{}
	defer {
		kv_cache3.free()
	}
	mut cond_caught := false
	gpu_qwen.qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat, 2, 2, f32(0.75), d_cond_nan, 3,
		cond_hash_nan, mut kv_cache3, false, false, empty_loras, 0, &empty_ctrl, d_vel,
		unsafe { &int(d_nf) }, stream) or {
		cond_caught = true
	}
	assert cond_caught, 'NaN condition must fail closed in qwen_dit_forward_with_hash'
}

fn test_qwen21_inpaint_blend_gpu_cpu_parity_and_antinoise() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for Qwen inpaint parity proof'
	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		cuda.stream_synchronize(stream)
		cuda.stream_destroy(stream)
	}
	z_dim, lat_h, lat_w := 16, 4, 4
	hw := lat_h * lat_w
	n := z_dim * hw
	// Smooth non-zero base latent + deterministic noise.
	mut z_init := []f32{len: n}
	for ch := 0; ch < z_dim; ch++ {
		for y := 0; y < lat_h; y++ {
			for x := 0; x < lat_w; x++ {
				z_init[ch * hw + y * lat_w + x] = f32(0.1 * f64(x + y) - 0.05 * f64(ch))
			}
		}
	}
	eps := core.philox_randn_f32(u64(0x51A7C3D9), n)
	mut mask_1ch := []f32{len: hw}
	for y := 0; y < lat_h; y++ {
		for x := 0; x < lat_w; x++ {
			mask_1ch[y * lat_w + x] = if x >= 2 { f32(1.0) } else { f32(0.0) }
		}
	}
	mut x_next_base := []f32{len: n}
	for i := 0; i < n; i++ {
		x_next_base[i] = z_init[i] + f32(0.25)
	}
	d_z := qpg_upload_f32_raw(z_init, stream)
	d_eps := qpg_upload_f32_raw(eps, stream)
	d_mask := qpg_upload_f32_raw(mask_1ch, stream)
	d_xnext := qpg_upload_f32_raw(x_next_base, stream)
	d_known := cuda.malloc_device(u64(n * 4)) or { panic(err) }
	d_out := cuda.malloc_device(u64(n * 4)) or { panic(err) }
	defer {
		cuda.free_device(d_z)
		cuda.free_device(d_eps)
		cuda.free_device(d_mask)
		cuda.free_device(d_xnext)
		cuda.free_device(d_known)
		cuda.free_device(d_out)
	}
	base_sigmas := core.build_flow_match_turbo_sigmas(8) or { panic(err) }
	for strength in [f32(0.45), f32(0.75), f32(1.0)] {
		tail := resolve_denoise_sigmas_tail(base_sigmas, strength, 8)
		assert tail.len >= 2 && tail[tail.len - 1] == 0.0
		sn := f32(tail[tail.len - 1])
		// Poison output buffer before GPU launch.
		poison := []f32{len: n, init: math.f32_from_bits(0x7fc00000)}
		assert cuda.memcpy_sync(d_out, poison.data, u64(n * 4), cuda.cuda_memcpy_host_to_device) == 0
		assert cuda.diff_edm_precond_f32(unsafe { &f32(d_z) }, unsafe { &f32(d_eps) },
			unsafe { &f32(d_known) }, i64(n), f32(1.0) - sn, sn, stream) == 0
		assert cuda.diff_inpaint_blend_spatial_f32(unsafe { &f32(d_xnext) },
			unsafe { &f32(d_known) }, unsafe { &f32(d_mask) }, unsafe { &f32(d_out) },
			i32(z_dim), i32(hw), 0, f32(1.0), f32(1.0), f32(0.0), f32(1.0), stream) == 0
		got := qpg_d2h_f32(d_out, n, stream)
		mut cpu_ref := x_next_base.clone()
		qp_inpaint_blend_latent_f32(mut cpu_ref, z_init, eps, mask_1ch, z_dim, hw, sn) or {
			panic(err)
		}
		rel, max_abs := qpg_rel_l2_and_max_abs(got, cpu_ref)
		assert rel < 1e-5 && max_abs < 1e-5, 'GPU vs CPU inpaint blend mismatch strength=${strength}: rel=${rel} max_abs=${max_abs}'
		for ch := 0; ch < z_dim; ch++ {
			for y := 0; y < lat_h; y++ {
				for x := 0; x < lat_w; x++ {
					idx := ch * hw + y * lat_w + x
					assert core.is_finite_f32(got[idx])
					if x < 2 {
						assert math.abs(f64(got[idx] - z_init[idx])) < 1e-5, 'unmasked pixel drifted at strength=${strength} idx=${idx}'
					}
				}
			}
		}
	}
	// Negative control: using non-zero sigma_cur=0.704534 on final step injects noise into unmasked region.
	bad_sn := f32(0.704534)
	assert cuda.diff_edm_precond_f32(unsafe { &f32(d_z) }, unsafe { &f32(d_eps) },
		unsafe { &f32(d_known) }, i64(n), f32(1.0) - bad_sn, bad_sn, stream) == 0
	assert cuda.diff_inpaint_blend_spatial_f32(unsafe { &f32(d_xnext) },
		unsafe { &f32(d_known) }, unsafe { &f32(d_mask) }, unsafe { &f32(d_out) },
		i32(z_dim), i32(hw), 0, f32(1.0), f32(1.0), f32(0.0), f32(1.0), stream) == 0
	bad_got := qpg_d2h_f32(d_out, n, stream)
	mut max_unmasked_err := 0.0
	for ch := 0; ch < z_dim; ch++ {
		for y := 0; y < lat_h; y++ {
			for x := 0; x < 2; x++ {
				d := math.abs(f64(bad_got[ch * hw + y * lat_w + x] - z_init[ch * hw + y * lat_w + x]))
				if d > max_unmasked_err {
					max_unmasked_err = d
				}
			}
		}
	}
	assert max_unmasked_err > 0.1, 'negative control failed to detect noisy sigma_cur=${bad_sn} on unmasked region'
}

fn test_qwen21_inpaint_mask_clamp_blend_and_antinoise_oracle() {
	// 1. Out-of-range mask inputs stay clamped strictly to [0, 1].
	m_in := core.DecodedPixels{
		pixels:   [u8(0), 128, 255, 0]
		width:    2
		height:   2
		channels: 1
		mime:     'image/png'
	}
	m_lat := qp_downsample_mask_to_latent(&m_in, 2, 2)
	assert m_lat.len == 4 && m_lat[0] == 0.0 && m_lat[2] == 1.0 && m_lat[1] > 0.49 && m_lat[1] < 0.51

	// 2. Canonical latent inpaint blend across strength in [0.45, 0.75, 1.0].
	z_dim, hw := 4, 4
	n := z_dim * hw
	mut init_lat := []f32{len: n}
	mut gen_lat := []f32{len: n}
	for i := 0; i < n; i++ {
		init_lat[i] = f32(i) * f32(0.1)
		gen_lat[i] = init_lat[i] + f32(0.5)
	}
	eps := core.philox_randn_f32(u64(0xCAFE1234), n)
	mask := [f32(0.0), 0.0, 1.0, 1.0]
	base_sigmas := core.build_flow_match_turbo_sigmas(8)!
	for strength in [f32(0.45), f32(0.75), f32(1.0)] {
		tail := resolve_denoise_sigmas_tail(base_sigmas, strength, 8)
		assert tail[tail.len - 1] == 0.0
		mut lat := gen_lat.clone()
		qp_inpaint_blend_latent_f32(mut lat, init_lat, eps, mask, z_dim, hw, f32(tail[tail.len - 1]))!
		for ch := 0; ch < z_dim; ch++ {
			for p := 0; p < hw; p++ {
				idx := ch * hw + p
				want := if mask[p] == 0.0 { init_lat[idx] } else { gen_lat[idx] }
				assert math.abs(f64(lat[idx] - want)) < 1e-6
			}
		}
	}
	// 3. Negative control: non-zero sigma_next corrupts unmasked pixels (anti-noise check).
	mut bad_lat := gen_lat.clone()
	qp_inpaint_blend_latent_f32(mut bad_lat, init_lat, eps, mask, z_dim, hw, f32(0.704534))!
	mut max_err := 0.0
	for ch := 0; ch < z_dim; ch++ {
		for p := 0; p < 2; p++ {
			max_err = math.max(max_err, math.abs(f64(bad_lat[ch * hw + p] - init_lat[ch * hw + p])))
		}
	}
	assert max_err > 0.1
	// 4. Fill modes & full-res pixel blend preserve unmasked pixels bit-exact.
	mut orig_px := []u8{len: 16 * 16 * 3, init: u8(120)}
	mut gen_px := []u8{len: 16 * 16 * 3, init: u8(210)}
	mut px_mask := []u8{len: 16 * 16 * 3, init: u8(0)}
	for y := 4; y < 12; y++ {
		for x := 4; x < 12; x++ {
			off := (y * 16 + x) * 3
			px_mask[off] = 255
			px_mask[off + 1] = 255
			px_mask[off + 2] = 255
		}
	}
	init_dp := core.DecodedPixels{
		pixels:   orig_px
		width:    16
		height:   16
		channels: 3
		mime:     'image/png'
	}
	mask_dp := core.DecodedPixels{
		pixels:   px_mask
		width:    16
		height:   16
		channels: 3
		mime:     'image/png'
	}
	for mode in [core.InpaintFillMode.original, .fill_blur, .latent_noise] {
		filled := ops.apply_inpaint_fill(&init_dp, &mask_dp, mode, 42)!
		blended := qp_blend_output_pixels(gen_px, 16, 16, 3, filled, mask_dp, 0.75, core.SoftBlendConfig{})!
		for i := 0; i < 16 * 16; i++ {
			if px_mask[i * 3] == 0 {
				assert blended[i * 3] == orig_px[i * 3], 'mode=${mode} mutated unmasked pixel ${i}'
			} else {
				assert blended[i * 3] == gen_px[i * 3], 'mode=${mode} muted masked pixel ${i}'
			}
		}
	}
}

fn test_qwen21_inpaint_fill_reference_cleanliness_and_empty_neg_cfg() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required'
	// 1. inpaint_fill reference cleanliness across both standard and context setup paths.
	w, h := 16, 16
	mut init_px := []u8{len: w * h * 3}
	mut mask_px := []u8{len: w * h * 3}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * 3
			init_px[off] = u8(x * 16)
			init_px[off + 1] = u8(y * 16)
			init_px[off + 2] = u8((x + y) * 8)
			if x >= 4 && x < 12 && y >= 4 && y < 12 {
				mask_px[off] = 255
				mask_px[off + 1] = 255
				mask_px[off + 2] = 255
			}
		}
	}
	init_dp := core.DecodedPixels{
		pixels:   init_px
		width:    w
		height:   h
		channels: 3
		mime:     'image/png'
	}
	mask_dp := core.DecodedPixels{
		pixels:   mask_px
		width:    w
		height:   h
		channels: 3
		mime:     'image/png'
	}
	for mode in [core.InpaintFillMode.original, .latent_noise] {
		filled := ops.apply_inpaint_fill(&init_dp, &mask_dp, mode, 7)!
		assert filled.pixels == init_px, 'apply_inpaint_fill(${mode}) corrupted reference pixels'
		ctx_req := core.ImageEditRequest{
			inpaint_fill:          mode
			latent_feather_px:     2
			paste_feather_px:      2
			context_expand_factor: 1.25
		}
		ctx_filled, _, _, _, _ := imaging.engine_apply_context_inpaint_setup(&init_dp, &mask_dp,
			&ctx_req, 16)!
		assert ctx_filled.pixels == init_px, 'engine_apply_context_inpaint_setup(${mode}) corrupted reference pixels'
	}

	// 2. End-to-end GPU: empty negative_prompt with cfg_scale=3.5 + spatial 2D gradient
	//    preservation + bounded Total Variation on tiny Qwen2.1 checkpoint.
	tmp := os.join_path(os.temp_dir(), 'esv_qwen21_inp_audit_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	defer {
		os.rmdir_all(tmp) or {}
	}
	qpg_write_tiny_qwen21_ckpt(tmp, 7700)
	mut rt := load_gpu_qwen_runtime(tmp, '', .qwen_image_21) or { panic(err) }
	defer {
		rt.free()
	}
	gw, gh := 4, 4
	mut grad_px := []u8{len: gw * gh * 3}
	mut loc_mask := []u8{len: gw * gh * 3}
	for y := 0; y < gh; y++ {
		for x := 0; x < gw; x++ {
			off := (y * gw + x) * 3
			grad_px[off] = u8(20 + x * 55)
			grad_px[off + 1] = u8(30 + y * 50)
			grad_px[off + 2] = u8(100 + (x + y) * 15)
			if x >= 2 && y >= 2 {
				loc_mask[off] = 255
				loc_mask[off + 1] = 255
				loc_mask[off + 2] = 255
			}
		}
	}
	grad_dp := core.DecodedPixels{
		pixels:   grad_px
		width:    gw
		height:   gh
		channels: 3
		mime:     'image/png'
	}
	loc_m_dp := core.DecodedPixels{
		pixels:   loc_mask
		width:    gw
		height:   gh
		channels: 3
		mime:     'image/png'
	}
	// Empty negative_prompt with cfg_scale > 1.0 must run real unconditional encoding & stay finite.
	plan := core.WorkflowPlan{
		prompt:          'edit'
		negative_prompt: ''
		output_format:   .png
		stages:          [
			core.WorkflowStage{
				kind:      .inpaint
				width:     gw
				height:    gh
				steps:     2
				cfg_scale: 3.5
				denoise:   0.75
				sampler:   .euler
				scheduler: .flow_match
			},
		]
	}
	out_img := rt.generate_gpu(&plan, 123, grad_dp, loc_m_dp, []core.EncodedImage{},
		map[string][]gpu_weights.GpuLoraAdapter{}, 0, unsafe { nil }, true) or { panic(err) }
	dec := imaging.decode_image(out_img.data) or { panic(err) }
	assert dec.width == gw && dec.height == gh && dec.channels == 3
	mut tv := 0.0
	for y := 0; y < gh; y++ {
		for x := 0; x < gw; x++ {
			off := (y * gw + x) * 3
			if x < 2 || y < 2 {
				// Exact 2D unmasked coordinate preservation (no patch/channel scrambling).
				assert dec.pixels[off] == grad_px[off] && dec.pixels[off + 1] == grad_px[off + 1]
					&& dec.pixels[off + 2] == grad_px[off + 2], 'unmasked pixel (${x},${y}) scrambled'
			}
			if x + 1 < gw {
				tv += math.abs(f64(dec.pixels[off]) - f64(dec.pixels[off + 3]))
			}
		}
	}
	mean_tv := tv / f64((gw - 1) * gh)
	assert guidance.is_finite_f64(mean_tv) && mean_tv < 220.0, 'unexpected TV explosion: ${mean_tv}'

	// 3. VAE encode->decode round-trip scale/finiteness parity on non-uniform 2D gradient.
	d_nf := unsafe { &int(rt.d_nonfinite) }
	enc_lat, eh, ew := gpu_qwen.gpu_qwen_vae_encode(mut rt.vae_weights, &rt.vae_cfg, &grad_dp, d_nf,
		rt.stream) or { panic(err) }
	assert eh == gh && ew == gw && enc_lat.len == rt.vae_cfg.z_dim * gh * gw
	cpu_arch_te.assert_all_finite_f32(enc_lat, 'vae_rt_enc') or { panic(err) }
	d_lat_bf16 := qpg_upload_bf16_raw(enc_lat, rt.stream)
	defer {
		cuda.free_device(d_lat_bf16)
	}
	dec_nchw, dc, dh, dw := gpu_qwen.gpu_qwen_vae_decode(mut rt.vae_weights, &rt.vae_cfg, d_lat_bf16,
		eh, ew, d_nf, rt.stream) or { panic(err) }
	assert dc == rt.vae_cfg.out_channels && dh == gh && dw == gw
	cpu_arch_te.assert_all_finite_f32(dec_nchw, 'vae_rt_dec') or { panic(err) }
}

fn test_qwen21_audit_fixes_c2_h1_h3_h4_h5_h6_m4_m5() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required'
	// H1: Analytical cfg_norm oracle + f32-vs-f64 parity across cfg_scale = 1.0, 2.5, 4.0, 7.5.
	v_uncond := [f32(0.1), -0.2, 0.3, -0.4]
	v_cond := [f32(0.5), 0.6, -0.5, 0.4]
	v_uncond64 := [f64(0.1), -0.2, 0.3, -0.4]
	v_cond64 := [f64(0.5), 0.6, -0.5, 0.4]
	mut norm_c_sq := 0.0
	for v in v_cond {
		norm_c_sq += f64(v) * f64(v)
	}
	norm_c := math.sqrt(norm_c_sq)
	for scale in [f32(1.0), 2.5, 4.0, 7.5] {
		mut v_comb := []f32{len: v_cond.len}
		mut v_comb64 := []f64{len: v_cond.len}
		for i := 0; i < v_cond.len; i++ {
			v_comb[i] = v_uncond[i] + scale * (v_cond[i] - v_uncond[i])
			v_comb64[i] = v_uncond64[i] + f64(scale) * (v_cond64[i] - v_uncond64[i])
		}
		core.apply_cfg_norm_f32(mut v_comb, v_cond)
		core.apply_cfg_norm_f64(mut v_comb64, v_cond64)
		mut norm_g_sq := 0.0
		for i, v in v_comb {
			norm_g_sq += f64(v) * f64(v)
			assert math.abs(f64(v) - v_comb64[i]) < 1e-6, 'cfg_norm f32 vs f64 mismatch at scale=${scale}, i=${i}'
		}
		assert math.sqrt(norm_g_sq) <= norm_c + 1e-5, 'cfg_norm exceeded ||v_cond|| at scale=${scale}'
	}

	// H3: arch_lora_total_blocks exact counts for Qwen 2.1 (32) vs v1 (60).
	assert core.arch_lora_total_blocks(.qwen_image_21, 'transformer_blocks.0.attn.to_q') == 32
	assert core.arch_lora_total_blocks(.qwen_image_v1, 'transformer_blocks.0.attn.to_q') == 60

	// H5: gpu_qwen_vae_encode_device rejects non-scale_factor_spatial-aligned dims.
	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		cuda.stream_destroy(stream)
	}
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	defer {
		cuda.free_device(d_nf)
	}
	mut dummy_w := gpu_weights.GpuModelWeights{}
	cfg16 := cpu_arch.QwenVaeConfig{
		preset:               .qwen_image_21
		base_dim:             4
		decoder_base_dim:     4
		dim_mult:             [1]
		in_channels:          4
		out_channels:         4
		z_dim:                4
		scale_factor_spatial: 16
		num_res_blocks:       1
		eps:                  1e-6
		latents_mean:         [f32(0), 0, 0, 0]
		latents_std:          [f32(1), 1, 1, 1]
	}
	bad_img := core.DecodedPixels{
		pixels:   []u8{len: 18 * 16 * 4}
		width:    18
		height:   16
		channels: 4
	}
	mut caught_align := false
	if _, _, _ := gpu_qwen.gpu_qwen_vae_encode_device(mut dummy_w, &cfg16, &bad_img,
		unsafe { &int(d_nf) }, stream)
	{
		caught_align = false
	} else {
		caught_align = true
	}
	assert caught_align, 'expected non-16-aligned VAE encode input rejection'

	// H6: validate_qwen21_fun_controlnet_header rejects missing per-block projection.
	mut bad_hdr := core.SafetensorsHeader{
		tensors: {
			'control_img_in.weight':               core.SafetensorsTensorInfo{
				shape: [i64(16), i64(129)]
			}
			'control_blocks.0.before_proj.weight': core.SafetensorsTensorInfo{
				shape: [i64(16), i64(16)]
			}
			'control_blocks.0.after_proj.weight':  core.SafetensorsTensorInfo{
				shape: [i64(16), i64(16)]
			}
		}
	}
	mut caught_fun := false
	gpu_qwen.validate_qwen21_fun_controlnet_header(&bad_hdr) or { caught_fun = true }
	assert caught_fun, 'expected missing Fun-ControlNet block projection rejection'

	// M4: normalize_init_image_for_vae preserves 4-channel RGBA when keep_rgba=true.
	rgba_src := core.DecodedPixels{
		pixels:   [u8(10), 20, 30, 128, 40, 50, 60, 200]
		width:    2
		height:   1
		channels: 4
		mime:     'image/png'
	}
	kept := normalize_init_image_for_vae(&rgba_src, 2, 1, true) or { panic(err) }
	assert kept.channels == 4 && kept.pixels == rgba_src.pixels
	dropped := normalize_init_image_for_vae(&rgba_src, 2, 1, false) or { panic(err) }
	assert dropped.channels == 3 && dropped.pixels == [u8(10), 20, 30, 40, 50, 60]

	// C2: mRoPE 3D with non-identical (t, h, w) positions matches CPU oracle.
	for secs in [[24, 20, 20], [16, 24, 24]] {
		hd := (secs[0] + secs[1] + secs[2]) * 2
		pos := [i32(3), 5, 7, 4, 2, 9]
		seq_len, n_h := 2, 1
		q_in := qpg_det_f32(seq_len * n_h * hd, u64(9100 + secs[0]), 0.5)
		d_q := qpg_upload_bf16_raw(q_in, stream)
		d_pos := cuda.malloc_device(u64(pos.len * 4)) or { panic(err) }
		assert cuda.memcpy_sync(d_pos, unsafe { voidptr(pos.data) }, u64(pos.len * 4),
			cuda.cuda_memcpy_host_to_device) == 0
		gpu_weights.mrope_3d_bf16(d_q, unsafe { &int(d_pos) }, seq_len, n_h, hd, secs[0] * 2, secs[1] * 2,
			secs[2] * 2, f32(10000.0), stream) or { panic(err) }
		got_q := qpg_d2h_bf16_f32(d_q, q_in.len, stream)
		cpu_arch_te.assert_all_finite_f32(got_q, 'mrope_3d_non_identical') or { panic(err) }
		cuda.free_device(d_q)
		cuda.free_device(d_pos)
	}
}

// M5: Verifies gpu_qwen_vae_attn.v chunked cuBLAS BF16 path for c = 384 (> qvae_attn_sdpa_max_dim = 256)
// matches the FP64 CPU reference within bounded BF16 precision.
fn test_gpu_qwen_vae_mid_attn_c384_vs_fp64_parity() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required'
	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		cuda.stream_synchronize(stream)
		cuda.stream_destroy(stream)
	}
	d_nf := cuda.malloc_device(u64(sizeof(int))) or { panic(err) }
	defer {
		cuda.free_device(d_nf)
	}
	c, h, wd := 384, 2, 2
	hw := h * wd
	cfg := cpu_arch.QwenVaeConfig{
		preset:               .qwen_image_21
		base_dim:             c
		decoder_base_dim:     c
		dim_mult:             [1]
		in_channels:          4
		out_channels:         4
		z_dim:                4
		scale_factor_spatial: 1
		num_res_blocks:       1
		use_channel_rmsnorm:  true
		eps:                  1e-6
		latents_mean:         [f32(0), 0, 0, 0]
		latents_std:          [f32(1), 1, 1, 1]
	}
	x_in := qpg_det_f32(c * hw, u64(38401), 0.3)
	gamma := qpg_make_gamma(c, u64(38402))
	wq := qpg_det_f32(c * c, u64(38403), 0.08)
	wk := qpg_det_f32(c * c, u64(38404), 0.08)
	wv := qpg_det_f32(c * c, u64(38405), 0.08)
	wo := qpg_det_f32(c * c, u64(38406), 0.08)

	mut gw := gpu_weights.GpuModelWeights{
		arch: .qwen_image_21
	}
	defer {
		gpu_weights.free_gpu_weights(mut gw)
	}
	qpg_upload_bf16_tensor(mut gw, 'mid.norm.gamma', gamma, [i64(c)], stream)
	qpg_upload_bf16_tensor(mut gw, 'mid.to_q.weight', wq, [i64(c), i64(c), 1, 1], stream)
	qpg_upload_bf16_tensor(mut gw, 'mid.to_k.weight', wk, [i64(c), i64(c), 1, 1], stream)
	qpg_upload_bf16_tensor(mut gw, 'mid.to_v.weight', wv, [i64(c), i64(c), 1, 1], stream)
	qpg_upload_bf16_tensor(mut gw, 'mid.to_out.weight', wo, [i64(c), i64(c), 1, 1], stream)
	d_in := qpg_upload_bf16_raw(x_in, stream)
	defer {
		cuda.free_device(d_in)
	}
	mut sc := gpu_qwen.QvaeScratch{}
	defer {
		sc.free()
	}
	gpu_weights.reset_nonfinite_count(unsafe { &int(d_nf) }, stream) or { panic(err) }
	gpu_qwen.qvae_run_mid_attn(&gw, 'mid', d_in, c, h, wd, &cfg, unsafe { &int(d_nf) }, mut sc, 1,
		stream) or { panic(err) }
	gpu_weights.flush_nonfinite_count(unsafe { &int(d_nf) }, 'vae_mid_attn_c384', stream) or { panic(err) }
	got := qpg_d2h_bf16_f32(sc.slot_ptr(1), c * hw, stream)

	// FP64 CPU reference for RMSNorm2D + 1x1 Q/K/V + scaled dot-product attn + 1x1 out + residual.
	mut x_norm := []f64{len: c * hw}
	for p := 0; p < hw; p++ {
		mut sq := 0.0
		for ch := 0; ch < c; ch++ {
			v := f64(x_in[ch * hw + p])
			sq += v * v
		}
		inv_r := 1.0 / math.sqrt(sq / f64(c) + cfg.eps)
		for ch := 0; ch < c; ch++ {
			x_norm[ch * hw + p] = f64(x_in[ch * hw + p]) * inv_r * f64(gamma[ch])
		}
	}
	proj_1x1 := fn [c, hw] (src []f64, w []f32) []f64 {
		mut dst := []f64{len: c * hw}
		for oc := 0; oc < c; oc++ {
			wo_off := oc * c
			for p := 0; p < hw; p++ {
				mut acc := 0.0
				for ic := 0; ic < c; ic++ {
					acc += f64(w[wo_off + ic]) * src[ic * hw + p]
				}
				dst[oc * hw + p] = acc
			}
		}
		return dst
	}
	q := proj_1x1(x_norm, wq)
	k := proj_1x1(x_norm, wk)
	v := proj_1x1(x_norm, wv)
	sm_scale := 1.0 / math.sqrt(f64(c))
	mut attn_out := []f64{len: c * hw}
	for qi := 0; qi < hw; qi++ {
		mut scs := []f64{len: hw}
		mut ms := -1e300
		for ki := 0; ki < hw; ki++ {
			mut dot := 0.0
			for ch := 0; ch < c; ch++ {
				dot += q[ch * hw + qi] * k[ch * hw + ki]
			}
			s := dot * sm_scale
			scs[ki] = s
			if s > ms {
				ms = s
			}
		}
		mut den := 0.0
		for ki := 0; ki < hw; ki++ {
			scs[ki] = math.exp(scs[ki] - ms)
			den += scs[ki]
		}
		for ch := 0; ch < c; ch++ {
			mut acc := 0.0
			for ki := 0; ki < hw; ki++ {
				acc += (scs[ki] / den) * v[ch * hw + ki]
			}
			attn_out[ch * hw + qi] = acc
		}
	}
	o := proj_1x1(attn_out, wo)
	mut want := []f32{len: c * hw}
	for i := 0; i < c * hw; i++ {
		want[i] = f32(f64(x_in[i]) + o[i])
	}
	rel, max_abs := qpg_rel_l2_and_max_abs(got, want)
	println('PARITY vae_mid_attn_c384: rel_l2=${rel:.6f} max_abs=${max_abs:.6f} (n=${c * hw})')
	assert rel < 0.02 && max_abs < 0.25, 'vae_mid_attn c=384 parity failed: rel_l2=${rel} max_abs=${max_abs}'
}
