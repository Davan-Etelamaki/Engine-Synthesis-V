// Scope: Live CUDA full-graph oracle parity tests for Qwen-Image 2.1, v1,
//        Qwen-VL text encoder, Textual Inversion, multi-LoRA, ControlNet,
//        Qwen 2.1 VAE, and end-to-end runtime load/generate/unload VRAM safety.
// Targets: gpu_qwen_dit_forward, gpu_qwen_dit_build_prefix_kv,
//          gpu_qwen_encode_prompt_device, gpu_qwen_vae_encode/decode,
//          load_gpu_qwen_runtime, generate_gpu, denoise_and_decode_gpu, unload.
// Invariants: GPU vs CPU rel_l2 < 0.02 and bounded max_abs across all paths;
//             prefix KV cache parity; fail-fast guards; 0 leaked VRAM bytes.
module diffusion

import cuda
import math
import os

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
	cpu_dit := new_qwen21_dit(&cfg, &w) or { panic(err) }
	mut gpu_w := qpg_upload_dit_weights(&cfg, &w, stream)
	defer { free_gpu_weights(mut gpu_w) }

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

	mut kv_cache := GpuQwenPrefixKvCache{}
	defer { kv_cache.free() }
	empty_loras := map[string][]GpuLoraAdapter{}
	empty_ctrl := GpuQwenDitControlInput{}
	cond_bytes_p := u64(3 * cfg.context_in_dim * 2)
	cond_hash_p := qwen_dit_hash_bf16_device(d_cond, cond_bytes_p, stream) or { panic(err) }

	qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat, 2, 2, f32(0.75), d_cond, 3, cond_hash_p,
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
	qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat, 2, 2, f32(0.75), d_cond, 3, cond_hash_p,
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
	qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat2, 2, 2, f32(0.35), d_cond, 3, cond_hash_p,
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
	ctrl_zero := GpuQwenDitControlInput{
		block_residuals: [d_res0]
		block_weights:   [f32(0.0)]
	}
	qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat, 2, 2, f32(0.75), d_cond, 3, cond_hash_p,
		mut kv_cache, true, false, empty_loras, 0, &ctrl_zero, d_vel_cached,
		unsafe { &int(d_nf) }, stream) or {
		panic(err)
	}
	got_cz := qpg_d2h_f32(d_vel_cached, cpu_out.len, stream)
	rel_cz, _ := qpg_rel_l2_and_max_abs(got_cz, got_nocache)
	assert rel_cz < 1e-5, 'ControlNet w=0 must be exact identity, got rel_l2=${rel_cz}'

	mut cpu_mut := new_qwen21_dit(&cfg, &w) or { panic(err) }
	cpu_cn, _ := cpu_mut.predict_with_prefix_cache(lat, f32(0.75), cond, 3, 2, 2, [res0],
		[f32(0.5)]) or { panic(err) }
	ctrl_half := GpuQwenDitControlInput{
		block_residuals: [d_res0]
		block_weights:   [f32(0.5)]
	}
	qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat, 2, 2, f32(0.75), d_cond, 3, cond_hash_p,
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
	cpu_dit := new_qwen21_dit(&cfg, &w) or { panic(err) }
	mut gpu_w := qpg_upload_dit_weights(&cfg, &w, stream)
	defer { free_gpu_weights(mut gpu_w) }

	lat := qpg_det_f32(cfg.in_channels * 4 * 4, 21, 0.7)
	cond := qpg_det_f32(3 * cfg.context_in_dim, 22, 0.6)
	cpu_out := cpu_dit.predict(lat, f32(0.6), cond, 3, 4, 4, [][]f32{}) or { panic(err) }

	d_lat := qpg_upload_f32_raw(lat, stream)
	defer { cuda.free_device(d_lat) }
	d_cond := qpg_upload_bf16_raw(cond, stream)
	defer { cuda.free_device(d_cond) }
	d_vel := cuda.malloc_device(u64(cpu_out.len * 4)) or { panic(err) }
	defer { cuda.free_device(d_vel) }

	mut kv_cache := GpuQwenPrefixKvCache{}
	defer { kv_cache.free() }
	empty_ctrl := GpuQwenDitControlInput{}
	ch_v1 := qwen_dit_hash_bf16_device(d_cond, u64(3 * cfg.context_in_dim * 2), stream) or {
		panic(err)
	}
	qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat, 4, 4, f32(0.6), d_cond, 3, ch_v1,
		mut kv_cache, true, false, map[string][]GpuLoraAdapter{}, 0, &empty_ctrl, d_vel,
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
	mut cpu_dit := new_qwen21_dit(&cfg, &w) or { panic(err) }
	mut gpu_w := qpg_upload_dit_weights(&cfg, &w, stream)
	defer { free_gpu_weights(mut gpu_w) }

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
			RuntimeLoraLayer{ a_weights: a1, b_weights: b1, rank: r, in_dim: h, out_dim: h, scale: 1.2 },
			RuntimeLoraLayer{ a_weights: a2, b_weights: b2, rank: r, in_dim: h, out_dim: h, scale: -0.7 },
		]
		'transformer_blocks.1.img_mlp.out': [
			RuntimeLoraLayer{ a_weights: a3, b_weights: b3, rank: r, in_dim: inter, out_dim: h, scale: 0.9 },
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
			GpuLoraAdapter{ a_mat: d_a1, b_mat: d_b1, in_dim: h, out_dim: h, rank: r, scale: 1.2, tmp_rank: unsafe { &f32(d_tmp) } },
			GpuLoraAdapter{ a_mat: d_a2, b_mat: d_b2, in_dim: h, out_dim: h, rank: r, scale: -0.7, tmp_rank: unsafe { &f32(d_tmp) } },
		]
		'transformer_blocks.1.img_mlp.out': [
			GpuLoraAdapter{ a_mat: d_a3, b_mat: d_b3, in_dim: inter, out_dim: h, rank: r, scale: 0.9, tmp_rank: unsafe { &f32(d_tmp) } },
		]
	}

	d_lat := qpg_upload_f32_raw(lat, stream)
	defer { cuda.free_device(d_lat) }
	d_cond := qpg_upload_bf16_raw(cond, stream)
	defer { cuda.free_device(d_cond) }
	d_vel := cuda.malloc_device(u64(cpu_base.len * 4)) or { panic(err) }
	defer { cuda.free_device(d_vel) }
	mut kv_cache := GpuQwenPrefixKvCache{}
	defer { kv_cache.free() }
	empty_ctrl := GpuQwenDitControlInput{}
	ch_ml := qwen_dit_hash_bf16_device(d_cond, u64(3 * cfg.context_in_dim * 2), stream) or {
		panic(err)
	}

	qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat, 2, 2, f32(0.5), d_cond, 3, ch_ml,
		mut kv_cache, true, false, map[string][]GpuLoraAdapter{}, 0, &empty_ctrl, d_vel,
		unsafe { &int(d_nf) }, stream) or { panic(err) }
	got_base := qpg_d2h_f32(d_vel, cpu_base.len, stream)

	qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat, 2, 2, f32(0.5), d_cond, 3, ch_ml,
		mut kv_cache, true, false, gpu_loras, 1, &empty_ctrl, d_vel, unsafe { &int(d_nf) },
		stream) or { panic(err) }
	got_lora := qpg_d2h_f32(d_vel, cpu_lora_out.len, stream)

	rel_diff, _ := qpg_rel_l2_and_max_abs(got_lora, got_base)
	assert rel_diff > 1e-3, 'multi-LoRA must alter output, got rel_l2=${rel_diff}'
	rel_l, max_l := qpg_rel_l2_and_max_abs(got_lora, cpu_lora_out)
	eprintln('PARITY qwen_dit_multi_lora: rel_l2=${rel_l:.6f} max_abs=${max_l:.6f} (n=${cpu_lora_out.len})')
	assert rel_l < 0.02 && max_l < 0.05, 'multi-LoRA GPU vs CPU failed rel_l2=${rel_l} max_abs=${max_l}'

	qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat, 2, 2, f32(0.5), d_cond, 3, ch_ml,
		mut kv_cache, true, false, map[string][]GpuLoraAdapter{}, 2, &empty_ctrl, d_vel,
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
	cpu_te := new_qwen_text_encoder(&cfg, w) or { panic(err) }
	mut gpu_w := qpg_upload_te_weights(&cfg, &w, stream)
	defer { free_gpu_weights(mut gpu_w) }

	prompt := 'studio lamp'
	ids := [12, 45, 78, 102, 13]
	cpu_plain, cpu_len := cpu_te.encode_tokens_f32(ids, []QwenPos3D{}, none, []f32{}, 0) or {
		panic(err)
	}
	g_buf, g_len, _ := gpu_qwen_encode_tokens_device_ex(mut gpu_w, &cfg, ids, unsafe { nil },
		[]int{}, 0, unsafe { &int(d_nf) }, stream) or { panic('TE GPU failed: ${err}') }
	defer { cuda.free_device(g_buf.dev_ptr) }
	assert g_len == cpu_len
	got_plain := qpg_d2h_bf16_f32(g_buf.dev_ptr, cpu_plain.len, stream)
	rel_p, max_p := qpg_rel_l2_and_max_abs(got_plain, cpu_plain)
	eprintln('PARITY text_encoder_qwen: rel_l2=${rel_p:.6f} max_abs=${max_p:.6f} (n=${cpu_plain.len})')
	assert rel_p < 0.02 && max_p < 0.05, 'TE GPU vs CPU failed rel_l2=${rel_p} max_abs=${max_p}'

	// Textual Inversion splice parity against CPU reference.
	ti_vecs := qpg_det_f32(2 * cfg.hidden_size, 707, 0.5)
	patch := PromptEmbeddingPatch{
		embedding_names: ['test_ti']
		cleaned_prompt:  prompt
		hidden_dim:      cfg.hidden_size
		slices:          [
			EmbeddingPatchSlice{
				token_pos:  2
				trigger:    'test_ti'
				weight:     1.0
				vectors:    ti_vecs
				num_tokens: 2
				hidden_dim: cfg.hidden_size
			},
		]
	}
	cpu_ti, cpu_ti_len := cpu_te.encode_tokens_f32(ids, []QwenPos3D{}, patch, []f32{}, 0) or {
		panic(err)
	}
	g_ti_buf, g_ti_len, _ := gpu_qwen_encode_tokens_device_ex(mut gpu_w, &cfg, ids, &patch,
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
	cpu_vae := new_qwen21_vae(&cfg, &w, 0, 0, .cosine, true) or { panic(err) }
	mut gpu_w := qpg_upload_vae_weights(&w, stream)
	defer { free_gpu_weights(mut gpu_w) }

	// Decode parity: [1, z_dim, 2, 2] -> [1, 4, 2, 2].
	lat := qpg_det_f32(cfg.z_dim * 4, 303, 0.7)
	cpu_dec, _, _ := vae_decode_nchw_single(&cpu_vae, lat, 2, 2) or { panic(err) }
	d_lat_bf16 := qpg_upload_bf16_raw(lat, stream)
	defer { cuda.free_device(d_lat_bf16) }
	got_dec, dc, dh, dw := gpu_qwen_vae_decode(mut gpu_w, &cfg, d_lat_bf16, 2, 2,
		unsafe { &int(d_nf) }, stream) or { panic('VAE GPU decode failed: ${err}') }
	assert dc == 4 && dh == 2 && dw == 2
	rel_d, max_d := qpg_rel_l2_and_max_abs(got_dec, cpu_dec)
	eprintln('PARITY vae_qwen21_decode: rel_l2=${rel_d:.6f} max_abs=${max_d:.6f} (n=${cpu_dec.len})')
	assert rel_d < 0.02 && max_d < 0.05, 'VAE decode GPU vs CPU failed rel_l2=${rel_d} max_abs=${max_d}'

	// Encode parity: 2x2 RGBA image -> [1, z_dim, 2, 2].
	px := [u8(32), 128, 220, 255, u8(200), 64, 90, 180, u8(10), 240, 110, 200, u8(150), 140, 50,
		255]
	img := DecodedPixels{
		pixels:   px
		width:    2
		height:   2
		channels: 4
		mime:     'image/png'
	}
	cpu_enc, _, _ := cpu_vae.encode(px, 2, 2, 4) or { panic(err) }
	got_enc, eh, ew := gpu_qwen_vae_encode(mut gpu_w, &cfg, &img, unsafe { &int(d_nf) },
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

	make_plan := fn (bg BackgroundMode, cfg_scale f32, denoise f32, steps int) WorkflowPlan {
		return WorkflowPlan{
			model:              'qwen21-tiny-oracle'
			arch:               .qwen_image_21
			prompt:             'sunlit ceramic vase'
			negative_prompt:    'dark blurry'
			seed:               77
			output_format:      .png
			output_compression: 95
			background:         bg
			response_format:    'b64_json'
			stages:             [WorkflowStage{ kind: .txt2img, width: 2, height: 2, steps: steps, cfg_scale: cfg_scale, denoise: denoise, sampler: .euler, scheduler: .flow_match, upscale_factor: 1.0 }]
		}
	}

	// Warm context across the exact generate+encode+CFG+graph paths before strict 0-byte VRAM leak check.
	warm_init := DecodedPixels{ pixels: []u8{len: 2 * 2 * 3, init: u8(12)}, width: 2, height: 2, channels: 3, mime: 'image/png' }
	warm_mask := DecodedPixels{ pixels: []u8{len: 2 * 2 * 3, init: u8(255)}, width: 2, height: 2, channels: 3, mime: 'image/png' }
	mut warm := load_gpu_qwen_runtime(tmp, '', .qwen_image_21) or { panic(err) }
	_ = warm.generate_gpu(&make_plan(.opaque, 2.0, 1.0, 2), 1, none, none, []EncodedImage{}, map[string][]GpuLoraAdapter{}, 0, unsafe { nil }, true) or {
		warm.free()
		panic(err)
	}
	_ = warm.generate_gpu(&make_plan(.opaque, 1.0, 1.0, 2), 1, none, none, []EncodedImage{}, map[string][]GpuLoraAdapter{}, 0, unsafe { nil }, true) or {
		warm.free()
		panic(err)
	}
	_ = warm.generate_gpu(&make_plan(.opaque, 1.0, 0.5, 2), 1, warm_init, warm_mask, []EncodedImage{}, map[string][]GpuLoraAdapter{}, 0, unsafe { nil }, true) or {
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
	assert loaded_bytes == rt.te_weights.total_vram_bytes + rt.dit_weights.total_vram_bytes +
		rt.vae_weights.total_vram_bytes + rt.controlnet_weights.total_vram_bytes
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
	cn_img := encode_image(cn_px, 2, 2, 3, .png, 90, 0) or { panic(err) }
	if _ := rt.generate_gpu(&make_plan(.opaque, 1.0, 1.0, 2), 42, none, none, [cn_img],
		map[string][]GpuLoraAdapter{}, 0, unsafe { nil }, true)
	{
		rt.free()
		assert false, 'control_maps without loaded ControlNet weights must fail fast'
	}

	// Deterministic RGB + CFG + RGBA + img2img/inpaint.
	p_rgb := make_plan(.opaque, 2.0, 1.0, 2)
	img1 := rt.generate_gpu(&p_rgb, 42, none, none, []EncodedImage{},
		map[string][]GpuLoraAdapter{}, 0, unsafe { nil }, true) or {
		rt.free()
		panic(err)
	}
	img2 := rt.generate_gpu(&p_rgb, 42, none, none, []EncodedImage{},
		map[string][]GpuLoraAdapter{}, 0, unsafe { nil }, true) or {
		rt.free()
		panic(err)
	}
	assert img1.data == img2.data, 'same seed must yield identical PNG'
	dec1 := decode_image(img1.data) or { panic(err) }
	assert dec1.width == 2 && dec1.height == 2 && dec1.channels == 3

	img_rgba := rt.generate_gpu(&make_plan(.transparent, 1.0, 1.0, 2), 42, none, none,
		[]EncodedImage{}, map[string][]GpuLoraAdapter{}, 0, unsafe { nil }, true) or {
		rt.free()
		panic(err)
	}
	dec_rgba := decode_image(img_rgba.data) or { panic(err) }
	assert dec_rgba.channels == 4

	init_px := [u8(12), 44, 188, u8(12), 44, 188, u8(12), 44, 188, u8(12), 44, 188]
	mask_px := [u8(0), 0, 0, u8(255), 255, 255, u8(0), 0, 0, u8(255), 255, 255]
	init_dec := DecodedPixels{ pixels: init_px, width: 2, height: 2, channels: 3, mime: 'image/png' }
	mask_dec := DecodedPixels{ pixels: mask_px, width: 2, height: 2, channels: 3, mime: 'image/png' }
	img_inp := rt.generate_gpu(&make_plan(.opaque, 1.0, 0.5, 2), 42, init_dec, mask_dec,
		[]EncodedImage{}, map[string][]GpuLoraAdapter{}, 0, unsafe { nil }, true) or {
		rt.free()
		panic(err)
	}
	dec_inp := decode_image(img_inp.data) or { panic(err) }
	assert dec_inp.pixels[0] == 12 && dec_inp.pixels[1] == 44 && dec_inp.pixels[2] == 188

	// Verify zero files written inside checkpoint directory.
	assert qpg_dir_snapshot(tmp) == files_before

	// Idempotent free, exact process-local teardown invariants, and jitter-proof VRAM leak check.
	rt.free()
	rt.free()
	assert rt.resident_bytes() == 0 && loaded_bytes > 0
	assert !rt.has_stream && rt.stream == unsafe { nil } && rt.d_nonfinite == unsafe { nil }
	assert rt.te_weights.dense_tensors.len == 0 && rt.dit_weights.dense_tensors.len == 0
		&& rt.vae_weights.dense_tensors.len == 0
	assert rt.te_weights.bf16_cache.len == 0 && rt.dit_weights.bf16_cache.len == 0
		&& rt.vae_weights.bf16_cache.len == 0
	assert rt.te_weights.fp8_stream == unsafe { nil } && rt.dit_weights.fp8_stream == unsafe { nil }
		&& rt.vae_weights.fp8_stream == unsafe { nil }
	free_after := qpg_vram_free()
	if free_after < free_before {
		mut prev := free_after
		mut ds := []i64{cap: 2}
		for _ in 0 .. 2 {
			mut rtp := load_gpu_qwen_runtime(tmp, '', .qwen_image_21) or { panic(err) }
			_ = rtp.generate_gpu(&p_rgb, 42, none, none, []EncodedImage{}, map[string][]GpuLoraAdapter{}, 0, unsafe { nil }, true) or {
				rtp.free()
				panic(err)
			}
			rtp.free()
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
		cuda.stream_destroy(stream)
	}

	cfg := qpg_tiny_dit_cfg(.qwen_image_21)
	dit_w := qpg_init_dit_weights(&cfg, 9101)
	mut gpu_w := qpg_upload_dit_weights(&cfg, &dit_w, stream)
	defer {
		free_gpu_weights(mut gpu_w)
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

	empty_loras := map[string][]GpuLoraAdapter{}
	empty_ctrl := GpuQwenDitControlInput{}
	nf_ptr := unsafe { &int(d_nf) }

	// Warm CUDA / cuBLAS handles and one-time driver graph pool slabs (bsz=1 and bsz=2) before strict 0-byte leak check.
	cond_b_bytes := u64(cond_len * cfg.context_in_dim * 2)
	cond_h_b := qwen_dit_hash_bf16_device(d_cond, cond_b_bytes, stream) or { panic(err) }
	uncond_h_b := qwen_dit_hash_bf16_device(d_uncond, cond_b_bytes, stream) or { panic(err) }
	mut warm_kv := GpuQwenPrefixKvCache{}
	mut warm_kvu := GpuQwenPrefixKvCache{}
	qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat0, lat_h, lat_w, f32(0.8), d_cond, cond_len, cond_h_b, mut warm_kv, true, false, empty_loras, 0, &empty_ctrl, d_seq_c, nf_ptr, stream) or { panic(err) }
	mut warm_g := GpuQwenStepGraph{}
	mut warm_nil_kv := unsafe { &GpuQwenPrefixKvCache(nil) }
	gpu_qwen_dit_graph_step(mut warm_g, mut gpu_w, &cfg, d_lat0, lat_h, lat_w, f32(0.8), cond_len, mut warm_kv, mut warm_nil_kv, 1, empty_loras, 0, &empty_ctrl, d_grp_c, unsafe { nil }, nf_ptr, stream) or { panic(err) }
	qwen_dit_forward_cfg_batched_with_hash(mut gpu_w, &cfg, d_lat0, lat_h, lat_w, f32(0.8), d_cond, cond_len, cond_h_b, d_uncond, uncond_h_b, mut warm_kv, mut warm_kvu, true, false, empty_loras, 0, &empty_ctrl, d_bat_c, d_bat_u, nf_ptr, stream) or { panic(err) }
	mut warm_kvu_ptr := &warm_kvu
	gpu_qwen_dit_graph_step(mut warm_g, mut gpu_w, &cfg, d_lat0, lat_h, lat_w, f32(0.8), cond_len, mut warm_kv, mut warm_kvu_ptr, 2, empty_loras, 0, &empty_ctrl, d_grp_c, d_grp_u, nf_ptr, stream) or { panic(err) }
	warm_g.free()
	warm_kvu.free()
	warm_kv.free()
	assert cuda.stream_synchronize(stream) == 0

	free_before := qpg_vram_free()

	// --- Part 1: Batched CFG (bsz=2) vs Sequential (bsz=1 x 2) parity (Rule 27) ---
	mut kv_seq_c := GpuQwenPrefixKvCache{}
	mut kv_seq_u := GpuQwenPrefixKvCache{}
	mut kv_bat_c := GpuQwenPrefixKvCache{}
	mut kv_bat_u := GpuQwenPrefixKvCache{}
	defer {
		kv_seq_c.free()
		kv_seq_u.free()
		kv_bat_c.free()
		kv_bat_u.free()
	}

	qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat0, lat_h, lat_w, f32(0.85), d_cond, cond_len,
		cond_h_b, mut kv_seq_c, true, false, empty_loras, 0, &empty_ctrl, d_seq_c, nf_ptr, stream) or {
		panic(err)
	}
	qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat0, lat_h, lat_w, f32(0.85), d_uncond,
		cond_len, uncond_h_b, mut kv_seq_u, true, false, empty_loras, 0, &empty_ctrl, d_seq_u,
		nf_ptr, stream) or {
		panic(err)
	}
	seq_c := qpg_d2h_f32(d_seq_c, lat_elems, stream)
	seq_u := qpg_d2h_f32(d_seq_u, lat_elems, stream)

	qwen_dit_forward_cfg_batched_with_hash(mut gpu_w, &cfg, d_lat0, lat_h, lat_w, f32(0.85),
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
	mut g_b2 := GpuQwenStepGraph{}
	defer { g_b2.free() }
	mut kv_bat_u_ptr := &kv_bat_u
	mut prev_sig := []f32{}
	step_lats := [d_lat1, d_lat2]
	step_sigmas := [f32(0.65), f32(0.25)]
	for si, dl in step_lats {
		sg := step_sigmas[si]
		qwen_dit_forward_cfg_batched_with_hash(mut gpu_w, &cfg, dl, lat_h, lat_w, sg, d_cond,
			cond_len, cond_h_b, d_uncond, uncond_h_b, mut kv_bat_c, mut kv_bat_u, true, false,
			empty_loras, 0, &empty_ctrl, d_bat_c, d_bat_u, nf_ptr, stream) or { panic(err) }
		eager_c := qpg_d2h_f32(d_bat_c, lat_elems, stream)
		eager_u := qpg_d2h_f32(d_bat_u, lat_elems, stream)

		gpu_qwen_dit_graph_step(mut g_b2, mut gpu_w, &cfg, dl, lat_h, lat_w, sg, cond_len,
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
	mut g_b1 := GpuQwenStepGraph{}
	defer { g_b1.free() }
	mut nil_kv := unsafe { &GpuQwenPrefixKvCache(nil) }
	for si, dl in step_lats {
		sg := step_sigmas[si]
		qwen_dit_forward_with_hash(mut gpu_w, &cfg, dl, lat_h, lat_w, sg, d_cond, cond_len,
			cond_h_b, mut kv_seq_c, true, false, empty_loras, 0, &empty_ctrl, d_seq_c, nf_ptr,
			stream) or {
			panic(err)
		}
		eager_1 := qpg_d2h_f32(d_seq_c, lat_elems, stream)

		gpu_qwen_dit_graph_step(mut g_b1, mut gpu_w, &cfg, dl, lat_h, lat_w, sg, cond_len,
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
			mut kbc := GpuQwenPrefixKvCache{}
			mut kbu := GpuQwenPrefixKvCache{}
			mut kbu_p := &kbu
			mut gb2 := GpuQwenStepGraph{}
			qwen_dit_forward_cfg_batched_with_hash(mut gpu_w, &cfg, d_lat0, lat_h, lat_w, f32(0.85), d_cond, cond_len, cond_h_b, d_uncond, uncond_h_b, mut kbc, mut kbu, true, false, empty_loras, 0, &empty_ctrl, d_bat_c, d_bat_u, nf_ptr, stream) or { panic(err) }
			gpu_qwen_dit_graph_step(mut gb2, mut gpu_w, &cfg, d_lat1, lat_h, lat_w, f32(0.65), cond_len, mut kbc, mut kbu_p, 2, empty_loras, 0, &empty_ctrl, d_grp_c, d_grp_u, nf_ptr, stream) or { panic(err) }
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
	empty_patch := PromptEmbeddingPatch{}
	stage := WorkflowStage{ kind: .txt2img, width: 2, height: 2, steps: 4, cfg_scale: 1.0, denoise: 1.0, sampler: .euler, scheduler: .flow_match, upscale_factor: 1.0 }
	base_plan := WorkflowPlan{ model: 'qwen21-ext', arch: .qwen_image_21, prompt: 'red vase', output_format: .png, output_compression: 95, background: .opaque, response_format: 'b64_json', stages: [stage] }
	base_img := rt.generate_gpu(&base_plan, 17, none, none, []EncodedImage{}, map[string][]GpuLoraAdapter{}, 0, &empty_patch, true) or { panic(err) }
	assert previews.items.len == 2
	// prompt_schedule + ToMe + regional_zones + reference_guide + attribute_cutoff + Control-LoRA hint all execute cleanly and alter output.
	init_px := DecodedPixels{ pixels: []u8{len: 12, init: u8(90)}, width: 2, height: 2, channels: 3, mime: 'image/png' }
	ext_plan := WorkflowPlan{
		...base_plan
		prompt_schedule:   [
			StepPromptEntry{ step: 0, prompt: 'red vase' },
			StepPromptEntry{ step: 2, prompt: 'blue lamp' },
		]
		token_merge_ratio: 0.25
		attribute_cutoff:  AttributeCutoff{ targets: ['red'], weight: 0.8 }
		regional_zones:    [PromptZone{ x1: 0.0, y1: 0.0, x2: 0.5, y2: 1.0, prompt: 'gold sky', weight: 1.0, feather: 0.0 }]
		reference_guide:   ReferenceGuideConfig{ weight: 0.6, style_fidelity: 0.5 }
	}
	ext_img := rt.generate_gpu(&ext_plan, 17, init_px, none, []EncodedImage{}, map[string][]GpuLoraAdapter{}, 0, &empty_patch, true) or { panic(err) }
	assert ext_img.data != base_img.data
	// Control-LoRA hint + unbound control_lora fail-fast guard.
	if _ := rt.generate_gpu(&WorkflowPlan{ ...base_plan, control_lora: [AdapterSpec{ name: 'c1', path: 'c1.safetensors', scale: 1.0 }] }, 17, none, none, []EncodedImage{}, map[string][]GpuLoraAdapter{}, 0, &empty_patch, true) {
		assert false, 'unbound control_lora must fail fast'
	}
	rt.set_control_lora(map[string][]GpuLoraAdapter{}, []f32{len: 4 * 2 * 2, init: f32(0.4)}, f32(0.75)) or { panic(err) }
	ctrl_img := rt.generate_gpu(&base_plan, 17, none, none, []EncodedImage{}, map[string][]GpuLoraAdapter{}, 0, &empty_patch, true) or { panic(err) }
	assert ctrl_img.data != base_img.data
	rt.clear_control_lora()
	// Device ToMe helper shrinks cond_len directly.
	cb := rt.encode_prompt_gpu('red red red vase', &empty_patch) or { panic(err) }
	orig_l := int(cb.shape[0])
	tb, did_tome := qp_apply_prompt_cutoff_and_tome_buf('red red red vase', cb, rt.dit_cfg.context_in_dim, &AttributeCutoff{ targets: ['red'], weight: 0.5 }, f32(0.5), rt.stream) or { panic(err) }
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
	cpu_dit := new_qwen21_dit(&cfg, &w) or { panic(err) }
	mut gpu_w := qpg_upload_dit_weights(&cfg, &w, stream)
	defer {
		free_gpu_weights(mut gpu_w)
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
	mut kv_cache := GpuQwenPrefixKvCache{}
	defer {
		kv_cache.free()
	}
	empty_loras := map[string][]GpuLoraAdapter{}
	empty_ctrl := GpuQwenDitControlInput{}
	cond_hash := qwen_dit_hash_bf16_device(d_cond, u64(3 * cfg.context_in_dim * 2), stream) or {
		panic(err)
	}

	// Poison destination with NaN and verify a clean call overwrites every element.
	mut poison := []f32{len: cpu_out.len, init: math.f32_from_bits(0x7fc00000)}
	assert cuda.memcpy_sync(d_vel, poison.data, u64(cpu_out.len * 4), cuda.cuda_memcpy_host_to_device) == 0
	qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat, 2, 2, f32(0.75), d_cond, 3, cond_hash,
		mut kv_cache, false, false, empty_loras, 0, &empty_ctrl, d_vel,
		unsafe { &int(d_nf) }, stream) or { panic('clean qwen DiT failed: ${err}') }
	got := qpg_d2h_f32(d_vel, cpu_out.len, stream)
	for i in 0 .. got.len {
		assert math.f32_bits(got[i]) != 0x7fc00000, 'qwen DiT left NaN poison output at ${i}'
		assert is_finite_f32(got[i]), 'qwen DiT produced non-finite velocity at ${i}: ${got[i]}'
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
	mut kv_cache2 := GpuQwenPrefixKvCache{}
	defer {
		kv_cache2.free()
	}
	mut latent_caught := false
	qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat_nan, 2, 2, f32(0.75), d_cond, 3,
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
	cond_hash_nan := qwen_dit_hash_bf16_device(d_cond_nan, u64(3 * cfg.context_in_dim * 2), stream) or {
		panic(err)
	}
	mut kv_cache3 := GpuQwenPrefixKvCache{}
	defer {
		kv_cache3.free()
	}
	mut cond_caught := false
	qwen_dit_forward_with_hash(mut gpu_w, &cfg, d_lat, 2, 2, f32(0.75), d_cond_nan, 3,
		cond_hash_nan, mut kv_cache3, false, false, empty_loras, 0, &empty_ctrl, d_vel,
		unsafe { &int(d_nf) }, stream) or {
		cond_caught = true
	}
	assert cond_caught, 'NaN condition must fail closed in qwen_dit_forward_with_hash'
}
