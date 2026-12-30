// Scope: Extended GPU model loader, DFlash weights, Qwen4 arenas, MTP state, and dispatch entrypoints.
// Targets: CUDA transfers, EG2/DFlash loading, spec cache arenas, slot state, and all 10 extended dispatch calls.
// Invariants: clean allocation, weight trimming accuracy, and error-free GPU dispatch execution.
module integration

import config
import cuda
import encoding.binary
import loader.manifest as loader_manifest
import loader.runtime
import math
import model.adapters
import model.dflash
import model.embed
import model.qwen4
import model.qwen4.dispatch
import model.qwen4.runtime as q4rt
import os
import time

// ============================================================================
// Helpers: Tiny Synthetic Safetensors + Minimal GPU Model Builder (< 4 MiB VRAM)
// ============================================================================

struct GpuCov4Tensor {
	name  string
	dtype string
	shape []i64
	data  []u8
}

fn gpucov4_write_st(path string, tensors []GpuCov4Tensor) ! {
	mut hdr := '{'
	mut off := u64(0)
	for i, t in tensors {
		if i > 0 {
			hdr += ','
		}
		mut sh := '['
		for si, d in t.shape {
			if si > 0 {
				sh += ','
			}
			sh += '${d}'
		}
		sh += ']'
		end := off + u64(t.data.len)
		hdr += '"${t.name}":{"dtype":"${t.dtype}","shape":${sh},"data_offsets":[${off},${end}]}'
		off = end
	}
	hdr += '}'
	hb := hdr.bytes()
	mut out := []u8{cap: 8 + hb.len + int(off)}
	mut lb := []u8{len: 8}
	binary.little_endian_put_u64(mut lb, u64(hb.len))
	out << lb
	out << hb
	for t in tensors {
		out << t.data
	}
	os.write_file_array(path, out)!
}

fn gpucov4_temp_dir(tag string) !string {
	d := os.join_path(os.temp_dir(), 'esv_gpucov4_${tag}_${os.getpid()}_${time.now().unix_nano()}')
	os.mkdir_all(d)!
	return d
}

fn gpucov4_u16_bytes(vals []u16) []u8 {
	mut out := []u8{len: vals.len * 2}
	for i, v in vals {
		out[i * 2] = u8(v & 0xff)
		out[i * 2 + 1] = u8((v >> 8) & 0xff)
	}
	return out
}

fn gpucov4_f32_bytes(vals []f32) []u8 {
	mut out := []u8{len: vals.len * 4}
	for i, v in vals {
		binary.little_endian_put_u32(mut out[i * 4..i * 4 + 4], math.f32_bits(v))
	}
	return out
}

fn gpucov4_tiny_manifest() loader_manifest.ModelManifest {
	return loader_manifest.ModelManifest{
		cfg: loader_manifest.ModelConfig{
			arch:                    'Qwen3NextForCausalLM'
			model_type:              'qwen3_next'
			num_hidden_layers:       2
			num_attention_heads:     2
			num_key_value_heads:     1
			head_dim:                64
			rotary_dim:              64
			hidden_size:             64
			intermediate_size:       128
			full_attention_interval: 2
			linear_num_key_heads:    1
			linear_num_value_heads:  1
			linear_key_head_dim:     64
			linear_value_head_dim:   64
			linear_conv_kernel_dim:  4
			hc_count:                1
			hc_lowrank:              16
			ple_conv_kernel_size:    2
			ngram_size:              2
			vocab_size:              64
			max_position_embeddings: 256
			mtp_num_hidden_layers:   1
			layer_types:             ['linear_attention', 'full_attention']
		}
	}
}

fn gpucov4_new_tiny_model() !&qwen4.Qwen4ExpModel {
	cfg := config.RuntimeConfig{
		max_batch_size:       1
		max_seq_len:          64
		total_kv_tokens:      64
		page_size:            64
		gdn_state_f16:        false
		gdn_state_ef_enabled: false
		sealkv_enabled:       false
		hc_int8:              false
	}
	manifest := gpucov4_tiny_manifest()
	mut m := qwen4.build_qwen4_exp(cfg, manifest, 4.0)!
	m.device_arena = runtime.DeviceArena{
		plan:        m.arena
		dry_run:     false
		region_ptrs: map[string]voidptr{}
	}
	return m
}

// ============================================================================
// 1. GPU-linked src/loader/gpu_loader.v device-transfer paths (< 1 MiB VRAM)
// ============================================================================

fn test_gpu_loader_real_cuda_transfers() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	tmp_dir := gpucov4_temp_dir('gloader') or {
		assert false, 'mkdir failed: ${err}'
		return
	}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	os.write_file(os.join_path(tmp_dir, 'config.json'), '{"model_type":"qwen3","num_hidden_layers":1,"hidden_size":16}') or {
		assert false, 'write config failed: ${err}'
		return
	}
	f16_vals := [u16(0x3c00), 0x4000, 0xc000, 0x3800] // 1.0, 2.0, -2.0, 0.5
	bf16_vals := [u16(0x3f80), 0xc060] // 1.0, -3.5
	gpucov4_write_st(os.join_path(tmp_dir, 'model.safetensors'), [
		GpuCov4Tensor{
			name:  't.f16.weight'
			dtype: 'F16'
			shape: [i64(2), 2]
			data:  gpucov4_u16_bytes(f16_vals)
		},
		GpuCov4Tensor{
			name:  't.bf16.weight'
			dtype: 'BF16'
			shape: [i64(2)]
			data:  gpucov4_u16_bytes(bf16_vals)
		},
	]) or {
		assert false, 'write safetensors failed: ${err}'
		return
	}
	manifest := runtime.load_model_manifest(tmp_dir) or {
		assert false, 'load_model_manifest failed: ${err}'
		return
	}

	// Tiny 64 KiB static + dynamic plan
	mut plan := runtime.new_arena_allocator(16 * 1024 * 1024)
	_ = plan.reserve('weights', 8192) or {
		assert false, 'reserve weights failed: ${err}'
		return
	}
	_ = plan.reserve('moe_ptr_tables', 4096) or {
		assert false, 'reserve moe_ptr_tables failed: ${err}'
		return
	}
	_ = plan.reserve('kv_pool_nvfp4', 4096) or {
		assert false, 'reserve kv_pool failed: ${err}'
		return
	}
	mut arena := runtime.allocate_device_arena(plan, false) or {
		assert false, 'allocate_device_arena(gpu) failed: ${err}'
		return
	}
	defer {
		arena.free()
	}
	assert arena.allocated == true
	assert arena.dynamic_allocated == true
	assert arena.can_grow_dynamic_arena(4096) == true
	arena.reallocate_dynamic(8192, 4096, 4096) or {
		assert false, 'reallocate_dynamic(gpu) failed: ${err}'
	}
	assert arena.region_ptr('kv_pool_nvfp4') != none
	assert arena.region_ptr('gdn_base_and_stage') != none

	mut sp := cuda.new_stream_pair()
	defer {
		sp.destroy()
	}
	mut sl := runtime.new_shard_loader(manifest, &arena, false)
	defer {
		sl.cleanup()
	}

	// load_quant_tensor + stage_loc_to_device + flush_staging + D2H verification
	qt_f16 := sl.load_quant_tensor('t.f16', &sp) or {
		assert false, 'load_quant_tensor(f16) failed: ${err}'
		return
	}
	qt_bf16 := sl.load_quant_tensor('t.bf16', &sp) or {
		assert false, 'load_quant_tensor(bf16) failed: ${err}'
		return
	}
	ptr_tbl := sl.alloc_ptr_table([qt_f16.dev_ptr, qt_bf16.dev_ptr], &sp) or {
		assert false, 'alloc_ptr_table(gpu) failed: ${err}'
		return
	}
	u8_tbl := sl.alloc_u8_table([u8(3), 4, 5, 6], &sp) or {
		assert false, 'alloc_u8_table(gpu) failed: ${err}'
		return
	}
	sl.flush_staging(&sp) or { assert false, 'flush_staging(gpu) failed: ${err}' }

	mut h_f16 := []u16{len: 4}
	assert cuda.memcpy_sync(h_f16.data, qt_f16.dev_ptr, 8, cuda.cuda_memcpy_device_to_host) == 0
	assert h_f16 == f16_vals
	mut h_bf16_f16 := []u16{len: 2}
	assert cuda.memcpy_sync(h_bf16_f16.data, qt_bf16.dev_ptr, 4, cuda.cuda_memcpy_device_to_host) == 0
	assert h_bf16_f16[0] == u16(0x3c00) // BF16 1.0 -> F16 1.0
	assert h_bf16_f16[1] == u16(0xc300) // BF16 -3.5 -> F16 -3.5
	mut h_ptrs := []voidptr{len: 2, init: unsafe { nil }}
	assert cuda.memcpy_sync(h_ptrs.data, voidptr(ptr_tbl), 16, cuda.cuda_memcpy_device_to_host) == 0
	assert h_ptrs[0] == qt_f16.dev_ptr && h_ptrs[1] == qt_bf16.dev_ptr
	mut h_u8 := []u8{len: 4}
	assert cuda.memcpy_sync(h_u8.data, voidptr(u8_tbl), 4, cuda.cuda_memcpy_device_to_host) == 0
	assert h_u8 == [u8(3), 4, 5, 6]
}

// ============================================================================
// 2. dflash_drafter.v (load_gpu_weights, trim_draft) & embedding_gemma2.v (load_embedding_gemma2)
// ============================================================================

fn test_dflash_gpu_weights_trim_and_eg2_loader() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	tmp_dir := gpucov4_temp_dir('dflash') or {
		assert false, 'mkdir failed: ${err}'
		return
	}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	os.write_file(os.join_path(tmp_dir, 'config.json'), '{"model_type":"dflash","num_hidden_layers":1,"hidden_size":16,"block_size":4,"target_layer_ids":[0]}') or {
		assert false, 'write dflash config failed: ${err}'
		return
	}
	tiny_bf16 := gpucov4_u16_bytes([]u16{len: 16, init: u16(0x3f80)})
	fc_bf16 := gpucov4_u16_bytes([]u16{len: 256, init: u16(0x3f80)})
	req_names := [
		'fc.weight',
		'hidden_norm.weight',
		'norm.weight',
		'candidate_selector.hidden_projection.weight',
		'candidate_selector.predecessor_codebook',
		'candidate_selector.successor_codebook',
		'layers.0.input_layernorm.weight',
		'layers.0.post_attention_layernorm.weight',
		'layers.0.self_attn.q_proj.weight',
		'layers.0.self_attn.k_proj.weight',
		'layers.0.self_attn.v_proj.weight',
		'layers.0.self_attn.o_proj.weight',
		'layers.0.self_attn.q_norm.weight',
		'layers.0.self_attn.k_norm.weight',
		'layers.0.attention_conv.base_kernel',
		'layers.0.attention_conv.kernel_projection.weight',
		'layers.0.mlp_conv.base_kernel',
		'layers.0.mlp_conv.kernel_projection.weight',
		'layers.0.mlp.gate_proj.weight',
		'layers.0.mlp.up_proj.weight',
		'layers.0.mlp.down_proj.weight',
	]
	mut df_tensors := []GpuCov4Tensor{cap: req_names.len}
	for tname in req_names {
		if tname == 'fc.weight' {
			df_tensors << GpuCov4Tensor{
				name:  tname
				dtype: 'BF16'
				shape: [i64(16), 16]
				data:  fc_bf16
			}
		} else {
			df_tensors << GpuCov4Tensor{
				name:  tname
				dtype: 'BF16'
				shape: [i64(4), 4]
				data:  tiny_bf16
			}
		}
	}
	gpucov4_write_st(os.join_path(tmp_dir, 'model.safetensors'), df_tensors) or {
		assert false, 'write dflash safetensors failed: ${err}'
		return
	}
	mut df := dflash.load_dflash_drafter(tmp_dir, false) or {
		assert false, 'load_dflash_drafter failed: ${err}'
		return
	}
	defer {
		df.close()
	}
	df.load_gpu_weights(false) or {
		assert false, 'dflash.load_gpu_weights failed: ${err}'
		return
	}
	assert df.gpu_ready == true
	assert 'fc.weight' in df.weight_ptrs
	assert df.layers.len == 1
	assert df.layers[0].attn_conv_base_w != unsafe { nil }
	assert df.layers[0].mlp_conv_base_w != unsafe { nil }

	// trim_draft: threshold 0.35 -> keeps first 2 tokens, trims 3rd
	kept_t, kept_p := df.trim_draft([u32(10), 20, 30], [f32(0.9), 0.5, 0.2], [
		f32(0.8),
		0.5,
		0.1,
	])
	assert kept_t == [u32(10), 20]
	assert kept_p.len == 2
	assert df.total_drafts == 1
	assert df.trimmed_tokens == 1

	// embedding_gemma2.v: load_embedding_gemma2 error paths (missing dir + incomplete dir)
	if _ := embed.load_embedding_gemma2('/nonexistent/cov4_eg2_dir') {
		assert false, 'expected load_embedding_gemma2 to fail on nonexistent dir'
	}
	if _ := embed.load_embedding_gemma2(tmp_dir) {
		assert false, 'expected load_embedding_gemma2 to fail without tokenizer.json'
	}
}

// ============================================================================
// 3. qwen4_arenas.v (all 6), qwen4_exp.v (all 5), qwen4_layers.v (specache)
// ============================================================================

fn test_qwen4_arenas_exp_and_specache_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	mut m := gpucov4_new_tiny_model() or {
		assert false, 'new tiny model failed: ${err}'
		return
	}
	defer {
		m.close()
	}

	// qwen4_arenas.v: streams_row_capacity, should_pin_ssm_l2, apply_l2_persist_mode,
	// dynamic_slots_for_reserve, reallocate_kv_gdn_arenas, init_green_context_pair
	assert m.streams_row_capacity() > 0 && m.streams_row_capacity() <= 1 << 30
	// Hysteresis: currently_pinned=true, batch=4 wants unpin -> needs 4 consecutive steps.
	p1, d1 := q4rt.should_pin_ssm_l2(4, true, 0)
	assert p1 == true && d1 == 1
	p2, d2 := q4rt.should_pin_ssm_l2(4, p1, d1)
	assert p2 == true && d2 == 2
	p3, d3 := q4rt.should_pin_ssm_l2(4, p2, d2)
	assert p3 == true && d3 == 3
	p4, d4 := q4rt.should_pin_ssm_l2(4, p3, d3)
	assert p4 == false && d4 == 0
	// Stay in state resets dwell to 0.
	p5, d5 := q4rt.should_pin_ssm_l2(4, p4, 2)
	assert p5 == false && d5 == 0

	// Allocate tiny 4 KiB base_ssm_state for apply_l2_persist_mode
	d_ssm_tmp := cuda.malloc_device(4096) or {
		assert false, 'malloc failed: ${err}'
		return
	}
	defer {
		cuda.free_device(d_ssm_tmp)
	}
	m.gdn_bufs.base_ssm_state = d_ssm_tmp
	m.gdn_bufs.base_ssm_bytes = 4096
	m.apply_l2_persist_mode(true)
	m.apply_l2_persist_mode(false)
	m.gdn_bufs.base_ssm_state = unsafe { nil }
	m.gdn_bufs.base_ssm_bytes = 0

	dyn_slots := m.dynamic_slots_for_reserve(12.0, 64)
	assert dyn_slots >= 1

	// reallocate_kv_gdn_arenas: invalid args error + tiny real GPU realloc
	if _ := m.reallocate_kv_gdn_arenas(0, 64, 64) {
		assert false, 'expected error for max_batch=0'
	}
	m.reallocate_kv_gdn_arenas(1, 64, 64) or {
		assert false, 'reallocate_kv_gdn_arenas failed: ${err}'
		return
	}
	assert m.kv_bufs.k_nvfp4 != unsafe { nil }
	assert m.gdn_bufs.base_ssm_state != unsafe { nil }

	// init_green_context_pair: invalid <=0 returns false; valid (2,2) returns cleanly
	assert m.arenas.init_green_context_pair(0, 2) == false
	_ = m.arenas.init_green_context_pair(2, 2)

	// qwen4_exp.v: has_vision_encoder, encode_image_url, vision_token_ids,
	// vision_spatial_merge_size, screen_lm_head_topk_batch
	assert m.has_vision_encoder() == false
	if _ := m.encode_image_url('data:image/png;base64,AAAA') {
		assert false, 'expected encode_image_url to fail without vision encoder'
	}
	if _ := m.encode_images_urls(['data:image/png;base64,AAAA']) {
		assert false, 'expected encode_images_urls to fail without vision encoder'
	}
	vs, vimg, ve := m.vision_token_ids()
	assert vs == u32(248053) && vimg == u32(248056) && ve == u32(248054)
	assert m.vision_spatial_merge_size() == 2

	// screen_lm_head_topk_batch: real GPU test with vocab=64, hidden=64, rows=1, top_k=4
	vocab := 64
	hidden := 64
	mut h_x := []u16{len: hidden, init: adapters.f32_to_f16_bits(f32(1.0))}
	mut h_w := []u16{len: vocab * hidden, init: u16(0)}
	// Make vocab row 7 have weight 2.0 and row 13 have weight 1.0 -> top-1 must be 7, top-2 must be 13.
	for c := 0; c < hidden; c++ {
		h_w[7 * hidden + c] = adapters.f32_to_f16_bits(f32(2.0))
		h_w[13 * hidden + c] = adapters.f32_to_f16_bits(f32(1.0))
	}
	d_x := cuda.malloc_device(u64(hidden * 2)) or {
		assert false, '${err}'
		return
	}
	d_w := cuda.malloc_device(u64(vocab * hidden * 2)) or {
		assert false, '${err}'
		return
	}
	d_ids := cuda.malloc_device(u64(4 * 4)) or {
		assert false, '${err}'
		return
	}
	d_logits := cuda.malloc_device(u64(4 * 4)) or {
		assert false, '${err}'
		return
	}
	defer {
		cuda.free_device(d_x)
		cuda.free_device(d_w)
		cuda.free_device(d_ids)
		cuda.free_device(d_logits)
	}
	assert cuda.memcpy_sync(d_x, h_x.data, u64(hidden * 2), cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(d_w, h_w.data, u64(vocab * hidden * 2), cuda.cuda_memcpy_host_to_device) == 0
	m.act.lm_head_w = d_w
	m.screen_lm_head_topk_batch(d_x, 1, 4, unsafe { &i32(d_ids) }, unsafe { &f32(d_logits) }) or {
		assert false, 'screen_lm_head_topk_batch failed: ${err}'
		return
	}
	m.act.lm_head_w = unsafe { nil }
	cuda.stream_synchronize(m.streams.compute)
	mut out_ids := []i32{len: 4}
	mut out_sc := []f32{len: 4}
	assert cuda.memcpy_sync(out_ids.data, d_ids, 16, cuda.cuda_memcpy_device_to_host) == 0
	assert cuda.memcpy_sync(out_sc.data, d_logits, 16, cuda.cuda_memcpy_device_to_host) == 0
	assert out_ids[0] == 7
	assert out_ids[1] == 13
	assert out_sc[0] > out_sc[1]

	// qwen4_layers.v: run_specache_proxy_score_step (nil -> false; real GPU -> true + finite scores)
	ok_nil := m.run_specache_proxy_score_step(unsafe { nil }, unsafe { &u8(nil) }, unsafe { nil }, unsafe { &f32(nil) }, 4, 2, 1, 64) or {
		assert false, 'nil specache failed: ${err}'
		return
	}
	assert ok_nil == false
	num_pages := 4
	n_qh := 2
	n_kvh := 1
	hd := 64
	d_q := cuda.malloc_device(u64(n_qh * hd * 2)) or {
		assert false, '${err}'
		return
	}
	d_codes := cuda.malloc_device(u64(num_pages * n_kvh * (hd / 4))) or {
		assert false, '${err}'
		return
	}
	d_sz := cuda.malloc_device(u64(num_pages * n_kvh * 4)) or {
		assert false, '${err}'
		return
	}
	d_psc := cuda.malloc_device(u64(num_pages * 4)) or {
		assert false, '${err}'
		return
	}
	defer {
		cuda.free_device(d_q)
		cuda.free_device(d_codes)
		cuda.free_device(d_sz)
		cuda.free_device(d_psc)
	}
	h_q := []u16{len: n_qh * hd, init: adapters.f32_to_f16_bits(f32(0.5))}
	h_codes := []u8{len: num_pages * n_kvh * (hd / 4), init: u8(0xAA)}
	mut h_sz := []u16{len: num_pages * n_kvh * 2}
	for i := 0; i < num_pages * n_kvh; i++ {
		h_sz[i * 2] = adapters.f32_to_f16_bits(f32(1.0))
		h_sz[i * 2 + 1] = adapters.f32_to_f16_bits(f32(0.0))
	}
	assert cuda.memcpy_sync(d_q, h_q.data, u64(h_q.len * 2), cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(d_codes, h_codes.data, u64(h_codes.len), cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(d_sz, h_sz.data, u64(h_sz.len * 2), cuda.cuda_memcpy_host_to_device) == 0
	ok_gpu := m.run_specache_proxy_score_step(d_q, unsafe { &u8(d_codes) }, d_sz, unsafe { &f32(d_psc) }, num_pages, n_qh, n_kvh, hd) or {
		assert false, 'run_specache_proxy_score_step GPU failed: ${err}'
		return
	}
	assert ok_gpu == true
	cuda.stream_synchronize(m.streams.compute)
	mut h_psc := []f32{len: num_pages}
	assert cuda.memcpy_sync(h_psc.data, d_psc, u64(num_pages * 4), cuda.cuda_memcpy_device_to_host) == 0
	for sc in h_psc {
		assert !math.is_nan(f64(sc)) && !math.is_inf(f64(sc), 0)
	}
}

// ============================================================================
// 4. qwen4_mtp.v (all 5) & qwen4_slot_state.v (all 13)
// ============================================================================

fn test_qwen4_mtp_and_slot_state_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	mut m := gpucov4_new_tiny_model() or {
		assert false, 'new tiny model failed: ${err}'
		return
	}
	defer {
		m.close()
	}
	m.reallocate_kv_gdn_arenas(1, 64, 64) or {
		assert false, 'reallocate_kv_gdn_arenas failed: ${err}'
		return
	}

	// ---- qwen4_mtp.v (all 5): record_slot_supp_tokens, reset_mtp_kv, prefill_mtp_kv, resync_mtp_kv, forward_mtp_draft ----
	// forward_mtp_draft boundary (num_drafts<=0), dry_run trace, inactive error, and real GPU tiny step (< 2 MiB VRAM)
	empty_mtp := m.forward_mtp_draft(unsafe { nil }, [u32(1)], 0, true, 0, 0) or {
		assert false, 'forward_mtp_draft(0) failed: ${err}'
		return
	}
	assert empty_mtp.steps_run == 0 && empty_mtp.draft_tokens.len == 0

	dry_mtp := m.forward_mtp_draft(unsafe { nil }, [u32(1)], 2, true, 0, 0) or {
		assert false, 'forward_mtp_draft(dry) failed: ${err}'
		return
	}
	assert dry_mtp.steps_run == 2 && dry_mtp.trace_ops.len == 2
	assert dry_mtp.trace_ops[0].contains('es_mtp_draft_step')

	m.mtp_head.active = false
	if _ := m.forward_mtp_draft(unsafe { nil }, [u32(1)], 1, false, 0, 0) {
		assert false, 'expected forward_mtp_draft to fail when mtp_head.active == false'
	}

	// Real GPU non-full MTP draft step (hidden=64, vocab=64, bsz=1, num_drafts=2, ~17 KiB VRAM)
	mtp_h := 64
	mtp_v := 64
	d_mh_in := cuda.malloc_device(u64(mtp_h * 2)) or {
		assert false, '${err}'
		return
	}
	d_mh_normed := cuda.malloc_device(u64(mtp_h * 2)) or {
		assert false, '${err}'
		return
	}
	d_mh_proj := cuda.malloc_device(u64(mtp_h * 2 * mtp_h * 2)) or {
		assert false, '${err}'
		return
	}
	d_mh_nw := cuda.malloc_device(u64(mtp_h * 2)) or {
		assert false, '${err}'
		return
	}
	d_mh_lm := cuda.malloc_device(u64(mtp_v * mtp_h * 2)) or {
		assert false, '${err}'
		return
	}
	d_mh_next := cuda.malloc_device(u64(mtp_h * 2)) or {
		assert false, '${err}'
		return
	}
	d_mh_logits := cuda.malloc_device(u64(mtp_v * 4)) or {
		assert false, '${err}'
		return
	}
	d_mh_toks := cuda.malloc_device(u64(2 * 4)) or {
		assert false, '${err}'
		return
	}
	defer {
		cuda.free_device(d_mh_in)
		cuda.free_device(d_mh_normed)
		cuda.free_device(d_mh_proj)
		cuda.free_device(d_mh_nw)
		cuda.free_device(d_mh_lm)
		cuda.free_device(d_mh_next)
		cuda.free_device(d_mh_logits)
		cuda.free_device(d_mh_toks)
	}
	h_mh_in := []u16{len: mtp_h, init: adapters.f32_to_f16_bits(f32(1.0))}
	h_mh_normed := []u16{len: mtp_h, init: u16(0)}
	h_mh_nw := []u16{len: mtp_h, init: adapters.f32_to_f16_bits(f32(1.0))}
	mut h_mh_proj := []u16{len: mtp_h * 2 * mtp_h, init: u16(0)}
	for i := 0; i < mtp_h; i++ {
		h_mh_proj[i * (2 * mtp_h) + i] = adapters.f32_to_f16_bits(f32(1.0))
	}
	mut h_mh_lm := []u16{len: mtp_v * mtp_h, init: u16(0)}
	for c := 0; c < mtp_h; c++ {
		h_mh_lm[7 * mtp_h + c] = adapters.f32_to_f16_bits(f32(2.0))
	}
	assert cuda.memcpy_sync(d_mh_in, h_mh_in.data, u64(mtp_h * 2), cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(d_mh_normed, h_mh_normed.data, u64(mtp_h * 2), cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(d_mh_nw, h_mh_nw.data, u64(mtp_h * 2), cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(d_mh_proj, h_mh_proj.data, u64(mtp_h * 2 * mtp_h * 2), cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(d_mh_lm, h_mh_lm.data, u64(mtp_v * mtp_h * 2), cuda.cuda_memcpy_host_to_device) == 0
	m.mtp_head.active = true
	m.act.normed = d_mh_normed
	m.mtp_head.proj_w = d_mh_proj
	m.mtp_head.norm_w = d_mh_nw
	m.mtp_head.lm_head_w = d_mh_lm
	m.mtp_head.next_hidden = d_mh_next
	m.mtp_head.logits_buf = unsafe { &f32(d_mh_logits) }
	m.mtp_head.draft_tok_buf = unsafe { &i32(d_mh_toks) }
	gpu_mtp := m.forward_mtp_draft(d_mh_in, [u32(1)], 2, false, 0, 0) or {
		assert false, 'forward_mtp_draft(gpu) failed: ${err}'
		return
	}
	m.act.normed = unsafe { nil }
	m.mtp_head.proj_w = unsafe { nil }
	m.mtp_head.norm_w = unsafe { nil }
	m.mtp_head.lm_head_w = unsafe { nil }
	m.mtp_head.next_hidden = unsafe { nil }
	m.mtp_head.logits_buf = unsafe { &f32(nil) }
	m.mtp_head.draft_tok_buf = unsafe { &i32(nil) }
	assert gpu_mtp.steps_run == 2
	assert gpu_mtp.draft_tokens.len == 2
	assert gpu_mtp.draft_tokens[0] == 7
	assert gpu_mtp.draft_tokens[1] == 7

	m.mtp_head.active = true
	m.mtp_head.draft_lm32k_n = 32768
	// Tokens below 32736 and in EOS range [248044..248076) ignored; high-vocab tokens recorded as tok>>7.
	m.sync_to_arenas()
	m.mtp_rt.record_slot_supp_tokens(0, [u32(100), 248044, 40000, 40001, 50000])
	m.sync_from_arenas()
	assert m.mtp_head.supp_ids_host[0].len == 2 // 40000>>7 == 40001>>7, plus 50000>>7

	m.reset_mtp_kv(0)
	assert m.mtp_rt.mtp_kv_len(0) == 0
	m.prefill_mtp_kv(0, [u32(1), 2, 3], [i32(0), 1, 2], [i32(0)], 0, true) or {
		assert false, 'prefill_mtp_kv(dry) failed: ${err}'
	}
	assert m.mtp_rt.mtp_kv_len(0) == 3
	m.sync_to_arenas()
	m.mtp_rt.set_mtp_last_draft_steps(0, 4)
	m.sync_from_arenas()
	m.resync_mtp_kv(0, 1, [u32(7), 8], 3, [i32(0)], true) or {
		assert false, 'resync_mtp_kv(dry) failed: ${err}'
	}
	assert m.mtp_rt.mtp_kv_len(0) == 5
	assert m.mtp_rt.mtp_last_draft_steps(0) == 0
	m.reset_mtp_kv(0)
	assert m.mtp_rt.mtp_kv_len(0) == 0

	// ---- qwen4_slot_state.v (all 13) ----
	// 1. trace_layers
	m.trace_layers()

	// 2. score_next_token_logits (dry_run + real GPU logits readback)
	dry_sc := m.slot_bank.score_next_token_logits([u32(1)], [u32(2), 5], 0, [i32(0)], 0, true) or {
		assert false, 'score_next_token_logits(dry) failed: ${err}'
		return
	}
	assert dry_sc == [f32(0.0), 0.0]
	d_logits := cuda.malloc_device(u64(64 * 4)) or {
		assert false, '${err}'
		return
	}
	defer {
		cuda.free_device(d_logits)
	}
	mut h_lg := []f32{len: 64}
	h_lg[3] = 2.25
	h_lg[9] = -1.5
	assert cuda.memcpy_sync(d_logits, h_lg.data, u64(64 * 4), cuda.cuda_memcpy_host_to_device) == 0
	m.act.logits = d_logits
	m.sync_to_arenas()
	gpu_sc := m.slot_bank.score_next_token_logits([]u32{}, [u32(3), 9, 999], 0, [i32(0)], 0, false) or {
		assert false, 'score_next_token_logits(gpu) failed: ${err}'
		return
	}
	m.sync_from_arenas()
	m.act.logits = unsafe { nil }
	assert math.abs(f64(gpu_sc[0]) - 2.25) < 1e-5
	assert math.abs(f64(gpu_sc[1]) - (-1.5)) < 1e-5
	assert gpu_sc[2] <= f32(-1e8)

	// 3-6. snapshot_ple_slot, snapshot_ple_slot0, restore_ple_slot, restore_ple_slot0
	ple_bytes := m.slot_bank.ple_slot_conv_bytes()
	assert ple_bytes > 0
	d_ple_conv := cuda.malloc_device(ple_bytes) or {
		assert false, '${err}'
		return
	}
	defer {
		cuda.free_device(d_ple_conv)
	}
	m.ple_state.conv_state_dev = d_ple_conv
	m.ple_state.conv_state_slots = 1
	m.ple_state.slot_id_hist[0] = [i64(11), 22]
	mut h_ple_orig := []f32{len: int(ple_bytes / 4), init: f32(3.75)}
	assert cuda.memcpy_sync(d_ple_conv, h_ple_orig.data, ple_bytes, cuda.cuda_memcpy_host_to_device) == 0
	m.snapshot_ple_slot(0)
	// Overwrite GPU conv_state_dev and host hist, then restore_ple_slot(0)
	mut h_ple_dirty := []f32{len: int(ple_bytes / 4), init: f32(-9.0)}
	assert cuda.memcpy_sync(d_ple_conv, h_ple_dirty.data, ple_bytes, cuda.cuda_memcpy_host_to_device) == 0
	m.ple_state.slot_id_hist[0] = [i64(99)]
	m.restore_ple_slot(0)
	cuda.stream_synchronize(m.streams.compute)
	mut h_ple_after := []f32{len: int(ple_bytes / 4)}
	assert cuda.memcpy_sync(h_ple_after.data, d_ple_conv, ple_bytes, cuda.cuda_memcpy_device_to_host) == 0
	assert m.ple_state.slot_id_hist[0] == [i64(11), 22]
	assert math.abs(f64(h_ple_after[0]) - 3.75) < 1e-5
	// Also call snapshot_ple_slot / restore_ple_slot directly
	m.snapshot_ple_slot(0)
	m.restore_ple_slot(0)

	// 7-9. flush_gdn_deltalog, quant_slot_gdn_to_i8, dequant_slot_gdn_from_i8
	// Populate base_ssm_state (f32: 1 layer x 1 slot x 1*64*64 floats = 16 KiB) with known pattern.
	cs, ss := m.arenas.gdn_strides()
	assert cs > 0 && ss == u64(64 * 64 * 4)
	mut h_ssm_in := []f32{len: 64 * 64}
	for i := 0; i < h_ssm_in.len; i++ {
		h_ssm_in[i] = f32(math.sin(f64(i) * 0.07)) * f32(2.0)
	}
	assert cuda.memcpy_sync(m.gdn_bufs.base_ssm_state, h_ssm_in.data, ss, cuda.cuda_memcpy_host_to_device) == 0
	// Flush deltalog (no-op when unallocated, then test real quant->dequant roundtrip)
	m.flush_gdn_deltalog(0) or { assert false, 'flush_gdn_deltalog failed: ${err}' }
	m.quant_slot_gdn_to_i8(0) or { assert false, 'quant_slot_gdn_to_i8 failed: ${err}' }
	assert m.gdn_bufs.slot_gdn_is_i8[0] == true
	// Zero base_ssm_state, then dequant_slot_gdn_from_i8 and verify recovery!
	cuda.memset_async(m.gdn_bufs.base_ssm_state, 0, ss, m.streams.compute)
	m.dequant_slot_gdn_from_i8(0) or { assert false, 'dequant_slot_gdn_from_i8 failed: ${err}' }
	assert m.gdn_bufs.slot_gdn_is_i8[0] == false
	cuda.stream_synchronize(m.streams.compute)
	mut h_ssm_out := []f32{len: 64 * 64}
	assert cuda.memcpy_sync(h_ssm_out.data, m.gdn_bufs.base_ssm_state, ss, cuda.cuda_memcpy_device_to_host) == 0
	mut max_err := 0.0
	for i := 0; i < h_ssm_in.len; i++ {
		e := math.abs(f64(h_ssm_out[i]) - f64(h_ssm_in[i]))
		if e > max_err {
			max_err = e
		}
	}
	assert max_err < 0.05, 'GDN i8 quant/dequant max_err=${max_err}'

	// 10. commit_gdn_stage (real GPU stage->base copy!)
	d_slots := cuda.malloc_device(4) or {
		assert false, '${err}'
		return
	}
	defer {
		cuda.free_device(d_slots)
	}
	slot0 := [i32(0)]
	assert cuda.memcpy_sync(d_slots, slot0.data, 4, cuda.cuda_memcpy_host_to_device) == 0
	m.kv_bufs.d_slots = unsafe { &i32(d_slots) }
	mut h_stage := []f32{len: 64 * 64, init: f32(1.25)}
	assert cuda.memcpy_sync(m.gdn_bufs.stage_ssm_state, h_stage.data, ss, cuda.cuda_memcpy_host_to_device) == 0
	m.commit_gdn_stage(1, false) or { assert false, 'commit_gdn_stage failed: ${err}' }
	cuda.stream_synchronize(m.streams.compute)
	mut h_base_after := []f32{len: 64 * 64}
	assert cuda.memcpy_sync(h_base_after.data, m.gdn_bufs.base_ssm_state, ss, cuda.cuda_memcpy_device_to_host) == 0
	assert math.abs(f64(h_base_after[0]) - 1.25) < 1e-5

	// 11. commit_verify_state
	m.commit_verify_state_slot(0, 1, 0, [u32(42)]) or {
		assert false, 'commit_verify_state failed: ${err}'
	}

	// 12. commit_tree_verify_state_slot (with tiny aux staging + block table)
	d_bt := cuda.malloc_device(16) or {
		assert false, '${err}'
		return
	}
	defer {
		cuda.free_device(d_bt)
	}
	bt_host := [i32(0), 0, 0, 0]
	assert cuda.memcpy_sync(d_bt, bt_host.data, 16, cuda.cuda_memcpy_host_to_device) == 0
	m.kv_bufs.d_block_table = unsafe { &i32(d_bt) }
	// 12a. Fail closed when no GDN commit path is active (never silently leave GDN base state stale)
	mut tree_fail_closed := false
	m.sync_to_arenas()
	m.slot_bank.commit_tree_verify_state_slot(0, 0, [i32(0), 1]) or {
		tree_fail_closed = err.msg().contains('no GDN commit path available')
	}
	m.sync_from_arenas()
	assert tree_fail_closed, 'commit_tree_verify_state_slot must fail closed when no GDN commit path is active'
	// 12b. Real GPU verify_ckpt_linear fallback: commit step 1 from verify_ssm_ring -> base_ssm_state
	d_vconv_ring := cuda.malloc_device(2 * cs) or {
		assert false, '${err}'
		return
	}
	d_vssm_ring := cuda.malloc_device(2 * ss) or {
		cuda.free_device(d_vconv_ring)
		assert false, '${err}'
		return
	}
	defer {
		cuda.free_device(d_vconv_ring)
		cuda.free_device(d_vssm_ring)
	}
	cuda.memset_async(d_vconv_ring, 0, 2 * cs, m.streams.compute)
	mut h_vssm_step0 := []f32{len: 64 * 64, init: f32(-1.5)}
	mut h_vssm_step1 := []f32{len: 64 * 64, init: f32(2.75)}
	assert cuda.memcpy_sync(d_vssm_ring, h_vssm_step0.data, ss, cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(unsafe { voidptr(u64(d_vssm_ring) + ss) }, h_vssm_step1.data, ss, cuda.cuda_memcpy_host_to_device) == 0
	m.gdn_bufs.verify_conv_ring = d_vconv_ring
	m.gdn_bufs.verify_ssm_ring = d_vssm_ring
	m.gdn_bufs.verify_ckpt_active = true
	m.sync_to_arenas()
	m.slot_bank.commit_tree_verify_state_slot(0, 0, [i32(0), 1]) or {
		assert false, 'commit_tree_verify_state_slot (verify_ckpt_linear) failed: ${err}'
	}
	m.sync_from_arenas()
	cuda.stream_synchronize(m.streams.compute)
	mut h_base_tree := []f32{len: 64 * 64}
	assert cuda.memcpy_sync(h_base_tree.data, m.gdn_bufs.base_ssm_state, ss, cuda.cuda_memcpy_device_to_host) == 0
	assert math.abs(f64(h_base_tree[0]) - 2.75) < 1e-5, 'expected base_ssm_state[0]=2.75, got ${h_base_tree[0]}'
	m.gdn_bufs.verify_ckpt_active = false
	m.gdn_bufs.verify_conv_ring = unsafe { nil }
	m.gdn_bufs.verify_ssm_ring = unsafe { nil }

	// 13. defer_milestone_snapshot_async (real GPU async D2H batch copy)
	gdn_b, ple_b := m.gdn_milestone_bytes()
	assert gdn_b == cs + ss && ple_b == ple_bytes
	mut h_gdn_snap := []u8{len: int(gdn_b)}
	mut h_ple_snap := []u8{len: int(ple_b)}
	m.sync_to_arenas()
	hist_snap, coarse_snap := m.slot_bank.defer_milestone_snapshot_async(0, h_gdn_snap.data, h_ple_snap.data) or {
		assert false, 'defer_milestone_snapshot_async failed: ${err}'
		return
	}
	m.sync_from_arenas()
	cuda.stream_synchronize(m.streams.dma)
	assert hist_snap == [i64(11), 22]
	assert coarse_snap == 0
	// Cleanly detach externally-owned pointers before defer m.close()
	m.ple_state.conv_state_dev = unsafe { nil }
	m.kv_bufs.d_slots = unsafe { &i32(nil) }
	m.kv_bufs.d_block_table = unsafe { &i32(nil) }
}

// ============================================================================
// 5. qwen4_ext_dispatch.v: ALL 10 GPU dispatch routines (real tiny GPU kernels!)
// ============================================================================

fn test_qwen4_ext_all_10_dispatch_routines_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	mut m := gpucov4_new_tiny_model() or {
		assert false, 'new tiny model failed: ${err}'
		return
	}
	defer {
		m.close()
	}

	// 1 & 2. ext_init_warmup + ext_step_dispatch
	plan := m.ext_init_warmup()
	assert plan.sm_arch > 0
	m.ext_step_dispatch(1, 32, false, false) or {
		assert false, '${err}'
		return
	}

	// 3. ext_dispatch_moe_routing (mode 0 no-op + mode 1 singleton_share)
	assert dispatch.ext_dispatch_moe_routing(&dispatch.ExtMoeRoutingArgs{}, m.streams.compute) == 0
	d_eids := cuda.malloc_device(64) or {
		assert false, '${err}'
		return
	}
	d_ew := cuda.malloc_device(64) or {
		assert false, '${err}'
		return
	}
	d_rlog := cuda.malloc_device(256) or {
		assert false, '${err}'
		return
	}
	d_swap := cuda.malloc_device(4) or {
		assert false, '${err}'
		return
	}
	defer {
		cuda.free_device(d_eids)
		cuda.free_device(d_ew)
		cuda.free_device(d_rlog)
		cuda.free_device(d_swap)
	}
	cuda.memset_async(d_eids, 0, 64, m.streams.compute)
	cuda.memset_async(d_ew, 0, 64, m.streams.compute)
	cuda.memset_async(d_rlog, 0, 256, m.streams.compute)
	cuda.memset_async(d_swap, 0, 4, m.streams.compute)
	rc_moe := dispatch.ext_dispatch_moe_routing(&dispatch.ExtMoeRoutingArgs{
		mode:              1
		expert_ids:        unsafe { &i32(d_eids) }
		expert_weights:    unsafe { &f32(d_ew) }
		router_logits:     unsafe { &f32(d_rlog) }
		rows:              2
		top_k:             2
		num_experts:       4
		min_rows_thresh:   2
		max_logit_delta:   1.0
		out_swapped_count: unsafe { &i32(d_swap) }
	}, m.streams.compute)
	assert rc_moe == 0

	// 4. ext_dispatch_moe_sm120_mma_pdl (mode 0 no-op + mode 3 PDL megakernel)
	assert dispatch.ext_dispatch_moe_sm120_mma_pdl(&dispatch.ExtMoeSm120Args{}, m.streams.compute) == 0
	d_pdl_x := cuda.malloc_device(256) or {
		assert false, '${err}'
		return
	}
	d_pdl_nw := cuda.malloc_device(256) or {
		assert false, '${err}'
		return
	}
	d_pdl_gw := cuda.malloc_device(1024) or {
		assert false, '${err}'
		return
	}
	d_pdl_uw := cuda.malloc_device(1024) or {
		assert false, '${err}'
		return
	}
	d_pdl_dw := cuda.malloc_device(1024) or {
		assert false, '${err}'
		return
	}
	d_pdl_out := cuda.malloc_device(256) or {
		assert false, '${err}'
		return
	}
	d_pdl_scr := cuda.malloc_device(512) or {
		assert false, '${err}'
		return
	}
	d_pdl_ep := cuda.malloc_device(16) or {
		assert false, '${err}'
		return
	}
	defer {
		cuda.free_device(d_pdl_x)
		cuda.free_device(d_pdl_nw)
		cuda.free_device(d_pdl_gw)
		cuda.free_device(d_pdl_uw)
		cuda.free_device(d_pdl_dw)
		cuda.free_device(d_pdl_out)
		cuda.free_device(d_pdl_scr)
		cuda.free_device(d_pdl_ep)
	}
	cuda.memset_async(d_pdl_x, 0, 256, m.streams.compute)
	cuda.memset_async(d_pdl_nw, 0, 256, m.streams.compute)
	cuda.memset_async(d_pdl_gw, 0, 1024, m.streams.compute)
	cuda.memset_async(d_pdl_uw, 0, 1024, m.streams.compute)
	cuda.memset_async(d_pdl_dw, 0, 1024, m.streams.compute)
	cuda.memset_async(d_pdl_out, 0, 256, m.streams.compute)
	cuda.memset_async(d_pdl_scr, 0, 512, m.streams.compute)
	cuda.memset_async(d_pdl_ep, 0, 16, m.streams.compute)
	rc_sm120 := dispatch.ext_dispatch_moe_sm120_mma_pdl(&dispatch.ExtMoeSm120Args{
		mode:               3
		sm_arch:            plan.sm_arch
		x_f16:              d_pdl_x
		norm_w_f16:         d_pdl_nw
		gate_w_f16:         d_pdl_gw
		up_w_f16:           d_pdl_uw
		down_w_f16:         d_pdl_dw
		out_f16:            d_pdl_out
		scratch_inter_f32:  unsafe { &f32(d_pdl_scr) }
		sentinel_epoch_buf: unsafe { &u32(d_pdl_ep) }
		rows:               1
		hidden_dim:         16
		inter_dim:          16
		eps:                f32(1e-6)
		step_epoch:         1
	}, m.streams.compute)
	assert rc_sm120 == 0

	// 5. ext_dispatch_gemv_norm (mode 0 no-op + mode 4 cluster_rmsnorm_mix_f16)
	assert dispatch.ext_dispatch_gemv_norm(&dispatch.ExtGemvNormArgs{}, m.streams.compute) == 0
	rc_norm := dispatch.ext_dispatch_gemv_norm(&dispatch.ExtGemvNormArgs{
		mode:       4
		x_f16:      d_pdl_x
		weight_f16: d_pdl_nw
		out_f16:    d_pdl_out
		m:          1
		k:          16
		eps:        f32(1e-6)
	}, m.streams.compute)
	assert rc_norm == 0

	// 6. ext_dispatch_lmhead_sampler (mode 0 no-op + mode 4 sparse_subvocab_residual_sample_f32)
	assert dispatch.ext_dispatch_lmhead_sampler(&dispatch.ExtLmHeadSamplerArgs{}, m.streams.compute) == 0
	d_psub := cuda.malloc_device(64) or {
		assert false, '${err}'
		return
	}
	d_qsub := cuda.malloc_device(64) or {
		assert false, '${err}'
		return
	}
	d_map := cuda.malloc_device(64) or {
		assert false, '${err}'
		return
	}
	d_oid := cuda.malloc_device(16) or {
		assert false, '${err}'
		return
	}
	d_rmass := cuda.malloc_device(16) or {
		assert false, '${err}'
		return
	}
	defer {
		cuda.free_device(d_psub)
		cuda.free_device(d_qsub)
		cuda.free_device(d_map)
		cuda.free_device(d_oid)
		cuda.free_device(d_rmass)
	}
	h_p := [f32(0.7), 0.2, 0.05, 0.05]
	h_q := [f32(0.1), 0.1, 0.4, 0.4]
	h_map := [i32(10), 20, 30, 40]
	assert cuda.memcpy_sync(d_psub, h_p.data, 16, cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(d_qsub, h_q.data, 16, cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(d_map, h_map.data, 16, cuda.cuda_memcpy_host_to_device) == 0
	rc_samp := dispatch.ext_dispatch_lmhead_sampler(&dispatch.ExtLmHeadSamplerArgs{
		mode:              4
		p_sub:             unsafe { &f32(d_psub) }
		q_sub:             unsafe { &f32(d_qsub) }
		sub_to_full:       unsafe { &i32(d_map) }
		out_ids:           unsafe { &i32(d_oid) }
		out_residual_mass: unsafe { &f32(d_rmass) }
		b:                 1
		m:                 4
		seed:              12345
	}, m.streams.compute)
	assert rc_samp == 0

	// 7. ext_dispatch_graph_dma (mode 0 no-op + mode 2 three_stream_overlap_step)
	assert dispatch.ext_dispatch_graph_dma(&dispatch.ExtGraphDmaArgs{}, m.streams.compute, m.streams.dma, m.streams.dma) == 0
	d_m := cuda.malloc_device(64) or {
		assert false, '${err}'
		return
	}
	d_a := cuda.malloc_device(64) or {
		assert false, '${err}'
		return
	}
	d_b := cuda.malloc_device(64) or {
		assert false, '${err}'
		return
	}
	d_o := cuda.malloc_device(64) or {
		assert false, '${err}'
		return
	}
	defer {
		cuda.free_device(d_m)
		cuda.free_device(d_a)
		cuda.free_device(d_b)
		cuda.free_device(d_o)
	}
	cuda.memset_async(d_m, 0, 64, m.streams.compute)
	cuda.memset_async(d_a, 0, 64, m.streams.compute)
	cuda.memset_async(d_b, 0, 64, m.streams.compute)
	rc_dma := dispatch.ext_dispatch_graph_dma(&dispatch.ExtGraphDmaArgs{
		mode:   2
		d_main: unsafe { &f32(d_m) }
		d_aux:  unsafe { &f32(d_a) }
		d_bg:   unsafe { &f32(d_b) }
		d_out:  unsafe { &f32(d_o) }
		n:      16
	}, m.streams.compute, m.streams.dma, m.streams.dma)
	assert rc_dma == 0

	// 8. ext_dispatch_qsa_kv (mode 0 no-op + mode 5 kv_swa_4warp_decode_f16)
	assert dispatch.ext_dispatch_qsa_kv(&dispatch.ExtQsaKvArgs{}, m.streams.compute) == 0
	d_sq := cuda.malloc_device(256) or {
		assert false, '${err}'
		return
	}
	d_sk := cuda.malloc_device(2048) or {
		assert false, '${err}'
		return
	}
	d_sv := cuda.malloc_device(2048) or {
		assert false, '${err}'
		return
	}
	d_so := cuda.malloc_device(256) or {
		assert false, '${err}'
		return
	}
	defer {
		cuda.free_device(d_sq)
		cuda.free_device(d_sk)
		cuda.free_device(d_sv)
		cuda.free_device(d_so)
	}
	cuda.memset_async(d_sq, 0, 256, m.streams.compute)
	cuda.memset_async(d_sk, 0, 2048, m.streams.compute)
	cuda.memset_async(d_sv, 0, 2048, m.streams.compute)
	rc_qsa := dispatch.ext_dispatch_qsa_kv(&dispatch.ExtQsaKvArgs{
		mode:        5
		q_in_f16:    d_sq
		k_in_f16:    d_sk
		v_in_f16:    d_sv
		out_f16:     d_so
		b:           1
		n_heads:     1
		n_kv_heads:  1
		head_dim:    64
		max_seq:     16
		seq_k:       8
		window_size: 8
		sm_scale:    f32(0.125)
	}, m.streams.compute)
	assert rc_qsa == 0

	// 9. ext_dispatch_gdn (mode 0 no-op + mode 4 gdn_per_key_channel_decay_pdl_f32)
	assert dispatch.ext_dispatch_gdn(&dispatch.ExtGdnArgs{}, m.streams.compute) == 0
	d_gs := cuda.malloc_device(1024) or {
		assert false, '${err}'
		return
	}
	d_gq := cuda.malloc_device(64) or {
		assert false, '${err}'
		return
	}
	d_gk := cuda.malloc_device(64) or {
		assert false, '${err}'
		return
	}
	d_gv := cuda.malloc_device(64) or {
		assert false, '${err}'
		return
	}
	d_gg := cuda.malloc_device(64) or {
		assert false, '${err}'
		return
	}
	d_gb := cuda.malloc_device(64) or {
		assert false, '${err}'
		return
	}
	d_gy := cuda.malloc_device(64) or {
		assert false, '${err}'
		return
	}
	defer {
		cuda.free_device(d_gs)
		cuda.free_device(d_gq)
		cuda.free_device(d_gk)
		cuda.free_device(d_gv)
		cuda.free_device(d_gg)
		cuda.free_device(d_gb)
		cuda.free_device(d_gy)
	}
	cuda.memset_async(d_gs, 0, 1024, m.streams.compute)
	cuda.memset_async(d_gq, 0, 64, m.streams.compute)
	cuda.memset_async(d_gk, 0, 64, m.streams.compute)
	cuda.memset_async(d_gv, 0, 64, m.streams.compute)
	cuda.memset_async(d_gg, 0, 64, m.streams.compute)
	cuda.memset_async(d_gb, 0, 64, m.streams.compute)
	rc_gdn := dispatch.ext_dispatch_gdn(&dispatch.ExtGdnArgs{
		mode:  4
		s:     unsafe { &f32(d_gs) }
		q_log: unsafe { &f32(d_gq) }
		k_log: unsafe { &f32(d_gk) }
		v_log: unsafe { &f32(d_gv) }
		g_log: unsafe { &f32(d_gg) }
		b_log: unsafe { &f32(d_gb) }
		y_out: unsafe { &f32(d_gy) }
		h:     1
		dk:    16
		dv:    16
	}, m.streams.compute)
	assert rc_gdn == 0

	// 10. ext_dispatch_ncm_vq (mode 0 no-op + mode 1 ncm_residual_vq_step_f16)
	assert dispatch.ext_dispatch_ncm_vq(&dispatch.ExtNcmVqArgs{}, m.streams.compute) == 0
	d_res := cuda.malloc_device(64) or {
		assert false, '${err}'
		return
	}
	d_cb := cuda.malloc_device(256) or {
		assert false, '${err}'
		return
	}
	d_oc := cuda.malloc_device(16) or {
		assert false, '${err}'
		return
	}
	d_oq := cuda.malloc_device(64) or {
		assert false, '${err}'
		return
	}
	defer {
		cuda.free_device(d_res)
		cuda.free_device(d_cb)
		cuda.free_device(d_oc)
		cuda.free_device(d_oq)
	}
	cuda.memset_async(d_res, 0, 64, m.streams.compute)
	cuda.memset_async(d_cb, 0, 256, m.streams.compute)
	rc_vq := dispatch.ext_dispatch_ncm_vq(&dispatch.ExtNcmVqArgs{
		mode:              1
		residual_in_f16:   d_res
		codebook_f16:      d_cb
		out_codes:         unsafe { &i32(d_oc) }
		out_quantized_f16: d_oq
		num_pos:           2
		codebook_size:     4
		dim:               16
	}, m.streams.compute)
	assert rc_vq == 0
	assert cuda.stream_synchronize(m.streams.compute) == 0
}

// 3. DFlash MLP fp8 encoding is resolved once at load/quantize, never re-read
// per forward call, and the E4M3 opt-in path still produces E4M3 weights.
fn test_dflash_mlp_fp8_encoding_resolved_across_env_change() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	tmp_base := gpucov4_temp_dir('dflash_enc') or {
		assert false, 'mkdir failed: ${err}'
		return
	}
	defer {
		os.rmdir_all(tmp_base) or {}
	}
	cfg_txt := '{"model_type":"dflash","num_hidden_layers":1,"hidden_size":4,"intermediate_size":4,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":4,"block_size":4,"target_layer_ids":[0]}'
	tiny_bf16 := gpucov4_u16_bytes([]u16{len: 16, init: u16(0x3f80)})
	req_names := [
		'fc.weight',
		'hidden_norm.weight',
		'norm.weight',
		'candidate_selector.hidden_projection.weight',
		'candidate_selector.predecessor_codebook',
		'candidate_selector.successor_codebook',
		'layers.0.input_layernorm.weight',
		'layers.0.post_attention_layernorm.weight',
		'layers.0.self_attn.q_proj.weight',
		'layers.0.self_attn.k_proj.weight',
		'layers.0.self_attn.v_proj.weight',
		'layers.0.self_attn.o_proj.weight',
		'layers.0.self_attn.q_norm.weight',
		'layers.0.self_attn.k_norm.weight',
		'layers.0.attention_conv.base_kernel',
		'layers.0.attention_conv.kernel_projection.weight',
		'layers.0.mlp_conv.base_kernel',
		'layers.0.mlp_conv.kernel_projection.weight',
		'layers.0.mlp.gate_proj.weight',
		'layers.0.mlp.up_proj.weight',
		'layers.0.mlp.down_proj.weight',
	]
	mut dir_i8 := os.join_path(tmp_base, 'int8')
	os.mkdir_all(dir_i8) or {
		assert false, 'mkdir int8 failed: ${err}'
		return
	}
	os.write_file(os.join_path(dir_i8, 'config.json'), cfg_txt) or {
		assert false, 'write dflash config failed: ${err}'
		return
	}
	mut tensors_i8 := []GpuCov4Tensor{cap: req_names.len}
	for tname in req_names {
		tensors_i8 << GpuCov4Tensor{
			name:  tname
			dtype: 'BF16'
			shape: [i64(4), 4]
			data:  tiny_bf16
		}
	}
	gpucov4_write_st(os.join_path(dir_i8, 'model.safetensors'), tensors_i8) or {
		assert false, 'write dflash safetensors failed: ${err}'
		return
	}
	// Default INT8 path: DFlashConfig.mlp_fp8_e4m3=false (zero os.getenv in prod) resolves to INT8 once.
	mut d_i8 := dflash.load_dflash_drafter(dir_i8, false) or {
		assert false, 'load_dflash_drafter int8 failed: ${err}'
		return
	}
	defer {
		d_i8.close()
	}
	d_i8.cfg = dflash.DFlashConfig{
		...d_i8.cfg
		mlp_fp8_e4m3: false
	}
	d_i8.load_gpu_weights(false) or {
		assert false, 'dflash load_gpu_weights int8 failed: ${err}'
		return
	}
	assert d_i8.mlp_fp8_encoding == .int8
	assert d_i8.mlp_fp8_encoding_resolved
	assert d_i8.mlp_fp8_weights_quantized
	assert d_i8.mlp_fp8_weight_encoding == .int8
	// 1.0 bf16 row quantized to signed INT8 with row scale ~1/127 => byte 127.
	mut q_i8 := [u8(0)]
	assert cuda.memcpy_sync(q_i8.data, d_i8.layers[0].gate_proj_fp8, 1,
		cuda.cuda_memcpy_device_to_host) == 0
	assert q_i8[0] == u8(127)

	// Flip cfg AFTER quantize: stored encoding, weight bytes, and
	// the graph key source stay INT8; the forward mismatch guard rejects E4M3.
	d_i8.cfg = dflash.DFlashConfig{
		...d_i8.cfg
		mlp_fp8_e4m3: true
	}
	assert d_i8.mlp_fp8_encoding == .int8
	assert d_i8.mlp_fp8_weight_encoding == .int8
	mut q_i8_after := [u8(0)]
	assert cuda.memcpy_sync(q_i8_after.data, d_i8.layers[0].gate_proj_fp8, 1,
		cuda.cuda_memcpy_device_to_host) == 0
	assert q_i8_after[0] == u8(127)
	mut rejected := false
	d_i8.set_mlp_fp8_encoding(.e4m3) or { rejected = true }
	assert rejected
	assert d_i8.mlp_fp8_encoding == .int8

	// E4M3 opt-in path: mlp_fp8_e4m3=true at load resolves to E4M3 and quantizes E4M3 rows.
	mut dir_fp8 := os.join_path(tmp_base, 'e4m3')
	os.mkdir_all(dir_fp8) or {
		assert false, 'mkdir e4m3 failed: ${err}'
		return
	}
	os.write_file(os.join_path(dir_fp8, 'config.json'), cfg_txt) or {
		assert false, 'write dflash config failed: ${err}'
		return
	}
	gpucov4_write_st(os.join_path(dir_fp8, 'model.safetensors'), tensors_i8) or {
		assert false, 'write dflash safetensors failed: ${err}'
		return
	}
	mut d_fp8 := dflash.load_dflash_drafter(dir_fp8, false) or {
		assert false, 'load_dflash_drafter e4m3 failed: ${err}'
		return
	}
	defer {
		d_fp8.close()
	}
	d_fp8.cfg = dflash.DFlashConfig{
		...d_fp8.cfg
		mlp_fp8_e4m3: true
	}
	d_fp8.load_gpu_weights(false) or {
		assert false, 'dflash load_gpu_weights e4m3 failed: ${err}'
		return
	}
	assert d_fp8.mlp_fp8_encoding == .e4m3
	assert d_fp8.mlp_fp8_weights_quantized
	assert d_fp8.mlp_fp8_weight_encoding == .e4m3
	// 1.0 bf16 row quantized to E4M3 with row scale ~1/448 => E4M3 448 = 0x7e.
	mut q_fp8 := [u8(0)]
	assert cuda.memcpy_sync(q_fp8.data, d_fp8.layers[0].gate_proj_fp8, 1,
		cuda.cuda_memcpy_device_to_host) == 0
	assert q_fp8[0] == u8(0x7e)
	// Changing cfg after quantize still keeps E4M3 state.
	d_fp8.cfg = dflash.DFlashConfig{
		...d_fp8.cfg
		mlp_fp8_e4m3: false
	}
	assert d_fp8.mlp_fp8_encoding == .e4m3
	assert d_fp8.mlp_fp8_weight_encoding == .e4m3
}
