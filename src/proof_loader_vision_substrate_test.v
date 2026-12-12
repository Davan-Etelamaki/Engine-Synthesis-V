module main

import config
import cuda
import encoding.binary
import loader
import math
import model
import multimodal
import os
import planner
import substrate
import time

// ============================================================================
// Helpers for Synthetic Safetensors Construction (Temp Dir Cleaned via defer)
// ============================================================================

struct Cov4TensorSpec {
	name  string
	dtype string
	shape []i64
	data  []u8
}

fn cov4_write_safetensors(path string, tensors []Cov4TensorSpec, metadata map[string]string) ! {
	mut hdr := '{'
	mut first := true
	if metadata.len > 0 {
		hdr += '"__metadata__":{'
		mut mfirst := true
		for k, v in metadata {
			if !mfirst {
				hdr += ','
			}
			mfirst = false
			hdr += '"${k}":"${v}"'
		}
		hdr += '}'
		first = false
	}
	mut offset := u64(0)
	for t in tensors {
		if !first {
			hdr += ','
		}
		first = false
		mut shape_s := '['
		for si, d in t.shape {
			if si > 0 {
				shape_s += ','
			}
			shape_s += '${d}'
		}
		shape_s += ']'
		end_off := offset + u64(t.data.len)
		hdr += '"${t.name}":{"dtype":"${t.dtype}","shape":${shape_s},"data_offsets":[${offset},${end_off}]}'
		offset = end_off
	}
	hdr += '}'
	hdr_bytes := hdr.bytes()
	mut out := []u8{cap: 8 + hdr_bytes.len + int(offset)}
	mut len_buf := []u8{len: 8}
	binary.little_endian_put_u64(mut len_buf, u64(hdr_bytes.len))
	out << len_buf
	out << hdr_bytes
	for t in tensors {
		out << t.data
	}
	os.write_file_array(path, out)!
}

fn cov4_u16_le_bytes(vals []u16) []u8 {
	mut out := []u8{len: vals.len * 2}
	for i, v in vals {
		out[i * 2] = u8(v & 0xff)
		out[i * 2 + 1] = u8((v >> 8) & 0xff)
	}
	return out
}

fn cov4_i64_le_bytes(vals []i64) []u8 {
	mut out := []u8{len: vals.len * 8}
	for i, v in vals {
		binary.little_endian_put_u64(mut out[i * 8..i * 8 + 8], u64(v))
	}
	return out
}

fn cov4_f32_le_bytes(vals []f32) []u8 {
	mut out := []u8{len: vals.len * 4}
	for i, v in vals {
		binary.little_endian_put_u32(mut out[i * 4..i * 4 + 4], math.f32_bits(v))
	}
	return out
}

fn cov4_make_temp_dir(tag string) !string {
	dir := os.join_path(os.temp_dir(), 'esv_cov4_${tag}_${os.getpid()}_${time.now().unix_nano()}')
	os.mkdir_all(dir)!
	return dir
}

// ============================================================================
// 1. src/loader/flat_image.v: q4bin_crc32c, release_handle
// ============================================================================

fn test_flat_image_crc32c_and_release_handle() {
	// Standard Castagnoli CRC32C check value for ASCII "123456789" is 0xe3069283.
	vec := '123456789'.bytes()
	crc := loader.q4bin_crc32c(vec)
	assert crc == u32(0xe3069283), 'expected Castagnoli CRC32C 0xe3069283, got 0x${crc:08x}'
	assert loader.q4bin_crc32c([]u8{}) == u32(0)

	// 1-bit flip sabotage must change CRC32C.
	mut sabotaged := vec.clone()
	sabotaged[4] ^= u8(0x01)
	assert loader.q4bin_crc32c(sabotaged) != crc

	// WeightKeeperRegistry: register -> acquire -> release_handle -> miss.
	mut reg := loader.new_weight_keeper_registry()
	fp := '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef'
	reg.register_handle(loader.WeightKeeperHandle{
		model_fingerprint: fp
		vmm_fd:            42
		total_bytes:       4096
		num_tensors:       2
		generation:        1
	}) or { assert false, 'register_handle failed: ${err}' }
	warm := reg.acquire_warm(fp) or {
		assert false, 'expected warm handle hit'
		return
	}
	assert warm.vmm_fd == 42
	assert reg.release_handle(fp) == true
	assert reg.release_handle(fp) == false
	assert reg.acquire_warm(fp) == none
}

// ============================================================================
// 2. src/loader/gguf_quant_ext.v: quant_format_spec, quant_format_from_ggml_id,
//    rans256_build_cdf, bf16_to_f32
// ============================================================================

fn test_gguf_quant_ext_specs_rans_and_bf16() {
	// quant_format_spec + quant_format_from_ggml_id bijection over all declared specs.
	all_specs := loader.all_quant_format_specs()
	assert all_specs.len >= 30
	for sp in all_specs {
		got_spec := loader.quant_format_spec(sp.format)
		assert got_spec.format == sp.format
		assert got_spec.ggml_type_id == sp.ggml_type_id
		assert got_spec.block_size == sp.block_size
		assert got_spec.type_bytes == sp.type_bytes
		from_id := loader.quant_format_from_ggml_id(sp.ggml_type_id) or {
			assert false, 'quant_format_from_ggml_id(${sp.ggml_type_id}) failed: ${err}'
			return
		}
		assert from_id == sp.format
	}
	// Unknown GGML ID must error.
	if _ := loader.quant_format_from_ggml_id(99999) {
		assert false, 'expected error for unknown ggml id 99999'
	}

	// rans256_build_cdf: zero table errors; valid table sums to 1<<12 (4096), monotone, roundtrip exact.
	zero_freq := [256]u32{}
	if _, _ := loader.rans256_build_cdf(zero_freq) {
		assert false, 'expected error for all-zero rANS frequency table'
	}
	mut raw_freq := [256]u32{}
	raw_freq[0] = 500
	raw_freq[1] = 200
	raw_freq[65] = 150
	raw_freq[127] = 100
	raw_freq[255] = 50
	norm_freq, cdf := loader.rans256_build_cdf(raw_freq) or {
		assert false, 'rans256_build_cdf failed: ${err}'
		return
	}
	assert cdf[0] == 0
	assert cdf[256] == u32(1 << 12)
	mut sum_f := u32(0)
	for i := 0; i < 256; i++ {
		assert cdf[i + 1] >= cdf[i]
		assert cdf[i + 1] - cdf[i] == norm_freq[i]
		sum_f += norm_freq[i]
	}
	assert sum_f == u32(1 << 12)

	// Bit-exact encode/decode roundtrip using the same frequency table.
	mut syms := []u8{cap: 64}
	alphabet := [u8(0), 1, 65, 127, 255]
	for i := 0; i < 64; i++ {
		syms << alphabet[(i * 7 + 3) % alphabet.len]
	}
	enc := loader.rans256_encode_symbols(syms, raw_freq) or {
		assert false, 'rans256_encode_symbols failed: ${err}'
		return
	}
	dec := loader.rans256_decode_symbols(enc, raw_freq, syms.len) or {
		assert false, 'rans256_decode_symbols failed: ${err}'
		return
	}
	assert dec == syms

	// bf16_to_f32: exact IEEE-754 bit-cast for +0, -0, 1.0, -3.5, +Inf, -Inf, NaN.
	assert math.f32_bits(loader.bf16_to_f32(0x0000)) == u32(0x00000000)
	assert math.f32_bits(loader.bf16_to_f32(0x8000)) == u32(0x80000000)
	assert loader.bf16_to_f32(0x3f80) == f32(1.0)
	assert loader.bf16_to_f32(0xc060) == f32(-3.5)
	assert math.is_inf(f64(loader.bf16_to_f32(0x7f80)), 1)
	assert math.is_inf(f64(loader.bf16_to_f32(0xff80)), -1)
	assert math.is_nan(f64(loader.bf16_to_f32(0x7fc0)))
}

// ============================================================================
// 3. src/loader/gpu_loader.v: ALL 15 missing pub fns (CPU dry_run + math/layout)
// ============================================================================

fn test_gpu_loader_arena_and_shard_loader_cpu() {
	// align_up
	assert loader.align_up(0, 256) == 0
	assert loader.align_up(1, 256) == 256
	assert loader.align_up(256, 256) == 256
	assert loader.align_up(257, 256) == 512
	assert loader.align_up(4095, 4096) == 4096

	// new_arena_allocator + reserve + OOM boundary (arena_align = 2 MiB)
	mut plan := loader.new_arena_allocator(16 * 1024 * 1024)
	r_w := plan.reserve('weights', 16 * 1024) or {
		assert false, 'reserve weights failed: ${err}'
		return
	}
	assert r_w.offset == 0
	r_p := plan.reserve('moe_ptr_tables', 8 * 1024) or {
		assert false, 'reserve moe_ptr_tables failed: ${err}'
		return
	}
	assert r_p.offset % 4096 == 0
	r_kv := plan.reserve('kv_pool_nvfp4', 8 * 1024) or {
		assert false, 'reserve kv_pool failed: ${err}'
		return
	}
	assert r_kv.size == 8 * 1024
	if _ := plan.reserve('overflow', 32 * 1024 * 1024) {
		assert false, 'expected arena OOM error'
	}

	// allocate_device_arena (dry_run=true), region_ptr, can_grow_dynamic_arena, reallocate_dynamic
	mut arena := loader.allocate_device_arena(plan, true) or {
		assert false, 'allocate_device_arena(dry_run=true) failed: ${err}'
		return
	}
	defer {
		arena.free()
	}
	assert arena.dry_run == true
	assert arena.region_ptr('weights') != none
	assert arena.region_ptr('moe_ptr_tables') != none
	assert arena.region_ptr('nonexistent_region') == none
	assert arena.can_grow_dynamic_arena(0) == true
	assert arena.can_grow_dynamic_arena(64 * 1024) == true
	assert arena.can_grow_dynamic_arena(32 * 1024 * 1024) == false

	arena.reallocate_dynamic(32 * 1024, 16 * 1024, 8 * 1024) or {
		assert false, 'reallocate_dynamic failed: ${err}'
	}
	assert arena.region_ptr('kv_pool_nvfp4') != none
	assert arena.region_ptr('sealkv_fp16_sink_tail') != none
	assert arena.region_ptr('gdn_base_and_stage') != none

	// Build a tiny synthetic safetensors file to exercise ShardLoader host/quant/stage paths.
	tmp_dir := cov4_make_temp_dir('gpu_loader') or {
		assert false, 'mkdir failed: ${err}'
		return
	}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	os.write_file(os.join_path(tmp_dir, 'config.json'), '{"model_type":"qwen3","num_hidden_layers":1,"hidden_size":16}') or {
		assert false, 'write config.json failed: ${err}'
		return
	}
	shard_path := os.join_path(tmp_dir, 'model.safetensors')
	// F16 tensor: 1.0 (0x3c00), -2.0 (0xc000), 0.5 (0x3800), 0.0 (0x0000)
	f16_vals := [u16(0x3c00), 0xc000, 0x3800, 0x0000]
	// BF16 tensor: 1.0 (0x3f80), -3.5 (0xc060)
	bf16_vals := [u16(0x3f80), 0xc060]
	// NVFP4 global scale = 2.5
	gs_bytes := cov4_f32_le_bytes([f32(2.5)])
	cov4_write_safetensors(shard_path, [
		Cov4TensorSpec{
			name:  'layer0.f16_w.weight'
			dtype: 'F16'
			shape: [i64(2), 2]
			data:  cov4_u16_le_bytes(f16_vals)
		},
		Cov4TensorSpec{
			name:  'layer0.bf16_v'
			dtype: 'BF16'
			shape: [i64(2)]
			data:  cov4_u16_le_bytes(bf16_vals)
		},
		Cov4TensorSpec{
			name:  'layer0.bad_f32'
			dtype: 'F32'
			shape: [i64(1)]
			data:  cov4_f32_le_bytes([f32(1.0)])
		},
		Cov4TensorSpec{
			name:  'layer0.nv.weight_packed'
			dtype: 'U8'
			shape: [i64(8)]
			data:  []u8{len: 8, init: u8(0x33)}
		},
		Cov4TensorSpec{
			name:  'layer0.nv.weight_scale'
			dtype: 'U8'
			shape: [i64(2)]
			data:  [u8(0x38), 0x38]
		},
		Cov4TensorSpec{
			name:  'layer0.nv.weight_global_scale'
			dtype: 'F32'
			shape: [i64(1)]
			data:  gs_bytes
		},
	], map[string]string{}) or {
		assert false, 'write safetensors failed: ${err}'
		return
	}
	manifest := loader.load_model_manifest(tmp_dir) or {
		assert false, 'load_model_manifest failed: ${err}'
		return
	}
	mut sl := loader.new_shard_loader(manifest, &arena, true)
	defer {
		sl.cleanup()
	}
	sp := cuda.StreamPair{}

	// flush_staging (no-op at 0, resets staging_off when >0 in dry_run)
	sl.flush_staging(&sp) or { assert false, 'flush_staging failed: ${err}' }

	// stage_loc_to_device + dedup cache hit
	loc_f16 := manifest.find_tensor('layer0.f16_w.weight') or {
		assert false, 'missing layer0.f16_w.weight'
		return
	}
	p1 := sl.stage_loc_to_device(loc_f16, &sp) or {
		assert false, 'stage_loc_to_device failed: ${err}'
		return
	}
	p2 := sl.stage_loc_to_device(loc_f16, &sp) or {
		assert false, 'stage_loc_to_device cached failed: ${err}'
		return
	}
	assert p1 == p2
	assert sl.loaded_count == 1

	// alloc_ptr_table + alloc_u8_table
	ptrs_dev := sl.alloc_ptr_table([p1, p2], &sp) or {
		assert false, 'alloc_ptr_table failed: ${err}'
		return
	}
	assert voidptr(ptrs_dev) != unsafe { nil }
	u8_dev := sl.alloc_u8_table([u8(4), 4, 8, 8], &sp) or {
		assert false, 'alloc_u8_table failed: ${err}'
		return
	}
	assert voidptr(u8_dev) != unsafe { nil }
	assert u64(voidptr(u8_dev)) > u64(voidptr(ptrs_dev))

	// load_host_f16_tensor (F16 exact + BF16->F16 conversion)
	host_f16 := sl.load_host_f16_tensor('layer0.f16_w') or {
		assert false, 'load_host_f16_tensor F16 failed: ${err}'
		return
	}
	assert host_f16 == f16_vals
	host_bf16_as_f16 := sl.load_host_f16_tensor('layer0.bf16_v') or {
		assert false, 'load_host_f16_tensor BF16 failed: ${err}'
		return
	}
	assert host_bf16_as_f16.len == 2
	assert host_bf16_as_f16[0] == u16(0x3c00) // 1.0 in f16
	assert host_bf16_as_f16[1] == u16(0xc300) // -3.5 in f16

	// load_widened_f32 (BF16 exact, F16 exact, unsupported F32 errors)
	w_bf16 := sl.load_widened_f32('layer0.bf16_v') or {
		assert false, 'load_widened_f32 BF16 failed: ${err}'
		return
	}
	assert w_bf16.len == 2
	assert w_bf16[0] == f32(1.0)
	assert w_bf16[1] == f32(-3.5)
	w_f16 := sl.load_widened_f32('layer0.f16_w') or {
		assert false, 'load_widened_f32 F16 failed: ${err}'
		return
	}
	assert w_f16 == [f32(1.0), -2.0, 0.5, 0.0]
	if _ := sl.load_widened_f32('layer0.bad_f32') {
		assert false, 'expected unsupported dtype error for F32'
	}

	// load_quant_tensor (NVFP4 with global_scale + missing error)
	qt := sl.load_quant_tensor('layer0.nv', &sp) or {
		assert false, 'load_quant_tensor NVFP4 failed: ${err}'
		return
	}
	assert qt.fmt == .nvfp4
	assert math.abs(f64(qt.global_sc) - 2.5) < 1e-6
	assert qt.scale_ptr != unsafe { nil }
	if _ := sl.load_quant_tensor('layer0.does_not_exist', &sp) {
		assert false, 'expected error for missing quant tensor'
	}

	// new_moe_prefetch_queue + enqueue + drain_ready + stats
	mut pq := loader.new_moe_prefetch_queue(16)
	pq.enqueue(0, 3, 1024, 4096)
	pq.enqueue(0, 7, 5120, 2048)
	enq_cnt, bytes_staged := pq.stats()
	assert enq_cnt == 2
	assert bytes_staged == 6144
	assert pq.drain_ready() == 2
	assert pq.drain_ready() == 0
	assert pq.drained_count == 2
}

// ============================================================================
// 4. src/loader/safetensors.v: ALL 25 missing pub fns + corrupt header sabotage
// ============================================================================

fn test_safetensors_manifest_quant_ple_and_sabotage() {
	tmp_dir := cov4_make_temp_dir('safetensors') or {
		assert false, 'mkdir failed: ${err}'
		return
	}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	// Write config.json for load_model_config + kv_layer_count + gdn_layer_count + gdn_state_strides.
	cfg_json := '{
		"architectures": ["Qwen3NextForCausalLM"],
		"model_type": "qwen3_next",
		"num_hidden_layers": 8,
		"num_attention_heads": 16,
		"num_key_value_heads": 4,
		"head_dim": 128,
		"hidden_size": 1024,
		"full_attention_interval": 4,
		"linear_num_key_heads": 8,
		"linear_num_value_heads": 16,
		"linear_key_head_dim": 64,
		"linear_value_head_dim": 64,
		"linear_conv_kernel_dim": 4,
		"mtp_num_hidden_layers": 1,
		"vocab_size": 32000
	}'
	os.write_file(os.join_path(tmp_dir, 'config.json'), cfg_json) or {
		assert false, 'write config.json failed: ${err}'
		return
	}
	cfg := loader.load_model_config(tmp_dir) or {
		assert false, 'load_model_config failed: ${err}'
		return
	}
	// 8 layers with interval 4 => 2 full_attention + 1 MTP = 3 kv layers; 6 gdn layers.
	assert cfg.kv_layer_count() == 3
	assert cfg.gdn_layer_count() == 6
	conv_stride, ssm_stride := cfg.gdn_state_strides()
	expected_ch := u64(2 * 8 * 64 + 16 * 64)
	assert conv_stride == expected_ch * 4 * 2
	assert ssm_stride == u64(16) * 64 * 64 * 4

	// Write main model shard with EXL3, NVFP4, BF16 tensors.
	main_shard := os.join_path(tmp_dir, 'model-00001-of-00001.safetensors')
	cov4_write_safetensors(main_shard, [
		Cov4TensorSpec{
			name:  'model.layers.0.q_proj.trellis'
			dtype: 'U16'
			shape: [i64(1), 1, 64]
			data:  []u8{len: 128, init: u8(0x11)}
		},
		Cov4TensorSpec{
			name:  'model.layers.0.q_proj.suh'
			dtype: 'F16'
			shape: [i64(16)]
			data:  []u8{len: 32, init: u8(0x00)}
		},
		Cov4TensorSpec{
			name:  'model.layers.0.q_proj.mcg'
			dtype: 'U8'
			shape: [i64(1)]
			data:  [u8(1)]
		},
		Cov4TensorSpec{
			name:  'model.layers.0.k_proj.weight_packed'
			dtype: 'U8'
			shape: [i64(16)]
			data:  []u8{len: 16, init: u8(0x22)}
		},
		Cov4TensorSpec{
			name:  'model.layers.0.k_proj.weight_global_scale'
			dtype: 'F32'
			shape: [i64(1)]
			data:  cov4_f32_le_bytes([f32(4.25)])
		},
		Cov4TensorSpec{
			name:  'model.layers.0.norm.weight'
			dtype: 'BF16'
			shape: [i64(4)]
			data:  cov4_u16_le_bytes([u16(0x3f80), 0x4000, 0x4040, 0x4080])
		},
	], map[string]string{}) or {
		assert false, 'write main shard failed: ${err}'
		return
	}

	// Write synthetic PLE shard (ngram_embedding.safetensors) with raw BF16 rows so all PLE methods run cleanly.
	ple_path := os.join_path(tmp_dir, 'ngram_embedding.safetensors')
	// ngram_size=3, heads_per_ngram=2 => num_heads=4; head_dim=4; 8 rows total across 2 shards (4 rows each).
	mut shard0_u16 := []u16{cap: 16}
	mut shard1_u16 := []u16{cap: 16}
	for r := 0; r < 4; r++ {
		for d := 0; d < 4; d++ {
			shard0_u16 << loader.f32_to_bf16(f32(r + 1) + f32(d) * 0.25)
			shard1_u16 << loader.f32_to_bf16(f32(r + 5) + f32(d) * 0.25)
		}
	}
	cov4_write_safetensors(ple_path, [
		Cov4TensorSpec{
			name:  'model.ple.head_offsets'
			dtype: 'I64'
			shape: [i64(4)]
			data:  cov4_i64_le_bytes([i64(0), 2, 4, 6])
		},
		Cov4TensorSpec{
			name:  'model.ple.head_vocab_sizes'
			dtype: 'I64'
			shape: [i64(4)]
			data:  cov4_i64_le_bytes([i64(2), 2, 2, 2])
		},
		Cov4TensorSpec{
			name:  'model.ple.layer_multipliers'
			dtype: 'I64'
			shape: [i64(3)]
			data:  cov4_i64_le_bytes([i64(3), 5, 7])
		},
		Cov4TensorSpec{
			name:  'model.ple.shard_0.weight'
			dtype: 'BF16'
			shape: [i64(4), 4]
			data:  cov4_u16_le_bytes(shard0_u16)
		},
		Cov4TensorSpec{
			name:  'model.ple.shard_1.weight'
			dtype: 'BF16'
			shape: [i64(4), 4]
			data:  cov4_u16_le_bytes(shard1_u16)
		},
	], map[string]string{}) or {
		assert false, 'write ple shard failed: ${err}'
		return
	}

	manifest := loader.load_model_manifest(tmp_dir) or {
		assert false, 'load_model_manifest failed: ${err}'
		return
	}
	// build_tensor_index, find_tensor, find_tensors_prefix, read_tensor_bytes
	idx := manifest.build_tensor_index()
	assert idx.len >= 11
	assert manifest.find_tensor('model.layers.0.norm.weight') != none
	assert manifest.find_tensor('model.layers.99.missing') == none
	pref := manifest.find_tensors_prefix('model.layers.0.q_proj.')
	assert pref.len == 3
	norm_bytes := manifest.read_tensor_bytes('model.layers.0.norm.weight') or {
		assert false, 'read_tensor_bytes failed: ${err}'
		return
	}
	assert norm_bytes.len == 8
	assert binary.little_endian_u16(norm_bytes[0..2]) == u16(0x3f80)

	// resolve_quant_tensor_meta + resolve_quant_tensor
	qm_exl3 := manifest.resolve_quant_tensor_meta('model.layers.0.q_proj') or {
		assert false, 'resolve_quant_tensor_meta EXL3 failed'
		return
	}
	assert qm_exl3.fmt == .exl3
	assert qm_exl3.bits_per_weight == 4
	assert qm_exl3.codebook_id == 1

	qm_nv := manifest.resolve_quant_tensor_meta('model.layers.0.k_proj') or {
		assert false, 'resolve_quant_tensor_meta NVFP4 failed'
		return
	}
	assert qm_nv.fmt == .nvfp4
	assert qm_nv.global_scale == f32(1.0) // meta doesn't read file bytes

	q_nv := manifest.resolve_quant_tensor('model.layers.0.k_proj') or {
		assert false, 'resolve_quant_tensor NVFP4 failed'
		return
	}
	assert math.abs(f64(q_nv.global_scale) - 4.25) < 1e-6

	// PLE Table lifecycle: load_ple_metadata, preload_ram, markov, vram_hot, shard_row_offset,
	// fetch_shard_row, read_row_bytes, prefetch_next, dequant_trellis_row_f32, shard_row_ptr,
	// dequant_shard_row_into, ple_advise_rows_ptr, ple_advise_rows.
	ple_sf := loader.open_safetensors_header(ple_path) or {
		assert false, 'open_safetensors_header ple failed: ${err}'
		return
	}
	mut pt := loader.new_ple_table(ple_path, ple_sf.data_offset, 16, true)
	defer {
		pt.close()
	}
	pt.load_ple_metadata(&manifest, 3, 2, 16, 248044) or {
		assert false, 'load_ple_metadata failed: ${err}'
		return
	}
	assert pt.metadata_loaded == true
	assert pt.raw_bf16 == true
	assert pt.total_rows == 8
	assert pt.rows_per_shard == 4

	advised := pt.preload_ram()
	assert advised == 2

	// Markov predictor: update_markov + predict_top4 + prefetch_next
	pt.update_markov(1, 3)
	pt.update_markov(1, 3)
	pt.update_markov(1, 2)
	pt.update_markov(1, 4)
	pt.update_markov(1, 5)
	pt.update_markov(1, 6)
	top4 := pt.predict_top4(1)
	assert top4.len == 4
	assert top4[0] == u32(3)
	prefetched := pt.prefetch_next(1, pt.row_bytes)
	assert prefetched > 0

	// is_vram_hot + promote_to_vram_hot
	assert pt.is_vram_hot(2) == false
	dummy_val := u64(0xdeadbeef)
	pt.promote_to_vram_hot(2, voidptr(&dummy_val))
	assert pt.is_vram_hot(2) == true

	// shard_row_offset (valid + out-of-range error)
	s0, l0, off0 := pt.shard_row_offset(0) or {
		assert false, 'shard_row_offset(0) failed: ${err}'
		return
	}
	assert s0 == 0 && l0 == 0
	s1, l1, _ := pt.shard_row_offset(5) or {
		assert false, 'shard_row_offset(5) failed: ${err}'
		return
	}
	assert s1 == 1 && l1 == 1
	if _, _, _ := pt.shard_row_offset(99) {
		assert false, 'expected out-of-range error for row 99'
	}

	// read_row_bytes + fetch_shard_row + dequant_trellis_row_f32
	raw_row0 := pt.read_row_bytes(off0, pt.row_bytes) or {
		assert false, 'read_row_bytes failed: ${err}'
		return
	}
	assert raw_row0.len == 8
	fetched_row5 := pt.fetch_shard_row(5) or {
		assert false, 'fetch_shard_row(5) failed: ${err}'
		return
	}
	deq5 := pt.dequant_trellis_row_f32(fetched_row5, 0)
	assert deq5.len == 4
	assert math.abs(f64(deq5[0]) - 6.0) < 1e-3
	assert math.abs(f64(deq5[3]) - 6.75) < 1e-3

	// shard_row_ptr + dequant_shard_row_into
	mut fb := []u8{len: pt.row_bytes}
	rptr := pt.shard_row_ptr(5, fb.data, fb.len) or {
		assert false, 'shard_row_ptr(5) failed'
		return
	}
	assert rptr != unsafe { nil }
	mut dst_f16 := []u16{len: 4}
	mut dst_f32 := []f32{len: 4}
	mut stream_buf := []u32{len: 4}
	mut sym_buf := []u32{len: 4}
	pt.dequant_shard_row_into(5, 0, dst_f16.data, dst_f32.data, mut fb, mut stream_buf, mut sym_buf)
	assert math.abs(f64(dst_f32[0]) - 6.0) < 1e-3
	assert math.abs(f64(dst_f32[3]) - 6.75) < 1e-3
	assert dst_f16[0] != 0

	// ple_advise_rows_ptr + ple_advise_rows
	adv_ids := [i64(5), 0, 7, 2]
	pt.ple_advise_rows_ptr(unsafe { &i64(adv_ids.data) }, 0, adv_ids.len)
	pt.ple_advise_rows(adv_ids)

	// Corrupted safetensors header sabotage!
	bad_path := os.join_path(tmp_dir, 'corrupt.safetensors')
	// Header claims 999999 bytes but file is only 16 bytes.
	mut bad_buf := []u8{len: 16}
	binary.little_endian_put_u64(mut bad_buf[0..8], u64(999999))
	os.write_file_array(bad_path, bad_buf) or {
		assert false, 'write corrupt file failed: ${err}'
		return
	}
	if _ := loader.open_safetensors_header(bad_path) {
		assert false, 'expected open_safetensors_header to fail on truncated/corrupt header'
	}
}

// ============================================================================
// 5. src/multimodal/vision.v: ALL 20 missing pub fns
// ============================================================================

fn test_multimodal_vision_all_missing_pub_fns() {
	tmp_dir := cov4_make_temp_dir('vision') or {
		assert false, 'mkdir failed: ${err}'
		return
	}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	os.write_file(os.join_path(tmp_dir, 'config.json'), '{"model_type":"qwen3_vl","num_hidden_layers":1,"hidden_size":16}') or {
		assert false, 'write config.json failed: ${err}'
		return
	}
	shard_path := os.join_path(tmp_dir, 'vision.safetensors')
	cov4_write_safetensors(shard_path, [
		Cov4TensorSpec{
			name:  'model.visual.patch_embed.proj.weight'
			dtype: 'F16'
			shape: [i64(4), 4]
			data:  []u8{len: 32, init: u8(0x01)}
		},
		Cov4TensorSpec{
			name:  'model.visual.blocks.0.attn.qkv.weight'
			dtype: 'F16'
			shape: [i64(4), 4]
			data:  []u8{len: 32, init: u8(0x02)}
		},
		Cov4TensorSpec{
			name:  'model.visual.blocks.2.mlp.fc1.weight'
			dtype: 'F16'
			shape: [i64(4), 4]
			data:  []u8{len: 32, init: u8(0x03)}
		},
		Cov4TensorSpec{
			name:  'model.visual.merger.proj.weight'
			dtype: 'F16'
			shape: [i64(4), 4]
			data:  []u8{len: 32, init: u8(0x04)}
		},
		Cov4TensorSpec{
			name:  'model.layers.0.self_attn.q_proj.weight'
			dtype: 'F16'
			shape: [i64(4), 4]
			data:  []u8{len: 32, init: u8(0x05)}
		},
	], map[string]string{}) or {
		assert false, 'write vision safetensors failed: ${err}'
		return
	}
	manifest := loader.load_model_manifest(tmp_dir) or {
		assert false, 'load_model_manifest failed: ${err}'
		return
	}

	// build_vision_tensor_index, has_vision, find_tensor
	vidx := multimodal.build_vision_tensor_index(manifest)
	assert vidx.has_vision() == true
	assert vidx.num_vision_blocks == 3
	assert vidx.total_vision_bytes == 128
	assert vidx.find_tensor('model.visual.patch_embed.proj.weight') != none
	assert vidx.find_tensor('model.layers.0.self_attn.q_proj.weight') == none

	empty_vidx := multimodal.build_vision_tensor_index(loader.ModelManifest{})
	assert empty_vidx.has_vision() == false

	// MultimodalCache: get_image_tokens, get_image_ptr, register_sha256, get_embeds_by_sha256
	// Prove zero cross-image cache bleed!
	mut cache := multimodal.new_multimodal_cache(multimodal.ImagePatchConfig{
		enabled:         true
		sysmem_cache_mb: 16
	})
	hash_a := u64(0x1111222233334444)
	hash_b := u64(0x5555666677778888)
	ptr_a := voidptr(&hash_a)
	ptr_b := voidptr(&hash_b)
	cache.insert_image(hash_a, 12, ptr_a, 64)
	cache.insert_image(hash_b, 24, ptr_b, 128)
	assert (cache.get_image_tokens(hash_a) or { -1 }) == 12
	assert (cache.get_image_tokens(hash_b) or { -1 }) == 24
	assert cache.get_image_tokens(u64(0x9999)) == none
	assert (cache.get_image_ptr(hash_a) or { unsafe { nil } }) == ptr_a
	assert (cache.get_image_ptr(hash_b) or { unsafe { nil } }) == ptr_b
	assert cache.get_image_ptr(u64(0x9999)) == none

	tok_a := multimodal.EncodedImageTokens{
		embeds_f16:  [u16(0x3c00), 0x4000]
		num_tokens:  1
		hidden_size: 2
		img_hash:    hash_a
	}
	tok_b := multimodal.EncodedImageTokens{
		embeds_f16:  [u16(0xc000), 0x3800]
		num_tokens:  1
		hidden_size: 2
		img_hash:    hash_b
	}
	cache.insert_embeds(hash_a, tok_a)
	cache.insert_embeds(hash_b, tok_b)
	sha_a := 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
	sha_b := 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb'
	cache.register_sha256(sha_a, hash_a)
	cache.register_sha256(sha_b.to_upper(), hash_b)
	got_a := cache.get_embeds_by_sha256(sha_a) or {
		assert false, 'expected sha_a hit'
		return
	}
	got_b := cache.get_embeds_by_sha256(sha_b) or {
		assert false, 'expected sha_b hit'
		return
	}
	assert got_a.img_hash == hash_a && got_a.embeds_f16 == tok_a.embeds_f16
	assert got_b.img_hash == hash_b && got_b.embeds_f16 == tok_b.embeds_f16
	assert got_a.embeds_f16 != got_b.embeds_f16 // zero cross-image cache bleed
	assert cache.get_embeds_by_sha256('short') == none

	// effective_min_max_pixels
	min_p, max_p := multimodal.effective_min_max_pixels(multimodal.VisionModelConfig{
		patch_size:         16
		spatial_merge_size: 2
		min_pixels:         4096
		max_pixels:         99999999
		max_tokens:         100
	})
	assert max_p == 100 * 32 * 32
	assert min_p == 4096

	// bf16_bits_to_f32
	assert multimodal.bf16_bits_to_f32(0x3f80) == f32(1.0)
	assert multimodal.bf16_bits_to_f32(0xc000) == f32(-2.0)

	// video_sequence_hash (order-sensitive and fps-sensitive)
	vh1 := multimodal.video_sequence_hash([u64(10), 20], f32(2.0))
	vh2 := multimodal.video_sequence_hash([u64(20), 10], f32(2.0))
	vh3 := multimodal.video_sequence_hash([u64(10), 20], f32(4.0))
	assert vh1 != vh2
	assert vh1 != vh3

	// format_video_timestamp_tag
	assert multimodal.format_video_timestamp_tag(f32(0.0)) == '<0.0 s>'
	assert multimodal.format_video_timestamp_tag(f32(12.34)) == '<12.3 s>'
	assert multimodal.format_video_timestamp_tag(f32(1.96)) == '<2.0 s>'

	// composite_rgba_ptr_checkerboard: exact alpha blending on 2x2 image with tile_px=1, light=200, dark=100
	// (0,0) tile=(0^0)&1=0 -> bg=200, alpha=0 -> rgb=200
	// (1,0) tile=(1^0)&1=1 -> bg=100, alpha=0 -> rgb=100
	// (0,1) tile=(0^1)&1=1 -> bg=100, alpha=255, fg=(255,0,50) -> rgb=(255,0,50)
	// (1,1) tile=(1^1)&1=0 -> bg=200, alpha=128, fg=(100,100,100) -> (100*128 + 200*127 + 127)/255 = 150
	rgba := [
		u8(10), 20, 30, 0,
		u8(10), 20, 30, 0,
		u8(255), 0, 50, 255,
		u8(100), 100, 100, 128,
	]
	cb := multimodal.composite_rgba_ptr_checkerboard(rgba.data, 2, 2, 1, u8(200), u8(100))
	assert cb.len == 12
	assert cb[0] == 200 && cb[1] == 200 && cb[2] == 200
	assert cb[3] == 100 && cb[4] == 100 && cb[5] == 100
	assert cb[6] == 255 && cb[7] == 0 && cb[8] == 50
	assert cb[9] == 150 && cb[10] == 150 && cb[11] == 150

	// apply_exif_orientation (identity=1, flip_h=2, rot180=3, rot90cw=6, rot270cw=8)
	img2x1 := multimodal.DecodedImage{
		width:    2
		height:   1
		channels: 3
		rgb:      [u8(10), 20, 30, 40, 50, 60]
	}
	assert multimodal.apply_exif_orientation(img2x1, 1).rgb == img2x1.rgb
	o2 := multimodal.apply_exif_orientation(img2x1, 2)
	assert o2.rgb == [u8(40), 50, 60, 10, 20, 30]
	o6 := multimodal.apply_exif_orientation(img2x1, 6)
	assert o6.width == 1 && o6.height == 2
	assert o6.rgb == [u8(10), 20, 30, 40, 50, 60]
	o8 := multimodal.apply_exif_orientation(img2x1, 8)
	assert o8.width == 1 && o8.height == 2
	assert o8.rgb == [u8(40), 50, 60, 10, 20, 30]

	// resize_rgb_area_avg: 2x2 -> 1x1 must equal exact mean of the 4 pixels.
	img2x2 := multimodal.DecodedImage{
		width:    2
		height:   2
		channels: 3
		rgb:      [
			u8(0), 40, 80,
			u8(100), 40, 120,
			u8(200), 80, 160,
			u8(100), 80, 40,
		]
	}
	avg1x1 := multimodal.resize_rgb_area_avg(img2x2, 1, 1)
	assert avg1x1.width == 1 && avg1x1.height == 1
	assert avg1x1.rgb == [u8(100), 60, 100]

	// new_vision_encoder + encode_images_packed_gpu (CPU build returns explicit CUDA error)
	mut ve := multimodal.new_vision_encoder(tmp_dir, manifest, vidx, 2048, 8)
	defer {
		ve.close()
	}
	assert ve.vcfg.key_prefix == 'model.visual'
	if !cuda.is_cuda_enabled() {
		if _ := ve.encode_images_packed_gpu([img2x2], .fp16) {
			assert false, 'expected encode_images_packed_gpu to error without CUDA'
		}
	}

	// probe_video_container: nonexistent file must error cleanly (never hang).
	if _ := multimodal.probe_video_container('/nonexistent/cov4_no_video.mp4', 'mov,mp4', 'mov,mp4') {
		assert false, 'expected probe_video_container to error on missing file'
	}

	// detect_cpu_simd_isa
	isa := multimodal.detect_cpu_simd_isa()
	assert isa in [multimodal.CpuSimdIsa.scalar, .sse42, .avx2, .avx512, .neon]

	// check_xxe_payload
	multimodal.check_xxe_payload('<root><item>safe</item></root>') or {
		assert false, 'safe XML rejected: ${err}'
	}
	if _ := multimodal.check_xxe_payload('<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>') {
		assert false, 'XXE payload was not rejected'
	}

	// check_zip_bomb: valid minimal ZIP passes; invalid magic, path traversal, and high ratio fail.
	limits := multimodal.DocExtractLimits{}
	mut good_zip := []u8{len: 38}
	good_zip[0] = 0x50
	good_zip[1] = 0x4b
	good_zip[2] = 0x03
	good_zip[3] = 0x04
	binary.little_endian_put_u32(mut good_zip[18..22], u32(4)) // comp
	binary.little_endian_put_u32(mut good_zip[22..26], u32(4)) // uncomp
	binary.little_endian_put_u16(mut good_zip[26..28], u16(4)) // fname_len
	good_zip[30] = `a`
	good_zip[31] = `.`
	good_zip[32] = `t`
	good_zip[33] = `x`
	multimodal.check_zip_bomb(good_zip, limits) or {
		assert false, 'valid ZIP rejected: ${err}'
	}
	if _ := multimodal.check_zip_bomb([u8(0), 1, 2, 3], limits) {
		assert false, 'invalid ZIP magic not rejected'
	}
	// Path traversal sabotage
	mut trav_zip := good_zip.clone()
	trav_zip[30] = `.`
	trav_zip[31] = `.`
	trav_zip[32] = `/`
	trav_zip[33] = `x`
	if _ := multimodal.check_zip_bomb(trav_zip, limits) {
		assert false, 'ZIP path traversal not rejected'
	}
	// Compression ratio bomb sabotage (10 bytes -> 10 MiB)
	mut bomb_zip := good_zip.clone()
	binary.little_endian_put_u32(mut bomb_zip[18..22], u32(10))
	binary.little_endian_put_u32(mut bomb_zip[22..26], u32(10 * 1024 * 1024))
	if _ := multimodal.check_zip_bomb(bomb_zip, limits) {
		assert false, 'ZIP ratio bomb not rejected'
	}
}

// ============================================================================
// 6. src/substrate/ (all 17 missing pub fns)
// ============================================================================

fn test_substrate_all_17_missing_pub_fns() {
	// bench_harness.v: format_ledger_line, is_refusal_response
	line := substrate.format_ledger_line(substrate.LedgerEntry{
		run_id:  'r1'
		commit:  'abc1234'
		regime:  'decode'
		metric:  'tok_s'
		value:   142.5
		passed:  true
		ts_unix: 1700000000
	})
	assert line.contains('"run_id":"r1"')
	assert line.contains('"value":142.5000')
	assert line.contains('"passed":true')

	assert substrate.is_refusal_response('') == true
	assert substrate.is_refusal_response('I am sorry, I cannot assist with that.') == true
	assert substrate.is_refusal_response('Sure, here is the solution to your math problem.') == false

	// enterprise_auth.v: sha256_hex_str (NIST "abc"), parse_ipv4_u32
	assert substrate.sha256_hex_str('abc') == 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
	assert (substrate.parse_ipv4_u32('0.0.0.0') or { u32(1) }) == u32(0)
	assert (substrate.parse_ipv4_u32('127.0.0.1') or { u32(0) }) == u32(0x7f000001)
	assert (substrate.parse_ipv4_u32('255.255.255.255') or { u32(0) }) == u32(0xffffffff)
	if _ := substrate.parse_ipv4_u32('256.0.0.1') {
		assert false, 'expected invalid octet > 255 error'
	}
	if _ := substrate.parse_ipv4_u32('1.2.3') {
		assert false, 'expected invalid 3-octet IPv4 error'
	}
	if _ := substrate.parse_ipv4_u32('1.2.a.4') {
		assert false, 'expected non-digit IPv4 error'
	}

	// gpu_health.v: FaultLogEntry.to_json_line, append_fault_log, probe_now, check_stall
	tmp_dir := cov4_make_temp_dir('substrate') or {
		assert false, 'mkdir failed: ${err}'
		return
	}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	fault_path := os.join_path(tmp_dir, 'faults.jsonl')
	fe := substrate.FaultLogEntry{
		ts_unix_ms: 1700000000123
		pid:        1234
		kind:       'cuda_oom'
		cuda_rc:    2
		detail:     'alloc failed'
		action:     'warn_oom'
	}
	fe_json := fe.to_json_line()
	assert fe_json.contains('"kind":"cuda_oom"') && fe_json.contains('"cuda_rc":2')
	substrate.append_fault_log(fault_path, fe) or {
		assert false, 'append_fault_log failed: ${err}'
	}
	logged := substrate.read_fault_log(fault_path)
	assert logged.len == 1 && logged[0] == fe_json

	mut probe := substrate.new_gpu_health_probe(5, 1, false, fault_path)
	snap := probe.probe_now()
	assert snap.healthy == true
	assert snap.probe_count == 1
	// No active requests -> not stalled.
	assert probe.check_stall() == false
	// Active request with old activity timestamp -> stalled.
	probe.set_active_requests(1)
	probe.set_activity_ns(time.now().unix_nano() - i64(5) * 1_000_000_000)
	assert probe.check_stall() == true

	// packaging_gates.v: compare_semver (strict total order + transitivity)
	versions := ['0.1.0', '0.1.9', '0.2.0', '1.0.0', '1.2.3', '2.0.0']
	for i := 0; i < versions.len; i++ {
		c_eq := substrate.compare_semver(versions[i], versions[i]) or {
			assert false, 'compare_semver eq failed: ${err}'
			return
		}
		assert c_eq == 0
		for j := i + 1; j < versions.len; j++ {
			c_lt := substrate.compare_semver(versions[i], versions[j]) or {
				assert false, 'compare_semver lt failed: ${err}'
				return
			}
			c_gt := substrate.compare_semver(versions[j], versions[i]) or {
				assert false, 'compare_semver gt failed: ${err}'
				return
			}
			assert c_lt == -1 && c_gt == 1
		}
	}
	if _ := substrate.compare_semver('1.0', '1.0.0') {
		assert false, 'expected invalid semver error'
	}

	// profiler.v: new_stage_profiler, record_stage
	mut prof := substrate.new_stage_profiler(false)
	defer {
		prof.nvtx.close()
	}
	prof.record_stage('prefill', 120.0, 64)
	prof.record_stage('prefill', 240.0, 128)
	st := prof.stages['prefill']
	assert st.calls == 2
	assert math.abs(st.total_us - 360.0) < 1e-6
	assert math.abs(st.max_us - 240.0) < 1e-6
	assert st.total_tokens == 192

	// request_log.v: RequestLogEntry.to_json_line
	req_line := (substrate.RequestLogEntry{
		ts_unix_ms:        1700000000999
		request_id:        'req-42'
		method:            'POST'
		path:              '/v1/chat/completions'
		status:            200
		prompt_tokens:     100
		completion_tokens: 50
		cached_tokens:     80
		latency_ms:        12.345
		ttft_ms:           4.5
		error_msg:         ''
	}).to_json_line()
	assert req_line.contains('"request_id":"req-42"')
	assert req_line.contains('"status":200')
	assert req_line.contains('"latency_ms":12.345')

	// spec_dist_gate.v: tvd_distance, jsd_divergence
	p := [0.5, 0.3, 0.2]
	q := [0.2, 0.5, 0.3]
	r := [0.1, 0.1, 0.8]
	assert substrate.tvd_distance(p, p) == 0.0
	assert substrate.jsd_divergence(p, p) == 0.0
	tvd_pq := substrate.tvd_distance(p, q)
	tvd_qp := substrate.tvd_distance(q, p)
	tvd_pr := substrate.tvd_distance(p, r)
	tvd_qr := substrate.tvd_distance(q, r)
	assert tvd_pq >= 0.0 && tvd_pq <= 1.0
	assert math.abs(tvd_pq - tvd_qp) < 1e-12
	assert tvd_pr <= tvd_pq + tvd_qr + 1e-12 // triangle inequality

	jsd_pq := substrate.jsd_divergence(p, q)
	jsd_qp := substrate.jsd_divergence(q, p)
	assert jsd_pq >= 0.0 && jsd_pq <= math.log(2.0) + 1e-12
	assert math.abs(jsd_pq - jsd_qp) < 1e-12
	// Disjoint distributions: TVD == 1.0, JSD == ln(2).
	d1 := [1.0, 0.0]
	d2 := [0.0, 1.0]
	assert math.abs(substrate.tvd_distance(d1, d2) - 1.0) < 1e-12
	assert math.abs(substrate.jsd_divergence(d1, d2) - math.log(2.0)) < 1e-12

	// telemetry_ecu.v: desktop_compositor_present
	_ = substrate.desktop_compositor_present()

	// telemetry_hub.v: is_valid_hex_id
	assert substrate.is_valid_hex_id('0123456789abcdef', 16) == true
	assert substrate.is_valid_hex_id('0123456789ABCDEF', 16) == true
	assert substrate.is_valid_hex_id('0123456789abcdeg', 16) == false
	assert substrate.is_valid_hex_id('0123', 16) == false

	// ui_desktop_tui.v: sanitize_monitor_headers
	san := substrate.sanitize_monitor_headers({
		'Authorization':       'Bearer super-secret'
		'X-Api-Key':           'sk-12345'
		'Cookie':              'session=xyz'
		'X-Metrics-Token':     'tok-999'
		'Content-Type':        'application/json'
	})
	assert san['Authorization'] == '[REDACTED]'
	assert san['X-Api-Key'] == '[REDACTED]'
	assert san['Cookie'] == '[REDACTED]'
	assert san['X-Metrics-Token'] == '[REDACTED]'
	assert san['Content-Type'] == 'application/json'
}

// ============================================================================
// 7. src/planner/planner.v: print_plan
// ============================================================================

fn test_planner_print_plan() {
	cfg := config.RuntimeConfig{
		max_batch_size: 4
		max_seq_len:    8192
	}
	rep := planner.compute_plan(cfg, 24.0, 1008.0)
	planner.print_plan(rep, cfg)
	assert rep.card_gib == 24.0
}

// ============================================================================
// 8. CPU-runnable src/model/ functions
// ============================================================================

fn test_model_cpu_abliteration_eg2_loop_lora_qmmf() {
	// abliteration_cvec.v: apply_control_vector (additive + norm_preserve + NaN/dim rejection)
	mut x := [f32(3.0), 4.0]
	model.apply_control_vector(mut x, model.ControlVectorLayer{
		layer_idx:     0
		vec:           [f32(1.0), 0.0]
		scale:         2.0
		norm_preserve: false
	}) or { assert false, 'apply_control_vector failed: ${err}' }
	assert math.abs(f64(x[0]) - 5.0) < 1e-5
	assert math.abs(f64(x[1]) - 4.0) < 1e-5

	mut x_np := [f32(3.0), 4.0] // norm = 5.0
	model.apply_control_vector(mut x_np, model.ControlVectorLayer{
		layer_idx:     0
		vec:           [f32(0.0), 1.0]
		scale:         5.0
		norm_preserve: true
	}) or { assert false, 'apply_control_vector(norm_preserve) failed: ${err}' }
	n_after := math.sqrt(f64(x_np[0]) * f64(x_np[0]) + f64(x_np[1]) * f64(x_np[1]))
	assert math.abs(n_after - 5.0) < 1e-5

	if _ := model.apply_control_vector(mut x_np, model.ControlVectorLayer{
		vec: [f32(1.0)]
	}) {
		assert false, 'expected dimension mismatch error'
	}
	if _ := model.apply_control_vector(mut x_np, model.ControlVectorLayer{
		vec: [f32(math.nan()), 0.0]
	}) {
		assert false, 'expected NaN rejection'
	}

	// embedding_gemma2.v: eg2_adapt_config, eg2_layer_types, eg2_rope_theta_for,
	// eg2_bf16_to_f32, eg2_bf16_bytes_to_f32, eg2_geglu_tanh_f32_host,
	// eg2_attn_bidir_f32_host, eg2_mean_pool_l2_host
	base_cfg := loader.ModelConfig{
		image_token_id: 248056
	}
	adapted := model.eg2_adapt_config(&base_cfg)
	assert adapted.arch == 'EmbeddingGemma2Model'
	assert adapted.num_hidden_layers == 24
	assert adapted.image_token_id == 248056

	ltypes := model.eg2_layer_types()
	assert ltypes.len == 24
	mut full_cnt := 0
	for i, lt in ltypes {
		if lt == 'full_attention' {
			full_cnt++
			assert model.eg2_rope_theta_for(i) == 1000000.0
		} else {
			assert lt == 'sliding_attention'
			assert model.eg2_rope_theta_for(i) == 10000.0
		}
	}
	assert full_cnt > 0

	assert model.eg2_bf16_to_f32(0x3f80) == f32(1.0)
	assert model.eg2_bf16_to_f32(0xc000) == f32(-2.0)
	bf_bytes := cov4_u16_le_bytes([u16(0x3f80), 0xc000, 0x3f00])
	bf_f32 := model.eg2_bf16_bytes_to_f32(bf_bytes)
	assert bf_f32 == [f32(1.0), -2.0, 0.5]

	geglu := model.eg2_geglu_tanh_f32_host([f32(0.0), 1.0], [f32(5.0), 2.0])
	assert geglu.len == 2
	assert math.abs(f64(geglu[0])) < 1e-6
	// gelu_tanh(1.0) * 2.0 ≈ 0.841192 * 2.0 ≈ 1.682384
	assert math.abs(f64(geglu[1]) - 1.682384) < 1e-4

	// eg2_attn_bidir_f32_host: seq_len=2, n_heads=1, n_kv_heads=1, head_dim=2, full window
	// Both queries attend bidirectionally to both keys; with identical keys, output is exact mean of v[0], v[1].
	q_b := [f32(1.0), 0.0, 1.0, 0.0]
	k_b := [f32(1.0), 0.0, 1.0, 0.0]
	v_b := [f32(2.0), 4.0, 6.0, 8.0]
	attn_out := model.eg2_attn_bidir_f32_host(q_b, k_b, v_b, [u8(1), 1], 2, 1, 1, 2, 0)
	assert attn_out.len == 4
	assert math.abs(f64(attn_out[0]) - 4.0) < 1e-5
	assert math.abs(f64(attn_out[1]) - 6.0) < 1e-5
	assert math.abs(f64(attn_out[2]) - 4.0) < 1e-5
	assert math.abs(f64(attn_out[3]) - 6.0) < 1e-5

	// eg2_mean_pool_l2_host: prove exact L2 norm == 1.0 ± 1e-6 and mask excludes padded token.
	hid := [f32(3.0), 4.0, 999.0, 999.0]
	pooled := model.eg2_mean_pool_l2_host(hid, [u8(1), 0], []f32{}, 2, 2, 2)
	assert pooled.len == 2
	p_norm := math.sqrt(f64(pooled[0]) * f64(pooled[0]) + f64(pooled[1]) * f64(pooled[1]))
	assert math.abs(p_norm - 1.0) < 1e-6
	assert math.abs(f64(pooled[0]) - 0.6) < 1e-6
	assert math.abs(f64(pooled[1]) - 0.8) < 1e-6

	// loop_adapter.v: new_identity_cross_pass_mixer
	id_mix := model.new_identity_cross_pass_mixer()
	assert id_mix.residual_alpha == f32(1.0)
	for i := 0; i < 4; i++ {
		for j := 0; j < 4; j++ {
			want := if i == j { f32(1.0) } else { f32(0.0) }
			assert id_mix.mix_weights[i][j] == want
		}
	}
	id_mix.validate_stability(1e-5) or { assert false, 'identity mixer failed stability: ${err}' }

	// lora_adapter.v: load_lora_stack (synthetic safetensors dry_run=true) + apply_module
	tmp_dir := cov4_make_temp_dir('lora') or {
		assert false, 'mkdir failed: ${err}'
		return
	}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	lora_path := os.join_path(tmp_dir, 'adapter.safetensors')
	cov4_write_safetensors(lora_path, [
		Cov4TensorSpec{
			name:  'layers.0.q_proj.lora_A.weight'
			dtype: 'F16'
			shape: [i64(2), 4]
			data:  []u8{len: 16, init: u8(0x00)}
		},
		Cov4TensorSpec{
			name:  'layers.0.q_proj.lora_B.weight'
			dtype: 'F16'
			shape: [i64(4), 2]
			data:  []u8{len: 16, init: u8(0x00)}
		},
		Cov4TensorSpec{
			name:  'layers.0.q_proj.alpha'
			dtype: 'F32'
			shape: [i64(1)]
			data:  cov4_f32_le_bytes([f32(4.0)])
		},
	], {
		'base_fingerprint': 'deadbeef1234'
	}) or {
		assert false, 'write lora safetensors failed: ${err}'
		return
	}
	mut lstack := model.load_lora_stack('${lora_path}:0.5', '', true) or {
		assert false, 'load_lora_stack failed: ${err}'
		return
	}
	defer {
		lstack.close()
	}
	assert lstack.active == true
	assert lstack.adapters.len == 1
	// eff_scale = spec.scale (0.5) * (alpha (4.0) / rank (2)) = 1.0
	assert math.abs(f64(lstack.adapters[0].scale) - 1.0) < 1e-6
	assert lstack.apply_module('layers.0.q_proj', unsafe { nil }, unsafe { nil }, 1, unsafe { nil }) == 0
	mut dummy_x := u16(0)
	mut dummy_y := u16(0)
	// In dry_run, a_dev/b_dev are nil so apply_module cleanly returns 0 without launching CUDA.
	assert lstack.apply_module('layers.0.q_proj', voidptr(&dummy_y), voidptr(&dummy_x), 1, unsafe { nil }) == 0

	// qwen4_ext_dispatch.v: qmmf_use_half_below
	assert model.qmmf_use_half_below(-1) == false
	assert model.qmmf_use_half_below(0) == false
	assert model.qmmf_use_half_below(1) == true
	assert model.qmmf_use_half_below(599) == true
	assert model.qmmf_use_half_below(600) == false
	assert model.qmmf_use_half_below(601) == false
}

fn C.es_unix_listen(path &char) int
fn C.es_unix_connect(path &char) int
fn C.es_unix_accept(listen_fd int) int

fn test_parallel_preload_and_weight_keeper() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_wk_test_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic('mkdir failed: ${err}') }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	shard_path := os.join_path(tmp_dir, 'model-00001-of-00001.safetensors')
	// Build a shard with: embed_tokens (skippable), a BF16 tensor (0x3F80 = 1.0), and a large F16 tensor (>4096 B to test even-byte splitting).
	mut embed_raw := []u8{len: 512, init: u8(0x22)}
	mut bf16_raw := []u8{len: 8}
	// 4 x BF16 1.0 (0x3F80 LE -> 0x80, 0x3F) -> should convert to F16 1.0 (0x3C00 LE -> 0x00, 0x3C)
	for i := 0; i < 4; i++ {
		bf16_raw[i * 2] = 0x80
		bf16_raw[i * 2 + 1] = 0x3F
	}
	mut big_raw := []u8{len: 9000}
	for i := 0; i < big_raw.len; i++ {
		big_raw[i] = u8((i * 7 + 3) & 0xFF)
	}
	cov4_write_safetensors(shard_path, [
		Cov4TensorSpec{
			name:  'model.embed_tokens.weight'
			dtype: 'F16'
			shape: [i64(16), 16]
			data:  embed_raw
		},
		Cov4TensorSpec{
			name:  'model.layers.0.norm.weight'
			dtype: 'BF16'
			shape: [i64(4)]
			data:  bf16_raw
		},
		Cov4TensorSpec{
			name:  'model.layers.0.q_proj.trellis'
			dtype: 'U8'
			shape: [i64(9000)]
			data:  big_raw
		},
	], map[string]string{}) or { panic('write shard failed: ${err}') }
	os.write_file(os.join_path(tmp_dir, 'config.json'), '{"hidden_size":256,"num_hidden_layers":1,"num_attention_heads":4,"num_key_value_heads":2,"vocab_size":1024}') or {
		panic('write config.json failed: ${err}')
	}

	manifest := loader.load_model_manifest(tmp_dir) or { panic('load_model_manifest failed: ${err}') }

	// 1. plan_parallel_shard_preload: skip_embed_tokens=true skips embed_tokens and splits 9000B tensor across <=4096B chunks.
	base := unsafe { voidptr(u64(0x100000)) }
	plan := loader.plan_parallel_shard_preload(manifest, base, u64(64 * 1024), true, 4096) or {
		panic('plan_parallel_shard_preload failed: ${err}')
	}
	assert plan.tensor_count == 2
	assert 'model.embed_tokens.weight' !in plan.tensor_ptrs
	assert 'model.layers.0.norm.weight' in plan.tensor_ptrs
	assert 'model.layers.0.q_proj.trellis' in plan.tensor_ptrs
	// 256-byte GPU alignment check
	for _, ptr in plan.tensor_ptrs {
		assert (u64(ptr) & 255) == 0
	}
	// 9000B split into 4096 + 4096 + 808 = 3 chunks + 1 chunk for BF16 norm = 4 chunks
	assert plan.chunks.len == 4

	// 2. pack_preload_chunk: verify BF16 -> F16 conversion and raw byte fidelity against the real shard file.
	shard_bytes := os.read_bytes(shard_path) or { panic('read shard failed: ${err}') }
	mut packed_norm := []u8{len: 256}
	loader.pack_preload_chunk(unsafe { &u8(u64(shard_bytes.data) + plan.chunks[0].file_start) },
		plan.chunks[0], packed_norm.data)
	for i := 0; i < 4; i++ {
		assert packed_norm[i * 2] == 0x00 && packed_norm[i * 2 + 1] == 0x3C
	}
	mut packed_big0 := []u8{len: int(plan.chunks[1].gpu_len)}
	loader.pack_preload_chunk(unsafe { &u8(u64(shard_bytes.data) + plan.chunks[1].file_start) },
		plan.chunks[1], packed_big0.data)
	assert packed_big0 == big_raw[..4096]

	// 3. allocate_device_arena_with_external_weights + populate_warm_device_ptrs + preload_shards_parallel (dry_run)
	mut alloc := loader.new_arena_allocator(u64(8 * 1024 * 1024))
	_ = alloc.reserve('weights', u64(64 * 1024)) or { panic(err) }
	_ = alloc.reserve('act_scratch_and_graph_desc', u64(64 * 1024)) or { panic(err) }
	mut arena := loader.allocate_device_arena_with_external_weights(alloc, u64(0x200000), u64(64 * 1024), u64(7), true) or {
		panic('allocate_device_arena_with_external_weights failed: ${err}')
	}
	defer {
		arena.free()
	}
	assert arena.weights_warm == true
	assert u64(arena.region_ptr('weights') or { unsafe { nil } }) == u64(0x200000)
	mut sl := loader.new_shard_loader(manifest, &arena, true)
	defer {
		sl.cleanup()
	}
	warm_n := sl.populate_warm_device_ptrs(true) or { panic('populate_warm_device_ptrs failed: ${err}') }
	assert warm_n == 2
	assert sl.loaded_count == 2
	assert 'model.layers.0.q_proj.trellis' in sl.device_ptrs
	sp := cuda.new_stream_pair()
	pre_n := sl.preload_shards_parallel(&sp, true) or { panic('preload_shards_parallel(dry) failed: ${err}') }
	assert pre_n == 0

	// 4. compute_model_weight_fingerprint determinism & sensitivity
	fp_a := loader.compute_model_weight_fingerprint(manifest, false)
	fp_b := loader.compute_model_weight_fingerprint(manifest, false)
	fp_c := loader.compute_model_weight_fingerprint(manifest, true)
	assert fp_a.len == 64 && fp_a == fp_b && fp_a != fp_c

	// 5. Real Unix domain socket SCM_RIGHTS FD passing roundtrip
	sock_path := os.join_path(tmp_dir, 'wk.sock')
	lfd := C.es_unix_listen(sock_path.str)
	assert lfd >= 0
	defer {
		C.close(lfd)
		os.rm(sock_path) or {}
	}
	cfd := C.es_unix_connect(sock_path.str)
	assert cfd >= 0
	defer {
		C.close(cfd)
	}
	sfd := C.es_unix_accept(lfd)
	assert sfd >= 0
	defer {
		C.close(sfd)
	}
	payload_file := os.join_path(tmp_dir, 'fd_payload.txt')
	os.write_file(payload_file, 'weight-keeper-scm-ok') or { panic(err) }
	mut f_send := os.open(payload_file) or { panic(err) }
	defer {
		f_send.close()
	}
	wk_hdr := loader.encode_scm_rights_header(loader.WeightKeeperHandle{
		model_fingerprint: fp_a
		vmm_fd:            f_send.fd
		total_bytes:       u64(4096)
		num_tensors:       2
		generation:        1
	})
	loader.scm_send_fd(sfd, wk_hdr, f_send.fd) or { panic('scm_send_fd failed: ${err}') }
	recv_hdr, recv_fd := loader.scm_recv_fd(cfd, 128) or { panic('scm_recv_fd failed: ${err}') }
	assert recv_fd >= 0
	defer {
		C.close(recv_fd)
	}
	dec := loader.decode_scm_rights_header(recv_hdr, recv_fd) or { panic('decode_scm_rights_header failed: ${err}') }
	assert dec.model_fingerprint == fp_a && dec.total_bytes == u64(4096) && dec.num_tensors == 2
	mut rbuf := []u8{len: 20}
	rn := C.pread(recv_fd, rbuf.data, 20, 0)
	assert rn == 20 && rbuf.bytestr() == 'weight-keeper-scm-ok'

	// 6. is_fuse_filesystem + error-path coverage for attach/daemon and CUDA VMM shareable FFI in CPU build
	assert !loader.is_fuse_filesystem('')
	_ = loader.is_fuse_filesystem(tmp_dir)
	if _ := loader.try_attach_weight_keeper('', manifest, false) {
		assert false, 'empty sock_path must error'
	}
	if _ := loader.run_weight_keeper_daemon('', tmp_dir, false) {
		assert false, 'empty sock_path daemon must error'
	}
	if !cuda.is_cuda_enabled() {
		if _ := cuda.vmm_create_physical_shareable(4096, 0) {
			assert false, 'expected vmm_create_physical_shareable to error when CUDA disabled'
		}
		if _ := cuda.vmm_export_posix_fd(1) {
			assert false, 'expected vmm_export_posix_fd to error when CUDA disabled'
		}
		if _ := cuda.vmm_import_posix_fd(1) {
			assert false, 'expected vmm_import_posix_fd to error when CUDA disabled'
		}
	}
}
