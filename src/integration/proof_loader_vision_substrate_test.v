// Loader and vision substrate proofs: flat image CRC32C, GGUF quant specs,
// GPU arena/shard loader, safetensors manifest/PLE sabotage, vision pub fns.
module integration

import cuda
import encoding.binary
import loader.manifest as loader_manifest
import loader.ple
import loader.runtime
import math
import multimodal
import os
import time
import weight_reader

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
	crc := weight_reader.q4bin_crc32c(vec)
	assert crc == u32(0xe3069283), 'expected Castagnoli CRC32C 0xe3069283, got 0x${crc:08x}'
	assert weight_reader.q4bin_crc32c([]u8{}) == u32(0)

	// 1-bit flip sabotage must change CRC32C.
	mut sabotaged := vec.clone()
	sabotaged[4] ^= u8(0x01)
	assert weight_reader.q4bin_crc32c(sabotaged) != crc

	// WeightKeeperRegistry: register -> acquire -> release_handle -> miss.
	mut reg := loader_manifest.new_weight_keeper_registry()
	fp := '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef'
	reg.register_handle(loader_manifest.WeightKeeperHandle{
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
	all_specs := runtime.all_quant_format_specs()
	assert all_specs.len >= 30
	for sp in all_specs {
		got_spec := runtime.quant_format_spec(sp.format)
		assert got_spec.format == sp.format
		assert got_spec.ggml_type_id == sp.ggml_type_id
		assert got_spec.block_size == sp.block_size
		assert got_spec.type_bytes == sp.type_bytes
		from_id := runtime.quant_format_from_ggml_id(sp.ggml_type_id) or {
			assert false, 'quant_format_from_ggml_id(${sp.ggml_type_id}) failed: ${err}'
			return
		}
		assert from_id == sp.format
	}
	// Unknown GGML ID must error.
	if _ := runtime.quant_format_from_ggml_id(99999) {
		assert false, 'expected error for unknown ggml id 99999'
	}

	// rans256_build_cdf: zero table errors; valid table sums to 1<<12 (4096), monotone, roundtrip exact.
	zero_freq := [256]u32{}
	if _, _ := runtime.rans256_build_cdf(zero_freq) {
		assert false, 'expected error for all-zero rANS frequency table'
	}
	mut raw_freq := [256]u32{}
	raw_freq[0] = 500
	raw_freq[1] = 200
	raw_freq[65] = 150
	raw_freq[127] = 100
	raw_freq[255] = 50
	norm_freq, cdf := runtime.rans256_build_cdf(raw_freq) or {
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
	enc := runtime.rans256_encode_symbols(syms, raw_freq) or {
		assert false, 'rans256_encode_symbols failed: ${err}'
		return
	}
	dec := runtime.rans256_decode_symbols(enc, raw_freq, syms.len) or {
		assert false, 'rans256_decode_symbols failed: ${err}'
		return
	}
	assert dec == syms

	// bf16_to_f32: exact IEEE-754 bit-cast for +0, -0, 1.0, -3.5, +Inf, -Inf, NaN.
	assert math.f32_bits(runtime.bf16_to_f32(0x0000)) == u32(0x00000000)
	assert math.f32_bits(runtime.bf16_to_f32(0x8000)) == u32(0x80000000)
	assert runtime.bf16_to_f32(0x3f80) == f32(1.0)
	assert runtime.bf16_to_f32(0xc060) == f32(-3.5)
	assert math.is_inf(f64(runtime.bf16_to_f32(0x7f80)), 1)
	assert math.is_inf(f64(runtime.bf16_to_f32(0xff80)), -1)
	assert math.is_nan(f64(runtime.bf16_to_f32(0x7fc0)))
}

// ============================================================================
// 3. src/loader/gpu_loader.v: ALL 15 missing pub fns (CPU dry_run + math/layout)
// ============================================================================

fn test_gpu_loader_arena_and_shard_loader_cpu() {
	// align_up
	assert loader_manifest.align_up(0, 256) == 0
	assert loader_manifest.align_up(1, 256) == 256
	assert loader_manifest.align_up(256, 256) == 256
	assert loader_manifest.align_up(257, 256) == 512
	assert loader_manifest.align_up(4095, 4096) == 4096

	// new_arena_allocator + reserve + OOM boundary (arena_align = 2 MiB)
	mut plan := runtime.new_arena_allocator(16 * 1024 * 1024)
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
	mut arena := runtime.allocate_device_arena(plan, true) or {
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
	manifest := runtime.load_model_manifest(tmp_dir) or {
		assert false, 'load_model_manifest failed: ${err}'
		return
	}
	mut sl := runtime.new_shard_loader(manifest, &arena, true)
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

	// load_widened_f32 (BF16 exact, F16 exact, F32 exact, unsupported U8 errors)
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
	w_f32 := sl.load_widened_f32('layer0.bad_f32') or {
		assert false, 'load_widened_f32 F32 failed: ${err}'
		return
	}
	assert w_f32 == [f32(1.0)]
	if _ := sl.load_widened_f32('layer0.nv.weight_scale') {
		assert false, 'expected unsupported dtype error for U8'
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
	mut pq := runtime.new_moe_prefetch_queue(16)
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
	cfg := loader_manifest.load_model_config(tmp_dir) or {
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
			shard0_u16 << runtime.f32_to_bf16(f32(r + 1) + f32(d) * 0.25)
			shard1_u16 << runtime.f32_to_bf16(f32(r + 5) + f32(d) * 0.25)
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

	manifest := runtime.load_model_manifest(tmp_dir) or {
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
	ple_sf := loader_manifest.open_safetensors_header(ple_path) or {
		assert false, 'open_safetensors_header ple failed: ${err}'
		return
	}
	mut pt := ple.new_ple_table(ple_path, ple_sf.data_offset, 16, true)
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
	if _ := loader_manifest.open_safetensors_header(bad_path) {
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
	manifest := runtime.load_model_manifest(tmp_dir) or {
		assert false, 'load_model_manifest failed: ${err}'
		return
	}

	// build_vision_tensor_index, has_vision, find_tensor
	vidx := multimodal.build_vision_tensor_index(loader_manifest.new_manifest_vision_source(manifest))
	assert vidx.has_vision() == true
	assert vidx.num_vision_blocks == 3
	assert vidx.total_vision_bytes == 128
	assert vidx.find_tensor('model.visual.patch_embed.proj.weight') != none
	assert vidx.find_tensor('model.layers.0.self_attn.q_proj.weight') == none

	empty_vidx := multimodal.build_vision_tensor_index(loader_manifest.new_manifest_vision_source(loader_manifest.ModelManifest{}))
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
	mut ve := multimodal.new_vision_encoder(tmp_dir, loader_manifest.new_manifest_vision_source(manifest), vidx, 2048, 8)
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
