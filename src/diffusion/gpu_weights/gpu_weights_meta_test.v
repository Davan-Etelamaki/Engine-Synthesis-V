// Unit tests for CPU-safe GPU weight materializer logic: dtype byte sizing,
// safetensors tensor length validation, streaming chunk offset arithmetic,
// bounded EXL3/BF16 workspace sizing, missing/corrupt default-DENY guards across
// all four loaders, and idempotent free_gpu_weights cleanup.
module gpu_weights

import cuda
import encoding.binary
import os
import diffusion.core

fn gw_write_raw_safetensors(path string, header_json string, payload []u8) {
	parent := os.dir(path)
	os.mkdir_all(parent) or { panic(err) }
	hdr := header_json.bytes()
	mut buf := []u8{len: 8 + hdr.len + payload.len}
	binary.little_endian_put_u64(mut buf[..8], u64(hdr.len))
	for i, b in hdr {
		buf[8 + i] = b
	}
	for i, b in payload {
		buf[8 + hdr.len + i] = b
	}
	os.write_file_array(path, buf) or { panic(err) }
}

fn test_gpu_dtype_byte_size_and_validation() {
	assert (gpu_dtype_byte_size('F64') or { panic(err) }) == 8
	assert (gpu_dtype_byte_size('I64') or { panic(err) }) == 8
	assert (gpu_dtype_byte_size('U64') or { panic(err) }) == 8
	assert (gpu_dtype_byte_size('F32') or { panic(err) }) == 4
	assert (gpu_dtype_byte_size('I32') or { panic(err) }) == 4
	assert (gpu_dtype_byte_size('U32') or { panic(err) }) == 4
	assert (gpu_dtype_byte_size('F16') or { panic(err) }) == 2
	assert (gpu_dtype_byte_size('BF16') or { panic(err) }) == 2
	assert (gpu_dtype_byte_size('I16') or { panic(err) }) == 2
	assert (gpu_dtype_byte_size('U16') or { panic(err) }) == 2
	assert (gpu_dtype_byte_size('U8') or { panic(err) }) == 1
	assert (gpu_dtype_byte_size('I8') or { panic(err) }) == 1
	assert (gpu_dtype_byte_size('BOOL') or { panic(err) }) == 1
	assert (gpu_dtype_byte_size('F8_E4M3') or { panic(err) }) == 1
	assert (gpu_dtype_byte_size('F8_E5M2') or { panic(err) }) == 1
	assert (gpu_dtype_byte_size('FP8') or { panic(err) }) == 1

	if _ := gpu_dtype_byte_size('UNKNOWN_DT') {
		assert false, 'unsupported dtype must fail'
	}

	ok_info := core.SafetensorsTensorInfo{
		name:   'w'
		dtype:  'BF16'
		shape:  [i64(4), 8]
		offset: 0
		length: 64
	}
	assert (validate_safetensors_tensor_bytes(&ok_info) or { panic(err) }) == 64

	// Scalar tensor (empty shape => 1 element).
	scalar_info := core.SafetensorsTensorInfo{
		name:   's'
		dtype:  'F32'
		shape:  []i64{}
		offset: 0
		length: 4
	}
	assert (validate_safetensors_tensor_bytes(&scalar_info) or { panic(err) }) == 4

	bad_len := core.SafetensorsTensorInfo{
		name:   'w'
		dtype:  'BF16'
		shape:  [i64(4), 8]
		offset: 0
		length: 62
	}
	if _ := validate_safetensors_tensor_bytes(&bad_len) {
		assert false, 'mismatched byte length must fail'
	}

	bad_dim := core.SafetensorsTensorInfo{
		name:   'w'
		dtype:  'F16'
		shape:  [i64(-1), 8]
		offset: 0
		length: 0
	}
	if _ := validate_safetensors_tensor_bytes(&bad_dim) {
		assert false, 'negative dimension must fail'
	}
}

fn test_compute_chunk_spans_arithmetic() {
	empty := compute_chunk_spans(128, 0, 1024) or { panic(err) }
	assert empty.len == 0

	// Exact multiple of chunk size.
	exact := compute_chunk_spans(64, 4096, 1024) or { panic(err) }
	assert exact.len == 4
	for i := 0; i < 4; i++ {
		assert exact[i].file_offset == 64 + u64(i * 1024)
		assert exact[i].dst_offset == u64(i * 1024)
		assert exact[i].length == 1024
	}

	// Non-exact trailing chunk.
	rem := compute_chunk_spans(100, 1024 * 2 + 137, 1024) or { panic(err) }
	assert rem.len == 3
	assert rem[0].file_offset == 100 && rem[0].dst_offset == 0 && rem[0].length == 1024
	assert rem[1].file_offset == 1124 && rem[1].dst_offset == 1024 && rem[1].length == 1024
	assert rem[2].file_offset == 2148 && rem[2].dst_offset == 2048 && rem[2].length == 137

	// Zero chunk size must fail.
	if _ := compute_chunk_spans(0, 128, 0) {
		assert false, 'zero chunk_bytes must fail'
	}

	// Overflow on base_file_offset + total_bytes must fail.
	if _ := compute_chunk_spans(max_u64 - 10, 20, 16) {
		assert false, 'offset overflow must fail'
	}
}

fn test_compute_exl3_workspace_bytes_bounds() {
	assert (compute_exl3_workspace_bytes([], 0, 1) or { panic(err) }) == 0
	assert (compute_exl3_workspace_bytes([], 1024, 1) or { panic(err) }) == 1024
	// Cast buffer capped at gpu_weights_max_cast_bytes (16 MiB).
	assert (compute_exl3_workspace_bytes([], gpu_weights_max_cast_bytes * 4, 1) or { panic(err) }) == gpu_weights_max_cast_bytes

	descs := [
		core.Exl3LinearDesc{
			name:         'small'
			in_features:  128
			out_features: 128
		},
		core.Exl3LinearDesc{
			name:         'large'
			in_features:  256
			out_features: 512
		},
	]
	// Max scratch for (rows=2, k=256, n=512): 2*256*2 + 256*512*2 = 1024 + 262144 = 263168.
	expected := u64(263168) + u64(4096)
	got := compute_exl3_workspace_bytes(descs, 4096, 2) or { panic(err) }
	assert got == expected

	if _ := compute_exl3_workspace_bytes(descs, 0, 0) {
		assert false, 'rows <= 0 must fail'
	}
}

fn test_gpu_weights_default_deny_missing_and_corrupt() {
	tmp := os.join_path(os.temp_dir(), 'esv_gpu_weights_cpu_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}

	nil_stream := unsafe { nil }
	missing_path := os.join_path(tmp, 'does_not_exist')

	if _ := load_gpu_exl3_manifest_weights(missing_path, .qwen_image_21, nil_stream) {
		assert false, 'missing manifest dir must fail'
	}
	if _ := load_gpu_sharded_exl3_weights(missing_path, .qwen_image_21, nil_stream) {
		assert false, 'missing sharded dir must fail'
	}
	if _ := load_gpu_singlefile_weights(missing_path + '.safetensors', nil_stream) {
		assert false, 'missing singlefile must fail'
	}
	if _ := load_gpu_safetensors_subset(missing_path + '.safetensors', '', nil_stream) {
		assert false, 'missing subset file must fail'
	}

	// Corrupt safetensors header (< 8 bytes).
	corrupt_path := os.join_path(tmp, 'corrupt.safetensors')
	os.write_file_array(corrupt_path, [u8(1), 2, 3]) or { panic(err) }
	if _ := load_gpu_safetensors_subset(corrupt_path, '', nil_stream) {
		assert false, 'corrupt safetensors must fail'
	}
	if _ := load_gpu_singlefile_weights(corrupt_path, nil_stream) {
		assert false, 'corrupt singlefile must fail'
	}

	// Empty manifest dir (no quantization.json).
	empty_dir := os.join_path(tmp, 'empty_manifest')
	os.mkdir_all(empty_dir) or { panic(err) }
	if _ := load_gpu_exl3_manifest_weights(empty_dir, .flux1, nil_stream) {
		assert false, 'empty manifest dir must fail'
	}

	// Valid safetensors with empty matching prefix yields 0 tensors without needing GPU.
	valid_subset := os.join_path(tmp, 'subset.safetensors')
	gw_write_raw_safetensors(valid_subset, '{"vae.w":{"dtype":"F16","shape":[2,2],"data_offsets":[0,8]}}',
		[]u8{len: 8, init: u8(7)})
	empty_w := load_gpu_safetensors_subset(valid_subset, 'lora.', nil_stream) or { panic(err) }
	assert empty_w.dense_tensors.len == 0
	assert empty_w.exl3_layers.len == 0
	assert empty_w.total_vram_bytes == 0
	assert empty_w.workspace_bytes == 0
}

fn test_free_gpu_weights_idempotent_and_zero_workspace() {
	mut w := GpuModelWeights{}
	ws := ensure_gpu_workspace(mut w, 0) or { panic(err) }
	assert ws == unsafe { nil }
	assert w.workspace_bytes == 0
	assert w.total_vram_bytes == 0

	free_gpu_weights(mut w)
	free_gpu_weights(mut w)
	assert w.exl3_layers.len == 0
	assert w.dense_tensors.len == 0
	assert w.workspace_ptr == unsafe { nil }
	assert w.workspace_bytes == 0
	assert w.total_vram_bytes == 0
}

fn test_gpu_weights_wave5_pub_fn_coverage() {
	// gfl_f32_to_bf16 encodes 1.0f as 0x3f80 and 0.0f as 0x0000.
	assert gfl_f32_to_bf16(f32(1.0)) == u16(0x3f80)
	assert gfl_f32_to_bf16(f32(0.0)) == u16(0x0000)

	// gpu_ptr_add advances byte address cleanly.
	assert u64(gpu_ptr_add(voidptr(u64(0x1000)), 0x20)) == u64(0x1020)

	// qwen_dit_next_cache_gen returns distinct non-zero hashed generation IDs.
	g1 := qwen_dit_next_cache_gen(voidptr(1), u64(11), 4, u64(1))
	g2 := qwen_dit_next_cache_gen(voidptr(1), u64(12), 4, u64(1))
	assert g1 != 0 && g2 != 0 && g2 != g1

	// compute_bounded_cast_bytes caps large requests and preserves small ones.
	assert compute_bounded_cast_bytes(1024) == 1024
	assert compute_bounded_cast_bytes(u64(1) << 40) < (u64(1) << 40)

	// detect_svdquant_group_size defaults cleanly on empty header.
	empty_hdr := &core.SafetensorsHeader{}
	assert detect_svdquant_group_size(empty_hdr) >= 0

	// validate_gpu_lora_adapter rejects empty/mismatched adapter.
	if _ := validate_gpu_lora_adapter(&GpuLoraAdapter{}, 16, 16) {
		assert false, 'empty GPU LoRA adapter must fail'
	}

	// rollback_gpu_load clears extra pointers and state cleanly.
	mut w := GpuModelWeights{}
	mut extras := []voidptr{}
	rollback_gpu_load(mut w, mut extras)
	assert extras.len == 0

	// Fail-closed guards on missing keys / nil streams / invalid files.
	mut stage := []u8{}
	mut sq_failed := false
	// Empty svdquant_layers returns (nil, nil, nil); non-empty rejects nil input.
	unsafe {
		p0, s0, z0 := svdquant_quant_shared_act_w4(nil, 0, 0, 64, true, mut w, cuda.Stream{}) or {
			panic(err)
		}
		assert p0 == nil && s0 == nil && z0 == nil
	}
	w.svdquant_layers['dummy'] = GpuSvdQuantLayer{}
	unsafe {
		_, _, _ = svdquant_quant_shared_act_w4(nil, 0, 0, 64, true, mut w, cuda.Stream{}) or {
			sq_failed = true
			&u8(nil), &f32(nil), &f32(nil)
		}
	}
	w.svdquant_layers.delete('dummy')
	assert sq_failed, 'nil svdquant_quant_shared_act_w4 must fail'
	if _ := gpu_weights_get_or_cache_bf16(mut w, 'missing', false, 16, 'missing', cuda.Stream{}) {
		assert false, 'missing cached bf16 key must fail'
	}
	tmp_f := os.join_path(os.temp_dir(), 'es_w5_gw_${os.getpid()}.safetensors')
	os.write_file(tmp_f, 'bad') or { panic(err) }
	defer {
		os.rm(tmp_f) or {}
	}
	mut fh := os.open(tmp_f) or { panic(err) }
	defer {
		fh.close()
	}
	if _ := stream_tensor_to_gpu(mut fh, empty_hdr, 'missing', mut stage, cuda.Stream{}) {
		assert false, 'missing tensor must fail stream_tensor_to_gpu'
	}
	if _ := upload_dense_file_to_gpu(tmp_f, empty_hdr, ['missing'], mut w, mut stage, 0, cuda.Stream{}) {
		assert false, 'missing dense key must fail upload_dense_file_to_gpu'
	}
	if _ := upload_singlefile_exl3_layer(mut fh, empty_hdr, &core.Exl3LinearDesc{}, mut w, mut extras, mut stage, cuda.Stream{}) {
		assert false, 'empty EXL3 desc must fail upload_singlefile_exl3_layer'
	}
}

fn test_can_promote_dense_tensor_in_place() {
	ptr_a := voidptr(u64(0x1000))
	ptr_b := voidptr(u64(0x2000))
	orig_f16 := GpuTensorBuf{
		name:    'w'
		dev_ptr: ptr_a
		bytes:   16
		dtype:   'F16'
	}
	assert can_promote_dense_tensor_in_place(&orig_f16, &orig_f16, 2, 8)
	assert !can_promote_dense_tensor_in_place(&orig_f16, &orig_f16, 2, 7)
	assert !can_promote_dense_tensor_in_place(&orig_f16, &orig_f16, 2, 9)
	assert !can_promote_dense_tensor_in_place(&orig_f16, &orig_f16, 0, 8)
	orig_bf16 := GpuTensorBuf{
		name:    'w'
		dev_ptr: ptr_a
		bytes:   16
		dtype:   'BF16'
	}
	assert !can_promote_dense_tensor_in_place(&orig_bf16, &orig_bf16, 2, 8)
	other_ptr := GpuTensorBuf{
		name:    'w'
		dev_ptr: ptr_b
		bytes:   16
		dtype:   'F16'
	}
	assert !can_promote_dense_tensor_in_place(&orig_f16, &other_ptr, 2, 8)
	other_bytes := GpuTensorBuf{
		name:    'w'
		dev_ptr: ptr_a
		bytes:   14
		dtype:   'F16'
	}
	assert !can_promote_dense_tensor_in_place(&orig_f16, &other_bytes, 2, 8)
	orig_nil := GpuTensorBuf{
		name:    'w'
		dev_ptr: unsafe { nil }
		bytes:   16
		dtype:   'F16'
	}
	assert !can_promote_dense_tensor_in_place(&orig_nil, &orig_nil, 2, 8)
	misaligned := GpuTensorBuf{
		name:    'w'
		dev_ptr: ptr_a
		bytes:   15
		dtype:   'F16'
	}
	assert !can_promote_dense_tensor_in_place(&misaligned, &misaligned, 2, 7)

	s1 := cuda.Stream(voidptr(u64(0x10)))
	s2 := cuda.Stream(voidptr(u64(0x20)))
	nil_s := cuda.Stream(unsafe { nil })
	assert !should_sync_other_stream(nil_s, nil_s)
	assert !should_sync_other_stream(nil_s, s1)
	assert !should_sync_other_stream(s1, s1)
	assert should_sync_other_stream(s1, s2)
	assert should_sync_other_stream(s1, nil_s)
}

fn test_gpu_weights_meta_policies_and_helpers() {
	assert !detect_unscaled_fp8_policy(&core.SafetensorsHeader{})
	assert detect_unscaled_fp8_policy(&core.SafetensorsHeader{
		metadata: { 'allow_unscaled_fp8': ' TRUE ' }
	})
	assert !detect_unscaled_fp8_policy(&core.SafetensorsHeader{
		metadata: { 'allow_unscaled_fp8': 'false' }
	})
	assert detect_unscaled_fp8_policy(&core.SafetensorsHeader{
		metadata: { 'fp8_scale_mode': ' Unscaled ' }
	})
	assert !detect_unscaled_fp8_policy(&core.SafetensorsHeader{
		metadata: { 'fp8_scale_mode': 'scaled' }
	})
	assert detect_unscaled_fp8_policy(&core.SafetensorsHeader{
		metadata: { 'exl3_arch': 'flux1' }
		tensors:  { 'blocks.0.w': core.SafetensorsTensorInfo{ dtype: 'F8_E4M3' } }
	})
	assert !detect_unscaled_fp8_policy(&core.SafetensorsHeader{
		metadata: { 'exl3_arch': 'flux1' }
		tensors:  {
			'blocks.0.w':       core.SafetensorsTensorInfo{ dtype: 'FP8' }
			'blocks.0.w_scale': core.SafetensorsTensorInfo{ dtype: 'F32' }
		}
	})
	assert !detect_unscaled_fp8_policy(&core.SafetensorsHeader{
		metadata: { 'exl3_arch': 'flux1' }
		tensors:  {
			'blocks.0.w':            core.SafetensorsTensorInfo{ dtype: 'FP8_E4M3' }
			'blocks.0.scale_weight': core.SafetensorsTensorInfo{ dtype: 'F32' }
		}
	})
	assert !detect_unscaled_fp8_policy(&core.SafetensorsHeader{
		metadata: { 'exl3_arch': 'flux1' }
		tensors:  {
			'blocks.0.w':     core.SafetensorsTensorInfo{ dtype: 'FP8' }
			'blocks.0.scale': core.SafetensorsTensorInfo{ dtype: 'F32' }
		}
	})
	assert !detect_unscaled_fp8_policy(&core.SafetensorsHeader{
		metadata: { 'exl3_arch': 'flux1' }
		tensors:  { 'blocks.0.w': core.SafetensorsTensorInfo{ dtype: 'BF16' } }
	})
	assert !detect_unscaled_fp8_policy(&core.SafetensorsHeader{
		metadata: { 'exl3_arch': 'sdxl' }
		tensors:  { 'blocks.0.w': core.SafetensorsTensorInfo{ dtype: 'F8_E4M3' } }
	})

	assert !detect_native_fp8_gemm_policy(&core.SafetensorsHeader{})
	assert detect_native_fp8_gemm_policy(&core.SafetensorsHeader{
		metadata: { 'use_native_fp8_gemm': ' TRUE ' }
	})
	assert !detect_native_fp8_gemm_policy(&core.SafetensorsHeader{
		metadata: { 'use_native_fp8_gemm': 'false' }
	})
	assert detect_native_fp8_gemm_policy(&core.SafetensorsHeader{
		metadata: { 'fp8_gemm_mode': ' Native ' }
	})
	assert !detect_native_fp8_gemm_policy(&core.SafetensorsHeader{
		metadata: { 'fp8_gemm_mode': 'dequant' }
	})
	assert detect_native_fp8_gemm_policy(&core.SafetensorsHeader{
		metadata: { 'quant_mode': ' FP8 ' }
	})
	assert !detect_native_fp8_gemm_policy(&core.SafetensorsHeader{
		metadata: { 'quant_mode': 'exl3' }
	})

	assert detect_svdquant_group_size(&core.SafetensorsHeader{
		metadata: { 'svdquant_group_size': ' 32 ' }
	}) == 32
	assert detect_svdquant_group_size(&core.SafetensorsHeader{
		metadata: { 'svdquant_group_size': '64' }
	}) == 64
	assert detect_svdquant_group_size(&core.SafetensorsHeader{
		metadata: { 'svdquant_group_size': '128' }
	}) == 128
	assert detect_svdquant_group_size(&core.SafetensorsHeader{
		metadata: { 'svdquant_group_size': '0' }
	}) == 0
	assert detect_svdquant_group_size(&core.SafetensorsHeader{
		metadata: { 'svdquant_group_size': '-32' }
	}) == 0
	assert detect_svdquant_group_size(&core.SafetensorsHeader{
		metadata: { 'svdquant_group_size': '48' }
	}) == 0
	assert detect_svdquant_group_size(&core.SafetensorsHeader{
		metadata: { 'svdquant_group_size': 'bad' }
	}) == 0

	assert svdquant_base_name('layers.0.proj.qweight') == 'layers.0.proj'
	assert svdquant_base_name('layers.0.proj.weight') == 'layers.0.proj'
	assert svdquant_base_name('layers.0.proj') == 'layers.0.proj'

	assert is_f32_dtype('F32') && is_f32_dtype(' fp32 ') && is_f32_dtype('FLOAT32')
	assert !is_f32_dtype('F16') && !is_f32_dtype('BF16')
	assert is_bf16_dtype_exact('BF16') && is_bf16_dtype_exact(' bfloat16 ')
	assert !is_bf16_dtype_exact('F16') && !is_bf16_dtype_exact('F32')
	assert is_bf16_dtype('bf16') && !is_bf16_dtype('BFLOAT16') && !is_bf16_dtype('F16')

	assert is_unused_diffusion_te_layer('lm_head')
	assert is_unused_diffusion_te_layer('lm_head.weight')
	assert !is_unused_diffusion_te_layer('lm_head_extra')
	assert !is_unused_diffusion_te_layer('model.embed_tokens.weight')

	key_hdr := core.SafetensorsHeader{
		path:    'm.safetensors'
		tensors: {
			'pref': core.SafetensorsTensorInfo{}
			'fb':   core.SafetensorsTensorInfo{}
		}
	}
	assert (resolve_manifest_tensor_key(&key_hdr, 'pref', 'fb') or { panic(err) }) == 'pref'
	assert (resolve_manifest_tensor_key(&key_hdr, 'miss', 'fb') or { panic(err) }) == 'fb'
	if _ := resolve_manifest_tensor_key(&key_hdr, 'miss1', 'miss2') {
		assert false, 'missing both preferred and fallback keys must fail'
	}

	exl3_validate_uploaded_suh_svh('l0', 'F16', 256, 128, 'F16', 512, 256) or { panic(err) }
	if _ := exl3_validate_uploaded_suh_svh('l0', 'F32', 256, 128, 'F16', 512, 256) {
		assert false, 'non-F16 suh must fail'
	}
	if _ := exl3_validate_uploaded_suh_svh('l0', 'F16', 256, 128, 'BF16', 512, 256) {
		assert false, 'non-F16 svh must fail'
	}
	if _ := exl3_validate_uploaded_suh_svh('l0', 'F16', 254, 128, 'F16', 512, 256) {
		assert false, 'wrong suh bytes must fail'
	}
	if _ := exl3_validate_uploaded_suh_svh('l0', 'F16', 256, 128, 'F16', 510, 256) {
		assert false, 'wrong svh bytes must fail'
	}
	if _ := exl3_validate_uploaded_suh_svh('l0', 'F16', 260, 130, 'F16', 512, 256) {
		assert false, 'non-128-aligned in_features must fail'
	}
	if _ := exl3_validate_uploaded_suh_svh('l0', 'F16', 256, 128, 'F16', 520, 260) {
		assert false, 'non-128-aligned out_features must fail'
	}
}

fn test_svdquant_validate_and_resolve_meta() {
	p1 := unsafe { &u8(u64(0x1000)) }
	p2 := unsafe { &f32(u64(0x2000)) }
	p3 := unsafe { &f32(u64(0x3000)) }
	p4 := voidptr(u64(0x4000))
	p5 := voidptr(u64(0x5000))
	p6 := voidptr(u64(0x6000))

	ok_sym := GpuSvdQuantLayer{
		name:         's'
		w_packed:     p1
		w_scale:      p2
		in_features:  64
		out_features: 4
		group_size:   32
		rank:         0
		symmetric:    true
	}
	validate_svdquant_layer(&ok_sym, 64, 4) or { panic(err) }

	ok_asym := GpuSvdQuantLayer{
		name:         'a'
		w_packed:     p1
		w_scale:      p2
		w_zero:       p3
		l1_bf16:      p4
		l2_bf16:      p5
		in_features:  64
		out_features: 4
		group_size:   64
		rank:         2
		symmetric:    false
	}
	validate_svdquant_layer(&ok_asym, 64, 4) or { panic(err) }

	bad_layers := [
		GpuSvdQuantLayer{ ...ok_sym, w_packed: unsafe { nil } },
		GpuSvdQuantLayer{ ...ok_sym, w_scale: unsafe { nil } },
		GpuSvdQuantLayer{ ...ok_sym, in_features: 32 },
		GpuSvdQuantLayer{ ...ok_sym, out_features: 8 },
		GpuSvdQuantLayer{ ...ok_sym, group_size: 0 },
		GpuSvdQuantLayer{ ...ok_sym, group_size: 48 },
		GpuSvdQuantLayer{ ...ok_sym, in_features: 96, group_size: 64 },
		GpuSvdQuantLayer{ ...ok_sym, symmetric: false, w_zero: unsafe { nil } },
		GpuSvdQuantLayer{ ...ok_sym, rank: -1 },
		GpuSvdQuantLayer{ ...ok_sym, rank: 2, l1_bf16: unsafe { nil }, l2_bf16: p5 },
		GpuSvdQuantLayer{ ...ok_sym, rank: 2, l1_bf16: p4, l2_bf16: unsafe { nil } },
	]
	for i, bl in bad_layers {
		k_chk := if i == 6 { 96 } else if i == 2 { 64 } else { 64 }
		if _ := validate_svdquant_layer(&bl, k_chk, 4) {
			assert false, 'bad_layers[${i}] must fail validate_svdquant_layer'
		}
	}

	// resolve_svdquant_layer: cached under full name and base name, symmetric/asymmetric views, and fail-closed guards.
	qw := GpuTensorBuf{
		name:    'blk.qweight'
		dev_ptr: voidptr(p1)
		bytes:   u64(4 * 32)
		dtype:   'U8'
	}
	mut ws_cached := GpuModelWeights{
		svdquant_layers: {
			'blk': ok_sym
		}
	}
	got_base := resolve_svdquant_layer(&ws_cached, &qw, 64, 4) or { panic(err) }
	assert got_base.name == 's'
	ws_cached.svdquant_layers['blk.qweight'] = ok_asym
	got_full := resolve_svdquant_layer(&ws_cached, &qw, 64, 4) or { panic(err) }
	assert got_full.name == 'a'

	mut ws_view := GpuModelWeights{
		dense_tensors: {
			'blk.weight_scale': GpuTensorBuf{ name: 'blk.weight_scale', dev_ptr: voidptr(p2), bytes: 32, dtype: 'F32' }
			'blk.weight_zero':  GpuTensorBuf{ name: 'blk.weight_zero', dev_ptr: voidptr(p3), bytes: 32, dtype: 'F32' }
			'blk.lowrank_a':    GpuTensorBuf{ name: 'blk.lowrank_a', dev_ptr: p4, bytes: 256, dtype: 'BF16' }
			'blk.lowrank_b':    GpuTensorBuf{ name: 'blk.lowrank_b', dev_ptr: p5, bytes: 16, dtype: 'BF16' }
			'blk.bias':         GpuTensorBuf{ name: 'blk.bias', dev_ptr: p6, bytes: 8, dtype: 'BFLOAT16' }
		}
	}
	resolved := resolve_svdquant_layer(&ws_view, &qw, 64, 4) or { panic(err) }
	assert !resolved.symmetric && resolved.group_size == 32 && resolved.rank == 2
	assert resolved.bias_bf16 == p6 && resolved.l1_bf16 == p4 && resolved.l2_bf16 == p5
	assert resolved.total_bytes == qw.bytes + 32

	// Alternate suffix names (qscales / proj_down / proj_up) symmetric view without bias.
	ws_alt := GpuModelWeights{
		dense_tensors: {
			'blk.qscales':   GpuTensorBuf{ name: 'blk.qscales', dev_ptr: voidptr(p2), bytes: 16, dtype: 'FLOAT32' }
			'blk.proj_down': GpuTensorBuf{ name: 'blk.proj_down', dev_ptr: p4, bytes: 256, dtype: 'BF16' }
			'blk.proj_up':   GpuTensorBuf{ name: 'blk.proj_up', dev_ptr: p5, bytes: 16, dtype: 'BF16' }
		}
	}
	resolved_alt := resolve_svdquant_layer(&ws_alt, &qw, 64, 4) or { panic(err) }
	assert resolved_alt.symmetric && resolved_alt.group_size == 64 && resolved_alt.rank == 2

	// Negative resolve cases.
	if _ := resolve_svdquant_layer(&ws_view, &GpuTensorBuf{ name: 'blk.qweight' }, 64, 4) {
		assert false, 'nil dev_ptr must fail'
	}
	if _ := resolve_svdquant_layer(&ws_view, &qw, 63, 4) {
		assert false, 'odd k_dim must fail'
	}
	if _ := resolve_svdquant_layer(&ws_view, &GpuTensorBuf{ name: 'blk.qweight', dev_ptr: voidptr(p1), bytes: 64 }, 64, 4) {
		assert false, 'short qweight must fail'
	}
	if _ := resolve_svdquant_layer(&GpuModelWeights{}, &qw, 64, 4) {
		assert false, 'missing scale must fail'
	}
	ws_bad_scale := GpuModelWeights{
		dense_tensors: {
			'blk.weight_scale': GpuTensorBuf{ name: 'blk.weight_scale', dev_ptr: voidptr(p2), bytes: 32, dtype: 'F16' }
		}
	}
	if _ := resolve_svdquant_layer(&ws_bad_scale, &qw, 64, 4) {
		assert false, 'non-F32 scale must fail'
	}
	ws_bad_scale_sz := GpuModelWeights{
		dense_tensors: {
			'blk.weight_scale': GpuTensorBuf{ name: 'blk.weight_scale', dev_ptr: voidptr(p2), bytes: 15, dtype: 'F32' }
		}
	}
	if _ := resolve_svdquant_layer(&ws_bad_scale_sz, &qw, 64, 4) {
		assert false, 'misaligned scale bytes must fail'
	}
	ws_bad_gs := GpuModelWeights{
		dense_tensors: {
			'blk.weight_scale': GpuTensorBuf{ name: 'blk.weight_scale', dev_ptr: voidptr(p2), bytes: 64, dtype: 'F32' }
		}
	}
	if _ := resolve_svdquant_layer(&ws_bad_gs, &qw, 64, 4) {
		assert false, 'group_size=16 (not multiple of 32) must fail'
	}
	mut ws_bad_zero := GpuModelWeights{
		dense_tensors: {
			'blk.weight_scale': GpuTensorBuf{ name: 'blk.weight_scale', dev_ptr: voidptr(p2), bytes: 32, dtype: 'F32' }
			'blk.weight_zero':  GpuTensorBuf{ name: 'blk.weight_zero', dev_ptr: voidptr(p3), bytes: 16, dtype: 'F32' }
		}
	}
	if _ := resolve_svdquant_layer(&ws_bad_zero, &qw, 64, 4) {
		assert false, 'mismatched zero bytes must fail'
	}
	ws_half_lr := GpuModelWeights{
		dense_tensors: {
			'blk.weight_scale': GpuTensorBuf{ name: 'blk.weight_scale', dev_ptr: voidptr(p2), bytes: 32, dtype: 'F32' }
			'blk.lowrank_a':    GpuTensorBuf{ name: 'blk.lowrank_a', dev_ptr: p4, bytes: 256, dtype: 'BF16' }
		}
	}
	if _ := resolve_svdquant_layer(&ws_half_lr, &qw, 64, 4) {
		assert false, 'lowrank_a without lowrank_b must fail'
	}
	ws_bad_lr_dt := GpuModelWeights{
		dense_tensors: {
			'blk.weight_scale': GpuTensorBuf{ name: 'blk.weight_scale', dev_ptr: voidptr(p2), bytes: 32, dtype: 'F32' }
			'blk.lowrank_a':    GpuTensorBuf{ name: 'blk.lowrank_a', dev_ptr: p4, bytes: 256, dtype: 'F16' }
			'blk.lowrank_b':    GpuTensorBuf{ name: 'blk.lowrank_b', dev_ptr: p5, bytes: 16, dtype: 'BF16' }
		}
	}
	if _ := resolve_svdquant_layer(&ws_bad_lr_dt, &qw, 64, 4) {
		assert false, 'non-BF16 lowrank must fail'
	}
	ws_bad_lr_b := GpuModelWeights{
		dense_tensors: {
			'blk.weight_scale': GpuTensorBuf{ name: 'blk.weight_scale', dev_ptr: voidptr(p2), bytes: 32, dtype: 'F32' }
			'blk.lowrank_a':    GpuTensorBuf{ name: 'blk.lowrank_a', dev_ptr: p4, bytes: 256, dtype: 'BF16' }
			'blk.lowrank_b':    GpuTensorBuf{ name: 'blk.lowrank_b', dev_ptr: p5, bytes: 14, dtype: 'BF16' }
		}
	}
	if _ := resolve_svdquant_layer(&ws_bad_lr_b, &qw, 64, 4) {
		assert false, 'mismatched lowrank_b bytes must fail'
	}
	ws_bad_bias := GpuModelWeights{
		dense_tensors: {
			'blk.weight_scale': GpuTensorBuf{ name: 'blk.weight_scale', dev_ptr: voidptr(p2), bytes: 32, dtype: 'F32' }
			'blk.bias':         GpuTensorBuf{ name: 'blk.bias', dev_ptr: p6, bytes: 6, dtype: 'BF16' }
		}
	}
	if _ := resolve_svdquant_layer(&ws_bad_bias, &qw, 64, 4) {
		assert false, 'short bias must fail'
	}
	ws_empty_base := GpuModelWeights{
		dense_tensors: {
			'.weight_scale': GpuTensorBuf{ name: '.weight_scale', dev_ptr: voidptr(p2), bytes: 32, dtype: 'F32' }
		}
	}
	empty_qw := GpuTensorBuf{
		name:    ''
		dev_ptr: voidptr(p1)
		bytes:   u64(4 * 32)
		dtype:   'U8'
	}
	if _ := resolve_svdquant_layer(&ws_empty_base, &empty_qw, 64, 4) {
		assert false, 'empty base tensor name must fail'
	}
}

fn test_gpu_run_stats_summary_and_lora_activity() {
	s_zero := GpuRunStats{}
	assert !s_zero.has_lora_activity()
	assert s_zero.format_summary() == 'steps=0 linear_calls=0 lora_calls=0 finite_checks=0'

	s_lora := GpuRunStats{
		steps:         2
		linear_calls:  5
		lora_calls:    1
		finite_checks: 3
	}
	assert s_lora.has_lora_activity()
	assert s_lora.format_summary() == 'steps=2 linear_calls=5 lora_calls=1 finite_checks=3'
}
