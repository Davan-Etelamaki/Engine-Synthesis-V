// Unit tests for canonical EXL3 linear descriptors: sharded safetensors header
// discovery, incomplete triplet default-DENY rejection, quantization.json manifest
// conversion, codebook ID mapping, bounded scratch sizing, and GPU wrapper
// dimension/pointer/alignment error guards.
module gpu_weights

import encoding.binary
import os
import diffusion.core

fn write_test_safetensors(path string, header_json string, payload_bytes int) {
	hdr := header_json.bytes()
	mut buf := []u8{len: 8 + hdr.len + payload_bytes}
	binary.little_endian_put_u64(mut buf[..8], u64(hdr.len))
	for i, b in hdr {
		buf[8 + i] = b
	}
	os.write_file_array(path, buf) or { panic(err) }
}

fn test_exl3_codebook_id_and_scratch_bytes() {
	assert core.exl3_codebook_id(false, false) == 0
	assert core.exl3_codebook_id(true, false) == 1
	assert core.exl3_codebook_id(false, true) == 2
	assert core.exl3_codebook_id(true, true) == 2

	assert core.exl3_scratch_bytes(0, 128, 256) == 0
	assert core.exl3_scratch_bytes(4, 0, 256) == 0
	assert core.exl3_scratch_bytes(4, 128, -1) == 0
	// work_x = 4 * 128 * 2 = 1024; w_f16 = 128 * 256 * 2 = 65536
	assert core.exl3_scratch_bytes(4, 128, 256) == 66560
}

fn test_discover_exl3_sharded_layers_and_index() {
	tmp := os.join_path(os.temp_dir(), 'esv_exl3_linear_ok_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}

	s0_hdr := '{"model.layers.0.q_proj.trellis":{"dtype":"I16","shape":[8,16,64],"data_offsets":[0,16384]},"model.layers.0.q_proj.suh":{"dtype":"F16","shape":[128],"data_offsets":[16384,16640]},"model.layers.0.q_proj.svh":{"dtype":"F16","shape":[256],"data_offsets":[16640,17152]},"model.layers.0.q_proj.mcg":{"dtype":"I32","shape":[1],"data_offsets":[17152,17156]},"model.embed_tokens.weight":{"dtype":"BF16","shape":[16,128],"data_offsets":[17156,21252]}}'
	s1_hdr := '{"model.layers.1.v_proj.trellis":{"dtype":"I16","shape":[8,16,64],"data_offsets":[0,16384]},"model.layers.1.v_proj.suh":{"dtype":"F16","shape":[128],"data_offsets":[16384,16640]},"model.layers.1.v_proj.svh":{"dtype":"F16","shape":[256],"data_offsets":[16640,17152]},"model.layers.1.v_proj.mul1":{"dtype":"I32","shape":[1],"data_offsets":[17156,17160]}}'
	write_test_safetensors(os.join_path(tmp, 'model-00001-of-00002.safetensors'), s0_hdr, 22000)
	write_test_safetensors(os.join_path(tmp, 'model-00002-of-00002.safetensors'), s1_hdr, 18000)
	idx_json := '{"weight_map":{"model.layers.0.q_proj.trellis":"model-00001-of-00002.safetensors","model.layers.1.v_proj.trellis":"model-00002-of-00002.safetensors"}}'
	os.write_file(os.join_path(tmp, 'model.safetensors.index.json'), idx_json) or { panic(err) }

	layout := core.discover_exl3_sharded_layers(tmp) or { panic(err) }
	assert layout.index_used
	assert layout.total_shards == 2
	assert layout.layers.len == 2
	assert layout.total_trellis_bytes == 32768
	assert layout.retained_tensors == ['model.embed_tokens.weight']

	l0 := layout.layers[0]
	assert l0.name == 'model.layers.0.q_proj'
	assert l0.bits_per_weight == 4
	assert l0.codebook_id == 1
	assert l0.in_features == 128 && l0.out_features == 256
	assert l0.mcg && !l0.mul1

	l1 := layout.layers[1]
	assert l1.name == 'model.layers.1.v_proj'
	assert l1.bits_per_weight == 4
	assert l1.codebook_id == 2
	assert !l1.mcg && l1.mul1
}

fn test_discover_exl3_sharded_layers_rejects_incomplete_triplets() {
	tmp := os.join_path(os.temp_dir(), 'esv_exl3_linear_bad_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}

	// Missing svh must default-DENY.
	bad_hdr := '{"layer.0.trellis":{"dtype":"I16","shape":[8,16,64],"data_offsets":[0,16384]},"layer.0.suh":{"dtype":"F16","shape":[128],"data_offsets":[16384,16640]}}'
	write_test_safetensors(os.join_path(tmp, 'partial.safetensors'), bad_hdr, 17000)
	if _ := core.discover_exl3_sharded_layers(tmp) {
		assert false, 'incomplete EXL3 triplet must fail'
	}

	// Missing dir must fail.
	if _ := core.discover_exl3_sharded_layers(os.join_path(tmp, 'missing')) {
		assert false, 'missing dir must fail'
	}
}

fn test_exl3_manifest_to_descriptors_and_gpu_guards() {
	tmp := os.join_path(os.temp_dir(), 'esv_exl3_manifest_desc_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}

	os.write_file_array(os.join_path(tmp, 'block0.safetensors'), []u8{len: 32, init: u8(1)}) or {
		panic(err)
	}
	qjson := '{"schema_version":1,"format":"exl3","bits":5,"complete":true,"layers":[{"name":"blocks.0.attn.to_q","file":"block0.safetensors","bits":5,"in_features":128,"out_features":256,"mcg":false,"mul1":true,"bias":true}]}'
	os.write_file(os.join_path(tmp, 'quantization.json'), qjson) or { panic(err) }

	manifest, descs := core.load_exl3_diffusion_descriptors(tmp, false) or { panic(err) }
	assert manifest.complete
	assert descs.len == 1
	d := descs[0]
	assert d.name == 'blocks.0.attn.to_q'
	assert d.bits_per_weight == 5
	assert d.codebook_id == 2
	assert d.has_bias

	// Verify exl3_manifest_to_descriptors rejects empty manifest.
	empty_m := core.Exl3DiffusionManifest{}
	if _ := core.exl3_manifest_to_descriptors(&empty_m) {
		assert false, 'empty manifest must fail'
	}

	// GPU forward wrapper default-DENY error guards (no CUDA hardware needed).
	dummy_ptr := unsafe { voidptr(uint(0x1000)) }
	nil_ptr := unsafe { voidptr(nil) }
	assert core.exl3_linear_forward_f16_gpu(&d, dummy_ptr, dummy_ptr, dummy_ptr, dummy_ptr, dummy_ptr,
		dummy_ptr, dummy_ptr, 0, nil_ptr) == -1
	bad_align := core.Exl3LinearDesc{
		in_features:     130
		out_features:    256
		bits_per_weight: 4
		codebook_id:     0
	}
	assert core.exl3_linear_forward_f16_gpu(&bad_align, dummy_ptr, dummy_ptr, nil_ptr, nil_ptr,
		dummy_ptr, dummy_ptr, dummy_ptr, 1, nil_ptr) == -2
	bad_bpw := core.Exl3LinearDesc{
		in_features:     128
		out_features:    256
		bits_per_weight: 9
		codebook_id:     0
	}
	assert core.exl3_linear_forward_f16_gpu(&bad_bpw, dummy_ptr, dummy_ptr, nil_ptr, nil_ptr,
		dummy_ptr, dummy_ptr, dummy_ptr, 1, nil_ptr) == -3
	bad_cb := core.Exl3LinearDesc{
		in_features:     128
		out_features:    256
		bits_per_weight: 4
		codebook_id:     15
	}
	assert core.exl3_linear_forward_f16_gpu(&bad_cb, dummy_ptr, dummy_ptr, nil_ptr, nil_ptr,
		dummy_ptr, dummy_ptr, dummy_ptr, 1, nil_ptr) == -4
	bad_exlr8_align := core.Exl3LinearDesc{
		in_features:     64
		out_features:    256
		bits_per_weight: 4
		codebook_id:     6
	}
	assert core.exl3_linear_forward_f16_gpu(&bad_exlr8_align, dummy_ptr, dummy_ptr, dummy_ptr, dummy_ptr,
		dummy_ptr, dummy_ptr, dummy_ptr, 1, nil_ptr) == -2
	exlr8_desc := core.Exl3LinearDesc{
		in_features:     128
		out_features:    256
		bits_per_weight: 4
		codebook_id:     6
	}
	assert core.exl3_linear_forward_f16_gpu(&exlr8_desc, dummy_ptr, dummy_ptr, nil_ptr, dummy_ptr,
		dummy_ptr, dummy_ptr, dummy_ptr, 1, nil_ptr) == -8
	bad_half := core.Exl3LinearDesc{
		in_features:     128
		out_features:    256
		bits_per_weight: 105
		codebook_id:     0
	}
	assert core.exl3_linear_forward_f16_gpu(&bad_half, dummy_ptr, dummy_ptr, nil_ptr, nil_ptr,
		dummy_ptr, dummy_ptr, dummy_ptr, 1, nil_ptr) == -5
	bad_pair := core.Exl3LinearDesc{
		in_features:     128
		out_features:    256
		bits_per_weight: 7
		codebook_id:     3
	}
	assert core.exl3_linear_forward_f16_gpu(&bad_pair, dummy_ptr, dummy_ptr, nil_ptr, nil_ptr,
		dummy_ptr, dummy_ptr, dummy_ptr, 1, nil_ptr) == -6
	assert core.exl3_linear_forward_f16_gpu(&d, nil_ptr, dummy_ptr, nil_ptr, nil_ptr, dummy_ptr,
		dummy_ptr, dummy_ptr, 1, nil_ptr) == -7
	assert core.exl3_linear_forward_f16_gpu(&d, dummy_ptr, dummy_ptr, dummy_ptr, nil_ptr, nil_ptr,
		dummy_ptr, dummy_ptr, 1, nil_ptr) == -8
}

fn test_exl3_mul1_mul24_and_suh_svh_validation() {
	// Direct helper: cb=0 (neither), cb=1 (mcg), cb=2 (mul1 0x83DCD12D), cb=5 (mul24 0x00DCD12D).
	assert (core.exl3_codebook_id_from_mul1_bytes(false, false, []) or { panic(err) }) == 0
	assert (core.exl3_codebook_id_from_mul1_bytes(true, false, []) or { panic(err) }) == 1
	assert (core.exl3_codebook_id_from_mul1_bytes(false, true, [u8(0x2d), 0xd1, 0xdc, 0x83]) or {
		panic(err)
	}) == 2
	assert (core.exl3_codebook_id_from_mul1_bytes(false, true, [u8(0x2d), 0xd1, 0xdc, 0x00]) or {
		panic(err)
	}) == 5
	if _ := core.exl3_codebook_id_from_mul1_bytes(false, true, [u8(0x2d), 0xd1]) {
		assert false, 'truncated .mul1 selector must fail'
	}

	// Real sharded safetensors discovery reads .mul1 bytes (0x00DCD12D -> cb=5).
	tmp := os.join_path(os.temp_dir(), 'esv_exl3_mul24_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	hdr_s := '{"m.l0.trellis":{"dtype":"I16","shape":[8,16,64],"data_offsets":[0,16384]},"m.l0.suh":{"dtype":"F16","shape":[128],"data_offsets":[16384,16640]},"m.l0.svh":{"dtype":"F16","shape":[256],"data_offsets":[16640,17152]},"m.l0.mul1":{"dtype":"I32","shape":[1],"data_offsets":[17152,17156]}}'
	hdr := hdr_s.bytes()
	mut buf := []u8{len: 8 + hdr.len + 17156}
	binary.little_endian_put_u64(mut buf[..8], u64(hdr.len))
	for i, b in hdr {
		buf[8 + i] = b
	}
	binary.little_endian_put_u32(mut buf[8 + hdr.len + 17152..8 + hdr.len + 17156], u32(0x00DCD12D))
	os.write_file_array(os.join_path(tmp, 'mul24.safetensors'), buf) or { panic(err) }
	layout := core.discover_exl3_sharded_layers(tmp) or { panic(err) }
	assert layout.layers.len == 1 && layout.layers[0].codebook_id == 5

	// Reject non-F16 dtype, wrong byte length, and non-128-aligned SD1.5 ch=320 suh/svh.
	ok_suh := core.SafetensorsTensorInfo{ dtype: 'F16', length: 256 }
	ok_svh := core.SafetensorsTensorInfo{ dtype: 'F16', length: 512 }
	bad_dtype := core.SafetensorsTensorInfo{ dtype: 'BF16', length: 256 }
	bad_len := core.SafetensorsTensorInfo{ dtype: 'F16', length: 254 }
	core.exl3_validate_suh_svh_meta('l', &ok_suh, 128, &ok_svh, 256) or { panic(err) }
	if _ := core.exl3_validate_suh_svh_meta('l', &bad_dtype, 128, &ok_svh, 256) {
		assert false, 'non-F16 suh must fail'
	}
	if _ := core.exl3_validate_suh_svh_meta('l', &ok_suh, 128, &bad_len, 256) {
		assert false, 'wrong-length svh must fail'
	}
	if _ := exl3_validate_uploaded_suh_svh('sd15.ch320', 'F16', 640, 320, 'F16', 256, 128) {
		assert false, 'non-128-aligned in_features=320 with suh must fail'
	}
	if _ := exl3_validate_uploaded_suh_svh('sd15.ch320', 'F16', 256, 128, 'F16', 640, 320) {
		assert false, 'non-128-aligned out_features=320 with svh must fail'
	}
}

fn test_exl3_dequant_cache_vram_and_cap_bounds() {
	gib := u64(1024) * 1024 * 1024
	assert core.exl3_dequant_cache_min_free_vram_bytes >= u64(8) * gib
	assert core.exl3_dequant_cache_max_bytes <= u64(4) * gib

	// 1024 x 1024 matrix -> 2 MiB BF16 persistent + 4 MiB FP32 transient = 6 MiB peak.
	k_dim := 1024
	n_dim := 1024
	bf16_bytes := u64(k_dim) * u64(n_dim) * u64(2)
	f32_bytes := u64(k_dim) * u64(n_dim) * u64(4)
	peak_bytes := bf16_bytes + f32_bytes
	exact_min_free := core.exl3_dequant_cache_min_free_vram_bytes + peak_bytes

	// Must reject when free VRAM would leave < 8 GiB headroom.
	assert !core.exl3_dequant_cache_can_fit(exact_min_free - 1, 0, k_dim, n_dim)
	assert !core.exl3_dequant_cache_can_fit(u64(8) * gib, 0, k_dim, n_dim)

	// Must reject when current_cached_bytes + bf16_bytes > 4 GiB cap.
	over_cap_cached := core.exl3_dequant_cache_max_bytes - bf16_bytes + 1
	assert !core.exl3_dequant_cache_can_fit(u64(24) * gib, over_cap_cached, k_dim, n_dim)
	assert !core.exl3_dequant_cache_can_fit(u64(24) * gib, core.exl3_dequant_cache_max_bytes, k_dim, n_dim)

	// Must accept when both free-VRAM headroom and cache cap bounds are satisfied.
	exact_cap_cached := core.exl3_dequant_cache_max_bytes - bf16_bytes
	assert core.exl3_dequant_cache_can_fit(exact_min_free, 0, k_dim, n_dim)
	assert core.exl3_dequant_cache_can_fit(exact_min_free, exact_cap_cached, k_dim, n_dim)
}
