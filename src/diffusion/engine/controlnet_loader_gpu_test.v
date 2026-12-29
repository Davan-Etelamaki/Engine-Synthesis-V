// Scope: GPU unit and parity tests for Classic/SD3.5 ControlNet safetensors loading
// and GPU LoRA BF16 normalization.
// Targets: load_gpu_classic_controlnet_weights, load_gpu_sd35_controlnet_weights, normalize_gpu_lora_weights_bf16.
// Invariants: CUDA device present; exact key normalization, VRAM/workspace accounting, D2H payload parity, clean free.
module engine

import cuda
import encoding.binary
import math
import os
import diffusion.gpu_weights

struct CnlGpuTensorSpec {
	name  string
	dtype string
	shape []i64
	bytes int
}

fn cnl_gpu_write_safetensors(path string, tensors []CnlGpuTensorSpec, meta map[string]string) {
	mut parts := []string{}
	if meta.len > 0 {
		mut m_parts := []string{}
		mut m_keys := meta.keys()
		m_keys.sort()
		for k in m_keys {
			m_parts << '"${k}":"${meta[k]}"'
		}
		parts << '"__metadata__":{${m_parts.join(',')}}'
	}
	mut offset := u64(0)
	for t in tensors {
		mut s_parts := []string{}
		for d in t.shape {
			s_parts << '${d}'
		}
		end := offset + u64(t.bytes)
		parts << '"${t.name}":{"dtype":"${t.dtype}","shape":[${s_parts.join(',')}],"data_offsets":[${offset},${end}]}'
		offset = end
	}
	hdr := '{${parts.join(',')}}'
	hdr_bytes := hdr.bytes()
	hdr_len := u64(hdr_bytes.len)
	mut out := []u8{len: 8 + hdr_bytes.len + int(offset)}
	for i in 0 .. 8 {
		out[i] = u8((hdr_len >> (i * 8)) & u64(0xff))
	}
	for i, b in hdr_bytes {
		out[8 + i] = b
	}
	os.write_file_array(path, out) or { panic(err) }
}

struct CnlRawTensor {
	name  string
	dtype string
	shape []i64
	data  []u8
}

fn cnl_write_safetensors_with_data(path string, tensors []CnlRawTensor, meta map[string]string) {
	mut parts := []string{}
	if meta.len > 0 {
		mut m_parts := []string{}
		mut m_keys := meta.keys()
		m_keys.sort()
		for k in m_keys {
			m_parts << '"${k}":"${meta[k]}"'
		}
		parts << '"__metadata__":{${m_parts.join(',')}}'
	}
	mut offset := u64(0)
	for t in tensors {
		mut s_parts := []string{}
		for d in t.shape {
			s_parts << '${d}'
		}
		end := offset + u64(t.data.len)
		parts << '"${t.name}":{"dtype":"${t.dtype}","shape":[${s_parts.join(',')}],"data_offsets":[${offset},${end}]}'
		offset = end
	}
	hdr_bytes := '{${parts.join(',')}}'.bytes()
	hdr_len := u64(hdr_bytes.len)
	mut out := []u8{len: 8 + hdr_bytes.len + int(offset)}
	binary.little_endian_put_u64(mut out[..8], hdr_len)
	for i, b in hdr_bytes {
		out[8 + i] = b
	}
	mut pos := 8 + hdr_bytes.len
	for t in tensors {
		for b in t.data {
			out[pos] = b
			pos++
		}
	}
	os.write_file_array(path, out) or { panic(err) }
}

fn cnl_f32_to_bf16_u16(v f32) u16 {
	bits := math.f32_bits(v)
	// IEEE-754 round-to-nearest-even from FP32 to BF16.
	lsb := (bits >> 16) & u32(1)
	return u16((bits + u32(0x7fff) + lsb) >> 16)
}

fn cnl_bf16_u16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

fn cnl_f32_to_f16_u16(v f32) u16 {
	bits := math.f32_bits(v)
	sign := u16((bits >> 16) & u32(0x8000))
	exp := int((bits >> 23) & u32(0xff)) - 127 + 15
	frac := bits & u32(0x007fffff)
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | u16(0x7c00)
	}
	return sign | u16(exp << 10) | u16(frac >> 13)
}

// Scope: Direct unit and GPU tests for load_gpu_classic_controlnet_weights.
// Targets: load_gpu_classic_controlnet_weights.
// Invariants: Reject missing/corrupt/mismatched-arch/unsupported-EXL3/empty-prefix/incomplete-EXL3/
// truncated-EOF/duplicate-normalized-key files; on CUDA verify exact key normalization, VRAM/workspace
// accounting, D2H payload parity, and clean rollback/free.
fn test_load_gpu_classic_controlnet_weights_validation_and_gpu() {
	$if !cuda ? {
		assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	}
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	tmp := os.join_path(os.temp_dir(), 'esv_classic_cn_load_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}

	// 1. Missing file and corrupt header fail closed.
	if _ := load_gpu_classic_controlnet_weights(os.join_path(tmp, 'missing.safetensors'),
		.sdxl, unsafe { nil })
	{
		assert false, 'missing classic CN file must fail'
	}
	corrupt_p := os.join_path(tmp, 'corrupt.safetensors')
	os.write_file_array(corrupt_p, [u8(0xff), 0x00, 0x01]) or { panic(err) }
	if _ := load_gpu_classic_controlnet_weights(corrupt_p, .sdxl, unsafe { nil }) {
		assert false, 'corrupt classic CN header must fail'
	}

	// 2. Arch mismatch fails closed.
	sd15_p := os.join_path(tmp, 'sd15_only.safetensors')
	cnl_gpu_write_safetensors(sd15_p, [
		CnlGpuTensorSpec{'down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight', 'F16', [
			i64(2),
			i64(768),
		], 2 * 768 * 2},
	], map[string]string{})
	if _ := load_gpu_classic_controlnet_weights(sd15_p, .sdxl, unsafe { nil }) {
		assert false, 'SD1.5 classic CN loaded as SDXL must fail'
	}

	// 3. Unsupported EXL3 .q_weight suffix fails closed.
	bad_exl3_p := os.join_path(tmp, 'bad_qweight.safetensors')
	cnl_gpu_write_safetensors(bad_exl3_p, [
		CnlGpuTensorSpec{'add_embedding.linear_1.weight', 'F16', [i64(2), i64(2816)], 2 * 2816 * 2},
		CnlGpuTensorSpec{'down_blocks.0.resnets.0.conv1.q_weight', 'U16', [i64(4), i64(4)], 32},
	], map[string]string{})
	load_gpu_classic_controlnet_weights(bad_exl3_p, .sdxl, unsafe { nil }) or {
		assert err.msg().contains('unsupported EXL3 tensor layout'), 'unexpected err: ${err}'
	}
	if _ := load_gpu_classic_controlnet_weights(bad_exl3_p, .sdxl, unsafe { nil }) {
		assert false, 'unsupported .q_weight layout must fail'
	}

	// 4. Empty EXL3 prefix ('.trellis') fails closed with exact guard message.
	empty_pfx_p := os.join_path(tmp, 'empty_exl3_pfx.safetensors')
	cnl_gpu_write_safetensors(empty_pfx_p, [
		CnlGpuTensorSpec{'add_embedding.linear_1.weight', 'F16', [i64(2), i64(2816)], 2 * 2816 * 2},
		CnlGpuTensorSpec{'.trellis', 'U16', [i64(4)], 8},
	], map[string]string{})
	mut classic_empty_pfx_err := ''
	load_gpu_classic_controlnet_weights(empty_pfx_p, .sdxl, unsafe { nil }) or {
		classic_empty_pfx_err = err.msg()
	}
	assert classic_empty_pfx_err.contains('empty EXL3 layer prefix'), 'expected empty EXL3 prefix guard, got: ${classic_empty_pfx_err}'

	// 5. Incomplete EXL3 triplet (missing .suh/.svh) fails closed before GPU upload.
	inc_exl3_p := os.join_path(tmp, 'incomplete_exl3.safetensors')
	cnl_gpu_write_safetensors(inc_exl3_p, [
		CnlGpuTensorSpec{'add_embedding.linear_1.weight', 'F16', [i64(2), i64(2816)], 2 * 2816 * 2},
		CnlGpuTensorSpec{'down_blocks.0.resnets.0.conv1.trellis', 'U16', [i64(4), i64(4)], 32},
	], map[string]string{})
	if _ := load_gpu_classic_controlnet_weights(inc_exl3_p, .sdxl, unsafe { nil }) {
		assert false, 'incomplete EXL3 triplet must fail'
	}

	// 6. Truncated file (data_offsets past EOF) fails closed.
	trunc_p := os.join_path(tmp, 'trunc_sdxl.safetensors')
	cnl_gpu_write_safetensors(trunc_p, [
		CnlGpuTensorSpec{'add_embedding.linear_1.weight', 'F16', [i64(2), i64(2816)], 2 * 2816 * 2},
	], map[string]string{})
	raw_trunc := os.read_bytes(trunc_p) or { panic(err) }
	os.write_file_array(trunc_p, raw_trunc[..raw_trunc.len - 16]) or { panic(err) }
	if _ := load_gpu_classic_controlnet_weights(trunc_p, .sdxl, unsafe { nil }) {
		assert false, 'truncated classic CN payload must fail'
	}

	// 7. Valid structured Diffusers-keyed SDXL ControlNet + duplicate normalized key case.
	mut cond_payload := []u8{len: 8 * 2}
	for i in 0 .. 8 {
		binary.little_endian_put_u16(mut cond_payload[i * 2..i * 2 + 2], cnl_f32_to_bf16_u16(f32(i +
			1) * 0.5))
	}
	mut mid_payload := []u8{len: 4 * 2}
	for i in 0 .. 4 {
		binary.little_endian_put_u16(mut mid_payload[i * 2..i * 2 + 2], cnl_f32_to_f16_u16(f32(i) - 1.5))
	}
	valid_sdxl_p := os.join_path(tmp, 'valid_sdxl.safetensors')
	cnl_write_safetensors_with_data(valid_sdxl_p, [
		CnlRawTensor{
			name:  'controlnet_cond_embedding.conv_in.weight'
			dtype: 'BF16'
			shape: [i64(2), 4]
			data:  cond_payload
		},
		CnlRawTensor{
			name:  'controlnet_mid_block.weight'
			dtype: 'F16'
			shape: [i64(2), 2]
			data:  mid_payload
		},
		CnlRawTensor{
			name:  'down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight'
			dtype: 'F16'
			shape: [i64(1), 2048]
			data:  []u8{len: 2048 * 2, init: u8(0x3c)}
		},
	], map[string]string{})

	dup_norm_p := os.join_path(tmp, 'dup_norm_sdxl.safetensors')
	cnl_write_safetensors_with_data(dup_norm_p, [
		CnlRawTensor{
			name:  'controlnet_mid_block.weight'
			dtype: 'BF16'
			shape: [i64(2), 2]
			data:  mid_payload
		},
		CnlRawTensor{
			name:  'mid_zero_conv.weight'
			dtype: 'BF16'
			shape: [i64(2), 2]
			data:  mid_payload
		},
		CnlRawTensor{
			name:  'down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight'
			dtype: 'F16'
			shape: [i64(1), 2048]
			data:  []u8{len: 2048 * 2, init: u8(0x3c)}
		},
	], map[string]string{})

	$if cuda ? {
		stream := cuda.stream_create_non_blocking()
		defer {
			cuda.stream_destroy(stream)
		}
		mut w := load_gpu_classic_controlnet_weights(valid_sdxl_p, .sdxl, stream) or {
			panic('expected valid SDXL classic CN load to succeed on CUDA: ${err}')
		}
		defer {
			gpu_weights.free_gpu_weights(mut w)
		}
		assert w.arch == .sdxl
		assert 'cond_embed_convs.0.weight' in w.dense_tensors
		assert 'mid_zero_conv.weight' in w.dense_tensors
		assert 'down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight' in w.dense_tensors
		assert w.dense_tensors.len == 3
		cond_t := w.dense_tensors['cond_embed_convs.0.weight'] or {
			panic('missing cond_embed_convs.0.weight')
		}
		assert cond_t.dtype == 'BF16' && cond_t.bytes == u64(cond_payload.len)
		assert cond_t.shape == [i64(2), 4]
		assert w.workspace_bytes >= u64(cond_payload.len)
		expected_data_bytes := u64(cond_payload.len + mid_payload.len + 2048 * 2)
		assert w.total_vram_bytes >= expected_data_bytes
		// D2H byte-exact readback verification.
		mut got := []u8{len: cond_payload.len}
		assert cuda.memcpy_async(unsafe { voidptr(got.data) }, cond_t.dev_ptr, u64(cond_payload.len),
			cuda.cuda_memcpy_device_to_host, stream) == 0
		assert cuda.stream_synchronize(stream) == 0
		assert got == cond_payload

		// Duplicate normalized dense keys must fail closed with rollback.
		if _ := load_gpu_classic_controlnet_weights(dup_norm_p, .sdxl, stream) {
			assert false, 'duplicate normalized dense key must fail closed'
		}
	} $else {
		if _ := load_gpu_classic_controlnet_weights(valid_sdxl_p, .sdxl, unsafe { nil }) {
			assert false, 'classic CN GPU upload must fail closed in CPU stub build'
		}
	}
}

// Scope: Direct unit and GPU tests for load_gpu_sd35_controlnet_weights.
// Targets: load_gpu_sd35_controlnet_weights.
// Invariants: Reject missing/corrupt/wrong-arch/missing-control-proj/zero-blocks/unsupported-EXL3/
// empty-prefix/incomplete-EXL3/truncated files; on CUDA verify Diffusers->native key normalization,
// exact num_blocks return, D2H payload parity, and clean free.
fn test_load_gpu_sd35_controlnet_weights_validation_and_gpu() {
	$if !cuda ? {
		assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	}
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	tmp := os.join_path(os.temp_dir(), 'esv_sd35_cn_load_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}

	// 1. Missing and corrupt files fail closed.
	if _, _ := load_gpu_sd35_controlnet_weights(os.join_path(tmp, 'missing.safetensors'),
		unsafe { nil })
	{
		assert false, 'missing SD3.5 CN file must fail'
	}
	corrupt_p := os.join_path(tmp, 'corrupt.safetensors')
	os.write_file_array(corrupt_p, [u8(1), 2, 3, 4]) or { panic(err) }
	if _, _ := load_gpu_sd35_controlnet_weights(corrupt_p, unsafe { nil }) {
		assert false, 'corrupt SD3.5 CN header must fail'
	}

	// 2. Wrong metadata arch fails closed.
	wrong_arch_p := os.join_path(tmp, 'wrong_arch.safetensors')
	cnl_gpu_write_safetensors(wrong_arch_p, [
		CnlGpuTensorSpec{'pos_embed.proj.weight', 'BF16', [i64(4), i64(4)], 32},
		CnlGpuTensorSpec{'transformer_blocks.0.attn.weight', 'BF16', [i64(4), i64(4)], 32},
	], {
		'exl3_arch': 'sdxl'
	})
	if _, _ := load_gpu_sd35_controlnet_weights(wrong_arch_p, unsafe { nil }) {
		assert false, 'wrong arch metadata must fail SD3.5 CN load'
	}

	// 3. Missing control_proj / pos_embed.proj fails closed.
	no_proj_p := os.join_path(tmp, 'no_proj.safetensors')
	cnl_gpu_write_safetensors(no_proj_p, [
		CnlGpuTensorSpec{'joint_blocks.0.x_block.attn.qkv.weight', 'BF16', [i64(4), i64(4)], 32},
	], map[string]string{})
	if _, _ := load_gpu_sd35_controlnet_weights(no_proj_p, unsafe { nil }) {
		assert false, 'missing control_proj must fail SD3.5 CN load'
	}

	// 4. Zero joint_blocks / zero_out_projs fails closed.
	no_blocks_p := os.join_path(tmp, 'no_blocks.safetensors')
	cnl_gpu_write_safetensors(no_blocks_p, [
		CnlGpuTensorSpec{'pos_embed.proj.weight', 'BF16', [i64(4), i64(4)], 32},
	], map[string]string{})
	if _, _ := load_gpu_sd35_controlnet_weights(no_blocks_p, unsafe { nil }) {
		assert false, 'zero joint_blocks must fail SD3.5 CN load'
	}

	// 5. Unsupported EXL3 .q_weight, empty prefix, and incomplete triplet fail closed.
	bad_exl3_p := os.join_path(tmp, 'bad_exl3.safetensors')
	cnl_gpu_write_safetensors(bad_exl3_p, [
		CnlGpuTensorSpec{'pos_embed.proj.weight', 'BF16', [i64(4), i64(4)], 32},
		CnlGpuTensorSpec{'transformer_blocks.0.attn.q_weight', 'U16', [i64(4), i64(4)], 32},
	], map[string]string{})
	mut sd35_bad_exl3_err := ''
	load_gpu_sd35_controlnet_weights(bad_exl3_p, unsafe { nil }) or {
		sd35_bad_exl3_err = err.msg()
	}
	assert sd35_bad_exl3_err.contains('unsupported EXL3 tensor layout'), 'expected unsupported EXL3 layout guard, got: ${sd35_bad_exl3_err}'

	empty_pfx_p := os.join_path(tmp, 'empty_pfx.safetensors')
	cnl_gpu_write_safetensors(empty_pfx_p, [
		CnlGpuTensorSpec{'pos_embed.proj.weight', 'BF16', [i64(4), i64(4)], 32},
		CnlGpuTensorSpec{'joint_blocks.0.attn.weight', 'BF16', [i64(4), i64(4)], 32},
		CnlGpuTensorSpec{'.trellis', 'U16', [i64(4)], 8},
	], map[string]string{})
	mut sd35_empty_pfx_err := ''
	load_gpu_sd35_controlnet_weights(empty_pfx_p, unsafe { nil }) or {
		sd35_empty_pfx_err = err.msg()
	}
	assert sd35_empty_pfx_err.contains('empty EXL3 layer prefix'), 'expected empty EXL3 prefix guard, got: ${sd35_empty_pfx_err}'

	inc_exl3_p := os.join_path(tmp, 'inc_exl3.safetensors')
	cnl_gpu_write_safetensors(inc_exl3_p, [
		CnlGpuTensorSpec{'pos_embed.proj.weight', 'BF16', [i64(4), i64(4)], 32},
		CnlGpuTensorSpec{'joint_blocks.0.attn.trellis', 'U16', [i64(4), i64(4)], 32},
	], map[string]string{})
	if _, _ := load_gpu_sd35_controlnet_weights(inc_exl3_p, unsafe { nil }) {
		assert false, 'incomplete EXL3 triplet must fail SD3.5 CN load'
	}

	// 6. Valid Diffusers-keyed SD3.5 ControlNet (3 blocks: indices 0..2).
	mut proj_payload := []u8{len: 8 * 2}
	for i in 0 .. 8 {
		binary.little_endian_put_u16(mut proj_payload[i * 2..i * 2 + 2], cnl_f32_to_bf16_u16(f32(i) - 2.0))
	}
	blk_payload := []u8{len: 4 * 2, init: u8(0x3f)}
	valid_sd35_p := os.join_path(tmp, 'valid_sd35.safetensors')
	cnl_write_safetensors_with_data(valid_sd35_p, [
		CnlRawTensor{
			name:  'controlnet.pos_embed.proj.weight'
			dtype: 'BF16'
			shape: [i64(2), 4]
			data:  proj_payload
		},
		CnlRawTensor{
			name:  'controlnet.transformer_blocks.0.attn.weight'
			dtype: 'BF16'
			shape: [i64(2), 2]
			data:  blk_payload
		},
		CnlRawTensor{
			name:  'controlnet.controlnet_blocks.2.weight'
			dtype: 'F16'
			shape: [i64(2), 2]
			data:  blk_payload
		},
	], {
		'arch': 'sd35'
	})

	$if cuda ? {
		stream := cuda.stream_create_non_blocking()
		defer {
			cuda.stream_destroy(stream)
		}
		mut w, num_blocks := load_gpu_sd35_controlnet_weights(valid_sd35_p, stream) or {
			panic('expected valid SD3.5 CN load to succeed on CUDA: ${err}')
		}
		defer {
			gpu_weights.free_gpu_weights(mut w)
		}
		assert num_blocks == 3
		assert w.arch == .sd35
		assert 'control_proj.weight' in w.dense_tensors
		assert 'joint_blocks.0.attn.weight' in w.dense_tensors
		assert 'zero_out_projs.2.weight' in w.dense_tensors
		assert w.dense_tensors.len == 3
		proj_t := w.dense_tensors['control_proj.weight'] or {
			panic('missing control_proj.weight')
		}
		assert proj_t.dtype == 'BF16' && proj_t.bytes == u64(proj_payload.len)
		assert proj_t.shape == [i64(2), 4]
		assert w.workspace_bytes >= u64(proj_payload.len)
		mut got := []u8{len: proj_payload.len}
		assert cuda.memcpy_async(unsafe { voidptr(got.data) }, proj_t.dev_ptr, u64(proj_payload.len),
			cuda.cuda_memcpy_device_to_host, stream) == 0
		assert cuda.stream_synchronize(stream) == 0
		assert got == proj_payload
	} $else {
		if _, _ := load_gpu_sd35_controlnet_weights(valid_sd35_p, unsafe { nil }) {
			assert false, 'SD3.5 CN GPU upload must fail closed in CPU stub build'
		}
	}
}

// Scope: Behavioral unit and GPU tests for normalize_gpu_lora_weights_bf16.
// Targets: normalize_gpu_lora_weights_bf16.
// Invariants: Empty weights no-op; .alpha tensors dropped and VRAM decremented; BF16/bfloat16
// canonicalized in-place; unsupported dtypes and nil/zero/misaligned F16/F32 buffers fail closed;
// on CUDA verify real F16->BF16 and F32->BF16 cast accuracy via D2H readback and exact VRAM delta.
fn test_normalize_gpu_lora_weights_bf16_behavioral_and_gpu() {
	$if !cuda ? {
		assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	}
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	// 1. Empty weights map is a clean no-op.
	mut empty_w := gpu_weights.GpuModelWeights{
		total_vram_bytes: 0
	}
	normalize_gpu_lora_weights_bf16(mut empty_w, unsafe { nil }) or {
		panic('empty weights normalization should succeed: ${err}')
	}
	assert empty_w.dense_tensors.len == 0 && empty_w.total_vram_bytes == 0

	// 2. .alpha tensors are dropped with VRAM accounting, and lowercase/alias BF16 is canonicalized.
	mut bf16_and_alpha := gpu_weights.GpuModelWeights{
		total_vram_bytes: 100
		dense_tensors:    {
			'lora_unet_down_0.alpha':        gpu_weights.GpuTensorBuf{
				name:    'lora_unet_down_0.alpha'
				dev_ptr: unsafe { nil }
				bytes:   4
				dtype:   'F32'
				shape:   []i64{}
			}
			'lora_unet_down_0.lora_up.weight': gpu_weights.GpuTensorBuf{
				name:    'lora_unet_down_0.lora_up.weight'
				dev_ptr: unsafe { nil }
				bytes:   64
				dtype:   'bfloat16'
				shape:   [i64(4), 8]
			}
			'lora_unet_down_0.lora_down.weight': gpu_weights.GpuTensorBuf{
				name:    'lora_unet_down_0.lora_down.weight'
				dev_ptr: unsafe { nil }
				bytes:   32
				dtype:   'BF16'
				shape:   [i64(4), 4]
			}
		}
	}
	normalize_gpu_lora_weights_bf16(mut bf16_and_alpha, unsafe { nil }) or {
		panic('bf16 + alpha normalization should succeed: ${err}')
	}
	assert 'lora_unet_down_0.alpha' !in bf16_and_alpha.dense_tensors
	assert bf16_and_alpha.dense_tensors.len == 2
	up_bf16 := bf16_and_alpha.dense_tensors['lora_unet_down_0.lora_up.weight'] or {
		panic('missing lora_up.weight')
	}
	down_bf16 := bf16_and_alpha.dense_tensors['lora_unet_down_0.lora_down.weight'] or {
		panic('missing lora_down.weight')
	}
	assert up_bf16.dtype == 'BF16'
	assert down_bf16.dtype == 'BF16'
	assert bf16_and_alpha.total_vram_bytes == 96

	// 3. Unsupported dtype fails closed.
	for bad_dt in ['I32', 'F8_E4M3', 'U8', ''] {
		mut bad_w := gpu_weights.GpuModelWeights{
			dense_tensors: {
				'layer.lora_up.weight': gpu_weights.GpuTensorBuf{
					name:  'layer.lora_up.weight'
					bytes: 16
					dtype: bad_dt
					shape: [i64(4)]
				}
			}
		}
		if _ := normalize_gpu_lora_weights_bf16(mut bad_w, unsafe { nil }) {
			assert false, 'unsupported LoRA dtype ${bad_dt} must fail closed'
		}
	}

	// 4. Nil pointer, zero-byte, and misaligned F16/F32 buffers fail closed.
	bad_cases := [
		gpu_weights.GpuTensorBuf{
			name:    'nil_f16'
			dev_ptr: unsafe { nil }
			bytes:   16
			dtype:   'F16'
			shape:   [i64(8)]
		},
		gpu_weights.GpuTensorBuf{
			name:    'zero_f32'
			dev_ptr: voidptr(u64(0x1000))
			bytes:   0
			dtype:   'F32'
			shape:   []i64{}
		},
		gpu_weights.GpuTensorBuf{
			name:    'misaligned_f16'
			dev_ptr: voidptr(u64(0x1000))
			bytes:   3
			dtype:   'F16'
			shape:   [i64(1)]
		},
		gpu_weights.GpuTensorBuf{
			name:    'misaligned_f32'
			dev_ptr: voidptr(u64(0x1000))
			bytes:   6
			dtype:   'F32'
			shape:   [i64(1)]
		},
	]
	for bc in bad_cases {
		mut w_bad := gpu_weights.GpuModelWeights{
			dense_tensors: {
				bc.name: bc
			}
		}
		if _ := normalize_gpu_lora_weights_bf16(mut w_bad, unsafe { nil }) {
			assert false, 'invalid LoRA buffer ${bc.name} must fail closed'
		}
	}

	$if cuda ? {
		stream := cuda.stream_create_non_blocking()
		defer {
			cuda.stream_destroy(stream)
		}
		f16_vals := [f32(0.0), 1.0, -2.5, 3.25, 0.125, -0.5, 42.0, -100.0]
		f32_vals := [f32(0.0), 1.5, -3.75, 0.0625, 128.0, -0.25, 7.5, -16.25]
		mut f16_host := []u8{len: f16_vals.len * 2}
		for i, v in f16_vals {
			binary.little_endian_put_u16(mut f16_host[i * 2..i * 2 + 2], cnl_f32_to_f16_u16(v))
		}
		mut f32_host := []u8{len: f32_vals.len * 4}
		for i, v in f32_vals {
			binary.little_endian_put_u32(mut f32_host[i * 4..i * 4 + 4], math.f32_bits(v))
		}
		alpha_host := [u8(0), 0, 0x80, 0x3f] // 1.0f

		d_f16 := cuda.malloc_device(u64(f16_host.len)) or { panic(err) }
		d_f32 := cuda.malloc_device(u64(f32_host.len)) or { panic(err) }
		d_alpha := cuda.malloc_device(u64(alpha_host.len)) or { panic(err) }
		assert cuda.memcpy_async(d_f16, unsafe { voidptr(f16_host.data) }, u64(f16_host.len),
			cuda.cuda_memcpy_host_to_device, stream) == 0
		assert cuda.memcpy_async(d_f32, unsafe { voidptr(f32_host.data) }, u64(f32_host.len),
			cuda.cuda_memcpy_host_to_device, stream) == 0
		assert cuda.memcpy_async(d_alpha, unsafe { voidptr(alpha_host.data) }, u64(alpha_host.len),
			cuda.cuda_memcpy_host_to_device, stream) == 0
		assert cuda.stream_synchronize(stream) == 0

		init_vram := u64(f16_host.len + f32_host.len + alpha_host.len)
		mut loaded := gpu_weights.GpuModelWeights{
			total_vram_bytes: init_vram
			dense_tensors:    {
				'blk0.alpha':          gpu_weights.GpuTensorBuf{
					name:    'blk0.alpha'
					dev_ptr: d_alpha
					bytes:   u64(alpha_host.len)
					dtype:   'F32'
					shape:   []i64{}
				}
				'blk0.lora_down.weight': gpu_weights.GpuTensorBuf{
					name:    'blk0.lora_down.weight'
					dev_ptr: d_f16
					bytes:   u64(f16_host.len)
					dtype:   'F16'
					shape:   [i64(2), 4]
				}
				'blk0.lora_up.weight': gpu_weights.GpuTensorBuf{
					name:    'blk0.lora_up.weight'
					dev_ptr: d_f32
					bytes:   u64(f32_host.len)
					dtype:   'F32'
					shape:   [i64(4), 2]
				}
			}
		}
		defer {
			gpu_weights.free_gpu_weights(mut loaded)
		}
		normalize_gpu_lora_weights_bf16(mut loaded, stream) or {
			panic('GPU normalize_gpu_lora_weights_bf16 failed: ${err}')
		}
		assert 'blk0.alpha' !in loaded.dense_tensors
		assert loaded.dense_tensors.len == 2
		// Both F16 (16B) and F32 (32B->16B) are now 16B BF16; alpha (4B) dropped => 32B total.
		assert loaded.total_vram_bytes == u64(32)

		down_t := loaded.dense_tensors['blk0.lora_down.weight'] or {
			panic('missing blk0.lora_down.weight')
		}
		up_t := loaded.dense_tensors['blk0.lora_up.weight'] or {
			panic('missing blk0.lora_up.weight')
		}
		assert down_t.dtype == 'BF16' && down_t.bytes == u64(f16_vals.len * 2)
		assert down_t.shape == [i64(2), 4]
		assert up_t.dtype == 'BF16' && up_t.bytes == u64(f32_vals.len * 2)
		assert up_t.shape == [i64(4), 2]

		mut got_down := []u8{len: f16_vals.len * 2}
		mut got_up := []u8{len: f32_vals.len * 2}
		assert cuda.memcpy_async(unsafe { voidptr(got_down.data) }, down_t.dev_ptr, u64(got_down.len),
			cuda.cuda_memcpy_device_to_host, stream) == 0
		assert cuda.memcpy_async(unsafe { voidptr(got_up.data) }, up_t.dev_ptr, u64(got_up.len),
			cuda.cuda_memcpy_device_to_host, stream) == 0
		assert cuda.stream_synchronize(stream) == 0

		for i, want in f16_vals {
			got_u16 := binary.little_endian_u16(got_down[i * 2..i * 2 + 2])
			got_v := cnl_bf16_u16_to_f32(got_u16)
			exp_v := cnl_bf16_u16_to_f32(cnl_f32_to_bf16_u16(want))
			assert math.abs(f64(got_v - exp_v)) <= 1e-3, 'F16->BF16[${i}] got=${got_v} want=${exp_v}'
		}
		for i, want in f32_vals {
			got_u16 := binary.little_endian_u16(got_up[i * 2..i * 2 + 2])
			got_v := cnl_bf16_u16_to_f32(got_u16)
			exp_v := cnl_bf16_u16_to_f32(cnl_f32_to_bf16_u16(want))
			assert math.abs(f64(got_v - exp_v)) <= 1e-3, 'F32->BF16[${i}] got=${got_v} want=${exp_v}'
		}
	} $else {
		mut w_cpu_f16 := gpu_weights.GpuModelWeights{
			total_vram_bytes: 16
			dense_tensors:    {
				'blk0.lora_down.weight': gpu_weights.GpuTensorBuf{
					name:    'blk0.lora_down.weight'
					dev_ptr: voidptr(u64(0x2000))
					bytes:   16
					dtype:   'F16'
					shape:   [i64(2), 4]
				}
			}
		}
		if _ := normalize_gpu_lora_weights_bf16(mut w_cpu_f16, unsafe { nil }) {
			assert false, 'F16->BF16 cast must fail closed in CPU stub build'
		}
	}
}
