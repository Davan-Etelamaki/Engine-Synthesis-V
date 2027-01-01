// Scope: GPU fail-closed invariants, cache-key isolation, and live CUDA kernel parity for VisionEncoder.
// Targets: encode_image_gpu_with_max_pixels, vision_embed_cache_key_for_vcfg, vision_layernorm_f16, vision_gelu_tanh_f16, vision_add_residual_f16.
// Invariants: CUDA device present; ve.vcfg.max_pixels is never mutated across per-call overrides;
//             exact es-sha256 override error; non-zero D2H vision kernel parity with poison+OOB canaries; zero leaked VRAM.
module multimodal

import cuda
import math

fn test_vision_encoder_gpu_max_pixels_immutability_and_cache_key_isolation() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'

	// Verify VisionEncoder.vcfg.max_pixels is never mutated by encode_image_gpu_with_max_pixels.
	base_vcfg := VisionModelConfig{
		patch_size:          14
		temporal_patch_size: 2
		spatial_merge_size:  2
		min_pixels:          28 * 28
		max_pixels:          512 * 512
	}
	mut override_vcfg := base_vcfg
	override_vcfg.max_pixels = 256 * 256
	raw := []u8{len: 64, init: u8(0x3C)}
	raw_hash := fnv1a_hash_bytes(raw)
	k_default, reg_default := vision_embed_cache_key_for_vcfg(raw, base_vcfg,
		base_vcfg.max_pixels)
	k_override, reg_override := vision_embed_cache_key_for_vcfg(raw, override_vcfg,
		base_vcfg.max_pixels)
	assert k_default != raw_hash && reg_default
	assert k_override != k_default && !reg_override
	assert k_override != 0

	mut ve := VisionEncoder{
		vcfg: base_vcfg
	}
	// encode_image_gpu_with_max_pixels rejects es-sha256 before touching CUDA;
	// cuda.mem_info_bytes() samples the baseline device context for strict leak comparison.
	mut warm_err := ''
	_ = ve.encode_image_gpu_with_max_pixels('es-sha256:' + '0'.repeat(64), 256 * 256) or {
		warm_err = err.msg()
		EncodedImageTokens{}
	}
	assert warm_err == 'es-sha256 reference cannot be combined with per-request max_pixels override', 'unexpected warm-up error: ${warm_err}'
	free_before, _ := cuda.mem_info_bytes() or { panic('mem_info_bytes failed: ${err}') }

	mut got_err := ''
	_ = ve.encode_image_gpu_with_max_pixels('es-sha256:' + '0'.repeat(64), 256 * 256) or {
		got_err = err.msg()
		EncodedImageTokens{}
	}
	assert got_err == 'es-sha256 reference cannot be combined with per-request max_pixels override', 'unexpected error: ${got_err}'
	assert ve.vcfg.max_pixels == 512 * 512, 've.vcfg.max_pixels must never be mutated'

	free_after, _ := cuda.mem_info_bytes() or { panic('mem_info_bytes failed: ${err}') }
	assert free_after >= free_before, 'VRAM leak: free_after=${free_after} < free_before=${free_before}'
}

fn test_vision_kernels_gpu_numerical_parity() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := cuda.Stream(unsafe { nil })
	rows := 4
	dim := 64
	n := rows * dim
	guard := 8
	canary_bits := f32_to_f16_bits(f32(-123.5))
	nan_bits := u16(0x7E00)
	eps := f32(1e-5)

	mut h_src_f16 := []u16{len: n}
	mut h_src := []f64{len: n}
	mut h_w_f16 := []u16{len: dim}
	mut h_w := []f64{len: dim}
	mut h_b_f16 := []u16{len: dim}
	mut h_b := []f64{len: dim}
	for i in 0 .. n {
		v := f32(math.sin(f64(i) * 0.23 + 0.5) * 1.75)
		h_src_f16[i] = f32_to_f16_bits(v)
		h_src[i] = f64(f16_bits_to_f32(h_src_f16[i]))
	}
	for d in 0 .. dim {
		wv := f32(0.75 + math.cos(f64(d) * 0.19) * 0.35)
		bv := f32(math.sin(f64(d) * 0.31) * 0.2)
		h_w_f16[d] = f32_to_f16_bits(wv)
		h_w[d] = f64(f16_bits_to_f32(h_w_f16[d]))
		h_b_f16[d] = f32_to_f16_bits(bv)
		h_b[d] = f64(f16_bits_to_f32(h_b_f16[d]))
	}

	mut h_poison := []u16{len: n + guard, init: nan_bits}
	for g in 0 .. guard {
		h_poison[n + g] = canary_bits
	}

	bytes_n := u64(n) * 2
	bytes_ng := u64(n + guard) * 2
	bytes_d := u64(dim) * 2
	d_src := cuda.malloc_device(bytes_n) or { panic(err) }
	d_w := cuda.malloc_device(bytes_d) or { panic(err) }
	d_b := cuda.malloc_device(bytes_d) or { panic(err) }
	d_ln := cuda.malloc_device(bytes_ng) or { panic(err) }
	d_gelu := cuda.malloc_device(bytes_ng) or { panic(err) }
	defer {
		cuda.free_device(d_src)
		cuda.free_device(d_w)
		cuda.free_device(d_b)
		cuda.free_device(d_ln)
		cuda.free_device(d_gelu)
	}

	assert cuda.memcpy_async(d_src, h_src_f16.data, bytes_n, cuda.cuda_memcpy_host_to_device, stream) == 0
	assert cuda.memcpy_async(d_w, h_w_f16.data, bytes_d, cuda.cuda_memcpy_host_to_device, stream) == 0
	assert cuda.memcpy_async(d_b, h_b_f16.data, bytes_d, cuda.cuda_memcpy_host_to_device, stream) == 0
	assert cuda.memcpy_async(d_ln, h_poison.data, bytes_ng, cuda.cuda_memcpy_host_to_device, stream) == 0
	assert cuda.memcpy_async(d_gelu, h_poison.data, bytes_ng, cuda.cuda_memcpy_host_to_device, stream) == 0

	assert cuda.vision_layernorm_f16(d_ln, d_src, d_w, d_b, rows, dim, eps, stream) == 0
	assert cuda.vision_gelu_tanh_f16(d_gelu, d_ln, n, stream) == 0
	assert cuda.vision_add_residual_f16(d_gelu, d_src, n, stream) == 0
	assert cuda.stream_synchronize(stream) == 0

	mut h_ln_out := []u16{len: n + guard, init: nan_bits}
	mut h_gelu_out := []u16{len: n + guard, init: nan_bits}
	assert cuda.memcpy_async(h_ln_out.data, d_ln, bytes_ng, cuda.cuda_memcpy_device_to_host, stream) == 0
	assert cuda.memcpy_async(h_gelu_out.data, d_gelu, bytes_ng, cuda.cuda_memcpy_device_to_host, stream) == 0
	assert cuda.stream_synchronize(stream) == 0

	// Analytical FP64 reference for LayerNorm -> GELU(tanh) -> ResidualAdd.
	mut max_ln_err := f64(0.0)
	mut max_out_err := f64(0.0)
	for r in 0 .. rows {
		mut sum := f64(0.0)
		for d in 0 .. dim {
			sum += h_src[r * dim + d]
		}
		mean := sum / f64(dim)
		mut var_sum := f64(0.0)
		for d in 0 .. dim {
			diff := h_src[r * dim + d] - mean
			var_sum += diff * diff
		}
		inv_std := 1.0 / math.sqrt(var_sum / f64(dim) + f64(eps))
		for d in 0 .. dim {
			idx := r * dim + d
			ln_ref := ((h_src[idx] - mean) * inv_std) * h_w[d] + h_b[d]
			ln_got := f64(f16_bits_to_f32(h_ln_out[idx]))
			assert !math.is_nan(ln_got) && !math.is_inf(ln_got, 0)
			ln_err := math.abs(ln_got - ln_ref)
			if ln_err > max_ln_err {
				max_ln_err = ln_err
			}

			ln_q := f64(f16_bits_to_f32(f32_to_f16_bits(f32(ln_ref))))
			inner := 0.7978845608028654 * (ln_q + 0.044715 * ln_q * ln_q * ln_q)
			gelu_ref := 0.5 * ln_q * (1.0 + math.tanh(inner))
			out_ref := gelu_ref + h_src[idx]
			out_got := f64(f16_bits_to_f32(h_gelu_out[idx]))
			assert !math.is_nan(out_got) && !math.is_inf(out_got, 0)
			out_err := math.abs(out_got - out_ref)
			if out_err > max_out_err {
				max_out_err = out_err
			}
		}
	}
	assert max_ln_err <= 2e-3, 'vision_layernorm_f16 max_abs_err=${max_ln_err}'
	assert max_out_err <= 4e-3, 'vision_gelu+residual max_abs_err=${max_out_err}'
	for g in 0 .. guard {
		assert h_ln_out[n + g] == canary_bits, 'vision_layernorm_f16 OOB canary corrupted at ${g}'
		assert h_gelu_out[n + g] == canary_bits, 'vision_gelu+residual OOB canary corrupted at ${g}'
	}
}
