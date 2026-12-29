// Scope: Unit verification for qwen_dit_hash_bf16_device FNV-1a 64-bit device hashing.
// Targets: nil/empty guards, exact CPU FNV-1a parity, and collision freedom for equal-length buffers.
// Invariants: exact 64-bit hash match against independent CPU FNV-1a reference; zero VRAM leak.
module gpu_qwen

import cuda
import diffusion.core
import diffusion.cpu_arch_te
import diffusion.gpu_weights
import tokenizer

fn qdh_cpu_fnv1a64(bytes []u8) u64 {
	mut h := u64(14695981039346656037)
	for b in bytes {
		h ^= u64(b)
		h *= u64(1099511628211)
	}
	return h
}

fn test_qwen_dit_hash_bf16_device_parity_and_guards() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		cuda.stream_destroy(stream)
	}

	// Nil pointer and zero-byte inputs must fail fast.
	mut caught := false
	_ = gpu_weights.qwen_dit_hash_bf16_device(unsafe { nil }, 16, stream) or {
		caught = true
		u64(0)
	}
	assert caught, 'nil ptr must fail'

	buf_a := [u8(0x3c), 0x00, 0x3f, 0x80, 0xbe, 0x40, 0x41, 0x20, 0x01, 0x02, 0x03, 0x04, 0x05,
		0x06, 0x07, 0x08]
	buf_b := [u8(0x3c), 0x00, 0x3f, 0x80, 0xbe, 0x40, 0x41, 0x20, 0x01, 0x02, 0x03, 0x04, 0x05,
		0x06, 0x07, 0x09]
	d_a := cuda.malloc_device(u64(buf_a.len)) or { panic(err) }
	d_b := cuda.malloc_device(u64(buf_b.len)) or { panic(err) }
	defer {
		cuda.free_device(d_a)
		cuda.free_device(d_b)
	}

	caught = false
	_ = gpu_weights.qwen_dit_hash_bf16_device(d_a, 0, stream) or {
		caught = true
		u64(0)
	}
	assert caught, 'zero bytes must fail'

	assert cuda.memcpy_sync(d_a, unsafe { voidptr(buf_a.data) }, u64(buf_a.len), cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(d_b, unsafe { voidptr(buf_b.data) }, u64(buf_b.len), cuda.cuda_memcpy_host_to_device) == 0

	h_a := gpu_weights.qwen_dit_hash_bf16_device(d_a, u64(buf_a.len), stream) or { panic(err) }
	h_b := gpu_weights.qwen_dit_hash_bf16_device(d_b, u64(buf_b.len), stream) or { panic(err) }
	assert h_a == qdh_cpu_fnv1a64(buf_a)
	assert h_b == qdh_cpu_fnv1a64(buf_b)
	assert h_a != h_b

	// NaN/Inf bit patterns must hash as raw bytes identically to the CPU oracle.
	buf_nan := [u8(0x7f), 0xc0, 0x00, 0x00, 0x7f, 0x80, 0x00, 0x00]
	d_nan := cuda.malloc_device(u64(buf_nan.len)) or { panic(err) }
	defer {
		cuda.free_device(d_nan)
	}
	assert cuda.memcpy_sync(d_nan, unsafe { voidptr(buf_nan.data) }, u64(buf_nan.len), cuda.cuda_memcpy_host_to_device) == 0
	h_nan := gpu_weights.qwen_dit_hash_bf16_device(d_nan, u64(buf_nan.len), stream) or { panic(err) }
	assert h_nan == qdh_cpu_fnv1a64(buf_nan), 'NaN/Inf bit-pattern hash mismatch: got=0x${h_nan:x}'
}

fn test_gpu_qwen_wave5_pub_fn_coverage() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	qwen_dit_checked_ok(0, 'ok') or { panic(err) }
	if _ := qwen_dit_checked_ok(1, 'err') {
		assert false, 'non-zero rc must fail qwen_dit_checked_ok'
	}
	if _ := qwen_dit_alloc_bf16(0) {
		assert false, 'zero alloc must fail qwen_dit_alloc_bf16'
	}
	d_ptr := qwen_dit_alloc_bf16(16) or { panic(err) }
	defer {
		cuda.free_device(d_ptr)
	}
	assert d_ptr != unsafe { nil }
	stream := cuda.Stream{}
	if _, _ := qwen_dit_patchify_device(unsafe { nil }, unsafe { nil }, 0, 0, 0, 2, stream) {
		assert false, 'nil patchify must fail'
	}
	mut te_w := gpu_weights.GpuModelWeights{}
	te_cfg := cpu_arch_te.QwenTextEncoderConfig{}
	tok := tokenizer.BpeTokenizer{}
	if _, _ := gpu_qwen_encode_prompt_device(mut te_w, &te_cfg, &tok, '', &core.PromptEmbeddingPatch{}, unsafe { nil }, stream) {
		assert false, 'empty qwen encode prompt must fail'
	}
	if _, _ := gpu_qwen_encode_tokens_tapped_device(mut te_w, &te_cfg, []int{}, &core.PromptEmbeddingPatch{}, []int{}, 0, []int{}, unsafe { nil }, stream) {
		assert false, 'empty qwen tapped tokens must fail'
	}
}
