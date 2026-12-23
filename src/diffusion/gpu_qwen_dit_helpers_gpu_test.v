// Scope: Unit verification for qwen_dit_hash_bf16_device FNV-1a 64-bit device hashing.
// Targets: nil/empty guards, exact CPU FNV-1a parity, and collision freedom for equal-length buffers.
// Invariants: exact 64-bit hash match against independent CPU FNV-1a reference; zero VRAM leak.
module diffusion

import cuda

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
	_ = qwen_dit_hash_bf16_device(unsafe { nil }, 16, stream) or {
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
	_ = qwen_dit_hash_bf16_device(d_a, 0, stream) or {
		caught = true
		u64(0)
	}
	assert caught, 'zero bytes must fail'

	assert cuda.memcpy_sync(d_a, unsafe { voidptr(buf_a.data) }, u64(buf_a.len), cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(d_b, unsafe { voidptr(buf_b.data) }, u64(buf_b.len), cuda.cuda_memcpy_host_to_device) == 0

	h_a := qwen_dit_hash_bf16_device(d_a, u64(buf_a.len), stream) or { panic(err) }
	h_b := qwen_dit_hash_bf16_device(d_b, u64(buf_b.len), stream) or { panic(err) }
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
	h_nan := qwen_dit_hash_bf16_device(d_nan, u64(buf_nan.len), stream) or { panic(err) }
	assert h_nan == qdh_cpu_fnv1a64(buf_nan), 'NaN/Inf bit-pattern hash mismatch: got=0x${h_nan:x}'
}
