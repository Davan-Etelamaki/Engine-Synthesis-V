// Scope: Live CUDA unit proofs for QpPinnedH2dStage reusable pinned host DMA
//        staging ring, >= 1 MiB and < 1 MiB uploads, caller slice lifetime
//        safety, nil/zero guards, and idempotent teardown.
// Targets: new_qp_pinned_h2d_stage, QpPinnedH2dStage.upload_f32,
//          QpPinnedH2dStage.upload_bytes, QpPinnedH2dStage.sync_all,
//          QpPinnedH2dStage.free, qp_h2d_f32, qpg_upload_f32_raw,
//          qpg_upload_bf16_raw.
// Invariants: non-zero payloads read back bit-exact after overwriting caller
//             slices; NaN-poisoned device buffers fully overwritten; grown and
//             reused slots preserve bit-exact parity; failed calls leave cursor
//             and uploads unchanged; repeated free() resets all slots cleanly.
// Roofline: 2-slot pinned ring reuses allocations across uploads; O(N) H2D/D2H.
module gpu_pipeline

import cuda
import math

fn test_qp_pinned_h2d_stage_reuse_1mib_and_teardown() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer { cuda.stream_destroy(stream) }

	small_n := 257
	small_bytes := u64(small_n * 4)
	d_small := cuda.malloc_device(small_bytes) or { panic(err) }
	defer { cuda.free_device(d_small) }
	nan_small := []f32{len: small_n, init: math.f32_from_bits(0x7fc00001)}

	big_n := 262144 + 17
	big_bytes := u64(big_n * 4)
	assert big_bytes > qp_pinned_dma_threshold_bytes
	d_big := cuda.malloc_device(big_bytes) or { panic(err) }
	defer { cuda.free_device(d_big) }
	nan_big := []f32{len: big_n, init: math.f32_from_bits(0x7fc00001)}

	// Declare stage defer AFTER device buffers so LIFO runs stage.free() before free_device/stream_destroy.
	mut stage := new_qp_pinned_h2d_stage()
	defer { stage.free() }

	// 1. Small non-zero uploads (< 1 MiB) across slot 0, slot 1, and reused slot 0.
	mut small_src0 := []f32{len: small_n}
	mut small_ref0 := []f32{len: small_n}
	mut small_src1 := []f32{len: small_n}
	mut small_ref1 := []f32{len: small_n}
	mut small_src2 := []f32{len: small_n}
	mut small_ref2 := []f32{len: small_n}
	for i := 0; i < small_n; i++ {
		v0 := f32(i + 1) * f32(0.125) - f32(13.5)
		v1 := f32(i + 3) * f32(-0.25) + f32(7.0)
		v2 := f32(i + 5) * f32(0.5) - f32(31.25)
		small_src0[i] = v0
		small_ref0[i] = v0
		small_src1[i] = v1
		small_ref1[i] = v1
		small_src2[i] = v2
		small_ref2[i] = v2
	}

	assert cuda.memcpy_sync(d_small, unsafe { voidptr(nan_small.data) }, small_bytes,
		cuda.cuda_memcpy_host_to_device) == 0
	stage.upload_f32(d_small, small_src0, stream, 'test.small_0') or { panic(err) }
	for i := 0; i < small_n; i++ {
		small_src0[i] = f32(-9999.0)
	}
	got_s0 := qpg_d2h_f32(d_small, small_n, stream)
	for i := 0; i < small_n; i++ {
		assert math.f32_bits(got_s0[i]) == math.f32_bits(small_ref0[i]), 'small_0 mismatch at ${i}'
	}
	assert stage.allocs == 1 && stage.reuses == 0 && stage.uploads == 1 && stage.cursor == 1

	assert cuda.memcpy_sync(d_small, unsafe { voidptr(nan_small.data) }, small_bytes,
		cuda.cuda_memcpy_host_to_device) == 0
	stage.upload_f32(d_small, small_src1, stream, 'test.small_1') or { panic(err) }
	for i := 0; i < small_n; i++ {
		small_src1[i] = f32(-5555.0)
	}
	got_s1 := qpg_d2h_f32(d_small, small_n, stream)
	for i := 0; i < small_n; i++ {
		assert math.f32_bits(got_s1[i]) == math.f32_bits(small_ref1[i]), 'small_1 mismatch at ${i}'
	}
	assert stage.allocs == 2 && stage.reuses == 0 && stage.uploads == 2 && stage.cursor == 0

	assert cuda.memcpy_sync(d_small, unsafe { voidptr(nan_small.data) }, small_bytes,
		cuda.cuda_memcpy_host_to_device) == 0
	stage.upload_f32(d_small, small_src2, stream, 'test.small_2_reuse') or { panic(err) }
	for i := 0; i < small_n; i++ {
		small_src2[i] = f32(4321.0)
	}
	got_s2 := qpg_d2h_f32(d_small, small_n, stream)
	for i := 0; i < small_n; i++ {
		assert math.f32_bits(got_s2[i]) == math.f32_bits(small_ref2[i]), 'small_2_reuse mismatch at ${i}'
	}
	assert stage.allocs == 2 && stage.reuses == 1 && stage.uploads == 3 && stage.cursor == 1

	// 2. Odd >= 1 MiB upload (grows slot 1) + immediate caller overwrite + D2H check.
	mut big_src := []f32{len: big_n}
	mut big_src2 := []f32{len: big_n}
	for i := 0; i < big_n; i++ {
		big_src[i] = f32((i % 251) - 125) * f32(0.25) + f32(i / 4096)
		big_src2[i] = f32((i % 199) - 99) * f32(-0.125) + f32(i / 2048)
	}
	big_ref := big_src.clone()
	big_ref2 := big_src2.clone()

	assert cuda.memcpy_sync(d_big, unsafe { voidptr(nan_big.data) }, big_bytes,
		cuda.cuda_memcpy_host_to_device) == 0
	stage.upload_f32(d_big, big_src, stream, 'test.big_staged') or { panic(err) }
	for i := 0; i < 64; i++ {
		big_src[i] = f32(7777.0)
	}
	big_src[big_n - 1] = f32(-8888.0)
	got_big := qpg_d2h_f32(d_big, big_n, stream)
	for i := 0; i < big_n; i++ {
		assert math.f32_bits(got_big[i]) == math.f32_bits(big_ref[i]), 'big_staged mismatch at ${i}'
	}
	assert stage.allocs == 3 && stage.reuses == 1 && stage.uploads == 4 && stage.cursor == 0

	// Reuse slot 0 (small), then reuse grown slot 1 with a distinct >= 1 MiB payload.
	assert cuda.memcpy_sync(d_small, unsafe { voidptr(nan_small.data) }, small_bytes,
		cuda.cuda_memcpy_host_to_device) == 0
	stage.upload_f32(d_small, small_ref0, stream, 'test.small_slot0_again') or { panic(err) }
	got_s0b := qpg_d2h_f32(d_small, small_n, stream)
	for i := 0; i < small_n; i++ {
		assert math.f32_bits(got_s0b[i]) == math.f32_bits(small_ref0[i]), 'small_slot0_again mismatch at ${i}'
	}
	assert stage.allocs == 3 && stage.reuses == 2 && stage.uploads == 5 && stage.cursor == 1

	assert cuda.memcpy_sync(d_big, unsafe { voidptr(nan_big.data) }, big_bytes,
		cuda.cuda_memcpy_host_to_device) == 0
	stage.upload_f32(d_big, big_src2, stream, 'test.big_grown_reuse') or { panic(err) }
	for i := 0; i < 64; i++ {
		big_src2[i] = f32(3333.0)
	}
	big_src2[big_n - 1] = f32(-4444.0)
	got_big2 := qpg_d2h_f32(d_big, big_n, stream)
	for i := 0; i < big_n; i++ {
		assert math.f32_bits(got_big2[i]) == math.f32_bits(big_ref2[i]), 'big_grown_reuse mismatch at ${i}'
	}
	assert stage.allocs == 3 && stage.reuses == 3 && stage.uploads == 6 && stage.cursor == 0

	// 3. Standalone qp_h2d_f32 for both < 1 MiB and >= 1 MiB paths (overwriting NaN poison).
	assert cuda.memcpy_sync(d_small, unsafe { voidptr(nan_small.data) }, small_bytes,
		cuda.cuda_memcpy_host_to_device) == 0
	qp_h2d_f32(d_small, small_ref2, stream, 'test.small_qp_h2d_f32') or { panic(err) }
	got_small_sync := qpg_d2h_f32(d_small, small_n, stream)
	for i := 0; i < small_n; i++ {
		assert math.f32_bits(got_small_sync[i]) == math.f32_bits(small_ref2[i]), 'small_sync mismatch at ${i}'
	}

	assert cuda.memcpy_sync(d_big, unsafe { voidptr(nan_big.data) }, big_bytes,
		cuda.cuda_memcpy_host_to_device) == 0
	qp_h2d_f32(d_big, big_ref, stream, 'test.big_qp_h2d_f32') or { panic(err) }
	got_big_sync := qpg_d2h_f32(d_big, big_n, stream)
	for i := 0; i < big_n; i++ {
		assert math.f32_bits(got_big_sync[i]) == math.f32_bits(big_ref[i]), 'big_sync mismatch at ${i}'
	}

	// 4. Verify qpg_upload_f32_raw and qpg_upload_bf16_raw pinned helpers read back exact.
	d_raw_f32 := qpg_upload_f32_raw(small_ref0, stream)
	defer { cuda.free_device(d_raw_f32) }
	got_rf := qpg_d2h_f32(d_raw_f32, small_n, stream)
	for i := 0; i < small_n; i++ {
		assert math.f32_bits(got_rf[i]) == math.f32_bits(small_ref0[i]), 'qpg_upload_f32_raw mismatch at ${i}'
	}
	bf16_vals := [f32(1.0), -2.0, 1.5, -0.5, 0.25, -4.0]
	d_raw_bf16 := qpg_upload_bf16_raw(bf16_vals, stream)
	defer { cuda.free_device(d_raw_bf16) }
	got_rb := qpg_d2h_bf16_f32(d_raw_bf16, bf16_vals.len, stream)
	for i := 0; i < bf16_vals.len; i++ {
		assert math.f32_bits(got_rb[i]) == math.f32_bits(bf16_vals[i]), 'qpg_upload_bf16_raw mismatch at ${i}'
	}

	// 5. Nil dst, nil src, and zero-byte guards leave cursor/uploads/reuses unchanged.
	prev_cursor := stage.cursor
	prev_uploads := stage.uploads
	prev_reuses := stage.reuses
	if _ := stage.upload_bytes(unsafe { nil }, unsafe { voidptr(small_ref0.data) }, 4, stream,
		'test.nil_dst') {
		assert false, 'expected error for nil dst'
	}
	if _ := stage.upload_bytes(d_small, unsafe { nil }, 4, stream, 'test.nil_src') {
		assert false, 'expected error for nil src'
	}
	stage.upload_bytes(unsafe { nil }, unsafe { nil }, 0, stream, 'test.zero_bytes') or {
		panic('expected nbytes == 0 no-op: ${err}')
	}
	assert stage.cursor == prev_cursor
	assert stage.uploads == prev_uploads
	assert stage.reuses == prev_reuses

	// 6. Idempotent teardown resets all ring slots cleanly.
	stage.sync_all() or { panic(err) }
	stage.free()
	stage.free()
	for i := 0; i < qp_h2d_ring_slots; i++ {
		assert stage.slots[i].ptr == unsafe { nil }
		assert stage.slots[i].cap == 0
		assert !stage.slots[i].has_ev
		assert !stage.slots[i].pending
		assert stage.slots[i].stream == unsafe { nil }
	}
	assert stage.cursor == 0
}
