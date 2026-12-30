// Scope: GPU FFI verification for runtime streams/events/DMA/graphs/VMM, MoE/GEMV, and LM-head/sampler.
// Targets: cuda streams/events/DMA/graph/VMM, MoE/GEMV, LM-head, sampler, and graph-DMA wrappers.
// Invariants: zero-error ABI calls, finite numerical parity, and clean resource teardown.
module cuda

import math

#include <stdlib.h>

fn C.posix_memalign(memptr &voidptr, alignment u64, size u64) int
fn C.free(ptr voidptr)

$if cuda ? {
	fn C.cudaGetDevice(device &int) int
	fn C.cudaDeviceGetAttribute(value &int, attr int, device int) int
}

fn gpu_device_is_sm120_plus() bool {
	$if !cuda ? {
		assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v: compile with -d cuda'
	}
	$if cuda ? {
		mut dev := 0
		if C.cudaGetDevice(&dev) != 0 {
			return false
		}
		mut major := 0
		// cudaDevAttrComputeCapabilityMajor == 75
		if C.cudaDeviceGetAttribute(&major, 75, dev) != 0 {
			return false
		}
		return major >= 12
	} $else {
		return false
	}
}

// Helper: encode f32 -> IEEE 754 FP16 bits (for small exact/normal test values)
fn f32_to_f16_bits(x f32) u16 {
	if x == 0.0 {
		return u16(0)
	}
	u := math.f32_bits(x)
	sign := u16((u >> 16) & 0x8000)
	exp := int((u >> 23) & 0xff) - 127 + 15
	mant := u & 0x007fffff
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | u16(0x7c00)
	}
	return sign | u16(exp << 10) | u16(mant >> 13)
}

fn f16_bits_to_f32(h u16) f32 {
	sign := u32(h & 0x8000) << 16
	exp := int((h >> 10) & 0x1f)
	mant := u32(h & 0x03ff)
	if exp == 0 {
		if mant == 0 {
			return math.f32_from_bits(sign)
		}
		return f32(mant) * math.powf(2.0, -24.0) * (if sign != 0 { f32(-1.0) } else { f32(1.0) })
	}
	if exp == 31 {
		return math.f32_from_bits(sign | u32(0x7f800000) | (mant << 13))
	}
	return math.f32_from_bits(sign | (u32(exp - 15 + 127) << 23) | (mant << 13))
}

fn f32_to_bf16_bits(x f32) u16 {
	return u16(math.f32_bits(x) >> 16)
}

fn gpu_alloc_zero(bytes u64) voidptr {
	p := malloc_device(bytes) or { panic('malloc_device failed: ${err}') }
	assert memset_async(p, 0, bytes, Stream(unsafe { nil })) == 0
	assert stream_synchronize(Stream(unsafe { nil })) == 0
	return p
}

fn gpu_ext_device_to_host(dst voidptr, src voidptr, bytes u64) {
	assert memcpy_sync(dst, src, bytes, cuda_memcpy_device_to_host) == 0
}

// ============================================================================
// 1. Runtime, Streams, Events, Pinned Host, 2D DMA, Graph Capture, VMM, Toggles
// ============================================================================
fn test_runtime_streams_events_dma_graph_vmm() {
	assert is_cuda_enabled()
	assert device_count() >= 1

	free_b, total_b := mem_info_bytes() or { panic('mem_info_bytes failed: ${err}') }
	assert free_b > 0
	assert total_b >= free_b

	// Pinned host + non-blocking stream + 2D async DMA + events
	s := stream_create_non_blocking()
	assert s != unsafe { nil }
	ev := event_create()
	assert ev != unsafe { nil }

	h_src := malloc_host_pinned(256) or { panic('malloc_host_pinned failed: ${err}') }
	h_dst := malloc_host_pinned(256) or { panic('malloc_host_pinned failed: ${err}') }
	d_buf := gpu_alloc_zero(256)

	unsafe {
		ps := &u8(h_src)
		pd := &u8(h_dst)
		for i in 0 .. 256 {
			ps[i] = u8((i * 7 + 3) & 0xff)
			pd[i] = 0
		}
	}
	// 2D copy: 4 rows x 16 bytes, pitch 32
	assert memcpy_2d_async(d_buf, 32, h_src, 32, 16, 4, cuda_memcpy_host_to_device, s) == 0
	assert memcpy_2d_async(h_dst, 32, d_buf, 32, 16, 4, cuda_memcpy_device_to_host, s) == 0
	assert event_record(ev, s) == 0
	assert event_synchronize(ev) == 0

	unsafe {
		ps := &u8(h_src)
		pd := &u8(h_dst)
		for r in 0 .. 4 {
			for c in 0 .. 16 {
				assert pd[r * 32 + c] == ps[r * 32 + c]
			}
			// untouched pitch padding stays 0
			assert pd[r * 32 + 16] == 0
		}
	}

	// Mapped pinned host memory + 2 MiB THP alignment proof (exact + non-multiple size)
	mut m_host := unsafe { nil }
	mut m_dev := unsafe { nil }
	assert host_alloc_mapped(&m_host, &m_dev, 64) == es_ok
	assert m_host != unsafe { nil }
	assert m_dev != unsafe { nil }
	assert host_free_mapped(m_host) == es_ok

	thp_2m := u64(2 * 1024 * 1024)
	mut m_2m_host := unsafe { nil }
	mut m_2m_dev := unsafe { nil }
	assert host_alloc_mapped(&m_2m_host, &m_2m_dev, thp_2m) == es_ok
	assert m_2m_host != unsafe { nil }
	assert m_2m_dev != unsafe { nil }
	assert u64(m_2m_host) % thp_2m == 0
	assert host_free_mapped(m_2m_host) == es_ok

	mut m_odd_host := unsafe { nil }
	mut m_odd_dev := unsafe { nil }
	assert host_alloc_mapped(&m_odd_host, &m_odd_dev, thp_2m + 123) == es_ok
	assert m_odd_host != unsafe { nil }
	assert m_odd_dev != unsafe { nil }
	assert u64(m_odd_host) % thp_2m == 0
	assert host_free_mapped(m_odd_host) == es_ok

	// Host MemAvailable query + 2 MiB-aligned chunked registration + UVA embed rollback checks
	mut mem_avail := u64(0)
	assert host_query_mem_available(&mem_avail) == es_ok
	assert mem_avail > 0
	assert host_query_mem_available(unsafe { nil }) == es_err_invalid_arg
	mut chunks := u64(99)
	assert host_register_chunked(unsafe { nil }, 2 * 1024 * 1024, 0, &chunks) == es_err_invalid_arg
	assert chunks == 0
	// Unaligned pointer (offset +1 from 2 MiB boundary) must fail closed.
	assert host_register_chunked(unsafe { voidptr(u64(0x200001)) }, 2 * 1024 * 1024, 0, &chunks) == es_err_invalid_arg
	assert host_unregister_chunked(unsafe { voidptr(u64(0x200000)) }) == es_err_invalid_arg
	mut uva_dev := unsafe { nil }
	assert host_register_embed_uva(unsafe { nil }, 2 * 1024 * 1024, &uva_dev) == es_err_invalid_arg
	assert uva_dev == unsafe { nil }
	assert host_register_embed_uva(unsafe { voidptr(u64(0x200001)) }, 2 * 1024 * 1024, &uva_dev) == es_err_invalid_arg
	// Positive 2 MiB-aligned round-trip for chunked registration + UVA embed mapping.
	mut aligned_ptr := unsafe { nil }
	assert C.posix_memalign(&aligned_ptr, thp_2m, thp_2m) == 0 && aligned_ptr != unsafe { nil }
	assert u64(aligned_ptr) % thp_2m == 0
	mut reg_chunks := u64(0)
	assert host_register_chunked(aligned_ptr, thp_2m, 0, &reg_chunks) == es_ok
	assert reg_chunks >= 1
	assert host_unregister_chunked(aligned_ptr) == es_ok
	mut reg_dev := unsafe { nil }
	assert host_register_embed_uva(aligned_ptr, thp_2m, &reg_dev) == es_ok
	assert reg_dev != unsafe { nil }
	assert host_unregister_chunked(aligned_ptr) == es_ok
	C.free(aligned_ptr)

	assert set_l2_persist_window(d_buf, 256, f32(0.5), s) == es_ok
	assert reset_l2_persist_window(s) == es_ok

	// CUDA graph capture + instantiate + launch + destroy
	assert stream_begin_capture(s) == 0
	assert memset_async(d_buf, 0x5a, 64, s) == 0
	mut g := Graph(unsafe { nil })
	mut ge := GraphExec(unsafe { nil })
	assert stream_end_capture_and_instantiate(s, &g, &ge) == 0
	assert g != unsafe { nil }
	assert ge != unsafe { nil }
	assert graph_launch(ge, s) == 0
	assert stream_synchronize(s) == 0
	mut check_b := [64]u8{}
	gpu_ext_device_to_host(&check_b[0], d_buf, 64)
	assert check_b[0] == 0x5a
	assert check_b[63] == 0x5a
	graph_destroy_pair(g, ge)

	free_device(d_buf)
	free_host_pinned(h_src)
	free_host_pinned(h_dst)
	event_destroy(ev)
	stream_destroy(s)

	// VMM lifecycle (runs full reserve/create/map/unmap/release/free when available)
	if vmm_available() {
		gran := vmm_alloc_granularity(0) or { panic('vmm_alloc_granularity failed: ${err}') }
		assert gran > 0
		va := vmm_reserve_va(gran, gran) or { panic('vmm_reserve_va failed: ${err}') }
		assert va != 0
		phys := vmm_create_physical(gran, 0) or { panic('vmm_create_physical failed: ${err}') }
		assert phys != 0
		assert vmm_map_chunk(va, gran, phys, 0) == 0
		assert vmm_unmap_chunk(va, gran) == 0
		assert vmm_release_physical(phys) == 0
		assert vmm_free_va(va, gran) == 0
	}

	// Runtime feature toggles round-trip (es_get_prefill_nvfp4_enabled gates on sm_120+)
	orig_p4 := get_prefill_nvfp4_enabled()
	set_prefill_nvfp4_enabled(1)
	if gpu_device_is_sm120_plus() {
		assert get_prefill_nvfp4_enabled() == 1
	} else {
		assert get_prefill_nvfp4_enabled() == 0
	}
	set_prefill_nvfp4_enabled(0)
	assert get_prefill_nvfp4_enabled() == 0
	set_prefill_nvfp4_enabled(orig_p4)

	orig_bv := get_moe_ballot_verify_enabled()
	set_moe_ballot_verify_enabled(1)
	assert get_moe_ballot_verify_enabled() == 1
	set_moe_ballot_verify_enabled(orig_bv)

	orig_46 := get_nvfp4_4over6_enabled()
	set_nvfp4_4over6_enabled(1)
	assert get_nvfp4_4over6_enabled() == 1
	set_nvfp4_4over6_enabled(orig_46)

	orig_lda := get_moe_lda_enabled()
	set_moe_lda_enabled(1)
	assert get_moe_lda_enabled() == 1
	set_moe_lda_enabled(orig_lda)

	orig_det := get_deterministic_mode()
	assert set_deterministic_mode(true) == 0
	assert get_deterministic_mode() == true
	assert set_deterministic_mode(orig_det) == 0

	_ := eg2_is_unified_memory()
	set_sealkv_max_splits(4)

	// StreamPair methods (fork_aux, join_aux, record_dma_wait_compute) + GraphBucketRunner methods
	mut sp := new_stream_pair()
	sp.fork_aux()
	sp.join_aux()
	sp.record_dma_wait_compute()

	mut runner := new_graph_bucket_runner([1, 4], 4)
	runner.attach_streams(sp)
	key := GraphBucketKey{
		bucket_rows:   1
		max_seq_pages: 4
	}
	mut entry := runner.get_or_alloc(key) or { panic('get_or_alloc failed: ${err}') }
	assert entry.key.bucket_rows == 1
	runner.begin_capture(key, sp.compute) or { panic('begin_capture failed: ${err}') }
	runner.abort_capture(sp.compute)
	launched := runner.launch_entry(mut entry, key, 1, 1, &sp) or { false }
	assert !launched // aborted capture has no exec graph
	runner.destroy()
	sp.destroy()
}

// ============================================================================
// 2. Extended MoE + GEMV + Norm pub fn wrappers in ffi_ext_kernels.v
// ============================================================================
fn test_ext_moe_and_gemv_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	unsafe {
		s := Stream(nil)

		// 1. moe_singleton_share_f32
		mut h_eids := [i32(0), 1, 2, 3]
		mut h_ewts := [f32(0.6), 0.4, 0.6, 0.4]
		mut h_rlog := [f32(2.0), 1.9, 0.1, 0.0, 1.85, 1.9, 2.0, 1.95]
		d_eids := gpu_alloc_zero(16)
		d_ewts := gpu_alloc_zero(16)
		d_rlog := gpu_alloc_zero(32)
		d_swap := gpu_alloc_zero(4)
		assert memcpy_sync(d_eids, &h_eids[0], 16, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_ewts, &h_ewts[0], 16, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_rlog, &h_rlog[0], 32, cuda_memcpy_host_to_device) == 0
		assert moe_singleton_share_f32(unsafe { nil }, &f32(d_ewts), &f32(d_rlog), 2, 2, 4, 2, 0.5, &i32(d_swap), s) == es_err_invalid_arg
		assert moe_singleton_share_f32(&i32(d_eids), &f32(d_ewts), &f32(d_rlog), 2, 2, 4, 2, 0.5, &i32(d_swap), s) == es_ok
		assert stream_synchronize(s) == 0

		// 2. moe_route_prior_soft_keep_f32
		mut h_resm := [u8(1), 0, 1, 0]
		mut h_pbias := [f32(0.1), 0.0, 0.2, 0.0]
		d_resm := gpu_alloc_zero(4)
		d_pbias := gpu_alloc_zero(16)
		assert memcpy_sync(d_resm, &h_resm[0], 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_pbias, &h_pbias[0], 16, cuda_memcpy_host_to_device) == 0
		assert moe_route_prior_soft_keep_f32(unsafe { nil }, &u8(d_resm), &f32(d_pbias), &i32(d_eids), &f32(d_ewts), 2, 4, 2, 0.5, 0.05, 1, s) == es_err_invalid_arg
		assert moe_route_prior_soft_keep_f32(&f32(d_rlog), &u8(d_resm), &f32(d_pbias), &i32(d_eids), &f32(d_ewts), 2, 4, 2, 0.5, 0.05, 1, s) == es_ok
		assert stream_synchronize(s) == 0
		assert memcpy_sync(&h_eids[0], d_eids, 16, cuda_memcpy_device_to_host) == 0
		assert h_eids[0] == 0

		// Shared small FP16 buffers for MoE/GEMV/Norm wrappers
		one_h := f32_to_f16_bits(1.0)
		half_h := f32_to_f16_bits(0.5)
		mut h_x := []u16{len: 128, init: half_h}
		mut h_w := []u16{len: 8 * 128, init: one_h}
		for k in 0 .. 128 {
			h_w[3 * 128 + k] = f32_to_f16_bits(2.0) // expert 3 strongest
		}
		d_x := gpu_alloc_zero(u64(h_x.len * 2))
		d_w := gpu_alloc_zero(u64(h_w.len * 2))
		d_w2 := gpu_alloc_zero(u64(h_w.len * 2))
		d_y := gpu_alloc_zero(u64(8 * 128 * 2))
		d_scr := gpu_alloc_zero(u64(8 * 128 * 4))
		assert memcpy_sync(d_x, &h_x[0], u64(h_x.len * 2), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_w, &h_w[0], u64(h_w.len * 2), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_w2, &h_w[0], u64(h_w.len * 2), cuda_memcpy_host_to_device) == 0

		// 3. moe_more_lookahead_f16
		assert moe_more_lookahead_f16(unsafe { nil }, d_w, &f32(d_scr), &i32(d_eids), &f32(d_ewts), 1, 128, 8, 2, s) == es_err_invalid_arg
		assert moe_more_lookahead_f16(d_x, d_w, &f32(d_scr), &i32(d_eids), &f32(d_ewts), 1, 128, 8, 2, s) == es_ok
		assert stream_synchronize(s) == 0
		assert memcpy_sync(&h_eids[0], d_eids, 8, cuda_memcpy_device_to_host) == 0
		assert h_eids[0] == 3

		// 4. moe_fused_router_shared_gu_f16
		assert moe_fused_router_shared_gu_f16(d_x, d_w, d_w, d_w2, &i32(d_eids), &f32(d_ewts), d_y, 1, 128, 8, 8, 2, s) == es_ok
		assert stream_synchronize(s) == 0
		assert memcpy_sync(&h_eids[0], d_eids, 8, cuda_memcpy_device_to_host) == 0
		assert h_eids[0] == 3

		// 5. moe_monomoe_swapab_f16 (poisoned destination must be fully overwritten)
		mut h_poison8 := [u16(0x7fc0), 0x7fc0, 0x7fc0, 0x7fc0, 0x7fc0, 0x7fc0, 0x7fc0, 0x7fc0]
		assert memcpy_sync(d_y, &h_poison8[0], 16, cuda_memcpy_host_to_device) == 0
		assert moe_monomoe_swapab_f16(d_x, d_w, d_y, 9, 8, 128, s) == es_err_invalid_arg
		assert moe_monomoe_swapab_f16(d_x, d_w, d_y, 1, 8, 128, s) == es_ok
		assert stream_synchronize(s) == 0
		mut h_out8 := [8]u16{}
		assert memcpy_sync(&h_out8[0], d_y, 16, cuda_memcpy_device_to_host) == 0
		for i in 0 .. 8 {
			assert h_out8[i] != u16(0x7fc0), 'moe_monomoe_swapab left NaN poison at ${i}'
			assert (h_out8[i] & 0x7c00) != 0x7c00, 'moe_monomoe_swapab non-finite output at ${i}'
		}
		assert f16_bits_to_f32(h_out8[3]) > 100.0 // 128 * 0.5 * 2.0 = 128.0

		// 6. moe_prefetch_l2
		mut h_ptrs := [d_w]
		d_ptrs := gpu_alloc_zero(8)
		mut h_pid := [i32(0)]
		assert memcpy_sync(d_ptrs, &h_ptrs[0], 8, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_eids, &h_pid[0], 4, cuda_memcpy_host_to_device) == 0
		assert moe_prefetch_l2(unsafe { nil }, &i32(d_eids), 1, 256, s) == es_err_invalid_arg
		assert moe_prefetch_l2(d_ptrs, &i32(d_eids), 1, 256, s) == es_ok
		assert stream_synchronize(s) == 0

		// 7. moe_cluster_router_dsmem_f16
		assert moe_cluster_router_dsmem_f16(d_x, d_w, &i32(d_eids), &f32(d_ewts), 1, 128, 8, 2, s) == es_ok
		assert stream_synchronize(s) == 0
		assert memcpy_sync(&h_eids[0], d_eids, 8, cuda_memcpy_device_to_host) == 0
		assert h_eids[0] == 3

		// 8 & 9. moe_sm120_nvfp4_grouped_mma_f16 + moe_sm120_mxfp8_grouped_mma_f16
		d_a := gpu_alloc_zero(128)
		d_asf := gpu_alloc_zero(16)
		d_b := gpu_alloc_zero(2 * 16 * 128)
		d_bsf := gpu_alloc_zero(2 * 16 * 16)
		d_offs := gpu_alloc_zero(8)
		mut h_offs := [i32(0), 1]
		mut h_aeid := [i32(0)]
		assert memcpy_sync(d_offs, &h_offs[0], 8, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_eids, &h_aeid[0], 4, cuda_memcpy_host_to_device) == 0
		assert memset_async(d_a, 0x22, 64, s) == 0 // 1.0 in e2m1 nibbles
		assert memset_async(d_b, 0x22, 16 * 64, s) == 0
		assert memset_async(d_asf, 0x38, 8, s) == 0 // 1.0 in e4m3
		assert memset_async(d_bsf, 0x38, 16 * 8, s) == 0
		assert moe_sm120_nvfp4_grouped_mma_f16(&u8(d_a), &u8(d_asf), &u8(d_b), &u8(d_bsf), &i32(d_offs), &i32(d_eids), d_y, 1, 1, 16, 48, 1.0, s) == es_err_invalid_arg
		assert memcpy_sync(d_y, &h_poison8[0], 16, cuda_memcpy_host_to_device) == 0
		assert moe_sm120_nvfp4_grouped_mma_f16(&u8(d_a), &u8(d_asf), &u8(d_b), &u8(d_bsf), &i32(d_offs), &i32(d_eids), d_y, 1, 1, 16, 64, 1.0, s) == es_ok
		assert stream_synchronize(s) == 0
		assert memcpy_sync(&h_out8[0], d_y, 16, cuda_memcpy_device_to_host) == 0
		for i in 0 .. 8 {
			assert h_out8[i] != u16(0x7fc0), 'nvfp4 grouped mma left NaN poison at ${i}'
			assert (h_out8[i] & 0x7c00) != 0x7c00, 'nvfp4 grouped mma non-finite output'
		}

		assert memset_async(d_a, 0x38, 64, s) == 0 // 1.0 in e4m3
		assert memset_async(d_b, 0x38, 16 * 64, s) == 0
		assert memset_async(d_asf, 127, 4, s) == 0 // 1.0 in ue8m0
		assert memset_async(d_bsf, 127, 16 * 4, s) == 0
		assert memcpy_sync(d_y, &h_poison8[0], 16, cuda_memcpy_host_to_device) == 0
		assert moe_sm120_mxfp8_grouped_mma_f16(&u8(d_a), &u8(d_asf), &u8(d_b), &u8(d_bsf), &i32(d_offs), &i32(d_eids), d_y, 1, 1, 16, 64, s) == es_ok
		assert stream_synchronize(s) == 0
		assert memcpy_sync(&h_out8[0], d_y, 16, cuda_memcpy_device_to_host) == 0
		assert h_out8[0] != u16(0x7fc0), 'mxfp8 grouped mma left NaN poison at [0]'
		assert f16_bits_to_f32(h_out8[0]) > 60.0 // 64 * 1.0 * 1.0 = 64.0

		// 10. moe_sublayer_pdl_megakernel_f16
		d_nw := gpu_alloc_zero(256)
		d_sent := gpu_alloc_zero(4)
		mut h_nw := []u16{len: 128, init: one_h}
		assert memcpy_sync(d_nw, &h_nw[0], 256, cuda_memcpy_host_to_device) == 0
		assert moe_sublayer_pdl_megakernel_f16(d_x, d_nw, d_w, d_w2, d_w, d_y, &f32(d_scr), &u32(d_sent), 1, 128, 8, 1e-5, u32(0), s) == es_err_invalid_arg
		assert moe_sublayer_pdl_megakernel_f16(d_x, d_nw, d_w, d_w2, d_w, d_y, &f32(d_scr), &u32(d_sent), 1, 128, 8, 1e-5, u32(1), s) == es_ok
		assert stream_synchronize(s) == 0

		// 11 & 12. fp8_w8a8_warmup_cache + fp8_w8a8_linear_f16
		assert fp8_w8a8_warmup_cache(s) == es_ok
		assert fp8_w8a8_linear_f16(&u8(d_a), &u8(d_b), 0.5, 0.5, unsafe { nil }, d_y, 1, 16, 48, 0, 32, s) == es_err_invalid_arg
		assert fp8_w8a8_linear_f16(&u8(d_a), &u8(d_b), 0.5, 0.5, unsafe { nil }, d_y, 1, 16, 64, 0, 32, s) == es_ok
		assert stream_synchronize(s) == 0
		assert memcpy_sync(&h_out8[0], d_y, 16, cuda_memcpy_device_to_host) == 0
		assert math.abs(f16_bits_to_f32(h_out8[0]) - 16.0) < 0.5 // 64 * 0.5 * 0.5 = 16.0

		// 13. gemv_splitk_det_f16
		assert gemv_splitk_det_f16(d_x, d_w, d_y, &f32(d_scr), 1, 8, 128, 4, 1, s) == es_ok
		assert stream_synchronize(s) == 0
		assert memcpy_sync(&h_out8[0], d_y, 16, cuda_memcpy_device_to_host) == 0
		assert f16_bits_to_f32(h_out8[3]) > 100.0

		// 14. exl3_tall_m_relu2_f16
		d_tr := gpu_alloc_zero(u64((64 / 16) * (64 / 16) * 8 * 4 * 4))
		assert exl3_tall_m_relu2_f16(d_x, &u32(d_tr), d_nw, d_nw, d_y, 1, 40, 64, 4, 0, 0, 0, s) == es_err_invalid_arg
		assert exl3_tall_m_relu2_f16(d_x, &u32(d_tr), d_nw, d_nw, d_y, 1, 64, 64, 4, 0, 1, 1, s) == es_ok
		assert stream_synchronize(s) == 0

		// 15. cluster_rmsnorm_mix_f16
		assert cluster_rmsnorm_mix_f16(d_x, d_x, d_nw, d_y, 1, 128, 1e-5, s) == es_ok
		assert stream_synchronize(s) == 0
		assert memcpy_sync(&h_out8[0], d_y, 16, cuda_memcpy_device_to_host) == 0
		assert math.abs(f16_bits_to_f32(h_out8[0]) - 1.0) < 0.05

		free_device(d_eids)
		free_device(d_ewts)
		free_device(d_rlog)
		free_device(d_swap)
		free_device(d_resm)
		free_device(d_pbias)
		free_device(d_x)
		free_device(d_w)
		free_device(d_w2)
		free_device(d_y)
		free_device(d_scr)
		free_device(d_ptrs)
		free_device(d_a)
		free_device(d_asf)
		free_device(d_b)
		free_device(d_bsf)
		free_device(d_offs)
		free_device(d_nw)
		free_device(d_sent)
		free_device(d_tr)
	}
}

// ============================================================================
// 3. Extended LM-Head + Sampler + Graph Switch + 3-Stream + DMA + Registry
// ============================================================================
fn test_ext_lmhead_sampler_graph_dma_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	unsafe {
		s := Stream(nil)

		// 16. lmhead_nvfp4_fused_mask_top32
		d_xq := gpu_alloc_zero(32)
		d_xsf := gpu_alloc_zero(4)
		d_xgs := gpu_alloc_zero(4)
		d_wq := gpu_alloc_zero(64 * 32)
		d_wsf := gpu_alloc_zero(64 * 4)
		d_ov := gpu_alloc_zero(32 * 4)
		d_oi := gpu_alloc_zero(32 * 4)
		d_sv := gpu_alloc_zero(4 * 32 * 4)
		d_si := gpu_alloc_zero(4 * 32 * 4)
		mut one_f := f32(1.0)
		assert memcpy_sync(d_xgs, &one_f, 4, cuda_memcpy_host_to_device) == 0
		assert memset_async(d_xq, 0x22, 32, s) == 0
		assert memset_async(d_xsf, 0x38, 4, s) == 0
		assert memset_async(d_wq, 0x22, 64 * 32, s) == 0
		assert memset_async(d_wsf, 0x38, 64 * 4, s) == 0
		assert lmhead_nvfp4_fused_mask_top32(&u8(d_xq), &u8(d_xsf), &f32(d_xgs), &u8(d_wq), &u8(d_wsf), 1.0, unsafe { nil }, &f32(d_ov), &i32(d_oi), &f32(d_sv), &i32(d_si), 1, 64, 64, 4, s) == es_ok
		assert stream_synchronize(s) == 0

		// 17. lmhead_cluster_major_readout_f16
		one_h := f32_to_f16_bits(1.0)
		mut h_f16 := []u16{len: 64 * 16, init: one_h}
		d_f16 := gpu_alloc_zero(u64(h_f16.len * 2))
		assert memcpy_sync(d_f16, &h_f16[0], u64(h_f16.len * 2), cuda_memcpy_host_to_device) == 0
		d_coff := gpu_alloc_zero(20)
		d_ctok := gpu_alloc_zero(64 * 4)
		mut h_coff := [i32(0), 16, 32, 48, 64]
		mut h_ctok := []i32{len: 64, init: i32(index)}
		assert memcpy_sync(d_coff, &h_coff[0], 20, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_ctok, &h_ctok[0], 64 * 4, cuda_memcpy_host_to_device) == 0
		assert lmhead_cluster_major_readout_f16(d_f16, d_f16, &i32(d_coff), &i32(d_ctok), d_f16, unsafe { nil }, &f32(d_ov), &i32(d_oi), 1, 64, 16, 4, 2, 4, s) == es_ok
		assert stream_synchronize(s) == 0

		// 18. split_vocab_gumbel_sample_f32
		mut h_log := []f32{len: 256, init: f32(-2.0)}
		h_log[77] = 10.0
		d_log := gpu_alloc_zero(256 * 4)
		d_sc64 := gpu_alloc_zero(8)
		d_gscr := gpu_alloc_zero(8192)
		d_seq := gpu_alloc_zero(8)
		d_pos := gpu_alloc_zero(8)
		assert memcpy_sync(d_log, &h_log[0], 256 * 4, cuda_memcpy_host_to_device) == 0
		assert split_vocab_gumbel_sample_f32(&f32(d_log), unsafe { nil }, &i32(d_oi), &f64(d_sc64), d_gscr, 8192, 1, 256, 0.01, 0, 1.0, u64(42), &u64(d_seq), &u64(d_pos), s) == es_ok
		assert stream_synchronize(s) == 0
		mut got_tok := i32(-1)
		assert memcpy_sync(&got_tok, d_oi, 4, cuda_memcpy_device_to_host) == 0
		assert got_tok == 77

		// 19. sparse_subvocab_residual_sample_f32
		mut h_psub := [f32(0.1), 0.8, 0.1, 0.0]
		mut h_qsub := [f32(0.2), 0.1, 0.2, 0.5]
		mut h_s2f := [i32(100), 200, 300, 400]
		d_psub := gpu_alloc_zero(16)
		d_qsub := gpu_alloc_zero(16)
		d_s2f := gpu_alloc_zero(16)
		d_rm := gpu_alloc_zero(4)
		assert memcpy_sync(d_psub, &h_psub[0], 16, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_qsub, &h_qsub[0], 16, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_s2f, &h_s2f[0], 16, cuda_memcpy_host_to_device) == 0
		assert sparse_subvocab_residual_sample_f32(&f32(d_psub), &f32(d_qsub), &i32(d_s2f), &i32(d_oi), &f32(d_rm), 1, 4, u64(7), &u64(d_seq), &u64(d_pos), s) == es_ok
		assert stream_synchronize(s) == 0
		assert memcpy_sync(&got_tok, d_oi, 4, cuda_memcpy_device_to_host) == 0
		assert got_tok == 200

		// 20 & 21. cpu_simd16_argmax_f32 + cpu_exact_nucleus_f32
		mut am_id := i32(-1)
		mut am_v := f32(0.0)
		assert cpu_simd16_argmax_f32(&h_log[0], 256, &am_id, &am_v) == es_ok
		assert am_id == 77
		assert am_v == 10.0

		mut nuc_id := i32(-1)
		mut nuc_p := f64(0.0)
		assert cpu_exact_nucleus_f32(&h_log[0], 256, 0.5, 16, 0.9, 0.01, 0.01, &nuc_id, &nuc_p) == es_ok
		assert nuc_id == 77
		assert nuc_p > 0.9

		// 22, 23, 24, 27. graph_switch_verify_create / launch / cost_probe / destroy
		d_w := gpu_alloc_zero(4)
		d_pkt := gpu_alloc_zero(32)
		d_execw := gpu_alloc_zero(4)
		mut gh := unsafe { nil }
		assert graph_switch_verify_create(&gh, &i32(d_w), &i32(d_pkt), &f32(d_ov), &i32(d_execw)) == es_ok
		assert gh != unsafe { nil }
		hpkt_raw := malloc_host_pinned(u64(sizeof(C.es_verify_packet_t))) or { panic('pinned failed') }
		mut hpkt := &C.es_verify_packet_t(hpkt_raw)
		hpkt.width = 4
		hpkt.draft_ids[0] = 10
		hpkt.draft_ids[1] = 11
		hpkt.draft_ids[2] = 12
		hpkt.draft_ids[3] = 13
		assert graph_switch_verify_launch(gh, hpkt, s) == es_ok
		assert stream_synchronize(s) == 0
		mut got_w := i32(0)
		assert memcpy_sync(&got_w, d_execw, 4, cuda_memcpy_device_to_host) == 0
		assert got_w == 4

		mut eager_us := f32(0.0)
		mut graph_us := f32(0.0)
		mut rec_g := i32(-1)
		assert graph_cost_probe_us(gh, hpkt, 5, &eager_us, &graph_us, &rec_g, s) == es_ok
		assert eager_us > 0.0
		assert graph_us > 0.0
		assert graph_switch_verify_destroy(gh) == es_ok
		free_host_pinned(hpkt_raw)

		// 25. three_stream_overlap_step
		s1 := stream_create_non_blocking()
		s2 := stream_create_non_blocking()
		s3 := stream_create_non_blocking()
		d_m := gpu_alloc_zero(256)
		d_a := gpu_alloc_zero(256)
		d_b := gpu_alloc_zero(256)
		d_o := gpu_alloc_zero(256)
		assert three_stream_overlap_step(&f32(d_m), &f32(d_a), &f32(d_b), &f32(d_o), 64, s1, s2, s3) == es_ok
		assert stream_synchronize(s1) == 0
		mut got_o0 := f32(0.0)
		assert memcpy_sync(&got_o0, d_o, 4, cuda_memcpy_device_to_host) == 0
		assert math.abs(got_o0 - 7.0) < 1e-4

		// 26. stream_write_value32_dma
		mut mh := unsafe { nil }
		mut md := unsafe { nil }
		assert host_alloc_mapped(&mh, &md, 4) == es_ok
		*(&u32(mh)) = u32(0)
		mut used_drv := i32(-1)
		assert stream_write_value32_dma(&u32(mh), u32(0x12345678), &used_drv, s1) == es_ok
		assert stream_synchronize(s1) == 0
		assert *(&u32(mh)) == u32(0x12345678)
		assert host_free_mapped(mh) == es_ok

		// 28. graph_registry_select_profile
		mut prof := C.es_graph_registry_profile_t{}
		assert graph_registry_select_profile(12, 0, 188, &prof) == es_ok
		assert prof.max_graph_batch == 64
		assert prof.l2_persist_mib == 32
		mut prof_agx := C.es_graph_registry_profile_t{}
		assert graph_registry_select_profile(8, 7, 16, &prof_agx) == es_ok
		assert prof_agx.sm_arch == 87
		assert prof_agx.supports_pdl == 0
		assert prof_agx.max_graph_batch == 16
		assert prof_agx.l2_persist_mib == 1
		mut prof_nano := C.es_graph_registry_profile_t{}
		assert graph_registry_select_profile(8, 7, 8, &prof_nano) == es_ok
		assert prof_nano.sm_arch == 87
		assert prof_nano.supports_pdl == 0
		assert prof_nano.max_graph_batch == 8
		assert prof_nano.l2_persist_mib == 0

		stream_destroy(s1)
		stream_destroy(s2)
		stream_destroy(s3)
		free_device(d_xq)
		free_device(d_xsf)
		free_device(d_xgs)
		free_device(d_wq)
		free_device(d_wsf)
		free_device(d_ov)
		free_device(d_oi)
		free_device(d_sv)
		free_device(d_si)
		free_device(d_f16)
		free_device(d_coff)
		free_device(d_ctok)
		free_device(d_log)
		free_device(d_sc64)
		free_device(d_gscr)
		free_device(d_seq)
		free_device(d_pos)
		free_device(d_psub)
		free_device(d_qsub)
		free_device(d_s2f)
		free_device(d_rm)
		free_device(d_w)
		free_device(d_pkt)
		free_device(d_execw)
		free_device(d_m)
		free_device(d_a)
		free_device(d_b)
		free_device(d_o)
	}
}

fn test_event_create_blocking_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	s := stream_create_non_blocking()
	assert s != unsafe { nil }
	ev := event_create_blocking() or { panic('event_create_blocking failed: ${err}') }
	assert ev != unsafe { nil }

	h_src := malloc_host_pinned(128) or { panic('malloc_host_pinned src failed: ${err}') }
	h_dst := malloc_host_pinned(128) or { panic('malloc_host_pinned dst failed: ${err}') }
	d_buf := gpu_alloc_zero(128)
	defer {
		free_device(d_buf)
		free_host_pinned(h_src)
		free_host_pinned(h_dst)
		event_destroy(ev)
		stream_destroy(s)
	}
	unsafe {
		ps := &u8(h_src)
		pd := &u8(h_dst)
		for i in 0 .. 128 {
			ps[i] = u8((i * 13 + 5) & 0xff)
			pd[i] = u8(0xa5)
		}
	}
	assert memcpy_async(d_buf, h_src, 128, cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(h_dst, d_buf, 128, cuda_memcpy_device_to_host, s) == 0
	assert event_record(ev, s) == 0
	assert event_synchronize(ev) == 0
	unsafe {
		ps := &u8(h_src)
		pd := &u8(h_dst)
		for i in 0 .. 128 {
			assert pd[i] == ps[i], 'blocking event DMA mismatch at byte ${i}'
		}
	}
}
