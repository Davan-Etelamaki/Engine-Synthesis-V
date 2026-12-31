module runtime

// Scope: CUDA lifecycle tests for Qwen4Arenas Photon fine-ring, LSE, and log_m_eff allocators.
// Targets: clear_photon_fine_rings, ensure_photon_fine_ring, ensure_photon_lse_total,
//   ensure_photon_log_m_eff.
// Invariants: initial alloc zeroes buffers; same-size reuse returns identical pointer;
//   growth replaces old buffer cleanly with updated cap/stride/tail_cap; log_m_eff growth
//   preserves valid prefix chunks verbatim and zeroes newly grown tail on D2H readback.

import cuda
import loader.manifest
import math

fn new_photon_alloc_test_arena() &Qwen4Arenas {
	mut a := &Qwen4Arenas{
		manifest: manifest.ModelManifest{
			cfg: manifest.ModelConfig{
				hidden_size: 256
			}
		}
		streams:  cuda.new_stream_pair()
	}
	a.cfg.page_size = 256
	a.cfg.max_seq_len = 2048
	a.kv_bufs.kv_num_layers = 2
	return a
}

fn test_ensure_photon_fine_ring_alloc_clear_reuse_and_grow_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	mut a := new_photon_alloc_test_arena()
	defer {
		a.close()
	}
	assert a.ensure_photon_fine_ring(16, 2, 32)
	k0 := a.kv_bufs.photon_fine_k_ring
	v0 := a.kv_bufs.photon_fine_v_ring
	stride0 := a.kv_bufs.photon_fine_layer_stride
	cap0 := a.kv_bufs.photon_fine_cap
	assert k0 != unsafe { nil } && v0 != unsafe { nil }
	assert stride0 >= u64(16 * 2 * 32 * 2)
	assert cap0 == stride0 * 4
	assert a.kv_bufs.photon_tail_cap == 16

	// H2D non-zero bytes, verify D2H sees them, then clear_photon_fine_rings() zeroes all bytes.
	fill_len := int(cap0)
	mut h_nz := []u8{len: fill_len}
	for i := 0; i < fill_len; i++ {
		h_nz[i] = u8((i * 37 + 13) & 0xff)
		if h_nz[i] == 0 {
			h_nz[i] = 1
		}
	}
	assert a.streams.dma_h2d_sync(k0, h_nz.data, cap0) == 0
	mut h_read := []u8{len: fill_len, init: u8(0)}
	assert a.streams.dma_d2h_sync(h_read.data, k0, cap0) == 0
	assert h_read[0] == h_nz[0] && h_read[fill_len - 1] == h_nz[fill_len - 1]

	a.clear_photon_fine_rings()
	assert cuda.stream_synchronize(a.streams.compute) == 0
	mut h_clr := []u8{len: fill_len, init: u8(0xaa)}
	assert a.streams.dma_d2h_sync(h_clr.data, k0, cap0) == 0
	for i := 0; i < fill_len; i++ {
		assert h_clr[i] == 0, 'clear_photon_fine_rings left non-zero byte at ${i}'
	}

	// Same-size reuse returns the exact same pointer.
	assert a.ensure_photon_fine_ring(16, 2, 32)
	assert a.kv_bufs.photon_fine_k_ring == k0
	assert a.kv_bufs.photon_fine_v_ring == v0

	// Grow reallocates a new zeroed buffer and updates cap, layer_stride, and tail_cap.
	assert a.ensure_photon_fine_ring(32, 2, 32)
	k1 := a.kv_bufs.photon_fine_k_ring
	stride1 := a.kv_bufs.photon_fine_layer_stride
	cap1 := a.kv_bufs.photon_fine_cap
	assert k1 != unsafe { nil }
	assert a.kv_bufs.photon_fine_v_ring != unsafe { nil }
	assert stride1 > stride0
	assert cap1 == stride1 * 4
	assert a.kv_bufs.photon_tail_cap == 32
	assert cuda.stream_synchronize(a.streams.compute) == 0
	mut h_grown := []u8{len: int(cap1), init: u8(0x55)}
	assert a.streams.dma_d2h_sync(h_grown.data, k1, cap1) == 0
	for i := 0; i < h_grown.len; i++ {
		assert h_grown[i] == 0, 'grown photon fine ring not zeroed at ${i}'
	}
}

fn test_ensure_photon_lse_total_alloc_reuse_and_grow_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	mut a := new_photon_alloc_test_arena()
	defer {
		a.close()
	}
	assert a.ensure_photon_lse_total(2, 1, 8)
	p0 := voidptr(a.kv_bufs.photon_lse_total)
	stride0 := a.kv_bufs.photon_lse_layer_stride
	cap0 := a.kv_bufs.photon_lse_cap
	assert p0 != unsafe { nil }
	assert stride0 >= u64(8 * 4)
	assert cap0 == stride0 * 2

	// Reuse hit keeps identical pointer and stride.
	assert a.ensure_photon_lse_total(2, 1, 8)
	assert voidptr(a.kv_bufs.photon_lse_total) == p0
	assert a.kv_bufs.photon_lse_layer_stride == stride0

	// Write non-zero floats, then grow to a larger per-layer stride and verify zeroed D2H.
	n0 := int(cap0 / 4)
	mut h_nz := []f32{len: n0}
	for i := 0; i < n0; i++ {
		h_nz[i] = f32(i + 1) * f32(0.5)
	}
	assert a.streams.dma_h2d_sync(p0, h_nz.data, cap0) == 0

	assert a.ensure_photon_lse_total(2, 1, 128)
	p1 := voidptr(a.kv_bufs.photon_lse_total)
	stride1 := a.kv_bufs.photon_lse_layer_stride
	cap1 := a.kv_bufs.photon_lse_cap
	assert p1 != unsafe { nil }
	assert stride1 > stride0
	assert cap1 == stride1 * 2
	assert cuda.stream_synchronize(a.streams.compute) == 0
	n1 := int(cap1 / 4)
	mut h_grown := []f32{len: n1, init: f32(-7.0)}
	assert a.streams.dma_d2h_sync(h_grown.data, p1, cap1) == 0
	for i := 0; i < n1; i++ {
		assert h_grown[i] == f32(0.0), 'grown photon_lse_total not zeroed at ${i}'
	}
}

fn test_ensure_photon_log_m_eff_preserve_prefix_on_grow_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	mut a := new_photon_alloc_test_arena()
	defer {
		a.close()
	}
	assert a.ensure_photon_log_m_eff(2, 4, 2, 0)
	p0 := voidptr(a.kv_bufs.photon_log_m_eff)
	assert p0 != unsafe { nil }
	assert a.kv_bufs.photon_log_m_eff_stride == u64(4 * 2 * 4)
	assert a.kv_bufs.photon_log_m_eff_valid_chunks == [0, 0]

	// Reuse hit returns exact same pointer.
	assert a.ensure_photon_log_m_eff(2, 4, 2, 0)
	assert voidptr(a.kv_bufs.photon_log_m_eff) == p0

	// Populate distinct per-layer values; layer 0 has 3 valid chunks, layer 1 has 1 valid chunk.
	mut h_init := []f32{len: 2 * 4 * 2}
	for li := 0; li < 2; li++ {
		for e := 0; e < 8; e++ {
			h_init[li * 8 + e] = f32((li + 1) * 10 + e) * f32(0.25)
		}
	}
	assert a.streams.dma_h2d_sync(p0, h_init.data, u64(h_init.len * 4)) == 0
	a.kv_bufs.photon_log_m_eff_valid_chunks[0] = 3
	a.kv_bufs.photon_log_m_eff_valid_chunks[1] = 1

	// Reject preserve_chunks > num_chunks without touching existing buffer.
	assert !a.ensure_photon_log_m_eff(2, 4, 2, 5)
	assert voidptr(a.kv_bufs.photon_log_m_eff) == p0

	// Grow with preserve_chunks=2: preserves [2, 1] chunks verbatim and zeroes new tail.
	assert a.ensure_photon_log_m_eff(2, 32, 2, 2)
	p1 := voidptr(a.kv_bufs.photon_log_m_eff)
	assert p1 != unsafe { nil }
	assert a.kv_bufs.photon_log_m_eff_stride == u64(32 * 2 * 4)
	assert a.kv_bufs.photon_log_m_eff_valid_chunks == [2, 1]
	assert cuda.stream_synchronize(a.streams.compute) == 0
	mut h_grown := []f32{len: 2 * 32 * 2, init: f32(-99.0)}
	assert a.streams.dma_d2h_sync(h_grown.data, p1, u64(h_grown.len * 4)) == 0
	for li := 0; li < 2; li++ {
		keep_e := a.kv_bufs.photon_log_m_eff_valid_chunks[li] * 2
		for e := 0; e < keep_e; e++ {
			want := h_init[li * 8 + e]
			got := h_grown[li * 64 + e]
			assert math.abs(got - want) <= f32(1e-6), 'log_m_eff prefix mismatch l=${li} e=${e}: got=${got} want=${want}'
		}
		for e := keep_e; e < 64; e++ {
			assert h_grown[li * 64 + e] == f32(0.0), 'log_m_eff tail not zeroed l=${li} e=${e}'
		}
	}
}
