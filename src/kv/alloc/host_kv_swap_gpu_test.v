// Scope: Fail-closed local CUDA GPU test for HostKvStreamPool.get_page_h2d_async_sync_info pinned staging, D2H readback parity, and CUDA-graph capture rejection.
// Targets: HostKvStreamPool.put_page, get_page_h2d_async_sync_info, free_all.
// Invariants: fail-closed CUDA check, exact D2H byte parity on non-zero pattern with trailing canary, CUDA-graph capture rejects compressed H2D with misses++, raw_length mismatch fails closed with misses++.
// Roofline: real H2D DMA + stream sync on pinned staging buffer (compressed) and async H2D (uncompressed).
module alloc

import cuda

fn test_host_kv_h2d_gpu_uncompressed_and_compressed_pinned_staging() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for host_kv_swap_gpu_test'

	stream := cuda.stream_create_non_blocking()
	assert stream != cuda.Stream(unsafe { nil })
	defer {
		cuda.stream_destroy(stream)
	}

	raw_len := 65536
	canary_bytes := 64
	d_buf := cuda.malloc_device(u64(raw_len + canary_bytes)) or { panic(err) }
	defer {
		cuda.free_device(d_buf)
	}
	assert cuda.memset_async(d_buf, 0xa5, u64(raw_len + canary_bytes), stream) == 0
	assert cuda.stream_synchronize(stream) == 0

	mut raw := []u8{len: raw_len}
	for i in 0 .. raw_len {
		raw[i] = u8(((i / 64) + 13) & 0x3f)
	}

	// 1. Uncompressed GPU H2D -> caller sync -> D2H parity with canary preserved.
	mut raw_pool := new_host_kv_stream_pool(4, 16)
	defer {
		raw_pool.free_all()
	}
	raw_pool.put_page(7, 0, raw) or { panic(err) }
	assert !raw_pool.pages[host_kv_page_key(7, 0)].compressed
	copied_raw, raw_did_sync := raw_pool.get_page_h2d_async_sync_info(7, 0, d_buf, stream) or {
		panic(err)
	}
	assert copied_raw == raw_len
	assert !raw_did_sync
	assert cuda.stream_synchronize(stream) == 0
	mut host_raw := []u8{len: raw_len + canary_bytes}
	assert cuda.memcpy_sync(host_raw.data, d_buf, u64(host_raw.len), 2) == 0
	assert host_raw[..raw_len] == raw
	for i in raw_len .. host_raw.len {
		assert host_raw[i] == u8(0xa5), 'trailing GPU canary corrupted at byte ${i}'
	}

	// 2. Compressed GPU H2D pinned staging + CUDA-graph capture fail-closed guard.
	mut comp_pool := new_host_kv_stream_pool(4, 16)
	comp_pool.swap_compression_enabled = true
	defer {
		comp_pool.free_all()
	}
	$if linux {
		$if zstd ? {
			// Reset device buffer before compressed restore so parity proves real H2D DMA.
			assert cuda.memset_async(d_buf, 0x5a, u64(raw_len), stream) == 0
			assert cuda.stream_synchronize(stream) == 0

			comp_pool.put_page(1, 0, raw) or { panic(err) }
			assert comp_pool.pages[host_kv_page_key(1, 0)].compressed
			assert comp_pool.pages[host_kv_page_key(1, 0)].length < raw_len / 2

			copied_comp, comp_did_sync := comp_pool.get_page_h2d_async_sync_info(1, 0, d_buf,
				stream) or { panic(err) }
			assert copied_comp == raw_len
			assert comp_did_sync
			assert comp_pool.h2d_bytes_copied == u64(raw_len)
			mut host_comp := []u8{len: raw_len + canary_bytes}
			assert cuda.memcpy_sync(host_comp.data, d_buf, u64(host_comp.len), 2) == 0
			assert host_comp[..raw_len] == raw
			for i in raw_len .. host_comp.len {
				assert host_comp[i] == u8(0xa5), 'trailing GPU canary corrupted after compressed H2D at byte ${i}'
			}

			// CUDA-graph capture must reject compressed get_page_h2d_async_sync_info fail-closed.
			misses_before_cap := comp_pool.misses
			cap_rc := cuda.stream_begin_capture(stream)
			assert cap_rc == 0, 'stream_begin_capture failed: rc=${cap_rc}'
			assert cuda.stream_is_capturing(stream)
			mut cap_rejected := false
			mut cap_err := ''
			if _, _ := comp_pool.get_page_h2d_async_sync_info(1, 0, d_buf, stream) {
				cap_rejected = false
			} else {
				cap_rejected = true
				cap_err = err.msg()
			}
			mut gr := cuda.Graph(unsafe { nil })
			mut ex := cuda.GraphExec(unsafe { nil })
			end_rc := cuda.stream_end_capture_and_instantiate(stream, &gr, &ex)
			if end_rc == 0 {
				cuda.graph_destroy_pair(gr, ex)
			}
			assert !cuda.stream_is_capturing(stream)
			assert cap_rejected, 'expected CUDA-graph capture rejection on compressed H2D'
			assert cap_err.contains('CUDA-graph capture'), 'unexpected capture error: ${cap_err}'
			assert comp_pool.misses == misses_before_cap + 1

			// raw_length mismatch fails closed and increments misses on GPU path.
			k := host_kv_page_key(1, 0)
			saved_entry := comp_pool.pages[k]
			comp_pool.pages[k] = HostPageEntry{
				...saved_entry
				raw_length: raw_len + 16
			}
			misses_before_len := comp_pool.misses
			if _, _ := comp_pool.get_page_h2d_async_sync_info(1, 0, d_buf, stream) {
				assert false, 'expected raw_length mismatch error'
			}
			assert comp_pool.misses == misses_before_len + 1
			comp_pool.pages[k] = saved_entry

			// Missing swap_codec fails closed with misses++.
			saved_codec := comp_pool.swap_codec
			comp_pool.swap_codec = unsafe { nil }
			misses_before_nil := comp_pool.misses
			if _, _ := comp_pool.get_page_h2d_async_sync_info(1, 0, d_buf, stream) {
				comp_pool.swap_codec = saved_codec
				assert false, 'expected nil swap_codec error'
			}
			assert comp_pool.misses == misses_before_nil + 1
			comp_pool.swap_codec = saved_codec
			return
		}
	}
	if _ := comp_pool.put_page(1, 0, raw) {
		assert false, 'expected fail-closed error when built without -d zstd'
	}
}
