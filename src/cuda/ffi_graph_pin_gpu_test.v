// Scope: GPU FFI test for refcounted per-stream CUDA Graph pinning, runner 1:1 pairing, and exact-size memfd host pinning.
// Targets: stream_graph_pin_begin, stream_graph_pin_end, GraphBucketRunner capture/evict/destroy, malloc_host_pinned, free_host_pinned.
// Invariants: fail-closed CUDA check, refcount keeps pins until final unpin, underflow returns
//   non-zero error, overlapping captured graphs stay valid across partial eviction with 0 leaked pins,
//   small (<64 MiB) pinned allocs use cudaHostAlloc while >=64 MiB Linux allocs use exact-size memfd+cudaHostRegister
//   with full H2D/D2H round-trip parity, canary preservation, and zero leaked registry entries.
module cuda

import sys

fn test_graph_pin_refcount_ffi_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for ffi_graph_pin_gpu_test.v'
	s := stream_create_non_blocking()
	assert s != unsafe { nil }
	defer {
		stream_destroy(s)
	}

	// 1. Direct C ABI refcount bracket + underflow guard.
	assert stream_graph_pin_begin(s) == 0
	assert stream_graph_pin_begin(s) == 0
	assert stream_graph_pin_end(s) == 0
	assert stream_graph_pin_end(s) == 0
	assert stream_graph_pin_end(s) != 0

	// 2. Overlapping GraphBucketRunner captures on the same stream stay 1:1 paired.
	mut runner := new_graph_bucket_runner([1, 2], 4)
	defer {
		runner.destroy()
	}
	k1 := GraphBucketKey{
		bucket_rows:   1
		max_seq_pages: 4
	}
	k2 := GraphBucketKey{
		bucket_rows:   2
		max_seq_pages: 4
	}
	d_buf := malloc_device(16) or { panic('malloc_device failed: ${err}') }
	defer {
		free_device(d_buf)
	}
	runner.begin_capture(k1, s) or { panic('begin_capture k1 failed: ${err}') }
	assert memset_async(d_buf, 0x11, 16, s) == 0
	runner.end_capture_and_instantiate(k1, s) or { panic('end_capture k1 failed: ${err}') }

	runner.begin_capture(k2, s) or { panic('begin_capture k2 failed: ${err}') }
	assert memset_async(d_buf, 0x22, 16, s) == 0
	runner.end_capture_and_instantiate(k2, s) or { panic('end_capture k2 failed: ${err}') }

	// Evict k1 while k2 remains live; launching k2 must write 0x22 cleanly.
	assert runner.evict_other_graphs(k2) == 1
	assert memset_async(d_buf, 0x00, 16, s) == 0
	mut e2 := runner.get_or_alloc(k2) or { panic('get_or_alloc k2 failed: ${err}') }
	sp := StreamPair{
		compute: s
	}
	assert runner.launch_entry(mut e2, k2, 1, 1, &sp) or { panic('launch k2 failed: ${err}') }
	assert e2.last_launch_stream == s
	mut host := []u8{len: 16}
	assert memcpy_async(host.data, d_buf, 16, cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	for b in host {
		assert b == u8(0x22)
	}

	// invalidate_captured must clear last_launch_stream on torn-down entries.
	runner.invalidate_captured()
	e2_inv := runner.entries[k2.str_key()] or { panic('k2 entry missing after invalidate') }
	assert e2_inv.last_launch_stream == unsafe { nil }

	// Re-capture k2 so runner.destroy() verifies pin release + last_launch_stream cleanup.
	runner.begin_capture(k2, s) or { panic('recapture k2 failed: ${err}') }
	assert memset_async(d_buf, 0x33, 16, s) == 0
	runner.end_capture_and_instantiate(k2, s) or { panic('end recapture k2 failed: ${err}') }
	runner.destroy()
	assert stream_graph_pin_end(s) != 0
}

fn test_malloc_host_pinned_small_and_memfd_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for ffi_graph_pin_gpu_test.v'
	mut reg := unsafe { g_host_pinned_reg }
	reg.mu.lock()
	base_entries := reg.entries.len
	reg.mu.unlock()

	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	// 1. Small (< 64 MiB) allocation uses cudaHostAlloc (is_memfd_reg == false).
	small_bytes := u64(4096)
	canary_bytes := u64(64)
	mut small_ptr := malloc_host_pinned(small_bytes) or {
		panic('malloc_host_pinned(small) failed: ${err}')
	}
	defer {
		if small_ptr != unsafe { nil } {
			free_host_pinned(small_ptr)
		}
	}
	assert small_ptr != unsafe { nil }
	reg.mu.lock()
	small_entry := reg.entries[u64(small_ptr)] or {
		reg.mu.unlock()
		panic('small_ptr missing from g_host_pinned_reg')
	}
	reg.mu.unlock()
	assert small_entry.ptr == small_ptr
	assert small_entry.bytes == small_bytes
	assert !small_entry.is_memfd_reg

	mut d_small := malloc_device(small_bytes + canary_bytes) or {
		panic('malloc_device(small) failed: ${err}')
	}
	defer {
		if d_small != unsafe { nil } {
			free_device(d_small)
		}
	}
	assert memset_async(d_small, 0xa5, small_bytes + canary_bytes, stream) == 0
	unsafe {
		mut sbuf := &u8(small_ptr)
		for i in 0 .. int(small_bytes) {
			sbuf[i] = u8(((i * 37) + 19) & 0xff)
		}
	}
	assert memcpy_async(d_small, small_ptr, small_bytes, cuda_memcpy_host_to_device, stream) == 0
	assert stream_synchronize(stream) == 0
	unsafe {
		sys.c_memset(small_ptr, 0, small_bytes)
	}
	assert memcpy_async(small_ptr, d_small, small_bytes, cuda_memcpy_device_to_host, stream) == 0
	mut small_canary := []u8{len: int(canary_bytes)}
	assert memcpy_async(small_canary.data, unsafe { voidptr(u64(d_small) + small_bytes) },
		canary_bytes, cuda_memcpy_device_to_host, stream) == 0
	assert stream_synchronize(stream) == 0
	unsafe {
		sbuf := &u8(small_ptr)
		for i in 0 .. int(small_bytes) {
			assert sbuf[i] == u8(((i * 37) + 19) & 0xff)
		}
	}
	for b in small_canary {
		assert b == u8(0xa5)
	}
	free_device(d_small)
	d_small = unsafe { nil }
	small_key := u64(small_ptr)
	free_host_pinned(small_ptr)
	small_ptr = unsafe { nil }
	reg.mu.lock()
	assert small_key !in reg.entries
	assert reg.entries.len == base_entries
	reg.mu.unlock()

	// 2. Large exact-size (64 MiB) allocation on Linux uses memfd_create + mmap + cudaHostRegister.
	big_bytes := host_pinned_memfd_threshold
	mut big_ptr := malloc_host_pinned(big_bytes) or {
		panic('malloc_host_pinned(64 MiB) failed: ${err}')
	}
	defer {
		if big_ptr != unsafe { nil } {
			free_host_pinned(big_ptr)
		}
	}
	assert big_ptr != unsafe { nil }
	reg.mu.lock()
	big_entry := reg.entries[u64(big_ptr)] or {
		reg.mu.unlock()
		panic('big_ptr missing from g_host_pinned_reg')
	}
	reg.mu.unlock()
	assert big_entry.ptr == big_ptr
	assert big_entry.bytes == big_bytes
	$if linux {
		assert big_entry.is_memfd_reg, 'expected 64 MiB allocation on Linux to use memfd+cudaHostRegister'
		assert u64(big_ptr) % u64(4096) == 0
	}

	mut d_big := malloc_device(big_bytes + canary_bytes) or {
		panic('malloc_device(64 MiB) failed: ${err}')
	}
	defer {
		if d_big != unsafe { nil } {
			free_device(d_big)
		}
	}
	assert memset_async(d_big, 0xa5, big_bytes + canary_bytes, stream) == 0
	probe_offs := [u64(0), big_bytes / 2, big_bytes - 4096]
	probe_len := 4096
	unsafe {
		mut bbuf := &u8(big_ptr)
		for off in probe_offs {
			for i in 0 .. probe_len {
				bbuf[int(off) + i] = u8(((int(off >> 12) + i * 13) + 7) & 0xff)
			}
		}
		for mb := u64(0); mb < big_bytes; mb += u64(1024 * 1024) {
			bbuf[int(mb) + 5000] = u8(((mb >> 20) * 3 + 0x41) & 0xff)
		}
	}
	assert memcpy_async(d_big, big_ptr, big_bytes, cuda_memcpy_host_to_device, stream) == 0
	assert stream_synchronize(stream) == 0
	unsafe {
		for off in probe_offs {
			sys.c_memset(voidptr(u64(big_ptr) + off), 0, u64(probe_len))
		}
		mut bbuf := &u8(big_ptr)
		for mb := u64(0); mb < big_bytes; mb += u64(1024 * 1024) {
			bbuf[int(mb) + 5000] = 0
		}
	}
	assert memcpy_async(big_ptr, d_big, big_bytes, cuda_memcpy_device_to_host, stream) == 0
	mut big_canary := []u8{len: int(canary_bytes)}
	assert memcpy_async(big_canary.data, unsafe { voidptr(u64(d_big) + big_bytes) }, canary_bytes,
		cuda_memcpy_device_to_host, stream) == 0
	assert stream_synchronize(stream) == 0
	unsafe {
		bbuf := &u8(big_ptr)
		for off in probe_offs {
			for i in 0 .. probe_len {
				assert bbuf[int(off) + i] == u8(((int(off >> 12) + i * 13) + 7) & 0xff)
			}
		}
		for mb := u64(0); mb < big_bytes; mb += u64(1024 * 1024) {
			assert bbuf[int(mb) + 5000] == u8(((mb >> 20) * 3 + 0x41) & 0xff)
		}
	}
	for b in big_canary {
		assert b == u8(0xa5)
	}
	free_device(d_big)
	d_big = unsafe { nil }
	big_key := u64(big_ptr)
	free_host_pinned(big_ptr)
	big_ptr = unsafe { nil }
	reg.mu.lock()
	assert big_key !in reg.entries
	assert reg.entries.len == base_entries
	reg.mu.unlock()

	// 3. Non-page-multiple large allocation rounds up to OS page boundary only (not power-of-2).
	$if linux {
		pg := sys.page_size()
		page_sz := if pg > 0 { u64(pg) } else { u64(4096) }
		tail_len := u64(123)
		odd_bytes := host_pinned_memfd_threshold + tail_len
		expected_map := host_pinned_memfd_threshold + page_sz
		mut odd_ptr := malloc_host_pinned(odd_bytes) or {
			panic('malloc_host_pinned(64 MiB + 123) failed: ${err}')
		}
		defer {
			if odd_ptr != unsafe { nil } {
				free_host_pinned(odd_ptr)
			}
		}
		reg.mu.lock()
		odd_entry := reg.entries[u64(odd_ptr)] or {
			reg.mu.unlock()
			panic('odd_ptr missing from g_host_pinned_reg')
		}
		reg.mu.unlock()
		assert odd_entry.is_memfd_reg
		assert odd_entry.bytes == expected_map

		// Exercise H2D/D2H DMA across the trailing 123-byte tail beyond 64 MiB.
		mut d_odd := malloc_device(tail_len + canary_bytes) or {
			panic('malloc_device(odd tail) failed: ${err}')
		}
		defer {
			if d_odd != unsafe { nil } {
				free_device(d_odd)
			}
		}
		odd_tail_ptr := unsafe { voidptr(u64(odd_ptr) + host_pinned_memfd_threshold) }
		assert memset_async(d_odd, 0xa5, tail_len + canary_bytes, stream) == 0
		unsafe {
			mut tbuf := &u8(odd_tail_ptr)
			for i in 0 .. int(tail_len) {
				tbuf[i] = u8((i * 29 + 0x53) & 0xff)
			}
		}
		assert memcpy_async(d_odd, odd_tail_ptr, tail_len, cuda_memcpy_host_to_device, stream) == 0
		assert stream_synchronize(stream) == 0
		unsafe {
			sys.c_memset(odd_tail_ptr, 0, tail_len)
		}
		assert memcpy_async(odd_tail_ptr, d_odd, tail_len, cuda_memcpy_device_to_host, stream) == 0
		mut odd_canary := []u8{len: int(canary_bytes)}
		assert memcpy_async(odd_canary.data, unsafe { voidptr(u64(d_odd) + tail_len) },
			canary_bytes, cuda_memcpy_device_to_host, stream) == 0
		assert stream_synchronize(stream) == 0
		unsafe {
			tbuf := &u8(odd_tail_ptr)
			for i in 0 .. int(tail_len) {
				assert tbuf[i] == u8((i * 29 + 0x53) & 0xff)
			}
		}
		for b in odd_canary {
			assert b == u8(0xa5)
		}
		free_device(d_odd)
		d_odd = unsafe { nil }
		odd_key := u64(odd_ptr)
		free_host_pinned(odd_ptr)
		odd_ptr = unsafe { nil }
		reg.mu.lock()
		assert odd_key !in reg.entries
		assert reg.entries.len == base_entries
		reg.mu.unlock()
	}

	// 4. Verify page_align_host_pinned_bytes boundary handling and exact overflow boundary.
	pg := sys.page_size()
	page_sz := if pg > 0 { u64(pg) } else { u64(4096) }
	assert (page_align_host_pinned_bytes(0) or { panic(err) }) == 0
	assert (page_align_host_pinned_bytes(page_sz) or { panic(err) }) == page_sz
	assert (page_align_host_pinned_bytes(page_sz + 1) or { panic(err) }) == page_sz * 2
	max_aligned := max_u64 - page_sz + 1
	assert (page_align_host_pinned_bytes(max_aligned) or { panic(err) }) == max_aligned
	if _ := page_align_host_pinned_bytes(max_aligned + 1) {
		assert false, 'expected overflow error for max_u64 - page_sz + 2'
	}
	if _ := page_align_host_pinned_bytes(max_u64) {
		assert false, 'expected overflow error for max_u64'
	}
}
