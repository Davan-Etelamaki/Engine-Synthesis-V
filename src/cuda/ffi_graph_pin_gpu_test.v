// Scope: GPU FFI test for refcounted per-stream CUDA Graph pinning and runner 1:1 pairing.
// Targets: stream_graph_pin_begin, stream_graph_pin_end, GraphBucketRunner capture/evict/destroy.
// Invariants: fail-closed CUDA check, refcount keeps pins until final unpin, underflow returns
//   non-zero error, overlapping captured graphs stay valid across partial eviction with 0 leaked pins.
module cuda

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
