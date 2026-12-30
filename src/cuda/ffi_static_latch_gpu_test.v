// Scope: GPU steady-state post-warmup growth latch for GraphBucketRunner capture,
// launch, eviction, non-zero D2H readback, and stream_graph_pin refcount cleanup.
// Targets: GraphBucketRunner.begin_capture, end_capture_and_instantiate, launch_entry, destroy,
// stream_graph_pin_end.
// Invariants: fail-closed CUDA check, entries/sightings stay bounded under churn, zero leaked pins.
module cuda

fn test_static_latch_cuda_graph_cycle_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for ffi_static_latch_gpu_test.v'
	s := stream_create_non_blocking()
	assert s != unsafe { nil }
	defer {
		stream_destroy(s)
	}
	d_buf := malloc_device(64) or { panic('malloc_device failed: ${err}') }
	defer {
		free_device(d_buf)
	}
	mut runner := new_graph_bucket_runner([1, 2], 4)
	runner.max_cached_graphs = 4
	runner.tier_ways = 2
	// Idempotent safety cleanup if an assertion fails before explicit destroy below.
	defer {
		runner.destroy()
	}

	// Warmup capture/launch/D2H cycle before steady-state loop.
	wk := GraphBucketKey{
		bucket_rows:   1
		max_seq_pages: 4
		rows:          1
		bsz:           1
		slot_id:       1
	}
	runner.begin_capture(wk, s) or { panic(err) }
	assert memset_async(d_buf, 0x11, 64, s) == 0
	runner.end_capture_and_instantiate(wk, s) or { panic(err) }
	sp := StreamPair{
		compute: s
	}
	mut we := runner.get_or_alloc(wk) or { panic(err) }
	assert runner.launch_entry(mut we, wk, 1, 1, &sp) or { panic(err) }
	assert stream_synchronize(s) == 0

	// 32 steady-state capture/launch/verify/evict cycles with non-zero D2H readback.
	mut host := []u8{len: 64}
	for i := 0; i < 32; i++ {
		rows := if (i & 1) == 0 { 1 } else { 2 }
		k := GraphBucketKey{
			bucket_rows:   rows
			max_seq_pages: 4
			rows:          rows
			bsz:           1
			slot_id:       10 + i
		}
		pat := u8(0x21 + (i % 97))
		runner.begin_capture(k, s) or { panic(err) }
		assert memset_async(d_buf, int(pat), 64, s) == 0
		runner.end_capture_and_instantiate(k, s) or { panic(err) }
		mut e := runner.get_or_alloc(k) or { panic(err) }
		assert memset_async(d_buf, 0x00, 64, s) == 0
		assert runner.launch_entry(mut e, k, k.bucket_rows, 1, &sp) or { panic(err) }
		assert memcpy_async(host.data, d_buf, 64, cuda_memcpy_device_to_host, s) == 0
		assert stream_synchronize(s) == 0
		for b in host {
			assert b == pat
		}
		assert runner.entries.len <= runner.max_cached_graphs
		assert runner.sightings.len <= graph_runner_max_sightings
	}

	// Explicit destroy releases all graphs, device descriptors, and stream pins;
	// defer above exercises idempotent second destroy.
	runner.destroy()
	assert runner.entries.len == 0
	assert runner.sightings.len == 0
	assert runner.graph_guard_captured_keys.len == 0
	assert stream_graph_pin_end(s) != 0
}
