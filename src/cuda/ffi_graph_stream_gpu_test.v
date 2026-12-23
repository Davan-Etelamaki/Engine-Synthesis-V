// Scope: CUDA runtime graph upload, event wait, and PDL flag toggle FFI wrappers.
// Targets: stream_wait_event, set_pdl_enabled, graph_upload, graph_launch, sealkv_prewarm_scratch,
//          device_multi_processor_count, device_default_mem_pool.
// Invariants: nil handles return 0 without faulting; under CUDA, real stream/event/graph calls
//             succeed with rc==0 and captured graph nodes produce verified D2H output; PDL toggling
//             preserves kernel numerical results; device queries fail closed on invalid devices.
// Roofline: control-plane runtime calls (O(1) driver launch overhead).
module cuda

import math

fn gs_finite(x f32) bool {
	u := math.f32_bits(x)
	return (u & 0x7f800000) != 0x7f800000
}

fn test_stream_wait_event_and_nil_guards() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'

	// Nil handles must take the documented no-op fast path without faulting.
	assert stream_wait_event(unsafe { nil }, unsafe { nil }) == 0
	assert graph_upload(unsafe { nil }, unsafe { nil }) == 0
	assert graph_launch(GraphExec(unsafe { nil }), unsafe { nil }) == 0
	// A nil event is a no-op, but a real stream with nil event must still return 0.
	s0 := stream_create_non_blocking()
	assert s0 != unsafe { nil }
	assert stream_wait_event(s0, unsafe { nil }) == 0
	stream_destroy(s0)

	s1 := stream_create_non_blocking()
	s2 := stream_create_non_blocking()
	ev := event_create()
	assert s1 != unsafe { nil }
	assert s2 != unsafe { nil }
	assert ev != unsafe { nil }
	defer {
		event_destroy(ev)
		stream_destroy(s2)
		stream_destroy(s1)
	}
	assert sealkv_prewarm_scratch(s1) == 0

	// Real cross-stream ordering proof: work enqueued on s1, event recorded on s1,
	// s2 waits on the event, then s2 reads the result back. If ordering were broken
	// the D2H readback would observe the poisoned pre-memset contents.
	d_buf := malloc_device(128) or { panic(err) }
	defer {
		free_device(d_buf)
	}
	mut h_in := []u8{len: 128}
	mut h_out := []u8{len: 128}
	for i in 0 .. 128 {
		h_in[i] = u8((i * 11 + 5) & 0xff)
		h_out[i] = 0xcc
	}
	assert memset_async(d_buf, 0xa5, 128, s2) == 0
	assert stream_synchronize(s2) == 0
	assert memcpy_async(d_buf, h_in.data, 128, cuda_memcpy_host_to_device, s1) == 0
	assert event_record(ev, s1) == 0
	assert stream_wait_event(s2, ev) == 0
	assert memcpy_async(h_out.data, d_buf, 128, cuda_memcpy_device_to_host, s2) == 0
	assert stream_synchronize(s2) == 0
	assert device_synchronize() == 0
	for i in 0 .. 128 {
		assert h_out[i] == h_in[i], 'stream_wait_event ordering failed at ${i}: got=${h_out[i]} want=${h_in[i]}'
	}
}

fn test_set_pdl_enabled_toggle() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	s := stream_create_non_blocking()
	assert s != unsafe { nil }
	defer {
		stream_destroy(s)
	}
	assert sealkv_prewarm_scratch(s) == 0

	// apply_logit_bias_f32 adds delta to listed token logits and must leave all
	// other logits untouched, regardless of whether PDL launches are enabled.
	vocab := 8
	mut h_ids := [i32(1), 4, 6]
	mut h_deltas := [f32(1.5), -2.25, 0.75]
	mut base := []f32{len: vocab}
	for i in 0 .. vocab {
		base[i] = f32(i) * 0.5 - 1.0
	}
	d_logits := malloc_device(u64(vocab * 4)) or { panic(err) }
	d_ids := malloc_device(u64(h_ids.len * 4)) or { panic(err) }
	d_deltas := malloc_device(u64(h_deltas.len * 4)) or { panic(err) }
	defer {
		free_device(d_logits)
		free_device(d_ids)
		free_device(d_deltas)
	}
	assert memcpy_sync(d_ids, h_ids.data, u64(h_ids.len * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_deltas, h_deltas.data, u64(h_deltas.len * 4), cuda_memcpy_host_to_device) == 0

	for mode in [1, 0, 1, 0] {
		set_pdl_enabled(mode)
		assert memcpy_sync(d_logits, base.data, u64(vocab * 4), cuda_memcpy_host_to_device) == 0
		assert apply_logit_bias_f32(unsafe { &f32(d_logits) }, unsafe { &i32(d_ids) }, unsafe { &f32(d_deltas) },
			h_ids.len, vocab, s) == es_ok
		assert stream_synchronize(s) == 0
		mut h_out := []f32{len: vocab}
		assert memcpy_sync(h_out.data, d_logits, u64(vocab * 4), cuda_memcpy_device_to_host) == 0
		for i in 0 .. vocab {
			mut want := base[i]
			for k in 0 .. h_ids.len {
				if int(h_ids[k]) == i {
					want += h_deltas[k]
				}
			}
			assert gs_finite(h_out[i]), 'non-finite output with pdl mode ${mode}'
			diff := math.abs(h_out[i] - want)
			assert diff < 1e-5, 'pdl mode ${mode} logit ${i}: got=${h_out[i]} want=${want} diff=${diff}'
		}
	}
	// Restore the default-on PDL state after the toggle test.
	set_pdl_enabled(1)
	assert stream_synchronize(s) == 0
}

fn test_graph_upload_capture_pair() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	assert graph_upload(unsafe { nil }, unsafe { nil }) == 0
	assert graph_launch(GraphExec(unsafe { nil }), unsafe { nil }) == 0

	s := stream_create_non_blocking()
	assert s != unsafe { nil }
	defer {
		stream_destroy(s)
	}
	n := 512
	d_buf := malloc_device(u64(n)) or { panic(err) }
	defer {
		free_device(d_buf)
	}
	mut h_out := []u8{len: n}

	// Non-empty graph: capture a real memset node, then instantiate/upload it.
	assert stream_synchronize(s) == 0
	assert stream_begin_capture(s) == 0
	assert memset_async(d_buf, 0x3c, u64(n), s) == 0
	mut gr := Graph(unsafe { nil })
	mut ex := GraphExec(unsafe { nil })
	mut rc_end := stream_end_capture_and_instantiate(s, &gr, &ex)
	assert rc_end == 0, 'stream_end_capture_and_instantiate failed: rc=${rc_end}'
	assert gr != unsafe { nil }, 'captured graph handle is nil'
	assert ex != unsafe { nil }, 'instantiated graph exec handle is nil'
	defer {
		graph_destroy_pair(gr, ex)
	}
	assert graph_upload(ex, s) == 0, 'graph_upload failed'
	assert stream_synchronize(s) == 0
	assert graph_launch(ex, s) == 0, 'first graph_launch failed'
	assert stream_synchronize(s) == 0
	for i in 0 .. n {
		h_out[i] = 0
	}
	assert memcpy_sync(h_out.data, d_buf, u64(n), cuda_memcpy_device_to_host) == 0
	for i in 0 .. n {
		assert h_out[i] == 0x3c, 'graph replay output mismatch at ${i}: got=${h_out[i]}'
	}
	// Poison the buffer, replay the captured graph, and prove it re-applies the node.
	mut h_poison := []u8{len: n, init: 0xf0}
	assert memcpy_sync(d_buf, h_poison.data, u64(n), cuda_memcpy_host_to_device) == 0
	assert graph_launch(ex, s) == 0, 'second graph_launch failed'
	assert stream_synchronize(s) == 0
	assert memcpy_sync(h_out.data, d_buf, u64(n), cuda_memcpy_device_to_host) == 0
	for i in 0 .. n {
		assert h_out[i] == 0x3c, 'graph replay failed to overwrite poison at ${i}: got=${h_out[i]}'
	}
}

fn test_device_query_fail_closed_and_pool_lifecycle() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	ndev := device_count()
	assert ndev >= 1

	// device_multi_processor_count: positive, stable, and fail-closed on bad device ids.
	sm0 := device_multi_processor_count(0) or { panic('device_multi_processor_count(0): ${err}') }
	assert sm0 > 0, 'SM count must be positive, got ${sm0}'
	assert sm0 <= 1024, 'implausible SM count ${sm0}'
	sm0_again := device_multi_processor_count(0) or { panic('device_multi_processor_count(0) repeat: ${err}') }
	assert sm0_again == sm0, 'SM count changed between calls: ${sm0} vs ${sm0_again}'
	mut sm_neg_err := false
	_ = device_multi_processor_count(-1) or {
		sm_neg_err = true
		0
	}
	assert sm_neg_err, 'device_multi_processor_count(-1) must fail closed'
	mut sm_oob_err := false
	_ = device_multi_processor_count(ndev + 64) or {
		sm_oob_err = true
		0
	}
	assert sm_oob_err, 'device_multi_processor_count(out-of-range) must fail closed'

	// device_default_mem_pool: non-nil handle, stable across calls, fail-closed for bad ids.
	pool0 := device_default_mem_pool(0) or { panic('device_default_mem_pool(0): ${err}') }
	assert pool0 != unsafe { nil }, 'device_default_mem_pool returned nil across FFI boundary'
	pool0_again := device_default_mem_pool(0) or { panic('device_default_mem_pool(0) repeat: ${err}') }
	assert pool0_again == pool0, 'default mem pool handle must be stable for the same device'
	mut pool_neg_err := false
	_ = device_default_mem_pool(-1) or {
		pool_neg_err = true
		MemPool(unsafe { nil })
	}
	assert pool_neg_err, 'device_default_mem_pool(-1) must fail closed'
	mut pool_oob_err := false
	_ = device_default_mem_pool(ndev + 64) or {
		pool_oob_err = true
		MemPool(unsafe { nil })
	}
	assert pool_oob_err, 'device_default_mem_pool(out-of-range) must fail closed'

	// Behavioral use of both query results: launch a kernel whose grid is derived from
	// the SM count (n=sm0 bias entries) and verify the exact atomic sum via D2H.
	rows := sm0
	vocab := 4
	mut h_logits := []f32{len: vocab}
	for i in 0 .. vocab {
		h_logits[i] = f32(i) * 0.25
	}
	mut h_ids := []i32{len: rows, init: 1}
	mut h_deltas := []f32{len: rows, init: 0.125}
	d_logits := malloc_device(u64(vocab * 4)) or { panic(err) }
	d_ids := malloc_device(u64(rows * 4)) or { panic(err) }
	d_deltas := malloc_device(u64(rows * 4)) or { panic(err) }
	defer {
		free_device(d_logits)
		free_device(d_ids)
		free_device(d_deltas)
	}
	assert memcpy_sync(d_logits, h_logits.data, u64(vocab * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ids, h_ids.data, u64(rows * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_deltas, h_deltas.data, u64(rows * 4), cuda_memcpy_host_to_device) == 0
	s := stream_create_non_blocking()
	assert s != unsafe { nil }
	defer {
		stream_destroy(s)
	}
	assert apply_logit_bias_f32(unsafe { &f32(d_logits) }, unsafe { &i32(d_ids) }, unsafe { &f32(d_deltas) },
		rows, vocab, s) == es_ok
	assert stream_synchronize(s) == 0
	mut h_out := []f32{len: vocab}
	assert memcpy_sync(h_out.data, d_logits, u64(vocab * 4), cuda_memcpy_device_to_host) == 0
	for c in 0 .. vocab {
		want := h_logits[c] + if c == 1 { f32(rows) * f32(0.125) } else { f32(0.0) }
		got := h_out[c]
		assert math.abs(got - want) < 1e-4, 'col ${c}: got=${got} want=${want}'
	}
}
