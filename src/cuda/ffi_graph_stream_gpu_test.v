// Scope: CUDA runtime graph upload, event wait, and PDL flag toggle FFI wrappers.
// Targets: stream_wait_event, set_pdl_enabled, graph_upload.
// Invariants: nil handles return 0 without faulting; under CUDA, real stream/event/graph calls succeed with rc==0.
// Roofline: control-plane runtime calls (O(1) driver launch overhead).
module cuda

fn test_stream_wait_event_and_nil_guards() {
	// Nil event fast-path must succeed on both host and CUDA builds.
	assert stream_wait_event(unsafe { nil }, unsafe { nil }) == 0
	assert graph_upload(unsafe { nil }, unsafe { nil }) == 0

	$if cuda ? {
		if is_cuda_enabled() {
			s1 := stream_create_non_blocking()
			s2 := stream_create_non_blocking()
			ev := event_create()
			assert s1 != unsafe { nil }
			assert s2 != unsafe { nil }
			assert ev != unsafe { nil }
			assert event_record(ev, s1) == 0
			assert stream_wait_event(s2, ev) == 0
			assert stream_synchronize(s2) == 0
			assert device_synchronize() == 0
			event_destroy(ev)
			stream_destroy(s2)
			stream_destroy(s1)
		}
	}
}

fn test_set_pdl_enabled_toggle() {
	set_pdl_enabled(0)
	set_pdl_enabled(1)
	set_pdl_enabled(0)
}

fn test_graph_upload_capture_pair() {
	assert graph_upload(unsafe { nil }, unsafe { nil }) == 0
	$if cuda ? {
		if is_cuda_enabled() {
			s := stream_create_non_blocking()
			assert s != unsafe { nil }
			assert stream_begin_capture(s) == 0
			mut gr := Graph(unsafe { nil })
			mut ex := GraphExec(unsafe { nil })
			rc_end := stream_end_capture_and_instantiate(s, &gr, &ex)
			if rc_end == 0 && ex != unsafe { nil } {
				assert graph_upload(ex, s) == 0
				assert stream_synchronize(s) == 0
				graph_destroy_pair(gr, ex)
			} else {
				// Empty graphs may be rejected by some driver versions; ensure clean error code.
				assert rc_end != 0
			}
			stream_destroy(s)
		}
	}
}
