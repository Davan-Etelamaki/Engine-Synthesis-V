// Scope: Real CUDA lifecycle test for MTP step_graph destroy and pin-refcount release.
// Targets: destroy_mtp_step_graph.
// Invariants: fail-closed CUDA check, capturing into MtpHeadDesc and calling
//   destroy_mtp_step_graph clears graph/exec/captured/pin fields and releases
//   the stream pin refcount exactly once (double-destroy no-op, extra unpin underflows).
module runtime

import cuda
import model.qwen4.infra

fn test_destroy_mtp_step_graph_pin_lifecycle_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for qwen4_mtp_graph_pin_gpu_test.v'
	s := cuda.stream_create_non_blocking()
	assert s != unsafe { nil }
	defer {
		cuda.stream_destroy(s)
	}
	d_buf := cuda.malloc_device(16) or { panic('malloc_device failed: ${err}') }
	defer {
		cuda.free_device(d_buf)
	}

	assert cuda.stream_graph_pin_begin(s) == 0
	assert cuda.stream_begin_capture(s) == 0
	assert cuda.memset_async(d_buf, 0x33, 16, s) == 0
	mut gr := cuda.Graph(unsafe { nil })
	mut ex := cuda.GraphExec(unsafe { nil })
	assert cuda.stream_end_capture_and_instantiate(s, &gr, &ex) == 0
	assert gr != unsafe { nil } && ex != unsafe { nil }

	mut head := infra.MtpHeadDesc{
		step_graph:            gr
		step_exec:             ex
		step_graph_captured:   true
		step_graph_pin_held:   true
		step_graph_pin_stream: s
	}
	destroy_mtp_step_graph(mut head)
	assert head.step_graph == unsafe { nil }
	assert head.step_exec == unsafe { nil }
	assert !head.step_graph_captured
	assert !head.step_graph_pin_held
	assert head.step_graph_pin_stream == unsafe { nil }

	// Calling a second time must be a safe no-op (no double-unpin), and extra unpin must underflow.
	destroy_mtp_step_graph(mut head)
	assert cuda.stream_graph_pin_end(s) != 0
}
