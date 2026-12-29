// Scope: GPU CUDA teardown diagnostics and live stream workspace/handle checks.
// Targets: release_diffusion_stream, diffusion_stream_teardown_is_clean, es_diff_live_workspace_bytes.
// Invariants: CUDA device present; fresh and released streams report 0 residual bytes and handles.
module gpu_pipeline

import cuda

fn test_release_diffusion_stream_and_live_diagnostics_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	// Teardown predicate is fail-closed on both residual byte and handle counts.
	assert diffusion_stream_teardown_is_clean(0, 0)
	assert !diffusion_stream_teardown_is_clean(1, 0)
	assert !diffusion_stream_teardown_is_clean(0, 1)
	assert !diffusion_stream_teardown_is_clean(33554432, 1)
	assert !diffusion_stream_teardown_is_clean(u64(1) << 32, 0)

	// nil stream is a no-op; diagnostics must be callable and report zero when idle.
	release_diffusion_stream(unsafe { nil })
	assert cuda.es_diff_live_workspace_bytes(unsafe { nil }) == 0
	assert cuda.es_diff_live_lt_handle_count(unsafe { nil }) == 0

	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }
	// Fresh stream owns no diffusion workspaces/handles yet.
	assert cuda.es_diff_live_workspace_bytes(stream) == 0
	assert cuda.es_diff_live_lt_handle_count(stream) == 0

	// Trigger a real cuBLASLt linear op on stream so teardown is proven to free live state.
	rows, in_dim, out_dim := 16, 64, 64
	d_x := cuda.malloc_device(u64(rows * in_dim * 2)) or { panic(err) }
	d_w := cuda.malloc_device(u64(out_dim * in_dim * 2)) or { panic(err) }
	d_out := cuda.malloc_device(u64(rows * out_dim * 2)) or { panic(err) }
	defer {
		cuda.free_device(d_x)
		cuda.free_device(d_w)
		cuda.free_device(d_out)
	}
	assert cuda.memset_async(d_x, 0, u64(rows * in_dim * 2), stream) == 0
	assert cuda.memset_async(d_w, 0, u64(out_dim * in_dim * 2), stream) == 0
	assert cuda.diff_linear_bf16(d_x, d_w, unsafe { nil }, d_out, rows, in_dim, out_dim, stream) == 0
	assert cuda.stream_synchronize(stream) == 0
	ws_live := cuda.es_diff_live_workspace_bytes(stream)
	handles_live := cuda.es_diff_live_lt_handle_count(stream)
	assert ws_live > 0 || handles_live > 0, 'expected live workspace or cuBLASLt handle after diff_linear_bf16 (ws=${ws_live}, handles=${handles_live})'

	release_diffusion_stream(stream)
	// Production teardown reporting clean means zero residual ownership.
	ws := cuda.es_diff_live_workspace_bytes(stream)
	handles := cuda.es_diff_live_lt_handle_count(stream)
	assert diffusion_stream_teardown_is_clean(ws, handles)
	assert ws == 0
	assert handles == 0
}
