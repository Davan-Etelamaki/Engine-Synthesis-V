// Scope: Real `-d cuda` GPU proof for `--verify-kernels` CLI runner (`run_kernel_selftest`).
// Targets: run_kernel_selftest, all 8 WP-10b CUDA exports, model.{gdn_optimistic_b2_cpu, gdn_parareal_step_cpu}.
// Invariants: fail-closed CUDA check, 8/8 PASS with finite error bounds, sabotage threshold flip detected.
// Roofline: live device launch wall latency reported per kernel via KernelSelftestEntry.latency_ms.
module integration

import cuda
import model.qwen4.infra
import math

fn test_run_kernel_selftest_all_eight_and_sabotage_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	rep := infra.run_kernel_selftest() or {
		assert false, 'run_kernel_selftest failed: ${err}'
		return
	}
	assert rep.passed == 8 && rep.failed == 0 && rep.entries.len == 8
	for e in rep.entries {
		assert e.passed, 'kernel selftest entry failed: ${e.name} (${e.detail})'
		assert !math.is_nan(e.max_abs) && !math.is_inf(e.max_abs, 0)
		assert !math.is_nan(e.rel_l2) && !math.is_inf(e.rel_l2, 0)
		assert e.latency_ms >= 0.0
	}

	// Sabotage negative control: lowering wavefront coh_tau to 0.45 must flip block 2 from 0 -> 1.
	s := cuda.stream_create_non_blocking()
	assert s != unsafe { nil }
	defer {
		cuda.stream_destroy(s)
	}
	h_seed := [f32(1.0), 0.0, 0.0, 0.0]
	h_keys := [f32(0.5), 0.866, 0.0, 0.0]
	d_seed := cuda.malloc_device(16) or { panic(err) }
	d_keys := cuda.malloc_device(16) or { panic(err) }
	d_mask := cuda.malloc_device(4) or { panic(err) }
	defer {
		cuda.free_device(d_seed)
		cuda.free_device(d_keys)
		cuda.free_device(d_mask)
	}
	assert cuda.memcpy_sync(d_seed, h_seed.data, 16, cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(d_keys, h_keys.data, 16, cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.kv_wavefront_mask_f32(unsafe { &f32(d_seed) }, unsafe { &f32(d_keys) },
		unsafe { &u8(d_mask) }, 1, 4, f32(0.65), s) == cuda.es_ok
	assert cuda.stream_synchronize(s) == 0
	mut m_hi := u8(9)
	assert cuda.memcpy_sync(&m_hi, d_mask, 1, cuda.cuda_memcpy_device_to_host) == 0
	assert m_hi == 0
	assert cuda.kv_wavefront_mask_f32(unsafe { &f32(d_seed) }, unsafe { &f32(d_keys) },
		unsafe { &u8(d_mask) }, 1, 4, f32(0.45), s) == cuda.es_ok
	assert cuda.stream_synchronize(s) == 0
	mut m_lo := u8(9)
	assert cuda.memcpy_sync(&m_lo, d_mask, 1, cuda.cuda_memcpy_device_to_host) == 0
	assert m_lo == 1
}
