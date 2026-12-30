// Scope: L1 sys NVML desktop gate, SHM telemetry, profiler config, adaptive ECU thresholds, heat/entropy, and coverage watchdog.
// Targets: nvml_allowed, NvmlProbeConfig, NvmlProbe, RuntimeDirConfig, ProfilerConfig, write_shm_telemetry, read_shm_telemetry,
//          shm_telemetry_dir, parse_power_mode, AdaptiveEcu, new_expert_heat_tracker, KernelCoverageWatchdog.
// Invariants: NVML disabled cleanly by config, atomic SHM telemetry round-trip, and exact thermal/entropy bounds.
module sys

import math
import os

fn test_nvml_desktop_safe_gate() {
	cfg_dis := NvmlProbeConfig{
		disable_nvml: true
		enable_nvml:  true
	}
	assert !nvml_allowed_with_config(cfg_dis)
	assert desktop_compositor_present_with_config(NvmlProbeConfig{
		display_env: ':0'
	})
	assert desktop_compositor_present_with_config(NvmlProbeConfig{
		wayland_display_env: 'wayland-0'
	})
	mut probe := NvmlProbe{
		cfg: cfg_dis
	}
	sample := probe.sample()
	assert !sample.available
	assert sample.gated_reason == 'disabled_by_env'
	js := sample.to_json()
	assert js.contains('"available":false')
}

fn test_shm_telemetry_roundtrip() {
	assert os.is_dir('/dev/shm'), '/dev/shm must exist on Linux for SHM telemetry test'
	// Isolate from a host XDG_RUNTIME_DIR (which may be full on live hosts) so
	// this test exercises the /dev/shm path it asserts above.
	cfg := RuntimeDirConfig{}
	port := 50000 + (os.getpid() % 10000)
	path := shm_telemetry_path_with_config(port, cfg)
	defer {
		os.rm(path) or {}
	}
	payload := '{"status":"ok","decode_tps":123.4,"active_jobs":2}'
	written := write_shm_telemetry_with_config(port, payload, cfg) or {
		panic('write_shm_telemetry_with_config failed: ${err}')
	}
	assert written == path
	assert os.file_size(path) == u64(shm_telemetry_size)
	read_back := read_shm_telemetry_with_config(port, cfg) or {
		panic('read_shm_telemetry_with_config failed: ${err}')
	}
	assert read_back == payload
}

fn test_adaptive_ecu_thermal_thresholds() {
	assert parse_power_mode('full') == .full
	assert parse_power_mode('auto') == .auto_mode
	assert parse_power_mode('eco') == .eco

	// Full mode never throttles
	mut ecu_full := AdaptiveEcu{
		mode: .full
	}
	a_full := ecu_full.evaluate(88, 8, true)
	assert a_full.throttle_level == 0
	assert a_full.chunk_size_scale == 1.0
	assert !a_full.inter_step_yield

	// Auto mode: <=75 nominal, >75 warm smooth, >82 hot throttle
	mut ecu_auto := AdaptiveEcu{
		mode: .auto_mode
	}
	a_nom := ecu_auto.evaluate(75, 8, true)
	assert a_nom.throttle_level == 0
	assert a_nom.chunk_size_scale == 1.0
	a_warm := ecu_auto.evaluate(78, 8, true)
	assert a_warm.throttle_level == 1
	assert a_warm.chunk_size_scale < 1.0
	assert a_warm.inter_step_yield
	a_hot := ecu_auto.evaluate(85, 8, false)
	assert a_hot.throttle_level == 2
	assert a_hot.target_max_batch == 4
	assert a_hot.inter_step_yield
	assert ecu_auto.throttled_steps == 2

	// Eco mode: <=65 nominal, >65 warm smooth, >74 hot throttle
	mut ecu_eco := AdaptiveEcu{
		mode: .eco
	}
	e_nom := ecu_eco.evaluate(65, 6, true)
	assert e_nom.throttle_level == 0
	e_warm := ecu_eco.evaluate(68, 6, true)
	assert e_warm.throttle_level == 1
	assert e_warm.chunk_size_scale < 0.75
	e_hot := ecu_eco.evaluate(76, 6, false)
	assert e_hot.throttle_level == 2
	assert e_hot.target_max_batch == 3

	// Hot mode switching via evaluate_with_mode updates mode and enforces policy immediately.
	mut ecu_dyn := AdaptiveEcu{
		mode: .auto_mode
	}
	d_eco := ecu_dyn.evaluate_with_mode(.eco, 80, 6, true)
	assert ecu_dyn.mode == .eco
	assert d_eco.throttle_level == 2
	assert d_eco.target_max_batch == 3
	assert d_eco.inter_step_yield
	d_full := ecu_dyn.evaluate_with_mode(.full, 90, 6, true)
	assert ecu_dyn.mode == .full
	assert d_full.throttle_level == 0
	assert d_full.chunk_size_scale == 1.0
	assert !d_full.inter_step_yield
}

fn test_expert_heat_tracker_and_entropy() {
	mut tr := new_expert_heat_tracker(2, 4)
	// Layer 0: perfectly uniform across 4 experts -> entropy == 1.0
	tr.record_route(0, [0, 1, 2, 3])
	assert math.abs(tr.layer_entropy(0) - 1.0) < 1e-6
	// Layer 1: single expert concentrated -> entropy == 0.0
	tr.record_route(1, [2, 2, 2, 2])
	assert math.abs(tr.layer_entropy(1)) < 1e-6
	assert tr.total_routes == 8
	top := tr.top_experts(2)
	assert top.len == 2
	assert top[0].expert_id == 2
	assert top[0].hits == 5
	js := tr.to_json(4)
	assert js.contains('"total_routes":8')
	assert js.contains('"top_experts":[')
	assert js.contains('"layer_entropy":[1.0000,0.0000]')
}

fn test_kernel_coverage_watchdog() {
	mut wd := KernelCoverageWatchdog{}
	assert wd.status() == 'ok'
	wd.record_graph_hit()
	wd.record_graph_hit()
	wd.record_graph_miss()
	wd.record_vision_call()
	wd.record_disk_restore()
	assert wd.status() == 'ok'
	js_ok := wd.to_json()
	assert js_ok.contains('"status":"ok"')
	assert js_ok.contains('"graph_hits":2')
	assert js_ok.contains('"vision_calls":1')
	assert js_ok.contains('"disk_restores":1')

	// Eager fallbacks exceeding graph hits -> warn
	wd.record_eager_fallback()
	wd.record_eager_fallback()
	wd.record_eager_fallback()
	assert wd.status() == 'warn'

	// Faulted job -> warn
	mut wd2 := KernelCoverageWatchdog{}
	wd2.record_graph_hit()
	wd2.record_faulted_job()
	assert wd2.status() == 'warn'
	assert wd2.to_json().contains('"status":"warn"')
}

fn test_shm_telemetry_dir_config_and_fallback() {
	tmp_dir := os.join_path(os.temp_dir(), 'esv_shm_dir_test_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	assert shm_telemetry_dir_with_config(RuntimeDirConfig{
		xdg_runtime_dir: tmp_dir
	}) == os.join_path(tmp_dir, 'engine-synthesis-shm')
	assert shm_telemetry_dir_with_config(RuntimeDirConfig{
		xdg_runtime_dir: 'relative/path'
	}).starts_with('/dev/shm/esv-')
	assert shm_telemetry_dir_with_config(RuntimeDirConfig{}).starts_with('/dev/shm/esv-')
}

fn test_profiler_config_nvtx_gate() {
	mut p_off := new_stage_profiler_with_config(false, ProfilerConfig{
		enable_nvtx: false
	})
	defer {
		p_off.nvtx.close()
	}
	assert !p_off.nvtx.enabled

	mut p_on := new_stage_profiler_with_config(false, ProfilerConfig{
		enable_nvtx: true
	})
	defer {
		p_on.nvtx.close()
	}
	assert p_on.nvtx.enabled

	mut t_direct := new_nvtx_tracer_with_config(false, ProfilerConfig{
		enable_nvtx: true
	})
	defer {
		t_direct.close()
	}
	assert t_direct.enabled
}
