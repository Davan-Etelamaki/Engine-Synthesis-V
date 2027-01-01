// Scope: L1 sys/telemetry NVML desktop gate, SHM telemetry, adaptive ECU thresholds, heat/entropy, and coverage watchdog.
// Targets: nvml_allowed, NvmlProbeConfig, NvmlProbe, RuntimeDirConfig, write_shm_telemetry, read_shm_telemetry,
//          shm_telemetry_dir, parse_power_mode, AdaptiveEcu, new_expert_heat_tracker, KernelCoverageWatchdog.
// Invariants: NVML disabled cleanly by config, atomic SHM telemetry round-trip, and exact thermal/entropy bounds.
module telemetry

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

fn test_init_once_nvml_and_shm_telemetry() {
	tmp_dir := os.join_path(os.temp_dir(), 'esv_shm_init_once_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	configure_nvml_probe(NvmlProbeConfig{ disable_nvml: true })
	_ = desktop_compositor_present()
	assert !nvml_allowed()
	configure_runtime_dir(RuntimeDirConfig{ xdg_runtime_dir: tmp_dir })
	assert shm_telemetry_dir().ends_with('engine-synthesis-shm')
	assert shm_telemetry_path(18888).contains('esv_telemetry_18888.shm')
	wrote_shm := write_shm_telemetry(18888, '{"ok":true}') or { panic(err) }
	assert wrote_shm.len > 0
	assert (read_shm_telemetry(18888) or { panic(err) }) == '{"ok":true}'
}

fn test_tegra_sm87_sysfs_fallback_and_ecu_throttle() {
	root := os.join_path(os.temp_dir(), 'esv_tegra_sysfs_test_${os.getpid()}')
	os.rmdir_all(root) or {}
	defer {
		os.rmdir_all(root) or {}
	}
	therm_dir := os.join_path(root, 'sys/class/thermal/thermal_zone0')
	hwmon_dir := os.join_path(root, 'sys/class/hwmon/hwmon0')
	gpu_df_dir := os.join_path(root, 'sys/class/devfreq/17000000.gpu')
	emc_df_dir := os.join_path(root, 'sys/class/devfreq/emc')
	proc_dir := os.join_path(root, 'proc')
	nvp_dir := os.join_path(root, 'var/lib/nvpmodel')
	for d in [therm_dir, hwmon_dir, gpu_df_dir, emc_df_dir, proc_dir, nvp_dir] {
		os.mkdir_all(d) or { panic(err) }
	}
	os.write_file(os.join_path(therm_dir, 'type'), 'gpu-therm\n') or { panic(err) }
	os.write_file(os.join_path(therm_dir, 'temp'), '85000\n') or { panic(err) }
	os.write_file(os.join_path(hwmon_dir, 'name'), 'ina3221\n') or { panic(err) }
	os.write_file(os.join_path(hwmon_dir, 'in1_label'), 'VDD_IN\n') or { panic(err) }
	os.write_file(os.join_path(hwmon_dir, 'power1_input'), '24500000\n') or { panic(err) }
	os.write_file(os.join_path(hwmon_dir, 'power1_crit'), '25000000\n') or { panic(err) }
	os.write_file(os.join_path(gpu_df_dir, 'cur_freq'), '1020000000\n') or { panic(err) }
	os.write_file(os.join_path(gpu_df_dir, 'load'), '780\n') or { panic(err) }
	os.write_file(os.join_path(emc_df_dir, 'cur_freq'), '2133000000\n') or { panic(err) }
	os.write_file(os.join_path(proc_dir, 'meminfo'),
		'MemTotal:        7727056 kB\nMemAvailable:    2048000 kB\n') or { panic(err) }
	os.write_file(os.join_path(nvp_dir, 'status'), 'MAXN_SUPER_25W\n') or { panic(err) }

	s := sample_tegra_sysfs(root)
	assert s.available
	assert s.source == 'tegra_sysfs'
	assert s.temp_c == 85
	assert math.abs(s.power_w - 24.5) < 1e-6
	assert math.abs(s.power_limit_w - 25.0) < 1e-6
	assert s.sm_clock_mhz == 1020
	assert s.emc_clock_mhz == 2133
	assert s.gpu_util_pct == 78
	assert s.vram_total_mib == u64(7545)
	assert s.vram_used_mib == u64(5545)
	assert s.mem_util_pct == 73
	assert s.power_mode_name == 'MAXN_SUPER_25W'
	assert (s.throttle_mask & tegra_throttle_hw_thermal) != 0
	assert (s.throttle_mask & tegra_throttle_sw_thermal) != 0
	assert (s.throttle_mask & tegra_throttle_sw_power_cap) != 0
	js := s.to_json()
	assert js.contains('"source":"tegra_sysfs"')
	assert js.contains('"emc_clock_mhz":2133')
	assert js.contains('"power_mode_name":"MAXN_SUPER_25W"')

	// Closing open-loop thermal blindness: mock sysfs drives AdaptiveEcu hot throttle without NVML.
	mut ecu := AdaptiveEcu{
		mode: .auto_mode
	}
	act := ecu.evaluate(s.temp_c, 8, false)
	assert act.throttle_level == 2
	assert act.target_max_batch == 4
	assert act.inter_step_yield
	assert act.reason == 'auto_hot_throttle'

	// Missing tegra sysfs on empty root fails closed.
	empty_root := os.join_path(os.temp_dir(), 'esv_tegra_empty_${os.getpid()}')
	os.mkdir_all(empty_root) or { panic(err) }
	defer {
		os.rmdir_all(empty_root) or {}
	}
	miss := sample_tegra_sysfs(empty_root)
	assert !miss.available
	assert miss.gated_reason == 'tegra_sysfs_missing'

	// INA3221 mV * mA fallback when power*_input is absent.
	os.rm(os.join_path(hwmon_dir, 'power1_input')) or { panic(err) }
	os.write_file(os.join_path(hwmon_dir, 'in1_input'), '19000\n') or { panic(err) }
	os.write_file(os.join_path(hwmon_dir, 'curr1_input'), '800\n') or { panic(err) }
	s_vi := sample_tegra_sysfs(root)
	assert s_vi.available && math.abs(s_vi.power_w - 15.2) < 1e-6

	// NvmlProbe.sample() falls back to tegra_sysfs when NVML is absent, and disable_nvml blocks it.
	mut probe_fb := NvmlProbe{
		cfg:          NvmlProbeConfig{
			tegra_sysfs_root: root
		}
		initialized:  true
		available:    false
		gated_reason: 'libnvidia_ml_missing'
	}
	sf := probe_fb.sample()
	assert sf.available && sf.source == 'tegra_sysfs' && sf.temp_c == 85
	mut probe_dis := NvmlProbe{
		cfg: NvmlProbeConfig{
			disable_nvml:     true
			tegra_sysfs_root: root
		}
	}
	sd := probe_dis.sample()
	assert !sd.available && sd.gated_reason == 'disabled_by_env'

	// Monotonic permille load: 100 -> 10%, 101 -> 10%, 1000 -> 100% (no jump at 100->101).
	os.write_file(os.join_path(gpu_df_dir, 'load'), '100\n') or { panic(err) }
	assert sample_tegra_sysfs(root).gpu_util_pct == 10
	os.write_file(os.join_path(gpu_df_dir, 'load'), '101\n') or { panic(err) }
	assert sample_tegra_sysfs(root).gpu_util_pct == 10
	os.write_file(os.join_path(gpu_df_dir, 'load'), '1000\n') or { panic(err) }
	assert sample_tegra_sysfs(root).gpu_util_pct == 100
	assert tegra_permille_to_pct(-1) == none
	assert tegra_permille_to_pct(1001) == none

	// Malformed sysfs strings fail closed (never coerce "N/A" to 0).
	os.write_file(os.join_path(therm_dir, 'temp'), 'N/A\n') or { panic(err) }
	os.write_file(os.join_path(hwmon_dir, 'in1_label'), 'VIN_SYS_5V0\n') or { panic(err) }
	os.write_file(os.join_path(hwmon_dir, 'power1_input'), 'corrupt\n') or { panic(err) }
	os.rm(os.join_path(hwmon_dir, 'power1_crit')) or { panic(err) }
	os.write_file(os.join_path(proc_dir, 'meminfo'),
		'MemTotal:        bad kB\nMemAvailable:    N/A kB\n') or { panic(err) }
	os.write_file(os.join_path(nvp_dir, 'status'), 'pmode:0002\n') or { panic(err) }
	s_bad := sample_tegra_sysfs(root)
	assert s_bad.temp_c == 0 && s_bad.vram_total_mib == u64(0)
	assert s_bad.power_mode_name == 'pmode:0002' && s_bad.power_limit_w == 0.0
	assert tegra_parse_i64(os.real_path(root), 'sys/class/thermal/thermal_zone0/temp') == none
	assert tegra_parse_u64_str('N/A') == none
	assert math.abs(tegra_parse_watts_from_mode('MODE_15W_CAP_25W') - 25.0) < 1e-9

	// Uniform millidegree parsing: 85 mC == 0 C (never misread as 85 C).
	os.write_file(os.join_path(therm_dir, 'temp'), '85\n') or { panic(err) }
	assert sample_tegra_sysfs(root).temp_c == 0

	// Symlink escaping root is rejected cleanly.
	outside := os.join_path(os.temp_dir(), 'esv_tegra_outside_${os.getpid()}.txt')
	os.write_file(outside, '99000\n') or { panic(err) }
	defer {
		os.rm(outside) or {}
	}
	esc_link := os.join_path(therm_dir, 'temp')
	os.rm(esc_link) or { panic(err) }
	os.symlink(outside, esc_link) or { panic(err) }
	_, esc_ok := tegra_read_confined(os.real_path(root), 'sys/class/thermal/thermal_zone0/temp', 4096)
	assert !esc_ok
}

fn test_kernel_coverage_watchdog_detailed_json_avg_grid_blocks() {
	mut w := KernelCoverageWatchdog{
		sm_count: 128
	}
	w.record_kernel_launch('gemm', 32, 10.0)
	w.record_kernel_launch('gemm', 96, 20.0)
	w.per_kernel['zero'] = KernelLaunchStat{}
	js := w.to_detailed_json()
	assert js.contains('"launches":2')
	assert js.contains('"avg_us":15.00')
	assert js.contains('"max_us":20.00')
	assert js.contains('"avg_grid_blocks":64.0')
	assert js.contains('"sm_starved":1')
	assert js.contains('"zero":{"launches":0,"avg_us":0.00,"max_us":0.00,"avg_grid_blocks":0.0,"sm_starved":0}')
}
