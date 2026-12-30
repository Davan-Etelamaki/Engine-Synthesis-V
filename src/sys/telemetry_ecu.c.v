module sys

import math
import os
import strconv
import strings
import sync
import sync.stdatomic
import time

#flag linux -ldl
#include <dlfcn.h>
#include <sys/stat.h>

@[nonnull: 'filename']
@[noescape: 'filename']
fn C.dlopen(filename &char, flags int) voidptr

@[nonnull: 'symbol']
@[noescape: 'handle, symbol']
fn C.dlsym(handle voidptr, symbol &char) voidptr

fn C.dlclose(handle voidptr) int

@[nonnull: 'path']
@[noescape: 'path']
fn C.chmod(path &char, mode u32) int

const rtld_lazy = 0x00001
const rtld_local = 0x00000
const nvml_success = 0
const nvml_temperature_gpu = u32(0)
const nvml_clock_sm = u32(1)
const shm_telemetry_size = 4096

struct NvmlUtilization {
	gpu    u32
	memory u32
}

struct NvmlMemory {
	total u64
	free  u64
	used  u64
}

type FnNvmlInit = fn () int
type FnNvmlShutdown = fn () int
type FnNvmlDeviceGetHandleByIndex = fn (u32, &voidptr) int
type FnNvmlDeviceGetUtilizationRates = fn (voidptr, &NvmlUtilization) int
type FnNvmlDeviceGetTemperature = fn (voidptr, u32, &u32) int
type FnNvmlDeviceGetPowerUsage = fn (voidptr, &u32) int
type FnNvmlDeviceGetEnforcedPowerLimit = fn (voidptr, &u32) int
type FnNvmlDeviceGetClockInfo = fn (voidptr, u32, &u32) int
type FnNvmlDeviceGetMemoryInfo = fn (voidptr, &NvmlMemory) int
type FnNvmlDeviceGetThrottleReasons = fn (voidptr, &u64) int

pub struct NvmlSample {
pub:
	available       bool
	gated_reason    string
	source          string
	gpu_util_pct    int
	mem_util_pct    int
	temp_c          int
	power_w         f64
	power_limit_w   f64
	sm_clock_mhz    int
	emc_clock_mhz   int
	vram_used_mib   u64
	vram_total_mib  u64
	power_mode_name string
	throttle_mask   u64
}

pub struct NvmlProbeConfig {
pub:
	display_env         string
	wayland_display_env string
	disable_nvml        bool
	enable_nvml         bool
	tegra_sysfs_root    string
}

const tegra_throttle_sw_power_cap = u64(0x04)
const tegra_throttle_sw_thermal = u64(0x20)
const tegra_throttle_hw_thermal = u64(0x40)

pub struct RuntimeDirConfig {
pub:
	xdg_runtime_dir string
}

// Init-once startup-frozen cells (OBJ-GLOB-01 carve-out c).
// Call configure_nvml_probe / configure_runtime_dir once during startup before traffic.
const g_nvml_probe_cfg = sync.new_once_lock[NvmlProbeConfig]()
const g_runtime_dir_cfg = sync.new_once_lock[RuntimeDirConfig]()

pub fn configure_nvml_probe(cfg NvmlProbeConfig) {
	mut cell := unsafe { g_nvml_probe_cfg }
	if !cell.set(cfg) {
		eprintln('[telemetry_ecu] WARN: configure_nvml_probe ignored; startup config already frozen')
	}
}

fn current_nvml_probe_config() NvmlProbeConfig {
	return g_nvml_probe_cfg.get() or { NvmlProbeConfig{} }
}

pub fn configure_runtime_dir(cfg RuntimeDirConfig) {
	mut cell := unsafe { g_runtime_dir_cfg }
	if !cell.set(cfg) {
		eprintln('[telemetry_ecu] WARN: configure_runtime_dir ignored; startup config already frozen')
	}
}

fn current_runtime_dir_config() RuntimeDirConfig {
	return g_runtime_dir_cfg.get() or { RuntimeDirConfig{} }
}

const nvml_sample_cache_ttl_ns = i64(1_000_000_000)

pub struct NvmlProbe {
pub mut:
	cfg ?NvmlProbeConfig
mut:
	mu             sync.Mutex
	initialized    bool
	available      bool
	gated_reason   string
	lib_handle     voidptr
	dev_handle     voidptr
	fn_shutdown    voidptr
	fn_util        voidptr
	fn_temp        voidptr
	fn_power       voidptr
	fn_power_limit voidptr
	fn_clock       voidptr
	fn_mem         voidptr
	fn_throttle    voidptr
	cached_sample  NvmlSample
	cached_mono_ns i64
	has_cached     bool
}

// desktop_compositor_present_with_config detects an active desktop session (X11 or Wayland)
// using caller-supplied environment fields so NVML never attaches to a Workstation desktop GPU.
pub fn desktop_compositor_present_with_config(cfg NvmlProbeConfig) bool {
	if cfg.display_env.trim_space().len > 0 {
		return true
	}
	if cfg.wayland_display_env.trim_space().len > 0 {
		return true
	}
	if x11_entries := os.ls('/tmp/.X11-unix') {
		if x11_entries.len > 0 {
			return true
		}
	}
	if run_users := os.ls('/run/user') {
		for uid_dir in run_users {
			user_path := os.join_path('/run/user', uid_dir)
			entries := os.ls(user_path) or {
				eprintln('[telemetry_ecu] warn=run_user_ls_failed code=${err.code()}')
				continue
			}
			for e in entries {
				if e.starts_with('wayland-') {
					return true
				}
			}
		}
	}
	return false
}

// desktop_compositor_present detects an active desktop session (X11 or Wayland)
// using the configured NvmlProbeConfig (defaulting to unset display fields).
pub fn desktop_compositor_present() bool {
	return desktop_compositor_present_with_config(current_nvml_probe_config())
}

// nvml_allowed_with_config returns true ONLY when !cfg.disable_nvml AND either
// cfg.enable_nvml is true or no desktop display/compositor is present.
pub fn nvml_allowed_with_config(cfg NvmlProbeConfig) bool {
	if cfg.disable_nvml {
		return false
	}
	if cfg.enable_nvml {
		return true
	}
	return !desktop_compositor_present_with_config(cfg)
}

// nvml_allowed checks the configured NvmlProbeConfig gate.
pub fn nvml_allowed() bool {
	return nvml_allowed_with_config(current_nvml_probe_config())
}

pub fn (mut p NvmlProbe) init(device_index u32) bool {
	p.mu.@lock()
	defer {
		p.mu.unlock()
	}
	return p.init_locked(device_index)
}

fn (mut p NvmlProbe) init_locked(device_index u32) bool {
	if p.initialized {
		return p.available
	}
	p.initialized = true
	eff_cfg := p.cfg or { current_nvml_probe_config() }
	if eff_cfg.disable_nvml {
		p.available = false
		p.gated_reason = 'disabled_by_env'
		return false
	}
	if !nvml_allowed_with_config(eff_cfg) {
		p.available = false
		p.gated_reason = 'desktop_safe'
		return false
	}
	handle := C.dlopen(c'libnvidia-ml.so.1', rtld_lazy | rtld_local)
	if handle == unsafe { nil } {
		p.available = false
		p.gated_reason = 'libnvidia_ml_missing'
		return false
	}
	mut sym_init := C.dlsym(handle, c'nvmlInit_v2')
	if sym_init == unsafe { nil } {
		sym_init = C.dlsym(handle, c'nvmlInit')
	}
	mut sym_dev := C.dlsym(handle, c'nvmlDeviceGetHandleByIndex_v2')
	if sym_dev == unsafe { nil } {
		sym_dev = C.dlsym(handle, c'nvmlDeviceGetHandleByIndex')
	}
	if sym_init == unsafe { nil } || sym_dev == unsafe { nil } {
		C.dlclose(handle)
		p.available = false
		p.gated_reason = 'nvml_symbols_missing'
		return false
	}
	init_fn := unsafe { FnNvmlInit(sym_init) }
	if init_fn() != nvml_success {
		C.dlclose(handle)
		p.available = false
		p.gated_reason = 'nvml_init_failed'
		return false
	}
	dev_fn := unsafe { FnNvmlDeviceGetHandleByIndex(sym_dev) }
	mut dev := unsafe { nil }
	if dev_fn(device_index, &dev) != nvml_success || dev == unsafe { nil } {
		sym_sd := C.dlsym(handle, c'nvmlShutdown')
		if sym_sd != unsafe { nil } {
			sd_fn := unsafe { FnNvmlShutdown(sym_sd) }
			sd_fn()
		}
		C.dlclose(handle)
		p.available = false
		p.gated_reason = 'nvml_device_missing'
		return false
	}
	p.lib_handle = handle
	p.dev_handle = dev
	p.fn_shutdown = C.dlsym(handle, c'nvmlShutdown')
	p.fn_util = C.dlsym(handle, c'nvmlDeviceGetUtilizationRates')
	p.fn_temp = C.dlsym(handle, c'nvmlDeviceGetTemperature')
	p.fn_power = C.dlsym(handle, c'nvmlDeviceGetPowerUsage')
	p.fn_power_limit = C.dlsym(handle, c'nvmlDeviceGetEnforcedPowerLimit')
	p.fn_clock = C.dlsym(handle, c'nvmlDeviceGetClockInfo')
	p.fn_mem = C.dlsym(handle, c'nvmlDeviceGetMemoryInfo')
	p.fn_throttle = C.dlsym(handle, c'nvmlDeviceGetCurrentClocksThrottleReasons')
	p.available = true
	p.gated_reason = ''
	return true
}

const tegra_max_leaf_bytes = 4096
const tegra_max_meminfo_bytes = 65536

fn tegra_path_within_root(root_real string, target_real string) bool {
	if root_real == '/' {
		return target_real.starts_with('/')
	}
	return target_real == root_real || target_real.starts_with(root_real + '/')
}

fn tegra_read_confined(root_real string, rel_path string, max_bytes int) (string, bool) {
	full := os.join_path(root_real, rel_path)
	if !os.exists(full) {
		return '', false
	}
	target := os.real_path(full)
	if !tegra_path_within_root(root_real, target) {
		eprintln('[telemetry_ecu] WARN: tegra_sysfs_escape_blocked')
		return '', false
	}
	if !os.is_file(target) {
		return '', false
	}
	mut f := os.open(target) or {
		if err.code() != C.ENOENT {
			eprintln('[telemetry_ecu] WARN: tegra_sysfs_open_failed code=${err.code()}')
		}
		return '', false
	}
	defer {
		f.close()
	}
	lim := if max_bytes > 0 { max_bytes } else { tegra_max_leaf_bytes }
	mut buf := []u8{len: lim}
	n := f.read(mut buf) or {
		if err !is os.Eof && err.code() != C.ENOENT {
			eprintln('[telemetry_ecu] WARN: tegra_sysfs_read_failed code=${err.code()}')
		}
		return '', false
	}
	if n <= 0 {
		return '', false
	}
	return buf[..n].bytestr().trim_space(), true
}

fn tegra_ls_confined(root_real string, rel_dir string) []string {
	full := os.join_path(root_real, rel_dir)
	if !os.exists(full) {
		return []string{}
	}
	target := os.real_path(full)
	if !tegra_path_within_root(root_real, target) {
		eprintln('[telemetry_ecu] WARN: tegra_sysfs_dir_escape_blocked')
		return []string{}
	}
	if !os.is_dir(target) {
		return []string{}
	}
	entries := os.ls(target) or {
		if err.code() != C.ENOENT {
			eprintln('[telemetry_ecu] WARN: tegra_sysfs_ls_failed code=${err.code()}')
		}
		return []string{}
	}
	return entries
}

fn tegra_read_trimmed(root_real string, rel_path string) string {
	txt, ok := tegra_read_confined(root_real, rel_path, tegra_max_leaf_bytes)
	return if ok { txt } else { '' }
}

fn tegra_parse_i64(root_real string, rel_path string) ?i64 {
	txt, ok := tegra_read_confined(root_real, rel_path, tegra_max_leaf_bytes)
	if !ok || txt.len == 0 {
		return none
	}
	if val := strconv.parse_int(txt, 10, 64) {
		return val
	} else {
		eprintln('[telemetry_ecu] WARN: tegra_parse_int_failed')
		return none
	}
}

fn tegra_parse_u64_str(raw string) ?u64 {
	if raw.len == 0 {
		return none
	}
	if val := strconv.parse_uint(raw, 10, 64) {
		return val
	} else {
		eprintln('[telemetry_ecu] WARN: tegra_parse_uint_failed')
		return none
	}
}

fn tegra_permille_to_pct(ld i64) ?int {
	if ld < 0 || ld > 1000 {
		return none
	}
	return int((ld + 5) / 10)
}

fn tegra_sanitize_mode_name(raw string) string {
	mut sb := strings.new_builder(raw.len)
	for i := 0; i < raw.len; i++ {
		c := raw[i]
		is_ok := (c >= `a` && c <= `z`) || (c >= `A` && c <= `Z`) || (c >= `0` && c <= `9`)
			|| c == `_` || c == `-` || c == `.` || c == `:`
		if is_ok {
			sb.write_u8(c)
		} else if c == ` ` || c == `\t` {
			if sb.len > 0 {
				sb.write_u8(`_`)
			}
		}
	}
	res := sb.str()
	return if res.len > 48 { res[..48] } else { res }
}

fn tegra_parse_watts_from_mode(mode_name string) f64 {
	upper := mode_name.to_upper()
	mut last_w := 0.0
	mut i := 0
	for i < upper.len {
		if upper[i] >= `0` && upper[i] <= `9` {
			start := i
			for i < upper.len && upper[i] >= `0` && upper[i] <= `9` {
				i++
			}
			if i < upper.len && upper[i] == `W` {
				val := strconv.parse_int(upper[start..i], 10, 64) or { i64(0) }
				if val >= 1 && val <= 200 {
					last_w = f64(val)
				}
			}
		} else {
			i++
		}
	}
	return last_w
}

fn tegra_read_thermal_c(root_real string) (int, bool, bool) {
	entries := tegra_ls_confined(root_real, 'sys/class/thermal')
	if entries.len == 0 {
		return 0, false, false
	}
	mut best_temp := -1000
	mut found_any := false
	mut found_gpu := false
	mut best_gpu_temp := -1000
	for e in entries {
		if !e.starts_with('thermal_zone') {
			continue
		}
		zrel := os.join_path('sys/class/thermal', e)
		raw := tegra_parse_i64(root_real, os.join_path(zrel, 'temp')) or { continue }
		// Linux kernel thermal_zone*/temp contract is strictly millidegrees Celsius.
		temp_c := int(raw / 1000)
		if temp_c < -40 || temp_c > 150 {
			continue
		}
		if !found_any || temp_c > best_temp {
			best_temp = temp_c
			found_any = true
		}
		ztype := tegra_read_trimmed(root_real, os.join_path(zrel, 'type')).to_lower()
		if ztype.contains('gpu') || ztype.contains('soc') || ztype.contains('tj')
			|| ztype.contains('tegra') || ztype.contains('tboard') {
			if !found_gpu || temp_c > best_gpu_temp {
				best_gpu_temp = temp_c
				found_gpu = true
			}
		}
	}
	if found_gpu {
		return best_gpu_temp, true, true
	}
	if found_any {
		return best_temp, true, false
	}
	return 0, false, false
}

fn tegra_read_ina3221_power(root_real string) (f64, f64, bool) {
	entries := tegra_ls_confined(root_real, 'sys/class/hwmon')
	if entries.len == 0 {
		return 0.0, 0.0, false
	}
	mut best_w := 0.0
	mut total_rail_w := 0.0
	mut has_total_rail := false
	mut power_lim_w := 0.0
	mut found := false
	for e in entries {
		hrel := os.join_path('sys/class/hwmon', e)
		name := tegra_read_trimmed(root_real, os.join_path(hrel, 'name')).to_lower()
		if !name.contains('ina3221') {
			continue
		}
		found = true
		for ch := 1; ch <= 6; ch++ {
			lbl := tegra_read_trimmed(root_real, os.join_path(hrel, 'in${ch}_label')).to_upper()
			mut ch_w := 0.0
			mut has_ch := false
			if p_uw := tegra_parse_i64(root_real, os.join_path(hrel, 'power${ch}_input')) {
				if p_uw >= 0 {
					ch_w = f64(p_uw) / 1_000_000.0
					has_ch = true
				}
			} else {
				mv := tegra_parse_i64(root_real, os.join_path(hrel, 'in${ch}_input')) or { i64(-1) }
				ma := tegra_parse_i64(root_real, os.join_path(hrel, 'curr${ch}_input')) or { i64(-1) }
				if mv >= 0 && ma >= 0 {
					ch_w = (f64(mv) * f64(ma)) / 1_000_000.0
					has_ch = true
				}
			}
			if lim_uw := tegra_parse_i64(root_real, os.join_path(hrel, 'power${ch}_crit')) {
				lim_w := f64(lim_uw) / 1_000_000.0
				if lim_w > power_lim_w {
					power_lim_w = lim_w
				}
			} else if lim_uw := tegra_parse_i64(root_real, os.join_path(hrel, 'power${ch}_max')) {
				lim_w := f64(lim_uw) / 1_000_000.0
				if lim_w > power_lim_w {
					power_lim_w = lim_w
				}
			}
			if !has_ch {
				continue
			}
			if lbl.contains('VDD_IN') || lbl.contains('VIN_SYS_5V0') || lbl == 'TOTAL'
				|| lbl == 'POM_5V_IN' {
				total_rail_w = ch_w
				has_total_rail = true
			} else if ch_w > best_w {
				best_w = ch_w
			}
		}
	}
	if !found {
		return 0.0, 0.0, false
	}
	eff_w := if has_total_rail { total_rail_w } else { best_w }
	return eff_w, power_lim_w, true
}

fn tegra_read_devfreq_clocks(root_real string) (int, int, int, bool, bool) {
	mut sm_mhz := 0
	mut emc_mhz := 0
	mut gpu_util := 0
	mut found := false
	mut found_tegra_gpu := false
	entries := tegra_ls_confined(root_real, 'sys/class/devfreq')
	for e in entries {
		drel := os.join_path('sys/class/devfreq', e)
		low := e.to_lower()
		hz := tegra_parse_i64(root_real, os.join_path(drel, 'cur_freq')) or { continue }
		if hz <= 0 {
			continue
		}
		mhz := if hz >= 1_000_000 { int(hz / 1_000_000) } else { int(hz) }
		is_tegra_gpu := low.contains('17000000.gpu') || low.contains('ga10b') || low.contains('gv11b')
			|| low.contains('gp10b') || low.contains('tegra')
		if is_tegra_gpu || low.contains('gpu') {
			sm_mhz = mhz
			found = true
			if is_tegra_gpu {
				found_tegra_gpu = true
			}
			if ld := tegra_parse_i64(root_real, os.join_path(drel, 'load')) {
				if pct := tegra_permille_to_pct(ld) {
					gpu_util = pct
				}
			}
		} else if low.contains('emc') {
			emc_mhz = mhz
			found = true
		}
	}
	if emc_mhz == 0 {
		for rel in ['sys/kernel/debug/bpmp/debug/clk/emc/rate', 'sys/kernel/debug/clk/emc/clk_rate'] {
			if hz := tegra_parse_i64(root_real, rel) {
				if hz > 0 {
					emc_mhz = if hz >= 1_000_000 { int(hz / 1_000_000) } else { int(hz) }
					found = true
					break
				}
			}
		}
	}
	if gpu_util == 0 {
		if ld := tegra_parse_i64(root_real, 'sys/devices/gpu.0/load') {
			if pct := tegra_permille_to_pct(ld) {
				gpu_util = pct
				found = true
				found_tegra_gpu = true
			}
		}
	}
	return sm_mhz, emc_mhz, gpu_util, found, found_tegra_gpu
}

fn tegra_read_meminfo_mib(root_real string) (u64, u64, int, bool) {
	content, ok := tegra_read_confined(root_real, 'proc/meminfo', tegra_max_meminfo_bytes)
	if !ok {
		return 0, 0, 0, false
	}
	mut total_kib := u64(0)
	mut avail_kib := u64(0)
	mut has_total := false
	mut has_avail := false
	for line in content.split_into_lines() {
		trimmed := line.trim_space()
		if trimmed.starts_with('MemTotal:') {
			fields := trimmed.all_after(':').trim_space().fields()
			if fields.len > 0 {
				if parsed := tegra_parse_u64_str(fields[0]) {
					total_kib = parsed
					has_total = total_kib > 0
				}
			}
		} else if trimmed.starts_with('MemAvailable:') {
			fields := trimmed.all_after(':').trim_space().fields()
			if fields.len > 0 {
				if parsed := tegra_parse_u64_str(fields[0]) {
					avail_kib = parsed
					has_avail = true
				}
			}
		}
	}
	if !has_total || !has_avail {
		return 0, 0, 0, false
	}
	used_kib := if total_kib > avail_kib { total_kib - avail_kib } else { u64(0) }
	mem_util := int((used_kib * u64(100)) / total_kib)
	return used_kib / u64(1024), total_kib / u64(1024), mem_util, true
}

fn tegra_read_nvpmodel(root_real string) (string, f64, bool) {
	for rel in ['var/lib/nvpmodel/status', 'sys/kernel/nvpmodel/status', 'etc/nvpmodel/mode'] {
		txt := tegra_read_trimmed(root_real, rel)
		if txt.len == 0 {
			continue
		}
		first_line := txt.split_into_lines()[0].trim_space()
		if first_line.len == 0 {
			continue
		}
		clean := tegra_sanitize_mode_name(first_line)
		// JetPack 5/6 numeric IDs (e.g. pmode:0002) keep the ID with 0.0W (never fabricate wattage).
		watts := if clean.to_lower().starts_with('pmode:') {
			0.0
		} else {
			tegra_parse_watts_from_mode(clean)
		}
		return clean, watts, true
	}
	return '', 0.0, false
}

// sample_tegra_sysfs reads Tegra sm_87 telemetry from sysfs/procfs under root
// (defaulting to '/' when empty) so thermal/power control works without NVML.
pub fn sample_tegra_sysfs(root string) NvmlSample {
	eff_root := if root.trim_space().len > 0 { root.trim_space() } else { '/' }
	root_real := os.real_path(eff_root)
	if !os.is_dir(root_real) {
		return NvmlSample{
			available:    false
			gated_reason: 'tegra_sysfs_missing'
		}
	}
	has_release := tegra_read_trimmed(root_real, 'etc/nv_tegra_release').len > 0
	temp_c, _, _ := tegra_read_thermal_c(root_real)
	power_w, ina_lim_w, has_ina := tegra_read_ina3221_power(root_real)
	sm_mhz, emc_mhz, gpu_util, _, has_tegra_gpu := tegra_read_devfreq_clocks(root_real)
	used_mib, total_mib, mem_util, _ := tegra_read_meminfo_mib(root_real)
	mode_name, mode_lim_w, has_nvp := tegra_read_nvpmodel(root_real)
	is_tegra := has_release || has_nvp || has_ina || has_tegra_gpu
	if !is_tegra {
		return NvmlSample{
			available:    false
			gated_reason: 'tegra_sysfs_missing'
		}
	}
	power_lim_w := if ina_lim_w > 0.0 { ina_lim_w } else { mode_lim_w }
	mut throttle_mask := u64(0)
	if temp_c > 82 {
		throttle_mask |= tegra_throttle_hw_thermal | tegra_throttle_sw_thermal
	} else if temp_c > 75 {
		throttle_mask |= tegra_throttle_sw_thermal
	}
	if power_lim_w > 0.0 && power_w >= 0.95 * power_lim_w {
		throttle_mask |= tegra_throttle_sw_power_cap
	}
	return NvmlSample{
		available:       true
		source:          'tegra_sysfs'
		gpu_util_pct:    gpu_util
		mem_util_pct:    mem_util
		temp_c:          temp_c
		power_w:         power_w
		power_limit_w:   power_lim_w
		sm_clock_mhz:    sm_mhz
		emc_clock_mhz:   emc_mhz
		vram_used_mib:   used_mib
		vram_total_mib:  total_mib
		power_mode_name: mode_name
		throttle_mask:   throttle_mask
	}
}

pub fn (mut p NvmlProbe) sample() NvmlSample {
	p.mu.@lock()
	defer {
		p.mu.unlock()
	}
	if !p.initialized {
		p.init_locked(0)
	}
	now_ns := time.sys_mono_now()
	if !p.available || p.dev_handle == unsafe { nil } {
		reason := if p.gated_reason.len > 0 { p.gated_reason } else { 'desktop_safe' }
		can_fallback := reason == 'libnvidia_ml_missing' || reason == 'nvml_symbols_missing'
			|| reason == 'nvml_init_failed' || reason == 'nvml_device_missing'
		if can_fallback {
			if p.has_cached && now_ns >= p.cached_mono_ns
				&& (now_ns - p.cached_mono_ns) < nvml_sample_cache_ttl_ns {
				return p.cached_sample
			}
			eff_cfg := p.cfg or { current_nvml_probe_config() }
			tegra := sample_tegra_sysfs(eff_cfg.tegra_sysfs_root)
			if tegra.available {
				p.cached_sample = tegra
				p.cached_mono_ns = now_ns
				p.has_cached = true
				return tegra
			}
		}
		return NvmlSample{
			available:    false
			gated_reason: reason
		}
	}
	if p.has_cached && now_ns >= p.cached_mono_ns
		&& (now_ns - p.cached_mono_ns) < nvml_sample_cache_ttl_ns {
		return p.cached_sample
	}
	mut gpu_util := 0
	mut mem_util := 0
	if p.fn_util != unsafe { nil } {
		mut u := NvmlUtilization{}
		f := unsafe { FnNvmlDeviceGetUtilizationRates(p.fn_util) }
		if f(p.dev_handle, &u) == nvml_success {
			gpu_util = int(u.gpu)
			mem_util = int(u.memory)
		}
	}
	mut temp_c := 0
	if p.fn_temp != unsafe { nil } {
		mut t := u32(0)
		f := unsafe { FnNvmlDeviceGetTemperature(p.fn_temp) }
		if f(p.dev_handle, nvml_temperature_gpu, &t) == nvml_success {
			temp_c = int(t)
		}
	}
	mut power_w := 0.0
	if p.fn_power != unsafe { nil } {
		mut mw := u32(0)
		f := unsafe { FnNvmlDeviceGetPowerUsage(p.fn_power) }
		if f(p.dev_handle, &mw) == nvml_success {
			power_w = f64(mw) / 1000.0
		}
	}
	mut power_limit_w := 0.0
	if p.fn_power_limit != unsafe { nil } {
		mut mw := u32(0)
		f := unsafe { FnNvmlDeviceGetEnforcedPowerLimit(p.fn_power_limit) }
		if f(p.dev_handle, &mw) == nvml_success {
			power_limit_w = f64(mw) / 1000.0
		}
	}
	mut sm_clock_mhz := 0
	if p.fn_clock != unsafe { nil } {
		mut clk := u32(0)
		f := unsafe { FnNvmlDeviceGetClockInfo(p.fn_clock) }
		if f(p.dev_handle, nvml_clock_sm, &clk) == nvml_success {
			sm_clock_mhz = int(clk)
		}
	}
	mut vram_used_mib := u64(0)
	mut vram_total_mib := u64(0)
	if p.fn_mem != unsafe { nil } {
		mut m := NvmlMemory{}
		f := unsafe { FnNvmlDeviceGetMemoryInfo(p.fn_mem) }
		if f(p.dev_handle, &m) == nvml_success {
			vram_used_mib = m.used / (1024 * 1024)
			vram_total_mib = m.total / (1024 * 1024)
		}
	}
	mut throttle_mask := u64(0)
	if p.fn_throttle != unsafe { nil } {
		mut mask := u64(0)
		f := unsafe { FnNvmlDeviceGetThrottleReasons(p.fn_throttle) }
		if f(p.dev_handle, &mask) == nvml_success {
			throttle_mask = mask
		}
	}
	sample := NvmlSample{
		available:      true
		source:         'nvml'
		gpu_util_pct:   gpu_util
		mem_util_pct:   mem_util
		temp_c:         temp_c
		power_w:        power_w
		power_limit_w:  power_limit_w
		sm_clock_mhz:   sm_clock_mhz
		vram_used_mib:  vram_used_mib
		vram_total_mib: vram_total_mib
		throttle_mask:  throttle_mask
	}
	p.cached_sample = sample
	p.cached_mono_ns = now_ns
	p.has_cached = true
	return sample
}

pub fn (mut p NvmlProbe) close() {
	p.mu.@lock()
	defer {
		p.mu.unlock()
	}
	if p.available && p.fn_shutdown != unsafe { nil } {
		sd_fn := unsafe { FnNvmlShutdown(p.fn_shutdown) }
		sd_fn()
	}
	if p.lib_handle != unsafe { nil } {
		C.dlclose(p.lib_handle)
	}
	p.lib_handle = unsafe { nil }
	p.dev_handle = unsafe { nil }
	p.fn_shutdown = unsafe { nil }
	p.fn_util = unsafe { nil }
	p.fn_temp = unsafe { nil }
	p.fn_power = unsafe { nil }
	p.fn_power_limit = unsafe { nil }
	p.fn_clock = unsafe { nil }
	p.fn_mem = unsafe { nil }
	p.fn_throttle = unsafe { nil }
	p.available = false
	p.initialized = false
	p.cached_sample = NvmlSample{}
	p.cached_mono_ns = 0
	p.has_cached = false
}

pub fn (s &NvmlSample) to_json() string {
	return '{"available":${s.available},"gated_reason":"${s.gated_reason}","source":"${s.source}","gpu_util_pct":${s.gpu_util_pct},"mem_util_pct":${s.mem_util_pct},"temp_c":${s.temp_c},"power_w":${s.power_w:.1f},"power_limit_w":${s.power_limit_w:.1f},"sm_clock_mhz":${s.sm_clock_mhz},"emc_clock_mhz":${s.emc_clock_mhz},"vram_used_mib":${s.vram_used_mib},"vram_total_mib":${s.vram_total_mib},"power_mode_name":"${s.power_mode_name}","throttle_mask":${s.throttle_mask}}'
}

// ---------- Zero-VRAM /dev/shm 4 KiB Lock-Free Telemetry Snapshot ----------

pub fn shm_telemetry_dir_with_config(cfg RuntimeDirConfig) string {
	xdg := cfg.xdg_runtime_dir.trim_space()
	if xdg.len > 0 && os.is_abs_path(xdg) && os.is_dir(xdg) {
		return os.join_path(xdg, 'engine-synthesis-shm')
	}
	return '/dev/shm/esv-${u32(C.geteuid())}'
}

pub fn shm_telemetry_dir() string {
	return shm_telemetry_dir_with_config(current_runtime_dir_config())
}

pub fn shm_telemetry_path_with_config(port int, cfg RuntimeDirConfig) string {
	return os.join_path(shm_telemetry_dir_with_config(cfg), 'esv_telemetry_${port}.shm')
}

pub fn shm_telemetry_path(port int) string {
	return shm_telemetry_path_with_config(port, current_runtime_dir_config())
}

// write_shm_telemetry_with_config writes a fixed 4096-byte snapshot (16-byte header + JSON payload)
// into a private 0700 directory via atomic rename for lock-free readers.
pub fn write_shm_telemetry_with_config(port int, payload_json string, cfg RuntimeDirConfig) !string {
	dir := shm_telemetry_dir_with_config(cfg)
	if !os.is_dir('/dev/shm') && cfg.xdg_runtime_dir.trim_space().len == 0 {
		return error('/dev/shm unavailable')
	}
	os.mkdir_all(dir)!
	if os.is_link(dir) {
		return error('refusing symlink shm telemetry dir: ${dir}')
	}
	C.chmod(dir.str, 0o700)
	path := shm_telemetry_path_with_config(port, cfg)
	mut buf := []u8{len: shm_telemetry_size}
	// Header: 4B magic "ESV1", 4B payload_len (LE), 8B unix_ms (LE)
	buf[0] = `E`
	buf[1] = `S`
	buf[2] = `V`
	buf[3] = `1`
	max_payload := shm_telemetry_size - 16
	payload_len := if payload_json.len > max_payload { max_payload } else { payload_json.len }
	buf[4] = u8(payload_len & 0xff)
	buf[5] = u8((payload_len >> 8) & 0xff)
	buf[6] = u8((payload_len >> 16) & 0xff)
	buf[7] = u8((payload_len >> 24) & 0xff)
	ts_ms := u64(time.now().unix_milli())
	for i := 0; i < 8; i++ {
		buf[8 + i] = u8((ts_ms >> (i * 8)) & 0xff)
	}
	for i := 0; i < payload_len; i++ {
		buf[16 + i] = payload_json[i]
	}
	tid := current_thread_id()
	pid := os.getpid()
	mut fd := -1
	mut tmp_path := ''
	for attempt := u64(0); attempt < 16; attempt++ {
		seq := u64(time.sys_mono_now()) + attempt
		tmp_path = '${path}.tmp.${pid}.${tid}.${seq}'
		fd = C.open(&char(tmp_path.str), C.O_WRONLY | C.O_CREAT | C.O_EXCL | safe_io_flags,
			u32(0o600))
		if fd >= 0 {
			break
		}
		if C.errno != C.EEXIST {
			return error('shm telemetry tmp open failed: ${tmp_path} (errno=${C.errno})')
		}
	}
	if fd < 0 {
		return error('shm telemetry tmp open exhausted retries for ${path}')
	}
	mut written := 0
	for written < buf.len {
		nw := C.pwrite(fd, unsafe { voidptr(u64(buf.data) + u64(written)) },
			u64(buf.len - written), i64(written))
		if nw < 0 {
			if C.errno == C.EINTR {
				continue
			}
			err_no := C.errno
			_ = C.close(fd)
			safe_io_remove_tmp_checked(tmp_path, 'telemetry_ecu.shm')
			return error('shm telemetry pwrite failed: ${tmp_path} (errno=${err_no})')
		}
		if nw == 0 {
			_ = C.close(fd)
			safe_io_remove_tmp_checked(tmp_path, 'telemetry_ecu.shm')
			return error('shm telemetry short write: ${written}/${buf.len}')
		}
		written += int(nw)
	}
	fs_rc := C.fsync(fd)
	cl_rc := C.close(fd)
	if fs_rc != 0 || cl_rc != 0 {
		safe_io_remove_tmp_checked(tmp_path, 'telemetry_ecu.shm')
		return error('shm telemetry fsync/close failed: ${tmp_path}')
	}
	if C.rename(&char(tmp_path.str), &char(path.str)) != 0 {
		err_no := C.errno
		safe_io_remove_tmp_checked(tmp_path, 'telemetry_ecu.shm')
		return error('shm telemetry atomic rename failed: ${tmp_path} -> ${path} (errno=${err_no})')
	}
	return path
}

// write_shm_telemetry writes a fixed 4096-byte snapshot using the configured RuntimeDirConfig.
pub fn write_shm_telemetry(port int, payload_json string) !string {
	return write_shm_telemetry_with_config(port, payload_json, current_runtime_dir_config())
}

pub fn read_shm_telemetry_with_config(port int, cfg RuntimeDirConfig) !string {
	path := shm_telemetry_path_with_config(port, cfg)
	raw := os.read_bytes(path)!
	if raw.len < 16 || raw[0] != `E` || raw[1] != `S` || raw[2] != `V` || raw[3] != `1` {
		return error('invalid shm telemetry header')
	}
	plen := int(u32(raw[4]) | (u32(raw[5]) << 8) | (u32(raw[6]) << 16) | (u32(raw[7]) << 24))
	if plen < 0 || 16 + plen > raw.len {
		return error('invalid shm telemetry length')
	}
	return raw[16..16 + plen].bytestr()
}

pub fn read_shm_telemetry(port int) !string {
	return read_shm_telemetry_with_config(port, current_runtime_dir_config())
}

// ---------- Two-Tier Adaptive Thermal/Power ECU ----------

pub enum PowerMode {
	full
	auto_mode
	eco
}

pub fn parse_power_mode(s string) PowerMode {
	match s.trim_space().to_lower() {
		'full', 'max', 'performance' { return .full }
		'eco', 'quiet', 'low' { return .eco }
		else { return .auto_mode }
	}
}

pub struct EcuAction {
pub:
	throttle_level   int
	target_max_batch int
	chunk_size_scale f32 = 1.0
	inter_step_yield bool
	reason           string
}

pub struct AdaptiveEcu {
mut:
	mu sync.Mutex
pub mut:
	mode            PowerMode = .auto_mode
	smoothed_temp_c f32
	throttled_steps u64
	has_sample      bool
}

pub fn (mut ecu AdaptiveEcu) evaluate_with_mode(mode PowerMode, temp_c int, active_batch int, is_prefill bool) EcuAction {
	ecu.mu.@lock()
	defer {
		ecu.mu.unlock()
	}
	ecu.mode = mode
	return ecu.evaluate_locked(temp_c, active_batch, is_prefill)
}

pub fn (mut ecu AdaptiveEcu) evaluate(temp_c int, active_batch int, is_prefill bool) EcuAction {
	ecu.mu.@lock()
	defer {
		ecu.mu.unlock()
	}
	return ecu.evaluate_locked(temp_c, active_batch, is_prefill)
}

fn (mut ecu AdaptiveEcu) evaluate_locked(temp_c int, active_batch int, is_prefill bool) EcuAction {
	if !ecu.has_sample {
		ecu.smoothed_temp_c = f32(temp_c)
		ecu.has_sample = true
	} else {
		ecu.smoothed_temp_c = 0.7 * ecu.smoothed_temp_c + 0.3 * f32(temp_c)
	}
	eff_batch := if active_batch > 0 { active_batch } else { 1 }
	match ecu.mode {
		.full {
			return EcuAction{
				throttle_level:   0
				target_max_batch: eff_batch
				chunk_size_scale: 1.0
				inter_step_yield: false
				reason:           'full_mode'
			}
		}
		.auto_mode {
			if temp_c > 82 {
				ecu.throttled_steps++
				half := if eff_batch / 2 > 0 { eff_batch / 2 } else { 1 }
				return EcuAction{
					throttle_level:   2
					target_max_batch: half
					chunk_size_scale: 0.5
					inter_step_yield: true
					reason:           'auto_hot_throttle'
				}
			}
			if temp_c > 75 {
				ecu.throttled_steps++
				return EcuAction{
					throttle_level:   1
					target_max_batch: eff_batch
					chunk_size_scale: 0.75
					inter_step_yield: is_prefill
					reason:           'auto_warm_smooth'
				}
			}
			return EcuAction{
				throttle_level:   0
				target_max_batch: eff_batch
				chunk_size_scale: 1.0
				inter_step_yield: false
				reason:           'auto_nominal'
			}
		}
		.eco {
			if temp_c > 74 {
				ecu.throttled_steps++
				half := if eff_batch / 2 > 0 { eff_batch / 2 } else { 1 }
				return EcuAction{
					throttle_level:   2
					target_max_batch: half
					chunk_size_scale: 0.4
					inter_step_yield: true
					reason:           'eco_hot_throttle'
				}
			}
			if temp_c > 65 {
				ecu.throttled_steps++
				return EcuAction{
					throttle_level:   1
					target_max_batch: eff_batch
					chunk_size_scale: 0.65
					inter_step_yield: is_prefill
					reason:           'eco_warm_smooth'
				}
			}
			return EcuAction{
				throttle_level:   0
				target_max_batch: eff_batch
				chunk_size_scale: 1.0
				inter_step_yield: false
				reason:           'eco_nominal'
			}
		}
	}
}

// ---------- MoE Expert Heat Tracker ----------

pub struct ExpertHeatEntry {
pub:
	expert_id int
	hits      u64
	share_pct f64
}

pub struct ExpertHeatTracker {
mut:
	mu          sync.Mutex
	version_seq u64
pub mut:
	num_layers   int
	num_experts  int
	total_routes u64
	expert_hits  []u64
	layer_hits   [][]u64
}

pub fn new_expert_heat_tracker(num_layers int, num_experts int) ExpertHeatTracker {
	nl := if num_layers > 0 { num_layers } else { 1 }
	ne := if num_experts > 0 { num_experts } else { 1 }
	mut lh := [][]u64{len: nl}
	for i := 0; i < nl; i++ {
		lh[i] = []u64{len: ne}
	}
	return ExpertHeatTracker{
		num_layers:  nl
		num_experts: ne
		expert_hits: []u64{len: ne}
		layer_hits:  lh
	}
}

pub fn (mut t ExpertHeatTracker) record_route(layer_idx int, expert_ids []int) {
	t.mu.@lock()
	defer {
		t.mu.unlock()
	}
	if layer_idx < 0 || layer_idx >= t.num_layers {
		return
	}
	mut updated := false
	for eid in expert_ids {
		if eid >= 0 && eid < t.num_experts {
			t.expert_hits[eid]++
			t.layer_hits[layer_idx][eid]++
			t.total_routes++
			updated = true
		}
	}
	if updated {
		stdatomic.add_u64(&t.version_seq, 1)
	}
}

pub fn (t &ExpertHeatTracker) version() u64 {
	return stdatomic.load_u64(&t.version_seq)
}

fn (t &ExpertHeatTracker) top_experts_locked(k int) []ExpertHeatEntry {
	if t.num_experts <= 0 || t.total_routes == 0 {
		return []ExpertHeatEntry{}
	}
	mut entries := []ExpertHeatEntry{cap: t.num_experts}
	tot := f64(t.total_routes)
	for eid := 0; eid < t.num_experts; eid++ {
		h := t.expert_hits[eid]
		if h > 0 {
			entries << ExpertHeatEntry{
				expert_id: eid
				hits:      h
				share_pct: (f64(h) / tot) * 100.0
			}
		}
	}
	entries.sort(a.hits > b.hits)
	if k > 0 && entries.len > k {
		return entries[..k]
	}
	return entries
}

pub fn (t &ExpertHeatTracker) top_experts(k int) []ExpertHeatEntry {
	mut m := unsafe { t }
	m.mu.@lock()
	defer {
		m.mu.unlock()
	}
	return t.top_experts_locked(k)
}

fn (t &ExpertHeatTracker) layer_entropy_locked(layer_idx int) f64 {
	if layer_idx < 0 || layer_idx >= t.num_layers || t.num_experts <= 1 {
		return 0.0
	}
	mut sum := u64(0)
	for h in t.layer_hits[layer_idx] {
		sum += h
	}
	if sum == 0 {
		return 0.0
	}
	mut ent := 0.0
	tot := f64(sum)
	for h in t.layer_hits[layer_idx] {
		if h > 0 {
			p := f64(h) / tot
			ent -= p * math.log2(p)
		}
	}
	max_ent := math.log2(f64(t.num_experts))
	if max_ent <= 0.0 {
		return 0.0
	}
	return ent / max_ent
}

// layer_entropy returns the normalized Shannon entropy [0.0, 1.0] of expert
// selections in layer_idx (1.0 = perfectly uniform across all experts).
pub fn (t &ExpertHeatTracker) layer_entropy(layer_idx int) f64 {
	mut m := unsafe { t }
	m.mu.@lock()
	defer {
		m.mu.unlock()
	}
	return t.layer_entropy_locked(layer_idx)
}

pub fn (t &ExpertHeatTracker) to_json(top_k int) string {
	mut m := unsafe { t }
	m.mu.@lock()
	defer {
		m.mu.unlock()
	}
	top := t.top_experts_locked(top_k)
	mut sb := strings.new_builder(512)
	sb.write_string('{"num_layers":${t.num_layers},"num_experts":${t.num_experts},"total_routes":${t.total_routes},"top_experts":[')
	for i, e in top {
		if i > 0 {
			sb.write_u8(`,`)
		}
		sb.write_string('{"expert_id":${e.expert_id},"hits":${e.hits},"share_pct":${e.share_pct:.2f}}')
	}
	sb.write_string('],"layer_entropy":[')
	for l := 0; l < t.num_layers; l++ {
		if l > 0 {
			sb.write_u8(`,`)
		}
		ent := t.layer_entropy_locked(l)
		sb.write_string('${ent:.4f}')
	}
	sb.write_string(']}')
	return sb.str()
}

// ---------- Live 3-Layer Silicon Watchdog (KernelCoverageWatchdog) ----------

pub struct KernelLaunchStat {
pub mut:
	launches            u64
	total_us            f64
	max_us              f64
	total_grid_blocks   u64
	sm_starved_launches u64
}

pub struct KernelCoverageWatchdog {
mut:
	mu sync.Mutex
pub mut:
	graph_hits       u64
	graph_misses     u64
	eager_fallbacks  u64
	vision_calls     u64
	disk_restores    u64
	faulted_jobs     u64
	sm_count         int = 128
	sm_starved_total u64
	per_kernel       map[string]KernelLaunchStat
}

pub fn (mut w KernelCoverageWatchdog) record_graph_hit() {
	w.mu.@lock()
	w.graph_hits++
	w.mu.unlock()
}

pub fn (mut w KernelCoverageWatchdog) record_graph_miss() {
	w.mu.@lock()
	w.graph_misses++
	w.mu.unlock()
}

pub fn (mut w KernelCoverageWatchdog) record_eager_fallback() {
	w.mu.@lock()
	w.eager_fallbacks++
	w.mu.unlock()
}

pub fn (mut w KernelCoverageWatchdog) record_vision_call() {
	w.mu.@lock()
	w.vision_calls++
	w.mu.unlock()
}

pub fn (mut w KernelCoverageWatchdog) record_disk_restore() {
	w.mu.@lock()
	w.disk_restores++
	w.mu.unlock()
}

pub fn (mut w KernelCoverageWatchdog) record_faulted_job() {
	w.mu.@lock()
	w.faulted_jobs++
	w.mu.unlock()
}

// record_kernel_launch tracks per-kernel launch counts, latency, and SM-starvation
// (grid_blocks > 0 && grid_blocks < sm_count / 2) for /debug/kernel-coverage.
pub fn (mut w KernelCoverageWatchdog) record_kernel_launch(name string, grid_blocks int, duration_us f64) {
	if name.len == 0 {
		return
	}
	w.mu.@lock()
	defer {
		w.mu.unlock()
	}
	dur := if duration_us > 0.0 { duration_us } else { 0.0 }
	gb := if grid_blocks > 0 { grid_blocks } else { 0 }
	sms := if w.sm_count > 0 { w.sm_count } else { 128 }
	starved := gb > 0 && gb < (sms / 2)
	mut st := w.per_kernel[name]
	st.launches++
	st.total_us += dur
	if dur > st.max_us {
		st.max_us = dur
	}
	st.total_grid_blocks += u64(gb)
	if starved {
		st.sm_starved_launches++
		w.sm_starved_total++
	}
	w.per_kernel[name] = st
}

// reset clears all coarse and per-kernel coverage counters (/debug/kernel-coverage/reset).
pub fn (mut w KernelCoverageWatchdog) reset() {
	w.mu.@lock()
	defer {
		w.mu.unlock()
	}
	w.graph_hits = 0
	w.graph_misses = 0
	w.eager_fallbacks = 0
	w.vision_calls = 0
	w.disk_restores = 0
	w.faulted_jobs = 0
	w.sm_starved_total = 0
	w.per_kernel.clear()
}

fn (w &KernelCoverageWatchdog) status_locked() string {
	if w.faulted_jobs > 0 {
		return 'warn'
	}
	total_steps := w.graph_hits + w.graph_misses + w.eager_fallbacks
	if total_steps > 0 && w.eager_fallbacks > w.graph_hits {
		return 'warn'
	}
	if w.sm_starved_total > 0 {
		mut total_k := u64(0)
		for _, st in w.per_kernel {
			total_k += st.launches
		}
		if total_k > 0 && w.sm_starved_total * 2 > total_k {
			return 'warn'
		}
	}
	return 'ok'
}

pub fn (w &KernelCoverageWatchdog) status() string {
	mut m := unsafe { w }
	m.mu.@lock()
	defer {
		m.mu.unlock()
	}
	return w.status_locked()
}

pub fn (w &KernelCoverageWatchdog) to_json() string {
	mut m := unsafe { w }
	m.mu.@lock()
	defer {
		m.mu.unlock()
	}
	tot_g := w.graph_hits + w.graph_misses
	hit_rate := if tot_g > 0 { f64(w.graph_hits) / f64(tot_g) } else { 0.0 }
	return '{"status":"${w.status_locked()}","graph_hits":${w.graph_hits},"graph_misses":${w.graph_misses},"graph_hit_rate":${hit_rate:.4f},"eager_fallbacks":${w.eager_fallbacks},"vision_calls":${w.vision_calls},"disk_restores":${w.disk_restores},"faulted_jobs":${w.faulted_jobs}}'
}

pub fn (w &KernelCoverageWatchdog) to_detailed_json() string {
	mut m := unsafe { w }
	m.mu.@lock()
	defer {
		m.mu.unlock()
	}
	tot_g := w.graph_hits + w.graph_misses
	hit_rate := if tot_g > 0 { f64(w.graph_hits) / f64(tot_g) } else { 0.0 }
	mut keys := w.per_kernel.keys()
	keys.sort()
	mut sb := strings.new_builder(512)
	sb.write_string('{"status":"${w.status_locked()}","graph_hits":${w.graph_hits},"graph_misses":${w.graph_misses},"graph_hit_rate":${hit_rate:.4f},"eager_fallbacks":${w.eager_fallbacks},"vision_calls":${w.vision_calls},"disk_restores":${w.disk_restores},"faulted_jobs":${w.faulted_jobs},"sm_count":${w.sm_count},"sm_starved_total":${w.sm_starved_total},"per_kernel":{')
	for i, k in keys {
		if i > 0 {
			sb.write_u8(`,`)
		}
		st := w.per_kernel[k]
		avg_us := if st.launches > 0 { st.total_us / f64(st.launches) } else { 0.0 }
		sb.write_string('"${k}":{"launches":${st.launches},"avg_us":${avg_us:.2f},"max_us":${st.max_us:.2f},"sm_starved":${st.sm_starved_launches}}')
	}
	sb.write_string('}}')
	return sb.str()
}

fn dl_rtld_noload() int {
	$if linux {
		return int(C.RTLD_NOLOAD)
	}
	return 0
}

pub const rtld_lazy_flag = int(C.RTLD_LAZY)
pub const rtld_local_flag = int(C.RTLD_LOCAL)
pub const rtld_noload_flag = dl_rtld_noload()

pub fn dlopen(filename string, flags int) voidptr {
	return C.dlopen(&char(filename.str), flags)
}

pub fn dlsym(handle voidptr, symbol string) voidptr {
	return C.dlsym(handle, &char(symbol.str))
}

pub fn dlclose(handle voidptr) int {
	return C.dlclose(handle)
}

pub fn chmod(path string, mode u32) int {
	return C.chmod(&char(path.str), mode)
}

pub fn geteuid() u32 {
	return u32(C.geteuid())
}
