module cuda

import contracts
import os
import strconv
import sync
import sys
import time

// Expand/Contract forwarding shim: Linux OS PSI/cgroup/meminfo/statvfs/GC and
// host RAM reservation accounting live in L1 `src/sys/hardware_resource_guard.v`.
// Retained here until unowned callers migrate to `sys` directly (see
// src/cuda/ffi.v, src/cuda/ffi_kernels.v, src/cuda/hardware_resource_guard_test.v,
// src/server/*, src/loader/*, src/kv/*, src/scheduler/*, src/main_bootstrap.v,
// src/substrate/substrate.v, and src/multimodal/vision_cache.v).
//
// GpuHealthProbe (migrated from legacy src/substrate/gpu_health.v, DEBT-EDGE-011)
// lives here so src/cuda/ stays at 22 production files and implements the pure-L0
// contracts.GpuHealthProbePort interface without any substrate -> cuda edge.

pub type HardwareBottleneckKind = sys.HardwareBottleneckKind
pub type GpuDeviceMemInfo = sys.GpuDeviceMemInfo
pub type PsiPressure = sys.PsiPressure
pub type HardwareResourceSnapshot = sys.HardwareResourceSnapshot

pub type GpuHealthStatus = contracts.GpuHealthStatus
pub type WatchdogAction = contracts.WatchdogAction
pub type FaultLogEntry = contracts.FaultLogEntry
pub type GpuHealthSnapshot = contracts.GpuHealthSnapshot

const max_u64_val = sys.max_u64_val
const g_host_ram_guard = sys.g_host_ram_guard

pub fn configure_host_ram_guard(reserve_mb int, limit_mb int) {
	sys.configure_host_ram_guard(reserve_mb, limit_mb)
}

pub fn host_ram_guard_stats() (u64, u64, u64) {
	return sys.host_ram_guard_stats()
}

fn track_pinned_alloc(ptr voidptr, bytes u64) {
	sys.track_pinned_alloc(ptr, bytes)
}

fn track_pinned_free(ptr voidptr) {
	sys.track_pinned_free(ptr)
}

pub fn probe_hardware_resources(disk_path string) HardwareResourceSnapshot {
	mut gpu_devs := []GpuDeviceMemInfo{}
	if is_cuda_enabled() && device_count() > 0 {
		dev_id := current_device() or {
			eprintln('[cuda] WARN: probe_hardware_resources current_device failed: ${err}')
			0
		}
		if free_b, total_b := mem_info_bytes() {
			gpu_devs << GpuDeviceMemInfo{
				device_id:   dev_id
				free_bytes:  free_b
				total_bytes: total_b
			}
		}
	}
	return sys.probe_hardware_resources_with_gpu(disk_path, gpu_devs)
}

pub fn guard_host_ram_alloc(bytes u64, purpose string) ! {
	sys.guard_host_ram_alloc(bytes, purpose)!
}

pub fn reserve_host_ram(bytes u64, purpose string) !u64 {
	return sys.reserve_host_ram(bytes, purpose)
}

pub fn release_host_ram_reservation(bytes u64) {
	sys.release_host_ram_reservation(bytes)
}

pub fn clamp_host_ram_budget_bytes(requested u64, purpose string) !u64 {
	return sys.clamp_host_ram_budget_bytes(requested, purpose)
}

// ============================================================================
// GPU Health Probe & Sticky-Fault Watchdog (DEBT-EDGE-011)
// ============================================================================

@[heap]
pub struct GpuHealthProbe {
mut:
	mu                      sync.Mutex
	interval_s              int  = 5
	stall_timeout_s         int  = 120
	exit_on_dead            bool = true
	fault_log_path          string
	last_probe_ns           i64
	last_activity_ns        i64
	last_stall_log_ns       i64
	last_stall_fatal_log_ns i64
	active_requests         int
	status                  GpuHealthStatus = .healthy
	sticky_fault_rc         int
	sticky_fault_reason     string
	probe_count             u64
	oom_count               u64
	stall_count             u64
	last_free_bytes         u64
	last_total_bytes        u64
}

pub fn is_sticky_cuda_error(rc int) bool {
	return rc in [
		30, // cudaErrorNoDevice / unavailable
		46, // cudaErrorDevicesUnavailable
		100, // cudaErrorNoDevice
		101, // cudaErrorInvalidDevice
		400, // cudaErrorInvalidResourceHandle
		700, // cudaErrorIllegalAddress
		702, // cudaErrorLaunchTimeout
		709, // cudaErrorContextIsDestroyed
		714, // cudaErrorECCUncorrectable
		715, // cudaErrorIllegalInstruction
		716, // cudaErrorMisalignedAddress
		719, // cudaErrorLaunchFailure
		804, // cudaErrorForwardCompatibility
		999, // cudaErrorUnknown
	]
}

pub fn classify_cuda_rc(rc int) GpuHealthStatus {
	if rc == 0 {
		return .healthy
	}
	if rc == 2 {
		// cudaErrorMemoryAllocation is transient OOM, not a poisoned CUDA context.
		return .oom_transient
	}
	if is_sticky_cuda_error(rc) {
		return .sticky_fault
	}
	return .unknown
}

pub fn parse_cuda_rc_from_err(err_msg string) int {
	if idx := err_msg.index('rc=') {
		tail := err_msg[idx + 3..]
		mut end := 0
		for end < tail.len {
			c := tail[end]
			if (c >= `0` && c <= `9`) || (end == 0 && c == `-`) {
				end++
			} else {
				break
			}
		}
		if end > 0 {
			return strconv.atoi(tail[..end]) or { -1 }
		}
	}
	low := err_msg.to_lower()
	if low.contains('illegal_address') || low.contains('illegal address') {
		return 700
	}
	if low.contains('ecc_uncorrectable') || low.contains('uncorrectable ecc') {
		return 714
	}
	if low.contains('device_lost') || low.contains('device lost') || low.contains('no cuda-capable device') {
		return 100
	}
	if low.contains('out of memory') || low.contains('oom') {
		return 2
	}
	return -1
}

pub fn append_fault_log(path string, entry FaultLogEntry) ! {
	if path.len == 0 {
		return
	}
	parent := os.dir(path)
	if parent != '.' && !os.is_dir(parent) {
		os.mkdir_all(parent)!
	}
	mut f := os.open_append(path)!
	defer {
		f.close()
	}
	f.writeln(entry.to_json_line())!
}

pub fn read_fault_log(path string) []string {
	if !os.is_file(path) {
		return []string{}
	}
	content := os.read_file(path) or { return []string{} }
	mut lines := []string{}
	for line in content.split_into_lines() {
		t := line.trim_space()
		if t.len > 0 {
			lines << t
		}
	}
	return lines
}

pub fn new_gpu_health_probe(interval_s int, stall_timeout_s int, exit_on_dead bool, fault_log_path string) &GpuHealthProbe {
	now := time.now().unix_nano()
	eff_interval := if interval_s > 0 { interval_s } else { 5 }
	eff_stall := if stall_timeout_s >= 0 { stall_timeout_s } else { 0 }
	return &GpuHealthProbe{
		interval_s:       eff_interval
		stall_timeout_s:  eff_stall
		exit_on_dead:     exit_on_dead
		fault_log_path:   fault_log_path
		last_probe_ns:    now
		last_activity_ns: now
		status:           .healthy
	}
}

// update_config atomically updates hot-reloadable probe settings on the live
// GpuHealthProbe without replacing the pointer or resetting health state.
pub fn (mut p GpuHealthProbe) update_config(interval_s int, stall_timeout_s int, exit_on_dead bool) {
	eff_interval := if interval_s > 0 { interval_s } else { 5 }
	eff_stall := if stall_timeout_s >= 0 { stall_timeout_s } else { 0 }
	p.mu.@lock()
	defer {
		p.mu.unlock()
	}
	p.interval_s = eff_interval
	p.stall_timeout_s = eff_stall
	p.exit_on_dead = exit_on_dead
}

pub fn (mut p GpuHealthProbe) record_activity() {
	now_ns := time.now().unix_nano()
	p.mu.@lock()
	defer {
		p.mu.unlock()
	}
	p.last_activity_ns = now_ns
	p.last_stall_fatal_log_ns = 0
	if p.status == .stalled {
		p.status = .healthy
		p.last_stall_log_ns = 0
	}
}

pub fn (mut p GpuHealthProbe) set_activity_ns(ts_ns i64) {
	p.mu.@lock()
	defer {
		p.mu.unlock()
	}
	p.last_activity_ns = ts_ns
}

pub fn (mut p GpuHealthProbe) set_active_requests(n int) {
	p.mu.@lock()
	defer {
		p.mu.unlock()
	}
	next := if n < 0 { 0 } else { n }
	if p.active_requests == 0 && next > 0 {
		p.last_activity_ns = time.now().unix_nano()
	}
	p.active_requests = next
}

fn (mut p GpuHealthProbe) log_fault_locked(kind string, rc int, detail string, action string) {
	if p.fault_log_path.len == 0 {
		return
	}
	entry := FaultLogEntry{
		ts_unix_ms: time.now().unix_milli()
		pid:        os.getpid()
		kind:       kind
		cuda_rc:    rc
		detail:     detail
		action:     action
	}
	append_fault_log(p.fault_log_path, entry) or {
		eprintln('[gpu-health] failed to append fault log ${p.fault_log_path}: ${err}')
	}
}

pub fn (mut p GpuHealthProbe) observe_cuda_rc(rc int, context string) GpuHealthStatus {
	p.mu.@lock()
	defer {
		p.mu.unlock()
	}
	p.probe_count++
	p.last_probe_ns = time.now().unix_nano()
	// Sticky CUDA faults never self-clear within the same process.
	if p.status == .sticky_fault {
		return .sticky_fault
	}
	cls := classify_cuda_rc(rc)
	match cls {
		.healthy {
			if p.status != .stalled {
				p.status = .healthy
			}
		}
		.oom_transient {
			p.oom_count++
			if p.status != .stalled {
				p.status = .oom_transient
			}
			p.log_fault_locked('cuda_oom', rc, context, 'warn_oom')
		}
		.sticky_fault {
			p.status = .sticky_fault
			p.sticky_fault_rc = rc
			p.sticky_fault_reason = if context.len > 0 {
				context
			} else {
				'sticky CUDA fault rc=${rc}'
			}
			action := if p.exit_on_dead { 'exit_if_gpu_dead' } else { 'mark_unhealthy' }
			p.log_fault_locked('cuda_sticky_fault', rc, p.sticky_fault_reason, action)
		}
		else {
			p.log_fault_locked('cuda_unknown_error', rc, context, 'observe')
		}
	}
	return p.status
}

pub fn (mut p GpuHealthProbe) probe_now() GpuHealthSnapshot {
	if is_cuda_enabled() {
		free_b, total_b := mem_info_bytes() or {
			rc := parse_cuda_rc_from_err(err.msg())
			_ = p.observe_cuda_rc(if rc > 0 { rc } else { 999 }, err.msg())
			return p.snapshot()
		}
		p.mu.@lock()
		p.last_free_bytes = free_b
		p.last_total_bytes = total_b
		p.mu.unlock()
		status := p.observe_cuda_rc(0, 'cudaMemGetInfo')
		mut snap := p.snapshot()
		if status == .sticky_fault && snap.healthy {
			snap = GpuHealthSnapshot{
				...snap
				status:      status
				healthy:     false
				http_status: 500
			}
		}
		return snap
	}
	p.mu.@lock()
	p.probe_count++
	p.last_probe_ns = time.now().unix_nano()
	p.mu.unlock()
	return p.snapshot()
}

pub fn (mut p GpuHealthProbe) check_stall_at(now_ns i64) bool {
	p.mu.@lock()
	defer {
		p.mu.unlock()
	}
	if p.stall_timeout_s <= 0 || p.active_requests <= 0 {
		return false
	}
	if p.status == .sticky_fault {
		return false
	}
	elapsed_ns := now_ns - p.last_activity_ns
	limit_ns := i64(p.stall_timeout_s) * 1_000_000_000
	if elapsed_ns >= limit_ns {
		if p.status != .stalled {
			p.status = .stalled
			p.stall_count++
			elapsed_s := elapsed_ns / 1_000_000_000
			p.log_fault_locked('gpu_stall', 0, 'engine stalled for ${elapsed_s}s with ${p.active_requests} active request(s)',
				'warn_stall')
		}
		return true
	}
	return false
}

const stall_log_interval_ns = i64(30) * 1_000_000_000

// check_stall_should_log_at evaluates stall state with edge-triggered initial
// reporting and a 30s rate limit while remaining stalled.
pub fn (mut p GpuHealthProbe) check_stall_should_log_at(now_ns i64) (bool, f64, int) {
	p.mu.@lock()
	defer {
		p.mu.unlock()
	}
	if p.stall_timeout_s <= 0 || p.active_requests <= 0 || p.status == .sticky_fault {
		return false, 0.0, p.active_requests
	}
	elapsed_ns := now_ns - p.last_activity_ns
	limit_ns := i64(p.stall_timeout_s) * 1_000_000_000
	if elapsed_ns < limit_ns {
		return false, 0.0, p.active_requests
	}
	elapsed_s := f64(elapsed_ns) / 1e9
	transitioned := p.status != .stalled
	if transitioned {
		p.status = .stalled
		p.stall_count++
		p.log_fault_locked('gpu_stall', 0, 'engine stalled for ${elapsed_ns / 1_000_000_000}s with ${p.active_requests} active request(s)',
			'warn_stall')
	}
	if transitioned || p.last_stall_log_ns == 0 || (now_ns - p.last_stall_log_ns) >= stall_log_interval_ns {
		p.last_stall_log_ns = now_ns
		return true, elapsed_s, p.active_requests
	}
	return false, elapsed_s, p.active_requests
}

pub fn (mut p GpuHealthProbe) check_stall_should_log() (bool, f64, int) {
	return p.check_stall_should_log_at(time.now().unix_nano())
}

pub fn (mut p GpuHealthProbe) check_stall() bool {
	return p.check_stall_at(time.now().unix_nano())
}

fn (p &GpuHealthProbe) stall_fatal_s_locked() i64 {
	if p.stall_timeout_s <= 0 {
		return 0
	}
	// Default fatal threshold is max(180s, stall_timeout_s * 3).
	// On V's 32-bit signed int, max stall_timeout_s * 3 is ~6.44e9s (~6.44e18 ns < max_i64).
	tripled := i64(p.stall_timeout_s) * 3
	return if tripled > 180 { tripled } else { i64(180) }
}

// check_stall_fatal_at reports whether an active request stall has exceeded the
// fatal auto-recovery threshold (max(180s, stall_timeout_s * 3)) with
// exit_on_dead enabled. Returns (is_fatal, elapsed_s, active_requests).
pub fn (mut p GpuHealthProbe) check_stall_fatal_at(now_ns i64) (bool, f64, int) {
	p.mu.@lock()
	defer {
		p.mu.unlock()
	}
	fatal_s := p.stall_fatal_s_locked()
	if fatal_s <= 0 || p.active_requests <= 0 || p.status == .sticky_fault {
		return false, 0.0, p.active_requests
	}
	if now_ns < p.last_activity_ns {
		return false, 0.0, p.active_requests
	}
	// Exact two's-complement unsigned difference handles all i64 pairs (including
	// negative last_activity_ns) without signed overflow or clamping.
	elapsed_u := u64(now_ns) - u64(p.last_activity_ns)
	elapsed_s := f64(elapsed_u) / 1e9
	fatal_ns := u64(fatal_s) * u64(1_000_000_000)
	if !p.exit_on_dead || elapsed_u < fatal_ns {
		return false, elapsed_s, p.active_requests
	}
	if p.status != .stalled {
		p.status = .stalled
		p.stall_count++
	}
	if p.last_stall_fatal_log_ns == 0 {
		p.last_stall_fatal_log_ns = now_ns
		p.log_fault_locked('gpu_stall_fatal', 0, 'engine stalled for ${elapsed_u / u64(1_000_000_000)}s (>= ${fatal_s}s fatal) with ${p.active_requests} active request(s)',
			'exit_on_stall_fatal')
	}
	return true, elapsed_s, p.active_requests
}

pub fn (mut p GpuHealthProbe) tick_if_due(now_ns i64) GpuHealthSnapshot {
	p.mu.@lock()
	due := (now_ns - p.last_probe_ns) >= i64(p.interval_s) * 1_000_000_000
	p.mu.unlock()
	if due {
		_ = p.probe_now()
		_ = p.check_stall_at(now_ns)
	}
	return p.snapshot()
}

pub fn (mut p GpuHealthProbe) snapshot() GpuHealthSnapshot {
	p.mu.@lock()
	defer {
		p.mu.unlock()
	}
	is_healthy := p.status == .healthy || p.status == .oom_transient
	return GpuHealthSnapshot{
		status:              p.status
		healthy:             is_healthy
		http_status:         if is_healthy { 200 } else { 500 }
		sticky_fault_rc:     p.sticky_fault_rc
		sticky_fault_reason: p.sticky_fault_reason
		probe_count:         p.probe_count
		oom_count:           p.oom_count
		stall_count:         p.stall_count
		last_free_bytes:     p.last_free_bytes
		last_total_bytes:    p.last_total_bytes
		last_probe_ns:       p.last_probe_ns
		last_activity_ns:    p.last_activity_ns
		active_requests:     p.active_requests
		exit_on_dead:        p.exit_on_dead
	}
}

pub fn (mut p GpuHealthProbe) evaluate_watchdog_action() WatchdogAction {
	snap := p.snapshot()
	return match snap.status {
		.sticky_fault {
			if snap.exit_on_dead { WatchdogAction.exit_gpu_dead } else { WatchdogAction.none }
		}
		.stalled {
			WatchdogAction.warn_stall
		}
		.oom_transient {
			WatchdogAction.warn_oom
		}
		else {
			WatchdogAction.none
		}
	}
}

pub fn (mut p GpuHealthProbe) should_exit_on_dead() bool {
	return p.evaluate_watchdog_action() == .exit_gpu_dead
}

pub fn (mut p GpuHealthProbe) exit_if_gpu_dead(exit_code int) bool {
	if !p.should_exit_on_dead() {
		return false
	}
	snap := p.snapshot()
	p.mu.@lock()
	p.log_fault_locked('watchdog_exit', snap.sticky_fault_rc, 'exiting process (code=${exit_code}): ${snap.sticky_fault_reason}',
		'exit_if_gpu_dead')
	p.mu.unlock()
	eprintln('[gpu-health] FATAL sticky CUDA fault rc=${snap.sticky_fault_rc} (${snap.sticky_fault_reason}); exiting with code ${exit_code}')
	exit(exit_code)
	return true
}
