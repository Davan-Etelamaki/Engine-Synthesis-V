module substrate

import cuda
import os
import strconv
import sync
import time

pub enum GpuHealthStatus {
	healthy
	oom_transient
	sticky_fault
	stalled
	unknown
}

pub enum WatchdogAction {
	none
	warn_oom
	warn_stall
	exit_gpu_dead
}

pub struct FaultLogEntry {
pub:
	ts_unix_ms i64
	pid        int
	kind       string
	cuda_rc    int
	detail     string
	action     string
}

pub struct GpuHealthSnapshot {
pub:
	status              GpuHealthStatus
	healthy             bool
	http_status         int
	sticky_fault_rc     int
	sticky_fault_reason string
	probe_count         u64
	oom_count           u64
	stall_count         u64
	last_free_bytes     u64
	last_total_bytes    u64
	last_probe_ns       i64
	last_activity_ns    i64
	active_requests     int
	exit_on_dead        bool
}

@[heap]
pub struct GpuHealthProbe {
mut:
	mu                  sync.Mutex
	interval_s          int  = 5
	stall_timeout_s     int  = 120
	exit_on_dead        bool = true
	fault_log_path      string
	last_probe_ns       i64
	last_activity_ns    i64
	active_requests     int
	status              GpuHealthStatus = .healthy
	sticky_fault_rc     int
	sticky_fault_reason string
	probe_count         u64
	oom_count           u64
	stall_count         u64
	last_free_bytes     u64
	last_total_bytes    u64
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

fn fault_jstr(s string) string {
	clean := s.replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n').replace('\r', '\\r').replace('\t', '\\t')
	return '"${clean}"'
}

pub fn (e FaultLogEntry) to_json_line() string {
	return '{"ts_unix_ms":${e.ts_unix_ms},"pid":${e.pid},"kind":${fault_jstr(e.kind)},"cuda_rc":${e.cuda_rc},"detail":${fault_jstr(e.detail)},"action":${fault_jstr(e.action)}}'
}

pub fn append_fault_log(path string, entry FaultLogEntry) ! {
	if path.len == 0 {
		return
	}
	parent := os.dir(path)
	if parent.len > 0 && parent != '.' && !os.is_dir(parent) {
		os.mkdir_all(parent)!
	}
	mut f := os.open_append(path)!
	defer {
		f.close()
	}
	f.writeln(entry.to_json_line())!
}

pub fn read_fault_log(path string) []string {
	if path.len == 0 || !os.is_file(path) {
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
	p.set_activity_ns(time.now().unix_nano())
	p.mu.@lock()
	defer {
		p.mu.unlock()
	}
	if p.status == .stalled {
		p.status = .healthy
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
	if cuda.is_cuda_enabled() {
		free_b, total_b := cuda.mem_info_bytes() or {
			rc := parse_cuda_rc_from_err(err.msg())
			_ = p.observe_cuda_rc(if rc > 0 { rc } else { 999 }, err.msg())
			return p.snapshot()
		}
		p.mu.@lock()
		p.last_free_bytes = free_b
		p.last_total_bytes = total_b
		p.mu.unlock()
		_ = p.observe_cuda_rc(0, 'cudaMemGetInfo')
		return p.snapshot()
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

pub fn (mut p GpuHealthProbe) check_stall() bool {
	return p.check_stall_at(time.now().unix_nano())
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

pub fn (s GpuHealthSnapshot) to_json() string {
	st := match s.status {
		.healthy { 'healthy' }
		.oom_transient { 'oom_transient' }
		.sticky_fault { 'sticky_fault' }
		.stalled { 'stalled' }
		.unknown { 'unknown' }
	}
	return '{"status":"${st}","healthy":${s.healthy},"http_status":${s.http_status},"sticky_fault_rc":${s.sticky_fault_rc},"sticky_fault_reason":${fault_jstr(s.sticky_fault_reason)},"probe_count":${s.probe_count},"oom_count":${s.oom_count},"stall_count":${s.stall_count},"last_free_bytes":${s.last_free_bytes},"last_total_bytes":${s.last_total_bytes},"active_requests":${s.active_requests},"exit_on_dead":${s.exit_on_dead}}'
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
