module contracts

// Pure L0 GPU health port interface and immutable snapshot/fault-log DTOs shared
// across server, cuda, and main without upward or sideways dependencies.
// Zero C/FFI declarations, #flag directives, or OS I/O.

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

pub interface GpuHealthProbePort {
mut:
	update_config(interval_s int, stall_timeout_s int, exit_on_dead bool)
	record_activity()
	set_activity_ns(ts_ns i64)
	set_active_requests(n int)
	observe_cuda_rc(rc int, context string) GpuHealthStatus
	probe_now() GpuHealthSnapshot
	check_stall_at(now_ns i64) bool
	check_stall() bool
	tick_if_due(now_ns i64) GpuHealthSnapshot
	snapshot() GpuHealthSnapshot
	evaluate_watchdog_action() WatchdogAction
	should_exit_on_dead() bool
	exit_if_gpu_dead(exit_code int) bool
}

fn fault_jstr(s string) string {
	clean := s.replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n').replace('\r', '\\r').replace('\t', '\\t')
	return '"${clean}"'
}

pub fn (e FaultLogEntry) to_json_line() string {
	return '{"ts_unix_ms":${e.ts_unix_ms},"pid":${e.pid},"kind":${fault_jstr(e.kind)},"cuda_rc":${e.cuda_rc},"detail":${fault_jstr(e.detail)},"action":${fault_jstr(e.action)}}'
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
