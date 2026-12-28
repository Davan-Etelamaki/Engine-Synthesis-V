// Resilience telemetry hooks for OwnerLoop (active job gauge, admitted counter,
// KV high-water mark, RFC 6298 step RTT/RTO estimator, COW stats snapshot, and
// PID-reuse-safe process identity).
module scheduler

import os

fn (mut o OwnerLoop) init_resilience() {
	o.proc_id = read_proc_identity(os.getpid())
	o.step_rtt = Rfc6298RttEstimator{}
}

fn (mut o OwnerLoop) verify_resilience_identity() {
	cur := read_proc_identity(os.getpid())
	if !proc_identity_matches(o.proc_id, cur) {
		eprintln('[owner_loop] WARN: process identity changed; refreshing {boot_id, start_ticks}')
		o.proc_id = cur
	}
}

fn (mut o OwnerLoop) record_resilience_admit() {
	active := o.active_jobs_gauge.enter()
	if active <= 0 {
		eprintln('[owner_loop] WARN: active_jobs_gauge non-positive after enter (${active})')
	}
	n := o.admitted_total.add(1)
	if n <= 0 {
		eprintln('[owner_loop] WARN: admitted_total counter non-positive (${n})')
	}
}

fn (mut o OwnerLoop) record_resilience_retire() {
	rem := o.active_jobs_gauge.exit()
	if rem < 0 {
		eprintln('[owner_loop] WARN: active_jobs_gauge negative after exit (${rem})')
	}
}

fn (mut o OwnerLoop) publish_resilience_stats(step_dur_ns i64, kv_used_pages u64) {
	hwm_raised := o.kv_hwm.observe(kv_used_pages)
	dur_ms := if step_dur_ns >= 0 { f64(step_dur_ns) / 1_000_000.0 } else { 0.0 }
	rto_ms := o.step_rtt.observe(dur_ms) or {
		eprintln('[owner_loop] WARN: rfc6298 RTT observe rejected sample: ${err}')
		o.step_rtt.max_rto_ms
	}
	ver := o.stats_ch.publish({
		'active_jobs':      o.active_jobs_gauge.current()
		'admitted_total':   o.admitted_total.load()
		'kv_hwm_pages':     i64(o.kv_hwm.mark)
		'kv_hwm_raised':    if hwm_raised { i64(1) } else { i64(0) }
		'step_rto_ms':      i64(rto_ms)
		'last_step_us':     o.budget.last_step_us
		'tail_steps_run':   i64(o.budget.tail_steps_run)
		'blocked_ticks':         i64(o.budget.blocked_ticks)
		'blocked_total_us':      o.budget.blocked_total_us
		'active_timeouts':       i64(o.active_timeouts())
		'suspended_turns':       i64(o.turn_ctrl.flushed_count)
		'dropped_stale_retries': i64(o.turn_ctrl.dropped_stale_retries_count)
	})
	if ver == 0 {
		eprintln('[owner_loop] WARN: stats_ch.publish returned version 0')
	}
}

pub fn (mut o OwnerLoop) resilience_stats_snapshot() CowStatsSnapshot {
	return o.stats_ch.read()
}

pub fn (o &OwnerLoop) process_identity() ProcIdentity {
	return o.proc_id
}
