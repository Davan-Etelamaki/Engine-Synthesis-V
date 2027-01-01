// Resilience telemetry hooks for OwnerLoop (active job gauge, admitted counter,
// KV high-water mark, RFC 6298 step RTT/RTO estimator, COW stats snapshot, and
// PID-reuse-safe process identity).
module core

import os
import scheduler.infra
import sys.telemetry

fn (mut o OwnerLoop) init_resilience() {
	o.proc_id = infra.read_proc_identity(os.getpid())
	o.step_rtt = infra.Rfc6298RttEstimator{}
}

fn (mut o OwnerLoop) verify_resilience_identity() {
	cur := infra.read_proc_identity(os.getpid())
	if !infra.proc_identity_matches(o.proc_id, cur) {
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
	rec := o.sched.recovery_stats()
	free_unradix := if o.sched.pt != unsafe { nil } {
		free_pages_at_boundary_for_sched(o.sched.pt, o.sched.jobs)
	} else {
		0
	}
	ver := o.stats_ch.publish({
		'active_jobs':           o.active_jobs_gauge.current()
		'admitted_total':        o.admitted_total.load()
		'kv_hwm_pages':          i64(o.kv_hwm.mark)
		'kv_hwm_raised':         if hwm_raised { i64(1) } else { i64(0) }
		'step_rto_ms':           i64(rto_ms)
		'last_step_us':          o.budget.last_step_us
		'tail_steps_run':        i64(o.budget.tail_steps_run)
		'blocked_ticks':         i64(o.budget.blocked_ticks)
		'blocked_total_us':      o.budget.blocked_total_us
		'active_timeouts':       i64(o.active_timeouts())
		'suspended_turns':       i64(o.turn_ctrl.flushed_count)
		'dropped_stale_retries': i64(o.turn_ctrl.dropped_stale_retries_count)
		'gdn_milestones':        i64(o.sched.gdn_milestones.count())
		'recovery_faults':       i64(rec.total_faults)
		'recovery_quarantined':  i64(rec.quarantined_jobs)
		'free_pages_no_radix':   i64(free_unradix)
	})
	if ver == 0 {
		eprintln('[owner_loop] WARN: stats_ch.publish returned version 0')
		return
	}
	due, triple_collisions := o.stats_ch.read_watchdog_state()
	if 0 in due {
		o.verify_resilience_identity()
	}
	if due.len >= 3 {
		eprintln('[owner_loop] WARN: coprime watchdog triple-beat collision (total=${triple_collisions})')
	}
}

pub fn (mut o OwnerLoop) resilience_stats_version() u64 {
	return o.stats_ch.version()
}

pub fn (mut o OwnerLoop) resilience_stats_snapshot() infra.CowStatsSnapshot {
	return o.stats_ch.read()
}

pub fn (o &OwnerLoop) process_identity() infra.ProcIdentity {
	return o.proc_id
}

fn (mut o OwnerLoop) apply_ecu_action(act telemetry.EcuAction) bool {
	prev_level := o.ecu_last_action.throttle_level
	o.ecu_last_action = act
	unsafe {
		o.sched.ecu_chunk_scale = act.chunk_size_scale
		o.sched.ecu_max_batch = if act.throttle_level > 0 {
			act.target_max_batch
		} else {
			0
		}
	}
	return act.throttle_level != prev_level
}

fn (o &OwnerLoop) run_admit(ctx &StepCtx) []int {
	admit_cb := o.admit_fn
	if admit_cb == unsafe { nil } {
		return default_admit(ctx)
	}
	return admit_cb(ctx)
}
