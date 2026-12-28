// Scheduler resilience & lock-free telemetry helpers:
//   - {boot_id, start_ticks} process identity (PID-reuse safe)
//   - WAL run-queue interrupted-job boot recovery
//   - Flush-before-cancel helper wired into Scheduler.cancel_request
//   - Lock-free counter, copy-on-write stats channel, atomic GaugeGuard
//   - 5% HighWaterMarkTracker, high_priority_divisor = 2, and RFC 6298 RTT clamp
module scheduler

import math
import os
import strconv
import sync
import sync.stdatomic

pub const high_priority_divisor = 2
pub const hwm_delta_numerator = u64(20) // 1/20 == 5% hysteresis threshold
pub const rfc6298_default_min_ms = 20.0
pub const rfc6298_default_max_ms = 10_000.0
pub const rfc6298_default_gran_ms = 1.0

pub struct ProcIdentity {
pub:
	boot_id     string
	start_ticks u64
	valid       bool
}

// parse_proc_stat_start_ticks extracts field 22 (starttime in clock ticks) from
// a Linux /proc/<pid>/stat line. Uses the last ')' to stay safe when comm
// contains spaces or parentheses. Fails closed to (0, false).
pub fn parse_proc_stat_start_ticks(stat_line string) (u64, bool) {
	trimmed := stat_line.trim_space()
	rparen := trimmed.last_index(')') or { return 0, false }
	if rparen + 1 >= trimmed.len {
		return 0, false
	}
	rest := trimmed[rparen + 1..].trim_space()
	fields := rest.fields()
	// After 'pid (comm)', index 0 is field 3 (state), so index 19 is field 22 (starttime).
	if fields.len <= 19 {
		return 0, false
	}
	ticks := strconv.parse_uint(fields[19], 10, 64) or { return 0, false }
	if ticks == 0 {
		return 0, false
	}
	return ticks, true
}

// read_proc_identity returns {boot_id, start_ticks} for pid from /proc.
// Fails closed with valid=false if either file is missing or malformed.
pub fn read_proc_identity(pid int) ProcIdentity {
	if pid <= 0 {
		return ProcIdentity{}
	}
	boot_raw := os.read_file('/proc/sys/kernel/random/boot_id') or { return ProcIdentity{} }
	boot_id := boot_raw.trim_space()
	if boot_id.len == 0 {
		return ProcIdentity{}
	}
	stat_raw := os.read_file('/proc/${pid}/stat') or { return ProcIdentity{} }
	ticks, ok := parse_proc_stat_start_ticks(stat_raw)
	if !ok {
		return ProcIdentity{}
	}
	return ProcIdentity{
		boot_id:     boot_id
		start_ticks: ticks
		valid:       true
	}
}

pub fn proc_identity_matches(a ProcIdentity, b ProcIdentity) bool {
	if !a.valid || !b.valid {
		return false
	}
	return a.boot_id == b.boot_id && a.start_ticks == b.start_ticks
}

pub enum WalJobState {
	queued
	running
	completed
	cancelled
	interrupted
}

pub struct WalRunQueueEntry {
pub:
	job_id int
	state  WalJobState
}

// recover_interrupted_wal_jobs transitions every in-flight `running` entry to
// `interrupted` during boot replay so jobs are never silently dropped or
// double-executed.
pub fn recover_interrupted_wal_jobs(entries []WalRunQueueEntry) ([]WalRunQueueEntry, []int) {
	mut out := []WalRunQueueEntry{cap: entries.len}
	mut interrupted_ids := []int{}
	for e in entries {
		if e.state == .running {
			out << WalRunQueueEntry{
				job_id: e.job_id
				state:  .interrupted
			}
			interrupted_ids << e.job_id
		} else {
			out << e
		}
	}
	return out, interrupted_ids
}

// flush_before_cancel commits any queued disk persistence items before a
// cancelled job's state is released. Logs loudly if pending items remain.
fn (mut s Scheduler) flush_before_cancel(job_id int) int {
	if s.pending_disk_persists.len == 0 {
		return 0
	}
	flushed := s.flush_pending_disk_persistence(s.pending_disk_persists.len)
	if s.pending_disk_persists.len > 0 {
		eprintln('[scheduler] WARN: flush_before_cancel job=${job_id} left ${s.pending_disk_persists.len} pending disk persist item(s)')
	}
	return flushed
}

pub struct LockFreeCounter {
mut:
	value i64
}

pub fn (mut c LockFreeCounter) add(delta int) i64 {
	return stdatomic.add_i64(&c.value, delta)
}

pub fn (c &LockFreeCounter) load() i64 {
	return stdatomic.load_i64(&c.value)
}

pub struct CowStatsSnapshot {
pub:
	version u64
	payload map[string]i64
}

// CowStatsChannel publishes immutable snapshot copies so readers see a
// consistent point-in-time map without holding locks across reads.
pub struct CowStatsChannel {
mut:
	mu   sync.Mutex
	cur  CowStatsSnapshot
	next u64
}

pub fn (mut ch CowStatsChannel) publish(stats map[string]i64) u64 {
	ch.mu.@lock()
	defer {
		ch.mu.unlock()
	}
	ch.next++
	ch.cur = CowStatsSnapshot{
		version: ch.next
		payload: stats.clone()
	}
	return ch.next
}

pub fn (mut ch CowStatsChannel) read() CowStatsSnapshot {
	ch.mu.@lock()
	snap := ch.cur
	ch.mu.unlock()
	return CowStatsSnapshot{
		version: snap.version
		payload: snap.payload.clone()
	}
}

pub struct GaugeGuard {
mut:
	active i64
}

pub fn (mut g GaugeGuard) enter() i64 {
	return stdatomic.add_i64(&g.active, 1)
}

pub fn (mut g GaugeGuard) exit() i64 {
	for {
		cur := stdatomic.load_i64(&g.active)
		if cur <= 0 {
			return 0
		}
		// Compare-and-swap prevents underflow under concurrent exit calls.
		if stdatomic.compare_and_swap_u64(unsafe { &u64(&g.active) }, u64(cur), u64(cur - 1)) {
			return cur - 1
		}
	}
	return 0
}

pub fn (g &GaugeGuard) current() i64 {
	return stdatomic.load_i64(&g.active)
}

pub struct HighWaterMarkTracker {
pub mut:
	mark u64
}

// observe updates the high-water mark and returns true only when sample
// exceeds the existing mark by at least 5% (or initializes from 0).
pub fn (mut h HighWaterMarkTracker) observe(sample u64) bool {
	if h.mark == 0 {
		if sample == 0 {
			return false
		}
		h.mark = sample
		return true
	}
	if sample <= h.mark {
		return false
	}
	delta := sample - h.mark
	// Ceiling division avoids u64 overflow for values near max_u64.
	threshold := h.mark / hwm_delta_numerator + if h.mark % hwm_delta_numerator != 0 {
		u64(1)
	} else {
		u64(0)
	}
	if delta >= threshold {
		h.mark = sample
		return true
	}
	return false
}

pub fn effective_priority_cost(base_cost i64, high_priority bool) i64 {
	if base_cost <= 0 {
		return 0
	}
	if high_priority {
		return (base_cost + high_priority_divisor - 1) / high_priority_divisor
	}
	return base_cost
}

pub struct Rfc6298RttEstimator {
pub mut:
	initialized bool
	srtt_ms     f64
	rttvar_ms   f64
	rto_ms      f64
	min_rto_ms  f64 = rfc6298_default_min_ms
	max_rto_ms  f64 = rfc6298_default_max_ms
	gran_ms     f64 = rfc6298_default_gran_ms
}

fn clamp_rto_ms(raw f64, min_ms f64, max_ms f64) f64 {
	lo := if min_ms > 0.0 { min_ms } else { rfc6298_default_min_ms }
	hi := if max_ms >= lo { max_ms } else { lo }
	if math.is_nan(raw) || math.is_inf(raw, 0) {
		return hi
	}
	if raw < lo {
		return lo
	}
	if raw > hi {
		return hi
	}
	return raw
}

// observe applies RFC 6298 SRTT/RTTVAR smoothing and clamps RTO into [min_rto_ms, max_rto_ms].
// Rejects negative, NaN, or Inf samples fail-closed without mutating state.
pub fn (mut e Rfc6298RttEstimator) observe(sample_ms f64) !f64 {
	if math.is_nan(sample_ms) || math.is_inf(sample_ms, 0) || sample_ms < 0.0 {
		return error('rfc6298: invalid RTT sample ${sample_ms}')
	}
	if !e.initialized {
		e.srtt_ms = sample_ms
		e.rttvar_ms = sample_ms * 0.5
		e.initialized = true
	} else {
		e.rttvar_ms = 0.75 * e.rttvar_ms + 0.25 * math.abs(e.srtt_ms - sample_ms)
		e.srtt_ms = 0.875 * e.srtt_ms + 0.125 * sample_ms
	}
	four_var := 4.0 * e.rttvar_ms
	spread := if e.gran_ms > four_var { e.gran_ms } else { four_var }
	e.rto_ms = clamp_rto_ms(e.srtt_ms + spread, e.min_rto_ms, e.max_rto_ms)
	return e.rto_ms
}
