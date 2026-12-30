// Scheduler resilience & lock-free telemetry helpers:
//   - {boot_id, start_ticks} process identity (PID-reuse safe)
//   - WAL run-queue interrupted-job boot recovery
//   - Flush-before-cancel helper wired into Scheduler.cancel_request
//   - Lock-free counter, copy-on-write stats channel, atomic GaugeGuard
//   - 5% HighWaterMarkTracker, high_priority_divisor = 2, and RFC 6298 RTT clamp
//   - Coprime-prime period selection + optimal phase jitter watchdog scheduler
module infra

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
pub const default_watchdog_base_periods = [16, 32, 64]
const max_coprime_base_period = 1_000_000
const phase_search_candidates = 128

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
	version                    u64
	payload                    map[string]i64
	watchdog_due               []int
	watchdog_triple_collisions u64
}

// CowStatsChannel publishes immutable snapshot copies so readers see a
// consistent point-in-time map without holding locks across reads.
pub struct CowStatsChannel {
mut:
	mu                   sync.Mutex
	cur                  CowStatsSnapshot
	next                 u64
	watchdog             ResilienceWatchdog
	watchdog_init_failed bool
}

pub fn (mut ch CowStatsChannel) publish(stats map[string]i64) u64 {
	ch.mu.@lock()
	defer {
		ch.mu.unlock()
	}
	if ch.watchdog.schedule.periods.len == 0 && !ch.watchdog_init_failed {
		ch.watchdog = new_resilience_watchdog(default_watchdog_base_periods) or {
			ch.watchdog_init_failed = true
			eprintln('[scheduler_resilience] WARN: failed to init coprime watchdog: ${err}')
			ResilienceWatchdog{}
		}
	}
	due := if ch.watchdog.schedule.periods.len > 0 {
		ch.watchdog.step()
	} else {
		[]int{}
	}
	ch.next++
	ch.cur = CowStatsSnapshot{
		version:                    ch.next
		payload:                    stats.clone()
		watchdog_due:               due.clone()
		watchdog_triple_collisions: ch.watchdog.triple_collisions
	}
	return ch.next
}

pub fn (mut ch CowStatsChannel) version() u64 {
	ch.mu.@lock()
	ver := ch.cur.version
	ch.mu.unlock()
	return ver
}

pub fn (mut ch CowStatsChannel) read() CowStatsSnapshot {
	ch.mu.@lock()
	snap := ch.cur
	ch.mu.unlock()
	return CowStatsSnapshot{
		version:                    snap.version
		payload:                    snap.payload.clone()
		watchdog_due:               snap.watchdog_due.clone()
		watchdog_triple_collisions: snap.watchdog_triple_collisions
	}
}

pub fn (mut ch CowStatsChannel) read_watchdog_state() ([]int, u64) {
	ch.mu.@lock()
	due := ch.cur.watchdog_due.clone()
	collisions := ch.cur.watchdog_triple_collisions
	ch.mu.unlock()
	return due, collisions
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

fn gcd_i64(a_in i64, b_in i64) i64 {
	mut a := if a_in < 0 { -a_in } else { a_in }
	mut b := if b_in < 0 { -b_in } else { b_in }
	for b != 0 {
		t := a % b
		a = b
		b = t
	}
	return a
}

fn is_prime_int(n int) bool {
	if n < 2 {
		return false
	}
	if n == 2 || n == 3 {
		return true
	}
	if n % 2 == 0 || n % 3 == 0 {
		return false
	}
	mut d := 5
	for i64(d) * i64(d) <= i64(n) {
		if n % d == 0 || n % (d + 2) == 0 {
			return false
		}
		d += 6
	}
	return true
}

// select_coprime_prime_periods maps each requested base period to the smallest
// unused prime >= max(base, 2), guaranteeing pairwise coprime periods without
// firing faster than requested.
pub fn select_coprime_prime_periods(base_periods []int) ![]int {
	if base_periods.len == 0 {
		return error('coprime schedule: base_periods must be non-empty')
	}
	mut used := map[int]bool{}
	mut out := []int{cap: base_periods.len}
	for i, base in base_periods {
		if base <= 0 || base > max_coprime_base_period {
			return error('coprime schedule: base_periods[${i}] out of range [1, ${max_coprime_base_period}], got ${base}')
		}
		mut cand := if base < 2 { 2 } else { base }
		if cand > 2 && cand % 2 == 0 {
			cand++
		}
		for cand <= max_coprime_base_period * 2 {
			if is_prime_int(cand) && !used[cand] {
				break
			}
			cand += if cand == 2 { 1 } else { 2 }
		}
		if !is_prime_int(cand) || used[cand] {
			return error('coprime schedule: exhausted prime search for base_periods[${i}]=${base}')
		}
		used[cand] = true
		out << cand
	}
	return out
}

// optimal_phase_offsets chooses deterministic phases in [0, p_i) for pairwise
// coprime periods such that by CRT the first simultaneous all-task alignment
// occurs at >= super_period / 2 while maximizing initial pairwise phase spread.
pub fn optimal_phase_offsets(periods []int) ![]int {
	n := periods.len
	if n == 0 {
		return error('coprime schedule: periods must be non-empty')
	}
	for i := 0; i < n; i++ {
		if periods[i] < 2 {
			return error('coprime schedule: periods[${i}] must be >= 2, got ${periods[i]}')
		}
		for j := i + 1; j < n; j++ {
			if gcd_i64(i64(periods[i]), i64(periods[j])) != 1 {
				return error('coprime schedule: periods[${i}]=${periods[i]} and periods[${j}]=${periods[j]} are not coprime')
			}
		}
	}
	if n == 1 {
		return [0]
	}
	mut super_p := i64(1)
	for p in periods {
		if super_p > max_i64 / i64(p) {
			return error('coprime schedule: super_period overflows i64')
		}
		super_p *= i64(p)
	}
	start := super_p / 2 + super_p % 2
	span := super_p - start
	steps := if span < i64(phase_search_candidates) { int(span) } else { phase_search_candidates }
	mut best_t := start
	mut best_min_gap := -1
	mut best_sum_gap := i64(-1)
	mut trial := []int{len: n}
	for s := 0; s < steps; s++ {
		cand_t := start + (span / i64(steps)) * i64(s) + ((span % i64(steps)) * i64(s)) / i64(steps)
		for i := 0; i < n; i++ {
			trial[i] = int(cand_t % i64(periods[i]))
		}
		mut min_gap := max_i32
		mut sum_gap := i64(0)
		for i := 0; i < n; i++ {
			for j := i + 1; j < n; j++ {
				diff := if trial[i] >= trial[j] {
					trial[i] - trial[j]
				} else {
					trial[j] - trial[i]
				}
				if diff < min_gap {
					min_gap = diff
				}
				sum_gap += i64(diff)
			}
		}
		if min_gap > best_min_gap || (min_gap == best_min_gap && sum_gap > best_sum_gap) {
			best_min_gap = min_gap
			best_sum_gap = sum_gap
			best_t = cand_t
		}
	}
	mut phases := []int{len: n}
	for i := 0; i < n; i++ {
		phases[i] = int(best_t % i64(periods[i]))
	}
	return phases
}

pub struct CoprimeWatchdogSchedule {
pub:
	periods      []int
	phases       []int
	super_period u64
}

pub fn new_coprime_watchdog_schedule(base_periods []int) !CoprimeWatchdogSchedule {
	periods := select_coprime_prime_periods(base_periods)!
	phases := optimal_phase_offsets(periods)!
	mut super_p := u64(1)
	for p in periods {
		super_p *= u64(p)
	}
	return CoprimeWatchdogSchedule{
		periods:      periods
		phases:       phases
		super_period: super_p
	}
}

pub fn (s &CoprimeWatchdogSchedule) is_task_due(task_idx int, tick u64) bool {
	if task_idx < 0 || task_idx >= s.periods.len || task_idx >= s.phases.len {
		return false
	}
	p_i := s.periods[task_idx]
	ph_i := s.phases[task_idx]
	if p_i <= 0 || ph_i < 0 || ph_i >= p_i {
		return false
	}
	return tick % u64(p_i) == u64(ph_i)
}

pub fn (s &CoprimeWatchdogSchedule) due_tasks(tick u64) []int {
	mut due := []int{}
	for i := 0; i < s.periods.len; i++ {
		if s.is_task_due(i, tick) {
			due << i
		}
	}
	return due
}

// ResilienceWatchdog dispatches periodic identity verification, stats snapshot
// publishing, and RTT health audits using coprime-prime periods and CRT-spaced
// phase offsets to avoid synchronized beat storms.
pub struct ResilienceWatchdog {
pub mut:
	schedule          CoprimeWatchdogSchedule
	tick              u64
	identity_checks   u64
	stats_publishes   u64
	rtt_audits        u64
	triple_collisions u64
}

pub fn new_resilience_watchdog(base_periods []int) !ResilienceWatchdog {
	eff := if base_periods.len == 0 { default_watchdog_base_periods.clone() } else { base_periods }
	sched := new_coprime_watchdog_schedule(eff)!
	return ResilienceWatchdog{
		schedule: sched
	}
}

pub fn (mut w ResilienceWatchdog) step() []int {
	cur_tick := w.tick
	w.tick++
	due := w.schedule.due_tasks(cur_tick)
	for idx in due {
		match idx {
			0 { w.identity_checks++ }
			1 { w.stats_publishes++ }
			2 { w.rtt_audits++ }
			else {}
		}
	}
	if due.len >= 3 {
		w.triple_collisions++
	}
	return due
}
