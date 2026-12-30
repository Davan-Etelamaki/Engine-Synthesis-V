module infra

import json2
import math
import net.http
import os
import strings
import sync
import sync.stdatomic
import sys
import time

const live_trace_max_symbols = 4096
const live_trace_shard_count = 16
const live_trace_default_chunks = 64
const live_trace_default_chunk_cap = 64
const live_trace_default_span_cap = 4096
const live_trace_default_rewind_ns = u64(5_000)
const live_trace_default_window_ms = i64(60_000)
const live_trace_min_window_ms = i64(1_000)
const live_trace_max_window_ms = i64(86_400_000)
const live_trace_max_treemap_bytes = 16 * 1024 * 1024
const live_trace_treemap_path = '.v3cache/solution_graph_treemap.json'

const live_trace_chunk_empty = u64(0)
const live_trace_chunk_partial = u64(1)
const live_trace_chunk_full = u64(2)

struct TraceEncounter {
	sym_id int
	ts_ms  i64
}

pub struct LiveTraceCalibrationPoint {
pub:
	tsc_ns  u64
	wall_ns u64
}

pub struct LiveTraceCalibrationPair {
pub:
	start LiveTraceCalibrationPoint
	stop  LiveTraceCalibrationPoint
	valid bool
}

pub struct LiveTraceSpanRecord {
pub mut:
	sym_id      int
	tid         u64
	start_ns    u64
	duration_ns u64
}

struct SpanRingSlot {
mut:
	seq            u64
	orphan_counted u64
	sym_id         i32
	tid            u64
	start_ns       u64
	duration_ns    u64
}

struct LiveTraceAccountRow {
	id     int
	kind   string
	name   string
	count  int
	min_us f64
	med_us f64
	p90_us f64
	p99_us f64
	max_us f64
	sum_us f64
}

struct SpanInterval {
	start_ns u64
	end_ns   u64
}

struct LiveTraceAccountSummary {
	rows            []LiveTraceAccountRow
	total_spans     int
	wall_window_ns  u64
	attributed_ns   u64
	unattributed_ns u64
}

@[heap]
struct TraceChunk {
	cap int
mut:
	state     u64
	write_idx u64
	committed u64
	reserved  u64
	events    []TraceEncounter
}

struct TraceInternShard {
mut:
	mu      sync.RwMutex
	by_hash map[u64]int
	index   map[string]int
}

struct LiveTraceSymbolEntry {
mut:
	ready        u64
	id           int
	kind         string
	name         string
	hits         i64
	first_hit_ms i64
	last_hit_ms  i64
}

pub struct LiveTraceSnapshotEntry {
pub:
	id            int
	kind          string
	name          string
	hits          i64
	first_hit_ms  i64
	last_hit_ms   i64
	active_recent bool
}

pub struct LiveTraceSnapshot {
pub:
	total_symbols  int
	total_hits     i64
	dropped_events i64
	window_ms      i64
	mode           string
	entries        []LiveTraceSnapshotEntry
}

@[heap]
pub struct LiveTraceCollector {
pub:
	max_symbols int
	span_cap    int
pub mut:
	spans_enabled       u64
	rewind_threshold_ns u64
	drain_mu            sync.Mutex
mut:
	trace_overhead_ns_per_event u64
	next_sym_id                 u64
	dropped_events              u64
	rewound_spans               u64
	dropped_spans               u64
	symbols                     []LiveTraceSymbolEntry
	shards                      []TraceInternShard
	chunks                      []&TraceChunk
	span_head                   u64
	span_slots                  []SpanRingSlot
	record_rw                   sync.RwMutex
	freeze_mu                   sync.Mutex
	frozen                      u64
	freeze_tsc_ns               u64
	freeze_wall_ns              u64
	freeze_reason               string
	cal_seq                     u64
	cal_start_tsc_ns            u64
	cal_start_wall_ns           u64
	cal_stop_tsc_ns             u64
	cal_stop_wall_ns            u64
	orphan_spans_dropped        u64
}

fn calibrate_trace_overhead_ns() u64 {
	samples := 64
	mut probe := u64(1)
	_ = time.sys_mono_now()
	t0 := time.sys_mono_now()
	mut sink := u64(0)
	for _ in 0 .. samples {
		a := time.sys_mono_now()
		sink += stdatomic.load_u64(&probe)
		b := time.sys_mono_now()
		if b > a {
			sink ^= u64(b - a)
		}
	}
	t1 := time.sys_mono_now()
	if sink == u64(0xdead_beef_cafe_babe) {
		eprintln('[live_trace] calibration sentinel')
	}
	if t1 <= t0 {
		return u64(0)
	}
	return u64(t1 - t0) / u64(samples)
}

pub fn new_live_trace_collector() &LiveTraceCollector {
	return new_live_trace_collector_with_caps(live_trace_max_symbols, live_trace_default_chunks,
		live_trace_default_chunk_cap)
}

pub fn new_live_trace_collector_with_caps(max_symbols int, num_chunks int, chunk_cap int) &LiveTraceCollector {
	eff_syms := if max_symbols > 0 { max_symbols } else { 1 }
	eff_chunks := if num_chunks > 0 { num_chunks } else { 1 }
	eff_cap := if chunk_cap > 0 { chunk_cap } else { 1 }
	eff_span_cap := if live_trace_default_span_cap >= 2 { live_trace_default_span_cap } else { 2 }
	overhead_ns := calibrate_trace_overhead_ns()
	mut chunks := []&TraceChunk{cap: eff_chunks}
	for _ in 0 .. eff_chunks {
		chunks << &TraceChunk{
			cap:    eff_cap
			state:  live_trace_chunk_empty
			events: []TraceEncounter{len: eff_cap}
		}
	}
	p0 := sample_calibration_point()
	mut c := &LiveTraceCollector{
		max_symbols:                 eff_syms
		span_cap:                    eff_span_cap
		spans_enabled:               1
		rewind_threshold_ns:         live_trace_default_rewind_ns
		trace_overhead_ns_per_event: overhead_ns
		symbols:                     []LiveTraceSymbolEntry{len: eff_syms}
		shards:                      []TraceInternShard{len: live_trace_shard_count}
		chunks:                      chunks
		span_slots:                  []SpanRingSlot{len: eff_span_cap}
	}
	_ = c.pin_calibration_pair(p0, p0)
	return c
}

fn sample_calibration_point() LiveTraceCalibrationPoint {
	m0 := time.sys_mono_now()
	w0 := time.now().unix_nano()
	m1 := time.sys_mono_now()
	tsc0 := if m0 > 0 { u64(m0) } else { u64(0) }
	tsc1 := if m1 > 0 { u64(m1) } else { u64(0) }
	tsc := if tsc1 >= tsc0 { tsc0 + (tsc1 - tsc0) / 2 } else { tsc1 }
	wall := if w0 > 0 { u64(w0) } else { u64(0) }
	return LiveTraceCalibrationPoint{
		tsc_ns:  tsc
		wall_ns: wall
	}
}

fn sanitize_freeze_reason(reason string) string {
	trimmed := reason.trim_space()
	mut out := strings.new_builder(if trimmed.len < 64 { trimmed.len } else { 64 })
	for i := 0; i < trimmed.len && out.len < 64; i++ {
		ch := trimmed[i]
		if (ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) || (ch >= `0` && ch <= `9`)
			|| ch == `_` || ch == `-` || ch == `:` {
			out.write_u8(ch)
		}
	}
	res := out.str()
	return if res.len > 0 { res } else { 'trigger' }
}

// pin_calibration_pair pins a wraparound-safe <tsc, wall> start/stop pair
// outside the chunk/span rings. Returns false if frozen or non-monotonic.
pub fn (mut c LiveTraceCollector) pin_calibration_pair(start LiveTraceCalibrationPoint, stop LiveTraceCalibrationPoint) bool {
	if start.tsc_ns == 0 || stop.tsc_ns == 0 || stop.tsc_ns < start.tsc_ns
		|| stop.wall_ns < start.wall_ns {
		return false
	}
	c.freeze_mu.@lock()
	defer {
		c.freeze_mu.unlock()
	}
	if stdatomic.load_u64(&c.frozen) != 0 {
		return false
	}
	base_seq := stdatomic.load_u64(&c.cal_seq)
	odd := if (base_seq & 1) != 0 { base_seq } else { base_seq + 1 }
	stdatomic.store_u64(&c.cal_seq, odd)
	stdatomic.store_u64(&c.cal_start_tsc_ns, start.tsc_ns)
	stdatomic.store_u64(&c.cal_start_wall_ns, start.wall_ns)
	stdatomic.store_u64(&c.cal_stop_tsc_ns, stop.tsc_ns)
	stdatomic.store_u64(&c.cal_stop_wall_ns, stop.wall_ns)
	stdatomic.store_u64(&c.cal_seq, odd + 1)
	return true
}

// calibration_pair reads the pinned <tsc, wall> calibration pair tear-free.
pub fn (mut c LiveTraceCollector) calibration_pair() LiveTraceCalibrationPair {
	for attempt := 0; attempt < 1024; attempt++ {
		s1 := stdatomic.load_u64(&c.cal_seq)
		if s1 == 0 {
			return LiveTraceCalibrationPair{}
		}
		if (s1 & 1) != 0 {
			if (attempt & 0x3f) == 0x3f {
				_ = sys.sched_yield()
			}
			continue
		}
		st_tsc := stdatomic.load_u64(&c.cal_start_tsc_ns)
		st_wall := stdatomic.load_u64(&c.cal_start_wall_ns)
		sp_tsc := stdatomic.load_u64(&c.cal_stop_tsc_ns)
		sp_wall := stdatomic.load_u64(&c.cal_stop_wall_ns)
		s2 := stdatomic.load_u64(&c.cal_seq)
		if s1 == s2 {
			valid := st_tsc > 0 && sp_tsc >= st_tsc && sp_wall >= st_wall
			return LiveTraceCalibrationPair{
				start: LiveTraceCalibrationPoint{
					tsc_ns:  st_tsc
					wall_ns: st_wall
				}
				stop:  LiveTraceCalibrationPoint{
					tsc_ns:  sp_tsc
					wall_ns: sp_wall
				}
				valid: valid
			}
		}
	}
	return LiveTraceCalibrationPair{}
}

fn mul_u64_wide(a u64, b u64) (u64, u64) {
	a_lo := a & u64(0xffff_ffff)
	a_hi := a >> 32
	b_lo := b & u64(0xffff_ffff)
	b_hi := b >> 32
	p0 := a_lo * b_lo
	p1 := a_lo * b_hi
	p2 := a_hi * b_lo
	p3 := a_hi * b_hi
	mid := (p0 >> 32) + (p1 & u64(0xffff_ffff)) + (p2 & u64(0xffff_ffff))
	lo := (p0 & u64(0xffff_ffff)) | (mid << 32)
	hi := p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32)
	return hi, lo
}

fn mul_div_u64_exact(a u64, b u64, denom u64) (u64, bool) {
	if denom == 0 {
		return u64(0), false
	}
	hi, lo := mul_u64_wide(a, b)
	if hi >= denom {
		return u64(0), false
	}
	if hi == 0 {
		return lo / denom, true
	}
	mut rem := hi
	mut quot := u64(0)
	for bit := 63; bit >= 0; bit-- {
		carry := (rem >> 63) != 0
		rem = (rem << 1) | ((lo >> u64(bit)) & u64(1))
		if carry || rem >= denom {
			rem -= denom
			quot |= u64(1) << u64(bit)
		}
	}
	return quot, true
}

// map_tsc_to_wall_ns converts a monotonic TSC timestamp to wall-clock ns using
// exact 128-bit checked affine interpolation over the pinned calibration pair.
pub fn (p LiveTraceCalibrationPair) map_tsc_to_wall_ns(tsc_ns u64) (u64, bool) {
	if !p.valid || p.start.tsc_ns == 0 || p.stop.tsc_ns < p.start.tsc_ns
		|| p.stop.wall_ns < p.start.wall_ns || tsc_ns < p.start.tsc_ns {
		return u64(0), false
	}
	span_tsc := p.stop.tsc_ns - p.start.tsc_ns
	if span_tsc == 0 {
		if tsc_ns != p.start.tsc_ns {
			return u64(0), false
		}
		return p.start.wall_ns, true
	}
	span_wall := p.stop.wall_ns - p.start.wall_ns
	if span_wall == 0 {
		return u64(0), false
	}
	dt := tsc_ns - p.start.tsc_ns
	delta_wall, ok := mul_div_u64_exact(dt, span_wall, span_tsc)
	if !ok || p.start.wall_ns > max_u64 - delta_wall {
		return u64(0), false
	}
	return p.start.wall_ns + delta_wall, true
}

// is_frozen reports whether the flight-recorder is currently frozen on a trigger.
pub fn (mut c LiveTraceCollector) is_frozen() bool {
	return stdatomic.load_u64(&c.frozen) != 0
}

// freeze_on_trigger freezes span/hit recording and pins stop calibration so
// post-trigger latency-spike or OOM history is preserved without overwrite.
pub fn (mut c LiveTraceCollector) freeze_on_trigger(reason string) bool {
	now := sample_calibration_point()
	clean_reason := sanitize_freeze_reason(reason)
	c.record_rw.@lock()
	defer {
		c.record_rw.unlock()
	}
	c.freeze_mu.@lock()
	defer {
		c.freeze_mu.unlock()
	}
	if stdatomic.load_u64(&c.frozen) != 0 {
		return false
	}
	st_tsc := stdatomic.load_u64(&c.cal_start_tsc_ns)
	st_wall := stdatomic.load_u64(&c.cal_start_wall_ns)
	if st_tsc > 0 && now.tsc_ns >= st_tsc && now.wall_ns >= st_wall {
		base_seq := stdatomic.load_u64(&c.cal_seq)
		odd := if (base_seq & 1) != 0 { base_seq } else { base_seq + 1 }
		stdatomic.store_u64(&c.cal_seq, odd)
		stdatomic.store_u64(&c.cal_stop_tsc_ns, now.tsc_ns)
		stdatomic.store_u64(&c.cal_stop_wall_ns, now.wall_ns)
		stdatomic.store_u64(&c.cal_seq, odd + 1)
	}
	c.freeze_reason = clean_reason
	stdatomic.store_u64(&c.freeze_tsc_ns, now.tsc_ns)
	stdatomic.store_u64(&c.freeze_wall_ns, now.wall_ns)
	stdatomic.store_u64(&c.frozen, 1)
	return true
}

// unfreeze clears the trigger-freeze state so ring/chunk recording resumes.
pub fn (mut c LiveTraceCollector) unfreeze() bool {
	c.freeze_mu.@lock()
	defer {
		c.freeze_mu.unlock()
	}
	if stdatomic.load_u64(&c.frozen) == 0 {
		return false
	}
	c.freeze_reason = ''
	stdatomic.store_u64(&c.freeze_tsc_ns, 0)
	stdatomic.store_u64(&c.freeze_wall_ns, 0)
	stdatomic.store_u64(&c.frozen, 0)
	return true
}

fn (c &LiveTraceCollector) is_named_ready_symbol(sym_id int) bool {
	if sym_id < 0 || sym_id >= c.symbols.len {
		return false
	}
	if stdatomic.load_u64(&c.symbols[sym_id].ready) == 0 {
		return false
	}
	return c.symbols[sym_id].kind.trim_space().len > 0
		&& c.symbols[sym_id].name.trim_space().len > 0
}

fn format_calibration_json(p LiveTraceCalibrationPair) string {
	return '{"start_tsc_ns":${p.start.tsc_ns},"start_wall_ns":${p.start.wall_ns},"stop_tsc_ns":${p.stop.tsc_ns},"stop_wall_ns":${p.stop.wall_ns},"valid":${p.valid}}'
}

fn live_trace_mix_u64(x u64) u64 {
	mut z := x + u64(0x9e3779b97f4a7c15)
	z = (z ^ (z >> 30)) * u64(0xbf58476d1ce4e5b9)
	z = (z ^ (z >> 27)) * u64(0x94d049bb133111eb)
	return z ^ (z >> 31)
}

fn live_trace_fnv1a_pair(k string, n string) u64 {
	mut h := u64(14695981039346656037)
	for i := 0; i < k.len; i++ {
		h ^= u64(k[i])
		h *= u64(1099511628211)
	}
	h ^= u64(0x1f)
	h *= u64(1099511628211)
	for i := 0; i < n.len; i++ {
		h ^= u64(n[i])
		h *= u64(1099511628211)
	}
	return h
}

// intern_symbol lazily maps each first-seen (kind, name) pair to a dense
// integer ID in [0, max_symbols). Returns -1 if inputs are empty or full.
// Fast-path hashes (k, n) directly without allocating a temporary '${k}\x1f${n}' string.
pub fn (mut c LiveTraceCollector) intern_symbol(kind string, name string) int {
	k := kind.trim_space()
	n := name.trim_space()
	if k.len == 0 || n.len == 0 {
		return -1
	}
	pair_hash := live_trace_fnv1a_pair(k, n)
	shard_idx := int(pair_hash & u64(live_trace_shard_count - 1))
	c.shards[shard_idx].mu.rlock()
	if fast_id := c.shards[shard_idx].by_hash[pair_hash] {
		if fast_id >= 0 && fast_id < c.symbols.len
			&& stdatomic.load_u64(&c.symbols[fast_id].ready) != 0
			&& c.symbols[fast_id].kind == k && c.symbols[fast_id].name == n {
			c.shards[shard_idx].mu.runlock()
			return fast_id
		}
	}
	c.shards[shard_idx].mu.runlock()

	key := '${k}\x1f${n}'
	c.shards[shard_idx].mu.rlock()
	if existing := c.shards[shard_idx].index[key] {
		c.shards[shard_idx].mu.runlock()
		return existing
	}
	c.shards[shard_idx].mu.runlock()

	c.shards[shard_idx].mu.@lock()
	if existing := c.shards[shard_idx].index[key] {
		c.shards[shard_idx].mu.unlock()
		return existing
	}
	mut allocated := -1
	for {
		cur := stdatomic.load_u64(&c.next_sym_id)
		if cur >= u64(c.max_symbols) {
			break
		}
		if stdatomic.compare_and_swap_u64(&c.next_sym_id, cur, cur + 1) {
			allocated = int(cur)
			break
		}
	}
	if allocated < 0 {
		c.shards[shard_idx].mu.unlock()
		return -1
	}
	c.symbols[allocated].id = allocated
	c.symbols[allocated].kind = k
	c.symbols[allocated].name = n
	stdatomic.store_u64(&c.symbols[allocated].ready, 1)
	if pair_hash !in c.shards[shard_idx].by_hash {
		c.shards[shard_idx].by_hash[pair_hash] = allocated
	}
	c.shards[shard_idx].index[key] = allocated
	c.shards[shard_idx].mu.unlock()
	return allocated
}

fn (mut c LiveTraceCollector) try_enqueue_once(sym_id int, ts_ms i64) bool {
	num_chunks := c.chunks.len
	// Hash pthread ID across chunks without thread-local storage or a shared active_chunk CAS cursor.
	base := int(live_trace_mix_u64(sys.current_thread_id()) % u64(num_chunks))
	for step := 0; step < num_chunks; step++ {
		idx := (base + step) % num_chunks
		mut ch := c.chunks[idx]
		st := stdatomic.load_u64(&ch.state)
		if st == live_trace_chunk_full {
			continue
		}
		if st == live_trace_chunk_empty {
			stdatomic.compare_and_swap_u64(&ch.state, live_trace_chunk_empty,
				live_trace_chunk_partial)
			if stdatomic.load_u64(&ch.state) != live_trace_chunk_partial {
				continue
			}
		}
		slot := stdatomic.fetch_add_u64(&ch.write_idx, 1)
		if slot < u64(ch.cap) {
			ch.events[int(slot)] = TraceEncounter{
				sym_id: sym_id
				ts_ms:  ts_ms
			}
			// Re-check empty in case a concurrent drain reset state between our check and reservation.
			if stdatomic.load_u64(&ch.state) == live_trace_chunk_empty {
				stdatomic.compare_and_swap_u64(&ch.state, live_trace_chunk_empty,
					live_trace_chunk_partial)
			}
			done := stdatomic.fetch_add_u64(&ch.committed, 1) + 1
			if done >= u64(ch.cap) {
				stdatomic.compare_and_swap_u64(&ch.state, live_trace_chunk_partial,
					live_trace_chunk_full)
			}
			return true
		}
	}
	return false
}

fn (mut c LiveTraceCollector) enqueue_encounter(sym_id int, ts_ms i64) bool {
	if stdatomic.load_u64(&c.frozen) != 0 {
		stdatomic.fetch_add_u64(&c.dropped_events, 1)
		return false
	}
	c.record_rw.rlock()
	defer {
		c.record_rw.runlock()
	}
	if stdatomic.load_u64(&c.frozen) != 0 {
		stdatomic.fetch_add_u64(&c.dropped_events, 1)
		return false
	}
	if c.chunks.len <= 0 {
		stdatomic.fetch_add_u64(&c.dropped_events, 1)
		return false
	}
	if c.try_enqueue_once(sym_id, ts_ms) {
		return true
	}
	// Auto-drain full chunks non-blockingly on backpressure so chunks never stay
	// permanently saturated when /v1/admin/trace/activity is not polled.
	if c.drain_mu.try_lock() {
		c.drain_chunks_locked()
		c.drain_mu.unlock()
		if c.try_enqueue_once(sym_id, ts_ms) {
			return true
		}
	}
	stdatomic.fetch_add_u64(&c.dropped_events, 1)
	return false
}

pub fn (mut c LiveTraceCollector) record_hit_at(kind string, name string, ts_ms i64) bool {
	if stdatomic.load_u64(&c.spans_enabled) == 0 {
		return false
	}
	sym_id := c.intern_symbol(kind, name)
	if sym_id < 0 {
		stdatomic.fetch_add_u64(&c.dropped_events, 1)
		return false
	}
	return c.enqueue_encounter(sym_id, ts_ms)
}

pub fn (mut c LiveTraceCollector) record_hit(kind string, name string) {
	c.record_hit_at(kind, name, time.now().unix_milli())
}

fn (mut c LiveTraceCollector) drain_chunks_locked() {
	for _, mut ch in c.chunks {
		st := stdatomic.load_u64(&ch.state)
		if st == live_trace_chunk_empty {
			continue
		}
		prev_res := stdatomic.load_u64(&ch.reserved)
		mut reserved := int(prev_res)
		if st != live_trace_chunk_full || prev_res == 0 {
			for {
				cur_w := stdatomic.load_u64(&ch.write_idx)
				if cur_w >= u64(ch.cap) {
					reserved = ch.cap
					break
				}
				if stdatomic.compare_and_swap_u64(&ch.write_idx, cur_w, u64(ch.cap)) {
					reserved = int(cur_w)
					break
				}
			}
			stdatomic.store_u64(&ch.reserved, u64(reserved))
		}
		stdatomic.store_u64(&ch.state, live_trace_chunk_full)
		mut spins := 0
		for stdatomic.load_u64(&ch.committed) < u64(reserved) && spins < 50_000 {
			spins++
		}
		avail := int(stdatomic.load_u64(&ch.committed))
		if avail < reserved {
			// Leave the chunk in full state with reserved intact so writers skip it and
			// the next drain waits for the original reserved count instead of ch.cap.
			continue
		}
		for i := 0; i < reserved; i++ {
			ev := ch.events[i]
			if ev.sym_id >= 0 && ev.sym_id < c.symbols.len {
				mut sym := &c.symbols[ev.sym_id]
				sym.hits++
				if sym.first_hit_ms == 0 || ev.ts_ms < sym.first_hit_ms {
					sym.first_hit_ms = ev.ts_ms
				}
				if ev.ts_ms > sym.last_hit_ms {
					sym.last_hit_ms = ev.ts_ms
				}
			}
		}
		stdatomic.store_u64(&ch.reserved, 0)
		stdatomic.store_u64(&ch.committed, 0)
		stdatomic.store_u64(&ch.write_idx, 0)
		stdatomic.store_u64(&ch.state, live_trace_chunk_empty)
		// seq_cst re-check: if a writer reserved slot 0+ concurrently before state cleared,
		// re-mark partial so the next drain cannot strand that encounter.
		if stdatomic.load_u64(&ch.write_idx) > 0 {
			stdatomic.compare_and_swap_u64(&ch.state, live_trace_chunk_empty,
				live_trace_chunk_partial)
		}
	}
}

pub fn (mut c LiveTraceCollector) snapshot_activity_at(mode string, window_ms i64, now_ms i64) LiveTraceSnapshot {
	norm_mode := if mode.trim_space().to_lower() == 'recent' { 'recent' } else { 'all' }
	eff_win := if window_ms > 0 { window_ms } else { live_trace_default_window_ms }
	c.drain_mu.@lock()
	defer {
		c.drain_mu.unlock()
	}
	c.drain_chunks_locked()
	mut sym_count := int(stdatomic.load_u64(&c.next_sym_id))
	if sym_count > c.max_symbols {
		sym_count = c.max_symbols
	}
	cutoff := now_ms - eff_win
	mut total_hits := i64(0)
	mut entries := []LiveTraceSnapshotEntry{cap: sym_count}
	for i := 0; i < sym_count; i++ {
		if !c.is_named_ready_symbol(i) {
			continue
		}
		s := c.symbols[i]
		total_hits += s.hits
		is_recent := s.hits > 0 && s.last_hit_ms >= cutoff
		if norm_mode == 'recent' && !is_recent {
			continue
		}
		entries << LiveTraceSnapshotEntry{
			id:            s.id
			kind:          s.kind
			name:          s.name
			hits:          s.hits
			first_hit_ms:  s.first_hit_ms
			last_hit_ms:   s.last_hit_ms
			active_recent: is_recent
		}
	}
	return LiveTraceSnapshot{
		total_symbols:  sym_count
		total_hits:     total_hits
		dropped_events: i64(stdatomic.load_u64(&c.dropped_events))
		window_ms:      eff_win
		mode:           norm_mode
		entries:        entries
	}
}

fn (mut c LiveTraceCollector) snapshot_activity(mode string, window_ms i64) LiveTraceSnapshot {
	return c.snapshot_activity_at(mode, window_ms, time.now().unix_milli())
}

pub fn live_trace_record_hit(mut infra_st ServerInfraState, kind string, name string) {
	mut c := infra_st.live_trace
	c.record_hit(kind, name)
}

fn parse_trace_query_params(query map[string]string) (string, i64) {
	raw_mode := (query['mode'] or { 'all' }).trim_space().to_lower()
	mode := if raw_mode == 'recent' { 'recent' } else { 'all' }
	mut window_ms := live_trace_default_window_ms
	if raw_win := query['window_ms'] {
		parsed := raw_win.trim_space().i64()
		if parsed > 0 {
			if parsed < live_trace_min_window_ms {
				window_ms = live_trace_min_window_ms
			} else if parsed > live_trace_max_window_ms {
				window_ms = live_trace_max_window_ms
			} else {
				window_ms = parsed
			}
		}
	}
	return mode, window_ms
}

fn format_live_trace_snapshot_json(snap LiveTraceSnapshot) string {
	mut sb := strings.new_builder(256 + snap.entries.len * 96)
	sb.write_string('{"total_symbols":${snap.total_symbols},"total_hits":${snap.total_hits},"dropped_events":${snap.dropped_events},"window_ms":${snap.window_ms},"mode":${jstr(snap.mode)},"entries":[')
	for i, e in snap.entries {
		if i > 0 {
			sb.write_u8(`,`)
		}
		sb.write_string('{"id":${e.id},"kind":${jstr(e.kind)},"name":${jstr(e.name)},"hits":${e.hits},"first_hit_ms":${e.first_hit_ms},"last_hit_ms":${e.last_hit_ms},"active_recent":${e.active_recent}}')
	}
	sb.write_string(']}')
	return sb.str()
}

pub fn build_trace_treemap_json(mut c LiveTraceCollector, treemap_path string, mode string, window_ms i64) string {
	snap := c.snapshot_activity('all', window_ms)
	norm_mode := if mode.trim_space().to_lower() == 'recent' { 'recent' } else { 'all' }
	if !os.is_file(treemap_path) || os.file_size(treemap_path) > u64(live_trace_max_treemap_bytes) {
		return '{"available":false,"reason":"treemap_not_generated","total_symbols":${snap.total_symbols},"total_hits":${snap.total_hits},"dropped_events":${snap.dropped_events},"window_ms":${snap.window_ms},"mode":${jstr(norm_mode)},"nodes":[]}'
	}
	raw := os.read_file(treemap_path) or {
		return '{"available":false,"reason":"treemap_not_generated","total_symbols":${snap.total_symbols},"total_hits":${snap.total_hits},"dropped_events":${snap.dropped_events},"window_ms":${snap.window_ms},"mode":${jstr(norm_mode)},"nodes":[]}'
	}
	parsed := json2.decode[json2.Any](raw) or {
		return '{"available":false,"reason":"treemap_invalid_json","total_symbols":${snap.total_symbols},"total_hits":${snap.total_hits},"dropped_events":${snap.dropped_events},"window_ms":${snap.window_ms},"mode":${jstr(norm_mode)},"nodes":[]}'
	}
	mut nodes_arr := []json2.Any{}
	if parsed is map[string]json2.Any {
		if nv := parsed['nodes'] {
			if nv is []json2.Any {
				nodes_arr = nv.clone()
			}
		}
	} else if parsed is []json2.Any {
		nodes_arr = parsed.clone()
	} else {
		return '{"available":false,"reason":"treemap_invalid_json","total_symbols":${snap.total_symbols},"total_hits":${snap.total_hits},"dropped_events":${snap.dropped_events},"window_ms":${snap.window_ms},"mode":${jstr(norm_mode)},"nodes":[]}'
	}
	mut by_name := map[string]LiveTraceSnapshotEntry{}
	mut by_kind_name := map[string]LiveTraceSnapshotEntry{}
	for e in snap.entries {
		by_name[e.name] = e
		by_kind_name['${e.kind}:${e.name}'] = e
	}
	mut enriched := []json2.Any{cap: nodes_arr.len}
	for item in nodes_arr {
		if item !is map[string]json2.Any {
			continue
		}
		mut node := item.as_map().clone()
		n_name := if v := node['name'] { v.str() } else { '' }
		n_kind := if v := node['kind'] { v.str() } else { '' }
		mut hit_count := i64(0)
		mut is_recent := false
		if n_kind.len > 0 && n_name.len > 0 {
			if matched := by_kind_name['${n_kind}:${n_name}'] {
				hit_count = matched.hits
				is_recent = matched.active_recent
			}
		}
		if hit_count == 0 && n_name.len > 0 {
			if matched := by_name[n_name] {
				hit_count = matched.hits
				is_recent = matched.active_recent
			}
		}
		node['hits'] = json2.Any(hit_count)
		node['active_recent'] = json2.Any(is_recent)
		enriched << json2.Any(node)
	}
	mut out := map[string]json2.Any{}
	out['available'] = json2.Any(true)
	out['total_symbols'] = json2.Any(snap.total_symbols)
	out['total_hits'] = json2.Any(snap.total_hits)
	out['dropped_events'] = json2.Any(snap.dropped_events)
	out['window_ms'] = json2.Any(snap.window_ms)
	out['mode'] = json2.Any(norm_mode)
	out['nodes'] = json2.Any(enriched)
	return out.str()
}

pub fn (mut infra_st ServerInfraState) handle_admin_trace_activity(req http.Request, query map[string]string) http.Response {
	if req.method != .get && req.method != .head {
		return err_resp(.method_not_allowed, 'GET or HEAD required on /v1/admin/trace/activity',
			'method_not_allowed')
	}
	mode, window_ms := parse_trace_query_params(query)
	mut c := infra_st.live_trace
	snap := c.snapshot_activity(mode, window_ms)
	return json_resp(.ok, format_live_trace_snapshot_json(snap))
}

pub fn (mut infra_st ServerInfraState) handle_admin_trace_treemap(req http.Request, query map[string]string) http.Response {
	if req.method != .get && req.method != .head {
		return err_resp(.method_not_allowed, 'GET or HEAD required on /v1/admin/trace/treemap',
			'method_not_allowed')
	}
	mode, window_ms := parse_trace_query_params(query)
	mut c := infra_st.live_trace
	return json_resp(.ok, build_trace_treemap_json(mut c, live_trace_treemap_path, mode,
		window_ms))
}

// ---------- Bounded Span Flight-Recorder with Short-Span Rewinding ----------

pub fn (mut c LiveTraceCollector) span_enter(kind string, name string, _tid u64) (int, u64) {
	if stdatomic.load_u64(&c.spans_enabled) == 0 {
		return -1, u64(0)
	}
	sym_id := c.intern_symbol(kind, name)
	if sym_id < 0 {
		stdatomic.fetch_add_u64(&c.dropped_events, 1)
		return -1, u64(0)
	}
	return sym_id, time.sys_mono_now()
}

pub fn (mut c LiveTraceCollector) span_record_window(span_id int, tid u64, start_ns u64, end_ns u64) bool {
	if stdatomic.load_u64(&c.frozen) != 0 {
		stdatomic.fetch_add_u64(&c.dropped_spans, 1)
		return false
	}
	if span_id < 0 || span_id >= c.symbols.len || start_ns == 0 || c.span_cap < 2
		|| c.span_slots.len < c.span_cap {
		return false
	}
	dur_ns := if end_ns > start_ns { end_ns - start_ns } else { u64(0) }
	thresh := stdatomic.load_u64(&c.rewind_threshold_ns)
	if dur_ns < thresh {
		stdatomic.fetch_add_u64(&c.rewound_spans, 1)
		return false
	}
	// Hold shared read lock so freeze_on_trigger drains in-flight writers before setting
	// frozen=1; span_head never advances for a dropped frozen span.
	c.record_rw.rlock()
	defer {
		c.record_rw.runlock()
	}
	if stdatomic.load_u64(&c.frozen) != 0 {
		stdatomic.fetch_add_u64(&c.dropped_spans, 1)
		return false
	}
	cap_u := u64(c.span_cap)
	ticket := stdatomic.fetch_add_u64(&c.span_head, 1)
	idx := int(ticket % cap_u)
	lap := (ticket / cap_u) + 1
	w_odd := lap * 2 - 1
	w_even := lap * 2
	mut slot := &c.span_slots[idx]
	mut spins := 0
	for {
		cur := stdatomic.load_u64(&slot.seq)
		// With span_cap >= 2 and u64 ticket, w_even = 2*lap stays strictly non-wrapping past 2^53 spans.
		if cur >= w_odd {
			// A newer lap already claimed or published this slot; drop without clobbering it.
			stdatomic.fetch_add_u64(&c.dropped_spans, 1)
			return false
		}
		if (cur & 1) != 0 {
			spins++
			if spins > 1_000_000 {
				stdatomic.fetch_add_u64(&c.dropped_spans, 1)
				return false
			}
			if (spins & 0x3f) == 0x3f {
				_ = sys.sched_yield()
			}
			continue
		}
		if stdatomic.compare_and_swap_u64(&slot.seq, cur, w_odd) {
			if cur > 0 {
				stdatomic.fetch_add_u64(&c.dropped_spans, 1)
			}
			stdatomic.store_i32(&slot.sym_id, i32(span_id))
			stdatomic.store_u64(&slot.tid, tid)
			stdatomic.store_u64(&slot.start_ns, start_ns)
			stdatomic.store_u64(&slot.duration_ns, dur_ns)
			stdatomic.store_u64(&slot.seq, w_even)
			return true
		}
	}
	return false
}

fn (mut c LiveTraceCollector) span_exit(span_id int, tid u64, start_ns u64) {
	if span_id < 0 || start_ns == 0 {
		return
	}
	c.span_record_window(span_id, tid, start_ns, time.sys_mono_now())
}

pub fn live_trace_span_enter(mut infra_st ServerInfraState, kind string, name string, tid u64) (int, u64) {
	mut c := infra_st.live_trace
	return c.span_enter(kind, name, tid)
}

pub fn live_trace_span_exit(mut infra_st ServerInfraState, span_id int, tid u64, start_ns u64) {
	if span_id < 0 || start_ns == 0 {
		return
	}
	mut c := infra_st.live_trace
	c.span_exit(span_id, tid, start_ns)
}

// snapshot_spans returns committed spans in ticket order (exact FIFO when quiescent;
// best-effort FIFO with torn-free atomic field reads and rare skips under live rollover).
pub fn (mut c LiveTraceCollector) snapshot_spans() []LiveTraceSpanRecord {
	if c.span_cap < 2 || c.span_slots.len < c.span_cap {
		return []LiveTraceSpanRecord{}
	}
	head := stdatomic.load_u64(&c.span_head)
	if head == 0 {
		return []LiveTraceSpanRecord{}
	}
	cap_u := u64(c.span_cap)
	count := if head < cap_u { head } else { cap_u }
	start_t := head - count
	mut out := []LiveTraceSpanRecord{cap: int(count)}
	for off := u64(0); off < count; off++ {
		idx := int((start_t + off) % cap_u)
		mut slot := &c.span_slots[idx]
		for attempt := 0; attempt < 1024; attempt++ {
			seq1 := stdatomic.load_u64(&slot.seq)
			if seq1 == 0 {
				break
			}
			if (seq1 & 1) != 0 {
				if (attempt & 0x3f) == 0x3f {
					_ = sys.sched_yield()
				}
				continue
			}
			rec := LiveTraceSpanRecord{
				sym_id:      int(stdatomic.load_i32(&slot.sym_id))
				tid:         stdatomic.load_u64(&slot.tid)
				start_ns:    stdatomic.load_u64(&slot.start_ns)
				duration_ns: stdatomic.load_u64(&slot.duration_ns)
			}
			seq2 := stdatomic.load_u64(&slot.seq)
			if seq1 == seq2 {
				if !c.is_named_ready_symbol(rec.sym_id) {
					prev_oc := stdatomic.load_u64(&slot.orphan_counted)
					if prev_oc < seq1 && stdatomic.compare_and_swap_u64(&slot.orphan_counted, prev_oc, seq1) {
						stdatomic.fetch_add_u64(&c.orphan_spans_dropped, 1)
					}
					break
				}
				out << rec
				break
			}
		}
	}
	return out
}

fn live_trace_percentile_us(sorted []f64, pct f64) f64 {
	if sorted.len == 0 {
		return 0.0
	}
	mut idx := int(math.ceil(pct * f64(sorted.len))) - 1
	if idx < 0 {
		idx = 0
	} else if idx >= sorted.len {
		idx = sorted.len - 1
	}
	return sorted[idx]
}

fn reconcile_span_wall_clock(spans []LiveTraceSpanRecord) (u64, u64, u64) {
	mut ivs := []SpanInterval{cap: spans.len}
	for sp in spans {
		if sp.start_ns == 0 {
			continue
		}
		end_ns := sp.start_ns + sp.duration_ns
		if end_ns < sp.start_ns {
			continue
		}
		ivs << SpanInterval{
			start_ns: sp.start_ns
			end_ns:   end_ns
		}
	}
	if ivs.len == 0 {
		return u64(0), u64(0), u64(0)
	}
	ivs.sort_with_compare(fn (a &SpanInterval, b &SpanInterval) int {
		if a.start_ns < b.start_ns {
			return -1
		}
		if a.start_ns > b.start_ns {
			return 1
		}
		if a.end_ns < b.end_ns {
			return -1
		}
		if a.end_ns > b.end_ns {
			return 1
		}
		return 0
	})
	min_start := ivs[0].start_ns
	mut max_end := ivs[0].end_ns
	mut cur_start := ivs[0].start_ns
	mut cur_end := ivs[0].end_ns
	mut attributed := u64(0)
	for i := 1; i < ivs.len; i++ {
		iv := ivs[i]
		if iv.end_ns > max_end {
			max_end = iv.end_ns
		}
		if iv.start_ns <= cur_end {
			if iv.end_ns > cur_end {
				cur_end = iv.end_ns
			}
		} else {
			attributed += cur_end - cur_start
			cur_start = iv.start_ns
			cur_end = iv.end_ns
		}
	}
	attributed += cur_end - cur_start
	wall := if max_end > min_start { max_end - min_start } else { u64(0) }
	unattributed := if wall > attributed { wall - attributed } else { u64(0) }
	return wall, attributed, unattributed
}

fn (mut c LiveTraceCollector) compute_account_summary(sort_by string, top int) LiveTraceAccountSummary {
	spans := c.snapshot_spans()
	wall_ns, attr_ns, unattr_ns := reconcile_span_wall_clock(spans)
	mut buckets := map[int][]f64{}
	for sp in spans {
		buckets[sp.sym_id] << f64(sp.duration_ns) / 1000.0
	}
	mut rows := []LiveTraceAccountRow{cap: buckets.len}
	for sym_id, raw_vals in buckets {
		if sym_id < 0 || sym_id >= c.symbols.len || stdatomic.load_u64(&c.symbols[sym_id].ready) == 0 {
			continue
		}
		mut vals := raw_vals.clone()
		vals.sort()
		mut sum_us := 0.0
		for v in vals {
			sum_us += v
		}
		rows << LiveTraceAccountRow{
			id:     sym_id
			kind:   c.symbols[sym_id].kind
			name:   c.symbols[sym_id].name
			count:  vals.len
			min_us: vals[0]
			med_us: live_trace_percentile_us(vals, 0.50)
			p90_us: live_trace_percentile_us(vals, 0.90)
			p99_us: live_trace_percentile_us(vals, 0.99)
			max_us: vals[vals.len - 1]
			sum_us: sum_us
		}
	}
	norm_sort := sort_by.trim_space().to_lower()
	rows.sort_with_compare(fn [norm_sort] (a &LiveTraceAccountRow, b &LiveTraceAccountRow) int {
		va, vb := match norm_sort {
			'count' { f64(a.count), f64(b.count) }
			'min', 'min_us' { a.min_us, b.min_us }
			'med', 'med_us', 'p50' { a.med_us, b.med_us }
			'p90', 'p90_us' { a.p90_us, b.p90_us }
			'max', 'max_us' { a.max_us, b.max_us }
			'sum', 'sum_us' { a.sum_us, b.sum_us }
			else { a.p99_us, b.p99_us }
		}
		if va > vb {
			return -1
		}
		if va < vb {
			return 1
		}
		return if a.id < b.id {
			-1
		} else if a.id > b.id {
			1
		} else {
			0
		}
	})
	eff_top := if top < 1 {
		30
	} else if top > 500 {
		500
	} else {
		top
	}
	if rows.len > eff_top {
		rows = rows[..eff_top].clone()
	}
	return LiveTraceAccountSummary{
		rows:            rows
		total_spans:     spans.len
		wall_window_ns:  wall_ns
		attributed_ns:   attr_ns
		unattributed_ns: unattr_ns
	}
}

pub fn (mut c LiveTraceCollector) build_account_json(sort_by string, top int) string {
	norm_sort := if sort_by.trim_space().len > 0 { sort_by.trim_space().to_lower() } else { 'p99' }
	eff_top := if top < 1 {
		30
	} else if top > 500 {
		500
	} else {
		top
	}
	sum := c.compute_account_summary(norm_sort, eff_top)
	enabled := stdatomic.load_u64(&c.spans_enabled) != 0
	thresh := stdatomic.load_u64(&c.rewind_threshold_ns)
	rewound := stdatomic.load_u64(&c.rewound_spans)
	dropped_spans := stdatomic.load_u64(&c.dropped_spans)
	orphan_spans := stdatomic.load_u64(&c.orphan_spans_dropped)
	overhead_ns := stdatomic.load_u64(&c.trace_overhead_ns_per_event)
	frozen := c.is_frozen()
	cal := c.calibration_pair()
	mut sb := strings.new_builder(320 + sum.rows.len * 128)
	sb.write_string('{"enabled":${enabled},"frozen":${frozen},"rewind_threshold_ns":${thresh},"rewound_spans":${rewound},"dropped_spans":${dropped_spans},"orphan_spans_dropped":${orphan_spans},"total_spans":${sum.total_spans},"trace_overhead_ns_per_event":${overhead_ns},"wall_window_ns":${sum.wall_window_ns},"attributed_ns":${sum.attributed_ns},"unattributed_ns":${sum.unattributed_ns},"calibration":${format_calibration_json(cal)},"sort":${jstr(norm_sort)},"top":${eff_top},"rows":[')
	for i, r in sum.rows {
		if i > 0 {
			sb.write_u8(`,`)
		}
		sb.write_string('{"id":${r.id},"kind":${jstr(r.kind)},"name":${jstr(r.name)},"count":${r.count},"min_us":${r.min_us:.3f},"med_us":${r.med_us:.3f},"p90_us":${r.p90_us:.3f},"p99_us":${r.p99_us:.3f},"max_us":${r.max_us:.3f},"sum_us":${r.sum_us:.3f}}')
	}
	sb.write_string(']}')
	return sb.str()
}

pub fn (mut c LiveTraceCollector) build_trace_event_export_json() string {
	spans := c.snapshot_spans()
	mut base_ns := u64(0)
	for sp in spans {
		if base_ns == 0 || sp.start_ns < base_ns {
			base_ns = sp.start_ns
		}
	}
	cal := c.calibration_pair()
	base_wall_ns, base_wall_ok := cal.map_tsc_to_wall_ns(base_ns)
	frozen := c.is_frozen()
	mut used_frames := map[int]bool{}
	mut sb := strings.new_builder(512 + spans.len * 128)
	sb.write_string('{"displayTimeUnit":"ns","frozen":${frozen},"base_wall_ns":${if base_wall_ok { base_wall_ns } else { u64(0) }},"calibration":${format_calibration_json(cal)},"traceEvents":[')
	mut emitted := 0
	for sp in spans {
		if sp.sym_id < 0 || sp.sym_id >= c.symbols.len
			|| stdatomic.load_u64(&c.symbols[sp.sym_id].ready) == 0 {
			continue
		}
		sym := c.symbols[sp.sym_id]
		used_frames[sp.sym_id] = true
		if emitted > 0 {
			sb.write_u8(`,`)
		}
		rel_us := f64(sp.start_ns - base_ns) / 1000.0
		dur_us := f64(sp.duration_ns) / 1000.0
		sb.write_string('{"name":${jstr(sym.name)},"cat":${jstr(sym.kind)},"ph":"X","pid":1,"tid":${sp.tid},"ts":${rel_us:.3f},"dur":${dur_us:.3f},"sf":"${sp.sym_id}"}')
		emitted++
	}
	sb.write_string('],"stackFrames":{')
	mut frame_ids := used_frames.keys()
	frame_ids.sort()
	for i, fid in frame_ids {
		if i > 0 {
			sb.write_u8(`,`)
		}
		sym := c.symbols[fid]
		sb.write_string('"${fid}":{"name":${jstr('${sym.kind}:${sym.name}')},"category":${jstr(sym.kind)}}')
	}
	sb.write_string('}}')
	return sb.str()
}

pub fn (mut c LiveTraceCollector) build_folded_export_text() string {
	spans := c.snapshot_spans()
	mut totals_ns := map[string]u64{}
	for sp in spans {
		if sp.sym_id < 0 || sp.sym_id >= c.symbols.len
			|| stdatomic.load_u64(&c.symbols[sp.sym_id].ready) == 0 {
			continue
		}
		sym := c.symbols[sp.sym_id]
		clean_kind := sym.kind.replace(';', '_').replace('\n', '_').replace(' ', '_')
		clean_name := sym.name.replace(';', '_').replace('\n', '_').replace(' ', '_')
		stack_key := 'thread_${sp.tid};${clean_kind}:${clean_name}'
		totals_ns[stack_key] = totals_ns[stack_key] + sp.duration_ns
	}
	mut keys := totals_ns.keys()
	keys.sort()
	mut sb := strings.new_builder(keys.len * 64)
	for k in keys {
		ns := totals_ns[k]
		mut us := ns / u64(1000)
		if us == 0 && ns > 0 {
			us = 1
		}
		sb.write_string('${k} ${us}\n')
	}
	return sb.str()
}

pub fn (mut c LiveTraceCollector) toggle_state_json() string {
	enabled := stdatomic.load_u64(&c.spans_enabled) != 0
	thresh := stdatomic.load_u64(&c.rewind_threshold_ns)
	rewound := stdatomic.load_u64(&c.rewound_spans)
	dropped_spans := stdatomic.load_u64(&c.dropped_spans)
	orphan_spans := stdatomic.load_u64(&c.orphan_spans_dropped)
	dropped := stdatomic.load_u64(&c.dropped_events)
	overhead_ns := stdatomic.load_u64(&c.trace_overhead_ns_per_event)
	c.freeze_mu.@lock()
	frozen := stdatomic.load_u64(&c.frozen) != 0
	reason := c.freeze_reason
	freeze_tsc := stdatomic.load_u64(&c.freeze_tsc_ns)
	freeze_wall := stdatomic.load_u64(&c.freeze_wall_ns)
	cal := c.calibration_pair()
	c.freeze_mu.unlock()
	return '{"enabled":${enabled},"frozen":${frozen},"freeze_reason":${jstr(reason)},"freeze_tsc_ns":${freeze_tsc},"freeze_wall_ns":${freeze_wall},"rewind_threshold_ns":${thresh},"rewound_spans":${rewound},"dropped_spans":${dropped_spans},"orphan_spans_dropped":${orphan_spans},"dropped_events":${dropped},"trace_overhead_ns_per_event":${overhead_ns},"calibration":${format_calibration_json(cal)}}'
}

pub fn (mut infra_st ServerInfraState) handle_admin_trace_account(req http.Request, query map[string]string) http.Response {
	if req.method != .get && req.method != .head {
		return err_resp(.method_not_allowed, 'GET or HEAD required on /v1/admin/trace/account',
			'method_not_allowed')
	}
	sort_by := query['sort'] or { 'p99' }
	top := (query['top'] or { '30' }).trim_space().int()
	mut c := infra_st.live_trace
	return json_resp(.ok, c.build_account_json(sort_by, top))
}

pub fn (mut infra_st ServerInfraState) handle_admin_trace_export(req http.Request, query map[string]string) http.Response {
	if req.method != .get && req.method != .head {
		return err_resp(.method_not_allowed, 'GET or HEAD required on /v1/admin/trace/export',
			'method_not_allowed')
	}
	fmt := (query['format'] or { 'trace_event' }).trim_space().to_lower()
	mut c := infra_st.live_trace
	if fmt == 'trace_event' {
		return json_resp(.ok, c.build_trace_event_export_json())
	}
	if fmt == 'folded' {
		mut hdr := http.new_header()
		hdr.set(.content_type, 'text/plain; charset=utf-8')
		return http.Response{
			status_code: 200
			status_msg:  'OK'
			header:      hdr
			body:        c.build_folded_export_text()
		}
	}
	return err_resp(.bad_request, 'Unsupported export format; expected trace_event or folded',
		'invalid_export_format')
}

pub fn (mut infra_st ServerInfraState) handle_admin_trace_toggle(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /v1/admin/trace/toggle',
			'method_not_allowed')
	}
	mut c := infra_st.live_trace
	body := req.data.trim_space()
	if body.len > 0 {
		m := decode_json_object(body) or {
			return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
		if en := m['enabled'] {
			val := if en.bool() { u64(1) } else { u64(0) }
			stdatomic.store_u64(&c.spans_enabled, val)
		}
		if thr := m['rewind_threshold_ns'] {
			parsed := thr.i64()
			if parsed < 0 {
				return err_resp(.bad_request, 'rewind_threshold_ns must be >= 0',
					'invalid_rewind_threshold_ns')
			}
			stdatomic.store_u64(&c.rewind_threshold_ns, u64(parsed))
		}
		mut has_freeze_reason := false
		mut freeze_reason := ''
		if r := m['freeze_reason'] {
			if r !is string {
				return err_resp(.bad_request, 'freeze_reason must be a string',
					'invalid_freeze_reason')
			}
			freeze_reason = r.str()
			has_freeze_reason = true
		}
		mut req_freeze := false
		mut req_unfreeze := false
		if fr := m['frozen'] {
			if fr !is bool {
				return err_resp(.bad_request, 'frozen must be a boolean', 'invalid_frozen')
			}
			if fr.bool() {
				req_freeze = true
			} else {
				req_unfreeze = true
			}
		}
		if req_freeze {
			reason := if has_freeze_reason && freeze_reason.trim_space().len > 0 {
				freeze_reason
			} else {
				'admin_toggle'
			}
			_ = c.freeze_on_trigger(reason)
		} else if req_unfreeze {
			_ = c.unfreeze()
		} else if has_freeze_reason && freeze_reason.trim_space().len > 0 {
			_ = c.freeze_on_trigger(freeze_reason)
		}
	}
	return json_resp(.ok, c.toggle_state_json())
}
