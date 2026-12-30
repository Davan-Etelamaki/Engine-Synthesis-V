module storage

// 4-state parkable residency state machine with pin/unpin, restore, hysteresis,
// exact byte accounting, separate active vs parked registries, and race-free
// arm-before-scan `waiting_for_change` sweep suppression.
//
// Allowed state transitions:
//   resident          -> parkable          (pin_count == 0, hysteresis satisfied)
//   parkable          -> parked_compressed (hysteresis satisfied)
//   parkable          -> evicted           (pressure eviction)
//   parked_compressed -> evicted           (pressure eviction)
//   parkable          -> resident          (restore)
//   parked_compressed -> resident          (restore)
//   evicted           -> resident          (restore / reload)

pub enum ResidencyState {
	resident
	parkable
	parked_compressed
	evicted
}

pub struct ResidencyPolicy {
pub:
	high_water_bytes     u64 = u64(64 * 1024 * 1024)
	low_water_bytes      u64 = u64(48 * 1024 * 1024)
	max_parked_bytes     u64 = u64(256 * 1024 * 1024)
	barrier_bytes        u64 // soft barrier: shed new admissions; 0 = use high_water_bytes
	limit_bytes          u64 // hard limit: block all admissions & restores (OOM guard); 0 = unbounded
	poll_reserve_bytes   u64 // headroom withheld from readiness probes
	hysteresis_ticks     u64 = 4
	restore_cooldown     u64 = 8
}

pub enum QuotaVerdict {
	allow
	shed_barrier
	reject_limit
}

pub struct ResidencyEntry {
pub:
	id                   u64
	raw_bytes            u64
pub mut:
	state                ResidencyState = .resident
	compressed_bytes     u64
	pin_count            u32
	last_access_tick     u64
	last_transition_tick u64
	restores             u64
}

pub struct ResidencySweepResult {
pub:
	suppressed        bool
	marked_parkable   int
	parked_compressed int
	evicted           int
	unavailable       int
	resident_bytes    u64
	parkable_bytes    u64
	parked_bytes      u64
}

pub struct ResidencyStats {
pub:
	total_entries         int
	resident_count        int
	parkable_count        int
	parked_count          int
	evicted_count         int
	resident_bytes        u64
	parkable_bytes        u64
	parked_raw_bytes      u64
	parked_compressed_bytes u64
	evicted_raw_bytes     u64
	total_transitions     u64
	total_restores        u64
	suppressed_sweeps     u64
	waiting_for_change    bool
}

pub struct ParkableResidencyMachine {
pub:
	policy ResidencyPolicy
pub mut:
	entries                 map[u64]ResidencyEntry
	resident_ids            map[u64]bool
	parkable_ids            map[u64]bool
	parked_ids              map[u64]bool
	evicted_ids             map[u64]bool
	resident_bytes          u64
	parkable_bytes          u64
	parked_raw_bytes        u64
	parked_compressed_bytes u64
	evicted_raw_bytes       u64
	total_transitions       u64
	total_restores          u64
	suppressed_sweeps       u64
	waiting_for_change      bool
	next_eligible_tick      u64
}

pub fn new_parkable_residency_machine(policy ResidencyPolicy) ParkableResidencyMachine {
	mut eff := policy
	bb := if eff.barrier_bytes > 0 && eff.limit_bytes > 0 && eff.barrier_bytes > eff.limit_bytes { eff.limit_bytes } else { eff.barrier_bytes }
	mut lw := if eff.low_water_bytes > eff.high_water_bytes { eff.high_water_bytes } else { eff.low_water_bytes }
	if bb > 0 && lw > bb { lw = bb }
	if lw != eff.low_water_bytes || bb != eff.barrier_bytes {
		eff = ResidencyPolicy{
			...eff
			low_water_bytes: lw
			barrier_bytes:   bb
		}
	}
	return ParkableResidencyMachine{
		policy:       eff
		entries:      map[u64]ResidencyEntry{}
		resident_ids: map[u64]bool{}
		parkable_ids: map[u64]bool{}
		parked_ids:   map[u64]bool{}
		evicted_ids:  map[u64]bool{}
	}
}

@[inline]
fn sat_sub(a u64, b u64) u64 {
	return if a >= b { a - b } else { u64(0) }
}

fn (m &ParkableResidencyMachine) sorted_bucket(ids map[u64]bool) []ResidencyEntry {
	mut out := []ResidencyEntry{cap: ids.len}
	for id, _ in ids {
		if e := m.entries[id] {
			out << e
		}
	}
	out.sort_with_compare(fn (a &ResidencyEntry, b &ResidencyEntry) int {
		if a.last_access_tick != b.last_access_tick {
			return if a.last_access_tick < b.last_access_tick { -1 } else { 1 }
		}
		return if a.id < b.id { -1 } else { 1 }
	})
	return out
}

@[inline]
fn (mut m ParkableResidencyMachine) remove_from_state_buckets(entry ResidencyEntry) {
	match entry.state {
		.resident {
			m.resident_ids.delete(entry.id)
			m.resident_bytes = sat_sub(m.resident_bytes, entry.raw_bytes)
		}
		.parkable {
			m.parkable_ids.delete(entry.id)
			m.parkable_bytes = sat_sub(m.parkable_bytes, entry.raw_bytes)
		}
		.parked_compressed {
			m.parked_ids.delete(entry.id)
			m.parked_raw_bytes = sat_sub(m.parked_raw_bytes, entry.raw_bytes)
			m.parked_compressed_bytes = sat_sub(m.parked_compressed_bytes, entry.compressed_bytes)
		}
		.evicted {
			m.evicted_ids.delete(entry.id)
			m.evicted_raw_bytes = sat_sub(m.evicted_raw_bytes, entry.raw_bytes)
		}
	}
}

@[inline]
fn (mut m ParkableResidencyMachine) add_to_state_buckets(entry ResidencyEntry) {
	match entry.state {
		.resident {
			m.resident_ids[entry.id] = true
			m.resident_bytes += entry.raw_bytes
		}
		.parkable {
			m.parkable_ids[entry.id] = true
			m.parkable_bytes += entry.raw_bytes
		}
		.parked_compressed {
			m.parked_ids[entry.id] = true
			m.parked_raw_bytes += entry.raw_bytes
			m.parked_compressed_bytes += entry.compressed_bytes
		}
		.evicted {
			m.evicted_ids[entry.id] = true
			m.evicted_raw_bytes += entry.raw_bytes
		}
	}
}

// Beancounters quota check: hard limit prevents OOM; soft barrier sheds load.
// When is_poll is true, poll_reserve_bytes is withheld so readiness probes
// never falsely advertise free capacity.
pub fn (m &ParkableResidencyMachine) check_quota(add_bytes u64, is_poll bool) QuotaVerdict {
	max_u64 := u64(0xffffffffffffffff)
	used := if m.parkable_bytes > max_u64 - m.resident_bytes { max_u64 } else { m.resident_bytes + m.parkable_bytes }
	if add_bytes > max_u64 - used {
		return .reject_limit
	}
	projected := used + add_bytes
	reserve := if is_poll { m.policy.poll_reserve_bytes } else { u64(0) }
	if m.policy.limit_bytes > 0 {
		eff_lim := if m.policy.limit_bytes > reserve { m.policy.limit_bytes - reserve } else { u64(0) }
		if projected > eff_lim {
			return .reject_limit
		}
	}
	raw_bar := if m.policy.barrier_bytes > 0 { m.policy.barrier_bytes } else { m.policy.high_water_bytes }
	if raw_bar > 0 {
		eff_bar := if raw_bar > reserve { raw_bar - reserve } else { u64(0) }
		if projected > eff_bar {
			return .shed_barrier
		}
	}
	return .allow
}

pub fn (mut m ParkableResidencyMachine) register_resident(id u64, raw_bytes u64, tick u64) ! {
	if raw_bytes == 0 {
		return error('parkable residency: raw_bytes must be > 0 for id=${id}')
	}
	if id in m.entries {
		return error('parkable residency: entry id=${id} already registered')
	}
	qv := m.check_quota(raw_bytes, false)
	if qv == .reject_limit {
		return error('parkable residency: hard limit exceeded for id=${id} (limit=${m.policy.limit_bytes}, add=${raw_bytes})')
	}
	if qv == .shed_barrier && m.policy.barrier_bytes > 0 {
		return error('parkable residency: soft barrier reached for id=${id} (barrier=${m.policy.barrier_bytes}, add=${raw_bytes})')
	}
	entry := ResidencyEntry{
		id:                   id
		raw_bytes:            raw_bytes
		state:                .resident
		compressed_bytes:     0
		pin_count:            0
		last_access_tick:     tick
		last_transition_tick: tick
	}
	m.entries[id] = entry
	m.add_to_state_buckets(entry)
	m.waiting_for_change = false
}

fn (mut m ParkableResidencyMachine) unregister(id u64) bool {
	entry := m.entries[id] or { return false }
	m.remove_from_state_buckets(entry)
	m.entries.delete(id)
	m.waiting_for_change = false
	return true
}

fn (mut m ParkableResidencyMachine) pin(id u64) !u32 {
	mut entry := m.entries[id] or {
		return error('parkable residency: cannot pin unknown id=${id}')
	}
	if entry.state != .resident {
		return error('parkable residency: cannot pin non-resident id=${id} in state=${entry.state}')
	}
	entry.pin_count++
	m.entries[id] = entry
	return entry.pin_count
}

fn (mut m ParkableResidencyMachine) unpin(id u64) !u32 {
	mut entry := m.entries[id] or {
		return error('parkable residency: cannot unpin unknown id=${id}')
	}
	if entry.pin_count == 0 {
		return error('parkable residency: unpin underflow for id=${id}')
	}
	entry.pin_count--
	m.entries[id] = entry
	if entry.pin_count == 0 {
		m.waiting_for_change = false
	}
	return entry.pin_count
}

fn (mut m ParkableResidencyMachine) touch(id u64, tick u64) ! {
	mut entry := m.entries[id] or {
		return error('parkable residency: cannot touch unknown id=${id}')
	}
	if tick > entry.last_access_tick {
		entry.last_access_tick = tick
	}
	m.entries[id] = entry
}

// Transition: resident -> parkable. Enforces pin_count == 0 and hysteresis.
pub fn (mut m ParkableResidencyMachine) mark_parkable(id u64, tick u64) ! {
	mut entry := m.entries[id] or {
		return error('parkable residency: unknown id=${id}')
	}
	if entry.state != .resident {
		return error('parkable residency: mark_parkable requires .resident state, got ${entry.state}')
	}
	if entry.pin_count > 0 {
		return error('parkable residency: cannot mark pinned entry id=${id} parkable (pins=${entry.pin_count})')
	}
	required_wait := if entry.restores > 0 { m.policy.restore_cooldown } else { m.policy.hysteresis_ticks }
	if tick < entry.last_transition_tick || (tick - entry.last_transition_tick) < required_wait {
		return error('parkable residency: hysteresis cooldown active for id=${id}')
	}
	m.remove_from_state_buckets(entry)
	entry.state = .parkable
	entry.last_transition_tick = tick
	m.entries[id] = entry
	m.add_to_state_buckets(entry)
	m.total_transitions++
	m.waiting_for_change = false
}

// Transition: parkable -> parked_compressed. Enforces max_parked_bytes budget
// and hysteresis.
pub fn (mut m ParkableResidencyMachine) park_compressed(id u64, compressed_bytes u64, tick u64) ! {
	mut entry := m.entries[id] or {
		return error('parkable residency: unknown id=${id}')
	}
	if entry.state != .parkable {
		return error('parkable residency: park_compressed requires .parkable state, got ${entry.state}')
	}
	if compressed_bytes == 0 {
		return error('parkable residency: compressed_bytes must be > 0')
	}
	if m.policy.max_parked_bytes > 0
		&& (m.parked_compressed_bytes >= m.policy.max_parked_bytes
		|| compressed_bytes > m.policy.max_parked_bytes - m.parked_compressed_bytes) {
		return error('parkable residency: parked budget exceeded (used=${m.parked_compressed_bytes}, add=${compressed_bytes}, max=${m.policy.max_parked_bytes})')
	}
	if tick < entry.last_transition_tick || (tick - entry.last_transition_tick) < m.policy.hysteresis_ticks {
		return error('parkable residency: hysteresis cooldown active for id=${id}')
	}
	m.remove_from_state_buckets(entry)
	entry.state = .parked_compressed
	entry.compressed_bytes = compressed_bytes
	entry.last_transition_tick = tick
	m.entries[id] = entry
	m.add_to_state_buckets(entry)
	m.total_transitions++
	m.waiting_for_change = false
}

// Transition: parked_compressed | parkable -> evicted.
fn (mut m ParkableResidencyMachine) evict(id u64, tick u64) ! {
	mut entry := m.entries[id] or {
		return error('parkable residency: unknown id=${id}')
	}
	if entry.state == .resident {
		return error('parkable residency: cannot evict .resident entry id=${id} directly')
	}
	if entry.state == .evicted {
		return error('parkable residency: entry id=${id} already evicted')
	}
	if tick < entry.last_transition_tick || (tick - entry.last_transition_tick) < m.policy.hysteresis_ticks {
		return error('parkable residency: hysteresis cooldown active for id=${id}')
	}
	m.remove_from_state_buckets(entry)
	entry.state = .evicted
	entry.compressed_bytes = 0
	entry.last_transition_tick = tick
	m.entries[id] = entry
	m.add_to_state_buckets(entry)
	m.total_transitions++
	m.waiting_for_change = false
}

// Transition: parkable | parked_compressed | evicted -> resident.
// Resets hysteresis clock so freshly restored entries cannot immediately thrash.
pub fn (mut m ParkableResidencyMachine) restore(id u64, tick u64) ! {
	mut entry := m.entries[id] or {
		return error('parkable residency: unknown id=${id}')
	}
	if entry.state == .resident {
		entry.last_access_tick = tick
		m.entries[id] = entry
		return
	}
	// .parkable entries are already counted in parkable_bytes; restore only adds new bytes for parked/evicted.
	add_bytes := if entry.state == .parkable { u64(0) } else { entry.raw_bytes }
	if m.check_quota(add_bytes, false) == .reject_limit {
		return error('parkable residency: hard limit exceeded restoring id=${id} (limit=${m.policy.limit_bytes}, add=${entry.raw_bytes})')
	}
	m.remove_from_state_buckets(entry)
	entry.state = .resident
	entry.compressed_bytes = 0
	entry.last_access_tick = tick
	entry.last_transition_tick = tick
	entry.restores++
	m.entries[id] = entry
	m.add_to_state_buckets(entry)
	m.total_transitions++
	m.total_restores++
	m.waiting_for_change = false
}

// Pressure sweep with high/low watermark hysteresis and arm-before-scan
// `waiting_for_change` suppression to avoid busy-spinning when no entries can
// advance (e.g. all pinned or in hysteresis cooldown).
fn (mut m ParkableResidencyMachine) sweep_pressure(tick u64, compress_ratio_milli u32) ResidencySweepResult {
	if m.waiting_for_change {
		if m.next_eligible_tick > 0 && tick >= m.next_eligible_tick {
			m.waiting_for_change = false
			m.next_eligible_tick = 0
		} else {
			m.suppressed_sweeps++
			return ResidencySweepResult{ suppressed: true, resident_bytes: m.resident_bytes, parkable_bytes: m.parkable_bytes, parked_bytes: m.parked_compressed_bytes }
		}
	}
	// Hysteresis band: sweep when above high_water_bytes or soft barrier_bytes.
	if m.resident_bytes <= m.policy.high_water_bytes
		&& !(m.policy.barrier_bytes > 0 && m.check_quota(0, false) != .allow) {
		return ResidencySweepResult{ resident_bytes: m.resident_bytes, parkable_bytes: m.parkable_bytes, parked_bytes: m.parked_compressed_bytes }
	}
	// Arm-before-scan: if no progress is possible, flag remains armed.
	m.waiting_for_change = true
	m.next_eligible_tick = 0
	mut marked := 0
	mut parked := 0
	mut evicted := 0
	mut unavailable := 0
	mut earliest_wake := u64(0)
	mut stage2_budget_rejected := false

	// Stage 1: demote oldest eligible resident -> parkable until resident_bytes <= low_water_bytes.
	for cand in m.sorted_bucket(m.resident_ids) {
		if m.resident_bytes <= m.policy.low_water_bytes {
			break
		}
		m.mark_parkable(cand.id, tick) or {
			unavailable++
			if cand.pin_count == 0 {
				req_wait := if cand.restores > 0 {
					m.policy.restore_cooldown
				} else {
					m.policy.hysteresis_ticks
				}
				if req_wait <= u64(0xffffffffffffffff) - cand.last_transition_tick {
					wake := cand.last_transition_tick + req_wait
					if wake > tick && (earliest_wake == 0 || wake < earliest_wake) {
						earliest_wake = wake
					}
				}
			}
			continue
		}
		marked++
	}

	// Stage 2: compress eligible parkable -> parked_compressed.
	ratio := if compress_ratio_milli == 0 || compress_ratio_milli > 1000 {
		u32(500)
	} else {
		compress_ratio_milli
	}
	for cand in m.sorted_bucket(m.parkable_ids) {
		mut comp := (cand.raw_bytes * u64(ratio)) / u64(1000)
		if comp == 0 {
			comp = 1
		}
		if m.policy.max_parked_bytes > 0
			&& (m.parked_compressed_bytes >= m.policy.max_parked_bytes
			|| comp > m.policy.max_parked_bytes - m.parked_compressed_bytes) {
			stage2_budget_rejected = true
		}
		m.park_compressed(cand.id, comp, tick) or {
			unavailable++
			if m.policy.hysteresis_ticks <= u64(0xffffffffffffffff) - cand.last_transition_tick {
				wake := cand.last_transition_tick + m.policy.hysteresis_ticks
				if wake > tick && (earliest_wake == 0 || wake < earliest_wake) {
					earliest_wake = wake
				}
			}
			continue
		}
		parked++
	}

	// Stage 3: evict oldest parked entries when parked budget is full or Stage 2
	// hit parked-budget rejection.
	if m.policy.max_parked_bytes > 0
		&& (m.parked_compressed_bytes >= m.policy.max_parked_bytes || stage2_budget_rejected) {
		half_budget := m.policy.max_parked_bytes / 2
		for cand in m.sorted_bucket(m.parked_ids) {
			if !stage2_budget_rejected && m.parked_compressed_bytes <= half_budget {
				break
			}
			m.evict(cand.id, tick) or {
				unavailable++
				continue
			}
			evicted++
			if m.parked_compressed_bytes <= half_budget {
				break
			}
		}
	}

	// If any transition happened, `waiting_for_change` was cleared; if nothing
	// could move and `unavailable > 0`, leave it armed (with auto-disarm at
	// `earliest_wake` if blocked by cooldown rather than pins alone).
	if marked == 0 && parked == 0 && evicted == 0 && unavailable > 0 {
		m.waiting_for_change = true
		m.next_eligible_tick = earliest_wake
	} else {
		m.waiting_for_change = false
		m.next_eligible_tick = 0
	}

	return ResidencySweepResult{
		suppressed:        false
		marked_parkable:   marked
		parked_compressed: parked
		evicted:           evicted
		unavailable:       unavailable
		resident_bytes:    m.resident_bytes
		parkable_bytes:    m.parkable_bytes
		parked_bytes:      m.parked_compressed_bytes
	}
}

fn (m &ParkableResidencyMachine) state_of(id u64) ?ResidencyState {
	entry := m.entries[id] or { return none }
	return entry.state
}

fn (m &ParkableResidencyMachine) stats() ResidencyStats {
	return ResidencyStats{
		total_entries:           m.entries.len
		resident_count:          m.resident_ids.len
		parkable_count:          m.parkable_ids.len
		parked_count:            m.parked_ids.len
		evicted_count:           m.evicted_ids.len
		resident_bytes:          m.resident_bytes
		parkable_bytes:          m.parkable_bytes
		parked_raw_bytes:        m.parked_raw_bytes
		parked_compressed_bytes: m.parked_compressed_bytes
		evicted_raw_bytes:       m.evicted_raw_bytes
		total_transitions:       m.total_transitions
		total_restores:          m.total_restores
		suppressed_sweeps:       m.suppressed_sweeps
		waiting_for_change:      m.waiting_for_change
	}
}

// Recomputes all byte and bucket totals from scratch and fails closed on drift.
fn (m &ParkableResidencyMachine) verify_invariants() ! {
	mut res_b := u64(0)
	mut parkable_b := u64(0)
	mut parked_raw_b := u64(0)
	mut parked_comp_b := u64(0)
	mut evict_b := u64(0)
	mut res_n := 0
	mut parkable_n := 0
	mut parked_n := 0
	mut evict_n := 0
	for id, e in m.entries {
		match e.state {
			.resident {
				res_b += e.raw_bytes
				res_n++
				if id !in m.resident_ids {
					return error('residency invariant: id=${id} missing from resident_ids')
				}
			}
			.parkable {
				parkable_b += e.raw_bytes
				parkable_n++
				if id !in m.parkable_ids {
					return error('residency invariant: id=${id} missing from parkable_ids')
				}
			}
			.parked_compressed {
				parked_raw_b += e.raw_bytes
				parked_comp_b += e.compressed_bytes
				parked_n++
				if id !in m.parked_ids {
					return error('residency invariant: id=${id} missing from parked_ids')
				}
			}
			.evicted {
				evict_b += e.raw_bytes
				evict_n++
				if id !in m.evicted_ids {
					return error('residency invariant: id=${id} missing from evicted_ids')
				}
			}
		}
	}
	if res_n != m.resident_ids.len || parkable_n != m.parkable_ids.len
		|| parked_n != m.parked_ids.len || evict_n != m.evicted_ids.len {
		return error('residency invariant: bucket count mismatch')
	}
	if res_b != m.resident_bytes || parkable_b != m.parkable_bytes
		|| parked_raw_b != m.parked_raw_bytes || parked_comp_b != m.parked_compressed_bytes
		|| evict_b != m.evicted_raw_bytes {
		return error('residency invariant: byte accounting mismatch')
	}
}
