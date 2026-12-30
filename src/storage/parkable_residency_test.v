// 4-state parkable residency state machine unit & invariant proofs.
// Targets: register_resident, pin, unpin, mark_parkable, park_compressed,
// evict, restore, sweep_pressure, waiting_for_change suppression, hysteresis,
// verify_invariants, check_quota, and live wiring in SessionSpillVault.
module storage

fn test_parkable_residency_full_4_state_lifecycle_and_byte_accounting() {
	mut m := new_parkable_residency_machine(ResidencyPolicy{
		high_water_bytes: 1000
		low_water_bytes:  500
		max_parked_bytes: 2000
		hysteresis_ticks: 4
		restore_cooldown: 8
	})
	m.register_resident(1, 1024, 10) or { panic(err) }
	assert m.state_of(1) or { panic('missing') } == .resident
	assert m.resident_bytes == 1024
	m.verify_invariants() or { panic(err) }

	// Hysteresis blocks premature transition before tick 14.
	mut too_early := false
	m.mark_parkable(1, 13) or { too_early = true }
	assert too_early

	// resident -> parkable at tick 14.
	m.mark_parkable(1, 14) or { panic(err) }
	assert m.state_of(1) or { panic('missing') } == .parkable
	assert m.resident_bytes == 0 && m.parkable_bytes == 1024
	m.verify_invariants() or { panic(err) }

	// parkable -> parked_compressed at tick 18.
	m.park_compressed(1, 256, 18) or { panic(err) }
	assert m.state_of(1) or { panic('missing') } == .parked_compressed
	assert m.parkable_bytes == 0 && m.parked_raw_bytes == 1024 && m.parked_compressed_bytes == 256
	m.verify_invariants() or { panic(err) }

	// parked_compressed -> evicted at tick 22.
	m.evict(1, 22) or { panic(err) }
	assert m.state_of(1) or { panic('missing') } == .evicted
	assert m.parked_compressed_bytes == 0 && m.evicted_raw_bytes == 1024
	m.verify_invariants() or { panic(err) }

	// evicted -> resident (restore) at tick 25; restore_cooldown = 8 blocks mark_parkable until tick 33.
	m.restore(1, 25) or { panic(err) }
	assert m.state_of(1) or { panic('missing') } == .resident
	assert m.resident_bytes == 1024 && m.evicted_raw_bytes == 0
	assert m.total_restores == 1
	m.verify_invariants() or { panic(err) }

	mut restore_cool := false
	m.mark_parkable(1, 32) or { restore_cool = true }
	assert restore_cool
	m.mark_parkable(1, 33) or { panic(err) }
	assert m.state_of(1) or { panic('missing') } == .parkable
	m.verify_invariants() or { panic(err) }
}

fn test_parkable_residency_pin_unpin_and_waiting_for_change_suppression() {
	mut m := new_parkable_residency_machine(ResidencyPolicy{
		high_water_bytes: 500
		low_water_bytes:  200
		max_parked_bytes: 1000
		hysteresis_ticks: 0
		restore_cooldown: 0
	})
	m.register_resident(10, 600, 1) or { panic(err) }
	assert (m.pin(10) or { panic(err) }) == 1
	assert (m.pin(10) or { panic(err) }) == 2

	// Sweep while pinned: cannot demote -> arms waiting_for_change!
	r1 := m.sweep_pressure(10, 500)
	assert !r1.suppressed
	assert r1.marked_parkable == 0 && r1.unavailable == 1
	assert m.waiting_for_change

	// Repeated sweep short-circuits immediately without busy-spinning.
	r2 := m.sweep_pressure(11, 500)
	assert r2.suppressed
	assert m.suppressed_sweeps == 1

	// Unpinning to 1 still keeps entry pinned; unpinning to 0 clears waiting_for_change.
	assert (m.unpin(10) or { panic(err) }) == 1
	assert (m.unpin(10) or { panic(err) }) == 0
	assert !m.waiting_for_change

	// Unpin underflow fails closed.
	mut underflow := false
	_ = m.unpin(10) or { underflow = true; u32(0) }
	assert underflow

	// Sweep now succeeds: resident -> parkable -> parked_compressed.
	r3 := m.sweep_pressure(12, 500)
	assert !r3.suppressed
	assert r3.marked_parkable == 1 && r3.parked_compressed == 1
	assert m.state_of(10) or { panic('missing') } == .parked_compressed
	assert m.parked_compressed_bytes == 300
	m.verify_invariants() or { panic(err) }
}

fn test_parkable_residency_live_wired_in_session_spill_vault() {
	mut vault := new_session_spill_vault('')
	blk_a := []u8{len: 256, init: u8(0xaa)}
	blk_b := []u8{len: 128, init: u8(0xbb)}
	rec := vault.spill_session(SessionSpillInput{
		session_id:        'sess_residency'
		model_fingerprint: 'fp_model_v1'
		token_ids:         [u32(1), 2, 3]
		blocks:            [blk_a, blk_b]
	}) or { panic(err) }
	assert rec.block_hashes.len == 2

	st := vault.residency.stats()
	assert st.parked_count == 2
	assert st.parked_raw_bytes == 384
	assert st.parked_compressed_bytes > 0
	assert st.parked_compressed_bytes < st.parked_raw_bytes
	vault.residency.verify_invariants() or { panic(err) }

	// Boot restore transitions blocks back to .resident.
	restored := vault.auto_restore_on_boot('fp_model_v1') or { panic(err) }
	assert restored.len == 1
	st2 := vault.residency.stats()
	assert st2.resident_count == 2
	assert st2.resident_bytes == 384
	assert st2.total_restores == 2
	vault.residency.verify_invariants() or { panic(err) }
}

fn test_parkable_residency_cooldown_expiry_auto_disarms_sweep_and_stage3_on_stage2_budget() {
	// Part 1: Cooldown expiry auto-disarms waiting_for_change without external state mutation.
	mut m := new_parkable_residency_machine(ResidencyPolicy{
		high_water_bytes: 500
		low_water_bytes:  200
		max_parked_bytes: 1000
		hysteresis_ticks: 10
		restore_cooldown: 10
	})
	m.register_resident(1, 600, 100) or { panic(err) }

	// Tick 102: blocked by hysteresis until tick 110 -> arms waiting_for_change with next_eligible_tick=110.
	r1 := m.sweep_pressure(102, 500)
	assert !r1.suppressed && r1.marked_parkable == 0 && r1.unavailable == 1
	assert m.waiting_for_change && m.next_eligible_tick == 110

	// Tick 105 (< 110): still suppressed.
	r2 := m.sweep_pressure(105, 500)
	assert r2.suppressed

	// Tick 110 (>= next_eligible_tick): auto-disarms and demotes resident -> parkable.
	r3 := m.sweep_pressure(110, 500)
	assert !r3.suppressed && r3.marked_parkable == 1
	assert m.state_of(1) or { panic('missing') } == .parkable
	m.verify_invariants() or { panic(err) }

	// Part 2: Stage 2 parked-budget rejection triggers Stage 3 eviction even when
	// parked_compressed_bytes < max_parked_bytes.
	mut m2 := new_parkable_residency_machine(ResidencyPolicy{
		high_water_bytes: 500
		low_water_bytes:  200
		max_parked_bytes: 400
		hysteresis_ticks: 0
		restore_cooldown: 0
	})
	m2.register_resident(10, 600, 1) or { panic(err) }
	m2.mark_parkable(10, 2) or { panic(err) }
	m2.park_compressed(10, 300, 3) or { panic(err) } // 300 < 400 (below max_parked_bytes)
	m2.register_resident(11, 600, 4) or { panic(err) } // pushes resident_bytes=600 > high_water=500

	// Sweep demotes 11 -> parkable, tries to park 11 at 300B (300+300 > 400 -> Stage 2 budget rejection),
	// which MUST trigger Stage 3 eviction of entry 10!
	rs := m2.sweep_pressure(5, 500)
	assert rs.marked_parkable == 1
	assert rs.evicted == 1
	assert m2.state_of(10) or { panic('missing') } == .evicted
	m2.verify_invariants() or { panic(err) }
}

fn test_parkable_residency_beancounters_barrier_limit_and_poll_reserve() {
	mut m := new_parkable_residency_machine(ResidencyPolicy{
		high_water_bytes:   2000
		low_water_bytes:    500
		max_parked_bytes:   2000
		barrier_bytes:      1000
		limit_bytes:        1400
		poll_reserve_bytes: 200
		hysteresis_ticks:   0
		restore_cooldown:   0
	})
	assert m.check_quota(600, false) == .allow
	m.register_resident(1, 600, 1) or { panic(err) }

	// Poll reserve withholds 200B from barrier (800B) and limit (1200B).
	assert m.check_quota(200, false) == .allow
	assert m.check_quota(200, true) == .allow
	assert m.check_quota(201, true) == .shed_barrier
	assert m.check_quota(400, false) == .allow
	assert m.check_quota(601, true) == .reject_limit
	assert m.check_quota(u64(0xffffffffffffffff), false) == .reject_limit

	// Soft barrier sheds new register_resident (600 + 500 = 1100 > 1000).
	mut bar_err := false
	m.register_resident(2, 500, 2) or { bar_err = true }
	assert bar_err
	// Add 400B right up to barrier (1000B), park it, then register 3 at 1100B?
	// Restore MUST succeed above barrier (1200 <= 1400) while failing above limit.
	m.register_resident(2, 400, 2) or { panic(err) }
	m.mark_parkable(2, 3) or { panic(err) }
	m.park_compressed(2, 100, 4) or { panic(err) }
	// Now resident=600; register 3 (400B) brings resident=1000 (at barrier).
	m.register_resident(3, 400, 5) or { panic(err) }
	// Restoring entry 2 (400B) brings resident=1400 (> barrier=1000, <= limit=1400): allowed!
	m.restore(2, 6) or { panic(err) }
	assert m.resident_bytes == 1400
	assert m.check_quota(0, false) == .shed_barrier
	assert m.check_quota(0, true) == .reject_limit
	// Sweep triggers on barrier breach even though resident_bytes (1400) <= high_water_bytes (2000).
	rs := m.sweep_pressure(7, 500)
	assert rs.marked_parkable >= 1

	// Hard limit blocks restore (exceeds 1400B limit).
	mut lim := new_parkable_residency_machine(ResidencyPolicy{
		high_water_bytes:   2000
		low_water_bytes:    500
		max_parked_bytes:   2000
		barrier_bytes:      1500
		limit_bytes:        1000 // barrier > limit clamps barrier down to 1000
		poll_reserve_bytes: 1200 // reserve > limit yields 0 probe ceiling
		hysteresis_ticks:   0
		restore_cooldown:   0
	})
	assert lim.policy.barrier_bytes == 1000
	assert lim.check_quota(1, true) == .reject_limit
	lim.register_resident(1, 600, 1) or { panic(err) }
	lim.mark_parkable(1, 2) or { panic(err) }
	lim.park_compressed(1, 100, 3) or { panic(err) }
	lim.register_resident(2, 600, 4) or { panic(err) } // 600 <= 1000 OK
	mut lim_restore_err := false
	lim.restore(1, 5) or { lim_restore_err = true } // 600 + 600 = 1200 > 1000 hard limit
	assert lim_restore_err
	lim.verify_invariants() or { panic(err) }

	// Regression (Finding 1 & 6): .parkable entry already counted in parkable_bytes must NOT
	// double-count on restore; low_water_bytes clamps to <= barrier_bytes.
	mut pk := new_parkable_residency_machine(ResidencyPolicy{
		high_water_bytes: 2000
		low_water_bytes:  900
		barrier_bytes:    800
		limit_bytes:      1000
		max_parked_bytes: 2000
		hysteresis_ticks: 0
		restore_cooldown: 0
	})
	assert pk.policy.low_water_bytes == 800
	// Kills parkable_residency.v:109 (&& -> ||): when barrier_bytes == 0, low_water_bytes > 0 must NOT clamp to 0.
	no_bar := new_parkable_residency_machine(ResidencyPolicy{
		high_water_bytes: 1000
		low_water_bytes:  500
		barrier_bytes:    0
	})
	assert no_bar.policy.low_water_bytes == 500
	pk.register_resident(1, 400, 1) or { panic(err) }
	pk.register_resident(2, 400, 2) or { panic(err) }
	pk.mark_parkable(2, 3) or { panic(err) }
	pk.restore(2, 4) or { panic('restoring .parkable must not double-count: ${err}') }
	assert pk.resident_bytes == 800 && pk.parkable_bytes == 0
	mut pk_lim := new_parkable_residency_machine(ResidencyPolicy{
		high_water_bytes: 2000
		low_water_bytes:  500
		limit_bytes:      1000
		hysteresis_ticks: 0
		restore_cooldown: 0
	})
	pk_lim.register_resident(1, 400, 1) or { panic(err) }
	pk_lim.register_resident(2, 600, 2) or { panic(err) }
	pk_lim.mark_parkable(2, 3) or { panic(err) }
	pk_lim.restore(2, 4) or { panic('limit=1000 resident=400 parkable=600 must succeed: ${err}') }
	assert pk_lim.resident_bytes == 1000 && pk_lim.parkable_bytes == 0
	pk_lim.verify_invariants() or { panic(err) }
}
