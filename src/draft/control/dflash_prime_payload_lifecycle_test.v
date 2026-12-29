// Scope: DFlash host-parked prefill payload lifecycle on SpeculationController.
// Targets: park_dflash_prefill_with_data, step_dflash_prime_lifecycle_with_data, claim/complete_dflash_prime.
// Invariants & Bounds: has_dflash/spec_armed default-deny; host_data cloned on park; mismatch/non-zero caps fail closed;
//   failed steps leave zero parked entries/bytes (Law 33); consecutive slot reuse preserves payload bytes and counters.
// Roofline: O(entries) queue scan per call; payload copy O(host_bytes); no GPU kernels.
module control

fn dfp_payload(n int) []u8 {
	mut out := []u8{len: n}
	for i in 0 .. n {
		out[i] = u8((i * 37 + 11) & 0xff)
	}
	return out
}

fn dfp_entry_for(q &DFlashPrimeQueue, slot int) ?DFlashPrimeEntry {
	for e in q.entries {
		if e.slot_id == slot {
			return e
		}
	}
	return none
}

fn test_dflash_prefill_with_data_guard_validation_and_clone() {
	// has_dflash=false refuses payload parking without mutating queue state.
	mut no_dflash := new_spec_controller(8, false, true)
	payload := dfp_payload(16)
	assert !no_dflash.park_dflash_prefill_with_data(1, 32, 2, u64(payload.len), u64(0x11), 10, 1, payload)
	assert no_dflash.dflash_prime_queue.entries.len == 0
	assert no_dflash.dflash_prime_queue.parked_bytes == u64(0)
	assert no_dflash.dflash_prime_queue.status_of(1) == .idle

	// Disarmed controller refuses payload parking even when has_dflash=true.
	mut disarmed := new_spec_controller(8, true, true)
	disarmed.spec_armed = false
	assert !disarmed.park_dflash_prefill_with_data(1, 32, 2, u64(payload.len), u64(0x22), 10, 1, payload)
	assert disarmed.dflash_prime_queue.entries.len == 0
	assert disarmed.dflash_prime_queue.parked_bytes == u64(0)

	mut sc := new_spec_controller(8, true, true)
	sc.dflash_prime_queue = new_dflash_prime_queue(4, 1024)
	// Invalid dimensions, zero bytes, oversized single entry, and len mismatch all fail closed.
	assert !sc.park_dflash_prefill_with_data(-1, 16, 2, u64(8), u64(1), 1, 1, dfp_payload(8))
	assert !sc.park_dflash_prefill_with_data(1, 0, 2, u64(8), u64(1), 1, 1, dfp_payload(8))
	assert !sc.park_dflash_prefill_with_data(1, -4, 2, u64(8), u64(1), 1, 1, dfp_payload(8))
	assert !sc.park_dflash_prefill_with_data(1, 16, 0, u64(8), u64(1), 1, 1, dfp_payload(8))
	assert !sc.park_dflash_prefill_with_data(1, 16, 2, u64(0), u64(1), 1, 1, []u8{})
	assert !sc.park_dflash_prefill_with_data(1, 16, 2, u64(1025), u64(1), 1, 1, dfp_payload(1025))
	assert !sc.park_dflash_prefill_with_data(1, 16, 2, u64(8), u64(1), 1, 1, dfp_payload(7))
	assert !sc.park_dflash_prefill_with_data(1, 16, 2, u64(8), u64(1), 1, 1, dfp_payload(9))
	assert sc.dflash_prime_queue.entries.len == 0
	assert sc.dflash_prime_queue.parked_bytes == u64(0)
	assert sc.dflash_prime_queue.status_of(1) == .idle

	// Empty host_data with host_bytes>0 is the metadata-only shape and is accepted.
	assert sc.park_dflash_prefill_with_data(5, 16, 2, u64(8), u64(0x55), 10, 1, []u8{})
	meta := dfp_entry_for(sc.dflash_prime_queue, 5) or {
		assert false, 'expected metadata-only parked entry'
		return
	}
	assert meta.host_data.len == 0
	assert meta.host_bytes == u64(8)
	assert meta.status == .parked
	assert sc.dflash_prime_queue.parked_bytes == u64(8)
	assert sc.dflash_prime_queue.invalidate_slot(5)
	assert sc.dflash_prime_queue.parked_bytes == u64(0)

	// Valid payload parks a deep clone: later caller mutation must not alter the queue copy.
	orig := dfp_payload(24)
	mut mut_payload := orig.clone()
	assert sc.park_dflash_prefill_with_data(6, 64, 3, u64(mut_payload.len), u64(0x66), 100, 7, mut_payload)
	e := dfp_entry_for(sc.dflash_prime_queue, 6) or {
		assert false, 'expected payload parked entry'
		return
	}
	assert e.slot_id == 6
	assert e.prompt_len == 64
	assert e.tap_layers == 3
	assert e.host_bytes == u64(24)
	assert e.context_hash == u64(0x66)
	assert e.parked_at_ms == i64(100)
	assert e.priority == 7
	assert e.status == .parked
	assert e.host_data == orig
	assert sc.dflash_prime_queue.parked_bytes == u64(24)
	mut_payload[0] = mut_payload[0] ^ u8(0xff)
	assert sc.dflash_prime_queue.entries[0].host_data == orig
}

fn dfp_payload_accept_consumer(_ DFlashPrimeEntry) ! {
	return
}

fn dfp_payload_reject_consumer(_ DFlashPrimeEntry) ! {
	return error('drafter prime rejected')
}

fn test_dflash_step_lifecycle_with_data_payload_and_consecutive_calls() {
	mut sc := new_spec_controller(8, true, true)
	sc.set_dflash_prime_consumer(dfp_payload_accept_consumer)
	mut payload := dfp_payload(24)
	orig := payload.clone()
	entry, st, ok := sc.step_dflash_prime_lifecycle_with_data(9, 128, 4, u64(payload.len),
		u64(0xabc), 500, 5, payload)
	assert ok
	assert st == .primed
	e := entry or {
		assert false, 'expected claimed DFlash prime entry'
		return
	}
	assert e.slot_id == 9
	assert e.prompt_len == 128
	assert e.tap_layers == 4
	assert e.host_bytes == u64(24)
	assert e.context_hash == u64(0xabc)
	assert e.parked_at_ms == i64(500)
	assert e.priority == 5
	assert e.status == .priming
	assert e.host_data == orig
	assert sc.dflash_prime_queue.primes_done == u64(1)
	assert sc.dflash_prime_queue.parked_bytes == u64(0)
	qe := dfp_entry_for(sc.dflash_prime_queue, 9) or {
		assert false, 'expected completed entry in queue'
		return
	}
	assert qe.status == .primed
	assert qe.host_data.len == 0
	// Claimed copy owns the staged bytes even after complete cleared the queue copy.
	payload[0] = payload[0] ^ u8(0xff)
	assert e.host_data == orig

	// Second consecutive call on the same slot replaces the primed entry with new payload.
	payload2 := dfp_payload(32)
	entry2, st2, ok2 := sc.step_dflash_prime_lifecycle_with_data(9, 256, 6, u64(payload2.len),
		u64(0xdef), 600, 5, payload2)
	assert ok2
	assert st2 == .primed
	e2 := entry2 or {
		assert false, 'expected second claimed entry'
		return
	}
	assert e2.slot_id == 9
	assert e2.context_hash == u64(0xdef)
	assert e2.prompt_len == 256
	assert e2.tap_layers == 6
	assert e2.host_data == payload2
	assert sc.dflash_prime_queue.primes_done == u64(2)
	assert sc.dflash_prime_queue.parked_bytes == u64(0)
	assert sc.dflash_prime_queue.entries.len == 1
	assert sc.dflash_prime_queue.entries[0].status == .primed
	assert sc.dflash_prime_queue.entries[0].context_hash == u64(0xdef)

	// Empty host_data delegates to the metadata-only lifecycle.
	entry3, st3, ok3 := sc.step_dflash_prime_lifecycle_with_data(10, 64, 2, u64(16),
		u64(0x999), 700, 3, []u8{})
	assert ok3
	assert st3 == .primed
	e3 := entry3 or {
		assert false, 'expected metadata-only claimed entry'
		return
	}
	assert e3.slot_id == 10
	assert e3.host_bytes == u64(16)
	assert e3.host_data.len == 0
	assert e3.status == .priming
	assert sc.dflash_prime_queue.primes_done == u64(3)
	assert sc.dflash_prime_queue.parked_bytes == u64(0)
}

fn test_dflash_step_lifecycle_with_data_fail_closed_no_residual() {
	// No DFlash capability: both payload and metadata-only steps fail closed and
	// leave zero parked entries/bytes/status.
	mut no_dflash := new_spec_controller(8, false, true)
	payload := dfp_payload(12)
	entry, st, ok := no_dflash.step_dflash_prime_lifecycle_with_data(3, 32, 2,
		u64(payload.len), u64(0x1234), 10, 1, payload)
	assert entry == none
	assert st == .idle
	assert !ok
	assert no_dflash.dflash_prime_queue.entries.len == 0
	assert no_dflash.dflash_prime_queue.parked_bytes == u64(0)

	entry_meta, st_meta, ok_meta := no_dflash.step_dflash_prime_lifecycle_with_data(3, 32, 2,
		u64(16), u64(0x1234), 10, 1, []u8{})
	assert entry_meta == none
	assert st_meta == .idle
	assert !ok_meta
	assert no_dflash.dflash_prime_queue.entries.len == 0
	assert no_dflash.dflash_prime_queue.parked_bytes == u64(0)

	// Disarmed controller with DFlash capability: both shapes fail closed identically.
	mut disarmed := new_spec_controller(8, true, true)
	disarmed.spec_armed = false
	entry_d, st_d, ok_d := disarmed.step_dflash_prime_lifecycle_with_data(4, 32, 2,
		u64(payload.len), u64(0x4321), 20, 2, payload)
	assert entry_d == none
	assert st_d == .idle
	assert !ok_d
	assert disarmed.dflash_prime_queue.entries.len == 0
	assert disarmed.dflash_prime_queue.parked_bytes == u64(0)

	entry_dm, st_dm, ok_dm := disarmed.step_dflash_prime_lifecycle_with_data(4, 32, 2,
		u64(16), u64(0x4321), 20, 2, []u8{})
	assert entry_dm == none
	assert st_dm == .idle
	assert !ok_dm
	assert disarmed.dflash_prime_queue.entries.len == 0
	assert disarmed.dflash_prime_queue.parked_bytes == u64(0)

	// Armed controller with mismatched host_bytes vs host_data length fails closed.
	mut armed := new_spec_controller(8, true, true)
	bad := dfp_payload(3)
	entry_b, st_b, ok_b := armed.step_dflash_prime_lifecycle_with_data(5, 16, 2,
		u64(8), u64(0x77), 30, 1, bad)
	assert entry_b == none
	assert st_b == .idle
	assert !ok_b
	assert armed.dflash_prime_queue.entries.len == 0
	assert armed.dflash_prime_queue.parked_bytes == u64(0)

	// Zero host_bytes with non-empty data fails closed too.
	entry_z, st_z, ok_z := armed.step_dflash_prime_lifecycle_with_data(6, 16, 2,
		u64(0), u64(0x88), 40, 1, payload)
	assert entry_z == none
	assert st_z == .idle
	assert !ok_z
	assert armed.dflash_prime_queue.entries.len == 0
	assert armed.dflash_prime_queue.parked_bytes == u64(0)
}

fn test_dflash_step_lifecycle_requires_real_prime_consumer() {
	mut sc := new_spec_controller(8, true, true)
	payload := dfp_payload(16)
	// No registered consumer: nothing is primed, nothing is parked, and the queue
	// must not report success.
	entry, st, ok := sc.step_dflash_prime_lifecycle_with_data(1, 32, 2, u64(payload.len),
		u64(0xaa), 10, 1, payload)
	assert entry == none
	assert !ok
	assert st == .idle
	assert sc.dflash_prime_queue.entries.len == 0
	assert sc.dflash_prime_queue.parked_bytes == u64(0)
	assert sc.dflash_prime_queue.primes_done == u64(0)

	// Metadata-only lifecycle is also gated on a consumer.
	entry_m, st_m, ok_m := sc.step_dflash_prime_lifecycle(2, 32, 2, u64(16), u64(0xbb), 10, 1)
	assert entry_m == none
	assert !ok_m
	assert sc.dflash_prime_queue.entries.len == 0

	// A consumer that fails to prime must not mark the slot primed and must leave
	// no parked payload bytes behind.
	sc.set_dflash_prime_consumer(dfp_payload_reject_consumer)
	assert sc.has_dflash_prime_consumer()
	entry_f, st_f, ok_f := sc.step_dflash_prime_lifecycle_with_data(3, 32, 2, u64(payload.len),
		u64(0xcc), 10, 1, payload)
	assert entry_f == none
	assert !ok_f
	assert sc.dflash_prime_queue.entries.len == 0
	assert sc.dflash_prime_queue.parked_bytes == u64(0)
	assert sc.dflash_prime_queue.primes_done == u64(0)
	_ = st_f
}
