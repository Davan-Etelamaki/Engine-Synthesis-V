// Scope: DFlash host-parked prime queue payload lifecycle, accounting, and rollback.
// Targets: DFlashPrimeQueue.park_prefill_data, claim_prime, complete_prime, invalidate_slot,
//          evict_one_lowest, remove_at, new_dflash_prime_queue, status_of, prime_queue_status.
// Invariants & Bounds: parked_bytes always equals live parked+priming host bytes; failed/rejected
//   replacements leave prior state intact (Law 33); payload copies are deep and preserved across claim;
//   max_entries/max_parked_bytes bounds enforced; zero residual entries/bytes after invalidation.
// Roofline: O(entries) scans per operation; payload clone O(host_bytes); no GPU kernels.
module control

fn dfq_bytes(n int, seed u8) []u8 {
	mut out := []u8{len: n}
	for i in 0 .. n {
		out[i] = u8((int(seed) + i * 29 + 7) & 0xff)
	}
	return out
}

fn dfq_entry(q &DFlashPrimeQueue, slot int) ?DFlashPrimeEntry {
	for e in q.entries {
		if e.slot_id == slot {
			return e
		}
	}
	return none
}

fn dfq_slots(q &DFlashPrimeQueue) []int {
	mut out := []int{cap: q.entries.len}
	for e in q.entries {
		out << e.slot_id
	}
	return out
}

fn test_dflash_prime_queue_park_prefill_data_validation_and_replace() {
	mut q := new_dflash_prime_queue(4, 1024)
	// All invalid shapes are rejected before mutating queue/accounting.
	assert !q.park_prefill_data(-1, 16, 2, u64(8), u64(1), 1, 1, dfq_bytes(8, 1))
	assert !q.park_prefill_data(1, 0, 2, u64(8), u64(1), 1, 1, dfq_bytes(8, 1))
	assert !q.park_prefill_data(1, 16, 0, u64(8), u64(1), 1, 1, dfq_bytes(8, 1))
	assert !q.park_prefill_data(1, 16, -2, u64(8), u64(1), 1, 1, dfq_bytes(8, 1))
	assert !q.park_prefill_data(1, 16, 2, u64(0), u64(1), 1, 1, []u8{})
	assert !q.park_prefill_data(1, 16, 2, u64(1025), u64(1), 1, 1, dfq_bytes(1025, 1))
	assert !q.park_prefill_data(1, 16, 2, u64(8), u64(1), 1, 1, dfq_bytes(7, 1))
	assert !q.park_prefill_data(1, 16, 2, u64(8), u64(1), 1, 1, dfq_bytes(9, 1))
	assert q.entries.len == 0
	assert q.parked_bytes == u64(0)
	assert q.status_of(1) == .idle

	// Blank host_data with host_bytes>0 stores metadata-only entry.
	assert q.park_prefill_data(5, 16, 2, u64(8), u64(0x55), 10, 1, []u8{})
	e_meta := dfq_entry(q, 5) or {
		assert false, 'expected metadata-only entry'
		return
	}
	assert e_meta.status == .parked
	assert e_meta.host_data.len == 0
	assert e_meta.host_bytes == u64(8)
	assert q.parked_bytes == u64(8)
	assert q.invalidate_slot(5)
	assert q.parked_bytes == u64(0)

	// Payload entry carries a deep copy of host_data and full metadata.
	orig := dfq_bytes(24, 3)
	mut payload := orig.clone()
	assert q.park_prefill_data(7, 64, 4, u64(payload.len), u64(0x777), 123, 9, payload)
	e := dfq_entry(q, 7) or {
		assert false, 'expected payload entry'
		return
	}
	assert e.slot_id == 7
	assert e.prompt_len == 64
	assert e.tap_layers == 4
	assert e.host_bytes == u64(24)
	assert e.context_hash == u64(0x777)
	assert e.parked_at_ms == i64(123)
	assert e.priority == 9
	assert e.status == .parked
	assert e.host_data == orig
	payload[0] = payload[0] ^ u8(0xff)
	assert q.entries[0].host_data == orig
	assert q.parked_bytes == u64(24)

	// Replacing the same slot releases old byte accounting and installs new payload/hash.
	new_payload := dfq_bytes(12, 4)
	assert q.park_prefill_data(7, 32, 2, u64(new_payload.len), u64(0x888), 200, 2, new_payload)
	assert q.entries.len == 1
	assert q.parked_bytes == u64(12)
	e2 := dfq_entry(q, 7) or {
		assert false, 'expected replacement entry'
		return
	}
	assert e2.host_data == new_payload
	assert e2.context_hash == u64(0x888)
	assert e2.prompt_len == 32
	// A failed replacement validation must keep the existing slot entry intact.
	assert !q.park_prefill_data(7, 32, 2, u64(13), u64(0x999), 300, 2, new_payload)
	assert q.entries.len == 1
	assert q.parked_bytes == u64(12)
	e_after_bad := dfq_entry(q, 7) or {
		assert false, 'existing entry lost on rejected replacement'
		return
	}
	assert e_after_bad.context_hash == u64(0x888)
	assert e_after_bad.host_data == new_payload
}

fn test_dflash_prime_queue_claim_complete_reject_and_rollback() {
	mut q := new_dflash_prime_queue(8, 256)
	p1 := dfq_bytes(10, 11)
	p2 := dfq_bytes(20, 22)
	assert q.park_prefill_data(1, 32, 2, u64(10), u64(0xa1), 100, 1, p1)
	assert q.park_prefill_data(2, 64, 3, u64(20), u64(0xb2), 110, 2, p2)
	assert q.parked_bytes == u64(30)

	// Wrong hash claims are rejected, remove only the mismatched entry, and release its bytes.
	if _ := q.claim_prime(1, u64(0xdead)) {
		assert false, 'mismatched context hash must not claim'
		return
	}
	assert q.status_of(1) == .idle
	assert q.parked_bytes == u64(20)
	assert q.entries.len == 1
	// Claiming an absent slot is a fail-closed no-op.
	if _ := q.claim_prime(99, u64(0)) {
		assert false, 'missing slot must not claim'
		return
	}
	assert q.entries.len == 1
	assert q.parked_bytes == u64(20)

	// Completed entry: priming -> primed, bytes released, claimed copy keeps payload.
	claimed := q.claim_prime(2, u64(0xb2)) or {
		assert false, 'expected valid claim for slot 2'
		return
	}
	assert claimed.slot_id == 2
	assert claimed.status == .priming
	assert claimed.host_data == p2
	assert q.status_of(2) == .priming
	assert q.parked_bytes == u64(20)
	assert q.complete_prime(2)
	assert q.status_of(2) == .primed
	assert q.parked_bytes == u64(0)
	assert q.primes_done == u64(1)
	qe := dfq_entry(q, 2) or {
		assert false, 'expected primed queue entry'
		return
	}
	assert qe.host_data.len == 0
	// Complete/claim on non-priming states are rejected without double-releasing bytes.
	assert !q.complete_prime(2)
	assert q.primes_done == u64(1)
	assert q.parked_bytes == u64(0)
	if _ := q.claim_prime(2, u64(0xb2)) {
		assert false, 'primed entry must not be claimable again'
		return
	}
	// complete on a still-parked entry must fail and preserve byte accounting.
	p3 := dfq_bytes(12, 33)
	assert q.park_prefill_data(3, 32, 2, u64(12), u64(0xc3), 120, 1, p3)
	assert !q.complete_prime(3)
	assert q.status_of(3) == .parked
	assert q.parked_bytes == u64(12)

	// Rollback: claiming (priming) then invalidating releases bytes and removes entry.
	p4 := dfq_bytes(14, 44)
	assert q.park_prefill_data(4, 48, 2, u64(14), u64(0xd4), 130, 1, p4)
	claimed4 := q.claim_prime(4, u64(0xd4)) or {
		assert false, 'expected valid claim for slot 4'
		return
	}
	assert claimed4.status == .priming
	assert q.parked_bytes == u64(26)
	assert q.invalidate_slot(4)
	assert q.status_of(4) == .idle
	assert q.parked_bytes == u64(12)
	assert q.invalidate_slot(4) == false
	// Invalidating a primed entry releases no bytes and returns true while present.
	assert q.invalidate_slot(2)
	assert q.parked_bytes == u64(12)
	// Invalidate remaining parked entry clears all residual state.
	assert q.invalidate_slot(3)
	assert q.entries.len == 0
	assert q.parked_bytes == u64(0)
	assert q.evictions == u64(0)
	assert q.invalidate_slot(3) == false
}

fn test_dflash_prime_queue_eviction_tiebreak_and_transactional_replacement() {
	// Eviction tie-break: lowest priority first; equal priority evicts oldest parked_at_ms.
	mut q := new_dflash_prime_queue(3, 1000)
	assert q.park_prefill_data(1, 16, 2, u64(100), u64(1), 200, 5, dfq_bytes(100, 1))
	assert q.park_prefill_data(2, 16, 2, u64(100), u64(2), 300, 1, dfq_bytes(100, 2))
	assert q.park_prefill_data(3, 16, 2, u64(100), u64(3), 100, 1, dfq_bytes(100, 3))
	assert q.entries.len == 3
	assert q.parked_bytes == u64(300)
	assert q.park_prefill_data(4, 16, 2, u64(100), u64(4), 150, 2, dfq_bytes(100, 4))
	assert q.evictions == u64(1)
	assert q.status_of(3) == .idle
	assert q.status_of(2) == .parked
	assert q.status_of(1) == .parked
	assert q.status_of(4) == .parked
	assert q.parked_bytes == u64(300)
	assert dfq_slots(q) == [1, 2, 4]

	// Completed (.primed) entries are reclaimed before parked victims.
	mut q_primed := new_dflash_prime_queue(2, 1000)
	assert q_primed.park_prefill_data(1, 8, 2, u64(10), u64(11), 1, 1, dfq_bytes(10, 1))
	c1 := q_primed.claim_prime(1, u64(11)) or {
		assert false, 'expected claim'
		return
	}
	assert c1.slot_id == 1
	assert q_primed.complete_prime(1)
	assert q_primed.park_prefill_data(2, 8, 2, u64(10), u64(22), 2, 1, dfq_bytes(10, 2))
	assert q_primed.entries.len == 2
	assert q_primed.park_prefill_data(3, 8, 2, u64(10), u64(33), 3, 1, dfq_bytes(10, 3))
	assert q_primed.status_of(1) == .idle
	assert q_primed.status_of(2) == .parked
	assert q_primed.status_of(3) == .parked
	assert q_primed.evictions == u64(1)
	assert q_primed.parked_bytes == u64(20)

	// Transactional replacement: a replacement that cannot fit behind a non-evictable
	// priming entry must NOT first destroy the slot's existing parked entry.
	mut q_tx := new_dflash_prime_queue(4, 100)
	old_payload := dfq_bytes(60, 7)
	assert q_tx.park_prefill_data(1, 32, 2, u64(60), u64(0x1), 10, 1, old_payload)
	assert q_tx.park_prefill_data(2, 32, 2, u64(40), u64(0x2), 20, 2, dfq_bytes(40, 8))
	claimed_tx := q_tx.claim_prime(2, u64(0x2)) or {
		assert false, 'expected priming claim'
		return
	}
	assert claimed_tx.status == .priming
	assert q_tx.parked_bytes == u64(100)
	// Budget 40 (priming slot 2) + 80 = 120 > 100 and the only other entry is priming,
	// so replacement of slot 1 cannot be admitted. Existing slot 1 must survive.
	replacement := dfq_bytes(80, 9)
	assert !q_tx.park_prefill_data(1, 64, 2, u64(80), u64(0x3), 30, 1, replacement)
	assert q_tx.status_of(1) == .parked
	assert q_tx.status_of(2) == .priming
	e1 := dfq_entry(q_tx, 1) or {
		assert false, 'slot 1 entry destroyed by rejected replacement'
		return
	}
	assert e1.context_hash == u64(0x1)
	assert e1.host_data == old_payload
	assert q_tx.entries.len == 2
	assert q_tx.parked_bytes == u64(100)
	assert q_tx.evictions == u64(0)

	// A replacement that does fit replaces atomically and updates accounting.
	mut q_fit := new_dflash_prime_queue(4, 100)
	assert q_fit.park_prefill_data(1, 32, 2, u64(60), u64(0x10), 10, 1, dfq_bytes(60, 1))
	assert q_fit.park_prefill_data(2, 32, 2, u64(40), u64(0x20), 20, 2, dfq_bytes(40, 2))
	new60 := dfq_bytes(50, 3)
	assert q_fit.park_prefill_data(1, 64, 2, u64(50), u64(0x30), 30, 5, new60)
	assert q_fit.entries.len == 2
	assert q_fit.parked_bytes == u64(90)
	assert q_fit.evictions == u64(0)
	ef := dfq_entry(q_fit, 1) or {
		assert false, 'expected replacement entry'
		return
	}
	assert ef.host_data == new60
	assert ef.context_hash == u64(0x30)
	assert q_fit.status_of(2) == .parked

	// Oversized replacement validation preserves existing entry untouched.
	mut q_over := new_dflash_prime_queue(4, 100)
	old := dfq_bytes(60, 5)
	assert q_over.park_prefill_data(1, 32, 2, u64(60), u64(0x40), 10, 1, old)
	assert !q_over.park_prefill_data(1, 32, 2, u64(101), u64(0x41), 20, 1, dfq_bytes(101, 6))
	assert q_over.status_of(1) == .parked
	assert q_over.parked_bytes == u64(60)
	eo := dfq_entry(q_over, 1) or {
		assert false, 'oversized replacement destroyed slot 1'
		return
	}
	assert eo.host_data == old
}

fn test_dflash_prime_queue_defaults_and_multi_call_cleanup() {
	// Defaults fall back for non-positive constructor arguments.
	q0 := new_dflash_prime_queue(0, 0)
	assert q0.max_entries == 32
	assert q0.max_parked_bytes == u64(256 * 1024 * 1024)
	assert q0.entries.len == 0
	q_neg := new_dflash_prime_queue(-5, u64(0))
	assert q_neg.max_entries == 32
	assert q_neg.max_parked_bytes == u64(256 * 1024 * 1024)

	// Consecutive park->claim->complete cycles across slot reuse keep counters/bytes exact.
	mut q := new_dflash_prime_queue(2, 150)
	p1 := dfq_bytes(50, 10)
	assert q.park_prefill_data(10, 32, 2, u64(50), u64(0x101), 1, 1, p1)
	c1 := q.claim_prime(10, u64(0x101)) or {
		assert false, 'cycle 1 claim failed'
		return
	}
	assert c1.host_data == p1
	assert q.complete_prime(10)
	assert q.primes_done == u64(1)
	assert q.parked_bytes == u64(0)

	p2 := dfq_bytes(60, 20)
	assert q.park_prefill_data(10, 64, 2, u64(60), u64(0x202), 2, 2, p2)
	assert q.status_of(10) == .parked
	assert q.parked_bytes == u64(60)
	c2 := q.claim_prime(10, u64(0x202)) or {
		assert false, 'cycle 2 claim failed'
		return
	}
	assert c2.host_data == p2
	assert q.complete_prime(10)
	assert q.primes_done == u64(2)
	assert q.parked_bytes == u64(0)
	p3 := dfq_bytes(70, 30)
	assert q.park_prefill_data(11, 96, 3, u64(70), u64(0x303), 3, 3, p3)
	assert q.status_of(11) == .parked
	assert q.parked_bytes == u64(70)
	assert q.invalidate_slot(10)
	assert q.invalidate_slot(11)
	assert q.entries.len == 0
	assert q.parked_bytes == u64(0)
	assert q.status_of(10) == .idle
	assert q.status_of(11) == .idle

	// prime_queue_status mirrors status_of on the controller-owned queue.
	mut sc := new_spec_controller(8, true, true)
	sc.dflash_prime_queue = new_dflash_prime_queue(2, 256)
	assert prime_queue_status(&sc.dflash_prime_queue, 1) == .idle
	assert sc.dflash_prime_queue.park_prefill_data(1, 16, 2, u64(8), u64(0x9), 1, 1, dfq_bytes(8, 1))
	assert prime_queue_status(&sc.dflash_prime_queue, 1) == .parked
	cc := sc.dflash_prime_queue.claim_prime(1, u64(0x9)) or {
		assert false, 'expected claim via controller queue'
		return
	}
	assert cc.slot_id == 1
	assert prime_queue_status(&sc.dflash_prime_queue, 1) == .priming
	assert sc.dflash_prime_queue.complete_prime(1)
	assert prime_queue_status(&sc.dflash_prime_queue, 1) == .primed
	assert sc.dflash_prime_queue.parked_bytes == u64(0)
}
