// Scope: Priority async transfer ring epoch cancellation, wrap-around, and head-of-line isolation.
// Targets: AsyncTransferRing logical cap rounding, urgent epoch dispatch, and bounce-slot exhaustion.
// Invariants: O(1) epoch cancellation and non-disk transfers never stall behind blocked disk_to_dev commands.
module infra

fn test_proof_async_transfer_ring_o1_epoch_cancellation() {
	mut ring := new_async_transfer_ring(8, 2) or {
		assert false, 'new_async_transfer_ring failed: ${err}'
		return
	}
	urg_id := ring.enqueue(.urgent, .host_to_dev, 0x100, 0x200, 1024) or { panic(err) }
	_ = ring.enqueue(.normal, .host_to_dev, 0x300, 0x400, 1024) or { panic(err) }
	_ = ring.enqueue(.normal, .dev_to_host, 0x500, 0x600, 1024) or { panic(err) }
	_ = ring.enqueue(.background, .host_to_dev, 0x700, 0x800, 1024) or { panic(err) }

	ep := ring.advance_cancel_epoch()
	assert ep == 2
	assert ring.dropped_stale_count == 3
	u, n, b := ring.pending_counts()
	assert u == 1 && n == 0 && b == 0

	// Urgent command from epoch 1 must still dispatch cleanly.
	c := ring.dispatch_next() or {
		assert false, 'urgent command must survive epoch cancellation: ${err}'
		return
	}
	assert c.id == urg_id
	assert c.priority == .urgent
}

fn test_proof_async_transfer_ring_circular_wrap_around() {
	// Non-power-of-2 cap (6) rounds internal ring to 8 while enforcing logical cap 6.
	mut ring := new_async_transfer_ring(6, 4) or {
		assert false, 'new_async_transfer_ring failed: ${err}'
		return
	}
	// Push and pop 24 commands (4x capacity) to exercise wrap-around thoroughly.
	mut expected_id := u64(1)
	for round in 0 .. 6 {
		mut ids := []u64{}
		for k in 0 .. 4 {
			id := ring.enqueue(.normal, .host_to_dev, u64(round * 100 + k), 0x1000, 512) or {
				assert false, 'enqueue failed at round ${round}, k=${k}: ${err}'
				return
			}
			ids << id
		}
		for k in 0 .. 4 {
			cmd := ring.dispatch_next() or {
				assert false, 'dispatch failed at round ${round}, k=${k}: ${err}'
				return
			}
			assert cmd.id == ids[k]
			assert cmd.id == expected_id
			expected_id++
		}
	}
	u, n, b := ring.pending_counts()
	assert u == 0 && n == 0 && b == 0
}

fn test_proof_async_transfer_ring_zero_hol_blocking_when_no_bounce_slots() {
	mut ring := new_async_transfer_ring(8, 1) or {
		assert false, 'new_async_transfer_ring failed: ${err}'
		return
	}
	// Consume the sole bounce slot with an in-flight disk_to_dev transfer.
	d2d_inflight := ring.enqueue(.urgent, .disk_to_dev, 0x1000, 0x2000, 4096) or { panic(err) }
	c0 := ring.dispatch_next() or { panic(err) }
	assert c0.id == d2d_inflight
	assert ring.bounce_slots_free == 0

	// Enqueue a blocked disk_to_dev at the head of urgent, followed by host_to_dev
	// and dev_to_host in urgent, and a host_to_dev in normal.
	d2d_blocked := ring.enqueue(.urgent, .disk_to_dev, 0x3000, 0x4000, 4096) or { panic(err) }
	h2d_urg := ring.enqueue(.urgent, .host_to_dev, 0x5000, 0x6000, 4096) or { panic(err) }
	d2h_urg := ring.enqueue(.urgent, .dev_to_host, 0x7000, 0x8000, 4096) or { panic(err) }
	h2d_norm := ring.enqueue(.normal, .host_to_dev, 0x9000, 0xa000, 4096) or { panic(err) }

	// Non-disk_to_dev commands must dispatch unblocked despite d2d_blocked at head.
	c1 := ring.dispatch_next() or {
		assert false, 'host_to_dev must not be HOL-blocked: ${err}'
		return
	}
	assert c1.id == h2d_urg && c1.direction == .host_to_dev

	c2 := ring.dispatch_next() or {
		assert false, 'dev_to_host must not be HOL-blocked: ${err}'
		return
	}
	assert c2.id == d2h_urg && c2.direction == .dev_to_host

	c3 := ring.dispatch_next() or {
		assert false, 'lower-tier host_to_dev must not be HOL-blocked: ${err}'
		return
	}
	assert c3.id == h2d_norm && c3.priority == .normal

	// Now only d2d_blocked remains and bounce_slots_free == 0 -> must error.
	if _ := ring.dispatch_next() {
		assert false, 'expected bounce slot exhaustion error when only disk_to_dev remains'
	}

	// Complete the in-flight disk_to_dev to free the bounce slot -> d2d_blocked dispatches.
	_ = ring.complete_transfer(d2d_inflight, false) or { panic(err) }
	assert ring.bounce_slots_free == 1
	c4 := ring.dispatch_next() or {
		assert false, 'blocked disk_to_dev must dispatch once bounce slot frees: ${err}'
		return
	}
	assert c4.id == d2d_blocked && c4.direction == .disk_to_dev
	assert ring.bounce_slots_free == 0
}

fn test_proof_async_transfer_ring_ooo_bounce_slots_and_completion_prune() {
	mut ring := new_async_transfer_ring(8, 3) or {
		assert false, 'new_async_transfer_ring failed: ${err}'
		return
	}
	id0 := ring.enqueue(.normal, .disk_to_dev, 0x1000, 0x2000, 1024) or { panic(err) }
	id1 := ring.enqueue(.normal, .disk_to_dev, 0x3000, 0x4000, 1024) or { panic(err) }
	id2 := ring.enqueue(.normal, .disk_to_dev, 0x5000, 0x6000, 1024) or { panic(err) }
	c0 := ring.dispatch_next() or { panic(err) }
	c1 := ring.dispatch_next() or { panic(err) }
	c2 := ring.dispatch_next() or { panic(err) }
	assert c0.id == id0 && c1.id == id1 && c2.id == id2
	assert c0.bounce_slot != c1.bounce_slot
	assert c1.bounce_slot != c2.bounce_slot
	assert c0.bounce_slot != c2.bounce_slot
	assert ring.bounce_slots_free == 0

	// Complete the middle transfer out of order; next dispatch must reuse c1's slot without colliding.
	_ = ring.complete_transfer(c1.id, false) or { panic(err) }
	assert ring.bounce_slots_free == 1
	id3 := ring.enqueue(.normal, .disk_to_dev, 0x7000, 0x8000, 1024) or { panic(err) }
	c3 := ring.dispatch_next() or { panic(err) }
	assert c3.id == id3
	assert c3.bounce_slot == c1.bounce_slot
	assert c3.bounce_slot != c0.bounce_slot && c3.bounce_slot != c2.bounce_slot

	// Complete remaining transfers and verify completions map is pruned cleanly on read.
	_ = ring.complete_transfer(c0.id, false) or { panic(err) }
	_ = ring.complete_transfer(c2.id, false) or { panic(err) }
	_ = ring.complete_transfer(c3.id, false) or { panic(err) }
	assert ring.completions.len == 4
	assert (ring.read_completion_payload_safe(c0.id) or { panic(err) }) == c0.id
	assert (ring.read_completion_payload_safe(c1.id) or { panic(err) }) == c1.id
	assert (ring.read_completion_payload_safe(c2.id) or { panic(err) }) == c2.id
	assert (ring.read_completion_payload_safe(c3.id) or { panic(err) }) == c3.id
	assert ring.completions.len == 0
	assert ring.bounce_slots_free == 3
}

fn test_proof_async_transfer_ring_completions_cap_evicts_oldest() {
	// Default floor cap: per_tier_cap=8 -> max(8*2, 1024) == 1024.
	mut ring := new_async_transfer_ring(8, 2) or { panic(err) }
	assert ring.completions_cap() == 1024
	for i := 0; i < 1030; i++ {
		id := ring.enqueue(.normal, .host_to_dev, u64(0x1000 + i), u64(0x2000 + i), 64) or {
			panic(err)
		}
		c := ring.dispatch_next() or { panic(err) }
		assert c.id == id
		_ = ring.complete_transfer(id, false) or { panic(err) }
		assert ring.completions.len <= 1024
	}
	assert ring.completions.len == 1024
	// Oldest 6 completions (1..6) were evicted and must fail closed on read.
	for evicted := u64(1); evicted <= 6; evicted++ {
		if _ := ring.read_completion_payload_safe(evicted) {
			assert false, 'expected evicted completion cmd_id=${evicted} to fail closed'
		}
	}
	// Newest completion (1030) and oldest retained (7) remain intact.
	assert (ring.read_completion_payload_safe(7) or { panic(err) }) == 7
	assert (ring.read_completion_payload_safe(1030) or { panic(err) }) == 1030
	assert ring.completions.len == 1022

	// Scaled cap: per_tier_cap=600 -> max(600*2, 1024) == 1200.
	ring_scaled := new_async_transfer_ring(600, 1) or { panic(err) }
	assert ring_scaled.completions_cap() == 1200

	// Overflow saturation: per_tier_cap > 536870911 saturates to 1073741822 (never drops to 1024).
	ring_sat := AsyncTransferRing{
		per_tier_cap: 536870912
	}
	assert ring_sat.completions_cap() == transfer_completions_max_cap
	assert ring_sat.completions_cap() == 1073741822
	ring_sat_huge := AsyncTransferRing{
		per_tier_cap: 2000000000
	}
	assert ring_sat_huge.completions_cap() == 1073741822
	assert ring.evicted_completions_count == 6

	// Out-of-order completion eviction & faulted-completion eviction:
	// complete id=2 before id=1 (faulted), then fill past 1024 -> oldest cmd_id (1, faulted) is evicted first.
	mut ring_ooo := new_async_transfer_ring(8, 2) or { panic(err) }
	id1 := ring_ooo.enqueue(.normal, .host_to_dev, 0x1000, 0x2000, 64) or { panic(err) }
	id2 := ring_ooo.enqueue(.normal, .host_to_dev, 0x1000, 0x2000, 64) or { panic(err) }
	_ = ring_ooo.dispatch_next() or { panic(err) }
	_ = ring_ooo.dispatch_next() or { panic(err) }
	_ = ring_ooo.complete_transfer(id2, false) or { panic(err) }
	_ = ring_ooo.complete_transfer(id1, true) or { panic(err) }
	for i := 0; i < 1023; i++ {
		nid := ring_ooo.enqueue(.normal, .host_to_dev, 0x1000, 0x2000, 64) or { panic(err) }
		_ = ring_ooo.dispatch_next() or { panic(err) }
		_ = ring_ooo.complete_transfer(nid, false) or { panic(err) }
	}
	assert ring_ooo.completions.len == 1024
	assert ring_ooo.evicted_completions_count == 1
	assert id1 !in ring_ooo.completions
	assert id2 in ring_ooo.completions
	mut ev_err := ''
	_ = ring_ooo.read_completion_payload_safe(id1) or {
		ev_err = err.msg()
		u64(0)
	}
	assert ev_err.contains('evicted')
	assert (ring_ooo.read_completion_payload_safe(id2) or { panic(err) }) == id2
}
