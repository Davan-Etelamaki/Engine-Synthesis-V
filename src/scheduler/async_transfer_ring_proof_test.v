// Scope: Priority async transfer ring epoch cancellation, wrap-around, and head-of-line isolation.
// Targets: AsyncTransferRing logical cap rounding, urgent epoch dispatch, and bounce-slot exhaustion.
// Invariants: O(1) epoch cancellation and non-disk transfers never stall behind blocked disk_to_dev commands.
module scheduler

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
