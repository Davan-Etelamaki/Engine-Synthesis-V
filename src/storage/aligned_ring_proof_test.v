// Scope: AlignedRingAllocator 4 KiB alignment, exhaustion handling, and wrap-around invariants.
// Targets: ensure_init, slot acquire/release, oversized rejection, and 3x wrap-around cycles.
// Invariants: every active slot is distinct and 4096-byte aligned; invalid or exhausted requests return nil.
module storage

fn test_aligned_ring_allocator_4k_alignment_and_wraparound() {
	mut ring := AlignedRingAllocator{}
	defer {
		ring.clear()
	}

	assert ring.ensure_init()
	assert ring.base != unsafe { nil }
	assert u64(ring.base) % 4096 == 0
	assert ring.slots == aligned_ring_default_slots
	assert ring.slot_size == aligned_ring_default_slot_bytes

	// Acquire all 16 slots: every pointer must be 4096-byte aligned and distinct.
	mut ptrs := []voidptr{cap: aligned_ring_default_slots}
	mut seen := map[u64]bool{}
	for _ in 0 .. aligned_ring_default_slots {
		p, cap := ring.acquire(4096)
		assert p != unsafe { nil }
		assert cap == aligned_ring_default_slot_bytes
		addr := u64(p)
		assert addr % 4096 == 0
		assert addr !in seen
		seen[addr] = true
		ptrs << p
	}

	// Exhausted ring returns (nil, 0).
	nil_p, nil_cap := ring.acquire(4096)
	assert nil_p == unsafe { nil }
	assert nil_cap == 0

	// Oversized or non-positive request returns (nil, 0).
	ov_p, ov_cap := ring.acquire(aligned_ring_default_slot_bytes + 4096)
	assert ov_p == unsafe { nil }
	assert ov_cap == 0
	z_p, z_cap := ring.acquire(0)
	assert z_p == unsafe { nil }
	assert z_cap == 0

	// Release all slots and perform 3 full wrap-around cycles verifying 4096-byte alignment.
	for p in ptrs {
		assert ring.release(p)
	}
	assert ring.in_use == 0

	for _ in 0 .. aligned_ring_default_slots * 3 {
		p, cap := ring.acquire(8192)
		assert p != unsafe { nil }
		assert cap == aligned_ring_default_slot_bytes
		assert u64(p) % 4096 == 0
		assert ring.release(p)
	}
	assert ring.in_use == 0
}
