// Scope: AlignedRingAllocator 4 KiB alignment, wrap-around, and DiskTier aligned_pool byte-cap invariants.
// Targets: ensure_init, slot acquire/release, oversized rejection, 3x wrap-around cycles, release_aligned_buf, clear_aligned_pool.
// Invariants: every active slot is distinct and 4096-byte aligned; invalid or exhausted requests return nil;
//   DiskTier.aligned_pool retains at most aligned_pool_max_bytes and frees excess buffers cleanly.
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

fn test_aligned_pool_byte_cap_enforced() {
	mut dt := DiskTier{}
	defer {
		dt.clear_aligned_pool()
	}
	assert aligned_pool_max_bytes == u64(8 * 1024 * 1024)

	// Single oversized buffer (> aligned_pool_max_bytes) must be freed, never retained.
	huge_need := int(aligned_pool_max_bytes) + 4096
	huge_ptr, huge_cap := dt.acquire_aligned_buf(huge_need)
	assert huge_ptr != unsafe { nil } && huge_cap >= huge_need
	dt.release_aligned_buf(huge_ptr, huge_cap)
	assert dt.aligned_pool.len == 0

	// Three 4 MiB buffers: first two fill the 8 MiB cap; third is freed immediately.
	four_mib := 4 * 1024 * 1024
	p1, c1 := dt.acquire_aligned_buf(four_mib)
	p2, c2 := dt.acquire_aligned_buf(four_mib)
	p3, c3 := dt.acquire_aligned_buf(four_mib)
	assert p1 != unsafe { nil } && p2 != unsafe { nil } && p3 != unsafe { nil }
	dt.release_aligned_buf(p1, c1)
	assert dt.aligned_pool.len == 1
	dt.release_aligned_buf(p2, c2)
	assert dt.aligned_pool.len == 2
	dt.release_aligned_buf(p3, c3)
	assert dt.aligned_pool.len == 2
	mut retained := u64(0)
	for b in dt.aligned_pool {
		retained += u64(b.cap)
	}
	assert retained <= aligned_pool_max_bytes

	// Re-acquire reuses a pooled 4 MiB buffer without allocating a new one.
	pr, cr := dt.acquire_aligned_buf(four_mib)
	assert pr == p1 || pr == p2
	assert cr == four_mib
	assert dt.aligned_pool.len == 1
	dt.release_aligned_buf(pr, cr)
	assert dt.aligned_pool.len == 2
	dt.clear_aligned_pool()
	assert dt.aligned_pool.len == 0

	// Exact cap == aligned_pool_max_bytes (single 8 MiB buffer) is retained.
	exact_cap := int(aligned_pool_max_bytes)
	pe, ce := dt.acquire_aligned_buf(exact_cap)
	assert pe != unsafe { nil } && ce == exact_cap
	dt.release_aligned_buf(pe, ce)
	assert dt.aligned_pool.len == 1
	dt.clear_aligned_pool()
	assert dt.aligned_pool.len == 0

	// Exact entry count limit: 8x 1 MiB buffers retained, 9th 1 MiB buffer freed.
	one_mib := 1024 * 1024
	mut one_ptrs := []voidptr{cap: 9}
	mut one_caps := []int{cap: 9}
	for _ in 0 .. 9 {
		p, c := dt.acquire_aligned_buf(one_mib)
		assert p != unsafe { nil } && c == one_mib
		one_ptrs << p
		one_caps << c
	}
	for i in 0 .. 8 {
		dt.release_aligned_buf(one_ptrs[i], one_caps[i])
		assert dt.aligned_pool.len == i + 1
	}
	dt.release_aligned_buf(one_ptrs[8], one_caps[8])
	assert dt.aligned_pool.len == 8
	dt.clear_aligned_pool()
	assert dt.aligned_pool.len == 0
}
