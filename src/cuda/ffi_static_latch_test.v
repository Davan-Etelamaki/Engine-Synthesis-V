// Scope: Pure-CPU steady-state post-warmup growth latch tests for GraphBucketRunner
// tracking maps, host RAM reservations, pinned allocation bookkeeping, and CPU stub guards.
// Targets: GraphBucketRunner reuse/eviction/sightings bounds, reserve_host_ram,
// track_pinned_alloc/free, pinned_allocs count latch, and malloc_device CPU stub guard.
module cuda

fn slatch_key(bucket_rows int, max_seq_pages int, slot_id int) GraphBucketKey {
	return GraphBucketKey{
		bucket_rows:   bucket_rows
		max_seq_pages: max_seq_pages
		rows:          bucket_rows
		bsz:           1
		slot_id:       slot_id
	}
}

fn test_static_latch_graph_bucket_runner_steady_state_and_churn() {
	mut r := new_graph_bucket_runner([1, 2, 4, 8], 16)
	r.max_cached_graphs = 8
	r.tier_ways = 2
	r.sighting_need = 2
	// Idempotent safety cleanup if an assertion fails before explicit destroy below.
	defer {
		r.destroy()
	}

	// Warmup: populate 4 shapes x 2 moving variants = 8 live graphs.
	shapes := [1, 2, 4, 8]
	mut warm_keys := []GraphBucketKey{cap: 8}
	for b in shapes {
		for s := 1; s <= 2; s++ {
			k := slatch_key(b, 16, s)
			assert r.should_capture(k)
			_ = r.update_or_instantiate_cpu(k, true) or { panic(err) }
			warm_keys << k
		}
	}
	base_entries := r.entries.len
	base_sightings := r.sightings.len
	base_guard := r.graph_guard_captured_keys.len
	base_tier_ev := r.tier_evictions
	base_lane_slots := r.host_lane_slots.len
	assert base_entries == 8
	assert base_lane_slots == 0

	// Steady-state reuse latch: 200 full cycles must show zero map/eviction growth.
	sp := StreamPair{}
	mut want_hits := r.exec_update_hits
	for cycle := 0; cycle < 200; cycle++ {
		k := warm_keys[cycle % warm_keys.len]
		assert !r.should_capture(k)
		updated := r.update_or_instantiate_cpu(k, true) or { panic(err) }
		assert updated
		want_hits++
		mut e := r.get_or_alloc(k) or { panic(err) }
		assert r.launch_entry(mut e, k, k.bucket_rows, 1, &sp) or { panic(err) }
		assert r.entries.len == base_entries
		assert r.sightings.len == base_sightings
		assert r.graph_guard_captured_keys.len == base_guard
		assert r.tier_evictions == base_tier_ev
		assert r.host_lane_slots.len == base_lane_slots
	}
	assert r.exec_update_hits == want_hits

	// Eviction churn latch: 128 new moving variants (16x capacity) leave zero tombstones.
	for round := 3; round <= 34; round++ {
		for b in shapes {
			k := slatch_key(b, 16, round)
			_ = r.should_capture(k)
			_ = r.update_or_instantiate_cpu(k, false) or { panic(err) }
			assert r.entries.len <= r.max_cached_graphs
			assert r.sightings.len <= graph_runner_max_sightings
			// Evicted slot from 2 rounds ago must be deleted from every tracking map.
			old_k := slatch_key(b, 16, round - 2).str_key()
			assert old_k !in r.entries
			assert old_k !in r.sightings
			assert old_k !in r.graph_guard_captured_keys
		}
	}
	assert r.tier_evictions >= u64(128)

	// Transient one-shot flood: sightings map never exceeds graph_runner_max_sightings.
	for i := 0; i < 1500; i++ {
		k := GraphBucketKey{
			bucket_rows:   8
			max_seq_pages: 16
			rows:          5
			bsz:           1
			slot_id:       10000 + i
		}
		_ = r.should_capture(k)
		assert r.sightings.len <= graph_runner_max_sightings
	}

	// Teardown clears all tracking maps and resets guard sequence id.
	r.invalidate_captured()
	assert r.sightings.len == 0
	assert r.graph_guard_captured_keys.len == 0
	assert r.graph_guard_next_id == 1
	r.destroy()
	assert r.entries.len == 0
	assert r.host_lane_slots.len == 0
	// Second destroy (via defer above) must remain idempotent.
}

fn test_static_latch_host_ram_and_pinned_tracking_zero_drift() {
	mut g := g_host_ram_guard
	// Warmup one reserve/release + pinned alloc/free cycle.
	w_res := reserve_host_ram(4096, 'slatch_warmup') or { panic(err) }
	release_host_ram_reservation(w_res)
	w_ptr := unsafe { voidptr(u64(0x310000)) }
	track_pinned_alloc(w_ptr, 4096)
	track_pinned_free(w_ptr)

	_, _, base_reserved := host_ram_guard_stats()
	g.mu.lock()
	base_pinned := g.pinned_live_bytes
	base_allocs := g.pinned_allocs.len
	g.mu.unlock()

	// Steady-state loop across varied sizes, overwrite-in-place, duplicate and nil frees.
	sizes := [u64(0), 4096, 65536, 1048576]
	p_a := unsafe { voidptr(u64(0x320000)) }
	p_b := unsafe { voidptr(u64(0x330000)) }
	for i := 0; i < 128; i++ {
		sz := sizes[i % sizes.len]
		r1 := reserve_host_ram(sz, 'slatch_loop') or { panic(err) }
		release_host_ram_reservation(r1)
		track_pinned_alloc(p_a, 4096)
		track_pinned_alloc(p_b, 8192)
		track_pinned_alloc(p_a, 16384)
		g.mu.lock()
		mid_pinned := g.pinned_live_bytes
		mid_allocs := g.pinned_allocs.len
		g.mu.unlock()
		assert mid_pinned == base_pinned + 24576
		assert mid_allocs == base_allocs + 2
		track_pinned_free(p_b)
		track_pinned_free(p_a)
		track_pinned_free(p_a) // duplicate free must be a no-op
		track_pinned_free(unsafe { nil })
		_, _, cur_reserved := host_ram_guard_stats()
		g.mu.lock()
		cur_pinned := g.pinned_live_bytes
		cur_allocs := g.pinned_allocs.len
		g.mu.unlock()
		assert cur_reserved == base_reserved, 'reserved drift at cycle ${i}: ${cur_reserved} != ${base_reserved}'
		assert cur_pinned == base_pinned, 'pinned drift at cycle ${i}: ${cur_pinned} != ${base_pinned}'
		assert cur_allocs == base_allocs, 'pinned_allocs count drift at cycle ${i}: ${cur_allocs} != ${base_allocs}'
	}

	// Oversized reservation fails closed without altering latched counters.
	mut ov_err := false
	_ = reserve_host_ram(~u64(0), 'slatch_overflow') or {
		ov_err = true
		u64(0)
	}
	assert ov_err
	_, _, end_reserved := host_ram_guard_stats()
	g.mu.lock()
	end_pinned := g.pinned_live_bytes
	end_allocs := g.pinned_allocs.len
	g.mu.unlock()
	assert end_reserved == base_reserved
	assert end_pinned == base_pinned
	assert end_allocs == base_allocs
}

fn test_static_latch_cpu_stub_guard() {
	if !is_cuda_enabled() {
		mut cpu_err := false
		_ = malloc_device(64) or {
			cpu_err = true
			unsafe { nil }
		}
		assert cpu_err
		free_device(unsafe { nil })
	}
}
