// Scope: Unit and concurrency tests for 64-byte-padded lock-free fetch_max LRU shards (H342+H409) and HostKvStreamPool zstd_1 swap integration (H412).
// Targets: PaddedLruStampSlot, PaddedLruShardTracker, HotSlotTracker.touch/remove, HostKvStreamPool.put_page/get_page/get_page_h2d_async_sync_info/reclaim_empty_slabs/free_all.
// Invariants: exact 64 B alignment and stride, shard cap <= 4096, zero-safety, max_u64 saturation without wrap, zero regressive or torn timestamps under 8-thread contention, unframed bypass, live swap_stored_bytes accounting, transactional overwrite, raw_length validation.
// Roofline: O(1) lock-free per-shard timestamping and single reusable CCtx/DCtx across pages.
module alloc

import cuda
import kv.codecs

fn encode_sentinel_ts(seq u32) u64 {
	hi := u64(if seq == 0 { u32(1) } else { seq })
	lo := u64(~u32(hi))
	return (hi << 32) | lo
}

fn is_valid_sentinel_ts(ts u64) bool {
	if ts == 0 {
		return true
	}
	hi := u32(ts >> 32)
	lo := u32(ts & 0xffffffff)
	return hi != 0 && lo == ~hi
}

fn test_padded_lru_slot_size_alignment_stride_and_caps() {
	assert sizeof(PaddedLruStampSlot) == hot_lru_cache_line_bytes
	mut tr := new_padded_lru_shard_tracker(64)
	defer {
		tr.close()
	}
	assert tr.shard_count == 64
	assert tr.slots_ptr != unsafe { nil }
	addr0 := u64(voidptr(unsafe { &tr.slots_ptr[0].stamp }))
	addr1 := u64(voidptr(unsafe { &tr.slots_ptr[1].stamp }))
	assert addr0 % u64(hot_lru_cache_line_bytes) == 0
	assert addr1 - addr0 == u64(hot_lru_cache_line_bytes)

	// Theorem XLVI bounds: <= 0 clamps to 1; > max clamps to hot_lru_max_shards; non-pow2 rounds up.
	mut t0 := new_padded_lru_shard_tracker(0)
	defer { t0.close() }
	mut tneg := new_padded_lru_shard_tracker(-7)
	defer { tneg.close() }
	mut t5 := new_padded_lru_shard_tracker(5)
	defer { t5.close() }
	mut tmax := new_padded_lru_shard_tracker(1_000_000)
	defer { tmax.close() }
	assert t0.shard_count == 1
	assert tneg.shard_count == 1
	assert t5.shard_count == 8
	assert tmax.shard_count == hot_lru_max_shards
}

fn test_padded_lru_zero_safety_wrap_saturation_and_oob() {
	mut tr := new_padded_lru_shard_tracker(4)
	defer {
		tr.close()
	}
	// Untouched slot is 0; candidate 0 is rejected before any atomic load.
	assert tr.shard_stamp(0) == 0
	v0, u0 := tr.fetch_max_stamp(0, 0)
	assert v0 == 0 && !u0
	assert tr.shard_stamp(0) == 0

	// Out-of-bounds indices fail closed cleanly (and valid_shard_idx rejects exact upper bound without OOB read).
	assert !valid_shard_idx(-1, 4) && valid_shard_idx(0, 4) && valid_shard_idx(3, 4)
		&& !valid_shard_idx(4, 4)
	// Asymmetric truth table for posix_memalign success check (rc != 0 with non-nil stale ptr, rc == 0 with nil).
	assert alloc_succeeded(0, voidptr(tr))
	assert !alloc_succeeded(12, voidptr(tr))
	assert !alloc_succeeded(0, unsafe { nil })
	assert !alloc_succeeded(12, unsafe { nil })
	voob1, uoob1 := tr.fetch_max_stamp(-1, 99)
	voob2, uoob2 := tr.fetch_max_stamp(4, 99)
	assert voob1 == 0 && !uoob1 && voob2 == 0 && !uoob2
	assert tr.shard_stamp(-1) == 0 && tr.shard_stamp(4) == 0

	// Monotonic progression, exact-equality no-op (kills >= -> >), and regression rejection.
	v1, u1 := tr.fetch_max_stamp(1, 100)
	assert v1 == 100 && u1
	veq, ueq := tr.fetch_max_stamp(1, 100)
	assert veq == 100 && !ueq
	v2, u2 := tr.fetch_max_stamp(1, 50)
	assert v2 == 100 && !u2
	v3, u3 := tr.fetch_max_stamp(1, 0)
	assert v3 == 0 && !u3 && tr.shard_stamp(1) == 100

	// Wrap/max_u64 saturation: max_u64 sticks and smaller wrapped value never regresses.
	vmax, umax := tr.fetch_max_stamp(1, max_u64)
	assert vmax == max_u64 && umax
	vwrap, uwrap := tr.fetch_max_stamp(1, 42)
	assert vwrap == max_u64 && !uwrap
	assert tr.shard_stamp(1) == max_u64

	// read_monotonic_lru_ts is strictly non-zero and non-regressing on same thread.
	t_a := read_monotonic_lru_ts()
	t_b := read_monotonic_lru_ts()
	assert t_a > 0 && t_b >= t_a

	// Direct touch_shard, touch_key_shard, and max_stamp coverage.
	s_ts1 := tr.touch_shard(3)
	s_ts2 := tr.touch_shard(3)
	assert s_ts1 > 0 && s_ts2 >= s_ts1 && tr.shard_stamp(3) == s_ts2
	assert tr.touch_shard(-1) == 0 && tr.touch_shard(99) == 0
	assert tr.max_stamp() == max_u64

	pk := host_kv_page_key(77, 2)
	k_ts1 := tr.touch_key_shard(pk)
	k_ts2 := tr.touch_key_shard(pk)
	assert k_ts1 > 0 && k_ts2 >= k_ts1

	// Idempotent close fails closed on subsequent operations.
	tr.close()
	tr.close()
	assert tr.shard_stamp(1) == 0
	assert tr.max_stamp() == 0
	assert tr.touch_shard(0) == 0
	assert tr.touch_key_shard(pk) == 0
}

fn worker_fetch_max_shared(tr_ptr &PaddedLruShardTracker, tid int, iters int, bad_out &int) {
	mut tr := unsafe { tr_ptr }
	mut prev_shared := u64(0)
	mut prev_own := u64(0)
	for i := 1; i <= iters; i++ {
		seq := u32(i * 16 + tid + 1)
		cand := encode_sentinel_ts(seq)
		got_own, _ := tr.fetch_max_stamp(tid, cand)
		if !is_valid_sentinel_ts(got_own) || got_own < prev_own || got_own < cand {
			unsafe {
				*bad_out = 1
			}
			return
		}
		prev_own = got_own

		got_shared, _ := tr.fetch_max_stamp(8, cand)
		if !is_valid_sentinel_ts(got_shared) || got_shared < prev_shared || got_shared < cand {
			unsafe {
				*bad_out = 2
			}
			return
		}
		prev_shared = got_shared
	}
}

fn test_padded_lru_multithreaded_monotonicity_and_no_torn_reads() {
	mut tr := new_padded_lru_shard_tracker(16)
	defer {
		tr.close()
	}
	n_threads := 8
	iters := 4000
	mut bad := []int{len: n_threads}
	mut threads := []thread{cap: n_threads}
	for tid in 0 .. n_threads {
		threads << spawn worker_fetch_max_shared(tr, tid, iters, unsafe { &bad[tid] })
	}
	for th in threads {
		th.wait()
	}
	for tid in 0 .. n_threads {
		assert bad[tid] == 0, 'thread ${tid} saw regression or torn timestamp (code=${bad[tid]})'
		expected_own := encode_sentinel_ts(u32(iters * 16 + tid + 1))
		assert tr.shard_stamp(tid) == expected_own
	}
	expected_shared := encode_sentinel_ts(u32(iters * 16 + (n_threads - 1) + 1))
	assert tr.shard_stamp(8) == expected_shared
}

fn test_hot_slot_tracker_wires_padded_shards() {
	// Lazy allocation: budget 0 and fresh tracker allocate zero C-heap shards until touch().
	mut hst_zero := new_hot_slot_tracker(0)
	assert hst_zero.hot_shards == unsafe { nil }
	mut hst := new_hot_slot_tracker(2)
	assert hst.hot_shards == unsafe { nil }
	defer {
		hst.release_hot_shards()
	}
	k0 := host_kv_page_key(42, 0)
	k1 := host_kv_page_key(42, 1)
	hit0, ev0 := hst.touch(k0)
	assert !hit0 && ev0 == none
	assert hst.hot_shards != unsafe { nil }
	s0 := int((k0 ^ (k0 >> 16) ^ (k0 >> 32)) & hst.hot_shards.mask)
	ts0 := hst.hot_shards.shard_stamp(s0)
	assert ts0 > 0 && hst.hot_shards.max_stamp() >= ts0
	hit1, ev1 := hst.touch(k1)
	assert !hit1 && ev1 == none
	hit0_again, ev0_again := hst.touch(k0)
	assert hit0_again && ev0_again == none
	assert hst.hot_shards.shard_stamp(s0) >= ts0
	assert hst.remove(k0)
	assert hst.hot_shards != unsafe { nil } && hst.hot_shards.max_stamp() >= ts0
	assert hst.remove(k1)
	assert hst.hot_shards == unsafe { nil }

	// Repeated free_all() cycles release shards and leave hot_shards == nil until next touch().
	mut pool := new_host_kv_stream_pool(2, 8)
	assert pool.hot_tracker.hot_shards == unsafe { nil }
	for _ in 0 .. 10 {
		_, _ = pool.touch_hot_slot(1, 0)
		assert pool.hot_tracker.hot_shards != unsafe { nil }
		pool.free_all()
		assert pool.hot_tracker.hot_shards == unsafe { nil }
	}
}

fn test_host_kv_stream_pool_zstd_swap_roundtrip_and_reclaim() {
	mut pool := new_host_kv_stream_pool(4, 16)
	pool.swap_compression_enabled = true
	defer {
		pool.free_all()
	}
	// Structured 64 KiB page compresses well via zstd_1 when built with -d zstd.
	mut structured := []u8{len: 65536}
	for i in 0 .. structured.len {
		structured[i] = u8((i / 64) & 0x1f)
	}
	$if linux {
		$if zstd ? {
			// High-entropy 64 KiB page triggers incompressible-skip unframed raw bypass.
			mut dense := []u8{len: 65536}
			mut rng := u64(0x123456789abcdef0)
			for i in 0 .. dense.len {
				rng = codecs.splitmix64(rng + u64(i) + 1)
				dense[i] = u8(rng & 0xff)
			}
			pool.put_page(1, 0, structured) or { panic(err) }
			pool.put_page(1, 1, dense) or { panic(err) }
			assert pool.swap_codec != unsafe { nil }
			assert pool.swap_codec.ctx_allocs == 1
			assert pool.swap_compressed_puts == 1
			assert pool.swap_bypass_puts == 1
			assert pool.swap_codec.bytes_in == u64(131072)

			k_s := host_kv_page_key(1, 0)
			k_d := host_kv_page_key(1, 1)
			assert pool.pages[k_s].compressed
			assert pool.pages[k_s].length < structured.len / 2
			assert pool.swap_stored_bytes == u64(pool.pages[k_s].length)
			// Incompressible bypass stores unframed raw bytes (zero +24 B header overhead).
			assert !pool.pages[k_d].compressed
			assert pool.pages[k_d].length == dense.len

			got_s := pool.get_page(1, 0) or { panic(err) }
			got_d := pool.get_page(1, 1) or { panic(err) }
			assert got_s == structured
			assert got_d == dense

			// Verify compressed get_page_h2d_async_sync_info CPU path decodes raw length cleanly without GPU sync.
			h2d_len, h2d_did_sync := pool.get_page_h2d_async_sync_info(1, 0, unsafe { nil },
				cuda.Stream{}) or { panic(err) }
			assert h2d_len == structured.len && !h2d_did_sync

			// Raw length mismatch fails closed and increments misses.
			orig_len := pool.pages[k_s].length
			pool.pages[k_s] = HostPageEntry{
				...pool.pages[k_s]
				raw_length: structured.len + 7
			}
			if _ := pool.get_page(1, 0) {
				assert false, 'expected raw_length mismatch error from get_page'
			}
			prev_misses := pool.misses
			if _, _ := pool.get_page_h2d_async_sync_info(1, 0, unsafe { nil }, cuda.Stream{}) {
				assert false, 'expected raw_length mismatch error from get_page_h2d_async_sync_info'
			}
			assert pool.misses == prev_misses + 1
			pool.pages[k_s] = HostPageEntry{
				...pool.pages[k_s]
				raw_length: structured.len
				length:     orig_len
			}

			// Transactional overwrite with oversized raw entry leaves existing page and codec stats intact.
			mut huge_dense := []u8{len: 20 * 1024 * 1024}
			for i in 0 .. huge_dense.len {
				rng = codecs.splitmix64(rng + u64(i) + 1)
				huge_dense[i] = u8(rng & 0xff)
			}
			bi_before := pool.swap_codec.bytes_in
			bo_before := pool.swap_codec.bytes_out
			pc_before := pool.swap_codec.pages_compressed
			pb_before := pool.swap_codec.pages_bypassed
			if _ := pool.put_page(1, 0, huge_dense) {
				assert false, 'expected budget exceeded error'
			}
			assert pool.swap_codec.bytes_in == bi_before
			assert pool.swap_codec.bytes_out == bo_before
			assert pool.swap_codec.pages_compressed == pc_before
			assert pool.swap_codec.pages_bypassed == pb_before
			still_s := pool.get_page(1, 0) or { panic(err) }
			assert still_s == structured

			// Slab reclaim preserves compressed metadata and remove subtracts live swap_stored_bytes.
			big := []u8{len: 1920 * 1024, init: u8(0x7a)}
			pool.swap_compression_enabled = false
			pool.put_page(9, 0, big) or { panic(err) }
			pool.swap_compression_enabled = true
			pool.put_page(2, 0, structured) or { panic(err) }
			assert pool.remove_page(1, 0)
			assert pool.remove_page(1, 1)
			assert pool.remove_page(9, 0)
			_, _ = pool.reclaim_empty_slabs()
			k2 := host_kv_page_key(2, 0)
			assert pool.pages[k2].compressed
			assert pool.swap_stored_bytes == u64(pool.pages[k2].length)
			got_after2 := pool.get_page(2, 0) or { panic(err) }
			assert got_after2 == structured
			assert pool.remove_page(2, 0)
			assert pool.swap_stored_bytes == 0

			pool.free_all()
			assert pool.swap_codec == unsafe { nil }
			assert pool.swap_compressed_puts == 0
			assert pool.swap_bypass_puts == 0
			assert pool.swap_stored_bytes == 0
			return
		}
	}
	// Non-zstd builds fail closed explicitly (zero fake/stub compression).
	if _ := pool.put_page(1, 0, structured) {
		assert false, 'expected fail-closed error when built without -d zstd'
	}
	assert !pool.has_page(1, 0)
}
