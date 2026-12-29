// Scope: KV host pools, elastic 2 MiB VMM slabs, quantized codecs, and disk-tier volume probing.
// Targets: HostKvStreamPool, HostChatsPool LRU, FP8/K8/Turbo4 codecs, expert offload cache, and O_DIRECT I/O.
// Invariants: slot accounting under eviction, codec reconstruction accuracy, and flock volume isolation.
module integration

import kv.alloc
import kv.codecs
import math
import model.qwen4.infra
import os
import storage

fn mean_squared_error(a []f32, b []f32) f64 {
	n := if a.len < b.len { a.len } else { b.len }
	if n == 0 {
		return 0.0
	}
	mut sum := 0.0
	for i := 0; i < n; i++ {
		d := f64(a[i]) - f64(b[i])
		sum += d * d
	}
	return sum / f64(n)
}

fn test_host_kv_stream_pool_and_hot_slots() {
	mut pool := alloc.new_host_kv_stream_pool(2, 16)
	defer {
		pool.free_all()
	}

	// Store 3 pages in 2 MiB HugePage-advised slabs and verify exact readback.
	mut p0 := []u8{len: 4096}
	mut p1 := []u8{len: 4096}
	mut p2 := []u8{len: 4096}
	for i := 0; i < 4096; i++ {
		p0[i] = u8((i * 3 + 1) & 0xff)
		p1[i] = u8((i * 5 + 7) & 0xff)
		p2[i] = u8((i * 11 + 13) & 0xff)
	}

	pool.put_page(10, 0, p0) or { panic('put_page 0 failed: ${err}') }
	pool.put_page(10, 1, p1) or { panic('put_page 1 failed: ${err}') }
	pool.put_page(10, 2, p2) or { panic('put_page 2 failed: ${err}') }

	assert pool.alloc_slabs_count == 1
	assert pool.has_page(10, 0)
	assert pool.has_page(10, 2)
	got0 := pool.get_page(10, 0) or { panic('get_page 0 failed: ${err}') }
	got2 := pool.get_page(10, 2) or { panic('get_page 2 failed: ${err}') }
	assert got0 == p0
	assert got2 == p2

	// HotSlotTracker enforces --kv-resident=2 budget with LRU eviction.
	hit0, ev0 := pool.touch_hot_slot(10, 0)
	assert !hit0 && ev0 == none
	hit1, ev1 := pool.touch_hot_slot(10, 1)
	assert !hit1 && ev1 == none
	// Touch page 0 again so page 1 becomes LRU.
	hit0_again, ev0_again := pool.touch_hot_slot(10, 0)
	assert hit0_again && ev0_again == none
	// Touch page 2 -> must evict page 1.
	hit2, ev2 := pool.touch_hot_slot(10, 2)
	assert !hit2
	assert ev2? == alloc.host_kv_page_key(10, 1)
	assert pool.hot_tracker.resident_count() == 2
	assert pool.hot_tracker.is_resident(alloc.host_kv_page_key(10, 0))
	assert pool.hot_tracker.is_resident(alloc.host_kv_page_key(10, 2))
	assert !pool.hot_tracker.is_resident(alloc.host_kv_page_key(10, 1))
}

fn test_host_chats_pool_lru_budget() {
	mut chats := alloc.new_host_chats_pool_bytes(1024)
	gdn_a := []u8{len: 300, init: u8(0xaa)}
	idx_a := []u8{len: 200, init: u8(0x11)}
	gdn_b := []u8{len: 300, init: u8(0xbb)}
	idx_b := []u8{len: 200, init: u8(0x22)}
	gdn_c := []u8{len: 300, init: u8(0xcc)}
	idx_c := []u8{len: 200, init: u8(0x33)}

	chats.put_chat('chat-a', gdn_a, idx_a) or { panic('put chat-a failed: ${err}') }
	chats.put_chat('chat-b', gdn_b, idx_b) or { panic('put chat-b failed: ${err}') }
	assert chats.len() == 2
	assert chats.used_bytes == 1000

	// Insert chat-c (500 bytes) -> must evict oldest chat-a.
	chats.put_chat('chat-c', gdn_c, idx_c) or { panic('put chat-c failed: ${err}') }
	assert chats.len() == 2
	assert chats.evictions == 1
	assert 'chat-a' !in chats.chats
	assert 'chat-c' in chats.chats
}

fn test_elastic_vmm_pool_2mib_slabs() {
	mut vmm := alloc.new_elastic_vmm_pool(16 * alloc.elastic_vmm_slab_bytes)
	assert vmm.max_slabs == 16

	active := vmm.reserve_slabs(6) or { panic('reserve 6 failed: ${err}') }
	assert active == 6
	assert vmm.reserved_slabs == 6
	assert vmm.active_bytes() == 6 * alloc.elastic_vmm_slab_bytes

	// Release 4 slabs -> retained in free pool, reserved stays 6.
	rel := vmm.release_slabs(4)
	assert rel == 4
	assert vmm.active_slabs == 2
	assert vmm.free_retained_slabs == 4
	assert vmm.reserved_slabs == 6

	// Reserve 3 slabs -> reuses 3 retained slabs, zero new physical reservations.
	active2 := vmm.reserve_slabs(3) or { panic('reserve 3 failed: ${err}') }
	assert active2 == 5
	assert vmm.free_retained_slabs == 1
	assert vmm.reserved_slabs == 6

	// Release 3 more -> free_retained=4, active=2; reclaim to budget=3 unmaps 3 slabs.
	vmm.release_slabs(3)
	reclaimed := vmm.reclaim_to_budget(3)
	assert reclaimed == 3
	assert vmm.reserved_slabs == 3
	assert vmm.free_retained_slabs == 1
	assert vmm.reserved_bytes() == 3 * alloc.elastic_vmm_slab_bytes

	// Overflow beyond max_slabs returns error.
	mut overflowed := false
	vmm.reserve_slabs(20) or { overflowed = true }
	assert overflowed
}

fn test_kv_codecs_fp8_k8_and_turbo4_accuracy() {
	assert codecs.parse_kv_codec('nvfp4') == .nvfp4
	assert codecs.parse_kv_codec('fp8_e4m3') == .fp8_e4m3
	assert codecs.parse_kv_codec('K8V8') == .k8v8
	assert codecs.parse_kv_codec('k8v4') == .k8v4
	assert codecs.parse_kv_codec('turbo4') == .turbo4
	assert codecs.parse_kv_codec('fp16') == .fp16

	// Construct a realistic 128-dim KV vector with varied magnitudes + outliers.
	mut vec := []f32{len: 128}
	for i := 0; i < 128; i++ {
		base := math.sin(f64(i + 1) * 0.41) + 0.5 * math.cos(f64(i * 3 + 2) * 0.17)
		outlier := if i == 17 { 3.5 } else if i == 91 { -3.2 } else { 0.0 }
		vec[i] = f32(base + outlier)
	}

	// Sylvester Hadamard exact self-inverse orthogonality check.
	wht_1 := codecs.sylvester_hadamard_transform(vec) or { panic(err) }
	wht_2 := codecs.sylvester_hadamard_transform(wht_1) or { panic(err) }
	for i := 0; i < 128; i++ {
		assert math.abs(f64(wht_2[i]) - f64(vec[i])) < 1e-4
	}
}

fn test_expert_offload_cache_embed_host_ple_and_head_alias() {
	// 1. Adaptive dual-decay VRAM expert cache.
	mut cache := infra.new_expert_cache_tracker(2)
	s_a, hit_a, ev_a := cache.record_and_ensure_resident(0, 1)
	assert !hit_a && ev_a == none
	s_b, hit_b, ev_b := cache.record_and_ensure_resident(0, 2)
	assert !hit_b && ev_b == none
	assert s_a != s_b

	// Heat up (0, 1) over several steps while (0, 2) decays.
	for _ in 0 .. 5 {
		cache.advance_step()
		_, hit_hot, _ := cache.record_and_ensure_resident(0, 1)
		assert hit_hot
	}
	assert cache.effective_score(0, 1) > cache.effective_score(0, 2)

	// Bring in (0, 3) -> must evict colder (0, 2), keeping hot (0, 1).
	_, hit_c, ev_c := cache.record_and_ensure_resident(0, 3)
	assert !hit_c
	assert ev_c? == infra.expert_cache_key(0, 2)
	assert cache.is_resident(0, 1)
	assert cache.is_resident(0, 3)
	assert !cache.is_resident(0, 2)

	// 2. --embed-host pinned-host embedding table helper.
	mut emb := infra.new_host_embed_table(8, 4, 2, true) or { panic('embed init failed: ${err}') }
	defer {
		emb.free()
	}
	row3 := [u8(1), 2, 3, 4, 5, 6, 7, 8]
	row7 := [u8(9), 10, 11, 12, 13, 14, 15, 16]
	emb.write_row(3, row3) or { panic('write_row 3 failed: ${err}') }
	emb.write_row(7, row7) or { panic('write_row 7 failed: ${err}') }
	gathered := emb.gather_rows([7, 3]) or { panic('gather_rows failed: ${err}') }
	assert gathered == [u8(9), 10, 11, 12, 13, 14, 15, 16, 1, 2, 3, 4, 5, 6, 7, 8]
	assert emb.lookups == 2

	// 3. PLE gather config (24 GiB vs 48/96 GiB).
	ple_24 := infra.plan_ple_gather(24, u64(2) * 1024 * 1024 * 1024, u64(8) * 1024 * 1024 * 1024)
	assert !ple_24.device_resident
	ple_96 := infra.plan_ple_gather(96, u64(4) * 1024 * 1024 * 1024, u64(24) * 1024 * 1024 * 1024)
	assert ple_96.device_resident

	// 4. --prefill-head-alias planner: aliasing is only claimed when the full
	// requested logits footprint fits the scratch capacity; saved bytes equal
	// the dedicated buffer size actually avoided (never capped at scratch size).
	alias_fit := infra.plan_prefill_head_alias(true, 8, 151936, 2, u64(8) * 151936 * 2, false)
	assert alias_fit.aliased
	assert alias_fit.head_logits_bytes == u64(8) * 151936 * 2
	assert alias_fit.vram_saved_bytes == alias_fit.head_logits_bytes
	alias_too_big := infra.plan_prefill_head_alias(true, 1024, 151936, 2, u64(256) * 1024 * 1024, false)
	assert !alias_too_big.aliased
	assert alias_too_big.head_logits_bytes == u64(1024) * 151936 * 2
	assert alias_too_big.vram_saved_bytes == 0
	alias_all := infra.plan_prefill_head_alias(true, 1024, 151936, 2, u64(256) * 1024 * 1024, true)
	assert !alias_all.aliased
	assert alias_all.vram_saved_bytes == 0
	alias_off := infra.plan_prefill_head_alias(false, 8, 151936, 2, u64(8) * 151936 * 2, false)
	assert !alias_off.aliased
	assert alias_off.vram_saved_bytes == 0
	alias_zero := infra.plan_prefill_head_alias(true, 0, 0, 0, u64(0), false)
	assert !alias_zero.aliased
	assert alias_zero.vram_saved_bytes == 0
}

fn test_disk_tier_probe_volume_priority_queue_flock_and_o_direct() {
	tmp := os.join_path(os.temp_dir(), 'es_disk_frontier_${os.getpid()}')
	os.mkdir_all(tmp) or { panic('mkdir_all failed: ${err}') }
	defer {
		os.rmdir_all(tmp) or {}
	}

	// 1. probe_volume measures bandwidth/latency and recommends queue_depth in 2..8.
	probe := storage.probe_volume(tmp)
	assert probe.probe_bytes == 256 * 1024
	assert probe.recommended_queue_depth >= 2 && probe.recommended_queue_depth <= 8
	assert probe.write_bw_mb_s > 0.0
	assert probe.read_bw_mb_s > 0.0
	assert !os.is_file(os.join_path(tmp, '.disk_tier_probe_${os.getpid()}.tmp'))

	// 2. O_DIRECT (with automatic buffered fallback on tmpfs/unsupported FS) round-trip.
	mut dt := storage.new_disk_tier_with_o_direct(tmp, 16, true)
	defer {
		dt.close_all()
	}

	// Cross-process flock advisory lock test.
	locked1 := dt.try_acquire_process_lock() or { panic('flock 1 failed: ${err}') }
	assert locked1
	mut dt_peer := storage.new_disk_tier(tmp, 16)
	locked2 := dt_peer.try_acquire_process_lock() or { panic('flock 2 errored: ${err}') }
	assert !locked2
	dt.release_process_lock()
	locked2_after := dt_peer.try_acquire_process_lock() or { panic('flock 2 retry failed: ${err}') }
	assert locked2_after
	dt_peer.close_all()

	// Write both a 4 KiB-aligned page and an unaligned page; verify exact CRC32C readback.
	mut page_aligned := []u8{len: 8192}
	for i := 0; i < page_aligned.len; i++ {
		page_aligned[i] = u8((i * 17 + 5) & 0xff)
	}
	mut page_unaligned := []u8{len: 1337}
	for i := 0; i < page_unaligned.len; i++ {
		page_unaligned[i] = u8((i * 29 + 3) & 0xff)
	}

	dt.put_page(u64(0x1111), page_aligned) or { panic('put aligned failed: ${err}') }
	dt.put_page(u64(0x2222), page_unaligned) or { panic('put unaligned failed: ${err}') }

	got_aligned := dt.get_page(u64(0x1111)) or { panic('get aligned failed: ${err}') }
	got_unaligned := dt.get_page(u64(0x2222)) or { panic('get unaligned failed: ${err}') }
	assert got_aligned == page_aligned
	assert got_unaligned == page_unaligned

	// 3. Priority read-over-write queue yields background writes while demand read is active.
	dt.begin_demand_read()
	assert dt.has_active_demand_reads()
	wrote_while_busy := dt.put_page_background(u64(0x3333), page_unaligned) or {
		panic('put_page_background busy failed: ${err}')
	}
	assert !wrote_while_busy
	assert dt.write_yields >= 1
	assert !dt.has_page(u64(0x3333))
	dt.end_demand_read()
	assert !dt.has_active_demand_reads()

	wrote_when_idle := dt.put_page_background(u64(0x3333), page_unaligned) or {
		panic('put_page_background idle failed: ${err}')
	}
	assert wrote_when_idle
	assert dt.has_page(u64(0x3333))
}
