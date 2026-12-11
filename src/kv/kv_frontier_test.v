module kv

import math
import model
import os
import storage

fn cosine_similarity(a []f32, b []f32) f64 {
	n := if a.len < b.len { a.len } else { b.len }
	mut dot := 0.0
	mut na := 0.0
	mut nb := 0.0
	for i := 0; i < n; i++ {
		fa := f64(a[i])
		fb := f64(b[i])
		dot += fa * fb
		na += fa * fa
		nb += fb * fb
	}
	if na <= 0.0 || nb <= 0.0 {
		return 0.0
	}
	return dot / (math.sqrt(na) * math.sqrt(nb))
}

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
	mut pool := new_host_kv_stream_pool(2, 16)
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
	assert ev2? == host_kv_page_key(10, 1)
	assert pool.hot_tracker.resident_count() == 2
	assert pool.hot_tracker.is_resident(host_kv_page_key(10, 0))
	assert pool.hot_tracker.is_resident(host_kv_page_key(10, 2))
	assert !pool.hot_tracker.is_resident(host_kv_page_key(10, 1))

	// Selected-row prefill staging (hisparse-prefill-rows) deduplicates and sorts.
	pool.stage_prefill_rows(10, [12, 3, 7, 3, -1, 12, 0])
	staged := pool.get_staged_prefill_rows(10)
	assert staged == [0, 3, 7, 12]
	pool.clear_staged_prefill_rows(10)
	assert pool.get_staged_prefill_rows(10).len == 0
}

fn test_host_chats_pool_lru_budget() {
	mut chats := new_host_chats_pool_bytes(1024)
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

	// Access chat-a so chat-b becomes LRU.
	snap_a := chats.get_chat('chat-a') or { panic('expected chat-a hit') }
	assert snap_a.gdn_state_bytes == gdn_a
	assert snap_a.indexer_bytes == idx_a

	// Insert chat-c (500 bytes) -> must evict chat-b.
	chats.put_chat('chat-c', gdn_c, idx_c) or { panic('put chat-c failed: ${err}') }
	assert chats.len() == 2
	assert chats.evictions == 1
	assert chats.get_chat('chat-b') == none
	snap_c := chats.get_chat('chat-c') or { panic('expected chat-c hit') }
	assert snap_c.gdn_state_bytes == gdn_c
	assert snap_c.indexer_bytes == idx_c
}

fn test_host_decode_attn_f32_exact_fp64_reference_and_split_merge() {
	head_dim := 16
	scale := f32(1.0 / math.sqrt(f64(head_dim)))

	mut q := []f32{len: head_dim}
	for d := 0; d < head_dim; d++ {
		q[d] = f32(math.sin(f64(d + 1) * 0.37) * 0.8)
	}

	// Build 3 pages of 4 tokens each (12 tokens total).
	mut k_pages := [][]f32{cap: 3}
	mut v_pages := [][]f32{cap: 3}
	mut all_k := []f64{}
	mut all_v := []f64{}
	for p := 0; p < 3; p++ {
		mut kp := []f32{len: 4 * head_dim}
		mut vp := []f32{len: 4 * head_dim}
		for t := 0; t < 4; t++ {
			tok := p * 4 + t
			for d := 0; d < head_dim; d++ {
				kval := f32(math.cos(f64((tok + 1) * (d + 2)) * 0.23) * 1.4)
				vval := f32(math.sin(f64((tok + 3) * (d + 1)) * 0.19) * 1.1)
				kp[t * head_dim + d] = kval
				vp[t * head_dim + d] = vval
				all_k << f64(kval)
				all_v << f64(vval)
			}
		}
		k_pages << kp
		v_pages << vp
	}

	// Exact two-pass FP64 reference softmax attention.
	n_tok := 12
	mut scores := []f64{len: n_tok}
	mut max_s := -1.0e300
	for t := 0; t < n_tok; t++ {
		mut dot := 0.0
		for d := 0; d < head_dim; d++ {
			dot += f64(q[d]) * all_k[t * head_dim + d]
		}
		scores[t] = dot * f64(scale)
		if scores[t] > max_s {
			max_s = scores[t]
		}
	}
	mut denom := 0.0
	mut ref_out := []f64{len: head_dim}
	for t := 0; t < n_tok; t++ {
		w := math.exp(scores[t] - max_s)
		denom += w
		for d := 0; d < head_dim; d++ {
			ref_out[d] += w * all_v[t * head_dim + d]
		}
	}
	for d := 0; d < head_dim; d++ {
		ref_out[d] /= denom
	}
	ref_lse := max_s + math.log(denom)

	got_out, got_lse := host_decode_attn_f32(q, k_pages, v_pages, head_dim, scale)
	assert got_out.len == head_dim
	assert math.abs(f64(got_lse) - ref_lse) < 1e-5
	for d := 0; d < head_dim; d++ {
		assert math.abs(f64(got_out[d]) - ref_out[d]) < 1e-5
	}

	// Split-KV merge proof: pages [0..2) merged with [2..3) must match full attention.
	out_a, lse_a := host_decode_attn_f32(q, k_pages[0..2], v_pages[0..2], head_dim, scale)
	out_b, lse_b := host_decode_attn_f32(q, k_pages[2..3], v_pages[2..3], head_dim, scale)
	merged_out, merged_lse := merge_split_kv_partials(out_a, lse_a, out_b, lse_b)
	assert math.abs(f64(merged_lse) - ref_lse) < 1e-5
	for d := 0; d < head_dim; d++ {
		assert math.abs(f64(merged_out[d]) - ref_out[d]) < 1e-5
	}
}

fn test_elastic_vmm_pool_2mib_slabs() {
	mut vmm := new_elastic_vmm_pool(16 * elastic_vmm_slab_bytes)
	assert vmm.max_slabs == 16

	active := vmm.reserve_slabs(6) or { panic('reserve 6 failed: ${err}') }
	assert active == 6
	assert vmm.reserved_slabs == 6
	assert vmm.active_bytes() == 6 * elastic_vmm_slab_bytes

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
	assert vmm.reserved_bytes() == 3 * elastic_vmm_slab_bytes

	// Overflow beyond max_slabs returns error.
	mut overflowed := false
	vmm.reserve_slabs(20) or { overflowed = true }
	assert overflowed
}

fn test_kv_codecs_fp8_k8_and_turbo4_accuracy() {
	assert parse_kv_codec('nvfp4') == .nvfp4
	assert parse_kv_codec('fp8_e4m3') == .fp8_e4m3
	assert parse_kv_codec('K8V8') == .k8v8
	assert parse_kv_codec('k8v4') == .k8v4
	assert parse_kv_codec('turbo4') == .turbo4
	assert parse_kv_codec('fp16') == .fp16

	// Construct a realistic 128-dim KV vector with varied magnitudes + outliers.
	mut vec := []f32{len: 128}
	for i := 0; i < 128; i++ {
		base := math.sin(f64(i + 1) * 0.41) + 0.5 * math.cos(f64(i * 3 + 2) * 0.17)
		outlier := if i == 17 { 3.5 } else if i == 91 { -3.2 } else { 0.0 }
		vec[i] = f32(base + outlier)
	}

	// 1. FP8 E4M3 round-trip accuracy.
	fp8_q, fp8_scale := quantize_fp8_e4m3_vec(vec)
	fp8_deq := dequantize_fp8_e4m3_vec(fp8_q, fp8_scale)
	fp8_cos := cosine_similarity(vec, fp8_deq)
	fp8_mse := mean_squared_error(vec, fp8_deq)
	assert fp8_cos > 0.998
	assert fp8_mse < 0.005

	// 2. K8 symmetric int8 round-trip accuracy.
	k8_q, k8_scale := quantize_k8_vec(vec)
	k8_deq := dequantize_k8_vec(k8_q, k8_scale)
	k8_cos := cosine_similarity(vec, k8_deq)
	k8_mse := mean_squared_error(vec, k8_deq)
	assert k8_cos > 0.9998
	assert k8_mse < 0.0005

	// 3. WHT-128 exact self-inverse orthogonality check.
	mut wht_test := vec.clone()
	wht128_inplace(mut wht_test)
	wht128_inplace(mut wht_test)
	for i := 0; i < 128; i++ {
		assert math.abs(f64(wht_test[i]) - f64(vec[i])) < 1e-4
	}

	// 4. TurboQuant WHT-128 + 4-bit Lloyd-Max + 1-bit QJL residual accuracy proof.
	blk := turbo4_encode_block128(vec)
	tq_deq := turbo4_decode_block128(blk)
	tq_cos := cosine_similarity(vec, tq_deq)
	tq_mse := mean_squared_error(vec, tq_deq)
	assert tq_cos > 0.995
	assert tq_mse < 0.02
}

fn test_global_lru_kv_pool_generation_invalidation_and_exact_lru() {
	mut pool := new_global_lru_kv_pool(3)
	s0, e0 := pool.allocate(100, 0, 1)
	s1, e1 := pool.allocate(200, 1, 1)
	s2, e2 := pool.allocate(300, 2, 2)
	assert s0 == 0 && e0 == none
	assert s1 == 1 && e1 == none
	assert s2 == 2 && e2 == none
	assert pool.live_len() == 3

	// Touch key 100 so key 200 becomes exact LRU.
	got100 := pool.access(100) or { panic('expected key 100 live') }
	assert got100 == s0

	// Allocate key 400 -> must evict exact LRU key 200.
	s3, e3 := pool.allocate(400, 3, 2)
	assert s3 == s1
	assert e3? == u64(200)
	assert !pool.is_live(200)
	assert pool.is_live(400)

	// O(1) bulk invalidation via generation-counter bump.
	gen2 := pool.invalidate_all()
	assert gen2 == 2
	assert pool.live_len() == 0
	assert !pool.is_live(100)
	assert !pool.is_live(300)
	assert !pool.is_live(400)
	assert pool.access(100) == none

	// Fresh allocation after flush reuses slot 0 cleanly without eviction.
	s_fresh, e_fresh := pool.allocate(500, 0, 3)
	assert s_fresh == 0
	assert e_fresh == none
	assert pool.live_len() == 1
	assert pool.is_live(500)
}

fn test_expert_offload_cache_embed_host_ple_and_head_alias() {
	// 1. Adaptive dual-decay VRAM expert cache.
	mut cache := model.new_expert_cache_tracker(2)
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
	assert ev_c? == model.expert_cache_key(0, 2)
	assert cache.is_resident(0, 1)
	assert cache.is_resident(0, 3)
	assert !cache.is_resident(0, 2)

	// 2. --embed-host pinned-host embedding table helper.
	mut emb := model.new_host_embed_table(8, 4, 2, true) or { panic('embed init failed: ${err}') }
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
	ple_24 := model.plan_ple_gather(24, u64(2) * 1024 * 1024 * 1024, u64(8) * 1024 * 1024 * 1024)
	assert !ple_24.device_resident
	ple_96 := model.plan_ple_gather(96, u64(4) * 1024 * 1024 * 1024, u64(24) * 1024 * 1024 * 1024)
	assert ple_96.device_resident

	// 4. --prefill-head-alias planner.
	alias_ok := model.plan_prefill_head_alias(true, 1024, 151936, 2, u64(256) * 1024 * 1024, false)
	assert alias_ok.aliased
	assert alias_ok.vram_saved_bytes == u64(256) * 1024 * 1024
	alias_all := model.plan_prefill_head_alias(true, 1024, 151936, 2, u64(256) * 1024 * 1024, true)
	assert !alias_all.aliased
	assert alias_all.vram_saved_bytes == 0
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
