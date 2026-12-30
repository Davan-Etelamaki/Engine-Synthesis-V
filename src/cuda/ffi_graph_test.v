// Regression tests for GraphBucketRunner eviction and re-acquisition.
// Verifies all four eviction paths delete evicted keys from r.entries instead
// of retaining tombstone entries with freed/NULL device descriptors, and that
// re-acquiring an evicted key via get_or_alloc returns a fresh valid entry.
module cuda

import math
import sys

fn make_test_graph_key(bucket_rows int, max_seq_pages int, slot_id int) GraphBucketKey {
	return GraphBucketKey{
		bucket_rows:   bucket_rows
		max_seq_pages: max_seq_pages
		slot_id:       slot_id
	}
}

fn assert_fresh_entry(entry &GraphBucketEntry, key GraphBucketKey) {
	assert entry.key == key
	assert !entry.captured
	assert entry.replay_count == 0
	assert entry.desc.active_rows == 0
	assert entry.desc.bucket_rows == i32(key.bucket_rows)
	assert entry.desc.max_seq_pages == i32(key.max_seq_pages)
	assert entry.desc.extra_tokens == 1
	assert entry.host_seqlens.len == key.bucket_rows
	assert entry.host_table.len == key.bucket_rows * key.max_seq_pages
	assert entry.host_row_ids.len == key.bucket_rows
	if is_cuda_enabled() {
		assert entry.desc.d_cache_seqlens != unsafe { nil }
		assert entry.desc.d_block_table != unsafe { nil }
		assert entry.desc.d_row_ids != unsafe { nil }
	}
}

fn test_evict_shape_tier_deletes_entry_and_reacquires_fresh() {
	mut r := GraphBucketRunner{
		tier_ways:         2
		max_cached_graphs: 16
	}
	defer {
		r.destroy()
	}

	k1 := make_test_graph_key(4, 8, 1)
	k2 := make_test_graph_key(4, 8, 2)
	k3 := make_test_graph_key(4, 8, 3)

	r.update_or_instantiate_cpu(k1, false) or { panic(err) }
	mut e1 := r.get_or_alloc(k1) or { panic(err) }
	e1.replay_count = 42
	e1.desc.active_rows = 3

	r.update_or_instantiate_cpu(k2, false) or { panic(err) }
	r.update_or_instantiate_cpu(k3, false) or { panic(err) }

	assert r.tier_evictions == 1
	assert k1.str_key() !in r.entries
	assert k2.str_key() in r.entries
	assert k3.str_key() in r.entries

	reacquired := r.get_or_alloc(k1) or { panic(err) }
	assert_fresh_entry(reacquired, k1)
}

fn test_evict_lru_if_full_deletes_entry_and_reacquires_fresh() {
	mut r := GraphBucketRunner{
		tier_ways:         8
		max_cached_graphs: 2
	}
	defer {
		r.destroy()
	}

	k1 := make_test_graph_key(2, 4, 1)
	k2 := make_test_graph_key(4, 4, 1)
	k3 := make_test_graph_key(8, 4, 1)

	r.update_or_instantiate_cpu(k1, false) or { panic(err) }
	mut e1 := r.get_or_alloc(k1) or { panic(err) }
	e1.replay_count = 17
	e1.desc.active_rows = 2

	r.update_or_instantiate_cpu(k2, false) or { panic(err) }
	r.update_or_instantiate_cpu(k3, false) or { panic(err) }

	assert k1.str_key() !in r.entries
	assert k2.str_key() in r.entries
	assert k3.str_key() in r.entries

	reacquired := r.get_or_alloc(k1) or { panic(err) }
	assert_fresh_entry(reacquired, k1)
}

fn test_evict_lru_half_deletes_entries_and_reacquires_fresh() {
	mut r := GraphBucketRunner{
		tier_ways:         8
		max_cached_graphs: 16
	}
	defer {
		r.destroy()
	}

	k1 := make_test_graph_key(2, 4, 1)
	k2 := make_test_graph_key(4, 4, 1)
	k3 := make_test_graph_key(8, 4, 1)
	k4 := make_test_graph_key(16, 4, 1)

	for k in [k1, k2, k3, k4] {
		r.update_or_instantiate_cpu(k, false) or { panic(err) }
		mut e := r.get_or_alloc(k) or { panic(err) }
		e.replay_count = 9
		e.desc.active_rows = 1
	}

	evicted := r.evict_lru_half(&k4)
	assert evicted == 1
	assert k1.str_key() !in r.entries
	assert k2.str_key() in r.entries
	assert k3.str_key() in r.entries
	assert k4.str_key() in r.entries

	reacquired := r.get_or_alloc(k1) or { panic(err) }
	assert_fresh_entry(reacquired, k1)
}

fn test_evict_other_graphs_deletes_entries_and_reacquires_fresh() {
	mut r := GraphBucketRunner{
		tier_ways:         8
		max_cached_graphs: 16
	}
	defer {
		r.destroy()
	}

	k1 := make_test_graph_key(2, 4, 1)
	k2 := make_test_graph_key(4, 4, 1)
	k3 := make_test_graph_key(8, 4, 1)

	for k in [k1, k2, k3] {
		r.update_or_instantiate_cpu(k, false) or { panic(err) }
		mut e := r.get_or_alloc(k) or { panic(err) }
		e.replay_count = 33
		e.desc.active_rows = 2
	}

	evicted := r.evict_other_graphs(k2)
	assert evicted == 2
	assert k1.str_key() !in r.entries
	assert k2.str_key() in r.entries
	assert k3.str_key() !in r.entries

	for k in [k1, k3] {
		reacquired := r.get_or_alloc(k) or { panic(err) }
		assert_fresh_entry(reacquired, k)
	}
}

fn test_graph_key_str_and_launch_entry_boundaries() {
	k_default := GraphBucketKey{
		bucket_rows:   4
		max_seq_pages: 8
		loop_passes:   1
		kv_codec:      ''
		power_mode:    ''
	}
	sk_default := k_default.str_key()
	sh_default := k_default.shape_key()
	assert !sk_default.contains(':kvc_')
	assert !sk_default.contains(':lp')
	assert !sk_default.contains(':pm_')
	assert !sk_default.contains(':lo')
	assert !sh_default.contains(':kvc_')
	assert !sh_default.contains(':lp')
	assert !sh_default.contains(':pm_')

	k_coded := GraphBucketKey{
		bucket_rows:   4
		max_seq_pages: 8
		loop_passes:   2
		kv_codec:      'nvfp4'
		power_mode:    'eco'
		loopcd_omega:  f32(0.5)
	}
	sk_coded := k_coded.str_key()
	sh_coded := k_coded.shape_key()
	assert sk_coded.contains(':kvc_nvfp4')
	assert sk_coded.contains(':lp2')
	assert sk_coded.contains(':pm_eco')
	assert sk_coded.contains(':lo${math.f32_bits(f32(0.5)):x}')
	assert sh_coded.contains(':kvc_nvfp4')
	assert sh_coded.contains(':lp2')
	assert sh_coded.contains(':pm_eco')

	mut r := GraphBucketRunner{}
	defer {
		r.aux_stream = unsafe { nil }
		r.dma_stream = unsafe { nil }
		r.destroy()
	}
	mut entry := r.get_or_alloc(k_default) or { panic(err) }
	aux_tag := 1
	dma_tag := 2
	aux_tag2 := 3
	dma_tag2 := 4
	aux_sentinel := Stream(voidptr(&aux_tag))
	dma_sentinel := Stream(voidptr(&dma_tag))
	sp := StreamPair{
		aux: aux_sentinel
		dma: dma_sentinel
	}
	sp2 := StreamPair{
		aux: Stream(voidptr(&aux_tag2))
		dma: Stream(voidptr(&dma_tag2))
	}
	launched_uncaptured := r.launch_entry(mut entry, k_default, 4, 1, &sp) or { panic(err) }
	assert !launched_uncaptured
	assert r.aux_stream == aux_sentinel
	assert r.dma_stream == dma_sentinel

	// Once captured on r, subsequent launch_entry calls must NOT overwrite aux_stream/dma_stream
	// (kills `&& -> ||` mutant on `r.aux_stream == nil && sp.aux != nil`).
	_ = r.launch_entry(mut entry, k_default, 4, 1, &sp2) or { panic(err) }
	assert r.aux_stream == aux_sentinel
	assert r.dma_stream == dma_sentinel

	entry.captured = true
	launched_captured := r.launch_entry(mut entry, k_default, 4, 2, &sp) or { panic(err) }
	assert launched_captured
	assert entry.replay_count == 1
	assert entry.desc.active_rows == 4
	assert entry.desc.extra_tokens == 2

	mut over_err := false
	r.launch_entry(mut entry, k_default, 5, 1, &sp) or { over_err = true }
	assert over_err
}

fn test_graph_bucket_runner_sightings_pruned_and_bounded() {
	mut r := new_graph_bucket_runner([1, 2, 4, 8, 16, 32], 64)
	r.max_cached_graphs = 4
	defer {
		r.destroy()
	}
	// Flood 2500 distinct transient keys through should_capture; sightings must stay <= 1024.
	for i in 0 .. 2500 {
		k := GraphBucketKey{
			bucket_rows:   32
			max_seq_pages: 64
			rows:          17
			bsz:           1
			slot_id:       i + 1
		}
		_ = r.should_capture(k)
		assert r.sightings.len <= graph_runner_max_sightings
	}
	// Evicting an individual graph must prune its sighting entry too.
	for s in 1 .. 8 {
		k := GraphBucketKey{
			bucket_rows:   1
			max_seq_pages: 64
			rows:          1
			bsz:           1
			slot_id:       s
		}
		_ = r.should_capture(k)
		_ = r.update_or_instantiate_cpu(k, true) or { panic(err) }
	}
	k_evicted := GraphBucketKey{
		bucket_rows:   1
		max_seq_pages: 64
		rows:          1
		bsz:           1
		slot_id:       1
	}
	assert k_evicted.str_key() !in r.entries
	assert k_evicted.str_key() !in r.sightings

	// Recapture via begin_capture must clear a stale non-nil entry.graph handle.
	// Use a non-blocking stream when CUDA is enabled (legacy default stream rejects capture with rc=900).
	cap_stream := if is_cuda_enabled() {
		stream_create_non_blocking()
	} else {
		Stream(unsafe { nil })
	}
	defer {
		if is_cuda_enabled() && cap_stream != unsafe { nil } {
			stream_destroy(cap_stream)
		}
	}
	k_recap := GraphBucketKey{
		bucket_rows:   2
		max_seq_pages: 64
		rows:          2
		bsz:           1
		slot_id:       9
	}
	mut recap_entry := r.get_or_alloc(k_recap) or { panic(err) }
	sentinel_tag := 42
	recap_entry.graph = Graph(voidptr(&sentinel_tag))
	r.begin_capture(k_recap, cap_stream) or { panic(err) }
	assert recap_entry.graph == unsafe { nil }
	assert !recap_entry.captured
	r.end_capture_and_instantiate(k_recap, cap_stream) or { panic(err) }
	assert recap_entry.captured

	// Expired positive cooldown_until_ms must NOT block begin_capture (kills && -> || mutant).
	r.cooldown_until_ms = 1
	k_after_cd := GraphBucketKey{
		bucket_rows:   2
		max_seq_pages: 64
		rows:          2
		bsz:           1
		slot_id:       10
	}
	r.begin_capture(k_after_cd, cap_stream) or {
		panic('expired cooldown_until_ms=1 must not defer capture: ${err}')
	}
	r.end_capture_and_instantiate(k_after_cd, cap_stream) or { panic(err) }
}

fn test_graph_bucket_runner_lock_capture_lazy_init() {
	mut r := GraphBucketRunner{}
	r.capture_mu = unsafe { nil }
	r.lock_capture()
	assert r.capture_mu != unsafe { nil }
	mu_ptr := voidptr(r.capture_mu)
	r.capture_mu.unlock()
	// Re-locking must reuse the same mutex instance without re-allocating.
	r.lock_capture()
	assert voidptr(r.capture_mu) == mu_ptr
	r.capture_mu.unlock()
}

fn test_retired_entries_retained_on_sync_fail_and_drained() {
	mut r := new_graph_bucket_runner([2, 4, 8], 16)
	defer {
		r.destroy()
	}

	k1 := make_test_graph_key(2, 16, 1)
	k2 := make_test_graph_key(4, 16, 2)
	mut e1 := r.get_or_alloc(k1) or { panic(err) }
	e1.captured = true
	g_tag := 101
	x_tag := 202
	s_tag := 303
	b_tag := 404
	r_tag := 505
	if !is_cuda_enabled() {
		e1.graph = Graph(voidptr(&g_tag))
		e1.exec = GraphExec(voidptr(&x_tag))
		e1.desc.d_cache_seqlens = unsafe { &i32(voidptr(&s_tag)) }
		e1.desc.d_block_table = unsafe { &i32(voidptr(&b_tag)) }
		e1.desc.d_row_ids = unsafe { &i32(voidptr(&r_tag)) }
		e1.pin_held = true
	}
	orig_e1_graph := voidptr(e1.graph)
	orig_e1_exec := voidptr(e1.exec)
	orig_e1_seq := voidptr(e1.desc.d_cache_seqlens)
	orig_e1_bt := voidptr(e1.desc.d_block_table)
	orig_e1_row := voidptr(e1.desc.d_row_ids)
	// Simulate !sync_ok eviction: handles must move into retired_entries without loss.
	r.finalize_evicted_entry(mut e1, false)
	r.entries.delete(k1.str_key())
	assert k1.str_key() !in r.entries
	assert e1.graph == unsafe { nil }
	assert e1.exec == unsafe { nil }
	assert e1.desc.d_cache_seqlens == unsafe { nil }
	assert e1.desc.d_block_table == unsafe { nil }
	assert e1.desc.d_row_ids == unsafe { nil }
	assert !e1.pin_held
	assert r.retired_entries.len == 1
	assert entry_has_live_handles(r.retired_entries[0])
	assert voidptr(r.retired_entries[0].graph) == orig_e1_graph
	assert voidptr(r.retired_entries[0].exec) == orig_e1_exec
	assert voidptr(r.retired_entries[0].desc.d_cache_seqlens) == orig_e1_seq
	assert voidptr(r.retired_entries[0].desc.d_block_table) == orig_e1_bt
	assert voidptr(r.retired_entries[0].desc.d_row_ids) == orig_e1_row
	if is_cuda_enabled() {
		assert orig_e1_seq != unsafe { nil }
		assert orig_e1_bt != unsafe { nil }
		assert orig_e1_row != unsafe { nil }
	} else {
		assert r.retired_entries[0].pin_held
	}

	// A second failed finalize on the already-transferred entry must not duplicate it.
	r.finalize_evicted_entry(mut e1, false)
	assert r.retired_entries.len == 1

	// Re-acquiring the deleted key returns a fresh entry while retired handles remain held.
	reacq := r.get_or_alloc(k1) or { panic(err) }
	assert_fresh_entry(reacq, k1)
	assert r.retired_entries.len == 1

	// A failed drain keeps retired_entries intact.
	r.drain_retired_entries(false)
	assert r.retired_entries.len == 1

	// A subsequent successful eviction drains retired_entries cleanly.
	mut e2 := r.get_or_alloc(k2) or { panic(err) }
	r.finalize_evicted_entry(mut e2, true)
	r.entries.delete(k2.str_key())
	assert r.retired_entries.len == 0

	// destroy() also drains any entry retained by an earlier !sync_ok eviction.
	mut e3 := r.get_or_alloc(k2) or { panic(err) }
	if !is_cuda_enabled() {
		e3.graph = Graph(voidptr(&g_tag))
		e3.desc.d_cache_seqlens = unsafe { &i32(voidptr(&s_tag)) }
	}
	orig_e3_graph := voidptr(e3.graph)
	orig_e3_seq := voidptr(e3.desc.d_cache_seqlens)
	r.finalize_evicted_entry(mut e3, false)
	r.entries.delete(k2.str_key())
	assert r.retired_entries.len == 1
	assert voidptr(r.retired_entries[0].graph) == orig_e3_graph
	assert voidptr(r.retired_entries[0].desc.d_cache_seqlens) == orig_e3_seq
	if is_cuda_enabled() {
		assert orig_e3_seq != unsafe { nil }
	}
	r.destroy()
	assert r.retired_entries.len == 0
}

fn test_page_align_host_pinned_bytes_plain() {
	pg := sys.page_size()
	page_sz := if pg > 0 { u64(pg) } else { u64(4096) }
	assert (page_align_host_pinned_bytes(0) or { panic(err) }) == 0
	assert (page_align_host_pinned_bytes(1) or { panic(err) }) == page_sz
	assert (page_align_host_pinned_bytes(page_sz - 1) or { panic(err) }) == page_sz
	assert (page_align_host_pinned_bytes(page_sz) or { panic(err) }) == page_sz
	assert (page_align_host_pinned_bytes(page_sz + 1) or { panic(err) }) == page_sz * 2
	max_aligned := max_u64 - page_sz + 1
	assert (page_align_host_pinned_bytes(max_aligned) or { panic(err) }) == max_aligned
	if _ := page_align_host_pinned_bytes(max_aligned + 1) {
		assert false, 'expected overflow error for max_u64 - page_sz + 2'
	}
	if _ := page_align_host_pinned_bytes(max_u64) {
		assert false, 'expected overflow error for max_u64'
	}
}
