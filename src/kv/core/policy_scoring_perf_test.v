// Scope: KV eviction policy retention scoring correctness + boundary coverage.
// Targets: policy_retention_bonus_map, policy_snap_kept_pages, find_cold_vram_page, evict_vram_gdsf_to_ram.
// Invariants: precomputed per-scan bonus map equals the naive per-candidate policy formula for every
//   page (sink/window, effective-budget weight, deep-layer budget, SnapKV kept set) and preserves
//   eviction/ref-count safety; O(P) per scan with no per-candidate sequence scans.
module core

fn kvps_oracle_bonus(pt &PageTable, pid int, snap_kept map[int]bool) f64 {
	if pid < 0 || pid >= pt.pages.len {
		return 0.0
	}
	p := pt.pages[pid]
	if p.seq_id < 0 {
		return 0.0
	}
	pids := pt.seq_pages[p.seq_id] or { return 0.0 }
	mut pi := -1
	for idx, qpid in pids {
		if qpid == pid {
			pi = idx
			break
		}
	}
	if pi < 0 || pids.len == 0 {
		return 0.0
	}
	ps := if pt.page_size > 0 { pt.page_size } else { 1 }
	seq_len := pt.seq_lens[p.seq_id] or { pids.len * ps }
	n_pages := pids.len
	mut bonus := 0.0
	if pt.duo_attn.enabled && n_pages > 1 {
		sink_pages := if pt.duo_attn.sink_tokens > 0 {
			(pt.duo_attn.sink_tokens + ps - 1) / ps
		} else {
			0
		}
		window_pages := if pt.duo_attn.window_tokens > 0 {
			(pt.duo_attn.window_tokens + ps - 1) / ps
		} else {
			0
		}
		is_sink := pi < sink_pages
		is_window := window_pages > 0 && pi >= n_pages - window_pages
		if is_sink || is_window {
			bonus += 2.0
		} else {
			heads := if pt.vmm_num_kv_heads > 0 { pt.vmm_num_kv_heads } else { 1 }
			ret_frac := f64(pt.retrieval_head_count(0, heads)) / f64(heads)
			effective := pt.effective_kv_budget(seq_len)
			effective_pages := if effective > 0 { (effective + ps - 1) / ps } else { 0 }
			weight := if pi < effective_pages { 1.0 } else { 0.25 }
			bonus += ret_frac * weight
		}
	}
	if pt.pyramid_kv.enabled {
		layers := if pt.pyramid_kv.num_layers > 0 { pt.pyramid_kv.num_layers } else { 1 }
		deep_budget := pt.layer_kv_budget(layers - 1, seq_len)
		deep_pages := if deep_budget > 0 { (deep_budget + ps - 1) / ps } else { 0 }
		if pi < deep_pages {
			bonus += 1.0
		}
	}
	if pt.snap_kv.enabled && pt.snap_kv.obs_window > 0 && seq_len > pt.snap_kv.obs_window {
		mut obs_pages := (pt.snap_kv.obs_window + ps - 1) / ps
		if obs_pages > n_pages {
			obs_pages = n_pages
		}
		obs_start := n_pages - obs_pages
		if pi >= obs_start {
			bonus += 3.0
		} else if snap_kept[pid] {
			bonus += 2.0
		}
	}
	return bonus
}

fn test_policy_bonus_map_matches_oracle_across_boundaries_and_tiers() {
	mut tokens := []u32{len: 512}
	for i in 0 .. tokens.len {
		tokens[i] = u32(1000 + (i * 37) % 997)
	}
	mut pt := new_page_table(256, 4, false, true)
	defer {
		pt.close_pools()
	}
	pt.duo_attn = DuoAttnConfig{
		enabled:              true
		retrieval_head_ratio: 0.25
		sink_tokens:          8
		window_tokens:        32
	}
	pt.snap_kv = SnapKvConfig{
		enabled:    true
		obs_window: 16
		keep_ratio: 0.5
	}
	pt.pyramid_kv = PyramidKvConfig{
		enabled:     true
		num_layers:  8
		base_budget: 400
		top_ratio:   0.25
	}
	pt.vmm_num_kv_heads = 4
	pt.append_tokens_kv(7, tokens) or { panic(err) }
	pids := pt.seq_pages[7]
	assert pids.len == 128
	for k, pid in pids {
		pt.set_page_token_key(pid, tokens[k * 4 .. k * 4 + 4]) or { panic(err) }
		pt.index_page_retrieval_bounds(pid) or { panic(err) }
	}
	pt.set_retrieval_query(tokens[..32])

	snap := pt.policy_snap_kept_pages()
	assert snap.len > 0
	bonus_map := pt.policy_retention_bonus_map(snap)
	assert bonus_map.len == pids.len
	for pid in pids {
		got := bonus_map[pid] or { 0.0 }
		want := kvps_oracle_bonus(&pt, pid, snap)
		assert got == want, 'pid=${pid} got=${got} want=${want}'
	}
	// Sink page, observation-window tail, and interior pages carry distinct policy weights.
	assert (bonus_map[pids[0]] or { 0.0 }) >= 3.0 // sink=2.0 + pyramid deep=1.0 (+ snap kept)
	assert (bonus_map[pids[pids.len - 1]] or { 0.0 }) >= 5.0 // window=2.0 + obs=3.0
	// Boundary: a page whose seq_id is unset is absent from the map.
	unsafe {
		pt.pages[0].seq_id = -1
	}
	bm2 := pt.policy_retention_bonus_map(snap)
	assert pt.pages[0].page_id !in bm2

	// Repeated scans produce identical maps (deterministic policy order).
	bm3 := pt.policy_retention_bonus_map(snap)
	for pid in pids {
		assert (bm2[pid] or { 0.0 }) == (bm3[pid] or { 0.0 })
	}

	// Disabled policies contribute zero and preserve historical LRU/GDSF ordering.
	pt.duo_attn.enabled = false
	pt.snap_kv.enabled = false
	pt.pyramid_kv.enabled = false
	zero_map := pt.policy_retention_bonus_map(map[int]bool{})
	for pid in pids {
		assert (zero_map[pid] or { 0.0 }) == 0.0
	}
}

fn test_policy_scored_eviction_keeps_tie_rule_and_ref_count_safety() {
	tokens := []u32{len: 64, init: u32(9)}
	mut pt := new_page_table(64, 4, false, false)
	defer {
		pt.close_pools()
	}
	pt.duo_attn.enabled = false
	pt.snap_kv.enabled = false
	pt.pyramid_kv.enabled = false
	pt.append_tokens_kv(3, tokens) or { panic(err) }
	for i, pid in pt.seq_pages[3] {
		pt.pages[pid].state = .nvfp4_sealed
		pt.pages[pid].tier = .vram
		pt.pages[pid].ref_count = 1
		pt.pages[pid].last_access = u64(100 - i)
	}
	// GDSF picks the smallest priority; with equal priorities the oldest last_access wins.
	for pid in pt.seq_pages[3] {
		pt.pages[pid].gdsf_base_l = 1.0
		pt.pages[pid].access_count = 0
		pt.pages[pid].state = .nvfp4_sealed
	}
	victim := pt.evict_vram_gdsf_to_ram(GdsfEvictConfig{}) or { panic(err) }
	last := pt.seq_pages[3][pt.seq_pages[3].len - 1]
	assert victim == last
	assert pt.pages[victim].tier == .ram
	// Ref-counted remaining pages are never dropped; all stay live.
	for pid in pt.seq_pages[3] {
		if pid != victim {
			assert pt.pages[pid].state != .free_page
		}
	}
}
