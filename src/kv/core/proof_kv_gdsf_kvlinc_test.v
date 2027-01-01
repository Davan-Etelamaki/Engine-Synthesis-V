// Scope: GDSF offload ordering, compaction, fence retirement, Lloyd-Max, and KVLinC quantization.
// Targets: monotonic GDSF clock, interior checkpointing, K4V4 FWHT, prefetch hysteresis, and sabotage checks.
// Invariants: inflight pages never recycle before fence retire and branchless Lloyd-Max matches brute force.
module core

import kv.alloc
import kv.codecs
import math

// ---- Proofs: Offload-Aware GDSF Clock, Interior Compaction & Fence Retirement ----

fn test_gdsf_clock_monotonicity_and_offload_priority() {
	cfg := GdsfEvictConfig{
		recompute_cost_ns:   100000.0
		ram_reload_cost_ns:  5000.0
		disk_reload_cost_ns: 25000.0
	}

	// Formula check: H_p = L + (freq * cost_p) / size_p.
	h_offloaded := codecs.compute_gdsf_priority(0.0, 1, cfg.ram_reload_cost_ns, 1)
	h_unoffloaded := codecs.compute_gdsf_priority(0.0, 1, cfg.recompute_cost_ns, 1)
	assert h_offloaded == 5000.0
	assert h_unoffloaded == 100000.0
	assert h_offloaded < h_unoffloaded

	// Build RadixTree with 2 equal-frequency leaf branches:
	// Branch A (page 11): already offloaded to RAM -> must evict strictly first.
	// Branch B (page 21): VRAM-only unoffloaded -> higher recompute cost, survives pass 1.
	mut rt := new_radix_tree()
	ps := 4
	toks_a := [u32(10), 11, 12, 13]
	toks_b := [u32(20), 21, 22, 23]
	node_a := rt.insert_prefix_with_state(toks_a, [11], ps, -1, 0)
	node_b := rt.insert_prefix_with_state(toks_b, [21], ps, -1, 0)
	assert node_a > 0 && node_b > 0

	// Mark branch A as already offloaded to RAM while still resident in VRAM.
	assert rt.mark_node_offloaded_ram(node_a, u64(0xaaa1))
	assert !rt.mark_node_offloaded_ram(-1, u64(1))

	l0 := rt.gdsf_clock
	res1 := rt.evict_vram_gdsf(1, cfg)
	assert res1.victims.len == 1
	assert res1.victims[0].page_id == 11, 'already-offloaded page must evict strictly before equal-freq unoffloaded page'
	assert res1.clock_after >= l0 && res1.clock_after == 5000.0

	// Second eviction evicts unoffloaded page 21 and advances clock monotonically: L_new >= L_old.
	l1 := rt.gdsf_clock
	res2 := rt.evict_vram_gdsf(1, cfg)
	assert res2.victims.len == 1
	assert res2.victims[0].page_id == 21
	assert res2.clock_after >= l1 && res2.clock_after == 100000.0

	// PageTable GDSF eviction parity + monotonicity.
	mut pt := new_page_table(8, ps, false, false)
	p_off := pt.alloc_page(false) or { panic(err) }
	p_raw := pt.alloc_page(false) or { panic(err) }
	assert pt.mark_page_offloaded_copy(p_off, true)
	assert !pt.mark_page_offloaded_copy(-1, true)
	pt_l0 := pt.gdsf_clock
	ev1 := pt.evict_vram_gdsf_to_ram(cfg) or { panic(err) }
	assert ev1 == p_off, 'PageTable GDSF must evict already-offloaded page before unoffloaded page'
	assert pt.gdsf_clock >= pt_l0
	pt_l1 := pt.gdsf_clock
	ev2 := pt.evict_vram_gdsf_to_ram(cfg) or { panic(err) }
	assert ev2 == p_raw
	assert pt.gdsf_clock >= pt_l1
}

fn test_interior_checkpoint_compaction_preserves_prefix_lookup() {
	mut rt := new_radix_tree()
	ps := 4
	// 4-block chain: N1(ckpt=10) -> N2(intermediate) -> N3(intermediate) -> N4(ckpt=20)
	toks := [
		u32(1), 2, 3, 4,
		u32(5), 6, 7, 8,
		u32(9), 10, 11, 12,
		u32(13), 14, 15, 16,
	]
	pids := [100, 101, 102, 103]
	leaf := rt.insert_prefix_with_state(toks, pids, ps, 20, 64)
	assert leaf > 0
	// Attach checkpoint milestone 10 on block 0 (node 1).
	m_before := rt.match_prefix_full(toks, ps)
	assert m_before.matched_tokens == 16
	assert m_before.page_ids == pids
	assert rt.attach_state(m_before.node_indices[0], 10, 16)

	// Compact redundant intermediate unpinned nodes N2 and N3 into N4 while keeping N1 (ckpt=10) and N4 (ckpt=20).
	comp := rt.compact_interior_checkpoints()
	assert comp.compacted_nodes == 2, 'expected 2 intermediate nodes compacted, got ${comp.compacted_nodes}'
	assert comp.retained_milestones == 2, 'both checkpoint milestones must remain intact'

	// Full prefix lookup must still match all 16 tokens, all 4 page IDs, and latest GDN checkpoint 20.
	m_after := rt.match_prefix_full(toks, ps)
	assert m_after.matched_tokens == 16
	assert m_after.page_ids == pids
	assert m_after.gdn_checkpoint_id == 20
	assert m_after.gdn_matched_tokens == 16

	// Prefix lookup for milestone 1 alone (first 4 tokens) must still hit checkpoint 10!
	m_first := rt.match_prefix_full(toks[..4], ps)
	assert m_first.matched_tokens == 4
	assert m_first.page_ids == [100]
	assert m_first.gdn_checkpoint_id == 10
}

fn test_fence_retirement_blocks_inflight_recycling_with_sabotage_arm() {
	cfg := GdsfEvictConfig{}
	ps := 4

	// RadixTree fence retirement proof + sabotage arm.
	mut rt := new_radix_tree()
	n1 := rt.insert_prefix_with_state([u32(31), 32, 33, 34], [50], ps, -1, 0)
	assert rt.set_node_fence_epoch(n1, 7)
	assert !rt.set_node_fence_epoch(-1, 7)
	assert !rt.is_node_fence_retired(n1), 'node with fence_epoch=7 must NOT be retired at completed=0'

	// Sabotage arm: attempting eviction while fence 7 is still in flight must recycle 0 pages!
	blocked := rt.evict_vram_gdsf(1, cfg)
	assert blocked.victims.len == 0, 'in-flight fenced node must not be evicted'
	assert blocked.skipped_fenced >= 1

	// Advance fence epoch to 6 (still < 7): still blocked.
	assert rt.advance_fence_epoch(6) == 6
	assert !rt.is_node_fence_retired(n1)
	blocked2 := rt.evict_vram_gdsf(1, cfg)
	assert blocked2.victims.len == 0

	// Advance fence epoch to 7: now retired and evictable!
	assert rt.advance_fence_epoch(7) == 7
	assert rt.is_node_fence_retired(n1)
	ok := rt.evict_vram_gdsf(1, cfg)
	assert ok.victims.len == 1 && ok.victims[0].page_id == 50

	// PageTable fence retirement proof + sabotage arm.
	mut pt := new_page_table(4, ps, false, false)
	pid := pt.alloc_page(false) or { panic(err) }
	assert pt.tag_page_fence_epoch(pid, 12)
	assert !pt.tag_page_fence_epoch(-1, 12)
	assert !pt.is_page_fence_retired(pid)

	// Sabotage arm: eviction must fail with error while only page has in-flight fence 12.
	mut pt_blocked := false
	_ = pt.evict_vram_gdsf_to_ram(cfg) or {
		pt_blocked = true
		-1
	}
	assert pt_blocked, 'PageTable must refuse to recycle page with in-flight fence'

	// Once fence 12 completes, eviction succeeds.
	assert pt.advance_page_fence_epoch(12) == 12
	assert pt.is_page_fence_retired(pid)
	ev := pt.evict_vram_gdsf_to_ram(cfg) or { panic(err) }
	assert ev == pid
}

// ---- Proofs: k4v4_kvlinc (Per-Channel K + Signed-FWHT Lloyd-Max 4-Step Branchless V) ----

fn brute_force_lloyd_max_4bit(z f32) u8 {
	centroids := [
		f32(-2.7326), f32(-2.0690), f32(-1.6180), f32(-1.2562),
		f32(-0.9424), f32(-0.6568), f32(-0.3881), f32(-0.1284),
		f32(0.1284), f32(0.3881), f32(0.6568), f32(0.9424),
		f32(1.2562), f32(1.6180), f32(2.0690), f32(2.7326),
	]!
	mut best_k := 0
	mut best_err := math.abs(f64(z - centroids[0]))
	for k := 1; k < 16; k++ {
		err := math.abs(f64(z - centroids[k]))
		if err < best_err {
			best_err = err
			best_k = k
		}
	}
	return u8(best_k)
}

fn per_token_uniform_4bit_mse(mat []f32, num_tokens int, head_dim int) f64 {
	mut mse := f64(0.0)
	for t := 0; t < num_tokens; t++ {
		base := t * head_dim
		mut mn := mat[base]
		mut mx := mat[base]
		for d := 1; d < head_dim; d++ {
			v := mat[base + d]
			if v < mn {
				mn = v
			}
			if v > mx {
				mx = v
			}
		}
		scale := if mx - mn > f32(1e-12) { (mx - mn) / f32(15.0) } else { f32(1.0) }
		for d := 0; d < head_dim; d++ {
			v := mat[base + d]
			mut q := int(math.round(f64((v - mn) / scale)))
			if q < 0 {
				q = 0
			} else if q > 15 {
				q = 15
			}
			rec := mn + f32(q) * scale
			diff := f64(v - rec)
			mse += diff * diff
		}
	}
	return mse / f64(num_tokens * head_dim)
}

fn test_branchless_lloyd_max_matches_bruteforce_100pct() {
	assert codecs.parse_kv_codec('k4v4_kvlinc') == .k4v4_kvlinc
	assert codecs.parse_kv_codec('kvlinc') == .k4v4_kvlinc
	assert codecs.kv_codec_name(.k4v4_kvlinc) == 'k4v4_kvlinc'
	assert codecs.kv_codec_bytes_per_pair(.k4v4_kvlinc) < codecs.kv_codec_bytes_per_pair(.k8v4)

	// Sweep across [-4.0, +4.0] covering all 16 centroids and interior Voronoi cells.
	mut seen := [16]bool{}
	for step := -4000; step <= 4000; step++ {
		// Avoid exact floating-point midpoint tie ambiguity by offsetting +0.00013.
		z := f32(step) * f32(0.001) + f32(0.00013)
		got := codecs.lloyd_max_4bit_quant_branchless(z)
		want := brute_force_lloyd_max_4bit(z)
		assert got == want, 'branchless mismatch at z=${z}: got=${got} want=${want}'
		seen[int(got)] = true
	}
	for k := 0; k < 16; k++ {
		assert seen[k], 'centroid ${k} was never hit'
	}
}

fn test_k4v4_kvlinc_outlier_k_and_fwht_v_with_sabotage_arm() {
	num_tokens := 16
	head_dim := 128
	total := num_tokens * head_dim
	mut k_mat := []f32{len: total}
	mut v_mat := []f32{len: total}

	// Deterministic pseudo-Gaussian generator (Box-Muller via LCG).
	mut rng := u64(0x123456789abcdef0)
	next_u := fn [mut rng] () f64 {
		rng = rng * u64(6364136223846793005) + u64(1442695040888963407)
		return f64((rng >> 11) & u64(0x1fffffffffffff)) / f64(u64(1) << 53)
	}

	for t := 0; t < num_tokens; t++ {
		for d := 0; d < head_dim; d++ {
			u1 := math.max(next_u(), 1e-9)
			u2 := next_u()
			g := f32(math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2))
			// K has massive persistent channel outliers on channels 0 and 7 (~100x normal).
			if d == 0 {
				k_mat[t * head_dim + d] = f32(60.0) + g * f32(0.5)
			} else if d == 7 {
				k_mat[t * head_dim + d] = f32(-45.0) + g * f32(0.4)
			} else {
				k_mat[t * head_dim + d] = g * f32(0.3)
			}
			// V is Gaussian with occasional per-token coordinate spikes (FWHT spreads outliers).
			v_mat[t * head_dim + d] = if d == (t * 7) % head_dim { g * f32(8.0) } else { g }
		}
	}

	blk := codecs.k4v4_kvlinc_encode(k_mat, v_mat, num_tokens, head_dim, u64(0x9e3779b97f4a7c15)) or {
		panic(err)
	}
	k_rec, v_rec := codecs.k4v4_kvlinc_decode(blk) or { panic(err) }

	mut k_mse := f64(0.0)
	mut v_mse := f64(0.0)
	for i := 0; i < total; i++ {
		dk := f64(k_mat[i] - k_rec[i])
		dv := f64(v_mat[i] - v_rec[i])
		k_mse += dk * dk
		v_mse += dv * dv
	}
	k_mse /= f64(total)
	v_mse /= f64(total)

	// Per-channel K must achieve >10x lower MSE than per-token uniform 4-bit quantization.
	k_pertok_mse := per_token_uniform_4bit_mse(k_mat, num_tokens, head_dim)
	assert k_pertok_mse > k_mse * 10.0, 'expected >10x lower K MSE: kvlinc=${k_mse}, per_tok=${k_pertok_mse}'

	// Signed-FWHT Lloyd-Max V must achieve strictly lower MSE than uniform 4-bit on Gaussian+outlier V.
	v_unif_mse := per_token_uniform_4bit_mse(v_mat, num_tokens, head_dim)
	assert v_mse < v_unif_mse, 'expected lower V MSE than uniform 4-bit: kvlinc=${v_mse}, unif=${v_unif_mse}'

	// Sabotage arm: non-power-of-2 head_dim must fail cleanly.
	mut bad_dim_err := false
	_ = codecs.k4v4_kvlinc_encode(k_mat, v_mat, num_tokens, 96, 1) or {
		bad_dim_err = true
		codecs.K4V4KvlincBlock{}
	}
	assert bad_dim_err, 'non-power-of-2 head_dim must be rejected'

	// Sabotage arm: corrupted sign_seed on decode degrades V MSE severely.
	sabotaged_blk := codecs.K4V4KvlincBlock{
		num_tokens:  blk.num_tokens
		head_dim:    blk.head_dim
		sign_seed:   blk.sign_seed ^ u64(0xffffffff)
		k_min:       blk.k_min
		k_scale:     blk.k_scale
		k_packed_4b: blk.k_packed_4b
		v_sigma:     blk.v_sigma
		v_packed_4b: blk.v_packed_4b
	}
	_, v_bad := codecs.k4v4_kvlinc_decode(sabotaged_blk) or { panic(err) }
	mut v_bad_mse := f64(0.0)
	for i := 0; i < total; i++ {
		dv := f64(v_mat[i] - v_bad[i])
		v_bad_mse += dv * dv
	}
	v_bad_mse /= f64(total)
	assert v_bad_mse > v_mse * 10.0, 'wrong sign_seed must destroy V reconstruction'
}

// ---- Proofs: Predictor-Free Inter-Layer Async KV Prefetch Hysteresis Controller ----

fn test_inter_layer_prefetch_hysteresis_and_sabotage_arm() {
	mut ctrl := alloc.new_inter_layer_prefetch_controller(alloc.InterLayerPrefetchConfig{
		low_overlap_threshold:  0.80
		high_overlap_threshold: 0.90
		min_prefetch_depth:     1
		max_prefetch_depth:     6
		initial_prefetch_depth: 2
	})
	assert ctrl.recommended_prefetch_depth() == 2

	// Block overlap helper check.
	assert alloc.compute_block_overlap_ratio([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
	assert alloc.compute_block_overlap_ratio([1, 2, 3, 4], [1, 2, 9, 10]) == 0.5

	// 1. High resident block overlap (>= 0.90) skips PCIe swap (hysteresis anti-thrashing).
	plan_skip := ctrl.begin_oproj_prefetch(0, 32, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [1, 2, 3, 4, 5, 6, 7, 8, 9, 99])
	assert !plan_skip.should_prefetch
	assert plan_skip.skip_reason == 'high_resident_overlap'
	assert ctrl.prefetches_skipped_hysteresis == 1

	// 2. Low resident overlap launches async prefetch for layer L+1 bounded by current_depth (2).
	plan_go := ctrl.begin_oproj_prefetch(0, 32, [10, 11, 12, 13], [10])
	assert plan_go.should_prefetch
	assert plan_go.target_layer == 1
	assert plan_go.blocks_to_fetch == [11, 12]
	assert ctrl.prefetches_launched == 1

	// 3. Overlap < 0.80 (dma=5ms, mlp=10ms -> 0.50): increases prefetch depth & records zero stall.
	r1 := ctrl.complete_mlp_overlap_sample(10.0, 5.0)
	assert math.abs(r1 - 0.50) < 1e-9
	assert ctrl.recommended_prefetch_depth() == 3
	assert ctrl.depth_increases == 1
	assert ctrl.zero_stall_samples == 1 && ctrl.stall_samples == 0

	// 4. Overlap inside [0.80, 0.90] (dma=8.5ms, mlp=10ms -> 0.85): holds steady & records zero stall.
	r2 := ctrl.complete_mlp_overlap_sample(10.0, 8.5)
	assert math.abs(r2 - 0.85) < 1e-9
	assert ctrl.recommended_prefetch_depth() == 3
	assert ctrl.depth_holds == 1
	assert ctrl.zero_stall_samples == 2 && ctrl.stall_samples == 0

	// 5. Overlap > 0.90 (dma=9.5ms, mlp=10ms -> 0.95): throttles depth down to 2, still zero stall!
	r3 := ctrl.complete_mlp_overlap_sample(10.0, 9.5)
	assert math.abs(r3 - 0.95) < 1e-9
	assert ctrl.recommended_prefetch_depth() == 2
	assert ctrl.depth_throttles == 1
	assert ctrl.zero_stall_samples == 3 && ctrl.stall_samples == 0

	// 6. Sabotage arm: DMA overruns MLP (dma=14ms > mlp=10ms -> 1.40 > 0.90):
	// must throttle depth down to min (1) AND record stall_samples + total_stall_ms == 4.0ms.
	r4 := ctrl.complete_mlp_overlap_sample(10.0, 14.0)
	assert math.abs(r4 - 1.40) < 1e-9
	assert ctrl.recommended_prefetch_depth() == 1
	assert ctrl.stall_samples == 1
	assert math.abs(ctrl.total_stall_ms - 4.0) < 1e-9

	// Terminal layer (layer_idx == num_layers - 1) must never launch prefetch.
	plan_end := ctrl.begin_oproj_prefetch(31, 32, [1, 2], []int{})
	assert !plan_end.should_prefetch
	assert plan_end.skip_reason == 'terminal_or_empty'

	// 7. Cumulative stall-budget guard (reads total_hidden_dma_ms & total_stall_ms):
	// Exact boundary hidden=3.0, stall=1.0 -> 1.0 == 0.25*(3.0+1.0) still increases depth
	// (kills `> -> >=`, `+ -> -`, `* -> /`).
	mut sb_ctrl := alloc.new_inter_layer_prefetch_controller(alloc.InterLayerPrefetchConfig{
		low_overlap_threshold:  0.80
		high_overlap_threshold: 0.90
		min_prefetch_depth:     1
		max_prefetch_depth:     4
		initial_prefetch_depth: 1
	})
	_ = sb_ctrl.complete_mlp_overlap_sample(2.0, 3.0) // hidden=2.0, stall=1.0, overlap=1.5 > 0.90
	_ = sb_ctrl.complete_mlp_overlap_sample(10.0, 1.0) // hidden=3.0, stall=1.0, overlap=0.1 < 0.80
	assert math.abs(sb_ctrl.total_hidden_dma_ms - 3.0) < 1e-9
	assert math.abs(sb_ctrl.total_stall_ms - 1.0) < 1e-9
	assert sb_ctrl.recommended_prefetch_depth() == 2
	assert sb_ctrl.depth_increases == 1
	assert sb_ctrl.depth_holds == 0
	// Excess stall hidden=5.0, stall=3.0 -> 3.0 > 0.25*(5.0+3.0)=2.0 holds depth despite overlap=0.1.
	_ = sb_ctrl.complete_mlp_overlap_sample(1.0, 3.0) // hidden=4.0, stall=3.0, depth 2->1
	_ = sb_ctrl.complete_mlp_overlap_sample(10.0, 1.0) // hidden=5.0, stall=3.0, overlap=0.1 < 0.80
	assert math.abs(sb_ctrl.total_hidden_dma_ms - 5.0) < 1e-9
	assert math.abs(sb_ctrl.total_stall_ms - 3.0) < 1e-9
	assert sb_ctrl.recommended_prefetch_depth() == 1
	assert sb_ctrl.depth_increases == 1
	assert sb_ctrl.depth_holds == 1
}
