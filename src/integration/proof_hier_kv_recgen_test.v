// Scope: Hierarchical KV retrieval profiling, clustering, pooling, and fused readout parity.
// Targets: FPS k-means, control-plane pinning, TSP GDN guard, HS cache restore, RecGen ring, and fused GEMV.
// Invariants: exact needle-cluster isolation and parity against unfused step-by-step reference math.
module integration

import draft.methods
import kv.codecs
import math

fn approx_eq(a f64, b f64, tol f64) bool {
	return math.abs(a - b) <= tol
}

// ============================================================================
// 1-Pass Critical Retrieval Layer Profiler + Negative Controls
// ============================================================================

fn test_proof_one_pass_retrieval_layer_profiler() {
	// Exact drift formula: ||[1, 0] - [0.6, 0.3]||_2 / ||[1, 0]||_2 = sqrt(0.16 + 0.09) = 0.5.
	d_exact := codecs.compute_layer_relative_drift([f32(1.0), 0.0], [f32(0.6), 0.3]) or { panic(err) }
	assert approx_eq(d_exact, 0.5, 1e-5)

	// Entropy and peak sharpness: uniform distribution -> sharpness == 0; Dirac delta -> sharpness == 1.
	ent_unif, sharp_unif := codecs.compute_attn_entropy_and_sharpness([f32(0.25), 0.25, 0.25, 0.25]) or {
		panic(err)
	}
	assert approx_eq(ent_unif, math.log(4.0), 1e-6)
	assert approx_eq(sharp_unif, 0.0, 1e-6)

	ent_needle, sharp_needle := codecs.compute_attn_entropy_and_sharpness([f32(0.0), 1.0, 0.0, 0.0]) or {
		panic(err)
	}
	assert approx_eq(ent_needle, 0.0, 1e-6)
	assert approx_eq(sharp_needle, 1.0, 1e-6)

	// 8 layers: layers 2 and 5 are sharp needle-retrieval layers with high compression drift.
	mut samples := []codecs.RetrievalLayerSample{}
	for l := 0; l < 8; l++ {
		if l == 2 || l == 5 {
			samples << codecs.RetrievalLayerSample{
				layer_idx:      l
				exact_out:      [f32(1.0), 0.0, 0.0, 0.0]
				compressed_out: [f32(0.2), 0.4, 0.0, 0.0]
				attn_probs:     [f32(0.01), 0.97, 0.01, 0.01]
			}
		} else {
			samples << codecs.RetrievalLayerSample{
				layer_idx:      l
				exact_out:      [f32(1.0), 1.0, 1.0, 1.0]
				compressed_out: [f32(0.99), 1.01, 0.99, 1.01]
				attn_probs:     [f32(0.25), 0.25, 0.25, 0.25]
			}
		}
	}

	cfg := codecs.RetrievalProfilerConfig{
		critical_fraction:   0.25
		full_top_k_blocks:   16
		non_critical_blocks: 2
	}
	profiles := codecs.profile_retrieval_layers_one_pass(samples, cfg) or { panic(err) }
	assert profiles.len == 8
	mut crit_count := 0
	for p in profiles {
		if p.layer_idx == 2 || p.layer_idx == 5 {
			assert p.is_critical
			assert p.raw_block_budget == 16
			assert p.peak_sharpness > 0.8
			crit_count++
		} else {
			assert !p.is_critical
			assert p.raw_block_budget == 2
		}
	}
	assert crit_count == 2

	// Negative-control sabotage arms.
	mut bad_drift := false
	codecs.compute_layer_relative_drift([f32(1.0)], [f32(1.0), 2.0]) or { bad_drift = true }
	assert bad_drift

	mut bad_probs := false
	codecs.compute_attn_entropy_and_sharpness([f32(-0.5), 1.5]) or { bad_probs = true }
	assert bad_probs

	mut bad_cfg := false
	codecs.profile_retrieval_layers_one_pass(samples, codecs.RetrievalProfilerConfig{
		critical_fraction: 0.0
	}) or { bad_cfg = true }
	assert bad_cfg
}

// ============================================================================
// FPS K=2 K-Means Chunk Splitting for PHOTON + Negative Controls
// ============================================================================

fn test_proof_fps_kmeans_split_k2() {
	// 7 routine background keys near [1, 0, 0, 0] + 1 distant outlier needle key at [0, 10, 0, 0].
	mut keys := [][]f32{}
	mut vals := [][]f32{}
	for i := 0; i < 7; i++ {
		keys << [f32(1.0 + 0.02 * f32(i)), 0.0, 0.0, 0.0]
		vals << [f32(0.5), 0.0, 0.0, 0.0]
	}
	// Index 7 is the outlier needle key.
	keys << [f32(0.0), 10.0, 0.0, 0.0]
	vals << [f32(0.0), 9.0, 0.0, 0.0]

	probe := [f32(0.0), 1.0, 0.0, 0.0]
	res := codecs.photon_fps_kmeans_split_k2(keys, vals, probe, 4) or { panic(err) }
	assert res.iterations_run == 4
	assert res.seed0 == 7 // max-probe key is the needle
	assert res.clusters[0].raw_count + res.clusters[1].raw_count == 8

	// Verify exact isolation: one cluster holds only the needle (mass=1, log_m_eff=0),
	// the other holds all 7 background keys (mass ~ 7, log_m_eff ~ ln(7)).
	needle_cl := if res.clusters[0].raw_count == 1 { res.clusters[0] } else { res.clusters[1] }
	bg_cl := if res.clusters[0].raw_count == 1 { res.clusters[1] } else { res.clusters[0] }
	assert needle_cl.raw_count == 1
	assert needle_cl.member_indices[0] == 7
	assert approx_eq(needle_cl.effective_mass, 1.0, 1e-6)
	assert approx_eq(needle_cl.log_m_eff, 0.0, 1e-6)
	assert approx_eq(f64(needle_cl.val[1]), 9.0, 1e-5)

	assert bg_cl.raw_count == 7
	assert approx_eq(bg_cl.effective_mass, 7.0, 1e-4)
	assert approx_eq(bg_cl.log_m_eff, math.log(7.0), 1e-4)
	assert approx_eq(f64(bg_cl.val[0]), 0.5, 1e-5)

	// Negative-control sabotage arms.
	mut too_few := false
	codecs.photon_fps_kmeans_split_k2([keys[0]], [vals[0]], probe, 4) or { too_few = true }
	assert too_few

	mut bad_probe := false
	codecs.photon_fps_kmeans_split_k2(keys, vals, [f32(1.0), 2.0], 4) or { bad_probe = true }
	assert bad_probe
}

// ============================================================================
// Control-Plane Pinning Policy + Negative Controls
// ============================================================================

fn test_proof_control_plane_pinning() {
	cfg := codecs.ControlPlanePinConfig{
		seq_len:           20
		header_span:       codecs.TokenSpan{
			start: 4
			end:   6
		}
		tool_schema_spans: [codecs.TokenSpan{
			start: 0
			end:   3
		}]
		active_turn_span:  codecs.TokenSpan{
			start: 16
			end:   20
		}
		max_pinned_budget: 20
		header_first:      true
	}
	plan := codecs.plan_control_plane_pinning(cfg) or { panic(err) }
	assert plan.header_first_applied
	assert plan.pinned_count == 9 // 2 header + 3 tool + 4 active turn
	assert plan.compressible_indices.len == 11

	// Every header, tool, and active-turn token is pinned; compressible tokens are never pinned.
	for idx in [0, 1, 2, 4, 5, 16, 17, 18, 19] {
		assert codecs.is_token_pinned(&plan, idx)
	}
	for idx in plan.compressible_indices {
		assert !codecs.is_token_pinned(&plan, idx)
	}
	// Out-of-bounds safely false.
	assert !codecs.is_token_pinned(&plan, -1)
	assert !codecs.is_token_pinned(&plan, 999)

	// Header-first invariant: header tokens [4, 5] appear strictly before compressed prefix slots.
	assert plan.layout_order.len == 20
	assert plan.layout_order[0] == 4 && plan.layout_order[1] == 5

	// Negative-control sabotage arm: out-of-bounds span must fail RED.
	mut bad_span := false
	codecs.plan_control_plane_pinning(codecs.ControlPlanePinConfig{
		seq_len:     10
		header_span: codecs.TokenSpan{
			start: 8
			end:   12
		}
	}) or { bad_span = true }
	assert bad_span
}

// ============================================================================
// Two-Level fine_skip + split_pooling Hierarchical KV Scheduler
// ============================================================================

fn test_proof_fine_skip_and_split_pooling() {
	parent := [f32(1.0), 2.0, 3.0, 4.0]
	fine := [f32(5.0), 6.0, 7.0, 8.0]

	// logit = 0 -> w = 0.5 -> midpoint [3, 4, 5, 6].
	b_mid := codecs.photon_fine_skip_blend(parent, fine, 0.0) or { panic(err) }
	assert approx_eq(b_mid.gate_weight, 0.5, 1e-6)
	for i := 0; i < 4; i++ {
		assert approx_eq(f64(b_mid.fused[i]), f64(parent[i]) + 2.0, 1e-5)
	}

	// Extreme negative logit -> collapses to parent; extreme positive -> collapses to fine.
	b_parent := codecs.photon_fine_skip_blend(parent, fine, -40.0) or { panic(err) }
	assert approx_eq(f64(b_parent.fused[0]), 1.0, 1e-5)
	b_fine := codecs.photon_fine_skip_blend(parent, fine, 40.0) or { panic(err) }
	assert approx_eq(f64(b_fine.fused[0]), 5.0, 1e-5)

	// Split pooling with 2 heads over width=4:
	// Child 0 has strong signal in slice 0 [10, 20], Child 1 in slice 1 [30, 40].
	children := [
		[f32(10.0), 20.0, 0.0, 0.0],
		[f32(0.0), 0.0, 30.0, 40.0],
	]
	queries := [
		[f32(100.0), 0.0, 0.0, 0.0], // head 0 strongly attends to child 0 -> writes slice [0..2)
		[f32(0.0), 0.0, 100.0, 0.0], // head 1 strongly attends to child 1 -> writes slice [2..4)
	]
	pooled := codecs.photon_split_pooling(children, queries) or { panic(err) }
	assert pooled.len == 4
	assert approx_eq(f64(pooled[0]), 10.0, 1e-3)
	assert approx_eq(f64(pooled[1]), 20.0, 1e-3)
	assert approx_eq(f64(pooled[2]), 30.0, 1e-3)
	assert approx_eq(f64(pooled[3]), 40.0, 1e-3)

	sched := codecs.schedule_two_level_photon_kv(1024, 16, 4, 128, 8, 0.0) or { panic(err) }
	assert sched.fine_chunks == 64
	assert sched.top_chunks == 16
	assert sched.slice_width == 16
	assert approx_eq(sched.gate_weight, 0.5, 1e-6)

	// Negative-control sabotage arms.
	mut bad_blend := false
	codecs.photon_fine_skip_blend(parent, [f32(1.0)], 0.0) or { bad_blend = true }
	assert bad_blend

	mut bad_split := false
	codecs.photon_split_pooling(children, [queries[0], queries[1], queries[0]]) or { bad_split = true }
	assert bad_split

	mut bad_sched := false
	codecs.schedule_two_level_photon_kv(1024, 16, 4, 126, 8, 0.0) or { bad_sched = true }
	assert bad_sched
}

// ============================================================================
// Decoupled TSP (GDN-Guarded) + GQA 1D-Pooled Scoring
// ============================================================================

fn test_proof_tsp_gdn_guard_and_gqa_pooling() {
	scores := [f32(0.1), 0.9, 0.2, 0.8, 0.05, 0.95, 0.1, 0.1, 0.3, 0.4]

	// GDN Guard (negative control / safety invariant): MUST force TSP OFF on GDN layer
	// or when any downstream GDN layer exists.
	gdn_plan := codecs.plan_decoupled_tsp(scores, codecs.TspConfig{
		layer_idx:          10
		tsp_layer:          8
		is_gdn_layer:       true
		has_downstream_gdn: false
		seq_len:            10
		obs_window:         2
		tsp_rate:           0.5
		kv_retain_rate:     0.25
	}) or { panic(err) }
	assert !gdn_plan.tsp_applied
	assert gdn_plan.gdn_guard_triggered
	assert gdn_plan.kept_indices.len == 10
	assert approx_eq(gdn_plan.rescaled_kv_retain_rate, 0.25, 1e-6)

	downstream_gdn_plan := codecs.plan_decoupled_tsp(scores, codecs.TspConfig{
		layer_idx:          10
		tsp_layer:          8
		is_gdn_layer:       false
		has_downstream_gdn: true
		seq_len:            10
		obs_window:         2
		tsp_rate:           0.5
		kv_retain_rate:     0.25
	}) or { panic(err) }
	assert !downstream_gdn_plan.tsp_applied
	assert downstream_gdn_plan.gdn_guard_triggered
	assert downstream_gdn_plan.kept_indices.len == 10

	// Pure-Attention Dense Path: activates at layer >= tsp_layer, keeps top-(5-2)=3 prefix
	// tokens {1, 3, 5} + recent 2 tokens {8, 9}, sorted ascending, and rescales retain rate 0.25/0.5 = 0.5.
	dense_plan := codecs.plan_decoupled_tsp(scores, codecs.TspConfig{
		layer_idx:          10
		tsp_layer:          8
		is_gdn_layer:       false
		has_downstream_gdn: false
		seq_len:            10
		obs_window:         2
		tsp_rate:           0.5
		kv_retain_rate:     0.25
	}) or { panic(err) }
	assert dense_plan.tsp_applied
	assert !dense_plan.gdn_guard_triggered
	assert dense_plan.kept_indices == [1, 3, 5, 8, 9]
	assert approx_eq(dense_plan.rescaled_kv_retain_rate, 0.5, 1e-6)

	// GQA-grouped 1D-pooled scoring: 4 query heads -> 2 KV heads, obs_window=2, prefix_len=6.
	attn_obs := [
		// KV head 0 (q_heads 0, 1): strong peak at pos 2
		[[f32(0.0), 0.0, 1.0, 0.0, 0.0, 0.0], [f32(0.0), 0.0, 1.0, 0.0, 0.0, 0.0]],
		[[f32(0.0), 0.0, 0.5, 0.0, 0.0, 0.0], [f32(0.0), 0.0, 0.5, 0.0, 0.0, 0.0]],
		// KV head 1 (q_heads 2, 3): strong peak at pos 4
		[[f32(0.0), 0.0, 0.0, 0.0, 1.0, 0.0], [f32(0.0), 0.0, 0.0, 0.0, 1.0, 0.0]],
		[[f32(0.0), 0.0, 0.0, 0.0, 1.0, 0.0], [f32(0.0), 0.0, 0.0, 0.0, 1.0, 0.0]],
	]
	pooled_max := codecs.gqa_pooled_importance_scores(attn_obs, 2, 3, .max) or { panic(err) }
	assert pooled_max.len == 2
	// With kernel=3 max pool, pos 1, 2, 3 inherit peak (2.0 + 1.0 = 3.0) for KV head 0.
	assert approx_eq(f64(pooled_max[0][2]), 3.0, 1e-5)
	assert approx_eq(f64(pooled_max[1][4]), 4.0, 1e-5)

	pooled_avg := codecs.gqa_pooled_importance_scores(attn_obs, 2, 3, .avg) or { panic(err) }
	assert approx_eq(f64(pooled_avg[0][2]), 1.0, 1e-5) // (2.0/3 + 1.0/3) = 1.0

	selected := codecs.select_gqa_topk_with_recent(pooled_max, 4, 2) or { panic(err) }
	assert selected.len == 2
	assert selected[0].len == 4
	assert selected[0][2] == 6 && selected[0][3] == 7 // recent window preserved
	assert selected[1][2] == 6 && selected[1][3] == 7

	// Negative-control sabotage arms: even kernel_size must fail RED.
	mut bad_kernel := false
	codecs.gqa_pooled_importance_scores(attn_obs, 2, 4, .avg) or { bad_kernel = true }
	assert bad_kernel

	mut bad_budget := false
	codecs.select_gqa_topk_with_recent(pooled_max, 1, 2) or { bad_budget = true }
	assert bad_budget
}

// ============================================================================
// HsCache Hidden-State Restoration Cache + Negative Controls
// ============================================================================

fn test_proof_hs_cache_restore_and_kv_projection() {
	mut cache := codecs.new_hs_cache(2)
	h_block := [f32(2.0), -1.0, 3.0]
	cache.stash_pruned_block(9, 42, h_block) or { panic(err) }
	assert cache.has_block(9, 42)
	assert !cache.has_block(9, 99)

	restored := cache.restore_block(9, 42) or { panic(err) }
	assert restored == h_block

	// Project K and V on demand from restored hidden state.
	wk := [
		[f32(1.0), 0.0, 1.0], // 2*1 + (-1)*0 + 3*1 = 5
		[f32(0.0), 2.0, 1.0], // 2*0 + (-1)*2 + 3*1 = 1
	]
	wv := [
		[f32(1.0), 1.0, 1.0], // 2 - 1 + 3 = 4
		[f32(-1.0), 0.0, 2.0], // -2 + 0 + 6 = 4
	]
	k_proj, v_proj := cache.restore_and_project_kv(9, 42, wk, wv) or { panic(err) }
	assert approx_eq(f64(k_proj[0]), 5.0, 1e-5)
	assert approx_eq(f64(k_proj[1]), 1.0, 1e-5)
	assert approx_eq(f64(v_proj[0]), 4.0, 1e-5)
	assert approx_eq(f64(v_proj[1]), 4.0, 1e-5)
	assert cache.total_restores == 2

	// Negative-control sabotage arms: capacity overflow and cache miss.
	cache.stash_pruned_block(19, 1, [f32(1.0), 2.0, 3.0]) or { panic(err) }
	mut cap_err := false
	cache.stash_pruned_block(29, 2, [f32(1.0), 2.0, 3.0]) or { cap_err = true }
	assert cap_err

	mut miss_err := false
	cache.restore_block(9, 777) or { miss_err = true }
	assert miss_err
	assert cache.total_misses == 1
}

// ============================================================================
// Deduplicated Base Dict, Hot/Cold CTAs, Split-K Cap, UpdateNorm
// ============================================================================

fn test_proof_dedup_base_and_split_shape_and_update_norm() {
	// Context with repeated token IDs: token 100 appears 5x, token 200 appears 2x, token 300 appears 1x.
	ctx := [u32(100), 200, 100, 300, 100, 200, 100, 100]
	dict := methods.build_active_token_base_dict(ctx) or { panic(err) }
	assert dict.active_types.len == 3
	assert dict.slots.len == 8
	assert dict.type_counts[0] == 5 && dict.type_counts[1] == 2 && dict.type_counts[2] == 1

	// Hot/cold CTA bucketing: max_hot_types=1 -> type 0 (count=5) gets 1 hot CTA,
	// types 1 and 2 packed into 1 cold CTA (cold_types_per_cta=64).
	buckets := methods.partition_hot_cold_cta_buckets(&dict, 1, 64) or { panic(err) }
	assert buckets.hot_type_indices == [0]
	assert buckets.cold_type_indices.len == 2
	assert buckets.hot_ctas == 1 && buckets.cold_ctas == 1 && buckets.total_ctas == 2

	// Deduplicated Base attention mathematical equivalence proof vs brute-force per-position attention.
	q := [f32(1.0), -0.5, 0.25, 0.75]
	base_k := [
		[f32(0.5), 0.2, 0.1, 0.0],
		[f32(-0.3), 0.8, 0.4, 0.2],
		[f32(0.1), -0.1, 0.9, 0.6],
	]
	base_v := [
		[f32(1.0), 2.0],
		[f32(-1.0), 0.5],
		[f32(3.0), -2.0],
	]
	stage_logits := [f32(0.2), -0.1, 0.4, 0.7, -0.3, 0.1, 0.5, 0.0]

	dedup_out, type_mass := methods.compute_dedup_base_attention(&dict, q, base_k, base_v,
		stage_logits) or { panic(err) }

	// Sum of gathered type_mass must equal 1.0.
	mut mass_sum := f64(0.0)
	for m in type_mass {
		mass_sum += m
	}
	assert approx_eq(mass_sum, 1.0, 1e-6)

	// Brute-force position-wise reference.
	inv_sqrt_d := 1.0 / math.sqrt(4.0)
	mut ref_logits := []f64{len: ctx.len}
	mut max_l := -1e300
	for t := 0; t < ctx.len; t++ {
		ty := dict.slots[t]
		mut dot := f64(0.0)
		for d := 0; d < 4; d++ {
			dot += f64(q[d]) * f64(base_k[ty][d])
		}
		l := f64(stage_logits[t]) + dot * inv_sqrt_d
		ref_logits[t] = l
		if l > max_l {
			max_l = l
		}
	}
	mut sum_w := f64(0.0)
	for l in ref_logits {
		sum_w += math.exp(l - max_l)
	}
	mut ref_out := [f64(0.0), 0.0]
	for t := 0; t < ctx.len; t++ {
		p := math.exp(ref_logits[t] - max_l) / sum_w
		ty := dict.slots[t]
		ref_out[0] += p * f64(base_v[ty][0])
		ref_out[1] += p * f64(base_v[ty][1])
	}
	assert approx_eq(f64(dedup_out[0]), ref_out[0], 1e-5)
	assert approx_eq(f64(dedup_out[1]), ref_out[1], 1e-5)

	// Adaptive split_shape workspace cap:
	// per_split = 4 * 8 * 32 * (128 + 2) = 133,120 bytes.
	// With 512 KiB budget (524,288 bytes), max splits = 3 -> n_splits <= 3 and workspace <= budget.
	plan := methods.compute_adaptive_split_shape(methods.SplitShapeConfig{
		batch:                 8
		n_heads:               32
		head_groups:           4
		seq_len:               4096
		head_dim:              128
		num_sms:               128
		min_span:              64
		workspace_limit_bytes: u64(512) * 1024
	}) or { panic(err) }
	assert plan.within_budget
	assert plan.n_splits == 3
	assert plan.workspace_bytes <= u64(512) * 1024
	assert plan.span * plan.n_splits >= 4096

	// Negative-control sabotage arm: impossible budget must fail RED.
	mut ws_oom := false
	methods.compute_adaptive_split_shape(methods.SplitShapeConfig{
		batch:                 8
		n_heads:               32
		head_groups:           4
		seq_len:               4096
		head_dim:              128
		num_sms:               128
		min_span:              64
		workspace_limit_bytes: u64(1024)
	}) or { ws_oom = true }
	assert ws_oom

	// Inter-pass update_norm tracker.
	mut tracker := methods.new_update_norm_tracker(1.0)
	rec_in := [f32(1.0), 2.0, 3.0, 4.0]
	raw_h := [f32(11.0), 12.0, 13.0, 14.0] // raw delta = [10, 10, 10, 10], raw_rms = 10.0
	normed := tracker.apply_interpass_update_norm(1, rec_in, raw_h) or { panic(err) }
	assert tracker.history.len == 1
	assert approx_eq(tracker.history[0].raw_delta_rms, 10.0, 1e-5)
	assert approx_eq(tracker.history[0].applied_delta_rms, 1.0, 1e-4)
	assert approx_eq(f64(normed[0]), 2.0, 1e-4)
}

// ============================================================================
// Zero-MTP RecGen Drafter + Verified-Only O(1) Ring+Prefix KV
// ============================================================================

fn test_proof_recgen_and_verified_ring_prefix_kv() {
	// Tap fusion + Zero-MTP recursive drafting.
	fused := methods.fuse_recgen_target_taps([f32(1.0), 0.0, 0.0, 0.0], [f32(0.0), 1.0, 0.0, 0.0],
		[f32(0.0), 0.0, 1.0, 0.0], 0.2, 0.3, 0.5) or { panic(err) }
	assert approx_eq(f64(fused[0]), 0.2, 1e-5)
	assert approx_eq(f64(fused[1]), 0.3, 1e-5)
	assert approx_eq(f64(fused[2]), 0.5, 1e-5)

	lora_down := [
		[f32(1.0), 0.0, 0.0, 0.0],
		[f32(0.0), 1.0, 0.0, 0.0],
	]
	lora_up := [
		[f32(0.0), 0.5],
		[f32(0.5), 0.0],
		[f32(0.0), 0.0],
		[f32(0.2), 0.2],
	]
	shortlist_head := [
		[f32(1.0), 0.0, 0.0, 0.0],
		[f32(0.0), 1.0, 0.0, 0.0],
		[f32(0.0), 0.0, 1.0, 0.0],
	]
	res := methods.run_recgen_zero_mtp_draft(fused, lora_down, lora_up, shortlist_head,
		methods.RecGenConfig{
		hidden_dim:      4
		draft_k:         3
		lora_rank:       2
		shortlist_vocab: [u32(1001), 1002, 1003]
		slot_gates:      [f32(0.5), 0.8, 1.0]
	}) or { panic(err) }
	assert res.reused_target_layer
	assert res.separate_mtp_bytes == 0
	assert res.draft_tokens.len == 3
	assert res.latent_states.len == 3

	// Verified-only O(1) Ring + 1/4-rate coarse prefix KV manager.
	mut kv_mgr := methods.new_verified_ring_prefix_kv(8, 4, 4) or { panic(err) }

	// Negative-control sabotage arm: unverified draft tokens MUST be rejected with ZERO state mutation!
	mut unverified_rejected := false
	kv_mgr.ingest_verified_tokens([u32(999)], [[f32(1.0), 2.0]], [[f32(3.0), 4.0]], false) or {
		unverified_rejected = true
	}
	assert unverified_rejected
	assert kv_mgr.rejected_unverified_attempts == 1
	assert kv_mgr.total_verified_ingested == 0
	assert kv_mgr.effective_kv_len() == 0

	// Ingest 64 verified tokens -> effective_kv_len MUST stay O(1) <= ring_window + prefix_slots (12).
	for t := 0; t < 64; t++ {
		kv_mgr.ingest_verified_tokens([u32(t)], [[f32(t), 1.0]], [[f32(1.0), f32(t)]],
			true) or { panic(err) }
		assert kv_mgr.effective_kv_len() <= 12
	}
	assert kv_mgr.total_verified_ingested == 64
	assert kv_mgr.ring_count == 8
	assert kv_mgr.prefix_count == 4
	assert kv_mgr.effective_kv_len() == 12
}

// ============================================================================
// Fused HC, Small-M GEMV, RMS-Scaled Horizontal Feedback
// ============================================================================

fn test_proof_fused_hc_small_m_gemv_and_feedback() {
	// Fused HC write + inject + read + RMSNorm planner & mathematical equivalence.
	hc_plan := methods.plan_fused_hc_write_inject_read_rmsnorm(256, 2) or { panic(err) }
	assert hc_plan.fused_launches == 1
	assert hc_plan.eliminated_hbm_roundtrips == 4
	assert hc_plan.fp32_register_state

	r_in := [f32(1.0), -2.0, 0.5, 1.5]
	z_in := [f32(0.5), 0.5, -0.5, 0.5]
	proj := [f32(0.2), 0.1, -0.3, 0.4]
	h1 := [f32(-0.5), 1.0, 0.2, -0.2]
	w_norm := [f32(1.0), 1.2, 0.8, 1.1]
	b_in := f32(0.4)
	dt := 0.25
	log_a := 0.0
	a00 := f32(0.7)
	a10 := f32(0.3)
	eps := 1e-6

	fused_out := methods.exec_fused_hc_write_inject_read_rmsnorm(r_in, b_in, z_in, dt, log_a,
		proj, h1, a00, a10, w_norm, eps) or { panic(err) }

	// Verify exact match against step-by-step unfused reference.
	decay := math.exp(-dt * math.exp(log_a))
	mut u_ref := []f64{len: 4}
	mut ss := f64(0.0)
	for i := 0; i < 4; i++ {
		x := f64(r_in[i]) + f64(b_in) * f64(z_in[i])
		h0 := x * decay + f64(proj[i])
		ui := f64(a00) * h0 + f64(a10) * f64(h1[i])
		u_ref[i] = ui
		ss += ui * ui
	}
	inv_rms := 1.0 / math.sqrt(ss / 4.0 + eps)
	for i := 0; i < 4; i++ {
		assert approx_eq(f64(fused_out[i]), u_ref[i] * inv_rms * f64(w_norm[i]), 1e-5)
	}

	// Small-M (M=1..3) register-resident GEMV descriptor + multi-pass exactness.
	desc := methods.plan_small_m_gemv_dispatch(3, 4096, 2048, 64, 32) or { panic(err) }
	assert desc.weight_hbm_reads == 1
	assert desc.register_accumulators == 3
	assert approx_eq(desc.bw_amortization_factor, 3.0, 1e-6)

	// Negative-control sabotage arm: M=4 must be rejected by small-M register-resident dispatcher.
	mut bad_m := false
	methods.plan_small_m_gemv_dispatch(4, 4096, 2048, 64, 32) or { bad_m = true }
	assert bad_m

	x_passes := [
		[f32(1.0), 2.0, 3.0],
		[f32(-1.0), 0.5, 2.0],
		[f32(0.0), 4.0, -1.0],
	]
	w_nk := [
		[f32(2.0), -1.0, 0.5],
		[f32(0.5), 3.0, -2.0],
	]
	y_passes := methods.exec_small_m_gemv(x_passes, w_nk) or { panic(err) }
	assert y_passes.len == 3
	// Pass 0: [2*1 - 1*2 + 0.5*3 = 1.5, 0.5*1 + 3*2 - 2*3 = 0.5]
	assert approx_eq(f64(y_passes[0][0]), 1.5, 1e-5)
	assert approx_eq(f64(y_passes[0][1]), 0.5, 1e-5)
	// Pass 1: [2*(-1) - 1*0.5 + 0.5*2 = -1.5, 0.5*(-1) + 3*0.5 - 2*2 = -3.0]
	assert approx_eq(f64(y_passes[1][0]), -1.5, 1e-5)
	assert approx_eq(f64(y_passes[1][1]), -3.0, 1e-5)
	// Pass 2: [2*0 - 1*4 + 0.5*(-1) = -4.5, 0.5*0 + 3*4 - 2*(-1) = 14.0]
	assert approx_eq(f64(y_passes[2][0]), -4.5, 1e-5)
	assert approx_eq(f64(y_passes[2][1]), 14.0, 1e-5)

	// RMS-scaled horizontal feedback step + document boundary zeroing.
	e := [f32(2.0), 2.0, 2.0, 2.0] // rms(e) = 2.0
	prev_proj := [f32(4.0), 4.0, 4.0, 4.0]
	gate_logits := [f32(0.0), 0.0, 0.0, 0.0] // sigmoid = 0.5 -> gated = [2,2,2,2], rms_norm(gated) = [1,1,1,1]
	// f = [1,1,1,1] * 2.0 = [2,2,2,2]; e_out = 2.0 + 0.3 * 2.0 = 2.6.
	fb_out := methods.exec_rms_scaled_horizontal_feedback(e, prev_proj, gate_logits, 0.3,
		false, 1e-6) or { panic(err) }
	for i := 0; i < 4; i++ {
		assert approx_eq(f64(fb_out[i]), 2.6, 1e-4)
	}

	// Negative-control / boundary invariant: document boundary MUST strictly zero feedback (e_out == e).
	fb_doc := methods.exec_rms_scaled_horizontal_feedback(e, prev_proj, gate_logits, 0.3,
		true, 1e-6) or { panic(err) }
	assert fb_doc == e
}
