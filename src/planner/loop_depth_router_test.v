// Scope: Folded-standardization pass-1 depth router and data-driven loop KV pool layout proofs.
// Targets: Pass1DepthRouter, LoopCacheLayout, StateSlotSpec, and KVFamilyPoolPlan.
// Invariants: folded dot-product exact parity vs naive (x - mean)/std oracle (<1e-12),
// fail-closed non-finite/zero-std guards, and exact byte conservation across all 4 KV policies.
module planner

import config
import math

fn naive_unfolded_route_oracle(d_model int, z1 []f64, seq_len int, raw_w [][]f64, raw_b []f64, mean []f64, std []f64, thresholds []f64) (int, []f64, []f64) {
	mut feat := []f64{len: d_model * 2}
	for s := 0; s < seq_len; s++ {
		for d := 0; d < d_model; d++ {
			feat[d] += z1[s * d_model + d] / f64(seq_len)
		}
	}
	for d := 0; d < d_model; d++ {
		feat[d_model + d] = z1[(seq_len - 1) * d_model + d]
	}
	mut x_std := []f64{len: d_model * 2}
	for i := 0; i < feat.len; i++ {
		x_std[i] = (feat[i] - mean[i]) / std[i]
	}
	mut probs := []f64{}
	mut logits := []f64{}
	for t := 0; t < raw_w.len; t++ {
		mut logit := raw_b[t]
		for i := 0; i < x_std.len; i++ {
			logit += raw_w[t][i] * x_std[i]
		}
		p := 1.0 / (1.0 + math.exp(-logit))
		logits << logit
		probs << p
		if p < thresholds[t] {
			return t + 1, probs, logits
		}
	}
	return raw_w.len + 1, probs, logits
}

fn test_folded_standardization_exact_equivalence_vs_naive_oracle() {
	d_model := 3
	max_loops := 4
	mean := [0.25, -0.50, 1.20, 0.10, -0.30, 0.80]
	std := [0.50, 2.00, 1.25, 0.80, 1.50, 0.40]
	raw_w := [
		[1.20, 0.10, -0.05, 1.10, 0.05, 0.10],
		[0.10, 1.40, 0.05, 0.05, 1.20, -0.05],
		[-0.05, 0.10, 1.50, 0.05, 0.10, 1.30],
	]
	raw_b := [0.15, -0.25, -0.60]
	thresholds := [0.50, 0.55, 0.60]

	router := new_pass1_depth_router(d_model, max_loops, raw_w, raw_b, mean, std, thresholds) or {
		panic(err)
	}

	// Four distinct z1 inputs exercising early-exit at depth 1, 2, 3, and full depth 4.
	inputs := [
		// Depth 1 (gate 0 fails)
		[-3.0, -3.0, -3.0, -3.5, -2.5, -2.5],
		// Depth 2 (passes gate 0, stops at gate 1)
		[4.0, -4.0, -3.0, 4.5, -4.5, -2.5],
		// Depth 3 (passes gates 0 & 1, stops at gate 2)
		[4.0, 4.0, -4.0, 4.5, 4.5, -4.5],
		// Depth 4 (passes all gates)
		[3.5, 4.0, 4.5, 4.0, 4.5, 5.0, 4.5, 5.0, 5.5],
	]
	seq_lens := [2, 2, 2, 3]
	mut seen_depths := map[int]bool{}

	for idx, z1 in inputs {
		sl := seq_lens[idx]
		dec := router.route_pass1(z1, sl) or { panic(err) }
		exp_depth, exp_probs, exp_logits := naive_unfolded_route_oracle(d_model, z1, sl, raw_w,
			raw_b, mean, std, thresholds)
		assert dec.selected_depth == exp_depth
		assert dec.continue_probs.len == exp_probs.len
		assert dec.logits.len == exp_logits.len
		for j := 0; j < exp_probs.len; j++ {
			assert math.abs(dec.logits[j] - exp_logits[j]) < 1e-12
			assert math.abs(dec.continue_probs[j] - exp_probs[j]) < 1e-12
		}
		seen_depths[dec.selected_depth] = true
	}
	assert seen_depths[1] && seen_depths[2] && seen_depths[3] && seen_depths[4]
}

fn test_pass1_depth_router_fail_closed_guards() {
	// Zero std must fail closed.
	mut zero_std_err := false
	_ := new_pass1_depth_router(2, 2, [[1.0, 1.0, 1.0, 1.0]], [0.0], [0.0, 0.0, 0.0, 0.0],
		[1.0, 0.0, 1.0, 1.0], [0.5]) or {
		zero_std_err = err.msg().contains('feat_std')
		Pass1DepthRouter{}
	}
	assert zero_std_err

	// NaN input activation must fail closed.
	r := new_pass1_depth_router(2, 2, [[1.0, 0.0, 0.0, 1.0]], [0.0], [0.0, 0.0, 0.0, 0.0],
		[1.0, 1.0, 1.0, 1.0], [0.5]) or { panic(err) }
	mut nan_act_err := false
	_ := r.route_pass1([1.0, math.nan()], 1) or {
		nan_act_err = err.msg().contains('non-finite')
		DepthRouteDecision{}
	}
	assert nan_act_err

	// max_loops == 1 always selects depth 1 with zero heads.
	r1 := new_pass1_depth_router(2, 1, [][]f64{}, []f64{}, [0.0, 0.0, 0.0, 0.0],
		[1.0, 1.0, 1.0, 1.0], []f64{}) or { panic(err) }
	d1 := r1.route_pass1([0.5, -0.5], 1) or { panic(err) }
	assert d1.selected_depth == 1
	assert d1.continue_probs.len == 0
}

fn test_loop_cache_layout_all_four_policies_and_recurrent_pools() {
	// 12 layers, 256 bytes/tok/layer => 3072 bytes/tok per KV slot.
	num_loops := 4
	layers := 12
	bpt_layer := 256.0
	slot_bpt := f64(layers) * bpt_layer
	ctx := 2
	seq := i64(8192)

	// 1. per_loop: 4 distinct global slots.
	l_per := build_loop_cache_layout(num_loops, LoopKvPolicy{ kind: .per_loop }, layers, 4, 256,
		bpt_layer, []StateSlotSpec{}) or { panic(err) }
	assert l_per.slots.len == 4
	assert l_per.loop_to_slot == [0, 1, 2, 3]
	p_per := plan_kv_family_pools(l_per, ctx, seq) or { panic(err) }
	assert p_per.total_kv_bytes == u64(4) * u64(ctx) * u64(seq) * u64(slot_bpt)
	assert p_per.groups.len == 1 && p_per.groups[0].group_key == 'kv:global'

	// 2. last_loop: 1 global slot owned only by loop 3.
	l_last := build_loop_cache_layout(num_loops, LoopKvPolicy{ kind: .last_loop }, layers, 4, 256,
		bpt_layer, []StateSlotSpec{}) or { panic(err) }
	assert l_last.slots.len == 1
	assert l_last.loop_to_slot == [-1, -1, -1, 0]
	assert l_last.slots[0].owner_loops == [3]
	p_last := plan_kv_family_pools(l_last, ctx, seq) or { panic(err) }
	assert p_last.total_kv_bytes == u64(1) * u64(ctx) * u64(seq) * u64(slot_bpt)

	// 3. share_prev(2): 2 distinct slots shared cyclically [0, 1, 0, 1].
	l_share := build_loop_cache_layout(num_loops, LoopKvPolicy{ kind: .share_prev, param: 2 },
		layers, 4, 256, bpt_layer, []StateSlotSpec{}) or { panic(err) }
	assert l_share.slots.len == 2
	assert l_share.loop_to_slot == [0, 1, 0, 1]
	assert l_share.slots[0].owner_loops == [0, 2]
	assert l_share.slots[1].owner_loops == [1, 3]
	p_share := plan_kv_family_pools(l_share, ctx, seq) or { panic(err) }
	assert p_share.total_kv_bytes == u64(2) * u64(ctx) * u64(seq) * u64(slot_bpt)

	// 4. first_global_window(512) + window-grouped recurrent StateSlotSpec pools.
	rec_specs := [
		StateSlotSpec{
			family_name:         'gdn_ssm'
			is_recurrent:        true
			window_tokens:       0
			fixed_bytes_per_ctx: 4194304
			owner_loops:         [0, 1, 2, 3]
		},
		StateSlotSpec{
			family_name:         'local_conv_ring'
			is_recurrent:        true
			window_tokens:       64
			bytes_per_token:     128.0
			fixed_bytes_per_ctx: 65536
			owner_loops:         [1, 2, 3]
		},
	]
	l_fgw := build_loop_cache_layout(num_loops, LoopKvPolicy{ kind: .first_global_window, param: 512 },
		layers, 4, 256, bpt_layer, rec_specs) or { panic(err) }
	assert l_fgw.slots.len == 6
	assert l_fgw.slots[0].window_tokens == 0
	assert l_fgw.slots[1].window_tokens == 512
	assert l_fgw.slots[3].window_tokens == 512

	p_fgw := plan_kv_family_pools(l_fgw, ctx, seq) or { panic(err) }
	exp_kv := u64(ctx) * (u64(seq) + u64(3) * u64(512)) * u64(slot_bpt)
	exp_rec := u64(ctx) * u64(4194304) + u64(ctx) * (u64(65536) + u64(64) * u64(128))
	assert p_fgw.total_kv_bytes == exp_kv
	assert p_fgw.total_recurrent_bytes == exp_rec
	assert p_fgw.total_bytes == exp_kv + exp_rec
	assert p_fgw.groups.len == 4
	assert p_fgw.groups.any(it.group_key == 'kv:global' && it.slot_ids.len == 1)
	assert p_fgw.groups.any(it.group_key == 'kv:window_512' && it.slot_ids.len == 3)
	assert p_fgw.groups.any(it.group_key == 'recurrent:global' && it.slot_ids.len == 1)
	assert p_fgw.groups.any(it.group_key == 'recurrent:window_64' && it.slot_ids.len == 1)

	// Fail-closed invalid policy params.
	mut bad_share := false
	_ := build_loop_cache_layout(4, LoopKvPolicy{ kind: .share_prev, param: 0 }, layers, 4, 256,
		bpt_layer, []StateSlotSpec{}) or {
		bad_share = true
		LoopCacheLayout{}
	}
	assert bad_share
}

fn test_planner_compute_plan_and_bottleneck_loop_routed_wiring() {
	cfg := config.RuntimeConfig{
		max_batch_size: 4
		contexts:       4
		max_seq_len:    32768
		page_size:      256
		kv_codec:       'nvfp4'
		gdn_staged:     true
	}
	rep := compute_plan(cfg, 96.0, 1792.0)
	gib := f64(u64(1) << 30)
	assert rep.kv_pool_plan.total_kv_bytes > 0
	assert rep.kv_pool_plan.total_recurrent_bytes > 0
	assert math.abs(rep.kv_pool_gib - f64(rep.kv_pool_plan.total_kv_bytes) / gib) < 1e-9
	assert math.abs(rep.recurrent_gib - f64(rep.kv_pool_plan.total_recurrent_bytes) / gib) < 1e-9

	mut hw := HardwareSpec{
		arch: 'sm_120', device_index: 0, device_name: 'test_gpu'
		cc_major: 12, cc_minor: 0, sms: 188, sm_clock_khz: 2600000
		mem_bw_gbs: 1792.0, mem_bw_overridden: true
		tc_fp16_flops_per_sm_cycle: 2048.0, tc_fp8_flops_per_sm_cycle: 4096.0
		tc_fp4_flops_per_sm_cycle: 8192.0, has_fp8_tc: true, has_fp4_tc: true
		source: 'test_fixture'
	}
	recompute_peak_tflops(mut hw)
	wp := ModelWeightProfile{
		n_layers: 32, hidden_size: 4096, vocab_size: 65536, n_experts: 8, top_k: 2
		hot_exl3_bytes: 1000000000, lmhead_bytes: 100000000, active_exl3_bytes: 1000000000
	}
	an := analyze_bottlenecks(hw, wp, '', '', 'loop_routed') or { panic(err) }
	assert an.warnings.any(it.contains('loop_routed selected depth='))
	assert an.routed_loop_depth >= 1 && an.routed_loop_depth <= 4
	txt := format_bottleneck_report(an, []ReconciliationRow{})
	assert txt.contains('LoopDepth: ${an.routed_loop_depth}')
}
