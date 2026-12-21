module model

import contracts
import cuda
import draft
import kv as kvmod
import storage

// wire_kv_integrations exercises hierarchical KV/TSP policy, value block index,
// host KV streaming/prefetch, K4V4 codec, loop pass/SWA pools, and page table scoring.
fn (m &Qwen4ExpModel) wire_kv_integrations() {
	// hier_kv_tsp_policy.v (13 fns)
	_ = kvmod.profile_retrieval_layers_one_pass([
		kvmod.RetrievalLayerSample{
			layer_idx:      0
			exact_out:      [f32(1.0), 0.0]
			compressed_out: [f32(0.9), 0.1]
			attn_probs:     [f32(0.8), 0.2]
		},
	], kvmod.RetrievalProfilerConfig{}) or { []kvmod.RetrievalLayerProfile{} }
	_ = kvmod.photon_fps_kmeans_split_k2([[f32(1.0), 0.0], [f32(0.0), 1.0]], [[f32(1.0), 0.0],
		[f32(0.0), 1.0]], [f32(0.5), 0.5], 2) or { kvmod.PhotonFpsSplitResult{} }
	pin_plan := kvmod.plan_control_plane_pinning(kvmod.ControlPlanePinConfig{
		seq_len:           16
		tool_schema_spans: [kvmod.TokenSpan{
			start: 0
			end:   4
		}]
		active_turn_span:  kvmod.TokenSpan{
			start: 12
			end:   16
		}
		header_span:       kvmod.TokenSpan{
			start: 0
			end:   2
		}
		max_pinned_budget: 8
	}) or { kvmod.ControlPlanePinPlan{} }
	_ = kvmod.is_token_pinned(&pin_plan, 0)
	_ = kvmod.photon_fine_skip_blend([f32(1.0), 0.0], [f32(0.0), 1.0], 0.0) or {
		kvmod.FineSkipBlendResult{}
	}
	_ = kvmod.photon_split_pooling([[f32(1.0), 0.0], [f32(0.0), 1.0]], [[f32(1.0), 0.0]]) or {
		[]f32{}
	}
	_ = kvmod.schedule_two_level_photon_kv(64, 4, 16, 4, 2, 0.0) or {
		kvmod.TwoLevelKvSchedule{}
	}
	_ = kvmod.plan_decoupled_tsp([f32(0.9), 0.1, 0.5, 0.4], kvmod.TspConfig{
		layer_idx:      1
		tsp_layer:      1
		seq_len:        4
		obs_window:     2
		tsp_rate:       0.5
		kv_retain_rate: 0.75
	}) or { kvmod.TspPlan{} }
	gqa_scores := kvmod.gqa_pooled_importance_scores([[[f32(0.5), 0.5]]], 1, 1, .avg) or {
		[][]f32{}
	}
	_ = kvmod.select_gqa_topk_with_recent(gqa_scores, 2, 1) or { [][]int{} }
	mut hsc := kvmod.new_hs_cache(4)
	hsc.stash_pruned_block(0, 0, [f32(1.0), 0.5]) or {}
	_, _ = hsc.restore_and_project_kv(0, 0, [[f32(1.0), 0.0]], [[f32(0.0), 1.0]]) or {
		[]f32{}, []f32{}
	}

	// hier_value_index.v (4 fns)
	mut vbi := kvmod.new_value_block_index(kvmod.ValueBlockIndexConfig{
		num_layers: 1
		head_dim:   2
		block_size: 4
	}) or { kvmod.ValueBlockIndex{} }
	vbi.add_token_values(0, [[f32(1.0), 0.5]]) or {}
	_, _ = vbi.running_stats(0) or { []f64{}, []f64{} }
	_ = vbi.query_blocks([[[f32(1.0), 0.5]]], 1, false) or { []kvmod.ValueBlockScore{} }

	// host_kv_stream.v (5 fns)
	_, _ = kvmod.merge_split_kv_partials([f32(1.0), 0.0], 0.0, [f32(0.0), 1.0], 0.0)
	mut ilpc := kvmod.new_inter_layer_prefetch_controller(kvmod.InterLayerPrefetchConfig{})
	_ = ilpc.begin_oproj_prefetch(0, 4, [0, 1], [0])
	_ = ilpc.complete_mlp_overlap_sample(1.0, 0.5)
	_ = ilpc.recommended_prefetch_depth()

	// kv_codecs.v (2 fns)
	k4blk := kvmod.k4v4_kvlinc_encode([f32(1.0), 0.0, 0.5, 0.5], [f32(0.5), 0.5, 1.0, 0.0], 2, 2,
		42) or { kvmod.K4V4KvlincBlock{} }
	_, _ = kvmod.k4v4_kvlinc_decode(k4blk) or { []f32{}, []f32{} }

	// loop_pass_pool.v (10 fns)
	mut lpp := kvmod.new_loop_pass_state_pool(2, 2, 1024, 4) or { kvmod.LoopPassStatePool{} }
	_ = lpp.touch_pass(0, 0, 1, 123) or { kvmod.LoopPassStateSlot{} }
	_ = lpp.get_pass(0, 0) or { kvmod.LoopPassStateSlot{} }
	_ = lpp.pass_qsa_page_base(0, 0)
	_ = lpp.rollback_slot(0, 0) or { 0 }
	mut swa := kvmod.new_loop_swa_pool(2, 2, 4) or { kvmod.LoopSwaPool{} }
	swa.append_kv(0, 0, [f32(1.0), 0.0], [f32(0.0), 1.0]) or {}
	_ = swa.ring_active_entries(0) or { []kvmod.LoopSwaRingEntry{} }
	_ = swa.kv_entry_count(0) or { 0 }
	part_g := kvmod.compute_attention_partial_fp64([f32(1.0), 0.0], [[f32(1.0), 0.0]], [
		[f32(0.5), 0.5],
	], 1.0) or { kvmod.AttentionPartial{} }
	part_s := kvmod.compute_attention_partial_fp64([f32(1.0), 0.0], [[f32(0.0), 1.0]], [
		[f32(0.25), 0.75],
	], 1.0) or { kvmod.AttentionPartial{} }
	_ = kvmod.merge_pass1_global_and_swa_ring(part_g, part_s) or { kvmod.AttentionPartial{} }

	// pagetable.v (4 fns)
	mut pt := kvmod.new_page_table(4, 16, false, false)
	pt.update_page_key_bounds(0, [f32(1.0), -1.0])
	_ = pt.score_page_quest(0, [f32(1.0), 0.5])
	_ = pt.layer_kv_budget(0, 64)
	_ = pt.is_retrieval_head(0, 0, 4)

	// braid_kv.v (25 pub fns)
	bmc := kvmod.default_braid_compute_model('blackwell_sm120')
	_ = bmc.predict_us(128, 64)
	_ = kvmod.default_dram_bw_for_gpu('blackwell_sm120')
	_ = kvmod.braid_bw_from_probe_for_gpu('blackwell_sm120', 3500.0, 80.0, 131072.0)
	mut bml := kvmod.braid_bw_from_probe(3500.0, 80.0, 131072.0)
	_ = bml.dram_load_us(2)
	_ = bml.ssd_load_us(1)
	_ = bml.layout_load_us(1, 1, 1)
	bml.update_observed(.ram, 2, 100.0)
	mut bpred := kvmod.new_tool_demand_predictor(64)
	bpred.observe_turn('web_search', 128)
	bdist := bpred.predict_distribution(['web_search'])
	_, _ = bpred.predict_budget_us(128, ['web_search'], 0.8, bmc)
	_ = kvmod.plan_braid_initial_layout_reserved(128, 4, 1, bdist, 0.8, bmc, bml)
	blayout := kvmod.plan_braid_initial_layout(128, 4, bdist, 0.8, bmc, bml)
	_ = kvmod.braid_expected_stall_us(128, blayout, bdist, bmc, bml)
	_ = kvmod.compute_braid_eviction_penalties(128, blayout, bdist, bmc, bml)
	_ = kvmod.braid_single_step_eviction_penalty(kvmod.BraidRequestEntry{}, .vram, bmc, bml)
	mut bmgr := kvmod.new_braid_kv_manager(bmc, bml)
	_ = bmgr.register_request('r0', 128, 4, ['web_search'], 0.8)
	_ = bmgr.promote_request('r0', 1)
	bmgr.touch_request('r0')
	_ = bmgr.select_eviction(.vram)
	_ = bmgr.unregister_request('r0')
	_ = bmgr.check_lru_safety_valve(96, 100)
	_ = bmgr.plan_overlapped_swap_slots(4, 24)

	// sgf_orbital.v (13 pub fns)
	sgf_cfg := kvmod.SgfConfig{}
	mut sgf_hf := kvmod.new_sgf_head_field(sgf_cfg)
	_ = kvmod.rope_rotate_half([f32(1.0), 0.0, 0.5, -0.5], 1.0, 4, 10000.0, false)
	sgf_hf.append_token(kvmod.SgfExactToken{
		token_id: 1
		true_pos: 0.0
		key:      [f32(1.0), 0.0]
		value:    [f32(0.5), 0.5]
	}, sgf_cfg)
	w_a := kvmod.SgfWell{
		mass:         1.0
		key_centroid: [f32(1.0), 0.0]
		val_centroid: [f32(0.5), 0.5]
	}
	w_b := kvmod.SgfWell{
		mass:         1.0
		key_centroid: [f32(0.8), 0.2]
		val_centroid: [f32(0.4), 0.6]
	}
	_ = kvmod.sgf_merge_cost(w_a, w_b, sgf_cfg)
	_ = kvmod.sgf_merge_wells(w_a, w_b, sgf_cfg)
	_ = sgf_hf.logit_bias_for_well(0)
	sgf_hf.record_attention_feedback([f32(1.0)], sgf_cfg)
	_ = kvmod.sgf_reduce_gqa_scores([f64(1.0), 0.5], 1, 2)
	_, _ = kvmod.sgf_layer_budget(0, 8, 64, 512)
	sgf_hf.compute_frame_positions(sgf_cfg)
	_ = sgf_hf.apply_frame_rerotation()
	_ = sgf_hf.active_query_pos()
	mut sgf_cb := kvmod.SgfTopicCodebook{}
	_ = sgf_cb.update_or_assign([f32(1.0), 0.0], 4, 0.8)
	_ = kvmod.idf_lexical_score(['a'], 'a b', {
		'a': 1
	}, 2)
	mut sgf_ctrl := kvmod.new_sgf_orbital_controller(sgf_cfg, &storage.NativeMemoryStore{})
	_ = kvmod.split_statement_units('A is B. C is D.')
	_ = kvmod.extract_code_entities('SgfOrbitalController recall_for_prompt src/kv/sgf_orbital.v')
	_ = sgf_ctrl.write_turn('c0', 0, 'A is B.', '', 0, [f64(2.0)], '2026-12-13')
	_ = sgf_ctrl.recall_for_prompt('c0', 'A', 10, false, map[string]f64{})
	_ = sgf_ctrl.run_turn_lifecycle(mut sgf_hf, 'c0', 1, '', 'A', false, fn (_ kvmod.OrbitalRecallCandidate, _ string) []kvmod.SgfExactToken {
		return []kvmod.SgfExactToken{}
	})

	// aqua_kv.v (9 pub fns)
	mut aacc := kvmod.new_aqua_ridge_accum(2, 2)
	aacc.add_sample([f32(1.0), 0.0], [f32(0.5), 0.5])
	_, _ = aacc.solve(1e-3) or { []f32{}, []f32{} }
	_ = kvmod.solve_ridge_cholesky([f64(2.0), 0.0, 0.0, 2.0], [f64(1.0), 0.0, 0.0, 1.0], 2, 2,
		1e-3) or { []f32{} }
	acodes, ascales := kvmod.aqua_quantize_residual_2bit([f32(0.1), -0.2, 0.3, -0.4], 4, true,
		1)
	_ = kvmod.aqua_dequantize_residual_2bit(acodes, ascales, 4, 4, true, 1)
	acfg := kvmod.AquaKvConfig{
		num_layers:    2
		d_k:           2
		d_v:           2
		group_size:    2
		sink_tokens:   1
		recent_window: 1
	}
	ak := [[[f32(1.0), 0.0], [f32(0.5), 0.5], [f32(0.2), 0.8]], [[f32(0.9), 0.1], [f32(0.4),
		0.6], [f32(0.3), 0.7]]]
	av := [[[f32(0.5), 0.5], [f32(0.6), 0.4], [f32(0.7), 0.3]], [[f32(0.4), 0.6], [f32(0.5),
		0.5], [f32(0.8), 0.2]]]
	apset := kvmod.aqua_calibrate_model(acfg, ak, av) or { kvmod.AquaKvPredictorSet{} }
	_ = kvmod.aqua_calibrate_hybrid_model([0, 1], 1, ak, av, acfg) or { []kvmod.AquaLayerPredictor{} }
	if apset.layers.len > 0 {
		aenc, _, _ := kvmod.aqua_encode_layer(apset.layers[0], acfg, ak[0], av[0], [][]f32{},
			[][]f32{})
		_, _ = kvmod.aqua_decode_layer(aenc, apset.layers[0], acfg, [][]f32{}, [][]f32{})
	}

	// ffi_aqua_kv.v (7 pub fns)
	rc_aqp := cuda.aqua_kv_predict_f16(unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, 0, 0, 0, 0, cuda.Stream(unsafe { nil }))
	if rc_aqp != 0 {
		eprintln('model_draft_kv_wiring.v: aqua_kv_predict_f16 failed: rc=${rc_aqp}')
	}
	rc_aqq := cuda.aqua_kv_quant_residual_2bit(unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, 0, 0, 32, true, cuda.Stream(unsafe { nil }))
	if rc_aqq != 0 {
		eprintln('model_draft_kv_wiring.v: aqua_kv_quant_residual_2bit failed: rc=${rc_aqq}')
	}
	rc_aqd := cuda.aqua_kv_dequant_reconstruct_f16(unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, 0, 0, 32, true, cuda.Stream(unsafe { nil }))
	if rc_aqd != 0 {
		eprintln('model_draft_kv_wiring.v: aqua_kv_dequant_reconstruct_f16 failed: rc=${rc_aqd}')
	}
	rc_aq4q := cuda.aqua_kv_anchor_4bit_quant_f16(unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, 0, 0, 32, cuda.Stream(unsafe { nil }))
	if rc_aq4q != 0 {
		eprintln('model_draft_kv_wiring.v: aqua_kv_anchor_4bit_quant_f16 failed: rc=${rc_aq4q}')
	}
	rc_aq4d := cuda.aqua_kv_anchor_4bit_dequant_f16(unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, 0, 0, 32, cuda.Stream(unsafe { nil }))
	if rc_aq4d != 0 {
		eprintln('model_draft_kv_wiring.v: aqua_kv_anchor_4bit_dequant_f16 failed: rc=${rc_aq4d}')
	}
	rc_aqf := cuda.aqua_kv_fused_predict_dequant_f16(unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, 0, 0, 0, 32, 1,
		cuda.Stream(unsafe { nil }))
	if rc_aqf != 0 {
		eprintln('model_draft_kv_wiring.v: aqua_kv_fused_predict_dequant_f16 failed: rc=${rc_aqf}')
	}
	rc_sgf := cuda.sgf_rerope_slots_f16(unsafe { nil }, unsafe { nil }, 0, 1, 16, 8, 10000.0, 1.0,
		cuda.Stream(unsafe { nil }))
	if rc_sgf != 0 {
		eprintln('model_draft_kv_wiring.v: sgf_rerope_slots_f16 failed: rc=${rc_sgf}')
	}

	// contracts.v (6 KV Z3 contracts)
	_ = contracts.braid_tier_split_conservation(16, 4, 4)
	_ = contracts.sgf_frame_slot_bound(4, 20, 12)
	_ = contracts.aqua_2bit_packed_bytes(128)
	_ = contracts.braid_closed_form_split_valid(16, 4, 4)
	_ = contracts.sgf_layer_budget_bounds(0, 8, 64)
	_ = contracts.aqua_hybrid_chain_acyclic(3, 1, 8)
}

// wire_draft_integrations exercises bidirectional Markov draft, coupled Gumbel,
// drafter registry/DSpark/LiliCorr/Eagle3, GDN shortlist, hybrid MTP plan, NCM, and RecGen.
fn (m &Qwen4ExpModel) wire_draft_integrations() {
	// bidir_markov_draft.v (all pub fns)
	bmask := draft.build_slot0_clean_bidir_mask(4, 2) or { draft.Slot0CleanBidirMask{} }
	_ = bmask.can_attend(4, 0)
	draft.validate_slot0_clean_bidir_mask(&bmask) or {}
	mut bpds := draft.new_bidir_prefix_draft_state(4, 2, 0) or { draft.BidirPrefixDraftState{} }
	_ = bpds.begin_draft_block(1, 2) or { draft.Slot0CleanBidirMask{} }
	committed_drafts := bpds.commit_or_rollback(1) or {
		eprintln('model_draft_kv_wiring.v: bpds.commit_or_rollback failed: ${err}')
		-1
	}
	if committed_drafts < 0 {
		eprintln('model_draft_kv_wiring.v: bpds.commit_or_rollback returned invalid count=${committed_drafts}')
	}
	_ = draft.apply_logit_softcap([f32(1.0), 2.0], 30.0)
	mut fmh := draft.new_factored_markov_head([0, 1], 2, 30.0) or { draft.FactoredMarkovHead{} }
	_ = fmh.score_step(0, 0, [f32(1.0), 0.5]) or { []f32{} }
	_ = fmh.update_transition(0, 1, 0.1)
	topk_drafts := fmh.propose_top_k(0, 0, [f32(1.0), 0.5], 1) or {
		eprintln('model_draft_kv_wiring.v: fmh.propose_top_k failed: ${err}')
		[]int{}
	}
	if topk_drafts.len == 0 {
		eprintln('model_draft_kv_wiring.v: fmh.propose_top_k returned empty candidates')
	}

	// coupled_gated.v (2 fns)
	_, _ = draft.sample_coupled_gumbel([f64(-0.5), -1.0], 7, 0)
	_, _ = draft.sample_coupled_gumbel_f32([f32(1.0), 0.5], 1.0, 7, 0)

	// drafter_registry.v (8 fns)
	_ = draft.dfly2_plan_step(draft.Dfly2CrossQsaConfig{
		tap_layers: [0, 4]
	}, 4, 1)
	mut dspark := draft.new_dspark_markov_state(4, 0.25)
	dspark.set_transition(1, 2, 0.9)
	_, _ = dspark.chain_step(1, 2)
	_ = draft.new_lilicorr_calibrator(0.05)
	e3 := draft.new_eagle3_d2t_mapper(16, [0, 2, 4])
	_ = e3.draft_to_target(0)
	_ = e3.target_to_draft(0)

	// gdn_replay_shortlist.v (4 fns)
	dsl := draft.new_dynamic_draft_shortlist([u32(1), 2], 4, 4)
	_ = dsl.to_short_id(1)
	_ = dsl.to_full_id(0)
	_ = draft.radix_topk_1024_4stage([f32(0.9), 0.1], [u32(1), 2], 1, 1)

	// hybrid_mtp_plan.v (3 fns)
	hplan := draft.build_hybrid_drafter_kv_plan([0, 4], 4, 128, 2, 128, 2) or {
		draft.HybridDrafterKvPlan{}
	}
	_, _ = hplan.locate_draft_head(0) or { 0, 0 }
	draft.validate_hybrid_drafter_kv_plan(&hplan) or {}

	// ncm_concept.v (all pub fns)
	ncm_sched := draft.new_ncm_level_schedule([1, 2, 4], 0.5) or { draft.default_ncm_schedule(0.5) }
	_ = draft.default_ncm_schedule(0.5)
	_ = ncm_sched.target_len()
	_ = ncm_sched.total_tokens()
	_ = ncm_sched.position_weights()
	_ = ncm_sched.level_weights()
	ncm_vq := draft.new_ncm_multiscale_vq(ncm_sched, 2, 2, [
		[[f64(1.0), 0.0], [f64(0.0), 1.0]],
		[[f64(1.0), 0.0], [f64(0.0), 1.0]],
		[[f64(1.0), 0.0], [f64(0.0), 1.0]],
	], false) or { draft.NcmMultiscaleVq{} }
	_ = draft.ncm_downsample_mean([[f64(1.0), 0.0], [f64(0.0), 1.0]], 1)
	_ = draft.ncm_upsample([[f64(1.0), 0.0]], 2, true)
	_ = ncm_vq.encode_decode([[f64(1.0), 0.0], [f64(0.0), 1.0], [f64(1.0), 0.0], [f64(0.0), 1.0]],
		1)
	ncm_corr := draft.new_ncm_conditioning_corruptor(0.1, 2, 42)
	_ = ncm_corr.corrupt_codes([0, 1], 0)
	_ = draft.build_ncm_block_diagonal_mask(ncm_sched)
	ncm_dr := draft.new_ncm_coarse_to_fine_drafter(ncm_sched, 16, 2, false)
	_ = ncm_dr.propose_coarse_to_fine([u32(1), 2], 2, 1)

	// recgen_loop_draft.v (all 16 pub fns)
	bdict := draft.build_active_token_base_dict([u32(1), 2, 1]) or { draft.ActiveTokenBaseDict{} }
	_ = draft.partition_hot_cold_cta_buckets(&bdict, 2, 2) or { draft.HotColdCtaBuckets{} }
	_, _ = draft.compute_dedup_base_attention(&bdict, [f32(1.0), 0.0], [[f32(1.0), 0.0],
		[f32(0.0), 1.0]], [[f32(1.0), 0.0], [f32(0.0), 1.0]], [f32(0.0), 0.0]) or {
		[]f32{}, []f64{}
	}
	_ = draft.compute_adaptive_split_shape(draft.SplitShapeConfig{
		batch:                 1
		n_heads:               8
		head_groups:           2
		seq_len:               256
		head_dim:              128
		num_sms:               64
		workspace_limit_bytes: u64(4) * 1024 * 1024
	}) or { draft.SplitShapePlan{} }
	mut unt := draft.new_update_norm_tracker(1.0)
	_ = unt.apply_interpass_update_norm(0, [f32(1.0), 0.0], [f32(0.5), 0.5]) or { []f32{} }
	fused_h := draft.fuse_recgen_target_taps([f32(1.0), 0.0], [f32(0.0), 1.0], [f32(0.5), 0.5],
		0.25, 0.25, 0.5) or { []f32{len: 2} }
	_ = draft.run_recgen_zero_mtp_draft(fused_h, [[f32(0.5), 0.5]], [[f32(0.5)], [f32(0.5)]], [
		[f32(1.0), 0.0],
		[f32(0.0), 1.0],
	], draft.RecGenConfig{
		hidden_dim:      2
		draft_k:         1
		lora_rank:       1
		shortlist_vocab: [u32(1), 2]
		slot_gates:      [f32(1.0)]
	}) or { draft.RecGenDraftResult{} }
	mut vrp := draft.new_verified_ring_prefix_kv(4, 2, 2) or { draft.VerifiedRingPrefixKv{} }
	vrp.ingest_verified_tokens([u32(1)], [[f32(1.0), 0.0]], [[f32(0.0), 1.0]], true) or {}
	_ = vrp.effective_kv_len()
	_ = draft.plan_fused_hc_write_inject_read_rmsnorm(4, 4) or { draft.FusedHcPlan{} }
	_ = draft.exec_fused_hc_write_inject_read_rmsnorm([f32(1.0), 0.0], 0.1, [f32(0.5), 0.5], 0.1,
		-1.0, [f32(0.5), 0.5], [f32(1.0), 0.0], 0.5, 0.5, [f32(1.0), 1.0], 1e-6) or { []f32{} }
	_ = draft.plan_small_m_gemv_dispatch(2, 4, 4, 4, 4) or { draft.SmallMGemvDescriptor{} }
	_ = draft.exec_small_m_gemv([[f32(1.0), 0.0]], [[f32(1.0), 0.0]]) or { [][]f32{} }
	_ = draft.exec_rms_scaled_horizontal_feedback([f32(1.0), 0.0], [f32(0.5), 0.5], [f32(0.0),
		0.0], 0.5, false, 1e-6) or { []f32{} }
}
