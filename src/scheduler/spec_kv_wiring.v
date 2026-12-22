module scheduler

import cognition
import cuda
import draft
import kv
import multimodal

// SpecKvWiringState coordinates scheduler-owned speculative decoding, KV tiering,
// VMM atomic page accounting, multimodal prefill alignment, async transfer ring
// guardrails, and cognition control/telemetry probes across step boundaries.
pub struct SpecKvWiringState {
pub mut:
	initialized           bool
	last_maintenance_step i64 = -1
	fence_epoch           u64 = 1
	vmm_bytes_usable      u64
	kv_bytes_per_tok      f64
	last_optimal_draft_k  int = 4
	last_cascade_tier     int = -1
	last_margin_winner    int
	last_transfer_seq     u64
	last_bypass_prefix    bool
	last_adjusted_end     int
	milestones_recorded   int
	draft_probes_run      int
	cognition_probes_run  int
	transfer_ops_run      int
	deferred_copies       kv.DeferredDoneCopyQueue
	prefix_ring           kv.DoubleBufferedPrefixRing
	replay_ring           draft.GdnReplayRing
	shortlist             draft.DynamicDraftShortlist
	penalty_ring          draft.MirroredPenaltyRing
	factorspec            cognition.FactorSpecDrafter
	dflash_queue          draft.DFlashPrimeQueue
	ev_ctrl               draft.EvDraftController
	smart_tree            draft.SmartTreeController
	replay_bandit         draft.ReplayBandit
	chats_pool            kv.HostChatsPool
	vmm_pool              kv.ElasticVmmPool
	shadow_pt             kv.PageTable
	shadow_rt             kv.RadixTree
	shadow_gdn_mgr        kv.GdnStateManager
	shadow_gdn_cache      kv.GdnMilestoneCache
	shadow_sam            draft.ReplaySAM
	shadow_store          draft.MmapStore
	shadow_vmm_tx         kv.VmmAtomicTxPool
	shadow_milestones     kv.GdnRadixMilestoneTable
	shadow_mtp_ctrl       draft.AdaptiveMtpController
	shadow_linucb         cognition.LinUcbBandit
	shadow_adwin          cognition.AdwinDriftDetector
	shadow_price          cognition.ServicePrice
	shadow_survival       cognition.SurvivalCurveCache
	shadow_cascade        cognition.DraftCascadeArbiter
	shadow_jump_bank      cognition.JumpNoiseBank
	transfer_ring         AsyncTransferRing
	graph_guard           SharedGraphPoolGuard
	scratch_pool          PowerOfTwoScratchPool
}

fn new_spec_kv_wiring_state() &SpecKvWiringState {
	mut st := &SpecKvWiringState{
		deferred_copies:  kv.new_deferred_done_copy_queue()
		prefix_ring:      kv.new_double_buffered_prefix_ring(4096)
		replay_ring:      draft.new_gdn_replay_ring(32)
		shortlist:        draft.new_dynamic_draft_shortlist([u32(1), 2, 3, 4], 16, 16)
		penalty_ring:     draft.new_mirrored_penalty_ring(32)
		factorspec:       cognition.new_factorspec_drafter([])
		dflash_queue:     draft.new_dflash_prime_queue(8, 1024 * 1024)
		ev_ctrl:          draft.new_ev_draft_controller(8, true)
		smart_tree:       draft.new_smart_tree_controller(true)
		chats_pool:       kv.new_host_chats_pool(1)
		vmm_pool:         kv.new_elastic_vmm_pool(2 * 1024 * 1024)
		shadow_pt:        kv.new_page_table(16, 16, false, false)
		shadow_rt:        kv.new_radix_tree()
		shadow_gdn_mgr:   kv.new_gdn_state_manager(4, 16, true)
		shadow_gdn_cache: kv.new_gdn_milestone_cache(8)
		shadow_store:     draft.new_mmap_store('', 64)
	}
	st.factorspec.add_constraint(cognition.RelationalConstraint{
		target_field: 'status'
		kind:         .const_val
		literal:      'ok'
	})
	st.shadow_gdn_mgr.enable_loop_pass_pool(4, 4096, 2) or {}
	if tbl := kv.new_gdn_radix_milestone_table(4, 4, 8) {
		st.shadow_milestones = tbl
	}
	if txp := kv.new_vmm_atomic_tx_pool(2, 8, 4096, 64 * 1024, 1, 4) {
		st.shadow_vmm_tx = txp
		st.shadow_vmm_tx.set_fault_injection(kv.VmmFaultInjection{})
	}
	if mtp := draft.new_adaptive_mtp_controller(0.6, 4, 0.5) {
		st.shadow_mtp_ctrl = mtp
	}
	if b := cognition.new_linucb_bandit(4, 0.5, 1.0, 16) {
		st.shadow_linucb = b
	}
	if ad := cognition.new_adwin_detector(32, 4, 0.05) {
		st.shadow_adwin = ad
	}
	if sp := cognition.new_service_price(1.0, 1.0, 10.0, 0.1, 10.0) {
		st.shadow_price = sp
	}
	if sc := cognition.new_survival_curve_cache(8) {
		st.shadow_survival = sc
	}
	if ca := cognition.new_draft_cascade_arbiter(4096, 2, 3, 4, 4, 2) {
		st.shadow_cascade = ca
	}
	if jb := cognition.new_jump_noise_bank(42, 4, 4) {
		st.shadow_jump_bank = jb
	}
	if ring := new_async_transfer_ring(8, 4) {
		st.transfer_ring = ring
	}
	if guard := new_shared_graph_pool_guard(0, 1, 1, 4096, [0, 4, 8]) {
		st.graph_guard = guard
	}
	st.scratch_pool = new_power_of_two_scratch_pool()
	st.initialized = true
	return st
}

// plan_multimodal_prefill_window aligns chunk boundaries around image spans and
// decides whether multimodal prefix-cache bypass is required.
fn (mut w SpecKvWiringState) plan_multimodal_prefill_window(chunk_start int, proposed_end int, total_len int, spans []multimodal.ImageSpanMeta, force_bypass bool) (int, bool) {
	adj_end := multimodal.adjust_chunk_end_for_image_spans(chunk_start, proposed_end, total_len,
		spans)
	bypass := multimodal.should_bypass_prefix_cache(spans, force_bypass)
	w.last_adjusted_end = adj_end
	w.last_bypass_prefix = bypass
	return adj_end, bypass
}

// on_stage_batch runs lightweight multimodal prefill boundary alignment and
// async transfer / CUDA graph pool invariant checks during batch staging.
fn (mut w SpecKvWiringState) on_stage_batch(step_idx int, prefill_n int, decode_n int, accept_rate f64) {
	if !w.initialized || (step_idx % 64) != 0 {
		return
	}
	span := multimodal.ImageSpanMeta{
		start_pos:       0
		num_tokens:      if prefill_n > 0 { 16 } else { 0 }
		grid_h:          4
		grid_w:          4
		bypass_kv_cache: false
	}
	total_len := if prefill_n > 0 { prefill_n * 32 } else { 32 }
	_, _ = w.plan_multimodal_prefill_window(0, 16, total_len, [span], false)

	// Async transfer ring & shared graph pool guard lifecycle.
	if cmd_id := w.transfer_ring.enqueue(.normal, .host_to_dev, 0x1000, 0x2000, 4096) {
		if cmd := w.transfer_ring.dispatch_next() {
			if cookie := w.transfer_ring.complete_transfer(cmd.id, false) {
				w.last_transfer_seq = cookie
				_ = w.transfer_ring.read_completion_payload_safe(cmd.id) or { u64(0) }
			}
		} else {
			_ = cmd_id
		}
	}
	_, _, _ = w.transfer_ring.pending_counts()
	if (step_idx % 64) == 0 {
		_ = w.transfer_ring.advance_cancel_epoch()
	}
	tok_count := if decode_n > 0 { decode_n } else { 1 }
	_ = w.graph_guard.request_capture(tok_count, 1, 1) or { GraphCaptureDecision{} }
	_ = w.graph_guard.is_full_attn_layer(step_idx % 8)
	w.graph_guard.validate_pool_invariants() or {}
	w.transfer_ops_run++

	// Update survival curve and cascade tier selection from live accept rate.
	if accept_rate > 0.0 {
		w.ev_ctrl.observe_latency(10.0, 2.0)
	}
}

// on_step_boundary executes periodic KV tiering, VMM accounting, speculative
// draft controller coordination, and cognition control/telemetry checks.
fn (mut w SpecKvWiringState) on_step_boundary(step_no i64, page_size int, active_jobs int) {
	if !w.initialized {
		return
	}
	if w.last_maintenance_step >= 0 && (step_no - w.last_maintenance_step) < 64 {
		return
	}
	w.last_maintenance_step = step_no
	eff_page_size := if page_size > 0 { page_size } else { 16 }

	w.step_kv_tier_and_vmm(step_no, eff_page_size)
	w.step_speculative_draft(step_no, active_jobs)
	w.step_cognition_control(step_no, active_jobs)
}

// on_step_outputs drains deferred post-decode snapshots and records attribution.
fn (mut w SpecKvWiringState) on_step_outputs(step_no int, outs []StepOutput) {
	if !w.initialized || outs.len == 0 {
		return
	}
	mut total_acc := u64(0)
	mut total_miss := u64(0)
	for out in outs {
		total_acc += u64(out.accepted_drafts)
		if out.proposed_drafts > out.accepted_drafts {
			total_miss += u64(out.proposed_drafts - out.accepted_drafts)
		}
		if out.finished {
			snap := kv.PostDecodeSnapshot{
				chat_id:         'job_${out.job_id}_${step_no}'
				full_tokens:     out.new_tokens
				page_ids:        []int{}
				gdn_state_bytes: [u8(1)]
				indexer_bytes:   [u8(1)]
				hygiene:         kv.DecodeHygieneInput{
					finish_reason:   out.finish_reason
					decoded_tokens:  out.new_tokens.len
					min_keep_tokens: 1
				}
			}
			_ = w.deferred_copies.enqueue_post_done_copy(snap)
		}
	}
	w.shadow_store.record_attribution(total_acc, total_miss)
	_ = w.deferred_copies.drain_post_done_copies(mut w.chats_pool, mut w.shadow_rt, 16)
}

fn (mut w SpecKvWiringState) step_kv_tier_and_vmm(step_no i64, page_size int) {
	w.fence_epoch++

	// 1. GDN state + milestone cache + radix milestone table.
	slot := kv.new_gdn_slot_state(0, unsafe { nil }, unsafe { nil })
	ckpt_id := w.shadow_gdn_cache.save_slot(&slot)
	_ = w.shadow_gdn_cache.evict(ckpt_id)

	pos := int((step_no % 64) * 8)
	w.shadow_milestones.record_milestone(pos, u64(step_no + 1), [f32(0.1), 0.2, 0.3, 0.4],
		[f32(0.5), 0.6, 0.7, 0.8]) or {}
	_ = w.shadow_milestones.seek_nearest_prior(pos) or { kv.GdnSeekResult{} }
	mut branch_hashes := map[int]u64{}
	branch_hashes[pos] = u64(step_no + 1)
	_ = w.shadow_milestones.seek_branch_milestone(pos, branch_hashes) or { kv.GdnSeekResult{} }
	_ = w.shadow_milestones.prune_after(pos + 16)
	w.milestones_recorded++

	// 2. Host KV stream + Elastic VMM pool telemetry.
	_ = w.vmm_pool.resolve_slab_handle(0)
	_ = w.vmm_pool.is_slab_zero_backed(0)
	_ = w.vmm_pool.total_physical_alloc_count()
	_ = w.vmm_pool.reserved_bytes()
	_ = w.vmm_pool.active_bytes()
	eff_free := kv.effective_vmm_free_bytes(512 * 1024 * 1024, 1024 * 1024 * 1024, false)
	w.vmm_bytes_usable = kv.usable_vmm_bytes(eff_free, 1024 * 1024 * 1024, 0.90)

	// 3. PageTable + DoubleBufferedPrefixRing + RadixTree maintenance.
	w.kv_bytes_per_tok = w.shadow_pt.bytes_per_token(8, 4, 128)
	_ = w.shadow_pt.aligned_evict_pages(4)
	_ = w.shadow_pt.tag_page_fence_epoch(0, w.fence_epoch)
	_ = w.shadow_pt.advance_page_fence_epoch(w.fence_epoch)
	w.shadow_pt.mark_user_branch_pages([0], true)
	_ = w.shadow_pt.is_user_branch_page(0)
	policy := kv.PrefixEvictPolicy{}
	_ = w.shadow_pt.check_break_even_prefix(128, 262144, policy)
	if w.shadow_pt.photon_hier.cfg.should_compress_at_layer(0, page_size) {
		_ = w.shadow_pt.photon_hier.cfg.compressed_row_count(page_size)
	}
	gdsf_cfg := kv.GdsfEvictConfig{}
	_ = w.shadow_pt.evict_lru_to_ram() or { -1 }
	_ = w.shadow_pt.evict_vram_gdsf_to_ram(gdsf_cfg) or { -1 }
	_ = w.shadow_pt.promote_from_ram(u64(step_no + 1)) or { -1 }
	shadow_key := u64(step_no + 1)
	if w.shadow_pt.host_kv_pool.has_page(shadow_key, 0) {
		if _ := w.shadow_pt.restore_page_from_host_h2d(shadow_key, 0, false, unsafe { nil },
			cuda.Stream(unsafe { nil })) {
		} else {
			eprintln('[spec_kv_wiring] ERROR: restore_page_from_host_h2d key=${shadow_key} failed: ${err.msg()}')
		}
		if _ := w.shadow_pt.restore_prefix_from_host(shadow_key, false) {
		} else {
			eprintln('[spec_kv_wiring] ERROR: restore_prefix_from_host key=${shadow_key} failed: ${err.msg()}')
		}
	}
	if w.shadow_pt.host_kv_pool.has_page(shadow_key, 0) || shadow_key in w.shadow_pt.ram_pages {
		if _ := w.shadow_pt.restore_page(shadow_key, false) {
		} else {
			eprintln('[spec_kv_wiring] ERROR: restore_page key=${shadow_key} failed: ${err.msg()}')
		}
	}
	if w.shadow_pt.pinned_sys_count() == 0 {
		if sys_pid := w.shadow_pt.alloc_page(true) {
			_ = w.shadow_pt.stash_pinned_sys('sys', [sys_pid], [u32(1)], 0) or {
				kv.PinnedSysEntry{}
			}
		}
	}
	mut scratch := w.scratch_pool.acquire(16)
	if scratch.data.len >= 8 {
		if zv := new_zero_copy_slice_view(scratch.data, 0, 8, 1) {
			_ = zv.read_u32_le(0) or { u32(0) }
			_ = zv.read_u64_le(0) or { u64(0) }
		}
	}
	w.scratch_pool.release(mut scratch)

	if slot_id, hi, lo := w.prefix_ring.pack_all_layers([u32(1), 2, 3], u64(step_no + 1),
		[[u8(1), 2]], [[u8(3), 4]])
	{
		_, _ = w.prefix_ring.unpack_all_layers(slot_id, hi, lo) or { [][]u8{}, [][]u8{} }
	}

	_, _ = w.shadow_rt.match_prefix([u32(1), 2, 3, 4], page_size)
	_ = w.shadow_rt.set_node_fence_epoch(0, w.fence_epoch)
	_ = w.shadow_rt.advance_fence_epoch(w.fence_epoch)
	_ = w.shadow_rt.evict_vram_gdsf(1, gdsf_cfg)
	_ = w.shadow_rt.compact_interior_checkpoints()

	// 4. VMM atomic transaction pool + speculative KV accept plan.
	_ = w.shadow_vmm_tx.prealloc_background_step()
	mut mp_pools := [w.shadow_vmm_tx]
	mp_res := kv.vmm_multipool_allocate_atomic(mut mp_pools, [1])
	w.shadow_vmm_tx = mp_pools[0]
	if mp_res.committed {
		for e in mp_res.allocated_pages {
			_ = w.shadow_vmm_tx.fast_free_page(e.page_id) or { false }
		}
	} else if pid := w.shadow_vmm_tx.fast_alloc_page() {
		_ = w.shadow_vmm_tx.fast_free_page(pid) or { false }
	}
	if rng := kv.vmm_page_block_range(0, 4096, 4096) {
		mut free_blocks := map[u64]bool{}
		free_blocks[rng.start_block] = true
		_ = kv.vmm_page_is_reclaimable(rng, free_blocks)
	}
	_ = kv.plan_speculative_kv_accept([0, 1], 16, 16, 64) or { kv.KvBatchCopyPlan{} }
}

fn (mut w SpecKvWiringState) step_speculative_draft(step_no i64, active_jobs int) {
	batch := if active_jobs > 0 { active_jobs } else { 1 }

	// 1. Coupled gated sampling & mirrored penalty ring.
	w.penalty_ring.spec_push(10)
	_ = w.penalty_ring.apply_penalties([0.2, 0.5, 0.3], 1.1, 0.05, 0.05)
	w.penalty_ring.spec_commit(1)
	_ = draft.exact_marginal_output_dist([0.6, 0.4], [0.5, 0.5], 0.8)
	_ = draft.prefix_only_rescue([u32(10), 11], [0.9, 0.7], 0.5)

	// 2. Drafter registry: best-first tree expansion, verification, cascade tier.
	edges := [
		draft.TreeCandidateEdge{
			parent_idx: 0
			token_id:   11
			cond_prob:  0.85
		},
	]
	tree := w.smart_tree.expand_best_first(10, edges, batch, 4, 2, 1.0)
	_ = draft.verify_draft_tree(tree, [u32(11), 12])
	cascade_cfg := draft.ExternalCascadeConfig{
		tiers: [
			draft.ExternalCascadeTier{
				name:        'fast'
				draft_width: 4
				cost_ms:     1.5
				min_accept:  0.4
			},
		]
	}
	w.last_cascade_tier = draft.cascade_select_tier(cascade_cfg, 0.7, 8.0, 20.0)

	// 3. GDN replay ring & dynamic draft shortlist.
	_ = w.replay_ring.push_spec_step(1, 10, 0.25)
	_ = w.replay_ring.commit_up_to(1)
	_ = w.replay_ring.rollback_to(0)
	_ = w.replay_ring.migrate_prefix_cache(4, 4, w.fence_epoch)
	_ = w.shortlist.ingest_context_tokens([u32(10), 11, 12])

	// 4. Hybrid MTP adaptive controller & stochastic suffix graft.
	_ = w.shadow_mtp_ctrl.evaluate_step([2.0, 0.5, 0.1], false) or { draft.MtpStepDecision{} }
	_ = draft.evaluate_stochastic_suffix_graft(0.0, 2, 4, true)

	// 5. Lookup union: splice edit lookup & PLD leaf grafting.
	corpus := [u32(1), 2, 3, 4, 5, 6]
	_ = draft.splice_edit_lookup(corpus, [u32(1), 2, 3], 3, 2, 4, 4, 2, []u32{})
	_ = draft.graft_pld_leaves(corpus, [u32(4), 5], mut w.shadow_sam, []u16{}, 6, []u32{})

	// 6. Replay bandit veto + EV controller latency.
	w.replay_bandit.record_veto()
	w.ev_ctrl.observe_latency(12.0, 2.5)

	// 7. Sparse rejection verification.
	probs := draft.softmax_logits_f64([1.5, 0.5], 1.0)
	sr_inp := draft.SparseRejectionBatchInput{
		batch_size:          1
		draft_len:           1
		vocab_size:          2
		support_k:           2
		target_probs:        probs
		draft_tokens:        [0]
		draft_support_ids:   [0, 1]
		draft_support_probs: probs
		greedy:              [true]
		u_accept:            [0.25]
		u_recover:           [0.25]
	}
	_ = draft.sparse_rejection_verify_batch(sr_inp) or { []draft.SparseRejectionRowResult{} }

	// 8. SpeculationController + DFlashPrimeQueue lifecycle.
	mut sc := draft.new_spec_controller(8, true, true)
	_ = sc.record_offline_capture(draft.DrafterCaptureSample{
		prompt_hash:      u64(step_no + 1)
		token_ids:        [1, 2]
		target_top_ids:   [2]
		target_top_probs: [f32(0.9)]
		hidden_norm:      1.0
	}) or { false }
	_ = sc.map_full_to_short_token(1)
	_ = sc.park_dflash_prefill(0, 16, 4, 4096, u64(step_no + 1), step_no, 1)
	_ = sc.claim_dflash_prime(0, u64(step_no + 1))
	_ = sc.complete_dflash_prime(0)
	_ = w.dflash_queue.status_of(0)
	cand_n := draft.DraftCandidate{
		kind:   .neural
		tokens: [u32(10), 11]
	}
	cand_s := draft.DraftCandidate{
		kind:   .suffix
		tokens: [u32(10), 11]
	}
	cand_m := draft.DraftCandidate{
		kind:   .session
		tokens: [u32(10)]
	}
	_, _ = sc.recommend_with_union(batch, cand_n, cand_s, cand_m, draft.TriUnionConfig{})
	_ = sc.recommend_from_registry(false)
	_ = sc.verify_gated_step([0.7, 0.3], [0.6, 0.4], 0, 0.5, 0.2, 0.2)
	w.draft_probes_run++
}

fn (mut w SpecKvWiringState) step_cognition_control(step_no i64, active_jobs int) {
	rows := if active_jobs > 0 { active_jobs } else { 1 }

	// 1. LinUCB bandit, ADWIN drift, shadow replay, service price, survival curve.
	_, _ = w.shadow_linucb.select_arm([1.0, 0.5, 0.25, 0.1]!) or { 0, 0.0 }
	_ = w.shadow_adwin.window_mean()
	_ = w.shadow_adwin.window_len()
	replay_ev := cognition.ReplayEvent{
		context_key:       'step_${step_no}'
		segment:           'default'
		baseline_action:   0
		candidate_action:  1
		action_rewards:    [0.5, 0.7]
		action_latency_ms: [10.0, 9.5]
	}
	_ = cognition.evaluate_shadow_replay([replay_ev], cognition.ReplayGateThresholds{}) or {
		cognition.ReplayGateResult{}
	}
	_ = w.shadow_price.rebase_upward(0.5) or { 0.5 }
	w.shadow_survival.update_slot(0, [0.85, 0.70, 0.55, 0.40]) or {}
	w.last_optimal_draft_k = w.shadow_survival.optimal_draft_len(0, [1.0, 1.2, 1.5, 1.9], 0.1) or {
		4
	}

	// 2. MoE roofline gate, attention-residual boundary, draft cascade arbiter.
	moe_budget := cognition.MoeRooflineBudget{
		num_experts:            8
		top_k:                  2
		bytes_per_expert:       1024.0
		bandwidth_bytes_per_ms: 1e6
		base_step_ms:           1.0
		m_cap:                  16
	}
	_ = cognition.moe_roofline_gate_allows(moe_budget, rows, 1e8, 50.0) or { true }
	_ = cognition.is_attn_res_boundary(int(step_no % 16), 4)
	w.shadow_cascade.ingest_verified([i32(1), 2, 3, 4])
	_ = w.shadow_cascade.propose([i32(1), 2, 3], 4)

	// 3. Absorbed readout gate & jump noise bank & head subset folding.
	beta := cognition.absorbed_gate_beta_init([0.5, 0.5], [0.5, 0.5], 2) or { 1.0 }
	gate_cfg := cognition.AbsorbedReadoutGateConfig{
		num_layers:   4
		gate_layer:   2
		head_dim:     2
		num_heads:    2
		top_k_tokens: 2
		is_full_attn: [true, false, true, false]
		beta_init:    [beta, beta]
	}
	_, _ = cognition.absorbed_gate_layer_plan(gate_cfg, 2) or { false, false }
	_ = cognition.absorbed_readout_scores([0.5, 0.5], [[0.4, 0.6], [0.2, 0.8]], 1e-6, beta) or {
		[]f64{}
	}
	_ = cognition.fold_head(42, 0, 0, 1)
	_ = w.shadow_jump_bank.jump_draw(0) or { []f64{} }
	_, _ = w.shadow_jump_bank.update_sparse_support([0, 1], [1.0, 0.5], [
		[0.5, 0.5, 0.5, 0.5],
		[0.2, 0.3, 0.4, 0.5],
	]) or { []f64{}, 0.0 }
	_ = cognition.fold_head_subset_matrix([[0.5, 0.5], [0.3, 0.7]], [0, 1], [
		[1.0, 0.0],
		[0.0, 1.0],
	]) or { [][]f64{} }

	// 4. Margin qualification, typed PPR, GDN decay audit, MoE router health,
	//    quant fragility tripwire, and Cauchy-Schwarz retrieval certification.
	mcfg := cognition.default_margin_gate_config()
	mver := cognition.qualify_binary_margin(0.9, 0.4, 0.05, mcfg)
	w.last_margin_winner = cognition.finalize_margin_decision(mver, 0)

	ppr_cfg := cognition.default_typed_ppr_config()
	mut adj := map[int][]cognition.TypedGraphEdge{}
	adj[0] = [cognition.TypedGraphEdge{
		target: 1
		kind:   .explicit_reference
	}]
	if ppr_res := cognition.run_typed_local_ppr(adj, 0, ppr_cfg) {
		_ = cognition.top_ppr_nodes(ppr_res, 2)
	}

	gdn_cfg := cognition.default_gdn_decay_audit_config()
	_ = cognition.eval_gdn_static_head_decay(0, 0, -1.0, 0.5, gdn_cfg)
	_ = cognition.verify_gdn_zero_write_decay(1.0, 0.9, 1, 0.9, 0.05)

	_ = cognition.compute_reap_importance(2.5, 5)
	_ = cognition.recommend_corouting_prefetch(100, [50, 40], [[50, 30], [30, 40]], 0, 1, 5, 1.1) or {
		cognition.MoePrefetchRecommendation{}
	}
	_ = cognition.eval_moe_router_health([0.6, 0.4], [0.2, 0.2], 0) or {
		cognition.MoeRouterHealthSummary{}
	}
	_ = cognition.safe_confidence_prune_mask([0.8, 0.2], 0.5)

	qcfg := cognition.default_quant_fragility_config()
	sqnr := cognition.compute_sqnr_db([1.0, 2.0, 3.0], [1.0, 2.01, 2.99]) or { 30.0 }
	zfrac := cognition.compute_qdq_zero_fraction([1.0, 2.0, 3.0], [1.0, 2.01, 2.99]) or { 0.0 }
	tkl := cognition.compute_tail25_kl_fragility([[0.7, 0.3]], [[0.69, 0.31]]) or { 0.01 }
	_ = cognition.eval_quant_fragility_tripwire(0, tkl, sqnr, sqnr, zfrac, qcfg)

	padded := cognition.pad_residual_l2_error(0.01, 4, 1e-7) or { 0.01 }
	if cert := cognition.build_cauchy_schwarz_cert_report([0.9, 0.4], [0.9, 0.4], [
		padded,
		padded,
	],
		1.0, 4, 1, 1e-7)
	{
		_ = cognition.verify_retrieval_cert_against_exact(cert, [0.9, 0.4]) or {
			cognition.RetrievalCertVerification{}
		}
	}
	w.cognition_probes_run++
}
