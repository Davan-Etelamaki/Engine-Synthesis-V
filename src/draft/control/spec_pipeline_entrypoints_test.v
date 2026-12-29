// Behavioral unit tests for draft pipeline entrypoints across drafter_registry.v,
// spec_controller.v, and spec_pipeline.v. Covers registry dispatch, DFlash prime
// lifecycle and status, candidate policy selection, telemetry recording, bidirectional
// Markov drafting, GDN shortlist stepping, hybrid MTP planning, NCM drafting, RecGen
// drafting, coupled verification, lookup session splicing, and sparse rejection.
module control

import draft.methods
import draft.replay
import draft.store
import math

fn test_dispatch_registered_drafter_fields() {
	mut reg := new_drafter_registry()
	reg.register(DrafterProfile{
		kind:          .dfly2_cross_qsa
		name:          'dfly2'
		static_graph:  true
		supports_tree: true
		max_width:     8
		cost_ms:       0.2
		enabled:       true
		accept_ema:    0.8
	})
	tc := replay.new_smart_tree_controller(true)
	res := reg.dispatch_registered_drafter(&tc, 10.0, true, &DrafterDispatchConfig{
		dfly2_cfg:           Dfly2CrossQsaConfig{
			tap_layers:    [2, 4]
			graph_buckets: [2, 4, 8]
			zero_kv:       true
		}
		requested_width:     3
		batch_size:          1
		markov_max_steps:    4
		markov_min_conf:     f32(0.1)
		markov_from_tok:     u32(1)
		markov_to_tok:       u32(2)
		markov_prob:         f32(0.9)
		tree_root_tok:       u32(1)
		tree_edges:          [
			replay.TreeCandidateEdge{
				parent_idx:     0
				token_id:       u32(5)
				cond_prob:      f32(0.95)
				is_code_bridge: true
			},
		]
		tree_max_nodes:      4
		tree_max_depth:      2
		code_bridge_boost:   f32(0.05)
		target_next_at_node: [u32(5), u32(9)]
		lilicorr_lr:         0.1
		lilicorr_margin:     1.0
		eagle3_target_vocab: 100
		eagle3_d2t_offsets:  [10, 20]
		eagle3_draft_id:     1
		eagle3_target_id:    u32(21)
		cascade_cfg:         ExternalCascadeConfig{
			tiers: [
				ExternalCascadeTier{
					name:        'fast'
					draft_width: 4
					cost_ms:     0.5
					min_accept:  0.5
				},
			]
		}
		expected_accept:     0.75
		base_verify_ms:      2.0
		latency_budget_ms:   10.0
	})
	sel := res.selected_profile or {
		assert false, 'expected selected profile'
		return
	}
	assert sel.name == 'dfly2'
	assert res.dfly2_plan.valid
	assert res.dfly2_plan.bucket_width == 4
	assert res.dfly2_plan.kv_bytes == 0
	assert res.markov_tokens == [u32(2)]
	assert math.abs(f64(res.markov_confs[0]) - 0.9) < 1e-5
	assert res.tree_verify.accepted_len == 1
	assert res.tree_verify.accepted_tokens == [u32(5)]
	assert res.tree_verify.bonus_token == u32(9)
	assert math.abs(res.lilicorr_prob - 0.75) < 1e-9
	assert (res.mapped_target_id or { u32(0) }) == u32(21)
	assert res.mapped_draft_id == 1
	assert res.cascade_tier == 0
}

fn dfp_accept_consumer(_ DFlashPrimeEntry) ! {
	return
}

fn test_step_dflash_prime_lifecycle_and_status() {
	mut sc := new_spec_controller(8, true, true)
	sc.set_dflash_prime_consumer(dfp_accept_consumer)
	assert prime_queue_status(&sc.dflash_prime_queue, 7) == .idle

	// Invalid host_bytes == 0 fails closed at park stage.
	entry_bad, st_bad, ok_bad := sc.step_dflash_prime_lifecycle(7, 16, 2, u64(0), u64(0x1234), 100, 1)
	assert entry_bad == none
	assert st_bad == .idle
	assert !ok_bad

	// Valid entry advances park -> claim -> complete -> primed.
	entry_ok, st_ok, ok := sc.step_dflash_prime_lifecycle(7, 16, 2, u64(1024), u64(0x1234), 100, 1)
	assert ok
	assert st_ok == .primed
	e := entry_ok or {
		assert false, 'expected claimed entry'
		return
	}
	assert e.slot_id == 7
	assert e.context_hash == u64(0x1234)
	assert sc.dflash_prime_queue.primes_done == u64(1)
	assert sc.dflash_prime_queue.parked_bytes == u64(0)
}

fn test_select_candidate_policy_and_capture() {
	mut sc := new_spec_controller(8, true, true)
	sc.mtp_vocab_map = MtpVocabPruneMap{
		full_to_short: {
			42: 3
		}
	}
	sel := sc.select_candidate_policy(1, replay.DraftCandidate{
		kind:       .neural
		tokens:     [u32(10), 11]
		confidence: 0.9
	}, replay.DraftCandidate{
		kind:       .suffix
		tokens:     [u32(10), 11, 12, 13, 14]
		confidence: 0.95
		matched:    5
	}, replay.DraftCandidate{
		kind:       .session
		tokens:     []u32{}
		confidence: 0.0
	}, replay.TriUnionConfig{
		max_width:        8
		bypass_threshold: 4
		min_confidence:   0.25
	}, false, 42, DrafterCaptureSample{
		prompt_hash:      u64(999)
		token_ids:        [10, 11]
		target_top_ids:   [10]
		target_top_probs: [f32(0.9)]
		hidden_norm:      f32(1.0)
	}, [f64(0.8), 0.2], [f64(0.5), 0.5], 0, 0.2, 0.1, 0.1) or {
		assert false, 'select_candidate_policy failed: ${err}'
		return
	}
	assert sel.merged.bypass_gpu_drafter
	assert sel.decision.policy == .lookup
	assert sel.mapped_short_id == 3
	assert sel.capture_recorded
	assert sel.profile != none
	assert sel.gated_verify.accepted
}

fn test_record_draft_telemetry() {
	mut bandit := replay.new_replay_bandit(8)
	mut ev := replay.new_ev_draft_controller(8, true)
	mut mmap_store := store.new_mmap_store('', 1024)
	defer { mmap_store.close() }
	record_draft_telemetry(mut bandit, mut ev, mut mmap_store, true, 10.0, 2.0, u64(5), u64(2))
	assert ev.target_step_ms > 0.0
	assert ev.draft_step_ms > 0.0
	assert mmap_store.gs_chain_tokens == u64(5)
	assert mmap_store.gs_misses == u64(2)
}

fn test_run_bidir_markov_draft_step() {
	res := run_bidir_markov_draft_step(&BidirMarkovStepConfig{
		prefix_len:      4
		max_draft_k:     4
		mask_token_id:   99
		anchor_token_id: 1
		block_k:         2
		accepted_count:  1
		shortlist_ids:   [1, 2, 3, 4]
		markov_rank:     2
		softcap:         10.0
		prev_token_id:   1
		next_token_id:   3
		update_lr:       0.1
		base_logits:     [f32(0.1), 0.2, 0.9, 0.4]
		top_k:           2
		step_idx:        0
	}) or {
		assert false, 'run_bidir_markov_draft_step failed: ${err}'
		return
	}
	assert res.new_prefix_len == 5
	assert res.updated
	assert res.proposed_top_k.len == 2
	assert res.mask.draft_len == 2
}

fn test_run_gdn_shortlist_draft_step() {
	mut ring := replay.new_gdn_replay_ring(8)
	res := run_gdn_shortlist_draft_step(mut ring, &GdnShortlistStepConfig{
		ring_capacity:  8
		seq_pos:        0
		token_id:       u32(7)
		conv_sample:    f32(0.5)
		accepted_pos:   0
		do_rollback:    false
		old_prefix_len: 4
		new_prefix_len: 4
		new_epoch:      1
		static_base:    [u32(1), 2, 3]
		static_cap:     4
		dynamic_cap:    4
		context_tokens: [u32(42), 43]
		query_full_id:  u32(42)
		topk_scores:    [f32(0.1), 0.9, 0.5]
		topk_ids:       [u32(10), 20, 30]
		topk_k:         2
		topk_num_ctas:  2
	})
	assert res.pushed
	assert res.committed
	assert !res.rolled_back
	assert res.added_dynamic == 2
	assert res.mapped_short_id >= 0
	assert (res.roundtrip_id or { u32(0) }) == u32(42)
	assert res.topk.len == 2
	assert res.topk[0].id == u32(20)
}

fn test_run_hybrid_mtp_draft_step() {
	res := run_hybrid_mtp_draft_step(&HybridMtpStepConfig{
		target_attn_layers: [0, 2]
		target_kv_heads:    4
		target_head_size:   64
		draft_kv_heads:     2
		draft_head_dim:     64
		elem_bytes:         2
		probe_head_idx:     1
		tau:                0.5
		max_steps:          4
		d1_t1_min_conf:     0.2
		logits:             [f64(5.0), 0.0, 0.0]
		is_stochastic:      false
		temp:               0.0
		match_count:        3
		match_len:          4
		dist_verified:      true
	}) or {
		assert false, 'run_hybrid_mtp_draft_step failed: ${err}'
		return
	}
	assert res.target_layer == 0
	assert res.head_slot == 1
	assert res.kv_plan.draft_kv_heads == 2
	assert res.graft_verdict.allow_graft
}

fn test_run_ncm_draft_step() {
	res := run_ncm_draft_step(&NcmDraftStepConfig{
		levels:         [1, 2]
		alpha:          1.0
		dim:            2
		codebook_size:  2
		codebooks:      [
			[[f64(0.0), 0.0], [f64(1.0), 1.0]],
			[[f64(0.0), 0.0], [f64(1.0), 1.0]],
		]
		mode_linear:    true
		latents:        [[f64(1.0), 1.0], [f64(0.0), 0.0]]
		active_levels:  2
		vocab_size:     16
		prompt_context: [u32(1), 2, 3]
		max_draft:      2
	}) or {
		assert false, 'run_ncm_draft_step failed: ${err}'
		return
	}
	assert res.level_weights.len == 2
	assert math.abs(res.level_weights[0] - 0.5) < 1e-9
	assert math.abs(res.level_weights[1] - 0.5) < 1e-9
	assert res.vq_result.active_levels == 2
	assert res.mask.len == 3
	assert res.proposal.tokens.len == 2
}

fn test_run_recgen_draft_step() {
	res := run_recgen_draft_step(&RecGenStepConfig{
		context_tokens:     [u32(1), 2, 1]
		max_hot_types:      1
		cold_types_per_cta: 2
		query:              [f32(1.0), 0.0]
		base_keys:          [[f32(1.0), 0.0], [f32(0.0), 1.0]]
		base_vals:          [[f32(2.0), 0.0], [f32(0.0), 3.0]]
		stage_logits:       [f32(0.0), 0.0, 0.0]
		split_cfg:          methods.SplitShapeConfig{
			batch:                 1
			n_heads:               2
			head_groups:           1
			seq_len:               128
			head_dim:              4
			num_sms:               4
			min_span:              32
			workspace_limit_bytes: u64(4096)
		}
		target_rms:         1.0
		pass_idx:           1
		recursion_input:    [f32(0.0), 0.0]
		hidden:             [f32(1.0), 0.0]
		tap0:               [f32(1.0), 0.0]
		tap1:               [f32(0.0), 1.0]
		w0:                 f32(0.5)
		w1:                 f32(0.25)
		w2:                 f32(0.25)
		lora_down:          [[f32(1.0), 0.0]]
		lora_up:            [[f32(1.0)], [f32(0.0)]]
		shortlist_lm_head:  [[f32(1.0), 0.0], [f32(0.0), 1.0]]
		recgen_cfg:         methods.RecGenConfig{
			hidden_dim:      2
			draft_k:         2
			lora_rank:       1
			shortlist_vocab: [u32(10), 20]
			slot_gates:      [f32(1.0), 1.0]
		}
		ring_window:        4
		prefix_slots:       2
		coarse_stride:      2
		kv_tokens:          [u32(1), 2]
		kv_keys:            [[f32(1.0), 0.0], [f32(0.0), 1.0]]
		kv_vals:            [[f32(1.0), 0.0], [f32(0.0), 1.0]]
		kv_verified:        true
		hc_num_streams:     2
		hc_r_in:            [f32(1.0), 0.0]
		hc_b_in:            f32(0.5)
		hc_z_in:            [f32(1.0), 0.0]
		hc_dt:              0.1
		hc_log_a:           0.0
		hc_proj:            [f32(0.0), 1.0]
		hc_h1:              [f32(1.0), 1.0]
		hc_a00:             f32(1.0)
		hc_a10:             f32(0.5)
		hc_norm_w:          [f32(1.0), 1.0]
		hc_eps:             1e-6
		gemv_m_passes:      2
		gemv_n_out:         2
		gemv_k_in:          2
		gemv_block_n:       1
		gemv_block_k:       1
		gemv_x_passes:      [[f32(1.0), 0.0], [f32(0.0), 1.0]]
		gemv_w_nk:          [[f32(1.0), 0.0], [f32(0.0), 2.0]]
		fb_prev_proj:       [f32(0.5), 0.5]
		fb_gate_logits:     [f32(0.0), 0.0]
		fb_alpha:           0.5
		fb_doc_boundary:    false
	}) or {
		assert false, 'run_recgen_draft_step failed: ${err}'
		return
	}
	assert res.dedup_out.len == 2
	assert res.type_mass.len == 2
	assert res.split_plan.within_budget
	assert res.draft_result.reused_target_layer
	assert res.draft_result.draft_tokens.len == 2
	assert res.effective_kv_len == 2
	assert res.hc_plan.fused_launches == 1
	assert res.hc_output.len == 2
	assert res.gemv_desc.m_passes == 2
	assert res.gemv_output.len == 2
	assert res.feedback_output.len == 2
}

fn test_run_coupled_verify_step() {
	mut ring := methods.new_mirrored_penalty_ring(16)
	out := run_coupled_verify_step(mut ring, [f64(-0.1), -2.0], [f32(3.0), 0.0], f32(1.0), u64(7), u64(1), 1.1, 0.0, 0.0, [
		f64(0.7),
		0.3,
	], [f64(0.6), 0.4], 0.5, [u32(1), 2], [f64(0.9), 0.1], 0.5)
	assert out.tok_f64 >= 0 && out.tok_f64 < 2
	assert out.tok_f32 >= 0 && out.tok_f32 < 2
	assert out.rescue.rescued_len == 1
	assert out.penalized.len == 2
	assert out.marginal_dist.len == 2
	assert math.abs(out.marginal_dist[0] + out.marginal_dist[1] - 1.0) < 1e-9
}

fn test_run_lookup_session_splice() {
	mut sam := replay.new_replay_sam(64)
	corpus := [u32(1), 2, 3, 4, 5, 6, 7, 8]
	prefix := [u32(1), 2, 3, 4]
	res := run_lookup_session_splice(corpus, prefix, [u32(5), 6], mut sam, []u16{}, 4, 4, []u32{}, 'sess-a', 1000, 60000)
	assert res.ingested_ok
	assert res.grafted.tokens.len >= 2
}

fn test_run_sparse_rejection_step() {
	res := run_sparse_rejection_step([[f64(10.0), 0.0], [f64(0.0), 10.0]], 1.0, &methods.SparseRejectionBatchInput{
		batch_size:          1
		draft_len:           1
		vocab_size:          2
		support_k:           1
		target_probs:        [f64(0.0), 0.0, 0.0, 0.0]
		draft_tokens:        [0]
		draft_support_ids:   [0]
		draft_support_probs: [f64(1.0)]
		greedy:              [true]
		u_accept:            [f64(0.0)]
		u_recover:           [f64(0.0)]
	}) or {
		assert false, 'run_sparse_rejection_step failed: ${err}'
		return
	}
	assert res.len == 1
	assert res[0].accepted_count == 1
	assert res[0].recovered_token == 1
	assert res[0].committed_tokens == [0, 1]
}

fn test_execute_pipeline_mode_all_branches_and_errors() {
	mut sc := new_spec_controller(8, true, true)
	mut sam := replay.new_replay_sam(64)

	out_none := sc.execute_pipeline_mode(DraftPipelineRequest{
		mode: .none
	}, mut sam) or {
		assert false, 'none mode failed: ${err}'
		return
	}
	assert out_none.mode == .none
	assert !out_none.executed

	out_bidir := sc.execute_pipeline_mode(DraftPipelineRequest{
		mode:      .bidir_markov
		bidir_cfg: BidirMarkovStepConfig{
			prefix_len:      4
			max_draft_k:     4
			mask_token_id:   99
			anchor_token_id: 1
			block_k:         2
			accepted_count:  1
			shortlist_ids:   [1, 2, 3, 4]
			markov_rank:     2
			softcap:         10.0
			prev_token_id:   1
			next_token_id:   3
			update_lr:       0.1
			base_logits:     [f32(0.1), 0.2, 0.9, 0.4]
			top_k:           2
			step_idx:        0
		}
	}, mut sam) or {
		assert false, 'bidir_markov failed: ${err}'
		return
	}
	assert out_bidir.mode == .bidir_markov
	assert out_bidir.executed
	assert out_bidir.bidir.new_prefix_len == 5
	assert out_bidir.bidir.updated
	assert out_bidir.bidir.proposed_top_k.len == 2

	out_gdn := sc.execute_pipeline_mode(DraftPipelineRequest{
		mode:    .gdn_shortlist
		gdn_cfg: GdnShortlistStepConfig{
			ring_capacity:  8
			seq_pos:        0
			token_id:       u32(7)
			conv_sample:    f32(0.5)
			accepted_pos:   0
			do_rollback:    false
			old_prefix_len: 4
			new_prefix_len: 4
			new_epoch:      1
			static_base:    [u32(1), 2, 3]
			static_cap:     4
			dynamic_cap:    4
			context_tokens: [u32(42), 43]
			query_full_id:  u32(42)
			topk_scores:    [f32(0.1), 0.9, 0.5]
			topk_ids:       [u32(10), 20, 30]
			topk_k:         2
			topk_num_ctas:  2
		}
	}, mut sam) or {
		assert false, 'gdn_shortlist failed: ${err}'
		return
	}
	assert out_gdn.mode == .gdn_shortlist
	assert out_gdn.executed
	assert out_gdn.gdn.pushed
	assert out_gdn.gdn.committed
	assert out_gdn.gdn.topk.len == 2
	assert out_gdn.gdn.topk[0].id == u32(20)

	out_hm := sc.execute_pipeline_mode(DraftPipelineRequest{
		mode:           .hybrid_mtp
		hybrid_mtp_cfg: HybridMtpStepConfig{
			target_attn_layers: [0, 2]
			target_kv_heads:    4
			target_head_size:   64
			draft_kv_heads:     2
			draft_head_dim:     64
			elem_bytes:         2
			probe_head_idx:     1
			tau:                0.5
			max_steps:          4
			d1_t1_min_conf:     0.2
			logits:             [f64(5.0), 0.0, 0.0]
			is_stochastic:      false
			temp:               0.0
			match_count:        3
			match_len:          4
			dist_verified:      true
		}
	}, mut sam) or {
		assert false, 'hybrid_mtp failed: ${err}'
		return
	}
	assert out_hm.mode == .hybrid_mtp
	assert out_hm.executed
	assert out_hm.hybrid_mtp.target_layer == 0
	assert out_hm.hybrid_mtp.kv_plan.draft_kv_heads == 2
	assert out_hm.hybrid_mtp.graft_verdict.allow_graft

	out_ncm := sc.execute_pipeline_mode(DraftPipelineRequest{
		mode:    .ncm
		ncm_cfg: NcmDraftStepConfig{
			levels:         [1, 2]
			alpha:          1.0
			dim:            2
			codebook_size:  2
			codebooks:      [
				[[f64(0.0), 0.0], [f64(1.0), 1.0]],
				[[f64(0.0), 0.0], [f64(1.0), 1.0]],
			]
			mode_linear:    true
			latents:        [[f64(1.0), 1.0], [f64(0.0), 0.0]]
			active_levels:  2
			vocab_size:     16
			prompt_context: [u32(1), 2, 3]
			max_draft:      2
		}
	}, mut sam) or {
		assert false, 'ncm failed: ${err}'
		return
	}
	assert out_ncm.mode == .ncm
	assert out_ncm.executed
	assert out_ncm.ncm.level_weights.len == 2
	assert out_ncm.ncm.vq_result.active_levels == 2
	assert out_ncm.ncm.proposal.tokens.len == 2

	out_rec := sc.execute_pipeline_mode(DraftPipelineRequest{
		mode:       .recgen
		recgen_cfg: RecGenStepConfig{
			context_tokens:     [u32(1), 2, 1]
			max_hot_types:      1
			cold_types_per_cta: 2
			query:              [f32(1.0), 0.0]
			base_keys:          [[f32(1.0), 0.0], [f32(0.0), 1.0]]
			base_vals:          [[f32(2.0), 0.0], [f32(0.0), 3.0]]
			stage_logits:       [f32(0.0), 0.0, 0.0]
			split_cfg:          methods.SplitShapeConfig{
				batch:                 1
				n_heads:               2
				head_groups:           1
				seq_len:               128
				head_dim:              4
				num_sms:               4
				min_span:              32
				workspace_limit_bytes: u64(4096)
			}
			target_rms:         1.0
			pass_idx:           1
			recursion_input:    [f32(0.0), 0.0]
			hidden:             [f32(1.0), 0.0]
			tap0:               [f32(1.0), 0.0]
			tap1:               [f32(0.0), 1.0]
			w0:                 f32(0.5)
			w1:                 f32(0.25)
			w2:                 f32(0.25)
			lora_down:          [[f32(1.0), 0.0]]
			lora_up:            [[f32(1.0)], [f32(0.0)]]
			shortlist_lm_head:  [[f32(1.0), 0.0], [f32(0.0), 1.0]]
			recgen_cfg:         methods.RecGenConfig{
				hidden_dim:      2
				draft_k:         2
				lora_rank:       1
				shortlist_vocab: [u32(10), 20]
				slot_gates:      [f32(1.0), 1.0]
			}
			ring_window:        4
			prefix_slots:       2
			coarse_stride:      2
			kv_tokens:          [u32(1), 2]
			kv_keys:            [[f32(1.0), 0.0], [f32(0.0), 1.0]]
			kv_vals:            [[f32(1.0), 0.0], [f32(0.0), 1.0]]
			kv_verified:        true
			hc_num_streams:     2
			hc_r_in:            [f32(1.0), 0.0]
			hc_b_in:            f32(0.5)
			hc_z_in:            [f32(1.0), 0.0]
			hc_dt:              0.1
			hc_log_a:           0.0
			hc_proj:            [f32(0.0), 1.0]
			hc_h1:              [f32(1.0), 1.0]
			hc_a00:             f32(1.0)
			hc_a10:             f32(0.5)
			hc_norm_w:          [f32(1.0), 1.0]
			hc_eps:             1e-6
			gemv_m_passes:      2
			gemv_n_out:         2
			gemv_k_in:          2
			gemv_block_n:       1
			gemv_block_k:       1
			gemv_x_passes:      [[f32(1.0), 0.0], [f32(0.0), 1.0]]
			gemv_w_nk:          [[f32(1.0), 0.0], [f32(0.0), 2.0]]
			fb_prev_proj:       [f32(0.5), 0.5]
			fb_gate_logits:     [f32(0.0), 0.0]
			fb_alpha:           0.5
			fb_doc_boundary:    false
		}
	}, mut sam) or {
		assert false, 'recgen failed: ${err}'
		return
	}
	assert out_rec.mode == .recgen
	assert out_rec.executed
	assert out_rec.recgen.draft_result.reused_target_layer
	assert out_rec.recgen.draft_result.draft_tokens.len == 2

	out_cv := sc.execute_pipeline_mode(DraftPipelineRequest{
		mode:             .coupled_verify
		verify_log_probs: [f64(-0.1), -2.0]
		verify_logits:    [f32(3.0), 0.0]
		verify_temp:      f32(1.0)
		verify_seed:      u64(7)
		verify_seq_pos:   u64(1)
		repeat_pen:       1.1
		freq_pen:         0.0
		pres_pen:         0.0
		target_p:         [f64(0.7), 0.3]
		draft_q:          [f64(0.6), 0.4]
		gate_prob:        0.5
		proposed:         [u32(1), 2]
		gate_probs:       [f64(0.9), 0.1]
		min_gate:         0.5
	}, mut sam) or {
		assert false, 'coupled_verify failed: ${err}'
		return
	}
	assert out_cv.mode == .coupled_verify
	assert out_cv.executed
	assert out_cv.coupled.rescue.rescued_len == 1
	assert math.abs(out_cv.coupled.marginal_dist[0] + out_cv.coupled.marginal_dist[1] - 1.0) < 1e-9

	out_ls := sc.execute_pipeline_mode(DraftPipelineRequest{
		mode:            .lookup_session
		corpus:          [u32(1), 2, 3, 4, 5, 6, 7, 8]
		verified_prefix: [u32(1), 2, 3, 4]
		neural_spine:    [u32(5), 6]
		expected_pos:    4
		max_draft:       4
		session_id:      'sess-pipe'
		now_ms:          1000
		ttl_ms:          60000
	}, mut sam) or {
		assert false, 'lookup_session failed: ${err}'
		return
	}
	assert out_ls.mode == .lookup_session
	assert out_ls.executed
	assert out_ls.lookup.ingested_ok
	assert out_ls.lookup.grafted.tokens.len >= 2

	out_sr := sc.execute_pipeline_mode(DraftPipelineRequest{
		mode:        .sparse_rejection
		logits_rows: [[f64(10.0), 0.0], [f64(0.0), 10.0]]
		temperature: 1.0
		sparse_inp:  methods.SparseRejectionBatchInput{
			batch_size:          1
			draft_len:           1
			vocab_size:          2
			support_k:           1
			target_probs:        [f64(0.0), 0.0, 0.0, 0.0]
			draft_tokens:        [0]
			draft_support_ids:   [0]
			draft_support_probs: [f64(1.0)]
			greedy:              [true]
			u_accept:            [f64(0.0)]
			u_recover:           [f64(0.0)]
		}
	}, mut sam) or {
		assert false, 'sparse_rejection failed: ${err}'
		return
	}
	assert out_sr.mode == .sparse_rejection
	assert out_sr.executed
	assert out_sr.sparse_rejection.len == 1
	assert out_sr.sparse_rejection[0].accepted_count == 1
	assert out_sr.sparse_rejection[0].recovered_token == 1
	assert out_sr.sparse_rejection[0].committed_tokens == [0, 1]

	// Error propagation: empty hybrid_mtp_cfg fails closed.
	mut err_seen := false
	_ = sc.execute_pipeline_mode(DraftPipelineRequest{
		mode: .hybrid_mtp
	}, mut sam) or {
		err_seen = true
		DraftPipelineOutcome{}
	}
	assert err_seen
}

fn test_dispatch_registered_drafter_eagle3_feature_mix() {
	reg := new_drafter_registry()
	tc := replay.new_smart_tree_controller(true)

	// Empty/disabled hidden taps return empty slice.
	empty_res := reg.dispatch_registered_drafter(&tc, 10.0, false, &DrafterDispatchConfig{})
	assert empty_res.eagle3_fused_hidden.len == 0

	// Partial hidden taps (missing high) also return empty slice.
	partial_res := reg.dispatch_registered_drafter(&tc, 10.0, false, &DrafterDispatchConfig{
		eagle3_tap_layers: [1, 8, 16]!
		eagle3_hidden_low: [f32(1.0), 2.0]
		eagle3_hidden_mid: [f32(3.0), 4.0]
	})
	assert partial_res.eagle3_fused_hidden.len == 0

	// Populated 3-layer hidden inputs match analytical oracle 0.2*low + 0.3*mid + 0.5*high.
	low := [f32(1.0), 2.0, -3.0, 4.0]
	mid := [f32(2.0), -1.0, 5.0, 0.0]
	high := [f32(4.0), 6.0, 2.0, -2.0]
	res := reg.dispatch_registered_drafter(&tc, 10.0, false, &DrafterDispatchConfig{
		eagle3_tap_layers:  [2, 12, 24]!
		eagle3_hidden_low:  low
		eagle3_hidden_mid:  mid
		eagle3_hidden_high: high
	})
	assert res.eagle3_fused_hidden.len == low.len
	for i := 0; i < low.len; i++ {
		expected := f32(0.2) * low[i] + f32(0.3) * mid[i] + f32(0.5) * high[i]
		assert math.abs(f64(res.eagle3_fused_hidden[i] - expected)) < 1e-6
	}
}
