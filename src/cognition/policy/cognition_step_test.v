// Behavioral unit tests for cognition_step.v cohesive entrypoints.
// Covers plan_cognition_step (disabled noop, FactorSpec, loop gear/damping/gauge,
// head-packed decode planning, cohort/cascade/gate/jump-noise controls, error paths)
// and cognition_policy_guard (margin gate, typed PPR, GDN decay, MoE health, quant
// fragility, and Cauchy-Schwarz retrieval certificate verification).
module policy

import cognition.consensus
import cognition.grammar
import math

fn test_plan_cognition_step_disabled_noop() {
	plan := plan_cognition_step(CognitionStepConfig{}) or {
		assert false, 'disabled config should not error: ${err}'
		return
	}
	assert plan.factorspec_draft == ''
	assert plan.compensator_output.len == 0
	assert plan.seq_weight_bytes == 0
	assert plan.packed_weight_bytes == 0
	assert plan.bw_reduction_factor == 0.0
	assert plan.drift_window_len == 0
	assert plan.optimal_draft_k == 0
	assert !plan.moe_roofline_allowed
	assert !plan.attn_res_boundary
	assert plan.folded_head_subset_matrix.len == 0
}

fn test_plan_cognition_step_all_enabled() {
	det := new_adwin_detector(32, 4, adwin_default_delta) or {
		assert false, 'new_adwin_detector failed: ${err}'
		return
	}
	sp := new_service_price(1.0, 1.0, 10.0, 0.05, 50.0) or {
		assert false, 'new_service_price failed: ${err}'
		return
	}
	cfg := CognitionStepConfig{
		factorspec:  CognitionFactorSpecConfig{
			enabled:    true
			rules:      [
				grammar.RelationalConstraint{
					target_field: 'kind'
					kind:         .const_val
					literal:      'report'
				},
			]
			extra_rule: grammar.RelationalConstraint{
				target_field: 'version'
				kind:         .singleton_enum
				literal:      '2'
			}
			field_name: 'version'
			field_type: 'integer'
		}
		loop_gear:   CognitionLoopGearConfig{
			enabled:           true
			in_think:          true
			think_tokens:      10
			post_think_answer: false
			layer_idx:         2
			gear_cfg:          FastSlowGearConfig{
				num_layers:         8
				bypass_start_layer: 2
				bypass_end_layer:   5
				slow_think_window:  64
				slow_loop_passes:   3
			}
			comp_hidden_dim:   2
			comp_rank:         1
			comp_scale:        0.5
			comp_down_w:       [f64(1.0), 0.0]
			comp_up_w:         [f64(1.0), 1.0]
			comp_input:        [f64(2.0), 0.0]
			riccati_prev:      [f64(1.0), 0.0]
			riccati_cand:      [f64(2.0), 0.0]
			riccati_prev_delta: [f64(1.0), 0.0]
			riccati_pass_idx:  1
			riccati_rho_guard: 0.5
			echolock_t_min:    1
			echolock_ema_alpha: 0.5
			echolock_df:       [f64(0.5), 0.5]
			echolock_pf:       [f64(1.0), 1.0]
			echolock_exit_cos: 0.9
			echolock_out_mult: 1.0
			gauge_groups:      [
				GaugeGroup.g1_rmsnorm_linear,
				GaugeGroup.g2_rope_qk_pair,
				GaugeGroup.g3_lora_conjugation,
			]
			g1_gamma:          [f64(2.0), 4.0]
			g1_weight_rows:    [[f64(1.0), 3.0]]
			g1_scale:          [f64(2.0), 2.0]
			g2_q:              [f64(2.0), 4.0]
			g2_k:              [f64(2.0), 4.0]
			g2_pair_scales:    [f64(2.0)]
			g3_lora_a:         [[f64(2.0), 6.0]]
			g3_scale:          [f64(2.0), 2.0]
		}
		head_packed: CognitionHeadPackedConfig{
			enabled:            true
			num_passes:         2
			num_q_heads:        4
			num_kv_heads:       2
			head_dim:           64
			max_seq_len:        128
			model_weight_bytes: u64(1024)
		}
		cohort_ctrl: CognitionCohortCtrlConfig{
			enabled:               true
			drift_detector:        det
			replay_events:         [
				ReplayEvent{
					context_key:       'ctx1'
					segment:           'short'
					baseline_action:   0
					candidate_action:  1
					action_rewards:    [f64(0.5), 0.8]
					action_latency_ms: [f64(10.0), 10.5]
				},
			]
			replay_thresholds:     ReplayGateThresholds{
				min_segment_events:        1
				min_reward_delta:          0.1
				max_latency_regression_ms: 1.0
			}
			service_price:         sp
			rebase_floor_price:    2.0
			survival_max_draft:    3
			survival_slot_id:      0
			survival_probs:        [f64(0.9), 0.8, 0.7]
			survival_step_ms:      [f64(1.0), 1.0, 1.0]
			decode_age_price:      0.5
			moe_budget:            MoeRooflineBudget{
				num_experts:            8
				top_k:                  2
				bytes_per_expert:       100.0
				bandwidth_bytes_per_ms: 1000.0
				base_step_ms:           1.0
				m_cap:                  16
			}
			moe_rows:              2
			moe_max_bytes:         10000.0
			moe_max_ms:            10.0
			physical_layer_idx:    3
			attn_res_block_stride: 4
			cascade_table_bytes:   4096
			cascade_n_min:         2
			cascade_n_match:       3
			cascade_n_max:         4
			cascade_neural_k:      4
			cascade_min_ngram:     2
			cascade_tokens:        [i32(10), 20, 30, 40, 10, 20]
			cascade_context:       [i32(10), 20]
			cascade_max_draft:     4
			gate_cfg:              AbsorbedReadoutGateConfig{
				num_layers:   4
				gate_layer:   1
				head_dim:     2
				num_heads:    2
				top_k_tokens: 2
				rms_eps:      1e-6
				is_full_attn: [true, true, true, true]
				beta_init:    [f64(0.0), 0.0]
			}
			gate_layer_idx:        1
			gate_q:                [f64(1.0), 0.0]
			gate_k:                [f64(1.0), 0.0]
			gate_folded_row:       [f64(1.0), 0.0]
			gate_swiglu_acts:      [[f64(2.0), 0.0]]
			gate_beta:             1.0
			jump_seed:             u64(42)
			jump_head_idx:         1
			jump_layer_idx:        2
			jump_token_id:         7
			jump_num_draws:        4
			jump_hidden_dim:       2
			jump_draw_idx:         1
			jump_support_ids:      [0, 1]
			jump_support_logits:   [f64(1.0), 2.0]
			jump_embeddings:       [[f64(1.0), 0.0], [f64(0.0), 1.0]]
			fold_lm_head_rows:     [[f64(1.0), 2.0], [f64(3.0), 4.0]]
			fold_draft_ids:        [1]
			fold_head_proj:        [[f64(1.0), 0.0], [f64(0.0), 1.0]]
		}
	}
	plan := plan_cognition_step(cfg) or {
		assert false, 'plan_cognition_step failed: ${err}'
		return
	}
	assert plan.factorspec_draft == '2'
	assert plan.gear_decision.gear == .slow
	assert plan.gear_decision.loop_passes == 3
	assert plan.compensator_output.len == 2
	assert plan.riccati_result.damped_state.len == 2
	assert plan.gauge_report.g1_applied
	assert plan.gauge_report.g2_applied
	assert plan.gauge_report.g3_applied
	assert plan.gauge_report.g4_skipped
	assert math.abs(plan.g1_gamma[0] - 1.0) < 1e-9
	assert math.abs(plan.g1_gamma[1] - 2.0) < 1e-9
	assert math.abs(plan.g1_weights[0][0] - 2.0) < 1e-9
	assert math.abs(plan.g1_weights[0][1] - 6.0) < 1e-9
	assert math.abs(plan.g2_q[0] - 4.0) < 1e-9
	assert math.abs(plan.g2_k[0] - 1.0) < 1e-9
	assert math.abs(plan.g3_lora_a[0][0] - 4.0) < 1e-9
	assert math.abs(plan.g3_lora_a[0][1] - 12.0) < 1e-9
	assert plan.seq_weight_bytes == u64(2048)
	assert plan.packed_weight_bytes == u64(1024)
	assert math.abs(plan.bw_reduction_factor - 2.0) < 1e-9
	assert plan.rebased_price >= 2.0
	assert plan.optimal_draft_k > 0
	assert plan.moe_roofline_allowed
	assert plan.attn_res_boundary
	assert plan.fold_head_key != 0
	assert plan.jump_draw_vec.len == 2
	assert plan.jump_weighted_state.len == 2
	assert plan.gate_readout_scores.len == 1
	assert plan.folded_head_subset_matrix.len == 1
	assert math.abs(plan.folded_head_subset_matrix[0][0] - 3.0) < 1e-9
	assert math.abs(plan.folded_head_subset_matrix[0][1] - 4.0) < 1e-9
}

fn test_plan_cognition_step_error_on_g4_gauge() {
	mut got_err := false
	_ := plan_cognition_step(CognitionStepConfig{
		loop_gear: CognitionLoopGearConfig{
			enabled:      true
			gauge_groups: [GaugeGroup.g4_vo_hadamard]
		}
	}) or {
		got_err = true
		CognitionStepPlan{}
	}
	assert got_err
}

fn test_plan_cognition_step_error_on_invalid_head_packed() {
	mut got_err := false
	_ := plan_cognition_step(CognitionStepConfig{
		head_packed: CognitionHeadPackedConfig{
			enabled:      true
			num_passes:   0
			num_q_heads:  4
			num_kv_heads: 2
			head_dim:     64
			max_seq_len:  128
		}
	}) or {
		got_err = true
		CognitionStepPlan{}
	}
	assert got_err
}

fn test_cognition_policy_guard_disabled_noop() {
	res := cognition_policy_guard(CognitionPolicyGuardConfig{}) or {
		assert false, 'disabled guard should not error: ${err}'
		return
	}
	assert !res.margin_verdict.passed
	assert res.ppr_top_nodes.len == 0
	assert res.moe_prune_mask.len == 0
	assert res.cert_report.total_items == 0
}

fn test_cognition_policy_guard_all_enabled() {
	mut adj := map[int][]TypedGraphEdge{}
	adj[0] = [TypedGraphEdge{
		target: 1
		kind:   .explicit_reference
	}]
	adj[1] = [TypedGraphEdge{
		target: 2
		kind:   .adjacency
	}]
	res := cognition_policy_guard(CognitionPolicyGuardConfig{
		margin_enabled:         true
		margin_score_a:         1.0
		margin_score_b:         0.2
		margin_approx_error:    0.05
		margin_exact_winner_idx: 1
		ppr_enabled:            true
		ppr_adj:                adj
		ppr_seed_node:          0
		ppr_top_k:              2
		gdn_audit_enabled:      true
		gdn_layer_idx:          0
		gdn_head_idx:           1
		gdn_a_log:              0.0
		gdn_dt_bias:            0.0
		gdn_rms_start:          1.0
		gdn_rms_end:            math.exp(-2.0)
		gdn_steps:              2
		gdn_const:              -1.0
		gdn_rel_tol:            1e-6
		moe_audit_enabled:      true
		moe_reap_norm_sum:      10.0
		moe_reap_count:         4
		moe_total_tokens:       100
		moe_expert_counts:      [40, 40]
		moe_co_counts:          [[40, 30], [30, 40]]
		moe_trigger_expert:     0
		moe_top_k:              1
		moe_min_co_count:       5
		moe_min_lift:           1.0
		moe_expert_probs:       [f64(0.5), 0.5]
		moe_top1_top2_margins:  [f64(0.1), 0.2]
		moe_all_pruned_tokens:  0
		moe_prune_weights:      [f64(0.1), 0.8]
		moe_prune_threshold:    0.5
		quant_audit_enabled:    true
		quant_layer_idx:        3
		quant_orig_acts:        [f64(1.0), 2.0, 3.0, 4.0]
		quant_deq_acts:         [f64(1.01), 1.99, 3.01, 3.99]
		quant_deployed_sqnr_db: 40.0
		quant_base_probs:       [[f64(0.5), 0.5]]
		quant_probs:            [[f64(0.5), 0.5]]
		cert_enabled:           true
		cert_approx_scores:     [f64(10.0), 1.0, 0.5]
		cert_abs_dots:          [f64(10.0), 1.0, 0.5]
		cert_raw_l2_errs:       [f64(0.01), 0.01, 0.01]
		cert_query_norm:        1.0
		cert_dim:               4
		cert_top_k:             1
		cert_machine_eps:       1e-6
		cert_exact_scores:      [f64(10.0), 1.0, 0.5]
		retrieval_sketch_enabled: true
		sketch_capacity:          4
		sketch_documents:         ['o\uFB03ce o\uFB03ce 東京駅']
		sketch_probe_term:        'o\uFB03ce'
		sketch_top_k:             2
		recall_input:             consensus.RecallConfidenceInput{
			query:            'office'
			doc_freq:         {
				'office': 3
			}
			corpus_size:      500
			top_dense_scores: [0.9, 0.3]
			hubness_z:        0.0
		}
		rrf_candidates:           [
			consensus.RetrievalCandidate{
				doc_id:        'd1'
				dense_score:   0.8
				dense_hubness: 0.1
				bm25_score:    5.0
				embedding:     [1.0, 0.0]
			},
			consensus.RetrievalCandidate{
				doc_id:        'd2'
				dense_score:   0.6
				dense_hubness: 0.2
				bm25_score:    2.0
				embedding:     [0.0, 1.0]
			},
		]
		rrf_top_k:                2
		consensus_samples:        ['Paris', 'paris.', 'PARIS']
		consensus_cfg:            consensus.ConsensusInvariantConfig{
			max_risk:            0.35
			min_modal_dominance: 0.70
			min_sample_count:    3
			require_non_empty:   true
		}
		cue_states:               [f32(3.0), f32(4.0)]
		cue_dir:                  [f32(0.0), f32(2.0)]
		cue_gain:                 0.2
	}) or {
		assert false, 'cognition_policy_guard failed: ${err}'
		return
	}
	assert res.margin_verdict.passed
	assert res.margin_verdict.winner_idx == 0
	assert res.margin_winner_idx == 0
	assert res.ppr_top_nodes.len == 2
	// Node 2 is dangling and absorbs all remaining residual mass (0.85^2 = 0.7225 > 0.15).
	assert res.ppr_top_nodes[0].node_id == 2
	assert res.ppr_top_nodes[0].score > res.ppr_top_nodes[1].score
	assert res.gdn_zero_write_ok
	assert math.abs(res.moe_reap_importance - 2.5) < 1e-9
	assert res.moe_prune_mask.len == 2
	assert !res.moe_prune_mask[0]
	assert res.moe_prune_mask[1]
	assert res.quant_ideal_sqnr_db > 30.0
	assert math.abs(res.quant_qdq_zero_frac) < 1e-9
	assert math.abs(res.quant_tail25_kl) < 1e-9
	assert res.cert_report.total_items == 3
	assert res.cert_verification.certified_sound
	assert res.sketch_probe_count == 3
	assert res.sketch_total_observations == 5
	assert res.sketch_top_hitters.len == 2
	assert !res.recall_assessment.needs_rerank
	assert res.rrf_ranked_candidates.len == 2
	assert res.rrf_ranked_candidates[0].doc_id == 'd1'
	assert res.guarded_consensus.accepted
	assert math.abs(f64(res.steered_states[1]) - (4.0 + 0.2 * math.sqrt(12.5))) <= 1e-5
}

fn test_cognition_step_zero_boundary_guards() {
	// Empty riccati_prev, echolock_t_min == 0 with non-empty df, and echolock_df.len == 0 with t_min > 0
	// must all skip cleanly without calling inner validators that error on zero/empty inputs.
	p1 := plan_cognition_step(CognitionStepConfig{
		loop_gear: CognitionLoopGearConfig{
			enabled:        true
			echolock_t_min: 0
			echolock_df:    [f64(1.0)]
		}
	}) or {
		assert false, 'loop_gear with empty riccati_prev and t_min=0 should not error: ${err}'
		return
	}
	assert p1.riccati_result.damped_state.len == 0

	p2 := plan_cognition_step(CognitionStepConfig{
		loop_gear: CognitionLoopGearConfig{
			enabled:            true
			echolock_t_min:     2
			echolock_ema_alpha: 0.5
			echolock_df:        []f64{}
		}
	}) or {
		assert false, 'loop_gear with empty echolock_df should not error: ${err}'
		return
	}
	assert !p2.echolock_result.should_halt

	// gdn_rms_start == 0.0 returns gdn_zero_write_ok == false.
	g0 := cognition_policy_guard(CognitionPolicyGuardConfig{
		gdn_audit_enabled: true
		gdn_rms_start:     0.0
		gdn_rms_end:       0.0
		gdn_steps:         2
		gdn_const:         -1.0
		gdn_rel_tol:       1e-6
	}) or {
		assert false, 'gdn_audit with rms_start=0 should not error: ${err}'
		return
	}
	assert !g0.gdn_zero_write_ok

	// cohort_ctrl zero-boundary guards for jump_noise_bank and fold_head_subset_matrix.
	c1 := plan_cognition_step(CognitionStepConfig{
		cohort_ctrl: CognitionCohortCtrlConfig{
			enabled:         true
			jump_num_draws:  0
			jump_hidden_dim: 4
			fold_draft_ids:  [0]
		}
	}) or {
		assert false, 'cohort_ctrl with jump_num_draws=0 and partial fold inputs should not error: ${err}'
		return
	}
	assert c1.jump_draw_vec.len == 0
	assert c1.folded_head_subset_matrix.len == 0

	c2 := plan_cognition_step(CognitionStepConfig{
		cohort_ctrl: CognitionCohortCtrlConfig{
			enabled:           true
			jump_num_draws:    4
			jump_hidden_dim:   0
			fold_lm_head_rows: [[f64(1.0), 2.0]]
		}
	}) or {
		assert false, 'cohort_ctrl with jump_hidden_dim=0 and partial fold inputs should not error: ${err}'
		return
	}
	assert c2.jump_draw_vec.len == 0
	assert c2.folded_head_subset_matrix.len == 0
}

fn test_cognition_policy_guard_error_on_mismatched_quant() {
	mut got_err := false
	_ := cognition_policy_guard(CognitionPolicyGuardConfig{
		quant_audit_enabled: true
		quant_orig_acts:     [f64(1.0), 2.0]
		quant_deq_acts:      [f64(1.0)]
	}) or {
		got_err = true
		CognitionPolicyGuardResult{}
	}
	assert got_err
}

fn test_cognition_policy_guard_gdn_audit_fails_closed_on_zero_rms_start() {
	res := cognition_policy_guard(CognitionPolicyGuardConfig{
		gdn_audit_enabled: true
		gdn_rms_start:     0.0
	}) or {
		assert false, 'unexpected error for zero gdn_rms_start: ${err}'
		return
	}
	assert !res.gdn_zero_write_ok
}

fn test_plan_cognition_step_compensator_requires_both_positive_dims() {
	base_gear := CognitionLoopGearConfig{
		enabled:    true
		in_think:   true
		gear_cfg:   FastSlowGearConfig{
			num_layers:         8
			bypass_start_layer: 2
			bypass_end_layer:   5
			slow_think_window:  64
			slow_loop_passes:   3
		}
	}
	// Each half of the (hidden_dim > 0 && rank > 0) guard must be able to veto
	// the compensator build on its own; only both positive enables it.
	configs := [
		CognitionLoopGearConfig{
			...base_gear
			comp_hidden_dim: 2
			comp_rank:       0
		},
		CognitionLoopGearConfig{
			...base_gear
			comp_hidden_dim: 0
			comp_rank:       1
		},
	]
	for lg in configs {
		plan := plan_cognition_step(CognitionStepConfig{
			loop_gear: lg
		}) or {
			assert false, 'compensator half-configured must skip, not error: ${err}'
			return
		}
		assert plan.compensator_output.len == 0
		assert plan.gear_decision.gear == .slow
		assert plan.gear_decision.loop_passes == 3
	}
}

fn test_plan_cognition_step_gate_readout_requires_both_nonempty_inputs() {
	// Neither folded_row nor swiglu_acts alone may enter absorbed_readout_scores.
	for input_side in [0, 1] {
		cc := if input_side == 0 {
			CognitionCohortCtrlConfig{
				enabled:          true
				gate_cfg:         AbsorbedReadoutGateConfig{
					num_layers: 0
				}
				gate_folded_row:  [f64(1.0), 0.0]
				gate_swiglu_acts: [][]f64{}
			}
		} else {
			CognitionCohortCtrlConfig{
				enabled:          true
				gate_cfg:         AbsorbedReadoutGateConfig{
					num_layers: 0
				}
				gate_folded_row:  []f64{}
				gate_swiglu_acts: [[f64(2.0), 0.0]]
			}
		}
		plan := plan_cognition_step(CognitionStepConfig{
			cohort_ctrl: cc
		}) or {
			assert false, 'gate half-configured must skip readout, not error: ${err}'
			return
		}
		assert plan.gate_readout_scores.len == 0
	}
}

fn test_cognition_policy_guard_retrieval_sketch_standalone_and_fail_closed() {
	// Standalone retrieval_sketch_enabled works cleanly with PDF/Unicode consensus.
	res := cognition_policy_guard(CognitionPolicyGuardConfig{
		retrieval_sketch_enabled: true
		sketch_capacity:          4
		sketch_documents:         ['o\uFB03ce 東京タワー']
		sketch_probe_term:        'office'
		sketch_top_k:             2
		consensus_samples:        ['o\uFB03ce', 'Office!', '  office  ']
		consensus_cfg:            consensus.ConsensusInvariantConfig{
			max_risk:            0.25
			min_modal_dominance: 0.75
			min_sample_count:    3
			require_non_empty:   true
		}
	}) or {
		assert false, 'standalone retrieval_sketch_enabled failed: ${err}'
		return
	}
	assert res.sketch_probe_count == 2
	assert res.guarded_consensus.accepted
	assert res.guarded_consensus.consensus.cluster_count == 1

	// sketch_capacity == 0 is valid (skips heavy-hitters sketch while keeping recall/RRF/consensus active).
	zero_cap := cognition_policy_guard(CognitionPolicyGuardConfig{
		retrieval_sketch_enabled: true
		sketch_capacity:          0
	}) or {
		assert false, 'sketch_capacity=0 should not error: ${err}'
		return
	}
	assert zero_cap.sketch_total_observations == 0

	// Negative sketch_capacity must fail closed.
	mut neg_failed := false
	_ := cognition_policy_guard(CognitionPolicyGuardConfig{
		retrieval_sketch_enabled: true
		sketch_capacity:          -1
	}) or {
		neg_failed = err.msg().contains('sketch_capacity')
		CognitionPolicyGuardResult{}
	}
	assert neg_failed
}

fn test_plan_cognition_step_gauge_empty_tensors_skip_cleanly() {
	// Gauge groups enabled with empty g1/g2/g3 tensors must skip equilibration rather than
	// calling equilibrate_g{1,2,3} on zero-length inputs (kills len > 0 -> len >= 0 mutants).
	plan := plan_cognition_step(CognitionStepConfig{
		loop_gear: CognitionLoopGearConfig{
			enabled:      true
			gauge_groups: [
				GaugeGroup.g1_rmsnorm_linear,
				GaugeGroup.g2_rope_qk_pair,
				GaugeGroup.g3_lora_conjugation,
			]
		}
	}) or {
		assert false, 'empty gauge tensors must skip cleanly: ${err}'
		return
	}
	assert plan.gauge_report.g1_applied
	assert plan.gauge_report.g2_applied
	assert plan.gauge_report.g3_applied
	assert plan.g1_gamma.len == 0
	assert plan.g2_q.len == 0
	assert plan.g2_k.len == 0
	assert plan.g3_lora_a.len == 0
}
