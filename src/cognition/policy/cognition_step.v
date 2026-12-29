module policy

import cognition.consensus
import cognition.grammar

// Cohesive production entrypoints for cognition step planning and policy guarding.
// Routes FactorSpec constraints, loop gear/damping/equilibration, head-packed decode
// planning, cohort/cascade/absorbed-gate/jump-noise controls, margin qualification,
// typed local PPR, GDN decay audits, MoE router health, quantization fragility
// tripwires, and Cauchy-Schwarz retrieval certificates through typed configs/results.

pub struct CognitionFactorSpecConfig {
pub:
	enabled      bool
	rules        []grammar.RelationalConstraint
	extra_rule   ?grammar.RelationalConstraint
	field_name   string
	field_type   string
}

pub struct CognitionLoopGearConfig {
pub:
	enabled             bool
	in_think            bool
	think_tokens        int
	post_think_answer   bool
	layer_idx           int
	gear_cfg            FastSlowGearConfig
	comp_hidden_dim     int
	comp_rank           int
	comp_scale          f64
	comp_down_w         []f64
	comp_up_w           []f64
	comp_input          []f64
	riccati_prev        []f64
	riccati_cand        []f64
	riccati_prev_delta  []f64
	riccati_pass_idx    int
	riccati_rho_guard   f64
	echolock_t_min      int
	echolock_ema_alpha  f64
	echolock_df         []f64
	echolock_pf         []f64
	echolock_exit_cos   f64
	echolock_out_mult   f64
	gauge_groups        []GaugeGroup
	g1_gamma            []f64
	g1_weight_rows      [][]f64
	g1_scale            []f64
	g2_q                []f64
	g2_k                []f64
	g2_pair_scales      []f64
	g3_lora_a           [][]f64
	g3_scale            []f64
}

pub struct CognitionHeadPackedConfig {
pub:
	enabled            bool
	num_passes         int
	num_q_heads        int
	num_kv_heads       int
	head_dim           int
	max_seq_len        int
	model_weight_bytes u64
}

pub struct CognitionCohortCtrlConfig {
pub:
	enabled               bool
	drift_detector        ?AdwinDriftDetector
	replay_events         []ReplayEvent
	replay_thresholds     ReplayGateThresholds
	service_price         ?ServicePrice
	rebase_floor_price    f64
	survival_max_draft    int
	survival_slot_id      int
	survival_probs        []f64
	survival_step_ms      []f64
	decode_age_price      f64
	moe_budget            MoeRooflineBudget
	moe_rows              int
	moe_max_bytes         f64
	moe_max_ms            f64
	physical_layer_idx    int
	attn_res_block_stride int
	cascade_table_bytes   int
	cascade_n_min         int
	cascade_n_match       int
	cascade_n_max         int
	cascade_neural_k      int
	cascade_min_ngram     int
	cascade_tokens        []i32
	cascade_context       []i32
	cascade_max_draft     int
	gate_cfg              AbsorbedReadoutGateConfig
	gate_layer_idx        int
	gate_q                []f64
	gate_k                []f64
	gate_folded_row       []f64
	gate_swiglu_acts      [][]f64
	gate_beta             f64
	jump_seed             u64
	jump_head_idx         int
	jump_layer_idx        int
	jump_token_id         int
	jump_num_draws        int
	jump_hidden_dim       int
	jump_draw_idx         int
	jump_support_ids      []int
	jump_support_logits   []f64
	jump_embeddings       [][]f64
	fold_lm_head_rows     [][]f64
	fold_draft_ids        []int
	fold_head_proj        [][]f64
}

pub struct CognitionStepConfig {
pub:
	factorspec  CognitionFactorSpecConfig
	loop_gear   CognitionLoopGearConfig
	head_packed CognitionHeadPackedConfig
	cohort_ctrl CognitionCohortCtrlConfig
}

pub struct CognitionStepPlan {
pub:
	factorspec_draft          string
	gear_decision             FastSlowGearDecision
	compensator_output        []f64
	riccati_result            RiccatiDampResult
	echolock_result           EchoLockStepResult
	gauge_report              GaugeEquilibrationReport
	g1_gamma                  []f64
	g1_weights                [][]f64
	g2_q                      []f64
	g2_k                      []f64
	g3_lora_a                 [][]f64
	head_packed_plan          HeadPackedLoopPlan
	seq_weight_bytes          u64
	packed_weight_bytes       u64
	bw_reduction_factor       f64
	drift_window_mean         f64
	drift_window_len          int
	shadow_replay             ReplayGateResult
	rebased_price             f64
	optimal_draft_k           int
	moe_roofline_allowed      bool
	attn_res_boundary         bool
	cascade_decision          CascadeDraftDecision
	gate_beta_init            f64
	gate_narrow_residual      bool
	gate_apply_key_bias       bool
	gate_readout_scores       []f64
	fold_head_key             u64
	jump_draw_vec             []f64
	jump_weighted_state       []f64
	jump_log_z                f64
	folded_head_subset_matrix [][]f64
}

// plan_cognition_step evaluates FactorSpec drafting, looped-model gear/damping/gauge
// transforms, head-packed parallel KV planning, and cohort/cascade/gate/jump-noise
// controls for a single enabled step configuration.
pub fn plan_cognition_step(cfg CognitionStepConfig) !CognitionStepPlan {
	mut plan := CognitionStepPlan{}

	if cfg.factorspec.enabled {
		mut drafter := grammar.new_factorspec_drafter(cfg.factorspec.rules)
		if extra := cfg.factorspec.extra_rule {
			drafter.add_constraint(extra)
		}
		plan = CognitionStepPlan{
			...plan
			factorspec_draft: drafter.draft_for_field(cfg.factorspec.field_name, cfg.factorspec.field_type)
		}
	}

	if cfg.loop_gear.enabled {
		lg := cfg.loop_gear
		gdec := select_fast_slow_gear(lg.gear_cfg, lg.in_think, lg.think_tokens, lg.post_think_answer,
			lg.layer_idx)
		mut comp_out := []f64{}
		if lg.comp_hidden_dim > 0 && lg.comp_rank > 0 {
			comp := new_skip_gated_compensator(lg.comp_hidden_dim, lg.comp_rank, lg.comp_scale,
				lg.comp_down_w, lg.comp_up_w)!
			comp_out = comp.apply(lg.comp_input, gdec.compensator_gate)!
		}
		mut ric_res := RiccatiDampResult{}
		if lg.riccati_prev.len > 0 {
			ric_res = riccati_damp_step(lg.riccati_prev, lg.riccati_cand, lg.riccati_prev_delta,
				lg.riccati_pass_idx, lg.riccati_rho_guard)!
		}
		mut echo_res := EchoLockStepResult{}
		if lg.echolock_t_min > 0 && lg.echolock_df.len > 0 {
			mut est := new_echolock_state(lg.echolock_t_min, lg.echolock_ema_alpha)!
			echo_res = est.observe_pass(lg.echolock_df, lg.echolock_pf, lg.echolock_exit_cos,
				lg.echolock_out_mult)!
		}
		mut g_rep := GaugeEquilibrationReport{}
		if lg.gauge_groups.len > 0 {
			g_rep = validate_gauge_policy(lg.gauge_groups)!
		}
		mut g1_g := []f64{}
		mut g1_w := [][]f64{}
		if g_rep.g1_applied && lg.g1_gamma.len > 0 {
			g1_g, g1_w = equilibrate_g1_rmsnorm_linear(lg.g1_gamma, lg.g1_weight_rows, lg.g1_scale)!
		}
		mut g2_q := []f64{}
		mut g2_k := []f64{}
		if g_rep.g2_applied && lg.g2_q.len > 0 {
			g2_q, g2_k = equilibrate_g2_rope_qk_pair(lg.g2_q, lg.g2_k, lg.g2_pair_scales)!
		}
		mut g3_a := [][]f64{}
		if g_rep.g3_applied && lg.g3_lora_a.len > 0 {
			g3_a = conjugate_g3_lora_a(lg.g3_lora_a, lg.g3_scale)!
		}
		plan = CognitionStepPlan{
			...plan
			gear_decision:      gdec
			compensator_output: comp_out
			riccati_result:     ric_res
			echolock_result:    echo_res
			gauge_report:       g_rep
			g1_gamma:           g1_g
			g1_weights:         g1_w
			g2_q:               g2_q
			g2_k:               g2_k
			g3_lora_a:          g3_a
		}
	}

	if cfg.head_packed.enabled {
		hp := cfg.head_packed
		hp_plan := plan_head_packed_loop_decode(hp.num_passes, hp.num_q_heads, hp.num_kv_heads,
			hp.head_dim, hp.max_seq_len)!
		hp_plan.validate_head_packed_plan()!
		seq_b, packed_b, factor := hp_plan.bandwidth_savings_summary(hp.model_weight_bytes)
		plan = CognitionStepPlan{
			...plan
			head_packed_plan:    hp_plan
			seq_weight_bytes:    seq_b
			packed_weight_bytes: packed_b
			bw_reduction_factor: factor
		}
	}

	if cfg.cohort_ctrl.enabled {
		cc := cfg.cohort_ctrl
		mut d_mean := 0.0
		mut d_len := 0
		if det := cc.drift_detector {
			d_mean = det.window_mean()
			d_len = det.window_len()
		}
		mut rep_res := ReplayGateResult{}
		if cc.replay_events.len > 0 {
			rep_res = evaluate_shadow_replay(cc.replay_events, cc.replay_thresholds)!
		}
		mut rebased := 0.0
		if sp := cc.service_price {
			mut sp_mut := sp
			if cc.rebase_floor_price > 0.0 {
				rebased = sp_mut.rebase_upward(cc.rebase_floor_price)!
			} else {
				rebased = sp_mut.price()
			}
		}
		mut opt_k := 0
		if cc.survival_max_draft > 0 && cc.survival_probs.len > 0 && cc.survival_step_ms.len > 0 {
			mut cache := new_survival_curve_cache(cc.survival_max_draft)!
			cache.update_slot(cc.survival_slot_id, cc.survival_probs)!
			opt_k = cache.optimal_draft_len(cc.survival_slot_id, cc.survival_step_ms, cc.decode_age_price)!
		}
		mut moe_ok := false
		if cc.moe_budget.num_experts > 0 && cc.moe_max_bytes > 0.0 && cc.moe_max_ms > 0.0 {
			moe_ok = moe_roofline_gate_allows(cc.moe_budget, cc.moe_rows, cc.moe_max_bytes,
				cc.moe_max_ms)!
		}
		attn_res_b := is_attn_res_boundary(cc.physical_layer_idx, cc.attn_res_block_stride)
		mut cas_dec := CascadeDraftDecision{}
		if cc.cascade_table_bytes > 0 && cc.cascade_neural_k > 0 && cc.cascade_min_ngram > 0 {
			mut arb := new_draft_cascade_arbiter(cc.cascade_table_bytes, cc.cascade_n_min,
				cc.cascade_n_match, cc.cascade_n_max, cc.cascade_neural_k, cc.cascade_min_ngram)!
			arb.ingest_verified(cc.cascade_tokens)
			cas_dec = arb.propose(cc.cascade_context, cc.cascade_max_draft)
		}
		mut beta_init := 0.0
		if cc.gate_q.len > 0 && cc.gate_cfg.head_dim > 0 {
			beta_init = absorbed_gate_beta_init(cc.gate_q, cc.gate_k, cc.gate_cfg.head_dim)!
		}
		mut narrow_res := false
		mut apply_kb := false
		if cc.gate_cfg.num_layers >= 2 {
			narrow_res, apply_kb = absorbed_gate_layer_plan(cc.gate_cfg, cc.gate_layer_idx)!
		}
		mut readout := []f64{}
		if cc.gate_folded_row.len > 0 && cc.gate_swiglu_acts.len > 0 {
			readout = absorbed_readout_scores(cc.gate_folded_row, cc.gate_swiglu_acts,
				cc.gate_cfg.rms_eps, cc.gate_beta)!
		}
		fk := fold_head(cc.jump_seed, cc.jump_head_idx, cc.jump_layer_idx, cc.jump_token_id)
		mut j_draw := []f64{}
		mut j_state := []f64{}
		mut j_lz := 0.0
		if cc.jump_num_draws > 0 && cc.jump_hidden_dim > 0 {
			mut bank := new_jump_noise_bank(cc.jump_seed, cc.jump_num_draws, cc.jump_hidden_dim)!
			j_draw = bank.jump_draw(cc.jump_draw_idx)!
			if cc.jump_support_ids.len > 0 {
				j_state, j_lz = bank.update_sparse_support(cc.jump_support_ids, cc.jump_support_logits,
					cc.jump_embeddings)!
			}
		}
		mut folded_mat := [][]f64{}
		if cc.fold_draft_ids.len > 0 && cc.fold_lm_head_rows.len > 0 && cc.fold_head_proj.len > 0 {
			folded_mat = fold_head_subset_matrix(cc.fold_lm_head_rows, cc.fold_draft_ids,
				cc.fold_head_proj)!
		}
		plan = CognitionStepPlan{
			...plan
			drift_window_mean:         d_mean
			drift_window_len:          d_len
			shadow_replay:             rep_res
			rebased_price:             rebased
			optimal_draft_k:           opt_k
			moe_roofline_allowed:      moe_ok
			attn_res_boundary:         attn_res_b
			cascade_decision:          cas_dec
			gate_beta_init:            beta_init
			gate_narrow_residual:      narrow_res
			gate_apply_key_bias:       apply_kb
			gate_readout_scores:       readout
			fold_head_key:             fk
			jump_draw_vec:             j_draw
			jump_weighted_state:       j_state
			jump_log_z:                j_lz
			folded_head_subset_matrix: folded_mat
		}
	}

	return plan
}

pub struct CognitionPolicyGuardConfig {
pub:
	margin_enabled          bool
	margin_score_a          f64
	margin_score_b          f64
	margin_approx_error     f64
	margin_exact_winner_idx int
	ppr_enabled             bool
	ppr_adj                 map[int][]TypedGraphEdge
	ppr_seed_node           int
	ppr_top_k               int
	gdn_audit_enabled       bool
	gdn_layer_idx           int
	gdn_head_idx            int
	gdn_a_log               f64
	gdn_dt_bias             f64
	gdn_rms_start           f64
	gdn_rms_end             f64
	gdn_steps               int
	gdn_const               f64
	gdn_rel_tol             f64
	moe_audit_enabled       bool
	moe_reap_norm_sum       f64
	moe_reap_count          int
	moe_total_tokens        int
	moe_expert_counts       []int
	moe_co_counts           [][]int
	moe_trigger_expert      int
	moe_top_k               int
	moe_min_co_count        int
	moe_min_lift            f64
	moe_expert_probs        []f64
	moe_top1_top2_margins   []f64
	moe_all_pruned_tokens   int
	moe_prune_weights       []f64
	moe_prune_threshold     f64
	quant_audit_enabled     bool
	quant_layer_idx         int
	quant_orig_acts         []f64
	quant_deq_acts          []f64
	quant_deployed_sqnr_db  f64
	quant_base_probs        [][]f64
	quant_probs             [][]f64
	cert_enabled            bool
	cert_approx_scores      []f64
	cert_abs_dots           []f64
	cert_raw_l2_errs        []f64
	cert_query_norm         f64
	cert_dim                int
	cert_top_k              int
	cert_machine_eps        f64
	cert_exact_scores       []f64
	retrieval_sketch_enabled bool
	sketch_capacity          int
	sketch_documents         []string
	sketch_probe_term        string
	sketch_top_k             int
	recall_input             consensus.RecallConfidenceInput
	rrf_candidates           []consensus.RetrievalCandidate
	rrf_top_k                int
	rrf_mmr_lambda           f64 = 0.7
	rrf_k                    f64 = consensus.default_rrf_k
	consensus_samples        []string
	consensus_alpha          f64 = consensus.default_consensus_alpha
	consensus_cfg            consensus.ConsensusInvariantConfig
	cue_states               []f32
	cue_dir                  []f32
	cue_gain                 f64
}

pub struct CognitionPolicyGuardResult {
pub:
	margin_verdict            MarginGateVerdict
	margin_winner_idx         int
	ppr_top_nodes             []PprRankedNode
	gdn_decay_report          GdnHeadDecayReport
	gdn_zero_write_ok         bool
	moe_reap_importance       f64
	moe_prefetch              MoePrefetchRecommendation
	moe_health                MoeRouterHealthSummary
	moe_prune_mask            []bool
	quant_ideal_sqnr_db       f64
	quant_qdq_zero_frac       f64
	quant_tail25_kl           f64
	quant_report              QuantFragilityReport
	cert_report               RetrievalCertReport
	cert_verification         RetrievalCertVerification
	sketch_top_hitters        []consensus.HeavyHitterEntry
	sketch_probe_count        u64
	sketch_probe_err          u64
	sketch_total_observations u64
	recall_assessment         consensus.RecallConfidenceAssessment
	rrf_ranked_candidates     []consensus.RankedCandidate
	guarded_consensus         consensus.GuardedConsensusOutcome
	steered_states            []f32
}

// cognition_policy_guard evaluates fail-closed margin qualification, typed local PPR
// budgets, GDN decay half-life audits, MoE router health & co-routing prefetch,
// quantization fragility tripwires, Cauchy-Schwarz top-K certificates, and
// retrieval sketch / recall confidence / dual-channel RRF+MMR / guarded consensus.
pub fn cognition_policy_guard(cfg CognitionPolicyGuardConfig) !CognitionPolicyGuardResult {
	mut res := CognitionPolicyGuardResult{}

	if cfg.margin_enabled {
		mcfg := default_margin_gate_config()
		verdict := qualify_binary_margin(cfg.margin_score_a, cfg.margin_score_b, cfg.margin_approx_error,
			mcfg)
		winner := finalize_margin_decision(verdict, cfg.margin_exact_winner_idx)
		res = CognitionPolicyGuardResult{
			...res
			margin_verdict:    verdict
			margin_winner_idx: winner
		}
	}

	if cfg.ppr_enabled {
		pcfg := default_typed_ppr_config()
		ppr_res := run_typed_local_ppr(cfg.ppr_adj, cfg.ppr_seed_node, pcfg)!
		top_n := top_ppr_nodes(ppr_res, cfg.ppr_top_k)
		res = CognitionPolicyGuardResult{
			...res
			ppr_top_nodes: top_n
		}
	}

	if cfg.gdn_audit_enabled {
		gcfg := default_gdn_decay_audit_config()
		rep := eval_gdn_static_head_decay(cfg.gdn_layer_idx, cfg.gdn_head_idx, cfg.gdn_a_log,
			cfg.gdn_dt_bias, gcfg)
		zw_ok := verify_gdn_zero_write_decay(cfg.gdn_rms_start, cfg.gdn_rms_end, cfg.gdn_steps,
			cfg.gdn_const, cfg.gdn_rel_tol)
		res = CognitionPolicyGuardResult{
			...res
			gdn_decay_report:  rep
			gdn_zero_write_ok: zw_ok
		}
	}

	if cfg.moe_audit_enabled {
		reap := compute_reap_importance(cfg.moe_reap_norm_sum, cfg.moe_reap_count)
		mut pref := MoePrefetchRecommendation{}
		if cfg.moe_expert_counts.len > 0 && cfg.moe_co_counts.len > 0 && cfg.moe_top_k > 0 {
			pref = recommend_corouting_prefetch(cfg.moe_total_tokens, cfg.moe_expert_counts,
				cfg.moe_co_counts, cfg.moe_trigger_expert, cfg.moe_top_k, cfg.moe_min_co_count,
				cfg.moe_min_lift)!
		}
		mut health := MoeRouterHealthSummary{}
		if cfg.moe_expert_probs.len >= 2 {
			health = eval_moe_router_health(cfg.moe_expert_probs, cfg.moe_top1_top2_margins,
				cfg.moe_all_pruned_tokens)!
		}
		mask := safe_confidence_prune_mask(cfg.moe_prune_weights, cfg.moe_prune_threshold)
		res = CognitionPolicyGuardResult{
			...res
			moe_reap_importance: reap
			moe_prefetch:        pref
			moe_health:          health
			moe_prune_mask:      mask
		}
	}

	if cfg.quant_audit_enabled {
		qcfg := default_quant_fragility_config()
		ideal_sqnr := compute_sqnr_db(cfg.quant_orig_acts, cfg.quant_deq_acts)!
		zero_frac := compute_qdq_zero_fraction(cfg.quant_orig_acts, cfg.quant_deq_acts)!
		tail_kl := compute_tail25_kl_fragility(cfg.quant_base_probs, cfg.quant_probs)!
		qrep := eval_quant_fragility_tripwire(cfg.quant_layer_idx, tail_kl, ideal_sqnr,
			cfg.quant_deployed_sqnr_db, zero_frac, qcfg)
		res = CognitionPolicyGuardResult{
			...res
			quant_ideal_sqnr_db: ideal_sqnr
			quant_qdq_zero_frac: zero_frac
			quant_tail25_kl:     tail_kl
			quant_report:        qrep
		}
	}

	if cfg.cert_enabled {
		mut padded := []f64{len: cfg.cert_raw_l2_errs.len}
		for i, e in cfg.cert_raw_l2_errs {
			padded[i] = pad_residual_l2_error(e, cfg.cert_dim, cfg.cert_machine_eps)!
		}
		crep := build_cauchy_schwarz_cert_report(cfg.cert_approx_scores, cfg.cert_abs_dots,
			padded, cfg.cert_query_norm, cfg.cert_dim, cfg.cert_top_k, cfg.cert_machine_eps)!
		mut cver := RetrievalCertVerification{}
		if cfg.cert_exact_scores.len == crep.total_items {
			cver = verify_retrieval_cert_against_exact(crep, cfg.cert_exact_scores)!
		}
		res = CognitionPolicyGuardResult{
			...res
			cert_report:       crep
			cert_verification: cver
		}
	}

	if cfg.retrieval_sketch_enabled {
		if cfg.sketch_capacity < 0 {
			return error('cognition_policy_guard sketch_capacity must be >= 0, got ${cfg.sketch_capacity}')
		}
		mut top_hitters := []consensus.HeavyHitterEntry{}
		mut probe_cnt := u64(0)
		mut probe_err := u64(0)
		mut total_obs := u64(0)
		if cfg.sketch_capacity > 0 {
			mut sketch := consensus.new_heavy_hitters_sketch(cfg.sketch_capacity)!
			for doc in cfg.sketch_documents {
				sketch.observe_document(doc)
			}
			if cfg.sketch_probe_term.len > 0 {
				norm_probe := consensus.normalize_lexical_query(cfg.sketch_probe_term)
				sketch.observe(norm_probe)
				probe_cnt, probe_err = sketch.estimate(norm_probe)
			}
			if cfg.sketch_top_k > 0 {
				top_hitters = sketch.top_k(cfg.sketch_top_k)
			}
			total_obs = sketch.total_observations()
		}
		recall_res := consensus.assess_recall_confidence(cfg.recall_input)
		rrf_res := consensus.rank_dual_channel_rrf_mmr(cfg.rrf_candidates, cfg.rrf_top_k,
			cfg.rrf_mmr_lambda, cfg.rrf_k)!
		mut guarded := consensus.GuardedConsensusOutcome{}
		mut steered := []f32{}
		if cfg.consensus_samples.len > 0 {
			guarded, steered = consensus.evaluate_guarded_lexical_consensus(cfg.consensus_samples,
				cfg.consensus_alpha, cfg.consensus_cfg, cfg.cue_states, cfg.cue_dir, cfg.cue_gain)!
		}
		res = CognitionPolicyGuardResult{
			...res
			sketch_top_hitters:        top_hitters
			sketch_probe_count:        probe_cnt
			sketch_probe_err:          probe_err
			sketch_total_observations: total_obs
			recall_assessment:         recall_res
			rrf_ranked_candidates:     rrf_res
			guarded_consensus:         guarded
			steered_states:            steered
		}
	}

	return res
}
