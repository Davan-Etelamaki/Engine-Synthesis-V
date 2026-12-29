module dispatch

import cuda

pub struct StreamKQuantWhtArgs {
pub mut:
	mode                   int
	x                      voidptr
	smooth                 voidptr
	lora_down              voidptr
	qout                   voidptr
	oscales                voidptr
	lora_act               &f32 = unsafe { nil }
	d_regime_flag          &i32 = unsafe { nil }
	w_e2m1                 voidptr
	w_scales               voidptr
	expert_offsets         &i32 = unsafe { nil }
	y                      voidptr
	partial_accum          &f32 = unsafe { nil }
	tile_counters          &i32 = unsafe { nil }
	d_tile_k_audit         &i32 = unsafe { nil }
	d_align_err_flag       &i32 = unsafe { nil }
	a_fp8                  voidptr
	b_fp8                  voidptr
	scale_a                &f32 = unsafe { nil }
	scale_b                &f32 = unsafe { nil }
	d_out_amax             &f32 = unsafe { nil }
	w_f32                  &f32 = unsafe { nil }
	hessian_blocks         &f32 = unsafe { nil }
	out_losses             &f32 = unsafe { nil }
	mean_in                &f32 = unsafe { nil }
	mean_out               &f32 = unsafe { nil }
	q                      voidptr
	k_early                voidptr
	v_early                voidptr
	k_tail_q               voidptr
	v_tail_q               voidptr
	k_tail_scales          voidptr
	v_tail_scales          voidptr
	out_lse                &f32 = unsafe { nil }
	m_dim                  i32
	n_dim                  i32
	k_dim                  i32
	r_dim                  i32
	k_splits               i32
	num_experts            i32
	total_tokens           i32
	num_ctas               i32
	disable_twolevel_promo i32
	disable_schur_replay   i32
	num_rows               i32
	mean_rows              i32
	d_orig                 i32
	d_pad                  i32
	bsz                    i32
	q_len                  i32
	kv_len                 i32
	n_early                i32
	num_q_heads            i32
	num_kv_heads           i32
	head_dim               i32
	causal                 i32
	q_offset               i32
	tail_mode              i32
	global_scale           f32
	base_damping           f32
	sm_scale               f32
}

pub struct RankedScanKdTreeArgs {
pub mut:
	mode                  int
	write_cell_keys       &i64 = unsafe { nil }
	read_cell_keys        &i64 = unsafe { nil }
	k                     &f32 = unsafe { nil }
	v                     &f32 = unsafe { nil }
	q                     &f32 = unsafe { nil }
	alpha                 &f32 = unsafe { nil }
	beta                  &f32 = unsafe { nil }
	phi_w                 &f32 = unsafe { nil }
	phi_r                 &f32 = unsafe { nil }
	cell_states           &f32 = unsafe { nil }
	out                   &f32 = unsafe { nil }
	out_stats             &i32 = unsafe { nil }
	topk_ids              &i32 = unsafe { nil }
	topk_weights          &f32 = unsafe { nil }
	expert_out_norms      &f32 = unsafe { nil }
	router_probs          &f32 = unsafe { nil }
	reap_importance       &f32 = unsafe { nil }
	expert_counts         &i32 = unsafe { nil }
	corouting_lift        &f32 = unsafe { nil }
	layer_metrics         &f32 = unsafe { nil }
	pruned_mask           &i32 = unsafe { nil }
	out_guard_counts      &i32 = unsafe { nil }
	base_logits           &f32 = unsafe { nil }
	quant_logits          &f32 = unsafe { nil }
	act_orig              &f32 = unsafe { nil }
	act_quant             &f32 = unsafe { nil }
	out_metrics           &f32 = unsafe { nil }
	packed_inputs         &i64 = unsafe { nil }
	page_table            &i32 = unsafe { nil }
	full_to_swa_map       &i32 = unsafe { nil }
	positions             &i32 = unsafe { nil }
	mrope_positions       &i32 = unsafe { nil }
	out_loc               &i32 = unsafe { nil }
	kv_lens               &i32 = unsafe { nil }
	indptr                &i32 = unsafe { nil }
	gather_kv_indices     &i32 = unsafe { nil }
	node_centroids        &f32 = unsafe { nil }
	node_radii            &f64 = unsafe { nil }
	node_aabb_min         &f32 = unsafe { nil }
	node_aabb_max         &f32 = unsafe { nil }
	node_left             &i32 = unsafe { nil }
	node_right            &i32 = unsafe { nil }
	node_leaf_offset      &i32 = unsafe { nil }
	node_leaf_count       &i32 = unsafe { nil }
	leaf_row_ids          &i32 = unsafe { nil }
	keys                  &f32 = unsafe { nil }
	queries               &f32 = unsafe { nil }
	out_topk_ids          &i32 = unsafe { nil }
	out_topk_scores       &f32 = unsafe { nil }
	out_decoded_rows      &i32 = unsafe { nil }
	out_pruned_nodes      &i32 = unsafe { nil }
	codes                 &u8  = unsafe { nil }
	scales                &f32 = unsafe { nil }
	precomputed_m         &f32 = unsafe { nil }
	out_scores            &f32 = unsafe { nil }
	seq_len               i32
	cells_per_token       i32
	dim                   i32
	num_cells_cap         i32
	force_mode            i32
	num_tokens            i32
	num_experts           i32
	top_k                 i32
	min_cooccur           i32
	vocab_size            i32
	num_rows              i32
	channels              i32
	active_bs             i32
	padded_bs             i32
	num_steps             i32
	dummy_row             i32
	num_table_rows        i32
	max_seq_len           i32
	max_gather_total      i32
	shared_kv_readonly    i32
	num_queries           i32
	num_keys              i32
	num_nodes             i32
	crossover_ratio       f32
	prune_weight_thresh   f32
	deployed_global_scale f32
}

pub fn dispatch_streamk_quant_wht(args &StreamKQuantWhtArgs, stream cuda.Stream) int {
	if args.mode <= 0 {
		return 0
	}
	match args.mode {
		1 {
			if args.x != unsafe { nil } && args.lora_down != unsafe { nil }
				&& args.qout != unsafe { nil } && args.oscales != unsafe { nil }
				&& args.lora_act != unsafe { nil } && args.m_dim > 0 && args.k_dim > 0
				&& args.r_dim > 0 {
				return cuda.fused_smooth_nvfp4_lora_down_f16(args.x, args.smooth, args.lora_down, args.qout, args.oscales, args.lora_act, args.d_regime_flag, args.m_dim, args.k_dim, args.r_dim, args.k_splits, args.global_scale, stream)
			}
		}
		2 {
			if args.x != unsafe { nil } && args.w_e2m1 != unsafe { nil }
				&& args.w_scales != unsafe { nil } && args.expert_offsets != unsafe { nil }
				&& args.y != unsafe { nil } && args.partial_accum != unsafe { nil }
				&& args.tile_counters != unsafe { nil } && args.num_experts > 0
				&& args.total_tokens > 0 && args.n_dim > 0 && args.k_dim > 0 && args.num_ctas > 0 {
				return cuda.streamk_grouped_moe_expbias_f16(args.x, args.w_e2m1, args.w_scales, args.expert_offsets, args.y, args.partial_accum, args.tile_counters, args.d_tile_k_audit, args.d_align_err_flag, args.num_experts, args.total_tokens, args.n_dim, args.k_dim, args.num_ctas, stream)
			}
		}
		3 {
			if args.a_fp8 != unsafe { nil } && args.b_fp8 != unsafe { nil }
				&& args.scale_a != unsafe { nil } && args.scale_b != unsafe { nil }
				&& args.y != unsafe { nil } && args.m_dim > 0 && args.n_dim > 0 && args.k_dim > 0 {
				return cuda.fp8_w8a8_twolevel_fp32_promo_f16(args.a_fp8, args.b_fp8, args.scale_a, args.scale_b, args.y, args.d_out_amax, args.m_dim, args.n_dim, args.k_dim, args.disable_twolevel_promo, stream)
			}
		}
		4 {
			if args.w_f32 != unsafe { nil } && args.hessian_blocks != unsafe { nil }
				&& args.qout != unsafe { nil } && args.oscales != unsafe { nil }
				&& args.m_dim > 0 && args.k_dim > 0 {
				return cuda.nvfp4_schur_replay_scale_f32(args.w_f32, args.hessian_blocks, args.qout, args.oscales, args.out_losses, args.m_dim, args.k_dim, args.global_scale, args.base_damping, args.disable_schur_replay, stream)
			}
		}
		5 {
			if args.d_orig > 0 && args.d_pad >= args.d_orig
				&& ((args.x != unsafe { nil } && args.y != unsafe { nil } && args.num_rows > 0)
				|| (args.mean_in != unsafe { nil } && args.mean_out != unsafe { nil }
				&& args.mean_rows > 0)) {
				return cuda.wht_reg_shuffle_pow2_f16(args.x, args.y, args.mean_in, args.mean_out, args.num_rows, args.mean_rows, args.d_orig, args.d_pad, stream)
			}
		}
		6 {
			if args.q != unsafe { nil } && args.y != unsafe { nil } && args.bsz > 0
				&& args.q_len > 0 && args.kv_len > 0 && args.num_q_heads > 0
				&& args.num_kv_heads > 0 && args.head_dim > 0 {
				return cuda.attn_hybrid_sink_fp16_tail_q_f16(args.q, args.k_early, args.v_early, args.k_tail_q, args.v_tail_q, args.k_tail_scales, args.v_tail_scales, args.y, args.out_lse, args.bsz, args.q_len, args.kv_len, args.n_early, args.num_q_heads, args.num_kv_heads, args.head_dim, args.sm_scale, args.causal, args.q_offset, args.tail_mode, stream)
			}
		}
		else {}
	}
	return 0
}

pub fn dispatch_ranked_scan_kdtree(args &RankedScanKdTreeArgs, stream cuda.Stream) int {
	if args.mode <= 0 {
		return 0
	}
	match args.mode {
		1 {
			if args.write_cell_keys != unsafe { nil } && args.read_cell_keys != unsafe { nil }
				&& args.k != unsafe { nil } && args.v != unsafe { nil } && args.q != unsafe { nil }
				&& args.alpha != unsafe { nil } && args.beta != unsafe { nil }
				&& args.phi_w != unsafe { nil } && args.phi_r != unsafe { nil }
				&& args.cell_states != unsafe { nil } && args.out != unsafe { nil }
				&& args.seq_len > 0 && args.cells_per_token > 0 && args.dim > 0
				&& args.num_cells_cap > 0 {
				return cuda.gdn_cell_parallel_ranked_scan_f32(args.write_cell_keys, args.read_cell_keys, args.k, args.v, args.q, args.alpha, args.beta, args.phi_w, args.phi_r, args.cell_states, args.out, args.out_stats, args.seq_len, args.cells_per_token, args.dim, args.num_cells_cap, args.crossover_ratio, args.force_mode, stream)
			}
		}
		2 {
			if args.topk_ids != unsafe { nil } && args.topk_weights != unsafe { nil }
				&& args.reap_importance != unsafe { nil } && args.expert_counts != unsafe { nil }
				&& args.layer_metrics != unsafe { nil } && args.num_tokens > 0
				&& args.num_experts > 0 && args.top_k > 0 {
				return cuda.moe_reap_corouting_audit_f32(args.topk_ids, args.topk_weights, args.expert_out_norms, args.router_probs, args.reap_importance, args.expert_counts, args.corouting_lift, args.layer_metrics, args.pruned_mask, args.out_guard_counts, args.num_tokens, args.num_experts, args.top_k, args.min_cooccur, args.prune_weight_thresh, stream)
			}
		}
		3 {
			if args.out_metrics != unsafe { nil }
				&& ((args.base_logits != unsafe { nil } && args.quant_logits != unsafe { nil }
				&& args.seq_len > 0 && args.vocab_size > 0)
				|| (args.act_orig != unsafe { nil } && args.num_rows > 0 && args.channels > 0)) {
				return cuda.quant_fragility_qdq_audit_f32(args.base_logits, args.quant_logits, args.act_orig, args.act_quant, args.out_metrics, args.seq_len, args.vocab_size, args.num_rows, args.channels, args.deployed_global_scale, stream)
			}
		}
		4 {
			if args.packed_inputs != unsafe { nil } && args.page_table != unsafe { nil }
				&& args.positions != unsafe { nil } && args.mrope_positions != unsafe { nil }
				&& args.out_loc != unsafe { nil } && args.kv_lens != unsafe { nil }
				&& args.indptr != unsafe { nil } && args.padded_bs > 0 && args.num_steps > 0
				&& args.num_table_rows > 0 && args.max_seq_len > 0 {
				return cuda.mtp_chain_graph_stage_meta_i32(args.packed_inputs, args.page_table, args.full_to_swa_map, args.positions, args.mrope_positions, args.out_loc, args.kv_lens, args.indptr, args.gather_kv_indices, args.active_bs, args.padded_bs, args.num_steps, args.dummy_row, args.num_table_rows, args.max_seq_len, args.max_gather_total, args.shared_kv_readonly, stream)
			}
		}
		5 {
			if args.node_centroids != unsafe { nil } && args.node_radii != unsafe { nil }
				&& args.node_aabb_min != unsafe { nil } && args.node_aabb_max != unsafe { nil }
				&& args.node_left != unsafe { nil } && args.node_right != unsafe { nil }
				&& args.node_leaf_offset != unsafe { nil } && args.node_leaf_count != unsafe { nil }
				&& args.leaf_row_ids != unsafe { nil } && args.keys != unsafe { nil }
				&& args.queries != unsafe { nil } && args.out_topk_ids != unsafe { nil }
				&& args.out_topk_scores != unsafe { nil } && args.num_queries > 0
				&& args.num_keys > 0 && args.num_nodes > 0 && args.dim > 0 && args.top_k > 0 {
				return cuda.kv_kdtree_dual_bound_prune_f32(args.node_centroids, args.node_radii, args.node_aabb_min, args.node_aabb_max, args.node_left, args.node_right, args.node_leaf_offset, args.node_leaf_count, args.leaf_row_ids, args.keys, args.queries, args.out_topk_ids, args.out_topk_scores, args.out_decoded_rows, args.out_pruned_nodes, args.num_queries, args.num_keys, args.num_nodes, args.dim, args.top_k, stream)
			}
		}
		6 {
			if args.codes != unsafe { nil } && args.queries != unsafe { nil }
				&& args.out_scores != unsafe { nil }
				&& (args.precomputed_m != unsafe { nil } || args.scales != unsafe { nil })
				&& args.num_queries > 0 && args.num_keys > 0 && args.dim > 0 {
				return cuda.kv_affine8_lut32_score_f32(args.codes, args.scales, args.precomputed_m, args.queries, args.out_scores, args.num_queries, args.num_keys, args.dim, stream)
			}
		}
		else {}
	}
	return 0
}

// streamk_scan_step_dispatch provides the live, runtime-gated dispatch hook
// invoked from forward_step. Default unarmed descriptors are zero-cost no-ops
// so default decode/prefill/vision paths remain unchanged unless explicitly armed.
pub fn streamk_scan_step_dispatch(ctx &DispatchCtx, rows int, seq_len int, is_prefill bool, dry_run bool) {
	if dry_run || rows <= 0 || !cuda.is_cuda_enabled() {
		return
	}
	sk_mode := if ctx.cfg.lora_spec.len > 0 && ctx.cfg.kv_codec == 'streamk_lora_wht' { 1 } else { 0 }
	scan_mode := if !is_prefill && seq_len > 0 && ctx.cfg.kv_codec == 'ranked_scan_kdtree' { 1 } else { 0 }
	_ = dispatch_streamk_quant_wht(&StreamKQuantWhtArgs{
		mode: sk_mode
		x:    ctx.act.normed
	}, ctx.streams.compute)
	_ = dispatch_ranked_scan_kdtree(&RankedScanKdTreeArgs{
		mode: scan_mode
	}, ctx.streams.compute)
}
