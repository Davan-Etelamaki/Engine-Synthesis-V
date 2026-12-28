module model

import cuda

// QMMF_HALF_BELOW=600 & COMBINE_V2: below 600 tokens prefer
// half-precision fused QMMF path over full split-K combine.
pub const qmmf_half_below_threshold = 600

pub fn qmmf_use_half_below(tokens int) bool {
	return tokens > 0 && tokens < qmmf_half_below_threshold
}

pub struct ExtRuntimePlan {
pub mut:
	sm_arch              i32
	max_graph_batch      i32
	supports_pdl         bool
	supports_cond_switch bool
	l2_persist_mib       i32
	decode_wave_target   i32
	l2_arena_mib         i32
	prompt_rows          i32
	swa_4warp_smem_bytes i32
	num_graph_buckets    i32
	graph_profile        C.es_graph_registry_profile_t
	kv_plan              C.es_kv_sku_tuning_plan_t
	backend_cap          BackendCapability
}

pub struct ExtMoeRoutingArgs {
pub mut:
	mode                  int
	expert_ids            &i32 = unsafe { nil }
	expert_weights        &f32 = unsafe { nil }
	router_logits         &f32 = unsafe { nil }
	resident_mask         &u8 = unsafe { nil }
	prior_bias            &f32 = unsafe { nil }
	hidden_f16            voidptr
	router_w_f16          voidptr
	shared_gate_w_f16     voidptr
	shared_up_w_f16       voidptr
	out_shared_swiglu_f16 voidptr
	scratch_scores_f32    &f32 = unsafe { nil }
	out_prefetch_ids      &i32 = unsafe { nil }
	out_prefetch_scores   &f32 = unsafe { nil }
	out_swapped_count     &i32 = unsafe { nil }
	expert_ptrs           voidptr
	rows                  i32
	hidden_dim            i32
	shared_inter_dim      i32
	num_experts           i32
	top_k                 i32
	min_rows_thresh       i32
	keep_top_m            i32
	prefetch_k            i32
	max_logit_delta       f32
	resident_bonus        f32
	soft_route_thresh     f32
	bytes_per_expert      u64
}

pub struct ExtMoeSm120Args {
pub mut:
	mode                int
	sm_arch             i32
	a_quant             &u8 = unsafe { nil }
	a_sf                &u8 = unsafe { nil }
	b_quant             &u8 = unsafe { nil }
	b_sf                &u8 = unsafe { nil }
	expert_offsets      &i32 = unsafe { nil }
	expert_ids          &i32 = unsafe { nil }
	x_f16               voidptr
	norm_w_f16          voidptr
	gate_w_f16          voidptr
	up_w_f16            voidptr
	down_w_f16          voidptr
	out_f16             voidptr
	scratch_inter_f32   &f32 = unsafe { nil }
	sentinel_epoch_buf  &u32 = unsafe { nil }
	num_active_experts  i32
	max_rows_per_expert i32
	rows                i32
	hidden_dim          i32
	inter_dim           i32
	n                   i32
	k                   i32
	global_scale        f32
	eps                 f32
	step_epoch          u32
	stream_capturing    bool
}

pub struct ExtGemvNormArgs {
pub mut:
	mode                int
	a_e4m3              &u8 = unsafe { nil }
	b_e4m3              &u8 = unsafe { nil }
	scale_a             f32
	scale_b             f32
	epilogue_aux_f16    voidptr
	x_f16               voidptr
	w_f16               voidptr
	residual_f16        voidptr
	weight_f16          voidptr
	out_f16             voidptr
	splitk_partials_f32 &f32 = unsafe { nil }
	trellis_w           &u32 = unsafe { nil }
	suh_f16             voidptr
	svh_f16             voidptr
	m                   i32
	n                   i32
	k                   i32
	epilogue_mode       i32
	a8_min_tokens       i32
	split_k             i32
	l2_cold_hint        i32
	bits                i32
	cb                  i32
	apply_relu2         i32
	mode3_fp32_accum    i32
	eps                 f32
}

pub struct ExtLmHeadSamplerArgs {
pub mut:
	mode              int
	x_q               &u8 = unsafe { nil }
	x_sf              &u8 = unsafe { nil }
	x_gs              &f32 = unsafe { nil }
	w_q               &u8 = unsafe { nil }
	w_sf              &u8 = unsafe { nil }
	w_gs              f32
	x_f16             voidptr
	centroids_f16     voidptr
	cluster_offsets   &i32 = unsafe { nil }
	cluster_tok_ids   &i32 = unsafe { nil }
	w_clustered_f16   voidptr
	grammar_mask      &u32 = unsafe { nil }
	logits            &f32 = unsafe { nil }
	p_sub             &f32 = unsafe { nil }
	q_sub             &f32 = unsafe { nil }
	sub_to_full       &i32 = unsafe { nil }
	out_vals          &f32 = unsafe { nil }
	out_ids           &i32 = unsafe { nil }
	out_scores        &f64 = unsafe { nil }
	out_residual_mass &f32 = unsafe { nil }
	scratch_vals      &f32 = unsafe { nil }
	scratch_ids       &i32 = unsafe { nil }
	scratch_buf       voidptr
	scratch_bytes     u64
	seq_ids           &u64 = unsafe { nil }
	token_positions   &u64 = unsafe { nil }
	b                 int
	v                 int
	k                 int
	m                 int
	num_chunks        int
	num_clusters      int
	top_clusters      int
	top_k             int
	temperature       f32
	top_p             f32
	seed              u64
}

pub struct ExtGraphDmaArgs {
pub mut:
	mode                  int
	d_width               &i32 = unsafe { nil }
	d_packet_tokens       &i32 = unsafe { nil }
	d_out_scores          &f32 = unsafe { nil }
	d_executed_width      &i32 = unsafe { nil }
	packet                C.es_verify_packet_t
	d_main                &f32 = unsafe { nil }
	d_aux                 &f32 = unsafe { nil }
	d_bg                  &f32 = unsafe { nil }
	d_out                 &f32 = unsafe { nil }
	n                     int
	host_mapped_flag      &u32 = unsafe { nil }
	flag_value            u32
	out_used_driver_memop &i32 = unsafe { nil }
	probe_iters           int
	out_eager_us          &f32 = unsafe { nil }
	out_graph_us          &f32 = unsafe { nil }
	out_recommend_graph   &i32 = unsafe { nil }
}

pub struct ExtQsaKvArgs {
pub mut:
	mode                int
	q_in_f16            voidptr
	k_in_f16            voidptr
	v_in_f16            voidptr
	q_norm_w_f16        voidptr
	k_norm_w_f16        voidptr
	cos_table           &f32 = unsafe { nil }
	sin_table           &f32 = unsafe { nil }
	q_out_f16           voidptr
	k_out_fp8           &u8 = unsafe { nil }
	k_out_scales        &f32 = unsafe { nil }
	raw_k_ring_f16      voidptr
	k_blocks_fp8        &u8 = unsafe { nil }
	k_block_scales      &f32 = unsafe { nil }
	head_weights_f16    voidptr
	out_block_ids       &i32 = unsafe { nil }
	out_scores          &f32 = unsafe { nil }
	scratch_scores      &f32 = unsafe { nil }
	scratch_meta        voidptr
	scratch_meta_bytes  u64
	sel_blocks          &i32 = unsafe { nil }
	out_f16             voidptr
	scratch_partial_o   &f32 = unsafe { nil }
	scratch_partial_lse &f32 = unsafe { nil }
	k_i8                &i8 = unsafe { nil }
	k_scale             &f32 = unsafe { nil }
	v_i8                &i8 = unsafe { nil }
	v_scale             &f32 = unsafe { nil }
	b                   int
	n_tok               int
	seq_q               int
	seq_k               int
	max_seq             int
	window_size         int
	n_heads             int
	n_kv_heads          int
	head_dim            int
	start_pos           int
	num_blocks          int
	top_k               int
	block_tokens        int
	num_splits          int
	causal              int
	q_pos_offset        int
	swa_mode            int
	max_splits          int
	eps                 f32
	sm_scale            f32
}

pub struct ExtNcmVqArgs {
pub mut:
	mode               int
	residual_in_f16    voidptr
	codebook_f16       voidptr
	out_codes          &i32 = unsafe { nil }
	out_quantized_f16  voidptr
	coarse_f16         voidptr
	accum_f16          voidptr
	residual_inout_f16 voidptr
	num_pos            i32
	codebook_size      i32
	coarse_len         i32
	target_len         i32
	dim                i32
	mode_linear        i32
}

pub struct ExtGdnArgs {
pub mut:
	mode          int
	s             &f32 = unsafe { nil }
	s_root        &f32 = unsafe { nil }
	s_tree        &f32 = unsafe { nil }
	q_log         &f32 = unsafe { nil }
	k_log         &f32 = unsafe { nil }
	v_log         &f32 = unsafe { nil }
	g_log         &f32 = unsafe { nil }
	b_log         &f32 = unsafe { nil }
	q_bf16        voidptr
	k_bf16        voidptr
	v_bf16        voidptr
	x_tree        &f32 = unsafe { nil }
	conv_state    &f32 = unsafe { nil }
	conv_w        &f32 = unsafe { nil }
	conv_out_tree &f32 = unsafe { nil }
	parent_idx    &i32 = unsafe { nil }
	y_out         &f32 = unsafe { nil }
	n_accepted    int
	n             int
	c             int
	k             int
	t             int
	h             int
	dk            int
	dv            int
}

// ext_select_runtime_plan queries the graph registry profile and
// per-SKU KV tuning plan for the active SM architecture and sequence geometry.
pub fn ext_select_runtime_plan(sm_major i32, sm_minor i32, sm_count i32, seq_len i32, head_dim i32) ExtRuntimePlan {
	mut plan := ExtRuntimePlan{}
	if sm_major <= 0 || sm_count <= 0 || seq_len <= 0 || head_dim <= 0 {
		return plan
	}
	rc_prof := cuda.graph_registry_select_profile(sm_major, sm_minor, sm_count, &plan.graph_profile)
	if rc_prof == 0 {
		plan.sm_arch = plan.graph_profile.sm_arch
		plan.max_graph_batch = plan.graph_profile.max_graph_batch
		plan.supports_pdl = plan.graph_profile.supports_pdl != 0
		plan.supports_cond_switch = plan.graph_profile.supports_cond_switch != 0
		plan.l2_persist_mib = plan.graph_profile.l2_persist_mib
	}
	rc_kv := cuda.kv_sku_tuning_plan(sm_major, sm_minor, sm_count, seq_len, head_dim, &plan.kv_plan)
	if rc_kv == 0 {
		plan.decode_wave_target = plan.kv_plan.decode_wave_target
		plan.l2_arena_mib = plan.kv_plan.l2_arena_mib
		plan.prompt_rows = plan.kv_plan.prompt_rows
		plan.swa_4warp_smem_bytes = plan.kv_plan.swa_4warp_smem_bytes
		plan.num_graph_buckets = plan.kv_plan.num_graph_buckets
	}
	runtime_cap := select_runtime_backend(int(plan.sm_arch))
	min_smem := if plan.swa_4warp_smem_bytes > 0 { u32(plan.swa_4warp_smem_bytes) } else { u32(0) }
	mut available := []BackendCapability{cap: 6}
	available << runtime_cap
	for c in default_backend_catalog() {
		if c.vendor == 'cpu' {
			available << c
		}
	}
	plan.backend_cap = select_best_backend(available, false, min_smem) or {
		eprintln('qwen4_ext_dispatch.v: backend selection failed (${err}); using runtime backend ${runtime_cap.arch_tag}')
		runtime_cap
	}
	return plan
}

// ext_cpu_sample_logits runs the CPU SIMD16 argmax or exact nucleus sampler.
fn ext_cpu_sample_logits(logits []f32, temperature f32, top_k int, top_p f32, min_p f32, u01 f64) (i32, f64) {
	if logits.len == 0 {
		return -1, 0.0
	}
	mut out_id := i32(-1)
	if temperature <= 0.0 {
		mut out_val := f32(0.0)
		rc := cuda.cpu_simd16_argmax_f32(&logits[0], logits.len, &out_id, &out_val)
		if rc != 0 {
			return -1, 0.0
		}
		return out_id, f64(out_val)
	}
	mut out_prob := f64(0.0)
	rc := cuda.cpu_exact_nucleus_f32(&logits[0], logits.len, temperature, top_k, top_p, min_p, u01, &out_id, &out_prob)
	if rc != 0 {
		return -1, 0.0
	}
	return out_id, out_prob
}

pub fn ext_dispatch_moe_routing(args &ExtMoeRoutingArgs, stream cuda.Stream) int {
	if args.mode <= 0 {
		return 0
	}
	match args.mode {
		1 {
			if args.expert_ids != unsafe { nil } && args.expert_weights != unsafe { nil }
				&& args.router_logits != unsafe { nil } && args.rows > 0 && args.top_k > 0
				&& args.num_experts > 0 {
				return cuda.moe_singleton_share_f32(args.expert_ids, args.expert_weights, args.router_logits, args.rows, args.top_k, args.num_experts, args.min_rows_thresh, args.max_logit_delta, args.out_swapped_count, stream)
			}
		}
		2 {
			if args.router_logits != unsafe { nil } && args.expert_ids != unsafe { nil }
				&& args.expert_weights != unsafe { nil } && args.rows > 0 && args.num_experts > 0
				&& args.top_k > 0 {
				return cuda.moe_route_prior_soft_keep_f32(args.router_logits, args.resident_mask, args.prior_bias, args.expert_ids, args.expert_weights, args.rows, args.num_experts, args.top_k, args.resident_bonus, args.soft_route_thresh, args.keep_top_m, stream)
			}
		}
		3 {
			if args.hidden_f16 != unsafe { nil } && args.router_w_f16 != unsafe { nil }
				&& args.scratch_scores_f32 != unsafe { nil } && args.out_prefetch_ids != unsafe { nil }
				&& args.rows > 0 && args.hidden_dim > 0 && args.num_experts > 0 && args.prefetch_k > 0 {
				return cuda.moe_more_lookahead_f16(args.hidden_f16, args.router_w_f16, args.scratch_scores_f32, args.out_prefetch_ids, args.out_prefetch_scores, args.rows, args.hidden_dim, args.num_experts, args.prefetch_k, stream)
			}
		}
		4 {
			if args.hidden_f16 != unsafe { nil } && args.router_w_f16 != unsafe { nil }
				&& args.shared_gate_w_f16 != unsafe { nil } && args.shared_up_w_f16 != unsafe { nil }
				&& args.expert_ids != unsafe { nil } && args.expert_weights != unsafe { nil }
				&& args.out_shared_swiglu_f16 != unsafe { nil } && args.rows > 0 && args.hidden_dim > 0
				&& args.shared_inter_dim > 0 && args.num_experts > 0 && args.top_k > 0 {
				return cuda.moe_fused_router_shared_gu_f16(args.hidden_f16, args.router_w_f16, args.shared_gate_w_f16, args.shared_up_w_f16, args.expert_ids, args.expert_weights, args.out_shared_swiglu_f16, args.rows, args.hidden_dim, args.shared_inter_dim, args.num_experts, args.top_k, stream)
			}
		}
		5 {
			if args.hidden_f16 != unsafe { nil } && args.router_w_f16 != unsafe { nil }
				&& args.out_shared_swiglu_f16 != unsafe { nil } && args.rows > 0 && args.rows <= 8
				&& args.shared_inter_dim > 0 && args.hidden_dim > 0 {
				return cuda.moe_monomoe_swapab_f16(args.hidden_f16, args.router_w_f16, args.out_shared_swiglu_f16, args.rows, args.shared_inter_dim, args.hidden_dim, stream)
			}
		}
		6 {
			if args.expert_ptrs != unsafe { nil } && args.expert_ids != unsafe { nil }
				&& args.prefetch_k > 0 && args.bytes_per_expert > 0 {
				return cuda.moe_prefetch_l2(args.expert_ptrs, args.expert_ids, args.prefetch_k, args.bytes_per_expert, stream)
			}
		}
		7 {
			if args.hidden_f16 != unsafe { nil } && args.router_w_f16 != unsafe { nil }
				&& args.expert_ids != unsafe { nil } && args.expert_weights != unsafe { nil }
				&& args.rows > 0 && args.hidden_dim > 0 && args.num_experts > 0 && args.top_k > 0 {
				return cuda.moe_cluster_router_dsmem_f16(args.hidden_f16, args.router_w_f16, args.expert_ids, args.expert_weights, args.rows, args.hidden_dim, args.num_experts, args.top_k, stream)
			}
		}
		else {}
	}
	return 0
}

pub fn ext_dispatch_moe_sm120_mma_pdl(args &ExtMoeSm120Args, stream cuda.Stream) int {
	if args.mode <= 0 {
		return 0
	}
	match args.mode {
		1 {
			if args.sm_arch >= 120 && args.a_quant != unsafe { nil } && args.a_sf != unsafe { nil }
				&& args.b_quant != unsafe { nil } && args.b_sf != unsafe { nil }
				&& args.expert_offsets != unsafe { nil } && args.expert_ids != unsafe { nil }
				&& args.out_f16 != unsafe { nil } && args.num_active_experts > 0
				&& args.max_rows_per_expert > 0 && args.n > 0 && args.k > 0 && (args.k & 63) == 0 {
				return cuda.moe_sm120_nvfp4_grouped_mma_f16(args.a_quant, args.a_sf, args.b_quant, args.b_sf, args.expert_offsets, args.expert_ids, args.out_f16, args.num_active_experts, args.max_rows_per_expert, args.n, args.k, args.global_scale, stream)
			}
		}
		2 {
			if args.sm_arch >= 120 && args.a_quant != unsafe { nil } && args.a_sf != unsafe { nil }
				&& args.b_quant != unsafe { nil } && args.b_sf != unsafe { nil }
				&& args.expert_offsets != unsafe { nil } && args.expert_ids != unsafe { nil }
				&& args.out_f16 != unsafe { nil } && args.num_active_experts > 0
				&& args.max_rows_per_expert > 0 && args.n > 0 && args.k > 0 && (args.k & 31) == 0 {
				return cuda.moe_sm120_mxfp8_grouped_mma_f16(args.a_quant, args.a_sf, args.b_quant, args.b_sf, args.expert_offsets, args.expert_ids, args.out_f16, args.num_active_experts, args.max_rows_per_expert, args.n, args.k, stream)
			}
		}
		3 {
			if args.sm_arch >= 90 && args.x_f16 != unsafe { nil } && args.norm_w_f16 != unsafe { nil }
				&& args.gate_w_f16 != unsafe { nil } && args.up_w_f16 != unsafe { nil }
				&& args.down_w_f16 != unsafe { nil } && args.out_f16 != unsafe { nil }
				&& args.scratch_inter_f32 != unsafe { nil } && args.sentinel_epoch_buf != unsafe { nil }
				&& args.rows > 0 && args.hidden_dim > 0 && args.inter_dim > 0 && args.step_epoch > 0 {
				if args.stream_capturing {
					return cuda.es_err_unsupported
				}
				return cuda.moe_sublayer_pdl_megakernel_f16(args.x_f16, args.norm_w_f16, args.gate_w_f16, args.up_w_f16, args.down_w_f16, args.out_f16, args.scratch_inter_f32, args.sentinel_epoch_buf, args.rows, args.hidden_dim, args.inter_dim, args.eps, args.step_epoch, stream)
			}
		}
		else {}
	}
	return 0
}

pub fn ext_dispatch_gemv_norm(args &ExtGemvNormArgs, stream cuda.Stream) int {
	if args.mode <= 0 {
		return 0
	}
	match args.mode {
		1 {
			if args.a_e4m3 != unsafe { nil } && args.b_e4m3 != unsafe { nil }
				&& args.out_f16 != unsafe { nil } && args.m > 0 && args.n > 0 && args.k > 0
				&& (args.k & 31) == 0 {
				return cuda.fp8_w8a8_linear_f16(args.a_e4m3, args.b_e4m3, args.scale_a, args.scale_b, args.epilogue_aux_f16, args.out_f16, args.m, args.n, args.k, args.epilogue_mode, args.a8_min_tokens, stream)
			}
		}
		2 {
			if args.x_f16 != unsafe { nil } && args.w_f16 != unsafe { nil }
				&& args.out_f16 != unsafe { nil } && args.splitk_partials_f32 != unsafe { nil }
				&& args.m > 0 && args.n > 0 && args.k > 0 && args.split_k > 0 {
				return cuda.gemv_splitk_det_f16(args.x_f16, args.w_f16, args.out_f16, args.splitk_partials_f32, args.m, args.n, args.k, args.split_k, args.l2_cold_hint, stream)
			}
		}
		3 {
			if args.x_f16 != unsafe { nil } && args.trellis_w != unsafe { nil }
				&& args.out_f16 != unsafe { nil } && args.m > 0 && args.k > 0 && (args.k & 15) == 0
				&& args.n > 0 && (args.n & 15) == 0 {
				return cuda.exl3_tall_m_relu2_f16(args.x_f16, args.trellis_w, args.suh_f16, args.svh_f16, args.out_f16, args.m, args.k, args.n, args.bits, args.cb, args.apply_relu2, args.mode3_fp32_accum, stream)
			}
		}
		4 {
			if args.x_f16 != unsafe { nil } && args.out_f16 != unsafe { nil }
				&& args.m > 0 && args.k > 0 {
				return cuda.cluster_rmsnorm_mix_f16(args.x_f16, args.residual_f16, args.weight_f16, args.out_f16, args.m, args.k, args.eps, stream)
			}
		}
		else {}
	}
	return 0
}

pub fn ext_dispatch_lmhead_sampler(args &ExtLmHeadSamplerArgs, stream cuda.Stream) int {
	if args.mode <= 0 {
		return 0
	}
	match args.mode {
		1 {
			if args.x_q != unsafe { nil } && args.x_sf != unsafe { nil }
				&& args.w_q != unsafe { nil } && args.w_sf != unsafe { nil }
				&& args.out_vals != unsafe { nil } && args.out_ids != unsafe { nil }
				&& args.scratch_vals != unsafe { nil } && args.scratch_ids != unsafe { nil }
				&& args.b > 0 && args.v > 0 && args.k > 0 && (args.k & 15) == 0
				&& args.num_chunks > 0 {
				return cuda.lmhead_nvfp4_fused_mask_top32(args.x_q, args.x_sf, args.x_gs, args.w_q, args.w_sf, args.w_gs, args.grammar_mask, args.out_vals, args.out_ids, args.scratch_vals, args.scratch_ids, args.b, args.v, args.k, args.num_chunks, stream)
			}
		}
		2 {
			if args.x_f16 != unsafe { nil } && args.centroids_f16 != unsafe { nil }
				&& args.cluster_offsets != unsafe { nil } && args.cluster_tok_ids != unsafe { nil }
				&& args.w_clustered_f16 != unsafe { nil } && args.out_vals != unsafe { nil }
				&& args.out_ids != unsafe { nil } && args.b > 0 && args.v > 0 && args.k > 0
				&& args.num_clusters > 0 && args.top_clusters > 0 && args.top_k > 0 {
				return cuda.lmhead_cluster_major_readout_f16(args.x_f16, args.centroids_f16, args.cluster_offsets, args.cluster_tok_ids, args.w_clustered_f16, args.grammar_mask, args.out_vals, args.out_ids, args.b, args.v, args.k, args.num_clusters, args.top_clusters, args.top_k, stream)
			}
		}
		3 {
			if args.logits != unsafe { nil } && args.out_ids != unsafe { nil }
				&& args.scratch_buf != unsafe { nil } && args.b > 0 && args.v > 0
				&& args.scratch_bytes >= u64(args.b) * 8192 {
				return cuda.split_vocab_gumbel_sample_f32(args.logits, args.grammar_mask, args.out_ids, args.out_scores, args.scratch_buf, args.scratch_bytes, args.b, args.v, args.temperature, args.top_k, args.top_p, args.seed, args.seq_ids, args.token_positions, stream)
			}
		}
		4 {
			if args.p_sub != unsafe { nil } && args.q_sub != unsafe { nil }
				&& args.sub_to_full != unsafe { nil } && args.out_ids != unsafe { nil }
				&& args.b > 0 && args.m > 0 {
				return cuda.sparse_subvocab_residual_sample_f32(args.p_sub, args.q_sub, args.sub_to_full, args.out_ids, args.out_residual_mass, args.b, args.m, args.seed, args.seq_ids, args.token_positions, stream)
			}
		}
		else {}
	}
	return 0
}

pub fn ext_dispatch_graph_dma(args &ExtGraphDmaArgs, main_stream cuda.Stream, aux_stream cuda.Stream, bg_stream cuda.Stream) int {
	if args.mode <= 0 {
		return 0
	}
	match args.mode {
		1 {
			if args.d_width != unsafe { nil } && args.d_packet_tokens != unsafe { nil }
				&& args.d_out_scores != unsafe { nil } && args.d_executed_width != unsafe { nil } {
				mut handle := unsafe { nil }
				rc_create := cuda.graph_switch_verify_create(&handle, args.d_width, args.d_packet_tokens, args.d_out_scores, args.d_executed_width)
				if rc_create != 0 {
					return rc_create
				}
				pkt := args.packet
				rc_launch := cuda.graph_switch_verify_launch(handle, &pkt, main_stream)
				if args.probe_iters > 0 && args.out_eager_us != unsafe { nil }
					&& args.out_graph_us != unsafe { nil } {
					rc_probe := cuda.graph_cost_probe_us(handle, &pkt, args.probe_iters, args.out_eager_us, args.out_graph_us, args.out_recommend_graph, main_stream)
					if rc_probe != 0 {
						eprintln('qwen4_ext_dispatch.v: graph_cost_probe_us failed: rc=${rc_probe}')
					}
				}
				rc_destroy := cuda.graph_switch_verify_destroy(handle)
				if rc_destroy != 0 {
					eprintln('qwen4_ext_dispatch.v: graph_switch_verify_destroy failed: rc=${rc_destroy}')
				}
				return rc_launch
			}
		}
		2 {
			if args.d_main != unsafe { nil } && args.d_aux != unsafe { nil }
				&& args.d_bg != unsafe { nil } && args.d_out != unsafe { nil } && args.n > 0 {
				return cuda.three_stream_overlap_step(args.d_main, args.d_aux, args.d_bg, args.d_out, args.n, main_stream, aux_stream, bg_stream)
			}
		}
		3 {
			if args.host_mapped_flag != unsafe { nil } {
				return cuda.stream_write_value32_dma(args.host_mapped_flag, args.flag_value, args.out_used_driver_memop, main_stream)
			}
		}
		else {}
	}
	return 0
}

pub fn ext_dispatch_qsa_kv(args &ExtQsaKvArgs, stream cuda.Stream) int {
	if args.mode <= 0 {
		return 0
	}
	match args.mode {
		1 {
			if args.q_in_f16 != unsafe { nil } && args.k_in_f16 != unsafe { nil }
				&& args.q_norm_w_f16 != unsafe { nil } && args.k_norm_w_f16 != unsafe { nil }
				&& args.cos_table != unsafe { nil } && args.sin_table != unsafe { nil }
				&& args.q_out_f16 != unsafe { nil } && args.k_out_fp8 != unsafe { nil }
				&& args.k_out_scales != unsafe { nil } && args.raw_k_ring_f16 != unsafe { nil }
				&& args.n_tok > 0 && args.n_heads > 0 && args.head_dim > 0 {
				return cuda.qsa_fused_prepare_ring_f16(args.q_in_f16, args.k_in_f16, args.q_norm_w_f16, args.k_norm_w_f16, args.cos_table, args.sin_table, args.q_out_f16, args.k_out_fp8, args.k_out_scales, args.raw_k_ring_f16, args.k_blocks_fp8, args.k_block_scales, args.n_tok, args.n_heads, args.head_dim, args.start_pos, args.eps, stream)
			}
		}
		2 {
			if args.raw_k_ring_f16 != unsafe { nil } && args.out_f16 != unsafe { nil }
				&& args.start_pos >= 0 && args.n_heads > 0 && args.head_dim > 0 {
				return cuda.qsa_ring_read_slot_f16(args.raw_k_ring_f16, args.out_f16, args.start_pos, args.n_heads, args.head_dim, stream)
			}
		}
		3 {
			if args.q_in_f16 != unsafe { nil } && args.k_blocks_fp8 != unsafe { nil }
				&& args.k_block_scales != unsafe { nil } && args.out_block_ids != unsafe { nil }
				&& args.out_scores != unsafe { nil } && args.scratch_scores != unsafe { nil }
				&& args.scratch_meta != unsafe { nil } && args.num_blocks > 0 && args.n_heads > 0
				&& args.head_dim > 0 && args.top_k > 0 {
				return cuda.qsa_indexer_bm32_fp8_topk(args.q_in_f16, args.k_blocks_fp8, args.k_block_scales, args.head_weights_f16, args.out_block_ids, args.out_scores, args.scratch_scores, args.scratch_meta, args.scratch_meta_bytes, args.num_blocks, args.n_heads, args.head_dim, args.top_k, stream)
			}
		}
		4 {
			if args.q_in_f16 != unsafe { nil } && args.k_in_f16 != unsafe { nil }
				&& args.v_in_f16 != unsafe { nil } && args.sel_blocks != unsafe { nil }
				&& args.out_f16 != unsafe { nil } && args.scratch_partial_o != unsafe { nil }
				&& args.scratch_partial_lse != unsafe { nil } && args.n_tok > 0 && args.n_heads > 0
				&& args.n_kv_heads > 0 && args.head_dim > 0 && args.top_k > 0
				&& args.block_tokens > 0 && args.num_splits > 0 {
				return cuda.qsa_sparse_verify_splitk_f16(args.q_in_f16, args.k_in_f16, args.v_in_f16, args.sel_blocks, args.out_f16, args.scratch_partial_o, args.scratch_partial_lse, args.n_tok, args.n_heads, args.n_kv_heads, args.head_dim, args.top_k, args.block_tokens, args.num_splits, args.sm_scale, stream)
			}
		}
		5 {
			if args.q_in_f16 != unsafe { nil } && args.k_in_f16 != unsafe { nil }
				&& args.v_in_f16 != unsafe { nil } && args.out_f16 != unsafe { nil }
				&& args.b > 0 && args.n_heads > 0 && args.n_kv_heads > 0 && args.head_dim > 0
				&& args.max_seq > 0 && args.seq_k > 0 && args.window_size > 0 {
				return cuda.kv_swa_4warp_decode_f16(args.q_in_f16, args.k_in_f16, args.v_in_f16, args.out_f16, args.b, args.n_heads, args.n_kv_heads, args.head_dim, args.max_seq, args.seq_k, args.window_size, args.sm_scale, stream)
			}
		}
		6 {
			if args.q_in_f16 != unsafe { nil } && args.k_i8 != unsafe { nil }
				&& args.k_scale != unsafe { nil } && args.v_i8 != unsafe { nil }
				&& args.v_scale != unsafe { nil } && args.out_f16 != unsafe { nil }
				&& args.b > 0 && args.seq_q > 0 && args.seq_k > 0 && args.n_heads > 0
				&& args.n_kv_heads > 0 && args.head_dim > 0 {
				return cuda.kv_pthfa_int8_attn_f16(args.q_in_f16, args.k_i8, args.k_scale, args.v_i8, args.v_scale, args.out_f16, args.b, args.seq_q, args.seq_k, args.n_heads, args.n_kv_heads, args.head_dim, args.causal, args.q_pos_offset, args.sm_scale, stream)
			}
		}
		7 {
			if args.q_in_f16 != unsafe { nil } && args.k_in_f16 != unsafe { nil }
				&& args.v_in_f16 != unsafe { nil } && args.out_f16 != unsafe { nil }
				&& args.b > 0 && args.n_heads > 0 && args.n_kv_heads > 0 && args.head_dim > 0
				&& args.max_seq > 0 && args.seq_k > 0 && args.window_size > 0
				&& (args.swa_mode == 1 || args.swa_mode == 2) {
				return cuda.kv_swa_4warp_splitkv_f16(args.q_in_f16, args.k_in_f16, args.v_in_f16, args.out_f16, args.scratch_partial_o, args.scratch_partial_lse, args.b, args.n_heads, args.n_kv_heads, args.head_dim, args.max_seq, args.seq_k, args.window_size, args.swa_mode, args.max_splits, args.sm_scale, stream)
			}
		}
		else {}
	}
	return 0
}

pub fn ext_dispatch_gdn(args &ExtGdnArgs, stream cuda.Stream) int {
	if args.mode <= 0 {
		return 0
	}
	match args.mode {
		1 {
			if args.s != unsafe { nil } && args.q_log != unsafe { nil } && args.k_log != unsafe { nil }
				&& args.v_log != unsafe { nil } && args.g_log != unsafe { nil }
				&& args.b_log != unsafe { nil } && args.n_accepted >= 0 && args.h > 0
				&& args.dk > 0 && args.dv > 0 {
				return cuda.gdn_deferred_replay_flush_f32(args.s, args.q_log, args.k_log, args.v_log, args.g_log, args.b_log, args.y_out, args.n_accepted, args.h, args.dk, args.dv, stream)
			}
		}
		2 {
			if args.x_tree != unsafe { nil } && args.conv_state != unsafe { nil }
				&& args.conv_w != unsafe { nil } && args.conv_out_tree != unsafe { nil }
				&& args.s_root != unsafe { nil } && args.s_tree != unsafe { nil }
				&& args.q_log != unsafe { nil } && args.k_log != unsafe { nil }
				&& args.v_log != unsafe { nil } && args.g_log != unsafe { nil }
				&& args.b_log != unsafe { nil } && args.parent_idx != unsafe { nil }
				&& args.y_out != unsafe { nil } && args.n > 0 && args.c > 0 && args.k > 1
				&& args.h > 0 && args.dk > 0 && args.dv > 0 {
				return cuda.gdn_tree_spec_conv_verify_f32(args.x_tree, args.conv_state, args.conv_w, args.conv_out_tree, args.s_root, args.s_tree, args.q_log, args.k_log, args.v_log, args.g_log, args.b_log, args.parent_idx, args.y_out, args.n, args.c, args.k, args.h, args.dk, args.dv, stream)
			}
		}
		3 {
			if args.s != unsafe { nil } && args.q_bf16 != unsafe { nil }
				&& args.k_bf16 != unsafe { nil } && args.v_bf16 != unsafe { nil }
				&& args.g_log != unsafe { nil } && args.b_log != unsafe { nil }
				&& args.y_out != unsafe { nil } && args.t > 0 && args.h > 0 && args.dk > 0
				&& args.dv > 0 {
				return cuda.gdn_chunk32_bf16_splitk_wy_f32(args.s, args.q_bf16, args.k_bf16, args.v_bf16, args.g_log, args.b_log, args.y_out, args.t, args.h, args.dk, args.dv, stream)
			}
		}
		4 {
			if args.s != unsafe { nil } && args.q_log != unsafe { nil } && args.k_log != unsafe { nil }
				&& args.v_log != unsafe { nil } && args.g_log != unsafe { nil }
				&& args.b_log != unsafe { nil } && args.y_out != unsafe { nil } && args.h > 0
				&& args.dk > 0 && args.dv > 0 {
				return cuda.gdn_per_key_channel_decay_pdl_f32(args.s, args.q_log, args.k_log, args.v_log, args.g_log, args.b_log, args.y_out, args.h, args.dk, args.dv, stream)
			}
		}
		else {}
	}
	return 0
}

pub fn ext_dispatch_ncm_vq(args &ExtNcmVqArgs, stream cuda.Stream) int {
	if args.mode <= 0 {
		return 0
	}
	match args.mode {
		1 {
			if args.residual_in_f16 != unsafe { nil } && args.codebook_f16 != unsafe { nil }
				&& args.out_codes != unsafe { nil } && args.out_quantized_f16 != unsafe { nil }
				&& args.num_pos > 0 && args.codebook_size > 0 && args.dim > 0 {
				return cuda.ncm_residual_vq_step_f16(args.residual_in_f16, args.codebook_f16, args.out_codes, args.out_quantized_f16, args.num_pos, args.codebook_size, args.dim, stream)
			}
		}
		2 {
			if args.coarse_f16 != unsafe { nil } && args.accum_f16 != unsafe { nil }
				&& args.residual_inout_f16 != unsafe { nil } && args.coarse_len > 0
				&& args.target_len > 0 && args.dim > 0
				&& (args.mode_linear == 0 || args.mode_linear == 1) {
				return cuda.ncm_upsample_accum_f16(args.coarse_f16, args.accum_f16, args.residual_inout_f16, args.coarse_len, args.target_len, args.dim, args.mode_linear, stream)
			}
		}
		else {}
	}
	return 0
}

// ext_init_warmup performs startup SKU tuning plan resolution and FP8 W8A8
// cublasLt cache warmup when CUDA is active.
pub fn (m &Qwen4ExpModel) ext_init_warmup() ExtRuntimePlan {
	dims := m.model_dims()
	head_dim := if dims.head_dim > 0 { i32(dims.head_dim) } else { i32(128) }
	plan := ext_select_runtime_plan(12, 0, 170, 4096, head_dim)
	if !m.device_arena.dry_run && cuda.is_cuda_enabled() {
		rc_warm := cuda.fp8_w8a8_warmup_cache(m.streams.compute)
		if rc_warm != 0 {
			eprintln('qwen4_ext_dispatch.v: fp8_w8a8_warmup_cache failed: rc=${rc_warm}')
		}
	}
	return plan
}

// ext_step_dispatch provides the live, runtime-gated extended kernel dispatch hook
// invoked from forward_step. Default unarmed descriptors are zero-cost no-ops
// so default decode/prefill/vision paths remain unchanged unless explicitly armed.
pub fn (m &Qwen4ExpModel) ext_step_dispatch(rows int, seq_len int, is_prefill bool, dry_run bool) ! {
	if dry_run || rows <= 0 || !cuda.is_cuda_enabled() {
		return
	}
	dims := m.model_dims()
	head_dim := if dims.head_dim > 0 { i32(dims.head_dim) } else { i32(128) }
	eff_seq := if seq_len > 0 { i32(seq_len) } else { i32(1) }
	plan := ext_select_runtime_plan(12, 0, 170, eff_seq, head_dim)
	if plan.sm_arch > 0 && plan.backend_cap.backend != .cuda {
		eprintln('qwen4_ext_dispatch.v: selected backend ${plan.backend_cap.arch_tag} is not CUDA; skipping CUDA ext dispatch')
		return
	}
	sm120_mode := if plan.sm_arch >= 120 && m.cfg.kv_codec == 'sm120_mma' { 1 } else { 0 }
	moe_mode := if m.cfg.moe_conf_topk && m.cfg.kv_codec == 'ext_moe_route' { 1 } else { 0 }
	gemv_mode := if m.cfg.kv_codec == 'ext_gemv_norm' { 1 } else { 0 }
	lm_mode := if m.cfg.lm_head_screen_enabled && m.cfg.kv_codec == 'ext_lmhead' { 1 } else { 0 }
	dma_mode := if m.cfg.aux_stream_overlap && m.cfg.kv_codec == 'ext_graph_dma' { 1 } else { 0 }
	qsa_mode := if m.cfg.qsa_sparse_enabled && !is_prefill && m.cfg.kv_codec == 'ext_qsa_kv' { 1 } else { 0 }
	gdn_mode := if m.cfg.gdn_state_fp8s_mode > 0 && m.cfg.kv_codec == 'ext_gdn' { 1 } else { 0 }
	ncm_mode := if m.cfg.kv_codec == 'ext_ncm_vq' { 1 } else { 0 }
	if moe_mode > 0 {
		rc_moe := ext_dispatch_moe_routing(&ExtMoeRoutingArgs{
			mode:           moe_mode
			expert_ids:     m.act.d_expert_ids
			expert_weights: m.act.d_expert_weights
			hidden_f16:     m.act.normed
		}, m.streams.compute)
		if rc_moe != 0 {
			eprintln('qwen4_ext_dispatch.v: ext_dispatch_moe_routing failed: rc=${rc_moe}')
		}
	}
	if sm120_mode > 0 {
		rc_sm120 := ext_dispatch_moe_sm120_mma_pdl(&ExtMoeSm120Args{
			mode:             sm120_mode
			sm_arch:          plan.sm_arch
			expert_ids:       m.act.d_expert_ids
			x_f16:            m.act.normed
			stream_capturing: m.graph_runner.capture_locked
		}, m.streams.compute)
		if rc_sm120 != 0 {
			return error('qwen4_ext_dispatch.v: ext_dispatch_moe_sm120_mma_pdl failed: rc=${rc_sm120}')
		}
	}
	if gemv_mode > 0 {
		rc_gemv := ext_dispatch_gemv_norm(&ExtGemvNormArgs{
			mode:             gemv_mode
			x_f16:            m.act.normed
			residual_f16:     m.act.residual
			out_f16:          m.act.hidden
			mode3_fp32_accum: if qmmf_use_half_below(rows) { i32(0) } else { i32(1) }
		}, m.streams.compute)
		if rc_gemv != 0 {
			eprintln('qwen4_ext_dispatch.v: ext_dispatch_gemv_norm failed: rc=${rc_gemv}')
		}
	}
	if lm_mode > 0 {
		rc_lm := ext_dispatch_lmhead_sampler(&ExtLmHeadSamplerArgs{
			mode:  lm_mode
			x_f16: m.act.normed
		}, m.streams.compute)
		if rc_lm != 0 {
			eprintln('qwen4_ext_dispatch.v: ext_dispatch_lmhead_sampler failed: rc=${rc_lm}')
		}
	}
	if dma_mode > 0 {
		rc_dma := ext_dispatch_graph_dma(&ExtGraphDmaArgs{
			mode: dma_mode
			n:    rows
		}, m.streams.compute, m.streams.dma, m.streams.dma)
		if rc_dma != 0 {
			eprintln('qwen4_ext_dispatch.v: ext_dispatch_graph_dma failed: rc=${rc_dma}')
		}
	}
	if qsa_mode > 0 {
		rc_qsa := ext_dispatch_qsa_kv(&ExtQsaKvArgs{
			mode:     qsa_mode
			q_in_f16: m.act.q_buf
			k_in_f16: m.act.k_buf
			v_in_f16: m.act.v_buf
		}, m.streams.compute)
		if rc_qsa != 0 {
			eprintln('qwen4_ext_dispatch.v: ext_dispatch_qsa_kv failed: rc=${rc_qsa}')
		}
	}
	if gdn_mode > 0 {
		rc_gdn := ext_dispatch_gdn(&ExtGdnArgs{
			mode:   gdn_mode
			q_bf16: m.act.q_buf
			k_bf16: m.act.k_buf
		}, m.streams.compute)
		if rc_gdn != 0 {
			eprintln('qwen4_ext_dispatch.v: ext_dispatch_gdn failed: rc=${rc_gdn}')
		}
	}
	if ncm_mode > 0 {
		rc_ncm := ext_dispatch_ncm_vq(&ExtNcmVqArgs{
			mode:            ncm_mode
			residual_in_f16: m.act.residual
			num_pos:         i32(rows)
		}, m.streams.compute)
		if rc_ncm != 0 {
			eprintln('qwen4_ext_dispatch.v: ext_dispatch_ncm_vq failed: rc=${rc_ncm}')
		}
	}
}
