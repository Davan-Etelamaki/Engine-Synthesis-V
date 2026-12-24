module model

import cuda

pub struct FusedQuantExl3Args {
pub mut:
	mode             int
	trellis_states   &u16 = unsafe { nil }
	trellis_table    &u8 = unsafe { nil }
	token_ids        &i32 = unsafe { nil }
	x_f16            voidptr
	residual_f16     voidptr
	gamma_f16        voidptr
	suh_f16          voidptr
	svh_f16          voidptr
	out_f16          voidptr
	residual_out_f16 voidptr
	out_nvfp4        &u8 = unsafe { nil }
	out_scales       &u8 = unsafe { nil }
	out_fp8          &u8 = unsafe { nil }
	out_ue8m0        &u8 = unsafe { nil }
	src_bytes        &u8 = unsafe { nil }
	batch_size       i32
	m_dim            i32
	k_dim            i32
	num_tokens       i32
	vocab_size       i32
	dim              i32
	bits_per_weight  i32
	codebook_id      i32
	rows             i32
	cols             i32
	round_mode       i32
	force_branchless i32
	num_elems        i32
	dequant_mode     i32
	eps              f32
	global_scale     f32
	scale            f32
}

pub struct FusedMoeGdnLruArgs {
pub mut:
	mode             int
	kernel_func      voidptr
	out_prev_limit   &u64 = unsafe { nil }
	out_new_limit    &u64 = unsafe { nil }
	out_local_bytes  &u64 = unsafe { nil }
	expert_slot      &i32 = unsafe { nil }
	slot_expert      &i32 = unsafe { nil }
	slot_stamp       &u64 = unsafe { nil }
	clock_dev        &u64 = unsafe { nil }
	req_experts      &i32 = unsafe { nil }
	out_slots        &i32 = unsafe { nil }
	out_miss_experts &i32 = unsafe { nil }
	out_miss_slots   &i32 = unsafe { nil }
	out_miss_count   &i32 = unsafe { nil }
	num_experts      i32
	num_slots        i32
	num_req          i32
	q                &f32 = unsafe { nil }
	k                &f32 = unsafe { nil }
	v                &f32 = unsafe { nil }
	a_raw            &f32 = unsafe { nil }
	b_raw            &f32 = unsafe { nil }
	a_log            &f32 = unsafe { nil }
	dt_bias          &f32 = unsafe { nil }
	state            &f32 = unsafe { nil }
	out              &f32 = unsafe { nil }
	num_heads        i32
	d_k              i32
	d_v              i32
	l2_norm          i32
	eps              f32
	x                &f32 = unsafe { nil }
	g_nat            &f32 = unsafe { nil }
	gc_log2_scratch  &f32 = unsafe { nil }
	a_out            &f32 = unsafe { nil }
	batch_heads      i32
	chunk_len        i32
}

pub struct FusedNormLoraGumbelArgs {
pub mut:
	mode           int
	x              voidptr
	w_folded       voidptr
	residual       voidptr
	d_workspace    &f32 = unsafe { nil }
	d_dep_counter  &i32 = unsafe { nil }
	d_done_counter &i32 = unsafe { nil }
	y              voidptr
	rows           i32
	k_dim          i32
	n_dim          i32
	split_k        i32
	dep_target     i32
	epoch          i32
	eps            f32
	d_counter      &u64 = unsafe { nil }
	target_val     u64
	max_spins      u32
	d_status_out   &i32 = unsafe { nil }
	d_observed_out &u64 = unsafe { nil }
	a_stacked      voidptr
	b_packed       voidptr
	d_rank_off     &i32 = unsafe { nil }
	d_rank_len     &i32 = unsafe { nil }
	d_out_off      &i32 = unsafe { nil }
	d_out_len      &i32 = unsafe { nil }
	d_b_off        &i32 = unsafe { nil }
	d_slice_scales &f32 = unsafe { nil }
	d_mid_f32      &f32 = unsafe { nil }
	in_dim         i32
	total_out_dim  i32
	total_rank     i32
	num_slices     i32
	global_scale   f32
	bypass_flag    i32
	logits         &f32 = unsafe { nil }
	d_out_tokens   &i32 = unsafe { nil }
	d_out_scores   &f32 = unsafe { nil }
	batch_size     i32
	vocab_size     i32
	temperature    f32
	seed           u64
	base_counter   u64
	w_codes_3b     &u8 = unsafe { nil }
	w_scales_f16   voidptr
	w_zeros_f16    voidptr
	logits_f32     &f32 = unsafe { nil }
	scale_in       voidptr
	num_chunks     i32
	swizzle_out    i32
	qkv_packed     voidptr
	a_raw_f16      voidptr
	b_raw_f16      voidptr
	a_log          &f32 = unsafe { nil }
	dt_bias        &f32 = unsafe { nil }
	q_out          voidptr
	k_out          voidptr
	v_out          voidptr
	g_out          &f32 = unsafe { nil }
	beta_out       &f32 = unsafe { nil }
	num_heads      i32
	head_dim       i32
	val_dim        i32
	a_f32          &f32 = unsafe { nil }
	b_f32          &f32 = unsafe { nil }
	out_f32        &f32 = unsafe { nil }
}

pub struct FusedCumulantTrieArgs {
pub mut:
	mode              int
	d_root_tokens     &u32 = unsafe { nil }
	d_candidates      &u32 = unsafe { nil }
	d_out_tokens      &u32 = unsafe { nil }
	d_out_parents     &i32 = unsafe { nil }
	d_out_mask        &u64 = unsafe { nil }
	d_out_valid_count &i32 = unsafe { nil }
	batch_size        i32
	num_cands         i32
	depth_k           i32
	tree_width        i32
	q                 voidptr
	k                 voidptr
	v                 voidptr
	key_bias          &f32 = unsafe { nil }
	ssmax_sigma       &f32 = unsafe { nil }
	d_orig_pos        &i32 = unsafe { nil }
	d_kept_pos        &i32 = unsafe { nil }
	out               voidptr
	bsz               i32
	seqlen_q          i32
	seqlen_k          i32
	num_q_heads       i32
	num_kv_heads      i32
	head_dim          i32
	sm_scale          f32
	causal            i32
	ssmax_enabled     i32
	k_raw             voidptr
	v_raw             voidptr
	k_bg_mean         voidptr
	v_bg_mean         voidptr
	k_bg_var          &f32 = unsafe { nil }
	bg_n_eff          &f32 = unsafe { nil }
	bg_excluded       &u8 = unsafe { nil }
	k_bg_peak         voidptr
	v_bg_peak         voidptr
	k_rel             voidptr
	k_dc_mean         voidptr
	psi_cos           &f32 = unsafe { nil }
	psi_sin           &f32 = unsafe { nil }
	center_cos        &f32 = unsafe { nil }
	center_sin        &f32 = unsafe { nil }
	d_page_scores     &f32 = unsafe { nil }
	n_raw             i32
	n_bg              i32
	tau_bg            f32
	c_max             f32
}

pub fn dispatch_fused_quant_exl3(args &FusedQuantExl3Args, stream cuda.Stream) int {
	if args.mode <= 0 {
		return 0
	}
	match args.mode {
		1 {
			if args.trellis_states != unsafe { nil } && args.x_f16 != unsafe { nil }
				&& args.out_f16 != unsafe { nil } && args.batch_size > 0 && args.m_dim > 0
				&& args.k_dim > 0 {
				return cuda.exl3_bias_trick_gemv_f16(args.trellis_states, args.x_f16, args.suh_f16, args.svh_f16, args.out_f16, args.batch_size, args.m_dim, args.k_dim, args.global_scale, stream)
			}
		}
		2 {
			if args.trellis_table != unsafe { nil } && args.token_ids != unsafe { nil }
				&& args.out_f16 != unsafe { nil } && args.num_tokens > 0 && args.vocab_size > 0
				&& args.dim > 0 {
				return cuda.ple_row_trellis_lookup_f16(args.trellis_table, args.token_ids, args.suh_f16, args.svh_f16, args.out_f16, args.num_tokens, args.vocab_size, args.dim, args.bits_per_weight, args.codebook_id, stream)
			}
		}
		3 {
			if args.x_f16 != unsafe { nil } && args.residual_f16 != unsafe { nil }
				&& args.gamma_f16 != unsafe { nil } && args.residual_out_f16 != unsafe { nil }
				&& args.out_nvfp4 != unsafe { nil } && args.out_scales != unsafe { nil }
				&& args.rows > 0 && args.cols > 0 {
				return cuda.fused_res_rmsnorm_had128_nvfp4_f16(args.x_f16, args.residual_f16, args.gamma_f16, args.residual_out_f16, args.out_nvfp4, args.out_scales, args.rows, args.cols, args.eps, args.global_scale, stream)
			}
		}
		4 {
			if args.x_f16 != unsafe { nil } && args.out_fp8 != unsafe { nil }
				&& args.out_ue8m0 != unsafe { nil } && args.rows > 0 && args.cols > 0 {
				return cuda.quant_ue8m0x2_fp8_branchless_f16(args.x_f16, args.out_fp8, args.out_ue8m0, args.rows, args.cols, args.round_mode, args.force_branchless, stream)
			}
		}
		5 {
			if args.src_bytes != unsafe { nil } && args.out_f16 != unsafe { nil }
				&& args.num_elems > 0 {
				return cuda.micro_dequant_f16(args.src_bytes, args.out_f16, args.num_elems, args.dequant_mode, args.scale, stream)
			}
		}
		else {}
	}
	return 0
}

pub fn dispatch_fused_moe_gdn_lru(args &FusedMoeGdnLruArgs, stream cuda.Stream) int {
	if args.mode <= 0 {
		return 0
	}
	match args.mode {
		1 {
			if args.out_prev_limit != unsafe { nil } && args.out_new_limit != unsafe { nil } {
				return cuda.cuda_enforce_zero_stack_limit(args.kernel_func, args.out_prev_limit, args.out_new_limit, args.out_local_bytes)
			}
		}
		2 {
			if args.expert_slot != unsafe { nil } && args.slot_expert != unsafe { nil }
				&& args.slot_stamp != unsafe { nil } && args.clock_dev != unsafe { nil }
				&& args.req_experts != unsafe { nil } && args.out_slots != unsafe { nil }
				&& args.out_miss_experts != unsafe { nil } && args.out_miss_slots != unsafe { nil }
				&& args.out_miss_count != unsafe { nil } && args.num_experts > 0
				&& args.num_slots > 0 && args.num_req > 0 {
				return cuda.moe_gpu_lru_cache_update(args.expert_slot, args.slot_expert, args.slot_stamp, args.clock_dev, args.req_experts, args.out_slots, args.out_miss_experts, args.out_miss_slots, args.out_miss_count, args.num_experts, args.num_slots, args.num_req, stream)
			}
		}
		3 {
			if args.q != unsafe { nil } && args.k != unsafe { nil } && args.v != unsafe { nil }
				&& args.a_raw != unsafe { nil } && args.b_raw != unsafe { nil }
				&& args.a_log != unsafe { nil } && args.dt_bias != unsafe { nil }
				&& args.state != unsafe { nil } && args.out != unsafe { nil }
				&& args.num_heads > 0 && args.d_k > 0 && args.d_v > 0 {
				return cuda.gdn_fused_gate_m1_f32(args.q, args.k, args.v, args.a_raw, args.b_raw, args.a_log, args.dt_bias, args.state, args.out, args.num_heads, args.d_k, args.d_v, args.l2_norm, args.eps, stream)
			}
		}
		4 {
			if args.x != unsafe { nil } && args.k != unsafe { nil } && args.g_nat != unsafe { nil }
				&& args.gc_log2_scratch != unsafe { nil } && args.a_out != unsafe { nil }
				&& args.batch_heads > 0 && args.chunk_len > 0 && args.d_k > 0 {
				return cuda.exp2_anchor_wy_f32(args.x, args.k, args.g_nat, args.gc_log2_scratch, args.a_out, args.batch_heads, args.chunk_len, args.d_k, stream)
			}
		}
		else {}
	}
	return 0
}

pub fn dispatch_fused_norm_lora_gumbel(args &FusedNormLoraGumbelArgs, stream cuda.Stream) int {
	if args.mode <= 0 {
		return 0
	}
	match args.mode {
		1 {
			if args.x != unsafe { nil } && args.w_folded != unsafe { nil }
				&& args.d_workspace != unsafe { nil } && args.y != unsafe { nil }
				&& args.rows > 0 && args.k_dim > 0 && args.n_dim > 0 && args.split_k > 0 {
				return cuda.folded_rmsnorm_splitk_add_f16(args.x, args.w_folded, args.residual, args.d_workspace, args.d_dep_counter, args.d_done_counter, args.y, args.rows, args.k_dim, args.n_dim, args.split_k, args.dep_target, args.epoch, args.eps, stream)
			}
		}
		2 {
			if args.d_counter != unsafe { nil } && args.d_status_out != unsafe { nil }
				&& args.d_observed_out != unsafe { nil } {
				return cuda.sys_acquire_spin_wait_u64(args.d_counter, args.target_val, args.max_spins, args.d_status_out, args.d_observed_out, stream)
			}
		}
		3 {
			if args.x != unsafe { nil } && args.a_stacked != unsafe { nil }
				&& args.b_packed != unsafe { nil } && args.d_rank_off != unsafe { nil }
				&& args.d_rank_len != unsafe { nil } && args.d_out_off != unsafe { nil }
				&& args.d_out_len != unsafe { nil } && args.d_b_off != unsafe { nil }
				&& args.d_slice_scales != unsafe { nil } && args.d_mid_f32 != unsafe { nil }
				&& args.y != unsafe { nil } && args.rows > 0 && args.in_dim > 0
				&& args.total_out_dim > 0 && args.num_slices > 0 {
				return cuda.lora_stacked_sibling_blockdiag_f16(args.x, args.a_stacked, args.b_packed, args.d_rank_off, args.d_rank_len, args.d_out_off, args.d_out_len, args.d_b_off, args.d_slice_scales, args.d_mid_f32, args.y, args.rows, args.in_dim, args.total_out_dim, args.total_rank, args.num_slices, args.global_scale, args.bypass_flag, stream)
			}
		}
		4 {
			if args.logits != unsafe { nil } && args.d_out_tokens != unsafe { nil }
				&& args.batch_size > 0 && args.vocab_size > 0 {
				return cuda.shared_gumbel_couple_sample_f32(args.logits, args.d_out_tokens, args.d_out_scores, args.batch_size, args.vocab_size, args.temperature, args.seed, args.base_counter, stream)
			}
		}
		5 {
			if args.x != unsafe { nil } && args.w_codes_3b != unsafe { nil }
				&& args.w_scales_f16 != unsafe { nil } && args.w_zeros_f16 != unsafe { nil }
				&& args.logits_f32 != unsafe { nil } && args.rows > 0 && args.vocab_size > 0
				&& args.k_dim > 0 {
				return cuda.lmhead_3bit_mma_f16(args.x, args.w_codes_3b, args.w_scales_f16, args.w_zeros_f16, args.logits_f32, args.rows, args.vocab_size, args.k_dim, stream)
			}
		}
		6 {
			if args.x != unsafe { nil } && args.y != unsafe { nil } && args.num_chunks > 0 {
				return cuda.fwht128_nosmem_swizzle_f16(args.x, args.scale_in, args.y, args.num_chunks, args.swizzle_out, stream)
			}
		}
		7 {
			if args.qkv_packed != unsafe { nil } && args.a_raw_f16 != unsafe { nil }
				&& args.b_raw_f16 != unsafe { nil } && args.a_log != unsafe { nil }
				&& args.dt_bias != unsafe { nil } && args.q_out != unsafe { nil }
				&& args.k_out != unsafe { nil } && args.v_out != unsafe { nil }
				&& args.g_out != unsafe { nil } && args.beta_out != unsafe { nil }
				&& args.rows > 0 && args.num_heads > 0 && args.head_dim > 0 && args.val_dim > 0 {
				return cuda.gdn_compact_decode_prep_f16(args.qkv_packed, args.a_raw_f16, args.b_raw_f16, args.a_log, args.dt_bias, args.q_out, args.k_out, args.v_out, args.g_out, args.beta_out, args.rows, args.num_heads, args.head_dim, args.val_dim, args.eps, stream)
			}
		}
		8 {
			if args.a_f32 != unsafe { nil } && args.b_f32 != unsafe { nil }
				&& args.out_f32 != unsafe { nil } && args.rows > 0 && args.n_dim > 0
				&& args.k_dim > 0 {
				return cuda.compensated_bf16_pair_dot_f32(args.a_f32, args.b_f32, args.out_f32, args.rows, args.n_dim, args.k_dim, stream)
			}
		}
		else {}
	}
	return 0
}

pub fn dispatch_fused_cumulant_trie(args &FusedCumulantTrieArgs, stream cuda.Stream) int {
	if args.mode <= 0 {
		return 0
	}
	match args.mode {
		1 {
			if args.d_root_tokens != unsafe { nil } && args.d_candidates != unsafe { nil }
				&& args.d_out_tokens != unsafe { nil } && args.d_out_parents != unsafe { nil }
				&& args.d_out_mask != unsafe { nil } && args.d_out_valid_count != unsafe { nil }
				&& args.batch_size > 0 && args.num_cands > 0 && args.depth_k > 0
				&& args.tree_width > 0 {
				return cuda.gpu_sort_verify_trie_u32(args.d_root_tokens, args.d_candidates, args.d_out_tokens, args.d_out_parents, args.d_out_mask, args.d_out_valid_count, args.batch_size, args.num_cands, args.depth_k, args.tree_width, stream)
			}
		}
		2 {
			if args.q != unsafe { nil } && args.k != unsafe { nil } && args.v != unsafe { nil }
				&& args.out != unsafe { nil } && args.bsz > 0 && args.seqlen_q > 0
				&& args.seqlen_k > 0 && args.num_q_heads > 0 && args.num_kv_heads > 0
				&& args.head_dim > 0 {
				return cuda.fa2_bias_ssmax_f16(args.q, args.k, args.v, args.key_bias, args.ssmax_sigma, args.d_orig_pos, args.d_kept_pos, args.out, args.bsz, args.seqlen_q, args.seqlen_k, args.num_q_heads, args.num_kv_heads, args.head_dim, args.sm_scale, args.causal, args.ssmax_enabled, stream)
			}
		}
		3 {
			if args.q != unsafe { nil } && args.out != unsafe { nil } && args.bsz > 0
				&& args.num_q_heads > 0 && args.num_kv_heads > 0 && args.head_dim > 0 {
				return cuda.cumulant_hull_attn_f16(args.q, args.k_raw, args.v_raw, args.k_bg_mean, args.v_bg_mean, args.k_bg_var, args.bg_n_eff, args.bg_excluded, args.k_bg_peak, args.v_bg_peak, args.k_rel, args.k_dc_mean, args.psi_cos, args.psi_sin, args.center_cos, args.center_sin, args.out, args.d_page_scores, args.bsz, args.n_raw, args.n_bg, args.num_q_heads, args.num_kv_heads, args.head_dim, args.sm_scale, args.tau_bg, args.c_max, stream)
			}
		}
		else {}
	}
	return 0
}

// fused_ops_step_dispatch provides the live, runtime-gated fused-kernel dispatch hook
// invoked from forward_step. Default unarmed descriptors are zero-cost no-ops
// so default decode/prefill/vision paths remain unchanged unless explicitly armed.
pub fn (m &Qwen4ExpModel) fused_ops_step_dispatch(rows int, seq_len int, is_prefill bool, dry_run bool) {
	if dry_run || rows <= 0 || !cuda.is_cuda_enabled() {
		return
	}
	dims := m.model_dims()
	quant_mode := if m.cfg.kv_codec == 'fused_exl3_quant' { 1 } else { 0 }
	moe_lru_mode := if m.cfg.kv_codec == 'fused_moe_lru' { 1 } else { 0 }
	lora_mode := if m.cfg.lora_spec.len > 0 && m.cfg.kv_codec == 'fused_norm_lora' { 1 } else { 0 }
	trie_mode := if !is_prefill && seq_len > 0 && m.cfg.kv_codec == 'fused_cumulant_trie' { 1 } else { 0 }
	_ = dispatch_fused_quant_exl3(&FusedQuantExl3Args{
		mode:         quant_mode
		token_ids:    m.act.d_token_ids
		x_f16:        m.act.normed
		residual_f16: m.act.residual
		out_f16:      m.act.hidden
	}, m.streams.compute)
	_ = dispatch_fused_moe_gdn_lru(&FusedMoeGdnLruArgs{
		mode:        moe_lru_mode
		req_experts: m.act.d_expert_ids
	}, m.streams.compute)
	_ = dispatch_fused_norm_lora_gumbel(&FusedNormLoraGumbelArgs{
		mode:     lora_mode
		x:        m.act.normed
		residual: m.act.residual
		y:        m.act.hidden
		rows:     i32(rows)
		k_dim:    i32(dims.hidden_dim)
		n_dim:    i32(dims.hidden_dim)
	}, m.streams.compute)
	_ = dispatch_fused_cumulant_trie(&FusedCumulantTrieArgs{
		mode:       trie_mode
		batch_size: i32(rows)
	}, m.streams.compute)
}
