module model

import cuda

pub struct SynthKvDispatchArgs {
pub mut:
	mode           int
	k_in           &f32 = unsafe { nil }
	v_in           &f32 = unsafe { nil }
	pos_in         &i32 = unsafe { nil }
	k_out          &f32 = unsafe { nil }
	v_out          &f32 = unsafe { nil }
	attn_bias_out  &f32 = unsafe { nil }
	out_pos        &i32 = unsafe { nil }
	scratch        voidptr
	scratch_bytes  u64
	k_inout        &f32 = unsafe { nil }
	codes_i8       &i8  = unsafe { nil }
	scales_f32     &f32 = unsafe { nil }
	k4_buf         &u8  = unsafe { nil }
	k_scale        &f32 = unsafe { nil }
	k_zp           &f32 = unsafe { nil }
	v2_buf         &u8  = unsafe { nil }
	v_scale        &f32 = unsafe { nil }
	v_zp           &f32 = unsafe { nil }
	col_scale      &f32 = unsafe { nil }
	q_in           &f32 = unsafe { nil }
	req_row_ptr    &i32 = unsafe { nil }
	seq_len_ptr    &i32 = unsafe { nil }
	out_f32        &f32 = unsafe { nil }
	vt_out         &u8  = unsafe { nil }
	page_data      &u8  = unsafe { nil }
	out_hashes     &u64 = unsafe { nil }
	scratch_u64    &u64 = unsafe { nil }
	num_heads      i32
	seq_len        i32
	target_len     i32
	head_dim       i32
	delta_pos      i32
	num_rows       i32
	dim            i32
	num_queries    i32
	num_reqs       i32
	max_seq_len    i32
	start_pos      i32
	num_tokens     i32
	num_pages      i32
	page_bytes     u64
	layer_id       u32
	head_id        u32
	base_page_idx  u32
	kv_tag         u32
	dtype_tag      u32
	blocks_per_pg  i32
	rope_theta     f32 = f32(10000.0)
	bias_alpha     f32 = f32(1.0)
	bias_max       f32 = f32(4.0)
	sharpen_gamma  f32 = f32(0.5)
	sm_scale       f32 = f32(0.125)
}

pub struct SynthGdnOpsDispatchArgs {
pub mut:
	mode            int
	q               &f32 = unsafe { nil }
	k               &f32 = unsafe { nil }
	v               &f32 = unsafe { nil }
	beta            &f32 = unsafe { nil }
	g               &f32 = unsafe { nil }
	state           &f32 = unsafe { nil }
	w_out           &f32 = unsafe { nil }
	u_out           &f32 = unsafe { nil }
	x               &f32 = unsafe { nil }
	conv_w          &f32 = unsafe { nil }
	conv_b          &f32 = unsafe { nil }
	conv_state      &f32 = unsafe { nil }
	norm_w          &f32 = unsafe { nil }
	ref_buf         &f32 = unsafe { nil }
	gate            &f32 = unsafe { nil }
	up              &f32 = unsafe { nil }
	row_scale       &f32 = unsafe { nil }
	residual        &f32 = unsafe { nil }
	steer_vec       &f32 = unsafe { nil }
	row_gate        &f32 = unsafe { nil }
	scores          &f32 = unsafe { nil }
	out_f32         &f32 = unsafe { nil }
	out_idx         &i32 = unsafe { nil }
	out_rows        &i32 = unsafe { nil }
	prefetch_ptr    voidptr
	prefetch_bytes  u64
	scratch         voidptr
	scratch_bytes   u64
	in_bf16         &u16  = unsafe { nil }
	out_bf16        &u16  = unsafe { nil }
	peer_buf        &u16  = unsafe { nil }
	peer_bufs       &&u16 = unsafe { nil }
	fault_flag      &i32  = unsafe { nil }
	fault_triggered &i32  = unsafe { nil }
	e4m3_in         &u8   = unsafe { nil }
	bsz             i32
	num_heads       i32
	num_k_heads     i32
	num_v_heads     i32
	seqlen          i32
	k_dim           i32
	v_dim           i32
	chunk_size      i32
	max_snaps       i32
	channels        i32
	apply_silu      i32
	rows            i32
	cols            i32
	dim             i32
	rank            i32
	tangential      i32
	layer_idx       i32
	band_start      i32
	band_end        i32
	n_elems         i32
	top_k           i32
	num_mats        i32
	valid_len       i32
	my_rank         i32
	world_size      i32
	step            i32
	num_elems_i64   i64
	eps             f32 = f32(1e-6)
	beta_scalar     f32 = f32(1.0)
	cap_ratio       f32
	default_scale   f32 = f32(1.0)
	shave_c         f32 = f32(4.0)
	alpha           f32 = f32(1.0)
	extra_scale     f32 = f32(1.0)
}

pub struct SynthGemvMoeDispatchArgs {
pub mut:
	mode              int
	w_bf16            voidptr
	x_bf16            voidptr
	w_qs              &u8  = unsafe { nil }
	w_q3              &u32 = unsafe { nil }
	w_d_f16           voidptr
	x_q8              &i8  = unsafe { nil }
	x_d_f32           &f32 = unsafe { nil }
	row_scales        &f32 = unsafe { nil }
	out_f32           &f32 = unsafe { nil }
	in_f32            &f32 = unsafe { nil }
	out_u8            &u8  = unsafe { nil }
	scales_u8         &u8  = unsafe { nil }
	scales_f16        voidptr
	out_f16           voidptr
	ranks_u64         &u64 = unsafe { nil }
	cdf_512           &u32 = unsafe { nil }
	out_i8            &i8  = unsafe { nil }
	expert_ids        &i32 = unsafe { nil }
	sorted_experts    &i32 = unsafe { nil }
	sorted_counts     &i32 = unsafe { nil }
	expert_offsets    &i32 = unsafe { nil }
	bucket_max        &i32 = unsafe { nil }
	num_active        &i32 = unsafe { nil }
	expert_counts     &i32 = unsafe { nil }
	heat_ema          &f32 = unsafe { nil }
	resident_mask     &u8  = unsafe { nil }
	last_swap_step    &i32 = unsafe { nil }
	out_evict_id      &i32 = unsafe { nil }
	out_promote_id    &i32 = unsafe { nil }
	out_swap_gain     &f32 = unsafe { nil }
	logits_f32        &f32 = unsafe { nil }
	out_temp_f32      &f32 = unsafe { nil }
	out_eff_k_f32     &f32 = unsafe { nil }
	out_probs_f32     &f32 = unsafe { nil }
	out_ids_i32       &i32 = unsafe { nil }
	out_weights_f32   &f32 = unsafe { nil }
	bsz               i32
	n_out             i32
	n_in              i32
	num_tokens        i32
	top_k             i32
	num_experts       i32
	current_step      i32
	min_steps         i32 = 32
	apply_swap        i32
	num_blocks        i32
	num_elems         i32
	renorm            i32 = 1
	decay             f32 = f32(0.95)
	min_gain          f32 = f32(0.02)
	k_target          f32 = f32(4.0)
}

pub fn dispatch_synth_kv(args SynthKvDispatchArgs, stream cuda.Stream) int {
	if args.mode <= 0 {
		return 0
	}
	match args.mode {
		1 {
			req_bytes := cuda.kv_compact_prerope_scratch_bytes(args.num_heads, args.seq_len,
				args.head_dim)
			if req_bytes > 0 && args.scratch_bytes >= req_bytes && args.k_in != unsafe { nil }
				&& args.v_in != unsafe { nil } && args.k_out != unsafe { nil }
				&& args.v_out != unsafe { nil } && args.attn_bias_out != unsafe { nil }
				&& args.out_pos != unsafe { nil } && args.scratch != unsafe { nil } {
				return cuda.kv_compact_prerope_f32(args.k_in, args.v_in, args.pos_in, args.k_out,
					args.v_out, args.attn_bias_out, args.out_pos, args.scratch, args.scratch_bytes,
					args.num_heads, args.seq_len, args.target_len, args.head_dim, args.rope_theta,
					args.bias_alpha, args.bias_max, args.sharpen_gamma, stream)
			}
		}
		2 {
			if args.k_inout != unsafe { nil } && args.num_heads > 0 && args.seq_len > 0
				&& args.head_dim > 0 {
				return cuda.kv_shift_rope_f32(args.k_inout, args.num_heads, args.seq_len,
					args.head_dim, args.delta_pos, args.rope_theta, stream)
			}
		}
		3 {
			if args.k_in != unsafe { nil } && args.codes_i8 != unsafe { nil }
				&& args.scales_f32 != unsafe { nil } && args.num_rows > 0 && args.dim >= 4 {
				return cuda.kv_trellis_encode_i8(args.k_in, args.codes_i8, args.scales_f32,
					args.num_rows, args.dim, stream)
			}
		}
		4 {
			if args.codes_i8 != unsafe { nil } && args.scales_f32 != unsafe { nil }
				&& args.out_f32 != unsafe { nil } && args.num_rows > 0 && args.dim >= 4 {
				return cuda.kv_trellis_decode_f32(args.codes_i8, args.scales_f32, args.out_f32,
					args.num_rows, args.dim, stream)
			}
		}
		5 {
			req_bytes := cuda.kv_varbal_quant_scratch_bytes(args.num_heads, args.seq_len,
				args.head_dim)
			if req_bytes > 0 && args.scratch_bytes >= req_bytes && args.k_in != unsafe { nil }
				&& args.v_in != unsafe { nil } && args.k4_buf != unsafe { nil }
				&& args.k_scale != unsafe { nil } && args.k_zp != unsafe { nil }
				&& args.v2_buf != unsafe { nil } && args.v_scale != unsafe { nil }
				&& args.v_zp != unsafe { nil } && args.col_scale != unsafe { nil }
				&& args.scratch != unsafe { nil } {
				return cuda.kv_varbal_quant_k4v2(args.k_in, args.v_in, args.k4_buf, args.k_scale,
					args.k_zp, args.v2_buf, args.v_scale, args.v_zp, args.col_scale, args.scratch,
					args.scratch_bytes, args.num_heads, args.seq_len, args.head_dim, stream)
			}
		}
		6 {
			if args.q_in != unsafe { nil } && args.k4_buf != unsafe { nil }
				&& args.k_scale != unsafe { nil } && args.k_zp != unsafe { nil }
				&& args.v2_buf != unsafe { nil } && args.v_scale != unsafe { nil }
				&& args.v_zp != unsafe { nil } && args.col_scale != unsafe { nil }
				&& args.req_row_ptr != unsafe { nil } && args.seq_len_ptr != unsafe { nil }
				&& args.out_f32 != unsafe { nil } && args.num_queries > 0 && args.num_reqs > 0 {
				return cuda.kv_varbal_decode_indirect_f32(args.q_in, args.k4_buf, args.k_scale,
					args.k_zp, args.v2_buf, args.v_scale, args.v_zp, args.col_scale,
					args.req_row_ptr, args.seq_len_ptr, args.out_f32, args.num_queries,
					args.num_reqs, args.num_heads, args.max_seq_len, args.head_dim, args.sm_scale,
					stream)
			}
		}
		7 {
			if args.v_in != unsafe { nil } && args.v_scale != unsafe { nil }
				&& args.v_zp != unsafe { nil } && args.vt_out != unsafe { nil }
				&& args.num_heads > 0 && args.head_dim > 0 && args.num_tokens > 0 {
				return cuda.kv_write_vt_nibble_paired(args.v_in, args.v_scale, args.v_zp,
					args.vt_out, args.num_heads, args.head_dim, args.max_seq_len, args.start_pos,
					args.num_tokens, stream)
			}
		}
		8 {
			if args.page_data != unsafe { nil } && args.out_hashes != unsafe { nil }
				&& args.num_pages > 0 && args.page_bytes > 0 {
				return cuda.kv_page_xor_xxhash64(args.page_data, args.out_hashes, args.scratch_u64,
					args.num_pages, args.page_bytes, args.layer_id, args.head_id,
					args.base_page_idx, args.kv_tag, args.dtype_tag, args.blocks_per_pg, stream)
			}
		}
		else {}
	}
	return 0
}

pub fn dispatch_synth_gdn_ops(args SynthGdnOpsDispatchArgs, stream cuda.Stream) int {
	if args.mode <= 0 {
		return 0
	}
	match args.mode {
		1 {
			if args.k != unsafe { nil } && args.v != unsafe { nil } && args.beta != unsafe { nil }
				&& args.g != unsafe { nil } && args.w_out != unsafe { nil }
				&& args.u_out != unsafe { nil } && args.bsz > 0 && args.num_heads > 0
				&& args.seqlen > 0 {
				return cuda.gdn_prepare_wy_wu_smem_f32(args.k, args.v, args.beta, args.g,
					args.w_out, args.u_out, args.bsz, args.num_heads, args.seqlen, args.k_dim,
					args.v_dim, args.chunk_size, stream)
			}
		}
		2 {
			if args.q != unsafe { nil } && args.k != unsafe { nil } && args.v != unsafe { nil }
				&& args.g != unsafe { nil } && args.beta != unsafe { nil }
				&& args.state != unsafe { nil } && args.out_f32 != unsafe { nil } && args.bsz > 0 {
				return cuda.gdn_decode_transposed_f32(args.q, args.k, args.v, args.g, args.beta,
					args.state, args.out_f32, args.bsz, args.num_k_heads, args.num_v_heads,
					args.k_dim, args.v_dim, stream)
			}
		}
		3 {
			if args.x != unsafe { nil } && args.conv_w != unsafe { nil }
				&& args.conv_state != unsafe { nil } && args.out_f32 != unsafe { nil }
				&& args.bsz > 0 && args.channels > 0 {
				return cuda.conv_rmsnorm_piggyback_f32(args.x, args.conv_w, args.conv_b,
					args.conv_state, args.norm_w, args.out_f32, args.prefetch_ptr,
					args.prefetch_bytes, args.bsz, args.channels, args.apply_silu, args.eps,
					stream)
			}
		}
		4 {
			if args.x != unsafe { nil } && args.q != unsafe { nil } && args.out_f32 != unsafe { nil }
				&& args.rows > 0 && args.dim > 0 && args.rank > 0 {
				return cuda.subspace_project_f32(args.x, args.q, args.ref_buf, args.out_f32,
					args.rows, args.dim, args.rank, args.beta_scalar, args.tangential,
					args.cap_ratio, stream)
			}
		}
		5 {
			if args.gate != unsafe { nil } && args.up != unsafe { nil }
				&& args.out_f32 != unsafe { nil } && args.rows > 0 && args.cols > 0 {
				return cuda.swiglu_zshave_f32(args.gate, args.up, args.row_scale, args.out_f32,
					args.rows, args.cols, args.default_scale, args.shave_c, stream)
			}
		}
		6 {
			if args.residual != unsafe { nil } && args.steer_vec != unsafe { nil }
				&& args.out_f32 != unsafe { nil } && args.rows > 0 && args.dim > 0 {
				return cuda.residual_steer_add_f32(args.residual, args.steer_vec, args.row_gate,
					args.out_f32, args.rows, args.dim, args.layer_idx, args.band_start,
					args.band_end, args.alpha, stream)
			}
		}
		7 {
			req_bytes := cuda.hist_topk_scratch_bytes(args.rows, args.n_elems, args.top_k)
			if args.scores != unsafe { nil } && args.out_f32 != unsafe { nil }
				&& args.out_idx != unsafe { nil } && args.rows > 0 && args.n_elems > 0
				&& args.top_k > 0 && (req_bytes == 0 || args.scratch_bytes >= req_bytes) {
				return cuda.hist_topk_f32(args.scores, args.out_f32, args.out_idx, args.scratch,
					args.scratch_bytes, args.rows, args.n_elems, args.top_k, stream)
			}
		}
		8 {
			if args.x != unsafe { nil } && args.out_f32 != unsafe { nil } && args.num_mats > 0
				&& args.valid_len > 0 {
				return cuda.gdn_neumann_inv64_f32(args.x, args.out_f32, args.num_mats,
					args.valid_len, stream)
			}
		}
		9 {
			if args.state != unsafe { nil } && args.k != unsafe { nil } && args.v != unsafe { nil }
				&& args.g != unsafe { nil } && args.out_rows != unsafe { nil }
				&& args.out_f32 != unsafe { nil } && args.bsz > 0 && args.num_heads > 0
				&& args.seqlen > 0 && args.max_snaps > 0 {
				return cuda.gdn_sparse_state_snap_f32(args.state, args.k, args.v, args.g,
					args.out_rows, args.out_f32, args.bsz, args.num_heads, args.seqlen, args.k_dim,
					args.v_dim, args.chunk_size, args.max_snaps, stream)
			}
		}
		10 {
			if args.peer_buf != unsafe { nil } && args.world_size > 0 && args.n_elems > 0 {
				return cuda.tp_lamport_init_buf_bf16(args.peer_buf, args.world_size, args.n_elems,
					stream)
			}
		}
		11 {
			if args.in_bf16 != unsafe { nil } && args.out_bf16 != unsafe { nil }
				&& args.peer_bufs != unsafe { nil } && args.world_size > 0 && args.n_elems > 0 {
				return cuda.tp_lamport_allreduce_bf16(args.in_bf16, args.out_bf16, args.peer_bufs,
					args.fault_flag, args.fault_triggered, args.my_rank, args.world_size,
					args.n_elems, args.step, stream)
			}
		}
		12 {
			if args.e4m3_in != unsafe { nil } && args.out_f32 != unsafe { nil }
				&& args.num_elems_i64 > 0 {
				return cuda.e4m3x4_to_f32(args.e4m3_in, args.out_f32, args.num_elems_i64,
					args.extra_scale, stream)
			}
		}
		else {}
	}
	return 0
}

pub fn dispatch_synth_gemv_moe(args SynthGemvMoeDispatchArgs, stream cuda.Stream) int {
	if args.mode <= 0 {
		return 0
	}
	match args.mode {
		1 {
			if args.w_bf16 != unsafe { nil } && args.x_bf16 != unsafe { nil }
				&& args.out_f32 != unsafe { nil } && args.bsz > 0 && args.n_out > 0 && args.n_in > 0 {
				return cuda.gemv_shortk_subwarp_f32(args.w_bf16, args.x_bf16, args.out_f32,
					args.bsz, args.n_out, args.n_in, stream)
			}
		}
		2 {
			if args.w_qs != unsafe { nil } && args.w_d_f16 != unsafe { nil }
				&& args.x_q8 != unsafe { nil } && args.x_d_f32 != unsafe { nil }
				&& args.out_f32 != unsafe { nil } && args.bsz > 0 && args.n_out > 0 && args.n_in > 0 {
				return cuda.gemv_q4_soa_dp4a_f32(args.w_qs, args.w_d_f16, args.x_q8, args.x_d_f32,
					args.out_f32, args.bsz, args.n_out, args.n_in, stream)
			}
		}
		3 {
			if args.w_q3 != unsafe { nil } && args.w_d_f16 != unsafe { nil }
				&& args.x_q8 != unsafe { nil } && args.x_d_f32 != unsafe { nil }
				&& args.out_f32 != unsafe { nil } && args.bsz > 0 && args.n_out > 0 && args.n_in > 0 {
				return cuda.gemv_q3_soa_dp4a_f32(args.w_q3, args.w_d_f16, args.x_q8, args.x_d_f32,
					args.out_f32, args.bsz, args.n_out, args.n_in, stream)
			}
		}
		4 {
			if args.w_qs != unsafe { nil } && args.x_bf16 != unsafe { nil }
				&& args.out_f32 != unsafe { nil } && args.bsz > 0 && args.n_out > 0 && args.n_in > 0 {
				return cuda.gemv_ternary_bf16_f32(args.w_qs, args.row_scales, args.x_bf16,
					args.out_f32, args.bsz, args.n_out, args.n_in, stream)
			}
		}
		5 {
			if args.expert_ids != unsafe { nil } && args.sorted_experts != unsafe { nil }
				&& args.sorted_counts != unsafe { nil } && args.expert_offsets != unsafe { nil }
				&& args.bucket_max != unsafe { nil } && args.num_active != unsafe { nil }
				&& args.num_tokens > 0 && args.top_k > 0 && args.num_experts > 0 {
				return cuda.moe_bucket_sort_experts(args.expert_ids, args.sorted_experts,
					args.sorted_counts, args.expert_offsets, args.bucket_max, args.num_active,
					args.num_tokens, args.top_k, args.num_experts, stream)
			}
		}
		6 {
			if args.expert_counts != unsafe { nil } && args.heat_ema != unsafe { nil }
				&& args.resident_mask != unsafe { nil } && args.last_swap_step != unsafe { nil }
				&& args.out_evict_id != unsafe { nil } && args.out_promote_id != unsafe { nil }
				&& args.out_swap_gain != unsafe { nil } && args.num_experts > 0 {
				return cuda.moe_lru_heat_step(args.expert_counts, args.heat_ema, args.resident_mask,
					args.last_swap_step, args.out_evict_id, args.out_promote_id,
					args.out_swap_gain, args.num_experts, args.current_step, args.decay,
					args.min_gain, args.min_steps, args.apply_swap, stream)
			}
		}
		7 {
			if args.w_qs != unsafe { nil } && args.scales_u8 != unsafe { nil }
				&& args.out_f32 != unsafe { nil } && args.num_blocks > 0 {
				return cuda.mxfp4_e2m1_e8m0_decode_f32(args.w_qs, args.scales_u8, args.out_f32,
					args.num_blocks, stream)
			}
		}
		8 {
			if args.w_qs != unsafe { nil } && args.out_f16 != unsafe { nil } && args.num_elems > 0 {
				return cuda.nvfp4_decode16_f16(args.w_qs, args.scales_f16, args.out_f16,
					args.num_elems, stream)
			}
		}
		9 {
			if args.w_qs != unsafe { nil } && args.scales_u8 != unsafe { nil }
				&& args.out_f16 != unsafe { nil } && args.num_blocks > 0 {
				return cuda.mxfp8_decode_bf16(args.w_qs, args.scales_u8, args.out_f16,
					args.num_blocks, stream)
			}
		}
		10 {
			if args.in_f32 != unsafe { nil } && args.out_f32 != unsafe { nil } && args.num_elems > 0 {
				return cuda.div_cap_25_f32(args.in_f32, args.out_f32, args.num_elems, stream)
			}
		}
		11 {
			if args.w_qs != unsafe { nil } && args.w_d_f16 != unsafe { nil }
				&& args.x_q8 != unsafe { nil } && args.x_d_f32 != unsafe { nil }
				&& args.out_f32 != unsafe { nil } && args.bsz > 0 && args.n_out > 0 && args.n_in > 0 {
				return cuda.mmq_q4_soa_smem9_f32(args.w_qs, args.w_d_f16, args.x_q8, args.x_d_f32,
					args.out_f32, args.bsz, args.n_out, args.n_in, stream)
			}
		}
		12 {
			if args.ranks_u64 != unsafe { nil } && args.out_i8 != unsafe { nil }
				&& args.num_blocks > 0 {
				return cuda.lattice16_unrank_i8(args.ranks_u64, args.cdf_512, args.out_i8,
					args.num_blocks, stream)
			}
		}
		13 {
			if args.logits_f32 != unsafe { nil } && args.num_tokens > 0 && args.num_experts > 0 {
				return cuda.moe_entropy_temp_route_f32(args.logits_f32, args.out_temp_f32,
					args.out_eff_k_f32, args.out_probs_f32, args.num_tokens, args.num_experts,
					args.k_target, stream)
			}
		}
		14 {
			if args.logits_f32 != unsafe { nil } && args.out_ids_i32 != unsafe { nil }
				&& args.out_weights_f32 != unsafe { nil } && args.num_tokens > 0
				&& args.num_experts >= 8 {
				return cuda.moe_warp_top8_f32(args.logits_f32, args.out_ids_i32,
					args.out_weights_f32, args.num_tokens, args.num_experts, args.renorm, stream)
			}
		}
		15 {
			if args.in_f32 != unsafe { nil } && args.out_u8 != unsafe { nil } && args.num_elems > 0 {
				return cuda.quant_e2m1_branchless_u8(args.in_f32, args.out_u8, args.num_elems,
					stream)
			}
		}
		else {}
	}
	return 0
}

// synth_kernels_step_dispatch provides the live, runtime-gated dispatch hook
// invoked from forward_step for synthesized KV, GDN/ops, and GEMV/MoE paths.
pub fn (m &Qwen4ExpModel) synth_kernels_step_dispatch(rows int, seq_len int, is_prefill bool, dry_run bool) {
	if dry_run || rows <= 0 || !cuda.is_cuda_enabled() {
		return
	}
	dims := m.model_dims()
	kv_mode := if m.cfg.kv_codec == 'synth_prerope_compact' {
		1
	} else if m.cfg.kv_codec == 'synth_varbal_k4v2' && !is_prefill {
		6
	} else {
		0
	}
	_ = dispatch_synth_kv(SynthKvDispatchArgs{
		mode:      kv_mode
		num_heads: i32(dims.num_kv_heads)
		seq_len:   i32(seq_len)
		head_dim:  i32(dims.head_dim)
	}, m.streams.compute)
	gdn_mode := if m.cfg.kv_codec == 'synth_gdn_wy' && is_prefill { 1 } else { 0 }
	_ = dispatch_synth_gdn_ops(SynthGdnOpsDispatchArgs{
		mode:      gdn_mode
		bsz:       i32(rows)
		num_heads: i32(dims.num_q_heads)
		seqlen:    i32(seq_len)
		k_dim:     i32(dims.head_dim)
		v_dim:     i32(dims.head_dim)
	}, m.streams.compute)
	gm_mode := if m.cfg.kv_codec == 'synth_gemv_shortk' && !is_prefill { 1 } else { 0 }
	_ = dispatch_synth_gemv_moe(SynthGemvMoeDispatchArgs{
		mode:  gm_mode
		bsz:   i32(rows)
		n_out: i32(dims.hidden_dim)
		n_in:  i32(dims.hidden_dim)
	}, m.streams.compute)
}
