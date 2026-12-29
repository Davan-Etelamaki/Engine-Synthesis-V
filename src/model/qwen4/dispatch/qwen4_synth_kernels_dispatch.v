module dispatch

import cuda
import model.qwen4.infra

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

pub fn dispatch_synth_kv(args &SynthKvDispatchArgs, stream cuda.Stream) int {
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

pub fn dispatch_synth_gdn_ops(args &SynthGdnOpsDispatchArgs, stream cuda.Stream) int {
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

pub fn dispatch_synth_gemv_moe(args &SynthGemvMoeDispatchArgs, stream cuda.Stream) int {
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

struct SynthScratchBump {
	base u64
	cap  u64
mut:
	off u64
}

fn synth_align256(bytes u64) !u64 {
	if bytes == 0 {
		return error('synth scratch allocation size must be > 0')
	}
	aligned := (bytes + 255) & ~u64(255)
	if aligned < bytes {
		return error('synth scratch size overflow: ${bytes}')
	}
	return aligned
}

fn new_synth_scratch_bump(ptr voidptr, cap u64) !SynthScratchBump {
	if ptr == unsafe { nil } || cap == 0 {
		return error('synth scratch buffer is nil or zero-capacity')
	}
	return SynthScratchBump{
		base: u64(ptr)
		cap:  cap
		off:  0
	}
}

fn (mut b SynthScratchBump) alloc(bytes u64) !voidptr {
	aligned := synth_align256(bytes)!
	if b.off > b.cap || aligned > b.cap - b.off {
		avail := if b.cap >= b.off { b.cap - b.off } else { u64(0) }
		return error('synth scratch capacity exceeded: need=${aligned} avail=${avail} cap=${b.cap}')
	}
	ptr := unsafe { voidptr(b.base + b.off) }
	b.off += aligned
	return ptr
}

fn (b &SynthScratchBump) remaining() (voidptr, u64) {
	if b.off >= b.cap {
		return unsafe { nil }, 0
	}
	return unsafe { voidptr(b.base + b.off) }, b.cap - b.off
}

fn synth_cast_f16_to_f32_checked(src voidptr, dst &f32, elems int, stream cuda.Stream, label string) ! {
	if src == unsafe { nil } || dst == unsafe { nil } || elems <= 0 {
		return error('${label}: invalid f16->f32 cast args (elems=${elems})')
	}
	rc := cuda.cast_f16_to_f32(src, dst, i32(elems), stream)
	if rc != 0 {
		return error('${label}: cast_f16_to_f32 failed rc=${rc}')
	}
}

fn synth_check_src_cap(elems int, elem_bytes u64, cap u64, label string) ! {
	if elems <= 0 || elem_bytes == 0 {
		return error('${label}: invalid source size (elems=${elems})')
	}
	need := u64(elems) * elem_bytes
	if need > cap {
		return error('${label}: source buffer capacity exceeded (need=${need} B > cap=${cap} B)')
	}
}

fn synth_cast_f16_to_bf16_checked(src voidptr, dst voidptr, elems int, stream cuda.Stream, label string) ! {
	if src == unsafe { nil } || dst == unsafe { nil } || elems <= 0 {
		return error('${label}: invalid f16->bf16 cast args (elems=${elems})')
	}
	rc := cuda.vision_f16_to_bf16(dst, src, elems, stream)
	if rc != 0 {
		return error('${label}: vision_f16_to_bf16 failed rc=${rc}')
	}
}

// synth_kernels_step_dispatch provides the live, runtime-gated dispatch hook
// invoked from forward_step for synthesized KV, GDN/ops, and GEMV/MoE paths.
// Default production codecs (empty/'fp16'/'q8'/'nvfp4'/'aqua') exit on the
// first branch with zero overhead. When an explicit synth codec is active on
// live CUDA, FP16 activation buffers are converted into non-aliasing,
// bounds-checked FP32/BF16 scratch sub-slices inside act.moe_scratch (and
// shared_inter_buf/shared_out_buf when present), and errors fail closed.
pub fn synth_kernels_step_dispatch(ctx &DispatchCtx, rows int, seq_len int, is_prefill bool, dry_run bool) ! {
	if dry_run || rows <= 0 || !cuda.is_cuda_enabled() {
		return
	}
	codec := ctx.cfg.kv_codec
	if codec != 'varbal_k4v2' && codec != 'synth_varbal_k4v2' && codec != 'prerope_compact'
		&& codec != 'synth_prerope_compact' && codec != 'trellis_kv' && codec != 'synth_trellis_kv'
		&& codec != 'kv_page_integrity' && codec != 'synth_kv_integrity' && codec != 'gdn_wy'
		&& codec != 'synth_gdn_wy' && codec != 'gdn_neumann' && codec != 'synth_gdn_neumann'
		&& codec != 'subspace_steer' && codec != 'synth_subspace_steer' && codec != 'hist_topk'
		&& codec != 'synth_hist_topk' && codec != 'synth_gemv_shortk' && codec != 'synth_moe_top8'
		&& codec != 'synth_moe_bucket' {
		return
	}
	dims := ctx.dims
	stream := ctx.streams.compute
	layout := infra.act_arena_layout(ctx.act_region_size)
	eff_seq := if seq_len > 0 { seq_len } else { rows }
	kv_heads := if dims.num_kv_heads > 0 { dims.num_kv_heads } else { 1 }
	q_heads := if dims.num_q_heads > 0 { dims.num_q_heads } else { 1 }
	head_dim := if dims.head_dim > 0 { dims.head_dim } else { 64 }
	hidden_dim := if dims.hidden_dim > 0 { dims.hidden_dim } else { head_dim }
	k_buf_len := layout.v_buf_off - layout.k_buf_off
	v_buf_len := layout.attn_out_off - layout.v_buf_off
	q_buf_len := layout.q_buf_len
	residual_len := layout.normed_off - layout.residual_off
	normed_len := layout.q_buf_off - layout.normed_off
	work_x_len := layout.work_x_len
	gdn_a_len := layout.gdn_b_off - layout.gdn_a_off
	gdn_b_len := layout.gdn_alog_off - layout.gdn_b_off

	match codec {
		'varbal_k4v2', 'synth_varbal_k4v2' {
			if ctx.kv_bufs.k_nvfp4 == unsafe { nil } || ctx.kv_bufs.v_nvfp4 == unsafe { nil }
				|| ctx.act.moe_scratch == unsafe { nil } {
				return error('synth_kernels_step_dispatch(${codec}): required KV/arena device buffers are nil')
			}
			mut moe_bump := new_synth_scratch_bump(ctx.act.moe_scratch, layout.moe_scratch_len)!
			pool_seq := if ctx.cfg.max_seq_len > 0 { ctx.cfg.max_seq_len } else { eff_seq }
			if rows > pool_seq || eff_seq > pool_seq {
				return error('synth_kernels_step_dispatch(${codec}): step rows=${rows}/eff_seq=${eff_seq} exceeds pool_seq=${pool_seq}')
			}
			meta_bytes := u64(kv_heads) * u64(pool_seq) * 4
			col_bytes := u64(kv_heads) * u64(head_dim) * 4
			k_scale_ptr := unsafe { &f32(moe_bump.alloc(meta_bytes)!) }
			k_zp_ptr := unsafe { &f32(moe_bump.alloc(meta_bytes)!) }
			v_scale_ptr := unsafe { &f32(moe_bump.alloc(meta_bytes)!) }
			v_zp_ptr := unsafe { &f32(moe_bump.alloc(meta_bytes)!) }
			col_sc_ptr := unsafe { &f32(moe_bump.alloc(col_bytes)!) }
			if is_prefill {
				if ctx.act.k_buf == unsafe { nil } || ctx.act.v_buf == unsafe { nil } {
					return error('synth_kernels_step_dispatch(${codec}): required prefill KV buffers are nil')
				}
				kv_elems := kv_heads * rows * head_dim
				synth_check_src_cap(kv_elems, 2, k_buf_len,
					'synth_kernels_step_dispatch(${codec}) k_buf')!
				synth_check_src_cap(kv_elems, 2, v_buf_len,
					'synth_kernels_step_dispatch(${codec}) v_buf')!
				k_f32 := unsafe { &f32(moe_bump.alloc(u64(kv_elems) * 4)!) }
				v_f32 := unsafe { &f32(moe_bump.alloc(u64(kv_elems) * 4)!) }
				synth_cast_f16_to_f32_checked(ctx.act.k_buf, k_f32, kv_elems, stream,
					'synth_kernels_step_dispatch(${codec}) k_buf')!
				synth_cast_f16_to_f32_checked(ctx.act.v_buf, v_f32, kv_elems, stream,
					'synth_kernels_step_dispatch(${codec}) v_buf')!
				need_sc := cuda.kv_varbal_quant_scratch_bytes(i32(kv_heads), i32(rows),
					i32(head_dim))
				rem_ptr, rem_bytes := moe_bump.remaining()
				if rem_ptr == unsafe { nil } || rem_bytes < need_sc {
					return error('synth_kernels_step_dispatch(${codec}): insufficient moe_scratch for varbal quant (need=${need_sc} avail=${rem_bytes})')
				}
				rc := dispatch_synth_kv(&SynthKvDispatchArgs{
					mode:          5
					k_in:          k_f32
					v_in:          v_f32
					k4_buf:        unsafe { &u8(ctx.kv_bufs.k_nvfp4) }
					k_scale:       k_scale_ptr
					k_zp:          k_zp_ptr
					v2_buf:        unsafe { &u8(ctx.kv_bufs.v_nvfp4) }
					v_scale:       v_scale_ptr
					v_zp:          v_zp_ptr
					col_scale:     col_sc_ptr
					scratch:       rem_ptr
					scratch_bytes: rem_bytes
					num_heads:     i32(kv_heads)
					seq_len:       i32(rows)
					head_dim:      i32(head_dim)
				}, stream)
				if rc != 0 {
					return error('synth_kernels_step_dispatch(${codec}): kv_varbal_quant_k4v2 failed rc=${rc}')
				}
			} else {
				if ctx.act.q_buf == unsafe { nil } || ctx.act.attn_out == unsafe { nil }
					|| ctx.kv_bufs.d_seqlens == unsafe { nil } {
					return error('synth_kernels_step_dispatch(${codec}): required decode device buffers are nil')
				}
				q_elems := rows * kv_heads * head_dim
				synth_check_src_cap(q_elems, 2, q_buf_len,
					'synth_kernels_step_dispatch(${codec}) q_buf')!
				q_f32 := unsafe { &f32(moe_bump.alloc(u64(q_elems) * 4)!) }
				out_f32 := unsafe { &f32(moe_bump.alloc(u64(q_elems) * 4)!) }
				req_row_bytes := u64(rows) * 4
				req_row_ptr := unsafe { &i32(moe_bump.alloc(req_row_bytes)!) }
				synth_cast_f16_to_f32_checked(ctx.act.q_buf, q_f32, q_elems, stream,
					'synth_kernels_step_dispatch(${codec}) q_buf')!
				rc_zero := cuda.memset_async(voidptr(req_row_ptr), 0, req_row_bytes, stream)
				if rc_zero != 0 {
					return error('synth_kernels_step_dispatch(${codec}): memset_async(req_row_ptr) failed rc=${rc_zero}')
				}
				rc := dispatch_synth_kv(&SynthKvDispatchArgs{
					mode:        6
					q_in:        q_f32
					k4_buf:      unsafe { &u8(ctx.kv_bufs.k_nvfp4) }
					k_scale:     k_scale_ptr
					k_zp:        k_zp_ptr
					v2_buf:      unsafe { &u8(ctx.kv_bufs.v_nvfp4) }
					v_scale:     v_scale_ptr
					v_zp:        v_zp_ptr
					col_scale:   col_sc_ptr
					req_row_ptr: req_row_ptr
					seq_len_ptr: ctx.kv_bufs.d_seqlens
					out_f32:     out_f32
					num_queries: i32(rows)
					num_reqs:    i32(1)
					num_heads:   i32(kv_heads)
					max_seq_len: i32(pool_seq)
					head_dim:    i32(head_dim)
				}, stream)
				if rc != 0 {
					return error('synth_kernels_step_dispatch(${codec}): kv_varbal_decode_indirect_f32 failed rc=${rc}')
				}
			}
		}
		'prerope_compact', 'synth_prerope_compact' {
			if ctx.act.k_buf == unsafe { nil } || ctx.act.moe_scratch == unsafe { nil } {
				return error('synth_kernels_step_dispatch(${codec}): act.k_buf or act.moe_scratch is nil')
			}
			mut moe_bump := new_synth_scratch_bump(ctx.act.moe_scratch, layout.moe_scratch_len)!
			kv_elems := kv_heads * rows * head_dim
			synth_check_src_cap(kv_elems, 2, k_buf_len,
				'synth_kernels_step_dispatch(${codec}) k_buf')!
			k_f32 := unsafe { &f32(moe_bump.alloc(u64(kv_elems) * 4)!) }
			synth_cast_f16_to_f32_checked(ctx.act.k_buf, k_f32, kv_elems, stream,
				'synth_kernels_step_dispatch(${codec}) k_buf')!
			if is_prefill {
				if ctx.act.v_buf == unsafe { nil } || ctx.kv_bufs.d_positions == unsafe { nil } {
					return error('synth_kernels_step_dispatch(${codec}): required prerope compact buffers are nil')
				}
				synth_check_src_cap(kv_elems, 2, v_buf_len,
					'synth_kernels_step_dispatch(${codec}) v_buf')!
				target_len := if rows > 1 { rows / 2 } else { 1 }
				out_elems := kv_heads * target_len * head_dim
				v_f32 := unsafe { &f32(moe_bump.alloc(u64(kv_elems) * 4)!) }
				k_out_f32 := unsafe { &f32(moe_bump.alloc(u64(out_elems) * 4)!) }
				v_out_f32 := unsafe { &f32(moe_bump.alloc(u64(out_elems) * 4)!) }
				synth_cast_f16_to_f32_checked(ctx.act.v_buf, v_f32, kv_elems, stream,
					'synth_kernels_step_dispatch(${codec}) v_buf')!
				bias_bytes := u64(kv_heads) * u64(target_len) * 4
				attn_bias_ptr := unsafe { &f32(moe_bump.alloc(bias_bytes)!) }
				out_pos_ptr := unsafe { &i32(moe_bump.alloc(bias_bytes)!) }
				need_sc := cuda.kv_compact_prerope_scratch_bytes(i32(kv_heads), i32(rows),
					i32(head_dim))
				rem_ptr, rem_bytes := moe_bump.remaining()
				if rem_ptr == unsafe { nil } || rem_bytes < need_sc {
					return error('synth_kernels_step_dispatch(${codec}): insufficient moe_scratch for prerope compact (need=${need_sc} avail=${rem_bytes})')
				}
				rc := dispatch_synth_kv(&SynthKvDispatchArgs{
					mode:          1
					k_in:          k_f32
					v_in:          v_f32
					pos_in:        ctx.kv_bufs.d_positions
					k_out:         k_out_f32
					v_out:         v_out_f32
					attn_bias_out: attn_bias_ptr
					out_pos:       out_pos_ptr
					scratch:       rem_ptr
					scratch_bytes: rem_bytes
					num_heads:     i32(kv_heads)
					seq_len:       i32(rows)
					target_len:    i32(target_len)
					head_dim:      i32(head_dim)
				}, stream)
				if rc != 0 {
					return error('synth_kernels_step_dispatch(${codec}): kv_compact_prerope_f32 failed rc=${rc}')
				}
			} else {
				rc := dispatch_synth_kv(&SynthKvDispatchArgs{
					mode:      2
					k_inout:   k_f32
					num_heads: i32(kv_heads)
					seq_len:   i32(rows)
					head_dim:  i32(head_dim)
					delta_pos: i32(1)
				}, stream)
				if rc != 0 {
					return error('synth_kernels_step_dispatch(${codec}): kv_shift_rope_f32 failed rc=${rc}')
				}
			}
		}
		'trellis_kv', 'synth_trellis_kv' {
			if ctx.act.k_buf == unsafe { nil } || ctx.kv_bufs.k_nvfp4 == unsafe { nil }
				|| ctx.act.moe_scratch == unsafe { nil } {
				return error('synth_kernels_step_dispatch(${codec}): required trellis KV buffers are nil')
			}
			mut moe_bump := new_synth_scratch_bump(ctx.act.moe_scratch, layout.moe_scratch_len)!
			t_rows := rows * kv_heads
			t_elems := t_rows * head_dim
			scale_bytes := u64(t_rows) * 4
			scales_f32 := unsafe { &f32(moe_bump.alloc(scale_bytes)!) }
			k_f32 := unsafe { &f32(moe_bump.alloc(u64(t_elems) * 4)!) }
			if is_prefill {
				synth_check_src_cap(t_elems, 2, k_buf_len,
					'synth_kernels_step_dispatch(${codec}) k_buf')!
				synth_cast_f16_to_f32_checked(ctx.act.k_buf, k_f32, t_elems, stream,
					'synth_kernels_step_dispatch(${codec}) k_buf')!
				rc := dispatch_synth_kv(&SynthKvDispatchArgs{
					mode:       3
					k_in:       k_f32
					codes_i8:   unsafe { &i8(ctx.kv_bufs.k_nvfp4) }
					scales_f32: scales_f32
					num_rows:   i32(t_rows)
					dim:        i32(head_dim)
				}, stream)
				if rc != 0 {
					return error('synth_kernels_step_dispatch(${codec}): kv_trellis_encode_i8 failed rc=${rc}')
				}
			} else {
				rc := dispatch_synth_kv(&SynthKvDispatchArgs{
					mode:       4
					codes_i8:   unsafe { &i8(ctx.kv_bufs.k_nvfp4) }
					scales_f32: scales_f32
					out_f32:    k_f32
					num_rows:   i32(t_rows)
					dim:        i32(head_dim)
				}, stream)
				if rc != 0 {
					return error('synth_kernels_step_dispatch(${codec}): kv_trellis_decode_f32 failed rc=${rc}')
				}
			}
		}
		'kv_page_integrity', 'synth_kv_integrity' {
			if ctx.kv_bufs.k_nvfp4 == unsafe { nil } || ctx.act.moe_scratch == unsafe { nil } {
				return error('synth_kernels_step_dispatch(${codec}): required KV page integrity buffers are nil')
			}
			mut moe_bump := new_synth_scratch_bump(ctx.act.moe_scratch, layout.moe_scratch_len)!
			pg_bytes := u64(if ctx.cfg.page_size > 0 { ctx.cfg.page_size } else { 256 }) * u64(head_dim)
			num_pgs := i32(if rows > 0 { rows } else { 1 })
			hash_bytes := u64(num_pgs) * 8
			out_hashes := unsafe { &u64(moe_bump.alloc(hash_bytes)!) }
			scratch_u64 := unsafe { &u64(moe_bump.alloc(hash_bytes)!) }
			rc := dispatch_synth_kv(&SynthKvDispatchArgs{
				mode:          8
				page_data:     unsafe { &u8(ctx.kv_bufs.k_nvfp4) }
				out_hashes:    out_hashes
				scratch_u64:   scratch_u64
				num_pages:     num_pgs
				page_bytes:    pg_bytes
				blocks_per_pg: i32(1)
			}, stream)
			if rc != 0 {
				return error('synth_kernels_step_dispatch(${codec}): kv_page_xor_xxhash64 failed rc=${rc}')
			}
		}
		'gdn_wy', 'synth_gdn_wy' {
			if ctx.act.moe_scratch == unsafe { nil } {
				return error('synth_kernels_step_dispatch(${codec}): act.moe_scratch is nil')
			}
			mut moe_bump := new_synth_scratch_bump(ctx.act.moe_scratch, layout.moe_scratch_len)!
			if is_prefill {
				if ctx.act.k_buf == unsafe { nil } || ctx.act.v_buf == unsafe { nil }
					|| ctx.act.gdn_b_buf == unsafe { nil } || ctx.act.gdn_a_buf == unsafe { nil } {
					return error('synth_kernels_step_dispatch(${codec}): required GDN WY/WU prefill buffers are nil')
				}
				kv_elems := q_heads * rows * head_dim
				gate_elems := q_heads * rows
				synth_check_src_cap(kv_elems, 2, k_buf_len,
					'synth_kernels_step_dispatch(${codec}) k_buf')!
				synth_check_src_cap(kv_elems, 2, v_buf_len,
					'synth_kernels_step_dispatch(${codec}) v_buf')!
				synth_check_src_cap(gate_elems, 2, gdn_b_len,
					'synth_kernels_step_dispatch(${codec}) gdn_b_buf')!
				synth_check_src_cap(gate_elems, 2, gdn_a_len,
					'synth_kernels_step_dispatch(${codec}) gdn_a_buf')!
				k_f32 := unsafe { &f32(moe_bump.alloc(u64(kv_elems) * 4)!) }
				v_f32 := unsafe { &f32(moe_bump.alloc(u64(kv_elems) * 4)!) }
				beta_f32 := unsafe { &f32(moe_bump.alloc(u64(gate_elems) * 4)!) }
				g_f32 := unsafe { &f32(moe_bump.alloc(u64(gate_elems) * 4)!) }
				w_out_f32 := unsafe { &f32(moe_bump.alloc(u64(kv_elems) * 4)!) }
				u_out_f32 := unsafe { &f32(moe_bump.alloc(u64(kv_elems) * 4)!) }
				synth_cast_f16_to_f32_checked(ctx.act.k_buf, k_f32, kv_elems, stream,
					'synth_kernels_step_dispatch(${codec}) k_buf')!
				synth_cast_f16_to_f32_checked(ctx.act.v_buf, v_f32, kv_elems, stream,
					'synth_kernels_step_dispatch(${codec}) v_buf')!
				synth_cast_f16_to_f32_checked(ctx.act.gdn_b_buf, beta_f32, gate_elems, stream,
					'synth_kernels_step_dispatch(${codec}) gdn_b_buf')!
				synth_cast_f16_to_f32_checked(ctx.act.gdn_a_buf, g_f32, gate_elems, stream,
					'synth_kernels_step_dispatch(${codec}) gdn_a_buf')!
				rc := dispatch_synth_gdn_ops(&SynthGdnOpsDispatchArgs{
					mode:       1
					k:          k_f32
					v:          v_f32
					beta:       beta_f32
					g:          g_f32
					w_out:      w_out_f32
					u_out:      u_out_f32
					bsz:        i32(1)
					num_heads:  i32(q_heads)
					seqlen:     i32(rows)
					k_dim:      i32(head_dim)
					v_dim:      i32(head_dim)
					chunk_size: i32(64)
				}, stream)
				if rc != 0 {
					return error('synth_kernels_step_dispatch(${codec}): gdn_prepare_wy_wu_smem_f32 failed rc=${rc}')
				}
			} else {
				if ctx.act.q_buf == unsafe { nil } || ctx.act.k_buf == unsafe { nil }
					|| ctx.act.v_buf == unsafe { nil } || ctx.act.gdn_a_buf == unsafe { nil }
					|| ctx.act.gdn_b_buf == unsafe { nil }
					|| ctx.gdn_bufs.base_ssm_state == unsafe { nil } {
					return error('synth_kernels_step_dispatch(${codec}): required GDN transposed decode buffers are nil')
				}
				qk_elems := rows * kv_heads * head_dim
				v_elems := rows * q_heads * head_dim
				gate_elems := rows * q_heads
				synth_check_src_cap(qk_elems, 2, q_buf_len,
					'synth_kernels_step_dispatch(${codec}) q_buf')!
				synth_check_src_cap(qk_elems, 2, k_buf_len,
					'synth_kernels_step_dispatch(${codec}) k_buf')!
				synth_check_src_cap(v_elems, 2, v_buf_len,
					'synth_kernels_step_dispatch(${codec}) v_buf')!
				synth_check_src_cap(gate_elems, 2, gdn_a_len,
					'synth_kernels_step_dispatch(${codec}) gdn_a_buf')!
				synth_check_src_cap(gate_elems, 2, gdn_b_len,
					'synth_kernels_step_dispatch(${codec}) gdn_b_buf')!
				q_f32 := unsafe { &f32(moe_bump.alloc(u64(qk_elems) * 4)!) }
				k_f32 := unsafe { &f32(moe_bump.alloc(u64(qk_elems) * 4)!) }
				v_f32 := unsafe { &f32(moe_bump.alloc(u64(v_elems) * 4)!) }
				g_f32 := unsafe { &f32(moe_bump.alloc(u64(gate_elems) * 4)!) }
				beta_f32 := unsafe { &f32(moe_bump.alloc(u64(gate_elems) * 4)!) }
				out_f32 := unsafe { &f32(moe_bump.alloc(u64(v_elems) * 4)!) }
				synth_cast_f16_to_f32_checked(ctx.act.q_buf, q_f32, qk_elems, stream,
					'synth_kernels_step_dispatch(${codec}) q_buf')!
				synth_cast_f16_to_f32_checked(ctx.act.k_buf, k_f32, qk_elems, stream,
					'synth_kernels_step_dispatch(${codec}) k_buf')!
				synth_cast_f16_to_f32_checked(ctx.act.v_buf, v_f32, v_elems, stream,
					'synth_kernels_step_dispatch(${codec}) v_buf')!
				synth_cast_f16_to_f32_checked(ctx.act.gdn_a_buf, g_f32, gate_elems, stream,
					'synth_kernels_step_dispatch(${codec}) gdn_a_buf')!
				synth_cast_f16_to_f32_checked(ctx.act.gdn_b_buf, beta_f32, gate_elems, stream,
					'synth_kernels_step_dispatch(${codec}) gdn_b_buf')!
				rc := dispatch_synth_gdn_ops(&SynthGdnOpsDispatchArgs{
					mode:        2
					q:           q_f32
					k:           k_f32
					v:           v_f32
					g:           g_f32
					beta:        beta_f32
					state:       unsafe { &f32(ctx.gdn_bufs.base_ssm_state) }
					out_f32:     out_f32
					bsz:         i32(rows)
					num_k_heads: i32(kv_heads)
					num_v_heads: i32(q_heads)
					k_dim:       i32(head_dim)
					v_dim:       i32(head_dim)
				}, stream)
				if rc != 0 {
					return error('synth_kernels_step_dispatch(${codec}): gdn_decode_transposed_f32 failed rc=${rc}')
				}
			}
		}
		'gdn_neumann', 'synth_gdn_neumann' {
			if ctx.act.work_x == unsafe { nil } || ctx.act.moe_scratch == unsafe { nil } {
				return error('synth_kernels_step_dispatch(${codec}): required GDN Neumann buffers are nil')
			}
			mut moe_bump := new_synth_scratch_bump(ctx.act.moe_scratch, layout.moe_scratch_len)!
			valid_len := if eff_seq > 64 { i32(64) } else { i32(eff_seq) }
			mat_elems := rows * 64 * 64
			synth_check_src_cap(mat_elems, 2, work_x_len,
				'synth_kernels_step_dispatch(${codec}) work_x')!
			x_f32 := unsafe { &f32(moe_bump.alloc(u64(mat_elems) * 4)!) }
			out_f32 := unsafe { &f32(moe_bump.alloc(u64(mat_elems) * 4)!) }
			synth_cast_f16_to_f32_checked(ctx.act.work_x, x_f32, mat_elems, stream,
				'synth_kernels_step_dispatch(${codec}) work_x')!
			rc := dispatch_synth_gdn_ops(&SynthGdnOpsDispatchArgs{
				mode:      8
				x:         x_f32
				out_f32:   out_f32
				num_mats:  i32(rows)
				valid_len: valid_len
			}, stream)
			if rc != 0 {
				return error('synth_kernels_step_dispatch(${codec}): gdn_neumann_inv64_f32 failed rc=${rc}')
			}
		}
		'subspace_steer', 'synth_subspace_steer' {
			if ctx.act.residual == unsafe { nil } || ctx.act.normed == unsafe { nil }
				|| ctx.act.moe_scratch == unsafe { nil } {
				return error('synth_kernels_step_dispatch(${codec}): required residual steering buffers are nil')
			}
			mut moe_bump := new_synth_scratch_bump(ctx.act.moe_scratch, layout.moe_scratch_len)!
			res_elems := rows * hidden_dim
			synth_check_src_cap(res_elems, 2, residual_len,
				'synth_kernels_step_dispatch(${codec}) residual')!
			synth_check_src_cap(hidden_dim, 2, normed_len,
				'synth_kernels_step_dispatch(${codec}) normed')!
			res_f32 := unsafe { &f32(moe_bump.alloc(u64(res_elems) * 4)!) }
			steer_f32 := unsafe { &f32(moe_bump.alloc(u64(hidden_dim) * 4)!) }
			out_f32 := unsafe { &f32(moe_bump.alloc(u64(res_elems) * 4)!) }
			synth_cast_f16_to_f32_checked(ctx.act.residual, res_f32, res_elems, stream,
				'synth_kernels_step_dispatch(${codec}) residual')!
			synth_cast_f16_to_f32_checked(ctx.act.normed, steer_f32, hidden_dim, stream,
				'synth_kernels_step_dispatch(${codec}) normed')!
			rc := dispatch_synth_gdn_ops(&SynthGdnOpsDispatchArgs{
				mode:       6
				residual:   res_f32
				steer_vec:  steer_f32
				out_f32:    out_f32
				rows:       i32(rows)
				dim:        i32(hidden_dim)
				layer_idx:  i32(0)
				band_start: i32(0)
				band_end:   i32(1)
				alpha:      f32(1.0)
			}, stream)
			if rc != 0 {
				return error('synth_kernels_step_dispatch(${codec}): residual_steer_add_f32 failed rc=${rc}')
			}
		}
		'hist_topk', 'synth_hist_topk' {
			if ctx.act.router_logits == unsafe { nil } || ctx.act.d_expert_weights == unsafe { nil }
				|| ctx.act.d_expert_ids == unsafe { nil } || ctx.act.moe_scratch == unsafe { nil } {
				return error('synth_kernels_step_dispatch(${codec}): required hist_topk buffers are nil')
			}
			n_exp := if dims.num_experts > 0 { dims.num_experts } else { 8 }
			k_sel := if dims.top_k > 0 && dims.top_k <= n_exp { dims.top_k } else { 1 }
			need_sc := cuda.hist_topk_scratch_bytes(i32(rows), i32(n_exp), i32(k_sel))
			if layout.moe_scratch_len < need_sc {
				return error('synth_kernels_step_dispatch(${codec}): insufficient moe_scratch for hist_topk (need=${need_sc} cap=${layout.moe_scratch_len})')
			}
			rc := dispatch_synth_gdn_ops(&SynthGdnOpsDispatchArgs{
				mode:          7
				scores:        unsafe { &f32(ctx.act.router_logits) }
				out_f32:       ctx.act.d_expert_weights
				out_idx:       ctx.act.d_expert_ids
				scratch:       ctx.act.moe_scratch
				scratch_bytes: layout.moe_scratch_len
				rows:          i32(rows)
				n_elems:       i32(n_exp)
				top_k:         i32(k_sel)
			}, stream)
			if rc != 0 {
				return error('synth_kernels_step_dispatch(${codec}): hist_topk_f32 failed rc=${rc}')
			}
		}
		'synth_gemv_shortk' {
			if ctx.act.lm_head_exl3 {
				return error('synth_kernels_step_dispatch(${codec}): lm_head_w is EXL3-quantized, not dense FP16/BF16')
			}
			if ctx.act.lm_head_w == unsafe { nil } || ctx.act.normed == unsafe { nil }
				|| ctx.act.moe_scratch == unsafe { nil } {
				return error('synth_kernels_step_dispatch(${codec}): required GEMV shortk buffers are nil')
			}
			if dims.vocab_size > 0 && dims.vocab_size < hidden_dim {
				return error('synth_kernels_step_dispatch(${codec}): vocab_size=${dims.vocab_size} < hidden_dim=${hidden_dim}')
			}
			mut moe_bump := new_synth_scratch_bump(ctx.act.moe_scratch, layout.moe_scratch_len)!
			w_elems := hidden_dim * hidden_dim
			x_elems := rows * hidden_dim
			synth_check_src_cap(x_elems, 2, normed_len,
				'synth_kernels_step_dispatch(${codec}) normed')!
			w_bf16 := moe_bump.alloc(u64(w_elems) * 2)!
			x_bf16 := moe_bump.alloc(u64(x_elems) * 2)!
			out_f32 := unsafe { &f32(moe_bump.alloc(u64(x_elems) * 4)!) }
			synth_cast_f16_to_bf16_checked(ctx.act.lm_head_w, w_bf16, w_elems, stream,
				'synth_kernels_step_dispatch(${codec}) lm_head_w')!
			synth_cast_f16_to_bf16_checked(ctx.act.normed, x_bf16, x_elems, stream,
				'synth_kernels_step_dispatch(${codec}) normed')!
			rc := dispatch_synth_gemv_moe(&SynthGemvMoeDispatchArgs{
				mode:    1
				w_bf16:  w_bf16
				x_bf16:  x_bf16
				out_f32: out_f32
				bsz:     i32(rows)
				n_out:   i32(hidden_dim)
				n_in:    i32(hidden_dim)
			}, stream)
			if rc != 0 {
				return error('synth_kernels_step_dispatch(${codec}): gemv_shortk_subwarp_f32 failed rc=${rc}')
			}
		}
		'synth_moe_top8' {
			if ctx.act.router_logits == unsafe { nil } || ctx.act.d_expert_ids == unsafe { nil }
				|| ctx.act.d_expert_weights == unsafe { nil } {
				return error('synth_kernels_step_dispatch(${codec}): required MoE top8 buffers are nil')
			}
			n_exp := if dims.num_experts >= 8 { dims.num_experts } else { 8 }
			rc := dispatch_synth_gemv_moe(&SynthGemvMoeDispatchArgs{
				mode:            14
				logits_f32:      unsafe { &f32(ctx.act.router_logits) }
				out_ids_i32:     ctx.act.d_expert_ids
				out_weights_f32: ctx.act.d_expert_weights
				num_tokens:      i32(rows)
				num_experts:     i32(n_exp)
				renorm:          i32(1)
			}, stream)
			if rc != 0 {
				return error('synth_kernels_step_dispatch(${codec}): moe_warp_top8_f32 failed rc=${rc}')
			}
		}
		'synth_moe_bucket' {
			if ctx.act.d_expert_ids == unsafe { nil } || ctx.act.moe_scratch == unsafe { nil } {
				return error('synth_kernels_step_dispatch(${codec}): required MoE bucket sort buffers are nil')
			}
			mut moe_bump := new_synth_scratch_bump(ctx.act.moe_scratch, layout.moe_scratch_len)!
			n_exp := if dims.num_experts > 0 { dims.num_experts } else { 8 }
			k_sel := if dims.top_k > 0 { dims.top_k } else { 2 }
			slot_bytes := u64(n_exp + 1) * 4
			sorted_experts := unsafe { &i32(moe_bump.alloc(slot_bytes)!) }
			sorted_counts := unsafe { &i32(moe_bump.alloc(slot_bytes)!) }
			expert_offsets := unsafe { &i32(moe_bump.alloc(slot_bytes)!) }
			bucket_max := unsafe { &i32(moe_bump.alloc(4)!) }
			num_active := unsafe { &i32(moe_bump.alloc(4)!) }
			rc := dispatch_synth_gemv_moe(&SynthGemvMoeDispatchArgs{
				mode:           5
				expert_ids:     ctx.act.d_expert_ids
				sorted_experts: sorted_experts
				sorted_counts:  sorted_counts
				expert_offsets: expert_offsets
				bucket_max:     bucket_max
				num_active:     num_active
				num_tokens:     i32(rows)
				top_k:          i32(k_sel)
				num_experts:    i32(n_exp)
			}, stream)
			if rc != 0 {
				return error('synth_kernels_step_dispatch(${codec}): moe_bucket_sort_experts failed rc=${rc}')
			}
		}
		else {}
	}
}
