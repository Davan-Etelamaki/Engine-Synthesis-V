module dispatch

import cuda

pub struct Mxfp4Exl3GemmArgs {
pub mut:
	mode              int
	x_f16             voidptr
	out_fp4           &u8  = unsafe { nil }
	out_sf            &u8  = unsafe { nil }
	out_f32           &f32 = unsafe { nil }
	a_fp4             &u8  = unsafe { nil }
	a_sf              &u8  = unsafe { nil }
	b_fp4             &u8  = unsafe { nil }
	b_sf              &u8  = unsafe { nil }
	lora_a_f16        voidptr
	lora_u_f16        voidptr
	out_f16           voidptr
	w_fp4_u32         &u32 = unsafe { nil }
	sf_ue8m0_u32      &u32 = unsafe { nil }
	masked_m          &i32 = unsafe { nil }
	trellis_u32       &u32 = unsafe { nil }
	expert_ids        &i32 = unsafe { nil }
	routing_weights   &f32 = unsafe { nil }
	gate_trellis      voidptr
	up_trellis        voidptr
	down_trellis      voidptr
	gate_suh          voidptr
	gate_svh          voidptr
	up_svh            voidptr
	down_suh          voidptr
	down_svh          voidptr
	shared_gate_w_f16 voidptr
	shared_out_f16    voidptr
	scratch_f32       &f32 = unsafe { nil }
	scratch_i32       &i32 = unsafe { nil }
	rows              i32
	padded_rows       i32
	m_dim             i32
	n_dim             i32
	k_dim             i32
	r_dim             i32
	num_groups        i32
	mode_flag         i32
	exp_bias_shift    i32
	num_experts       i32
	m_max             i32
	bits2             i32
	residual_mode     i32
	bsz               i32
	top_k             i32
	hidden_dim        i32
	inter_dim         i32
	gated             i32
	alpha             f32
	lora_scale        f32
}

pub struct SplitDAttnCertArgs {
pub mut:
	mode                    int
	q                       voidptr
	k                       voidptr
	v                       voidptr
	out                     voidptr
	d_rescale_cnt           &u64 = unsafe { nil }
	d_tile_cnt              &u64 = unsafe { nil }
	keys_exact              voidptr
	keys_q8                 &i8  = unsafe { nil }
	row_scales              &f32 = unsafe { nil }
	err_pad                 &f32 = unsafe { nil }
	out_indices             &i32 = unsafe { nil }
	out_scores              &f32 = unsafe { nil }
	out_refined_cnt         &i32 = unsafe { nil }
	positions               &i32 = unsafe { nil }
	short_factors           &f32 = unsafe { nil }
	long_factors            &f32 = unsafe { nil }
	d_active_regime         &i32 = unsafe { nil }
	d_mismatch_flag         &i32 = unsafe { nil }
	bsz                     i32
	q_len                   i32
	kv_len                  i32
	num_q_heads             i32
	num_kv_heads            i32
	head_dim                i32
	rotary_dim              i32
	num_rows                i32
	num_queries             i32
	top_k                   i32
	disable_cert_refinement i32
	causal                  i32
	q_offset                i32
	original_max_pos        i32
	total_seq_len           i32
	cached_regime_id        i32
	lock_long_regime        i32
	sm_scale                f32
	fp8_v_scale             f32
	base_theta              f32
}

pub struct EulerTreeGdnSampleArgs {
pub mut:
	mode                int
	in_proj             &f32 = unsafe { nil }
	conv_state          &f32 = unsafe { nil }
	conv_weight         &f32 = unsafe { nil }
	conv_bias           &f32 = unsafe { nil }
	parent              &i32 = unsafe { nil }
	out_conv            &f32 = unsafe { nil }
	q                   &f32 = unsafe { nil }
	k                   &f32 = unsafe { nil }
	v                   &f32 = unsafe { nil }
	g                   &f32 = unsafe { nil }
	beta                &f32 = unsafe { nil }
	h0                  &f32 = unsafe { nil }
	trie_start          &i32 = unsafe { nil }
	trie_end            &i32 = unsafe { nil }
	out                 &f32 = unsafe { nil }
	a_log               &f32 = unsafe { nil }
	dt_bias             &f32 = unsafe { nil }
	in_proj_a           &f32 = unsafe { nil }
	in_proj_b           &f32 = unsafe { nil }
	token_pos           &i32 = unsafe { nil }
	state               &f32 = unsafe { nil }
	out_lambda_static   &f32 = unsafe { nil }
	out_beta_open       &f32 = unsafe { nil }
	out_g_mean          &f32 = unsafe { nil }
	out_half_life       &f32 = unsafe { nil }
	out_state_rms       &f32 = unsafe { nil }
	out_bucket_rms_sum  &f32 = unsafe { nil }
	out_bucket_rms_cnt  &u32 = unsafe { nil }
	out_bucket_beta_sum &f32 = unsafe { nil }
	out_bucket_g_sum    &f32 = unsafe { nil }
	out_bucket_tok_cnt  &u32 = unsafe { nil }
	out_tokens          &i32 = unsafe { nil }
	out_gumbel_noise    &f32 = unsafe { nil }
	out_revidx_offset   &u32 = unsafe { nil }
	out_revidx_word     &u32 = unsafe { nil }
	logits_f32          &f32 = unsafe { nil }
	bsz                 i32
	tree_size           i32
	channels            i32
	apply_silu          i32
	num_k_heads         i32
	num_v_heads         i32
	head_dim_k          i32
	head_dim_v          i32
	state_pos           i32
	num_tokens          i32
	vocab_size          i32
	temperature         f32
	seed                u64
}

pub fn dispatch_mxfp4_exl3_gemm(args &Mxfp4Exl3GemmArgs, stream cuda.Stream) int {
	if args.mode <= 0 {
		return 0
	}
	match args.mode {
		1 {
			if args.x_f16 != unsafe { nil } && args.out_fp4 != unsafe { nil }
				&& args.out_sf != unsafe { nil } && args.out_f32 != unsafe { nil }
				&& args.rows > 0 && args.k_dim > 0 {
				return cuda.moe_nvfp4_dynamic_quant_f16(args.x_f16, args.out_fp4, args.out_sf, args.out_f32, args.rows, args.k_dim, stream)
			}
		}
		2 {
			if args.x_f16 != unsafe { nil } && args.out_fp4 != unsafe { nil }
				&& args.out_sf != unsafe { nil } && args.padded_rows > 0 && args.k_dim > 0 {
				return cuda.ue8m0_ceil_scale_quant_f16(args.x_f16, args.out_fp4, args.out_sf, args.out_f32, args.rows, args.padded_rows, args.k_dim, args.mode_flag, stream)
			}
		}
		3 {
			if args.a_fp4 != unsafe { nil } && args.a_sf != unsafe { nil }
				&& args.b_fp4 != unsafe { nil } && args.b_sf != unsafe { nil }
				&& args.lora_a_f16 != unsafe { nil } && args.lora_u_f16 != unsafe { nil }
				&& args.out_f16 != unsafe { nil } && args.m_dim > 0 && args.n_dim > 0
				&& args.k_dim > 0 && args.r_dim > 0 {
				return cuda.lora_interleaved_w4a4_mma_f16(args.a_fp4, args.a_sf, args.b_fp4, args.b_sf, args.lora_a_f16, args.lora_u_f16, args.out_f16, args.m_dim, args.n_dim, args.k_dim, args.r_dim, args.alpha, args.lora_scale, stream)
			}
		}
		4 {
			if args.w_fp4_u32 != unsafe { nil } && args.sf_ue8m0_u32 != unsafe { nil }
				&& args.out_fp4 != unsafe { nil } && args.num_groups > 0 {
				return cuda.mxfp4_fp8_int8_dequant_f16(args.w_fp4_u32, args.sf_ue8m0_u32, args.out_fp4, args.num_groups, args.mode_flag, args.exp_bias_shift, stream)
			}
		}
		5 {
			if args.a_fp4 != unsafe { nil } && args.a_sf != unsafe { nil }
				&& args.b_fp4 != unsafe { nil } && args.b_sf != unsafe { nil }
				&& args.out_f16 != unsafe { nil } && args.m_dim > 0 && args.n_dim > 0
				&& args.k_dim > 0 {
				return cuda.sm120_multiwarp_mxmma_f16(args.a_fp4, args.a_sf, args.b_fp4, args.b_sf, args.out_f16, args.m_dim, args.n_dim, args.k_dim, args.mode_flag, args.alpha, stream)
			}
		}
		6 {
			if args.a_fp4 != unsafe { nil } && args.a_sf != unsafe { nil }
				&& args.b_fp4 != unsafe { nil } && args.b_sf != unsafe { nil }
				&& args.masked_m != unsafe { nil } && args.out_f16 != unsafe { nil }
				&& args.num_experts > 0 && args.m_max > 0 && args.n_dim > 0 && args.k_dim > 0 {
				return cuda.swap_ab_masked_moe_gemm_f16(args.a_fp4, args.a_sf, args.b_fp4, args.b_sf, args.masked_m, args.out_f16, args.num_experts, args.m_max, args.n_dim, args.k_dim, args.alpha, stream)
			}
		}
		7 {
			if args.x_f16 != unsafe { nil } && args.trellis_u32 != unsafe { nil }
				&& args.out_f16 != unsafe { nil } && args.m_dim > 0 && args.k_dim > 0
				&& args.n_dim > 0 {
				return cuda.exl3_dual_dp4a_mul1_gemv_f16(args.x_f16, args.trellis_u32, args.out_f16, args.m_dim, args.k_dim, args.n_dim, args.bits2, args.residual_mode, stream)
			}
		}
		8 {
			if args.x_f16 != unsafe { nil } && args.expert_ids != unsafe { nil }
				&& args.routing_weights != unsafe { nil } && args.up_trellis != unsafe { nil }
				&& args.down_trellis != unsafe { nil } && args.out_f16 != unsafe { nil }
				&& args.scratch_f32 != unsafe { nil } && args.scratch_i32 != unsafe { nil }
				&& args.bsz > 0 && args.top_k > 0 && args.hidden_dim > 0 && args.inter_dim > 0 {
				return cuda.exl3_coop_decode_moe_f16(args.x_f16, args.expert_ids, args.routing_weights, args.gate_trellis, args.up_trellis, args.down_trellis, args.gate_suh, args.gate_svh, args.up_svh, args.down_suh, args.down_svh, args.shared_gate_w_f16, args.shared_out_f16, args.out_f16, args.scratch_f32, args.scratch_i32, args.bsz, args.top_k, args.hidden_dim, args.inter_dim, args.bits2, args.gated, stream)
			}
		}
		else {}
	}
	return 0
}

pub fn dispatch_splitd_attn_cert(args &SplitDAttnCertArgs, stream cuda.Stream) int {
	if args.mode <= 0 {
		return 0
	}
	match args.mode {
		1 {
			if args.q != unsafe { nil } && args.k != unsafe { nil }
				&& args.v != unsafe { nil } && args.out != unsafe { nil } && args.bsz > 0
				&& args.q_len > 0 && args.kv_len > 0 && args.num_q_heads > 0
				&& args.num_kv_heads > 0 && args.head_dim > 0 {
				return cuda.attn_log2_cond_rescale_f16(args.q, args.k, args.v, args.out, args.d_rescale_cnt, args.d_tile_cnt, args.bsz, args.q_len, args.kv_len, args.num_q_heads, args.num_kv_heads, args.head_dim, args.sm_scale, args.fp8_v_scale, args.causal, args.q_offset, stream)
			}
		}
		2 {
			if args.q != unsafe { nil } && args.k != unsafe { nil }
				&& args.v != unsafe { nil } && args.out != unsafe { nil } && args.bsz > 0
				&& args.q_len > 0 && args.kv_len > 0 && args.num_q_heads > 0
				&& args.num_kv_heads > 0 && args.head_dim > 0 {
				return cuda.attn_splitd_m4n2_f16(args.q, args.k, args.v, args.out, args.bsz, args.q_len, args.kv_len, args.num_q_heads, args.num_kv_heads, args.head_dim, args.sm_scale, args.causal, args.q_offset, stream)
			}
		}
		3 {
			if args.keys_exact != unsafe { nil } && args.keys_q8 != unsafe { nil }
				&& args.row_scales != unsafe { nil } && args.err_pad != unsafe { nil }
				&& args.num_rows > 0 && args.head_dim > 0 {
				return cuda.kv_cauchy_schwarz_build_err_f16(args.keys_exact, args.keys_q8, args.row_scales, args.err_pad, args.num_rows, args.head_dim, stream)
			}
		}
		4 {
			if args.q != unsafe { nil } && args.keys_q8 != unsafe { nil }
				&& args.row_scales != unsafe { nil } && args.err_pad != unsafe { nil }
				&& args.keys_exact != unsafe { nil } && args.out_indices != unsafe { nil }
				&& args.out_scores != unsafe { nil } && args.num_queries > 0 && args.num_rows > 0
				&& args.head_dim > 0 && args.top_k > 0 {
				return cuda.kv_cauchy_schwarz_cert_topk_f16(args.q, args.keys_q8, args.row_scales, args.err_pad, args.keys_exact, args.out_indices, args.out_scores, args.out_refined_cnt, args.num_queries, args.num_rows, args.head_dim, args.top_k, args.disable_cert_refinement, stream)
			}
		}
		5 {
			if args.q != unsafe { nil } && args.out != unsafe { nil }
				&& args.positions != unsafe { nil } && args.short_factors != unsafe { nil }
				&& args.long_factors != unsafe { nil } && args.q_len > 0 && args.num_q_heads > 0
				&& args.head_dim > 0 && args.rotary_dim > 0 {
				return cuda.longrope_freq_switch_guard_f16(args.q, args.out, args.positions, args.short_factors, args.long_factors, args.d_active_regime, args.d_mismatch_flag, args.q_len, args.num_q_heads, args.head_dim, args.rotary_dim, args.base_theta, args.original_max_pos, args.total_seq_len, args.cached_regime_id, args.lock_long_regime, stream)
			}
		}
		else {}
	}
	return 0
}

pub fn dispatch_euler_tree_gdn_sample(args &EulerTreeGdnSampleArgs, stream cuda.Stream) int {
	if args.mode <= 0 {
		return 0
	}
	match args.mode {
		1 {
			if args.in_proj != unsafe { nil } && args.conv_state != unsafe { nil }
				&& args.conv_weight != unsafe { nil } && args.parent != unsafe { nil }
				&& args.out_conv != unsafe { nil } && args.bsz > 0 && args.tree_size > 0
				&& args.channels > 0 {
				return cuda.gdn_euler_tree_conv1d_f32(args.in_proj, args.conv_state, args.conv_weight, args.conv_bias, args.parent, args.out_conv, args.bsz, args.tree_size, args.channels, args.apply_silu, stream)
			}
		}
		2 {
			if args.q != unsafe { nil } && args.k != unsafe { nil }
				&& args.v != unsafe { nil } && args.g != unsafe { nil }
				&& args.beta != unsafe { nil } && args.h0 != unsafe { nil }
				&& args.trie_start != unsafe { nil } && args.trie_end != unsafe { nil }
				&& args.out != unsafe { nil } && args.bsz > 0 && args.tree_size > 0
				&& args.num_k_heads > 0 && args.num_v_heads > 0 && args.head_dim_k > 0
				&& args.head_dim_v > 0 {
				return cuda.gdn_euler_tree_wy_verify_f32(args.q, args.k, args.v, args.g, args.beta, args.h0, args.trie_start, args.trie_end, args.out, args.bsz, args.tree_size, args.num_k_heads, args.num_v_heads, args.head_dim_k, args.head_dim_v, stream)
			}
		}
		3 {
			if args.a_log != unsafe { nil } && args.dt_bias != unsafe { nil }
				&& args.num_v_heads > 0 {
				return cuda.gdn_decay_halflife_telemetry_f32(args.a_log, args.dt_bias, args.in_proj_a, args.in_proj_b, args.token_pos, args.state, args.state_pos, args.out_lambda_static, args.out_beta_open, args.out_g_mean, args.out_half_life, args.out_state_rms, args.out_bucket_rms_sum, args.out_bucket_rms_cnt, args.out_bucket_beta_sum, args.out_bucket_g_sum, args.out_bucket_tok_cnt, args.num_v_heads, args.num_tokens, args.head_dim_k, args.head_dim_v, stream)
			}
		}
		4 {
			if args.out_tokens != unsafe { nil } && args.logits_f32 != unsafe { nil }
				&& args.bsz >= 0 && args.vocab_size > 0 {
				if args.bsz > 1048576 {
					eprintln('[dispatch_euler_tree_gdn_sample] ERROR: batch size exceeds safety bound (bsz=${args.bsz})')
					return cuda.es_err_invalid_arg
				}
				// Mode 4 validates sampled tokens via D2H copy + stream sync to fail closed on
				// -1 sentinels; D2H sync is illegal during CUDA-graph capture, so fail closed
				// before launching when capture is active.
				if args.bsz > 0 && cuda.stream_is_capturing(stream) {
					eprintln('[dispatch_euler_tree_gdn_sample] ERROR: mode 4 token sentinel validation is unsupported during CUDA-graph capture')
					return cuda.es_err_cuda
				}
				rc := cuda.philox_gumbel_max_sample_f32(args.out_tokens, args.out_gumbel_noise, args.out_revidx_offset, args.out_revidx_word, args.logits_f32, args.bsz, args.vocab_size, args.temperature, args.seed, stream)
				if rc != cuda.es_ok || args.bsz == 0 {
					return rc
				}
				$if cuda ? {
					mut host_tokens := []i32{len: int(args.bsz), init: i32(-1)}
					cp_rc := cuda.memcpy_async(host_tokens.data, voidptr(args.out_tokens), u64(args.bsz) * 4, cuda.cuda_memcpy_device_to_host, stream)
					if cp_rc != 0 {
						eprintln('[dispatch_euler_tree_gdn_sample] ERROR: D2H copy of sampled tokens failed (rc=${cp_rc})')
						return cuda.es_err_cuda
					}
					sy_rc := cuda.stream_synchronize(stream)
					if sy_rc != 0 {
						eprintln('[dispatch_euler_tree_gdn_sample] ERROR: stream sync after sampling failed (rc=${sy_rc})')
						return cuda.es_err_cuda
					}
					for bi, tok in host_tokens {
						if tok < 0 || tok >= args.vocab_size {
							eprintln('[dispatch_euler_tree_gdn_sample] ERROR: invalid sampled token sentinel (batch=${bi} tok=${tok} vocab=${args.vocab_size})')
							return cuda.es_err_cuda
						}
					}
					return cuda.es_ok
				} $else {
					return cuda.es_err_cuda
				}
			}
		}
		else {}
	}
	return 0
}

// mxfp4_splitd_step_dispatch provides the live, runtime-gated dispatch hook
// invoked from forward_step. Default unarmed descriptors are zero-cost no-ops
// so default decode/prefill/vision paths remain unchanged unless explicitly armed.
pub fn mxfp4_splitd_step_dispatch(ctx &DispatchCtx, rows int, seq_len int, is_prefill bool, dry_run bool) {
	if dry_run || rows <= 0 || !cuda.is_cuda_enabled() {
		return
	}
	dims := ctx.dims
	mxfp4_mode := if ctx.cfg.kv_codec == 'mxfp4_exl3' { 1 } else { 0 }
	splitd_mode := if dims.head_dim > 256 && ctx.kv_bufs.flat_kv_k_buf != unsafe { nil }
		&& ctx.kv_bufs.flat_kv_v_buf != unsafe { nil } && seq_len > 0 {
		1
	} else {
		0
	}
	euler_mode := if !is_prefill && ctx.cfg.kv_codec == 'euler_tree_gdn' { 1 } else { 0 }
	_ = dispatch_mxfp4_exl3_gemm(&Mxfp4Exl3GemmArgs{
		mode:  mxfp4_mode
		x_f16: ctx.act.normed
	}, ctx.streams.compute)
	_ = dispatch_splitd_attn_cert(&SplitDAttnCertArgs{
		mode:         splitd_mode
		q:            ctx.act.q_buf
		k:            ctx.kv_bufs.flat_kv_k_buf
		v:            ctx.kv_bufs.flat_kv_v_buf
		out:          ctx.act.attn_out
		bsz:          i32(1)
		q_len:        i32(rows)
		kv_len:       i32(seq_len)
		num_q_heads:  i32(dims.num_q_heads)
		num_kv_heads: i32(dims.num_kv_heads)
		head_dim:     i32(dims.head_dim)
	}, ctx.streams.compute)
	_ = dispatch_euler_tree_gdn_sample(&EulerTreeGdnSampleArgs{
		mode:   euler_mode
		parent: ctx.gdn_bufs.d_parent_idx
	}, ctx.streams.compute)
}
