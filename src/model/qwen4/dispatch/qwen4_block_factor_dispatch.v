module dispatch

import cuda

pub struct BlockFactorGemvMoeArgs {
pub mut:
	mode          int
	x_f16         voidptr
	s_g_f16       voidptr
	u_bits        &u32 = unsafe { nil }
	s_l_f16       voidptr
	v_bits        &u32 = unsafe { nil }
	s_h_f16       voidptr
	z_scratch_f16 voidptr
	y_f16         voidptr
	m_dim         i32
	k_dim         i32
	r_dim         i32
	n_dim         i32
	gate_f16      voidptr
	up_f16        voidptr
	token_idx     &i32 = unsafe { nil }
	router_w      &f32 = unsafe { nil }
	rad_signs     &i8  = unsafe { nil }
	out_q         &u8  = unsafe { nil }
	out_scales    &u8  = unsafe { nil }
	t_dim         i32
	q_dim         i32
}

pub struct BlockFactorStateQrArgs {
pub mut:
	mode               int
	state              &f32 = unsafe { nil }
	ring_snapshots     &f32 = unsafe { nil }
	k_in               &f32 = unsafe { nil }
	q_in               &f32 = unsafe { nil }
	v_in               &f32 = unsafe { nil }
	gamma_in           &f32 = unsafe { nil }
	beta_in            &f32 = unsafe { nil }
	g_in               &f32 = unsafe { nil }
	c_in               &f32 = unsafe { nil }
	o_out              &f32 = unsafe { nil }
	bh                 i32
	t_len              i32
	d_k                i32
	d_v                i32
	ring_slot          i32
	ring_cap           i32
	chunk_size         i32
	allow_neg_eig      i32
	beta_max           f32
	in_a               &f32 = unsafe { nil }
	out_q              &f32 = unsafe { nil }
	work_r             &f32 = unsafe { nil }
	qr_dim             i32
	out_centroids      &f32 = unsafe { nil }
	num_levels         i32
	lloyd_iters        i32
	k_q                &i8  = unsafe { nil }
	k_scale_f16        &u16 = unsafe { nil }
	v_q                &u8  = unsafe { nil }
	v_scale_f16        &u16 = unsafe { nil }
	contract_err_count &i32 = unsafe { nil }
	kv_rows            i32
	kv_dim             i32
}

pub struct BlockFactorDualAttnArgs {
pub mut:
	mode                  int
	thin_a_f16            voidptr
	thin_b_f16            voidptr
	thin_c_f16            voidptr
	thin_m                i32
	thin_n                i32
	thin_k                i32
	q_f16                 voidptr
	k_cache_f16           voidptr
	v_cache_f16           voidptr
	k_new_f16             voidptr
	v_new_f16             voidptr
	cos_pos               &f32 = unsafe { nil }
	sin_pos               &f32 = unsafe { nil }
	split_partial_o       &f32 = unsafe { nil }
	split_partial_m       &f32 = unsafe { nil }
	split_partial_l       &f32 = unsafe { nil }
	o_out_f16             voidptr
	b_dim                 i32
	h_q                   i32
	h_kv                  i32
	seq_len               i32
	max_seq               i32
	head_dim              i32
	sm_count              i32
	max_splits            i32
	out_selected_mode     &i32 = unsafe { nil }
	out_selected_splits   &i32 = unsafe { nil }
	trace_buf             voidptr
	trace_cursor          &u32 = unsafe { nil }
	trace_cap             u32
	watchdog_limit        u32
	watchdog_faults       &u32 = unsafe { nil }
	trigger_watchdog_test i32
}

pub fn dispatch_block_factor_gemv_moe(args &BlockFactorGemvMoeArgs, stream cuda.Stream) int {
	if args.mode <= 0 {
		return 0
	}
	match args.mode {
		1 {
			if args.x_f16 != unsafe { nil } && args.u_bits != unsafe { nil }
				&& args.v_bits != unsafe { nil } && args.z_scratch_f16 != unsafe { nil }
				&& args.y_f16 != unsafe { nil } && args.m_dim > 0 && args.k_dim > 0
				&& args.r_dim > 0 && args.n_dim > 0 {
				return cuda.binary_xor4_factored_gemv_f16(args.x_f16, args.s_g_f16, args.u_bits, args.s_l_f16, args.v_bits, args.s_h_f16, args.z_scratch_f16, args.y_f16, args.m_dim, args.k_dim, args.r_dim, args.n_dim, stream)
			}
		}
		2 {
			if args.gate_f16 != unsafe { nil } && args.up_f16 != unsafe { nil }
				&& args.out_q != unsafe { nil } && args.out_scales != unsafe { nil }
				&& args.t_dim > 0 && args.q_dim > 0 && args.n_dim > 0 {
				return cuda.moe_swiglu_kronecker_had_nvfp4_f16(args.gate_f16, args.up_f16, args.token_idx, args.router_w, args.rad_signs, args.out_q, args.out_scales, args.t_dim, args.q_dim, args.n_dim, stream)
			}
		}
		else {}
	}
	return 0
}

pub fn dispatch_block_factor_state_qr(args &BlockFactorStateQrArgs, stream cuda.Stream) int {
	if args.mode <= 0 {
		return 0
	}
	match args.mode {
		1 {
			if args.state != unsafe { nil } && args.k_in != unsafe { nil }
				&& args.q_in != unsafe { nil } && args.v_in != unsafe { nil }
				&& args.gamma_in != unsafe { nil } && args.beta_in != unsafe { nil }
				&& args.o_out != unsafe { nil } && args.bh > 0 && args.d_k > 0 && args.d_v > 0 {
				return cuda.gdn_single_pass_kq_step_f32(args.state, args.ring_snapshots, args.k_in, args.q_in, args.v_in, args.gamma_in, args.beta_in, args.o_out, args.bh, args.d_k, args.d_v, args.ring_slot, args.ring_cap, stream)
			}
		}
		2 {
			has_qr := args.in_a != unsafe { nil } && args.out_q != unsafe { nil }
				&& args.work_r != unsafe { nil } && args.qr_dim > 0
			has_lloyd := args.out_centroids != unsafe { nil } && args.qr_dim >= 3
				&& args.num_levels >= 2 && args.lloyd_iters > 0
			has_kv := args.k_in != unsafe { nil } && args.v_in != unsafe { nil }
				&& args.k_q != unsafe { nil } && args.k_scale_f16 != unsafe { nil }
				&& args.v_q != unsafe { nil } && args.v_scale_f16 != unsafe { nil }
				&& args.kv_rows > 0 && args.kv_dim > 0
			if has_qr || has_lloyd || has_kv {
				return cuda.householder_qr_beta_lloydmax_f32(args.in_a, args.out_q, args.work_r, args.qr_dim, args.out_centroids, args.num_levels, args.lloyd_iters, args.k_in, args.v_in, args.k_q, args.k_scale_f16, args.v_q, args.v_scale_f16, args.contract_err_count, args.kv_rows, args.kv_dim, stream)
			}
		}
		3 {
			if args.q_in != unsafe { nil } && args.k_in != unsafe { nil }
				&& args.v_in != unsafe { nil } && args.g_in != unsafe { nil }
				&& args.beta_in != unsafe { nil } && args.c_in != unsafe { nil }
				&& args.state != unsafe { nil } && args.o_out != unsafe { nil } && args.bh > 0
				&& args.t_len > 0 && args.d_k > 0 && args.d_v > 0 && args.chunk_size > 0 {
				return cuda.kronecker_lstm_chunk_f32(args.q_in, args.k_in, args.v_in, args.g_in, args.beta_in, args.c_in, args.state, args.o_out, args.bh, args.t_len, args.d_k, args.d_v, args.chunk_size, args.allow_neg_eig, args.beta_max, stream)
			}
		}
		else {}
	}
	return 0
}

pub fn dispatch_block_factor_dual_attn(args &BlockFactorDualAttnArgs, stream cuda.Stream) int {
	if args.mode <= 0 {
		return 0
	}
	if args.mode == 1 {
		has_thin := args.thin_a_f16 != unsafe { nil } && args.thin_b_f16 != unsafe { nil }
			&& args.thin_c_f16 != unsafe { nil } && args.thin_m > 0 && args.thin_n > 0
			&& args.thin_k > 0
		has_attn := args.q_f16 != unsafe { nil } && args.k_cache_f16 != unsafe { nil }
			&& args.v_cache_f16 != unsafe { nil } && args.o_out_f16 != unsafe { nil }
			&& args.b_dim > 0 && args.h_q > 0 && args.h_kv > 0 && args.seq_len > 0
			&& args.max_seq >= args.seq_len && args.head_dim > 0 && args.sm_count > 0
			&& args.max_splits > 0
		if has_thin || has_attn {
			return cuda.thin_m_apage_dual_attn_f16(args.thin_a_f16, args.thin_b_f16, args.thin_c_f16, args.thin_m, args.thin_n, args.thin_k, args.q_f16, args.k_cache_f16, args.v_cache_f16, args.k_new_f16, args.v_new_f16, args.cos_pos, args.sin_pos, args.split_partial_o, args.split_partial_m, args.split_partial_l, args.o_out_f16, args.b_dim, args.h_q, args.h_kv, args.seq_len, args.max_seq, args.head_dim, args.sm_count, args.max_splits, args.out_selected_mode, args.out_selected_splits, args.trace_buf, args.trace_cursor, args.trace_cap, args.watchdog_limit, args.watchdog_faults, args.trigger_watchdog_test, stream)
		}
	}
	return 0
}

// block_factor_step_dispatch provides the live, runtime-gated dispatch hook
// invoked from forward_step. Default unarmed descriptors are zero-cost no-ops
// so default decode/prefill/vision paths remain unchanged unless explicitly armed.
pub fn block_factor_step_dispatch(ctx &DispatchCtx, rows int, seq_len int, is_prefill bool, dry_run bool) {
	if dry_run || rows <= 0 || !cuda.is_cuda_enabled() {
		return
	}
	dims := ctx.dims
	gemv_mode := if ctx.cfg.kv_codec == 'block_factor_xor4' {
		1
	} else if ctx.cfg.kv_codec == 'block_factor_moe' {
		2
	} else {
		0
	}
	state_mode := if ctx.cfg.gdn_state_fp8s_mode > 0 && !is_prefill {
		1
	} else if ctx.cfg.kv_codec == 'block_factor_qr' {
		2
	} else if ctx.cfg.kv_codec == 'block_factor_klstm' {
		3
	} else {
		0
	}
	dual_mode := if ctx.cfg.kv_codec == 'block_factor_dual' && seq_len > 0 { 1 } else { 0 }
	_ = dispatch_block_factor_gemv_moe(&BlockFactorGemvMoeArgs{
		mode:          gemv_mode
		x_f16:         ctx.act.normed
		z_scratch_f16: ctx.act.work_x
		y_f16:         ctx.act.attn_out
		gate_f16:      ctx.act.gate_buf
		up_f16:        ctx.act.up_buf
		m_dim:         i32(rows)
		k_dim:         i32(dims.hidden_dim)
		n_dim:         i32(dims.inter_dim)
	}, ctx.streams.compute)
	_ = dispatch_block_factor_state_qr(&BlockFactorStateQrArgs{
		mode:    state_mode
		bh:      i32(dims.gdn_v_heads)
		t_len:   i32(rows)
		d_k:     i32(dims.gdn_k_dim)
		d_v:     i32(dims.gdn_v_dim)
		kv_rows: i32(rows)
		kv_dim:  i32(dims.head_dim)
	}, ctx.streams.compute)
	_ = dispatch_block_factor_dual_attn(&BlockFactorDualAttnArgs{
		mode:        dual_mode
		q_f16:       ctx.act.q_buf
		k_cache_f16: ctx.kv_bufs.flat_kv_k_buf
		v_cache_f16: ctx.kv_bufs.flat_kv_v_buf
		o_out_f16:   ctx.act.attn_out
		b_dim:       i32(rows)
		h_q:         i32(dims.num_q_heads)
		h_kv:        i32(dims.num_kv_heads)
		seq_len:     i32(seq_len)
		max_seq:     i32(ctx.cfg.max_seq_len)
		head_dim:    i32(dims.head_dim)
	}, ctx.streams.compute)
}
