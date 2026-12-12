module model

import cuda

pub struct GivensReservoirArgs {
pub mut:
	mode                int
	acc_f32             &f32 = unsafe { nil }
	wcscales            &f32 = unsafe { nil }
	bias                &f32 = unsafe { nil }
	smooth_next         &f32 = unsafe { nil }
	out_f16             voidptr
	out_q_e2m1          &u8  = unsafe { nil }
	out_scales_e4m3     &u8  = unsafe { nil }
	tile_counters       &u32 = unsafe { nil }
	in_int4_packed      &u32 = unsafe { nil }
	in_f16              voidptr
	scales              &f32 = unsafe { nil }
	pair_indices        &i32 = unsafe { nil }
	pair_angles         &f32 = unsafe { nil }
	dxxt_corr           &f32 = unsafe { nil }
	active_mask         &i32 = unsafe { nil }
	src_f16             voidptr
	dst_f16             voidptr
	out_atom_bytes      &i32 = unsafe { nil }
	write_coords        &f32 = unsafe { nil }
	read_coords         &f32 = unsafe { nil }
	retention_logits    &f32 = unsafe { nil }
	backbone_hidden     &f32 = unsafe { nil }
	bridge_readout      &f32 = unsafe { nil }
	out_write_cells     &i32 = unsafe { nil }
	out_write_phi       &f32 = unsafe { nil }
	out_read_cells      &i32 = unsafe { nil }
	out_read_phi        &f32 = unsafe { nil }
	out_alpha           &f32 = unsafe { nil }
	out_hidden          &f32 = unsafe { nil }
	out_cache_positions &i32 = unsafe { nil }
	acts_f16            voidptr
	abs_sum_f64         &f64 = unsafe { nil }
	fire_counts_f64     &f64 = unsafe { nil }
	sketch_f16          voidptr
	rows                i32
	cols                i32
	had_block_size      i32
	group_size          i32
	k_rot               i32
	reverse             i32
	is_routed_expert    i32
	batch_size          i32
	seq_len             i32
	num_heads           i32
	head_dim            i32
	emit_swizzled       i32
	num_tokens          i32
	hidden_dim          i32
	bump_kind           i32
	num_soft_tokens     i32
	num_prompt_tokens   i32
	n_tok               i32
	num_neurons         i32
	reservoir_cap       i32
	top_k               i32
	domain_id           i32
	num_domains         i32
	store_abs           i32
	src_stride_b        i64
	src_stride_n        i64
	src_stride_h        i64
	dst_stride_b        i64
	dst_stride_n        i64
	dst_stride_h        i64
	m_seen_before       i64
	rng_seed            u64
	global_scale        f32
	bridge_gate_logit   f32
}

pub fn dispatch_givens_reservoir(args GivensReservoirArgs, stream cuda.Stream) int {
	if args.mode <= 0 {
		return 0
	}
	match args.mode {
		1 {
			if args.acc_f32 != unsafe { nil } && args.out_q_e2m1 != unsafe { nil }
				&& args.out_scales_e4m3 != unsafe { nil } && args.rows > 0 && args.cols > 0 {
				return cuda.epilogue_nextlayer_nvfp4_quant_f16(args.acc_f32, args.wcscales, args.bias, args.smooth_next, args.out_f16, args.out_q_e2m1, args.out_scales_e4m3, args.tile_counters, args.rows, args.cols, args.had_block_size, args.global_scale, stream)
			}
		}
		2 {
			if args.out_f16 != unsafe { nil }
				&& (args.in_int4_packed != unsafe { nil } || args.in_f16 != unsafe { nil })
				&& args.rows > 0 && args.cols > 0 && args.group_size > 0 {
				return cuda.givens_rot_lop3_int4_dequant_f16(args.in_int4_packed, args.in_f16, args.scales, args.pair_indices, args.pair_angles, args.dxxt_corr, args.active_mask, args.out_f16, args.rows, args.cols, args.group_size, args.k_rot, args.reverse, args.is_routed_expert, stream)
			}
		}
		3 {
			if args.src_f16 != unsafe { nil } && args.dst_f16 != unsafe { nil }
				&& args.batch_size > 0 && args.seq_len > 0 && args.num_heads > 0
				&& args.head_dim > 0 {
				return cuda.swizzle_atom_nhd_layout_f16(args.src_f16, args.dst_f16, args.out_atom_bytes, args.batch_size, args.seq_len, args.num_heads, args.head_dim, args.src_stride_b, args.src_stride_n, args.src_stride_h, args.dst_stride_b, args.dst_stride_n, args.dst_stride_h, args.emit_swizzled, stream)
			}
		}
		4 {
			if args.write_coords != unsafe { nil } && args.read_coords != unsafe { nil }
				&& args.out_write_cells != unsafe { nil } && args.out_write_phi != unsafe { nil }
				&& args.out_read_cells != unsafe { nil } && args.out_read_phi != unsafe { nil }
				&& args.num_tokens > 0 {
				return cuda.raised_cosine_2d_bump_bridge_f32(args.write_coords, args.read_coords, args.retention_logits, args.backbone_hidden, args.bridge_readout, args.out_write_cells, args.out_write_phi, args.out_read_cells, args.out_read_phi, args.out_alpha, args.out_hidden, args.out_cache_positions, args.num_tokens, args.hidden_dim, args.bump_kind, args.bridge_gate_logit, args.num_soft_tokens, args.num_prompt_tokens, stream)
			}
		}
		5 {
			if args.acts_f16 != unsafe { nil } && args.abs_sum_f64 != unsafe { nil }
				&& args.fire_counts_f64 != unsafe { nil } && args.sketch_f16 != unsafe { nil }
				&& args.n_tok > 0 && args.num_neurons > 0 && args.reservoir_cap > 0
				&& args.top_k > 0 && args.num_domains > 0 {
				return cuda.gpu_algo_r_reservoir_sketch_f16(args.acts_f16, args.abs_sum_f64, args.fire_counts_f64, args.sketch_f16, args.n_tok, args.num_neurons, args.reservoir_cap, args.top_k, args.domain_id, args.num_domains, args.m_seen_before, args.rng_seed, args.store_abs, stream)
			}
		}
		else {}
	}
	return 0
}

// givens_reservoir_step_dispatch provides the live, runtime-gated dispatch hook
// invoked from forward_step. Default unarmed descriptors are zero-cost no-ops
// so default decode/prefill/vision paths remain unchanged unless explicitly armed.
pub fn (m &Qwen4ExpModel) givens_reservoir_step_dispatch(rows int, seq_len int, is_prefill bool, dry_run bool) {
	if dry_run || rows <= 0 || !cuda.is_cuda_enabled() {
		return
	}
	dims := m.model_dims()
	gr_mode := if m.cfg.kv_codec == 'givens_epilogue' {
		1
	} else if m.cfg.kv_codec == 'givens_rot_int4' {
		2
	} else if m.cfg.kv_codec == 'swizzle_nhd' && !is_prefill {
		3
	} else {
		0
	}
	_ = dispatch_givens_reservoir(GivensReservoirArgs{
		mode:       gr_mode
		in_f16:     m.act.normed
		out_f16:    m.act.hidden
		src_f16:    m.act.q_buf
		dst_f16:    m.act.attn_out
		rows:       i32(rows)
		cols:       i32(dims.hidden_dim)
		batch_size: i32(rows)
		seq_len:    i32(seq_len)
		num_heads:  i32(dims.num_q_heads)
		head_dim:   i32(dims.head_dim)
		hidden_dim: i32(dims.hidden_dim)
	}, m.streams.compute)
}
