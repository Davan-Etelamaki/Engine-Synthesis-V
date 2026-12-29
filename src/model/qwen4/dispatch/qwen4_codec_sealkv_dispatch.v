module dispatch

import cuda

pub struct CodecQuantSealArgs {
pub mut:
	mode               int
	x                  voidptr
	y                  voidptr
	pre_scale          voidptr
	post_scale         voidptr
	trellis_bytes      voidptr
	scales_f16         voidptr
	out_f16            voidptr
	w_planes           &u32 = unsafe { nil }
	row_scales_f16     voidptr
	out_logits         &f32 = unsafe { nil }
	out_topk_ids       &i32 = unsafe { nil }
	out_topk_vals      &f32 = unsafe { nil }
	out_survivor_count &i32 = unsafe { nil }
	src_f16            voidptr
	out_codes          &u8 = unsafe { nil }
	out_meta_f16       voidptr
	q_f16              voidptr
	sink_k_f16         voidptr
	sink_v_f16         voidptr
	sealed_k_codes     &u8 = unsafe { nil }
	sealed_k_meta_f16  voidptr
	sealed_v_codes     &u8 = unsafe { nil }
	sealed_v_meta_f16  voidptr
	ring_k_f16         voidptr
	ring_v_f16         voidptr
	rows               i32
	cols               i32
	num_tiles          i32
	bits_x2            i32
	codebook_id        i32
	vocab_size         i32
	k_dim              i32
	top_k              i32
	num_vecs           i32
	seq_len            i32
	sink_len           i32
	sealed_tokens      i32
	num_q_heads        i32
	num_kv_heads       i32
	head_dim           i32
	scale              f32
	global_scale       f32
	softcap            f32
	sm_scale           f32
}

pub struct RuntimeCodecArgs {
pub mut:
	mode                 int
	transfer_sms         i32
	aux_sms              i32
	coscheduled_sm_count i32
	out_compute_stream   &voidptr = unsafe { nil }
	out_transfer_stream  &voidptr = unsafe { nil }
	out_aux_stream       &voidptr = unsafe { nil }
	out_active           &i32 = unsafe { nil }
	out_compute_sms      &i32 = unsafe { nil }
	out_transfer_sms     &i32 = unsafe { nil }
	out_aux_sms          &i32 = unsafe { nil }
	compute_stream       voidptr
	transfer_stream      voidptr
	aux_stream           voidptr
	graph                voidptr
	from_nodes           &voidptr = unsafe { nil }
	to_nodes             &voidptr = unsafe { nil }
	edge_types           &i32 = unsafe { nil }
	num_deps             i32
	out_flush_count      &i32 = unsafe { nil }
	d_states             &f32 = unsafe { nil }
	d_packets            voidptr
	d_packet_sizes       &u32 = unsafe { nil }
	d_states_out         &f32 = unsafe { nil }
	d_matrix_status      &i32 = unsafe { nil }
	num_matrices         i32
	packet_stride_bytes  i32
	verify_crc_sync      i32
	q                    voidptr
	k_prefix             voidptr
	v_prefix             voidptr
	k_verify             voidptr
	v_verify             voidptr
	d_tree_mask          &u64 = unsafe { nil }
	d_split_out          &f32 = unsafe { nil }
	d_split_lse          &f32 = unsafe { nil }
	out                  voidptr
	out_lse              &f32 = unsafe { nil }
	bsz                  i32
	verify_len           i32
	prefix_len           i32
	num_q_heads          i32
	num_kv_heads         i32
	head_dim             i32
	num_prefix_splits    i32
	sm_scale             f32
}

pub struct PhotonQsaLoopArgs {
pub mut:
	mode             int
	q                voidptr
	k_fine           voidptr
	v_fine           voidptr
	q_probe          voidptr
	k_coarse         voidptr
	v_coarse         voidptr
	log_m_eff        &f32 = unsafe { nil }
	out              voidptr
	lse_out          &f32 = unsafe { nil }
	k_in_f16         voidptr
	k_rope_out_f16   voidptr
	k_sub_f16_out    voidptr
	k_sub_fp8_out    voidptr
	pos_dev          &i32 = unsafe { nil }
	pos_is_per_token i32
	d_num_pages      &i32 = unsafe { nil }
	page_scores_out  &f32 = unsafe { nil }
	topk_pages_out   &i32 = unsafe { nil }
	selected_k_out   &i32 = unsafe { nil }
	dst_f16          voidptr
	h_cur_f16        voidptr
	h_ref_f16        voidptr
	think_mask_dev   &u8 = unsafe { nil }
	rows             i32
	num_chunks       i32
	chunk_size       i32
	fine_len         i32
	coarse_len       i32
	num_promoted     i32
	num_fine_add     i32
	num_tokens       i32
	bsz              i32
	max_pages        i32
	num_q_heads      i32
	num_kv_heads     i32
	head_dim         i32
	rotary_dim       i32
	k_is_fp8         i32
	min_k            i32
	max_k            i32
	sink_pages       i32
	recent_pages     i32
	n_rows           int
	dim              int
	sm_scale         f32
	rope_base_theta  f32
	mass_thresh      f32
	alpha            f32
	outlier_rms_mult f32
	preserve_rms     bool
}

pub fn dispatch_quant_sealkv(args &CodecQuantSealArgs, stream cuda.Stream) int {
	if args.mode <= 0 {
		return 0
	}
	match args.mode {
		1 {
			if args.x != unsafe { nil } && args.y != unsafe { nil } && args.rows > 0
				&& args.cols > 0 {
				return cuda.had128_tc_mma_f16(args.x, args.y, args.pre_scale, args.post_scale, args.rows, args.cols, args.scale, stream)
			}
		}
		2 {
			if args.trellis_bytes != unsafe { nil } && args.scales_f16 != unsafe { nil }
				&& args.out_f16 != unsafe { nil } && args.num_tiles > 0 {
				return cuda.exl3_pair_codebook_dequant_f16(args.trellis_bytes, args.scales_f16, args.out_f16, args.num_tiles, args.bits_x2, args.codebook_id, args.global_scale, stream)
			}
		}
		3 {
			if args.x != unsafe { nil } && args.w_planes != unsafe { nil }
				&& args.row_scales_f16 != unsafe { nil } && args.out_logits != unsafe { nil }
				&& args.vocab_size > 0 && args.k_dim > 0 {
				return cuda.lmhead_bitplane_prune_f16(args.x, args.w_planes, args.row_scales_f16, args.out_logits, args.out_topk_ids, args.out_topk_vals, args.out_survivor_count, args.vocab_size, args.k_dim, args.top_k, args.softcap, stream)
			}
		}
		4 {
			if args.src_f16 != unsafe { nil } && args.out_codes != unsafe { nil }
				&& args.out_meta_f16 != unsafe { nil } && args.num_vecs > 0 && args.head_dim > 0 {
				return cuda.sealkv_cptc10_encode_f16(args.src_f16, args.out_codes, args.out_meta_f16, args.num_vecs, args.head_dim, stream)
			}
		}
		5 {
			if args.q_f16 != unsafe { nil } && args.out_f16 != unsafe { nil }
				&& args.seq_len > 0 && args.num_q_heads > 0 && args.num_kv_heads > 0
				&& args.head_dim > 0 {
				return cuda.sealkv_cptc10_decode_attn_f16(args.q_f16, args.sink_k_f16, args.sink_v_f16, args.sealed_k_codes, args.sealed_k_meta_f16, args.sealed_v_codes, args.sealed_v_meta_f16, args.ring_k_f16, args.ring_v_f16, args.out_f16, args.seq_len, args.sink_len, args.sealed_tokens, args.num_q_heads, args.num_kv_heads, args.head_dim, args.sm_scale, stream)
			}
		}
		else {}
	}
	return 0
}

pub fn dispatch_runtime_codec(args &RuntimeCodecArgs, stream cuda.Stream) int {
	if args.mode <= 0 {
		return 0
	}
	match args.mode {
		1 {
			if args.out_compute_stream != unsafe { nil } && args.out_transfer_stream != unsafe { nil }
				&& args.out_aux_stream != unsafe { nil } {
				return cuda.green_ctx_create_trio(args.transfer_sms, args.aux_sms, args.coscheduled_sm_count, args.out_compute_stream, args.out_transfer_stream, args.out_aux_stream, args.out_active, args.out_compute_sms, args.out_transfer_sms, args.out_aux_sms)
			}
		}
		2 {
			if args.compute_stream != unsafe { nil } || args.transfer_stream != unsafe { nil }
				|| args.aux_stream != unsafe { nil } {
				return cuda.green_ctx_destroy_trio(args.compute_stream, args.transfer_stream, args.aux_stream)
			}
		}
		3 {
			if args.graph != unsafe { nil } && args.from_nodes != unsafe { nil }
				&& args.to_nodes != unsafe { nil } && args.num_deps > 0 {
				return cuda.graph_add_deps_flushed(args.graph, args.from_nodes, args.to_nodes, args.edge_types, args.num_deps, args.out_flush_count)
			}
		}
		4 {
			if args.d_states != unsafe { nil } && args.d_packets != unsafe { nil }
				&& args.num_matrices > 0 && args.packet_stride_bytes > 0 {
				return cuda.gdn_state_lossless_encode_f32(args.d_states, args.d_packets, args.d_packet_sizes, args.num_matrices, args.packet_stride_bytes, stream)
			}
		}
		5 {
			if args.d_packets != unsafe { nil } && args.d_states_out != unsafe { nil }
				&& args.num_matrices > 0 && args.packet_stride_bytes > 0 {
				return cuda.gdn_state_lossless_decode_f32(args.d_packets, args.d_states_out, args.d_matrix_status, args.num_matrices, args.packet_stride_bytes, args.verify_crc_sync, stream)
			}
		}
		6 {
			if args.q != unsafe { nil } && args.k_verify != unsafe { nil }
				&& args.v_verify != unsafe { nil } && args.out != unsafe { nil }
				&& args.bsz > 0 && args.verify_len > 0 && args.num_q_heads > 0
				&& args.num_kv_heads > 0 && args.head_dim > 0 {
				return cuda.kv_gqa_splitkv_verify_f16(args.q, args.k_prefix, args.v_prefix, args.k_verify, args.v_verify, args.d_tree_mask, args.d_split_out, args.d_split_lse, args.out, args.out_lse, args.bsz, args.verify_len, args.prefix_len, args.num_q_heads, args.num_kv_heads, args.head_dim, args.num_prefix_splits, args.sm_scale, stream)
			}
		}
		else {}
	}
	return 0
}

pub fn dispatch_photon_qsa_loop(args &PhotonQsaLoopArgs, stream cuda.Stream) int {
	if args.mode <= 0 {
		return 0
	}
	match args.mode {
		1 {
			if args.k_fine != unsafe { nil } && args.v_fine != unsafe { nil }
				&& args.k_coarse != unsafe { nil } && args.v_coarse != unsafe { nil }
				&& args.log_m_eff != unsafe { nil } && args.num_chunks > 0 && args.chunk_size > 0 {
				return cuda.photon_lse_compress_f16(args.k_fine, args.v_fine, args.q_probe, args.k_coarse, args.v_coarse, args.log_m_eff, args.num_chunks, args.chunk_size, args.num_kv_heads, args.head_dim, args.sm_scale, stream)
			}
		}
		2 {
			if args.q != unsafe { nil } && args.out != unsafe { nil } && args.rows > 0
				&& args.num_q_heads > 0 && args.num_kv_heads > 0 && args.head_dim > 0 {
				return cuda.photon_lse_hier_attn_f16(args.q, args.k_fine, args.v_fine, args.k_coarse, args.v_coarse, args.log_m_eff, args.out, args.lse_out, args.rows, args.fine_len, args.coarse_len, args.num_q_heads, args.num_kv_heads, args.head_dim, args.sm_scale, stream)
			}
		}
		3 {
			if args.q != unsafe { nil } && args.out != unsafe { nil } && args.lse_out != unsafe { nil }
				&& args.rows > 0 && args.num_q_heads > 0 && args.num_kv_heads > 0
				&& args.head_dim > 0 {
				return cuda.photon_inclusion_exclusion_sub_f16(args.q, args.out, args.lse_out, args.k_coarse, args.v_coarse, args.log_m_eff, args.k_fine, args.v_fine, args.rows, args.num_promoted, args.num_fine_add, args.num_q_heads, args.num_kv_heads, args.head_dim, args.sm_scale, stream)
			}
		}
		4 {
			if args.k_in_f16 != unsafe { nil } && args.k_rope_out_f16 != unsafe { nil }
				&& args.pos_dev != unsafe { nil } && args.num_tokens > 0 && args.num_kv_heads > 0
				&& args.head_dim > 0 {
				return cuda.qsa_subblock8_pool_f16(args.k_in_f16, args.k_rope_out_f16, args.k_sub_f16_out, args.k_sub_fp8_out, args.pos_dev, args.pos_is_per_token, args.num_tokens, args.num_kv_heads, args.head_dim, args.rotary_dim, args.rope_base_theta, stream)
			}
		}
		5 {
			if args.q != unsafe { nil } && args.k_sub_f16_out != unsafe { nil }
				&& args.d_num_pages != unsafe { nil } && args.page_scores_out != unsafe { nil }
				&& args.topk_pages_out != unsafe { nil } && args.selected_k_out != unsafe { nil }
				&& args.bsz > 0 && args.max_pages > 0 {
				return cuda.qsa_subblock8_max_score_topk_f16(args.q, args.k_sub_f16_out, args.d_num_pages, args.page_scores_out, args.topk_pages_out, args.selected_k_out, args.bsz, args.max_pages, args.num_q_heads, args.num_kv_heads, args.head_dim, args.k_is_fp8, args.sm_scale, args.mass_thresh, args.min_k, args.max_k, args.sink_pages, args.recent_pages, stream)
			}
		}
		6 {
			if args.dst_f16 != unsafe { nil } && args.h_cur_f16 != unsafe { nil }
				&& args.h_ref_f16 != unsafe { nil } && args.n_rows > 0 && args.dim > 0 {
				return cuda.loopcd_extrapolate_guarded_f16(args.dst_f16, args.h_cur_f16, args.h_ref_f16, args.think_mask_dev, args.n_rows, args.dim, args.alpha, args.outlier_rms_mult, args.preserve_rms, stream)
			}
		}
		else {}
	}
	return 0
}

// codec_sealkv_step_dispatch provides the live, runtime-gated codec/SealKV dispatch hook
// invoked from forward_step. Default unarmed descriptors are zero-cost no-ops
// so default decode/prefill/vision paths remain unchanged unless explicitly armed.
pub fn codec_sealkv_step_dispatch(ctx &DispatchCtx, rows int, seq_len int, is_prefill bool, dry_run bool) {
	if dry_run || rows <= 0 || !cuda.is_cuda_enabled() {
		return
	}
	dims := ctx.dims
	quant_mode := if ctx.cfg.sealkv_enabled && ctx.cfg.kv_codec == 'sealkv_packed' { 1 } else { 0 }
	codec_mode := if ctx.cfg.aux_stream_overlap && ctx.cfg.kv_codec == 'green_codec' { 1 } else { 0 }
	photon_mode := if ctx.cfg.photon_enabled && !is_prefill && seq_len > 2048 && ctx.cfg.kv_codec == 'photon_ie' {
		1
	} else {
		0
	}
	_ = dispatch_quant_sealkv(&CodecQuantSealArgs{
		mode:    quant_mode
		x:       ctx.act.normed
		y:       ctx.act.attn_out
		out_f16: ctx.act.attn_out
	}, ctx.streams.compute)
	_ = dispatch_runtime_codec(&RuntimeCodecArgs{
		mode:         codec_mode
		transfer_sms: i32(4)
		aux_sms:      i32(4)
	}, ctx.streams.compute)
	_ = dispatch_photon_qsa_loop(&PhotonQsaLoopArgs{
		mode:     photon_mode
		q:        ctx.act.q_buf
		k_fine:   ctx.kv_bufs.photon_fine_k_ring
		v_fine:   ctx.kv_bufs.photon_fine_v_ring
		k_coarse: ctx.kv_bufs.photon_k_coarse
		v_coarse: ctx.kv_bufs.photon_v_coarse
		out:      ctx.act.attn_out
		k_in_f16: ctx.act.k_buf
		head_dim: i32(dims.head_dim)
	}, ctx.streams.compute)
}
