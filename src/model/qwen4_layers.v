module model

import cuda
import math

fn stream_wait_event(stream cuda.Stream, ev cuda.Event) {
	$if cuda ? {
		if ev != unsafe { nil } {
			C.cudaStreamWaitEvent(voidptr(stream), voidptr(ev), 0)
		}
	}
	_ = stream
	_ = ev
}

fn (m &Qwen4ExpModel) run_linear_on_stream(x voidptr, t LinearTensor, y voidptr, rows int, k_dim int, n_dim int, stream cuda.Stream) int {
	if t.w == unsafe { nil } {
		return cuda.es_err_invalid_arg
	}
	if t.is_exl3 {
		return cuda.gemv_exl3_had(x, t.w, t.suh, t.svh, m.act.work_x, y, i32(rows), i32(k_dim), i32(n_dim), i32(t.bpw), i32(t.cb), stream)
	}
	if t.sc == unsafe { nil } {
		return cuda.gemv_dense(x, t.w, y, i32(rows), i32(k_dim), i32(n_dim), 0, stream)
	}
	if t.bpw == 8 {
		return cuda.gemm_fp8_rowscaled_f16(y, x, t.w, unsafe { &f32(t.sc) }, rows, k_dim, n_dim, voidptr(stream))
	}
	return cuda.gemv_nvfp4(x, t.w, t.sc, t.global_sc, y, i32(rows), i32(k_dim), i32(n_dim), stream)
}

fn (m &Qwen4ExpModel) has_trained_qsa_indexer(lw LayerRuntimeWeights) bool {
	return lw.idx_q_proj != unsafe { nil } && lw.idx_k_proj != unsafe { nil }
}

pub fn (mut m Qwen4ExpModel) run_qsa_trained_indexer_step(lw LayerRuntimeWeights, q_idx voidptr, k_src voidptr, k_blocks voidptr, out_block_ids &i32, out_scores &f32, hot_page_recency &i32, num_tokens int, num_blocks int, top_k int, page_blocks int, token_pos int) ! {
	idx_heads := if m.manifest.cfg.indexer_n_heads > 0 { m.manifest.cfg.indexer_n_heads } else { 4 }
	idx_dim := if m.manifest.cfg.indexer_head_dim > 0 { m.manifest.cfg.indexer_head_dim } else { 128 }
	idx_cr := if m.manifest.cfg.indexer_compress_ratio > 0 { m.manifest.cfg.indexer_compress_ratio } else { 4 }
	if k_src != unsafe { nil } && k_blocks != unsafe { nil } && num_tokens >= idx_cr {
		rc_c := cuda.qsa_indexer_compress_4tok_f16(k_blocks, k_src, num_tokens, idx_heads, idx_dim, idx_cr, m.streams.compute)
		if rc_c != 0 {
			return error('qsa_indexer_compress_4tok_f16 failed: rc=${rc_c}')
		}
	}
	if q_idx != unsafe { nil } && k_blocks != unsafe { nil } && out_block_ids != unsafe { nil } && num_blocks > 0 && top_k > 0 {
		eff_topk := if top_k > 512 { 512 } else { top_k }
		rc_s := cuda.qsa_indexer_score_topk_f16(out_block_ids, out_scores, hot_page_recency, q_idx, k_blocks, lw.idx_q_norm_w, num_blocks, idx_heads, idx_dim, eff_topk, page_blocks, token_pos, m.streams.compute)
		if rc_s != 0 {
			return error('qsa_indexer_score_topk_f16 failed: rc=${rc_s}')
		}
	}
}

pub fn (mut m Qwen4ExpModel) run_specache_proxy_score_step(q_buf voidptr, codes_2bit &u8, scale_zero_f16 voidptr, out_scores_f32 &f32, num_pages int, num_q_heads int, num_kv_heads int, head_dim int) !bool {
	if q_buf == unsafe { nil } || codes_2bit == unsafe { nil } || scale_zero_f16 == unsafe { nil } || out_scores_f32 == unsafe { nil } || num_pages <= 0 {
		return false
	}
	rc := cuda.specache_score_pages_2bit(q_buf, codes_2bit, scale_zero_f16, out_scores_f32, num_pages, num_q_heads, num_kv_heads, head_dim, m.streams.compute)
	if rc != 0 {
		return error('specache_score_pages_2bit failed: rc=${rc}')
	}
	return true
}

fn (mut m Qwen4ExpModel) run_qsa_attention_step(lw LayerRuntimeWeights, layer_label string, has_qsa bool, kv_idx int, qsa_n int, slot0 int, bsz int, rows int, extra_tokens int, kv_len int, start_pos int, hidden_dim int, num_q_heads int, num_kv_heads int, head_dim int, rotary_dim int, eps f32, theta f32, orig_max int, sm_scale f32, unit_bias i32, is_prefill bool, use_indexed_kv bool, uniprefill_probe bool, d_tree_mask &u16, desc_ptr &C.EsGraphDesc, out_buf voidptr) ! {
	if m.act.q_buf == unsafe { nil } || m.act.attn_out == unsafe { nil } || lw.q_proj == unsafe { nil } || lw.k_proj == unsafe { nil } || lw.v_proj == unsafe { nil } {
		return
	}
	q_dim := num_q_heads * head_dim
	kv_dim := num_kv_heads * head_dim
	has_sigmoid_gate := lw.q_out_dim == 2 * q_dim || m.manifest.cfg.output_gate_type == 'sigmoid'
	mut gate_deinterleaved := false
	mut gate_in_up_buf := false
	t_qsa_proj0 := m.prof_mark()
	can_o_suh_had := lw.o_lin.w != unsafe { nil } && lw.o_lin.is_exl3 && lw.o_lin.suh != unsafe { nil }
		&& (q_dim & 127) == 0 && m.act.up_buf != unsafe { nil }
	can_fused_qkv := rows <= 8 && has_sigmoid_gate && lw.q_out_dim == 2 * q_dim
		&& lw.q_lin.is_exl3 && lw.k_lin.is_exl3 && lw.v_lin.is_exl3
		&& lw.q_lin.cb == lw.k_lin.cb && lw.q_lin.cb == lw.v_lin.cb
		&& can_o_suh_had && (hidden_dim & 15) == 0
	if can_fused_qkv {
		rc_qkv := cuda.gemv_exl3_had_qkv_deinterleave(
			m.act.normed,
			lw.q_lin.w, lw.q_lin.suh, lw.q_lin.svh,
			m.act.q_buf, m.act.gate_buf, i32(2 * q_dim), i32(lw.q_lin.bpw), i32(head_dim),
			lw.k_lin.w, lw.k_lin.suh, lw.k_lin.svh,
			m.act.k_buf, i32(kv_dim), i32(lw.k_lin.bpw),
			lw.v_lin.w, lw.v_lin.suh, lw.v_lin.svh,
			m.act.v_buf, i32(kv_dim), i32(lw.v_lin.bpw),
			i32(rows), i32(hidden_dim), i32(lw.q_lin.cb), m.streams.compute)
		if rc_qkv != 0 {
			return error('${layer_label} gemv_exl3_had_qkv_deinterleave failed: rc=${rc_qkv}')
		}
		gate_deinterleaved = true
	} else {
		if has_sigmoid_gate && lw.q_out_dim == 2 * q_dim {
			rc_q := m.run_linear(m.act.normed, lw.q_lin, m.act.gate_buf, rows, hidden_dim, 2 * q_dim)
			if rc_q != 0 {
				return error('${layer_label} q_proj(gated) failed: rc=${rc_q}')
			}
			gate_out_ptr := if can_o_suh_had { m.act.up_buf } else { unsafe { nil } }
			rc_di := cuda.deinterleave_q_gate_f16(m.act.gate_buf, m.act.q_buf, gate_out_ptr, i32(rows), i32(num_q_heads), i32(head_dim), m.streams.compute)
			if rc_di != 0 {
				return error('${layer_label} deinterleave_q_gate_f16 failed: rc=${rc_di}')
			}
			if can_o_suh_had {
				gate_deinterleaved = true
				gate_in_up_buf = true
			}
		} else {
			rc_q := m.run_linear(m.act.normed, lw.q_lin, m.act.q_buf, rows, hidden_dim, q_dim)
			if rc_q != 0 {
				return error('${layer_label} q_proj failed: rc=${rc_q}')
			}
		}
		rc_k := m.run_linear(m.act.normed, lw.k_lin, m.act.k_buf, rows, hidden_dim, kv_dim)
		if rc_k != 0 {
			return error('${layer_label} k_proj failed: rc=${rc_k}')
		}
		rc_v := m.run_linear(m.act.normed, lw.v_lin, m.act.v_buf, rows, hidden_dim, kv_dim)
		if rc_v != 0 {
			return error('${layer_label} v_proj failed: rc=${rc_v}')
		}
	}
	if m.lora_stack.active && m.lora_stack.adapters.len > 0 {
		prefix := 'model.layers.${lw.idx}.self_attn'
		rc_lq := m.lora_stack.apply_module('${prefix}.q_proj', m.act.q_buf, m.act.normed, rows, voidptr(m.streams.compute))
		if rc_lq != 0 {
			return error('${layer_label} lora q_proj failed: rc=${rc_lq}')
		}
		rc_lk := m.lora_stack.apply_module('${prefix}.k_proj', m.act.k_buf, m.act.normed, rows, voidptr(m.streams.compute))
		if rc_lk != 0 {
			return error('${layer_label} lora k_proj failed: rc=${rc_lk}')
		}
		rc_lv := m.lora_stack.apply_module('${prefix}.v_proj', m.act.v_buf, m.act.normed, rows, voidptr(m.streams.compute))
		if rc_lv != 0 {
			return error('${layer_label} lora v_proj failed: rc=${rc_lv}')
		}
	}
	if m.kv_bufs.k_nvfp4 != unsafe { nil } && (kv_idx < 0 || kv_idx >= m.kv_bufs.kv_num_layers) {
		return error('${layer_label} kv_idx ${kv_idx} out of bounds (kv_num_layers=${m.kv_bufs.kv_num_layers})')
	}
	safe_kv_idx := if kv_idx >= 0 && kv_idx < m.kv_bufs.kv_num_layers { kv_idx } else { 0 }
	lk_nvfp4 := unsafe { voidptr(u64(m.kv_bufs.k_nvfp4) + u64(safe_kv_idx) * m.kv_bufs.layer_k_stride) }
	lk_scales := unsafe { voidptr(u64(m.kv_bufs.k_scales_e4m3) + u64(safe_kv_idx) * m.kv_bufs.layer_ks_stride) }
	lk_mean := unsafe { voidptr(u64(m.kv_bufs.k_mean_fp16) + u64(safe_kv_idx) * m.kv_bufs.layer_km_stride) }
	lv_nvfp4 := unsafe { voidptr(u64(m.kv_bufs.v_nvfp4) + u64(safe_kv_idx) * m.kv_bufs.layer_v_stride) }
	lv_scales := unsafe { voidptr(u64(m.kv_bufs.v_scales_e4m3) + u64(safe_kv_idx) * m.kv_bufs.layer_vs_stride) }
	mut l_sk := voidptr(0)
	if m.cfg.sealkv_enabled && m.kv_bufs.sealkv_fp16 != unsafe { nil } && m.kv_bufs.layer_sk_stride > 0 {
		l_sk = unsafe { voidptr(u64(m.kv_bufs.sealkv_fp16) + u64(safe_kv_idx) * m.kv_bufs.layer_sk_stride) }
	}
	ps := if m.cfg.page_size > 0 { m.cfg.page_size } else { 256 }
	qsa_topk_n := if m.manifest.cfg.indexer_budget > 0 {
		pages := (m.manifest.cfg.indexer_budget + ps - 1) / ps
		if pages > 16 { pages } else { 16 }
	} else if m.kv_bufs.qsa_topk > 16 {
		m.kv_bufs.qsa_topk
	} else {
		16
	}
	has_qsa_active := m.cfg.qsa_sparse_enabled && has_qsa && m.kv_bufs.qsa_k_pooled != unsafe { nil }
	mut qsa_max_blocks := m.kv_bufs.max_blocks
	max_slots_qsa := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
	qsa_blk_bytes := u64(2) * u64(num_kv_heads) * u64(head_dim) * 2
	if max_slots_qsa > 0 && qsa_blk_bytes > 0 && m.kv_bufs.layer_qsa_stride > 0 {
		cap_blocks := int(m.kv_bufs.layer_qsa_stride / (u64(max_slots_qsa) * qsa_blk_bytes))
		if cap_blocks > 0 && cap_blocks < qsa_max_blocks {
			qsa_max_blocks = cap_blocks
		}
	}
	lqsa_pooled := if has_qsa_active {
		unsafe { voidptr(u64(m.kv_bufs.qsa_k_pooled) + u64(safe_kv_idx) * m.kv_bufs.layer_qsa_stride) }
	} else {
		unsafe { nil }
	}
	// Fused Q/K RMSNorm + YaRN RoPE + SealKV FP16/NVFP4 KV append + QSA min/max pool (v3).
	// Disabled whenever RoPE positions differ from physical KV slot positions (3D M-RoPE or post-image delta).
	used_fused_qk_kv := rows <= 8 && rows == bsz && !is_prefill
		&& !m.kv_bufs.mrope_active && !m.kv_bufs.rope_pos_active
		&& m.kv_bufs.k_nvfp4 != unsafe { nil } && m.kv_bufs.d_block_table != unsafe { nil }
		&& head_dim <= 512 && (rotary_dim & 1) == 0
	qsa_pooled_fused := used_fused_qk_kv && has_qsa_active && lqsa_pooled != unsafe { nil } && m.kv_bufs.d_slots != unsafe { nil } && qsa_max_blocks > 0
	if used_fused_qk_kv {
		sk_slot_v2 := if l_sk != unsafe { nil } { m.kv_bufs.page_fp16_slot } else { unsafe { &i32(nil) } }
		fuse_pool_ptr := if qsa_pooled_fused { lqsa_pooled } else { unsafe { nil } }
		fuse_slots_ptr := if qsa_pooled_fused { m.kv_bufs.d_slots } else { unsafe { &i32(nil) } }
		fuse_max_blks := if qsa_pooled_fused { i32(qsa_max_blocks) } else { i32(0) }
		rc_fkv := cuda.qk_norm_rope_kv_append_v3(
			m.act.q_buf, m.act.k_buf, m.act.v_buf,
			lw.q_norm_w, lw.k_norm_w,
			m.kv_bufs.d_positions, m.kv_bufs.d_block_table, sk_slot_v2, i32(m.graph_runner.max_seq_pages),
			lk_nvfp4, lk_scales, lv_nvfp4, lv_scales,
			l_sk, unsafe { nil }, lk_mean,
			i32(rows), i32(num_q_heads), i32(num_kv_heads), i32(head_dim),
			i32(ps), i32(0), i32(rotary_dim),
			theta, m.yarn_fac, f32(1.0), f32(orig_max), eps, unit_bias,
			fuse_pool_ptr, fuse_slots_ptr, fuse_max_blks, m.streams.compute)
		if rc_fkv != 0 {
			return error('${layer_label} qk_norm_rope_kv_append_v3 failed: rc=${rc_fkv}')
		}
	} else {
		if lw.q_norm_w != unsafe { nil } {
			rc_qn := cuda.rmsnorm_per_head_f16(m.act.q_buf, lw.q_norm_w, i32(rows), i32(num_q_heads), i32(head_dim), eps, unit_bias, m.streams.compute)
			if rc_qn != 0 {
				return error('${layer_label} q_norm failed: rc=${rc_qn}')
			}
		}
		if lw.k_norm_w != unsafe { nil } {
			rc_kn := cuda.rmsnorm_per_head_f16(m.act.k_buf, lw.k_norm_w, i32(rows), i32(num_kv_heads), i32(head_dim), eps, unit_bias, m.streams.compute)
			if rc_kn != 0 {
				return error('${layer_label} k_norm failed: rc=${rc_kn}')
			}
		}
		rc_rope := if m.kv_bufs.mrope_active && m.kv_bufs.mrope_pos_t != unsafe { nil } {
			m.apply_mrope_3d_f16(rows, num_q_heads, num_kv_heads, head_dim, rotary_dim, theta, orig_max)
		} else {
			rope_pos_ptr := if m.kv_bufs.rope_pos_active && m.kv_bufs.d_rope_positions != unsafe { nil } {
				m.kv_bufs.d_rope_positions
			} else {
				m.kv_bufs.d_positions
			}
			cuda.rope_yarn_f16(m.act.q_buf, m.act.k_buf, rope_pos_ptr, i32(rows), i32(num_q_heads), i32(num_kv_heads), i32(head_dim), i32(rotary_dim), theta, m.yarn_fac, 1.0, 32.0, 1.0, i32(orig_max), m.streams.compute)
		}
		if rc_rope != 0 {
			return error('${layer_label} rope_yarn_f16 failed: rc=${rc_rope}')
		}
	}
	t_qsa_attn0 := m.prof_mark()
	if m.prof.active {
		m.prof.qsa_proj_us += t_qsa_attn0 - t_qsa_proj0
	}
	n_pages := if ps > 0 { (kv_len + ps - 1) / ps } else { 0 }
	total_kv_wv := if kv_len >= start_pos { kv_len + rows } else { start_pos + rows }
	use_wide_fa2 := !is_prefill && bsz == 1 && rows >= 32 && d_tree_mask == unsafe { nil } && total_kv_wv > 0 && total_kv_wv <= 65536 && head_dim <= 256 && (head_dim % 16) == 0 && (num_q_heads % num_kv_heads) == 0 && m.kv_bufs.d_block_table != unsafe { nil } && cuda.is_cuda_enabled()
	use_qsa_topk := !use_wide_fa2 && has_qsa_active && m.kv_bufs.qsa_batch_valid && !is_prefill && (rows <= bsz || bsz == 1) && n_pages >= qsa_topk_n * 2 && m.kv_bufs.qsa_topk_indices != unsafe { nil }
	mut photon_aux_pending := false
	defer {
		if photon_aux_pending {
			m.streams.join_aux()
		}
	}
	if has_qsa && m.kv_bufs.qsa_k_pooled != unsafe { nil } {
		if has_qsa_active {
			if !qsa_pooled_fused {
				rc_qp := cuda.qsa_stage_and_pool_v2(m.act.k_buf, lqsa_pooled, m.kv_bufs.d_seqlens, m.kv_bufs.d_slots, i32(bsz), i32(extra_tokens), i32(qsa_max_blocks), i32(num_kv_heads), i32(head_dim), i32(ps), m.streams.compute)
				if rc_qp != 0 {
					return error('${layer_label} qsa_stage_and_pool_v2 failed: rc=${rc_qp}')
				}
			}
			if use_qsa_topk {
				idx_cr := if m.manifest.cfg.indexer_compress_ratio > 0 { m.manifest.cfg.indexer_compress_ratio } else { 4 }
				idx_num_blocks := (kv_len + idx_cr - 1) / idx_cr
				idx_page_blocks := if ps >= idx_cr && idx_cr > 0 { ps / idx_cr } else { 1 }
				if bsz == 1 && m.has_trained_qsa_indexer(lw) && m.kv_bufs.qsa_idx_k_blocks != unsafe { nil }
					&& m.kv_bufs.qsa_idx_max_blocks >= idx_num_blocks {
					m.run_qsa_trained_indexer_step(lw, m.act.q_buf, m.act.k_buf, m.kv_bufs.qsa_idx_k_blocks,
						m.kv_bufs.qsa_topk_indices, m.kv_bufs.qsa_idx_scores, m.kv_bufs.qsa_idx_recency,
						rows, idx_num_blocks, qsa_topk_n, idx_page_blocks, start_pos)!
				} else {
					rc_qt := cuda.qsa_topk_v3(m.act.q_buf, lqsa_pooled, m.kv_bufs.d_seqlens, m.kv_bufs.d_slots, m.kv_bufs.qsa_topk_indices, i32(bsz), i32(qsa_max_blocks), i32(num_q_heads), i32(num_kv_heads), i32(head_dim), i32(ps), i32(qsa_topk_n), m.streams.compute)
					if rc_qt != 0 {
						return error('${layer_label} qsa_topk_v3 failed: rc=${rc_qt}')
					}
				}
			}
			if bsz == 1 && m.cfg.sparse_spec_enabled && lqsa_pooled != unsafe { nil } && n_pages > qsa_topk_n
				&& m.kv_bufs.specache_codes_2bit != unsafe { nil } && m.kv_bufs.specache_cap_pages >= n_pages {
				if is_prefill || (kv_len % ps) == 0 {
					rc_sp := cuda.specache_pack_k_2bit(lqsa_pooled, m.kv_bufs.specache_codes_2bit, m.kv_bufs.specache_scale_zero, n_pages, num_kv_heads, head_dim, m.streams.compute)
					if rc_sp != 0 {
						return error('${layer_label} specache_pack_k_2bit failed: rc=${rc_sp}')
					}
				}
				if use_qsa_topk && !is_prefill {
					_ = m.run_specache_proxy_score_step(m.act.q_buf, m.kv_bufs.specache_codes_2bit, m.kv_bufs.specache_scale_zero, m.kv_bufs.specache_scores, n_pages, num_q_heads, num_kv_heads, head_dim)!
				}
			}
		}
		if m.cfg.photon_enabled && bsz == 1 && m.kv_bufs.photon_owner_slot == slot0 && m.kv_bufs.photon_fine_k_ring != unsafe { nil }
			&& m.kv_bufs.photon_fine_v_ring != unsafe { nil } && m.kv_bufs.photon_tail_cap > 0 && m.kv_bufs.d_positions != unsafe { nil } {
			rc_pt := cuda.photon_tail_append_f16(m.act.k_buf, m.act.v_buf, m.kv_bufs.photon_fine_k_ring, m.kv_bufs.photon_fine_v_ring, m.kv_bufs.d_positions, i32(rows), i32(m.kv_bufs.photon_tail_cap), i32(num_kv_heads), i32(head_dim), m.streams.compute)
			if rc_pt != 0 {
				return error('${layer_label} photon_tail_append_f16 failed: rc=${rc_pt}')
			}
		}
		if m.cfg.photon_enabled && bsz == 1 && m.kv_bufs.photon_owner_slot == slot0 && is_prefill && rows >= 16 && m.kv_bufs.photon_k_coarse != unsafe { nil } && m.kv_bufs.photon_v_coarse != unsafe { nil } {
			photon_cs := 16
			chunk_off := if start_pos > 0 { start_pos / photon_cs } else { 0 }
			num_chunks := rows / photon_cs
			chunk_bytes := u64(num_kv_heads) * u64(head_dim) * 2
			byte_off := u64(chunk_off) * chunk_bytes
			need_coarse := u64(chunk_off + num_chunks) * chunk_bytes
			if need_coarse <= m.kv_bufs.photon_coarse_stride {
				lk_coarse := unsafe { voidptr(u64(m.kv_bufs.photon_k_coarse) + u64(safe_kv_idx) * m.kv_bufs.photon_coarse_stride + byte_off) }
				lv_coarse := unsafe { voidptr(u64(m.kv_bufs.photon_v_coarse) + u64(safe_kv_idx) * m.kv_bufs.photon_coarse_stride + byte_off) }
				use_photon_aux := m.cfg.aux_stream_overlap && m.streams.aux != unsafe { nil }
				if use_photon_aux {
					m.streams.fork_aux()
				}
				photon_stream := if use_photon_aux { m.streams.aux } else { m.streams.compute }
				rc_pc := cuda.photon_chunk_compress_f16(m.act.k_buf, m.act.v_buf, lk_coarse, lv_coarse, i32(num_chunks), i32(photon_cs), i32(num_kv_heads), i32(head_dim), photon_stream)
				if rc_pc != 0 {
					return error('${layer_label} photon_chunk_compress_f16 failed: rc=${rc_pc}')
				}
				if use_photon_aux {
					photon_aux_pending = true
				}
			}
		}
	}
	if !used_fused_qk_kv && m.kv_bufs.k_nvfp4 != unsafe { nil } {
		if use_indexed_kv && m.kv_bufs.d_positions != unsafe { nil } {
			mut idx_desc := unsafe { *desc_ptr }
			idx_desc.extra_tokens = i32(rows)
			rc_kva := cuda.kv_append_nvfp4_indexed(m.act.k_buf, m.act.v_buf, lk_nvfp4, lk_scales, lk_mean, lv_nvfp4, lv_scales, &idx_desc, m.kv_bufs.d_positions, i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), m.streams.compute)
			if rc_kva != 0 {
				return error('${layer_label} kv_append_nvfp4_indexed failed: rc=${rc_kva}')
			}
		} else {
			rc_kva := cuda.kv_append_nvfp4(m.act.k_buf, m.act.v_buf, lk_nvfp4, lk_scales, lk_mean, lv_nvfp4, lv_scales, desc_ptr, i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), m.streams.compute)
			if rc_kva != 0 {
				return error('${layer_label} kv_append_nvfp4 failed: rc=${rc_kva}')
			}
		}
	}
	if !used_fused_qk_kv && !is_prefill && m.cfg.sealkv_enabled && l_sk != unsafe { nil } {
		cuda.kv_append_fp16(m.act.k_buf, m.act.v_buf, l_sk, m.kv_bufs.page_fp16_slot, desc_ptr, i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), m.streams.compute)
	}
	mut o_in := m.act.attn_out
	mut o_pre_rotated := false
	mut attn_fused_gate_had := false
	mut use_photon_topk := false
	if !is_prefill && !use_wide_fa2 && !use_qsa_topk && m.cfg.photon_enabled && bsz == 1 && m.kv_bufs.photon_owner_slot == slot0 && kv_len > 2048 && n_pages >= qsa_topk_n * 2
		&& m.kv_bufs.photon_k_coarse != unsafe { nil } && m.kv_bufs.photon_coarse_stride > 0
		&& m.kv_bufs.qsa_topk_indices != unsafe { nil } {
		photon_chunk_bytes := u64(num_kv_heads) * u64(head_dim) * 2
		max_photon_chunks := if photon_chunk_bytes > 0 { int(m.kv_bufs.photon_coarse_stride / photon_chunk_bytes) } else { 0 }
		raw_photon_chunks := m.photon_coarse_len_for(slot0)
		eff_photon_chunks := if raw_photon_chunks < max_photon_chunks { raw_photon_chunks } else { max_photon_chunks }
		if eff_photon_chunks > 0 {
			if photon_aux_pending {
				m.streams.join_aux()
				photon_aux_pending = false
			}
			lk_coarse := unsafe { voidptr(u64(m.kv_bufs.photon_k_coarse) + u64(safe_kv_idx) * m.kv_bufs.photon_coarse_stride) }
			rc_ps := cuda.photon_select_pages_f16(
				m.act.q_buf, lk_coarse, m.kv_bufs.d_seqlens, m.kv_bufs.qsa_topk_indices,
				i32(eff_photon_chunks), i32(16), i32(ps),
				i32(num_q_heads), i32(num_kv_heads), i32(head_dim), i32(qsa_topk_n),
				m.streams.compute)
			if rc_ps != 0 {
				return error('${layer_label} photon_select_pages_f16 failed: rc=${rc_ps}')
			}
			if m.kv_bufs.pillar_ema_scores != unsafe { nil } && m.kv_bufs.pillar_topk_pages != unsafe { nil }
				&& m.kv_bufs.pillar_cap_pages >= n_pages && m.kv_bufs.specache_scores != unsafe { nil }
				&& m.kv_bufs.specache_cap_pages >= n_pages {
				_ = cuda.pillar_accumulate_scores_f16(m.kv_bufs.specache_scores, m.kv_bufs.pillar_ema_scores, n_pages, f32(0.85), m.streams.compute)
				_ = cuda.pillar_select_topk_pages(m.kv_bufs.pillar_ema_scores, m.kv_bufs.pillar_topk_pages, n_pages, qsa_topk_n, 2, 4, m.streams.compute)
			}
			use_photon_topk = true
		}
	}
	use_sparse_topk := use_qsa_topk || use_photon_topk
	async_qsa_eligible := m.cfg.async_attn_enabled && bsz == 1 && qsa_n > 0 && kv_idx >= 0
		&& kv_idx < m.qsa_layers.len && lw.o_proj != unsafe { nil }
		&& slot0 >= 0 && m.ensure_async_attn_state(hidden_dim)
		&& slot0 < m.async_attn.max_slots && kv_idx < m.async_attn.num_qsa
	async_decode := async_qsa_eligible && !is_prefill && rows == 1
	async_prefill := async_qsa_eligible && (is_prefill || rows >= 2) && rows >= 1
	mut attn_stream := m.streams.compute
	mut o_out_buf := voidptr(out_buf)
	mut async_state_idx := -1
	mut async_next_p := 0
	mut async_on_aux := false
	if async_decode {
		async_state_idx = slot0 * m.async_attn.num_qsa + kv_idx
		if start_pos == 0 {
			m.async_attn.valid[async_state_idx] = false
			m.async_attn.parity[async_state_idx] = 0
		}
		prev_valid := m.async_attn.valid[async_state_idx]
		prev_p := m.async_attn.parity[async_state_idx] & 1
		async_next_p = if prev_valid { prev_p ^ 1 } else { 0 }
		row_bytes := u64(hidden_dim) * 2
		if m.streams.aux != unsafe { nil } {
			if photon_aux_pending {
				m.streams.join_aux()
				photon_aux_pending = false
			}
			m.streams.fork_aux()
			attn_stream = m.streams.aux
			async_on_aux = true
		}
		if prev_valid && start_pos > 0 {
			prev_eidx := async_state_idx * 2 + prev_p
			if m.async_attn.ev_armed[prev_eidx] {
				stream_wait_event(m.streams.compute, m.async_attn.ev[prev_eidx])
				m.async_attn.ev_armed[prev_eidx] = false
			}
			prev_y := m.async_attn_y_buf(slot0, kv_idx, prev_p)
			cuda.memcpy_async(out_buf, prev_y, row_bytes, cuda.cuda_memcpy_device_to_device, m.streams.compute)
		} else {
			cuda.memset_async(out_buf, 0, row_bytes, m.streams.compute)
		}
		o_out_buf = m.async_attn_y_buf(slot0, kv_idx, async_next_p)
	}
	if !is_prefill && bsz == 1 && rows >= 2 && rows <= 256 && !use_wide_fa2 {
		mut sk_slot := m.kv_bufs.page_fp16_slot
		if l_sk == unsafe { nil } || sk_slot == unsafe { nil } {
			sk_slot = unsafe { nil }
		}
		topk_ptr := if use_sparse_topk {
			m.kv_bufs.qsa_topk_indices
		} else {
			unsafe { &i32(nil) }
		}
		topk_n := if use_sparse_topk {
			i32(qsa_topk_n)
		} else {
			i32(0)
		}
		if d_tree_mask != unsafe { nil } && rows <= 16 {
			rc_tr := cuda.nvfp4_paged_attn_decode_tree(m.act.q_buf, lk_nvfp4, lk_scales, lk_mean, lv_nvfp4, lv_scales, l_sk, sk_slot, desc_ptr, m.act.attn_out, i32(num_q_heads), i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), sm_scale, topk_ptr, topk_n, i32(rows), d_tree_mask, m.streams.compute)
			if rc_tr != 0 {
				return error('${layer_label} paged_attn_decode_tree failed: rc=${rc_tr}')
			}
		} else if rows > 8 {
			can_wide_gated := has_sigmoid_gate && lw.q_out_dim == 2 * q_dim && gate_deinterleaved
				&& (head_dim & 127) == 0 && lw.o_lin.is_exl3
				&& lw.o_lin.suh != unsafe { nil } && lw.o_lin.svh != unsafe { nil }
				&& m.act.up_buf != unsafe { nil }
			local_tail_pages := i32(2)
			if can_wide_gated {
				gate_src := if gate_in_up_buf { m.act.up_buf } else { m.act.gate_buf }
				gate_dst := if gate_in_up_buf { m.act.gate_buf } else { m.act.up_buf }
				rc_wv := cuda.nvfp4_paged_attn_wide_verify_gated(m.act.q_buf, lk_nvfp4, lk_scales, lk_mean, lv_nvfp4, lv_scales, l_sk, sk_slot, desc_ptr, gate_src, lw.o_lin.suh, gate_dst, i32(num_q_heads), i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), sm_scale, topk_ptr, topk_n, local_tail_pages, i32(rows), m.streams.compute)
				if rc_wv != 0 {
					return error('${layer_label} paged_attn_wide_verify_gated failed: rc=${rc_wv}')
				}
				o_in = gate_dst
				o_pre_rotated = true
				attn_fused_gate_had = true
			} else {
				rc_wv := cuda.nvfp4_paged_attn_wide_verify(m.act.q_buf, lk_nvfp4, lk_scales, lk_mean, lv_nvfp4, lv_scales, l_sk, sk_slot, desc_ptr, m.act.attn_out, i32(num_q_heads), i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), sm_scale, topk_ptr, topk_n, local_tail_pages, i32(rows), m.streams.compute)
				if rc_wv != 0 {
					return error('${layer_label} paged_attn_wide_verify failed: rc=${rc_wv}')
				}
			}
		} else {
			rc_mr := cuda.nvfp4_paged_attn_decode_mr_ex(m.act.q_buf, lk_nvfp4, lk_scales, lk_mean, lv_nvfp4, lv_scales, l_sk, sk_slot, desc_ptr, m.act.attn_out, i32(num_q_heads), i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), sm_scale, topk_ptr, topk_n, i32(rows), if kv_len >= 2048 { i32(1) } else { i32(0) }, m.streams.compute)
			if rc_mr != 0 {
				return error('${layer_label} paged_attn_decode_mr failed: rc=${rc_mr}')
			}
		}
	} else if is_prefill || rows > bsz {
		mut sk_slot_pf := m.kv_bufs.page_fp16_slot
		if l_sk == unsafe { nil } || sk_slot_pf == unsafe { nil } {
			sk_slot_pf = unsafe { nil }
		}
		total_kv := if kv_len >= start_pos { kv_len + rows } else { start_pos + rows }
		mut used_flat_fa2 := false
		if is_prefill && rows > 1 && bsz == 1 && start_pos == 0 && kv_len == 0
			&& head_dim <= 256 && (head_dim % 16) == 0 && (num_q_heads % num_kv_heads) == 0
			&& cuda.is_cuda_enabled() {
			// Chunk 1 prefill: pass exact FP16 current-chunk K/V directly to FA2 without NVFP4 dequant round-trip.
			use_triangle_direct := m.cfg.triangle_mix_start_qsa > 0 && qsa_n >= m.cfg.triangle_mix_start_qsa && rows > 1536
			if uniprefill_probe {
				n_blocks := (rows + 63) / 64
				need_sc := u64(n_blocks) * 4
				if m.kv_bufs.d_uniprefill_scores == unsafe { nil } || m.kv_bufs.uniprefill_scores_cap < need_sc {
					if m.kv_bufs.d_uniprefill_scores != unsafe { nil } {
						cuda.stream_synchronize(m.streams.compute)
						cuda.free_device(voidptr(m.kv_bufs.d_uniprefill_scores))
						m.kv_bufs.d_uniprefill_scores = unsafe { nil }
						m.kv_bufs.uniprefill_scores_cap = 0
					}
					cap_sc := if need_sc < u64(4096) { u64(4096) } else { need_sc }
					m.kv_bufs.d_uniprefill_scores = unsafe { &f32(cuda.malloc_device(cap_sc)!) }
					m.kv_bufs.uniprefill_scores_cap = cap_sc
				}
				cuda.memset_async(voidptr(m.kv_bufs.d_uniprefill_scores), 0, need_sc, m.streams.compute)
				rc_fa := cuda.flash_attn_prefill_scored_f16(
					m.act.q_buf, m.act.k_buf, m.act.v_buf,
					m.act.attn_out, i32(rows), i32(rows),
					i32(num_q_heads), i32(num_kv_heads), i32(head_dim),
					sm_scale, i32(0), m.kv_bufs.d_uniprefill_scores, m.streams.compute)
				if rc_fa != 0 {
					return error('${layer_label} flash_attn_prefill_scored_f16 failed: rc=${rc_fa}')
				}
			} else if use_triangle_direct {
				rc_fa := cuda.flash_attn_prefill_triangle_f16(
					m.act.q_buf, m.act.k_buf, m.act.v_buf,
					m.act.attn_out, i32(rows), i32(rows),
					i32(num_q_heads), i32(num_kv_heads), i32(head_dim),
					sm_scale, i32(0), i32(256), i32(1024), i32(256), m.streams.compute)
				if rc_fa != 0 {
					return error('${layer_label} flash_attn_prefill_triangle_f16(direct) failed: rc=${rc_fa}')
				}
			} else {
				rc_fa := cuda.flash_attn_prefill_flat_f16(
					m.act.q_buf, m.act.k_buf, m.act.v_buf,
					m.act.attn_out, i32(rows), i32(rows),
					i32(num_q_heads), i32(num_kv_heads), i32(head_dim),
					sm_scale, i32(0), m.streams.compute)
				if rc_fa != 0 {
					return error('${layer_label} flash_attn_prefill_flat_f16(direct) failed: rc=${rc_fa}')
				}
			}
			used_flat_fa2 = true
		} else if should_use_nvfp4_paged_prefill_gqa_tc(is_prefill, use_wide_fa2 && rows <= 128, start_pos, bsz,
			head_dim, num_q_heads, num_kv_heads, m.kv_bufs.d_block_table != unsafe { nil }, cuda.is_cuda_enabled()) {
			rc_gqa := cuda.nvfp4_paged_prefill_gqa_tc(
				m.act.q_buf, lk_nvfp4, lk_scales, lk_mean, lv_nvfp4, lv_scales,
				l_sk, sk_slot_pf, m.kv_bufs.d_block_table, m.act.attn_out,
				i32(rows), i32(start_pos), i32(total_kv), i32(m.graph_runner.max_seq_pages),
				i32(num_q_heads), i32(num_kv_heads), i32(head_dim), i32(ps),
				sm_scale, unsafe { &i32(nil) }, i32(0), m.streams.compute)
			if rc_gqa != 0 {
				return error('${layer_label} nvfp4_paged_prefill_gqa_tc failed: rc=${rc_gqa}')
			}
			used_flat_fa2 = true
		} else if (is_prefill || use_wide_fa2) && rows > 1 && bsz == 1 && total_kv > 0 && total_kv <= 131072
			&& head_dim <= 256 && (head_dim % 16) == 0 && (num_q_heads % num_kv_heads) == 0
			&& m.kv_bufs.d_block_table != unsafe { nil } && cuda.is_cuda_enabled() {
			need_flat := u64(total_kv) * u64(num_kv_heads) * u64(head_dim) * 2
			if m.kv_bufs.flat_kv_k_buf == unsafe { nil } || m.kv_bufs.flat_kv_v_buf == unsafe { nil } || m.kv_bufs.flat_kv_cap < need_flat {
				if m.kv_bufs.flat_kv_k_buf != unsafe { nil } {
					cuda.stream_synchronize(m.streams.compute)
					cuda.free_device(m.kv_bufs.flat_kv_k_buf)
					m.kv_bufs.flat_kv_k_buf = unsafe { nil }
				}
				if m.kv_bufs.flat_kv_v_buf != unsafe { nil } {
					cuda.free_device(m.kv_bufs.flat_kv_v_buf)
					m.kv_bufs.flat_kv_v_buf = unsafe { nil }
				}
				m.kv_bufs.flat_kv_cap = 0
				free_b_flat, _ := cuda.mem_info_bytes() or { u64(0), u64(0) }
				if free_b_flat > need_flat * 2 + u64(256) * 1024 * 1024 {
					if kb := cuda.malloc_device(need_flat) {
						if vb := cuda.malloc_device(need_flat) {
							m.kv_bufs.flat_kv_k_buf = kb
							m.kv_bufs.flat_kv_v_buf = vb
							m.kv_bufs.flat_kv_cap = need_flat
						} else {
							cuda.free_device(kb)
						}
					}
				}
			}
			if m.kv_bufs.flat_kv_k_buf != unsafe { nil } && m.kv_bufs.flat_kv_v_buf != unsafe { nil } && m.kv_bufs.flat_kv_cap >= need_flat {
				rc_dq := cuda.nvfp4_dequant_kv_layer_f16_kvarn(
					lk_nvfp4, lk_scales, lk_mean, unsafe { nil }, lv_nvfp4, lv_scales,
					l_sk, unsafe { nil }, m.kv_bufs.d_block_table, sk_slot_pf,
					m.kv_bufs.flat_kv_k_buf, m.kv_bufs.flat_kv_v_buf,
					i32(total_kv), i32(num_kv_heads), i32(head_dim), i32(ps), i32(0), m.streams.compute)
				if rc_dq != 0 {
					return error('${layer_label} nvfp4_dequant_kv_layer_f16_kvarn failed: rc=${rc_dq}')
				}
				use_triangle_flat := is_prefill && m.cfg.triangle_mix_start_qsa > 0 && qsa_n >= m.cfg.triangle_mix_start_qsa && total_kv > 1536
				rc_fa := if use_triangle_flat {
					cuda.flash_attn_prefill_triangle_f16(
						m.act.q_buf, m.kv_bufs.flat_kv_k_buf, m.kv_bufs.flat_kv_v_buf,
						m.act.attn_out, i32(rows), i32(total_kv),
						i32(num_q_heads), i32(num_kv_heads), i32(head_dim),
						sm_scale, i32(start_pos), i32(256), i32(1024), i32(256), m.streams.compute)
				} else {
					cuda.flash_attn_prefill_flat_f16(
						m.act.q_buf, m.kv_bufs.flat_kv_k_buf, m.kv_bufs.flat_kv_v_buf,
						m.act.attn_out, i32(rows), i32(total_kv),
						i32(num_q_heads), i32(num_kv_heads), i32(head_dim),
						sm_scale, i32(start_pos), m.streams.compute)
				}
				if rc_fa != 0 {
					return error('${layer_label} flash_attn_prefill_flat_f16 failed: rc=${rc_fa}')
				}
				used_flat_fa2 = true
			}
		}
		if !used_flat_fa2 {
			rc_pa := cuda.nvfp4_paged_attn_prefill(m.act.q_buf, lk_nvfp4, lk_scales, lk_mean, lv_nvfp4, lv_scales, l_sk, sk_slot_pf, desc_ptr, m.act.attn_out, i32(rows), i32(num_q_heads), i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), sm_scale, m.streams.compute)
			if rc_pa != 0 {
				return error('${layer_label} paged_attn_prefill failed: rc=${rc_pa}')
			}
		}
	} else {
		mut sk_slot := m.kv_bufs.page_fp16_slot
		if l_sk == unsafe { nil } || sk_slot == unsafe { nil } {
			sk_slot = unsafe { nil }
		}
		topk_ptr := if use_sparse_topk {
			m.kv_bufs.qsa_topk_indices
		} else {
			unsafe { &i32(nil) }
		}
		topk_n := if use_sparse_topk {
			i32(qsa_topk_n)
		} else {
			i32(0)
		}
		can_fused_decode_gate_had := !is_prefill && rows == 1 && bsz == 1
			&& has_sigmoid_gate && lw.q_out_dim == 2 * q_dim && gate_deinterleaved
			&& (head_dim & 127) == 0 && lw.o_lin.is_exl3
			&& lw.o_lin.suh != unsafe { nil } && lw.o_lin.svh != unsafe { nil }
			&& m.act.up_buf != unsafe { nil }
		can_hydragen := !is_prefill && rows == bsz && bsz >= 2 && m.cfg.hydragen_prefix_enabled
			&& m.kv_bufs.hydragen_active && m.kv_bufs.hydragen_shared_pages >= 2
			&& m.kv_bufs.hydragen_scratch != unsafe { nil } && !use_sparse_topk
			&& head_dim <= 256 && (head_dim % 16) == 0 && m.kv_bufs.d_block_table != unsafe { nil }
		can_photon_hier := use_photon_topk && !is_prefill && rows == 1 && bsz == 1 && kv_len > 32768
			&& m.kv_bufs.photon_fine_k_ring != unsafe { nil } && m.kv_bufs.photon_fine_v_ring != unsafe { nil }
			&& m.kv_bufs.photon_k_coarse != unsafe { nil } && m.kv_bufs.photon_v_coarse != unsafe { nil }
			&& m.kv_bufs.photon_tail_cap > 0
		can_cluster_decode := !is_prefill && rows == 1 && bsz == 1 && m.cfg.kv_codec == 'fp16_cluster'
			&& m.kv_bufs.flat_kv_k_buf != unsafe { nil } && m.kv_bufs.flat_kv_v_buf != unsafe { nil }
			&& kv_len > 0 && m.kv_bufs.flat_kv_cap >= u64(kv_len) * u64(num_kv_heads) * u64(head_dim) * 2
		if can_photon_hier {
			lk_coarse := unsafe { voidptr(u64(m.kv_bufs.photon_k_coarse) + u64(safe_kv_idx) * m.kv_bufs.photon_coarse_stride) }
			lv_coarse := unsafe { voidptr(u64(m.kv_bufs.photon_v_coarse) + u64(safe_kv_idx) * m.kv_bufs.photon_coarse_stride) }
			fine_len := if kv_len < m.kv_bufs.photon_tail_cap { kv_len } else { m.kv_bufs.photon_tail_cap }
			coarse_len := m.photon_coarse_len_for(slot0)
			rc_ph := cuda.photon_hier_attn_decode_f16(m.act.q_buf, m.kv_bufs.photon_fine_k_ring, m.kv_bufs.photon_fine_v_ring, lk_coarse, lv_coarse, m.act.attn_out, i32(rows), i32(fine_len), i32(coarse_len), i32(num_q_heads), i32(num_kv_heads), i32(head_dim), sm_scale, attn_stream)
			if rc_ph != 0 {
				return error('${layer_label} photon_hier_attn_decode_f16 failed: rc=${rc_ph}')
			}
			overlap_chunks := fine_len / 16
			if overlap_chunks > 0 && overlap_chunks <= coarse_len && m.kv_bufs.pillar_ema_scores != unsafe { nil } {
				chunk_bytes_ov := u64(num_kv_heads) * u64(head_dim) * 2
				ov_off := u64(coarse_len - overlap_chunks) * chunk_bytes_ov
				lk_coarse_ov := unsafe { voidptr(u64(lk_coarse) + ov_off) }
				lv_coarse_ov := unsafe { voidptr(u64(lv_coarse) + ov_off) }
				rc_ie := cuda.photon_inclusion_exclusion_sub_f16(m.act.q_buf, m.act.attn_out, m.kv_bufs.pillar_ema_scores, lk_coarse_ov, lv_coarse_ov, m.kv_bufs.pillar_ema_scores, m.kv_bufs.photon_fine_k_ring, m.kv_bufs.photon_fine_v_ring, i32(rows), i32(overlap_chunks), i32(fine_len), i32(num_q_heads), i32(num_kv_heads), i32(head_dim), sm_scale, attn_stream)
				if rc_ie != 0 {
					return error('${layer_label} photon_inclusion_exclusion_sub_f16 failed: rc=${rc_ie}')
				}
			}
		} else if head_dim > 256 && m.kv_bufs.flat_kv_k_buf != unsafe { nil } && m.kv_bufs.flat_kv_v_buf != unsafe { nil } && kv_len > 0 {
			rc_sd := cuda.attn_splitd_m4n2_f16(m.act.q_buf, m.kv_bufs.flat_kv_k_buf, m.kv_bufs.flat_kv_v_buf, m.act.attn_out, i32(bsz), i32(rows), i32(kv_len), i32(num_q_heads), i32(num_kv_heads), i32(head_dim), sm_scale, i32(1), i32(start_pos), attn_stream)
			if rc_sd != 0 {
				return error('${layer_label} attn_splitd_m4n2_f16 failed: rc=${rc_sd}')
			}
		} else if can_cluster_decode {
			gate_ptr := if has_sigmoid_gate && gate_deinterleaved {
				if gate_in_up_buf { m.act.up_buf } else { m.act.gate_buf }
			} else {
				unsafe { nil }
			}
			rc_cl := cuda.attn_cluster_decode_f16(m.act.attn_out, m.act.q_buf, m.kv_bufs.flat_kv_k_buf, m.kv_bufs.flat_kv_v_buf, gate_ptr, kv_len, num_q_heads, num_kv_heads, head_dim, sm_scale, voidptr(attn_stream))
			if rc_cl != 0 {
				return error('${layer_label} attn_cluster_decode_f16 failed: rc=${rc_cl}')
			}
		} else if can_fused_decode_gate_had {
			gate_src := if gate_in_up_buf { m.act.up_buf } else { m.act.gate_buf }
			gate_dst := if gate_in_up_buf { m.act.gate_buf } else { m.act.up_buf }
			rc_da := cuda.nvfp4_paged_attn_decode_gated_suh_had(m.act.q_buf, lk_nvfp4, lk_scales, lk_mean, lv_nvfp4, lv_scales, l_sk, sk_slot, desc_ptr, gate_src, lw.o_lin.suh, gate_dst, i32(num_q_heads), i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), sm_scale, topk_ptr, topk_n, attn_stream)
			if rc_da != 0 {
				return error('${layer_label} paged_attn_decode_gated_suh_had failed: rc=${rc_da}')
			}
			o_in = gate_dst
			o_pre_rotated = true
			attn_fused_gate_had = true
		} else if can_hydragen {
			o_bytes := align_up_256(u64(bsz) * u64(q_dim) * 2)
			lse_bytes := align_up_256(u64(bsz) * u64(num_q_heads) * 4)
			o_pfx := m.kv_bufs.hydragen_scratch
			o_sfx := unsafe { voidptr(u64(m.kv_bufs.hydragen_scratch) + o_bytes) }
			lse_pfx := unsafe { &f32(u64(m.kv_bufs.hydragen_scratch) + o_bytes * 2) }
			lse_sfx := unsafe { &f32(u64(m.kv_bufs.hydragen_scratch) + o_bytes * 2 + lse_bytes) }
			rc_hp := cuda.hydragen_shared_prefix_qsa_f16(m.act.q_buf, lk_nvfp4, lk_scales, lk_mean, lv_nvfp4, lv_scales, l_sk, sk_slot, m.kv_bufs.d_block_table, m.kv_bufs.hydragen_shared_pages, m.kv_bufs.hydragen_shared_len, bsz, num_q_heads, num_kv_heads, head_dim, ps, sm_scale, o_pfx, lse_pfx, m.streams.compute)
			if rc_hp != 0 {
				return error('${layer_label} hydragen_shared_prefix_qsa_f16(prefix) failed: rc=${rc_hp}')
			}
			h_stride := if desc_ptr.max_seq_pages > 0 { int(desc_ptr.max_seq_pages) } else { m.graph_runner.max_seq_pages }
			for b := 0; b < bsz; b++ {
				tot_len_b := if b < m.kv_bufs.hydragen_seq_lens.len {
					m.kv_bufs.hydragen_seq_lens[b]
				} else {
					m.kv_bufs.hydragen_shared_len
				}
				sfx_len := if tot_len_b > m.kv_bufs.hydragen_shared_len {
					tot_len_b - m.kv_bufs.hydragen_shared_len
				} else {
					0
				}
				sfx_pages := if sfx_len > 0 { (sfx_len + ps - 1) / ps } else { 0 }
				q_b := unsafe { voidptr(u64(m.act.q_buf) + u64(b) * u64(q_dim) * 2) }
				bt_b := unsafe { &i32(u64(m.kv_bufs.d_block_table) + (u64(b) * u64(h_stride) + u64(m.kv_bufs.hydragen_shared_pages)) * 4) }
				o_sfx_b := unsafe { voidptr(u64(o_sfx) + u64(b) * u64(q_dim) * 2) }
				lse_sfx_b := unsafe { &f32(u64(lse_sfx) + u64(b) * u64(num_q_heads) * 4) }
				rc_hs := cuda.hydragen_shared_prefix_qsa_f16(q_b, lk_nvfp4, lk_scales, lk_mean, lv_nvfp4, lv_scales, l_sk, sk_slot, bt_b, sfx_pages, sfx_len, 1, num_q_heads, num_kv_heads, head_dim, ps, sm_scale, o_sfx_b, lse_sfx_b, m.streams.compute)
				if rc_hs != 0 {
					return error('${layer_label} hydragen_shared_prefix_qsa_f16(suffix b=${b}) failed: rc=${rc_hs}')
				}
			}
			rc_hm := cuda.hydragen_merge_prefix_suffix_f16(o_pfx, lse_pfx, o_sfx, lse_sfx, m.act.attn_out, bsz, num_q_heads, head_dim, m.streams.compute)
			if rc_hm != 0 {
				return error('${layer_label} hydragen_merge_prefix_suffix_f16 failed: rc=${rc_hm}')
			}
		} else {
			rc_da := cuda.nvfp4_paged_attn_decode(m.act.q_buf, lk_nvfp4, lk_scales, lk_mean, lv_nvfp4, lv_scales, l_sk, sk_slot, desc_ptr, m.act.attn_out, i32(num_q_heads), i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), sm_scale, topk_ptr, topk_n, attn_stream)
			if rc_da != 0 {
				return error('${layer_label} paged_attn_decode failed: rc=${rc_da}')
			}
		}
		if m.cfg.kv_codec == 'relaxkv' && kv_len > orig_max && m.kv_bufs.flat_kv_k_buf != unsafe { nil } && m.act.k_buf != unsafe { nil } {
			_ = cuda.relaxkv_rerope_k_f16(m.act.k_buf, m.kv_bufs.flat_kv_k_buf, rows, num_kv_heads, head_dim, rotary_dim, kv_len - orig_max, theta, m.yarn_fac, attn_stream)
		}
		if m.cfg.kv_codec == 'srh_retro' && rows == 1 && bsz == 1 && m.kv_bufs.srh_head_scores != unsafe { nil } && m.kv_bufs.flat_kv_k_buf != unsafe { nil } {
			_ = cuda.compute_srh_head_scores_f32(m.act.q_buf, m.kv_bufs.flat_kv_k_buf, m.kv_bufs.srh_head_scores, i32(num_q_heads), i32(num_kv_heads), i32(head_dim), attn_stream)
			_ = cuda.retro_attn_revise_f16(m.act.attn_out, m.act.attn_out, m.kv_bufs.srh_head_scores, i32(rows), i32(num_q_heads), i32(head_dim), attn_stream)
		}
	}
	if !attn_fused_gate_had && has_sigmoid_gate && lw.q_out_dim == 2 * q_dim {
		if gate_deinterleaved {
			gate_src := if gate_in_up_buf { m.act.up_buf } else { m.act.gate_buf }
			gate_dst := if gate_in_up_buf { m.act.gate_buf } else { m.act.up_buf }
			rc_sg := cuda.attn_sigmoid_gate_suh_had_f16(m.act.attn_out, gate_src, lw.o_lin.suh, gate_dst, i32(rows), i32(q_dim), attn_stream)
			if rc_sg != 0 {
				return error('${layer_label} attn_sigmoid_gate_suh_had_f16 failed: rc=${rc_sg}')
			}
			o_in = gate_dst
			o_pre_rotated = true
		} else {
			rc_sg := cuda.attn_sigmoid_gate_f16(m.act.gate_buf, m.act.attn_out, m.act.up_buf, i32(rows), i32(num_q_heads), i32(head_dim), attn_stream)
			if rc_sg != 0 {
				return error('${layer_label} attn_sigmoid_gate_f16 failed: rc=${rc_sg}')
			}
			o_in = m.act.up_buf
		}
	}
	t_qsa_o0 := m.prof_mark()
	if m.prof.active {
		m.prof.qsa_attn_us += t_qsa_o0 - t_qsa_attn0
	}
	if lw.o_proj != unsafe { nil } {
		o_work_x := if o_pre_rotated { unsafe { nil } } else { m.act.work_x }
		rc_o := if o_pre_rotated {
			cuda.gemv_exl3_had(o_in, lw.o_lin.w, unsafe { nil }, lw.o_lin.svh, o_work_x, o_out_buf, i32(rows), i32(q_dim), i32(hidden_dim), i32(lw.o_lin.bpw), i32(lw.o_lin.cb), attn_stream)
		} else {
			m.run_linear_on_stream(o_in, lw.o_lin, o_out_buf, rows, q_dim, hidden_dim, attn_stream)
		}
		if rc_o != 0 {
			return error('${layer_label} o_proj failed: rc=${rc_o}')
		}
		if m.lora_stack.active && m.lora_stack.adapters.len > 0 {
			rc_lo := m.lora_stack.apply_module('model.layers.${lw.idx}.self_attn.o_proj', o_out_buf, o_in, rows, voidptr(attn_stream))
			if rc_lo != 0 {
				return error('${layer_label} lora o_proj failed: rc=${rc_lo}')
			}
		}
		if m.prof.active {
			m.prof.qsa_proj_us += m.prof_mark() - t_qsa_o0
		}
	}
	if async_decode && async_state_idx >= 0 {
		next_eidx := async_state_idx * 2 + async_next_p
		if async_on_aux {
			if m.async_attn.ev[next_eidx] == unsafe { nil } {
				m.async_attn.ev[next_eidx] = cuda.event_create()
			}
			_ = cuda.event_record(m.async_attn.ev[next_eidx], attn_stream)
			m.async_attn.ev_armed[next_eidx] = true
			m.async_attn.aux_in_flight = true
		} else {
			m.async_attn.ev_armed[next_eidx] = false
		}
		m.async_attn.parity[async_state_idx] = async_next_p
		m.async_attn.valid[async_state_idx] = true
	} else if async_prefill {
		state_idx := slot0 * m.async_attn.num_qsa + kv_idx
		if start_pos == 0 {
			m.async_attn.valid[state_idx] = false
			m.async_attn.parity[state_idx] = 0
		}
		prev_valid := m.async_attn.valid[state_idx]
		prev_p := m.async_attn.parity[state_idx] & 1
		next_p := if prev_valid { prev_p ^ 1 } else { 0 }
		row_bytes := u64(hidden_dim) * 2
		if prev_valid && start_pos > 0 {
			prev_eidx := state_idx * 2 + prev_p
			if m.async_attn.ev_armed[prev_eidx] {
				stream_wait_event(m.streams.compute, m.async_attn.ev[prev_eidx])
				m.async_attn.ev_armed[prev_eidx] = false
			}
		}
		next_y := m.async_attn_y_buf(slot0, kv_idx, next_p)
		last_row := unsafe { voidptr(u64(out_buf) + u64(rows - 1) * row_bytes) }
		cuda.memcpy_async(next_y, last_row, row_bytes, cuda.cuda_memcpy_device_to_device, m.streams.compute)
		shifted_buf := if m.act.moe_out != unsafe { nil } { m.act.moe_out } else { m.act.attn_out }
		rc_sh := cuda.async_attn_shift_prefill_f16(out_buf, shifted_buf, i32(rows), i32(hidden_dim), i32(1), m.streams.compute)
		if rc_sh != 0 {
			return error('${layer_label} async_attn_shift_prefill_f16 failed: rc=${rc_sh}')
		}
		if start_pos > 0 && prev_valid {
			prev_y := m.async_attn_y_buf(slot0, kv_idx, prev_p)
			cuda.memcpy_async(shifted_buf, prev_y, row_bytes, cuda.cuda_memcpy_device_to_device, m.streams.compute)
		}
		cuda.memcpy_async(out_buf, shifted_buf, u64(rows) * row_bytes, cuda.cuda_memcpy_device_to_device, m.streams.compute)
		m.async_attn.parity[state_idx] = next_p
		m.async_attn.valid[state_idx] = true
		m.async_attn.ev_armed[state_idx * 2 + next_p] = false
	}
}

fn (mut m Qwen4ExpModel) run_moe_exl3_block(lw LayerRuntimeWeights, layer_label string, rows int, hidden_dim int, moe_inter_dim int, shared_inter_dim int, num_experts int, top_k int, prune f32, is_prefill bool) ! {
	if m.act.normed == unsafe { nil } || m.act.moe_out == unsafe { nil } {
		return
	}
	if lw.d_gate_trellis != unsafe { nil } && lw.moe_router != unsafe { nil } && m.act.d_expert_ids != unsafe { nil } && m.act.d_expert_weights != unsafe { nil } {
		t_mr0 := m.prof_mark()
		m.expert_cache.advance_step()
		if num_experts > 0 {
			eid := lw.idx % num_experts
			_, _, _ = m.expert_cache.record_and_ensure_resident(lw.idx, eid)
			if m.moe_managed.cfg.enabled {
				_ = m.moe_managed.access_expert(lw.idx, eid)
			}
			if m.last_routed_experts.len == 0 {
				m.last_routed_experts = [eid]
			} else {
				m.last_routed_experts[0] = eid
			}
		}
		if rows < 2 && lw.shared_expert_folded && lw.shared_expert_gate_w != unsafe { nil } {
			rc_tk := cuda.moe_topk_with_shared_f32(m.act.normed, lw.moe_router, lw.shared_expert_gate_w, m.act.d_expert_ids, m.act.d_expert_weights, m.act.d_shared_gate, i32(rows), i32(hidden_dim), i32(num_experts), i32(top_k), 1, m.streams.compute)
			if rc_tk != 0 {
				return error('${layer_label} moe_topk_with_shared_f32 failed: rc=${rc_tk}')
			}
			if !is_prefill && rows > 1 && m.cfg.moe_spec_budget > 0 {
				rc_mb := cuda.moe_spec_budget_f32(m.act.d_expert_ids, m.act.d_expert_weights, i32(rows), i32(top_k + 1), i32(top_k), i32(num_experts), i32(m.cfg.moe_spec_budget), m.streams.compute)
				if rc_mb != 0 {
					return error('${layer_label} moe_spec_budget_f32(folded_shared) failed: rc=${rc_mb}')
				}
			}
			t_me0 := m.prof_mark()
			if m.prof.active {
				m.prof.moe_route_us += t_me0 - t_mr0
			}
			rc_ex := cuda.moe_experts_exl3_mixed(m.act.normed, m.act.d_expert_ids, m.act.d_expert_weights, lw.d_gate_trellis, lw.d_gate_suh, lw.d_gate_svh, lw.d_up_trellis, lw.d_up_suh, lw.d_up_svh, lw.d_down_trellis, lw.d_down_suh, lw.d_down_svh, m.act.moe_scratch, m.act.moe_out, i32(rows), i32(hidden_dim), i32(moe_inter_dim), i32(top_k + 1), i32(lw.expert_gate_up_bpw), i32(lw.expert_down_bpw), lw.d_gate_bpw, lw.d_up_bpw, lw.d_down_bpw, i32(lw.expert_cb), m.streams.compute)
			if rc_ex != 0 {
				return error('${layer_label} moe_experts_exl3(folded_shared) failed: rc=${rc_ex}')
			}
			if m.prof.active {
				m.prof.moe_experts_us += m.prof_mark() - t_me0
			}
			return
		}
		rc_tk := cuda.moe_topk_f32(m.act.normed, lw.moe_router, m.act.d_expert_ids, m.act.d_expert_weights, m.act.d_shared_gate, lw.shared_expert_gate_w, i32(rows), i32(hidden_dim), i32(num_experts), i32(top_k), prune, m.streams.compute)
		if rc_tk != 0 {
			return error('${layer_label} moe_topk_f32 failed: rc=${rc_tk}')
		}
		if !is_prefill && rows > 1 && m.cfg.moe_spec_budget > 0 {
			rc_mb := cuda.moe_spec_budget_f32(m.act.d_expert_ids, m.act.d_expert_weights, i32(rows), i32(top_k), i32(top_k), i32(num_experts), i32(m.cfg.moe_spec_budget), m.streams.compute)
			if rc_mb != 0 {
				return error('${layer_label} moe_spec_budget_f32 failed: rc=${rc_mb}')
			}
		}
		if !is_prefill && rows >= 2 && m.cfg.moe_conf_topk && m.cfg.moe_conf_thresh > 0.0 {
			rc_sr := cuda.moe_share_redirect_ids(m.act.d_expert_ids, m.act.d_expert_weights, rows, top_k, num_experts, m.cfg.moe_conf_thresh, voidptr(m.streams.compute))
			if rc_sr != 0 {
				return error('${layer_label} moe_share_redirect_ids failed: rc=${rc_sr}')
			}
		}
		t_me0 := m.prof_mark()
		if m.prof.active {
			m.prof.moe_route_us += t_me0 - t_mr0
		}
		has_shared := lw.shared_gate != unsafe { nil } && lw.shared_up != unsafe { nil } && lw.shared_down != unsafe { nil } && m.act.shared_inter_buf != unsafe { nil } && m.act.shared_out_buf != unsafe { nil }
		overlap_shared := has_shared && m.cfg.aux_stream_overlap && m.streams.aux != unsafe { nil } && !m.async_attn.aux_in_flight
		sh_stream := if overlap_shared { m.streams.aux } else { m.streams.compute }
		mut aux_forked := false
		defer { if aux_forked { m.streams.join_aux() } }
		if overlap_shared { m.streams.fork_aux(); aux_forked = true }
		rc_ex := cuda.moe_experts_exl3_mixed(m.act.normed, m.act.d_expert_ids, m.act.d_expert_weights, lw.d_gate_trellis, lw.d_gate_suh, lw.d_gate_svh, lw.d_up_trellis, lw.d_up_suh, lw.d_up_svh, lw.d_down_trellis, lw.d_down_suh, lw.d_down_svh, m.act.moe_scratch, m.act.moe_out, i32(rows), i32(hidden_dim), i32(moe_inter_dim), i32(top_k), i32(lw.routed_gate_up_bpw), i32(lw.routed_down_bpw), lw.d_gate_bpw, lw.d_up_bpw, lw.d_down_bpw, i32(lw.expert_cb), m.streams.compute)
		if rc_ex != 0 { return error('${layer_label} moe_experts_exl3 failed: rc=${rc_ex}') }
		if has_shared {
			rc_sg := if !is_prefill && rows == 1 && !lw.sg_lin.is_exl3 && lw.sg_lin.sc == unsafe { nil } && shared_inter_dim <= 2048 {
				cuda.moe_expdec_smem_f16(m.act.gate_buf, m.act.normed, lw.sg_lin.w, rows, hidden_dim, shared_inter_dim, voidptr(sh_stream))
			} else { m.run_linear_on_stream(m.act.normed, lw.sg_lin, m.act.gate_buf, rows, hidden_dim, shared_inter_dim, sh_stream) }
			if rc_sg != 0 { return error('${layer_label} shared_expert.gate_proj failed: rc=${rc_sg}') }
			if m.lora_stack.active && m.lora_stack.adapters.len > 0 { _ = m.lora_stack.apply_module('model.layers.${lw.idx}.mlp.shared_expert.gate_proj', m.act.gate_buf, m.act.normed, rows, voidptr(sh_stream)) }
			rc_su := m.run_linear_on_stream(m.act.normed, lw.su_lin, m.act.up_buf, rows, hidden_dim, shared_inter_dim, sh_stream)
			if rc_su != 0 { return error('${layer_label} shared_expert.up_proj failed: rc=${rc_su}') }
			if m.lora_stack.active && m.lora_stack.adapters.len > 0 { _ = m.lora_stack.apply_module('model.layers.${lw.idx}.mlp.shared_expert.up_proj', m.act.up_buf, m.act.normed, rows, voidptr(sh_stream)) }
			rc_sw := cuda.swiglu_f16(m.act.gate_buf, m.act.up_buf, m.act.shared_inter_buf, i32(rows), i32(shared_inter_dim), sh_stream)
			if rc_sw != 0 { return error('${layer_label} shared_expert swiglu_f16 failed: rc=${rc_sw}') }
			rc_sd := m.run_linear_on_stream(m.act.shared_inter_buf, lw.sd_lin, m.act.shared_out_buf, rows, shared_inter_dim, hidden_dim, sh_stream)
			if rc_sd != 0 { return error('${layer_label} shared_expert.down_proj failed: rc=${rc_sd}') }
			if m.lora_stack.active && m.lora_stack.adapters.len > 0 { _ = m.lora_stack.apply_module('model.layers.${lw.idx}.mlp.shared_expert.down_proj', m.act.shared_out_buf, m.act.shared_inter_buf, rows, voidptr(sh_stream)) }
			t_se0 := m.prof_mark()
			if m.prof.active { m.prof.moe_experts_us += t_se0 - t_me0 }
			if aux_forked { aux_forked = false; m.streams.join_aux() }
			// Multiply shared expert output by the router's per-row sigmoid gate
			// (d_shared_gate, final value from es_moe_route — do NOT re-sigmoid).
			rc_add := if m.cfg.deterministic && m.act.moe_scratch != unsafe { nil } && lw.shared_expert_gate_w != unsafe { nil } {
				cuda.moe_reduce_gated_shared_f16(m.act.moe_out, m.act.moe_out, m.act.d_expert_weights, m.act.shared_out_buf, voidptr(m.act.d_shared_gate), rows, 1, hidden_dim, true, voidptr(m.streams.compute))
			} else { cuda.gate_scaled_residual_add_f16(m.act.moe_out, m.act.shared_out_buf, m.act.d_shared_gate, i32(rows), i32(hidden_dim), m.streams.compute) }
			if rc_add != 0 { return error('${layer_label} shared_expert gate_scaled_residual_add failed: rc=${rc_add}') }
			if m.prof.active { m.prof.shared_expert_us += m.prof_mark() - t_se0 }
		} else if m.prof.active { m.prof.moe_experts_us += m.prof_mark() - t_me0 }
		return
	}
	if lw.moe_experts != unsafe { nil } {
		cuda.moe_route_and_gemv(m.act.normed, m.act.router_logits, lw.moe_experts, m.act.moe_out, i32(rows), i32(hidden_dim), i32(num_experts), i32(top_k), prune, m.streams.compute)
	}
	if lw.shared_gate != unsafe { nil } && lw.shared_up != unsafe { nil } {
		cuda.swiglu_f16(m.act.gate_buf, m.act.up_buf, m.act.moe_out, i32(rows), i32(hidden_dim), m.streams.compute)
	}
}

fn (mut m Qwen4ExpModel) execute_layer_pipeline(batch ForwardBatch, bsz int, rows int, hidden_dim int, num_q_heads int, num_kv_heads int, head_dim int, rotary_dim int, inter_dim int, num_experts int, top_k int, ple_dim int, ple_emb []f32, deltalog_verify_active bool, desc_ptr &C.EsGraphDesc, mut trace []string) !(int, int, int, int) {
	mut gdn_n := 0
	mut qsa_n := 0
	mut moe_n := 0
	mut gr_n := 0
	mut qsa_layer_idx := 0
	eps := if m.manifest.cfg.rms_norm_eps > 0 { m.manifest.cfg.rms_norm_eps } else { f32(1e-6) }
	orig_max := if m.manifest.cfg.original_max_position_embeddings > 0 {
		m.manifest.cfg.original_max_position_embeddings
	} else if m.manifest.cfg.max_position_embeddings > 0 {
		m.manifest.cfg.max_position_embeddings
	} else {
		32768
	}
	theta := if m.manifest.cfg.rope_theta > 1.0 {
		m.manifest.cfg.rope_theta
	} else {
		f32(1000000.0)
	}
	sm_scale := f32(1.0 / math.sqrt(f64(head_dim)))
	is_dense_arch := m.manifest.cfg.linear_num_value_heads == 0 && m.manifest.cfg.model_type in [
		'qwen3',
		'qwen2',
		'llama',
	]
	hc_mult := if m.manifest.cfg.hc_count > 0 { m.manifest.cfg.hc_count } else { 4 }
	hc_lowrank := if m.manifest.cfg.hc_lowrank > 0 { m.manifest.cfg.hc_lowrank } else { 320 }
	moe_inter_dim := if m.manifest.cfg.moe_intermediate_size > 0 {
		m.manifest.cfg.moe_intermediate_size
	} else {
		inter_dim
	}
	shared_inter_dim := if m.manifest.cfg.shared_expert_intermediate_size > 0 {
		m.manifest.cfg.shared_expert_intermediate_size
	} else {
		moe_inter_dim
	}
	gdn_k_heads := if m.manifest.cfg.linear_num_key_heads > 0 {
		m.manifest.cfg.linear_num_key_heads
	} else {
		16
	}
	gdn_v_heads := if m.manifest.cfg.linear_num_value_heads > 0 {
		m.manifest.cfg.linear_num_value_heads
	} else {
		48
	}
	gdn_k_dim := if m.manifest.cfg.linear_key_head_dim > 0 {
		m.manifest.cfg.linear_key_head_dim
	} else {
		128
	}
	gdn_v_dim := if m.manifest.cfg.linear_value_head_dim > 0 {
		m.manifest.cfg.linear_value_head_dim
	} else {
		128
	}
	gdn_is_sig := if m.manifest.cfg.output_gate_type == 'sigmoid' { i32(1) } else { i32(0) }
	gdn_total := m.manifest.cfg.gdn_layer_count() // ABI v2: layer-term modulus for state strides
	gdn_group := if gdn_k_heads > 0 && gdn_v_heads % gdn_k_heads == 0 {
		gdn_v_heads / gdn_k_heads
	} else {
		-1
	}

	slot0 := if batch.slot_ids.len > 0 { int(batch.slot_ids[0]) } else { 0 }
	start_pos0 := if batch.positions.len > 0 { int(batch.positions[0]) } else { 0 }
	mut cur_rows := rows
	uniprefill_eligible := !batch.dry_run && cuda.is_cuda_enabled() && batch.is_prefill && bsz == 1
		&& m.cfg.uniprefill_keep_ratio < f32(0.999) && rows >= 1024 && start_pos0 == 0
	is_tree_verify := !batch.dry_run && !batch.is_prefill && bsz == 1
		&& batch.tree_parent_idx.len == rows && rows > 1 && rows <= 16
	mut prenorm_ready := false
	mut prenorm_prefill_ready := false
	mut attn_mix_ready := false
	defer {
		if m.async_attn.aux_in_flight {
			m.streams.join_aux()
			m.async_attn.aux_in_flight = false
		}
	}
	for i, l in m.layers {
		if !batch.dry_run && m.loop_adapter.num_passes > 1 {
			lstage := layer_stage(l.idx, m.layers.len)
			if (lstage == .prelude && m.loop_state.current_pass > 0)
				|| (lstage == .coda && m.loop_state.current_pass + 1 < m.loop_adapter.num_passes) {
				if l.kind == .qsa_full_attention {
					qsa_layer_idx++
				}
				continue
			}
		}
		cur_extra := if cur_rows < rows { cur_rows } else { batch.extra_tokens }
		lw := if i < m.layer_weights.len {
			m.layer_weights[i]
		} else {
			LayerRuntimeWeights{ idx: i, kind: l.kind }
		}
		unit_bias := if !is_dense_arch && l.kind == .qsa_full_attention { i32(1) } else { i32(0) }

		if !batch.dry_run && m.tap_dir.len > 0 && l.has_hc_mix && !is_dense_arch && m.hc_slots.streams_f32 != unsafe { nil } {
			m.tap_stage('L${l.idx}:hc.streams_pre_ple', m.hc_slots.streams_f32, cur_rows, hc_mult * hidden_dim, true)!
		}
		if l.has_ple {
			prenorm_ready = false
			prenorm_prefill_ready = false
			attn_mix_ready = false
			if batch.dry_run {
				trace << 'L${l.idx}:ple_inject(rows=${cur_rows},ngram=${m.manifest.cfg.ngram_size})'
			} else {
				t_ple0 := m.prof_mark()
				ple_staged_verify := !batch.is_prefill && bsz == 1 && cur_rows > 1 && batch.staged_gdn && m.cfg.gdn_staged
				ple_parent_ptr := if is_tree_verify { m.gdn_bufs.d_parent_idx } else { unsafe { &i32(nil) } }
				m.execute_ple_injection(lw, batch.slot_ids, cur_rows, hidden_dim, hc_mult, ple_dim, ple_emb, ple_staged_verify, ple_parent_ptr)!
				if m.prof.active {
					m.prof.ple_us += m.prof_mark() - t_ple0
				}
				if m.tap_dir.len > 0 && l.has_hc_mix && !is_dense_arch && lw.attn_hc_norm_w != unsafe { nil } && m.hc_slots.streams_f32 != unsafe { nil } && m.act.residual != unsafe { nil } {
					rc_tp := cuda.hc_collapse_f16(m.hc_slots.streams_f32, lw.attn_hc_norm_w, lw.attn_hc_down_w, lw.attn_hc_up_w, eps, m.act.residual, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
					if rc_tp != 0 {
						return error('layer ${l.idx} tap ple collapse failed: rc=${rc_tp}')
					}
					m.tap_stage('L${l.idx}:ple_injected', m.act.residual, cur_rows, hidden_dim, false)!
				}
			}
		}

		if !batch.dry_run && m.tap_dir.len > 0 && l.has_hc_mix && !is_dense_arch && m.hc_slots.streams_f32 != unsafe { nil } {
			m.tap_stage('L${l.idx}:hc.streams_in', m.hc_slots.streams_f32, cur_rows, hc_mult * hidden_dim, true)!
		}
		if l.has_hc_mix && !is_dense_arch {
			if batch.dry_run {
				trace << 'L${l.idx}:gr_mix_f32(attn,hc_mult=${hc_mult},lowrank=${hc_lowrank})'
			} else if attn_mix_ready {
				attn_mix_ready = false
				prenorm_ready = false
				prenorm_prefill_ready = false
				m.tap_stage('L${l.idx}:hc.normed_attn', m.act.normed, cur_rows, hidden_dim, false)!
			} else if m.hc_slots.streams_f32 != unsafe { nil } && lw.attn_hc_norm_w != unsafe { nil } && lw.attn_hc_down_w != unsafe { nil } && lw.attn_hc_up_w != unsafe { nil } && lw.attn_hc_inject_w != unsafe { nil } {
				t_gr0 := m.prof_mark()
				rc_gm := if m.cfg.power_mode == 'cluster_gr' && cur_rows == 1 && !m.cfg.gr_coop_enabled && m.act.residual != unsafe { nil } {
					cuda.gr_cluster_norm_down_f16(m.act.normed, voidptr(m.hc_slots.streams_f32), lw.attn_hc_norm_w, lw.attn_hc_down_w, cur_rows, hc_mult, hidden_dim, eps, voidptr(m.streams.compute))
				} else if m.cfg.hc_int8 && cur_rows <= 15 && lw.attn_hc_down_i8 != unsafe { nil } && lw.attn_hc_up_i8 != unsafe { nil } && lw.attn_hc_inject_i8 != unsafe { nil } {
					if prenorm_ready {
						cuda.gr_mix_int8_prenorm_f32(m.hc_slots.streams_f32, lw.attn_hc_norm_w, lw.attn_hc_down_i8, lw.attn_hc_down_sc, lw.attn_hc_up_i8, lw.attn_hc_up_sc, lw.attn_hc_inject_i8, lw.attn_hc_inject_sc, eps, m.hc_slots.post_a_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
					} else {
						cuda.gr_mix_int8_f32(m.hc_slots.streams_f32, lw.attn_hc_norm_w, lw.attn_hc_down_i8, lw.attn_hc_down_sc, lw.attn_hc_up_i8, lw.attn_hc_up_sc, lw.attn_hc_inject_i8, lw.attn_hc_inject_sc, eps, m.hc_slots.post_a_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
					}
				} else if prenorm_prefill_ready && cur_rows > 15 {
					cuda.gr_mix_prenorm_f32(m.hc_slots.streams_f32, lw.attn_hc_norm_w, lw.attn_hc_down_w, lw.attn_hc_up_w, lw.attn_hc_inject_w, eps, m.hc_slots.post_a_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
				} else {
					cuda.gr_mix_f32(m.hc_slots.streams_f32, lw.attn_hc_norm_w, lw.attn_hc_down_w, lw.attn_hc_up_w, lw.attn_hc_inject_w, eps, m.hc_slots.post_a_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
				}
				prenorm_ready = false
				prenorm_prefill_ready = false
				if rc_gm != 0 {
					return error('layer ${l.idx} attn gr_mix_f32 failed: rc=${rc_gm}')
				}
				if m.prof.active {
					m.prof.gr_mix_us += m.prof_mark() - t_gr0
				}
				m.tap_stage('L${l.idx}:hc.normed_attn', m.act.normed, cur_rows, hidden_dim, false)!
			}
		} else {
			prenorm_ready = false
			prenorm_prefill_ready = false
			attn_mix_ready = false
			if batch.dry_run {
				trace << 'L${l.idx}:es_rmsnorm_f16(rows=${cur_rows},dim=${hidden_dim},unit_offset=${unit_bias})'
			} else if m.act.hidden != unsafe { nil } && m.act.normed != unsafe { nil } && lw.in_norm_w != unsafe { nil } {
				rc := cuda.rmsnorm_f16(m.act.hidden, lw.in_norm_w, unsafe { nil }, m.act.normed, i32(cur_rows), i32(hidden_dim), eps, 0, unit_bias, m.streams.compute)
				if rc != 0 {
					return error('layer ${l.idx} rmsnorm failed: rc=${rc}')
				}
			}
		}

		if !batch.dry_run {
			m.tap_stage('L${l.idx}:in_norm', m.act.normed, cur_rows, hidden_dim, false)!
		}
		if l.kind == .gated_delta_net {
			gdn_n++
			// Normal decode (rows==1) and prefill update base->base in-place.
			// Speculative verify (rows>1, !is_prefill, staged_gdn) writes stage
			// without corrupting base; caller commits or replays accepted tokens.
			staged_mode := if !batch.is_prefill && cur_rows > 1 && batch.staged_gdn && m.cfg.gdn_staged {
				i32(1)
			} else {
				i32(0)
			}
			if batch.dry_run {
				trace << 'L${l.idx}:es_gdn_step_v2(bsz=${bsz},staged=${staged_mode})+gdn_gated_rmsnorm_f16'
			} else if lw.gdn_qkvz != unsafe { nil } && lw.gdn_conv_w != unsafe { nil } && m.act.attn_out != unsafe { nil } {
				qkv_dim := 2 * gdn_k_heads * gdn_k_dim + gdn_v_heads * gdn_v_dim
				z_dim := gdn_v_heads * gdn_v_dim
				t_gp0 := m.prof_mark()
				if m.gdn_bufs.a_log_f32 == unsafe { nil } || m.gdn_bufs.dt_bias_f32 == unsafe { nil } {
					return error('layer ${l.idx}: gdn f32 param bands absent (ABI v2 requires widened A_log/dt_bias)')
				}
				can_dual_ab := cur_rows <= 8 && lw.gdn_a_lin.w != unsafe { nil } && !lw.gdn_a_lin.is_exl3 && lw.gdn_a_lin.sc == unsafe { nil }
					&& lw.gdn_b_lin.w != unsafe { nil } && !lw.gdn_b_lin.is_exl3 && lw.gdn_b_lin.sc == unsafe { nil }
				use_aux_ab := m.cfg.aux_stream_overlap && !batch.is_prefill && can_dual_ab && m.streams.aux != unsafe { nil }
				if use_aux_ab {
					m.streams.fork_aux()
					rc_ab := cuda.gemv_dense_dual(m.act.normed, lw.gdn_a_lin.w, m.act.gdn_a_buf, i32(gdn_v_heads), lw.gdn_b_lin.w, m.act.gdn_b_buf, i32(gdn_v_heads), i32(cur_rows), i32(hidden_dim), m.streams.aux)
					if rc_ab != 0 {
						return error('layer ${l.idx} gdn_a+b gemv_dense_dual(aux) failed: rc=${rc_ab}')
					}
				}
				if cur_rows <= 8 && lw.gdn_lin.is_exl3 && lw.gdn_z_lin.w != unsafe { nil } && lw.gdn_z_lin.is_exl3 && lw.gdn_lin.cb == lw.gdn_z_lin.cb {
					rc_dual := cuda.gemv_exl3_had_dual(
						m.act.normed,
						lw.gdn_lin.w, lw.gdn_lin.suh, lw.gdn_lin.svh, m.act.q_buf, i32(qkv_dim), i32(lw.gdn_lin.bpw),
						lw.gdn_z_lin.w, lw.gdn_z_lin.suh, lw.gdn_z_lin.svh, m.act.gate_buf, i32(z_dim), i32(lw.gdn_z_lin.bpw),
						i32(cur_rows), i32(hidden_dim), i32(lw.gdn_lin.cb), m.streams.compute)
					if rc_dual != 0 {
						return error('layer ${l.idx} gdn_qkv+z gemv_exl3_had_dual failed: rc=${rc_dual}')
					}
				} else {
					rc_gdn_proj := m.run_linear(m.act.normed, lw.gdn_lin, m.act.q_buf, cur_rows, hidden_dim, qkv_dim)
					if rc_gdn_proj != 0 {
						return error('layer ${l.idx} gdn_qkv_proj failed: rc=${rc_gdn_proj}')
					}
					if lw.gdn_z_lin.w != unsafe { nil } {
						rc_z := m.run_linear(m.act.normed, lw.gdn_z_lin, m.act.gate_buf, cur_rows, hidden_dim, z_dim)
						if rc_z != 0 {
							return error('layer ${l.idx} gdn_z_proj failed: rc=${rc_z}')
						}
					}
				}
				if use_aux_ab {
					m.streams.join_aux()
				} else if can_dual_ab {
					rc_ab := cuda.gemv_dense_dual(m.act.normed, lw.gdn_a_lin.w, m.act.gdn_a_buf, i32(gdn_v_heads), lw.gdn_b_lin.w, m.act.gdn_b_buf, i32(gdn_v_heads), i32(cur_rows), i32(hidden_dim), m.streams.compute)
					if rc_ab != 0 {
						return error('layer ${l.idx} gdn_a+b gemv_dense_dual failed: rc=${rc_ab}')
					}
				} else {
					rc_a := m.run_linear(m.act.normed, lw.gdn_a_lin, m.act.gdn_a_buf, cur_rows, hidden_dim, gdn_v_heads)
					if rc_a != 0 {
						return error('layer ${l.idx} gdn_a_proj failed: rc=${rc_a}')
					}
					rc_b := m.run_linear(m.act.normed, lw.gdn_b_lin, m.act.gdn_b_buf, cur_rows, hidden_dim, gdn_v_heads)
					if rc_b != 0 {
						return error('layer ${l.idx} gdn_b_proj failed: rc=${rc_b}')
					}
				}
				if m.prof.active {
					m.prof.gdn_proj_us += m.prof_mark() - t_gp0
				}
				if m.lora_stack.active && m.lora_stack.adapters.len > 0 {
					_ = m.lora_stack.apply_module('model.layers.${l.idx}.linear_attn.in_proj_qkv', m.act.q_buf, m.act.normed, cur_rows, voidptr(m.streams.compute))
				}
				// Boot #4 G-T1 input-side seam (LA preferred path): tap the exact
				// tensors fed to the v2 step kernel so gold reconstructs gdn_out
				// host-side from boot #4's own bins (selector L*:*, eager-only).
				m.tap_stage('L${l.idx}:gdn_qkv', m.act.q_buf, cur_rows, qkv_dim, false)!
				m.tap_stage('L${l.idx}:gdn_a', m.act.gdn_a_buf, cur_rows, gdn_v_heads, false)!
				m.tap_stage('L${l.idx}:gdn_b', m.act.gdn_b_buf, cur_rows, gdn_v_heads, false)!
				if lw.gdn_z_lin.w != unsafe { nil } {
					m.tap_stage('L${l.idx}:gdn_z', m.act.gate_buf, cur_rows, z_dim, false)!
				}
				// conv1d weights are load-time constants (qkv_dim x GDN_K=4, f16,
				// row-major per kernel indexing) — one receipt per selected layer.
				m.tap_stage('L${l.idx}:gdn_conv_w', lw.gdn_conv_w, qkv_dim, 4, false)!
				if lw.gdn_conv_b != unsafe { nil } {
					m.tap_stage('L${l.idx}:gdn_conv_b', lw.gdn_conv_b, qkv_dim, 1, false)!
				}
				t_grc0 := m.prof_mark()
				eff_dl_win := if m.cfg.gdn_deltalog_window > 0 {
					m.cfg.gdn_deltalog_window
				} else if deltalog_verify_active {
					m.gdn_bufs.deltalog_window
				} else {
					0
				}
				use_deltalog := !batch.is_prefill && cur_rows > 1 && (deltalog_verify_active || (eff_dl_win > 0 && cur_rows <= eff_dl_win))
					&& m.gdn_bufs.deltalog_k != unsafe { nil }
					&& m.gdn_bufs.deltalog_window >= cur_rows
				use_verify_ckpt := !use_deltalog && staged_mode == 1 && bsz == 1 && cur_rows <= gdn_max_verify_steps
					&& m.gdn_bufs.verify_conv_ring != unsafe { nil } && m.gdn_bufs.verify_ssm_ring != unsafe { nil }
					&& slot0 >= 0 && slot0 < m.cfg.max_batch_size
				use_proj_keep := !use_deltalog && !use_verify_ckpt && !batch.is_prefill && bsz == 1
					&& staged_mode == 1 && cur_rows > 1 && cur_rows <= gdn_proj_keep_max_rows
					&& m.gdn_bufs.proj_keep_active && m.gdn_bufs.proj_keep_base != unsafe { nil }
					&& m.gdn_bufs.proj_keep_cap_rows >= cur_rows
					&& m.gdn_bufs.stage_conv_state != unsafe { nil } && m.gdn_bufs.stage_ssm_state != unsafe { nil }
				gdn_idx := gdn_n - 1
				use_gdn_ef := m.cfg.gdn_state_ef_enabled && m.cfg.gdn_state_f16
					&& m.gdn_bufs.base_ssm_err_i4 != unsafe { nil }
					&& m.gdn_bufs.stage_ssm_err_i4 != unsafe { nil }
				use_gdn_int8 := !batch.is_prefill && cur_rows == 1 && m.cfg.gdn_state_int8
					&& !use_deltalog && !use_verify_ckpt
					&& m.gdn_bufs.base_ssm_i8 != unsafe { nil } && m.gdn_bufs.base_ssm_scales != unsafe { nil }
					&& gdn_k_dim == gdn_v_dim && (gdn_v_dim & 63) == 0
					&& (!use_gdn_ef || gdn_idx >= 1)
				use_gdn_fp8s := m.gdn_fp8s_active() && !is_tree_verify && !use_deltalog && !use_verify_ckpt && !use_proj_keep
					&& m.gdn_bufs.base_ssm_fp8s != unsafe { nil } && m.gdn_bufs.base_ssm_fp8s_scales != unsafe { nil }
					&& m.gdn_bufs.stage_ssm_fp8s != unsafe { nil } && m.gdn_bufs.stage_ssm_fp8s_scales != unsafe { nil }
				use_gdn_kh_direct := batch.is_prefill && gdn_k_dim == 128 && gdn_v_dim == 128
					&& gdn_v_heads == 32 && gdn_k_heads == 16 && !use_gdn_fp8s && !use_deltalog
				use_tree_strahler := is_tree_verify && m.gdn_bufs.d_parent_idx != unsafe { nil }
					&& m.gdn_bufs.proj_keep_base != unsafe { nil } && m.gdn_bufs.proj_keep_cap_rows >= cur_rows
				use_gdn_fused_norm_had := !batch.is_prefill && cur_rows == 1 && bsz == 1
					&& m.cfg.gdn_state_f16 && !use_gdn_int8 && !use_gdn_fp8s && !use_deltalog && !use_verify_ckpt
					&& lw.gdn_out_lin.is_exl3 && lw.gdn_out_lin.suh != unsafe { nil }
					&& lw.gdn_norm_w != unsafe { nil } && lw.gdn_z_lin.w != unsafe { nil }
					&& gdn_v_dim == 128 && gdn_k_dim == 128 && m.act.up_buf != unsafe { nil }
					&& m.tap_dir.len == 0
				mut gdn_fused_norm_done := false
				dl_parent_ptr := if is_tree_verify { m.gdn_bufs.d_parent_idx } else { unsafe { &i32(nil) } }
				rc := if use_tree_strahler {
					li_pk := u64(gdn_idx)
					keep_qkv_li := unsafe { voidptr(u64(m.gdn_bufs.proj_keep_qkv) + li_pk * m.gdn_bufs.proj_keep_qkv_stride) }
					keep_a_li := unsafe { voidptr(u64(m.gdn_bufs.proj_keep_a) + li_pk * m.gdn_bufs.proj_keep_ab_stride) }
					keep_b_li := unsafe { voidptr(u64(m.gdn_bufs.proj_keep_b) + li_pk * m.gdn_bufs.proj_keep_ab_stride) }
					conv_hist_li := unsafe { voidptr(u64(m.gdn_bufs.proj_keep_conv_hist) + li_pk * m.gdn_bufs.proj_keep_conv_stride) }
					a_log_li := unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }
					dt_bias_li := unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }
					state_is_f16 := if m.cfg.gdn_state_f16 { i32(1) } else { i32(0) }
					cuda.gdn_tree_verify_strahler_v2(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.act.gdn_a_buf, m.act.gdn_b_buf, a_log_li, dt_bias_li, m.gdn_bufs.d_parent_idx, m.kv_bufs.d_slots, i32(slot0), keep_qkv_li, keep_a_li, keep_b_li, conv_hist_li, m.act.attn_out, i32(cur_rows), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_group), i32(gdn_idx), state_is_f16, m.streams.compute)
				} else if use_gdn_fp8s {
					cuda.gdn_step_v2_fp8s_state(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_fp8s, m.gdn_bufs.base_ssm_fp8s_scales, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_fp8s, m.gdn_bufs.stage_ssm_fp8s_scales, m.act.gdn_a_buf, m.act.gdn_b_buf, unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }, unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }, m.kv_bufs.d_slots, m.act.attn_out, i32(bsz), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_group), i32(gdn_idx), staged_mode, i32(m.cfg.gdn_state_fp8s_mode), m.gdn_fp32_mask(), m.streams.compute)
				} else if use_gdn_kh_direct {
					state_is_f16 := if m.cfg.gdn_state_f16 { i32(1) } else { i32(0) }
					cuda.gdn_prefill_kh_direct_v2(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_state, m.act.gdn_a_buf, m.act.gdn_b_buf, unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }, unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }, m.kv_bufs.d_slots, m.act.attn_out, i32(bsz), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_group), i32(gdn_idx), staged_mode, state_is_f16, m.streams.compute)
				} else if use_deltalog {
					if m.cfg.gdn_state_f16 {
						cuda.gdn_deltalog_step_f16state(m.act.q_buf, m.act.gdn_a_buf, m.act.gdn_b_buf, lw.gdn_conv_w, lw.gdn_conv_b, unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }, unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.deltalog_conv_ring, m.gdn_bufs.deltalog_k, m.gdn_bufs.deltalog_delta, m.gdn_bufs.deltalog_g, m.gdn_bufs.d_log_len, m.kv_bufs.d_slots, dl_parent_ptr, m.act.attn_out, i32(bsz), i32(cur_extra), i32(gdn_k_heads), i32(gdn_v_heads), i32(gdn_k_dim), i32(gdn_v_dim), i32(m.cfg.max_batch_size), i32(m.gdn_bufs.deltalog_window), i32(gdn_idx), m.streams.compute)
					} else {
						cuda.gdn_deltalog_step_f32(m.act.q_buf, m.act.gdn_a_buf, m.act.gdn_b_buf, lw.gdn_conv_w, lw.gdn_conv_b, unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }, unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.deltalog_conv_ring, m.gdn_bufs.deltalog_k, m.gdn_bufs.deltalog_delta, m.gdn_bufs.deltalog_g, m.gdn_bufs.d_log_len, m.kv_bufs.d_slots, dl_parent_ptr, m.act.attn_out, i32(bsz), i32(cur_extra), i32(gdn_k_heads), i32(gdn_v_heads), i32(gdn_k_dim), i32(gdn_v_dim), i32(m.cfg.max_batch_size), i32(m.gdn_bufs.deltalog_window), i32(gdn_idx), m.streams.compute)
					}
				} else if use_gdn_int8 && use_gdn_ef {
					cuda.gdn_v2_decode_int8_ef_f16(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_i8, m.gdn_bufs.base_ssm_scales, m.gdn_bufs.base_ssm_err_i4, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_i8, m.gdn_bufs.stage_ssm_scales, m.gdn_bufs.stage_ssm_err_i4, m.act.gdn_a_buf, m.act.gdn_b_buf, unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }, unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }, m.kv_bufs.d_slots, m.act.attn_out, i32(bsz), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_group), i32(gdn_idx), staged_mode, m.streams.compute)
				} else if use_gdn_int8 {
					cuda.gdn_step_v2_int8state(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_i8, m.gdn_bufs.base_ssm_scales, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_i8, m.gdn_bufs.stage_ssm_scales, m.act.gdn_a_buf, m.act.gdn_b_buf, unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }, unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }, m.kv_bufs.d_slots, m.act.attn_out, i32(bsz), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_group), i32(gdn_idx), staged_mode, m.streams.compute)
				} else if use_gdn_fused_norm_had {
					gdn_fused_norm_done = true
					cuda.gdn_step_v2_f16state_fused_norm_had(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_state, m.act.gdn_a_buf, m.act.gdn_b_buf, unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }, unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }, m.kv_bufs.d_slots, m.act.attn_out, m.act.gate_buf, lw.gdn_norm_w, lw.gdn_out_lin.suh, m.act.up_buf, eps, gdn_is_sig, i32(bsz), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_group), i32(gdn_n - 1), staged_mode, m.streams.compute)
				} else if use_verify_ckpt {
					cs_v, ss_v := m.gdn_strides()
					conv_elems := i64(cs_v / 2)
					ssm_elems := i64(if m.cfg.gdn_state_f16 { ss_v / 2 } else { ss_v / 4 })
					step_conv_stride := i64(gdn_total) * conv_elems
					step_ssm_stride := i64(gdn_total) * ssm_elems
					li_u64 := u64(gdn_n - 1)
					slot_u64 := u64(slot0)
					base_conv_li := unsafe { voidptr(u64(m.gdn_bufs.base_conv_state) + (li_u64 * u64(m.cfg.max_batch_size) + slot_u64) * cs_v) }
					base_ssm_li := unsafe { voidptr(u64(m.gdn_bufs.base_ssm_state) + (li_u64 * u64(m.cfg.max_batch_size) + slot_u64) * ss_v) }
					verify_conv_li := unsafe { voidptr(u64(m.gdn_bufs.verify_conv_ring) + li_u64 * cs_v) }
					verify_ssm_li := unsafe { voidptr(u64(m.gdn_bufs.verify_ssm_ring) + li_u64 * ss_v) }
					if m.cfg.gdn_state_f16 {
						cuda.gdn_step_v2_f16state_ckpt(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, base_conv_li, base_ssm_li, verify_conv_li, verify_ssm_li, m.act.gdn_a_buf, m.act.gdn_b_buf, unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }, unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }, unsafe { &i32(nil) }, m.act.attn_out, i32(1), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(1), i32(1), i32(gdn_group), i32(0), i32(1), step_conv_stride, step_ssm_stride, m.streams.compute)
					} else {
						cuda.gdn_step_v2_ckpt(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, base_conv_li, base_ssm_li, verify_conv_li, verify_ssm_li, m.act.gdn_a_buf, m.act.gdn_b_buf, unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }, unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }, unsafe { &i32(nil) }, m.act.attn_out, i32(1), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(1), i32(1), i32(gdn_group), i32(0), i32(1), step_conv_stride, step_ssm_stride, m.streams.compute)
					}
				} else if use_proj_keep {
					li_pk := u64(gdn_idx)
					keep_qkv_li := unsafe { voidptr(u64(m.gdn_bufs.proj_keep_qkv) + li_pk * m.gdn_bufs.proj_keep_qkv_stride) }
					keep_a_li := unsafe { voidptr(u64(m.gdn_bufs.proj_keep_a) + li_pk * m.gdn_bufs.proj_keep_ab_stride) }
					keep_b_li := unsafe { voidptr(u64(m.gdn_bufs.proj_keep_b) + li_pk * m.gdn_bufs.proj_keep_ab_stride) }
					conv_hist_li := unsafe { voidptr(u64(m.gdn_bufs.proj_keep_conv_hist) + li_pk * m.gdn_bufs.proj_keep_conv_stride) }
					a_log_li := unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }
					dt_bias_li := unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }
					state_is_f16 := if m.cfg.gdn_state_f16 { i32(1) } else { i32(0) }
					if m.tap_dir.len > 0 {
						rc_cap := cuda.gdn_proj_keep_capture_v2(m.act.q_buf, m.act.gdn_a_buf, m.act.gdn_b_buf, m.gdn_bufs.base_conv_state, keep_qkv_li, keep_a_li, keep_b_li, conv_hist_li, m.kv_bufs.d_slots, i32(slot0), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_idx), m.streams.compute)
						if rc_cap != 0 {
							return error('layer ${l.idx} gdn_proj_keep_capture_v2 failed: rc=${rc_cap}')
						}
						if m.cfg.gdn_state_f16 {
							cuda.gdn_step_v2_f16state(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_state, m.act.gdn_a_buf, m.act.gdn_b_buf, a_log_li, dt_bias_li, m.kv_bufs.d_slots, m.act.attn_out, i32(bsz), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_group), i32(gdn_idx), staged_mode, m.streams.compute)
						} else {
							cuda.gdn_step_v2(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_state, m.act.gdn_a_buf, m.act.gdn_b_buf, a_log_li, dt_bias_li, m.kv_bufs.d_slots, m.act.attn_out, i32(bsz), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_group), i32(gdn_idx), staged_mode, m.streams.compute)
						}
					} else {
						cuda.gdn_step_proj_keep_v2(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_state, keep_qkv_li, keep_a_li, keep_b_li, conv_hist_li, m.act.gdn_a_buf, m.act.gdn_b_buf, a_log_li, dt_bias_li, m.kv_bufs.d_slots, m.act.attn_out, i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_group), i32(gdn_idx), state_is_f16, m.streams.compute)
					}
				} else if m.cfg.gdn_state_f16 {
					cuda.gdn_step_v2_f16state(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_state, m.act.gdn_a_buf, m.act.gdn_b_buf, unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }, unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }, m.kv_bufs.d_slots, m.act.attn_out, i32(bsz), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_group), i32(gdn_n - 1), staged_mode, m.streams.compute)
				} else {
					cuda.gdn_step_v2(m.act.q_buf, lw.gdn_conv_w, lw.gdn_conv_b, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_state, m.act.gdn_a_buf, m.act.gdn_b_buf, unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }, unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }, m.kv_bufs.d_slots, m.act.attn_out, i32(bsz), i32(cur_extra), i32(gdn_k_heads), i32(gdn_k_dim), i32(gdn_v_heads), i32(gdn_v_dim), i32(gdn_total), i32(m.cfg.max_batch_size), i32(gdn_group), i32(gdn_n - 1), staged_mode, m.streams.compute)
				}
				if rc != 0 {
					return error('layer ${l.idx} gdn_step_v2 failed: rc=${rc}')
				}
				if !batch.dry_run {
					// Raw v2 kernel output (pre z-gate/norm/out_proj): isolates
					// kernel numerics from the consumer chain in the frontier scan.
					m.tap_stage('L${l.idx}:gdn_raw', m.act.attn_out, cur_rows, z_dim, false)!
				}
				mut o_in := m.act.attn_out
				mut gdn_pre_rotated := false
				if gdn_fused_norm_done {
					o_in = m.act.up_buf
					gdn_pre_rotated = true
				} else if lw.gdn_norm_w != unsafe { nil } && lw.gdn_z_lin.w != unsafe { nil } {
					if gdn_v_dim == 128 && lw.gdn_out_lin.w != unsafe { nil } && lw.gdn_out_lin.is_exl3 && lw.gdn_out_lin.suh != unsafe { nil } {
						rc_gn := cuda.gdn_gated_rmsnorm_suh_had_v2_f16(m.act.attn_out, m.act.gate_buf, lw.gdn_norm_w, lw.gdn_out_lin.suh, m.act.up_buf, i32(cur_rows), i32(gdn_v_heads), i32(gdn_v_dim), eps, gdn_is_sig, m.streams.compute)
						if rc_gn != 0 {
							return error('layer ${l.idx} gdn_gated_rmsnorm_suh_had_v2_f16 failed: rc=${rc_gn}')
						}
						o_in = m.act.up_buf
						gdn_pre_rotated = true
					} else {
						rc_gn := cuda.gdn_gated_rmsnorm_f16(m.act.attn_out, lw.gdn_norm_w, m.act.gate_buf, m.act.up_buf, i32(cur_rows), i32(gdn_v_heads), i32(gdn_v_dim), eps, 0, gdn_is_sig, m.streams.compute)
						if rc_gn != 0 {
							return error('layer ${l.idx} gdn_gated_rmsnorm_f16 failed: rc=${rc_gn}')
						}
						o_in = m.act.up_buf
					}
				}
				t_go0 := m.prof_mark()
				if m.prof.active {
					m.prof.gdn_recur_us += t_go0 - t_grc0
				}
				if lw.gdn_out_lin.w != unsafe { nil } {
					rc_go := if gdn_pre_rotated {
						cuda.gemv_exl3_had(o_in, lw.gdn_out_lin.w, unsafe { nil }, lw.gdn_out_lin.svh, unsafe { nil }, m.act.normed, i32(cur_rows), i32(z_dim), i32(hidden_dim), i32(lw.gdn_out_lin.bpw), i32(lw.gdn_out_lin.cb), m.streams.compute)
					} else {
						m.run_linear(o_in, lw.gdn_out_lin, m.act.normed, cur_rows, z_dim, hidden_dim)
					}
					if rc_go != 0 {
						return error('layer ${l.idx} gdn out_proj failed: rc=${rc_go}')
					}
					if m.lora_stack.active && m.lora_stack.adapters.len > 0 {
						_ = m.lora_stack.apply_module('model.layers.${l.idx}.linear_attn.out_proj', m.act.normed, o_in, cur_rows, voidptr(m.streams.compute))
					}
					if m.prof.active {
						m.prof.gdn_proj_us += m.prof_mark() - t_go0
					}
				}
			}
		} else {
			qsa_n++
			if batch.dry_run {
				trace << 'L${l.idx}:es_rope_yarn_f16(rotary=${rotary_dim},yarn=${m.yarn_fac})+es_qsa_stage_and_pool+es_qsa_topk+es_nvfp4_paged_attn'
			} else {
				mut kv_len := if batch.seq_lens.len > 0 { int(batch.seq_lens[0]) } else { cur_rows }
				if !batch.is_prefill && bsz > 1 && batch.seq_lens.len > 1 {
					limit := if bsz < batch.seq_lens.len { bsz } else { batch.seq_lens.len }
					for b := 1; b < limit; b++ {
						sl := int(batch.seq_lens[b])
						if sl < kv_len {
							kv_len = sl
						}
					}
				}
				start_pos := if batch.positions.len > 0 { int(batch.positions[0]) } else { 0 }
				use_indexed_kv := cur_rows < rows
				uniprefill_probe := uniprefill_eligible && qsa_n == 3
				tree_mask_ptr := if is_tree_verify { m.gdn_bufs.d_tree_mask } else { unsafe { &u16(nil) } }
				m.run_qsa_attention_step(lw, 'layer ${l.idx}', l.has_qsa, qsa_layer_idx, qsa_n, slot0, bsz, cur_rows, cur_extra, kv_len, start_pos, hidden_dim, num_q_heads, num_kv_heads, head_dim, rotary_dim, eps, theta, orig_max, sm_scale, unit_bias, batch.is_prefill, use_indexed_kv, uniprefill_probe, tree_mask_ptr, desc_ptr, m.act.normed)!
			}
			qsa_layer_idx++
		}

		if !batch.dry_run {
			if l.kind == .gated_delta_net {
				m.tap_stage('L${l.idx}:gdn_out', m.act.normed, cur_rows, hidden_dim, false)!
			} else {
				m.tap_stage('L${l.idx}:attn_out', m.act.normed, cur_rows, hidden_dim, false)!
			}
		}
		if l.has_hc_mix && !is_dense_arch {
			gr_n++
			can_fuse_mlp_norm := m.cfg.hc_int8 && cur_rows <= 16 && lw.mlp_hc_norm_w != unsafe { nil }
				&& lw.mlp_hc_down_i8 != unsafe { nil } && lw.mlp_hc_up_i8 != unsafe { nil } && lw.mlp_hc_inject_i8 != unsafe { nil }
			can_fuse_mlp_norm_prefill := cur_rows > 16 && lw.mlp_hc_norm_w != unsafe { nil }
				&& lw.mlp_hc_down_w != unsafe { nil } && lw.mlp_hc_up_w != unsafe { nil } && lw.mlp_hc_inject_w != unsafe { nil }
			can_coop_attn_to_mlp := !batch.is_prefill && cur_rows >= 1 && cur_rows <= 16 && m.cfg.gr_coop_enabled
				&& can_fuse_mlp_norm && m.tap_dir.len == 0
				&& m.hc_slots.streams_f32 != unsafe { nil } && m.hc_slots.post_a_f32 != unsafe { nil }
				&& lw.attn_hc_norm_w != unsafe { nil }
				&& lw.mlp_hc_down_w != unsafe { nil } && lw.mlp_hc_up_w != unsafe { nil } && lw.mlp_hc_inject_w != unsafe { nil }
			if batch.dry_run {
				trace << 'L${l.idx}:gr_apply_f32(attn)'
				trace << 'L${l.idx}:gr_mix_f32(mlp,hc_mult=${hc_mult},lowrank=${hc_lowrank})'
			} else if can_coop_attn_to_mlp {
				t_grm0 := m.prof_mark()
				rc_coop := if lw.mlp_hc_inject_w != unsafe { nil } {
					cuda.gr_apply_down_up_int8_f16inj_f32(m.hc_slots.streams_f32, m.act.normed, m.hc_slots.post_a_f32, lw.mlp_hc_norm_w, lw.mlp_hc_down_i8, lw.mlp_hc_down_sc, lw.mlp_hc_up_i8, lw.mlp_hc_up_sc, lw.mlp_hc_inject_w, eps, m.hc_slots.post_b_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
				} else {
					cuda.gr_apply_down_up_int8_f32(m.hc_slots.streams_f32, m.act.normed, m.hc_slots.post_a_f32, lw.mlp_hc_norm_w, lw.mlp_hc_down_i8, lw.mlp_hc_down_sc, lw.mlp_hc_up_i8, lw.mlp_hc_up_sc, lw.mlp_hc_inject_i8, lw.mlp_hc_inject_sc, eps, m.hc_slots.post_b_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
				}
				if rc_coop != 0 {
					return error('layer ${l.idx} attn->mlp gr_apply_down_up_int8 failed: rc=${rc_coop}')
				}
				prenorm_ready = false
				prenorm_prefill_ready = false
				if m.prof.active {
					m.prof.gr_mix_us += m.prof_mark() - t_grm0
				}
			} else {
				if m.hc_slots.streams_f32 != unsafe { nil } && m.hc_slots.post_a_f32 != unsafe { nil } && lw.attn_hc_norm_w != unsafe { nil } {
					rc_ga := if can_fuse_mlp_norm {
						cuda.gr_apply_and_norm_quant_int8_f32(m.hc_slots.streams_f32, m.act.normed, m.hc_slots.post_a_f32, lw.mlp_hc_norm_w, eps, i32(cur_rows), i32(hidden_dim), i32(hc_mult), m.streams.compute)
					} else if can_fuse_mlp_norm_prefill {
						if lw.mlp_hc_inject_w != unsafe { nil } && m.hc_slots.post_b_f32 != unsafe { nil } {
							cuda.gr_apply_and_norm_inject_prefill_f32(m.hc_slots.streams_f32, m.act.normed, m.hc_slots.post_a_f32, lw.mlp_hc_norm_w, lw.mlp_hc_inject_w, i32(0), eps, m.hc_slots.post_b_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), m.streams.compute)
						} else {
							cuda.gr_apply_and_norm_prefill_f32(m.hc_slots.streams_f32, m.act.normed, m.hc_slots.post_a_f32, lw.mlp_hc_norm_w, eps, i32(cur_rows), i32(hidden_dim), i32(hc_mult), m.streams.compute)
						}
					} else {
						cuda.gr_apply_f32(m.hc_slots.streams_f32, m.act.normed, m.hc_slots.post_a_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), m.streams.compute)
					}
					if rc_ga != 0 {
						return error('layer ${l.idx} attn gr_apply_f32 failed: rc=${rc_ga}')
					}
					prenorm_ready = can_fuse_mlp_norm
					prenorm_prefill_ready = can_fuse_mlp_norm_prefill
					m.tap_stage('L${l.idx}:hc.streams_after_attn', m.hc_slots.streams_f32, cur_rows, hc_mult * hidden_dim, true)!
				}
				if m.hc_slots.streams_f32 != unsafe { nil } && lw.mlp_hc_norm_w != unsafe { nil } && lw.mlp_hc_down_w != unsafe { nil } && lw.mlp_hc_up_w != unsafe { nil } && lw.mlp_hc_inject_w != unsafe { nil } {
					t_grm0 := m.prof_mark()
					rc_gm := if m.cfg.hc_int8 && cur_rows <= 15 && lw.mlp_hc_down_i8 != unsafe { nil } && lw.mlp_hc_up_i8 != unsafe { nil } && lw.mlp_hc_inject_i8 != unsafe { nil } {
						if prenorm_ready {
							cuda.gr_mix_int8_prenorm_f32(m.hc_slots.streams_f32, lw.mlp_hc_norm_w, lw.mlp_hc_down_i8, lw.mlp_hc_down_sc, lw.mlp_hc_up_i8, lw.mlp_hc_up_sc, lw.mlp_hc_inject_i8, lw.mlp_hc_inject_sc, eps, m.hc_slots.post_b_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
						} else {
							cuda.gr_mix_int8_f32(m.hc_slots.streams_f32, lw.mlp_hc_norm_w, lw.mlp_hc_down_i8, lw.mlp_hc_down_sc, lw.mlp_hc_up_i8, lw.mlp_hc_up_sc, lw.mlp_hc_inject_i8, lw.mlp_hc_inject_sc, eps, m.hc_slots.post_b_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
						}
					} else if prenorm_prefill_ready && cur_rows > 15 {
						cuda.gr_mix_prenorm_f32(m.hc_slots.streams_f32, lw.mlp_hc_norm_w, lw.mlp_hc_down_w, lw.mlp_hc_up_w, lw.mlp_hc_inject_w, eps, m.hc_slots.post_b_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
					} else {
						cuda.gr_mix_f32(m.hc_slots.streams_f32, lw.mlp_hc_norm_w, lw.mlp_hc_down_w, lw.mlp_hc_up_w, lw.mlp_hc_inject_w, eps, m.hc_slots.post_b_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
					}
					prenorm_ready = false
					prenorm_prefill_ready = false
					if rc_gm != 0 {
						return error('layer ${l.idx} mlp gr_mix_f32 failed: rc=${rc_gm}')
					}
					if m.prof.active {
						m.prof.gr_mix_us += m.prof_mark() - t_grm0
					}
					m.tap_stage('L${l.idx}:hc.normed_mlp', m.act.normed, cur_rows, hidden_dim, false)!
				}
			}
		} else if is_dense_arch && lw.o_proj != unsafe { nil } {
			if !batch.dry_run {
				rc_ra := cuda.residual_add_f16(m.act.hidden, m.act.normed, i32(cur_rows * hidden_dim), m.streams.compute)
				if rc_ra != 0 {
					return error('layer ${l.idx} attn residual_add failed: rc=${rc_ra}')
				}
			}
		}

		uniprefill_compact_here := uniprefill_eligible && l.kind == .qsa_full_attention && qsa_n == 3 && cur_rows == rows
		// Join aux async-attention stream before MLP if MLP touches shared gate/up/work_x buffers.
		// Folded-shared MoE decode (cur_rows < 16) uses only moe_scratch/moe_out, so it overlaps with aux.
		if m.async_attn.aux_in_flight {
			moe_folded_disjoint := l.has_moe && cur_rows < 16 && lw.shared_expert_folded
				&& lw.shared_expert_gate_w != unsafe { nil }
				&& lw.d_gate_trellis != unsafe { nil } && lw.moe_router != unsafe { nil }
			if !moe_folded_disjoint {
				m.streams.join_aux()
				m.async_attn.aux_in_flight = false
			}
		}
		if l.has_moe {
			moe_n++
			prune := if m.cfg.moe_conf_topk { m.cfg.moe_conf_thresh } else { f32(0.0) }
			if batch.dry_run {
				trace << 'L${l.idx}:moe_topk_f32+moe_experts_exl3(experts=${num_experts},topk=${top_k},prune=${prune})+shared_expert'
			} else {
				if is_dense_arch && lw.post_norm_w != unsafe { nil } {
					cuda.rmsnorm_f16(m.act.hidden, lw.post_norm_w, unsafe { nil }, m.act.normed, i32(cur_rows), i32(hidden_dim), eps, 0, 0, m.streams.compute)
				}
				if batch.is_prefill && cur_rows > 2048 && m.cfg.kva_split_layer >= 0 && l.idx >= m.cfg.kva_split_layer
					&& m.act.normed != unsafe { nil } && m.act.moe_out != unsafe { nil } {
					cold_rows := cur_rows - 2048
					cold_bytes := u64(cold_rows) * u64(hidden_dim) * 2
					cuda.memset_async(m.act.moe_out, 0, cold_bytes, m.streams.compute)
					saved_normed := m.act.normed
					saved_moe_out := m.act.moe_out
					m.act.normed = unsafe { voidptr(u64(saved_normed) + cold_bytes) }
					m.act.moe_out = unsafe { voidptr(u64(saved_moe_out) + cold_bytes) }
					m.run_moe_exl3_block(lw, 'layer ${l.idx}', 2048, hidden_dim, moe_inter_dim, shared_inter_dim, num_experts, top_k, prune, batch.is_prefill) or {
						m.act.normed = saved_normed
						m.act.moe_out = saved_moe_out
						return err
					}
					m.act.normed = saved_normed
					m.act.moe_out = saved_moe_out
				} else {
					m.run_moe_exl3_block(lw, 'layer ${l.idx}', cur_rows, hidden_dim, moe_inter_dim, shared_inter_dim, num_experts, top_k, prune, batch.is_prefill)!
				}
				if !batch.dry_run {
					m.tap_stage('L${l.idx}:moe_out', m.act.moe_out, cur_rows, hidden_dim, false)!
				}
			}
			if l.has_hc_mix && !is_dense_arch {
				if batch.dry_run {
					trace << 'L${l.idx}:gr_apply_f32(mlp)'
				} else if m.hc_slots.streams_f32 != unsafe { nil } && m.hc_slots.post_b_f32 != unsafe { nil } && lw.mlp_hc_norm_w != unsafe { nil } {
					mut next_norm_w := voidptr(unsafe { nil })
					mut next_norm_w_prefill := voidptr(unsafe { nil })
					mut next_inject_w_prefill := voidptr(unsafe { nil })
					mut coop_next := false
					mut coop_nlw := LayerRuntimeWeights{}
					if !uniprefill_compact_here && i + 1 < m.layers.len && i + 1 < m.layer_weights.len {
						nl := m.layers[i + 1]
						nlw := m.layer_weights[i + 1]
						if !nl.has_ple && nl.has_hc_mix && nlw.attn_hc_norm_w != unsafe { nil } {
							if m.cfg.hc_int8 && cur_rows <= 16 && nlw.attn_hc_down_i8 != unsafe { nil } && nlw.attn_hc_up_i8 != unsafe { nil } && nlw.attn_hc_inject_i8 != unsafe { nil } {
								if !batch.is_prefill && cur_rows >= 1 && cur_rows <= 16 && m.cfg.gr_coop_enabled && m.tap_dir.len == 0
									&& nlw.attn_hc_down_w != unsafe { nil } && nlw.attn_hc_up_w != unsafe { nil } && nlw.attn_hc_inject_w != unsafe { nil } {
									coop_next = true
									coop_nlw = nlw
								} else {
									next_norm_w = nlw.attn_hc_norm_w
								}
							} else if cur_rows > 16 && m.tap_dir.len == 0 && nlw.attn_hc_down_w != unsafe { nil } && nlw.attn_hc_up_w != unsafe { nil } && nlw.attn_hc_inject_w != unsafe { nil } {
								next_norm_w_prefill = nlw.attn_hc_norm_w
								next_inject_w_prefill = nlw.attn_hc_inject_w
							}
						}
					}
					if coop_next {
						t_grn0 := m.prof_mark()
						rc_coop := if coop_nlw.attn_hc_inject_w != unsafe { nil } {
							cuda.gr_apply_down_up_int8_f16inj_f32(m.hc_slots.streams_f32, m.act.moe_out, m.hc_slots.post_b_f32, coop_nlw.attn_hc_norm_w, coop_nlw.attn_hc_down_i8, coop_nlw.attn_hc_down_sc, coop_nlw.attn_hc_up_i8, coop_nlw.attn_hc_up_sc, coop_nlw.attn_hc_inject_w, eps, m.hc_slots.post_a_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
						} else {
							cuda.gr_apply_down_up_int8_f32(m.hc_slots.streams_f32, m.act.moe_out, m.hc_slots.post_b_f32, coop_nlw.attn_hc_norm_w, coop_nlw.attn_hc_down_i8, coop_nlw.attn_hc_down_sc, coop_nlw.attn_hc_up_i8, coop_nlw.attn_hc_up_sc, coop_nlw.attn_hc_inject_i8, coop_nlw.attn_hc_inject_sc, eps, m.hc_slots.post_a_f32, m.act.normed, m.hc_slots.dots_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
						}
						if rc_coop != 0 {
							return error('layer ${l.idx} mlp->next_attn gr_apply_down_up_int8 failed: rc=${rc_coop}')
						}
						attn_mix_ready = true
						prenorm_ready = false
						prenorm_prefill_ready = false
						if m.prof.active {
							m.prof.gr_mix_us += m.prof_mark() - t_grn0
						}
					} else {
						rc_ga := if next_norm_w != unsafe { nil } {
							cuda.gr_apply_and_norm_quant_int8_f32(m.hc_slots.streams_f32, m.act.moe_out, m.hc_slots.post_b_f32, next_norm_w, eps, i32(cur_rows), i32(hidden_dim), i32(hc_mult), m.streams.compute)
						} else if next_norm_w_prefill != unsafe { nil } {
							if next_inject_w_prefill != unsafe { nil } && m.hc_slots.post_a_f32 != unsafe { nil } {
								cuda.gr_apply_and_norm_inject_prefill_f32(m.hc_slots.streams_f32, m.act.moe_out, m.hc_slots.post_b_f32, next_norm_w_prefill, next_inject_w_prefill, i32(0), eps, m.hc_slots.post_a_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), m.streams.compute)
							} else {
								cuda.gr_apply_and_norm_prefill_f32(m.hc_slots.streams_f32, m.act.moe_out, m.hc_slots.post_b_f32, next_norm_w_prefill, eps, i32(cur_rows), i32(hidden_dim), i32(hc_mult), m.streams.compute)
							}
						} else {
							cuda.gr_apply_f32(m.hc_slots.streams_f32, m.act.moe_out, m.hc_slots.post_b_f32, i32(cur_rows), i32(hidden_dim), i32(hc_mult), m.streams.compute)
						}
						if rc_ga != 0 {
							return error('layer ${l.idx} mlp gr_apply_f32 failed: rc=${rc_ga}')
						}
						prenorm_ready = next_norm_w != unsafe { nil }
						prenorm_prefill_ready = next_norm_w_prefill != unsafe { nil }
						m.tap_stage('L${l.idx}:hc.streams_after_mlp', m.hc_slots.streams_f32, cur_rows, hc_mult * hidden_dim, true)!
					}
				}
			}
		} else if lw.shared_gate != unsafe { nil } && lw.shared_up != unsafe { nil } && lw.shared_down != unsafe { nil } {
			if batch.dry_run {
				trace << 'L${l.idx}:es_rmsnorm_f16+mlp_swiglu(inter=${inter_dim})'
			} else if m.act.normed != unsafe { nil } && m.act.gate_buf != unsafe { nil } && m.act.up_buf != unsafe { nil } && m.act.moe_out != unsafe { nil } {
				if lw.post_norm_w != unsafe { nil } {
					rc_pn := cuda.rmsnorm_f16(m.act.hidden, lw.post_norm_w, unsafe { nil }, m.act.normed, i32(cur_rows), i32(hidden_dim), eps, 0, unit_bias, m.streams.compute)
					if rc_pn != 0 {
						return error('layer ${l.idx} post_norm failed: rc=${rc_pn}')
					}
				}
				rc_sg := m.run_linear(m.act.normed, lw.sg_lin, m.act.gate_buf, cur_rows, hidden_dim, inter_dim)
				if rc_sg != 0 {
					return error('layer ${l.idx} gate_proj failed: rc=${rc_sg}')
				}
				if m.lora_stack.active && m.lora_stack.adapters.len > 0 {
					_ = m.lora_stack.apply_module('model.layers.${l.idx}.mlp.gate_proj', m.act.gate_buf, m.act.normed, cur_rows, voidptr(m.streams.compute))
				}
				rc_su := m.run_linear(m.act.normed, lw.su_lin, m.act.up_buf, cur_rows, hidden_dim, inter_dim)
				if rc_su != 0 {
					return error('layer ${l.idx} up_proj failed: rc=${rc_su}')
				}
				if m.lora_stack.active && m.lora_stack.adapters.len > 0 {
					_ = m.lora_stack.apply_module('model.layers.${l.idx}.mlp.up_proj', m.act.up_buf, m.act.normed, cur_rows, voidptr(m.streams.compute))
				}
				rc_sw := cuda.swiglu_f16(m.act.gate_buf, m.act.up_buf, m.act.moe_out, i32(cur_rows), i32(inter_dim), m.streams.compute)
				if rc_sw != 0 {
					return error('layer ${l.idx} swiglu_f16 failed: rc=${rc_sw}')
				}
				rc_sd := m.run_linear(m.act.moe_out, lw.sd_lin, m.act.normed, cur_rows, inter_dim, hidden_dim)
				if rc_sd != 0 {
					return error('layer ${l.idx} down_proj failed: rc=${rc_sd}')
				}
				if m.lora_stack.active && m.lora_stack.adapters.len > 0 {
					_ = m.lora_stack.apply_module('model.layers.${l.idx}.mlp.down_proj', m.act.normed, m.act.moe_out, cur_rows, voidptr(m.streams.compute))
				}
				rc_rm := cuda.residual_add_f16(m.act.hidden, m.act.normed, i32(cur_rows * hidden_dim), m.streams.compute)
				if rc_rm != 0 {
					return error('layer ${l.idx} mlp residual_add failed: rc=${rc_rm}')
				}
			}
		}
		if uniprefill_compact_here && m.kv_bufs.d_uniprefill_scores != unsafe { nil } && m.hc_slots.streams_f32 != unsafe { nil } {
			mut kept_rows_i32 := i32(cur_rows)
			rc_up := cuda.uniprefill_select_and_compact_f32(
				m.kv_bufs.d_uniprefill_scores, m.hc_slots.streams_f32, m.kv_bufs.d_positions,
				&kept_rows_i32, i32(cur_rows), i32(hidden_dim), i32(hc_mult),
				i32(64), i32(4), i32(4), m.cfg.uniprefill_keep_ratio, m.streams.compute)
			if rc_up != 0 {
				return error('layer ${l.idx} uniprefill_select_and_compact_f32 failed: rc=${rc_up}')
			}
			if int(kept_rows_i32) > 0 && int(kept_rows_i32) < cur_rows {
				cur_rows = int(kept_rows_i32)
				prenorm_ready = false
				prenorm_prefill_ready = false
				attn_mix_ready = false
			}
		}
		if m.async_attn.aux_in_flight {
			m.streams.join_aux()
			m.async_attn.aux_in_flight = false
		}
		if !batch.dry_run && batch.dflash_active && m.dflash_ready() {
			tap_streams := if !is_dense_arch { m.hc_slots.streams_f32 } else { unsafe { &f32(nil) } }
			tap_mult := if !is_dense_arch { hc_mult } else { 1 }
			_ = m.dflash.capture_target_tap(tap_streams, m.act.hidden, bsz, cur_rows, tap_mult, hidden_dim, l.idx, m.streams.compute)!
		}
		if !batch.dry_run && m.tap_dir.len > 0 {
			if l.has_hc_mix && !is_dense_arch && lw.attn_hc_norm_w != unsafe { nil } && m.act.residual != unsafe { nil } {
				rc_tb := cuda.hc_collapse_f16(m.hc_slots.streams_f32, lw.attn_hc_norm_w, lw.attn_hc_down_w, lw.attn_hc_up_w, eps, m.act.residual, i32(cur_rows), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
				if rc_tb != 0 { return error('layer ${l.idx} tap boundary collapse failed: rc=${rc_tb}') }
				m.tap_stage('L${l.idx}:boundary_hidden', m.act.residual, cur_rows, hidden_dim, false)!
			} else { m.tap_stage('L${l.idx}:boundary_hidden', m.act.hidden, cur_rows, hidden_dim, false)! }
		}
	}
	m.act.last_prefill_rows = cur_rows
	return gdn_n, qsa_n, moe_n, gr_n
}
