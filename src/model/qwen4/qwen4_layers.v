module qwen4

import cuda
import kv.codecs
import model.qwen4.infra
import model.qwen4.runtime as q4rt

fn (mut m Qwen4ExpModel) set_photon_coarse_len_synced(slot int, val int) {
	m.sync_to_arenas()
	m.slot_bank.set_photon_coarse_len(slot, val)
	m.sync_from_arenas()
}

fn photon_decode_range(total_kv int, tail_cap int, coarse_len int, rows int) (bool, int, int, int) {
	if rows != 1 || total_kv <= 0 || tail_cap <= 0 || coarse_len <= 0 {
		return false, 0, 0, -1
	}
	fine_len := if total_kv < tail_cap { total_kv } else { tail_cap }
	fine_start := total_kv - fine_len
	coarse_tokens := coarse_len * 16
	if fine_len <= 0 || fine_start < 0 || coarse_tokens < fine_start
		|| ((coarse_tokens - fine_start) % 16) != 0 {
		return false, fine_len, fine_start, -1
	}
	return true, fine_len, fine_start, (coarse_tokens - fine_start) / 16
}

fn (mut m Qwen4ExpModel) sync_photon_slot_for_prefill(slot0 int, start_pos int) bool {
	m.sync_to_arenas()
	if m.kv_bufs.photon_owner_slot < 0 {
		m.arenas.kv_bufs.photon_owner_slot = slot0
		if start_pos == 0 {
			m.slot_bank.set_photon_coarse_len(slot0, 0)
			m.arenas.clear_photon_fine_rings()
			m.arenas.graph_runner.invalidate_captured()
		}
	} else if m.kv_bufs.photon_owner_slot != slot0 && start_pos == 0 {
		prev_owner := m.kv_bufs.photon_owner_slot
		m.slot_bank.set_photon_coarse_len(prev_owner, 0)
		m.arenas.clear_photon_fine_rings()
		m.arenas.kv_bufs.photon_owner_slot = slot0
		m.arenas.graph_runner.invalidate_captured()
	} else if m.kv_bufs.photon_owner_slot == slot0 && start_pos == 0 {
		m.slot_bank.set_photon_coarse_len(slot0, 0)
		m.arenas.clear_photon_fine_rings()
		m.arenas.graph_runner.invalidate_captured()
	}
	aligned := start_pos >= 0 && (start_pos % 16) == 0
	if !aligned && m.arenas.kv_bufs.photon_owner_slot == slot0 {
		m.slot_bank.set_photon_coarse_len(slot0, 0)
		m.arenas.graph_runner.invalidate_captured()
	}
	m.sync_from_arenas()
	return aligned
}

fn (m &Qwen4ExpModel) run_linear_on_stream(x voidptr, t &infra.LinearTensor, y voidptr, rows int, k_dim int, n_dim int, stream cuda.Stream) int {
	if t.w == unsafe { nil } {
		return cuda.es_err_invalid_arg
	}
	if t.is_exl3 {
		if t.cb >= 6 && t.cb <= 14 {
			layout := if t.exlr8_layout == 1 { 1 } else { 0 }
			if t.exlr8_mixed_ids != unsafe { nil } && t.exlr8_mixed_units > 0 {
				return cuda.exlr8_gemv_had_mixed(x, t.w, t.suh, t.svh, m.act.work_x, y,
					i32(rows), i32(k_dim), i32(n_dim), i32(t.bpw), t.exlr8_mixed_ids,
					i32(t.exlr8_mixed_units), i32(t.exlr8_mixed_axis), i32(layout), stream)
			}
			return cuda.exlr8_gemv_had(x, t.w, t.suh, t.svh, m.act.work_x, y,
				i32(rows), i32(k_dim), i32(n_dim), i32(t.bpw), i32(t.cb), i32(layout), stream)
		}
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

fn (m &Qwen4ExpModel) has_trained_qsa_indexer(lw &infra.LayerRuntimeWeights) bool {
	return lw.idx_q_proj != unsafe { nil } && lw.idx_k_proj != unsafe { nil }
}

fn (mut m Qwen4ExpModel) any_trained_qsa_indexer() bool {
	if !m.arenas.pinned.qsa_indexer_checked {
		mut found := false
		for lw_chk in m.layer_weights {
			if m.has_trained_qsa_indexer(&lw_chk) {
				found = true
				break
			}
		}
		m.arenas.pinned.qsa_indexer_present = found
		m.arenas.pinned.qsa_indexer_checked = true
	}
	return m.arenas.pinned.qsa_indexer_present
}

fn (mut m Qwen4ExpModel) run_qsa_trained_indexer_step(lw &infra.LayerRuntimeWeights, q_idx voidptr, k_src voidptr, k_blocks voidptr, out_block_ids &i32, out_scores &f32, hot_page_recency &i32, num_tokens int, num_blocks int, top_k int, page_blocks int, token_pos int) ! {
	idx_heads := if m.manifest.cfg.indexer_n_heads > 0 { m.manifest.cfg.indexer_n_heads } else { 4 }
	idx_dim := if m.manifest.cfg.indexer_head_dim > 0 {
		m.manifest.cfg.indexer_head_dim
	} else {
		128
	}
	idx_cr := if m.manifest.cfg.indexer_compress_ratio > 0 {
		m.manifest.cfg.indexer_compress_ratio
	} else {
		4
	}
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

fn (mut m Qwen4ExpModel) run_qsa_attention_step(lw &infra.LayerRuntimeWeights, layer_label string, has_qsa bool, kv_idx int, qsa_n int, slot0 int, bsz int, rows int, extra_tokens int, kv_len int, start_pos int, hidden_dim int, num_q_heads int, num_kv_heads int, head_dim int, rotary_dim int, eps f32, theta f32, orig_max int, sm_scale f32, unit_bias i32, is_prefill bool, use_indexed_kv bool, uniprefill_probe bool, d_tree_mask &u16, desc_ptr &cuda.EsGraphDesc, out_buf voidptr, slot_ids []i32, positions []i32) ! {
	if m.act.q_buf == unsafe { nil } || m.act.attn_out == unsafe { nil } || lw.q_proj == unsafe { nil } || lw.k_proj == unsafe { nil } || lw.v_proj == unsafe { nil } {
		return
	}
	q_dim := num_q_heads * head_dim
	kv_dim := num_kv_heads * head_dim
	has_sigmoid_gate := lw.q_out_dim == 2 * q_dim || m.manifest.cfg.output_gate_type == 'sigmoid'
	mut gate_deinterleaved := false
	mut gate_in_up_buf := false
	$if es_stage_prof ? {
		m.prof_begin(.qsa_proj)
	}
	can_o_suh_had := lw.o_lin.w != unsafe { nil } && lw.o_lin.is_exl3 && lw.o_lin.suh != unsafe { nil }
		&& (q_dim & 127) == 0 && m.act.up_buf != unsafe { nil }
	can_fused_qkv := rows <= 63 && has_sigmoid_gate && lw.q_out_dim == 2 * q_dim
		&& lw.q_lin.is_exl3 && lw.k_lin.is_exl3 && lw.v_lin.is_exl3
		&& lw.q_lin.cb == lw.k_lin.cb && lw.q_lin.cb == lw.v_lin.cb
		&& can_o_suh_had && (hidden_dim & 15) == 0
	if can_fused_qkv {
		rc_qkv := cuda.gemv_exl3_had_qkv_deinterleave(m.act.normed,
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
		qkv_fp16_override := is_prefill && rows >= 64 && m.cfg.selective_prefill_qkv_fp16 && m.cfg.prefill_nvfp4_enabled
		if qkv_fp16_override {
			cuda.set_prefill_nvfp4_enabled(0)
		}
		if has_sigmoid_gate && lw.q_out_dim == 2 * q_dim {
			rc_q := m.run_linear(m.act.normed, &lw.q_lin, m.act.gate_buf, rows, hidden_dim, 2 * q_dim)
			if rc_q != 0 {
				if qkv_fp16_override {
					cuda.set_prefill_nvfp4_enabled(1)
				}
				return error('${layer_label} q_proj(gated) failed: rc=${rc_q}')
			}
			gate_out_ptr := if can_o_suh_had { m.act.up_buf } else { unsafe { nil } }
			rc_di := cuda.deinterleave_q_gate_f16(m.act.gate_buf, m.act.q_buf, gate_out_ptr, i32(rows), i32(num_q_heads), i32(head_dim), m.streams.compute)
			if rc_di != 0 {
				if qkv_fp16_override {
					cuda.set_prefill_nvfp4_enabled(1)
				}
				return error('${layer_label} deinterleave_q_gate_f16 failed: rc=${rc_di}')
			}
			if can_o_suh_had {
				gate_deinterleaved = true
				gate_in_up_buf = true
			}
		} else {
			rc_q := m.run_linear(m.act.normed, &lw.q_lin, m.act.q_buf, rows, hidden_dim, q_dim)
			if rc_q != 0 {
				if qkv_fp16_override {
					cuda.set_prefill_nvfp4_enabled(1)
				}
				return error('${layer_label} q_proj failed: rc=${rc_q}')
			}
		}
		rc_k := m.run_linear(m.act.normed, &lw.k_lin, m.act.k_buf, rows, hidden_dim, kv_dim)
		if rc_k != 0 {
			if qkv_fp16_override {
				cuda.set_prefill_nvfp4_enabled(1)
			}
			return error('${layer_label} k_proj failed: rc=${rc_k}')
		}
		rc_v := m.run_linear(m.act.normed, &lw.v_lin, m.act.v_buf, rows, hidden_dim, kv_dim)
		if qkv_fp16_override {
			cuda.set_prefill_nvfp4_enabled(1)
		}
		if rc_v != 0 {
			return error('${layer_label} v_proj failed: rc=${rc_v}')
		}
	}
	if m.lora_stack.active && m.lora_stack.adapters.len > 0 {
		prefix := 'model.layers.${lw.idx}.self_attn'
		rc_lq := m.lora_stack.apply_module('${prefix}.q_proj', m.act.q_buf, m.act.normed, rows, hidden_dim, q_dim, voidptr(m.streams.compute))
		if rc_lq != 0 {
			return error('${layer_label} lora q_proj failed: rc=${rc_lq}')
		}
		rc_lk := m.lora_stack.apply_module('${prefix}.k_proj', m.act.k_buf, m.act.normed, rows, hidden_dim, kv_dim, voidptr(m.streams.compute))
		if rc_lk != 0 {
			return error('${layer_label} lora k_proj failed: rc=${rc_lk}')
		}
		rc_lv := m.lora_stack.apply_module('${prefix}.v_proj', m.act.v_buf, m.act.normed, rows, hidden_dim, kv_dim, voidptr(m.streams.compute))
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
	used_fused_qk_kv := rows <= 256 && rows == bsz && !is_prefill
		&& !m.kv_bufs.mrope_active && !m.kv_bufs.rope_pos_active
		&& m.kv_bufs.k_nvfp4 != unsafe { nil } && m.kv_bufs.d_block_table != unsafe { nil }
		&& head_dim <= 512 && (rotary_dim & 1) == 0
	qsa_pooled_fused := used_fused_qk_kv && has_qsa_active && lqsa_pooled != unsafe { nil } && m.kv_bufs.d_slots != unsafe { nil } && qsa_max_blocks > 0
	if used_fused_qk_kv {
		sk_slot_v2 := if l_sk != unsafe { nil } {
			m.kv_bufs.page_fp16_slot
		} else {
			unsafe { &i32(nil) }
		}
		fuse_pool_ptr := if qsa_pooled_fused { lqsa_pooled } else { unsafe { nil } }
		fuse_slots_ptr := if qsa_pooled_fused { m.kv_bufs.d_slots } else { unsafe { &i32(nil) } }
		fuse_max_blks := if qsa_pooled_fused { i32(qsa_max_blocks) } else { i32(0) }
		rc_fkv := cuda.qk_norm_rope_kv_append_v3(m.act.q_buf, m.act.k_buf, m.act.v_buf,
			lw.q_norm_w, lw.k_norm_w,
			m.kv_bufs.d_positions, m.kv_bufs.d_block_table, sk_slot_v2, i32(m.graph_runner.max_seq_pages),
			lk_nvfp4, lk_scales, lv_nvfp4, lv_scales,
			l_sk, unsafe { nil }, lk_mean,
			i32(rows), i32(num_q_heads), i32(num_kv_heads), i32(head_dim),
			i32(ps), i32(0), i32(rotary_dim),
			theta, m.yarn_fac, m.yarn_attn_factor(), f32(orig_max), eps, unit_bias,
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
			cuda.rope_yarn_f16(m.act.q_buf, m.act.k_buf, rope_pos_ptr, i32(rows), i32(num_q_heads), i32(num_kv_heads), i32(head_dim), i32(rotary_dim), theta, m.yarn_fac, m.yarn_attn_factor(), 32.0, 1.0, i32(orig_max), m.streams.compute)
		}
		if rc_rope != 0 {
			return error('${layer_label} rope_yarn_f16 failed: rc=${rc_rope}')
		}
	}
	$if es_stage_prof ? {
		m.prof_swap(.qsa_proj, .qsa_attn)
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
				idx_cr := if m.manifest.cfg.indexer_compress_ratio > 0 {
					m.manifest.cfg.indexer_compress_ratio
				} else {
					4
				}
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
		fine_plane_ok := m.kv_bufs.photon_fine_layer_stride > 0
			&& (u64(safe_kv_idx) + 1) * m.kv_bufs.photon_fine_layer_stride <= m.kv_bufs.photon_fine_cap / 2
		if m.cfg.photon_enabled && bsz == 1 && m.kv_bufs.photon_owner_slot == slot0 && m.kv_bufs.photon_fine_k_ring != unsafe { nil }
			&& m.kv_bufs.photon_fine_v_ring != unsafe { nil } && fine_plane_ok && m.kv_bufs.photon_tail_cap > 0 && m.kv_bufs.d_positions != unsafe { nil } {
			lk_fine_app := unsafe { voidptr(u64(m.kv_bufs.photon_fine_k_ring) + u64(safe_kv_idx) * m.kv_bufs.photon_fine_layer_stride) }
			lv_fine_app := unsafe { voidptr(u64(m.kv_bufs.photon_fine_v_ring) + u64(safe_kv_idx) * m.kv_bufs.photon_fine_layer_stride) }
			app_skip := if rows > m.kv_bufs.photon_tail_cap {
				rows - m.kv_bufs.photon_tail_cap
			} else {
				0
			}
			app_rows := rows - app_skip
			app_k := unsafe { voidptr(u64(m.act.k_buf) + u64(app_skip) * u64(num_kv_heads) * u64(head_dim) * 2) }
			app_v := unsafe { voidptr(u64(m.act.v_buf) + u64(app_skip) * u64(num_kv_heads) * u64(head_dim) * 2) }
			app_pos := unsafe { &i32(u64(voidptr(m.kv_bufs.d_positions)) + u64(app_skip) * 4) }
			rc_pt := cuda.photon_tail_append_f16(app_k, app_v, lk_fine_app, lv_fine_app, app_pos, i32(app_rows), i32(m.kv_bufs.photon_tail_cap), i32(num_kv_heads), i32(head_dim), m.streams.compute)
			if rc_pt != 0 {
				return error('${layer_label} photon_tail_append_f16 failed: rc=${rc_pt}')
			}
		}
		if m.cfg.photon_enabled && bsz == 1 && m.kv_bufs.photon_owner_slot == slot0 && is_prefill && rows >= 16 && m.kv_bufs.photon_k_coarse != unsafe { nil } && m.kv_bufs.photon_v_coarse != unsafe { nil } {
			photon_cs := 16
			if start_pos < 0 || (start_pos % photon_cs) != 0 {
				m.set_photon_coarse_len_synced(slot0, 0)
			} else {
				chunk_off := start_pos / photon_cs
				num_chunks := rows / photon_cs
				chunk_bytes := u64(num_kv_heads) * u64(head_dim) * 2
				if chunk_bytes > 0 {
					byte_off := u64(chunk_off) * chunk_bytes
					need_coarse := u64(chunk_off + num_chunks) * chunk_bytes
					if need_coarse <= m.kv_bufs.photon_coarse_stride {
						lk_coarse := unsafe { voidptr(u64(m.kv_bufs.photon_k_coarse) + u64(safe_kv_idx) * m.kv_bufs.photon_coarse_stride + byte_off) }
						lv_coarse := unsafe { voidptr(u64(m.kv_bufs.photon_v_coarse) + u64(safe_kv_idx) * m.kv_bufs.photon_coarse_stride + byte_off) }
						photon_layers := if m.kv_bufs.kv_num_layers > 0 {
							m.kv_bufs.kv_num_layers
						} else {
							1
						}
						max_chunks := int(m.kv_bufs.photon_coarse_stride / chunk_bytes)
						prev_valid_c := if safe_kv_idx < m.kv_bufs.photon_log_m_eff_valid_chunks.len {
							m.kv_bufs.photon_log_m_eff_valid_chunks[safe_kv_idx]
						} else {
							0
						}
						prev_lme_ok := chunk_off == 0 || prev_valid_c >= chunk_off
						mut use_lse_compress := false
						if prev_lme_ok {
							m.sync_to_arenas()
							use_lse_compress = m.arenas.ensure_photon_log_m_eff(photon_layers, max_chunks, num_kv_heads, chunk_off)
							m.sync_from_arenas()
						}
						use_photon_aux := m.cfg.aux_stream_overlap && m.streams.aux != unsafe { nil }
						if use_photon_aux {
							m.streams.fork_aux()
						}
						photon_stream := if use_photon_aux {
							m.streams.aux
						} else {
							m.streams.compute
						}
						if use_lse_compress {
							lme_byte_off := u64(chunk_off) * u64(num_kv_heads) * 4
							l_log_m_eff := unsafe { &f32(u64(voidptr(m.kv_bufs.photon_log_m_eff)) + u64(safe_kv_idx) * m.kv_bufs.photon_log_m_eff_stride + lme_byte_off) }
							rc_pc := cuda.photon_lse_compress_f16(m.act.k_buf, m.act.v_buf, unsafe { nil }, lk_coarse, lv_coarse, l_log_m_eff, i32(num_chunks), i32(photon_cs), i32(num_kv_heads), i32(head_dim), sm_scale, photon_stream)
							if rc_pc != 0 {
								return error('${layer_label} photon_lse_compress_f16 failed: rc=${rc_pc}')
							}
							for m.kv_bufs.photon_log_m_eff_valid_chunks.len <= safe_kv_idx {
								m.kv_bufs.photon_log_m_eff_valid_chunks << 0
							}
							m.kv_bufs.photon_log_m_eff_valid_chunks[safe_kv_idx] = chunk_off + num_chunks
						} else {
							if safe_kv_idx < m.kv_bufs.photon_log_m_eff_valid_chunks.len {
								m.kv_bufs.photon_log_m_eff_valid_chunks[safe_kv_idx] = 0
							}
							rc_pc := cuda.photon_chunk_compress_f16(m.act.k_buf, m.act.v_buf, lk_coarse, lv_coarse, i32(num_chunks), i32(photon_cs), i32(num_kv_heads), i32(head_dim), photon_stream)
							if rc_pc != 0 {
								return error('${layer_label} photon_chunk_compress_f16 failed: rc=${rc_pc}')
							}
						}
						if use_photon_aux {
							photon_aux_pending = true
						}
					}
				}
			}
		}
	}
	if !used_fused_qk_kv && (m.weight_loader.aqua_state.enabled || m.weight_loader.aqua_state.sgf_enabled) {
		m.weight_loader.apply_aqua_kv_pipeline(lw.idx, slot0, rows, hidden_dim, num_kv_heads, head_dim, rotary_dim, theta, start_pos, slot_ids, positions, extra_tokens)!
	}
	if !used_fused_qk_kv && (m.cfg.relaxkv_rerope || m.cfg.kv_codec == 'relaxkv') && kv_len > orig_max && m.act.k_buf != unsafe { nil } {
		rc_rk := cuda.relaxkv_rerope_k_f16(m.act.k_buf, m.act.k_buf, rows, num_kv_heads, head_dim, rotary_dim, kv_len - orig_max, theta, m.yarn_attn_factor(), m.streams.compute)
		if rc_rk != 0 {
			return error('qwen4_layers.v: ${layer_label} relaxkv_rerope_k_f16 failed: rc=${rc_rk}')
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
	if !used_fused_qk_kv && m.cfg.sealkv_enabled && l_sk != unsafe { nil } {
		rc_sk := cuda.kv_append_fp16(m.act.k_buf, m.act.v_buf, l_sk, m.kv_bufs.page_fp16_slot, desc_ptr, i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), m.streams.compute)
		if rc_sk != 0 {
			return error('${layer_label} kv_append_fp16(sealkv) failed: rc=${rc_sk}')
		}
	}
	mut o_in := m.act.attn_out
	mut o_pre_rotated := false
	mut attn_fused_gate_had := false
	mut use_photon_topk := false
	if !is_prefill && !use_wide_fa2 && !use_qsa_topk && m.cfg.photon_enabled && !(codecs.PhotonV3Config{ enabled: m.cfg.photon_enabled }).is_exact_layer(safe_kv_idx) && bsz == 1 && m.kv_bufs.photon_owner_slot == slot0 && kv_len > 2048 && n_pages >= qsa_topk_n * 2
		&& m.kv_bufs.photon_k_coarse != unsafe { nil } && m.kv_bufs.photon_coarse_stride > 0
		&& m.kv_bufs.qsa_topk_indices != unsafe { nil } {
		photon_chunk_bytes := u64(num_kv_heads) * u64(head_dim) * 2
		max_photon_chunks := if photon_chunk_bytes > 0 {
			int(m.kv_bufs.photon_coarse_stride / photon_chunk_bytes)
		} else {
			0
		}
		raw_photon_chunks := m.slot_bank.photon_coarse_len_for(slot0)
		eff_photon_chunks := if raw_photon_chunks < max_photon_chunks {
			raw_photon_chunks
		} else {
			max_photon_chunks
		}
		if eff_photon_chunks > 0 {
			if photon_aux_pending {
				m.streams.join_aux()
				photon_aux_pending = false
			}
			lk_coarse := unsafe { voidptr(u64(m.kv_bufs.photon_k_coarse) + u64(safe_kv_idx) * m.kv_bufs.photon_coarse_stride) }
			rc_ps := cuda.photon_select_pages_f16(m.act.q_buf, lk_coarse, m.kv_bufs.d_seqlens, m.kv_bufs.qsa_topk_indices,
				i32(eff_photon_chunks), i32(16), i32(ps),
				i32(num_q_heads), i32(num_kv_heads), i32(head_dim), i32(qsa_topk_n),
				m.streams.compute)
			if rc_ps != 0 {
				return error('${layer_label} photon_select_pages_f16 failed: rc=${rc_ps}')
			}
			if m.kv_bufs.pillar_ema_scores != unsafe { nil } && m.kv_bufs.pillar_topk_pages != unsafe { nil }
				&& m.kv_bufs.pillar_cap_pages >= n_pages && m.kv_bufs.specache_scores != unsafe { nil }
				&& m.kv_bufs.specache_cap_pages >= n_pages {
				rc_pa := cuda.pillar_accumulate_scores_f16(m.kv_bufs.specache_scores, m.kv_bufs.pillar_ema_scores, n_pages, f32(0.85), m.streams.compute)
				if rc_pa != 0 {
					return error('qwen4_layers.v: ${layer_label} pillar_accumulate_scores_f16 failed: rc=${rc_pa}')
				}
				rc_pt := cuda.pillar_select_topk_pages(m.kv_bufs.pillar_ema_scores, m.kv_bufs.pillar_topk_pages, n_pages, qsa_topk_n, 2, 4, m.streams.compute)
				if rc_pt != 0 {
					return error('qwen4_layers.v: ${layer_label} pillar_select_topk_pages failed: rc=${rc_pt}')
				}
			}
			use_photon_topk = true
		}
	}
	use_sparse_topk := use_qsa_topk || use_photon_topk
	if use_photon_topk && !is_prefill && rows == 1 && bsz == 1 && total_kv_wv > 32768
		&& m.kv_bufs.photon_fine_k_ring != unsafe { nil } && m.kv_bufs.photon_fine_v_ring != unsafe { nil }
		&& m.kv_bufs.photon_k_coarse != unsafe { nil } && m.kv_bufs.photon_v_coarse != unsafe { nil }
		&& m.kv_bufs.photon_tail_cap > 0 && m.kv_bufs.photon_log_m_eff != unsafe { nil } {
		photon_layers_lse := if m.kv_bufs.kv_num_layers > 0 { m.kv_bufs.kv_num_layers } else { 1 }
		m.sync_to_arenas()
		if !m.arenas.ensure_photon_lse_total(photon_layers_lse, rows, num_q_heads) {
			eprintln('[photon] WARN: ensure_photon_lse_total failed for layers=${photon_layers_lse}, rows=${rows}, nq=${num_q_heads}')
		}
		m.sync_from_arenas()
	}
	mut async_state_ok := false
	if m.cfg.async_attn_enabled && bsz == 1 && qsa_n > 0 && kv_idx >= 0
		&& kv_idx < m.qsa_layers.len && lw.o_proj != unsafe { nil } && slot0 >= 0 {
		m.sync_to_arenas()
		async_state_ok = m.arenas.ensure_async_attn_state(hidden_dim)
		m.sync_from_arenas()
	}
	async_qsa_eligible := async_state_ok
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
				rc_we := cuda.stream_wait_event(m.streams.compute, m.async_attn.ev[prev_eidx])
				m.async_attn.ev_armed[prev_eidx] = false
				if rc_we != 0 {
					return error('qwen4_layers.v: ${layer_label} stream_wait_event(async_attn) failed: rc=${rc_we}')
				}
			}
			prev_y := m.arenas.async_attn_y_buf(slot0, kv_idx, prev_p)
			rc_ay := cuda.memcpy_async(out_buf, prev_y, row_bytes, cuda.cuda_memcpy_device_to_device, m.streams.compute)
			if rc_ay != 0 {
				return error('${layer_label} async_decode memcpy_async(prev_y) failed: rc=${rc_ay}')
			}
		} else {
			rc_az := cuda.memset_async(out_buf, 0, row_bytes, m.streams.compute)
			if rc_az != 0 {
				return error('${layer_label} async_decode memset_async(out_buf) failed: rc=${rc_az}')
			}
		}
		o_out_buf = m.arenas.async_attn_y_buf(slot0, kv_idx, async_next_p)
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
		can_wide_gated := has_sigmoid_gate && lw.q_out_dim == 2 * q_dim && gate_deinterleaved
			&& (head_dim & 127) == 0 && lw.o_lin.is_exl3
			&& lw.o_lin.suh != unsafe { nil } && lw.o_lin.svh != unsafe { nil }
			&& m.act.up_buf != unsafe { nil }
		if d_tree_mask != unsafe { nil } && rows <= 16 {
			rc_tr := cuda.nvfp4_paged_attn_decode_tree(m.act.q_buf, lk_nvfp4, lk_scales, lk_mean, lv_nvfp4, lv_scales, l_sk, sk_slot, desc_ptr, m.act.attn_out, i32(num_q_heads), i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), sm_scale, topk_ptr, topk_n, i32(rows), d_tree_mask, m.streams.compute)
			if rc_tr != 0 {
				return error('${layer_label} paged_attn_decode_tree failed: rc=${rc_tr}')
			}
		} else if rows > 8 {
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
		} else if can_wide_gated {
			gate_src := if gate_in_up_buf { m.act.up_buf } else { m.act.gate_buf }
			gate_dst := if gate_in_up_buf { m.act.gate_buf } else { m.act.up_buf }
			rc_mr := cuda.nvfp4_paged_attn_decode_mr_gated(m.act.q_buf, lk_nvfp4, lk_scales, lk_mean, lv_nvfp4, lv_scales, l_sk, sk_slot, desc_ptr, gate_src, lw.o_lin.suh, gate_dst, i32(num_q_heads), i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), sm_scale, topk_ptr, topk_n, i32(rows), if kv_len >= 2048 {
				i32(1)
			} else {
				i32(0)
			}, m.streams.compute)
			if rc_mr != 0 {
				return error('${layer_label} paged_attn_decode_mr_gated failed: rc=${rc_mr}')
			}
			o_in = gate_dst
			o_pre_rotated = true
			attn_fused_gate_had = true
		} else {
			rc_mr := cuda.nvfp4_paged_attn_decode_mr_ex(m.act.q_buf, lk_nvfp4, lk_scales, lk_mean, lv_nvfp4, lv_scales, l_sk, sk_slot, desc_ptr, m.act.attn_out, i32(num_q_heads), i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), sm_scale, topk_ptr, topk_n, i32(rows), if kv_len >= 2048 {
				i32(1)
			} else {
				i32(0)
			}, m.streams.compute)
			if rc_mr != 0 {
				return error('${layer_label} paged_attn_decode_mr failed: rc=${rc_mr}')
			}
		}
	} else if m.cfg.batch_mr_splitkv_enabled && !is_prefill && bsz > 1 && rows > bsz && extra_tokens > 1 && rows == bsz * extra_tokens
		&& rows <= 256 && !use_wide_fa2 && d_tree_mask == unsafe { nil } {
		mut sk_slot_bmr := m.kv_bufs.page_fp16_slot
		if l_sk == unsafe { nil } || sk_slot_bmr == unsafe { nil } {
			sk_slot_bmr = unsafe { nil }
		}
		rc_bmr := cuda.nvfp4_paged_attn_decode_mr_ex(m.act.q_buf, lk_nvfp4, lk_scales, lk_mean, lv_nvfp4, lv_scales, l_sk, sk_slot_bmr, desc_ptr, m.act.attn_out, i32(num_q_heads), i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), sm_scale, unsafe { &i32(nil) }, 0, i32(rows), 0, m.streams.compute)
		if rc_bmr != 0 {
			return error('${layer_label} paged_attn_decode_mr(batched) failed: rc=${rc_bmr}')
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
						rc_us := cuda.stream_synchronize(m.streams.compute)
						if rc_us != 0 {
							return error('${layer_label} stream_synchronize(d_uniprefill_scores) failed: rc=${rc_us}')
						}
						m.graph_runner.invalidate_captured()
						cuda.free_device(voidptr(m.kv_bufs.d_uniprefill_scores))
						m.kv_bufs.d_uniprefill_scores = unsafe { nil }
						m.kv_bufs.uniprefill_scores_cap = 0
					}
					cap_sc := if need_sc < u64(4096) { u64(4096) } else { need_sc }
					m.kv_bufs.d_uniprefill_scores = unsafe { &f32(cuda.malloc_device(cap_sc)!) }
					m.kv_bufs.uniprefill_scores_cap = cap_sc
				}
				// Zero only active prefix [0..need_sc); fa2_prefill_dispatch uses atomicAdd into d_block_scores.
				rc_uz := cuda.memset_async(voidptr(m.kv_bufs.d_uniprefill_scores), 0, need_sc, m.streams.compute)
				if rc_uz != 0 {
					return error('${layer_label} memset_async(d_uniprefill_scores) failed: rc=${rc_uz}')
				}
				rc_fa := cuda.flash_attn_prefill_scored_f16(m.act.q_buf, m.act.k_buf, m.act.v_buf,
					m.act.attn_out, i32(rows), i32(rows),
					i32(num_q_heads), i32(num_kv_heads), i32(head_dim),
					sm_scale, i32(0), m.kv_bufs.d_uniprefill_scores, m.streams.compute)
				if rc_fa != 0 {
					return error('${layer_label} flash_attn_prefill_scored_f16 failed: rc=${rc_fa}')
				}
			} else if use_triangle_direct {
				rc_fa := cuda.flash_attn_prefill_triangle_f16(m.act.q_buf, m.act.k_buf, m.act.v_buf,
					m.act.attn_out, i32(rows), i32(rows),
					i32(num_q_heads), i32(num_kv_heads), i32(head_dim),
					sm_scale, i32(0), i32(256), i32(1024), i32(256), m.streams.compute)
				if rc_fa != 0 {
					return error('${layer_label} flash_attn_prefill_triangle_f16(direct) failed: rc=${rc_fa}')
				}
			} else {
				rc_fa := cuda.flash_attn_prefill_flat_f16(m.act.q_buf, m.act.k_buf, m.act.v_buf,
					m.act.attn_out, i32(rows), i32(rows),
					i32(num_q_heads), i32(num_kv_heads), i32(head_dim),
					sm_scale, i32(0), m.streams.compute)
				if rc_fa != 0 {
					return error('${layer_label} flash_attn_prefill_flat_f16(direct) failed: rc=${rc_fa}')
				}
			}
			used_flat_fa2 = true
		} else if q4rt.should_use_nvfp4_paged_prefill_gqa_tc(is_prefill, use_wide_fa2 && rows <= 128, start_pos, bsz,
			head_dim, num_q_heads, num_kv_heads, m.kv_bufs.d_block_table != unsafe { nil }, cuda.is_cuda_enabled()) {
			rc_gqa := cuda.nvfp4_paged_prefill_gqa_tc(m.act.q_buf, lk_nvfp4, lk_scales, lk_mean, lv_nvfp4, lv_scales,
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
				m.graph_runner.invalidate_captured()
				if m.kv_bufs.flat_kv_k_buf != unsafe { nil } {
					rc_fs := cuda.stream_synchronize(m.streams.compute)
					if rc_fs != 0 {
						return error('${layer_label} stream_synchronize(flat_kv) failed: rc=${rc_fs}')
					}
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
				rc_dq := cuda.nvfp4_dequant_kv_layer_f16_kvarn(lk_nvfp4, lk_scales, lk_mean, unsafe { nil }, lv_nvfp4, lv_scales,
					l_sk, unsafe { nil }, m.kv_bufs.d_block_table, sk_slot_pf,
					m.kv_bufs.flat_kv_k_buf, m.kv_bufs.flat_kv_v_buf,
					i32(total_kv), i32(num_kv_heads), i32(head_dim), i32(ps), i32(0), m.streams.compute)
				if rc_dq != 0 {
					return error('${layer_label} nvfp4_dequant_kv_layer_f16_kvarn failed: rc=${rc_dq}')
				}
				use_triangle_flat := is_prefill && m.cfg.triangle_mix_start_qsa > 0 && qsa_n >= m.cfg.triangle_mix_start_qsa && total_kv > 1536
				rc_fa := if use_triangle_flat {
					cuda.flash_attn_prefill_triangle_f16(m.act.q_buf, m.kv_bufs.flat_kv_k_buf, m.kv_bufs.flat_kv_v_buf,
						m.act.attn_out, i32(rows), i32(total_kv),
						i32(num_q_heads), i32(num_kv_heads), i32(head_dim),
						sm_scale, i32(start_pos), i32(256), i32(1024), i32(256), m.streams.compute)
				} else {
					cuda.flash_attn_prefill_flat_f16(m.act.q_buf, m.kv_bufs.flat_kv_k_buf, m.kv_bufs.flat_kv_v_buf,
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
		can_fused_decode_gate_had := !is_prefill && rows == bsz && bsz <= 16
			&& has_sigmoid_gate && lw.q_out_dim == 2 * q_dim && gate_deinterleaved
			&& (head_dim & 127) == 0 && lw.o_lin.is_exl3
			&& lw.o_lin.suh != unsafe { nil } && lw.o_lin.svh != unsafe { nil }
			&& m.act.up_buf != unsafe { nil }
		can_hydragen := !is_prefill && rows == bsz && bsz >= 2 && m.cfg.hydragen_prefix_enabled
			&& m.kv_bufs.hydragen_active && m.kv_bufs.hydragen_shared_pages >= 2
			&& m.kv_bufs.hydragen_scratch != unsafe { nil } && !use_sparse_topk
			&& head_dim <= 256 && (head_dim % 16) == 0 && m.kv_bufs.d_block_table != unsafe { nil }
		photon_fine_plane_ok := m.kv_bufs.photon_fine_layer_stride > 0
			&& (u64(safe_kv_idx) + 1) * m.kv_bufs.photon_fine_layer_stride <= m.kv_bufs.photon_fine_cap / 2
		photon_coarse_len := m.slot_bank.photon_coarse_len_for(slot0)
		photon_aligned_exact, photon_fine_len, _, photon_overlap_chunks := photon_decode_range(total_kv_wv, m.kv_bufs.photon_tail_cap, photon_coarse_len, rows)
		photon_chunk_bytes_ov := u64(num_kv_heads) * u64(head_dim) * 2
		photon_max_coarse := if photon_chunk_bytes_ov > 0 {
			int(m.kv_bufs.photon_coarse_stride / photon_chunk_bytes_ov)
		} else {
			0
		}
		photon_lme_valid_c := if safe_kv_idx < m.kv_bufs.photon_log_m_eff_valid_chunks.len {
			m.kv_bufs.photon_log_m_eff_valid_chunks[safe_kv_idx]
		} else {
			0
		}
		photon_lme_need := u64(photon_coarse_len) * u64(num_kv_heads) * 4
		photon_lse_need := u64(rows) * u64(num_q_heads) * 4
		photon_lse_layer_ok := m.kv_bufs.photon_lse_total != unsafe { nil }
			&& m.kv_bufs.photon_lse_layer_stride >= photon_lse_need
			&& (u64(safe_kv_idx) + 1) * m.kv_bufs.photon_lse_layer_stride <= m.kv_bufs.photon_lse_cap
		photon_can_ie := photon_aligned_exact && photon_overlap_chunks > 0
			&& photon_overlap_chunks <= photon_coarse_len && photon_coarse_len <= photon_max_coarse
			&& photon_lme_valid_c >= photon_coarse_len && m.kv_bufs.photon_log_m_eff != unsafe { nil }
			&& m.kv_bufs.photon_log_m_eff_stride >= photon_lme_need && photon_lse_layer_ok
		photon_can_no_ov := photon_aligned_exact && photon_overlap_chunks == 0
			&& photon_coarse_len <= photon_max_coarse
		can_photon_hier := use_photon_topk && !is_prefill && rows == 1 && bsz == 1 && total_kv_wv > 32768
			&& m.kv_bufs.photon_fine_k_ring != unsafe { nil } && m.kv_bufs.photon_fine_v_ring != unsafe { nil }
			&& photon_fine_plane_ok && m.kv_bufs.photon_k_coarse != unsafe { nil }
			&& m.kv_bufs.photon_v_coarse != unsafe { nil } && m.kv_bufs.photon_tail_cap > 0
			&& (photon_can_ie || photon_can_no_ov)
		can_cluster_decode := !is_prefill && rows == 1 && bsz == 1 && m.cfg.kv_codec == 'fp16_cluster'
			&& m.kv_bufs.flat_kv_k_buf != unsafe { nil } && m.kv_bufs.flat_kv_v_buf != unsafe { nil }
			&& kv_len > 0 && m.kv_bufs.flat_kv_cap >= u64(kv_len) * u64(num_kv_heads) * u64(head_dim) * 2
		if can_photon_hier {
			lk_coarse := unsafe { voidptr(u64(m.kv_bufs.photon_k_coarse) + u64(safe_kv_idx) * m.kv_bufs.photon_coarse_stride) }
			lv_coarse := unsafe { voidptr(u64(m.kv_bufs.photon_v_coarse) + u64(safe_kv_idx) * m.kv_bufs.photon_coarse_stride) }
			lk_fine := unsafe { voidptr(u64(m.kv_bufs.photon_fine_k_ring) + u64(safe_kv_idx) * m.kv_bufs.photon_fine_layer_stride) }
			lv_fine := unsafe { voidptr(u64(m.kv_bufs.photon_fine_v_ring) + u64(safe_kv_idx) * m.kv_bufs.photon_fine_layer_stride) }
			if photon_can_ie {
				if m.kv_bufs.photon_lse_cap == 0 || m.kv_bufs.photon_log_m_eff_cap == 0 {
					return error('${layer_label} photon_inclusion_exclusion_sub_f16 missing buffer capacity metadata')
				}
				lse_base := u64(voidptr(m.kv_bufs.photon_lse_total))
				lme_base := u64(voidptr(m.kv_bufs.photon_log_m_eff))
				disjoint := (lse_base < lme_base && lme_base - lse_base >= m.kv_bufs.photon_lse_cap)
					|| (lme_base < lse_base && lse_base - lme_base >= m.kv_bufs.photon_log_m_eff_cap)
				if !disjoint {
					return error('${layer_label} photon_inclusion_exclusion_sub_f16 aliased lse_total and log_m_eff buffers')
				}
				l_lse_total := unsafe { &f32(u64(voidptr(m.kv_bufs.photon_lse_total)) + u64(safe_kv_idx) * m.kv_bufs.photon_lse_layer_stride) }
				l_log_m_eff := unsafe { &f32(u64(voidptr(m.kv_bufs.photon_log_m_eff)) + u64(safe_kv_idx) * m.kv_bufs.photon_log_m_eff_stride) }
				// Step 1: coarse-only attention writes attn_out and per-layer running LSE (no fine double-count).
				rc_ph := cuda.photon_lse_hier_attn_f16(m.act.q_buf, unsafe { nil }, unsafe { nil }, lk_coarse, lv_coarse, l_log_m_eff, m.act.attn_out, l_lse_total, i32(rows), i32(0), i32(photon_coarse_len), i32(num_q_heads), i32(num_kv_heads), i32(head_dim), sm_scale, attn_stream)
				if rc_ph != 0 {
					return error('${layer_label} photon_lse_hier_attn_f16 failed: rc=${rc_ph}')
				}
				// Step 2: inclusion-exclusion subtracts overlapping coarse chunks and adds exact fine ring once.
				ov_off := u64(photon_coarse_len - photon_overlap_chunks) * photon_chunk_bytes_ov
				lk_coarse_ov := unsafe { voidptr(u64(lk_coarse) + ov_off) }
				lv_coarse_ov := unsafe { voidptr(u64(lv_coarse) + ov_off) }
				l_log_m_eff_ov := unsafe { &f32(u64(voidptr(l_log_m_eff)) + u64(photon_coarse_len - photon_overlap_chunks) * u64(num_kv_heads) * 4) }
				rc_ie := cuda.photon_inclusion_exclusion_sub_f16(m.act.q_buf, m.act.attn_out, l_lse_total, lk_coarse_ov, lv_coarse_ov, l_log_m_eff_ov, lk_fine, lv_fine, i32(rows), i32(photon_overlap_chunks), i32(photon_fine_len), i32(num_q_heads), i32(num_kv_heads), i32(head_dim), sm_scale, attn_stream)
				if rc_ie != 0 {
					return error('${layer_label} photon_inclusion_exclusion_sub_f16 failed: rc=${rc_ie}')
				}
			} else {
				rc_ph := cuda.photon_hier_attn_decode_f16(m.act.q_buf, lk_fine, lv_fine, lk_coarse, lv_coarse, m.act.attn_out, i32(rows), i32(photon_fine_len), i32(photon_coarse_len), i32(num_q_heads), i32(num_kv_heads), i32(head_dim), sm_scale, attn_stream)
				if rc_ph != 0 {
					return error('${layer_label} photon_hier_attn_decode_f16 failed: rc=${rc_ph}')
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
			o_bytes := q4rt.align_up_256(u64(bsz) * u64(q_dim) * 2)
			lse_bytes := q4rt.align_up_256(u64(bsz) * u64(num_q_heads) * 4)
			o_pfx := m.kv_bufs.hydragen_scratch
			o_sfx := unsafe { voidptr(u64(m.kv_bufs.hydragen_scratch) + o_bytes) }
			lse_pfx := unsafe { &f32(u64(m.kv_bufs.hydragen_scratch) + o_bytes * 2) }
			lse_sfx := unsafe { &f32(u64(m.kv_bufs.hydragen_scratch) + o_bytes * 2 + lse_bytes) }
			rc_hp := cuda.hydragen_shared_prefix_qsa_f16(m.act.q_buf, lk_nvfp4, lk_scales, lk_mean, lv_nvfp4, lv_scales, l_sk, sk_slot, m.kv_bufs.d_block_table, m.kv_bufs.hydragen_shared_pages, m.kv_bufs.hydragen_shared_len, bsz, num_q_heads, num_kv_heads, head_dim, ps, sm_scale, o_pfx, lse_pfx, m.streams.compute)
			if rc_hp != 0 {
				return error('${layer_label} hydragen_shared_prefix_qsa_f16(prefix) failed: rc=${rc_hp}')
			}
			h_stride := if desc_ptr.max_seq_pages > 0 {
				int(desc_ptr.max_seq_pages)
			} else {
				m.graph_runner.max_seq_pages
			}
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
		if m.cfg.kv_codec == 'srh_retro' && rows == 1 && bsz == 1 && m.kv_bufs.srh_head_scores != unsafe { nil } && m.kv_bufs.flat_kv_k_buf != unsafe { nil } {
			rc_ss := cuda.compute_srh_head_scores_f32(m.act.q_buf, m.kv_bufs.flat_kv_k_buf, m.kv_bufs.srh_head_scores, i32(num_q_heads), i32(num_kv_heads), i32(head_dim), attn_stream)
			if rc_ss != 0 {
				return error('qwen4_layers.v: ${layer_label} compute_srh_head_scores_f32 failed: rc=${rc_ss}')
			}
			// Target buffer is o_in (gate_dst when fused decode gate+Had is active); refuse silent self-blend when no distinct delta_out exists.
			if o_in == m.act.attn_out || !attn_fused_gate_had {
				return error('qwen4_layers.v: ${layer_label} srh_retro requires a distinct delta_out revision buffer (not populated)')
			}
			rc_ra := cuda.retro_attn_revise_f16(o_in, m.act.attn_out, m.kv_bufs.srh_head_scores, i32(rows), i32(num_q_heads), i32(head_dim), attn_stream)
			if rc_ra != 0 {
				return error('qwen4_layers.v: ${layer_label} retro_attn_revise_f16 failed: rc=${rc_ra}')
			}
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
	$if es_stage_prof ? {
		m.prof_swap(.qsa_attn, .qsa_proj)
	}
	if lw.o_proj != unsafe { nil } {
		o_work_x := if o_pre_rotated { unsafe { nil } } else { m.act.work_x }
		rc_o := if o_pre_rotated {
			cuda.gemv_exl3_had(o_in, lw.o_lin.w, unsafe { nil }, lw.o_lin.svh, o_work_x, o_out_buf, i32(rows), i32(q_dim), i32(hidden_dim), i32(lw.o_lin.bpw), i32(lw.o_lin.cb), attn_stream)
		} else {
			m.run_linear_on_stream(o_in, &lw.o_lin, o_out_buf, rows, q_dim, hidden_dim, attn_stream)
		}
		if rc_o != 0 {
			return error('${layer_label} o_proj failed: rc=${rc_o}')
		}
		if m.lora_stack.active && m.lora_stack.adapters.len > 0 {
			rc_lo := m.lora_stack.apply_module('model.layers.${lw.idx}.self_attn.o_proj', o_out_buf, o_in, rows, q_dim, hidden_dim, voidptr(attn_stream))
			if rc_lo != 0 {
				return error('${layer_label} lora o_proj failed: rc=${rc_lo}')
			}
		}
		$if es_stage_prof ? {
			m.prof_end(.qsa_proj)
		}
	}
	if async_decode && async_state_idx >= 0 {
		next_eidx := async_state_idx * 2 + async_next_p
		if async_on_aux {
			if m.async_attn.ev[next_eidx] == unsafe { nil } {
				m.async_attn.ev[next_eidx] = cuda.event_create()
				if m.async_attn.ev[next_eidx] == unsafe { nil } {
					return error('qwen4_layers.v: ${layer_label} event_create(async_attn) failed')
				}
			}
			rc_er := cuda.event_record(m.async_attn.ev[next_eidx], attn_stream)
			if rc_er != 0 {
				return error('qwen4_layers.v: ${layer_label} event_record(async_attn) failed: rc=${rc_er}')
			}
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
				rc_we := cuda.stream_wait_event(m.streams.compute, m.async_attn.ev[prev_eidx])
				m.async_attn.ev_armed[prev_eidx] = false
				if rc_we != 0 {
					return error('qwen4_layers.v: ${layer_label} stream_wait_event(async_prefill) failed: rc=${rc_we}')
				}
			}
		}
		next_y := m.arenas.async_attn_y_buf(slot0, kv_idx, next_p)
		last_row := unsafe { voidptr(u64(out_buf) + u64(rows - 1) * row_bytes) }
		rc_cy1 := cuda.memcpy_async(next_y, last_row, row_bytes, cuda.cuda_memcpy_device_to_device, m.streams.compute)
		if rc_cy1 != 0 {
			return error('${layer_label} async_prefill memcpy_async(next_y) failed: rc=${rc_cy1}')
		}
		shifted_buf := if m.act.moe_out != unsafe { nil } { m.act.moe_out } else { m.act.attn_out }
		rc_sh := cuda.async_attn_shift_prefill_f16(out_buf, shifted_buf, i32(rows), i32(hidden_dim), i32(1), m.streams.compute)
		if rc_sh != 0 {
			return error('${layer_label} async_attn_shift_prefill_f16 failed: rc=${rc_sh}')
		}
		if start_pos > 0 && prev_valid {
			prev_y := m.arenas.async_attn_y_buf(slot0, kv_idx, prev_p)
			rc_cy2 := cuda.memcpy_async(shifted_buf, prev_y, row_bytes, cuda.cuda_memcpy_device_to_device, m.streams.compute)
			if rc_cy2 != 0 {
				return error('${layer_label} async_prefill memcpy_async(prev_y) failed: rc=${rc_cy2}')
			}
		}
		rc_cy3 := cuda.memcpy_async(out_buf, shifted_buf, u64(rows) * row_bytes, cuda.cuda_memcpy_device_to_device, m.streams.compute)
		if rc_cy3 != 0 {
			return error('${layer_label} async_prefill memcpy_async(out_buf) failed: rc=${rc_cy3}')
		}
		m.async_attn.parity[state_idx] = next_p
		m.async_attn.valid[state_idx] = true
		m.async_attn.ev_armed[state_idx * 2 + next_p] = false
	}
}

// consume_moe_heat_slot drains a completed async D2H slot from m.moe_heat_ring
// and feeds every real routed expert ID (all rows * ids_per_row, never synthetic
// layer-index modulo) into expert_cache, moe_managed, and last_routed_experts.
fn (mut m Qwen4ExpModel) consume_moe_heat_slot(slot int) {
	if slot < 0 || slot >= infra.moe_heat_ring_slots || !m.moe_heat_ring.armed[slot] {
		return
	}
	if cuda.is_cuda_enabled() && m.moe_heat_ring.ev[slot] != unsafe { nil } {
		rc_s := cuda.event_synchronize(m.moe_heat_ring.ev[slot])
		if rc_s != 0 {
			eprintln('[model] WARN: moe_heat_ring event_synchronize(${slot}) failed: rc=${rc_s}')
			m.moe_heat_ring.armed[slot] = false
			return
		}
	}
	m.moe_heat_ring.armed[slot] = false
	layer_idx := m.moe_heat_ring.layer_idx[slot]
	total := m.moe_heat_ring.rows[slot] * m.moe_heat_ring.ids_per_row[slot]
	num_experts := m.moe_heat_ring.num_experts[slot]
	if total <= 0 || num_experts <= 0 || m.moe_heat_ring.pinned[slot] == unsafe { nil } {
		return
	}
	if m.last_routed_experts.len != total {
		m.last_routed_experts = []int{len: total, init: -1}
	}
	ids_ptr := unsafe { &i32(m.moe_heat_ring.pinned[slot]) }
	m.expert_offload.expert_cache.advance_step()
	for i := 0; i < total; i++ {
		eid := int(unsafe { ids_ptr[i] })
		if eid < 0 || eid >= num_experts {
			m.last_routed_experts[i] = -1
			continue
		}
		m.last_routed_experts[i] = eid
		was_res := m.expert_offload.expert_cache.is_resident(layer_idx, eid)
		_, _, _ = m.expert_offload.expert_cache.record_and_ensure_resident(layer_idx, eid)
		if !was_res && m.expert_offload.expert_cache.resident_count() > m.expert_offload.expert_cache.max_vram_slots {
			eprintln('[model] WARN: expert_cache resident_count=${m.expert_offload.expert_cache.resident_count()} exceeds max_vram_slots=${m.expert_offload.expert_cache.max_vram_slots}')
		}
		_ = m.expert_offload.moe_managed.access_expert(layer_idx, eid)
	}
}

// poll_ready_moe_heat_slots drains completed async D2H ring slots non-blockingly
// via cuda.event_query so pinned slots are recycled before wraparound stalls.
fn (mut m Qwen4ExpModel) poll_ready_moe_heat_slots() {
	if !cuda.is_cuda_enabled() {
		return
	}
	for s := 0; s < infra.moe_heat_ring_slots; s++ {
		if !m.moe_heat_ring.armed[s] || m.moe_heat_ring.ev[s] == unsafe { nil } {
			continue
		}
		rc_q := cuda.event_query(m.moe_heat_ring.ev[s])
		if rc_q == 0 {
			m.consume_moe_heat_slot(s)
		} else if rc_q != 600 {
			eprintln('[model] WARN: moe_heat_ring event_query(${s}) failed: rc=${rc_q}')
			m.consume_moe_heat_slot(s)
		}
	}
}

// enqueue_moe_heat_readback schedules a stream-ordered async D2H copy of real
// routed top-k IDs from d_expert_ids into the bounded 16-slot pinned ring.
// Reclaims the oldest slot only when the ring wraps around (or on flush).
// Never executes during CUDA stream capture (capture_locked).
fn (mut m Qwen4ExpModel) enqueue_moe_heat_readback(layer_idx int, rows int, ids_per_row int, num_experts int) ! {
	if m.graph_runner.capture_locked || !m.expert_offload.moe_managed.cfg.enabled
		|| !cuda.is_cuda_enabled() || m.act.d_expert_ids == unsafe { nil }
		|| rows <= 0 || ids_per_row <= 0 || num_experts <= 0 {
		return
	}
	m.poll_ready_moe_heat_slots()
	max_u64 := u64(0xffffffffffffffff)
	rows_u := u64(rows)
	k_u := u64(ids_per_row)
	if rows_u > max_u64 / k_u || rows_u * k_u > max_u64 / u64(4) || rows_u * k_u > u64(max_int) {
		return error('moe_heat_ring size overflow rows=${rows} ids_per_row=${ids_per_row}')
	}
	total_u := rows_u * k_u
	total := int(total_u)
	need_bytes := total_u * u64(4)
	slot := m.moe_heat_ring.cursor % infra.moe_heat_ring_slots
	if m.moe_heat_ring.armed[slot] {
		m.consume_moe_heat_slot(slot)
	}
	if m.moe_heat_ring.cap_elems[slot] < total || m.moe_heat_ring.pinned[slot] == unsafe { nil } {
		new_ptr := cuda.malloc_host_pinned(need_bytes)!
		if m.moe_heat_ring.pinned[slot] != unsafe { nil } {
			cuda.free_host_pinned(m.moe_heat_ring.pinned[slot])
		}
		m.moe_heat_ring.pinned[slot] = new_ptr
		m.moe_heat_ring.cap_elems[slot] = total
	}
	if m.moe_heat_ring.ev[slot] == unsafe { nil } {
		m.moe_heat_ring.ev[slot] = cuda.event_create()
		if m.moe_heat_ring.ev[slot] == unsafe { nil } {
			return error('moe_heat_ring event_create(${slot}) failed')
		}
	}
	rc_cp := cuda.memcpy_async(m.moe_heat_ring.pinned[slot], voidptr(m.act.d_expert_ids),
		need_bytes, cuda.cuda_memcpy_device_to_host, m.streams.compute)
	if rc_cp != 0 {
		return error('moe_heat_ring memcpy_async D2H failed at layer ${layer_idx}: rc=${rc_cp}')
	}
	rc_ev := cuda.event_record(m.moe_heat_ring.ev[slot], m.streams.compute)
	if rc_ev != 0 {
		return error('moe_heat_ring event_record failed at layer ${layer_idx}: rc=${rc_ev}')
	}
	m.moe_heat_ring.layer_idx[slot] = layer_idx
	m.moe_heat_ring.rows[slot] = rows
	m.moe_heat_ring.ids_per_row[slot] = ids_per_row
	m.moe_heat_ring.num_experts[slot] = num_experts
	m.moe_heat_ring.armed[slot] = true
	m.moe_heat_ring.cursor = (slot + 1) % infra.moe_heat_ring_slots
}

fn (mut m Qwen4ExpModel) flush_moe_heat_ring() {
	for s := 0; s < infra.moe_heat_ring_slots; s++ {
		if m.moe_heat_ring.armed[s] {
			m.consume_moe_heat_slot(s)
		}
	}
}

fn (mut m Qwen4ExpModel) close_moe_heat_ring() {
	m.flush_moe_heat_ring()
	for s := 0; s < infra.moe_heat_ring_slots; s++ {
		if m.moe_heat_ring.ev[s] != unsafe { nil } {
			if cuda.is_cuda_enabled() {
				cuda.event_destroy(m.moe_heat_ring.ev[s])
			}
			m.moe_heat_ring.ev[s] = unsafe { nil }
		}
		if m.moe_heat_ring.pinned[s] != unsafe { nil } {
			if cuda.is_cuda_enabled() {
				cuda.free_host_pinned(m.moe_heat_ring.pinned[s])
			}
			m.moe_heat_ring.pinned[s] = unsafe { nil }
		}
		m.moe_heat_ring.cap_elems[s] = 0
		m.moe_heat_ring.layer_idx[s] = 0
		m.moe_heat_ring.rows[s] = 0
		m.moe_heat_ring.ids_per_row[s] = 0
		m.moe_heat_ring.num_experts[s] = 0
		m.moe_heat_ring.armed[s] = false
	}
	m.moe_heat_ring.cursor = 0
}

fn (mut m Qwen4ExpModel) run_moe_exl3_block(lw &infra.LayerRuntimeWeights, layer_label string, rows int, bsz int, hidden_dim int, moe_inter_dim int, shared_inter_dim int, num_experts int, top_k int, prune f32, is_prefill bool) ! {
	if m.act.normed == unsafe { nil } || m.act.moe_out == unsafe { nil } {
		return
	}
	if !is_prefill && rows > 1 && m.cfg.moe_spec_budget > 0 && bsz > 1 && rows % bsz != 0 {
		return error('${layer_label} moe_spec_budget_f32 requires rows(${rows}) divisible by bsz(${bsz})')
	}
	moe_root_stride := if bsz <= 1 {
		rows
	} else {
		rows / bsz
	}
	if !is_prefill && rows > 1 && m.cfg.moe_spec_budget > 0 && moe_root_stride <= 0 {
		return error('${layer_label} moe_spec_budget_f32 computed invalid root_stride=${moe_root_stride} (rows=${rows}, bsz=${bsz})')
	}
	if lw.d_gate_trellis != unsafe { nil } && lw.moe_router != unsafe { nil } && m.act.d_expert_ids != unsafe { nil } && m.act.d_expert_weights != unsafe { nil } {
		t_mr0 := m.prof_mark()
		if rows <= 63 && lw.shared_expert_folded && lw.shared_expert_gate_w != unsafe { nil } {
			rc_tk := cuda.moe_topk_with_shared_f32(m.act.normed, lw.moe_router, lw.shared_expert_gate_w, m.act.d_expert_ids, m.act.d_expert_weights, m.act.d_shared_gate, i32(rows), i32(hidden_dim), i32(num_experts), i32(top_k), 1, m.streams.compute)
			if rc_tk != 0 {
				return error('${layer_label} moe_topk_with_shared_f32 failed: rc=${rc_tk}')
			}
			if !is_prefill && rows > 1 && m.cfg.moe_spec_budget > 0 && moe_root_stride > 1 {
				rc_mb := cuda.moe_spec_budget_f32(m.act.d_expert_ids, m.act.d_expert_weights, i32(rows), i32(top_k + 1), i32(top_k), i32(num_experts), i32(m.cfg.moe_spec_budget), i32(moe_root_stride), m.streams.compute)
				if rc_mb != 0 {
					return error('${layer_label} moe_spec_budget_f32(folded_shared) failed: rc=${rc_mb}')
				}
			}
			m.enqueue_moe_heat_readback(lw.idx, rows, top_k + 1, num_experts)!
			cpu_execs := m.expert_offload.moe_offload_partition(&m.manifest, m.streams, &m.act, lw, layer_label, rows, hidden_dim, moe_inter_dim, num_experts, top_k + 1)!
			reordered := m.expert_offload.moe_reorder_observe_and_apply(m.streams, &m.act, lw, layer_label, rows, num_experts, top_k + 1, fn [mut m] () {
				m.graph_runner.invalidate_captured()
			})!
			if reordered && m.expert_offload.reordered_experts.len <= lw.idx {
				return error('${layer_label} expert reorder reported applied without stored mapping')
			}
			t_me0 := m.prof_mark()
			m.prof_add(.moe_route, t_me0 - t_mr0)
			eff_gu_bpw := if lw.expert_gate_up_bpw == 0 && lw.gu_bpw_234 {
				i32(-1)
			} else {
				i32(lw.expert_gate_up_bpw)
			}
			eff_dn_bpw := if lw.expert_down_bpw == 0 && lw.dn_bpw_234 {
				i32(-1)
			} else {
				i32(lw.expert_down_bpw)
			}
			rc_ex := cuda.moe_experts_exl3_mixed(m.act.normed, m.act.d_expert_ids, m.act.d_expert_weights, lw.d_gate_trellis, lw.d_gate_suh, lw.d_gate_svh, lw.d_up_trellis, lw.d_up_suh, lw.d_up_svh, lw.d_down_trellis, lw.d_down_suh, lw.d_down_svh, m.act.moe_scratch, m.act.moe_out, i32(rows), i32(hidden_dim), i32(moe_inter_dim), i32(top_k + 1), eff_gu_bpw, eff_dn_bpw, lw.d_gate_bpw, lw.d_up_bpw, lw.d_down_bpw, i32(lw.expert_cb), m.streams.compute)
			if rc_ex != 0 {
				return error('${layer_label} moe_experts_exl3(folded_shared) failed: rc=${rc_ex}')
			}
			if cpu_execs > 0 {
				m.expert_offload.moe_offload_finish(m.streams, &m.act, layer_label, rows, hidden_dim)!
			}
			m.prof_add(.moe_experts, m.prof_mark() - t_me0)
			return
		}
		has_shared := lw.shared_gate != unsafe { nil } && lw.shared_up != unsafe { nil } && lw.shared_down != unsafe { nil } && m.act.shared_inter_buf != unsafe { nil } && m.act.shared_out_buf != unsafe { nil }
		overlap_shared := has_shared && m.cfg.aux_stream_overlap && m.streams.aux != unsafe { nil } && !m.async_attn.aux_in_flight
		sh_stream := if overlap_shared { m.streams.aux } else { m.streams.compute }
		mut aux_forked := false
		defer { if aux_forked { m.streams.join_aux() } }
		if overlap_shared {
			m.streams.fork_aux()
			aux_forked = true
		}
		if has_shared {
			rc_sg := if !is_prefill && rows == 1 && !lw.sg_lin.is_exl3 && lw.sg_lin.sc == unsafe { nil } && shared_inter_dim <= 2048 {
				cuda.moe_expdec_smem_f16(m.act.gate_buf, m.act.normed, lw.sg_lin.w, rows, hidden_dim, shared_inter_dim, voidptr(sh_stream))
			} else {
				m.run_linear_on_stream(m.act.normed, &lw.sg_lin, m.act.gate_buf, rows, hidden_dim, shared_inter_dim, sh_stream)
			}
			if rc_sg != 0 {
				return error('${layer_label} shared_expert.gate_proj failed: rc=${rc_sg}')
			}
			if m.lora_stack.active && m.lora_stack.adapters.len > 0 {
				rc_lsg := m.lora_stack.apply_module('model.layers.${lw.idx}.mlp.shared_expert.gate_proj', m.act.gate_buf, m.act.normed, rows, hidden_dim, shared_inter_dim, voidptr(sh_stream))
				if rc_lsg != 0 {
					return error('${layer_label} lora shared_expert.gate_proj failed: rc=${rc_lsg}')
				}
			}
			rc_su := m.run_linear_on_stream(m.act.normed, &lw.su_lin, m.act.up_buf, rows, hidden_dim, shared_inter_dim, sh_stream)
			if rc_su != 0 {
				return error('${layer_label} shared_expert.up_proj failed: rc=${rc_su}')
			}
			if m.lora_stack.active && m.lora_stack.adapters.len > 0 {
				rc_lsu := m.lora_stack.apply_module('model.layers.${lw.idx}.mlp.shared_expert.up_proj', m.act.up_buf, m.act.normed, rows, hidden_dim, shared_inter_dim, voidptr(sh_stream))
				if rc_lsu != 0 {
					return error('${layer_label} lora shared_expert.up_proj failed: rc=${rc_lsu}')
				}
			}
			rc_sw := cuda.swiglu_f16(m.act.gate_buf, m.act.up_buf, m.act.shared_inter_buf, i32(rows), i32(shared_inter_dim), sh_stream)
			if rc_sw != 0 {
				return error('${layer_label} shared_expert swiglu_f16 failed: rc=${rc_sw}')
			}
			rc_sd := m.run_linear_on_stream(m.act.shared_inter_buf, &lw.sd_lin, m.act.shared_out_buf, rows, shared_inter_dim, hidden_dim, sh_stream)
			if rc_sd != 0 {
				return error('${layer_label} shared_expert.down_proj failed: rc=${rc_sd}')
			}
			if m.lora_stack.active && m.lora_stack.adapters.len > 0 {
				rc_lsd := m.lora_stack.apply_module('model.layers.${lw.idx}.mlp.shared_expert.down_proj', m.act.shared_out_buf, m.act.shared_inter_buf, rows, shared_inter_dim, hidden_dim, voidptr(sh_stream))
				if rc_lsd != 0 {
					return error('${layer_label} lora shared_expert.down_proj failed: rc=${rc_lsd}')
				}
			}
		}
		rc_tk := cuda.moe_topk_f32(m.act.normed, lw.moe_router, m.act.d_expert_ids, m.act.d_expert_weights, m.act.d_shared_gate, lw.shared_expert_gate_w, i32(rows), i32(hidden_dim), i32(num_experts), i32(top_k), prune, m.streams.compute)
		if rc_tk != 0 {
			return error('${layer_label} moe_topk_f32 failed: rc=${rc_tk}')
		}
		if !is_prefill && rows > 1 && m.cfg.moe_spec_budget > 0 && moe_root_stride > 1 {
			rc_mb := cuda.moe_spec_budget_f32(m.act.d_expert_ids, m.act.d_expert_weights, i32(rows), i32(top_k), i32(top_k), i32(num_experts), i32(m.cfg.moe_spec_budget), i32(moe_root_stride), m.streams.compute)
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
		m.enqueue_moe_heat_readback(lw.idx, rows, top_k, num_experts)!
		cpu_execs := m.expert_offload.moe_offload_partition(&m.manifest, m.streams, &m.act, lw, layer_label, rows, hidden_dim, moe_inter_dim, num_experts, top_k)!
		reordered := m.expert_offload.moe_reorder_observe_and_apply(m.streams, &m.act, lw, layer_label, rows, num_experts, top_k, fn [mut m] () {
			m.graph_runner.invalidate_captured()
		})!
		if reordered && m.expert_offload.reordered_experts.len <= lw.idx {
			return error('${layer_label} expert reorder reported applied without stored mapping')
		}
		t_me0 := m.prof_mark()
		m.prof_add(.moe_route, t_me0 - t_mr0)
		eff_rgu_bpw := if lw.routed_gate_up_bpw == 0 && lw.routed_gu_bpw_234 {
			i32(-1)
		} else {
			i32(lw.routed_gate_up_bpw)
		}
		eff_rdn_bpw := if lw.routed_down_bpw == 0 && lw.routed_dn_bpw_234 {
			i32(-1)
		} else {
			i32(lw.routed_down_bpw)
		}
		rc_ex := cuda.moe_experts_exl3_mixed(m.act.normed, m.act.d_expert_ids, m.act.d_expert_weights, lw.d_gate_trellis, lw.d_gate_suh, lw.d_gate_svh, lw.d_up_trellis, lw.d_up_suh, lw.d_up_svh, lw.d_down_trellis, lw.d_down_suh, lw.d_down_svh, m.act.moe_scratch, m.act.moe_out, i32(rows), i32(hidden_dim), i32(moe_inter_dim), i32(top_k), eff_rgu_bpw, eff_rdn_bpw, lw.d_gate_bpw, lw.d_up_bpw, lw.d_down_bpw, i32(lw.expert_cb), m.streams.compute)
		if rc_ex != 0 { return error('${layer_label} moe_experts_exl3 failed: rc=${rc_ex}') }
		if cpu_execs > 0 {
			m.expert_offload.moe_offload_finish(m.streams, &m.act, layer_label, rows, hidden_dim)!
		}
		if has_shared {
			t_se0 := m.prof_mark()
			m.prof_add(.moe_experts, t_se0 - t_me0)
			if aux_forked {
				aux_forked = false
				m.streams.join_aux()
			}
			// Multiply shared expert output by the router's per-row sigmoid gate
			// (d_shared_gate, final float* value from es_moe_route — do NOT re-sigmoid or pass as half*).
			rc_add := cuda.gate_scaled_residual_add_f16(m.act.moe_out, m.act.shared_out_buf, m.act.d_shared_gate, i32(rows), i32(hidden_dim), m.streams.compute)
			if rc_add != 0 {
				return error('${layer_label} shared_expert gate_scaled_residual_add failed: rc=${rc_add}')
			}
			m.prof_add(.shared_expert, m.prof_mark() - t_se0)
		} else {
			m.prof_add(.moe_experts, m.prof_mark() - t_me0)
		}
		return
	}
	if lw.moe_experts != unsafe { nil } {
		rc_mr := cuda.moe_route_and_gemv(m.act.normed, m.act.router_logits, lw.moe_experts, m.act.moe_out, i32(rows), i32(hidden_dim), i32(num_experts), i32(top_k), prune, m.streams.compute)
		if rc_mr != 0 { return error('${layer_label} moe_route_and_gemv failed: rc=${rc_mr}') }
	}
	if lw.shared_gate != unsafe { nil } && lw.shared_up != unsafe { nil } {
		rc_msw := cuda.swiglu_f16(m.act.gate_buf, m.act.up_buf, m.act.moe_out, i32(rows), i32(hidden_dim), m.streams.compute)
		if rc_msw != 0 { return error('${layer_label} shared swiglu_f16 failed: rc=${rc_msw}') }
	}
}
