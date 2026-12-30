// NemoChonk CUDA-graphed MTP depth=1..3 drafting and per-slot MTP DSA pointer tables.
module nemochonk

import cuda
import math

const nc_mtp_graph_max_depth = 8
const nc_mtp_shortlist_max_blocks = 256

fn (mut m NemoChonkEngine) ensure_nc_mtp_graph_buffers() ! {
	mut new_out := unsafe { nil }
	mut new_meta := unsafe { nil }
	mut new_pout := unsafe { nil }
	mut new_sl_vals := unsafe { nil }
	mut new_sl_ids := unsafe { nil }
	mut committed := false
	defer {
		if !committed {
			m.invalidate_nc_graphs_before_free('ensure_nc_mtp_graph_buffers_rollback') or {
				if m.graph_runner != unsafe { nil } {
					m.graph_runner.invalidate_captured()
				}
			}
			if new_sl_ids != unsafe { nil } {
				cuda.free_device(new_sl_ids)
			}
			if new_sl_vals != unsafe { nil } {
				cuda.free_device(new_sl_vals)
			}
			if new_pout != unsafe { nil } {
				cuda.free_host_pinned(new_pout)
			}
			if new_meta != unsafe { nil } {
				cuda.free_host_pinned(new_meta)
			}
			if new_out != unsafe { nil } {
				cuda.free_device(new_out)
			}
		}
	}
	if m.nc.io.d_mtp_out_ids == unsafe { nil } {
		new_out = cuda.malloc_device(u64(nc_mtp_graph_max_depth) * 4)!
	}
	if m.nc.io.h_pinned_mtp_meta == unsafe { nil } {
		// Layout: [tok0, sid, pos_0 .. pos_{max_depth-1}]
		new_meta = cuda.malloc_host_pinned(u64(2 + nc_mtp_graph_max_depth) * 4)!
	}
	if m.nc.io.h_pinned_mtp_out == unsafe { nil } {
		new_pout = cuda.malloc_host_pinned(u64(nc_mtp_graph_max_depth) * 4)!
	}
	if m.nc.feat.d_mtp_sl_vals == unsafe { nil } {
		new_sl_vals = cuda.malloc_device(u64(nc_mtp_shortlist_max_blocks) * 4)!
	}
	if m.nc.feat.d_mtp_sl_ids == unsafe { nil } {
		new_sl_ids = cuda.malloc_device(u64(nc_mtp_shortlist_max_blocks) * 4)!
	}
	if new_out != unsafe { nil } {
		m.nc.io.d_mtp_out_ids = unsafe { &i32(new_out) }
	}
	if new_meta != unsafe { nil } {
		m.nc.io.h_pinned_mtp_meta = unsafe { &i32(new_meta) }
	}
	if new_pout != unsafe { nil } {
		m.nc.io.h_pinned_mtp_out = unsafe { &i32(new_pout) }
	}
	if new_sl_vals != unsafe { nil } {
		m.nc.feat.d_mtp_sl_vals = unsafe { &f32(new_sl_vals) }
	}
	if new_sl_ids != unsafe { nil } {
		m.nc.feat.d_mtp_sl_ids = unsafe { &i32(new_sl_ids) }
	}
	committed = true
}

pub fn (mut m NemoChonkEngine) invalidate_nc_mtp_graph() {
	if m.nc.graphs.mtp_graph_captured.len > 0 {
		m.nc.graphs.mtp_graph.invalidate_captured()
		m.nc.graphs.mtp_graph_captured.clear()
	}
}

fn (mut m NemoChonkEngine) rebuild_nc_mtp_dsa_ptrs() ! {
	if m.nc.gdp.max_slots <= 0 || m.nc.dsa.d_mtp_dsa_k_ptrs == unsafe { nil } {
		return
	}
	mut k_tbl := []voidptr{cap: m.nc.gdp.max_slots}
	mut v_tbl := []voidptr{cap: m.nc.gdp.max_slots}
	mut ik_tbl := []voidptr{cap: m.nc.gdp.max_slots}
	mut ks_tbl := []voidptr{cap: m.nc.gdp.max_slots}
	mut vs_tbl := []voidptr{cap: m.nc.gdp.max_slots}
	mut iks_tbl := []voidptr{cap: m.nc.gdp.max_slots}
	for sid := 0; sid < m.nc.gdp.max_slots; sid++ {
		if sid < m.nc.dsa.mtp_dsa_k_cache.len {
			k_tbl << m.nc.dsa.mtp_dsa_k_cache[sid]
			v_tbl << m.nc.dsa.mtp_dsa_v_cache[sid]
			ik_tbl << m.nc.dsa.mtp_dsa_idx_k_cache[sid]
		} else {
			k_tbl << voidptr(unsafe { nil })
			v_tbl << voidptr(unsafe { nil })
			ik_tbl << voidptr(unsafe { nil })
		}
		if sid < m.nc.dsa.mtp_dsa_k_scale.len {
			ks_tbl << m.nc.dsa.mtp_dsa_k_scale[sid]
			vs_tbl << m.nc.dsa.mtp_dsa_v_scale[sid]
			iks_tbl << m.nc.dsa.mtp_dsa_idx_k_scale[sid]
		} else {
			ks_tbl << voidptr(unsafe { nil })
			vs_tbl << voidptr(unsafe { nil })
			iks_tbl << voidptr(unsafe { nil })
		}
	}
	new_k := nc_alloc_ptr_table(k_tbl)!
	new_v := nc_alloc_ptr_table(v_tbl) or {
		cuda.free_device(voidptr(new_k))
		return err
	}
	new_ik := nc_alloc_ptr_table(ik_tbl) or {
		cuda.free_device(voidptr(new_v))
		cuda.free_device(voidptr(new_k))
		return err
	}
	new_ks := nc_alloc_ptr_table(ks_tbl) or {
		cuda.free_device(voidptr(new_ik))
		cuda.free_device(voidptr(new_v))
		cuda.free_device(voidptr(new_k))
		return err
	}
	new_vs := nc_alloc_ptr_table(vs_tbl) or {
		cuda.free_device(voidptr(new_ks))
		cuda.free_device(voidptr(new_ik))
		cuda.free_device(voidptr(new_v))
		cuda.free_device(voidptr(new_k))
		return err
	}
	new_iks := nc_alloc_ptr_table(iks_tbl) or {
		cuda.free_device(voidptr(new_vs))
		cuda.free_device(voidptr(new_ks))
		cuda.free_device(voidptr(new_ik))
		cuda.free_device(voidptr(new_v))
		cuda.free_device(voidptr(new_k))
		return err
	}
	if cuda.is_cuda_enabled() && m.streams.compute != unsafe { nil } {
		nc_check(cuda.stream_synchronize(m.streams.compute), 'stream_synchronize(rebuild_nc_mtp_dsa_ptrs)')!
	}
	m.invalidate_nc_mtp_graph()
	nc_free_ptr_table_ref(&m.nc.dsa.d_mtp_dsa_k_ptrs)
	nc_free_ptr_table_ref(&m.nc.dsa.d_mtp_dsa_v_ptrs)
	nc_free_ptr_table_ref(&m.nc.dsa.d_mtp_dsa_idx_k_ptrs)
	nc_free_ptr_table_ref(&m.nc.dsa.d_mtp_dsa_k_scale_ptrs)
	nc_free_ptr_table_ref(&m.nc.dsa.d_mtp_dsa_v_scale_ptrs)
	nc_free_ptr_table_ref(&m.nc.dsa.d_mtp_dsa_idx_k_scale_ptrs)
	m.nc.dsa.d_mtp_dsa_k_ptrs = new_k
	m.nc.dsa.d_mtp_dsa_v_ptrs = new_v
	m.nc.dsa.d_mtp_dsa_idx_k_ptrs = new_ik
	m.nc.dsa.d_mtp_dsa_k_scale_ptrs = new_ks
	m.nc.dsa.d_mtp_dsa_v_scale_ptrs = new_vs
	m.nc.dsa.d_mtp_dsa_idx_k_scale_ptrs = new_iks
}

fn (mut m NemoChonkEngine) update_nc_mtp_dsa_slot_ptrs(sid int) ! {
	if sid < 0 || sid >= m.nc.gdp.max_slots {
		return
	}
	if m.nc.dsa.d_mtp_dsa_k_ptrs == unsafe { nil } {
		zeros := []voidptr{len: m.nc.gdp.max_slots, init: unsafe { nil }}
		new_k := nc_alloc_ptr_table(zeros)!
		new_v := nc_alloc_ptr_table(zeros) or {
			cuda.free_device(voidptr(new_k))
			return err
		}
		new_ik := nc_alloc_ptr_table(zeros) or {
			cuda.free_device(voidptr(new_v))
			cuda.free_device(voidptr(new_k))
			return err
		}
		new_ks := nc_alloc_ptr_table(zeros) or {
			cuda.free_device(voidptr(new_ik))
			cuda.free_device(voidptr(new_v))
			cuda.free_device(voidptr(new_k))
			return err
		}
		new_vs := nc_alloc_ptr_table(zeros) or {
			cuda.free_device(voidptr(new_ks))
			cuda.free_device(voidptr(new_ik))
			cuda.free_device(voidptr(new_v))
			cuda.free_device(voidptr(new_k))
			return err
		}
		new_iks := nc_alloc_ptr_table(zeros) or {
			cuda.free_device(voidptr(new_vs))
			cuda.free_device(voidptr(new_ks))
			cuda.free_device(voidptr(new_ik))
			cuda.free_device(voidptr(new_v))
			cuda.free_device(voidptr(new_k))
			return err
		}
		m.nc.dsa.d_mtp_dsa_k_ptrs = new_k
		m.nc.dsa.d_mtp_dsa_v_ptrs = new_v
		m.nc.dsa.d_mtp_dsa_idx_k_ptrs = new_ik
		m.nc.dsa.d_mtp_dsa_k_scale_ptrs = new_ks
		m.nc.dsa.d_mtp_dsa_v_scale_ptrs = new_vs
		m.nc.dsa.d_mtp_dsa_idx_k_scale_ptrs = new_iks
	}
	ptr_bytes := u64(sizeof(voidptr))
	slot_byte_off := u64(sid) * ptr_bytes
	kc := m.nc.dsa.mtp_dsa_k_cache[sid]
	vc := m.nc.dsa.mtp_dsa_v_cache[sid]
	ikc := m.nc.dsa.mtp_dsa_idx_k_cache[sid]
	dst_kc := unsafe { voidptr(u64(m.nc.dsa.d_mtp_dsa_k_ptrs) + slot_byte_off) }
	dst_vc := unsafe { voidptr(u64(m.nc.dsa.d_mtp_dsa_v_ptrs) + slot_byte_off) }
	dst_ikc := unsafe { voidptr(u64(m.nc.dsa.d_mtp_dsa_idx_k_ptrs) + slot_byte_off) }
	nc_check(cuda.memcpy_sync(dst_kc, voidptr(&kc), ptr_bytes,
		cuda.cuda_memcpy_host_to_device), 'memcpy_sync(d_mtp_dsa_k_ptrs)')!
	nc_check(cuda.memcpy_sync(dst_vc, voidptr(&vc), ptr_bytes,
		cuda.cuda_memcpy_host_to_device), 'memcpy_sync(d_mtp_dsa_v_ptrs)')!
	nc_check(cuda.memcpy_sync(dst_ikc, voidptr(&ikc), ptr_bytes,
		cuda.cuda_memcpy_host_to_device), 'memcpy_sync(d_mtp_dsa_idx_k_ptrs)')!
	if sid < m.nc.dsa.mtp_dsa_k_scale.len && m.nc.dsa.mtp_dsa_k_scale[sid] != unsafe { nil } {
		ks := m.nc.dsa.mtp_dsa_k_scale[sid]
		vs := m.nc.dsa.mtp_dsa_v_scale[sid]
		iks := m.nc.dsa.mtp_dsa_idx_k_scale[sid]
		dst_ks := unsafe { voidptr(u64(m.nc.dsa.d_mtp_dsa_k_scale_ptrs) + slot_byte_off) }
		dst_vs := unsafe { voidptr(u64(m.nc.dsa.d_mtp_dsa_v_scale_ptrs) + slot_byte_off) }
		dst_iks := unsafe { voidptr(u64(m.nc.dsa.d_mtp_dsa_idx_k_scale_ptrs) + slot_byte_off) }
		nc_check(cuda.memcpy_sync(dst_ks, voidptr(&ks), ptr_bytes,
			cuda.cuda_memcpy_host_to_device), 'memcpy_sync(d_mtp_dsa_k_scale_ptrs)')!
		nc_check(cuda.memcpy_sync(dst_vs, voidptr(&vs), ptr_bytes,
			cuda.cuda_memcpy_host_to_device), 'memcpy_sync(d_mtp_dsa_v_scale_ptrs)')!
		nc_check(cuda.memcpy_sync(dst_iks, voidptr(&iks), ptr_bytes,
			cuda.cuda_memcpy_host_to_device), 'memcpy_sync(d_mtp_dsa_idx_k_scale_ptrs)')!
	}
}

fn (mut m NemoChonkEngine) free_nc_mtp_graph_buffers() {
	m.nc.graphs.mtp_graph.destroy()
	m.nc.graphs.mtp_graph_captured.clear()
	if cuda.is_cuda_enabled() {
		nc_free_ptr_table_ref(&m.nc.dsa.d_mtp_dsa_k_ptrs)
		nc_free_ptr_table_ref(&m.nc.dsa.d_mtp_dsa_v_ptrs)
		nc_free_ptr_table_ref(&m.nc.dsa.d_mtp_dsa_idx_k_ptrs)
		nc_free_ptr_table_ref(&m.nc.dsa.d_mtp_dsa_k_scale_ptrs)
		nc_free_ptr_table_ref(&m.nc.dsa.d_mtp_dsa_v_scale_ptrs)
		nc_free_ptr_table_ref(&m.nc.dsa.d_mtp_dsa_idx_k_scale_ptrs)
		if m.nc.io.d_mtp_out_ids != unsafe { nil } {
			cuda.free_device(voidptr(m.nc.io.d_mtp_out_ids))
			m.nc.io.d_mtp_out_ids = unsafe { nil }
		}
		if m.nc.io.h_pinned_mtp_meta != unsafe { nil } {
			cuda.free_host_pinned(voidptr(m.nc.io.h_pinned_mtp_meta))
			m.nc.io.h_pinned_mtp_meta = unsafe { nil }
		}
		if m.nc.io.h_pinned_mtp_out != unsafe { nil } {
			cuda.free_host_pinned(voidptr(m.nc.io.h_pinned_mtp_out))
			m.nc.io.h_pinned_mtp_out = unsafe { nil }
		}
		if m.nc.feat.d_mtp_sl_vals != unsafe { nil } {
			cuda.free_device(voidptr(m.nc.feat.d_mtp_sl_vals))
			m.nc.feat.d_mtp_sl_vals = unsafe { nil }
		}
		if m.nc.feat.d_mtp_sl_ids != unsafe { nil } {
			cuda.free_device(voidptr(m.nc.feat.d_mtp_sl_ids))
			m.nc.feat.d_mtp_sl_ids = unsafe { nil }
		}
	}
}

fn (m &NemoChonkEngine) can_use_nemochonk_mtp_graph(slot_id int, base_pos int, depth int) bool {
	if !m.nc.weights.mtp.active || !cuda.is_cuda_enabled() || m.nc.telemetry.prof.active {
		return false
	}
	if depth <= 0 || depth > nc_mtp_graph_max_depth {
		return false
	}
	if slot_id < 0 || slot_id >= m.nc.gdp.max_slots || base_pos < 0 {
		return false
	}
	if m.nc.scratch.last_hidden_f16 == unsafe { nil } || m.nc.io.d_slot_ids == unsafe { nil }
		|| m.nc.io.d_positions == unsafe { nil } || m.nc.io.d_token_ids == unsafe { nil } {
		return false
	}
	if m.nc.io.d_mtp_out_ids == unsafe { nil } || m.nc.io.h_pinned_mtp_meta == unsafe { nil }
		|| m.nc.io.h_pinned_mtp_out == unsafe { nil } {
		return false
	}
	if m.nc.dsa.d_mtp_dsa_k_ptrs == unsafe { nil } || slot_id >= m.nc.dsa.mtp_dsa_slot_caps.len
		|| base_pos + depth > m.nc.dsa.mtp_dsa_slot_caps[slot_id] {
		return false
	}
	cfg := m.manifest.cfg
	h := i32(cfg.hidden_size)
	latent_dim := i32(if cfg.moe_expert_latent_dim > 0 { cfg.moe_expert_latent_dim } else { int(h) })
	moe_inter := i32(cfg.moe_intermediate_size)
	lw := m.nc.weights.mtp.layer
	if lw.moe_gate != unsafe { nil } && lw.experts.len > 0 {
		if !((lw.moe_use_gpu_batched && (latent_dim & 127) == 0 && (moe_inter & 127) == 0)
			|| lw.moe_use_gpu_mxfp4) {
			return false
		}
	}
	has_dsa_weights := lw.dsa_wq.w != unsafe { nil } && lw.dsa_wk.w != unsafe { nil }
		&& lw.dsa_wv.w != unsafe { nil } && lw.dsa_wo.w != unsafe { nil }
	if has_dsa_weights && (slot_id >= m.nc.dsa.mtp_dsa_k_cache.len
		|| m.nc.dsa.mtp_dsa_k_cache[slot_id] == unsafe { nil }) {
		return false
	}
	return true
}

fn (mut m NemoChonkEngine) run_nemochonk_mtp_graph_body(depth int, stream cuda.Stream) ! {
	cfg := m.manifest.cfg
	h := i32(cfg.hidden_size)
	vocab := i32(cfg.vocab_size)
	rms_eps := if cfg.rms_norm_eps > 0.0 { cfg.rms_norm_eps } else { f32(1e-5) }
	clamp_scale := if cfg.squared_relu_tanh_clamp_scale > 0.0 {
		cfg.squared_relu_tanh_clamp_scale
	} else {
		f32(25.0)
	}
	mtp := m.nc.weights.mtp
	lw := mtp.layer
	h_bytes := u64(h) * 2
	has_dsa := lw.dsa_wq.w != unsafe { nil } && lw.dsa_wk.w != unsafe { nil }
		&& lw.dsa_wv.w != unsafe { nil } && lw.dsa_wo.w != unsafe { nil }
	q_heads := i32(if cfg.num_attention_heads > 0 { cfg.num_attention_heads } else { 32 })
	kv_heads := i32(if cfg.num_key_value_heads > 0 { cfg.num_key_value_heads } else { 1 })
	hd := i32(if cfg.head_dim > 0 { cfg.head_dim } else { 256 })
	dsa_nh := i32(if cfg.dsa_n_heads > 0 { cfg.dsa_n_heads } else { 16 })
	dsa_hd := i32(if cfg.dsa_head_dim > 0 { cfg.dsa_head_dim } else { 128 })
	dsa_topk := i32(if cfg.dsa_topk > 0 { cfg.dsa_topk } else { 2048 })
	dsa_eps := if cfg.dsa_norm_eps > 0.0 { cfg.dsa_norm_eps } else { rms_eps }
	dsa_q_dim := q_heads * hd
	dsa_kv_dim := kv_heads * hd
	sm_scale := f32(1.0 / math.sqrt(f64(hd)))

	for step := 0; step < depth; step++ {
		// Captured graph cannot host-branch on out_tok_ptr == -1 between steps;
		// embed_lookup_f16 / nc_embed_lookup_int8_w32_f16 zero-fill tok < 0 (no OOB),
		// and propose_nemochonk_mtp_draft_graphed validates every token >= 0 before
		// committing mtp_dsa_kv_lens or clearing pending_mtp_valid.
		tok_in_ptr := if step == 0 {
			m.nc.io.d_token_ids
		} else {
			unsafe { &i32(u64(m.nc.io.d_mtp_out_ids) + u64(step - 1) * 4) }
		}
		pos_ptr := unsafe { &i32(u64(m.nc.io.d_positions) + u64(step) * 4) }
		out_tok_ptr := unsafe { &i32(u64(m.nc.io.d_mtp_out_ids) + u64(step) * 4) }
		cur_hidden := if step == 0 { m.nc.scratch.last_hidden_f16 } else { m.nc.scratch.mtp_proj_buf }

		if m.nc.weights.tok_embeddings_lin.sc != unsafe { nil } && !m.nc.weights.tok_embeddings_lin.is_exl3 {
			nc_check(cuda.nc_embed_lookup_int8_w32_f16(tok_in_ptr, m.nc.weights.tok_embeddings_lin.w,
				m.nc.weights.tok_embeddings_lin.sc, m.nc.scratch.mtp_e_buf, 1, h, vocab, stream),
				'nc_embed_lookup_int8_w32_f16(mtp_graph)')!
		} else {
			nc_check(cuda.embed_lookup_f16(tok_in_ptr, m.nc.weights.tok_embeddings, m.nc.scratch.mtp_e_buf, 1, h,
				vocab, stream), 'embed_lookup_f16(mtp_graph)')!
		}
		if mtp.mtp_norm_e != unsafe { nil } {
			nc_check(cuda.rmsnorm_f16(m.nc.scratch.mtp_e_buf, mtp.mtp_norm_e, unsafe { nil }, m.nc.scratch.mtp_e_buf,
				1, h, rms_eps, 0, 0, stream), 'rmsnorm_f16(mtp_graph_norm_e)')!
		}
		if mtp.mtp_norm_h != unsafe { nil } {
			nc_check(cuda.rmsnorm_f16(cur_hidden, mtp.mtp_norm_h, unsafe { nil }, m.nc.scratch.mtp_h_buf, 1,
				h, rms_eps, 0, 0, stream), 'rmsnorm_f16(mtp_graph_norm_h)')!
		} else {
			nc_check(cuda.memcpy_async(m.nc.scratch.mtp_h_buf, cur_hidden, h_bytes,
				cuda.cuda_memcpy_device_to_device, stream), 'memcpy_async(mtp_graph_h)')!
		}
		nc_check(cuda.memcpy_async(m.nc.scratch.mtp_cat_buf, m.nc.scratch.mtp_e_buf, h_bytes,
			cuda.cuda_memcpy_device_to_device, stream), 'memcpy_async(mtp_graph_cat_e)')!
		cat_h_dst := unsafe { voidptr(u64(m.nc.scratch.mtp_cat_buf) + h_bytes) }
		nc_check(cuda.memcpy_async(cat_h_dst, m.nc.scratch.mtp_h_buf, h_bytes,
			cuda.cuda_memcpy_device_to_device, stream), 'memcpy_async(mtp_graph_cat_h)')!
		nc_check(nc_mtp_linear_proj(&mtp, m.nc.scratch.mtp_cat_buf, &mtp.mtp_linear, m.nc.scratch.mtp_proj_buf,
			m.nc.scratch.exl3_work_x, 1, h * 2, h, stream), 'nc_mtp_linear_proj(mtp_graph_linear)')!

		mut has_shortcut_norm := false
		if has_dsa {
			mut attn_in := m.nc.scratch.mtp_proj_buf
			if lw.attention_norm != unsafe { nil } {
				nc_check(cuda.rmsnorm_f16(m.nc.scratch.mtp_proj_buf, lw.attention_norm, unsafe { nil },
					m.nc.scratch.norm_buf, 1, h, rms_eps, 0, 0, stream), 'rmsnorm_f16(mtp_graph_attn_norm)')!
				attn_in = m.nc.scratch.norm_buf
			}
			mut idx_wk_fused := false
			if (h & 127) == 0 && nc_is_gemv_4b6b(&lw.dsa_wq, h, dsa_q_dim)
				&& nc_is_gemv_4b6b(&lw.dsa_wk, h, dsa_kv_dim)
				&& nc_is_gemv_4b6b(&lw.dsa_wv, h, dsa_kv_dim) {
				if lw.dsa_idx_wq_b.w != unsafe { nil } && lw.dsa_idx_wk.w != unsafe { nil }
					&& nc_is_gemv_4b6b(&lw.dsa_idx_wk, h, dsa_hd) {
					projs := [nc_make_gemv_proj(&lw.dsa_wq, m.nc.scratch.q_buf, dsa_q_dim),
						nc_make_gemv_proj(&lw.dsa_wk, m.nc.scratch.k_buf, dsa_kv_dim),
						nc_make_gemv_proj(&lw.dsa_wv, m.nc.scratch.v_buf, dsa_kv_dim),
						nc_make_gemv_proj(&lw.dsa_idx_wk, m.nc.scratch.idx_k_buf, dsa_hd)]
					nc_check(cuda.nc_gemv_4b6b_fused_f16(attn_in, &projs[0], 4, 1, h, 0, stream),
						'nc_gemv_4b6b_fused_f16(mtp_graph_dsa_qkv_idxk)')!
					idx_wk_fused = true
				} else {
					projs := [nc_make_gemv_proj(&lw.dsa_wq, m.nc.scratch.q_buf, dsa_q_dim),
						nc_make_gemv_proj(&lw.dsa_wk, m.nc.scratch.k_buf, dsa_kv_dim),
						nc_make_gemv_proj(&lw.dsa_wv, m.nc.scratch.v_buf, dsa_kv_dim)]
					nc_check(cuda.nc_gemv_4b6b_fused_f16(attn_in, &projs[0], 3, 1, h, 0, stream),
						'nc_gemv_4b6b_fused_f16(mtp_graph_dsa_qkv)')!
				}
			} else {
				nc_check(nc_mtp_linear_proj(&mtp, attn_in, &lw.dsa_wq, m.nc.scratch.q_buf, m.nc.scratch.exl3_work_x, 1, h,
					dsa_q_dim, stream), 'nc_mtp_linear_proj(mtp_graph_dsa_wq)')!
				nc_check(nc_mtp_linear_proj(&mtp, attn_in, &lw.dsa_wk, m.nc.scratch.k_buf, m.nc.scratch.exl3_work_x, 1, h,
					dsa_kv_dim, stream), 'nc_mtp_linear_proj(mtp_graph_dsa_wk)')!
				nc_check(nc_mtp_linear_proj(&mtp, attn_in, &lw.dsa_wv, m.nc.scratch.v_buf, m.nc.scratch.exl3_work_x, 1, h,
					dsa_kv_dim, stream), 'nc_mtp_linear_proj(mtp_graph_dsa_wv)')!
			}

			if lw.dsa_idx_wq_b.w != unsafe { nil } && lw.dsa_idx_wk.w != unsafe { nil } {
				mut q_in_ptr := attn_in
				if lw.dsa_idx_q_input_norm != unsafe { nil } {
					if lw.dsa_idx_q_input_norm_b != unsafe { nil } {
						nc_check(cuda.nc_layernorm_bias_f16(attn_in, lw.dsa_idx_q_input_norm,
							lw.dsa_idx_q_input_norm_b, m.nc.scratch.ffn_h_buf, 1, h, dsa_eps, stream),
							'nc_layernorm_bias_f16(mtp_graph_idx_q_norm)')!
					} else {
						nc_check(cuda.rmsnorm_f16(attn_in, lw.dsa_idx_q_input_norm, unsafe { nil },
							m.nc.scratch.ffn_h_buf, 1, h, dsa_eps, 0, 0, stream),
							'rmsnorm_f16(mtp_graph_idx_q_norm)')!
					}
					q_in_ptr = m.nc.scratch.ffn_h_buf
				}
				nc_check(nc_mtp_linear_proj(&mtp, q_in_ptr, &lw.dsa_idx_wq_b, m.nc.scratch.idx_q_buf, m.nc.scratch.exl3_work_x,
					1, h, dsa_nh * dsa_hd, stream), 'nc_mtp_linear_proj(mtp_graph_idx_wq_b)')!
				if !idx_wk_fused && !lw.dsa_idx_wk.is_exl3 && lw.dsa_idx_wk.sc == unsafe { nil }
					&& !lw.dsa_idx_weights_proj.is_exl3
					&& lw.dsa_idx_weights_proj.sc == unsafe { nil } {
					nc_check(cuda.nc_gemv_dense_pair_f16(attn_in, lw.dsa_idx_wk.w, m.nc.scratch.idx_k_buf,
						dsa_hd, lw.dsa_idx_weights_proj.w, m.nc.scratch.idx_w_buf, dsa_nh, 1, h, stream),
						'nc_gemv_dense_pair_f16(mtp_graph_idx_wk_wproj)')!
					if lw.dsa_idx_k_norm_w != unsafe { nil } {
						nc_check(cuda.nc_layernorm_bias_f16(m.nc.scratch.idx_k_buf, lw.dsa_idx_k_norm_w,
							lw.dsa_idx_k_norm_b, m.nc.scratch.idx_k_buf, 1, dsa_hd, dsa_eps, stream),
							'nc_layernorm_bias_f16(mtp_graph_idx_k_norm)')!
					}
				} else {
					if !idx_wk_fused {
						nc_check(nc_mtp_linear_proj(&mtp, attn_in, &lw.dsa_idx_wk, m.nc.scratch.idx_k_buf,
							m.nc.scratch.exl3_work_x, 1, h, dsa_hd, stream), 'nc_mtp_linear_proj(mtp_graph_idx_wk)')!
					}
					if lw.dsa_idx_k_norm_w != unsafe { nil } {
						nc_check(cuda.nc_layernorm_bias_f16(m.nc.scratch.idx_k_buf, lw.dsa_idx_k_norm_w,
							lw.dsa_idx_k_norm_b, m.nc.scratch.idx_k_buf, 1, dsa_hd, dsa_eps, stream),
							'nc_layernorm_bias_f16(mtp_graph_idx_k_norm)')!
					}
					nc_check(nc_mtp_linear_proj(&mtp, attn_in, &lw.dsa_idx_weights_proj, m.nc.scratch.idx_w_buf,
						m.nc.scratch.exl3_work_x, 1, h, dsa_nh, stream),
						'nc_mtp_linear_proj(mtp_graph_idx_wproj)')!
				}
				if m.nc.dsa.dsa_use_fp8 {
					nc_check(cuda.nc_dsa_kv_append_batched_dpos_fp8(m.nc.scratch.k_buf, m.nc.scratch.v_buf,
						m.nc.scratch.idx_k_buf, m.nc.dsa.d_mtp_dsa_k_ptrs, m.nc.dsa.d_mtp_dsa_k_scale_ptrs,
						m.nc.dsa.d_mtp_dsa_v_ptrs, m.nc.dsa.d_mtp_dsa_v_scale_ptrs,
						m.nc.dsa.d_mtp_dsa_idx_k_ptrs, m.nc.dsa.d_mtp_dsa_idx_k_scale_ptrs,
						m.nc.io.d_slot_ids, pos_ptr, 1, kv_heads, hd, dsa_hd, i32(m.nc.dsa.dsa_kv_cap),
						stream), 'nc_dsa_kv_append_batched_dpos_fp8(mtp_graph)')!
					nc_check(cuda.nc_dsa_indexer_topk_batched_dpos_fp8(m.nc.scratch.idx_q_buf,
						m.nc.dsa.d_mtp_dsa_idx_k_ptrs, m.nc.dsa.d_mtp_dsa_idx_k_scale_ptrs,
						m.nc.scratch.idx_w_buf, m.nc.scratch.idx_topk_buf, m.nc.io.d_slot_ids, pos_ptr, 1, dsa_nh,
						dsa_hd, dsa_topk, stream), 'nc_dsa_indexer_topk_batched_dpos_fp8(mtp_graph)')!
				} else {
					nc_check(cuda.nc_dsa_kv_append_batched_dpos_f16(m.nc.scratch.k_buf, m.nc.scratch.v_buf,
						m.nc.scratch.idx_k_buf, m.nc.dsa.d_mtp_dsa_k_ptrs, m.nc.dsa.d_mtp_dsa_v_ptrs,
						m.nc.dsa.d_mtp_dsa_idx_k_ptrs, m.nc.io.d_slot_ids, pos_ptr, 1, dsa_kv_dim,
						dsa_hd, i32(m.nc.dsa.dsa_kv_cap), stream),
						'nc_dsa_kv_append_batched_dpos_f16(mtp_graph)')!
					nc_check(cuda.nc_dsa_indexer_topk_batched_dpos_f16(m.nc.scratch.idx_q_buf,
						m.nc.dsa.d_mtp_dsa_idx_k_ptrs, m.nc.scratch.idx_w_buf, m.nc.scratch.idx_topk_buf,
						m.nc.io.d_slot_ids, pos_ptr, 1, dsa_nh, dsa_hd, dsa_topk, stream),
						'nc_dsa_indexer_topk_batched_dpos_f16(mtp_graph)')!
				}
			} else if m.nc.dsa.dsa_use_fp8 {
				nc_check(cuda.nc_dsa_kv_append_batched_dpos_fp8(m.nc.scratch.k_buf, m.nc.scratch.v_buf,
					unsafe { nil }, m.nc.dsa.d_mtp_dsa_k_ptrs, m.nc.dsa.d_mtp_dsa_k_scale_ptrs,
					m.nc.dsa.d_mtp_dsa_v_ptrs, m.nc.dsa.d_mtp_dsa_v_scale_ptrs, unsafe { nil },
					unsafe { nil }, m.nc.io.d_slot_ids, pos_ptr, 1, kv_heads, hd, 0,
					i32(m.nc.dsa.dsa_kv_cap), stream), 'nc_dsa_kv_append_batched_dpos_fp8(mtp_graph)')!
			} else {
				nc_check(cuda.nc_dsa_kv_append_batched_dpos_f16(m.nc.scratch.k_buf, m.nc.scratch.v_buf,
					unsafe { nil }, m.nc.dsa.d_mtp_dsa_k_ptrs, m.nc.dsa.d_mtp_dsa_v_ptrs, unsafe { nil },
					m.nc.io.d_slot_ids, pos_ptr, 1, dsa_kv_dim, 0, i32(m.nc.dsa.dsa_kv_cap), stream),
					'nc_dsa_kv_append_batched_dpos_f16(mtp_graph)')!
			}

			if m.nc.dsa.dsa_use_fp8 {
				nc_check(cuda.nc_dsa_sparse_attn_batched_dpos_fp8(m.nc.scratch.q_buf,
					m.nc.dsa.d_mtp_dsa_k_ptrs, m.nc.dsa.d_mtp_dsa_k_scale_ptrs, m.nc.dsa.d_mtp_dsa_v_ptrs,
					m.nc.dsa.d_mtp_dsa_v_scale_ptrs, m.nc.scratch.idx_topk_buf, m.nc.scratch.attn_out_buf,
					m.nc.io.d_slot_ids, pos_ptr, 1, q_heads, kv_heads, hd, dsa_topk, sm_scale, stream),
					'nc_dsa_sparse_attn_batched_dpos_fp8(mtp_graph)')!
			} else {
				nc_check(cuda.nc_dsa_sparse_attn_batched_dpos_f16(m.nc.scratch.q_buf,
					m.nc.dsa.d_mtp_dsa_k_ptrs, m.nc.dsa.d_mtp_dsa_v_ptrs, m.nc.scratch.idx_topk_buf,
					m.nc.scratch.attn_out_buf, m.nc.io.d_slot_ids, pos_ptr, 1, q_heads, kv_heads, hd,
					dsa_topk, sm_scale, stream), 'nc_dsa_sparse_attn_batched_dpos_f16(mtp_graph)')!
			}
			nc_check(nc_mtp_linear_proj(&mtp, m.nc.scratch.attn_out_buf, &lw.dsa_wo, m.nc.scratch.sub_out_buf,
				m.nc.scratch.exl3_work_x, 1, dsa_q_dim, h, stream), 'nc_mtp_linear_proj(mtp_graph_dsa_wo)')!
			if lw.moe_gate != unsafe { nil } && lw.experts.len > 0
				&& lw.shortcut_moe_pre_norm != unsafe { nil } {
				nc_check(cuda.rmsnorm_f16(m.nc.scratch.mtp_proj_buf, lw.shortcut_moe_pre_norm,
					unsafe { nil }, m.nc.scratch.shortcut_norm_buf, 1, h, rms_eps, 0, 0, stream),
					'rmsnorm_f16(mtp_graph_shortcut_pre_norm)')!
				has_shortcut_norm = true
			}
			nc_check(cuda.residual_add_f16(m.nc.scratch.mtp_proj_buf, m.nc.scratch.sub_out_buf, h, stream),
				'residual_add_f16(mtp_graph_dsa)')!
		}

		if lw.moe_gate != unsafe { nil } && lw.experts.len > 0 {
			n_exp := i32(cfg.num_experts)
			top_k := i32(cfg.num_experts_per_tok)
			routed_scale := if cfg.moe_routed_scale > 0.0 { cfg.moe_routed_scale } else { f32(1.0) }
			latent_dim := i32(if cfg.moe_expert_latent_dim > 0 {
				cfg.moe_expert_latent_dim
			} else {
				int(h)
			})
			moe_inter := i32(cfg.moe_intermediate_size)
			shared_inter := i32(if cfg.shared_expert_intermediate_size > 0 {
				cfg.shared_expert_intermediate_size
			} else {
				cfg.moe_intermediate_size
			})
			mut ffn_in := m.nc.scratch.mtp_proj_buf
			if lw.ffn_norm != unsafe { nil } {
				nc_check(cuda.rmsnorm_f16(m.nc.scratch.mtp_proj_buf, lw.ffn_norm, unsafe { nil },
					m.nc.scratch.norm_buf, 1, h, rms_eps, 0, 0, stream), 'rmsnorm_f16(mtp_graph_ffn_norm)')!
				ffn_in = m.nc.scratch.norm_buf
			}
			if lw.shortcut_moe_pre_norm != unsafe { nil } && !has_shortcut_norm {
				nc_check(cuda.rmsnorm_f16(m.nc.scratch.mtp_proj_buf, lw.shortcut_moe_pre_norm,
					unsafe { nil }, m.nc.scratch.shortcut_norm_buf, 1, h, rms_eps, 0, 0, stream),
					'rmsnorm_f16(mtp_graph_shortcut_pre_norm)')!
				has_shortcut_norm = true
			}
			routed_in := if has_shortcut_norm { m.nc.scratch.shortcut_norm_buf } else { ffn_in }
			nc_check(cuda.nc_router_norm_sigmoid_topk_f32(routed_in, lw.moe_gate,
				lw.moe_router_biases, m.nc.scratch.moe_ids_buf, m.nc.scratch.moe_weights_buf, 1, h, n_exp, top_k,
				routed_scale, stream), 'nc_router_norm_sigmoid_topk_f32(mtp_graph)')!
			can_overlap_mtp_moe := routed_in == ffn_in && lw.moe_use_gpu_mxfp4
				&& m.streams.aux != unsafe { nil } && m.streams.aux_fork_ev != unsafe { nil }
				&& m.streams.aux_join_ev != unsafe { nil }
				&& nc_is_gemv_4b6b(&lw.routed_expert_down_proj, h, latent_dim)
				&& nc_is_gemv_4b6b(&lw.shared_w1, h, shared_inter)
				&& nc_is_gemv_4b6b(&lw.shared_w2, shared_inter, h)
				&& nc_is_gemv_4b6b(&lw.routed_expert_up_proj, latent_dim, h)
			if can_overlap_mtp_moe {
				projs := [
					nc_make_gemv_proj(&lw.routed_expert_down_proj, m.nc.scratch.moe_latent_buf, latent_dim),
					nc_make_gemv_proj(&lw.shared_w1, m.nc.scratch.ffn_h_buf, shared_inter),
				]
				nc_check(cuda.nc_gemv_4b6b_fused_f16(ffn_in, &projs[0], 2, 1, h, 0, stream),
					'nc_gemv_4b6b_fused_f16(mtp_graph_down_shared_w1)')!
				m.streams.fork_aux()
				mut aux_err := ''
				m.run_nc_moe_aux_branch(&lw, 1, top_k, n_exp, latent_dim, moe_inter, h, clamp_scale,
					rms_eps, m.streams.aux) or { aux_err = err.msg() }
				mut main_rc := cuda.nc_clamped_squared_relu_f16(m.nc.scratch.ffn_h_buf, m.nc.scratch.ffn_act_buf,
					i64(shared_inter), clamp_scale, stream)
				mut main_err := if main_rc != 0 {
					'nc_clamped_squared_relu_f16(mtp_graph_shared) rc=${main_rc}'
				} else {
					''
				}
				if main_rc == 0 {
					main_rc = cuda.nc_gemv_4b6b_f16(m.nc.scratch.ffn_act_buf, lw.shared_w2.w,
						lw.shared_w2.suh, lw.shared_w2.svh, m.nc.scratch.moe_exp_out_buf, 1, shared_inter,
						h, i32(lw.shared_w2.bpw), 0, stream)
					if main_rc != 0 {
						main_err = 'nc_gemv_4b6b_f16(mtp_graph_shared_w2) rc=${main_rc}'
					}
				}
				m.streams.join_aux()
				if aux_err != '' {
					return error(aux_err)
				}
				if main_err != '' {
					return error(main_err)
				}
				nc_check(cuda.residual_add_f16(m.nc.scratch.sub_out_buf, m.nc.scratch.moe_exp_out_buf, h, stream),
					'residual_add_f16(mtp_graph_shared)')!
			} else {
				mut latent_in := voidptr(routed_in)
				if lw.routed_expert_down_proj.w != unsafe { nil } {
					nc_check(nc_mtp_linear_proj(&mtp, routed_in, &lw.routed_expert_down_proj,
						m.nc.scratch.moe_latent_buf, m.nc.scratch.exl3_work_x, 1, h, latent_dim, stream),
						'nc_mtp_linear_proj(mtp_graph_down_proj)')!
					latent_in = m.nc.scratch.moe_latent_buf
				}
				if lw.moe_use_gpu_mxfp4 {
					nc_check(cuda.nc_moe_mxfp4_w1_act_f16(latent_in, m.nc.scratch.moe_ids_buf,
						lw.d_w1_trellis, lw.d_w1_sc, m.nc.scratch.moe_batched_h_buf, 1, top_k, n_exp,
						latent_dim, moe_inter, clamp_scale, stream),
						'nc_moe_mxfp4_w1_act_f16(mtp_graph)')!
					nc_check(cuda.nc_moe_mxfp4_w2_accum_f16(m.nc.scratch.moe_batched_h_buf,
						m.nc.scratch.moe_ids_buf, m.nc.scratch.moe_weights_buf, lw.d_w2_trellis, lw.d_w2_sc,
						m.nc.scratch.moe_sum_buf, 1, top_k, n_exp, moe_inter, latent_dim, stream),
						'nc_moe_mxfp4_w2_accum_f16(mtp_graph)')!
				} else {
					nc_check(cuda.nc_moe_mul24_w1_act_f16(latent_in, m.nc.scratch.moe_ids_buf,
						lw.d_w1_trellis, lw.d_w1_suh, lw.d_w1_svh, m.nc.scratch.moe_batched_h_buf, 1,
						top_k, n_exp, latent_dim, moe_inter, clamp_scale, stream),
						'nc_moe_mul24_w1_act_f16(mtp_graph)')!
					nc_check(cuda.nc_moe_mul24_w2_accum_f16(m.nc.scratch.moe_batched_h_buf,
						m.nc.scratch.moe_ids_buf, m.nc.scratch.moe_weights_buf, lw.d_w2_trellis, lw.d_w2_suh,
						lw.d_w2_svh, m.nc.scratch.moe_sum_buf, 1, top_k, n_exp, moe_inter, latent_dim,
						stream), 'nc_moe_mul24_w2_accum_f16(mtp_graph)')!
				}
				mut up_in := m.nc.scratch.moe_sum_buf
				if lw.routed_expert_norm != unsafe { nil } {
					nc_check(cuda.rmsnorm_f16(m.nc.scratch.moe_sum_buf, lw.routed_expert_norm,
						unsafe { nil }, m.nc.scratch.moe_norm_buf, 1, latent_dim, rms_eps, 0, 0, stream),
						'rmsnorm_f16(mtp_graph_routed_norm)')!
					up_in = m.nc.scratch.moe_norm_buf
				}
				if lw.routed_expert_up_proj.w != unsafe { nil } {
					nc_check(nc_mtp_linear_proj(&mtp, up_in, &lw.routed_expert_up_proj, m.nc.scratch.sub_out_buf,
						m.nc.scratch.exl3_work_x, 1, latent_dim, h, stream),
						'nc_mtp_linear_proj(mtp_graph_up_proj)')!
				} else {
					nc_check(cuda.memcpy_async(m.nc.scratch.sub_out_buf, up_in, h_bytes,
						cuda.cuda_memcpy_device_to_device, stream), 'memcpy_async(mtp_graph_sub_out)')!
				}
				if lw.shared_w1.w != unsafe { nil } && lw.shared_w2.w != unsafe { nil } {
					nc_check(nc_mtp_linear_proj(&mtp, ffn_in, &lw.shared_w1, m.nc.scratch.ffn_h_buf, m.nc.scratch.exl3_work_x,
						1, h, shared_inter, stream), 'nc_mtp_linear_proj(mtp_graph_shared_w1)')!
					nc_check(cuda.nc_clamped_squared_relu_f16(m.nc.scratch.ffn_h_buf, m.nc.scratch.ffn_act_buf,
						i64(shared_inter), clamp_scale, stream),
						'nc_clamped_squared_relu_f16(mtp_graph_shared)')!
					nc_check(nc_mtp_linear_proj(&mtp, m.nc.scratch.ffn_act_buf, &lw.shared_w2, m.nc.scratch.moe_exp_out_buf,
						m.nc.scratch.exl3_work_x, 1, shared_inter, h, stream),
						'nc_mtp_linear_proj(mtp_graph_shared_w2)')!
					nc_check(cuda.residual_add_f16(m.nc.scratch.sub_out_buf, m.nc.scratch.moe_exp_out_buf, h,
						stream), 'residual_add_f16(mtp_graph_shared)')!
				}
			}
			nc_check(cuda.residual_add_f16(m.nc.scratch.mtp_proj_buf, m.nc.scratch.sub_out_buf, h, stream),
				'residual_add_f16(mtp_graph_moe)')!
		} else if lw.dense_w1.w != unsafe { nil } && lw.dense_w2.w != unsafe { nil } {
			inter := i32(cfg.intermediate_size)
			mut ffn_in := m.nc.scratch.mtp_proj_buf
			if lw.ffn_norm != unsafe { nil } {
				nc_check(cuda.rmsnorm_f16(m.nc.scratch.mtp_proj_buf, lw.ffn_norm, unsafe { nil },
					m.nc.scratch.norm_buf, 1, h, rms_eps, 0, 0, stream), 'rmsnorm_f16(mtp_graph_ffn_norm)')!
				ffn_in = m.nc.scratch.norm_buf
			}
			nc_check(nc_mtp_linear_proj(&mtp, ffn_in, &lw.dense_w1, m.nc.scratch.ffn_h_buf, m.nc.scratch.exl3_work_x, 1, h,
				inter, stream), 'nc_mtp_linear_proj(mtp_graph_dense_w1)')!
			nc_check(cuda.nc_clamped_squared_relu_f16(m.nc.scratch.ffn_h_buf, m.nc.scratch.ffn_act_buf,
				i64(inter), clamp_scale, stream), 'nc_clamped_squared_relu_f16(mtp_graph)')!
			nc_check(nc_mtp_linear_proj(&mtp, m.nc.scratch.ffn_act_buf, &lw.dense_w2, m.nc.scratch.sub_out_buf,
				m.nc.scratch.exl3_work_x, 1, inter, h, stream), 'nc_mtp_linear_proj(mtp_graph_dense_w2)')!
			nc_check(cuda.residual_add_f16(m.nc.scratch.mtp_proj_buf, m.nc.scratch.sub_out_buf, h, stream),
				'residual_add_f16(mtp_graph_dense)')!
		}

		mut out_h := m.nc.scratch.mtp_proj_buf
		if mtp.mtp_norm != unsafe { nil } {
			nc_check(cuda.rmsnorm_f16(m.nc.scratch.mtp_proj_buf, mtp.mtp_norm, unsafe { nil },
				m.nc.scratch.mtp_h_buf, 1, h, rms_eps, 0, 0, stream), 'rmsnorm_f16(mtp_graph_norm)')!
			out_h = m.nc.scratch.mtp_h_buf
		}
		if m.nc_can_use_mtp_subvocab(h) {
			sv := m.nc.feat.mtp_subvocab
			nc_check(cuda.nc_mtp_subvocab_int8_argmax_f16(out_h, unsafe { &i8(sv.d_w_i8) },
				sv.d_scales, sv.d_tok_ids, i32(sv.active_cap), h, out_tok_ptr,
				sv.d_sl_vals, sv.d_sl_ids, stream), 'nc_mtp_subvocab_int8_argmax_f16(mtp_graph)')!
		} else {
			use_sl, sl_blocks := m.nc_can_use_mtp_shortlist(h, vocab)
			if use_sl {
				nc_check(cuda.nc_mtp_shortlist_argmax_6b_f16(out_h, m.nc.weights.output_lin.w,
					m.nc.weights.output_lin.suh, m.nc.weights.output_lin.svh, m.nc.feat.d_mtp_shortlist_blocks, sl_blocks, h,
					vocab, out_tok_ptr, m.nc.feat.d_mtp_sl_vals, m.nc.feat.d_mtp_sl_ids, stream),
					'nc_mtp_shortlist_argmax_6b_f16(mtp_graph)')!
			} else {
				nc_check(nc_lmhead_proj(out_h, &m.nc.weights.output_lin, m.nc.scratch.logits_f16_buf, m.nc.scratch.exl3_work_x,
					1, h, vocab, stream), 'nc_lmhead_proj(mtp_graph_output)')!
				nc_check(cuda.argmax_f16_rows(m.nc.scratch.logits_f16_buf, out_tok_ptr, 1, vocab, stream),
					'argmax_f16_rows(mtp_graph)')!
			}
		}
	}
}

fn (mut m NemoChonkEngine) propose_nemochonk_mtp_draft_graphed(next_tok u32, depth int, slot_id int, base_pos int) ![]u32 {
	stream := m.streams.compute
	cfg := m.manifest.cfg
	h := i32(cfg.hidden_size)
	latent_dim := i32(if cfg.moe_expert_latent_dim > 0 { cfg.moe_expert_latent_dim } else { int(h) })
	has_mxfp4 := m.nc.weights.mtp.layer.moe_use_gpu_mxfp4
	unsafe {
		m.nc.io.h_pinned_mtp_meta[0] = i32(next_tok)
		m.nc.io.h_pinned_mtp_meta[1] = i32(slot_id)
		for s := 0; s < depth; s++ {
			m.nc.io.h_pinned_mtp_meta[2 + s] = i32(base_pos + s)
		}
	}
	sid_src := unsafe { voidptr(u64(m.nc.io.h_pinned_mtp_meta) + 4) }
	pos_src := unsafe { voidptr(u64(m.nc.io.h_pinned_mtp_meta) + 8) }
	nc_check(cuda.memcpy_async(voidptr(m.nc.io.d_token_ids), voidptr(m.nc.io.h_pinned_mtp_meta), 4,
		cuda.cuda_memcpy_host_to_device, stream), 'memcpy_async(mtp_graph_tok0)')!
	nc_check(cuda.memcpy_async(voidptr(m.nc.io.d_slot_ids), sid_src, 4,
		cuda.cuda_memcpy_host_to_device, stream), 'memcpy_async(mtp_graph_sid)')!
	nc_check(cuda.memcpy_async(voidptr(m.nc.io.d_positions), pos_src, u64(depth) * 4,
		cuda.cuda_memcpy_host_to_device, stream), 'memcpy_async(mtp_graph_pos)')!

	if m.nc.graphs.mtp_graph.buckets.len == 0 {
		m.nc.graphs.mtp_graph = cuda.new_graph_bucket_runner([1, 2, 3, 4, 5, 6, 7, 8], 1)
	}
	vocab := i32(cfg.vocab_size)
	use_sv := m.nc_can_use_mtp_subvocab(h)
	use_sl, _ := if use_sv { false, i32(0) } else { m.nc_can_use_mtp_shortlist(h, vocab) }
	key := cuda.GraphBucketKey{
		bucket_rows:  depth
		dsa_use_fp8:  m.nc.dsa.dsa_use_fp8
		mtp_subvocab: use_sv
		shortlist:    use_sl
		fp8_active:   m.nc.weights.mtp.fp8_active
		slot_id:      slot_id
	}
	mut entry := m.nc.graphs.mtp_graph.get_or_alloc(key)!
	if !entry.captured {
		m.prewarm_nc_graph_scratch(8, has_mxfp4, latent_dim, stream)!
		// begin_capture acquires m.nc.graphs.mtp_graph.capture_mu; end_capture_and_instantiate / abort_capture release it.
		m.nc.graphs.mtp_graph.begin_capture(key, stream)!
		m.run_nemochonk_mtp_graph_body(depth, stream) or {
			m.nc.graphs.mtp_graph.abort_capture(stream)
			return err
		}
		m.nc.graphs.mtp_graph.end_capture_and_instantiate(key, stream)!
		m.nc.graphs.mtp_graph_captured[depth] = true
		entry = m.nc.graphs.mtp_graph.get_or_alloc(key)!
	}
	_ := m.nc.graphs.mtp_graph.launch_entry(mut entry, key, depth, 0, &m.streams)!
	out_bytes := u64(depth) * 4
	nc_check(cuda.memcpy_async(voidptr(m.nc.io.h_pinned_mtp_out), voidptr(m.nc.io.d_mtp_out_ids),
		out_bytes, cuda.cuda_memcpy_device_to_host, stream), 'memcpy_async(mtp_graph_out)')!
	nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(mtp_graph)')!
	mut out := []u32{cap: depth}
	for s := 0; s < depth; s++ {
		t := unsafe { m.nc.io.h_pinned_mtp_out[s] }
		if t < 0 {
			// Reject entire draft without committing mtp_dsa_kv_lens or clearing pending_mtp_valid.
			return error('propose_nemochonk_mtp_draft_graphed: argmax returned invalid sentinel token ${t} (all-NaN logits at step=${s} slot=${slot_id} base_pos=${base_pos})')
		}
		out << u32(t)
	}
	// Only step 0 advances mtp_dsa_kv_lens and clears pending_mtp_valid; commit after validation.
	if slot_id < m.nc.dsa.mtp_dsa_kv_lens.len {
		m.nc.dsa.mtp_dsa_kv_lens[slot_id] = base_pos + 1
	}
	if slot_id < m.nc.slots.pending_mtp_valid.len {
		m.nc.slots.pending_mtp_valid[slot_id] = false
	}
	return out
}
