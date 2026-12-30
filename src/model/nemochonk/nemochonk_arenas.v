// NemoChonk scratch arena allocation, slot resizing, stage commit, and resource cleanup.
module nemochonk

import cuda
import math

pub fn resolve_nemochonk_max_slots(nc_max_slots int, cfg_max_batch int) int {
	if nc_max_slots > 0 {
		return nc_max_slots
	}
	if cfg_max_batch > 0 {
		return cfg_max_batch
	}
	return 16
}

fn (mut m NemoChonkEngine) ensure_nc_scratch(rows int) ! {
	cfg := m.manifest.cfg
	h := if cfg.hidden_size > 0 { cfg.hidden_size } else { 4096 }
	num_res := if cfg.wide_residual_num_residuals > 0 { cfg.wide_residual_num_residuals } else { 3 }
	q_heads := if cfg.num_attention_heads > 0 { cfg.num_attention_heads } else { 32 }
	kv_heads := if cfg.num_key_value_heads > 0 { cfg.num_key_value_heads } else { 1 }
	hd := if cfg.head_dim > 0 { cfg.head_dim } else { 256 }
	gdp_hv := if cfg.gdp_n_v_heads > 0 { cfg.gdp_n_v_heads } else { 32 }
	gdp_dk := if cfg.gdp_qk_head_dim > 0 { cfg.gdp_qk_head_dim } else { 128 }
	gdp_dv := if cfg.gdp_v_head_dim > 0 { cfg.gdp_v_head_dim } else { 64 }
	n_hh := if cfg.gdp_num_householder > 0 { cfg.gdp_num_householder } else { 3 }
	gdp_k := if cfg.gdp_conv_kernel_size > 0 { cfg.gdp_conv_kernel_size } else { 4 }
	dsa_nh := if cfg.dsa_n_heads > 0 { cfg.dsa_n_heads } else { 16 }
	dsa_hd := if cfg.dsa_head_dim > 0 { cfg.dsa_head_dim } else { 128 }
	dsa_topk := if cfg.dsa_topk > 0 { cfg.dsa_topk } else { 2048 }
	inter := if cfg.intermediate_size > 0 { cfg.intermediate_size } else { 12288 }
	moe_inter := if cfg.moe_intermediate_size > 0 { cfg.moe_intermediate_size } else { 2048 }
	shared_inter := if cfg.shared_expert_intermediate_size > 0 {
		cfg.shared_expert_intermediate_size
	} else {
		moe_inter
	}
	latent_dim := if cfg.moe_expert_latent_dim > 0 { cfg.moe_expert_latent_dim } else { h }
	top_k := if cfg.num_experts_per_tok > 0 { cfg.num_experts_per_tok } else { 8 }
	vocab := if cfg.vocab_size > 0 { cfg.vocab_size } else { 131072 }
	max_inter := math.max(inter, math.max(moe_inter, shared_inter))
	max_q_dim := math.max(q_heads * hd, gdp_hv * gdp_dk)
	max_v_dim := math.max(q_heads * hd, gdp_hv * n_hh * gdp_dv)
	max_k_dim := math.max(kv_heads * hd, gdp_hv * n_hh * gdp_dk)

	// Allocate persistent GDP & DSA caches once.
	mut n_gdp := 0
	mut n_dsa := 0
	for sp in cfg.layer_specs {
		if sp.has_gdp {
			n_gdp++
		}
		if sp.has_dsa {
			n_dsa++
		}
	}
	max_slots := resolve_nemochonk_max_slots(m.nc.gdp.max_slots, m.cfg.max_batch_size)
	m.nc.gdp.max_slots = max_slots
	if m.nc.dsa.dsa_kv_lens.len < max_slots {
		m.nc.dsa.dsa_kv_lens = []int{len: max_slots, init: 0}
	}
	if m.nc.dsa.mtp_dsa_kv_lens.len < max_slots {
		m.nc.dsa.mtp_dsa_kv_lens = []int{len: max_slots, init: 0}
	}
	mut pending_slot_dev := []voidptr{}
	mut scratch_alloc_started := false
	mut scratch_committed := false
	defer {
		if pending_slot_dev.len > 0 {
			mut sync_ok := true
			m.invalidate_nc_graphs_before_free('ensure_nc_scratch_slot_rollback') or {
				sync_ok = false
				eprintln('[nemochonk] WARN: skip slot rollback free after graph sync error: ${err}')
			}
			m.sync_nc_streams_before_free('ensure_nc_scratch_slot_rollback') or {
				sync_ok = false
				eprintln('[nemochonk] WARN: skip slot rollback free after stream sync error: ${err}')
			}
			if sync_ok {
				for p in pending_slot_dev {
					if p != unsafe { nil } {
						cuda.free_device(p)
					}
				}
			}
		}
		if scratch_alloc_started && !scratch_committed {
			mut sync_ok := true
			m.sync_nc_streams_before_free('ensure_nc_scratch_rollback') or {
				sync_ok = false
				eprintln('[nemochonk] WARN: skip scratch rollback free after stream sync error: ${err}')
			}
			if sync_ok {
				m.free_nc_rows_scratch()
			}
		}
	}
	if m.nc.gdp.gdp_ssm_state.len < max_slots {
		conv_q_bytes := u64(gdp_hv) * u64(gdp_dk) * u64(gdp_k) * 2
		conv_k_bytes := u64(gdp_hv) * u64(n_hh) * u64(gdp_dk) * u64(gdp_k) * 2
		conv_v_bytes := u64(gdp_hv) * u64(n_hh) * u64(gdp_dv) * u64(gdp_k) * 2
		ssm_bytes := u64(gdp_hv) * u64(gdp_dk) * u64(gdp_dv) * 4
		for _ in m.nc.gdp.gdp_ssm_state.len .. max_slots {
			mut slot_cq := []voidptr{cap: n_gdp}
			mut slot_ck := []voidptr{cap: n_gdp}
			mut slot_cv := []voidptr{cap: n_gdp}
			mut slot_ss := []&f32{cap: n_gdp}
			mut ssm_slab := unsafe { nil }
			if n_gdp > 0 {
				ssm_slab = cuda.malloc_device(u64(n_gdp) * ssm_bytes)!
				pending_slot_dev << ssm_slab
				nc_check(cuda.memset_async(ssm_slab, 0, u64(n_gdp) * ssm_bytes, m.streams.compute),
					'memset_async(gdp_ssm_slab)')!
			}
			for gidx := 0; gidx < n_gdp; gidx++ {
				cq := cuda.malloc_device(conv_q_bytes)!
				pending_slot_dev << cq
				ck := cuda.malloc_device(conv_k_bytes)!
				pending_slot_dev << ck
				cv := cuda.malloc_device(conv_v_bytes)!
				pending_slot_dev << cv
				nc_check(cuda.memset_async(cq, 0, conv_q_bytes, m.streams.compute), 'memset_async(gdp_conv_q)')!
				nc_check(cuda.memset_async(ck, 0, conv_k_bytes, m.streams.compute), 'memset_async(gdp_conv_k)')!
				nc_check(cuda.memset_async(cv, 0, conv_v_bytes, m.streams.compute), 'memset_async(gdp_conv_v)')!
				slot_cq << cq
				slot_ck << ck
				slot_cv << cv
				slot_ss << unsafe { &f32(voidptr(u64(ssm_slab) + u64(gidx) * ssm_bytes)) }
			}
			if ssm_slab != unsafe { nil } {
				m.nc.weights.owned_dev_ptrs << ssm_slab
			}
			m.nc.gdp.gdp_conv_q << slot_cq
			m.nc.gdp.gdp_conv_k << slot_ck
			m.nc.gdp.gdp_conv_v << slot_cv
			m.nc.gdp.gdp_ssm_state << slot_ss
			pending_slot_dev.clear()
		}
		if n_gdp > 0 && (m.device_arena == unsafe { nil } || !m.device_arena.dry_run) && cuda.is_cuda_enabled()
			&& m.nc.gdp.gdp_ssm_state.len > 0 && m.nc.gdp.gdp_ssm_state[0].len > 0 {
			// Pin slot-0 GDP SSM slab via device-probed L2 persist budget (<= 3/8 live L2).
			rc_l2 := cuda.set_l2_persist_window(voidptr(m.nc.gdp.gdp_ssm_state[0][0]),
				u64(n_gdp) * ssm_bytes, f32(1.0), m.streams.compute)
			if rc_l2 != 0 {
				eprintln('[nemochonk] WARN: set_l2_persist_window rc=${rc_l2}')
			}
		}
	}
	if m.nc.gdp.d_gdp_ssm_ptrs.len < n_gdp && m.nc.gdp.gdp_ssm_state.len >= max_slots {
		m.nc.gdp.d_gdp_conv_q_ptrs = []&voidptr{cap: n_gdp}
		m.nc.gdp.d_gdp_conv_k_ptrs = []&voidptr{cap: n_gdp}
		m.nc.gdp.d_gdp_conv_v_ptrs = []&voidptr{cap: n_gdp}
		m.nc.gdp.d_gdp_ssm_ptrs = []&voidptr{cap: n_gdp}
		for gidx := 0; gidx < n_gdp; gidx++ {
			mut cq_tbl := []voidptr{cap: max_slots}
			mut ck_tbl := []voidptr{cap: max_slots}
			mut cv_tbl := []voidptr{cap: max_slots}
			mut ss_tbl := []voidptr{cap: max_slots}
			for sid := 0; sid < max_slots; sid++ {
				cq_tbl << m.nc.gdp.gdp_conv_q[sid][gidx]
				ck_tbl << m.nc.gdp.gdp_conv_k[sid][gidx]
				cv_tbl << m.nc.gdp.gdp_conv_v[sid][gidx]
				ss_tbl << voidptr(m.nc.gdp.gdp_ssm_state[sid][gidx])
			}
			m.nc.gdp.d_gdp_conv_q_ptrs << nc_alloc_ptr_table(cq_tbl)!
			m.nc.gdp.d_gdp_conv_k_ptrs << nc_alloc_ptr_table(ck_tbl)!
			m.nc.gdp.d_gdp_conv_v_ptrs << nc_alloc_ptr_table(cv_tbl)!
			m.nc.gdp.d_gdp_ssm_ptrs << nc_alloc_ptr_table(ss_tbl)!
		}
		m.rebuild_nc_gdp_layer_ptrs()!
	} else if n_gdp > 0 && m.nc.gdp.d_gdp_ssm_ptrs.len >= n_gdp
		&& m.nc.gdp.d_gdp_ssm_layer_ptrs == unsafe { nil } {
		m.rebuild_nc_gdp_layer_ptrs()!
	}
	raw_kv_cap := if m.cfg.max_seq_len > 0 {
		m.cfg.max_seq_len
	} else {
		393216
	}
	max_pos_emb := if cfg.max_position_embeddings > 0 {
		cfg.max_position_embeddings
	} else {
		1048576
	}
	kv_cap := if raw_kv_cap > max_pos_emb { max_pos_emb } else { raw_kv_cap }
	if m.nc.dsa.dsa_kv_cap <= 0 {
		m.nc.dsa.dsa_kv_cap = kv_cap
	}
	if m.nc.dsa.dsa_k_cache.len < max_slots {
		for _ in m.nc.dsa.dsa_k_cache.len .. max_slots {
			m.nc.dsa.dsa_k_cache << []voidptr{}
			m.nc.dsa.dsa_v_cache << []voidptr{}
			m.nc.dsa.dsa_idx_k_cache << []voidptr{}
			m.nc.dsa.dsa_k_scale << []voidptr{}
			m.nc.dsa.dsa_v_scale << []voidptr{}
			m.nc.dsa.dsa_idx_k_scale << []voidptr{}
			m.nc.dsa.dsa_slot_caps << 0
		}
	}
	if n_dsa > 0 && m.nc.dsa.d_dsa_k_ptrs.len < n_dsa {
		m.nc.dsa.d_dsa_k_ptrs = []&voidptr{cap: n_dsa}
		m.nc.dsa.d_dsa_v_ptrs = []&voidptr{cap: n_dsa}
		m.nc.dsa.d_dsa_idx_k_ptrs = []&voidptr{cap: n_dsa}
		m.nc.dsa.d_dsa_k_scale_ptrs = []&voidptr{cap: n_dsa}
		m.nc.dsa.d_dsa_v_scale_ptrs = []&voidptr{cap: n_dsa}
		m.nc.dsa.d_dsa_idx_k_scale_ptrs = []&voidptr{cap: n_dsa}
		zeros := []voidptr{len: max_slots, init: unsafe { nil }}
		for _ in 0 .. n_dsa {
			m.nc.dsa.d_dsa_k_ptrs << nc_alloc_ptr_table(zeros)!
			m.nc.dsa.d_dsa_v_ptrs << nc_alloc_ptr_table(zeros)!
			m.nc.dsa.d_dsa_idx_k_ptrs << nc_alloc_ptr_table(zeros)!
			m.nc.dsa.d_dsa_k_scale_ptrs << nc_alloc_ptr_table(zeros)!
			m.nc.dsa.d_dsa_v_scale_ptrs << nc_alloc_ptr_table(zeros)!
			m.nc.dsa.d_dsa_idx_k_scale_ptrs << nc_alloc_ptr_table(zeros)!
		}
	}
	// Eagerly allocate slot 0 at initial cap (<=16384 tok); slots 1..max_slots-1
	// allocate lazily and grow 2x per slot up to dsa_kv_cap in ensure_nemochonk_dsa_slot_cap.
	// MTP DSA cache is skipped unless draft_mode is 'mtp' or 'hybrid'.
	m.ensure_nemochonk_dsa_slot(0)!

	// Allocate rows-independent persistent buffers once so resizing rows scratch
	// never clobbers live state such as last_hidden_f16 or verify_hidden_staging_f16.
	meta_cap := nc_meta_cap(max_slots)
	if m.nc.scratch.moe_scalar_w_buf == unsafe { nil } {
		m.nc.scratch.moe_scalar_w_buf = unsafe { &f32(cuda.malloc_device(4)!) }
	}
	if m.nc.scratch.logits_f16_buf == unsafe { nil } {
		m.nc.scratch.logits_f16_buf = cuda.malloc_device(u64(meta_cap) * u64(vocab) * 2)!
	}
	if m.nc.scratch.logits_f32_buf == unsafe { nil } {
		m.nc.scratch.logits_f32_buf = unsafe { &f32(cuda.malloc_device(u64(vocab) * 4)!) }
	}
	if m.nc.io.d_pos == unsafe { nil } {
		m.nc.io.d_pos = unsafe { &i32(cuda.malloc_device(4)!) }
	}
	if m.nc.io.d_slot_ids == unsafe { nil } {
		m.nc.io.d_slot_ids = unsafe { &i32(cuda.malloc_device(u64(meta_cap) * 4)!) }
	}
	if m.nc.io.d_positions == unsafe { nil } {
		m.nc.io.d_positions = unsafe { &i32(cuda.malloc_device(u64(meta_cap) * 4)!) }
	}
	if m.nc.io.h_pinned_meta == unsafe { nil } {
		m.nc.io.h_pinned_meta = unsafe { &i32(cuda.malloc_host_pinned(u64(3 * meta_cap) * 4)!) }
	}
	if m.nc.io.h_pinned_out == unsafe { nil } {
		m.nc.io.h_pinned_out = unsafe { &i32(cuda.malloc_host_pinned(u64(meta_cap) * 4)!) }
	}
	if m.nc.io.h_pinned_mtp_toks == unsafe { nil } {
		m.nc.io.h_pinned_mtp_toks = unsafe { &i32(cuda.malloc_host_pinned(u64(meta_cap) * 4)!) }
	}
	m.ensure_nc_mtp_graph_buffers()!
	if m.nc.scratch.mtp_e_buf == unsafe { nil } {
		m.nc.scratch.mtp_e_buf = cuda.malloc_device(u64(h) * 2)!
	}
	if m.nc.scratch.mtp_h_buf == unsafe { nil } {
		m.nc.scratch.mtp_h_buf = cuda.malloc_device(u64(h) * 2)!
	}
	if m.nc.scratch.mtp_cat_buf == unsafe { nil } {
		m.nc.scratch.mtp_cat_buf = cuda.malloc_device(u64(h * 2) * 2)!
	}
	if m.nc.scratch.mtp_proj_buf == unsafe { nil } {
		m.nc.scratch.mtp_proj_buf = cuda.malloc_device(u64(h) * 2)!
	}
	if m.nc.scratch.last_hidden_f16 == unsafe { nil } {
		m.nc.scratch.last_hidden_f16 = cuda.malloc_device(u64(meta_cap) * u64(h) * 2)!
	}
	if m.nc.slots.verify_hidden_staging_f16 == unsafe { nil } {
		m.nc.slots.verify_hidden_staging_f16 = cuda.malloc_device(u64(nc_proj_keep_max_stride) * u64(h) * 2)!
	}

	if m.nc.scratch.scratch_rows_cap >= rows && m.nc.scratch.wide_res_state != unsafe { nil } {
		return
	}
	if m.nc.scratch.scratch_rows_cap > 0 || m.nc.scratch.wide_res_state != unsafe { nil }
		|| m.nc.graphs.decode_graph_captured.len > 0 || m.nc.graphs.verify_graph_captured.len > 0
		|| m.nc.graphs.mtp_graph_captured.len > 0 || m.graph_runner != unsafe { nil } {
		m.invalidate_nc_graphs_before_free('ensure_nc_scratch_grow')!
		m.sync_nc_streams_before_free('ensure_nc_scratch_grow')!
	}
	m.free_nc_rows_scratch()
	scratch_alloc_started = true

	cap_r := if rows > 16 { rows } else { 16 }
	m.nc.scratch.wide_res_state = cuda.malloc_device(u64(cap_r) * u64(num_res) * u64(h) * 2)!
	m.nc.scratch.norm_buf = cuda.malloc_device(u64(cap_r) * u64(h) * 2)!
	m.nc.scratch.shortcut_norm_buf = cuda.malloc_device(u64(cap_r) * u64(h) * 2)!
	m.nc.scratch.sub_out_buf = cuda.malloc_device(u64(cap_r) * u64(h) * 2)!
	m.nc.scratch.q_buf = cuda.malloc_device(u64(cap_r) * u64(max_q_dim) * 2)!
	m.nc.scratch.k_buf = cuda.malloc_device(u64(cap_r) * u64(max_k_dim) * 2)!
	m.nc.scratch.v_buf = cuda.malloc_device(u64(cap_r) * u64(max_v_dim) * 2)!
	m.nc.scratch.attn_out_buf = cuda.malloc_device(u64(cap_r) * u64(max_v_dim) * 2)!
	nc_check(cuda.memset_async(m.nc.scratch.attn_out_buf, 0, u64(cap_r) * u64(max_v_dim) * 2, m.streams.compute),
		'memset_async(attn_out_buf)')!
	m.nc.scratch.gdp_gate_buf = cuda.malloc_device(u64(cap_r) * u64(gdp_hv * gdp_dv) * 2)!
	m.nc.scratch.gdp_decay_buf = cuda.malloc_device(u64(cap_r) * u64(gdp_hv) * 2)!
	m.nc.scratch.gdp_beta_buf = cuda.malloc_device(u64(cap_r) * u64(gdp_hv * n_hh) * 2)!
	m.nc.scratch.idx_q_buf = cuda.malloc_device(u64(cap_r) * u64(dsa_nh * dsa_hd) * 2)!
	m.nc.scratch.idx_k_buf = cuda.malloc_device(u64(cap_r) * u64(dsa_hd) * 2)!
	m.nc.scratch.idx_w_buf = cuda.malloc_device(u64(cap_r) * u64(dsa_nh) * 2)!
	m.nc.scratch.idx_topk_buf = unsafe { &i32(cuda.malloc_device(u64(cap_r) * u64(dsa_topk) * 4)!) }
	m.nc.scratch.ffn_h_buf = cuda.malloc_device(u64(cap_r) * u64(max_inter) * 2)!
	m.nc.scratch.ffn_act_buf = cuda.malloc_device(u64(cap_r) * u64(max_inter) * 2)!
	m.nc.scratch.moe_ids_buf = unsafe { &i32(cuda.malloc_device(u64(cap_r) * u64(top_k) * 4)!) }
	m.nc.scratch.moe_weights_buf = unsafe { &f32(cuda.malloc_device(u64(cap_r) * u64(top_k) * 4)!) }
	m.nc.scratch.moe_latent_buf = cuda.malloc_device(u64(cap_r) * u64(latent_dim) * 2)!
	m.nc.scratch.moe_sum_buf = cuda.malloc_device(u64(cap_r) * u64(latent_dim) * 2)!
	m.nc.scratch.moe_norm_buf = cuda.malloc_device(u64(cap_r) * u64(latent_dim) * 2)!
	m.nc.scratch.moe_exp_h_buf = cuda.malloc_device(u64(cap_r) * u64(moe_inter) * 2)!
	m.nc.scratch.moe_exp_act_buf = cuda.malloc_device(u64(cap_r) * u64(moe_inter) * 2)!
	m.nc.scratch.moe_exp_out_buf = cuda.malloc_device(u64(cap_r) * u64(math.max(latent_dim, h)) * 2)!
	m.nc.scratch.moe_batched_h_buf = cuda.malloc_device(u64(cap_r) * u64(top_k) * u64(moe_inter) * 2)!
	m.nc.scratch.exl3_work_x = cuda.malloc_device(u64(cap_r) * u64(math.max(h * 2, max_inter)) * 2)!
	m.nc.scratch.exl3_work_x_aux = cuda.malloc_device(u64(cap_r) * u64(math.max(h * 2, max_inter)) * 2)!
	m.nc.io.d_token_ids = unsafe { &i32(cuda.malloc_device(u64(cap_r) * 4)!) }
	m.nc.io.d_logprobs = unsafe { &f32(cuda.malloc_device(u64(cap_r) * 4)!) }
	m.nc.scratch.scratch_rows_cap = cap_r
	scratch_committed = true
}

fn (mut m NemoChonkEngine) free_nc_rows_scratch() {
	nc_free_dev(&m.nc.scratch.wide_res_state)
	nc_free_dev(&m.nc.scratch.norm_buf)
	nc_free_dev(&m.nc.scratch.shortcut_norm_buf)
	nc_free_dev(&m.nc.scratch.sub_out_buf)
	nc_free_dev(&m.nc.scratch.q_buf)
	nc_free_dev(&m.nc.scratch.k_buf)
	nc_free_dev(&m.nc.scratch.v_buf)
	nc_free_dev(&m.nc.scratch.attn_out_buf)
	nc_free_dev(&m.nc.scratch.gdp_gate_buf)
	nc_free_dev(&m.nc.scratch.gdp_decay_buf)
	nc_free_dev(&m.nc.scratch.gdp_beta_buf)
	nc_free_dev(&m.nc.scratch.idx_q_buf)
	nc_free_dev(&m.nc.scratch.idx_k_buf)
	nc_free_dev(&m.nc.scratch.idx_w_buf)
	if m.nc.scratch.idx_topk_buf != unsafe { nil } {
		cuda.free_device(voidptr(m.nc.scratch.idx_topk_buf))
		m.nc.scratch.idx_topk_buf = unsafe { nil }
	}
	nc_free_dev(&m.nc.scratch.ffn_h_buf)
	nc_free_dev(&m.nc.scratch.ffn_act_buf)
	if m.nc.scratch.moe_ids_pinned != unsafe { nil } {
		cuda.free_host_pinned(m.nc.scratch.moe_ids_pinned)
		m.nc.scratch.moe_ids_pinned = unsafe { nil }
		m.nc.scratch.moe_ids_pinned_cap = 0
	}
	if m.nc.scratch.moe_ids_buf != unsafe { nil } {
		cuda.free_device(voidptr(m.nc.scratch.moe_ids_buf))
		m.nc.scratch.moe_ids_buf = unsafe { nil }
	}
	if m.nc.scratch.moe_weights_buf != unsafe { nil } {
		cuda.free_device(voidptr(m.nc.scratch.moe_weights_buf))
		m.nc.scratch.moe_weights_buf = unsafe { nil }
	}
	nc_free_dev(&m.nc.scratch.moe_latent_buf)
	nc_free_dev(&m.nc.scratch.moe_sum_buf)
	nc_free_dev(&m.nc.scratch.moe_norm_buf)
	nc_free_dev(&m.nc.scratch.moe_exp_h_buf)
	nc_free_dev(&m.nc.scratch.moe_exp_act_buf)
	nc_free_dev(&m.nc.scratch.moe_exp_out_buf)
	nc_free_dev(&m.nc.scratch.moe_batched_h_buf)
	nc_free_dev(&m.nc.scratch.exl3_work_x)
	nc_free_dev(&m.nc.scratch.exl3_work_x_aux)
	if m.nc.io.d_token_ids != unsafe { nil } {
		cuda.free_device(voidptr(m.nc.io.d_token_ids))
		m.nc.io.d_token_ids = unsafe { nil }
	}
	if m.nc.io.d_logprobs != unsafe { nil } {
		cuda.free_device(voidptr(m.nc.io.d_logprobs))
		m.nc.io.d_logprobs = unsafe { nil }
	}
	m.nc.scratch.scratch_rows_cap = 0
}

fn nc_free_dev(p &voidptr) {
	unsafe {
		if *p != nil {
			cuda.free_device(*p)
			*p = nil
		}
	}
}

fn (m &NemoChonkEngine) sync_nc_streams_before_free(reason string) ! {
	if !cuda.is_cuda_enabled() {
		return
	}
	mut sync_err := ''
	if m.streams.compute != unsafe { nil } {
		rc := cuda.stream_synchronize(m.streams.compute)
		if rc != 0 && sync_err.len == 0 {
			sync_err = 'stream_synchronize(${reason}:compute) rc=${rc}'
		}
	}
	if m.streams.aux != unsafe { nil } {
		rc := cuda.stream_synchronize(m.streams.aux)
		if rc != 0 && sync_err.len == 0 {
			sync_err = 'stream_synchronize(${reason}:aux) rc=${rc}'
		}
	}
	if m.streams.dma != unsafe { nil } {
		rc := cuda.stream_synchronize(m.streams.dma)
		if rc != 0 && sync_err.len == 0 {
			sync_err = 'stream_synchronize(${reason}:dma) rc=${rc}'
		}
	}
	if sync_err.len > 0 {
		eprintln('[nemochonk] WARN: ${sync_err}')
		return error(sync_err)
	}
}

fn (mut m NemoChonkEngine) nc_free_gdp_slot_allocs(reason string, ssm_slab voidptr, cq []voidptr, ck []voidptr, cv []voidptr, extra []voidptr) ! {
	m.invalidate_nc_graphs_before_free(reason)!
	m.sync_nc_streams_before_free(reason)!
	if ssm_slab != unsafe { nil } {
		cuda.free_device(ssm_slab)
	}
	for list in [extra, cq, ck, cv] {
		for p in list {
			if p != unsafe { nil } {
				cuda.free_device(p)
			}
		}
	}
}

fn nc_ptr_in_list(p voidptr, list []voidptr) bool {
	if p == unsafe { nil } {
		return false
	}
	for item in list {
		if item == p {
			return true
		}
	}
	return false
}

pub fn (mut m NemoChonkEngine) free_nemochonk_resources() {
	m.sync_nc_streams_before_free('free_nemochonk_resources') or {
		eprintln('[nemochonk] free_nemochonk_resources: ${err}')
	}
	if m.graph_runner != unsafe { nil } {
		m.graph_runner.invalidate_captured()
	}
	m.nc.graphs.decode_graph.destroy()
	m.nc.graphs.decode_graph_captured.clear()
	m.nc.graphs.verify_graph.destroy()
	m.nc.graphs.verify_graph_captured.clear()
	m.free_nc_mtp_graph_buffers()
	if cuda.is_cuda_enabled() {
		if m.nc.feat.mtp_subvocab.h_stage_w != unsafe { nil } {
			cuda.free_host_pinned(m.nc.feat.mtp_subvocab.h_stage_w)
			m.nc.feat.mtp_subvocab.h_stage_w = unsafe { nil }
		}
		if m.nc.feat.mtp_subvocab.h_stage_sc != unsafe { nil } {
			cuda.free_host_pinned(voidptr(m.nc.feat.mtp_subvocab.h_stage_sc))
			m.nc.feat.mtp_subvocab.h_stage_sc = unsafe { nil }
		}
		if m.nc.feat.mtp_subvocab.h_stage_ids != unsafe { nil } {
			cuda.free_host_pinned(voidptr(m.nc.feat.mtp_subvocab.h_stage_ids))
			m.nc.feat.mtp_subvocab.h_stage_ids = unsafe { nil }
		}
		if m.nc.feat.mtp_subvocab.stage_done_ev != unsafe { nil } {
			cuda.event_destroy(m.nc.feat.mtp_subvocab.stage_done_ev)
			m.nc.feat.mtp_subvocab.stage_done_ev = unsafe { nil }
		}
		m.nc.feat.mtp_subvocab.stage_cap = 0
		m.nc.feat.mtp_subvocab.stage_done_armed = false
	}
	m.free_nc_stage_and_outer_ptrs()
	m.free_nemochonk_proj_keep_buffers()

	if cuda.is_cuda_enabled() {
		if m.streams.compute != unsafe { nil } && m.nc.gdp.gdp_ssm_state.len > 0
			&& m.nc.gdp.gdp_ssm_state[0].len > 0
			&& nc_ptr_in_list(voidptr(m.nc.gdp.gdp_ssm_state[0][0]), m.nc.weights.owned_dev_ptrs) {
			rc_l2 := cuda.reset_l2_persist_window(m.streams.compute)
			if rc_l2 != 0 {
				eprintln('[nemochonk] WARN: reset_l2_persist_window rc=${rc_l2}')
			}
		}
		for p in m.nc.weights.owned_dev_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(p)
			}
		}
		for slot_arr in m.nc.gdp.gdp_conv_q {
			for p in slot_arr {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		for slot_arr in m.nc.gdp.gdp_conv_k {
			for p in slot_arr {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		for slot_arr in m.nc.gdp.gdp_conv_v {
			for p in slot_arr {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		for slot_arr in m.nc.gdp.gdp_ssm_state {
			if slot_arr.len > 0 && nc_ptr_in_list(voidptr(slot_arr[0]), m.nc.weights.owned_dev_ptrs) {
				continue
			}
			for p in slot_arr {
				if p != unsafe { nil } {
					cuda.free_device(voidptr(p))
				}
			}
		}
		for p in m.nc.gdp.d_gdp_conv_q_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in m.nc.gdp.d_gdp_conv_k_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in m.nc.gdp.d_gdp_conv_v_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in m.nc.gdp.d_gdp_ssm_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for slot_arr in m.nc.dsa.dsa_k_cache {
			for p in slot_arr {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		for slot_arr in m.nc.dsa.dsa_v_cache {
			for p in slot_arr {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		for slot_arr in m.nc.dsa.dsa_idx_k_cache {
			for p in slot_arr {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		for slot_arr in m.nc.dsa.dsa_k_scale {
			for p in slot_arr {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		for slot_arr in m.nc.dsa.dsa_v_scale {
			for p in slot_arr {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		for slot_arr in m.nc.dsa.dsa_idx_k_scale {
			for p in slot_arr {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		for p in m.nc.dsa.d_dsa_k_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in m.nc.dsa.d_dsa_v_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in m.nc.dsa.d_dsa_idx_k_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in m.nc.dsa.d_dsa_k_scale_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in m.nc.dsa.d_dsa_v_scale_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in m.nc.dsa.d_dsa_idx_k_scale_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in m.nc.dsa.mtp_dsa_k_cache {
			if p != unsafe { nil } {
				cuda.free_device(p)
			}
		}
		for p in m.nc.dsa.mtp_dsa_v_cache {
			if p != unsafe { nil } {
				cuda.free_device(p)
			}
		}
		for p in m.nc.dsa.mtp_dsa_idx_k_cache {
			if p != unsafe { nil } {
				cuda.free_device(p)
			}
		}
		for p in m.nc.dsa.mtp_dsa_k_scale {
			if p != unsafe { nil } {
				cuda.free_device(p)
			}
		}
		for p in m.nc.dsa.mtp_dsa_v_scale {
			if p != unsafe { nil } {
				cuda.free_device(p)
			}
		}
		for p in m.nc.dsa.mtp_dsa_idx_k_scale {
			if p != unsafe { nil } {
				cuda.free_device(p)
			}
		}
		for slot_arr in m.nc.slots.stage_gdp_conv_q {
			for p in slot_arr {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		for slot_arr in m.nc.slots.stage_gdp_conv_k {
			for p in slot_arr {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		for slot_arr in m.nc.slots.stage_gdp_conv_v {
			for p in slot_arr {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		for slot_arr in m.nc.slots.stage_gdp_ssm_state {
			for p in slot_arr {
				if p != unsafe { nil } {
					cuda.free_device(voidptr(p))
				}
			}
		}
		for slot_steps in m.nc.slots.verify_gdp_conv_q {
			for step_arr in slot_steps {
				for p in step_arr {
					if p != unsafe { nil } {
						cuda.free_device(p)
					}
				}
			}
		}
		for slot_steps in m.nc.slots.verify_gdp_conv_k {
			for step_arr in slot_steps {
				for p in step_arr {
					if p != unsafe { nil } {
						cuda.free_device(p)
					}
				}
			}
		}
		for slot_steps in m.nc.slots.verify_gdp_conv_v {
			for step_arr in slot_steps {
				for p in step_arr {
					if p != unsafe { nil } {
						cuda.free_device(p)
					}
				}
			}
		}
		for slot_steps in m.nc.slots.verify_gdp_ssm_state {
			for step_arr in slot_steps {
				for p in step_arr {
					if p != unsafe { nil } {
						cuda.free_device(voidptr(p))
					}
				}
			}
		}
		for p in m.nc.gdp.d_verify_gdp_conv_q_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in m.nc.gdp.d_verify_gdp_conv_k_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in m.nc.gdp.d_verify_gdp_conv_v_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in m.nc.gdp.d_verify_gdp_ssm_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in m.nc.slots.verify_hidden_f16 {
			if p != unsafe { nil } {
				cuda.free_device(p)
			}
		}
		for p in m.nc.slots.verify_hidden_large_f16 {
			if p != unsafe { nil } {
				cuda.free_device(p)
			}
		}
		for p in m.nc.slots.pending_mtp_h {
			if p != unsafe { nil } {
				cuda.free_device(p)
			}
		}
		nc_free_dev(&m.nc.slots.verify_hidden_staging_f16)
		m.free_nc_rows_scratch()
		if m.nc.scratch.moe_scalar_w_buf != unsafe { nil } {
			cuda.free_device(voidptr(m.nc.scratch.moe_scalar_w_buf))
			m.nc.scratch.moe_scalar_w_buf = unsafe { nil }
		}
		nc_free_dev(&m.nc.scratch.logits_f16_buf)
		if m.nc.scratch.logits_f32_buf != unsafe { nil } {
			cuda.free_device(voidptr(m.nc.scratch.logits_f32_buf))
			m.nc.scratch.logits_f32_buf = unsafe { nil }
		}
		if m.nc.io.d_pos != unsafe { nil } {
			cuda.free_device(voidptr(m.nc.io.d_pos))
			m.nc.io.d_pos = unsafe { nil }
		}
		if m.nc.io.d_slot_ids != unsafe { nil } {
			cuda.free_device(voidptr(m.nc.io.d_slot_ids))
			m.nc.io.d_slot_ids = unsafe { nil }
		}
		if m.nc.io.d_positions != unsafe { nil } {
			cuda.free_device(voidptr(m.nc.io.d_positions))
			m.nc.io.d_positions = unsafe { nil }
		}
		if m.nc.io.h_pinned_meta != unsafe { nil } {
			cuda.free_host_pinned(voidptr(m.nc.io.h_pinned_meta))
			m.nc.io.h_pinned_meta = unsafe { nil }
		}
		if m.nc.io.h_pinned_out != unsafe { nil } {
			cuda.free_host_pinned(voidptr(m.nc.io.h_pinned_out))
			m.nc.io.h_pinned_out = unsafe { nil }
		}
		if m.nc.io.h_pinned_mtp_toks != unsafe { nil } {
			cuda.free_host_pinned(voidptr(m.nc.io.h_pinned_mtp_toks))
			m.nc.io.h_pinned_mtp_toks = unsafe { nil }
		}
		nc_free_dev(&m.nc.scratch.mtp_e_buf)
		nc_free_dev(&m.nc.scratch.mtp_h_buf)
		nc_free_dev(&m.nc.scratch.mtp_cat_buf)
		nc_free_dev(&m.nc.scratch.mtp_proj_buf)
		nc_free_dev(&m.nc.scratch.last_hidden_f16)
		for row in m.nc.feat.unwrite_u_log {
			for p in row { if p != unsafe { nil } { cuda.free_device(voidptr(p)) } }
		}
		for row in m.nc.feat.unwrite_k_log {
			for p in row { if p != unsafe { nil } { cuda.free_device(voidptr(p)) } }
		}
		for row in m.nc.feat.unwrite_gamma_log {
			for p in row { if p != unsafe { nil } { cuda.free_device(voidptr(p)) } }
		}
		for row in m.nc.feat.unwrite_fallback_flags {
			for p in row { if p != unsafe { nil } { cuda.free_device(voidptr(p)) } }
		}
	}
	m.nc.feat.unwrite_u_log = [][]&f32{}
	m.nc.feat.unwrite_k_log = [][]&f32{}
	m.nc.feat.unwrite_gamma_log = [][]&f32{}
	m.nc.feat.unwrite_fallback_flags = [][]&i32{}
	m.nc.feat.unwrite_slot_m = []int{}
	m.nc.feat.unwrite_slot_ready = []bool{}
	m.nc.feat.mtp_subvocab.shadow_w_i8 = []i8{}
	m.nc.feat.mtp_subvocab.shadow_scales = []f32{}
	m.nc.feat.mtp_subvocab.active_ids = []i32{}
	m.nc.feat.mtp_subvocab.token_to_slot = map[i32]int{}
	m.nc.feat.mtp_subvocab.shadow_ready = false
	m.nc.feat.mtp_subvocab.bank_ready = false
	m.nc.feat.mtp_subvocab.fifo_cursor = 0
	m.nc.feat.mtp_coprune_window = []i32{}
	m.nc.dsa.dsa_cache_mu.@lock()
	m.nc.dsa.dsa_page_cache = map[int][]u8{}
	m.nc.dsa.dsa_cache_lru = map[int]u64{}
	m.nc.dsa.dsa_cache_bytes = 0
	m.nc.dsa.dsa_cache_seq = 0
	m.nc.dsa.dsa_cache_mu.unlock()

	m.nc.weights.owned_dev_ptrs.clear()
	m.nc.gdp.gdp_conv_q.clear()
	m.nc.gdp.gdp_conv_k.clear()
	m.nc.gdp.gdp_conv_v.clear()
	m.nc.gdp.gdp_ssm_state.clear()
	m.nc.gdp.d_gdp_conv_q_ptrs.clear()
	m.nc.gdp.d_gdp_conv_k_ptrs.clear()
	m.nc.gdp.d_gdp_conv_v_ptrs.clear()
	m.nc.gdp.d_gdp_ssm_ptrs.clear()
	m.nc.dsa.dsa_use_fp8 = false
	m.nc.dsa.dsa_k_cache.clear()
	m.nc.dsa.dsa_v_cache.clear()
	m.nc.dsa.dsa_idx_k_cache.clear()
	m.nc.dsa.dsa_k_scale.clear()
	m.nc.dsa.dsa_v_scale.clear()
	m.nc.dsa.dsa_idx_k_scale.clear()
	m.nc.dsa.d_dsa_k_ptrs.clear()
	m.nc.dsa.d_dsa_v_ptrs.clear()
	m.nc.dsa.d_dsa_idx_k_ptrs.clear()
	m.nc.dsa.d_dsa_k_scale_ptrs.clear()
	m.nc.dsa.d_dsa_v_scale_ptrs.clear()
	m.nc.dsa.d_dsa_idx_k_scale_ptrs.clear()
	m.nc.dsa.dsa_slot_caps.clear()
	m.nc.dsa.dsa_kv_lens.clear()
	m.nc.dsa.mtp_dsa_k_cache.clear()
	m.nc.dsa.mtp_dsa_v_cache.clear()
	m.nc.dsa.mtp_dsa_idx_k_cache.clear()
	m.nc.dsa.mtp_dsa_k_scale.clear()
	m.nc.dsa.mtp_dsa_v_scale.clear()
	m.nc.dsa.mtp_dsa_idx_k_scale.clear()
	m.nc.dsa.mtp_dsa_slot_caps.clear()
	m.nc.dsa.mtp_dsa_kv_lens.clear()
	m.nc.slots.saved_mtp_dsa_kv_lens.clear()
	m.nc.slots.stage_gdp_conv_q.clear()
	m.nc.slots.stage_gdp_conv_k.clear()
	m.nc.slots.stage_gdp_conv_v.clear()
	m.nc.slots.stage_gdp_ssm_state.clear()
	m.nc.slots.saved_dsa_kv_lens.clear()
	m.nc.slots.stage_slot_allocated.clear()
	m.nc.slots.stage_slot_valid.clear()
	m.nc.slots.verify_gdp_conv_q.clear()
	m.nc.slots.verify_gdp_conv_k.clear()
	m.nc.slots.verify_gdp_conv_v.clear()
	m.nc.slots.verify_gdp_ssm_state.clear()
	m.nc.gdp.d_verify_gdp_conv_q_ptrs.clear()
	m.nc.gdp.d_verify_gdp_conv_k_ptrs.clear()
	m.nc.gdp.d_verify_gdp_conv_v_ptrs.clear()
	m.nc.gdp.d_verify_gdp_ssm_ptrs.clear()
	m.nc.slots.verify_hidden_f16.clear()
	m.nc.slots.verify_hidden_caps.clear()
	m.nc.slots.verify_hidden_large_f16.clear()
	m.nc.slots.verify_slot_allocated.clear()
	m.nc.slots.verify_slot_stride.clear()
	m.nc.slots.verify_slot_toks.clear()
	m.nc.slots.pending_mtp_h.clear()
	m.nc.slots.pending_mtp_valid.clear()
	m.nc.slots.pending_mtp_pos.clear()
	m.nc.weights.wide_res_readout_logit = unsafe { nil }
	for mut lw in m.nc.weights.layers {
		lw.attn_conn = NemoChonkConnectionWeights{}
		lw.ffn_conn = NemoChonkConnectionWeights{}
		lw.gdp_a_log = unsafe { nil }
		lw.gdp_dt_bias = unsafe { nil }
		lw.shortcut_moe_reader_logit = unsafe { nil }
		lw.moe_router_biases = unsafe { nil }
	}
	m.nc.weights.mtp.layer.attn_conn = NemoChonkConnectionWeights{}
	m.nc.weights.mtp.layer.ffn_conn = NemoChonkConnectionWeights{}
	m.nc.weights.mtp.layer.gdp_a_log = unsafe { nil }
	m.nc.weights.mtp.layer.gdp_dt_bias = unsafe { nil }
	m.nc.weights.mtp.layer.shortcut_moe_reader_logit = unsafe { nil }
	m.nc.weights.mtp.layer.moe_router_biases = unsafe { nil }
	m.nc.scratch.scratch_rows_cap = 0
	m.nc.gdp.max_slots = 0
	m.nc.dsa.dsa_kv_cap = 0
	m.nc.weights.loaded = false
}

pub fn (mut m NemoChonkEngine) resize_nemochonk_slots(new_max_batch int) ! {
	if new_max_batch <= 0 {
		return error('resize_nemochonk_slots: invalid new_max_batch=${new_max_batch}')
	}
	if new_max_batch == m.nc.gdp.max_slots {
		return
	}
	if new_max_batch < m.nc.gdp.max_slots {
		_ = m.shrink_nemochonk_slots(new_max_batch)!
		return
	}
	if cuda.is_cuda_enabled() {
		if m.streams.compute != unsafe { nil } {
			nc_check(cuda.stream_synchronize(m.streams.compute), 'stream_synchronize(resize_nemochonk_slots:compute)')!
		}
		if m.streams.aux != unsafe { nil } {
			nc_check(cuda.stream_synchronize(m.streams.aux), 'stream_synchronize(resize_nemochonk_slots:aux)')!
		}
		if m.streams.dma != unsafe { nil } {
			nc_check(cuda.stream_synchronize(m.streams.dma), 'stream_synchronize(resize_nemochonk_slots:dma)')!
		}
	}
	if m.nc.graphs.decode_graph_captured.len > 0 {
		m.nc.graphs.decode_graph.invalidate_captured()
		m.nc.graphs.decode_graph_captured.clear()
	}
	if m.nc.graphs.verify_graph_captured.len > 0 {
		m.nc.graphs.verify_graph.invalidate_captured()
		m.nc.graphs.verify_graph_captured.clear()
	}
	m.invalidate_nc_mtp_graph()

	for m.nc.dsa.dsa_kv_lens.len < new_max_batch {
		m.nc.dsa.dsa_kv_lens << 0
	}
	for m.nc.dsa.dsa_slot_caps.len < new_max_batch {
		m.nc.dsa.dsa_slot_caps << 0
	}
	for m.nc.dsa.dsa_k_cache.len < new_max_batch {
		m.nc.dsa.dsa_k_cache << []voidptr{}
		m.nc.dsa.dsa_v_cache << []voidptr{}
		m.nc.dsa.dsa_idx_k_cache << []voidptr{}
	}
	for m.nc.dsa.dsa_k_scale.len < new_max_batch {
		m.nc.dsa.dsa_k_scale << []voidptr{}
		m.nc.dsa.dsa_v_scale << []voidptr{}
		m.nc.dsa.dsa_idx_k_scale << []voidptr{}
	}
	for m.nc.dsa.mtp_dsa_kv_lens.len < new_max_batch {
		m.nc.dsa.mtp_dsa_kv_lens << 0
	}
	for m.nc.slots.saved_mtp_dsa_kv_lens.len < new_max_batch {
		m.nc.slots.saved_mtp_dsa_kv_lens << 0
	}
	for m.nc.dsa.mtp_dsa_slot_caps.len < new_max_batch {
		m.nc.dsa.mtp_dsa_slot_caps << 0
	}
	for m.nc.dsa.mtp_dsa_k_cache.len < new_max_batch {
		m.nc.dsa.mtp_dsa_k_cache << voidptr(0)
		m.nc.dsa.mtp_dsa_v_cache << voidptr(0)
		m.nc.dsa.mtp_dsa_idx_k_cache << voidptr(0)
	}
	for m.nc.dsa.mtp_dsa_k_scale.len < new_max_batch {
		m.nc.dsa.mtp_dsa_k_scale << voidptr(0)
		m.nc.dsa.mtp_dsa_v_scale << voidptr(0)
		m.nc.dsa.mtp_dsa_idx_k_scale << voidptr(0)
	}
	for m.nc.slots.stage_gdp_conv_q.len < new_max_batch {
		m.nc.slots.stage_gdp_conv_q << []voidptr{}
		m.nc.slots.stage_gdp_conv_k << []voidptr{}
		m.nc.slots.stage_gdp_conv_v << []voidptr{}
		m.nc.slots.stage_gdp_ssm_state << []&f32{}
	}
	for m.nc.slots.saved_dsa_kv_lens.len < new_max_batch {
		m.nc.slots.saved_dsa_kv_lens << 0
	}
	for m.nc.slots.stage_slot_allocated.len < new_max_batch {
		m.nc.slots.stage_slot_allocated << false
	}
	for m.nc.slots.stage_slot_valid.len < new_max_batch {
		m.nc.slots.stage_slot_valid << false
	}
	for m.nc.slots.verify_gdp_conv_q.len < new_max_batch {
		m.nc.slots.verify_gdp_conv_q << [][]voidptr{}
		m.nc.slots.verify_gdp_conv_k << [][]voidptr{}
		m.nc.slots.verify_gdp_conv_v << [][]voidptr{}
		m.nc.slots.verify_gdp_ssm_state << [][]&f32{}
	}
	for m.nc.slots.verify_hidden_f16.len < new_max_batch {
		m.nc.slots.verify_hidden_f16 << voidptr(0)
	}
	for m.nc.slots.verify_hidden_caps.len < new_max_batch {
		m.nc.slots.verify_hidden_caps << 0
	}
	for m.nc.slots.verify_hidden_large_f16.len < new_max_batch {
		m.nc.slots.verify_hidden_large_f16 << voidptr(0)
	}
	for m.nc.slots.verify_slot_allocated.len < new_max_batch {
		m.nc.slots.verify_slot_allocated << false
	}
	for m.nc.slots.verify_slot_stride.len < new_max_batch {
		m.nc.slots.verify_slot_stride << 0
	}
	for m.nc.slots.verify_slot_toks.len < new_max_batch {
		m.nc.slots.verify_slot_toks << []u32{}
	}
	for m.nc.slots.pending_mtp_h.len < new_max_batch {
		m.nc.slots.pending_mtp_h << voidptr(0)
		m.nc.slots.pending_mtp_valid << false
		m.nc.slots.pending_mtp_pos << 0
	}
	m.resize_nemochonk_proj_keep_slots(new_max_batch)

	if !cuda.is_cuda_enabled() || (m.device_arena != unsafe { nil } && m.device_arena.dry_run) {
		m.nc.gdp.max_slots = new_max_batch
		return
	}

	cfg := m.manifest.cfg
	gdp_hv := if cfg.gdp_n_v_heads > 0 { cfg.gdp_n_v_heads } else { 32 }
	gdp_dk := if cfg.gdp_qk_head_dim > 0 { cfg.gdp_qk_head_dim } else { 128 }
	gdp_dv := if cfg.gdp_v_head_dim > 0 { cfg.gdp_v_head_dim } else { 64 }
	n_hh := if cfg.gdp_num_householder > 0 { cfg.gdp_num_householder } else { 3 }
	gdp_k := if cfg.gdp_conv_kernel_size > 0 { cfg.gdp_conv_kernel_size } else { 4 }
	vocab := if cfg.vocab_size > 0 { cfg.vocab_size } else { 131072 }
	mut n_gdp := 0
	mut n_dsa := 0
	for sp in cfg.layer_specs {
		if sp.has_gdp {
			n_gdp++
		}
		if sp.has_dsa {
			n_dsa++
		}
	}

	// Grow GDP per-slot states and rebuild GDP pointer tables when already initialized.
	if n_gdp > 0 && m.nc.gdp.gdp_ssm_state.len > 0 && m.nc.gdp.gdp_ssm_state.len < new_max_batch {
		conv_q_bytes := u64(gdp_hv) * u64(gdp_dk) * u64(gdp_k) * 2
		conv_k_bytes := u64(gdp_hv) * u64(n_hh) * u64(gdp_dk) * u64(gdp_k) * 2
		conv_v_bytes := u64(gdp_hv) * u64(n_hh) * u64(gdp_dv) * u64(gdp_k) * 2
		ssm_bytes := u64(gdp_hv) * u64(gdp_dk) * u64(gdp_dv) * 4
		for _ in m.nc.gdp.gdp_ssm_state.len .. new_max_batch {
			mut slot_cq := []voidptr{cap: n_gdp}
			mut slot_ck := []voidptr{cap: n_gdp}
			mut slot_cv := []voidptr{cap: n_gdp}
			mut slot_ss := []&f32{cap: n_gdp}
			ssm_slab := cuda.malloc_device(u64(n_gdp) * ssm_bytes)!
			nc_check(cuda.memset_async(ssm_slab, 0, u64(n_gdp) * ssm_bytes, m.streams.compute),
				'memset_async(resize_gdp_ssm_slab)') or {
				m.nc_free_gdp_slot_allocs('resize_gdp_ssm_slab_rollback', ssm_slab, slot_cq, slot_ck, slot_cv, []voidptr{})!
				return err
			}
			for gidx := 0; gidx < n_gdp; gidx++ {
				cq := cuda.malloc_device(conv_q_bytes) or {
					m.nc_free_gdp_slot_allocs('resize_gdp_conv_q_alloc_rollback', ssm_slab, slot_cq, slot_ck, slot_cv, []voidptr{})!
					return err
				}
				ck := cuda.malloc_device(conv_k_bytes) or {
					m.nc_free_gdp_slot_allocs('resize_gdp_conv_k_alloc_rollback', ssm_slab, slot_cq, slot_ck, slot_cv, [cq])!
					return err
				}
				cv := cuda.malloc_device(conv_v_bytes) or {
					m.nc_free_gdp_slot_allocs('resize_gdp_conv_v_alloc_rollback', ssm_slab, slot_cq, slot_ck, slot_cv, [ck, cq])!
					return err
				}
				nc_check(cuda.memset_async(cq, 0, conv_q_bytes, m.streams.compute), 'memset_async(resize_gdp_conv_q)') or {
					m.nc_free_gdp_slot_allocs('resize_gdp_conv_q_memset_rollback', ssm_slab, slot_cq, slot_ck, slot_cv, [cv, ck, cq])!
					return err
				}
				nc_check(cuda.memset_async(ck, 0, conv_k_bytes, m.streams.compute), 'memset_async(resize_gdp_conv_k)') or {
					m.nc_free_gdp_slot_allocs('resize_gdp_conv_k_memset_rollback', ssm_slab, slot_cq, slot_ck, slot_cv, [cv, ck, cq])!
					return err
				}
				nc_check(cuda.memset_async(cv, 0, conv_v_bytes, m.streams.compute), 'memset_async(resize_gdp_conv_v)') or {
					m.nc_free_gdp_slot_allocs('resize_gdp_conv_v_memset_rollback', ssm_slab, slot_cq, slot_ck, slot_cv, [cv, ck, cq])!
					return err
				}
				slot_cq << cq
				slot_ck << ck
				slot_cv << cv
				slot_ss << unsafe { &f32(voidptr(u64(ssm_slab) + u64(gidx) * ssm_bytes)) }
			}
			m.nc.weights.owned_dev_ptrs << ssm_slab
			m.nc.gdp.gdp_conv_q << slot_cq
			m.nc.gdp.gdp_conv_k << slot_ck
			m.nc.gdp.gdp_conv_v << slot_cv
			m.nc.gdp.gdp_ssm_state << slot_ss
		}
		mut new_cq_ptrs := []&voidptr{cap: n_gdp}
		mut new_ck_ptrs := []&voidptr{cap: n_gdp}
		mut new_cv_ptrs := []&voidptr{cap: n_gdp}
		mut new_ss_ptrs := []&voidptr{cap: n_gdp}
		for gidx := 0; gidx < n_gdp; gidx++ {
			mut cq_tbl := []voidptr{cap: new_max_batch}
			mut ck_tbl := []voidptr{cap: new_max_batch}
			mut cv_tbl := []voidptr{cap: new_max_batch}
			mut ss_tbl := []voidptr{cap: new_max_batch}
			for sid := 0; sid < new_max_batch; sid++ {
				cq_tbl << m.nc.gdp.gdp_conv_q[sid][gidx]
				ck_tbl << m.nc.gdp.gdp_conv_k[sid][gidx]
				cv_tbl << m.nc.gdp.gdp_conv_v[sid][gidx]
				ss_tbl << voidptr(m.nc.gdp.gdp_ssm_state[sid][gidx])
			}
			tcq := nc_alloc_ptr_table(cq_tbl) or {
				for p in new_cq_ptrs { cuda.free_device(voidptr(p)) }
				for p in new_ck_ptrs { cuda.free_device(voidptr(p)) }
				for p in new_cv_ptrs { cuda.free_device(voidptr(p)) }
				for p in new_ss_ptrs { cuda.free_device(voidptr(p)) }
				return err
			}
			tck := nc_alloc_ptr_table(ck_tbl) or {
				cuda.free_device(voidptr(tcq))
				for p in new_cq_ptrs { cuda.free_device(voidptr(p)) }
				for p in new_ck_ptrs { cuda.free_device(voidptr(p)) }
				for p in new_cv_ptrs { cuda.free_device(voidptr(p)) }
				for p in new_ss_ptrs { cuda.free_device(voidptr(p)) }
				return err
			}
			tcv := nc_alloc_ptr_table(cv_tbl) or {
				cuda.free_device(voidptr(tck))
				cuda.free_device(voidptr(tcq))
				for p in new_cq_ptrs { cuda.free_device(voidptr(p)) }
				for p in new_ck_ptrs { cuda.free_device(voidptr(p)) }
				for p in new_cv_ptrs { cuda.free_device(voidptr(p)) }
				for p in new_ss_ptrs { cuda.free_device(voidptr(p)) }
				return err
			}
			tss := nc_alloc_ptr_table(ss_tbl) or {
				cuda.free_device(voidptr(tcv))
				cuda.free_device(voidptr(tck))
				cuda.free_device(voidptr(tcq))
				for p in new_cq_ptrs { cuda.free_device(voidptr(p)) }
				for p in new_ck_ptrs { cuda.free_device(voidptr(p)) }
				for p in new_cv_ptrs { cuda.free_device(voidptr(p)) }
				for p in new_ss_ptrs { cuda.free_device(voidptr(p)) }
				return err
			}
			new_cq_ptrs << tcq
			new_ck_ptrs << tck
			new_cv_ptrs << tcv
			new_ss_ptrs << tss
		}
		for p in m.nc.gdp.d_gdp_conv_q_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in m.nc.gdp.d_gdp_conv_k_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in m.nc.gdp.d_gdp_conv_v_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in m.nc.gdp.d_gdp_ssm_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		m.nc.gdp.d_gdp_conv_q_ptrs = new_cq_ptrs
		m.nc.gdp.d_gdp_conv_k_ptrs = new_ck_ptrs
		m.nc.gdp.d_gdp_conv_v_ptrs = new_cv_ptrs
		m.nc.gdp.d_gdp_ssm_ptrs = new_ss_ptrs
		m.rebuild_nc_gdp_layer_ptrs()!
	}

	// Rebuild DSA pointer tables when already allocated.
	if n_dsa > 0 && m.nc.dsa.d_dsa_k_ptrs.len > 0 {
		mut new_dk := []&voidptr{cap: n_dsa}
		mut new_dv := []&voidptr{cap: n_dsa}
		mut new_dik := []&voidptr{cap: n_dsa}
		mut new_dks := []&voidptr{cap: n_dsa}
		mut new_dvs := []&voidptr{cap: n_dsa}
		mut new_diks := []&voidptr{cap: n_dsa}
		for kv_idx := 0; kv_idx < n_dsa; kv_idx++ {
			mut k_tbl := []voidptr{cap: new_max_batch}
			mut v_tbl := []voidptr{cap: new_max_batch}
			mut ik_tbl := []voidptr{cap: new_max_batch}
			mut ks_tbl := []voidptr{cap: new_max_batch}
			mut vs_tbl := []voidptr{cap: new_max_batch}
			mut iks_tbl := []voidptr{cap: new_max_batch}
			for sid := 0; sid < new_max_batch; sid++ {
				if kv_idx < m.nc.dsa.dsa_k_cache[sid].len {
					k_tbl << m.nc.dsa.dsa_k_cache[sid][kv_idx]
					v_tbl << m.nc.dsa.dsa_v_cache[sid][kv_idx]
					ik_tbl << m.nc.dsa.dsa_idx_k_cache[sid][kv_idx]
				} else {
					k_tbl << voidptr(unsafe { nil })
					v_tbl << voidptr(unsafe { nil })
					ik_tbl << voidptr(unsafe { nil })
				}
				if sid < m.nc.dsa.dsa_k_scale.len && kv_idx < m.nc.dsa.dsa_k_scale[sid].len {
					ks_tbl << m.nc.dsa.dsa_k_scale[sid][kv_idx]
					vs_tbl << m.nc.dsa.dsa_v_scale[sid][kv_idx]
					iks_tbl << m.nc.dsa.dsa_idx_k_scale[sid][kv_idx]
				} else {
					ks_tbl << voidptr(unsafe { nil })
					vs_tbl << voidptr(unsafe { nil })
					iks_tbl << voidptr(unsafe { nil })
				}
			}
			tdk := nc_alloc_ptr_table(k_tbl) or {
				for p in new_dk { cuda.free_device(voidptr(p)) }
				for p in new_dv { cuda.free_device(voidptr(p)) }
				for p in new_dik { cuda.free_device(voidptr(p)) }
				for p in new_dks { cuda.free_device(voidptr(p)) }
				for p in new_dvs { cuda.free_device(voidptr(p)) }
				for p in new_diks { cuda.free_device(voidptr(p)) }
				return err
			}
			tdv := nc_alloc_ptr_table(v_tbl) or {
				cuda.free_device(voidptr(tdk))
				for p in new_dk { cuda.free_device(voidptr(p)) }
				for p in new_dv { cuda.free_device(voidptr(p)) }
				for p in new_dik { cuda.free_device(voidptr(p)) }
				for p in new_dks { cuda.free_device(voidptr(p)) }
				for p in new_dvs { cuda.free_device(voidptr(p)) }
				for p in new_diks { cuda.free_device(voidptr(p)) }
				return err
			}
			tdik := nc_alloc_ptr_table(ik_tbl) or {
				cuda.free_device(voidptr(tdv))
				cuda.free_device(voidptr(tdk))
				for p in new_dk { cuda.free_device(voidptr(p)) }
				for p in new_dv { cuda.free_device(voidptr(p)) }
				for p in new_dik { cuda.free_device(voidptr(p)) }
				for p in new_dks { cuda.free_device(voidptr(p)) }
				for p in new_dvs { cuda.free_device(voidptr(p)) }
				for p in new_diks { cuda.free_device(voidptr(p)) }
				return err
			}
			tdks := nc_alloc_ptr_table(ks_tbl) or {
				cuda.free_device(voidptr(tdik))
				cuda.free_device(voidptr(tdv))
				cuda.free_device(voidptr(tdk))
				for p in new_dk { cuda.free_device(voidptr(p)) }
				for p in new_dv { cuda.free_device(voidptr(p)) }
				for p in new_dik { cuda.free_device(voidptr(p)) }
				for p in new_dks { cuda.free_device(voidptr(p)) }
				for p in new_dvs { cuda.free_device(voidptr(p)) }
				for p in new_diks { cuda.free_device(voidptr(p)) }
				return err
			}
			tdvs := nc_alloc_ptr_table(vs_tbl) or {
				cuda.free_device(voidptr(tdks))
				cuda.free_device(voidptr(tdik))
				cuda.free_device(voidptr(tdv))
				cuda.free_device(voidptr(tdk))
				for p in new_dk { cuda.free_device(voidptr(p)) }
				for p in new_dv { cuda.free_device(voidptr(p)) }
				for p in new_dik { cuda.free_device(voidptr(p)) }
				for p in new_dks { cuda.free_device(voidptr(p)) }
				for p in new_dvs { cuda.free_device(voidptr(p)) }
				for p in new_diks { cuda.free_device(voidptr(p)) }
				return err
			}
			tdiks := nc_alloc_ptr_table(iks_tbl) or {
				cuda.free_device(voidptr(tdvs))
				cuda.free_device(voidptr(tdks))
				cuda.free_device(voidptr(tdik))
				cuda.free_device(voidptr(tdv))
				cuda.free_device(voidptr(tdk))
				for p in new_dk { cuda.free_device(voidptr(p)) }
				for p in new_dv { cuda.free_device(voidptr(p)) }
				for p in new_dik { cuda.free_device(voidptr(p)) }
				for p in new_dks { cuda.free_device(voidptr(p)) }
				for p in new_dvs { cuda.free_device(voidptr(p)) }
				for p in new_diks { cuda.free_device(voidptr(p)) }
				return err
			}
			new_dk << tdk
			new_dv << tdv
			new_dik << tdik
			new_dks << tdks
			new_dvs << tdvs
			new_diks << tdiks
		}
		for p in m.nc.dsa.d_dsa_k_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in m.nc.dsa.d_dsa_v_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in m.nc.dsa.d_dsa_idx_k_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in m.nc.dsa.d_dsa_k_scale_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in m.nc.dsa.d_dsa_v_scale_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in m.nc.dsa.d_dsa_idx_k_scale_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		m.nc.dsa.d_dsa_k_ptrs = new_dk
		m.nc.dsa.d_dsa_v_ptrs = new_dv
		m.nc.dsa.d_dsa_idx_k_ptrs = new_dik
		m.nc.dsa.d_dsa_k_scale_ptrs = new_dks
		m.nc.dsa.d_dsa_v_scale_ptrs = new_dvs
		m.nc.dsa.d_dsa_idx_k_scale_ptrs = new_diks
	}

	// Rebuild verify GDP pointer tables when already allocated.
	if n_gdp > 0 && m.nc.gdp.d_verify_gdp_conv_q_ptrs.len > 0 {
		total_ptrs := new_max_batch * 8
		mut new_vq := []&voidptr{cap: n_gdp}
		mut new_vk := []&voidptr{cap: n_gdp}
		mut new_vv := []&voidptr{cap: n_gdp}
		mut new_vs := []&voidptr{cap: n_gdp}
		for gidx := 0; gidx < n_gdp; gidx++ {
			mut vq_tbl := []voidptr{cap: total_ptrs}
			mut vk_tbl := []voidptr{cap: total_ptrs}
			mut vv_tbl := []voidptr{cap: total_ptrs}
			mut vs_tbl := []voidptr{cap: total_ptrs}
			for sid := 0; sid < new_max_batch; sid++ {
				if m.nc.slots.verify_slot_allocated[sid] && m.nc.slots.verify_gdp_conv_q[sid].len >= 8 {
					for t := 0; t < 8; t++ {
						vq_tbl << m.nc.slots.verify_gdp_conv_q[sid][t][gidx]
						vk_tbl << m.nc.slots.verify_gdp_conv_k[sid][t][gidx]
						vv_tbl << m.nc.slots.verify_gdp_conv_v[sid][t][gidx]
						vs_tbl << voidptr(m.nc.slots.verify_gdp_ssm_state[sid][t][gidx])
					}
				} else {
					for _ in 0 .. 8 {
						vq_tbl << voidptr(unsafe { nil })
						vk_tbl << voidptr(unsafe { nil })
						vv_tbl << voidptr(unsafe { nil })
						vs_tbl << voidptr(unsafe { nil })
					}
				}
			}
			tvq := nc_alloc_ptr_table(vq_tbl) or {
				for p in new_vq { cuda.free_device(voidptr(p)) }
				for p in new_vk { cuda.free_device(voidptr(p)) }
				for p in new_vv { cuda.free_device(voidptr(p)) }
				for p in new_vs { cuda.free_device(voidptr(p)) }
				return err
			}
			tvk := nc_alloc_ptr_table(vk_tbl) or {
				cuda.free_device(voidptr(tvq))
				for p in new_vq { cuda.free_device(voidptr(p)) }
				for p in new_vk { cuda.free_device(voidptr(p)) }
				for p in new_vv { cuda.free_device(voidptr(p)) }
				for p in new_vs { cuda.free_device(voidptr(p)) }
				return err
			}
			tvv := nc_alloc_ptr_table(vv_tbl) or {
				cuda.free_device(voidptr(tvk))
				cuda.free_device(voidptr(tvq))
				for p in new_vq { cuda.free_device(voidptr(p)) }
				for p in new_vk { cuda.free_device(voidptr(p)) }
				for p in new_vv { cuda.free_device(voidptr(p)) }
				for p in new_vs { cuda.free_device(voidptr(p)) }
				return err
			}
			tvs := nc_alloc_ptr_table(vs_tbl) or {
				cuda.free_device(voidptr(tvv))
				cuda.free_device(voidptr(tvk))
				cuda.free_device(voidptr(tvq))
				for p in new_vq { cuda.free_device(voidptr(p)) }
				for p in new_vk { cuda.free_device(voidptr(p)) }
				for p in new_vv { cuda.free_device(voidptr(p)) }
				for p in new_vs { cuda.free_device(voidptr(p)) }
				return err
			}
			new_vq << tvq
			new_vk << tvk
			new_vv << tvv
			new_vs << tvs
		}
		for p in m.nc.gdp.d_verify_gdp_conv_q_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in m.nc.gdp.d_verify_gdp_conv_k_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in m.nc.gdp.d_verify_gdp_conv_v_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in m.nc.gdp.d_verify_gdp_ssm_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		m.nc.gdp.d_verify_gdp_conv_q_ptrs = new_vq
		m.nc.gdp.d_verify_gdp_conv_k_ptrs = new_vk
		m.nc.gdp.d_verify_gdp_conv_v_ptrs = new_vv
		m.nc.gdp.d_verify_gdp_ssm_ptrs = new_vs
		m.rebuild_nc_verify_gdp_layer_ptrs()!
	}
	if n_gdp > 0 && m.nc.gdp.d_stage_gdp_conv_q_ptrs.len > 0 {
		m.rebuild_nc_stage_gdp_ptrs(n_gdp)!
	}

	// Grow slot-sized metadata and logits buffers when already allocated.
	new_meta_cap := nc_meta_cap(new_max_batch)
	if m.nc.io.d_slot_ids != unsafe { nil } {
		new_sids := cuda.malloc_device(u64(new_meta_cap) * 4)!
		cuda.free_device(voidptr(m.nc.io.d_slot_ids))
		m.nc.io.d_slot_ids = unsafe { &i32(new_sids) }
	}
	if m.nc.io.d_positions != unsafe { nil } {
		new_pos := cuda.malloc_device(u64(new_meta_cap) * 4)!
		cuda.free_device(voidptr(m.nc.io.d_positions))
		m.nc.io.d_positions = unsafe { &i32(new_pos) }
	}
	if m.nc.io.h_pinned_meta != unsafe { nil } {
		new_meta := cuda.malloc_host_pinned(u64(3 * new_meta_cap) * 4)!
		cuda.free_host_pinned(voidptr(m.nc.io.h_pinned_meta))
		m.nc.io.h_pinned_meta = unsafe { &i32(new_meta) }
	}
	if m.nc.io.h_pinned_out != unsafe { nil } {
		new_out := cuda.malloc_host_pinned(u64(new_meta_cap) * 4)!
		cuda.free_host_pinned(voidptr(m.nc.io.h_pinned_out))
		m.nc.io.h_pinned_out = unsafe { &i32(new_out) }
	}
	if m.nc.io.h_pinned_mtp_toks != unsafe { nil } {
		new_mt := cuda.malloc_host_pinned(u64(new_meta_cap) * 4)!
		cuda.free_host_pinned(voidptr(m.nc.io.h_pinned_mtp_toks))
		m.nc.io.h_pinned_mtp_toks = unsafe { &i32(new_mt) }
	}
	if m.nc.scratch.logits_f16_buf != unsafe { nil } {
		new_logits := cuda.malloc_device(u64(new_meta_cap) * u64(vocab) * 2)!
		cuda.free_device(m.nc.scratch.logits_f16_buf)
		m.nc.scratch.logits_f16_buf = new_logits
	}
	if m.nc.scratch.last_hidden_f16 != unsafe { nil } {
		nc_h := if cfg.hidden_size > 0 { cfg.hidden_size } else { 4096 }
		new_lh := cuda.malloc_device(u64(new_meta_cap) * u64(nc_h) * 2)!
		cuda.free_device(m.nc.scratch.last_hidden_f16)
		m.nc.scratch.last_hidden_f16 = new_lh
	}

	m.nc.gdp.max_slots = new_max_batch
	if m.nc.dsa.d_mtp_dsa_k_ptrs != unsafe { nil } {
		m.rebuild_nc_mtp_dsa_ptrs()!
	}
}

pub fn (mut m NemoChonkEngine) commit_nemochonk_stage_slots(slot_ids []int) {
	if !m.nc.weights.loaded {
		return
	}
	for sid in slot_ids {
		if sid < 0 || sid >= m.nc.gdp.max_slots {
			continue
		}
		if sid < m.nc.slots.stage_slot_valid.len {
			m.nc.slots.stage_slot_valid[sid] = false
		}
		if sid < m.nc.slots.verify_slot_stride.len {
			m.nc.slots.verify_slot_stride[sid] = 0
		}
		m.clear_nemochonk_proj_keep_slot(sid)
		if sid < m.nc.slots.verify_slot_toks.len {
			m.nc.slots.verify_slot_toks[sid].clear()
		}
	}
}
