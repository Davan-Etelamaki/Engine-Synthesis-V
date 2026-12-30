// NemoChonk MTP pending-slot management, verify/commit rollback, KV seeding, and drafting.
module nemochonk

import cuda
import math

const nc_mtp_kv_default_sink = 128
const nc_mtp_subvocab_max_cap = 8192
const nc_mtp_subvocab_default_cap = 3072
const nc_unwrite_default_gamma_min = f32(1.0 / 256.0)

fn nc_mtp_kv_sink_len(cap int) int {
	if cap < 16 {
		return 0
	}
	max_sink := cap / 4
	raw := if nc_mtp_kv_default_sink < max_sink { nc_mtp_kv_default_sink } else { max_sink }
	return (raw / 4) * 4
}

fn nc_mtp_kv_ring_len(cap int) int {
	if cap < 16 {
		return 0
	}
	sink := nc_mtp_kv_sink_len(cap)
	return ((cap - sink) / 4) * 4
}

// Page-aligned sink+ring slot map: preserves phys_slot % 4 == logical_pos % 4.
fn nc_mtp_kv_phys_slot(logical_pos int, cap int) int {
	if logical_pos < 0 || cap <= 0 || logical_pos < cap {
		return logical_pos
	}
	sink := nc_mtp_kv_sink_len(cap)
	ring := nc_mtp_kv_ring_len(cap)
	if ring <= 0 || logical_pos < sink {
		return logical_pos % cap
	}
	return sink + ((logical_pos - sink) % ring)
}

fn nc_mtp_kv_eff_len(logical_pos int, cap int) int {
	if cap > 0 && logical_pos + 1 > cap {
		return cap
	}
	return logical_pos + 1
}

// Exact root-branching criterion at B_tree=4: [2,1] beats chain(3) iff p2 > p1^3.
fn nc_should_use_treewy_2_1(p1 f32, p2 f32, enabled bool) bool {
	if !enabled || p1 < 0.0 || p2 < 0.0 || math.is_nan(f64(p1)) || math.is_nan(f64(p2)) {
		return false
	}
	return p2 > (p1 * p1 * p1)
}

fn nc_treewy_parent_indices(use_branch bool) []i32 {
	if use_branch {
		return [i32(-1), 0, 0, 1]
	}
	return [i32(-1), 0, 1, 2]
}

// Exact-rejection sibling recovery (TV=0): on mismatch of node 1 in [2,1], reuse target-scored node 2.
fn nc_treewy_recover_sibling(draft_nodes []u32, target_tokens []u32, use_branch bool) (int, u32, bool) {
	if !use_branch || draft_nodes.len < 4 || target_tokens.len < 3 {
		return 1, if target_tokens.len > 0 { target_tokens[0] } else { u32(0) }, false
	}
	root_next := target_tokens[0]
	if draft_nodes[1] == root_next {
		return 2, target_tokens[1], false
	}
	if draft_nodes[2] == root_next {
		return 2, target_tokens[2], true
	}
	return 1, root_next, false
}

// Draft-only core-expert window reuse keeping top k_min core experts and renormalizing routed mass.
fn nc_coprune_select_window_experts(ids []i32, weights []f32, window []i32, k_min int) ([]i32, []f32, []i32, int) {
	n := ids.len
	if n == 0 || weights.len < n || k_min <= 0 || k_min >= n {
		return ids.clone(), weights.clone(), window.clone(), 0
	}
	mut out_ids := []i32{len: n}
	mut out_w := []f32{len: n}
	mut next_win := window.clone()
	mut reused := 0
	mut used_pos := []bool{len: n}
	mut total_mass := f64(0.0)
	for i := 0; i < n; i++ {
		total_mass += f64(weights[i])
	}
	// Preserve top k_min core experts by weight order (assume ids/weights sorted descending).
	for i := 0; i < k_min; i++ {
		out_ids[i] = ids[i]
		out_w[i] = weights[i]
		used_pos[i] = true
		if ids[i] in next_win {
			reused++
		} else {
			next_win << ids[i]
		}
	}
	mut write_idx := k_min
	// Fill remaining slots first with already-resident window experts (zero marginal HBM fetch).
	for i := k_min; i < n && write_idx < n; i++ {
		if ids[i] in next_win {
			out_ids[write_idx] = ids[i]
			out_w[write_idx] = weights[i]
			used_pos[i] = true
			write_idx++
			reused++
		}
	}
	// Fill any remaining slots with original ranked experts.
	for i := k_min; i < n && write_idx < n; i++ {
		if !used_pos[i] {
			out_ids[write_idx] = ids[i]
			out_w[write_idx] = weights[i]
			next_win << ids[i]
			write_idx++
		}
	}
	mut kept_mass := f64(0.0)
	for i := 0; i < write_idx; i++ {
		kept_mass += f64(out_w[i])
	}
	if kept_mass > 0.0 && total_mass > 0.0 {
		scale := f32(total_mass / kept_mass)
		for i := 0; i < write_idx; i++ {
			out_w[i] *= scale
		}
	}
	return out_ids, out_w, next_win, reused
}

fn (m &NemoChonkEngine) nc_can_use_mtp_subvocab(h i32) bool {
	sv := m.nc.feat.mtp_subvocab
	if sv.disabled || !sv.bank_ready || !cuda.is_cuda_enabled() {
		return false
	}
	if sv.d_w_i8 == unsafe { nil } || sv.d_scales == unsafe { nil } || sv.d_tok_ids == unsafe { nil }
		|| sv.d_sl_vals == unsafe { nil } || sv.d_sl_ids == unsafe { nil } {
		return false
	}
	return sv.active_cap > 0 && sv.active_cap <= nc_mtp_subvocab_max_cap
		&& sv.k_dim == int(h) && h > 0
}

fn (mut m NemoChonkEngine) init_nc_mtp_subvocab_bank(vocab int, k_dim int, shadow_w []i8, shadow_scales []f32, active_cap int, core_count int) ! {
	if vocab <= 0 || k_dim <= 0 || shadow_w.len < vocab * k_dim || shadow_scales.len < vocab {
		return error('init_nc_mtp_subvocab_bank: invalid shadow dimensions')
	}
	mut cap := if active_cap > 0 { active_cap } else { nc_mtp_subvocab_default_cap }
	if cap > nc_mtp_subvocab_max_cap {
		cap = nc_mtp_subvocab_max_cap
	}
	if cap > vocab {
		cap = vocab
	}
	mut core := if core_count > 0 { core_count } else { cap / 4 }
	if core > cap {
		core = cap
	}
	m.invalidate_nc_graphs_before_free('init_nc_mtp_subvocab_bank')!
	m.invalidate_nc_mtp_graph()
	n_blocks := (cap + 15) / 16
	d_w := cuda.malloc_device(u64(cap) * u64(k_dim))!
	d_sc := cuda.malloc_device(u64(cap) * 4) or {
		cuda.free_device(d_w)
		return err
	}
	d_ids := cuda.malloc_device(u64(cap) * 4) or {
		cuda.free_device(d_sc)
		cuda.free_device(d_w)
		return err
	}
	d_sv := cuda.malloc_device(u64(n_blocks) * 4) or {
		cuda.free_device(d_ids)
		cuda.free_device(d_sc)
		cuda.free_device(d_w)
		return err
	}
	d_si := cuda.malloc_device(u64(n_blocks) * 4) or {
		cuda.free_device(d_sv)
		cuda.free_device(d_ids)
		cuda.free_device(d_sc)
		cuda.free_device(d_w)
		return err
	}
	init_stage_cap := 64
	h_sw := cuda.malloc_host_pinned(u64(init_stage_cap) * u64(k_dim)) or {
		cuda.free_device(d_si)
		cuda.free_device(d_sv)
		cuda.free_device(d_ids)
		cuda.free_device(d_sc)
		cuda.free_device(d_w)
		return err
	}
	h_ss := cuda.malloc_host_pinned(u64(init_stage_cap) * 4) or {
		cuda.free_host_pinned(h_sw)
		cuda.free_device(d_si)
		cuda.free_device(d_sv)
		cuda.free_device(d_ids)
		cuda.free_device(d_sc)
		cuda.free_device(d_w)
		return err
	}
	h_si := cuda.malloc_host_pinned(u64(init_stage_cap) * 4) or {
		cuda.free_host_pinned(h_ss)
		cuda.free_host_pinned(h_sw)
		cuda.free_device(d_si)
		cuda.free_device(d_sv)
		cuda.free_device(d_ids)
		cuda.free_device(d_sc)
		cuda.free_device(d_w)
		return err
	}
	stage_ev := if cuda.is_cuda_enabled() {
		cuda.event_create()
	} else {
		cuda.Event(unsafe { nil })
	}
	mut committed := false
	defer {
		if !committed {
			if stage_ev != unsafe { nil } {
				cuda.event_destroy(stage_ev)
			}
			cuda.free_host_pinned(h_si)
			cuda.free_host_pinned(h_ss)
			cuda.free_host_pinned(h_sw)
			cuda.free_device(d_si)
			cuda.free_device(d_sv)
			cuda.free_device(d_ids)
			cuda.free_device(d_sc)
			cuda.free_device(d_w)
		}
	}

	mut active_ids := []i32{len: cap, init: -1}
	mut tok_map := map[i32]int{}
	mut stage_w := []i8{len: cap * k_dim}
	mut stage_sc := []f32{len: cap}
	for s := 0; s < core; s++ {
		tid := i32(s)
		active_ids[s] = tid
		tok_map[tid] = s
		stage_sc[s] = shadow_scales[s]
		unsafe {
			vmemcpy(voidptr(&stage_w[s * k_dim]), voidptr(&shadow_w[s * k_dim]), k_dim)
		}
	}
	nc_check(cuda.memcpy_sync(d_w, stage_w.data, u64(cap) * u64(k_dim),
		cuda.cuda_memcpy_host_to_device), 'memcpy_sync(subvocab_w_i8)')!
	nc_check(cuda.memcpy_sync(d_sc, stage_sc.data, u64(cap) * 4,
		cuda.cuda_memcpy_host_to_device), 'memcpy_sync(subvocab_scales)')!
	nc_check(cuda.memcpy_sync(d_ids, active_ids.data, u64(cap) * 4,
		cuda.cuda_memcpy_host_to_device), 'memcpy_sync(subvocab_ids)')!

	if m.nc.feat.mtp_subvocab.stage_done_armed {
		if m.nc.feat.mtp_subvocab.stage_done_ev != unsafe { nil } {
			nc_check(cuda.event_synchronize(m.nc.feat.mtp_subvocab.stage_done_ev),
				'event_synchronize(subvocab_reinit)')!
		} else {
			nc_check(cuda.stream_synchronize(m.streams.compute),
				'stream_synchronize(subvocab_reinit)')!
		}
	}
	m.nc.weights.owned_dev_ptrs << d_w
	m.nc.weights.owned_dev_ptrs << d_sc
	m.nc.weights.owned_dev_ptrs << d_ids
	m.nc.weights.owned_dev_ptrs << d_sv
	m.nc.weights.owned_dev_ptrs << d_si
	committed = true

	if m.nc.feat.mtp_subvocab.h_stage_w != unsafe { nil } {
		cuda.free_host_pinned(m.nc.feat.mtp_subvocab.h_stage_w)
	}
	if m.nc.feat.mtp_subvocab.h_stage_sc != unsafe { nil } {
		cuda.free_host_pinned(voidptr(m.nc.feat.mtp_subvocab.h_stage_sc))
	}
	if m.nc.feat.mtp_subvocab.h_stage_ids != unsafe { nil } {
		cuda.free_host_pinned(voidptr(m.nc.feat.mtp_subvocab.h_stage_ids))
	}
	if m.nc.feat.mtp_subvocab.stage_done_ev != unsafe { nil } {
		cuda.event_destroy(m.nc.feat.mtp_subvocab.stage_done_ev)
	}
	m.nc.feat.mtp_subvocab = NemoChonkMtpSubvocabState{
		disabled:      m.nc.feat.mtp_subvocab.disabled
		shadow_ready:  true
		bank_ready:    true
		vocab_size:    vocab
		k_dim:         k_dim
		active_cap:    cap
		core_count:    core
		fifo_cursor:   core
		shadow_w_i8:   shadow_w.clone()
		shadow_scales: shadow_scales.clone()
		active_ids:    active_ids
		token_to_slot: tok_map
		d_w_i8:        d_w
		d_scales:      unsafe { &f32(d_sc) }
		d_tok_ids:     unsafe { &i32(d_ids) }
		d_sl_vals:     unsafe { &f32(d_sv) }
		d_sl_ids:      unsafe { &i32(d_si) }
		h_stage_w:     h_sw
		h_stage_sc:    unsafe { &f32(h_ss) }
		h_stage_ids:   unsafe { &i32(h_si) }
		stage_cap:     init_stage_cap
		stage_done_ev: stage_ev
	}
}

// O(1) lookup with FIFO eviction over [core_count..active_cap) uploading via per-batch pinned staging.
fn (mut m NemoChonkEngine) update_nc_mtp_subvocab_tokens(toks []u32, stream cuda.Stream) ! {
	if !m.nc.feat.mtp_subvocab.bank_ready || !m.nc.feat.mtp_subvocab.shadow_ready || toks.len == 0 {
		return
	}
	mut sv := &m.nc.feat.mtp_subvocab
	if sv.active_cap <= sv.core_count || sv.k_dim <= 0 {
		return
	}
	k_dim := sv.k_dim
	if sv.stage_done_armed {
		if sv.stage_done_ev != unsafe { nil } {
			nc_check(cuda.event_synchronize(sv.stage_done_ev), 'event_synchronize(subvocab_stage)')!
		} else {
			nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(subvocab_stage)')!
		}
		sv.stage_done_armed = false
	}
	if sv.stage_cap < toks.len || sv.h_stage_w == unsafe { nil } || sv.h_stage_sc == unsafe { nil } || sv.h_stage_ids == unsafe { nil } {
		if sv.h_stage_w != unsafe { nil } || sv.h_stage_sc != unsafe { nil } || sv.h_stage_ids != unsafe { nil } {
			nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(subvocab_stage_grow)')!
		}
		if sv.h_stage_w != unsafe { nil } {
			cuda.free_host_pinned(sv.h_stage_w)
			sv.h_stage_w = unsafe { nil }
		}
		if sv.h_stage_sc != unsafe { nil } {
			cuda.free_host_pinned(voidptr(sv.h_stage_sc))
			sv.h_stage_sc = unsafe { nil }
		}
		if sv.h_stage_ids != unsafe { nil } {
			cuda.free_host_pinned(voidptr(sv.h_stage_ids))
			sv.h_stage_ids = unsafe { nil }
		}
		sv.stage_cap = 0
		new_cap := if toks.len < 64 { 64 } else { toks.len }
		new_sw := cuda.malloc_host_pinned(u64(new_cap) * u64(k_dim))!
		new_ss := cuda.malloc_host_pinned(u64(new_cap) * 4) or {
			cuda.free_host_pinned(new_sw)
			return err
		}
		new_si := cuda.malloc_host_pinned(u64(new_cap) * 4) or {
			cuda.free_host_pinned(new_ss)
			cuda.free_host_pinned(new_sw)
			return err
		}
		sv.h_stage_w = new_sw
		sv.h_stage_sc = unsafe { &f32(new_ss) }
		sv.h_stage_ids = unsafe { &i32(new_si) }
		sv.stage_cap = new_cap
	}
	mut staged_n := 0
	defer {
		if staged_n > 0 && !sv.stage_done_armed {
			mut armed := false
			if sv.stage_done_ev != unsafe { nil } {
				rc_ev := cuda.event_record(sv.stage_done_ev, stream)
				if rc_ev == 0 {
					armed = true
				} else {
					eprintln('[nemochonk_mtp] WARN: event_record(subvocab_stage_defer) rc=${rc_ev}')
				}
			}
			if armed {
				sv.stage_done_armed = true
			} else if stream != unsafe { nil } {
				rc_sy := cuda.stream_synchronize(stream)
				if rc_sy != 0 {
					eprintln('[nemochonk_mtp] WARN: stream_synchronize(subvocab_stage_defer) rc=${rc_sy}')
				}
			}
		}
	}
	for tok_u in toks {
		tid := i32(tok_u)
		if tid < 0 || int(tid) >= sv.vocab_size {
			continue
		}
		if _ := sv.token_to_slot[tid] {
			continue
		}
		slot := sv.fifo_cursor
		old_tid := sv.active_ids[slot]
		if old_tid >= 0 {
			sv.token_to_slot.delete(old_tid)
		}
		sv.active_ids[slot] = tid
		sv.token_to_slot[tid] = slot
		sv.fifo_cursor++
		if sv.fifo_cursor >= sv.active_cap {
			sv.fifo_cursor = sv.core_count
		}
		stage_w_ptr := unsafe { voidptr(u64(sv.h_stage_w) + u64(staged_n) * u64(k_dim)) }
		stage_sc_ptr := unsafe { &f32(u64(sv.h_stage_sc) + u64(staged_n) * 4) }
		stage_id_ptr := unsafe { &i32(u64(sv.h_stage_ids) + u64(staged_n) * 4) }
		unsafe {
			vmemcpy(stage_w_ptr, voidptr(&sv.shadow_w_i8[int(tid) * k_dim]), k_dim)
			*stage_sc_ptr = sv.shadow_scales[int(tid)]
			*stage_id_ptr = tid
		}
		staged_n++
		dst_w := unsafe { voidptr(u64(sv.d_w_i8) + u64(slot) * u64(k_dim)) }
		dst_sc := unsafe { voidptr(u64(sv.d_scales) + u64(slot) * 4) }
		dst_id := unsafe { voidptr(u64(sv.d_tok_ids) + u64(slot) * 4) }
		nc_check(cuda.memcpy_async(dst_w, stage_w_ptr, u64(k_dim),
			cuda.cuda_memcpy_host_to_device, stream), 'memcpy_async(subvocab_row)')!
		nc_check(cuda.memcpy_async(dst_sc, voidptr(stage_sc_ptr), 4,
			cuda.cuda_memcpy_host_to_device, stream), 'memcpy_async(subvocab_sc)')!
		nc_check(cuda.memcpy_async(dst_id, voidptr(stage_id_ptr), 4,
			cuda.cuda_memcpy_host_to_device, stream), 'memcpy_async(subvocab_id)')!
	}
	if staged_n > 0 {
		if sv.stage_done_ev != unsafe { nil } {
			rc_ev := cuda.event_record(sv.stage_done_ev, stream)
			if rc_ev == 0 {
				sv.stage_done_armed = true
			} else {
				eprintln('[nemochonk_mtp] WARN: event_record(subvocab_stage) rc=${rc_ev}; falling back to stream_synchronize')
				nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(subvocab_stage_fallback)')!
				staged_n = 0
			}
		} else {
			nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(subvocab_stage_no_ev)')!
			staged_n = 0
		}
	}
}

fn (mut m NemoChonkEngine) try_nc_unwrite_rollback(sid int, m_steps int, t_idx int, gdp_hv i32, gdp_dk i32, gdp_dv i32, stream cuda.Stream) !bool {
	if !m.nc.feat.unwrite_enabled || !cuda.is_cuda_enabled() || m_steps <= 0 || m_steps > 64 {
		return false
	}
	if gdp_dk != 128 || gdp_dv != 64 || sid < 0 || sid >= m.nc.feat.unwrite_slot_ready.len
		|| !m.nc.feat.unwrite_slot_ready[sid] {
		return false
	}
	if sid >= m.nc.feat.unwrite_u_log.len || sid >= m.nc.feat.unwrite_k_log.len
		|| sid >= m.nc.feat.unwrite_gamma_log.len || sid >= m.nc.feat.unwrite_fallback_flags.len {
		return false
	}
	n_gdp := m.nc.gdp.gdp_ssm_state[sid].len
	if n_gdp <= 0 || m.nc.feat.unwrite_u_log[sid].len < n_gdp {
		return false
	}
	for gidx := 0; gidx < n_gdp; gidx++ {
		mut ckpt_ssm := unsafe { &f32(nil) }
		if sid < m.nc.slots.verify_gdp_ssm_state.len && t_idx >= 0
			&& t_idx < m.nc.slots.verify_gdp_ssm_state[sid].len
			&& gidx < m.nc.slots.verify_gdp_ssm_state[sid][t_idx].len {
			ckpt_ssm = m.nc.slots.verify_gdp_ssm_state[sid][t_idx][gidx]
		}
		nc_check(cuda.nc_gdp_unwrite_rank3m_f32(m.nc.gdp.gdp_ssm_state[sid][gidx],
			m.nc.feat.unwrite_u_log[sid][gidx], m.nc.feat.unwrite_k_log[sid][gidx],
			m.nc.feat.unwrite_gamma_log[sid][gidx], ckpt_ssm, m.nc.feat.unwrite_fallback_flags[sid][gidx],
			1, i32(m_steps), gdp_hv, gdp_dk, gdp_dv, nc_unwrite_default_gamma_min, stream),
			'nc_gdp_unwrite_rank3m_f32')!
	}
	m.nc.feat.unwrite_slot_ready[sid] = false
	return true
}

fn (mut m NemoChonkEngine) run_nc_treewy_gdp_verify(sid int, gidx int, p1 f32, p2 f32, stream cuda.Stream) !bool {
	if !m.nc.feat.treewy_enabled || !m.nc.feat.treewy_ready || !cuda.is_cuda_enabled() {
		return false
	}
	cfg := m.manifest.cfg
	gdp_hv := i32(if cfg.gdp_n_v_heads > 0 { cfg.gdp_n_v_heads } else { 32 })
	gdp_dk := i32(if cfg.gdp_qk_head_dim > 0 { cfg.gdp_qk_head_dim } else { 128 })
	gdp_dv := i32(if cfg.gdp_v_head_dim > 0 { cfg.gdp_v_head_dim } else { 64 })
	if gdp_dk != 128 || gdp_dv != 64 || sid < 0 || sid >= m.nc.gdp.gdp_ssm_state.len
		|| gidx < 0 || gidx >= m.nc.gdp.gdp_ssm_state[sid].len {
		return false
	}
	if m.nc.feat.treewy_q_norm == unsafe { nil } || m.nc.feat.treewy_k_norm == unsafe { nil }
		|| m.nc.feat.treewy_v_in == unsafe { nil } || m.nc.feat.treewy_beta_in == unsafe { nil }
		|| m.nc.feat.treewy_g_step == unsafe { nil } || m.nc.feat.treewy_parent_idx == unsafe { nil }
		|| m.nc.feat.treewy_out_raw == unsafe { nil } {
		return false
	}
	use_branch := nc_should_use_treewy_2_1(p1, p2, m.nc.feat.treewy_enabled)
	parents := nc_treewy_parent_indices(use_branch)
	nc_check(cuda.memcpy_sync(voidptr(m.nc.feat.treewy_parent_idx), parents.data, 16,
		cuda.cuda_memcpy_host_to_device), 'memcpy_sync(treewy_parent_idx)')!
	nc_check(cuda.nc_gdp_wy_tree_verify_f16(m.nc.feat.treewy_q_norm, m.nc.feat.treewy_k_norm,
		m.nc.feat.treewy_v_in, m.nc.feat.treewy_beta_in, m.nc.feat.treewy_g_step,
		m.nc.gdp.gdp_ssm_state[sid][gidx], m.nc.feat.treewy_parent_idx, m.nc.feat.treewy_out_raw,
		m.nc.feat.treewy_out_states, 1, 4, gdp_hv, gdp_dk, gdp_dv, stream),
		'nc_gdp_wy_tree_verify_f16')!
	m.nc.telemetry.treewy_last_used_branch = use_branch
	if use_branch && sid < m.nc.slots.verify_slot_toks.len && m.nc.slots.verify_slot_toks[sid].len >= 4 {
		mut t_toks := []u32{len: 3}
		t_toks[0] = m.nc.slots.verify_slot_toks[sid][1]
		t_toks[1] = m.nc.slots.verify_slot_toks[sid][2]
		t_toks[2] = m.nc.slots.verify_slot_toks[sid][3]
		sib_keep, sib_tok, sib_recovered := nc_treewy_recover_sibling(m.nc.slots.verify_slot_toks[sid], t_toks, use_branch)
		if sib_keep < 1 || (sib_recovered && sib_tok == 0 && t_toks[2] != 0) {
			return error('nc_treewy_recover_sibling returned inconsistent state (keep=${sib_keep}, tok=${sib_tok}, recovered=${sib_recovered})')
		}
	}
	return true
}

fn (mut m NemoChonkEngine) ensure_nemochonk_pending_mtp_slot(sid int) ! {
	if sid < 0 || sid >= m.nc.gdp.max_slots {
		return error('ensure_nemochonk_pending_mtp_slot: slot ${sid} out of range 0..${m.nc.gdp.max_slots - 1}')
	}
	for m.nc.slots.pending_mtp_h.len < m.nc.gdp.max_slots {
		m.nc.slots.pending_mtp_h << voidptr(0)
		m.nc.slots.pending_mtp_valid << false
		m.nc.slots.pending_mtp_pos << 0
	}
	if m.nc.slots.pending_mtp_h[sid] == unsafe { nil } {
		h := if m.manifest.cfg.hidden_size > 0 { m.manifest.cfg.hidden_size } else { 4096 }
		m.nc.slots.pending_mtp_h[sid] = cuda.malloc_device(u64(h) * 2)!
	}
}

fn (mut m NemoChonkEngine) record_nemochonk_pending_mtp(sid int, base_pos int, keep_n int, stream cuda.Stream) ! {
	pending_pos := base_pos + keep_n - 1
	if m.nc.weights.mtp.active && base_pos >= 0 && keep_n > 0
		&& m.nc.scratch.last_hidden_f16 != unsafe { nil }
		&& sid < m.nc.dsa.mtp_dsa_kv_lens.len && m.nc.dsa.mtp_dsa_kv_lens[sid] == pending_pos {
		h := if m.manifest.cfg.hidden_size > 0 { m.manifest.cfg.hidden_size } else { 4096 }
		m.ensure_nemochonk_pending_mtp_slot(sid)!
		nc_check(cuda.memcpy_async(m.nc.slots.pending_mtp_h[sid], m.nc.scratch.last_hidden_f16, u64(h) * 2,
			cuda.cuda_memcpy_device_to_device, stream), 'commit_verify(pending_mtp_h)')!
		m.nc.slots.pending_mtp_pos[sid] = pending_pos
		m.nc.slots.pending_mtp_valid[sid] = true
		return
	}
	if sid < m.nc.slots.pending_mtp_valid.len {
		m.nc.slots.pending_mtp_valid[sid] = false
	}
	if sid < m.nc.slots.pending_mtp_pos.len {
		m.nc.slots.pending_mtp_pos[sid] = 0
	}
}

pub fn (mut m NemoChonkEngine) commit_nemochonk_verify_slot(sid int, keep_n int, base_pos int) ! {
	if sid < 0 || sid >= m.nc.gdp.max_slots {
		return error('commit_nemochonk_verify_slot: slot ${sid} out of range 0..${m.nc.gdp.max_slots - 1}')
	}
	if keep_n <= 0 {
		m.restore_nemochonk_slot(sid)!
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
		if sid < m.nc.slots.pending_mtp_valid.len {
			m.nc.slots.pending_mtp_valid[sid] = false
		}
		if sid < m.nc.slots.pending_mtp_pos.len {
			m.nc.slots.pending_mtp_pos[sid] = 0
		}
		return
	}
	has_ckpt := sid < m.nc.slots.verify_slot_stride.len && m.nc.slots.verify_slot_stride[sid] > 0
		&& m.nc.slots.verify_slot_stride[sid] <= 8 && keep_n <= m.nc.slots.verify_slot_stride[sid]
		&& sid < m.nc.slots.verify_hidden_f16.len && m.nc.slots.verify_hidden_f16[sid] != unsafe { nil }
	if has_ckpt {
		cfg := m.manifest.cfg
		h := if cfg.hidden_size > 0 { cfg.hidden_size } else { 4096 }
		gdp_hv := if cfg.gdp_n_v_heads > 0 { cfg.gdp_n_v_heads } else { 32 }
		gdp_dk := if cfg.gdp_qk_head_dim > 0 { cfg.gdp_qk_head_dim } else { 128 }
		gdp_dv := if cfg.gdp_v_head_dim > 0 { cfg.gdp_v_head_dim } else { 64 }
		n_hh := if cfg.gdp_num_householder > 0 { cfg.gdp_num_householder } else { 3 }
		gdp_k := if cfg.gdp_conv_kernel_size > 0 { cfg.gdp_conv_kernel_size } else { 4 }
		conv_q_bytes := u64(gdp_hv) * u64(gdp_dk) * u64(gdp_k) * 2
		conv_k_bytes := u64(gdp_hv) * u64(n_hh) * u64(gdp_dk) * u64(gdp_k) * 2
		conv_v_bytes := u64(gdp_hv) * u64(n_hh) * u64(gdp_dv) * u64(gdp_k) * 2
		ssm_bytes := u64(gdp_hv) * u64(gdp_dk) * u64(gdp_dv) * 4
		stream := m.streams.compute
		if keep_n < m.nc.slots.verify_slot_stride[sid] {
			t_idx := keep_n - 1
			m_steps := m.nc.slots.verify_slot_stride[sid] - keep_n
			unwrite_done := m.try_nc_unwrite_rollback(sid, m_steps, t_idx, i32(gdp_hv),
				i32(gdp_dk), i32(gdp_dv), stream)!
			n_gdp := m.nc.gdp.gdp_ssm_state[sid].len
			if !unwrite_done && n_gdp > 0 && m.nc.gdp.d_gdp_ssm_layer_ptrs != unsafe { nil }
				&& m.nc.gdp.d_verify_gdp_ssm_layer_ptrs != unsafe { nil } {
				conv_s := nc_gdp_state_conv_s(gdp_k)
				verify_off := nc_verify_slot_offset(sid, t_idx, m.nc.gdp.max_slots)
				if verify_off < 0 || verify_off >= m.nc.gdp.max_slots * 8 {
					return error('commit_nemochonk_verify_slot: verify offset ${verify_off} out of range (sid=${sid}, t_idx=${t_idx}, max_slots=${m.nc.gdp.max_slots})')
				}
				nc_check(cuda.nc_gdp_commit_verify_slot(i32(n_gdp), i32(sid), i32(t_idx),
					u64(gdp_hv) * u64(gdp_dk) * u64(conv_s) * 2,
					u64(gdp_hv) * u64(n_hh) * u64(gdp_dk) * u64(conv_s) * 2,
					u64(gdp_hv) * u64(n_hh) * u64(gdp_dv) * u64(conv_s) * 2, ssm_bytes,
					m.nc.gdp.d_gdp_conv_q_layer_ptrs, m.nc.gdp.d_gdp_conv_k_layer_ptrs,
					m.nc.gdp.d_gdp_conv_v_layer_ptrs, m.nc.gdp.d_gdp_ssm_layer_ptrs,
					m.nc.gdp.d_verify_gdp_conv_q_layer_ptrs, m.nc.gdp.d_verify_gdp_conv_k_layer_ptrs,
					m.nc.gdp.d_verify_gdp_conv_v_layer_ptrs, m.nc.gdp.d_verify_gdp_ssm_layer_ptrs, stream),
					'nc_gdp_commit_verify_slot')!
			} else {
				for gidx := 0; gidx < n_gdp; gidx++ {
					nc_check(cuda.memcpy_async(m.nc.gdp.gdp_conv_q[sid][gidx],
						m.nc.slots.verify_gdp_conv_q[sid][t_idx][gidx], conv_q_bytes,
						cuda.cuda_memcpy_device_to_device, stream), 'commit_ckpt(gdp_conv_q)')!
					nc_check(cuda.memcpy_async(m.nc.gdp.gdp_conv_k[sid][gidx],
						m.nc.slots.verify_gdp_conv_k[sid][t_idx][gidx], conv_k_bytes,
						cuda.cuda_memcpy_device_to_device, stream), 'commit_ckpt(gdp_conv_k)')!
					nc_check(cuda.memcpy_async(m.nc.gdp.gdp_conv_v[sid][gidx],
						m.nc.slots.verify_gdp_conv_v[sid][t_idx][gidx], conv_v_bytes,
						cuda.cuda_memcpy_device_to_device, stream), 'commit_ckpt(gdp_conv_v)')!
					if !unwrite_done {
						nc_check(cuda.memcpy_async(voidptr(m.nc.gdp.gdp_ssm_state[sid][gidx]),
							voidptr(m.nc.slots.verify_gdp_ssm_state[sid][t_idx][gidx]), ssm_bytes,
							cuda.cuda_memcpy_device_to_device, stream), 'commit_ckpt(gdp_ssm_state)')!
					}
				}
			}
			src_h := unsafe { voidptr(u64(m.nc.slots.verify_hidden_f16[sid]) + u64(t_idx) * u64(h) * 2) }
			nc_check(cuda.memcpy_async(m.nc.scratch.last_hidden_f16, src_h, u64(h) * 2,
				cuda.cuda_memcpy_device_to_device, stream), 'commit_ckpt(last_hidden_f16)')!
		}
		if base_pos >= 0 {
			m.nc.dsa.dsa_kv_lens[sid] = base_pos + keep_n
		}
		if keep_n > 1 && m.nc.weights.mtp.active && base_pos >= 0
			&& sid < m.nc.dsa.mtp_dsa_kv_lens.len && m.nc.dsa.mtp_dsa_kv_lens[sid] == base_pos {
			if sid >= m.nc.slots.verify_slot_toks.len || m.nc.slots.verify_slot_toks[sid].len < keep_n {
				have_len := if sid < m.nc.slots.verify_slot_toks.len {
					m.nc.slots.verify_slot_toks[sid].len
				} else {
					0
				}
				return error('commit_nemochonk_verify_slot(ckpt): verify_slot_toks missing/short for sid=${sid} (have=${have_len}, need=${keep_n})')
			}
			m.seed_nemochonk_mtp_kv(m.nc.slots.verify_hidden_f16[sid],
				m.nc.slots.verify_slot_toks[sid][1..keep_n], sid, base_pos, keep_n - 1, stream)!
		}
		if sid < m.nc.slots.stage_slot_valid.len {
			m.nc.slots.stage_slot_valid[sid] = false
		}
		m.nc.slots.verify_slot_stride[sid] = 0
		m.clear_nemochonk_proj_keep_slot(sid)
		if sid < m.nc.slots.verify_slot_toks.len {
			m.nc.slots.verify_slot_toks[sid].clear()
		}
		m.record_nemochonk_pending_mtp(sid, base_pos, keep_n, stream)!
		return
	}
	has_proj_keep := sid < m.nc.slots.proj_keep_slot_stride.len
		&& m.nc.slots.proj_keep_slot_stride[sid] >= keep_n && keep_n > 0
		&& sid < m.nc.slots.verify_hidden_large_f16.len
		&& m.nc.slots.verify_hidden_large_f16[sid] != unsafe { nil }
	if has_proj_keep {
		cfg := m.manifest.cfg
		h := if cfg.hidden_size > 0 { cfg.hidden_size } else { 4096 }
		stream := m.streams.compute
		pk_stride := m.nc.slots.proj_keep_slot_stride[sid]
		mut saved_proj_toks := []u32{}
		if keep_n < pk_stride {
			// restore_nemochonk_slot clears verify_slot_toks[sid]; retain a copy for MTP KV seeding below.
			if sid < m.nc.slots.verify_slot_toks.len {
				saved_proj_toks = m.nc.slots.verify_slot_toks[sid].clone()
			}
			m.restore_nemochonk_slot(sid)!
			m.replay_nemochonk_proj_keep_gdp(sid, keep_n, stream)!
		}
		t_idx := keep_n - 1
		src_h := unsafe { voidptr(u64(m.nc.slots.verify_hidden_large_f16[sid]) + u64(t_idx) * u64(h) * 2) }
		nc_check(cuda.memcpy_async(m.nc.scratch.last_hidden_f16, src_h, u64(h) * 2,
			cuda.cuda_memcpy_device_to_device, stream), 'commit_proj_keep(last_hidden_f16)')!
		if base_pos >= 0 {
			m.nc.dsa.dsa_kv_lens[sid] = base_pos + keep_n
		}
		if keep_n > 1 && m.nc.weights.mtp.active && base_pos >= 0
			&& sid < m.nc.dsa.mtp_dsa_kv_lens.len && m.nc.dsa.mtp_dsa_kv_lens[sid] == base_pos {
			proj_toks := if keep_n < pk_stride {
				saved_proj_toks
			} else if sid < m.nc.slots.verify_slot_toks.len {
				m.nc.slots.verify_slot_toks[sid]
			} else {
				[]u32{}
			}
			if sid >= m.nc.slots.verify_slot_toks.len || proj_toks.len < keep_n {
				return error('commit_nemochonk_verify_slot(proj_keep): verify_slot_toks missing/short for sid=${sid} (have=${proj_toks.len}, need=${keep_n}, pk_stride=${pk_stride})')
			}
			m.seed_nemochonk_mtp_kv(m.nc.slots.verify_hidden_large_f16[sid],
				proj_toks[1..keep_n], sid, base_pos, keep_n - 1, stream)!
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
		m.record_nemochonk_pending_mtp(sid, base_pos, keep_n, stream)!
		return
	}
	if base_pos >= 0 && m.nc.dsa.dsa_kv_lens[sid] == base_pos + keep_n {
		if sid < m.nc.dsa.mtp_dsa_kv_lens.len {
			if sid < m.nc.slots.saved_mtp_dsa_kv_lens.len && sid < m.nc.slots.stage_slot_valid.len
				&& m.nc.slots.stage_slot_valid[sid]
				&& m.nc.dsa.mtp_dsa_kv_lens[sid] > m.nc.slots.saved_mtp_dsa_kv_lens[sid] {
				m.nc.dsa.mtp_dsa_kv_lens[sid] = m.nc.slots.saved_mtp_dsa_kv_lens[sid]
			}
			if m.nc.dsa.mtp_dsa_kv_lens[sid] > base_pos + keep_n {
				m.nc.dsa.mtp_dsa_kv_lens[sid] = base_pos + keep_n
			}
		}
		if keep_n > 1 && m.nc.weights.mtp.active
			&& sid < m.nc.dsa.mtp_dsa_kv_lens.len && m.nc.dsa.mtp_dsa_kv_lens[sid] == base_pos {
			has_large_h := sid < m.nc.slots.verify_hidden_large_f16.len
				&& m.nc.slots.verify_hidden_large_f16[sid] != unsafe { nil }
				&& sid < m.nc.slots.verify_hidden_caps.len && m.nc.slots.verify_hidden_caps[sid] >= keep_n
			have_toks := if sid < m.nc.slots.verify_slot_toks.len {
				m.nc.slots.verify_slot_toks[sid].len
			} else {
				0
			}
			if !has_large_h || have_toks < keep_n {
				have_cap := if sid < m.nc.slots.verify_hidden_caps.len {
					m.nc.slots.verify_hidden_caps[sid]
				} else {
					0
				}
				return error('commit_nemochonk_verify_slot(fast_skip): verify hidden/tokens missing or short for sid=${sid} (has_large_h=${has_large_h}, cap=${have_cap}, have_toks=${have_toks}, need=${keep_n})')
			}
			m.seed_nemochonk_mtp_kv(m.nc.slots.verify_hidden_large_f16[sid],
				m.nc.slots.verify_slot_toks[sid][1..keep_n], sid, base_pos, keep_n - 1,
				m.streams.compute)!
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
		m.record_nemochonk_pending_mtp(sid, base_pos, keep_n, m.streams.compute)!
		return
	}
	m.restore_nemochonk_slot(sid)!
	if base_pos >= 0 {
		m.nc.dsa.dsa_kv_lens[sid] = base_pos
		if sid < m.nc.dsa.mtp_dsa_kv_lens.len && m.nc.dsa.mtp_dsa_kv_lens[sid] > base_pos {
			m.nc.dsa.mtp_dsa_kv_lens[sid] = base_pos
		}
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
	if sid < m.nc.slots.pending_mtp_valid.len {
		m.nc.slots.pending_mtp_valid[sid] = false
	}
	if sid < m.nc.slots.pending_mtp_pos.len {
		m.nc.slots.pending_mtp_pos[sid] = 0
	}
}

fn (mut m NemoChonkEngine) run_nemochonk_mtp_step(prev_hidden_f16 voidptr, draft_token_id i32, slot_id int, pos i32, stream cuda.Stream) !i32 {
	if !m.nc.weights.mtp.active {
		return error('nemochonk MTP not active')
	}
	if slot_id < 0 || slot_id >= m.nc.gdp.max_slots {
		return error('run_nemochonk_mtp_step: slot ${slot_id} out of range 0..${m.nc.gdp.max_slots - 1}')
	}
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

	nc_check(cuda.memcpy_async(voidptr(m.nc.io.d_token_ids), voidptr(&draft_token_id), 4, 1, stream),
		'memcpy_async(mtp_token_id)')!
	if m.nc.weights.tok_embeddings_lin.sc != unsafe { nil } && !m.nc.weights.tok_embeddings_lin.is_exl3 {
		nc_check(cuda.nc_embed_lookup_int8_w32_f16(m.nc.io.d_token_ids, m.nc.weights.tok_embeddings_lin.w,
			m.nc.weights.tok_embeddings_lin.sc, m.nc.scratch.mtp_e_buf, 1, h, vocab, stream),
			'nc_embed_lookup_int8_w32_f16(mtp)')!
	} else {
		nc_check(cuda.embed_lookup_f16(m.nc.io.d_token_ids, m.nc.weights.tok_embeddings, m.nc.scratch.mtp_e_buf, 1, h,
			vocab, stream), 'embed_lookup_f16(mtp)')!
	}
	if mtp.mtp_norm_e != unsafe { nil } {
		nc_check(cuda.rmsnorm_f16(m.nc.scratch.mtp_e_buf, mtp.mtp_norm_e, unsafe { nil }, m.nc.scratch.mtp_e_buf, 1,
			h, rms_eps, 0, 0, stream), 'rmsnorm_f16(mtp_norm_e)')!
	}
	// Hidden-state contract: step 0 receives post-final_norm last_hidden_f16
	// (or verify_hidden_f16 rows during KV seeding); step >= 1 receives
	// mtp_proj_buf (pre-mtp_norm MTP block residual output). Both pass through
	// mtp_norm_h here before exact [e, h] concatenation into mtp_cat_buf.
	if mtp.mtp_norm_h != unsafe { nil } {
		nc_check(cuda.rmsnorm_f16(prev_hidden_f16, mtp.mtp_norm_h, unsafe { nil }, m.nc.scratch.mtp_h_buf, 1,
			h, rms_eps, 0, 0, stream), 'rmsnorm_f16(mtp_norm_h)')!
	} else {
		nc_check(cuda.memcpy_async(m.nc.scratch.mtp_h_buf, prev_hidden_f16, u64(h) * 2, 3, stream),
			'memcpy_async(mtp_h_buf)')!
	}
	// Exact [e, h] concat order
	h_bytes := u64(h) * 2
	nc_check(cuda.memcpy_async(m.nc.scratch.mtp_cat_buf, m.nc.scratch.mtp_e_buf, h_bytes, 3, stream),
		'memcpy_async(mtp_cat_e)')!
	cat_h_dst := unsafe { voidptr(u64(m.nc.scratch.mtp_cat_buf) + h_bytes) }
	nc_check(cuda.memcpy_async(cat_h_dst, m.nc.scratch.mtp_h_buf, h_bytes, 3, stream),
		'memcpy_async(mtp_cat_h)')!

	nc_check(nc_mtp_linear_proj(&mtp, m.nc.scratch.mtp_cat_buf, &mtp.mtp_linear, m.nc.scratch.mtp_proj_buf, m.nc.scratch.exl3_work_x, 1,
		h * 2, h, stream), 'nc_mtp_linear_proj(mtp_linear)')!

	// MTP transformer block: DSA attention + residual (windowed sink=128+ring past slot cap)
	mut has_shortcut_norm := false
	mtp_slot_cap := if slot_id < m.nc.dsa.mtp_dsa_slot_caps.len {
		m.nc.dsa.mtp_dsa_slot_caps[slot_id]
	} else {
		0
	}
	ring_ok := m.nc.feat.mtp_ring_enabled && mtp_slot_cap >= 16
	if lw.dsa_wq.w != unsafe { nil } && lw.dsa_wk.w != unsafe { nil }
		&& lw.dsa_wv.w != unsafe { nil } && lw.dsa_wo.w != unsafe { nil }
		&& slot_id < m.nc.dsa.mtp_dsa_k_cache.len && m.nc.dsa.mtp_dsa_k_cache[slot_id] != unsafe { nil } {
		if pos < 0 || (int(pos) >= mtp_slot_cap && !ring_ok) {
			return error('run_nemochonk_mtp_step: slot=${slot_id} pos=${pos} out of mtp_dsa_slot_cap=${mtp_slot_cap} (ring=${ring_ok})')
		}
		phys_pos := i32(if ring_ok { nc_mtp_kv_phys_slot(int(pos), mtp_slot_cap) } else { int(pos) })
		kv_len := i32(if ring_ok { nc_mtp_kv_eff_len(int(pos), mtp_slot_cap) } else { int(pos) + 1 })
		q_heads := i32(if cfg.num_attention_heads > 0 { cfg.num_attention_heads } else { 32 })
		kv_heads := i32(if cfg.num_key_value_heads > 0 { cfg.num_key_value_heads } else { 1 })
		hd := i32(if cfg.head_dim > 0 { cfg.head_dim } else { 256 })
		dsa_nh := i32(if cfg.dsa_n_heads > 0 { cfg.dsa_n_heads } else { 16 })
		dsa_hd := i32(if cfg.dsa_head_dim > 0 { cfg.dsa_head_dim } else { 128 })
		dsa_topk := i32(if cfg.dsa_topk > 0 { cfg.dsa_topk } else { 2048 })
		dsa_eps := if cfg.dsa_norm_eps > 0.0 { cfg.dsa_norm_eps } else { rms_eps }
		dsa_q_dim := q_heads * hd
		dsa_kv_dim := kv_heads * hd

		mut attn_in := m.nc.scratch.mtp_proj_buf
		if lw.attention_norm != unsafe { nil } {
			nc_check(cuda.rmsnorm_f16(m.nc.scratch.mtp_proj_buf, lw.attention_norm, unsafe { nil },
				m.nc.scratch.norm_buf, 1, h, rms_eps, 0, 0, stream), 'rmsnorm_f16(mtp_attn_norm)')!
			attn_in = m.nc.scratch.norm_buf
		}
		nc_check(nc_mtp_linear_proj(&mtp, attn_in, &lw.dsa_wq, m.nc.scratch.q_buf, m.nc.scratch.exl3_work_x, 1, h, dsa_q_dim,
			stream), 'nc_mtp_linear_proj(mtp_dsa_wq)')!
		nc_check(nc_mtp_linear_proj(&mtp, attn_in, &lw.dsa_wk, m.nc.scratch.k_buf, m.nc.scratch.exl3_work_x, 1, h, dsa_kv_dim,
			stream), 'nc_mtp_linear_proj(mtp_dsa_wk)')!
		nc_check(nc_mtp_linear_proj(&mtp, attn_in, &lw.dsa_wv, m.nc.scratch.v_buf, m.nc.scratch.exl3_work_x, 1, h, dsa_kv_dim,
			stream), 'nc_mtp_linear_proj(mtp_dsa_wv)')!

		if !m.nc.dsa.dsa_use_fp8 {
			kv_row_bytes := u64(dsa_kv_dim) * 2
			dst_k := unsafe { voidptr(u64(m.nc.dsa.mtp_dsa_k_cache[slot_id]) + u64(phys_pos) * kv_row_bytes) }
			dst_v := unsafe { voidptr(u64(m.nc.dsa.mtp_dsa_v_cache[slot_id]) + u64(phys_pos) * kv_row_bytes) }
			nc_check(cuda.memcpy_async(dst_k, m.nc.scratch.k_buf, kv_row_bytes, 3, stream),
				'memcpy_async(mtp_dsa_k_cache)')!
			nc_check(cuda.memcpy_async(dst_v, m.nc.scratch.v_buf, kv_row_bytes, 3, stream),
				'memcpy_async(mtp_dsa_v_cache)')!
		}

		if lw.dsa_idx_wq_b.w != unsafe { nil } && lw.dsa_idx_wk.w != unsafe { nil } {
			mut q_in_ptr := attn_in
			if lw.dsa_idx_q_input_norm != unsafe { nil } {
				if lw.dsa_idx_q_input_norm_b != unsafe { nil } {
					nc_check(cuda.nc_layernorm_bias_f16(attn_in, lw.dsa_idx_q_input_norm,
						lw.dsa_idx_q_input_norm_b, m.nc.scratch.ffn_h_buf, 1, h, dsa_eps, stream),
						'nc_layernorm_bias_f16(mtp_dsa_idx_q_input_norm)')!
				} else {
					nc_check(cuda.rmsnorm_f16(attn_in, lw.dsa_idx_q_input_norm, unsafe { nil },
						m.nc.scratch.ffn_h_buf, 1, h, dsa_eps, 0, 0, stream),
						'rmsnorm_f16(mtp_dsa_idx_q_input_norm)')!
				}
				q_in_ptr = m.nc.scratch.ffn_h_buf
			}
			nc_check(nc_mtp_linear_proj(&mtp, q_in_ptr, &lw.dsa_idx_wq_b, m.nc.scratch.idx_q_buf, m.nc.scratch.exl3_work_x, 1,
				h, dsa_nh * dsa_hd, stream), 'nc_mtp_linear_proj(mtp_dsa_idx_wq_b)')!
			nc_check(nc_mtp_linear_proj(&mtp, attn_in, &lw.dsa_idx_wk, m.nc.scratch.idx_k_buf, m.nc.scratch.exl3_work_x, 1, h,
				dsa_hd, stream), 'nc_mtp_linear_proj(mtp_dsa_idx_wk)')!
			if lw.dsa_idx_k_norm_w != unsafe { nil } {
				nc_check(cuda.nc_layernorm_bias_f16(m.nc.scratch.idx_k_buf, lw.dsa_idx_k_norm_w,
					lw.dsa_idx_k_norm_b, m.nc.scratch.idx_k_buf, 1, dsa_hd, dsa_eps, stream),
					'nc_layernorm_bias_f16(mtp_dsa_idx_k_norm)')!
			}
			nc_check(nc_mtp_linear_proj(&mtp, attn_in, &lw.dsa_idx_weights_proj, m.nc.scratch.idx_w_buf,
				m.nc.scratch.exl3_work_x, 1, h, dsa_nh, stream), 'nc_mtp_linear_proj(mtp_dsa_idx_weights_proj)')!
			if m.nc.dsa.dsa_use_fp8 {
				nc_check(cuda.nc_dsa_kv_quant_append_fp8(m.nc.scratch.k_buf, m.nc.scratch.v_buf, m.nc.scratch.idx_k_buf,
					m.nc.dsa.mtp_dsa_k_cache[slot_id], unsafe { &f32(m.nc.dsa.mtp_dsa_k_scale[slot_id]) },
					m.nc.dsa.mtp_dsa_v_cache[slot_id], unsafe { &f32(m.nc.dsa.mtp_dsa_v_scale[slot_id]) },
					m.nc.dsa.mtp_dsa_idx_k_cache[slot_id],
					unsafe { &f32(m.nc.dsa.mtp_dsa_idx_k_scale[slot_id]) }, 1, phys_pos, kv_heads, hd,
					dsa_hd, i32(mtp_slot_cap), stream),
					'nc_dsa_kv_quant_append_fp8(mtp)')!
				nc_check(cuda.nc_dsa_indexer_topk_fp8(m.nc.scratch.idx_q_buf,
					m.nc.dsa.mtp_dsa_idx_k_cache[slot_id],
					unsafe { &f32(m.nc.dsa.mtp_dsa_idx_k_scale[slot_id]) }, m.nc.scratch.idx_w_buf,
					m.nc.scratch.idx_topk_buf, 1, kv_len, phys_pos, dsa_nh, dsa_hd, dsa_topk, stream),
					'nc_dsa_indexer_topk_fp8(mtp)')!
			} else {
				idx_k_row_bytes := u64(dsa_hd) * 2
				dst_ik := unsafe { voidptr(u64(m.nc.dsa.mtp_dsa_idx_k_cache[slot_id]) + u64(phys_pos) * idx_k_row_bytes) }
				nc_check(cuda.memcpy_async(dst_ik, m.nc.scratch.idx_k_buf, idx_k_row_bytes, 3, stream),
					'memcpy_async(mtp_dsa_idx_k_cache)')!
				nc_check(cuda.nc_dsa_indexer_topk_f16(m.nc.scratch.idx_q_buf, m.nc.dsa.mtp_dsa_idx_k_cache[slot_id],
					m.nc.scratch.idx_w_buf, m.nc.scratch.idx_topk_buf, 1, kv_len, phys_pos, dsa_nh, dsa_hd, dsa_topk,
					stream), 'nc_dsa_indexer_topk_f16(mtp)')!
			}
		} else if m.nc.dsa.dsa_use_fp8 {
			nc_check(cuda.nc_dsa_kv_quant_append_fp8(m.nc.scratch.k_buf, m.nc.scratch.v_buf, unsafe { nil },
				m.nc.dsa.mtp_dsa_k_cache[slot_id], unsafe { &f32(m.nc.dsa.mtp_dsa_k_scale[slot_id]) },
				m.nc.dsa.mtp_dsa_v_cache[slot_id], unsafe { &f32(m.nc.dsa.mtp_dsa_v_scale[slot_id]) },
				unsafe { nil }, unsafe { nil }, 1, phys_pos, kv_heads, hd, 0,
				i32(mtp_slot_cap), stream), 'nc_dsa_kv_quant_append_fp8(mtp)')!
		}

		sm_scale := f32(1.0 / math.sqrt(f64(hd)))
		if m.nc.dsa.dsa_use_fp8 {
			nc_check(cuda.nc_dsa_sparse_attn_fp8(m.nc.scratch.q_buf, m.nc.dsa.mtp_dsa_k_cache[slot_id],
				unsafe { &f32(m.nc.dsa.mtp_dsa_k_scale[slot_id]) }, m.nc.dsa.mtp_dsa_v_cache[slot_id],
				unsafe { &f32(m.nc.dsa.mtp_dsa_v_scale[slot_id]) }, m.nc.scratch.idx_topk_buf,
				m.nc.scratch.attn_out_buf, 1, kv_len, q_heads, kv_heads, hd, dsa_topk, sm_scale, phys_pos,
				stream), 'nc_dsa_sparse_attn_fp8(mtp)')!
		} else {
			nc_check(cuda.nc_dsa_sparse_attn_f16(m.nc.scratch.q_buf, m.nc.dsa.mtp_dsa_k_cache[slot_id],
				m.nc.dsa.mtp_dsa_v_cache[slot_id], m.nc.scratch.idx_topk_buf, m.nc.scratch.attn_out_buf, 1, kv_len, q_heads,
				kv_heads, hd, dsa_topk, sm_scale, phys_pos, stream), 'nc_dsa_sparse_attn_f16(mtp)')!
		}
		nc_check(nc_mtp_linear_proj(&mtp, m.nc.scratch.attn_out_buf, &lw.dsa_wo, m.nc.scratch.sub_out_buf, m.nc.scratch.exl3_work_x, 1,
			dsa_q_dim, h, stream), 'nc_mtp_linear_proj(mtp_dsa_wo)')!
		if lw.moe_gate != unsafe { nil } && lw.experts.len > 0
			&& lw.shortcut_moe_pre_norm != unsafe { nil } {
			nc_check(cuda.rmsnorm_f16(m.nc.scratch.mtp_proj_buf, lw.shortcut_moe_pre_norm, unsafe { nil },
				m.nc.scratch.shortcut_norm_buf, 1, h, rms_eps, 0, 0, stream),
				'rmsnorm_f16(mtp_shortcut_moe_pre_norm)')!
			has_shortcut_norm = true
		}
		nc_check(cuda.residual_add_f16(m.nc.scratch.mtp_proj_buf, m.nc.scratch.sub_out_buf, h, stream),
			'residual_add_f16(mtp_dsa)')!
	}

	// MTP transformer block: MoE or dense FFN + residual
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
				m.nc.scratch.norm_buf, 1, h, rms_eps, 0, 0, stream), 'rmsnorm_f16(mtp_ffn_norm)')!
			ffn_in = m.nc.scratch.norm_buf
		}
		if lw.shortcut_moe_pre_norm != unsafe { nil } && !has_shortcut_norm {
			nc_check(cuda.rmsnorm_f16(m.nc.scratch.mtp_proj_buf, lw.shortcut_moe_pre_norm, unsafe { nil },
				m.nc.scratch.shortcut_norm_buf, 1, h, rms_eps, 0, 0, stream),
				'rmsnorm_f16(mtp_shortcut_moe_pre_norm)')!
			has_shortcut_norm = true
		}
		routed_in := if has_shortcut_norm { m.nc.scratch.shortcut_norm_buf } else { ffn_in }
		nc_check(cuda.nc_router_norm_sigmoid_topk_f32(routed_in, lw.moe_gate, lw.moe_router_biases,
			m.nc.scratch.moe_ids_buf, m.nc.scratch.moe_weights_buf, 1, h, n_exp, top_k, routed_scale, stream),
			'nc_router_norm_sigmoid_topk_f32(mtp)')!

		mut latent_in := voidptr(routed_in)
		if lw.routed_expert_down_proj.w != unsafe { nil } {
			nc_check(nc_mtp_linear_proj(&mtp, routed_in, &lw.routed_expert_down_proj, m.nc.scratch.moe_latent_buf,
				m.nc.scratch.exl3_work_x, 1, h, latent_dim, stream),
				'nc_mtp_linear_proj(mtp_routed_expert_down_proj)')!
			latent_in = m.nc.scratch.moe_latent_buf
		}
		if lw.moe_use_gpu_mxfp4 {
			nc_check(cuda.nc_moe_mxfp4_w1_act_f16(latent_in, m.nc.scratch.moe_ids_buf, lw.d_w1_trellis,
				lw.d_w1_sc, m.nc.scratch.moe_batched_h_buf, 1, top_k, n_exp, latent_dim, moe_inter,
				clamp_scale, stream), 'nc_moe_mxfp4_w1_act_f16(mtp)')!
			nc_check(cuda.nc_moe_mxfp4_w2_accum_f16(m.nc.scratch.moe_batched_h_buf, m.nc.scratch.moe_ids_buf,
				m.nc.scratch.moe_weights_buf, lw.d_w2_trellis, lw.d_w2_sc, m.nc.scratch.moe_sum_buf, 1, top_k,
				n_exp, moe_inter, latent_dim, stream), 'nc_moe_mxfp4_w2_accum_f16(mtp)')!
		} else if lw.moe_use_gpu_batched && (latent_dim & 127) == 0 && (moe_inter & 127) == 0 {
			nc_check(cuda.nc_moe_mul24_w1_act_f16(latent_in, m.nc.scratch.moe_ids_buf, lw.d_w1_trellis,
				lw.d_w1_suh, lw.d_w1_svh, m.nc.scratch.moe_batched_h_buf, 1, top_k, n_exp, latent_dim,
				moe_inter, clamp_scale, stream), 'nc_moe_mul24_w1_act_f16(mtp)')!
			nc_check(cuda.nc_moe_mul24_w2_accum_f16(m.nc.scratch.moe_batched_h_buf, m.nc.scratch.moe_ids_buf,
				m.nc.scratch.moe_weights_buf, lw.d_w2_trellis, lw.d_w2_suh, lw.d_w2_svh, m.nc.scratch.moe_sum_buf,
				1, top_k, n_exp, moe_inter, latent_dim, stream), 'nc_moe_mul24_w2_accum_f16(mtp)')!
		} else {
			nc_check(cuda.memset_async(m.nc.scratch.moe_sum_buf, 0, u64(latent_dim) * 2, stream),
				'memset_async(mtp_moe_sum_buf)')!
			nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(mtp_moe_router)')!
			mut h_ids := []i32{len: int(top_k)}
			mut h_ws := []f32{len: int(top_k)}
			nc_check(cuda.memcpy_sync(voidptr(h_ids.data), voidptr(m.nc.scratch.moe_ids_buf),
				u64(h_ids.len) * 4, 2), 'memcpy_sync(mtp_moe_ids_buf)')!
			if m.nc.feat.mtp_coprune_enabled {
				nc_check(cuda.memcpy_sync(voidptr(h_ws.data), voidptr(m.nc.scratch.moe_weights_buf),
					u64(h_ws.len) * 4, 2), 'memcpy_sync(mtp_moe_weights_buf)')!
				cp_ids, cp_ws, cp_win, reused := nc_coprune_select_window_experts(h_ids, h_ws,
					m.nc.feat.mtp_coprune_window, m.nc.feat.mtp_coprune_k_min)
				h_ids = cp_ids.clone()
				h_ws = cp_ws.clone()
				m.nc.feat.mtp_coprune_window = cp_win.clone()
				m.nc.telemetry.mtp_coprune_reused += u64(reused)
				nc_check(cuda.memcpy_sync(voidptr(m.nc.scratch.moe_weights_buf), voidptr(h_ws.data),
					u64(h_ws.len) * 4, cuda.cuda_memcpy_host_to_device), 'memcpy_sync(mtp_moe_coprune_w)')!
			}
			for k := 0; k < int(top_k); k++ {
				eid := int(h_ids[k])
				if eid < 0 || eid >= lw.experts.len {
					continue
				}
				exp := lw.experts[eid]
				nc_check(nc_linear_proj(latent_in, &exp.w1, m.nc.scratch.moe_exp_h_buf, m.nc.scratch.exl3_work_x, 1,
					latent_dim, moe_inter, stream), 'nc_linear_proj(mtp_moe_expert_w1)')!
				nc_check(cuda.nc_clamped_squared_relu_f16(m.nc.scratch.moe_exp_h_buf, m.nc.scratch.moe_exp_act_buf,
					i64(moe_inter), clamp_scale, stream), 'nc_clamped_squared_relu_f16(mtp_moe_expert)')!
				nc_check(nc_linear_proj(m.nc.scratch.moe_exp_act_buf, &exp.w2, m.nc.scratch.moe_exp_out_buf,
					m.nc.scratch.exl3_work_x, 1, moe_inter, latent_dim, stream),
					'nc_linear_proj(mtp_moe_expert_w2)')!
				w_dev := unsafe { &f32(u64(m.nc.scratch.moe_weights_buf) + u64(k) * 4) }
				nc_check(cuda.gate_scaled_residual_add_f16(m.nc.scratch.moe_sum_buf, m.nc.scratch.moe_exp_out_buf,
					w_dev, 1, latent_dim, stream), 'gate_scaled_residual_add_f16(mtp_moe_expert)')!
			}
		}

		mut up_in := m.nc.scratch.moe_sum_buf
		if lw.routed_expert_norm != unsafe { nil } {
			nc_check(cuda.rmsnorm_f16(m.nc.scratch.moe_sum_buf, lw.routed_expert_norm, unsafe { nil },
				m.nc.scratch.moe_norm_buf, 1, latent_dim, rms_eps, 0, 0, stream),
				'rmsnorm_f16(mtp_routed_expert_norm)')!
			up_in = m.nc.scratch.moe_norm_buf
		}
		if lw.routed_expert_up_proj.w != unsafe { nil } {
			nc_check(nc_mtp_linear_proj(&mtp, up_in, &lw.routed_expert_up_proj, m.nc.scratch.sub_out_buf,
				m.nc.scratch.exl3_work_x, 1, latent_dim, h, stream),
				'nc_mtp_linear_proj(mtp_routed_expert_up_proj)')!
		} else {
			nc_check(cuda.memcpy_async(m.nc.scratch.sub_out_buf, up_in, h_bytes, 3, stream),
				'memcpy_async(mtp_moe_sub_out_buf)')!
		}
		if lw.shared_w1.w != unsafe { nil } && lw.shared_w2.w != unsafe { nil } {
			nc_check(nc_mtp_linear_proj(&mtp, ffn_in, &lw.shared_w1, m.nc.scratch.ffn_h_buf, m.nc.scratch.exl3_work_x, 1, h,
				shared_inter, stream), 'nc_mtp_linear_proj(mtp_shared_w1)')!
			nc_check(cuda.nc_clamped_squared_relu_f16(m.nc.scratch.ffn_h_buf, m.nc.scratch.ffn_act_buf,
				i64(shared_inter), clamp_scale, stream), 'nc_clamped_squared_relu_f16(mtp_shared)')!
			nc_check(nc_mtp_linear_proj(&mtp, m.nc.scratch.ffn_act_buf, &lw.shared_w2, m.nc.scratch.moe_exp_out_buf,
				m.nc.scratch.exl3_work_x, 1, shared_inter, h, stream), 'nc_mtp_linear_proj(mtp_shared_w2)')!
			nc_check(cuda.residual_add_f16(m.nc.scratch.sub_out_buf, m.nc.scratch.moe_exp_out_buf, h, stream),
				'residual_add_f16(mtp_shared)')!
		}
		nc_check(cuda.residual_add_f16(m.nc.scratch.mtp_proj_buf, m.nc.scratch.sub_out_buf, h, stream),
			'residual_add_f16(mtp_moe)')!
	} else if lw.dense_w1.w != unsafe { nil } && lw.dense_w2.w != unsafe { nil } {
		inter := i32(cfg.intermediate_size)
		mut ffn_in := m.nc.scratch.mtp_proj_buf
		if lw.ffn_norm != unsafe { nil } {
			nc_check(cuda.rmsnorm_f16(m.nc.scratch.mtp_proj_buf, lw.ffn_norm, unsafe { nil },
				m.nc.scratch.norm_buf, 1, h, rms_eps, 0, 0, stream), 'rmsnorm_f16(mtp_ffn_norm)')!
			ffn_in = m.nc.scratch.norm_buf
		}
		nc_check(nc_mtp_linear_proj(&mtp, ffn_in, &lw.dense_w1, m.nc.scratch.ffn_h_buf, m.nc.scratch.exl3_work_x, 1, h,
			inter, stream), 'nc_mtp_linear_proj(mtp_dense_w1)')!
		nc_check(cuda.nc_clamped_squared_relu_f16(m.nc.scratch.ffn_h_buf, m.nc.scratch.ffn_act_buf, i64(inter),
			clamp_scale, stream), 'nc_clamped_squared_relu_f16(mtp)')!
		nc_check(nc_mtp_linear_proj(&mtp, m.nc.scratch.ffn_act_buf, &lw.dense_w2, m.nc.scratch.sub_out_buf,
			m.nc.scratch.exl3_work_x, 1, inter, h, stream), 'nc_mtp_linear_proj(mtp_dense_w2)')!
		nc_check(cuda.residual_add_f16(m.nc.scratch.mtp_proj_buf, m.nc.scratch.sub_out_buf, h, stream),
			'residual_add_f16(mtp)')!
	}

	mut out_h := m.nc.scratch.mtp_proj_buf
	if mtp.mtp_norm != unsafe { nil } {
		nc_check(cuda.rmsnorm_f16(m.nc.scratch.mtp_proj_buf, mtp.mtp_norm, unsafe { nil }, m.nc.scratch.mtp_h_buf, 1,
			h, rms_eps, 0, 0, stream), 'rmsnorm_f16(mtp_norm)')!
		out_h = m.nc.scratch.mtp_h_buf
	}
	if !m.nc.feat.mtp_subvocab.bank_ready && !m.nc.feat.mtp_subvocab.disabled && m.nc.feat.mtp_subvocab.shadow_ready
		&& cuda.is_cuda_enabled() {
		sv_init := m.nc.feat.mtp_subvocab
		m.init_nc_mtp_subvocab_bank(sv_init.vocab_size, sv_init.k_dim, sv_init.shadow_w_i8,
			sv_init.shadow_scales, sv_init.active_cap, sv_init.core_count)!
	}
	if m.nc.feat.mtp_subvocab.bank_ready {
		m.update_nc_mtp_subvocab_tokens([u32(draft_token_id)], stream)!
	}
	if m.nc_can_use_mtp_subvocab(h) {
		sv := m.nc.feat.mtp_subvocab
		nc_check(cuda.nc_mtp_subvocab_int8_argmax_f16(out_h, unsafe { &i8(sv.d_w_i8) },
			sv.d_scales, sv.d_tok_ids, i32(sv.active_cap), h, m.nc.io.d_token_ids,
			sv.d_sl_vals, sv.d_sl_ids, stream), 'nc_mtp_subvocab_int8_argmax_f16(mtp)')!
	} else {
		use_sl, sl_blocks := m.nc_can_use_mtp_shortlist(h, vocab)
		if use_sl {
			nc_check(cuda.nc_mtp_shortlist_argmax_6b_f16(out_h, m.nc.weights.output_lin.w,
				m.nc.weights.output_lin.suh, m.nc.weights.output_lin.svh, m.nc.feat.d_mtp_shortlist_blocks, sl_blocks, h,
				vocab, m.nc.io.d_token_ids, m.nc.feat.d_mtp_sl_vals, m.nc.feat.d_mtp_sl_ids, stream),
				'nc_mtp_shortlist_argmax_6b_f16(mtp)')!
		} else {
			nc_check(nc_lmhead_proj(out_h, &m.nc.weights.output_lin, m.nc.scratch.logits_f16_buf, m.nc.scratch.exl3_work_x, 1, h,
				vocab, stream), 'nc_lmhead_proj(mtp_output)')!
			nc_check(cuda.argmax_f16_rows(m.nc.scratch.logits_f16_buf, m.nc.io.d_token_ids, 1, vocab, stream),
				'argmax_f16_rows(mtp)')!
		}
	}
	nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(mtp)')!

	mut best_id := i32(0)
	nc_check(cuda.memcpy_sync(voidptr(&best_id), voidptr(m.nc.io.d_token_ids), 4, 2),
		'memcpy_sync(mtp_best_id)')!
	if best_id < 0 {
		return error('run_nemochonk_mtp_step: argmax returned invalid sentinel token ${best_id} (all-NaN logits at slot=${slot_id} pos=${pos})')
	}
	return best_id
}

pub fn (mut m NemoChonkEngine) seed_nemochonk_mtp_kv(h_f16 voidptr, next_toks []u32, sid int, start_pos int, n int, stream cuda.Stream) ! {
	if !m.nc.weights.mtp.active || n <= 0 || next_toks.len < n
		|| h_f16 == unsafe { nil } {
		return
	}
	if sid < 0 || sid >= m.nc.gdp.max_slots {
		return error('seed_nemochonk_mtp_kv: slot ${sid} out of range 0..${m.nc.gdp.max_slots - 1}')
	}
	if start_pos < 0 || start_pos >= m.nc.dsa.dsa_kv_cap || n > m.nc.dsa.dsa_kv_cap - start_pos {
		return error('seed_nemochonk_mtp_kv: slot=${sid} range ${start_pos}..${start_pos + n} exceeds dsa_kv_cap=${m.nc.dsa.dsa_kv_cap}')
	}
	n_eff := n
	m.ensure_nc_scratch(n_eff)!
	m.ensure_nemochonk_dsa_slot_cap(sid, start_pos + n_eff - 1)!
	if sid >= m.nc.dsa.mtp_dsa_k_cache.len || m.nc.dsa.mtp_dsa_k_cache[sid] == unsafe { nil } {
		return error('seed_nemochonk_mtp_kv: slot ${sid} MTP DSA cache not allocated')
	}
	cfg := m.manifest.cfg
	h := i32(cfg.hidden_size)
	vocab := i32(cfg.vocab_size)
	rms_eps := if cfg.rms_norm_eps > 0.0 { cfg.rms_norm_eps } else { f32(1e-5) }
	mtp := m.nc.weights.mtp
	lw := mtp.layer
	h_bytes := u64(h) * 2

	meta_cap := nc_meta_cap(m.nc.gdp.max_slots)
	if m.nc.io.h_pinned_mtp_toks != unsafe { nil } && n_eff <= meta_cap {
		for i := 0; i < n_eff; i++ {
			unsafe {
				m.nc.io.h_pinned_mtp_toks[i] = i32(next_toks[i])
			}
		}
		nc_check(cuda.memcpy_async(voidptr(m.nc.io.d_token_ids), voidptr(m.nc.io.h_pinned_mtp_toks),
			u64(n_eff) * 4, cuda.cuda_memcpy_host_to_device, stream),
			'memcpy_async(mtp_seed_tokens)')!
	} else {
		nc_check(cuda.stream_synchronize(m.streams.compute), 'stream_synchronize(mtp_seed_tokens_compute)')!
		if stream != m.streams.compute {
			nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(mtp_seed_tokens)')!
		}
		nc_check(cuda.memcpy_sync(voidptr(m.nc.io.d_token_ids), voidptr(next_toks.data), u64(n_eff) * 4,
			cuda.cuda_memcpy_host_to_device), 'memcpy_sync(mtp_seed_tokens)')!
	}
	e_buf := m.nc.scratch.sub_out_buf
	h_buf := m.nc.scratch.shortcut_norm_buf
	if m.nc.weights.tok_embeddings_lin.sc != unsafe { nil } && !m.nc.weights.tok_embeddings_lin.is_exl3 {
		nc_check(cuda.nc_embed_lookup_int8_w32_f16(m.nc.io.d_token_ids, m.nc.weights.tok_embeddings_lin.w,
			m.nc.weights.tok_embeddings_lin.sc, e_buf, i32(n_eff), h, vocab, stream),
			'nc_embed_lookup_int8_w32_f16(mtp_seed)')!
	} else {
		nc_check(cuda.embed_lookup_f16(m.nc.io.d_token_ids, m.nc.weights.tok_embeddings, e_buf, i32(n_eff), h,
			vocab, stream), 'embed_lookup_f16(mtp_seed)')!
	}
	if mtp.mtp_norm_e != unsafe { nil } {
		nc_check(cuda.rmsnorm_f16(e_buf, mtp.mtp_norm_e, unsafe { nil }, e_buf, i32(n_eff), h,
			rms_eps, 0, 0, stream), 'rmsnorm_f16(mtp_seed_norm_e)')!
	}
	// h_f16 carries post-final_norm hidden states; normalize with mtp_norm_h
	// before [e, h] concatenation to match step-0 drafting.
	if mtp.mtp_norm_h != unsafe { nil } {
		nc_check(cuda.rmsnorm_f16(h_f16, mtp.mtp_norm_h, unsafe { nil }, h_buf, i32(n_eff), h,
			rms_eps, 0, 0, stream), 'rmsnorm_f16(mtp_seed_norm_h)')!
	} else {
		nc_check(cuda.memcpy_async(h_buf, h_f16, u64(n_eff) * h_bytes,
			cuda.cuda_memcpy_device_to_device, stream), 'memcpy_async(mtp_seed_h)')!
	}

	// Exact [e, h] concat across n_eff rows using wide_res_state (capacity >= n_eff * 3 * H f16)
	cat_buf := m.nc.scratch.wide_res_state
	nc_check(cuda.memcpy_2d_async(cat_buf, h_bytes * 2, e_buf, h_bytes, h_bytes, u64(n_eff),
		cuda.cuda_memcpy_device_to_device, stream), 'memcpy_2d_async(mtp_seed_cat_e)')!
	cat_h_dst := unsafe { voidptr(u64(cat_buf) + h_bytes) }
	nc_check(cuda.memcpy_2d_async(cat_h_dst, h_bytes * 2, h_buf, h_bytes, h_bytes, u64(n_eff),
		cuda.cuda_memcpy_device_to_device, stream), 'memcpy_2d_async(mtp_seed_cat_h)')!

	proj_buf := m.nc.scratch.sub_out_buf
	nc_check(nc_mtp_linear_proj(&mtp, cat_buf, &mtp.mtp_linear, proj_buf, m.nc.scratch.exl3_work_x, i32(n_eff), h * 2,
		h, stream), 'nc_mtp_linear_proj(mtp_seed_linear)')!

	if !m.nc.feat.mtp_subvocab.bank_ready && !m.nc.feat.mtp_subvocab.disabled && m.nc.feat.mtp_subvocab.shadow_ready
		&& cuda.is_cuda_enabled() {
		sv_init := m.nc.feat.mtp_subvocab
		m.init_nc_mtp_subvocab_bank(sv_init.vocab_size, sv_init.k_dim, sv_init.shadow_w_i8,
			sv_init.shadow_scales, sv_init.active_cap, sv_init.core_count)!
	}
	if m.nc.feat.mtp_subvocab.bank_ready {
		m.update_nc_mtp_subvocab_tokens(next_toks[..n_eff], stream)!
	}
	if lw.dsa_wk.w != unsafe { nil } && lw.dsa_wv.w != unsafe { nil } {
		seed_cap := if sid < m.nc.dsa.mtp_dsa_slot_caps.len { m.nc.dsa.mtp_dsa_slot_caps[sid] } else { 0 }
		seed_ring := m.nc.feat.mtp_ring_enabled && seed_cap >= 16 && start_pos + n_eff > seed_cap
		kv_heads := i32(if cfg.num_key_value_heads > 0 { cfg.num_key_value_heads } else { 1 })
		hd := i32(if cfg.head_dim > 0 { cfg.head_dim } else { 256 })
		dsa_hd := i32(if cfg.dsa_head_dim > 0 { cfg.dsa_head_dim } else { 128 })
		dsa_eps := if cfg.dsa_norm_eps > 0.0 { cfg.dsa_norm_eps } else { rms_eps }
		dsa_kv_dim := kv_heads * hd

		mut attn_in := voidptr(proj_buf)
		if lw.attention_norm != unsafe { nil } {
			nc_check(cuda.rmsnorm_f16(proj_buf, lw.attention_norm, unsafe { nil }, h_buf,
				i32(n_eff), h, rms_eps, 0, 0, stream), 'rmsnorm_f16(mtp_seed_attn_norm)')!
			attn_in = h_buf
		}
		nc_check(nc_mtp_linear_proj(&mtp, attn_in, &lw.dsa_wk, m.nc.scratch.k_buf, m.nc.scratch.exl3_work_x, i32(n_eff), h,
			dsa_kv_dim, stream), 'nc_mtp_linear_proj(mtp_seed_dsa_wk)')!
		nc_check(nc_mtp_linear_proj(&mtp, attn_in, &lw.dsa_wv, m.nc.scratch.v_buf, m.nc.scratch.exl3_work_x, i32(n_eff), h,
			dsa_kv_dim, stream), 'nc_mtp_linear_proj(mtp_seed_dsa_wv)')!

		if m.nc.dsa.dsa_use_fp8 {
			mut has_ik := lw.dsa_idx_wk.w != unsafe { nil }
			if has_ik {
				nc_check(nc_mtp_linear_proj(&mtp, attn_in, &lw.dsa_idx_wk, m.nc.scratch.idx_k_buf, m.nc.scratch.exl3_work_x,
					i32(n_eff), h, dsa_hd, stream), 'nc_mtp_linear_proj(mtp_seed_dsa_idx_wk)')!
				if lw.dsa_idx_k_norm_w != unsafe { nil } {
					nc_check(cuda.nc_layernorm_bias_f16(m.nc.scratch.idx_k_buf, lw.dsa_idx_k_norm_w,
						lw.dsa_idx_k_norm_b, m.nc.scratch.idx_k_buf, i32(n_eff), dsa_hd, dsa_eps, stream),
						'nc_layernorm_bias_f16(mtp_seed_dsa_idx_k_norm)')!
				}
			}
			for r := 0; r < n_eff; r++ {
				if !seed_ring && r > 0 {
					break
				}
				span_n := if seed_ring { i32(1) } else { i32(n_eff) }
				dst_p := i32(if seed_ring {
					nc_mtp_kv_phys_slot(start_pos + r, seed_cap)
				} else {
					start_pos
				})
				kp := unsafe { voidptr(u64(m.nc.scratch.k_buf) + u64(r) * u64(dsa_kv_dim) * 2) }
				vp := unsafe { voidptr(u64(m.nc.scratch.v_buf) + u64(r) * u64(dsa_kv_dim) * 2) }
				ikp := if has_ik {
					unsafe { voidptr(u64(m.nc.scratch.idx_k_buf) + u64(r) * u64(dsa_hd) * 2) }
				} else {
					unsafe { nil }
				}
				ik_dst := if has_ik { m.nc.dsa.mtp_dsa_idx_k_cache[sid] } else { unsafe { nil } }
				ik_sc := if has_ik {
					unsafe { &f32(m.nc.dsa.mtp_dsa_idx_k_scale[sid]) }
				} else {
					unsafe { &f32(nil) }
				}
				nc_check(cuda.nc_dsa_kv_quant_append_fp8(kp, vp, ikp,
					m.nc.dsa.mtp_dsa_k_cache[sid], unsafe { &f32(m.nc.dsa.mtp_dsa_k_scale[sid]) },
					m.nc.dsa.mtp_dsa_v_cache[sid], unsafe { &f32(m.nc.dsa.mtp_dsa_v_scale[sid]) },
					ik_dst, ik_sc, span_n, dst_p, kv_heads, hd,
					if has_ik { dsa_hd } else { i32(0) }, i32(seed_cap), stream),
					'nc_dsa_kv_quant_append_fp8(mtp_seed)')!
			}
		} else {
			kv_row_bytes := u64(dsa_kv_dim) * 2
			has_ik := lw.dsa_idx_wk.w != unsafe { nil }
			if has_ik {
				nc_check(nc_mtp_linear_proj(&mtp, attn_in, &lw.dsa_idx_wk, m.nc.scratch.idx_k_buf, m.nc.scratch.exl3_work_x,
					i32(n_eff), h, dsa_hd, stream), 'nc_mtp_linear_proj(mtp_seed_dsa_idx_wk)')!
				if lw.dsa_idx_k_norm_w != unsafe { nil } {
					nc_check(cuda.nc_layernorm_bias_f16(m.nc.scratch.idx_k_buf, lw.dsa_idx_k_norm_w,
						lw.dsa_idx_k_norm_b, m.nc.scratch.idx_k_buf, i32(n_eff), dsa_hd, dsa_eps, stream),
						'nc_layernorm_bias_f16(mtp_seed_dsa_idx_k_norm)')!
				}
			}
			idx_k_row_bytes := u64(dsa_hd) * 2
			for r := 0; r < n_eff; r++ {
				if !seed_ring && r > 0 {
					break
				}
				rows_cp := if seed_ring { u64(1) } else { u64(n_eff) }
				dst_p := u64(if seed_ring {
					nc_mtp_kv_phys_slot(start_pos + r, seed_cap)
				} else {
					start_pos
				})
				src_k := unsafe { voidptr(u64(m.nc.scratch.k_buf) + u64(r) * kv_row_bytes) }
				src_v := unsafe { voidptr(u64(m.nc.scratch.v_buf) + u64(r) * kv_row_bytes) }
				dst_k := unsafe { voidptr(u64(m.nc.dsa.mtp_dsa_k_cache[sid]) + dst_p * kv_row_bytes) }
				dst_v := unsafe { voidptr(u64(m.nc.dsa.mtp_dsa_v_cache[sid]) + dst_p * kv_row_bytes) }
				nc_check(cuda.memcpy_async(dst_k, src_k, rows_cp * kv_row_bytes,
					cuda.cuda_memcpy_device_to_device, stream), 'memcpy_async(mtp_seed_dsa_k)')!
				nc_check(cuda.memcpy_async(dst_v, src_v, rows_cp * kv_row_bytes,
					cuda.cuda_memcpy_device_to_device, stream), 'memcpy_async(mtp_seed_dsa_v)')!
				if has_ik {
					src_ik := unsafe { voidptr(u64(m.nc.scratch.idx_k_buf) + u64(r) * idx_k_row_bytes) }
					dst_ik := unsafe { voidptr(u64(m.nc.dsa.mtp_dsa_idx_k_cache[sid]) + dst_p * idx_k_row_bytes) }
					nc_check(cuda.memcpy_async(dst_ik, src_ik, rows_cp * idx_k_row_bytes,
						cuda.cuda_memcpy_device_to_device, stream), 'memcpy_async(mtp_seed_dsa_idx_k)')!
				}
			}
		}
	}
	if sid < m.nc.dsa.mtp_dsa_kv_lens.len {
		m.nc.dsa.mtp_dsa_kv_lens[sid] = start_pos + n_eff
	}
}

pub fn (mut m NemoChonkEngine) propose_nemochonk_mtp_draft(next_tok u32, num_drafts int, slot_id int) ![]u32 {
	if !m.nc.weights.mtp.active || m.cfg.draft_mode !in ['mtp', 'hybrid'] || num_drafts <= 0
		|| m.nc.scratch.last_hidden_f16 == unsafe { nil } {
		return []u32{}
	}
	if slot_id < 0 || slot_id >= m.nc.gdp.max_slots {
		return error('propose_nemochonk_mtp_draft: slot ${slot_id} out of range 0..${m.nc.gdp.max_slots - 1}')
	}
	m.ensure_nemochonk_dsa_slot(slot_id)!
	cfg := m.manifest.cfg
	depth := if cfg.mtp_depth > 0 && num_drafts > cfg.mtp_depth {
		cfg.mtp_depth
	} else {
		num_drafts
	}
	base_pos := if slot_id < m.nc.dsa.mtp_dsa_kv_lens.len { m.nc.dsa.mtp_dsa_kv_lens[slot_id] } else { 0 }
	if slot_id >= m.nc.dsa.dsa_kv_lens.len || m.nc.dsa.dsa_kv_lens[slot_id] <= 0
		|| base_pos != m.nc.dsa.dsa_kv_lens[slot_id] - 1 {
		m.nc.telemetry.mtp_desync_skips++
		skips := m.nc.telemetry.mtp_desync_skips
		if skips <= 5 || (skips & (skips - 1)) == 0 {
			kv_len := if slot_id < m.nc.dsa.dsa_kv_lens.len { m.nc.dsa.dsa_kv_lens[slot_id] } else { -1 }
			pend_valid := slot_id < m.nc.slots.pending_mtp_valid.len && m.nc.slots.pending_mtp_valid[slot_id]
			pend_pos := if slot_id < m.nc.slots.pending_mtp_pos.len {
				m.nc.slots.pending_mtp_pos[slot_id]
			} else {
				-1
			}
			v_stride := if slot_id < m.nc.slots.verify_slot_stride.len {
				m.nc.slots.verify_slot_stride[slot_id]
			} else {
				-1
			}
			pk_stride := if slot_id < m.nc.slots.proj_keep_slot_stride.len {
				m.nc.slots.proj_keep_slot_stride[slot_id]
			} else {
				-1
			}
			eprintln('[nc-mtp-desync] skip=${skips} sid=${slot_id} dsa_kv_len=${kv_len} mtp_dsa_kv_len=${base_pos} pending_valid=${pend_valid} pending_pos=${pend_pos} draft_mode=${m.cfg.draft_mode} verify_stride=${v_stride} proj_keep_stride=${pk_stride} coprune_reused=${m.nc.telemetry.mtp_coprune_reused} treewy_branch=${m.nc.telemetry.treewy_last_used_branch}')
		}
		return []u32{}
	}
	eff_depth := if base_pos + depth > m.nc.dsa.dsa_kv_cap {
		m.nc.dsa.dsa_kv_cap - base_pos
	} else {
		depth
	}
	if eff_depth <= 0 {
		return []u32{}
	}
	m.ensure_nemochonk_dsa_slot_cap(slot_id, base_pos + eff_depth - 1)!
	if m.can_use_nemochonk_mtp_graph(slot_id, base_pos, eff_depth) {
		return m.propose_nemochonk_mtp_draft_graphed(next_tok, eff_depth, slot_id, base_pos)!
	}
	if m.nc.feat.mtp_coprune_enabled {
		m.nc.feat.mtp_coprune_window.clear()
	}
	mut out := []u32{cap: eff_depth}
	mut cur_tok := i32(next_tok)
	for step := 0; step < eff_depth; step++ {
		cur_pos := base_pos + step
		if cur_pos >= m.nc.dsa.dsa_kv_cap {
			break
		}
		m.ensure_nemochonk_dsa_slot_cap(slot_id, cur_pos)!
		// Step 0 uses post-final_norm last_hidden_f16; step >= 1 feeds
		// mtp_proj_buf (pre-mtp_norm residual output) into mtp_norm_h.
		cur_hidden := if step == 0 { m.nc.scratch.last_hidden_f16 } else { m.nc.scratch.mtp_proj_buf }
		next_t := m.run_nemochonk_mtp_step(cur_hidden, cur_tok, slot_id, i32(cur_pos), m.streams.compute)!
		if next_t < 0 {
			return error('propose_nemochonk_mtp_draft: argmax returned invalid sentinel token ${next_t} (all-NaN logits at step=${step} slot=${slot_id} pos=${cur_pos})')
		}
		if step == 0 && slot_id < m.nc.dsa.mtp_dsa_kv_lens.len {
			m.nc.dsa.mtp_dsa_kv_lens[slot_id] = base_pos + 1
			if slot_id < m.nc.slots.pending_mtp_valid.len {
				m.nc.slots.pending_mtp_valid[slot_id] = false
			}
		}
		out << u32(next_t)
		cur_tok = next_t
	}
	return out
}
