// Bidirectional on-the-fly NemoChonk slot shrinking & idle GPU buffer reclamation.
// Frees per-slot GDP SSM/conv buffers, DSA KV/indexer/scale caches, MTP DSA caches,
// stage/verify scratch, and rebuilds device pointer tables when active slot capacity
// scales DOWN.
module model

import cuda

fn nc_remove_owned_ptr(mut owned []voidptr, target voidptr) bool {
	if target == unsafe { nil } {
		return false
	}
	for i := 0; i < owned.len; i++ {
		if owned[i] == target {
			owned.delete(i)
			return true
		}
	}
	return false
}

// clamp_nemochonk_boot_slots caps the initial active NemoChonk slot count to a
// lean warm baseline right after init_device_arenas (before load_weights /
// ensure_nc_scratch allocate per-slot GDP+DSA GPU buffers). Slots scale UP on
// demand and DOWN on idle/pressure via resize_nemochonk_slots.
pub fn (mut m Qwen4ExpModel) clamp_nemochonk_boot_slots(lean_cap int) !int {
	if m.active_arch.family != .nemochonk || lean_cap <= 0 {
		return m.cfg.max_batch_size
	}
	if m.nc.max_slots > lean_cap {
		_ = m.shrink_nemochonk_slots(lean_cap)!
	}
	if m.cfg.max_batch_size > lean_cap {
		m.cfg.max_batch_size = lean_cap
	}
	return m.cfg.max_batch_size
}

// shrink_nemochonk_slots reclaims idle trailing NemoChonk slots above
// target_slots, freeing their GDP/DSA/MTP/stage/verify GPU buffers and
// truncating host slot arrays. Never shrinks below 1 or below the highest slot
// with live DSA KV tokens (dsa_kv_lens[sid] > 0). Returns the resulting
// m.nc.max_slots.
pub fn (mut m Qwen4ExpModel) shrink_nemochonk_slots(target_slots int) !int {
	if target_slots <= 0 {
		return error('shrink_nemochonk_slots: invalid target_slots=${target_slots}')
	}
	if m.nc.max_slots <= 0 || target_slots >= m.nc.max_slots {
		return m.nc.max_slots
	}
	// Never reclaim a slot that still holds live KV tokens.
	mut highest_live := 0
	for sid := 0; sid < m.nc.dsa_kv_lens.len && sid < m.nc.max_slots; sid++ {
		if m.nc.dsa_kv_lens[sid] > 0 && sid > highest_live {
			highest_live = sid
		}
	}
	eff_target := if target_slots > highest_live + 1 {
		target_slots
	} else {
		highest_live + 1
	}
	if eff_target >= m.nc.max_slots {
		return m.nc.max_slots
	}

	if !m.device_arena.dry_run && cuda.is_cuda_enabled() && m.streams.compute != unsafe { nil } {
		nc_check(cuda.stream_synchronize(m.streams.compute), 'stream_synchronize(shrink_nemochonk_slots)')!
	}
	if m.nc.decode_graph_captured.len > 0 {
		m.nc.decode_graph.invalidate_captured()
		m.nc.decode_graph_captured.clear()
	}
	if m.nc.verify_graph_captured.len > 0 {
		m.nc.verify_graph.invalidate_captured()
		m.nc.verify_graph_captured.clear()
	}
	m.invalidate_nc_mtp_graph()

	old_max := m.nc.max_slots
	if !m.device_arena.dry_run && cuda.is_cuda_enabled() {
		for sid := eff_target; sid < old_max; sid++ {
			if sid < m.nc.gdp_conv_q.len {
				for p in m.nc.gdp_conv_q[sid] {
					if p != unsafe { nil } {
						cuda.free_device(p)
					}
				}
			}
			if sid < m.nc.gdp_conv_k.len {
				for p in m.nc.gdp_conv_k[sid] {
					if p != unsafe { nil } {
						cuda.free_device(p)
					}
				}
			}
			if sid < m.nc.gdp_conv_v.len {
				for p in m.nc.gdp_conv_v[sid] {
					if p != unsafe { nil } {
						cuda.free_device(p)
					}
				}
			}
			if sid < m.nc.gdp_ssm_state.len && m.nc.gdp_ssm_state[sid].len > 0 {
				slab_base := voidptr(m.nc.gdp_ssm_state[sid][0])
				if nc_remove_owned_ptr(mut m.nc.owned_dev_ptrs, slab_base) {
					cuda.free_device(slab_base)
				} else {
					for p in m.nc.gdp_ssm_state[sid] {
						if p != unsafe { nil } {
							cuda.free_device(voidptr(p))
						}
					}
				}
			}
			if sid < m.nc.dsa_k_cache.len {
				for p in m.nc.dsa_k_cache[sid] {
					if p != unsafe { nil } {
						cuda.free_device(p)
					}
				}
			}
			if sid < m.nc.dsa_v_cache.len {
				for p in m.nc.dsa_v_cache[sid] {
					if p != unsafe { nil } {
						cuda.free_device(p)
					}
				}
			}
			if sid < m.nc.dsa_idx_k_cache.len {
				for p in m.nc.dsa_idx_k_cache[sid] {
					if p != unsafe { nil } {
						cuda.free_device(p)
					}
				}
			}
			if sid < m.nc.dsa_k_scale.len {
				for p in m.nc.dsa_k_scale[sid] {
					if p != unsafe { nil } {
						cuda.free_device(p)
					}
				}
			}
			if sid < m.nc.dsa_v_scale.len {
				for p in m.nc.dsa_v_scale[sid] {
					if p != unsafe { nil } {
						cuda.free_device(p)
					}
				}
			}
			if sid < m.nc.dsa_idx_k_scale.len {
				for p in m.nc.dsa_idx_k_scale[sid] {
					if p != unsafe { nil } {
						cuda.free_device(p)
					}
				}
			}
			if sid < m.nc.mtp_dsa_k_cache.len && m.nc.mtp_dsa_k_cache[sid] != unsafe { nil } {
				cuda.free_device(m.nc.mtp_dsa_k_cache[sid])
			}
			if sid < m.nc.mtp_dsa_v_cache.len && m.nc.mtp_dsa_v_cache[sid] != unsafe { nil } {
				cuda.free_device(m.nc.mtp_dsa_v_cache[sid])
			}
			if sid < m.nc.mtp_dsa_idx_k_cache.len && m.nc.mtp_dsa_idx_k_cache[sid] != unsafe { nil } {
				cuda.free_device(m.nc.mtp_dsa_idx_k_cache[sid])
			}
			if sid < m.nc.mtp_dsa_k_scale.len && m.nc.mtp_dsa_k_scale[sid] != unsafe { nil } {
				cuda.free_device(m.nc.mtp_dsa_k_scale[sid])
			}
			if sid < m.nc.mtp_dsa_v_scale.len && m.nc.mtp_dsa_v_scale[sid] != unsafe { nil } {
				cuda.free_device(m.nc.mtp_dsa_v_scale[sid])
			}
			if sid < m.nc.mtp_dsa_idx_k_scale.len && m.nc.mtp_dsa_idx_k_scale[sid] != unsafe { nil } {
				cuda.free_device(m.nc.mtp_dsa_idx_k_scale[sid])
			}
			if sid < m.nc.stage_gdp_conv_q.len {
				for p in m.nc.stage_gdp_conv_q[sid] {
					if p != unsafe { nil } {
						cuda.free_device(p)
					}
				}
			}
			if sid < m.nc.stage_gdp_conv_k.len {
				for p in m.nc.stage_gdp_conv_k[sid] {
					if p != unsafe { nil } {
						cuda.free_device(p)
					}
				}
			}
			if sid < m.nc.stage_gdp_conv_v.len {
				for p in m.nc.stage_gdp_conv_v[sid] {
					if p != unsafe { nil } {
						cuda.free_device(p)
					}
				}
			}
			if sid < m.nc.stage_gdp_ssm_state.len {
				for p in m.nc.stage_gdp_ssm_state[sid] {
					if p != unsafe { nil } {
						cuda.free_device(voidptr(p))
					}
				}
			}
			if sid < m.nc.verify_gdp_conv_q.len {
				for step_arr in m.nc.verify_gdp_conv_q[sid] {
					for p in step_arr {
						if p != unsafe { nil } {
							cuda.free_device(p)
						}
					}
				}
			}
			if sid < m.nc.verify_gdp_conv_k.len {
				for step_arr in m.nc.verify_gdp_conv_k[sid] {
					for p in step_arr {
						if p != unsafe { nil } {
							cuda.free_device(p)
						}
					}
				}
			}
			if sid < m.nc.verify_gdp_conv_v.len {
				for step_arr in m.nc.verify_gdp_conv_v[sid] {
					for p in step_arr {
						if p != unsafe { nil } {
							cuda.free_device(p)
						}
					}
				}
			}
			if sid < m.nc.verify_gdp_ssm_state.len {
				for step_arr in m.nc.verify_gdp_ssm_state[sid] {
					for p in step_arr {
						if p != unsafe { nil } {
							cuda.free_device(voidptr(p))
						}
					}
				}
			}
			if sid < m.nc.verify_hidden_f16.len && m.nc.verify_hidden_f16[sid] != unsafe { nil } {
				cuda.free_device(m.nc.verify_hidden_f16[sid])
			}
			if sid < m.nc.verify_hidden_large_f16.len
				&& m.nc.verify_hidden_large_f16[sid] != unsafe { nil } {
				cuda.free_device(m.nc.verify_hidden_large_f16[sid])
			}
			if sid < m.nc.pending_mtp_h.len && m.nc.pending_mtp_h[sid] != unsafe { nil } {
				cuda.free_device(m.nc.pending_mtp_h[sid])
			}
			m.clear_nemochonk_proj_keep_slot(sid)
		}
	}

	if m.nc.gdp_conv_q.len > eff_target {
		m.nc.gdp_conv_q = m.nc.gdp_conv_q[..eff_target].clone()
	}
	if m.nc.gdp_conv_k.len > eff_target {
		m.nc.gdp_conv_k = m.nc.gdp_conv_k[..eff_target].clone()
	}
	if m.nc.gdp_conv_v.len > eff_target {
		m.nc.gdp_conv_v = m.nc.gdp_conv_v[..eff_target].clone()
	}
	if m.nc.gdp_ssm_state.len > eff_target {
		m.nc.gdp_ssm_state = m.nc.gdp_ssm_state[..eff_target].clone()
	}
	if m.nc.dsa_kv_lens.len > eff_target {
		m.nc.dsa_kv_lens = m.nc.dsa_kv_lens[..eff_target].clone()
	}
	if m.nc.dsa_slot_caps.len > eff_target {
		m.nc.dsa_slot_caps = m.nc.dsa_slot_caps[..eff_target].clone()
	}
	if m.nc.dsa_k_cache.len > eff_target {
		m.nc.dsa_k_cache = m.nc.dsa_k_cache[..eff_target].clone()
	}
	if m.nc.dsa_v_cache.len > eff_target {
		m.nc.dsa_v_cache = m.nc.dsa_v_cache[..eff_target].clone()
	}
	if m.nc.dsa_idx_k_cache.len > eff_target {
		m.nc.dsa_idx_k_cache = m.nc.dsa_idx_k_cache[..eff_target].clone()
	}
	if m.nc.dsa_k_scale.len > eff_target {
		m.nc.dsa_k_scale = m.nc.dsa_k_scale[..eff_target].clone()
	}
	if m.nc.dsa_v_scale.len > eff_target {
		m.nc.dsa_v_scale = m.nc.dsa_v_scale[..eff_target].clone()
	}
	if m.nc.dsa_idx_k_scale.len > eff_target {
		m.nc.dsa_idx_k_scale = m.nc.dsa_idx_k_scale[..eff_target].clone()
	}
	if m.nc.mtp_dsa_kv_lens.len > eff_target {
		m.nc.mtp_dsa_kv_lens = m.nc.mtp_dsa_kv_lens[..eff_target].clone()
	}
	if m.nc.saved_mtp_dsa_kv_lens.len > eff_target {
		m.nc.saved_mtp_dsa_kv_lens = m.nc.saved_mtp_dsa_kv_lens[..eff_target].clone()
	}
	if m.nc.mtp_dsa_slot_caps.len > eff_target {
		m.nc.mtp_dsa_slot_caps = m.nc.mtp_dsa_slot_caps[..eff_target].clone()
	}
	if m.nc.mtp_dsa_k_cache.len > eff_target {
		m.nc.mtp_dsa_k_cache = m.nc.mtp_dsa_k_cache[..eff_target].clone()
	}
	if m.nc.mtp_dsa_v_cache.len > eff_target {
		m.nc.mtp_dsa_v_cache = m.nc.mtp_dsa_v_cache[..eff_target].clone()
	}
	if m.nc.mtp_dsa_idx_k_cache.len > eff_target {
		m.nc.mtp_dsa_idx_k_cache = m.nc.mtp_dsa_idx_k_cache[..eff_target].clone()
	}
	if m.nc.mtp_dsa_k_scale.len > eff_target {
		m.nc.mtp_dsa_k_scale = m.nc.mtp_dsa_k_scale[..eff_target].clone()
	}
	if m.nc.mtp_dsa_v_scale.len > eff_target {
		m.nc.mtp_dsa_v_scale = m.nc.mtp_dsa_v_scale[..eff_target].clone()
	}
	if m.nc.mtp_dsa_idx_k_scale.len > eff_target {
		m.nc.mtp_dsa_idx_k_scale = m.nc.mtp_dsa_idx_k_scale[..eff_target].clone()
	}
	if m.nc.stage_gdp_conv_q.len > eff_target {
		m.nc.stage_gdp_conv_q = m.nc.stage_gdp_conv_q[..eff_target].clone()
	}
	if m.nc.stage_gdp_conv_k.len > eff_target {
		m.nc.stage_gdp_conv_k = m.nc.stage_gdp_conv_k[..eff_target].clone()
	}
	if m.nc.stage_gdp_conv_v.len > eff_target {
		m.nc.stage_gdp_conv_v = m.nc.stage_gdp_conv_v[..eff_target].clone()
	}
	if m.nc.stage_gdp_ssm_state.len > eff_target {
		m.nc.stage_gdp_ssm_state = m.nc.stage_gdp_ssm_state[..eff_target].clone()
	}
	if m.nc.saved_dsa_kv_lens.len > eff_target {
		m.nc.saved_dsa_kv_lens = m.nc.saved_dsa_kv_lens[..eff_target].clone()
	}
	if m.nc.stage_slot_allocated.len > eff_target {
		m.nc.stage_slot_allocated = m.nc.stage_slot_allocated[..eff_target].clone()
	}
	if m.nc.stage_slot_valid.len > eff_target {
		m.nc.stage_slot_valid = m.nc.stage_slot_valid[..eff_target].clone()
	}
	if m.nc.verify_gdp_conv_q.len > eff_target {
		m.nc.verify_gdp_conv_q = m.nc.verify_gdp_conv_q[..eff_target].clone()
	}
	if m.nc.verify_gdp_conv_k.len > eff_target {
		m.nc.verify_gdp_conv_k = m.nc.verify_gdp_conv_k[..eff_target].clone()
	}
	if m.nc.verify_gdp_conv_v.len > eff_target {
		m.nc.verify_gdp_conv_v = m.nc.verify_gdp_conv_v[..eff_target].clone()
	}
	if m.nc.verify_gdp_ssm_state.len > eff_target {
		m.nc.verify_gdp_ssm_state = m.nc.verify_gdp_ssm_state[..eff_target].clone()
	}
	if m.nc.verify_hidden_f16.len > eff_target {
		m.nc.verify_hidden_f16 = m.nc.verify_hidden_f16[..eff_target].clone()
	}
	if m.nc.verify_hidden_caps.len > eff_target {
		m.nc.verify_hidden_caps = m.nc.verify_hidden_caps[..eff_target].clone()
	}
	if m.nc.verify_hidden_large_f16.len > eff_target {
		m.nc.verify_hidden_large_f16 = m.nc.verify_hidden_large_f16[..eff_target].clone()
	}
	if m.nc.verify_slot_allocated.len > eff_target {
		m.nc.verify_slot_allocated = m.nc.verify_slot_allocated[..eff_target].clone()
	}
	if m.nc.verify_slot_stride.len > eff_target {
		m.nc.verify_slot_stride = m.nc.verify_slot_stride[..eff_target].clone()
	}
	if m.nc.verify_slot_toks.len > eff_target {
		m.nc.verify_slot_toks = m.nc.verify_slot_toks[..eff_target].clone()
	}
	if m.nc.pending_mtp_h.len > eff_target {
		m.nc.pending_mtp_h = m.nc.pending_mtp_h[..eff_target].clone()
	}
	if m.nc.pending_mtp_valid.len > eff_target {
		m.nc.pending_mtp_valid = m.nc.pending_mtp_valid[..eff_target].clone()
	}
	if m.nc.pending_mtp_pos.len > eff_target {
		m.nc.pending_mtp_pos = m.nc.pending_mtp_pos[..eff_target].clone()
	}

	m.nc.max_slots = eff_target
	m.cfg.max_batch_size = eff_target

	if !m.device_arena.dry_run && cuda.is_cuda_enabled() {
		mut n_gdp := 0
		mut n_dsa := 0
		for sp in m.manifest.cfg.layer_specs {
			if sp.has_gdp {
				n_gdp++
			}
			if sp.has_dsa {
				n_dsa++
			}
		}
		if n_gdp > 0 && m.nc.d_gdp_ssm_ptrs.len > 0 && m.nc.gdp_ssm_state.len >= eff_target {
			mut new_cq := []&voidptr{cap: n_gdp}
			mut new_ck := []&voidptr{cap: n_gdp}
			mut new_cv := []&voidptr{cap: n_gdp}
			mut new_ss := []&voidptr{cap: n_gdp}
			for gidx := 0; gidx < n_gdp; gidx++ {
				mut cq_tbl := []voidptr{cap: eff_target}
				mut ck_tbl := []voidptr{cap: eff_target}
				mut cv_tbl := []voidptr{cap: eff_target}
				mut ss_tbl := []voidptr{cap: eff_target}
				for sid := 0; sid < eff_target; sid++ {
					cq_tbl << m.nc.gdp_conv_q[sid][gidx]
					ck_tbl << m.nc.gdp_conv_k[sid][gidx]
					cv_tbl << m.nc.gdp_conv_v[sid][gidx]
					ss_tbl << voidptr(m.nc.gdp_ssm_state[sid][gidx])
				}
				new_cq << nc_alloc_ptr_table(cq_tbl)!
				new_ck << nc_alloc_ptr_table(ck_tbl)!
				new_cv << nc_alloc_ptr_table(cv_tbl)!
				new_ss << nc_alloc_ptr_table(ss_tbl)!
			}
			for p in m.nc.d_gdp_conv_q_ptrs {
				if p != unsafe { nil } {
					cuda.free_device(voidptr(p))
				}
			}
			for p in m.nc.d_gdp_conv_k_ptrs {
				if p != unsafe { nil } {
					cuda.free_device(voidptr(p))
				}
			}
			for p in m.nc.d_gdp_conv_v_ptrs {
				if p != unsafe { nil } {
					cuda.free_device(voidptr(p))
				}
			}
			for p in m.nc.d_gdp_ssm_ptrs {
				if p != unsafe { nil } {
					cuda.free_device(voidptr(p))
				}
			}
			m.nc.d_gdp_conv_q_ptrs = new_cq
			m.nc.d_gdp_conv_k_ptrs = new_ck
			m.nc.d_gdp_conv_v_ptrs = new_cv
			m.nc.d_gdp_ssm_ptrs = new_ss
			m.rebuild_nc_gdp_layer_ptrs()!
		}
		if n_dsa > 0 && m.nc.d_dsa_k_ptrs.len > 0 {
			mut new_dk := []&voidptr{cap: n_dsa}
			mut new_dv := []&voidptr{cap: n_dsa}
			mut new_dik := []&voidptr{cap: n_dsa}
			mut new_dks := []&voidptr{cap: n_dsa}
			mut new_dvs := []&voidptr{cap: n_dsa}
			mut new_diks := []&voidptr{cap: n_dsa}
			for kv_idx := 0; kv_idx < n_dsa; kv_idx++ {
				mut k_tbl := []voidptr{cap: eff_target}
				mut v_tbl := []voidptr{cap: eff_target}
				mut ik_tbl := []voidptr{cap: eff_target}
				mut ks_tbl := []voidptr{cap: eff_target}
				mut vs_tbl := []voidptr{cap: eff_target}
				mut iks_tbl := []voidptr{cap: eff_target}
				for sid := 0; sid < eff_target; sid++ {
					if sid < m.nc.dsa_k_cache.len && kv_idx < m.nc.dsa_k_cache[sid].len {
						k_tbl << m.nc.dsa_k_cache[sid][kv_idx]
						v_tbl << m.nc.dsa_v_cache[sid][kv_idx]
						ik_tbl << m.nc.dsa_idx_k_cache[sid][kv_idx]
					} else {
						k_tbl << voidptr(unsafe { nil })
						v_tbl << voidptr(unsafe { nil })
						ik_tbl << voidptr(unsafe { nil })
					}
					if sid < m.nc.dsa_k_scale.len && kv_idx < m.nc.dsa_k_scale[sid].len {
						ks_tbl << m.nc.dsa_k_scale[sid][kv_idx]
						vs_tbl << m.nc.dsa_v_scale[sid][kv_idx]
						iks_tbl << m.nc.dsa_idx_k_scale[sid][kv_idx]
					} else {
						ks_tbl << voidptr(unsafe { nil })
						vs_tbl << voidptr(unsafe { nil })
						iks_tbl << voidptr(unsafe { nil })
					}
				}
				new_dk << nc_alloc_ptr_table(k_tbl)!
				new_dv << nc_alloc_ptr_table(v_tbl)!
				new_dik << nc_alloc_ptr_table(ik_tbl)!
				new_dks << nc_alloc_ptr_table(ks_tbl)!
				new_dvs << nc_alloc_ptr_table(vs_tbl)!
				new_diks << nc_alloc_ptr_table(iks_tbl)!
			}
			for p in m.nc.d_dsa_k_ptrs {
				if p != unsafe { nil } {
					cuda.free_device(voidptr(p))
				}
			}
			for p in m.nc.d_dsa_v_ptrs {
				if p != unsafe { nil } {
					cuda.free_device(voidptr(p))
				}
			}
			for p in m.nc.d_dsa_idx_k_ptrs {
				if p != unsafe { nil } {
					cuda.free_device(voidptr(p))
				}
			}
			for p in m.nc.d_dsa_k_scale_ptrs {
				if p != unsafe { nil } {
					cuda.free_device(voidptr(p))
				}
			}
			for p in m.nc.d_dsa_v_scale_ptrs {
				if p != unsafe { nil } {
					cuda.free_device(voidptr(p))
				}
			}
			for p in m.nc.d_dsa_idx_k_scale_ptrs {
				if p != unsafe { nil } {
					cuda.free_device(voidptr(p))
				}
			}
			m.nc.d_dsa_k_ptrs = new_dk
			m.nc.d_dsa_v_ptrs = new_dv
			m.nc.d_dsa_idx_k_ptrs = new_dik
			m.nc.d_dsa_k_scale_ptrs = new_dks
			m.nc.d_dsa_v_scale_ptrs = new_dvs
			m.nc.d_dsa_idx_k_scale_ptrs = new_diks
		}
		if n_gdp > 0 && m.nc.d_stage_gdp_conv_q_ptrs.len > 0 {
			m.rebuild_nc_stage_gdp_ptrs(n_gdp)!
		}
		if m.nc.d_mtp_dsa_k_ptrs != unsafe { nil } {
			m.rebuild_nc_mtp_dsa_ptrs()!
		}
	}
	return eff_target
}
