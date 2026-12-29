// Bidirectional on-the-fly NemoChonk slot shrinking & idle GPU buffer reclamation.
// Frees per-slot GDP SSM/conv buffers, DSA KV/indexer/scale caches, MTP DSA caches,
// stage/verify scratch, and rebuilds device pointer tables transactionally when
// active slot capacity scales DOWN.
module nemochonk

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

fn nc_free_ptr_table_slice(mut m NemoChonkEngine, mut tables []&voidptr) {
	if tables.len == 0 {
		return
	}
	m.invalidate_nc_graphs_before_free('nc_free_ptr_table_slice') or {
		eprintln('[nemochonk] WARN: invalidate_nc_graphs_before_free failed in nc_free_ptr_table_slice: ${err}')
	}
	for p in tables {
		if p != unsafe { nil } {
			cuda.free_device(voidptr(p))
		}
	}
	tables.clear()
}

fn nc_free_ptr_table_opt(mut m NemoChonkEngine, mut p &voidptr) {
	if p == unsafe { nil } {
		return
	}
	m.invalidate_nc_graphs_before_free('nc_free_ptr_table_opt') or {
		eprintln('[nemochonk] WARN: invalidate_nc_graphs_before_free failed in nc_free_ptr_table_opt: ${err}')
	}
	cuda.free_device(voidptr(p))
	p = unsafe { nil }
}

fn nc_free_slot_proj_keep(mut m NemoChonkEngine, sid int) {
	m.invalidate_nc_graphs_before_free('nc_free_slot_proj_keep') or {
		eprintln('[nemochonk] WARN: invalidate_nc_graphs_before_free failed in nc_free_slot_proj_keep(${sid}): ${err}')
	}
	if sid < m.nc.slots.proj_keep_q.len {
		for p in m.nc.slots.proj_keep_q[sid] {
			if p != unsafe { nil } {
				cuda.free_device(p)
			}
		}
		m.nc.slots.proj_keep_q[sid].clear()
	}
	if sid < m.nc.slots.proj_keep_k.len {
		for p in m.nc.slots.proj_keep_k[sid] {
			if p != unsafe { nil } {
				cuda.free_device(p)
			}
		}
		m.nc.slots.proj_keep_k[sid].clear()
	}
	if sid < m.nc.slots.proj_keep_v.len {
		for p in m.nc.slots.proj_keep_v[sid] {
			if p != unsafe { nil } {
				cuda.free_device(p)
			}
		}
		m.nc.slots.proj_keep_v[sid].clear()
	}
	if sid < m.nc.slots.proj_keep_beta.len {
		for p in m.nc.slots.proj_keep_beta[sid] {
			if p != unsafe { nil } {
				cuda.free_device(p)
			}
		}
		m.nc.slots.proj_keep_beta[sid].clear()
	}
	if sid < m.nc.slots.proj_keep_decay.len {
		for p in m.nc.slots.proj_keep_decay[sid] {
			if p != unsafe { nil } {
				cuda.free_device(p)
			}
		}
		m.nc.slots.proj_keep_decay[sid].clear()
	}
}

// is_nemochonk_slot_idle reports whether slot sid holds zero live KV tokens and
// zero valid/pending stage, MTP, unwrite, or proj-keep buffer ownership markers.
pub fn (m &NemoChonkEngine) is_nemochonk_slot_idle(sid int) bool {
	if sid < 0 || sid >= m.nc.gdp.max_slots {
		return true
	}
	if sid < m.nc.dsa.dsa_kv_lens.len && m.nc.dsa.dsa_kv_lens[sid] > 0 {
		return false
	}
	if sid < m.nc.dsa.mtp_dsa_kv_lens.len && m.nc.dsa.mtp_dsa_kv_lens[sid] > 0 {
		return false
	}
	if sid < m.nc.slots.stage_slot_valid.len && m.nc.slots.stage_slot_valid[sid] {
		return false
	}
	if sid < m.nc.slots.pending_mtp_valid.len && m.nc.slots.pending_mtp_valid[sid] {
		return false
	}
	if sid < m.nc.feat.unwrite_slot_ready.len && m.nc.feat.unwrite_slot_ready[sid] {
		return false
	}
	if sid < m.nc.feat.unwrite_slot_m.len && m.nc.feat.unwrite_slot_m[sid] > 0 {
		return false
	}
	if sid < m.nc.slots.proj_keep_slot_cap.len && m.nc.slots.proj_keep_slot_cap[sid] > 0 {
		return false
	}
	return true
}

// clamp_nemochonk_boot_slots caps the initial active NemoChonk slot count to a
// lean warm baseline right after init_device_arenas (before load_weights /
// ensure_nc_scratch allocate per-slot GDP+DSA GPU buffers). Slots scale UP on
// demand and DOWN on idle/pressure via resize_nemochonk_slots.
pub fn (mut m NemoChonkEngine) clamp_nemochonk_boot_slots(lean_cap int) !int {
	if m.active_arch.family != .nemochonk || lean_cap <= 0 {
		return m.cfg.max_batch_size
	}
	if m.nc.gdp.max_slots > lean_cap {
		_ = m.shrink_nemochonk_slots(lean_cap)!
	}
	if m.cfg.max_batch_size > lean_cap {
		m.cfg.max_batch_size = lean_cap
	}
	return m.cfg.max_batch_size
}

// release_nemochonk_slot resets a finished slot's KV length, verify/stage,
// unwrite, and proj-keep state so subsequent shrink_nemochonk_slots calls can
// reclaim the trailing slot cleanly.
pub fn (mut m NemoChonkEngine) release_nemochonk_slot(sid int) {
	if sid < 0 || sid >= m.nc.gdp.max_slots {
		return
	}
	if sid < m.nc.dsa.dsa_kv_lens.len {
		m.nc.dsa.dsa_kv_lens[sid] = 0
	}
	if sid < m.nc.dsa.mtp_dsa_kv_lens.len {
		m.nc.dsa.mtp_dsa_kv_lens[sid] = 0
	}
	if sid < m.nc.feat.unwrite_slot_ready.len {
		m.nc.feat.unwrite_slot_ready[sid] = false
	}
	if sid < m.nc.feat.unwrite_slot_m.len {
		m.nc.feat.unwrite_slot_m[sid] = 0
	}
	m.clear_nemochonk_slot_verify_state(sid)
	if sid < m.nc.slots.proj_keep_slot_cap.len && m.nc.slots.proj_keep_slot_cap[sid] > 0 {
		if (m.device_arena == unsafe { nil } || !m.device_arena.dry_run) && cuda.is_cuda_enabled() {
			if m.streams.compute != unsafe { nil } {
				rc := cuda.stream_synchronize(m.streams.compute)
				if rc != 0 {
					eprintln('[nemochonk] WARN: stream_synchronize failed in release_nemochonk_slot(${sid}): rc=${rc}')
				}
			}
			nc_free_slot_proj_keep(mut m, sid)
		}
		m.nc.slots.proj_keep_slot_cap[sid] = 0
	}
}

struct NcShrunkPtrTables {
mut:
	has_gdp      bool
	cq           []&voidptr
	ck           []&voidptr
	cv           []&voidptr
	ss           []&voidptr
	cq_layer     &voidptr = unsafe { nil }
	ck_layer     &voidptr = unsafe { nil }
	cv_layer     &voidptr = unsafe { nil }
	ss_layer     &voidptr = unsafe { nil }
	has_dsa      bool
	dk           []&voidptr
	dv           []&voidptr
	dik          []&voidptr
	dks          []&voidptr
	dvs          []&voidptr
	diks         []&voidptr
	has_verify   bool
	vq           []&voidptr
	vk           []&voidptr
	vv           []&voidptr
	vs           []&voidptr
	vq_layer     &voidptr = unsafe { nil }
	vk_layer     &voidptr = unsafe { nil }
	vv_layer     &voidptr = unsafe { nil }
	vs_layer     &voidptr = unsafe { nil }
	has_stage    bool
	sq           []&voidptr
	sk           []&voidptr
	sv           []&voidptr
	sss          []&voidptr
	sq_layer     &voidptr = unsafe { nil }
	sk_layer     &voidptr = unsafe { nil }
	sv_layer     &voidptr = unsafe { nil }
	sss_layer    &voidptr = unsafe { nil }
	has_mtp_dsa  bool
	mk           &voidptr = unsafe { nil }
	mv           &voidptr = unsafe { nil }
	mik          &voidptr = unsafe { nil }
	mks          &voidptr = unsafe { nil }
	mvs          &voidptr = unsafe { nil }
	miks         &voidptr = unsafe { nil }
}

fn (mut t NcShrunkPtrTables) free_all(mut m NemoChonkEngine) {
	nc_free_ptr_table_slice(mut m, mut t.cq)
	nc_free_ptr_table_slice(mut m, mut t.ck)
	nc_free_ptr_table_slice(mut m, mut t.cv)
	nc_free_ptr_table_slice(mut m, mut t.ss)
	nc_free_ptr_table_opt(mut m, mut t.cq_layer)
	nc_free_ptr_table_opt(mut m, mut t.ck_layer)
	nc_free_ptr_table_opt(mut m, mut t.cv_layer)
	nc_free_ptr_table_opt(mut m, mut t.ss_layer)
	nc_free_ptr_table_slice(mut m, mut t.dk)
	nc_free_ptr_table_slice(mut m, mut t.dv)
	nc_free_ptr_table_slice(mut m, mut t.dik)
	nc_free_ptr_table_slice(mut m, mut t.dks)
	nc_free_ptr_table_slice(mut m, mut t.dvs)
	nc_free_ptr_table_slice(mut m, mut t.diks)
	nc_free_ptr_table_slice(mut m, mut t.vq)
	nc_free_ptr_table_slice(mut m, mut t.vk)
	nc_free_ptr_table_slice(mut m, mut t.vv)
	nc_free_ptr_table_slice(mut m, mut t.vs)
	nc_free_ptr_table_opt(mut m, mut t.vq_layer)
	nc_free_ptr_table_opt(mut m, mut t.vk_layer)
	nc_free_ptr_table_opt(mut m, mut t.vv_layer)
	nc_free_ptr_table_opt(mut m, mut t.vs_layer)
	nc_free_ptr_table_slice(mut m, mut t.sq)
	nc_free_ptr_table_slice(mut m, mut t.sk)
	nc_free_ptr_table_slice(mut m, mut t.sv)
	nc_free_ptr_table_slice(mut m, mut t.sss)
	nc_free_ptr_table_opt(mut m, mut t.sq_layer)
	nc_free_ptr_table_opt(mut m, mut t.sk_layer)
	nc_free_ptr_table_opt(mut m, mut t.sv_layer)
	nc_free_ptr_table_opt(mut m, mut t.sss_layer)
	nc_free_ptr_table_opt(mut m, mut t.mk)
	nc_free_ptr_table_opt(mut m, mut t.mv)
	nc_free_ptr_table_opt(mut m, mut t.mik)
	nc_free_ptr_table_opt(mut m, mut t.mks)
	nc_free_ptr_table_opt(mut m, mut t.mvs)
	nc_free_ptr_table_opt(mut m, mut t.miks)
}

// build_shrunk_ptr_tables allocates and validates every replacement device
// pointer table for eff_target slots before any old table or host array is
// mutated. On error, every newly allocated table is freed via defer.
fn (mut m NemoChonkEngine) build_shrunk_ptr_tables(eff_target int) !NcShrunkPtrTables {
	mut next := NcShrunkPtrTables{}
	mut committed := false
	defer {
		if !committed {
			next.free_all(mut m)
		}
	}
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
	if n_gdp > 0 && m.nc.gdp.d_gdp_ssm_ptrs.len > 0 && m.nc.gdp.gdp_ssm_state.len >= eff_target {
		next.has_gdp = true
		next.cq = []&voidptr{cap: n_gdp}
		next.ck = []&voidptr{cap: n_gdp}
		next.cv = []&voidptr{cap: n_gdp}
		next.ss = []&voidptr{cap: n_gdp}
		for gidx := 0; gidx < n_gdp; gidx++ {
			mut cq_tbl := []voidptr{cap: eff_target}
			mut ck_tbl := []voidptr{cap: eff_target}
			mut cv_tbl := []voidptr{cap: eff_target}
			mut ss_tbl := []voidptr{cap: eff_target}
			for sid := 0; sid < eff_target; sid++ {
				cq_tbl << m.nc.gdp.gdp_conv_q[sid][gidx]
				ck_tbl << m.nc.gdp.gdp_conv_k[sid][gidx]
				cv_tbl << m.nc.gdp.gdp_conv_v[sid][gidx]
				ss_tbl << voidptr(m.nc.gdp.gdp_ssm_state[sid][gidx])
			}
			next.cq << nc_alloc_ptr_table(cq_tbl)!
			next.ck << nc_alloc_ptr_table(ck_tbl)!
			next.cv << nc_alloc_ptr_table(cv_tbl)!
			next.ss << nc_alloc_ptr_table(ss_tbl)!
		}
		next.cq_layer = unsafe { nc_build_outer_layer_table(next.cq)! }
		next.ck_layer = unsafe { nc_build_outer_layer_table(next.ck)! }
		next.cv_layer = unsafe { nc_build_outer_layer_table(next.cv)! }
		next.ss_layer = unsafe { nc_build_outer_layer_table(next.ss)! }
	}
	if n_dsa > 0 && m.nc.dsa.d_dsa_k_ptrs.len > 0 {
		next.has_dsa = true
		next.dk = []&voidptr{cap: n_dsa}
		next.dv = []&voidptr{cap: n_dsa}
		next.dik = []&voidptr{cap: n_dsa}
		next.dks = []&voidptr{cap: n_dsa}
		next.dvs = []&voidptr{cap: n_dsa}
		next.diks = []&voidptr{cap: n_dsa}
		for kv_idx := 0; kv_idx < n_dsa; kv_idx++ {
			mut k_tbl := []voidptr{cap: eff_target}
			mut v_tbl := []voidptr{cap: eff_target}
			mut ik_tbl := []voidptr{cap: eff_target}
			mut ks_tbl := []voidptr{cap: eff_target}
			mut vs_tbl := []voidptr{cap: eff_target}
			mut iks_tbl := []voidptr{cap: eff_target}
			for sid := 0; sid < eff_target; sid++ {
				if sid < m.nc.dsa.dsa_k_cache.len && kv_idx < m.nc.dsa.dsa_k_cache[sid].len {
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
			next.dk << nc_alloc_ptr_table(k_tbl)!
			next.dv << nc_alloc_ptr_table(v_tbl)!
			next.dik << nc_alloc_ptr_table(ik_tbl)!
			next.dks << nc_alloc_ptr_table(ks_tbl)!
			next.dvs << nc_alloc_ptr_table(vs_tbl)!
			next.diks << nc_alloc_ptr_table(iks_tbl)!
		}
	}
	if n_gdp > 0 && m.nc.gdp.d_verify_gdp_conv_q_ptrs.len > 0 {
		next.has_verify = true
		total_ptrs := eff_target * 8
		next.vq = []&voidptr{cap: n_gdp}
		next.vk = []&voidptr{cap: n_gdp}
		next.vv = []&voidptr{cap: n_gdp}
		next.vs = []&voidptr{cap: n_gdp}
		for gidx := 0; gidx < n_gdp; gidx++ {
			mut vq_tbl := []voidptr{cap: total_ptrs}
			mut vk_tbl := []voidptr{cap: total_ptrs}
			mut vv_tbl := []voidptr{cap: total_ptrs}
			mut vs_tbl := []voidptr{cap: total_ptrs}
			for sid := 0; sid < eff_target; sid++ {
				if sid < m.nc.slots.verify_slot_allocated.len && m.nc.slots.verify_slot_allocated[sid]
					&& sid < m.nc.slots.verify_gdp_conv_q.len && m.nc.slots.verify_gdp_conv_q[sid].len >= 8 {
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
			next.vq << nc_alloc_ptr_table(vq_tbl)!
			next.vk << nc_alloc_ptr_table(vk_tbl)!
			next.vv << nc_alloc_ptr_table(vv_tbl)!
			next.vs << nc_alloc_ptr_table(vs_tbl)!
		}
		next.vq_layer = unsafe { nc_build_outer_layer_table(next.vq)! }
		next.vk_layer = unsafe { nc_build_outer_layer_table(next.vk)! }
		next.vv_layer = unsafe { nc_build_outer_layer_table(next.vv)! }
		next.vs_layer = unsafe { nc_build_outer_layer_table(next.vs)! }
	}
	if n_gdp > 0 && m.nc.gdp.d_stage_gdp_conv_q_ptrs.len > 0 {
		next.has_stage = true
		next.sq = []&voidptr{cap: n_gdp}
		next.sk = []&voidptr{cap: n_gdp}
		next.sv = []&voidptr{cap: n_gdp}
		next.sss = []&voidptr{cap: n_gdp}
		for gidx := 0; gidx < n_gdp; gidx++ {
			mut sq_tbl := []voidptr{cap: eff_target}
			mut sk_tbl := []voidptr{cap: eff_target}
			mut sv_tbl := []voidptr{cap: eff_target}
			mut ss_tbl := []voidptr{cap: eff_target}
			for sid := 0; sid < eff_target; sid++ {
				if sid < m.nc.slots.stage_slot_allocated.len && m.nc.slots.stage_slot_allocated[sid]
					&& sid < m.nc.slots.stage_gdp_ssm_state.len
					&& gidx < m.nc.slots.stage_gdp_ssm_state[sid].len {
					sq_tbl << m.nc.slots.stage_gdp_conv_q[sid][gidx]
					sk_tbl << m.nc.slots.stage_gdp_conv_k[sid][gidx]
					sv_tbl << m.nc.slots.stage_gdp_conv_v[sid][gidx]
					ss_tbl << voidptr(m.nc.slots.stage_gdp_ssm_state[sid][gidx])
				} else {
					sq_tbl << voidptr(unsafe { nil })
					sk_tbl << voidptr(unsafe { nil })
					sv_tbl << voidptr(unsafe { nil })
					ss_tbl << voidptr(unsafe { nil })
				}
			}
			next.sq << nc_alloc_ptr_table(sq_tbl)!
			next.sk << nc_alloc_ptr_table(sk_tbl)!
			next.sv << nc_alloc_ptr_table(sv_tbl)!
			next.sss << nc_alloc_ptr_table(ss_tbl)!
		}
		if m.nc.gdp.d_stage_gdp_conv_q_layer_ptrs != unsafe { nil }
			|| m.nc.gdp.d_stage_gdp_conv_k_layer_ptrs != unsafe { nil }
			|| m.nc.gdp.d_stage_gdp_conv_v_layer_ptrs != unsafe { nil }
			|| m.nc.gdp.d_stage_gdp_ssm_layer_ptrs != unsafe { nil } {
			next.sq_layer = unsafe { nc_build_outer_layer_table(next.sq)! }
			next.sk_layer = unsafe { nc_build_outer_layer_table(next.sk)! }
			next.sv_layer = unsafe { nc_build_outer_layer_table(next.sv)! }
			next.sss_layer = unsafe { nc_build_outer_layer_table(next.sss)! }
		}
	}
	if m.nc.dsa.d_mtp_dsa_k_ptrs != unsafe { nil } {
		next.has_mtp_dsa = true
		mut k_tbl := []voidptr{cap: eff_target}
		mut v_tbl := []voidptr{cap: eff_target}
		mut ik_tbl := []voidptr{cap: eff_target}
		mut ks_tbl := []voidptr{cap: eff_target}
		mut vs_tbl := []voidptr{cap: eff_target}
		mut iks_tbl := []voidptr{cap: eff_target}
		for sid := 0; sid < eff_target; sid++ {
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
		next.mk = nc_alloc_ptr_table(k_tbl)!
		next.mv = nc_alloc_ptr_table(v_tbl)!
		next.mik = nc_alloc_ptr_table(ik_tbl)!
		next.mks = nc_alloc_ptr_table(ks_tbl)!
		next.mvs = nc_alloc_ptr_table(vs_tbl)!
		next.miks = nc_alloc_ptr_table(iks_tbl)!
	}
	committed = true
	return next
}

fn (mut m NemoChonkEngine) commit_shrunk_ptr_tables(next NcShrunkPtrTables) {
	if next.has_gdp {
		nc_free_ptr_table_slice(mut m, mut m.nc.gdp.d_gdp_conv_q_ptrs)
		nc_free_ptr_table_slice(mut m, mut m.nc.gdp.d_gdp_conv_k_ptrs)
		nc_free_ptr_table_slice(mut m, mut m.nc.gdp.d_gdp_conv_v_ptrs)
		nc_free_ptr_table_slice(mut m, mut m.nc.gdp.d_gdp_ssm_ptrs)
		nc_free_ptr_table_ref(&m.nc.gdp.d_gdp_conv_q_layer_ptrs)
		nc_free_ptr_table_ref(&m.nc.gdp.d_gdp_conv_k_layer_ptrs)
		nc_free_ptr_table_ref(&m.nc.gdp.d_gdp_conv_v_layer_ptrs)
		nc_free_ptr_table_ref(&m.nc.gdp.d_gdp_ssm_layer_ptrs)
		m.nc.gdp.d_gdp_conv_q_ptrs = next.cq
		m.nc.gdp.d_gdp_conv_k_ptrs = next.ck
		m.nc.gdp.d_gdp_conv_v_ptrs = next.cv
		m.nc.gdp.d_gdp_ssm_ptrs = next.ss
		m.nc.gdp.d_gdp_conv_q_layer_ptrs = next.cq_layer
		m.nc.gdp.d_gdp_conv_k_layer_ptrs = next.ck_layer
		m.nc.gdp.d_gdp_conv_v_layer_ptrs = next.cv_layer
		m.nc.gdp.d_gdp_ssm_layer_ptrs = next.ss_layer
	}
	if next.has_dsa {
		nc_free_ptr_table_slice(mut m, mut m.nc.dsa.d_dsa_k_ptrs)
		nc_free_ptr_table_slice(mut m, mut m.nc.dsa.d_dsa_v_ptrs)
		nc_free_ptr_table_slice(mut m, mut m.nc.dsa.d_dsa_idx_k_ptrs)
		nc_free_ptr_table_slice(mut m, mut m.nc.dsa.d_dsa_k_scale_ptrs)
		nc_free_ptr_table_slice(mut m, mut m.nc.dsa.d_dsa_v_scale_ptrs)
		nc_free_ptr_table_slice(mut m, mut m.nc.dsa.d_dsa_idx_k_scale_ptrs)
		m.nc.dsa.d_dsa_k_ptrs = next.dk
		m.nc.dsa.d_dsa_v_ptrs = next.dv
		m.nc.dsa.d_dsa_idx_k_ptrs = next.dik
		m.nc.dsa.d_dsa_k_scale_ptrs = next.dks
		m.nc.dsa.d_dsa_v_scale_ptrs = next.dvs
		m.nc.dsa.d_dsa_idx_k_scale_ptrs = next.diks
	}
	if next.has_verify {
		nc_free_ptr_table_slice(mut m, mut m.nc.gdp.d_verify_gdp_conv_q_ptrs)
		nc_free_ptr_table_slice(mut m, mut m.nc.gdp.d_verify_gdp_conv_k_ptrs)
		nc_free_ptr_table_slice(mut m, mut m.nc.gdp.d_verify_gdp_conv_v_ptrs)
		nc_free_ptr_table_slice(mut m, mut m.nc.gdp.d_verify_gdp_ssm_ptrs)
		nc_free_ptr_table_ref(&m.nc.gdp.d_verify_gdp_conv_q_layer_ptrs)
		nc_free_ptr_table_ref(&m.nc.gdp.d_verify_gdp_conv_k_layer_ptrs)
		nc_free_ptr_table_ref(&m.nc.gdp.d_verify_gdp_conv_v_layer_ptrs)
		nc_free_ptr_table_ref(&m.nc.gdp.d_verify_gdp_ssm_layer_ptrs)
		m.nc.gdp.d_verify_gdp_conv_q_ptrs = next.vq
		m.nc.gdp.d_verify_gdp_conv_k_ptrs = next.vk
		m.nc.gdp.d_verify_gdp_conv_v_ptrs = next.vv
		m.nc.gdp.d_verify_gdp_ssm_ptrs = next.vs
		m.nc.gdp.d_verify_gdp_conv_q_layer_ptrs = next.vq_layer
		m.nc.gdp.d_verify_gdp_conv_k_layer_ptrs = next.vk_layer
		m.nc.gdp.d_verify_gdp_conv_v_layer_ptrs = next.vv_layer
		m.nc.gdp.d_verify_gdp_ssm_layer_ptrs = next.vs_layer
	}
	if next.has_stage {
		nc_free_ptr_table_slice(mut m, mut m.nc.gdp.d_stage_gdp_conv_q_ptrs)
		nc_free_ptr_table_slice(mut m, mut m.nc.gdp.d_stage_gdp_conv_k_ptrs)
		nc_free_ptr_table_slice(mut m, mut m.nc.gdp.d_stage_gdp_conv_v_ptrs)
		nc_free_ptr_table_slice(mut m, mut m.nc.gdp.d_stage_gdp_ssm_ptrs)
		m.nc.gdp.d_stage_gdp_conv_q_ptrs = next.sq
		m.nc.gdp.d_stage_gdp_conv_k_ptrs = next.sk
		m.nc.gdp.d_stage_gdp_conv_v_ptrs = next.sv
		m.nc.gdp.d_stage_gdp_ssm_ptrs = next.sss
		if next.sq_layer != unsafe { nil } || next.sk_layer != unsafe { nil }
			|| next.sv_layer != unsafe { nil } || next.sss_layer != unsafe { nil } {
			nc_free_ptr_table_ref(&m.nc.gdp.d_stage_gdp_conv_q_layer_ptrs)
			nc_free_ptr_table_ref(&m.nc.gdp.d_stage_gdp_conv_k_layer_ptrs)
			nc_free_ptr_table_ref(&m.nc.gdp.d_stage_gdp_conv_v_layer_ptrs)
			nc_free_ptr_table_ref(&m.nc.gdp.d_stage_gdp_ssm_layer_ptrs)
			m.nc.gdp.d_stage_gdp_conv_q_layer_ptrs = next.sq_layer
			m.nc.gdp.d_stage_gdp_conv_k_layer_ptrs = next.sk_layer
			m.nc.gdp.d_stage_gdp_conv_v_layer_ptrs = next.sv_layer
			m.nc.gdp.d_stage_gdp_ssm_layer_ptrs = next.sss_layer
		}
	}
	if next.has_mtp_dsa {
		nc_free_ptr_table_ref(&m.nc.dsa.d_mtp_dsa_k_ptrs)
		nc_free_ptr_table_ref(&m.nc.dsa.d_mtp_dsa_v_ptrs)
		nc_free_ptr_table_ref(&m.nc.dsa.d_mtp_dsa_idx_k_ptrs)
		nc_free_ptr_table_ref(&m.nc.dsa.d_mtp_dsa_k_scale_ptrs)
		nc_free_ptr_table_ref(&m.nc.dsa.d_mtp_dsa_v_scale_ptrs)
		nc_free_ptr_table_ref(&m.nc.dsa.d_mtp_dsa_idx_k_scale_ptrs)
		m.nc.dsa.d_mtp_dsa_k_ptrs = next.mk
		m.nc.dsa.d_mtp_dsa_v_ptrs = next.mv
		m.nc.dsa.d_mtp_dsa_idx_k_ptrs = next.mik
		m.nc.dsa.d_mtp_dsa_k_scale_ptrs = next.mks
		m.nc.dsa.d_mtp_dsa_v_scale_ptrs = next.mvs
		m.nc.dsa.d_mtp_dsa_idx_k_scale_ptrs = next.miks
	}
}

fn (mut m NemoChonkEngine) free_trailing_slot_buffers(eff_target int, old_max int) {
	m.invalidate_nc_graphs_before_free('free_trailing_slot_buffers') or {
		eprintln('[nemochonk] WARN: invalidate_nc_graphs_before_free failed in free_trailing_slot_buffers: ${err}')
	}
	for sid := eff_target; sid < old_max; sid++ {
		if sid < m.nc.gdp.gdp_conv_q.len {
			for p in m.nc.gdp.gdp_conv_q[sid] {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		if sid < m.nc.gdp.gdp_conv_k.len {
			for p in m.nc.gdp.gdp_conv_k[sid] {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		if sid < m.nc.gdp.gdp_conv_v.len {
			for p in m.nc.gdp.gdp_conv_v[sid] {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		if sid < m.nc.gdp.gdp_ssm_state.len && m.nc.gdp.gdp_ssm_state[sid].len > 0 {
			slab_base := voidptr(m.nc.gdp.gdp_ssm_state[sid][0])
			if nc_remove_owned_ptr(mut m.nc.weights.owned_dev_ptrs, slab_base) {
				cuda.free_device(slab_base)
			} else {
				for p in m.nc.gdp.gdp_ssm_state[sid] {
					if p != unsafe { nil } {
						cuda.free_device(voidptr(p))
					}
				}
			}
		}
		if sid < m.nc.dsa.dsa_k_cache.len {
			for p in m.nc.dsa.dsa_k_cache[sid] {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		if sid < m.nc.dsa.dsa_v_cache.len {
			for p in m.nc.dsa.dsa_v_cache[sid] {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		if sid < m.nc.dsa.dsa_idx_k_cache.len {
			for p in m.nc.dsa.dsa_idx_k_cache[sid] {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		if sid < m.nc.dsa.dsa_k_scale.len {
			for p in m.nc.dsa.dsa_k_scale[sid] {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		if sid < m.nc.dsa.dsa_v_scale.len {
			for p in m.nc.dsa.dsa_v_scale[sid] {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		if sid < m.nc.dsa.dsa_idx_k_scale.len {
			for p in m.nc.dsa.dsa_idx_k_scale[sid] {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		if sid < m.nc.dsa.mtp_dsa_k_cache.len && m.nc.dsa.mtp_dsa_k_cache[sid] != unsafe { nil } {
			cuda.free_device(m.nc.dsa.mtp_dsa_k_cache[sid])
		}
		if sid < m.nc.dsa.mtp_dsa_v_cache.len && m.nc.dsa.mtp_dsa_v_cache[sid] != unsafe { nil } {
			cuda.free_device(m.nc.dsa.mtp_dsa_v_cache[sid])
		}
		if sid < m.nc.dsa.mtp_dsa_idx_k_cache.len && m.nc.dsa.mtp_dsa_idx_k_cache[sid] != unsafe { nil } {
			cuda.free_device(m.nc.dsa.mtp_dsa_idx_k_cache[sid])
		}
		if sid < m.nc.dsa.mtp_dsa_k_scale.len && m.nc.dsa.mtp_dsa_k_scale[sid] != unsafe { nil } {
			cuda.free_device(m.nc.dsa.mtp_dsa_k_scale[sid])
		}
		if sid < m.nc.dsa.mtp_dsa_v_scale.len && m.nc.dsa.mtp_dsa_v_scale[sid] != unsafe { nil } {
			cuda.free_device(m.nc.dsa.mtp_dsa_v_scale[sid])
		}
		if sid < m.nc.dsa.mtp_dsa_idx_k_scale.len && m.nc.dsa.mtp_dsa_idx_k_scale[sid] != unsafe { nil } {
			cuda.free_device(m.nc.dsa.mtp_dsa_idx_k_scale[sid])
		}
		if sid < m.nc.slots.stage_gdp_conv_q.len {
			for p in m.nc.slots.stage_gdp_conv_q[sid] {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		if sid < m.nc.slots.stage_gdp_conv_k.len {
			for p in m.nc.slots.stage_gdp_conv_k[sid] {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		if sid < m.nc.slots.stage_gdp_conv_v.len {
			for p in m.nc.slots.stage_gdp_conv_v[sid] {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		if sid < m.nc.slots.stage_gdp_ssm_state.len {
			for p in m.nc.slots.stage_gdp_ssm_state[sid] {
				if p != unsafe { nil } {
					cuda.free_device(voidptr(p))
				}
			}
		}
		if sid < m.nc.slots.verify_gdp_conv_q.len {
			for step_arr in m.nc.slots.verify_gdp_conv_q[sid] {
				for p in step_arr {
					if p != unsafe { nil } {
						cuda.free_device(p)
					}
				}
			}
		}
		if sid < m.nc.slots.verify_gdp_conv_k.len {
			for step_arr in m.nc.slots.verify_gdp_conv_k[sid] {
				for p in step_arr {
					if p != unsafe { nil } {
						cuda.free_device(p)
					}
				}
			}
		}
		if sid < m.nc.slots.verify_gdp_conv_v.len {
			for step_arr in m.nc.slots.verify_gdp_conv_v[sid] {
				for p in step_arr {
					if p != unsafe { nil } {
						cuda.free_device(p)
					}
				}
			}
		}
		if sid < m.nc.slots.verify_gdp_ssm_state.len {
			for step_arr in m.nc.slots.verify_gdp_ssm_state[sid] {
				for p in step_arr {
					if p != unsafe { nil } {
						cuda.free_device(voidptr(p))
					}
				}
			}
		}
		if sid < m.nc.slots.verify_hidden_f16.len && m.nc.slots.verify_hidden_f16[sid] != unsafe { nil } {
			cuda.free_device(m.nc.slots.verify_hidden_f16[sid])
		}
		if sid < m.nc.slots.verify_hidden_large_f16.len
			&& m.nc.slots.verify_hidden_large_f16[sid] != unsafe { nil } {
			cuda.free_device(m.nc.slots.verify_hidden_large_f16[sid])
		}
		if sid < m.nc.slots.pending_mtp_h.len && m.nc.slots.pending_mtp_h[sid] != unsafe { nil } {
			cuda.free_device(m.nc.slots.pending_mtp_h[sid])
		}
		m.clear_nemochonk_proj_keep_slot(sid)
		nc_free_slot_proj_keep(mut m, sid)
		if sid < m.nc.feat.unwrite_u_log.len {
			for p in m.nc.feat.unwrite_u_log[sid] {
				if p != unsafe { nil } {
					cuda.free_device(voidptr(p))
				}
			}
		}
		if sid < m.nc.feat.unwrite_k_log.len {
			for p in m.nc.feat.unwrite_k_log[sid] {
				if p != unsafe { nil } {
					cuda.free_device(voidptr(p))
				}
			}
		}
		if sid < m.nc.feat.unwrite_gamma_log.len {
			for p in m.nc.feat.unwrite_gamma_log[sid] {
				if p != unsafe { nil } {
					cuda.free_device(voidptr(p))
				}
			}
		}
		if sid < m.nc.feat.unwrite_fallback_flags.len {
			for p in m.nc.feat.unwrite_fallback_flags[sid] {
				if p != unsafe { nil } {
					cuda.free_device(voidptr(p))
				}
			}
		}
	}
}

fn (mut m NemoChonkEngine) truncate_nc_slot_arrays(eff_target int) {
	if m.nc.gdp.gdp_conv_q.len > eff_target {
		m.nc.gdp.gdp_conv_q = m.nc.gdp.gdp_conv_q[..eff_target].clone()
	}
	if m.nc.gdp.gdp_conv_k.len > eff_target {
		m.nc.gdp.gdp_conv_k = m.nc.gdp.gdp_conv_k[..eff_target].clone()
	}
	if m.nc.gdp.gdp_conv_v.len > eff_target {
		m.nc.gdp.gdp_conv_v = m.nc.gdp.gdp_conv_v[..eff_target].clone()
	}
	if m.nc.gdp.gdp_ssm_state.len > eff_target {
		m.nc.gdp.gdp_ssm_state = m.nc.gdp.gdp_ssm_state[..eff_target].clone()
	}
	if m.nc.dsa.dsa_kv_lens.len > eff_target {
		m.nc.dsa.dsa_kv_lens = m.nc.dsa.dsa_kv_lens[..eff_target].clone()
	}
	if m.nc.dsa.dsa_slot_caps.len > eff_target {
		m.nc.dsa.dsa_slot_caps = m.nc.dsa.dsa_slot_caps[..eff_target].clone()
	}
	if m.nc.dsa.dsa_k_cache.len > eff_target {
		m.nc.dsa.dsa_k_cache = m.nc.dsa.dsa_k_cache[..eff_target].clone()
	}
	if m.nc.dsa.dsa_v_cache.len > eff_target {
		m.nc.dsa.dsa_v_cache = m.nc.dsa.dsa_v_cache[..eff_target].clone()
	}
	if m.nc.dsa.dsa_idx_k_cache.len > eff_target {
		m.nc.dsa.dsa_idx_k_cache = m.nc.dsa.dsa_idx_k_cache[..eff_target].clone()
	}
	if m.nc.dsa.dsa_k_scale.len > eff_target {
		m.nc.dsa.dsa_k_scale = m.nc.dsa.dsa_k_scale[..eff_target].clone()
	}
	if m.nc.dsa.dsa_v_scale.len > eff_target {
		m.nc.dsa.dsa_v_scale = m.nc.dsa.dsa_v_scale[..eff_target].clone()
	}
	if m.nc.dsa.dsa_idx_k_scale.len > eff_target {
		m.nc.dsa.dsa_idx_k_scale = m.nc.dsa.dsa_idx_k_scale[..eff_target].clone()
	}
	if m.nc.dsa.mtp_dsa_kv_lens.len > eff_target {
		m.nc.dsa.mtp_dsa_kv_lens = m.nc.dsa.mtp_dsa_kv_lens[..eff_target].clone()
	}
	if m.nc.slots.saved_mtp_dsa_kv_lens.len > eff_target {
		m.nc.slots.saved_mtp_dsa_kv_lens = m.nc.slots.saved_mtp_dsa_kv_lens[..eff_target].clone()
	}
	if m.nc.dsa.mtp_dsa_slot_caps.len > eff_target {
		m.nc.dsa.mtp_dsa_slot_caps = m.nc.dsa.mtp_dsa_slot_caps[..eff_target].clone()
	}
	if m.nc.dsa.mtp_dsa_k_cache.len > eff_target {
		m.nc.dsa.mtp_dsa_k_cache = m.nc.dsa.mtp_dsa_k_cache[..eff_target].clone()
	}
	if m.nc.dsa.mtp_dsa_v_cache.len > eff_target {
		m.nc.dsa.mtp_dsa_v_cache = m.nc.dsa.mtp_dsa_v_cache[..eff_target].clone()
	}
	if m.nc.dsa.mtp_dsa_idx_k_cache.len > eff_target {
		m.nc.dsa.mtp_dsa_idx_k_cache = m.nc.dsa.mtp_dsa_idx_k_cache[..eff_target].clone()
	}
	if m.nc.dsa.mtp_dsa_k_scale.len > eff_target {
		m.nc.dsa.mtp_dsa_k_scale = m.nc.dsa.mtp_dsa_k_scale[..eff_target].clone()
	}
	if m.nc.dsa.mtp_dsa_v_scale.len > eff_target {
		m.nc.dsa.mtp_dsa_v_scale = m.nc.dsa.mtp_dsa_v_scale[..eff_target].clone()
	}
	if m.nc.dsa.mtp_dsa_idx_k_scale.len > eff_target {
		m.nc.dsa.mtp_dsa_idx_k_scale = m.nc.dsa.mtp_dsa_idx_k_scale[..eff_target].clone()
	}
	if m.nc.slots.stage_gdp_conv_q.len > eff_target {
		m.nc.slots.stage_gdp_conv_q = m.nc.slots.stage_gdp_conv_q[..eff_target].clone()
	}
	if m.nc.slots.stage_gdp_conv_k.len > eff_target {
		m.nc.slots.stage_gdp_conv_k = m.nc.slots.stage_gdp_conv_k[..eff_target].clone()
	}
	if m.nc.slots.stage_gdp_conv_v.len > eff_target {
		m.nc.slots.stage_gdp_conv_v = m.nc.slots.stage_gdp_conv_v[..eff_target].clone()
	}
	if m.nc.slots.stage_gdp_ssm_state.len > eff_target {
		m.nc.slots.stage_gdp_ssm_state = m.nc.slots.stage_gdp_ssm_state[..eff_target].clone()
	}
	if m.nc.slots.saved_dsa_kv_lens.len > eff_target {
		m.nc.slots.saved_dsa_kv_lens = m.nc.slots.saved_dsa_kv_lens[..eff_target].clone()
	}
	if m.nc.slots.stage_slot_allocated.len > eff_target {
		m.nc.slots.stage_slot_allocated = m.nc.slots.stage_slot_allocated[..eff_target].clone()
	}
	if m.nc.slots.stage_slot_valid.len > eff_target {
		m.nc.slots.stage_slot_valid = m.nc.slots.stage_slot_valid[..eff_target].clone()
	}
	if m.nc.slots.verify_gdp_conv_q.len > eff_target {
		m.nc.slots.verify_gdp_conv_q = m.nc.slots.verify_gdp_conv_q[..eff_target].clone()
	}
	if m.nc.slots.verify_gdp_conv_k.len > eff_target {
		m.nc.slots.verify_gdp_conv_k = m.nc.slots.verify_gdp_conv_k[..eff_target].clone()
	}
	if m.nc.slots.verify_gdp_conv_v.len > eff_target {
		m.nc.slots.verify_gdp_conv_v = m.nc.slots.verify_gdp_conv_v[..eff_target].clone()
	}
	if m.nc.slots.verify_gdp_ssm_state.len > eff_target {
		m.nc.slots.verify_gdp_ssm_state = m.nc.slots.verify_gdp_ssm_state[..eff_target].clone()
	}
	if m.nc.slots.verify_hidden_f16.len > eff_target {
		m.nc.slots.verify_hidden_f16 = m.nc.slots.verify_hidden_f16[..eff_target].clone()
	}
	if m.nc.slots.verify_hidden_caps.len > eff_target {
		m.nc.slots.verify_hidden_caps = m.nc.slots.verify_hidden_caps[..eff_target].clone()
	}
	if m.nc.slots.verify_hidden_large_f16.len > eff_target {
		m.nc.slots.verify_hidden_large_f16 = m.nc.slots.verify_hidden_large_f16[..eff_target].clone()
	}
	if m.nc.slots.verify_slot_allocated.len > eff_target {
		m.nc.slots.verify_slot_allocated = m.nc.slots.verify_slot_allocated[..eff_target].clone()
	}
	if m.nc.slots.verify_slot_stride.len > eff_target {
		m.nc.slots.verify_slot_stride = m.nc.slots.verify_slot_stride[..eff_target].clone()
	}
	if m.nc.slots.verify_slot_toks.len > eff_target {
		m.nc.slots.verify_slot_toks = m.nc.slots.verify_slot_toks[..eff_target].clone()
	}
	if m.nc.slots.pending_mtp_h.len > eff_target {
		m.nc.slots.pending_mtp_h = m.nc.slots.pending_mtp_h[..eff_target].clone()
	}
	if m.nc.slots.pending_mtp_valid.len > eff_target {
		m.nc.slots.pending_mtp_valid = m.nc.slots.pending_mtp_valid[..eff_target].clone()
	}
	if m.nc.slots.pending_mtp_pos.len > eff_target {
		m.nc.slots.pending_mtp_pos = m.nc.slots.pending_mtp_pos[..eff_target].clone()
	}
	if m.nc.slots.proj_keep_q.len > eff_target {
		m.nc.slots.proj_keep_q = m.nc.slots.proj_keep_q[..eff_target].clone()
	}
	if m.nc.slots.proj_keep_k.len > eff_target {
		m.nc.slots.proj_keep_k = m.nc.slots.proj_keep_k[..eff_target].clone()
	}
	if m.nc.slots.proj_keep_v.len > eff_target {
		m.nc.slots.proj_keep_v = m.nc.slots.proj_keep_v[..eff_target].clone()
	}
	if m.nc.slots.proj_keep_beta.len > eff_target {
		m.nc.slots.proj_keep_beta = m.nc.slots.proj_keep_beta[..eff_target].clone()
	}
	if m.nc.slots.proj_keep_decay.len > eff_target {
		m.nc.slots.proj_keep_decay = m.nc.slots.proj_keep_decay[..eff_target].clone()
	}
	if m.nc.slots.proj_keep_slot_stride.len > eff_target {
		m.nc.slots.proj_keep_slot_stride = m.nc.slots.proj_keep_slot_stride[..eff_target].clone()
	}
	if m.nc.slots.proj_keep_slot_cap.len > eff_target {
		m.nc.slots.proj_keep_slot_cap = m.nc.slots.proj_keep_slot_cap[..eff_target].clone()
	}
	if m.nc.feat.unwrite_u_log.len > eff_target {
		m.nc.feat.unwrite_u_log = m.nc.feat.unwrite_u_log[..eff_target].clone()
	}
	if m.nc.feat.unwrite_k_log.len > eff_target {
		m.nc.feat.unwrite_k_log = m.nc.feat.unwrite_k_log[..eff_target].clone()
	}
	if m.nc.feat.unwrite_gamma_log.len > eff_target {
		m.nc.feat.unwrite_gamma_log = m.nc.feat.unwrite_gamma_log[..eff_target].clone()
	}
	if m.nc.feat.unwrite_fallback_flags.len > eff_target {
		m.nc.feat.unwrite_fallback_flags = m.nc.feat.unwrite_fallback_flags[..eff_target].clone()
	}
	if m.nc.feat.unwrite_slot_m.len > eff_target {
		m.nc.feat.unwrite_slot_m = m.nc.feat.unwrite_slot_m[..eff_target].clone()
	}
	if m.nc.feat.unwrite_slot_ready.len > eff_target {
		m.nc.feat.unwrite_slot_ready = m.nc.feat.unwrite_slot_ready[..eff_target].clone()
	}
}

// shrink_nemochonk_slots reclaims idle trailing NemoChonk slots above
// target_slots, transactionally rebuilding device pointer tables before freeing
// trailing GPU buffers and truncating host slot arrays. Never shrinks below 1
// or below the highest non-idle slot as reported by is_nemochonk_slot_idle.
// Returns the resulting m.nc.gdp.max_slots.
pub fn (mut m NemoChonkEngine) shrink_nemochonk_slots(target_slots int) !int {
	if target_slots <= 0 {
		return error('shrink_nemochonk_slots: invalid target_slots=${target_slots}')
	}
	if m.nc.gdp.max_slots <= 0 || target_slots >= m.nc.gdp.max_slots {
		return m.nc.gdp.max_slots
	}
	mut highest_live := 0
	for sid := 0; sid < m.nc.gdp.max_slots; sid++ {
		if !m.is_nemochonk_slot_idle(sid) && sid > highest_live {
			highest_live = sid
		}
	}
	eff_target := if target_slots > highest_live + 1 {
		target_slots
	} else {
		highest_live + 1
	}
	if eff_target >= m.nc.gdp.max_slots {
		return m.nc.gdp.max_slots
	}

	old_max := m.nc.gdp.max_slots
	use_cuda := (m.device_arena == unsafe { nil } || !m.device_arena.dry_run) && cuda.is_cuda_enabled()
	if use_cuda {
		if m.streams.compute != unsafe { nil } {
			nc_check(cuda.stream_synchronize(m.streams.compute), 'stream_synchronize(shrink_nemochonk_slots:compute)')!
		}
		if m.streams.aux != unsafe { nil } {
			nc_check(cuda.stream_synchronize(m.streams.aux), 'stream_synchronize(shrink_nemochonk_slots:aux)')!
		}
		if m.streams.dma != unsafe { nil } {
			nc_check(cuda.stream_synchronize(m.streams.dma), 'stream_synchronize(shrink_nemochonk_slots:dma)')!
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

	// Transactionally allocate & validate every replacement pointer table before
	// freeing any old table or trailing slot buffer or mutating host arrays.
	if use_cuda {
		next_tables := m.build_shrunk_ptr_tables(eff_target)!
		m.commit_shrunk_ptr_tables(next_tables)
		m.free_trailing_slot_buffers(eff_target, old_max)
	}

	m.truncate_nc_slot_arrays(eff_target)
	m.nc.gdp.max_slots = eff_target
	m.cfg.max_batch_size = eff_target
	return eff_target
}
