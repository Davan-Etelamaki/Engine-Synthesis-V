// NemoChonk transactional slot-resize staging and rollback helpers.
module nemochonk

import cuda

struct NcStagedGdpSlot {
	ssm_slab voidptr
	cq       []voidptr
	ck       []voidptr
	cv       []voidptr
	ss       []&f32
}

struct NcResizeTxn {
mut:
	staged_gdp []NcStagedGdpSlot
	gdp_in     [][]&voidptr
	gdp_layers []&voidptr
	dsa_in     [][]&voidptr
	ver_in     [][]&voidptr
	ver_layers []&voidptr
	stg_in     [][]&voidptr
	stg_layers []&voidptr
	mtp_ptrs   []&voidptr
	sids       voidptr
	pos        voidptr
	meta       voidptr
	out        voidptr
	mt         voidptr
	logits     voidptr
	lh         voidptr
}

fn nc_push_ptr_group(mut dst [][]&voidptr, g []&voidptr) {
	if dst.len == 0 {
		dst = [][]&voidptr{len: g.len}
	}
	for i, p in g {
		dst[i] << p
	}
}

fn nc_free_staged_gdp_list(staged []NcStagedGdpSlot, free_fn fn (voidptr)) {
	for st in staged {
		if st.ssm_slab != unsafe { nil } {
			free_fn(st.ssm_slab)
		}
		for list in [st.cq, st.ck, st.cv] {
			for p in list {
				if p != unsafe { nil } {
					free_fn(p)
				}
			}
		}
	}
}

fn nc_free_ptr_tables_with(tables [][]&voidptr, free_fn fn (voidptr)) {
	for tbl in tables {
		for p in tbl {
			if p != unsafe { nil } {
				free_fn(voidptr(p))
			}
		}
	}
}

fn nc_free_ptr_tables(tables [][]&voidptr) {
	nc_free_ptr_tables_with(tables, cuda.free_device)
}

fn nc_free_outer_refs(refs []&&voidptr) {
	for rp in refs {
		nc_free_ptr_table_ref(rp)
	}
}

fn nc_build_outer_group(inners [][]&voidptr) ![]&voidptr {
	mut out := []&voidptr{cap: inners.len}
	for inn in inners {
		p := unsafe { nc_build_outer_layer_table(inn) } or {
			nc_free_ptr_tables([out])
			return err
		}
		out << p
	}
	return out
}

fn nc_alloc_ptr_table_group_with(tables [][]voidptr, alloc_fn fn ([]voidptr) !&voidptr, free_fn fn (voidptr)) ![]&voidptr {
	mut out := []&voidptr{cap: tables.len}
	for tbl in tables {
		p := alloc_fn(tbl) or {
			nc_free_ptr_tables_with([out], free_fn)
			return err
		}
		out << p
	}
	return out
}

fn nc_alloc_ptr_table_group(tables [][]voidptr) ![]&voidptr {
	return nc_alloc_ptr_table_group_with(tables, nc_alloc_ptr_table, cuda.free_device)
}

fn nc_wrap_rollback_err(orig_err string, step string, err_msg string) IError {
	msg := if orig_err.len > 0 {
		'${orig_err}; rollback ${step} failed: ${err_msg}'
	} else {
		err_msg
	}
	eprintln('[nemochonk] WARN: ${msg}')
	return error(msg)
}

fn (mut m NemoChonkEngine) nc_free_gdp_slot_allocs(reason string, orig_err string, staged []NcStagedGdpSlot, ssm_slab voidptr, cq []voidptr, ck []voidptr, cv []voidptr, extra []voidptr, free_fn fn (voidptr)) ! {
	m.invalidate_nc_graphs_before_free(reason) or {
		return nc_wrap_rollback_err(orig_err, 'invalidate', err.msg())
	}
	m.sync_nc_streams_before_free(reason) or {
		return nc_wrap_rollback_err(orig_err, 'sync', err.msg())
	}
	if ssm_slab != unsafe { nil } {
		free_fn(ssm_slab)
	}
	for list in [extra, cq, ck, cv] {
		for p in list {
			if p != unsafe { nil } {
				free_fn(p)
			}
		}
	}
	nc_free_staged_gdp_list(staged, free_fn)
}

fn (mut m NemoChonkEngine) nc_rollback_resize_txn(orig_err IError, txn &NcResizeTxn, free_dev fn (voidptr), free_host fn (voidptr)) IError {
	m.invalidate_nc_graphs_before_free('resize_txn_rollback') or {
		return nc_wrap_rollback_err(orig_err.msg(), 'invalidate', err.msg())
	}
	m.sync_nc_streams_before_free('resize_txn_rollback') or {
		return nc_wrap_rollback_err(orig_err.msg(), 'sync', err.msg())
	}
	for grp in [txn.gdp_in, txn.dsa_in, txn.ver_in, txn.stg_in] {
		nc_free_ptr_tables_with(grp, free_dev)
	}
	nc_free_ptr_tables_with([txn.gdp_layers, txn.ver_layers, txn.stg_layers, txn.mtp_ptrs],
		free_dev)
	for p in [txn.sids, txn.pos, txn.logits, txn.lh] {
		if p != unsafe { nil } {
			free_dev(p)
		}
	}
	for p in [txn.meta, txn.out, txn.mt] {
		if p != unsafe { nil } {
			free_host(p)
		}
	}
	nc_free_staged_gdp_list(txn.staged_gdp, free_dev)
	return orig_err
}

fn (mut m NemoChonkEngine) nc_stage_gdp_slots_with(grow_n int, n_gdp int, ssm_bytes u64, cq_bytes u64, ck_bytes u64, cv_bytes u64, alloc_fn fn (u64) !voidptr, memset_fn fn (voidptr, int, u64) int, free_fn fn (voidptr)) ![]NcStagedGdpSlot {
	mut staged := []NcStagedGdpSlot{cap: grow_n}
	for _ in 0 .. grow_n {
		mut slot_cq := []voidptr{cap: n_gdp}
		mut slot_ck := []voidptr{cap: n_gdp}
		mut slot_cv := []voidptr{cap: n_gdp}
		mut slot_ss := []&f32{cap: n_gdp}
		ssm_slab := alloc_fn(u64(n_gdp) * ssm_bytes) or {
			m.nc_free_gdp_slot_allocs('resize_gdp_ssm_alloc_rollback', err.msg(), staged,
				unsafe { nil }, slot_cq, slot_ck, slot_cv, []voidptr{}, free_fn)!
			return err
		}
		nc_check(memset_fn(ssm_slab, 0, u64(n_gdp) * ssm_bytes), 'memset_async(resize_gdp_ssm_slab)') or {
			m.nc_free_gdp_slot_allocs('resize_gdp_ssm_slab_rollback', err.msg(), staged, ssm_slab,
				slot_cq, slot_ck, slot_cv, []voidptr{}, free_fn)!
			return err
		}
		for gidx := 0; gidx < n_gdp; gidx++ {
			cq := alloc_fn(cq_bytes) or {
				m.nc_free_gdp_slot_allocs('resize_gdp_conv_q_alloc_rollback', err.msg(), staged,
					ssm_slab, slot_cq, slot_ck, slot_cv, []voidptr{}, free_fn)!
				return err
			}
			ck := alloc_fn(ck_bytes) or {
				m.nc_free_gdp_slot_allocs('resize_gdp_conv_k_alloc_rollback', err.msg(), staged,
					ssm_slab, slot_cq, slot_ck, slot_cv, [cq], free_fn)!
				return err
			}
			cv := alloc_fn(cv_bytes) or {
				m.nc_free_gdp_slot_allocs('resize_gdp_conv_v_alloc_rollback', err.msg(), staged,
					ssm_slab, slot_cq, slot_ck, slot_cv, [ck, cq], free_fn)!
				return err
			}
			conv_ptrs := [cq, ck, cv]
			conv_sizes := [cq_bytes, ck_bytes, cv_bytes]
			for ci, cptr in conv_ptrs {
				nc_check(memset_fn(cptr, 0, conv_sizes[ci]), 'memset_async(resize_gdp_conv)') or {
					m.nc_free_gdp_slot_allocs('resize_gdp_conv_memset_rollback', err.msg(), staged,
						ssm_slab, slot_cq, slot_ck, slot_cv, [cv, ck, cq], free_fn)!
					return err
				}
			}
			slot_cq << cq
			slot_ck << ck
			slot_cv << cv
			slot_ss << unsafe { &f32(voidptr(u64(ssm_slab) + u64(gidx) * ssm_bytes)) }
		}
		staged << NcStagedGdpSlot{
			ssm_slab: ssm_slab
			cq:       slot_cq
			ck:       slot_ck
			cv:       slot_cv
			ss:       slot_ss
		}
	}
	return staged
}

fn (mut m NemoChonkEngine) stage_resize_nemochonk_txn(new_max_batch int, n_gdp int, n_dsa int, gdp_hv int, gdp_dk int, gdp_dv int, n_hh int, gdp_k int, vocab int, hidden_size int) !NcResizeTxn {
	mut txn := NcResizeTxn{}
	if n_gdp > 0 && m.nc.gdp.gdp_ssm_state.len > 0 && m.nc.gdp.gdp_ssm_state.len < new_max_batch {
		conv_q_bytes := u64(gdp_hv) * u64(gdp_dk) * u64(gdp_k) * 2
		conv_k_bytes := u64(gdp_hv) * u64(n_hh) * u64(gdp_dk) * u64(gdp_k) * 2
		conv_v_bytes := u64(gdp_hv) * u64(n_hh) * u64(gdp_dv) * u64(gdp_k) * 2
		ssm_bytes := u64(gdp_hv) * u64(gdp_dk) * u64(gdp_dv) * 4
		old_len := m.nc.gdp.gdp_ssm_state.len
		stream_cmp := m.streams.compute
		txn.staged_gdp = m.nc_stage_gdp_slots_with(new_max_batch - old_len, n_gdp, ssm_bytes,
			conv_q_bytes, conv_k_bytes, conv_v_bytes, cuda.malloc_device, fn [stream_cmp] (dst voidptr, val int, bytes u64) int {
				return cuda.memset_async(dst, val, bytes, stream_cmp)
			}, cuda.free_device) or {
			return m.nc_rollback_resize_txn(err, &txn, cuda.free_device, cuda.free_host_pinned)
		}
		for gidx := 0; gidx < n_gdp; gidx++ {
			mut cq_tbl := []voidptr{cap: new_max_batch}
			mut ck_tbl := []voidptr{cap: new_max_batch}
			mut cv_tbl := []voidptr{cap: new_max_batch}
			mut ss_tbl := []voidptr{cap: new_max_batch}
			for sid := 0; sid < new_max_batch; sid++ {
				if sid < old_len {
					cq_tbl << m.nc.gdp.gdp_conv_q[sid][gidx]
					ck_tbl << m.nc.gdp.gdp_conv_k[sid][gidx]
					cv_tbl << m.nc.gdp.gdp_conv_v[sid][gidx]
					ss_tbl << voidptr(m.nc.gdp.gdp_ssm_state[sid][gidx])
				} else {
					st := txn.staged_gdp[sid - old_len]
					cq_tbl << st.cq[gidx]
					ck_tbl << st.ck[gidx]
					cv_tbl << st.cv[gidx]
					ss_tbl << voidptr(st.ss[gidx])
				}
			}
			g := nc_alloc_ptr_table_group([cq_tbl, ck_tbl, cv_tbl, ss_tbl]) or {
				return m.nc_rollback_resize_txn(err, &txn, cuda.free_device, cuda.free_host_pinned)
			}
			nc_push_ptr_group(mut txn.gdp_in, g)
		}
		txn.gdp_layers = nc_build_outer_group(txn.gdp_in) or {
			return m.nc_rollback_resize_txn(err, &txn, cuda.free_device, cuda.free_host_pinned)
		}
	}
	if n_dsa > 0 && m.nc.dsa.d_dsa_k_ptrs.len > 0 {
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
			g := nc_alloc_ptr_table_group([k_tbl, v_tbl, ik_tbl, ks_tbl, vs_tbl, iks_tbl]) or {
				return m.nc_rollback_resize_txn(err, &txn, cuda.free_device, cuda.free_host_pinned)
			}
			nc_push_ptr_group(mut txn.dsa_in, g)
		}
	}
	if n_gdp > 0 && m.nc.gdp.d_verify_gdp_conv_q_ptrs.len > 0 {
		for gidx := 0; gidx < n_gdp; gidx++ {
			mut vq_tbl := []voidptr{cap: new_max_batch * 8}
			mut vk_tbl := []voidptr{cap: new_max_batch * 8}
			mut vv_tbl := []voidptr{cap: new_max_batch * 8}
			mut vs_tbl := []voidptr{cap: new_max_batch * 8}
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
			g := nc_alloc_ptr_table_group([vq_tbl, vk_tbl, vv_tbl, vs_tbl]) or {
				return m.nc_rollback_resize_txn(err, &txn, cuda.free_device, cuda.free_host_pinned)
			}
			nc_push_ptr_group(mut txn.ver_in, g)
		}
		txn.ver_layers = nc_build_outer_group(txn.ver_in) or {
			return m.nc_rollback_resize_txn(err, &txn, cuda.free_device, cuda.free_host_pinned)
		}
	}
	if n_gdp > 0 && m.nc.gdp.d_stage_gdp_conv_q_ptrs.len > 0 {
		stg_in, stg_layers := m.stage_nc_stage_gdp_ptrs(n_gdp) or {
			return m.nc_rollback_resize_txn(err, &txn, cuda.free_device, cuda.free_host_pinned)
		}
		txn.stg_in = stg_in
		txn.stg_layers = stg_layers
	}
	new_meta_cap := nc_meta_cap(new_max_batch)
	if m.nc.io.d_slot_ids != unsafe { nil } {
		txn.sids = cuda.malloc_device(u64(new_meta_cap) * 4) or {
			return m.nc_rollback_resize_txn(err, &txn, cuda.free_device, cuda.free_host_pinned)
		}
	}
	if m.nc.io.d_positions != unsafe { nil } {
		txn.pos = cuda.malloc_device(u64(new_meta_cap) * 4) or {
			return m.nc_rollback_resize_txn(err, &txn, cuda.free_device, cuda.free_host_pinned)
		}
	}
	if m.nc.io.h_pinned_meta != unsafe { nil } {
		txn.meta = cuda.malloc_host_pinned(u64(3 * new_meta_cap) * 4) or {
			return m.nc_rollback_resize_txn(err, &txn, cuda.free_device, cuda.free_host_pinned)
		}
	}
	if m.nc.io.h_pinned_out != unsafe { nil } {
		txn.out = cuda.malloc_host_pinned(u64(new_meta_cap) * 4) or {
			return m.nc_rollback_resize_txn(err, &txn, cuda.free_device, cuda.free_host_pinned)
		}
	}
	if m.nc.io.h_pinned_mtp_toks != unsafe { nil } {
		txn.mt = cuda.malloc_host_pinned(u64(new_meta_cap) * 4) or {
			return m.nc_rollback_resize_txn(err, &txn, cuda.free_device, cuda.free_host_pinned)
		}
	}
	if m.nc.scratch.logits_f16_buf != unsafe { nil } {
		txn.logits = cuda.malloc_device(u64(new_meta_cap) * u64(vocab) * 2) or {
			return m.nc_rollback_resize_txn(err, &txn, cuda.free_device, cuda.free_host_pinned)
		}
	}
	if m.nc.scratch.last_hidden_f16 != unsafe { nil } {
		nc_h := if hidden_size > 0 { hidden_size } else { 4096 }
		txn.lh = cuda.malloc_device(u64(new_meta_cap) * u64(nc_h) * 2) or {
			return m.nc_rollback_resize_txn(err, &txn, cuda.free_device, cuda.free_host_pinned)
		}
	}
	if m.nc.dsa.d_mtp_dsa_k_ptrs != unsafe { nil } {
		txn.mtp_ptrs = m.stage_nc_mtp_dsa_ptrs_for(new_max_batch) or {
			return m.nc_rollback_resize_txn(err, &txn, cuda.free_device, cuda.free_host_pinned)
		}
	}
	return txn
}
