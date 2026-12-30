// NemoChonk batched GDP outer pointer tables and proj_keep wide-replay helpers.
module nemochonk

import contracts
import cuda

const nc_proj_keep_max_stride = 64

// Shared metadata capacity floor so allocation and indexing never drift below max verify stride.
fn nc_meta_cap(max_slots int) int {
	return contracts.nc_meta_cap_bound(max_slots, nc_proj_keep_max_stride)
}

fn nc_gdp_state_conv_s(gdp_k int) int {
	return contracts.nc_gdp_conv_s_bound(gdp_k)
}

fn nc_verify_slot_offset(sid int, t_idx int, max_slots int) int {
	return contracts.nc_verify_slot_offset_bound(sid, t_idx, max_slots)
}

fn nc_free_ptr_table_ref(p &&voidptr) {
	unsafe {
		if *p != nil {
			cuda.free_device(voidptr(*p))
			*p = nil
		}
	}
}

@[unsafe]
fn nc_build_outer_layer_table(inner []&voidptr) !&voidptr {
	if inner.len == 0 {
		return unsafe { nil }
	}
	mut host := []voidptr{cap: inner.len}
	for p in inner {
		host << voidptr(p)
	}
	return nc_alloc_ptr_table(host)!
}

fn (mut m NemoChonkEngine) invalidate_nc_graphs_before_free(reason string) ! {
	mut sync_err := ''
	if m.nc.graphs.decode_graph_captured.len > 0 || m.nc.graphs.verify_graph_captured.len > 0
		|| m.nc.graphs.mtp_graph_captured.len > 0 || m.graph_runner != unsafe { nil } {
		if cuda.is_cuda_enabled() && m.streams.compute != unsafe { nil } {
			nc_check(cuda.stream_synchronize(m.streams.compute),
				'stream_synchronize(${reason})') or {
				sync_err = err.msg()
			}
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
	if m.graph_runner != unsafe { nil } {
		m.graph_runner.invalidate_captured()
	}
	if sync_err.len > 0 {
		return error(sync_err)
	}
}

fn (mut m NemoChonkEngine) rebuild_nc_gdp_layer_ptrs() ! {
	new_q := unsafe { nc_build_outer_layer_table(m.nc.gdp.d_gdp_conv_q_ptrs)! }
	new_k := unsafe { nc_build_outer_layer_table(m.nc.gdp.d_gdp_conv_k_ptrs) } or {
		if new_q != unsafe { nil } {
			cuda.free_device(voidptr(new_q))
		}
		return err
	}
	new_v := unsafe { nc_build_outer_layer_table(m.nc.gdp.d_gdp_conv_v_ptrs) } or {
		if new_q != unsafe { nil } {
			cuda.free_device(voidptr(new_q))
		}
		if new_k != unsafe { nil } {
			cuda.free_device(voidptr(new_k))
		}
		return err
	}
	new_s := unsafe { nc_build_outer_layer_table(m.nc.gdp.d_gdp_ssm_ptrs) } or {
		if new_q != unsafe { nil } {
			cuda.free_device(voidptr(new_q))
		}
		if new_k != unsafe { nil } {
			cuda.free_device(voidptr(new_k))
		}
		if new_v != unsafe { nil } {
			cuda.free_device(voidptr(new_v))
		}
		return err
	}
	if m.nc.gdp.d_gdp_conv_q_layer_ptrs != unsafe { nil }
		|| m.nc.gdp.d_gdp_conv_k_layer_ptrs != unsafe { nil }
		|| m.nc.gdp.d_gdp_conv_v_layer_ptrs != unsafe { nil }
		|| m.nc.gdp.d_gdp_ssm_layer_ptrs != unsafe { nil } {
		m.invalidate_nc_graphs_before_free('rebuild_nc_gdp_layer_ptrs')!
	}
	nc_free_ptr_table_ref(&m.nc.gdp.d_gdp_conv_q_layer_ptrs)
	nc_free_ptr_table_ref(&m.nc.gdp.d_gdp_conv_k_layer_ptrs)
	nc_free_ptr_table_ref(&m.nc.gdp.d_gdp_conv_v_layer_ptrs)
	nc_free_ptr_table_ref(&m.nc.gdp.d_gdp_ssm_layer_ptrs)
	m.nc.gdp.d_gdp_conv_q_layer_ptrs = new_q
	m.nc.gdp.d_gdp_conv_k_layer_ptrs = new_k
	m.nc.gdp.d_gdp_conv_v_layer_ptrs = new_v
	m.nc.gdp.d_gdp_ssm_layer_ptrs = new_s
}

fn (mut m NemoChonkEngine) rebuild_nc_verify_gdp_layer_ptrs() ! {
	new_q := unsafe { nc_build_outer_layer_table(m.nc.gdp.d_verify_gdp_conv_q_ptrs)! }
	new_k := unsafe { nc_build_outer_layer_table(m.nc.gdp.d_verify_gdp_conv_k_ptrs) } or {
		if new_q != unsafe { nil } {
			cuda.free_device(voidptr(new_q))
		}
		return err
	}
	new_v := unsafe { nc_build_outer_layer_table(m.nc.gdp.d_verify_gdp_conv_v_ptrs) } or {
		if new_q != unsafe { nil } {
			cuda.free_device(voidptr(new_q))
		}
		if new_k != unsafe { nil } {
			cuda.free_device(voidptr(new_k))
		}
		return err
	}
	new_s := unsafe { nc_build_outer_layer_table(m.nc.gdp.d_verify_gdp_ssm_ptrs) } or {
		if new_q != unsafe { nil } {
			cuda.free_device(voidptr(new_q))
		}
		if new_k != unsafe { nil } {
			cuda.free_device(voidptr(new_k))
		}
		if new_v != unsafe { nil } {
			cuda.free_device(voidptr(new_v))
		}
		return err
	}
	if m.nc.gdp.d_verify_gdp_conv_q_layer_ptrs != unsafe { nil }
		|| m.nc.gdp.d_verify_gdp_conv_k_layer_ptrs != unsafe { nil }
		|| m.nc.gdp.d_verify_gdp_conv_v_layer_ptrs != unsafe { nil }
		|| m.nc.gdp.d_verify_gdp_ssm_layer_ptrs != unsafe { nil } {
		m.invalidate_nc_graphs_before_free('rebuild_nc_verify_gdp_layer_ptrs')!
	}
	nc_free_ptr_table_ref(&m.nc.gdp.d_verify_gdp_conv_q_layer_ptrs)
	nc_free_ptr_table_ref(&m.nc.gdp.d_verify_gdp_conv_k_layer_ptrs)
	nc_free_ptr_table_ref(&m.nc.gdp.d_verify_gdp_conv_v_layer_ptrs)
	nc_free_ptr_table_ref(&m.nc.gdp.d_verify_gdp_ssm_layer_ptrs)
	m.nc.gdp.d_verify_gdp_conv_q_layer_ptrs = new_q
	m.nc.gdp.d_verify_gdp_conv_k_layer_ptrs = new_k
	m.nc.gdp.d_verify_gdp_conv_v_layer_ptrs = new_v
	m.nc.gdp.d_verify_gdp_ssm_layer_ptrs = new_s
}

fn (mut m NemoChonkEngine) rebuild_nc_stage_gdp_layer_ptrs() ! {
	new_q := unsafe { nc_build_outer_layer_table(m.nc.gdp.d_stage_gdp_conv_q_ptrs)! }
	new_k := unsafe { nc_build_outer_layer_table(m.nc.gdp.d_stage_gdp_conv_k_ptrs) } or {
		if new_q != unsafe { nil } {
			cuda.free_device(voidptr(new_q))
		}
		return err
	}
	new_v := unsafe { nc_build_outer_layer_table(m.nc.gdp.d_stage_gdp_conv_v_ptrs) } or {
		if new_q != unsafe { nil } {
			cuda.free_device(voidptr(new_q))
		}
		if new_k != unsafe { nil } {
			cuda.free_device(voidptr(new_k))
		}
		return err
	}
	new_s := unsafe { nc_build_outer_layer_table(m.nc.gdp.d_stage_gdp_ssm_ptrs) } or {
		if new_q != unsafe { nil } {
			cuda.free_device(voidptr(new_q))
		}
		if new_k != unsafe { nil } {
			cuda.free_device(voidptr(new_k))
		}
		if new_v != unsafe { nil } {
			cuda.free_device(voidptr(new_v))
		}
		return err
	}
	if m.nc.gdp.d_stage_gdp_conv_q_layer_ptrs != unsafe { nil }
		|| m.nc.gdp.d_stage_gdp_conv_k_layer_ptrs != unsafe { nil }
		|| m.nc.gdp.d_stage_gdp_conv_v_layer_ptrs != unsafe { nil }
		|| m.nc.gdp.d_stage_gdp_ssm_layer_ptrs != unsafe { nil } {
		m.invalidate_nc_graphs_before_free('rebuild_nc_stage_gdp_layer_ptrs')!
	}
	nc_free_ptr_table_ref(&m.nc.gdp.d_stage_gdp_conv_q_layer_ptrs)
	nc_free_ptr_table_ref(&m.nc.gdp.d_stage_gdp_conv_k_layer_ptrs)
	nc_free_ptr_table_ref(&m.nc.gdp.d_stage_gdp_conv_v_layer_ptrs)
	nc_free_ptr_table_ref(&m.nc.gdp.d_stage_gdp_ssm_layer_ptrs)
	m.nc.gdp.d_stage_gdp_conv_q_layer_ptrs = new_q
	m.nc.gdp.d_stage_gdp_conv_k_layer_ptrs = new_k
	m.nc.gdp.d_stage_gdp_conv_v_layer_ptrs = new_v
	m.nc.gdp.d_stage_gdp_ssm_layer_ptrs = new_s
}

fn (mut m NemoChonkEngine) rebuild_nc_stage_gdp_ptrs(n_gdp int) ! {
	if n_gdp <= 0 || m.nc.gdp.max_slots <= 0 {
		return
	}
	mut new_sq := []&voidptr{cap: n_gdp}
	mut new_sk := []&voidptr{cap: n_gdp}
	mut new_sv := []&voidptr{cap: n_gdp}
	mut new_ss := []&voidptr{cap: n_gdp}
	slots := m.nc.slots.stage_slot_allocated.len
	for gidx := 0; gidx < n_gdp; gidx++ {
		mut sq_tbl := []voidptr{cap: slots}
		mut sk_tbl := []voidptr{cap: slots}
		mut sv_tbl := []voidptr{cap: slots}
		mut ss_tbl := []voidptr{cap: slots}
		for sid := 0; sid < slots; sid++ {
			if m.nc.slots.stage_slot_allocated[sid] && sid < m.nc.slots.stage_gdp_ssm_state.len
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
		new_sq << nc_alloc_ptr_table(sq_tbl)!
		new_sk << nc_alloc_ptr_table(sk_tbl)!
		new_sv << nc_alloc_ptr_table(sv_tbl)!
		new_ss << nc_alloc_ptr_table(ss_tbl)!
	}
	if m.nc.gdp.d_stage_gdp_conv_q_ptrs.len > 0 || m.nc.gdp.d_stage_gdp_conv_k_ptrs.len > 0
		|| m.nc.gdp.d_stage_gdp_conv_v_ptrs.len > 0 || m.nc.gdp.d_stage_gdp_ssm_ptrs.len > 0 {
		m.invalidate_nc_graphs_before_free('rebuild_nc_stage_gdp_ptrs')!
	}
	for p in m.nc.gdp.d_stage_gdp_conv_q_ptrs {
		if p != unsafe { nil } {
			cuda.free_device(voidptr(p))
		}
	}
	for p in m.nc.gdp.d_stage_gdp_conv_k_ptrs {
		if p != unsafe { nil } {
			cuda.free_device(voidptr(p))
		}
	}
	for p in m.nc.gdp.d_stage_gdp_conv_v_ptrs {
		if p != unsafe { nil } {
			cuda.free_device(voidptr(p))
		}
	}
	for p in m.nc.gdp.d_stage_gdp_ssm_ptrs {
		if p != unsafe { nil } {
			cuda.free_device(voidptr(p))
		}
	}
	m.nc.gdp.d_stage_gdp_conv_q_ptrs = new_sq
	m.nc.gdp.d_stage_gdp_conv_k_ptrs = new_sk
	m.nc.gdp.d_stage_gdp_conv_v_ptrs = new_sv
	m.nc.gdp.d_stage_gdp_ssm_ptrs = new_ss
	m.rebuild_nc_stage_gdp_layer_ptrs()!
}

fn (mut m NemoChonkEngine) update_nc_stage_gdp_slot_ptrs(sid int) ! {
	if sid < 0 || sid >= m.nc.slots.stage_gdp_ssm_state.len {
		return
	}
	n_gdp := m.nc.slots.stage_gdp_ssm_state[sid].len
	if n_gdp <= 0 {
		return
	}
	if m.nc.gdp.d_stage_gdp_conv_q_ptrs.len < n_gdp {
		m.nc.gdp.d_stage_gdp_conv_q_ptrs = []&voidptr{cap: n_gdp}
		m.nc.gdp.d_stage_gdp_conv_k_ptrs = []&voidptr{cap: n_gdp}
		m.nc.gdp.d_stage_gdp_conv_v_ptrs = []&voidptr{cap: n_gdp}
		m.nc.gdp.d_stage_gdp_ssm_ptrs = []&voidptr{cap: n_gdp}
		zeros := []voidptr{len: m.nc.gdp.max_slots, init: unsafe { nil }}
		for _ in 0 .. n_gdp {
			m.nc.gdp.d_stage_gdp_conv_q_ptrs << nc_alloc_ptr_table(zeros)!
			m.nc.gdp.d_stage_gdp_conv_k_ptrs << nc_alloc_ptr_table(zeros)!
			m.nc.gdp.d_stage_gdp_conv_v_ptrs << nc_alloc_ptr_table(zeros)!
			m.nc.gdp.d_stage_gdp_ssm_ptrs << nc_alloc_ptr_table(zeros)!
		}
		m.rebuild_nc_stage_gdp_layer_ptrs()!
	} else if m.nc.gdp.d_stage_gdp_ssm_layer_ptrs == unsafe { nil } {
		m.rebuild_nc_stage_gdp_layer_ptrs()!
	}
	ptr_bytes := u64(sizeof(voidptr))
	slot_byte_off := u64(sid) * ptr_bytes
	for gidx := 0; gidx < n_gdp; gidx++ {
		sq := m.nc.slots.stage_gdp_conv_q[sid][gidx]
		sk := m.nc.slots.stage_gdp_conv_k[sid][gidx]
		sv := m.nc.slots.stage_gdp_conv_v[sid][gidx]
		ss := voidptr(m.nc.slots.stage_gdp_ssm_state[sid][gidx])
		dst_sq := unsafe { voidptr(u64(m.nc.gdp.d_stage_gdp_conv_q_ptrs[gidx]) + slot_byte_off) }
		dst_sk := unsafe { voidptr(u64(m.nc.gdp.d_stage_gdp_conv_k_ptrs[gidx]) + slot_byte_off) }
		dst_sv := unsafe { voidptr(u64(m.nc.gdp.d_stage_gdp_conv_v_ptrs[gidx]) + slot_byte_off) }
		dst_ss := unsafe { voidptr(u64(m.nc.gdp.d_stage_gdp_ssm_ptrs[gidx]) + slot_byte_off) }
		nc_check(cuda.memcpy_sync(dst_sq, voidptr(&sq), ptr_bytes,
			cuda.cuda_memcpy_host_to_device), 'memcpy_sync(d_stage_gdp_conv_q_ptrs)')!
		nc_check(cuda.memcpy_sync(dst_sk, voidptr(&sk), ptr_bytes,
			cuda.cuda_memcpy_host_to_device), 'memcpy_sync(d_stage_gdp_conv_k_ptrs)')!
		nc_check(cuda.memcpy_sync(dst_sv, voidptr(&sv), ptr_bytes,
			cuda.cuda_memcpy_host_to_device), 'memcpy_sync(d_stage_gdp_conv_v_ptrs)')!
		nc_check(cuda.memcpy_sync(dst_ss, voidptr(&ss), ptr_bytes,
			cuda.cuda_memcpy_host_to_device), 'memcpy_sync(d_stage_gdp_ssm_ptrs)')!
	}
}

fn (mut m NemoChonkEngine) free_nc_stage_and_outer_ptrs() {
	if cuda.is_cuda_enabled() {
		if m.nc.graphs.decode_graph_captured.len > 0 || m.nc.graphs.verify_graph_captured.len > 0 {
			if m.streams.compute != unsafe { nil } {
				rc := cuda.stream_synchronize(m.streams.compute)
				if rc != 0 {
					eprintln('[nemochonk] WARN: stream_synchronize(free_nc_stage_and_outer_ptrs): rc=${rc}')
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
		}
		nc_free_ptr_table_ref(&m.nc.gdp.d_gdp_conv_q_layer_ptrs)
		nc_free_ptr_table_ref(&m.nc.gdp.d_gdp_conv_k_layer_ptrs)
		nc_free_ptr_table_ref(&m.nc.gdp.d_gdp_conv_v_layer_ptrs)
		nc_free_ptr_table_ref(&m.nc.gdp.d_gdp_ssm_layer_ptrs)
		nc_free_ptr_table_ref(&m.nc.gdp.d_verify_gdp_conv_q_layer_ptrs)
		nc_free_ptr_table_ref(&m.nc.gdp.d_verify_gdp_conv_k_layer_ptrs)
		nc_free_ptr_table_ref(&m.nc.gdp.d_verify_gdp_conv_v_layer_ptrs)
		nc_free_ptr_table_ref(&m.nc.gdp.d_verify_gdp_ssm_layer_ptrs)
		for p in m.nc.gdp.d_stage_gdp_conv_q_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in m.nc.gdp.d_stage_gdp_conv_k_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in m.nc.gdp.d_stage_gdp_conv_v_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in m.nc.gdp.d_stage_gdp_ssm_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		nc_free_ptr_table_ref(&m.nc.gdp.d_stage_gdp_conv_q_layer_ptrs)
		nc_free_ptr_table_ref(&m.nc.gdp.d_stage_gdp_conv_k_layer_ptrs)
		nc_free_ptr_table_ref(&m.nc.gdp.d_stage_gdp_conv_v_layer_ptrs)
		nc_free_ptr_table_ref(&m.nc.gdp.d_stage_gdp_ssm_layer_ptrs)
	}
	m.nc.gdp.d_stage_gdp_conv_q_ptrs.clear()
	m.nc.gdp.d_stage_gdp_conv_k_ptrs.clear()
	m.nc.gdp.d_stage_gdp_conv_v_ptrs.clear()
	m.nc.gdp.d_stage_gdp_ssm_ptrs.clear()
}

fn (mut m NemoChonkEngine) ensure_nemochonk_proj_keep_slot(sid int, stride int) ! {
	if sid < 0 || sid >= m.nc.gdp.max_slots {
		return error('ensure_nemochonk_proj_keep_slot: slot ${sid} out of range 0..${m.nc.gdp.max_slots - 1}')
	}
	if stride <= 0 || stride > nc_proj_keep_max_stride {
		return error('ensure_nemochonk_proj_keep_slot: stride ${stride} out of range 1..${nc_proj_keep_max_stride}')
	}
	for m.nc.slots.proj_keep_q.len < m.nc.gdp.max_slots {
		m.nc.slots.proj_keep_q << []voidptr{}
		m.nc.slots.proj_keep_k << []voidptr{}
		m.nc.slots.proj_keep_v << []voidptr{}
		m.nc.slots.proj_keep_beta << []voidptr{}
		m.nc.slots.proj_keep_decay << []voidptr{}
		m.nc.slots.proj_keep_slot_stride << 0
		m.nc.slots.proj_keep_slot_cap << 0
	}
	n_gdp := m.nc.gdp.gdp_ssm_state[sid].len
	if n_gdp <= 0 {
		m.nc.slots.proj_keep_slot_cap[sid] = stride
		return
	}
	if m.nc.slots.proj_keep_slot_cap[sid] >= stride && m.nc.slots.proj_keep_q[sid].len >= n_gdp {
		return
	}
	old_cap := m.nc.slots.proj_keep_slot_cap[sid]
	if old_cap > 0 {
		if cuda.is_cuda_enabled() && m.streams.compute != unsafe { nil } {
			nc_check(cuda.stream_synchronize(m.streams.compute),
				'stream_synchronize(proj_keep_grow)')!
		}
		if m.nc.graphs.verify_graph_captured.len > 0 {
			m.nc.graphs.verify_graph.invalidate_captured()
			m.nc.graphs.verify_graph_captured.clear()
		}
	}
	for p in m.nc.slots.proj_keep_q[sid] {
		if p != unsafe { nil } {
			cuda.free_device(p)
		}
	}
	for p in m.nc.slots.proj_keep_k[sid] {
		if p != unsafe { nil } {
			cuda.free_device(p)
		}
	}
	for p in m.nc.slots.proj_keep_v[sid] {
		if p != unsafe { nil } {
			cuda.free_device(p)
		}
	}
	for p in m.nc.slots.proj_keep_beta[sid] {
		if p != unsafe { nil } {
			cuda.free_device(p)
		}
	}
	for p in m.nc.slots.proj_keep_decay[sid] {
		if p != unsafe { nil } {
			cuda.free_device(p)
		}
	}
	cfg := m.manifest.cfg
	gdp_hv := if cfg.gdp_n_v_heads > 0 { cfg.gdp_n_v_heads } else { 32 }
	gdp_dk := if cfg.gdp_qk_head_dim > 0 { cfg.gdp_qk_head_dim } else { 128 }
	gdp_dv := if cfg.gdp_v_head_dim > 0 { cfg.gdp_v_head_dim } else { 64 }
	n_hh := if cfg.gdp_num_householder > 0 { cfg.gdp_num_householder } else { 3 }
	alloc_cap := nc_proj_keep_max_stride
	q_bytes := u64(alloc_cap) * u64(gdp_hv * gdp_dk) * 2
	k_bytes := u64(alloc_cap) * u64(gdp_hv * n_hh * gdp_dk) * 2
	v_bytes := u64(alloc_cap) * u64(gdp_hv * n_hh * gdp_dv) * 2
	beta_bytes := u64(alloc_cap) * u64(gdp_hv * n_hh) * 2
	decay_bytes := u64(alloc_cap) * u64(gdp_hv) * 2
	mut pq := []voidptr{cap: n_gdp}
	mut pk := []voidptr{cap: n_gdp}
	mut pv := []voidptr{cap: n_gdp}
	mut pb := []voidptr{cap: n_gdp}
	mut pd := []voidptr{cap: n_gdp}
	mut committed := false
	defer {
		if !committed {
			for p in pd {
				cuda.free_device(p)
			}
			for p in pb {
				cuda.free_device(p)
			}
			for p in pv {
				cuda.free_device(p)
			}
			for p in pk {
				cuda.free_device(p)
			}
			for p in pq {
				cuda.free_device(p)
			}
		}
	}
	for _ in 0 .. n_gdp {
		pq << cuda.malloc_device(q_bytes)!
		pk << cuda.malloc_device(k_bytes)!
		pv << cuda.malloc_device(v_bytes)!
		pb << cuda.malloc_device(beta_bytes)!
		pd << cuda.malloc_device(decay_bytes)!
	}
	m.nc.slots.proj_keep_q[sid] = pq
	m.nc.slots.proj_keep_k[sid] = pk
	m.nc.slots.proj_keep_v[sid] = pv
	m.nc.slots.proj_keep_beta[sid] = pb
	m.nc.slots.proj_keep_decay[sid] = pd
	m.nc.slots.proj_keep_slot_cap[sid] = alloc_cap
	committed = true
}

fn (mut m NemoChonkEngine) save_nemochonk_proj_keep_gdp(sid int, gidx int, rows i32, gdp_hv i32, gdp_dk i32, gdp_dv i32, n_hh i32, stream cuda.Stream) ! {
	if sid < 0 || sid >= m.nc.slots.proj_keep_q.len || gidx < 0 || gidx >= m.nc.slots.proj_keep_q[sid].len {
		return error('save_nemochonk_proj_keep_gdp: invalid sid=${sid} gidx=${gidx}')
	}
	r := u64(rows)
	nc_check(cuda.memcpy_async(m.nc.slots.proj_keep_q[sid][gidx], m.nc.scratch.q_buf,
		r * u64(gdp_hv * gdp_dk) * 2, cuda.cuda_memcpy_device_to_device, stream),
		'proj_keep_save(q)')!
	nc_check(cuda.memcpy_async(m.nc.slots.proj_keep_k[sid][gidx], m.nc.scratch.k_buf,
		r * u64(gdp_hv * n_hh * gdp_dk) * 2, cuda.cuda_memcpy_device_to_device, stream),
		'proj_keep_save(k)')!
	nc_check(cuda.memcpy_async(m.nc.slots.proj_keep_v[sid][gidx], m.nc.scratch.v_buf,
		r * u64(gdp_hv * n_hh * gdp_dv) * 2, cuda.cuda_memcpy_device_to_device, stream),
		'proj_keep_save(v)')!
	nc_check(cuda.memcpy_async(m.nc.slots.proj_keep_beta[sid][gidx], m.nc.scratch.gdp_beta_buf,
		r * u64(gdp_hv * n_hh) * 2, cuda.cuda_memcpy_device_to_device, stream),
		'proj_keep_save(beta)')!
	nc_check(cuda.memcpy_async(m.nc.slots.proj_keep_decay[sid][gidx], m.nc.scratch.gdp_decay_buf,
		r * u64(gdp_hv) * 2, cuda.cuda_memcpy_device_to_device, stream),
		'proj_keep_save(decay)')!
}

fn (mut m NemoChonkEngine) replay_nemochonk_proj_keep_gdp(sid int, keep_n int, stream cuda.Stream) ! {
	if keep_n <= 0 {
		return
	}
	m.ensure_nc_scratch(keep_n)!
	cfg := m.manifest.cfg
	gdp_hv := i32(if cfg.gdp_n_v_heads > 0 { cfg.gdp_n_v_heads } else { 32 })
	gdp_dk := i32(if cfg.gdp_qk_head_dim > 0 { cfg.gdp_qk_head_dim } else { 128 })
	gdp_dv := i32(if cfg.gdp_v_head_dim > 0 { cfg.gdp_v_head_dim } else { 64 })
	for sp in cfg.layer_specs {
		if !sp.has_gdp {
			continue
		}
		gidx := sp.gdp_layer_idx
		lw := m.nc.weights.layers[sp.weight_layer_idx]
		nc_check(cuda.nc_gdp_step_f16(m.nc.slots.proj_keep_q[sid][gidx], m.nc.slots.proj_keep_k[sid][gidx],
			m.nc.slots.proj_keep_v[sid][gidx], m.nc.slots.proj_keep_beta[sid][gidx],
			m.nc.slots.proj_keep_decay[sid][gidx], m.nc.scratch.gdp_gate_buf, lw.gdp_q_conv1d, lw.gdp_k_conv1d,
			lw.gdp_v_conv1d, lw.gdp_a_log, lw.gdp_dt_bias, lw.gdp_o_norm,
			m.nc.gdp.gdp_conv_q[sid][gidx], m.nc.gdp.gdp_conv_k[sid][gidx], m.nc.gdp.gdp_conv_v[sid][gidx],
			m.nc.gdp.gdp_ssm_state[sid][gidx], m.nc.scratch.attn_out_buf, 1, i32(keep_n), gdp_hv, gdp_dk,
			gdp_dv, stream), 'nc_gdp_step_f16(proj_keep_replay)')!
	}
}

fn (mut m NemoChonkEngine) clear_nemochonk_proj_keep_slot(sid int) {
	if sid >= 0 && sid < m.nc.slots.proj_keep_slot_stride.len {
		m.nc.slots.proj_keep_slot_stride[sid] = 0
	}
}

fn (mut m NemoChonkEngine) resize_nemochonk_proj_keep_slots(new_max_batch int) {
	for m.nc.slots.proj_keep_q.len < new_max_batch {
		m.nc.slots.proj_keep_q << []voidptr{}
		m.nc.slots.proj_keep_k << []voidptr{}
		m.nc.slots.proj_keep_v << []voidptr{}
		m.nc.slots.proj_keep_beta << []voidptr{}
		m.nc.slots.proj_keep_decay << []voidptr{}
		m.nc.slots.proj_keep_slot_stride << 0
		m.nc.slots.proj_keep_slot_cap << 0
	}
}

fn (mut m NemoChonkEngine) free_nemochonk_proj_keep_buffers() {
	if cuda.is_cuda_enabled() {
		for arr in m.nc.slots.proj_keep_q {
			for p in arr {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		for arr in m.nc.slots.proj_keep_k {
			for p in arr {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		for arr in m.nc.slots.proj_keep_v {
			for p in arr {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		for arr in m.nc.slots.proj_keep_beta {
			for p in arr {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		for arr in m.nc.slots.proj_keep_decay {
			for p in arr {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
	}
	m.nc.slots.proj_keep_q.clear()
	m.nc.slots.proj_keep_k.clear()
	m.nc.slots.proj_keep_v.clear()
	m.nc.slots.proj_keep_beta.clear()
	m.nc.slots.proj_keep_decay.clear()
	m.nc.slots.proj_keep_slot_stride.clear()
	m.nc.slots.proj_keep_slot_cap.clear()
}
