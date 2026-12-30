// NemoChonk per-slot GDP/DSA/verify/stage buffer allocation, snapshot, and restore.
module nemochonk

import cuda

// clear_nemochonk_slot_verify_state drops every host-side verify/proj-keep/pending/saved
// marker for a slot. It is the single canonical boundary helper for transitions that
// invalidate or replace a slot's KV/verify context (reset, prefix restore, milestone
// restore) so no stale verify metadata can survive into a new sequence and desync the
// MTP DSA KV length invariant.
fn (mut m NemoChonkEngine) clear_nemochonk_slot_verify_state(sid int) {
	if sid < 0 || sid >= m.nc.gdp.max_slots {
		return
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
	if sid < m.nc.slots.saved_dsa_kv_lens.len {
		m.nc.slots.saved_dsa_kv_lens[sid] = 0
	}
	if sid < m.nc.slots.saved_mtp_dsa_kv_lens.len {
		m.nc.slots.saved_mtp_dsa_kv_lens[sid] = 0
	}
}

pub fn (mut m NemoChonkEngine) reset_nemochonk_slot(sid int) ! {
	if sid < 0 || sid >= m.nc.gdp.max_slots {
		return error('reset_nemochonk_slot: slot ${sid} out of range 0..${m.nc.gdp.max_slots - 1}')
	}
	cfg := m.manifest.cfg
	gdp_hv := if cfg.gdp_n_v_heads > 0 { cfg.gdp_n_v_heads } else { 32 }
	gdp_dk := if cfg.gdp_qk_head_dim > 0 { cfg.gdp_qk_head_dim } else { 128 }
	gdp_dv := if cfg.gdp_v_head_dim > 0 { cfg.gdp_v_head_dim } else { 64 }
	n_hh := if cfg.gdp_num_householder > 0 { cfg.gdp_num_householder } else { 3 }
	gdp_k := if cfg.gdp_conv_kernel_size > 0 { cfg.gdp_conv_kernel_size } else { 4 }
	conv_q_bytes := u64(gdp_hv) * u64(gdp_dk) * u64(gdp_k) * 2
	conv_k_bytes := u64(gdp_hv) * u64(n_hh) * u64(gdp_dk) * u64(gdp_k) * 2
	conv_v_bytes := u64(gdp_hv) * u64(n_hh) * u64(gdp_dv) * u64(gdp_k) * 2
	ssm_bytes := u64(gdp_hv) * u64(gdp_dk) * u64(gdp_dv) * 4
	n_gdp := m.nc.gdp.gdp_ssm_state[sid].len
	if n_gdp > 0 && m.nc.gdp.d_gdp_ssm_layer_ptrs != unsafe { nil }
		&& m.nc.gdp.d_gdp_conv_q_layer_ptrs != unsafe { nil }
		&& m.nc.gdp.d_gdp_conv_k_layer_ptrs != unsafe { nil }
		&& m.nc.gdp.d_gdp_conv_v_layer_ptrs != unsafe { nil } {
		conv_s := nc_gdp_state_conv_s(gdp_k)
		nc_check(cuda.nc_gdp_zero_slot(i32(n_gdp), i32(sid),
			u64(gdp_hv) * u64(gdp_dk) * u64(conv_s) * 2,
			u64(gdp_hv) * u64(n_hh) * u64(gdp_dk) * u64(conv_s) * 2,
			u64(gdp_hv) * u64(n_hh) * u64(gdp_dv) * u64(conv_s) * 2, ssm_bytes,
			m.nc.gdp.d_gdp_conv_q_layer_ptrs, m.nc.gdp.d_gdp_conv_k_layer_ptrs,
			m.nc.gdp.d_gdp_conv_v_layer_ptrs, m.nc.gdp.d_gdp_ssm_layer_ptrs, m.streams.compute),
			'nc_gdp_zero_slot')!
	} else {
		for i := 0; i < n_gdp; i++ {
			nc_check(cuda.memset_async(m.nc.gdp.gdp_conv_q[sid][i], 0, conv_q_bytes, m.streams.compute),
				'memset_async(gdp_conv_q)')!
			nc_check(cuda.memset_async(m.nc.gdp.gdp_conv_k[sid][i], 0, conv_k_bytes, m.streams.compute),
				'memset_async(gdp_conv_k)')!
			nc_check(cuda.memset_async(m.nc.gdp.gdp_conv_v[sid][i], 0, conv_v_bytes, m.streams.compute),
				'memset_async(gdp_conv_v)')!
			nc_check(cuda.memset_async(voidptr(m.nc.gdp.gdp_ssm_state[sid][i]), 0, ssm_bytes, m.streams.compute),
				'memset_async(gdp_ssm_state)')!
		}
	}
	m.nc.dsa.dsa_kv_lens[sid] = 0
	if sid < m.nc.dsa.mtp_dsa_kv_lens.len {
		m.nc.dsa.mtp_dsa_kv_lens[sid] = 0
	}
	m.clear_nemochonk_slot_verify_state(sid)
}

fn nc_next_dsa_slot_cap(cur_cap int, needed_pos int, max_cap int) int {
	init_cap := if max_cap < 16384 { max_cap } else { 16384 }
	mut target := if cur_cap > 0 { cur_cap } else { init_cap }
	for target <= needed_pos && target < max_cap {
		if target > max_cap / 2 {
			target = max_cap
		} else {
			target *= 2
		}
	}
	if target > max_cap {
		target = max_cap
	}
	return target
}

fn (mut m NemoChonkEngine) ensure_nemochonk_dsa_slot(sid int) ! {
	m.ensure_nemochonk_dsa_slot_cap(sid, 0)!
}

fn nc_grow_dsa_buffer(old_ptr voidptr, new_bytes u64, copy_bytes u64, sync_and_free bool, stream cuda.Stream, label string) !voidptr {
	new_ptr := cuda.malloc_device(new_bytes)!
	if copy_bytes > 0 && old_ptr != unsafe { nil } {
		nc_check(cuda.memcpy_async(new_ptr, old_ptr, copy_bytes,
			cuda.cuda_memcpy_device_to_device, stream), 'memcpy_async(${label}_grow)') or {
			cuda.free_device(new_ptr)
			return err
		}
		if new_bytes > copy_bytes {
			nc_check(cuda.memset_async(unsafe { voidptr(u64(new_ptr) + copy_bytes) }, 0,
				new_bytes - copy_bytes, stream), 'memset_async(${label}_tail)') or {
				cuda.free_device(new_ptr)
				return err
			}
		}
	} else {
		nc_check(cuda.memset_async(new_ptr, 0, new_bytes, stream), 'memset_async(${label})') or {
			cuda.free_device(new_ptr)
			return err
		}
	}
	if sync_and_free && old_ptr != unsafe { nil } {
		nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(${label}_grow)') or {
			cuda.free_device(new_ptr)
			return err
		}
		cuda.free_device(old_ptr)
	}
	return new_ptr
}

fn (mut m NemoChonkEngine) ensure_nemochonk_dsa_slot_cap(sid int, needed_pos int) ! {
	if sid < 0 || sid >= m.nc.gdp.max_slots {
		return error('ensure_nemochonk_dsa_slot_cap: slot ${sid} out of range 0..${m.nc.gdp.max_slots - 1}')
	}
	max_cap := m.nc.dsa.dsa_kv_cap
	if max_cap <= 0 {
		return error('ensure_nemochonk_dsa_slot_cap: dsa_kv_cap not initialized (${max_cap})')
	}
	if needed_pos >= max_cap {
		return error('ensure_nemochonk_dsa_slot_cap: slot ${sid} needed_pos=${needed_pos} exceeds dsa_kv_cap=${max_cap}')
	}
	for m.nc.dsa.dsa_k_cache.len < m.nc.gdp.max_slots {
		m.nc.dsa.dsa_k_cache << []voidptr{}
		m.nc.dsa.dsa_v_cache << []voidptr{}
		m.nc.dsa.dsa_idx_k_cache << []voidptr{}
		m.nc.dsa.dsa_k_scale << []voidptr{}
		m.nc.dsa.dsa_v_scale << []voidptr{}
		m.nc.dsa.dsa_idx_k_scale << []voidptr{}
	}
	for m.nc.dsa.dsa_k_scale.len < m.nc.gdp.max_slots {
		m.nc.dsa.dsa_k_scale << []voidptr{}
		m.nc.dsa.dsa_v_scale << []voidptr{}
		m.nc.dsa.dsa_idx_k_scale << []voidptr{}
	}
	for m.nc.dsa.dsa_slot_caps.len < m.nc.gdp.max_slots {
		m.nc.dsa.dsa_slot_caps << 0
	}
	cfg := m.manifest.cfg
	kv_heads := if cfg.num_key_value_heads > 0 { cfg.num_key_value_heads } else { 1 }
	hd := if cfg.head_dim > 0 { cfg.head_dim } else { 256 }
	dsa_hd := if cfg.dsa_head_dim > 0 { cfg.dsa_head_dim } else { 128 }
	mut n_dsa := 0
	for sp in cfg.layer_specs {
		if sp.has_dsa {
			n_dsa++
		}
	}
	dsa_use_fp8 := m.cfg.kv_codec != 'fp16'
	m.nc.dsa.dsa_cache_mu.@lock()
	if dsa_use_fp8 != m.nc.dsa.dsa_use_fp8 && m.nc.dsa.dsa_page_cache.len > 0 {
		cache_len := m.nc.dsa.dsa_page_cache.len
		m.nc.dsa.dsa_cache_mu.unlock()
		return error('ensure_nemochonk_dsa_slot_cap: refusing dsa_use_fp8 change (${m.nc.dsa.dsa_use_fp8} -> ${dsa_use_fp8}) while dsa_page_cache has ${cache_len} entries')
	}
	m.nc.dsa.dsa_use_fp8 = dsa_use_fp8
	m.nc.dsa.dsa_cache_mu.unlock()
	kv_row_bytes := if dsa_use_fp8 { u64(kv_heads * hd) } else { u64(kv_heads * hd) * 2 }
	idx_k_row_bytes := if dsa_use_fp8 { u64(dsa_hd) } else { u64(dsa_hd) * 2 }
	kv_scale_row_bytes := u64(kv_heads) * 4
	idx_k_scale_row_bytes := u64(4)
	mut grew_any := false
	mut mtp_grew := false
	if n_dsa > 0 {
		if m.nc.dsa.d_dsa_k_ptrs.len < n_dsa {
			m.nc.dsa.d_dsa_k_ptrs = []&voidptr{cap: n_dsa}
			m.nc.dsa.d_dsa_v_ptrs = []&voidptr{cap: n_dsa}
			m.nc.dsa.d_dsa_idx_k_ptrs = []&voidptr{cap: n_dsa}
			m.nc.dsa.d_dsa_k_scale_ptrs = []&voidptr{cap: n_dsa}
			m.nc.dsa.d_dsa_v_scale_ptrs = []&voidptr{cap: n_dsa}
			m.nc.dsa.d_dsa_idx_k_scale_ptrs = []&voidptr{cap: n_dsa}
			zeros := []voidptr{len: m.nc.gdp.max_slots, init: unsafe { nil }}
			for _ in 0 .. n_dsa {
				m.nc.dsa.d_dsa_k_ptrs << nc_alloc_ptr_table(zeros)!
				m.nc.dsa.d_dsa_v_ptrs << nc_alloc_ptr_table(zeros)!
				m.nc.dsa.d_dsa_idx_k_ptrs << nc_alloc_ptr_table(zeros)!
				m.nc.dsa.d_dsa_k_scale_ptrs << nc_alloc_ptr_table(zeros)!
				m.nc.dsa.d_dsa_v_scale_ptrs << nc_alloc_ptr_table(zeros)!
				m.nc.dsa.d_dsa_idx_k_scale_ptrs << nc_alloc_ptr_table(zeros)!
			}
		} else if dsa_use_fp8 && m.nc.dsa.d_dsa_k_scale_ptrs.len < n_dsa {
			zeros := []voidptr{len: m.nc.gdp.max_slots, init: unsafe { nil }}
			for _ in m.nc.dsa.d_dsa_k_scale_ptrs.len .. n_dsa {
				m.nc.dsa.d_dsa_k_scale_ptrs << nc_alloc_ptr_table(zeros)!
				m.nc.dsa.d_dsa_v_scale_ptrs << nc_alloc_ptr_table(zeros)!
				m.nc.dsa.d_dsa_idx_k_scale_ptrs << nc_alloc_ptr_table(zeros)!
			}
		}
		old_cap := m.nc.dsa.dsa_slot_caps[sid]
		mut has_all := m.nc.dsa.dsa_k_cache[sid].len >= n_dsa
			&& m.nc.dsa.dsa_v_cache[sid].len >= n_dsa
			&& m.nc.dsa.dsa_idx_k_cache[sid].len >= n_dsa
		if has_all && dsa_use_fp8 {
			has_all = m.nc.dsa.dsa_k_scale[sid].len >= n_dsa
				&& m.nc.dsa.dsa_v_scale[sid].len >= n_dsa
				&& m.nc.dsa.dsa_idx_k_scale[sid].len >= n_dsa
		}
		if has_all {
			for kv_idx := 0; kv_idx < n_dsa; kv_idx++ {
				if m.nc.dsa.dsa_k_cache[sid][kv_idx] == unsafe { nil }
					|| m.nc.dsa.dsa_v_cache[sid][kv_idx] == unsafe { nil }
					|| m.nc.dsa.dsa_idx_k_cache[sid][kv_idx] == unsafe { nil }
					|| (dsa_use_fp8 && (m.nc.dsa.dsa_k_scale[sid][kv_idx] == unsafe { nil }
						|| m.nc.dsa.dsa_v_scale[sid][kv_idx] == unsafe { nil }
						|| m.nc.dsa.dsa_idx_k_scale[sid][kv_idx] == unsafe { nil })) {
					has_all = false
					break
				}
			}
		}
		if !has_all || needed_pos >= old_cap {
			new_cap := nc_next_dsa_slot_cap(if has_all { old_cap } else { 0 }, needed_pos, max_cap)
			new_kv_bytes := u64(new_cap) * kv_row_bytes
			new_idx_k_bytes := u64(new_cap) * idx_k_row_bytes
			new_kv_sc_bytes := u64(new_cap) * kv_scale_row_bytes
			new_ik_sc_bytes := u64(new_cap) * idx_k_scale_row_bytes
			mut copy_rows := 0
			if has_all && old_cap > 0 {
				copy_rows = if sid < m.nc.dsa.dsa_kv_lens.len && m.nc.dsa.dsa_kv_lens[sid] > 0 {
					if m.nc.dsa.dsa_kv_lens[sid] < old_cap { m.nc.dsa.dsa_kv_lens[sid] } else { old_cap }
				} else {
					old_cap
				}
			}
			copy_kv_bytes := u64(copy_rows) * kv_row_bytes
			copy_ik_bytes := u64(copy_rows) * idx_k_row_bytes
			copy_kv_sc_bytes := u64(copy_rows) * kv_scale_row_bytes
			copy_ik_sc_bytes := u64(copy_rows) * idx_k_scale_row_bytes
			replace_live := has_all && old_cap > 0
			if replace_live {
				m.invalidate_nc_graphs_before_free('ensure_nemochonk_dsa_slot_cap_live')!
			}
			for m.nc.dsa.dsa_k_cache[sid].len < n_dsa {
				m.nc.dsa.dsa_k_cache[sid] << voidptr(0)
			}
			for m.nc.dsa.dsa_v_cache[sid].len < n_dsa {
				m.nc.dsa.dsa_v_cache[sid] << voidptr(0)
			}
			for m.nc.dsa.dsa_idx_k_cache[sid].len < n_dsa {
				m.nc.dsa.dsa_idx_k_cache[sid] << voidptr(0)
			}
			for m.nc.dsa.dsa_k_scale[sid].len < n_dsa {
				m.nc.dsa.dsa_k_scale[sid] << voidptr(0)
			}
			for m.nc.dsa.dsa_v_scale[sid].len < n_dsa {
				m.nc.dsa.dsa_v_scale[sid] << voidptr(0)
			}
			for m.nc.dsa.dsa_idx_k_scale[sid].len < n_dsa {
				m.nc.dsa.dsa_idx_k_scale[sid] << voidptr(0)
			}
			ptr_bytes := u64(sizeof(voidptr))
			slot_byte_off := u64(sid) * ptr_bytes
			for kv_idx := 0; kv_idx < n_dsa; kv_idx++ {
				old_k := m.nc.dsa.dsa_k_cache[sid][kv_idx]
				kc := nc_grow_dsa_buffer(old_k, new_kv_bytes, copy_kv_bytes,
					replace_live || old_k != unsafe { nil }, m.streams.compute, 'dsa_k_cache')!
				m.nc.dsa.dsa_k_cache[sid][kv_idx] = kc
				dst_kc := unsafe { voidptr(u64(m.nc.dsa.d_dsa_k_ptrs[kv_idx]) + slot_byte_off) }
				nc_check(cuda.memcpy_sync(dst_kc, voidptr(&kc), ptr_bytes,
					cuda.cuda_memcpy_host_to_device), 'memcpy_sync(d_dsa_k_ptrs)')!

				old_v := m.nc.dsa.dsa_v_cache[sid][kv_idx]
				vc := nc_grow_dsa_buffer(old_v, new_kv_bytes, copy_kv_bytes,
					replace_live || old_v != unsafe { nil }, m.streams.compute, 'dsa_v_cache')!
				m.nc.dsa.dsa_v_cache[sid][kv_idx] = vc
				dst_vc := unsafe { voidptr(u64(m.nc.dsa.d_dsa_v_ptrs[kv_idx]) + slot_byte_off) }
				nc_check(cuda.memcpy_sync(dst_vc, voidptr(&vc), ptr_bytes,
					cuda.cuda_memcpy_host_to_device), 'memcpy_sync(d_dsa_v_ptrs)')!

				old_ik := m.nc.dsa.dsa_idx_k_cache[sid][kv_idx]
				ikc := nc_grow_dsa_buffer(old_ik, new_idx_k_bytes, copy_ik_bytes,
					replace_live || old_ik != unsafe { nil }, m.streams.compute, 'dsa_idx_k_cache')!
				m.nc.dsa.dsa_idx_k_cache[sid][kv_idx] = ikc
				dst_ikc := unsafe { voidptr(u64(m.nc.dsa.d_dsa_idx_k_ptrs[kv_idx]) + slot_byte_off) }
				nc_check(cuda.memcpy_sync(dst_ikc, voidptr(&ikc), ptr_bytes,
					cuda.cuda_memcpy_host_to_device), 'memcpy_sync(d_dsa_idx_k_ptrs)')!

				if dsa_use_fp8 {
					old_ks := m.nc.dsa.dsa_k_scale[sid][kv_idx]
					ks := nc_grow_dsa_buffer(old_ks, new_kv_sc_bytes, copy_kv_sc_bytes,
						replace_live || old_ks != unsafe { nil }, m.streams.compute, 'dsa_k_scale')!
					m.nc.dsa.dsa_k_scale[sid][kv_idx] = ks
					dst_ks := unsafe { voidptr(u64(m.nc.dsa.d_dsa_k_scale_ptrs[kv_idx]) + slot_byte_off) }
					nc_check(cuda.memcpy_sync(dst_ks, voidptr(&ks), ptr_bytes,
						cuda.cuda_memcpy_host_to_device), 'memcpy_sync(d_dsa_k_scale_ptrs)')!

					old_vs := m.nc.dsa.dsa_v_scale[sid][kv_idx]
					vs := nc_grow_dsa_buffer(old_vs, new_kv_sc_bytes, copy_kv_sc_bytes,
						replace_live || old_vs != unsafe { nil }, m.streams.compute, 'dsa_v_scale')!
					m.nc.dsa.dsa_v_scale[sid][kv_idx] = vs
					dst_vs := unsafe { voidptr(u64(m.nc.dsa.d_dsa_v_scale_ptrs[kv_idx]) + slot_byte_off) }
					nc_check(cuda.memcpy_sync(dst_vs, voidptr(&vs), ptr_bytes,
						cuda.cuda_memcpy_host_to_device), 'memcpy_sync(d_dsa_v_scale_ptrs)')!

					old_iks := m.nc.dsa.dsa_idx_k_scale[sid][kv_idx]
					iks := nc_grow_dsa_buffer(old_iks, new_ik_sc_bytes, copy_ik_sc_bytes,
						replace_live || old_iks != unsafe { nil }, m.streams.compute, 'dsa_idx_k_scale')!
					m.nc.dsa.dsa_idx_k_scale[sid][kv_idx] = iks
					dst_iks := unsafe { voidptr(u64(m.nc.dsa.d_dsa_idx_k_scale_ptrs[kv_idx]) + slot_byte_off) }
					nc_check(cuda.memcpy_sync(dst_iks, voidptr(&iks), ptr_bytes,
						cuda.cuda_memcpy_host_to_device), 'memcpy_sync(d_dsa_idx_k_scale_ptrs)')!
				}
			}
			if has_all {
				if !replace_live {
					nc_check(cuda.stream_synchronize(m.streams.compute),
						'stream_synchronize(dsa_grow_slot)')!
				}
				grew_any = true
			} else {
				nc_check(cuda.stream_synchronize(m.streams.compute),
					'stream_synchronize(dsa_alloc_slot_ptrs)')!
			}
			m.nc.dsa.dsa_slot_caps[sid] = new_cap
		}
	}
	if m.nc.weights.mtp.active {
		for m.nc.dsa.mtp_dsa_k_cache.len < m.nc.gdp.max_slots {
			m.nc.dsa.mtp_dsa_k_cache << voidptr(0)
			m.nc.dsa.mtp_dsa_v_cache << voidptr(0)
			m.nc.dsa.mtp_dsa_idx_k_cache << voidptr(0)
		}
		for m.nc.dsa.mtp_dsa_k_scale.len < m.nc.gdp.max_slots {
			m.nc.dsa.mtp_dsa_k_scale << voidptr(0)
			m.nc.dsa.mtp_dsa_v_scale << voidptr(0)
			m.nc.dsa.mtp_dsa_idx_k_scale << voidptr(0)
		}
		for m.nc.dsa.mtp_dsa_slot_caps.len < m.nc.gdp.max_slots {
			m.nc.dsa.mtp_dsa_slot_caps << 0
		}
		old_mtp_cap := m.nc.dsa.mtp_dsa_slot_caps[sid]
		has_mtp := m.nc.dsa.mtp_dsa_k_cache[sid] != unsafe { nil }
			&& m.nc.dsa.mtp_dsa_v_cache[sid] != unsafe { nil }
			&& m.nc.dsa.mtp_dsa_idx_k_cache[sid] != unsafe { nil }
			&& (!dsa_use_fp8 || (m.nc.dsa.mtp_dsa_k_scale[sid] != unsafe { nil }
				&& m.nc.dsa.mtp_dsa_v_scale[sid] != unsafe { nil }
				&& m.nc.dsa.mtp_dsa_idx_k_scale[sid] != unsafe { nil }))
		if !has_mtp || needed_pos >= old_mtp_cap {
			new_mtp_cap := nc_next_dsa_slot_cap(if has_mtp { old_mtp_cap } else { 0 }, needed_pos, max_cap)
			new_kv_bytes := u64(new_mtp_cap) * kv_row_bytes
			new_idx_k_bytes := u64(new_mtp_cap) * idx_k_row_bytes
			new_kv_sc_bytes := u64(new_mtp_cap) * kv_scale_row_bytes
			new_ik_sc_bytes := u64(new_mtp_cap) * idx_k_scale_row_bytes
			replace_mtp := has_mtp && old_mtp_cap > 0
			if replace_mtp {
				m.invalidate_nc_mtp_graph()
			}
			mut copy_rows := 0
			if replace_mtp {
				copy_rows = if sid < m.nc.dsa.mtp_dsa_kv_lens.len && m.nc.dsa.mtp_dsa_kv_lens[sid] > 0 {
					if m.nc.dsa.mtp_dsa_kv_lens[sid] < old_mtp_cap {
						m.nc.dsa.mtp_dsa_kv_lens[sid]
					} else {
						old_mtp_cap
					}
				} else {
					old_mtp_cap
				}
			}
			copy_kv_bytes := u64(copy_rows) * kv_row_bytes
			copy_ik_bytes := u64(copy_rows) * idx_k_row_bytes
			copy_kv_sc_bytes := u64(copy_rows) * kv_scale_row_bytes
			copy_ik_sc_bytes := u64(copy_rows) * idx_k_scale_row_bytes
			old_mk := m.nc.dsa.mtp_dsa_k_cache[sid]
			kc := nc_grow_dsa_buffer(old_mk, new_kv_bytes, copy_kv_bytes,
				replace_mtp || old_mk != unsafe { nil }, m.streams.compute, 'mtp_dsa_k_cache')!
			m.nc.dsa.mtp_dsa_k_cache[sid] = kc
			old_mv := m.nc.dsa.mtp_dsa_v_cache[sid]
			vc := nc_grow_dsa_buffer(old_mv, new_kv_bytes, copy_kv_bytes,
				replace_mtp || old_mv != unsafe { nil }, m.streams.compute, 'mtp_dsa_v_cache')!
			m.nc.dsa.mtp_dsa_v_cache[sid] = vc
			old_mik := m.nc.dsa.mtp_dsa_idx_k_cache[sid]
			ikc := nc_grow_dsa_buffer(old_mik, new_idx_k_bytes, copy_ik_bytes,
				replace_mtp || old_mik != unsafe { nil }, m.streams.compute, 'mtp_dsa_idx_k_cache')!
			m.nc.dsa.mtp_dsa_idx_k_cache[sid] = ikc
			if dsa_use_fp8 {
				old_mks := m.nc.dsa.mtp_dsa_k_scale[sid]
				mks := nc_grow_dsa_buffer(old_mks, new_kv_sc_bytes, copy_kv_sc_bytes,
					replace_mtp || old_mks != unsafe { nil }, m.streams.compute, 'mtp_dsa_k_scale')!
				m.nc.dsa.mtp_dsa_k_scale[sid] = mks
				old_mvs := m.nc.dsa.mtp_dsa_v_scale[sid]
				mvs := nc_grow_dsa_buffer(old_mvs, new_kv_sc_bytes, copy_kv_sc_bytes,
					replace_mtp || old_mvs != unsafe { nil }, m.streams.compute, 'mtp_dsa_v_scale')!
				m.nc.dsa.mtp_dsa_v_scale[sid] = mvs
				old_miks := m.nc.dsa.mtp_dsa_idx_k_scale[sid]
				miks := nc_grow_dsa_buffer(old_miks, new_ik_sc_bytes, copy_ik_sc_bytes,
					replace_mtp || old_miks != unsafe { nil }, m.streams.compute, 'mtp_dsa_idx_k_scale')!
				m.nc.dsa.mtp_dsa_idx_k_scale[sid] = miks
			}
			m.nc.dsa.mtp_dsa_slot_caps[sid] = new_mtp_cap
			m.update_nc_mtp_dsa_slot_ptrs(sid)!
			if has_mtp {
				mtp_grew = true
			}
		}
	}
	if mtp_grew {
		m.invalidate_nc_mtp_graph()
	}
	if grew_any {
		if m.nc.graphs.decode_graph_captured.len > 0 {
			m.nc.graphs.decode_graph.invalidate_captured()
			m.nc.graphs.decode_graph_captured.clear()
		}
		if m.nc.graphs.verify_graph_captured.len > 0 {
			m.nc.graphs.verify_graph.invalidate_captured()
			m.nc.graphs.verify_graph_captured.clear()
		}
	}
}

fn (mut m NemoChonkEngine) ensure_nemochonk_verify_slot(sid int) ! {
	if sid < 0 || sid >= m.nc.gdp.max_slots {
		return error('ensure_nemochonk_verify_slot: slot ${sid} out of range 0..${m.nc.gdp.max_slots - 1}')
	}
	for m.nc.slots.verify_slot_allocated.len < m.nc.gdp.max_slots {
		m.nc.slots.verify_gdp_conv_q << [][]voidptr{}
		m.nc.slots.verify_gdp_conv_k << [][]voidptr{}
		m.nc.slots.verify_gdp_conv_v << [][]voidptr{}
		m.nc.slots.verify_gdp_ssm_state << [][]&f32{}
		m.nc.slots.verify_hidden_f16 << voidptr(0)
		m.nc.slots.verify_slot_allocated << false
		m.nc.slots.verify_slot_stride << 0
		m.nc.slots.verify_slot_toks << []u32{}
	}
	for m.nc.slots.verify_hidden_caps.len < m.nc.gdp.max_slots {
		m.nc.slots.verify_hidden_caps << 0
	}
	for m.nc.slots.verify_hidden_large_f16.len < m.nc.gdp.max_slots {
		m.nc.slots.verify_hidden_large_f16 << voidptr(0)
	}
	if m.nc.slots.verify_slot_allocated[sid] {
		return
	}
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
	n_gdp := m.nc.gdp.gdp_ssm_state[sid].len
	mut allocs := []voidptr{cap: 8 * n_gdp * 4 + 1}
	mut committed := false
	defer {
		if !committed && allocs.len > 0 {
			m.invalidate_nc_graphs_before_free('ensure_nemochonk_verify_slot_rollback') or {
				eprintln('[nemochonk_slots] WARN: invalidate_nc_graphs_before_free(verify_slot_rollback) failed: ${err}')
			}
			for p in allocs {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
	}
	mut vq := [][]voidptr{cap: 8}
	mut vk := [][]voidptr{cap: 8}
	mut vv := [][]voidptr{cap: 8}
	mut vs := [][]&f32{cap: 8}
	for _ in 0 .. 8 {
		mut sq := []voidptr{cap: n_gdp}
		mut sk := []voidptr{cap: n_gdp}
		mut sv := []voidptr{cap: n_gdp}
		mut ss := []&f32{cap: n_gdp}
		for _ in 0 .. n_gdp {
			pq := cuda.malloc_device(conv_q_bytes)!
			allocs << pq
			sq << pq
			pk := cuda.malloc_device(conv_k_bytes)!
			allocs << pk
			sk << pk
			pv := cuda.malloc_device(conv_v_bytes)!
			allocs << pv
			sv << pv
			ps := cuda.malloc_device(ssm_bytes)!
			allocs << ps
			ss << unsafe { &f32(ps) }
		}
		vq << sq
		vk << sk
		vv << sv
		vs << ss
	}
	v_hid := cuda.malloc_device(u64(8) * u64(h) * 2)!
	allocs << v_hid
	m.nc.slots.verify_gdp_conv_q[sid] = vq
	m.nc.slots.verify_gdp_conv_k[sid] = vk
	m.nc.slots.verify_gdp_conv_v[sid] = vv
	m.nc.slots.verify_gdp_ssm_state[sid] = vs
	m.nc.slots.verify_hidden_f16[sid] = v_hid
	m.nc.slots.verify_slot_allocated[sid] = true
	committed = true

	if n_gdp > 0 {
		total_ptrs := m.nc.gdp.max_slots * 8
		if m.nc.gdp.d_verify_gdp_conv_q_ptrs.len == 0 {
			m.nc.gdp.d_verify_gdp_conv_q_ptrs = []&voidptr{cap: n_gdp}
			m.nc.gdp.d_verify_gdp_conv_k_ptrs = []&voidptr{cap: n_gdp}
			m.nc.gdp.d_verify_gdp_conv_v_ptrs = []&voidptr{cap: n_gdp}
			m.nc.gdp.d_verify_gdp_ssm_ptrs = []&voidptr{cap: n_gdp}
			zeros := []voidptr{len: total_ptrs, init: unsafe { nil }}
			for _ in 0 .. n_gdp {
				m.nc.gdp.d_verify_gdp_conv_q_ptrs << nc_alloc_ptr_table(zeros)!
				m.nc.gdp.d_verify_gdp_conv_k_ptrs << nc_alloc_ptr_table(zeros)!
				m.nc.gdp.d_verify_gdp_conv_v_ptrs << nc_alloc_ptr_table(zeros)!
				m.nc.gdp.d_verify_gdp_ssm_ptrs << nc_alloc_ptr_table(zeros)!
			}
		}
		nc_check(cuda.stream_synchronize(m.streams.compute),
			'stream_synchronize(verify_gdp_ptrs)')!
		ptr_bytes := u64(8) * u64(sizeof(voidptr))
		slot_byte_off := u64(nc_verify_slot_offset(sid, 0, m.nc.gdp.max_slots)) * u64(sizeof(voidptr))
		for gidx := 0; gidx < n_gdp; gidx++ {
			mut h_vq := []voidptr{cap: 8}
			mut h_vk := []voidptr{cap: 8}
			mut h_vv := []voidptr{cap: 8}
			mut h_vs := []voidptr{cap: 8}
			for t := 0; t < 8; t++ {
				h_vq << vq[t][gidx]
				h_vk << vk[t][gidx]
				h_vv << vv[t][gidx]
				h_vs << voidptr(vs[t][gidx])
			}
			dst_vq := unsafe { voidptr(u64(m.nc.gdp.d_verify_gdp_conv_q_ptrs[gidx]) + slot_byte_off) }
			dst_vk := unsafe { voidptr(u64(m.nc.gdp.d_verify_gdp_conv_k_ptrs[gidx]) + slot_byte_off) }
			dst_vv := unsafe { voidptr(u64(m.nc.gdp.d_verify_gdp_conv_v_ptrs[gidx]) + slot_byte_off) }
			dst_vs := unsafe { voidptr(u64(m.nc.gdp.d_verify_gdp_ssm_ptrs[gidx]) + slot_byte_off) }
			nc_check(cuda.memcpy_sync(dst_vq, voidptr(h_vq.data), ptr_bytes, 1),
				'memcpy_sync(d_verify_gdp_conv_q_ptrs)')!
			nc_check(cuda.memcpy_sync(dst_vk, voidptr(h_vk.data), ptr_bytes, 1),
				'memcpy_sync(d_verify_gdp_conv_k_ptrs)')!
			nc_check(cuda.memcpy_sync(dst_vv, voidptr(h_vv.data), ptr_bytes, 1),
				'memcpy_sync(d_verify_gdp_conv_v_ptrs)')!
			nc_check(cuda.memcpy_sync(dst_vs, voidptr(h_vs.data), ptr_bytes, 1),
				'memcpy_sync(d_verify_gdp_ssm_ptrs)')!
		}
		m.rebuild_nc_verify_gdp_layer_ptrs()!
	}
}

fn (mut m NemoChonkEngine) ensure_nemochonk_stage_slot(sid int) ! {
	if sid < 0 || sid >= m.nc.gdp.max_slots {
		return error('ensure_nemochonk_stage_slot: slot ${sid} out of range 0..${m.nc.gdp.max_slots - 1}')
	}
	for m.nc.slots.stage_gdp_conv_q.len < m.nc.gdp.max_slots {
		m.nc.slots.stage_gdp_conv_q << []voidptr{}
		m.nc.slots.stage_gdp_conv_k << []voidptr{}
		m.nc.slots.stage_gdp_conv_v << []voidptr{}
		m.nc.slots.stage_gdp_ssm_state << []&f32{}
		m.nc.slots.saved_dsa_kv_lens << 0
		m.nc.slots.saved_mtp_dsa_kv_lens << 0
		m.nc.slots.stage_slot_allocated << false
		m.nc.slots.stage_slot_valid << false
	}
	if m.nc.slots.stage_slot_allocated[sid] {
		return
	}
	cfg := m.manifest.cfg
	gdp_hv := if cfg.gdp_n_v_heads > 0 { cfg.gdp_n_v_heads } else { 32 }
	gdp_dk := if cfg.gdp_qk_head_dim > 0 { cfg.gdp_qk_head_dim } else { 128 }
	gdp_dv := if cfg.gdp_v_head_dim > 0 { cfg.gdp_v_head_dim } else { 64 }
	n_hh := if cfg.gdp_num_householder > 0 { cfg.gdp_num_householder } else { 3 }
	gdp_k := if cfg.gdp_conv_kernel_size > 0 { cfg.gdp_conv_kernel_size } else { 4 }
	conv_q_bytes := u64(gdp_hv) * u64(gdp_dk) * u64(gdp_k) * 2
	conv_k_bytes := u64(gdp_hv) * u64(n_hh) * u64(gdp_dk) * u64(gdp_k) * 2
	conv_v_bytes := u64(gdp_hv) * u64(n_hh) * u64(gdp_dv) * u64(gdp_k) * 2
	ssm_bytes := u64(gdp_hv) * u64(gdp_dk) * u64(gdp_dv) * 4
	n_gdp := m.nc.gdp.gdp_ssm_state[sid].len
	mut allocs := []voidptr{cap: n_gdp * 4}
	mut committed := false
	defer {
		if !committed && allocs.len > 0 {
			m.invalidate_nc_graphs_before_free('ensure_nemochonk_stage_slot_rollback') or {
				eprintln('[nemochonk_slots] WARN: invalidate_nc_graphs_before_free(stage_slot_rollback) failed: ${err}')
			}
			for p in allocs {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
	}
	mut sq := []voidptr{cap: n_gdp}
	mut sk := []voidptr{cap: n_gdp}
	mut sv := []voidptr{cap: n_gdp}
	mut ss := []&f32{cap: n_gdp}
	for _ in 0 .. n_gdp {
		pq := cuda.malloc_device(conv_q_bytes)!
		allocs << pq
		sq << pq
		pk := cuda.malloc_device(conv_k_bytes)!
		allocs << pk
		sk << pk
		pv := cuda.malloc_device(conv_v_bytes)!
		allocs << pv
		sv << pv
		ps := cuda.malloc_device(ssm_bytes)!
		allocs << ps
		ss << unsafe { &f32(ps) }
	}
	m.nc.slots.stage_gdp_conv_q[sid] = sq
	m.nc.slots.stage_gdp_conv_k[sid] = sk
	m.nc.slots.stage_gdp_conv_v[sid] = sv
	m.nc.slots.stage_gdp_ssm_state[sid] = ss
	m.nc.slots.stage_slot_allocated[sid] = true
	committed = true
	m.update_nc_stage_gdp_slot_ptrs(sid)!
}

pub fn (mut m NemoChonkEngine) snapshot_nemochonk_slot(sid int) ! {
	if sid < 0 || sid >= m.nc.gdp.max_slots {
		return error('snapshot_nemochonk_slot: slot ${sid} out of range 0..${m.nc.gdp.max_slots - 1}')
	}
	m.ensure_nemochonk_stage_slot(sid)!
	cfg := m.manifest.cfg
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
	n_gdp := m.nc.gdp.gdp_ssm_state[sid].len
	if n_gdp > 0 && m.nc.gdp.d_stage_gdp_ssm_layer_ptrs != unsafe { nil }
		&& m.nc.gdp.d_gdp_ssm_layer_ptrs != unsafe { nil } {
		conv_s := nc_gdp_state_conv_s(gdp_k)
		nc_check(cuda.nc_gdp_copy_slot(i32(n_gdp), i32(sid),
			u64(gdp_hv) * u64(gdp_dk) * u64(conv_s) * 2,
			u64(gdp_hv) * u64(n_hh) * u64(gdp_dk) * u64(conv_s) * 2,
			u64(gdp_hv) * u64(n_hh) * u64(gdp_dv) * u64(conv_s) * 2, ssm_bytes,
			m.nc.gdp.d_stage_gdp_conv_q_layer_ptrs, m.nc.gdp.d_stage_gdp_conv_k_layer_ptrs,
			m.nc.gdp.d_stage_gdp_conv_v_layer_ptrs, m.nc.gdp.d_stage_gdp_ssm_layer_ptrs,
			m.nc.gdp.d_gdp_conv_q_layer_ptrs, m.nc.gdp.d_gdp_conv_k_layer_ptrs,
			m.nc.gdp.d_gdp_conv_v_layer_ptrs, m.nc.gdp.d_gdp_ssm_layer_ptrs, stream),
			'nc_gdp_copy_slot(snapshot)')!
	} else {
		for i := 0; i < n_gdp; i++ {
			nc_check(cuda.memcpy_async(m.nc.slots.stage_gdp_conv_q[sid][i], m.nc.gdp.gdp_conv_q[sid][i],
				conv_q_bytes, cuda.cuda_memcpy_device_to_device, stream), 'snapshot(gdp_conv_q)')!
			nc_check(cuda.memcpy_async(m.nc.slots.stage_gdp_conv_k[sid][i], m.nc.gdp.gdp_conv_k[sid][i],
				conv_k_bytes, cuda.cuda_memcpy_device_to_device, stream), 'snapshot(gdp_conv_k)')!
			nc_check(cuda.memcpy_async(m.nc.slots.stage_gdp_conv_v[sid][i], m.nc.gdp.gdp_conv_v[sid][i],
				conv_v_bytes, cuda.cuda_memcpy_device_to_device, stream), 'snapshot(gdp_conv_v)')!
			nc_check(cuda.memcpy_async(voidptr(m.nc.slots.stage_gdp_ssm_state[sid][i]),
				voidptr(m.nc.gdp.gdp_ssm_state[sid][i]), ssm_bytes, cuda.cuda_memcpy_device_to_device,
				stream), 'snapshot(gdp_ssm_state)')!
		}
	}
	m.nc.slots.saved_dsa_kv_lens[sid] = m.nc.dsa.dsa_kv_lens[sid]
	if sid < m.nc.dsa.mtp_dsa_kv_lens.len && sid < m.nc.slots.saved_mtp_dsa_kv_lens.len {
		m.nc.slots.saved_mtp_dsa_kv_lens[sid] = m.nc.dsa.mtp_dsa_kv_lens[sid]
	}
	m.nc.slots.stage_slot_valid[sid] = true
}

pub fn (mut m NemoChonkEngine) restore_nemochonk_slot(sid int) ! {
	if sid < 0 || sid >= m.nc.gdp.max_slots {
		return error('restore_nemochonk_slot: slot ${sid} out of range 0..${m.nc.gdp.max_slots - 1}')
	}
	if sid >= m.nc.slots.stage_slot_valid.len || !m.nc.slots.stage_slot_valid[sid] {
		return error('restore_nemochonk_slot: slot ${sid} has no valid snapshot')
	}
	cfg := m.manifest.cfg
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
	n_gdp := m.nc.gdp.gdp_ssm_state[sid].len
	if n_gdp > 0 && m.nc.gdp.d_stage_gdp_ssm_layer_ptrs != unsafe { nil }
		&& m.nc.gdp.d_gdp_ssm_layer_ptrs != unsafe { nil } {
		conv_s := nc_gdp_state_conv_s(gdp_k)
		nc_check(cuda.nc_gdp_copy_slot(i32(n_gdp), i32(sid),
			u64(gdp_hv) * u64(gdp_dk) * u64(conv_s) * 2,
			u64(gdp_hv) * u64(n_hh) * u64(gdp_dk) * u64(conv_s) * 2,
			u64(gdp_hv) * u64(n_hh) * u64(gdp_dv) * u64(conv_s) * 2, ssm_bytes,
			m.nc.gdp.d_gdp_conv_q_layer_ptrs, m.nc.gdp.d_gdp_conv_k_layer_ptrs,
			m.nc.gdp.d_gdp_conv_v_layer_ptrs, m.nc.gdp.d_gdp_ssm_layer_ptrs,
			m.nc.gdp.d_stage_gdp_conv_q_layer_ptrs, m.nc.gdp.d_stage_gdp_conv_k_layer_ptrs,
			m.nc.gdp.d_stage_gdp_conv_v_layer_ptrs, m.nc.gdp.d_stage_gdp_ssm_layer_ptrs, stream),
			'nc_gdp_copy_slot(restore)')!
	} else {
		for i := 0; i < n_gdp; i++ {
			nc_check(cuda.memcpy_async(m.nc.gdp.gdp_conv_q[sid][i], m.nc.slots.stage_gdp_conv_q[sid][i],
				conv_q_bytes, cuda.cuda_memcpy_device_to_device, stream), 'restore(gdp_conv_q)')!
			nc_check(cuda.memcpy_async(m.nc.gdp.gdp_conv_k[sid][i], m.nc.slots.stage_gdp_conv_k[sid][i],
				conv_k_bytes, cuda.cuda_memcpy_device_to_device, stream), 'restore(gdp_conv_k)')!
			nc_check(cuda.memcpy_async(m.nc.gdp.gdp_conv_v[sid][i], m.nc.slots.stage_gdp_conv_v[sid][i],
				conv_v_bytes, cuda.cuda_memcpy_device_to_device, stream), 'restore(gdp_conv_v)')!
			nc_check(cuda.memcpy_async(voidptr(m.nc.gdp.gdp_ssm_state[sid][i]),
				voidptr(m.nc.slots.stage_gdp_ssm_state[sid][i]), ssm_bytes,
				cuda.cuda_memcpy_device_to_device, stream), 'restore(gdp_ssm_state)')!
		}
	}
	m.nc.dsa.dsa_kv_lens[sid] = m.nc.slots.saved_dsa_kv_lens[sid]
	if sid < m.nc.dsa.mtp_dsa_kv_lens.len && sid < m.nc.slots.saved_mtp_dsa_kv_lens.len {
		m.nc.dsa.mtp_dsa_kv_lens[sid] = m.nc.slots.saved_mtp_dsa_kv_lens[sid]
	}
	if sid < m.nc.slots.pending_mtp_valid.len {
		m.nc.slots.pending_mtp_valid[sid] = false
	}
	if sid < m.nc.slots.pending_mtp_pos.len {
		m.nc.slots.pending_mtp_pos[sid] = 0
	}
	if sid < m.nc.slots.verify_slot_toks.len {
		m.nc.slots.verify_slot_toks[sid].clear()
	}
}

fn (mut m NemoChonkEngine) ensure_nemochonk_verify_hidden_large(sid int, stride int) ! {
	if sid < 0 || sid >= m.nc.gdp.max_slots {
		return error('ensure_nemochonk_verify_hidden_large: slot ${sid} out of range 0..${m.nc.gdp.max_slots - 1}')
	}
	for m.nc.slots.verify_hidden_caps.len < m.nc.gdp.max_slots {
		m.nc.slots.verify_hidden_caps << 0
	}
	for m.nc.slots.verify_hidden_large_f16.len < m.nc.gdp.max_slots {
		m.nc.slots.verify_hidden_large_f16 << voidptr(0)
	}
	for m.nc.slots.verify_slot_toks.len < m.nc.gdp.max_slots {
		m.nc.slots.verify_slot_toks << []u32{}
	}
	for m.nc.slots.verify_slot_stride.len < m.nc.gdp.max_slots {
		m.nc.slots.verify_slot_stride << 0
	}
	if m.nc.slots.verify_hidden_large_f16[sid] != unsafe { nil } && m.nc.slots.verify_hidden_caps[sid] >= stride {
		return
	}
	h := if m.manifest.cfg.hidden_size > 0 { m.manifest.cfg.hidden_size } else { 4096 }
	old_ptr := m.nc.slots.verify_hidden_large_f16[sid]
	new_ptr := cuda.malloc_device(u64(stride) * u64(h) * 2)!
	if old_ptr != unsafe { nil } {
		nc_check(cuda.stream_synchronize(m.streams.compute),
			'stream_synchronize(verify_hidden_large_grow)') or {
			cuda.free_device(new_ptr)
			return err
		}
		m.invalidate_nc_graphs_before_free('ensure_nemochonk_verify_hidden_large') or {
			cuda.free_device(new_ptr)
			return err
		}
		cuda.free_device(old_ptr)
	}
	m.nc.slots.verify_hidden_large_f16[sid] = new_ptr
	m.nc.slots.verify_hidden_caps[sid] = stride
}
