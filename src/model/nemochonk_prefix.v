// NemoChonk prefix caching: GDP milestone D2H/H2D and chunked DSA KV page export/import.
module model

import cuda
import loader

const nc_dsa_page_magic = u32(0x4E434453) // "NCDS"
const nc_dsa_page_version = u32(1)
const nc_dsa_page_hdr_bytes = 40

fn nc_gdp_layer_strides(cfg loader.ModelConfig) (u64, u64, u64, u64) {
	gdp_hv := if cfg.gdp_n_v_heads > 0 { cfg.gdp_n_v_heads } else { 32 }
	gdp_dk := if cfg.gdp_qk_head_dim > 0 { cfg.gdp_qk_head_dim } else { 128 }
	gdp_dv := if cfg.gdp_v_head_dim > 0 { cfg.gdp_v_head_dim } else { 64 }
	n_hh := if cfg.gdp_num_householder > 0 { cfg.gdp_num_householder } else { 3 }
	gdp_k := if cfg.gdp_conv_kernel_size > 0 { cfg.gdp_conv_kernel_size } else { 4 }
	conv_s := nc_gdp_state_conv_s(gdp_k)
	conv_q_bytes := u64(gdp_hv) * u64(gdp_dk) * u64(conv_s) * 2
	conv_k_bytes := u64(gdp_hv) * u64(n_hh) * u64(gdp_dk) * u64(conv_s) * 2
	conv_v_bytes := u64(gdp_hv) * u64(n_hh) * u64(gdp_dv) * u64(conv_s) * 2
	ssm_bytes := u64(gdp_hv) * u64(gdp_dk) * u64(gdp_dv) * 4
	return conv_q_bytes, conv_k_bytes, conv_v_bytes, ssm_bytes
}

fn nc_gdp_layer_count(m &Qwen4ExpModel) int {
	mut n_gdp := 0
	for sp in m.manifest.cfg.layer_specs {
		if sp.has_gdp {
			n_gdp++
		}
	}
	if n_gdp > 0 {
		return n_gdp
	}
	if m.nc.gdp_ssm_state.len > 0 {
		return m.nc.gdp_ssm_state[0].len
	}
	return 0
}

fn nc_dsa_layer_count(m &Qwen4ExpModel) int {
	mut n_dsa := 0
	for sp in m.manifest.cfg.layer_specs {
		if sp.has_dsa {
			n_dsa++
		}
	}
	if n_dsa > 0 {
		return n_dsa
	}
	if m.nc.dsa_k_cache.len > 0 {
		return m.nc.dsa_k_cache[0].len
	}
	return 0
}

fn nc_dsa_row_bytes(cfg loader.ModelConfig, dsa_use_fp8 bool) (u64, u64, u64, u64) {
	kv_heads := if cfg.num_key_value_heads > 0 { cfg.num_key_value_heads } else { 1 }
	hd := if cfg.head_dim > 0 { cfg.head_dim } else { 256 }
	dsa_hd := if cfg.dsa_head_dim > 0 { cfg.dsa_head_dim } else { 128 }
	kv_row_bytes := if dsa_use_fp8 { u64(kv_heads * hd) } else { u64(kv_heads * hd) * 2 }
	idx_k_row_bytes := if dsa_use_fp8 { u64(dsa_hd) } else { u64(dsa_hd) * 2 }
	kv_scale_row_bytes := if dsa_use_fp8 { u64(kv_heads) * 4 } else { u64(0) }
	idx_k_scale_row_bytes := if dsa_use_fp8 { u64(4) } else { u64(0) }
	return kv_row_bytes, idx_k_row_bytes, kv_scale_row_bytes, idx_k_scale_row_bytes
}

fn nc_dsa_page_payload_bytes(n_dsa int, page_size int, dsa_use_fp8 bool, kv_rb u64, ik_rb u64, kvs_rb u64, iks_rb u64) u64 {
	if n_dsa <= 0 || page_size <= 0 {
		return 0
	}
	ps := u64(page_size)
	mut per_layer := ps * (kv_rb * 2 + ik_rb)
	if dsa_use_fp8 {
		per_layer += ps * (kvs_rb * 2 + iks_rb)
	}
	return u64(n_dsa) * per_layer
}

@[inline]
fn nc_put_u32_le(mut buf []u8, off int, val u32) {
	buf[off] = u8(val & 0xFF)
	buf[off + 1] = u8((val >> 8) & 0xFF)
	buf[off + 2] = u8((val >> 16) & 0xFF)
	buf[off + 3] = u8((val >> 24) & 0xFF)
}

@[inline]
fn nc_get_u32_le(buf []u8, off int) u32 {
	return u32(buf[off]) | (u32(buf[off + 1]) << 8) | (u32(buf[off + 2]) << 16) | (u32(buf[off + 3]) << 24)
}

fn nc_write_dsa_page_header(mut buf []u8, page_size int, n_dsa int, dsa_use_fp8 bool, kv_rb u64, ik_rb u64, kvs_rb u64, iks_rb u64) {
	nc_put_u32_le(mut buf, 0, nc_dsa_page_magic)
	nc_put_u32_le(mut buf, 4, nc_dsa_page_version)
	nc_put_u32_le(mut buf, 8, u32(page_size))
	nc_put_u32_le(mut buf, 12, u32(n_dsa))
	nc_put_u32_le(mut buf, 16, if dsa_use_fp8 { u32(1) } else { u32(0) })
	nc_put_u32_le(mut buf, 20, u32(kv_rb))
	nc_put_u32_le(mut buf, 24, u32(ik_rb))
	nc_put_u32_le(mut buf, 28, u32(kvs_rb))
	nc_put_u32_le(mut buf, 32, u32(iks_rb))
	nc_put_u32_le(mut buf, 36, 0)
}

fn nc_validate_dsa_page_header(m &Qwen4ExpModel, data []u8) !(int, int, bool, u64, u64, u64, u64) {
	if data.len < nc_dsa_page_hdr_bytes {
		return error('nc_dsa_page: truncated header (${data.len} < ${nc_dsa_page_hdr_bytes})')
	}
	magic := nc_get_u32_le(data, 0)
	if magic != nc_dsa_page_magic {
		return error('nc_dsa_page: bad magic 0x${magic:x}')
	}
	ver := nc_get_u32_le(data, 4)
	if ver != nc_dsa_page_version {
		return error('nc_dsa_page: unsupported version ${ver}')
	}
	page_size := int(nc_get_u32_le(data, 8))
	n_dsa := int(nc_get_u32_le(data, 12))
	fp8_flag := nc_get_u32_le(data, 16)
	if page_size <= 0 || n_dsa <= 0 || (fp8_flag != 0 && fp8_flag != 1) {
		return error('nc_dsa_page: invalid header fields ps=${page_size} n_dsa=${n_dsa} fp8=${fp8_flag}')
	}
	dsa_use_fp8 := fp8_flag == 1
	exp_n_dsa := nc_dsa_layer_count(m)
	if n_dsa != exp_n_dsa {
		return error('nc_dsa_page: n_dsa mismatch got=${n_dsa} want=${exp_n_dsa}')
	}
	if dsa_use_fp8 != m.nc.dsa_use_fp8 {
		return error('nc_dsa_page: dsa_use_fp8 mismatch got=${dsa_use_fp8} want=${m.nc.dsa_use_fp8}')
	}
	kv_rb := u64(nc_get_u32_le(data, 20))
	ik_rb := u64(nc_get_u32_le(data, 24))
	kvs_rb := u64(nc_get_u32_le(data, 28))
	iks_rb := u64(nc_get_u32_le(data, 32))
	exp_kv, exp_ik, exp_kvs, exp_iks := nc_dsa_row_bytes(m.manifest.cfg, dsa_use_fp8)
	if kv_rb != exp_kv || ik_rb != exp_ik || kvs_rb != exp_kvs || iks_rb != exp_iks {
		return error('nc_dsa_page: row bytes mismatch')
	}
	want_payload := nc_dsa_page_payload_bytes(n_dsa, page_size, dsa_use_fp8, kv_rb, ik_rb, kvs_rb,
		iks_rb)
	want_total := u64(nc_dsa_page_hdr_bytes) + want_payload
	if u64(data.len) != want_total {
		return error('nc_dsa_page: length mismatch got=${data.len} want=${want_total}')
	}
	return page_size, n_dsa, dsa_use_fp8, kv_rb, ik_rb, kvs_rb, iks_rb
}

pub fn (m &Qwen4ExpModel) nc_gdp_milestone_bytes() u64 {
	n_gdp := nc_gdp_layer_count(m)
	if n_gdp <= 0 || m.nc.gdp_ssm_state.len == 0 || m.nc.gdp_conv_q.len == 0
		|| m.nc.gdp_conv_k.len == 0 || m.nc.gdp_conv_v.len == 0 {
		return 0
	}
	cq_b, ck_b, cv_b, ssm_b := nc_gdp_layer_strides(m.manifest.cfg)
	return u64(n_gdp) * (cq_b + ck_b + cv_b + ssm_b)
}

fn (m &Qwen4ExpModel) collect_nc_gdp_milestone_transfers(slot int, host_buf voidptr, is_d2h bool) !([]voidptr, []voidptr, []u64) {
	n_gdp := nc_gdp_layer_count(m)
	if n_gdp <= 0 {
		return error('nc_gdp_milestone: no GDP layers configured')
	}
	if slot < 0 || slot >= m.nc.max_slots || slot >= m.nc.gdp_ssm_state.len
		|| slot >= m.nc.gdp_conv_q.len || slot >= m.nc.gdp_conv_k.len || slot >= m.nc.gdp_conv_v.len {
		return error('nc_gdp_milestone: slot ${slot} out of range (max_slots=${m.nc.max_slots})')
	}
	if host_buf == unsafe { nil } {
		return error('nc_gdp_milestone: nil host slab buffer for slot ${slot}')
	}
	if m.nc.gdp_conv_q[slot].len < n_gdp || m.nc.gdp_conv_k[slot].len < n_gdp
		|| m.nc.gdp_conv_v[slot].len < n_gdp || m.nc.gdp_ssm_state[slot].len < n_gdp {
		return error('nc_gdp_milestone: slot ${slot} layer buffer len < n_gdp=${n_gdp}')
	}
	cq_b, ck_b, cv_b, ssm_b := nc_gdp_layer_strides(m.manifest.cfg)
	mut dsts := []voidptr{cap: n_gdp * 4}
	mut srcs := []voidptr{cap: n_gdp * 4}
	mut sizes := []u64{cap: n_gdp * 4}
	mut off := u64(0)
	for li := 0; li < n_gdp; li++ {
		dq := m.nc.gdp_conv_q[slot][li]
		dk := m.nc.gdp_conv_k[slot][li]
		dv := m.nc.gdp_conv_v[slot][li]
		ds := voidptr(m.nc.gdp_ssm_state[slot][li])
		if dq == unsafe { nil } || dk == unsafe { nil } || dv == unsafe { nil }
			|| ds == unsafe { nil } {
			return error('nc_gdp_milestone: nil device GDP state at slot=${slot} layer=${li}')
		}
		if is_d2h {
			dsts << unsafe { voidptr(u64(host_buf) + off) }
			srcs << dq
			sizes << cq_b
			off += cq_b
			dsts << unsafe { voidptr(u64(host_buf) + off) }
			srcs << dk
			sizes << ck_b
			off += ck_b
			dsts << unsafe { voidptr(u64(host_buf) + off) }
			srcs << dv
			sizes << cv_b
			off += cv_b
			dsts << unsafe { voidptr(u64(host_buf) + off) }
			srcs << ds
			sizes << ssm_b
			off += ssm_b
		} else {
			dsts << dq
			srcs << unsafe { voidptr(u64(host_buf) + off) }
			sizes << cq_b
			off += cq_b
			dsts << dk
			srcs << unsafe { voidptr(u64(host_buf) + off) }
			sizes << ck_b
			off += ck_b
			dsts << dv
			srcs << unsafe { voidptr(u64(host_buf) + off) }
			sizes << cv_b
			off += cv_b
			dsts << ds
			srcs << unsafe { voidptr(u64(host_buf) + off) }
			sizes << ssm_b
			off += ssm_b
		}
	}
	return dsts, srcs, sizes
}

pub fn (mut m Qwen4ExpModel) snapshot_nc_slot_milestone(slot int, gdn_dst voidptr) !([]i64, int) {
	if slot < 0 || slot >= m.nc.max_slots {
		return error('snapshot_slot_milestone(nemochonk): slot ${slot} out of range 0..${m.nc.max_slots - 1}')
	}
	gdn_bytes := m.nc_gdp_milestone_bytes()
	if gdn_bytes == 0 {
		return error('snapshot_slot_milestone(nemochonk): GDP buffers not allocated for slot ${slot}')
	}
	if !m.device_arena.dry_run && cuda.is_cuda_enabled() {
		dsts, srcs, sizes := m.collect_nc_gdp_milestone_transfers(slot, gdn_dst, true)!
		rc := cuda.memcpy_batch_async(unsafe { &dsts[0] }, unsafe { &srcs[0] },
			unsafe { &sizes[0] }, dsts.len, cuda.cuda_memcpy_device_to_host,
			voidptr(m.streams.compute))
		if rc != 0 {
			return error('snapshot_slot_milestone(nemochonk) batch d2h failed (count=${dsts.len}): rc=${rc}')
		}
		rc_sync := cuda.stream_synchronize(m.streams.compute)
		if rc_sync != 0 {
			return error('snapshot_slot_milestone(nemochonk) stream_synchronize failed: rc=${rc_sync}')
		}
	}
	dsa_len := if slot < m.nc.dsa_kv_lens.len { m.nc.dsa_kv_lens[slot] } else { 0 }
	return []i64{}, dsa_len
}

pub fn (mut m Qwen4ExpModel) restore_nc_slot_milestone(slot int, gdn_src voidptr, hist []i64, photon_coarse_len int) ! {
	_ = hist
	_ = photon_coarse_len
	if slot < 0 || slot >= m.nc.max_slots {
		return error('restore_slot_milestone(nemochonk): slot ${slot} out of range 0..${m.nc.max_slots - 1}')
	}
	gdn_bytes := m.nc_gdp_milestone_bytes()
	if gdn_bytes == 0 {
		return error('restore_slot_milestone(nemochonk): GDP buffers not allocated for slot ${slot}')
	}
	if !m.device_arena.dry_run && cuda.is_cuda_enabled() {
		dsts, srcs, sizes := m.collect_nc_gdp_milestone_transfers(slot, gdn_src, false)!
		rc := cuda.memcpy_batch_async(unsafe { &dsts[0] }, unsafe { &srcs[0] },
			unsafe { &sizes[0] }, dsts.len, cuda.cuda_memcpy_host_to_device,
			voidptr(m.streams.compute))
		if rc != 0 {
			return error('restore_slot_milestone(nemochonk) batch h2d failed (count=${dsts.len}): rc=${rc}')
		}
		rc_sync := cuda.stream_synchronize(m.streams.compute)
		if rc_sync != 0 {
			return error('restore_slot_milestone(nemochonk) stream_synchronize failed: rc=${rc_sync}')
		}
	}
	if slot < m.nc.stage_slot_valid.len {
		m.nc.stage_slot_valid[slot] = false
	}
	if slot < m.nc.mtp_dsa_kv_lens.len {
		m.nc.mtp_dsa_kv_lens[slot] = 0
	}
	if slot < m.nc.pending_mtp_valid.len {
		m.nc.pending_mtp_valid[slot] = false
	}
	if slot < m.nc.pending_mtp_pos.len {
		m.nc.pending_mtp_pos[slot] = 0
	}
	if slot < m.nc.verify_slot_toks.len {
		m.nc.verify_slot_toks[slot].clear()
	}
}

pub fn (mut m Qwen4ExpModel) export_nc_dsa_page_slice(sid int, page_idx int, page_size int) ![]u8 {
	if sid < 0 || sid >= m.nc.max_slots || sid >= m.nc.dsa_k_cache.len
		|| sid >= m.nc.dsa_v_cache.len || sid >= m.nc.dsa_idx_k_cache.len {
		return error('export_nc_dsa_page_slice: slot ${sid} out of range')
	}
	if page_idx < 0 || page_size <= 0 {
		return error('export_nc_dsa_page_slice: invalid page_idx=${page_idx} page_size=${page_size}')
	}
	n_dsa := nc_dsa_layer_count(m)
	if n_dsa <= 0 {
		return error('export_nc_dsa_page_slice: no DSA layers configured')
	}
	start_tok := page_idx * page_size
	end_tok := start_tok + page_size
	slot_cap := if sid < m.nc.dsa_slot_caps.len { m.nc.dsa_slot_caps[sid] } else { 0 }
	if end_tok > slot_cap {
		return error('export_nc_dsa_page_slice: slot=${sid} range ${start_tok}..${end_tok} exceeds slot_cap=${slot_cap}')
	}
	dsa_use_fp8 := m.nc.dsa_use_fp8
	kv_rb, ik_rb, kvs_rb, iks_rb := nc_dsa_row_bytes(m.manifest.cfg, dsa_use_fp8)
	payload_bytes := nc_dsa_page_payload_bytes(n_dsa, page_size, dsa_use_fp8, kv_rb, ik_rb, kvs_rb,
		iks_rb)
	total_bytes := u64(nc_dsa_page_hdr_bytes) + payload_bytes
	mut buf := []u8{len: int(total_bytes)}
	nc_write_dsa_page_header(mut buf, page_size, n_dsa, dsa_use_fp8, kv_rb, ik_rb, kvs_rb, iks_rb)
	if !m.device_arena.dry_run && cuda.is_cuda_enabled() {
		if m.nc.dsa_k_cache[sid].len < n_dsa || m.nc.dsa_v_cache[sid].len < n_dsa
			|| m.nc.dsa_idx_k_cache[sid].len < n_dsa {
			return error('export_nc_dsa_page_slice: slot ${sid} missing DSA cache layers')
		}
		if dsa_use_fp8 && (sid >= m.nc.dsa_k_scale.len || sid >= m.nc.dsa_v_scale.len
			|| sid >= m.nc.dsa_idx_k_scale.len || m.nc.dsa_k_scale[sid].len < n_dsa
			|| m.nc.dsa_v_scale[sid].len < n_dsa || m.nc.dsa_idx_k_scale[sid].len < n_dsa) {
			return error('export_nc_dsa_page_slice: slot ${sid} missing FP8 DSA scale layers')
		}
		ps := u64(page_size)
		st := u64(start_tok)
		kv_b := ps * kv_rb
		ik_b := ps * ik_rb
		kvs_b := ps * kvs_rb
		iks_b := ps * iks_rb
		n_per := if dsa_use_fp8 { 6 } else { 3 }
		mut dsts := []voidptr{cap: n_dsa * n_per}
		mut srcs := []voidptr{cap: n_dsa * n_per}
		mut sizes := []u64{cap: n_dsa * n_per}
		mut off := u64(nc_dsa_page_hdr_bytes)
		for li := 0; li < n_dsa; li++ {
			dk := m.nc.dsa_k_cache[sid][li]
			dv := m.nc.dsa_v_cache[sid][li]
			di := m.nc.dsa_idx_k_cache[sid][li]
			if dk == unsafe { nil } || dv == unsafe { nil } || di == unsafe { nil } {
				return error('export_nc_dsa_page_slice: nil DSA buffer at slot=${sid} layer=${li}')
			}
			dsts << unsafe { voidptr(u64(buf.data) + off) }
			srcs << unsafe { voidptr(u64(dk) + st * kv_rb) }
			sizes << kv_b
			off += kv_b
			dsts << unsafe { voidptr(u64(buf.data) + off) }
			srcs << unsafe { voidptr(u64(dv) + st * kv_rb) }
			sizes << kv_b
			off += kv_b
			dsts << unsafe { voidptr(u64(buf.data) + off) }
			srcs << unsafe { voidptr(u64(di) + st * ik_rb) }
			sizes << ik_b
			off += ik_b
			if dsa_use_fp8 {
				dks := m.nc.dsa_k_scale[sid][li]
				dvs := m.nc.dsa_v_scale[sid][li]
				dis := m.nc.dsa_idx_k_scale[sid][li]
				if dks == unsafe { nil } || dvs == unsafe { nil } || dis == unsafe { nil } {
					return error('export_nc_dsa_page_slice: nil FP8 DSA scale at slot=${sid} layer=${li}')
				}
				dsts << unsafe { voidptr(u64(buf.data) + off) }
				srcs << unsafe { voidptr(u64(dks) + st * kvs_rb) }
				sizes << kvs_b
				off += kvs_b
				dsts << unsafe { voidptr(u64(buf.data) + off) }
				srcs << unsafe { voidptr(u64(dvs) + st * kvs_rb) }
				sizes << kvs_b
				off += kvs_b
				dsts << unsafe { voidptr(u64(buf.data) + off) }
				srcs << unsafe { voidptr(u64(dis) + st * iks_rb) }
				sizes << iks_b
				off += iks_b
			}
		}
		rc := cuda.memcpy_batch_async(unsafe { &dsts[0] }, unsafe { &srcs[0] },
			unsafe { &sizes[0] }, dsts.len, cuda.cuda_memcpy_device_to_host,
			voidptr(m.streams.compute))
		if rc != 0 {
			return error('export_nc_dsa_page_slice: batch d2h failed (count=${dsts.len}): rc=${rc}')
		}
		rc_sync := cuda.stream_synchronize(m.streams.compute)
		if rc_sync != 0 {
			return error('export_nc_dsa_page_slice: stream_synchronize failed: rc=${rc_sync}')
		}
	}
	return buf
}

pub fn (mut m Qwen4ExpModel) import_nc_dsa_page_slice(sid int, page_idx int, data []u8) ! {
	if sid < 0 || sid >= m.nc.max_slots {
		return error('import_nc_dsa_page_slice: slot ${sid} out of range')
	}
	if page_idx < 0 {
		return error('import_nc_dsa_page_slice: invalid page_idx=${page_idx}')
	}
	page_size, n_dsa, dsa_use_fp8, kv_rb, ik_rb, kvs_rb, iks_rb := nc_validate_dsa_page_header(m,
		data)!
	start_tok := page_idx * page_size
	needed_pos := start_tok + page_size - 1
	if !m.device_arena.dry_run && cuda.is_cuda_enabled() {
		m.ensure_nemochonk_dsa_slot_cap(sid, needed_pos)!
		ps := u64(page_size)
		st := u64(start_tok)
		kv_b := ps * kv_rb
		ik_b := ps * ik_rb
		kvs_b := ps * kvs_rb
		iks_b := ps * iks_rb
		n_per := if dsa_use_fp8 { 6 } else { 3 }
		mut dsts := []voidptr{cap: n_dsa * n_per}
		mut srcs := []voidptr{cap: n_dsa * n_per}
		mut sizes := []u64{cap: n_dsa * n_per}
		mut off := u64(nc_dsa_page_hdr_bytes)
		for li := 0; li < n_dsa; li++ {
			dk := m.nc.dsa_k_cache[sid][li]
			dv := m.nc.dsa_v_cache[sid][li]
			di := m.nc.dsa_idx_k_cache[sid][li]
			if dk == unsafe { nil } || dv == unsafe { nil } || di == unsafe { nil } {
				return error('import_nc_dsa_page_slice: nil DSA buffer at slot=${sid} layer=${li}')
			}
			dsts << unsafe { voidptr(u64(dk) + st * kv_rb) }
			srcs << unsafe { voidptr(u64(data.data) + off) }
			sizes << kv_b
			off += kv_b
			dsts << unsafe { voidptr(u64(dv) + st * kv_rb) }
			srcs << unsafe { voidptr(u64(data.data) + off) }
			sizes << kv_b
			off += kv_b
			dsts << unsafe { voidptr(u64(di) + st * ik_rb) }
			srcs << unsafe { voidptr(u64(data.data) + off) }
			sizes << ik_b
			off += ik_b
			if dsa_use_fp8 {
				dks := m.nc.dsa_k_scale[sid][li]
				dvs := m.nc.dsa_v_scale[sid][li]
				dis := m.nc.dsa_idx_k_scale[sid][li]
				if dks == unsafe { nil } || dvs == unsafe { nil } || dis == unsafe { nil } {
					return error('import_nc_dsa_page_slice: nil FP8 DSA scale at slot=${sid} layer=${li}')
				}
				dsts << unsafe { voidptr(u64(dks) + st * kvs_rb) }
				srcs << unsafe { voidptr(u64(data.data) + off) }
				sizes << kvs_b
				off += kvs_b
				dsts << unsafe { voidptr(u64(dvs) + st * kvs_rb) }
				srcs << unsafe { voidptr(u64(data.data) + off) }
				sizes << kvs_b
				off += kvs_b
				dsts << unsafe { voidptr(u64(dis) + st * iks_rb) }
				srcs << unsafe { voidptr(u64(data.data) + off) }
				sizes << iks_b
				off += iks_b
			}
		}
		rc := cuda.memcpy_batch_async(unsafe { &dsts[0] }, unsafe { &srcs[0] },
			unsafe { &sizes[0] }, dsts.len, cuda.cuda_memcpy_host_to_device,
			voidptr(m.streams.compute))
		if rc != 0 {
			return error('import_nc_dsa_page_slice: batch h2d failed (count=${dsts.len}): rc=${rc}')
		}
		rc_sync := cuda.stream_synchronize(m.streams.compute)
		if rc_sync != 0 {
			return error('import_nc_dsa_page_slice: stream_synchronize failed: rc=${rc_sync}')
		}
	}
}

pub fn (mut m Qwen4ExpModel) capture_nc_prefix_pages(sid int, page_ids []int, page_size int) ! {
	if page_ids.len == 0 || page_size <= 0 {
		return
	}
	if nc_dsa_layer_count(m) <= 0 {
		return
	}
	for pi, pid in page_ids {
		if pid < 0 {
			return error('capture_nc_prefix_pages: invalid pid=${pid} at index ${pi}')
		}
		slice := m.export_nc_dsa_page_slice(sid, pi, page_size)!
		m.nc.dsa_page_cache[pid] = slice
	}
}

pub fn (mut m Qwen4ExpModel) restore_nc_prefix_pages(sid int, page_ids []int, page_size int) ! {
	if page_ids.len == 0 || page_size <= 0 {
		return
	}
	if sid < 0 || sid >= m.nc.max_slots {
		return error('restore_nc_prefix_pages: slot ${sid} out of range')
	}
	if nc_dsa_layer_count(m) > 0 {
		for pi, pid in page_ids {
			if pid !in m.nc.dsa_page_cache {
				return error('restore_nc_prefix_pages: missing cached DSA page pid=${pid} at index ${pi}')
			}
		}
		for pi, pid in page_ids {
			m.import_nc_dsa_page_slice(sid, pi, m.nc.dsa_page_cache[pid])!
		}
	}
	skip_toks := page_ids.len * page_size
	if sid < m.nc.dsa_kv_lens.len {
		m.nc.dsa_kv_lens[sid] = skip_toks
	}
	if sid < m.nc.mtp_dsa_kv_lens.len {
		m.nc.mtp_dsa_kv_lens[sid] = 0
	}
	if sid < m.nc.pending_mtp_valid.len {
		m.nc.pending_mtp_valid[sid] = false
	}
	if sid < m.nc.pending_mtp_pos.len {
		m.nc.pending_mtp_pos[sid] = 0
	}
	if sid < m.nc.verify_slot_toks.len {
		m.nc.verify_slot_toks[sid].clear()
	}
}

pub fn (mut m Qwen4ExpModel) export_nc_kv_page_bytes(pid int) ![]u8 {
	if pid < 0 {
		return error('export_nc_kv_page_bytes: invalid page id ${pid}')
	}
	payload := m.nc.dsa_page_cache[pid] or {
		return error('export_nc_kv_page_bytes: page ${pid} not cached')
	}
	return payload.clone()
}

pub fn (mut m Qwen4ExpModel) import_nc_kv_page_bytes(pid int, data []u8) ! {
	if pid < 0 {
		return error('import_nc_kv_page_bytes: invalid page id ${pid}')
	}
	_, _, _, _, _, _, _ := nc_validate_dsa_page_header(m, data)!
	m.nc.dsa_page_cache[pid] = data.clone()
}

pub fn (mut m Qwen4ExpModel) evict_nc_kv_page(pid int) {
	if pid >= 0 && pid in m.nc.dsa_page_cache {
		m.nc.dsa_page_cache.delete(pid)
	}
}
