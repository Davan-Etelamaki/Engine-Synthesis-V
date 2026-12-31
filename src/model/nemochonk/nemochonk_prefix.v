// NemoChonk prefix caching: GDP milestone D2H/H2D and chunked DSA KV page export/import.
module nemochonk

import cuda
import loader.manifest

const nc_dsa_page_magic = u32(0x4E434453) // "NCDS"
const nc_dsa_page_version = u32(2)
const nc_dsa_page_hdr_bytes = 44
const nc_dsa_page_flag_pending_mtp_h = u32(1)
const nc_dsa_page_cache_default_max_bytes = u64(1024) * 1024 * 1024

@[inline]
fn nc_dsa_cache_limit(max_bytes u64) u64 {
	return if max_bytes > 0 { max_bytes } else { nc_dsa_page_cache_default_max_bytes }
}

fn nc_dsa_cached_page_is_full_interior(data []u8, page_size int, mtp_active bool) bool {
	if data.len < nc_dsa_page_hdr_bytes {
		return false
	}
	if int(nc_get_u32_le(data, 8)) != page_size {
		return false
	}
	if (nc_get_u32_le(data, 40) & nc_dsa_page_flag_pending_mtp_h) != 0 {
		return false
	}
	if mtp_active && int(nc_get_u32_le(data, 36)) != page_size {
		return false
	}
	return true
}

fn nc_gdp_layer_strides(cfg &manifest.ModelConfig) (u64, u64, u64, u64) {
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

fn nc_gdp_layer_count(m &NemoChonkEngine) int {
	mut n_gdp := 0
	for sp in m.manifest.cfg.layer_specs {
		if sp.has_gdp {
			n_gdp++
		}
	}
	if n_gdp > 0 {
		return n_gdp
	}
	if m.nc.gdp.gdp_ssm_state.len > 0 {
		return m.nc.gdp.gdp_ssm_state[0].len
	}
	return 0
}

fn nc_dsa_layer_count(m &NemoChonkEngine) int {
	mut n_dsa := 0
	for sp in m.manifest.cfg.layer_specs {
		if sp.has_dsa {
			n_dsa++
		}
	}
	if n_dsa > 0 {
		return n_dsa
	}
	if m.nc.dsa.dsa_k_cache.len > 0 {
		return m.nc.dsa.dsa_k_cache[0].len
	}
	return 0
}

fn nc_dsa_row_bytes(cfg &manifest.ModelConfig, dsa_use_fp8 bool) (u64, u64, u64, u64) {
	kv_heads := if cfg.num_key_value_heads > 0 { cfg.num_key_value_heads } else { 1 }
	hd := if cfg.head_dim > 0 { cfg.head_dim } else { 256 }
	dsa_hd := if cfg.dsa_head_dim > 0 { cfg.dsa_head_dim } else { 128 }
	kv_row_bytes := if dsa_use_fp8 { u64(kv_heads * hd) } else { u64(kv_heads * hd) * 2 }
	idx_k_row_bytes := if dsa_use_fp8 { u64(dsa_hd) } else { u64(dsa_hd) * 2 }
	kv_scale_row_bytes := if dsa_use_fp8 { u64(kv_heads) * 4 } else { u64(0) }
	idx_k_scale_row_bytes := if dsa_use_fp8 { u64(4) } else { u64(0) }
	return kv_row_bytes, idx_k_row_bytes, kv_scale_row_bytes, idx_k_scale_row_bytes
}

fn nc_mtp_pending_h_bytes(cfg &manifest.ModelConfig) u64 {
	h := if cfg.hidden_size > 0 { cfg.hidden_size } else { 0 }
	return u64(h) * 2
}

fn nc_dsa_page_payload_bytes(n_dsa int, page_size int, mtp_rows int, has_pending_mtp_h bool, pend_h_bytes u64, dsa_use_fp8 bool, kv_rb u64, ik_rb u64, kvs_rb u64, iks_rb u64) u64 {
	if n_dsa <= 0 || page_size <= 0 || mtp_rows < 0 || mtp_rows > page_size {
		return 0
	}
	ps := u64(page_size)
	mr := u64(mtp_rows)
	mut per_layer := ps * (kv_rb * 2 + ik_rb)
	if dsa_use_fp8 {
		per_layer += ps * (kvs_rb * 2 + iks_rb)
	}
	mut total := u64(n_dsa) * per_layer
	if mr > 0 {
		mut mtp_bytes := mr * (kv_rb * 2 + ik_rb)
		if dsa_use_fp8 {
			mtp_bytes += mr * (kvs_rb * 2 + iks_rb)
		}
		total += mtp_bytes
	}
	if has_pending_mtp_h {
		total += pend_h_bytes
	}
	return total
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

fn nc_write_dsa_page_header(mut buf []u8, page_size int, n_dsa int, mtp_rows int, has_pending_mtp_h bool, dsa_use_fp8 bool, kv_rb u64, ik_rb u64, kvs_rb u64, iks_rb u64) {
	nc_put_u32_le(mut buf, 0, nc_dsa_page_magic)
	nc_put_u32_le(mut buf, 4, nc_dsa_page_version)
	nc_put_u32_le(mut buf, 8, u32(page_size))
	nc_put_u32_le(mut buf, 12, u32(n_dsa))
	nc_put_u32_le(mut buf, 16, if dsa_use_fp8 { u32(1) } else { u32(0) })
	nc_put_u32_le(mut buf, 20, u32(kv_rb))
	nc_put_u32_le(mut buf, 24, u32(ik_rb))
	nc_put_u32_le(mut buf, 28, u32(kvs_rb))
	nc_put_u32_le(mut buf, 32, u32(iks_rb))
	nc_put_u32_le(mut buf, 36, u32(mtp_rows))
	nc_put_u32_le(mut buf, 40, if has_pending_mtp_h {
		nc_dsa_page_flag_pending_mtp_h
	} else {
		u32(0)
	})
}

fn nc_validate_dsa_page_header(m &NemoChonkEngine, data []u8) !(int, int, int, bool, bool, u64, u64, u64, u64) {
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
	mtp_rows := int(nc_get_u32_le(data, 36))
	flags := nc_get_u32_le(data, 40)
	if page_size <= 0 || n_dsa <= 0 || (fp8_flag != 0 && fp8_flag != 1)
		|| mtp_rows < 0 || mtp_rows > page_size
		|| (flags & ~nc_dsa_page_flag_pending_mtp_h) != 0 {
		return error('nc_dsa_page: invalid header fields ps=${page_size} n_dsa=${n_dsa} fp8=${fp8_flag} mtp_rows=${mtp_rows} flags=${flags}')
	}
	has_pending_mtp_h := (flags & nc_dsa_page_flag_pending_mtp_h) != 0
	pend_h_bytes := nc_mtp_pending_h_bytes(&m.manifest.cfg)
	if has_pending_mtp_h && (pend_h_bytes == 0 || mtp_rows != page_size - 1) {
		return error('nc_dsa_page: invalid pending_mtp_h flag mtp_rows=${mtp_rows} ps=${page_size} pend_h_bytes=${pend_h_bytes}')
	}
	dsa_use_fp8 := fp8_flag == 1
	exp_n_dsa := nc_dsa_layer_count(m)
	if n_dsa != exp_n_dsa {
		return error('nc_dsa_page: n_dsa mismatch got=${n_dsa} want=${exp_n_dsa}')
	}
	if dsa_use_fp8 != m.nc.dsa.dsa_use_fp8 {
		return error('nc_dsa_page: dsa_use_fp8 mismatch got=${dsa_use_fp8} want=${m.nc.dsa.dsa_use_fp8}')
	}
	kv_rb := u64(nc_get_u32_le(data, 20))
	ik_rb := u64(nc_get_u32_le(data, 24))
	kvs_rb := u64(nc_get_u32_le(data, 28))
	iks_rb := u64(nc_get_u32_le(data, 32))
	exp_kv, exp_ik, exp_kvs, exp_iks := nc_dsa_row_bytes(&m.manifest.cfg, dsa_use_fp8)
	if kv_rb != exp_kv || ik_rb != exp_ik || kvs_rb != exp_kvs || iks_rb != exp_iks {
		return error('nc_dsa_page: row bytes mismatch')
	}
	want_payload := nc_dsa_page_payload_bytes(n_dsa, page_size, mtp_rows, has_pending_mtp_h,
		pend_h_bytes, dsa_use_fp8, kv_rb, ik_rb, kvs_rb, iks_rb)
	want_total := u64(nc_dsa_page_hdr_bytes) + want_payload
	if u64(data.len) != want_total {
		return error('nc_dsa_page: length mismatch got=${data.len} want=${want_total}')
	}
	return page_size, n_dsa, mtp_rows, has_pending_mtp_h, dsa_use_fp8, kv_rb, ik_rb, kvs_rb, iks_rb
}

pub fn (m &NemoChonkEngine) nc_gdp_milestone_bytes() u64 {
	n_gdp := nc_gdp_layer_count(m)
	if n_gdp <= 0 || m.nc.gdp.gdp_ssm_state.len == 0 || m.nc.gdp.gdp_conv_q.len == 0
		|| m.nc.gdp.gdp_conv_k.len == 0 || m.nc.gdp.gdp_conv_v.len == 0 {
		return 0
	}
	cq_b, ck_b, cv_b, ssm_b := nc_gdp_layer_strides(&m.manifest.cfg)
	return u64(n_gdp) * (cq_b + ck_b + cv_b + ssm_b)
}

fn (m &NemoChonkEngine) collect_nc_gdp_milestone_transfers(slot int, host_buf voidptr, is_d2h bool) !([]voidptr, []voidptr, []u64) {
	n_gdp := nc_gdp_layer_count(m)
	if n_gdp <= 0 {
		return error('nc_gdp_milestone: no GDP layers configured')
	}
	if slot < 0 || slot >= m.nc.gdp.max_slots || slot >= m.nc.gdp.gdp_ssm_state.len
		|| slot >= m.nc.gdp.gdp_conv_q.len || slot >= m.nc.gdp.gdp_conv_k.len || slot >= m.nc.gdp.gdp_conv_v.len {
		return error('nc_gdp_milestone: slot ${slot} out of range (max_slots=${m.nc.gdp.max_slots})')
	}
	if host_buf == unsafe { nil } {
		return error('nc_gdp_milestone: nil host slab buffer for slot ${slot}')
	}
	if m.nc.gdp.gdp_conv_q[slot].len < n_gdp || m.nc.gdp.gdp_conv_k[slot].len < n_gdp
		|| m.nc.gdp.gdp_conv_v[slot].len < n_gdp || m.nc.gdp.gdp_ssm_state[slot].len < n_gdp {
		return error('nc_gdp_milestone: slot ${slot} layer buffer len < n_gdp=${n_gdp}')
	}
	cq_b, ck_b, cv_b, ssm_b := nc_gdp_layer_strides(&m.manifest.cfg)
	mut dsts := []voidptr{cap: n_gdp * 4}
	mut srcs := []voidptr{cap: n_gdp * 4}
	mut sizes := []u64{cap: n_gdp * 4}
	mut off := u64(0)
	for li := 0; li < n_gdp; li++ {
		dq := m.nc.gdp.gdp_conv_q[slot][li]
		dk := m.nc.gdp.gdp_conv_k[slot][li]
		dv := m.nc.gdp.gdp_conv_v[slot][li]
		ds := voidptr(m.nc.gdp.gdp_ssm_state[slot][li])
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

pub fn (mut m NemoChonkEngine) snapshot_nc_slot_milestone(slot int, gdn_dst voidptr) !([]i64, int) {
	if slot < 0 || slot >= m.nc.gdp.max_slots {
		return error('snapshot_slot_milestone(nemochonk): slot ${slot} out of range 0..${m.nc.gdp.max_slots - 1}')
	}
	gdn_bytes := m.nc_gdp_milestone_bytes()
	if gdn_bytes == 0 {
		return error('snapshot_slot_milestone(nemochonk): GDP buffers not allocated for slot ${slot}')
	}
	if (m.device_arena == unsafe { nil } || !m.device_arena.dry_run) && cuda.is_cuda_enabled() {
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
	dsa_len := if slot < m.nc.dsa.dsa_kv_lens.len { m.nc.dsa.dsa_kv_lens[slot] } else { 0 }
	return []i64{}, dsa_len
}

pub fn (mut m NemoChonkEngine) restore_nc_slot_milestone(slot int, gdn_src voidptr, hist []i64, photon_coarse_len int) ! {
	_ = hist
	_ = photon_coarse_len
	if slot < 0 || slot >= m.nc.gdp.max_slots {
		return error('restore_slot_milestone(nemochonk): slot ${slot} out of range 0..${m.nc.gdp.max_slots - 1}')
	}
	gdn_bytes := m.nc_gdp_milestone_bytes()
	if gdn_bytes == 0 {
		return error('restore_slot_milestone(nemochonk): GDP buffers not allocated for slot ${slot}')
	}
	if (m.device_arena == unsafe { nil } || !m.device_arena.dry_run) && cuda.is_cuda_enabled() {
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
	m.clear_nemochonk_slot_verify_state(slot)
	if slot < m.nc.dsa.dsa_kv_lens.len {
		m.nc.dsa.dsa_kv_lens[slot] = 0
	}
	if slot < m.nc.dsa.mtp_dsa_kv_lens.len {
		m.nc.dsa.mtp_dsa_kv_lens[slot] = 0
	}
}

fn (mut m NemoChonkEngine) export_nc_dsa_page_slice(sid int, page_idx int, page_size int) ![]u8 {
	if sid < 0 || sid >= m.nc.gdp.max_slots || sid >= m.nc.dsa.dsa_k_cache.len
		|| sid >= m.nc.dsa.dsa_v_cache.len || sid >= m.nc.dsa.dsa_idx_k_cache.len {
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
	slot_cap := if sid < m.nc.dsa.dsa_slot_caps.len { m.nc.dsa.dsa_slot_caps[sid] } else { 0 }
	if end_tok > slot_cap {
		return error('export_nc_dsa_page_slice: slot=${sid} range ${start_tok}..${end_tok} exceeds slot_cap=${slot_cap}')
	}
	kv_len := if sid < m.nc.dsa.dsa_kv_lens.len { m.nc.dsa.dsa_kv_lens[sid] } else { 0 }
	if end_tok > kv_len {
		return error('export_nc_dsa_page_slice: slot=${sid} range ${start_tok}..${end_tok} exceeds dsa_kv_len=${kv_len}')
	}
	dsa_use_fp8 := m.nc.dsa.dsa_use_fp8
	mut mtp_rows := 0
	mut has_pending_mtp_h := false
	pend_h_bytes := nc_mtp_pending_h_bytes(&m.manifest.cfg)
	if m.nc.weights.mtp.active {
		mtp_len := if sid < m.nc.dsa.mtp_dsa_kv_lens.len {
			m.nc.dsa.mtp_dsa_kv_lens[sid]
		} else {
			0
		}
		// Only the two invariant-preserving coverage shapes are cacheable:
		//   (1) mtp_len == end_tok            -> full page, pending=false on restore
		//   (2) mtp_len == end_tok - 1 + pending hidden at end_tok-1
		//                                       -> pending=true on restore
		// Any other coverage (a hole behind the page, or a one-row tail with no
		// pending hidden) cannot be advanced by the next forward and must never
		// enter the page cache.
		if mtp_len <= start_tok {
			return error('export_nc_dsa_page_slice: slot=${sid} page=${page_idx} has no MTP KV coverage (mtp_len=${mtp_len} start_tok=${start_tok})')
		}
		avail := mtp_len - start_tok
		mtp_rows = if avail < page_size { avail } else { page_size }
		if mtp_rows < page_size && mtp_len != end_tok - 1 {
			return error('export_nc_dsa_page_slice: slot=${sid} page=${page_idx} partial MTP coverage rows=${mtp_rows} mtp_len=${mtp_len} end_tok=${end_tok} is not restorable')
		}
		mtp_cap := if sid < m.nc.dsa.mtp_dsa_slot_caps.len {
			m.nc.dsa.mtp_dsa_slot_caps[sid]
		} else {
			0
		}
		if start_tok + mtp_rows > mtp_cap {
			return error('export_nc_dsa_page_slice: slot=${sid} MTP range ${start_tok}..${start_tok + mtp_rows} exceeds mtp_dsa_slot_cap=${mtp_cap}')
		}
		if mtp_rows == page_size - 1 {
			pending_ok := pend_h_bytes > 0 && sid < m.nc.slots.pending_mtp_valid.len
				&& m.nc.slots.pending_mtp_valid[sid] && sid < m.nc.slots.pending_mtp_pos.len
				&& m.nc.slots.pending_mtp_pos[sid] == end_tok - 1 && sid < m.nc.slots.pending_mtp_h.len
				&& m.nc.slots.pending_mtp_h[sid] != unsafe { nil }
			if !pending_ok {
				return error('export_nc_dsa_page_slice: slot=${sid} page=${page_idx} partial MTP page rows=${mtp_rows} has no pending_mtp_h at pos ${end_tok - 1} (pending_valid=${sid < m.nc.slots.pending_mtp_valid.len && m.nc.slots.pending_mtp_valid[sid]})')
			}
			has_pending_mtp_h = true
		}
	}
	kv_rb, ik_rb, kvs_rb, iks_rb := nc_dsa_row_bytes(&m.manifest.cfg, dsa_use_fp8)
	payload_bytes := nc_dsa_page_payload_bytes(n_dsa, page_size, mtp_rows, has_pending_mtp_h,
		pend_h_bytes, dsa_use_fp8, kv_rb, ik_rb, kvs_rb, iks_rb)
	if payload_bytes > u64(max_i32) - u64(nc_dsa_page_hdr_bytes) {
		return error('export_nc_dsa_page_slice: page byte size overflows i32 (payload=${payload_bytes})')
	}
	total_bytes := u64(nc_dsa_page_hdr_bytes) + payload_bytes
	mut buf := []u8{len: int(total_bytes)}
	nc_write_dsa_page_header(mut buf, page_size, n_dsa, mtp_rows, has_pending_mtp_h, dsa_use_fp8,
		kv_rb, ik_rb, kvs_rb, iks_rb)
	if (m.device_arena == unsafe { nil } || !m.device_arena.dry_run) && cuda.is_cuda_enabled() {
		if m.nc.dsa.dsa_k_cache[sid].len < n_dsa || m.nc.dsa.dsa_v_cache[sid].len < n_dsa
			|| m.nc.dsa.dsa_idx_k_cache[sid].len < n_dsa {
			return error('export_nc_dsa_page_slice: slot ${sid} missing DSA cache layers')
		}
		if dsa_use_fp8 && (sid >= m.nc.dsa.dsa_k_scale.len || sid >= m.nc.dsa.dsa_v_scale.len
			|| sid >= m.nc.dsa.dsa_idx_k_scale.len || m.nc.dsa.dsa_k_scale[sid].len < n_dsa
			|| m.nc.dsa.dsa_v_scale[sid].len < n_dsa || m.nc.dsa.dsa_idx_k_scale[sid].len < n_dsa) {
			return error('export_nc_dsa_page_slice: slot ${sid} missing FP8 DSA scale layers')
		}
		ps := u64(page_size)
		st := u64(start_tok)
		kv_b := ps * kv_rb
		ik_b := ps * ik_rb
		kvs_b := ps * kvs_rb
		iks_b := ps * iks_rb
		n_per := if dsa_use_fp8 { 6 } else { 3 }
		mut cap_n := n_dsa * n_per
		if mtp_rows > 0 {
			cap_n += n_per
		}
		if has_pending_mtp_h {
			cap_n++
		}
		mut dsts := []voidptr{cap: cap_n}
		mut srcs := []voidptr{cap: cap_n}
		mut sizes := []u64{cap: cap_n}
		mut off := u64(nc_dsa_page_hdr_bytes)
		for li := 0; li < n_dsa; li++ {
			dk := m.nc.dsa.dsa_k_cache[sid][li]
			dv := m.nc.dsa.dsa_v_cache[sid][li]
			di := m.nc.dsa.dsa_idx_k_cache[sid][li]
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
				dks := m.nc.dsa.dsa_k_scale[sid][li]
				dvs := m.nc.dsa.dsa_v_scale[sid][li]
				dis := m.nc.dsa.dsa_idx_k_scale[sid][li]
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
		if mtp_rows > 0 {
			if sid >= m.nc.dsa.mtp_dsa_k_cache.len || sid >= m.nc.dsa.mtp_dsa_v_cache.len
				|| sid >= m.nc.dsa.mtp_dsa_idx_k_cache.len {
				return error('export_nc_dsa_page_slice: slot ${sid} missing MTP DSA cache')
			}
			mdk := m.nc.dsa.mtp_dsa_k_cache[sid]
			mdv := m.nc.dsa.mtp_dsa_v_cache[sid]
			mdi := m.nc.dsa.mtp_dsa_idx_k_cache[sid]
			if mdk == unsafe { nil } || mdv == unsafe { nil } || mdi == unsafe { nil } {
				return error('export_nc_dsa_page_slice: nil MTP DSA buffer at slot=${sid}')
			}
			mr := u64(mtp_rows)
			mkv_b := mr * kv_rb
			mik_b := mr * ik_rb
			dsts << unsafe { voidptr(u64(buf.data) + off) }
			srcs << unsafe { voidptr(u64(mdk) + st * kv_rb) }
			sizes << mkv_b
			off += mkv_b
			dsts << unsafe { voidptr(u64(buf.data) + off) }
			srcs << unsafe { voidptr(u64(mdv) + st * kv_rb) }
			sizes << mkv_b
			off += mkv_b
			dsts << unsafe { voidptr(u64(buf.data) + off) }
			srcs << unsafe { voidptr(u64(mdi) + st * ik_rb) }
			sizes << mik_b
			off += mik_b
			if dsa_use_fp8 {
				if sid >= m.nc.dsa.mtp_dsa_k_scale.len || sid >= m.nc.dsa.mtp_dsa_v_scale.len
					|| sid >= m.nc.dsa.mtp_dsa_idx_k_scale.len {
					return error('export_nc_dsa_page_slice: slot ${sid} missing FP8 MTP DSA scales')
				}
				mdks := m.nc.dsa.mtp_dsa_k_scale[sid]
				mdvs := m.nc.dsa.mtp_dsa_v_scale[sid]
				mdis := m.nc.dsa.mtp_dsa_idx_k_scale[sid]
				if mdks == unsafe { nil } || mdvs == unsafe { nil } || mdis == unsafe { nil } {
					return error('export_nc_dsa_page_slice: nil FP8 MTP DSA scale at slot=${sid}')
				}
				mkvs_b := mr * kvs_rb
				miks_b := mr * iks_rb
				dsts << unsafe { voidptr(u64(buf.data) + off) }
				srcs << unsafe { voidptr(u64(mdks) + st * kvs_rb) }
				sizes << mkvs_b
				off += mkvs_b
				dsts << unsafe { voidptr(u64(buf.data) + off) }
				srcs << unsafe { voidptr(u64(mdvs) + st * kvs_rb) }
				sizes << mkvs_b
				off += mkvs_b
				dsts << unsafe { voidptr(u64(buf.data) + off) }
				srcs << unsafe { voidptr(u64(mdis) + st * iks_rb) }
				sizes << miks_b
				off += miks_b
			}
		}
		if has_pending_mtp_h {
			dsts << unsafe { voidptr(u64(buf.data) + off) }
			srcs << m.nc.slots.pending_mtp_h[sid]
			sizes << pend_h_bytes
			off += pend_h_bytes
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

fn (mut m NemoChonkEngine) import_nc_dsa_page_slice(sid int, page_idx int, data []u8) !(int, bool) {
	if sid < 0 || sid >= m.nc.gdp.max_slots {
		return error('import_nc_dsa_page_slice: slot ${sid} out of range')
	}
	if page_idx < 0 {
		return error('import_nc_dsa_page_slice: invalid page_idx=${page_idx}')
	}
	page_size, n_dsa, mtp_rows, has_pending_mtp_h, dsa_use_fp8, kv_rb, ik_rb, kvs_rb, iks_rb := nc_validate_dsa_page_header(m,
		data)!
	start_tok := page_idx * page_size
	needed_pos := start_tok + page_size - 1
	restore_mtp := m.nc.weights.mtp.active && mtp_rows > 0
	restore_pend_h := m.nc.weights.mtp.active && has_pending_mtp_h
	pend_h_bytes := nc_mtp_pending_h_bytes(&m.manifest.cfg)
	if (m.device_arena == unsafe { nil } || !m.device_arena.dry_run) && cuda.is_cuda_enabled() {
		m.ensure_nemochonk_dsa_slot_cap(sid, needed_pos)!
		if restore_pend_h {
			m.ensure_nemochonk_pending_mtp_slot(sid)!
		}
		ps := u64(page_size)
		st := u64(start_tok)
		kv_b := ps * kv_rb
		ik_b := ps * ik_rb
		kvs_b := ps * kvs_rb
		iks_b := ps * iks_rb
		n_per := if dsa_use_fp8 { 6 } else { 3 }
		mut cap_n := n_dsa * n_per
		if restore_mtp {
			cap_n += n_per
		}
		if restore_pend_h {
			cap_n++
		}
		mut dsts := []voidptr{cap: cap_n}
		mut srcs := []voidptr{cap: cap_n}
		mut sizes := []u64{cap: cap_n}
		mut off := u64(nc_dsa_page_hdr_bytes)
		for li := 0; li < n_dsa; li++ {
			dk := m.nc.dsa.dsa_k_cache[sid][li]
			dv := m.nc.dsa.dsa_v_cache[sid][li]
			di := m.nc.dsa.dsa_idx_k_cache[sid][li]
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
				dks := m.nc.dsa.dsa_k_scale[sid][li]
				dvs := m.nc.dsa.dsa_v_scale[sid][li]
				dis := m.nc.dsa.dsa_idx_k_scale[sid][li]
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
		if restore_mtp {
			if sid >= m.nc.dsa.mtp_dsa_k_cache.len || sid >= m.nc.dsa.mtp_dsa_v_cache.len
				|| sid >= m.nc.dsa.mtp_dsa_idx_k_cache.len {
				return error('import_nc_dsa_page_slice: slot ${sid} missing MTP DSA cache')
			}
			mdk := m.nc.dsa.mtp_dsa_k_cache[sid]
			mdv := m.nc.dsa.mtp_dsa_v_cache[sid]
			mdi := m.nc.dsa.mtp_dsa_idx_k_cache[sid]
			if mdk == unsafe { nil } || mdv == unsafe { nil } || mdi == unsafe { nil } {
				return error('import_nc_dsa_page_slice: nil MTP DSA buffer at slot=${sid}')
			}
			mr := u64(mtp_rows)
			mkv_b := mr * kv_rb
			mik_b := mr * ik_rb
			dsts << unsafe { voidptr(u64(mdk) + st * kv_rb) }
			srcs << unsafe { voidptr(u64(data.data) + off) }
			sizes << mkv_b
			off += mkv_b
			dsts << unsafe { voidptr(u64(mdv) + st * kv_rb) }
			srcs << unsafe { voidptr(u64(data.data) + off) }
			sizes << mkv_b
			off += mkv_b
			dsts << unsafe { voidptr(u64(mdi) + st * ik_rb) }
			srcs << unsafe { voidptr(u64(data.data) + off) }
			sizes << mik_b
			off += mik_b
			if dsa_use_fp8 {
				if sid >= m.nc.dsa.mtp_dsa_k_scale.len || sid >= m.nc.dsa.mtp_dsa_v_scale.len
					|| sid >= m.nc.dsa.mtp_dsa_idx_k_scale.len {
					return error('import_nc_dsa_page_slice: slot ${sid} missing FP8 MTP DSA scales')
				}
				mdks := m.nc.dsa.mtp_dsa_k_scale[sid]
				mdvs := m.nc.dsa.mtp_dsa_v_scale[sid]
				mdis := m.nc.dsa.mtp_dsa_idx_k_scale[sid]
				if mdks == unsafe { nil } || mdvs == unsafe { nil } || mdis == unsafe { nil } {
					return error('import_nc_dsa_page_slice: nil FP8 MTP DSA scale at slot=${sid}')
				}
				mkvs_b := mr * kvs_rb
				miks_b := mr * iks_rb
				dsts << unsafe { voidptr(u64(mdks) + st * kvs_rb) }
				srcs << unsafe { voidptr(u64(data.data) + off) }
				sizes << mkvs_b
				off += mkvs_b
				dsts << unsafe { voidptr(u64(mdvs) + st * kvs_rb) }
				srcs << unsafe { voidptr(u64(data.data) + off) }
				sizes << mkvs_b
				off += mkvs_b
				dsts << unsafe { voidptr(u64(mdis) + st * iks_rb) }
				srcs << unsafe { voidptr(u64(data.data) + off) }
				sizes << miks_b
				off += miks_b
			}
		}
		if restore_pend_h {
			if sid >= m.nc.slots.pending_mtp_h.len || m.nc.slots.pending_mtp_h[sid] == unsafe { nil } {
				return error('import_nc_dsa_page_slice: nil pending_mtp_h at slot=${sid}')
			}
			dsts << m.nc.slots.pending_mtp_h[sid]
			srcs << unsafe { voidptr(u64(data.data) + off) }
			sizes << pend_h_bytes
			off += pend_h_bytes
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
	return if m.nc.weights.mtp.active { mtp_rows } else { 0 }, restore_pend_h
}

fn (mut m NemoChonkEngine) store_nc_dsa_page_cache_bounded(pid int, data []u8, protected_pids []int) {
	m.nc.dsa.dsa_cache_mu.@lock()
	defer {
		m.nc.dsa.dsa_cache_mu.unlock()
	}
	limit := nc_dsa_cache_limit(m.nc.dsa.dsa_cache_max_bytes)
	new_bytes := u64(data.len)
	if old_data := m.nc.dsa.dsa_page_cache[pid] {
		old_b := u64(old_data.len)
		m.nc.dsa.dsa_cache_bytes = if m.nc.dsa.dsa_cache_bytes >= old_b {
			m.nc.dsa.dsa_cache_bytes - old_b
		} else {
			0
		}
		m.nc.dsa.dsa_page_cache.delete(pid)
		m.nc.dsa.dsa_cache_lru.delete(pid)
	}
	if m.nc.dsa.dsa_page_cache.len == 0 {
		m.nc.dsa.dsa_cache_bytes = 0
	}
	if new_bytes > limit {
		return
	}
	for m.nc.dsa.dsa_page_cache.len > 0 && m.nc.dsa.dsa_cache_bytes > limit - new_bytes {
		mut victim := -1
		mut oldest_seq := max_u64
		for k, _ in m.nc.dsa.dsa_page_cache {
			if k == pid || k in protected_pids {
				continue
			}
			seq := m.nc.dsa.dsa_cache_lru[k] or { u64(0) }
			if victim < 0 || seq < oldest_seq || (seq == oldest_seq && k < victim) {
				oldest_seq = seq
				victim = k
			}
		}
		if victim < 0 {
			break
		}
		vb := u64(m.nc.dsa.dsa_page_cache[victim].len)
		m.nc.dsa.dsa_cache_bytes = if m.nc.dsa.dsa_cache_bytes >= vb {
			m.nc.dsa.dsa_cache_bytes - vb
		} else {
			0
		}
		m.nc.dsa.dsa_page_cache.delete(victim)
		m.nc.dsa.dsa_cache_lru.delete(victim)
	}
	if new_bytes > limit || m.nc.dsa.dsa_cache_bytes > limit - new_bytes {
		return
	}
	m.nc.dsa.dsa_cache_seq++
	m.nc.dsa.dsa_page_cache[pid] = data
	m.nc.dsa.dsa_cache_bytes += new_bytes
	m.nc.dsa.dsa_cache_lru[pid] = m.nc.dsa.dsa_cache_seq
}

pub fn (mut m NemoChonkEngine) evict_dsa_page_cache_for_pressure_except(target_free_bytes u64, protected_pids []int) (int, []int, u64) {
	m.nc.dsa.dsa_cache_mu.@lock()
	defer {
		m.nc.dsa.dsa_cache_mu.unlock()
	}
	if target_free_bytes == 0 || m.nc.dsa.dsa_page_cache.len == 0 {
		return 0, []int{}, u64(0)
	}
	mut evicted_pids := []int{}
	mut freed := u64(0)
	for freed < target_free_bytes && m.nc.dsa.dsa_page_cache.len > 0 {
		mut victim := -1
		mut oldest_seq := max_u64
		for k, _ in m.nc.dsa.dsa_page_cache {
			if k in protected_pids {
				continue
			}
			seq := m.nc.dsa.dsa_cache_lru[k] or { u64(0) }
			if victim < 0 || seq < oldest_seq || (seq == oldest_seq && k < victim) {
				oldest_seq = seq
				victim = k
			}
		}
		if victim < 0 {
			break
		}
		vb := u64(m.nc.dsa.dsa_page_cache[victim].len)
		m.nc.dsa.dsa_page_cache.delete(victim)
		m.nc.dsa.dsa_cache_lru.delete(victim)
		m.nc.dsa.dsa_cache_bytes = if m.nc.dsa.dsa_cache_bytes >= vb {
			m.nc.dsa.dsa_cache_bytes - vb
		} else {
			0
		}
		freed += vb
		evicted_pids << victim
	}
	if m.nc.dsa.dsa_page_cache.len == 0 {
		m.nc.dsa.dsa_page_cache = map[int][]u8{}
		m.nc.dsa.dsa_cache_lru = map[int]u64{}
		m.nc.dsa.dsa_cache_bytes = 0
	}
	return evicted_pids.len, evicted_pids, freed
}

// Note: dsa_cache_mu is released across CUDA D2H/sync; concurrent pressure callers
// should pass active page_ids to evict_dsa_page_cache_for_pressure_except.
pub fn (mut m NemoChonkEngine) capture_nc_prefix_pages(sid int, page_ids []int, page_size int) ! {
	if page_ids.len == 0 || page_size <= 0 {
		return
	}
	if nc_dsa_layer_count(m) <= 0 {
		return
	}
	mtp_active := m.nc.weights.mtp.active
	for pi, pid in page_ids {
		if pid < 0 {
			return error('capture_nc_prefix_pages: invalid pid=${pid} at index ${pi}')
		}
		if pi < page_ids.len - 1 {
			m.nc.dsa.dsa_cache_mu.@lock()
			mut skip_cached := false
			if cached := m.nc.dsa.dsa_page_cache[pid] {
				if nc_dsa_cached_page_is_full_interior(cached, page_size, mtp_active) {
					m.nc.dsa.dsa_cache_seq++
					m.nc.dsa.dsa_cache_lru[pid] = m.nc.dsa.dsa_cache_seq
					skip_cached = true
				}
			}
			m.nc.dsa.dsa_cache_mu.unlock()
			if skip_cached {
				continue
			}
		}
		slice := m.export_nc_dsa_page_slice(sid, pi, page_size)!
		if pi != page_ids.len - 1 && slice.len >= nc_dsa_page_hdr_bytes
			&& (nc_get_u32_le(slice, 40) & nc_dsa_page_flag_pending_mtp_h) != 0 {
			return error('capture_nc_prefix_pages: interior page index=${pi} pid=${pid} carries pending_mtp_h flag')
		}
		m.store_nc_dsa_page_cache_bounded(pid, slice, page_ids)
	}
}

pub fn (mut m NemoChonkEngine) restore_nc_prefix_pages(sid int, page_ids []int, page_size int) ! {
	if page_ids.len == 0 || page_size <= 0 {
		return
	}
	if sid < 0 || sid >= m.nc.gdp.max_slots {
		return error('restore_nc_prefix_pages: slot ${sid} out of range')
	}
	mut restored_mtp_len := 0
	mut restored_pend_valid := false
	mut restored_pend_pos := 0
	if nc_dsa_layer_count(m) > 0 {
		mut cached_pages := [][]u8{cap: page_ids.len}
		m.nc.dsa.dsa_cache_mu.@lock()
		for pi, pid in page_ids {
			page_data := m.nc.dsa.dsa_page_cache[pid] or {
				m.nc.dsa.dsa_cache_mu.unlock()
				return error('restore_nc_prefix_pages: missing cached DSA page pid=${pid} at index ${pi}')
			}
			m.nc.dsa.dsa_cache_seq++
			m.nc.dsa.dsa_cache_lru[pid] = m.nc.dsa.dsa_cache_seq
			cached_pages << page_data
		}
		m.nc.dsa.dsa_cache_mu.unlock()
		if (m.device_arena == unsafe { nil } || !m.device_arena.dry_run) && cuda.is_cuda_enabled() {
			// Pre-size slot DSA capacity ONCE and batch all H2D copies behind a single sync.
			total_needed_pos := page_ids.len * page_size - 1
			m.ensure_nemochonk_dsa_slot_cap(sid, total_needed_pos)!
			mut dsts := []voidptr{}
			mut srcs := []voidptr{}
			mut sizes := []u64{}
			for pi, pid in page_ids {
				data := cached_pages[pi]
				ps_hdr, n_dsa, mtp_rows, has_pending_mtp_h, dsa_use_fp8, kv_rb, ik_rb, kvs_rb, iks_rb := nc_validate_dsa_page_header(m,
					data)!
				if ps_hdr != page_size {
					return error('restore_nc_prefix_pages: page_size mismatch pid=${pid} got=${ps_hdr} want=${page_size}')
				}
				start_tok := pi * page_size
				restore_mtp := m.nc.weights.mtp.active && mtp_rows > 0
				restore_pend_h := m.nc.weights.mtp.active && has_pending_mtp_h
				pend_h_bytes := nc_mtp_pending_h_bytes(&m.manifest.cfg)
				if restore_pend_h {
					m.ensure_nemochonk_pending_mtp_slot(sid)!
				}
				ps := u64(page_size)
				st := u64(start_tok)
				kv_b := ps * kv_rb
				ik_b := ps * ik_rb
				kvs_b := ps * kvs_rb
				iks_b := ps * iks_rb
				mut off := u64(nc_dsa_page_hdr_bytes)
				for li := 0; li < n_dsa; li++ {
					dk := m.nc.dsa.dsa_k_cache[sid][li]
					dv := m.nc.dsa.dsa_v_cache[sid][li]
					di := m.nc.dsa.dsa_idx_k_cache[sid][li]
					if dk == unsafe { nil } || dv == unsafe { nil } || di == unsafe { nil } {
						return error('restore_nc_prefix_pages: nil DSA buffer at slot=${sid} layer=${li}')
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
						dks := m.nc.dsa.dsa_k_scale[sid][li]
						dvs := m.nc.dsa.dsa_v_scale[sid][li]
						dis := m.nc.dsa.dsa_idx_k_scale[sid][li]
						if dks == unsafe { nil } || dvs == unsafe { nil } || dis == unsafe { nil } {
							return error('restore_nc_prefix_pages: nil FP8 DSA scale at slot=${sid} layer=${li}')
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
				if restore_mtp {
					if sid >= m.nc.dsa.mtp_dsa_k_cache.len || sid >= m.nc.dsa.mtp_dsa_v_cache.len
						|| sid >= m.nc.dsa.mtp_dsa_idx_k_cache.len {
						return error('restore_nc_prefix_pages: slot ${sid} missing MTP DSA cache')
					}
					mdk := m.nc.dsa.mtp_dsa_k_cache[sid]
					mdv := m.nc.dsa.mtp_dsa_v_cache[sid]
					mdi := m.nc.dsa.mtp_dsa_idx_k_cache[sid]
					if mdk == unsafe { nil } || mdv == unsafe { nil } || mdi == unsafe { nil } {
						return error('restore_nc_prefix_pages: nil MTP DSA buffer at slot=${sid}')
					}
					mr := u64(mtp_rows)
					mkv_b := mr * kv_rb
					mik_b := mr * ik_rb
					dsts << unsafe { voidptr(u64(mdk) + st * kv_rb) }
					srcs << unsafe { voidptr(u64(data.data) + off) }
					sizes << mkv_b
					off += mkv_b
					dsts << unsafe { voidptr(u64(mdv) + st * kv_rb) }
					srcs << unsafe { voidptr(u64(data.data) + off) }
					sizes << mkv_b
					off += mkv_b
					dsts << unsafe { voidptr(u64(mdi) + st * ik_rb) }
					srcs << unsafe { voidptr(u64(data.data) + off) }
					sizes << mik_b
					off += mik_b
					if dsa_use_fp8 {
						if sid >= m.nc.dsa.mtp_dsa_k_scale.len || sid >= m.nc.dsa.mtp_dsa_v_scale.len
							|| sid >= m.nc.dsa.mtp_dsa_idx_k_scale.len {
							return error('restore_nc_prefix_pages: slot ${sid} missing FP8 MTP DSA scales')
						}
						mdks := m.nc.dsa.mtp_dsa_k_scale[sid]
						mdvs := m.nc.dsa.mtp_dsa_v_scale[sid]
						mdis := m.nc.dsa.mtp_dsa_idx_k_scale[sid]
						if mdks == unsafe { nil } || mdvs == unsafe { nil }
							|| mdis == unsafe { nil } {
							return error('restore_nc_prefix_pages: nil FP8 MTP DSA scale at slot=${sid}')
						}
						mkvs_b := mr * kvs_rb
						miks_b := mr * iks_rb
						dsts << unsafe { voidptr(u64(mdks) + st * kvs_rb) }
						srcs << unsafe { voidptr(u64(data.data) + off) }
						sizes << mkvs_b
						off += mkvs_b
						dsts << unsafe { voidptr(u64(mdvs) + st * kvs_rb) }
						srcs << unsafe { voidptr(u64(data.data) + off) }
						sizes << mkvs_b
						off += mkvs_b
						dsts << unsafe { voidptr(u64(mdis) + st * iks_rb) }
						srcs << unsafe { voidptr(u64(data.data) + off) }
						sizes << miks_b
						off += miks_b
					}
				}
				if restore_pend_h {
					if sid >= m.nc.slots.pending_mtp_h.len || m.nc.slots.pending_mtp_h[sid] == unsafe { nil } {
						return error('restore_nc_prefix_pages: nil pending_mtp_h at slot=${sid}')
					}
					dsts << m.nc.slots.pending_mtp_h[sid]
					srcs << unsafe { voidptr(u64(data.data) + off) }
					sizes << pend_h_bytes
					off += pend_h_bytes
				}
				if m.nc.weights.mtp.active && restored_mtp_len == pi * page_size && mtp_rows > 0 {
					restored_mtp_len = pi * page_size + mtp_rows
					if pi == page_ids.len - 1 && restore_pend_h && mtp_rows == page_size - 1 {
						restored_pend_valid = true
						restored_pend_pos = restored_mtp_len
					}
				}
			}
			if dsts.len > 0 {
				rc := cuda.memcpy_batch_async(unsafe { &dsts[0] }, unsafe { &srcs[0] },
					unsafe { &sizes[0] }, dsts.len, cuda.cuda_memcpy_host_to_device,
					voidptr(m.streams.compute))
				if rc != 0 {
					return error('restore_nc_prefix_pages: batch h2d failed (count=${dsts.len}): rc=${rc}')
				}
				rc_sync := cuda.stream_synchronize(m.streams.compute)
				if rc_sync != 0 {
					return error('restore_nc_prefix_pages: stream_synchronize failed: rc=${rc_sync}')
				}
			}
		} else {
			for pi, _ in page_ids {
				mtp_rows, has_pend_h := m.import_nc_dsa_page_slice(sid, pi, cached_pages[pi])!
				if m.nc.weights.mtp.active && restored_mtp_len == pi * page_size && mtp_rows > 0 {
					restored_mtp_len = pi * page_size + mtp_rows
					if pi == page_ids.len - 1 && has_pend_h && mtp_rows == page_size - 1 {
						restored_pend_valid = true
						restored_pend_pos = restored_mtp_len
					}
				}
			}
		}
	}
	skip_toks := page_ids.len * page_size
	if m.nc.weights.mtp.active && nc_dsa_layer_count(m) > 0 {
		mut mtp_ok := false
		if restored_mtp_len == skip_toks {
			mtp_ok = !restored_pend_valid
		} else if restored_mtp_len == skip_toks - 1 && skip_toks >= 1 && restored_pend_valid
			&& restored_pend_pos == skip_toks - 1 {
			mtp_ok = true
		}
		if !mtp_ok {
			// A restored prefix whose MTP KV coverage is neither full nor a
			// single pending-hidden tail would leave mtp_dsa_kv_lens behind
			// dsa_kv_lens with no pending hidden to flush -> every later propose
			// would skip forever. Reject it so the scheduler falls back to a
			// clean re-prefill instead of poisoning MTP liveness.
			m.clear_nemochonk_slot_verify_state(sid)
			if sid < m.nc.dsa.dsa_kv_lens.len {
				m.nc.dsa.dsa_kv_lens[sid] = 0
			}
			if sid < m.nc.dsa.mtp_dsa_kv_lens.len {
				m.nc.dsa.mtp_dsa_kv_lens[sid] = 0
			}
			return error('restore_nc_prefix_pages: MTP KV coverage desync slot=${sid} skip_toks=${skip_toks} restored_mtp_len=${restored_mtp_len} pending_valid=${restored_pend_valid} pending_pos=${restored_pend_pos}')
		}
	}
	m.clear_nemochonk_slot_verify_state(sid)
	if sid < m.nc.dsa.dsa_kv_lens.len {
		m.nc.dsa.dsa_kv_lens[sid] = skip_toks
	}
	if sid < m.nc.dsa.mtp_dsa_kv_lens.len {
		m.nc.dsa.mtp_dsa_kv_lens[sid] = if m.nc.weights.mtp.active { restored_mtp_len } else { 0 }
	}
	if sid < m.nc.slots.pending_mtp_valid.len {
		m.nc.slots.pending_mtp_valid[sid] = if m.nc.weights.mtp.active {
			restored_pend_valid
		} else {
			false
		}
	}
	if sid < m.nc.slots.pending_mtp_pos.len {
		m.nc.slots.pending_mtp_pos[sid] = if m.nc.weights.mtp.active && restored_pend_valid {
			restored_pend_pos
		} else {
			0
		}
	}
}

pub fn (mut m NemoChonkEngine) export_nc_kv_page_bytes(pid int) ![]u8 {
	if pid < 0 {
		return error('export_nc_kv_page_bytes: invalid page id ${pid}')
	}
	m.nc.dsa.dsa_cache_mu.@lock()
	defer {
		m.nc.dsa.dsa_cache_mu.unlock()
	}
	payload := m.nc.dsa.dsa_page_cache[pid] or {
		return error('export_nc_kv_page_bytes: page ${pid} not cached')
	}
	m.nc.dsa.dsa_cache_seq++
	m.nc.dsa.dsa_cache_lru[pid] = m.nc.dsa.dsa_cache_seq
	return payload.clone()
}

pub fn (mut m NemoChonkEngine) import_nc_kv_page_bytes(pid int, data []u8) ! {
	if pid < 0 {
		return error('import_nc_kv_page_bytes: invalid page id ${pid}')
	}
	_, _, _, _, _, _, _, _, _ := nc_validate_dsa_page_header(m, data)!
	m.store_nc_dsa_page_cache_bounded(pid, data.clone(), [pid])
}

pub fn (mut m NemoChonkEngine) evict_nc_kv_page(pid int) {
	if pid < 0 {
		return
	}
	m.nc.dsa.dsa_cache_mu.@lock()
	defer {
		m.nc.dsa.dsa_cache_mu.unlock()
	}
	if old_data := m.nc.dsa.dsa_page_cache[pid] {
		ob := u64(old_data.len)
		m.nc.dsa.dsa_page_cache.delete(pid)
		m.nc.dsa.dsa_cache_lru.delete(pid)
		m.nc.dsa.dsa_cache_bytes = if m.nc.dsa.dsa_cache_bytes >= ob {
			m.nc.dsa.dsa_cache_bytes - ob
		} else {
			0
		}
		if m.nc.dsa.dsa_page_cache.len == 0 {
			m.nc.dsa.dsa_page_cache = map[int][]u8{}
			m.nc.dsa.dsa_cache_lru = map[int]u64{}
			m.nc.dsa.dsa_cache_bytes = 0
		}
	}
}
