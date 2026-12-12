module model

import cuda

fn (m &Qwen4ExpModel) photon_coarse_len_for(slot int) int {
	if slot >= 0 && slot < m.kv_bufs.photon_coarse_len.len {
		return m.kv_bufs.photon_coarse_len[slot]
	}
	return 0
}

fn (mut m Qwen4ExpModel) set_photon_coarse_len(slot int, val int) {
	if slot < 0 {
		return
	}
	for m.kv_bufs.photon_coarse_len.len <= slot {
		m.kv_bufs.photon_coarse_len << 0
	}
	m.kv_bufs.photon_coarse_len[slot] = val
}

fn (mut m Qwen4ExpModel) score_next_token_logits(token_ids []u32, candidate_ids []u32, slot int, block_table []i32, start_pos int, dry_run bool) ![]f32 {
	mut scores := []f32{len: candidate_ids.len, init: f32(0.0)}
	if candidate_ids.len == 0 || dry_run {
		return scores
	}
	if token_ids.len > 0 {
		mut positions := []i32{len: token_ids.len}
		for i := 0; i < token_ids.len; i++ {
			positions[i] = i32(start_pos + i)
		}
		_ = m.forward_step(ForwardBatch{
			token_ids:      token_ids
			positions:      positions
			seq_lens:       [i32(start_pos)]
			block_table:    block_table
			slot_ids:       [i32(slot)]
			extra_tokens:   token_ids.len
			sample_last_n:  1
			is_prefill:     token_ids.len > 1
			staged_gdn:     false
			temperature:    0.0
			top_k:          1
			top_p:          1.0
			rep_penalty:    1.0
			want_logprobs:  true
			dry_run:        dry_run
			use_cuda_graph: false
		})!
	}
	if !cuda.is_cuda_enabled() || m.act.logits == unsafe { nil } {
		return scores
	}
	vocab_size := if m.manifest.cfg.vocab_size > 0 { m.manifest.cfg.vocab_size } else { 151936 }
	cuda.stream_synchronize(m.streams.compute)
	for i, cid in candidate_ids {
		id_int := int(cid)
		if id_int >= 0 && id_int < vocab_size {
			elem_ptr := unsafe { voidptr(u64(m.act.logits) + u64(id_int) * 4) }
			mut v := f32(0.0)
			cuda.memcpy_async(&v, elem_ptr, 4, cuda.cuda_memcpy_device_to_host, m.streams.compute)
			cuda.stream_synchronize(m.streams.compute)
			scores[i] = v
		} else {
			scores[i] = f32(-1e9)
		}
	}
	return scores
}

fn (m &Qwen4ExpModel) ple_slot_conv_bytes() u64 {
	dilation := if m.manifest.cfg.ngram_size > 0 { m.manifest.cfg.ngram_size } else { 3 }
	k_sz := if m.manifest.cfg.ple_conv_kernel_size > 0 {
		m.manifest.cfg.ple_conv_kernel_size
	} else {
		4
	}
	win := if k_sz > 1 { (k_sz - 1) * dilation } else { 0 }
	if win <= 0 {
		return 0
	}
	hc_mult := if m.manifest.cfg.hc_count > 0 { m.manifest.cfg.hc_count } else { 4 }
	hidden_dim := if m.manifest.cfg.hidden_size > 0 { m.manifest.cfg.hidden_size } else { 2048 }
	return u64(win) * u64(hc_mult * hidden_dim) * 4
}

fn (mut m Qwen4ExpModel) ensure_ple_slot_arrays(slot int) {
	for m.ple_state.saved_slot_hist.len <= slot {
		m.ple_state.saved_slot_hist << []i64{}
	}
	for m.ple_state.saved_slot_has_hist.len <= slot {
		m.ple_state.saved_slot_has_hist << false
	}
	for m.ple_state.saved_slot_conv_st.len <= slot {
		m.ple_state.saved_slot_conv_st << []f32{}
	}
	for m.ple_state.saved_slot_has_conv.len <= slot {
		m.ple_state.saved_slot_has_conv << false
	}
	for m.ple_state.saved_slot_conv_valid.len <= slot {
		m.ple_state.saved_slot_conv_valid << false
	}
	for m.ple_state.stage_conv_state_dev.len <= slot {
		m.ple_state.stage_conv_state_dev << voidptr(unsafe { nil })
	}
	for m.ple_state.stage_conv_bytes.len <= slot {
		m.ple_state.stage_conv_bytes << u64(0)
	}
}

pub fn (mut m Qwen4ExpModel) snapshot_ple_slot(slot int) {
	if slot < 0 {
		return
	}
	m.ensure_ple_slot_arrays(slot)
	if slot in m.ple_state.slot_id_hist {
		m.ple_state.saved_slot_hist[slot] = m.ple_state.slot_id_hist[slot].clone()
		m.ple_state.saved_slot_has_hist[slot] = true
	} else {
		m.ple_state.saved_slot_hist[slot] = []i64{}
		m.ple_state.saved_slot_has_hist[slot] = false
	}
	if slot in m.ple_state.slot_conv_st {
		m.ple_state.saved_slot_conv_st[slot] = m.ple_state.slot_conv_st[slot].clone()
		m.ple_state.saved_slot_has_conv[slot] = true
	} else {
		m.ple_state.saved_slot_conv_st[slot] = []f32{}
		m.ple_state.saved_slot_has_conv[slot] = false
	}
	m.ple_state.saved_slot_conv_valid[slot] = false
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || m.ple_state.conv_state_dev == unsafe { nil } {
		return
	}
	max_slots := if m.ple_state.conv_state_slots > 0 { m.ple_state.conv_state_slots } else { m.cfg.max_batch_size }
	if slot >= max_slots {
		return
	}
	slot_bytes := m.ple_slot_conv_bytes()
	if slot_bytes == 0 {
		return
	}
	if m.ple_state.stage_conv_state_dev[slot] == unsafe { nil } || m.ple_state.stage_conv_bytes[slot] < slot_bytes {
		if m.ple_state.stage_conv_state_dev[slot] != unsafe { nil } {
			cuda.stream_synchronize(m.streams.compute)
			cuda.free_device(m.ple_state.stage_conv_state_dev[slot])
			m.ple_state.stage_conv_state_dev[slot] = unsafe { nil }
			m.ple_state.stage_conv_bytes[slot] = 0
		}
		buf := cuda.malloc_device(slot_bytes) or { return }
		m.ple_state.stage_conv_state_dev[slot] = buf
		m.ple_state.stage_conv_bytes[slot] = slot_bytes
	}
	src_slot := unsafe { voidptr(u64(m.ple_state.conv_state_dev) + u64(slot) * slot_bytes) }
	cuda.memcpy_async(m.ple_state.stage_conv_state_dev[slot], src_slot, slot_bytes,
		cuda.cuda_memcpy_device_to_device, m.streams.compute)
	m.ple_state.saved_slot_conv_valid[slot] = true
}

fn (mut m Qwen4ExpModel) snapshot_ple_slot0() {
	m.snapshot_ple_slot(0)
}

pub fn (mut m Qwen4ExpModel) restore_ple_slot(slot int) {
	if slot < 0 {
		return
	}
	m.ensure_ple_slot_arrays(slot)
	if m.ple_state.saved_slot_has_hist[slot] {
		m.ple_state.slot_id_hist[slot] = m.ple_state.saved_slot_hist[slot].clone()
	} else {
		m.ple_state.slot_id_hist.delete(slot)
	}
	if m.ple_state.saved_slot_has_conv[slot] {
		m.ple_state.slot_conv_st[slot] = m.ple_state.saved_slot_conv_st[slot].clone()
	} else {
		m.ple_state.slot_conv_st.delete(slot)
	}
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || m.ple_state.conv_state_dev == unsafe { nil } {
		return
	}
	max_slots := if m.ple_state.conv_state_slots > 0 { m.ple_state.conv_state_slots } else { m.cfg.max_batch_size }
	if slot >= max_slots {
		return
	}
	slot_bytes := m.ple_slot_conv_bytes()
	if slot_bytes == 0 {
		return
	}
	dst_slot := unsafe { voidptr(u64(m.ple_state.conv_state_dev) + u64(slot) * slot_bytes) }
	if m.ple_state.saved_slot_conv_valid[slot] && m.ple_state.stage_conv_state_dev[slot] != unsafe { nil } {
		cuda.memcpy_async(dst_slot, m.ple_state.stage_conv_state_dev[slot],
			slot_bytes, cuda.cuda_memcpy_device_to_device, m.streams.compute)
	} else {
		cuda.memset_async(dst_slot, 0, slot_bytes, m.streams.compute)
	}
}

fn (mut m Qwen4ExpModel) restore_ple_slot0() {
	m.restore_ple_slot(0)
}

pub fn (mut m Qwen4ExpModel) reset_slot_state(slot int) {
	if slot < 0 {
		return
	}
	if !m.device_arena.dry_run && cuda.is_cuda_enabled() {
		n_gdn := m.manifest.cfg.gdn_layer_count()
		slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
		if n_gdn > 0 && slot < slots && m.gdn_bufs.base_conv_state != unsafe { nil }
			&& m.gdn_bufs.base_ssm_state != unsafe { nil } {
			cs, ss := m.gdn_strides()
			for li := 0; li < n_gdn; li++ {
				idx := u64(li) * u64(slots) + u64(slot)
				if cs > 0 {
					cuda.memset_async(unsafe { voidptr(u64(m.gdn_bufs.base_conv_state) + idx * cs) },
						0, cs, m.streams.compute)
				}
				if ss > 0 {
					cuda.memset_async(unsafe { voidptr(u64(m.gdn_bufs.base_ssm_state) + idx * ss) },
						0, ss, m.streams.compute)
				}
			}
		}
		if m.ple_state.conv_state_dev != unsafe { nil } {
			max_slots := if m.ple_state.conv_state_slots > 0 {
				m.ple_state.conv_state_slots
			} else {
				slots
			}
			if slot < max_slots {
				dilation := if m.manifest.cfg.ngram_size > 0 { m.manifest.cfg.ngram_size } else { 3 }
				k_sz := if m.manifest.cfg.ple_conv_kernel_size > 0 {
					m.manifest.cfg.ple_conv_kernel_size
				} else {
					4
				}
				win := if k_sz > 1 { (k_sz - 1) * dilation } else { 0 }
				hc_mult := if m.manifest.cfg.hc_count > 0 { m.manifest.cfg.hc_count } else { 4 }
				hidden_dim := if m.manifest.cfg.hidden_size > 0 {
					m.manifest.cfg.hidden_size
				} else {
					2048
				}
				if win > 0 {
					slot_bytes := u64(win) * u64(hc_mult * hidden_dim) * 4
					cuda.memset_async(unsafe {
						voidptr(u64(m.ple_state.conv_state_dev) + u64(slot) * slot_bytes)
					}, 0, slot_bytes, m.streams.compute)
				}
			}
		}
	}
	m.set_photon_coarse_len(slot, 0)
	for m.kv_bufs.qsa_pooled_valid.len <= slot {
		m.kv_bufs.qsa_pooled_valid << true
	}
	m.kv_bufs.qsa_pooled_valid[slot] = true
	if !m.device_arena.dry_run && cuda.is_cuda_enabled() && m.kv_bufs.qsa_k_pooled != unsafe { nil }
		&& m.kv_bufs.layer_qsa_stride > 0 && m.kv_bufs.kv_num_layers > 0 {
		slots_qsa := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
		if slot < slots_qsa {
			slot_qsa_bytes := m.kv_bufs.layer_qsa_stride / u64(slots_qsa)
			if slot_qsa_bytes > 0 {
				for li := 0; li < m.kv_bufs.kv_num_layers; li++ {
					slot_ptr := unsafe {
						voidptr(u64(m.kv_bufs.qsa_k_pooled) + u64(li) * m.kv_bufs.layer_qsa_stride + u64(slot) * slot_qsa_bytes)
					}
					cuda.memset_async(slot_ptr, 0, slot_qsa_bytes, m.streams.compute)
				}
			}
		}
	}
	m.set_mtp_kv_len(slot, 0)
	m.set_mtp_last_draft_steps(slot, 0)
	if slot < m.gdn_bufs.host_log_len.len {
		m.gdn_bufs.host_log_len[slot] = 0
	}
	if slot < m.gdn_bufs.slot_gdn_is_i8.len {
		m.gdn_bufs.slot_gdn_is_i8[slot] = false
	}
	if slot < m.gdn_bufs.slot_gdn_is_ef.len {
		m.gdn_bufs.slot_gdn_is_ef[slot] = false
	}
	if !m.device_arena.dry_run && cuda.is_cuda_enabled() && m.gdn_bufs.base_ssm_i8 != unsafe { nil }
		&& m.gdn_bufs.base_ssm_scales != unsafe { nil } && slot < m.gdn_bufs.ssm_i8_slots {
		n_gdn := m.manifest.cfg.gdn_layer_count()
		slots_i8 := m.gdn_bufs.ssm_i8_slots
		vh := if m.manifest.cfg.linear_num_value_heads > 0 { m.manifest.cfg.linear_num_value_heads } else { 48 }
		dk := if m.manifest.cfg.linear_key_head_dim > 0 { m.manifest.cfg.linear_key_head_dim } else { 128 }
		dv := if m.manifest.cfg.linear_value_head_dim > 0 { m.manifest.cfg.linear_value_head_dim } else { 128 }
		ssm_per_ls := u64(vh) * u64(dk) * u64(dv)
		sc_per_ls := u64(vh) * u64(dk) * u64(dv / 64) * 4
		err_per_ls := ssm_per_ls / 2
		for li := 0; li < n_gdn; li++ {
			idx := u64(li) * u64(slots_i8) + u64(slot)
			cuda.memset_async(unsafe { voidptr(u64(m.gdn_bufs.base_ssm_i8) + idx * ssm_per_ls) }, 0, ssm_per_ls, m.streams.compute)
			cuda.memset_async(unsafe { voidptr(u64(m.gdn_bufs.base_ssm_scales) + idx * sc_per_ls) }, 0, sc_per_ls, m.streams.compute)
			if m.gdn_bufs.base_ssm_err_i4 != unsafe { nil } {
				cuda.memset_async(unsafe { voidptr(u64(m.gdn_bufs.base_ssm_err_i4) + idx * err_per_ls) }, 0, err_per_ls, m.streams.compute)
			}
		}
	}
	if slot < m.mtp_head.supp_ids_host.len {
		m.mtp_head.supp_ids_host[slot].clear()
	}
	if slot < m.mtp_head.supp_ids_set.len {
		m.mtp_head.supp_ids_set[slot].clear()
	}
	if slot < m.mtp_head.supp_dirty.len {
		m.mtp_head.supp_dirty[slot] = true
	}
	if m.mtp_head.supp_active_slot == slot {
		m.mtp_head.supp_active_slot = -1
		m.mtp_head.supp_active_count = -1
	}
	if !m.device_arena.dry_run && cuda.is_cuda_enabled() && m.gdn_bufs.d_log_len != unsafe { nil }
		&& slot < m.gdn_bufs.deltalog_slots {
		cuda.memset_async(unsafe { voidptr(u64(m.gdn_bufs.d_log_len) + u64(slot) * 4) }, 0, 4, m.streams.compute)
	}
	m.ple_state.slot_id_hist.delete(slot)
	m.ple_state.slot_conv_st.delete(slot)
}

pub fn (mut m Qwen4ExpModel) flush_gdn_deltalog(slot int) ! {
	if slot < 0 || m.device_arena.dry_run || !cuda.is_cuda_enabled() {
		return
	}
	if m.gdn_bufs.deltalog_k == unsafe { nil } || m.gdn_bufs.d_log_len == unsafe { nil }
		|| m.gdn_bufs.deltalog_window <= 0 {
		return
	}
	if slot >= m.gdn_bufs.host_log_len.len || m.gdn_bufs.host_log_len[slot] <= 0 {
		return
	}
	n_gdn := m.manifest.cfg.gdn_layer_count()
	if n_gdn <= 0 || m.gdn_bufs.base_conv_state == unsafe { nil } || m.gdn_bufs.base_ssm_state == unsafe { nil } {
		m.gdn_bufs.host_log_len[slot] = 0
		return
	}
	slots := if m.gdn_bufs.deltalog_slots > 0 { m.gdn_bufs.deltalog_slots } else { m.cfg.max_batch_size }
	if slot >= slots {
		return
	}
	kh := if m.manifest.cfg.linear_num_key_heads > 0 { m.manifest.cfg.linear_num_key_heads } else { 16 }
	vh := if m.manifest.cfg.linear_num_value_heads > 0 { m.manifest.cfg.linear_num_value_heads } else { 48 }
	dk := if m.manifest.cfg.linear_key_head_dim > 0 { m.manifest.cfg.linear_key_head_dim } else { 128 }
	dv := if m.manifest.cfg.linear_value_head_dim > 0 { m.manifest.cfg.linear_value_head_dim } else { 128 }
	len_arr := [i32(m.gdn_bufs.host_log_len[slot])]
	d_slot_ptr := unsafe { voidptr(u64(m.gdn_bufs.d_log_len) + u64(slot) * 4) }
	m.stage_aux_h2d_async(d_slot_ptr, len_arr.data, 4)!
	rc := if m.cfg.gdn_state_f16 {
		cuda.gdn_deltalog_flush_all_f16state(m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.deltalog_conv_ring, m.gdn_bufs.deltalog_k, m.gdn_bufs.deltalog_delta, m.gdn_bufs.deltalog_g, m.gdn_bufs.d_log_len, i32(slot), i32(slots), i32(n_gdn), i32(kh), i32(vh), i32(dk), i32(dv), i32(m.gdn_bufs.deltalog_window), m.streams.compute)
	} else {
		cuda.gdn_deltalog_flush_all_f32(m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.deltalog_conv_ring, m.gdn_bufs.deltalog_k, m.gdn_bufs.deltalog_delta, m.gdn_bufs.deltalog_g, m.gdn_bufs.d_log_len, i32(slot), i32(slots), i32(n_gdn), i32(kh), i32(vh), i32(dk), i32(dv), i32(m.gdn_bufs.deltalog_window), m.streams.compute)
	}
	if rc != 0 {
		return error('flush_gdn_deltalog(slot=${slot}) failed: rc=${rc}')
	}
	m.gdn_bufs.host_log_len[slot] = 0
}

fn f32_to_f16_bits(v f32) u16 {
	bits := unsafe { *(&u32(&v)) }
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xff) - 127 + 15
	mant := bits & 0x7fffff
	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		m := (mant | 0x800000) >> u32(1 - exp)
		return sign | u16((m + 0x1000) >> 13)
	}
	if exp >= 31 {
		return sign | u16(0x7c00)
	}
	return sign | u16(exp << 10) | u16((mant + 0x1000) >> 13)
}

pub fn (mut m Qwen4ExpModel) quant_slot_gdn_to_i8(slot int) ! {
	if slot < 0 || m.device_arena.dry_run || !cuda.is_cuda_enabled() {
		return
	}
	if !m.ensure_gdn_i8_buffers() || slot >= m.gdn_bufs.ssm_i8_slots {
		return
	}
	use_ef := m.cfg.gdn_state_ef_enabled && m.cfg.gdn_state_f16 && m.gdn_bufs.base_ssm_err_i4 != unsafe { nil }
	if slot < m.gdn_bufs.slot_gdn_is_i8.len && m.gdn_bufs.slot_gdn_is_i8[slot] {
		cur_ef := slot < m.gdn_bufs.slot_gdn_is_ef.len && m.gdn_bufs.slot_gdn_is_ef[slot]
		if cur_ef == use_ef {
			return
		}
		m.dequant_slot_gdn_from_i8(slot)!
	}
	m.flush_gdn_deltalog(slot)!
	n_gdn := m.manifest.cfg.gdn_layer_count()
	if n_gdn <= 0 || m.gdn_bufs.base_ssm_state == unsafe { nil } {
		return
	}
	slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
	if slot >= slots {
		return
	}
	vh := if m.manifest.cfg.linear_num_value_heads > 0 { m.manifest.cfg.linear_num_value_heads } else { 48 }
	dk := if m.manifest.cfg.linear_key_head_dim > 0 { m.manifest.cfg.linear_key_head_dim } else { 128 }
	dv := if m.manifest.cfg.linear_value_head_dim > 0 { m.manifest.cfg.linear_value_head_dim } else { 128 }
	_, ss := m.gdn_strides()
	ssm_elems := u64(vh) * u64(dk) * u64(dv)
	sc_bytes := u64(vh) * u64(dk) * u64(dv / 64) * 4
	err_bytes := ssm_elems / 2
	for li := 0; li < n_gdn; li++ {
		if use_ef && li == 0 {
			// Keep GDN layer 0 in exact FP16 (arXiv:2611.38968).
			continue
		}
		idx := u64(li) * u64(slots) + u64(slot)
		dst_i8 := unsafe { &i8(u64(m.gdn_bufs.base_ssm_i8) + idx * ssm_elems) }
		dst_sc := unsafe { &f32(u64(m.gdn_bufs.base_ssm_scales) + idx * sc_bytes) }
		if use_ef {
			src_f16 := unsafe { voidptr(u64(m.gdn_bufs.base_ssm_state) + idx * ss) }
			dst_err := unsafe { &u8(u64(m.gdn_bufs.base_ssm_err_i4) + idx * err_bytes) }
			rc_ef := cuda.gdn_v2_pack_int8_ef_from_f16(src_f16, dst_i8, dst_sc, dst_err, i64(vh * dk), i32(dv), m.streams.compute)
			if rc_ef != 0 {
				return error('quant_slot_gdn_to_i8(ef) failed (layer ${li}): rc=${rc_ef}')
			}
		} else if m.cfg.gdn_state_f16 {
			if m.act.work_x == unsafe { nil } {
				return error('quant_slot_gdn_to_i8: work_x scratch nil')
			}
			src_f16 := unsafe { voidptr(u64(m.gdn_bufs.base_ssm_state) + idx * ss) }
			rc_c := cuda.cast_f16_to_f32(src_f16, unsafe { &f32(m.act.work_x) }, i32(ssm_elems), m.streams.compute)
			if rc_c != 0 {
				return error('quant_slot_gdn_to_i8 cast_f16_to_f32 failed (layer ${li}): rc=${rc_c}')
			}
			rc_q := cuda.gdn_state_quant_i8(unsafe { &f32(m.act.work_x) }, dst_i8, dst_sc, i64(vh * dk), i32(dv), m.streams.compute)
			if rc_q != 0 {
				return error('quant_slot_gdn_to_i8 failed (layer ${li}): rc=${rc_q}')
			}
		} else {
			src_f32 := unsafe { &f32(u64(m.gdn_bufs.base_ssm_state) + idx * ss) }
			rc_q := cuda.gdn_state_quant_i8(src_f32, dst_i8, dst_sc, i64(vh * dk), i32(dv), m.streams.compute)
			if rc_q != 0 {
				return error('quant_slot_gdn_to_i8 failed (layer ${li}): rc=${rc_q}')
			}
		}
	}
	m.gdn_bufs.slot_gdn_is_i8[slot] = true
	if slot < m.gdn_bufs.slot_gdn_is_ef.len {
		m.gdn_bufs.slot_gdn_is_ef[slot] = use_ef
	}
}

pub fn (mut m Qwen4ExpModel) dequant_slot_gdn_from_i8(slot int) ! {
	if slot < 0 || slot >= m.gdn_bufs.slot_gdn_is_i8.len || !m.gdn_bufs.slot_gdn_is_i8[slot] {
		return
	}
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || m.gdn_bufs.base_ssm_i8 == unsafe { nil }
		|| m.gdn_bufs.base_ssm_scales == unsafe { nil } || m.gdn_bufs.base_ssm_state == unsafe { nil } {
		m.gdn_bufs.slot_gdn_is_i8[slot] = false
		return
	}
	n_gdn := m.manifest.cfg.gdn_layer_count()
	slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
	if n_gdn <= 0 || slot >= slots || slot >= m.gdn_bufs.ssm_i8_slots {
		m.gdn_bufs.slot_gdn_is_i8[slot] = false
		return
	}
	vh := if m.manifest.cfg.linear_num_value_heads > 0 { m.manifest.cfg.linear_num_value_heads } else { 48 }
	dk := if m.manifest.cfg.linear_key_head_dim > 0 { m.manifest.cfg.linear_key_head_dim } else { 128 }
	dv := if m.manifest.cfg.linear_value_head_dim > 0 { m.manifest.cfg.linear_value_head_dim } else { 128 }
	_, ss := m.gdn_strides()
	ssm_elems := u64(vh) * u64(dk) * u64(dv)
	sc_bytes := u64(vh) * u64(dk) * u64(dv / 64) * 4
	was_ef := slot < m.gdn_bufs.slot_gdn_is_ef.len && m.gdn_bufs.slot_gdn_is_ef[slot] && m.gdn_bufs.base_ssm_err_i4 != unsafe { nil }
	if was_ef && m.cfg.gdn_state_f16 {
		err_bytes := ssm_elems / 2
		for li := 1; li < n_gdn; li++ {
			idx := u64(li) * u64(slots) + u64(slot)
			src_i8 := unsafe { &i8(u64(m.gdn_bufs.base_ssm_i8) + idx * ssm_elems) }
			src_sc := unsafe { &f32(u64(m.gdn_bufs.base_ssm_scales) + idx * sc_bytes) }
			src_err := unsafe { &u8(u64(m.gdn_bufs.base_ssm_err_i4) + idx * err_bytes) }
			dst_f16 := unsafe { voidptr(u64(m.gdn_bufs.base_ssm_state) + idx * ss) }
			rc_dq := cuda.gdn_v2_unpack_int8_ef_to_f16(src_i8, src_sc, src_err, dst_f16, i64(vh * dk), i32(dv), m.streams.compute)
			if rc_dq != 0 {
				return error('dequant_slot_gdn_from_i8(ef) failed (layer ${li}): rc=${rc_dq}')
			}
		}
		m.gdn_bufs.slot_gdn_is_i8[slot] = false
		m.gdn_bufs.slot_gdn_is_ef[slot] = false
		return
	}
	if !m.cfg.gdn_state_f16 {
		for li := 0; li < n_gdn; li++ {
			idx := u64(li) * u64(slots) + u64(slot)
			src_i8 := unsafe { &i8(u64(m.gdn_bufs.base_ssm_i8) + idx * ssm_elems) }
			src_sc := unsafe { &f32(u64(m.gdn_bufs.base_ssm_scales) + idx * sc_bytes) }
			dst_f32 := unsafe { &f32(u64(m.gdn_bufs.base_ssm_state) + idx * ss) }
			rc_dq := cuda.gdn_state_dequant_i8(src_i8, src_sc, dst_f32, i64(vh * dk), i32(dv), m.streams.compute)
			if rc_dq != 0 {
				return error('dequant_slot_gdn_from_i8 failed (layer ${li}): rc=${rc_dq}')
			}
		}
	} else if m.act.work_x != unsafe { nil } {
		// Batched scale conversion (f32 -> f16 for es_gdn_state_i8_dequant_f16) with a single sync
		// across all GDN layers, followed by on-GPU INT8->FP16 dequantization.
		sc_elems := int(sc_bytes / 4)
		total_sc_elems := n_gdn * sc_elems
		mut all_sc_f32 := []f32{len: total_sc_elems}
		for li := 0; li < n_gdn; li++ {
			idx := u64(li) * u64(slots) + u64(slot)
			src_sc := unsafe { voidptr(u64(m.gdn_bufs.base_ssm_scales) + idx * sc_bytes) }
			dst_host := unsafe { voidptr(&all_sc_f32[li * sc_elems]) }
			cuda.memcpy_async(dst_host, src_sc, sc_bytes, cuda.cuda_memcpy_device_to_host, m.streams.compute)
		}
		cuda.stream_synchronize(m.streams.compute)
		mut all_sc_f16 := []u16{len: total_sc_elems}
		for i := 0; i < total_sc_elems; i++ {
			all_sc_f16[i] = f32_to_f16_bits(all_sc_f32[i])
		}
		sc_f16_stride := u64(sc_elems) * 2
		m.stage_aux_h2d_async(m.act.work_x, all_sc_f16.data, u64(total_sc_elems) * 2)!
		for li := 0; li < n_gdn; li++ {
			idx := u64(li) * u64(slots) + u64(slot)
			src_i8 := unsafe { &i8(u64(m.gdn_bufs.base_ssm_i8) + idx * ssm_elems) }
			sc_f16_li := unsafe { voidptr(u64(m.act.work_x) + u64(li) * sc_f16_stride) }
			dst_f16 := unsafe { voidptr(u64(m.gdn_bufs.base_ssm_state) + idx * ss) }
			rc_dq := cuda.gdn_state_i8_dequant_f16(src_i8, sc_f16_li, dst_f16, vh * dk, dv, m.streams.compute)
			if rc_dq != 0 {
				return error('dequant_slot_gdn_from_i8(f16) failed (layer ${li}): rc=${rc_dq}')
			}
		}
	}
	m.gdn_bufs.slot_gdn_is_i8[slot] = false
}

pub fn (mut m Qwen4ExpModel) commit_gdn_stage(bsz int, dry_run bool) ! {
	if dry_run {
		return
	}
	lkh := if m.manifest.cfg.linear_num_key_heads > 0 {
		m.manifest.cfg.linear_num_key_heads
	} else {
		16
	}
	lvh := if m.manifest.cfg.linear_num_value_heads > 0 {
		m.manifest.cfg.linear_num_value_heads
	} else {
		48
	}
	hkd := if m.manifest.cfg.linear_key_head_dim > 0 {
		m.manifest.cfg.linear_key_head_dim
	} else {
		128
	}
	hvd := if m.manifest.cfg.linear_value_head_dim > 0 {
		m.manifest.cfg.linear_value_head_dim
	} else {
		128
	}
	group := if lkh > 0 && lvh % lkh == 0 { lvh / lkh } else { -1 }
	// ABI v2 mode 3: stage->base commit over all (layer, slot) pairs internally;
	// qkv/out/gate pointers are unused and validated nullable in this mode.
	rc := if m.cfg.gdn_state_f16 {
		cuda.gdn_step_v2_f16state(unsafe { nil }, unsafe { nil }, unsafe { nil }, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_state, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, m.kv_bufs.d_slots, unsafe { nil }, i32(bsz), 0, i32(lkh), i32(hkd), i32(lvh), i32(hvd), i32(m.manifest.cfg.gdn_layer_count()), i32(m.cfg.max_batch_size), i32(group), 0, 3, m.streams.compute)
	} else {
		cuda.gdn_step_v2(unsafe { nil }, unsafe { nil }, unsafe { nil }, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.stage_conv_state, m.gdn_bufs.stage_ssm_state, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, m.kv_bufs.d_slots, unsafe { nil }, i32(bsz), 0, i32(lkh), i32(hkd), i32(lvh), i32(hvd), i32(m.manifest.cfg.gdn_layer_count()), i32(m.cfg.max_batch_size), i32(group), 0, 3, m.streams.compute)
	}
	if rc != 0 {
		return error('commit_gdn_stage failed: rc=${rc}')
	}
}

pub fn (mut m Qwen4ExpModel) join_proj_keep_aux() {
	if m.gdn_bufs.proj_keep_aux_pending {
		m.streams.join_aux()
		m.gdn_bufs.proj_keep_aux_pending = false
	}
}

pub fn (mut m Qwen4ExpModel) commit_or_replay_proj_keep_slot(slot int, keep_end int, full_accept bool) ! {
	m.gdn_bufs.proj_keep_active = false
	if m.cfg.profile_stages && slot < 0 {
		m.wire_model_mutable_integrations()
	}
	if slot < 0 || m.device_arena.dry_run || !cuda.is_cuda_enabled() {
		return
	}
	if full_accept {
		if m.kv_bufs.d_slots != unsafe { nil } {
			slot_arr := [i32(slot)]
			m.stage_aux_h2d_async(voidptr(m.kv_bufs.d_slots), slot_arr.data, 4)!
		}
		m.commit_gdn_stage(1, false)!
		return
	}
	if keep_end <= 0 {
		return
	}
	n_gdn := m.manifest.cfg.gdn_layer_count()
	slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
	if n_gdn <= 0 || slot >= slots || m.gdn_bufs.proj_keep_base == unsafe { nil }
		|| m.gdn_bufs.base_conv_state == unsafe { nil }
		|| m.gdn_bufs.base_ssm_state == unsafe { nil }
		|| m.gdn_bufs.a_log_f32 == unsafe { nil }
		|| m.gdn_bufs.dt_bias_f32 == unsafe { nil } {
		return
	}
	lkh := if m.manifest.cfg.linear_num_key_heads > 0 { m.manifest.cfg.linear_num_key_heads } else { 16 }
	lvh := if m.manifest.cfg.linear_num_value_heads > 0 { m.manifest.cfg.linear_num_value_heads } else { 48 }
	hkd := if m.manifest.cfg.linear_key_head_dim > 0 { m.manifest.cfg.linear_key_head_dim } else { 128 }
	hvd := if m.manifest.cfg.linear_value_head_dim > 0 { m.manifest.cfg.linear_value_head_dim } else { 128 }
	group := if lkh > 0 && lvh % lkh == 0 { lvh / lkh } else { -1 }
	state_is_f16 := if m.cfg.gdn_state_f16 { i32(1) } else { i32(0) }
	use_aux := m.streams.aux != unsafe { nil }
	if use_aux {
		m.streams.fork_aux()
	}
	replay_stream := if use_aux { m.streams.aux } else { m.streams.compute }
	mut gdn_idx := 0
	for l in m.layers {
		if l.kind != .gated_delta_net {
			continue
		}
		if l.idx < 0 || l.idx >= m.layer_weights.len {
			gdn_idx++
			continue
		}
		lw := m.layer_weights[l.idx]
		if lw.gdn_conv_w == unsafe { nil } {
			gdn_idx++
			continue
		}
		keep_qkv_li := unsafe { voidptr(u64(m.gdn_bufs.proj_keep_qkv) + u64(gdn_idx) * m.gdn_bufs.proj_keep_qkv_stride) }
		keep_a_li := unsafe { voidptr(u64(m.gdn_bufs.proj_keep_a) + u64(gdn_idx) * m.gdn_bufs.proj_keep_ab_stride) }
		keep_b_li := unsafe { voidptr(u64(m.gdn_bufs.proj_keep_b) + u64(gdn_idx) * m.gdn_bufs.proj_keep_ab_stride) }
		conv_hist_li := unsafe { voidptr(u64(m.gdn_bufs.proj_keep_conv_hist) + u64(gdn_idx) * m.gdn_bufs.proj_keep_conv_stride) }
		a_log_li := unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }
		dt_bias_li := unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }
		rc := cuda.gdn_proj_replay_v2(keep_qkv_li, keep_a_li, keep_b_li, conv_hist_li, lw.gdn_conv_w, lw.gdn_conv_b, a_log_li, dt_bias_li, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, unsafe { &i32(nil) }, i32(slot), i32(keep_end), i32(lkh), i32(hkd), i32(lvh), i32(hvd), i32(n_gdn), i32(slots), i32(group), i32(gdn_idx), state_is_f16, replay_stream)
		if rc != 0 {
			if use_aux {
				m.streams.join_aux()
			}
			return error('commit_or_replay_proj_keep_slot layer ${l.idx} gdn_proj_replay_v2 failed: rc=${rc}')
		}
		gdn_idx++
	}
	if use_aux {
		m.gdn_bufs.proj_keep_aux_pending = true
	}
}

pub fn (mut m Qwen4ExpModel) replay_proj_keep_many_slots(slot_ids []i32, keep_counts []i32, lane_proj_stride int) ! {
	m.gdn_bufs.proj_keep_active = false
	num_lanes := if slot_ids.len < keep_counts.len { slot_ids.len } else { keep_counts.len }
	if num_lanes <= 0 || m.device_arena.dry_run || !cuda.is_cuda_enabled() {
		return
	}
	n_gdn := m.manifest.cfg.gdn_layer_count()
	slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
	if n_gdn <= 0 || m.gdn_bufs.proj_keep_base == unsafe { nil }
		|| m.gdn_bufs.base_conv_state == unsafe { nil }
		|| m.gdn_bufs.base_ssm_state == unsafe { nil }
		|| m.gdn_bufs.a_log_f32 == unsafe { nil }
		|| m.gdn_bufs.dt_bias_f32 == unsafe { nil }
		|| m.kv_bufs.d_slots == unsafe { nil } {
		return
	}
	if m.gdn_bufs.d_accept_path == unsafe { nil } {
		m.gdn_bufs.d_accept_path = unsafe { &i32(cuda.malloc_device(64)!) }
	}
	eff_lanes := if num_lanes > 16 { 16 } else { num_lanes }
	m.stage_aux_h2d_async(voidptr(m.kv_bufs.d_slots), slot_ids.data, u64(eff_lanes) * 4)!
	m.stage_aux_h2d_async(voidptr(m.gdn_bufs.d_accept_path), keep_counts.data, u64(eff_lanes) * 4)!
	lkh := if m.manifest.cfg.linear_num_key_heads > 0 { m.manifest.cfg.linear_num_key_heads } else { 16 }
	lvh := if m.manifest.cfg.linear_num_value_heads > 0 { m.manifest.cfg.linear_num_value_heads } else { 48 }
	hkd := if m.manifest.cfg.linear_key_head_dim > 0 { m.manifest.cfg.linear_key_head_dim } else { 128 }
	hvd := if m.manifest.cfg.linear_value_head_dim > 0 { m.manifest.cfg.linear_value_head_dim } else { 128 }
	group := if lkh > 0 && lvh % lkh == 0 { lvh / lkh } else { -1 }
	state_is_f16 := if m.cfg.gdn_state_f16 { i32(1) } else { i32(0) }
	eff_stride := if lane_proj_stride > 0 { lane_proj_stride } else { 1 }
	use_aux := m.streams.aux != unsafe { nil }
	if use_aux {
		m.streams.fork_aux()
	}
	replay_stream := if use_aux { m.streams.aux } else { m.streams.compute }
	mut gdn_idx := 0
	for l in m.layers {
		if l.kind != .gated_delta_net {
			continue
		}
		if l.idx < 0 || l.idx >= m.layer_weights.len {
			gdn_idx++
			continue
		}
		lw := m.layer_weights[l.idx]
		if lw.gdn_conv_w == unsafe { nil } {
			gdn_idx++
			continue
		}
		keep_qkv_li := unsafe { voidptr(u64(m.gdn_bufs.proj_keep_qkv) + u64(gdn_idx) * m.gdn_bufs.proj_keep_qkv_stride) }
		keep_a_li := unsafe { voidptr(u64(m.gdn_bufs.proj_keep_a) + u64(gdn_idx) * m.gdn_bufs.proj_keep_ab_stride) }
		keep_b_li := unsafe { voidptr(u64(m.gdn_bufs.proj_keep_b) + u64(gdn_idx) * m.gdn_bufs.proj_keep_ab_stride) }
		conv_hist_li := unsafe { voidptr(u64(m.gdn_bufs.proj_keep_conv_hist) + u64(gdn_idx) * m.gdn_bufs.proj_keep_conv_stride) }
		a_log_li := unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }
		dt_bias_li := unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }
		rc := cuda.gdn_proj_replay_many_v2(keep_qkv_li, keep_a_li, keep_b_li, conv_hist_li, lw.gdn_conv_w, lw.gdn_conv_b, a_log_li, dt_bias_li, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.kv_bufs.d_slots, m.gdn_bufs.d_accept_path, i32(eff_lanes), i32(eff_stride), i32(lkh), i32(hkd), i32(lvh), i32(hvd), i32(n_gdn), i32(slots), i32(group), i32(gdn_idx), state_is_f16, replay_stream)
		if rc != 0 {
			if use_aux {
				m.streams.join_aux()
			}
			return error('replay_proj_keep_many_slots layer ${l.idx} gdn_proj_replay_many_v2 failed: rc=${rc}')
		}
		gdn_idx++
	}
	if use_aux {
		m.gdn_bufs.proj_keep_aux_pending = true
	}
}

pub fn (mut m Qwen4ExpModel) commit_tree_verify_slot(slot int, accept_path []i32) ! {
	m.gdn_bufs.proj_keep_active = false
	eff_keep := if accept_path.len > 16 { 16 } else { accept_path.len }
	if slot < 0 || eff_keep <= 0 || m.device_arena.dry_run || !cuda.is_cuda_enabled() {
		return
	}
	n_gdn := m.manifest.cfg.gdn_layer_count()
	slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
	if n_gdn <= 0 || slot >= slots || m.gdn_bufs.proj_keep_base == unsafe { nil }
		|| m.gdn_bufs.base_conv_state == unsafe { nil }
		|| m.gdn_bufs.base_ssm_state == unsafe { nil }
		|| m.gdn_bufs.a_log_f32 == unsafe { nil }
		|| m.gdn_bufs.dt_bias_f32 == unsafe { nil } {
		return
	}
	if m.gdn_bufs.d_accept_path == unsafe { nil } {
		m.gdn_bufs.d_accept_path = unsafe { &i32(cuda.malloc_device(64)!) }
	}
	m.stage_aux_h2d_async(voidptr(m.gdn_bufs.d_accept_path), accept_path.data, u64(eff_keep) * 4)!
	lkh := if m.manifest.cfg.linear_num_key_heads > 0 { m.manifest.cfg.linear_num_key_heads } else { 16 }
	lvh := if m.manifest.cfg.linear_num_value_heads > 0 { m.manifest.cfg.linear_num_value_heads } else { 48 }
	hkd := if m.manifest.cfg.linear_key_head_dim > 0 { m.manifest.cfg.linear_key_head_dim } else { 128 }
	hvd := if m.manifest.cfg.linear_value_head_dim > 0 { m.manifest.cfg.linear_value_head_dim } else { 128 }
	group := if lkh > 0 && lvh % lkh == 0 { lvh / lkh } else { -1 }
	state_is_f16 := if m.cfg.gdn_state_f16 { i32(1) } else { i32(0) }
	use_aux := m.streams.aux != unsafe { nil }
	if use_aux {
		m.streams.fork_aux()
	}
	commit_stream := if use_aux { m.streams.aux } else { m.streams.compute }
	mut gdn_idx := 0
	for l in m.layers {
		if l.kind != .gated_delta_net {
			continue
		}
		if l.idx < 0 || l.idx >= m.layer_weights.len {
			gdn_idx++
			continue
		}
		lw := m.layer_weights[l.idx]
		if lw.gdn_conv_w == unsafe { nil } {
			gdn_idx++
			continue
		}
		keep_qkv_li := unsafe { voidptr(u64(m.gdn_bufs.proj_keep_qkv) + u64(gdn_idx) * m.gdn_bufs.proj_keep_qkv_stride) }
		keep_a_li := unsafe { voidptr(u64(m.gdn_bufs.proj_keep_a) + u64(gdn_idx) * m.gdn_bufs.proj_keep_ab_stride) }
		keep_b_li := unsafe { voidptr(u64(m.gdn_bufs.proj_keep_b) + u64(gdn_idx) * m.gdn_bufs.proj_keep_ab_stride) }
		conv_hist_li := unsafe { voidptr(u64(m.gdn_bufs.proj_keep_conv_hist) + u64(gdn_idx) * m.gdn_bufs.proj_keep_conv_stride) }
		a_log_li := unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(l.idx) * 256) }
		dt_bias_li := unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(l.idx) * 256) }
		rc := cuda.gdn_tree_keep_commit_v2(keep_qkv_li, keep_a_li, keep_b_li, conv_hist_li, lw.gdn_conv_w, lw.gdn_conv_b, a_log_li, dt_bias_li, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.d_accept_path, unsafe { &i32(nil) }, i32(slot), i32(eff_keep), i32(lkh), i32(hkd), i32(lvh), i32(hvd), i32(n_gdn), i32(slots), i32(group), i32(gdn_idx), state_is_f16, commit_stream)
		if rc != 0 {
			if use_aux {
				m.streams.join_aux()
			}
			return error('commit_tree_verify_slot layer ${l.idx} gdn_tree_keep_commit_v2 failed: rc=${rc}')
		}
		gdn_idx++
	}
	if use_aux {
		m.gdn_bufs.proj_keep_aux_pending = true
	}
}

pub fn (mut m Qwen4ExpModel) append_dflash2_context_kv(slot_ids []i32, ring_pos []i32, n_new int) ! {
	if !m.dflash_ready() || m.device_arena.dry_run || !cuda.is_cuda_enabled() {
		return
	}
	bsz := if slot_ids.len < ring_pos.len { slot_ids.len } else { ring_pos.len }
	if bsz <= 0 || n_new <= 0 {
		return
	}
	if !m.dflash.scratch_ready || m.dflash.scratch_bsz < bsz {
		m.ensure_dflash_runtime_buffers()!
	}
	if m.dflash.d_slot_ids == unsafe { nil } || m.dflash.d_ring_pos == unsafe { nil } {
		return
	}
	m.stage_aux_h2d_async(voidptr(m.dflash.d_slot_ids), slot_ids.data, u64(bsz) * 4)!
	m.stage_aux_h2d_async(voidptr(m.dflash.d_ring_pos), ring_pos.data, u64(bsz) * 4)!
	m.dflash.append_context_kv(m.dflash.d_slot_ids, m.dflash.d_ring_pos, bsz, n_new, m.streams.compute)!
	cap := if m.dflash.tap_cap_rows > 0 { m.dflash.tap_cap_rows } else { dflash_max_batch * 8 }
	eff_new := if bsz * n_new > cap { cap / bsz } else { n_new }
	for b in 0 .. bsz {
		m.dflash.note_ring_append(int(slot_ids[b]), int(ring_pos[b]), eff_new)
	}
}

pub fn should_use_nvfp4_paged_prefill_gqa_tc(is_prefill bool, use_wide_fa2 bool, start_pos int, bsz int, head_dim int, num_q_heads int, num_kv_heads int, has_bt bool, cuda_on bool) bool {
	return (is_prefill || use_wide_fa2) && start_pos > 0 && bsz == 1 && head_dim <= 256
		&& num_kv_heads > 0 && (num_q_heads % num_kv_heads) == 0 && (num_q_heads / num_kv_heads) <= 8
		&& has_bt && cuda_on
}

pub fn can_use_cuda_graph_for_rows(rows int, bsz int, bucket int, is_tree_verify bool, dry_run bool, has_images bool, prof_active bool, async_attn bool, use_cuda_graph bool, is_prefill bool, ple_loaded bool, ple_gpu_ready bool, has_candidates bool) bool {
	return !dry_run && !has_images && (!is_tree_verify || rows <= 16) && !prof_active && !async_attn
		&& use_cuda_graph && !is_prefill && bucket > 0 && (!ple_loaded || ple_gpu_ready)
		&& !has_candidates && ((rows == bsz && rows >= 1 && rows <= bucket && rows <= 8)
		|| (bsz == 1 && rows > 1 && rows <= bucket && rows <= 16))
}

pub fn should_use_cuda_graph_for_dflash_tree_verify(rows int, dry_run bool) bool {
	return !dry_run && rows > 1 && rows <= 16
}

pub fn graph_bucket_slot_key(bsz int, rows int, ple_loaded bool, slot0 int) int {
	return if bsz == 1 && rows > 1 && ple_loaded && slot0 != 0 { slot0 } else { 0 }
}

pub fn build_verify_tree_from_parents(root_tok u32, draft_toks []u32, draft_parents []i32, base_pos int) ([]u32, []i32, []i32, []u16) {
	if draft_parents.len == 0 || draft_parents.len != draft_toks.len {
		alt_d1 := if draft_toks.len > 1 { draft_toks[1] } else { u32(0) }
		return build_compact_verify_tree(root_tok, draft_toks, alt_d1, base_pos)
	}
	n_draft := if draft_toks.len > 15 { 15 } else { draft_toks.len }
	n_nodes := 1 + n_draft
	mut toks := []u32{cap: n_nodes}
	mut pos := []i32{cap: n_nodes}
	mut parents := []i32{cap: n_nodes}
	toks << root_tok
	pos << i32(base_pos)
	parents << i32(-1)
	for i := 0; i < n_draft; i++ {
		r := i + 1
		p := if draft_parents[i] >= 0 && int(draft_parents[i]) < r { int(draft_parents[i]) } else { 0 }
		toks << draft_toks[i]
		parents << i32(p)
		pos << pos[p] + 1
	}
	mut masks := []u16{len: n_nodes}
	for r := 0; r < n_nodes; r++ {
		mut bits := u16(1 << r)
		mut p := int(parents[r])
		for hops := 0; hops < n_nodes && p >= 0 && p < n_nodes; hops++ {
			bits |= u16(1 << p)
			p = int(parents[p])
		}
		masks[r] = bits
	}
	return toks, pos, parents, masks
}

fn (mut m Qwen4ExpModel) build_dflash_lm_head_fn() fn (voidptr, voidptr, int) ! {
	hidden_dim := m.manifest.cfg.hidden_size
	vocab_size := m.manifest.cfg.vocab_size
	use_draft_32k := m.ensure_draft_lm32k(hidden_dim, vocab_size)
		&& m.mtp_head.draft_lm32k_w_i8 != unsafe { nil }
		&& m.mtp_head.draft_lm32k_sc_f16 != unsafe { nil }
		&& m.mtp_head.draft_lm32k_ids != unsafe { nil }
		&& m.mtp_head.draft_lm32k_n > 0 && m.mtp_head.draft_lm32k_n <= vocab_size
		&& (m.dflash.logits_f16_buf != unsafe { nil } || !m.dflash.scratch_ready)
	if use_draft_32k {
		draft_w_i8 := m.mtp_head.draft_lm32k_w_i8
		draft_sc_f16 := m.mtp_head.draft_lm32k_sc_f16
		draft_n := m.mtp_head.draft_lm32k_n
		stream := m.streams.compute
		m.dflash.set_draft_vocab_map(draft_n, m.mtp_head.draft_lm32k_ids)
		return fn [draft_w_i8, draft_sc_f16, hidden_dim, draft_n, stream] (x_in voidptr, out_f16 voidptr, n_rows int) ! {
			rc := cuda.dflash2_draft_lm_head_32k_f16(x_in, draft_w_i8, draft_sc_f16, out_f16,
				i32(n_rows), i32(hidden_dim), i32(draft_n), stream)
			if rc != 0 {
				return error('dflash draft_lm_head_32k_f16 failed: rc=${rc}')
			}
		}
	}
	m.dflash.set_draft_vocab_map(0, unsafe { nil })
	lm_lin := LinearTensor{
		w: m.act.lm_head_w, sc: m.act.lm_head_sc, suh: m.act.lm_head_suh, svh: m.act.lm_head_svh
		is_exl3: m.act.lm_head_exl3, bpw: m.act.lm_head_bpw, cb: m.act.lm_head_cb, global_sc: m.act.lm_head_gsc
	}
	m_ref := unsafe { &Qwen4ExpModel(m) }
	return fn [m_ref, lm_lin, hidden_dim, vocab_size] (x_in voidptr, out_f16 voidptr, n_rows int) ! {
		rc := m_ref.run_linear(x_in, lm_lin, out_f16, n_rows, hidden_dim, vocab_size)
		if rc != 0 {
			return error('dflash lm_head run_linear failed: rc=${rc}')
		}
	}
}

pub fn (mut m Qwen4ExpModel) propose_dflash2_block(root_tokens []i32, slot_ids []i32, ctx_lens []i32, base_pos []i32) !DFlashChainResult {
	if !m.dflash_ready() {
		return error('propose_dflash2_block: drafter not GPU-ready')
	}
	lm_head_fn := m.build_dflash_lm_head_fn()
	return m.dflash.forward_draft_block(root_tokens, slot_ids, ctx_lens, base_pos, m.act.embed_w,
		lm_head_fn, root_tokens.len, m.streams.compute)
}

pub fn (mut m Qwen4ExpModel) propose_dflash2_tree(root_token i32, slot_id i32, ctx_len i32, base_pos i32, max_nodes int, branch_factor int) !DFlashTreeResult {
	if !m.dflash_ready() {
		return error('propose_dflash2_tree: drafter not GPU-ready')
	}
	lm_head_fn := m.build_dflash_lm_head_fn()
	eff_bf := if branch_factor > 0 { branch_factor } else { 4 }
	return m.dflash.forward_draft_tree(root_token, slot_id, ctx_len, base_pos, m.act.embed_w,
		lm_head_fn, max_nodes, eff_bf, m.streams.compute)
}

pub fn (mut m Qwen4ExpModel) verify_dflash_tree_step(slot int, root_tok u32, draft_toks []u32, draft_parents []i32, base_pos int, block_table []i32, dry_run bool) !([]u32, u32, []i32) {
	if !m.cfg.spec_tree_enabled || draft_toks.len < 2 {
		return []u32{}, u32(0), []i32{}
	}
	if draft_parents.len == 0 {
		return m.verify_mtp_tree_step(slot, root_tok, draft_toks, draft_toks[1], base_pos, block_table, dry_run)
	}
	toks, pos, parents, masks := build_verify_tree_from_parents(root_tok, draft_toks, draft_parents, base_pos)
	m.snapshot_ple_slot(slot)
	res := m.forward_step(ForwardBatch{
		token_ids: toks, positions: pos, seq_lens: [i32(base_pos)], block_table: block_table
		slot_ids: [i32(slot)], extra_tokens: toks.len, sample_last_n: toks.len, is_prefill: false
		staged_gdn: m.cfg.gdn_staged, temperature: 0.0, top_k: 1, top_p: 1.0, rep_penalty: 1.0
		dry_run: dry_run, use_cuda_graph: should_use_cuda_graph_for_dflash_tree_verify(toks.len, dry_run)
		dflash_active: m.dflash_ready()
		tree_parent_idx: parents, tree_mask: masks
	})!
	path, accepted, bonus := verify_tree_greedy(toks, parents, res.next_tokens)
	m.commit_tree_verify_state_slot(slot, base_pos, path)!
	if !dry_run && m.dflash_ready() && path.len > 0 {
		tap_cap := dflash_effective_tap_cap(m.dflash.tap_cap_rows)
		if m.dflash.tap_buf != unsafe { nil } && toks.len <= tap_cap {
			n_taps := if m.dflash.cfg.target_layer_ids.len > 0 { m.dflash.cfg.target_layer_ids.len } else { 5 }
			row_bytes := u64(n_taps) * u64(m.dflash.cfg.hidden_size) * 2
			for i := 1; i < path.len; i++ {
				src_r := int(path[i])
				if src_r != i && src_r > 0 && src_r < tap_cap {
					dst_ptr := unsafe { voidptr(u64(m.dflash.tap_buf) + u64(i) * row_bytes) }
					src_ptr := unsafe { voidptr(u64(m.dflash.tap_buf) + u64(src_r) * row_bytes) }
					_ = cuda.memcpy_async(dst_ptr, src_ptr, row_bytes, cuda.cuda_memcpy_device_to_device, m.streams.compute)
				}
			}
			m.append_dflash2_context_kv([i32(slot)], [i32(base_pos)], path.len)!
		}
	}
	return accepted, bonus, path
}

pub fn (mut m Qwen4ExpModel) commit_ple_verify_slot(slot int, keep_n int, accepted_row int, accepted_toks []u32) ! {
	if slot < 0 {
		return
	}
	m.ensure_ple_slot_arrays(slot)
	if !m.device_arena.dry_run && cuda.is_cuda_enabled() {
		if m.ple_state.loaded && m.ple_state.conv_state_dev != unsafe { nil }
			&& m.ple_state.saved_slot_conv_valid[slot] && m.ple_state.stage_conv_state_dev[slot] != unsafe { nil } {
			dilation := if m.manifest.cfg.ngram_size > 0 { m.manifest.cfg.ngram_size } else { 3 }
			k_sz := if m.manifest.cfg.ple_conv_kernel_size > 0 {
				m.manifest.cfg.ple_conv_kernel_size
			} else {
				4
			}
			win := if k_sz > 1 { (k_sz - 1) * dilation } else { 0 }
			hc_mult := if m.manifest.cfg.hc_count > 0 { m.manifest.cfg.hc_count } else { 4 }
			hidden_dim := if m.manifest.cfg.hidden_size > 0 { m.manifest.cfg.hidden_size } else { 2048 }
			slot_bytes := m.ple_slot_conv_bytes()
			max_slots := if m.ple_state.conv_state_slots > 0 { m.ple_state.conv_state_slots } else { m.cfg.max_batch_size }
			if win > 0 && slot < max_slots {
				dst_slot := unsafe { voidptr(u64(m.ple_state.conv_state_dev) + u64(slot) * slot_bytes) }
				rc_ple := cuda.ple_commit_verify_f32(dst_slot, m.ple_state.stage_conv_state_dev[slot], i32(keep_n), i32(win), i32(hc_mult * hidden_dim), m.streams.compute)
				if rc_ple != 0 {
					return error('commit_ple_verify_slot ple_commit_verify_f32 failed: rc=${rc_ple}')
				}
			}
		}
	}
	if mut ple := m.ple {
		if ple.metadata_loaded {
			ctx := ple.ngram_size - 1
			if ctx > 0 {
				mm_tok := i64(m.manifest.cfg.image_token_id)
				n_keep := if keep_n < accepted_toks.len { keep_n } else { accepted_toks.len }
				if n_keep > 0 {
					prev := if m.ple_state.saved_slot_has_hist[slot] {
						m.ple_state.saved_slot_hist[slot]
					} else {
						[]i64{len: ctx, init: ple.eos_token_id}
					}
					mut hist := []i64{len: ctx + n_keep}
					for c := 0; c < ctx; c++ {
						hist[c] = if c < prev.len { prev[c] } else { ple.eos_token_id }
					}
					for t := 0; t < n_keep; t++ {
						tok := accepted_toks[t]
						hist[ctx + t] = if tok >= 10_000_000 { mm_tok } else { i64(tok) }
					}
					m.ple_state.slot_id_hist[slot] = hist[n_keep..n_keep + ctx].clone()
				} else if m.ple_state.saved_slot_has_hist[slot] {
					m.ple_state.slot_id_hist[slot] = m.ple_state.saved_slot_hist[slot].clone()
				} else {
					m.ple_state.slot_id_hist.delete(slot)
				}
			}
		}
	}
	m.hc_slots.last_offset = if accepted_row >= 0 { accepted_row } else { 0 }
	m.join_proj_keep_aux()
}

pub fn (mut m Qwen4ExpModel) commit_verify_state_slot(slot int, keep_n int, accepted_row int, accepted_toks []u32) ! {
	if slot < 0 {
		return
	}
	m.ensure_ple_slot_arrays(slot)
	if !m.device_arena.dry_run && cuda.is_cuda_enabled() {
		if m.gdn_bufs.deltalog_verify_active {
			m.gdn_bufs.deltalog_verify_active = false
			for m.gdn_bufs.host_log_len.len <= slot {
				m.gdn_bufs.host_log_len << 0
			}
			m.gdn_bufs.host_log_len[slot] += keep_n
		} else if keep_n >= 1 && keep_n <= gdn_max_verify_steps && m.gdn_bufs.verify_ckpt_active
			&& m.gdn_bufs.verify_conv_ring != unsafe { nil } && m.gdn_bufs.verify_ssm_ring != unsafe { nil }
			&& m.gdn_bufs.base_conv_state != unsafe { nil } && m.gdn_bufs.base_ssm_state != unsafe { nil } {
			n_gdn := m.manifest.cfg.gdn_layer_count()
			if n_gdn > 0 {
				cs, ss := m.gdn_strides()
				conv_elems := i64(cs / 2)
				ssm_elems := i64(if m.cfg.gdn_state_f16 { ss / 2 } else { ss / 4 })
				step_conv_stride := i64(n_gdn) * conv_elems
				step_ssm_stride := i64(n_gdn) * ssm_elems
				step_idx := i32(keep_n - 1)
				slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
				if slot < slots {
					rc := if m.cfg.gdn_state_f16 {
						cuda.gdn_commit_step_all_f16state(m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.verify_conv_ring, m.gdn_bufs.verify_ssm_ring, step_idx, i32(slot), i32(slots), step_conv_stride, step_ssm_stride, conv_elems, ssm_elems, i32(n_gdn), m.streams.compute)
					} else {
						cuda.gdn_commit_step_all(m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.gdn_bufs.verify_conv_ring, m.gdn_bufs.verify_ssm_ring, step_idx, i32(slot), i32(slots), step_conv_stride, step_ssm_stride, conv_elems, ssm_elems, i32(n_gdn), m.streams.compute)
					}
					if rc != 0 {
						return error('commit_verify_state_slot gdn_commit_step_all failed: rc=${rc}')
					}
				}
			}
		} else if keep_n > gdn_max_verify_steps || (keep_n >= 1 && !m.gdn_bufs.verify_ckpt_active) {
			if m.kv_bufs.d_slots != unsafe { nil } {
				slot_arr := [i32(slot)]
				m.stage_aux_h2d_async(voidptr(m.kv_bufs.d_slots), slot_arr.data, 4)!
			}
			m.commit_gdn_stage(1, false)!
		}
		if m.cfg.kv_codec == 'gdn_unwrite' && keep_n < accepted_row && m.gdn_bufs.base_ssm_state != unsafe { nil }
			&& m.act.k_buf != unsafe { nil } {
			vh := if m.manifest.cfg.linear_num_value_heads > 0 { m.manifest.cfg.linear_num_value_heads } else { 48 }
			kh := if m.manifest.cfg.linear_num_key_heads > 0 { m.manifest.cfg.linear_num_key_heads } else { 16 }
			dk := if m.manifest.cfg.linear_key_head_dim > 0 { m.manifest.cfg.linear_key_head_dim } else { 128 }
			dv := if m.manifest.cfg.linear_value_head_dim > 0 { m.manifest.cfg.linear_value_head_dim } else { 128 }
			rank := accepted_row - keep_n
			if m.ensure_gdn_unwrite_buffers(vh, dk, dv, rank) {
				_ = cuda.gdn_unwrite_track_delta_f16(m.d_gdn_unwrite_u, m.act.k_buf, f32(0.95), f32(0.5), vh, kh, dk, rank, m.streams.compute)
				_ = cuda.gdn_unwrite_apply_f16(m.gdn_bufs.base_ssm_state, m.d_gdn_unwrite_u, m.d_gdn_unwrite_v, vh, dk, dv, rank, m.streams.compute)
			}
		}
		if m.ple_state.loaded && m.ple_state.conv_state_dev != unsafe { nil }
			&& m.ple_state.saved_slot_conv_valid[slot] && m.ple_state.stage_conv_state_dev[slot] != unsafe { nil } {
			dilation := if m.manifest.cfg.ngram_size > 0 { m.manifest.cfg.ngram_size } else { 3 }
			k_sz := if m.manifest.cfg.ple_conv_kernel_size > 0 {
				m.manifest.cfg.ple_conv_kernel_size
			} else {
				4
			}
			win := if k_sz > 1 { (k_sz - 1) * dilation } else { 0 }
			hc_mult := if m.manifest.cfg.hc_count > 0 { m.manifest.cfg.hc_count } else { 4 }
			hidden_dim := if m.manifest.cfg.hidden_size > 0 { m.manifest.cfg.hidden_size } else { 2048 }
			slot_bytes := m.ple_slot_conv_bytes()
			max_slots := if m.ple_state.conv_state_slots > 0 { m.ple_state.conv_state_slots } else { m.cfg.max_batch_size }
			if win > 0 && slot < max_slots {
				dst_slot := unsafe { voidptr(u64(m.ple_state.conv_state_dev) + u64(slot) * slot_bytes) }
				rc_ple := cuda.ple_commit_verify_f32(dst_slot, m.ple_state.stage_conv_state_dev[slot], i32(keep_n), i32(win), i32(hc_mult * hidden_dim), m.streams.compute)
				if rc_ple != 0 {
					return error('commit_verify_state_slot ple_commit_verify_f32 failed: rc=${rc_ple}')
				}
			}
		}
	}
	if mut ple := m.ple {
		if ple.metadata_loaded {
			ctx := ple.ngram_size - 1
			if ctx > 0 {
				mm_tok := i64(m.manifest.cfg.image_token_id)
				n_keep := if keep_n < accepted_toks.len { keep_n } else { accepted_toks.len }
				if n_keep > 0 {
					prev := if m.ple_state.saved_slot_has_hist[slot] {
						m.ple_state.saved_slot_hist[slot]
					} else {
						[]i64{len: ctx, init: ple.eos_token_id}
					}
					mut hist := []i64{len: ctx + n_keep}
					for c := 0; c < ctx; c++ {
						hist[c] = if c < prev.len { prev[c] } else { ple.eos_token_id }
					}
					for t := 0; t < n_keep; t++ {
						tok := accepted_toks[t]
						hist[ctx + t] = if tok >= 10_000_000 { mm_tok } else { i64(tok) }
					}
					m.ple_state.slot_id_hist[slot] = hist[n_keep..n_keep + ctx].clone()
				} else if m.ple_state.saved_slot_has_hist[slot] {
					m.ple_state.slot_id_hist[slot] = m.ple_state.saved_slot_hist[slot].clone()
				} else {
					m.ple_state.slot_id_hist.delete(slot)
				}
			}
		}
	}
	m.hc_slots.last_offset = if accepted_row >= 0 { accepted_row } else { 0 }
}

fn (mut m Qwen4ExpModel) commit_verify_state(keep_n int, accepted_row int, accepted_toks []u32) ! {
	m.commit_verify_state_slot(0, keep_n, accepted_row, accepted_toks)!
}

pub fn (mut m Qwen4ExpModel) commit_tree_verify_state_slot(slot int, base_kv int, accept_path []i32) ! {
	if slot < 0 {
		return
	}
	m.ensure_ple_slot_arrays(slot)
	eff_keep := if accept_path.len > 16 { 16 } else { accept_path.len }
	if !m.device_arena.dry_run && cuda.is_cuda_enabled() {
		if eff_keep > 0 {
			if m.gdn_bufs.d_accept_path == unsafe { nil } {
				m.gdn_bufs.d_accept_path = unsafe { &i32(cuda.malloc_device(64)!) }
			}
			m.stage_aux_h2d_async(voidptr(m.gdn_bufs.d_accept_path), accept_path.data, u64(eff_keep) * 4)!
			if m.kv_bufs.d_block_table != unsafe { nil } && m.kv_bufs.k_nvfp4 != unsafe { nil } {
				num_kv_heads := if m.manifest.cfg.num_key_value_heads > 0 { m.manifest.cfg.num_key_value_heads } else { 4 }
				head_dim := if m.manifest.cfg.head_dim > 0 { m.manifest.cfg.head_dim } else { 128 }
				l_sk_base := if m.cfg.sealkv_enabled { m.kv_bufs.sealkv_fp16 } else { unsafe { nil } }
				sk_slot := if l_sk_base != unsafe { nil } { m.kv_bufs.page_fp16_slot } else { unsafe { &i32(nil) } }
				rc_kc := cuda.kv_compact_accepted_path(
					m.kv_bufs.k_nvfp4, m.kv_bufs.k_scales_e4m3,
					m.kv_bufs.v_nvfp4, m.kv_bufs.v_scales_e4m3,
					l_sk_base, sk_slot, m.kv_bufs.d_block_table, m.gdn_bufs.d_accept_path,
					i32(base_kv), i32(eff_keep), i32(m.kv_bufs.kv_num_layers),
					i64(m.kv_bufs.layer_k_stride), i64(m.kv_bufs.layer_ks_stride),
					i64(m.kv_bufs.layer_v_stride), i64(m.kv_bufs.layer_vs_stride),
					i64(m.kv_bufs.layer_sk_stride), i32(m.graph_runner.max_seq_pages),
					i32(num_kv_heads), i32(head_dim), i32(m.cfg.page_size), m.streams.compute)
				if rc_kc != 0 {
					return error('commit_tree_verify_state_slot kv_compact_accepted_path failed: rc=${rc_kc}')
				}
			}
		}
		if m.gdn_bufs.proj_keep_active && eff_keep > 0 && m.gdn_bufs.proj_keep_base != unsafe { nil } {
			m.gdn_bufs.deltalog_verify_active = false
			m.commit_tree_verify_slot(slot, accept_path[0..eff_keep])!
		} else if m.gdn_bufs.deltalog_verify_active {
			m.gdn_bufs.deltalog_verify_active = false
			for m.gdn_bufs.host_log_len.len <= slot {
				m.gdn_bufs.host_log_len << 0
			}
			if eff_keep > 0 {
				last_node := int(accept_path[eff_keep - 1])
				if last_node != eff_keep - 1 {
					m.gdn_bufs.host_log_len[slot] += last_node + 1
					m.flush_gdn_deltalog(slot)!
				} else {
					m.gdn_bufs.host_log_len[slot] += eff_keep
				}
			}
		}
		if m.ple_state.loaded && m.ple_state.conv_state_dev != unsafe { nil }
			&& m.ple_state.saved_slot_conv_valid[slot] && m.ple_state.stage_conv_state_dev[slot] != unsafe { nil } {
			dilation := if m.manifest.cfg.ngram_size > 0 { m.manifest.cfg.ngram_size } else { 3 }
			k_sz := if m.manifest.cfg.ple_conv_kernel_size > 0 {
				m.manifest.cfg.ple_conv_kernel_size
			} else {
				4
			}
			win := if k_sz > 1 { (k_sz - 1) * dilation } else { 0 }
			hc_mult := if m.manifest.cfg.hc_count > 0 { m.manifest.cfg.hc_count } else { 4 }
			hidden_dim := if m.manifest.cfg.hidden_size > 0 { m.manifest.cfg.hidden_size } else { 2048 }
			slot_bytes := m.ple_slot_conv_bytes()
			max_slots := if m.ple_state.conv_state_slots > 0 { m.ple_state.conv_state_slots } else { m.cfg.max_batch_size }
			if win > 0 && slot < max_slots {
				dst_slot := unsafe { voidptr(u64(m.ple_state.conv_state_dev) + u64(slot) * slot_bytes) }
				d_path_ptr := if eff_keep > 0 { m.gdn_bufs.d_accept_path } else { unsafe { &i32(nil) } }
				rc_ple := cuda.ple_commit_verify_path_f32(dst_slot, m.ple_state.stage_conv_state_dev[slot], d_path_ptr, i32(eff_keep), i32(win), i32(hc_mult * hidden_dim), m.streams.compute)
				if rc_ple != 0 {
					return error('commit_tree_verify_state_slot ple_commit_verify_path_f32 failed: rc=${rc_ple}')
				}
			}
		}
	}
	if mut ple := m.ple {
		if ple.metadata_loaded {
			ctx := ple.ngram_size - 1
			if ctx > 0 {
				mm_tok := i64(m.manifest.cfg.image_token_id)
				if eff_keep > 0 && m.ple_state.last_tree_toks.len > 0 {
					prev := if m.ple_state.saved_slot_has_hist[slot] {
						m.ple_state.saved_slot_hist[slot]
					} else {
						m.ple_state.slot_id_hist[slot] or { []i64{len: ctx, init: ple.eos_token_id} }
					}
					mut hist := []i64{cap: ctx + eff_keep}
					for c := 0; c < ctx; c++ {
						hist << if c < prev.len { prev[c] } else { ple.eos_token_id }
					}
					mut appended := 0
					for t := 0; t < eff_keep; t++ {
						pidx := int(accept_path[t])
						if pidx >= 0 && pidx < m.ple_state.last_tree_toks.len {
							tok := m.ple_state.last_tree_toks[pidx]
							hist << if tok >= 10_000_000 { mm_tok } else { i64(tok) }
							appended++
						}
					}
					if appended > 0 {
						m.ple_state.slot_id_hist[slot] = hist[appended..appended + ctx].clone()
					}
				} else if m.ple_state.saved_slot_has_hist[slot] {
					m.ple_state.slot_id_hist[slot] = m.ple_state.saved_slot_hist[slot].clone()
				}
			}
		}
	}
	m.hc_slots.last_offset = if eff_keep > 0 { int(accept_path[eff_keep - 1]) } else { 0 }
}

pub fn (m &Qwen4ExpModel) gdn_milestone_bytes() (u64, u64) {
	n_gdn := u64(m.manifest.cfg.gdn_layer_count())
	cs, ss := m.gdn_strides()
	gdn_bytes := n_gdn * (cs + ss)
	ple_bytes := m.ple_slot_conv_bytes()
	return gdn_bytes, ple_bytes
}

fn (m &Qwen4ExpModel) collect_slot_milestone_d2h(slot int, gdn_dst voidptr, ple_dst voidptr) ([]voidptr, []voidptr, []u64) {
	n_gdn := m.manifest.cfg.gdn_layer_count()
	slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
	cap_n := if n_gdn > 0 { n_gdn * 2 + 1 } else { 1 }
	mut dsts := []voidptr{cap: cap_n}
	mut srcs := []voidptr{cap: cap_n}
	mut sizes := []u64{cap: cap_n}
	if n_gdn > 0 && slot < slots && gdn_dst != unsafe { nil }
		&& m.gdn_bufs.base_conv_state != unsafe { nil } && m.gdn_bufs.base_ssm_state != unsafe { nil } {
		cs, ss := m.gdn_strides()
		mut dst_off := u64(0)
		for li := 0; li < n_gdn; li++ {
			idx := u64(li) * u64(slots) + u64(slot)
			if cs > 0 {
				dsts << unsafe { voidptr(u64(gdn_dst) + dst_off) }
				srcs << unsafe { voidptr(u64(m.gdn_bufs.base_conv_state) + idx * cs) }
				sizes << cs
				dst_off += cs
			}
			if ss > 0 {
				dsts << unsafe { voidptr(u64(gdn_dst) + dst_off) }
				srcs << unsafe { voidptr(u64(m.gdn_bufs.base_ssm_state) + idx * ss) }
				sizes << ss
				dst_off += ss
			}
		}
	}
	ple_bytes := m.ple_slot_conv_bytes()
	if ple_bytes > 0 && ple_dst != unsafe { nil } && m.ple_state.conv_state_dev != unsafe { nil } {
		max_slots := if m.ple_state.conv_state_slots > 0 {
			m.ple_state.conv_state_slots
		} else {
			slots
		}
		if slot < max_slots {
			dsts << ple_dst
			srcs << unsafe { voidptr(u64(m.ple_state.conv_state_dev) + u64(slot) * ple_bytes) }
			sizes << ple_bytes
		}
	}
	return dsts, srcs, sizes
}

pub fn (mut m Qwen4ExpModel) snapshot_slot_milestone(slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
	if slot < 0 {
		return error('snapshot_slot_milestone: invalid slot ${slot}')
	}
	m.flush_gdn_deltalog(slot)!
	m.dequant_slot_gdn_from_i8(slot)!
	if !m.device_arena.dry_run && cuda.is_cuda_enabled() {
		if !m.cfg.gdn_state_f16 && m.cfg.kv_codec == 'gdn_bf16' && m.gdn_bufs.base_ssm_state != unsafe { nil } && m.gdn_bufs.base_ssm_bytes > 0 {
			bf16_bytes := m.gdn_bufs.base_ssm_bytes / 2
			if m.ensure_gdn_bf16_buffer(bf16_bytes) {
				_ = cuda.gdn_state_pack_bf16(m.gdn_bufs.base_ssm_state, m.d_gdn_bf16_state, i64(m.gdn_bufs.base_ssm_bytes / 4), m.streams.compute)
			}
		}
		dsts, srcs, sizes := m.collect_slot_milestone_d2h(slot, gdn_dst, ple_dst)
		if dsts.len > 0 {
			rc := cuda.memcpy_batch_async(unsafe { &dsts[0] }, unsafe { &srcs[0] },
				unsafe { &sizes[0] }, dsts.len, cuda.cuda_memcpy_device_to_host,
				voidptr(m.streams.compute))
			if rc != 0 {
				return error('snapshot_slot_milestone batch d2h failed (count=${dsts.len}): rc=${rc}')
			}
		}
		rc_sync := cuda.stream_synchronize(m.streams.compute)
		if rc_sync != 0 {
			return error('snapshot_slot_milestone stream_synchronize failed: rc=${rc_sync}')
		}
	}
	hist := if slot in m.ple_state.slot_id_hist {
		m.ple_state.slot_id_hist[slot].clone()
	} else {
		[]i64{}
	}
	coarse_len := m.photon_coarse_len_for(slot)
	return hist, coarse_len
}

fn (mut m Qwen4ExpModel) defer_milestone_snapshot_async(slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
	if slot < 0 {
		return error('defer_milestone_snapshot_async: invalid slot ${slot}')
	}
	m.flush_gdn_deltalog(slot)!
	m.dequant_slot_gdn_from_i8(slot)!
	if !m.device_arena.dry_run && cuda.is_cuda_enabled() {
		dsts, srcs, sizes := m.collect_slot_milestone_d2h(slot, gdn_dst, ple_dst)
		if m.cfg.kv_codec == 'gdn_fold_bg' && m.cfg.aux_stream_overlap && m.streams.aux != unsafe { nil }
			&& gdn_dst != unsafe { nil } && m.gdn_bufs.base_ssm_state != unsafe { nil } && m.gdn_bufs.base_ssm_bytes > 0 {
			_ = cuda.gdn_fold_bg_copy(gdn_dst, m.gdn_bufs.base_ssm_state, m.gdn_bufs.base_ssm_bytes, 4, voidptr(m.streams.aux))
		}
		if dsts.len > 0 {
			rc := cuda.memcpy_batch_async(unsafe { &dsts[0] }, unsafe { &srcs[0] },
				unsafe { &sizes[0] }, dsts.len, cuda.cuda_memcpy_device_to_host,
				voidptr(m.streams.dma))
			if rc != 0 {
				return error('defer_milestone_snapshot_async batch d2h failed (count=${dsts.len}): rc=${rc}')
			}
		}
	}
	hist := if slot in m.ple_state.slot_id_hist {
		m.ple_state.slot_id_hist[slot].clone()
	} else {
		[]i64{}
	}
	coarse_len := m.photon_coarse_len_for(slot)
	return hist, coarse_len
}

pub fn (mut m Qwen4ExpModel) restore_slot_milestone(slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_coarse_len int) ! {
	if slot < 0 {
		return error('restore_slot_milestone: invalid slot ${slot}')
	}
	if !m.device_arena.dry_run && cuda.is_cuda_enabled() {
		n_gdn := m.manifest.cfg.gdn_layer_count()
		slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
		cap_n := if n_gdn > 0 { n_gdn * 2 + 1 } else { 1 }
		mut dsts := []voidptr{cap: cap_n}
		mut srcs := []voidptr{cap: cap_n}
		mut sizes := []u64{cap: cap_n}
		if n_gdn > 0 && slot < slots && gdn_src != unsafe { nil }
			&& m.gdn_bufs.base_conv_state != unsafe { nil } && m.gdn_bufs.base_ssm_state != unsafe { nil } {
			cs, ss := m.gdn_strides()
			mut src_off := u64(0)
			for li := 0; li < n_gdn; li++ {
				idx := u64(li) * u64(slots) + u64(slot)
				if cs > 0 {
					dsts << unsafe { voidptr(u64(m.gdn_bufs.base_conv_state) + idx * cs) }
					srcs << unsafe { voidptr(u64(gdn_src) + src_off) }
					sizes << cs
					src_off += cs
				}
				if ss > 0 {
					dsts << unsafe { voidptr(u64(m.gdn_bufs.base_ssm_state) + idx * ss) }
					srcs << unsafe { voidptr(u64(gdn_src) + src_off) }
					sizes << ss
					src_off += ss
				}
			}
		}
		ple_bytes := m.ple_slot_conv_bytes()
		if ple_bytes > 0 && ple_src != unsafe { nil } && m.ple_state.conv_state_dev != unsafe { nil } {
			max_slots := if m.ple_state.conv_state_slots > 0 {
				m.ple_state.conv_state_slots
			} else {
				slots
			}
			if slot < max_slots {
				dsts << unsafe { voidptr(u64(m.ple_state.conv_state_dev) + u64(slot) * ple_bytes) }
				srcs << ple_src
				sizes << ple_bytes
			}
		}
		if dsts.len > 0 {
			rc := cuda.memcpy_batch_async(unsafe { &dsts[0] }, unsafe { &srcs[0] },
				unsafe { &sizes[0] }, dsts.len, cuda.cuda_memcpy_host_to_device,
				voidptr(m.streams.compute))
			if rc != 0 {
				return error('restore_slot_milestone batch h2d failed (count=${dsts.len}): rc=${rc}')
			}
		}
		if !m.cfg.gdn_state_f16 && m.cfg.kv_codec == 'gdn_bf16' && m.d_gdn_bf16_state != unsafe { nil } && m.gdn_bufs.base_ssm_state != unsafe { nil } && m.gdn_bufs.base_ssm_bytes > 0 {
			_ = cuda.gdn_state_unpack_bf16(m.d_gdn_bf16_state, m.gdn_bufs.base_ssm_state, i64(m.gdn_bufs.base_ssm_bytes / 4), m.streams.compute)
		}
		if m.cfg.suffix_replay_enabled && m.cfg.kv_codec == 'gdn_suffix_replay' && m.gdn_bufs.base_ssm_state != unsafe { nil }
			&& m.act.q_buf != unsafe { nil } && m.act.k_buf != unsafe { nil } && m.act.v_buf != unsafe { nil } && hist.len > 0 {
			vh := if m.manifest.cfg.linear_num_value_heads > 0 { m.manifest.cfg.linear_num_value_heads } else { 48 }
			kh := if m.manifest.cfg.linear_num_key_heads > 0 { m.manifest.cfg.linear_num_key_heads } else { 16 }
			dk := if m.manifest.cfg.linear_key_head_dim > 0 { m.manifest.cfg.linear_key_head_dim } else { 128 }
			dv := if m.manifest.cfg.linear_value_head_dim > 0 { m.manifest.cfg.linear_value_head_dim } else { 128 }
			_ = cuda.gdn_suffix_replay_f16(m.act.q_buf, m.act.k_buf, m.act.v_buf, unsafe { &f32(m.gdn_bufs.a_log_f32) }, unsafe { &f32(m.gdn_bufs.dt_bias_f32) }, m.gdn_bufs.base_ssm_state, hist.len, vh, kh, dk, dv, m.streams.compute)
		}
		rc_sync := cuda.stream_synchronize(m.streams.compute)
		if rc_sync != 0 {
			return error('restore_slot_milestone stream_synchronize failed: rc=${rc_sync}')
		}
	}
	if hist.len > 0 {
		m.ple_state.slot_id_hist[slot] = hist.clone()
	} else {
		m.ple_state.slot_id_hist.delete(slot)
	}
	if slot < m.gdn_bufs.host_log_len.len {
		m.gdn_bufs.host_log_len[slot] = 0
	}
	if slot < m.gdn_bufs.slot_gdn_is_i8.len {
		m.gdn_bufs.slot_gdn_is_i8[slot] = false
	}
	if !m.device_arena.dry_run && cuda.is_cuda_enabled() && m.gdn_bufs.d_log_len != unsafe { nil }
		&& slot < m.gdn_bufs.deltalog_slots {
		cuda.memset_async(unsafe { voidptr(u64(m.gdn_bufs.d_log_len) + u64(slot) * 4) }, 0, 4, m.streams.compute)
	}
	// Never reuse photon_k_coarse or qsa_k_pooled from a previous request that occupied this slot:
	// the Radix-restored prefix did not populate those slot-indexed buffers, so leaving them enabled
	// would score queries against stale keys from another request/image.
	_ = photon_coarse_len
	prev_cl := m.photon_coarse_len_for(slot)
	m.set_photon_coarse_len(slot, 0)
	if prev_cl != 0 {
		m.graph_runner.invalidate_captured()
	}
	for m.kv_bufs.qsa_pooled_valid.len <= slot {
		m.kv_bufs.qsa_pooled_valid << true
	}
	m.kv_bufs.qsa_pooled_valid[slot] = false
}

pub fn (m &Qwen4ExpModel) trace_layers() {
	mut gdn_n := 0
	mut attn_n := 0
	for l in m.layers {
		if l.kind == .gated_delta_net {
			gdn_n++
		} else {
			attn_n++
		}
	}
	total_gib := f64(m.arena.cursor) / f64(u64(1) << 30)
	println('[trace] Qwen4ExpModel layers=${m.layers.len} (gdn=${gdn_n}, qsa_attn=${attn_n}) yarn=${m.yarn_fac}x loop_passes=${m.cfg.loop_passes}')
	for r in m.arena.regions {
		off_m := f64(r.offset) / f64(u64(1) << 20)
		sz_m := f64(r.size) / f64(u64(1) << 20)
		println('[trace]   arena ${r.name:-28s} off=${off_m:8.1f} MiB  size=${sz_m:8.1f} MiB')
	}
	println('[trace] total_arena=${total_gib:.2f} GiB / ${f64(m.arena.total_budget) / f64(u64(1) << 30):.2f} GiB')
}
