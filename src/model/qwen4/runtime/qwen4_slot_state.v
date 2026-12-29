module runtime

import cuda
import math
import model.adapters
import model.dflash
import model.qwen4.infra

pub fn (sb &Qwen4SlotBank) photon_coarse_len_for(slot int) int {
	m := sb.arenas
	if slot >= 0 && slot < m.kv_bufs.photon_coarse_len.len {
		return m.kv_bufs.photon_coarse_len[slot]
	}
	return 0
}

pub fn (mut sb Qwen4SlotBank) set_photon_coarse_len(slot int, val int) {
	mut m := sb.arenas
	if slot < 0 {
		return
	}
	for m.kv_bufs.photon_coarse_len.len <= slot {
		m.kv_bufs.photon_coarse_len << 0
	}
	m.kv_bufs.photon_coarse_len[slot] = val
}

pub fn (mut sb Qwen4SlotBank) score_next_token_logits(token_ids []u32, candidate_ids []u32, slot int, block_table []i32, start_pos int, dry_run bool) ![]f32 {
	mut m := sb.arenas
	mut scores := []f32{len: candidate_ids.len, init: f32(0.0)}
	if candidate_ids.len == 0 || dry_run {
		return scores
	}
	if token_ids.len > 0 {
		mut positions := []i32{len: token_ids.len}
		for i := 0; i < token_ids.len; i++ {
			positions[i] = i32(start_pos + i)
		}
		_ = sb.forward_step_cb(&infra.ForwardBatch{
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
		return error('score_next_token_logits: CUDA logits readback unavailable (cuda_enabled=${cuda.is_cuda_enabled()}, logits_nil=${m.act.logits == unsafe { nil }})')
	}
	vocab_size := if m.manifest.cfg.vocab_size > 0 { m.manifest.cfg.vocab_size } else { 151936 }
	sync_rc := cuda.stream_synchronize(m.streams.compute)
	if sync_rc != 0 {
		return error('score_next_token_logits: stream synchronize failed: rc=${sync_rc}')
	}
	for i, cid in candidate_ids {
		id_int := int(cid)
		if id_int >= 0 && id_int < vocab_size {
			elem_ptr := unsafe { voidptr(u64(m.act.logits) + u64(id_int) * 4) }
			mut v := f32(0.0)
			rc := cuda.memcpy_async(&v, elem_ptr, 4, cuda.cuda_memcpy_device_to_host, m.streams.compute)
			if rc != 0 {
				return error('score_next_token_logits: logit D2H failed for token ${id_int}: rc=${rc}')
			}
			sync2 := cuda.stream_synchronize(m.streams.compute)
			if sync2 != 0 {
				return error('score_next_token_logits: post-readback synchronize failed: rc=${sync2}')
			}
			if math.is_nan(v) || math.is_inf(v, 0) {
				return error('score_next_token_logits: non-finite logit readback for token ${id_int}: ${v}')
			}
			scores[i] = v
		} else {
			scores[i] = f32(-1e9)
		}
	}
	return scores
}

pub fn (sb &Qwen4SlotBank) ple_slot_conv_bytes() u64 {
	m := sb.arenas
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

fn (mut sb Qwen4SlotBank) ensure_ple_slot_arrays(slot int) {
	mut m := sb.arenas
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

pub fn (mut sb Qwen4SlotBank) snapshot_ple_slot(slot int) {
	mut m := sb.arenas
	if m.active_arch.family == .nemochonk || slot < 0 {
		return
	}
	sb.ensure_ple_slot_arrays(slot)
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
	slot_bytes := sb.ple_slot_conv_bytes()
	if slot_bytes == 0 {
		return
	}
	if m.ple_state.stage_conv_state_dev[slot] == unsafe { nil } || m.ple_state.stage_conv_bytes[slot] < slot_bytes {
		if m.ple_state.stage_conv_state_dev[slot] != unsafe { nil } {
			cuda.stream_synchronize(m.streams.compute)
			m.graph_runner.invalidate_captured()
			cuda.free_device(m.ple_state.stage_conv_state_dev[slot])
			m.ple_state.stage_conv_state_dev[slot] = unsafe { nil }
			m.ple_state.stage_conv_bytes[slot] = 0
		}
		buf := cuda.malloc_device(slot_bytes) or {
			eprintln('[ple] WARN: save_ple_slot(${slot}) malloc_device(${slot_bytes}) failed: ${err}')
			return
		}
		m.ple_state.stage_conv_state_dev[slot] = buf
		m.ple_state.stage_conv_bytes[slot] = slot_bytes
	}
	src_slot := unsafe { voidptr(u64(m.ple_state.conv_state_dev) + u64(slot) * slot_bytes) }
	cuda.memcpy_async(m.ple_state.stage_conv_state_dev[slot], src_slot, slot_bytes,
		cuda.cuda_memcpy_device_to_device, m.streams.compute)
	m.ple_state.saved_slot_conv_valid[slot] = true
}

pub fn (mut sb Qwen4SlotBank) restore_ple_slot(slot int) {
	mut m := sb.arenas
	if slot < 0 {
		return
	}
	// Speculative rollback restores the slot to an earlier committed position;
	// stale SGF last-pos would yield a negative delta on the replay chunk.
	sb.clear_sgf_slot_cb(slot)
	if m.active_arch.family == .nemochonk {
		return
	}
	sb.ensure_ple_slot_arrays(slot)
	if m.ple_state.saved_slot_has_hist[slot] {
		m.ple_state.slot_id_hist[slot] = m.ple_state.saved_slot_hist[slot].clone()
	} else {
		m.ple_state.slot_id_hist.delete(slot)
	}
	sb.sync_ple_slot_hist_to_gpu(slot)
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
	slot_bytes := sb.ple_slot_conv_bytes()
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

pub fn (mut sb Qwen4SlotBank) reset_slot_state(slot int) {
	mut m := sb.arenas
	if slot < 0 {
		return
	}
	// Slot recycle must clear SGF position/delta state before reuse, even when
	// SGF is currently toggled off (Rule 22). Run before the arch-family branch.
	sb.clear_sgf_slot_cb(slot)
	if m.active_arch.family == .nemochonk {
		if !m.device_arena.dry_run && cuda.is_cuda_enabled() && sb.nc_hooks.is_loaded() && slot < sb.nc_hooks.max_slots() {
			sb.nc_reset_slot_cb(slot) or {
				eprintln('[engine-synthesis] reset_nemochonk_slot(${slot}) failed: ${err}')
			}
		}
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
	sb.set_photon_coarse_len(slot, 0)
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
	sb.mtp_rt.set_mtp_kv_len(slot, 0)
	sb.mtp_rt.set_mtp_last_draft_steps(slot, 0)
	if slot < m.gdn_bufs.host_log_len.len {
		m.gdn_bufs.host_log_len[slot] = 0
	}
	if slot < m.gdn_bufs.slot_gdn_is_i8.len {
		m.gdn_bufs.slot_gdn_is_i8[slot] = false
	}
	if slot < m.gdn_bufs.slot_gdn_is_ef.len {
		m.gdn_bufs.slot_gdn_is_ef[slot] = false
	}
	if slot < m.gdn_bufs.slot_gdn_is_fp8s.len {
		m.gdn_bufs.slot_gdn_is_fp8s[slot] = false
	}
	if !m.device_arena.dry_run && cuda.is_cuda_enabled() && m.gdn_bufs.base_ssm_fp8s != unsafe { nil }
		&& m.gdn_bufs.base_ssm_fp8s_scales != unsafe { nil } && slot < m.gdn_bufs.ssm_fp8s_slots {
		n_gdn := m.manifest.cfg.gdn_layer_count()
		slots_fp8s := m.gdn_bufs.ssm_fp8s_slots
		vh := if m.manifest.cfg.linear_num_value_heads > 0 { m.manifest.cfg.linear_num_value_heads } else { 48 }
		dk := if m.manifest.cfg.linear_key_head_dim > 0 { m.manifest.cfg.linear_key_head_dim } else { 128 }
		dv := if m.manifest.cfg.linear_value_head_dim > 0 { m.manifest.cfg.linear_value_head_dim } else { 128 }
		ssm_per_ls := u64(vh) * u64(dk) * u64(dv)
		sc_per_ls := u64(vh) * u64(dk) * u64((dv + 31) / 32) * 4
		for li := 0; li < n_gdn; li++ {
			idx := u64(li) * u64(slots_fp8s) + u64(slot)
			cuda.memset_async(unsafe { voidptr(u64(m.gdn_bufs.base_ssm_fp8s) + idx * ssm_per_ls) }, 0, ssm_per_ls, m.streams.compute)
			cuda.memset_async(unsafe { voidptr(u64(m.gdn_bufs.base_ssm_fp8s_scales) + idx * sc_per_ls) }, 0, sc_per_ls, m.streams.compute)
		}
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
	sb.sync_ple_slot_hist_to_gpu(slot)
	m.ple_state.slot_conv_st.delete(slot)
	if slot < m.ple_state.saved_slot_conv_valid.len {
		m.ple_state.saved_slot_conv_valid[slot] = false
	}
	if slot < m.ple_state.saved_slot_has_hist.len {
		m.ple_state.saved_slot_has_hist[slot] = false
	}
}

pub fn (mut sb Qwen4SlotBank) flush_gdn_deltalog(slot int) ! {
	mut m := sb.arenas
	if m.active_arch.family == .nemochonk || slot < 0 || m.device_arena.dry_run || !cuda.is_cuda_enabled() {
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

pub fn (mut sb Qwen4SlotBank) quant_slot_gdn_to_i8(slot int) ! {
	mut m := sb.arenas
	if m.active_arch.family == .nemochonk || slot < 0 || m.device_arena.dry_run || !cuda.is_cuda_enabled() {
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
		sb.dequant_slot_gdn_from_i8(slot)!
	}
	sb.flush_gdn_deltalog(slot)!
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

pub fn (mut sb Qwen4SlotBank) dequant_slot_gdn_from_i8(slot int) ! {
	mut m := sb.arenas
	if m.active_arch.family == .nemochonk || slot < 0 || slot >= m.gdn_bufs.slot_gdn_is_i8.len || !m.gdn_bufs.slot_gdn_is_i8[slot] {
		return
	}
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || m.gdn_bufs.base_ssm_i8 == unsafe { nil }
		|| m.gdn_bufs.base_ssm_scales == unsafe { nil } || m.gdn_bufs.base_ssm_state == unsafe { nil } {
		m.gdn_bufs.slot_gdn_is_i8[slot] = false
		if slot < m.gdn_bufs.slot_gdn_is_ef.len {
			m.gdn_bufs.slot_gdn_is_ef[slot] = false
		}
		return
	}
	n_gdn := m.manifest.cfg.gdn_layer_count()
	slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
	if n_gdn <= 0 || slot >= slots || slot >= m.gdn_bufs.ssm_i8_slots {
		m.gdn_bufs.slot_gdn_is_i8[slot] = false
		if slot < m.gdn_bufs.slot_gdn_is_ef.len {
			m.gdn_bufs.slot_gdn_is_ef[slot] = false
		}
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
			rc_cp := cuda.memcpy_async(dst_host, src_sc, sc_bytes, cuda.cuda_memcpy_device_to_host, m.streams.compute)
			if rc_cp != 0 {
				return error('dequant_slot_gdn_from_i8(f16) scale D2H failed (layer ${li}): rc=${rc_cp}')
			}
		}
		rc_sy := cuda.stream_synchronize(m.streams.compute)
		if rc_sy != 0 {
			return error('dequant_slot_gdn_from_i8(f16) stream_synchronize failed: rc=${rc_sy}')
		}
		mut all_sc_f16 := []u16{len: total_sc_elems}
		for i := 0; i < total_sc_elems; i++ {
			all_sc_f16[i] = adapters.f32_to_f16_bits(all_sc_f32[i])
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
	} else {
		return error('dequant_slot_gdn_from_i8(f16): work_x scratch is nil for slot=${slot}')
	}
	m.gdn_bufs.slot_gdn_is_i8[slot] = false
	if slot < m.gdn_bufs.slot_gdn_is_ef.len {
		m.gdn_bufs.slot_gdn_is_ef[slot] = false
	}
}

pub fn (mut sb Qwen4SlotBank) commit_gdn_stage(bsz int, dry_run bool) ! {
	mut m := sb.arenas
	if dry_run {
		return
	}
	if m.active_arch.family == .nemochonk {
		if sb.nc_hooks.is_loaded() {
			// Clear ALL staged/verify slots (not just 0..bsz-1, since active slot IDs
			// can be >= bsz) through Wave C's exported helper.
			stage_len, stride_len := sb.nc_hooks.stage_valid_lens()
			mut max_len := stage_len
			if stride_len > max_len {
				max_len = stride_len
			}
			mut active_sids := []int{}
			for sid := 0; sid < max_len; sid++ {
				staged := sid < stage_len && sb.nc_hooks.is_slot_staged(sid)
				strided := sid < stride_len && sb.nc_hooks.is_slot_strided(sid)
				if staged || strided {
					active_sids << sid
				}
			}
			if active_sids.len > 0 {
				sb.nc_commit_stage_cb(active_sids)
			}
		}
		_ = bsz
		return
	}
	if m.manifest.cfg.gdn_layer_count() <= 0 {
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

pub fn (mut sb Qwen4SlotBank) join_proj_keep_aux() {
	mut m := sb.arenas
	if m.gdn_bufs.proj_keep_aux_pending {
		m.streams.join_aux()
		m.gdn_bufs.proj_keep_aux_pending = false
	}
}

pub fn (mut sb Qwen4SlotBank) commit_or_replay_proj_keep_slot(slot int, keep_end int, full_accept bool) ! {
	mut m := sb.arenas
	// Speculative verify advanced SGF last-pos over rejected rows; a
	// commit/rollback moves the slot back to the accepted position, so clear
	// SGF delta state for this slot before selecting the family commit path.
	if slot >= 0 {
		sb.clear_sgf_slot_cb(slot)
	}
	if m.active_arch.family == .nemochonk {
		if slot < 0 || m.device_arena.dry_run || !cuda.is_cuda_enabled() || !sb.nc_hooks.is_loaded()
			|| slot >= sb.nc_hooks.max_slots() {
			m.gdn_bufs.proj_keep_active = false
			return
		}
		stage_len, _ := sb.nc_hooks.stage_valid_lens()
		if slot < stage_len && sb.nc_hooks.is_slot_staged(slot) {
			if full_accept {
				sb.nc_hooks.commit_verify_slot(slot, keep_end, sb.nc_hooks.saved_dsa_kv_len(slot))!
			} else {
				sb.nc_restore_slot_cb(slot)!
			}
		}
		m.gdn_bufs.proj_keep_active = false
		return
	}
	if m.manifest.cfg.gdn_layer_count() <= 0 {
		m.gdn_bufs.proj_keep_active = false
		return
	}
	if slot < 0 || m.device_arena.dry_run || !cuda.is_cuda_enabled() {
		m.gdn_bufs.proj_keep_active = false
		return
	}
	if full_accept {
		if m.kv_bufs.d_slots != unsafe { nil } {
			slot_arr := [i32(slot)]
			m.stage_aux_h2d_async(voidptr(m.kv_bufs.d_slots), slot_arr.data, 4)!
			m.kv_bufs.last_md_bsz = 0
		}
		sb.commit_gdn_stage(1, false)!
		m.gdn_bufs.proj_keep_active = false
		return
	}
	if keep_end <= 0 {
		m.gdn_bufs.proj_keep_active = false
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
	m.gdn_bufs.proj_keep_active = false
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

pub fn (mut sb Qwen4SlotBank) replay_proj_keep_many_slots(slot_ids []i32, keep_counts []i32, lane_proj_stride int) ! {
	mut m := sb.arenas
	// This is the batched verify commit/rollback boundary: reset SGF state
	// for every participating slot so the next chunk starts from delta 0.
	for sid in slot_ids {
		if sid >= 0 {
			sb.clear_sgf_slot_cb(int(sid))
		}
	}
	if m.active_arch.family == .nemochonk {
		return
	}
	if slot_ids.len != keep_counts.len {
		return error('replay_proj_keep_many_slots: slot_ids.len=${slot_ids.len} != keep_counts.len=${keep_counts.len}')
	}
	num_lanes := slot_ids.len
	if num_lanes <= 0 {
		m.gdn_bufs.proj_keep_active = false
		return
	}
	if num_lanes > 16 {
		return error('replay_proj_keep_many_slots: num_lanes=${num_lanes} exceeds max 16')
	}
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() {
		m.gdn_bufs.proj_keep_active = false
		return
	}
	n_gdn := m.manifest.cfg.gdn_layer_count()
	if n_gdn <= 0 {
		m.gdn_bufs.proj_keep_active = false
		return
	}
	if !m.gdn_bufs.proj_keep_active {
		return error('replay_proj_keep_many_slots: proj_keep arena was not captured for this pass (num_lanes=${num_lanes})')
	}
	slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
	if m.gdn_bufs.proj_keep_base == unsafe { nil }
		|| m.gdn_bufs.base_conv_state == unsafe { nil }
		|| m.gdn_bufs.base_ssm_state == unsafe { nil }
		|| m.gdn_bufs.a_log_f32 == unsafe { nil }
		|| m.gdn_bufs.dt_bias_f32 == unsafe { nil }
		|| m.kv_bufs.d_slots == unsafe { nil } {
		return error('replay_proj_keep_many_slots: missing required GDN/proj_keep buffer (proj_keep_base=${m.gdn_bufs.proj_keep_base != unsafe { nil }}, base_conv=${m.gdn_bufs.base_conv_state != unsafe { nil }}, base_ssm=${m.gdn_bufs.base_ssm_state != unsafe { nil }}, a_log=${m.gdn_bufs.a_log_f32 != unsafe { nil }}, dt_bias=${m.gdn_bufs.dt_bias_f32 != unsafe { nil }}, d_slots=${m.kv_bufs.d_slots != unsafe { nil }})')
	}
	eff_stride := if lane_proj_stride > 0 { lane_proj_stride } else { 1 }
	if m.gdn_bufs.proj_keep_cap_rows > 0 && num_lanes * eff_stride > m.gdn_bufs.proj_keep_cap_rows {
		return error('replay_proj_keep_many_slots: required rows=${num_lanes * eff_stride} exceeds proj_keep_cap_rows=${m.gdn_bufs.proj_keep_cap_rows}')
	}
	if m.gdn_bufs.d_accept_path == unsafe { nil } {
		m.gdn_bufs.d_accept_path = unsafe { &i32(cuda.malloc_device(64)!) }
	}
	for li := 0; li < num_lanes; li++ {
		sid := int(slot_ids[li])
		if sid < 0 || sid >= slots {
			return error('replay_proj_keep_many_slots: slot_ids[${li}]=${sid} out of bounds 0..${slots - 1}')
		}
		if sid < m.gdn_bufs.slot_gdn_is_fp8s.len && m.gdn_bufs.slot_gdn_is_fp8s[sid] {
			return error('replay_proj_keep_many_slots: slot ${sid} uses fp8s GDN state (proj_keep not captured)')
		}
		if keep_counts[li] < 0 || int(keep_counts[li]) > eff_stride {
			return error('replay_proj_keep_many_slots: keep_counts[${li}]=${keep_counts[li]} out of bounds 0..${eff_stride}')
		}
	}
	m.stage_aux_h2d_async(voidptr(m.kv_bufs.d_slots), slot_ids.data, u64(num_lanes) * 4)!
	m.kv_bufs.last_md_bsz = 0
	m.stage_aux_h2d_async(voidptr(m.gdn_bufs.d_accept_path), keep_counts.data, u64(num_lanes) * 4)!
	m.gdn_bufs.proj_keep_active = false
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
		rc := cuda.gdn_proj_replay_many_v2(keep_qkv_li, keep_a_li, keep_b_li, conv_hist_li, lw.gdn_conv_w, lw.gdn_conv_b, a_log_li, dt_bias_li, m.gdn_bufs.base_conv_state, m.gdn_bufs.base_ssm_state, m.kv_bufs.d_slots, m.gdn_bufs.d_accept_path, i32(num_lanes), i32(eff_stride), i32(lkh), i32(hkd), i32(lvh), i32(hvd), i32(n_gdn), i32(slots), i32(group), i32(gdn_idx), state_is_f16, replay_stream)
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

pub fn (mut sb Qwen4SlotBank) commit_tree_verify_slot(slot int, accept_path []i32) ! {
	mut m := sb.arenas
	// Tree verify advanced SGF last-pos across every proposed branch row;
	// committing the accepted path must reset the slot's SGF delta state.
	if slot >= 0 {
		sb.clear_sgf_slot_cb(slot)
	}
	if m.active_arch.family == .nemochonk {
		return
	}
	eff_keep := if accept_path.len > 16 { 16 } else { accept_path.len }
	if slot < 0 || eff_keep <= 0 || m.device_arena.dry_run || !cuda.is_cuda_enabled() {
		m.gdn_bufs.proj_keep_active = false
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
	m.gdn_bufs.proj_keep_active = false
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

pub fn (mut sb Qwen4SlotBank) append_dflash2_context_kv(slot_ids []i32, ring_pos []i32, n_new int) ! {
	mut m := sb.arenas
	if !sb.dflash_ready_cb() || m.device_arena.dry_run || !cuda.is_cuda_enabled() {
		return
	}
	bsz := if slot_ids.len < ring_pos.len { slot_ids.len } else { ring_pos.len }
	if bsz <= 0 || n_new <= 0 {
		return
	}
	if !sb.dflash.scratch_ready || sb.dflash.scratch_bsz < bsz {
		m.ensure_dflash_runtime_buffers()!
	}
	if sb.dflash.d_slot_ids == unsafe { nil } || sb.dflash.d_ring_pos == unsafe { nil } {
		return
	}
	m.stage_aux_h2d_async(voidptr(sb.dflash.d_slot_ids), slot_ids.data, u64(bsz) * 4)!
	m.stage_aux_h2d_async(voidptr(sb.dflash.d_ring_pos), ring_pos.data, u64(bsz) * 4)!
	sb.dflash.append_context_kv(sb.dflash.d_slot_ids, sb.dflash.d_ring_pos, bsz, n_new, m.streams.compute)!
	cap := if sb.dflash.tap_cap_rows > 0 { sb.dflash.tap_cap_rows } else { dflash.dflash_max_batch * 8 }
	eff_new := if bsz * n_new > cap { cap / bsz } else { n_new }
	for b in 0 .. bsz {
		sb.dflash.note_ring_append(int(slot_ids[b]), int(ring_pos[b]), eff_new)
	}
}
