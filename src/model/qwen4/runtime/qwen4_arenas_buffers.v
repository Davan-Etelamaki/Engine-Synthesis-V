module runtime

import cuda
import model.dflash
import model.qwen4.infra
import sys

// Sacred runtime VRAM floor (1.5 GiB for production models, 16 MiB for tiny
// synthetic test models with hidden_size < 512) that optional post-arena
// accelerator caches must leave free for CUDA context, cuBLASLt, MoE/PLE
// scratch, graphs, flat FA2 KV buffers, and Vision temporary buffers.
fn (m &Qwen4Arenas) optional_vram_floor_bytes() u64 {
	if m.manifest.cfg.hidden_size > 0 && m.manifest.cfg.hidden_size < 512 {
		return u64(16) * 1024 * 1024
	}
	return u64(1536) * 1024 * 1024
}

fn arena_buf_reusable(base voidptr, cur_bytes u64, req_bytes u64, cur_dim1 int, req_dim1 int, cur_dim2 u64, req_dim2 u64, exact_dims bool) bool {
	if base == unsafe { nil } || cur_bytes < req_bytes {
		return false
	}
	if exact_dims {
		return cur_dim1 == req_dim1 && cur_dim2 == req_dim2
	}
	return cur_dim1 >= req_dim1 && cur_dim2 >= req_dim2
}

// Allocate mandatory runtime device memory; on OOM, reclaim optional caches
// (flat KV, PHOTON coarse buffers, captured CUDA graphs, deltalog) and retry.
pub fn (mut m Qwen4Arenas) malloc_device_reclaim(bytes u64) !voidptr {
	if ptr := cuda.malloc_device(bytes) {
		return ptr
	}
	cuda.stream_synchronize(m.streams.compute)
	m.graph_runner.invalidate_captured()
	if m.kv_bufs.flat_kv_k_buf != unsafe { nil } {
		cuda.free_device(m.kv_bufs.flat_kv_k_buf)
		m.kv_bufs.flat_kv_k_buf = unsafe { nil }
	}
	if m.kv_bufs.flat_kv_v_buf != unsafe { nil } {
		cuda.free_device(m.kv_bufs.flat_kv_v_buf)
		m.kv_bufs.flat_kv_v_buf = unsafe { nil }
	}
	m.kv_bufs.flat_kv_cap = 0
	if m.kv_bufs.photon_k_coarse != unsafe { nil } || m.kv_bufs.photon_v_coarse != unsafe { nil }
		|| m.kv_bufs.photon_fine_k_ring != unsafe { nil } || m.kv_bufs.photon_lse_total != unsafe { nil }
		|| m.kv_bufs.photon_log_m_eff != unsafe { nil } {
		rc_ps := m.sync_photon_streams()
		if rc_ps != 0 {
			return error('malloc_device_reclaim: sync photon streams failed: rc=${rc_ps}')
		}
	}
	if m.kv_bufs.photon_k_coarse != unsafe { nil } {
		cuda.free_device(m.kv_bufs.photon_k_coarse)
		m.kv_bufs.photon_k_coarse = unsafe { nil }
	}
	if m.kv_bufs.photon_v_coarse != unsafe { nil } {
		cuda.free_device(m.kv_bufs.photon_v_coarse)
		m.kv_bufs.photon_v_coarse = unsafe { nil }
	}
	if m.kv_bufs.photon_fine_k_ring != unsafe { nil } {
		cuda.free_device(m.kv_bufs.photon_fine_k_ring)
		m.kv_bufs.photon_fine_k_ring = unsafe { nil }
		m.kv_bufs.photon_fine_v_ring = unsafe { nil }
	}
	m.kv_bufs.photon_fine_cap = 0
	m.kv_bufs.photon_fine_layer_stride = 0
	m.kv_bufs.photon_tail_cap = 0
	if m.kv_bufs.photon_lse_total != unsafe { nil } {
		cuda.free_device(voidptr(m.kv_bufs.photon_lse_total))
		m.kv_bufs.photon_lse_total = unsafe { nil }
	}
	m.kv_bufs.photon_lse_cap = 0
	m.kv_bufs.photon_lse_layer_stride = 0
	if m.kv_bufs.photon_log_m_eff != unsafe { nil } {
		cuda.free_device(voidptr(m.kv_bufs.photon_log_m_eff))
		m.kv_bufs.photon_log_m_eff = unsafe { nil }
	}
	m.kv_bufs.photon_log_m_eff_cap = 0
	m.kv_bufs.photon_log_m_eff_stride = 0
	m.kv_bufs.photon_log_m_eff_valid_chunks = []int{}
	m.kv_bufs.photon_coarse_cap = 0
	m.kv_bufs.photon_coarse_stride = 0
	if m.kv_bufs.photon_owner_slot >= 0 && m.kv_bufs.photon_owner_slot < m.kv_bufs.photon_coarse_len.len {
		m.kv_bufs.photon_coarse_len[m.kv_bufs.photon_owner_slot] = 0
	}
	if m.gdn_bufs.deltalog_base != unsafe { nil } {
		for s := 0; s < m.gdn_bufs.host_log_len.len; s++ {
			if m.gdn_bufs.host_log_len[s] > 0 {
				if m.flush_gdn_deltalog_cb != unsafe { nil } {
					m.flush_gdn_deltalog_cb(s) or {
						eprintln('[gdn] WARN: flush_gdn_deltalog(${s}) during deltalog reclaim failed: ${err}')
					}
				}
			}
		}
		cuda.stream_synchronize(m.streams.compute)
		cuda.free_device(m.gdn_bufs.deltalog_base)
		m.gdn_bufs.deltalog_base = unsafe { nil }
		m.gdn_bufs.deltalog_bytes = 0
		m.gdn_bufs.deltalog_slots = 0
		m.gdn_bufs.deltalog_window = 0
		m.gdn_bufs.deltalog_k = unsafe { nil }
		m.gdn_bufs.deltalog_delta = unsafe { nil }
		m.gdn_bufs.deltalog_g = unsafe { nil }
		m.gdn_bufs.deltalog_conv_ring = unsafe { nil }
		m.gdn_bufs.d_log_len = unsafe { nil }
		m.gdn_bufs.deltalog_verify_active = false
	}
	m.free_suffix_replay_buffers()
	if m.gdn_bufs.proj_keep_base != unsafe { nil } {
		cuda.stream_synchronize(m.streams.compute)
		if m.streams.aux != unsafe { nil } {
			cuda.stream_synchronize(m.streams.aux)
		}
		m.graph_runner.invalidate_captured()
		cuda.free_device(m.gdn_bufs.proj_keep_base)
		m.gdn_bufs.proj_keep_base = unsafe { nil }
		m.gdn_bufs.proj_keep_bytes = 0
		m.gdn_bufs.proj_keep_cap_rows = 0
		m.gdn_bufs.proj_keep_qkv = unsafe { nil }
		m.gdn_bufs.proj_keep_a = unsafe { nil }
		m.gdn_bufs.proj_keep_b = unsafe { nil }
		m.gdn_bufs.proj_keep_conv_hist = unsafe { nil }
		m.gdn_bufs.proj_keep_qkv_stride = 0
		m.gdn_bufs.proj_keep_ab_stride = 0
		m.gdn_bufs.proj_keep_conv_stride = 0
		m.gdn_bufs.proj_keep_active = false
		m.gdn_bufs.proj_keep_aux_pending = false
	}
	ptr := cuda.malloc_device(bytes) or { return err }
	return ptr
}

pub fn (mut m Qwen4Arenas) ensure_verify_ring() {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || m.gdn_bufs.verify_ring_base != unsafe { nil } {
		return
	}
	if m.gdn_bufs.base_conv_state == unsafe { nil } {
		return
	}
	n_gdn_v := u64(m.manifest.cfg.gdn_layer_count())
	if n_gdn_v == 0 {
		return
	}
	cs_v, ss_v := m.gdn_strides()
	conv_ring_sz := u64(infra.gdn_max_verify_steps) * n_gdn_v * cs_v
	ssm_ring_sz := u64(infra.gdn_max_verify_steps) * n_gdn_v * ss_v
	total_ring_sz := align_up_256(conv_ring_sz) + align_up_256(ssm_ring_sz)
	if total_ring_sz > 0 {
		free_b, _ := cuda.mem_info_bytes() or {
			eprintln('[gdn] WARN: ensure_verify_ring mem_info_bytes failed: ${err}')
			return
		}
		if free_b <= total_ring_sz + u64(1024) * 1024 * 1024 {
			return
		}
		if vbase := cuda.malloc_device(total_ring_sz) {
			m.gdn_bufs.verify_ring_base = vbase
			m.gdn_bufs.verify_ring_bytes = total_ring_sz
			m.gdn_bufs.verify_conv_ring = vbase
			m.gdn_bufs.verify_ssm_ring = unsafe { voidptr(u64(vbase) + align_up_256(conv_ring_sz)) }
			cuda.memset_async(vbase, 0, total_ring_sz, m.streams.compute)
		}
	}
}

pub fn (mut m Qwen4Arenas) ensure_proj_keep_arena(req_rows int) {
	if req_rows <= 0 || req_rows > infra.gdn_proj_keep_max_rows || m.device_arena.dry_run
		|| !cuda.is_cuda_enabled() {
		return
	}
	if m.gdn_bufs.base_conv_state == unsafe { nil } || m.gdn_bufs.base_ssm_state == unsafe { nil }
		|| m.gdn_bufs.stage_conv_state == unsafe { nil }
		|| m.gdn_bufs.stage_ssm_state == unsafe { nil } {
		return
	}
	kh := if m.manifest.cfg.linear_num_key_heads > 0 {
		m.manifest.cfg.linear_num_key_heads
	} else {
		16
	}
	dk := if m.manifest.cfg.linear_key_head_dim > 0 {
		m.manifest.cfg.linear_key_head_dim
	} else {
		128
	}
	vh := if m.manifest.cfg.linear_num_value_heads > 0 {
		m.manifest.cfg.linear_num_value_heads
	} else {
		48
	}
	dv := if m.manifest.cfg.linear_value_head_dim > 0 {
		m.manifest.cfg.linear_value_head_dim
	} else {
		128
	}
	conv_dim := u64(2 * kh * dk + vh * dv)
	if conv_dim == 0 || vh <= 0 {
		return
	}
	conv_lanes := if m.cfg.max_batch_size > 1 {
		if m.cfg.max_batch_size < 8 { u64(m.cfg.max_batch_size) } else { u64(8) }
	} else {
		u64(1)
	}
	conv_stride := align_up_256(conv_lanes * conv_dim * 6)
	n_gdn := u64(m.manifest.cfg.gdn_layer_count())
	if n_gdn == 0 {
		return
	}
	cap_rows := if req_rows <= 32 {
		32
	} else if req_rows <= 64 {
		64
	} else if req_rows <= 128 {
		128
	} else if req_rows <= 256 {
		256
	} else if req_rows <= 512 {
		512
	} else {
		infra.gdn_proj_keep_max_rows
	}
	qkv_stride := align_up_256(u64(cap_rows) * conv_dim * 2)
	ab_stride := align_up_256(u64(cap_rows) * u64(vh) * 2)
	qkv_total := align_up_256(n_gdn * qkv_stride)
	a_total := align_up_256(n_gdn * ab_stride)
	b_total := align_up_256(n_gdn * ab_stride)
	conv_total := align_up_256(n_gdn * conv_stride)
	total_sz := qkv_total + a_total + b_total + conv_total
	if total_sz == 0 {
		return
	}
	if arena_buf_reusable(m.gdn_bufs.proj_keep_base, m.gdn_bufs.proj_keep_bytes, total_sz,
		m.gdn_bufs.proj_keep_cap_rows, req_rows, m.gdn_bufs.proj_keep_conv_stride, conv_stride,
		false) {
		return
	}
	free_b, _ := cuda.mem_info_bytes() or {
		eprintln('[gdn] WARN: ensure_proj_keep_arena mem_info_bytes failed: ${err}')
		return
	}
	if free_b <= total_sz + u64(256) * 1024 * 1024 {
		return
	}
	if m.gdn_bufs.proj_keep_base != unsafe { nil } {
		cuda.stream_synchronize(m.streams.compute)
		if m.streams.aux != unsafe { nil } {
			cuda.stream_synchronize(m.streams.aux)
		}
		m.graph_runner.invalidate_captured()
		cuda.free_device(m.gdn_bufs.proj_keep_base)
		m.gdn_bufs.proj_keep_base = unsafe { nil }
		m.gdn_bufs.proj_keep_bytes = 0
		m.gdn_bufs.proj_keep_cap_rows = 0
		m.gdn_bufs.proj_keep_qkv = unsafe { nil }
		m.gdn_bufs.proj_keep_a = unsafe { nil }
		m.gdn_bufs.proj_keep_b = unsafe { nil }
		m.gdn_bufs.proj_keep_conv_hist = unsafe { nil }
		m.gdn_bufs.proj_keep_qkv_stride = 0
		m.gdn_bufs.proj_keep_ab_stride = 0
		m.gdn_bufs.proj_keep_conv_stride = 0
		m.gdn_bufs.proj_keep_aux_pending = false
	}
	if pbase := cuda.malloc_device(total_sz) {
		m.gdn_bufs.proj_keep_base = pbase
		m.gdn_bufs.proj_keep_bytes = total_sz
		m.gdn_bufs.proj_keep_cap_rows = cap_rows
		m.gdn_bufs.proj_keep_qkv = pbase
		m.gdn_bufs.proj_keep_a = unsafe { voidptr(u64(pbase) + qkv_total) }
		m.gdn_bufs.proj_keep_b = unsafe { voidptr(u64(pbase) + qkv_total + a_total) }
		m.gdn_bufs.proj_keep_conv_hist = unsafe { voidptr(u64(pbase) + qkv_total + a_total + b_total) }
		m.gdn_bufs.proj_keep_qkv_stride = qkv_stride
		m.gdn_bufs.proj_keep_ab_stride = ab_stride
		m.gdn_bufs.proj_keep_conv_stride = conv_stride
		cuda.memset_async(pbase, 0, total_sz, m.streams.compute)
		m.graph_runner.invalidate_captured()
	}
}

pub fn (mut m Qwen4Arenas) ensure_deltalog_buffers(window_w int) {
	if window_w <= 0 || m.device_arena.dry_run || !cuda.is_cuda_enabled() {
		return
	}
	if m.gdn_bufs.base_conv_state == unsafe { nil } || m.gdn_bufs.base_ssm_state == unsafe { nil } {
		return
	}
	n_gdn := u64(m.manifest.cfg.gdn_layer_count())
	if n_gdn == 0 {
		return
	}
	slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
	kh := if m.manifest.cfg.linear_num_key_heads > 0 {
		m.manifest.cfg.linear_num_key_heads
	} else {
		16
	}
	vh := if m.manifest.cfg.linear_num_value_heads > 0 {
		m.manifest.cfg.linear_num_value_heads
	} else {
		48
	}
	dk := if m.manifest.cfg.linear_key_head_dim > 0 {
		m.manifest.cfg.linear_key_head_dim
	} else {
		128
	}
	dv := if m.manifest.cfg.linear_value_head_dim > 0 {
		m.manifest.cfg.linear_value_head_dim
	} else {
		128
	}
	cs, _ := m.gdn_strides()
	total_ls := n_gdn * u64(slots)
	w := u64(window_w)
	k_sz := align_up_256(total_ls * w * u64(kh) * u64(dk) * 2)
	d_sz := align_up_256(total_ls * w * u64(vh) * u64(dv) * 4)
	g_sz := align_up_256(total_ls * w * u64(vh) * 4)
	c_sz := align_up_256(total_ls * w * cs)
	l_sz := align_up_256(u64(slots) * 4)
	total_sz := k_sz + d_sz + g_sz + c_sz + l_sz
	if arena_buf_reusable(m.gdn_bufs.deltalog_base, m.gdn_bufs.deltalog_bytes, total_sz,
		m.gdn_bufs.deltalog_slots, slots, u64(m.gdn_bufs.deltalog_window), u64(window_w), true) {
		if m.gdn_bufs.host_log_len.len < slots {
			for m.gdn_bufs.host_log_len.len < slots {
				m.gdn_bufs.host_log_len << 0
			}
		}
		return
	}
	if m.gdn_bufs.deltalog_base != unsafe { nil } {
		for s := 0; s < m.gdn_bufs.host_log_len.len; s++ {
			if m.gdn_bufs.host_log_len[s] > 0 {
				if m.flush_gdn_deltalog_cb != unsafe { nil } {
					m.flush_gdn_deltalog_cb(s) or {
						eprintln('[gdn] WARN: flush_gdn_deltalog(${s}) during deltalog reclaim failed: ${err}')
					}
				}
			}
		}
		cuda.stream_synchronize(m.streams.compute)
		m.graph_runner.invalidate_captured()
		cuda.free_device(m.gdn_bufs.deltalog_base)
		m.gdn_bufs.deltalog_base = unsafe { nil }
		m.gdn_bufs.deltalog_bytes = 0
		m.gdn_bufs.deltalog_slots = 0
		m.gdn_bufs.deltalog_window = 0
		m.gdn_bufs.deltalog_k = unsafe { nil }
		m.gdn_bufs.deltalog_delta = unsafe { nil }
		m.gdn_bufs.deltalog_g = unsafe { nil }
		m.gdn_bufs.deltalog_conv_ring = unsafe { nil }
		m.gdn_bufs.d_log_len = unsafe { nil }
	}
	if total_sz > 0 {
		free_b, _ := cuda.mem_info_bytes() or {
			eprintln('[gdn] WARN: ensure_deltalog_buffers mem_info_bytes failed: ${err}')
			return
		}
		if free_b <= total_sz + m.optional_vram_floor_bytes() {
			return
		}
		if dbase := cuda.malloc_device(total_sz) {
			b := u64(dbase)
			m.gdn_bufs.deltalog_base = dbase
			m.gdn_bufs.deltalog_bytes = total_sz
			m.gdn_bufs.deltalog_slots = slots
			m.gdn_bufs.deltalog_window = window_w
			m.gdn_bufs.deltalog_k = dbase
			m.gdn_bufs.deltalog_delta = unsafe { voidptr(b + k_sz) }
			m.gdn_bufs.deltalog_g = unsafe { voidptr(b + k_sz + d_sz) }
			m.gdn_bufs.deltalog_conv_ring = unsafe { voidptr(b + k_sz + d_sz + g_sz) }
			m.gdn_bufs.d_log_len = unsafe { &i32(b + k_sz + d_sz + g_sz + c_sz) }
			m.gdn_bufs.host_log_len = []int{len: slots, init: 0}
			cuda.memset_async(dbase, 0, total_sz, m.streams.compute)
			m.graph_runner.invalidate_captured()
		}
	}
}

pub fn (mut m Qwen4Arenas) ensure_lm_head_screen(hidden_dim int, vocab_size int) bool {
	if m.act.lm_head_screen_hi != unsafe { nil } && m.act.lm_head_screen_sc != unsafe { nil }
		&& m.act.lm_head_screen_w == m.act.lm_head_w {
		return true
	}
	if !m.cfg.lm_head_screen_enabled || !m.act.lm_head_exl3 || m.act.lm_head_w == unsafe { nil }
		|| m.act.lm_head_screen_tried || !cuda.is_cuda_enabled() || m.device_arena.dry_run
		|| hidden_dim <= 0 || vocab_size <= 0 || (hidden_dim & 127) != 0 || (vocab_size & 127) != 0 {
		return false
	}
	m.act.lm_head_screen_tried = true
	hi_bytes := u64(vocab_size) * u64(hidden_dim / 2)
	sc_bytes := u64(vocab_size) * u64(hidden_dim / 128) * 2
	need := hi_bytes + sc_bytes
	free_b, _ := cuda.mem_info_bytes() or {
		eprintln('[qwen4_arenas] WARN: lm_head_screen mem_info_bytes failed: ${err}')
		return false
	}
	if free_b <= need + m.optional_vram_floor_bytes() {
		return false
	}
	hi_ptr := cuda.malloc_device(hi_bytes) or {
		eprintln('[qwen4_arenas] WARN: lm_head_screen malloc_device(${hi_bytes}) failed: ${err}')
		return false
	}
	sc_ptr := cuda.malloc_device(sc_bytes) or {
		cuda.free_device(hi_ptr)
		return false
	}
	rc := cuda.build_lm_head_screen_4bit_exl3(m.act.lm_head_w, m.act.lm_head_suh, m.act.lm_head_svh,
		unsafe { &u8(hi_ptr) }, sc_ptr,
		i32(hidden_dim), i32(vocab_size), i32(m.act.lm_head_bpw), i32(m.act.lm_head_cb),
		m.streams.compute)
	if rc != 0 {
		cuda.free_device(sc_ptr)
		cuda.free_device(hi_ptr)
		return false
	}
	m.act.lm_head_screen_hi = unsafe { &u8(hi_ptr) }
	m.act.lm_head_screen_sc = sc_ptr
	m.act.lm_head_screen_w = m.act.lm_head_w
	return true
}

fn (mut m Qwen4Arenas) ensure_gdn_i8_buffers() bool {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || m.gdn_bufs.base_conv_state == unsafe { nil } {
		return false
	}
	n_gdn := u64(m.manifest.cfg.gdn_layer_count())
	if n_gdn == 0 {
		return false
	}
	slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
	vh := if m.manifest.cfg.linear_num_value_heads > 0 {
		m.manifest.cfg.linear_num_value_heads
	} else {
		48
	}
	dk := if m.manifest.cfg.linear_key_head_dim > 0 {
		m.manifest.cfg.linear_key_head_dim
	} else {
		128
	}
	dv := if m.manifest.cfg.linear_value_head_dim > 0 {
		m.manifest.cfg.linear_value_head_dim
	} else {
		128
	}
	if dk != dv || (dv & 63) != 0 {
		return false
	}
	total_ls := n_gdn * u64(slots)
	ssm_per_ls := u64(vh) * u64(dk) * u64(dv)
	sc_per_ls := u64(vh) * u64(dk) * u64(dv / 64) * 4
	err_per_ls := ssm_per_ls / 2
	i8_plane := align_up_256(total_ls * ssm_per_ls)
	sc_plane := align_up_256(total_ls * sc_per_ls)
	err_plane := if m.cfg.gdn_state_ef_enabled {
		align_up_256(total_ls * err_per_ls)
	} else {
		u64(0)
	}
	half_sz := i8_plane + sc_plane + err_plane
	total_sz := half_sz * 2
	if total_sz == 0 {
		return false
	}
	if arena_buf_reusable(m.gdn_bufs.ssm_i8_base, m.gdn_bufs.ssm_i8_bytes, total_sz,
		m.gdn_bufs.ssm_i8_slots, slots, 0, 0, true) {
		for m.gdn_bufs.slot_gdn_is_i8.len < slots {
			m.gdn_bufs.slot_gdn_is_i8 << false
		}
		for m.gdn_bufs.slot_gdn_is_ef.len < slots {
			m.gdn_bufs.slot_gdn_is_ef << false
		}
		return true
	}
	if m.gdn_bufs.ssm_i8_base != unsafe { nil } {
		cuda.stream_synchronize(m.streams.compute)
		m.graph_runner.invalidate_captured()
		cuda.free_device(m.gdn_bufs.ssm_i8_base)
		m.gdn_bufs.ssm_i8_base = unsafe { nil }
		m.gdn_bufs.ssm_i8_bytes = 0
		m.gdn_bufs.ssm_i8_slots = 0
		m.gdn_bufs.base_ssm_i8 = unsafe { nil }
		m.gdn_bufs.base_ssm_scales = unsafe { nil }
		m.gdn_bufs.base_ssm_err_i4 = unsafe { nil }
		m.gdn_bufs.stage_ssm_i8 = unsafe { nil }
		m.gdn_bufs.stage_ssm_scales = unsafe { nil }
		m.gdn_bufs.stage_ssm_err_i4 = unsafe { nil }
	}
	free_b, _ := cuda.mem_info_bytes() or {
		eprintln('[qwen4_arenas] WARN: gdn_i8 mem_info_bytes failed: ${err}')
		return false
	}
	if free_b <= total_sz + m.optional_vram_floor_bytes() {
		return false
	}
	dbase := cuda.malloc_device(total_sz) or {
		eprintln('[qwen4_arenas] WARN: gdn_i8 malloc_device(${total_sz}) failed: ${err}')
		return false
	}
	b := u64(dbase)
	m.gdn_bufs.ssm_i8_base = dbase
	m.gdn_bufs.ssm_i8_bytes = total_sz
	m.gdn_bufs.ssm_i8_slots = slots
	m.gdn_bufs.base_ssm_i8 = unsafe { &i8(b) }
	m.gdn_bufs.base_ssm_scales = unsafe { &f32(b + i8_plane) }
	m.gdn_bufs.base_ssm_err_i4 = if err_plane > 0 {
		unsafe { &u8(b + i8_plane + sc_plane) }
	} else {
		unsafe { &u8(nil) }
	}
	m.gdn_bufs.stage_ssm_i8 = unsafe { &i8(b + half_sz) }
	m.gdn_bufs.stage_ssm_scales = unsafe { &f32(b + half_sz + i8_plane) }
	m.gdn_bufs.stage_ssm_err_i4 = if err_plane > 0 {
		unsafe { &u8(b + half_sz + i8_plane + sc_plane) }
	} else {
		unsafe { &u8(nil) }
	}
	m.gdn_bufs.slot_gdn_is_i8 = []bool{len: slots, init: false}
	m.gdn_bufs.slot_gdn_is_ef = []bool{len: slots, init: false}
	cuda.memset_async(dbase, 0, total_sz, m.streams.compute)
	return true
}

pub fn (mut m Qwen4Arenas) ensure_gdn_fp8s_buffers() bool {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || m.gdn_bufs.base_conv_state == unsafe { nil } {
		return false
	}
	if m.cfg.gdn_state_fp8s_mode <= 0 {
		return false
	}
	n_gdn := u64(m.manifest.cfg.gdn_layer_count())
	if n_gdn == 0 {
		return false
	}
	slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
	vh := if m.manifest.cfg.linear_num_value_heads > 0 {
		m.manifest.cfg.linear_num_value_heads
	} else {
		48
	}
	dk := if m.manifest.cfg.linear_key_head_dim > 0 {
		m.manifest.cfg.linear_key_head_dim
	} else {
		128
	}
	dv := if m.manifest.cfg.linear_value_head_dim > 0 {
		m.manifest.cfg.linear_value_head_dim
	} else {
		128
	}
	total_ls := n_gdn * u64(slots)
	ssm_per_ls := u64(vh) * u64(dk) * u64(dv)
	sc_per_ls := u64(vh) * u64(dk) * u64((dv + 31) / 32) * 4
	fp8_plane := align_up_256(total_ls * ssm_per_ls)
	sc_plane := align_up_256(total_ls * sc_per_ls)
	half_sz := fp8_plane + sc_plane
	total_sz := half_sz * 2
	if total_sz == 0 {
		return false
	}
	if arena_buf_reusable(m.gdn_bufs.ssm_fp8s_base, m.gdn_bufs.ssm_fp8s_bytes, total_sz,
		m.gdn_bufs.ssm_fp8s_slots, slots, 0, 0, true) {
		for m.gdn_bufs.slot_gdn_is_fp8s.len < slots {
			m.gdn_bufs.slot_gdn_is_fp8s << false
		}
		return true
	}
	if m.gdn_bufs.ssm_fp8s_base != unsafe { nil } {
		cuda.stream_synchronize(m.streams.compute)
		m.graph_runner.invalidate_captured()
		cuda.free_device(m.gdn_bufs.ssm_fp8s_base)
		m.gdn_bufs.ssm_fp8s_base = unsafe { nil }
		m.gdn_bufs.ssm_fp8s_bytes = 0
		m.gdn_bufs.ssm_fp8s_slots = 0
		m.gdn_bufs.base_ssm_fp8s = unsafe { nil }
		m.gdn_bufs.base_ssm_fp8s_scales = unsafe { nil }
		m.gdn_bufs.stage_ssm_fp8s = unsafe { nil }
		m.gdn_bufs.stage_ssm_fp8s_scales = unsafe { nil }
	}
	free_b, _ := cuda.mem_info_bytes() or {
		eprintln('[qwen4_arenas] WARN: gdn_fp8s mem_info_bytes failed: ${err}')
		return false
	}
	if free_b <= total_sz + m.optional_vram_floor_bytes() {
		return false
	}
	dbase := cuda.malloc_device(total_sz) or {
		eprintln('[qwen4_arenas] WARN: gdn_fp8s malloc_device(${total_sz}) failed: ${err}')
		return false
	}
	m.graph_runner.invalidate_captured()
	b := u64(dbase)
	m.gdn_bufs.ssm_fp8s_base = dbase
	m.gdn_bufs.ssm_fp8s_bytes = total_sz
	m.gdn_bufs.ssm_fp8s_slots = slots
	m.gdn_bufs.base_ssm_fp8s = unsafe { voidptr(b) }
	m.gdn_bufs.base_ssm_fp8s_scales = unsafe { voidptr(b + fp8_plane) }
	m.gdn_bufs.stage_ssm_fp8s = unsafe { voidptr(b + half_sz) }
	m.gdn_bufs.stage_ssm_fp8s_scales = unsafe { voidptr(b + half_sz + fp8_plane) }
	m.gdn_bufs.slot_gdn_is_fp8s = []bool{len: slots, init: false}
	cuda.memset_async(dbase, 0, total_sz, m.streams.compute)
	return true
}

pub fn (mut m Qwen4Arenas) ensure_dflash_runtime_buffers() ! {
	if !m.dflash.active || !m.dflash.gpu_ready {
		return
	}
	was_ready := m.dflash.scratch_ready
	slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
	m.dflash.ensure_runtime_buffers(slots, dflash.dflash_max_batch)!
	if !was_ready && m.dflash.scratch_ready {
		m.graph_runner.invalidate_captured()
	}
}

pub fn (mut m Qwen4Arenas) ensure_hydragen_scratch(bsz int, num_q_heads int, head_dim int) bool {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || bsz <= 0 || num_q_heads <= 0 || head_dim <= 0 {
		return false
	}
	o_bytes := align_up_256(u64(bsz) * u64(num_q_heads) * u64(head_dim) * 2)
	lse_bytes := align_up_256(u64(bsz) * u64(num_q_heads) * 4)
	need := (o_bytes + lse_bytes) * 2
	if m.kv_bufs.hydragen_scratch != unsafe { nil } && m.kv_bufs.hydragen_scratch_cap >= need {
		return true
	}
	if m.kv_bufs.hydragen_scratch != unsafe { nil } {
		cuda.stream_synchronize(m.streams.compute)
		m.graph_runner.invalidate_captured()
		cuda.free_device(m.kv_bufs.hydragen_scratch)
		m.kv_bufs.hydragen_scratch = unsafe { nil }
		m.kv_bufs.hydragen_scratch_cap = 0
	}
	free_b, _ := cuda.mem_info_bytes() or {
		eprintln('[qwen4_arenas] WARN: hydragen_scratch mem_info_bytes failed: ${err}')
		return false
	}
	if free_b <= need + u64(512) * 1024 * 1024 {
		return false
	}
	ptr := cuda.malloc_device(need) or {
		eprintln('[qwen4_arenas] WARN: hydragen_scratch malloc_device(${need}) failed: ${err}')
		return false
	}
	m.kv_bufs.hydragen_scratch = ptr
	m.kv_bufs.hydragen_scratch_cap = need
	return true
}

pub fn (mut m Qwen4Arenas) ensure_async_attn_state(hidden_dim int) bool {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || !m.cfg.async_attn_enabled || hidden_dim <= 0 {
		return false
	}
	slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
	n_qsa := if m.qsa_layers.len > 0 { m.qsa_layers.len } else { 1 }
	if m.async_attn.buf_base != unsafe { nil } && m.async_attn.max_slots >= slots
		&& m.async_attn.num_qsa == n_qsa && m.async_attn.hidden_dim == hidden_dim {
		return true
	}
	m.free_async_attn_state()
	n_pairs := slots * n_qsa
	total_bytes := u64(n_pairs) * 2 * u64(hidden_dim) * 2
	if total_bytes == 0 {
		return false
	}
	free_b, _ := cuda.mem_info_bytes() or {
		eprintln('[qwen4_arenas] WARN: async_attn mem_info_bytes failed: ${err}')
		return false
	}
	if free_b <= total_bytes + u64(512) * 1024 * 1024 {
		return false
	}
	ptr := cuda.malloc_device(total_bytes) or {
		eprintln('[qwen4_arenas] WARN: async_attn malloc_device(${total_bytes}) failed: ${err}')
		return false
	}
	cuda.memset_async(ptr, 0, total_bytes, m.streams.compute)
	m.async_attn.buf_base = ptr
	m.async_attn.buf_bytes = total_bytes
	m.async_attn.max_slots = slots
	m.async_attn.num_qsa = n_qsa
	m.async_attn.hidden_dim = hidden_dim
	m.async_attn.ev = []cuda.Event{len: n_pairs * 2, init: unsafe { nil }}
	m.async_attn.ev_armed = []bool{len: n_pairs * 2, init: false}
	m.async_attn.parity = []int{len: n_pairs, init: 0}
	m.async_attn.valid = []bool{len: n_pairs, init: false}
	m.async_attn.aux_in_flight = false
	return true
}

pub fn (m &Qwen4Arenas) async_attn_y_buf(slot int, qsa_idx int, p int) voidptr {
	if m.async_attn.buf_base == unsafe { nil } || m.async_attn.hidden_dim <= 0 || slot < 0
		|| slot >= m.async_attn.max_slots || qsa_idx < 0 || qsa_idx >= m.async_attn.num_qsa {
		return unsafe { nil }
	}
	slot_bytes := u64(m.async_attn.hidden_dim) * 2
	buf_idx := (slot * m.async_attn.num_qsa + qsa_idx) * 2 + (p & 1)
	off := u64(buf_idx) * slot_bytes
	if m.async_attn.buf_bytes < slot_bytes || off > m.async_attn.buf_bytes - slot_bytes {
		return unsafe { nil }
	}
	return unsafe { voidptr(u64(m.async_attn.buf_base) + off) }
}

pub fn (mut m Qwen4Arenas) reset_async_attn_slot(slot int) {
	if m.async_attn.num_qsa <= 0 || slot < 0 || slot >= m.async_attn.max_slots {
		return
	}
	for q := 0; q < m.async_attn.num_qsa; q++ {
		idx := slot * m.async_attn.num_qsa + q
		if idx < m.async_attn.valid.len {
			m.async_attn.valid[idx] = false
		}
		if idx < m.async_attn.parity.len {
			m.async_attn.parity[idx] = 0
		}
		for p := 0; p < 2; p++ {
			eidx := idx * 2 + p
			if eidx < m.async_attn.ev_armed.len && m.async_attn.ev_armed[eidx] {
				if eidx < m.async_attn.ev.len && m.async_attn.ev[eidx] != unsafe { nil } {
					rc_ev := cuda.event_synchronize(m.async_attn.ev[eidx])
					if rc_ev != 0 {
						eprintln('[async_attn] WARN: event_synchronize(${eidx}) rc=${rc_ev}')
					}
				}
				m.async_attn.ev_armed[eidx] = false
			}
		}
	}
	m.async_attn.aux_in_flight = false
}

fn (mut m Qwen4Arenas) free_async_attn_state() {
	if m.async_attn.buf_base != unsafe { nil } {
		if m.streams.aux != unsafe { nil } {
			cuda.stream_synchronize(m.streams.aux)
		}
		cuda.stream_synchronize(m.streams.compute)
		m.graph_runner.invalidate_captured()
		cuda.free_device(m.async_attn.buf_base)
		m.async_attn.buf_base = unsafe { nil }
	}
	for i := 0; i < m.async_attn.ev.len; i++ {
		if m.async_attn.ev[i] != unsafe { nil } {
			cuda.event_destroy(m.async_attn.ev[i])
			m.async_attn.ev[i] = unsafe { nil }
		}
	}
	m.async_attn.buf_bytes = 0
	m.async_attn.max_slots = 0
	m.async_attn.num_qsa = 0
	m.async_attn.hidden_dim = 0
	m.async_attn.ev = []cuda.Event{}
	m.async_attn.ev_armed = []bool{}
	m.async_attn.parity = []int{}
	m.async_attn.valid = []bool{}
	m.async_attn.aux_in_flight = false
}

pub fn (mut m Qwen4Arenas) acquire_step_meta_pinned(need_bytes u64) !(voidptr, int) {
	need_pair := need_bytes * 2
	if need_pair > 0 {
		if m.pinned.step_meta_pinned == unsafe { nil } || m.pinned.step_meta_cap < need_pair {
			if m.pinned.step_meta_pinned != unsafe { nil } {
				rc_sy := cuda.stream_synchronize(m.streams.compute)
				if rc_sy != 0 {
					return error('acquire_step_meta_pinned: stream_synchronize rc=${rc_sy}')
				}
				cuda.free_host_pinned(m.pinned.step_meta_pinned)
				m.pinned.step_meta_pinned = unsafe { nil }
				m.pinned.step_meta_cap = 0
			}
			slot_b := if need_bytes < u64(4096) { u64(4096) } else { need_bytes }
			cap_b := slot_b * 2
			m.pinned.step_meta_pinned = cuda.malloc_host_pinned(cap_b)!
			m.pinned.step_meta_cap = cap_b
			m.pinned.step_meta_ev_armed[0] = false
			m.pinned.step_meta_ev_armed[1] = false
		}
	}
	half := m.pinned.step_meta_parity & 1
	m.pinned.step_meta_parity ^= 1
	if m.pinned.step_meta_ev[half] == unsafe { nil } {
		m.pinned.step_meta_ev[half] = cuda.event_create()
	}
	if m.pinned.step_meta_ev_armed[half] {
		rc_ev := cuda.event_synchronize(m.pinned.step_meta_ev[half])
		if rc_ev != 0 {
			return error('acquire_step_meta_pinned: event_synchronize rc=${rc_ev}')
		}
		m.pinned.step_meta_ev_armed[half] = false
	}
	base := if half == 1 && m.pinned.step_meta_cap >= need_pair {
		unsafe { voidptr(u64(m.pinned.step_meta_pinned) + m.pinned.step_meta_cap / 2) }
	} else {
		m.pinned.step_meta_pinned
	}
	return base, half
}

pub fn (mut m Qwen4Arenas) release_step_meta_pinned(half int) {
	h := half & 1
	if m.pinned.step_meta_ev[h] == unsafe { nil } {
		m.pinned.step_meta_ev[h] = cuda.event_create()
	}
	if m.pinned.step_meta_ev[h] != unsafe { nil } {
		rc_rec := cuda.event_record(m.pinned.step_meta_ev[h], m.streams.compute)
		if rc_rec != 0 {
			eprintln('[arenas] WARN: release_step_meta_pinned event_record rc=${rc_rec}')
		} else {
			m.pinned.step_meta_ev_armed[h] = true
		}
	}
}

pub fn (mut m Qwen4Arenas) mark_compute_stream_synced() {
	m.pinned.step_meta_ev_armed[0] = false
	m.pinned.step_meta_ev_armed[1] = false
	synced_stream := voidptr(m.streams.compute)
	for i := 0; i < 8; i++ {
		if m.aux_ring.armed[i] && m.aux_ring.armed_stream[i] == synced_stream {
			m.aux_ring.armed[i] = false
			m.aux_ring.armed_stream[i] = unsafe { nil }
		}
	}
}

pub fn (mut m Qwen4Arenas) stage_aux_h2d_async(dst voidptr, src voidptr, bytes u64) ! {
	if bytes == 0 || dst == unsafe { nil } || src == unsafe { nil } {
		return
	}
	if dst == voidptr(m.kv_bufs.d_slots) || dst == voidptr(m.kv_bufs.d_block_table) {
		m.kv_bufs.last_md_bsz = 0
	}
	slot := m.aux_ring.ring_idx & 7
	m.aux_ring.ring_idx++
	if m.aux_ring.ev[slot] == unsafe { nil } {
		m.aux_ring.ev[slot] = cuda.event_create()
	}
	if m.aux_ring.armed[slot] {
		rc_ev := cuda.event_synchronize(m.aux_ring.ev[slot])
		if rc_ev != 0 {
			return error('stage_aux_h2d_async: event_synchronize rc=${rc_ev}')
		}
		m.aux_ring.armed[slot] = false
		m.aux_ring.armed_stream[slot] = unsafe { nil }
	}
	if m.aux_ring.pinned[slot] == unsafe { nil } || m.aux_ring.cap[slot] < bytes {
		if m.aux_ring.pinned[slot] != unsafe { nil } {
			rc_sy := cuda.stream_synchronize(m.streams.compute)
			if rc_sy != 0 {
				return error('stage_aux_h2d_async: stream_synchronize rc=${rc_sy}')
			}
			cuda.free_host_pinned(m.aux_ring.pinned[slot])
			m.aux_ring.pinned[slot] = unsafe { nil }
			m.aux_ring.cap[slot] = 0
		}
		cap_b := if bytes < u64(4096) { u64(4096) } else { bytes }
		m.aux_ring.pinned[slot] = cuda.malloc_host_pinned(cap_b)!
		m.aux_ring.cap[slot] = cap_b
	}
	unsafe { sys.c_memcpy(m.aux_ring.pinned[slot], src, bytes) }
	rc_cp := cuda.memcpy_async(dst, m.aux_ring.pinned[slot], bytes, cuda.cuda_memcpy_host_to_device, m.streams.compute)
	if rc_cp != 0 {
		return error('stage_aux_h2d_async: cuda.memcpy_async rc=${rc_cp}')
	}
	if m.aux_ring.ev[slot] != unsafe { nil } {
		rc_rec := cuda.event_record(m.aux_ring.ev[slot], m.streams.compute)
		if rc_rec != 0 {
			rc_fb := cuda.stream_synchronize(m.streams.compute)
			if rc_fb != 0 {
				m.aux_ring.pinned[slot] = unsafe { nil }
				m.aux_ring.cap[slot] = 0
				m.aux_ring.armed[slot] = false
				m.aux_ring.armed_stream[slot] = unsafe { nil }
			}
			return error('stage_aux_h2d_async: cuda.event_record rc=${rc_rec} (fallback sync rc=${rc_fb})')
		}
		m.aux_ring.armed[slot] = true
		m.aux_ring.armed_stream[slot] = voidptr(m.streams.compute)
	}
}

pub fn (mut m Qwen4Arenas) ensure_qsa_indexer_buffers(num_blocks int, idx_heads int, idx_dim int) bool {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || num_blocks <= 0 || idx_heads <= 0 || idx_dim <= 0 {
		return false
	}
	blk_bytes := align_up_256(u64(num_blocks) * u64(idx_heads) * u64(idx_dim) * 2)
	sc_bytes := align_up_256(u64(num_blocks) * 4)
	rec_bytes := align_up_256(u64(num_blocks) * 4)
	need := blk_bytes + sc_bytes + rec_bytes
	if arena_buf_reusable(m.kv_bufs.qsa_idx_k_blocks, m.kv_bufs.qsa_idx_cap, need,
		m.kv_bufs.qsa_idx_max_blocks, num_blocks, 0, 0, false) {
		return true
	}
	free_b, _ := cuda.mem_info_bytes() or {
		eprintln('[qwen4_arenas] WARN: qsa_idx mem_info_bytes failed: ${err}')
		return false
	}
	if free_b <= need + m.optional_vram_floor_bytes() {
		return false
	}
	if m.kv_bufs.qsa_idx_k_blocks != unsafe { nil } {
		cuda.stream_synchronize(m.streams.compute)
		m.graph_runner.invalidate_captured()
		cuda.free_device(m.kv_bufs.qsa_idx_k_blocks)
		m.kv_bufs.qsa_idx_k_blocks = unsafe { nil }
		m.kv_bufs.qsa_idx_scores = unsafe { nil }
		m.kv_bufs.qsa_idx_recency = unsafe { nil }
		m.kv_bufs.qsa_idx_cap = 0
		m.kv_bufs.qsa_idx_max_blocks = 0
	}
	ptr := cuda.malloc_device(need) or {
		eprintln('[qwen4_arenas] WARN: qsa_idx malloc_device(${need}) failed: ${err}')
		return false
	}
	m.graph_runner.invalidate_captured()
	cuda.memset_async(ptr, 0, need, m.streams.compute)
	base := u64(ptr)
	m.kv_bufs.qsa_idx_k_blocks = ptr
	m.kv_bufs.qsa_idx_scores = unsafe { &f32(base + blk_bytes) }
	m.kv_bufs.qsa_idx_recency = unsafe { &i32(base + blk_bytes + sc_bytes) }
	m.kv_bufs.qsa_idx_cap = need
	m.kv_bufs.qsa_idx_max_blocks = num_blocks
	return true
}

pub fn (mut m Qwen4Arenas) ensure_specache_buffers(num_pages int, num_kv_heads int, head_dim int) bool {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || num_pages <= 0 || num_kv_heads <= 0 || head_dim <= 0 {
		return false
	}
	if m.kv_bufs.specache_codes_2bit != unsafe { nil } && m.kv_bufs.specache_cap_pages >= num_pages {
		return true
	}
	ps := if m.cfg.page_size > 0 { m.cfg.page_size } else { 256 }
	max_seq_p := if m.cfg.max_seq_len > 0 { (m.cfg.max_seq_len + ps - 1) / ps } else { num_pages }
	alloc_pages := if max_seq_p > num_pages { max_seq_p } else { num_pages }
	codes_bytes := align_up_256((u64(alloc_pages) * u64(num_kv_heads) * u64(head_dim) + 3) / 4)
	sz_bytes := align_up_256(u64(alloc_pages) * u64(num_kv_heads) * 4)
	sc_bytes := align_up_256(u64(alloc_pages) * 4)
	need := codes_bytes + sz_bytes + sc_bytes
	free_b, _ := cuda.mem_info_bytes() or {
		eprintln('[qwen4_arenas] WARN: specache mem_info_bytes failed: ${err}')
		return false
	}
	if free_b <= need + m.optional_vram_floor_bytes() {
		return false
	}
	if m.kv_bufs.specache_codes_2bit != unsafe { nil } {
		cuda.stream_synchronize(m.streams.compute)
		m.graph_runner.invalidate_captured()
		cuda.free_device(voidptr(m.kv_bufs.specache_codes_2bit))
		m.kv_bufs.specache_codes_2bit = unsafe { nil }
		m.kv_bufs.specache_scale_zero = unsafe { nil }
		m.kv_bufs.specache_scores = unsafe { nil }
		m.kv_bufs.specache_cap_pages = 0
	}
	ptr := cuda.malloc_device(need) or {
		eprintln('[qwen4_arenas] WARN: specache malloc_device(${need}) failed: ${err}')
		return false
	}
	m.graph_runner.invalidate_captured()
	cuda.memset_async(ptr, 0, need, m.streams.compute)
	base := u64(ptr)
	m.kv_bufs.specache_codes_2bit = unsafe { &u8(ptr) }
	m.kv_bufs.specache_scale_zero = unsafe { voidptr(base + codes_bytes) }
	m.kv_bufs.specache_scores = unsafe { &f32(base + codes_bytes + sz_bytes) }
	m.kv_bufs.specache_cap_pages = alloc_pages
	return true
}

pub fn (mut m Qwen4Arenas) ensure_pillar_buffers(num_pages int) bool {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || num_pages <= 0 {
		return false
	}
	if m.kv_bufs.pillar_ema_scores != unsafe { nil } && m.kv_bufs.pillar_cap_pages >= num_pages {
		return true
	}
	ps := if m.cfg.page_size > 0 { m.cfg.page_size } else { 256 }
	max_seq_p := if m.cfg.max_seq_len > 0 { (m.cfg.max_seq_len + ps - 1) / ps } else { num_pages }
	alloc_pages := if max_seq_p > num_pages { max_seq_p } else { num_pages }
	sc_bytes := align_up_256(u64(alloc_pages) * 4)
	idx_bytes := align_up_256(u64(alloc_pages) * 4)
	need := sc_bytes + idx_bytes
	free_b, _ := cuda.mem_info_bytes() or {
		eprintln('[qwen4_arenas] WARN: pillar mem_info_bytes failed: ${err}')
		return false
	}
	if free_b <= need + m.optional_vram_floor_bytes() {
		return false
	}
	if m.kv_bufs.pillar_ema_scores != unsafe { nil } {
		cuda.stream_synchronize(m.streams.compute)
		m.graph_runner.invalidate_captured()
		cuda.free_device(voidptr(m.kv_bufs.pillar_ema_scores))
		m.kv_bufs.pillar_ema_scores = unsafe { nil }
		m.kv_bufs.pillar_topk_pages = unsafe { nil }
		m.kv_bufs.pillar_cap_pages = 0
	}
	ptr := cuda.malloc_device(need) or {
		eprintln('[qwen4_arenas] WARN: pillar malloc_device(${need}) failed: ${err}')
		return false
	}
	m.graph_runner.invalidate_captured()
	cuda.memset_async(ptr, 0, need, m.streams.compute)
	m.kv_bufs.pillar_ema_scores = unsafe { &f32(ptr) }
	m.kv_bufs.pillar_topk_pages = unsafe { &i32(u64(ptr) + sc_bytes) }
	m.kv_bufs.pillar_cap_pages = alloc_pages
	return true
}

pub fn (mut m Qwen4Arenas) init_green_context_pair(decode_sms int, prefill_sms int) bool {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || decode_sms <= 0 || prefill_sms <= 0 {
		return false
	}
	if m.pinned.green_ctx_active {
		return true
	}
	mut d_stream := voidptr(unsafe { nil })
	mut p_stream := voidptr(unsafe { nil })
	mut active := i32(0)
	rc := cuda.green_ctx_create_pair(decode_sms, prefill_sms, &d_stream, &p_stream, &active)
	if rc == 0 && active != 0 && d_stream != unsafe { nil } && p_stream != unsafe { nil } {
		m.pinned.green_decode_stream = d_stream
		m.pinned.green_prefill_stream = p_stream
		m.pinned.green_ctx_active = true
		return true
	}
	return false
}

pub fn (mut m Qwen4Arenas) ensure_srh_scores_buffer(num_q_heads int) bool {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || num_q_heads <= 0 {
		return false
	}
	if m.kv_bufs.srh_head_scores != unsafe { nil } && m.kv_bufs.srh_cap >= num_q_heads {
		return true
	}
	need := align_up_256(u64(num_q_heads) * 4)
	ptr := cuda.malloc_device(need) or {
		eprintln('[qwen4_arenas] WARN: srh_scores malloc_device(${need}) failed: ${err}')
		return false
	}
	cuda.memset_async(ptr, 0, need, m.streams.compute)
	if m.kv_bufs.srh_head_scores != unsafe { nil } {
		cuda.stream_synchronize(m.streams.compute)
		m.graph_runner.invalidate_captured()
		cuda.free_device(voidptr(m.kv_bufs.srh_head_scores))
	}
	m.graph_runner.invalidate_captured()
	m.kv_bufs.srh_head_scores = unsafe { &f32(ptr) }
	m.kv_bufs.srh_cap = num_q_heads
	return true
}

fn (mut m Qwen4Arenas) ensure_spec_bucket_buffers() bool {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() {
		return false
	}
	if m.ptrs.d_spec_bucket != unsafe { nil } && m.ptrs.d_spec_conf != unsafe { nil } {
		return true
	}
	need := u64(512)
	ptr := cuda.malloc_device(need) or {
		eprintln('[qwen4_arenas] WARN: spec_bucket malloc_device(${need}) failed: ${err}')
		return false
	}
	cuda.memset_async(ptr, 0, need, m.streams.compute)
	m.ptrs.d_spec_bucket = unsafe { &i32(ptr) }
	m.ptrs.d_spec_conf = unsafe { &f32(u64(ptr) + 256) }
	return true
}

pub fn (mut m Qwen4Arenas) ensure_screen_batch_buffers(rows int, top_k int) bool {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || rows <= 0 || top_k <= 0 {
		return false
	}
	if m.ptrs.d_screen_ids != unsafe { nil } && m.ptrs.screen_cap_rows >= rows {
		return true
	}
	ids_b := align_up_256(u64(rows) * u64(top_k) * 4)
	log_b := align_up_256(u64(rows) * u64(top_k) * 4)
	need := ids_b + log_b
	free_b, _ := cuda.mem_info_bytes() or {
		eprintln('[qwen4_arenas] WARN: screen_batch mem_info_bytes failed: ${err}')
		return false
	}
	if free_b <= need + m.optional_vram_floor_bytes() {
		return false
	}
	if m.ptrs.d_screen_ids != unsafe { nil } {
		cuda.stream_synchronize(m.streams.compute)
		m.graph_runner.invalidate_captured()
		cuda.free_device(voidptr(m.ptrs.d_screen_ids))
		m.ptrs.d_screen_ids = unsafe { nil }
		m.ptrs.d_screen_logits = unsafe { nil }
		m.ptrs.screen_cap_rows = 0
	}
	ptr := cuda.malloc_device(need) or {
		eprintln('[qwen4_arenas] WARN: screen_batch malloc_device(${need}) failed: ${err}')
		return false
	}
	m.ptrs.d_screen_ids = unsafe { &i32(ptr) }
	m.ptrs.d_screen_logits = unsafe { &f32(u64(ptr) + ids_b) }
	m.ptrs.screen_cap_rows = rows
	return true
}

fn (mut m Qwen4Arenas) ensure_gdn_unwrite_buffers(nh_v int, dk int, dv int, rank int) bool {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || nh_v <= 0 || dk <= 0 || dv <= 0 || rank <= 0 {
		return false
	}
	u_b := align_up_256(u64(nh_v) * u64(dk) * u64(rank) * 4)
	v_b := align_up_256(u64(nh_v) * u64(dv) * u64(rank) * 4)
	need := u_b + v_b
	if m.ptrs.d_gdn_unwrite_u != unsafe { nil } && m.ptrs.gdn_unwrite_cap >= need {
		return true
	}
	free_b, _ := cuda.mem_info_bytes() or {
		eprintln('[qwen4_arenas] WARN: gdn_unwrite mem_info_bytes failed: ${err}')
		return false
	}
	if free_b <= need + m.optional_vram_floor_bytes() {
		return false
	}
	if m.ptrs.d_gdn_unwrite_u != unsafe { nil } {
		cuda.stream_synchronize(m.streams.compute)
		m.graph_runner.invalidate_captured()
		cuda.free_device(m.ptrs.d_gdn_unwrite_u)
		m.ptrs.d_gdn_unwrite_u = unsafe { nil }
		m.ptrs.d_gdn_unwrite_v = unsafe { nil }
		m.ptrs.gdn_unwrite_cap = 0
	}
	ptr := cuda.malloc_device(need) or {
		eprintln('[qwen4_arenas] WARN: gdn_unwrite malloc_device(${need}) failed: ${err}')
		return false
	}
	cuda.memset_async(ptr, 0, need, m.streams.compute)
	m.ptrs.d_gdn_unwrite_u = ptr
	m.ptrs.d_gdn_unwrite_v = unsafe { voidptr(u64(ptr) + u_b) }
	m.ptrs.gdn_unwrite_cap = need
	return true
}

fn (mut m Qwen4Arenas) ensure_gdn_bf16_buffer(bytes u64) bool {
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() || bytes == 0 {
		return false
	}
	if m.ptrs.d_gdn_bf16_state != unsafe { nil } && m.ptrs.gdn_bf16_cap >= bytes {
		return true
	}
	free_b, _ := cuda.mem_info_bytes() or {
		eprintln('[qwen4_arenas] WARN: gdn_bf16 mem_info_bytes failed: ${err}')
		return false
	}
	if free_b <= bytes + m.optional_vram_floor_bytes() {
		return false
	}
	if m.ptrs.d_gdn_bf16_state != unsafe { nil } {
		cuda.stream_synchronize(m.streams.compute)
		m.graph_runner.invalidate_captured()
		cuda.free_device(m.ptrs.d_gdn_bf16_state)
		m.ptrs.d_gdn_bf16_state = unsafe { nil }
		m.ptrs.gdn_bf16_cap = 0
	}
	ptr := cuda.malloc_device(bytes) or {
		eprintln('[qwen4_arenas] WARN: gdn_bf16 malloc_device(${bytes}) failed: ${err}')
		return false
	}
	m.ptrs.d_gdn_bf16_state = ptr
	m.ptrs.gdn_bf16_cap = bytes
	return true
}

pub const sr_max_anchors = 512

fn sr_checked_mul_u64(a u64, b u64) !u64 {
	if a != 0 && b > u64(0xffffffffffffffff) / a {
		return error('suffix_replay: u64 multiplication overflow (${a} * ${b})')
	}
	return a * b
}

fn sr_slot_strides(cap_anchors int, kh int, vh int, dk int, dv int) !(u64, u64, u64) {
	if cap_anchors <= 0 || kh <= 0 || vh <= 0 || dk <= 0 || dv <= 0 {
		return error('suffix_replay: invalid dimensions cap=${cap_anchors} kh=${kh} vh=${vh} dk=${dk} dv=${dv}')
	}
	k_elems := sr_checked_mul_u64(sr_checked_mul_u64(u64(cap_anchors), u64(kh))!, u64(dk))!
	v_elems := sr_checked_mul_u64(sr_checked_mul_u64(u64(cap_anchors), u64(vh))!, u64(dv))!
	ab_elems := sr_checked_mul_u64(u64(cap_anchors), u64(vh))!
	k_raw := sr_checked_mul_u64(k_elems, 2)!
	v_raw := sr_checked_mul_u64(v_elems, 2)!
	ab_raw := sr_checked_mul_u64(ab_elems, 4)!
	if k_raw > u64(0xffffffffffffff00) || v_raw > u64(0xffffffffffffff00)
		|| ab_raw > u64(0xffffffffffffff00) {
		return error('suffix_replay: stride alignment overflow')
	}
	return align_up_256(k_raw), align_up_256(v_raw), align_up_256(ab_raw)
}

fn (mut m Qwen4Arenas) free_suffix_replay_buffers() {
	m.graph_runner.invalidate_captured()
	if m.gdn_bufs.d_sr_k != unsafe { nil } {
		cuda.free_device(m.gdn_bufs.d_sr_k)
		m.gdn_bufs.d_sr_k = unsafe { nil }
	}
	if m.gdn_bufs.d_sr_v != unsafe { nil } {
		cuda.free_device(m.gdn_bufs.d_sr_v)
		m.gdn_bufs.d_sr_v = unsafe { nil }
	}
	if m.gdn_bufs.d_sr_alpha != unsafe { nil } {
		cuda.free_device(m.gdn_bufs.d_sr_alpha)
		m.gdn_bufs.d_sr_alpha = unsafe { nil }
	}
	if m.gdn_bufs.d_sr_beta != unsafe { nil } {
		cuda.free_device(m.gdn_bufs.d_sr_beta)
		m.gdn_bufs.d_sr_beta = unsafe { nil }
	}
	m.gdn_bufs.sr_cap_anchors = 0
	m.gdn_bufs.sr_layers = 0
	m.gdn_bufs.sr_slots = 0
	m.gdn_bufs.sr_kh = 0
	m.gdn_bufs.sr_vh = 0
	m.gdn_bufs.sr_dk = 0
	m.gdn_bufs.sr_dv = 0
	m.gdn_bufs.sr_slot_anchors = []int{}
	m.gdn_bufs.sr_layer_anchors = []int{}
}

fn (mut m Qwen4Arenas) ensure_suffix_replay_buffers(req_anchors int) ! {
	if !m.cfg.suffix_replay_enabled || m.cfg.kv_codec != 'gdn_suffix_replay' {
		return error('ensure_suffix_replay_buffers: suffix replay codec not enabled')
	}
	if !m.cfg.gdn_state_f16 {
		return error('ensure_suffix_replay_buffers: gdn_suffix_replay requires gdn_state_f16=true')
	}
	if m.device_arena.dry_run || !cuda.is_cuda_enabled() {
		return error('ensure_suffix_replay_buffers: CUDA runtime required')
	}
	if req_anchors <= 0 || req_anchors > sr_max_anchors {
		return error('ensure_suffix_replay_buffers: req_anchors=${req_anchors} out of range 1..${sr_max_anchors}')
	}
	n_gdn := m.manifest.cfg.gdn_layer_count()
	slots := if m.cfg.max_batch_size > 0 { m.cfg.max_batch_size } else { 1 }
	kh := if m.manifest.cfg.linear_num_key_heads > 0 {
		m.manifest.cfg.linear_num_key_heads
	} else {
		16
	}
	vh := if m.manifest.cfg.linear_num_value_heads > 0 {
		m.manifest.cfg.linear_num_value_heads
	} else {
		48
	}
	dk := if m.manifest.cfg.linear_key_head_dim > 0 {
		m.manifest.cfg.linear_key_head_dim
	} else {
		128
	}
	dv := if m.manifest.cfg.linear_value_head_dim > 0 {
		m.manifest.cfg.linear_value_head_dim
	} else {
		128
	}
	if n_gdn <= 0 || slots <= 0 || kh <= 0 || vh <= 0 || (vh % kh) != 0 || dk <= 0 || dk > 128
		|| dv <= 0 || dv > 128 {
		return error('ensure_suffix_replay_buffers: invalid GDN shape layers=${n_gdn} slots=${slots} kh=${kh} vh=${vh} dk=${dk} dv=${dv}')
	}
	total_ls := sr_checked_mul_u64(u64(n_gdn), u64(slots))!
	if total_ls > u64(max_int) {
		return error('ensure_suffix_replay_buffers: layer*slot count overflow (${total_ls})')
	}
	all_present := m.gdn_bufs.d_sr_k != unsafe { nil } && m.gdn_bufs.d_sr_v != unsafe { nil }
		&& m.gdn_bufs.d_sr_alpha != unsafe { nil } && m.gdn_bufs.d_sr_beta != unsafe { nil }
	same_shape := all_present && m.gdn_bufs.sr_layers == n_gdn && m.gdn_bufs.sr_slots == slots
		&& m.gdn_bufs.sr_kh == kh && m.gdn_bufs.sr_vh == vh && m.gdn_bufs.sr_dk == dk
		&& m.gdn_bufs.sr_dv == dv
	if same_shape && m.gdn_bufs.sr_cap_anchors >= req_anchors
		&& m.gdn_bufs.sr_slot_anchors.len == slots
		&& m.gdn_bufs.sr_layer_anchors.len == int(total_ls) {
		return
	}
	mut cap_anchors := if req_anchors <= 16 { 16 } else { ((req_anchors + 15) / 16) * 16 }
	if cap_anchors > sr_max_anchors {
		cap_anchors = sr_max_anchors
	}
	if same_shape && m.gdn_bufs.sr_cap_anchors > cap_anchors {
		cap_anchors = m.gdn_bufs.sr_cap_anchors
	}
	k_ls, v_ls, ab_ls := sr_slot_strides(cap_anchors, kh, vh, dk, dv)!
	k_tot := sr_checked_mul_u64(total_ls, k_ls)!
	v_tot := sr_checked_mul_u64(total_ls, v_ls)!
	ab_tot := sr_checked_mul_u64(total_ls, ab_ls)!
	if k_tot > u64(0xffffffffffffffff) - v_tot
		|| k_tot + v_tot > u64(0xffffffffffffffff) - ab_tot
		|| k_tot + v_tot + ab_tot > u64(0xffffffffffffffff) - ab_tot {
		return error('ensure_suffix_replay_buffers: total allocation byte overflow')
	}
	need_all := k_tot + v_tot + ab_tot + ab_tot
	free_b, _ := cuda.mem_info_bytes() or {
		return error('ensure_suffix_replay_buffers: mem_info_bytes failed: ${err}')
	}
	floor_b := m.optional_vram_floor_bytes()
	if need_all > u64(0xffffffffffffffff) - floor_b || free_b <= need_all + floor_b {
		return error('ensure_suffix_replay_buffers: insufficient VRAM (free=${free_b}, need=${need_all}, floor=${floor_b})')
	}
	m.graph_runner.invalidate_captured()
	nk := cuda.malloc_device(k_tot)!
	nv := cuda.malloc_device(v_tot) or {
		cuda.free_device(nk)
		return err
	}
	na := cuda.malloc_device(ab_tot) or {
		cuda.free_device(nk)
		cuda.free_device(nv)
		return err
	}
	nb := cuda.malloc_device(ab_tot) or {
		cuda.free_device(nk)
		cuda.free_device(nv)
		cuda.free_device(na)
		return err
	}
	rollback_new := fn [nk, nv, na, nb] () {
		cuda.free_device(nk)
		cuda.free_device(nv)
		cuda.free_device(na)
		cuda.free_device(nb)
	}
	if cuda.memset_async(nk, 0, k_tot, m.streams.compute) != 0
		|| cuda.memset_async(nv, 0, v_tot, m.streams.compute) != 0
		|| cuda.memset_async(na, 0, ab_tot, m.streams.compute) != 0
		|| cuda.memset_async(nb, 0, ab_tot, m.streams.compute) != 0 {
		rollback_new()
		return error('ensure_suffix_replay_buffers: memset_async failed')
	}
	had_any := m.gdn_bufs.d_sr_k != unsafe { nil } || m.gdn_bufs.d_sr_v != unsafe { nil }
		|| m.gdn_bufs.d_sr_alpha != unsafe { nil } || m.gdn_bufs.d_sr_beta != unsafe { nil }
	if had_any {
		rc_pre := cuda.stream_synchronize(m.streams.compute)
		if rc_pre != 0 {
			rollback_new()
			return error('ensure_suffix_replay_buffers: pre-realloc sync failed: rc=${rc_pre}')
		}
		m.graph_runner.invalidate_captured()
	}
	if same_shape && m.gdn_bufs.sr_cap_anchors > 0
		&& m.gdn_bufs.sr_layer_anchors.len == int(total_ls) {
		old_k_ls, old_v_ls, old_ab_ls := sr_slot_strides(m.gdn_bufs.sr_cap_anchors, kh, vh, dk, dv) or {
			rollback_new()
			return err
		}
		for ls_i := 0; ls_i < int(total_ls); ls_i++ {
			cur_n := m.gdn_bufs.sr_layer_anchors[ls_i]
			if cur_n <= 0 || cur_n > m.gdn_bufs.sr_cap_anchors {
				continue
			}
			idx := u64(ls_i)
			ck := u64(cur_n) * u64(kh) * u64(dk) * 2
			cv := u64(cur_n) * u64(vh) * u64(dv) * 2
			cab := u64(cur_n) * u64(vh) * 4
			if cuda.memcpy_async(unsafe { voidptr(u64(nk) + idx * k_ls) }, unsafe { voidptr(u64(m.gdn_bufs.d_sr_k) + idx * old_k_ls) }, ck, cuda.cuda_memcpy_device_to_device, m.streams.compute) != 0
				|| cuda.memcpy_async(unsafe { voidptr(u64(nv) + idx * v_ls) }, unsafe { voidptr(u64(m.gdn_bufs.d_sr_v) + idx * old_v_ls) }, cv, cuda.cuda_memcpy_device_to_device, m.streams.compute) != 0
				|| cuda.memcpy_async(unsafe { voidptr(u64(na) + idx * ab_ls) }, unsafe { voidptr(u64(m.gdn_bufs.d_sr_alpha) + idx * old_ab_ls) }, cab, cuda.cuda_memcpy_device_to_device, m.streams.compute) != 0
				|| cuda.memcpy_async(unsafe { voidptr(u64(nb) + idx * ab_ls) }, unsafe { voidptr(u64(m.gdn_bufs.d_sr_beta) + idx * old_ab_ls) }, cab, cuda.cuda_memcpy_device_to_device, m.streams.compute) != 0 {
				rollback_new()
				return error('ensure_suffix_replay_buffers: grow copy failed at ls=${ls_i}')
			}
		}
		rc_cp := cuda.stream_synchronize(m.streams.compute)
		if rc_cp != 0 {
			rollback_new()
			return error('ensure_suffix_replay_buffers: grow copy sync failed: rc=${rc_cp}')
		}
	}
	prev_slot_anchors := if same_shape && m.gdn_bufs.sr_slot_anchors.len == slots {
		m.gdn_bufs.sr_slot_anchors.clone()
	} else {
		[]int{len: slots, init: 0}
	}
	prev_layer_anchors := if same_shape && m.gdn_bufs.sr_layer_anchors.len == int(total_ls) {
		m.gdn_bufs.sr_layer_anchors.clone()
	} else {
		[]int{len: int(total_ls), init: 0}
	}
	if had_any {
		m.free_suffix_replay_buffers()
	}
	m.gdn_bufs.d_sr_k = nk
	m.gdn_bufs.d_sr_v = nv
	m.gdn_bufs.d_sr_alpha = na
	m.gdn_bufs.d_sr_beta = nb
	m.gdn_bufs.sr_cap_anchors = cap_anchors
	m.gdn_bufs.sr_layers = n_gdn
	m.gdn_bufs.sr_slots = slots
	m.gdn_bufs.sr_kh = kh
	m.gdn_bufs.sr_vh = vh
	m.gdn_bufs.sr_dk = dk
	m.gdn_bufs.sr_dv = dv
	m.gdn_bufs.sr_slot_anchors = prev_slot_anchors
	m.gdn_bufs.sr_layer_anchors = prev_layer_anchors
}
