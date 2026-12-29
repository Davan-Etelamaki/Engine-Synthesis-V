module runtime

import cuda

// host_kv_page_stage_prepare ensures a model-owned device staging buffer large
// enough for one exported KV page (including the optional fp16 sink tail) and
// returns it with the stream the H2D restore must synchronize. The scheduler's
// host-tier restore path performs PageTable.restore_page_from_host_h2d into this
// real device destination, then calls host_kv_page_stage_finish to scatter the
// staged page into the per-layer KV planes with device-to-device copies.
pub fn (mut s HostKvStager) host_kv_page_stage_prepare() !(voidptr, cuda.Stream) {
	mut m := s.arenas
	if m.active_arch.family == .nemochonk {
		return error('host_kv_page_stage_prepare: nemochonk DSA pages use the slice import path')
	}
	n_kv_layers, _, _, _, _, _, total_bytes := m.kv_page_byte_layout()
	if n_kv_layers <= 0 || total_bytes == 0 {
		return error('host_kv_page_stage_prepare: invalid KV layout (layers=${n_kv_layers}, total_bytes=${total_bytes})')
	}
	if m.kv_bufs.k_nvfp4 == unsafe { nil } || m.kv_bufs.k_scales_e4m3 == unsafe { nil }
		|| m.kv_bufs.k_mean_fp16 == unsafe { nil } || m.kv_bufs.v_nvfp4 == unsafe { nil }
		|| m.kv_bufs.v_scales_e4m3 == unsafe { nil } {
		return error('host_kv_page_stage_prepare: KV device buffers not initialized')
	}
	ps := if m.cfg.page_size > 0 { m.cfg.page_size } else { 256 }
	kv_h := if m.manifest.cfg.num_key_value_heads > 0 {
		m.manifest.cfg.num_key_value_heads
	} else {
		1
	}
	hd := if m.manifest.cfg.head_dim > 0 { m.manifest.cfg.head_dim } else { 128 }
	fp16_total := u64(n_kv_layers) * u64(2) * u64(ps) * u64(kv_h) * u64(hd) * u64(2)
	need := total_bytes + fp16_total
	if m.ptrs.kv_host_stage_dev == unsafe { nil } || m.ptrs.kv_host_stage_cap < need {
		dev := cuda.malloc_device(need) or {
			return error('host_kv_page_stage_prepare: device staging alloc failed: ${err}')
		}
		if m.ptrs.kv_host_stage_dev != unsafe { nil } {
			// Rule 21: captured graphs may reference the staging device pointer;
			// invalidate them and drain the compute stream before freeing the old buffer.
			m.graph_runner.invalidate_captured()
			m.mtp_head.step_graph_captured = false
			if cuda.is_cuda_enabled() {
				rc_sync := cuda.stream_synchronize(m.streams.compute)
				if rc_sync != 0 {
					cuda.free_device(dev)
					return error('host_kv_page_stage_prepare: stream_synchronize before staging retire failed: rc=${rc_sync}')
				}
			}
			cuda.free_device(m.ptrs.kv_host_stage_dev)
		}
		m.ptrs.kv_host_stage_dev = dev
		m.ptrs.kv_host_stage_cap = need
	}
	return m.ptrs.kv_host_stage_dev, m.streams.compute
}

// host_kv_page_stage_finish scatters a staged H2D KV page from kv_host_stage_dev
// into the model's per-layer KV planes. nbytes is the host page payload size
// copied by restore_page_from_host_h2d; only the base KV layout is imported and
// the fp16 sink table is reset exactly like import_kv_page_bytes.
pub fn (mut s HostKvStager) host_kv_page_stage_finish(pid int, nbytes u64) ! {
	mut m := s.arenas
	if m.active_arch.family == .nemochonk {
		return error('host_kv_page_stage_finish: nemochonk DSA pages use the slice import path')
	}
	if pid < 0 || m.ptrs.kv_host_stage_dev == unsafe { nil } {
		return error('host_kv_page_stage_finish: invalid page id or nil staging buffer (pid=${pid})')
	}
	n_kv_layers, k_b, ks_b, km_b, v_b, vs_b, total_bytes := m.kv_page_byte_layout()
	if n_kv_layers <= 0 || total_bytes == 0 || nbytes < total_bytes {
		return error('host_kv_page_stage_finish: byte length mismatch (nbytes=${nbytes}, want>=${total_bytes})')
	}
	next_p := u64(pid + 1)
	if next_p * k_b > m.kv_bufs.layer_k_stride || next_p * ks_b > m.kv_bufs.layer_ks_stride
		|| next_p * km_b > m.kv_bufs.layer_km_stride || next_p * v_b > m.kv_bufs.layer_v_stride
		|| next_p * vs_b > m.kv_bufs.layer_vs_stride {
		return error('host_kv_page_stage_finish: page ${pid} exceeds KV layer stride bounds')
	}
	up := u64(pid)
	mut off := u64(0)
	for li in 0 .. n_kv_layers {
		uli := u64(li)
		stage_base := unsafe { voidptr(u64(m.ptrs.kv_host_stage_dev) + off) }
		rc_k := cuda.memcpy_async(unsafe { voidptr(u64(m.kv_bufs.k_nvfp4) + uli * m.kv_bufs.layer_k_stride + up * k_b) }, stage_base, k_b, cuda.cuda_memcpy_device_to_device, m.streams.compute)
		if rc_k != 0 {
			return error('host_kv_page_stage_finish: k_nvfp4 D2D failed at layer ${li}: rc=${rc_k}')
		}
		off += k_b
		rc_ks := cuda.memcpy_async(unsafe { voidptr(u64(m.kv_bufs.k_scales_e4m3) + uli * m.kv_bufs.layer_ks_stride + up * ks_b) }, unsafe { voidptr(u64(m.ptrs.kv_host_stage_dev) + off) }, ks_b, cuda.cuda_memcpy_device_to_device, m.streams.compute)
		if rc_ks != 0 {
			return error('host_kv_page_stage_finish: k_scales_e4m3 D2D failed at layer ${li}: rc=${rc_ks}')
		}
		off += ks_b
		rc_km := cuda.memcpy_async(unsafe { voidptr(u64(m.kv_bufs.k_mean_fp16) + uli * m.kv_bufs.layer_km_stride + up * km_b) }, unsafe { voidptr(u64(m.ptrs.kv_host_stage_dev) + off) }, km_b, cuda.cuda_memcpy_device_to_device, m.streams.compute)
		if rc_km != 0 {
			return error('host_kv_page_stage_finish: k_mean_fp16 D2D failed at layer ${li}: rc=${rc_km}')
		}
		off += km_b
		rc_v := cuda.memcpy_async(unsafe { voidptr(u64(m.kv_bufs.v_nvfp4) + uli * m.kv_bufs.layer_v_stride + up * v_b) }, unsafe { voidptr(u64(m.ptrs.kv_host_stage_dev) + off) }, v_b, cuda.cuda_memcpy_device_to_device, m.streams.compute)
		if rc_v != 0 {
			return error('host_kv_page_stage_finish: v_nvfp4 D2D failed at layer ${li}: rc=${rc_v}')
		}
		off += v_b
		rc_vs := cuda.memcpy_async(unsafe { voidptr(u64(m.kv_bufs.v_scales_e4m3) + uli * m.kv_bufs.layer_vs_stride + up * vs_b) }, unsafe { voidptr(u64(m.ptrs.kv_host_stage_dev) + off) }, vs_b, cuda.cuda_memcpy_device_to_device, m.streams.compute)
		if rc_vs != 0 {
			return error('host_kv_page_stage_finish: v_scales_e4m3 D2D failed at layer ${li}: rc=${rc_vs}')
		}
		off += vs_b
	}
	if m.kv_bufs.page_fp16_slot != unsafe { nil } {
		rc_ms := cuda.memset_async(unsafe { voidptr(u64(m.kv_bufs.page_fp16_slot) + up * 4) }, 0xff, 4, m.streams.compute)
		if rc_ms != 0 {
			return error('host_kv_page_stage_finish: page_fp16_slot memset failed: rc=${rc_ms}')
		}
	}
	rc_sync := cuda.stream_synchronize(m.streams.compute)
	if rc_sync != 0 {
		return error('host_kv_page_stage_finish: stream_synchronize failed: rc=${rc_sync}')
	}
}
