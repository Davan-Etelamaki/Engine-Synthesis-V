module model

import cuda
import draft
import math
import multimodal

pub fn (m &Qwen4ExpModel) has_vision_encoder() bool {
	return m.vision_enc != unsafe { nil } && m.vision_idx.has_vision()
}

pub fn (m &Qwen4ExpModel) gdn_fp8s_active() bool {
	return m.cfg.gdn_state_fp8s_mode > 0
}

pub fn (m &Qwen4ExpModel) gdn_fp32_mask() u64 {
	return m.cfg.gdn_state_fp32_mask
}

pub fn (m &Qwen4ExpModel) dflash_ready() bool {
	return m.dflash.active && m.dflash.gpu_ready
}

// prime_dflash_slot_from_prefix validates that context KV is already populated
// for entry.slot_id and primes the slot's DFlash mid-vocab band tracker from the
// trailing sliding-window slice of host-staged little-endian u32 prompt tokens.
pub fn (mut m Qwen4ExpModel) prime_dflash_slot_from_prefix(entry draft.DFlashPrimeEntry) ! {
	if !m.dflash_ready() {
		return error('prime_dflash_slot_from_prefix: dflash drafter not ready')
	}
	if entry.slot_id < 0 {
		return error('prime_dflash_slot_from_prefix: invalid slot_id=${entry.slot_id}')
	}
	if entry.prompt_len <= 0 {
		return error('prime_dflash_slot_from_prefix: empty prompt_len=${entry.prompt_len}')
	}
	expected_bytes := u64(entry.prompt_len) * 4
	if u64(entry.host_data.len) != expected_bytes {
		return error('prime_dflash_slot_from_prefix: host_data len=${entry.host_data.len} != expected=${expected_bytes}')
	}
	if entry.slot_id >= m.dflash.slot_valid_len.len || m.dflash.slot_valid_len[entry.slot_id] <= 0 {
		return error('prime_dflash_slot_from_prefix: slot=${entry.slot_id} has no primed context KV')
	}
	if entry.slot_id < m.dflash.slot_mid_vocab_hits.len {
		m.dflash.slot_mid_vocab_hits[entry.slot_id] = 0
	}
	cap := if m.dflash.ring_cap > 0 {
		m.dflash.ring_cap
	} else if m.dflash.cfg.sliding_window > 0 {
		m.dflash.cfg.sliding_window
	} else {
		2048
	}
	start_tok := if entry.prompt_len > cap { entry.prompt_len - cap } else { 0 }
	for ti in start_tok .. entry.prompt_len {
		off := ti * 4
		tok := u32(entry.host_data[off]) | (u32(entry.host_data[off + 1]) << 8) | (u32(entry.host_data[off + 2]) << 16) | (u32(entry.host_data[off + 3]) << 24)
		m.dflash.note_mid_vocab(entry.slot_id, tok)
	}
}

pub fn (mut m Qwen4ExpModel) encode_image_url(url string) !multimodal.EncodedImageTokens {
	if m.vision_enc == unsafe { nil } {
		return error('vision encoder is not initialized for this model')
	}
	imgs := m.encode_images_urls([url])!
	if imgs.len == 0 {
		return error('encode_image_url: vision encoder returned no result')
	}
	return imgs[0]
}

pub fn (mut m Qwen4ExpModel) encode_images_urls(urls []string) ![]multimodal.EncodedImageTokens {
	if m.vision_enc == unsafe { nil } {
		return error('vision encoder is not initialized for this model')
	}
	return m.vision_enc.encode_images_gpu(urls)
}

pub fn (mut m Qwen4ExpModel) encode_video_frames_gpu(frame_urls []string, fps f32) !multimodal.EncodedVideoTokens {
	if m.vision_enc == unsafe { nil } {
		return error('vision encoder is not initialized for this model')
	}
	return m.vision_enc.encode_video_frames_gpu(frame_urls, fps)
}

pub fn (mut m Qwen4ExpModel) screen_lm_head_topk_batch(x_f16 voidptr, rows int, top_k int, out_ids &i32, out_logits &f32) ! {
	if rows <= 0 || top_k <= 0 || x_f16 == unsafe { nil } || out_ids == unsafe { nil }
		|| out_logits == unsafe { nil } {
		return error('screen_lm_head_topk_batch: invalid arguments')
	}
	if m.act.lm_head_w == unsafe { nil } {
		return error('screen_lm_head_topk_batch: lm_head_w not initialized')
	}
	dims := m.model_dims()
	rc := cuda.lm_head_screen_topk_batch_f16(out_ids, out_logits, x_f16, m.act.lm_head_w, rows,
		dims.vocab_size, dims.hidden_dim, top_k, m.streams.compute)
	if rc != 0 {
		return error('lm_head_screen_topk_batch_f16 failed: rc=${rc}')
	}
}

pub fn (m &Qwen4ExpModel) vision_token_ids() (u32, u32, u32) {
	if m.vision_enc != unsafe { nil } {
		vc := m.vision_enc.vcfg
		return u32(vc.vision_start_token_id), u32(vc.image_token_id), u32(vc.vision_end_token_id)
	}
	return u32(248053), u32(248056), u32(248054)
}

pub fn (m &Qwen4ExpModel) vision_spatial_merge_size() int {
	if m.vision_enc != unsafe { nil } && m.vision_enc.vcfg.spatial_merge_size > 0 {
		return m.vision_enc.vcfg.spatial_merge_size
	}
	return 2
}

pub fn (m &Qwen4ExpModel) vision_pixtral_break_config() (bool, u32) {
	if m.vision_enc != unsafe { nil } {
		vc := m.vision_enc.vcfg
		return vc.is_pixtral, u32(vc.image_break_token_id)
	}
	return false, u32(0)
}

pub fn (m &Qwen4ExpModel) kv_page_byte_layout() (int, u64, u64, u64, u64, u64, u64) {
	n_kv_layers := m.kv_bufs.kv_num_layers
	ps := if m.cfg.page_size > 0 { m.cfg.page_size } else { 256 }
	kv_h := if m.manifest.cfg.num_key_value_heads > 0 {
		m.manifest.cfg.num_key_value_heads
	} else {
		1
	}
	hd := if m.manifest.cfg.head_dim > 0 { m.manifest.cfg.head_dim } else { 128 }
	k_b := u64(ps) * u64(kv_h) * u64(hd / 2)
	ks_b := u64(ps) * u64(kv_h) * u64(hd / 16)
	km_b := u64(kv_h) * u64(hd) * 2
	v_b := k_b
	vs_b := ks_b
	total_bytes := if n_kv_layers > 0 {
		u64(n_kv_layers) * (k_b + ks_b + km_b + v_b + vs_b)
	} else {
		u64(0)
	}
	return n_kv_layers, k_b, ks_b, km_b, v_b, vs_b, total_bytes
}

pub fn (mut m Qwen4ExpModel) export_kv_page_bytes(pid int) ![]u8 {
	if m.active_arch.family == .nemochonk {
		return m.export_nc_kv_page_bytes(pid)!
	}
	n_kv_layers, k_b, ks_b, km_b, v_b, vs_b, total_bytes := m.kv_page_byte_layout()
	if pid < 0 {
		return error('export_kv_page_bytes: invalid page id ${pid}')
	}
	if m.kv_bufs.k_nvfp4 == unsafe { nil } || m.kv_bufs.k_scales_e4m3 == unsafe { nil }
		|| m.kv_bufs.k_mean_fp16 == unsafe { nil } || m.kv_bufs.v_nvfp4 == unsafe { nil }
		|| m.kv_bufs.v_scales_e4m3 == unsafe { nil } {
		return error('export_kv_page_bytes: KV device buffers not initialized')
	}
	if n_kv_layers <= 0 || total_bytes == 0 {
		return error('export_kv_page_bytes: invalid KV layout (layers=${n_kv_layers}, total_bytes=${total_bytes})')
	}
	next_p := u64(pid + 1)
	if next_p * k_b > m.kv_bufs.layer_k_stride || next_p * ks_b > m.kv_bufs.layer_ks_stride
		|| next_p * km_b > m.kv_bufs.layer_km_stride || next_p * v_b > m.kv_bufs.layer_v_stride
		|| next_p * vs_b > m.kv_bufs.layer_vs_stride {
		return error('export_kv_page_bytes: page ${pid} exceeds KV layer stride bounds')
	}
	rc_sync := cuda.stream_synchronize(m.streams.compute)
	if rc_sync != 0 {
		return error('export_kv_page_bytes: stream_synchronize failed: rc=${rc_sync}')
	}
	ps := if m.cfg.page_size > 0 { m.cfg.page_size } else { 256 }
	kv_h := if m.manifest.cfg.num_key_value_heads > 0 {
		m.manifest.cfg.num_key_value_heads
	} else {
		1
	}
	hd := if m.manifest.cfg.head_dim > 0 { m.manifest.cfg.head_dim } else { 128 }
	fp16_layer_bytes := u64(2) * u64(ps) * u64(kv_h) * u64(hd) * u64(2)
	fp16_total_bytes := u64(n_kv_layers) * fp16_layer_bytes
	mut fp16_slot := i32(-1)
	if m.kv_bufs.page_fp16_slot != unsafe { nil } && m.kv_bufs.sealkv_fp16 != unsafe { nil }
		&& m.kv_bufs.layer_sk_stride > 0 {
		rc_sl := m.streams.dma_d2h_sync(voidptr(&fp16_slot), unsafe { voidptr(u64(m.kv_bufs.page_fp16_slot) + u64(pid) * 4) }, u64(4))
		if rc_sl != 0 {
			return error('export_kv_page_bytes: page_fp16_slot D2H failed for page ${pid}: rc=${rc_sl}')
		}
	}
	include_fp16 := fp16_slot >= 0 && m.kv_bufs.sealkv_fp16 != unsafe { nil }
		&& m.kv_bufs.layer_sk_stride > 0
		&& u64(fp16_slot + 1) * fp16_layer_bytes <= m.kv_bufs.layer_sk_stride
	alloc_bytes := if include_fp16 { total_bytes + fp16_total_bytes } else { total_bytes }
	mut buf := []u8{len: int(alloc_bytes)}
	mut off := u64(0)
	up := u64(pid)
	for li in 0 .. n_kv_layers {
		uli := u64(li)
		rc_k := m.streams.dma_d2h_sync(unsafe { voidptr(u64(buf.data) + off) }, unsafe { voidptr(u64(m.kv_bufs.k_nvfp4) + uli * m.kv_bufs.layer_k_stride + up * k_b) }, k_b)
		if rc_k != 0 {
			return error('export_kv_page_bytes: k_nvfp4 D2H failed at layer ${li}: rc=${rc_k}')
		}
		off += k_b

		rc_ks := m.streams.dma_d2h_sync(unsafe { voidptr(u64(buf.data) + off) }, unsafe { voidptr(u64(m.kv_bufs.k_scales_e4m3) + uli * m.kv_bufs.layer_ks_stride + up * ks_b) }, ks_b)
		if rc_ks != 0 {
			return error('export_kv_page_bytes: k_scales_e4m3 D2H failed at layer ${li}: rc=${rc_ks}')
		}
		off += ks_b

		rc_km := m.streams.dma_d2h_sync(unsafe { voidptr(u64(buf.data) + off) }, unsafe { voidptr(u64(m.kv_bufs.k_mean_fp16) + uli * m.kv_bufs.layer_km_stride + up * km_b) }, km_b)
		if rc_km != 0 {
			return error('export_kv_page_bytes: k_mean_fp16 D2H failed at layer ${li}: rc=${rc_km}')
		}
		off += km_b

		rc_v := m.streams.dma_d2h_sync(unsafe { voidptr(u64(buf.data) + off) }, unsafe { voidptr(u64(m.kv_bufs.v_nvfp4) + uli * m.kv_bufs.layer_v_stride + up * v_b) }, v_b)
		if rc_v != 0 {
			return error('export_kv_page_bytes: v_nvfp4 D2H failed at layer ${li}: rc=${rc_v}')
		}
		off += v_b

		rc_vs := m.streams.dma_d2h_sync(unsafe { voidptr(u64(buf.data) + off) }, unsafe { voidptr(u64(m.kv_bufs.v_scales_e4m3) + uli * m.kv_bufs.layer_vs_stride + up * vs_b) }, vs_b)
		if rc_vs != 0 {
			return error('export_kv_page_bytes: v_scales_e4m3 D2H failed at layer ${li}: rc=${rc_vs}')
		}
		off += vs_b
	}
	if include_fp16 {
		uslot := u64(fp16_slot)
		for li in 0 .. n_kv_layers {
			uli := u64(li)
			rc_fp16 := m.streams.dma_d2h_sync(unsafe { voidptr(u64(buf.data) + off) }, unsafe { voidptr(u64(m.kv_bufs.sealkv_fp16) + uli * m.kv_bufs.layer_sk_stride + uslot * fp16_layer_bytes) }, fp16_layer_bytes)
			if rc_fp16 != 0 {
				return error('export_kv_page_bytes: sealkv_fp16 D2H failed at layer ${li}: rc=${rc_fp16}')
			}
			off += fp16_layer_bytes
		}
	}
	return buf
}

pub fn (mut m Qwen4ExpModel) import_kv_page_bytes(pid int, data []u8) ! {
	if m.active_arch.family == .nemochonk {
		m.import_nc_kv_page_bytes(pid, data)!
		return
	}
	n_kv_layers, k_b, ks_b, km_b, v_b, vs_b, total_bytes := m.kv_page_byte_layout()
	if pid < 0 {
		return error('import_kv_page_bytes: invalid page id ${pid}')
	}
	if m.kv_bufs.k_nvfp4 == unsafe { nil } || m.kv_bufs.k_scales_e4m3 == unsafe { nil }
		|| m.kv_bufs.k_mean_fp16 == unsafe { nil } || m.kv_bufs.v_nvfp4 == unsafe { nil }
		|| m.kv_bufs.v_scales_e4m3 == unsafe { nil } {
		return error('import_kv_page_bytes: KV device buffers not initialized')
	}
	if n_kv_layers <= 0 || total_bytes == 0 {
		return error('import_kv_page_bytes: invalid KV layout (layers=${n_kv_layers}, total_bytes=${total_bytes})')
	}
	ps := if m.cfg.page_size > 0 { m.cfg.page_size } else { 256 }
	kv_h := if m.manifest.cfg.num_key_value_heads > 0 {
		m.manifest.cfg.num_key_value_heads
	} else {
		1
	}
	hd := if m.manifest.cfg.head_dim > 0 { m.manifest.cfg.head_dim } else { 128 }
	fp16_total_bytes := u64(n_kv_layers) * u64(2) * u64(ps) * u64(kv_h) * u64(hd) * u64(2)
	if u64(data.len) != total_bytes && u64(data.len) != total_bytes + fp16_total_bytes {
		return error('import_kv_page_bytes: byte length mismatch (got ${data.len}, want ${total_bytes} or ${total_bytes + fp16_total_bytes})')
	}
	next_p := u64(pid + 1)
	if next_p * k_b > m.kv_bufs.layer_k_stride || next_p * ks_b > m.kv_bufs.layer_ks_stride
		|| next_p * km_b > m.kv_bufs.layer_km_stride || next_p * v_b > m.kv_bufs.layer_v_stride
		|| next_p * vs_b > m.kv_bufs.layer_vs_stride {
		return error('import_kv_page_bytes: page ${pid} exceeds KV layer stride bounds')
	}
	mut off := u64(0)
	up := u64(pid)
	for li in 0 .. n_kv_layers {
		uli := u64(li)
		rc_k := m.streams.dma_h2d_sync(unsafe { voidptr(u64(m.kv_bufs.k_nvfp4) + uli * m.kv_bufs.layer_k_stride + up * k_b) }, unsafe { voidptr(u64(data.data) + off) }, k_b)
		if rc_k != 0 {
			return error('import_kv_page_bytes: k_nvfp4 H2D failed at layer ${li}: rc=${rc_k}')
		}
		off += k_b

		rc_ks := m.streams.dma_h2d_sync(unsafe { voidptr(u64(m.kv_bufs.k_scales_e4m3) + uli * m.kv_bufs.layer_ks_stride + up * ks_b) }, unsafe { voidptr(u64(data.data) + off) }, ks_b)
		if rc_ks != 0 {
			return error('import_kv_page_bytes: k_scales_e4m3 H2D failed at layer ${li}: rc=${rc_ks}')
		}
		off += ks_b

		rc_km := m.streams.dma_h2d_sync(unsafe { voidptr(u64(m.kv_bufs.k_mean_fp16) + uli * m.kv_bufs.layer_km_stride + up * km_b) }, unsafe { voidptr(u64(data.data) + off) }, km_b)
		if rc_km != 0 {
			return error('import_kv_page_bytes: k_mean_fp16 H2D failed at layer ${li}: rc=${rc_km}')
		}
		off += km_b

		rc_v := m.streams.dma_h2d_sync(unsafe { voidptr(u64(m.kv_bufs.v_nvfp4) + uli * m.kv_bufs.layer_v_stride + up * v_b) }, unsafe { voidptr(u64(data.data) + off) }, v_b)
		if rc_v != 0 {
			return error('import_kv_page_bytes: v_nvfp4 H2D failed at layer ${li}: rc=${rc_v}')
		}
		off += v_b

		rc_vs := m.streams.dma_h2d_sync(unsafe { voidptr(u64(m.kv_bufs.v_scales_e4m3) + uli * m.kv_bufs.layer_vs_stride + up * vs_b) }, unsafe { voidptr(u64(data.data) + off) }, vs_b)
		if rc_vs != 0 {
			return error('import_kv_page_bytes: v_scales_e4m3 H2D failed at layer ${li}: rc=${rc_vs}')
		}
		off += vs_b
	}
	if m.kv_bufs.page_fp16_slot != unsafe { nil } {
		rc_ms := cuda.memset_async(unsafe { voidptr(u64(m.kv_bufs.page_fp16_slot) + up * 4) }, 0xff, 4, m.streams.compute)
		if rc_ms != 0 {
			return error('import_kv_page_bytes: page_fp16_slot memset failed: rc=${rc_ms}')
		}
		rc_sync := cuda.stream_synchronize(m.streams.compute)
		if rc_sync != 0 {
			return error('import_kv_page_bytes: stream_synchronize failed: rc=${rc_sync}')
		}
	}
}

fn (m &Qwen4ExpModel) yarn_attn_factor() f32 {
	if m.yarn_fac > 1.0 {
		return f32(0.1 * math.log(f64(m.yarn_fac)) + 1.0)
	}
	return f32(1.0)
}
