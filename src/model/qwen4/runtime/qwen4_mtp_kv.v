module runtime

import cuda
import model.qwen4.infra

pub fn (mut rt Qwen4MtpRuntime) reset_mtp_kv(slot int) {
	if slot < 0 {
		return
	}
	rt.set_mtp_kv_len(slot, 0)
	rt.set_mtp_last_draft_steps(slot, 0)
}

pub fn (mut rt Qwen4MtpRuntime) reset_dflash2_kv(slot int) {
	mut m := rt.arenas
	rt.dflash.reset_dflash2_slot_meta(slot)
	if slot < 0 || !rt.dflash_ready_cb() || m.device_arena.dry_run || !cuda.is_cuda_enabled()
		|| !rt.dflash.scratch_ready || slot >= rt.dflash.ring_slots || rt.dflash.ring_cap <= 0 {
		return
	}
	slot_bytes := u64(rt.dflash.ring_cap) * u64(rt.dflash.cfg.num_key_value_heads) * u64(rt.dflash.cfg.head_dim) * 2
	if slot_bytes == 0 {
		return
	}
	off := u64(slot) * slot_bytes
	for li := 0; li < rt.dflash.k_ring.len && li < rt.dflash.v_ring.len; li++ {
		if rt.dflash.k_ring[li] != unsafe { nil } {
			cuda.memset_async(unsafe { voidptr(u64(rt.dflash.k_ring[li]) + off) }, 0, slot_bytes, m.streams.compute)
		}
		if rt.dflash.v_ring[li] != unsafe { nil } {
			cuda.memset_async(unsafe { voidptr(u64(rt.dflash.v_ring[li]) + off) }, 0, slot_bytes, m.streams.compute)
		}
	}
}

fn (rt &Qwen4MtpRuntime) mtp_kv_populate_missing_reason() string {
	m := rt.arenas
	if m.mtp_head.fc_hidden_lin.w == unsafe { nil } {
		return 'fc_hidden_lin.w'
	}
	if m.mtp_head.fc_embed_lin.w == unsafe { nil } {
		return 'fc_embed_lin.w'
	}
	if m.mtp_head.layer0.k_proj == unsafe { nil } {
		return 'layer0.k_proj'
	}
	if m.mtp_head.layer0.v_proj == unsafe { nil } {
		return 'layer0.v_proj'
	}
	if m.mtp_head.streams_f32 == unsafe { nil } {
		return 'streams_f32'
	}
	if m.mtp_head.d_tok_buf == unsafe { nil } {
		return 'd_tok_buf'
	}
	if m.mtp_head.tok_emb_buf == unsafe { nil } {
		return 'tok_emb_buf'
	}
	if m.act.embed_w == unsafe { nil } {
		return 'act.embed_w'
	}
	if m.kv_bufs.k_nvfp4 == unsafe { nil } {
		return 'kv_bufs.k_nvfp4'
	}
	if m.kv_bufs.d_block_table == unsafe { nil } {
		return 'kv_bufs.d_block_table'
	}
	return ''
}

fn (mut rt Qwen4MtpRuntime) run_mtp_kv_populate(slot int, token_ids []u32, positions []i32, block_table []i32, kv_start int, streams_src &f32, shift_by_one bool, prev_stream_ptr voidptr, dry_run bool) ! {
	mut m := rt.arenas
	n_toks := token_ids.len
	if n_toks <= 0 || dry_run || !cuda.is_cuda_enabled() || !m.mtp_head.active {
		return
	}
	missing := rt.mtp_kv_populate_missing_reason()
	if missing.len > 0 {
		return error('mtp kv_populate: missing required buffer (${missing})')
	}
	if m.manifest.cfg.hidden_size <= 0 || m.manifest.cfg.num_attention_heads <= 0
		|| m.manifest.cfg.num_key_value_heads <= 0 || m.manifest.cfg.head_dim <= 0
		|| m.manifest.cfg.vocab_size <= 0 || m.manifest.cfg.rms_norm_eps <= 0
		|| m.manifest.cfg.rope_theta <= 1.0 || m.manifest.cfg.hc_count <= 0
		|| m.manifest.cfg.hc_lowrank <= 0 {
		return error('mtp kv_populate: invalid model config dims (hidden=${m.manifest.cfg.hidden_size}, q_heads=${m.manifest.cfg.num_attention_heads}, kv_heads=${m.manifest.cfg.num_key_value_heads}, head_dim=${m.manifest.cfg.head_dim}, vocab=${m.manifest.cfg.vocab_size}, eps=${m.manifest.cfg.rms_norm_eps}, theta=${m.manifest.cfg.rope_theta}, hc_count=${m.manifest.cfg.hc_count}, hc_lowrank=${m.manifest.cfg.hc_lowrank})')
	}
	hidden_dim := m.manifest.cfg.hidden_size
	num_q_heads := m.manifest.cfg.num_attention_heads
	num_kv_heads := m.manifest.cfg.num_key_value_heads
	head_dim := m.manifest.cfg.head_dim
	if m.manifest.cfg.rotary_dim < 0 || m.manifest.cfg.rotary_dim > head_dim {
		return error('mtp kv_populate: invalid rotary_dim=${m.manifest.cfg.rotary_dim} (head_dim=${head_dim})')
	}
	rotary_dim := if m.manifest.cfg.rotary_dim > 0 { m.manifest.cfg.rotary_dim } else { head_dim }
	vocab_size := m.manifest.cfg.vocab_size
	eps := m.manifest.cfg.rms_norm_eps
	orig_max := if m.manifest.cfg.original_max_position_embeddings > 0 {
		m.manifest.cfg.original_max_position_embeddings
	} else if m.manifest.cfg.max_position_embeddings > 0 {
		m.manifest.cfg.max_position_embeddings
	} else {
		return error('mtp kv_populate: missing original_max_position_embeddings and max_position_embeddings')
	}
	theta := m.manifest.cfg.rope_theta
	hc_mult := m.manifest.cfg.hc_count
	hc_lowrank := m.manifest.cfg.hc_lowrank
	kv_dim := num_kv_heads * head_dim
	row_bytes := u64(hc_mult) * u64(hidden_dim) * 4
	grouped_pfh := m.mtp_head.pre_fc_norm_hidden_len > 0 && m.mtp_head.pre_fc_norm_hidden_len == hc_mult * hidden_dim
		&& m.mtp_head.normed_streams_f16 != unsafe { nil } && m.mtp_head.pre_fc_norm_hidden_w != unsafe { nil }

	if m.mtp_head.kv_layer_idx < 0 || m.mtp_head.kv_layer_idx >= m.kv_bufs.kv_num_layers {
		return error('mtp kv_populate: kv_layer_idx ${m.mtp_head.kv_layer_idx} out of bounds (kv_num_layers=${m.kv_bufs.kv_num_layers})')
	}
	safe_kv_idx := m.mtp_head.kv_layer_idx
	lk_nvfp4 := unsafe { voidptr(u64(m.kv_bufs.k_nvfp4) + u64(safe_kv_idx) * m.kv_bufs.layer_k_stride) }
	lk_scales := unsafe { voidptr(u64(m.kv_bufs.k_scales_e4m3) + u64(safe_kv_idx) * m.kv_bufs.layer_ks_stride) }
	lk_mean := unsafe { voidptr(u64(m.kv_bufs.k_mean_fp16) + u64(safe_kv_idx) * m.kv_bufs.layer_km_stride) }
	lv_nvfp4 := unsafe { voidptr(u64(m.kv_bufs.v_nvfp4) + u64(safe_kv_idx) * m.kv_bufs.layer_v_stride) }
	lv_scales := unsafe { voidptr(u64(m.kv_bufs.v_scales_e4m3) + u64(safe_kv_idx) * m.kv_bufs.layer_vs_stride) }
	mut l_sk := voidptr(0)
	if m.cfg.sealkv_enabled && m.kv_bufs.sealkv_fp16 != unsafe { nil } && m.kv_bufs.layer_sk_stride > 0
		&& m.kv_bufs.page_fp16_slot != unsafe { nil } {
		l_sk = unsafe { voidptr(u64(m.kv_bufs.sealkv_fp16) + u64(safe_kv_idx) * m.kv_bufs.layer_sk_stride) }
	}
	if m.cfg.page_size <= 0 {
		return error('mtp kv_populate: invalid page_size=${m.cfg.page_size}')
	}
	ps := m.cfg.page_size

	lw := m.mtp_head.layer0
	streams_cap_rows := if row_bytes > 0 { int((u64(4) * 1024 * 1024) / row_bytes) } else { 64 }
	normed_row_b := u64(hc_mult) * u64(hidden_dim) * 2
	normed_cap_rows := if normed_row_b > 0 { int((u64(4) * 1024 * 1024) / normed_row_b) } else { 64 }
	ones_max_rows := if hc_mult > 0 { 262144 / hc_mult } else { 64 }
	act_cap_rows := m.streams_row_capacity()
	mut max_chunk := 64
	if streams_cap_rows > 0 && streams_cap_rows < max_chunk {
		max_chunk = streams_cap_rows
	}
	if normed_cap_rows > 0 && normed_cap_rows < max_chunk {
		max_chunk = normed_cap_rows
	}
	if ones_max_rows > 0 && ones_max_rows < max_chunk {
		max_chunk = ones_max_rows
	}
	if act_cap_rows > 0 && act_cap_rows < max_chunk {
		max_chunk = act_cap_rows
	}
	if max_chunk < 1 {
		max_chunk = 1
	}
	num_chunks := (n_toks + max_chunk - 1) / max_chunk
	bt_off := 0
	slot_off := bt_off + block_table.len
	tok_off := slot_off + 1
	pos_off := tok_off + n_toks
	seq_off := pos_off + n_toks
	total_meta := seq_off + num_chunks
	need_meta_bytes := u64(total_meta) * 4

	mut use_pinned := false
	mut pin_i32 := unsafe { &i32(nil) }
	if need_meta_bytes > 0 {
		mut pool := &rt.pop_pinned
		pidx := pool.next & 1
		pool.next = (pidx + 1) & 1
		if pool.slots[pidx].ptr == unsafe { nil } || pool.slots[pidx].cap < need_meta_bytes {
			if pool.slots[pidx].ptr != unsafe { nil } {
				cuda.stream_synchronize(m.streams.compute)
				cuda.free_host_pinned(pool.slots[pidx].ptr)
				pool.slots[pidx].ptr = unsafe { nil }
				pool.slots[pidx].cap = 0
			}
			cap_b := if need_meta_bytes < u64(4096) { u64(4096) } else { need_meta_bytes }
			if pb := cuda.malloc_host_pinned(cap_b) {
				pool.slots[pidx].ptr = pb
				pool.slots[pidx].cap = cap_b
			}
		}
		if pool.slots[pidx].ptr != unsafe { nil } && pool.slots[pidx].cap >= need_meta_bytes {
			pin_i32 = unsafe { &i32(pool.slots[pidx].ptr) }
			for i := 0; i < block_table.len; i++ {
				unsafe {
					pin_i32[bt_off + i] = block_table[i]
				}
			}
			unsafe {
				pin_i32[slot_off] = i32(slot)
			}
			for i := 0; i < n_toks; i++ {
				unsafe {
					pin_i32[tok_off + i] = i32(token_ids[i])
					pin_i32[pos_off + i] = if i < positions.len { positions[i] } else { i32(kv_start + i) }
				}
			}
			for ci := 0; ci < num_chunks; ci++ {
				unsafe {
					pin_i32[seq_off + ci] = i32(kv_start + ci * max_chunk)
				}
			}
			use_pinned = true
		}
	}

	if block_table.len > 0 {
		bt_src := if use_pinned { unsafe { voidptr(&pin_i32[bt_off]) } } else { block_table.data }
		rc_bt := cuda.memcpy_async(voidptr(m.kv_bufs.d_block_table), bt_src, u64(block_table.len) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
		if rc_bt != 0 {
			return error('mtp kv_populate block_table h2d failed: rc=${rc_bt}')
		}
		m.set_mtp_max_kv_slots(slot, block_table.len * ps)
	}
	slot_arr := [i32(slot)]
	if m.kv_bufs.d_slots != unsafe { nil } {
		slot_src := if use_pinned { unsafe { voidptr(&pin_i32[slot_off]) } } else { slot_arr.data }
		rc_sl := cuda.memcpy_async(voidptr(m.kv_bufs.d_slots), slot_src, 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
		if rc_sl != 0 {
			return error('mtp kv_populate d_slots h2d failed: rc=${rc_sl}')
		}
	}

	mut tok_i32 := []i32{}
	mut pos_i32 := []i32{}
	mut seq_arr := [i32(0)]
	if !use_pinned {
		tok_i32 = []i32{len: max_chunk}
		pos_i32 = []i32{len: max_chunk}
	}

	mut chunk_idx := 0
	for c0 := 0; c0 < n_toks; c0 += max_chunk {
		c1 := if c0 + max_chunk < n_toks { c0 + max_chunk } else { n_toks }
		n := c1 - c0
		if streams_src != unsafe { nil } {
			if shift_by_one {
				if c0 == 0 {
					if prev_stream_ptr != unsafe { nil } {
						rc_ps := cuda.memcpy_async(voidptr(m.mtp_head.streams_f32), prev_stream_ptr, row_bytes, cuda.cuda_memcpy_device_to_device, m.streams.compute)
						if rc_ps != 0 {
							return error('mtp kv_populate prev_stream copy failed: rc=${rc_ps}')
						}
					} else {
						rc_pz := cuda.memset_async(voidptr(m.mtp_head.streams_f32), 0, row_bytes, m.streams.compute)
						if rc_pz != 0 {
							return error('mtp kv_populate prev_stream zero failed: rc=${rc_pz}')
						}
					}
					if n > 1 {
						dst_rest := unsafe { voidptr(u64(m.mtp_head.streams_f32) + row_bytes) }
						rc_sr := cuda.memcpy_async(dst_rest, voidptr(streams_src), u64(n - 1) * row_bytes, cuda.cuda_memcpy_device_to_device, m.streams.compute)
						if rc_sr != 0 {
							return error('mtp kv_populate streams shift copy failed: rc=${rc_sr}')
						}
					}
				} else {
					src_ptr := unsafe { voidptr(u64(streams_src) + u64(c0 - 1) * row_bytes) }
					rc_sc := cuda.memcpy_async(voidptr(m.mtp_head.streams_f32), src_ptr, u64(n) * row_bytes, cuda.cuda_memcpy_device_to_device, m.streams.compute)
					if rc_sc != 0 {
						return error('mtp kv_populate streams chunk copy failed: rc=${rc_sc}')
					}
				}
			} else {
				src_ptr := unsafe { voidptr(u64(streams_src) + u64(c0) * row_bytes) }
				rc_sc := cuda.memcpy_async(voidptr(m.mtp_head.streams_f32), src_ptr, u64(n) * row_bytes, cuda.cuda_memcpy_device_to_device, m.streams.compute)
				if rc_sc != 0 {
					return error('mtp kv_populate streams copy failed: rc=${rc_sc}')
				}
			}
		} else {
			rc_sz := cuda.memset_async(voidptr(m.mtp_head.streams_f32), 0, u64(n) * row_bytes, m.streams.compute)
			if rc_sz != 0 {
				return error('mtp kv_populate streams zero failed: rc=${rc_sz}')
			}
		}

		mut tok_src := voidptr(0)
		mut pos_src := voidptr(0)
		mut seq_src := voidptr(0)
		if use_pinned {
			tok_src = unsafe { voidptr(&pin_i32[tok_off + c0]) }
			pos_src = unsafe { voidptr(&pin_i32[pos_off + c0]) }
			seq_src = unsafe { voidptr(&pin_i32[seq_off + chunk_idx]) }
		} else {
			for j := 0; j < n; j++ {
				tok_i32[j] = i32(token_ids[c0 + j])
				pos_i32[j] = if c0 + j < positions.len { positions[c0 + j] } else { i32(kv_start + c0 + j) }
			}
			seq_arr[0] = i32(kv_start + c0)
			tok_src = tok_i32.data
			pos_src = pos_i32.data
			seq_src = seq_arr.data
		}
		rc_tk := cuda.memcpy_async(voidptr(m.mtp_head.d_tok_buf), tok_src, u64(n) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
		if rc_tk != 0 {
			return error('mtp kv_populate d_tok_buf h2d failed: rc=${rc_tk}')
		}
		if m.kv_bufs.d_positions != unsafe { nil } {
			rc_pos := cuda.memcpy_async(voidptr(m.kv_bufs.d_positions), pos_src, u64(n) * 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
			if rc_pos != 0 {
				return error('mtp kv_populate d_positions h2d failed: rc=${rc_pos}')
			}
		}
		if m.kv_bufs.d_seqlens != unsafe { nil } {
			rc_sq := cuda.memcpy_async(voidptr(m.kv_bufs.d_seqlens), seq_src, 4, cuda.cuda_memcpy_host_to_device, m.streams.compute)
			if rc_sq != 0 {
				return error('mtp kv_populate d_seqlens h2d failed: rc=${rc_sq}')
			}
		}

		rc_emb := cuda.embed_lookup_f16(m.mtp_head.d_tok_buf, m.act.embed_w, m.mtp_head.tok_emb_buf, i32(n), i32(hidden_dim), i32(vocab_size), m.streams.compute)
		if rc_emb != 0 {
			return error('mtp kv_populate embed_lookup_f16 failed: rc=${rc_emb}')
		}
		if m.mtp_head.pre_fc_norm_embed_w != unsafe { nil } {
			rc_ne := cuda.rmsnorm_f16(m.mtp_head.tok_emb_buf, m.mtp_head.pre_fc_norm_embed_w, unsafe { nil }, m.act.normed, i32(n), i32(hidden_dim), eps, 0, 1, m.streams.compute)
			if rc_ne != 0 {
				return error('mtp kv_populate pre_fc_norm_embedding failed: rc=${rc_ne}')
			}
		} else {
			cuda.memcpy_async(m.act.normed, m.mtp_head.tok_emb_buf, u64(n) * u64(hidden_dim) * 2, cuda.cuda_memcpy_device_to_device, m.streams.compute)
		}
		rc_fe := m.run_linear(m.act.normed, &m.mtp_head.fc_embed_lin, m.mtp_head.tok_emb_buf, n, hidden_dim, hidden_dim)
		if rc_fe != 0 {
			return error('mtp kv_populate fc_embedding failed: rc=${rc_fe}')
		}
		if grouped_pfh {
			rc_ng := cuda.rmsnorm_grouped_f32_f16(m.mtp_head.streams_f32, m.mtp_head.pre_fc_norm_hidden_w, m.mtp_head.normed_streams_f16, i32(n * hc_mult), i32(hc_mult), i32(hidden_dim), eps, 1, m.streams.compute)
			if rc_ng != 0 {
				return error('mtp kv_populate grouped pre_fc_norm_hidden failed: rc=${rc_ng}')
			}
			rc_fh_g := m.run_linear(m.mtp_head.normed_streams_f16, &m.mtp_head.fc_hidden_lin, m.mtp_head.next_hidden, n * hc_mult, hidden_dim, hidden_dim)
			if rc_fh_g != 0 {
				return error('mtp kv_populate grouped fc_hidden failed: rc=${rc_fh_g}')
			}
			rc_ct := cuda.cast_f16_to_f32(m.mtp_head.next_hidden, m.mtp_head.streams_f32, i32(n * hc_mult * hidden_dim), m.streams.compute)
			if rc_ct != 0 {
				return error('mtp kv_populate grouped fc cast failed: rc=${rc_ct}')
			}
			rc_add_g := cuda.gr_apply_f32(m.mtp_head.streams_f32, m.mtp_head.tok_emb_buf, m.mtp_head.ones_f32, i32(n), i32(hidden_dim), i32(hc_mult), m.streams.compute)
			if rc_add_g != 0 {
				return error('mtp kv_populate grouped stream embed add failed: rc=${rc_add_g}')
			}
		} else {
			if m.mtp_head.mixer_hc_norm_w != unsafe { nil } {
				rc_col := cuda.hc_collapse_f16(m.mtp_head.streams_f32, m.mtp_head.mixer_hc_norm_w, m.mtp_head.mixer_hc_down_w, m.mtp_head.mixer_hc_up_w, eps, m.act.residual, i32(n), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
				if rc_col != 0 {
					return error('mtp kv_populate hc_collapse_f16 failed: rc=${rc_col}')
				}
			}
			if m.mtp_head.pre_fc_norm_hidden_w != unsafe { nil } {
				rc_nh := cuda.rmsnorm_f16(m.act.residual, m.mtp_head.pre_fc_norm_hidden_w, unsafe { nil }, m.act.normed, i32(n), i32(hidden_dim), eps, 0, 1, m.streams.compute)
				if rc_nh != 0 {
					return error('mtp kv_populate pre_fc_norm_hidden failed: rc=${rc_nh}')
				}
			} else {
				cuda.memcpy_async(m.act.normed, m.act.residual, u64(n) * u64(hidden_dim) * 2, cuda.cuda_memcpy_device_to_device, m.streams.compute)
			}
			rc_fh := m.run_linear(m.act.normed, &m.mtp_head.fc_hidden_lin, m.mtp_head.next_hidden, n, hidden_dim, hidden_dim)
			if rc_fh != 0 {
				return error('mtp kv_populate fc_hidden failed: rc=${rc_fh}')
			}
			rc_ex := cuda.hc_expand_f32(m.mtp_head.next_hidden, m.mtp_head.streams_f32, i32(n), i32(hidden_dim), i32(hc_mult), m.streams.compute)
			if rc_ex != 0 {
				return error('mtp kv_populate hc_expand_f32 failed: rc=${rc_ex}')
			}
			rc_add_e := cuda.gr_apply_f32(m.mtp_head.streams_f32, m.mtp_head.tok_emb_buf, m.mtp_head.ones_f32, i32(n), i32(hidden_dim), i32(hc_mult), m.streams.compute)
			if rc_add_e != 0 {
				return error('mtp kv_populate stream embed add failed: rc=${rc_add_e}')
			}
		}

		if lw.attn_hc_norm_w != unsafe { nil } {
			rc_gm := if m.cfg.hc_int8 && n <= 15 && lw.attn_hc_down_i8 != unsafe { nil } && lw.attn_hc_up_i8 != unsafe { nil } && lw.attn_hc_inject_i8 != unsafe { nil } {
				cuda.gr_mix_int8_f32(m.mtp_head.streams_f32, lw.attn_hc_norm_w, lw.attn_hc_down_i8, lw.attn_hc_down_sc, lw.attn_hc_up_i8, lw.attn_hc_up_sc, lw.attn_hc_inject_i8, lw.attn_hc_inject_sc, eps, m.hc_slots.post_a_f32, m.act.normed, m.hc_slots.dots_f32, i32(n), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
			} else {
				cuda.gr_mix_f32(m.mtp_head.streams_f32, lw.attn_hc_norm_w, lw.attn_hc_down_w, lw.attn_hc_up_w, lw.attn_hc_inject_w, eps, m.hc_slots.post_a_f32, m.act.normed, m.hc_slots.dots_f32, i32(n), i32(hidden_dim), i32(hc_mult), i32(hc_lowrank), m.streams.compute)
			}
			if rc_gm != 0 {
				return error('mtp kv_populate attn gr_mix failed: rc=${rc_gm}')
			}
		}
		rc_k := m.run_linear(m.act.normed, &lw.k_lin, m.act.k_buf, n, hidden_dim, kv_dim)
		if rc_k != 0 {
			return error('mtp kv_populate k_proj failed: rc=${rc_k}')
		}
		rc_v := m.run_linear(m.act.normed, &lw.v_lin, m.act.v_buf, n, hidden_dim, kv_dim)
		if rc_v != 0 {
			return error('mtp kv_populate v_proj failed: rc=${rc_v}')
		}
		if lw.k_norm_w != unsafe { nil } {
			rc_kn := cuda.rmsnorm_per_head_f16(m.act.k_buf, lw.k_norm_w, i32(n), i32(num_kv_heads), i32(head_dim), eps, 1, m.streams.compute)
			if rc_kn != 0 {
				return error('mtp kv_populate k_norm failed: rc=${rc_kn}')
			}
		}
		rc_rope := cuda.rope_yarn_f16(m.act.q_buf, m.act.k_buf, m.kv_bufs.d_positions, i32(n), i32(num_q_heads), i32(num_kv_heads), i32(head_dim), i32(rotary_dim), theta, rt.slot_bank.yarn_fac, rt.yarn_attn_factor_cb(), 32.0, 1.0, i32(orig_max), m.streams.compute)
		if rc_rope != 0 {
			return error('mtp kv_populate rope_yarn_f16 failed: rc=${rc_rope}')
		}
		desc_val := cuda.EsGraphDesc{
			active_rows:     1
			bucket_rows:     1
			max_seq_pages:   i32(if m.graph_runner.max_seq_pages > 0 { m.graph_runner.max_seq_pages } else { block_table.len })
			extra_tokens:    i32(n)
			d_cache_seqlens: m.kv_bufs.d_seqlens
			d_block_table:   m.kv_bufs.d_block_table
			d_row_ids:       m.kv_bufs.d_slots
		}
		rc_kva := cuda.kv_append_nvfp4(m.act.k_buf, m.act.v_buf, lk_nvfp4, lk_scales, lk_mean, lv_nvfp4, lv_scales, &desc_val, i32(num_kv_heads), i32(head_dim), i32(ps), m.streams.compute)
		if rc_kva != 0 {
			return error('mtp kv_populate kv_append_nvfp4 failed: rc=${rc_kva}')
		}
		if l_sk != unsafe { nil } {
			cuda.kv_append_fp16(m.act.k_buf, m.act.v_buf, l_sk, m.kv_bufs.page_fp16_slot, &desc_val, i32(num_kv_heads), i32(head_dim), i32(ps), m.streams.compute)
		}
		if !use_pinned {
			cuda.stream_synchronize(m.streams.compute)
		}
		chunk_idx++
	}
}

pub fn (mut rt Qwen4MtpRuntime) prefill_mtp_kv(slot int, token_ids []u32, positions []i32, block_table []i32, start_pos int, dry_run bool) ! {
	mut m := rt.arenas
	if slot < 0 || token_ids.len == 0 || !m.mtp_head.active {
		return
	}
	if dry_run || !cuda.is_cuda_enabled() {
		rt.set_mtp_kv_len(slot, start_pos + token_ids.len)
		return
	}
	if m.manifest.cfg.hidden_size <= 0 || m.manifest.cfg.hc_count <= 0 {
		return error('prefill_mtp_kv: invalid model config dims (hidden=${m.manifest.cfg.hidden_size}, hc_count=${m.manifest.cfg.hc_count})')
	}
	hidden_dim := m.manifest.cfg.hidden_size
	hc_mult := m.manifest.cfg.hc_count
	row_bytes := u64(hc_mult) * u64(hidden_dim) * 4
	eff_toks := if m.act.last_prefill_rows > 0 && m.act.last_prefill_rows < token_ids.len {
		token_ids[token_ids.len - m.act.last_prefill_rows..]
	} else {
		token_ids
	}
	eff_pos := if eff_toks.len < token_ids.len && positions.len >= token_ids.len {
		positions[positions.len - eff_toks.len..]
	} else {
		positions
	}
	eff_start := start_pos + (token_ids.len - eff_toks.len)
	for m.mtp_head.prev_trunk_streams.len <= slot {
		m.mtp_head.prev_trunk_streams << voidptr(unsafe { nil })
	}
	prev_ptr := if eff_start > 0 { m.mtp_head.prev_trunk_streams[slot] } else { unsafe { nil } }
	rt.run_mtp_kv_populate(slot, eff_toks, eff_pos, block_table, eff_start, m.hc_slots.streams_f32, true, prev_ptr, dry_run)!
	// Save the last trunk streams_f32 row for the next prefill chunk (if chunked prefill continues).
	if m.hc_slots.streams_f32 != unsafe { nil } && row_bytes > 0 && eff_toks.len > 0 {
		if m.mtp_head.prev_trunk_streams[slot] == unsafe { nil } {
			if buf := cuda.malloc_device(row_bytes) {
				m.mtp_head.prev_trunk_streams[slot] = buf
			}
		}
		if m.mtp_head.prev_trunk_streams[slot] != unsafe { nil } {
			last_src := unsafe { voidptr(u64(m.hc_slots.streams_f32) + u64(eff_toks.len - 1) * row_bytes) }
			rc_sv := cuda.memcpy_async(m.mtp_head.prev_trunk_streams[slot], last_src, row_bytes, cuda.cuda_memcpy_device_to_device, m.streams.compute)
			if rc_sv != 0 {
				return error('prefill_mtp_kv save prev_trunk_streams failed: rc=${rc_sv}')
			}
		}
	}
	rt.set_mtp_kv_len(slot, start_pos + token_ids.len)
	rt.set_mtp_last_draft_steps(slot, 0)
}

pub fn (mut rt Qwen4MtpRuntime) resync_mtp_kv(slot int, accepted int, accepted_toks []u32, base_pos int, block_table []i32, dry_run bool) ! {
	mut m := rt.arenas
	if slot < 0 || !m.mtp_head.active {
		return
	}
	if base_pos == 0 {
		rt.reset_mtp_kv(slot)
	}
	cur_kv := rt.mtp_kv_len(slot)
	last_steps := rt.mtp_last_draft_steps(slot)
	mut adv := if accepted >= 0 { 1 + accepted } else { 1 }
	if !dry_run && cuda.is_cuda_enabled() && m.hc_slots.streams_f32 != unsafe { nil } {
		rt.mirror_mtp_sealkv_if_pending()!
		if last_steps == 0 && accepted_toks.len > 0 {
			mut resync_pos := []i32{len: accepted_toks.len}
			for i := 0; i < accepted_toks.len; i++ {
				resync_pos[i] = i32(base_pos + i)
			}
			prev_ptr := if cur_kv > 0 && slot < m.mtp_head.prev_trunk_streams.len {
				m.mtp_head.prev_trunk_streams[slot]
			} else {
				unsafe { nil }
			}
			rt.run_mtp_kv_populate(slot, accepted_toks, resync_pos, block_table, cur_kv, m.hc_slots.streams_f32, true, prev_ptr, dry_run)!
			adv = accepted_toks.len
		} else if accepted >= 1 {
			mut resync_toks := []u32{cap: accepted}
			if accepted_toks.len >= accepted + 1 {
				for i := 0; i < accepted; i++ {
					resync_toks << accepted_toks[1 + i]
				}
			} else {
				for i := 0; i < accepted && i < accepted_toks.len; i++ {
					resync_toks << accepted_toks[i]
				}
			}
			if resync_toks.len > 0 {
				mut resync_pos := []i32{len: resync_toks.len}
				for i := 0; i < resync_toks.len; i++ {
					resync_pos[i] = i32(base_pos + 1 + i)
				}
				rt.run_mtp_kv_populate(slot, resync_toks, resync_pos, block_table, cur_kv + 1, m.hc_slots.streams_f32, false, unsafe { nil }, dry_run)!
			}
		}
		if accepted_toks.len > 0 {
			if m.manifest.cfg.hidden_size <= 0 || m.manifest.cfg.hc_count <= 0 {
				return error('resync_mtp_kv: invalid model config dims (hidden=${m.manifest.cfg.hidden_size}, hc_count=${m.manifest.cfg.hc_count})')
			}
			hidden_dim := m.manifest.cfg.hidden_size
			hc_mult := m.manifest.cfg.hc_count
			row_bytes := u64(hc_mult) * u64(hidden_dim) * 4
			for m.mtp_head.prev_trunk_streams.len <= slot {
				m.mtp_head.prev_trunk_streams << voidptr(unsafe { nil })
			}
			if m.mtp_head.prev_trunk_streams[slot] == unsafe { nil } && row_bytes > 0 {
				if buf := cuda.malloc_device(row_bytes) {
					m.mtp_head.prev_trunk_streams[slot] = buf
				}
			}
			if m.mtp_head.prev_trunk_streams[slot] != unsafe { nil } && row_bytes > 0 {
				last_src := unsafe { voidptr(u64(m.hc_slots.streams_f32) + u64(accepted_toks.len - 1) * row_bytes) }
				cuda.memcpy_async(m.mtp_head.prev_trunk_streams[slot], last_src, row_bytes, cuda.cuda_memcpy_device_to_device, m.streams.compute)
			}
		}
	} else if last_steps == 0 && accepted_toks.len > adv {
		adv = accepted_toks.len
	}
	rt.set_mtp_kv_len(slot, cur_kv + adv)
	rt.set_mtp_last_draft_steps(slot, 0)
}

// build_compact_verify_tree builds a 2-branch speculative tree (<= 8 nodes):
// node 0 = root_tok (parent -1), nodes 1..d = main chain (parent 0..d-1),
// optional node d+1 = alt_depth1_tok (parent 0) when d >= 2 and alt differs from draft_toks[0].
pub fn build_compact_verify_tree(root_tok u32, draft_toks []u32, alt_depth1_tok u32, base_pos int) ([]u32, []i32, []i32, []u16) {
	max_main := if draft_toks.len > 6 { 6 } else { draft_toks.len }
	has_alt := max_main >= 2 && alt_depth1_tok != draft_toks[0] && (1 + max_main + 1) <= 8
	n_nodes := 1 + max_main + if has_alt { 1 } else { 0 }
	mut toks := []u32{cap: n_nodes}
	mut pos := []i32{cap: n_nodes}
	mut parents := []i32{cap: n_nodes}
	toks << root_tok
	pos << i32(base_pos)
	parents << i32(-1)
	for i := 0; i < max_main; i++ {
		toks << draft_toks[i]
		pos << i32(base_pos + 1 + i)
		parents << i32(i)
	}
	if has_alt {
		toks << alt_depth1_tok
		pos << i32(base_pos + 1)
		parents << i32(0)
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

// verify_tree_greedy walks the compact verify tree from root (node 0) matching
// each node's target greedy prediction against its children, returning the
// accepted node indices (including root 0), accepted draft tokens, and bonus token.
pub fn verify_tree_greedy(tree_toks []u32, parent_idx []i32, target_next []i32) ([]i32, []u32, u32) {
	if tree_toks.len == 0 || target_next.len == 0 {
		return []i32{}, []u32{}, u32(0)
	}
	mut path := [i32(0)]
	mut accepted := []u32{}
	mut cur := 0
	mut bonus := if target_next[0] >= 0 { u32(target_next[0]) } else { u32(0) }
	for hops := 0; hops < tree_toks.len && cur < target_next.len; hops++ {
		pred := target_next[cur]
		if pred < 0 {
			break
		}
		bonus = u32(pred)
		mut matched_child := -1
		for c := 1; c < tree_toks.len && c < parent_idx.len; c++ {
			if int(parent_idx[c]) == cur && i32(tree_toks[c]) == pred {
				matched_child = c
				break
			}
		}
		if matched_child < 0 {
			break
		}
		path << i32(matched_child)
		accepted << tree_toks[matched_child]
		cur = matched_child
	}
	return path, accepted, bonus
}

// verify_mtp_tree_step runs a single TreeWY speculative verification pass when
// cfg.spec_tree_enabled is true and commits the winning branch via commit_tree_verify_state_slot.
pub fn (mut rt Qwen4MtpRuntime) verify_mtp_tree_step(slot int, root_tok u32, draft_toks []u32, alt_depth1_tok u32, base_pos int, block_table []i32, dry_run bool) !([]u32, u32, []i32) {
	mut m := rt.arenas
	if !m.cfg.spec_tree_enabled || draft_toks.len < 2 {
		return []u32{}, u32(0), []i32{}
	}
	toks, pos, parents, masks := build_compact_verify_tree(root_tok, draft_toks, alt_depth1_tok, base_pos)
	rt.slot_bank.snapshot_ple_slot(slot)
	res := rt.forward_step_cb(&infra.ForwardBatch{
		token_ids:       toks
		positions:       pos
		seq_lens:        [i32(base_pos)]
		block_table:     block_table
		slot_ids:        [i32(slot)]
		extra_tokens:    toks.len
		sample_last_n:   toks.len
		is_prefill:      false
		staged_gdn:      m.cfg.gdn_staged
		temperature:     0.0
		top_k:           1
		top_p:           1.0
		rep_penalty:     1.0
		dry_run:         dry_run
		use_cuda_graph:  false, dflash_active: rt.dflash_ready_cb()
		tree_parent_idx: parents
		tree_mask:       masks
	})!
	path, accepted, bonus := verify_tree_greedy(toks, parents, res.next_tokens)
	rt.slot_bank.commit_tree_verify_state_slot(slot, base_pos, path)!
	return accepted, bonus, path
}
