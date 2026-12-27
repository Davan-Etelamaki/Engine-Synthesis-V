module model

import cuda
import encoding.binary
import loader
import math
import os
import time

fn (m &Qwen4ExpModel) run_linear(x voidptr, t &LinearTensor, y voidptr, rows int, k_dim int, n_dim int) int {
	if t.w == unsafe { nil } {
		return cuda.es_err_invalid_arg
	}
	if t.is_exl3 {
		return cuda.gemv_exl3_had(x, t.w, t.suh, t.svh, m.act.work_x, y, i32(rows), i32(k_dim), i32(n_dim), i32(t.bpw), i32(t.cb), m.streams.compute)
	}
	// Dense leg for bare (unquantized) weights — registry fix-PR, PM ratified
	// fix-law seq 2682: generic dispatch, no GDN special case. Every exl3 AND
	// nvfp4 tensor carries a scale pointer, so !is_exl3 && sc==nil is
	// unreachable on all previously-live paths (zero behavior change there);
	// today this leg captures exactly the bare-F16 GDN in_proj_a/b (the
	// rc=1 boot failure: they fell into es_gemv_nvfp4, whose entry guard on
	// !w_scales_e4m3 returned ES_ERR_INVALID_ARG). Device dtype is f16 for
	// every storable bare format (BF16 staging converts to f16 bits), so the
	// dtype arg is 0; kernel-reserved dtype 1 awaits native BF16 storage (R4).
	if t.sc == unsafe { nil } {
		return cuda.gemv_dense(x, t.w, y, i32(rows), i32(k_dim), i32(n_dim), 0, m.streams.compute)
	}
	return cuda.gemv_nvfp4(x, t.w, t.sc, t.global_sc, y, i32(rows), i32(k_dim), i32(n_dim), m.streams.compute)
}

fn f16_u16_to_f32(h u16) f32 {
	sign := (u32(h) & 0x8000) << 16
	exp := (u32(h) >> 10) & 0x1F
	mant := u32(h) & 0x3FF
	mut bits := u32(0)
	if exp == 0 {
		if mant == 0 {
			bits = sign
		} else {
			mut m := mant
			mut e := u32(127 - 14)
			for (m & 0x400) == 0 {
				m <<= 1
				e--
			}
			m &= 0x3FF
			bits = sign | (e << 23) | (m << 13)
		}
	} else if exp == 31 {
		bits = sign | 0x7F800000 | (mant << 13)
	} else {
		bits = sign | ((exp + 112) << 23) | (mant << 13)
	}
	return *unsafe { &f32(&bits) }
}

fn ple_decode_range(ple &loader.PleTable, row_ids &i64, dst_f16 &u16, dst_f32 &f32, r0 int, r1 int, ple_dim int) {
	n_heads := ple.num_heads
	h_dim := ple.head_dim
	words := if ple.row_words > 1 { ple.row_words - 1 } else { 1 }
	mut raw_buf := []u8{len: if ple.row_bytes > 0 { ple.row_bytes } else { 64 }}
	mut stream_buf := []u32{len: words}
	mut sym_buf := []u32{len: if h_dim > 0 { h_dim } else { 1 }}
	advise_chunk := 64
	for t := r0; t < r1; t++ {
		if (t - r0) % advise_chunk == 0 {
			t_end := if t + advise_chunk < r1 { t + advise_chunk } else { r1 }
			n_adv := (t_end - t) * n_heads
			if n_adv > 1 {
				ple.ple_advise_rows_ptr(row_ids, t * n_heads, t_end * n_heads)
			}
		}
		row_base := t * ple_dim
		id_base := t * n_heads
		for h := 0; h < n_heads; h++ {
			gid := unsafe { row_ids[id_base + h] }
			off := row_base + h * h_dim
			f16_p := if dst_f16 != unsafe { nil } {
				unsafe { &u16(u64(dst_f16) + u64(off) * 2) }
			} else {
				unsafe { &u16(nil) }
			}
			f32_p := if dst_f32 != unsafe { nil } {
				unsafe { &f32(u64(dst_f32) + u64(off) * 4) }
			} else {
				unsafe { &f32(nil) }
			}
			ple.dequant_shard_row_into(gid, h, f16_p, f32_p, mut raw_buf, mut stream_buf, mut sym_buf)
		}
	}
}

fn (mut m Qwen4ExpModel) execute_ple_injection(lw &LayerRuntimeWeights, slot_ids []i32, rows int, hidden_dim int, hc_mult int, ple_dim_arg int, ple_emb []f32, staged_verify bool, d_parent_idx &i32) ! {
	if !m.ple_state.loaded || m.hc_slots.streams_f32 == unsafe { nil } {
		return
	}
	hc_hidden := hc_mult * hidden_dim
	ple_dim := if ple_dim_arg > 0 {
		ple_dim_arg
	} else if rows > 0 {
		ple_emb.len / rows
	} else {
		0
	}
	if ple_dim <= 0 {
		return
	}
	eps := if m.manifest.cfg.rms_norm_eps > 0 { m.manifest.cfg.rms_norm_eps } else { f32(1e-6) }
	dilation := if m.manifest.cfg.ngram_size > 0 { m.manifest.cfg.ngram_size } else { 3 }
	k_sz := if m.manifest.cfg.ple_conv_kernel_size > 0 {
		m.manifest.cfg.ple_conv_kernel_size
	} else {
		4
	}
	if m.ple_state.gpu_ready && lw.ple_key_proj_w != unsafe { nil } && lw.ple_value_proj_w != unsafe { nil } && m.ple_state.emb_f16_dev != unsafe { nil } {
		m.finish_pending_prefill_ple()!
		rc_kv := cuda.gemv_dense_dual(m.ple_state.emb_f16_dev, lw.ple_key_proj_w, m.act.gate_buf, i32(hc_hidden), lw.ple_value_proj_w, m.act.up_buf, i32(hidden_dim), i32(rows), i32(ple_dim), m.streams.compute)
		if rc_kv != 0 {
			return error('ple key/value_proj gemv_dense_dual failed: rc=${rc_kv}')
		}
		max_slots := if m.ple_state.conv_state_slots > 0 { m.ple_state.conv_state_slots } else { m.cfg.max_batch_size }
		use_d_slots_gpu := slot_ids.len == rows && rows >= 1 && m.kv_bufs.d_slots != unsafe { nil }
		use_batch_verify_gpu := staged_verify && d_parent_idx == unsafe { nil }
			&& slot_ids.len > 1 && rows > slot_ids.len && rows % slot_ids.len == 0
			&& m.kv_bufs.d_slots != unsafe { nil }
		use_coalesced_prefill_gpu := !staged_verify && d_parent_idx == unsafe { nil }
			&& slot_ids.len > 1 && rows > slot_ids.len && rows % slot_ids.len == 0
		slot0_gpu := if slot_ids.len > 0 { int(slot_ids[0]) } else { 0 }
		mut rc_inj := 0
		if d_parent_idx != unsafe { nil } {
			rc_inj = cuda.ple_inject_verify_tree_f32(m.hc_slots.streams_f32, m.act.gate_buf, m.act.up_buf, lw.ple_norm_key_w, lw.ple_norm_query_w, lw.ple_norm_conv_w, lw.ple_conv1d_w, m.ple_state.conv_state_dev, m.kv_bufs.d_slots, i32(rows), i32(hidden_dim), i32(hc_mult), i32(k_sz), i32(dilation), i32(max_slots), eps, d_parent_idx, m.streams.compute)
		} else if use_batch_verify_gpu {
			rc_inj = cuda.ple_inject_verify_batch_f32(m.hc_slots.streams_f32, m.act.gate_buf, m.act.up_buf, lw.ple_norm_key_w, lw.ple_norm_query_w, lw.ple_norm_conv_w, lw.ple_conv1d_w, m.ple_state.conv_state_dev, m.kv_bufs.d_slots, i32(slot_ids.len), i32(rows / slot_ids.len), i32(hidden_dim), i32(hc_mult), i32(k_sz), i32(dilation), i32(max_slots), eps, m.streams.compute)
		} else if use_coalesced_prefill_gpu {
			lane_rows := rows / slot_ids.len
			for b := 0; b < slot_ids.len; b++ {
				streams_b := voidptr(u64(m.hc_slots.streams_f32) + u64(b * lane_rows) * u64(hc_hidden) * 4)
				gate_b := voidptr(u64(m.act.gate_buf) + u64(b * lane_rows) * u64(hc_hidden) * 2)
				up_b := voidptr(u64(m.act.up_buf) + u64(b * lane_rows) * u64(hidden_dim) * 2)
				rc_b := cuda.ple_inject_slot_f32(streams_b, gate_b, up_b, lw.ple_norm_key_w, lw.ple_norm_query_w, lw.ple_norm_conv_w, lw.ple_conv1d_w, m.ple_state.conv_state_dev, i32(slot_ids[b]), i32(lane_rows), i32(hidden_dim), i32(hc_mult), i32(k_sz), i32(dilation), i32(max_slots), eps, m.streams.compute)
				if rc_b != 0 {
					rc_inj = rc_b
					break
				}
			}
		} else if use_d_slots_gpu {
			if staged_verify {
				rc_inj = cuda.ple_inject_verify_f32(m.hc_slots.streams_f32, m.act.gate_buf, m.act.up_buf, lw.ple_norm_key_w, lw.ple_norm_query_w, lw.ple_norm_conv_w, lw.ple_conv1d_w, m.ple_state.conv_state_dev, m.kv_bufs.d_slots, i32(rows), i32(hidden_dim), i32(hc_mult), i32(k_sz), i32(dilation), i32(max_slots), eps, m.streams.compute)
			} else {
				rc_inj = cuda.ple_inject_f32(m.hc_slots.streams_f32, m.act.gate_buf, m.act.up_buf, lw.ple_norm_key_w, lw.ple_norm_query_w, lw.ple_norm_conv_w, lw.ple_conv1d_w, m.ple_state.conv_state_dev, m.kv_bufs.d_slots, i32(rows), i32(hidden_dim), i32(hc_mult), i32(k_sz), i32(dilation), i32(max_slots), eps, m.streams.compute)
			}
		} else {
			if staged_verify {
				rc_inj = cuda.ple_inject_verify_slot_f32(m.hc_slots.streams_f32, m.act.gate_buf, m.act.up_buf, lw.ple_norm_key_w, lw.ple_norm_query_w, lw.ple_norm_conv_w, lw.ple_conv1d_w, m.ple_state.conv_state_dev, i32(slot0_gpu), i32(rows), i32(hidden_dim), i32(hc_mult), i32(k_sz), i32(dilation), i32(max_slots), eps, m.streams.compute)
			} else {
				rc_inj = cuda.ple_inject_slot_f32(m.hc_slots.streams_f32, m.act.gate_buf, m.act.up_buf, lw.ple_norm_key_w, lw.ple_norm_query_w, lw.ple_norm_conv_w, lw.ple_conv1d_w, m.ple_state.conv_state_dev, i32(slot0_gpu), i32(rows), i32(hidden_dim), i32(hc_mult), i32(k_sz), i32(dilation), i32(max_slots), eps, m.streams.compute)
			}
		}
		if rc_inj != 0 {
			return error('ple_inject_f32 failed: rc=${rc_inj}')
		}
		return
	}
	if ple_emb.len == 0 || m.ple_state.key_proj_f16.len < hc_hidden * ple_dim || m.ple_state.val_proj_f16.len < hidden_dim * ple_dim {
		return
	}
	bytes := u64(rows) * u64(hc_hidden) * 4
	mut streams := []f32{len: rows * hc_hidden}
	rc_d2h := m.streams.dma_d2h_sync(streams.data, voidptr(m.hc_slots.streams_f32), bytes)
	if rc_d2h != 0 {
		return error('ple streams d2h failed: rc=${rc_d2h}')
	}

	gate_scale := f32(1.0 / math.sqrt(f64(hidden_dim)))
	win := if k_sz > 1 { (k_sz - 1) * dilation } else { 0 }
	multi_slot := slot_ids.len == rows && rows > 1
	slot0 := if slot_ids.len > 0 { int(slot_ids[0]) } else { 0 }

	mut conv_st_single := []f32{}
	mut gated_hist_single := []f32{}
	if !multi_slot {
		conv_st_single = m.ple_state.slot_conv_st[slot0] or { []f32{len: win * hc_hidden} }
		if conv_st_single.len < win * hc_hidden {
			conv_st_single = []f32{len: win * hc_hidden}
		}
		gated_hist_single = []f32{len: (win + rows) * hc_hidden}
		for t := 0; t < win; t++ {
			for c := 0; c < hc_hidden; c++ {
				gated_hist_single[t * hc_hidden + c] = conv_st_single[t * hc_hidden + c]
			}
		}
	}

	mut key := []f32{len: hc_hidden}
	mut val := []f32{len: hidden_dim}
	mut q_normed := []f32{len: hidden_dim}
	mut k_normed := []f32{len: hidden_dim}
	mut row_gated := []f32{len: if multi_slot { hc_hidden } else { 0 }}
	mut row_conv_st := []f32{}

	for r := 0; r < rows; r++ {
		emb_off := r * ple_dim
		for out_i := 0; out_i < hc_hidden; out_i++ {
			mut acc := f32(0.0)
			w_off := out_i * ple_dim
			for k := 0; k < ple_dim; k++ {
				acc += ple_emb[emb_off + k] * f16_u16_to_f32(m.ple_state.key_proj_f16[w_off + k])
			}
			key[out_i] = acc
		}
		for out_i := 0; out_i < hidden_dim; out_i++ {
			mut acc := f32(0.0)
			w_off := out_i * ple_dim
			for k := 0; k < ple_dim; k++ {
				acc += ple_emb[emb_off + k] * f16_u16_to_f32(m.ple_state.val_proj_f16[w_off + k])
			}
			val[out_i] = acc
		}
		row_slot := if multi_slot { int(slot_ids[r]) } else { slot0 }
		if multi_slot {
			row_conv_st = m.ple_state.slot_conv_st[row_slot] or { []f32{len: win * hc_hidden} }
			if row_conv_st.len < win * hc_hidden {
				row_conv_st = []f32{len: win * hc_hidden}
			}
			for gi := 0; gi < row_gated.len; gi++ {
				row_gated[gi] = 0.0
			}
		}
		for h := 0; h < hc_mult; h++ {
			base := h * hidden_dim
			s_base := r * hc_hidden + base
			mut sq_k := f32(0.0)
			mut sq_q := f32(0.0)
			for d := 0; d < hidden_dim; d++ {
				kv := key[base + d]
				qv := streams[s_base + d]
				sq_k += kv * kv
				sq_q += qv * qv
			}
			inv_k := f32(1.0 / math.sqrt(f64(sq_k / f32(hidden_dim) + eps)))
			inv_q := f32(1.0 / math.sqrt(f64(sq_q / f32(hidden_dim) + eps)))
			mut dot := f32(0.0)
			for d := 0; d < hidden_dim; d++ {
				nk_w := if base + d < m.ple_state.norm_key_f16.len {
					f32(1.0) + f16_u16_to_f32(m.ple_state.norm_key_f16[base + d])
				} else {
					f32(1.0)
				}
				nq_w := if base + d < m.ple_state.norm_qry_f16.len {
					f32(1.0) + f16_u16_to_f32(m.ple_state.norm_qry_f16[base + d])
				} else {
					f32(1.0)
				}
				kn := key[base + d] * inv_k * nk_w
				qn := streams[s_base + d] * inv_q * nq_w
				k_normed[d] = kn
				q_normed[d] = qn
				dot += qn * kn
			}
			g := dot * gate_scale
			ag := if g < 0 { -g } else { g }
			sq_g := f32(math.sqrt(f64(if ag > f32(1e-6) { ag } else { f32(1e-6) })))
			ss := if g > 0 {
				sq_g
			} else if g < 0 {
				-sq_g
			} else {
				f32(0.0)
			}
			sig := f32(1.0 / (1.0 + math.exp(f64(-ss))))
			mut sq_c := f32(0.0)
			for d := 0; d < hidden_dim; d++ {
				gv := sig * val[d]
				streams[s_base + d] += gv
				sq_c += gv * gv
			}
			inv_c := f32(1.0 / math.sqrt(f64(sq_c / f32(hidden_dim) + eps)))
			for d := 0; d < hidden_dim; d++ {
				gv := sig * val[d]
				nc_w := if base + d < m.ple_state.norm_cnv_f16.len {
					f32(1.0) + f16_u16_to_f32(m.ple_state.norm_cnv_f16[base + d])
				} else {
					f32(1.0)
				}
				if multi_slot {
					row_gated[base + d] = gv * inv_c * nc_w
				} else {
					gated_hist_single[(win + r) * hc_hidden + base + d] = gv * inv_c * nc_w
				}
			}
		}
		if k_sz > 0 && m.ple_state.conv1d_f16.len >= hc_hidden * k_sz {
			for c := 0; c < hc_hidden; c++ {
				mut conv_sum := f32(0.0)
				if multi_slot {
					conv_sum = row_gated[c] * f16_u16_to_f32(m.ple_state.conv1d_f16[c * k_sz + (k_sz - 1)])
					for tap := 0; tap < k_sz - 1; tap++ {
						src_t := win - (k_sz - 1 - tap) * dilation
						if src_t >= 0 && src_t < win {
							conv_sum += row_conv_st[src_t * hc_hidden + c] * f16_u16_to_f32(m.ple_state.conv1d_f16[c * k_sz + tap])
						}
					}
				} else {
					for tap := 0; tap < k_sz; tap++ {
						src_t := (win + r) - (k_sz - 1 - tap) * dilation
						if src_t >= 0 {
							conv_sum += gated_hist_single[src_t * hc_hidden + c] * f16_u16_to_f32(m.ple_state.conv1d_f16[c * k_sz + tap])
						}
					}
				}
				silu_c := conv_sum / f32(1.0 + math.exp(f64(-conv_sum)))
				streams[r * hc_hidden + c] += silu_c
			}
		}
		if multi_slot && win > 0 {
			for t := 0; t < win - 1; t++ {
				for c := 0; c < hc_hidden; c++ {
					row_conv_st[t * hc_hidden + c] = row_conv_st[(t + 1) * hc_hidden + c]
				}
			}
			for c := 0; c < hc_hidden; c++ {
				row_conv_st[(win - 1) * hc_hidden + c] = row_gated[c]
			}
			m.ple_state.slot_conv_st[row_slot] = row_conv_st
		}
	}
	if !multi_slot && win > 0 {
		for t := 0; t < win; t++ {
			src_t := rows + t
			for c := 0; c < hc_hidden; c++ {
				conv_st_single[t * hc_hidden + c] = gated_hist_single[src_t * hc_hidden + c]
			}
		}
		m.ple_state.slot_conv_st[slot0] = conv_st_single
	}
	rc_h2d := m.streams.dma_h2d_sync(voidptr(m.hc_slots.streams_f32), streams.data, bytes)
	if rc_h2d != 0 {
		return error('ple streams h2d failed: rc=${rc_h2d}')
	}
}

// ES_DEBUG_TAPS=<dir>: eager-leg activation dumps for PB-2 per-layer receipts.
// ES_DEBUG_TAP_STAGES=<comma globs> selects stages (single-'*' prefix/suffix/
// infix globs, e.g. `L*:boundary_hidden,final:*,mtp${s}:in`; default 'all').
// Raw little-endian .bin per (step, stage) + taps.csv index.
// Graph-captured steps never enter the pipeline (can_graph), so taps are
// eager-only by construction. Zero effect when ES_DEBUG_TAPS is unset.
// Era-3 boot #4 probes (PM seq 2979 band probe; QA band contract seq 3063:
// bit-exact, no epsilon — hence raw 32-value vectors on one line per slot).
fn (m &Qwen4ExpModel) probe_band(tag string, slot voidptr, vals &[]f32, idx int) ! {
	if slot == unsafe { nil } || vals.len == 0 {
		return
	}
	nbytes := u64(vals.len) * 4
	mut rb := []u8{len: int(nbytes)}
	rc := m.streams.dma_d2h_sync(rb.data, slot, nbytes)
	if rc != 0 {
		return error('layer ${idx} ${tag} band readback failed: rc=${rc}')
	}
	mut diffs := 0
	mut out := ''
	for j in 0 .. vals.len {
		got := math.f32_from_bits(binary.little_endian_u32(rb[j * 4..j * 4 + 4]))
		if got != vals[j] {
			diffs += 1
		}
		if j > 0 {
			out += ' '
		}
		out += got.str()
	}
	println('[bands] layer=${idx} ${tag} diffs=${diffs}/${vals.len} vals=${out}')
}

fn (mut m Qwen4ExpModel) probe_logits(logits voidptr, vocab int) {
	if m.logit_probe_done || logits == unsafe { nil } || vocab <= 0 {
		return
	}
	m.logit_probe_done = true
	mut buf := []u8{len: vocab * 4}
	rc := m.streams.dma_d2h_sync(buf.data, logits, u64(vocab) * 4)
	if rc != 0 {
		println('[logits] probe d2h failed rc=${rc}')
		return
	}
	mut nonfinite := 0
	mut amax := f32(0)
	mut amax_i := 0
	mut have_finite := false
	for j in 0 .. vocab {
		bits := binary.little_endian_u32(buf[j * 4..j * 4 + 4])
		// exponent all-ones ⇒ NaN or Inf (bit-exact finiteness test, no libm dep)
		if (bits & 0x7F800000) == 0x7F800000 {
			nonfinite += 1
			continue
		}
		v := math.f32_from_bits(bits)
		if !have_finite || v > amax {
			amax = v
			amax_i = j
			have_finite = true
		}
	}
	println('[logits] row0 vocab=${vocab} nonfinite=${nonfinite} argmax=${amax_i} argmax_val=${amax}')
}

fn (mut m Qwen4ExpModel) ensure_taps() {
	if m.tap_checked {
		return
	}
	m.tap_checked = true
	dir := os.getenv('ES_DEBUG_TAPS')
	if dir.len == 0 {
		return
	}
	m.tap_dir = dir
	os.mkdir_all(dir) or {
		eprintln('[ple_diag] WARN: failed to create tap dir ${dir}: ${err}')
	}
	sel := os.getenv_opt('ES_DEBUG_TAP_STAGES') or { 'all' }
	if sel == 'all' {
		m.tap_all = true
	} else {
		m.tap_sel.clear()
		for pat in sel.split(',') {
			p := pat.trim_space()
			if p.len > 0 && m.tap_sel.len < 256 {
				m.tap_sel << p
			}
		}
	}
	mut fh := os.create('${dir}/taps.csv') or {
		eprintln('[ple_diag] WARN: failed to create ${dir}/taps.csv: ${err}')
		return
	}
	fh.writeln('stage,step,file,rows,dtype') or {
		eprintln('[ple_diag] WARN: failed to write header to ${dir}/taps.csv: ${err}')
	}
	fh.close()
}

fn (m &Qwen4ExpModel) tap_selected(stage string) bool {
	if m.tap_all {
		return true
	}
	for pat in m.tap_sel {
		if pat == stage {
			return true
		}
		// General single-'*' glob: `prefix*suffix` (covers leading/trailing-only
		// wildcards too, e.g. `L*:boundary_hidden` for whole-population bisection).
		mut si := -1
		for i in 0 .. pat.len {
			if pat[i] == u8(`*`) {
				si = i
				break
			}
		}
		if si >= 0 {
			prefix := pat[..si]
			suffix := pat[si + 1..]
			if stage.len >= prefix.len + suffix.len && stage.starts_with(prefix) && stage.ends_with(suffix) {
				return true
			}
			continue
		}
	}
	return false
}

fn (mut m Qwen4ExpModel) tap_stage(stage string, src voidptr, rows int, dim int, is_f32 bool) ! {
	if m.tap_dir.len == 0 || src == unsafe { nil } || rows <= 0 || dim <= 0 || !m.tap_selected(stage) {
		return
	}
	elem_sz := if is_f32 { 4 } else { 2 }
	nbytes := u64(rows) * u64(dim) * u64(elem_sz)
	mut buf := []u8{len: int(nbytes)}
	rc := m.streams.dma_d2h_sync(buf.data, src, nbytes)
	if rc != 0 {
		return error('tap d2h for ${stage} failed: rc=${rc}')
	}
	slug := stage.replace(':', '_')
	fname := '${m.tap_dir}/${m.tap_step}_${slug}.bin'
	os.write_bytes(fname, buf) or { return error('tap write ${fname} failed') }
	mut cf := os.open_append('${m.tap_dir}/taps.csv') or {
		return error('tap append ${m.tap_dir}/taps.csv failed: ${err}')
	}
	dt := if is_f32 { 'f32' } else { 'f16' }
	cf.writeln('${stage},${m.tap_step},${m.tap_step}_${slug}.bin,${rows},${dt}') or {
		cf.close()
		return error('tap write csv row for ${stage} failed: ${err}')
	}
	cf.close()
}

fn (m &Qwen4ExpModel) write_fp16_slot(phys int, val int, stage int) {
	// Directed 4-byte H2D into the global (phys-indexed) page_fp16_slot table;
	// a contiguous overwrite cannot scatter it, so each assignment is its own copy.
	// Staging slot `stage` is rotated by the caller so queued copies never race a
	// shared buffer; served steps sync per response, so the window cannot lapse.
	if m.kv_bufs.page_fp16_slot == unsafe { nil } || m.kv_bufs.fp16_slab.len == 0 {
		return
	}
	i := stage % m.kv_bufs.fp16_slab.len
	unsafe {
		pslab := &m.kv_bufs.fp16_slab[i]
		pslab[0] = i32(val)
		cuda.memcpy_async(voidptr(&m.kv_bufs.page_fp16_slot[phys]), voidptr(pslab), u64(4),
			cuda.cuda_memcpy_host_to_device, m.streams.compute)
	}
}

fn (m &Qwen4ExpModel) seal_fp16_page(phys int, num_kv_heads int, head_dim int) ! {
	// Seal a fully-resident open-tail page into the per-layer NVFP4 planes with its
	// per-page K channel means written to k_mean_fp16 (es_sealkv_seal_page). Cold
	// path: fires once per page rotation out of the ring, one page per call. The
	// caller invokes this while page_fp16_slot[phys] still maps the FP16 plane,
	// which the kernel uses as the source locator. Stream order puts every prior
	// append into the snapshot; the unmap is queued only after this returns.
	if m.kv_bufs.sealkv_fp16 == unsafe { nil } || m.kv_bufs.k_nvfp4 == unsafe { nil }
		|| m.kv_bufs.page_fp16_slot == unsafe { nil } || m.kv_bufs.d_seal_ids == unsafe { nil }
		|| m.kv_bufs.layer_sk_stride == 0 {
		return
	}
	// Blocking single-int upload: synchronous, so a stack buffer is safe and no
	// rotating staging slot is consumed (write_fp16_slot's async batch needs those).
	mut idv := i32(phys)
	if m.streams.dma_h2d_sync(voidptr(m.kv_bufs.d_seal_ids), voidptr(&idv), u64(4)) != 0 {
		return error('sealkv seal ids upload failed (phys ${phys})')
	}
	for ki := 0; ki < m.qsa_layers.len; ki++ {
		mk_nvfp4 := unsafe { voidptr(u64(m.kv_bufs.k_nvfp4) + u64(ki) * m.kv_bufs.layer_k_stride) }
		mk_scales := unsafe { voidptr(u64(m.kv_bufs.k_scales_e4m3) + u64(ki) * m.kv_bufs.layer_ks_stride) }
		mk_mean := unsafe { voidptr(u64(m.kv_bufs.k_mean_fp16) + u64(ki) * m.kv_bufs.layer_km_stride) }
		mv_nvfp4 := unsafe { voidptr(u64(m.kv_bufs.v_nvfp4) + u64(ki) * m.kv_bufs.layer_v_stride) }
		mv_scales := unsafe { voidptr(u64(m.kv_bufs.v_scales_e4m3) + u64(ki) * m.kv_bufs.layer_vs_stride) }
		mk_fp16 := unsafe { voidptr(u64(m.kv_bufs.sealkv_fp16) + u64(ki) * m.kv_bufs.layer_sk_stride) }
		rc_sp := cuda.sealkv_seal_page(mk_fp16, m.kv_bufs.page_fp16_slot, mk_nvfp4, mk_scales, mk_mean, mv_nvfp4, mv_scales, i32(1), i32(m.cfg.page_size), i32(num_kv_heads), i32(head_dim), m.kv_bufs.d_seal_ids, m.streams.compute)
		if rc_sp != 0 {
			return error('sealkv seal failed (kv layer ${ki}, phys ${phys}): rc=${rc_sp}')
		}
	}
}

fn (mut m Qwen4ExpModel) ensure_prof() {
	if m.prof.checked {
		return
	}
	m.prof.checked = true
	val := os.getenv('ESV_PROFILE_STAGES')
	m.prof.enabled = val == '1' || val == 'true'
}

@[inline]
fn (m &Qwen4ExpModel) prof_mark() i64 {
	if !m.prof.active {
		return 0
	}
	cuda.stream_synchronize(m.streams.compute)
	return time.now().unix_micro()
}

pub fn (m &Qwen4ExpModel) stage_breakdown() StageBreakdown {
	b := m.prof.last_breakdown
	if !b.enabled && (m.prof.enabled || m.cfg.profile_stages) {
		return StageBreakdown{
			enabled: true
		}
	}
	return b
}

fn (p StageProfiler) to_breakdown(div f64) StageBreakdown {
	return StageBreakdown{
		enabled:           true
		ple_ms:            f64(p.ple_us) / div
		gr_mix_ms:         f64(p.gr_mix_us) / div
		gdn_proj_ms:       f64(p.gdn_proj_us) / div
		gdn_recur_ms:      f64(p.gdn_recur_us) / div
		qsa_proj_ms:       f64(p.qsa_proj_us) / div
		qsa_attn_ms:       f64(p.qsa_attn_us) / div
		moe_route_ms:      f64(p.moe_route_us) / div
		moe_experts_ms:    f64(p.moe_experts_us) / div
		shared_expert_ms:  f64(p.shared_expert_us) / div
		lm_head_sample_ms: f64(p.lm_head_us) / div
	}
}

fn (p StageProfiler) format_line(label string, div f64) string {
	ple := f64(p.ple_us) / div
	gr := f64(p.gr_mix_us) / div
	gp := f64(p.gdn_proj_us) / div
	grc := f64(p.gdn_recur_us) / div
	qp := f64(p.qsa_proj_us) / div
	qa := f64(p.qsa_attn_us) / div
	mr := f64(p.moe_route_us) / div
	me := f64(p.moe_experts_us) / div
	se := f64(p.shared_expert_us) / div
	lm := f64(p.lm_head_us) / div
	tot := ple + gr + gp + grc + qp + qa + mr + me + se + lm
	return '[ESV_PROFILE] ${label} total=${tot:.2f}ms | ple=${ple:.2f} gr_mix=${gr:.2f} gdn_proj=${gp:.2f} gdn_recur=${grc:.2f} qsa_proj=${qp:.2f} qsa_attn=${qa:.2f} moe_route=${mr:.2f} moe_experts=${me:.2f} shared_expert=${se:.2f} lm_head_sample=${lm:.2f}'
}
