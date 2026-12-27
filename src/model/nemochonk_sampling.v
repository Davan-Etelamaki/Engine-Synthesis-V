// NemoChonk per-row logit modifiers (bitmask, bias, penalties) and GPU sampling.
module model

import cuda

fn nc_row_effective_sampler(batch &ForwardBatch, global_row int) (f32, int, f32, f32, f32, f32, f32, []u32, []u32, u64) {
	if global_row >= 0 && global_row < batch.row_samplers.len {
		rs := batch.row_samplers[global_row]
		return rs.temperature, rs.top_k, rs.top_p, rs.min_p, rs.rep_penalty, rs.freq_penalty,
			rs.pres_penalty, rs.history_tokens, rs.gen_history_tokens, rs.rng_seed
	}
	return batch.temperature, batch.top_k, batch.top_p, batch.min_p, batch.rep_penalty,
		batch.freq_penalty, batch.pres_penalty, batch.history_tokens, batch.gen_history_tokens,
		batch.rng_seed + u64(global_row)
}

struct NcSampleMeta {
	leviathan_used     bool
	leviathan_accepted int
	leviathan_bonus    i32
}

fn nc_row_draft_prefix_len(batch &ForwardBatch, global_row int) int {
	if batch.is_prefill || batch.row_samplers.len > 0 || global_row <= 0 {
		return 0
	}
	if batch.verify_draft_tokens.len > 0 {
		return if global_row < batch.verify_draft_tokens.len {
			global_row
		} else {
			batch.verify_draft_tokens.len
		}
	}
	if batch.staged_gdn && batch.slot_ids.len <= 1 && batch.sample_last_n == batch.token_ids.len
		&& batch.token_ids.len > 1 {
		max_d := batch.token_ids.len - 1
		return if global_row < max_d { global_row } else { max_d }
	}
	return 0
}

fn nc_append_verify_draft_u32(base []u32, batch &ForwardBatch, global_row int) []u32 {
	n := nc_row_draft_prefix_len(batch, global_row)
	if n == 0 {
		return base
	}
	mut out := []u32{cap: base.len + n}
	out << base
	if batch.verify_draft_tokens.len > 0 {
		for i := 0; i < n; i++ {
			dt := batch.verify_draft_tokens[i]
			if dt >= 0 {
				out << u32(dt)
			}
		}
	} else {
		for i := 0; i < n; i++ {
			out << batch.token_ids[1 + i]
		}
	}
	return out
}

fn nc_row_has_modifiers(batch &ForwardBatch, vocab int, global_row int) bool {
	bm_words := (vocab + 31) / 32
	if bm_words > 0 {
		bm_rows := batch.token_bitmask.len / bm_words
		if global_row >= 0 && global_row < bm_rows {
			return true
		}
	}
	if batch.logit_bias.len > 0 {
		return true
	}
	_, _, _, min_p, rep_pen, freq_pen, pres_pen, hist, gen_hist, _ := nc_row_effective_sampler(batch, global_row)
	if min_p > 0.0 {
		return true
	}
	draft_n := nc_row_draft_prefix_len(batch, global_row)
	need_rep := rep_pen > 0.0 && rep_pen != 1.0 && (hist.len > 0 || draft_n > 0)
	need_fg := (freq_pen != 0.0 || pres_pen != 0.0) && (gen_hist.len > 0 || hist.len > 0 || draft_n > 0)
	return need_rep || need_fg
}

fn (mut m Qwen4ExpModel) ensure_nc_bitmask_buf(need_bytes u64, stream cuda.Stream) ! {
	if m.d_bitmask == unsafe { nil } || m.d_bitmask_cap < need_bytes {
		new_buf := cuda.malloc_device(need_bytes)!
		if m.d_bitmask != unsafe { nil } {
			nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(nc_bitmask_grow)')!
			m.invalidate_nc_graphs_before_free('ensure_nc_bitmask_buf')!
			cuda.free_device(voidptr(m.d_bitmask))
		}
		m.d_bitmask = unsafe { &u32(new_buf) }
		m.d_bitmask_cap = need_bytes
	}
}

fn (mut m Qwen4ExpModel) ensure_nc_logit_bias_buf(valid_n int, stream cuda.Stream) ! {
	if m.logit_bias_cap < valid_n {
		new_cap := if valid_n < 256 { 256 } else { valid_n }
		new_ids_p := cuda.malloc_host_pinned(u64(new_cap) * 4)!
		new_deltas_p := cuda.malloc_host_pinned(u64(new_cap) * 4) or {
			cuda.free_host_pinned(new_ids_p)
			return err
		}
		new_d_ids := cuda.malloc_device(u64(new_cap) * 4) or {
			cuda.free_host_pinned(new_deltas_p)
			cuda.free_host_pinned(new_ids_p)
			return err
		}
		new_d_deltas := cuda.malloc_device(u64(new_cap) * 4) or {
			cuda.free_device(new_d_ids)
			cuda.free_host_pinned(new_deltas_p)
			cuda.free_host_pinned(new_ids_p)
			return err
		}
		if m.logit_bias_ids_pinned != unsafe { nil } || m.logit_bias_deltas_pinned != unsafe { nil }
			|| m.logit_bias_d_ids != unsafe { nil } || m.logit_bias_d_deltas != unsafe { nil } {
			nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(nc_logit_bias_grow)') or {
				cuda.free_device(new_d_deltas)
				cuda.free_device(new_d_ids)
				cuda.free_host_pinned(new_deltas_p)
				cuda.free_host_pinned(new_ids_p)
				return err
			}
		}
		if m.logit_bias_d_ids != unsafe { nil } || m.logit_bias_d_deltas != unsafe { nil } {
			m.invalidate_nc_graphs_before_free('ensure_nc_logit_bias_buf') or {
				cuda.free_device(new_d_deltas)
				cuda.free_device(new_d_ids)
				cuda.free_host_pinned(new_deltas_p)
				cuda.free_host_pinned(new_ids_p)
				return err
			}
		}
		if m.logit_bias_ids_pinned != unsafe { nil } {
			cuda.free_host_pinned(m.logit_bias_ids_pinned)
		}
		if m.logit_bias_deltas_pinned != unsafe { nil } {
			cuda.free_host_pinned(m.logit_bias_deltas_pinned)
		}
		if m.logit_bias_d_ids != unsafe { nil } {
			cuda.free_device(voidptr(m.logit_bias_d_ids))
		}
		if m.logit_bias_d_deltas != unsafe { nil } {
			cuda.free_device(voidptr(m.logit_bias_d_deltas))
		}
		m.logit_bias_ids_pinned = new_ids_p
		m.logit_bias_deltas_pinned = new_deltas_p
		m.logit_bias_d_ids = unsafe { &i32(new_d_ids) }
		m.logit_bias_d_deltas = unsafe { &f32(new_d_deltas) }
		m.logit_bias_cap = new_cap
	}
}

// Stage host-to-device data through the pinned event-guarded ring so callers
// avoid stream_synchronize + memcpy_sync stalls on the decode/verify hot path.
fn (mut m Qwen4ExpModel) nc_stage_h2d_slot(need_bytes u64, stream cuda.Stream) !int {
	slot := m.aux_h2d_ring_idx & 7
	m.aux_h2d_ring_idx++
	if m.aux_h2d_ev_ring[slot] == unsafe { nil } {
		m.aux_h2d_ev_ring[slot] = cuda.event_create()
	}
	if m.aux_h2d_armed_ring[slot] {
		nc_check(cuda.event_synchronize(m.aux_h2d_ev_ring[slot]), 'event_synchronize(nc_stage_h2d)')!
		m.aux_h2d_armed_ring[slot] = false
	}
	if m.aux_h2d_pinned_ring[slot] == unsafe { nil } || m.aux_h2d_cap_ring[slot] < need_bytes {
		if m.aux_h2d_pinned_ring[slot] != unsafe { nil } {
			nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(nc_stage_h2d_grow)')!
			cuda.free_host_pinned(m.aux_h2d_pinned_ring[slot])
			m.aux_h2d_pinned_ring[slot] = unsafe { nil }
			m.aux_h2d_cap_ring[slot] = 0
		}
		cap_b := if need_bytes < u64(4096) { u64(4096) } else { need_bytes }
		m.aux_h2d_pinned_ring[slot] = cuda.malloc_host_pinned(cap_b)!
		m.aux_h2d_cap_ring[slot] = cap_b
	}
	return slot
}

fn (mut m Qwen4ExpModel) nc_stage_h2d_commit(slot int, dst voidptr, bytes u64, stream cuda.Stream) ! {
	nc_check(cuda.memcpy_async(dst, m.aux_h2d_pinned_ring[slot], bytes,
		cuda.cuda_memcpy_host_to_device, stream), 'memcpy_async(nc_stage_h2d)')!
	if m.aux_h2d_ev_ring[slot] != unsafe { nil } {
		nc_check(cuda.event_record(m.aux_h2d_ev_ring[slot], stream), 'event_record(nc_stage_h2d)')!
		m.aux_h2d_armed_ring[slot] = true
	}
}

fn (mut m Qwen4ExpModel) nc_stage_h2d_async(dst voidptr, src voidptr, bytes u64, stream cuda.Stream) ! {
	if bytes == 0 || dst == unsafe { nil } || src == unsafe { nil } {
		return
	}
	slot := m.nc_stage_h2d_slot(bytes, stream)!
	unsafe { C.memcpy(m.aux_h2d_pinned_ring[slot], src, bytes) }
	m.nc_stage_h2d_commit(slot, dst, bytes, stream)!
}

fn (mut m Qwen4ExpModel) apply_nc_penalty_slice(d_row_logits &f32, vocab int, hist []u32, rep_pen f32, freq_pen f32, pres_pen f32, stream cuda.Stream) ! {
	if hist.len == 0 {
		return
	}
	need_hist_b := u64(hist.len) * 4
	if m.d_history == unsafe { nil } || m.d_history_cap < need_hist_b {
		cap_h := if need_hist_b < u64(16384) { u64(16384) } else { need_hist_b }
		mut new_h := cuda.malloc_device(cap_h)!
		defer {
			if new_h != unsafe { nil } {
				m.invalidate_nc_graphs_before_free('apply_nc_penalty_slice_hist_rollback') or {
					m.graph_runner.invalidate_captured()
				}
				cuda.free_device(new_h)
			}
		}
		if m.d_history != unsafe { nil } {
			nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(nc_hist_grow)')!
			m.invalidate_nc_graphs_before_free('apply_nc_penalty_slice_hist')!
			cuda.free_device(voidptr(m.d_history))
		}
		m.d_history = unsafe { &i32(new_h) }
		m.d_history_cap = cap_h
		new_h = unsafe { nil }
	}
	if m.d_hist_lens == unsafe { nil } || m.d_hist_lens_cap < u64(4) {
		mut new_l := cuda.malloc_device(u64(256))!
		defer {
			if new_l != unsafe { nil } {
				m.invalidate_nc_graphs_before_free('apply_nc_penalty_slice_hist_lens_rollback') or {
					m.graph_runner.invalidate_captured()
				}
				cuda.free_device(new_l)
			}
		}
		if m.d_hist_lens != unsafe { nil } {
			nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(nc_hist_lens_grow)')!
			m.invalidate_nc_graphs_before_free('apply_nc_penalty_slice_hist_lens')!
			cuda.free_device(voidptr(m.d_hist_lens))
		}
		m.d_hist_lens = unsafe { &i32(new_l) }
		m.d_hist_lens_cap = u64(256)
		new_l = unsafe { nil }
	}
	// Write token ids directly into the pinned staging slot to skip an extra copy.
	hist_slot := m.nc_stage_h2d_slot(need_hist_b, stream)!
	mut p_hist := unsafe { &i32(m.aux_h2d_pinned_ring[hist_slot]) }
	for i, tok in hist {
		unsafe {
			p_hist[i] = i32(tok)
		}
	}
	m.nc_stage_h2d_commit(hist_slot, voidptr(m.d_history), need_hist_b, stream)!
	h_len := i32(hist.len)
	m.nc_stage_h2d_async(voidptr(m.d_hist_lens), voidptr(&h_len), 4, stream)!
	nc_check(cuda.apply_penalties_f32(d_row_logits, m.d_history, m.d_hist_lens, 1, i32(vocab),
		i32(hist.len), rep_pen, freq_pen, pres_pen, stream), 'apply_penalties_f32(nc)')!
}

fn (mut m Qwen4ExpModel) apply_nc_row_modifiers_f32(d_row_logits &f32, vocab int, batch &ForwardBatch, global_row int, stream cuda.Stream) ! {
	bm_words := (vocab + 31) / 32
	if bm_words > 0 && batch.token_bitmask.len >= bm_words {
		bm_rows := batch.token_bitmask.len / bm_words
		if global_row >= 0 && global_row < bm_rows {
			bm_bytes := u64(bm_words) * 4
			m.ensure_nc_bitmask_buf(bm_bytes, stream)!
			bm_src := unsafe { voidptr(&batch.token_bitmask[global_row * bm_words]) }
			m.nc_stage_h2d_async(voidptr(m.d_bitmask), bm_src, bm_bytes, stream)!
			nc_check(cuda.apply_token_bitmask_f32(d_row_logits, m.d_bitmask, i32(vocab), 1, stream),
				'apply_token_bitmask_f32(nc)')!
		}
	}
	if batch.logit_bias.len > 0 {
		mut valid_n := 0
		for tok_id, bias in batch.logit_bias {
			if tok_id >= 0 && tok_id < vocab && bias != 0.0 {
				valid_n++
			}
		}
		if valid_n > 0 {
			m.ensure_nc_logit_bias_buf(valid_n, stream)!
			bias_bytes := u64(valid_n) * 4
			ids_slot := m.nc_stage_h2d_slot(bias_bytes, stream)!
			deltas_slot := m.nc_stage_h2d_slot(bias_bytes, stream)!
			mut p_ids := unsafe { &i32(m.aux_h2d_pinned_ring[ids_slot]) }
			mut p_deltas := unsafe { &f32(m.aux_h2d_pinned_ring[deltas_slot]) }
			mut bi := 0
			for tok_id, bias in batch.logit_bias {
				if tok_id >= 0 && tok_id < vocab && bias != 0.0 {
					unsafe {
						p_ids[bi] = i32(tok_id)
						p_deltas[bi] = bias
					}
					bi++
				}
			}
			m.nc_stage_h2d_commit(ids_slot, voidptr(m.logit_bias_d_ids), bias_bytes, stream)!
			m.nc_stage_h2d_commit(deltas_slot, voidptr(m.logit_bias_d_deltas), bias_bytes, stream)!
			nc_check(cuda.apply_logit_bias_f32(d_row_logits, m.logit_bias_d_ids,
				m.logit_bias_d_deltas, valid_n, vocab, stream), 'apply_logit_bias_f32(nc)')!
		}
	}
	_, _, _, _, rep_pen, freq_pen, pres_pen, base_hist, base_gen_hist, _ := nc_row_effective_sampler(batch, global_row)
	hist := if rep_pen > 0.0 && rep_pen != 1.0 {
		nc_append_verify_draft_u32(base_hist, batch, global_row)
	} else {
		base_hist
	}
	fg_base := if base_gen_hist.len > 0 { base_gen_hist } else { base_hist }
	fg_hist := if freq_pen != 0.0 || pres_pen != 0.0 {
		nc_append_verify_draft_u32(fg_base, batch, global_row)
	} else {
		[]u32{}
	}
	need_rep := rep_pen > 0.0 && rep_pen != 1.0 && hist.len > 0
	need_fg := (freq_pen != 0.0 || pres_pen != 0.0) && fg_hist.len > 0
	if need_rep && need_fg && base_gen_hist.len > 0 {
		m.apply_nc_penalty_slice(d_row_logits, vocab, hist, rep_pen, f32(0.0), f32(0.0), stream)!
		m.apply_nc_penalty_slice(d_row_logits, vocab, fg_hist, f32(1.0), freq_pen, pres_pen, stream)!
	} else if need_rep && need_fg {
		m.apply_nc_penalty_slice(d_row_logits, vocab, hist, rep_pen, freq_pen, pres_pen, stream)!
	} else if need_rep {
		m.apply_nc_penalty_slice(d_row_logits, vocab, hist, rep_pen, f32(0.0), f32(0.0), stream)!
	} else if need_fg {
		m.apply_nc_penalty_slice(d_row_logits, vocab, fg_hist, f32(1.0), freq_pen, pres_pen, stream)!
	}
}

fn (mut m Qwen4ExpModel) sample_nemochonk_f16_row_with_full_logits(src_f16 voidptr, vocab int, batch &ForwardBatch, global_row int, d_out &i32, d_lp &f32, mut out_logits []f32, out_offset int, stream cuda.Stream) ! {
	nc_check(cuda.cast_f16_to_f32(src_f16, m.nc.logits_f32_buf, i32(vocab), stream),
		'cast_f16_to_f32(full_logits)')!
	m.apply_nc_row_modifiers_f32(m.nc.logits_f32_buf, vocab, batch, global_row, stream)!
	temp, top_k, top_p, min_p, _, _, _, _, _, seed := nc_row_effective_sampler(batch, global_row)
	if out_offset + vocab <= out_logits.len {
		nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(full_logits_copy)')!
		dst_host := unsafe { voidptr(&out_logits[out_offset]) }
		nc_check(cuda.memcpy_sync(dst_host, voidptr(m.nc.logits_f32_buf), u64(vocab) * 4,
			cuda.cuda_memcpy_device_to_host), 'memcpy_sync(full_logits)')!
	}
	if temp > 0.0 && min_p > 0.0 {
		inv_temp := if temp > 1e-6 { f32(1.0) / temp } else { f32(1.0) }
		nc_check(cuda.min_p_filter_f32(m.nc.logits_f32_buf, i32(vocab), 1, min_p, inv_temp, stream),
			'min_p_filter_f32(nc)')!
	}
	eff_seed := if temp <= 0.0 { u64(0) } else { seed }
	nc_check(cuda.sample_top_k_p(m.nc.logits_f32_buf, unsafe { nil }, unsafe { nil }, d_out,
		d_lp, 1, i32(vocab), 0, temp, i32(top_k), top_p, f32(1.0), f32(0.0), f32(0.0),
		eff_seed, stream), 'sample_top_k_p(full_logits)')!
}

fn (mut m Qwen4ExpModel) ensure_nc_leviathan_bufs(stream cuda.Stream) ! {
	mut new_draft := unsafe { nil }
	mut new_acc := unsafe { nil }
	mut committed := false
	defer {
		if !committed {
			m.invalidate_nc_graphs_before_free('ensure_nc_leviathan_bufs_rollback') or {
				m.graph_runner.invalidate_captured()
			}
			if new_acc != unsafe { nil } {
				cuda.free_device(new_acc)
			}
			if new_draft != unsafe { nil } {
				cuda.free_device(new_draft)
			}
		}
	}
	cap_d := 32
	if m.d_lev_draft == unsafe { nil } || m.lev_draft_cap < 1 {
		if m.d_lev_draft != unsafe { nil } {
			nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(nc_lev_draft_grow)')!
			m.invalidate_nc_graphs_before_free('ensure_nc_leviathan_bufs')!
			cuda.free_device(voidptr(m.d_lev_draft))
			m.d_lev_draft = unsafe { nil }
			m.lev_draft_cap = 0
		}
		new_draft = cuda.malloc_device(u64(cap_d) * 4)!
	}
	if m.d_lev_acc == unsafe { nil } {
		new_acc = cuda.malloc_device(16)!
	}
	if new_draft != unsafe { nil } {
		m.d_lev_draft = unsafe { &i32(new_draft) }
		m.lev_draft_cap = cap_d
	}
	if new_acc != unsafe { nil } {
		m.d_lev_acc = unsafe { &i32(new_acc) }
	}
	committed = true
}

fn (m &Qwen4ExpModel) can_nc_leviathan_verify(rows int, batch &ForwardBatch, seed_offset int, d_lp &f32) bool {
	return m.cfg.spec_leviathan_enabled && !batch.is_prefill && seed_offset == 0
		&& batch.row_samplers.len == 0 && batch.verify_draft_tokens.len > 0
		&& rows == batch.verify_draft_tokens.len + 1 && batch.temperature > 0.0
		&& d_lp == unsafe { nil } && cuda.is_cuda_enabled()
		&& m.nc.logits_f32_buf != unsafe { nil }
}

// sample_nemochonk_leviathan_to performs exact row-by-row Leviathan speculative
// acceptance for a Dirac drafter q(d_i)=1 using spec_leviathan_accept_f32 and
// samples the exact residual/bonus token into d_out[accepted].
fn (mut m Qwen4ExpModel) sample_nemochonk_leviathan_to(rows int, vocab int, batch &ForwardBatch, d_out &i32, stream cuda.Stream) !NcSampleMeta {
	m.ensure_nc_leviathan_bufs(stream)!
	d_len := batch.verify_draft_tokens.len
	mut accepted := 0
	for r := 0; r < d_len; r++ {
		src_f16 := unsafe { voidptr(u64(m.nc.logits_f16_buf) + u64(r) * u64(vocab) * 2) }
		nc_check(cuda.cast_f16_to_f32(src_f16, m.nc.logits_f32_buf, i32(vocab), stream),
			'cast_f16_to_f32(nc_lev)')!
		m.apply_nc_row_modifiers_f32(m.nc.logits_f32_buf, vocab, batch, r, stream)!
		temp, top_k, top_p, min_p, _, _, _, _, _, seed := nc_row_effective_sampler(batch, r)
		if temp > 0.0 && min_p > 0.0 {
			inv_temp := if temp > 1e-6 { f32(1.0) / temp } else { f32(1.0) }
			nc_check(cuda.min_p_filter_f32(m.nc.logits_f32_buf, i32(vocab), 1, min_p, inv_temp, stream),
				'min_p_filter_f32(nc_lev)')!
		}
		if top_k > 0 || (top_p > 0.0 && top_p < 1.0) {
			nc_check(cuda.top_k_p_filter_f32(m.nc.logits_f32_buf, i32(vocab), 1, temp, i32(top_k),
				top_p, stream), 'top_k_p_filter_f32(nc_lev)')!
		}
		draft_tok := batch.verify_draft_tokens[r]
		m.nc_stage_h2d_async(voidptr(m.d_lev_draft), voidptr(&draft_tok), 4, stream)!
		nc_check(cuda.spec_leviathan_accept_f32(m.d_lev_acc, m.nc.logits_f32_buf, m.d_lev_draft,
			1, i32(vocab), temp, seed ^ u64(r), stream), 'spec_leviathan_accept_f32(nc)')!
		nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(nc_lev_accept)')!
		mut acc_host := i32(0)
		nc_check(cuda.memcpy_sync(voidptr(&acc_host), voidptr(m.d_lev_acc), 4,
			cuda.cuda_memcpy_device_to_host), 'memcpy_sync(nc_lev_acc)')!
		dst_tok := unsafe { &i32(u64(d_out) + u64(r) * 4) }
		if acc_host == 1 {
			m.nc_stage_h2d_async(voidptr(dst_tok), voidptr(&draft_tok), 4, stream)!
			accepted = r + 1
			continue
		}
		bonus_seed := seed ^ u64(0x9E3779B97F4A7C15)
		nc_check(cuda.sample_top_k_p(m.nc.logits_f32_buf, unsafe { nil }, unsafe { nil }, dst_tok,
			unsafe { nil }, 1, i32(vocab), 0, temp, 0, f32(1.0), f32(1.0), f32(0.0), f32(0.0),
			bonus_seed, stream), 'sample_top_k_p(nc_lev_residual)')!
		if r + 1 < rows {
			tail_ptr := unsafe { voidptr(u64(d_out) + u64(r + 1) * 4) }
			nc_check(cuda.memset_async(tail_ptr, 0xff, u64(rows - (r + 1)) * 4, stream),
				'memset_async(nc_lev_tail)')!
		}
		nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(nc_lev_residual)')!
		mut bonus_host := i32(0)
		nc_check(cuda.memcpy_sync(voidptr(&bonus_host), voidptr(dst_tok), 4,
			cuda.cuda_memcpy_device_to_host), 'memcpy_sync(nc_lev_bonus)')!
		return NcSampleMeta{
			leviathan_used:     true
			leviathan_accepted: accepted
			leviathan_bonus:    bonus_host
		}
	}
	bonus_row := d_len
	src_f16 := unsafe { voidptr(u64(m.nc.logits_f16_buf) + u64(bonus_row) * u64(vocab) * 2) }
	dst_tok := unsafe { &i32(u64(d_out) + u64(bonus_row) * 4) }
	nc_check(cuda.cast_f16_to_f32(src_f16, m.nc.logits_f32_buf, i32(vocab), stream),
		'cast_f16_to_f32(nc_lev_bonus)')!
	m.apply_nc_row_modifiers_f32(m.nc.logits_f32_buf, vocab, batch, bonus_row, stream)!
	temp, top_k, top_p, min_p, _, _, _, _, _, seed := nc_row_effective_sampler(batch, bonus_row)
	if temp > 0.0 && min_p > 0.0 {
		inv_temp := if temp > 1e-6 { f32(1.0) / temp } else { f32(1.0) }
		nc_check(cuda.min_p_filter_f32(m.nc.logits_f32_buf, i32(vocab), 1, min_p, inv_temp, stream),
			'min_p_filter_f32(nc_lev_bonus)')!
	}
	bonus_seed := seed ^ u64(0x9E3779B97F4A7C15)
	nc_check(cuda.sample_top_k_p(m.nc.logits_f32_buf, unsafe { nil }, unsafe { nil }, dst_tok,
		unsafe { nil }, 1, i32(vocab), 0, temp, i32(top_k), top_p, f32(1.0), f32(0.0), f32(0.0),
		bonus_seed, stream), 'sample_top_k_p(nc_lev_bonus)')!
	nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(nc_lev_bonus)')!
	mut bonus_host := i32(0)
	nc_check(cuda.memcpy_sync(voidptr(&bonus_host), voidptr(dst_tok), 4,
		cuda.cuda_memcpy_device_to_host), 'memcpy_sync(nc_lev_bonus_all)')!
	return NcSampleMeta{
		leviathan_used:     true
		leviathan_accepted: d_len
		leviathan_bonus:    bonus_host
	}
}

fn (mut m Qwen4ExpModel) sample_nemochonk_logits_gpu_to(rows int, vocab int, batch &ForwardBatch, d_out &i32, d_lp &f32, seed_offset int, stream cuda.Stream) ! {
	if rows <= 0 {
		return
	}
	if m.can_nc_leviathan_verify(rows, batch, seed_offset, d_lp) {
		_ = m.sample_nemochonk_leviathan_to(rows, vocab, batch, d_out, stream)!
		return
	}
	mut any_mod := false
	for r := 0; r < rows; r++ {
		if nc_row_has_modifiers(batch, vocab, seed_offset + r) {
			any_mod = true
			break
		}
	}
	if !any_mod && d_lp == unsafe { nil } {
		mut all_greedy := true
		for r := 0; r < rows; r++ {
			eff_temp, _, _, _, _, _, _, _, _, _ := nc_row_effective_sampler(batch, seed_offset + r)
			if !(eff_temp <= 0.0) {
				all_greedy = false
				break
			}
		}
		if all_greedy {
			nc_check(cuda.argmax_f16_rows(m.nc.logits_f16_buf, d_out, i32(rows), i32(vocab), stream),
				'argmax_f16_rows')!
			return
		}
	}
	if !any_mod && d_lp == unsafe { nil } {
		mut all_raw_f16 := true
		for r := 0; r < rows; r++ {
			eff_temp, eff_top_k, _, _, _, _, _, _, _, _ := nc_row_effective_sampler(batch, seed_offset + r)
			if eff_temp > 0.0 && (eff_top_k < 1 || eff_top_k > 32) {
				all_raw_f16 = false
				break
			}
		}
		if all_raw_f16 {
			for r := 0; r < rows; r++ {
				global_row := seed_offset + r
				eff_temp, eff_top_k, eff_top_p, _, _, _, _, _, _, eff_seed := nc_row_effective_sampler(batch, global_row)
				src_f16 := unsafe { voidptr(u64(m.nc.logits_f16_buf) + u64(r) * u64(vocab) * 2) }
				dst_tok := unsafe { &i32(u64(d_out) + u64(r) * 4) }
				nc_check(cuda.sample_top_k_p_raw_f16(src_f16, i32(vocab), eff_temp,
					i32(eff_top_k), eff_top_p, eff_seed, dst_tok, stream),
					'sample_top_k_p_raw_f16')!
			}
			return
		}
	}
	for r := 0; r < rows; r++ {
		global_row := seed_offset + r
		src_f16 := unsafe { voidptr(u64(m.nc.logits_f16_buf) + u64(r) * u64(vocab) * 2) }
		dst_tok := unsafe { &i32(u64(d_out) + u64(r) * 4) }
		dst_lp := if d_lp != unsafe { nil } {
			unsafe { &f32(u64(d_lp) + u64(r) * 4) }
		} else {
			unsafe { &f32(nil) }
		}
		nc_check(cuda.cast_f16_to_f32(src_f16, m.nc.logits_f32_buf, i32(vocab), stream),
			'cast_f16_to_f32(sample)')!
		m.apply_nc_row_modifiers_f32(m.nc.logits_f32_buf, vocab, batch, global_row, stream)!
		temp, top_k, top_p, min_p, _, _, _, _, _, seed := nc_row_effective_sampler(batch, global_row)
		if temp > 0.0 && min_p > 0.0 {
			inv_temp := if temp > 1e-6 { f32(1.0) / temp } else { f32(1.0) }
			nc_check(cuda.min_p_filter_f32(m.nc.logits_f32_buf, i32(vocab), 1, min_p, inv_temp, stream),
				'min_p_filter_f32(nc)')!
		}
		eff_seed := if temp <= 0.0 { u64(0) } else { seed }
		nc_check(cuda.sample_top_k_p(m.nc.logits_f32_buf, unsafe { nil }, unsafe { nil }, dst_tok,
			dst_lp, 1, i32(vocab), 0, temp, i32(top_k), top_p, f32(1.0), f32(0.0), f32(0.0),
			eff_seed, stream), 'sample_top_k_p')!
	}
}

fn (mut m Qwen4ExpModel) sample_nemochonk_logits_gpu(rows int, vocab int, batch &ForwardBatch, stream cuda.Stream) ! {
	m.sample_nemochonk_logits_gpu_to(rows, vocab, batch, m.nc.d_token_ids, unsafe { nil }, 0, stream)!
}
