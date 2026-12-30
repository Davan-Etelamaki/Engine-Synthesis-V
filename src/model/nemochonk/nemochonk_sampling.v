// NemoChonk per-row logit modifiers (bitmask, bias, penalties) and GPU sampling.
module nemochonk

import cuda
import model.adapters
import model.qwen4.infra
import math
import sys

pub struct BoundedMixtureBiasConfig {
pub:
	cand_id     int = -1
	alpha       f32
	stop_tokens []i32
}

pub struct BoundedMixtureBiasStats {
pub:
	skipped    bool
	delta_z    f64
	entropy_h  f64
	top1_logit f32
	top2_logit f32
	p_stop     f64
}

// bounded_mixture_softplus_f64 evaluates log(1 + exp(d)) without overflow/underflow.
pub fn bounded_mixture_softplus_f64(d f64) f64 {
	if d > 40.0 {
		return d
	}
	if d < -40.0 {
		return math.exp(d)
	}
	return math.log1p(math.exp(d))
}

fn bias_is_finite_f64(v f64) bool {
	return !math.is_nan(v) && !math.is_inf(v, 0)
}

fn bias_is_stop_id(tok_id int, stop_tokens []i32) bool {
	for s in stop_tokens {
		if int(s) == tok_id {
			return true
		}
	}
	return false
}

// apply_bounded_mixture_bias_f32 applies the closed-form bounded-mixture logit
// bias to post-temperature logits z = z_raw / T in place at cand_id only.
// Fail-closed no-op (logits left bit-identical, skipped=true) when cand_id is
// masked (bit == 0), in stop_tokens, or non-finite.
pub fn apply_bounded_mixture_bias_f32(mut logits []f32, cand_id int, alpha f32, token_bitmask []u32, stop_tokens []i32) !BoundedMixtureBiasStats {
	vocab := logits.len
	if vocab <= 0 {
		return error('bounded_mixture_bias: vocab must be > 0')
	}
	if cand_id < 0 || cand_id >= vocab {
		return error('bounded_mixture_bias: cand_id ${cand_id} out of range [0, ${vocab})')
	}
	alpha_d := f64(alpha)
	if !bias_is_finite_f64(alpha_d) || !(alpha > 0.0 && alpha < 1.0) {
		return error('bounded_mixture_bias: alpha must be finite in (0, 1)')
	}
	bm_words := (vocab + 31) / 32
	if token_bitmask.len > 0 && token_bitmask.len < bm_words {
		return error('bounded_mixture_bias: token_bitmask length ${token_bitmask.len} < required ${bm_words}')
	}

	mut m := math.inf(-1)
	mut s_exp := 0.0
	mut s_dz := 0.0
	mut s_stop := 0.0
	mut top1 := f32(math.inf(-1))
	mut top2 := f32(math.inf(-1))
	for i := 0; i < vocab; i++ {
		if token_bitmask.len > 0 {
			word := token_bitmask[i >> 5]
			if ((word >> u32(i & 31)) & u32(1)) == 0 {
				continue
			}
		}
		zf := logits[i]
		z := f64(zf)
		if !bias_is_finite_f64(z) {
			continue
		}
		is_stop := bias_is_stop_id(i, stop_tokens)
		if s_exp == 0.0 {
			m = z
			s_exp = 1.0
			s_dz = 0.0
			s_stop = if is_stop { 1.0 } else { 0.0 }
			top1 = zf
			top2 = f32(math.inf(-1))
		} else if z > m {
			d_prev := m - z
			r := math.exp(d_prev)
			s_dz = (s_dz + d_prev * s_exp) * r
			s_exp = s_exp * r + 1.0
			s_stop = s_stop * r + if is_stop { 1.0 } else { 0.0 }
			m = z
			top2 = top1
			top1 = zf
		} else {
			d_cur := z - m
			e := math.exp(d_cur)
			s_exp += e
			s_dz += d_cur * e
			if is_stop {
				s_stop += e
			}
			if zf > top2 {
				top2 = zf
			}
		}
	}

	valid_sum := s_exp > 0.0 && bias_is_finite_f64(s_exp) && bias_is_finite_f64(m)
	mut entropy_h := 0.0
	mut p_stop := 0.0
	if valid_sum {
		entropy_h = math.log(s_exp) - (s_dz / s_exp)
		if entropy_h < 0.0 {
			entropy_h = 0.0
		}
		p_stop = s_stop / s_exp
	}

	cand_masked := token_bitmask.len > 0 && ((token_bitmask[cand_id >> 5] >> u32(cand_id & 31)) & u32(1)) == 0
	cand_stop := bias_is_stop_id(cand_id, stop_tokens)
	z_cand := logits[cand_id]
	if cand_masked || cand_stop || !bias_is_finite_f64(f64(z_cand)) || !valid_sum {
		return BoundedMixtureBiasStats{
			skipped:    true
			delta_z:    0.0
			entropy_h:  entropy_h
			top1_logit: top1
			top2_logit: top2
			p_stop:     p_stop
		}
	}

	log_z := m + math.log(s_exp)
	d := math.log(alpha_d / (1.0 - alpha_d)) + log_z - f64(z_cand)
	delta_z := bounded_mixture_softplus_f64(d)
	updated := f32(f64(z_cand) + delta_z)
	if !bias_is_finite_f64(delta_z) || !bias_is_finite_f64(f64(updated)) {
		return BoundedMixtureBiasStats{
			skipped:    true
			delta_z:    0.0
			entropy_h:  entropy_h
			top1_logit: top1
			top2_logit: top2
			p_stop:     p_stop
		}
	}
	logits[cand_id] = updated
	return BoundedMixtureBiasStats{
		skipped:    false
		delta_z:    delta_z
		entropy_h:  entropy_h
		top1_logit: top1
		top2_logit: top2
		p_stop:     p_stop
	}
}

fn nc_row_effective_sampler(batch &infra.ForwardBatch, global_row int) (f32, int, f32, f32, f32, f32, f32, []u32, []u32, u64) {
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

fn nc_row_draft_prefix_len(batch &infra.ForwardBatch, global_row int) int {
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

fn nc_append_verify_draft_u32(base []u32, batch &infra.ForwardBatch, global_row int) []u32 {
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

fn nc_row_has_modifiers(batch &infra.ForwardBatch, vocab int, global_row int) bool {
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

fn (mut m NemoChonkEngine) ensure_nc_bitmask_buf(need_bytes u64, stream cuda.Stream) ! {
	if m.ptrs == unsafe { nil } {
		return error('ensure_nc_bitmask_buf: ptrs not initialized')
	}
	if m.ptrs.d_bitmask == unsafe { nil } || m.ptrs.d_bitmask_cap < need_bytes {
		new_buf := cuda.malloc_device(need_bytes)!
		if m.ptrs.d_bitmask != unsafe { nil } {
			nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(nc_bitmask_grow)')!
			m.invalidate_nc_graphs_before_free('ensure_nc_bitmask_buf')!
			cuda.free_device(voidptr(m.ptrs.d_bitmask))
		}
		m.ptrs.d_bitmask = unsafe { &u32(new_buf) }
		m.ptrs.d_bitmask_cap = need_bytes
	}
}

fn (mut m NemoChonkEngine) ensure_nc_logit_bias_buf(valid_n int, stream cuda.Stream) ! {
	if m.bias == unsafe { nil } {
		return error('ensure_nc_logit_bias_buf: bias state not initialized')
	}
	if m.bias.cap < valid_n {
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
		if m.bias.ids_pinned != unsafe { nil } || m.bias.deltas_pinned != unsafe { nil }
			|| m.bias.d_ids != unsafe { nil } || m.bias.d_deltas != unsafe { nil } {
			nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(nc_logit_bias_grow)') or {
				cuda.free_device(new_d_deltas)
				cuda.free_device(new_d_ids)
				cuda.free_host_pinned(new_deltas_p)
				cuda.free_host_pinned(new_ids_p)
				return err
			}
		}
		if m.bias.d_ids != unsafe { nil } || m.bias.d_deltas != unsafe { nil } {
			m.invalidate_nc_graphs_before_free('ensure_nc_logit_bias_buf') or {
				cuda.free_device(new_d_deltas)
				cuda.free_device(new_d_ids)
				cuda.free_host_pinned(new_deltas_p)
				cuda.free_host_pinned(new_ids_p)
				return err
			}
		}
		if m.bias.ids_pinned != unsafe { nil } {
			cuda.free_host_pinned(m.bias.ids_pinned)
		}
		if m.bias.deltas_pinned != unsafe { nil } {
			cuda.free_host_pinned(m.bias.deltas_pinned)
		}
		if m.bias.d_ids != unsafe { nil } {
			cuda.free_device(voidptr(m.bias.d_ids))
		}
		if m.bias.d_deltas != unsafe { nil } {
			cuda.free_device(voidptr(m.bias.d_deltas))
		}
		m.bias.ids_pinned = new_ids_p
		m.bias.deltas_pinned = new_deltas_p
		m.bias.d_ids = unsafe { &i32(new_d_ids) }
		m.bias.d_deltas = unsafe { &f32(new_d_deltas) }
		m.bias.cap = new_cap
	}
}

// Stage host-to-device data through the pinned event-guarded ring so callers
// avoid stream_synchronize + memcpy_sync stalls on the decode/verify hot path.
fn (mut m NemoChonkEngine) nc_stage_h2d_slot(need_bytes u64, stream cuda.Stream) !int {
	if m.aux_ring == unsafe { nil } {
		return error('nc_stage_h2d_slot: aux_ring not initialized')
	}
	slot := m.aux_ring.ring_idx & 7
	m.aux_ring.ring_idx++
	if m.aux_ring.ev[slot] == unsafe { nil } {
		m.aux_ring.ev[slot] = cuda.event_create()
	}
	if m.aux_ring.armed[slot] {
		nc_check(cuda.event_synchronize(m.aux_ring.ev[slot]), 'event_synchronize(nc_stage_h2d)')!
		m.aux_ring.armed[slot] = false
		m.aux_ring.armed_stream[slot] = unsafe { nil }
	}
	if m.aux_ring.pinned[slot] == unsafe { nil } || m.aux_ring.cap[slot] < need_bytes {
		if m.aux_ring.pinned[slot] != unsafe { nil } {
			nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(nc_stage_h2d_grow)')!
			cuda.free_host_pinned(m.aux_ring.pinned[slot])
			m.aux_ring.pinned[slot] = unsafe { nil }
			m.aux_ring.cap[slot] = 0
		}
		cap_b := if need_bytes < u64(4096) { u64(4096) } else { need_bytes }
		m.aux_ring.pinned[slot] = cuda.malloc_host_pinned(cap_b)!
		m.aux_ring.cap[slot] = cap_b
	}
	return slot
}

fn (mut m NemoChonkEngine) nc_stage_h2d_commit(slot int, dst voidptr, bytes u64, stream cuda.Stream) ! {
	nc_check(cuda.memcpy_async(dst, m.aux_ring.pinned[slot], bytes,
		cuda.cuda_memcpy_host_to_device, stream), 'memcpy_async(nc_stage_h2d)')!
	if m.aux_ring.ev[slot] != unsafe { nil } {
		rc_rec := cuda.event_record(m.aux_ring.ev[slot], stream)
		if rc_rec != 0 {
			rc_fb := cuda.stream_synchronize(stream)
			if rc_fb != 0 {
				m.aux_ring.pinned[slot] = unsafe { nil }
				m.aux_ring.cap[slot] = 0
				m.aux_ring.armed[slot] = false
				m.aux_ring.armed_stream[slot] = unsafe { nil }
			}
			return error('event_record(nc_stage_h2d) failed: rc=${rc_rec} (fallback sync rc=${rc_fb})')
		}
		m.aux_ring.armed[slot] = true
		m.aux_ring.armed_stream[slot] = voidptr(stream)
	}
}

fn (mut m NemoChonkEngine) nc_stage_h2d_async(dst voidptr, src voidptr, bytes u64, stream cuda.Stream) ! {
	if bytes == 0 || dst == unsafe { nil } || src == unsafe { nil } {
		return
	}
	slot := m.nc_stage_h2d_slot(bytes, stream)!
	unsafe { sys.c_memcpy(m.aux_ring.pinned[slot], src, bytes) }
	m.nc_stage_h2d_commit(slot, dst, bytes, stream)!
}

fn (mut m NemoChonkEngine) apply_nc_penalty_slice(d_row_logits &f32, vocab int, hist []u32, rep_pen f32, freq_pen f32, pres_pen f32, stream cuda.Stream) ! {
	if hist.len == 0 {
		return
	}
	if m.ptrs == unsafe { nil } {
		return error('apply_nc_penalty_slice: ptrs not initialized')
	}
	need_hist_b := u64(hist.len) * 4
	if m.ptrs.d_history == unsafe { nil } || m.ptrs.d_history_cap < need_hist_b {
		cap_h := if need_hist_b < u64(16384) { u64(16384) } else { need_hist_b }
		mut new_h := cuda.malloc_device(cap_h)!
		defer {
			if new_h != unsafe { nil } {
				m.invalidate_nc_graphs_before_free('apply_nc_penalty_slice_hist_rollback') or {
					if m.graph_runner != unsafe { nil } {
						m.graph_runner.invalidate_captured()
					}
				}
				cuda.free_device(new_h)
			}
		}
		if m.ptrs.d_history != unsafe { nil } {
			nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(nc_hist_grow)')!
			m.invalidate_nc_graphs_before_free('apply_nc_penalty_slice_hist')!
			cuda.free_device(voidptr(m.ptrs.d_history))
		}
		m.ptrs.d_history = unsafe { &i32(new_h) }
		m.ptrs.d_history_cap = cap_h
		new_h = unsafe { nil }
	}
	if m.ptrs.d_hist_lens == unsafe { nil } || m.ptrs.d_hist_lens_cap < u64(4) {
		mut new_l := cuda.malloc_device(u64(256))!
		defer {
			if new_l != unsafe { nil } {
				m.invalidate_nc_graphs_before_free('apply_nc_penalty_slice_hist_lens_rollback') or {
					if m.graph_runner != unsafe { nil } {
						m.graph_runner.invalidate_captured()
					}
				}
				cuda.free_device(new_l)
			}
		}
		if m.ptrs.d_hist_lens != unsafe { nil } {
			nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(nc_hist_lens_grow)')!
			m.invalidate_nc_graphs_before_free('apply_nc_penalty_slice_hist_lens')!
			cuda.free_device(voidptr(m.ptrs.d_hist_lens))
		}
		m.ptrs.d_hist_lens = unsafe { &i32(new_l) }
		m.ptrs.d_hist_lens_cap = u64(256)
		new_l = unsafe { nil }
	}
	// Write token ids directly into the pinned staging slot to skip an extra copy.
	hist_slot := m.nc_stage_h2d_slot(need_hist_b, stream)!
	mut p_hist := unsafe { &i32(m.aux_ring.pinned[hist_slot]) }
	for i, tok in hist {
		unsafe {
			p_hist[i] = i32(tok)
		}
	}
	m.nc_stage_h2d_commit(hist_slot, voidptr(m.ptrs.d_history), need_hist_b, stream)!
	h_len := i32(hist.len)
	m.nc_stage_h2d_async(voidptr(m.ptrs.d_hist_lens), voidptr(&h_len), 4, stream)!
	nc_check(cuda.apply_penalties_f32(d_row_logits, m.ptrs.d_history, m.ptrs.d_hist_lens, 1, i32(vocab),
		i32(hist.len), rep_pen, freq_pen, pres_pen, stream), 'apply_penalties_f32(nc)')!
}

fn (mut m NemoChonkEngine) apply_nc_row_modifiers_f32(d_row_logits &f32, vocab int, batch &infra.ForwardBatch, global_row int, stream cuda.Stream) ! {
	bm_words := (vocab + 31) / 32
	if bm_words > 0 && batch.token_bitmask.len >= bm_words {
		bm_rows := batch.token_bitmask.len / bm_words
		if global_row >= 0 && global_row < bm_rows {
			bm_bytes := u64(bm_words) * 4
			m.ensure_nc_bitmask_buf(bm_bytes, stream)!
			bm_src := unsafe { voidptr(&batch.token_bitmask[global_row * bm_words]) }
			m.nc_stage_h2d_async(voidptr(m.ptrs.d_bitmask), bm_src, bm_bytes, stream)!
			nc_check(cuda.apply_token_bitmask_f32(d_row_logits, m.ptrs.d_bitmask, i32(vocab), 1, stream),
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
			mut p_ids := unsafe { &i32(m.aux_ring.pinned[ids_slot]) }
			mut p_deltas := unsafe { &f32(m.aux_ring.pinned[deltas_slot]) }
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
			m.nc_stage_h2d_commit(ids_slot, voidptr(m.bias.d_ids), bias_bytes, stream)!
			m.nc_stage_h2d_commit(deltas_slot, voidptr(m.bias.d_deltas), bias_bytes, stream)!
			nc_check(cuda.apply_logit_bias_f32(d_row_logits, m.bias.d_ids,
				m.bias.d_deltas, valid_n, vocab, stream), 'apply_logit_bias_f32(nc)')!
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

fn (mut m NemoChonkEngine) sample_nemochonk_f16_row_with_full_logits(src_f16 voidptr, vocab int, batch &infra.ForwardBatch, global_row int, d_out &i32, d_lp &f32, mut out_logits []f32, out_offset int, stream cuda.Stream) ! {
	nc_check(cuda.cast_f16_to_f32(src_f16, m.nc.scratch.logits_f32_buf, i32(vocab), stream),
		'cast_f16_to_f32(full_logits)')!
	m.apply_nc_row_modifiers_f32(m.nc.scratch.logits_f32_buf, vocab, batch, global_row, stream)!
	temp, top_k, top_p, min_p, _, _, _, _, _, seed := nc_row_effective_sampler(batch, global_row)
	if out_offset + vocab <= out_logits.len {
		nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(full_logits_copy)')!
		dst_host := unsafe { voidptr(&out_logits[out_offset]) }
		nc_check(cuda.memcpy_sync(dst_host, voidptr(m.nc.scratch.logits_f32_buf), u64(vocab) * 4,
			cuda.cuda_memcpy_device_to_host), 'memcpy_sync(full_logits)')!
	}
	if temp > 0.0 && min_p > 0.0 {
		inv_temp := if temp > 1e-6 { f32(1.0) / temp } else { f32(1.0) }
		nc_check(cuda.min_p_filter_f32(m.nc.scratch.logits_f32_buf, i32(vocab), 1, min_p, inv_temp, stream),
			'min_p_filter_f32(nc)')!
	}
	eff_seed := if temp <= 0.0 { u64(0) } else { seed }
	nc_check(cuda.sample_top_k_p(m.nc.scratch.logits_f32_buf, unsafe { nil }, unsafe { nil }, d_out,
		d_lp, 1, i32(vocab), 0, temp, i32(top_k), top_p, f32(1.0), f32(0.0), f32(0.0),
		eff_seed, stream), 'sample_top_k_p(full_logits)')!
}

fn (mut m NemoChonkEngine) ensure_nc_leviathan_bufs(stream cuda.Stream) ! {
	if m.ptrs == unsafe { nil } {
		return error('ensure_nc_leviathan_bufs: ptrs not initialized')
	}
	mut new_draft := unsafe { nil }
	mut new_acc := unsafe { nil }
	mut committed := false
	defer {
		if !committed {
			m.invalidate_nc_graphs_before_free('ensure_nc_leviathan_bufs_rollback') or {
				if m.graph_runner != unsafe { nil } {
					m.graph_runner.invalidate_captured()
				}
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
	if m.ptrs.d_lev_draft == unsafe { nil } || m.ptrs.lev_draft_cap < 1 {
		if m.ptrs.d_lev_draft != unsafe { nil } {
			nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(nc_lev_draft_grow)')!
			m.invalidate_nc_graphs_before_free('ensure_nc_leviathan_bufs')!
			cuda.free_device(voidptr(m.ptrs.d_lev_draft))
			m.ptrs.d_lev_draft = unsafe { nil }
			m.ptrs.lev_draft_cap = 0
		}
		new_draft = cuda.malloc_device(u64(cap_d) * 4)!
	}
	if m.ptrs.d_lev_acc == unsafe { nil } {
		new_acc = cuda.malloc_device(16)!
	}
	if new_draft != unsafe { nil } {
		m.ptrs.d_lev_draft = unsafe { &i32(new_draft) }
		m.ptrs.lev_draft_cap = cap_d
	}
	if new_acc != unsafe { nil } {
		m.ptrs.d_lev_acc = unsafe { &i32(new_acc) }
	}
	committed = true
}

fn (m &NemoChonkEngine) can_nc_leviathan_verify(rows int, batch &infra.ForwardBatch, seed_offset int, d_lp &f32) bool {
	return m.cfg.spec_leviathan_enabled && !batch.is_prefill && seed_offset == 0
		&& batch.row_samplers.len == 0 && batch.verify_draft_tokens.len > 0
		&& rows == batch.verify_draft_tokens.len + 1 && batch.temperature > 0.0
		&& d_lp == unsafe { nil } && cuda.is_cuda_enabled()
		&& m.nc.scratch.logits_f32_buf != unsafe { nil }
}

// sample_nemochonk_leviathan_to performs exact row-by-row Leviathan speculative
// acceptance for a Dirac drafter q(d_i)=1 using spec_leviathan_accept_f32 and
// samples the exact residual/bonus token into d_out[accepted].
fn (mut m NemoChonkEngine) sample_nemochonk_leviathan_to(rows int, vocab int, batch &infra.ForwardBatch, d_out &i32, stream cuda.Stream) !NcSampleMeta {
	m.ensure_nc_leviathan_bufs(stream)!
	d_len := batch.verify_draft_tokens.len
	mut accepted := 0
	for r := 0; r < d_len; r++ {
		src_f16 := unsafe { voidptr(u64(m.nc.scratch.logits_f16_buf) + u64(r) * u64(vocab) * 2) }
		nc_check(cuda.cast_f16_to_f32(src_f16, m.nc.scratch.logits_f32_buf, i32(vocab), stream),
			'cast_f16_to_f32(nc_lev)')!
		m.apply_nc_row_modifiers_f32(m.nc.scratch.logits_f32_buf, vocab, batch, r, stream)!
		temp, top_k, top_p, min_p, _, _, _, _, _, seed := nc_row_effective_sampler(batch, r)
		if temp > 0.0 && min_p > 0.0 {
			inv_temp := if temp > 1e-6 { f32(1.0) / temp } else { f32(1.0) }
			nc_check(cuda.min_p_filter_f32(m.nc.scratch.logits_f32_buf, i32(vocab), 1, min_p, inv_temp, stream),
				'min_p_filter_f32(nc_lev)')!
		}
		if top_k > 0 || (top_p > 0.0 && top_p < 1.0) {
			nc_check(cuda.top_k_p_filter_f32(m.nc.scratch.logits_f32_buf, i32(vocab), 1, temp, i32(top_k),
				top_p, stream), 'top_k_p_filter_f32(nc_lev)')!
		}
		draft_tok := batch.verify_draft_tokens[r]
		m.nc_stage_h2d_async(voidptr(m.ptrs.d_lev_draft), voidptr(&draft_tok), 4, stream)!
		nc_check(cuda.spec_leviathan_accept_f32(m.ptrs.d_lev_acc, m.nc.scratch.logits_f32_buf, m.ptrs.d_lev_draft,
			1, i32(vocab), temp, seed ^ u64(r), stream), 'spec_leviathan_accept_f32(nc)')!
		nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(nc_lev_accept)')!
		mut acc_host := i32(0)
		nc_check(cuda.memcpy_sync(voidptr(&acc_host), voidptr(m.ptrs.d_lev_acc), 4,
			cuda.cuda_memcpy_device_to_host), 'memcpy_sync(nc_lev_acc)')!
		dst_tok := unsafe { &i32(u64(d_out) + u64(r) * 4) }
		if acc_host == 1 {
			m.nc_stage_h2d_async(voidptr(dst_tok), voidptr(&draft_tok), 4, stream)!
			accepted = r + 1
			continue
		}
		bonus_seed := seed ^ u64(0x9E3779B97F4A7C15)
		nc_check(cuda.sample_top_k_p(m.nc.scratch.logits_f32_buf, unsafe { nil }, unsafe { nil }, dst_tok,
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
		if bonus_host < 0 {
			return error('sample_nemochonk_leviathan_to: invalid bonus sentinel token ${bonus_host} (all-NaN logits at row ${r})')
		}
		return NcSampleMeta{
			leviathan_used:     true
			leviathan_accepted: accepted
			leviathan_bonus:    bonus_host
		}
	}
	bonus_row := d_len
	src_f16 := unsafe { voidptr(u64(m.nc.scratch.logits_f16_buf) + u64(bonus_row) * u64(vocab) * 2) }
	dst_tok := unsafe { &i32(u64(d_out) + u64(bonus_row) * 4) }
	nc_check(cuda.cast_f16_to_f32(src_f16, m.nc.scratch.logits_f32_buf, i32(vocab), stream),
		'cast_f16_to_f32(nc_lev_bonus)')!
	m.apply_nc_row_modifiers_f32(m.nc.scratch.logits_f32_buf, vocab, batch, bonus_row, stream)!
	temp, top_k, top_p, min_p, _, _, _, _, _, seed := nc_row_effective_sampler(batch, bonus_row)
	if temp > 0.0 && min_p > 0.0 {
		inv_temp := if temp > 1e-6 { f32(1.0) / temp } else { f32(1.0) }
		nc_check(cuda.min_p_filter_f32(m.nc.scratch.logits_f32_buf, i32(vocab), 1, min_p, inv_temp, stream),
			'min_p_filter_f32(nc_lev_bonus)')!
	}
	bonus_seed := seed ^ u64(0x9E3779B97F4A7C15)
	nc_check(cuda.sample_top_k_p(m.nc.scratch.logits_f32_buf, unsafe { nil }, unsafe { nil }, dst_tok,
		unsafe { nil }, 1, i32(vocab), 0, temp, i32(top_k), top_p, f32(1.0), f32(0.0), f32(0.0),
		bonus_seed, stream), 'sample_top_k_p(nc_lev_bonus)')!
	nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(nc_lev_bonus)')!
	mut bonus_host := i32(0)
	nc_check(cuda.memcpy_sync(voidptr(&bonus_host), voidptr(dst_tok), 4,
		cuda.cuda_memcpy_device_to_host), 'memcpy_sync(nc_lev_bonus_all)')!
	if bonus_host < 0 {
		return error('sample_nemochonk_leviathan_to: invalid bonus sentinel token ${bonus_host} (all-NaN logits at row ${bonus_row})')
	}
	return NcSampleMeta{
		leviathan_used:     true
		leviathan_accepted: d_len
		leviathan_bonus:    bonus_host
	}
}

fn (mut m NemoChonkEngine) sample_nemochonk_logits_gpu_biased_to(rows int, vocab int, batch &infra.ForwardBatch, bias_cfg &BoundedMixtureBiasConfig, d_token_bitmask &u32, d_stop_tokens &i32, d_out_skipped &i32, d_out_stats &f32, d_out &i32, d_lp &f32, seed_offset int, stream cuda.Stream) ! {
	if rows <= 0 {
		return
	}
	bias_active := bias_cfg.cand_id >= 0 && bias_cfg.alpha > 0.0
	bm_words := (vocab + 31) / 32
	if !cuda.is_cuda_enabled() {
		if vocab <= 0 || m.nc.scratch.logits_f16_buf == unsafe { nil } || d_out == unsafe { nil } {
			return error('sample_nemochonk_logits_gpu_biased_to: CPU fallback requires vocab > 0 and non-nil host logits_f16_buf/d_out')
		}
		mut row_f32 := []f32{len: vocab}
		empty_bm := []u32{}
		for r := 0; r < rows; r++ {
			global_row := seed_offset + r
			temp, _, _, _, _, _, _, _, _, _ := nc_row_effective_sampler(batch, global_row)
			src_f16 := unsafe { &u16(u64(m.nc.scratch.logits_f16_buf) + u64(r) * u64(vocab) * 2) }
			for v := 0; v < vocab; v++ {
				row_f32[v] = adapters.f16_u16_to_f32(unsafe { src_f16[v] })
			}
			if bias_active {
				if temp != 1.0 {
					return error('bounded_mixture_bias: CPU hook requires post-temperature logits (temp == 1.0, got ${temp})')
				}
				has_row_bm := bm_words > 0 && batch.token_bitmask.len >= bm_words
					&& global_row >= 0 && global_row < (batch.token_bitmask.len / bm_words)
				row_bm := if has_row_bm {
					batch.token_bitmask[global_row * bm_words..(global_row + 1) * bm_words]
				} else {
					empty_bm
				}
				stats := apply_bounded_mixture_bias_f32(mut row_f32, bias_cfg.cand_id,
					bias_cfg.alpha, row_bm, bias_cfg.stop_tokens)!
				if d_out_skipped != unsafe { nil } {
					unsafe {
						*d_out_skipped = if stats.skipped { i32(1) } else { i32(0) }
					}
				}
				if d_out_stats != unsafe { nil } {
					unsafe {
						d_out_stats[0] = f32(stats.delta_z)
						d_out_stats[1] = f32(stats.entropy_h)
						d_out_stats[2] = stats.top1_logit
						d_out_stats[3] = stats.top2_logit
						d_out_stats[4] = f32(stats.p_stop)
					}
				}
			}
			mut best_idx := 0
			mut best_val := f32(math.inf(-1))
			mut have_best := false
			for v := 0; v < vocab; v++ {
				val := row_f32[v]
				if !math.is_nan(f64(val)) && (!have_best || val > best_val) {
					best_val = val
					best_idx = v
					have_best = true
				}
			}
			unsafe {
				d_out[r] = i32(best_idx)
			}
		}
		return
	}
	mut any_mod := bias_active
	if !any_mod {
		for r := 0; r < rows; r++ {
			if nc_row_has_modifiers(batch, vocab, seed_offset + r) {
				any_mod = true
				break
			}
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
			nc_check(cuda.argmax_f16_rows(m.nc.scratch.logits_f16_buf, d_out, i32(rows), i32(vocab), stream),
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
				src_f16 := unsafe { voidptr(u64(m.nc.scratch.logits_f16_buf) + u64(r) * u64(vocab) * 2) }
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
		src_f16 := unsafe { voidptr(u64(m.nc.scratch.logits_f16_buf) + u64(r) * u64(vocab) * 2) }
		dst_tok := unsafe { &i32(u64(d_out) + u64(r) * 4) }
		dst_lp := if d_lp != unsafe { nil } {
			unsafe { &f32(u64(d_lp) + u64(r) * 4) }
		} else {
			unsafe { &f32(nil) }
		}
		nc_check(cuda.cast_f16_to_f32(src_f16, m.nc.scratch.logits_f32_buf, i32(vocab), stream),
			'cast_f16_to_f32(sample)')!
		m.apply_nc_row_modifiers_f32(m.nc.scratch.logits_f32_buf, vocab, batch, global_row, stream)!
		temp, top_k, top_p, min_p, _, _, _, _, _, seed := nc_row_effective_sampler(batch, global_row)
		if temp > 0.0 && min_p > 0.0 {
			inv_temp := if temp > 1e-6 { f32(1.0) / temp } else { f32(1.0) }
			nc_check(cuda.min_p_filter_f32(m.nc.scratch.logits_f32_buf, i32(vocab), 1, min_p, inv_temp, stream),
				'min_p_filter_f32(nc)')!
		}
		if bias_active {
			if temp != 1.0 {
				return error('bounded_mixture_bias: GPU hook requires post-temperature logits (temp == 1.0, got ${temp})')
			}
			has_row_bm := bm_words > 0 && batch.token_bitmask.len >= bm_words
				&& global_row >= 0 && global_row < (batch.token_bitmask.len / bm_words)
			eff_bm := if d_token_bitmask != unsafe { nil } {
				d_token_bitmask
			} else if has_row_bm {
				// apply_nc_row_modifiers_f32 (:711) already staged global_row's single-row mask into m.ptrs.d_bitmask.
				m.ptrs.d_bitmask
			} else {
				unsafe { &u32(nil) }
			}
			nc_check(cuda.draft_bounded_mixture_bias_f32(m.nc.scratch.logits_f32_buf, eff_bm,
				d_stop_tokens, bias_cfg.stop_tokens.len, vocab, bias_cfg.cand_id,
				bias_cfg.alpha, d_out_skipped, d_out_stats, stream),
				'draft_bounded_mixture_bias_f32')!
		}
		eff_seed := if temp <= 0.0 { u64(0) } else { seed }
		nc_check(cuda.sample_top_k_p(m.nc.scratch.logits_f32_buf, unsafe { nil }, unsafe { nil }, dst_tok,
			dst_lp, 1, i32(vocab), 0, temp, i32(top_k), top_p, f32(1.0), f32(0.0), f32(0.0),
			eff_seed, stream), 'sample_top_k_p')!
	}
}

fn (mut m NemoChonkEngine) sample_nemochonk_logits_gpu_to(rows int, vocab int, batch &infra.ForwardBatch, d_out &i32, d_lp &f32, seed_offset int, stream cuda.Stream) ! {
	no_bias := BoundedMixtureBiasConfig{}
	m.sample_nemochonk_logits_gpu_biased_to(rows, vocab, batch, &no_bias, unsafe { &u32(nil) },
		unsafe { &i32(nil) }, unsafe { &i32(nil) }, unsafe { &f32(nil) }, d_out, d_lp,
		seed_offset, stream)!
}

fn (mut m NemoChonkEngine) sample_nemochonk_logits_gpu(rows int, vocab int, batch &infra.ForwardBatch, stream cuda.Stream) ! {
	m.sample_nemochonk_logits_gpu_to(rows, vocab, batch, m.nc.io.d_token_ids, unsafe { nil }, 0, stream)!
}
