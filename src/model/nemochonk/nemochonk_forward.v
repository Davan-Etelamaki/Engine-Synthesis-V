// NemoChonk decode/verify CUDA graph bodies and forward execution pipeline.
module nemochonk

import cuda
import math
import model.adapters
import model.qwen4.infra
import time

fn nc_verify_sample_rows(rows int, sample_last_n int) int {
	return if sample_last_n >= 2 && sample_last_n <= rows {
		sample_last_n
	} else {
		1
	}
}

fn nc_can_flush_pending_mtp(prev_sid int, sid int, valid []bool, pos []int, mtp_lens []int) bool {
	return prev_sid > 0 && sid >= 0 && sid < valid.len && valid[sid]
		&& sid < pos.len && pos[sid] == prev_sid - 1
		&& sid < mtp_lens.len && mtp_lens[sid] == prev_sid - 1
}

fn validate_nc_forward_out_tokens(out_tokens []i32, lev_meta NcSampleMeta) ! {
	mut valid_n := out_tokens.len
	if lev_meta.leviathan_used {
		if lev_meta.leviathan_accepted < 0 || lev_meta.leviathan_accepted >= out_tokens.len {
			return error('run_nemochonk_forward: invalid leviathan_accepted=${lev_meta.leviathan_accepted} for out_tokens.len=${out_tokens.len}')
		}
		if lev_meta.leviathan_bonus < 0 {
			return error('run_nemochonk_forward: invalid leviathan bonus sentinel token ${lev_meta.leviathan_bonus} (all-NaN logits at row ${lev_meta.leviathan_accepted})')
		}
		// sample_nemochonk_leviathan_to intentionally fills rejected tail slots
		// [accepted+1 .. rows-1] with 0xff (-1); validate only [0 .. accepted].
		valid_n = lev_meta.leviathan_accepted + 1
	}
	for si := 0; si < valid_n; si++ {
		ot := out_tokens[si]
		if ot < 0 {
			return error('run_nemochonk_forward: invalid argmax sentinel token ${ot} (all-NaN logits at row ${si})')
		}
	}
}

fn nc_effective_wide_residuals(n int) i32 {
	return i32(if n > 0 { n } else { 3 })
}

fn nc_is_single_verify_chunk(off int, chunk int, sample_n int) bool {
	return off == 0 && chunk == sample_n
}

// extract_batch_candidate_logits_f32 gathers cand_ids from a row-major [n_rows, vocab]
// f32 logits buffer. Fails closed on invalid dimensions, truncated logits, or OOB token IDs.
pub fn extract_batch_candidate_logits_f32(logits []f32, n_rows int, vocab int, cand_ids []u32) ![][]f32 {
	if n_rows <= 0 || vocab <= 0 {
		return error('extract_batch_candidate_logits_f32: invalid dims n_rows=${n_rows} vocab=${vocab}')
	}
	if cand_ids.len == 0 {
		return [][]f32{}
	}
	if u64(n_rows) * u64(vocab) > u64(logits.len) {
		return error('extract_batch_candidate_logits_f32: logits len ${logits.len} < n_rows=${n_rows} * vocab=${vocab}')
	}
	for tid in cand_ids {
		if u64(tid) >= u64(vocab) {
			return error('extract_batch_candidate_logits_f32: candidate token id ${tid} out of range for vocab size ${vocab}')
		}
	}
	mut out := [][]f32{len: n_rows, init: []f32{len: cand_ids.len}}
	for r := 0; r < n_rows; r++ {
		row_off := r * vocab
		for ci, tid in cand_ids {
			out[r][ci] = logits[row_off + int(tid)]
		}
	}
	return out
}

fn nc_compute_top_logprobs_f32(logits []f32, offset int, vocab int, top_n int) []infra.ModelTopLogprob {
	if top_n <= 0 || vocab <= 0 || offset < 0 || offset + vocab > logits.len {
		return []infra.ModelTopLogprob{}
	}
	k := if top_n > 20 {
		20
	} else if top_n > vocab {
		vocab
	} else {
		top_n
	}
	mut top_ids := []u32{cap: k}
	mut top_vals := []f32{cap: k}
	mut max_v := f32(-1e38)
	mut has_valid := false
	for i := 0; i < vocab; i++ {
		v := logits[offset + i]
		vf := f64(v)
		if math.is_nan(vf) || math.is_inf(vf, 0) {
			continue
		}
		if !has_valid || v > max_v {
			max_v = v
			has_valid = true
		}
		if top_vals.len < k || v > top_vals[top_vals.len - 1] {
			mut ins := top_vals.len
			for ins > 0 && v > top_vals[ins - 1] {
				ins--
			}
			if top_vals.len < k {
				top_vals << f32(0)
				top_ids << u32(0)
			}
			for j := top_vals.len - 1; j > ins; j-- {
				top_vals[j] = top_vals[j - 1]
				top_ids[j] = top_ids[j - 1]
			}
			top_vals[ins] = v
			top_ids[ins] = u32(i)
		}
	}
	if !has_valid || top_vals.len == 0 {
		return []infra.ModelTopLogprob{}
	}
	mut sum_exp := f64(0.0)
	for i := 0; i < vocab; i++ {
		v := logits[offset + i]
		vf := f64(v)
		if !math.is_nan(vf) && !math.is_inf(vf, 0) {
			sum_exp += math.exp(f64(v - max_v))
		}
	}
	lse := f64(max_v) + math.log(if sum_exp > 0.0 { sum_exp } else { 1.0 })
	mut out := []infra.ModelTopLogprob{cap: top_vals.len}
	for i := 0; i < top_vals.len; i++ {
		out << infra.ModelTopLogprob{
			token_id: top_ids[i]
			logprob:  f32(f64(top_vals[i]) - lse)
		}
	}
	return out
}

fn nc_compute_top_logprobs_f16(logits_f16 []u16, offset int, vocab int, top_n int) []infra.ModelTopLogprob {
	if top_n <= 0 || vocab <= 0 || offset < 0 || offset + vocab > logits_f16.len {
		return []infra.ModelTopLogprob{}
	}
	k := if top_n > 20 {
		20
	} else if top_n > vocab {
		vocab
	} else {
		top_n
	}
	mut top_ids := []u32{cap: k}
	mut top_vals := []f32{cap: k}
	mut max_v := f32(-1e38)
	mut has_valid := false
	for i := 0; i < vocab; i++ {
		v := adapters.f16_u16_to_f32(logits_f16[offset + i])
		vf := f64(v)
		if math.is_nan(vf) || math.is_inf(vf, 0) {
			continue
		}
		if !has_valid || v > max_v {
			max_v = v
			has_valid = true
		}
		if top_vals.len < k || v > top_vals[top_vals.len - 1] {
			mut ins := top_vals.len
			for ins > 0 && v > top_vals[ins - 1] {
				ins--
			}
			if top_vals.len < k {
				top_vals << f32(0)
				top_ids << u32(0)
			}
			for j := top_vals.len - 1; j > ins; j-- {
				top_vals[j] = top_vals[j - 1]
				top_ids[j] = top_ids[j - 1]
			}
			top_vals[ins] = v
			top_ids[ins] = u32(i)
		}
	}
	if !has_valid || top_vals.len == 0 {
		return []infra.ModelTopLogprob{}
	}
	mut sum_exp := f64(0.0)
	for i := 0; i < vocab; i++ {
		v := adapters.f16_u16_to_f32(logits_f16[offset + i])
		vf := f64(v)
		if !math.is_nan(vf) && !math.is_inf(vf, 0) {
			sum_exp += math.exp(f64(v - max_v))
		}
	}
	lse := f64(max_v) + math.log(if sum_exp > 0.0 { sum_exp } else { 1.0 })
	mut out := []infra.ModelTopLogprob{cap: top_vals.len}
	for i := 0; i < top_vals.len; i++ {
		out << infra.ModelTopLogprob{
			token_id: top_ids[i]
			logprob:  f32(f64(top_vals[i]) - lse)
		}
	}
	return out
}

fn (mut m NemoChonkEngine) run_nemochonk_decode_body(bucket_bsz i32, stream cuda.Stream) ! {
	cfg := m.manifest.cfg
	h := i32(cfg.hidden_size)
	num_res := nc_effective_wide_residuals(cfg.wide_residual_num_residuals)
	rms_eps := if cfg.rms_norm_eps > 0.0 { cfg.rms_norm_eps } else { f32(1e-5) }
	vocab := i32(cfg.vocab_size)

	if m.nc.weights.tok_embeddings_lin.sc != unsafe { nil } && !m.nc.weights.tok_embeddings_lin.is_exl3 {
		nc_check(cuda.nc_embed_lookup_int8_w32_f16(m.nc.io.d_token_ids, m.nc.weights.tok_embeddings_lin.w,
			m.nc.weights.tok_embeddings_lin.sc, m.nc.scratch.norm_buf, bucket_bsz, h, vocab, stream),
			'nc_embed_lookup_int8_w32_f16')!
	} else {
		nc_check(cuda.embed_lookup_f16(m.nc.io.d_token_ids, m.nc.weights.tok_embeddings, m.nc.scratch.norm_buf,
			bucket_bsz, h, vocab, stream), 'embed_lookup_f16')!
	}
	nc_check(cuda.nc_wide_res_init_f16(m.nc.scratch.norm_buf, m.nc.scratch.wide_res_state, bucket_bsz, num_res, h,
		stream), 'nc_wide_res_init_f16')!
	dummy_slots := []int{len: int(bucket_bsz)}
	mut prev_fused := false
	for si, sp in cfg.layer_specs {
		mut next_rl := &f32(unsafe { nil })
		mut next_nw := voidptr(unsafe { nil })
		if si + 1 < cfg.layer_specs.len {
			next_rl, next_nw = unsafe { m.nc_spec_read_params(&cfg.layer_specs[si + 1]) }
		}
		m.run_nemochonk_layer(&sp, bucket_bsz, dummy_slots, 1, true, false, false, prev_fused,
			next_rl, next_nw, stream)!
		prev_fused = next_rl != unsafe { nil } && next_nw != unsafe { nil }
	}
	nc_check(cuda.nc_wide_res_read_rmsnorm_f16(m.nc.scratch.wide_res_state, m.nc.weights.wide_res_readout_logit,
		m.nc.weights.final_norm, m.nc.scratch.norm_buf, bucket_bsz, num_res, h, rms_eps, stream),
		'nc_wide_res_read_rmsnorm_f16(readout)')!
	nc_check(cuda.memcpy_async(m.nc.scratch.last_hidden_f16, m.nc.scratch.norm_buf,
		u64(bucket_bsz) * u64(h) * 2, cuda.cuda_memcpy_device_to_device, stream),
		'memcpy_async(last_hidden_f16)')!
	nc_check(nc_lmhead_proj(m.nc.scratch.norm_buf, &m.nc.weights.output_lin, m.nc.scratch.logits_f16_buf, m.nc.scratch.exl3_work_x,
		bucket_bsz, h, vocab, stream), 'nc_lmhead_proj(output_lin)')!
}

fn (mut m NemoChonkEngine) run_nemochonk_verify_body(stride i32, stream cuda.Stream) ! {
	cfg := m.manifest.cfg
	h := i32(cfg.hidden_size)
	num_res := nc_effective_wide_residuals(cfg.wide_residual_num_residuals)
	rms_eps := if cfg.rms_norm_eps > 0.0 { cfg.rms_norm_eps } else { f32(1e-5) }
	vocab := i32(cfg.vocab_size)

	if m.nc.weights.tok_embeddings_lin.sc != unsafe { nil } && !m.nc.weights.tok_embeddings_lin.is_exl3 {
		nc_check(cuda.nc_embed_lookup_int8_w32_f16(m.nc.io.d_token_ids, m.nc.weights.tok_embeddings_lin.w,
			m.nc.weights.tok_embeddings_lin.sc, m.nc.scratch.norm_buf, stride, h, vocab, stream),
			'nc_embed_lookup_int8_w32_f16')!
	} else {
		nc_check(cuda.embed_lookup_f16(m.nc.io.d_token_ids, m.nc.weights.tok_embeddings, m.nc.scratch.norm_buf,
			stride, h, vocab, stream), 'embed_lookup_f16')!
	}
	nc_check(cuda.nc_wide_res_init_f16(m.nc.scratch.norm_buf, m.nc.scratch.wide_res_state, stride, num_res, h,
		stream), 'nc_wide_res_init_f16')!
	dummy_slots := [0]
	rec_verify := stride <= 8
	rec_proj_keep := stride > 8
	mut prev_fused := false
	for si, sp in cfg.layer_specs {
		mut next_rl := &f32(unsafe { nil })
		mut next_nw := voidptr(unsafe { nil })
		if si + 1 < cfg.layer_specs.len {
			next_rl, next_nw = unsafe { m.nc_spec_read_params(&cfg.layer_specs[si + 1]) }
		}
		m.run_nemochonk_layer(&sp, stride, dummy_slots, stride, true, rec_verify, rec_proj_keep,
			prev_fused, next_rl, next_nw, stream)!
		prev_fused = next_rl != unsafe { nil } && next_nw != unsafe { nil }
	}
	nc_check(cuda.nc_wide_res_read_rmsnorm_f16(m.nc.scratch.wide_res_state, m.nc.weights.wide_res_readout_logit,
		m.nc.weights.final_norm, m.nc.scratch.norm_buf, stride, num_res, h, rms_eps, stream),
		'nc_wide_res_read_rmsnorm_f16(readout)')!
	nc_check(cuda.memcpy_async(m.nc.slots.verify_hidden_staging_f16, m.nc.scratch.norm_buf,
		u64(stride) * u64(h) * 2, cuda.cuda_memcpy_device_to_device, stream),
		'memcpy_async(verify_hidden_staging_f16)')!
	last_h := unsafe { voidptr(u64(m.nc.scratch.norm_buf) + u64(stride - 1) * u64(h) * 2) }
	nc_check(cuda.memcpy_async(m.nc.scratch.last_hidden_f16, last_h, u64(h) * 2, 3, stream),
		'memcpy_async(last_hidden_f16)')!
	nc_check(nc_lmhead_proj(m.nc.scratch.norm_buf, &m.nc.weights.output_lin, m.nc.scratch.logits_f16_buf, m.nc.scratch.exl3_work_x,
		stride, h, vocab, stream), 'nc_lmhead_proj(output_lin)')!
}

pub fn (mut m NemoChonkEngine) run_nemochonk_forward(batch &infra.ForwardBatch) !infra.ForwardResult {
	if batch.token_ids.len == 0 {
		return error('run_nemochonk_forward requires at least 1 token')
	}
	if batch.dry_run {
		return infra.ForwardResult{
			next_tokens:      [batch.token_ids[batch.token_ids.len - 1]]
			candidate_logits: []f32{}
		}
	}
	if !cuda.is_cuda_enabled() {
		return error('run_nemochonk_forward requires CUDA (non-dry-run)')
	}
	bsz := if batch.slot_ids.len > 0 { batch.slot_ids.len } else { 1 }
	rows := i32(batch.token_ids.len)
	stride := int(rows) / bsz
	if stride <= 0 || bsz * stride != int(rows) {
		return error('run_nemochonk_forward: token_ids.len=${rows} not divisible by bsz=${bsz}')
	}
	m.ensure_nc_scratch(int(rows))!
	mut slot_ids := []int{cap: bsz}
	for b := 0; b < bsz; b++ {
		sid := if b < batch.slot_ids.len { batch.slot_ids[b] } else { 0 }
		if sid < 0 || sid >= m.nc.gdp.max_slots {
			return error('run_nemochonk_forward: slot_id ${sid} out of range 0..${m.nc.gdp.max_slots - 1}')
		}
		slot_ids << sid
	}
	mut any_reset := false
	for b := 0; b < bsz; b++ {
		pos_zero := batch.positions.len > b * stride && batch.positions[b * stride] == 0
		if pos_zero || (batch.is_prefill && batch.positions.len == 0) {
			m.reset_nemochonk_slot(slot_ids[b])!
			any_reset = true
		}
	}
	for b := 0; b < bsz; b++ {
		sid := slot_ids[b]
		if batch.positions.len > b * stride && int(batch.positions[b * stride]) > 0
			&& int(batch.positions[b * stride]) != m.nc.dsa.dsa_kv_lens[sid] {
			return error('run_nemochonk_forward: slot ${sid} pos desync batch_pos=${batch.positions[b * stride]} != dsa_kv_lens=${m.nc.dsa.dsa_kv_lens[sid]}')
		}
		mut needed_pos := m.nc.dsa.dsa_kv_lens[sid] + stride - 1
		last_pos_idx := b * stride + stride - 1
		if last_pos_idx < batch.positions.len && int(batch.positions[last_pos_idx]) > needed_pos {
			needed_pos = int(batch.positions[last_pos_idx])
		}
		m.ensure_nemochonk_dsa_slot_cap(sid, needed_pos)!
	}
	cfg := m.manifest.cfg
	h := i32(cfg.hidden_size)
	num_res := nc_effective_wide_residuals(cfg.wide_residual_num_residuals)
	rms_eps := if cfg.rms_norm_eps > 0.0 { cfg.rms_norm_eps } else { f32(1e-5) }
	vocab := i32(cfg.vocab_size)
	stream := m.streams.compute

	mut prev_kv_lens := []int{cap: bsz}
	for sid in slot_ids {
		prev_kv_lens << m.nc.dsa.dsa_kv_lens[sid]
	}
	mut kv_lens_dirty := false
	mut kv_lens_needs_sync := false
	defer {
		if kv_lens_dirty {
			if kv_lens_needs_sync && stream != unsafe { nil } {
				rc_rb := cuda.stream_synchronize(stream)
				if rc_rb != 0 {
					eprintln('[nemochonk_forward] WARN: rollback stream_synchronize rc=${rc_rb}')
				}
			}
			for b, sid in slot_ids {
				if sid >= 0 && sid < m.nc.dsa.dsa_kv_lens.len && b < prev_kv_lens.len {
					m.nc.dsa.dsa_kv_lens[sid] = prev_kv_lens[b]
				}
			}
		}
	}

	// Flush pending post-prefill or skipped-MTP hidden states for every slot
	// BEFORE snapshot_nemochonk_slot so both stride==1 decode and stride>=2
	// verify snapshot synchronized mtp_dsa_kv_lens[sid] == dsa_kv_lens[sid].
	if !batch.is_prefill && m.nc.weights.mtp.active {
		for b, sid in slot_ids {
			prev_sid := prev_kv_lens[b]
			if nc_can_flush_pending_mtp(prev_sid, sid, m.nc.slots.pending_mtp_valid, m.nc.slots.pending_mtp_pos,
				m.nc.dsa.mtp_dsa_kv_lens) {
				tok_off := b * stride
				if batch.image_spans.len > 0 && vocab > 0
					&& batch.token_ids[tok_off] >= u32(vocab) {
					m.seed_nemochonk_mtp_kv(m.nc.slots.pending_mtp_h[sid], [u32(0)], sid,
						prev_sid - 1, 1, stream)!
				} else {
					m.seed_nemochonk_mtp_kv(m.nc.slots.pending_mtp_h[sid],
						batch.token_ids[tok_off..tok_off + 1], sid, prev_sid - 1, 1, stream)!
				}
				m.nc.slots.pending_mtp_valid[sid] = false
			}
		}
	}

	record_verify := !batch.is_prefill && batch.staged_gdn && bsz == 1 && stride > 1 && stride <= 8
	record_verify_large := !batch.is_prefill && batch.staged_gdn && bsz == 1 && stride > 8
		&& m.nc.weights.mtp.active
	record_proj_keep := record_verify_large && stride <= nc_proj_keep_max_stride
	if !batch.is_prefill && batch.staged_gdn && stride > 1 {
		for sid in slot_ids {
			m.snapshot_nemochonk_slot(sid)!
		}
	}
	if record_verify {
		m.ensure_nemochonk_verify_slot(slot_ids[0])!
		m.nc.slots.verify_slot_toks[slot_ids[0]] = batch.token_ids.clone()
		m.clear_nemochonk_proj_keep_slot(slot_ids[0])
	} else if record_verify_large {
		m.ensure_nemochonk_verify_hidden_large(slot_ids[0], stride)!
		m.nc.slots.verify_slot_toks[slot_ids[0]] = batch.token_ids.clone()
		m.nc.slots.verify_slot_stride[slot_ids[0]] = 0
		m.clear_nemochonk_proj_keep_slot(slot_ids[0])
		if record_proj_keep {
			m.ensure_nemochonk_proj_keep_slot(slot_ids[0], stride)!
		}
	}

	if !m.nc.telemetry.prof_checked {
		m.nc.telemetry.prof_enabled = m.env.prof_enabled
		m.nc.telemetry.prof_checked = true
	}
	prof_active := m.nc.telemetry.prof_enabled && (rows >= 64 || (rows == 1 && m.nc.telemetry.prof_decode_printed < 5))
	mut prof_t0 := i64(0)
	if prof_active {
		nc_check(cuda.stream_synchronize(stream), 'prof_sync')!
		prof_t0 = time.now().unix_nano()
		m.nc.telemetry.prof = NemoChonkStageProf{
			active:  true
			last_ns: prof_t0
		}
	} else {
		m.nc.telemetry.prof.active = false
	}

	need_full_logits := batch.want_logprobs || batch.candidate_token_ids.len > 0
		|| batch.token_bitmask.len > 0 || batch.logit_bias.len > 0
	want_top_lp := batch.want_logprobs && batch.top_logprobs > 0
	top_lp_n := if batch.top_logprobs > 20 { 20 } else { batch.top_logprobs }
	mut logits := []f32{}
	mut out_logprobs := []f32{}
	mut out_top_logprobs := [][]infra.ModelTopLogprob{}
	mut out_batch_cand_logits := [][]f32{}
	mut out_tokens := []i32{}
	mut lev_meta := NcSampleMeta{}
	mut graph_replayed := false

	mut can_use_graph_moe := true
	mut has_mxfp4_moe := false
	latent_dim := i32(if cfg.moe_expert_latent_dim > 0 { cfg.moe_expert_latent_dim } else { int(h) })
	moe_inter := i32(cfg.moe_intermediate_size)
	for sp in cfg.layer_specs {
		if sp.has_moe {
			lw := m.nc.weights.layers[sp.weight_layer_idx]
			if lw.moe_use_gpu_mxfp4 {
				has_mxfp4_moe = true
			}
			if !((lw.moe_use_gpu_batched && (latent_dim & 127) == 0 && (moe_inter & 127) == 0)
				|| lw.moe_use_gpu_mxfp4) {
				can_use_graph_moe = false
				break
			}
		}
	}

	mut can_use_graph := stride == 1 && bsz >= 1 && bsz <= 8 && bsz <= m.nc.gdp.max_slots
		&& !prof_active && !need_full_logits && !any_reset && can_use_graph_moe
		&& batch.image_spans.len == 0
		&& !(batch.is_prefill && m.nc.weights.mtp.active)
	if can_use_graph {
		for sid in slot_ids {
			if m.nc.dsa.dsa_kv_lens[sid] <= 0 {
				can_use_graph = false
				break
			}
		}
	}
	can_use_verify_graph := bsz == 1
		&& ((stride >= 2 && stride <= 8) || (stride in [16, 32, 64] && slot_ids[0] == 0 && record_proj_keep))
		&& batch.sample_last_n == stride
		&& batch.staged_gdn && !prof_active && !need_full_logits && !any_reset
		&& m.nc.dsa.dsa_kv_lens[slot_ids[0]] > 0 && can_use_graph_moe && batch.image_spans.len == 0
	gdp_hv_pw := i32(if cfg.gdp_n_v_heads > 0 { cfg.gdp_n_v_heads } else { 32 })
	meta_cap := nc_meta_cap(m.nc.gdp.max_slots)

	if can_use_graph {
		if m.nc.io.h_pinned_meta == unsafe { nil } || m.nc.io.h_pinned_out == unsafe { nil } {
			return error('run_nemochonk_forward: pinned metadata buffers not allocated')
		}
		mut h_tok := m.nc.io.h_pinned_meta
		mut h_sids := unsafe { &i32(u64(m.nc.io.h_pinned_meta) + u64(meta_cap) * 4) }
		mut h_pos := unsafe { &i32(u64(m.nc.io.h_pinned_meta) + u64(2 * meta_cap) * 4) }
		for b, sid in slot_ids {
			unsafe {
				h_tok[b] = i32(batch.token_ids[b])
				h_sids[b] = i32(sid)
				h_pos[b] = i32(m.nc.dsa.dsa_kv_lens[sid])
			}
		}
		meta_bytes := u64(bsz) * 4
		nc_check(cuda.memcpy_async(voidptr(m.nc.io.d_token_ids), voidptr(h_tok), meta_bytes, cuda.cuda_memcpy_host_to_device, stream), 'memcpy_async(d_token_ids)')!
		nc_check(cuda.memcpy_async(voidptr(m.nc.io.d_slot_ids), voidptr(h_sids), meta_bytes, cuda.cuda_memcpy_host_to_device, stream), 'memcpy_async(d_slot_ids)')!
		nc_check(cuda.memcpy_async(voidptr(m.nc.io.d_positions), voidptr(h_pos), meta_bytes, cuda.cuda_memcpy_host_to_device, stream), 'memcpy_async(d_positions)')!
		if m.nc.graphs.decode_graph.buckets.len == 0 {
			m.nc.graphs.decode_graph = cuda.new_graph_bucket_runner([1, 2, 3, 4, 5, 6, 7, 8], 1)
		}
		key := cuda.GraphBucketKey{
			bucket_rows: bsz
			dsa_use_fp8: m.nc.dsa.dsa_use_fp8
			slot_id:     slot_ids[0]
		}
		mut entry := m.nc.graphs.decode_graph.get_or_alloc(key)!
		if !entry.captured {
			m.prewarm_nc_graph_scratch(8, has_mxfp4_moe, latent_dim, stream)!
			nc_check(cuda.nc_gdp_wy_prewarm_scratch(8, 1, gdp_hv_pw, stream),
				'nc_gdp_wy_prewarm_scratch(decode)')!
			m.nc.graphs.decode_graph.begin_capture(key, stream)!
			m.run_nemochonk_decode_body(i32(bsz), stream) or {
				m.nc.graphs.decode_graph.abort_capture(stream)
				return err
			}
			m.nc.graphs.decode_graph.end_capture_and_instantiate(key, stream)!
			m.nc.graphs.decode_graph_captured[bsz] = true
			entry = m.nc.graphs.decode_graph.get_or_alloc(key)!
		}
		graph_replayed = m.nc.graphs.decode_graph.launch_entry(mut entry, key, bsz, 0, &m.streams)!
		// Advance KV lengths immediately after the graph launch commits KV writes on stream.
		for sid in slot_ids {
			m.nc.dsa.dsa_kv_lens[sid] += 1
		}
		kv_lens_dirty = true
		kv_lens_needs_sync = true
		if m.nc.dsa.dsa_use_fp8 {
			nc_check(cuda.nc_dsa_kv_append_batched_dpos_fp8(unsafe { nil }, unsafe { nil },
				unsafe { nil }, unsafe { &voidptr(nil) }, unsafe { &voidptr(nil) },
				unsafe { &voidptr(nil) }, unsafe { &voidptr(nil) }, unsafe { &voidptr(nil) },
				unsafe { &voidptr(nil) }, unsafe { &i32(nil) }, unsafe { &i32(nil) },
				0, 0, 0, 1, 0, stream), 'nc_dsa_kv_append_batched_dpos_fp8(digest_dirty_decode)')!
		}
		m.sample_nemochonk_logits_gpu(bsz, int(vocab), batch, stream)!
		if !batch.is_prefill && m.nc.weights.mtp.active {
			for b, sid in slot_ids {
				m.ensure_nemochonk_pending_mtp_slot(sid)!
				src_h := unsafe { voidptr(u64(m.nc.scratch.last_hidden_f16) + u64(b) * u64(h) * 2) }
				nc_check(cuda.memcpy_async(m.nc.slots.pending_mtp_h[sid], src_h,
					u64(h) * 2, cuda.cuda_memcpy_device_to_device, stream),
					'memcpy_async(pending_mtp_h_decode)')!
				m.nc.slots.pending_mtp_pos[sid] = prev_kv_lens[b]
				m.nc.slots.pending_mtp_valid[sid] = true
			}
		}
		nc_check(cuda.memcpy_async(voidptr(m.nc.io.h_pinned_out), voidptr(m.nc.io.d_token_ids), meta_bytes, cuda.cuda_memcpy_device_to_host, stream), 'memcpy_async(h_pinned_out)')!
		nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(decode_graph)')!
		out_tokens = []i32{len: bsz}
		unsafe { vmemcpy(out_tokens.data, voidptr(m.nc.io.h_pinned_out), int(meta_bytes)) }
	} else if can_use_verify_graph {
		sid := slot_ids[0]
		base_pos := m.nc.dsa.dsa_kv_lens[sid]
		meta_bytes := u64(stride) * 4
		if m.nc.io.h_pinned_meta != unsafe { nil } && meta_cap >= stride {
			mut h_tok := m.nc.io.h_pinned_meta
			mut h_sids := unsafe { &i32(u64(m.nc.io.h_pinned_meta) + u64(meta_cap) * 4) }
			mut h_pos := unsafe { &i32(u64(m.nc.io.h_pinned_meta) + u64(2 * meta_cap) * 4) }
			for t := 0; t < stride; t++ {
				unsafe {
					h_tok[t] = i32(batch.token_ids[t])
					h_sids[t] = i32(sid)
					h_pos[t] = i32(base_pos + t)
				}
			}
			nc_check(cuda.memcpy_async(voidptr(m.nc.io.d_token_ids), voidptr(h_tok), meta_bytes, cuda.cuda_memcpy_host_to_device, stream), 'memcpy_async(d_token_ids)')!
			nc_check(cuda.memcpy_async(voidptr(m.nc.io.d_slot_ids), voidptr(h_sids), meta_bytes, cuda.cuda_memcpy_host_to_device, stream), 'memcpy_async(d_slot_ids)')!
			nc_check(cuda.memcpy_async(voidptr(m.nc.io.d_positions), voidptr(h_pos), meta_bytes, cuda.cuda_memcpy_host_to_device, stream), 'memcpy_async(d_positions)')!
		} else {
			mut h_sids := []i32{len: stride}
			mut h_pos := []i32{len: stride}
			for t := 0; t < stride; t++ {
				h_sids[t] = i32(sid)
				h_pos[t] = i32(base_pos + t)
			}
			nc_check(cuda.memcpy_async(voidptr(m.nc.io.d_token_ids), voidptr(batch.token_ids.data), meta_bytes, cuda.cuda_memcpy_host_to_device, stream), 'memcpy_async(d_token_ids)')!
			nc_check(cuda.memcpy_async(voidptr(m.nc.io.d_slot_ids), voidptr(h_sids.data), meta_bytes, cuda.cuda_memcpy_host_to_device, stream), 'memcpy_async(d_slot_ids)')!
			nc_check(cuda.memcpy_async(voidptr(m.nc.io.d_positions), voidptr(h_pos.data), meta_bytes, cuda.cuda_memcpy_host_to_device, stream), 'memcpy_async(d_positions)')!
		}
		if m.nc.graphs.verify_graph.buckets.len == 0 {
			m.nc.graphs.verify_graph = cuda.new_graph_bucket_runner([2, 3, 4, 5, 6, 7, 8, 16, 32, 64], 1)
		}
		key := cuda.GraphBucketKey{
			bucket_rows: stride
			dsa_use_fp8: m.nc.dsa.dsa_use_fp8
			slot_id:     sid
		}
		mut entry := m.nc.graphs.verify_graph.get_or_alloc(key)!
		if !entry.captured {
			pw_rows := if stride > 8 { i32(stride) } else { i32(8) }
			m.prewarm_nc_graph_scratch(pw_rows, has_mxfp4_moe, latent_dim, stream)!
			nc_check(cuda.nc_gdp_wy_prewarm_scratch(1, pw_rows, gdp_hv_pw, stream),
				'nc_gdp_wy_prewarm_scratch(verify)')!
			m.nc.graphs.verify_graph.begin_capture(key, stream)!
			m.run_nemochonk_verify_body(i32(stride), stream) or {
				m.nc.graphs.verify_graph.abort_capture(stream)
				return err
			}
			m.nc.graphs.verify_graph.end_capture_and_instantiate(key, stream)!
			m.nc.graphs.verify_graph_captured[stride] = true
			entry = m.nc.graphs.verify_graph.get_or_alloc(key)!
		}
		graph_replayed = m.nc.graphs.verify_graph.launch_entry(mut entry, key, stride, 0, &m.streams)!
		// Advance KV length immediately after the graph launch commits KV writes on stream.
		m.nc.dsa.dsa_kv_lens[sid] += stride
		kv_lens_dirty = true
		kv_lens_needs_sync = true
		if m.nc.dsa.dsa_use_fp8 {
			nc_check(cuda.nc_dsa_kv_append_batched_dpos_fp8(unsafe { nil }, unsafe { nil },
				unsafe { nil }, unsafe { &voidptr(nil) }, unsafe { &voidptr(nil) },
				unsafe { &voidptr(nil) }, unsafe { &voidptr(nil) }, unsafe { &voidptr(nil) },
				unsafe { &voidptr(nil) }, unsafe { &i32(nil) }, unsafe { &i32(nil) },
				0, 0, 0, 1, 0, stream), 'nc_dsa_kv_append_batched_dpos_fp8(digest_dirty_verify)')!
		}
		if m.can_nc_leviathan_verify(stride, batch, 0, unsafe { &f32(nil) }) {
			lev_meta = m.sample_nemochonk_leviathan_to(stride, int(vocab), batch, m.nc.io.d_token_ids,
				stream)!
		} else {
			m.sample_nemochonk_logits_gpu(stride, int(vocab), batch, stream)!
		}
		if stride <= 8 {
			nc_check(cuda.memcpy_async(m.nc.slots.verify_hidden_f16[sid], m.nc.slots.verify_hidden_staging_f16, u64(stride) * u64(h) * 2, cuda.cuda_memcpy_device_to_device, stream), 'memcpy_async(verify_hidden_f16_slot)')!
			m.nc.slots.verify_slot_stride[sid] = stride
		} else {
			nc_check(cuda.memcpy_async(m.nc.slots.verify_hidden_large_f16[sid], m.nc.slots.verify_hidden_staging_f16, u64(stride) * u64(h) * 2, cuda.cuda_memcpy_device_to_device, stream), 'memcpy_async(verify_hidden_large_f16_slot)')!
			m.nc.slots.verify_slot_stride[sid] = 0
			m.nc.slots.proj_keep_slot_stride[sid] = stride
		}
		out_tokens = []i32{len: stride}
		if m.nc.io.h_pinned_out != unsafe { nil } && meta_cap >= stride {
			nc_check(cuda.memcpy_async(voidptr(m.nc.io.h_pinned_out), voidptr(m.nc.io.d_token_ids), meta_bytes, cuda.cuda_memcpy_device_to_host, stream), 'memcpy_async(h_pinned_out)')!
			nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(verify_graph)')!
			unsafe { vmemcpy(out_tokens.data, voidptr(m.nc.io.h_pinned_out), int(meta_bytes)) }
		} else {
			nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(verify_graph)')!
			nc_check(cuda.memcpy_sync(voidptr(out_tokens.data), voidptr(m.nc.io.d_token_ids), meta_bytes, cuda.cuda_memcpy_device_to_host), 'memcpy_sync(out_tokens)')!
		}
	} else {
		mut tok_in_ptr := voidptr(batch.token_ids.data)
		mut clamped_toks := []u32{}
		if batch.image_spans.len > 0 && vocab > 0 {
			clamped_toks = batch.token_ids.clone()
			for i := 0; i < clamped_toks.len; i++ {
				if clamped_toks[i] >= u32(vocab) {
					clamped_toks[i] = 0
				}
			}
			tok_in_ptr = voidptr(clamped_toks.data)
		}
		nc_check(cuda.memcpy_async(voidptr(m.nc.io.d_token_ids), tok_in_ptr, u64(rows) * 4,
			1, stream), 'memcpy_async(d_token_ids)')!
		if m.nc.weights.tok_embeddings_lin.sc != unsafe { nil } && !m.nc.weights.tok_embeddings_lin.is_exl3 {
			nc_check(cuda.nc_embed_lookup_int8_w32_f16(m.nc.io.d_token_ids, m.nc.weights.tok_embeddings_lin.w,
				m.nc.weights.tok_embeddings_lin.sc, m.nc.scratch.norm_buf, rows, h, vocab, stream),
				'nc_embed_lookup_int8_w32_f16')!
		} else {
			nc_check(cuda.embed_lookup_f16(m.nc.io.d_token_ids, m.nc.weights.tok_embeddings, m.nc.scratch.norm_buf, rows, h,
				vocab, stream), 'embed_lookup_f16')!
		}
		if batch.image_spans.len > 0 {
			if bsz > 1 {
				return error('run_nemochonk_forward: image_spans rejected for bsz=${bsz} > 1')
			}
			if batch.positions.len > 0 {
				if batch.positions.len < int(rows) {
					return error('run_nemochonk_forward: image_spans positions len ${batch.positions.len} < rows ${rows}')
				}
				p0 := int(batch.positions[0])
				for pi := 1; pi < int(rows); pi++ {
					if int(batch.positions[pi]) != p0 + pi {
						return error('run_nemochonk_forward: image_spans requires contiguous positions: pos[${pi}]=${batch.positions[pi]} != ${p0 + pi}')
					}
				}
			}
			batch_start_pos := if batch.positions.len > 0 { int(batch.positions[0]) } else { 0 }
			batch_end_pos := batch_start_pos + int(rows)
			mut copied_any_img := false
			for span in batch.image_spans {
				span_end := span.start_pos + span.num_tokens
				ov_start := if span.start_pos > batch_start_pos {
					span.start_pos
				} else {
					batch_start_pos
				}
				ov_end := if span_end < batch_end_pos { span_end } else { batch_end_pos }
				if ov_end > ov_start {
					ov_toks := ov_end - ov_start
					src_tok_off := ov_start - span.start_pos
					dst_tok_off := ov_start - batch_start_pos
					need_elems := (src_tok_off + ov_toks) * int(h)
					if span.embeds_f16.len < need_elems {
						return error('image span embeds_f16 too short: have ${span.embeds_f16.len}, need ${need_elems}')
					}
					src_lo := src_tok_off * int(h)
					src_hi := src_lo + ov_toks * int(h)
					for ei := src_lo; ei < src_hi; ei++ {
						bits := span.embeds_f16[ei]
						if (bits & 0x7C00) == 0x7C00 {
							return error('image span embeds_f16 contains non-finite FP16 value at index ${ei} (bits=0x${bits.hex()})')
						}
					}
					copy_bytes := u64(ov_toks) * u64(h) * 2
					dst_ptr := unsafe { voidptr(u64(m.nc.scratch.norm_buf) + u64(dst_tok_off) * u64(h) * 2) }
					src_ptr := unsafe { voidptr(&span.embeds_f16[src_lo]) }
					nc_check(cuda.memcpy_async(dst_ptr, src_ptr, copy_bytes, cuda.cuda_memcpy_host_to_device, stream),
						'memcpy_async(image_span)')!
					copied_any_img = true
				}
			}
			if copied_any_img {
				nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(image_span)')!
			}
		}
		nc_check(cuda.nc_wide_res_init_f16(m.nc.scratch.norm_buf, m.nc.scratch.wide_res_state, rows, num_res, h, stream),
			'nc_wide_res_init_f16')!
		if prof_active {
			m.nc.telemetry.prof.embed_ms += m.nc.telemetry.prof.tick(stream)!
		}

		mut prev_fused := false
		for si, sp in cfg.layer_specs {
			mut next_rl := &f32(unsafe { nil })
			mut next_nw := voidptr(unsafe { nil })
			if si + 1 < cfg.layer_specs.len {
				next_rl, next_nw = unsafe { m.nc_spec_read_params(&cfg.layer_specs[si + 1]) }
			}
			m.run_nemochonk_layer(&sp, rows, slot_ids, i32(stride), false, record_verify,
				record_proj_keep, prev_fused, next_rl, next_nw, stream)!
			prev_fused = next_rl != unsafe { nil } && next_nw != unsafe { nil }
		}
		for sid in slot_ids {
			m.nc.dsa.dsa_kv_lens[sid] += stride
		}
		kv_lens_dirty = true
		kv_lens_needs_sync = true

		nc_check(cuda.nc_wide_res_read_rmsnorm_f16(m.nc.scratch.wide_res_state, m.nc.weights.wide_res_readout_logit,
			m.nc.weights.final_norm, m.nc.scratch.norm_buf, rows, num_res, h, rms_eps, stream),
			'nc_wide_res_read_rmsnorm_f16(readout)')!
		if record_verify {
			sid := slot_ids[0]
			nc_check(cuda.memcpy_async(m.nc.slots.verify_hidden_f16[sid], m.nc.scratch.norm_buf,
				u64(stride) * u64(h) * 2, cuda.cuda_memcpy_device_to_device, stream),
				'memcpy_async(verify_hidden_f16)')!
			m.nc.slots.verify_slot_stride[sid] = stride
		} else if record_verify_large {
			sid := slot_ids[0]
			nc_check(cuda.memcpy_async(m.nc.slots.verify_hidden_large_f16[sid], m.nc.scratch.norm_buf,
				u64(stride) * u64(h) * 2, cuda.cuda_memcpy_device_to_device, stream),
				'memcpy_async(verify_hidden_large_f16)')!
			m.nc.slots.verify_slot_stride[sid] = 0
			if record_proj_keep {
				m.nc.slots.proj_keep_slot_stride[sid] = stride
			}
		}
		last_h := unsafe { voidptr(u64(m.nc.scratch.norm_buf) + u64(rows - 1) * u64(h) * 2) }
		if stride == 1 {
			nc_check(cuda.memcpy_async(m.nc.scratch.last_hidden_f16, m.nc.scratch.norm_buf,
				u64(bsz) * u64(h) * 2, cuda.cuda_memcpy_device_to_device, stream),
				'memcpy_async(last_hidden_f16)')!
		} else {
			nc_check(cuda.memcpy_async(m.nc.scratch.last_hidden_f16, last_h, u64(h) * 2,
				cuda.cuda_memcpy_device_to_device, stream), 'memcpy_async(last_hidden_f16)')!
		}
		if prof_active {
			m.nc.telemetry.prof.wide_res_ms += m.nc.telemetry.prof.tick(stream)!
		}

		if bsz > 1 {
			if batch.is_prefill && !need_full_logits && batch.sample_last_n == 0 {
				nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(forward_prefill_batch)')!
				out_tokens = []i32{len: bsz}
			} else if !batch.is_prefill && batch.sample_last_n == 1 && stride > 1 {
				if need_full_logits {
					logits = []f32{len: bsz * int(vocab)}
				}
				out_tokens = []i32{len: bsz}
				for b := 0; b < bsz; b++ {
					last_row := b * stride + (stride - 1)
					h_ptr := unsafe { voidptr(u64(m.nc.scratch.norm_buf) + u64(last_row) * u64(h) * 2) }
					tok_ptr := unsafe { &i32(u64(m.nc.io.d_token_ids) + u64(b) * 4) }
					lp_ptr := if batch.want_logprobs {
						unsafe { &f32(u64(m.nc.io.d_logprobs) + u64(b) * 4) }
					} else {
						unsafe { &f32(nil) }
					}
					nc_check(nc_lmhead_proj(h_ptr, &m.nc.weights.output_lin, m.nc.scratch.logits_f16_buf,
						m.nc.scratch.exl3_work_x, 1, h, vocab, stream), 'nc_lmhead_proj(output_lin_batch_last)')!
					if need_full_logits {
						m.sample_nemochonk_f16_row_with_full_logits(m.nc.scratch.logits_f16_buf,
							int(vocab), batch, b, tok_ptr, lp_ptr, mut logits, b * int(vocab), stream)!
					} else {
						m.sample_nemochonk_logits_gpu_to(1, int(vocab), batch, tok_ptr, lp_ptr, b, stream)!
					}
				}
				nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(forward_batch_last)')!
				if prof_active {
					now_ns := time.now().unix_nano()
					m.nc.telemetry.prof.lm_head_ms += f64(now_ns - m.nc.telemetry.prof.last_ns) / 1e6
					m.nc.telemetry.prof.last_ns = now_ns
				}
				nc_check(cuda.memcpy_sync(voidptr(out_tokens.data), voidptr(m.nc.io.d_token_ids),
					u64(bsz) * 4, cuda.cuda_memcpy_device_to_host), 'memcpy_sync(out_tokens_batch_last)')!
				if batch.want_logprobs {
					out_logprobs = []f32{len: bsz}
					nc_check(cuda.memcpy_sync(voidptr(out_logprobs.data), voidptr(m.nc.io.d_logprobs),
						u64(bsz) * 4, cuda.cuda_memcpy_device_to_host), 'memcpy_sync(out_logprobs_batch_last)')!
					if want_top_lp && need_full_logits {
						out_top_logprobs = [][]infra.ModelTopLogprob{len: bsz}
						for b := 0; b < bsz; b++ {
							out_top_logprobs[b] = nc_compute_top_logprobs_f32(logits, b * int(vocab), int(vocab), top_lp_n)
						}
					}
				}
				// Layout contract: forward_batch_last (sample_last_n == 1 && stride > 1) holds
				// bsz rows (last token per lane), unlike forward_batch below which holds
				// rows = bsz * stride rows so callers can index by b * stride + accepted_b.
				if need_full_logits && batch.candidate_token_ids.len > 0 {
					out_batch_cand_logits = extract_batch_candidate_logits_f32(logits, bsz,
						int(vocab), batch.candidate_token_ids)!
				}
			} else {
				if need_full_logits {
					logits = []f32{len: int(rows) * int(vocab)}
				}
				chunk_cap := if m.nc.gdp.max_slots > 0 { m.nc.gdp.max_slots } else { 1 }
				for off := 0; off < int(rows); off += chunk_cap {
					chunk := if int(rows) - off < chunk_cap { int(rows) - off } else { chunk_cap }
					h_ptr := unsafe { voidptr(u64(m.nc.scratch.norm_buf) + u64(off) * u64(h) * 2) }
					tok_ptr := unsafe { &i32(u64(m.nc.io.d_token_ids) + u64(off) * 4) }
					lp_ptr := if batch.want_logprobs {
						unsafe { &f32(u64(m.nc.io.d_logprobs) + u64(off) * 4) }
					} else {
						unsafe { &f32(nil) }
					}
					nc_check(nc_lmhead_proj(h_ptr, &m.nc.weights.output_lin, m.nc.scratch.logits_f16_buf,
						m.nc.scratch.exl3_work_x, i32(chunk), h, vocab, stream), 'nc_lmhead_proj(output_lin_batch)')!
					if need_full_logits {
						for r := 0; r < chunk; r++ {
							src_f16 := unsafe { voidptr(u64(m.nc.scratch.logits_f16_buf) + u64(r) * u64(vocab) * 2) }
							dst_tok := unsafe { &i32(u64(tok_ptr) + u64(r) * 4) }
							dst_lp := if batch.want_logprobs {
								unsafe { &f32(u64(lp_ptr) + u64(r) * 4) }
							} else {
								unsafe { &f32(nil) }
							}
							m.sample_nemochonk_f16_row_with_full_logits(src_f16, int(vocab), batch,
								off + r, dst_tok, dst_lp, mut logits, (off + r) * int(vocab), stream)!
						}
					} else {
						m.sample_nemochonk_logits_gpu_to(chunk, int(vocab), batch, tok_ptr, lp_ptr, off, stream)!
					}
				}
				nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(forward_batch)')!
				if prof_active {
					now_ns := time.now().unix_nano()
					m.nc.telemetry.prof.lm_head_ms += f64(now_ns - m.nc.telemetry.prof.last_ns) / 1e6
					m.nc.telemetry.prof.last_ns = now_ns
				}
				out_tokens = []i32{len: int(rows)}
				nc_check(cuda.memcpy_sync(voidptr(out_tokens.data), voidptr(m.nc.io.d_token_ids),
					u64(rows) * 4, cuda.cuda_memcpy_device_to_host), 'memcpy_sync(out_tokens)')!
				if batch.want_logprobs {
					out_logprobs = []f32{len: int(rows)}
					nc_check(cuda.memcpy_sync(voidptr(out_logprobs.data), voidptr(m.nc.io.d_logprobs),
						u64(rows) * 4, cuda.cuda_memcpy_device_to_host), 'memcpy_sync(out_logprobs_batch)')!
					if want_top_lp && need_full_logits {
						out_top_logprobs = [][]infra.ModelTopLogprob{len: int(rows)}
						for r := 0; r < int(rows); r++ {
							out_top_logprobs[r] = nc_compute_top_logprobs_f32(logits, r * int(vocab), int(vocab), top_lp_n)
						}
					}
				}
				// Layout contract: forward_batch holds rows = bsz * stride rows (every lane token row)
				// so callers can index lane b at row b * stride + accepted_b.
				if need_full_logits && batch.candidate_token_ids.len > 0 {
					out_batch_cand_logits = extract_batch_candidate_logits_f32(logits, int(rows),
						int(vocab), batch.candidate_token_ids)!
				}
			}
		} else {
			sample_n := nc_verify_sample_rows(int(rows), batch.sample_last_n)
			if sample_n > 1 {
				start_row := int(rows) - sample_n
				chunk_cap := if m.nc.gdp.max_slots > 0 { m.nc.gdp.max_slots } else { 1 }
				want_cands := batch.candidate_token_ids.len > 0
				mut cand_host_f16 := []u16{}
				if want_cands || want_top_lp {
					if want_cands {
						out_batch_cand_logits = [][]f32{len: sample_n, init: []f32{len: batch.candidate_token_ids.len}}
					}
					if want_top_lp {
						out_top_logprobs = [][]infra.ModelTopLogprob{len: sample_n}
					}
					max_chunk := if sample_n < chunk_cap { sample_n } else { chunk_cap }
					cand_host_f16 = []u16{len: max_chunk * int(vocab)}
				}
				for off := 0; off < sample_n; off += chunk_cap {
					chunk := if sample_n - off < chunk_cap { sample_n - off } else { chunk_cap }
					h_ptr := unsafe { voidptr(u64(m.nc.scratch.norm_buf) + u64(start_row + off) * u64(h) * 2) }
					tok_ptr := unsafe { &i32(u64(m.nc.io.d_token_ids) + u64(off) * 4) }
					lp_ptr := if batch.want_logprobs {
						unsafe { &f32(u64(m.nc.io.d_logprobs) + u64(off) * 4) }
					} else {
						unsafe { &f32(nil) }
					}
					nc_check(nc_lmhead_proj(h_ptr, &m.nc.weights.output_lin, m.nc.scratch.logits_f16_buf,
						m.nc.scratch.exl3_work_x, i32(chunk), h, vocab, stream), 'nc_lmhead_proj(output_lin_verify)')!
					if nc_is_single_verify_chunk(off, chunk, sample_n) && m.can_nc_leviathan_verify(chunk, batch, off, lp_ptr) {
						lev_meta = m.sample_nemochonk_leviathan_to(chunk, int(vocab), batch, tok_ptr,
							stream)!
					} else {
						m.sample_nemochonk_logits_gpu_to(chunk, int(vocab), batch, tok_ptr, lp_ptr, off, stream)!
					}
					if want_cands || want_top_lp {
						// Note: no GPU candidate-gather or FP16-logit top-K kernel currently exists in
						// src/cuda/ (es_lm_head_screen_topk_batch_f16 operates on FP16 weights, not logits).
						nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(verify_cand_logits)')!
						n_f16 := chunk * int(vocab)
						nc_check(cuda.memcpy_sync(voidptr(cand_host_f16.data), m.nc.scratch.logits_f16_buf,
							u64(n_f16) * 2, cuda.cuda_memcpy_device_to_host),
							'memcpy_sync(verify_cand_logits)')!
						for r := 0; r < chunk; r++ {
							row_off := r * int(vocab)
							if want_cands {
								for ci, tid in batch.candidate_token_ids {
									if u64(tid) >= u64(vocab) {
										return error('extract verify candidate logits: candidate token id ${tid} out of range for vocab size ${vocab}')
									}
									out_batch_cand_logits[off + r][ci] = adapters.f16_u16_to_f32(cand_host_f16[row_off + int(tid)])
								}
							}
							if want_top_lp {
								out_top_logprobs[off + r] = nc_compute_top_logprobs_f16(cand_host_f16, row_off, int(vocab), top_lp_n)
							}
						}
					}
				}
				nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(forward_verify)')!
				if prof_active {
					now_ns := time.now().unix_nano()
					m.nc.telemetry.prof.lm_head_ms += f64(now_ns - m.nc.telemetry.prof.last_ns) / 1e6
					m.nc.telemetry.prof.last_ns = now_ns
				}
				out_tokens = []i32{len: sample_n}
				nc_check(cuda.memcpy_sync(voidptr(out_tokens.data), voidptr(m.nc.io.d_token_ids),
					u64(sample_n) * 4, cuda.cuda_memcpy_device_to_host), 'memcpy_sync(out_tokens_verify)')!
				if batch.want_logprobs {
					out_logprobs = []f32{len: sample_n}
					nc_check(cuda.memcpy_sync(voidptr(out_logprobs.data), voidptr(m.nc.io.d_logprobs),
						u64(sample_n) * 4, cuda.cuda_memcpy_device_to_host), 'memcpy_sync(out_logprobs_verify)')!
				}
			} else {
				mut best_id := i32(0)
				is_clean_greedy := !need_full_logits && batch.temperature <= 0.0
					&& batch.rep_penalty == 1.0 && batch.freq_penalty == 0.0
					&& batch.pres_penalty == 0.0
				if is_clean_greedy && m.nc_has_pruned_lmhead(1, vocab, h) {
					nc_check(m.run_nc_lmhead_pruned_topk(last_h, 1, h, vocab, 1, 0.0, stream),
						'nc_gemv_lmhead_pruned_f16(output_lin)')!
					nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(forward_pruned)')!
					nc_check(cuda.memcpy_sync(voidptr(&best_id),
						voidptr(m.nc.weights.lmhead_pruned_topk_ids), 4, cuda.cuda_memcpy_device_to_host),
						'memcpy_sync(best_id_pruned)')!
					out_tokens = [best_id]
				} else {
					nc_check(nc_lmhead_proj(last_h, &m.nc.weights.output_lin, m.nc.scratch.logits_f16_buf,
						m.nc.scratch.exl3_work_x, 1, h, vocab, stream), 'nc_lmhead_proj(output_lin)')!
					if need_full_logits {
						logits = []f32{len: int(vocab)}
						lp_ptr := if batch.want_logprobs {
							m.nc.io.d_logprobs
						} else {
							unsafe { &f32(nil) }
						}
						m.sample_nemochonk_f16_row_with_full_logits(m.nc.scratch.logits_f16_buf, int(vocab),
							batch, 0, m.nc.io.d_token_ids, lp_ptr, mut logits, 0, stream)!
						nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(forward)')!
						if prof_active {
							now_ns := time.now().unix_nano()
							m.nc.telemetry.prof.lm_head_ms += f64(now_ns - m.nc.telemetry.prof.last_ns) / 1e6
							m.nc.telemetry.prof.last_ns = now_ns
						}
						nc_check(cuda.memcpy_sync(voidptr(&best_id), voidptr(m.nc.io.d_token_ids), 4,
							cuda.cuda_memcpy_device_to_host), 'memcpy_sync(best_id)')!
						if batch.want_logprobs {
							mut best_lp := f32(0.0)
							nc_check(cuda.memcpy_sync(voidptr(&best_lp), voidptr(m.nc.io.d_logprobs), 4,
								cuda.cuda_memcpy_device_to_host), 'memcpy_sync(best_lp)')!
							out_logprobs = [best_lp]
							if want_top_lp {
								out_top_logprobs = [nc_compute_top_logprobs_f32(logits, 0, int(vocab), top_lp_n)]
							}
						}
					} else {
						m.sample_nemochonk_logits_gpu(1, int(vocab), batch, stream)!
						nc_check(cuda.stream_synchronize(stream), 'stream_synchronize(forward)')!
						if prof_active {
							now_ns := time.now().unix_nano()
							m.nc.telemetry.prof.lm_head_ms += f64(now_ns - m.nc.telemetry.prof.last_ns) / 1e6
							m.nc.telemetry.prof.last_ns = now_ns
						}
						nc_check(cuda.memcpy_sync(voidptr(&best_id), voidptr(m.nc.io.d_token_ids), 4,
							cuda.cuda_memcpy_device_to_host), 'memcpy_sync(best_id)')!
					}
					out_tokens = [best_id]
				}
			}
		}
		if !batch.is_prefill && batch.staged_gdn && bsz == 1 && stride == 4
			&& m.nc.feat.treewy_enabled && m.nc.feat.treewy_ready {
			treewy_ran := m.run_nc_treewy_gdp_verify(slot_ids[0], 0, 0.5, 0.2, stream)!
			if !treewy_ran {
				return error('run_nc_treewy_gdp_verify returned false while treewy_enabled && treewy_ready')
			}
		}
		seed_src := if clamped_toks.len == int(rows) { clamped_toks } else { batch.token_ids }
		if (batch.is_prefill || (!batch.staged_gdn && stride > 1)) && m.nc.weights.mtp.active {
			for b, sid in slot_ids {
				prev_sid := prev_kv_lens[b]
				row_off := b * stride
				m.ensure_nemochonk_pending_mtp_slot(sid)!
				if nc_can_flush_pending_mtp(prev_sid, sid, m.nc.slots.pending_mtp_valid,
					m.nc.slots.pending_mtp_pos, m.nc.dsa.mtp_dsa_kv_lens) {
					m.seed_nemochonk_mtp_kv(m.nc.slots.pending_mtp_h[sid], seed_src[row_off..row_off + 1],
						sid, prev_sid - 1, 1, stream)!
					m.nc.slots.pending_mtp_valid[sid] = false
				}
				// After the optional pending flush the MTP KV length must equal the
				// DSA length being prefilled from (a restored prefix is full-page
				// mtp==dsa, or one-row-short with a valid pending hidden). Any other
				// coverage cannot be seeded and would silently leave
				// mtp_dsa_kv_lens behind dsa_kv_lens forever; fail closed so the
				// caller faults instead of running a permanently desynced MTP lane.
				mut mtp_base := if sid < m.nc.dsa.mtp_dsa_kv_lens.len {
					m.nc.dsa.mtp_dsa_kv_lens[sid]
				} else {
					-1
				}
				if mtp_base != prev_sid {
					return error('run_nemochonk_forward: slot ${sid} MTP KV desync before prefill prev_len=${prev_sid} mtp_len=${mtp_base} pending_valid=${sid < m.nc.slots.pending_mtp_valid.len && m.nc.slots.pending_mtp_valid[sid]}')
				}
				if stride > 1 {
					h_slot_ptr := unsafe { voidptr(u64(m.nc.scratch.norm_buf) + u64(row_off) * u64(h) * 2) }
					m.seed_nemochonk_mtp_kv(h_slot_ptr, seed_src[row_off + 1..row_off + stride],
						sid, prev_sid, stride - 1, stream)!
				}
				src_last_h := unsafe { voidptr(u64(m.nc.scratch.norm_buf) + u64(row_off + stride - 1) * u64(h) * 2) }
				nc_check(cuda.memcpy_async(m.nc.slots.pending_mtp_h[sid], src_last_h,
					u64(h) * 2, cuda.cuda_memcpy_device_to_device, stream),
					'memcpy_async(pending_mtp_h)')!
				m.nc.slots.pending_mtp_pos[sid] = prev_sid + stride - 1
				m.nc.slots.pending_mtp_valid[sid] = true
			}
		} else if !batch.is_prefill && stride == 1 && m.nc.weights.mtp.active {
			for b, sid in slot_ids {
				m.ensure_nemochonk_pending_mtp_slot(sid)!
				src_h := unsafe { voidptr(u64(m.nc.scratch.last_hidden_f16) + u64(b) * u64(h) * 2) }
				nc_check(cuda.memcpy_async(m.nc.slots.pending_mtp_h[sid], src_h,
					u64(h) * 2, cuda.cuda_memcpy_device_to_device, stream),
					'memcpy_async(pending_mtp_h_decode_eager)')!
				m.nc.slots.pending_mtp_pos[sid] = prev_kv_lens[b]
				m.nc.slots.pending_mtp_valid[sid] = true
			}
		}
		if prof_active {
			total_ms := f64(m.nc.telemetry.prof.last_ns - prof_t0) / 1e6
			if rows == 1 {
				m.nc.telemetry.prof_decode_printed++
			}
			eprintln('[nc-prof] rows=${rows} total=${total_ms:.2f}ms embed=${m.nc.telemetry.prof.embed_ms:.2f} gdp_proj=${m.nc.telemetry.prof.gdp_proj_ms:.2f} gdp_step=${m.nc.telemetry.prof.gdp_step_ms:.2f} dsa_proj=${m.nc.telemetry.prof.dsa_proj_ms:.2f} dsa_idx=${m.nc.telemetry.prof.dsa_idx_ms:.2f} dsa_attn=${m.nc.telemetry.prof.dsa_attn_ms:.2f} dense=${m.nc.telemetry.prof.dense_ffn_ms:.2f} moe_rtr=${m.nc.telemetry.prof.moe_router_ms:.2f} moe_w1=${m.nc.telemetry.prof.moe_w1_ms:.2f} moe_w2=${m.nc.telemetry.prof.moe_w2_ms:.2f} moe_shd=${m.nc.telemetry.prof.moe_shared_ms:.2f} wide=${m.nc.telemetry.prof.wide_res_ms:.2f} lm=${m.nc.telemetry.prof.lm_head_ms:.2f} coprune_reused=${m.nc.telemetry.mtp_coprune_reused} treewy_branch=${m.nc.telemetry.treewy_last_used_branch}')
			m.nc.telemetry.prof.active = false
		}
	}
	kv_lens_dirty = false
	kv_lens_needs_sync = false
	validate_nc_forward_out_tokens(out_tokens, lev_meta)!
	// Drafting is the caller's job: propose_nemochonk_mtp_draft is the single
	// guarded path (desync check + alarm counter) after prefill/commit.
	return infra.ForwardResult{
		next_tokens:            out_tokens
		logprobs:               out_logprobs
		top_logprobs:           out_top_logprobs
		candidate_logits:       logits
		batch_candidate_logits: out_batch_cand_logits
		leviathan_used:         lev_meta.leviathan_used
		leviathan_accepted:     lev_meta.leviathan_accepted
		leviathan_bonus:        lev_meta.leviathan_bonus
		layers_executed:        cfg.layer_specs.len
		graph_replayed:         graph_replayed
	}
}
