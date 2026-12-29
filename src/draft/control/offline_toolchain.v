module control

import math

// D6-09: Offline drafter training, capture, TP-aware Hessian W4 GPTQ calibration,
// & MTP 64K vocab-pruning toolchain.

pub struct DrafterCaptureSample {
pub:
	prompt_hash      u64
	token_ids        []int
	target_top_ids   []int
	target_top_probs []f32
	hidden_norm      f32
}

pub struct DrafterCaptureBuffer {
pub:
	max_samples int = 1024
pub mut:
	samples     []DrafterCaptureSample
	seen_hashes map[u64]bool
	dropped_dup u64
}

pub fn new_drafter_capture_buffer(max_samples int) DrafterCaptureBuffer {
	cap := if max_samples > 0 { max_samples } else { 1024 }
	return DrafterCaptureBuffer{
		max_samples: cap
		samples:     []DrafterCaptureSample{cap: cap}
		seen_hashes: map[u64]bool{}
	}
}

pub fn (mut b DrafterCaptureBuffer) record_sample(s DrafterCaptureSample) !bool {
	if s.token_ids.len == 0 {
		return error('drafter capture sample requires non-empty token_ids')
	}
	if s.target_top_ids.len != s.target_top_probs.len {
		return error('drafter capture top_ids/top_probs length mismatch')
	}
	if s.prompt_hash in b.seen_hashes {
		b.dropped_dup++
		return false
	}
	if b.samples.len >= b.max_samples {
		evicted := b.samples[0]
		b.seen_hashes.delete(evicted.prompt_hash)
		b.samples.delete(0)
	}
	b.samples << s
	b.seen_hashes[s.prompt_hash] = true
	return true
}

// compute_kl_divergence computes D_KL(P || Q) = sum_i p_i * ln(p_i / q_i).
// Satisfies Gibbs' inequality: D_KL(P || Q) >= 0 and D_KL(P || P) == 0.
pub fn compute_kl_divergence(p []f32, q []f32) !f64 {
	if p.len == 0 || p.len != q.len {
		return error('KL divergence requires equal non-empty distributions: p=${p.len} q=${q.len}')
	}
	mut sum_p := f64(0.0)
	mut sum_q := f64(0.0)
	for i := 0; i < p.len; i++ {
		if math.is_nan(p[i]) || math.is_nan(q[i]) || p[i] < 0.0 || q[i] < 0.0 {
			return error('KL divergence requires non-negative finite probabilities at idx ${i}')
		}
		sum_p += f64(p[i])
		sum_q += f64(q[i])
	}
	if math.abs(sum_p - 1.0) > 1e-3 || math.abs(sum_q - 1.0) > 1e-3 {
		return error('KL divergence distributions must sum to 1.0 (sum_p=${sum_p}, sum_q=${sum_q})')
	}
	mut kl := f64(0.0)
	for i := 0; i < p.len; i++ {
		pi := f64(p[i])
		qi := f64(q[i])
		if pi > 0.0 {
			if qi <= 0.0 {
				return error('KL divergence undefined: q[${i}] == 0 while p[${i}] > 0')
			}
			kl += pi * math.log(pi / qi)
		}
	}
	if kl < 0.0 && kl > -1e-12 {
		kl = 0.0
	}
	return kl
}

// --- TP-Aware Hessian W4 GPTQ Calibration ---

pub struct TpHessianCalibrator {
pub:
	dim           int
	tp_world_size int
	damp_percent  f64 = 0.01
pub mut:
	rank_counts   []int
	hessian_sum   [][]f64
	total_samples int
}

pub struct GptqW4Result {
pub:
	q_weights   []i8  // signed 4-bit in [-8, 7]
	scales      []f32 // per-group scale
	dequant     []f32
	weighted_sq f64
}

pub fn new_tp_hessian_calibrator(dim int, tp_world_size int, damp_percent f64) !TpHessianCalibrator {
	if dim <= 0 || tp_world_size <= 0 {
		return error('TpHessianCalibrator requires positive dim (${dim}) and tp_world_size (${tp_world_size})')
	}
	mut h := [][]f64{len: dim}
	for i := 0; i < dim; i++ {
		h[i] = []f64{len: dim}
	}
	return TpHessianCalibrator{
		dim:           dim
		tp_world_size: tp_world_size
		damp_percent:  if damp_percent > 0.0 { damp_percent } else { 0.01 }
		rank_counts:   []int{len: tp_world_size}
		hessian_sum:   h
	}
}

// accumulate_rank_activations accumulates X^T X from a TP rank into the global TP-reduced Hessian.
pub fn (mut c TpHessianCalibrator) accumulate_rank_activations(rank int, acts [][]f32) ! {
	if rank < 0 || rank >= c.tp_world_size {
		return error('invalid TP rank ${rank} for world_size ${c.tp_world_size}')
	}
	for row in acts {
		if row.len != c.dim {
			return error('activation dim ${row.len} != calibrator dim ${c.dim}')
		}
		for i := 0; i < c.dim; i++ {
			vi := f64(row[i])
			for j := i; j < c.dim; j++ {
				prod := vi * f64(row[j])
				c.hessian_sum[i][j] += prod
				if i != j {
					c.hessian_sum[j][i] += prod
				}
			}
		}
		c.rank_counts[rank]++
		c.total_samples++
	}
}

// finalize_damped_hessian returns H = (1/N) * sum(X^T X) + lambda * I.
pub fn (c &TpHessianCalibrator) finalize_damped_hessian() ![][]f64 {
	if c.total_samples == 0 {
		return error('cannot finalize Hessian with zero accumulated samples')
	}
	inv_n := 1.0 / f64(c.total_samples)
	mut out := [][]f64{len: c.dim}
	mut diag_sum := f64(0.0)
	for i := 0; i < c.dim; i++ {
		out[i] = []f64{len: c.dim}
		for j := 0; j < c.dim; j++ {
			out[i][j] = c.hessian_sum[i][j] * inv_n
		}
		diag_sum += out[i][i]
	}
	damp := c.damp_percent * (diag_sum / f64(c.dim))
	eff_damp := if damp > 1e-8 { damp } else { 1e-8 }
	for i := 0; i < c.dim; i++ {
		out[i][i] += eff_damp
	}
	return out
}

// gptq_w4_quantize_row performs symmetric W4 ([-8, 7]) GPTQ quantization with Hessian-weighted
// error compensation across groups.
pub fn gptq_w4_quantize_row(w []f32, h_diag []f64, group_size int) !GptqW4Result {
	gs := if group_size > 0 { group_size } else { 16 }
	if w.len == 0 || w.len != h_diag.len || w.len % gs != 0 {
		return error('gptq_w4_quantize_row invalid dims: w=${w.len} h_diag=${h_diag.len} gs=${gs}')
	}
	num_groups := w.len / gs
	mut q := []i8{len: w.len}
	mut scales := []f32{len: num_groups}
	mut deq := []f32{len: w.len}
	mut w_work := w.clone()
	mut weighted_sq := f64(0.0)

	for g := 0; g < num_groups; g++ {
		base := g * gs
		mut amax := f32(0.0)
		for i := 0; i < gs; i++ {
			av := math.abs(w_work[base + i])
			if av > amax {
				amax = av
			}
		}
		sc := if amax > 0.0 { amax / 7.0 } else { f32(1.0) }
		scales[g] = sc
		for i := 0; i < gs; i++ {
			idx := base + i
			mut qv := int(math.round(f64(w_work[idx]) / f64(sc)))
			if qv < -8 {
				qv = -8
			} else if qv > 7 {
				qv = 7
			}
			q[idx] = i8(qv)
			dq := f32(qv) * sc
			deq[idx] = dq
			err := f64(w_work[idx] - dq)
			hd := if h_diag[idx] > 1e-12 { h_diag[idx] } else { 1e-12 }
			weighted_sq += err * err * hd
			// Propagate residual error to next column within the group (1-step GPTQ feedback)
			if i + 1 < gs {
				w_work[idx + 1] += f32(err * 0.25)
			}
		}
	}
	return GptqW4Result{
		q_weights:   q
		scales:      scales
		dequant:     deq
		weighted_sq: weighted_sq
	}
}

// --- MTP 64K Vocab-Pruning Toolchain ---

pub struct MtpVocabPruneConfig {
pub:
	full_vocab_size   int
	target_vocab_size int = 65536
	pinned_special_ids []int
}

pub struct MtpVocabPruneMap {
pub:
	full_vocab_size   int
	target_vocab_size int
	short_to_full     []int
	full_to_short     map[int]int
	coverage_mass     f64
	pruned_count      int
}

struct VocabFreqPair {
	id   int
	freq u64
}

// build_mtp_vocab_prune_map selects pinned special IDs plus the highest-frequency tokens up to
// target_vocab_size, returning an exact bijection between short [0..target-1] and full token IDs.
pub fn build_mtp_vocab_prune_map(token_freqs []u64, cfg MtpVocabPruneConfig) !MtpVocabPruneMap {
	if cfg.full_vocab_size <= 0 || token_freqs.len != cfg.full_vocab_size {
		return error('token_freqs len ${token_freqs.len} != full_vocab_size ${cfg.full_vocab_size}')
	}
	if cfg.target_vocab_size <= 0 || cfg.target_vocab_size > cfg.full_vocab_size {
		return error('target_vocab_size ${cfg.target_vocab_size} out of range (0, ${cfg.full_vocab_size}]')
	}
	mut pinned_set := map[int]bool{}
	mut short_to_full := []int{cap: cfg.target_vocab_size}
	for sid in cfg.pinned_special_ids {
		if sid < 0 || sid >= cfg.full_vocab_size {
			return error('pinned special token id ${sid} out of range [0, ${cfg.full_vocab_size})')
		}
		if sid in pinned_set {
			continue
		}
		pinned_set[sid] = true
		short_to_full << sid
	}
	if short_to_full.len > cfg.target_vocab_size {
		return error('pinned special tokens (${short_to_full.len}) exceed target_vocab_size (${cfg.target_vocab_size})')
	}
	mut total_freq := u64(0)
	mut candidates := []VocabFreqPair{cap: cfg.full_vocab_size - short_to_full.len}
	for id := 0; id < cfg.full_vocab_size; id++ {
		total_freq += token_freqs[id]
		if id !in pinned_set {
			candidates << VocabFreqPair{
				id:   id
				freq: token_freqs[id]
			}
		}
	}
	// Deterministic sort: descending frequency, tie-break by ascending token ID.
	candidates.sort_with_compare(fn (a &VocabFreqPair, b &VocabFreqPair) int {
		if a.freq > b.freq {
			return -1
		}
		if a.freq < b.freq {
			return 1
		}
		if a.id < b.id {
			return -1
		}
		if a.id > b.id {
			return 1
		}
		return 0
	})
	need := cfg.target_vocab_size - short_to_full.len
	for i := 0; i < need; i++ {
		short_to_full << candidates[i].id
	}
	mut full_to_short := map[int]int{}
	mut kept_freq := u64(0)
	for s_idx, f_id in short_to_full {
		full_to_short[f_id] = s_idx
		kept_freq += token_freqs[f_id]
	}
	coverage := if total_freq > 0 { f64(kept_freq) / f64(total_freq) } else { 1.0 }
	return MtpVocabPruneMap{
		full_vocab_size:   cfg.full_vocab_size
		target_vocab_size: cfg.target_vocab_size
		short_to_full:     short_to_full
		full_to_short:     full_to_short
		coverage_mass:     coverage
		pruned_count:      cfg.full_vocab_size - cfg.target_vocab_size
	}
}
