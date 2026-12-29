module methods

import math

pub const sparse_rejection_sum_tol = f64(1e-3)
pub const sparse_rejection_min_mass = f64(1e-30)

// SparseRejectionRowResult holds the lossless verification and recovery outcome
// for a single batch row of speculative draft tokens.
pub struct SparseRejectionRowResult {
pub:
	accepted_count          int
	recovered_token         int
	committed_tokens        []int
	used_sparse_draft       bool
	used_onehot_fallback    bool
	used_zero_mass_fallback bool
	residual_mass           f64
}

// SparseRejectionBatchInput describes a batch of [B, k+1, V] target distributions,
// [B, k] drafted token IDs, and [B, k, K] sparse draft supports and probabilities.
pub struct SparseRejectionBatchInput {
pub:
	batch_size          int
	draft_len           int
	vocab_size          int
	support_k           int
	target_probs        []f64
	draft_tokens        []int
	draft_support_ids   []int
	draft_support_probs []f64
	greedy              []bool
	u_accept            []f64
	u_recover           []f64
}

// softmax_logits_f64 converts a logit vector into a normalized probability
// distribution at the given temperature (temperature <= 0 yields one-hot argmax).
pub fn softmax_logits_f64(logits []f64, temperature f64) []f64 {
	n := logits.len
	mut probs := []f64{len: n}
	if n == 0 {
		return probs
	}
	mut max_v := -1.0e300
	mut max_i := 0
	mut has_finite := false
	for i, v in logits {
		if !math.is_nan(v) && !math.is_inf(v, 0) {
			if !has_finite || v > max_v {
				max_v = v
				max_i = i
				has_finite = true
			}
		}
	}
	if !has_finite {
		probs[0] = 1.0
		return probs
	}
	if temperature <= 0.0 {
		probs[max_i] = 1.0
		return probs
	}
	inv_t := 1.0 / temperature
	mut z := 0.0
	for i, v in logits {
		if !math.is_nan(v) && !math.is_inf(v, 0) {
			w := math.exp((v - max_v) * inv_t)
			probs[i] = w
			z += w
		}
	}
	if z <= 0.0 || math.is_nan(z) || math.is_inf(z, 0) {
		probs[max_i] = 1.0
		return probs
	}
	inv_z := 1.0 / z
	for i in 0 .. n {
		probs[i] *= inv_z
	}
	return probs
}

// sparse_draft_row_is_valid verifies that every sparse draft entry in a batch
// row is finite, non-negative, and that each draft step sums to 1 within 1e-3.
pub fn sparse_draft_row_is_valid(draft_support_probs []f64, row_offset int, draft_len int, support_k int) bool {
	if draft_len <= 0 || support_k <= 0 {
		return false
	}
	need := row_offset + draft_len * support_k
	if row_offset < 0 || need > draft_support_probs.len {
		return false
	}
	for j in 0 .. draft_len {
		base := row_offset + j * support_k
		mut row_sum := 0.0
		for m in 0 .. support_k {
			q := draft_support_probs[base + m]
			if math.is_nan(q) || math.is_inf(q, 0) || q < 0.0 {
				return false
			}
			row_sum += q
		}
		if math.abs(row_sum - 1.0) >= sparse_rejection_sum_tol {
			return false
		}
	}
	return true
}

// sparse_rejection_accept_step evaluates the division-free speculative
// acceptance criterion u * q_d < p_d, avoiding division by zero when q_d == 0.
@[inline]
pub fn sparse_rejection_accept_step(p_d f64, q_d f64, u f64) bool {
	if math.is_nan(p_d) || math.is_nan(q_d) || math.is_nan(u) {
		return false
	}
	if math.is_inf(p_d, 0) || math.is_inf(q_d, 0) || math.is_inf(u, 0) {
		return false
	}
	if p_d <= 0.0 || q_d < 0.0 {
		return false
	}
	u_clamped := if u < 0.0 {
		0.0
	} else if u > 1.0 {
		1.0
	} else {
		u
	}
	return u_clamped * q_d < p_d
}

// sparse_rejection_residual_dist constructs the normalized residual recovery
// distribution norm(max(0, p - q)) from either a validated sparse draft support
// or an exact one-hot draft fallback (q = e_{draft_tok}). When the residual
// mass is zero, it falls back directly to target_p.
pub fn sparse_rejection_residual_dist(target_p []f64, support_ids []int, support_probs []f64, draft_tok int, use_sparse bool) ([]f64, f64, bool) {
	v := target_p.len
	mut resid := []f64{len: v}
	for i in 0 .. v {
		p_i := target_p[i]
		resid[i] = if !math.is_nan(p_i) && !math.is_inf(p_i, 0) && p_i > 0.0 { p_i } else { 0.0 }
	}
	if use_sparse {
		n := if support_ids.len < support_probs.len { support_ids.len } else { support_probs.len }
		for m in 0 .. n {
			idx := support_ids[m]
			if idx >= 0 && idx < v {
				resid[idx] -= support_probs[m]
			}
		}
	} else {
		if draft_tok >= 0 && draft_tok < v {
			resid[draft_tok] -= 1.0
		}
	}
	mut z := 0.0
	for i in 0 .. v {
		if resid[i] < 0.0 {
			resid[i] = 0.0
		} else {
			z += resid[i]
		}
	}
	if z > sparse_rejection_min_mass {
		inv_z := 1.0 / z
		for i in 0 .. v {
			resid[i] *= inv_z
		}
		return resid, z, false
	}
	// Zero-mass residual fallback: sample directly from the target distribution.
	mut fallback := []f64{len: v}
	mut pz := 0.0
	for i in 0 .. v {
		p_i := target_p[i]
		val := if !math.is_nan(p_i) && !math.is_inf(p_i, 0) && p_i > 0.0 { p_i } else { 0.0 }
		fallback[i] = val
		pz += val
	}
	if pz > 0.0 {
		inv_pz := 1.0 / pz
		for i in 0 .. v {
			fallback[i] *= inv_pz
		}
	} else if v > 0 {
		fallback[0] = 1.0
	}
	return fallback, 0.0, true
}

// sample_categorical_f64 draws a token index from a discrete probability vector
// using uniform draw u in [0, 1).
pub fn sample_categorical_f64(probs []f64, u f64) int {
	if probs.len == 0 {
		return 0
	}
	mut target := u
	if target < 0.0 {
		target = 0.0
	} else if target >= 1.0 {
		target = 0.9999999999999999
	}
	mut cdf := 0.0
	mut last_pos := 0
	for i, p in probs {
		if p > 0.0 && !math.is_nan(p) {
			last_pos = i
			cdf += p
			if target < cdf {
				return i
			}
		}
	}
	return last_pos
}

fn argmax_f64_slice(vals []f64) int {
	if vals.len == 0 {
		return 0
	}
	mut best_i := 0
	mut best_v := -1.0e300
	mut found := false
	for i, v in vals {
		if !math.is_nan(v) && !math.is_inf(v, 0) {
			if !found || v > best_v {
				best_v = v
				best_i = i
				found = true
			}
		}
	}
	return best_i
}

// sparse_rejection_verify_batch runs lossless speculative verification and
// residual recovery across a batch of [B, k, K] sparse draft proposals.
pub fn sparse_rejection_verify_batch(inp SparseRejectionBatchInput) ![]SparseRejectionRowResult {
	b_sz := inp.batch_size
	k := inp.draft_len
	v := inp.vocab_size
	sup_k := inp.support_k
	if b_sz < 0 || k <= 0 || v <= 0 || sup_k < 0 {
		return error('invalid SparseRejectionBatchInput dimensions')
	}
	if b_sz == 0 {
		return []SparseRejectionRowResult{}
	}
	bk_i64 := i64(b_sz) * i64(k)
	if bk_i64 > i64(max_int) {
		return error('SparseRejectionBatchInput b*k overflows int')
	}
	if i64(b_sz) * i64(k + 1) > i64(max_int) / i64(v) {
		return error('SparseRejectionBatchInput b*(k+1)*v overflows int')
	}
	if sup_k > 0 && bk_i64 > i64(max_int) / i64(sup_k) {
		return error('SparseRejectionBatchInput b*k*sup_k overflows int')
	}
	req_target := int(i64(b_sz) * i64(k + 1) * i64(v))
	req_bk := int(bk_i64)
	if inp.target_probs.len < req_target {
		return error('target_probs length ${inp.target_probs.len} < required ${req_target}')
	}
	if inp.draft_tokens.len < req_bk {
		return error('draft_tokens length ${inp.draft_tokens.len} < required ${req_bk}')
	}
	if inp.u_accept.len < req_bk {
		return error('u_accept length ${inp.u_accept.len} < required ${req_bk}')
	}
	if inp.u_recover.len < b_sz {
		return error('u_recover length ${inp.u_recover.len} < required ${b_sz}')
	}

	mut results := []SparseRejectionRowResult{cap: b_sz}
	for b in 0 .. b_sz {
		is_greedy := b < inp.greedy.len && inp.greedy[b]
		row_sup_off := b * k * sup_k
		has_support_bufs := sup_k > 0 && row_sup_off + k * sup_k <= inp.draft_support_ids.len
			&& row_sup_off + k * sup_k <= inp.draft_support_probs.len
		ok_sparse := !is_greedy && has_support_bufs
			&& sparse_draft_row_is_valid(inp.draft_support_probs, row_sup_off, k, sup_k)

		mut accepted := 0
		for j in 0 .. k {
			p_off := (b * (k + 1) + j) * v
			p_row := inp.target_probs[p_off..p_off + v]
			d_tok := inp.draft_tokens[b * k + j]
			mut step_accept := false
			if d_tok >= 0 && d_tok < v {
				if is_greedy {
					step_accept = (d_tok == argmax_f64_slice(p_row))
				} else {
					p_d := p_row[d_tok]
					mut q_d := 1.0
					if ok_sparse {
						q_d = 0.0
						s_off := row_sup_off + j * sup_k
						for m in 0 .. sup_k {
							if inp.draft_support_ids[s_off + m] == d_tok {
								q_d += inp.draft_support_probs[s_off + m]
							}
						}
					}
					u := inp.u_accept[b * k + j]
					step_accept = sparse_rejection_accept_step(p_d, q_d, u)
				}
			}
			if step_accept {
				accepted++
			} else {
				break
			}
		}

		rejected := accepted < k
		slot := if rejected { accepted } else { k - 1 }
		p_rec_off := (b * (k + 1) + accepted) * v
		p_rec := inp.target_probs[p_rec_off..p_rec_off + v]

		mut recovered := 0
		mut resid_mass := 1.0
		mut used_zero_fallback := false
		if is_greedy {
			recovered = argmax_f64_slice(p_rec)
		} else if !rejected {
			// All k draft tokens accepted: sample bonus token directly from p[b, k].
			recovered = sample_categorical_f64(p_rec, inp.u_recover[b])
		} else {
			d_slot := inp.draft_tokens[b * k + slot]
			mut sup_ids := []int{}
			mut sup_probs := []f64{}
			if ok_sparse {
				s_off := row_sup_off + slot * sup_k
				sup_ids = inp.draft_support_ids[s_off..s_off + sup_k]
				sup_probs = inp.draft_support_probs[s_off..s_off + sup_k]
			}
			rec_dist, z_mass, z_fb := sparse_rejection_residual_dist(p_rec, sup_ids, sup_probs,
				d_slot, ok_sparse)
			resid_mass = z_mass
			used_zero_fallback = z_fb
			recovered = sample_categorical_f64(rec_dist, inp.u_recover[b])
		}

		mut committed := []int{cap: accepted + 1}
		for j in 0 .. accepted {
			committed << inp.draft_tokens[b * k + j]
		}
		committed << recovered

		results << SparseRejectionRowResult{
			accepted_count:          accepted
			recovered_token:         recovered
			committed_tokens:        committed
			used_sparse_draft:       ok_sparse
			used_onehot_fallback:    !is_greedy && !ok_sparse
			used_zero_mass_fallback: used_zero_fallback
			residual_mass:           resid_mass
		}
	}
	return results
}
