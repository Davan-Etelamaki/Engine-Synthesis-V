module methods

import math

// D6-06: Coupled draft sampling (Gumbel-max coupling + mirrored 4096 penalty ring +
// probability threshold) & gated speculative proposals with lossless target measure &
// prefix-only rescue.

pub const mirrored_penalty_ring_cap = 4096

@[inline]
fn splitmix64(x u64) u64 {
	mut z := x + 0x9e3779b97f4a7c15
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

// uniform_open_unit maps (seed, seq_pos, vocab_id) deterministically to u in (0, 1).
@[inline]
pub fn uniform_open_unit(seed u64, seq_pos u64, vocab_id u64) f64 {
	h := splitmix64(seed ^ (seq_pos * 0xd6e8feb86659fd93) ^ (vocab_id * 0xa5a3564e27f8862d))
	// Top 53 bits mapped to (0, 1), strictly avoiding 0.0 and 1.0 for -ln(-ln(u)).
	mant := h >> 11
	return (f64(mant) + 0.5) / f64(u64(1) << 53)
}

// gumbel_noise_for_pos computes standard Gumbel(0, 1) noise g = -ln(-ln(u)) keyed by (seed, seq_pos, vocab_id).
@[inline]
pub fn gumbel_noise_for_pos(seed u64, seq_pos u64, vocab_id u64) f64 {
	u := uniform_open_unit(seed, seq_pos, vocab_id)
	return -math.log(-math.log(u))
}

// sample_coupled_gumbel returns (argmax_i (log_probs[i] + g_i), best_key) using
// position-keyed Gumbel-max coupling. Sharing (seed, seq_pos) between draft q and
// target p couples their draws while preserving exact marginals.
pub fn sample_coupled_gumbel(log_probs []f64, seed u64, seq_pos u64) (int, f64) {
	if log_probs.len == 0 {
		return -1, -1e300
	}
	mut best_idx := 0
	mut best_val := log_probs[0] + gumbel_noise_for_pos(seed, seq_pos, 0)
	for i := 1; i < log_probs.len; i++ {
		val := log_probs[i] + gumbel_noise_for_pos(seed, seq_pos, u64(i))
		if val > best_val {
			best_val = val
			best_idx = i
		}
	}
	return best_idx, best_val
}

// sample_coupled_gumbel_f32 is a zero-allocation live entry point over f32 logits.
// When temp <= 0, returns greedy argmax; otherwise couples draft and target draws
// via position-keyed Gumbel-max noise over scaled logits (constant logZ cancels).
pub fn sample_coupled_gumbel_f32(logits []f32, temp f32, seed u64, seq_pos u64) (int, f64) {
	if logits.len == 0 {
		return -1, -1e300
	}
	if temp <= f32(0.0) {
		mut best_idx := 0
		mut best_val := f64(logits[0])
		for i := 1; i < logits.len; i++ {
			v := f64(logits[i])
			if v > best_val {
				best_val = v
				best_idx = i
			}
		}
		return best_idx, best_val
	}
	inv_t := 1.0 / f64(temp)
	mut best_idx := 0
	mut best_val := f64(logits[0]) * inv_t + gumbel_noise_for_pos(seed, seq_pos, 0)
	for i := 1; i < logits.len; i++ {
		val := f64(logits[i]) * inv_t + gumbel_noise_for_pos(seed, seq_pos, u64(i))
		if val > best_val {
			best_val = val
			best_idx = i
		}
	}
	return best_idx, best_val
}

// MirroredPenaltyRing maintains a committed 4096-token penalty ring plus a speculative
// mirror window so draft-time and verify-time repetition/frequency/presence penalties
// are bit-identical, and rollbacks leave committed counts completely untouched.
pub struct MirroredPenaltyRing {
pub:
	cap int = mirrored_penalty_ring_cap
pub mut:
	ring           []u32
	ring_len       int
	ring_head      int
	commit_counts  map[u32]int
	spec_tokens    []u32
	spec_counts    map[u32]int
}

pub fn new_mirrored_penalty_ring(cap int) MirroredPenaltyRing {
	c := if cap > 0 { cap } else { mirrored_penalty_ring_cap }
	return MirroredPenaltyRing{
		cap:           c
		ring:          []u32{len: c}
		commit_counts: map[u32]int{}
		spec_tokens:   []u32{cap: 64}
		spec_counts:   map[u32]int{}
	}
}

pub fn (mut m MirroredPenaltyRing) commit_push(tok u32) {
	if m.ring_len == m.cap {
		old := m.ring[m.ring_head]
		if cnt := m.commit_counts[old] {
			if cnt <= 1 {
				m.commit_counts.delete(old)
			} else {
				m.commit_counts[old] = cnt - 1
			}
		}
	} else {
		m.ring_len++
	}
	m.ring[m.ring_head] = tok
	m.ring_head = (m.ring_head + 1) % m.cap
	m.commit_counts[tok] = (m.commit_counts[tok] or { 0 }) + 1
}

pub fn (mut m MirroredPenaltyRing) spec_push(tok u32) {
	m.spec_tokens << tok
	m.spec_counts[tok] = (m.spec_counts[tok] or { 0 }) + 1
}

pub fn (mut m MirroredPenaltyRing) spec_rollback() {
	m.spec_tokens.clear()
	m.spec_counts.clear()
}

pub fn (mut m MirroredPenaltyRing) spec_commit(accepted int) {
	lim := if accepted < 0 {
		0
	} else if accepted > m.spec_tokens.len {
		m.spec_tokens.len
	} else {
		accepted
	}
	for i := 0; i < lim; i++ {
		m.commit_push(m.spec_tokens[i])
	}
	m.spec_rollback()
}

pub fn (m &MirroredPenaltyRing) effective_count(tok u32) int {
	return (m.commit_counts[tok] or { 0 }) + (m.spec_counts[tok] or { 0 })
}

// apply_penalties applies repetition, frequency, and presence penalties identically
// across committed + mirrored speculative tokens.
pub fn (m &MirroredPenaltyRing) apply_penalties(logits []f64, repeat_penalty f64, freq_penalty f64, presence_penalty f64) []f64 {
	mut out := logits.clone()
	for i := 0; i < out.len; i++ {
		cnt := m.effective_count(u32(i))
		if cnt <= 0 {
			continue
		}
		if repeat_penalty > 0.0 && repeat_penalty != 1.0 {
			if out[i] > 0.0 {
				out[i] /= repeat_penalty
			} else {
				out[i] *= repeat_penalty
			}
		}
		if freq_penalty != 0.0 {
			out[i] -= freq_penalty * f64(cnt)
		}
		if presence_penalty != 0.0 {
			out[i] -= presence_penalty
		}
	}
	return out
}

// spec_prob_gate implements probability threshold gating for speculative proposals.
pub fn spec_prob_gate(target_prob f64, draft_prob f64, min_spec_prob f64) bool {
	if min_spec_prob <= 0.0 {
		return true
	}
	if draft_prob <= 0.0 || target_prob <= 0.0 {
		return false
	}
	accept_prob := if target_prob < draft_prob { target_prob / draft_prob } else { 1.0 }
	return accept_prob >= min_spec_prob
}

// exact_residual_probs computes the exact lossless residual distribution
// r(i) = max(0, p[i] - q[i]) / sum_j max(0, p[j] - q[j]).
// Returns (residual_probs, total_residual_mass Z).
pub fn exact_residual_probs(p []f64, q []f64) ([]f64, f64) {
	n := if p.len < q.len { p.len } else { q.len }
	if n == 0 {
		return []f64{}, 0.0
	}
	mut diff := []f64{len: n}
	mut z := 0.0
	for i := 0; i < n; i++ {
		d := p[i] - q[i]
		if d > 0.0 {
			diff[i] = d
			z += d
		}
	}
	if z <= 1e-15 {
		return []f64{len: n, init: 0.0}, 0.0
	}
	for i := 0; i < n; i++ {
		diff[i] /= z
	}
	return diff, z
}

// exact_marginal_output_dist computes the analytical output distribution of gated
// speculative verification for every token v:
//   With gate probability g in [0, 1]:
//     P_out(v) = (1 - g) * p(v) + g * [ q(v) * min(1, p(v)/q(v)) + P_rej * r(v) ]
// where P_rej = 1 - sum_u min(p(u), q(u)) = Z and r(v) = max(0, p(v) - q(v)) / Z.
// Mathematically P_out(v) == p(v) identically for every token v and every g in [0, 1].
pub fn exact_marginal_output_dist(p []f64, q []f64, gate_prob f64) []f64 {
	n := if p.len < q.len { p.len } else { q.len }
	if n == 0 {
		return []f64{}
	}
	g := if gate_prob < 0.0 { 0.0 } else if gate_prob > 1.0 { 1.0 } else { gate_prob }
	res, z := exact_residual_probs(p, q)
	mut out := []f64{len: n}
	for i := 0; i < n; i++ {
		acc_mass := if p[i] < q[i] { p[i] } else { q[i] }
		spec_mass := acc_mass + z * res[i]
		out[i] = (1.0 - g) * p[i] + g * spec_mass
	}
	return out
}

pub struct GatedVerifyResult {
pub:
	accepted      bool
	emitted_token int
	accept_prob   f64
	gate_passed   bool
}

fn sample_categorical(probs []f64, u f64) int {
	if probs.len == 0 {
		return -1
	}
	mut cdf := 0.0
	for i, pr in probs {
		if pr > 0.0 {
			cdf += pr
			if u <= cdf {
				return i
			}
		}
	}
	return probs.len - 1
}

// verify_gated_proposal executes one step of gated speculative verification with
// lossless target measure (standard rejection sampling with exact max(0, p-q) residual).
// If `gate_open` is false, draws directly from exact target `p`.
pub fn verify_gated_proposal(p []f64, q []f64, draft_tok int, gate_open bool, u_accept f64, u_fallback f64) GatedVerifyResult {
	if p.len == 0 || p.len != q.len {
		return GatedVerifyResult{
			accepted:      false
			emitted_token: -1
			accept_prob:   0.0
			gate_passed:   false
		}
	}
	if !gate_open || draft_tok < 0 || draft_tok >= p.len {
		return GatedVerifyResult{
			accepted:      false
			emitted_token: sample_categorical(p, u_fallback)
			accept_prob:   0.0
			gate_passed:   false
		}
	}
	px := p[draft_tok]
	qx := q[draft_tok]
	alpha := if qx <= 1e-15 {
		if px > 0.0 { 1.0 } else { 0.0 }
	} else if px >= qx {
		1.0
	} else {
		px / qx
	}
	if u_accept < alpha {
		return GatedVerifyResult{
			accepted:      true
			emitted_token: draft_tok
			accept_prob:   alpha
			gate_passed:   true
		}
	}
	res, z := exact_residual_probs(p, q)
	tok := if z > 1e-15 {
		sample_categorical(res, u_fallback)
	} else {
		sample_categorical(p, u_fallback)
	}
	return GatedVerifyResult{
		accepted:      false
		emitted_token: tok
		accept_prob:   alpha
		gate_passed:   true
	}
}

pub struct PrefixRescueResult {
pub:
	rescued_tokens []u32
	rescued_len    int
	dropped_len    int
	full_pass      bool
}

// prefix_only_rescue salvages the maximal contiguous prefix of a multi-token proposal
// whose per-position gate probabilities meet `min_gate_prob`, instead of discarding
// the entire draft when a later position fails the gate.
pub fn prefix_only_rescue(proposed []u32, gate_probs []f64, min_gate_prob f64) PrefixRescueResult {
	if proposed.len == 0 {
		return PrefixRescueResult{}
	}
	lim := if proposed.len < gate_probs.len { proposed.len } else { gate_probs.len }
	mut keep := 0
	for i := 0; i < lim; i++ {
		if gate_probs[i] >= min_gate_prob {
			keep++
		} else {
			break
		}
	}
	return PrefixRescueResult{
		rescued_tokens: proposed[..keep].clone()
		rescued_len:    keep
		dropped_len:    proposed.len - keep
		full_pass:      keep == proposed.len
	}
}

// supports_coupled_tree_verify reports whether coupled non-greedy tree verification
// can verify proposals at (temp, eff_temp) without dropping to linear verify.
pub fn supports_coupled_tree_verify(temp f32, eff_temp f32) bool {
	return temp >= f32(0.0) && eff_temp >= f32(0.0)
}

pub struct CoupledTreeVerifyResult {
pub:
	path       []i32
	accepted   []u32
	bonus      u32
	non_greedy bool
}

// verify_tree_coupled_non_greedy performs lossless speculative tree verification
// for temp > 0 using exact min(1, p(d)/q(d)) acceptance and residual sampling on
// rejection, falling back to greedy argmax matching when temp <= 0.
pub fn verify_tree_coupled_non_greedy(tree_toks []u32, parent_idx []i32, target_probs [][]f64, draft_probs [][]f64, temp f32, seed u64, base_pos u64) CoupledTreeVerifyResult {
	if tree_toks.len == 0 || target_probs.len == 0 {
		return CoupledTreeVerifyResult{
			non_greedy: temp > f32(0.0)
		}
	}
	mut path := [i32(0)]
	mut accepted := []u32{cap: tree_toks.len}
	mut bonus := u32(0)
	mut cur := 0
	is_non_greedy := temp > f32(0.0)
	for d := 0; d < tree_toks.len; d++ {
		if cur < 0 || cur >= target_probs.len || target_probs[cur].len == 0 {
			break
		}
		mut children := []int{cap: 4}
		for c := 1; c < tree_toks.len && c < parent_idx.len; c++ {
			if int(parent_idx[c]) == cur {
				children << c
			}
		}
		if !is_non_greedy {
			mut best_tok := 0
			mut best_p := target_probs[cur][0]
			for i := 1; i < target_probs[cur].len; i++ {
				if target_probs[cur][i] > best_p {
					best_p = target_probs[cur][i]
					best_tok = i
				}
			}
			mut matched := false
			for c in children {
				if tree_toks[c] == u32(best_tok) {
					accepted << tree_toks[c]
					path << i32(c)
					cur = c
					matched = true
					break
				}
			}
			if !matched {
				bonus = u32(best_tok)
				break
			}
			continue
		}
		if children.len == 0 {
			u_leaf := uniform_open_unit(seed ^ 0x9e3779b97f4a7c15, base_pos + u64(d), u64(cur))
			bonus = u32(sample_categorical(target_probs[cur], u_leaf))
			break
		}
		mut p_rem := target_probs[cur].clone()
		mut matched := false
		for c in children {
			tok := int(tree_toks[c])
			px := if tok >= 0 && tok < p_rem.len { p_rem[tok] } else { 0.0 }
			qx := if cur < draft_probs.len && tok >= 0 && tok < draft_probs[cur].len {
				draft_probs[cur][tok]
			} else {
				1.0
			}
			alpha := if qx <= 1e-15 {
				if px > 0.0 { 1.0 } else { 0.0 }
			} else if px >= qx {
				1.0
			} else {
				px / qx
			}
			u_acc := uniform_open_unit(seed, base_pos + u64(d), u64(c))
			if u_acc < alpha {
				accepted << tree_toks[c]
				path << i32(c)
				cur = c
				matched = true
				break
			}
			if children.len == 1 && cur < draft_probs.len && draft_probs[cur].len == p_rem.len {
				res_p, z := exact_residual_probs(p_rem, draft_probs[cur])
				if z > 1e-15 {
					p_rem = res_p.clone()
				}
			} else if tok >= 0 && tok < p_rem.len {
				p_rem[tok] = if p_rem[tok] > qx { p_rem[tok] - qx } else { 0.0 }
			}
		}
		if matched {
			continue
		}
		mut sum_rem := 0.0
		for v in p_rem {
			if v > 0.0 {
				sum_rem += v
			}
		}
		u_fb := uniform_open_unit(seed ^ 0x9e3779b97f4a7c15, base_pos + u64(d), u64(cur))
		if sum_rem > 1e-15 {
			for i := 0; i < p_rem.len; i++ {
				p_rem[i] /= sum_rem
			}
			bonus = u32(sample_categorical(p_rem, u_fb))
		} else {
			bonus = u32(sample_categorical(target_probs[cur], u_fb))
		}
		break
	}
	return CoupledTreeVerifyResult{
		path:       path
		accepted:   accepted
		bonus:      bonus
		non_greedy: is_non_greedy
	}
}
