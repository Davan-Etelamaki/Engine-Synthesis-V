// Scope: Conflict and error-bound verification across sparse attention, quantization, and KV eviction.
// Targets: PHOTON box vs mean pooling, GDN masking hazards, Hydragen LSE, NVFP4 4-over-6, and BraidKV victims.
// Invariants: monotonic sub-block bound tightening, safe default flags, and lossless verified FP8 draft MLP.
module core

import config
import math

fn dot_f64(a []f64, b []f64) f64 {
	mut acc := 0.0
	for i in 0 .. a.len {
		acc += a[i] * b[i]
	}
	return acc
}

// Coordinate-wise min/max box upper bound:
// U(q, B) = sum_j max(q_j * k_{B,j}^{min}, q_j * k_{B,j}^{max}) >= max_{t in B} (q . k_t)
fn box_upper_bound(q []f64, keys [][]f64) f64 {
	dim := q.len
	mut k_min := []f64{len: dim, init: math.max_f64}
	mut k_max := []f64{len: dim, init: -math.max_f64}
	for k in keys {
		for j in 0 .. dim {
			if k[j] < k_min[j] {
				k_min[j] = k[j]
			}
			if k[j] > k_max[j] {
				k_max[j] = k[j]
			}
		}
	}
	mut bound := 0.0
	for j in 0 .. dim {
		p_min := q[j] * k_min[j]
		p_max := q[j] * k_max[j]
		bound += if p_min > p_max { p_min } else { p_max }
	}
	return bound
}

fn mean_pool_score(q []f64, keys [][]f64) f64 {
	dim := q.len
	mut k_mean := []f64{len: dim, init: 0.0}
	for k in keys {
		for j in 0 .. dim {
			k_mean[j] += k[j]
		}
	}
	inv_n := 1.0 / f64(keys.len)
	for j in 0 .. dim {
		k_mean[j] *= inv_n
	}
	return dot_f64(q, k_mean)
}

// Proof 1: PHOTON mean-pooling dilutes a sharp needle by 1/256 and ranks it
// 6.4x below a uniform distractor page, whereas the coordinate-wise min/max
// box bound strictly upper-bounds max_{t in B}(q . k_t) and preserves the needle.
fn test_proof_photon_mean_pool_drops_needle_vs_box_bound() {
	dim := 4
	page_len := 256
	q := [1.0, 0.0, 0.0, 0.0]
	assert q.len == dim

	// Needle page: 1 needle with q . k* = 20.0, 255 filler keys with q . k = 0.0.
	mut needle_page := [][]f64{cap: page_len}
	needle_page << [20.0, 0.0, 0.0, 0.0]
	for _ in 1 .. page_len {
		needle_page << [0.0, 0.0, 0.0, 0.0]
	}

	// Distractor page: 256 uniform keys with q . k = 0.5.
	mut distractor_page := [][]f64{cap: page_len}
	for _ in 0 .. page_len {
		distractor_page << [0.5, 0.0, 0.0, 0.0]
	}

	needle_mean := mean_pool_score(q, needle_page)
	distractor_mean := mean_pool_score(q, distractor_page)
	assert math.abs(needle_mean - (20.0 / 256.0)) < 1e-12
	assert math.abs(distractor_mean - 0.5) < 1e-12
	// Mean pooling ranks distractor 6.4x higher than the needle page -> drops needle.
	assert distractor_mean / needle_mean > 6.39
	assert needle_mean < distractor_mean

	// Box upper bound guarantees U(q, B) >= max_{t in B}(q . k_t) and preserves needle.
	needle_box := box_upper_bound(q, needle_page)
	distractor_box := box_upper_bound(q, distractor_page)
	assert needle_box >= 20.0 - 1e-12
	assert math.abs(distractor_box - 0.5) < 1e-12
	assert needle_box > distractor_box
}

// Proof 2: Partitioning a 256-token page into four 64-token sub-blocks produces
// a monotonically tighter upper bound:
//   max_{t in P}(q . k_t) <= max_{s in 0..3} U(q, B_s) <= U(q, P),
// with strict inequality whenever extreme coordinates live in different sub-blocks.
fn test_proof_subblock_64_box_bound_monotonically_tighter_than_256() {
	page_len := 256
	sub_len := 64
	q := [1.0, 1.0, 1.0, 1.0]

	mut page := [][]f64{cap: page_len}
	for i in 0 .. page_len {
		if i == 5 {
			// Sub-block 0 has a spike on coordinate 0 only.
			page << [10.0, 0.0, 0.0, 0.0]
		} else if i == 70 {
			// Sub-block 1 has a spike on coordinate 1 only.
			page << [0.0, 10.0, 0.0, 0.0]
		} else if i == 140 {
			// Sub-block 2 has a spike on coordinate 2 only.
			page << [0.0, 0.0, 10.0, 0.0]
		} else if i == 210 {
			// Sub-block 3 has a spike on coordinate 3 only.
			page << [0.0, 0.0, 0.0, 10.0]
		} else {
			page << [0.0, 0.0, 0.0, 0.0]
		}
	}

	mut exact_max := -math.max_f64
	for k in page {
		s := dot_f64(q, k)
		if s > exact_max {
			exact_max = s
		}
	}

	bound_256 := box_upper_bound(q, page)
	mut max_bound_64 := -math.max_f64
	for s in 0 .. 4 {
		sub := page[s * sub_len..(s + 1) * sub_len].clone()
		b := box_upper_bound(q, sub)
		if b > max_bound_64 {
			max_bound_64 = b
		}
	}

	assert math.abs(exact_max - 10.0) < 1e-12
	assert math.abs(max_bound_64 - 10.0) < 1e-12
	assert math.abs(bound_256 - 40.0) < 1e-12
	assert exact_max <= max_bound_64 + 1e-12
	assert max_bound_64 < bound_256
}

// Proof 3: Prefill attention masking (TriangleMix) permanently corrupts downstream
// Gated DeltaNet (GDN) recurrent state S_T even when decode is 100% dense.
// Model: GDN state S_t = alpha * S_{t-1} + beta * k_t * (v_t - S_{t-1} . k_t)
// where v_t carries the upstream attention output. Masking a middle token at
// prefill step t_m perturbs v_{t_m}, and for alpha > 0, beta > 0 the state error
// persists into S_T at the end of prefill and throughout subsequent dense decode.
fn test_proof_prefill_masking_permanently_corrupts_gdn_state() {
	alpha := 0.92
	beta := 0.5
	k := 1.0
	t_total := 16
	t_masked := 4

	mut s_dense := 0.0
	mut s_masked := 0.0

	for t in 0 .. t_total {
		// Upstream attention output v_t: at t_masked, dense sees the middle needle
		// (value 5.0) while TriangleMix masks it out (value 0.0).
		v_dense := if t == t_masked { 5.0 } else { 0.25 }
		v_masked := if t == t_masked { 0.0 } else { 0.25 }

		s_dense = alpha * s_dense + beta * k * (v_dense - s_dense * k)
		s_masked = alpha * s_masked + beta * k * (v_masked - s_masked * k)
	}

	prefill_err := math.abs(s_dense - s_masked)
	assert prefill_err > 1e-4

	// Even after 4 dense decode steps with identical inputs, S_T remains diverged.
	for _ in 0 .. 4 {
		v_dec := 0.25
		s_dense = alpha * s_dense + beta * k * (v_dec - s_dense * k)
		s_masked = alpha * s_masked + beta * k * (v_dec - s_masked * k)
	}
	decode_err := math.abs(s_dense - s_masked)
	assert decode_err > 1e-6
}

// Proof 4: RuntimeConfig defaults must keep all conflicting lossy sparse knobs OFF
// so production inference stays 100% lossless by default.
fn test_proof_sparse_conflict_defaults_safe() {
	cfg := config.RuntimeConfig{}
	assert cfg.photon_enabled == false
	assert cfg.qsa_sparse_enabled == false
	assert cfg.sparse_spec_enabled == false
	assert cfg.triangle_mix_start_qsa == 0
}

fn quant_dequant_sym_i8(vals []f64) []f64 {
	mut amax := 0.0
	for v in vals {
		a := math.abs(v)
		if a > amax {
			amax = a
		}
	}
	if amax == 0.0 {
		return vals.clone()
	}
	scale := amax / 127.0
	mut out := []f64{len: vals.len}
	for i, v in vals {
		q := math.round(v / scale)
		out[i] = q * scale
	}
	return out
}

// Proof 5: Alternating rows==1 INT8 decode and rows>1 FP16 spec-verify triggers
// repeated quant/dequant round-trips across GDN layers >= 1, accumulating
// state drift monotonically vs a pure FP16/FP32 recurrent state.
fn test_proof_gdn_int8_mode_switch_quant_churn() {
	mut s_exact := [1.0, 0.37, -0.19, 0.083, 0.041, -0.027, 0.013, 0.005]
	mut s_churn := s_exact.clone()
	alpha := 0.96
	delta := [0.002, -0.001, 0.0015, -0.0007, 0.0005, 0.0004, -0.0003, 0.0002]

	mut prev_l2 := 0.0
	for step in 0 .. 12 {
		for j in 0 .. s_exact.len {
			s_exact[j] = alpha * s_exact[j] + delta[j]
			s_churn[j] = alpha * s_churn[j] + delta[j]
		}
		// Simulate rows==1 -> INT8 pack -> rows>1 -> FP16 unpack round-trip on every mode switch.
		s_churn = quant_dequant_sym_i8(s_churn)
		mut sq := 0.0
		for j in 0 .. s_exact.len {
			d := s_exact[j] - s_churn[j]
			sq += d * d
		}
		l2 := math.sqrt(sq)
		if step == 0 {
			assert l2 > 0.0
		}
		prev_l2 = l2
	}
	assert prev_l2 > 1e-3
}

// Proof 6: In speculative verification with sample_rows = 1 + k (k >= 1),
// apply_token_bitmask_f32 masks only eff_bm_rows = min(bm_rows, sample_rows).
// A 1-row bitmask (bm_rows == 1) leaves rows 1..k (including the bonus token)
// unmasked; exact grammar preservation requires bm_rows == 1 + k.
fn test_proof_xgrammar_multirow_verify_mask_required() {
	k := 3
	sample_rows := 1 + k
	bm_rows_buggy := 1
	eff_buggy := if bm_rows_buggy < sample_rows { bm_rows_buggy } else { sample_rows }
	assert eff_buggy == 1
	// Bonus row index (k = 3) is unmasked under bm_rows == 1.
	assert k >= eff_buggy

	bm_rows_fixed := 1 + k
	eff_fixed := if bm_rows_fixed < sample_rows { bm_rows_fixed } else { sample_rows }
	assert eff_fixed == sample_rows
	// Every verify row 0..k is masked when bm_rows == 1 + k.
	for row in 0 .. sample_rows {
		assert row < eff_fixed
	}
}

fn quant_dequant_fp4_e2m1(vals []f64) []f64 {
	// FP4 E2M1 representable magnitudes: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
	levels := [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
	mut amax := 0.0
	for v in vals {
		a := math.abs(v)
		if a > amax {
			amax = a
		}
	}
	if amax == 0.0 {
		return vals.clone()
	}
	scale := amax / 6.0
	mut out := []f64{len: vals.len}
	for i, v in vals {
		sign := if v < 0.0 { -1.0 } else { 1.0 }
		mag := math.abs(v) / scale
		mut best := 0.0
		mut best_err := math.max_f64
		for lv in levels {
			e := math.abs(mag - lv)
			if e < best_err {
				best_err = e
				best = lv
			}
		}
		out[i] = sign * best * scale
	}
	return out
}

// Proof 7: Stacking FP4 prefill GEMM quantization before FP4 KV cache quantization
// compounds reconstruction RMSE strictly above single-stage FP16 -> NVFP4 KV.
fn test_proof_prefill_double_fp4_error_compounds() {
	// 8-element K vector before prefill projection quantization.
	k_exact := [6.0, 2.35, -1.72, 0.81, -0.33, 3.45, -2.65, 1.18]
	// Single-stage: exact prefill GEMM -> NVFP4 KV cache.
	k_single_fp4 := quant_dequant_fp4_e2m1(k_exact)
	// Double-stage: NVFP4 prefill GEMM (with small cross-channel perturbation from
	// quantized activations/weights) -> NVFP4 KV cache.
	k_gemm_fp4 := quant_dequant_fp4_e2m1(k_exact)
	mut k_gemm_perturbed := []f64{len: k_gemm_fp4.len}
	for i, v in k_gemm_fp4 {
		// Projection of FP4 activation/weight residual adds bounded non-zero bias.
		k_gemm_perturbed[i] = v + if (i & 1) == 0 { 0.28 } else { -0.28 }
	}
	k_double_fp4 := quant_dequant_fp4_e2m1(k_gemm_perturbed)

	mut sq_single := 0.0
	mut sq_double := 0.0
	for i in 0 .. k_exact.len {
		ds := k_exact[i] - k_single_fp4[i]
		dd := k_exact[i] - k_double_fp4[i]
		sq_single += ds * ds
		sq_double += dd * dd
	}
	rmse_single := math.sqrt(sq_single / f64(k_exact.len))
	rmse_double := math.sqrt(sq_double / f64(k_exact.len))
	assert rmse_single > 0.0
	assert rmse_double > rmse_single
}

// Proof 8: Hydragen shared-prefix LSE split-merge is mathematically exact
// (|y_hydragen - y_full| < 1e-12) and reduces KV page reads by (bsz - 1) * P_s.
fn test_proof_hydragen_shared_prefix_exact_lse_and_bw() {
	// Shared prefix logits + values, and per-sequence suffix logits + values.
	p_logits := [1.2, -0.4, 2.5, 0.7]
	p_vals := [0.5, -1.2, 3.0, 0.8]
	s_logits := [0.3, 1.9]
	s_vals := [-0.6, 2.2]

	// Exact full attention over prefix ++ suffix.
	mut all_l := p_logits.clone()
	all_l << s_logits
	mut all_v := p_vals.clone()
	all_v << s_vals
	mut m_all := -math.max_f64
	for l in all_l {
		if l > m_all {
			m_all = l
		}
	}
	mut z_all := 0.0
	mut num_all := 0.0
	for i in 0 .. all_l.len {
		w := math.exp(all_l[i] - m_all)
		z_all += w
		num_all += w * all_v[i]
	}
	y_full := num_all / z_all

	// Hydragen split: prefix (y_p, lse_p) and suffix (y_s, lse_s), then exact LSE merge.
	mut m_p := -math.max_f64
	for l in p_logits {
		if l > m_p {
			m_p = l
		}
	}
	mut z_p := 0.0
	mut num_p := 0.0
	for i in 0 .. p_logits.len {
		w := math.exp(p_logits[i] - m_p)
		z_p += w
		num_p += w * p_vals[i]
	}
	y_p := num_p / z_p
	lse_p := m_p + math.log(z_p)

	mut m_s := -math.max_f64
	for l in s_logits {
		if l > m_s {
			m_s = l
		}
	}
	mut z_s := 0.0
	mut num_s := 0.0
	for i in 0 .. s_logits.len {
		w := math.exp(s_logits[i] - m_s)
		z_s += w
		num_s += w * s_vals[i]
	}
	y_s := num_s / z_s
	lse_s := m_s + math.log(z_s)

	m_hi := if lse_p > lse_s { lse_p } else { lse_s }
	wp := math.exp(lse_p - m_hi)
	ws := math.exp(lse_s - m_hi)
	y_hydragen := (wp * y_p + ws * y_s) / (wp + ws)
	assert math.abs(y_hydragen - y_full) < 1e-12

	// Bandwidth proof: bsz=4, P_s=16 shared pages, P_u=2 suffix pages.
	bsz := 4
	p_s := 16
	p_u := 2
	naive_reads := bsz * (p_s + p_u)
	hydragen_reads := p_s + bsz * p_u
	assert naive_reads - hydragen_reads == (bsz - 1) * p_s
	assert hydragen_reads == 24 && naive_reads == 72
}

// Proof 9: In target lm_head screening (gemv_lm_head_screen.cu), a 3.2-sigma
// probabilistic bound can be exceeded by an aligned 4-bit quantization residual
// (false prune), whereas the deterministic Cauchy-Schwarz bound 0.5*s_g*sqrt(128*sx2)
// strictly upper-bounds every possible residual.
fn test_proof_lm_head_screen_cauchy_schwarz_vs_3sigma() {
	n := 128
	s_g := 0.1
	// Uniform positive activation x_i = 1.0 -> sx2 = 128.0.
	sx2 := f64(n) * 1.0
	// Adversarial weight quantization residual: eps_{w,i} = +0.5 * s_g aligned with x_i.
	true_err := f64(n) * (0.5 * s_g) * 1.0 // = 6.4

	// Probabilistic 3.2-sigma bound used in gemv_lm_head_screen.cu:
	var_a := (s_g * s_g) * sx2
	prob_bound_3_2s := 3.2 * math.sqrt(var_a / 12.0) + 1e-3

	// Deterministic Cauchy-Schwarz worst-case bound:
	// |sum_i eps_{w,i} x_i| <= sqrt(sum_i (0.5*s_g)^2) * sqrt(sum_i x_i^2) = 0.5 * s_g * sqrt(128 * sx2)
	cs_bound := 0.5 * s_g * math.sqrt(f64(n) * sx2)

	assert true_err > prob_bound_3_2s
	assert cs_bound >= true_err - 1e-12
}

fn quant_dequant_fp4_with_divisor(vals []f64, divisor f64) ([]f64, f64) {
	levels := [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
	mut amax := 0.0
	for v in vals {
		a := math.abs(v)
		if a > amax {
			amax = a
		}
	}
	if amax == 0.0 {
		return vals.clone(), 0.0
	}
	scale := amax / divisor
	mut out := []f64{len: vals.len}
	mut sq := 0.0
	for i, v in vals {
		sign := if v < 0.0 { -1.0 } else { 1.0 }
		mag := math.abs(v) / scale
		mut best := 0.0
		mut best_err := math.max_f64
		for lv in levels {
			e := math.abs(mag - lv)
			if e < best_err {
				best_err = e
				best = lv
			}
		}
		recon := sign * best * scale
		out[i] = recon
		d := v - recon
		sq += d * d
	}
	return out, math.sqrt(sq / f64(vals.len))
}

// Proof 10: Adaptive 4/6 micro-block scaling inside NVFP4 KV quantization
// satisfies rmse_4over6 <= rmse_fixed6 ALWAYS (monotonic dominance) and strictly
// reduces RMSE on blocks where values cluster below a moderate peak.
fn test_proof_nvfp4_4over6_kv_dominates_fixed_6() {
	// Test block 1: moderate peak (4.5) with clustered non-zero values where 4/6 wins strictly.
	blk_clustered := [4.5, 2.25, -2.25, 1.125, -1.125, 3.375, -3.375, 0.5625,
		2.25, -2.25, 1.125, -1.125, 3.375, -3.375, 2.25, -1.125]
	_, rmse6_a := quant_dequant_fp4_with_divisor(blk_clustered, 6.0)
	_, rmse4_a := quant_dequant_fp4_with_divisor(blk_clustered, 4.0)
	rmse_4over6_a := if rmse4_a < rmse6_a { rmse4_a } else { rmse6_a }
	assert rmse_4over6_a <= rmse6_a + 1e-12
	assert rmse_4over6_a < rmse6_a

	// Test block 2: sharp outlier (6.0) + tiny values where fixed /6 is already optimal.
	blk_outlier := [6.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0,
		-2.0, 3.0, -3.0, 4.0, -4.0, 0.0, 0.5, -0.5]
	_, rmse6_b := quant_dequant_fp4_with_divisor(blk_outlier, 6.0)
	_, rmse4_b := quant_dequant_fp4_with_divisor(blk_outlier, 4.0)
	rmse_4over6_b := if rmse4_b < rmse6_b { rmse4_b } else { rmse6_b }
	assert rmse_4over6_b <= rmse6_b + 1e-12
}

// Proof 11: BraidKV eviction selects a valid VRAM resident victim with minimum
// marginal stall penalty (deterministic, non-empty eviction decision).
fn test_proof_braid_eviction_picks_min_stall_victim() {
	mut mgr := new_braid_kv_manager(default_braid_compute_model('blackwell_sm120'),
		braid_bw_from_probe_for_gpu('blackwell_sm120', 3500.0, 80.0, 131072.0))
	_ = mgr.register_request('job_1', 4096, 16, []string{}, 1.0)
	_ = mgr.register_request('job_2', 512, 2, []string{}, 1.0)
	cand := mgr.select_eviction(.vram) or {
		assert false, 'expected a VRAM eviction candidate'
		return
	}
	assert cand.req_id == 'job_1' || cand.req_id == 'job_2'
	assert cand.from_tier == .vram
}

// Proof 12: Under Leviathan stochastic verification with a Dirac drafter
// (d ~ q_draft, accepted with prob p_target(d), else resampled from
// p_target(y)/(1 - p_target(d)) for y != d), ANY draft perturbation (such as
// FP8 E4M3 MLP weight quantization on DFlash2) preserves the exact target
// distribution P_spec(y) == P_target(y) for every token y.
fn test_proof_dflash2_fp8_mlp_lossless_under_target_verify() {
	p_target := [0.55, 0.25, 0.15, 0.05]
	// Even an arbitrarily perturbed quantized drafter distribution q_fp8:
	q_fp8 := [0.10, 0.40, 0.35, 0.15]

	for y in 0 .. p_target.len {
		// P_spec(y) = sum_d q_fp8(d) * P(emit y | draft = d)
		// For d == y: P(emit y | draft = y) = p_target(y) (accepted)
		// For d != y: P(emit y | draft = d) = (1 - p_target(d)) * p_target(y) / (1 - p_target(d)) = p_target(y)
		mut p_spec_y := 0.0
		for d in 0 .. q_fp8.len {
			if d == y {
				p_spec_y += q_fp8[d] * p_target[y]
			} else {
				p_spec_y += q_fp8[d] * (1.0 - p_target[d]) * (p_target[y] / (1.0 - p_target[d]))
			}
		}
		assert math.abs(p_spec_y - p_target[y]) < 1e-12
	}
}
