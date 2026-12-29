module truth

import math

// unbiased_pass_hat_k computes the reliability estimator pass^k = C(c, k) / C(n, k)
// using the numerically stable multiplicative form prod_{i=0..k-1} (c - i) / (n - i).
pub fn unbiased_pass_hat_k(n int, c int, k int) !f64 {
	if n <= 0 || k <= 0 || k > n || c < 0 || c > n {
		return error('unbiased_pass_hat_k invalid args: n=${n} c=${c} k=${k}')
	}
	if c < k {
		return 0.0
	}
	if c == n {
		return 1.0
	}
	mut prod := 1.0
	for i := 0; i < k; i++ {
		prod *= f64(c - i) / f64(n - i)
	}
	return clamp_prob_01(prod)
}

// binary_entropy_flakiness returns the binary Shannon entropy H(p) in [0, 1].
// Deterministic outcomes (p == 0 or p == 1) yield 0.0; p == 0.5 yields 1.0.
pub fn binary_entropy_flakiness(p f64) !f64 {
	if !is_finite_f64(p) || p < 0.0 || p > 1.0 {
		return error('binary_entropy_flakiness p must be finite in [0, 1], got ${p}')
	}
	if p == 0.0 || p == 1.0 {
		return 0.0
	}
	h := -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))
	return clamp_prob_01(h)
}

pub struct EvalOutcomeSummary {
pub:
	total_count         int
	completed_count     int
	truncated_count     int
	passed_count        int
	semantic_fail_count int
	semantic_pass_rate  f64
	truncation_rate     f64
	flakiness_score     f64
}

// summarize_eval_outcomes separates max_tokens-truncated runs from semantic
// pass/fail statistics so truncation does not corrupt semantic accuracy means.
pub fn summarize_eval_outcomes(passed []bool, truncated []bool) !EvalOutcomeSummary {
	if passed.len == 0 || passed.len != truncated.len {
		return error('summarize_eval_outcomes requires non-empty equal-length slices')
	}
	mut trunc_n := 0
	mut pass_n := 0
	mut fail_n := 0
	for i := 0; i < passed.len; i++ {
		if truncated[i] {
			trunc_n++
			continue
		}
		if passed[i] {
			pass_n++
		} else {
			fail_n++
		}
	}
	completed := pass_n + fail_n
	pass_rate := if completed > 0 { f64(pass_n) / f64(completed) } else { 0.0 }
	trunc_rate := f64(trunc_n) / f64(passed.len)
	flaky := if completed > 0 { binary_entropy_flakiness(pass_rate)! } else { 0.0 }
	return EvalOutcomeSummary{
		total_count:         passed.len
		completed_count:     completed
		truncated_count:     trunc_n
		passed_count:        pass_n
		semantic_fail_count: fail_n
		semantic_pass_rate:  pass_rate
		truncation_rate:     trunc_rate
		flakiness_score:     flaky
	}
}

pub struct TimingSample {
pub:
	scope            string
	num_engine_calls int
	start_ns         u64
	end_ns           u64
}

// validate_timing_purity enforces scope == "response", num_engine_calls == 1,
// and checked monotonic subtraction before admitting a timing sample to baselines.
pub fn validate_timing_purity(s TimingSample) !u64 {
	if s.scope != 'response' {
		return error('validate_timing_purity rejected scope "${s.scope}" (must be "response")')
	}
	if s.num_engine_calls != 1 {
		return error('validate_timing_purity rejected num_engine_calls=${s.num_engine_calls} (must be 1)')
	}
	if s.end_ns < s.start_ns {
		return error('validate_timing_purity rejected non-monotonic range (${s.end_ns} < ${s.start_ns})')
	}
	return s.end_ns - s.start_ns
}

// u128_div_round_half_even divides the unsigned 128-bit integer (num_hi, num_lo)
// by den using exact integer arithmetic with IEEE round-half-to-even rounding.
pub fn u128_div_round_half_even(num_hi u64, num_lo u64, den u64) !u64 {
	if den == 0 {
		return error('u128_div_round_half_even: division by zero')
	}
	if num_hi >= den {
		return error('u128_div_round_half_even: quotient overflows u64')
	}
	mut rem := num_hi
	mut q := u64(0)
	for i := 63; i >= 0; i-- {
		bit := (num_lo >> u64(i)) & u64(1)
		carry := rem >> 63
		rem = (rem << 1) | bit
		if carry != 0 || rem >= den {
			rem -= den
			q |= u64(1) << u64(i)
		}
	}
	// Ties-to-even: compare 2 * rem vs den without overflowing u64.
	half := den >> 1
	rem_is_even_den := (den & u64(1)) == 0
	mut round_up := false
	if rem_is_even_den {
		if rem > half {
			round_up = true
		} else if rem == half && (q & u64(1)) == 1 {
			round_up = true
		}
	} else {
		if rem > half {
			round_up = true
		}
	}
	if round_up {
		if q == ~u64(0) {
			return error('u128_div_round_half_even: rounded quotient overflows u64')
		}
		q++
	}
	return q
}

// compute_chi_fd computes the bounded [0, 1] high-confidence divergence signal
// confidence * (1 - exp(-divergence)) for hallucination risk monitoring.
pub fn compute_chi_fd(confidence f64, divergence f64) !f64 {
	if !is_finite_f64(confidence) || confidence < 0.0 || confidence > 1.0 {
		return error('compute_chi_fd confidence must be finite in [0, 1], got ${confidence}')
	}
	if !is_finite_f64(divergence) || divergence < 0.0 {
		return error('compute_chi_fd divergence must be finite and >= 0, got ${divergence}')
	}
	return clamp_prob_01(confidence * (1.0 - math.exp(-divergence)))
}

// verify_eval_reliability_conformance checks pass^k, entropy flakiness,
// truncation separation, timing purity, u128 ties-to-even, and chi_FD.
pub fn verify_eval_reliability_conformance() ConformanceResult {
	p_hat := unbiased_pass_hat_k(10, 3, 2) or {
		return ConformanceResult{
			vector_name: 'eval_reliability_and_purity'
			passed:      false
			max_abs_err: 1.0
			detail:      'unbiased_pass_hat_k failed: ${err}'
		}
	}
	sum := summarize_eval_outcomes([true, false, true, false, false], [false, false, false, false, true]) or {
		return ConformanceResult{
			vector_name: 'eval_reliability_and_purity'
			passed:      false
			max_abs_err: 1.0
			detail:      'summarize_eval_outcomes failed: ${err}'
		}
	}
	dt := validate_timing_purity(TimingSample{
		scope:            'response'
		num_engine_calls: 1
		start_ns:         100
		end_ns:           450
	}) or {
		return ConformanceResult{
			vector_name: 'eval_reliability_and_purity'
			passed:      false
			max_abs_err: 1.0
			detail:      'validate_timing_purity failed: ${err}'
		}
	}
	rounded := u128_div_round_half_even(0, 5, 2) or {
		return ConformanceResult{
			vector_name: 'eval_reliability_and_purity'
			passed:      false
			max_abs_err: 1.0
			detail:      'u128_div_round_half_even failed: ${err}'
		}
	}
	chi := compute_chi_fd(0.9, 1.0) or {
		return ConformanceResult{
			vector_name: 'eval_reliability_and_purity'
			passed:      false
			max_abs_err: 1.0
			detail:      'compute_chi_fd failed: ${err}'
		}
	}
	ok := math.abs(p_hat - 1.0 / 15.0) <= 1e-12
		&& sum.completed_count == 4 && sum.truncated_count == 1
		&& math.abs(sum.semantic_pass_rate - 0.5) <= 1e-12
		&& math.abs(sum.flakiness_score - 1.0) <= 1e-12
		&& dt == 350 && rounded == 2 && chi > 0.0 && chi <= 0.9
	return ConformanceResult{
		vector_name: 'eval_reliability_and_purity'
		passed:      ok
		max_abs_err: if ok { 0.0 } else { 1.0 }
		detail:      'p_hat=${p_hat:.6f} completed=${sum.completed_count} trunc=${sum.truncated_count} dt=${dt} r=${rounded} chi=${chi:.4f}'
	}
}
