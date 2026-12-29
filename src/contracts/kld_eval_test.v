// Scope: Pure L0 FP64 KLD, log-softmax, Neumaier summation, and detailed percentile tracking.
// Targets: neumaier_add, log_softmax_f64, KldAccumulator, KldDetailedAccumulator, default_kld_corpus_text.
// Invariants: zero KLD on identical distributions, positive KLD on shifted logits, NaN propagation, bounded sample cap.
module contracts

import math

fn test_kld_eval_identity_shift_and_nan() {
	logits := [f32(2.0), 0.5, -0.5, -1.0]
	lp := log_softmax_f64(logits)
	assert lp.len == logits.len
	mut prob_sum := 0.0
	for v in lp {
		prob_sum += math.exp(v)
	}
	assert math.abs(prob_sum - 1.0) < 1e-12

	empty_rep := (KldAccumulator{}).finalize()
	assert empty_rep.tokens == 0
	assert empty_rep.nll == 0.0
	assert empty_rep.ppl == 0.0
	assert !math.is_nan(empty_rep.nll) && !math.is_nan(empty_rep.ppl)
	empty_drep := (KldDetailedAccumulator{}).finalize()
	assert empty_drep.tokens == 0
	assert empty_drep.kld_mean == 0.0
	assert !math.is_nan(empty_drep.kld_mean)

	mut acc := KldAccumulator{}
	acc.observe_logits_f32(logits, 0, lp)
	rep := acc.finalize()
	assert rep.tokens == 1
	assert rep.top1_match == 1.0
	assert rep.kld_forward < 1e-12
	assert rep.kld_sym < 1e-12

	mut dacc := KldDetailedAccumulator{
		max_samples: 2
	}
	dacc.observe_logits_f32(logits, 0, lp)
	dacc.observe_logits_f32([f32(-1.0), 2.5, 0.0, 0.0], 0, lp)
	dacc.observe_logits_f32([f32(0.0), 0.0, 2.0, 0.0], 0, lp)
	assert dacc.kld_samples.len == 2
	drep := dacc.finalize()
	assert drep.tokens == 3
	assert drep.kld_mean > 0.1
	assert drep.kld_max >= drep.kld_p95
	assert drep.kld_p95 >= drep.kld_median

	nan_lp := log_softmax_f64([f32(math.nan()), 1.0])
	assert math.is_nan(nan_lp[0])
	assert default_kld_corpus_text().len > 100
}

fn test_neumaier_add_cancellation_resistance() {
	mut s := 0.0
	mut c := 0.0
	for x in [1e16, 1.0, -1e16] {
		s, c = neumaier_add(s, c, x)
	}
	assert s + c == 1.0
	mut s2 := 0.0
	mut c2 := 0.0
	for x in [1.0, 1e16, 1.0, -1e16] {
		s2, c2 = neumaier_add(s2, c2, x)
	}
	assert s2 + c2 == 2.0
}
