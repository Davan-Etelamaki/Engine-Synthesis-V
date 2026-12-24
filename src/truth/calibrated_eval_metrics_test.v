// Scope: Calibrated evaluation math, spectral representation collapse telemetry, and text coherence proofs.
// Targets: unbiased_pass_at_k, rogan_gladen_bootstrap_ci, harmonic_tiered_score, compute_selective_risk_coverage, compute_representation_health, is_text_coherent, calibrate_scale_unit.
// Invariants: exact analytical pass@k (arXiv:2107.03374), Rogan-Gladen correction/fallback, harmonic anti-masking + order-invariant manifest hashes, Roy & Vetterli effective rank.
module truth

import math

fn approx_eq_truth(a f64, b f64, tol f64) bool {
	return math.abs(a - b) <= tol
}

fn test_unbiased_pass_at_k_analytical_and_large_n() {
	// Exact analytical values (arXiv:2107.03374):
	// n=10, c=3, k=2 -> 1 - (7/10)*(6/9) = 8/15.
	p1 := unbiased_pass_at_k(10, 3, 2) or { panic('unexpected error: ${err}') }
	assert approx_eq_truth(p1, 8.0 / 15.0, 1e-12)

	// k=1 always equals c / n.
	p_k1 := unbiased_pass_at_k(20, 7, 1) or { panic('unexpected error: ${err}') }
	assert approx_eq_truth(p_k1, 7.0 / 20.0, 1e-12)

	// Boundary cases: c=0 -> 0.0; n-c < k -> 1.0.
	assert approx_eq_truth(unbiased_pass_at_k(10, 0, 5) or { panic('${err}') }, 0.0, 1e-12)
	assert approx_eq_truth(unbiased_pass_at_k(10, 8, 3) or { panic('${err}') }, 1.0, 1e-12)

	// Large n=10000 does not overflow (unlike factorial form).
	p_big := unbiased_pass_at_k(10000, 100, 10) or { panic('${err}') }
	assert p_big > 0.09 && p_big < 0.10

	// Fail-closed invalid inputs.
	mut failed := false
	_ := unbiased_pass_at_k(10, 11, 2) or {
		failed = true
		0.0
	}
	assert failed
}

fn test_rogan_gladen_bootstrap_ci_correction_and_fallback() {
	// 30 positives out of 100 -> p_obs = 0.30.
	// se = 0.90, sp = 0.90 -> p_true = (0.30 + 0.90 - 1.0) / 0.80 = 0.25.
	mut outcomes := []bool{len: 100}
	for i := 0; i < 30; i++ {
		outcomes[i] = true
	}
	ci := rogan_gladen_bootstrap_ci(outcomes, 0.90, 0.90, 0.05, 500, 1337) or {
		panic('unexpected error: ${err}')
	}
	assert !ci.used_fallback
	assert approx_eq_truth(ci.p_obs, 0.30, 1e-12)
	assert approx_eq_truth(ci.p_true, 0.25, 1e-12)
	assert ci.ci_low >= 0.0 && ci.ci_low < ci.p_true
	assert ci.ci_high > ci.p_true && ci.ci_high <= 1.0

	// Deterministic replay with same seed.
	ci_rep := rogan_gladen_bootstrap_ci(outcomes, 0.90, 0.90, 0.05, 500, 1337) or {
		panic('unexpected error: ${err}')
	}
	assert ci_rep.ci_low == ci.ci_low && ci_rep.ci_high == ci.ci_high

	// Degenerate classifier |se + sp - 1| < 0.01 triggers fallback to raw p_obs.
	fb := rogan_gladen_bootstrap_ci(outcomes, 0.504, 0.500, 0.05, 200, 99) or {
		panic('unexpected error: ${err}')
	}
	assert fb.used_fallback
	assert approx_eq_truth(fb.p_true, 0.30, 1e-12)
}

fn test_harmonic_tiered_score_anti_masking_and_manifest_invariance() {
	mut tiers_a := [TierScoreEntry{
		name:   'tier_catastrophic'
		score:  0.05
		weight: 1.0
	}]
	for i := 0; i < 10; i++ {
		tiers_a << TierScoreEntry{
			name:   'tier_pass_${i:02d}'
			score:  1.0
			weight: 1.0
		}
	}
	sc_a := harmonic_tiered_score(tiers_a, 1e-6) or { panic('unexpected error: ${err}') }
	// Arithmetic mean masks the 0.05 failure (~0.9136); harmonic mean exposes it (11/30 ~ 0.3667).
	assert sc_a.arithmetic_score > 0.91
	assert approx_eq_truth(sc_a.harmonic_score, 11.0 / 30.0, 1e-12)
	assert approx_eq_truth(sc_a.min_score, 0.05, 1e-12)

	// Reversed order must produce bit-identical CRC32 and FNV-1a manifest fingerprints.
	mut tiers_b := tiers_a.reverse()
	sc_b := harmonic_tiered_score(tiers_b, 1e-6) or { panic('unexpected error: ${err}') }
	assert sc_a.manifest_crc32 == sc_b.manifest_crc32
	assert sc_a.manifest_fnv64 == sc_b.manifest_fnv64
	assert sc_a.manifest_canonical == sc_b.manifest_canonical
	assert sc_a.manifest_crc32 != 0 && sc_a.manifest_fnv64 != 0

	// Exact zero tier collapses harmonic score to 0.0.
	sc_zero := harmonic_tiered_score([
		TierScoreEntry{ name: 'ok', score: 1.0, weight: 1.0 },
		TierScoreEntry{ name: 'zero', score: 0.0, weight: 1.0 },
	], 1e-6) or { panic('unexpected error: ${err}') }
	assert sc_zero.harmonic_score == 0.0
}

fn test_dual_selective_risk_coverage_strict_vs_semantic() {
	preds := [
		SelectivePrediction{ abstained: false, strict_correct: true, semantic_correct: true },
		SelectivePrediction{ abstained: false, strict_correct: false, semantic_correct: true },
		SelectivePrediction{ abstained: false, strict_correct: false, semantic_correct: false },
		SelectivePrediction{ abstained: true, strict_correct: false, semantic_correct: false },
		SelectivePrediction{ abstained: true, strict_correct: false, semantic_correct: false },
	]
	rc := compute_selective_risk_coverage(preds) or { panic('unexpected error: ${err}') }
	assert approx_eq_truth(rc.strict.coverage, 0.6, 1e-12)
	assert approx_eq_truth(rc.strict.selective_accuracy, 1.0 / 3.0, 1e-12)
	assert approx_eq_truth(rc.strict.selective_risk, 2.0 / 3.0, 1e-12)
	assert approx_eq_truth(rc.strict.omniscience_score, -1.0 / 5.0, 1e-12)

	assert approx_eq_truth(rc.semantic.coverage, 0.6, 1e-12)
	assert approx_eq_truth(rc.semantic.selective_accuracy, 2.0 / 3.0, 1e-12)
	assert approx_eq_truth(rc.semantic.selective_risk, 1.0 / 3.0, 1e-12)
	assert approx_eq_truth(rc.semantic.omniscience_score, 1.0 / 5.0, 1e-12)
}

fn test_representation_health_isotropic_vs_collapsed() {
	// Perfectly isotropic 3D centered basis: singular values all equal -> effective_rank = 3.0.
	iso := [
		[1.0, 0.0, 0.0],
		[-1.0, 0.0, 0.0],
		[0.0, 1.0, 0.0],
		[0.0, -1.0, 0.0],
		[0.0, 0.0, 1.0],
		[0.0, 0.0, -1.0],
	]
	h_iso := compute_representation_health(iso) or { panic('unexpected error: ${err}') }
	assert approx_eq_truth(h_iso.effective_rank, 3.0, 1e-9)
	assert approx_eq_truth(h_iso.isotropy, 1.0, 1e-9)
	assert approx_eq_truth(h_iso.top1_energy, 1.0 / 3.0, 1e-9)
	assert approx_eq_truth(h_iso.pre_projector_capacity, 3.0, 1e-9)
	assert !h_iso.collapsed

	// Rank-1 collapsed representations along [1, 1, 1] -> effective_rank = 1.0, top1_energy = 1.0.
	col := [
		[1.0, 1.0, 1.0],
		[2.0, 2.0, 2.0],
		[3.0, 3.0, 3.0],
		[4.0, 4.0, 4.0],
	]
	h_col := compute_representation_health(col) or { panic('unexpected error: ${err}') }
	assert approx_eq_truth(h_col.effective_rank, 1.0, 1e-9)
	assert approx_eq_truth(h_col.top1_energy, 1.0, 1e-9)
	assert approx_eq_truth(h_col.pre_projector_capacity, 1.0, 1e-9)
	assert h_col.collapsed
}

fn test_linguistic_degeneracy_detector() {
	assert is_text_coherent('Paged attention shares KV blocks across concurrent requests cleanly.')
	assert !is_text_coherent('   ')

	// Char run >= 8.
	rep_char := inspect_text_coherence('Normal prefix aaaaaaaa suffix')
	assert !rep_char.coherent
	assert rep_char.max_char_run == 8
	assert rep_char.reason == 'char_run_degeneracy'

	// 3x consecutive word repeats.
	rep_word := inspect_text_coherence('The engine engine engine stalled quickly')
	assert !rep_word.coherent
	assert rep_word.max_word_repeat == 3
	assert rep_word.reason == 'word_repeat_degeneracy'

	// 4-gram repeated >= 3 times.
	rep_4g := inspect_text_coherence('alpha beta gamma delta one alpha beta gamma delta two alpha beta gamma delta')
	assert !rep_4g.coherent
	assert rep_4g.max_4gram_repeat == 3
	assert rep_4g.reason == 'fourgram_repeat_degeneracy'

	// Low TTR (< 0.4) without triggering 3x word or 4-gram repeats.
	rep_ttr := inspect_text_coherence('cat dog bird cat bird dog cat dog cat bird dog cat')
	assert !rep_ttr.coherent
	assert rep_ttr.type_token_ratio < 0.4
	assert rep_ttr.reason == 'low_type_token_ratio'
}

fn test_calibrate_scale_unit_and_conformance() {
	// Geometric mean of [0.01, 1.0, 100.0] = 1.0; scaling by 2.5 gives geom_mean = 2.5.
	cal := calibrate_scale_unit([0.025, 2.5, 250.0], 1.0) or { panic('unexpected error: ${err}') }
	assert approx_eq_truth(cal.geom_mean, 2.5, 1e-12)
	assert approx_eq_truth(cal.scale_factor, 0.4, 1e-12)
	assert approx_eq_truth(cal.min_sample, 0.025, 1e-12)
	assert approx_eq_truth(cal.max_sample, 250.0, 1e-12)

	// Applying scale_factor maps geometric mean to exact target_unit.
	scaled := [0.025 * cal.scale_factor, 2.5 * cal.scale_factor, 250.0 * cal.scale_factor]
	recal := calibrate_scale_unit(scaled, 1.0) or { panic('unexpected error: ${err}') }
	assert approx_eq_truth(recal.geom_mean, 1.0, 1e-12)

	// Conformance entrypoint wired into truth.run_all_conformance passes.
	conf := verify_calibrated_eval_conformance()
	assert conf.passed
	assert conf.max_abs_err <= 1e-9
}
