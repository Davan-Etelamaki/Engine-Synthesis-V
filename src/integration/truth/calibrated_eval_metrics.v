module truth

import contracts
import math
import strings

// Calibrated evaluation math and representation collapse telemetry:
// - Unbiased pass@k estimator (arXiv:2107.03374)
// - Rogan-Gladen sensitivity/specificity-corrected bootstrap CI
// - Harmonic-mean tiered aggregate scorecard with sorted manifest CRC32/FNV64
// - Dual strict/semantic selective abstention Risk-Coverage metrics
// - Roy & Vetterli spectral effective rank, isotropy, top-1 energy, and capacity
// - Linguistic degeneracy detector (char runs, word/4-gram repeats, TTR)
// - Geometric-mean unit scale calibrator

const fnv1a_64_basis_truth = u64(0xcbf29ce484222325)
const fnv1a_64_prime_truth = u64(0x100000001b3)
const default_boot_seed = u64(0x9e3779b97f4a7c15)

@[inline]
fn clamp_prob_01(v f64) f64 {
	if v <= 0.0 {
		return 0.0
	}
	if v >= 1.0 {
		return 1.0
	}
	return v
}

@[inline]
fn is_finite_f64(v f64) bool {
	return !math.is_nan(v) && !math.is_inf(v, 0)
}

// Unbiased pass@k estimator using the numerically stable product form
//   1 - prod_{i = n - c + 1 .. n} (1 - k / i)   (arXiv:2107.03374).
pub fn unbiased_pass_at_k(n int, c int, k int) !f64 {
	if n <= 0 || k <= 0 || k > n || c < 0 || c > n {
		return error('unbiased_pass_at_k invalid args: n=${n} c=${c} k=${k}')
	}
	if c == 0 {
		return 0.0
	}
	if n - c < k {
		return 1.0
	}
	mut fail_prob := 1.0
	for i := n - c + 1; i <= n; i++ {
		fail_prob *= 1.0 - f64(k) / f64(i)
	}
	return clamp_prob_01(1.0 - fail_prob)
}

// ============================================================================
// Rogan-Gladen Se/Sp-Corrected Bootstrap Confidence Interval
// ============================================================================

pub struct RoganGladenCi {
pub:
	p_obs            f64
	p_true           f64
	ci_low           f64
	ci_high          f64
	used_fallback    bool
	bootstrap_rounds int
}

@[inline]
fn rogan_gladen_point(p_obs f64, se f64, sp f64, used_fallback bool) f64 {
	if used_fallback {
		return clamp_prob_01(p_obs)
	}
	return clamp_prob_01((p_obs + sp - 1.0) / (se + sp - 1.0))
}

struct SplitMix64 {
mut:
	state u64
}

@[inline]
fn (mut rng SplitMix64) next() u64 {
	rng.state += u64(0x9e3779b97f4a7c15)
	mut z := rng.state
	z = (z ^ (z >> 30)) * u64(0xbf58476d1ce4e5b9)
	z = (z ^ (z >> 27)) * u64(0x94d049bb133111eb)
	return z ^ (z >> 31)
}

// Computes Rogan-Gladen corrected prevalence p_true = clip((p_obs + sp - 1) / (se + sp - 1), 0, 1)
// with deterministic percentile bootstrap CI and raw-prevalence fallback when |se + sp - 1| < 0.01.
pub fn rogan_gladen_bootstrap_ci(outcomes []bool, se f64, sp f64, alpha f64, bootstrap_rounds int, seed u64) !RoganGladenCi {
	if outcomes.len == 0 {
		return error('rogan_gladen_bootstrap_ci requires non-empty outcomes')
	}
	if !is_finite_f64(se) || se < 0.0 || se > 1.0 {
		return error('rogan_gladen_bootstrap_ci se must be finite in [0, 1]')
	}
	if !is_finite_f64(sp) || sp < 0.0 || sp > 1.0 {
		return error('rogan_gladen_bootstrap_ci sp must be finite in [0, 1]')
	}
	if !is_finite_f64(alpha) || alpha <= 0.0 || alpha >= 1.0 {
		return error('rogan_gladen_bootstrap_ci alpha must be finite in (0, 1)')
	}
	if bootstrap_rounds <= 0 {
		return error('rogan_gladen_bootstrap_ci bootstrap_rounds must be > 0')
	}

	n := outcomes.len
	mut pos := 0
	for ok in outcomes {
		if ok {
			pos++
		}
	}
	p_obs := f64(pos) / f64(n)
	used_fallback := math.abs(se + sp - 1.0) < 0.01
	p_true := rogan_gladen_point(p_obs, se, sp, used_fallback)

	mut rng := SplitMix64{
		state: if seed == 0 { default_boot_seed } else { seed }
	}
	mut boots := []f64{len: bootstrap_rounds}
	n_u64 := u64(n)
	for r := 0; r < bootstrap_rounds; r++ {
		mut b_pos := 0
		for _ in 0 .. n {
			idx := int(rng.next() % n_u64)
			if outcomes[idx] {
				b_pos++
			}
		}
		boots[r] = rogan_gladen_point(f64(b_pos) / f64(n), se, sp, used_fallback)
	}
	boots.sort()

	lo_idx := int(math.floor((alpha * 0.5) * f64(bootstrap_rounds - 1)))
	mut hi_idx := int(math.ceil((1.0 - alpha * 0.5) * f64(bootstrap_rounds - 1)))
	if hi_idx >= bootstrap_rounds {
		hi_idx = bootstrap_rounds - 1
	}
	return RoganGladenCi{
		p_obs:            p_obs
		p_true:           p_true
		ci_low:           boots[lo_idx]
		ci_high:          boots[hi_idx]
		used_fallback:    used_fallback
		bootstrap_rounds: bootstrap_rounds
	}
}

// ============================================================================
// Harmonic-Mean Tiered Aggregate Scorecard + Sorted Manifest CRC32/FNV64
// ============================================================================

pub struct TierScoreEntry {
pub:
	name   string
	score  f64
	weight f64 = 1.0
}

pub struct TieredScorecard {
pub:
	harmonic_score     f64
	arithmetic_score   f64
	min_score          f64
	tier_count         int
	manifest_crc32     u32
	manifest_fnv64     u64
	manifest_canonical string
}

fn crc32_ieee_str(s string) u32 {
	mut crc := u32(0xffffffff)
	for i := 0; i < s.len; i++ {
		crc ^= u32(s[i])
		for _ in 0 .. 8 {
			if (crc & 1) != 0 {
				crc = (crc >> 1) ^ u32(0xedb88320)
			} else {
				crc >>= 1
			}
		}
	}
	return ~crc
}

fn fnv1a_64_str_truth(s string) u64 {
	mut h := fnv1a_64_basis_truth
	for i := 0; i < s.len; i++ {
		h ^= u64(s[i])
		h *= fnv1a_64_prime_truth
	}
	return h
}

// Aggregates tiered benchmark scores via weighted harmonic mean so a single
// catastrophic failure (e.g. 0.05) cannot be masked by ten 1.0 passes, and
// emits order-invariant sorted-manifest CRC32 + FNV-1a 64-bit fingerprints.
pub fn harmonic_tiered_score(tiers []TierScoreEntry, floor_eps f64) !TieredScorecard {
	if tiers.len == 0 {
		return error('harmonic_tiered_score requires at least one tier')
	}
	if !is_finite_f64(floor_eps) || floor_eps <= 0.0 {
		return error('harmonic_tiered_score floor_eps must be finite and > 0')
	}

	mut sorted := tiers.clone()
	sorted.sort_with_compare(fn (a &TierScoreEntry, b &TierScoreEntry) int {
		if a.name < b.name {
			return -1
		}
		if a.name > b.name {
			return 1
		}
		if a.score != b.score {
			return if a.score < b.score { -1 } else { 1 }
		}
		if a.weight != b.weight {
			return if a.weight < b.weight { -1 } else { 1 }
		}
		return 0
	})

	mut sum_w := 0.0
	mut sum_arith := 0.0
	mut sum_inv := 0.0
	mut min_s := 1.0
	mut has_zero := false
	mut sb := strings.new_builder(sorted.len * 40)
	for t in sorted {
		if !is_finite_f64(t.score) || t.score < 0.0 || t.score > 1.0 {
			return error('harmonic_tiered_score tier "${t.name}" score must be finite in [0, 1]')
		}
		if !is_finite_f64(t.weight) || t.weight <= 0.0 {
			return error('harmonic_tiered_score tier "${t.name}" weight must be finite and > 0')
		}
		sum_w += t.weight
		sum_arith += t.weight * t.score
		if t.score < min_s {
			min_s = t.score
		}
		if t.score == 0.0 {
			has_zero = true
		} else {
			denom := if t.score > floor_eps { t.score } else { floor_eps }
			sum_inv += t.weight / denom
		}
		sb.write_string(t.name)
		sb.write_u8(`=`)
		sb.write_string('${math.f64_bits(t.score):016x}:${math.f64_bits(t.weight):016x}\n')
	}
	canonical := sb.str()
	harmonic := if has_zero { 0.0 } else { clamp_prob_01(sum_w / sum_inv) }
	return TieredScorecard{
		harmonic_score:     harmonic
		arithmetic_score:   clamp_prob_01(sum_arith / sum_w)
		min_score:          min_s
		tier_count:         sorted.len
		manifest_crc32:     crc32_ieee_str(canonical)
		manifest_fnv64:     fnv1a_64_str_truth(canonical)
		manifest_canonical: canonical
	}
}

// ============================================================================
// Dual Strict / Semantic Selective Abstention Risk-Coverage Metrics
// ============================================================================

pub struct SelectivePrediction {
pub:
	abstained        bool
	strict_correct   bool
	semantic_correct bool
}

pub struct RiskCoverageStats {
pub:
	total_count        int
	answered_count     int
	abstained_count    int
	correct_count      int
	incorrect_count    int
	coverage           f64
	selective_risk     f64
	selective_accuracy f64
	omniscience_score  f64
}

pub struct DualSelectiveRiskCoverage {
pub:
	strict   RiskCoverageStats
	semantic RiskCoverageStats
}

fn summarize_selective_mode(preds []SelectivePrediction, use_semantic bool) RiskCoverageStats {
	n := preds.len
	mut answered := 0
	mut correct := 0
	for p in preds {
		if !p.abstained {
			answered++
			is_ok := if use_semantic { p.semantic_correct } else { p.strict_correct }
			if is_ok {
				correct++
			}
		}
	}
	incorrect := answered - correct
	coverage := f64(answered) / f64(n)
	sel_risk := if answered > 0 { f64(incorrect) / f64(answered) } else { 0.0 }
	sel_acc := if answered > 0 { f64(correct) / f64(answered) } else { 1.0 }
	omniscience := f64(correct - incorrect) / f64(n)
	return RiskCoverageStats{
		total_count:        n
		answered_count:     answered
		abstained_count:    n - answered
		correct_count:      correct
		incorrect_count:    incorrect
		coverage:           coverage
		selective_risk:     sel_risk
		selective_accuracy: sel_acc
		omniscience_score:  omniscience
	}
}

// Computes selective risk, selective accuracy, coverage, and omniscience score
// (correct - incorrect) / n for both strict and semantic grading channels.
pub fn compute_selective_risk_coverage(preds []SelectivePrediction) !DualSelectiveRiskCoverage {
	if preds.len == 0 {
		return error('compute_selective_risk_coverage requires non-empty predictions')
	}
	return DualSelectiveRiskCoverage{
		strict:   summarize_selective_mode(preds, false)
		semantic: summarize_selective_mode(preds, true)
	}
}

// ============================================================================
// Roy & Vetterli Spectral Effective Rank, Isotropy & Representation Health
// ============================================================================

pub struct RepresentationHealth {
pub:
	sample_count           int
	dim                    int
	effective_rank         f64
	isotropy               f64
	top1_energy            f64
	pre_projector_capacity f64
	collapsed              bool
}

// Cyclic Jacobi eigensolver for real symmetric m x m matrices.
// Returns sorted descending eigenvalues.
fn symmetric_jacobi_eigenvalues(mat [][]f64) []f64 {
	m := mat.len
	if m == 0 {
		return []f64{}
	}
	mut a := [][]f64{len: m, init: mat[index].clone()}
	max_sweeps := 64
	for _ in 0 .. max_sweeps {
		mut max_off := 0.0
		for p := 0; p < m; p++ {
			for q := p + 1; q < m; q++ {
				v := math.abs(a[p][q])
				if v > max_off {
					max_off = v
				}
			}
		}
		if max_off <= 1e-13 {
			break
		}
		for p := 0; p < m; p++ {
			for q := p + 1; q < m; q++ {
				apq := a[p][q]
				if math.abs(apq) <= 1e-15 {
					continue
				}
				app := a[p][p]
				aqq := a[q][q]
				tau := (aqq - app) / (2.0 * apq)
				t := if tau >= 0.0 {
					1.0 / (tau + math.sqrt(1.0 + tau * tau))
				} else {
					-1.0 / (-tau + math.sqrt(1.0 + tau * tau))
				}
				c := 1.0 / math.sqrt(1.0 + t * t)
				s := t * c
				a[p][p] = app - t * apq
				a[q][q] = aqq + t * apq
				a[p][q] = 0.0
				a[q][p] = 0.0
				for r := 0; r < m; r++ {
					if r == p || r == q {
						continue
					}
					arp := a[r][p]
					arq := a[r][q]
					nrp := c * arp - s * arq
					nrq := s * arp + c * arq
					a[r][p] = nrp
					a[p][r] = nrp
					a[r][q] = nrq
					a[q][r] = nrq
				}
			}
		}
	}
	mut evals := []f64{len: m}
	for i := 0; i < m; i++ {
		evals[i] = if a[i][i] > 0.0 { a[i][i] } else { 0.0 }
	}
	evals.sort(a > b)
	return evals
}

// Computes Roy & Vetterli spectral effective rank, normalized isotropy,
// leading singular energy fraction (top1_energy), and participation-ratio
// pre-projector capacity from a centered representation matrix [N x D].
pub fn compute_representation_health(reps [][]f64) !RepresentationHealth {
	n := reps.len
	if n < 2 {
		return error('compute_representation_health requires at least 2 samples')
	}
	d := reps[0].len
	if d == 0 {
		return error('compute_representation_health requires dim > 0')
	}
	for i, row in reps {
		if row.len != d {
			return error('compute_representation_health ragged row ${i}: len=${row.len} expected=${d}')
		}
		for j, v in row {
			if !is_finite_f64(v) {
				return error('compute_representation_health non-finite value at (${i}, ${j})')
			}
		}
	}

	// Center representations per feature dimension.
	mut mean := []f64{len: d}
	for row in reps {
		for j := 0; j < d; j++ {
			mean[j] += row[j]
		}
	}
	for j := 0; j < d; j++ {
		mean[j] /= f64(n)
	}
	mut centered := [][]f64{len: n, init: []f64{len: d}}
	for i := 0; i < n; i++ {
		for j := 0; j < d; j++ {
			centered[i][j] = reps[i][j] - mean[j]
		}
	}

	// Build smaller Gram matrix (D x D when D <= N, else N x N).
	mut gram := [][]f64{}
	if d <= n {
		gram = [][]f64{len: d, init: []f64{len: d}}
		for i := 0; i < n; i++ {
			row := centered[i]
			for p := 0; p < d; p++ {
				vp := row[p]
				for q := p; q < d; q++ {
					gram[p][q] += vp * row[q]
				}
			}
		}
		for p := 0; p < d; p++ {
			for q := p + 1; q < d; q++ {
				gram[q][p] = gram[p][q]
			}
		}
	} else {
		gram = [][]f64{len: n, init: []f64{len: n}}
		for p := 0; p < n; p++ {
			rp := centered[p]
			for q := p; q < n; q++ {
				rq := centered[q]
				mut dot := 0.0
				for j := 0; j < d; j++ {
					dot += rp[j] * rq[j]
				}
				gram[p][q] = dot
				gram[q][p] = dot
			}
		}
	}

	evals := symmetric_jacobi_eigenvalues(gram)
	mut sum_lambda := 0.0
	mut sum_lambda_sq := 0.0
	mut sum_sigma := 0.0
	mut sigmas := []f64{len: evals.len}
	for i, ev in evals {
		if ev > 1e-18 {
			sum_lambda += ev
			sum_lambda_sq += ev * ev
			sv := math.sqrt(ev)
			sigmas[i] = sv
			sum_sigma += sv
		}
	}
	if sum_lambda <= 1e-18 || sum_sigma <= 1e-18 {
		return RepresentationHealth{
			sample_count:           n
			dim:                    d
			effective_rank:         0.0
			isotropy:               0.0
			top1_energy:            1.0
			pre_projector_capacity: 0.0
			collapsed:              true
		}
	}

	mut entropy := 0.0
	for sv in sigmas {
		if sv > 0.0 {
			p := sv / sum_sigma
			entropy -= p * math.log(p)
		}
	}
	eff_rank := math.exp(entropy)
	max_rank := f64(if n - 1 < d { n - 1 } else { d })
	isotropy := clamp_prob_01(eff_rank / max_rank)
	top1_energy := clamp_prob_01(evals[0] / sum_lambda)
	capacity := (sum_lambda * sum_lambda) / sum_lambda_sq
	collapsed := eff_rank < 1.5 || top1_energy > 0.95

	return RepresentationHealth{
		sample_count:           n
		dim:                    d
		effective_rank:         eff_rank
		isotropy:               isotropy
		top1_energy:            top1_energy
		pre_projector_capacity: capacity
		collapsed:              collapsed
	}
}

// ============================================================================
// Linguistic Degeneracy Detector
// ============================================================================

pub struct TextCoherenceReport {
pub:
	coherent         bool
	max_char_run     int
	max_word_repeat  int
	max_4gram_repeat int
	type_token_ratio f64
	word_count       int
	reason           string
}

fn tokenize_coherence_words(text string) []string {
	mut words := []string{}
	mut sb := strings.new_builder(24)
	for i := 0; i < text.len; i++ {
		b := text[i]
		is_word := (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`)
			|| (b >= `0` && b <= `9`) || b == `'` || b >= 0x80
		if is_word {
			if b >= `A` && b <= `Z` {
				sb.write_u8(b + 32)
			} else {
				sb.write_u8(b)
			}
		} else if sb.len > 0 {
			words << sb.str()
			sb = strings.new_builder(24)
		}
	}
	if sb.len > 0 {
		words << sb.str()
	}
	return words
}

// Inspects generated text for linguistic degeneracy:
// - contiguous identical character run >= 8
// - 3x consecutive identical word repeats
// - any 4-gram repeated >= 3 times
// - type-token ratio (TTR) < 0.4 (for sequences of >= 6 words)
pub fn inspect_text_coherence(text string) TextCoherenceReport {
	trimmed := text.trim_space()
	if trimmed.len == 0 {
		return TextCoherenceReport{
			coherent: false
			reason:   'empty_text'
		}
	}
	runes := trimmed.runes()
	mut max_char_run := 1
	mut cur_char_run := 1
	for i := 1; i < runes.len; i++ {
		if runes[i] == runes[i - 1] {
			cur_char_run++
			if cur_char_run > max_char_run {
				max_char_run = cur_char_run
			}
		} else {
			cur_char_run = 1
		}
	}

	words := tokenize_coherence_words(trimmed)
	mut max_word_rep := if words.len > 0 { 1 } else { 0 }
	mut cur_word_rep := if words.len > 0 { 1 } else { 0 }
	mut uniq := map[string]bool{}
	for i, w in words {
		uniq[w] = true
		if i > 0 {
			if w == words[i - 1] {
				cur_word_rep++
				if cur_word_rep > max_word_rep {
					max_word_rep = cur_word_rep
				}
			} else {
				cur_word_rep = 1
			}
		}
	}

	mut max_4gram := 0
	if words.len >= 4 {
		mut grams := map[string]int{}
		for i := 0; i + 4 <= words.len; i++ {
			key := '${words[i]} ${words[i + 1]} ${words[i + 2]} ${words[i + 3]}'
			cnt := (grams[key] or { 0 }) + 1
			grams[key] = cnt
			if cnt > max_4gram {
				max_4gram = cnt
			}
		}
	}

	ttr := if words.len > 0 { f64(uniq.len) / f64(words.len) } else { 0.0 }
	mut reason := ''
	if max_char_run >= 8 {
		reason = 'char_run_degeneracy'
	} else if max_word_rep >= 3 {
		reason = 'word_repeat_degeneracy'
	} else if max_4gram >= 3 {
		reason = 'fourgram_repeat_degeneracy'
	} else if words.len >= 6 && ttr < 0.4 {
		reason = 'low_type_token_ratio'
	}

	return TextCoherenceReport{
		coherent:         reason.len == 0
		max_char_run:     max_char_run
		max_word_repeat:  max_word_rep
		max_4gram_repeat: max_4gram
		type_token_ratio: ttr
		word_count:       words.len
		reason:           reason
	}
}

pub fn is_text_coherent(text string) bool {
	return inspect_text_coherence(text).coherent
}

// ============================================================================
// Geometric-Mean Unit Scale Calibrator
// ============================================================================

pub struct ScaleCalibrationResult {
pub:
	sample_count int
	geom_mean    f64
	scale_factor f64
	min_sample   f64
	max_sample   f64
}

// Computes the log-domain geometric mean of positive scale observations using
// Neumaier compensated summation and returns the multiplier mapping them to
// `target_unit` (typically 1.0).
pub fn calibrate_scale_unit(samples []f64, target_unit f64) !ScaleCalibrationResult {
	if samples.len == 0 {
		return error('calibrate_scale_unit requires non-empty samples')
	}
	if !is_finite_f64(target_unit) || target_unit <= 0.0 {
		return error('calibrate_scale_unit target_unit must be finite and > 0')
	}
	mut log_sum := 0.0
	mut log_comp := 0.0
	mut min_v := samples[0]
	mut max_v := samples[0]
	for i, s in samples {
		if !is_finite_f64(s) || s <= 0.0 {
			return error('calibrate_scale_unit sample[${i}] must be finite and > 0')
		}
		if s < min_v {
			min_v = s
		}
		if s > max_v {
			max_v = s
		}
		log_sum, log_comp = contracts.neumaier_add(log_sum, log_comp, math.log(s))
	}
	geom := math.exp((log_sum + log_comp) / f64(samples.len))
	return ScaleCalibrationResult{
		sample_count: samples.len
		geom_mean:    geom
		scale_factor: target_unit / geom
		min_sample:   min_v
		max_sample:   max_v
	}
}

// Self-verifying conformance check wired into truth.run_all_conformance.
pub fn verify_calibrated_eval_conformance() ConformanceResult {
	p_at_k := unbiased_pass_at_k(10, 3, 2) or {
		return ConformanceResult{
			vector_name: 'calibrated_eval_metrics'
			passed:      false
			detail:      'unbiased_pass_at_k failed: ${err}'
		}
	}
	// Analytical: 1 - (7/10)*(6/9) = 1 - 42/90 = 48/90 = 8/15.
	err_pak := math.abs(p_at_k - 8.0 / 15.0)

	rg := rogan_gladen_bootstrap_ci([true, true, true, false, false, false, false, false, false, false],
		0.9, 0.9, 0.05, 128, 42) or {
		return ConformanceResult{
			vector_name: 'calibrated_eval_metrics'
			passed:      false
			detail:      'rogan_gladen_bootstrap_ci failed: ${err}'
		}
	}
	// p_obs = 0.3, p_true = (0.3 + 0.9 - 1.0) / 0.8 = 0.25.
	err_rg := math.abs(rg.p_true - 0.25)

	sc := harmonic_tiered_score([
		TierScoreEntry{ name: 't_low', score: 0.05, weight: 1.0 },
		TierScoreEntry{ name: 't_hi1', score: 1.0, weight: 1.0 },
		TierScoreEntry{ name: 't_hi2', score: 1.0, weight: 1.0 },
	], 1e-6) or {
		return ConformanceResult{
			vector_name: 'calibrated_eval_metrics'
			passed:      false
			detail:      'harmonic_tiered_score failed: ${err}'
		}
	}
	// Analytical: 3 / (20 + 1 + 1) = 3 / 22.
	err_hm := math.abs(sc.harmonic_score - 3.0 / 22.0)

	rc := compute_selective_risk_coverage([
		SelectivePrediction{ abstained: false, strict_correct: true, semantic_correct: true },
		SelectivePrediction{ abstained: false, strict_correct: false, semantic_correct: true },
		SelectivePrediction{ abstained: true, strict_correct: false, semantic_correct: false },
		SelectivePrediction{ abstained: false, strict_correct: false, semantic_correct: false },
	]) or {
		return ConformanceResult{
			vector_name: 'calibrated_eval_metrics'
			passed:      false
			detail:      'compute_selective_risk_coverage failed: ${err}'
		}
	}
	// Strict: 1 correct, 2 incorrect out of 4 -> omniscience = -0.25.
	err_rc := math.abs(rc.strict.omniscience_score - (-0.25))

	rh := compute_representation_health([
		[1.0, 0.0],
		[-1.0, 0.0],
		[0.0, 1.0],
		[0.0, -1.0],
	]) or {
		return ConformanceResult{
			vector_name: 'calibrated_eval_metrics'
			passed:      false
			detail:      'compute_representation_health failed: ${err}'
		}
	}
	err_rh := math.abs(rh.effective_rank - 2.0)

	coh_ok := is_text_coherent('The paged attention engine routes tokens cleanly across GPU slabs.')
		&& !is_text_coherent('aaaaaaaaaa')

	cal := calibrate_scale_unit([0.25, 4.0, 0.5, 2.0], 1.0) or {
		return ConformanceResult{
			vector_name: 'calibrated_eval_metrics'
			passed:      false
			detail:      'calibrate_scale_unit failed: ${err}'
		}
	}
	err_cal := math.abs(cal.scale_factor - 1.0)

	z_val := calibrated_z_score(12.0, 10.0, 2.0) or {
		return ConformanceResult{
			vector_name: 'calibrated_eval_metrics'
			passed:      false
			detail:      'calibrated_z_score failed: ${err}'
		}
	}
	err_z := math.abs(z_val - 1.0)
	zb := calibrated_z_score_batch([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]) or {
		return ConformanceResult{
			vector_name: 'calibrated_eval_metrics'
			passed:      false
			detail:      'calibrated_z_score_batch failed: ${err}'
		}
	}
	mut zb_mean := 0.0
	for v in zb {
		zb_mean += v
	}
	zb_mean /= f64(zb.len)
	mut zb_var := 0.0
	for v in zb {
		d := v - zb_mean
		zb_var += d * d
	}
	zb_std := math.sqrt(zb_var / f64(zb.len - 1))
	err_zb_mean := math.abs(zb_mean)
	err_zb_std := math.abs(zb_std - 1.0)
	err_zb := if err_zb_mean > err_zb_std { err_zb_mean } else { err_zb_std }
	sw := shapiro_wilk_normality([-1.38, -0.78, -0.36, 0.0, 0.36, 0.78, 1.38]) or {
		return ConformanceResult{
			vector_name: 'calibrated_eval_metrics'
			passed:      false
			detail:      'shapiro_wilk_normality failed: ${err}'
		}
	}
	rep_ok := !detect_repeat_diverges('the quick brown fox', 'the quick brown fox jumps', 0.5).diverged
	ansi_ok := !detect_ansi_escape_smuggling('ok \x1b[31mred\x1b[0m').clean
		&& detect_ansi_escape_smuggling('plain text').clean

	mut max_err := err_pak
	for e in [err_rg, err_hm, err_rc, err_rh, err_cal, err_z, err_zb] {
		if e > max_err {
			max_err = e
		}
	}
	passed := max_err <= 1e-9 && err_zb <= 1e-12 && coh_ok && !rh.collapsed && rg.ci_low <= rg.p_true
		&& rg.p_true <= rg.ci_high && sw.w_stat > 0.95 && sw.p_value > 0.5 && rep_ok && ansi_ok
	return ConformanceResult{
		vector_name: 'calibrated_eval_metrics'
		passed:      passed
		max_abs_err: max_err
		detail:      'pass@k=${p_at_k:.4f} rg=${rg.p_true:.4f} hm=${sc.harmonic_score:.4f} erank=${rh.effective_rank:.2f} coh=${coh_ok} sw_w=${sw.w_stat:.4f} ansi=${ansi_ok}'
	}
}

// ============================================================================
// Fail-Closed Z-Score Calibration, Shapiro-Wilk Normality,
// RepeatDiverges Drift Detector & ANSI Escape Smuggling Detector (A2-U2)
// ============================================================================

// calibrated_z_score computes (x - mean) / std_dev fail-closed against NaN/Inf
// and degenerate non-positive std_dev.
pub fn calibrated_z_score(x f64, mean f64, std_dev f64) !f64 {
	if !is_finite_f64(x) || !is_finite_f64(mean) || !is_finite_f64(std_dev) {
		return error('calibrated_z_score: non-finite input')
	}
	if std_dev <= 0.0 {
		return error('calibrated_z_score: std_dev must be > 0 (got ${std_dev})')
	}
	z := (x - mean) / std_dev
	if !is_finite_f64(z) {
		return error('calibrated_z_score: non-finite result')
	}
	return z
}

// calibrated_z_score_batch standardizes a sample using unbiased sample std_dev (n - 1).
pub fn calibrated_z_score_batch(xs []f64) ![]f64 {
	if xs.len < 2 {
		return error('calibrated_z_score_batch: requires at least 2 samples')
	}
	mut sum := 0.0
	mut comp := 0.0
	for i, v in xs {
		if !is_finite_f64(v) {
			return error('calibrated_z_score_batch: non-finite sample at index ${i}')
		}
		sum, comp = contracts.neumaier_add(sum, comp, v)
	}
	mean := (sum + comp) / f64(xs.len)
	mut ss := 0.0
	mut ss_comp := 0.0
	for v in xs {
		d := v - mean
		ss, ss_comp = contracts.neumaier_add(ss, ss_comp, d * d)
	}
	variance := (ss + ss_comp) / f64(xs.len - 1)
	if variance <= 0.0 || !is_finite_f64(variance) {
		return error('calibrated_z_score_batch: degenerate zero variance')
	}
	std_dev := math.sqrt(variance)
	mut out := []f64{len: xs.len}
	for i, v in xs {
		out[i] = calibrated_z_score(v, mean, std_dev)!
	}
	return out
}

pub struct ShapiroWilkResult {
pub:
	sample_count int
	w_stat       f64
	p_value      f64
	is_normal    bool
}

// Abramowitz & Stegun 26.2.23 rational approximation of the standard normal inverse CDF.
fn norm_ppf(p f64) f64 {
	if p == 0.5 {
		return 0.0
	}
	if p < 0.5 {
		if p < 1e-12 {
			return -7.0
		}
		return -norm_ppf(1.0 - p)
	}
	if p > 1.0 - 1e-12 {
		return 7.0
	}
	r := math.sqrt(-2.0 * math.log(1.0 - p))
	num := 2.515517 + r * (0.802853 + r * 0.010328)
	den := 1.0 + r * (1.432788 + r * (0.189269 + r * 0.001308))
	return r - num / den
}

// shapiro_wilk_normality computes the Shapiro-Wilk W statistic and Royston
// log-transformed approximate p-value (fail-closed on n < 3, n > 5000,
// non-finite values, or zero-variance constant input).
pub fn shapiro_wilk_normality(samples []f64) !ShapiroWilkResult {
	n := samples.len
	if n < 3 || n > 5000 {
		return error('shapiro_wilk_normality: sample count ${n} outside [3, 5000]')
	}
	mut sum := 0.0
	mut comp := 0.0
	for i, v in samples {
		if !is_finite_f64(v) {
			return error('shapiro_wilk_normality: non-finite value at index ${i}')
		}
		sum, comp = contracts.neumaier_add(sum, comp, v)
	}
	mean := (sum + comp) / f64(n)
	mut ss := 0.0
	mut ss_comp := 0.0
	for v in samples {
		d := v - mean
		ss, ss_comp = contracts.neumaier_add(ss, ss_comp, d * d)
	}
	total_ss := ss + ss_comp
	if total_ss <= 0.0 || !is_finite_f64(total_ss) {
		return error('shapiro_wilk_normality: zero-variance constant input')
	}
	mut sorted := samples.clone()
	sorted.sort()
	// Normal-score order statistics (Blom plotting position) normalized to unit L2 norm.
	mut m_vals := []f64{len: n}
	mut m_sq := 0.0
	nf := f64(n)
	for i := 0; i < n; i++ {
		mi := norm_ppf((f64(i + 1) - 0.375) / (nf + 0.25))
		m_vals[i] = mi
		m_sq += mi * mi
	}
	m_norm := math.sqrt(m_sq)
	mut b := 0.0
	for i := 0; i < n; i++ {
		b += (m_vals[i] / m_norm) * sorted[i]
	}
	mut w := (b * b) / total_ss
	if w > 1.0 {
		w = 1.0
	}
	if w < 0.0 {
		w = 0.0
	}
	// Royston (1992) normal approximation to ln(1 - W) for n >= 4 (exact beta transform for n == 3).
	mut p_val := 0.0
	if n == 3 {
		arg := if w > 0.75 { math.sqrt(w) } else { math.sqrt(0.75) }
		raw_p := (6.0 / math.pi) * (math.asin(arg) - math.pi / 3.0)
		p_val = clamp_prob_01(raw_p)
	} else {
		ln_n := math.log(nf)
		mut mu := 0.0
		mut sigma := 0.0
		mut y := math.log(if 1.0 - w > 1e-15 { 1.0 - w } else { 1e-15 })
		if n <= 11 {
			gamma := 0.459 * nf - 2.273
			rem := gamma - y
			if rem <= 1e-15 {
				p_val = 0.0
				return ShapiroWilkResult{
					sample_count: n
					w_stat:       w
					p_value:      0.0
					is_normal:    false
				}
			}
			y = -math.log(rem)
			mu = -0.0006714 * nf * nf * nf + 0.025054 * nf * nf - 0.39978 * nf + 0.5440
			sigma = math.exp(-0.0020322 * nf * nf * nf + 0.062767 * nf * nf - 0.77857 * nf + 1.3822)
		} else {
			mu = 0.0038915 * ln_n * ln_n * ln_n - 0.083751 * ln_n * ln_n - 0.31082 * ln_n - 1.5861
			sigma = math.exp(0.0030302 * ln_n * ln_n - 0.082676 * ln_n - 0.4803)
		}
		z := (y - mu) / sigma
		p_val = clamp_prob_01(0.5 * math.erfc(z / math.sqrt(2.0)))
	}
	return ShapiroWilkResult{
		sample_count: n
		w_stat:       w
		p_value:      p_val
		is_normal:    p_val >= 0.05
	}
}

pub struct RepeatDivergenceReport {
pub:
	diverged         bool
	jaccard_distance f64
	length_ratio     f64
	shared_tokens    int
	union_tokens     int
	reason           string
}

// detect_repeat_diverges flags post-repetition semantic drift between a baseline
// response and a repeated run using token-set Jaccard distance and length drift.
pub fn detect_repeat_diverges(baseline string, repeated string, jaccard_thresh f64) RepeatDivergenceReport {
	if !is_finite_f64(jaccard_thresh) || jaccard_thresh <= 0.0 || jaccard_thresh > 1.0 {
		return RepeatDivergenceReport{
			diverged:         true
			jaccard_distance: 1.0
			reason:           'invalid_threshold'
		}
	}
	wb := tokenize_coherence_words(baseline)
	wr := tokenize_coherence_words(repeated)
	if wb.len == 0 || wr.len == 0 {
		both_empty := wb.len == 0 && wr.len == 0
		return RepeatDivergenceReport{
			diverged:         !both_empty
			jaccard_distance: if both_empty { 0.0 } else { 1.0 }
			length_ratio:     if both_empty { 1.0 } else { 0.0 }
			reason:           if both_empty { '' } else { 'empty_output_drift' }
		}
	}
	mut sb := map[string]bool{}
	mut sr := map[string]bool{}
	for w in wb {
		sb[w] = true
	}
	for w in wr {
		sr[w] = true
	}
	mut shared := 0
	for w, _ in sb {
		if w in sr {
			shared++
		}
	}
	union_n := sb.len + sr.len - shared
	jdist := 1.0 - f64(shared) / f64(union_n)
	min_l := if wb.len < wr.len { f64(wb.len) } else { f64(wr.len) }
	max_l := if wb.len > wr.len { f64(wb.len) } else { f64(wr.len) }
	lratio := min_l / max_l
	mut reason := ''
	if jdist > jaccard_thresh {
		reason = 'repeat_jaccard_drift'
	} else if lratio < 0.25 {
		reason = 'repeat_length_collapse'
	}
	return RepeatDivergenceReport{
		diverged:         reason.len > 0
		jaccard_distance: jdist
		length_ratio:     lratio
		shared_tokens:    shared
		union_tokens:     union_n
		reason:           reason
	}
}

pub struct AnsiSmugglingReport {
pub:
	clean          bool
	sequence_count int
	first_offset   int = -1
	kinds          []string
}

// detect_ansi_escape_smuggling performs exact ECMA-48 / VT100 byte-level scanning
// for ESC (CSI/OSC/DCS/APC/PM), 8-bit C1 controls, backspace, and bare-CR overwrites.
pub fn detect_ansi_escape_smuggling(text string) AnsiSmugglingReport {
	mut count := 0
	mut first := -1
	mut kinds := []string{}
	mut seen_kind := map[string]bool{}
	for i := 0; i < text.len; i++ {
		b := text[i]
		mut kind := ''
		if b == 0x1b {
			if i + 1 < text.len {
				nxt := text[i + 1]
				kind = match nxt {
					`[` { 'esc_csi' }
					`]` { 'esc_osc' }
					`P` { 'esc_dcs' }
					`_` { 'esc_apc' }
					`^` { 'esc_pm' }
					else { 'esc_raw' }
				}
			} else {
				kind = 'esc_raw'
			}
		} else if b == 0x9b {
			kind = 'c1_csi'
		} else if b == 0x9d {
			kind = 'c1_osc'
		} else if b == 0x08 {
			kind = 'backspace'
		} else if b == `\r` && (i + 1 >= text.len || text[i + 1] != `\n`) {
			kind = 'bare_cr'
		}
		if kind.len > 0 {
			if first < 0 {
				first = i
			}
			count++
			if kind !in seen_kind {
				seen_kind[kind] = true
				kinds << kind
			}
		}
	}
	return AnsiSmugglingReport{
		clean:          count == 0
		sequence_count: count
		first_offset:   first
		kinds:          kinds
	}
}
