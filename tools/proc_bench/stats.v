module main

import math

struct MetricSummary {
	count           int
	sum             f64
	min             f64
	max             f64
	mean            f64
	std_dev         f64
	q1              f64
	median          f64
	q3              f64
	p90             f64
	p99             f64
	iqr             f64
	lower_fence     f64
	upper_fence     f64
	outlier_count   int
	outlier_pct     f64
	outlier_warning bool
}

struct StatDiffResult {
	baseline_count  int
	candidate_count int
	baseline_mean   f64
	candidate_mean  f64
	baseline_std    f64
	candidate_std   f64
	diff_abs        f64
	diff_pct        f64
	df              int
	df_exact        f64
	t_crit          f64
	pooled_std      f64
	std_err         f64
	ci_low_abs      f64
	ci_high_abs     f64
	ci_low_pct      f64
	ci_high_pct     f64
	threshold_pct   f64
	significant     bool
	is_regression   bool
	is_improvement  bool
}

struct PairedLogResult {
	pair_count      int
	df              int
	alpha           f64
	drift_pct       f64
	mean_lr         f64
	se_lr           f64
	eff_noise_log   f64
	adj_se          f64
	t_stat          f64
	t_crit          f64
	p_value         f64
	p_value_adj     f64
	speedup_pct     f64
	ci_low_pct      f64
	ci_high_pct     f64
	significant     bool
	significant_adj bool
	is_improvement  bool
	is_regression   bool
}

fn quantile_sorted(sorted []f64, p f64) f64 {
	if sorted.len == 0 {
		return 0.0
	}
	if sorted.len == 1 {
		return sorted[0]
	}
	pos := p * f64(sorted.len - 1)
	lo := int(math.floor(pos))
	hi := int(math.ceil(pos))
	if lo < 0 {
		return sorted[0]
	}
	if hi >= sorted.len {
		return sorted[sorted.len - 1]
	}
	if lo == hi {
		return sorted[lo]
	}
	frac := pos - f64(lo)
	return sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

fn compute_metric_summary(values []f64) MetricSummary {
	n := values.len
	if n == 0 {
		return MetricSummary{}
	}
	mut sorted := values.clone()
	sorted.sort()

	mut sum := 0.0
	for v in sorted {
		sum += v
	}
	mean := sum / f64(n)

	mut var_sum := 0.0
	for v in sorted {
		d := v - mean
		var_sum += d * d
	}
	std_dev := if n >= 2 { math.sqrt(var_sum / f64(n - 1)) } else { 0.0 }

	q1 := quantile_sorted(sorted, 0.25)
	median := quantile_sorted(sorted, 0.50)
	q3 := quantile_sorted(sorted, 0.75)
	p90 := quantile_sorted(sorted, 0.90)
	p99 := quantile_sorted(sorted, 0.99)
	iqr := q3 - q1
	lower_fence := q1 - 1.5 * iqr
	upper_fence := q3 + 1.5 * iqr

	mut outliers := 0
	for v in sorted {
		if v < lower_fence || v > upper_fence {
			outliers++
		}
	}
	outlier_pct := (f64(outliers) * 100.0) / f64(n)

	return MetricSummary{
		count:           n
		sum:             sum
		min:             sorted[0]
		max:             sorted[n - 1]
		mean:            mean
		std_dev:         std_dev
		q1:              q1
		median:          median
		q3:              q3
		p90:             p90
		p99:             p99
		iqr:             iqr
		lower_fence:     lower_fence
		upper_fence:     upper_fence
		outlier_count:   outliers
		outlier_pct:     outlier_pct
		outlier_warning: outlier_pct >= 10.0
	}
}

fn t_table95(df int) f64 {
	if df <= 1 {
		return 12.7062
	}
	table := [
		12.7062,
		4.3027,
		3.1824,
		2.7764,
		2.5706,
		2.4469,
		2.3646,
		2.3060,
		2.2622,
		2.2281,
		2.2010,
		2.1788,
		2.1604,
		2.1448,
		2.1314,
		2.1199,
		2.1098,
		2.1009,
		2.0930,
		2.0860,
		2.0796,
		2.0739,
		2.0687,
		2.0639,
		2.0595,
		2.0555,
		2.0518,
		2.0484,
		2.0452,
		2.0423,
	]
	if df <= 30 {
		return table[df - 1]
	}
	if df <= 40 {
		return 2.0423 + (f64(df - 30) / 10.0) * (2.0211 - 2.0423)
	}
	if df <= 60 {
		return 2.0211 + (f64(df - 40) / 20.0) * (2.0003 - 2.0211)
	}
	if df <= 80 {
		return 2.0003 + (f64(df - 60) / 20.0) * (1.9901 - 2.0003)
	}
	if df <= 100 {
		return 1.9901 + (f64(df - 80) / 20.0) * (1.9840 - 1.9901)
	}
	if df <= 120 {
		return 1.9840 + (f64(df - 100) / 20.0) * (1.9799 - 1.9840)
	}
	return 1.96
}

fn betacf(a f64, b f64, x f64) f64 {
	max_iter := 200
	eps := 3.0e-14
	fpmin := 1.0e-30
	qab := a + b
	qap := a + 1.0
	qam := a - 1.0
	mut c := 1.0
	mut d := 1.0 - qab * x / qap
	if math.abs(d) < fpmin {
		d = fpmin
	}
	d = 1.0 / d
	mut h := d
	for m in 1 .. max_iter + 1 {
		mf := f64(m)
		m2 := 2.0 * mf
		mut aa := mf * (b - mf) * x / ((qam + m2) * (a + m2))
		d = 1.0 + aa * d
		if math.abs(d) < fpmin {
			d = fpmin
		}
		c = 1.0 + aa / c
		if math.abs(c) < fpmin {
			c = fpmin
		}
		d = 1.0 / d
		h *= d * c
		aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2))
		d = 1.0 + aa * d
		if math.abs(d) < fpmin {
			d = fpmin
		}
		c = 1.0 + aa / c
		if math.abs(c) < fpmin {
			c = fpmin
		}
		d = 1.0 / d
		del := d * c
		h *= del
		if math.abs(del - 1.0) < eps {
			break
		}
	}
	return h
}

fn reg_inc_beta(a f64, b f64, x f64) f64 {
	if x <= 0.0 {
		return 0.0
	}
	if x >= 1.0 {
		return 1.0
	}
	bt := math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) +
		b * math.log(1.0 - x))
	if x < (a + 1.0) / (a + b + 2.0) {
		return bt * betacf(a, b, x) / a
	}
	return 1.0 - bt * betacf(b, a, 1.0 - x) / b
}

fn student_t_two_sided_p(t_abs f64, df f64) f64 {
	if df <= 0.0 || math.is_nan(df) || math.is_inf(df, 0) {
		return 1.0
	}
	if t_abs <= 0.0 || math.is_nan(t_abs) {
		return 1.0
	}
	if math.is_inf(t_abs, 0) {
		return 0.0
	}
	x := df / (df + t_abs * t_abs)
	p := reg_inc_beta(0.5 * df, 0.5, x)
	if p < 0.0 {
		return 0.0
	}
	if p > 1.0 {
		return 1.0
	}
	return p
}

fn student_t_crit_exact(df f64, alpha f64) f64 {
	if df <= 0.0 || math.is_nan(df) || math.is_inf(df, 0) || alpha <= 0.0 || alpha >= 1.0 || math.is_nan(alpha) {
		return 0.0
	}
	mut lo := 0.0
	mut hi := 1.0
	for student_t_two_sided_p(hi, df) > alpha && hi < 1.0e7 {
		hi *= 2.0
	}
	for _ in 0 .. 80 {
		mid := 0.5 * (lo + hi)
		if student_t_two_sided_p(mid, df) > alpha {
			lo = mid
		} else {
			hi = mid
		}
	}
	return 0.5 * (lo + hi)
}

fn welch_df(std1 f64, n1 int, std2 f64, n2 int) f64 {
	if n1 < 2 || n2 < 2 {
		return f64(if n1 + n2 - 2 > 0 { n1 + n2 - 2 } else { 0 })
	}
	v1 := (std1 * std1) / f64(n1)
	v2 := (std2 * std2) / f64(n2)
	num := (v1 + v2) * (v1 + v2)
	d1 := (v1 * v1) / f64(n1 - 1)
	d2 := (v2 * v2) / f64(n2 - 1)
	denom := d1 + d2
	if denom <= 0.0 {
		return f64(n1 + n2 - 2)
	}
	return num / denom
}

fn required_reps_for_mde(sigma_pct f64, mde_pct f64, alpha f64, power f64) int {
	if sigma_pct <= 0.0 || mde_pct <= 0.0 || math.is_nan(sigma_pct) || math.is_nan(mde_pct)
		|| math.is_inf(sigma_pct, 0) || math.is_inf(mde_pct, 0)
		|| alpha <= 0.0 || alpha >= 1.0 || power <= 0.5 || power >= 1.0 {
		return 0
	}
	beta_two := 2.0 * (1.0 - power)
	ratio := sigma_pct / mde_pct
	mut n := 3
	for _ in 0 .. 50 {
		df := f64(2 * (n - 1))
		t_a := student_t_crit_exact(df, alpha)
		t_b := student_t_crit_exact(df, beta_two)
		needed_f := 2.0 * ((t_a + t_b) * ratio) * ((t_a + t_b) * ratio)
		mut next_n := int(math.ceil(needed_f))
		if next_n < 3 {
			next_n = 3
		}
		if next_n > 10000 {
			return 10000
		}
		if next_n == n {
			break
		}
		n = next_n
	}
	return n
}

fn compute_paired_log_stats(base []f64, cand []f64, drift_pct f64, alpha f64) PairedLogResult {
	mut lrs := []f64{}
	limit := if base.len < cand.len { base.len } else { cand.len }
	for i in 0 .. limit {
		if base[i] > 0.0 && cand[i] > 0.0 {
			lrs << math.log(base[i] / cand[i])
		}
	}
	n := lrs.len
	eff_alpha := if alpha > 0.0 && alpha < 1.0 { alpha } else { 0.05 }
	safe_drift := if drift_pct > 0.0 { drift_pct } else { 0.0 }
	drift_log := math.log(1.0 + safe_drift / 100.0) / math.sqrt(2.0)
	floor_log := math.log(1.0 + 0.0025)
	eff_noise_log := math.sqrt(drift_log * drift_log + (0.5 * floor_log) * (0.5 * floor_log))

	if n < 2 {
		return PairedLogResult{
			pair_count:    n
			df:            0
			alpha:         eff_alpha
			drift_pct:     safe_drift
			eff_noise_log: eff_noise_log
			p_value:       1.0
			p_value_adj:   1.0
		}
	}

	mut sum_lr := 0.0
	for v in lrs {
		sum_lr += v
	}
	mean_lr := sum_lr / f64(n)

	mut var_sum := 0.0
	for v in lrs {
		d := v - mean_lr
		var_sum += d * d
	}
	sd_lr := math.sqrt(var_sum / f64(n - 1))
	se_lr := sd_lr / math.sqrt(f64(n))
	adj_se := math.sqrt(se_lr * se_lr + drift_log * drift_log + (0.5 * floor_log) * (0.5 * floor_log))

	df := n - 1
	t_stat := if adj_se > 0.0 { mean_lr / adj_se } else { 0.0 }
	p_val := student_t_two_sided_p(math.abs(t_stat), f64(df))
	t_crit := student_t_crit_exact(f64(df), eff_alpha)

	ci_low_lr := mean_lr - t_crit * adj_se
	ci_high_lr := mean_lr + t_crit * adj_se
	ci_excludes_zero := (ci_low_lr > 0.0 && ci_high_lr > 0.0) || (ci_low_lr < 0.0 && ci_high_lr < 0.0)
	sig := ci_excludes_zero && p_val < eff_alpha && math.abs(mean_lr) > eff_noise_log

	return PairedLogResult{
		pair_count:      n
		df:              df
		alpha:           eff_alpha
		drift_pct:       safe_drift
		mean_lr:         mean_lr
		se_lr:           se_lr
		eff_noise_log:   eff_noise_log
		adj_se:          adj_se
		t_stat:          t_stat
		t_crit:          t_crit
		p_value:         p_val
		p_value_adj:     p_val
		speedup_pct:     math.expm1(mean_lr) * 100.0
		ci_low_pct:      math.expm1(ci_low_lr) * 100.0
		ci_high_pct:     math.expm1(ci_high_lr) * 100.0
		significant:     sig
		significant_adj: sig
		is_improvement:  sig && mean_lr > 0.0
		is_regression:   sig && mean_lr < 0.0
	}
}

struct IndexedPVal {
	idx int
	p   f64
}

fn holm_bonferroni_adjust(pvals []f64) []f64 {
	m := pvals.len
	if m == 0 {
		return []f64{}
	}
	mut items := []IndexedPVal{cap: m}
	for i, p in pvals {
		items << IndexedPVal{
			idx: i
			p:   p
		}
	}
	items.sort(a.p < b.p)
	mut adjusted := []f64{len: m, init: 1.0}
	mut prev := 0.0
	for k, it in items {
		scaled := it.p * f64(m - k)
		mut val := if scaled > prev { scaled } else { prev }
		if val > 1.0 {
			val = 1.0
		}
		if val < 0.0 {
			val = 0.0
		}
		prev = val
		adjusted[it.idx] = val
	}
	return adjusted
}

fn compute_stat_diff(base MetricSummary, cand MetricSummary, threshold_pct f64) StatDiffResult {
	n1 := base.count
	n2 := cand.count
	diff_abs := cand.mean - base.mean
	diff_pct := if base.mean != 0.0 { (diff_abs / base.mean) * 100.0 } else { 0.0 }
	df := n1 + n2 - 2
	if n1 < 1 || n2 < 1 || df < 1 {
		return StatDiffResult{
			baseline_count:  n1
			candidate_count: n2
			baseline_mean:   base.mean
			candidate_mean:  cand.mean
			baseline_std:    base.std_dev
			candidate_std:   cand.std_dev
			diff_abs:        diff_abs
			diff_pct:        diff_pct
			df:              df
			t_crit:          0.0
			pooled_std:      0.0
			std_err:         0.0
			ci_low_abs:      diff_abs
			ci_high_abs:     diff_abs
			ci_low_pct:      diff_pct
			ci_high_pct:     diff_pct
			threshold_pct:   threshold_pct
			significant:     false
			is_regression:   false
			is_improvement:  false
		}
	}

	var1 := base.std_dev * base.std_dev
	var2 := cand.std_dev * cand.std_dev
	sp2 := (f64(n1 - 1) * var1 + f64(n2 - 1) * var2) / f64(df)
	pooled_std := if sp2 > 0.0 { math.sqrt(sp2) } else { 0.0 }
	std_err := pooled_std * math.sqrt((1.0 / f64(n1)) + (1.0 / f64(n2)))
	df_ex := welch_df(base.std_dev, n1, cand.std_dev, n2)
	t_crit := t_table95(df)
	margin_abs := t_crit * std_err

	ci_low_abs := diff_abs - margin_abs
	ci_high_abs := diff_abs + margin_abs
	ci_low_pct := if base.mean != 0.0 { (ci_low_abs / base.mean) * 100.0 } else { 0.0 }
	ci_high_pct := if base.mean != 0.0 { (ci_high_abs / base.mean) * 100.0 } else { 0.0 }

	thresh := math.abs(threshold_pct)
	is_reg := base.mean > 0.0 && diff_pct >= thresh && ci_low_pct >= thresh && ci_high_pct > 0.0
	is_imp := base.mean > 0.0 && diff_pct <= -thresh && ci_high_pct <= -thresh && ci_low_pct < 0.0

	return StatDiffResult{
		baseline_count:  n1
		candidate_count: n2
		baseline_mean:   base.mean
		candidate_mean:  cand.mean
		baseline_std:    base.std_dev
		candidate_std:   cand.std_dev
		diff_abs:        diff_abs
		diff_pct:        diff_pct
		df:              df
		df_exact:        df_ex
		t_crit:          t_crit
		pooled_std:      pooled_std
		std_err:         std_err
		ci_low_abs:      ci_low_abs
		ci_high_abs:     ci_high_abs
		ci_low_pct:      ci_low_pct
		ci_high_pct:     ci_high_pct
		threshold_pct:   thresh
		significant:     is_reg || is_imp
		is_regression:   is_reg
		is_improvement:  is_imp
	}
}
