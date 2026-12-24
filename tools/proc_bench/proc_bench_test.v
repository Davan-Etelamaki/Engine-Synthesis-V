// Unit and probe tests for tools/proc_bench (es-proc-bench).
// Verifies Bessel std dev, p90/p99/sum, Tukey IQR outliers, Student's t 95% CI,
// log-space paired Student-t + Holm-Bonferroni, ABBA palindromic rotation,
// NVML GPU drift-gate profiles + perf-per-watt, and live process probing.
module main

import math
import os

fn test_metric_summary_p90_p99_sum_and_tukey_outliers() {
	vals := [10.0, 10.2, 9.8, 10.1, 9.9, 10.0, 10.3, 9.7, 10.0, 45.0]
	s := compute_metric_summary(vals)
	assert s.count == 10
	assert math.abs(s.sum - 135.0) < 1e-9
	assert math.abs(s.min - 9.7) < 1e-9
	assert math.abs(s.max - 45.0) < 1e-9
	assert math.abs(s.median - 10.0) < 1e-9
	assert s.p90 > s.q3
	assert s.p99 > s.p90 && s.p99 <= s.max
	assert s.iqr > 0.0
	assert s.outlier_count == 1
	assert math.abs(s.outlier_pct - 10.0) < 1e-9
	assert s.outlier_warning

	clean := [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
	c := compute_metric_summary(clean)
	assert c.count == 8
	assert math.abs(c.sum - 40.0) < 1e-9
	assert math.abs(c.mean - 5.0) < 1e-9
	assert math.abs(c.std_dev - math.sqrt(32.0 / 7.0)) < 1e-9
	// q1=4.0, q3=5.5, iqr=1.5, upper_fence=7.75 -> 9.0 is 1 Tukey outlier (12.5% >= 10%)
	assert c.outlier_count == 1
	assert c.outlier_warning

	no_out := compute_metric_summary([4.0, 4.2, 4.5, 4.8, 5.0, 5.2, 5.5, 5.8])
	assert no_out.outlier_count == 0
	assert !no_out.outlier_warning
}

fn test_t_table95_and_exact_student_t_p_value() {
	assert math.abs(t_table95(1) - 12.7062) < 1e-4
	assert math.abs(t_table95(8) - 2.3060) < 1e-4
	assert math.abs(t_table95(30) - 2.0423) < 1e-4
	assert math.abs(t_table95(60) - 2.0003) < 1e-4
	assert math.abs(t_table95(500) - 1.96) < 1e-6

	// Exact two-sided Student-t p-value at known critical values must equal 0.05
	assert math.abs(student_t_two_sided_p(2.306004, 8) - 0.05) < 1e-5
	assert math.abs(student_t_two_sided_p(2.042272, 30) - 0.05) < 1e-5
	assert math.abs(student_t_crit_exact(8, 0.05) - 2.306004) < 1e-4
	assert math.abs(student_t_crit_exact(30, 0.05) - 2.042272) < 1e-4
}

fn test_paired_log_student_t_and_holm_bonferroni() {
	base := [100.0, 102.0, 99.0, 101.0, 100.5, 99.5]
	faster := [80.0, 81.5, 79.2, 80.8, 80.4, 79.6]
	res := compute_paired_log_stats(base, faster, 0.2, 0.05)
	assert res.pair_count == 6
	assert res.df == 5
	// base/cand = 1.25 -> speedup_pct = +25%
	assert math.abs(res.speedup_pct - 25.0) < 0.2
	assert res.p_value < 0.001
	assert res.significant
	assert res.is_improvement
	assert !res.is_regression

	// Tiny change swallowed by large drift_pct must NOT be significant
	tiny := [99.6, 101.6, 98.6, 100.6, 100.1, 99.1]
	res_drift := compute_paired_log_stats(base, tiny, 2.0, 0.05)
	assert !res_drift.significant

	// Holm-Bonferroni step-down monotonicity
	adj := holm_bonferroni_adjust([0.005, 0.04, 0.02, 0.025])
	// Sorted: idx0=0.005 (*4=0.02), idx2=0.02 (*3=0.06), idx3=0.025 (*2=0.05 -> max(0.06,0.05)=0.06), idx1=0.04 (*1=0.04 -> 0.06)
	assert math.abs(adj[0] - 0.02) < 1e-9
	assert math.abs(adj[2] - 0.06) < 1e-9
	assert math.abs(adj[3] - 0.06) < 1e-9
	assert math.abs(adj[1] - 0.06) < 1e-9
}

fn test_abba_palindromic_rotation() {
	assert abba_round_order(2, 0) == [0, 1, 1, 0]
	assert abba_round_order(2, 1) == [1, 0, 0, 1]
	assert abba_round_order(3, 0) == [0, 1, 2, 2, 1, 0]
	assert abba_round_order(3, 1) == [1, 2, 0, 0, 2, 1]
	assert abba_round_order(3, 2) == [2, 0, 1, 1, 0, 2]
}

fn test_gpu_drift_gate_profiles_and_perf_per_watt() {
	// Discrete relaxed clock rule: 2.5% clock drift passes ONLY when timing drift < 0.5% and thermals stable
	relaxed_slots := [
		[
			SlotTelemetry{wall_ms: 10.0, gpu_available: true, sm_clock_mhz: 2000.0, temp_c: 65.0, power_mw: 200000.0},
			SlotTelemetry{wall_ms: 10.01, gpu_available: true, sm_clock_mhz: 2050.0, temp_c: 66.0, power_mw: 205000.0},
		],
	]
	dr_ok := evaluate_gpu_drift_gate('discrete', relaxed_slots, [[10.0, 10.01], [10.01, 10.02]])
	assert dr_ok.passed
	assert math.abs(dr_ok.effective_clock_limit_pct - 3.0) < 1e-9

	// Same 2.5% clock drift with timing drift 1.0% (>= 0.5%) falls back to 2.0% limit and FAILS RED
	dr_fail := evaluate_gpu_drift_gate('discrete', relaxed_slots, [[10.0, 10.1], [10.0, 10.1]])
	assert !dr_fail.passed
	assert math.abs(dr_fail.effective_clock_limit_pct - 2.0) < 1e-9

	// Unified profile allows up to 5% clock, 50% power, 10C temp drift
	uni_slots := [
		[
			SlotTelemetry{wall_ms: 10.0, gpu_available: true, sm_clock_mhz: 1000.0, temp_c: 55.0, power_mw: 10000.0},
			SlotTelemetry{wall_ms: 10.02, gpu_available: true, sm_clock_mhz: 1040.0, temp_c: 63.0, power_mw: 14000.0},
		],
	]
	dr_uni := evaluate_gpu_drift_gate('unified', uni_slots, [[10.0, 10.02], [10.01, 10.02]])
	assert dr_uni.passed

	// Perf-per-watt delta: half the time at same power -> +100% perf/watt
	ppw, ok := compute_perf_per_watt_delta_pct(10.0, 200.0, 5.0, 200.0)
	assert ok
	assert math.abs(ppw - 100.0) < 1e-6
}

fn test_stat_diff_pooled_t_ci_significance() {
	base := compute_metric_summary([100.0, 101.0, 99.0, 100.5, 99.5])
	cand_reg := compute_metric_summary([120.0, 121.0, 119.0, 120.5, 119.5])
	d_reg := compute_stat_diff(base, cand_reg, 10.0)
	assert d_reg.df == 8
	assert math.abs(d_reg.diff_pct - 20.0) < 1e-6
	assert d_reg.ci_low_pct > 10.0
	assert d_reg.significant && d_reg.is_regression && !d_reg.is_improvement

	cand_imp := compute_metric_summary([80.0, 81.0, 79.0, 80.5, 79.5])
	d_imp := compute_stat_diff(base, cand_imp, 10.0)
	assert d_imp.significant && d_imp.is_improvement && !d_imp.is_regression

	cand_border := compute_metric_summary([110.5, 112.0, 109.0, 111.0, 110.0])
	d_border := compute_stat_diff(base, cand_border, 10.0)
	assert d_border.ci_low_pct < 10.0 && !d_border.significant
}

fn test_probe_once_and_stderr_drain() {
	s := probe_once_with_gpu(['/bin/sh', '-c', 'i=0; while [ "$i" -lt 256 ]; do printf "0123456789abcdef0123456789abcdef\\n" >&2; i=$((i+1)); done'], false) or {
		assert false, 'probe_once_with_gpu failed: ${err}'
		return
	}
	assert s.exit_code == 0 && s.term_signal == 0
	assert s.wall_ns > 0 && s.max_rss_kib > 0
	assert s.stderr_truncated && s.stderr_text.len == 4095
}

fn test_load_summary_from_series_json() {
	tmp := os.join_path(os.temp_dir(), 'es_proc_bench_series_test.json')
	os.write_file(tmp, '{"samples":[100.0, 102.0, 98.0, 100.0]}') or {
		assert false, 'write_file failed: ${err}'
		return
	}
	defer {
		os.rm(tmp) or {}
	}
	sum := load_summary_from_json_file(tmp) or {
		assert false, 'load_summary_from_json_file failed: ${err}'
		return
	}
	assert sum.count == 4
	assert math.abs(sum.mean - 100.0) < 1e-9
}
