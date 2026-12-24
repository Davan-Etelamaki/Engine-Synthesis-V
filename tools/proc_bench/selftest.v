module main

import math
import os

fn run_self_test() ! {
	exe := os.executable()
	fast_cmd := [exe, '--burn-work', '200000']
	slow_cmd := [exe, '--burn-work', '2500000']

	cfg := BenchConfig{
		min_samples:   5
		duration_ms:   50
		max_samples:   12
		warmup:        1
		threshold_pct: 20.0
	}

	// Positive arm 1: identical fast workload vs itself must NOT trigger a regression.
	fast_a := run_benchmark(fast_cmd, cfg)!
	fast_b := run_benchmark(fast_cmd, cfg)!
	if fast_a.sample_count < 5 || fast_b.sample_count < 5 {
		return error('expected >= 5 samples in positive arm')
	}
	if fast_a.metrics.wall_ms.mean <= 0.0 || fast_a.metrics.wall_ms.sum <= 0.0 || fast_a.metrics.wall_ms.p99 < fast_a.metrics.wall_ms.p90 {
		return error('invalid wall_ms summary fields (sum/p90/p99)')
	}
	same_diff := compute_stat_diff(fast_a.metrics.wall_ms, fast_b.metrics.wall_ms, 50.0)
	if same_diff.is_regression {
		return error('positive arm false-positive regression on identical workload: diff=${same_diff.diff_pct:.2f}%')
	}
	println('PASS [pos-1]: identical workload comparison clean (mean=${fast_a.metrics.wall_ms.mean:.3f}ms p90=${fast_a.metrics.wall_ms.p90:.3f}ms p99=${fast_a.metrics.wall_ms.p99:.3f}ms hw_counters=${fast_a.hw_counters_available})')

	// Sabotage arm 1: known slower workload MUST trigger statistically+practically significant regression.
	slow_rep := run_benchmark(slow_cmd, cfg)!
	reg_diff := compute_stat_diff(fast_a.metrics.wall_ms, slow_rep.metrics.wall_ms, 20.0)
	if !reg_diff.is_regression || !reg_diff.significant {
		return error('sabotage arm failed to detect known slower command: diff=${reg_diff.diff_pct:.2f}% ci=[${reg_diff.ci_low_pct:.2f}%, ${reg_diff.ci_high_pct:.2f}%]')
	}
	println('PASS [sabotage-1]: known slower command flagged RED regression (${fast_a.metrics.wall_ms.mean:.3f}ms -> ${slow_rep.metrics.wall_ms.mean:.3f}ms, ${reg_diff.diff_pct:+.1f}%, 95% CI [${reg_diff.ci_low_pct:+.1f}%, ${reg_diff.ci_high_pct:+.1f}%])')

	// Positive arm 2: Tukey IQR outlier detector + noisy non-significant 95% CI + Holm-Bonferroni.
	clean_series := compute_metric_summary([10.0, 10.1, 9.9, 10.2, 9.8, 10.0, 10.1, 9.9, 10.0, 10.0])
	if clean_series.outlier_count != 0 || clean_series.outlier_warning {
		return error('clean series unexpectedly reported outliers=${clean_series.outlier_count}')
	}
	outlier_series := compute_metric_summary([10.0, 10.1, 9.9, 10.2, 9.8, 10.0, 10.1, 9.9, 10.0, 50.0])
	if outlier_series.outlier_count != 1 || !outlier_series.outlier_warning {
		return error('outlier series failed to flag >=10% outlier warning (count=${outlier_series.outlier_count}, pct=${outlier_series.outlier_pct:.1f}%)')
	}
	noisy_base := compute_metric_summary([5.0, 15.0, 5.0, 15.0, 10.0])
	noisy_cand := compute_metric_summary([11.5, 12.0, 11.0, 12.5, 11.5])
	noisy_diff := compute_stat_diff(noisy_base, noisy_cand, 10.0)
	if noisy_diff.significant {
		return error('noisy overlapping 95% CI unexpectedly marked significant')
	}
	holm := holm_bonferroni_adjust([0.01, 0.04, 0.03])
	if math.abs(holm[0] - 0.03) > 1e-9 || math.abs(holm[2] - 0.06) > 1e-9 || math.abs(holm[1] - 0.06) > 1e-9 {
		return error('holm-bonferroni adjustment mismatch: ${holm}')
	}
	println('PASS [pos-2]: Tukey IQR outlier warning, noisy 95% CI, and Holm-Bonferroni verified')

	// Positive arm 3: ABBA palindromic schedule + log-space paired Student-t + GPU drift gate PASS.
	abba_cfg := BenchConfig{
		min_samples:   8
		duration_ms:   20
		max_samples:   12
		warmup:        1
		abba_mode:     true
		compare_mode:  true
		threshold_pct: 20.0
		alpha:         0.05
	}
	abba_rep := run_abba_compare([fast_cmd, slow_cmd], abba_cfg)!
	if abba_rep.schedule != 'abba' || abba_rep.comparisons.len != 1 || !abba_rep.comparisons[0].paired_log.is_regression {
		return error('abba paired log-t failed to detect slow regression: p=${abba_rep.comparisons[0].paired_log.p_value}')
	}
	// Stable discrete GPU slots must PASS drift gate (including per-variant power isolation:
	// variant 0 at 200W and variant 1 at 300W have 0% per-variant power drift!)
	stable_slots := [
		[
			SlotTelemetry{wall_ms: 10.0, gpu_available: true, sm_clock_mhz: 2500.0, temp_c: 62.0, power_mw: 200000.0},
			SlotTelemetry{wall_ms: 10.02, gpu_available: true, sm_clock_mhz: 2520.0, temp_c: 63.0, power_mw: 204000.0},
		],
		[
			SlotTelemetry{wall_ms: 8.0, gpu_available: true, sm_clock_mhz: 2500.0, temp_c: 64.0, power_mw: 300000.0},
			SlotTelemetry{wall_ms: 8.01, gpu_available: true, sm_clock_mhz: 2515.0, temp_c: 65.0, power_mw: 305000.0},
		],
	]
	stable_dr := evaluate_gpu_drift_gate('discrete', stable_slots, [[10.0, 10.01], [10.02, 10.01]])
	if !stable_dr.passed {
		return error('stable GPU drift gate unexpectedly failed: ${stable_dr.violations}')
	}
	println('PASS [pos-3]: ABBA palindromic paired log-t + stable per-variant GPU drift gate GREEN')

	// Sabotage arm 2: exact statistical 95% CI + GPU drift-gate rejection on excessive clock/thermal/power drift.
	tight_base := compute_metric_summary([100.0, 101.0, 99.0, 100.5, 99.5])
	tight_slow := compute_metric_summary([120.0, 121.0, 119.0, 120.5, 119.5])
	tight_diff := compute_stat_diff(tight_base, tight_slow, 10.0)
	if !tight_diff.is_regression || math.abs(tight_diff.diff_pct - 20.0) > 0.01 {
		return error('tight statistical regression check failed: diff=${tight_diff.diff_pct:.2f}%')
	}
	drifted_slots := [
		[
			SlotTelemetry{wall_ms: 10.0, gpu_available: true, sm_clock_mhz: 2500.0, temp_c: 60.0, power_mw: 200000.0},
			SlotTelemetry{wall_ms: 10.5, gpu_available: true, sm_clock_mhz: 2300.0, temp_c: 88.0, power_mw: 240000.0},
		],
	]
	drifted_dr := evaluate_gpu_drift_gate('discrete', drifted_slots, [[10.0, 10.5], [10.2, 10.8]])
	if drifted_dr.passed || drifted_dr.violations.len < 4 {
		return error('sabotage GPU drift gate failed to reject drifted telemetry: violations=${drifted_dr.violations}')
	}
	println('PASS [sabotage-2]: exact 95% CI regression + GPU drift-gate sabotage rejection verified (${drifted_dr.violations.len} violations caught)')

	println('[PASS] es-proc-bench --self-test (3 GREEN + 2 RED sabotage arms)')
}
