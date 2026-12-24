module main

import math

struct SlotTelemetry {
	wall_ms          f64
	gpu_available    bool
	sm_clock_mhz     f64
	mem_clock_mhz    f64
	temp_c           f64
	power_mw         f64
	throttle_reasons u64
}

struct GpuDriftThresholds {
	profile                     string
	max_clock_drift_pct         f64
	max_clock_drift_relaxed_pct f64
	max_power_drift_pct         f64
	max_temp_drift_c            f64
	max_temp_c                  f64
	max_timing_drift_pct        f64
}

struct VariantDriftStats {
	variant_index   int
	sample_count    int
	clock_drift_pct f64
	power_drift_pct f64
	temp_drift_c    f64
	max_temp_c      f64
	mean_power_w    f64
}

struct GpuDriftReport {
	profile                      string
	gpu_available                bool
	passed                       bool
	effective_clock_limit_pct    f64
	max_clock_drift_pct          f64
	max_power_drift_pct          f64
	max_temp_drift_c             f64
	max_temp_c                   f64
	within_round_timing_drift_pct f64
	across_round_timing_drift_pct f64
	timing_drift_pct             f64
	per_variant                  []VariantDriftStats
	violations                   []string
}

fn abba_round_order(num_variants int, round_idx int) []int {
	if num_variants <= 0 {
		return []int{}
	}
	shift := ((round_idx % num_variants) + num_variants) % num_variants
	mut order := []int{cap: num_variants * 2}
	for i in 0 .. num_variants {
		order << (shift + i) % num_variants
	}
	for i in 0 .. num_variants {
		order << (shift + (num_variants - 1 - i)) % num_variants
	}
	return order
}

fn gpu_drift_thresholds_for(profile string) GpuDriftThresholds {
	if profile == 'unified' {
		return GpuDriftThresholds{
			profile:                     'unified'
			max_clock_drift_pct:         5.0
			max_clock_drift_relaxed_pct: 5.0
			max_power_drift_pct:         50.0
			max_temp_drift_c:            10.0
			max_temp_c:                  85.0
			max_timing_drift_pct:        2.0
		}
	}
	return GpuDriftThresholds{
		profile:                     'discrete'
		max_clock_drift_pct:         2.0
		max_clock_drift_relaxed_pct: 3.0
		max_power_drift_pct:         10.0
		max_temp_drift_c:            5.0
		max_temp_c:                  85.0
		max_timing_drift_pct:        2.0
	}
}

fn compute_perf_per_watt_delta_pct(base_wall_ms f64, base_power_w f64, cand_wall_ms f64, cand_power_w f64) (f64, bool) {
	if base_wall_ms <= 0.0 || base_power_w <= 0.0 || cand_wall_ms <= 0.0 || cand_power_w <= 0.0 {
		return 0.0, false
	}
	base_ppw := 1.0 / (base_wall_ms * base_power_w)
	cand_ppw := 1.0 / (cand_wall_ms * cand_power_w)
	return ((cand_ppw - base_ppw) / base_ppw) * 100.0, true
}

fn compute_timing_drift(base_round_pairs [][]f64) (f64, f64) {
	if base_round_pairs.len == 0 {
		return 0.0, 0.0
	}
	mut fwd_sum := 0.0
	mut rev_sum := 0.0
	mut pair_n := 0
	mut round_means := []f64{cap: base_round_pairs.len}
	for rp in base_round_pairs {
		if rp.len >= 2 {
			fwd_sum += rp[0]
			rev_sum += rp[1]
			pair_n++
			round_means << (rp[0] + rp[1]) * 0.5
		} else if rp.len == 1 {
			round_means << rp[0]
		}
	}
	mut within_pct := 0.0
	if pair_n > 0 {
		fwd_mean := fwd_sum / f64(pair_n)
		rev_mean := rev_sum / f64(pair_n)
		all_mean := (fwd_mean + rev_mean) * 0.5
		if all_mean > 0.0 {
			within_pct = (math.abs(rev_mean - fwd_mean) / all_mean) * 100.0
		}
	}
	mut across_pct := 0.0
	if round_means.len >= 2 {
		half := round_means.len / 2
		mut early_sum := 0.0
		for i in 0 .. half {
			early_sum += round_means[i]
		}
		mut late_sum := 0.0
		for i in round_means.len - half .. round_means.len {
			late_sum += round_means[i]
		}
		early_mean := early_sum / f64(half)
		late_mean := late_sum / f64(half)
		overall := (early_mean + late_mean) * 0.5
		if overall > 0.0 {
			across_pct = (math.abs(late_mean - early_mean) / overall) * 100.0
		}
	}
	return within_pct, across_pct
}

fn evaluate_gpu_drift_gate(profile string, variant_slots [][]SlotTelemetry, base_round_pairs [][]f64) GpuDriftReport {
	thresh := gpu_drift_thresholds_for(profile)
	within_pct, across_pct := compute_timing_drift(base_round_pairs)
	timing_drift := if within_pct > across_pct { within_pct } else { across_pct }

	mut any_gpu := false
	mut worst_clock := 0.0
	mut worst_power := 0.0
	mut worst_temp_drift := 0.0
	mut worst_temp := 0.0
	mut per_var := []VariantDriftStats{cap: variant_slots.len}

	for v_idx, slots in variant_slots {
		mut clk_vals := []f64{}
		mut pwr_vals := []f64{}
		mut tmp_vals := []f64{}
		for s in slots {
			if !s.gpu_available {
				continue
			}
			any_gpu = true
			if s.sm_clock_mhz > 0.0 {
				clk_vals << s.sm_clock_mhz
			}
			if s.power_mw > 0.0 {
				pwr_vals << s.power_mw
			}
			if s.temp_c > 0.0 {
				tmp_vals << s.temp_c
			}
		}

		mut clk_drift := 0.0
		if clk_vals.len >= 2 {
			cs := compute_metric_summary(clk_vals)
			if cs.mean > 0.0 {
				clk_drift = ((cs.max - cs.min) / cs.mean) * 100.0
			}
		}

		mut pwr_drift := 0.0
		mut mean_pwr_w := 0.0
		if pwr_vals.len >= 1 {
			ps := compute_metric_summary(pwr_vals)
			mean_pwr_w = ps.mean / 1000.0
			if pwr_vals.len >= 2 && ps.mean > 0.0 {
				pwr_drift = ((ps.max - ps.min) / ps.mean) * 100.0
			}
		}

		mut tmp_drift := 0.0
		mut max_tmp := 0.0
		if tmp_vals.len >= 1 {
			ts := compute_metric_summary(tmp_vals)
			max_tmp = ts.max
			if tmp_vals.len >= 2 {
				tmp_drift = ts.max - ts.min
			}
		}

		if clk_drift > worst_clock {
			worst_clock = clk_drift
		}
		if pwr_drift > worst_power {
			worst_power = pwr_drift
		}
		if tmp_drift > worst_temp_drift {
			worst_temp_drift = tmp_drift
		}
		if max_tmp > worst_temp {
			worst_temp = max_tmp
		}

		per_var << VariantDriftStats{
			variant_index:   v_idx
			sample_count:    slots.len
			clock_drift_pct: clk_drift
			power_drift_pct: pwr_drift
			temp_drift_c:    tmp_drift
			max_temp_c:      max_tmp
			mean_power_w:    mean_pwr_w
		}
	}

	thermal_stable := worst_temp_drift <= thresh.max_temp_drift_c && worst_temp <= thresh.max_temp_c
	eff_clock_limit := if thresh.profile == 'discrete' && within_pct < 0.5 && across_pct < 0.5 && thermal_stable {
		thresh.max_clock_drift_relaxed_pct
	} else {
		thresh.max_clock_drift_pct
	}

	mut violations := []string{}
	if any_gpu {
		if worst_clock > eff_clock_limit {
			violations << 'clock_drift_pct=${worst_clock:.2f}% > ${eff_clock_limit:.2f}%'
		}
		if worst_power > thresh.max_power_drift_pct {
			violations << 'power_drift_pct=${worst_power:.2f}% > ${thresh.max_power_drift_pct:.2f}%'
		}
		if worst_temp_drift > thresh.max_temp_drift_c {
			violations << 'temp_drift_c=${worst_temp_drift:.2f}C > ${thresh.max_temp_drift_c:.2f}C'
		}
		if worst_temp > thresh.max_temp_c {
			violations << 'max_temp_c=${worst_temp:.2f}C > ${thresh.max_temp_c:.2f}C'
		}
	}
	if timing_drift > thresh.max_timing_drift_pct {
		violations << 'timing_drift_pct=${timing_drift:.2f}% > ${thresh.max_timing_drift_pct:.2f}%'
	}

	return GpuDriftReport{
		profile:                       thresh.profile
		gpu_available:                 any_gpu
		passed:                        violations.len == 0
		effective_clock_limit_pct:     eff_clock_limit
		max_clock_drift_pct:           worst_clock
		max_power_drift_pct:           worst_power
		max_temp_drift_c:              worst_temp_drift
		max_temp_c:                    worst_temp
		within_round_timing_drift_pct: within_pct
		across_round_timing_drift_pct: across_pct
		timing_drift_pct:              timing_drift
		per_variant:                   per_var
		violations:                    violations
	}
}
