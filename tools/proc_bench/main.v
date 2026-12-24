module main

import json2
import math
import os
import time

#flag -I @DIR
#flag @DIR/perf_probe.c
#flag @DIR/gpu_telemetry.c
#flag -ldl
#include "perf_probe.h"
#include "gpu_telemetry.h"

struct C.es_proc_sample_t {
	wall_ns               i64
	utime_us              i64
	stime_us              i64
	max_rss_kib           i64
	minflt                i64
	majflt                i64
	cycles                u64
	instructions          u64
	cache_refs            u64
	cache_misses          u64
	branch_misses         u64
	exit_code             int
	term_signal           int
	hw_counters_available int
	probe_errno           int
	stderr_len            int
	stderr_truncated      int
	stderr_buf            [4096]u8
}

struct C.es_gpu_snapshot_t {
	gpu_available    int
	device_index     int
	sm_clock_mhz     u32
	mem_clock_mhz    u32
	temp_c           u32
	power_mw         u32
	throttle_reasons u64
}

fn C.es_perf_probe_run(argv &&char, out &C.es_proc_sample_t) int
fn C.es_perf_probe_burn(iters u64) u64
fn C.es_gpu_telemetry_init(device_index int) int
fn C.es_gpu_telemetry_sample(out &C.es_gpu_snapshot_t) int
fn C.es_gpu_telemetry_shutdown()

struct BenchConfig {
mut:
	min_samples        int    = 3
	duration_ms        i64    = 3000
	max_samples        int    = 1000
	warmup             int    = 1
	allow_failures     bool
	json_output        bool
	compare_mode       bool
	abba_mode          bool
	gpu_drift_gate     bool
	gpu_profile        string = 'discrete'
	stat_diff_mode     bool
	fail_on_regression bool
	self_test_mode     bool
	threshold_pct      f64    = 5.0
	alpha              f64    = 0.05
	baseline_path      string
	candidate_path     string
	commands           [][]string
	burn_iters         u64
	burn_mode          bool
}

struct ProcSample {
	wall_ns               i64
	utime_us              i64
	stime_us              i64
	max_rss_kib           i64
	minflt                i64
	majflt                i64
	cycles                u64
	instructions          u64
	cache_refs            u64
	cache_misses          u64
	branch_misses         u64
	exit_code             int
	term_signal           int
	hw_counters_available bool
	stderr_text           string
	stderr_truncated      bool
	gpu                   SlotTelemetry
}

struct BenchMetrics {
	wall_ms       MetricSummary
	user_ms       MetricSummary
	sys_ms        MetricSummary
	max_rss_kib   MetricSummary
	minflt        MetricSummary
	majflt        MetricSummary
	cycles        MetricSummary
	instructions  MetricSummary
	ipc           MetricSummary
	cache_refs    MetricSummary
	cache_misses  MetricSummary
	branch_misses MetricSummary
	sm_clock_mhz  MetricSummary
	mem_clock_mhz MetricSummary
	temp_c        MetricSummary
	power_w       MetricSummary
}

struct BenchReport {
	schema                string = 'esv-proc-bench'
	schema_version        int    = 1
	command               []string
	sample_count          int
	warmup_count          int
	failed_count          int
	hw_counters_available bool
	gpu_available         bool
	metrics               BenchMetrics
	wall_ms_samples       []f64
}

struct CompareEntry {
	index                   int
	command                 []string
	diff                    StatDiffResult
	paired_log              PairedLogResult
	perf_per_watt_available bool
	perf_per_watt_delta_pct f64
}

struct CompareReport {
	schema         string = 'esv-proc-bench-compare'
	schema_version int    = 1
	schedule       string = 'sequential'
	threshold_pct  f64
	alpha          f64
	gpu_drift_gate bool
	drift_report   GpuDriftReport
	reports        []BenchReport
	comparisons    []CompareEntry
}

struct StatDiffReport {
	schema         string = 'esv-proc-bench-stat-diff'
	schema_version int    = 1
	baseline       MetricSummary
	candidate      MetricSummary
	diff           StatDiffResult
}

struct SeriesInput {
	samples []f64
}

fn probe_once_with_gpu(cmd []string, sample_gpu bool) !ProcSample {
	if cmd.len == 0 {
		return error('empty command')
	}
	mut g0 := C.es_gpu_snapshot_t{}
	mut g1 := C.es_gpu_snapshot_t{}
	mut ok0 := false
	mut ok1 := false
	if sample_gpu {
		ok0 = C.es_gpu_telemetry_sample(&g0) != 0
	}

	mut c_argv := []&char{cap: cmd.len + 1}
	for arg in cmd {
		c_argv << &char(arg.str)
	}
	c_argv << &char(unsafe { nil })
	mut raw := C.es_proc_sample_t{}
	rc := C.es_perf_probe_run(c_argv.data, &raw)

	if sample_gpu {
		ok1 = C.es_gpu_telemetry_sample(&g1) != 0
	}

	if rc != 0 {
		return error('probe execution failed for `${cmd[0]}` (errno=${rc})')
	}
	stderr_str := if raw.stderr_len > 0 {
		unsafe { tos(&u8(&raw.stderr_buf[0]), raw.stderr_len).clone() }
	} else {
		''
	}

	wall_ms := f64(raw.wall_ns) / 1_000_000.0
	mut slot_gpu := SlotTelemetry{
		wall_ms: wall_ms
	}
	if ok0 && ok1 {
		slot_gpu = SlotTelemetry{
			wall_ms:          wall_ms
			gpu_available:    true
			sm_clock_mhz:     0.5 * (f64(g0.sm_clock_mhz) + f64(g1.sm_clock_mhz))
			mem_clock_mhz:    0.5 * (f64(g0.mem_clock_mhz) + f64(g1.mem_clock_mhz))
			temp_c:           if g1.temp_c > g0.temp_c { f64(g1.temp_c) } else { f64(g0.temp_c) }
			power_mw:         0.5 * (f64(g0.power_mw) + f64(g1.power_mw))
			throttle_reasons: g0.throttle_reasons | g1.throttle_reasons
		}
	} else if ok1 {
		slot_gpu = SlotTelemetry{
			wall_ms:          wall_ms
			gpu_available:    true
			sm_clock_mhz:     f64(g1.sm_clock_mhz)
			mem_clock_mhz:    f64(g1.mem_clock_mhz)
			temp_c:           f64(g1.temp_c)
			power_mw:         f64(g1.power_mw)
			throttle_reasons: g1.throttle_reasons
		}
	} else if ok0 {
		slot_gpu = SlotTelemetry{
			wall_ms:          wall_ms
			gpu_available:    true
			sm_clock_mhz:     f64(g0.sm_clock_mhz)
			mem_clock_mhz:    f64(g0.mem_clock_mhz)
			temp_c:           f64(g0.temp_c)
			power_mw:         f64(g0.power_mw)
			throttle_reasons: g0.throttle_reasons
		}
	}

	return ProcSample{
		wall_ns:               raw.wall_ns
		utime_us:              raw.utime_us
		stime_us:              raw.stime_us
		max_rss_kib:           raw.max_rss_kib
		minflt:                raw.minflt
		majflt:                raw.majflt
		cycles:                raw.cycles
		instructions:          raw.instructions
		cache_refs:            raw.cache_refs
		cache_misses:          raw.cache_misses
		branch_misses:         raw.branch_misses
		exit_code:             raw.exit_code
		term_signal:           raw.term_signal
		hw_counters_available: raw.hw_counters_available != 0
		stderr_text:           stderr_str
		stderr_truncated:      raw.stderr_truncated != 0
		gpu:                   slot_gpu
	}
}

fn build_report(cmd []string, samples []ProcSample, warmup_count int, failed_count int) BenchReport {
	mut hw_avail := false
	mut gpu_avail := false
	for s in samples {
		if s.hw_counters_available {
			hw_avail = true
		}
		if s.gpu.gpu_available {
			gpu_avail = true
		}
	}

	mut wall_ms := []f64{cap: samples.len}
	mut user_ms := []f64{cap: samples.len}
	mut sys_ms := []f64{cap: samples.len}
	mut max_rss := []f64{cap: samples.len}
	mut minflt := []f64{cap: samples.len}
	mut majflt := []f64{cap: samples.len}
	mut cycles := []f64{}
	mut instr := []f64{}
	mut ipc := []f64{}
	mut cache_refs := []f64{}
	mut cache_misses := []f64{}
	mut branch_misses := []f64{}
	mut sm_clk := []f64{}
	mut mem_clk := []f64{}
	mut temp_c := []f64{}
	mut power_w := []f64{}

	for s in samples {
		wall_ms << f64(s.wall_ns) / 1_000_000.0
		user_ms << f64(s.utime_us) / 1_000.0
		sys_ms << f64(s.stime_us) / 1_000.0
		max_rss << f64(s.max_rss_kib)
		minflt << f64(s.minflt)
		majflt << f64(s.majflt)
		if hw_avail {
			cycles << f64(s.cycles)
			instr << f64(s.instructions)
			ipc << if s.cycles > 0 { f64(s.instructions) / f64(s.cycles) } else { 0.0 }
			cache_refs << f64(s.cache_refs)
			cache_misses << f64(s.cache_misses)
			branch_misses << f64(s.branch_misses)
		}
		if s.gpu.gpu_available {
			if s.gpu.sm_clock_mhz > 0.0 {
				sm_clk << s.gpu.sm_clock_mhz
			}
			if s.gpu.mem_clock_mhz > 0.0 {
				mem_clk << s.gpu.mem_clock_mhz
			}
			if s.gpu.temp_c > 0.0 {
				temp_c << s.gpu.temp_c
			}
			if s.gpu.power_mw > 0.0 {
				power_w << s.gpu.power_mw / 1000.0
			}
		}
	}

	return BenchReport{
		command:               cmd
		sample_count:          samples.len
		warmup_count:          warmup_count
		failed_count:          failed_count
		hw_counters_available: hw_avail
		gpu_available:         gpu_avail
		metrics:               BenchMetrics{
			wall_ms:       compute_metric_summary(wall_ms)
			user_ms:       compute_metric_summary(user_ms)
			sys_ms:        compute_metric_summary(sys_ms)
			max_rss_kib:   compute_metric_summary(max_rss)
			minflt:        compute_metric_summary(minflt)
			majflt:        compute_metric_summary(majflt)
			cycles:        compute_metric_summary(cycles)
			instructions:  compute_metric_summary(instr)
			ipc:           compute_metric_summary(ipc)
			cache_refs:    compute_metric_summary(cache_refs)
			cache_misses:  compute_metric_summary(cache_misses)
			branch_misses: compute_metric_summary(branch_misses)
			sm_clock_mhz:  compute_metric_summary(sm_clk)
			mem_clock_mhz: compute_metric_summary(mem_clk)
			temp_c:        compute_metric_summary(temp_c)
			power_w:       compute_metric_summary(power_w)
		}
		wall_ms_samples:       wall_ms
	}
}

fn run_benchmark_samples(cmd []string, cfg BenchConfig) !([]ProcSample, int) {
	if cmd.len == 0 {
		return error('benchmark command cannot be empty')
	}
	for w in 0 .. cfg.warmup {
		s := probe_once_with_gpu(cmd, false)!
		if (s.exit_code != 0 || s.term_signal != 0) && !cfg.allow_failures {
			return error('warmup ${w + 1} failed (exit=${s.exit_code}, sig=${s.term_signal}): ${s.stderr_text.trim_space()}')
		}
	}
	mut samples := []ProcSample{cap: cfg.min_samples}
	mut failed_count := 0
	sw := time.new_stopwatch()
	for samples.len < cfg.max_samples {
		s := probe_once_with_gpu(cmd, cfg.gpu_drift_gate)!
		if s.exit_code != 0 || s.term_signal != 0 {
			failed_count++
			if !cfg.allow_failures {
				return error('sample ${samples.len + 1} failed (exit=${s.exit_code}, sig=${s.term_signal}): ${s.stderr_text.trim_space()}')
			}
		}
		samples << s
		if samples.len >= cfg.min_samples && sw.elapsed().milliseconds() >= cfg.duration_ms {
			break
		}
	}
	return samples, failed_count
}

fn run_benchmark(cmd []string, cfg BenchConfig) !BenchReport {
	samples, failed_count := run_benchmark_samples(cmd, cfg)!
	return build_report(cmd, samples, cfg.warmup, failed_count)
}

fn finalize_comparisons(commands [][]string, reports []BenchReport, paired_base []f64, paired_cands [][]f64, drift_rep GpuDriftReport, cfg BenchConfig) []CompareEntry {
	base_rep := reports[0]
	mut raw_pvals := []f64{cap: reports.len - 1}
	mut paired_list := []PairedLogResult{cap: reports.len - 1}
	for idx in 1 .. reports.len {
		p_res := compute_paired_log_stats(paired_base, paired_cands[idx - 1], drift_rep.timing_drift_pct, cfg.alpha)
		paired_list << p_res
		raw_pvals << p_res.p_value
	}
	adj_pvals := holm_bonferroni_adjust(raw_pvals)

	mut comps := []CompareEntry{cap: reports.len - 1}
	for idx in 1 .. reports.len {
		c_rep := reports[idx]
		d := compute_stat_diff(base_rep.metrics.wall_ms, c_rep.metrics.wall_ms, cfg.threshold_pct)
		mut pl := paired_list[idx - 1]
		adj_p := adj_pvals[idx - 1]
		ci_excl := (pl.ci_low_pct > 0.0 && pl.ci_high_pct > 0.0) || (pl.ci_low_pct < 0.0 && pl.ci_high_pct < 0.0)
		sig_adj := pl.pair_count >= 2 && ci_excl && adj_p < pl.alpha && math.abs(pl.mean_lr) > pl.eff_noise_log
		pl = PairedLogResult{
			...pl
			p_value_adj:     adj_p
			significant_adj: sig_adj
			is_improvement:  sig_adj && pl.mean_lr > 0.0
			is_regression:   sig_adj && pl.mean_lr < 0.0
		}
		ppw_delta, ppw_ok := compute_perf_per_watt_delta_pct(
			base_rep.metrics.wall_ms.mean,
			base_rep.metrics.power_w.mean,
			c_rep.metrics.wall_ms.mean,
			c_rep.metrics.power_w.mean
		)
		comps << CompareEntry{
			index:                   idx
			command:                 commands[idx]
			diff:                    d
			paired_log:              pl
			perf_per_watt_available: ppw_ok
			perf_per_watt_delta_pct: ppw_delta
		}
	}
	return comps
}

fn run_abba_compare(commands [][]string, cfg BenchConfig) !CompareReport {
	k := commands.len
	for v in 0 .. k {
		for w in 0 .. cfg.warmup {
			s := probe_once_with_gpu(commands[v], false)!
			if (s.exit_code != 0 || s.term_signal != 0) && !cfg.allow_failures {
				return error('warmup ${w + 1} for cmd[${v}] failed (exit=${s.exit_code}, sig=${s.term_signal}): ${s.stderr_text.trim_space()}')
			}
		}
	}

	mut per_var_samples := [][]ProcSample{len: k}
	mut per_var_slots := [][]SlotTelemetry{len: k}
	mut per_var_failed := []int{len: k}
	mut per_var_round_means := [][]f64{len: k}
	mut base_round_pairs := [][]f64{}

	min_rounds := if (cfg.min_samples + 1) / 2 > 2 { (cfg.min_samples + 1) / 2 } else { 2 }
	max_rounds := if (cfg.max_samples + 1) / 2 > min_rounds { (cfg.max_samples + 1) / 2 } else { min_rounds }
	sw := time.new_stopwatch()

	for r in 0 .. max_rounds {
		order := abba_round_order(k, r)
		mut r_slots := [][]f64{len: k}
		for v in order {
			s := probe_once_with_gpu(commands[v], cfg.gpu_drift_gate)!
			if s.exit_code != 0 || s.term_signal != 0 {
				per_var_failed[v]++
				if !cfg.allow_failures {
					return error('abba round ${r + 1} cmd[${v}] failed (exit=${s.exit_code}, sig=${s.term_signal}): ${s.stderr_text.trim_space()}')
				}
			}
			per_var_samples[v] << s
			per_var_slots[v] << s.gpu
			r_slots[v] << f64(s.wall_ns) / 1_000_000.0
		}
		for v in 0 .. k {
			if r_slots[v].len >= 2 {
				per_var_round_means[v] << 0.5 * (r_slots[v][0] + r_slots[v][1])
			} else if r_slots[v].len == 1 {
				per_var_round_means[v] << r_slots[v][0]
			}
		}
		if r_slots[0].len >= 2 {
			base_round_pairs << [r_slots[0][0], r_slots[0][1]]
		}
		if r + 1 >= min_rounds && sw.elapsed().milliseconds() >= cfg.duration_ms {
			break
		}
	}

	mut reports := []BenchReport{cap: k}
	for v in 0 .. k {
		reports << build_report(commands[v], per_var_samples[v], cfg.warmup, per_var_failed[v])
	}
	drift_rep := evaluate_gpu_drift_gate(cfg.gpu_profile, per_var_slots, base_round_pairs)
	mut cand_rounds := [][]f64{cap: k - 1}
	for v in 1 .. k {
		cand_rounds << per_var_round_means[v]
	}
	comps := finalize_comparisons(commands, reports, per_var_round_means[0], cand_rounds, drift_rep, cfg)
	return CompareReport{
		schedule:       'abba'
		threshold_pct:  cfg.threshold_pct
		alpha:          cfg.alpha
		gpu_drift_gate: cfg.gpu_drift_gate
		drift_report:   drift_rep
		reports:        reports
		comparisons:    comps
	}
}

fn load_summary_from_json_file(path string) !MetricSummary {
	raw := os.read_file(path)!
	if rep := json2.decode[BenchReport](raw) {
		if rep.wall_ms_samples.len > 0 {
			return compute_metric_summary(rep.wall_ms_samples)
		}
		if rep.metrics.wall_ms.count > 0 {
			return rep.metrics.wall_ms
		}
	}
	if series := json2.decode[SeriesInput](raw) {
		if series.samples.len > 0 {
			return compute_metric_summary(series.samples)
		}
	}
	return error('unable to parse metric samples from ${path}')
}

fn print_usage() {
	println('Usage: es-proc-bench [options] -- <cmd> [args...]')
	println('       es-proc-bench [options] --compare [--abba] -- <cmd1...> -- <cmd2...> [-- <cmd3...>]')
	println('       es-proc-bench [options] --stat-diff <baseline_json> <candidate_json>')
	println('       es-proc-bench --self-test')
	println('')
	println('Options:')
	println('  --min-samples N              Minimum samples per command (default: 3)')
	println('  --duration-ms M              Target sampling duration in ms (default: 3000)')
	println('  --max-samples K              Maximum samples cap (default: 1000)')
	println('  --warmup W                   Warmup runs before measurement (default: 1)')
	println('  --allow-failures             Continue sampling when command exits non-zero')
	println('  --threshold-pct P            Practical significance threshold % (default: 5.0)')
	println('  --alpha A                    Paired log-t significance alpha (default: 0.05)')
	println('  --abba                       Palindromic interleaved schedule with cyclic rotation')
	println('  --gpu-drift-gate             Enable NVML GPU clock/power/thermal/timing drift gates')
	println('  --gpu-profile discrete|unified  Drift gate profile (default: discrete)')
	println('  --fail-on-regression         Exit non-zero if regression is confirmed')
	println('  --json                       Emit machine-readable JSON output')
	println('  --compare                    Compare 2+ commands separated by --')
	println('  --stat-diff B C              Compare two JSON reports or {"samples":[...]} files')
	println('  --self-test                  Run built-in positive and sabotage self-tests')
	println('  -h, --help                   Show this help')
}

fn parse_cli_args(args []string) !BenchConfig {
	mut cfg := BenchConfig{}
	mut i := 0
	mut cur_cmd := []string{}
	mut seen_sep := false

	for i < args.len {
		a := args[i]
		if !seen_sep {
			match a {
				'-h', '--help' {
					print_usage()
					exit(0)
				}
				'--min-samples' {
					if i + 1 >= args.len {
						return error('--min-samples requires an integer')
					}
					cfg.min_samples = args[i + 1].int()
					if cfg.min_samples < 1 {
						return error('--min-samples must be >= 1')
					}
					i += 2
					continue
				}
				'--duration-ms' {
					if i + 1 >= args.len {
						return error('--duration-ms requires an integer')
					}
					cfg.duration_ms = args[i + 1].i64()
					if cfg.duration_ms < 0 {
						return error('--duration-ms must be >= 0')
					}
					i += 2
					continue
				}
				'--max-samples' {
					if i + 1 >= args.len {
						return error('--max-samples requires an integer')
					}
					cfg.max_samples = args[i + 1].int()
					if cfg.max_samples < 1 {
						return error('--max-samples must be >= 1')
					}
					i += 2
					continue
				}
				'--warmup' {
					if i + 1 >= args.len {
						return error('--warmup requires an integer')
					}
					cfg.warmup = args[i + 1].int()
					if cfg.warmup < 0 {
						return error('--warmup must be >= 0')
					}
					i += 2
					continue
				}
				'--threshold-pct' {
					if i + 1 >= args.len {
						return error('--threshold-pct requires a number')
					}
					cfg.threshold_pct = args[i + 1].f64()
					if cfg.threshold_pct < 0.0 {
						return error('--threshold-pct must be >= 0')
					}
					i += 2
					continue
				}
				'--alpha' {
					if i + 1 >= args.len {
						return error('--alpha requires a number in (0, 1)')
					}
					cfg.alpha = args[i + 1].f64()
					if cfg.alpha <= 0.0 || cfg.alpha >= 1.0 {
						return error('--alpha must be in (0, 1)')
					}
					i += 2
					continue
				}
				'--gpu-profile' {
					if i + 1 >= args.len {
						return error('--gpu-profile requires discrete or unified')
					}
					prof := args[i + 1]
					if prof != 'discrete' && prof != 'unified' {
						return error('invalid --gpu-profile `${prof}` (expected discrete or unified)')
					}
					cfg.gpu_profile = prof
					i += 2
					continue
				}
				'--abba' {
					cfg.abba_mode = true
					i++
					continue
				}
				'--gpu-drift-gate' {
					cfg.gpu_drift_gate = true
					i++
					continue
				}
				'--allow-failures' {
					cfg.allow_failures = true
					i++
					continue
				}
				'--fail-on-regression' {
					cfg.fail_on_regression = true
					i++
					continue
				}
				'--json' {
					cfg.json_output = true
					i++
					continue
				}
				'--compare' {
					cfg.compare_mode = true
					i++
					continue
				}
				'--stat-diff' {
					if i + 2 >= args.len {
						return error('--stat-diff requires <baseline_json> <candidate_json>')
					}
					cfg.stat_diff_mode = true
					cfg.baseline_path = args[i + 1]
					cfg.candidate_path = args[i + 2]
					i += 3
					continue
				}
				'--self-test' {
					cfg.self_test_mode = true
					i++
					continue
				}
				'--burn-work' {
					if i + 1 >= args.len {
						return error('--burn-work requires an iteration count')
					}
					cfg.burn_mode = true
					cfg.burn_iters = args[i + 1].u64()
					i += 2
					continue
				}
				'--' {
					seen_sep = true
					i++
					continue
				}
				else {
					if a.starts_with('-') {
						return error('unknown option: ${a}')
					}
					seen_sep = true
					cur_cmd << a
					i++
					continue
				}
			}
		} else {
			if cfg.compare_mode && a == '--' {
				if cur_cmd.len > 0 {
					cfg.commands << cur_cmd.clone()
					cur_cmd.clear()
				}
			} else {
				cur_cmd << a
			}
			i++
		}
	}
	if cur_cmd.len > 0 {
		cfg.commands << cur_cmd.clone()
	}
	if cfg.max_samples < cfg.min_samples {
		cfg.max_samples = cfg.min_samples
	}
	return cfg
}

fn print_human_report(r BenchReport) {
	w := r.metrics.wall_ms
	println('Command: ${r.command.join(" ")}')
	println('  samples=${r.sample_count} warmup=${r.warmup_count} failed=${r.failed_count} hw_counters=${r.hw_counters_available} gpu=${r.gpu_available}')
	println('  wall_ms: mean=${w.mean:.3f} std=${w.std_dev:.3f} min=${w.min:.3f} q1=${w.q1:.3f} median=${w.median:.3f} q3=${w.q3:.3f} p90=${w.p90:.3f} p99=${w.p99:.3f} max=${w.max:.3f} sum=${w.sum:.3f}')
	println('  iqr=${w.iqr:.3f} outliers=${w.outlier_count}/${w.count} (${w.outlier_pct:.1f}%) warning=${w.outlier_warning}')
	println('  rusage: user_ms=${r.metrics.user_ms.mean:.3f} sys_ms=${r.metrics.sys_ms.mean:.3f} max_rss_kib=${r.metrics.max_rss_kib.median:.0f} minflt=${r.metrics.minflt.median:.0f} majflt=${r.metrics.majflt.median:.0f}')
	if r.hw_counters_available {
		println('  hw: cycles=${r.metrics.cycles.median:.0f} instructions=${r.metrics.instructions.median:.0f} ipc=${r.metrics.ipc.median:.3f} cache_refs=${r.metrics.cache_refs.median:.0f} cache_misses=${r.metrics.cache_misses.median:.0f} branch_misses=${r.metrics.branch_misses.median:.0f}')
	}
	if r.gpu_available {
		println('  gpu: sm_clk=${r.metrics.sm_clock_mhz.median:.0f}MHz mem_clk=${r.metrics.mem_clock_mhz.median:.0f}MHz temp=${r.metrics.temp_c.max:.0f}C power=${r.metrics.power_w.mean:.1f}W')
	}
}

fn print_human_diff(label string, d StatDiffResult) {
	verdict := if d.is_regression {
		'REGRESSION'
	} else if d.is_improvement {
		'IMPROVEMENT'
	} else {
		'NO_SIGNIFICANT_CHANGE'
	}
	println('${label}: ${d.baseline_mean:.3f}ms -> ${d.candidate_mean:.3f}ms (${d.diff_pct:+.2f}%, 95% CI [${d.ci_low_pct:+.2f}%, ${d.ci_high_pct:+.2f}%], df=${d.df}, t=${d.t_crit:.4f}, threshold=+-${d.threshold_pct:.1f}%) verdict=${verdict}')
}

fn main() {
	cfg := parse_cli_args(os.args[1..]) or {
		eprintln('FATAL: ${err}')
		exit(2)
	}
	if cfg.gpu_drift_gate {
		C.es_gpu_telemetry_init(0)
	}
	defer {
		if cfg.gpu_drift_gate {
			C.es_gpu_telemetry_shutdown()
		}
	}

	if cfg.burn_mode {
		sink := C.es_perf_probe_burn(cfg.burn_iters)
		if sink == 0 {
			println('0')
		}
		exit(0)
	}

	if cfg.self_test_mode {
		run_self_test() or {
			eprintln('SELF-TEST FAIL: ${err}')
			exit(1)
		}
		exit(0)
	}

	if cfg.stat_diff_mode {
		base := load_summary_from_json_file(cfg.baseline_path) or {
			eprintln('FATAL: ${err}')
			exit(2)
		}
		cand := load_summary_from_json_file(cfg.candidate_path) or {
			eprintln('FATAL: ${err}')
			exit(2)
		}
		diff := compute_stat_diff(base, cand, cfg.threshold_pct)
		rep := StatDiffReport{
			baseline:  base
			candidate: cand
			diff:      diff
		}
		if cfg.json_output {
			println(json2.encode(rep))
		} else {
			println('baseline: n=${base.count} mean=${base.mean:.3f} std=${base.std_dev:.3f} median=${base.median:.3f} p90=${base.p90:.3f} p99=${base.p99:.3f} iqr=${base.iqr:.3f} outliers=${base.outlier_count}/${base.count} (${base.outlier_pct:.1f}%) warning=${base.outlier_warning}')
			println('candidate: n=${cand.count} mean=${cand.mean:.3f} std=${cand.std_dev:.3f} median=${cand.median:.3f} p90=${cand.p90:.3f} p99=${cand.p99:.3f} iqr=${cand.iqr:.3f} outliers=${cand.outlier_count}/${cand.count} (${cand.outlier_pct:.1f}%) warning=${cand.outlier_warning}')
			print_human_diff('stat_diff', diff)
		}
		if cfg.fail_on_regression && diff.is_regression {
			exit(1)
		}
		exit(0)
	}

	if cfg.compare_mode {
		if cfg.commands.len < 2 {
			eprintln('FATAL: --compare requires at least 2 commands separated by --')
			exit(2)
		}
		creport := if cfg.abba_mode {
			run_abba_compare(cfg.commands, cfg) or {
				eprintln('FATAL: ${err}')
				exit(1)
			}
		} else {
			mut reports := []BenchReport{cap: cfg.commands.len}
			mut var_slots := [][]SlotTelemetry{cap: cfg.commands.len}
			mut base_pairs := [][]f64{}
			for idx, cmd in cfg.commands {
				samples, failed_c := run_benchmark_samples(cmd, cfg) or {
					eprintln('FATAL: ${err}')
					exit(1)
				}
				reports << build_report(cmd, samples, cfg.warmup, failed_c)
				mut slots := []SlotTelemetry{cap: samples.len}
				for s in samples {
					slots << s.gpu
					if idx == 0 {
						base_pairs << [f64(s.wall_ns) / 1_000_000.0]
					}
				}
				var_slots << slots
			}
			drift_rep := evaluate_gpu_drift_gate(cfg.gpu_profile, var_slots, base_pairs)
			mut cand_series := [][]f64{cap: reports.len - 1}
			for idx in 1 .. reports.len {
				cand_series << reports[idx].wall_ms_samples
			}
			comps := finalize_comparisons(cfg.commands, reports, reports[0].wall_ms_samples, cand_series, drift_rep, cfg)
			CompareReport{
				schedule:       'sequential'
				threshold_pct:  cfg.threshold_pct
				alpha:          cfg.alpha
				gpu_drift_gate: cfg.gpu_drift_gate
				drift_report:   drift_rep
				reports:        reports
				comparisons:    comps
			}
		}

		if cfg.json_output {
			println(json2.encode(creport))
		} else {
			for r in creport.reports {
				print_human_report(r)
			}
			for c in creport.comparisons {
				print_human_diff('cmd[${c.index}] vs cmd[0]', c.diff)
				println('  paired_log: speedup=${c.paired_log.speedup_pct:+.2f}% ci=[${c.paired_log.ci_low_pct:+.2f}%, ${c.paired_log.ci_high_pct:+.2f}%] p=${c.paired_log.p_value:.4g} p_holm=${c.paired_log.p_value_adj:.4g} sig_holm=${c.paired_log.significant_adj}')
				if c.perf_per_watt_available {
					println('  perf_per_watt_delta_pct=${c.perf_per_watt_delta_pct:+.2f}%')
				}
			}
			if cfg.gpu_drift_gate {
				println('gpu_drift_gate: profile=${creport.drift_report.profile} gpu_available=${creport.drift_report.gpu_available} passed=${creport.drift_report.passed} clk_drift=${creport.drift_report.max_clock_drift_pct:.2f}% pwr_drift=${creport.drift_report.max_power_drift_pct:.2f}% temp_drift=${creport.drift_report.max_temp_drift_c:.1f}C timing_drift=${creport.drift_report.timing_drift_pct:.2f}%')
				for v in creport.drift_report.violations {
					eprintln('FAIL [gpu-drift-gate]: ${v}')
				}
			}
		}

		if cfg.gpu_drift_gate && !creport.drift_report.passed {
			exit(1)
		}
		if cfg.fail_on_regression {
			for c in creport.comparisons {
				if c.diff.is_regression || c.paired_log.is_regression {
					exit(1)
				}
			}
		}
		exit(0)
	}

	if cfg.commands.len == 0 {
		print_usage()
		exit(2)
	}

	samples, failed_c := run_benchmark_samples(cfg.commands[0], cfg) or {
		eprintln('FATAL: ${err}')
		exit(1)
	}
	rep := build_report(cfg.commands[0], samples, cfg.warmup, failed_c)
	if cfg.json_output {
		println(json2.encode(rep))
	} else {
		print_human_report(rep)
	}
	if cfg.gpu_drift_gate {
		mut slots := []SlotTelemetry{cap: samples.len}
		mut pairs := [][]f64{cap: samples.len}
		for s in samples {
			slots << s.gpu
			pairs << [f64(s.wall_ns) / 1_000_000.0]
		}
		dr := evaluate_gpu_drift_gate(cfg.gpu_profile, [slots], pairs)
		if !dr.passed {
			for v in dr.violations {
				eprintln('FAIL [gpu-drift-gate]: ${v}')
			}
			exit(1)
		}
	}
}
