module main

import json2
import math
import os
import time

#flag -I @DIR
#flag @DIR/perf_probe.c
#flag @DIR/gpu_telemetry.c
#flag @DIR/fdr_trace.c
#flag -ldl
#flag -lpthread
#include "perf_probe.h"
#include "gpu_telemetry.h"
#include "fdr_trace.h"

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
	perf_ioctl_ok         int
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

struct C.es_fdr_ring_t {}

struct C.es_fdr_ring_stats_t {
	capacity_bytes u64
	extents_bytes  u64
	write_pos      u64
	fn_count       u64
	meta_count     u64
	undone_count   u64
	wrap_count     u64
}

fn C.es_perf_probe_run(argv &&char, out &C.es_proc_sample_t) int
fn C.es_perf_probe_spawn_pgroup(argv &&char, out_pid &int) int
fn C.es_perf_probe_poll_child(pid int, out_done &int, out_exit_code &int, out_term_sig &int, out_max_rss_kib &i64) int
fn C.es_perf_probe_kill_pgroup(pid int, grace_ms int) int
fn C.es_perf_probe_burn(iters u64) u64
fn C.es_fdr_ring_create(capacity_bytes u64) &C.es_fdr_ring_t
fn C.es_fdr_ring_destroy(ring &C.es_fdr_ring_t)
fn C.es_fdr_record_enter(ring &C.es_fdr_ring_t, func_id u32, tsc u64) int
fn C.es_fdr_record_exit(ring &C.es_fdr_ring_t, func_id u32, tsc u64, undo_threshold_ticks u64) int
fn C.es_fdr_record_meta(ring &C.es_fdr_ring_t, meta_kind u8, tid u32, value u64) int
fn C.es_fdr_get_stats(ring &C.es_fdr_ring_t, out &C.es_fdr_ring_stats_t) int
fn C.es_fdr_read_bytes(ring &C.es_fdr_ring_t, offset u64, out_buf &u8, len u64) int
fn C.es_fdr_fn_record_size() int
fn C.es_fdr_meta_record_size() int
fn C.es_gpu_telemetry_init(device_index int) int
fn C.es_gpu_telemetry_sample(out &C.es_gpu_snapshot_t) int
fn C.es_gpu_telemetry_ticker_start(interval_ms int) int
fn C.es_gpu_telemetry_ticker_stop(out &C.es_gpu_snapshot_t) int
fn C.es_gpu_telemetry_shutdown()

struct BenchConfig {
mut:
	min_samples        int    = 3
	duration_ms        i64    = 3000
	max_samples        int    = 10000
	warmup             int    = 1
	adaptive_mode      bool
	mde_pct            f64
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
	sweep_profile_path string
	chrome_trace_path  string
	tree_profile_mode  bool
	sample_interval_ms i64 = 200
	mem_guard_min_kib  i64
	mem_guard_min_pct  f64
	cold_resume_mode   bool
	max_cold_kib       i64
	max_growth_kib     i64
	append_tsv_path    string
	verify_tsv_path    string
	median_2d_path     string
	attrib_filter_path string
	bind_floor_ms      f64
	interval_gate_mode bool
	interval_args      []f64
	tsv_kvs            []string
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
	mut gt := C.es_gpu_snapshot_t{}
	mut ok0 := false
	mut ok1 := false
	mut okt := false
	mut ticker_started := false
	if sample_gpu {
		ok0 = C.es_gpu_telemetry_sample(&g0) != 0
		ticker_started = C.es_gpu_telemetry_ticker_start(50) != 0
	}

	mut c_argv := []&char{cap: cmd.len + 1}
	for arg in cmd {
		c_argv << &char(arg.str)
	}
	c_argv << &char(unsafe { nil })
	mut raw := C.es_proc_sample_t{}
	rc := C.es_perf_probe_run(c_argv.data, &raw)

	if sample_gpu {
		if ticker_started {
			okt = C.es_gpu_telemetry_ticker_stop(&gt) != 0
		}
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
	if okt {
		mut max_tmp := gt.temp_c
		if ok0 && g0.temp_c > max_tmp {
			max_tmp = g0.temp_c
		}
		if ok1 && g1.temp_c > max_tmp {
			max_tmp = g1.temp_c
		}
		slot_gpu = SlotTelemetry{
			wall_ms:          wall_ms
			gpu_available:    true
			sm_clock_mhz:     f64(gt.sm_clock_mhz)
			mem_clock_mhz:    f64(gt.mem_clock_mhz)
			temp_c:           f64(max_tmp)
			power_mw:         f64(gt.power_mw)
			throttle_reasons: gt.throttle_reasons | g0.throttle_reasons | g1.throttle_reasons
		}
	} else if ok0 && ok1 {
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
	mut target_reps := cfg.max_samples
	mut wall_vals := []f64{cap: cfg.min_samples}
	sw := time.new_stopwatch()
	eff_min := if cfg.adaptive_mode && cfg.min_samples < 3 { 3 } else { cfg.min_samples }
	eff_max := if cfg.max_samples > 10000 { 10000 } else { cfg.max_samples }
	for samples.len < eff_max {
		s := probe_once_with_gpu(cmd, cfg.gpu_drift_gate)!
		if s.exit_code != 0 || s.term_signal != 0 {
			failed_count++
			if !cfg.allow_failures {
				return error('sample ${samples.len + 1} failed (exit=${s.exit_code}, sig=${s.term_signal}): ${s.stderr_text.trim_space()}')
			}
		}
		samples << s
		wall_vals << f64(s.wall_ns) / 1_000_000.0
		if cfg.adaptive_mode && cfg.mde_pct > 0.0 && samples.len >= eff_min {
			ws := compute_metric_summary(wall_vals)
			if ws.mean > 0.0 {
				sigma_pct := (ws.std_dev / ws.mean) * 100.0
				req := required_reps_for_mde(sigma_pct, cfg.mde_pct, cfg.alpha, 0.80)
				if req >= eff_min {
					target_reps = if req < eff_max { req } else { eff_max }
				}
			}
			if samples.len >= target_reps {
				break
			}
		}
		if samples.len >= eff_min && sw.elapsed().milliseconds() >= cfg.duration_ms && (!cfg.adaptive_mode || cfg.mde_pct <= 0.0) {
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
	println('  --max-samples K              Maximum samples cap (default: 10000)')
	println('  --adaptive                   Enable adaptive sampling (>=3 min, <=10000 max)')
	println('  --mde-pct P                  Target minimum detectable effect % for --adaptive')
	println('  --sweep-profile <spans.json> Compute sweep-line weighted critical path & recheck waste')
	println('  --chrome-trace <out.json>    Export metadata-only Chrome Trace JSON from --sweep-profile')
	println('  --tree-profile               Sample Linux /proc process tree (CPU%, RSS, swap/pageout deltas)')
	println('  --sample-interval-ms MS      Tree sampling interval in ms (default: 200)')
	println('  --mem-guard-min-kib K        Kill process group if MemAvailable drops below K KiB')
	println('  --mem-guard-min-pct P        Kill process group if MemAvailable drops below P%')
	println('  --cold-resume-rss            Measure cold-resume RSS separately from live growth')
	println('  --max-cold-kib K             Cold-resume RSS delta limit in KiB')
	println('  --max-growth-kib G           Live-growth RSS delta limit in KiB')
	println('  --append-tsv <path>          Append forward-compatible TSV eval row (with --tsv-kv k=v)')
	println('  --verify-tsv <path>          Parse and validate forward-compatible TSV eval log')
	println('  --median-run-2d <runs.json>  Select 2D Euclidean median run from JSON points')
	println('  --bind-floor-ms F            Subtract fixed no-op bind floor to compute net_p95')
	println('  --attrib-filter <file.json>  Filter samples to num_engine_calls == 1')
	println('  --interval-gate b0 b1 c0 c1 n m  Non-overlapping interval regression gate')
	println('  --tsv-kv k=v                 Key/value column pair for --append-tsv (repeatable)')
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
				'--adaptive' {
					cfg.adaptive_mode = true
					i++
					continue
				}
				'--mde-pct' {
					if i + 1 >= args.len {
						return error('--mde-pct requires a positive number')
					}
					cfg.mde_pct = args[i + 1].f64()
					if cfg.mde_pct <= 0.0 || math.is_nan(cfg.mde_pct) || math.is_inf(cfg.mde_pct, 0) {
						return error('--mde-pct must be finite and > 0')
					}
					i += 2
					continue
				}
				'--sweep-profile' {
					if i + 1 >= args.len {
						return error('--sweep-profile requires a JSON path')
					}
					cfg.sweep_profile_path = args[i + 1]
					i += 2
					continue
				}
				'--chrome-trace' {
					if i + 1 >= args.len {
						return error('--chrome-trace requires an output JSON path')
					}
					cfg.chrome_trace_path = args[i + 1]
					i += 2
					continue
				}
				'--tree-profile' {
					cfg.tree_profile_mode = true
					i++
					continue
				}
				'--sample-interval-ms' {
					if i + 1 >= args.len {
						return error('--sample-interval-ms requires an integer >= 20')
					}
					cfg.sample_interval_ms = args[i + 1].i64()
					if cfg.sample_interval_ms < 20 {
						return error('--sample-interval-ms must be >= 20')
					}
					i += 2
					continue
				}
				'--mem-guard-min-kib' {
					if i + 1 >= args.len {
						return error('--mem-guard-min-kib requires an integer >= 1')
					}
					cfg.mem_guard_min_kib = args[i + 1].i64()
					if cfg.mem_guard_min_kib < 1 {
						return error('--mem-guard-min-kib must be >= 1')
					}
					i += 2
					continue
				}
				'--mem-guard-min-pct' {
					if i + 1 >= args.len {
						return error('--mem-guard-min-pct requires a number in (0, 100)')
					}
					cfg.mem_guard_min_pct = args[i + 1].f64()
					if cfg.mem_guard_min_pct <= 0.0 || cfg.mem_guard_min_pct >= 100.0 {
						return error('--mem-guard-min-pct must be in (0, 100)')
					}
					i += 2
					continue
				}
				'--cold-resume-rss' {
					cfg.cold_resume_mode = true
					i++
					continue
				}
				'--max-cold-kib' {
					if i + 1 >= args.len {
						return error('--max-cold-kib requires an integer > 0')
					}
					cfg.max_cold_kib = args[i + 1].i64()
					if cfg.max_cold_kib <= 0 {
						return error('--max-cold-kib must be > 0')
					}
					i += 2
					continue
				}
				'--max-growth-kib' {
					if i + 1 >= args.len {
						return error('--max-growth-kib requires an integer > 0')
					}
					cfg.max_growth_kib = args[i + 1].i64()
					if cfg.max_growth_kib <= 0 {
						return error('--max-growth-kib must be > 0')
					}
					i += 2
					continue
				}
				'--append-tsv' {
					if i + 1 >= args.len {
						return error('--append-tsv requires a file path')
					}
					cfg.append_tsv_path = args[i + 1]
					i += 2
					continue
				}
				'--verify-tsv' {
					if i + 1 >= args.len {
						return error('--verify-tsv requires a file path')
					}
					cfg.verify_tsv_path = args[i + 1]
					i += 2
					continue
				}
				'--median-run-2d' {
					if i + 1 >= args.len {
						return error('--median-run-2d requires a JSON path')
					}
					cfg.median_2d_path = args[i + 1]
					i += 2
					continue
				}
				'--bind-floor-ms' {
					if i + 1 >= args.len {
						return error('--bind-floor-ms requires a number >= 0')
					}
					cfg.bind_floor_ms = args[i + 1].f64()
					if cfg.bind_floor_ms < 0.0 || math.is_nan(cfg.bind_floor_ms) || math.is_inf(cfg.bind_floor_ms, 0) {
						return error('--bind-floor-ms must be finite and >= 0')
					}
					i += 2
					continue
				}
				'--attrib-filter' {
					if i + 1 >= args.len {
						return error('--attrib-filter requires a JSON path')
					}
					cfg.attrib_filter_path = args[i + 1]
					i += 2
					continue
				}
				'--interval-gate' {
					if i + 6 >= args.len {
						return error('--interval-gate requires 6 numbers: base_lo base_hi cand_lo cand_hi noise_floor min_rel_pct')
					}
					cfg.interval_gate_mode = true
					for k in 1 .. 7 {
						cfg.interval_args << args[i + k].f64()
					}
					i += 7
					continue
				}
				'--tsv-kv' {
					if i + 1 >= args.len {
						return error('--tsv-kv requires k=v')
					}
					cfg.tsv_kvs << args[i + 1]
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

	if cfg.verify_tsv_path != '' {
		raw := os.read_file(cfg.verify_tsv_path) or {
			eprintln('FATAL: ${err}')
			exit(2)
		}
		hdr, rows := parse_eval_tsv_rows(raw) or {
			eprintln('FATAL: ${err}')
			exit(1)
		}
		println('verify_tsv: cols=${hdr.len} rows=${rows.len}')
		exit(0)
	}

	if cfg.median_2d_path != '' {
		raw := os.read_file(cfg.median_2d_path) or {
			eprintln('FATAL: ${err}')
			exit(2)
		}
		pts := json2.decode[[]RunPoint2D](raw) or {
			eprintln('FATAL: failed to decode RunPoint2D array: ${err}')
			exit(2)
		}
		idx, pt := select_median_run_2d(pts) or {
			eprintln('FATAL: ${err}')
			exit(1)
		}
		if cfg.json_output {
			println(json2.encode(pt))
		} else {
			println('median_run_2d: index=${idx} x=${pt.x:.3f} y=${pt.y:.3f}')
		}
		exit(0)
	}

	if cfg.attrib_filter_path != '' {
		raw := os.read_file(cfg.attrib_filter_path) or {
			eprintln('FATAL: ${err}')
			exit(2)
		}
		samples := json2.decode[[]AttribSample](raw) or {
			eprintln('FATAL: failed to decode AttribSample array: ${err}')
			exit(2)
		}
		kept, dropped := filter_single_engine_call(samples)
		if cfg.json_output {
			println(json2.encode(kept))
		} else {
			println('attrib_filter: kept=${kept.len} dropped=${dropped}')
		}
		exit(0)
	}

	if cfg.interval_gate_mode {
		ia := cfg.interval_args
		ir := evaluate_interval_regression_gate(ia[0], ia[1], ia[2], ia[3], ia[4], ia[5]) or {
			eprintln('FATAL: ${err}')
			exit(2)
		}
		if cfg.json_output {
			println(json2.encode(ir))
		} else {
			println('interval_gate: non_overlapping=${ir.non_overlapping} regression=${ir.is_regression} improvement=${ir.is_improvement} rel_delta_pct=${ir.rel_delta_pct:+.2f}% reason=${ir.reason}')
		}
		if cfg.fail_on_regression && ir.is_regression {
			exit(1)
		}
		exit(0)
	}

	if cfg.append_tsv_path != '' {
		mut cols := []string{}
		mut vals := map[string]string{}
		for kv in cfg.tsv_kvs {
			eq := kv.index('=') or {
				eprintln('FATAL: invalid --tsv-kv `${kv}` (expected k=v)')
				exit(2)
			}
			k := kv[..eq]
			v := kv[eq + 1..]
			if k.len == 0 {
				eprintln('FATAL: empty key in --tsv-kv `${kv}`')
				exit(2)
			}
			cols << k
			vals[k] = v
		}
		append_eval_tsv_row(cfg.append_tsv_path, cols, vals) or {
			eprintln('FATAL: ${err}')
			exit(1)
		}
		exit(0)
	}

	if cfg.sweep_profile_path != '' {
		raw := os.read_file(cfg.sweep_profile_path) or {
			eprintln('FATAL: ${err}')
			exit(2)
		}
		spans := json2.decode[[]TraceSpan](raw) or {
			eprintln('FATAL: failed to decode TraceSpan array: ${err}')
			exit(2)
		}
		res := compute_sweep_profile(spans) or {
			eprintln('FATAL: ${err}')
			exit(1)
		}
		if cfg.chrome_trace_path != '' {
			os.write_file(cfg.chrome_trace_path, export_chrome_trace_json(spans)) or {
				eprintln('FATAL: failed to write chrome trace: ${err}')
				exit(1)
			}
		}
		if cfg.json_output {
			println(json2.encode(res))
		} else {
			println('sweep_profile: total_wall_ms=${res.total_wall_ms:.3f} busy_wall_ms=${res.busy_wall_ms:.3f} weighted_total_ms=${res.weighted_total_ms:.3f} max_conc=${res.max_concurrency} recheck_count=${res.recheck_count} recheck_waste_ms=${res.recheck_waste_ms:.3f}')
		}
		exit(0)
	}

	if cfg.tree_profile_mode {
		if cfg.commands.len == 0 {
			eprintln('FATAL: --tree-profile requires -- <cmd> [args...]')
			exit(2)
		}
		guard := MemGuardConfig{
			min_avail_kib: cfg.mem_guard_min_kib
			min_avail_pct: cfg.mem_guard_min_pct
		}
		rep := run_proc_tree_profile(cfg.commands[0], cfg.sample_interval_ms, cfg.duration_ms, guard) or {
			eprintln('FATAL: ${err}')
			exit(1)
		}
		if cfg.json_output {
			println(json2.encode(rep))
		} else {
			println('tree_profile: elapsed_ms=${rep.elapsed_ms} samples=${rep.samples.len} peak_rss_kib=${rep.peak_rss_kib} peak_procs=${rep.peak_proc_count} pswpout_delta=${rep.total_pswpout_delta} pgpgout_delta=${rep.total_pgpgout_delta} mem_guard_triggered=${rep.mem_guard_triggered}')
		}
		if rep.mem_guard_triggered || rep.exit_code != 0 || rep.term_signal != 0 {
			if rep.mem_guard_reason.len > 0 {
				eprintln('FAIL [mem-guard]: ${rep.mem_guard_reason}')
			}
			exit(1)
		}
		exit(0)
	}

	if cfg.cold_resume_mode {
		if cfg.commands.len == 0 {
			eprintln('FATAL: --cold-resume-rss requires -- <cmd> [args...]')
			exit(2)
		}
		max_cold := if cfg.max_cold_kib > 0 { cfg.max_cold_kib } else { 262144 }
		max_growth := if cfg.max_growth_kib > 0 { cfg.max_growth_kib } else { 131072 }
		s0 := probe_once_with_gpu(cfg.commands[0], false) or {
			eprintln('FATAL: ${err}')
			exit(1)
		}
		s1 := probe_once_with_gpu(cfg.commands[0], false) or {
			eprintln('FATAL: ${err}')
			exit(1)
		}
		base_eval := evaluate_cold_resume_rss(0, s0.max_rss_kib, s1.max_rss_kib, max_cold, max_growth) or {
			eprintln('FATAL: ${err}')
			exit(1)
		}
		if cfg.json_output {
			println(json2.encode(base_eval))
		} else {
			println('cold_resume_rss: cold_kib=${base_eval.cold_resume_rss_kib} growth_kib=${base_eval.live_growth_rss_kib} ok=${base_eval.ok}')
		}
		exit(if base_eval.ok { 0 } else { 1 })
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

		if cfg.gpu_drift_gate {
			if !creport.drift_report.gpu_available {
				eprintln('FAIL [gpu-drift-gate]: NVML telemetry unavailable while --gpu-drift-gate is required')
				exit(1)
			}
			if !creport.drift_report.passed {
				exit(1)
			}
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
	if cfg.bind_floor_ms > 0.0 {
		adj := subtract_bind_floor(rep.wall_ms_samples, cfg.bind_floor_ms) or {
			eprintln('FATAL: ${err}')
			exit(1)
		}
		println('bind_floor: raw_p95=${adj.raw_p95:.3f}ms floor_p95=${adj.floor_p95:.3f}ms net_p95=${adj.net_p95:.3f}ms below_floor=${adj.floor_exceeded_count}/${adj.sample_count}')
	}
	if cfg.gpu_drift_gate {
		mut slots := []SlotTelemetry{cap: samples.len}
		mut pairs := [][]f64{cap: samples.len}
		for s in samples {
			slots << s.gpu
			pairs << [f64(s.wall_ns) / 1_000_000.0]
		}
		dr := evaluate_gpu_drift_gate(cfg.gpu_profile, [slots], pairs)
		if !dr.gpu_available {
			eprintln('FAIL [gpu-drift-gate]: NVML telemetry unavailable while --gpu-drift-gate is required')
			exit(1)
		}
		if !dr.passed {
			for v in dr.violations {
				eprintln('FAIL [gpu-drift-gate]: ${v}')
			}
			exit(1)
		}
	}
}
