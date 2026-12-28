// Regression and memory-guard primitives for tools/proc_bench: 2D Euclidean
// median-run selection, no-op bind floor subtraction (net_p95), MemGuard
// /proc/meminfo enforcement, non-overlapping interval regression gate,
// single-engine-call attribution filter, cold-resume RSS baseline, and
// forward-compatible append-only TSV eval logging.
module main

import math
import os
import strings

#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>

fn C.rename(old_path &char, new_path &char) int
fn C.fsync(fd int) int
fn C.open(pathname &char, flags int) int
fn C.close(fd int) int

fn fsync_parent_dir(file_path string) ! {
	dir_path := if os.dir(file_path).len > 0 { os.dir(file_path) } else { '.' }
	dfd := C.open(dir_path.str, C.O_RDONLY | C.O_DIRECTORY)
	if dfd < 0 {
		return error('failed to open parent dir ${dir_path} for fsync')
	}
	sync_rc := C.fsync(dfd)
	close_rc := C.close(dfd)
	if sync_rc != 0 {
		return error('parent dir fsync failed for ${dir_path} (rc=${sync_rc})')
	}
	if close_rc != 0 {
		return error('parent dir close failed for ${dir_path} (rc=${close_rc})')
	}
}

struct RunPoint2D {
	index int
	x     f64
	y     f64
	valid bool
}

fn select_median_run_2d(runs []RunPoint2D) !(int, RunPoint2D) {
	mut valid_pts := []RunPoint2D{}
	mut xs := []f64{}
	mut ys := []f64{}
	for r in runs {
		if !r.valid || math.is_nan(r.x) || math.is_nan(r.y) || math.is_inf(r.x, 0) || math.is_inf(r.y, 0) {
			continue
		}
		valid_pts << r
		xs << r.x
		ys << r.y
	}
	if valid_pts.len == 0 {
		return error('no valid 2D run points available')
	}
	sx_sum := compute_metric_summary(xs)
	sy_sum := compute_metric_summary(ys)
	mx := sx_sum.median
	my := sy_sum.median
	scale_x := if sx_sum.iqr > 0.0 { sx_sum.iqr } else if sx_sum.std_dev > 0.0 { sx_sum.std_dev } else { 1.0 }
	scale_y := if sy_sum.iqr > 0.0 { sy_sum.iqr } else if sy_sum.std_dev > 0.0 { sy_sum.std_dev } else { 1.0 }

	mut best := valid_pts[0]
	mut best_d := math.hypot((best.x - mx) / scale_x, (best.y - my) / scale_y)
	for i in 1 .. valid_pts.len {
		p := valid_pts[i]
		d := math.hypot((p.x - mx) / scale_x, (p.y - my) / scale_y)
		if d < best_d || (d == best_d && p.index < best.index) {
			best = p
			best_d = d
		}
	}
	return best.index, best
}

struct FloorAdjustedSummary {
	raw_p95              f64
	floor_p95            f64
	net_p95              f64
	raw_median           f64
	net_median           f64
	floor_exceeded_count int
	sample_count         int
}

fn subtract_bind_floor(raw_samples []f64, floor_p95_ms f64) !FloorAdjustedSummary {
	if raw_samples.len == 0 {
		return error('cannot subtract floor from empty sample slice')
	}
	if floor_p95_ms < 0.0 || math.is_nan(floor_p95_ms) || math.is_inf(floor_p95_ms, 0) {
		return error('invalid bind floor_p95_ms: ${floor_p95_ms}')
	}
	mut raw_sorted := raw_samples.clone()
	raw_sorted.sort()
	mut net_sorted := []f64{cap: raw_samples.len}
	mut below_cnt := 0
	for v in raw_samples {
		if math.is_nan(v) || math.is_inf(v, 0) {
			return error('non-finite raw sample in subtract_bind_floor')
		}
		if v <= floor_p95_ms {
			below_cnt++
			net_sorted << 0.0
		} else {
			net_sorted << v - floor_p95_ms
		}
	}
	net_sorted.sort()
	return FloorAdjustedSummary{
		raw_p95:              quantile_sorted(raw_sorted, 0.95)
		floor_p95:            floor_p95_ms
		net_p95:              quantile_sorted(net_sorted, 0.95)
		raw_median:           quantile_sorted(raw_sorted, 0.50)
		net_median:           quantile_sorted(net_sorted, 0.50)
		floor_exceeded_count: below_cnt
		sample_count:         raw_samples.len
	}
}

struct MemGuardConfig {
	min_avail_kib i64
	min_avail_pct f64
}

fn check_mem_guard(avail_kib i64, total_kib i64, cfg MemGuardConfig) (bool, string) {
	if cfg.min_avail_kib <= 0 && cfg.min_avail_pct <= 0.0 {
		return true, ''
	}
	if avail_kib < 0 || total_kib <= 0 {
		return false, 'invalid meminfo readings (avail=${avail_kib}, total=${total_kib})'
	}
	if cfg.min_avail_kib > 0 && avail_kib < cfg.min_avail_kib {
		return false, 'MemAvailable ${avail_kib} KiB < min_avail_kib ${cfg.min_avail_kib} KiB'
	}
	if cfg.min_avail_pct > 0.0 {
		pct := (f64(avail_kib) * 100.0) / f64(total_kib)
		if pct < cfg.min_avail_pct {
			return false, 'MemAvailable ${pct:.2f}% < min_avail_pct ${cfg.min_avail_pct:.2f}%'
		}
	}
	return true, ''
}

struct IntervalGateResult {
	non_overlapping bool
	is_regression   bool
	is_improvement  bool
	rel_delta_pct   f64
	gap_abs         f64
	reason          string
}

fn evaluate_interval_regression_gate(base_lo f64, base_hi f64, cand_lo f64, cand_hi f64, noise_floor_abs f64, min_rel_pct f64) !IntervalGateResult {
	for v in [base_lo, base_hi, cand_lo, cand_hi, noise_floor_abs, min_rel_pct] {
		if math.is_nan(v) || math.is_inf(v, 0) {
			return error('non-finite bound in interval regression gate')
		}
	}
	if base_hi < base_lo || cand_hi < cand_lo || noise_floor_abs < 0.0 || min_rel_pct < 0.0 {
		return error('invalid inverted or negative interval/noise parameter')
	}
	base_mid := 0.5 * (base_lo + base_hi)
	cand_mid := 0.5 * (cand_lo + cand_hi)
	rel_pct := if base_mid > 0.0 { ((cand_mid - base_mid) / base_mid) * 100.0 } else { 0.0 }
	if cand_lo > base_hi + noise_floor_abs {
		is_reg := rel_pct >= min_rel_pct
		return IntervalGateResult{
			non_overlapping: true
			is_regression:   is_reg
			rel_delta_pct:   rel_pct
			gap_abs:         cand_lo - base_hi
			reason:          if is_reg { 'non-overlapping regression above noise floor' } else { 'non-overlapping shift below min_rel_pct' }
		}
	}
	if cand_hi < base_lo - noise_floor_abs {
		is_imp := (-rel_pct) >= min_rel_pct
		return IntervalGateResult{
			non_overlapping: true
			is_improvement:  is_imp
			rel_delta_pct:   rel_pct
			gap_abs:         base_lo - cand_hi
			reason:          if is_imp { 'non-overlapping improvement below noise floor' } else { 'non-overlapping shift below min_rel_pct' }
		}
	}
	return IntervalGateResult{
		non_overlapping: false
		rel_delta_pct:   rel_pct
		gap_abs:         0.0
		reason:          'intervals overlap within noise floor'
	}
}

struct AttribSample {
	name             string
	wall_ms          f64
	num_engine_calls int
}

fn filter_single_engine_call(samples []AttribSample) ([]AttribSample, int) {
	mut kept := []AttribSample{}
	mut dropped := 0
	for s in samples {
		if s.num_engine_calls == 1 {
			kept << s
		} else {
			dropped++
		}
	}
	return kept, dropped
}

struct ColdResumeBaseline {
	startup_rss_kib        i64
	post_resume_rss_kib    i64
	post_work_rss_kib      i64
	cold_resume_rss_kib    i64
	live_growth_rss_kib    i64
	max_allowed_cold_kib   i64
	max_allowed_growth_kib i64
	cold_ok                bool
	growth_ok              bool
	ok                     bool
}

fn evaluate_cold_resume_rss(startup_rss_kib i64, post_resume_rss_kib i64, post_work_rss_kib i64, max_cold_kib i64, max_growth_kib i64) !ColdResumeBaseline {
	if startup_rss_kib < 0 || post_resume_rss_kib < 0 || post_work_rss_kib < 0 {
		return error('negative RSS value in cold-resume baseline')
	}
	if max_cold_kib <= 0 || max_growth_kib <= 0 {
		return error('max_cold_kib and max_growth_kib must be > 0')
	}
	cold_delta := post_resume_rss_kib - startup_rss_kib
	growth_delta := post_work_rss_kib - post_resume_rss_kib
	cold_ok := cold_delta <= max_cold_kib
	growth_ok := growth_delta <= max_growth_kib
	return ColdResumeBaseline{
		startup_rss_kib:        startup_rss_kib
		post_resume_rss_kib:    post_resume_rss_kib
		post_work_rss_kib:      post_work_rss_kib
		cold_resume_rss_kib:    cold_delta
		live_growth_rss_kib:    growth_delta
		max_allowed_cold_kib:   max_cold_kib
		max_allowed_growth_kib: max_growth_kib
		cold_ok:                cold_ok
		growth_ok:              growth_ok
		ok:                     cold_ok && growth_ok
	}
}

fn sanitize_tsv_token(tok string) ! {
	if tok.contains('\t') || tok.contains('\n') || tok.contains('\r') {
		return error('TSV column/value contains forbidden tab or newline')
	}
}

fn parse_eval_tsv_rows(raw string) !([]string, []map[string]string) {
	lines := raw.split_into_lines().filter(it.len > 0)
	if lines.len == 0 {
		return []string{}, []map[string]string{}
	}
	header := lines[0].split('\t')
	mut rows := []map[string]string{cap: lines.len - 1}
	for i in 1 .. lines.len {
		fields := lines[i].split('\t')
		mut row := map[string]string{}
		for ci, col in header {
			row[col] = if ci < fields.len { fields[ci] } else { '' }
		}
		rows << row
	}
	return header, rows
}

fn append_eval_tsv_row(path string, cols []string, vals map[string]string) ! {
	if cols.len == 0 {
		return error('TSV columns cannot be empty')
	}
	for c in cols {
		sanitize_tsv_token(c)!
	}
	for _, v in vals {
		sanitize_tsv_token(v)!
	}
	mut merged_cols := []string{}
	mut existing_rows := []string{}
	mut header_expanded := false
	mut file_existed := os.is_file(path)
	if file_existed {
		raw := os.read_file(path)!
		lines := raw.split_into_lines().filter(it.len > 0)
		if lines.len > 0 {
			merged_cols = lines[0].split('\t')
			for i in 1 .. lines.len {
				existing_rows << lines[i]
			}
			for c in cols {
				if c !in merged_cols {
					merged_cols << c
					header_expanded = true
				}
			}
		} else {
			file_existed = false
		}
	}
	if !file_existed {
		merged_cols = cols.clone()
		header_expanded = true
	}
	mut row_cells := []string{cap: merged_cols.len}
	for c in merged_cols {
		row_cells << vals[c] or { '' }
	}
	row_line := row_cells.join('\t') + '\n'
	if !file_existed || header_expanded {
		mut sb := strings.new_builder(256)
		sb.write_string(merged_cols.join('\t'))
		sb.write_u8(`\n`)
		for rline in existing_rows {
			sb.write_string(rline)
			sb.write_u8(`\n`)
		}
		sb.write_string(row_line)
		tmp_path := '${path}.tmp.${os.getpid()}'
		mut tf := os.create(tmp_path)!
		tf.write_string(sb.str()) or {
			tf.close()
			os.rm(tmp_path) or {
				eprintln('[es-proc-bench] WARN: rm ${tmp_path} failed: ${err}')
			}
			return err
		}
		tf.flush()
		if C.fsync(tf.fd) != 0 {
			tf.close()
			os.rm(tmp_path) or {
				eprintln('[es-proc-bench] WARN: rm ${tmp_path} failed: ${err}')
			}
			return error('fsync failed for temp file ${tmp_path}')
		}
		tf.close()
		if C.rename(tmp_path.str, path.str) != 0 {
			os.rm(tmp_path) or {
				eprintln('[es-proc-bench] WARN: rm ${tmp_path} failed: ${err}')
			}
			return error('atomic rename failed for ${path}')
		}
		fsync_parent_dir(path)!
		return
	}
	mut f := os.open_append(path)!
	defer {
		f.close()
	}
	f.write_string(row_line)!
}
