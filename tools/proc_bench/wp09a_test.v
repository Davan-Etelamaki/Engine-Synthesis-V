// Unit tests for WP-09a tools/proc_bench modules: sweep-line critical-path
// profiling, Chrome-trace export, duplicate recheck waste, /proc tree parsing,
// FDR 8B/16B ring buffer & short-call undo, fractional-df MDE sizing, 2D median
// run selection, floor subtraction, MemGuard, interval gate, cold-resume RSS,
// and forward-compatible append-only TSV logging (positive + sabotage arms).
module main

import math
import os

fn test_sweep_profile_chrome_trace_and_recheck_waste() {
	spans := [
		TraceSpan{ name: 'compile_a', category: 'compile', worker: 'w0', start_ms: 0.0, end_ms: 10.0, is_compile: true, key: 'k_a' },
		TraceSpan{ name: 'compile_b', category: 'compile', worker: 'w1', start_ms: 5.0, end_ms: 15.0, is_compile: true, key: 'k_b' },
		TraceSpan{ name: 'compile_a_dup', category: 'compile', worker: 'w0', start_ms: 15.0, end_ms: 20.0, is_compile: true, key: 'k_a' },
	]
	res := compute_sweep_profile(spans) or { panic(err.msg()) }
	assert math.abs(res.total_wall_ms - 20.0) < 1e-9
	assert math.abs(res.busy_wall_ms - 20.0) < 1e-9
	assert math.abs(res.weighted_total_ms - res.busy_wall_ms) < 1e-9
	assert res.max_concurrency == 2
	// [0,5]: a=5; [5,10]: a=2.5, b=2.5; [10,15]: b=5; [15,20]: a_dup=5.
	assert math.abs(res.weighted_shares['compile_a'] - 7.5) < 1e-9
	assert math.abs(res.weighted_shares['compile_b'] - 7.5) < 1e-9
	assert math.abs(res.weighted_shares['compile_a_dup'] - 5.0) < 1e-9
	assert res.recheck_count == 1
	assert math.abs(res.recheck_waste_ms - 5.0) < 1e-9
	assert res.duplicate_keys == ['k_a']

	tr := export_chrome_trace_json(spans)
	assert tr.contains('"ph":"X"') && tr.contains('"thread_name"') && tr.contains('compile_a_dup')

	// Sabotage: inverted span must fail loudly.
	mut rejected := false
	compute_sweep_profile([TraceSpan{ name: 'bad', start_ms: 5.0, end_ms: 2.0 }]) or { rejected = true }
	assert rejected
}

fn test_proc_stat_meminfo_vmstat_and_tree_sampler() {
	st := parse_proc_stat_line('4242 (es prog) S 100 100 100 0 -1 0 0 0 0 0 12 8 0 0 20 0 1 0 1000 4096 250 0') or {
		panic('stat parse failed')
	}
	assert st.pid == 4242 && st.ppid == 100 && st.ticks == 20 && st.rss == 250
	avail, total := parse_meminfo_kib('MemTotal:       32768000 kB\nMemFree:        10000000 kB\nMemAvailable:   16384000 kB\n') or {
		panic(err.msg())
	}
	assert avail == 16384000 && total == 32768000
	pswp, pgpg := parse_vmstat_pageouts('pgpgin 100\npgpgout 250\npswpout 17\n')
	assert pswp == 17 && pgpg == 250

	// Live /proc tree sampler against self PID must report >= 1 process and positive RSS.
	s := sample_proc_tree_once(os.getpid(), 200, 0, pswp, pgpg, 200) or { panic(err.msg()) }
	assert s.proc_count >= 1 && s.total_rss_kib > 0 && s.mem_avail_kib > 0
}

fn test_fdr_trace_sizes_undo_and_release_extents() {
	assert C.es_fdr_fn_record_size() == 8
	assert C.es_fdr_meta_record_size() == 16
	ring := C.es_fdr_ring_create(128)
	assert ring != unsafe { nil }
	defer {
		C.es_fdr_ring_destroy(ring)
	}
	assert C.es_fdr_record_meta(ring, 1, 7, 1000) == 0
	assert C.es_fdr_record_enter(ring, 11, 1010) == 0
	// Short call (< 50 ticks) must rewind cleanly and increment undone_count.
	assert C.es_fdr_record_exit(ring, 11, 1025, 50) == 1
	mut st := C.es_fdr_ring_stats_t{}
	assert C.es_fdr_get_stats(ring, &st) == 0
	assert st.fn_count == 0 && st.undone_count == 1 && st.meta_count == 1
	assert st.write_pos == 16 && st.extents_bytes == 24

	// Long call (>= 50 ticks) must be retained.
	assert C.es_fdr_record_enter(ring, 22, 2000) == 0
	assert C.es_fdr_record_exit(ring, 22, 2100, 50) == 0
	assert C.es_fdr_get_stats(ring, &st) == 0
	assert st.fn_count == 2 && st.undone_count == 1 && st.write_pos == 32
	mut buf := [32]u8{}
	assert C.es_fdr_read_bytes(ring, 0, &buf[0], 32) == 0
	assert C.es_fdr_read_bytes(ring, 100, &buf[0], 64) != 0
}

fn test_fractional_df_mde_and_eps_precision() {
	wdf := welch_df(2.0, 5, 10.0, 5)
	assert wdf > 4.0 && wdf < 5.0
	p_frac := student_t_two_sided_p(2.5, wdf)
	assert p_frac > 0.01 && p_frac < 0.2
	tc := student_t_crit_exact(wdf, 0.05)
	assert math.abs(student_t_two_sided_p(tc, wdf) - 0.05) < 1e-10
	n_small := required_reps_for_mde(2.0, 10.0, 0.05, 0.80)
	n_large := required_reps_for_mde(10.0, 2.0, 0.05, 0.80)
	assert n_small >= 3 && n_large > n_small && n_large <= 10000
	assert required_reps_for_mde(0.0, 2.0, 0.05, 0.80) == 0
}

fn test_regression_guards_and_tsv_schema_evolution() {
	// 2D Euclidean median-run selector ignores invalid points and picks center.
	idx, pt := select_median_run_2d([
		RunPoint2D{ index: 0, x: 1.0, y: 1.0, valid: true },
		RunPoint2D{ index: 1, x: 10.0, y: 10.0, valid: true },
		RunPoint2D{ index: 2, x: 100.0, y: 100.0, valid: true },
		RunPoint2D{ index: 3, x: math.nan(), y: 0.0, valid: true },
	]) or { panic(err.msg()) }
	assert idx == 1 && math.abs(pt.x - 10.0) < 1e-9

	// Fixed no-op bind floor subtraction (net_p95).
	fl := subtract_bind_floor([1.0, 2.0, 5.0, 10.0, 20.0], 2.5) or { panic(err.msg()) }
	assert fl.floor_exceeded_count == 2 && fl.raw_p95 > fl.net_p95 && math.abs(fl.raw_p95 - fl.net_p95 - 2.5) < 1e-6

	// MemGuard positive + sabotage.
	ok_m, _ := check_mem_guard(4000, 10000, MemGuardConfig{ min_avail_kib: 2000, min_avail_pct: 20.0 })
	bad_m, reason_m := check_mem_guard(1500, 10000, MemGuardConfig{ min_avail_kib: 2000, min_avail_pct: 20.0 })
	assert ok_m && !bad_m && reason_m.contains('MemAvailable')

	// Non-overlapping interval regression gate (positive + overlap + inverted sabotage).
	reg := evaluate_interval_regression_gate(10.0, 11.0, 13.0, 14.0, 0.5, 5.0) or { panic(err.msg()) }
	assert reg.non_overlapping && reg.is_regression
	ov := evaluate_interval_regression_gate(10.0, 12.0, 11.5, 13.0, 0.5, 5.0) or { panic(err.msg()) }
	assert !ov.non_overlapping && !ov.is_regression
	mut inv_bad := false
	evaluate_interval_regression_gate(12.0, 10.0, 13.0, 14.0, 0.0, 1.0) or { inv_bad = true }
	assert inv_bad

	// Single-engine-call attribution filter.
	kept, dropped := filter_single_engine_call([
		AttribSample{ name: 'a', wall_ms: 1.0, num_engine_calls: 1 },
		AttribSample{ name: 'b', wall_ms: 2.0, num_engine_calls: 2 },
		AttribSample{ name: 'c', wall_ms: 3.0, num_engine_calls: 0 },
	])
	assert kept.len == 1 && kept[0].name == 'a' && dropped == 2

	// Cold-resume RSS separate from live growth.
	cr_ok := evaluate_cold_resume_rss(1000, 3000, 3500, 2500, 1000) or { panic(err.msg()) }
	cr_bad := evaluate_cold_resume_rss(1000, 4000, 4200, 2500, 1000) or { panic(err.msg()) }
	assert cr_ok.ok && !cr_bad.cold_ok && cr_bad.growth_ok && !cr_bad.ok

	// Forward-compatible append-only TSV schema expansion + injection rejection.
	tsv := os.join_path(os.temp_dir(), 'es_proc_bench_wp09a_${os.getpid()}.tsv')
	defer {
		os.rm(tsv) or {
			eprintln('[wp09a_test] WARN: rm ${tsv} failed: ${err}')
		}
	}
	append_eval_tsv_row(tsv, ['run', 'ms'], { 'run': 'r1', 'ms': '10.5' }) or { panic(err.msg()) }
	append_eval_tsv_row(tsv, ['run', 'ms', 'rss'], { 'run': 'r2', 'ms': '9.8', 'rss': '4096' }) or { panic(err.msg()) }
	raw := os.read_file(tsv) or { panic(err.msg()) }
	hdr, rows := parse_eval_tsv_rows(raw) or { panic(err.msg()) }
	assert hdr == ['run', 'ms', 'rss']
	assert rows.len == 2 && rows[0]['rss'] == '' && rows[1]['rss'] == '4096'
	mut inj_bad := false
	append_eval_tsv_row(tsv, ['run'], { 'run': 'bad\trow' }) or { inj_bad = true }
	assert inj_bad
}
