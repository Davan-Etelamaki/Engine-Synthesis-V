// Scope: Linker-emitted ELF undefined symbol extraction (.esyms sidecar) and
// compile_key vs pass_key separation for dynamically linked GPU tests and CUDA proofs.
module main

import crypto.sha256
import os
import strings
import sync
import time

fn parse_nm_undef_es_syms(out string) []string {
	mut seen := map[string]bool{}
	mut syms := []string{}
	for ln in out.split_into_lines() {
		trimmed := ln.trim_space()
		if trimmed.len == 0 {
			continue
		}
		toks := trimmed.split(' ')
		if toks.len < 2 {
			continue
		}
		mut sym := toks[toks.len - 1].trim_space()
		if at := sym.index('@') {
			sym = sym[..at]
		}
		if sym.starts_with('es_') && !seen[sym] {
			seen[sym] = true
			syms << sym
		}
	}
	syms.sort()
	return syms
}

fn read_or_extract_bin_es_syms(bin_path string, work_dir string, env map[string]string) ![]string {
	if !os.is_file(bin_path) {
		return error('binary not found: ${bin_path}')
	}
	sidecar := '${bin_path}.esyms'
	bin_mt := file_mtime_ns(bin_path)
	if os.is_file(sidecar) && file_mtime_ns(sidecar) >= bin_mt {
		if raw := os.read_file(sidecar) {
			lines := raw.split_into_lines()
			if lines.len >= 1 && lines[0].trim_space() == '# ES_SYMS_V1' {
				mut syms := []string{cap: if lines.len > 1 { lines.len - 1 } else { 0 }}
				for i := 1; i < lines.len; i++ {
					s := lines[i].trim_space()
					if s.len > 0 {
						syms << s
					}
				}
				return syms
			}
		}
	}
	nm_bin := os.find_abs_path_of_executable('nm') or {
		return error('nm not found')
	}
	rc, out := run_proc_capture(nm_bin, ['-u', bin_path], work_dir, env)
	if rc != 0 {
		return error('nm -u failed for ${bin_path}: rc=${rc}')
	}
	syms := parse_nm_undef_es_syms(out)
	mut sb := strings.new_builder(syms.len * 32 + 16)
	sb.write_string('# ES_SYMS_V1\n')
	for s in syms {
		sb.write_string(s)
		sb.write_u8(`\n`)
	}
	tmp := '${sidecar}.tmp.${os.getpid()}'
	if _ := os.write_file(tmp, sb.str()) {
		if C.rename(&char(tmp.str), &char(sidecar.str)) != 0 {
			os.rm(tmp) or {}
		}
	}
	return syms
}

// compute_gpu_pass_key binds a compiled test/proof binary (compile_key) to the
// exact reachable .o closure hash inside libes_kernels.so. Editing an unrelated
// .cu/.o never changes compile_key or pass_key.
fn compute_gpu_pass_key(compile_key string, local_cuda_dir string, gpu_obj_h string) string {
	return sha256.sum('${compile_key}\n${local_cuda_dir}:${gpu_obj_h}'.bytes()).hex()
}

fn (st &RunnerState) compute_job_pass_key(job TestJob) (string, bool) {
	if st.cfg.mode != 'gpu' && st.cfg.mode != 'cuda_proofs' {
		return job.full_key_hex, true
	}
	bin_syms := read_or_extract_bin_es_syms(job.bin_path, st.cfg.repo, st.base_env) or {
		return compute_gpu_pass_key(job.full_key_hex, st.cfg.local_cuda_dir,
			'full:${st.cfg.local_cuda_sha}'), false
	}
	obj_h, exact := st.obj_idx.resolve_gpu_dep_hash(bin_syms, st.declared_es, true,
		st.cfg.local_cuda_sha)
	return compute_gpu_pass_key(job.full_key_hex, st.cfg.local_cuda_dir, obj_h), exact
}

// resolve_or_promote_job_bin checks job.bin_path and promotes a verified legacy
// v2 or v1 binary on disk in <1ms without recompiling.
fn resolve_or_promote_job_bin(job TestJob) bool {
	if os.is_executable(job.bin_path) && os.file_size(job.bin_path) > 0 {
		return true
	}
	for cand in [job.legacy_v2_bin_path, job.legacy_bin_path] {
		if cand.len == 0 {
			continue
		}
		if promote_file_atomic(cand, job.bin_path) {
			os.chmod(job.bin_path, 0o755) or {}
			if os.is_executable(job.bin_path) && os.file_size(job.bin_path) > 0 {
				return true
			}
		}
	}
	return false
}

fn lpt_priority(tfile string, mode string, excl_gpu bool) int {
	if mode == 'gpu' {
		if excl_gpu {
			return 3
		}
		if tfile.starts_with('src/cuda/') {
			return 0
		}
		if tfile.starts_with('src/model/') || tfile.starts_with('src/diffusion/') {
			return 1
		}
		return 2
	}
	if tfile.starts_with('src/server/') || tfile.starts_with('src/integration/')
		|| os.dir(tfile) == 'src' {
		return 0
	}
	if tfile.starts_with('src/diffusion/') || tfile.starts_with('src/model/')
		|| tfile.starts_with('src/scheduler/') {
		return 1
	}
	return 2
}

fn load_timings(cache_dir string) map[string]TimingRecord {
	mut m := map[string]TimingRecord{}
	path := os.join_path(cache_dir, '.timings.tsv')
	lines := os.read_lines(path) or { return m }
	for ln in lines {
		parts := ln.split('\t')
		if parts.len >= 3 {
			m[parts[0]] = TimingRecord{
				run_ms:  parts[1].i64()
				cc_tier: parts[2]
			}
		}
	}
	return m
}

fn allow_o2_for_target(mode string, tfile string) bool {
	if os.getenv('ESV_FORCE_MEGA_O2') == '1' {
		return true
	}
	_ = mode
	return !(tfile.starts_with('mega:cpu:') || tfile.starts_with('mega:gpu:')
		|| tfile.starts_with('tools/test_runner/')
		|| tfile.starts_with('src/integration/')
		|| tfile.starts_with('src/server/')
		|| tfile.starts_with('src/main'))
}

fn save_timings(cache_dir string, mode string, prev map[string]TimingRecord, results []TestResult, has_gcc bool, allow_promote bool) {
	mut merged := prev.clone()
	for r in results {
		if !r.ok || r.tfile.len == 0 {
			continue
		}
		key := '${mode}:${r.tfile}'
		// Never overwrite previously measured run_ms with 0 on pass-cache/promoted hits.
		if r.pass_hit && key in prev {
			continue
		}
		mut next_tier := r.cc_tier
		if allow_promote && has_gcc && allow_o2_for_target(mode, r.tfile)
			&& r.run_ms >= auto_o2_threshold_ms && next_tier != 'gcc_o2' {
			next_tier = 'gcc_o2'
		}
		merged[key] = TimingRecord{
			run_ms:  r.run_ms
			cc_tier: next_tier
		}
	}
	mut keys := merged.keys()
	keys.sort()
	mut sb := strings.new_builder(keys.len * 64)
	for k in keys {
		rec := merged[k]
		sb.write_string('${k}\t${rec.run_ms}\t${rec.cc_tier}\n')
	}
	path := os.join_path(cache_dir, '.timings.tsv')
	tmp := '${path}.tmp.${os.getpid()}'
	os.write_file(tmp, sb.str()) or { return }
	if C.rename(&char(tmp.str), &char(path.str)) != 0 {
		os.rm(tmp) or {}
	}
}

struct SortItem {
	tfile  string
	prio   int
	est_ms i64
}

fn order_lpt(files []string, mode string, excl_map map[string]bool, timings map[string]TimingRecord) []string {
	mut items := []SortItem{cap: files.len}
	for f in files {
		key := '${mode}:${f}'
		est := if rec := timings[key] { rec.run_ms } else { i64(0) }
		items << SortItem{
			tfile:  f
			prio:   lpt_priority(f, mode, excl_map[f] or { false })
			est_ms: est
		}
	}
	items.sort_with_compare(fn (a &SortItem, b &SortItem) int {
		a_excl := a.prio == 3
		b_excl := b.prio == 3
		if a_excl != b_excl {
			return if a_excl { 1 } else { -1 }
		}
		if a.est_ms != b.est_ms {
			return if a.est_ms > b.est_ms { -1 } else { 1 }
		}
		if a.prio != b.prio {
			return if a.prio < b.prio { -1 } else { 1 }
		}
		if a.tfile < b.tfile {
			return -1
		}
		if a.tfile > b.tfile {
			return 1
		}
		return 0
	})
	mut out := []string{cap: items.len}
	for it in items {
		out << it.tfile
	}
	return out
}

struct DynSlotBox {
mut:
	val int
}

fn runner_pid_alive(lp int) bool {
	if lp <= 0 {
		return false
	}
	stat := os.read_file('/proc/${lp}/stat') or { return false }
	ridx := stat.last_index(') ') or { return false }
	if ridx + 2 >= stat.len {
		return false
	}
	return stat[ridx + 2] !in [u8(`Z`), u8(`X`), u8(`x`)]
}

// dynamic_runner_jobs atomically claims freed worker slots inside [base_jobs, max_jobs]
// under an exclusive flock on lane_slots.lock and persists the updated slot count
// so concurrent lanes can never overshoot max_total_jobs.
fn dynamic_runner_jobs(base_jobs int, max_jobs int, work_tmp string, lane_pid int) int {
	if lane_pid <= 0 || work_tmp == '' || max_jobs <= base_jobs
		|| !os.is_file(os.join_path(work_tmp, 'lanes_recorded')) {
		return base_jobs
	}
	slots_path := os.join_path(work_tmp, 'lane_slots')
	lock_path := os.join_path(work_tmp, 'lane_slots.lock')
	mut box := &DynSlotBox{
		val: base_jobs
	}
	with_file_lock(lock_path, fn [slots_path, base_jobs, max_jobs, lane_pid, mut box] () ! {
		raw := os.read_file(slots_path) or { return }
		mut active_other := 0
		mut alive_other_lanes := 0
		mut seen := map[int]bool{}
		mut kept := []string{}
		for line in raw.split_into_lines() {
			trimmed := line.trim_space()
			if trimmed == '' {
				continue
			}
			parts := trimmed.fields()
			if parts.len < 2 {
				continue
			}
			lp := parts[0].int()
			ls := parts[1].int()
			if lp <= 0 || ls <= 0 || lp == lane_pid || seen[lp] {
				continue
			}
			seen[lp] = true
			if runner_pid_alive(lp) {
				active_other += ls
				alive_other_lanes++
				kept << '${lp} ${ls}'
			}
		}
		total_lanes := alive_other_lanes + 1
		mut fair_cap := (max_jobs + total_lanes - 1) / total_lanes
		if fair_cap < base_jobs {
			fair_cap = base_jobs
		}
		mut avail := max_jobs - active_other
		if avail > fair_cap {
			avail = fair_cap
		}
		if avail < base_jobs {
			avail = base_jobs
		}
		if avail > max_jobs {
			avail = max_jobs
		}
		if avail < 1 {
			avail = 1
		}
		box.val = avail
		kept << '${lane_pid} ${avail}'
		new_content := kept.join('\n') + '\n'
		if new_content == raw {
			return
		}
		tmp := '${slots_path}.tmp.${os.getpid()}'
		os.write_file(tmp, new_content) or {
			os.rm(tmp) or {}
			return
		}
		if C.rename(&char(tmp.str), &char(slots_path.str)) != 0 {
			os.rm(tmp) or {}
		}
	}) or { return base_jobs }
	return box.val
}

// release_lane_slots restores this lane's slot count in lane_slots back to base_jobs
// under flock when a sub-invocation finishes so sibling lanes can reclaim slots immediately.
fn release_lane_slots(base_jobs int, work_tmp string, lane_pid int) {
	if work_tmp == '' || lane_pid <= 0 || !os.is_file(os.join_path(work_tmp, 'lanes_recorded')) {
		return
	}
	slots_path := os.join_path(work_tmp, 'lane_slots')
	lock_path := os.join_path(work_tmp, 'lane_slots.lock')
	with_file_lock(lock_path, fn [slots_path, base_jobs, lane_pid] () ! {
		raw := os.read_file(slots_path) or { return }
		mut seen := map[int]bool{}
		mut kept := []string{}
		for line in raw.split_into_lines() {
			trimmed := line.trim_space()
			if trimmed == '' {
				continue
			}
			parts := trimmed.fields()
			if parts.len < 2 {
				continue
			}
			lp := parts[0].int()
			ls := parts[1].int()
			if lp <= 0 || ls <= 0 || lp == lane_pid || seen[lp] {
				continue
			}
			seen[lp] = true
			if runner_pid_alive(lp) {
				kept << '${lp} ${ls}'
			}
		}
		kept << '${lane_pid} ${if base_jobs > 0 { base_jobs } else { 1 }}'
		new_content := kept.join('\n') + '\n'
		if new_content == raw {
			return
		}
		tmp := '${slots_path}.tmp.${os.getpid()}'
		os.write_file(tmp, new_content) or {
			os.rm(tmp) or {}
			return
		}
		if C.rename(&char(tmp.str), &char(slots_path.str)) != 0 {
			os.rm(tmp) or {}
		}
	}) or {}
}

struct ReadyGpuJob {
	idx      int
	hit      bool
	comp_ms  i64
	pass_key string
}

// gpu_pipe_can_start_compile enforces active_compiles + run_reserved < avail,
// reserving 1 slot whenever a GPU binary is executing OR queued in ready_q.
fn gpu_pipe_can_start_compile(active_compiles int, active_runs int, ready_len int, avail int) bool {
	run_reserved := if active_runs > 0 || ready_len > 0 { 1 } else { 0 }
	comp_cap := if avail > run_reserved {
		avail - run_reserved
	} else if run_reserved == 0 {
		1
	} else {
		0
	}
	return active_compiles < comp_cap
}

// gpu_pipe_can_start_exec enforces active_compiles + 1 <= avail (allowing forward
// progress if active_compiles == 0) so active_compiles + active_runs never overshoots avail.
fn gpu_pipe_can_start_exec(active_compiles int, avail int) bool {
	return active_compiles == 0 || active_compiles + 1 <= avail
}

// cached_gpu_avail coalesces dynamic_runner_jobs() flock polls across all GPU
// pipeline workers to at most once every 150ms (unless forced on completion).
fn (mut st RunnerState) cached_gpu_avail(force bool) int {
	now_ms := time.now().unix_milli()
	st.q_mu.lock()
	if !force && st.pipe_last_avail > 0 && now_ms - st.pipe_last_poll_ms < 150 {
		v := st.pipe_last_avail
		st.q_mu.unlock()
		return v
	}
	st.q_mu.unlock()
	avail := dynamic_runner_jobs(st.base_jobs, st.dyn_max_jobs, st.fv_work_tmp, st.fv_lane_pid)
	st.q_mu.lock()
	st.pipe_last_avail = avail
	st.pipe_last_poll_ms = now_ms
	st.q_mu.unlock()
	return avail
}

fn (mut st RunnerState) run_gpu_compile_worker(worker_id int) {
	for {
		if st.is_failed() {
			return
		}
		mut idx := -1
		for {
			if st.is_failed() {
				return
			}
			avail := st.cached_gpu_avail(false)
			st.q_mu.lock()
			if st.failed || st.next_idx >= st.jobs_list.len {
				st.q_mu.unlock()
				return
			}
			if gpu_pipe_can_start_compile(st.active_compiles, st.active_runs, st.ready_q.len,
				avail) {
				idx = st.next_idx
				st.next_idx++
				st.active_compiles++
				st.q_mu.unlock()
				break
			}
			st.q_mu.unlock()
			time.sleep(25 * time.millisecond)
		}
		job := st.jobs_list[idx]
		job_no_pass_reads := st.no_pass_reads
			|| job_pass_cache_reads_disabled(st.cfg, job_source_files(job))
		if !job_no_pass_reads && job.legacy_mega_verified {
			st.q_mu.lock()
			st.active_compiles--
			st.pipe_last_poll_ms = 0
			st.q_mu.unlock()
			st.out_mu.lock()
			print_job_pass_lines(st.cfg.mode, job)
			st.results[idx] = TestResult{
				tfile:      job.tfile
				cc_tier:    job.cc_tier
				hit:        true
				pass_hit:   true
				compile_ms: 0
				run_ms:     0
				ok:         true
			}
			st.hits++
			st.pass_hits++
			st.out_mu.unlock()
			continue
		}
		mut hit := resolve_or_promote_job_bin(job)
		mut comp_ms := i64(0)
		if !hit {
			ok_c, cms, cout := st.compile_test(job, worker_id)
			comp_ms = cms
			if !ok_c {
				st.q_mu.lock()
				st.active_compiles--
				st.pipe_last_poll_ms = 0
				st.q_mu.unlock()
				st.record_failure('${st.cfg.mode}_compile:${job.tfile}', 'FAIL [test] ${job.tfile} (compile failed)',
					cout)
				st.ready_sem.post()
				return
			}
		}
		pass_key, _ := st.compute_job_pass_key(job)
		pr_path := pass_receipt_path(st.pass_dir, job.tfile, pass_key)
		pass_ok := !job_no_pass_reads && pass_receipt_read_ok(pr_path, pass_key)
		st.q_mu.lock()
		st.active_compiles--
		st.pipe_last_poll_ms = 0
		if pass_ok {
			st.q_mu.unlock()
			st.out_mu.lock()
			print_job_pass_lines(st.cfg.mode, job)
			st.results[idx] = TestResult{
				tfile:      job.tfile
				cc_tier:    job.cc_tier
				hit:        true
				pass_hit:   true
				compile_ms: comp_ms
				run_ms:     0
				ok:         true
			}
			st.hits++
			st.pass_hits++
			st.sum_comp_ms += comp_ms
			st.out_mu.unlock()
			continue
		}
		st.ready_q << ReadyGpuJob{
			idx:      idx
			hit:      hit
			comp_ms:  comp_ms
			pass_key: pass_key
		}
		st.q_mu.unlock()
		st.ready_sem.post()
	}
}

fn (mut st RunnerState) run_gpu_exec_worker() {
	for {
		st.ready_sem.wait()
		if st.is_failed() {
			return
		}
		mut rjob := ReadyGpuJob{}
		mut have_job := false
		for {
			if st.is_failed() {
				return
			}
			avail := st.cached_gpu_avail(false)
			st.q_mu.lock()
			if st.ready_q.len == 0 {
				done := st.compiles_done || st.failed
				st.q_mu.unlock()
				if done {
					return
				}
				break
			}
			if !gpu_pipe_can_start_exec(st.active_compiles, avail) {
				st.q_mu.unlock()
				time.sleep(20 * time.millisecond)
				continue
			}
			mut pick := 0
			for i, rj in st.ready_q {
				if !st.jobs_list[rj.idx].exclusive_gpu {
					pick = i
					break
				}
			}
			rjob = st.ready_q[pick]
			st.ready_q.delete(pick)
			st.active_runs++
			st.q_mu.unlock()
			have_job = true
			break
		}
		if !have_job {
			continue
		}

		job := st.jobs_list[rjob.idx]
		run_sw := time.new_stopwatch()
		run_env := build_gpu_env(st.base_env, st.cfg.local_cuda_dir, '', '')
		mut exec_args := []string{}
		if st.cfg.mode == 'cuda_proofs' {
			exec_args << '--quick'
		}
		mut rc := 0
		mut rout := ''
		if st.timeout_b.len > 0 && st.cfg.timeout_sec > 0 {
			mut t_args := ['${st.cfg.timeout_sec}', job.bin_path]
			t_args << exec_args
			rc, rout = run_proc_capture_abortable(st.timeout_b, t_args, st.cfg.repo, run_env, fn [mut st] () bool {
				return st.is_failed()
			})
		} else {
			rc, rout = run_proc_capture_abortable(job.bin_path, exec_args, st.cfg.repo, run_env, fn [mut st] () bool {
				return st.is_failed()
			})
		}
		run_ms := run_sw.elapsed().milliseconds()
		st.q_mu.lock()
		st.active_runs--
		st.pipe_last_poll_ms = 0
		st.q_mu.unlock()
		if rc != 0 {
			st.record_failure('${st.cfg.mode}_run:${job.tfile}', 'FAIL [test] ${job.tfile} (rc=${rc})',
				rout)
			return
		}
		pr_path := pass_receipt_path(st.pass_dir, job.tfile, rjob.pass_key)
		pass_receipt_write_ok(pr_path, rjob.pass_key, run_ms)
		st.out_mu.lock()
		print_job_pass_lines(st.cfg.mode, job)
		st.results[rjob.idx] = TestResult{
			tfile:      job.tfile
			cc_tier:    job.cc_tier
			hit:        rjob.hit
			compile_ms: rjob.comp_ms
			run_ms:     run_ms
			ok:         true
		}
		if rjob.hit {
			st.hits++
		} else {
			st.misses++
		}
		st.sum_comp_ms += rjob.comp_ms
		st.sum_run_ms += run_ms
		st.out_mu.unlock()
	}
}

// run_gpu_pipelined decouples GPU test compilation from serialized GPU execution
// (run_jobs == 1) so compile workers keep compiling while a binary runs on GPU,
// while strictly capping active_compiles + active_runs <= dynamic avail <= max_total.
fn run_gpu_pipelined(mut st RunnerState, worker_count int) {
	st.ready_sem = sync.new_semaphore_init(0)
	mut exec_thr := spawn st.run_gpu_exec_worker()
	mut comp_thrs := []thread{cap: worker_count}
	for wid := 0; wid < worker_count; wid++ {
		comp_thrs << spawn st.run_gpu_compile_worker(wid)
	}
	comp_thrs.wait()
	st.q_mu.lock()
	st.compiles_done = true
	st.q_mu.unlock()
	st.ready_sem.post()
	exec_thr.wait()
}
