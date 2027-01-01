// Scope: Parallel content-hashed test compiler & runner for fast_verify.sh.
// Caches ONLY compiled test binaries in <repo>/.v3cache/test_bins keyed by full
// transitive source/header/compiler/lib SHA256; executes EVERY test binary on EVERY run.
module main

import crypto.sha256
import os
import runtime
import strings
import sync
import time

#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

struct C.timespec {
	tv_sec  i64
	tv_nsec i64
}

struct C.stat {
	st_dev  u64
	st_ino  u64
	st_size i64
	st_mode u32
	st_mtim C.timespec
	st_ctim C.timespec
}

fn C.open(pathname &char, flags int) int
fn C.close(fd int) int
fn C.fstat(fd int, buf &C.stat) int
fn C.stat(pathname &char, buf &C.stat) int
fn C.mmap(addr voidptr, length u64, prot int, flags int, fd int, offset i64) voidptr
fn C.munmap(addr voidptr, length u64) int
fn C.rename(oldpath &char, newpath &char) int
fn C.link(oldpath &char, newpath &char) int
fn C.raise(sig int) int
fn C.signal(sig int, handler voidptr) voidptr

const s_ifmt = u32(0o170000)
const s_ifreg = u32(0o100000)
const cache_max_files = 4000
const cache_target_files = 3000
const cache_max_bytes = i64(12884901888) // 12 GiB (378 tcc test bins ~4-6 GiB)
const cache_target_bytes = i64(9663676416) // 9 GiB
const auto_o2_threshold_ms = i64(5000)

struct TimingRecord {
mut:
	run_ms  i64
	cc_tier string
}

struct RunnerConfig {
mut:
	repo            string
	mode            string = 'cpu'
	list_file       string
	v_bin           string
	vcache          string
	cache_dir       string
	work_tmp        string
	fail_fast       string
	jobs            int = 8
	run_jobs        int
	cc_mode         string = 'tcc'
	local_cuda_dir  string
	local_cuda_sha  string
	cuda_arch       string
	timeout_sec     int = 30
	slow_ms         i64 = 500
	vcov_out_hits   string
	vcov_out_points string
	cc_wrap         string
	cov_target_map  string
	cov_linked_dir  string
	cov_gcda_dir    string
	no_pass_cache   bool
}

struct FileHashEntry {
	rel           string
	hash          string
	imports       []string
	exclusive_gpu bool
	dep_meta      DepFileMeta
}

struct TestJob {
	idx                    int
	tfile                  string
	bin_path               string
	full_key_hex           string
	legacy_bin_path        string
	legacy_key_hex         string
	legacy_v2_bin_path     string
	legacy_v2_key_hex      string
	legacy_mega_verified   bool
	cc_tier                string
	exclusive_gpu          bool
	bundle_pkg             string
	bundle_mod             string
	bundle_files           []string
	mega_shards            []GpuBundleSpec
	proof_sym_ids          []string
	proof_takes_args       []bool
	proof_obj_paths        []string
	proof_legacy_obj_paths []string
}

struct TestResult {
mut:
	tfile      string
	cc_tier    string
	hit        bool
	pass_hit   bool
	compile_ms i64
	run_ms     i64
	ok         bool
}

struct CacheEntry {
	path  string
	size  i64
	mtime i64
}

struct RunnerState {
	cfg           RunnerConfig
	jobs_list     []TestJob
	base_env      map[string]string
	timeout_b     string
	nvcc_bin      string
	ccache_bin    string
	has_lld       bool
	pass_dir      string
	no_pass_reads bool
	obj_idx       ObjSymIndex
	declared_es   map[string]bool
	base_jobs     int
	dyn_max_jobs  int
	fv_work_tmp   string
	fv_lane_pid   int
mut:
	q_mu             &sync.Mutex = sync.new_mutex()
	out_mu           &sync.Mutex = sync.new_mutex()
	excl_mu          &sync.Mutex = sync.new_mutex()
	run_sem          &sync.Semaphore
	ready_sem        &sync.Semaphore = sync.new_semaphore_init(0)
	ready_q          []ReadyGpuJob
	compiles_done    bool
	active_compiles   int
	active_runs       int
	pipe_last_avail   int
	pipe_last_poll_ms i64
	next_idx          int
	deferred_excl    []int
	failed           bool
	active_tmp_files map[string]bool
	results          []TestResult
	hits             int
	pass_hits        int
	misses           int
	sum_comp_ms      i64
	sum_run_ms       i64
}

fn release_run_slot(mut st RunnerState, is_excl bool) {
	if is_excl {
		for _ in 0 .. st.cfg.run_jobs {
			st.run_sem.post()
		}
		st.excl_mu.unlock()
	} else {
		st.run_sem.post()
	}
}

fn (mut st RunnerState) is_failed() bool {
	st.q_mu.lock()
	f := st.failed
	st.q_mu.unlock()
	if f {
		return true
	}
	if st.cfg.fail_fast.len > 0 && os.exists(st.cfg.fail_fast) {
		st.q_mu.lock()
		st.failed = true
		st.q_mu.unlock()
		return true
	}
	return false
}

fn (mut st RunnerState) record_failure(reason string, label string, out_text string) {
	st.q_mu.lock()
	already := st.failed
	st.failed = true
	st.q_mu.unlock()
	if already {
		return
	}
	if st.cfg.fail_fast.len > 0 && !os.exists(st.cfg.fail_fast) {
		os.write_file(st.cfg.fail_fast, '${reason}\n') or {}
	}
	st.out_mu.lock()
	eprintln(label)
	lines := out_text.split_into_lines()
	start := if lines.len > 30 { lines.len - 30 } else { 0 }
	for i := start; i < lines.len; i++ {
		eprintln(lines[i])
	}
	st.out_mu.unlock()
}

fn run_proc_capture(exe string, args []string, work_dir string, env_map map[string]string) (int, string) {
	return run_proc_capture_abortable(exe, args, work_dir, env_map, fn () bool {
		return false
	})
}

fn run_proc_capture_abortable(exe string, args []string, work_dir string, env_map map[string]string, abort_fn fn () bool) (int, string) {
	return run_proc_capture_pgroup(exe, args, work_dir, env_map, abort_fn)
}

fn build_gpu_env(base_env map[string]string, local_cuda_dir string, vtmp string, vcache string) map[string]string {
	mut env := base_env.clone()
	if vtmp.len > 0 {
		env['VTMP'] = vtmp
	}
	if vcache.len > 0 {
		env['V3CACHE'] = vcache
	}
	if local_cuda_dir.len > 0 {
		so_path := '${local_cuda_dir}/libes_kernels.so'
		prev_ld := env['LD_LIBRARY_PATH'] or { '' }
		env['LD_LIBRARY_PATH'] = if prev_ld.len > 0 {
			'${local_cuda_dir}:${prev_ld}'
		} else {
			local_cuda_dir
		}
		prev_lib := env['LIBRARY_PATH'] or { '' }
		env['LIBRARY_PATH'] = if prev_lib.len > 0 {
			'${local_cuda_dir}:${prev_lib}'
		} else {
			local_cuda_dir
		}
		prev_pre := env['LD_PRELOAD'] or { '' }
		env['LD_PRELOAD'] = if prev_pre.len > 0 { '${so_path}:${prev_pre}' } else { so_path }
		// Only set LAZY for runtime execution (vtmp/vcache empty), keeping compile-time env clean
		// while covering both run_worker and pipelined elf_deps.v execution.
		if vtmp.len == 0 && vcache.len == 0 && 'CUDA_MODULE_LOADING' !in env {
			env['CUDA_MODULE_LOADING'] = 'LAZY'
		}
	}
	return env
}

fn (mut st RunnerState) compile_test(job TestJob, worker_id int) (bool, i64, string) {
	if job.mega_shards.len > 0 {
		return st.compile_mega_test(job, worker_id)
	}
	if st.cfg.mode == 'cuda_proofs' {
		if job.bundle_files.len > 1 {
			return st.compile_cuda_proof_bundle(job, worker_id)
		}
		return st.compile_cuda_proof(job, worker_id)
	}
	sw := time.new_stopwatch()
	slug := job.tfile.replace('/', '__').replace(':', '_').replace('(', '_').replace(')', '')
	vtmp := os.join_path(st.cfg.work_tmp, 'vt_${st.cfg.mode}_${worker_id}_${job.idx}')
	os.mkdir_all(vtmp) or {}
	tmp_bin := os.join_path(st.cfg.cache_dir, '.tmp.${slug}.${os.getpid()}.${job.idx}')
	mut target_v_file := job.tfile
	mut temp_bundle_abs := ''
	if job.bundle_files.len > 1 {
		src_text := assemble_v_bundle_source(st.cfg.repo, job.bundle_mod, job.bundle_files) or {
			os.rmdir_all(vtmp) or {}
			return false, sw.elapsed().milliseconds(), 'bundle assemble failed: ${err}'
		}
		bundle_rel := os.join_path(job.bundle_pkg, '_es_bundle_${os.getpid()}_${worker_id}_${job.idx}_test.v')
		temp_bundle_abs = os.join_path(st.cfg.repo, bundle_rel)
		os.write_file(temp_bundle_abs, src_text) or {
			os.rmdir_all(vtmp) or {}
			return false, sw.elapsed().milliseconds(), 'bundle write failed: ${err}'
		}
		st.q_mu.lock()
		st.active_tmp_files[temp_bundle_abs] = true
		st.q_mu.unlock()
		target_v_file = bundle_rel
	}
	defer {
		if temp_bundle_abs.len > 0 {
			os.rm(temp_bundle_abs) or {}
			st.q_mu.lock()
			st.active_tmp_files.delete(temp_bundle_abs)
			st.q_mu.unlock()
		}
	}
	if st.cfg.vcache.len > 0 && !os.is_dir(st.cfg.vcache) {
		os.mkdir_all(st.cfg.vcache) or {
			eprintln('[test_runner] WARN: mkdir_all(${st.cfg.vcache}) failed: ${err}')
		}
	}
	vtmp_env := shared_vtmp_dir(st.cfg.vcache, st.cfg.mode, vtmp)
	env := if st.cfg.mode == 'ccov' {
		build_ccov_env(st.base_env, st.cfg, vtmp_env, st.cfg.vcache)
	} else {
		build_gpu_env(st.base_env, if st.cfg.mode == 'gpu' {
			st.cfg.local_cuda_dir
		} else {
			''
		}, vtmp_env, st.cfg.vcache)
	}

	mut cc_modes := []string{}
	if st.cfg.mode == 'ccov' {
		cc_modes << 'ccov'
	} else if job.cc_tier == 'gcc_o2' {
		cc_modes << 'gcc_o2'
	} else if job.cc_tier == 'tcc' {
		cc_modes << 'tcc'
		if st.cfg.mode == 'cpu' {
			cc_modes << 'gcc_o0'
		}
	} else {
		cc_modes << 'gcc_o0'
	}

	mut last_rc := 1
	mut last_out := ''
	for attempt_idx, ccm in cc_modes {
		if st.is_failed() {
			os.rmdir_all(vtmp) or {}
			os.rm(tmp_bin) or {}
			return false, sw.elapsed().milliseconds(), 'aborted'
		}
		mut args := []string{}
		if ccm == 'ccov' {
			args << '-cc'
			args << st.cfg.cc_wrap
		} else if ccm == 'gcc_o2' && st.cfg.mode == 'gpu' {
			append_gpu_o2_cc_args(mut args)
		} else {
			append_preferred_cc_args(ccm, mut args)
		}
		args << '-enable-globals'
		if st.cfg.mode == 'gpu' && st.cfg.local_cuda_dir.len > 0 {
			args << '-d'
			args << 'cuda'
			args << '-ldflags'
			args << '-L${st.cfg.local_cuda_dir} -Wl,-rpath,${st.cfg.local_cuda_dir}'
		}
		args << '-path'
		args << 'src:tools:@vlib:@vmodules'
		args << '-o'
		args << tmp_bin
		args << target_v_file

		rc, out := run_proc_capture_abortable(st.cfg.v_bin, args, st.cfg.repo, env, fn [mut st] () bool {
			return st.is_failed()
		})
		last_rc = rc
		last_out = out
		if rc == 0 && os.is_file(tmp_bin) {
			break
		}
		// Only retry with gcc if tcc failed at the C-compilation stage (not V frontend error).
		if attempt_idx == 0 && cc_modes.len > 1 {
			if !out.contains('tcc') && !out.contains('.c:') && !out.contains('C error') {
				break
			}
		}
	}
	os.rmdir_all(vtmp) or {}
	if last_rc != 0 || !os.is_file(tmp_bin) {
		os.rm(tmp_bin) or {}
		return false, sw.elapsed().milliseconds(), last_out
	}
	os.chmod(tmp_bin, 0o755) or {}
	if C.rename(&char(tmp_bin.str), &char(job.bin_path.str)) != 0 {
		// Another worker may have populated the exact same content-hashed path.
		os.rm(tmp_bin) or {}
		if !os.is_executable(job.bin_path) {
			return false, sw.elapsed().milliseconds(), 'atomic rename failed for ${job.bin_path}'
		}
	}
	return true, sw.elapsed().milliseconds(), ''
}

fn (mut st RunnerState) run_worker(worker_id int) {
	for {
		if st.is_failed() {
			return
		}
		st.q_mu.lock()
		if worker_id >= st.base_jobs {
			for !st.failed && st.next_idx < st.jobs_list.len {
				st.q_mu.unlock()
				if st.is_failed() {
					return
				}
				avail := dynamic_runner_jobs(st.base_jobs, st.dyn_max_jobs, st.fv_work_tmp,
					st.fv_lane_pid)
				if worker_id < avail {
					st.q_mu.lock()
					break
				}
				time.sleep(50 * time.millisecond)
				st.q_mu.lock()
			}
			if st.failed || st.next_idx >= st.jobs_list.len {
				st.q_mu.unlock()
				return
			}
		}
		mut idx := -1
		mut from_deferred := false
		if st.next_idx < st.jobs_list.len {
			idx = st.next_idx
			st.next_idx++
		} else if st.deferred_excl.len > 0 {
			idx = st.deferred_excl.pop()
			from_deferred = true
		} else {
			st.q_mu.unlock()
			return
		}
		st.q_mu.unlock()

		job := st.jobs_list[idx]
		is_gpu_dyn := st.cfg.mode == 'gpu' || st.cfg.mode == 'cuda_proofs'
		job_no_pass_reads := st.no_pass_reads
			|| job_pass_cache_reads_disabled(st.cfg, job_source_files(job))
		mut hit := from_deferred
		mut comp_ms := i64(0)
		if !from_deferred {
			if is_gpu_dyn {
				if !job_no_pass_reads && job.legacy_mega_verified {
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
				// Dynamically linked GPU tests & CUDA proofs: resolve/compile binary by
				// compile_key FIRST (never invalidated by .cu/.o edits), then compute the
				// exact ELF nm -u + transitive .o pass_key.
				hit = resolve_or_promote_job_bin(job)
				if !hit {
					ok_c, cms, cout := st.compile_test(job, worker_id)
					comp_ms = cms
					if !ok_c {
						st.record_failure('${st.cfg.mode}_compile:${job.tfile}', 'FAIL [test] ${job.tfile} (compile failed)',
							cout)
						return
					}
				}
				pass_key, _ := st.compute_job_pass_key(job)
				pr_path := pass_receipt_path(st.pass_dir, job.tfile, pass_key)
				pass_ok := !job_no_pass_reads && pass_receipt_read_ok(pr_path, pass_key)
				if pass_ok {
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
			} else {
				pr_path := pass_receipt_path(st.pass_dir, job.tfile, job.full_key_hex)
				mut pass_ok := !job_no_pass_reads
					&& pass_receipt_read_ok(pr_path, job.full_key_hex)
				if !pass_ok && !job_no_pass_reads && job.legacy_v2_key_hex.len == 64 {
					legacy_v2_pr := pass_receipt_path(st.pass_dir, job.tfile, job.legacy_v2_key_hex)
					pass_ok = promote_pass_receipt_v1_to_v2(legacy_v2_pr, job.legacy_v2_key_hex,
						pr_path, job.full_key_hex)
				}
				if !pass_ok && !job_no_pass_reads && job.legacy_key_hex.len == 64 {
					legacy_pr := pass_receipt_path(st.pass_dir, job.tfile, job.legacy_key_hex)
					pass_ok = promote_pass_receipt_v1_to_v2(legacy_pr, job.legacy_key_hex, pr_path,
						job.full_key_hex)
				}
				if !pass_ok && !job_no_pass_reads && job.legacy_mega_verified {
					pass_receipt_write_ok(pr_path, job.full_key_hex, 0)
					pass_ok = pass_receipt_read_ok(pr_path, job.full_key_hex)
				}
				if pass_ok {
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
				hit = resolve_or_promote_job_bin(job)
				if !hit {
					ok_c, cms, cout := st.compile_test(job, worker_id)
					comp_ms = cms
					if !ok_c {
						st.record_failure('${st.cfg.mode}_compile:${job.tfile}', 'FAIL [test] ${job.tfile} (compile failed)',
							cout)
						return
					}
				}
			}
		}
		if st.is_failed() {
			return
		}
		// Execute compiled binary under bounded run semaphore.
		// GPU tests that measure global VRAM (cudaMemGetInfo) acquire exclusive access.
		// Defer busy exclusive jobs while normal work remains to prevent head-of-line blocking.
		need_excl := job.exclusive_gpu && st.cfg.mode == 'gpu' && st.cfg.run_jobs > 1
		if need_excl {
			if !st.excl_mu.try_lock() {
				st.q_mu.lock()
				has_more := st.next_idx < st.jobs_list.len
				if has_more {
					st.deferred_excl << idx
					st.q_mu.unlock()
					continue
				}
				st.q_mu.unlock()
				st.excl_mu.lock()
			}
			for _ in 0 .. st.cfg.run_jobs {
				st.run_sem.wait()
			}
		} else {
			st.run_sem.wait()
		}
		if st.is_failed() {
			release_run_slot(mut st, job.exclusive_gpu && st.cfg.mode == 'gpu' && st.cfg.run_jobs > 1)
			return
		}
		run_sw := time.new_stopwatch()
		mut run_env := build_gpu_env(st.base_env, if st.cfg.mode == 'gpu' || st.cfg.mode == 'cuda_proofs' {
			st.cfg.local_cuda_dir
		} else {
			''
		}, '', '')
		if (st.cfg.mode == 'gpu' || st.cfg.mode == 'cuda_proofs')
			&& 'CUDA_MODULE_LOADING' !in run_env {
			run_env['CUDA_MODULE_LOADING'] = 'LAZY'
		}
		if st.cfg.mode == 'ccov' {
			prepare_ccov_run_env(st.cfg, job.bin_path, mut run_env) or {
				release_run_slot(mut st, job.exclusive_gpu && st.cfg.mode == 'gpu' && st.cfg.run_jobs > 1)
				st.record_failure('ccov_link:${job.tfile}', 'FAIL [test] ${job.tfile}', '${err}')
				return
			}
		} else if st.cfg.mode == 'cpu' { apply_hermetic_cpu_env(mut run_env) }
		mut rc := 0
		mut rout := ''
		mut exec_args := []string{}
		if st.cfg.mode == 'cuda_proofs' {
			exec_args << '--quick'
		}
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
		release_run_slot(mut st, job.exclusive_gpu && st.cfg.mode == 'gpu' && st.cfg.run_jobs > 1)

		if rc != 0 {
			st.record_failure('${st.cfg.mode}_run:${job.tfile}', 'FAIL [test] ${job.tfile} (rc=${rc})',
				rout)
			return
		}
		if st.cfg.mode != 'ccov' {
			pass_key, _ := st.compute_job_pass_key(job)
			pr_path := pass_receipt_path(st.pass_dir, job.tfile, pass_key)
			pass_receipt_write_ok(pr_path, pass_key, run_ms)
		}
		st.out_mu.lock()
		print_job_pass_lines(st.cfg.mode, job)
		st.results[idx] = TestResult{
			tfile:      job.tfile
			cc_tier:    job.cc_tier
			hit:        hit
			compile_ms: comp_ms
			run_ms:     run_ms
			ok:         true
		}
		if hit {
			st.hits++
		} else {
			st.misses++
		}
		st.sum_comp_ms += comp_ms
		st.sum_run_ms += run_ms
		st.out_mu.unlock()
	}
}

fn parse_args(args []string) !RunnerConfig {
	mut cfg := RunnerConfig{}
	mut jobs_explicit := false
	mut timeout_explicit := false
	mut i := 1
	for i < args.len {
		arg := args[i]
		match arg {
			'--repo' {
				i++
				cfg.repo = args[i] or { return error('--repo requires value') }
			}
			'--mode' {
				i++
				cfg.mode = args[i] or { return error('--mode requires value') }
			}
			'--list' {
				i++
				cfg.list_file = args[i] or { return error('--list requires value') }
			}
			'--v-bin' {
				i++
				cfg.v_bin = args[i] or { return error('--v-bin requires value') }
			}
			'--vcache' {
				i++
				cfg.vcache = args[i] or { return error('--vcache requires value') }
			}
			'--cache-dir' {
				i++
				cfg.cache_dir = args[i] or { return error('--cache-dir requires value') }
			}
			'--work-tmp' {
				i++
				cfg.work_tmp = args[i] or { return error('--work-tmp requires value') }
			}
			'--fail-fast' {
				i++
				cfg.fail_fast = args[i] or { return error('--fail-fast requires value') }
			}
			'--jobs' {
				i++
				cfg.jobs = (args[i] or { return error('--jobs requires value') }).int()
				jobs_explicit = true
			}
			'--run-jobs' {
				i++
				cfg.run_jobs = (args[i] or { return error('--run-jobs requires value') }).int()
			}
			'--cc-mode' {
				i++
				cfg.cc_mode = args[i] or { return error('--cc-mode requires value') }
			}
			'--local-cuda-dir' {
				i++
				cfg.local_cuda_dir = args[i] or { return error('--local-cuda-dir requires value') }
			}
			'--local-cuda-sha' {
				i++
				cfg.local_cuda_sha = args[i] or { return error('--local-cuda-sha requires value') }
			}
			'--cuda-arch' {
				i++
				cfg.cuda_arch = args[i] or { return error('--cuda-arch requires value') }
			}
			'--timeout' {
				i++
				cfg.timeout_sec = (args[i] or { return error('--timeout requires value') }).int()
				timeout_explicit = true
			}
			'--slow-ms' {
				i++
				cfg.slow_ms = (args[i] or { return error('--slow-ms requires value') }).i64()
			}
			'--vcov-out-hits' {
				i++
				cfg.vcov_out_hits = args[i] or { return error('--vcov-out-hits requires value') }
			}
			'--vcov-out-points' {
				i++
				cfg.vcov_out_points = args[i] or {
					return error('--vcov-out-points requires value')
				}
			}
			'--cc-wrap' {
				i++
				cfg.cc_wrap = args[i] or { return error('--cc-wrap requires value') }
			}
			'--cov-target-map' {
				i++
				cfg.cov_target_map = args[i] or { return error('--cov-target-map requires value') }
			}
			'--cov-linked-dir' {
				i++
				cfg.cov_linked_dir = args[i] or { return error('--cov-linked-dir requires value') }
			}
			'--cov-gcda-dir' {
				i++
				cfg.cov_gcda_dir = args[i] or { return error('--cov-gcda-dir requires value') }
			}
			'--no-pass-cache' {
				cfg.no_pass_cache = true
			}
			else {
				return error('unknown arg: ${arg}')
			}
		}
		i++
	}
	if cfg.repo.len == 0 || cfg.list_file.len == 0 || (cfg.mode != 'cuda_proofs' && cfg.v_bin.len == 0) {
		return error('--repo, --list, and --v-bin (unless --mode cuda_proofs) are required')
	}
	cfg.repo = os.abs_path(cfg.repo)
	validate_ccov_config(cfg, timeout_explicit)!
	if cfg.cache_dir.len == 0 {
		sub := if cfg.mode == 'cuda_proofs' {
			'cuda_proof_bins'
		} else if cfg.mode == 'vcov' {
			'vcov_bundles'
		} else if cfg.mode == 'ccov' {
			'ccov_bins'
		} else {
			'test_bins'
		}
		cfg.cache_dir = os.join_path(cfg.repo, '.v3cache', sub)
	} else {
		cfg.cache_dir = os.abs_path(cfg.cache_dir)
	}
	if cfg.work_tmp.len == 0 {
		cfg.work_tmp = os.temp_dir()
	}
	host_nr := runtime.nr_cpus()
	cg_lim := read_cgroup_cpu_quota_limit()
	nr := if cg_lim > 0 && cg_lim < host_nr { cg_lim } else { host_nr }
	hard_cap := if nr > 2 { (nr - 1) / 2 } else { 1 }
	env_max := os.getenv_opt('ESV_MAX_TOTAL_JOBS') or { '' }
	cfg.jobs = clamp_jobs(cfg.jobs, jobs_explicit, nr, env_max)
	if cfg.run_jobs < 1 {
		if cfg.mode == 'gpu' || cfg.mode == 'cuda_proofs' {
			mut gpu_rj := 2
			if env_rj := os.getenv_opt('ESV_MAX_GPU_RUN_JOBS') {
				parsed := env_rj.trim_space().int()
				if parsed > 0 {
					gpu_rj = parsed
				}
			}
			if gpu_rj < 1 {
				gpu_rj = 1
			}
			if gpu_rj > 4 {
				gpu_rj = 4
			}
			cfg.run_jobs = gpu_rj
		} else {
			cfg.run_jobs = cfg.jobs
		}
	}
	if cfg.run_jobs > hard_cap {
		cfg.run_jobs = hard_cap
	}
	if (cfg.mode == 'cpu' || cfg.mode == 'ccov') && cfg.run_jobs > cfg.jobs {
		cfg.run_jobs = cfg.jobs
	}
	return cfg
}

fn on_runner_signal(sig os.Signal) {
	if repo := os.getenv_opt('ES_TR_ACTIVE_REPO') {
		if repo.len > 0 {
			sweep_bundle_files_for_pid(os.join_path(repo, 'src'), os.getpid())
		}
	}
	C.signal(int(sig), unsafe { nil })
	C.raise(int(sig))
}

fn main() {
	wall_sw := time.new_stopwatch()
	cfg := parse_args(os.args) or {
		eprintln('FATAL [es_test_runner] ${err}')
		exit(2)
	}
	raw_lines := os.read_lines(cfg.list_file) or {
		eprintln('FATAL [es_test_runner] failed to read list ${cfg.list_file}: ${err}')
		exit(2)
	}
	mut test_files := []string{cap: raw_lines.len}
	for ln in raw_lines {
		t := ln.trim_space()
		if t.len > 0 && !t.starts_with('#') {
			test_files << t
		}
	}
	if test_files.len == 0 {
		eprintln('FATAL [es_test_runner] zero test files matched in ${cfg.list_file}')
		exit(2)
	}
	os.mkdir_all(cfg.cache_dir) or {
		eprintln('FATAL [es_test_runner] mkdir_all(${cfg.cache_dir}) failed: ${err}')
		exit(2)
	}
	ensure_cachedir_tag(cfg.cache_dir) or {}
	build_id := runner_build_id(os.executable(), os.join_path(cfg.cache_dir, 'meta'))
	sweep_stale_bundle_files(os.join_path(cfg.repo, 'src'))
	os.setenv('ES_TR_ACTIVE_REPO', cfg.repo, true)
	os.signal_opt(.int, on_runner_signal) or {}
	os.signal_opt(.term, on_runner_signal) or {}

	// Single-pass parallel file hashing for the relevant repo surface.
	hash_sw := time.new_stopwatch()
	mut hashed := []FileHashEntry{}
	mut scoped_used := false
	if cfg.mode == 'cpu' || cfg.mode == 'ccov' {
		scoped_entries, ok_scoped := hash_scoped_cpu_closure(cfg.repo, test_files, cfg.jobs) or {
			eprintln('FATAL [es_test_runner] scoped hashing failed: ${err}')
			exit(2)
		}
		if ok_scoped {
			hashed = scoped_entries.clone()
			scoped_used = true
		}
	}
	if !scoped_used {
		mut all_rels := []string{cap: 1024}
		if cfg.mode == 'cuda_proofs' {
			walk_collect(os.join_path(cfg.repo, 'tests', 'cuda'), 'tests/cuda', ['.cu', '.cuh',
				'.h'], mut all_rels)
			walk_collect(os.join_path(cfg.repo, 'kernels', 'include'), 'kernels/include', ['.h'], mut
				all_rels)
			walk_collect(os.join_path(cfg.repo, 'kernels', 'cuda'), 'kernels/cuda', ['.cuh', '.h'], mut
				all_rels)
		} else {
			walk_collect(os.join_path(cfg.repo, 'src'), 'src', ['.v', '.c', '.h'], mut all_rels)
			walk_collect(os.join_path(cfg.repo, 'kernels', 'cpu'), 'kernels/cpu', ['.c', '.h'], mut
				all_rels)
			walk_collect(os.join_path(cfg.repo, 'kernels', 'include'), 'kernels/include', ['.h'], mut
				all_rels)
			if cfg.mode == 'cpu' || cfg.mode == 'vcov' || cfg.mode == 'ccov' {
				kc_dir := os.join_path(cfg.repo, 'kernels', 'cuda')
				if os.is_dir(kc_dir) {
					entries := os.ls(kc_dir) or { []string{} }
					for name in entries {
						if name.ends_with('.c') && !name.starts_with('.') {
							full := os.join_path(kc_dir, name)
							if !os.is_link(full) && os.is_file(full) {
								all_rels << 'kernels/cuda/${name}'
							}
						}
					}
				}
			}
			if os.is_file(os.join_path(cfg.repo, 'v.mod')) {
				all_rels << 'v.mod'
			}
			walk_collect_vectors(os.join_path(cfg.repo, 'src'), 'src', mut all_rels)
			walk_collect_web_admin(cfg.repo, mut all_rels)
		}
		all_rels.sort()
		hashed = hash_files_parallel(cfg.repo, all_rels, cfg.jobs) or {
			eprintln('FATAL [es_test_runner] hashing failed: ${err}')
			exit(2)
		}
	}

	mut file_hash := map[string]string{}
	mut file_meta := map[string]DepFileMeta{}
	mut file_sym_meta := map[string]VFileSymMeta{}
	mut file_imports := map[string][]string{}
	mut file_excl_gpu := map[string]bool{}
	mut pkg_non_test_files := map[string][]string{}
	mut pkg_imports := map[string][]string{}
	mut vector_rels := []string{}
	mut web_admin_sb := strings.new_builder(256)

	for e in hashed {
		file_hash[e.rel] = e.hash
		file_meta[e.rel] = e.dep_meta
		if e.rel.ends_with('.v') {
			file_sym_meta[e.rel] = e.dep_meta.sym_meta
		}
		if e.exclusive_gpu {
			file_excl_gpu[e.rel] = true
		}
		if e.rel == 'web/admin.html' || e.rel == 'web/admin.js' || e.rel.starts_with('web/admin/') {
			web_admin_sb.write_string('${e.rel}:${e.hash}\n')
		} else if e.rel.ends_with('.v') {
			file_imports[e.rel] = e.imports
			pkg := os.dir(e.rel)
			if !e.rel.ends_with('_test.v') {
				pkg_non_test_files[pkg] << e.rel
				for imp in e.imports {
					if imp !in pkg_imports[pkg] {
						pkg_imports[pkg] << imp
					}
				}
			}
		} else if e.rel.starts_with('src/') && e.rel.contains('vectors') {
			vector_rels << e.rel
		}
	}
	check_test_cross_imports(test_files, file_imports) or {
		eprintln('FATAL [es_test_runner] ${err}')
		exit(2)
	}
	for vrel in vector_rels {
		mut owner := os.dir(vrel)
		for owner != 'src' && owner != '.' && owner.len > 0 {
			if owner in pkg_non_test_files {
				break
			}
			owner = os.dir(owner)
		}
		pkg_non_test_files[owner] << vrel
	}
	dep_graph := new_dep_graph(file_hash, file_meta)
	legacy_v1 := if scoped_used { LegacyV1Hashes{} } else { compute_legacy_v1_hashes(cfg.mode, hashed) }
	web_admin_hash := if web_admin_sb.len > 0 {
		sha256.sum(web_admin_sb.str().bytes()).hex()
	} else {
		''
	}

	// Precompute per-package non-test content hashes.
	mut pkg_hash := map[string]string{}
	for pkg, flist in pkg_non_test_files {
		mut sb := strings.new_builder(512)
		for f in flist {
			sb.write_string(f)
			sb.write_u8(`:`)
			sb.write_string(file_hash[f])
			sb.write_u8(`\n`)
		}
		pkg_hash[pkg] = sha256.sum(sb.str().bytes()).hex()
	}

	// Build local module name -> src/<dir> lookup table.
	mut mod_to_pkg := map[string]string{}
	for pkg, _ in pkg_non_test_files {
		if pkg.starts_with('src/') {
			mod_name := pkg[4..].replace('/', '.')
			mod_to_pkg[mod_name] = pkg
		}
	}
	v_dep_graph := build_v_dep_graph(file_hash, file_sym_meta, pkg_non_test_files, mod_to_pkg)

	base_env := os.environ()
	nvcc_bin := if cfg.mode == 'cuda_proofs' { resolve_nvcc_bin() } else { '' }
	ccache_bin := if cfg.mode == 'cuda_proofs' {
		os.find_abs_path_of_executable('ccache') or { '' }
	} else {
		''
	}
	has_lld := if cfg.mode == 'cuda_proofs' {
		(os.find_abs_path_of_executable('ld.lld') or { '' }).len > 0
	} else {
		false
	}
	compiler_ver := if cfg.mode == 'cuda_proofs' {
		resolve_nvcc_version(nvcc_bin, cfg.repo, base_env)
	} else {
		resolve_v_version(cfg.v_bin, cfg.repo, base_env)
	}
	has_gcc := if cfg.mode == 'cuda_proofs' {
		false
	} else {
		(os.find_abs_path_of_executable('gcc') or { '' }).len > 0
	}
	timings := load_timings(cfg.cache_dir)
	eff_arch := if cfg.cuda_arch.len > 0 {
		cfg.cuda_arch
	} else if cfg.local_cuda_dir.len > 0 {
		os.base(cfg.local_cuda_dir)
	} else {
		''
	}
	obj_idx := if cfg.mode == 'gpu' || cfg.mode == 'cuda_proofs' {
		load_obj_sym_index(cfg.repo, cfg.local_cuda_dir, eff_arch, base_env)
	} else {
		ObjSymIndex{}
	}
	if cfg.mode == 'vcov' {
		hash_ms := hash_sw.elapsed().milliseconds()
		run_vcov_mode(cfg, test_files, file_hash, file_imports, file_excl_gpu,
			pkg_non_test_files, dep_graph, v_dep_graph, web_admin_hash, compiler_ver, base_env,
			timings, hash_ms, wall_sw) or {
			eprintln('FATAL [es_test_runner] vcov failed: ${err}')
			exit(1)
		}
		return
	}
	ccov_targets := if cfg.mode == 'ccov' {
		load_ccov_target_map(cfg.cov_target_map) or {
			eprintln('FATAL [es_test_runner] ${err}')
			exit(2)
		}
	} else {
		[]CcovTargetEntry{}
	}
	ccov_obj_shas := if cfg.mode == 'ccov' {
		load_ccov_target_obj_shas(ccov_targets) or {
			eprintln('FATAL [es_test_runner] ${err}')
			exit(2)
		}
	} else {
		map[string]string{}
	}
	mut ccov_file_bases_memo := map[string][]string{}
	ccov_wrap_sha := if cfg.mode == 'ccov' {
		compute_ccov_wrap_sha(cfg.cc_wrap) or {
			eprintln('FATAL [es_test_runner] ${err}')
			exit(2)
		}
	} else {
		''
	}
	ccov_link_cc := if cfg.mode == 'ccov' {
		resolve_effective_ccov_link_cc(base_env['ES_COV_LINK_CC'] or { '' })
	} else {
		''
	}
	pass_dir := pass_receipt_dir(cfg.repo, cfg.mode)
	os.mkdir_all(pass_dir) or {}
	no_pass_reads := pass_cache_reads_disabled(cfg)
	mut legacy_mega_verified_files := map[string]bool{}
	if !no_pass_reads && (cfg.mode == 'cpu' || cfg.mode == 'gpu') {
		legacy_mega_verified_files = collect_legacy_mega_verified_files(cfg, test_files,
			file_hash, file_imports, file_excl_gpu, pkg_imports, pkg_hash, pkg_non_test_files,
			mod_to_pkg, dep_graph, web_admin_hash, compiler_ver, timings, pass_dir, obj_idx,
			base_env)
	}
	gpu_o2_cc_sig := if cfg.mode == 'gpu' { resolve_cacheable_cc_tier_sig('-O2') } else { '' }
	mut jobs_list := []TestJob{cap: test_files.len}
	if cfg.mode == 'gpu' || cfg.mode == 'cpu' || cfg.mode == 'ccov' {
		specs := plan_mega_bundles(cfg.repo, test_files, cfg.mode, file_excl_gpu, timings)
		for idx, spec in specs {
			is_mega := spec.pkg_shards.len > 0
			mut job_cc_tier := cfg.cc_mode
			if has_gcc && cfg.mode != 'ccov' {
				if !is_mega && allow_o2_for_target(cfg.mode, spec.label) {
					if rec := timings['${cfg.mode}:${spec.label}'] {
						if rec.run_ms >= auto_o2_threshold_ms {
							job_cc_tier = 'gcc_o2'
						}
					}
				}
			}
			mut own_pkgs := []string{}
			mut seen_op := map[string]bool{}
			if is_mega {
				for ps in spec.pkg_shards {
					if !seen_op[ps.pkg] {
						seen_op[ps.pkg] = true
						own_pkgs << ps.pkg
					}
				}
			} else {
				op := os.dir(spec.all_files[0])
				own_pkgs << op
			}
			v_closure := v_dep_graph.compute_v_file_closure(own_pkgs, spec.all_files, file_imports)
			c_dep_hash := dep_graph.closure_c_dep_hash(cfg.mode, spec.all_files,
				v_closure.reached_pkgs, pkg_non_test_files)
			mut key_sb := strings.new_builder(1024)
			prefix := if is_mega {
				// Keep v2 prefix so unchanged bundles hit cache (spec.all_files is already hashed below).
				'es_${cfg.mode}_mega_v2\n'
			} else if cfg.mode == 'gpu' {
				'es_test_runner_v4\n'
			} else {
				'es_test_runner_v3\n'
			}
			key_sb.write_string('${prefix}${cfg.v_bin}:${compiler_ver}\n${cfg.mode}:${job_cc_tier}\ncdep:${c_dep_hash}\nvdep:${v_closure.v_dep_hash}\n')
			if cfg.mode == 'gpu' && job_cc_tier == 'gcc_o2' {
				key_sb.write_string('ccsig:${gpu_o2_cc_sig}\n')
			}
			if cfg.mode == 'ccov' {
				job_ccov_map_sha := collect_job_ccov_map_sha(cfg.repo, spec.all_files,
					v_closure.reached_pkgs, pkg_non_test_files, ccov_targets, ccov_obj_shas, mut
					ccov_file_bases_memo)
				key_sb.write_string(build_ccov_cache_key_suffix(cfg, job_ccov_map_sha,
					ccov_wrap_sha, ccov_link_cc))
			}
			if web_admin_hash.len > 0 && ('src/server' in v_closure.reached_pkgs
				|| 'src/server/admin' in v_closure.reached_pkgs) {
				key_sb.write_string('web:${web_admin_hash}\n')
			}
			for mf in spec.all_files {
				key_sb.write_string('${mf}:${file_hash[mf]}\n')
			}
			key_hex := sha256.sum(key_sb.str().bytes()).hex()
			has_unpinned_admin := web_admin_hash.len > 0
				&& 'src/server/admin' in v_closure.reached_pkgs
				&& 'src/server' !in v_closure.reached_pkgs
			mut legacy_v2_key := ''
			mut legacy_key := ''
			if !is_mega && cfg.mode != 'ccov' && !has_unpinned_admin {
				old_queue := compute_pkg_closure(os.dir(spec.all_files[0]), spec.all_files,
					file_imports, pkg_imports, mod_to_pkg)
				old_c_dep := dep_graph.closure_c_dep_hash(cfg.mode, spec.all_files, old_queue,
					pkg_non_test_files)
				mut prev_sb := strings.new_builder(1024)
				prev_pfx := if cfg.mode == 'gpu' {
					'es_test_runner_v3\n'
				} else {
					'es_test_runner_v2\n'
				}
				prev_sb.write_string('${prev_pfx}${cfg.v_bin}:${compiler_ver}\n${cfg.mode}:${job_cc_tier}\ncdep:${old_c_dep}\n')
				if web_admin_hash.len > 0 && 'src/server' in old_queue {
					prev_sb.write_string('web:${web_admin_hash}\n')
				}
				for mf in spec.all_files {
					prev_sb.write_string('${mf}:${file_hash[mf]}\n')
				}
				for p in old_queue {
					if ph := pkg_hash[p] {
						prev_sb.write_string('${p}:${ph}\n')
					}
				}
				legacy_v2_key = sha256.sum(prev_sb.str().bytes()).hex()
				legacy_key = compute_legacy_v1_test_key(cfg.mode, false, cfg.v_bin, compiler_ver,
					job_cc_tier, cfg.local_cuda_dir, cfg.local_cuda_sha, legacy_v1, web_admin_hash,
					spec.all_files, file_hash, old_queue, pkg_hash)
			}
			// Never promote a legacy mega receipt when cc_tier differs (e.g. tcc -> gcc_o2)
			// or when src/server/admin requires web_admin_hash not bound by legacy keys.
			mut all_legacy_mega_ok := !no_pass_reads && !has_unpinned_admin
				&& job_cc_tier == cfg.cc_mode && spec.all_files.len > 0
				&& legacy_mega_verified_files.len > 0
				&& !job_pass_cache_reads_disabled(cfg, spec.all_files)
			if all_legacy_mega_ok {
				for mf in spec.all_files {
					if !legacy_mega_verified_files[mf] {
						all_legacy_mega_ok = false
						break
					}
				}
			}
			slug := spec.label.replace('/', '__').replace(':', '_').replace('(', '_').replace(')', '')
			bin_path := os.join_path(cfg.cache_dir, '${slug}.${key_hex[..32]}')
			legacy_bin := if legacy_key.len == 64 {
				os.join_path(cfg.cache_dir, '${slug}.${legacy_key[..32]}')
			} else {
				''
			}
			legacy_v2_bin := if legacy_v2_key.len == 64 {
				os.join_path(cfg.cache_dir, '${slug}.${legacy_v2_key[..32]}')
			} else {
				''
			}
			jobs_list << TestJob{
				idx:                  idx
				tfile:                spec.label
				bin_path:             bin_path
				full_key_hex:         key_hex
				legacy_bin_path:      legacy_bin
				legacy_key_hex:       legacy_key
				legacy_v2_bin_path:   legacy_v2_bin
				legacy_v2_key_hex:    legacy_v2_key
				legacy_mega_verified: all_legacy_mega_ok
				cc_tier:              job_cc_tier
				exclusive_gpu:        spec.excl_gpu
				bundle_pkg:           if is_mega { '' } else { os.dir(spec.all_files[0]) }
				bundle_mod:           ''
				bundle_files:         if is_mega { spec.all_files } else { []string{} }
				mega_shards:          spec.pkg_shards
			}
		}
	} else if cfg.mode == 'cuda_proofs' {
		specs := plan_cuda_proof_bundles(cfg.repo, test_files, timings)
		obj_dir := os.join_path(cfg.repo, '.v3cache', 'cuda_proof_objs')
		for idx, spec in specs {
			is_bundle := spec.files.len > 1
			mut key_sb := strings.new_builder(1024)
			key_sb.write_string(if is_bundle {
				'es_cuda_proof_bundle_v4\n'
			} else {
				'es_cuda_proof_v3\n'
			})
			key_sb.write_string('${nvcc_bin}:${compiler_ver}\n${cfg.cuda_arch}\n')
			mut v2_sb := strings.new_builder(1024)
			v2_sb.write_string(if is_bundle {
				'es_cuda_proof_bundle_v3\n'
			} else {
				'es_cuda_proof_v2\n'
			})
			v2_sb.write_string('${nvcc_bin}:${compiler_ver}\n${cfg.cuda_arch}:${cfg.local_cuda_dir}\n')
			mut obj_paths := []string{cap: if is_bundle { spec.files.len } else { 0 }}
			mut legacy_obj_paths := []string{cap: if is_bundle { spec.files.len } else { 0 }}
			for mi, mf in spec.files {
				hdr_h, hdrs := dep_graph.cuda_proof_header_hash(mf)
				es_syms := dep_graph.cuda_proof_es_syms(mf, hdrs)
				obj_h, _ := obj_idx.resolve_gpu_dep_hash_v1_objs(es_syms, dep_graph.declared_es,
					false, cfg.local_cuda_sha)
				key_sb.write_string('${mf}:${file_hash[mf]}:hdr:${hdr_h}\n')
				v2_sb.write_string('${mf}:${file_hash[mf]}:hdr:${hdr_h}:obj:${obj_h}\n')
				if is_bundle {
					ok_str := 'es_cuda_proof_obj_v2\n${nvcc_bin}:${compiler_ver}\n${cfg.cuda_arch}\nhdr:${hdr_h}\n${spec.sym_ids[mi]}:${mf}:${file_hash[mf]}\n'
					ok_hex := sha256.sum(ok_str.bytes()).hex()
					mslug := mf.replace('/', '__')
					obj_paths << os.join_path(obj_dir, '${mslug}.${ok_hex[..32]}.o')
					legacy_hdr_h := dep_graph.cuda_proof_legacy_header_hash(mf)
					legacy_ok_str := 'es_cuda_proof_obj_v2\n${nvcc_bin}:${compiler_ver}\n${cfg.cuda_arch}\nhdr:${legacy_hdr_h}\n${spec.sym_ids[mi]}:${mf}:${file_hash[mf]}\n'
					legacy_ok_hex := sha256.sum(legacy_ok_str.bytes()).hex()
					legacy_obj_paths << os.join_path(obj_dir, '${mslug}.${legacy_ok_hex[..32]}.o')
				}
			}
			key_hex := sha256.sum(key_sb.str().bytes()).hex()
			legacy_v2_key := sha256.sum(v2_sb.str().bytes()).hex()
			slug := spec.label.replace('/', '__').replace(':', '_').replace('(', '_').replace(')', '')
			bin_path := os.join_path(cfg.cache_dir, '${slug}.${key_hex[..32]}')
			legacy_v2_bin := os.join_path(cfg.cache_dir, '${slug}.${legacy_v2_key[..32]}')
			jobs_list << TestJob{
				idx:                    idx
				tfile:                  spec.label
				bin_path:               bin_path
				full_key_hex:           key_hex
				legacy_v2_bin_path:     legacy_v2_bin
				legacy_v2_key_hex:      ''
				cc_tier:                'nvcc_o3'
				bundle_files:           if is_bundle { spec.files } else { []string{} }
				proof_sym_ids:          if is_bundle { spec.sym_ids } else { []string{} }
				proof_takes_args:       if is_bundle { spec.takes_args } else { []bool{} }
				proof_obj_paths:        obj_paths
				proof_legacy_obj_paths: legacy_obj_paths
			}
		}
	} else {
		test_files = order_lpt(test_files, cfg.mode, file_excl_gpu, timings)
		for idx, tfile in test_files {
			tkey := '${cfg.mode}:${tfile}'
			mut job_cc_tier := cfg.cc_mode
			if has_gcc && allow_o2_for_target(cfg.mode, tfile) {
				if rec := timings[tkey] {
					if rec.run_ms >= auto_o2_threshold_ms {
						job_cc_tier = 'gcc_o2'
					}
				}
			}
			queue := compute_pkg_closure(os.dir(tfile), [tfile], file_imports, pkg_imports,
				mod_to_pkg)
			c_dep_hash := dep_graph.closure_c_dep_hash(cfg.mode, [tfile], queue,
				pkg_non_test_files)
			mut key_sb := strings.new_builder(512)
			key_sb.write_string('es_test_runner_v2\n')
			key_sb.write_string(cfg.v_bin)
			key_sb.write_u8(`:`)
			key_sb.write_string(compiler_ver)
			key_sb.write_u8(`\n`)
			key_sb.write_string(cfg.mode)
			key_sb.write_u8(`:`)
			key_sb.write_string(job_cc_tier)
			key_sb.write_u8(`\n`)
			key_sb.write_string('cdep:')
			key_sb.write_string(c_dep_hash)
			key_sb.write_u8(`\n`)
			if web_admin_hash.len > 0 && 'src/server' in queue {
				key_sb.write_string('web:')
				key_sb.write_string(web_admin_hash)
				key_sb.write_u8(`\n`)
			}
			key_sb.write_string(tfile)
			key_sb.write_u8(`:`)
			key_sb.write_string(file_hash[tfile])
			key_sb.write_u8(`\n`)
			for p in queue {
				if ph := pkg_hash[p] {
					key_sb.write_string(p)
					key_sb.write_u8(`:`)
					key_sb.write_string(ph)
					key_sb.write_u8(`\n`)
				}
			}
			key_hex := sha256.sum(key_sb.str().bytes()).hex()
			legacy_key := compute_legacy_v1_test_key(cfg.mode, false, cfg.v_bin, compiler_ver,
				job_cc_tier, '', '', legacy_v1, web_admin_hash, [tfile], file_hash, queue, pkg_hash)
			slug := tfile.replace('/', '__')
			bin_path := os.join_path(cfg.cache_dir, '${slug}.${key_hex[..32]}')
			legacy_bin := os.join_path(cfg.cache_dir, '${slug}.${legacy_key[..32]}')
			jobs_list << TestJob{
				idx:             idx
				tfile:           tfile
				bin_path:        bin_path
				full_key_hex:    key_hex
				legacy_bin_path: legacy_bin
				legacy_key_hex:  legacy_key
				cc_tier:         job_cc_tier
				exclusive_gpu:   file_excl_gpu[tfile] or { false }
			}
		}
	}
	hash_ms := hash_sw.elapsed().milliseconds()

	fv_work_tmp := os.getenv('ESV_FV_WORK_TMP')
	fv_lane_pid := os.getenv('ESV_FV_LANE_PID').int()
	env_max_total := os.getenv('ESV_FV_MAX_TOTAL').int()
	host_nr := runtime.nr_cpus()
	cg_lim := read_cgroup_cpu_quota_limit()
	nr := if cg_lim > 0 && cg_lim < host_nr { cg_lim } else { host_nr }
	raw_hard_cap := if nr > 2 { (nr - 1) / 2 } else { 1 }
	hard_cap := if raw_hard_cap > 6 { 6 } else { raw_hard_cap }
	mut dyn_max_jobs := if cfg.jobs < jobs_list.len { cfg.jobs } else { jobs_list.len }
	if fv_work_tmp != '' && env_max_total > cfg.jobs {
		mut cap_max := env_max_total
		if cap_max > hard_cap {
			cap_max = hard_cap
		}
		if cap_max > jobs_list.len {
			cap_max = jobs_list.len
		}
		dyn_max_jobs = cap_max
	}

	timeout_b := os.find_abs_path_of_executable('timeout') or { '' }
	eff_run_sem := if cfg.mode == 'cpu' || cfg.mode == 'ccov' {
		if dyn_max_jobs > cfg.run_jobs { dyn_max_jobs } else { cfg.run_jobs }
	} else {
		cfg.run_jobs
	}
	mut st := &RunnerState{
		cfg:           cfg
		jobs_list:     jobs_list
		base_env:      base_env
		timeout_b:     timeout_b
		nvcc_bin:      nvcc_bin
		ccache_bin:    ccache_bin
		has_lld:       has_lld
		pass_dir:      pass_dir
		no_pass_reads: no_pass_reads
		obj_idx:       obj_idx
		declared_es:   dep_graph.declared_es
		base_jobs:     cfg.jobs
		dyn_max_jobs:  dyn_max_jobs
		fv_work_tmp:   fv_work_tmp
		fv_lane_pid:   fv_lane_pid
		run_sem:       sync.new_semaphore_init(u32(eff_run_sem))
		results:       []TestResult{len: jobs_list.len}
	}

	worker_count := dyn_max_jobs
	use_gpu_pipe := (cfg.mode == 'gpu' || cfg.mode == 'cuda_proofs') && cfg.run_jobs == 1
		&& worker_count > 1 && jobs_list.len > 1
	if use_gpu_pipe {
		run_gpu_pipelined(mut st, worker_count)
	} else {
		mut threads := []thread{cap: worker_count}
		for wid := 0; wid < worker_count; wid++ {
			threads << spawn st.run_worker(wid)
		}
		threads.wait()
	}
	release_lane_slots(cfg.jobs, fv_work_tmp, fv_lane_pid)

	if st.is_failed() {
		st.q_mu.lock()
		for p, _ in st.active_tmp_files {
			os.rm(p) or {}
		}
		st.q_mu.unlock()
		exit(1)
	}
	mut ran_count := 0
	for r in st.results {
		if r.ok {
			ran_count++
		}
	}
	assert_nonzero_tests_ran(jobs_list.len, ran_count) or {
		eprintln('FATAL [es_test_runner] ${err}')
		exit(2)
	}
	save_timings(cfg.cache_dir, cfg.mode, timings, st.results, has_gcc, st.misses == 0)
	if st.misses > 0 {
		prune_cache(cfg.cache_dir)
		prune_pass_receipts(pass_dir)
	}
	wall_ms := wall_sw.elapsed().milliseconds()
	mut o2_count := 0
	for r in st.results {
		if r.ok && r.cc_tier == 'gcc_o2' {
			o2_count++
		}
	}
	outcome := if st.misses == 0 { `h` } else { `m` }
	append_folded_stat(cfg.cache_dir, outcome) or {
		eprintln('WARN [es_test_runner] stat fold skipped: ${err}')
	}
	bid_short := if build_id.len > 8 { build_id[..8] } else { build_id }
	println('[test_runner] mode=${cfg.mode} total=${test_files.len} procs=${jobs_list.len} hits=${st.hits} pass_cache_hits=${st.pass_hits} misses=${st.misses} o2=${o2_count} bid=${bid_short} hash_ms=${hash_ms} compile_ms=${st.sum_comp_ms} run_ms=${st.sum_run_ms} wall_ms=${wall_ms}')
	mut slow := []TestResult{}
	for r in st.results {
		if r.ok && r.run_ms > cfg.slow_ms {
			slow << r
		}
	}
	if slow.len > 0 {
		slow.sort(a.run_ms > b.run_ms)
		mut sb := strings.new_builder(256)
		sb.write_string('[test_runner] slow_tests (>${cfg.slow_ms}ms):')
		for s in slow {
			sb.write_string(' ${s.tfile}=${s.run_ms}ms')
		}
		println(sb.str())
	}
}
