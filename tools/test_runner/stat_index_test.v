// Scope: Unit and sabotage tests for persistent stat_index.tsv caching with
// 2s racily-clean guard, durable atomic write with fsync, exclusive flock
// serialization, zero-test-ran guard, and *_test.v cross-import ban.
module main

import os
import sync
import time

fn test_stat_index_2s_guard_and_persistence() {
	dir := os.join_path(os.temp_dir(), 'es_tr_statidx_${os.getpid()}')
	if os.exists(dir) {
		os.rmdir_all(dir) or { panic(err) }
	}
	os.mkdir_all(dir) or { assert false }
	defer {
		if os.exists(dir) {
			os.rmdir_all(dir) or { panic(err) }
		}
	}
	f := os.join_path(dir, 'sample.v')
	os.write_file(f, 'module sample\nfn a() int { return 1 }\n') or { assert false }
	now_ns := time.now().unix_nano()

	// Within 2s racily-clean window: must NOT produce settled stat_sig or cache hit.
	assert settled_stat_sig_2s(f, now_ns) == ''
	h1, e1, hit1 := lookup_or_hash_with_stat_index(f, now_ns, map[string]StatIndexEntry{}) or {
		assert false, 'lookup failed: ${err}'
		return
	}
	assert !hit1 && h1.len == 64 && e1.stat_sig == ''

	// Same-second, same-size edit MUST produce a different hash.
	os.write_file(f, 'module sample\nfn a() int { return 2 }\n') or { assert false }
	h2, _, hit2 := lookup_or_hash_with_stat_index(f, now_ns, map[string]StatIndexEntry{}) or {
		assert false, 'lookup2 failed: ${err}'
		return
	}
	assert !hit2 && h2 != h1

	// With settled clock (+5s): save to stat_index.tsv, reload, and verify hit.
	future_ns := now_ns + 5_000_000_000
	h3, e3, hit3 := lookup_or_hash_with_stat_index(f, future_ns, map[string]StatIndexEntry{}) or {
		assert false, 'lookup3 failed: ${err}'
		return
	}
	assert !hit3 && e3.stat_sig.len > 0 && h3 == h2
	persist_stat_index_updates(dir, [e3])
	reloaded := load_stat_index(dir)
	h4, _, hit4 := lookup_or_hash_with_stat_index(f, future_ns, reloaded) or {
		assert false, 'lookup4 failed: ${err}'
		return
	}
	assert hit4 && h4 == h3
}

fn test_zero_test_guard_and_cross_import_ban() {
	assert_nonzero_tests_ran(1, 1) or {
		assert false, 'valid non-zero count rejected: ${err}'
	}
	if _ := assert_nonzero_tests_ran(0, 0) {
		assert false, 'expected=0 must fail closed'
	}
	if _ := assert_nonzero_tests_ran(3, 0) {
		assert false, 'ran=0 must fail closed'
	}

	// Clean import passes.
	check_test_cross_imports(['src/a/a_test.v'], {
		'src/a/a_test.v': ['os', 'model']
	}) or {
		assert false, 'valid imports rejected: ${err}'
	}

	// Sabotage: importing *_test module fails closed.
	if _ := check_test_cross_imports(['src/a/a_test.v'], {
		'src/a/a_test.v': ['foo.bar_test']
	}) {
		assert false, 'forbidden *_test cross-import must fail closed'
	}
	if _ := check_test_cross_imports(['src/a/a_test.v'], {
		'src/a/a_test.v': ['foo_gpu_test']
	}) {
		assert false, 'forbidden *_gpu_test cross-import must fail closed'
	}
}

fn test_run_proc_capture_pgroup_kills_grandchild() {
	dir := os.join_path(os.temp_dir(), 'es_tr_pgroup_${os.getpid()}')
	if os.exists(dir) {
		os.rmdir_all(dir) or { panic(err) }
	}
	os.mkdir_all(dir) or { assert false }
	defer {
		if os.exists(dir) {
			os.rmdir_all(dir) or { panic(err) }
		}
	}
	pidfile := os.join_path(dir, 'bg.pid')
	script := 'sh -c "sleep 25" & echo \$! > "${pidfile}"; wait'
	rc, out := run_proc_capture_pgroup('/bin/sh', ['-c', script], dir, os.environ(), fn [pidfile] () bool {
		if os.is_file(pidfile) {
			s := (os.read_file(pidfile) or { '' }).trim_space()
			return s.len > 0
		}
		return false
	})
	assert rc == -9 && out == 'aborted', 'expected abort (-9), got rc=${rc} out=${out}'
	bg_pid := (os.read_file(pidfile) or { '' }).trim_space().int()
	assert bg_pid > 1, 'expected valid grandchild pid, got ${bg_pid}'
	// Wait briefly for kernel to reap killed grandchild, failing if still alive.
	mut alive := true
	for _ in 0 .. 50 {
		if C.kill(bg_pid, 0) != 0 {
			alive = false
			break
		}
		time.sleep(10 * time.millisecond)
	}
	assert !alive, 'grandchild pid=${bg_pid} survived kill_process_group'
}

fn test_run_proc_capture_pgroup_escalates_sigterm_ignored_to_sigkill() {
	dir := os.join_path(os.temp_dir(), 'es_tr_pgroup_term_${os.getpid()}')
	if os.exists(dir) {
		os.rmdir_all(dir) or { panic(err) }
	}
	os.mkdir_all(dir) or { assert false }
	defer {
		if os.exists(dir) {
			os.rmdir_all(dir) or { panic(err) }
		}
	}
	pidfile := os.join_path(dir, 'bg_term.pid')
	script := 'trap "" TERM; sh -c "trap \\"\\" TERM; sleep 25" & echo \$! > "${pidfile}"; wait'
	rc, out := run_proc_capture_pgroup('/bin/sh', ['-c', script], dir, os.environ(), fn [pidfile] () bool {
		if os.is_file(pidfile) {
			s := (os.read_file(pidfile) or { '' }).trim_space()
			return s.len > 0
		}
		return false
	})
	assert rc == -9 && out == 'aborted', 'expected abort (-9), got rc=${rc} out=${out}'
	bg_pid := (os.read_file(pidfile) or { '' }).trim_space().int()
	assert bg_pid > 1, 'expected valid grandchild pid, got ${bg_pid}'
	mut alive := true
	for _ in 0 .. 50 {
		if C.kill(bg_pid, 0) != 0 {
			alive = false
			break
		}
		time.sleep(10 * time.millisecond)
	}
	assert !alive, 'SIGTERM-ignoring grandchild pid=${bg_pid} survived SIGKILL escalation'
}

fn test_apply_hermetic_cpu_env_disables_cuda_and_nvml() {
	mut env := map[string]string{}
	env['CUDA_VISIBLE_DEVICES'] = '0'
	apply_hermetic_cpu_env(mut env)
	assert env['CUDA_VISIBLE_DEVICES'] == ''
	assert env['ESV_DISABLE_NVML'] == '1'
	assert env['TZ'] == 'UTC'
	assert env['OMP_NUM_THREADS'] == '1'
}

fn test_esv_no_pass_cache_env_and_release_run_slot() {
	prev := os.getenv_opt('ESV_NO_PASS_CACHE')
	defer {
		if v := prev {
			os.setenv('ESV_NO_PASS_CACHE', v, true)
		} else {
			os.unsetenv('ESV_NO_PASS_CACHE')
		}
	}
	os.unsetenv('ESV_NO_PASS_CACHE')
	assert !pass_cache_reads_disabled(RunnerConfig{ mode: 'cuda_proofs' })
	os.setenv('ESV_NO_PASS_CACHE', '1', true)
	assert pass_cache_reads_disabled(RunnerConfig{ mode: 'cuda_proofs' })

	mut st := RunnerState{
		cfg:     RunnerConfig{
			mode:     'ccov'
			run_jobs: 2
		}
		run_sem: sync.new_semaphore()
	}
	st.run_sem.post()
	st.run_sem.post()
	// Normal acquire + release must restore full capacity.
	st.run_sem.wait()
	release_run_slot(mut st, false)
	// Exclusive acquire + release must restore all slots and unlock excl_mu.
	st.excl_mu.lock()
	st.run_sem.wait()
	st.run_sem.wait()
	release_run_slot(mut st, true)
	assert st.excl_mu.try_lock(), 'excl_mu must be unlocked after exclusive release_run_slot'
	st.excl_mu.unlock()
	st.run_sem.wait()
	st.run_sem.wait()
}

fn test_allow_o2_for_target_policy() {
	prev := os.getenv_opt('ESV_FORCE_MEGA_O2')
	defer {
		if v := prev {
			os.setenv('ESV_FORCE_MEGA_O2', v, true)
		} else {
			os.unsetenv('ESV_FORCE_MEGA_O2')
		}
	}
	os.unsetenv('ESV_FORCE_MEGA_O2')
	assert !allow_o2_for_target('cpu', 'mega:cpu:server:l0(25)')
	assert !allow_o2_for_target('gpu', 'mega:gpu:gpu_leaf:l0(12)')
	assert !allow_o2_for_target('gpu', 'mega:gpu:gpu_modeldiff:l2(7)')
	assert !allow_o2_for_target('cpu', 'tools/test_runner/bundle_test.v')
	assert !allow_o2_for_target('gpu', 'src/integration/model_gpu_integration_test.v')
	assert !allow_o2_for_target('cpu', 'src/server/http_log_helpers_test.v')
	assert !allow_o2_for_target('cpu', 'src/main_bootstrap_auth_gate_test.v')
	assert allow_o2_for_target('cpu', 'src/model/exlr8_hooks_test.v')
	os.setenv('ESV_FORCE_MEGA_O2', '1', true)
	assert allow_o2_for_target('cpu', 'mega:cpu:server:l0(25)')
	assert allow_o2_for_target('gpu', 'mega:gpu:gpu_modeldiff:l2(7)')
	assert allow_o2_for_target('cpu', 'tools/test_runner/bundle_test.v')
	assert allow_o2_for_target('gpu', 'src/integration/model_gpu_integration_test.v')
	assert allow_o2_for_target('cpu', 'src/server/http_log_helpers_test.v')
	assert allow_o2_for_target('cpu', 'src/main_bootstrap_auth_gate_test.v')
}

fn test_dynamic_runner_jobs_reclaims_idle_slots() {
	dir := os.join_path(os.temp_dir(), 'es_tr_dyn_${os.getpid()}')
	if os.exists(dir) {
		os.rmdir_all(dir) or { panic(err) }
	}
	os.mkdir_all(dir) or { assert false }
	defer {
		if os.exists(dir) {
			os.rmdir_all(dir) or { panic(err) }
		}
	}
	my_pid := os.getpid()
	live_pid := os.getppid()
	assert dynamic_runner_jobs(2, 6, '', my_pid) == 2
	assert dynamic_runner_jobs(2, 2, dir, my_pid) == 2
	assert dynamic_runner_jobs(2, 6, dir, my_pid) == 2
	// Missing lanes_recorded must return base_jobs even when lane_slots exists.
	os.write_file(os.join_path(dir, 'lane_slots'), '${my_pid} 2\n${live_pid} 1\n999999999 3\n') or {
		assert false
	}
	assert dynamic_runner_jobs(2, 6, dir, my_pid) == 2
	// With lanes_recorded, dead PID slots are reclaimed while live sibling slots stay reserved.
	os.write_file(os.join_path(dir, 'lanes_recorded'), '') or { assert false }
	assert dynamic_runner_jobs(2, 6, dir, my_pid) == 5
	// Full and over-subscribed live siblings clamp to base_jobs (never drop below base_jobs).
	os.write_file(os.join_path(dir, 'lane_slots'), '${my_pid} 2\n${live_pid} 4\n') or {
		assert false
	}
	assert dynamic_runner_jobs(2, 6, dir, my_pid) == 2
	os.write_file(os.join_path(dir, 'lane_slots'), '${my_pid} 2\n${live_pid} 9\n') or {
		assert false
	}
	assert dynamic_runner_jobs(2, 6, dir, my_pid) == 2
	// All other PIDs dead/absent reclaims up to max_jobs (never exceeds max_jobs).
	os.write_file(os.join_path(dir, 'lane_slots'), '${my_pid} 2\n999999999 4\nmalformed\n') or {
		assert false
	}
	assert dynamic_runner_jobs(2, 6, dir, my_pid) == 6
	// max_jobs < base_jobs stays at base_jobs.
	assert dynamic_runner_jobs(4, 2, dir, my_pid) == 4
}
