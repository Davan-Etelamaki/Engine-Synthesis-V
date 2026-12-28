// Scope: Unit and sabotage tests for prod-pcc durability (mkstemp + fsync),
// single-flight flock compile failure containment, behavior env key folding,
// and component compiler fingerprinting.
module main

import os

fn test_behavior_env_sig_filters_ephemeral_vars() {
	base := collect_behavior_env_sig()
	assert base.len == 64

	os.setenv('ESV_TEST_TIMINGS_IGNORE', '1', true)
	os.setenv('ESV_TEST_LOG_IGNORE', 'debug', true)
	os.setenv('V_TEST_TRACE_IGNORE', 'on', true)
	os.setenv('ESV_TEST_API_KEY', 'k1', true)
	os.setenv('ESV_TEST_SECRET', 's1', true)
	os.setenv('ESV_TEST_TOKEN', 't1', true)
	os.setenv('ESV_TEST_URL', 'http://127.0.0.1:9999', true)
	defer {
		os.unsetenv('ESV_TEST_TIMINGS_IGNORE')
		os.unsetenv('ESV_TEST_LOG_IGNORE')
		os.unsetenv('V_TEST_TRACE_IGNORE')
		os.unsetenv('ESV_TEST_API_KEY')
		os.unsetenv('ESV_TEST_SECRET')
		os.unsetenv('ESV_TEST_TOKEN')
		os.unsetenv('ESV_TEST_URL')
		os.unsetenv('ESV_TEST_BEHAVIOR_MODE')
	}
	assert collect_behavior_env_sig() == base, 'timings/log/trace/secret/url vars must NOT affect cache key'

	os.setenv('ESV_TEST_BEHAVIOR_MODE', 'mode_a', true)
	changed := collect_behavior_env_sig()
	assert changed != base, 'behavior-affecting ESV_* var MUST change cache key'
}

fn test_atomic_write_file_durable_and_clean() {
	dir := os.join_path(os.temp_dir(), 'es_pcc_aw_${os.getpid()}')
	if os.exists(dir) {
		os.rmdir_all(dir) or { panic(err) }
	}
	os.mkdir_all(dir) or { assert false }
	defer {
		if os.exists(dir) {
			os.rmdir_all(dir) or { panic(err) }
		}
	}
	target := os.join_path(dir, 'sig.txt')
	atomic_write_file(target, 'abc123\n') or {
		assert false, 'atomic_write_file failed: ${err}'
		return
	}
	assert (os.read_file(target) or { '' }) == 'abc123\n'
	entries := os.ls(dir) or { []string{} }
	assert entries.len == 1 && entries[0] == 'sig.txt', 'unexpected temp leftovers: ${entries}'
}

fn test_compile_pool_fails_closed_on_bad_chunk_and_empty_obj() {
	dir := os.join_path(os.temp_dir(), 'es_pcc_pool_${os.getpid()}')
	if os.exists(dir) {
		os.rmdir_all(dir) or { panic(err) }
	}
	os.mkdir_all(dir) or { assert false }
	defer {
		if os.exists(dir) {
			os.rmdir_all(dir) or { panic(err) }
		}
	}
	bad_src := os.join_path(dir, 'bad.c')
	os.write_file(bad_src, 'void f(void) { missing_fn(); }\n') or { assert false }
	cc := resolve_compiler_path('clang')
	final_obj := os.join_path(dir, 'bad.o')
	tmp_obj := '${final_obj}.tmp'
	mut failed := false
	run_compile_pool([
		CompileTask{
			label:     'bad.c'
			cmd:       cc
			args:      ['-c', bad_src, '-o', tmp_obj]
			tmp_obj:   tmp_obj
			final_obj: final_obj
		},
	], 1) or { failed = true }
	assert failed, 'failing C chunk MUST fail closed in run_compile_pool'
	assert !os.is_file(final_obj), 'failing C chunk must NOT produce final_obj'

	// Sabotage: command exits 0 without creating tmp_obj -> must still fail closed.
	final2 := os.join_path(dir, 'ghost.o')
	tmp2 := '${final2}.tmp'
	mut failed2 := false
	run_compile_pool([
		CompileTask{
			label:     'ghost.c'
			cmd:       resolve_compiler_path('true')
			args:      []string{}
			tmp_obj:   tmp2
			final_obj: final2
		},
	], 1) or { failed2 = true }
	assert failed2, 'exit 0 with missing tmp_obj MUST fail closed'
	assert !os.is_file(final2)
}

fn test_component_compiler_signature_stable() {
	cc := resolve_compiler_path('clang')
	s1 := component_compiler_signature(cc)
	s2 := component_compiler_signature(cc)
	assert s1.len == 64 && s1 == s2
}
