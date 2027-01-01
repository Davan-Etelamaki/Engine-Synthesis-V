// Scope: Unit tests for conflict-free V test bundling, pure-V environment
// snapshot/restore isolation without shard splitting, and mode-scoped C hash
// filtering ensuring CUDA .cu/.cuh edits do not invalidate CPU/GPU/vcov caches.
module main

import os

fn make_bundle_test_dir(tag string) string {
	dir := os.join_path(os.temp_dir(), 'es_tr_bundle_test_${os.getpid()}_${tag}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(os.join_path(dir, 'src', 'pkg')) or {}
	os.mkdir_all(os.join_path(dir, 'tools', 'sub')) or {}
	return dir
}

fn test_cpu_and_vcov_bundling_and_symbol_collision() {
	dir := make_bundle_test_dir('plan')
	defer {
		os.rmdir_all(dir) or {}
	}
	os.write_file(os.join_path(dir, 'src', 'pkg', 'a_test.v'), 'module pkg\n\nfn test_a() {\n\tassert 1 == 1\n}\n') or {
		assert false
		return
	}
	os.write_file(os.join_path(dir, 'src', 'pkg', 'b_test.v'), 'module pkg\n\nfn test_b() {\n\tassert 2 == 2\n}\n') or {
		assert false
		return
	}
	os.write_file(os.join_path(dir, 'src', 'pkg', 'c_collide_test.v'), 'module pkg\n\nfn helper_dup() int {\n\treturn 1\n}\n\nfn test_c() {\n\tassert helper_dup() == 1\n}\n') or {
		assert false
		return
	}
	os.write_file(os.join_path(dir, 'src', 'pkg', 'd_collide_test.v'), 'module pkg\n\nfn helper_dup() int {\n\treturn 2\n}\n\nfn test_d() {\n\tassert helper_dup() == 2\n}\n') or {
		assert false
		return
	}
	os.write_file(os.join_path(dir, 'src', 'pkg', 'm_gpu_integration_test.v'), 'module pkg\n\nfn test_m() {\n\tassert true\n}\n') or {
		assert false
		return
	}
	os.write_file(os.join_path(dir, 'tools', 'sub', 'tool_test.v'), 'module sub\n\nfn test_t() {\n\tassert true\n}\n') or {
		assert false
		return
	}

	files := [
		'src/pkg/a_test.v',
		'src/pkg/b_test.v',
		'src/pkg/c_collide_test.v',
		'src/pkg/d_collide_test.v',
		'src/pkg/m_gpu_integration_test.v',
		'tools/sub/tool_test.v',
	]
	empty_excl := map[string]bool{}
	empty_timings := map[string]TimingRecord{}

	vcov_specs := plan_v_bundles(dir, files, 'vcov', empty_excl, empty_timings, true)
	// Expected: 2 shards for src/pkg (due to helper_dup collision) + 2 standalone (integration + tool).
	assert vcov_specs.len == 4
	mut saw_tool := false
	mut saw_integ := false
	mut bundle_count := 0
	for sp in vcov_specs {
		if sp.label == 'tools/sub/tool_test.v' {
			assert sp.files.len == 1
			saw_tool = true
		} else if sp.label == 'src/pkg/m_gpu_integration_test.v' {
			assert sp.files.len == 1
			saw_integ = true
		} else {
			assert sp.files.len == 2
			assert !('src/pkg/c_collide_test.v' in sp.files
				&& 'src/pkg/d_collide_test.v' in sp.files)
			bundle_count++
		}
	}
	assert saw_tool && saw_integ && bundle_count == 2

	cpu_specs := plan_v_bundles(dir, files, 'cpu', empty_excl, empty_timings, false)
	assert cpu_specs.len == 4

	cpu_min_specs := plan_v_bundles(dir, files, 'cpu', empty_excl, empty_timings, true)
	assert cpu_min_specs.len == 4
	for sp in cpu_min_specs {
		assert !('src/pkg/c_collide_test.v' in sp.files
			&& 'src/pkg/d_collide_test.v' in sp.files)
	}

	// Verify min_shards=true packs >18 conflict-free cpu files into 1 shard
	// (while min_shards=false splits them across multiple shards).
	mut many_files := []string{cap: 20}
	for i := 0; i < 20; i++ {
		rel := 'src/pkg/bulk_${i}_test.v'
		os.write_file(os.join_path(dir, rel), 'module pkg\n\nfn test_bulk_${i}() {\n\tassert ${i} == ${i}\n}\n') or {
			assert false
			return
		}
		many_files << rel
	}
	cpu_bulk_split := plan_v_bundles(dir, many_files, 'cpu', empty_excl, empty_timings, false)
	assert cpu_bulk_split.len == 2, 'expected cpu min_shards=false to split 20 files into 2 shards, got ${cpu_bulk_split.len}'
	cpu_bulk_min := plan_v_bundles(dir, many_files, 'cpu', empty_excl, empty_timings, true)
	assert cpu_bulk_min.len == 1 && cpu_bulk_min[0].files.len == 20, 'expected cpu min_shards=true to pack 20 conflict-free files into 1 shard, got ${cpu_bulk_min.len}'
}

fn test_env_mutator_snapshot_restore_without_splitting() {
	dir := make_bundle_test_dir('env')
	defer {
		os.rmdir_all(dir) or {}
	}
	f1 := 'src/pkg/env_a_test.v'
	f2 := 'src/pkg/env_b_test.v'
	// env_a mutates existing var, adds new var, and deletes existing var.
	os.write_file(os.join_path(dir, f1), [
		'module pkg',
		'import os',
		'fn test_env_a_mutate() {',
		"\tos.setenv('ES_BENV_KEEP', 'mutated', true)",
		"\tos.setenv('ES_BENV_TEMP', 'added=value', true)",
		"\tos.unsetenv('ES_BENV_DEL')",
		'}',
	].join('\n') + '\n') or {
		assert false
		return
	}
	// env_b verifies environment was restored before it runs.
	os.write_file(os.join_path(dir, f2), [
		'module pkg',
		'import os',
		'fn test_env_b_verify() {',
		"\tassert (os.getenv_opt('ES_BENV_KEEP') or { '' }) == 'orig=1\\nline2'",
		"\tassert (os.getenv_opt('ES_BENV_DEL') or { '' }) == 'stay'",
		"\tassert (os.getenv_opt('ES_BENV_TEMP') or { '' }) == ''",
		'}',
	].join('\n') + '\n') or {
		assert false
		return
	}

	empty_excl := map[string]bool{}
	empty_timings := map[string]TimingRecord{}
	specs := plan_v_bundles(dir, [f1, f2], 'vcov', empty_excl, empty_timings, true)
	assert specs.len == 1
	assert specs[0].files.len == 2

	src := assemble_v_bundle_source(dir, 'pkg', specs[0].files) or {
		assert false, 'assemble_v_bundle_source failed: ${err}'
		return
	}
	assert src.contains('import os')
	assert src.contains('fn es_benv_path()')
	assert src.contains('fn test_000_es_bundle_env_snap()')
	assert src.contains('fn test_zzz_es_bundle_env_restore_0()')
	assert src.contains('fn test_zzzzzz_es_bundle_env_clean()')

	// Compile and execute the assembled bundle in a real `v test` run to prove round-trip.
	bundle_abs := os.join_path(dir, 'src', 'pkg', '_es_bundle_env_rt_test.v')
	os.write_file(bundle_abs, src) or {
		assert false
		return
	}
	v_bin := os.find_abs_path_of_executable('v') or {
		assert false, 'v compiler not found'
		return
	}
	mut env := os.environ()
	env['ES_BENV_KEEP'] = 'orig=1\nline2'
	env['ES_BENV_DEL'] = 'stay'
	env.delete('ES_BENV_TEMP')
	rc, out := run_proc_capture(v_bin, ['-cc', 'tcc', 'test', bundle_abs], dir, env)
	assert rc == 0, 'env snapshot/restore bundle test failed (rc=${rc}):\n${out}'
}

fn test_is_relevant_c_file_cuh_invariance() {
	// CUDA .cu and .cuh files must NOT invalidate cpu, gpu, or vcov caches.
	for mode in ['cpu', 'gpu', 'vcov'] {
		assert !is_relevant_c_file(mode, 'kernels/cuda/common/foo.cuh')
		assert !is_relevant_c_file(mode, 'kernels/cuda/ops/bar.cu')
		assert !is_relevant_c_file(mode, 'kernels/cuda/ops/sub.c')
		assert is_relevant_c_file(mode, 'kernels/include/es_kernels/types.h')
		assert is_relevant_c_file(mode, 'src/server/helper.c')
		assert is_relevant_c_file(mode, 'src/server/helper.h')
		assert is_relevant_c_file(mode, 'v.mod')
	}
	// Top-level es_*_stub.c files matter for cpu and vcov only (not gpu).
	assert is_relevant_c_file('cpu', 'kernels/cuda/es_ops_stub.c')
	assert is_relevant_c_file('vcov', 'kernels/cuda/es_ops_stub.c')
	assert !is_relevant_c_file('gpu', 'kernels/cuda/es_ops_stub.c')

	// cuda_proofs tracks .cuh and .h files (not .cu).
	assert is_relevant_c_file('cuda_proofs', 'kernels/cuda/common/foo.cuh')
	assert is_relevant_c_file('cuda_proofs', 'kernels/include/es_kernels/types.h')
	assert !is_relevant_c_file('cuda_proofs', 'kernels/cuda/ops/bar.cu')

	// CPU kernel C files only affect closures touching src/model, src/diffusion, or src/cuda.
	assert is_cpu_kernel_c_file('kernels/cpu/es_cpu_kernels.c')
	assert is_cpu_kernel_c_file('kernels/cpu/es_cpu_kernels.h')
	assert !is_cpu_kernel_c_file('kernels/include/es_kernels/types.h')
	assert !closure_uses_cpu_kernels(['src/server', 'src/tokenizer'])
	assert closure_uses_cpu_kernels(['src/server', 'src/model'])
	assert closure_uses_cpu_kernels(['src/diffusion'])
	assert closure_uses_cpu_kernels(['src/cuda'])
}

fn test_stale_bundle_sweep_and_pid_parse() {
	assert extract_bundle_pid('_es_bundle_935425_3_3_test.v') == 935425
	assert extract_bundle_pid('_es_vcov_bundle_12345_0_1_test.v') == 12345
	assert extract_bundle_pid('_es_gpu_bundle_77_1_0_test.v') == 77
	assert extract_bundle_pid('normal_test.v') == 0

	dir := make_bundle_test_dir('sweep')
	defer {
		os.rmdir_all(dir) or {}
	}
	dead_file := os.join_path(dir, 'src', 'pkg', '_es_bundle_99999999_0_0_test.v')
	live_file := os.join_path(dir, 'src', 'pkg', '_es_bundle_${os.getpid()}_0_0_test.v')
	normal_file := os.join_path(dir, 'src', 'pkg', 'normal_test.v')
	os.write_file(dead_file, 'module pkg\n') or { assert false }
	os.write_file(live_file, 'module pkg\n') or { assert false }
	os.write_file(normal_file, 'module pkg\n') or { assert false }

	removed := sweep_stale_bundle_files(os.join_path(dir, 'src'))
	assert removed == 1
	assert !os.exists(dead_file)
	assert os.exists(live_file)
	assert os.exists(normal_file)
}

fn test_pass_receipt_hit_and_vector_edit_invalidation() {
	dir := make_bundle_test_dir('pass_cache')
	defer {
		os.rmdir_all(dir) or {}
	}
	os.mkdir_all(os.join_path(dir, 'src', 'pkg', 'foo_vectors')) or { assert false }
	os.write_file(os.join_path(dir, 'src', 'pkg', 'mod.v'), 'module pkg\n\npub fn one() int {\n\treturn 1\n}\n') or {
		assert false
	}
	vec_path := os.join_path(dir, 'src', 'pkg', 'foo_vectors', 'case.bin')
	os.write_file(vec_path, 'v1') or { assert false }
	os.write_file(os.join_path(dir, 'src', 'pkg', 'one_test.v'), [
		'module pkg',
		'fn test_one() {',
		'\tassert one() == 1',
		'}',
	].join('\n') + '\n') or {
		assert false
	}
	list_path := os.join_path(dir, 'tests.list')
	os.write_file(list_path, 'src/pkg/one_test.v\n') or { assert false }

	v_bin := os.find_abs_path_of_executable('v') or {
		assert false, 'v not found'
		return
	}
	runner_bin := os.join_path(os.getwd(), 'build', 'bin', 'es_test_runner')
	assert os.is_executable(runner_bin), 'build/bin/es_test_runner must be built first'

	mut env := os.environ()
	env.delete('ES_COV_TRACE_FILE')
	env.delete('ESV_BEHAVIORAL_RECEIPT_DIR')

	// Run 1: cold miss -> compiles, runs, writes pass receipt.
	rc1, out1 := run_proc_capture(runner_bin, ['--repo', dir, '--mode', 'cpu', '--list', list_path,
		'--v-bin', v_bin, '--jobs', '2'], dir, env)
	assert rc1 == 0, 'run1 failed: ${out1}'
	assert out1.contains('pass_cache_hits=0'), 'run1 should be miss: ${out1}'
	assert out1.contains('PASS [test] src/pkg/one_test.v')

	// Run 2: warm pass-receipt hit -> skips compile/exec entirely.
	rc2, out2 := run_proc_capture(runner_bin, ['--repo', dir, '--mode', 'cpu', '--list', list_path,
		'--v-bin', v_bin, '--jobs', '2'], dir, env)
	assert rc2 == 0, 'run2 failed: ${out2}'
	assert out2.contains('pass_cache_hits=1'), 'run2 should hit pass cache: ${out2}'
	assert out2.contains('PASS [test] src/pkg/one_test.v')

	// Run 3: --no-pass-cache bypasses pass-receipt reads (reuses compile cache, executes binary).
	rc3, out3 := run_proc_capture(runner_bin, ['--repo', dir, '--mode', 'cpu', '--list', list_path,
		'--v-bin', v_bin, '--jobs', '2', '--no-pass-cache'], dir, env)
	assert rc3 == 0, 'run3 failed: ${out3}'
	assert out3.contains('pass_cache_hits=0'), 'run3 --no-pass-cache must bypass: ${out3}'
	assert out3.contains('hits=1'), 'run3 --no-pass-cache should still hit compile cache: ${out3}'
	assert out3.contains('PASS [test] src/pkg/one_test.v')

	// Run 4: 1-byte edit to transitive fixture vector file invalidates pass receipt -> miss.
	os.write_file(vec_path, 'v2') or { assert false }
	rc4, out4 := run_proc_capture(runner_bin, ['--repo', dir, '--mode', 'cpu', '--list', list_path,
		'--v-bin', v_bin, '--jobs', '2'], dir, env)
	assert rc4 == 0, 'run4 failed: ${out4}'
	assert out4.contains('pass_cache_hits=0'), 'run4 after 1-byte vector edit must miss: ${out4}'
}

fn test_job_pass_cache_reads_disabled() {
	dir := make_bundle_test_dir('job_pass_bypass')
	defer {
		os.rmdir_all(dir) or {}
	}
	prev_np := os.getenv_opt('ESV_NO_PASS_CACHE')
	prev_cov := os.getenv_opt('ES_COV_TRACE_FILE')
	prev_beh := os.getenv_opt('ESV_BEHAVIORAL_RECEIPT_DIR')
	defer {
		if v := prev_np {
			os.setenv('ESV_NO_PASS_CACHE', v, true)
		} else {
			os.unsetenv('ESV_NO_PASS_CACHE')
		}
		if v := prev_cov {
			os.setenv('ES_COV_TRACE_FILE', v, true)
		} else {
			os.unsetenv('ES_COV_TRACE_FILE')
		}
		if v := prev_beh {
			os.setenv('ESV_BEHAVIORAL_RECEIPT_DIR', v, true)
		} else {
			os.unsetenv('ESV_BEHAVIORAL_RECEIPT_DIR')
		}
	}
	os.unsetenv('ESV_NO_PASS_CACHE')
	os.unsetenv('ES_COV_TRACE_FILE')
	os.unsetenv('ESV_BEHAVIORAL_RECEIPT_DIR')

	clean_rel := 'src/pkg/clean_test.v'
	cov_rel := 'src/pkg/cov_trace_test.v'
	beh_rel := 'src/pkg/beh_receipt_test.v'
	missing_rel := 'src/pkg/missing_test.v'
	os.write_file(os.join_path(dir, clean_rel), 'module pkg\nfn test_ok() { assert true }\n') or {
		assert false
		return
	}
	os.write_file(os.join_path(dir, cov_rel), 'module pkg\nfn test_c() { _ = "ES_COV_TRACE_FILE" }\n') or {
		assert false
		return
	}
	os.write_file(os.join_path(dir, beh_rel), 'module pkg\nfn test_b() { _ = "ESV_BEHAVIORAL_RECEIPT_DIR" }\n') or {
		assert false
		return
	}

	base_cfg := RunnerConfig{
		repo: dir
		mode: 'cpu'
	}
	assert !pass_cache_reads_disabled(base_cfg)
	assert pass_cache_reads_disabled(RunnerConfig{ repo: dir, mode: 'cpu', no_pass_cache: true })
	assert pass_cache_reads_disabled(RunnerConfig{ repo: dir, mode: 'ccov' })
	os.setenv('ESV_NO_PASS_CACHE', '1', true)
	assert pass_cache_reads_disabled(base_cfg)
	assert job_pass_cache_reads_disabled(base_cfg, [clean_rel])
	os.unsetenv('ESV_NO_PASS_CACHE')

	os.setenv('ES_COV_TRACE_FILE', '/tmp/trace.tsv', true)
	assert !pass_cache_reads_disabled(base_cfg)
	assert job_pass_cache_reads_disabled(base_cfg, [cov_rel])
	assert !job_pass_cache_reads_disabled(base_cfg, [clean_rel])
	assert job_pass_cache_reads_disabled(base_cfg, [missing_rel])
	assert job_pass_cache_reads_disabled(base_cfg, []string{})
	os.unsetenv('ES_COV_TRACE_FILE')

	os.setenv('ESV_BEHAVIORAL_RECEIPT_DIR', '/tmp/receipts', true)
	assert !pass_cache_reads_disabled(base_cfg)
	assert job_pass_cache_reads_disabled(base_cfg, [beh_rel])
	assert !job_pass_cache_reads_disabled(base_cfg, [clean_rel])
	assert job_pass_cache_reads_disabled(base_cfg, [missing_rel])
}

fn test_prune_vcov_cache_per_slug_retention() {
	dir := make_bundle_test_dir('prune_vcov')
	defer {
		os.rmdir_all(dir) or {}
	}
	a1 := os.join_path(dir, 'src__pkg__a_test.v.11111111111111111111111111111111.tsv')
	a2 := os.join_path(dir, 'src__pkg__a_test.v.22222222222222222222222222222222.tsv')
	a3 := os.join_path(dir, 'src__pkg__a_test.v.33333333333333333333333333333333.tsv')
	a4 := os.join_path(dir, 'src__pkg__a_test.v.44444444444444444444444444444444.tsv')
	b1 := os.join_path(dir, 'src__pkg__b_test.v.aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.tsv')
	other := os.join_path(dir, 'custom.tsv')
	for idx, p in [a1, a2, a3, a4] {
		os.write_file(p, 'PT\tf:1\n') or {
			assert false
			return
		}
		t := i64(1700000000 + (idx + 1) * 100)
		os.utime(p, t, t) or {
			assert false
			return
		}
	}
	os.write_file(b1, 'PT\tf:1\n') or {
		assert false
		return
	}
	os.utime(b1, 1700000050, 1700000050) or {
		assert false
		return
	}
	os.write_file(other, 'PT\tf:1\n') or {
		assert false
		return
	}
	os.utime(other, 1700000010, 1700000010) or {
		assert false
		return
	}
	assert vcov_cache_slug('src__pkg__a_test.v.11111111111111111111111111111111.tsv') == 'src__pkg__a_test.v'
	assert vcov_cache_slug('custom.tsv') == ''

	prune_vcov_cache(dir)
	assert !os.exists(a1)
	assert !os.exists(a2)
	assert os.exists(a3)
	assert os.exists(a4)
	assert os.exists(b1)
	assert os.exists(other)
}

fn test_import_alias_collision_splits_shards() {
	dir := make_bundle_test_dir('import_alias')
	defer {
		os.rmdir_all(dir) or {}
	}
	f_j2 := 'src/pkg/uses_json2_test.v'
	f_xj2 := 'src/pkg/uses_x_json2_test.v'
	f_plain := 'src/pkg/uses_plain_test.v'
	os.write_file(os.join_path(dir, f_j2), 'module pkg\n\nimport json2\n\nfn test_j2() {\n\tassert true\n}\n') or {
		assert false
		return
	}
	os.write_file(os.join_path(dir, f_xj2), 'module pkg\n\nimport x.json2\n\nfn test_xj2() {\n\tassert true\n}\n') or {
		assert false
		return
	}
	os.write_file(os.join_path(dir, f_plain), 'module pkg\n\nimport json2\n\nfn test_plain() {\n\tassert true\n}\n') or {
		assert false
		return
	}
	empty_excl := map[string]bool{}
	empty_timings := map[string]TimingRecord{}
	specs := plan_v_bundles(dir, [f_j2, f_xj2, f_plain], 'cpu', empty_excl, empty_timings, true)
	assert specs.len == 2, 'expected 2 shards due to json2 vs x.json2 alias collision, got ${specs.len}'
	mut found_j2_pair := false
	mut found_xj2_solo := false
	for sp in specs {
		assert !(f_j2 in sp.files && f_xj2 in sp.files), 'json2 and x.json2 must never share a bundle'
		assert !(f_plain in sp.files && f_xj2 in sp.files), 'json2 and x.json2 must never share a bundle'
		if f_j2 in sp.files && f_plain in sp.files {
			found_j2_pair = true
		} else if sp.files == [f_xj2] {
			found_xj2_solo = true
		}
	}
	assert found_j2_pair && found_xj2_solo
}

fn test_cuda_proof_hash_bucket_sharding_stability() {
	dir := os.join_path(os.temp_dir(), 'es_tr_cu_hashshard_${os.getpid()}')
	if os.exists(dir) {
		os.rmdir_all(dir) or { panic(err) }
	}
	os.mkdir_all(os.join_path(dir, 'tests/cuda/ops')) or { assert false }
	defer {
		if os.exists(dir) {
			os.rmdir_all(dir) or { panic(err) }
		}
	}
	mut base_files := []string{cap: 36}
	for i := 0; i < 36; i++ {
		rel := 'tests/cuda/ops/test_p_${i:02d}.cu'
		os.write_file(os.join_path(dir, rel), 'int main() { return ${i}; }\n') or { assert false }
		base_files << rel
	}
	empty_timings := map[string]TimingRecord{}
	specs_before := plan_cuda_proof_bundles(dir, base_files, empty_timings)
	mut map_before := map[string]string{}
	for sp in specs_before {
		map_before[sp.files.join('|')] = sp.label
	}
	assert specs_before.len == 12, 'expected 12 shards, got ${specs_before.len}'

	// Add 1 new proof file: at most 1 of the 12 shards may change!
	extra := 'tests/cuda/ops/test_p_new.cu'
	os.write_file(os.join_path(dir, extra), 'int main() { return 999; }\n') or { assert false }
	mut with_extra := base_files.clone()
	with_extra << extra
	specs_after := plan_cuda_proof_bundles(dir, with_extra, empty_timings)
	mut unchanged := 0
	for sp in specs_after {
		if sp.files.join('|') in map_before {
			unchanged++
		}
	}
	assert unchanged == 11, 'expected exactly 11/12 shards unchanged after adding 1 proof, got ${unchanged}'
}
