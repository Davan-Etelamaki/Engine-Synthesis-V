// Scope: Unit and end-to-end tests for isolated symlink-farm cross-package
// mega-bundling in es_test_runner. Verifies tier/layer planning, symbol
// collision isolation, private module fn access, @FILE fixture resolution,
// fn test_*() and fn test_*() ! execution, env isolation, and sabotage failure
// reporting without writing any temporary files into repo src/.
module main

import os
import sync

fn make_mega_test_repo(tag string) string {
	dir := os.join_path(os.temp_dir(), 'es_tr_mega_test_${os.getpid()}_${tag}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(os.join_path(dir, 'src', 'alpha', 'vec_assets')) or {}
	os.mkdir_all(os.join_path(dir, 'src', 'beta')) or {}
	os.mkdir_all(os.join_path(dir, 'vcache')) or {}
	os.mkdir_all(os.join_path(dir, 'cache')) or {}
	os.mkdir_all(os.join_path(dir, 'wtmp')) or {}
	os.write_file(os.join_path(dir, 'v.mod'), "Module {\n\tname: 'es_mega_test'\n\tversion: '0.1.0'\n}\n") or {}
	return dir
}

fn new_mega_test_state(repo string, v_bin string) RunnerState {
	cfg := RunnerConfig{
		repo:      repo
		mode:      'cpu'
		v_bin:     v_bin
		vcache:    os.join_path(repo, 'vcache')
		cache_dir: os.join_path(repo, 'cache')
		work_tmp:  os.join_path(repo, 'wtmp')
		jobs:      2
		cc_mode:   'tcc'
	}
	return RunnerState{
		cfg:              cfg
		base_env:         os.environ()
		run_sem:          sync.new_semaphore()
		active_tmp_files: map[string]bool{}
	}
}

fn test_mega_tier_and_conflict_layer_planning() {
	assert mega_tier_for_pkg('cpu', 'src') == 'root'
	assert mega_tier_for_pkg('cpu', 'src/server') == 'server'
	assert mega_tier_for_pkg('cpu', 'src/substrate') == 'server'
	assert mega_tier_for_pkg('cpu', 'src/truth') == 'server'
	assert mega_tier_for_pkg('cpu', 'src/model') == 'model'
	assert mega_tier_for_pkg('cpu', 'src/kv') == 'model'
	assert mega_tier_for_pkg('cpu', 'src/scheduler') == 'model'
	assert mega_tier_for_pkg('cpu', 'src/planner') == 'model'
	assert mega_tier_for_pkg('cpu', 'src/diffusion') == 'diff'
	assert mega_tier_for_pkg('cpu', 'src/multimodal') == 'diff'
	assert mega_tier_for_pkg('cpu', 'src/loader') == 'leaf_io'
	assert mega_tier_for_pkg('cpu', 'src/storage') == 'leaf_io'
	assert mega_tier_for_pkg('cpu', 'src/weight_reader') == 'leaf_io'
	assert mega_tier_for_pkg('cpu', 'src/config') == 'leaf_io'
	assert mega_tier_for_pkg('cpu', 'src/tokenizer') == 'leaf_tok'
	assert mega_tier_for_pkg('cpu', 'src/cognition') == 'leaf_tok'
	assert mega_tier_for_pkg('cpu', 'src/draft') == 'leaf_tok'
	assert mega_tier_for_pkg('cpu', 'src/audio') == 'leaf_tok'
	assert mega_tier_for_pkg('cpu', 'src/contracts') == 'leaf_ops'
	assert mega_tier_for_pkg('gpu', 'src/cuda') == 'gpu_leaf'
	assert mega_tier_for_pkg('gpu', 'src/loader') == 'gpu_leaf'
	assert mega_tier_for_pkg('gpu', 'src/config') == 'gpu_leaf'
	assert mega_tier_for_pkg('gpu', 'src/model') == 'gpu_modeldiff'
	assert mega_tier_for_pkg('gpu', 'src/diffusion') == 'gpu_modeldiff'
	assert mega_tier_for_pkg('gpu', 'src/multimodal') == 'gpu_modeldiff'

	dir := make_mega_test_repo('plan')
	defer {
		os.rmdir_all(dir) or {}
	}
	for rel in ['src/tokenizer', 'src/cognition', 'src/storage', 'src/server', 'src/substrate', 'src/cuda'] {
		os.mkdir_all(os.join_path(dir, rel)) or { assert false }
	}
	os.write_file(os.join_path(dir, 'src/tokenizer/a_test.v'), 'module tokenizer\n\nfn dup_h() int { return 1 }\n\nfn test_a() { assert dup_h() == 1 }\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/tokenizer/b_test.v'), 'module tokenizer\n\nfn dup_h() int { return 2 }\n\nfn test_b() { assert dup_h() == 2 }\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/cognition/c_test.v'), 'module cognition\n\nfn test_c() { assert true }\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/storage/s_test.v'), 'module storage\n\nfn test_s() { assert true }\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/server/s0_test.v'), 'module server\n\nfn test_s0() { assert true }\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/server/s1_test.v'), 'module server\n\nfn test_s1() { assert true }\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/substrate/sub_test.v'), 'module substrate\n\nfn test_sub() { assert true }\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/main_root_test.v'), 'module main\n\nfn test_root() { assert true }\n') or { assert false }

	empty_excl := map[string]bool{}
	empty_timings := map[string]TimingRecord{}
	cpu_specs := plan_mega_bundles(dir, [
		'src/tokenizer/a_test.v',
		'src/tokenizer/b_test.v',
		'src/cognition/c_test.v',
		'src/storage/s_test.v',
		'src/server/s0_test.v',
		'src/server/s1_test.v',
		'src/substrate/sub_test.v',
		'src/main_root_test.v',
		'src/tokenizer/_es_vcov_bundle_12345_0_0_test.v',
		'src/server/_es_bundle_12345_0_0_test.v',
		'src/cuda/_es_gpu_bundle_12345_0_0_test.v',
	], 'cpu', empty_excl, empty_timings)

	mut saw_leaf_l0 := false
	mut saw_leaf_l1 := false
	mut saw_server_with_sub := false
	mut saw_leaf_io_isolated := false
	for sp in cpu_specs {
		for af in sp.all_files {
			assert !is_transient_bundle_file(af), 'transient bundle file leaked into plan: ${af}'
		}
		if sp.label.starts_with('mega:cpu:leaf_tok:l0(') {
			saw_leaf_l0 = true
			assert 'src/cognition/c_test.v' in sp.all_files
			assert !('src/storage/s_test.v' in sp.all_files)
			assert !('src/tokenizer/a_test.v' in sp.all_files
				&& 'src/tokenizer/b_test.v' in sp.all_files)
		} else if sp.label == 'src/tokenizer/b_test.v' || sp.label == 'src/tokenizer/a_test.v'
			|| sp.label.starts_with('mega:cpu:leaf_tok:l1(') {
			saw_leaf_l1 = true
		} else if sp.label == 'src/storage/s_test.v' {
			saw_leaf_io_isolated = true
		} else if sp.label.starts_with('mega:cpu:server:l0(') {
			saw_server_with_sub = 'src/substrate/sub_test.v' in sp.all_files
		}
	}
	assert saw_leaf_l0 && saw_leaf_l1 && saw_server_with_sub && saw_leaf_io_isolated

	// Verify src/cuda/ffi_nemochonk_moe_mxfp4_gpu_test.v always stays standalone.
	os.write_file(os.join_path(dir, 'src/cuda/ffi_nemochonk_moe_mxfp4_gpu_test.v'), 'module cuda\n\nfn test_mxfp4() { assert true }\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/cuda/other_gpu_test.v'), 'module cuda\n\nfn test_other() { assert true }\n') or { assert false }
	gpu_specs := plan_mega_bundles(dir, [
		'src/cuda/ffi_nemochonk_moe_mxfp4_gpu_test.v',
		'src/cuda/other_gpu_test.v',
	], 'gpu', empty_excl, empty_timings)
	mut found_standalone_mxfp4 := false
	for sp in gpu_specs {
		if sp.label == 'src/cuda/ffi_nemochonk_moe_mxfp4_gpu_test.v' {
			assert sp.pkg_shards.len == 0
			assert sp.all_files == ['src/cuda/ffi_nemochonk_moe_mxfp4_gpu_test.v']
			found_standalone_mxfp4 = true
		}
	}
	assert found_standalone_mxfp4

	// Verify updated shard counts: src/server>=6 conflict-free -> 1 bundle, gpu_leaf>=6 -> 6 shards, gpu_modeldiff>=6 -> 2 shards.
	os.mkdir_all(os.join_path(dir, 'src/model')) or { assert false }
	mut srv3_files := []string{}
	for i in 0 .. 6 {
		rel := 'src/server/sh_${i}_test.v'
		os.write_file(os.join_path(dir, rel), 'module server\n\nfn test_sh_${i}() { assert true }\n') or { assert false }
		srv3_files << rel
	}
	srv3_specs := plan_mega_bundles(dir, srv3_files, 'cpu', empty_excl, empty_timings)
	assert srv3_specs.filter(it.label.starts_with('mega:cpu:server:')).len == 1, 'expected 1 min conflict-free src/server bundle: ${srv3_specs}'

	mut gleaf_files := []string{}
	for i in 0 .. 12 {
		rel := 'src/cuda/gl_${i}_gpu_test.v'
		os.write_file(os.join_path(dir, rel), 'module cuda\n\nfn test_gl_${i}() { assert true }\n') or { assert false }
		gleaf_files << rel
	}
	gleaf_specs := plan_mega_bundles(dir, gleaf_files, 'gpu', empty_excl, empty_timings)
	assert gleaf_specs.filter(it.label.starts_with('mega:gpu:gpu_leaf:')).len == 6, 'expected 6 gpu_leaf shards: ${gleaf_specs}'

	mut gmd_files := []string{}
	for i in 0 .. 6 {
		rel := 'src/model/gm_${i}_gpu_test.v'
		os.write_file(os.join_path(dir, rel), 'module model\n\nfn test_gm_${i}() { assert true }\n') or { assert false }
		gmd_files << rel
	}
	gmd_specs := plan_mega_bundles(dir, gmd_files, 'gpu', empty_excl, empty_timings)
	assert gmd_specs.filter(it.label.starts_with('mega:gpu:gpu_modeldiff:')).len == 2, 'expected 2 gpu_modeldiff shards: ${gmd_specs}'
}

fn test_mega_bundle_positive_and_sabotage() {
	v_bin := os.find_abs_path_of_executable('v') or {
		assert false, 'v compiler not found'
		return
	}
	dir := make_mega_test_repo('e2e')
	defer {
		os.rmdir_all(dir) or {}
	}
	os.write_file(os.join_path(dir, 'src/alpha/alpha.v'), 'module alpha\n\nfn secret_val() int {\n\treturn 42\n}\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/alpha/vec_assets/data.txt'), 'ok-fixture') or { assert false }
	os.write_file(os.join_path(dir, 'src/alpha/alpha_a_test.v'), [
		'module alpha',
		'import os',
		'fn test_alpha_private_and_fixture() {',
		'\tassert secret_val() == 42',
		"\tp := os.join_path(os.dir(@FILE), 'vec_assets', 'data.txt')",
		"\tassert (os.read_file(p) or { '' }).trim_space() == 'ok-fixture'",
		"\tos.setenv('ES_MEGA_ISO', 'mutated', true)",
		'}',
	].join('\n') + '\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/alpha/alpha_b_test.v'), [
		'module alpha',
		'import os',
		'fn test_alpha_result_and_env_isolated() ! {',
		"\tassert (os.getenv_opt('ES_MEGA_ISO') or { '' }) == 'orig'",
		'}',
	].join('\n') + '\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/beta/beta.v'), 'module beta\n\nfn beta_helper() int {\n\treturn 7\n}\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/beta/beta_test.v'), 'module beta\n\nfn test_beta() {\n\tassert beta_helper() == 7\n}\n') or { assert false }

	empty_excl := map[string]bool{}
	empty_timings := map[string]TimingRecord{}
	specs := plan_mega_bundles(dir, [
		'src/alpha/alpha_a_test.v',
		'src/alpha/alpha_b_test.v',
		'src/beta/beta_test.v',
	], 'cpu', empty_excl, empty_timings)
	assert specs.len == 1 && specs[0].pkg_shards.len == 2

	mut st := new_mega_test_state(dir, v_bin)
	bin_ok := os.join_path(dir, 'cache', 'mega_pos')
	job_ok := TestJob{
		idx:          0
		tfile:        specs[0].label
		bin_path:     bin_ok
		cc_tier:      'tcc'
		bundle_files: specs[0].all_files
		mega_shards:  specs[0].pkg_shards
	}
	ok_c, _, cout := st.compile_mega_test(job_ok, 0)
	assert ok_c, 'positive mega compile failed:\n${cout}'

	// Confirm zero transient _es_* files were written into repo src/.
	for rel in ['src', 'src/alpha', 'src/beta'] {
		entries := os.ls(os.join_path(dir, rel)) or { []string{} }
		for e in entries {
			assert !e.starts_with('_es_'), 'unexpected temp file ${rel}/${e} in repo src'
		}
	}

	mut run_env := os.environ()
	run_env['ES_MEGA_ISO'] = 'orig'
	rc_ok, out_ok := run_proc_capture(bin_ok, []string{}, dir, run_env)
	assert rc_ok == 0, 'positive mega run failed (rc=${rc_ok}):\n${out_ok}'

	// Sabotage 1: failing assert inside imported mega-bundle module.
	os.write_file(os.join_path(dir, 'src/beta/beta_test.v'), 'module beta\n\nfn test_beta() {\n\tassert beta_helper() == 999\n}\n') or { assert false }
	bin_sab1 := os.join_path(dir, 'cache', 'mega_sab1')
	job_sab1 := TestJob{
		idx:          1
		tfile:        'mega_sab1'
		bin_path:     bin_sab1
		cc_tier:      'tcc'
		bundle_files: specs[0].all_files
		mega_shards:  specs[0].pkg_shards
	}
	ok_s1, _, cout_s1 := st.compile_mega_test(job_sab1, 0)
	assert ok_s1, 'sabotage 1 compile failed:\n${cout_s1}'
	rc_s1, out_s1 := run_proc_capture(bin_sab1, []string{}, dir, run_env)
	assert rc_s1 != 0, 'sabotage 1 assert failure must exit non-zero'
	assert out_s1.contains('test_beta'), 'sabotage 1 output missing fn name: ${out_s1}'

	// Sabotage 2: failing fn test_*() ! returning error(...).
	os.write_file(os.join_path(dir, 'src/beta/beta_test.v'), 'module beta\n\nfn test_beta() {\n\tassert beta_helper() == 7\n}\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/alpha/alpha_b_test.v'), "module alpha\n\nfn test_alpha_result_and_env_isolated() ! {\n\treturn error('boom_result')\n}\n") or { assert false }
	bin_sab2 := os.join_path(dir, 'cache', 'mega_sab2')
	job_sab2 := TestJob{
		idx:          2
		tfile:        'mega_sab2'
		bin_path:     bin_sab2
		cc_tier:      'tcc'
		bundle_files: specs[0].all_files
		mega_shards:  specs[0].pkg_shards
	}
	ok_s2, _, cout_s2 := st.compile_mega_test(job_sab2, 0)
	assert ok_s2, 'sabotage 2 compile failed:\n${cout_s2}'
	rc_s2, out_s2 := run_proc_capture(bin_sab2, []string{}, dir, run_env)
	assert rc_s2 != 0, 'sabotage 2 result error must exit non-zero'
	assert out_s2.contains('FAIL') && out_s2.contains('boom_result'), 'sabotage 2 output missing FAIL/boom_result: ${out_s2}'

	// Regression: implicit Result propagation inside fn test_*() (no `!` on signature).
	os.write_file(os.join_path(dir, 'src/alpha/alpha_b_test.v'), "module alpha\n\nfn helper_ok_result() !int {\n\treturn 123\n}\n\nfn test_implicit_result_prop() {\n\tassert helper_ok_result()! == 123\n}\n") or { assert false }
	bin_imp_ok := os.join_path(dir, 'cache', 'mega_imp_ok')
	job_imp_ok := TestJob{
		idx:          3
		tfile:        'mega_imp_ok'
		bin_path:     bin_imp_ok
		cc_tier:      'tcc'
		bundle_files: specs[0].all_files
		mega_shards:  specs[0].pkg_shards
	}
	ok_io, _, cout_io := st.compile_mega_test(job_imp_ok, 0)
	assert ok_io, 'implicit Result positive compile failed:\n${cout_io}'
	rc_io, out_io := run_proc_capture(bin_imp_ok, []string{}, dir, run_env)
	assert rc_io == 0, 'implicit Result positive run failed (rc=${rc_io}):\n${out_io}'

	// Sabotage 3: implicit Result propagation returning error('implicit_boom').
	os.write_file(os.join_path(dir, 'src/alpha/alpha_b_test.v'), "module alpha\n\nfn helper_fail_result() !int {\n\treturn error('implicit_boom')\n}\n\nfn test_implicit_result_prop() {\n\t_ := helper_fail_result()!\n}\n") or { assert false }
	bin_imp_sab := os.join_path(dir, 'cache', 'mega_imp_sab')
	job_imp_sab := TestJob{
		idx:          4
		tfile:        'mega_imp_sab'
		bin_path:     bin_imp_sab
		cc_tier:      'tcc'
		bundle_files: specs[0].all_files
		mega_shards:  specs[0].pkg_shards
	}
	ok_is, _, cout_is := st.compile_mega_test(job_imp_sab, 0)
	assert ok_is, 'implicit Result sabotage compile failed:\n${cout_is}'
	rc_is, out_is := run_proc_capture(bin_imp_sab, []string{}, dir, run_env)
	assert rc_is != 0, 'implicit Result sabotage must exit non-zero'
	assert out_is.contains('FAIL') && out_is.contains('implicit_boom'), 'implicit Result sabotage missing FAIL/implicit_boom: ${out_is}'
}

fn test_rewrite_vmodroot_boundaries_strings_comments_and_flag() {
	src := [
		'// comment @VMODROOT stays verbatim',
		'/* block @VMODROOT stays verbatim */',
		'#flag -I @VMODROOT/kernels/include',
		"s1 := '@VMODROOT/in_single'",
		's2 := "@VMODROOT/in_double"',
		's3 := `@VMODROOT`',
		'p := os.join_path(@VMODROOT, "assets", "x.json")',
		'q := @VMODROOT_FOO',
		'r := @FILE',
	].join('\n')
	out := rewrite_at_file_token(src, "/repo/o'brien/t_test.v", "/repo/o'brien")
	lines := out.split('\n')
	assert lines[0] == '// comment @VMODROOT stays verbatim'
	assert lines[1] == '/* block @VMODROOT stays verbatim */'
	assert lines[2] == '#flag -I @VMODROOT/kernels/include'
	assert lines[3] == "s1 := '@VMODROOT/in_single'"
	assert lines[4] == 's2 := "@VMODROOT/in_double"'
	assert lines[5] == 's3 := `@VMODROOT`'
	assert lines[6] == "p := os.join_path('/repo/o\\'brien', \"assets\", \"x.json\")"
	assert lines[7] == 'q := @VMODROOT_FOO'
	assert lines[8] == "r := '/repo/o\\'brien/t_test.v'"
}
