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
	// Per-package isolation across cpu, gpu, and ccov prevents cross-package cache busting.
	assert mega_tier_for_pkg('cpu', 'src') == 'src'
	assert mega_tier_for_pkg('cpu', 'src/integration') == 'src/integration'
	assert mega_tier_for_pkg('cpu', 'src/server') == 'src/server'
	assert mega_tier_for_pkg('cpu', 'src/server/admin') == 'src/server/admin'
	assert mega_tier_for_pkg('cpu', 'src/integration/truth') == 'src/integration/truth'
	assert mega_tier_for_pkg('cpu', 'src/model') == 'src/model'
	assert mega_tier_for_pkg('cpu', 'src/kv') == 'src/kv'
	assert mega_tier_for_pkg('cpu', 'src/scheduler') == 'src/scheduler'
	assert mega_tier_for_pkg('cpu', 'src/planner') == 'src/planner'
	assert mega_tier_for_pkg('cpu', 'src/diffusion') == 'src/diffusion'
	assert mega_tier_for_pkg('cpu', 'src/multimodal') == 'src/multimodal'
	assert mega_tier_for_pkg('cpu', 'src/tokenizer') == 'src/tokenizer'
	assert mega_tier_for_pkg('cpu', 'src/cognition') == 'src/cognition'
	assert mega_tier_for_pkg('cpu', 'src/draft') == 'src/draft'
	assert mega_tier_for_pkg('gpu', 'src/cuda') == 'src/cuda'
	assert mega_tier_for_pkg('gpu', 'src/model') == 'src/model'
	assert mega_tier_for_pkg('gpu', 'src/diffusion') == 'src/diffusion'
	// Legacy tier mapping retained strictly for zero-bust upgrade pass-receipt promotion.
	assert legacy_mega_tier_for_pkg('cpu', 'src/tokenizer') == 'leaf_tok'
	assert legacy_mega_tier_for_pkg('cpu', 'src/model') == 'model'
	assert legacy_mega_tier_for_pkg('gpu', 'src/cuda') == 'gpu_leaf'
	assert legacy_mega_tier_for_pkg('gpu', 'src/model') == 'gpu_modeldiff'

	dir := make_mega_test_repo('plan')
	defer {
		os.rmdir_all(dir) or {}
	}
	for rel in ['src/tokenizer', 'src/cognition', 'src/storage', 'src/server', 'src/server/admin', 'src/cuda'] {
		os.mkdir_all(os.join_path(dir, rel)) or { assert false }
	}
	os.write_file(os.join_path(dir, 'src/tokenizer/a_test.v'), 'module tokenizer\n\nfn dup_h() int { return 1 }\n\nfn test_a() { assert dup_h() == 1 }\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/tokenizer/b_test.v'), 'module tokenizer\n\nfn dup_h() int { return 2 }\n\nfn test_b() { assert dup_h() == 2 }\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/cognition/c_test.v'), 'module cognition\n\nfn test_c() { assert true }\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/storage/s_test.v'), 'module storage\n\nfn test_s() { assert true }\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/server/s0_test.v'), 'module server\n\nfn test_s0() { assert true }\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/server/s1_test.v'), 'module server\n\nfn test_s1() { assert true }\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/server/admin/admin_test.v'), 'module admin\n\nfn test_admin() { assert true }\n') or { assert false }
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
		'src/server/admin/admin_test.v',
		'src/main_root_test.v',
		'src/tokenizer/_es_vcov_bundle_12345_0_0_test.v',
		'src/server/_es_bundle_12345_0_0_test.v',
		'src/cuda/_es_gpu_bundle_12345_0_0_test.v',
	], 'cpu', empty_excl, empty_timings)

	mut saw_tok_a := false
	mut saw_tok_b := false
	mut saw_cog_isolated := false
	mut saw_server_bundled := false
	mut saw_admin_isolated := false
	mut saw_storage_isolated := false
	for sp in cpu_specs {
		for af in sp.all_files {
			assert !is_transient_bundle_file(af), 'transient bundle file leaked into plan: ${af}'
		}
		if 'src/tokenizer/a_test.v' in sp.all_files {
			saw_tok_a = true
			assert !('src/tokenizer/b_test.v' in sp.all_files)
			assert !('src/cognition/c_test.v' in sp.all_files)
		}
		if 'src/tokenizer/b_test.v' in sp.all_files {
			saw_tok_b = true
		}
		if sp.label == 'src/cognition/c_test.v' {
			saw_cog_isolated = true
		} else if sp.label == 'src/storage/s_test.v' {
			saw_storage_isolated = true
		} else if sp.label == 'src/server/admin/admin_test.v' {
			saw_admin_isolated = true
		} else if sp.label.starts_with('mega:cpu:src/server:l0(') {
			saw_server_bundled = 'src/server/s0_test.v' in sp.all_files
				&& 'src/server/s1_test.v' in sp.all_files
				&& !('src/server/admin/admin_test.v' in sp.all_files)
		}
	}
	assert saw_tok_a && saw_tok_b && saw_cog_isolated && saw_server_bundled && saw_admin_isolated
		&& saw_storage_isolated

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

	// Verify updated shard counts: src/server>=6 conflict-free -> 1 bundle, src/cuda>=6 -> 6 shards, src/model>=6 -> 2 shards.
	os.mkdir_all(os.join_path(dir, 'src/model')) or { assert false }
	mut srv3_files := []string{}
	for i in 0 .. 6 {
		rel := 'src/server/sh_${i}_test.v'
		os.write_file(os.join_path(dir, rel), 'module server\n\nfn test_sh_${i}() { assert true }\n') or { assert false }
		srv3_files << rel
	}
	srv3_specs := plan_mega_bundles(dir, srv3_files, 'cpu', empty_excl, empty_timings)
	assert srv3_specs.filter(it.label.starts_with('mega:cpu:src/server:')).len == 1, 'expected 1 min conflict-free src/server bundle: ${srv3_specs}'

	mut gleaf_files := []string{}
	for i in 0 .. 12 {
		rel := 'src/cuda/gl_${i}_gpu_test.v'
		os.write_file(os.join_path(dir, rel), 'module cuda\n\nfn test_gl_${i}() { assert true }\n') or { assert false }
		gleaf_files << rel
	}
	gleaf_specs := plan_mega_bundles(dir, gleaf_files, 'gpu', empty_excl, empty_timings)
	assert gleaf_specs.filter(it.label.starts_with('mega:gpu:src/cuda:')).len == 6, 'expected 6 src/cuda shards: ${gleaf_specs}'

	mut gmd_files := []string{}
	for i in 0 .. 6 {
		rel := 'src/model/gm_${i}_gpu_test.v'
		os.write_file(os.join_path(dir, rel), 'module model\n\nfn test_gm_${i}() { assert true }\n') or { assert false }
		gmd_files << rel
	}
	gmd_specs := plan_mega_bundles(dir, gmd_files, 'gpu', empty_excl, empty_timings)
	assert gmd_specs.filter(it.label.starts_with('mega:gpu:src/model:')).len == 2, 'expected 2 src/model shards: ${gmd_specs}'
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
	per_pkg_specs := plan_mega_bundles(dir, [
		'src/alpha/alpha_a_test.v',
		'src/alpha/alpha_b_test.v',
		'src/beta/beta_test.v',
	], 'cpu', empty_excl, empty_timings)
	assert per_pkg_specs.len == 2, 'expected per-package isolation (alpha bundle + beta standalone), got ${per_pkg_specs}'
	specs := plan_legacy_mega_bundles(dir, [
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

fn test_has_option_test_prop_narrowed_scope() {
	// False positives from helper fns, method signatures, strings, comments, and Result tests must be ignored.
	assert !has_option_test_prop_src('module p\nfn helper() ?int { return inner()? }\nfn test_ok() { assert true }\n')
	assert !has_option_test_prop_src('module p\nfn helper() ? { return inner()? }\nfn test_ok() { _ := helper() or { return } }\n')
	assert !has_option_test_prop_src('module p\nfn (r Foo) test_like() ? { return inner()? }\nfn test_ok() { assert true }\n')
	assert !has_option_test_prop_src("module p\nfn test_str() {\n\ts := 'a)?b'\n\tt := \"c)?d\"\n\tu := r'\${inner()?}'\n\tassert s.len + t.len + u.len > 0\n}\n")
	assert !has_option_test_prop_src('module p\nfn test_multiline_str() {\n\ts := "\n)?\n"\n\tassert s.len > 0\n}\n')
	assert !has_option_test_prop_src('module p\nfn test_comments() {\n\t// )?\n\t/* )? /* )? */ )? */\n\tx := 1 // )? }\n\tassert x == 1\n}\n')
	assert !has_option_test_prop_src("module p\nfn test_result() ! { return error('boom') }\n")
	assert !has_option_test_prop_src("module p\nfn test_inline_ok() { s := 'a)?b'; assert s.len > 0 }\nfn helper_after() { _ := inner()? }\n")
	assert !has_option_test_prop_src("module p\nfn test_interp_safe() {\n\ta := 1\n\ts := 'v=\${a})?'\n\tassert s.len > 0\n}\n")
	assert !has_option_test_prop_src("module p\nfn test_rune_and_raw_escapes_clean() {\n\tc1 := `\\``\n\tc2 := `\\\\`\n\ts := r'foo\\'\n\tt := ')?'\n\tassert c1 != c2 && s.len + t.len > 0\n}\n")

	// True option-returning test declarations and unquoted body option propagation must stay standalone.
	assert has_option_test_prop_src('module p\nfn test_opt_void() ? { return none }\n')
	assert has_option_test_prop_src('module p\npub fn test_opt_pub() ? { return none }\n')
	assert has_option_test_prop_src('module p\nfn test_opt_typed() ?int { return none }\n')
	assert has_option_test_prop_src('module p\nfn test_opt_comment() /* note */ ? { return none }\n')
	assert has_option_test_prop_src('module p\nfn test_opt_nested() /* /* nested */ */ ? { return none }\n')
	assert has_option_test_prop_src('module p\nfn test_body_prop() {\n\tassert inner()? == 1\n}\n')
	assert has_option_test_prop_src('module p\nfn test_body_prop_spaced() {\n\tassert inner() ? == 1\n}\n')
	assert has_option_test_prop_src('module p\nfn test_inline_body_prop() { assert inner()? == 1 }\n')
	assert has_option_test_prop_src("module p\nfn test_interp_body_prop() {\n\t_ := 'v=\${inner()?}'\n}\n")
	assert has_option_test_prop_src('module p\nfn test_body_prop_after_comment() {\n\tassert inner() /* c */ ? == 1\n}\n')
	assert has_option_test_prop_src('module p\nfn test_crossline_comment() {\n\tassert inner() /*\n*/ ? == 1\n}\n')
	assert has_option_test_prop_src('module p\nfn test_crossline_prop() {\n\tassert inner()\n? == 1\n}\n')
	assert has_option_test_prop_src("module p\nfn test_rune_and_raw_escapes_prop() {\n\tc1 := `\\``\n\tc2 := `\\\\`\n\ts := r'foo\\'\n\tassert c1 != c2 && s.len > 0 && inner()? == 1\n}\n")
}

fn test_parse_gpu_bundle_unit_import_aliases_and_conflicts() {
	dir := make_mega_test_repo('imp_alias')
	defer {
		os.rmdir_all(dir) or {}
	}
	os.mkdir_all(os.join_path(dir, 'src/model')) or { assert false }

	f_kv1 := 'src/model/kv_alias_a_test.v'
	f_kv2 := 'src/model/kv_alias_b_test.v'
	f_kv_plain := 'src/model/kv_plain_test.v'
	f_cfg_alias := 'src/model/cfg_alias_test.v'
	f_cfg_plain := 'src/model/cfg_plain_test.v'
	f_opt_helper := 'src/model/opt_helper_test.v'
	f_opt_decl := 'src/model/opt_decl_test.v'
	f_opt_body := 'src/model/opt_body_test.v'

	os.write_file(os.join_path(dir, f_kv1), 'module model\n\nimport kv as kvmod\n\nfn test_kv1() { assert true }\n') or { assert false }
	os.write_file(os.join_path(dir, f_kv2), 'module model\n\nimport  kv  as  kvmod // trailing note\n\nfn test_kv2() { assert true }\n') or { assert false }
	os.write_file(os.join_path(dir, f_kv_plain), 'module model\n\nimport kv as kv\n\nfn test_kv_plain() { assert true }\n') or { assert false }
	os.write_file(os.join_path(dir, f_cfg_alias), "module model\n\nimport config as cfgmod\n\nfn test_cfg_alias() {\n\tconfig := '{}'\n\tassert config.len == 2\n}\n") or { assert false }
	os.write_file(os.join_path(dir, f_cfg_plain), 'module model\n\nimport config\n\nfn test_cfg_plain() { assert true }\n') or { assert false }
	os.write_file(os.join_path(dir, f_opt_helper), 'module model\n\nfn opt_h() ?int { return none }\n\nfn test_uses_opt_h() { _ := opt_h() or { return } }\n') or { assert false }
	os.write_file(os.join_path(dir, f_opt_decl), 'module model\n\nfn test_opt_decl() ? { return none }\n') or { assert false }
	os.write_file(os.join_path(dir, f_opt_body), 'module model\n\nfn opt_b() ?int { return 1 }\n\nfn test_opt_body() { assert opt_b()? == 1 }\n') or { assert false }

	u1, _ := parse_gpu_bundle_unit(dir, f_kv1, false, 100, false) or {
		assert false, 'parse f_kv1 failed: ${err}'
		return
	}
	assert u1.bundleable
	assert u1.imports == ['import kv as kvmod']
	assert u1.import_syms == ['kvmod']
	assert u1.import_path_by_alias['kvmod'] == 'kv'
	assert u1.import_alias_by_path['kv'] == 'kvmod'

	u2, _ := parse_gpu_bundle_unit(dir, f_kv2, false, 100, false) or {
		assert false, 'parse f_kv2 failed: ${err}'
		return
	}
	assert u2.bundleable && u2.imports == ['import kv as kvmod']

	u_plain, _ := parse_gpu_bundle_unit(dir, f_kv_plain, false, 100, false) or {
		assert false, 'parse f_kv_plain failed: ${err}'
		return
	}
	assert u_plain.bundleable && u_plain.imports == ['import kv']
	assert u_plain.import_alias_by_path['kv'] == 'kv'
	assert gpu_units_conflict(&u1, &u_plain)
	assert !gpu_units_conflict(&u1, &u2)
	assert !mega_units_conflict(&u1, &u_plain)
	assert !mega_units_conflict(&u1, &u2)

	u_cfg_alias, _ := parse_gpu_bundle_unit(dir, f_cfg_alias, false, 100, false) or {
		assert false, 'parse f_cfg_alias failed: ${err}'
		return
	}
	u_cfg_plain, _ := parse_gpu_bundle_unit(dir, f_cfg_plain, false, 100, false) or {
		assert false, 'parse f_cfg_plain failed: ${err}'
		return
	}
	assert u_cfg_alias.bundleable && u_cfg_plain.bundleable
	assert gpu_units_conflict(&u_cfg_alias, &u_cfg_plain)
	assert !gpu_units_conflict(&u1, &u_cfg_alias)
	assert !mega_units_conflict(&u_cfg_alias, &u_cfg_plain)

	// Invalid, selective, commented, or self-conflicting imports must stay non-bundleable.
	bad_cases := [
		'import foo { Bar }',
		'import foo as',
		'import foo as a b',
		'import foo as 1bad',
		'import foo..bar',
		'import foo /* comment */',
		'import kv\nimport kv as kvmod',
		'import json2\nimport x.json2',
	]
	for idx, bad_imp in bad_cases {
		rel := 'src/model/bad_imp_${idx}_test.v'
		os.write_file(os.join_path(dir, rel), 'module model\n\n${bad_imp}\n\nfn test_bad() { assert true }\n') or { assert false }
		ub, _ := parse_gpu_bundle_unit(dir, rel, false, 100, false) or {
			assert false, 'parse bad case ${idx} failed: ${err}'
			return
		}
		assert !ub.bundleable, 'expected bad import case ${idx} (${bad_imp}) to be non-bundleable'
	}

	// Verify multi-file mega-bundle planning packs differing per-file import aliases
	// together in ONE shard, bundles helper-only option tests, and keeps genuine option tests standalone.
	specs := plan_mega_bundles(dir, [
		f_kv1,
		f_kv2,
		f_kv_plain,
		f_cfg_alias,
		f_cfg_plain,
		f_opt_helper,
		f_opt_decl,
		f_opt_body,
	], 'cpu', map[string]bool{}, map[string]TimingRecord{})

	mut found_kv_merged := false
	mut found_opt_helper_bundled := false
	mut found_opt_decl_solo := false
	mut found_opt_body_solo := false
	for sp in specs {
		if f_kv1 in sp.all_files && f_kv2 in sp.all_files && f_kv_plain in sp.all_files
			&& f_cfg_alias in sp.all_files && f_cfg_plain in sp.all_files {
			found_kv_merged = true
		}
		if f_opt_helper in sp.all_files && sp.all_files.len > 1 {
			found_opt_helper_bundled = true
		}
		if sp.label == f_opt_decl && sp.pkg_shards.len == 0 && sp.all_files == [f_opt_decl] {
			found_opt_decl_solo = true
		}
		if sp.label == f_opt_body && sp.pkg_shards.len == 0 && sp.all_files == [f_opt_body] {
			found_opt_body_solo = true
		}
	}
	assert found_kv_merged && found_opt_helper_bundled && found_opt_decl_solo && found_opt_body_solo

	emitted := assemble_mega_pkg_files(dir, GpuBundleSpec{
		label:    'src/model:cpu:l0(4)'
		pkg:      'src/model'
		mod_name: 'model'
		files:    [f_kv1, f_kv_plain, f_cfg_alias, f_cfg_plain]
	}, false) or {
		assert false, 'assemble_mega_pkg_files failed: ${err}'
		return
	}
	assert emitted.len == 5, 'expected 4 per-file tests + 1 dispatcher, got ${emitted.len}'
	assert emitted[0].filename == '_es_mega_model_0_tests.v'
	assert emitted[0].content.contains('import kv as kvmod\n')
	assert !emitted[0].content.contains('\nimport kv\n')
	assert emitted[1].filename == '_es_mega_model_1_tests.v'
	assert emitted[1].content.contains('import kv\n')
	assert !emitted[1].content.contains('import kv as kvmod')
	assert emitted[4].filename == '_es_mega_model_dispatch.v'
	assert emitted[4].content.contains('pub fn es_mega_run_src_model()')
}

fn test_mega_per_file_import_aliases_compile_and_symbol_collisions_split() {
	v_bin := os.find_abs_path_of_executable('v') or {
		assert false, 'v compiler not found'
		return
	}
	dir := make_mega_test_repo('per_file_alias')
	defer {
		os.rmdir_all(dir) or {}
	}
	os.mkdir_all(os.join_path(dir, 'src/kv/core')) or { assert false }
	os.mkdir_all(os.join_path(dir, 'src/server')) or { assert false }
	os.mkdir_all(os.join_path(dir, 'src/integration')) or { assert false }
	os.write_file(os.join_path(dir, 'src/kv/core/kv_core.v'), 'module core\n\npub fn kv_magic() int { return 77 }\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/server/srv_stub.v'), 'module server\n\npub fn srv_ok() int { return 1 }\n') or { assert false }
	f_a := 'src/integration/alias_plain_test.v'
	f_b := 'src/integration/alias_renamed_test.v'
	f_c := 'src/integration/coll_dup_test.v'
	f_d := 'src/integration/coll_const_a_test.v'
	f_e := 'src/integration/coll_const_b_test.v'
	os.write_file(os.join_path(dir, f_a), 'module integration\n\nimport kv.core\nimport server\n\nfn shared_helper() int { return core.kv_magic() + server.srv_ok() - 1 }\n\nfn test_alias_plain() { assert shared_helper() == 77 }\n') or { assert false }
	os.write_file(os.join_path(dir, f_b), 'module integration\n\nimport kv.core as kv_core\nimport server\n\nfn test_alias_renamed() { assert kv_core.kv_magic() == 77 && server.srv_ok() == 1 }\n') or { assert false }
	os.write_file(os.join_path(dir, f_c), 'module integration\n\nimport kv.core\nimport server\n\nfn shared_helper() int { return 99 }\n\nfn test_coll_dup() { assert shared_helper() == 99 && core.kv_magic() == 77 && server.srv_ok() == 1 }\n') or { assert false }
	os.write_file(os.join_path(dir, f_d), 'module integration\n\nimport kv.core\nimport server\n\nconst dup_k = 1\nstruct DupBox { v int }\n\nfn test_dup_const_a() { b := DupBox{ v: dup_k }; assert b.v == 1 && core.kv_magic() == 77 && server.srv_ok() == 1 }\n') or { assert false }
	os.write_file(os.join_path(dir, f_e), 'module integration\n\nimport kv.core as kv_core\nimport server\n\nconst dup_k = 2\nstruct DupBox { v int }\n\nfn test_dup_const_b() { b := DupBox{ v: dup_k }; assert b.v == 2 && kv_core.kv_magic() == 77 && server.srv_ok() == 1 }\n') or { assert false }

	// (a) Conflicting import aliases (kv.core vs kv.core as kv_core) pack into ONE shard and compile/pass.
	alias_specs := plan_mega_bundles(dir, [f_a, f_b], 'cpu', map[string]bool{}, map[string]TimingRecord{})
	assert alias_specs.len == 1, 'expected 1 mega shard for differing import aliases, got ${alias_specs}'
	assert alias_specs[0].pkg_shards.len == 1
	assert f_a in alias_specs[0].all_files && f_b in alias_specs[0].all_files

	mut st := new_mega_test_state(dir, v_bin)
	bin_alias := os.join_path(dir, 'cache', 'mega_alias_ok')
	job_alias := TestJob{
		idx:          0
		tfile:        alias_specs[0].label
		bin_path:     bin_alias
		cc_tier:      'tcc'
		bundle_files: alias_specs[0].all_files
		mega_shards:  alias_specs[0].pkg_shards
	}
	ok_c, _, cout := st.compile_mega_test(job_alias, 0)
	assert ok_c, 'per-file import-alias mega compile failed:\n${cout}'
	rc_ok, out_ok := run_proc_capture(bin_alias, []string{}, dir, os.environ())
	assert rc_ok == 0, 'per-file import-alias mega run failed (rc=${rc_ok}):\n${out_ok}'

	// (b) Colliding module-level fn / const / struct names MUST still split into separate layers,
	// while same-alias-different-module imports (e.g. `import kv.core` vs `import diffusion.core`)
	// pack together and compile cleanly via per-file alias disambiguation (incl. `${...}` strings).
	os.mkdir_all(os.join_path(dir, 'src/diffusion/core')) or { assert false }
	os.write_file(os.join_path(dir, 'src/diffusion/core/diff_core.v'), 'module core\n\npub fn diff_magic() int { return 88 }\n') or { assert false }
	f_diff_core := 'src/integration/diff_core_alias_test.v'
	os.write_file(os.join_path(dir, f_diff_core), "module integration\n\nimport diffusion.core\nimport server\n\nfn test_diff_core_alias() {\n\tassert core.diff_magic() == 88 && server.srv_ok() == 1\n\tassert 'v=\${core.diff_magic()}' == 'v=88'\n\tassert 'core.diff_magic()' == 'core.diff_magic()'\n}\n") or { assert false }
	u_kv_c, _ := parse_gpu_bundle_unit(dir, f_a, false, 100, false) or { assert false; return }
	u_kv_ren, _ := parse_gpu_bundle_unit(dir, f_b, false, 100, false) or { assert false; return }
	u_diff_c, _ := parse_gpu_bundle_unit(dir, f_diff_core, false, 100, false) or { assert false; return }
	assert !mega_units_conflict(&u_kv_c, &u_kv_ren), 'same module with different alias must not conflict'
	assert !mega_units_conflict(&u_kv_c, &u_diff_c), 'disambiguable same-alias-different-module must pack together'

	// Compile & run kv.core + kv.core as kv_core + diffusion.core in ONE mega-bundle shard.
	disambig_specs := plan_mega_bundles(dir, [f_a, f_b, f_diff_core], 'cpu', map[string]bool{}, map[string]TimingRecord{})
	assert disambig_specs.len == 1 && disambig_specs[0].all_files.len == 3
	bin_dis := os.join_path(dir, 'cache', 'mega_disambig_ok')
	ok_d, _, cout_d := st.compile_mega_test(TestJob{
		idx:          1
		tfile:        disambig_specs[0].label
		bin_path:     bin_dis
		cc_tier:      'tcc'
		bundle_files: disambig_specs[0].all_files
		mega_shards:  disambig_specs[0].pkg_shards
	}, 0)
	assert ok_d, 'disambiguated alias mega compile failed:\n${cout_d}'
	rc_d, out_d := run_proc_capture(bin_dis, []string{}, dir, os.environ())
	assert rc_d == 0, 'disambiguated alias mega run failed (rc=${rc_d}):\n${out_d}'

	coll_specs := plan_mega_bundles(dir, [f_a, f_b, f_c, f_d, f_e, f_diff_core], 'cpu', map[string]bool{}, map[string]TimingRecord{})
	assert coll_specs.len == 2, 'expected 2 layers due to fn/const/struct collisions, got ${coll_specs.len}'
	for sp in coll_specs {
		assert !(f_a in sp.all_files && f_c in sp.all_files), 'colliding fn shared_helper must split'
		assert !(f_d in sp.all_files && f_e in sp.all_files), 'colliding const/struct must split'
	}
}

fn test_real_repo_integration_server_layer_budget() {
	repo_root := os.real_path(os.join_path(os.dir(@FILE), '..', '..'))
	int_dir := os.join_path(repo_root, 'src', 'integration')
	assert os.is_dir(int_dir), 'expected src/integration at ${int_dir}'
	entries := os.ls(int_dir) or {
		assert false, 'failed to list ${int_dir}: ${err}'
		return
	}
	mut int_files := []string{}
	for name in entries {
		if name.ends_with('_test.v') && !name.ends_with('_gpu_test.v')
			&& !name.ends_with('_gpu_integration_test.v') && !is_transient_bundle_file(name) {
			int_files << 'src/integration/${name}'
		}
	}
	int_files.sort()
	assert int_files.len >= 50, 'expected >=50 CPU tests in src/integration, got ${int_files.len}'
	specs := plan_mega_bundles(repo_root, int_files, 'cpu', map[string]bool{}, map[string]TimingRecord{})
	mut covered := map[string]bool{}
	mut srv_layers := 0
	for sp in specs {
		if sp.label.starts_with('mega:cpu:src/integration:server:') {
			srv_layers++
		}
		for f in sp.all_files {
			covered[f] = true
		}
	}
	assert covered.len == int_files.len, 'dropped files in plan_mega_bundles: covered=${covered.len} != total=${int_files.len}'
	assert srv_layers >= 1 && srv_layers <= 4, 'expected <= 4 src/integration:server mega layers, got ${srv_layers}'
}

fn test_mega_entry_aliases_avoid_basename_collisions() {
	shards := [
		GpuBundleSpec{
			label:    'src/kv/core'
			pkg:      'src/kv/core'
			mod_name: 'core'
		},
		GpuBundleSpec{
			label:    'src/scheduler/core'
			pkg:      'src/scheduler/core'
			mod_name: 'core'
		},
		GpuBundleSpec{
			label:    'src/model/qwen4/infra'
			pkg:      'src/model/qwen4/infra'
			mod_name: 'infra'
		},
		GpuBundleSpec{
			label:    'src/scheduler/infra'
			pkg:      'src/scheduler/infra'
			mod_name: 'infra'
		},
	]
	entry_src, has_main := build_mega_entry_source(shards)
	assert !has_main
	assert entry_src.contains('import kv.core as src_kv_core\n')
	assert entry_src.contains('import scheduler.core as src_scheduler_core\n')
	assert entry_src.contains('import model.qwen4.infra as src_model_qwen4_infra\n')
	assert entry_src.contains('import scheduler.infra as src_scheduler_infra\n')
	assert entry_src.contains('\tsrc_kv_core.es_mega_run_src_kv_core()\n')
	assert entry_src.contains('\tsrc_scheduler_core.es_mega_run_src_scheduler_core()\n')
	assert entry_src.contains('\tsrc_model_qwen4_infra.es_mega_run_src_model_qwen4_infra()\n')
	assert entry_src.contains('\tsrc_scheduler_infra.es_mega_run_src_scheduler_infra()\n')
	assert !entry_src.contains('\nimport kv.core\n')
	assert !entry_src.contains('\nimport scheduler.core\n')

	// Compile & run the generated entry against minimal colliding-basename modules.
	dir := make_mega_test_repo('entry_alias_coll')
	defer {
		os.rmdir_all(dir) or {}
	}
	for sh in shards {
		pkg_dir := os.join_path(dir, sh.pkg)
		os.mkdir_all(pkg_dir) or { assert false }
		ident := mega_mod_ident(sh.pkg)
		os.write_file(os.join_path(pkg_dir, '_es_mega_${sh.mod_name}_tests.v'),
			'module ${sh.mod_name}\npub fn es_mega_run_${ident}() { assert true }\n') or {
			assert false
		}
	}
	entry_dir := os.join_path(dir, 'src', '_es_mega_entry')
	os.mkdir_all(entry_dir) or { assert false }
	entry_file := os.join_path(entry_dir, '_es_mega_entry_test.v')
	os.write_file(entry_file, entry_src) or { assert false }
	v_bin := os.find_abs_path_of_executable('v') or {
		assert false, 'v binary not found on PATH'
		return
	}
	res := os.exec([v_bin, '-cc', 'tcc', '-path', '${os.join_path(dir, "src")}:@vlib:@vmodules', 'test', entry_file])
	assert res.exit_code == 0, 'colliding-basename mega entry failed to compile/run:\n${res.output}'
}

fn test_mega_local_decls_directives_and_hard_shard_cap() {
	// 1. Method param + inline closure param shadowing are captured in local_decls.
	mut mdecls := map[string]bool{}
	extract_line_local_decls('fn (r MyRecv) handle(core Other, mut cfg Cfg) {', mut mdecls)
	assert 'r' in mdecls && 'core' in mdecls && 'cfg' in mdecls
	mut cdecls := map[string]bool{}
	extract_line_local_decls('cb := fn [ctx] (core Other) int { return core.x }', mut cdecls)
	assert 'cb' in cdecls && 'core' in cdecls

	// 2. #flag, #include, #insert, and #define lines are never rewritten by alias disambiguation.
	raw_src := '#flag -Icore.dir\n#include "core.h"\n#insert "core.inc"\n#define core.macro 1\nx := core.val()\n'
	rewritten := rewrite_import_alias_qualifiers(raw_src, {
		'core': 'es_imp_diffusion_core'
	})
	assert rewritten.contains('#flag -Icore.dir\n')
	assert rewritten.contains('#include "core.h"\n')
	assert rewritten.contains('#insert "core.inc"\n')
	assert rewritten.contains('#define core.macro 1\n')
	assert rewritten.contains('x := es_imp_diffusion_core.val()\n')

	// 3. LPT sub-sharding enforces max_units_per_shard=48 as a hard cap (1 heavy + 97 light = 98 units -> 3 shards <= 48).
	mut units := []GpuBundleUnit{cap: 98}
	units << GpuBundleUnit{
		rel:    'src/integration/u000_test.v'
		est_ms: 100000
	}
	for i := 1; i < 98; i++ {
		units << GpuBundleUnit{
			rel:    'src/integration/u${i:03}_test.v'
			est_ms: 10
		}
	}
	packed := pack_unit_shards(units, 1, true, 48)
	assert packed.len == 3, 'expected 3 shards for 98 units at cap 48, got ${packed.len}'
	mut total := 0
	for sh in packed {
		assert sh.len <= 48, 'shard len ${sh.len} exceeded hard cap 48'
		total += sh.len
	}
	assert total == 98
}
