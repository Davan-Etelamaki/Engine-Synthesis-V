// Scope: Unit and sabotage tests for --mode ccov CLI validation, single-tier
// cross-package mega-bundling with collision isolation, pass-cache disabling,
// target-map SHA-256 cache-key isolation, and clang-23 compiler preference.
module main

import crypto.sha256
import os

fn compute_ccov_target_map_sha(cov_target_map string) !string {
	data := os.read_bytes(cov_target_map) or {
		return error('failed to read --cov-target-map ${cov_target_map}: ${err}')
	}
	if data.len == 0 {
		return error('--cov-target-map is empty: ${cov_target_map}')
	}
	mut hasher := sha256.new()
	hasher.write(data) or {}
	for raw_line in data.bytestr().split_into_lines() {
		parts := raw_line.trim_space().split('|')
		if parts.len == 3 {
			obj := parts[2].trim_space()
			if obj.len > 0 && os.is_file(obj) {
				obytes := os.read_bytes(obj) or {
					return error('failed to read instrumented target object ${obj}: ${err}')
				}
				hasher.write('\nobj:${obj}:'.bytes()) or {}
				hasher.write(obytes) or {}
			}
		}
	}
	return hasher.sum([]).hex()
}

fn test_ccov_cli_validation_and_timeout_clamp() {
	base := ['es_test_runner', '--repo', '/tmp/r', '--list', '/tmp/l', '--v-bin', 'v', '--mode',
		'ccov']
	// Missing all required ccov flags must fail closed.
	if _ := parse_args(base) {
		assert false, 'missing ccov flags must fail'
	}
	mut ok_args := base.clone()
	ok_args << ['--cc-wrap', '/tmp/wrap.sh', '--cov-target-map', '/tmp/map.tsv', '--cov-linked-dir',
		'/tmp/linked', '--cov-gcda-dir', '/tmp/gcda', '--timeout', '30']
	cfg := parse_args(ok_args) or {
		assert false, 'valid ccov args rejected: ${err}'
		return
	}
	assert cfg.mode == 'ccov'
	assert cfg.cache_dir.ends_with('/.v3cache/ccov_bins')
	assert pass_cache_reads_disabled(cfg)

	// Sabotage: --timeout 31 and --timeout 0 must fail closed.
	mut bad_hi := ok_args.clone()
	bad_hi[bad_hi.len - 1] = '31'
	if _ := parse_args(bad_hi) {
		assert false, '--timeout 31 must fail in ccov mode'
	}
	mut bad_zero := ok_args.clone()
	bad_zero[bad_zero.len - 1] = '0'
	if _ := parse_args(bad_zero) {
		assert false, '--timeout 0 must fail in ccov mode'
	}
}

fn test_ccov_mega_tier_and_cross_package_fusion() {
	assert mega_tier_for_pkg('ccov', 'src/model') == 'src/model'
	assert mega_tier_for_pkg('ccov', 'src/diffusion') == 'src/diffusion'
	assert mega_tier_for_pkg('ccov', 'src/server') == 'src/server'

	dir := os.join_path(os.temp_dir(), 'es_tr_ccov_${os.getpid()}')
	if os.exists(dir) {
		os.rmdir_all(dir) or { panic(err) }
	}
	os.mkdir_all(os.join_path(dir, 'src/model')) or { assert false }
	os.mkdir_all(os.join_path(dir, 'src/diffusion')) or { assert false }
	os.mkdir_all(os.join_path(dir, 'src/server')) or { assert false }
	defer {
		if os.exists(dir) {
			os.rmdir_all(dir) or { panic(err) }
		}
	}
	os.write_file(os.join_path(dir, 'src/model/a_test.v'), 'module model\nfn test_model_a() { assert true }\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, 'src/diffusion/b_test.v'), 'module diffusion\nfn test_diff_b() { assert true }\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, 'src/diffusion/b_ok_test.v'), 'module diffusion\nfn test_diff_ok() { assert true }\n') or {
		assert false
	}
	// Colliding symbol with b_test.v in same package -> must isolate into Layer 1!
	os.write_file(os.join_path(dir, 'src/diffusion/b2_test.v'), 'module diffusion\nfn test_diff_b() { assert true }\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, 'src/server/c_test.v'), 'module server\nfn test_srv_c() { assert true }\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, 'src/server/heavy_test.v'), 'module server\nfn test_srv_heavy() { _ := new_server_tool_context(0); assert true }\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, 'src/server/heavy_handler_test.v'), 'module server\nfn test_srv_handler() { _ := new_handler(0); assert true }\n') or {
		assert false
	}

	files := [
		'src/model/a_test.v',
		'src/diffusion/b_test.v',
		'src/diffusion/b_ok_test.v',
		'src/diffusion/b2_test.v',
		'src/server/c_test.v',
		'src/server/heavy_test.v',
		'src/server/heavy_handler_test.v',
	]
	specs := plan_mega_bundles(dir, files, 'ccov', map[string]bool{}, map[string]TimingRecord{})
	assert specs.len == 5, 'expected 2 src/server shards + 1 model L0 + 1 diffusion L0 + 1 colliding diffusion L1, got ${specs.len}: ${specs}'
	assert specs.any(it.all_files.len == 2 && it.all_files[0].starts_with('src/diffusion/')), 'non-colliding diffusion tests must fuse: ${specs}'
	assert specs.any(it.all_files.len == 1 && it.all_files[0].starts_with('src/diffusion/')), 'colliding diffusion test must isolate: ${specs}'
	assert specs.any(it.all_files.len == 1 && it.all_files[0] == 'src/model/a_test.v'), 'model test must stay isolated from server: ${specs}'
	assert specs.all(it.pkg_shards.len > 0), 'every ccov bundle must route through farm-patched compile_mega_test: ${specs}'
	assert specs[0].all_files[0].starts_with('src/server/'), 'LPT must schedule first src/server shard first: ${specs}'
	assert specs[1].all_files[0].starts_with('src/server/'), 'LPT must schedule second src/server shard second: ${specs}'
	mut srv_seen := map[string]bool{}
	for sf in specs[0].all_files {
		srv_seen[sf] = true
	}
	for sf in specs[1].all_files {
		srv_seen[sf] = true
	}
	assert srv_seen.len == 3 && srv_seen['src/server/c_test.v'] && srv_seen['src/server/heavy_test.v']
		&& srv_seen['src/server/heavy_handler_test.v'], '2 src/server shards must cover all 3 server tests: ${specs}'
}

fn test_ccov_target_map_key_isolation_and_clang_preference() {
	dir := os.join_path(os.temp_dir(), 'es_tr_ccov_key_${os.getpid()}')
	if os.exists(dir) {
		os.rmdir_all(dir) or { panic(err) }
	}
	os.mkdir_all(dir) or { assert false }
	defer {
		if os.exists(dir) {
			os.rmdir_all(dir) or { panic(err) }
		}
	}
	mpath := os.join_path(dir, 'targets.tsv')
	os.write_file(mpath, 'kernels/cpu/a.c\t1\n') or { assert false }
	sha1 := compute_ccov_target_map_sha(mpath) or {
		assert false, 'sha1 failed: ${err}'
		return
	}
	os.write_file(mpath, 'kernels/cpu/b.c\t1\n') or { assert false }
	sha2 := compute_ccov_target_map_sha(mpath) or {
		assert false, 'sha2 failed: ${err}'
		return
	}
	assert sha1.len == 64 && sha2.len == 64 && sha1 != sha2

	wpath := os.join_path(dir, 'cov_wrap.sh')
	os.write_file(wpath, '#!/bin/sh\necho v1\n') or { assert false }
	wsha1 := compute_ccov_wrap_sha(wpath) or {
		assert false, 'wsha1 failed: ${err}'
		return
	}
	os.write_file(wpath, '#!/bin/sh\necho v2\n') or { assert false }
	wsha2 := compute_ccov_wrap_sha(wpath) or {
		assert false, 'wsha2 failed: ${err}'
		return
	}
	assert wsha1.len == 64 && wsha2.len == 64 && wsha1 != wsha2

	cfg := RunnerConfig{
		mode:           'ccov'
		cc_wrap:        wpath
		cov_target_map: mpath
		cov_linked_dir: '/tmp/linked'
		cov_gcda_dir:   '/tmp/gcda'
	}
	assert build_ccov_cache_key_suffix(cfg, sha1, wsha1, 'clang-23') != build_ccov_cache_key_suffix(cfg,
		sha2, wsha1, 'clang-23')
	assert build_ccov_cache_key_suffix(cfg, sha1, wsha1, 'clang-23') != build_ccov_cache_key_suffix(cfg,
		sha1, wsha2, 'clang-23')
	assert build_ccov_cache_key_suffix(cfg, sha1, wsha1, 'clang-23') != build_ccov_cache_key_suffix(cfg,
		sha1, wsha1, 'gcc')
	cfg_other_linked := RunnerConfig{
		...cfg
		cov_linked_dir: '/tmp/other_random_linked_dir'
	}
	assert build_ccov_cache_key_suffix(cfg, sha1, wsha1, 'clang-23') == build_ccov_cache_key_suffix(cfg_other_linked,
		sha1, wsha1, 'clang-23')

	// Verify compiler preference selects clang-23 over gcc whenever clang-23 is on PATH.
	if _ := os.find_abs_path_of_executable('clang-23') {
		assert resolve_preferred_cc() == 'clang-23'
		mut args := []string{}
		append_preferred_cc_args('gcc_o0', mut args)
		assert args.len == 4 && args[1] == 'clang-23' && args[3] == '-O0'
	}
	// Verify resolve_libgcov_arg prefers gcc's libgcov.a over clang-23's version.
	if gcc_path := os.find_abs_path_of_executable('gcc') {
		gres := os.exec([gcc_path, '-print-file-name=libgcov.a'])
		expected_libgcov := gres.output.trim_space()
		if gres.exit_code == 0 && expected_libgcov.len > 0 && expected_libgcov != 'libgcov.a'
			&& os.is_file(expected_libgcov) {
			assert resolve_libgcov_arg('clang-23') == expected_libgcov
		}
	}
}

fn test_ccov_cacheable_system_cc_farm_patch_and_link_verify() {
	dir := os.join_path(os.temp_dir(), 'es_tr_ccov_farm_${os.getpid()}')
	if os.exists(dir) {
		os.rmdir_all(dir) or { panic(err) }
	}
	os.mkdir_all(os.join_path(dir, 'repo/src/mod')) or { assert false }
	os.mkdir_all(os.join_path(dir, 'farm/src/mod')) or { assert false }
	os.mkdir_all(os.join_path(dir, 'linked')) or { assert false }
	defer {
		if os.exists(dir) {
			os.rmdir_all(dir) or { panic(err) }
		}
	}

	// Shell wrapper script must NEVER pass is_cacheable_system_cc (disables v3_thirdparty_objs).
	fake_wrap := os.join_path(dir, 'cov_wrap.sh')
	os.write_file(fake_wrap, '#!/bin/sh\nexec /usr/bin/gcc "\$@"\n') or { assert false }
	assert !is_cacheable_system_cc(fake_wrap)
	if os.is_file('/usr/bin/clang-18') {
		assert is_cacheable_system_cc('/usr/bin/clang-18')
	}
	cache_cc := resolve_cacheable_ccov_cc()
	assert is_cacheable_system_cc(cache_cc), 'expected cacheable system ELF cc, got ${cache_cc}'
	assert resolve_effective_ccov_link_cc('') == cache_cc
	assert resolve_effective_ccov_link_cc('   ') == cache_cc
	assert resolve_effective_ccov_link_cc('/tmp/mock_cc') == '/tmp/mock_cc'
	if gcc_abs := os.find_abs_path_of_executable('gcc') {
		resolved_gcc := resolve_effective_ccov_link_cc('gcc')
		assert resolved_gcc == gcc_abs
		if gcc_abs.starts_with('/usr/bin/') {
			assert is_cacheable_system_cc(resolved_gcc), 'resolved gcc must pass is_cacheable_system_cc: ${resolved_gcc}'
		}
	}

	// Farm patch must rewrite only the symlinked farm copy, preserve sibling flags,
	// leave repo intact, and NOT match /es_demo.c_helper (token-boundary exact match).
	orig_v := os.join_path(dir, 'repo/src/mod/k.v')
	orig_txt := 'module mod\n#flag -I @VMODROOT/kernels/include\n#flag @VMODROOT/kernels/cpu/es_demo.c_helper\n#flag @VMODROOT/kernels/cpu/es_demo.c -lm\n'
	os.write_file(orig_v, orig_txt) or { assert false }
	farm_v := os.join_path(dir, 'farm/src/mod/k.v')
	os.symlink(orig_v, farm_v) or { assert false }
	fake_obj := os.join_path(dir, 'es_demo.o')
	os.write_file(fake_obj, 'obj') or { assert false }
	patched := patch_farm_for_ccov(os.join_path(dir, 'farm'), [
		CcovTargetEntry{
			base:        'es_demo'
			target_file: '/unused/es_demo.c'
			obj_file:    fake_obj
		},
	]) or {
		assert false, 'patch_farm_for_ccov failed: ${err}'
		return
	}
	assert patched == ['es_demo']
	assert (os.read_file(orig_v) or { '' }) == orig_txt
	assert !os.is_link(farm_v)
	farm_txt := os.read_file(farm_v) or { '' }
	assert farm_txt.contains('#flag ${fake_obj} -lm'), 'must preserve trailing flags: ${farm_txt}'
	assert farm_txt.contains('#flag @VMODROOT/kernels/cpu/es_demo.c_helper'), 'must not match prefix es_demo.c_helper: ${farm_txt}'
	assert !farm_txt.contains('/es_demo.c '), 'must replace exact /es_demo.c token: ${farm_txt}'

	// Sabotage + positive check on verify_and_mark_ccov_linked using real gcc/gcov .o.
	gcc_bin := os.find_abs_path_of_executable('gcc') or { return }
	c_src := os.join_path(dir, 'es_live_cov.c')
	c_obj := os.join_path(dir, 'es_live_cov.o')
	c_uninst := os.join_path(dir, 'es_uninst.o')
	c_bin := os.join_path(dir, 'es_live_bin')
	c_empty_bin := os.join_path(dir, 'es_empty_bin')
	main_c := os.join_path(dir, 'main.c')
	empty_c := os.join_path(dir, 'empty.c')
	os.write_file(c_src, 'int es_live_cov_fn(int x) { return x > 0 ? x + 1 : 0; }\n') or { assert false }
	os.write_file(main_c, 'int es_live_cov_fn(int x); int main(void) { return es_live_cov_fn(2) == 3 ? 0 : 1; }\n') or {
		assert false
	}
	os.write_file(empty_c, 'int main(void) { return 0; }\n') or { assert false }
	assert os.exec([gcc_bin, '-O0', '-fprofile-arcs', '-ftest-coverage', '-fprofile-update=atomic',
		'-c', c_src, '-o', c_obj]).exit_code == 0
	assert os.exec([gcc_bin, '-O0', '-c', c_src, '-o', c_uninst]).exit_code == 0
	assert os.exec([gcc_bin, '-O0', '-fprofile-arcs', '-ftest-coverage', main_c, c_obj, '-o', c_bin]).exit_code == 0
	assert os.exec([gcc_bin, '-O0', empty_c, '-o', c_empty_bin]).exit_code == 0

	tmap_ok := os.join_path(dir, 'tmap_ok.tsv')
	os.write_file(tmap_ok, 'es_live_cov|${c_src}|${c_obj}\n') or { assert false }
	tmap_uninst := os.join_path(dir, 'tmap_uninst.tsv')
	os.write_file(tmap_uninst, 'es_live_cov|${c_src}|${c_uninst}\n') or { assert false }

	linked_dir := os.join_path(dir, 'linked')
	if _ := verify_and_mark_ccov_linked(c_bin, tmap_uninst, linked_dir) {
		assert false, 'uninstrumented object must fail closed'
	}
	assert !os.exists(os.join_path(linked_dir, 'es_live_cov.linked'))
	if _ := verify_and_mark_ccov_linked(c_empty_bin, tmap_ok, linked_dir) {
		assert false, 'binary missing instrumented target must fail closed'
	}
	assert !os.exists(os.join_path(linked_dir, 'es_live_cov.linked'))
	verify_and_mark_ccov_linked(c_bin, tmap_ok, linked_dir) or {
		assert false, 'valid instrumented binary rejected: ${err}'
		return
	}
	assert os.is_file(os.join_path(linked_dir, 'es_live_cov.linked'))

	// Changing object bytes at the same path must change compute_ccov_target_map_sha.
	sha_a := compute_ccov_target_map_sha(tmap_ok) or { '' }
	os.write_file(c_obj, 'changed_obj_bytes') or { assert false }
	sha_b := compute_ccov_target_map_sha(tmap_ok) or { '' }
	assert sha_a.len == 64 && sha_b.len == 64 && sha_a != sha_b

	// Per-job ccov target hash invariance + sabotage proof:
	// Adding/removing an unrelated target or changing ephemeral TMP_DIR path MUST NOT
	// change the job's hash, whereas modifying a linked target .o MUST change it.
	job_repo := os.join_path(dir, 'job_repo')
	os.mkdir_all(os.join_path(job_repo, 'src/mod')) or { assert false }
	os.write_file(os.join_path(job_repo, 'src/mod/linked.v'), 'module mod\n#flag @VMODROOT/kernels/cpu/es_linked.c\n') or {
		assert false
	}
	os.write_file(os.join_path(job_repo, 'src/mod/t_test.v'), 'module mod\nfn test_t() { assert true }\n') or {
		assert false
	}
	obj_linked := os.join_path(dir, 'es_linked.o')
	obj_other := os.join_path(dir, 'es_other.o')
	os.write_file(obj_linked, 'linked_v1') or { assert false }
	os.write_file(obj_other, 'other_v1') or { assert false }
	t_linked_1 := CcovTargetEntry{
		base:        'es_linked'
		target_file: '/tmp/run1/kernels/cpu/es_linked.c'
		obj_file:    obj_linked
	}
	t_linked_2 := CcovTargetEntry{
		base:        'es_linked'
		target_file: '/tmp/run2_different/kernels/cpu/es_linked.c'
		obj_file:    obj_linked
	}
	t_other := CcovTargetEntry{
		base:        'es_other'
		target_file: '/tmp/run2_different/kernels/cpu/es_other.c'
		obj_file:    obj_other
	}
	pkg_nt := {
		'src/mod': ['src/mod/linked.v']
	}
	shas_1 := load_ccov_target_obj_shas([t_linked_1]) or {
		assert false, 'load shas_1 failed: ${err}'
		return
	}
	shas_2 := load_ccov_target_obj_shas([t_linked_2, t_other]) or {
		assert false, 'load shas_2 failed: ${err}'
		return
	}
	mut memo_1 := map[string][]string{}
	mut memo_2 := map[string][]string{}
	jsha_1 := collect_job_ccov_map_sha(job_repo, ['src/mod/t_test.v'], ['src/mod'], pkg_nt,
		[t_linked_1], shas_1, mut memo_1)
	jsha_2 := collect_job_ccov_map_sha(job_repo, ['src/mod/t_test.v'], ['src/mod'], pkg_nt,
		[t_linked_2, t_other], shas_2, mut memo_2)
	assert jsha_1.len == 64 && jsha_1 == jsha_2, 'unrelated target or TMP_DIR path changed job hash: ${jsha_1} vs ${jsha_2}'
	// Sabotage: modify the actually-linked .o bytes -> hash MUST change.
	os.write_file(obj_linked, 'linked_v2_sabotaged') or { assert false }
	shas_3 := load_ccov_target_obj_shas([t_linked_1, t_other]) or {
		assert false, 'load shas_3 failed: ${err}'
		return
	}
	mut memo_3 := map[string][]string{}
	jsha_3 := collect_job_ccov_map_sha(job_repo, ['src/mod/t_test.v'], ['src/mod'], pkg_nt,
		[t_linked_1, t_other], shas_3, mut memo_3)
	assert jsha_3.len == 64 && jsha_3 != jsha_1, 'modifying linked .o failed to invalidate job hash'

	// Verify patch_farm_for_ccov rewrites #flag inside generated _es_mega_*_tests.v too.
	mega_farm := os.join_path(dir, 'mega_farm')
	os.mkdir_all(os.join_path(mega_farm, 'src/mod')) or { assert false }
	mega_v := os.join_path(mega_farm, 'src/mod/_es_mega_mod_tests.v')
	os.write_file(mega_v, 'module mod\n#flag\t"@VMODROOT/kernels/cpu/es_linked.c"\n') or {
		assert false
	}
	mpatched := patch_farm_for_ccov(mega_farm, [t_linked_1]) or {
		assert false, 'patch_farm_for_ccov mega failed: ${err}'
		return
	}
	assert mpatched == ['es_linked']
	assert (os.read_file(mega_v) or { '' }).contains('#flag ${obj_linked}')

	// Verify ES_COV_GCOV_LINK_ARG / ES_COV_LLD_FLAG / ES_COV_CCACHE_BIN / link_cc digest
	// invalidate build_ccov_cache_key_suffix while ES_COV_LINKED_DIR does not.
	prev_gcov := os.getenv_opt('ES_COV_GCOV_LINK_ARG')
	prev_lld := os.getenv_opt('ES_COV_LLD_FLAG')
	prev_ccache := os.getenv_opt('ES_COV_CCACHE_BIN')
	prev_linked := os.getenv_opt('ES_COV_LINKED_DIR')
	defer {
		if v := prev_gcov {
			os.setenv('ES_COV_GCOV_LINK_ARG', v, true)
		} else {
			os.unsetenv('ES_COV_GCOV_LINK_ARG')
		}
		if v := prev_lld {
			os.setenv('ES_COV_LLD_FLAG', v, true)
		} else {
			os.unsetenv('ES_COV_LLD_FLAG')
		}
		if v := prev_ccache {
			os.setenv('ES_COV_CCACHE_BIN', v, true)
		} else {
			os.unsetenv('ES_COV_CCACHE_BIN')
		}
		if v := prev_linked {
			os.setenv('ES_COV_LINKED_DIR', v, true)
		} else {
			os.unsetenv('ES_COV_LINKED_DIR')
		}
	}
	fake_cc := os.join_path(dir, 'fake_link_cc')
	os.write_file(fake_cc, 'cc_bin_v1') or { assert false }
	kcfg := RunnerConfig{
		mode:           'ccov'
		cc_wrap:        fake_wrap
		cov_target_map: tmap_ok
	}
	os.setenv('ES_COV_GCOV_LINK_ARG', '-lgcov_a', true)
	os.setenv('ES_COV_LLD_FLAG', '-fuse-ld=lld', true)
	os.setenv('ES_COV_CCACHE_BIN', '/usr/bin/ccache', true)
	os.setenv('ES_COV_LINKED_DIR', '/tmp/linked_1', true)
	ks_base := build_ccov_cache_key_suffix(kcfg, jsha_1, 'wrapsha', fake_cc)
	os.setenv('ES_COV_LINKED_DIR', '/tmp/linked_2', true)
	assert build_ccov_cache_key_suffix(kcfg, jsha_1, 'wrapsha', fake_cc) == ks_base
	os.setenv('ES_COV_GCOV_LINK_ARG', '-lgcov_b', true)
	assert build_ccov_cache_key_suffix(kcfg, jsha_1, 'wrapsha', fake_cc) != ks_base
	os.setenv('ES_COV_GCOV_LINK_ARG', '-lgcov_a', true)
	os.setenv('ES_COV_LLD_FLAG', '-fuse-ld=bfd', true)
	assert build_ccov_cache_key_suffix(kcfg, jsha_1, 'wrapsha', fake_cc) != ks_base
	os.setenv('ES_COV_LLD_FLAG', '-fuse-ld=lld', true)
	os.setenv('ES_COV_CCACHE_BIN', '/opt/ccache2', true)
	assert build_ccov_cache_key_suffix(kcfg, jsha_1, 'wrapsha', fake_cc) != ks_base
	os.setenv('ES_COV_CCACHE_BIN', '/usr/bin/ccache', true)
	os.write_file(fake_cc, 'cc_bin_v2_updated') or { assert false }
	assert build_ccov_cache_key_suffix(kcfg, jsha_1, 'wrapsha', fake_cc) != ks_base
}
