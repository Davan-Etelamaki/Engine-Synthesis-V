// Scope: Unit tests for per-target diff-graph dependency hashing, symbol->.o
// resolution with fail-closed fallback, hard <50% CPU concurrency clamping,
// and instant fail_fast child termination inside es_test_runner.
module main

import crypto.sha256
import os
import time

fn make_dep_test_dir(tag string) string {
	dir := os.join_path(os.temp_dir(), 'es_tr_dep_test_${os.getpid()}_${tag}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or {}
	return dir
}

fn build_test_dep_graph(dir string, rels []string) DepGraph {
	mut fh := map[string]string{}
	mut fm := map[string]DepFileMeta{}
	for rel in rels {
		h, _, _, dm := hash_file_with_meta(os.join_path(dir, rel)) or {
			assert false, 'hash_file_with_meta failed for ${rel}: ${err}'
			continue
		}
		fh[rel] = h
		fm[rel] = dm
	}
	return new_dep_graph(fh, fm)
}

fn test_clamp_jobs_hard_under_50_percent_and_env_cap() {
	// 32-thread host: default 6, hard ceiling 15 (< 50%).
	assert clamp_jobs(0, false, 32, '') == 6
	assert clamp_jobs(32, true, 32, '') == 15
	assert clamp_jobs(16, true, 32, '') == 15
	assert clamp_jobs(15, true, 32, '') == 15
	assert clamp_jobs(8, true, 32, '') == 8
	assert clamp_jobs(0, true, 32, '') == 1
	// ESV_MAX_TOTAL_JOBS lowers further but never raises above hard ceiling.
	assert clamp_jobs(12, true, 32, '4') == 4
	assert clamp_jobs(32, true, 32, '24') == 15
	// Small hosts.
	assert clamp_jobs(0, false, 8, '') == 2
	assert clamp_jobs(8, true, 8, '') == 3
	assert clamp_jobs(4, true, 4, '') == 1
	assert clamp_jobs(2, true, 2, '') == 1
	assert clamp_jobs(4, true, 1, '') == 1
}

fn test_closure_c_dep_hash_gdn_header_isolation() {
	dir := make_dep_test_dir('cdep')
	defer {
		os.rmdir_all(dir) or {}
	}
	os.mkdir_all(os.join_path(dir, 'src', 'tokenizer')) or { assert false }
	os.mkdir_all(os.join_path(dir, 'src', 'model')) or { assert false }
	os.mkdir_all(os.join_path(dir, 'kernels', 'include', 'es_kernels')) or { assert false }
	os.mkdir_all(os.join_path(dir, 'tests', 'cuda', 'common')) or { assert false }
	os.mkdir_all(os.join_path(dir, 'tests', 'cuda', 'kv')) or { assert false }

	os.write_file(os.join_path(dir, 'v.mod'), "Module { name: 'es' }\n") or { assert false }
	os.write_file(os.join_path(dir, 'src', 'tokenizer', 'tok.v'), 'module tokenizer\npub fn enc() int { return 1 }\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, 'src', 'tokenizer', 'tok_test.v'), 'module tokenizer\nfn test_t() { assert enc() == 1 }\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, 'src', 'model', 'gdn.v'), [
		'module model',
		'#flag -I @VMODROOT/kernels/include',
		'#include <es_kernels/gdn.h>',
		'fn C.es_gdn_step()',
		'pub fn step() { C.es_gdn_step() }',
	].join('\n') + '\n') or { assert false }
	os.write_file(os.join_path(dir, 'src', 'model', 'gdn_test.v'), 'module model\nfn test_g() { step() }\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, 'kernels', 'include', 'es_kernels', 'types.h'), 'typedef int es_i32;\n') or {
		assert false
	}
	gdn_h := os.join_path(dir, 'kernels', 'include', 'es_kernels', 'gdn.h')
	os.write_file(gdn_h, '#include "types.h"\nvoid es_gdn_step(void);\n') or { assert false }
	os.write_file(os.join_path(dir, 'kernels', 'include', 'es_kernels', 'kv_cache.h'), '#include "types.h"\nvoid es_kv_step(void);\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, 'tests', 'cuda', 'common', 'test_common.cuh'), 'inline int ok() { return 0; }\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, 'tests', 'cuda', 'kv', 'test_kv.cu'), [
		'#include "test_common.cuh"',
		'#include "es_kernels/kv_cache.h"',
		'int main() { es_kv_step(); return ok(); }',
	].join('\n') + '\n') or { assert false }

	rels := [
		'v.mod',
		'src/tokenizer/tok.v',
		'src/tokenizer/tok_test.v',
		'src/model/gdn.v',
		'src/model/gdn_test.v',
		'kernels/include/es_kernels/types.h',
		'kernels/include/es_kernels/gdn.h',
		'kernels/include/es_kernels/kv_cache.h',
		'tests/cuda/common/test_common.cuh',
		'tests/cuda/kv/test_kv.cu',
	]
	mut pkg_files := map[string][]string{}
	pkg_files['src/tokenizer'] = ['src/tokenizer/tok.v']
	pkg_files['src/model'] = ['src/model/gdn.v']

	g1 := build_test_dep_graph(dir, rels)
	tok_h1 := g1.closure_c_dep_hash('cpu', ['src/tokenizer/tok_test.v'], ['src/tokenizer'],
		pkg_files)
	gdn_h1 := g1.closure_c_dep_hash('cpu', ['src/model/gdn_test.v'], ['src/model'], pkg_files)
	kv_cu_h1, kv_hdrs := g1.cuda_proof_header_hash('tests/cuda/kv/test_kv.cu')
	assert 'kernels/include/es_kernels/kv_cache.h' in kv_hdrs
	assert 'kernels/include/es_kernels/types.h' in kv_hdrs
	assert 'kernels/include/es_kernels/gdn.h' !in kv_hdrs

	// Sabotage edit: modify gdn.h.
	os.write_file(gdn_h, '#include "types.h"\nvoid es_gdn_step(void); /* v2 */\n') or {
		assert false
	}
	g2 := build_test_dep_graph(dir, rels)
	tok_h2 := g2.closure_c_dep_hash('cpu', ['src/tokenizer/tok_test.v'], ['src/tokenizer'],
		pkg_files)
	gdn_h2 := g2.closure_c_dep_hash('cpu', ['src/model/gdn_test.v'], ['src/model'], pkg_files)
	kv_cu_h2, _ := g2.cuda_proof_header_hash('tests/cuda/kv/test_kv.cu')

	assert tok_h1 == tok_h2, 'editing gdn.h must NOT change src/tokenizer key'
	assert kv_cu_h1 == kv_cu_h2, 'editing gdn.h must NOT change kv CUDA proof header key'
	assert gdn_h1 != gdn_h2, 'editing gdn.h MUST change src/model GDN key'

	// Transitive header edit: modify types.h -> must invalidate both GDN and KV proof.
	os.write_file(os.join_path(dir, 'kernels', 'include', 'es_kernels', 'types.h'), 'typedef long long es_i64;\n') or {
		assert false
	}
	g3 := build_test_dep_graph(dir, rels)
	tok_h3 := g3.closure_c_dep_hash('cpu', ['src/tokenizer/tok_test.v'], ['src/tokenizer'],
		pkg_files)
	gdn_h3 := g3.closure_c_dep_hash('cpu', ['src/model/gdn_test.v'], ['src/model'], pkg_files)
	kv_cu_h3, _ := g3.cuda_proof_header_hash('tests/cuda/kv/test_kv.cu')

	assert tok_h3 == tok_h1, 'editing types.h must NOT change src/tokenizer key'
	assert gdn_h3 != gdn_h2, 'editing types.h MUST change src/model GDN key'
	assert kv_cu_h3 != kv_cu_h2, 'editing types.h MUST change kv CUDA proof header key'
}

fn test_obj_sym_index_isolation_and_fail_closed_fallback() {
	dir := make_dep_test_dir('objsym')
	defer {
		os.rmdir_all(dir) or {}
	}
	obj_common := os.join_path(dir, 'build', 'obj', 'sm_test', 'common')
	obj_kv := os.join_path(dir, 'build', 'obj', 'sm_test', 'kv')
	obj_gdn := os.join_path(dir, 'build', 'obj', 'sm_test', 'gdn')
	lib_dir := os.join_path(dir, 'build', 'lib', 'sm_test')
	os.mkdir_all(obj_common) or { assert false }
	os.mkdir_all(obj_kv) or { assert false }
	os.mkdir_all(obj_gdn) or { assert false }
	os.mkdir_all(lib_dir) or { assert false }

	cc_bin := os.find_abs_path_of_executable('gcc') or {
		assert false, 'gcc required for obj sym index test'
		return
	}
	os.write_file(os.join_path(dir, 'common.c'), 'int es_common_fn(void) { return 1; }\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, 'kv.c'), 'int es_kv_fn(void) { return 2; }\n') or {
		assert false
	}
	gdn_c := os.join_path(dir, 'gdn.c')
	os.write_file(gdn_c, 'int es_gdn_fn(void) { return 3; }\n') or { assert false }

	env := os.environ()
	rc1, out1 := run_proc_capture(cc_bin, ['-c', 'common.c', '-o',
		os.join_path(obj_common, 'es_common.o')], dir, env)
	assert rc1 == 0, out1
	rc2, out2 := run_proc_capture(cc_bin, ['-c', 'kv.c', '-o', os.join_path(obj_kv, 'es_kv.o')],
		dir, env)
	assert rc2 == 0, out2
	rc3, out3 := run_proc_capture(cc_bin, ['-c', 'gdn.c', '-o', os.join_path(obj_gdn, 'es_gdn.o')],
		dir, env)
	assert rc3 == 0, out3
	os.write_file(os.join_path(lib_dir, 'libes_kernels.so'), 'dummy-so') or { assert false }

	declared := {
		'es_kv_fn':      true
		'es_gdn_fn':     true
		'es_missing_fn': true
	}

	idx1 := load_obj_sym_index(dir, lib_dir, 'sm_test', env)
	assert idx1.loaded
	assert idx1.cache_misses == 3
	kv_h1, kv_exact1 := idx1.resolve_gpu_dep_hash(['es_kv_fn'], declared, true, 'sha_full_v1')
	assert kv_exact1
	gdn_h1, gdn_exact1 := idx1.resolve_gpu_dep_hash(['es_gdn_fn'], declared, true, 'sha_full_v1')
	assert gdn_exact1

	// Fail-closed: unmapped es_* symbol MUST fall back to full local_cuda_sha.
	miss_h, miss_exact := idx1.resolve_gpu_dep_hash(['es_missing_fn'], declared, true, 'sha_full_v1')
	assert !miss_exact
	assert miss_h == 'full:sha_full_v1'

	// Within 2s racily-clean window: MUST fail closed (0 hits) instead of trusting fresh .o stat_sig.
	idx_unsettled := load_obj_sym_index(dir, lib_dir, 'sm_test', env)
	assert idx_unsettled.cache_hits == 0
	assert idx_unsettled.cache_misses == 3

	// Once settled (+5s clock): OBJ3 records persist stat_sig and warm load hits all 3 with 0 nm misses.
	settled_ns := time.now().unix_nano() + 5_000_000_000
	idx_seed := load_obj_sym_index_at(dir, lib_dir, 'sm_test', env, settled_ns)
	assert idx_seed.cache_misses == 3
	idx_warm := load_obj_sym_index_at(dir, lib_dir, 'sm_test', env, settled_ns)
	assert idx_warm.cache_hits == 3
	assert idx_warm.cache_misses == 0

	// Sabotage: rebuild ONLY gdn.o with different content -> kv hash stays identical, gdn changes.
	os.write_file(gdn_c, 'int es_gdn_fn(void) { return 999; }\n') or { assert false }
	rc4, out4 := run_proc_capture(cc_bin, ['-c', 'gdn.c', '-o', os.join_path(obj_gdn, 'es_gdn.o')],
		dir, env)
	assert rc4 == 0, out4
	os.write_file(os.join_path(lib_dir, 'libes_kernels.so'), 'dummy-so-v2') or { assert false }

	idx2 := load_obj_sym_index(dir, lib_dir, 'sm_test', env)
	kv_h2, kv_exact2 := idx2.resolve_gpu_dep_hash(['es_kv_fn'], declared, true, 'sha_full_v2')
	gdn_h2, gdn_exact2 := idx2.resolve_gpu_dep_hash(['es_gdn_fn'], declared, true, 'sha_full_v2')
	assert kv_exact2 && gdn_exact2
	assert kv_h1 == kv_h2, 'changing unrelated gdn.o must NOT change kv proof key'
	assert gdn_h1 != gdn_h2, 'changing referenced gdn.o MUST change gdn key'
}

fn test_run_proc_capture_abortable_kills_child_fast() {
	sh_bin := os.find_abs_path_of_executable('sh') or {
		assert false, 'sh not found'
		return
	}
	sw := time.new_stopwatch()
	abort_sw := time.new_stopwatch()
	rc, out := run_proc_capture_abortable(sh_bin, ['-c', 'while true; do :; done'], os.temp_dir(),
		os.environ(), fn [abort_sw] () bool {
		return abort_sw.elapsed().milliseconds() >= 60
	})
	elapsed_ms := sw.elapsed().milliseconds()
	assert rc == -9, 'expected abort rc=-9, got ${rc}'
	assert out == 'aborted'
	assert elapsed_ms < 500, 'fail_fast abort took too long: ${elapsed_ms}ms'
}

fn test_v1_to_v2_cache_promotion_and_invalidation() {
	dir := make_dep_test_dir('v1v2')
	defer {
		os.rmdir_all(dir) or {}
	}
	os.mkdir_all(os.join_path(dir, 'src', 'pkg')) or { assert false }
	os.mkdir_all(os.join_path(dir, 'cache')) or { assert false }
	os.mkdir_all(os.join_path(dir, 'pass')) or { assert false }

	mod_path := os.join_path(dir, 'src', 'pkg', 'a.v')
	test_path := os.join_path(dir, 'src', 'pkg', 'a_test.v')
	os.write_file(mod_path, 'module pkg\npub fn val() int { return 1 }\n') or { assert false }
	os.write_file(test_path, 'module pkg\nfn test_a() { assert val() == 1 }\n') or { assert false }

	h_mod, _, _, _ := hash_file_with_meta(mod_path) or {
		assert false
		return
	}
	h_test, _, _, _ := hash_file_with_meta(test_path) or {
		assert false
		return
	}
	fh1 := {
		'src/pkg/a.v':      h_mod
		'src/pkg/a_test.v': h_test
	}
	ph1 := {
		'src/pkg': h_mod
	}
	v1_hashes := LegacyV1Hashes{
		hdr_and_stub_hash:  '1111111111111111111111111111111111111111111111111111111111111111'
		cpu_kernels_c_hash: '2222222222222222222222222222222222222222222222222222222222222222'
	}
	v1_key := compute_legacy_v1_test_key('cpu', false, '/usr/bin/v', 'v1', 'tcc', '', '',
		v1_hashes, '', ['src/pkg/a_test.v'], fh1, ['src/pkg'], ph1)
	v2_key := 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
	v1_bin := os.join_path(dir, 'cache', 'a.${v1_key[..16]}')
	v2_bin := os.join_path(dir, 'cache', 'a.${v2_key[..16]}')
	os.write_file(v1_bin, '#!/bin/sh\nexit 0\n') or { assert false }

	v1_pr := pass_receipt_path(os.join_path(dir, 'pass'), 'src/pkg/a_test.v', v1_key)
	v2_pr := pass_receipt_path(os.join_path(dir, 'pass'), 'src/pkg/a_test.v', v2_key)
	pass_receipt_write_ok(v1_pr, v1_key, 42)

	// Positive: valid strict-superset v1 binary and pass receipt promote cleanly to v2.
	assert promote_file_atomic(v1_bin, v2_bin)
	assert os.is_file(v2_bin) && os.file_size(v2_bin) == os.file_size(v1_bin)
	assert promote_pass_receipt_v1_to_v2(v1_pr, v1_key, v2_pr, v2_key)
	assert pass_receipt_read_ok(v2_pr, v2_key)

	// Sabotage: mutate a single referenced file -> v1 key changes, old v1 receipt MUST NOT promote.
	os.write_file(mod_path, 'module pkg\npub fn val() int { return 2 }\n') or { assert false }
	h_mod2, _, _, _ := hash_file_with_meta(mod_path) or {
		assert false
		return
	}
	fh2 := {
		'src/pkg/a.v':      h_mod2
		'src/pkg/a_test.v': h_test
	}
	ph2 := {
		'src/pkg': h_mod2
	}
	v1_key_after := compute_legacy_v1_test_key('cpu', false, '/usr/bin/v', 'v1', 'tcc', '', '',
		v1_hashes, '', ['src/pkg/a_test.v'], fh2, ['src/pkg'], ph2)
	assert v1_key_after != v1_key
	v1_pr_after := pass_receipt_path(os.join_path(dir, 'pass'), 'src/pkg/a_test.v', v1_key_after)
	v2_pr_after := pass_receipt_path(os.join_path(dir, 'pass'), 'src/pkg/a_test.v',
		'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb')
	assert !promote_pass_receipt_v1_to_v2(v1_pr_after, v1_key_after, v2_pr_after,
		'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb')
	assert !os.exists(v2_pr_after)
}

fn test_transitive_obj_bfs_and_elf_pass_key_separation() {
	dir := make_dep_test_dir('objbfs')
	defer {
		os.rmdir_all(dir) or {}
	}
	obj_diff := os.join_path(dir, 'build', 'obj', 'sm_bfs', 'diffusion')
	obj_gr := os.join_path(dir, 'build', 'obj', 'sm_bfs', 'gr_mix')
	lib_dir := os.join_path(dir, 'build', 'lib', 'sm_bfs')
	os.mkdir_all(obj_diff) or { assert false }
	os.mkdir_all(obj_gr) or { assert false }
	os.mkdir_all(lib_dir) or { assert false }

	cc_bin := os.find_abs_path_of_executable('gcc') or {
		assert false, 'gcc required for transitive obj bfs test'
		return
	}
	os.write_file(os.join_path(dir, 'diff_helper.c'), 'int _ZN16es_diff_internal6helperEv(void) { return 10; }\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, 'diff_entry.c'), 'extern int _ZN16es_diff_internal6helperEv(void);\nint es_diff_entry(void) { return _ZN16es_diff_internal6helperEv(); }\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, 'gr_mix.c'), 'int es_gr_mix_step(void) { return 42; }\n') or {
		assert false
	}
	env := os.environ()
	for pair in [
		['diff_helper.c', os.join_path(obj_diff, 'diff_helper.o')],
		['diff_entry.c', os.join_path(obj_diff, 'diff_entry.o')],
		['gr_mix.c', os.join_path(obj_gr, 'gr_mix.o')],
	] {
		rc, out := run_proc_capture(cc_bin, ['-c', pair[0], '-o', pair[1]], dir, env)
		assert rc == 0, out
	}
	os.write_file(os.join_path(lib_dir, 'libes_kernels.so'), 'so-v1') or { assert false }

	// Also prove nm -u parsing strips symbol versions and filters strictly to es_*.
	parsed := parse_nm_undef_es_syms('                 U printf@GLIBC_2.2.5\n                 U es_diff_entry\n                 U es_diff_entry\n                 U es_cast_bf16_to_f16@ES_1\n')
	assert parsed == ['es_cast_bf16_to_f16', 'es_diff_entry']

	declared := map[string]bool{}
	compile_key := 'cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc'

	idx1 := load_obj_sym_index(dir, lib_dir, 'sm_bfs', env)
	assert idx1.loaded
	diff_h1, diff_ok1 := idx1.resolve_gpu_dep_hash(['es_diff_entry'], declared, true, 'sha_v1')
	gr_h1, gr_ok1 := idx1.resolve_gpu_dep_hash(['es_gr_mix_step'], declared, true, 'sha_v1')
	assert diff_ok1 && gr_ok1
	diff_pk1 := compute_gpu_pass_key(compile_key, lib_dir, diff_h1)
	gr_pk1 := compute_gpu_pass_key(compile_key, lib_dir, gr_h1)

	// Sabotage 1: mutate ONLY indirect helper diff_helper.c (NOT directly called by test).
	// -> diff transitive BFS hash & pass_key MUST change; gr_mix MUST stay identical;
	// -> compile_key stays untouched (zero binary recompile!).
	os.write_file(os.join_path(dir, 'diff_helper.c'), 'int _ZN16es_diff_internal6helperEv(void) { return 777; }\n') or {
		assert false
	}
	rc_h, out_h := run_proc_capture(cc_bin, ['-c', 'diff_helper.c', '-o',
		os.join_path(obj_diff, 'diff_helper.o')], dir, env)
	assert rc_h == 0, out_h
	os.write_file(os.join_path(lib_dir, 'libes_kernels.so'), 'so-v2') or { assert false }

	idx2 := load_obj_sym_index(dir, lib_dir, 'sm_bfs', env)
	diff_h2, diff_ok2 := idx2.resolve_gpu_dep_hash(['es_diff_entry'], declared, true, 'sha_v2')
	gr_h2, gr_ok2 := idx2.resolve_gpu_dep_hash(['es_gr_mix_step'], declared, true, 'sha_v2')
	assert diff_ok2 && gr_ok2
	assert diff_h2 != diff_h1, 'transitive .o -> .o BFS must catch indirect diff_helper.o edit'
	assert compute_gpu_pass_key(compile_key, lib_dir, diff_h2) != diff_pk1
	assert gr_h2 == gr_h1, 'disjoint gr_mix.o must be unaffected by diff_helper.o edit'
	assert compute_gpu_pass_key(compile_key, lib_dir, gr_h2) == gr_pk1

	// Sabotage 2: mutate ONLY gr_mix.c -> diffusion stays identical, gr_mix changes.
	os.write_file(os.join_path(dir, 'gr_mix.c'), 'int es_gr_mix_step(void) { return 999; }\n') or {
		assert false
	}
	rc_g, out_g := run_proc_capture(cc_bin, ['-c', 'gr_mix.c', '-o',
		os.join_path(obj_gr, 'gr_mix.o')], dir, env)
	assert rc_g == 0, out_g
	os.write_file(os.join_path(lib_dir, 'libes_kernels.so'), 'so-v3') or { assert false }

	idx3 := load_obj_sym_index(dir, lib_dir, 'sm_bfs', env)
	diff_h3, _ := idx3.resolve_gpu_dep_hash(['es_diff_entry'], declared, true, 'sha_v3')
	gr_h3, _ := idx3.resolve_gpu_dep_hash(['es_gr_mix_step'], declared, true, 'sha_v3')
	assert diff_h3 == diff_h2, 'disjoint diffusion must be unaffected by gr_mix.o edit'
	assert gr_h3 != gr_h2, 'gr_mix must be invalidated by gr_mix.o edit'

	// Prove .esyms sidecar extraction works on a real linked binary.
	os.write_file(os.join_path(dir, 'probe.c'), 'extern int es_diff_entry(void);\nint main(void) { return es_diff_entry(); }\n') or {
		assert false
	}
	so_real := os.join_path(dir, 'libdummy_es.so')
	rc_so, out_so := run_proc_capture(cc_bin, ['-shared', '-fPIC', 'diff_helper.c',
		'diff_entry.c', '-o', so_real], dir, env)
	assert rc_so == 0, out_so
	bin_real := os.join_path(dir, 'probe_bin')
	rc_bin, out_bin := run_proc_capture(cc_bin, ['probe.c', '-L', dir, '-ldummy_es',
		'-o', bin_real], dir, env)
	assert rc_bin == 0, out_bin
	esyms := read_or_extract_bin_es_syms(bin_real, dir, env) or {
		assert false, 'read_or_extract_bin_es_syms failed: ${err}'
		return
	}
	assert esyms == ['es_diff_entry']
	assert os.is_file('${bin_real}.esyms')
}

fn test_common_objs_strict_scope_isolation() {
	dir := make_dep_test_dir('common_scope')
	defer {
		os.rmdir_all(dir) or {}
	}
	obj_common := os.join_path(dir, 'build', 'obj', 'sm_cscope', 'common')
	obj_kv := os.join_path(dir, 'build', 'obj', 'sm_cscope', 'kv')
	lib_dir := os.join_path(dir, 'build', 'lib', 'sm_cscope')
	os.mkdir_all(obj_common) or { assert false }
	os.mkdir_all(obj_kv) or { assert false }
	os.mkdir_all(lib_dir) or { assert false }

	cc_bin := os.find_abs_path_of_executable('gcc') or {
		assert false, 'gcc required for common_objs scope test'
		return
	}
	os.write_file(os.join_path(dir, 'es_host_mem.c'), 'int es_host_mem_fn(void) { return 1; }\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, 'es_lmhead_fused_nvfp4.c'), 'int es_lmhead_fused_nvfp4(void) { return 2; }\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, 'es_kv.c'), 'int es_kv_only(void) { return 3; }\n') or {
		assert false
	}
	env := os.environ()
	for pair in [
		['es_host_mem.c', os.join_path(obj_common, 'es_host_mem.o')],
		['es_lmhead_fused_nvfp4.c', os.join_path(obj_common, 'es_lmhead_fused_nvfp4.o')],
		['es_kv.c', os.join_path(obj_kv, 'es_kv.o')],
	] {
		rc, out := run_proc_capture(cc_bin, ['-c', pair[0], '-o', pair[1]], dir, env)
		assert rc == 0, out
	}
	os.write_file(os.join_path(lib_dir, 'libes_kernels.so'), 'so-v1') or { assert false }

	declared := map[string]bool{}
	idx1 := load_obj_sym_index(dir, lib_dir, 'sm_cscope', env)
	assert idx1.common_objs == ['common/es_host_mem.o']
	lm_h1, lm_ok1 := idx1.resolve_gpu_dep_hash(['es_lmhead_fused_nvfp4'], declared, true, 'sha_v1')
	kv_h1, kv_ok1 := idx1.resolve_gpu_dep_hash(['es_kv_only'], declared, true, 'sha_v1')
	assert lm_ok1 && kv_ok1

	// (a)+(b) Editing common/es_lmhead_fused_nvfp4.o invalidates its caller but NOT unrelated kv target.
	os.write_file(os.join_path(dir, 'es_lmhead_fused_nvfp4.c'), 'int es_lmhead_fused_nvfp4(void) { return 99; }\n') or {
		assert false
	}
	rc_lm, out_lm := run_proc_capture(cc_bin, ['-c', 'es_lmhead_fused_nvfp4.c', '-o',
		os.join_path(obj_common, 'es_lmhead_fused_nvfp4.o')], dir, env)
	assert rc_lm == 0, out_lm
	os.write_file(os.join_path(lib_dir, 'libes_kernels.so'), 'so-v2') or { assert false }

	idx2 := load_obj_sym_index(dir, lib_dir, 'sm_cscope', env)
	lm_h2, lm_ok2 := idx2.resolve_gpu_dep_hash(['es_lmhead_fused_nvfp4'], declared, true, 'sha_v2')
	kv_h2, kv_ok2 := idx2.resolve_gpu_dep_hash(['es_kv_only'], declared, true, 'sha_v2')
	assert lm_ok2 && kv_ok2
	assert lm_h2 != lm_h1, 'editing common/es_lmhead_fused_nvfp4.o MUST invalidate its caller'
	assert kv_h2 == kv_h1, 'editing common/es_lmhead_fused_nvfp4.o must NOT invalidate unrelated kv target'

	// (c) Editing common/es_host_mem.o (true runtime-state common obj) MUST invalidate BOTH.
	os.write_file(os.join_path(dir, 'es_host_mem.c'), 'int es_host_mem_fn(void) { return 88; }\n') or {
		assert false
	}
	rc_hm, out_hm := run_proc_capture(cc_bin, ['-c', 'es_host_mem.c', '-o',
		os.join_path(obj_common, 'es_host_mem.o')], dir, env)
	assert rc_hm == 0, out_hm
	os.write_file(os.join_path(lib_dir, 'libes_kernels.so'), 'so-v3') or { assert false }

	idx3 := load_obj_sym_index(dir, lib_dir, 'sm_cscope', env)
	lm_h3, lm_ok3 := idx3.resolve_gpu_dep_hash(['es_lmhead_fused_nvfp4'], declared, true, 'sha_v3')
	kv_h3, kv_ok3 := idx3.resolve_gpu_dep_hash(['es_kv_only'], declared, true, 'sha_v3')
	assert lm_ok3 && kv_ok3
	assert lm_h3 != lm_h2, 'editing common/es_host_mem.o MUST invalidate lmhead target'
	assert kv_h3 != kv_h2, 'editing common/es_host_mem.o MUST invalidate kv target'
}

fn test_cuda_proof_header_hash_filters_split_domain_headers() {
	types_v1 := '#ifndef ES_KERNELS_TYPES_H\n#define ES_KERNELS_TYPES_H\ntypedef struct { int x; } es_t;\n#include "es_kernels/gdn.h"\n#include "es_kernels/gemv.h"\n#include "es_kernels/custom_struct.h"\n#endif\n'
	types_v2 := '#ifndef ES_KERNELS_TYPES_H\n#define ES_KERNELS_TYPES_H\ntypedef struct { int x; int y; } es_t;\n#include "es_kernels/gdn.h"\n#include "es_kernels/gemv.h"\n#include "es_kernels/custom_struct.h"\n#endif\n'
	gdn_v1 := '#ifndef ES_KERNELS_GDN_H\n#define ES_KERNELS_GDN_H\nint es_gdn_foo(void);\n#endif\n'
	gdn_v2 := '#ifndef ES_KERNELS_GDN_H\n#define ES_KERNELS_GDN_H\nint es_gdn_foo(int extra);\n#endif\n'
	gemv_v1 := '#ifndef ES_KERNELS_GEMV_H\n#define ES_KERNELS_GEMV_H\nint es_gemv_bar(void);\n#endif\n'
	custom_v1 := '#ifndef ES_CUSTOM_STRUCT_H\n#define ES_CUSTOM_STRUCT_H\ntypedef struct { int z; } es_c;\nint es_custom_fn(void);\n#endif\n'
	custom_v2 := '#ifndef ES_CUSTOM_STRUCT_H\n#define ES_CUSTOM_STRUCT_H\ntypedef struct { int z; int w; } es_c;\nint es_custom_fn(void);\n#endif\n'
	cu_gdn := '#include "es_kernels/types.h"\nint main() { return es_gdn_foo(); }\n'
	cu_gemv := '#include "es_kernels/types.h"\nint main() { return es_gemv_bar(); }\n'

	build_g := fn (t_src string, g_src string, c_src string, cu_gdn_s string, cu_gemv_s string, gm_src string) DepGraph {
		mut fh := map[string]string{}
		mut fm := map[string]DepFileMeta{}
		for pair in [
			['kernels/include/es_kernels/types.h', t_src],
			['kernels/include/es_kernels/gdn.h', g_src],
			['kernels/include/es_kernels/gemv.h', gm_src],
			['kernels/include/es_kernels/custom_struct.h', c_src],
			['tests/cuda/gdn/test_gdn.cu', cu_gdn_s],
			['tests/cuda/gemv/test_gemv.cu', cu_gemv_s],
		] {
			rel := pair[0]
			src := pair[1]
			fh[rel] = sha256.sum(src.bytes()).hex()
			fm[rel] = extract_c_dep_meta(src.bytes(), true)
		}
		return new_dep_graph(fh, fm)
	}

	g1 := build_g(types_v1, gdn_v1, custom_v1, cu_gdn, cu_gemv, gemv_v1)
	gdn_h1, _ := g1.cuda_proof_header_hash('tests/cuda/gdn/test_gdn.cu')
	gemv_h1, _ := g1.cuda_proof_header_hash('tests/cuda/gemv/test_gemv.cu')

	// Pure-prototype domain header edit invalidates gdn proof ONLY, NOT gemv proof.
	g2 := build_g(types_v1, gdn_v2, custom_v1, cu_gdn, cu_gemv, gemv_v1)
	gdn_h2, _ := g2.cuda_proof_header_hash('tests/cuda/gdn/test_gdn.cu')
	gemv_h2, _ := g2.cuda_proof_header_hash('tests/cuda/gemv/test_gemv.cu')
	assert gdn_h2 != gdn_h1, 'editing gdn.h MUST invalidate proof calling es_gdn_foo'
	assert gemv_h2 == gemv_h1, 'editing gdn.h must NOT invalidate unrelated gemv proof'

	// Editing types.h MUST invalidate BOTH proofs.
	g3 := build_g(types_v2, gdn_v1, custom_v1, cu_gdn, cu_gemv, gemv_v1)
	gdn_h3, _ := g3.cuda_proof_header_hash('tests/cuda/gdn/test_gdn.cu')
	gemv_h3, _ := g3.cuda_proof_header_hash('tests/cuda/gemv/test_gemv.cu')
	assert gdn_h3 != gdn_h1 && gemv_h3 != gemv_h1, 'editing types.h MUST invalidate ALL proofs'

	// Dynamically-detected struct/typedef header edit MUST invalidate BOTH proofs.
	g4 := build_g(types_v1, gdn_v1, custom_v2, cu_gdn, cu_gemv, gemv_v1)
	gdn_h4, _ := g4.cuda_proof_header_hash('tests/cuda/gdn/test_gdn.cu')
	gemv_h4, _ := g4.cuda_proof_header_hash('tests/cuda/gemv/test_gemv.cu')
	assert gdn_h4 != gdn_h1 && gemv_h4 != gemv_h1, 'editing struct-defining split header MUST invalidate ALL proofs'

	// Sabotage: union/constexpr/using (including tab, qualifier, and template prefixes) MUST invalidate proofs.
	shared_cases := [
		['union\tes_u { int i; float f; };', 'union\tes_u { int i; double d; };'],
		['static constexpr int k_lim = 4;', 'static constexpr int k_lim = 8;'],
		['inline constexpr int k_in = 1;', 'inline constexpr int k_in = 2;'],
		['template<typename T> using es_alias = T*;', 'template<typename T> using es_alias = const T*;'],
	]
	for pair in shared_cases {
		sv1 := '#ifndef ES_CUSTOM_STRUCT_H\n#define ES_CUSTOM_STRUCT_H\n${pair[0]}\nint es_custom_fn(void);\n#endif\n'
		sv2 := '#ifndef ES_CUSTOM_STRUCT_H\n#define ES_CUSTOM_STRUCT_H\n${pair[1]}\nint es_custom_fn(void);\n#endif\n'
		gs1 := build_g(types_v1, gdn_v1, sv1, cu_gdn, cu_gemv, gemv_v1)
		gs2 := build_g(types_v1, gdn_v1, sv2, cu_gdn, cu_gemv, gemv_v1)
		sh1, _ := gs1.cuda_proof_header_hash('tests/cuda/gdn/test_gdn.cu')
		sh2, _ := gs2.cuda_proof_header_hash('tests/cuda/gdn/test_gdn.cu')
		assert sh2 != sh1, 'editing shared decl split header MUST invalidate proofs: ${pair[0]}'
	}

	// Legacy unfiltered header hash promotes cleanly via promote_file_atomic.
	leg_h := g1.cuda_proof_legacy_header_hash('tests/cuda/gdn/test_gdn.cu')
	assert leg_h.len == 64 && leg_h != gdn_h1
	pdir := make_dep_test_dir('cu_obj_promote')
	defer {
		if os.exists(pdir) {
			os.rmdir_all(pdir) or { panic(err) }
		}
	}
	leg_obj := os.join_path(pdir, 'proof.${leg_h[..16]}.o')
	new_obj := os.join_path(pdir, 'proof.${gdn_h1[..16]}.o')
	assert !promote_file_atomic(leg_obj, new_obj), 'missing legacy .o must return false'
	payload := 'ELF-FAKE-OBJ-BYTES-1234'
	os.write_file(leg_obj, payload) or { assert false }
	assert promote_file_atomic(leg_obj, new_obj), 'existing legacy .o must promote'
	assert (os.read_file(new_obj) or { '' }) == payload, 'promoted .o must match byte-for-byte'
}

fn test_parse_v_flag_line_tabs_quotes_and_fail_closed() {
	mut ff := []string{}
	mut ff_seen := map[string]bool{}
	mut fi := []string{}
	mut fi_seen := map[string]bool{}
	mut fg := []string{}
	mut fg_seen := map[string]bool{}
	parse_v_flag_line('\t-I\t"@VMODROOT/kernels/include"\t\'@VMODROOT/kernels/cpu/es_demo.c\'',
		mut ff, mut ff_seen, mut fi, mut fi_seen, mut fg, mut fg_seen)
	assert fi == ['kernels/include'], 'tab/quoted -I dir failed: ${fi}'
	assert ff == ['kernels/cpu/es_demo.c'], 'tab/quoted #flag file failed: ${ff}'
	assert fg.len == 0

	// Unbalanced quote must fail closed by adding directory glob fallback.
	parse_v_flag_line('"@VMODROOT/kernels/cpu/es_broken.c', mut ff, mut ff_seen, mut fi,
		mut fi_seen, mut fg, mut fg_seen)
	assert '@VMODROOT/kernels/cpu/*' in fg, 'unbalanced quote must fail closed: ${fg}'
}
