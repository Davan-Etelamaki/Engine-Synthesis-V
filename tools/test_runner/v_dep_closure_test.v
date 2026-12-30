// Scope: Unit and sabotage tests for file-level transitive V dependency closure
// in es_test_runner (v_dep_closure.v). Proves unrelated file edits in high-fan-in
// packages (e.g. src/sys/http_pinned.c.v) do not bust unaffected importers, while
// cross-file methods, static methods, fn init()/__global roots, #flag/#include
// directives, selective imports, string interpolation refs, and comptime/unmapped
// fallbacks fail closed and invalidate accurately.
module main

import crypto.sha256
import os
import sync

fn make_vdep_repo(tag string) string {
	dir := os.join_path(os.temp_dir(), 'es_tr_vdep_${os.getpid()}_${tag}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or {}
	return dir
}

fn build_vdep_from_rels(dir string, rels []string) (VDepGraph, map[string][]string) {
	mut fh := map[string]string{}
	mut fsm := map[string]VFileSymMeta{}
	mut fimps := map[string][]string{}
	mut pkg_files := map[string][]string{}
	for rel in rels {
		h, imps, _, dm := hash_file_with_meta(os.join_path(dir, rel)) or {
			assert false, 'hash_file_with_meta failed for ${rel}: ${err}'
			continue
		}
		fh[rel] = h
		fimps[rel] = imps
		if rel.ends_with('.v') {
			fsm[rel] = dm.sym_meta
			if !rel.ends_with('_test.v') {
				pkg_files[os.dir(rel)] << rel
			}
		} else {
			pkg_files[os.dir(rel)] << rel
		}
	}
	mut mod_to_pkg := map[string]string{}
	for pkg, _ in pkg_files {
		if pkg.starts_with('src/') {
			mod_to_pkg[pkg[4..].replace('/', '.')] = pkg
		}
	}
	return build_v_dep_graph(fh, fsm, pkg_files, mod_to_pkg), fimps
}

fn test_v_dep_closure_sys_http_pinned_isolation_and_directive_sabotage() {
	dir := make_vdep_repo('sys_iso')
	defer {
		os.rmdir_all(dir) or {}
	}
	for sub in ['src/sys', 'src/cuda', 'src/weight_reader', 'src/draft/store', 'src/tokenizer'] {
		os.mkdir_all(os.join_path(dir, sub)) or { assert false }
	}
	os.write_file(os.join_path(dir, 'src/sys/hardware_resource_guard.c.v'), [
		'module sys',
		'#include <sys/statvfs.h>',
		'pub struct GuardStats { pub: ok bool }',
		'pub fn guard_host_ram_alloc(n u64) bool { return helper_ram_ok(n) }',
	].join('\n') + '\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/sys/psi.v'), [
		'module sys',
		'fn helper_ram_ok(n u64) bool { return n > 0 }',
	].join('\n') + '\n') or { assert false }
	http_pinned := os.join_path(dir, 'src/sys/http_pinned.c.v')
	os.write_file(http_pinned, [
		'module sys',
		'#include <netdb.h>',
		'pub fn validate_outbound_url(u string) bool { return u.len > 0 }',
		'pub fn redact_url_for_log(u string) string { return u }',
	].join('\n') + '\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/sys/sys_test.v'), [
		'module sys',
		'fn test_sys() { assert validate_outbound_url("https://a") && guard_host_ram_alloc(1) }',
	].join('\n') + '\n') or { assert false }

	os.write_file(os.join_path(dir, 'src/cuda/guard.v'), [
		'module cuda',
		'import sys',
		'pub fn check_ram() bool { return sys.guard_host_ram_alloc(8) }',
	].join('\n') + '\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/cuda/ffi_vmm_gpu_test.v'), [
		'module cuda',
		'fn test_vmm() { assert check_ram() }',
	].join('\n') + '\n') or { assert false }

	os.write_file(os.join_path(dir, 'src/weight_reader/http_bench.v'), [
		'module weight_reader',
		'import sys',
		"pub fn log_url(u string) string { return 'u=\${sys.redact_url_for_log(u)}' }",
	].join('\n') + '\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/weight_reader/http_bench_test.v'), [
		'module weight_reader',
		'fn test_wr() { assert log_url("x").len > 0 }',
	].join('\n') + '\n') or { assert false }

	os.write_file(os.join_path(dir, 'src/draft/store/store_mmap.v'), [
		'module store',
		'import sys',
		'pub fn ok_store() bool { return sys.guard_host_ram_alloc(4) }',
	].join('\n') + '\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/draft/store/store_mmap_test.v'), [
		'module store',
		'fn test_st() { assert ok_store() }',
	].join('\n') + '\n') or { assert false }

	os.write_file(os.join_path(dir, 'src/tokenizer/tok.v'), 'module tokenizer\npub fn enc() int { return 1 }\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, 'src/tokenizer/tok_test.v'), 'module tokenizer\nfn test_t() { assert enc() == 1 }\n') or {
		assert false
	}

	rels := [
		'src/sys/hardware_resource_guard.c.v',
		'src/sys/psi.v',
		'src/sys/http_pinned.c.v',
		'src/sys/sys_test.v',
		'src/cuda/guard.v',
		'src/cuda/ffi_vmm_gpu_test.v',
		'src/weight_reader/http_bench.v',
		'src/weight_reader/http_bench_test.v',
		'src/draft/store/store_mmap.v',
		'src/draft/store/store_mmap_test.v',
		'src/tokenizer/tok.v',
		'src/tokenizer/tok_test.v',
	]
	g1, imps1 := build_vdep_from_rels(dir, rels)
	c_cuda1 := g1.compute_v_file_closure(['src/cuda'], ['src/cuda/ffi_vmm_gpu_test.v'], imps1)
	c_wr1 := g1.compute_v_file_closure(['src/weight_reader'], ['src/weight_reader/http_bench_test.v'],
		imps1)
	c_st1 := g1.compute_v_file_closure(['src/draft/store'], ['src/draft/store/store_mmap_test.v'],
		imps1)
	c_sys1 := g1.compute_v_file_closure(['src/sys'], ['src/sys/sys_test.v'], imps1)
	c_tok1 := g1.compute_v_file_closure(['src/tokenizer'], ['src/tokenizer/tok_test.v'], imps1)

	assert 'src/sys/hardware_resource_guard.c.v' in c_cuda1.reached_files
	assert 'src/sys/psi.v' in c_cuda1.reached_files
	assert 'src/sys/http_pinned.c.v' !in c_cuda1.reached_files
	assert 'src/sys/http_pinned.c.v' in c_wr1.reached_files
	assert 'src/sys/http_pinned.c.v' in c_sys1.reached_files
	assert 'src/sys/http_pinned.c.v' !in c_st1.reached_files

	// Edit 1: modify V body of src/sys/http_pinned.c.v (directives unchanged).
	os.write_file(http_pinned, [
		'module sys',
		'#include <netdb.h>',
		'pub fn validate_outbound_url(u string) bool { return u.len > 4 }',
		'pub fn redact_url_for_log(u string) string { return "redacted:" + u }',
	].join('\n') + '\n') or { assert false }
	g2, imps2 := build_vdep_from_rels(dir, rels)
	c_cuda2 := g2.compute_v_file_closure(['src/cuda'], ['src/cuda/ffi_vmm_gpu_test.v'], imps2)
	c_wr2 := g2.compute_v_file_closure(['src/weight_reader'], ['src/weight_reader/http_bench_test.v'],
		imps2)
	c_st2 := g2.compute_v_file_closure(['src/draft/store'], ['src/draft/store/store_mmap_test.v'],
		imps2)
	c_sys2 := g2.compute_v_file_closure(['src/sys'], ['src/sys/sys_test.v'], imps2)
	c_tok2 := g2.compute_v_file_closure(['src/tokenizer'], ['src/tokenizer/tok_test.v'], imps2)

	assert c_cuda1.v_dep_hash == c_cuda2.v_dep_hash, 'http_pinned.c.v body edit must NOT bust src/cuda'
	assert c_st1.v_dep_hash == c_st2.v_dep_hash, 'http_pinned.c.v body edit must NOT bust src/draft/store'
	assert c_tok1.v_dep_hash == c_tok2.v_dep_hash, 'http_pinned.c.v body edit must NOT bust src/tokenizer'
	assert c_wr1.v_dep_hash != c_wr2.v_dep_hash, 'http_pinned.c.v edit MUST bust string-interp caller src/weight_reader'
	assert c_sys1.v_dep_hash != c_sys2.v_dep_hash, 'http_pinned.c.v edit MUST bust own package src/sys'

	// Edit 2 (sabotage): modify #include directive inside unused src/sys/http_pinned.c.v.
	// Because V emits all #include/#flag directives of an imported module, importers MUST invalidate.
	os.write_file(http_pinned, [
		'module sys',
		'#include <netdb.h>',
		'#include <poll.h>',
		'pub fn validate_outbound_url(u string) bool { return u.len > 4 }',
		'pub fn redact_url_for_log(u string) string { return "redacted:" + u }',
	].join('\n') + '\n') or { assert false }
	g3, imps3 := build_vdep_from_rels(dir, rels)
	c_cuda3 := g3.compute_v_file_closure(['src/cuda'], ['src/cuda/ffi_vmm_gpu_test.v'], imps3)
	c_tok3 := g3.compute_v_file_closure(['src/tokenizer'], ['src/tokenizer/tok_test.v'], imps3)
	assert c_cuda2.v_dep_hash != c_cuda3.v_dep_hash, 'editing #include in imported sys MUST bust src/cuda'
	assert c_tok2.v_dep_hash == c_tok3.v_dep_hash, 'editing #include in sys must NOT bust src/tokenizer (does not import sys)'

	// Edit 3 (sabotage): edit transitive intra-package helper src/sys/psi.v -> MUST bust src/cuda.
	os.write_file(os.join_path(dir, 'src/sys/psi.v'), [
		'module sys',
		'fn helper_ram_ok(n u64) bool { return n > 10 }',
	].join('\n') + '\n') or { assert false }
	g4, imps4 := build_vdep_from_rels(dir, rels)
	c_cuda4 := g4.compute_v_file_closure(['src/cuda'], ['src/cuda/ffi_vmm_gpu_test.v'], imps4)
	assert c_cuda3.v_dep_hash != c_cuda4.v_dep_hash, 'editing intra-package helper psi.v MUST bust src/cuda'
}

fn test_v_dep_closure_cross_file_methods_init_selective_and_fail_closed() {
	dir := make_vdep_repo('methods')
	defer {
		os.rmdir_all(dir) or {}
	}
	for sub in ['src/kv/core', 'src/scheduler', 'src/initmod', 'src/caller'] {
		os.mkdir_all(os.join_path(dir, sub)) or { assert false }
	}
	os.write_file(os.join_path(dir, 'src/kv/core/pagetable.v'), [
		'module core',
		'pub struct PageTable { pub mut: count int }',
		'pub fn new_page_table() PageTable { return PageTable{ count: 1 } }',
	].join('\n') + '\n') or { assert false }
	radix_evict := os.join_path(dir, 'src/kv/core/radix_evict.v')
	os.write_file(radix_evict, [
		'module core',
		'pub fn (mut pt PageTable) evict_radix() int { return pt.count }',
	].join('\n') + '\n') or { assert false }
	static_f := os.join_path(dir, 'src/kv/core/pt_static.v')
	os.write_file(static_f, [
		'module core',
		'pub fn PageTable.empty() PageTable { return PageTable{ count: 0 } }',
	].join('\n') + '\n') or { assert false }
	unrelated_kv := os.join_path(dir, 'src/kv/core/unrelated_stats.v')
	os.write_file(unrelated_kv, [
		'module core',
		'pub fn unrelated_metric() int { return 7 }',
	].join('\n') + '\n') or { assert false }

	os.write_file(os.join_path(dir, 'src/scheduler/sched.v'), [
		'module scheduler',
		'import kv.core as kv_core',
		'pub fn run_evict() int {',
		'\tmut pt := kv_core.new_page_table()',
		'\treturn pt.evict_radix()',
		'}',
	].join('\n') + '\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/scheduler/sched_test.v'), 'module scheduler\nfn test_s() { assert run_evict() == 1 }\n') or {
		assert false
	}

	init_f := os.join_path(dir, 'src/initmod/init_hook.v')
	os.write_file(init_f, [
		'module initmod',
		'fn init() {}',
	].join('\n') + '\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/initmod/api.v'), [
		'module initmod',
		'pub fn ping() int { return 1 }',
	].join('\n') + '\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/caller/use_sel.v'), [
		'module caller',
		'import initmod { ping }',
		'pub fn call_ping() int { return ping() }',
	].join('\n') + '\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/caller/use_sel_test.v'), 'module caller\nfn test_c() { assert call_ping() == 1 }\n') or {
		assert false
	}

	rels := [
		'src/kv/core/pagetable.v',
		'src/kv/core/radix_evict.v',
		'src/kv/core/pt_static.v',
		'src/kv/core/unrelated_stats.v',
		'src/scheduler/sched.v',
		'src/scheduler/sched_test.v',
		'src/initmod/init_hook.v',
		'src/initmod/api.v',
		'src/caller/use_sel.v',
		'src/caller/use_sel_test.v',
	]
	g1, imps1 := build_vdep_from_rels(dir, rels)
	sc1 := g1.compute_v_file_closure(['src/scheduler'], ['src/scheduler/sched_test.v'], imps1)
	ca1 := g1.compute_v_file_closure(['src/caller'], ['src/caller/use_sel_test.v'], imps1)

	assert 'src/kv/core/pagetable.v' in sc1.reached_files
	assert 'src/kv/core/radix_evict.v' in sc1.reached_files, 'cross-file method on PageTable MUST be pulled in'
	assert 'src/kv/core/pt_static.v' in sc1.reached_files, 'static method on PageTable MUST be pulled in'
	assert 'src/kv/core/unrelated_stats.v' !in sc1.reached_files
	assert 'src/initmod/init_hook.v' in ca1.reached_files, 'fn init() file MUST always be pulled in'
	assert 'src/initmod/api.v' in ca1.reached_files, 'selective import symbol MUST be pulled in'

	// Sabotage: edit radix_evict.v -> MUST invalidate scheduler.
	os.write_file(radix_evict, [
		'module core',
		'pub fn (mut pt PageTable) evict_radix() int { return pt.count + 99 }',
	].join('\n') + '\n') or { assert false }
	g2, imps2 := build_vdep_from_rels(dir, rels)
	sc2 := g2.compute_v_file_closure(['src/scheduler'], ['src/scheduler/sched_test.v'], imps2)
	assert sc1.v_dep_hash != sc2.v_dep_hash, 'cross-file method edit MUST invalidate importer'

	// Sabotage: edit fn init() file -> MUST invalidate caller.
	os.write_file(init_f, [
		'module initmod',
		'fn init() { _ = 42 }',
	].join('\n') + '\n') or { assert false }
	g3, imps3 := build_vdep_from_rels(dir, rels)
	ca3 := g3.compute_v_file_closure(['src/caller'], ['src/caller/use_sel_test.v'], imps3)
	assert ca1.v_dep_hash != ca3.v_dep_hash, 'fn init() edit MUST invalidate importer'

	// Sabotage: edit unrelated_stats.v -> must NOT invalidate scheduler.
	os.write_file(unrelated_kv, [
		'module core',
		'pub fn unrelated_metric() int { return 999 }',
	].join('\n') + '\n') or { assert false }
	g4, imps4 := build_vdep_from_rels(dir, rels)
	sc4 := g4.compute_v_file_closure(['src/scheduler'], ['src/scheduler/sched_test.v'], imps4)
	assert sc2.v_dep_hash == sc4.v_dep_hash, 'unrelated file edit in kv/core must NOT invalidate scheduler'

	// Fail-closed: `$for` comptime reflection in importer pulls ALL files of imported package.
	os.write_file(os.join_path(dir, 'src/scheduler/sched.v'), [
		'module scheduler',
		'import kv.core as kv_core',
		'pub fn run_evict() int {',
		'\tmut pt := kv_core.new_page_table()',
		'\t\$for f in kv_core.PageTable.fields { _ = f.name }',
		'\treturn pt.evict_radix()',
		'}',
	].join('\n') + '\n') or { assert false }
	g5, imps5 := build_vdep_from_rels(dir, rels)
	sc5 := g5.compute_v_file_closure(['src/scheduler'], ['src/scheduler/sched_test.v'], imps5)
	assert 'src/kv/core/unrelated_stats.v' in sc5.reached_files, 'comptime \$for MUST fail closed to full imported package'
}

fn test_integration_subsystem_tier_isolation() {
	dir := make_vdep_repo('integ_tiers')
	defer {
		os.rmdir_all(dir) or {}
	}
	os.mkdir_all(os.join_path(dir, 'src/integration')) or { assert false }
	f_srv := 'src/integration/srv_a_test.v'
	f_diff := 'src/integration/diff_a_test.v'
	f_mod := 'src/integration/mod_a_test.v'
	f_kv := 'src/integration/kv_a_test.v'
	f_leaf := 'src/integration/leaf_a_test.v'
	os.write_file(os.join_path(dir, f_srv), 'module integration\nimport server.http\nfn test_s() { assert true }\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, f_diff), 'module integration\nimport diffusion.ops\nfn test_d() { assert true }\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, f_mod), 'module integration\nimport model.qwen4\nfn test_m() { assert true }\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, f_kv), 'module integration\nimport kv.core\nfn test_k() { assert true }\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, f_leaf), 'module integration\nimport cognition.grammar\nfn test_l() { assert true }\n') or {
		assert false
	}

	u_srv, _ := parse_gpu_bundle_unit(dir, f_srv, false, 100, false) or {
		assert false
		return
	}
	u_diff, _ := parse_gpu_bundle_unit(dir, f_diff, false, 100, false) or {
		assert false
		return
	}
	u_mod, _ := parse_gpu_bundle_unit(dir, f_mod, false, 100, false) or {
		assert false
		return
	}
	u_kv, _ := parse_gpu_bundle_unit(dir, f_kv, false, 100, false) or {
		assert false
		return
	}
	u_leaf, _ := parse_gpu_bundle_unit(dir, f_leaf, false, 100, false) or {
		assert false
		return
	}
	assert mega_tier_for_unit('cpu', &u_srv, map[string]bool{}) == 'src/integration:server'
	assert mega_tier_for_unit('cpu', &u_diff, map[string]bool{}) == 'src/integration:diff'
	assert mega_tier_for_unit('cpu', &u_mod, map[string]bool{}) == 'src/integration:model'
	assert mega_tier_for_unit('cpu', &u_kv, map[string]bool{}) == 'src/integration:kv_io'
	assert mega_tier_for_unit('cpu', &u_leaf, map[string]bool{}) == 'src/integration:leaf'
}

fn build_vdep_c_graph(dir string, rels []string) DepGraph {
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

fn test_insert_directive_and_indented_if_c_decls_and_pub_c_struct() {
	dir := make_vdep_repo('insert_c')
	defer {
		os.rmdir_all(dir) or {}
	}
	for sub in ['src/sys', 'src/storage', 'src/cuda', 'src/consumer'] {
		os.mkdir_all(os.join_path(dir, sub)) or { assert false }
	}
	os.write_file(os.join_path(dir, 'v.mod'), "Module { name: 'es' }\n") or { assert false }
	vz_h := os.join_path(dir, 'src/storage/volatile_zero.h')
	os.write_file(vz_h, 'static inline void vz(void *p) { (void)p; }\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/sys/mem_mmap.c.v'), [
		'module sys',
		'#insert "@VMODROOT/src/storage/volatile_zero.h"',
		'pub fn zero_mem() int { return 1 }',
	].join('\n') + '\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/cuda/ffi_defs.c.v'), [
		'module cuda',
		'\$if cuda ? {',
		'\t#flag -I @VMODROOT/src/storage',
		'\t#include "volatile_zero.h"',
		'\tpub struct C.EsDesc { x int }',
		'\tpub fn C.es_indented_op() int',
		'}',
		'pub fn run_op() int { return C.es_indented_op() }',
	].join('\n') + '\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/cuda/ffi_fallback.c.v'), [
		'module cuda',
		'fn C.es_extra_macro() int',
	].join('\n') + '\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/cuda/use_c.v'), [
		'module cuda',
		'pub fn call_unmapped_c() int { return C.es_unmapped_macro() }',
	].join('\n') + '\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/consumer/cons.v'), [
		'module consumer',
		'import sys',
		'import cuda',
		'pub fn work() int { return sys.zero_mem() + cuda.call_unmapped_c() }',
	].join('\n') + '\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/consumer/cons_test.v'), 'module consumer\nfn test_c() { assert work() >= 0 }\n') or {
		assert false
	}

	rels := [
		'v.mod',
		'src/storage/volatile_zero.h',
		'src/sys/mem_mmap.c.v',
		'src/cuda/ffi_defs.c.v',
		'src/cuda/ffi_fallback.c.v',
		'src/cuda/use_c.v',
		'src/consumer/cons.v',
		'src/consumer/cons_test.v',
	]
	// Verify #insert parsed in dep_hash and indented $if #flag/#include/pub struct C.*/pub fn C.* indexed.
	_, _, _, dm_mmap := hash_file_with_meta(os.join_path(dir, 'src/sys/mem_mmap.c.v')) or {
		assert false
		return
	}
	assert '@VMODROOT/src/storage/volatile_zero.h' in dm_mmap.includes
	assert dm_mmap.sym_meta.directive_sig.len == 64

	_, _, _, dm_cuda := hash_file_with_meta(os.join_path(dir, 'src/cuda/ffi_defs.c.v')) or {
		assert false
		return
	}
	assert dm_cuda.sym_meta.directive_sig.len == 64
	assert 'C.EsDesc' in dm_cuda.sym_meta.defined_syms
	assert 'C.es_indented_op' in dm_cuda.sym_meta.defined_syms

	// Verify unmapped C.<sym> fails closed to all C-interop files of imported cuda package.
	g1, imps1 := build_vdep_from_rels(dir, rels)
	cl1 := g1.compute_v_file_closure(['src/consumer'], ['src/consumer/cons_test.v'], imps1)
	assert 'src/cuda/ffi_defs.c.v' in cl1.reached_files
	assert 'src/cuda/ffi_fallback.c.v' in cl1.reached_files

	// Verify #insert header edit invalidates closure_c_dep_hash AND hash_scoped_cpu_closure.
	dg1 := build_vdep_c_graph(dir, rels)
	pkg_files := {
		'src/sys':      ['src/sys/mem_mmap.c.v']
		'src/cuda':     ['src/cuda/ffi_defs.c.v', 'src/cuda/ffi_fallback.c.v', 'src/cuda/use_c.v']
		'src/consumer': ['src/consumer/cons.v']
	}
	ch1 := dg1.closure_c_dep_hash('cpu', ['src/consumer/cons_test.v'], cl1.reached_pkgs,
		pkg_files)
	scoped_e, ok_sc := hash_scoped_cpu_closure(dir, ['src/consumer/cons_test.v'], 2) or {
		assert false, '${err}'
		return
	}
	assert ok_sc
	assert scoped_e.any(it.rel == 'src/storage/volatile_zero.h'), 'scoped closure must include #insert header'

	os.write_file(vz_h, 'static inline void vz(void *p) { volatile char *c = (volatile char *)p; (void)c; }\n') or {
		assert false
	}
	dg2 := build_vdep_c_graph(dir, rels)
	ch2 := dg2.closure_c_dep_hash('cpu', ['src/consumer/cons_test.v'], cl1.reached_pkgs,
		pkg_files)
	assert ch1 != ch2, 'editing #insert header MUST invalidate c_dep_hash'
}

fn test_parser_edge_cases_const_rune_shadow_attrs_keywords_and_imports() {
	src := [
		'module demo',
		'import alpha; import beta as b',
		'const ( // trailing paren ) in comment',
		'\tmulti_a = 1',
		')',
		'const ( single_a = 1; single_b = 2 ) // end',
		"/* leading comment */ @[tag: 'x]y'] pub fn data() int {",
		'\tr := `\\``',
		'\t_ = r',
		'\t_ = b.ping()',
		'\treturn alpha.val() + error() + index()',
		'}',
	].join('\n') + '\n'
	meta := extract_v_file_sym_meta(src.bytes())
	assert meta.import_aliases['alpha'] == 'alpha'
	assert meta.import_aliases['b'] == 'beta'
	assert 'multi_a' in meta.defined_syms
	assert 'single_a' in meta.defined_syms
	assert 'single_b' in meta.defined_syms
	assert 'data' in meta.defined_syms
	assert meta.qualified_refs.any(it.mod_path == 'beta' && it.sym == 'ping')
	assert meta.qualified_refs.any(it.mod_path == 'alpha' && it.sym == 'val')
	// Shadowed import alias `alpha` & `b` must ALSO be in bare_idents; valid idents like error/index kept.
	assert 'alpha' in meta.bare_idents
	assert 'b' in meta.bare_idents
	assert 'error' in meta.bare_idents
	assert 'index' in meta.bare_idents
	assert !is_v_keyword_skip('data')
	assert !is_v_keyword_skip('error')
	assert !is_v_keyword_skip('str')
	assert is_v_keyword_skip('struct')
}

fn test_legacy_mega_server_admin_rejection_timings_web_admin_slots_and_farm() {
	dir := make_vdep_repo('misc_guards')
	defer {
		os.rmdir_all(dir) or {}
	}
	// 1. walk_collect_web_admin captures web/admin.html, web/admin.js, and nested web/admin/* files.
	os.mkdir_all(os.join_path(dir, 'web/admin/partials')) or { assert false }
	os.mkdir_all(os.join_path(dir, 'web/admin/js/core')) or { assert false }
	os.write_file(os.join_path(dir, 'web/admin.html'), '<html/>') or { assert false }
	os.write_file(os.join_path(dir, 'web/admin.js'), '// js') or { assert false }
	os.write_file(os.join_path(dir, 'web/admin/partials/top.html'), '<div/>') or { assert false }
	os.write_file(os.join_path(dir, 'web/admin/js/core/boot.js'), '// boot') or { assert false }
	mut wfiles := []string{}
	walk_collect_web_admin(dir, mut wfiles)
	assert 'web/admin.html' in wfiles
	assert 'web/admin.js' in wfiles
	assert 'web/admin/partials/top.html' in wfiles
	assert 'web/admin/js/core/boot.js' in wfiles

	// 2. save_timings preserves previous run_ms when pass_hit == true.
	cdir := os.join_path(dir, 'cache')
	os.mkdir_all(cdir) or { assert false }
	prev := {
		'cpu:src/a/a_test.v': TimingRecord{
			run_ms:  2500
			cc_tier: 'gcc_o2'
		}
	}
	save_timings(cdir, 'cpu', prev, [
		TestResult{
			tfile:    'src/a/a_test.v'
			cc_tier:  'gcc_o2'
			hit:      true
			pass_hit: true
			run_ms:   0
			ok:       true
		},
	], true, true)
	loaded := load_timings(cdir)
	assert loaded['cpu:src/a/a_test.v'].run_ms == 2500

	// 3. Fair-share dynamic_runner_jobs caps claims across 2, 3, odd, dup-PID, invalid-PID, and 1 live lanes.
	sdir := os.join_path(dir, 'slots')
	os.mkdir_all(sdir) or { assert false }
	my_pid := os.getpid()
	mut p1 := os.new_process('/bin/cat')
	p1.set_redirect_stdio()
	p1.run()
	mut p2 := os.new_process('/bin/cat')
	p2.set_redirect_stdio()
	p2.run()
	defer {
		p2.signal_kill()
		p2.wait()
		p2.close()
		p1.signal_kill()
		p1.wait()
		p1.close()
	}
	assert runner_pid_alive(p1.pid) && runner_pid_alive(p2.pid)
	os.write_file(os.join_path(sdir, 'lanes_recorded'), '') or { assert false }
	os.write_file(os.join_path(sdir, 'lane_slots'), '${my_pid} 1\n${p1.pid} 1\n999999999 4\n') or {
		assert false
	}
	g1 := dynamic_runner_jobs(1, 6, sdir, my_pid)
	g2 := dynamic_runner_jobs(1, 6, sdir, p1.pid)
	assert g1 == 3 && g2 == 3 && g1 + g2 == 6, '2-lane fair-share expected 3+3=6, got ${g1}+${g2}'

	// 3 live lanes -> 2+2+2 == 6.
	os.write_file(os.join_path(sdir, 'lane_slots'), '${my_pid} 1\n${p1.pid} 1\n${p2.pid} 1\n') or {
		assert false
	}
	t1 := dynamic_runner_jobs(1, 6, sdir, my_pid)
	t2 := dynamic_runner_jobs(1, 6, sdir, p1.pid)
	t3 := dynamic_runner_jobs(1, 6, sdir, p2.pid)
	assert t1 == 2 && t2 == 2 && t3 == 2 && t1 + t2 + t3 == 6, '3-lane fair-share expected 2+2+2=6, got ${t1}+${t2}+${t3}'

	// Odd max_jobs=5 with 2 live lanes -> 3+2 == 5.
	os.write_file(os.join_path(sdir, 'lane_slots'), '${my_pid} 1\n${p1.pid} 1\n') or {
		assert false
	}
	o1 := dynamic_runner_jobs(1, 5, sdir, my_pid)
	o2 := dynamic_runner_jobs(1, 5, sdir, p1.pid)
	assert o1 == 3 && o2 == 2 && o1 + o2 == 5, 'odd 2-lane expected 3+2=5, got ${o1}+${o2}'

	// Duplicate sibling rows must not double-count active_other or alive_other_lanes.
	os.write_file(os.join_path(sdir, 'lane_slots'), '${my_pid} 1\n${p1.pid} 1\n${p1.pid} 4\n') or {
		assert false
	}
	dup_g := dynamic_runner_jobs(1, 6, sdir, my_pid)
	assert dup_g == 3, 'duplicate sibling PID must dedup to 3, got ${dup_g}'
	dup_rows := os.read_file(os.join_path(sdir, 'lane_slots')) or { '' }
	assert dup_rows.split_into_lines().filter(it.starts_with('${p1.pid} ')).len == 1

	// Invalid lane_pid <= 0 returns base_jobs without modifying lane_slots.
	assert dynamic_runner_jobs(1, 6, sdir, 0) == 1
	assert dynamic_runner_jobs(1, 6, sdir, -7) == 1
	after_inv := os.read_file(os.join_path(sdir, 'lane_slots')) or { '' }
	assert after_inv == dup_rows

	// 1 live lane (dead sibling pruned) -> claims full 6.
	os.write_file(os.join_path(sdir, 'lane_slots'), '${my_pid} 1\n999999999 4\n') or {
		assert false
	}
	solo := dynamic_runner_jobs(1, 6, sdir, my_pid)
	assert solo == 6, '1-lane expected 6, got ${solo}'

	// 4. create_mega_symlink_farm_scoped expands ancestor dirs, strips *_test.v, and symlinks sibling dirs.
	os.mkdir_all(os.join_path(dir, 'src/pkg_a')) or { assert false }
	os.mkdir_all(os.join_path(dir, 'src/pkg_b')) or { assert false }
	os.write_file(os.join_path(dir, 'src/pkg_a/a.v'), 'module pkg_a\n') or { assert false }
	os.write_file(os.join_path(dir, 'src/pkg_a/a_test.v'), 'module pkg_a\nfn test_a() {}\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, 'src/pkg_b/b.v'), 'module pkg_b\n') or { assert false }
	farm := os.join_path(dir, 'farm')
	create_mega_symlink_farm_scoped(dir, farm, [
		GpuBundleSpec{
			pkg:      'src/pkg_a'
			mod_name: 'pkg_a'
			files:    ['src/pkg_a/a_test.v']
		},
	]) or {
		assert false, '${err}'
		return
	}
	assert !os.is_link(os.join_path(farm, 'src/pkg_a'))
	assert os.is_link(os.join_path(farm, 'src/pkg_a/a.v'))
	assert !os.exists(os.join_path(farm, 'src/pkg_a/a_test.v'))
	assert os.is_link(os.join_path(farm, 'src/pkg_b'))

	// 5. collect_legacy_mega_verified_files MUST reject src/server/admin mega receipts when web_admin_hash is non-empty.
	adm_dir := make_vdep_repo('adm_reject')
	defer {
		os.rmdir_all(adm_dir) or {}
	}
	os.mkdir_all(os.join_path(adm_dir, 'src/server/admin')) or { assert false }
	os.write_file(os.join_path(adm_dir, 'v.mod'), "Module { name: 'es' }\n") or { assert false }
	os.write_file(os.join_path(adm_dir, 'src/server/admin/a.v'), 'module admin\npub fn hi() int { return 1 }\n') or {
		assert false
	}
	os.write_file(os.join_path(adm_dir, 'src/server/admin/a_test.v'), 'module admin\nfn test_a() { assert hi() == 1 }\n') or {
		assert false
	}
	os.write_file(os.join_path(adm_dir, 'src/server/admin/b_test.v'), 'module admin\nfn test_b() { assert hi() == 1 }\n') or {
		assert false
	}
	adm_tfiles := ['src/server/admin/a_test.v', 'src/server/admin/b_test.v']
	adm_rels := ['v.mod', 'src/server/admin/a.v', 'src/server/admin/a_test.v',
		'src/server/admin/b_test.v']
	mut adm_fh := map[string]string{}
	mut adm_fm := map[string]DepFileMeta{}
	mut adm_fimp := map[string][]string{}
	for r in adm_rels {
		h, imps, _, dm := hash_file_with_meta(os.join_path(adm_dir, r)) or {
			assert false
			continue
		}
		adm_fh[r] = h
		adm_fm[r] = dm
		adm_fimp[r] = imps
	}
	adm_dg := new_dep_graph(adm_fh, adm_fm)
	adm_pkg_files := {
		'src/server/admin': ['src/server/admin/a.v']
	}
	adm_pkg_hash := {
		'src/server/admin': adm_fh['src/server/admin/a.v']
	}
	adm_mod_to_pkg := {
		'server.admin': 'src/server/admin'
	}
	adm_pass_dir := os.join_path(adm_dir, 'pass')
	adm_cfg := RunnerConfig{
		repo:      adm_dir
		mode:      'cpu'
		v_bin:     '/usr/bin/v'
		cc_mode:   'tcc'
		cache_dir: os.join_path(adm_dir, 'bins')
	}
	// Pre-write a valid-format legacy mega receipt on disk for the src/server/admin legacy bundle.
	l_specs := plan_legacy_mega_bundles(adm_dir, adm_tfiles, 'cpu', map[string]bool{},
		map[string]TimingRecord{})
	assert l_specs.len == 1 && l_specs[0].pkg_shards.len > 0
	l_cdep := adm_dg.closure_c_dep_hash('cpu', l_specs[0].all_files, ['src/server/admin'],
		adm_pkg_files)
	mut l_key_raw := 'es_cpu_mega_v1\n/usr/bin/v:v0.5.3\ncpu:tcc\ncdep:${l_cdep}\n'
	for mf in l_specs[0].all_files {
		l_key_raw += '${mf}:${adm_fh[mf]}\n'
	}
	l_key_raw += 'src/server/admin:${adm_pkg_hash['src/server/admin']}\n'
	l_key := sha256.sum(l_key_raw.bytes()).hex()
	pass_receipt_write_ok(pass_receipt_path(adm_pass_dir, l_specs[0].label, l_key), l_key, 10)
	// With non-empty web_admin_hash, legacy promotion MUST reject src/server/admin.
	ver_with_web := collect_legacy_mega_verified_files(adm_cfg, adm_tfiles, adm_fh, adm_fimp,
		map[string]bool{}, map[string][]string{}, adm_pkg_hash, adm_pkg_files, adm_mod_to_pkg,
		adm_dg, 'deadbeef', 'v0.5.3', map[string]TimingRecord{}, adm_pass_dir, ObjSymIndex{},
		map[string]string{})
	assert ver_with_web.len == 0, 'src/server/admin MUST NOT be promoted from legacy mega receipt when web_admin_hash != ""'
	// With empty web_admin_hash (no web/admin assets), the exact matching receipt IS promoted.
	ver_no_web := collect_legacy_mega_verified_files(adm_cfg, adm_tfiles, adm_fh, adm_fimp,
		map[string]bool{}, map[string][]string{}, adm_pkg_hash, adm_pkg_files, adm_mod_to_pkg,
		adm_dg, '', 'v0.5.3', map[string]TimingRecord{}, adm_pass_dir, ObjSymIndex{},
		map[string]string{})
	assert ver_no_web['src/server/admin/a_test.v'] && ver_no_web['src/server/admin/b_test.v']
}

fn test_mega_tier_pure_vs_ext_and_release_slots_and_gpu_o2() {
	// Verify mega_tier_for_unit isolates pure own-package tests from external-import tests.
	local_mods := {
		'draft':     true
		'contracts': true
	}
	pure_u := GpuBundleUnit{
		pkg:                  'src/contracts'
		import_path_by_alias: {
			'math': 'math'
		}
	}
	ext_u := GpuBundleUnit{
		pkg:                  'src/contracts'
		import_path_by_alias: {
			'control': 'draft.control'
			'math':    'math'
		}
	}
	assert mega_tier_for_unit('cpu', &pure_u, local_mods) == 'src/contracts'
	assert mega_tier_for_unit('cpu', &ext_u, local_mods) == 'src/contracts:ext'

	// Verify release_lane_slots resets a reclaimed slot back to base_jobs under flock.
	tmp := os.join_path(os.temp_dir(), 'es_rel_slots_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	os.mkdir_all(tmp) or { assert false }
	defer {
		os.rmdir_all(tmp) or {}
	}
	os.write_file(os.join_path(tmp, 'lanes_recorded'), '') or { assert false }
	my_pid := os.getpid()
	os.write_file(os.join_path(tmp, 'lane_slots'), '${my_pid} 1\n') or { assert false }
	assert dynamic_runner_jobs(1, 6, tmp, my_pid) == 6
	release_lane_slots(1, tmp, my_pid)
	raw_after := os.read_file(os.join_path(tmp, 'lane_slots')) or { '' }
	assert raw_after.trim_space() == '${my_pid} 1', 'release_lane_slots must restore base_jobs, got: ${raw_after}'

	// Verify append_gpu_o2_cc_args uses a cacheable system ELF compiler with -O2.
	mut gpu_args := []string{}
	append_gpu_o2_cc_args(mut gpu_args)
	assert gpu_args.len == 4 && gpu_args[0] == '-cc' && gpu_args[2] == '-cflags'
	assert is_cacheable_system_cc(gpu_args[1]) || gpu_args[1] == resolve_preferred_cc()
	assert gpu_args[3].contains('-O2')
	sig_o2 := resolve_cacheable_cc_tier_sig('-O2')
	sig_o0 := resolve_cacheable_cc_tier_sig('-O0')
	assert sig_o2.len == 16 && sig_o0.len == 16 && sig_o2 != sig_o0
}

fn test_run_gpu_pipelined_slot_cap_and_fail_fast() {
	// Pure invariant checks: ready_q > 0 reserves 1 run slot so active_compiles + active_runs <= avail.
	assert gpu_pipe_can_start_compile(0, 0, 0, 2)
	assert gpu_pipe_can_start_compile(1, 0, 0, 2)
	assert !gpu_pipe_can_start_compile(2, 0, 0, 2)
	assert !gpu_pipe_can_start_compile(1, 0, 1, 2)
	assert !gpu_pipe_can_start_compile(1, 1, 0, 2)
	assert gpu_pipe_can_start_compile(0, 1, 0, 2)
	assert !gpu_pipe_can_start_compile(0, 0, 1, 1)
	assert gpu_pipe_can_start_exec(0, 1)
	assert gpu_pipe_can_start_exec(1, 2)
	assert !gpu_pipe_can_start_exec(2, 2)

	// Live end-to-end run_gpu_pipelined proof with pre-built mock executables:
	// verifies all jobs run, max concurrent runs == 1, and fail-fast aborts cleanly.
	tmp := os.join_path(os.temp_dir(), 'es_gpu_pipe_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	os.mkdir_all(os.join_path(tmp, 'bins')) or { assert false }
	os.mkdir_all(os.join_path(tmp, 'pass')) or { assert false }
	defer {
		os.rmdir_all(tmp) or {}
	}
	trace_file := os.join_path(tmp, 'runs.trace')
	mut jobs := []TestJob{}
	for i in 0 .. 4 {
		bpath := os.join_path(tmp, 'bins', 'job_${i}')
		os.write_file(bpath, '#!/bin/sh\necho "S ${i}" >> "${trace_file}"\necho "E ${i}" >> "${trace_file}"\n') or {
			assert false
		}
		os.chmod(bpath, 0o755) or { assert false }
		os.write_file('${bpath}.esyms', '') or { assert false }
		key_h := sha256.sum('pipe_job_${i}'.bytes()).hex()
		jobs << TestJob{
			idx:          i
			tfile:        'src/cuda/mock_${i}_gpu_test.v'
			bin_path:     bpath
			full_key_hex: key_h
			cc_tier:      'tcc'
		}
	}
	mut st := &RunnerState{
		cfg:           RunnerConfig{
			repo:      tmp
			mode:      'gpu'
			cache_dir: os.join_path(tmp, 'bins')
			work_tmp:  tmp
			jobs:      2
			run_jobs:  1
			timeout_sec: 10
		}
		jobs_list:     jobs
		base_env:      os.environ()
		pass_dir:      os.join_path(tmp, 'pass')
		no_pass_reads: true
		base_jobs:     2
		dyn_max_jobs:  2
		run_sem:       sync.new_semaphore_init(1)
		results:       []TestResult{len: jobs.len}
	}
	run_gpu_pipelined(mut st, 2)
	assert !st.is_failed()
	assert st.active_compiles == 0 && st.active_runs == 0
	for r in st.results {
		assert r.ok
	}
	// Verify strictly serialized GPU execution (every S is immediately followed by its E).
	trace_lines := os.read_lines(trace_file) or { []string{} }
	assert trace_lines.len == 8
	mut cur_runs := 0
	for ln in trace_lines {
		if ln.starts_with('S ') {
			cur_runs++
			assert cur_runs == 1, 'max_active_runs exceeded 1'
		} else if ln.starts_with('E ') {
			cur_runs--
		}
	}
	assert cur_runs == 0

	// Fail-fast proof: a failing job sets st.failed and aborts remaining queued work cleanly.
	fail_bin := os.join_path(tmp, 'bins', 'fail_0')
	os.write_file(fail_bin, '#!/bin/sh\nexit 1\n') or { assert false }
	os.chmod(fail_bin, 0o755) or { assert false }
	os.write_file('${fail_bin}.esyms', '') or { assert false }
	ff_file := os.join_path(tmp, 'fail_fast')
	mut st_fail := &RunnerState{
		cfg:           RunnerConfig{
			repo:        tmp
			mode:        'gpu'
			cache_dir:   os.join_path(tmp, 'bins')
			work_tmp:    tmp
			fail_fast:   ff_file
			jobs:        2
			run_jobs:    1
			timeout_sec: 10
		}
		jobs_list:     [
			TestJob{
				idx:          0
				tfile:        'src/cuda/fail_0_gpu_test.v'
				bin_path:     fail_bin
				full_key_hex: sha256.sum('fail_0'.bytes()).hex()
				cc_tier:      'tcc'
			},
			TestJob{
				idx:          1
				tfile:        'src/cuda/mock_1_gpu_test.v'
				bin_path:     jobs[1].bin_path
				full_key_hex: jobs[1].full_key_hex
				cc_tier:      'tcc'
			},
		]
		base_env:      os.environ()
		pass_dir:      os.join_path(tmp, 'pass')
		no_pass_reads: true
		base_jobs:     2
		dyn_max_jobs:  2
		run_sem:       sync.new_semaphore_init(1)
		results:       []TestResult{len: 2}
	}
	run_gpu_pipelined(mut st_fail, 2)
	assert st_fail.is_failed()
	assert os.is_file(ff_file)
	assert st_fail.active_compiles == 0 && st_fail.active_runs == 0
}



