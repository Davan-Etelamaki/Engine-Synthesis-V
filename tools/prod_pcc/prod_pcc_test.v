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
	mut shc := load_stat_hash_cache('')
	mut failed := false
	run_compile_pool_cached([
		CompileTask{
			label:     'bad.c'
			cmd:       cc
			args:      ['-c', bad_src, '-o', tmp_obj]
			tmp_obj:   tmp_obj
			final_obj: final_obj
		},
	], 1, mut shc) or { failed = true }
	assert failed, 'failing C chunk MUST fail closed in run_compile_pool_cached'
	assert !os.is_file(final_obj), 'failing C chunk must NOT produce final_obj'

	// Sabotage: command exits 0 without creating tmp_obj -> must still fail closed.
	final2 := os.join_path(dir, 'ghost.o')
	tmp2 := '${final2}.tmp'
	mut failed2 := false
	run_compile_pool_cached([
		CompileTask{
			label:     'ghost.c'
			cmd:       resolve_compiler_path('true')
			args:      []string{}
			tmp_obj:   tmp2
			final_obj: final2
		},
	], 1, mut shc) or { failed2 = true }
	assert failed2, 'exit 0 with missing tmp_obj MUST fail closed'
	assert !os.is_file(final2)
}

fn test_component_compiler_signature_stable() {
	cc := resolve_compiler_path('clang')
	mut shc := load_stat_hash_cache('')
	s1 := component_compiler_signature_cached(cc, mut shc)
	s2 := component_compiler_signature_cached(cc, mut shc)
	assert s1.len == 64 && s1 == s2
}

fn test_extract_embed_blobs_positive_link_and_negative_controls() {
	prefix := '#include <stdint.h>
typedef uint8_t u8;
typedef int64_t i64;
typedef struct embed_file__EmbedFileChunk {
	u8* data;
	i64 len;
} embed_file__EmbedFileChunk;
extern u8* _v_embed_joined_x;
static const unsigned char other[4] = { 1, 2, 3, 4 };
static const unsigned char _v_embed_blob_4_aaa[4] = {
	0x41, 0x42, 0x43, 0x00,
};
static const unsigned char _v_embed_blob_2_bbb[2] = { 0x58, 0x59 };
static const embed_file__EmbedFileChunk _v_embed_blob_6_ccc[2] = {
	{ (u8*)_v_embed_blob_4_aaa, 4 },
	{ (u8*)_v_embed_blob_2_bbb, 2 },
};
'
	clean_prefix, embeds_src := extract_embed_blobs(prefix)
	// Positive assertions: embed blobs become extern decls in clean_prefix and external defs in embeds_src.
	assert clean_prefix.contains('extern const unsigned char _v_embed_blob_4_aaa[4];\n')
	assert clean_prefix.contains('extern const unsigned char _v_embed_blob_2_bbb[2];\n')
	assert clean_prefix.contains('extern const embed_file__EmbedFileChunk _v_embed_blob_6_ccc[2];\n')
	assert !clean_prefix.contains('0x41')
	assert !clean_prefix.contains('static const unsigned char _v_embed_blob_')
	assert !clean_prefix.contains('static const embed_file__EmbedFileChunk _v_embed_blob_')
	assert embeds_src.contains('const unsigned char _v_embed_blob_4_aaa[4] = {')
	assert embeds_src.contains('const unsigned char _v_embed_blob_2_bbb[2] = { 0x58, 0x59 };')
	assert embeds_src.contains('const embed_file__EmbedFileChunk _v_embed_blob_6_ccc[2] = {')
	assert !embeds_src.contains('static const unsigned char _v_embed_blob_')
	assert !embeds_src.contains('static const embed_file__EmbedFileChunk _v_embed_blob_')

	// Negative assertions: non-embed static arrays and extern _v_embed_joined_* stay untouched.
	assert clean_prefix.contains('extern u8* _v_embed_joined_x;\n')
	assert clean_prefix.contains('static const unsigned char other[4] = { 1, 2, 3, 4 };\n')
	assert !embeds_src.contains('other[4]')
	assert !embeds_src.contains('_v_embed_joined_x')

	// Sabotage: unterminated blob block must fail safe without dropping bytes.
	unterm := 'static const unsigned char _v_embed_blob_2_bad[2] = {\n\t0x01, 0x02\n'
	u_clean, u_emb := extract_embed_blobs(unterm)
	assert u_clean == unterm && u_emb == ''

	// Compile & link clean_prefix + embeds_src with clang and verify exact runtime bytes and chunk metadata.
	dir := os.join_path(os.temp_dir(), 'es_pcc_emb_${os.getpid()}')
	if os.exists(dir) {
		os.rmdir_all(dir) or { panic(err) }
	}
	os.mkdir_all(dir) or { assert false }
	defer {
		if os.exists(dir) {
			os.rmdir_all(dir) or { panic(err) }
		}
	}
	u0_c := os.join_path(dir, 'unit_0.c')
	emb_c := os.join_path(dir, 'embeds.c')
	u0_o := os.join_path(dir, 'unit_0.o')
	emb_o := os.join_path(dir, 'embeds.o')
	bin_p := os.join_path(dir, 'emb_check')
	main_src := clean_prefix + '
int main(void) {
	if (_v_embed_blob_4_aaa[0] != 0x41 || _v_embed_blob_4_aaa[2] != 0x43) return 1;
	if (_v_embed_blob_2_bbb[0] != 0x58 || _v_embed_blob_2_bbb[1] != 0x59) return 2;
	if (_v_embed_blob_6_ccc[0].len != 4 || _v_embed_blob_6_ccc[0].data != _v_embed_blob_4_aaa) return 3;
	if (_v_embed_blob_6_ccc[1].len != 2 || _v_embed_blob_6_ccc[1].data != _v_embed_blob_2_bbb) return 4;
	if (other[3] != 4) return 5;
	return 0;
}
'
	os.write_file(u0_c, main_src) or { assert false }
	os.write_file(emb_c, embeds_src) or { assert false }
	cc := resolve_compiler_path('clang')
	rc1, out1 := run_exec(cc, ['-O1', '-c', u0_c, '-o', u0_o])
	assert rc1 == 0, 'unit_0.c compile failed: ${out1}'
	rc2, out2 := run_exec(cc, ['-O0', '-c', emb_c, '-o', emb_o])
	assert rc2 == 0, 'embeds.c compile failed: ${out2}'
	rc3, out3 := run_exec(cc, [u0_o, emb_o, '-o', bin_p])
	assert rc3 == 0, 'link failed: ${out3}'
	rc4, out4 := run_exec(bin_p, []string{})
	assert rc4 == 0, 'emb_check failed (rc=${rc4}): ${out4}'
}

fn test_behavior_env_sig_ignores_harness_vars() {
	keys := ['ESV_FV_WORK_TMP', 'ESV_FV_LANE_PID', 'ESV_FV_MAX_TOTAL', 'ESV_PCC_GATE_FIFO',
		'ESV_PCC_FULL_JOBS']
	mut saved := map[string]?string{}
	for k in keys {
		if k in os.environ() {
			saved[k] = os.getenv(k)
		} else {
			saved[k] = none
		}
		os.unsetenv(k)
	}
	defer {
		for k in keys {
			if v := saved[k] {
				os.setenv(k, v, true)
			} else {
				os.unsetenv(k)
			}
		}
	}
	base_sig := collect_behavior_env_sig()
	os.setenv('ESV_FV_WORK_TMP', '/tmp/fv_a', true)
	os.setenv('ESV_FV_LANE_PID', '12345', true)
	os.setenv('ESV_FV_MAX_TOTAL', '6', true)
	os.setenv('ESV_PCC_GATE_FIFO', '/tmp/fifo_a', true)
	os.setenv('ESV_PCC_FULL_JOBS', '6', true)
	sig_a := collect_behavior_env_sig()
	assert sig_a == base_sig
	os.setenv('ESV_FV_WORK_TMP', '/tmp/fv_b', true)
	os.setenv('ESV_FV_LANE_PID', '67890', true)
	os.setenv('ESV_PCC_GATE_FIFO', '/tmp/fifo_b', true)
	sig_b := collect_behavior_env_sig()
	assert sig_b == base_sig
}

fn test_dynamic_pool_jobs_reclaims_idle_slots() {
	dir := os.join_path(os.temp_dir(), 'es_pcc_dyn_${os.getpid()}')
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
	assert pcc_pid_alive(p1.pid) && pcc_pid_alive(p2.pid)
	assert dynamic_pool_jobs(2, 6, dir, my_pid) == 2
	os.write_file(os.join_path(dir, 'lane_slots'), '${my_pid} 2\n${p1.pid} 1\n999999999 3\n') or {
		assert false
	}
	assert dynamic_pool_jobs(2, 6, dir, my_pid) == 2
	os.write_file(os.join_path(dir, 'lanes_recorded'), '') or { assert false }
	// 2 live lanes -> 3+3 == 6.
	g1 := dynamic_pool_jobs(1, 6, dir, my_pid)
	g2 := dynamic_pool_jobs(1, 6, dir, p1.pid)
	assert g1 == 3 && g2 == 3 && g1 + g2 == 6, '2-lane expected 3+3=6, got ${g1}+${g2}'
	persisted := os.read_file(os.join_path(dir, 'lane_slots')) or { '' }
	assert persisted.split_into_lines().contains('${my_pid} 3'), 'expected persisted "${my_pid} 3", got:\n${persisted}'
	// 3 live lanes -> 2+2+2 == 6.
	os.write_file(os.join_path(dir, 'lane_slots'), '${my_pid} 1\n${p1.pid} 1\n${p2.pid} 1\n') or {
		assert false
	}
	t1 := dynamic_pool_jobs(1, 6, dir, my_pid)
	t2 := dynamic_pool_jobs(1, 6, dir, p1.pid)
	t3 := dynamic_pool_jobs(1, 6, dir, p2.pid)
	assert t1 == 2 && t2 == 2 && t3 == 2 && t1 + t2 + t3 == 6, '3-lane expected 2+2+2=6, got ${t1}+${t2}+${t3}'
	// Odd max_jobs=5 with 2 live lanes -> 3+2 == 5.
	os.write_file(os.join_path(dir, 'lane_slots'), '${my_pid} 1\n${p1.pid} 1\n') or {
		assert false
	}
	o1 := dynamic_pool_jobs(1, 5, dir, my_pid)
	o2 := dynamic_pool_jobs(1, 5, dir, p1.pid)
	assert o1 == 3 && o2 == 2 && o1 + o2 == 5, 'odd 2-lane expected 3+2=5, got ${o1}+${o2}'
	// Duplicate sibling PID rows must not double-count.
	os.write_file(os.join_path(dir, 'lane_slots'), '${my_pid} 1\n${p1.pid} 1\n${p1.pid} 4\n') or {
		assert false
	}
	assert dynamic_pool_jobs(1, 6, dir, my_pid) == 3
	dup_rows := os.read_file(os.join_path(dir, 'lane_slots')) or { '' }
	assert dup_rows.split_into_lines().filter(it.starts_with('${p1.pid} ')).len == 1
	// Invalid lane_pid <= 0 returns base_jobs without touching lane_slots.
	assert dynamic_pool_jobs(2, 6, dir, 0) == 2
	assert dynamic_pool_jobs(2, 6, dir, -3) == 2
	assert (os.read_file(os.join_path(dir, 'lane_slots')) or { '' }) == dup_rows
	// Release resets back to base_jobs and preserves live sibling while pruning dead PID.
	os.write_file(os.join_path(dir, 'lane_slots'), '${my_pid} 3\n${p1.pid} 1\n999999999 3\n') or {
		assert false
	}
	release_pool_slots(2, dir, my_pid)
	released := os.read_file(os.join_path(dir, 'lane_slots')) or { '' }
	assert released.split_into_lines().contains('${my_pid} 2'), 'expected released "${my_pid} 2", got:\n${released}'
	assert released.split_into_lines().contains('${p1.pid} 1'), 'live sibling must be preserved:\n${released}'
	assert !released.contains('999999999'), 'dead sibling must be pruned:\n${released}'
	// 0 live siblings -> claims full 6.
	os.write_file(os.join_path(dir, 'lane_slots'), '${my_pid} 2\n999999999 3\n') or {
		assert false
	}
	assert dynamic_pool_jobs(2, 6, dir, my_pid) == 6
	solo_persisted := os.read_file(os.join_path(dir, 'lane_slots')) or { '' }
	assert solo_persisted.split_into_lines().contains('${my_pid} 6'), 'expected solo "${my_pid} 6", got:\n${solo_persisted}'
	// Concurrent workers claiming across 3 live lanes never overshoot max_jobs=6.
	os.write_file(os.join_path(dir, 'lane_slots'), '${my_pid} 1\n${p1.pid} 1\n${p2.pid} 1\n') or {
		assert false
	}
	pids := [my_pid, p1.pid, p2.pid]
	mut ths := []thread int{}
	for idx in 0 .. pids.len {
		lp := pids[idx]
		ths << spawn fn [dir, lp] () int {
			return dynamic_pool_jobs(1, 6, dir, lp)
		}()
	}
	mut sum_claims := 0
	for th in ths {
		v := th.wait()
		assert v >= 1 && v <= 2, 'concurrent 3-lane claim out of [1,2]: ${v}'
		sum_claims += v
	}
	assert sum_claims == 6, 'concurrent 3-lane sum expected 6, got ${sum_claims}'
}

fn test_stat_hash_cache_deterministic_across_file_age_and_edits() {
	dir := os.join_path(os.temp_dir(), 'es_pcc_shc_${os.getpid()}')
	if os.exists(dir) {
		os.rmdir_all(dir) or { panic(err) }
	}
	os.mkdir_all(dir) or { assert false }
	defer {
		if os.exists(dir) {
			os.rmdir_all(dir) or { panic(err) }
		}
	}
	hdr_a := os.join_path(dir, 'a.h')
	hdr_b := os.join_path(dir, 'b.h')
	dep_f := os.join_path(dir, 'out.d')
	os.write_file(hdr_a, '#define A 1\n') or { assert false }
	os.write_file(hdr_b, '#define B 2\n') or { assert false }
	os.write_file(dep_f, 'out.pch: ${hdr_a} ${hdr_b}\n') or { assert false }

	// Brand-new file (age <= 2s) vs settled file (age > 2s) MUST yield identical sig.
	mut shc1 := load_stat_hash_cache(dir)
	sig_fresh := compute_deps_sig_cached(dep_f, mut shc1, '') or {
		assert false, 'fresh compute_deps_sig_cached failed: ${err}'
		return
	}
	rc_t, _ := run_exec(resolve_compiler_path('touch'), ['-d', '10 seconds ago', hdr_a, hdr_b])
	assert rc_t == 0
	sig_aged := compute_deps_sig_cached(dep_f, mut shc1, '') or {
		assert false, 'aged compute_deps_sig_cached failed: ${err}'
		return
	}
	assert sig_fresh == sig_aged, 'sig must be identical across <=2s fresh and >2s settled files'
	shc1.save()

	// Reload from disk sidecar cache and verify hit matches.
	mut shc2 := load_stat_hash_cache(dir)
	sig_reloaded := compute_deps_sig_cached(dep_f, mut shc2, '') or {
		assert false, 'reloaded compute_deps_sig_cached failed: ${err}'
		return
	}
	assert sig_reloaded == sig_fresh

	// Skipping hdr_a excludes it from ext deps sig; editing hdr_a does not change skipped sig,
	// while editing hdr_b MUST change it.
	sig_skip_a1 := compute_deps_sig_cached(dep_f, mut shc2, hdr_a) or { '' }
	os.write_file(hdr_a, '#define A 999\n') or { assert false }
	sig_skip_a2 := compute_deps_sig_cached(dep_f, mut shc2, hdr_a) or { '' }
	assert sig_skip_a1 == sig_skip_a2
	sig_all_edited := compute_deps_sig_cached(dep_f, mut shc2, '') or { '' }
	assert sig_all_edited != sig_fresh, 'editing dep file MUST change full sig'
	os.write_file(hdr_b, '#define B 777\n') or { assert false }
	sig_skip_a3 := compute_deps_sig_cached(dep_f, mut shc2, hdr_a) or { '' }
	assert sig_skip_a3 != sig_skip_a1, 'editing non-skipped dep MUST change sig'
}

fn test_extract_and_rewrite_string_literals_stable_and_lex_safe() {
	prefix1 := '#include <stdint.h>
typedef uint8_t u8;
typedef struct string { u8* str; int len; int is_lit; } string;
#pragma push_macro("_SL")
#undef _SL
#define _SL(id, s, n) static const string id = {(u8*)s, n, 1}
_SL(_s0, "hello", 5);
_SL(_s1, "world", 5);
_SL(_s2, "multi "
"line", 10);
#undef _SL
#pragma pop_macro("_SL")
extern int global_x;
'
	// Build 2 inserts a new literal at _s0, shifting "hello" -> _s1, "world" -> _s2, "multi line" -> _s3.
	prefix2 := '#include <stdint.h>
typedef uint8_t u8;
typedef struct string { u8* str; int len; int is_lit; } string;
#pragma push_macro("_SL")
#undef _SL
#define _SL(id, s, n) static const string id = {(u8*)s, n, 1}
_SL(_s0, "inserted", 8);
_SL(_s1, "hello", 5);
_SL(_s2, "world", 5);
_SL(_s3, "multi "
"line", 10);
#undef _SL
#pragma pop_macro("_SL")
extern int global_x;
'
	clean1, _, tbl1 := extract_string_literals(prefix1)
	clean2, _, tbl2 := extract_string_literals(prefix2)
	assert clean1 == clean2, 'stripped prefixes must be identical when only _SL literals change'
	assert !clean1.contains('_SL(_s0') && !clean1.contains('_SL(_s2')
	assert tbl1.orig_to_stable['_s2'] == tbl2.orig_to_stable['_s3']

	fn1 := 'string foo(struct Obj* p) {
	// comment _s0 _s1
	/* block _s0 */
	const char* lit = "_s0 _s1";
	int field = p->_s0 + obj._s1 + keep_s0;
	(void)lit; (void)field;
	return _s0;
}
'
	fn2 := 'string foo(struct Obj* p) {
	// comment _s0 _s1
	/* block _s0 */
	const char* lit = "_s0 _s1";
	int field = p->_s0 + obj._s1 + keep_s0;
	(void)lit; (void)field;
	return _s1;
}
'
	rw1, used1 := rewrite_sl_refs(fn1, &tbl1)
	rw2, used2 := rewrite_sl_refs(fn2, &tbl2)
	assert rw1 == rw2, 'renumbered _sN referencing same string must rewrite identically'
	assert used1 == used2 && used1.len == 1
	assert rw1.contains('const char* lit = "_s0 _s1";'), 'must not rewrite inside string literals'
	assert rw1.contains('p->_s0 + obj._s1 + keep_s0;'), 'must not rewrite member access or suffixes'
	assert rw1.contains('// comment _s0 _s1'), 'must not rewrite comments'

	// Compile & run rewritten C unit with clang to prove valid runtime semantics.
	dir := os.join_path(os.temp_dir(), 'es_pcc_sl_${os.getpid()}')
	if os.exists(dir) {
		os.rmdir_all(dir) or { panic(err) }
	}
	os.mkdir_all(dir) or { assert false }
	defer {
		if os.exists(dir) {
			os.rmdir_all(dir) or { panic(err) }
		}
	}
	c_src := '${clean1}\n#include <string.h>\n${format_sl_block(used1, &tbl1)}\n' +
		'int main(void) { string s = ${used1[0]}; return (s.len == 5 && memcmp(s.str, "hello", 5) == 0) ? 0 : 1; }\n'
	c_path := os.join_path(dir, 'sl_check.c')
	bin_p := os.join_path(dir, 'sl_check')
	os.write_file(c_path, c_src) or { assert false }
	cc := resolve_compiler_path('clang')
	rc_c, out_c := run_exec(cc, ['-O1', c_path, '-o', bin_p])
	assert rc_c == 0, 'sl_check compile failed: ${out_c}'
	rc_r, out_r := run_exec(bin_p, []string{})
	assert rc_r == 0, 'sl_check runtime failed: ${out_r}'
}

fn test_header_decl_index_soundness_positive_and_sabotage() {
	base_hdr := '#include <stdint.h>
#define V_NULL ((void*)0)
typedef enum {
	mod__EnumC__zero = 0,
	mod__EnumC__one = 1
} mod__EnumC;
typedef struct mod__StructB mod__StructB;
struct mod__StructB {
	mod__EnumC tag;
	int val;
};
typedef struct other__Unrelated other__Unrelated;
struct other__Unrelated {
	int a;
};
#define mod__const_val (42)
#define other__const_val (7)
extern int mod__global_x;
int mod__fn_a(mod__StructB* b);
int other__fn_z(other__Unrelated* u);
'
	chunk := 'int caller(void) { return mod__fn_a(V_NULL) + mod__const_val + mod__global_x; }\n'
	idx1 := build_header_decl_index(base_hdr)
	sig1 := chunk_decls_signature(chunk, &idx1)

	// 1. Positive (isolation): adding/modifying unrelated struct, define, fn-ptr typedef returning struct,
	//    and prototype must NOT change base_sig or chunk_decls_signature.
	hdr_unrel := base_hdr.replace('int a;\n};', 'int a;\n\tdouble extra;\n};')
		.replace('#define other__const_val (7)', '#define other__const_val (99)') +
		'typedef struct brand_new__Foo brand_new__Foo;\nstruct brand_new__Foo { int q; };\n' +
		'typedef struct brand_new__Foo (*_fn_ptr_deadbeef12345678)(int, brand_new__Foo*);\n' +
		'int brand_new__run(brand_new__Foo* f);\n'
	idx_unrel := build_header_decl_index(hdr_unrel)
	assert idx_unrel.base_sig == idx1.base_sig
	assert chunk_decls_signature(chunk, &idx_unrel) == sig1, 'unrelated decl edits must keep chunk sig identical'

	// 2. Positive (order invariance): moving an enum to the bottom keeps sig identical.
	hdr_reordered := base_hdr.replace('typedef enum {\n\tmod__EnumC__zero = 0,\n\tmod__EnumC__one = 1\n} mod__EnumC;\n',
		'') + 'typedef enum {\n\tmod__EnumC__zero = 0,\n\tmod__EnumC__one = 1\n} mod__EnumC;\n'
	idx_reord := build_header_decl_index(hdr_reordered)
	assert chunk_decls_signature(chunk, &idx_reord) == sig1, 'reordering decls must keep chunk sig identical'

	// 3. Sabotage (transitive): changing EnumC -> StructB -> fn_a -> chunk MUST change sig.
	hdr_enum_chg := base_hdr.replace('mod__EnumC__one = 1', 'mod__EnumC__one = 2')
	idx_enum_chg := build_header_decl_index(hdr_enum_chg)
	assert chunk_decls_signature(chunk, &idx_enum_chg) != sig1, 'transitive enum change MUST invalidate chunk'

	// 4. Sabotage (direct define & extern & prototype): each MUST change sig.
	hdr_def_chg := base_hdr.replace('#define mod__const_val (42)', '#define mod__const_val (43)')
	idx_def_chg := build_header_decl_index(hdr_def_chg)
	assert chunk_decls_signature(chunk, &idx_def_chg) != sig1
	hdr_ext_chg := base_hdr.replace('extern int mod__global_x;', 'extern long mod__global_x;')
	idx_ext_chg := build_header_decl_index(hdr_ext_chg)
	assert chunk_decls_signature(chunk, &idx_ext_chg) != sig1
	hdr_fn_chg := base_hdr.replace('int mod__fn_a(mod__StructB* b);', 'long mod__fn_a(mod__StructB* b);')
	idx_fn_chg := build_header_decl_index(hdr_fn_chg)
	assert chunk_decls_signature(chunk, &idx_fn_chg) != sig1

	// 5. Sabotage (base macro): changing non-__ macro MUST change base_sig.
	hdr_base_chg := base_hdr.replace('#define V_NULL ((void*)0)', '#define V_NULL 0')
	assert build_header_decl_index(hdr_base_chg).base_sig != idx1.base_sig
}

fn test_split_body_into_chunks_grouped_order_invariant() {
	b1 := 'void mod_a__Type1__f1(void) {\n\treturn;\n}\nvoid mod_b__g1(void) {\n\treturn;\n}\nvoid mod_a__Type1__f2(void) {\n\treturn;\n}\n'
	b2 := 'void mod_a__Type1__f2(void) {\n\treturn;\n}\nvoid mod_b__g1(void) {\n\treturn;\n}\nvoid mod_a__Type1__f1(void) {\n\treturn;\n}\n'
	c1 := split_body_into_chunks_grouped(b1, 16)
	c2 := split_body_into_chunks_grouped(b2, 16)
	assert c1 == c2, 'reordered functions must produce byte-identical grouped chunks'
	// Both mod_a__Type1 methods must land in the same chunk.
	mut found_pair := false
	for ch in c1 {
		if ch.body.contains('mod_a__Type1__f1') && ch.body.contains('mod_a__Type1__f2') {
			found_pair = true
		}
	}
	assert found_pair, 'methods of same module/type must colocate in one chunk'
}

fn test_base_sb_macro_to_indexed_decl_sabotage() {
	hdr1 := '#define array_set(a, i, v) array__set((a), (i), (v))
typedef enum {
	ArrayFlags__noslices = 0,
	ArrayFlags__is_slice = 1
} ArrayFlags;
void array__set(void* a, int i, void* v);
'
	hdr_changed_proto := hdr1.replace('void array__set(void* a, int i, void* v);',
		'int array__set(void* a, long i, void* v);')
	idx1 := build_header_decl_index(hdr1)
	idx2 := build_header_decl_index(hdr_changed_proto)
	assert idx1.base_sig != idx2.base_sig, 'changing an indexed decl referenced by a base_sb macro MUST invalidate base_sig'
}

fn test_pragma_pack_move_sabotage() {
	hdr_a := '#pragma pack(push, 1)
struct net__Ip {
	int a;
	char b;
};
#pragma pack(pop)
struct net__Other {
	int x;
	char y;
};
'
	hdr_b := 'struct net__Ip {
	int a;
	char b;
};
#pragma pack(push, 1)
struct net__Other {
	int x;
	char y;
};
#pragma pack(pop)
'
	idx_a := build_header_decl_index(hdr_a)
	idx_b := build_header_decl_index(hdr_b)
	assert idx_a.base_sig != idx_b.base_sig, 'moving #pragma pack(push, 1) from struct A to struct B MUST change base_sig'
}

fn test_classify_header_decl_fails_closed_on_ambiguous_forms() {
	ambiguous := [
		'V_CRT_LINKAGE int V_CRT_CALL (getchar)(void);',
		'static inline __attribute__((always_inline)) int mod__fast(int x) { return x; }',
		'int (*mod__hook)(int x);',
		'typedef int mod__Fn(int x);',
		'extern int mod__a, mod__b;',
		'struct mod__S { int x; } mod__var;',
		'typedef enum { /* comment */ mod__E__a = 0 } mod__E;',
	]
	for item in ambiguous {
		names := classify_header_decl_names(item)
		assert names.len == 0, 'ambiguous declarator MUST fail closed into base_sb: ${item} -> ${names}'
	}
	// Verify all_include_flags_abs handles glued and two-token include/sysroot flags.
	assert all_include_flags_abs(['-I/usr/include', '-isystem/opt/inc', '--sysroot=/sys', '-B/usr/bin'])
	assert !all_include_flags_abs(['-isystemrel/inc'])
	assert !all_include_flags_abs(['-iquote', 'local_inc'])
	assert !all_include_flags_abs(['--sysroot=rel_sys'])
}

fn test_header_referenced_sl_compiles_and_links_without_redefinition() {
	prefix := '#include <stdint.h>
#include <string.h>
typedef uint8_t u8;
struct string { u8* str; int len; int is_lit; };
typedef struct string string;
#pragma push_macro("_SL")
#undef _SL
#define _SL(id, s, n) static const string id = {(u8*)s, n, 1}
_SL(_s0, "shared_hdr", 10);
_SL(_s1, "chunk_only", 10);
#undef _SL
#pragma pop_macro("_SL")
static inline string hdr_get_shared(void) { return _s0; }
'
	clean_no_sl, _, sl_tbl := extract_string_literals(prefix)
	hdr_rw, hdr_used := rewrite_sl_refs(clean_no_sl, &sl_tbl)
	assert hdr_used.len == 1
	header := insert_sl_block_in_header(hdr_rw, format_sl_block(hdr_used, &sl_tbl))
	mut hdr_sl_set := map[string]bool{}
	for sid in hdr_used {
		hdr_sl_set[sid] = true
	}

	chunk_raw := 'int main(void) {
	string a = hdr_get_shared();
	string b = _s0;
	string c = _s1;
	int cmp = (1 > 0) ? 1 : 0;
	return (cmp && a.len == 10 && b.len == 10 && c.len == 10 && memcmp(a.str, b.str, 10) == 0 && memcmp(c.str, "chunk_only", 10) == 0) ? 0 : 1;
}
'
	chunk_rw, chunk_raw_used := rewrite_sl_refs(chunk_raw, &sl_tbl)
	chunk_filtered := filter_out_sl_ids(chunk_raw_used, hdr_sl_set)
	assert chunk_filtered.len == 1, 'header-defined _SL must be filtered out of chunk to prevent redefinition'
	chunk_src := '${format_sl_block(chunk_filtered, &sl_tbl)}\n${chunk_rw}'

	dir := os.join_path(os.temp_dir(), 'es_pcc_hdr_sl_${os.getpid()}')
	if os.exists(dir) {
		os.rmdir_all(dir) or { panic(err) }
	}
	os.mkdir_all(dir) or { assert false }
	defer {
		if os.exists(dir) {
			os.rmdir_all(dir) or { panic(err) }
		}
	}
	h_path := os.join_path(dir, 'hdr.h')
	pch_path := os.join_path(dir, 'hdr.h.pch')
	c_path := os.join_path(dir, 'chunk.c')
	bin_p := os.join_path(dir, 'check_hdr_sl')
	os.write_file(h_path, header) or { assert false }
	os.write_file(c_path, chunk_src) or { assert false }
	cc := resolve_compiler_path('clang')
	rc_p, out_p := run_exec(cc, ['-O1', '-x', 'c-header', h_path, '-o', pch_path])
	assert rc_p == 0, 'PCH compile failed: ${out_p}'
	rc_c, out_c := run_exec(cc, ['-O1', '-include-pch', pch_path, c_path, '-o', bin_p])
	assert rc_c == 0, 'chunk compile+link failed: ${out_c}'
	rc_r, out_r := run_exec(bin_p, []string{})
	assert rc_r == 0, 'check_hdr_sl failed: ${out_r}'
}

fn test_rewrite_sl_refs_gt_vs_arrow_paste_and_collisions() {
	prefix := '#pragma push_macro("_SL")
#undef _SL
#define _SL(id, s, n) static const string id = {(u8*)s, n, 1}
_SL(_s0, "alpha", 5);
_SL(_s1, "beta", 4);
_SL(_s2, "gamma", 5);
_SL(_s3, "delta", 5);
#undef _SL
#pragma pop_macro("_SL")
'
	_, _, mut tbl := extract_string_literals(prefix)
	// Collisions: `int _s1 = 7;`, fn-ptr `int (*_s2)(void)`, and `#if defined(_s3)` -> excluded from rewriting.
	src := '#include <stdio.h>
#define _s0_macro(x) (x)
#if defined(_s3)
#endif
int f(int a, struct P* p, int (*_s2)(void)) {
	int _s1 = 7;
	int cmp = a > _s0;
	int fld = p->_s0;
	// line comment _s0 \\
	_s0 still in comment
	return cmp + fld + _s1 + (_s2 != 0);
}
'
	preserved := exclude_colliding_sl_names([src], mut tbl)
	assert preserved.contains('_SL(_s1, "beta", 4);'), 'colliding _s1 must be preserved verbatim'
	assert preserved.contains('_SL(_s2, "gamma", 5);'), 'fn-ptr colliding _s2 must be preserved verbatim'
	assert preserved.contains('_SL(_s3, "delta", 5);'), 'defined(_s3) colliding _s3 must be preserved verbatim'
	assert '_s1' !in tbl.orig_to_stable && '_s2' !in tbl.orig_to_stable && '_s3' !in tbl.orig_to_stable
	assert '_s0' in tbl.orig_to_stable
	rw, used := rewrite_sl_refs(src, &tbl)
	assert used.len == 1
	assert rw.contains('int cmp = a > _vsl_'), 'binary > _s0 MUST be rewritten'
	assert rw.contains('int fld = p->_s0;'), 'arrow member p->_s0 must NOT be rewritten'
	assert rw.contains('int _s1 = 7;'), 'colliding _s1 must NOT be rewritten'
	assert rw.contains('int (*_s2)(void)'), 'fn-ptr _s2 must NOT be rewritten'
	assert rw.contains('#if defined(_s3)'), 'defined(_s3) must NOT be rewritten'
	assert rw.contains('_s0 still in comment'), 'backslash-continued // comment must NOT be rewritten'

	// Inline `typedef struct string { ... } string;` anchor placement check.
	inline_hdr := 'typedef struct string { unsigned char* str; int len; int is_lit; } string;\nstatic inline string h(void) { return _vsl_abc; }\n'
	placed := insert_sl_block_in_header(inline_hdr, '/* SL_BLOCK */')
	assert placed.index('} string;\n/* SL_BLOCK */') != none, 'SL block must be placed after inline typedef struct string { ... } string;'
}

fn test_stat_hash_follows_symlink_target_edits() {
	dir := os.join_path(os.temp_dir(), 'es_pcc_sym_${os.getpid()}')
	if os.exists(dir) {
		os.rmdir_all(dir) or { panic(err) }
	}
	os.mkdir_all(dir) or { assert false }
	defer {
		if os.exists(dir) {
			os.rmdir_all(dir) or { panic(err) }
		}
	}
	target := os.join_path(dir, 'target.h')
	link := os.join_path(dir, 'link.h')
	dep_f := os.join_path(dir, 'sym.d')
	os.write_file(target, '#define V 1\n') or { assert false }
	os.symlink(target, link) or { assert false }
	os.write_file(dep_f, 'out.o: ${link}\n') or { assert false }
	rc_t, _ := run_exec(resolve_compiler_path('touch'), ['-h', '-d', '10 seconds ago', target,
		link])
	assert rc_t == 0

	mut shc := load_stat_hash_cache(dir)
	sig1 := compute_deps_sig_cached(dep_f, mut shc, '') or { '' }
	assert sig1.len == 64
	// Modify ONLY target.h (link.h symlink itself is untouched!) and age target.h.
	os.write_file(target, '#define V 22222\n') or { assert false }
	rc_t2, _ := run_exec(resolve_compiler_path('touch'), ['-d', '10 seconds ago', target])
	assert rc_t2 == 0
	sig2 := compute_deps_sig_cached(dep_f, mut shc, '') or { '' }
	assert sig2 != sig1, 'editing symlink target MUST invalidate cached SHA-256 (C.stat vs C.lstat)'
}

fn test_pcc_fd_is_tmpfs_and_dep_sig_order_invariant() {
	assert !pcc_fd_is_tmpfs(-1), 'invalid fd must fail closed to non-tmpfs'
	dir := os.join_path(os.temp_dir(), 'es_pcc_ord_${os.getpid()}')
	if os.exists(dir) {
		os.rmdir_all(dir) or { panic(err) }
	}
	os.mkdir_all(dir) or { assert false }
	defer {
		if os.exists(dir) {
			os.rmdir_all(dir) or { panic(err) }
		}
	}
	h1 := os.join_path(dir, 'one.h')
	h2 := os.join_path(dir, 'two.h')
	d1 := os.join_path(dir, 'a.d')
	d2 := os.join_path(dir, 'b.d')
	os.write_file(h1, '#define ONE 1\n') or { assert false }
	os.write_file(h2, '#define TWO 2\n') or { assert false }
	os.write_file(d1, 'out.o: ${h1} ${h2} ${h1}\n') or { assert false }
	os.write_file(d2, 'out.o: ${h2} ${h1}\n') or { assert false }
	mut shc := load_stat_hash_cache(dir)
	s1 := compute_deps_sig_cached(d1, mut shc, '') or { '' }
	s2 := compute_deps_sig_cached(d2, mut shc, '') or { '' }
	assert s1.len == 64 && s1 == s2, 'dep sig must be order-invariant and deduplicated'
	shc.save()
	assert shc.dirty_gen == 0

	// Concurrent overwrite with unchanged entries.len during save() must keep dirty_gen > 0.
	shc.mu.lock()
	shc.entries[h1] = StatHashEntry{
		stat_sig:   '11:11:11:11:11'
		sha256_hex: 'a'.repeat(64)
	}
	shc.dirty_gen++
	shc.mu.unlock()
	assert shc.dirty_gen == 1
	snap_done := chan bool{cap: 1}
	proceed := chan bool{cap: 1}
	shc_ptr := voidptr(shc)
	saver := spawn fn [shc_ptr, snap_done, proceed] () {
		mut s := unsafe { &StatHashCache(shc_ptr) }
		s.save_with_after_snap(fn [snap_done, proceed] () {
			snap_done <- true
			_ := <-proceed
		})
	}()
	_ := <-snap_done
	shc.mu.lock()
	prev_len := shc.entries.len
	updated_hex := 'f'.repeat(64)
	shc.entries[h1] = StatHashEntry{
		stat_sig:   '99:99:99:99:99'
		sha256_hex: updated_hex
	}
	shc.dirty_gen++
	assert shc.entries.len == prev_len
	shc.mu.unlock()
	proceed <- true
	saver.wait()
	assert shc.dirty_gen > 0, 'dirty_gen must remain > 0 when an entry was overwritten during save()'
	shc.save()
	assert shc.dirty_gen == 0
	saved_tsv := os.read_file(shc.path) or { '' }
	assert saved_tsv.contains('${updated_hex}\t99:99:99:99:99\t${h1}')

	// Cross-check pcc_fd_is_tmpfs on non-tmpfs temp dir (e.g. ext4 /tmp) against stat -f -c %t.
	tmp_fd := C.open(&char(h1.str), C.O_RDONLY | C.O_CLOEXEC)
	assert tmp_fd >= 0
	tmp_is_t := pcc_fd_is_tmpfs(tmp_fd)
	C.close(tmp_fd)
	if stat_bin := os.find_abs_path_of_executable('stat') {
		rc_t, out_t := run_exec(stat_bin, ['-f', '-c', '%t', h1])
		if rc_t == 0 {
			want_t := out_t.trim_space().to_lower() == '1021994'
			assert tmp_is_t == want_t, 'non-tmpfs pcc_fd_is_tmpfs=${tmp_is_t} disagreed with stat -f %t=${out_t.trim_space()}'
		}
	}

	// Probe tmpfs detection on /dev/shm when writable and atomic_write_file succeeds.
	if os.is_dir('/dev/shm') && os.is_writable('/dev/shm') {
		shm_dir := os.join_path('/dev/shm', 'es_pcc_tmpfs_${os.getpid()}')
		os.mkdir_all(shm_dir) or { assert false }
		defer {
			if os.exists(shm_dir) {
				os.rmdir_all(shm_dir) or { panic(err) }
			}
		}
		shm_f := os.join_path(shm_dir, 'ok.txt')
		atomic_write_file(shm_f, 'tmpfs_ok\n') or {
			assert false, 'atomic_write_file on /dev/shm failed: ${err}'
			return
		}
		assert (os.read_file(shm_f) or { '' }) == 'tmpfs_ok\n'
		fd := C.open(&char(shm_f.str), C.O_RDONLY | C.O_CLOEXEC)
		assert fd >= 0
		is_t := pcc_fd_is_tmpfs(fd)
		C.close(fd)
		if stat_bin := os.find_abs_path_of_executable('stat') {
			rc_st, out_st := run_exec(stat_bin, ['-f', '-c', '%t', shm_f])
			if rc_st == 0 {
				want_t := out_st.trim_space().to_lower() == '1021994'
				assert is_t == want_t, 'pcc_fd_is_tmpfs=${is_t} disagreed with stat -f %t=${out_st.trim_space()}'
			}
		}
	}
}
