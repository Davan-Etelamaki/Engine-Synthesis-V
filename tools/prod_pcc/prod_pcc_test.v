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
	live_pid := os.getppid()
	assert dynamic_pool_jobs(2, 6, dir, my_pid) == 2
	os.write_file(os.join_path(dir, 'lane_slots'), '${my_pid} 2\n${live_pid} 1\n999999999 3\n') or {
		assert false
	}
	assert dynamic_pool_jobs(2, 6, dir, my_pid) == 2
	os.write_file(os.join_path(dir, 'lanes_recorded'), '') or { assert false }
	assert dynamic_pool_jobs(2, 6, dir, my_pid) == 5
}
