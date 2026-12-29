// Scope: Unit tests for tools/gen_stubs deterministic emit, reproducible
// GEN-GOV-01 provenance manifests, atomic writes, param-type normalization,
// symlink skipping, CLI validation, and positive/sabotage parity checks
// (mismatched param type, orphan stub def, intra-group duplicate def).
module main

import os

fn make_temp_dir(tag string) string {
	dir := os.join_path(os.temp_dir(), 'gen_stubs_test_${os.getpid()}_${tag}')
	os.mkdir_all(dir) or { panic('cannot create temp dir ${dir}: ${err.msg()}') }
	return dir
}

fn write_fixture(path string, content string) {
	parent := os.dir(path)
	if parent.len > 0 && parent != '.' {
		os.mkdir_all(parent) or { panic('cannot create parent ${parent}: ${err.msg()}') }
	}
	os.write_file(path, content) or { panic('cannot write ${path}: ${err.msg()}') }
}

fn test_normalize_param_type_and_cli_validation() {
	assert normalize_param_type('const float * params_24') == 'const float*'
	assert normalize_param_type('void* const* from_nodes') == 'void* const*'
	assert normalize_param_type('const es_graph_node_t* from_nodes') == 'const es_graph_node_t*'
	assert normalize_param_type('es_stream_t stream') == 'es_stream_t'
	assert normalize_param_type('unsigned long long seed') == 'unsigned long long'
	assert normalize_param_type('unsigned long long') == 'unsigned long long'
	assert normalize_param_type('int32_t factor_t') == 'int32_t'
	assert normalize_param_type('const uint8_t*') == 'const uint8_t*'
	assert normalize_param_type('void') == ''
	assert normalize_param_type('int vals[8]') == 'int[8]'

	assert normalize_rel_path('./kernels//cuda/./stubs/') == 'kernels/cuda/stubs'

	assert (return_expr_for_type('void') or { panic(err.msg()) }) == ''
	assert (return_expr_for_type('es_status_t') or { panic(err.msg()) }) == 'ES_ERR_UNSUPPORTED'
	assert (return_expr_for_type('const void*') or { panic(err.msg()) }) == 'NULL'
	mut bad_ret_rejected := false
	_ = return_expr_for_type('es_unknown_struct_t') or {
		bad_ret_rejected = true
		''
	}
	assert bad_ret_rejected

	for bad_flag in ['--headers-dir=', '--out-dir=', '--stubs-dir=', '--manifest='] {
		mut flag_rejected := false
		_ = parse_cli(['gen_stubs', bad_flag]) or {
			flag_rejected = true
			CliConfig{}
		}
		assert flag_rejected
	}
}

fn test_emit_reproducible_manifest_and_atomic_output() {
	tmp := make_temp_dir('emit')
	defer {
		os.rmdir_all(tmp) or { eprintln('cleanup warning: ${err.msg()}') }
	}
	hdr_dir := os.join_path(tmp, 'hdr')
	out_dir := os.join_path(tmp, 'out')
	manifest_a := os.join_path(tmp, 'm_a.manifest')
	manifest_b := os.join_path(tmp, 'm_b.manifest')

	write_fixture(os.join_path(hdr_dir, 'types.h'), '#ifndef T_H\n#define T_H\ntypedef struct es_stream_st* es_stream_t;\ntypedef int es_status_t;\n#endif\n')
	write_fixture(os.join_path(hdr_dir, 'ops.h'), '#ifndef OPS_H\n#define OPS_H\n#include "types.h"\nes_status_t es_demo_op(const float* src, float* dst, int32_t n, es_stream_t stream);\nvoid es_demo_noop(void);\n#endif\n')

	run_emit(CliConfig{
		mode:          .emit
		headers_dir:   hdr_dir
		out_dir:       out_dir
		stubs_dir:     out_dir
		manifest_path: manifest_a
	}) or { panic('first run_emit failed: ${err.msg()}') }

	run_emit(CliConfig{
		mode:          .emit
		headers_dir:   hdr_dir
		out_dir:       out_dir
		stubs_dir:     out_dir
		manifest_path: manifest_b
	}) or { panic('second run_emit failed: ${err.msg()}') }

	ma := os.read_file(manifest_a) or { panic(err.msg()) }
	mb := os.read_file(manifest_b) or { panic(err.msg()) }
	assert ma == mb
	assert ma.contains(' | Kernel-HAL-Lead | tools/gen_stubs/main.v | ')
	assert !ma.contains('//')

	emitted_entries := os.ls(out_dir) or { panic(err.msg()) }
	assert emitted_entries == ['es_gen_ops.c']
	gen_c := os.read_file(os.join_path(out_dir, 'es_gen_ops.c')) or { panic(err.msg()) }
	assert gen_c.contains('es_status_t es_demo_op(')
	assert gen_c.contains('(void)stream;')
	assert gen_c.contains('return ES_ERR_UNSUPPORTED;')
	assert gen_c.contains('void es_demo_noop(void) {')

	run_check_parity(CliConfig{
		mode:        .check_parity
		headers_dir: hdr_dir
		out_dir:     out_dir
		stubs_dir:   out_dir
	}) or { panic('emitted stubs failed parity check: ${err.msg()}') }
}

fn test_check_parity_positive_and_sabotage_arms() {
	tmp := make_temp_dir('parity')
	defer {
		os.rmdir_all(tmp) or { eprintln('cleanup warning: ${err.msg()}') }
	}
	hdr_dir := os.join_path(tmp, 'hdr')
	write_fixture(os.join_path(hdr_dir, 'types.h'), '#ifndef T_H\n#define T_H\ntypedef struct es_stream_st* es_stream_t;\ntypedef int es_status_t;\n#endif\n')
	write_fixture(os.join_path(hdr_dir, 'ops.h'), '#ifndef OPS_H\n#define OPS_H\n#include "types.h"\nes_status_t es_alpha(const float* x, es_stream_t stream);\n#endif\n')

	// Positive control: identical symbol allowed in separate link groups (host and llm).
	pos_stubs := os.join_path(tmp, 'pos_stubs')
	write_fixture(os.join_path(pos_stubs, 'host', 'a.c'), '#include "es_kernels/ops.h"\nes_status_t es_alpha(const float *x, es_stream_t s) { (void)x; (void)s; return ES_ERR_UNSUPPORTED; }\n')
	write_fixture(os.join_path(pos_stubs, 'llm', 'b.c'), '#include "es_kernels/ops.h"\nes_status_t es_alpha(const float* x, es_stream_t stream) { (void)x; (void)stream; return ES_ERR_UNSUPPORTED; }\n')
	// Directory symlink cycle must be skipped safely.
	os.symlink(pos_stubs, os.join_path(pos_stubs, 'host', 'loop_link')) or {
		panic('symlink setup failed: ${err.msg()}')
	}
	run_check_parity(CliConfig{
		mode:        .check_parity
		headers_dir: hdr_dir
		stubs_dir:   pos_stubs
	}) or { panic('positive parity control failed: ${err.msg()}') }

	// Sabotage 1: mismatched parameter type (void* instead of es_stream_t).
	sab_type := os.join_path(tmp, 'sab_type')
	write_fixture(os.join_path(sab_type, 'host', 'a.c'), '#include "es_kernels/ops.h"\nes_status_t es_alpha(const float* x, void* stream) { (void)x; (void)stream; return ES_ERR_UNSUPPORTED; }\n')
	mut type_err := ''
	run_check_parity(CliConfig{
		mode:        .check_parity
		headers_dir: hdr_dir
		stubs_dir:   sab_type
	}) or { type_err = err.msg() }
	assert type_err.contains('mismatched=1')

	// Sabotage 2: orphan stub definition not declared in headers.
	sab_orphan := os.join_path(tmp, 'sab_orphan')
	write_fixture(os.join_path(sab_orphan, 'host', 'a.c'), '#include "es_kernels/ops.h"\nes_status_t es_alpha(const float* x, es_stream_t stream) { (void)x; (void)stream; return ES_ERR_UNSUPPORTED; }\nes_status_t es_ghost(void) { return ES_ERR_UNSUPPORTED; }\n')
	mut orphan_err := ''
	run_check_parity(CliConfig{
		mode:        .check_parity
		headers_dir: hdr_dir
		stubs_dir:   sab_orphan
	}) or { orphan_err = err.msg() }
	assert orphan_err.contains('orphan=1')

	// Sabotage 3: intra-group duplicate definition within stubs/host/.
	sab_dup := os.join_path(tmp, 'sab_dup')
	write_fixture(os.join_path(sab_dup, 'host', 'a.c'), '#include "es_kernels/ops.h"\nes_status_t es_alpha(const float* x, es_stream_t stream) { (void)x; (void)stream; return ES_ERR_UNSUPPORTED; }\n')
	write_fixture(os.join_path(sab_dup, 'host', 'b.c'), '#include "es_kernels/ops.h"\nes_status_t es_alpha(const float* x, es_stream_t stream) { (void)x; (void)stream; return ES_ERR_UNSUPPORTED; }\n')
	mut dup_err := ''
	run_check_parity(CliConfig{
		mode:        .check_parity
		headers_dir: hdr_dir
		stubs_dir:   sab_dup
	}) or { dup_err = err.msg() }
	assert dup_err.contains('duplicate=1')
}
