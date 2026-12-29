module checks

import model
import time
import v.flat

fn is_hot_perf_package(rel_path string) bool {
	return rel_path.starts_with('src/model/') || rel_path.starts_with('src/scheduler/')
		|| rel_path.starts_with('src/diffusion/') || rel_path.starts_with('src/cuda/')
		|| rel_path.starts_with('src/tokenizer/') || rel_path.starts_with('src/kv/')
}

pub fn is_hot_runtime_fn(fn_name string) bool {
	low := fn_name.to_lower()
	for cold in ['parse_', 'load_', 'save_', 'write_', 'build_', 'format_', 'render_', 'dump_',
		'print_', 'describe_', 'fingerprint', 'partition_', 'header', 'config', 'manifest',
		'html', 'json', 'cli_', 'new_', 'init_', 'default_', 'validate_', 'discover_',
		'detect_', 'inspect_', 'scan_', 'list_', 'export_', 'import_', 'register_',
		'unregister_', 'setup_', 'teardown_', 'close', 'free', 'destroy', 'deinit', 'convert_',
		'weights', 'schema', 'spec'] {
		if low.contains(cold) {
			return false
		}
	}
	tokens := low.split('_')
	for tok in tokens {
		if tok in ['step', 'decode', 'prefill', 'forward', 'denoise', 'sample', 'tokenize',
			'stream', 'infer', 'generate', 'attention', 'gemm', 'gemv', 'matmul', 'conv',
			'conv1d', 'conv2d', 'conv3d', 'draft', 'verify', 'speculate', 'hot'] {
			return true
		}
	}
	return false
}

fn is_known_large_struct(name string) bool {
	return name in ['RuntimeConfig', 'ImageGenReq', 'ImageGenRequest', 'ImageEditReq',
		'ImageEditRequest', 'Scheduler', 'PageTable', 'Qwen4ExpModel', 'GpuMultiArchRuntime',
		'GpuQwenImageRuntime']
}

pub fn is_cold_diag_cond(ast &flat.FlatAst, cond &flat.Node) bool {
	if cond.kind in [.ident, .selector] {
		low := cond.value_text().trim_space().to_lower()
		if low == 'dry_run' || low == 'trace' || low.ends_with('_dry_run')
			|| low.ends_with('_trace') || low.starts_with('trace_') {
			return true
		}
	}
	for cid in ast.children_of(cond) {
		if is_cold_diag_cond(ast, ast.node(cid)) {
			return true
		}
	}
	return false
}

// check_perf_loop_node flags heap allocations inside loops in hot packages during the single walk.
pub fn (mut ctx CheckCtx) check_perf_loop_node(node &flat.Node) {
	if ctx.is_test || ctx.fn_chk.loop_depth <= 0 || ctx.fn_chk.cold_abort_depth > 0 {
		return
	}
	if ctx.rel_path.ends_with('_dst.v') || ctx.current_fn_name.starts_with('ensure_') {
		return
	}
	if !is_hot_perf_package(ctx.rel_path) && !ctx.rel_path.starts_with('src/demo/') {
		return
	}
	if !is_hot_runtime_fn(ctx.current_fn_name) {
		return
	}
	t0 := time.sys_mono_now()
	match node.kind {
		.array_init, .map_init {
			ctx.diagnostics << model.CheckDiagnostic{
				check_id: check_loop_heap_alloc
				severity: 'advisory'
				category: 'perf'
				file:     ctx.rel_path
				line:     ctx.line_of(node.pos)
				fn_id:    ctx.current_fn_id
				message:  'heap container allocation (${node.kind}) inside hot loop'
			}
		}
		.string_interp {
			ctx.diagnostics << model.CheckDiagnostic{
				check_id: check_loop_heap_alloc
				severity: 'advisory'
				category: 'perf'
				file:     ctx.rel_path
				line:     ctx.line_of(node.pos)
				fn_id:    ctx.current_fn_id
				message:  'string interpolation allocation inside hot loop'
			}
		}
		.call {
			cname := extract_callee_short_name(ctx.ast, node)
			if cname == 'clone' {
				ctx.diagnostics << model.CheckDiagnostic{
					check_id: check_loop_heap_alloc
					severity: 'advisory'
					category: 'perf'
					file:     ctx.rel_path
					line:     ctx.line_of(node.pos)
					fn_id:    ctx.current_fn_id
					message:  '`.clone()` heap allocation inside hot loop'
				}
			}
		}
		else {}
	}
	ctx.check_timings[check_loop_heap_alloc] += (time.sys_mono_now() - t0) / 1000
}

// run_perf_post_checks runs cross-file large-value-param and high-complexity-untested checks.
pub fn run_perf_post_checks(g model.SolutionGraph, idx &model.GraphIndex, mut reg CheckRegistry, rev_tests_fn fn (&model.GraphIndex, []string) []string) []model.CheckDiagnostic {
	mut out := []model.CheckDiagnostic{}

	// 1. large-value-param: non-ref struct param with >= 16 fields (or known large struct).
	if reg.is_check_enabled(check_large_value_param) {
		t0 := time.sys_mono_now()
		mut struct_fields := map[string]int{}
		for _, n in idx.nodes {
			if n.kind == model.node_kind_field && n.receiver.len > 0 {
				struct_fields[n.receiver] = (struct_fields[n.receiver] or { 0 }) + 1
			}
		}
		for path, fg in g.files {
			if fg.is_test || reg.is_path_excluded(path) {
				continue
			}
			for vp in fg.val_params {
				fn_node := idx.nodes[vp.fn_id] or { continue }
				if !is_hot_runtime_fn(fn_node.name) {
					continue
				}
				fc := struct_fields[vp.struct_name] or { 0 }
				if fc >= 16 || is_known_large_struct(vp.struct_name) {
					out << model.CheckDiagnostic{
						check_id: check_large_value_param
						severity: 'advisory'
						category: 'perf'
						file:     path
						line:     vp.line
						fn_id:    vp.fn_id
						message:  'large struct `${vp.struct_name}` (${fc} fields) passed by value as `${vp.param_name}`'
					}
				}
			}
		}
		reg.add_timing(check_large_value_param, (time.sys_mono_now() - t0) / 1000)
	}

	// 2. high-complexity-untested: non-test functions with cc >= 25 and 0 covering tests.
	if reg.is_check_enabled(check_high_cc_untested) {
		t0 := time.sys_mono_now()
		for id, n in idx.nodes {
			if n.is_test || n.kind !in [model.node_kind_fn, model.node_kind_method] {
				continue
			}
			if n.cc < 25 || n.runtime_verified {
				continue
			}
			tests := if !isnil(rev_tests_fn) {
				rev_tests_fn(idx, [id])
			} else {
				[]string{}
			}
			if tests.len == 0 {
				out << model.CheckDiagnostic{
					check_id: check_high_cc_untested
					severity: 'advisory'
					category: 'perf'
					file:     n.file
					line:     n.line
					fn_id:    id
					message:  'high-complexity (${n.cc} CC) function `${n.name}` has 0 covering tests'
				}
			}
		}
		reg.add_timing(check_high_cc_untested, (time.sys_mono_now() - t0) / 1000)
	}

	return out
}
