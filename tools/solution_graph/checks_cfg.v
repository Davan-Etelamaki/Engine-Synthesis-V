module main

import time
import v.flat

// Per-function intraprocedural CFG & def-use state tracked during the single AST walk.
struct FnCheckState {
mut:
	loop_depth                  int
	defer_depth                 int
	or_block_depth              int
	propagate_depth             int
	in_cache_fn                 bool
	pos_limit_depth             int
	pos_limit_guard_line        int
	pos_limit_guard_name        string
	has_zero_limit_early_return bool
	uncond_insert_line          int
	params                      map[string]int
	param_types                 map[string]string
	local_defs                  map[string]int
	reads                       map[string]bool
}

fn is_cleanup_call_name(name string) bool {
	return name in ['rmdir_all', 'rm', 'remove', 'close', 'free', 'unlink', 'mkdir_all',
		'flush', 'destroy', 'mkdir']
}

fn is_critical_result_callee(name string) bool {
	return name.starts_with('es_') || name.starts_with('write_') || name.starts_with('save_')
		|| name.starts_with('load_') || name.starts_with('alloc') || name.starts_with('launch')
		|| name.starts_with('cuda_')
}

fn is_pointer_like_expr(ast &flat.FlatAst, node &flat.Node) bool {
	match node.kind {
		.ident {
			v := node.value_text()
			return v.starts_with('d_') || v.ends_with('_ptr') || v.starts_with('dev_')
				|| v == 'ptr' || v == 'voidptr' || v == 'usize'
		}
		.selector {
			v := node.value_text()
			return v.starts_with('d_') || v.ends_with('_ptr') || v.starts_with('dev_')
				|| v == 'data'
		}
		.paren, .prefix {
			children := ast.children_of(node)
			if children.len > 0 {
				return is_pointer_like_expr(ast, ast.node(children[0]))
			}
			return false
		}
		else {
			return false
		}
	}
}

fn extract_callee_short_name(ast &flat.FlatAst, call_node &flat.Node) string {
	children := ast.children_of(call_node)
	if children.len == 0 {
		return ''
	}
	callee := ast.node(children[0])
	if callee.kind == .ident || callee.kind == .selector {
		return callee.value_text().trim_space()
	}
	return ''
}

fn is_terminator_stmt(ast &flat.FlatAst, node &flat.Node) bool {
	if node.kind in [.return_stmt, .break_stmt, .continue_stmt] {
		return true
	}
	if node.kind == .expr_stmt {
		children := ast.children_of(node)
		if children.len > 0 {
			c := ast.node(children[0])
			if c.kind == .call && extract_callee_short_name(ast, c) == 'panic' {
				return true
			}
		}
	}
	return false
}

fn is_swallowing_or_body(ast &flat.FlatAst, body &flat.Node) (bool, string) {
	if body.kind != .block {
		return false, ''
	}
	if body.children_count == 0 {
		return true, 'empty `or {}`'
	}
	if body.children_count == 1 {
		only := ast.node(ast.children_of(body)[0])
		if only.kind == .return_stmt && only.children_count == 0 {
			return true, 'silent `or { return }`'
		}
		if only.kind == .expr_stmt && only.children_count == 1 {
			val := ast.node(ast.children_of(only)[0])
			if val.kind in [.int_literal, .float_literal, .bool_literal, .string_literal] {
				if val.value_text() in ['0', 'false', '', "''", '""'] {
					return true, 'silent `or { ${val.value_text()} }`'
				}
			}
		}
		if only.kind in [.int_literal, .string_literal, .bool_literal]
			&& only.value_text() in ['0', 'false', '', "''", '""'] {
			return true, 'silent `or { ${only.value_text()} }`'
		}
	}
	return false, ''
}

// check_block_unreachable flags statements after an unconditional return/break/continue/panic.
fn (mut ctx ExtractCtx) check_block_unreachable(stmt_ids []flat.NodeId) {
	if ctx.is_test || stmt_ids.len < 2 {
		return
	}
	t0 := time.sys_mono_now()
	mut terminated := false
	for cid in stmt_ids {
		st := ctx.ast.node(cid)
		if st.kind == .param || st.kind == .label_stmt {
			terminated = false
			continue
		}
		if terminated {
			ctx.diagnostics << CheckDiagnostic{
				check_id: check_unreachable_code
				severity: 'error'
				category: 'cfg'
				file:     ctx.rel_path
				line:     ctx.line_of(st.pos)
				fn_id:    ctx.current_fn_id
				message:  'unreachable statement (${st.kind}) after unconditional terminator'
			}
			break
		}
		if is_terminator_stmt(ctx.ast, st) {
			terminated = true
		}
	}
	ctx.check_timings[check_unreachable_code] += (time.sys_mono_now() - t0) / 1000
}

// run_node_checks dispatches single-walk intraprocedural CFG and perf-tier AST checks.
fn (mut ctx ExtractCtx) run_node_checks(node &flat.Node) {
	if ctx.is_test {
		return
	}
	match node.kind {
		.block {
			ctx.check_block_unreachable(ctx.ast.children_of(node))
		}
		.or_expr {
			t0 := time.sys_mono_now()
			children := ctx.ast.children_of(node)
			if children.len >= 1 {
				inner := ctx.ast.node(children[0])
				mut swallowed := false
				mut reason := ''
				if children.len == 1 {
					swallowed = true
					reason = 'empty `or {}`'
				} else {
					swallowed, reason = is_swallowing_or_body(ctx.ast, ctx.ast.node(children[1]))
				}
				if swallowed && inner.kind == .call {
					cname := extract_callee_short_name(ctx.ast, inner)
					if cname.len > 0 && !is_cleanup_call_name(cname) {
						ctx.diagnostics << CheckDiagnostic{
							check_id: check_swallowed_error_or
							severity: 'error'
							category: 'cfg'
							file:     ctx.rel_path
							line:     ctx.line_of(node.pos)
							fn_id:    ctx.current_fn_id
							message:  '${reason} swallows error from `${cname}(...)`'
						}
					}
				}
			}
			ctx.check_timings[check_swallowed_error_or] += (time.sys_mono_now() - t0) / 1000
		}
		.assign {
			t0 := time.sys_mono_now()
			children := ctx.ast.children_of(node)
			if children.len >= 2 {
				lhs := ctx.ast.node(children[0])
				rhs := ctx.ast.node(children[1])
				if lhs.kind == .ident && lhs.value_text() == '_' && rhs.kind == .call {
					cname := extract_callee_short_name(ctx.ast, rhs)
					if is_critical_result_callee(cname) {
						ctx.diagnostics << CheckDiagnostic{
							check_id: check_discarded_result
							severity: 'error'
							category: 'cfg'
							file:     ctx.rel_path
							line:     ctx.line_of(node.pos)
							fn_id:    ctx.current_fn_id
							message:  'discarded return `_ = ${cname}(...)` on critical/FFI call'
						}
					}
				}
			}
			ctx.check_timings[check_discarded_result] += (time.sys_mono_now() - t0) / 1000
		}
		.cast_expr {
			t0 := time.sys_mono_now()
			target_t := if node.value_text().len > 0 {
				node.value_text().trim_space()
			} else {
				node.typ_text().trim_space()
			}
			if target_t in ['int', 'u32', 'i32', 'uint'] {
				children := ctx.ast.children_of(node)
				if children.len > 0 && is_pointer_like_expr(ctx.ast, ctx.ast.node(children[0])) {
					ctx.diagnostics << CheckDiagnostic{
						check_id: check_narrowing_ptr_cast
						severity: 'error'
						category: 'cfg'
						file:     ctx.rel_path
						line:     ctx.line_of(node.pos)
						fn_id:    ctx.current_fn_id
						message:  'narrowing `${target_t}(...)` cast on 64-bit pointer/size expression'
					}
				}
			}
			ctx.check_timings[check_narrowing_ptr_cast] += (time.sys_mono_now() - t0) / 1000
		}
		.call {
			// Narrowing cast written as call `int(d_ptr)` / `u32(d_ptr)`.
			children := ctx.ast.children_of(node)
			if children.len >= 2 {
				callee := ctx.ast.node(children[0])
				if callee.kind == .ident
					&& callee.value_text() in ['int', 'u32', 'i32', 'uint'] {
					t0 := time.sys_mono_now()
					if is_pointer_like_expr(ctx.ast, ctx.ast.node(children[1])) {
						ctx.diagnostics << CheckDiagnostic{
							check_id: check_narrowing_ptr_cast
							severity: 'error'
							category: 'cfg'
							file:     ctx.rel_path
							line:     ctx.line_of(node.pos)
							fn_id:    ctx.current_fn_id
							message:  'narrowing `${callee.value_text()}(...)` cast on 64-bit pointer/size expression'
						}
					}
					ctx.check_timings[check_narrowing_ptr_cast] += (time.sys_mono_now() - t0) / 1000
				}
			}
			// Lock inside read-only HTTP catalog/metadata route handler.
			ctx.check_lock_in_readonly_call(node)
			// Hot-loop perf check on `.clone()`.
			ctx.check_perf_loop_node(node)
		}
		.array_init, .map_init, .string_interp {
			ctx.check_perf_loop_node(node)
		}
		.spawn_expr {
			ctx.check_memory_spawn_node(node)
		}
		else {}
	}
}

fn (mut ctx ExtractCtx) finalize_fn_def_use_checks() {
	if ctx.is_test {
		return
	}
	t0 := time.sys_mono_now()
	for pname, pline in ctx.fn_chk.params {
		if pname.starts_with('_') || pname in ctx.fn_chk.reads {
			continue
		}
		ctx.diagnostics << CheckDiagnostic{
			check_id: check_unused_param
			severity: 'advisory'
			category: 'cfg'
			file:     ctx.rel_path
			line:     pline
			fn_id:    ctx.current_fn_id
			message:  'unused parameter `${pname}` (0 reads in function body)'
		}
	}
	ctx.check_timings[check_unused_param] += (time.sys_mono_now() - t0) / 1000

	t1 := time.sys_mono_now()
	for vname, vline in ctx.fn_chk.local_defs {
		if vname.starts_with('_') || vname in ctx.fn_chk.reads {
			continue
		}
		ctx.diagnostics << CheckDiagnostic{
			check_id: check_dead_store
			severity: 'advisory'
			category: 'cfg'
			file:     ctx.rel_path
			line:     vline
			fn_id:    ctx.current_fn_id
			message:  'dead-store local `${vname}` (assigned, never read)'
		}
	}
	ctx.check_timings[check_dead_store] += (time.sys_mono_now() - t1) / 1000
}
