module checks

import model
import time
import v.flat
import v.token

// CheckCtx holds per-file AST check state owned by ExtractCtx in module main.
pub struct CheckCtx {
pub:
	ast      &flat.FlatAst
	rel_path string
	is_test  bool
pub mut:
	module_name       string
	current_fn_id     string
	current_fn_name   string
	current_is_method bool
	current_receiver  string
	current_end_line  int
	local_types       map[string]string
	const_types       map[string]string
	local_vars        map[string]bool
	imports           map[string]string
	import_mod_names  map[string]string
	fn_chk            FnCheckState
	diagnostics       []model.CheckDiagnostic
	collection_muts   []model.CollectionMutation
	native_allocs     []model.NativeAllocEvent
	swallowed_ors     []model.SwallowedOrSite
	spawn_sites       []model.SpawnSite
	check_timings     map[string]i64
}

pub fn (mut ctx CheckCtx) line_of(pos token.Pos) int {
	file := ctx.ast.source_files[pos.id] or { return 0 }
	ln := file.position(pos).line
	if ln > ctx.current_end_line {
		ctx.current_end_line = ln
	}
	return ln
}

pub fn (mut ctx CheckCtx) resolve_expr_type(node &flat.Node) string {
	match node.kind {
		.ident {
			v := node.value_text()
			if t := ctx.local_types[v] {
				return t
			}
			if t := ctx.const_types[v] {
				return t
			}
			if v.len > 0 && v !in ctx.local_vars && v !in ctx.imports && v != 'C'
				&& !v[0].is_capital() {
				return '@const:${ctx.module_name}.${v}'
			}
			return ''
		}
		.struct_init, .assoc {
			t := model.strip_type_wrappers(node.value_text())
			if t.len > 0 {
				return t
			}
			return model.strip_type_wrappers(node.typ_text())
		}
		.block {
			children := ctx.ast.children_of(node)
			if children.len > 0 {
				return ctx.resolve_expr_type(ctx.ast.node(children[children.len - 1]))
			}
			return ''
		}
		.expr_stmt {
			children := ctx.ast.children_of(node)
			if children.len > 0 {
				return ctx.resolve_expr_type(ctx.ast.node(children[0]))
			}
			return ''
		}
		.if_expr {
			children := ctx.ast.children_of(node)
			if children.len >= 2 {
				then_t := ctx.resolve_expr_type(ctx.ast.node(children[1]))
				if then_t.len > 0 {
					return then_t
				}
			}
			if children.len >= 3 {
				return ctx.resolve_expr_type(ctx.ast.node(children[2]))
			}
			return ''
		}
		.index {
			children := ctx.ast.children_of(node)
			if children.len > 0 {
				bt := ctx.resolve_expr_type(ctx.ast.node(children[0]))
				if bt.len > 0 {
					return '@elem:${bt}'
				}
			}
			return ''
		}
		.selector {
			fname := node.value_text().trim_space()
			children := ctx.ast.children_of(node)
			if children.len > 0 && fname.len > 0 {
				base := ctx.ast.node(children[0])
				bt := ctx.resolve_expr_type(base)
				if bt.len > 0 {
					return '@field:${bt}|${fname}'
				}
			}
			return ''
		}
		.call {
			children := ctx.ast.children_of(node)
			if children.len == 0 {
				return ''
			}
			callee := ctx.ast.node(children[0])
			if callee.kind == .ident {
				cname := callee.value_text().trim_space()
				if cname.len > 0 {
					return '@ret:${ctx.module_name}.${cname}'
				}
			} else if callee.kind == .selector {
				mname := callee.value_text().trim_space()
				sel_ch := ctx.ast.children_of(callee)
				if sel_ch.len > 0 && mname.len > 0 {
					base := ctx.ast.node(sel_ch[0])
					if base.kind == .ident && base.value_text() in ctx.imports {
						mod_name := ctx.import_mod_names[base.value_text()] or { base.value_text() }
						return '@ret:${mod_name}.${mname}'
					} else if base.kind == .ident && base.value_text().len > 0
						&& base.value_text()[0].is_capital() {
						return '@ret:${base.value_text()}|${mname}'
					} else {
						bt := ctx.resolve_expr_type(base)
						if bt.len > 0 {
							return '@ret:${bt}|${mname}'
						}
					}
				}
			}
			return ''
		}
		.prefix, .paren {
			children := ctx.ast.children_of(node)
			if children.len > 0 {
				return ctx.resolve_expr_type(ctx.ast.node(children[0]))
			}
			return ''
		}
		.or_expr {
			children := ctx.ast.children_of(node)
			if children.len > 0 {
				return ctx.resolve_expr_type(ctx.ast.node(children[0]))
			}
			return ''
		}
		.cast_expr {
			t := model.strip_type_wrappers(node.typ_text())
			if t.len > 0 {
				return t
			}
			return model.strip_type_wrappers(node.value_text())
		}
		else {
			return ''
		}
	}
}

pub fn (mut ctx CheckCtx) resolve_call_symbolic_key(call_node &flat.Node) (string, string) {
	children := ctx.ast.children_of(call_node)
	if children.len == 0 {
		return '', ''
	}
	callee := ctx.ast.node(children[0])
	if callee.kind == .ident {
		cname := callee.value_text().trim_space()
		if cname.len > 0 {
			return 'fn:${ctx.module_name}.${cname}', cname
		}
		return '', ''
	}
	if callee.kind == .selector {
		mname := callee.value_text().trim_space()
		sel_ch := ctx.ast.children_of(callee)
		if sel_ch.len > 0 && mname.len > 0 {
			base := ctx.ast.node(sel_ch[0])
			if base.kind == .ident && base.value_text() == 'C' {
				return 'cuda:C.${mname}', 'C.${mname}'
			} else if base.kind == .ident && base.value_text() in ctx.imports {
				mod_alias := base.value_text()
				mod_name := ctx.import_mod_names[mod_alias] or { mod_alias }
				return 'fn:${mod_name}.${mname}', '${mod_name}.${mname}'
			} else if base.kind == .ident && base.value_text().len > 0
				&& base.value_text()[0].is_capital() {
				tname := base.value_text()
				return 'method:*.${tname}.${mname}', '${tname}.${mname}'
			} else {
				base_type := ctx.resolve_expr_type(base)
				if base_type.starts_with('@') {
					return 'method_sym:${base_type}|${mname}', mname
				} else if base_type.len > 0 && base_type[0].is_capital() {
					return 'method:*.${base_type}.${mname}', '${base_type}.${mname}'
				}
				return 'call:${mname}', mname
			}
		}
	}
	return '', ''
}

// Per-function intraprocedural CFG & def-use state tracked during the single AST walk.
pub struct FnCheckState {
pub mut:
	loop_depth                  int
	defer_depth                 int
	or_block_depth              int
	propagate_depth             int
	cap_guard_depth             int
	cold_abort_depth            int
	in_cache_fn                 bool
	pos_limit_depth             int
	pos_limit_guard_line        int
	pos_limit_guard_name        string
	has_zero_limit_early_return bool
	uncond_insert_line          int
	fn_has_threads_wait         bool
	fn_has_worker_clamp         bool
	sem_acq_in_loop_depth       int
	early_exit_capped_fields    map[string]bool
	post_bounded_fields         map[string]bool
	local_struct_vars           map[string]string
	cleared_local_structs       map[string]bool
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
				|| v == 'host_ptr' || v == 'cuda_ptr' || v == 'ptr' || v == 'voidptr'
				|| v == 'usize'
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

pub fn extract_callee_short_name(ast &flat.FlatAst, call_node &flat.Node) string {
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
		if only.kind == .continue_stmt {
			return true, 'silent `or { continue }`'
		}
		if only.kind == .break_stmt {
			return true, 'silent `or { break }`'
		}
		if only.kind == .return_stmt {
			if only.children_count == 0 {
				return true, 'silent `or { return }`'
			}
			if only.children_count == 1 {
				rval := ast.node(ast.children_of(only)[0])
				if rval.kind in [.int_literal, .float_literal, .bool_literal, .string_literal]
					&& rval.value_text() in ['0', '0.0', 'false', '', "''", '""'] {
					return true, 'silent `or { return ${rval.value_text()} }`'
				}
				if rval.kind == .none_expr {
					return true, 'silent `or { return none }`'
				}
			}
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
pub fn (mut ctx CheckCtx) check_block_unreachable(stmt_ids []flat.NodeId) {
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
			ctx.diagnostics << model.CheckDiagnostic{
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
pub fn (mut ctx CheckCtx) run_node_checks(node &flat.Node) {
	if ctx.is_test {
		return
	}
	match node.kind {
		.block {
			ctx.check_block_unreachable(ctx.ast.children_of(node))
		}
		.or_expr {
			// Deferred to post-resolution run_swallowed_or_checks so callee !T vs ?T is known.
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
						ckey, craw := ctx.resolve_call_symbolic_key(inner)
						ctx.swallowed_ors << model.SwallowedOrSite{
							fn_id:       ctx.current_fn_id
							callee_raw:  if craw.len > 0 { craw } else { cname }
							callee_key:  ckey
							callee_name: cname
							reason:      reason
							file:        ctx.rel_path
							line:        ctx.line_of(node.pos)
						}
					}
				}
			}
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
						ctx.diagnostics << model.CheckDiagnostic{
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
					ctx.diagnostics << model.CheckDiagnostic{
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
						ctx.diagnostics << model.CheckDiagnostic{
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

pub fn (mut ctx CheckCtx) finalize_fn_def_use_checks() {
	if ctx.is_test {
		return
	}
	t0 := time.sys_mono_now()
	for pname, pline in ctx.fn_chk.params {
		if pname.starts_with('_') || pname in ctx.fn_chk.reads {
			continue
		}
		ctx.diagnostics << model.CheckDiagnostic{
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
		ctx.diagnostics << model.CheckDiagnostic{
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

fn is_known_stdlib_option_lookup(name string) bool {
	return name in ['index', 'index_after', 'last_index', 'index_any', 'index_u8',
		'last_index_u8', 'find_between', 'index_kmp', 'index_byte', 'last_index_byte',
		'index_last', 'index_after_last', 'index_last_u8', 'getenv_opt', 'find_last', 'first',
		'last']
}

// run_swallowed_or_checks evaluates recorded swallowing `or` sites post-resolution
// so `?T` Option unwraps are distinguished from `!T` Result error swallows.
pub fn run_swallowed_or_checks(g model.SolutionGraph, idx &model.GraphIndex, mut reg CheckRegistry) []model.CheckDiagnostic {
	if !reg.is_check_enabled(check_swallowed_error_or) {
		return []model.CheckDiagnostic{}
	}
	t0 := time.sys_mono_now()
	mut out := []model.CheckDiagnostic{}
	for _, fg in g.files {
		if fg.is_test {
			continue
		}
		for site in fg.swallowed_ors {
			if is_cleanup_call_name(site.callee_name) {
				continue
			}
			mut is_option_only := false
			mut is_result := false
			if site.callee_key.len > 0 {
				targets := idx.resolve_edge_targets(model.GraphEdge{
					from: site.fn_id
					to:   site.callee_key
					kind: model.edge_kind_calls
				})
				mut found_nodes := 0
				mut option_nodes := 0
				for t in targets {
					if n := idx.nodes[t] {
						if n.kind in [model.node_kind_fn, model.node_kind_method] {
							found_nodes++
							if n.returns_result {
								is_result = true
							} else if n.returns_option {
								option_nodes++
							}
						}
					}
				}
				if found_nodes > 0 && !is_result && option_nodes == found_nodes {
					is_option_only = true
				}
			}
			if is_option_only {
				continue
			}
			// Unknown external/stdlib callees fail closed as !T Result unless known Option lookup.
			if !is_result && is_known_stdlib_option_lookup(site.callee_name) {
				continue
			}
			out << model.CheckDiagnostic{
				check_id: check_swallowed_error_or
				severity: 'error'
				category: 'cfg'
				file:     site.file
				line:     site.line
				fn_id:    site.fn_id
				message:  '${site.reason} swallows error from `${site.callee_raw}(...)`'
			}
		}
	}
	reg.add_timing(check_swallowed_error_or, (time.sys_mono_now() - t0) / 1000)
	return out
}
