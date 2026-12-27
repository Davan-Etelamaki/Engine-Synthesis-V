module main

import time
import v.flat

fn is_startup_spawn_fn(fn_name string) bool {
	return fn_name == 'main' || fn_name.starts_with('run_serve') || fn_name.starts_with('start_')
		|| fn_name.starts_with('boot_') || fn_name.starts_with('launch_')
		|| fn_name.starts_with('new_')
}

fn is_hot_path_spawn_fn(fn_name string) bool {
	for tok in ['step', 'dispatch', 'handle_', 'forward', 'decode', 'prefill', 'read_nvml',
		'sample', 'poll', 'evict', 'record_'] {
		if fn_name.contains(tok) {
			return true
		}
	}
	return false
}

fn is_dto_or_config_struct(name string) bool {
	if is_request_or_config_struct(name) {
		return true
	}
	for suf in ['Resp', 'Response', 'Config', 'Cfg', 'Spec', 'Report', 'Summary', 'Stats',
		'Result', 'Output', 'Input', 'Descriptor', 'Desc', 'Meta', 'Snapshot', 'Diagnostic',
		'Message', 'Choice', 'Delta', 'Chunk', 'Usage', 'Manifest', 'Header', 'Parser', 'Scanner',
		'Lexer', 'Compiler', 'Builder', 'Writer', 'Encoder', 'Decoder'] {
		if name.ends_with(suf) {
			return true
		}
	}
	return false
}

fn is_constructor_or_parser_fn(fn_name string) bool {
	for pre in ['new_', 'init_', 'default_', 'parse_', 'load_', 'decode_', 'build_', 'from_'] {
		if fn_name.starts_with(pre) {
			return true
		}
	}
	return fn_name in ['new', 'init', 'parse', 'load', 'decode']
}

fn is_collection_reclaim_method(mname string) bool {
	return mname in ['delete', 'clear', 'pop', 'drop', 'trim', 'delete_last', 'delete_many',
		'reset', 'shrink', 'free']
}

fn is_cleanup_helper_name(name string) bool {
	low := name.to_lower()
	return low.contains('free') || low.contains('munmap') || low.contains('close')
		|| low.contains('destroy') || low.contains('release') || low.contains('cleanup')
		|| low.contains('deinit') || low.contains('drop')
}

fn is_cache_store_fn(fn_name string) bool {
	if is_constructor_or_parser_fn(fn_name) {
		return false
	}
	if fn_name in ['put', 'store', 'insert', 'enqueue', 'cache'] {
		return true
	}
	for pre in ['put_', 'store_', 'insert_', 'enqueue_', 'cache_'] {
		if fn_name.starts_with(pre) {
			return true
		}
	}
	for mid in ['_put_', '_store_', '_insert_', '_enqueue_', '_cache_'] {
		if fn_name.contains(mid) {
			return true
		}
	}
	for suf in ['_put', '_store', '_insert', '_enqueue'] {
		if fn_name.ends_with(suf) {
			return true
		}
	}
	return false
}

fn is_limit_var_name(name string) bool {
	low := name.to_lower()
	return low.contains('max_') || low.contains('limit') || low.contains('cap')
		|| low.contains('budget') || low.contains('quota') || low == 'max'
}

fn classify_native_alloc_call(callee_full string, short_name string) (string, string) {
	match callee_full {
		'C.malloc', 'C.calloc', 'C.realloc', 'C.posix_memalign' {
			return 'alloc', 'c_heap'
		}
		'C.free' {
			return 'free', 'c_heap'
		}
		'C.mmap' {
			return 'alloc', 'c_mmap'
		}
		'C.munmap' {
			return 'free', 'c_mmap'
		}
		'cuda.malloc_device', 'C.es_cuda_malloc' {
			return 'alloc', 'cuda_device'
		}
		'cuda.free_device', 'C.es_cuda_free' {
			return 'free', 'cuda_device'
		}
		'cuda.malloc_host_pinned', 'cuda.host_alloc_mapped', 'C.es_cuda_malloc_host_pinned' {
			return 'alloc', 'cuda_host_pinned'
		}
		'cuda.free_host_pinned', 'cuda.host_free_mapped', 'cuda.free_host_mapped', 'C.es_cuda_free_host_pinned' {
			return 'free', 'cuda_host_pinned'
		}
		else {}
	}
	match short_name {
		'malloc_device' { return 'alloc', 'cuda_device' }
		'free_device' { return 'free', 'cuda_device' }
		'malloc_host_pinned', 'host_alloc_mapped' { return 'alloc', 'cuda_host_pinned' }
		'free_host_pinned', 'host_free_mapped', 'free_host_mapped' { return 'free', 'cuda_host_pinned' }
		else { return '', '' }
	}
}

fn (mut ctx ExtractCtx) resolve_selector_target(sel &flat.Node) (string, string) {
	if sel.kind != .selector {
		return '', ''
	}
	fname := sel.value_text().trim_space()
	if fname.len == 0 {
		return '', ''
	}
	children := ctx.ast.children_of(sel)
	if children.len == 0 {
		return '', ''
	}
	base := ctx.ast.node(children[0])
	base_type := ctx.resolve_expr_type(base)
	if base_type.len > 0 && base_type[0].is_capital() {
		return base_type, fname
	}
	return '*', fname
}

fn (mut ctx ExtractCtx) record_collection_mut(sname string, fname string, op string, line int) {
	if ctx.is_test || fname.len == 0 {
		return
	}
	ctx.collection_muts << CollectionMutation{
		struct_name: sname
		field_name:  fname
		op:          op
		fn_id:       ctx.current_fn_id
		fn_name:     ctx.current_fn_name
		is_method:   ctx.current_is_method
		file:        ctx.rel_path
		line:        line
	}
}

// check_memory_spawn_node flags `go`/`spawn` inside loops or hot-path/request functions.
fn (mut ctx ExtractCtx) check_memory_spawn_node(node &flat.Node) {
	if ctx.is_test || is_startup_spawn_fn(ctx.current_fn_name) {
		return
	}
	t0 := time.sys_mono_now()
	if ctx.fn_chk.loop_depth > 0 {
		ctx.diagnostics << CheckDiagnostic{
			check_id: check_goroutine_spawn_in_hot_path
			severity: 'error'
			category: 'memory'
			file:     ctx.rel_path
			line:     ctx.line_of(node.pos)
			fn_id:    ctx.current_fn_id
			message:  'unbounded `go`/`spawn` inside loop in `${ctx.current_fn_name}` (loop_depth=${ctx.fn_chk.loop_depth})'
		}
	} else if is_hot_path_spawn_fn(ctx.current_fn_name) {
		ctx.diagnostics << CheckDiagnostic{
			check_id: check_goroutine_spawn_in_hot_path
			severity: 'error'
			category: 'memory'
			file:     ctx.rel_path
			line:     ctx.line_of(node.pos)
			fn_id:    ctx.current_fn_id
			message:  'unbounded `go`/`spawn` inside hot-path/request function `${ctx.current_fn_name}`'
		}
	}
	ctx.check_timings[check_goroutine_spawn_in_hot_path] += (time.sys_mono_now() - t0) / 1000
}

// record_memory_call_node tracks collection reclaim calls and native alloc/free calls.
fn (mut ctx ExtractCtx) record_memory_call_node(node &flat.Node) {
	if ctx.is_test {
		return
	}
	children := ctx.ast.children_of(node)
	if children.len == 0 {
		return
	}
	callee := ctx.ast.node(children[0])
	line := ctx.line_of(node.pos)
	mut full_name := ''
	mut short_name := ''
	if callee.kind == .ident {
		short_name = callee.value_text().trim_space()
		full_name = short_name
	} else if callee.kind == .selector {
		short_name = callee.value_text().trim_space()
		sel_children := ctx.ast.children_of(callee)
		if sel_children.len > 0 {
			base := ctx.ast.node(sel_children[0])
			if base.kind == .ident {
				full_name = '${base.value_text().trim_space()}.${short_name}'
			} else if base.kind == .selector && is_collection_reclaim_method(short_name) {
				// Pattern: s.field.delete(k) / s.field.clear() / s.field.pop() / s.field.drop(n)
				sname, fname := ctx.resolve_selector_target(base)
				if fname.len > 0 {
					ctx.record_collection_mut(sname, fname, 'reclaim', line)
				}
			}
		}
	}
	kind, fam := classify_native_alloc_call(full_name, short_name)
	if kind.len > 0 {
		ctx.native_allocs << NativeAllocEvent{
			fn_id:       ctx.current_fn_id
			fn_name:     ctx.current_fn_name
			module_name: ctx.module_name
			receiver:    ctx.current_receiver
			kind:        kind
			family:      fam
			call_name:   if full_name.len > 0 { full_name } else { short_name }
			in_defer:    ctx.fn_chk.defer_depth > 0
			in_or_block: ctx.fn_chk.or_block_depth > 0
			propagates:  ctx.fn_chk.propagate_depth > 0
			file:        ctx.rel_path
			line:        line
		}
	} else if (ctx.fn_chk.defer_depth > 0 || ctx.fn_chk.or_block_depth > 0)
		&& is_cleanup_helper_name(short_name) {
		ctx.native_allocs << NativeAllocEvent{
			fn_id:       ctx.current_fn_id
			fn_name:     ctx.current_fn_name
			module_name: ctx.module_name
			receiver:    ctx.current_receiver
			kind:        'cleanup_call'
			family:      'any'
			call_name:   if full_name.len > 0 { full_name } else { short_name }
			in_defer:    ctx.fn_chk.defer_depth > 0
			in_or_block: ctx.fn_chk.or_block_depth > 0
			propagates:  false
			file:        ctx.rel_path
			line:        line
		}
	}
}

// record_memory_infix_node tracks `s.field << val` appends and unconditional cache appends.
fn (mut ctx ExtractCtx) record_memory_infix_node(node &flat.Node) {
	if ctx.is_test || node.op != .left_shift {
		return
	}
	children := ctx.ast.children_of(node)
	if children.len < 2 {
		return
	}
	line := ctx.line_of(node.pos)
	lhs := ctx.ast.node(children[0])
	if lhs.kind == .selector {
		sname, fname := ctx.resolve_selector_target(lhs)
		if fname.len > 0 {
			ctx.record_collection_mut(sname, fname, 'append', line)
		}
	} else if lhs.kind == .index {
		idx_children := ctx.ast.children_of(lhs)
		if idx_children.len > 0 {
			inner := ctx.ast.node(idx_children[0])
			if inner.kind == .selector {
				sname, fname := ctx.resolve_selector_target(inner)
				if fname.len > 0 {
					ctx.record_collection_mut(sname, fname, 'map_put', line)
				}
			}
		}
	}
	if ctx.fn_chk.in_cache_fn && ctx.fn_chk.pos_limit_depth == 0
		&& ctx.fn_chk.uncond_insert_line == 0 {
		ctx.fn_chk.uncond_insert_line = line
	}
}

// record_memory_index_assign_node tracks `s.field[k] = val` map puts and unconditional cache puts.
fn (mut ctx ExtractCtx) record_memory_index_assign_node(node &flat.Node) {
	if ctx.is_test {
		return
	}
	children := ctx.ast.children_of(node)
	if children.len < 2 {
		return
	}
	line := ctx.line_of(node.pos)
	lhs := ctx.ast.node(children[0])
	if lhs.kind == .index {
		idx_children := ctx.ast.children_of(lhs)
		if idx_children.len > 0 {
			base := ctx.ast.node(idx_children[0])
			if base.kind == .selector {
				sname, fname := ctx.resolve_selector_target(base)
				if fname.len > 0 {
					ctx.record_collection_mut(sname, fname, 'map_put', line)
				}
			}
		}
	}
	if ctx.fn_chk.in_cache_fn && ctx.fn_chk.pos_limit_depth == 0
		&& ctx.fn_chk.uncond_insert_line == 0 {
		ctx.fn_chk.uncond_insert_line = line
	}
}

// record_memory_selector_assign_node tracks slice trims / collection reassignments as reclaims.
fn (mut ctx ExtractCtx) record_memory_selector_assign_node(lhs &flat.Node, rhs &flat.Node, op flat.Op, line int) {
	if ctx.is_test || op != .assign || lhs.kind != .selector {
		return
	}
	is_explicit_reclaim := rhs.kind in [.index, .array_init, .array_literal, .map_init]
	if !is_explicit_reclaim && is_constructor_or_parser_fn(ctx.current_fn_name) {
		return
	}
	// Outside constructors, assigning a replacement slice/map (e.g. compaction `s.items = kept`
	// or `s.items = s.items[1..]` or `s.items = []`) reclaims the prior collection.
	if is_explicit_reclaim || !is_constructor_or_parser_fn(ctx.current_fn_name) {
		sname, fname := ctx.resolve_selector_target(lhs)
		if fname.len > 0 {
			ctx.record_collection_mut(sname, fname, 'reclaim', line)
		}
	}
}

fn extract_limit_cmp_name(ast &flat.FlatAst, node &flat.Node) string {
	match node.kind {
		.ident, .selector {
			v := node.value_text().trim_space()
			if is_limit_var_name(v) {
				return v
			}
		}
		.paren {
			ch := ast.children_of(node)
			if ch.len > 0 {
				return extract_limit_cmp_name(ast, ast.node(ch[0]))
			}
		}
		else {}
	}
	return ''
}

fn is_zero_int_literal(node &flat.Node) bool {
	return node.kind == .int_literal && node.value_text().trim_space() == '0'
}

fn is_one_int_literal(node &flat.Node) bool {
	return node.kind == .int_literal && node.value_text().trim_space() == '1'
}

// inspect_limit_condition detects `limit > 0` (positive) or `limit <= 0` / `limit == 0` (non-positive).
// Returns (kind: 'pos' | 'nonpos' | '', var_name).
fn inspect_limit_condition(ast &flat.FlatAst, cond &flat.Node) (string, string) {
	if cond.kind == .paren {
		ch := ast.children_of(cond)
		if ch.len > 0 {
			return inspect_limit_condition(ast, ast.node(ch[0]))
		}
		return '', ''
	}
	if cond.kind != .infix {
		return '', ''
	}
	ch := ast.children_of(cond)
	if ch.len < 2 {
		return '', ''
	}
	lhs := ast.node(ch[0])
	rhs := ast.node(ch[1])
	if cond.op in [.logical_and, .logical_or] {
		k1, n1 := inspect_limit_condition(ast, lhs)
		if k1.len > 0 {
			return k1, n1
		}
		return inspect_limit_condition(ast, rhs)
	}
	lname := extract_limit_cmp_name(ast, lhs)
	if lname.len > 0 {
		if (cond.op in [.gt, .ne] && is_zero_int_literal(rhs))
			|| (cond.op == .ge && is_one_int_literal(rhs)) {
			return 'pos', lname
		}
		if (cond.op in [.le, .eq] && is_zero_int_literal(rhs))
			|| (cond.op == .lt && is_one_int_literal(rhs)) {
			return 'nonpos', lname
		}
	}
	rname := extract_limit_cmp_name(ast, rhs)
	if rname.len > 0 {
		if (cond.op in [.lt, .ne] && is_zero_int_literal(lhs))
			|| (cond.op == .le && is_one_int_literal(lhs)) {
			return 'pos', rname
		}
		if (cond.op in [.ge, .eq] && is_zero_int_literal(lhs))
			|| (cond.op == .gt && is_one_int_literal(lhs)) {
			return 'nonpos', rname
		}
	}
	return '', ''
}

fn block_has_return(ast &flat.FlatAst, node &flat.Node) bool {
	if node.kind == .return_stmt {
		return true
	}
	if node.kind == .block {
		for cid in ast.children_of(node) {
			if ast.node(cid).kind == .return_stmt {
				return true
			}
		}
	}
	return false
}

// finalize_fn_cache_zero_limit_check emits unbounded-cache-zero-limit when a cache/store
// function guards eviction behind `limit > 0` but still inserts unconditionally when limit == 0.
fn (mut ctx ExtractCtx) finalize_fn_cache_zero_limit_check() {
	if ctx.is_test || !ctx.fn_chk.in_cache_fn {
		return
	}
	t0 := time.sys_mono_now()
	if !ctx.fn_chk.has_zero_limit_early_return && ctx.fn_chk.pos_limit_guard_line > 0
		&& ctx.fn_chk.uncond_insert_line > 0 {
		ctx.diagnostics << CheckDiagnostic{
			check_id: check_unbounded_cache_zero_limit
			severity: 'error'
			category: 'memory'
			file:     ctx.rel_path
			line:     ctx.fn_chk.uncond_insert_line
			fn_id:    ctx.current_fn_id
			message:  'cache/store `${ctx.current_fn_name}` guards eviction with `${ctx.fn_chk.pos_limit_guard_name} > 0` (line ${ctx.fn_chk.pos_limit_guard_line}) but inserts unconditionally when limit == 0'
		}
	}
	ctx.check_timings[check_unbounded_cache_zero_limit] += (time.sys_mono_now() - t0) / 1000
}

// run_memory_post_checks executes cross-function unbounded-struct-collection and
// unpaired-native-alloc graph checks.
pub fn run_memory_post_checks(g SolutionGraph, idx &GraphIndex, mut reg CheckRegistry, lf &LineFilter) []CheckDiagnostic {
	mut out := []CheckDiagnostic{}

	// 1. unbounded-struct-collection: map[...]/[]T struct field mutated in methods with 0 reclaims.
	if reg.is_check_enabled(check_unbounded_struct_collection) {
		t0 := time.sys_mono_now()
		mut reclaimed_exact := map[string]bool{}
		mut reclaimed_mod_any := map[string]bool{}
		mut growing_by_exact := map[string][]CollectionMutation{}

		for _, fg in g.files {
			if fg.is_test {
				continue
			}
			for m in fg.collection_muts {
				if m.op == 'reclaim' {
					if m.struct_name != '*' && m.struct_name.len > 0 {
						reclaimed_exact['${m.struct_name}.${m.field_name}'] = true
					}
					reclaimed_mod_any['${fg.module_name}.${m.field_name}'] = true
				} else if m.is_method && m.struct_name != '*' && m.struct_name.len > 0 {
					growing_by_exact['${m.struct_name}.${m.field_name}'] << m
				}
			}
		}

		for id, node in idx.nodes {
			if node.kind != node_kind_field || node.is_test || node.receiver.len == 0 {
				continue
			}
			is_map := node.type_name.starts_with('map[')
			is_arr := node.type_name.starts_with('[]')
			if !is_map && !is_arr {
				continue
			}
			if is_dto_or_config_struct(node.receiver) {
				continue
			}
			key := '${node.receiver}.${node.name}'
			if key in reclaimed_exact || '${node.module_name}.${node.name}' in reclaimed_mod_any {
				continue
			}
			muts := growing_by_exact[key] or { continue }
			mut active_muts := []CollectionMutation{}
			for m in muts {
				if is_map && m.op in ['map_put', 'append'] {
					active_muts << m
				} else if is_arr && m.op == 'append' {
					active_muts << m
				}
			}
			if active_muts.len == 0 {
				continue
			}
			first_m := active_muts[0]
			msg := 'unbounded collection field `${key}` (${node.type_name}) grows in `${first_m.fn_name}` (${first_m.file}:${first_m.line}) with 0 reclaim operations across graph'
			if !lf.active {
				out << CheckDiagnostic{
					check_id: check_unbounded_struct_collection
					severity: 'error'
					category: 'memory'
					file:     node.file
					line:     node.line
					fn_id:    id
					message:  msg
				}
			} else if lf.matches(node.file, node.line) {
				out << CheckDiagnostic{
					check_id: check_unbounded_struct_collection
					severity: 'error'
					category: 'memory'
					file:     node.file
					line:     node.line
					fn_id:    id
					message:  msg
				}
			} else {
				for m in active_muts {
					if lf.matches(m.file, m.line) {
						out << CheckDiagnostic{
							check_id: check_unbounded_struct_collection
							severity: 'error'
							category: 'memory'
							file:     m.file
							line:     m.line
							fn_id:    m.fn_id
							message:  msg
						}
						break
					}
				}
			}
		}
		reg.add_timing(check_unbounded_struct_collection, (time.sys_mono_now() - t0) / 1000)
	}

	// 2. unpaired-native-alloc:
	//    (a) multi-alloc partial-failure leaks (`>= 2` allocs with `!` propagation and 0 defer/or cleanup)
	//    (b) module-level unpaired native malloc/mmap/malloc_host_pinned with 0 matching free in module
	if reg.is_check_enabled(check_unpaired_native_alloc) {
		t0 := time.sys_mono_now()
		mut by_fn := map[string][]NativeAllocEvent{}
		mut mod_has_free := map[string]bool{}
		mut all_allocs := []NativeAllocEvent{}

		for _, fg in g.files {
			if fg.is_test {
				continue
			}
			for ev in fg.native_allocs {
				by_fn[ev.fn_id] << ev
				if ev.kind == 'free' {
					mod_has_free['${ev.module_name}|${ev.family}'] = true
				} else if ev.kind == 'alloc' {
					all_allocs << ev
				}
			}
		}

		// (a) Multi-alloc partial-failure leaks.
		for fn_id, evs in by_fn {
			mut allocs := []NativeAllocEvent{}
			mut has_error_cleanup := false
			for ev in evs {
				if ev.kind == 'alloc' {
					allocs << ev
				} else if ev.in_defer || ev.in_or_block {
					has_error_cleanup = true
				}
			}
			if allocs.len < 2 || has_error_cleanup {
				continue
			}
			mut prop_after_first := -1
			for ai := 1; ai < allocs.len; ai++ {
				if allocs[ai].propagates {
					prop_after_first = ai
					break
				}
			}
			if prop_after_first >= 0 {
				ev := allocs[prop_after_first]
				out << CheckDiagnostic{
					check_id: check_unpaired_native_alloc
					severity: 'error'
					category: 'memory'
					file:     ev.file
					line:     ev.line
					fn_id:    fn_id
					message:  'multi-alloc partial-failure leak: `${ev.fn_name}` has ${allocs.len} native allocs and propagates `!` at `${ev.call_name}` without `defer` or `or` cleanup'
				}
			}
		}

		// (b) Unpaired module allocs (malloc/mmap/malloc_host_pinned with 0 matching free in module).
		mut reported_unpaired := map[string]bool{}
		for ev in all_allocs {
			if ev.family !in ['c_heap', 'c_mmap', 'cuda_host_pinned'] {
				continue
			}
			mkey := '${ev.module_name}|${ev.family}'
			if mkey in mod_has_free {
				continue
			}
			rkey := '${ev.file}:${ev.line}:${ev.call_name}'
			if rkey in reported_unpaired {
				continue
			}
			reported_unpaired[rkey] = true
			out << CheckDiagnostic{
				check_id: check_unpaired_native_alloc
				severity: 'error'
				category: 'memory'
				file:     ev.file
				line:     ev.line
				fn_id:    ev.fn_id
				message:  'unpaired native alloc `${ev.call_name}` (${ev.family}) in module `${ev.module_name}` with 0 matching free calls in module'
			}
		}
		reg.add_timing(check_unpaired_native_alloc, (time.sys_mono_now() - t0) / 1000)
	}

	return out
}
