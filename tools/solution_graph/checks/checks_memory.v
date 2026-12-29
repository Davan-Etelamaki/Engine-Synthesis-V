module checks

import model
import os
import time
import v.flat

fn is_startup_spawn_fn(fn_name string) bool {
	return fn_name == 'main' || fn_name.starts_with('run_serve') || fn_name.starts_with('start_')
		|| fn_name.starts_with('boot_') || fn_name.starts_with('launch_')
		|| fn_name.starts_with('new_') || fn_name == 'preload_shards_parallel'
		|| (fn_name.starts_with('ensure_') && fn_name.ends_with('_started'))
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

fn is_one_shot_init_or_loader_fn(fn_name string) bool {
	if fn_name.starts_with('new_') || fn_name.starts_with('load_') || fn_name.starts_with('analyze_')
		|| fn_name.contains('_open') || fn_name == 'enable_bounded_resident_pool' {
		return true
	}
	return fn_name in ['new', 'load', 'open']
}

fn is_collection_reclaim_method(mname string) bool {
	return mname in ['delete', 'clear', 'pop', 'drop', 'trim', 'delete_last', 'delete_many',
		'reset', 'shrink', 'free']
}

pub fn is_cleanup_helper_name(name string) bool {
	low := name.to_lower()
	return low.contains('free') || low.contains('munmap') || low.contains('close')
		|| low.contains('destroy') || low.contains('release') || low.contains('cleanup')
		|| low.contains('deinit') || low.contains('drop')
}

pub fn is_cache_store_fn(fn_name string) bool {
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

fn is_cold_teardown_name(fn_name string) bool {
	return fn_name in ['reset', 'close', 'free', 'destroy', 'deinit', 'cleanup', 'clear', 'dispose']
}

pub fn (mut ctx CheckCtx) resolve_selector_target(sel &flat.Node) (string, string) {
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
	// Handle nested selector growth/reclaim (e.g. s.inner.items << x): propagate root field context.
	if base.kind == .selector {
		root_type, inner_name := ctx.resolve_selector_target(base)
		if root_type.len > 0 && root_type != '*' {
			return '${root_type}.${inner_name}', fname
		}
		if inner_name.len > 0 {
			return '*.${inner_name}', fname
		}
	}
	return '*', fname
}

pub fn (mut ctx CheckCtx) record_collection_mut(sname string, fname string, op string, line int) {
	if ctx.is_test || fname.len == 0 {
		return
	}
	is_early_capped := '*.${fname}' in ctx.fn_chk.early_exit_capped_fields
		|| '${sname}.${fname}' in ctx.fn_chk.early_exit_capped_fields
	mut is_local_init := false
	if !ctx.current_is_method && sname != '*' && sname.len > 0 {
		for _, lt in ctx.fn_chk.local_struct_vars {
			if lt == sname {
				is_local_init = true
				break
			}
		}
	}
	ctx.collection_muts << model.CollectionMutation{
		struct_name: sname
		field_name:  fname
		op:          op
		bounded:     ctx.fn_chk.cap_guard_depth > 0 || is_early_capped
		local_init:  is_local_init
		fn_id:       ctx.current_fn_id
		fn_name:     ctx.current_fn_name
		is_method:   ctx.current_is_method
		file:        ctx.rel_path
		line:        line
	}
}

fn is_len_expr(node &flat.Node) bool {
	return (node.kind == .selector && node.value_text().trim_space() == 'len')
		|| (node.kind == .ident && node.value_text().trim_space() in ['len', 'count', 'size', 'n'])
}

fn extract_len_owner_field(ast &flat.FlatAst, node &flat.Node) string {
	if node.kind == .selector && node.value_text().trim_space() == 'len' {
		ch := ast.children_of(node)
		if ch.len > 0 {
			owner := ast.node(ch[0])
			if owner.kind == .selector {
				return owner.value_text().trim_space()
			}
			if owner.kind == .ident {
				return owner.value_text().trim_space()
			}
		}
	}
	return ''
}

pub fn is_capacity_bound_guard(ast &flat.FlatAst, cond &flat.Node) bool {
	if cond.kind == .paren {
		ch := ast.children_of(cond)
		if ch.len > 0 {
			return is_capacity_bound_guard(ast, ast.node(ch[0]))
		}
		return false
	}
	if cond.kind != .infix {
		return false
	}
	ch := ast.children_of(cond)
	if ch.len < 2 {
		return false
	}
	lhs := ast.node(ch[0])
	rhs := ast.node(ch[1])
	if cond.op in [.logical_and, .logical_or] {
		return is_capacity_bound_guard(ast, lhs) || is_capacity_bound_guard(ast, rhs)
	}
	// Match `<expr>.len < cap` or `<expr>.len <= cap` or `len < cap` or `cap > <expr>.len`.
	lhs_is_len := is_len_expr(lhs)
	rhs_is_len := is_len_expr(rhs)
	lhs_is_cap := extract_limit_cmp_name(ast, lhs).len > 0
	rhs_is_cap := extract_limit_cmp_name(ast, rhs).len > 0
	if lhs_is_len && rhs_is_cap && cond.op in [.lt, .le] {
		return true
	}
	if rhs_is_len && lhs_is_cap && cond.op in [.gt, .ge] {
		return true
	}
	return false
}

// extract_capacity_early_exit_fields collects field names guarded by `<x>.len >= cap` (or `>`)
// inside compound `&&` / `||` conditions that terminate via return/continue/break.
pub fn extract_capacity_early_exit_fields(ast &flat.FlatAst, cond &flat.Node) []string {
	if cond.kind == .paren {
		ch := ast.children_of(cond)
		if ch.len > 0 {
			return extract_capacity_early_exit_fields(ast, ast.node(ch[0]))
		}
		return []string{}
	}
	if cond.kind != .infix {
		return []string{}
	}
	ch := ast.children_of(cond)
	if ch.len < 2 {
		return []string{}
	}
	lhs := ast.node(ch[0])
	rhs := ast.node(ch[1])
	if cond.op in [.logical_and, .logical_or] {
		mut out := extract_capacity_early_exit_fields(ast, lhs)
		out << extract_capacity_early_exit_fields(ast, rhs)
		return out
	}
	lhs_is_cap := extract_limit_cmp_name(ast, lhs).len > 0
	rhs_is_cap := extract_limit_cmp_name(ast, rhs).len > 0
	if is_len_expr(lhs) && rhs_is_cap && cond.op in [.ge, .gt] {
		f := extract_len_owner_field(ast, lhs)
		if f.len > 0 {
			return [f]
		}
		return ['*']
	}
	if is_len_expr(rhs) && lhs_is_cap && cond.op in [.le, .lt] {
		f := extract_len_owner_field(ast, rhs)
		if f.len > 0 {
			return [f]
		}
		return ['*']
	}
	return []string{}
}

pub fn block_has_terminator(ast &flat.FlatAst, node &flat.Node) bool {
	if is_terminator_stmt(ast, node) {
		return true
	}
	if node.kind == .block {
		for cid in ast.children_of(node) {
			if is_terminator_stmt(ast, ast.node(cid)) {
				return true
			}
		}
	}
	return false
}

// check_memory_spawn_node records `go`/`spawn` sites; loop-bounded fork-join and
// semaphore-gated loops are evaluated in finalize_fn_spawn_checks once the full body is walked.
pub fn (mut ctx CheckCtx) check_memory_spawn_node(node &flat.Node) {
	if ctx.is_test || is_startup_spawn_fn(ctx.current_fn_name) {
		return
	}
	ctx.spawn_sites << model.SpawnSite{
		fn_id:       ctx.current_fn_id
		fn_name:     ctx.current_fn_name
		loop_depth:  ctx.fn_chk.loop_depth
		has_sem_acq: ctx.fn_chk.sem_acq_in_loop_depth > 0
			&& ctx.fn_chk.sem_acq_in_loop_depth <= ctx.fn_chk.loop_depth
		file:        ctx.rel_path
		line:        ctx.line_of(node.pos)
	}
}

pub fn (mut ctx CheckCtx) finalize_fn_spawn_checks(start_idx int) {
	if ctx.is_test {
		return
	}
	t0 := time.sys_mono_now()
	has_bounded_fork_join := ctx.fn_chk.fn_has_threads_wait && ctx.fn_chk.fn_has_worker_clamp
	for i := start_idx; i < ctx.spawn_sites.len; i++ {
		site := ctx.spawn_sites[i]
		if site.loop_depth > 0 {
			if has_bounded_fork_join || site.has_sem_acq {
				continue
			}
			ctx.diagnostics << model.CheckDiagnostic{
				check_id: check_goroutine_spawn_in_hot_path
				severity: 'error'
				category: 'memory'
				file:     site.file
				line:     site.line
				fn_id:    site.fn_id
				message:  'unbounded `go`/`spawn` inside loop in `${site.fn_name}` (loop_depth=${site.loop_depth})'
			}
		} else if is_hot_path_spawn_fn(site.fn_name) {
			ctx.diagnostics << model.CheckDiagnostic{
				check_id: check_goroutine_spawn_in_hot_path
				severity: 'error'
				category: 'memory'
				file:     site.file
				line:     site.line
				fn_id:    site.fn_id
				message:  'unbounded `go`/`spawn` inside hot-path/request function `${site.fn_name}`'
			}
		}
	}
	ctx.check_timings[check_goroutine_spawn_in_hot_path] += (time.sys_mono_now() - t0) / 1000
}

pub fn (mut ctx CheckCtx) finalize_fn_collection_checks(start_idx int) {
	if ctx.is_test {
		return
	}
	for i := start_idx; i < ctx.collection_muts.len; i++ {
		m := ctx.collection_muts[i]
		if m.op == 'reclaim' {
			continue
		}
		key := '${m.struct_name}.${m.field_name}'
		if key in ctx.fn_chk.post_bounded_fields
			|| '*.${m.field_name}' in ctx.fn_chk.post_bounded_fields {
			ctx.collection_muts[i].bounded = true
		}
		if m.struct_name in ctx.fn_chk.cleared_local_structs {
			ctx.collection_muts[i].local_cleared = true
		}
	}
}

// record_memory_call_node tracks collection reclaim calls and native alloc/free calls.
pub fn (mut ctx CheckCtx) record_memory_call_node(node &flat.Node) {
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
		ctx.native_allocs << model.NativeAllocEvent{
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
		ctx.native_allocs << model.NativeAllocEvent{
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
pub fn (mut ctx CheckCtx) record_memory_infix_node(node &flat.Node) {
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
pub fn (mut ctx CheckCtx) record_memory_index_assign_node(node &flat.Node) {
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

fn expr_contains_selector_field(ast &flat.FlatAst, node &flat.Node, fname string) bool {
	if node.kind == .selector && node.value_text().trim_space() == fname {
		return true
	}
	for cid in ast.children_of(node) {
		if expr_contains_selector_field(ast, ast.node(cid), fname) {
			return true
		}
	}
	return false
}

// record_memory_selector_assign_node tracks explicit slice trims, empty resets, and
// post-append bounded helper reassignments (`s.items = coalesce_...(s.items, cap)`) as reclaims.
// Arbitrary `s.field = other_val` replacements are NOT treated as bounded reclaims.
pub fn (mut ctx CheckCtx) record_memory_selector_assign_node(lhs &flat.Node, rhs &flat.Node, op flat.Op, line int) {
	if ctx.is_test || op != .assign || lhs.kind != .selector {
		return
	}
	sname, fname := ctx.resolve_selector_target(lhs)
	if fname.len == 0 {
		return
	}
	mut is_slice_trim := rhs.kind == .index
	if !is_slice_trim && rhs.kind == .call && extract_callee_short_name(ctx.ast, rhs) == 'clone' {
		rch := ctx.ast.children_of(rhs)
		if rch.len > 0 && ctx.ast.node(rch[0]).kind == .selector {
			sch := ctx.ast.children_of(ctx.ast.node(rch[0]))
			if sch.len > 0 && ctx.ast.node(sch[0]).kind == .index {
				is_slice_trim = true
			}
		}
	}
	is_empty_reset := rhs.kind in [.array_init, .array_literal, .map_init]
		&& rhs.children_count == 0
	mut is_bounded_call := false
	if rhs.kind == .call {
		ch := ctx.ast.children_of(rhs)
		if ch.len >= 2 {
			cname := extract_callee_short_name(ctx.ast, rhs).to_lower()
			is_bound_helper := cname.contains('coalesce') || cname.contains('trim')
				|| cname.contains('cap') || cname.contains('clamp') || cname.contains('bound')
				|| cname.contains('prune') || cname.contains('compact') || cname.contains('evict')
				|| cname.contains('limit') || cname.contains('truncate') || cname.contains('shrink')
				|| cname.contains('dedup')
			if is_bound_helper {
				for i := 1; i < ch.len; i++ {
					if expr_contains_selector_field(ctx.ast, ctx.ast.node(ch[i]), fname) {
						is_bounded_call = true
						break
					}
				}
			}
		}
	}
	if is_slice_trim || is_empty_reset || is_bounded_call {
		ctx.record_collection_mut(sname, fname, 'reclaim', line)
		if is_slice_trim || is_bounded_call {
			ctx.fn_chk.post_bounded_fields['${sname}.${fname}'] = true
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
pub fn inspect_limit_condition(ast &flat.FlatAst, cond &flat.Node) (string, string) {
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

fn unwrap_single_expr(ast &flat.FlatAst, node &flat.Node) &flat.Node {
	if node.kind in [.block, .expr_stmt, .paren] {
		ch := ast.children_of(node)
		if ch.len == 1 {
			return unwrap_single_expr(ast, ast.node(ch[0]))
		}
	}
	return node
}

// is_default_cap_fallback_if recognizes `if <limit> > 0 { <limit> } else { <default_cap> }`
// value expressions so they are not misreported as missing-else eviction guards.
pub fn is_default_cap_fallback_if(ast &flat.FlatAst, then_blk &flat.Node, children []flat.NodeId, lname string) bool {
	if children.len < 3 || lname.len == 0 {
		return false
	}
	then_expr := unwrap_single_expr(ast, then_blk)
	if extract_limit_cmp_name(ast, then_expr) != lname {
		return false
	}
	else_expr := unwrap_single_expr(ast, ast.node(children[2]))
	if else_expr.kind == .int_literal {
		return else_expr.value_text().trim_space().i64() > 0
	}
	if else_expr.kind in [.ident, .selector] {
		txt := else_expr.value_text().trim_space()
		return txt.len > 0 && txt != '0'
	}
	return false
}

pub fn block_has_return(ast &flat.FlatAst, node &flat.Node) bool {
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
pub fn (mut ctx CheckCtx) finalize_fn_cache_zero_limit_check() {
	if ctx.is_test || !ctx.fn_chk.in_cache_fn {
		return
	}
	t0 := time.sys_mono_now()
	if !ctx.fn_chk.has_zero_limit_early_return && ctx.fn_chk.pos_limit_guard_line > 0
		&& ctx.fn_chk.uncond_insert_line > 0 {
		ctx.diagnostics << model.CheckDiagnostic{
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
pub fn run_memory_post_checks(g model.SolutionGraph, idx &model.GraphIndex, mut reg CheckRegistry, lf &LineFilter) []model.CheckDiagnostic {
	mut out := []model.CheckDiagnostic{}

	// 1. unbounded-struct-collection: map[...]/[]T struct field mutated in methods/free-fns
	//    with 0 live (non-cold-teardown) exact-struct reclaims.
	if reg.is_check_enabled(check_unbounded_struct_collection) {
		t0 := time.sys_mono_now()
		mut reclaimed_exact := map[string]bool{}
		mut growing_by_exact := map[string][]model.CollectionMutation{}
		mut embedded_or_global := map[string]bool{}

		for _, fg in g.files {
			if fg.is_test {
				continue
			}
			for t in fg.embedded_field_types {
				embedded_or_global[t] = true
			}
			for t in fg.global_types {
				embedded_or_global[t] = true
			}
			for m in fg.collection_muts {
				if m.op == 'reclaim' {
					if m.struct_name != '*' && m.struct_name.len > 0 {
						// Ignore cold teardown-only methods (`reset`/`close`/`free`/...) with 0 non-test callers.
						if is_cold_teardown_name(m.fn_name) {
							mut has_caller := false
							for e in idx.in_edges[m.fn_id] {
								if e.kind in [model.edge_kind_calls, model.edge_kind_fn_ref] {
									if src := idx.nodes[e.from] {
										if !src.is_test && e.from != m.fn_id {
											has_caller = true
											break
										}
									}
								}
							}
							if !has_caller {
								continue
							}
						}
						reclaimed_exact['${m.struct_name}.${m.field_name}'] = true
					}
				} else if m.struct_name != '*' && m.struct_name.len > 0 {
					// Track both methods AND free functions mutating a typed struct field.
					growing_by_exact['${m.struct_name}.${m.field_name}'] << m
				}
			}
		}

		for id, node in idx.nodes {
			if node.kind != model.node_kind_field || node.is_test || node.receiver.len == 0 {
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
			if key in reclaimed_exact {
				continue
			}
			muts := growing_by_exact[key] or { continue }
			mut active_muts := []model.CollectionMutation{}
			for m in muts {
				if m.bounded || is_one_shot_init_or_loader_fn(m.fn_name) {
					continue
				}
				if is_map && m.op in ['map_put', 'append'] {
					active_muts << m
				} else if is_arr && m.op == 'append' {
					active_muts << m
				}
			}
			if active_muts.len == 0 {
				continue
			}
			// Skip structs whose only mutations happen on freshly constructed local
			// return-value structs in non-method functions (0 steady-state growth sites).
			mut all_local_init := true
			for m in active_muts {
				if !m.local_init {
					all_local_init = false
					break
				}
			}
			if all_local_init {
				continue
			}
			// Skip short-lived local-only structs (never embedded or global) whose mutations
			// are all in scopes calling a cleanup/clear helper on the local struct.
			if node.receiver !in embedded_or_global {
				mut all_local_cleared := true
				for m in active_muts {
					if !m.local_cleared {
						all_local_cleared = false
						break
					}
				}
				if all_local_cleared {
					continue
				}
			}
			first_m := active_muts[0]
			msg := 'unbounded collection field `${key}` (${node.type_name}) grows in `${first_m.fn_name}` (${first_m.file}:${first_m.line}) with 0 reclaim operations across graph'
			if !lf.active {
				out << model.CheckDiagnostic{
					check_id: check_unbounded_struct_collection
					severity: 'error'
					category: 'memory'
					file:     node.file
					line:     node.line
					fn_id:    id
					message:  msg
				}
			} else if lf.matches(node.file, node.line) {
				out << model.CheckDiagnostic{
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
						out << model.CheckDiagnostic{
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
	//    (b) scoped unpaired native malloc/mmap/cuda_device/malloc_host_pinned with 0 matching free
	if reg.is_check_enabled(check_unpaired_native_alloc) {
		t0 := time.sys_mono_now()
		mut by_fn := map[string][]model.NativeAllocEvent{}
		mut fn_has_free := map[string]bool{}
		mut recv_has_free := map[string]bool{}
		mut file_has_free := map[string]bool{}
		mut all_allocs := []model.NativeAllocEvent{}

		for _, fg in g.files {
			if fg.is_test {
				continue
			}
			for ev in fg.native_allocs {
				by_fn[ev.fn_id] << ev
				if ev.kind == 'free' {
					fn_has_free['${ev.fn_id}|${ev.family}'] = true
					file_has_free['${ev.file}|${ev.family}'] = true
					if ev.receiver.len > 0 {
						recv_has_free['${ev.module_name}.${ev.receiver}|${ev.family}'] = true
					}
				} else if ev.kind == 'alloc' {
					all_allocs << ev
				}
			}
		}

		// (a) Multi-alloc partial-failure leaks.
		for fn_id, evs in by_fn {
			mut allocs := []model.NativeAllocEvent{}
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
				out << model.CheckDiagnostic{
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

		// (b) Scoped unpaired allocs (c_heap/c_mmap/cuda_device/cuda_host_pinned).
		mut reported_unpaired := map[string]bool{}
		for ev in all_allocs {
			if ev.family !in ['c_heap', 'c_mmap', 'cuda_device', 'cuda_host_pinned'] {
				continue
			}
			if '${ev.fn_id}|${ev.family}' in fn_has_free {
				continue
			}
			if ev.receiver.len > 0 && '${ev.module_name}.${ev.receiver}|${ev.family}' in recv_has_free {
				continue
			}
			if '${ev.file}|${ev.family}' in file_has_free {
				continue
			}
			rkey := '${ev.file}:${ev.line}:${ev.call_name}'
			if rkey in reported_unpaired {
				continue
			}
			reported_unpaired[rkey] = true
			out << model.CheckDiagnostic{
				check_id: check_unpaired_native_alloc
				severity: 'error'
				category: 'memory'
				file:     ev.file
				line:     ev.line
				fn_id:    ev.fn_id
				message:  'unpaired native alloc `${ev.call_name}` (${ev.family}) with 0 matching free in fn/receiver/file'
			}
		}
		reg.add_timing(check_unpaired_native_alloc, (time.sys_mono_now() - t0) / 1000)
	}

	return out
}

// scan_native_cuda_c_allocs scans kernels/cuda/**/*.{cu,cuh} and kernels/cpu/*.c for
// unpaired cudaMalloc/cudaMallocHost/malloc/calloc calls lacking a matching free in the file.
pub fn scan_native_cuda_c_allocs(repo_root string, mut reg CheckRegistry) []model.CheckDiagnostic {
	if !reg.is_check_enabled(check_unpaired_native_alloc) {
		return []model.CheckDiagnostic{}
	}
	t0 := time.sys_mono_now()
	mut files := []string{}
	cuda_dir := os.join_path(repo_root, 'kernels/cuda')
	if os.is_dir(cuda_dir) {
		files << os.walk_ext(cuda_dir, '.cu')
		files << os.walk_ext(cuda_dir, '.cuh')
	}
	cpu_dir := os.join_path(repo_root, 'kernels/cpu')
	if os.is_dir(cpu_dir) {
		files << os.walk_ext(cpu_dir, '.c')
	}
	files.sort()

	// Pass 1: collect per-file allocs, frees, and local #include "..." edges.
	mut file_has_cuda_free := map[string]bool{}
	mut file_has_host_free := map[string]bool{}
	mut file_has_c_free := map[string]bool{}
	mut file_alloc_cuda := map[string][]int{}
	mut file_alloc_host := map[string][]int{}
	mut file_alloc_c := map[string][]int{}
	mut included_by := map[string][]string{} // header_rel -> []tu_rel

	for abs in files {
		rel := model.rel_path_from(repo_root, abs)
		if reg.is_path_excluded(rel) {
			continue
		}
		raw := os.read_file(abs) or { continue }
		lines := raw.split_into_lines()
		dir_rel := os.dir(rel)
		mut has_cuda_free := false
		mut has_host_free := false
		mut has_c_free := false
		mut alloc_lines_cuda := []int{}
		mut alloc_lines_host := []int{}
		mut alloc_lines_c := []int{}
		for idx, raw_line in lines {
			line := raw_line.trim_space()
			if line.starts_with('//') || line.starts_with('*') || line.starts_with('/*') {
				continue
			}
			if line.starts_with('#include "') {
				inc := line.all_after('#include "').all_before('"').trim_space()
				if inc.len > 0 {
					hdr_rel := os.norm_path(os.join_path(dir_rel, inc))
					included_by[hdr_rel] << rel
				}
				continue
			}
			code := line.all_before('//')
			if code.contains('cudaFree(') {
				has_cuda_free = true
			}
			if code.contains('cudaFreeHost(') {
				has_host_free = true
			}
			if code.contains('free(') && !code.contains('cudaFree(') && !code.contains('cudaFreeHost(') {
				has_c_free = true
			}
			if code.contains('cudaMalloc(') && !code.contains('cudaMallocHost(') {
				alloc_lines_cuda << idx + 1
			}
			if code.contains('cudaMallocHost(') || code.contains('cudaHostAlloc(') {
				alloc_lines_host << idx + 1
			}
			if (code.contains('malloc(') || code.contains('calloc('))
				&& !code.contains('cudaMalloc') && !code.contains('es_cuda_malloc') {
				alloc_lines_c << idx + 1
			}
		}
		file_has_cuda_free[rel] = has_cuda_free
		file_has_host_free[rel] = has_host_free
		file_has_c_free[rel] = has_c_free
		file_alloc_cuda[rel] = alloc_lines_cuda
		file_alloc_host[rel] = alloc_lines_host
		file_alloc_c[rel] = alloc_lines_c
	}

	// Pass 2: report unpaired allocs, pairing .cuh headers with including .cu TUs when teardown exists.
	mut out := []model.CheckDiagnostic{}
	for abs in files {
		rel := model.rel_path_from(repo_root, abs)
		if reg.is_path_excluded(rel) {
			continue
		}
		mut has_cuda_free := file_has_cuda_free[rel] or { false }
		mut has_host_free := file_has_host_free[rel] or { false }
		has_c_free := file_has_c_free[rel] or { false }
		if rel.ends_with('.cuh') {
			for tu in included_by[rel] {
				if file_has_cuda_free[tu] or { false } {
					has_cuda_free = true
				}
				if file_has_host_free[tu] or { false } {
					has_host_free = true
				}
			}
		}
		alloc_lines_cuda := file_alloc_cuda[rel] or { []int{} }
		alloc_lines_host := file_alloc_host[rel] or { []int{} }
		alloc_lines_c := file_alloc_c[rel] or { []int{} }
		if !has_cuda_free && alloc_lines_cuda.len > 0 {
			out << model.CheckDiagnostic{
				check_id: check_unpaired_native_alloc
				severity: 'advisory'
				category: 'memory'
				file:     rel
				line:     alloc_lines_cuda[0]
				fn_id:    'file:${rel}'
				message:  'native CUDA `cudaMalloc` in ${rel} (${alloc_lines_cuda.len} site(s)) with 0 `cudaFree` in file'
			}
		}
		if !has_host_free && alloc_lines_host.len > 0 {
			out << model.CheckDiagnostic{
				check_id: check_unpaired_native_alloc
				severity: 'advisory'
				category: 'memory'
				file:     rel
				line:     alloc_lines_host[0]
				fn_id:    'file:${rel}'
				message:  'native CUDA host alloc in ${rel} (${alloc_lines_host.len} site(s)) with 0 `cudaFreeHost` in file'
			}
		}
		if !has_c_free && alloc_lines_c.len > 0 {
			out << model.CheckDiagnostic{
				check_id: check_unpaired_native_alloc
				severity: 'advisory'
				category: 'memory'
				file:     rel
				line:     alloc_lines_c[0]
				fn_id:    'file:${rel}'
				message:  'native C `malloc`/`calloc` in ${rel} (${alloc_lines_c.len} site(s)) with 0 `free` in file'
			}
		}
	}
	reg.add_timing(check_unpaired_native_alloc, (time.sys_mono_now() - t0) / 1000)
	return out
}
