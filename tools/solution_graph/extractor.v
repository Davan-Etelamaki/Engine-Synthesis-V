module main

import crypto.sha256
import os
import strings
import v.flat
import v.parser
import v.pref
import v.token

struct ExtractCtx {
	ast      &flat.FlatAst
	rel_path string
	is_test  bool
mut:
	module_name     string
	file_node_id    string
	imports         map[string]string
	import_list     []string
	nodes           []GraphNode
	edges           []GraphEdge
	seen_nodes      map[string]bool
	edge_index      map[string]int
	current_fn_id     string
	current_fn_name   string
	current_is_method bool
	current_receiver  string
	current_cc        int
	body_tokens       strings.Builder
	local_types       map[string]string
	local_vars        map[string]bool
	fn_chk            FnCheckState
	diagnostics       []CheckDiagnostic
	val_params        []ValueParamInfo
	collection_muts   []CollectionMutation
	native_allocs     []NativeAllocEvent
	check_timings     map[string]i64
}

fn new_parser_prefs(with_cuda bool) &pref.Preferences {
	mut prefs := pref.new_preferences()
	prefs.enable_globals = true
	prefs.is_fmt = true
	if with_cuda {
		prefs.user_defines << 'cuda'
	}
	return prefs
}

pub fn extract_file_ast(abs_path string, rel_path string, file_sha string) FileGraph {
	mut p := parser.Parser.new(new_parser_prefs(true))
	ast := p.parse_file(abs_path)
	mut fg := extract_from_flat_ast(ast, rel_path, file_sha)
	raw := os.read_file(abs_path) or { return fg }
	if raw.contains('\$if') {
		mut p2 := parser.Parser.new(new_parser_prefs(false))
		ast2 := p2.parse_file(abs_path)
		fg2 := extract_from_flat_ast(ast2, rel_path, file_sha)
		merge_comptime_branch_graph(mut fg, fg2)
	}
	return fg
}

pub fn extract_text_ast(rel_path string, src string, file_sha string) FileGraph {
	mut p := parser.Parser.new(new_parser_prefs(true))
	ast := p.parse_text(rel_path, src)
	mut fg := extract_from_flat_ast(ast, rel_path, file_sha)
	if src.contains('\$if') {
		mut p2 := parser.Parser.new(new_parser_prefs(false))
		ast2 := p2.parse_text(rel_path, src)
		fg2 := extract_from_flat_ast(ast2, rel_path, file_sha)
		merge_comptime_branch_graph(mut fg, fg2)
	}
	return fg
}

// merge_comptime_branch_graph unions nodes/edges from the secondary ($else / !cuda) branch
// and drops unused-param / dead-store diagnostics that are live in the alternate branch.
fn merge_comptime_branch_graph(mut primary FileGraph, alt FileGraph) {
	mut seen_n := map[string]bool{}
	for n in primary.nodes {
		seen_n[n.id] = true
	}
	for n in alt.nodes {
		if n.id !in seen_n {
			seen_n[n.id] = true
			primary.nodes << n
		}
	}
	mut seen_e := map[string]bool{}
	for e in primary.edges {
		seen_e[edge_key(e)] = true
	}
	for e in alt.edges {
		k := edge_key(e)
		if k !in seen_e {
			seen_e[k] = true
			primary.edges << e
		}
	}
	// A param/local is only truly unused if flagged in BOTH comptime branches.
	mut alt_defuse := map[string]bool{}
	for d in alt.diagnostics {
		if d.check_id in [check_unused_param, check_dead_store] {
			alt_defuse['${d.check_id}|${d.fn_id}|${d.message}'] = true
		}
	}
	mut filtered := []CheckDiagnostic{cap: primary.diagnostics.len}
	for d in primary.diagnostics {
		if d.check_id in [check_unused_param, check_dead_store] {
			if '${d.check_id}|${d.fn_id}|${d.message}' !in alt_defuse {
				continue
			}
		}
		filtered << d
	}
	primary.diagnostics = filtered
	mut seen_cm := map[string]bool{}
	for cm in primary.collection_muts {
		seen_cm['${cm.struct_name}|${cm.field_name}|${cm.op}|${cm.line}'] = true
	}
	for cm in alt.collection_muts {
		k := '${cm.struct_name}|${cm.field_name}|${cm.op}|${cm.line}'
		if k !in seen_cm {
			seen_cm[k] = true
			primary.collection_muts << cm
		}
	}
	mut seen_na := map[string]bool{}
	for na in primary.native_allocs {
		seen_na['${na.fn_id}|${na.kind}|${na.call_name}|${na.line}'] = true
	}
	for na in alt.native_allocs {
		k := '${na.fn_id}|${na.kind}|${na.call_name}|${na.line}'
		if k !in seen_na {
			seen_na[k] = true
			primary.native_allocs << na
		}
	}
}

fn extract_from_flat_ast(ast &flat.FlatAst, rel_path string, file_sha string) FileGraph {
	is_test := rel_path.ends_with('_test.v')
	file_id := 'file:${rel_path}'
	mut ctx := ExtractCtx{
		ast:          ast
		rel_path:     rel_path
		is_test:      is_test
		module_name:  'main'
		file_node_id: file_id
		body_tokens:  strings.new_builder(256)
	}
	mut parsed_any := false
	for raw_id in ast.file_node_ids {
		id := flat.NodeId(raw_id)
		node := ast.node(id)
		if node.kind == .file && node.children_count > 0 {
			parsed_any = true
			ctx.walk_top_level(node)
		}
	}
	ctx.add_node(GraphNode{
		id:          file_id
		kind:        node_kind_file
		name:        rel_path
		module_name: ctx.module_name
		file:        rel_path
		line:        1
		is_test:     is_test
	})
	return FileGraph{
		path:            rel_path
		sha256:          file_sha
		module_name:     ctx.module_name
		imports:         ctx.import_list
		is_test:         is_test
		parse_ok:        parsed_any
		nodes:           ctx.nodes
		edges:           ctx.edges
		diagnostics:     ctx.diagnostics
		val_params:      ctx.val_params
		collection_muts: ctx.collection_muts
		native_allocs:   ctx.native_allocs
		check_timings:   ctx.check_timings
	}
}

fn (mut ctx ExtractCtx) line_of(pos token.Pos) int {
	file := ctx.ast.source_files[pos.id] or { return 0 }
	return file.position(pos).line
}

fn (mut ctx ExtractCtx) add_node(n GraphNode) {
	if n.id in ctx.seen_nodes {
		return
	}
	ctx.seen_nodes[n.id] = true
	ctx.nodes << n
}

// add_edge records a typed edge with confidence and folds duplicate (from, kind, to)
// occurrences into `also_seen` line numbers.
fn (mut ctx ExtractCtx) add_edge(from string, to string, kind string, confidence string, line int) {
	if from.len == 0 || to.len == 0 {
		return
	}
	k := '${from}|${kind}|${to}'
	if idx := ctx.edge_index[k] {
		if line > 0 && line != ctx.edges[idx].line && line !in ctx.edges[idx].also_seen {
			if ctx.edges[idx].also_seen.len < 16 {
				ctx.edges[idx].also_seen << line
			}
		}
		if confidence == conf_extracted && ctx.edges[idx].confidence != conf_extracted {
			ctx.edges[idx].confidence = conf_extracted
		}
		return
	}
	ctx.edge_index[k] = ctx.edges.len
	ctx.edges << GraphEdge{
		from:       from
		to:         to
		kind:       kind
		confidence: confidence
		line:       line
	}
}

fn strip_type_wrappers(raw string) string {
	mut t := raw.trim_space()
	for {
		if t.starts_with('mut ') {
			t = t[4..].trim_space()
		} else if t.starts_with('shared ') {
			t = t[7..].trim_space()
		} else if t.starts_with('&') || t.starts_with('?') || t.starts_with('!') || t.starts_with('*') {
			t = t[1..].trim_space()
		} else if t.starts_with('[]') {
			t = t[2..].trim_space()
		} else {
			break
		}
	}
	if t.contains('[') {
		t = t.all_before('[')
	}
	if t.contains('.') {
		t = t.all_after_last('.')
	}
	return t.trim_space()
}

fn (mut ctx ExtractCtx) walk_top_level(file_node &flat.Node) {
	for child_id in ctx.ast.children_of(file_node) {
		child := ctx.ast.node(child_id)
		if child.kind == .module_decl {
			name := child.value_text().trim_space()
			if name.len > 0 {
				ctx.module_name = name
			}
		} else if child.kind == .import_decl {
			raw := child.value_text().trim_space()
			if raw.len > 0 {
				alias := raw.all_after_last('.')
				ctx.imports[alias] = raw
				if raw !in ctx.import_list {
					ctx.import_list << raw
				}
				ctx.add_edge(ctx.file_node_id, 'mod:${raw}', edge_kind_imports, conf_extracted,
					ctx.line_of(child.pos))
			}
		}
	}
	for child_id in ctx.ast.children_of(file_node) {
		ctx.walk_decl_container(ctx.ast.node(child_id))
	}
}

fn (mut ctx ExtractCtx) walk_decl_container(node &flat.Node) {
	match node.kind {
		.struct_decl {
			ctx.extract_struct_decl(node)
		}
		.fn_decl {
			ctx.extract_fn_decl(node)
		}
		.comptime_if, .block {
			for cid in ctx.ast.children_of(node) {
				ctx.walk_decl_container(ctx.ast.node(cid))
			}
		}
		else {}
	}
}

fn (mut ctx ExtractCtx) extract_struct_decl(node &flat.Node) {
	sname := node.value_text().trim_space()
	if sname.len == 0 {
		return
	}
	line := ctx.line_of(node.pos)
	struct_id := 'struct:${ctx.module_name}.${sname}'
	ctx.add_node(GraphNode{
		id:          struct_id
		kind:        node_kind_struct
		name:        sname
		module_name: ctx.module_name
		file:        ctx.rel_path
		line:        line
		is_pub:      node.op == .arrow
		is_test:     ctx.is_test
	})
	ctx.add_edge(ctx.file_node_id, struct_id, edge_kind_contains, conf_extracted, line)
	for cid in ctx.ast.children_of(node) {
		child := ctx.ast.node(cid)
		if child.kind != .field_decl {
			continue
		}
		fname := child.value_text().trim_space()
		if fname.len == 0 {
			continue
		}
		fline := ctx.line_of(child.pos)
		field_id := 'field:${sname}.${fname}'
		ctx.add_node(GraphNode{
			id:          field_id
			kind:        node_kind_field
			name:        fname
			module_name: ctx.module_name
			receiver:    sname
			type_name:   child.typ_text()
			file:        ctx.rel_path
			line:        fline
			is_pub:      node.op == .arrow
			is_test:     ctx.is_test
		})
		ctx.add_edge(struct_id, field_id, edge_kind_contains, conf_extracted, fline)
	}
}

fn (mut ctx ExtractCtx) extract_fn_decl(node &flat.Node) {
	raw_val := node.value_text().trim_space()
	if raw_val.len == 0 {
		return
	}
	is_method := raw_val.contains('.')
	receiver := if is_method { strip_type_wrappers(raw_val.all_before_last('.')) } else { '' }
	fn_name := if is_method { raw_val.all_after_last('.') } else { raw_val }
	is_pub := node.op == .arrow
	line := ctx.line_of(node.pos)
	is_test_fn := ctx.is_test && fn_name.starts_with('test_')

	fn_id := if is_test_fn {
		'test:${ctx.rel_path}:${fn_name}'
	} else if is_method {
		'method:${ctx.module_name}.${receiver}.${fn_name}'
	} else {
		'fn:${ctx.module_name}.${fn_name}'
	}
	kind := if is_test_fn {
		node_kind_test_fn
	} else if is_method {
		node_kind_method
	} else {
		node_kind_fn
	}

	prev_fn_id := ctx.current_fn_id
	prev_fn_name := ctx.current_fn_name
	prev_is_method := ctx.current_is_method
	prev_receiver := ctx.current_receiver
	prev_cc := ctx.current_cc
	prev_locals := ctx.local_types.clone()
	prev_vars := ctx.local_vars.clone()
	prev_chk := ctx.fn_chk

	ctx.current_fn_id = fn_id
	ctx.current_fn_name = fn_name
	ctx.current_is_method = is_method
	ctx.current_receiver = receiver
	ctx.current_cc = 1
	ctx.body_tokens = strings.new_builder(256)
	ctx.local_types = map[string]string{}
	ctx.local_vars = map[string]bool{}
	ctx.fn_chk = FnCheckState{
		in_cache_fn: is_cache_store_fn(fn_name)
		params:      map[string]int{}
		param_types: map[string]string{}
		local_defs:  map[string]int{}
		reads:       map[string]bool{}
	}

	children := ctx.ast.children_of(node)
	ctx.check_block_unreachable(children)
	for cid in children {
		child := ctx.ast.node(cid)
		if child.kind == .param {
			pname := child.value_text().trim_space()
			raw_type := child.typ_text().trim_space()
			ptype := strip_type_wrappers(raw_type)
			if pname.len > 0 {
				ctx.local_vars[pname] = true
				if ptype.len > 0 {
					ctx.local_types[pname] = ptype
				}
				if !child.is_mut && child.op != .dot {
					ctx.fn_chk.params[pname] = ctx.line_of(child.pos)
					if !raw_type.starts_with('&') && !raw_type.starts_with('[]')
						&& !raw_type.starts_with('map[') && ptype.len > 0 && ptype[0].is_capital() {
						ctx.val_params << ValueParamInfo{
							fn_id:       fn_id
							param_name:  pname
							struct_name: ptype
							line:        ctx.line_of(child.pos)
						}
					}
				}
			}
		} else {
			ctx.walk_body(child)
		}
	}
	ctx.finalize_fn_def_use_checks()
	ctx.finalize_fn_cache_zero_limit_check()

	body_str := ctx.body_tokens.str()
	body_hash := if body_str.len >= 32 { sha256.hexhash(body_str)[..16] } else { '' }

	ctx.add_node(GraphNode{
		id:          fn_id
		kind:        kind
		name:        fn_name
		module_name: ctx.module_name
		receiver:    receiver
		type_name:   node.typ_text()
		file:        ctx.rel_path
		line:        line
		is_pub:      is_pub
		is_test:     ctx.is_test
		cc:          ctx.current_cc
		body_hash:   body_hash
	})
	ctx.add_edge(ctx.file_node_id, fn_id, edge_kind_contains, conf_extracted, line)
	if is_method && receiver.len > 0 {
		ctx.add_edge('struct:${ctx.module_name}.${receiver}', fn_id, edge_kind_method,
			conf_extracted, line)
	}

	ctx.current_fn_id = prev_fn_id
	ctx.current_fn_name = prev_fn_name
	ctx.current_is_method = prev_is_method
	ctx.current_receiver = prev_receiver
	ctx.current_cc = prev_cc
	ctx.local_types = prev_locals
	ctx.local_vars = prev_vars
	ctx.fn_chk = prev_chk
}

fn (mut ctx ExtractCtx) resolve_expr_type(node &flat.Node) string {
	match node.kind {
		.ident {
			v := node.value_text()
			if t := ctx.local_types[v] {
				return t
			}
			return ''
		}
		.struct_init {
			return strip_type_wrappers(node.value_text())
		}
		.prefix, .paren {
			children := ctx.ast.children_of(node)
			if children.len > 0 {
				return ctx.resolve_expr_type(ctx.ast.node(children[0]))
			}
			return ''
		}
		.cast_expr {
			return strip_type_wrappers(node.typ_text())
		}
		else {
			return ''
		}
	}
}

fn (mut ctx ExtractCtx) emit_field_edge(base_node &flat.Node, field_name string, kind string, line int) {
	if field_name.len == 0 {
		return
	}
	base_type := ctx.resolve_expr_type(base_node)
	if base_type.len > 0 && base_type[0].is_capital() {
		ctx.add_edge(ctx.current_fn_id, 'field:${base_type}.${field_name}', kind,
			conf_extracted, line)
	} else {
		ctx.add_edge(ctx.current_fn_id, 'field:*.${field_name}', kind, conf_inferred, line)
	}
}

fn is_http_route_literal(s string) bool {
	if s.len < 2 || !s.starts_with('/') || s.contains(' ') || s.contains('\n') {
		return false
	}
	return s.starts_with('/v1/') || s.starts_with('/api/') || s.starts_with('/admin')
		|| s == '/health' || s == '/metrics' || s == '/models'
}

fn (mut ctx ExtractCtx) record_body_token(node &flat.Node) {
	ctx.body_tokens.write_u8(u8(node.kind))
	if node.op != .none {
		ctx.body_tokens.write_u8(u8(node.op))
	}
	if node.kind in [.call, .selector, .struct_init, .field_init] {
		v := node.value_text()
		if v.len > 0 {
			ctx.body_tokens.write_string(v)
		}
	}
	ctx.body_tokens.write_u8(`;`)
}

fn (mut ctx ExtractCtx) walk_body(node &flat.Node) {
	ctx.record_body_token(node)
	ctx.run_node_checks(node)
	// Cyclomatic complexity increments on control-flow decision points.
	match node.kind {
		.if_expr, .for_stmt, .for_in_stmt, .match_branch, .select_branch, .or_expr, .comptime_if {
			ctx.current_cc++
		}
		.infix {
			if node.op in [.logical_and, .logical_or] {
				ctx.current_cc++
			}
		}
		else {}
	}

	match node.kind {
		.string_literal {
			val := node.value_text().trim("'\"` ")
			if is_http_route_literal(val) && !ctx.is_test {
				route_id := 'route:${val}'
				line := ctx.line_of(node.pos)
				ctx.add_node(GraphNode{
					id:          route_id
					kind:        node_kind_http_route
					name:        val
					module_name: ctx.module_name
					file:        ctx.rel_path
					line:        line
				})
				ctx.add_edge(ctx.current_fn_id, route_id, edge_kind_handles_route,
					conf_extracted, line)
			}
		}
		.decl_assign {
			children := ctx.ast.children_of(node)
			if children.len == 2 {
				lhs := ctx.ast.node(children[0])
				rhs := ctx.ast.node(children[1])
				if lhs.kind == .ident {
					vname := lhs.value_text()
					ctx.local_vars[vname] = true
					if vname != '_' {
						ctx.fn_chk.local_defs[vname] = ctx.line_of(lhs.pos)
					}
					inferred := ctx.resolve_expr_type(rhs)
					if inferred.len > 0 {
						ctx.local_types[vname] = inferred
					}
				}
				ctx.walk_body(rhs)
				return
			}
			for ci, cid in children {
				c := ctx.ast.node(cid)
				if ci < children.len - 1 && c.kind == .ident {
					ctx.local_vars[c.value_text()] = true
				} else {
					ctx.walk_body(c)
				}
			}
		}
		.for_stmt {
			ctx.fn_chk.loop_depth++
			for cid in ctx.ast.children_of(node) {
				ctx.walk_body(ctx.ast.node(cid))
			}
			ctx.fn_chk.loop_depth--
		}
		.for_in_stmt {
			ctx.fn_chk.loop_depth++
			children := ctx.ast.children_of(node)
			hdr := node.value_text().int()
			iter_idx := if hdr >= 2 && hdr <= children.len { hdr - 1 } else { -1 }
			for ci, cid in children {
				c := ctx.ast.node(cid)
				if iter_idx >= 0 {
					if ci < iter_idx && c.kind == .ident {
						ctx.local_vars[c.value_text()] = true
					} else {
						ctx.walk_body(c)
					}
				} else {
					if ci == 0 && c.kind == .ident {
						ctx.local_vars[c.value_text()] = true
					} else {
						ctx.walk_body(c)
					}
				}
			}
			ctx.fn_chk.loop_depth--
		}
		.defer_stmt {
			ctx.fn_chk.defer_depth++
			for cid in ctx.ast.children_of(node) {
				ctx.walk_body(ctx.ast.node(cid))
			}
			ctx.fn_chk.defer_depth--
		}
		.or_expr {
			children := ctx.ast.children_of(node)
			if node.value == '!' {
				ctx.fn_chk.propagate_depth++
				if children.len >= 1 {
					ctx.walk_body(ctx.ast.node(children[0]))
				}
				ctx.fn_chk.propagate_depth--
				for ci := 1; ci < children.len; ci++ {
					ctx.walk_body(ctx.ast.node(children[ci]))
				}
			} else {
				if children.len >= 1 {
					ctx.walk_body(ctx.ast.node(children[0]))
				}
				if children.len >= 2 {
					ctx.fn_chk.or_block_depth++
					ctx.walk_body(ctx.ast.node(children[1]))
					ctx.fn_chk.or_block_depth--
				}
			}
		}
		.if_expr {
			children := ctx.ast.children_of(node)
			if ctx.fn_chk.in_cache_fn && children.len >= 2 {
				cond := ctx.ast.node(children[0])
				kind, lname := inspect_limit_condition(ctx.ast, cond)
				if kind == 'nonpos' && block_has_return(ctx.ast, ctx.ast.node(children[1])) {
					ctx.fn_chk.has_zero_limit_early_return = true
				} else if kind == 'pos' {
					if ctx.fn_chk.pos_limit_guard_line == 0 {
						ctx.fn_chk.pos_limit_guard_line = ctx.line_of(node.pos)
						ctx.fn_chk.pos_limit_guard_name = lname
					}
					ctx.walk_body(cond)
					ctx.fn_chk.pos_limit_depth++
					ctx.walk_body(ctx.ast.node(children[1]))
					ctx.fn_chk.pos_limit_depth--
					for ci := 2; ci < children.len; ci++ {
						ctx.walk_body(ctx.ast.node(children[ci]))
					}
					return
				}
			}
			for cid in children {
				ctx.walk_body(ctx.ast.node(cid))
			}
		}
		.infix {
			ctx.record_memory_infix_node(node)
			for cid in ctx.ast.children_of(node) {
				ctx.walk_body(ctx.ast.node(cid))
			}
		}
		.index_assign {
			ctx.record_memory_index_assign_node(node)
			children := ctx.ast.children_of(node)
			if ctx.current_fn_name == 'knob_descriptors' && children.len >= 2 {
				lhs := ctx.ast.node(children[0])
				if lhs.kind == .index {
					idx_children := ctx.ast.children_of(lhs)
					if idx_children.len >= 2 {
						key_node := ctx.ast.node(idx_children[1])
						if key_node.kind == .string_literal {
							kname := key_node.value_text().trim("'\" ")
							if kname.len > 0 {
								ctx.add_edge(ctx.current_fn_id, 'field:RuntimeConfig.${kname}',
									edge_kind_knob_desc, conf_extracted, ctx.line_of(key_node.pos))
							}
						}
					}
				}
			}
			for cid in children {
				ctx.walk_body(ctx.ast.node(cid))
			}
		}
		.selector_assign {
			children := ctx.ast.children_of(node)
			if children.len >= 1 {
				lhs := ctx.ast.node(children[0])
				if lhs.kind == .selector {
					sel_children := ctx.ast.children_of(lhs)
					fname := lhs.value_text().trim_space()
					line := ctx.line_of(lhs.pos)
					if sel_children.len > 0 {
						base := ctx.ast.node(sel_children[0])
						ctx.emit_field_edge(base, fname, edge_kind_writes_field, line)
						if node.op != .assign {
							ctx.emit_field_edge(base, fname, edge_kind_reads_field, line)
						} else if children.len >= 2 {
							ctx.record_memory_selector_assign_node(lhs, ctx.ast.node(children[1]),
								node.op, line)
						}
						if base.kind == .ident {
							ctx.fn_chk.reads[base.value_text()] = true
						} else {
							ctx.walk_body(base)
						}
					}
				} else {
					ctx.walk_body(lhs)
				}
			}
			for i := 1; i < children.len; i++ {
				ctx.walk_body(ctx.ast.node(children[i]))
			}
		}
		.assign {
			children := ctx.ast.children_of(node)
			if children.len >= 2 {
				lhs := ctx.ast.node(children[0])
				if lhs.kind == .ident && node.op != .assign {
					ctx.fn_chk.reads[lhs.value_text()] = true
				} else if lhs.kind == .selector {
					sel_children := ctx.ast.children_of(lhs)
					fname := lhs.value_text().trim_space()
					line := ctx.line_of(lhs.pos)
					if sel_children.len > 0 {
						base := ctx.ast.node(sel_children[0])
						ctx.emit_field_edge(base, fname, edge_kind_writes_field, line)
						if node.op == .assign {
							ctx.record_memory_selector_assign_node(lhs, ctx.ast.node(children[1]),
								node.op, line)
						}
						if base.kind == .ident {
							ctx.fn_chk.reads[base.value_text()] = true
						} else {
							ctx.walk_body(base)
						}
					}
				} else if lhs.kind != .ident {
					ctx.walk_body(lhs)
				}
				for i := 1; i < children.len; i++ {
					ctx.walk_body(ctx.ast.node(children[i]))
				}
				return
			}
			for cid in children {
				ctx.walk_body(ctx.ast.node(cid))
			}
		}
		.struct_init {
			sname := strip_type_wrappers(node.value_text())
			for cid in ctx.ast.children_of(node) {
				child := ctx.ast.node(cid)
				if child.kind == .field_init {
					fname := child.value_text().trim_space()
					fline := ctx.line_of(child.pos)
					if sname.len > 0 && fname.len > 0 {
						ctx.add_edge(ctx.current_fn_id, 'field:${sname}.${fname}',
							edge_kind_writes_field, conf_extracted, fline)
					}
					for vcid in ctx.ast.children_of(child) {
						vnode := ctx.ast.node(vcid)
						if vnode.kind == .ident {
							v := vnode.value_text().trim_space()
							if v.len > 0 {
								ctx.fn_chk.reads[v] = true
							}
							if v.len > 0 && v !in ctx.local_vars && v !in ctx.imports && v != 'C'
								&& !v[0].is_capital() {
								ctx.add_edge(ctx.current_fn_id, 'ref:${ctx.module_name}.${v}',
									edge_kind_fn_ref, conf_inferred, ctx.line_of(vnode.pos))
							}
						} else {
							ctx.walk_body(vnode)
						}
					}
				} else {
					ctx.walk_body(child)
				}
			}
		}
		.call {
			ctx.record_memory_call_node(node)
			ctx.extract_call(node)
		}
		.selector {
			fname := node.value_text().trim_space()
			line := ctx.line_of(node.pos)
			children := ctx.ast.children_of(node)
			if children.len > 0 {
				base := ctx.ast.node(children[0])
				if base.kind == .ident && base.value_text() in ctx.imports {
					mod_alias := base.value_text()
					ctx.add_edge(ctx.current_fn_id, 'fn:${mod_alias}.${fname}', edge_kind_fn_ref,
						conf_extracted, line)
				} else if base.kind == .ident && base.value_text() == 'C' {
					if fname.starts_with('es_') {
						ctx.add_edge(ctx.current_fn_id, 'cuda:C.${fname}', edge_kind_ffi_binds,
							conf_extracted, line)
					}
				} else {
					ctx.emit_field_edge(base, fname, edge_kind_reads_field, line)
					ctx.walk_body(base)
				}
			}
		}
		.ident {
			v := node.value_text().trim_space()
			if v.len > 0 {
				ctx.fn_chk.reads[v] = true
			}
		}
		.map_init {
			if ctx.current_fn_name == 'knob_descriptors' {
				children := ctx.ast.children_of(node)
				mut i := 0
				for i < children.len {
					key_node := ctx.ast.node(children[i])
					if key_node.kind == .string_literal {
						kname := key_node.value_text().trim("'\" ")
						if kname.len > 0 {
							ctx.add_edge(ctx.current_fn_id, 'field:RuntimeConfig.${kname}',
								edge_kind_knob_desc, conf_extracted, ctx.line_of(key_node.pos))
						}
					}
					if i + 1 < children.len {
						ctx.walk_body(ctx.ast.node(children[i + 1]))
					}
					i += 2
				}
				return
			}
			for cid in ctx.ast.children_of(node) {
				ctx.walk_body(ctx.ast.node(cid))
			}
		}
		else {
			for cid in ctx.ast.children_of(node) {
				ctx.walk_body(ctx.ast.node(cid))
			}
		}
	}
}

fn (mut ctx ExtractCtx) extract_call(node &flat.Node) {
	children := ctx.ast.children_of(node)
	if children.len == 0 {
		return
	}
	callee := ctx.ast.node(children[0])
	line := ctx.line_of(node.pos)
	call_edge_kind := if ctx.is_test { edge_kind_covers_test } else { edge_kind_calls }
	match callee.kind {
		.ident {
			cname := callee.value_text().trim_space()
			if cname.len > 0 {
				ctx.fn_chk.reads[cname] = true
				ctx.add_edge(ctx.current_fn_id, 'fn:${ctx.module_name}.${cname}',
					call_edge_kind, conf_extracted, line)
			}
		}
		.selector {
			mname := callee.value_text().trim_space()
			sel_children := ctx.ast.children_of(callee)
			if sel_children.len > 0 && mname.len > 0 {
				base := ctx.ast.node(sel_children[0])
				if base.kind == .ident && base.value_text() == 'C' {
					if mname.starts_with('es_') {
						cuda_id := 'cuda:C.${mname}'
						ctx.add_node(GraphNode{
							id:      cuda_id
							kind:    node_kind_cuda_kernel
							name:    'C.${mname}'
							file:    ctx.rel_path
							line:    line
							is_test: ctx.is_test
						})
						ctx.add_edge(ctx.current_fn_id, cuda_id, edge_kind_ffi_binds,
							conf_extracted, line)
					}
				} else if base.kind == .ident && base.value_text() in ctx.imports {
					mod_alias := base.value_text()
					ctx.add_edge(ctx.current_fn_id, 'fn:${mod_alias}.${mname}', call_edge_kind,
						conf_extracted, line)
				} else if base.kind == .ident && base.value_text().len > 0
					&& base.value_text()[0].is_capital() {
					tname := base.value_text()
					ctx.add_edge(ctx.current_fn_id, 'method:*.${tname}.${mname}', call_edge_kind,
						conf_extracted, line)
				} else {
					base_type := ctx.resolve_expr_type(base)
					if base_type.len > 0 && base_type[0].is_capital() {
						ctx.add_edge(ctx.current_fn_id, 'method:*.${base_type}.${mname}',
							call_edge_kind, conf_extracted, line)
					} else {
						ctx.add_edge(ctx.current_fn_id, 'call:${mname}', call_edge_kind,
							conf_inferred, line)
					}
					ctx.walk_body(base)
				}
			}
		}
		else {
			ctx.walk_body(callee)
		}
	}
	for i := 1; i < children.len; i++ {
		arg := ctx.ast.node(children[i])
		if arg.kind == .ident {
			v := arg.value_text().trim_space()
			if v.len > 0 {
				ctx.fn_chk.reads[v] = true
			}
			if v.len > 0 && v !in ctx.local_vars && v !in ctx.imports && v != 'C'
				&& !v[0].is_capital() {
				ctx.add_edge(ctx.current_fn_id, 'ref:${ctx.module_name}.${v}', edge_kind_fn_ref,
					conf_inferred, ctx.line_of(arg.pos))
			}
		} else {
			ctx.walk_body(arg)
		}
	}
}

// extract_ui_file extracts DOM IDs from HTML and JS handler/route/DOM edges from web/admin.{html,js}.
pub fn extract_ui_file(abs_path string, rel_path string, file_sha string) FileGraph {
	content := os.read_file(abs_path) or {
		return FileGraph{
			path:     rel_path
			sha256:   file_sha
			parse_ok: false
		}
	}
	file_id := 'file:${rel_path}'
	mut nodes := [
		GraphNode{
			id:          file_id
			kind:        node_kind_file
			name:        rel_path
			module_name: 'web'
			file:        rel_path
			line:        1
		},
	]
	mut edges := []GraphEdge{}
	mut seen_nodes := map[string]bool{}
	seen_nodes[file_id] = true
	mut seen_edges := map[string]bool{}

	lines := content.split_into_lines()
	is_html := rel_path.ends_with('.html')
	mut cur_fn := file_id
	for idx, raw_line in lines {
		line_no := idx + 1
		if is_html {
			mut pos := 0
			for {
				hit := raw_line.index_after('id="', pos) or { break }
				start := hit + 4
				end := raw_line.index_after('"', start) or { break }
				dom_id := raw_line[start..end]
				if dom_id.len > 0 {
					nid := 'dom:${dom_id}'
					if nid !in seen_nodes {
						seen_nodes[nid] = true
						nodes << GraphNode{
							id:          nid
							kind:        node_kind_ui_dom
							name:        dom_id
							module_name: 'web'
							file:        rel_path
							line:        line_no
						}
					}
					ek := '${file_id}|${edge_kind_contains}|${nid}'
					if ek !in seen_edges {
						seen_edges[ek] = true
						edges << GraphEdge{
							from:       file_id
							to:         nid
							kind:       edge_kind_contains
							confidence: conf_extracted
							file:       rel_path
							line:       line_no
						}
					}
				}
				pos = end + 1
			}
		} else {
			trimmed := raw_line.trim_space()
			if trimmed.starts_with('function ') || trimmed.starts_with('async function ') {
				after := trimmed.all_after('function ').all_before('(').trim_space()
				if after.len > 0 {
					hid := 'ui_fn:${after}'
					cur_fn = hid
					if hid !in seen_nodes {
						seen_nodes[hid] = true
						nodes << GraphNode{
							id:          hid
							kind:        node_kind_ui_handler
							name:        after
							module_name: 'web'
							file:        rel_path
							line:        line_no
						}
					}
					ek := '${file_id}|${edge_kind_contains}|${hid}'
					if ek !in seen_edges {
						seen_edges[ek] = true
						edges << GraphEdge{
							from:       file_id
							to:         hid
							kind:       edge_kind_contains
							confidence: conf_extracted
							file:       rel_path
							line:       line_no
						}
					}
				}
			}
			// Bind getElementById('...') references to dom:<id>.
			for marker in ["getElementById('", 'getElementById("'] {
				q := marker[marker.len - 1]
				mut pos := 0
				for {
					hit := raw_line.index_after(marker, pos) or { break }
					start := hit + marker.len
					end := raw_line.index_after(q.ascii_str(), start) or { break }
					dom_id := raw_line[start..end]
					if dom_id.len > 0 {
						ek := '${cur_fn}|${edge_kind_reads_field}|dom:${dom_id}'
						if ek !in seen_edges {
							seen_edges[ek] = true
							edges << GraphEdge{
								from:       cur_fn
								to:         'dom:${dom_id}'
								kind:       edge_kind_reads_field
								confidence: conf_extracted
								file:       rel_path
								line:       line_no
							}
						}
					}
					pos = end + 1
				}
			}
			// Bind fetch('/v1/...' | '/api/...' | '/admin...') calls to route:<path>.
			for q in ["'", '"'] {
				for prefix in ['/v1/', '/api/', '/admin', '/health'] {
					needle := '${q}${prefix}'
					mut pos := 0
					for {
						hit := raw_line.index_after(needle, pos) or { break }
						start := hit + 1
						end := raw_line.index_after(q, start) or { break }
						route := raw_line[start..end].all_before('?')
						if is_http_route_literal(route) {
							ek := '${cur_fn}|${edge_kind_calls}|route:${route}'
							if ek !in seen_edges {
								seen_edges[ek] = true
								edges << GraphEdge{
									from:       cur_fn
									to:         'route:${route}'
									kind:       edge_kind_calls
									confidence: conf_extracted
									file:       rel_path
									line:       line_no
								}
							}
						}
						pos = end + 1
					}
				}
			}
		}
	}
	return FileGraph{
		path:        rel_path
		sha256:      file_sha
		module_name: 'web'
		is_test:     false
		parse_ok:    true
		nodes:       nodes
		edges:       edges
	}
}
