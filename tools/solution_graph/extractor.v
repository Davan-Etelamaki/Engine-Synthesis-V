module main

import checks
import model
import crypto.sha256
import os
import strings
import v.flat
import v.parser
import v.pref

struct ExtractCtx {
mut:
	chk                  checks.CheckCtx
	file_node_id         string
	import_list          []string
	nodes                []model.GraphNode
	edges                []model.GraphEdge
	seen_nodes           map[string]bool
	edge_index           map[string]int
	current_cc           int
	body_tokens          strings.Builder
	val_params           []model.ValueParamInfo
	interfaces           []model.InterfaceDecl
	type_aliases         []model.TypeAliasDecl
	embedded_field_types []string
	global_types         []string
}

fn new_parser_prefs(with_cuda bool) &pref.Preferences {
	return new_parser_prefs_with_defines(with_cuda, []string{})
}

fn new_parser_prefs_with_defines(with_cuda bool, extra_defines []string) &pref.Preferences {
	mut prefs := pref.new_preferences()
	prefs.enable_globals = true
	prefs.is_fmt = true
	if with_cuda {
		prefs.user_defines << 'cuda'
		for d in extra_defines {
			if d != 'cuda' && d !in prefs.user_defines {
				prefs.user_defines << d
			}
		}
	}
	return prefs
}

// extract_comptime_flags collects custom `<ident> ?` defines from `$if` conditions
// (including compound expressions like `$if (amd64 && sse42_crc32c ? ) || arm64_crc32c ?`)
// so Pass 1 walks optional build-flag blocks while Pass 2 walks `$else` / unset branches.
fn extract_comptime_flags(src string) []string {
	mut out := []string{}
	mut i := 0
	n := src.len
	for i + 4 < n {
		if src[i] == `$` && src[i + 1] == `i` && src[i + 2] == `f`
			&& (src[i + 3] == ` ` || src[i + 3] == `\t`) {
			mut j := i + 3
			cond_limit := if i + 512 < n { i + 512 } else { n }
			for j < cond_limit && src[j] != `{` {
				if is_comptime_ident_start(src[j]) {
					s := j
					j++
					for j < cond_limit && is_comptime_ident_char(src[j]) {
						j++
					}
					flag := src[s..j]
					mut k := j
					for k < cond_limit && (src[k] == ` ` || src[k] == `\t`) {
						k++
					}
					if k < cond_limit && src[k] == `?` && flag != 'cuda' && flag !in out {
						out << flag
					}
					j = k
					continue
				}
				j++
			}
			i = j
			continue
		}
		i++
	}
	return out
}

@[inline]
fn is_comptime_ident_start(c u8) bool {
	return (c >= `a` && c <= `z`) || (c >= `A` && c <= `Z`) || c == `_`
}

@[inline]
fn is_comptime_ident_char(c u8) bool {
	return is_comptime_ident_start(c) || (c >= `0` && c <= `9`)
}

pub fn extract_file_ast(abs_path string, rel_path string, file_sha string) model.FileGraph {
	raw := os.read_file(abs_path) or { '' }
	has_comptime := raw.contains('\$if')
	extra_defs := if has_comptime { extract_comptime_flags(raw) } else { []string{} }
	mut p := parser.Parser.new(new_parser_prefs_with_defines(true, extra_defs))
	ast := p.parse_file(abs_path)
	mut fg := extract_from_flat_ast(ast, rel_path, file_sha)
	if has_comptime {
		mut p2 := parser.Parser.new(new_parser_prefs_with_defines(false, extra_defs))
		ast2 := p2.parse_file(abs_path)
		fg2 := extract_from_flat_ast(ast2, rel_path, file_sha)
		merge_comptime_branch_graph(mut fg, fg2)
	}
	return fg
}

pub fn extract_text_ast(rel_path string, src string, file_sha string) model.FileGraph {
	has_comptime := src.contains('\$if')
	extra_defs := if has_comptime { extract_comptime_flags(src) } else { []string{} }
	mut p := parser.Parser.new(new_parser_prefs_with_defines(true, extra_defs))
	ast := p.parse_text(rel_path, src)
	mut fg := extract_from_flat_ast(ast, rel_path, file_sha)
	if has_comptime {
		mut p2 := parser.Parser.new(new_parser_prefs_with_defines(false, extra_defs))
		ast2 := p2.parse_text(rel_path, src)
		fg2 := extract_from_flat_ast(ast2, rel_path, file_sha)
		merge_comptime_branch_graph(mut fg, fg2)
	}
	return fg
}

// merge_comptime_branch_graph unions nodes/edges from the secondary ($else / !cuda) branch
// and drops unused-param / dead-store diagnostics that are live in the alternate branch.
fn merge_comptime_branch_graph(mut primary model.FileGraph, alt model.FileGraph) {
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
		seen_e[model.edge_key(e)] = true
	}
	for e in alt.edges {
		k := model.edge_key(e)
		if k !in seen_e {
			seen_e[k] = true
			primary.edges << e
		}
	}
	// A param/local is only truly unused if flagged in BOTH comptime branches.
	mut alt_defuse := map[string]bool{}
	for d in alt.diagnostics {
		if d.check_id in [checks.check_unused_param, checks.check_dead_store] {
			alt_defuse['${d.check_id}|${d.fn_id}|${d.message}'] = true
		}
	}
	mut filtered := []model.CheckDiagnostic{cap: primary.diagnostics.len}
	for d in primary.diagnostics {
		if d.check_id in [checks.check_unused_param, checks.check_dead_store] {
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
	mut seen_so := map[string]bool{}
	for so in primary.swallowed_ors {
		seen_so['${so.fn_id}|${so.callee_key}|${so.line}'] = true
	}
	for so in alt.swallowed_ors {
		k := '${so.fn_id}|${so.callee_key}|${so.line}'
		if k !in seen_so {
			seen_so[k] = true
			primary.swallowed_ors << so
		}
	}
	mut seen_if := map[string]bool{}
	for iface in primary.interfaces {
		seen_if['${iface.module_name}.${iface.name}'] = true
	}
	for iface in alt.interfaces {
		k := '${iface.module_name}.${iface.name}'
		if k !in seen_if {
			seen_if[k] = true
			primary.interfaces << iface
		}
	}
	mut seen_ta := map[string]bool{}
	for ta in primary.type_aliases {
		seen_ta['${ta.module_name}.${ta.alias_name}'] = true
	}
	for ta in alt.type_aliases {
		k := '${ta.module_name}.${ta.alias_name}'
		if k !in seen_ta {
			seen_ta[k] = true
			primary.type_aliases << ta
		}
	}
	mut seen_sp := map[string]bool{}
	for sp in primary.spawn_sites {
		seen_sp['${sp.fn_id}|${sp.line}'] = true
	}
	for sp in alt.spawn_sites {
		k := '${sp.fn_id}|${sp.line}'
		if k !in seen_sp {
			seen_sp[k] = true
			primary.spawn_sites << sp
		}
	}
	for t in alt.embedded_field_types {
		if t !in primary.embedded_field_types {
			primary.embedded_field_types << t
		}
	}
	for t in alt.global_types {
		if t !in primary.global_types {
			primary.global_types << t
		}
	}
}

fn extract_from_flat_ast(ast &flat.FlatAst, rel_path string, file_sha string) model.FileGraph {
	is_test := rel_path.ends_with('_test.v')
	file_id := 'file:${rel_path}'
	mut ctx := ExtractCtx{
		chk:          checks.CheckCtx{
			ast:         ast
			rel_path:    rel_path
			is_test:     is_test
			module_name: 'main'
		}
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
	ctx.add_node(model.GraphNode{
		id:          file_id
		kind:        model.node_kind_file
		name:        rel_path
		module_name: ctx.chk.module_name
		file:        rel_path
		line:        1
		is_test:     is_test
	})
	return model.FileGraph{
		path:                 rel_path
		sha256:               file_sha
		module_name:          ctx.chk.module_name
		imports:              ctx.import_list
		is_test:              is_test
		parse_ok:             parsed_any
		nodes:                ctx.nodes
		edges:                ctx.edges
		diagnostics:          ctx.chk.diagnostics
		val_params:           ctx.val_params
		collection_muts:      ctx.chk.collection_muts
		native_allocs:        ctx.chk.native_allocs
		swallowed_ors:        ctx.chk.swallowed_ors
		interfaces:           ctx.interfaces
		type_aliases:         ctx.type_aliases
		spawn_sites:          ctx.chk.spawn_sites
		embedded_field_types: ctx.embedded_field_types
		global_types:         ctx.global_types
		const_types:          ctx.chk.const_types
		check_timings:        ctx.chk.check_timings
	}
}

fn (mut ctx ExtractCtx) add_node(n model.GraphNode) {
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
		if confidence == model.conf_extracted && ctx.edges[idx].confidence != model.conf_extracted {
			ctx.edges[idx].confidence = model.conf_extracted
		}
		return
	}
	ctx.edge_index[k] = ctx.edges.len
	ctx.edges << model.GraphEdge{
		from:       from
		to:         to
		kind:       kind
		confidence: confidence
		line:       line
	}
}

fn (mut ctx ExtractCtx) walk_top_level(file_node &flat.Node) {
	for child_id in ctx.chk.ast.children_of(file_node) {
		child := ctx.chk.ast.node(child_id)
		if child.kind == .module_decl {
			name := child.value_text().trim_space()
			if name.len > 0 {
				ctx.chk.module_name = name
			}
		} else if child.kind == .import_decl {
			raw := child.value_text().trim_space()
			if raw.len > 0 {
				base_mod := raw.all_after_last('.')
				typed_alias := child.typ_text().trim_space()
				alias := if typed_alias.len > 0 { typed_alias } else { base_mod }
				ctx.chk.imports[alias] = raw
				ctx.chk.import_mod_names[alias] = base_mod
				if raw !in ctx.import_list {
					ctx.import_list << raw
				}
				ctx.add_edge(ctx.file_node_id, 'mod:${raw}', model.edge_kind_imports, model.conf_extracted,
					ctx.chk.line_of(child.pos))
			}
		}
	}
	for child_id in ctx.chk.ast.children_of(file_node) {
		ctx.walk_decl_container(ctx.chk.ast.node(child_id))
	}
}

fn (mut ctx ExtractCtx) walk_decl_container(node &flat.Node) {
	match node.kind {
		.struct_decl {
			ctx.extract_struct_decl(node)
		}
		.interface_decl {
			ctx.extract_interface_decl(node)
		}
		.type_decl {
			ctx.extract_type_alias_decl(node)
		}
		.global_decl {
			ctx.extract_global_decl(node)
		}
		.const_decl {
			for cid in ctx.chk.ast.children_of(node) {
				cf := ctx.chk.ast.node(cid)
				if cf.kind != .const_field {
					continue
				}
				cname := cf.value_text().trim_space()
				fch := ctx.chk.ast.children_of(cf)
				if cname.len > 0 && fch.len > 0 {
					val_node := ctx.chk.ast.node(fch[0])
					ct := ctx.chk.resolve_expr_type(val_node)
					if ct.len > 0 {
						ctx.chk.const_types[cname] = ct
					}
					ctx.extract_field_default_calls(ctx.file_node_id, val_node)
				}
			}
		}
		.fn_decl {
			ctx.extract_fn_decl(node)
		}
		.comptime_if, .block {
			for cid in ctx.chk.ast.children_of(node) {
				ctx.walk_decl_container(ctx.chk.ast.node(cid))
			}
		}
		else {}
	}
}

fn (mut ctx ExtractCtx) extract_interface_decl(node &flat.Node) {
	iname := node.value_text().trim_space()
	if iname.len == 0 {
		return
	}
	mut methods := []string{}
	mut method_rets := map[string]string{}
	for cid in ctx.chk.ast.children_of(node) {
		child := ctx.chk.ast.node(cid)
		if child.kind == .interface_field && child.op == .dot {
			mname := child.value_text().trim_space()
			if mname.len > 0 {
				methods << mname
				mret := model.strip_type_wrappers(child.typ_text())
				if mret.len > 0 && mret[0].is_capital() {
					method_rets[mname] = mret
				}
			}
		}
	}
	if methods.len > 0 {
		ctx.interfaces << model.InterfaceDecl{
			name:        iname
			module_name: ctx.chk.module_name
			methods:     methods
			method_rets: method_rets
			file:        ctx.chk.rel_path
			line:        ctx.chk.line_of(node.pos)
		}
	}
}

fn (mut ctx ExtractCtx) extract_type_alias_decl(node &flat.Node) {
	if ctx.chk.ast.children_of(node).len > 0 {
		return
	}
	alias_name := node.value_text().trim_space()
	if alias_name.len == 0 || !alias_name[0].is_capital() {
		return
	}
	raw_tgt := node.typ_text().trim_space()
	if raw_tgt.len == 0 || raw_tgt.starts_with('fn') || raw_tgt.contains(' ') {
		return
	}
	mut clean_tgt := raw_tgt
	for clean_tgt.starts_with('&') || clean_tgt.starts_with('*') || clean_tgt.starts_with('?') {
		clean_tgt = clean_tgt[1..]
	}
	if dot := clean_tgt.last_index('.') {
		tmod := clean_tgt[..dot]
		ttype := model.strip_type_wrappers(clean_tgt[dot + 1..])
		if tmod.len > 0 && ttype.len > 0 && ttype[0].is_capital() {
			ctx.type_aliases << model.TypeAliasDecl{
				alias_name:  alias_name
				module_name: ctx.chk.module_name
				target_mod:  tmod
				target_type: ttype
				is_pub:      node.op == .arrow
			}
		}
	}
}

fn (mut ctx ExtractCtx) extract_global_decl(node &flat.Node) {
	t := model.strip_type_wrappers(node.typ_text())
	if t.len > 0 && t[0].is_capital() && t !in ctx.global_types {
		ctx.global_types << t
	}
	for cid in ctx.chk.ast.children_of(node) {
		child := ctx.chk.ast.node(cid)
		ct := model.strip_type_wrappers(child.typ_text())
		if ct.len > 0 && ct[0].is_capital() && ct !in ctx.global_types {
			ctx.global_types << ct
		}
		if child.kind == .struct_init {
			st := model.strip_type_wrappers(child.value_text())
			if st.len > 0 && st[0].is_capital() && st !in ctx.global_types {
				ctx.global_types << st
			}
		}
		ctx.extract_global_decl(child)
	}
}

fn (mut ctx ExtractCtx) extract_field_default_calls(struct_id string, node &flat.Node) {
	if node.kind == .struct_init {
		sname := model.strip_type_wrappers(node.value_text())
		if sname.len > 0 && sname[0].is_capital() {
			ctx.add_edge(struct_id, 'iface_reg:${sname}', model.edge_kind_fn_ref,
				model.conf_inferred, ctx.chk.line_of(node.pos))
		}
	} else if node.kind == .call {
		ch := ctx.chk.ast.children_of(node)
		if ch.len > 0 {
			callee := ctx.chk.ast.node(ch[0])
			line := ctx.chk.line_of(node.pos)
			if callee.kind == .ident {
				cname := callee.value_text().trim_space()
				if cname.len > 0 {
					ctx.add_edge(struct_id, 'fn:${ctx.chk.module_name}.${cname}', model.edge_kind_calls,
						model.conf_extracted, line)
				}
			} else if callee.kind == .selector {
				mname := callee.value_text().trim_space()
				sch := ctx.chk.ast.children_of(callee)
				if sch.len > 0 && mname.len > 0 {
					base := ctx.chk.ast.node(sch[0])
					if base.kind == .ident && base.value_text() in ctx.chk.imports {
						mod_name := ctx.chk.import_mod_names[base.value_text()] or {
							base.value_text()
						}
						ctx.add_edge(struct_id, 'fn:${mod_name}.${mname}',
							model.edge_kind_calls, model.conf_extracted, line)
					} else if base.kind == .ident && base.value_text().len > 0
						&& base.value_text()[0].is_capital() {
						ctx.add_edge(struct_id, 'method:*.${base.value_text()}.${mname}',
							model.edge_kind_calls, model.conf_extracted, line)
					}
				}
			}
		}
	}
	for cid in ctx.chk.ast.children_of(node) {
		ctx.extract_field_default_calls(struct_id, ctx.chk.ast.node(cid))
	}
}

fn (mut ctx ExtractCtx) extract_struct_decl(node &flat.Node) {
	sname := node.value_text().trim_space()
	if sname.len == 0 {
		return
	}
	line := ctx.chk.line_of(node.pos)
	struct_id := 'struct:${ctx.chk.module_name}.${sname}'
	ctx.add_node(model.GraphNode{
		id:          struct_id
		kind:        model.node_kind_struct
		name:        sname
		module_name: ctx.chk.module_name
		file:        ctx.chk.rel_path
		line:        line
		is_pub:      node.op == .arrow
		is_test:     ctx.chk.is_test
	})
	ctx.add_edge(ctx.file_node_id, struct_id, model.edge_kind_contains, model.conf_extracted, line)
	for cid in ctx.chk.ast.children_of(node) {
		child := ctx.chk.ast.node(cid)
		if child.kind != .field_decl {
			continue
		}
		fname := child.value_text().trim_space()
		if fname.len == 0 {
			continue
		}
		fline := ctx.chk.line_of(child.pos)
		field_id := 'field:${sname}.${fname}'
		raw_ft := child.typ_text()
		stripped_ft := model.strip_type_wrappers(raw_ft)
		if stripped_ft.len > 0 && stripped_ft[0].is_capital() && stripped_ft != sname
			&& stripped_ft !in ctx.embedded_field_types {
			ctx.embedded_field_types << stripped_ft
		}
		ctx.add_node(model.GraphNode{
			id:          field_id
			kind:        model.node_kind_field
			name:        fname
			module_name: ctx.chk.module_name
			receiver:    sname
			type_name:   raw_ft
			file:        ctx.chk.rel_path
			line:        fline
			is_pub:      node.op == .arrow
			is_test:     ctx.chk.is_test
		})
		ctx.add_edge(struct_id, field_id, model.edge_kind_contains, model.conf_extracted, fline)
		for dcid in ctx.chk.ast.children_of(child) {
			ctx.extract_field_default_calls(struct_id, ctx.chk.ast.node(dcid))
		}
	}
}

fn (mut ctx ExtractCtx) extract_fn_decl(node &flat.Node) {
	raw_val := node.value_text().trim_space()
	if raw_val.len == 0 {
		return
	}
	is_method := raw_val.contains('.')
	receiver := if is_method { model.strip_type_wrappers(raw_val.all_before_last('.')) } else { '' }
	fn_name := if is_method { raw_val.all_after_last('.') } else { raw_val }
	is_pub := node.op == .arrow
	line := ctx.chk.line_of(node.pos)
	is_test_fn := ctx.chk.is_test && fn_name.starts_with('test_')

	fn_id := if is_test_fn {
		'test:${ctx.chk.rel_path}:${fn_name}'
	} else if is_method {
		'method:${ctx.chk.module_name}.${receiver}.${fn_name}'
	} else {
		'fn:${ctx.chk.module_name}.${fn_name}'
	}
	kind := if is_test_fn {
		model.node_kind_test_fn
	} else if is_method {
		model.node_kind_method
	} else {
		model.node_kind_fn
	}

	prev_fn_id := ctx.chk.current_fn_id
	prev_fn_name := ctx.chk.current_fn_name
	prev_is_method := ctx.chk.current_is_method
	prev_receiver := ctx.chk.current_receiver
	prev_cc := ctx.current_cc
	prev_end_line := ctx.chk.current_end_line
	prev_locals := ctx.chk.local_types.clone()
	prev_vars := ctx.chk.local_vars.clone()
	prev_chk := ctx.chk.fn_chk
	mut_start := ctx.chk.collection_muts.len
	spawn_start := ctx.chk.spawn_sites.len

	ctx.chk.current_fn_id = fn_id
	ctx.chk.current_fn_name = fn_name
	ctx.chk.current_is_method = is_method
	ctx.chk.current_receiver = receiver
	ctx.current_cc = 1
	ctx.chk.current_end_line = line
	ctx.body_tokens = strings.new_builder(256)
	ctx.chk.local_types = map[string]string{}
	ctx.chk.local_vars = map[string]bool{}
	ctx.chk.fn_chk = checks.FnCheckState{
		in_cache_fn:              checks.is_cache_store_fn(fn_name)
		early_exit_capped_fields: map[string]bool{}
		post_bounded_fields:      map[string]bool{}
		local_struct_vars:        map[string]string{}
		cleared_local_structs:    map[string]bool{}
		params:                   map[string]int{}
		param_types:              map[string]string{}
		local_defs:               map[string]int{}
		reads:                    map[string]bool{}
	}

	children := ctx.chk.ast.children_of(node)
	ctx.chk.check_block_unreachable(children)
	for cid in children {
		child := ctx.chk.ast.node(cid)
		if child.kind == .param {
			pname := child.value_text().trim_space()
			raw_type := child.typ_text().trim_space()
			ptype := model.strip_type_wrappers(raw_type)
			if pname.len > 0 {
				ctx.chk.local_vars[pname] = true
				if ptype.len > 0 {
					ctx.chk.local_types[pname] = ptype
				}
				if !child.is_mut && child.op != .dot {
					ctx.chk.fn_chk.params[pname] = ctx.chk.line_of(child.pos)
					if !raw_type.starts_with('&') && !raw_type.starts_with('[]')
						&& !raw_type.starts_with('map[') && ptype.len > 0 && ptype[0].is_capital() {
						ctx.val_params << model.ValueParamInfo{
							fn_id:       fn_id
							param_name:  pname
							struct_name: ptype
							line:        ctx.chk.line_of(child.pos)
						}
					}
				}
			}
		} else {
			ctx.walk_body(child)
		}
	}
	ctx.chk.finalize_fn_def_use_checks()
	ctx.chk.finalize_fn_cache_zero_limit_check()
	ctx.chk.finalize_fn_collection_checks(mut_start)
	ctx.chk.finalize_fn_spawn_checks(spawn_start)

	body_str := ctx.body_tokens.str()
	body_hash := if body_str.len >= 32 { sha256.hexhash(body_str)[..16] } else { '' }

	ret_type := node.typ_text().trim_space()
	fn_end_line := if ctx.chk.current_end_line >= line { ctx.chk.current_end_line } else { line }
	ctx.add_node(model.GraphNode{
		id:             fn_id
		kind:           kind
		name:           fn_name
		module_name:    ctx.chk.module_name
		receiver:       receiver
		type_name:      ret_type
		file:           ctx.chk.rel_path
		line:           line
		end_line:       fn_end_line
		is_pub:         is_pub
		is_test:        ctx.chk.is_test
		returns_result: ret_type.starts_with('!')
		returns_option: ret_type.starts_with('?')
		cc:             ctx.current_cc
		body_hash:      body_hash
	})
	ctx.add_edge(ctx.file_node_id, fn_id, model.edge_kind_contains, model.conf_extracted, line)
	if is_method && receiver.len > 0 {
		ctx.add_edge('struct:${ctx.chk.module_name}.${receiver}', fn_id, model.edge_kind_method,
			model.conf_extracted, line)
	}

	ctx.chk.current_fn_id = prev_fn_id
	ctx.chk.current_fn_name = prev_fn_name
	ctx.chk.current_is_method = prev_is_method
	ctx.chk.current_receiver = prev_receiver
	ctx.current_cc = prev_cc
	ctx.chk.current_end_line = prev_end_line
	ctx.chk.local_types = prev_locals
	ctx.chk.local_vars = prev_vars
	ctx.chk.fn_chk = prev_chk
}

fn (mut ctx ExtractCtx) emit_field_edge(base_node &flat.Node, field_name string, kind string, line int) {
	if field_name.len == 0 {
		return
	}
	base_type := ctx.chk.resolve_expr_type(base_node)
	if base_type.len > 0 && base_type[0].is_capital() {
		ctx.add_edge(ctx.chk.current_fn_id, 'field:${base_type}.${field_name}', kind,
			model.conf_extracted, line)
	} else {
		ctx.add_edge(ctx.chk.current_fn_id, 'field:*.${field_name}', kind, model.conf_inferred, line)
	}
}

fn is_http_route_literal(s string) bool {
	if s.len < 2 || !s.starts_with('/') || s.contains(' ') || s.contains('\n') {
		return false
	}
	return s.starts_with('/v1/') || s.starts_with('/api/') || s.starts_with('/admin')
		|| s.starts_with('/sdapi/') || s == '/health' || s == '/metrics' || s == '/models'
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
	ctx.chk.run_node_checks(node)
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
			val := node.value_text().trim('\'"` ')
			if is_http_route_literal(val) && !ctx.chk.is_test {
				route_id := 'route:${val}'
				line := ctx.chk.line_of(node.pos)
				ctx.add_node(model.GraphNode{
					id:          route_id
					kind:        model.node_kind_http_route
					name:        val
					module_name: ctx.chk.module_name
					file:        ctx.chk.rel_path
					line:        line
				})
				ctx.add_edge(ctx.chk.current_fn_id, route_id, model.edge_kind_handles_route,
					model.conf_extracted, line)
			}
		}
		.decl_assign {
			children := ctx.chk.ast.children_of(node)
			if children.len == 2 {
				lhs := ctx.chk.ast.node(children[0])
				rhs := ctx.chk.ast.node(children[1])
				if lhs.kind == .ident {
					vname := lhs.value_text()
					ctx.chk.local_vars[vname] = true
					if vname != '_' {
						ctx.chk.fn_chk.local_defs[vname] = ctx.chk.line_of(lhs.pos)
					}
					inferred := ctx.chk.resolve_expr_type(rhs)
					if inferred.len > 0 {
						ctx.chk.local_types[vname] = inferred
						if inferred[0].is_capital() {
							ctx.chk.fn_chk.local_struct_vars[vname] = inferred
						}
					}
					if vname.contains('worker') || vname == 'threads' || vname == 'n_jobs' {
						ctx.chk.fn_chk.fn_has_worker_clamp = true
					}
				}
				ctx.walk_body(rhs)
				return
			}
			for ci, cid in children {
				c := ctx.chk.ast.node(cid)
				if ci < children.len - 1 && c.kind == .ident {
					ctx.chk.local_vars[c.value_text()] = true
				} else {
					ctx.walk_body(c)
				}
			}
		}
		.for_stmt {
			prev_sem := ctx.chk.fn_chk.sem_acq_in_loop_depth
			ctx.chk.fn_chk.loop_depth++
			fch := ctx.chk.ast.children_of(node)
			mut is_cap_loop := false
			for hi := 0; hi + 1 < fch.len; hi++ {
				if checks.is_capacity_bound_guard(ctx.chk.ast, ctx.chk.ast.node(fch[hi])) {
					is_cap_loop = true
					break
				}
			}
			if is_cap_loop {
				for hi := 0; hi + 1 < fch.len; hi++ {
					ctx.walk_body(ctx.chk.ast.node(fch[hi]))
				}
				ctx.chk.fn_chk.cap_guard_depth++
				ctx.walk_body(ctx.chk.ast.node(fch[fch.len - 1]))
				ctx.chk.fn_chk.cap_guard_depth--
			} else {
				for cid in fch {
					ctx.walk_body(ctx.chk.ast.node(cid))
				}
			}
			ctx.chk.fn_chk.loop_depth--
			if ctx.chk.fn_chk.sem_acq_in_loop_depth > ctx.chk.fn_chk.loop_depth {
				ctx.chk.fn_chk.sem_acq_in_loop_depth = prev_sem
			}
		}
		.for_in_stmt {
			prev_sem := ctx.chk.fn_chk.sem_acq_in_loop_depth
			ctx.chk.fn_chk.loop_depth++
			children := ctx.chk.ast.children_of(node)
			hdr := node.value_text().int()
			iter_idx := if hdr >= 2 && hdr <= children.len { hdr - 1 } else { -1 }
			if hdr == 3 && children.len >= 3 {
				val_id := if int(children[1]) >= 0 && ctx.chk.ast.node(children[1]).kind == .ident {
					children[1]
				} else {
					children[0]
				}
				if int(val_id) >= 0 && int(children[2]) >= 0 {
					val_n := ctx.chk.ast.node(val_id)
					if val_n.kind == .ident {
						iter_t := ctx.chk.resolve_expr_type(ctx.chk.ast.node(children[2]))
						if iter_t.len > 0 {
							ctx.chk.local_types[val_n.value_text()] = '@elem:${iter_t}'
						}
					}
				}
			}
			for ci, cid in children {
				c := ctx.chk.ast.node(cid)
				if iter_idx >= 0 {
					if ci < iter_idx && c.kind == .ident {
						ctx.chk.local_vars[c.value_text()] = true
					} else {
						ctx.walk_body(c)
					}
				} else {
					if ci == 0 && c.kind == .ident {
						ctx.chk.local_vars[c.value_text()] = true
					} else {
						ctx.walk_body(c)
					}
				}
			}
			ctx.chk.fn_chk.loop_depth--
			if ctx.chk.fn_chk.sem_acq_in_loop_depth > ctx.chk.fn_chk.loop_depth {
				ctx.chk.fn_chk.sem_acq_in_loop_depth = prev_sem
			}
		}
		.defer_stmt {
			ctx.chk.fn_chk.defer_depth++
			for cid in ctx.chk.ast.children_of(node) {
				ctx.walk_body(ctx.chk.ast.node(cid))
			}
			ctx.chk.fn_chk.defer_depth--
		}
		.or_expr {
			children := ctx.chk.ast.children_of(node)
			if node.value == '!' {
				ctx.chk.fn_chk.propagate_depth++
				if children.len >= 1 {
					ctx.walk_body(ctx.chk.ast.node(children[0]))
				}
				ctx.chk.fn_chk.propagate_depth--
				for ci := 1; ci < children.len; ci++ {
					ctx.walk_body(ctx.chk.ast.node(children[ci]))
				}
			} else {
				if children.len >= 1 {
					ctx.walk_body(ctx.chk.ast.node(children[0]))
				}
				if children.len >= 2 {
					ctx.chk.fn_chk.or_block_depth++
					ctx.walk_body(ctx.chk.ast.node(children[1]))
					ctx.chk.fn_chk.or_block_depth--
				}
			}
		}
		.return_stmt {
			children := ctx.chk.ast.children_of(node)
			mut is_err_ret := false
			if children.len == 1 {
				rc := ctx.chk.ast.node(children[0])
				if rc.kind == .call && checks.extract_callee_short_name(ctx.chk.ast, rc) == 'error' {
					is_err_ret = true
				}
			}
			if is_err_ret {
				ctx.chk.fn_chk.cold_abort_depth++
				for cid in children {
					ctx.walk_body(ctx.chk.ast.node(cid))
				}
				ctx.chk.fn_chk.cold_abort_depth--
				return
			}
			for cid in children {
				ctx.walk_body(ctx.chk.ast.node(cid))
			}
		}
		.if_expr {
			children := ctx.chk.ast.children_of(node)
			if children.len >= 2 {
				cond := ctx.chk.ast.node(children[0])
				is_cap_guard := checks.is_capacity_bound_guard(ctx.chk.ast, cond)
				then_blk := ctx.chk.ast.node(children[1])
				if checks.block_has_terminator(ctx.chk.ast, then_blk) {
					capped := checks.extract_capacity_early_exit_fields(ctx.chk.ast, cond)
					for cf in capped {
						ctx.chk.fn_chk.early_exit_capped_fields['*.${cf}'] = true
					}
				}
				if ctx.chk.fn_chk.in_cache_fn {
					kind, lname := checks.inspect_limit_condition(ctx.chk.ast, cond)
					if kind == 'nonpos' && checks.block_has_return(ctx.chk.ast, then_blk) {
						ctx.chk.fn_chk.has_zero_limit_early_return = true
					} else if kind == 'pos'
						&& !checks.is_default_cap_fallback_if(ctx.chk.ast, then_blk, children, lname) {
						if ctx.chk.fn_chk.pos_limit_guard_line == 0 {
							ctx.chk.fn_chk.pos_limit_guard_line = ctx.chk.line_of(node.pos)
							ctx.chk.fn_chk.pos_limit_guard_name = lname
						}
						ctx.walk_body(cond)
						ctx.chk.fn_chk.pos_limit_depth++
						if is_cap_guard {
							ctx.chk.fn_chk.cap_guard_depth++
						}
						ctx.walk_body(then_blk)
						if is_cap_guard {
							ctx.chk.fn_chk.cap_guard_depth--
						}
						ctx.chk.fn_chk.pos_limit_depth--
						for ci := 2; ci < children.len; ci++ {
							ctx.walk_body(ctx.chk.ast.node(children[ci]))
						}
						return
					}
				}
				if is_cap_guard {
					ctx.walk_body(cond)
					ctx.chk.fn_chk.cap_guard_depth++
					ctx.walk_body(then_blk)
					ctx.chk.fn_chk.cap_guard_depth--
					for ci := 2; ci < children.len; ci++ {
						ctx.walk_body(ctx.chk.ast.node(children[ci]))
					}
					return
				}
				if checks.is_cold_diag_cond(ctx.chk.ast, cond) {
					ctx.walk_body(cond)
					ctx.chk.fn_chk.cold_abort_depth++
					ctx.walk_body(then_blk)
					ctx.chk.fn_chk.cold_abort_depth--
					for ci := 2; ci < children.len; ci++ {
						ctx.walk_body(ctx.chk.ast.node(children[ci]))
					}
					return
				}
			}
			for cid in children {
				ctx.walk_body(ctx.chk.ast.node(cid))
			}
		}
		.infix {
			if node.op == .arrow && ctx.chk.fn_chk.loop_depth > 0 {
				ctx.chk.fn_chk.sem_acq_in_loop_depth = ctx.chk.fn_chk.loop_depth
			}
			ctx.chk.record_memory_infix_node(node)
			for cid in ctx.chk.ast.children_of(node) {
				ctx.walk_body(ctx.chk.ast.node(cid))
			}
		}
		.index_assign {
			ctx.chk.record_memory_index_assign_node(node)
			children := ctx.chk.ast.children_of(node)
			if ctx.chk.current_fn_name == 'knob_descriptors' && children.len >= 2 {
				lhs := ctx.chk.ast.node(children[0])
				if lhs.kind == .index {
					idx_children := ctx.chk.ast.children_of(lhs)
					if idx_children.len >= 2 {
						key_node := ctx.chk.ast.node(idx_children[1])
						if key_node.kind == .string_literal {
							kname := key_node.value_text().trim('\'" ')
							if kname.len > 0 {
								ctx.add_edge(ctx.chk.current_fn_id, 'field:RuntimeConfig.${kname}',
									model.edge_kind_knob_desc, model.conf_extracted, ctx.chk.line_of(key_node.pos))
							}
						}
					}
				}
			}
			for cid in children {
				ctx.walk_body(ctx.chk.ast.node(cid))
			}
		}
		.selector_assign {
			children := ctx.chk.ast.children_of(node)
			if children.len >= 1 {
				lhs := ctx.chk.ast.node(children[0])
				if lhs.kind == .selector {
					sel_children := ctx.chk.ast.children_of(lhs)
					fname := lhs.value_text().trim_space()
					line := ctx.chk.line_of(lhs.pos)
					if sel_children.len > 0 {
						base := ctx.chk.ast.node(sel_children[0])
						ctx.emit_field_edge(base, fname, model.edge_kind_writes_field, line)
						if node.op != .assign {
							ctx.emit_field_edge(base, fname, model.edge_kind_reads_field, line)
						} else if children.len >= 2 {
							ctx.chk.record_memory_selector_assign_node(lhs, ctx.chk.ast.node(children[1]),
								node.op, line)
						}
						if base.kind == .ident {
							ctx.chk.fn_chk.reads[base.value_text()] = true
						} else {
							ctx.walk_body(base)
						}
					}
				} else {
					ctx.walk_body(lhs)
				}
			}
			for i := 1; i < children.len; i++ {
				rhs := ctx.chk.ast.node(children[i])
				ctx.emit_fn_value_refs(rhs)
				ctx.walk_body(rhs)
			}
		}
		.assign {
			children := ctx.chk.ast.children_of(node)
			if children.len >= 2 {
				lhs := ctx.chk.ast.node(children[0])
				if lhs.kind == .ident && node.op != .assign {
					ctx.chk.fn_chk.reads[lhs.value_text()] = true
				} else if lhs.kind == .selector {
					sel_children := ctx.chk.ast.children_of(lhs)
					fname := lhs.value_text().trim_space()
					line := ctx.chk.line_of(lhs.pos)
					if sel_children.len > 0 {
						base := ctx.chk.ast.node(sel_children[0])
						ctx.emit_field_edge(base, fname, model.edge_kind_writes_field, line)
						if node.op == .assign {
							ctx.chk.record_memory_selector_assign_node(lhs, ctx.chk.ast.node(children[1]),
								node.op, line)
						}
						if base.kind == .ident {
							ctx.chk.fn_chk.reads[base.value_text()] = true
						} else {
							ctx.walk_body(base)
						}
					}
				} else if lhs.kind != .ident {
					ctx.walk_body(lhs)
				}
				for i := 1; i < children.len; i++ {
					rhs := ctx.chk.ast.node(children[i])
					ctx.emit_fn_value_refs(rhs)
					ctx.walk_body(rhs)
				}
				return
			}
			for cid in children {
				ctx.walk_body(ctx.chk.ast.node(cid))
			}
		}
		.struct_init {
			sname := model.strip_type_wrappers(node.value_text())
			if sname.len > 0 && sname[0].is_capital() && ctx.chk.current_fn_id.len > 0 {
				ctx.add_edge(ctx.chk.current_fn_id, 'iface_reg:${sname}', model.edge_kind_fn_ref,
					model.conf_inferred, ctx.chk.line_of(node.pos))
			}
			for cid in ctx.chk.ast.children_of(node) {
				child := ctx.chk.ast.node(cid)
				if child.kind == .field_init {
					fname := child.value_text().trim_space()
					fline := ctx.chk.line_of(child.pos)
					if sname.len > 0 && fname.len > 0 {
						ctx.add_edge(ctx.chk.current_fn_id, 'field:${sname}.${fname}',
							model.edge_kind_writes_field, model.conf_extracted, fline)
					}
					for vcid in ctx.chk.ast.children_of(child) {
						vnode := ctx.chk.ast.node(vcid)
						ctx.emit_fn_value_refs(vnode)
						if vnode.kind == .ident {
							v := vnode.value_text().trim_space()
							if v.len > 0 {
								ctx.chk.fn_chk.reads[v] = true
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
			ctx.chk.record_memory_call_node(node)
			ctx.extract_call(node)
		}
		.selector {
			fname := node.value_text().trim_space()
			line := ctx.chk.line_of(node.pos)
			children := ctx.chk.ast.children_of(node)
			if children.len > 0 {
				base := ctx.chk.ast.node(children[0])
				if base.kind == .ident && base.value_text() in ctx.chk.imports {
					mod_alias := base.value_text()
					mod_name := ctx.chk.import_mod_names[mod_alias] or { mod_alias }
					ctx.add_edge(ctx.chk.current_fn_id, 'fn:${mod_name}.${fname}', model.edge_kind_fn_ref,
						model.conf_extracted, line)
				} else if base.kind == .ident && base.value_text() == 'C' {
					if fname.starts_with('es_') {
						ctx.add_edge(ctx.chk.current_fn_id, 'cuda:C.${fname}', model.edge_kind_ffi_binds,
							model.conf_extracted, line)
					}
				} else {
					ctx.emit_field_edge(base, fname, model.edge_kind_reads_field, line)
					ctx.walk_body(base)
				}
			}
		}
		.ident {
			v := node.value_text().trim_space()
			if v.len > 0 {
				ctx.chk.fn_chk.reads[v] = true
			}
		}
		.map_init {
			if ctx.chk.current_fn_name == 'knob_descriptors' {
				children := ctx.chk.ast.children_of(node)
				mut i := 0
				for i < children.len {
					key_node := ctx.chk.ast.node(children[i])
					if key_node.kind == .string_literal {
						kname := key_node.value_text().trim('\'" ')
						if kname.len > 0 {
							ctx.add_edge(ctx.chk.current_fn_id, 'field:RuntimeConfig.${kname}',
								model.edge_kind_knob_desc, model.conf_extracted, ctx.chk.line_of(key_node.pos))
						}
					}
					if i + 1 < children.len {
						ctx.walk_body(ctx.chk.ast.node(children[i + 1]))
					}
					i += 2
				}
				return
			}
			for cid in ctx.chk.ast.children_of(node) {
				ctx.walk_body(ctx.chk.ast.node(cid))
			}
		}
		else {
			for cid in ctx.chk.ast.children_of(node) {
				ctx.walk_body(ctx.chk.ast.node(cid))
			}
		}
	}
}

fn (mut ctx ExtractCtx) extract_call(node &flat.Node) {
	children := ctx.chk.ast.children_of(node)
	if children.len == 0 {
		return
	}
	callee := ctx.chk.ast.node(children[0])
	line := ctx.chk.line_of(node.pos)
	call_edge_kind := if ctx.chk.is_test { model.edge_kind_covers_test } else { model.edge_kind_calls }
	cname_short := checks.extract_callee_short_name(ctx.chk.ast, node)
	is_cold_call := cname_short in ['panic', 'eprintln', 'error']
	if is_cold_call {
		ctx.chk.fn_chk.cold_abort_depth++
	}
	if cname_short == 'wait' && callee.kind == .selector {
		ctx.chk.fn_chk.fn_has_threads_wait = true
	}
	if checks.is_cleanup_helper_name(cname_short) || cname_short in ['clear', 'reset', 'close'] {
		if callee.kind == .selector {
			sch := ctx.chk.ast.children_of(callee)
			if sch.len > 0 {
				base := ctx.chk.ast.node(sch[0])
				if base.kind == .ident {
					if stype := ctx.chk.fn_chk.local_struct_vars[base.value_text().trim_space()] {
						ctx.chk.fn_chk.cleared_local_structs[stype] = true
					}
				}
			}
		}
		for i := 1; i < children.len; i++ {
			arg := ctx.chk.ast.node(children[i])
			if arg.kind == .ident {
				if stype := ctx.chk.fn_chk.local_struct_vars[arg.value_text().trim_space()] {
					ctx.chk.fn_chk.cleared_local_structs[stype] = true
				}
			}
		}
	}
	defer {
		if is_cold_call {
			ctx.chk.fn_chk.cold_abort_depth--
		}
	}
	match callee.kind {
		.ident {
			cname := callee.value_text().trim_space()
			if cname.len > 0 {
				ctx.chk.fn_chk.reads[cname] = true
				ctx.add_edge(ctx.chk.current_fn_id, 'fn:${ctx.chk.module_name}.${cname}',
					call_edge_kind, model.conf_extracted, line)
			}
		}
		.selector {
			mname := callee.value_text().trim_space()
			sel_children := ctx.chk.ast.children_of(callee)
			if sel_children.len > 0 && mname.len > 0 {
				base := ctx.chk.ast.node(sel_children[0])
				if base.kind == .ident && base.value_text() == 'C' {
					if mname.starts_with('es_') {
						cuda_id := 'cuda:C.${mname}'
						ctx.add_node(model.GraphNode{
							id:      cuda_id
							kind:    model.node_kind_cuda_kernel
							name:    'C.${mname}'
							file:    ctx.chk.rel_path
							line:    line
							is_test: ctx.chk.is_test
						})
						ctx.add_edge(ctx.chk.current_fn_id, cuda_id, model.edge_kind_ffi_binds,
							model.conf_extracted, line)
					}
				} else if base.kind == .ident && base.value_text() in ctx.chk.imports {
					mod_alias := base.value_text()
					mod_name := ctx.chk.import_mod_names[mod_alias] or { mod_alias }
					ctx.add_edge(ctx.chk.current_fn_id, 'fn:${mod_name}.${mname}', call_edge_kind,
						model.conf_extracted, line)
				} else if base.kind == .ident && base.value_text().len > 0
					&& base.value_text()[0].is_capital() {
					tname := base.value_text()
					ctx.add_edge(ctx.chk.current_fn_id, 'method:*.${tname}.${mname}', call_edge_kind,
						model.conf_extracted, line)
				} else {
					base_type := ctx.chk.resolve_expr_type(base)
					if base_type.starts_with('@') {
						ctx.add_edge(ctx.chk.current_fn_id, 'method_sym:${base_type}|${mname}',
							call_edge_kind, model.conf_extracted, line)
					} else if base_type.len > 0 && base_type[0].is_capital() {
						ctx.add_edge(ctx.chk.current_fn_id, 'method:*.${base_type}.${mname}',
							call_edge_kind, model.conf_extracted, line)
					} else {
						ctx.add_edge(ctx.chk.current_fn_id, 'call:${mname}', call_edge_kind,
							model.conf_inferred, line)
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
		arg := ctx.chk.ast.node(children[i])
		if arg.kind == .struct_init {
			sname := model.strip_type_wrappers(arg.value_text())
			if sname.len > 0 && sname[0].is_capital() {
				ctx.add_edge(ctx.chk.current_fn_id, 'iface_reg:${sname}', model.edge_kind_fn_ref,
					model.conf_inferred, ctx.chk.line_of(arg.pos))
			}
		}
		ctx.emit_fn_value_refs(arg)
		if arg.kind == .ident {
			v := arg.value_text().trim_space()
			if v.len > 0 {
				ctx.chk.fn_chk.reads[v] = true
			}
		} else {
			ctx.walk_body(arg)
		}
	}
}

// emit_fn_value_refs emits edge_kind_fn_ref for non-local lowercase function identifiers
// used as values in RHS assignments, struct fields, call args, or if/else value branches.
fn (mut ctx ExtractCtx) emit_fn_value_refs(node &flat.Node) {
	match node.kind {
		.ident {
			v := node.value_text().trim_space()
			if v.len > 0 && v !in ctx.chk.local_vars && v !in ctx.chk.imports && v != 'C'
				&& !v[0].is_capital() {
				ctx.add_edge(ctx.chk.current_fn_id, 'ref:${ctx.chk.module_name}.${v}', model.edge_kind_fn_ref,
					model.conf_inferred, ctx.chk.line_of(node.pos))
			}
		}
		.if_expr {
			ch := ctx.chk.ast.children_of(node)
			for i := 1; i < ch.len; i++ {
				ctx.emit_fn_value_refs(ctx.chk.ast.node(ch[i]))
			}
		}
		.block {
			ch := ctx.chk.ast.children_of(node)
			if ch.len > 0 {
				ctx.emit_fn_value_refs(ctx.chk.ast.node(ch[ch.len - 1]))
			}
		}
		.expr_stmt {
			ch := ctx.chk.ast.children_of(node)
			if ch.len > 0 {
				ctx.emit_fn_value_refs(ctx.chk.ast.node(ch[0]))
			}
		}
		else {}
	}
}
