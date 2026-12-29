// Scope: Extended query-time analyses for es-solution-graph: strict member-seeded
// resolution (exit codes 3/4 with via_file:via_lines), suppression-site audits,
// AST branch-guards extraction, C/CUDA header include_report, JSONL fixits with
// expect guards, non-AST basename token refgraph, and personalized PageRank.
module main

import checks
import model
import os
import v.flat
import v.parser

fn format_via_lines(n model.GraphNode) string {
	if n.line <= 0 {
		return '1'
	}
	if n.end_line > n.line {
		return '${n.line}-${n.end_line}'
	}
	return '${n.line}'
}

// resolve_seed_strict resolves exact IDs, file paths, owner.member seeds, or
// symbol names with via_file:via_lines metadata and explicit exit codes (0/3/4).
pub fn resolve_seed_strict(idx &model.GraphIndex, query string) model.SeedResolution {
	q := query.trim_space()
	if q.len == 0 {
		return model.SeedResolution{
			query:   query
			exit_rc: model.exit_seed_not_found
			detail:  'empty seed query'
		}
	}
	if n := idx.nodes[q] {
		return model.SeedResolution{
			query:   q
			matches: [
				model.SeedMatch{
					node_id:   n.id
					via_file:  n.file
					via_lines: format_via_lines(n)
					reason:    'exact_id'
				},
			]
			exit_rc: 0
			detail:  'exact node match'
		}
	}
	if list := idx.file_nodes[q] {
		if list.len > 0 {
			mut ms := []model.SeedMatch{cap: list.len}
			for nid in list {
				if n := idx.nodes[nid] {
					ms << model.SeedMatch{
						node_id:   n.id
						via_file:  n.file
						via_lines: format_via_lines(n)
						reason:    'file_member'
					}
				}
			}
			ms.sort(a.node_id < b.node_id)
			return model.SeedResolution{
				query:   q
				matches: ms
				exit_rc: 0
				detail:  'file seed (${ms.len} member nodes)'
			}
		}
	}
	ids := resolve_query_nodes(idx, q)
	if ids.len == 0 {
		return model.SeedResolution{
			query:   q
			exit_rc: model.exit_seed_not_found
			detail:  'no graph node matched seed "${q}"'
		}
	}
	mut ms := []model.SeedMatch{cap: ids.len}
	for nid in ids {
		if n := idx.nodes[nid] {
			reason := if q.contains('.') { 'member_seed' } else { 'symbol_name' }
			ms << model.SeedMatch{
				node_id:   n.id
				via_file:  n.file
				via_lines: format_via_lines(n)
				reason:    reason
			}
		}
	}
	ms.sort(a.node_id < b.node_id)
	if ms.len > 1 {
		return model.SeedResolution{
			query:   q
			matches: ms
			exit_rc: model.exit_seed_ambiguous
			detail:  'ambiguous seed "${q}" matched ${ms.len} nodes'
		}
	}
	return model.SeedResolution{
		query:   q
		matches: ms
		exit_rc: 0
		detail:  'unique symbol match'
	}
}

// audit_suppression_sites scans V source files under src/ for seen_* suppression
// guards, inline ignore comments, and silent empty `or { }` handlers.
pub fn audit_suppression_sites(repo_root string) []model.SuppressionSite {
	mut out := []model.SuppressionSite{}
	src_dir := os.join_path(repo_root, 'src')
	if !os.is_dir(src_dir) {
		return out
	}
	mut files := os.walk_ext(src_dir, '.v')
	files.sort()
	for full in files {
		rel := model.rel_path_from(repo_root, full)
		if rel.ends_with('_test.v') {
			continue
		}
		raw := os.read_file(full) or {
			eprintln('WARN [audit-suppressions] cannot read ${rel}: ${err}')
			continue
		}
		lines := raw.split_into_lines()
		mut in_blk := false
		for idx, raw_line in lines {
			line_no := idx + 1
			trimmed := raw_line.trim_space()
			lower := trimmed.to_lower()
			// Inline ignore directives are intentional comments.
			for pfx in ['// nolint', '//nolint', '// es-ignore', '//es-ignore', '// gate-ignore',
				'//gate-ignore', '// allow_unwired'] {
				if lower.starts_with(pfx) {
					out << model.SuppressionSite{
						file:    rel
						line:    line_no
						kind:    'inline_ignore'
						snippet: trimmed
					}
					break
				}
			}
			clean, next_blk := checks.strip_comments_stateful(raw_line, in_blk)
			in_blk = next_blk
			ct := clean.trim_space()
			if ct.len == 0 {
				continue
			}
			if ct.contains('seen_') && (ct.contains(' in seen_') || ct.contains('!in seen_')
				|| (ct.contains('seen_') && ct.contains('= true'))) {
				out << model.SuppressionSite{
					file:    rel
					line:    line_no
					kind:    'seen_guard'
					snippet: ct
				}
			}
			if ct.contains(' or { }') || ct.contains(' or {}') || ct.contains(' or { continue }') {
				out << model.SuppressionSite{
					file:    rel
					line:    line_no
					kind:    'silent_or'
					snippet: ct
				}
			}
		}
	}
	return out
}

fn format_flat_expr_brief(ast &flat.FlatAst, id flat.NodeId, depth int) string {
	if depth > 4 {
		return '...'
	}
	node := ast.node(id)
	ch := ast.children_of(node)
	match node.kind {
		.ident, .int_literal, .float_literal, .string_literal, .bool_literal {
			return node.value_text().trim_space()
		}
		.prefix {
			if ch.len > 0 {
				return '${node.op.str()}${format_flat_expr_brief(ast, ch[0], depth + 1)}'
			}
			return node.op.str()
		}
		.infix {
			if ch.len >= 2 {
				l := format_flat_expr_brief(ast, ch[0], depth + 1)
				r := format_flat_expr_brief(ast, ch[1], depth + 1)
				return '${l} ${node.op.str()} ${r}'
			}
			return node.op.str()
		}
		.selector {
			if ch.len > 0 {
				return '${format_flat_expr_brief(ast, ch[0], depth + 1)}.${node.value_text().trim_space()}'
			}
			return node.value_text().trim_space()
		}
		.call {
			if ch.len > 0 {
				return '${format_flat_expr_brief(ast, ch[0], depth + 1)}(...)'
			}
			return 'call(...)'
		}
		else {
			txt := node.value_text().trim_space()
			return if txt.len > 0 { txt } else { node.kind.str() }
		}
	}
}

fn walk_ast_branch_guards(ast &flat.FlatAst, node &flat.Node, rel_path string, cur_fn string, mut out []model.BranchGuard) {
	mut next_fn := cur_fn
	if node.kind == .fn_decl {
		next_fn = node.value_text().trim_space()
	} else if node.kind == .if_expr {
		ch := ast.children_of(node)
		if ch.len > 0 {
			cond_id := ch[0]
			cond_node := ast.node(cond_id)
			cond_str := format_flat_expr_brief(ast, cond_id, 0)
			line := if file := ast.source_files[node.pos.id] {
				file.position(node.pos).line
			} else {
				0
			}
			is_neg := cond_str.starts_with('!') || (cond_node.kind == .prefix
				&& cond_node.op == .not)
			out << model.BranchGuard{
				file:       rel_path
				line:       line
				fn_name:    cur_fn
				condition:  cond_str
				is_negated: is_neg
			}
		}
	}
	for cid in ast.children_of(node) {
		walk_ast_branch_guards(ast, ast.node(cid), rel_path, next_fn, mut out)
	}
}

// extract_branch_guards_from_source parses V source via v.parser/v.flat and
// extracts if-branch guard conditions, polarity, and enclosing function name.
pub fn extract_branch_guards_from_source(rel_path string, src string) []model.BranchGuard {
	mut p := parser.Parser.new(new_parser_prefs(true))
	ast := p.parse_text(rel_path, src)
	mut out := []model.BranchGuard{}
	for raw_id in ast.file_node_ids {
		fn_node := ast.node(flat.NodeId(raw_id))
		if fn_node.kind == .file {
			walk_ast_branch_guards(ast, fn_node, rel_path, '', mut out)
		}
	}
	return out
}

pub fn extract_branch_guards_repo(repo_root string, filter_files []string) []model.BranchGuard {
	mut files := []string{}
	if filter_files.len > 0 {
		for f in filter_files {
			if f.ends_with('.v') {
				files << f
			}
		}
	} else {
		src_dir := os.join_path(repo_root, 'src')
		if os.is_dir(src_dir) {
			for p in os.walk_ext(src_dir, '.v') {
				rel := model.rel_path_from(repo_root, p)
				if !rel.ends_with('_test.v') {
					files << rel
				}
			}
		}
	}
	files.sort()
	mut out := []model.BranchGuard{}
	for rel in files {
		abs := os.join_path(repo_root, rel)
		src := os.read_file(abs) or {
			eprintln('WARN [branch-guards] cannot read ${rel}: ${err}')
			continue
		}
		out << extract_branch_guards_from_source(rel, src)
	}
	return out
}

fn extract_local_c_includes(raw string) []string {
	mut out := []string{}
	for line in raw.split_into_lines() {
		t := line.trim_space()
		if !t.starts_with('#') {
			continue
		}
		rest := t[1..].trim_space()
		if !rest.starts_with('include') {
			continue
		}
		after := rest['include'.len..].trim_space()
		if after.len >= 3 && after[0] == `"` {
			if q2 := after.index_after('"', 1) {
				hdr := after[1..q2]
				if hdr.len > 0 && hdr !in out {
					out << hdr
				}
			}
		}
	}
	return out
}

fn extract_header_declared_idents(raw string) (map[string]bool, bool) {
	mut idents := map[string]bool{}
	mut has_nested_inc := false
	for line in raw.split_into_lines() {
		t := line.trim_space()
		if t.starts_with('#') {
			rest := t[1..].trim_space()
			if rest.starts_with('include') {
				has_nested_inc = true
			} else if rest.starts_with('define') {
				def_rest := rest['define'.len..].trim_space()
				mut k := 0
				for k < def_rest.len && is_c_ident_part(def_rest[k]) {
					k++
				}
				if k >= 2 {
					name := def_rest[..k]
					if !name.ends_with('_H') && !name.ends_with('_CUH') && !name.ends_with('_INCLUDED') {
						idents[name] = true
					}
				}
			}
		}
	}
	toks := tokenize_c_source(raw)
	for i, t in toks {
		if t.kind != .ident || t.text.len < 3 {
			continue
		}
		if t.text in ['void', 'int', 'char', 'float', 'double', 'const', 'static', 'inline',
			'extern', 'struct', 'enum', 'union', 'typedef', 'return', 'unsigned', 'signed',
			'long', 'short', 'uint8_t', 'uint16_t', 'uint32_t', 'uint64_t', 'int8_t', 'int16_t',
			'int32_t', 'int64_t', 'size_t', 'bool'] {
			continue
		}
		// Record identifiers declared as functions, typedefs, structs, or enums.
		if i + 1 < toks.len && toks[i + 1].kind == .l_paren {
			idents[t.text] = true
		} else if i > 0 && toks[i - 1].kind == .ident
			&& toks[i - 1].text in ['struct', 'enum', 'union'] {
			idents[t.text] = true
		} else if i + 1 < toks.len && toks[i + 1].kind == .semi {
			idents[t.text] = true
		}
	}
	return idents, has_nested_inc
}

fn collect_c_ident_set(raw string) map[string]bool {
	mut out := map[string]bool{}
	for t in tokenize_c_source(raw) {
		if t.kind == .ident {
			out[t.text] = true
		}
	}
	return out
}

// build_include_report checks local `#include "..."` directives in C/CUDA files
// for missing headers and unused includes (skipping umbrella headers that forward includes).
pub fn build_include_report(repo_root string, target_files []string) []model.HeaderIncludeReport {
	mut files := []string{}
	if target_files.len > 0 {
		for f in target_files {
			if f.ends_with('.c') || f.ends_with('.cu') || f.ends_with('.cuh') || f.ends_with('.h') {
				files << f
			}
		}
	} else {
		kdir := os.join_path(repo_root, 'kernels')
		if os.is_dir(kdir) {
			for ext in ['.c', '.cu', '.cuh', '.h'] {
				for p in os.walk_ext(kdir, ext) {
					files << model.rel_path_from(repo_root, p)
				}
			}
		}
	}
	files.sort()
	mut out := []model.HeaderIncludeReport{}
	inc_root := os.join_path(repo_root, 'kernels/include')
	cuda_root := os.join_path(repo_root, 'kernels/cuda')
	for rel in files {
		abs := os.join_path(repo_root, rel)
		raw := os.read_file(abs) or {
			eprintln('WARN [include-report] cannot read ${rel}: ${err}')
			continue
		}
		incs := extract_local_c_includes(raw)
		if incs.len == 0 {
			continue
		}
		used_idents := collect_c_ident_set(raw)
		file_dir := os.dir(abs)
		mut missing := []string{}
		mut unused := []string{}
		for hdr in incs {
			candidates := [
				os.join_path(file_dir, hdr),
				os.join_path(inc_root, hdr),
				os.join_path(cuda_root, hdr),
				os.join_path(repo_root, hdr),
			]
			mut resolved := ''
			for c in candidates {
				if os.is_file(c) {
					resolved = c
					break
				}
			}
			if resolved.len == 0 {
				missing << hdr
				continue
			}
			hraw := os.read_file(resolved) or {
				eprintln('WARN [include-report] cannot read header ${resolved}: ${err}')
				continue
			}
			decl_idents, has_nested := extract_header_declared_idents(hraw)
			if has_nested || decl_idents.len == 0 {
				continue
			}
			mut any_used := false
			for name, _ in decl_idents {
				if name in used_idents {
					any_used = true
					break
				}
			}
			if !any_used {
				unused << hdr
			}
		}
		out << model.HeaderIncludeReport{
			file:             rel
			included_headers: incs
			missing_headers:  missing
			unused_headers:   unused
		}
	}
	return out
}

// build_fixits_jsonl converts diagnostics into expect-guarded JSONL fixit records.
// Safe deterministic replacements set applies=true; all others set applies=false.
pub fn build_fixits_jsonl(diags []model.CheckDiagnostic, repo_root string) []model.FixitRecord {
	mut file_lines := map[string][]string{}
	mut out := []model.FixitRecord{cap: diags.len}
	for d in diags {
		if d.file !in file_lines {
			abs := os.join_path(repo_root, d.file)
			if os.is_file(abs) {
				raw_fx := os.read_file(abs) or {
					eprintln('WARN [fixits-jsonl] cannot read ${d.file}: ${err}')
					''
				}
				file_lines[d.file] = raw_fx.split_into_lines()
			} else {
				file_lines[d.file] = []string{}
			}
		}
		mut expect := ''
		if d.line > 0 && d.line <= file_lines[d.file].len {
			expect = file_lines[d.file][d.line - 1]
		}
		mut replacement := ''
		mut applies := false
		mut reason := 'manual review required'
		if d.check_id == checks.check_unused_param && expect.len > 0 && d.message.contains('parameter `') {
			pname := d.message.all_after('parameter `').all_before('`')
			if pname.len > 0 && !pname.starts_with('_') && expect.contains('${pname} ') {
				replacement = expect.replace_once('${pname} ', '_${pname} ')
				if replacement != expect {
					applies = true
					reason = 'prefix unused parameter with underscore'
				}
			}
		}
		out << model.FixitRecord{
			file:        d.file
			line:        d.line
			end_line:    d.line
			rule:        d.check_id
			expect:      expect
			replacement: replacement
			applies:     applies
			reason:      reason
		}
	}
	return out
}

pub fn validate_fixit_expect(fix model.FixitRecord, live_line string) bool {
	return fix.applies && fix.expect.len > 0 && live_line == fix.expect
}

fn stem_of_file(rel string) string {
	base := os.base(rel)
	if dot := base.last_index('.') {
		return base[..dot]
	}
	return base
}

fn is_generic_stem(stem string) bool {
	return stem.len < 4 || stem in ['main', 'types', 'utils', 'init', 'test', 'common', 'index',
		'config', 'loader', 'helper', 'helpers', 'errors', 'state', 'client', 'server']
}

// build_basename_refgraph builds a non-AST lexical token cross-reference graph
// matching file-stem identifiers across V, C, header, CUDA, and shell files.
pub fn build_basename_refgraph(repo_root string, explicit_files []string) []model.RefGraphEdge {
	mut files := []string{}
	if explicit_files.len > 0 {
		files = explicit_files.clone()
	} else {
		for sub in ['src', 'kernels', 'scripts'] {
			dir := os.join_path(repo_root, sub)
			if !os.is_dir(dir) {
				continue
			}
			for ext in ['.v', '.c', '.h', '.cu', '.cuh', '.sh'] {
				for p in os.walk_ext(dir, ext) {
					files << model.rel_path_from(repo_root, p)
				}
			}
		}
	}
	files.sort()
	mut stem_to_files := map[string][]string{}
	for rel in files {
		stem := stem_of_file(rel)
		if is_generic_stem(stem) {
			continue
		}
		stem_to_files[stem] << rel
	}
	mut edges := []model.RefGraphEdge{}
	for rel in files {
		abs := os.join_path(repo_root, rel)
		raw := os.read_file(abs) or {
			eprintln('WARN [refgraph] cannot read ${rel}: ${err}')
			continue
		}
		mut counts := map[string]int{}
		mut i := 0
		n := raw.len
		for i < n {
			c := raw[i]
			if is_c_ident_start(c) {
				s := i
				i++
				for i < n && is_c_ident_part(raw[i]) {
					i++
				}
				tok := raw[s..i]
				if tok in stem_to_files {
					counts[tok] = (counts[tok] or { 0 }) + 1
				}
			} else {
				i++
			}
		}
		mut toks := counts.keys()
		toks.sort()
		for tok in toks {
			hits := counts[tok]
			for target in stem_to_files[tok] {
				if target == rel {
					continue
				}
				edges << model.RefGraphEdge{
					from_file: rel
					to_file:   target
					token:     tok
					hits:      hits
				}
			}
		}
	}
	return edges
}

// personalized_pagerank computes reverse-edge Personalized PageRank impact
// scores from seed_ids with dangling mass redistributed back to the seed set.
pub fn personalized_pagerank(idx &model.GraphIndex, seed_ids []string, alpha f64, iters int) []model.ImpactRankEntry {
	mut nodes := idx.nodes.keys()
	nodes.sort()
	n := nodes.len
	if n == 0 || seed_ids.len == 0 {
		return []model.ImpactRankEntry{}
	}
	mut id_of := map[string]int{}
	for i, id in nodes {
		id_of[id] = i
	}
	mut valid_seeds := []int{}
	mut seed_seen := map[int]bool{}
	for sid in seed_ids {
		if si := id_of[sid] {
			if si !in seed_seen {
				seed_seen[si] = true
				valid_seeds << si
			}
		}
	}
	if valid_seeds.len == 0 {
		return []model.ImpactRankEntry{}
	}
	mut rev_adj := [][]int{len: n}
	for i, id in nodes {
		mut seen_nb := map[int]bool{}
		for e in idx.in_edges[id] {
			if e.kind == model.edge_kind_contains {
				continue
			}
			if j := id_of[e.from] {
				if j != i && j !in seen_nb {
					seen_nb[j] = true
					rev_adj[i] << j
				}
			}
		}
	}
	seed_w := 1.0 / f64(valid_seeds.len)
	mut rank := []f64{len: n, init: 0.0}
	mut next_rank := []f64{len: n, init: 0.0}
	for si in valid_seeds {
		rank[si] = seed_w
	}
	a := if alpha > 0.0 && alpha < 1.0 { alpha } else { 0.15 }
	steps := if iters > 0 { iters } else { 40 }
	for _ in 0 .. steps {
		for i := 0; i < n; i++ {
			next_rank[i] = 0.0
		}
		mut dangling := 0.0
		for i := 0; i < n; i++ {
			deg := rev_adj[i].len
			if deg == 0 {
				dangling += rank[i]
				continue
			}
			share := (1.0 - a) * rank[i] / f64(deg)
			for nb in rev_adj[i] {
				next_rank[nb] += share
			}
		}
		teleport := a + (1.0 - a) * dangling
		for si in valid_seeds {
			next_rank[si] += teleport * seed_w
		}
		for i := 0; i < n; i++ {
			rank[i] = next_rank[i]
		}
	}
	mut out := []model.ImpactRankEntry{}
	for i, id in nodes {
		if rank[i] <= 0.0 {
			continue
		}
		ninfo := idx.nodes[id]
		out << model.ImpactRankEntry{
			node_id:   id
			score:     rank[i]
			file:      ninfo.file
			line:      ninfo.line
			via_file:  ninfo.file
			via_lines: format_via_lines(ninfo)
		}
	}
	out.sort_with_compare(fn (x &model.ImpactRankEntry, y &model.ImpactRankEntry) int {
		if x.score > y.score {
			return -1
		}
		if x.score < y.score {
			return 1
		}
		if x.node_id < y.node_id {
			return -1
		}
		if x.node_id > y.node_id {
			return 1
		}
		return 0
	})
	return out
}
