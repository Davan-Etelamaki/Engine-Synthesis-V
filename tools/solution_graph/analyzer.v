module main

import checks
import model

fn orphan_invariants_cb(idx &model.GraphIndex) []model.InvariantViolation {
	_, orphans, _ := check_invariants(idx, []string{}, false)
	return orphans
}

fn collect_all_diagnostics(g model.SolutionGraph, idx &model.GraphIndex, mut reg checks.CheckRegistry, lf &checks.LineFilter) []model.CheckDiagnostic {
	mut out := checks.collect_filtered_diagnostics(g, idx, mut reg, lf, checks.FlowCallbacks{
		orphans_fn:   orphan_invariants_cb
		rev_tests_fn: reverse_reachable_tests
	})
	if g.repo_root.len > 0 {
		for d in scan_cuda_advisory_checks(g.repo_root, mut reg) {
			if lf.matches(d.file, d.line) {
				out << d
			}
		}
		out.sort_with_compare(fn (a &model.CheckDiagnostic, b &model.CheckDiagnostic) int {
			if a.file != b.file {
				return if a.file < b.file { -1 } else { 1 }
			}
			if a.line != b.line {
				return if a.line < b.line { -1 } else { 1 }
			}
			return if a.check_id < b.check_id { -1 } else { 1 }
		})
	}
	return out
}

pub fn build_graph_index(g model.SolutionGraph) model.GraphIndex {
	mut idx := model.GraphIndex{
		nodes:           map[string]model.GraphNode{}
		fn_by_name:      map[string][]string{}
		method_by_recv:  map[string][]string{}
		method_by_name:  map[string][]string{}
		field_by_name:   map[string][]string{}
		field_types:     map[string]string{}
		const_types:     map[string]string{}
		fn_ret_type:     map[string]string{}
		method_ret_type: map[string]string{}
		interfaces:      map[string][]string{}
		interface_impls: map[string][]string{}
		struct_methods:  map[string]map[string]string{}
		out_edges:       map[string][]model.GraphEdge{}
		in_edges:        map[string][]model.GraphEdge{}
		module_files:    map[string][]string{}
		file_nodes:      map[string][]string{}
	}

	// Pass 1: register all declared nodes, interfaces, type aliases, imports, and module const types.
	for path, fg in g.files {
		idx.module_files[fg.module_name] << path
		if fg.module_name !in idx.mod_imports {
			idx.mod_imports[fg.module_name] = map[string]bool{}
		}
		for imp in fg.imports {
			idx.mod_imports[fg.module_name][imp] = true
			short_imp := imp.all_after_last('.')
			if short_imp.len > 0 {
				idx.mod_imports[fg.module_name][short_imp] = true
			}
		}
		for ta in fg.type_aliases {
			if ta.alias_name.len == 0 || ta.target_type.len == 0 || ta.alias_name == ta.target_type {
				continue
			}
			if ta.alias_name !in idx.type_aliases {
				idx.type_aliases[ta.alias_name] = ta.target_type
			} else if idx.type_aliases[ta.alias_name] != ta.target_type {
				idx.type_aliases[ta.alias_name] = '__AMBIG__'
			}
		}
		for cname, ctype in fg.const_types {
			ct := model.strip_type_wrappers(ctype)
			if ct.len > 0 && ct[0].is_capital() {
				idx.const_types['${fg.module_name}.${cname}'] = ct
				if cname !in idx.const_types {
					idx.const_types[cname] = ct
				}
			}
		}
		for iface in fg.interfaces {
			if iface.name.len > 0 && iface.methods.len > 0 {
				idx.interfaces[iface.name] = iface.methods
				idx.interface_mods[iface.name] = iface.module_name
				for mname, mret in iface.method_rets {
					rm_key := '${iface.name}.${mname}'
					if rm_key !in idx.method_ret_type && mret.len > 0 {
						idx.method_ret_type[rm_key] = mret
					}
				}
			}
		}
		for n in fg.nodes {
			if n.id !in idx.nodes {
				idx.nodes[n.id] = n
			} else if n.elf_verified || n.runtime_verified {
				mut existing := idx.nodes[n.id]
				if n.elf_verified {
					existing.elf_verified = true
				}
				if n.runtime_verified {
					existing.runtime_verified = true
				}
				idx.nodes[n.id] = existing
			}
			idx.file_nodes[path] << n.id
			match n.kind {
				model.node_kind_fn, model.node_kind_test_fn {
					idx.fn_by_name[n.name] << n.id
					rt := model.strip_type_wrappers(n.type_name)
					if rt.len > 0 && rt[0].is_capital() {
						idx.fn_ret_type['${n.module_name}.${n.name}'] = rt
						if n.name !in idx.fn_ret_type {
							idx.fn_ret_type[n.name] = rt
						}
					}
				}
				model.node_kind_method {
					rm_key := '${n.receiver}.${n.name}'
					idx.method_by_recv[rm_key] << n.id
					idx.method_by_name[n.name] << n.id
					if n.receiver.len > 0 && n.name.len > 0 {
						if n.receiver !in idx.struct_methods {
							idx.struct_methods[n.receiver] = map[string]string{}
						}
						idx.struct_methods[n.receiver][n.name] = n.id
					}
					rt := model.strip_type_wrappers(n.type_name)
					if rt.len > 0 && rt[0].is_capital() {
						idx.method_ret_type[rm_key] = rt
					}
				}
				model.node_kind_field {
					idx.field_by_name[n.name] << n.id
					ft := model.strip_type_wrappers(n.type_name)
					if n.receiver.len > 0 && ft.len > 0 && ft[0].is_capital() {
						idx.field_types['${n.receiver}.${n.name}'] = ft
					}
				}
				else {}
			}
		}
	}

	// Pass 1b: resolve interface method implementations for structural dispatch.
	for iname, req_methods in idx.interfaces {
		for _, smethods in idx.struct_methods {
			mut implements_all := true
			for rm in req_methods {
				if rm !in smethods {
					implements_all = false
					break
				}
			}
			if implements_all {
				for rm in req_methods {
					key := '${iname}.${rm}'
					mid := smethods[rm]
					if mid !in idx.interface_impls[key] {
						idx.interface_impls[key] << mid
					}
				}
			}
		}
	}

	// Pass 2: resolve symbolic/wildcard edges onto concrete node IDs.
	for path, fg in g.files {
		for e in fg.edges {
			targets := idx.resolve_edge_targets(e)
			for t in targets {
				resolved := model.GraphEdge{
					from:       e.from
					to:         t
					kind:       e.kind
					confidence: e.confidence
					file:       if e.file.len > 0 { e.file } else { path }
					line:       e.line
					also_seen:  e.also_seen
				}
				idx.out_edges[resolved.from] << resolved
				idx.in_edges[resolved.to] << resolved
				idx.all_edges << resolved
			}
		}
	}
	return idx
}

// is_synthetic_probe_caller identifies synthetic runtime-integration probe handlers
// that must never count as real production callers for orphan-pub-fn / orphan-private-fn.
fn is_synthetic_probe_caller(n model.GraphNode) bool {
	return n.file.ends_with('/runtime_integrations.v') && n.name.starts_with('handle_runtime_')
}

// check_invariants evaluates:
// 1. dead_end_fields: tracked struct fields written in parse_* or knob_descriptors with 0 non-test, non-parser readers.
// 2. orphan_pub_fns: pub fn/method nodes with 0 incoming non-test call/fn_ref edges.
// 3. unverified_changed_nodes: modified non-test fns with 0 incoming test edges and !runtime_verified.
pub fn check_invariants(idx &model.GraphIndex, changed_files []string, check_all_structs bool) ([]model.InvariantViolation, []model.InvariantViolation, []model.InvariantViolation) {
	mut dead_ends := []model.InvariantViolation{}
	mut orphans := []model.InvariantViolation{}
	mut unverified := []model.InvariantViolation{}

	// 1. dead_end_fields
	for id, node in idx.nodes {
		if node.kind != model.node_kind_field || node.is_test {
			continue
		}
		if !check_all_structs && !model.is_tracked_config_struct(node.receiver) {
			continue
		}
		mut written_in_parser := false
		mut read_in_exec := false
		for e in idx.in_edges[id] {
			src := idx.nodes[e.from] or { continue }
			if src.is_test {
				continue
			}
			if e.kind == model.edge_kind_knob_desc
				|| (e.kind == model.edge_kind_writes_field && model.is_parser_or_knob_fn(src)) {
				written_in_parser = true
			}
			if e.kind == model.edge_kind_reads_field && !model.is_parser_or_knob_fn(src) {
				read_in_exec = true
			}
		}
		if written_in_parser && !read_in_exec {
			dead_ends << model.InvariantViolation{
				kind:    'dead_end_field'
				node_id: id
				file:    node.file
				line:    node.line
				detail:  '${node.receiver}.${node.name} written in parser/knob_descriptors with 0 downstream exec readers'
			}
		}
	}

	// 2. orphan_pub_fn & orphan_private_fn: ALL non-test fn/method nodes under src/
	//    regardless of pub vs private visibility (downgrading pub -> private never hides
	//    an unwired function). Keep only narrow runtime/FFI entry exemptions.
	for id, node in idx.nodes {
		if node.is_test {
			continue
		}
		if node.kind !in [model.node_kind_fn, model.node_kind_method] {
			continue
		}
		if !node.file.starts_with('src/') {
			continue
		}
		if node.name in ['main', 'init', 'str', 'free'] || node.name.starts_with('C.') {
			continue
		}
		mut has_prod_caller := false
		for e in idx.in_edges[id] {
			if e.kind !in [model.edge_kind_calls, model.edge_kind_fn_ref] {
				continue
			}
			src := idx.nodes[e.from] or { continue }
			if !src.is_test && !is_synthetic_probe_caller(src) && e.from != id {
				has_prod_caller = true
				break
			}
		}
		if !has_prod_caller {
			if node.is_pub {
				orphans << model.InvariantViolation{
					kind:    'orphan_pub_fn'
					node_id: id
					file:    node.file
					line:    node.line
					detail:  'pub ${node.kind} ${node.name} has 0 incoming non-test call edges'
				}
			} else {
				orphans << model.InvariantViolation{
					kind:    'orphan_private_fn'
					node_id: id
					file:    node.file
					line:    node.line
					detail:  'private ${node.kind} ${node.name} has 0 incoming non-test call edges'
				}
			}
		}
	}

	// 3. unverified_changed_nodes
	mut changed_set := map[string]bool{}
	for f in changed_files {
		changed_set[f] = true
	}
	if changed_set.len > 0 {
		for id, node in idx.nodes {
			if node.is_test || node.file !in changed_set {
				continue
			}
			if node.kind !in [model.node_kind_fn, model.node_kind_method] {
				continue
			}
			if node.runtime_verified {
				continue
			}
			tests := reverse_reachable_tests(idx, [id])
			if tests.len == 0 {
				unverified << model.InvariantViolation{
					kind:    'unverified_changed_node'
					node_id: id
					file:    node.file
					line:    node.line
					detail:  'changed ${node.kind} ${node.name} has 0 covering tests and no runtime receipt'
				}
			}
		}
	}

	dead_ends.sort(a.node_id < b.node_id)
	orphans.sort(a.node_id < b.node_id)
	unverified.sort(a.node_id < b.node_id)
	return dead_ends, orphans, unverified
}

// compute_diff computes structural diff + dependent invalidation between old and new graphs.
pub fn compute_diff(old_opt ?model.SolutionGraph, new_g model.SolutionGraph, idx &model.GraphIndex, check_all_structs bool) model.DiffReport {
	mut rep := model.DiffReport{}
	old_g := old_opt or { model.SolutionGraph{} }

	mut changed_modules := map[string]bool{}
	for path, new_fg in new_g.files {
		if old_fg := old_g.files[path] {
			if old_fg.sha256 != new_fg.sha256 {
				rep.changed_files << path
				// Early-cutoff: only invalidate dependent modules when the public API
				// signature digest changed (or either digest is missing/uncomputed).
				api_changed := old_fg.api_sig_sha256.len == 0 || new_fg.api_sig_sha256.len == 0
					|| old_fg.api_sig_sha256 != new_fg.api_sig_sha256
				if api_changed {
					changed_modules[new_fg.module_name] = true
				}
			}
		} else {
			rep.added_files << path
			rep.changed_files << path
			changed_modules[new_fg.module_name] = true
		}
	}
	for path, _ in old_g.files {
		if path !in new_g.files {
			rep.removed_files << path
		}
	}
	// Dependent files: files importing any changed module.
	mut dep_set := map[string]bool{}
	for path, fg in new_g.files {
		if path in rep.changed_files {
			continue
		}
		for imp in fg.imports {
			short := imp.all_after_last('.')
			if short in changed_modules || imp in changed_modules {
				dep_set[path] = true
				break
			}
		}
	}
	rep.dependent_files = dep_set.keys()

	// Node & edge set diff across changed/added/removed files.
	mut old_nodes := map[string]bool{}
	mut new_nodes := map[string]bool{}
	mut old_edges := map[string]bool{}
	mut new_edges := map[string]bool{}

	for _, fg in old_g.files {
		for n in fg.nodes {
			old_nodes[n.id] = true
		}
		for e in fg.edges {
			old_edges[model.edge_key(e)] = true
		}
	}
	for _, fg in new_g.files {
		for n in fg.nodes {
			new_nodes[n.id] = true
		}
		for e in fg.edges {
			new_edges[model.edge_key(e)] = true
		}
	}
	for nid, _ in new_nodes {
		if nid !in old_nodes {
			rep.added_nodes << nid
		}
	}
	for nid, _ in old_nodes {
		if nid !in new_nodes {
			rep.removed_nodes << nid
		}
	}
	for ek, _ in new_edges {
		if ek !in old_edges {
			rep.added_edges << ek
		}
	}
	for ek, _ in old_edges {
		if ek !in new_edges {
			rep.removed_edges << ek
		}
	}

	rep.changed_files.sort()
	rep.added_files.sort()
	rep.removed_files.sort()
	rep.dependent_files.sort()
	rep.added_nodes.sort()
	rep.removed_nodes.sort()
	rep.added_edges.sort()
	rep.removed_edges.sort()

	dead_ends, orphans, unverified := check_invariants(idx, rep.changed_files, check_all_structs)
	rep.dead_end_fields = dead_ends
	rep.orphan_pub_fns = orphans
	rep.unverified_changed_nodes = unverified
	return rep
}

// resolve_query_nodes finds matching node IDs for a user CLI query (file path, exact ID, or symbol name).
pub fn resolve_query_nodes(idx &model.GraphIndex, query string) []string {
	if query in idx.nodes {
		return [query]
	}
	file_id := 'file:${query}'
	if file_id in idx.nodes {
		if list := idx.file_nodes[query] {
			return list
		}
		return [file_id]
	}
	if list := idx.file_nodes[query] {
		return list
	}
	mut out := []string{}
	if flist := idx.fn_by_name[query] {
		out << flist
	}
	if mlist := idx.method_by_recv[query] {
		out << mlist
	}
	if mlist := idx.method_by_name[query] {
		for m in mlist {
			if m !in out {
				out << m
			}
		}
	}
	if query.contains('.') {
		fid := 'field:${query}'
		if fid in idx.nodes && fid !in out {
			out << fid
		}
	}
	for id, n in idx.nodes {
		if n.name == query && id !in out {
			out << id
		}
	}
	out.sort()
	return out
}

// reverse_reachable_nodes runs iterative BFS backward along incoming call/dataflow edges.
pub fn reverse_reachable_nodes(idx &model.GraphIndex, start_ids []string) []string {
	mut visited := map[string]bool{}
	mut queue := []string{}
	for s in start_ids {
		if s !in visited {
			visited[s] = true
			queue << s
		}
	}
	mut head := 0
	for head < queue.len {
		cur := queue[head]
		head++
		for e in idx.in_edges[cur] {
			if e.kind == model.edge_kind_contains {
				continue
			}
			if e.from !in visited {
				visited[e.from] = true
				queue << e.from
			}
		}
	}
	mut out := visited.keys()
	out.sort()
	return out
}

// reverse_reachable_tests returns sorted *_test.v file paths reachable from start_ids.
pub fn reverse_reachable_tests(idx &model.GraphIndex, start_ids []string) []string {
	reached := reverse_reachable_nodes(idx, start_ids)
	mut test_files := map[string]bool{}
	for nid in reached {
		if n := idx.nodes[nid] {
			if n.is_test && n.file.ends_with('_test.v') {
				test_files[n.file] = true
			}
		}
	}
	mut out := test_files.keys()
	out.sort()
	return out
}

// affected_nodes_for_files computes reverse-reachable affected nodes for changed files
// and surfaces any file that cannot be mapped to a graph node in unmapped_files.
pub fn affected_nodes_for_files(idx &model.GraphIndex, files []string) model.AffectedReport {
	mut starts := []string{}
	mut unmapped := []string{}
	mut seen_unmapped := map[string]bool{}
	for f in files {
		if nids := idx.file_nodes[f] {
			if nids.len > 0 {
				for nid in nids {
					starts << nid
				}
				continue
			}
		}
		if f !in seen_unmapped {
			seen_unmapped[f] = true
			unmapped << f
		}
	}
	unmapped.sort()
	return model.AffectedReport{
		affected:       reverse_reachable_nodes(idx, starts)
		unmapped_files: unmapped
	}
}

// affected_tests_and_unmapped computes impacted *_test.v files and surfaces any
// dirty/changed file that cannot be mapped to a graph node.
pub fn affected_tests_and_unmapped(idx &model.GraphIndex, files []string) ([]string, []string) {
	mut starts := []string{}
	mut test_files := map[string]bool{}
	mut unmapped := []string{}
	mut seen_unmapped := map[string]bool{}
	for f in files {
		mut mapped := false
		if f.ends_with('_test.v') {
			test_files[f] = true
			mapped = true
		}
		if nids := idx.file_nodes[f] {
			if nids.len > 0 {
				mapped = true
				for nid in nids {
					starts << nid
				}
			}
		}
		if !mapped && f !in seen_unmapped {
			seen_unmapped[f] = true
			unmapped << f
		}
	}
	for tf in reverse_reachable_tests(idx, starts) {
		test_files[tf] = true
	}
	mut out := test_files.keys()
	out.sort()
	unmapped.sort()
	return out, unmapped
}

// affected_tests_for_files computes all *_test.v files impacted by a set of changed source files.
pub fn affected_tests_for_files(idx &model.GraphIndex, files []string) []string {
	tests, _ := affected_tests_and_unmapped(idx, files)
	return tests
}

// shortest_path finds the shortest directed path between two symbols/files via BFS.
pub fn shortest_path(idx &model.GraphIndex, from_q string, to_q string) []string {
	starts := resolve_query_nodes(idx, from_q)
	targets := resolve_query_nodes(idx, to_q)
	if starts.len == 0 || targets.len == 0 {
		return []string{}
	}
	mut target_set := map[string]bool{}
	for t in targets {
		target_set[t] = true
	}
	mut parent := map[string]string{}
	mut visited := map[string]bool{}
	mut queue := []string{}
	for s in starts {
		visited[s] = true
		queue << s
		if s in target_set {
			return [s]
		}
	}
	mut head := 0
	mut hit := ''
	for head < queue.len {
		cur := queue[head]
		head++
		for e in idx.out_edges[cur] {
			if e.to in visited {
				continue
			}
			visited[e.to] = true
			parent[e.to] = cur
			if e.to in target_set {
				hit = e.to
				break
			}
			queue << e.to
		}
		if hit.len > 0 {
			break
		}
	}
	if hit.len == 0 {
		return []string{}
	}
	mut path := []string{}
	mut cur := hit
	for {
		path << cur
		if p := parent[cur] {
			cur = p
		} else {
			break
		}
	}
	path.reverse_in_place()
	return path
}

// explain_node builds a comprehensive explanation card for a symbol or file query.
pub fn explain_node(idx &model.GraphIndex, query string) model.ExplainReport {
	matches := resolve_query_nodes(idx, query)
	if matches.len == 0 {
		return model.ExplainReport{
			query: query
			found: false
		}
	}
	nid := matches[0]
	node := idx.nodes[nid] or {
		return model.ExplainReport{
			query: query
			found: false
		}
	}
	mut callers := map[string]bool{}
	mut callees := map[string]bool{}
	mut reads := map[string]bool{}
	mut writes := map[string]bool{}
	mut cudas := map[string]bool{}
	mut routes := map[string]bool{}

	for e in idx.in_edges[nid] {
		if e.kind in [model.edge_kind_calls, model.edge_kind_fn_ref, model.edge_kind_covers_test] {
			callers[e.from] = true
		}
	}
	for e in idx.out_edges[nid] {
		match e.kind {
			model.edge_kind_calls, model.edge_kind_covers_test { callees[e.to] = true }
			model.edge_kind_reads_field { reads[e.to] = true }
			model.edge_kind_writes_field, model.edge_kind_knob_desc { writes[e.to] = true }
			model.edge_kind_ffi_binds { cudas[e.to] = true }
			model.edge_kind_handles_route { routes[e.to] = true }
			else {}
		}
	}
	tests := reverse_reachable_tests(idx, [nid])
	fan_in := callers.len
	fan_out := callees.len
	risk := if tests.len == 0 && !node.runtime_verified && node.cc > 0 {
		node.cc * (fan_in + 1)
	} else {
		0
	}
	mut callers_l := callers.keys()
	mut callees_l := callees.keys()
	mut reads_l := reads.keys()
	mut writes_l := writes.keys()
	mut cudas_l := cudas.keys()
	mut routes_l := routes.keys()
	callers_l.sort()
	callees_l.sort()
	reads_l.sort()
	writes_l.sort()
	cudas_l.sort()
	routes_l.sort()

	return model.ExplainReport{
		query:          query
		found:          true
		node:           node
		callers:        callers_l
		callees:        callees_l
		reads_fields:   reads_l
		writes_fields:  writes_l
		cuda_bindings:  cudas_l
		routes_handled: routes_l
		covering_tests: tests
		fan_in:         fan_in
		fan_out:        fan_out
		risk_score:     risk
	}
}
