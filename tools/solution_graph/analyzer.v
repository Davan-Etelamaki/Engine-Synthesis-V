module main

pub struct GraphIndex {
pub mut:
	nodes             map[string]GraphNode
	fn_by_name        map[string][]string
	method_by_recv    map[string][]string // "Recv.method" -> []node_id
	method_by_name    map[string][]string // "method" -> []node_id
	field_by_name     map[string][]string // "field" -> []field_id
	out_edges         map[string][]GraphEdge
	in_edges          map[string][]GraphEdge
	module_files      map[string][]string
	file_nodes        map[string][]string
	all_edges         []GraphEdge
}

pub fn build_graph_index(g SolutionGraph) GraphIndex {
	mut idx := GraphIndex{
		nodes:          map[string]GraphNode{}
		fn_by_name:     map[string][]string{}
		method_by_recv: map[string][]string{}
		method_by_name: map[string][]string{}
		field_by_name:  map[string][]string{}
		out_edges:      map[string][]GraphEdge{}
		in_edges:       map[string][]GraphEdge{}
		module_files:   map[string][]string{}
		file_nodes:     map[string][]string{}
	}

	// Pass 1: register all declared nodes.
	for path, fg in g.files {
		idx.module_files[fg.module_name] << path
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
				node_kind_fn, node_kind_test_fn {
					idx.fn_by_name[n.name] << n.id
				}
				node_kind_method {
					idx.method_by_recv['${n.receiver}.${n.name}'] << n.id
					idx.method_by_name[n.name] << n.id
				}
				node_kind_field {
					idx.field_by_name[n.name] << n.id
				}
				else {}
			}
		}
	}

	// Pass 2: resolve symbolic/wildcard edges onto concrete node IDs.
	for path, fg in g.files {
		for e in fg.edges {
			targets := idx.resolve_edge_targets(e)
			for t in targets {
				resolved := GraphEdge{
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

fn (idx &GraphIndex) resolve_edge_targets(e GraphEdge) []string {
	if e.to in idx.nodes {
		return [e.to]
	}
	if e.to.starts_with('field:*.') {
		fname := e.to['field:*.'.len..]
		if list := idx.field_by_name[fname] {
			return list
		}
		return [e.to]
	}
	if e.to.starts_with('method:*.') {
		rm := e.to['method:*.'.len..]
		if list := idx.method_by_recv[rm] {
			return list
		}
		mname := rm.all_after_last('.')
		if list := idx.method_by_name[mname] {
			return list
		}
		return [e.to]
	}
	if e.to.starts_with('call:') {
		cname := e.to['call:'.len..]
		mut out := []string{}
		if mlist := idx.method_by_name[cname] {
			out << mlist
		}
		if flist := idx.fn_by_name[cname] {
			out << flist
		}
		if out.len > 0 {
			return out
		}
		return [e.to]
	}
	if e.to.starts_with('ref:') {
		rest := e.to['ref:'.len..]
		fn_id := 'fn:${rest}'
		if fn_id in idx.nodes {
			return [fn_id]
		}
		fname := rest.all_after_last('.')
		if flist := idx.fn_by_name[fname] {
			return flist
		}
		return []string{}
	}
	if e.to.starts_with('fn:') {
		rest := e.to['fn:'.len..]
		fname := rest.all_after_last('.')
		if flist := idx.fn_by_name[fname] {
			return flist
		}
	}
	return [e.to]
}

fn is_parser_or_knob_fn(n GraphNode) bool {
	return n.name.starts_with('parse_') || n.name == 'knob_descriptors'
		|| n.name.starts_with('apply_') && n.file.contains('config')
}

// check_invariants evaluates:
// 1. dead_end_fields: tracked struct fields written in parse_* or knob_descriptors with 0 non-test, non-parser readers.
// 2. orphan_pub_fns: pub fn/method nodes with 0 incoming non-test call/fn_ref edges.
// 3. unverified_changed_nodes: modified non-test fns with 0 incoming test edges and !runtime_verified.
pub fn check_invariants(idx &GraphIndex, changed_files []string, check_all_structs bool) ([]InvariantViolation, []InvariantViolation, []InvariantViolation) {
	mut dead_ends := []InvariantViolation{}
	mut orphans := []InvariantViolation{}
	mut unverified := []InvariantViolation{}

	// 1. dead_end_fields
	for id, node in idx.nodes {
		if node.kind != node_kind_field || node.is_test {
			continue
		}
		if !check_all_structs && !is_tracked_config_struct(node.receiver) {
			continue
		}
		mut written_in_parser := false
		mut read_in_exec := false
		for e in idx.in_edges[id] {
			src := idx.nodes[e.from] or { continue }
			if src.is_test {
				continue
			}
			if e.kind == edge_kind_knob_desc
				|| (e.kind == edge_kind_writes_field && is_parser_or_knob_fn(src)) {
				written_in_parser = true
			}
			if e.kind == edge_kind_reads_field && !is_parser_or_knob_fn(src) {
				read_in_exec = true
			}
		}
		if written_in_parser && !read_in_exec {
			dead_ends << InvariantViolation{
				kind:    'dead_end_field'
				node_id: id
				file:    node.file
				line:    node.line
				detail:  '${node.receiver}.${node.name} written in parser/knob_descriptors with 0 downstream exec readers'
			}
		}
	}

	// 2. orphan_pub_fns
	for id, node in idx.nodes {
		if !node.is_pub || node.is_test {
			continue
		}
		if node.kind !in [node_kind_fn, node_kind_method] {
			continue
		}
		if node.name in ['main', 'init', 'str', 'free'] {
			continue
		}
		mut has_prod_caller := false
		for e in idx.in_edges[id] {
			if e.kind !in [edge_kind_calls, edge_kind_fn_ref] {
				continue
			}
			src := idx.nodes[e.from] or { continue }
			if !src.is_test && e.from != id {
				has_prod_caller = true
				break
			}
		}
		if !has_prod_caller {
			orphans << InvariantViolation{
				kind:    'orphan_pub_fn'
				node_id: id
				file:    node.file
				line:    node.line
				detail:  'pub ${node.kind} ${node.name} has 0 incoming non-test call edges'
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
			if node.kind !in [node_kind_fn, node_kind_method] {
				continue
			}
			if node.runtime_verified {
				continue
			}
			tests := reverse_reachable_tests(idx, [id])
			if tests.len == 0 {
				unverified << InvariantViolation{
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
pub fn compute_diff(old_opt ?SolutionGraph, new_g SolutionGraph, idx &GraphIndex, check_all_structs bool) DiffReport {
	mut rep := DiffReport{}
	old_g := old_opt or { SolutionGraph{} }

	mut changed_modules := map[string]bool{}
	for path, new_fg in new_g.files {
		if old_fg := old_g.files[path] {
			if old_fg.sha256 != new_fg.sha256 {
				rep.changed_files << path
				changed_modules[new_fg.module_name] = true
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
			old_edges[edge_key(e)] = true
		}
	}
	for _, fg in new_g.files {
		for n in fg.nodes {
			new_nodes[n.id] = true
		}
		for e in fg.edges {
			new_edges[edge_key(e)] = true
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
pub fn resolve_query_nodes(idx &GraphIndex, query string) []string {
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
pub fn reverse_reachable_nodes(idx &GraphIndex, start_ids []string) []string {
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
			if e.kind == edge_kind_contains {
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
pub fn reverse_reachable_tests(idx &GraphIndex, start_ids []string) []string {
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

// affected_tests_for_files computes all *_test.v files impacted by a set of changed source files.
pub fn affected_tests_for_files(idx &GraphIndex, files []string) []string {
	mut starts := []string{}
	mut test_files := map[string]bool{}
	for f in files {
		if f.ends_with('_test.v') {
			test_files[f] = true
		}
		if nids := idx.file_nodes[f] {
			for nid in nids {
				starts << nid
			}
		}
	}
	for tf in reverse_reachable_tests(idx, starts) {
		test_files[tf] = true
	}
	mut out := test_files.keys()
	out.sort()
	return out
}

// shortest_path finds the shortest directed path between two symbols/files via BFS.
pub fn shortest_path(idx &GraphIndex, from_q string, to_q string) []string {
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
pub fn explain_node(idx &GraphIndex, query string) ExplainReport {
	matches := resolve_query_nodes(idx, query)
	if matches.len == 0 {
		return ExplainReport{
			query: query
			found: false
		}
	}
	nid := matches[0]
	node := idx.nodes[nid] or {
		return ExplainReport{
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
		if e.kind in [edge_kind_calls, edge_kind_fn_ref, edge_kind_covers_test] {
			callers[e.from] = true
		}
	}
	for e in idx.out_edges[nid] {
		match e.kind {
			edge_kind_calls, edge_kind_covers_test { callees[e.to] = true }
			edge_kind_reads_field { reads[e.to] = true }
			edge_kind_writes_field, edge_kind_knob_desc { writes[e.to] = true }
			edge_kind_ffi_binds { cudas[e.to] = true }
			edge_kind_handles_route { routes[e.to] = true }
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

	return ExplainReport{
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
