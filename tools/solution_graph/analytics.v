module main

import math

// Iterative Tarjan Strongly Connected Components (O(V+E), zero recursion stack risk).
struct TarjanFrame {
mut:
	v     int
	e_idx int
}

pub fn iterative_tarjan_sccs(nodes []string, adj map[string][]string) [][]string {
	n := nodes.len
	if n == 0 {
		return [][]string{}
	}
	mut id_of := map[string]int{}
	for i, name in nodes {
		id_of[name] = i
	}
	mut adj_idx := [][]int{len: n}
	for i, name in nodes {
		if nbrs := adj[name] {
			mut seen := map[int]bool{}
			for nb in nbrs {
				if j := id_of[nb] {
					if j !in seen {
						seen[j] = true
						adj_idx[i] << j
					}
				}
			}
		}
	}

	mut disc := []int{len: n, init: -1}
	mut lowlink := []int{len: n, init: 0}
	mut on_stack := []bool{len: n, init: false}
	mut stack := []int{}
	mut call_stack := []TarjanFrame{}
	mut cur_index := 0
	mut sccs := [][]string{}

	for start := 0; start < n; start++ {
		if disc[start] != -1 {
			continue
		}
		disc[start] = cur_index
		lowlink[start] = cur_index
		cur_index++
		stack << start
		on_stack[start] = true
		call_stack << TarjanFrame{
			v:     start
			e_idx: 0
		}

		for call_stack.len > 0 {
			top_i := call_stack.len - 1
			v := call_stack[top_i].v
			ei := call_stack[top_i].e_idx
			if ei < adj_idx[v].len {
				call_stack[top_i].e_idx = ei + 1
				w := adj_idx[v][ei]
				if disc[w] == -1 {
					disc[w] = cur_index
					lowlink[w] = cur_index
					cur_index++
					stack << w
					on_stack[w] = true
					call_stack << TarjanFrame{
						v:     w
						e_idx: 0
					}
				} else if on_stack[w] {
					if disc[w] < lowlink[v] {
						lowlink[v] = disc[w]
					}
				}
			} else {
				call_stack.pop()
				if call_stack.len > 0 {
					parent := call_stack[call_stack.len - 1].v
					if lowlink[v] < lowlink[parent] {
						lowlink[parent] = lowlink[v]
					}
				}
				if lowlink[v] == disc[v] {
					mut comp := []string{}
					for {
						w := stack.pop()
						on_stack[w] = false
						comp << nodes[w]
						if w == v {
							break
						}
					}
					comp.sort()
					sccs << comp
				}
			}
		}
	}
	return sccs
}

// analyze_cycles computes module import SCCs, symbol call SCCs, and Lakos levelization
// via Kahn topological sort on the module SCC DAG.
pub fn analyze_cycles_and_levels(g SolutionGraph, idx &GraphIndex) CycleReport {
	// 1. Module dependency graph (internal repo modules only).
	mut mod_set := map[string]bool{}
	for _, fg in g.files {
		if !fg.is_test && fg.module_name.len > 0 && fg.module_name != 'web' {
			mod_set[fg.module_name] = true
		}
	}
	mut mod_adj := map[string][]string{}
	for _, fg in g.files {
		if fg.is_test || fg.module_name !in mod_set {
			continue
		}
		for imp in fg.imports {
			short := imp.all_after_last('.')
			if short in mod_set && short != fg.module_name {
				if short !in mod_adj[fg.module_name] {
					mod_adj[fg.module_name] << short
				}
			}
		}
	}
	mut mod_nodes := mod_set.keys()
	mod_nodes.sort()
	all_mod_sccs := iterative_tarjan_sccs(mod_nodes, mod_adj)
	mut mod_cycles := [][]string{}
	mut mod_to_scc := map[string]int{}
	for si, comp in all_mod_sccs {
		for m in comp {
			mod_to_scc[m] = si
		}
		if comp.len > 1 {
			mod_cycles << comp
		}
	}

	// Kahn topological sort on module SCC DAG to compute Lakos levels (leaf = 1).
	num_sccs := all_mod_sccs.len
	mut dep_of := [][]int{len: num_sccs} // scc -> sccs it depends on
	mut rev_dep := [][]int{len: num_sccs} // dep -> sccs depending on it
	mut out_deg := []int{len: num_sccs, init: 0}
	for u, nbrs in mod_adj {
		su := mod_to_scc[u] or { continue }
		for v in nbrs {
			sv := mod_to_scc[v] or { continue }
			if su != sv && sv !in dep_of[su] {
				dep_of[su] << sv
				rev_dep[sv] << su
				out_deg[su]++
			}
		}
	}
	mut scc_level := []int{len: num_sccs, init: 1}
	mut q := []int{}
	for i := 0; i < num_sccs; i++ {
		if out_deg[i] == 0 {
			q << i
		}
	}
	mut head := 0
	for head < q.len {
		cur := q[head]
		head++
		for dependent in rev_dep[cur] {
			if scc_level[cur] + 1 > scc_level[dependent] {
				scc_level[dependent] = scc_level[cur] + 1
			}
			out_deg[dependent]--
			if out_deg[dependent] == 0 {
				q << dependent
			}
		}
	}
	mut lakos_levels := map[string]int{}
	mut max_level := 0
	for si, comp in all_mod_sccs {
		lvl := scc_level[si]
		if lvl > max_level {
			max_level = lvl
		}
		for m in comp {
			lakos_levels[m] = lvl
		}
	}
	// Upward dependency count: edges u -> v where level(u) <= level(v) (same-SCC cycles).
	mut upward := 0
	for u, nbrs in mod_adj {
		lu := lakos_levels[u] or { 0 }
		for v in nbrs {
			lv := lakos_levels[v] or { 0 }
			if lu <= lv {
				upward++
			}
		}
	}
	// Cumulative Component Dependency (CCD): sum of transitive dependencies + 1 per module,
	// reusing one preallocated []bool visited buffer and resetting only touched indices.
	ccd := compute_ccd_fast(mod_nodes, mod_adj)

	// Design Structure Matrix (DSM) and edge-count conservation check.
	dsm := build_dsm(mod_nodes, mod_adj)
	if !dsm.conserved {
		eprintln('ERROR [solution-graph] DSM conservation mismatch: matrix_sum=${dsm.matrix_edge_sum} != graph_edges=${dsm.graph_edge_count}')
	}

	// Distance from Main Sequence D per module, excluding stable modules (I <= 0.30).
	mod_main_seq, avg_d, eval_cnt, excl_cnt := compute_main_sequence_metrics(g, mod_nodes,
		mod_adj)

	// 2. Symbol call SCCs (non-test functions/methods).
	mut sym_nodes := []string{}
	mut sym_adj := map[string][]string{}
	mut sym_comm := map[string]int{}
	mut mod_comm_id := map[string]int{}
	for id, n in idx.nodes {
		if !n.is_test && n.kind in [node_kind_fn, node_kind_method] {
			sym_nodes << id
		}
	}
	sym_nodes.sort()
	for id in sym_nodes {
		if n := idx.nodes[id] {
			if n.module_name !in mod_comm_id {
				mod_comm_id[n.module_name] = mod_comm_id.len
			}
			sym_comm[id] = mod_comm_id[n.module_name]
		}
		for e in idx.out_edges[id] {
			if e.kind == edge_kind_calls && e.to != id {
				if dst := idx.nodes[e.to] {
					if !dst.is_test && dst.kind in [node_kind_fn, node_kind_method] {
						sym_adj[id] << e.to
					}
				}
			}
		}
	}
	directed_q := compute_directed_modularity(sym_nodes, sym_adj, sym_comm)
	all_sym_sccs := iterative_tarjan_sccs(sym_nodes, sym_adj)
	mut sym_cycles := [][]string{}
	for comp in all_sym_sccs {
		if comp.len > 1 {
			sym_cycles << comp
		}
	}

	return CycleReport{
		module_sccs:                mod_cycles
		symbol_sccs:                sym_cycles
		max_lakos_level:            max_level
		lakos_levels:               lakos_levels
		upward_deps:                upward
		ccd:                        ccd
		directed_modularity:        directed_q
		avg_main_seq_distance:      avg_d
		main_seq_evaluated_modules: eval_cnt
		main_seq_excluded_modules:  excl_cnt
		module_main_seq:            mod_main_seq
		dsm_edge_count:             dsm.graph_edge_count
		dsm_matrix_sum:             dsm.matrix_edge_sum
		dsm_conserved:              dsm.conserved
	}
}

// compute_ccd_fast computes Cumulative Component Dependency using a single
// preallocated visited []bool buffer, resetting only touched indices per start node.
pub fn compute_ccd_fast(nodes []string, adj map[string][]string) int {
	n := nodes.len
	if n == 0 {
		return 0
	}
	mut id_of := map[string]int{}
	for i, name in nodes {
		id_of[name] = i
	}
	mut adj_idx := [][]int{len: n}
	for i, name in nodes {
		if nbrs := adj[name] {
			for nb in nbrs {
				if j := id_of[nb] {
					adj_idx[i] << j
				}
			}
		}
	}
	mut visited := []bool{len: n, init: false}
	mut touched := []int{cap: n}
	mut mq := []int{cap: n}
	mut ccd := 0
	for start := 0; start < n; start++ {
		touched.clear()
		mq.clear()
		visited[start] = true
		touched << start
		mq << start
		mut mh := 0
		for mh < mq.len {
			c := mq[mh]
			mh++
			for nb in adj_idx[c] {
				if !visited[nb] {
					visited[nb] = true
					touched << nb
					mq << nb
				}
			}
		}
		ccd += touched.len
		for ti in touched {
			visited[ti] = false
		}
	}
	return ccd
}

// compute_directed_modularity computes exact directed modularity Q in O(V+E+|C|):
// Q = (1/m) * (intra_edges - (1/m) * sum_c (out_deg_c * in_deg_c)).
// Duplicate directed edges (u -> v) are deduplicated to match simple adjacency A_ij in {0,1}.
pub fn compute_directed_modularity(nodes []string, adj map[string][]string, community map[string]int) f64 {
	n := nodes.len
	if n == 0 {
		return 0.0
	}
	mut id_of := map[string]int{}
	mut comm_of := []int{len: n, init: 0}
	for i, name in nodes {
		id_of[name] = i
		comm_of[i] = community[name] or { i }
	}
	mut out_deg := []int{len: n, init: 0}
	mut in_deg := []int{len: n, init: 0}
	mut comm_out := map[int]int{}
	mut comm_in := map[int]int{}
	mut m := 0
	mut intra := 0
	for i, u in nodes {
		nbrs := adj[u] or { continue }
		mut seen := map[int]bool{}
		for v in nbrs {
			j := id_of[v] or { continue }
			if j in seen {
				continue
			}
			seen[j] = true
			m++
			out_deg[i]++
			in_deg[j]++
			if comm_of[i] == comm_of[j] {
				intra++
			}
		}
	}
	if m == 0 {
		return 0.0
	}
	for i := 0; i < n; i++ {
		c := comm_of[i]
		comm_out[c] = (comm_out[c] or { 0 }) + out_deg[i]
		comm_in[c] = (comm_in[c] or { 0 }) + in_deg[i]
	}
	mf := f64(m)
	mut expected := 0.0
	for c, ko in comm_out {
		ki := comm_in[c] or { 0 }
		expected += (f64(ko) * f64(ki)) / mf
	}
	return (f64(intra) - expected) / mf
}

// compute_main_sequence_metrics computes Ca, Ce, Instability I = Ce/(Ca+Ce),
// Abstractness A = interfaces/(interfaces+structs), and Distance D = |A + I - 1|
// per module, excluding stable modules with I <= 0.30 from the aggregate mean.
pub fn compute_main_sequence_metrics(g SolutionGraph, mod_nodes []string, mod_adj map[string][]string) ([]ModuleMainSeqMetric, f64, int, int) {
	mut ce_map := map[string]int{}
	mut ca_map := map[string]int{}
	mut mod_set := map[string]bool{}
	for m in mod_nodes {
		mod_set[m] = true
	}
	for u in mod_nodes {
		mut seen := map[string]bool{}
		for v in mod_adj[u] {
			if v in mod_set && v != u && v !in seen {
				seen[v] = true
				ce_map[u] = (ce_map[u] or { 0 }) + 1
				ca_map[v] = (ca_map[v] or { 0 }) + 1
			}
		}
	}
	mut iface_sets := map[string]map[string]bool{}
	mut struct_sets := map[string]map[string]bool{}
	for _, fg in g.files {
		if fg.is_test || fg.module_name !in mod_set {
			continue
		}
		for iface in fg.interfaces {
			if fg.module_name !in iface_sets {
				iface_sets[fg.module_name] = map[string]bool{}
			}
			iface_sets[fg.module_name][iface.name] = true
		}
		for n in fg.nodes {
			if n.kind == node_kind_struct {
				if fg.module_name !in struct_sets {
					struct_sets[fg.module_name] = map[string]bool{}
				}
				struct_sets[fg.module_name][n.name] = true
			}
		}
	}
	mut metrics := []ModuleMainSeqMetric{cap: mod_nodes.len}
	mut sum_d := 0.0
	mut eval_cnt := 0
	mut excl_cnt := 0
	for m in mod_nodes {
		ca := ca_map[m] or { 0 }
		ce := ce_map[m] or { 0 }
		instab := if ca + ce > 0 { f64(ce) / f64(ca + ce) } else { 0.0 }
		n_iface := if m in iface_sets { iface_sets[m].len } else { 0 }
		n_struct := if m in struct_sets { struct_sets[m].len } else { 0 }
		n_types := n_iface + n_struct
		abstr := if n_types > 0 { f64(n_iface) / f64(n_types) } else { 0.0 }
		dist := math.abs(abstr + instab - 1.0)
		excluded := instab <= 0.30
		if excluded {
			excl_cnt++
		} else {
			eval_cnt++
			sum_d += dist
		}
		metrics << ModuleMainSeqMetric{
			module_name:     m
			ca:              ca
			ce:              ce
			instability:     instab
			abstractness:    abstr
			distance:        dist
			excluded_stable: excluded
		}
	}
	avg_d := if eval_cnt > 0 { sum_d / f64(eval_cnt) } else { 0.0 }
	return metrics, avg_d, eval_cnt, excl_cnt
}

// build_dsm constructs the Design Structure Matrix for (nodes, adj) and verifies
// total matrix weight conservation against the graph edge count.
pub fn build_dsm(nodes []string, adj map[string][]string) DsmReport {
	n := nodes.len
	mut id_of := map[string]int{}
	for i, name in nodes {
		id_of[name] = i
	}
	mut mat := [][]int{len: n, init: []int{len: n, init: 0}}
	mut edge_count := 0
	for i, u in nodes {
		nbrs := adj[u] or { continue }
		mut seen := map[int]bool{}
		for v in nbrs {
			j := id_of[v] or { continue }
			if j in seen {
				continue
			}
			seen[j] = true
			mat[i][j]++
			edge_count++
		}
	}
	mut dsm := DsmReport{
		modules:          nodes.clone()
		matrix:           mat
		graph_edge_count: edge_count
	}
	mut mat_sum := 0
	for row in dsm.matrix {
		for val in row {
			mat_sum += val
		}
	}
	dsm.matrix_edge_sum = mat_sum
	dsm.conserved = verify_dsm_conservation(dsm)
	return dsm
}

// verify_dsm_conservation independently asserts the DSM entry sum equals graph_edge_count
// and that matrix dimensions are square and non-negative.
pub fn verify_dsm_conservation(dsm DsmReport) bool {
	n := dsm.modules.len
	if dsm.matrix.len != n {
		return false
	}
	mut total := 0
	for row in dsm.matrix {
		if row.len != n {
			return false
		}
		for val in row {
			if val < 0 {
				return false
			}
			total += val
		}
	}
	return total == dsm.graph_edge_count
}

// build_health_report computes composite solution quality metrics and test-gap risk ranking.
pub fn build_health_report(g SolutionGraph, idx &GraphIndex, stats GraphStats) HealthReport {
	cycles := analyze_cycles_and_levels(g, idx)
	dead_ends, orphans, _ := check_invariants(idx, []string{}, false)

	mut total_cc := 0
	mut fn_count := 0
	mut max_cc := 0
	mut max_cc_node := ''
	mut hash_groups := map[string][]string{}
	mut risks := []RiskEntry{}

	for id, n in idx.nodes {
		if n.is_test || n.kind !in [node_kind_fn, node_kind_method] {
			continue
		}
		fn_count++
		total_cc += n.cc
		if n.cc > max_cc {
			max_cc = n.cc
			max_cc_node = id
		}
		if n.body_hash.len > 0 {
			hash_groups[n.body_hash] << id
		}
		mut fan_in := 0
		mut has_direct_test := n.runtime_verified
		for e in idx.in_edges[id] {
			if e.kind in [edge_kind_calls, edge_kind_fn_ref] {
				fan_in++
			}
			if e.kind == edge_kind_covers_test {
				has_direct_test = true
			}
		}
		if !has_direct_test && n.cc >= 3 {
			cov_ratio := if n.executable_lines > 0 {
				math.min(1.0, math.max(0.0, n.line_cov_pct / 100.0))
			} else {
				0.0
			}
			weighted_risk := int(math.round(f64(n.cc) * f64(fan_in + 1) * (1.0 - cov_ratio)))
			if weighted_risk > 0 {
				risks << RiskEntry{
					node_id: id
					file:    n.file
					line:    n.line
					cc:      n.cc
					fan_in:  fan_in
					risk:    weighted_risk
				}
			}
		}
	}

	mut dup_groups := []DuplicateGroup{}
	for h, list in hash_groups {
		if list.len >= 2 {
			mut sorted := list.clone()
			sorted.sort()
			dup_groups << DuplicateGroup{
				body_hash: h
				node_ids:  sorted
			}
		}
	}
	dup_groups.sort(a.node_ids.len > b.node_ids.len)
	risks.sort(a.risk > b.risk)

	top_dups := if dup_groups.len > 10 { dup_groups[..10] } else { dup_groups }
	top_risks := if risks.len > 15 { risks[..15] } else { risks }
	avg_cc := if fn_count > 0 { f64(total_cc) / f64(fn_count) } else { 0.0 }

	// Composite health score (0..100).
	mut score := 100
	score -= cycles.module_sccs.len * 15
	score -= dead_ends.len * 5
	if avg_cc > 10.0 {
		score -= int(avg_cc - 10.0) * 2
	}
	if score < 0 {
		score = 0
	}

	return HealthReport{
		stats:                 stats
		module_cycles:         cycles.module_sccs.len
		symbol_cycles:         cycles.symbol_sccs.len
		max_lakos_level:       cycles.max_lakos_level
		upward_deps:           cycles.upward_deps
		ccd:                   cycles.ccd
		directed_modularity:   cycles.directed_modularity
		avg_main_seq_distance: cycles.avg_main_seq_distance
		dsm_edge_count:        cycles.dsm_edge_count
		dsm_matrix_sum:        cycles.dsm_matrix_sum
		dsm_conserved:         cycles.dsm_conserved
		avg_cc:                avg_cc
		max_cc:                max_cc
		max_cc_node:           max_cc_node
		duplicate_groups:      dup_groups.len
		top_duplicates:        top_dups
		top_risk_gaps:         top_risks
		dead_end_count:        dead_ends.len
		orphan_pub_count:      orphans.len
		health_score:          score
	}
}
