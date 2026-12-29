module main

import model
import crypto.sha256
import json2
import math
import os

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
pub fn analyze_cycles_and_levels(g model.SolutionGraph, idx &model.GraphIndex) model.CycleReport {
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
		if !n.is_test && n.kind in [model.node_kind_fn, model.node_kind_method] {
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
			if e.kind == model.edge_kind_calls && e.to != id {
				if dst := idx.nodes[e.to] {
					if !dst.is_test && dst.kind in [model.node_kind_fn, model.node_kind_method] {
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

	return model.CycleReport{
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
pub fn compute_main_sequence_metrics(g model.SolutionGraph, mod_nodes []string, mod_adj map[string][]string) ([]model.ModuleMainSeqMetric, f64, int, int) {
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
			if n.kind == model.node_kind_struct {
				if fg.module_name !in struct_sets {
					struct_sets[fg.module_name] = map[string]bool{}
				}
				struct_sets[fg.module_name][n.name] = true
			}
		}
	}
	mut metrics := []model.ModuleMainSeqMetric{cap: mod_nodes.len}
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
		metrics << model.ModuleMainSeqMetric{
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
pub fn build_dsm(nodes []string, adj map[string][]string) model.DsmReport {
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
	mut dsm := model.DsmReport{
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
pub fn verify_dsm_conservation(dsm model.DsmReport) bool {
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
pub fn build_health_report(g model.SolutionGraph, idx &model.GraphIndex, stats model.GraphStats) model.HealthReport {
	cycles := analyze_cycles_and_levels(g, idx)
	dead_ends, orphans, _ := check_invariants(idx, []string{}, false)

	mut total_cc := 0
	mut fn_count := 0
	mut max_cc := 0
	mut max_cc_node := ''
	mut hash_groups := map[string][]string{}
	mut risks := []model.RiskEntry{}

	for id, n in idx.nodes {
		if n.is_test || n.kind !in [model.node_kind_fn, model.node_kind_method] {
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
			if e.kind in [model.edge_kind_calls, model.edge_kind_fn_ref] {
				fan_in++
			}
			if e.kind == model.edge_kind_covers_test {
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
				risks << model.RiskEntry{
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

	mut dup_groups := []model.DuplicateGroup{}
	for h, list in hash_groups {
		if list.len >= 2 {
			mut sorted := list.clone()
			sorted.sort()
			dup_groups << model.DuplicateGroup{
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

	return model.HealthReport{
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

// =============================================================================
// Debt Register & ADR Front-Matter Validators (shared with graph_analysis_ext.v)
// =============================================================================

struct DebtRegisterMeta {
	baseline_id    string
	commit_sha     string
	tool_version   string
	entries_sha256 string
	scanned_count  int = -1
}

const canonical_debt_header = [
	'id',
	'category',
	'origin',
	'rule_id',
	'scope',
	'metric',
	'current',
	'ceiling',
	'severity',
	'consequence',
	'roi_evidence',
	'remediation',
	'owner',
	'target_phase',
	'remediation_due',
	'gate_cmd',
	'retirement_criterion',
	'adr_id',
	'measured_at_commit',
	'status',
]

const valid_debt_statuses = [
	'OPEN',
	'CLOSED',
	'WAIVED',
	'SUPERSEDED',
]

const valid_adr_statuses = [
	'Proposed',
	'Accepted',
	'Declined',
	'Withdrawn',
	'Deprecated',
	'Superseded',
	'Expired',
]

const required_adr_scalars = [
	'id',
	'type',
	'title',
	'status',
	'owner',
	'approver',
	'decision_date',
	'effective_date',
	'review_cadence',
	'validated_against_standard_version',
]

const required_adr_lists = [
	'affected_rules',
	'affected_gates',
	'debt_ids',
	'invalidation_triggers',
]

fn is_json_ws(b u8) bool {
	return b == ` ` || b == `\t` || b == `\n` || b == `\r`
}

fn is_json_int_delim(b u8) bool {
	return b == `,` || b == `}` || is_json_ws(b)
}

fn extract_json_strict_nonneg_int(raw string, key string) !int {
	needle := '"${key}"'
	mut i := 0
	mut in_str := false
	mut brace_depth := 0
	for i < raw.len {
		ch := raw[i]
		if in_str {
			if ch == `\\` && i + 1 < raw.len {
				i += 2
				continue
			}
			if ch == `"` {
				in_str = false
			}
			i++
			continue
		}
		if ch == `{` {
			brace_depth++
			i++
			continue
		}
		if ch == `}` {
			brace_depth--
			i++
			continue
		}
		if ch == `"` {
			if brace_depth == 1 && raw[i..].starts_with(needle) {
				mut p := i + needle.len
				for p < raw.len && is_json_ws(raw[p]) {
					p++
				}
				if p < raw.len && raw[p] == `:` {
					p++
					for p < raw.len && is_json_ws(raw[p]) {
						p++
					}
					start := p
					for p < raw.len && raw[p] >= `0` && raw[p] <= `9` {
						p++
					}
					if p == start {
						return error('JSON field "${key}" must be a non-negative integer')
					}
					if p < raw.len && !is_json_int_delim(raw[p]) {
						return error('JSON field "${key}" has trailing non-integer char')
					}
					return parse_nonneg_int_strict(raw[start..p])!
				}
			}
			in_str = true
			i++
			continue
		}
		i++
	}
	return error('JSON field "${key}" is missing')
}

fn validate_debt_register(debt_path string, meta_path string, today string, mut res ArchDagResult) {
	if debt_path.len == 0 || !os.is_file(debt_path) {
		res.errors << 'DEBT_MISSING: debt_register.tsv not found: ${debt_path}'
		return
	}
	raw := os.read_file(debt_path) or {
		res.errors << 'DEBT_READ_ERROR: ${debt_path}: ${err}'
		return
	}
	if raw.trim_space().len == 0 {
		res.errors << 'DEBT_EMPTY: ${debt_path} is empty'
		return
	}
	lines := split_lines_strict_lf(raw, debt_path) or {
		res.errors << 'DEBT_FORMAT_ERROR: ${err}'
		return
	}
	if lines.len == 0 {
		res.errors << 'DEBT_EMPTY: ${debt_path} has no header row'
		return
	}
	header := lines[0].split('\t')
	if header.len != canonical_debt_header.len {
		res.errors << 'DEBT_HEADER_COLS: ${debt_path}:1 expected ${canonical_debt_header.len} cols, got ${header.len}'
		return
	}
	for ci, exp_col in canonical_debt_header {
		if header[ci] != exp_col {
			res.errors << 'DEBT_HEADER_NAME: ${debt_path}:1 col ${ci + 1} expected ${exp_col}, got ${header[ci]}'
		}
	}
	mut seen_ids := map[string]bool{}
	mut row_count := 0
	for idx := 1; idx < lines.len; idx++ {
		ln := idx + 1
		line := lines[idx]
		if line.trim_space().len == 0 {
			res.errors << 'DEBT_BLANK_ROW: ${debt_path}:${ln} blank row forbidden'
			continue
		}
		cols := line.split('\t')
		if cols.len != canonical_debt_header.len {
			res.errors << 'DEBT_BAD_COLS: ${debt_path}:${ln} expected ${canonical_debt_header.len} cols, got ${cols.len}'
			continue
		}
		mut has_empty := false
		for ci, c in cols {
			if c.trim_space().len == 0 {
				res.errors << 'DEBT_EMPTY_FIELD: ${debt_path}:${ln} col ${ci + 1} (${canonical_debt_header[ci]}) is empty'
				has_empty = true
			}
		}
		if has_empty {
			continue
		}
		row_id := cols[0]
		if row_id in seen_ids {
			res.errors << 'DEBT_DUP_ID: ${debt_path}:${ln} duplicate id ${row_id}'
		}
		seen_ids[row_id] = true
		status := cols[19]
		if status !in valid_debt_statuses {
			res.errors << 'DEBT_BAD_STATUS: ${debt_path}:${ln} (${row_id}) invalid status "${status}"'
		}
		due := cols[14]
		if !is_valid_iso_date(due) {
			res.errors << 'DEBT_BAD_DUE_DATE: ${debt_path}:${ln} (${row_id}) invalid remediation_due: ${due}'
		} else if status == 'OPEN' && today > due {
			res.errors << 'DEBT_OVERDUE: ${debt_path}:${ln} (${row_id}) remediation_due=${due} < today=${today}'
		}
		row_count++
	}
	res.debt_rows = row_count
	if meta_path.len == 0 || !os.is_file(meta_path) {
		res.errors << 'DEBT_META_MISSING: debt_register.meta.json not found: ${meta_path}'
		return
	}
	meta_raw := os.read_file(meta_path) or {
		res.errors << 'DEBT_META_READ_ERROR: ${meta_path}: ${err}'
		return
	}
	meta := json2.decode[DebtRegisterMeta](meta_raw) or {
		res.errors << 'DEBT_META_JSON_ERROR: ${meta_path}: ${err}'
		return
	}
	if meta.baseline_id.trim_space().len == 0 {
		res.errors << 'DEBT_META_MISSING_FIELD: ${meta_path} requires baseline_id'
	}
	if !is_lower_hex_commit(meta.commit_sha) {
		res.errors << 'DEBT_META_BAD_COMMIT: ${meta_path} commit_sha must be 40 or 64 lowercase hex chars'
	}
	if meta.tool_version.trim_space().len == 0 {
		res.errors << 'DEBT_META_MISSING_FIELD: ${meta_path} requires tool_version'
	}
	if !is_lower_hex64(meta.entries_sha256) {
		res.errors << 'DEBT_META_BAD_SHA_FMT: ${meta_path} entries_sha256 must be 64 lowercase hex chars'
	} else {
		actual_sha := sha256.hexhash(raw)
		if actual_sha != meta.entries_sha256 {
			res.errors << 'DEBT_META_SHA_MISMATCH: ${meta_path} meta=${meta.entries_sha256} actual=${actual_sha}'
		}
	}
	strict_cnt := extract_json_strict_nonneg_int(meta_raw, 'scanned_count') or {
		res.errors << 'DEBT_META_BAD_COUNT: ${meta_path} ${err}'
		return
	}
	if meta.scanned_count < 0 || meta.scanned_count != strict_cnt {
		res.errors << 'DEBT_META_BAD_COUNT: ${meta_path} scanned_count invalid (${meta.scanned_count})'
	} else if strict_cnt != row_count {
		res.errors << 'DEBT_META_COUNT_MISMATCH: ${meta_path} scanned_count=${strict_cnt} actual=${row_count}'
	}
}

fn strip_yaml_inline_comment(s string) string {
	mut in_single := false
	mut in_double := false
	for i := 0; i < s.len; i++ {
		ch := s[i]
		if in_double {
			if ch == `\\` && i + 1 < s.len {
				i++
			} else if ch == `"` {
				in_double = false
			}
		} else if in_single {
			if ch == `'` {
				in_single = false
			}
		} else if ch == `"` {
			in_double = true
		} else if ch == `'` {
			in_single = true
		} else if ch == `#` && (i == 0 || s[i - 1] == ` ` || s[i - 1] == `\t`) {
			return s[0..i].trim_space()
		}
	}
	return s.trim_space()
}

fn strip_yaml_quotes(s string) string {
	t := s.trim_space()
	if t.len >= 2 && ((t[0] == `"` && t[t.len - 1] == `"`) || (t[0] == `'` && t[t.len - 1] == `'`)) {
		return t[1..t.len - 1].trim_space()
	}
	return t
}

fn validate_adr_front_matter(adr_dir string, today string, mut res ArchDagResult) {
	if !os.is_dir(adr_dir) {
		res.infos << 'INFO [adr] absent: ${adr_dir} (0 ADR files)'
		return
	}
	entries := os.ls(adr_dir) or {
		res.errors << 'ADR_DIR_ERROR: ${adr_dir}: ${err}'
		return
	}
	mut adr_files := []string{}
	for name in entries {
		if name.starts_with('ADR-') && name.ends_with('.md') {
			adr_files << name
		}
	}
	adr_files.sort()
	res.adr_files = adr_files.len
	if adr_files.len == 0 {
		res.infos << 'INFO [adr] 0 ADR-*.md files in ${adr_dir}'
		return
	}
	for fname in adr_files {
		fpath := os.join_path(adr_dir, fname)
		raw := os.read_file(fpath) or {
			res.errors << 'ADR_READ_ERROR: ${fpath}: ${err}'
			continue
		}
		lines := split_lines_strict_lf(raw, fpath) or {
			res.errors << 'ADR_FORMAT_ERROR: ${err}'
			continue
		}
		if lines.len < 3 || lines[0].trim_space() != '---' {
			res.errors << 'ADR_MISSING_FRONT_MATTER: ${fpath} must start with --- delimiter'
			continue
		}
		mut close_idx := -1
		for i := 1; i < lines.len; i++ {
			if lines[i].trim_space() == '---' {
				close_idx = i
				break
			}
		}
		if close_idx == -1 {
			res.errors << 'ADR_UNCLOSED_FRONT_MATTER: ${fpath} missing closing --- delimiter'
			continue
		}
		mut fields := map[string]string{}
		mut lists := map[string][]string{}
		mut seen_keys := map[string]bool{}
		mut cur_list_key := ''
		for i := 1; i < close_idx; i++ {
			trimmed := strip_yaml_inline_comment(lines[i])
			if trimmed.len == 0 {
				continue
			}
			if trimmed.starts_with('- ') && cur_list_key.len > 0 {
				item := strip_yaml_quotes(trimmed[2..])
				if item.len > 0 {
					lists[cur_list_key] << item
				}
				continue
			}
			colon := trimmed.index(':') or {
				res.errors << 'ADR_BAD_LINE: ${fpath}:${i + 1} invalid front-matter line'
				cur_list_key = ''
				continue
			}
			k := trimmed[0..colon].trim_space()
			v := trimmed[colon + 1..].trim_space()
			if k in seen_keys {
				res.errors << 'ADR_DUP_KEY: ${fpath}:${i + 1} duplicate front-matter key "${k}"'
			}
			seen_keys[k] = true
			if v.len == 0 {
				cur_list_key = k
				lists[k] = []string{}
			} else if v.starts_with('[') && v.ends_with(']') {
				cur_list_key = ''
				inner := v[1..v.len - 1].trim_space()
				mut items := []string{}
				if inner.len > 0 {
					for part in inner.split(',') {
						clean_p := strip_yaml_quotes(part)
						if clean_p.len > 0 {
							items << clean_p
						}
					}
				}
				lists[k] = items
			} else {
				cur_list_key = ''
				fields[k] = strip_yaml_quotes(v)
			}
		}
		for req_k in required_adr_scalars {
			if (fields[req_k] or { '' }).len == 0 {
				res.errors << 'ADR_MISSING_FIELD: ${fpath} missing mandatory field "${req_k}"'
			}
		}
		for req_l in required_adr_lists {
			if (lists[req_l] or { []string{} }).len == 0 {
				if req_l == 'invalidation_triggers' {
					res.errors << 'ADR_MISSING_TRIGGERS: ${fpath} requires non-empty invalidation_triggers'
				} else {
					res.errors << 'ADR_MISSING_FIELD: ${fpath} requires non-empty list "${req_l}"'
				}
			}
		}
		for dk in ['decision_date', 'effective_date'] {
			dv := fields[dk] or { '' }
			if dv.len > 0 && !is_valid_iso_date(dv) {
				res.errors << 'ADR_BAD_DATE: ${fpath} invalid ${dk} "${dv}"'
			}
		}
		status := fields['status'] or { '' }
		if status.len > 0 && status !in valid_adr_statuses {
			res.errors << 'ADR_BAD_STATUS: ${fpath} invalid status "${status}"'
		}
		adr_type := (fields['type'] or { '' }).to_lower()
		rules := lists['affected_rules'] or { []string{} }
		mut is_sec_rule := false
		mut is_corr_rule := false
		for rl in rules {
			if rl.starts_with('SEC-') || rl.starts_with('PRV-') {
				is_sec_rule = true
			}
			if rl.starts_with('CON-') {
				is_corr_rule = true
			}
		}
		wcls := (fields['waiver_class'] or { '' }).to_lower()
		is_sec_or_corr := is_sec_rule || is_corr_rule || wcls in ['security', 'correctness']
		needs_distinct := adr_type in ['waiver', 'security', 'breaking', 'breaking-change']
			|| is_sec_rule || is_corr_rule
		owner := fields['owner'] or { '' }
		approver := fields['approver'] or { '' }
		if needs_distinct && owner.len > 0 && approver.len > 0
			&& owner.to_lower() == approver.to_lower() {
			res.errors << 'ADR_SELF_APPROVAL: ${fpath} ${adr_type} owner and approver must be distinct'
		}
		if adr_type == 'waiver' {
			exp := fields['expires_on'] or { '' }
			eff := fields['effective_date'] or { '' }
			if exp.len == 0 {
				res.errors << 'ADR_WAIVER_NO_EXPIRY: ${fpath} waiver requires expires_on'
			} else if !is_valid_iso_date(exp) {
				res.errors << 'ADR_WAIVER_BAD_EXPIRY: ${fpath} invalid expires_on "${exp}"'
			} else {
				if status == 'Accepted' && today > exp {
					res.errors << 'ADR_WAIVER_EXPIRED: ${fpath} Accepted waiver expired on ${exp} (today=${today})'
				}
				if eff.len > 0 && is_valid_iso_date(eff) {
					dur := iso_date_to_days(exp) - iso_date_to_days(eff)
					cap := if is_sec_or_corr { 30 } else { 90 }
					if dur < 0 {
						res.errors << 'ADR_WAIVER_BAD_WINDOW: ${fpath} expires_on ${exp} precedes effective_date ${eff}'
					} else if dur > cap {
						res.errors << 'ADR_WAIVER_TOO_LONG: ${fpath} waiver duration ${dur}d exceeds ${cap}d cap'
					}
				}
			}
		}
	}
}
