// Scope: Extended graph-analysis primitives for es-solution-graph: worktree root
// validation, byte-level file-drift verification, iterative Euler-tour dominators,
// dynamic-boundary continuation reporting, compact member index, and twin-name
// dead-code attribution (never suppressing genuinely dead private functions).
module main

import crypto.sha256
import os
import strings

pub struct WorktreeCheck {
pub:
	canonical_root  string
	is_worktree     bool
	borrowed_parent string
	warning         string
}

pub struct FileDriftEntry {
pub:
	rel    string
	status string // 'current' | 'changed' | 'missing' | 'unknown'
}

pub struct FileDriftReport {
pub mut:
	current int
	changed int
	missing int
	unknown int
	entries []FileDriftEntry
}

pub struct DynamicBoundarySite {
pub:
	node_id      string
	file         string
	line         int
	kind         string // 'fn_ref' | 'ffi_boundary' | 'route_dispatch'
	targets      []string
	total_target int
}

pub struct DynamicBoundaryReport {
pub mut:
	total_sites int
	shown_sites int
	sites       []DynamicBoundarySite
}

pub struct CompactMemberEntry {
pub:
	owner_id string
	names    string
	lines    string
}

pub struct DeadCodeAttribution {
pub:
	node_id       string
	classification string // 'unreferenced' | 'twin_candidate'
	twin_matches  []string
	reason        string
}

pub struct EulerDominators {
pub:
	entry    string
	node_idx map[string]int
	idom     []int
	dom_pre  []int
	dom_post []int
}

pub fn (d &EulerDominators) dominates(a string, b string) bool {
	ai := d.node_idx[a] or { return false }
	bi := d.node_idx[b] or { return false }
	if d.dom_pre[ai] < 0 || d.dom_pre[bi] < 0 {
		return false
	}
	return d.dom_pre[ai] <= d.dom_pre[bi] && d.dom_post[bi] <= d.dom_post[ai]
}

// validate_repo_root verifies the root exists, is a directory, resolves canonically,
// and detects nested git worktree layouts that risk reading a parent checkout's index.
pub fn validate_repo_root(repo_root string) !WorktreeCheck {
	trimmed := repo_root.trim_space()
	if trimmed.len == 0 {
		return error('empty repository root')
	}
	if !os.exists(trimmed) {
		return error('repository root does not exist: ${trimmed}')
	}
	if !os.is_dir(trimmed) {
		return error('repository root is not a directory: ${trimmed}')
	}
	canon := os.real_path(trimmed)
	mut is_wt := false
	mut borrowed := ''
	mut warn := ''
	git_path := os.join_path(canon, '.git')
	if os.is_file(git_path) {
		is_wt = true
		raw := os.read_file(git_path) or { '' }
		for ln in raw.split_into_lines() {
			t := ln.trim_space()
			if t.starts_with('gitdir:') {
				gdir := t['gitdir:'.len..].trim_space()
				if gdir.contains('/.git/worktrees/') {
					parent := gdir.all_before('/.git/worktrees/')
					if parent.len > 0 && canon.starts_with(parent + '/') {
						borrowed = parent
						warn = 'nested worktree inside main checkout ${parent}; verify cache path isolation'
					}
				}
			}
		}
	}
	return WorktreeCheck{
		canonical_root:  canon
		is_worktree:     is_wt
		borrowed_parent: borrowed
		warning:         warn
	}
}

// file_drift_status computes byte-level SHA-256 drift against the cached graph digest.
pub fn file_drift_status(abs_path string, cached_sha256 string) string {
	if cached_sha256.len == 0 {
		return 'unknown'
	}
	if !os.exists(abs_path) {
		return 'missing'
	}
	if !os.is_file(abs_path) {
		return 'unknown'
	}
	data := os.read_bytes(abs_path) or { return 'unknown' }
	cur := sha256.sum(data).hex()
	return if cur == cached_sha256 { 'current' } else { 'changed' }
}

pub fn check_graph_file_drift(repo_root string, g SolutionGraph) FileDriftReport {
	mut rep := FileDriftReport{}
	mut keys := g.files.keys()
	keys.sort()
	for rel in keys {
		fg := g.files[rel]
		abs := os.join_path(repo_root, rel)
		status := file_drift_status(abs, fg.sha256)
		match status {
			'current' { rep.current++ }
			'changed' {
				rep.changed++
				rep.entries << FileDriftEntry{
					rel:    rel
					status: status
				}
			}
			'missing' {
				rep.missing++
				rep.entries << FileDriftEntry{
					rel:    rel
					status: status
				}
			}
			else {
				rep.unknown++
				rep.entries << FileDriftEntry{
					rel:    rel
					status: status
				}
			}
		}
	}
	return rep
}

// build_dynamic_boundary_report lists indirect dispatch boundaries (fn_ref, FFI,
// route handlers) with capped target previews alongside true total counts.
pub fn build_dynamic_boundary_report(idx &GraphIndex, max_sites int, max_targets int) DynamicBoundaryReport {
	mut sites := []DynamicBoundarySite{}
	mut ids := idx.nodes.keys()
	ids.sort()
	for id in ids {
		n := idx.nodes[id]
		if n.is_test || n.kind !in [node_kind_fn, node_kind_method] {
			continue
		}
		mut fn_refs := []string{}
		mut ffi_refs := []string{}
		mut route_refs := []string{}
		for e in idx.out_edges[id] {
			if e.kind == edge_kind_fn_ref {
				fn_refs << e.to
			} else if e.kind == edge_kind_ffi_binds {
				ffi_refs << e.to
			} else if e.kind == edge_kind_handles_route {
				route_refs << e.to
			}
		}
		if fn_refs.len > 0 {
			fn_refs.sort()
			lim := if max_targets > 0 && fn_refs.len > max_targets {
				max_targets
			} else {
				fn_refs.len
			}
			sites << DynamicBoundarySite{
				node_id:      id
				file:         n.file
				line:         n.line
				kind:         'fn_ref'
				targets:      fn_refs[..lim].clone()
				total_target: fn_refs.len
			}
		}
		if ffi_refs.len > 0 {
			ffi_refs.sort()
			lim := if max_targets > 0 && ffi_refs.len > max_targets {
				max_targets
			} else {
				ffi_refs.len
			}
			sites << DynamicBoundarySite{
				node_id:      id
				file:         n.file
				line:         n.line
				kind:         'ffi_boundary'
				targets:      ffi_refs[..lim].clone()
				total_target: ffi_refs.len
			}
		}
		if route_refs.len > 0 {
			route_refs.sort()
			lim := if max_targets > 0 && route_refs.len > max_targets {
				max_targets
			} else {
				route_refs.len
			}
			sites << DynamicBoundarySite{
				node_id:      id
				file:         n.file
				line:         n.line
				kind:         'route_dispatch'
				targets:      route_refs[..lim].clone()
				total_target: route_refs.len
			}
		}
	}
	total := sites.len
	shown := if max_sites > 0 && total > max_sites { max_sites } else { total }
	return DynamicBoundaryReport{
		total_sites: total
		shown_sites: shown
		sites:       sites[..shown].clone()
	}
}

// build_compact_member_index packs struct fields/methods into concise per-owner
// single-line descriptors (name list + delta line offsets) to avoid bloat.
pub fn build_compact_member_index(idx &GraphIndex) []CompactMemberEntry {
	mut owners := map[string][]GraphNode{}
	for _, n in idx.nodes {
		if n.kind == node_kind_field {
			owner := if dot := n.id.index('.') {
				n.id[..dot]
			} else {
				n.file
			}
			owners[owner] << n
		}
	}
	mut owner_keys := owners.keys()
	owner_keys.sort()
	mut out := []CompactMemberEntry{cap: owner_keys.len}
	for ok in owner_keys {
		mut members := owners[ok].clone()
		members.sort(a.line < b.line)
		mut name_sb := strings.new_builder(64)
		mut line_sb := strings.new_builder(32)
		mut prev_line := 0
		for i, m in members {
			if i > 0 {
				name_sb.write_u8(` `)
				line_sb.write_u8(` `)
			}
			short_name := m.id.all_after_last('.')
			name_sb.write_string(short_name)
			if i == 0 {
				line_sb.write_string('${m.line}')
			} else {
				delta := m.line - prev_line
				line_sb.write_string('+${delta}')
			}
			prev_line = m.line
		}
		out << CompactMemberEntry{
			owner_id: ok
			names:    name_sb.str()
			lines:    line_sb.str()
		}
	}
	return out
}

// attribute_dead_code_candidates separates factual unreferenced candidates from
// twin-name collision candidates where a same-named symbol in another scope has
// incoming call edges. Never suppresses genuinely dead private functions.
pub fn attribute_dead_code_candidates(idx &GraphIndex, orphan_ids []string) []DeadCodeAttribution {
	mut live_by_short := map[string][]string{}
	for id, n in idx.nodes {
		if n.is_test || n.kind !in [node_kind_fn, node_kind_method] {
			continue
		}
		mut has_live_caller := false
		for e in idx.in_edges[id] {
			if e.kind in [edge_kind_calls, edge_kind_fn_ref] {
				has_live_caller = true
				break
			}
		}
		if has_live_caller {
			short := id.all_after_last('.').all_after_last(':')
			live_by_short[short] << id
		}
	}
	mut out := []DeadCodeAttribution{cap: orphan_ids.len}
	for oid in orphan_ids {
		short := oid.all_after_last('.').all_after_last(':')
		mut twins := []string{}
		if list := live_by_short[short] {
			for t in list {
				if t != oid {
					twins << t
				}
			}
		}
		twins.sort()
		if twins.len > 0 {
			out << DeadCodeAttribution{
				node_id:        oid
				classification: 'twin_candidate'
				twin_matches:   twins
				reason:         'same-name live symbol exists in another scope; verify manually before removing'
			}
		} else {
			out << DeadCodeAttribution{
				node_id:        oid
				classification: 'unreferenced'
				twin_matches:   []string{}
				reason:         '0 incoming non-test call edges and no same-name live twin'
			}
		}
	}
	return out
}

fn dom_intersect(a_in int, b_in int, idom []int, rpo_pos []int) int {
	mut a := a_in
	mut b := b_in
	for a != b {
		for rpo_pos[a] > rpo_pos[b] {
			a = idom[a]
		}
		for rpo_pos[b] > rpo_pos[a] {
			b = idom[b]
		}
	}
	return a
}

// compute_euler_dominators computes iterative reverse-postorder immediate dominators
// and Euler tour pre/post intervals for O(1) dominance queries (zero recursion).
pub fn compute_euler_dominators(entry string, nodes []string, adj map[string][]string) EulerDominators {
	n := nodes.len
	mut node_idx := map[string]int{}
	for i, name in nodes {
		node_idx[name] = i
	}
	if n == 0 || entry !in node_idx {
		return EulerDominators{
			entry:    entry
			node_idx: node_idx
			idom:     []int{len: n, init: -1}
			dom_pre:  []int{len: n, init: -1}
			dom_post: []int{len: n, init: -1}
		}
	}
	entry_i := node_idx[entry]
	mut out_adj := [][]int{len: n}
	mut preds := [][]int{len: n}
	for i, name in nodes {
		if nbrs := adj[name] {
			mut seen := map[int]bool{}
			for nb in nbrs {
				if j := node_idx[nb] {
					if j !in seen {
						seen[j] = true
						out_adj[i] << j
						preds[j] << i
					}
				}
			}
		}
	}

	// Iterative DFS to build postorder -> RPO.
	mut visited := []bool{len: n, init: false}
	mut postorder := []int{cap: n}
	mut dfs_node := [entry_i]
	mut dfs_edge := [0]
	visited[entry_i] = true
	for dfs_node.len > 0 {
		top := dfs_node.len - 1
		v := dfs_node[top]
		ei := dfs_edge[top]
		if ei < out_adj[v].len {
			dfs_edge[top] = ei + 1
			w := out_adj[v][ei]
			if !visited[w] {
				visited[w] = true
				dfs_node << w
				dfs_edge << 0
			}
		} else {
			dfs_node.pop()
			dfs_edge.pop()
			postorder << v
		}
	}
	mut rpo := []int{cap: postorder.len}
	for k := postorder.len - 1; k >= 0; k-- {
		rpo << postorder[k]
	}
	mut rpo_pos := []int{len: n, init: -1}
	for pos, v in rpo {
		rpo_pos[v] = pos
	}

	// Iterative immediate-dominator fixed point.
	mut idom := []int{len: n, init: -1}
	idom[entry_i] = entry_i
	mut changed := true
	for changed {
		changed = false
		for v in rpo {
			if v == entry_i {
				continue
			}
			mut new_idom := -1
			for p in preds[v] {
				if idom[p] == -1 {
					continue
				}
				if new_idom == -1 {
					new_idom = p
				} else {
					new_idom = dom_intersect(p, new_idom, idom, rpo_pos)
				}
			}
			if new_idom != -1 && new_idom != idom[v] {
				idom[v] = new_idom
				changed = true
			}
		}
	}

	// Build dominator tree children and compute iterative Euler tour pre/post.
	mut children := [][]int{len: n}
	for v := 0; v < n; v++ {
		if v != entry_i && idom[v] >= 0 {
			children[idom[v]] << v
		}
	}
	mut dom_pre := []int{len: n, init: -1}
	mut dom_post := []int{len: n, init: -1}
	mut timer := 0
	mut t_node := [entry_i]
	mut t_edge := [0]
	dom_pre[entry_i] = timer
	timer++
	for t_node.len > 0 {
		top := t_node.len - 1
		v := t_node[top]
		ci := t_edge[top]
		if ci < children[v].len {
			t_edge[top] = ci + 1
			ch := children[v][ci]
			dom_pre[ch] = timer
			timer++
			t_node << ch
			t_edge << 0
		} else {
			dom_post[v] = timer - 1
			t_node.pop()
			t_edge.pop()
		}
	}
	return EulerDominators{
		entry:    entry
		node_idx: node_idx
		idom:     idom
		dom_pre:  dom_pre
		dom_post: dom_post
	}
}
