// Scope: Extended graph-analysis primitives for es-solution-graph: worktree root
// validation, byte-level file-drift verification, iterative Euler-tour dominators,
// dynamic-boundary continuation reporting, compact member index, and twin-name
// dead-code attribution (never suppressing genuinely dead private functions).
module main

import checks
import model
import crypto.sha256
import os
import strings
import time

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

pub fn check_graph_file_drift(repo_root string, g model.SolutionGraph) FileDriftReport {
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
pub fn build_dynamic_boundary_report(idx &model.GraphIndex, max_sites int, max_targets int) DynamicBoundaryReport {
	mut sites := []DynamicBoundarySite{}
	mut ids := idx.nodes.keys()
	ids.sort()
	for id in ids {
		n := idx.nodes[id]
		if n.is_test || n.kind !in [model.node_kind_fn, model.node_kind_method] {
			continue
		}
		mut fn_refs := []string{}
		mut ffi_refs := []string{}
		mut route_refs := []string{}
		for e in idx.out_edges[id] {
			if e.kind == model.edge_kind_fn_ref {
				fn_refs << e.to
			} else if e.kind == model.edge_kind_ffi_binds {
				ffi_refs << e.to
			} else if e.kind == model.edge_kind_handles_route {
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
pub fn build_compact_member_index(idx &model.GraphIndex) []CompactMemberEntry {
	mut owners := map[string][]model.GraphNode{}
	for _, n in idx.nodes {
		if n.kind == model.node_kind_field {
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
pub fn attribute_dead_code_candidates(idx &model.GraphIndex, orphan_ids []string) []DeadCodeAttribution {
	mut live_by_short := map[string][]string{}
	for id, n in idx.nodes {
		if n.is_test || n.kind !in [model.node_kind_fn, model.node_kind_method] {
			continue
		}
		mut has_live_caller := false
		for e in idx.in_edges[id] {
			if e.kind in [model.edge_kind_calls, model.edge_kind_fn_ref] {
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

// =============================================================================
// Architectural DAG, Shrink-Only Denylist, Debt Register & ADR Validators
// =============================================================================

pub struct ArchDagConfig {
pub:
	repo_root     string
	allowed_edges string
	edge_denylist string
	debt_register string
	debt_meta     string
	adr_dir       string
	today         string
}

pub struct ArchDagResult {
pub mut:
	pkg_count      int
	edge_count     int
	allowed_count  int
	denylist_count int
	shrink_ready   int
	debt_rows      int
	adr_files      int
	errors         []string
	infos          []string
}

struct EdgeDenylistMeta {
mut:
	baseline_id        string
	commit_sha         string
	tool_version       string
	entries_sha256     string
	scanned_count      int = -1
	scanned_count_seen bool
}

struct EdgeDenylistEntry {
	src_pkg      string
	dst_pkg      string
	reason       string
	owner        string
	target_phase string
	target_date  string
	commit_sha   string
}

struct PkgEdge {
	src_pkg  string
	dst_pkg  string
	location string
}

fn is_valid_iso_date(s string) bool {
	if s.len != 10 || s[4] != `-` || s[7] != `-` {
		return false
	}
	for i, ch in s.bytes() {
		if i == 4 || i == 7 {
			continue
		}
		if ch < `0` || ch > `9` {
			return false
		}
	}
	y := s[0..4].int()
	m := s[5..7].int()
	d := s[8..10].int()
	if y < 2000 || m < 1 || m > 12 || d < 1 {
		return false
	}
	leap := (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
	max_d := match m {
		1, 3, 5, 7, 8, 10, 12 { 31 }
		4, 6, 9, 11 { 30 }
		2 { if leap { 29 } else { 28 } }
		else { 0 }
	}
	return d <= max_d
}

fn iso_date_to_days(s string) int {
	mut y := s[0..4].int()
	m := s[5..7].int()
	d := s[8..10].int()
	if m <= 2 {
		y--
	}
	era := y / 400
	yoe := y - era * 400
	mp := if m > 2 { m - 3 } else { m + 9 }
	doy := (153 * mp + 2) / 5 + d - 1
	doe := yoe * 365 + yoe / 4 - yoe / 100 + doy
	return era * 146097 + doe - 719468
}

fn is_lower_hex_len(s string, want_len int) bool {
	if s.len != want_len {
		return false
	}
	for ch in s.bytes() {
		if !((ch >= `0` && ch <= `9`) || (ch >= `a` && ch <= `f`)) {
			return false
		}
	}
	return true
}

fn is_lower_hex64(s string) bool {
	return is_lower_hex_len(s, 64)
}

fn is_lower_hex_commit(s string) bool {
	return is_lower_hex_len(s, 40) || is_lower_hex_len(s, 64)
}

fn parse_nonneg_int_strict(s string) !int {
	if s.len == 0 {
		return error('empty integer')
	}
	if s.len > 1 && s[0] == `0` {
		return error('leading zero forbidden in integer "${s}"')
	}
	mut acc := i64(0)
	for ch in s.bytes() {
		if ch < `0` || ch > `9` {
			return error('non-digit in integer "${s}"')
		}
		acc = acc * 10 + i64(ch - `0`)
		if acc > 2147483647 {
			return error('integer overflow "${s}"')
		}
	}
	return int(acc)
}

fn is_integration_pkg(pkg string) bool {
	return pkg == 'integration' || pkg.starts_with('integration/')
}

fn is_valid_pkg_name(name string) bool {
	if name.len == 0 || name.starts_with('/') || name.ends_with('/') {
		return false
	}
	if name.contains('..') || name.contains('*') || name.contains('{') || name.contains('}') {
		return false
	}
	if name.contains(' ') || name.contains('\t') || name.contains('\\') {
		return false
	}
	for seg in name.split('/') {
		if seg.len == 0 || seg == '.' {
			return false
		}
	}
	return true
}

fn split_lines_strict_lf(raw string, label string) ![]string {
	if raw.contains('\r') {
		return error('CRLF line endings forbidden in ${label}')
	}
	mut lines := raw.split('\n')
	if lines.len > 0 && lines[lines.len - 1] == '' {
		lines.pop()
	}
	return lines
}

fn load_allowed_edges_manifest(path string) !map[string]bool {
	if !os.is_file(path) {
		return error('MANIFEST_MISSING: allowed_edges.manifest not found: ${path}')
	}
	raw := os.read_file(path) or {
		return error('MANIFEST_READ_ERROR: ${path}: ${err}')
	}
	if raw.trim_space().len == 0 {
		return error('MANIFEST_EMPTY: allowed_edges.manifest is empty: ${path}')
	}
	lines := split_lines_strict_lf(raw, path)!
	mut allowed := map[string]bool{}
	for idx, line in lines {
		ln := idx + 1
		trimmed := line.trim_space()
		if trimmed.len == 0 || trimmed.starts_with('#') {
			continue
		}
		if line.contains('*') || line.contains('{') || line.contains('}') || line.contains('..') {
			return error('MANIFEST_RANGE_GRANT: ${path}:${ln} forbids wildcards/braces/ranges: ${line}')
		}
		cols := line.split('\t')
		if cols.len != 2 {
			return error('MANIFEST_BAD_COLS: ${path}:${ln} expected 2 tab-separated cols, got ${cols.len}')
		}
		src_pkg := cols[0]
		dst_pkg := cols[1]
		if !is_valid_pkg_name(src_pkg) || !is_valid_pkg_name(dst_pkg) {
			return error('MANIFEST_BAD_PKG: ${path}:${ln} invalid package name in ${src_pkg} -> ${dst_pkg}')
		}
		if src_pkg == dst_pkg {
			return error('MANIFEST_SELF_EDGE: ${path}:${ln} self-edge forbidden: ${src_pkg}')
		}
		key := '${src_pkg}\t${dst_pkg}'
		if key in allowed {
			return error('MANIFEST_DUP_EDGE: ${path}:${ln} duplicate edge: ${src_pkg} -> ${dst_pkg}')
		}
		allowed[key] = true
	}
	if allowed.len == 0 {
		return error('MANIFEST_EMPTY: allowed_edges.manifest defines 0 edges: ${path}')
	}
	return allowed
}

fn load_edge_denylist_baseline(path string) !(EdgeDenylistMeta, []EdgeDenylistEntry, map[string]int) {
	if !os.is_file(path) {
		return error('DENYLIST_MISSING: edge_denylist.baseline not found: ${path}')
	}
	raw := os.read_file(path) or {
		return error('DENYLIST_READ_ERROR: ${path}: ${err}')
	}
	if raw.trim_space().len == 0 {
		return error('DENYLIST_EMPTY: edge_denylist.baseline is empty: ${path}')
	}
	lines := split_lines_strict_lf(raw, path)!
	mut meta := EdgeDenylistMeta{}
	mut entries := []EdgeDenylistEntry{}
	mut entry_idx := map[string]int{}
	mut data_lines := []string{}
	for idx, line in lines {
		ln := idx + 1
		if line.starts_with('#') {
			body := line[1..].trim_space()
			colon := body.index(':') or { continue }
			k := body[0..colon].trim_space()
			v := body[colon + 1..].trim_space()
			match k {
				'baseline_id' { meta.baseline_id = v }
				'commit_sha' { meta.commit_sha = v }
				'tool_version' { meta.tool_version = v }
				'entries_sha256' { meta.entries_sha256 = v }
				'scanned_count' {
					cnt := parse_nonneg_int_strict(v) or {
						return error('DENYLIST_BAD_COUNT: ${path}:${ln} invalid scanned_count: ${err}')
					}
					meta.scanned_count = cnt
					meta.scanned_count_seen = true
				}
				else {}
			}
			continue
		}
		if line.trim_space().len == 0 {
			continue
		}
		cols := line.split('\t')
		if cols.len != 7 {
			return error('DENYLIST_BAD_COLS: ${path}:${ln} expected 7 tab-separated cols, got ${cols.len}')
		}
		for ci, c in cols {
			if c.trim_space().len == 0 {
				return error('DENYLIST_EMPTY_FIELD: ${path}:${ln} column ${ci + 1} is empty')
			}
		}
		src_pkg := cols[0]
		dst_pkg := cols[1]
		if !is_valid_pkg_name(src_pkg) || !is_valid_pkg_name(dst_pkg) {
			return error('DENYLIST_BAD_PKG: ${path}:${ln} invalid package name in ${src_pkg} -> ${dst_pkg}')
		}
		if src_pkg == dst_pkg {
			return error('DENYLIST_SELF_EDGE: ${path}:${ln} self-edge forbidden: ${src_pkg}')
		}
		if !is_valid_iso_date(cols[5]) {
			return error('DENYLIST_BAD_DATE: ${path}:${ln} invalid target_date: ${cols[5]}')
		}
		if !is_lower_hex_commit(cols[6]) {
			return error('DENYLIST_BAD_COMMIT: ${path}:${ln} invalid commit_sha: ${cols[6]}')
		}
		key := '${src_pkg}\t${dst_pkg}'
		if key in entry_idx {
			return error('DENYLIST_DUP_EDGE: ${path}:${ln} duplicate edge: ${src_pkg} -> ${dst_pkg}')
		}
		entry_idx[key] = entries.len
		entries << EdgeDenylistEntry{
			src_pkg:      src_pkg
			dst_pkg:      dst_pkg
			reason:       cols[2]
			owner:        cols[3]
			target_phase: cols[4]
			target_date:  cols[5]
			commit_sha:   cols[6]
		}
		data_lines << line
	}
	if meta.baseline_id.len == 0 || meta.commit_sha.len == 0 || meta.tool_version.len == 0
		|| meta.entries_sha256.len == 0 || !meta.scanned_count_seen {
		return error('DENYLIST_MISSING_HEADER: ${path} requires baseline_id, commit_sha, tool_version, scanned_count, entries_sha256')
	}
	if !is_lower_hex_commit(meta.commit_sha) {
		return error('DENYLIST_BAD_COMMIT: ${path} header commit_sha must be 40 or 64 lowercase hex chars')
	}
	if !is_lower_hex64(meta.entries_sha256) {
		return error('DENYLIST_BAD_SHA_FMT: ${path} entries_sha256 must be 64 lowercase hex chars')
	}
	payload := if data_lines.len > 0 { data_lines.join('\n') + '\n' } else { '' }
	computed_sha := sha256.hexhash(payload)
	if computed_sha != meta.entries_sha256 {
		return error('DENYLIST_SHA_MISMATCH: ${path} header=${meta.entries_sha256} computed=${computed_sha}')
	}
	if meta.scanned_count != entries.len {
		return error('DENYLIST_COUNT_MISMATCH: ${path} scanned_count=${meta.scanned_count} actual=${entries.len}')
	}
	return meta, entries, entry_idx
}

fn collect_prod_v_files_recursive(cur_dir string, mut out []string) ! {
	entries := os.ls(cur_dir) or {
		return error('SCAN_DIR_ERROR: failed to list ${cur_dir}: ${err}')
	}
	mut sorted := entries.clone()
	sorted.sort()
	for name in sorted {
		full := os.join_path(cur_dir, name)
		if os.is_dir(full) {
			collect_prod_v_files_recursive(full, mut out)!
		} else if name.ends_with('.v') && !name.ends_with('_test.v') {
			out << full
		}
	}
}

struct VImportTarget {
	line int
	mod  string
}

fn extract_v_import_targets(raw string) []VImportTarget {
	mut out := []VImportTarget{}
	mut block_depth := 0
	mut str_quote := u8(0)
	mut str_is_raw := false
	for idx, line in raw.split('\n') {
		mut cleaned := strings.new_builder(line.len)
		mut j := 0
		for j < line.len {
			ch := line[j]
			if block_depth > 0 {
				if ch == `/` && j + 1 < line.len && line[j + 1] == `*` {
					block_depth++
					j += 2
				} else if ch == `*` && j + 1 < line.len && line[j + 1] == `/` {
					block_depth--
					if block_depth == 0 {
						cleaned.write_u8(` `)
					}
					j += 2
				} else {
					j++
				}
				continue
			}
			if str_quote != 0 {
				if !str_is_raw && ch == `\\` && j + 1 < line.len {
					j += 2
					continue
				}
				if ch == str_quote {
					str_quote = 0
					str_is_raw = false
				}
				j++
				continue
			}
			if ch == `/` && j + 1 < line.len && line[j + 1] == `/` {
				break
			}
			if ch == `/` && j + 1 < line.len && line[j + 1] == `*` {
				block_depth++
				j += 2
				continue
			}
			if (ch == `r` || ch == `R`) && j + 1 < line.len && (line[j + 1] == `'` || line[j + 1] == `"`)
				&& (j == 0 || !checks.is_ident_char(line[j - 1])) {
				str_quote = line[j + 1]
				str_is_raw = true
				j += 2
				continue
			}
			if ch == `'` || ch == `"` || ch == `\`` {
				str_quote = ch
				str_is_raw = false
				j++
				continue
			}
			cleaned.write_u8(ch)
			j++
		}
		trimmed := cleaned.str().trim_space()
		if trimmed.starts_with('import ') || trimmed.starts_with('import\t') {
			rest := trimmed['import'.len..].trim_space()
			mut end := 0
			for end < rest.len && rest[end] != ` ` && rest[end] != `\t` && rest[end] != `{`
				&& rest[end] != `;` {
				end++
			}
			if end > 0 {
				out << VImportTarget{
					line: idx + 1
					mod:  rest[0..end]
				}
			}
		}
	}
	return out
}

fn scan_prod_pkg_edges(repo_root string) !([]string, []PkgEdge, map[string][]string) {
	src_dir := os.join_path(repo_root, 'src')
	if !os.is_dir(src_dir) {
		return []string{}, []PkgEdge{}, map[string][]string{}
	}
	mut prod_files := []string{}
	collect_prod_v_files_recursive(src_dir, mut prod_files)!
	mut all_pkgs := map[string]bool{}
	mut prod_pkgs := map[string]bool{}
	mut file_pkgs := []string{cap: prod_files.len}
	for abs_p in prod_files {
		raw_dir := os.dir(model.rel_path_from(src_dir, abs_p))
		pkg := if raw_dir == '.' || raw_dir == '' { 'main' } else { raw_dir }
		all_pkgs[pkg] = true
		if !is_integration_pkg(pkg) {
			prod_pkgs[pkg] = true
		}
		file_pkgs << pkg
	}
	mut seen_edges := map[string]bool{}
	mut edges := []PkgEdge{}
	mut adj := map[string][]string{}
	for fi, abs_p in prod_files {
		src_pkg := file_pkgs[fi]
		if is_integration_pkg(src_pkg) {
			continue
		}
		rel_f := model.rel_path_from(repo_root, abs_p)
		raw := os.read_file(abs_p) or {
			return error('SCAN_READ_ERROR: ${rel_f}: ${err}')
		}
		for imp in extract_v_import_targets(raw) {
			norm := imp.mod.replace('.', '/')
			mut dst_pkg := ''
			if norm in all_pkgs {
				dst_pkg = norm
			} else {
				mut prefix := norm
				for prefix.contains('/') {
					prefix = prefix.all_before_last('/')
					if prefix in all_pkgs {
						dst_pkg = prefix
						break
					}
				}
			}
			if dst_pkg.len == 0 || dst_pkg == src_pkg {
				continue
			}
			key := '${src_pkg}\t${dst_pkg}'
			if key !in seen_edges {
				seen_edges[key] = true
				edges << PkgEdge{
					src_pkg:  src_pkg
					dst_pkg:  dst_pkg
					location: '${rel_f}:${imp.line}'
				}
				adj[src_pkg] << dst_pkg
			}
		}
	}
	mut pkg_nodes := prod_pkgs.keys()
	pkg_nodes.sort()
	for k in pkg_nodes {
		if k in adj {
			adj[k].sort()
		}
	}
	edges.sort_with_compare(fn (a &PkgEdge, b &PkgEdge) int {
		if a.src_pkg != b.src_pkg {
			return if a.src_pkg < b.src_pkg { -1 } else { 1 }
		}
		if a.dst_pkg != b.dst_pkg {
			return if a.dst_pkg < b.dst_pkg { -1 } else { 1 }
		}
		return 0
	})
	return pkg_nodes, edges, adj
}

pub fn evaluate_arch_dag(cfg ArchDagConfig) ArchDagResult {
	mut res := ArchDagResult{}
	today := if cfg.today.len > 0 {
		cfg.today
	} else {
		now := time.utc()
		'${now.year:04d}-${now.month:02d}-${now.day:02d}'
	}
	if !is_valid_iso_date(today) {
		res.errors << 'INVALID_TODAY: ${today} (expected YYYY-MM-DD)'
		return res
	}
	mut allowed_ok := true
	allowed := load_allowed_edges_manifest(cfg.allowed_edges) or {
		res.errors << err.msg()
		allowed_ok = false
		map[string]bool{}
	}
	res.allowed_count = allowed.len

	mut denylist_ok := true
	_, deny_entries, deny_idx := load_edge_denylist_baseline(cfg.edge_denylist) or {
		res.errors << err.msg()
		denylist_ok = false
		EdgeDenylistMeta{}, []EdgeDenylistEntry{}, map[string]int{}
	}
	res.denylist_count = deny_entries.len

	pkg_nodes, edges, pkg_adj := scan_prod_pkg_edges(cfg.repo_root) or {
		res.errors << err.msg()
		[]string{}, []PkgEdge{}, map[string][]string{}
	}
	res.pkg_count = pkg_nodes.len
	res.edge_count = edges.len

	sccs := iterative_tarjan_sccs(pkg_nodes, pkg_adj)
	for comp in sccs {
		if comp.len >= 2 {
			res.errors << 'PKG_CYCLE: ${comp.join(' <-> ')}'
		}
	}

	if allowed_ok && denylist_ok {
		mut live_set := map[string]bool{}
		for e in edges {
			key := '${e.src_pkg}\t${e.dst_pkg}'
			live_set[key] = true
			if key !in allowed && key !in deny_idx {
				res.errors << 'ILLEGAL_EDGE: ${e.src_pkg} -> ${e.dst_pkg} (${e.location}) not in allowed_edges.manifest or edge_denylist.baseline'
			}
		}
		for de in deny_entries {
			key := '${de.src_pkg}\t${de.dst_pkg}'
			if key in allowed {
				res.errors << 'CONFLICT_EDGE: ${de.src_pkg} -> ${de.dst_pkg} appears in both allowed_edges.manifest and edge_denylist.baseline'
			}
			if key !in live_set {
				res.shrink_ready++
				res.infos << 'INFO [shrink-ready] edge_denylist: ${de.src_pkg} -> ${de.dst_pkg} no longer exists in code (owner=${de.owner}, target_phase=${de.target_phase})'
			}
			if today > de.target_date {
				res.errors << 'STALE_BASELINE: edge_denylist ${de.src_pkg} -> ${de.dst_pkg} past target_date=${de.target_date} (today=${today})'
			}
		}
	}

	validate_debt_register(cfg.debt_register, cfg.debt_meta, today, mut res)
	if cfg.adr_dir.len > 0 {
		validate_adr_front_matter(cfg.adr_dir, today, mut res)
	}
	return res
}

pub fn run_arch_dag_check(cfg ArchDagConfig) int {
	res := evaluate_arch_dag(cfg)
	println('=== es-solution-graph --arch-dag ===')
	println('pkgs=${res.pkg_count} edges=${res.edge_count} allowed=${res.allowed_count} denylist=${res.denylist_count} shrink_ready=${res.shrink_ready} debt_rows=${res.debt_rows} adr_files=${res.adr_files}')
	for info in res.infos {
		println(info)
	}
	for e in res.errors {
		code := e.all_before(':')
		detail := e.all_after(':').trim_space()
		eprintln('FAIL [${code}] ${detail}')
	}
	if res.errors.len > 0 {
		eprintln('VERDICT: ARCH-DAG RED (${res.errors.len} error(s))')
		return 1
	}
	println('VERDICT: ARCH-DAG GREEN (0 errors)')
	return 0
}
