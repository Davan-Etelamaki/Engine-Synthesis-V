// Scope: Unit and adversarial tests for L5.2a graph-analysis extensions:
// iterative Tarjan SCC on deep chains, twin-name dead-code attribution,
// byte-level file-drift verification, worktree root guard, Euler-tour
// dominators, dynamic-boundary reporting, compact member index, and batch git
// blob reads via `git cat-file --batch`.
module main

import checks
import model
import crypto.sha256
import os

fn test_iterative_tarjan_deep_chain_and_cycle() {
	n := 5000
	mut nodes := []string{cap: n}
	mut adj := map[string][]string{}
	for i := 0; i < n; i++ {
		nodes << 'n_${i}'
	}
	for i := 0; i < n - 1; i++ {
		adj['n_${i}'] = ['n_${i + 1}']
	}
	// Close a 3-node cycle at the bottom of a 5000-deep chain.
	adj['n_${n - 1}'] = ['n_${n - 3}']
	sccs := iterative_tarjan_sccs(nodes, adj)
	mut multi := [][]string{}
	for c in sccs {
		if c.len > 1 {
			multi << c
		}
	}
	assert multi.len == 1, 'expected 1 multi-node SCC, got ${multi.len}'
	assert multi[0] == ['n_4997', 'n_4998', 'n_4999']
}

fn test_euler_tour_dominators_diamond_and_deep_chain() {
	nodes := ['entry', 'left', 'right', 'merge', 'exit']
	adj := {
		'entry': ['left', 'right']
		'left':  ['merge']
		'right': ['merge']
		'merge': ['exit']
	}
	dom := compute_euler_dominators('entry', nodes, adj)
	assert dom.dominates('entry', 'exit')
	assert dom.dominates('entry', 'left')
	assert dom.dominates('merge', 'exit')
	assert !dom.dominates('left', 'merge')
	assert !dom.dominates('right', 'merge')
	assert !dom.dominates('exit', 'merge')

	// Deep 3000-node chain proves zero recursion stack overflow.
	mut chain := []string{cap: 3000}
	mut cadj := map[string][]string{}
	for i := 0; i < 3000; i++ {
		chain << 'c_${i}'
	}
	for i := 0; i < 2999; i++ {
		cadj['c_${i}'] = ['c_${i + 1}']
	}
	cdom := compute_euler_dominators('c_0', chain, cadj)
	assert cdom.dominates('c_0', 'c_2999')
	assert cdom.dominates('c_1500', 'c_2999')
	assert !cdom.dominates('c_2999', 'c_1500')
}

fn test_twin_name_dead_code_attribution() {
	mut g := model.SolutionGraph{
		files: map[string]model.FileGraph{}
	}
	g.files['src/a/a.v'] = model.FileGraph{
		path:        'src/a/a.v'
		module_name: 'a'
		nodes:       [
			model.GraphNode{
				id:   'fn:a.entry'
				kind: model.node_kind_fn
				name: 'entry'
				file: 'src/a/a.v'
				line: 1
			},
			model.GraphNode{
				id:   'fn:a.helper'
				kind: model.node_kind_fn
				name: 'helper'
				file: 'src/a/a.v'
				line: 5
			},
		]
		edges:       [
			model.GraphEdge{
				from: 'fn:a.entry'
				to:   'fn:a.helper'
				kind: model.edge_kind_calls
				file: 'src/a/a.v'
				line: 2
			},
		]
	}
	g.files['src/b/b.v'] = model.FileGraph{
		path:        'src/b/b.v'
		module_name: 'b'
		nodes:       [
			model.GraphNode{
				id:   'fn:b.helper'
				kind: model.node_kind_fn
				name: 'helper'
				file: 'src/b/b.v'
				line: 3
			},
			model.GraphNode{
				id:   'fn:b.truly_dead'
				kind: model.node_kind_fn
				name: 'truly_dead'
				file: 'src/b/b.v'
				line: 9
			},
		]
	}
	idx := build_graph_index(g)
	attrs := attribute_dead_code_candidates(&idx, ['fn:b.helper', 'fn:b.truly_dead'])
	assert attrs.len == 2
	assert attrs[0].node_id == 'fn:b.helper'
	assert attrs[0].classification == 'twin_candidate'
	assert attrs[0].twin_matches == ['fn:a.helper']
	assert attrs[1].node_id == 'fn:b.truly_dead'
	assert attrs[1].classification == 'unreferenced'
	assert attrs[1].twin_matches.len == 0
}

fn test_file_drift_and_worktree_guard() {
	dir := os.join_path(os.temp_dir(), 'es_sg_ext_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { assert false }
	defer {
		os.rmdir_all(dir) or {}
	}
	// Worktree guard rejects empty, missing, and non-directory paths.
	if _ := validate_repo_root('') {
		assert false, 'empty root must fail'
	}
	if _ := validate_repo_root(os.join_path(dir, 'nope')) {
		assert false, 'missing root must fail'
	}
	f_cur := os.join_path(dir, 'cur.v')
	os.write_file(f_cur, 'module main\n') or { assert false }
	if _ := validate_repo_root(f_cur) {
		assert false, 'file root must fail'
	}
	wt := validate_repo_root(dir) or {
		assert false, 'valid dir failed: ${err}'
		return
	}
	assert wt.canonical_root.len > 0 && !wt.is_worktree

	// Nested borrowed worktree detection.
	nested := os.join_path(dir, '.worktrees', 'feat')
	os.mkdir_all(nested) or { assert false }
	os.write_file(os.join_path(nested, '.git'), 'gitdir: ${dir}/.git/worktrees/feat\n') or { assert false }
	nwt := validate_repo_root(nested) or {
		assert false, 'nested worktree check failed: ${err}'
		return
	}
	assert nwt.is_worktree && nwt.borrowed_parent == os.real_path(dir) && nwt.warning.len > 0

	// Byte-level file-drift check.
	f_chg := os.join_path(dir, 'chg.v')
	os.write_file(f_chg, 'v1') or { assert false }
	h_cur := sha256.sum('module main\n'.bytes()).hex()
	h_old := sha256.sum('v0'.bytes()).hex()
	mut g := model.SolutionGraph{
		files: map[string]model.FileGraph{}
	}
	g.files['cur.v'] = model.FileGraph{ path: 'cur.v', sha256: h_cur }
	g.files['chg.v'] = model.FileGraph{ path: 'chg.v', sha256: h_old }
	g.files['gone.v'] = model.FileGraph{ path: 'gone.v', sha256: h_old }
	g.files['unk.v'] = model.FileGraph{ path: 'unk.v', sha256: '' }
	rep := check_graph_file_drift(dir, g)
	assert rep.current == 1 && rep.changed == 1 && rep.missing == 1 && rep.unknown == 1
}

fn test_dynamic_boundaries_and_compact_member_index() {
	mut g := model.SolutionGraph{
		files: map[string]model.FileGraph{}
	}
	g.files['src/s/s.v'] = model.FileGraph{
		path:        'src/s/s.v'
		module_name: 's'
		nodes:       [
			model.GraphNode{ id: 'fn:s.dispatch', kind: model.node_kind_fn, name: 'dispatch', file: 'src/s/s.v', line: 10 },
			model.GraphNode{ id: 'fn:s.h1', kind: model.node_kind_fn, name: 'h1', file: 'src/s/s.v', line: 20 },
			model.GraphNode{ id: 'fn:s.h2', kind: model.node_kind_fn, name: 'h2', file: 'src/s/s.v', line: 30 },
			model.GraphNode{ id: 'struct:s.Cfg.alpha', kind: model.node_kind_field, name: 'alpha', file: 'src/s/s.v', line: 2 },
			model.GraphNode{ id: 'struct:s.Cfg.beta', kind: model.node_kind_field, name: 'beta', file: 'src/s/s.v', line: 5 },
		]
		edges:       [
			model.GraphEdge{ from: 'fn:s.dispatch', to: 'fn:s.h1', kind: model.edge_kind_fn_ref, file: 'src/s/s.v', line: 11 },
			model.GraphEdge{ from: 'fn:s.dispatch', to: 'fn:s.h2', kind: model.edge_kind_fn_ref, file: 'src/s/s.v', line: 12 },
		]
	}
	idx := build_graph_index(g)
	drep := build_dynamic_boundary_report(&idx, 10, 1)
	assert drep.total_sites == 1 && drep.shown_sites == 1
	assert drep.sites[0].kind == 'fn_ref'
	assert drep.sites[0].total_target == 2 && drep.sites[0].targets.len == 1

	cm := build_compact_member_index(&idx)
	assert cm.len == 1
	assert cm[0].names == 'alpha beta'
	assert cm[0].lines == '2 +3'
}

fn test_read_git_head_blobs_batch() {
	dir := os.join_path(os.temp_dir(), 'es_sg_batch_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { assert false }
	defer {
		os.rmdir_all(dir) or {}
	}
	assert os.exec(['git', '-C', dir, 'init', '-q']).exit_code == 0
	assert os.exec(['git', '-C', dir, 'config', 'user.email', 'test@example.invalid']).exit_code == 0
	assert os.exec(['git', '-C', dir, 'config', 'user.name', 'test']).exit_code == 0
	os.write_file(os.join_path(dir, 'a.v'), 'module a\npub fn fa() {}\n') or { assert false }
	os.write_file(os.join_path(dir, 'b.v'), 'module b\npub fn fb() {}\n') or { assert false }
	assert os.exec(['git', '-C', dir, 'add', 'a.v', 'b.v']).exit_code == 0
	assert os.exec(['git', '-C', dir, 'commit', '-q', '-m', 'init']).exit_code == 0
	blobs := checks.read_git_head_blobs_batch(dir, ['a.v', 'missing.v', 'b.v']) or {
		assert false, 'read_git_head_blobs_batch failed: ${err}'
		return
	}
	assert blobs['a.v'] == 'module a\npub fn fa() {}\n'
	assert blobs['b.v'] == 'module b\npub fn fb() {}\n'
	assert 'missing.v' !in blobs

	// Sabotage: non-git directory MUST fail closed instead of returning empty map.
	non_git := os.join_path(os.temp_dir(), 'es_sg_nongit_${os.getpid()}')
	if os.exists(non_git) {
		os.rmdir_all(non_git) or { panic(err) }
	}
	os.mkdir_all(non_git) or { assert false }
	defer {
		if os.exists(non_git) {
			os.rmdir_all(non_git) or { panic(err) }
		}
	}
	if _ := checks.read_git_head_blobs_batch(non_git, ['a.v']) {
		assert false, 'non-git dir must fail closed in read_git_head_blobs_batch'
	}
}

fn test_visibility_downgrade_interface_and_fail_closed_surface() {
	head_src := 'module demo\npub interface Reader {\n\tread() int\n}\n'
	work_src := 'module demo\ninterface Reader {\n\tread() int\n}\n'
	diags := checks.compare_visibility_downgrades(head_src, work_src, 'src/demo/reader.v')
	assert diags.len == 1 && diags[0].check_id == checks.check_visibility_downgrade
	assert diags[0].fn_id == 'interface:Reader'

	// Missing required surface files MUST emit fail-closed error diagnostics.
	empty_dir := os.join_path(os.temp_dir(), 'es_sg_empty_${os.getpid()}')
	os.rmdir_all(empty_dir) or {}
	os.mkdir_all(empty_dir) or { assert false }
	defer {
		os.rmdir_all(empty_dir) or {}
	}
	g := model.SolutionGraph{
		repo_root: empty_dir
		files:     map[string]model.FileGraph{}
	}
	idx := build_graph_index(g)
	mut reg := checks.new_check_registry('', '')
	sdiags := checks.run_surface_checks(g, &idx, mut reg)
	assert sdiags.len >= 3, 'expected >= 3 fail-closed surface errors on empty repo, got ${sdiags.len}'
	for d in sdiags {
		assert d.severity == 'error'
	}
}

fn test_unbounded_cache_zero_limit_default_cap_fallback() {
	// Positive: default-const fallback `if p.max_fds > 0 { p.max_fds } else { default_cap }` -> 0 diagnostics.
	good_src := [
		'module storage',
		'const default_seg_fd_pool_cap = 64',
		'struct Pool {',
		'mut:',
		'\tmax_fds int',
		'\tentries map[string]int',
		'}',
		'fn (mut p Pool) put_cache(k string, v int) {',
		'\tcap_fds := if p.max_fds > 0 { p.max_fds } else { default_seg_fd_pool_cap }',
		'\tfor p.entries.len >= cap_fds {',
		'\t\tbreak',
		'\t}',
		'\tp.entries[k] = v',
		'}',
	].join('\n') + '\n'
	good_fg := extract_text_ast('src/storage/good_pool.v', good_src, 'sha_good')
	mut good_hits := 0
	for d in good_fg.diagnostics {
		if d.check_id == checks.check_unbounded_cache_zero_limit {
			good_hits++
		}
	}
	assert good_hits == 0, 'default-const fallback falsely flagged as unbounded-cache-zero-limit: ${good_fg.diagnostics}'

	// Sabotage: bare `if p.max_fds > 0 { ... }` with no else branch -> MUST flag RED.
	bad_src := [
		'module storage',
		'struct Pool {',
		'mut:',
		'\tmax_fds int',
		'\tentries map[string]int',
		'}',
		'fn (mut p Pool) put_cache(k string, v int) {',
		'\tif p.max_fds > 0 {',
		'\t\tp.entries.delete(k)',
		'\t}',
		'\tp.entries[k] = v',
		'}',
	].join('\n') + '\n'
	bad_fg := extract_text_ast('src/storage/bad_pool.v', bad_src, 'sha_bad')
	mut bad_hits := 0
	for d in bad_fg.diagnostics {
		if d.check_id == checks.check_unbounded_cache_zero_limit {
			bad_hits++
		}
	}
	assert bad_hits == 1, 'bare limit > 0 guard without else must flag unbounded-cache-zero-limit, got ${bad_hits}'
}
