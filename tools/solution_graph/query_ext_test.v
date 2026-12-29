// Scope: Positive and sabotage unit tests for WP-06b solution_graph upgrades:
// transactional partial cache invalidation + flock, strict seed resolution
// (exit codes 3/4 + via_file:via_lines), suppression audit, AST branch-guards,
// C include_report, JSONL fixit expect guards, refgraph, and PageRank.
module main

import checks
import model
import math
import os

fn test_transactional_partial_cache_invalidation_and_lock() {
	dir := os.join_path(os.temp_dir(), 'es_sg_pcache_${os.getpid()}')
	if os.exists(dir) {
		os.rmdir_all(dir) or { panic(err) }
	}
	os.mkdir_all(os.join_path(dir, 'src')) or { assert false }
	defer {
		if os.exists(dir) {
			os.rmdir_all(dir) or { panic(err) }
		}
	}
	os.write_file(os.join_path(dir, 'src/keep.v'), 'module m\n') or { assert false }
	cache_path := os.join_path(dir, '.v3cache/sg.json')
	mut g := model.SolutionGraph{
		schema_version: model.graph_schema_version
		repo_root:      dir
		files:          {
			'src/keep.v':    model.FileGraph{
				path:           'src/keep.v'
				sha256:         'aaa'
				api_sig_sha256: 'bbb'
				parse_ok:       true
			}
			'src/gone.v':    model.FileGraph{
				path:           'src/gone.v'
				sha256:         'ccc'
				api_sig_sha256: 'ddd'
				parse_ok:       true
			}
			'src/nostr.v':   model.FileGraph{
				path:           'src/nostr.v'
				sha256:         'eee'
				api_sig_sha256: ''
				parse_ok:       true
			}
		}
	}
	os.write_file(os.join_path(dir, 'src/nostr.v'), 'module m\n') or { assert false }
	save_cached_graph(cache_path, g) or {
		assert false, 'save_cached_graph failed: ${err}'
		return
	}
	res := load_session_cached_graph(cache_path, dir)
	assert res.kind == .stale_structure, 'expected stale_structure, got ${res.kind}'
	assert 'STALE_NAME:src/gone.v' in res.stale_entries
	assert 'STALE_STRUCTURE:src/nostr.v' in res.stale_entries
	loaded := res.graph or {
		assert false, 'partial graph must still be returned'
		return
	}
	assert 'src/keep.v' in loaded.files
	assert 'src/gone.v' !in loaded.files
	assert 'src/nostr.v' !in loaded.files

	// Only STALE_NAME when gone.v is removed and nostr.v is omitted.
	g2 := model.SolutionGraph{
		schema_version: model.graph_schema_version
		repo_root:      dir
		files:          {
			'src/keep.v': model.FileGraph{ path: 'src/keep.v', sha256: 'aaa', api_sig_sha256: 'bbb', parse_ok: true }
			'src/gone.v': model.FileGraph{ path: 'src/gone.v', sha256: 'ccc', api_sig_sha256: 'ddd', parse_ok: true }
		}
	}
	save_cached_graph(cache_path, g2) or { assert false }
	res2 := load_session_cached_graph(cache_path, dir)
	assert res2.kind == .stale_name
}

fn test_strict_seed_resolution_exit_codes_and_via_metadata() {
	g := model.SolutionGraph{
		files: {
			'src/a/a.v': model.FileGraph{
				path:        'src/a/a.v'
				module_name: 'a'
				nodes:       [
					model.GraphNode{ id: 'fn:a.dup', kind: model.node_kind_fn, name: 'dup', module_name: 'a', file: 'src/a/a.v', line: 10, end_line: 20 },
					model.GraphNode{ id: 'fn:a.uniq', kind: model.node_kind_fn, name: 'uniq', module_name: 'a', file: 'src/a/a.v', line: 30, end_line: 30 },
				]
			}
			'src/b/b.v': model.FileGraph{
				path:        'src/b/b.v'
				module_name: 'b'
				nodes:       [
					model.GraphNode{ id: 'fn:b.dup', kind: model.node_kind_fn, name: 'dup', module_name: 'b', file: 'src/b/b.v', line: 5, end_line: 9 },
				]
			}
		}
	}
	idx := build_graph_index(g)
	r_miss := resolve_seed_strict(&idx, 'no_such_sym')
	assert r_miss.exit_rc == model.exit_seed_not_found && r_miss.matches.len == 0

	r_amb := resolve_seed_strict(&idx, 'dup')
	assert r_amb.exit_rc == model.exit_seed_ambiguous && r_amb.matches.len == 2

	r_exact := resolve_seed_strict(&idx, 'fn:a.dup')
	assert r_exact.exit_rc == 0 && r_exact.matches.len == 1
	assert r_exact.matches[0].via_file == 'src/a/a.v'
	assert r_exact.matches[0].via_lines == '10-20'

	r_uniq := resolve_seed_strict(&idx, 'uniq')
	assert r_uniq.exit_rc == 0 && r_uniq.matches[0].via_lines == '30'
}

fn test_branch_guards_suppressions_include_report_fixits_refgraph_pagerank() {
	dir := os.join_path(os.temp_dir(), 'es_sg_qext_${os.getpid()}')
	if os.exists(dir) {
		os.rmdir_all(dir) or { panic(err) }
	}
	os.mkdir_all(os.join_path(dir, 'src/demo')) or { assert false }
	os.mkdir_all(os.join_path(dir, 'kernels/include')) or { assert false }
	os.mkdir_all(os.join_path(dir, 'kernels/cpu')) or { assert false }
	os.mkdir_all(os.join_path(dir, 'scripts')) or { assert false }
	defer {
		if os.exists(dir) {
			os.rmdir_all(dir) or { panic(err) }
		}
	}

	// 1. Branch guards AST extraction.
	v_src := [
		'module demo',
		'// es-ignore: some-rule',
		'pub fn check_val(flag bool, unused_x int) int {',
		'\tmut seen_ids := map[string]bool{}',
		'\tif !flag {',
		'\t\treturn 0',
		'\t}',
		'\tseen_ids["a"] = true',
		'\t_ = os.read_file("x") or { }',
		'\treturn 1',
		'}',
	].join('\n') + '\n'
	os.write_file(os.join_path(dir, 'src/demo/alpha_core.v'), v_src) or { assert false }
	guards := extract_branch_guards_from_source('src/demo/alpha_core.v', v_src)
	assert guards.len == 1
	assert guards[0].is_negated
	assert guards[0].fn_name == 'check_val'

	// 2. Suppression audit.
	sups := audit_suppression_sites(dir)
	mut kinds := map[string]bool{}
	for s in sups {
		kinds[s.kind] = true
	}
	assert kinds['inline_ignore'] && kinds['seen_guard'] && kinds['silent_or']

	// 3. C include_report: used, unused, and missing.
	os.write_file(os.join_path(dir, 'kernels/include/used_hdr.h'), 'int used_fn(void);\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, 'kernels/include/unused_hdr.h'), 'int never_used_fn(void);\n') or {
		assert false
	}
	os.write_file(os.join_path(dir, 'kernels/cpu/unit.c'), '#include "used_hdr.h"\n#include "unused_hdr.h"\n#include "missing_hdr.h"\nint call_it(void) { return used_fn(); }\n') or {
		assert false
	}
	ireps := build_include_report(dir, []string{})
	assert ireps.len == 1
	assert ireps[0].missing_headers == ['missing_hdr.h']
	assert ireps[0].unused_headers == ['unused_hdr.h']

	// 4. JSONL fixits expect guard.
	fixits := build_fixits_jsonl([
		model.CheckDiagnostic{
			check_id: checks.check_unused_param
			severity: 'warn'
			file:     'src/demo/alpha_core.v'
			line:     3
			message:  'unused parameter `unused_x`'
		},
		model.CheckDiagnostic{
			check_id: 'other-check'
			severity: 'error'
			file:     'src/demo/alpha_core.v'
			line:     5
			message:  'manual fix'
		},
	], dir)
	assert fixits.len == 2
	assert fixits[0].applies && fixits[0].replacement.contains('_unused_x ')
	assert validate_fixit_expect(fixits[0], 'pub fn check_val(flag bool, unused_x int) int {')
	assert !validate_fixit_expect(fixits[0], 'pub fn check_val(flag bool, renamed int) int {')
	assert !fixits[1].applies

	// 5. Basename token refgraph.
	os.write_file(os.join_path(dir, 'scripts/run_alpha.sh'), '#!/usr/bin/env bash\necho alpha_core\n') or {
		assert false
	}
	redges := build_basename_refgraph(dir, ['src/demo/alpha_core.v', 'scripts/run_alpha.sh'])
	assert redges.len == 1 && redges[0].from_file == 'scripts/run_alpha.sh'
		&& redges[0].to_file == 'src/demo/alpha_core.v' && redges[0].token == 'alpha_core'

	// 6. Personalized PageRank mass conservation and ordering (seed > direct caller > transitive).
	pg := model.SolutionGraph{
		files: {
			'src/p/p.v': model.FileGraph{
				path:        'src/p/p.v'
				module_name: 'p'
				nodes:       [
					model.GraphNode{ id: 'fn:p.seed', kind: model.node_kind_fn, name: 'seed', file: 'src/p/p.v', line: 1 },
					model.GraphNode{ id: 'fn:p.caller1', kind: model.node_kind_fn, name: 'caller1', file: 'src/p/p.v', line: 5 },
					model.GraphNode{ id: 'fn:p.caller2', kind: model.node_kind_fn, name: 'caller2', file: 'src/p/p.v', line: 9 },
				]
				edges:       [
					model.GraphEdge{ from: 'fn:p.caller1', to: 'fn:p.seed', kind: model.edge_kind_calls, file: 'src/p/p.v', line: 6 },
					model.GraphEdge{ from: 'fn:p.caller2', to: 'fn:p.caller1', kind: model.edge_kind_calls, file: 'src/p/p.v', line: 10 },
				]
			}
		}
	}
	pidx := build_graph_index(pg)
	ranked := personalized_pagerank(&pidx, ['fn:p.seed'], 0.15, 60)
	assert ranked.len == 3
	assert ranked[0].node_id == 'fn:p.seed'
	assert ranked[1].node_id == 'fn:p.caller1'
	assert ranked[2].node_id == 'fn:p.caller2'
	mut mass := 0.0
	for r in ranked {
		mass += r.score
	}
	assert math.abs(mass - 1.0) < 1e-9, 'PageRank mass must conserve to 1.0, got ${mass}'
}
