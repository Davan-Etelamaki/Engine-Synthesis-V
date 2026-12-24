module main

import json2
import os
import time

fn print_usage() {
	println('Usage: es-solution-graph <command> [options]')
	println('Commands:')
	println('  --build                 Build or incrementally update .v3cache/solution_graph.json')
	println('  --diff                  Incremental diff report + graph invariants (non-zero on violations)')
	println('  --affected <sym|file>   Reverse impact set reachable from <sym|file>')
	println('  --affected-tests        Print *_test.v files impacted by dirty git files (or --files=...)')
	println('  --explain <sym|file>    Detailed node card (CC, callers, callees, fields, CUDA, tests)')
	println('  --path <from> <to>      Shortest directed path between two symbols/files')
	println('  --cycles                Iterative Tarjan SCC cycles + Lakos levelization')
	println('  --health                Composite quality health summary + test-gap risk ranking')
	println('  --audit                 Full-solution deep AST/CFG/flow/perf audit report')
	println('  --treemap-json <path>   Emit hierarchical treemap JSON (or - for stdout)')
	println('  --export-dot <path>     Emit weighted call-graph DOT with sqrt heat coloring')
	println('  --self-test             Run positive GREEN + sabotage RED proofs')
	println('Options:')
	println('  --full                  Force full cold rebuild (ignore cache)')
	println('  --incremental           Explicit incremental mode (default)')
	println('  --root=<dir>            Repository root (default: .)')
	println('  --cache=<path>          Cache file path (default: <root>/.v3cache/solution_graph.json)')
	println('  --files=<a.v,b.v>       Explicit changed file list for --affected-tests')
	println('  --project-tree=<m1,m2>  Filter treemap/DOT projection to specific modules')
	println('  --overlay-trace=<json>  Overlay /v1/admin/trace/account JSON hits onto graph')
	println('  --checks=<glob,...>     Glob filter for CheckRegistry checks (e.g. cfg-*,perf-*)')
	println('  --exclude-paths=<globs> Glob filter to exclude paths from diagnostics')
	println('  --profile-checks        Print per-check microsecond timings')
	println('  --git-diff              Filter diagnostics to git diff -U0 HEAD changed lines')
	println('  --line-filter=<spec>    Filter diagnostics to file.v:start-end,...')
	println('  --json                  Emit machine-readable JSON output')
}

fn main() {
	args := os.args[1..]
	if args.len == 0 || '--help' in args || '-h' in args {
		print_usage()
		return
	}

	mut cmd := ''
	mut arg1 := ''
	mut arg2 := ''
	mut repo_root := '.'
	mut cache_override := ''
	mut explicit_files := []string{}
	mut force_full := false
	mut json_out := false
	mut checks_spec := ''
	mut exclude_spec := ''
	mut profile_checks := false
	mut use_git_diff := false
	mut line_filter_spec := ''
	mut project_tree_mods := []string{}
	mut overlay_trace_path := ''

	mut i := 0
	for i < args.len {
		a := args[i]
		match a {
			'--build', '--diff', '--affected-tests', '--cycles', '--health', '--audit', '--self-test' {
				cmd = a
			}
			'--affected', '--explain', '--treemap-json', '--export-dot' {
				cmd = a
				if i + 1 < args.len && !args[i + 1].starts_with('--') {
					i++
					arg1 = args[i]
				}
			}
			'--path' {
				cmd = a
				if i + 2 < args.len {
					arg1 = args[i + 1]
					arg2 = args[i + 2]
					i += 2
				}
			}
			'--full' {
				force_full = true
			}
			'--incremental' {
				force_full = false
			}
			'--json' {
				json_out = true
			}
			'--profile-checks' {
				profile_checks = true
			}
			'--git-diff' {
				use_git_diff = true
			}
			'--overlay-trace' {
				if i + 1 < args.len {
					i++
					overlay_trace_path = args[i]
				}
			}
			'--project-tree' {
				if i + 1 < args.len {
					i++
					for m in args[i].split(',') {
						t := m.trim_space()
						if t.len > 0 {
							project_tree_mods << t
						}
					}
				}
			}
			else {
				if a.starts_with('--root=') {
					repo_root = a['--root='.len..]
				} else if a.starts_with('--cache=') {
					cache_override = a['--cache='.len..]
				} else if a.starts_with('--checks=') {
					checks_spec = a['--checks='.len..]
				} else if a.starts_with('--exclude-paths=') {
					exclude_spec = a['--exclude-paths='.len..]
				} else if a.starts_with('--line-filter=') {
					line_filter_spec = a['--line-filter='.len..]
				} else if a.starts_with('--overlay-trace=') {
					overlay_trace_path = a['--overlay-trace='.len..]
				} else if a.starts_with('--project-tree=') {
					for m in a['--project-tree='.len..].split(',') {
						t := m.trim_space()
						if t.len > 0 {
							project_tree_mods << t
						}
					}
				} else if a.starts_with('--files=') {
					raw := a['--files='.len..]
					for f in raw.split(',') {
						t := f.trim_space()
						if t.len > 0 {
							explicit_files << t
						}
					}
				}
			}
		}
		i++
	}

	if cmd == '--self-test' {
		exit(run_self_test())
	}
	if cmd.len == 0 {
		print_usage()
		exit(1)
	}

	cache_path := if cache_override.len > 0 {
		cache_override
	} else {
		os.join_path(repo_root, '.v3cache/solution_graph.json')
	}
	receipt_dir := os.getenv('ESV_BEHAVIORAL_RECEIPT_DIR')

	sw := time.new_stopwatch()
	prev := if force_full { none } else { load_cached_graph(cache_path) }
	mut g, mut stats := build_or_update_graph(repo_root, prev, force_full, receipt_dir)
	prev_file_count := if p := prev { p.files.len } else { -1 }
	cache_dirty := prev == none || stats.parsed_files > 0 || prev_file_count != g.files.len
	if (cmd in ['--build', '--diff'] || prev == none) && cache_dirty {
		save_cached_graph(cache_path, g) or {
			eprintln('ERROR: failed to save graph cache ${cache_path}: ${err}')
			exit(1)
		}
	}
	if overlay_trace_path.len > 0 {
		snap := load_trace_overlay(overlay_trace_path) or {
			eprintln('ERROR: failed to load trace overlay ${overlay_trace_path}: ${err}')
			exit(1)
		}
		_ = apply_trace_overlay(mut g, snap)
	}
	stats.elapsed_ms = f64(sw.elapsed().microseconds()) / 1000.0

	match cmd {
		'--build' {
			if json_out {
				println(json2.encode(stats))
			} else {
				println('=== es-solution-graph --build ===')
				println('cache: ${cache_path}')
				println('files: total=${stats.total_files} parsed=${stats.parsed_files} cached=${stats.cached_files} failed=${stats.failed_parses}')
				println('nodes: total=${stats.total_nodes} (file=${stats.file_nodes} fn=${stats.fn_nodes} method=${stats.method_nodes} struct=${stats.struct_nodes} field=${stats.field_nodes} route=${stats.http_route_nodes} ui=${stats.ui_nodes} test=${stats.test_nodes} cuda=${stats.cuda_kernel_nodes} elf_verified=${stats.elf_verified_kernels} runtime_verified=${stats.runtime_verified_nodes})')
				println('edges: total=${stats.total_edges} (calls=${stats.call_edges} ffi_binds=${stats.ffi_binds_edges} reads=${stats.reads_field_edges} writes=${stats.writes_field_edges} knob_desc=${stats.knob_desc_edges} routes=${stats.handles_route_edges} covers_test=${stats.covers_test_edges})')
				println('elapsed_ms: ${stats.elapsed_ms:.2f}')
			}
		}
		'--diff' {
			idx := build_graph_index(g)
			mut rep := compute_diff(prev, g, &idx, false)
			mut reg := new_check_registry(checks_spec, exclude_spec)
			lf := if line_filter_spec.len > 0 {
				parse_line_filter_spec(line_filter_spec)
			} else if use_git_diff {
				git_diff_line_filter(repo_root)
			} else {
				LineFilter{
					active: false
				}
			}
			rep.diagnostics = collect_filtered_diagnostics(g, &idx, mut reg, &lf)
			mut err_diags := 0
			mut adv_diags := 0
			for d in rep.diagnostics {
				if d.severity == 'error' {
					err_diags++
				} else {
					adv_diags++
				}
			}
			if json_out {
				println(json2.encode(rep))
			} else {
				println('=== es-solution-graph --diff ===')
				println('elapsed_ms: ${stats.elapsed_ms:.2f} (parsed=${stats.parsed_files} cached=${stats.cached_files})')
				println('changed_files: ${rep.changed_files.len} added_files: ${rep.added_files.len} removed_files: ${rep.removed_files.len} dependent_files: ${rep.dependent_files.len}')
				println('nodes: +${rep.added_nodes.len} -${rep.removed_nodes.len} | edges: +${rep.added_edges.len} -${rep.removed_edges.len}')
				println('invariants: dead_end_fields=${rep.dead_end_fields.len} orphan_pub_fns=${rep.orphan_pub_fns.len} unverified_changed_nodes=${rep.unverified_changed_nodes.len}')
				println('diagnostics: errors=${err_diags} advisory=${adv_diags} (line_filtered=${lf.active})')
				for v in rep.dead_end_fields {
					println('  [DEAD_END] ${v.file}:${v.line} ${v.node_id} — ${v.detail}')
				}
				for idx_d, d in rep.diagnostics {
					if idx_d < 30 {
						println('  [${d.severity.to_upper()}:${d.check_id}] ${d.file}:${d.line} ${d.message}')
					}
				}
				if rep.diagnostics.len > 30 {
					println('  ... and ${rep.diagnostics.len - 30} more diagnostics')
				}
				for idx_o, v in rep.orphan_pub_fns {
					if idx_o < 15 {
						println('  [ORPHAN_PUB] ${v.file}:${v.line} ${v.node_id}')
					}
				}
				if rep.orphan_pub_fns.len > 15 {
					println('  ... and ${rep.orphan_pub_fns.len - 15} more orphan_pub_fns')
				}
				for idx_u, v in rep.unverified_changed_nodes {
					if idx_u < 15 {
						println('  [UNVERIFIED_CHANGED] ${v.file}:${v.line} ${v.node_id}')
					}
				}
				if profile_checks {
					println('check_timings_us:')
					for c in reg.checks {
						println('  ${c.id}: ${reg.timings_us[c.id]} us')
					}
				}
			}
			if rep.dead_end_fields.len > 0 || (lf.active && err_diags > 0) {
				exit(2)
			}
		}
		'--affected' {
			if arg1.len == 0 {
				eprintln('ERROR: --affected requires <symbol|file>')
				exit(1)
			}
			idx := build_graph_index(g)
			starts := resolve_query_nodes(&idx, arg1)
			reached := reverse_reachable_nodes(&idx, starts)
			if json_out {
				println(json2.encode(reached))
			} else {
				println('=== es-solution-graph --affected ${arg1} (matches=${starts.len}, affected=${reached.len}) ===')
				for nid in reached {
					println(nid)
				}
			}
		}
		'--affected-tests' {
			idx := build_graph_index(g)
			files := if explicit_files.len > 0 {
				explicit_files
			} else {
				git_dirty_source_files(repo_root)
			}
			tests := affected_tests_for_files(&idx, files)
			if json_out {
				println(json2.encode(tests))
			} else {
				for t in tests {
					println(t)
				}
			}
		}
		'--explain' {
			if arg1.len == 0 {
				eprintln('ERROR: --explain requires <symbol|file>')
				exit(1)
			}
			idx := build_graph_index(g)
			rep := explain_node(&idx, arg1)
			if json_out {
				println(json2.encode(rep))
			} else if !rep.found {
				println('NOT FOUND: ${arg1}')
				exit(1)
			} else {
				n := rep.node
				println('=== es-solution-graph --explain ${arg1} ===')
				println('id: ${n.id} | kind: ${n.kind} | pub: ${n.is_pub} | cc: ${n.cc} | body_hash: ${n.body_hash}')
				println('location: ${n.file}:${n.line} | runtime_verified: ${n.runtime_verified} | risk_score: ${rep.risk_score}')
				println('fan_in: ${rep.fan_in} | fan_out: ${rep.fan_out}')
				println('callers (${rep.callers.len}): ${rep.callers.join(", ")}')
				println('callees (${rep.callees.len}): ${rep.callees.join(", ")}')
				println('reads_fields (${rep.reads_fields.len}): ${rep.reads_fields.join(", ")}')
				println('writes_fields (${rep.writes_fields.len}): ${rep.writes_fields.join(", ")}')
				println('cuda_bindings (${rep.cuda_bindings.len}): ${rep.cuda_bindings.join(", ")}')
				println('routes_handled (${rep.routes_handled.len}): ${rep.routes_handled.join(", ")}')
				println('covering_tests (${rep.covering_tests.len}): ${rep.covering_tests.join(", ")}')
			}
		}
		'--path' {
			if arg1.len == 0 || arg2.len == 0 {
				eprintln('ERROR: --path requires <from> <to>')
				exit(1)
			}
			idx := build_graph_index(g)
			p := shortest_path(&idx, arg1, arg2)
			if json_out {
				println(json2.encode(p))
			} else if p.len == 0 {
				println('NO PATH: ${arg1} -> ${arg2}')
				exit(1)
			} else {
				println(p.join(' -> '))
			}
		}
		'--cycles' {
			idx := build_graph_index(g)
			cyc := analyze_cycles_and_levels(g, &idx)
			if json_out {
				println(json2.encode(cyc))
			} else {
				println('=== es-solution-graph --cycles ===')
				println('module_sccs: ${cyc.module_sccs.len} | symbol_sccs: ${cyc.symbol_sccs.len} | max_lakos_level: ${cyc.max_lakos_level} | upward_deps: ${cyc.upward_deps} | ccd: ${cyc.ccd}')
				for comp in cyc.module_sccs {
					println('  [MOD_CYCLE] ${comp.join(" <-> ")}')
				}
				for idx_c, comp in cyc.symbol_sccs {
					if idx_c < 20 {
						println('  [SYM_CYCLE] ${comp.join(" <-> ")}')
					}
				}
				if cyc.symbol_sccs.len > 20 {
					println('  ... and ${cyc.symbol_sccs.len - 20} more symbol SCCs')
				}
			}
		}
		'--health' {
			idx := build_graph_index(g)
			h := build_health_report(g, &idx, stats)
			if json_out {
				println(json2.encode(h))
			} else {
				println('=== es-solution-graph --health ===')
				println('health_score: ${h.health_score}/100 | elapsed_ms: ${h.stats.elapsed_ms:.2f}')
				println('graph: files=${h.stats.total_files} nodes=${h.stats.total_nodes} edges=${h.stats.total_edges} elf_cuda=${h.stats.elf_verified_kernels}/${h.stats.cuda_kernel_nodes}')
				println('architecture: module_cycles=${h.module_cycles} symbol_cycles=${h.symbol_cycles} max_lakos_level=${h.max_lakos_level} upward_deps=${h.upward_deps} ccd=${h.ccd}')
				println('complexity: avg_cc=${h.avg_cc:.2f} max_cc=${h.max_cc} (${h.max_cc_node}) duplicate_body_groups=${h.duplicate_groups}')
				println('invariants: dead_end_fields=${h.dead_end_count} orphan_pub_fns=${h.orphan_pub_count}')
				println('top_test_gap_risks (cc * (fan_in + 1)):')
				for r in h.top_risk_gaps {
					println('  risk=${r.risk} cc=${r.cc} fan_in=${r.fan_in} ${r.node_id} (${r.file}:${r.line})')
				}
			}
		}
		'--audit' {
			idx := build_graph_index(g)
			mut reg := new_check_registry(checks_spec, exclude_spec)
			lf := if line_filter_spec.len > 0 {
				parse_line_filter_spec(line_filter_spec)
			} else if use_git_diff {
				git_diff_line_filter(repo_root)
			} else {
				LineFilter{
					active: false
				}
			}
			diags := collect_filtered_diagnostics(g, &idx, mut reg, &lf)
			if json_out {
				println(json2.encode(diags))
			} else {
				mut counts := map[string]int{}
				mut by_check := map[string][]CheckDiagnostic{}
				mut err_total := 0
				mut adv_total := 0
				for d in diags {
					counts[d.check_id] = (counts[d.check_id] or { 0 }) + 1
					by_check[d.check_id] << d
					if d.severity == 'error' {
						err_total++
					} else {
						adv_total++
					}
				}
				println('=== es-solution-graph --audit ===')
				println('elapsed_ms: ${stats.elapsed_ms:.2f} (files=${stats.total_files} parsed=${stats.parsed_files} cached=${stats.cached_files})')
				println('total_findings: ${diags.len} (errors=${err_total} advisory=${adv_total})')
				println('counts_by_check:')
				for c in reg.checks {
					cnt := counts[c.id] or { 0 }
					println('  [${c.category}/${c.severity}] ${c.id}: ${cnt}')
				}
				println('top_findings_per_check:')
				for c in reg.checks {
					list := by_check[c.id] or { continue }
					if list.len == 0 {
						continue
					}
					limit := if list.len < 8 { list.len } else { 8 }
					println('  --- ${c.id} (${list.len} total, showing ${limit}) ---')
					for k := 0; k < limit; k++ {
						d := list[k]
						println('    ${d.file}:${d.line} [${d.fn_id}] ${d.message}')
					}
				}
				if profile_checks {
					println('check_timings_us:')
					for c in reg.checks {
						println('  ${c.id}: ${reg.timings_us[c.id]} us')
					}
				}
			}
		}
		'--treemap-json' {
			out_path := if arg1.len > 0 {
				arg1
			} else {
				os.join_path(repo_root, '.v3cache/solution_graph_treemap.json')
			}
			idx := build_graph_index(g)
			payload := build_treemap_payload(g, &idx, project_tree_mods)
			write_treemap_json(out_path, payload) or {
				eprintln('ERROR: failed to write treemap JSON ${out_path}: ${err}')
				exit(1)
			}
			if out_path != '-' {
				println('=== es-solution-graph --treemap-json ===')
				println('output: ${out_path} | nodes: ${payload.nodes.len} | elapsed_ms: ${stats.elapsed_ms:.2f}')
			}
		}
		'--export-dot' {
			out_path := if arg1.len > 0 { arg1 } else { '-' }
			idx := build_graph_index(g)
			export_weighted_dot(out_path, g, &idx, project_tree_mods) or {
				eprintln('ERROR: failed to write DOT ${out_path}: ${err}')
				exit(1)
			}
			if out_path != '-' {
				println('=== es-solution-graph --export-dot ===')
				println('output: ${out_path} | elapsed_ms: ${stats.elapsed_ms:.2f}')
			}
		}
		else {
			print_usage()
			exit(1)
		}
	}
}
