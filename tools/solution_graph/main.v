module main

import checks
import model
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
	println('  --file-drift            Byte-level SHA-256 drift check against cached graph')
	println('  --dynamic-boundaries    Indirect dispatch boundary & continuation report')
	println('  --compact-members       Compact per-owner struct member & delta-line index')
	println('  --dominators <entry>    Iterative Euler-tour immediate dominators from <entry>')
	println('  --audit-suppressions    Audit seen_* guards, inline ignores, and silent or blocks')
	println('  --branch-guards         AST-extracted if-branch guard conditions and polarity')
	println('  --include-report        Check local C/CUDA #include "..." for missing/unused headers')
	println('  --fixits-jsonl          Emit expect-guarded JSONL fixit records (applies: bool)')
	println('  --refgraph              Non-AST basename token cross-reference graph')
	println('  --impact-rank <seed>    Reverse-edge Personalized PageRank impact ranking')
	println('  --treemap-json <path>   Emit hierarchical treemap JSON (or - for stdout)')
	println('  --export-dot <path>     Emit weighted call-graph DOT with sqrt heat coloring')
	println('  --arch-dag              Validate allowed edges, denylist, cycles, debt TSV, and ADRs')
	println('  --arch-dag-selftest     Run arch-DAG/debt/ADR positive GREEN + sabotage RED proofs')
	println('  --self-test             Run positive GREEN + sabotage RED proofs')
	println('Exit codes:')
	println('  0 success | 1 audit/invariant error | 2 CLI/git error | 3 seed not found | 4 ambiguous seed')
	println('Options:')
	println('  --strict-seed           Use strict seed resolution (exit 3/4) on --affected/--explain')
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
	mut strict_seed := false
	mut allowed_edges_path := ''
	mut allowed_edges_set := false
	mut edge_denylist_path := ''
	mut edge_denylist_set := false
	mut debt_register_path := ''
	mut debt_register_set := false
	mut debt_meta_path := ''
	mut debt_meta_set := false
	mut adr_dir_path := ''
	mut adr_dir_set := false
	mut today_override := ''
	mut today_set := false

	mut i := 0
	for i < args.len {
		a := args[i]
		match a {
			'--build', '--diff', '--affected-tests', '--cycles', '--health', '--audit',
			'--file-drift', '--dynamic-boundaries', '--compact-members', '--self-test',
			'--audit-suppressions', '--branch-guards', '--include-report', '--fixits-jsonl',
			'--refgraph', '--arch-dag', '--arch-dag-selftest' {
				cmd = a
			}
			'--affected', '--explain', '--treemap-json', '--export-dot', '--dominators',
			'--impact-rank' {
				cmd = a
				if i + 1 < args.len && !args[i + 1].starts_with('--') {
					i++
					arg1 = args[i]
				}
			}
			'--strict-seed' {
				strict_seed = true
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
				} else if a.starts_with('--allowed-edges=') {
					allowed_edges_path = a['--allowed-edges='.len..]
					allowed_edges_set = true
				} else if a.starts_with('--edge-denylist=') {
					edge_denylist_path = a['--edge-denylist='.len..]
					edge_denylist_set = true
				} else if a.starts_with('--debt-register=') {
					debt_register_path = a['--debt-register='.len..]
					debt_register_set = true
				} else if a.starts_with('--debt-meta=') {
					debt_meta_path = a['--debt-meta='.len..]
					debt_meta_set = true
				} else if a.starts_with('--adr-dir=') {
					adr_dir_path = a['--adr-dir='.len..]
					adr_dir_set = true
				} else if a.starts_with('--today=') {
					today_override = a['--today='.len..]
					today_set = true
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
	if cmd == '--arch-dag-selftest' {
		exit(run_arch_dag_selftest())
	}
	if cmd == '--arch-dag' {
		if (allowed_edges_set && allowed_edges_path.len == 0)
			|| (edge_denylist_set && edge_denylist_path.len == 0)
			|| (debt_register_set && debt_register_path.len == 0)
			|| (debt_meta_set && debt_meta_path.len == 0)
			|| (adr_dir_set && adr_dir_path.len == 0)
			|| (today_set && today_override.len == 0) {
			eprintln('ERROR: empty value forbidden for --allowed-edges/--edge-denylist/--debt-register/--debt-meta/--adr-dir/--today')
			exit(1)
		}
		cfg := ArchDagConfig{
			repo_root:     repo_root
			allowed_edges: if allowed_edges_set { allowed_edges_path } else { os.join_path(repo_root, 'scripts/gates/data/allowed_edges.manifest') }
			edge_denylist: if edge_denylist_set { edge_denylist_path } else { os.join_path(repo_root, 'scripts/gates/data/edge_denylist.baseline') }
			debt_register: if debt_register_set { debt_register_path } else { os.join_path(repo_root, 'docs/architecture/debt_register.tsv') }
			debt_meta:     if debt_meta_set { debt_meta_path } else { os.join_path(repo_root, 'docs/architecture/debt_register.meta.json') }
			adr_dir:       if adr_dir_set { adr_dir_path } else { os.join_path(repo_root, 'docs/adr') }
			today:         today_override
		}
		exit(run_arch_dag_check(cfg))
	}
	if cmd.len == 0 {
		print_usage()
		exit(1)
	}
	wt_check := validate_repo_root(repo_root) or {
		eprintln('ERROR: invalid --root: ${err}')
		exit(2)
	}
	if wt_check.warning.len > 0 {
		eprintln('WARN [worktree]: ${wt_check.warning}')
	}
	repo_root = wt_check.canonical_root

	cache_path := if cache_override.len > 0 {
		cache_override
	} else {
		os.join_path(repo_root, '.v3cache/solution_graph.json')
	}
	receipt_dir := os.getenv('ESV_BEHAVIORAL_RECEIPT_DIR')

	sw := time.new_stopwatch()
	cache_res := if force_full {
		model.CacheLoadResult{ kind: .missing, graph: none }
	} else {
		load_session_cached_graph(cache_path, repo_root)
	}
	if cache_res.kind in [.stale_name, .stale_structure] {
		eprintln('WARN [cache] ${cache_res.detail}')
	}
	prev := cache_res.graph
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
			mut reg := checks.new_check_registry(checks_spec, exclude_spec)
			lf := if line_filter_spec.len > 0 {
				checks.parse_line_filter_spec(line_filter_spec)
			} else if use_git_diff {
				checks.git_diff_line_filter(repo_root)
			} else {
				checks.LineFilter{
					active: false
				}
			}
			rep.diagnostics = collect_all_diagnostics(g, &idx, mut reg, &lf)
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
				if rep.orphan_pub_fns.len > 0 {
					mut oids := []string{cap: rep.orphan_pub_fns.len}
					for ov in rep.orphan_pub_fns {
						oids << ov.node_id
					}
					attrs := attribute_dead_code_candidates(&idx, oids)
					mut twins := 0
					for at in attrs {
						if at.classification == 'twin_candidate' {
							twins++
						}
					}
					println('orphan_attribution: unreferenced=${attrs.len - twins} twin_candidates=${twins}')
				}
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
			idx := build_graph_index(g)
			if explicit_files.len > 0 {
				rep_f := affected_nodes_for_files(&idx, explicit_files)
				if json_out {
					println(json2.encode(rep_f))
				} else {
					println('=== es-solution-graph --affected --files (${explicit_files.len} files, affected=${rep_f.affected.len}, unmapped=${rep_f.unmapped_files.len}) ===')
					for nid in rep_f.affected {
						println(nid)
					}
					for uf in rep_f.unmapped_files {
						println('UNMAPPED: ${uf}')
						eprintln('WARN [affected] unmapped file: ${uf}')
					}
				}
			} else {
				if arg1.len == 0 {
					eprintln('ERROR: --affected requires <symbol|file> or --files=<...>')
					exit(1)
				}
				mut starts := []string{}
				if strict_seed {
					sres := resolve_seed_strict(&idx, arg1)
					if sres.exit_rc != 0 {
						eprintln('ERROR [seed]: ${sres.detail}')
						for sm in sres.matches {
							eprintln('  candidate: ${sm.node_id} (${sm.via_file}:${sm.via_lines})')
						}
						exit(sres.exit_rc)
					}
					for sm in sres.matches {
						starts << sm.node_id
					}
				} else {
					starts = resolve_query_nodes(&idx, arg1)
				}
				mut unmapped := []string{}
				if starts.len == 0 && (arg1.contains('/') || os.exists(os.join_path(repo_root, arg1))) {
					unmapped << arg1
				}
				reached := reverse_reachable_nodes(&idx, starts)
				if json_out {
					println(json2.encode(model.AffectedReport{
						affected:       reached
						unmapped_files: unmapped
					}))
				} else {
					println('=== es-solution-graph --affected ${arg1} (matches=${starts.len}, affected=${reached.len}, unmapped=${unmapped.len}) ===')
					for nid in reached {
						println(nid)
					}
					for uf in unmapped {
						println('UNMAPPED: ${uf}')
						eprintln('WARN [affected] unmapped file: ${uf}')
					}
				}
			}
		}
		'--affected-tests' {
			idx := build_graph_index(g)
			files := if explicit_files.len > 0 {
				explicit_files
			} else {
				git_dirty_source_files(repo_root) or {
					eprintln('ERROR: ${err}')
					exit(2)
				}
			}
			tests, unmapped := affected_tests_and_unmapped(&idx, files)
			if json_out {
				println(json2.encode(model.AffectedTestsReport{
					tests:          tests
					unmapped_files: unmapped
				}))
			} else {
				for t in tests {
					println(t)
				}
				for uf in unmapped {
					eprintln('WARN [affected-tests] unmapped file: ${uf}')
				}
			}
		}
		'--explain' {
			if arg1.len == 0 {
				eprintln('ERROR: --explain requires <symbol|file>')
				exit(1)
			}
			idx := build_graph_index(g)
			if strict_seed {
				sres := resolve_seed_strict(&idx, arg1)
				if sres.exit_rc != 0 {
					eprintln('ERROR [seed]: ${sres.detail}')
					for sm in sres.matches {
						eprintln('  candidate: ${sm.node_id} (${sm.via_file}:${sm.via_lines})')
					}
					exit(sres.exit_rc)
				}
			}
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
				println('callers (${rep.callers.len}): ${rep.callers.join(', ')}')
				println('callees (${rep.callees.len}): ${rep.callees.join(', ')}')
				println('reads_fields (${rep.reads_fields.len}): ${rep.reads_fields.join(', ')}')
				println('writes_fields (${rep.writes_fields.len}): ${rep.writes_fields.join(', ')}')
				println('cuda_bindings (${rep.cuda_bindings.len}): ${rep.cuda_bindings.join(', ')}')
				println('routes_handled (${rep.routes_handled.len}): ${rep.routes_handled.join(', ')}')
				println('covering_tests (${rep.covering_tests.len}): ${rep.covering_tests.join(', ')}')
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
				println('directed_modularity_q: ${cyc.directed_modularity:.4f} | avg_main_seq_d: ${cyc.avg_main_seq_distance:.4f} (evaluated=${cyc.main_seq_evaluated_modules} excluded_stable=${cyc.main_seq_excluded_modules}) | dsm_conserved: ${cyc.dsm_conserved} (${cyc.dsm_matrix_sum}/${cyc.dsm_edge_count})')
				for comp in cyc.module_sccs {
					println('  [MOD_CYCLE] ${comp.join(' <-> ')}')
				}
				for idx_c, comp in cyc.symbol_sccs {
					if idx_c < 20 {
						println('  [SYM_CYCLE] ${comp.join(' <-> ')}')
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
				println('architecture: module_cycles=${h.module_cycles} symbol_cycles=${h.symbol_cycles} max_lakos_level=${h.max_lakos_level} upward_deps=${h.upward_deps} ccd=${h.ccd} modularity_q=${h.directed_modularity:.4f} main_seq_d=${h.avg_main_seq_distance:.4f} dsm_conserved=${h.dsm_conserved}(${h.dsm_matrix_sum}/${h.dsm_edge_count})')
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
			mut reg := checks.new_check_registry(checks_spec, exclude_spec)
			lf := if line_filter_spec.len > 0 {
				checks.parse_line_filter_spec(line_filter_spec)
			} else if use_git_diff {
				checks.git_diff_line_filter(repo_root)
			} else {
				checks.LineFilter{
					active: false
				}
			}
			diags := collect_all_diagnostics(g, &idx, mut reg, &lf)
			if json_out {
				println(json2.encode(diags))
			} else {
				mut counts := map[string]int{}
				mut by_check := map[string][]model.CheckDiagnostic{}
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
				crit_banner := checks.format_critical_alert_banner(diags)
				for bl in crit_banner {
					println(bl)
				}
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
		'--file-drift' {
			rep := check_graph_file_drift(repo_root, g)
			if json_out {
				println(json2.encode(rep))
			} else {
				println('=== es-solution-graph --file-drift ===')
				println('current=${rep.current} changed=${rep.changed} missing=${rep.missing} unknown=${rep.unknown}')
				for e in rep.entries {
					println('  [${e.status.to_upper()}] ${e.rel}')
				}
			}
			if rep.changed > 0 || rep.missing > 0 {
				exit(1)
			}
		}
		'--dynamic-boundaries' {
			idx := build_graph_index(g)
			rep := build_dynamic_boundary_report(&idx, 50, 8)
			if json_out {
				println(json2.encode(rep))
			} else {
				println('=== es-solution-graph --dynamic-boundaries (shown=${rep.shown_sites}/${rep.total_sites}) ===')
				for s in rep.sites {
					println('  [${s.kind}] ${s.file}:${s.line} ${s.node_id} -> ${s.targets.join(', ')} (total=${s.total_target})')
				}
			}
		}
		'--compact-members' {
			idx := build_graph_index(g)
			entries := build_compact_member_index(&idx)
			if json_out {
				println(json2.encode(entries))
			} else {
				println('=== es-solution-graph --compact-members (${entries.len} owners) ===')
				for e in entries {
					println('  ${e.owner_id}: ${e.names} [${e.lines}]')
				}
			}
		}
		'--dominators' {
			if arg1.len == 0 {
				eprintln('ERROR: --dominators requires <entry>')
				exit(1)
			}
			idx := build_graph_index(g)
			mut dnodes := idx.nodes.keys()
			dnodes.sort()
			mut dadj := map[string][]string{}
			for id in dnodes {
				for e in idx.out_edges[id] {
					if e.kind == model.edge_kind_calls {
						dadj[id] << e.to
					}
				}
			}
			dom := compute_euler_dominators(arg1, dnodes, dadj)
			mut reached := 0
			for p in dom.dom_pre {
				if p >= 0 {
					reached++
				}
			}
			println('=== es-solution-graph --dominators ${arg1} (reachable=${reached}/${dnodes.len}) ===')
		}
		'--audit-suppressions' {
			sites := audit_suppression_sites(repo_root)
			if json_out {
				println(json2.encode(sites))
			} else {
				println('=== es-solution-graph --audit-suppressions (${sites.len} sites) ===')
				for s in sites {
					println('  [${s.kind}] ${s.file}:${s.line}: ${s.snippet}')
				}
			}
		}
		'--branch-guards' {
			guards := extract_branch_guards_repo(repo_root, explicit_files)
			if json_out {
				println(json2.encode(guards))
			} else {
				println('=== es-solution-graph --branch-guards (${guards.len} guards) ===')
				for bg in guards {
					pol := if bg.is_negated { 'neg' } else { 'pos' }
					println('  [${pol}] ${bg.file}:${bg.line} (${bg.fn_name}): ${bg.condition}')
				}
			}
		}
		'--include-report' {
			reps := build_include_report(repo_root, explicit_files)
			if json_out {
				println(json2.encode(reps))
			} else {
				println('=== es-solution-graph --include-report (${reps.len} files) ===')
				for r in reps {
					if r.missing_headers.len > 0 || r.unused_headers.len > 0 {
						println('  ${r.file}: missing=${r.missing_headers} unused=${r.unused_headers}')
					}
				}
			}
		}
		'--fixits-jsonl' {
			idx := build_graph_index(g)
			mut reg := checks.new_check_registry(checks_spec, exclude_spec)
			lf := if line_filter_spec.len > 0 {
				checks.parse_line_filter_spec(line_filter_spec)
			} else if use_git_diff {
				checks.git_diff_line_filter(repo_root)
			} else {
				checks.LineFilter{ active: false }
			}
			diags := collect_all_diagnostics(g, &idx, mut reg, &lf)
			fixits := build_fixits_jsonl(diags, repo_root)
			for fx in fixits {
				println(json2.encode(fx))
			}
		}
		'--refgraph' {
			edges := build_basename_refgraph(repo_root, explicit_files)
			if json_out {
				println(json2.encode(edges))
			} else {
				println('=== es-solution-graph --refgraph (${edges.len} edges) ===')
				for e in edges {
					println('  ${e.from_file} -> ${e.to_file} (${e.token} x${e.hits})')
				}
			}
		}
		'--impact-rank' {
			if arg1.len == 0 {
				eprintln('ERROR: --impact-rank requires <seed>')
				exit(model.exit_seed_not_found)
			}
			idx := build_graph_index(g)
			sres := resolve_seed_strict(&idx, arg1)
			if sres.exit_rc != 0 {
				eprintln('ERROR [seed]: ${sres.detail}')
				for sm in sres.matches {
					eprintln('  candidate: ${sm.node_id} (${sm.via_file}:${sm.via_lines})')
				}
				exit(sres.exit_rc)
			}
			mut sids := []string{cap: sres.matches.len}
			for sm in sres.matches {
				sids << sm.node_id
			}
			ranked := personalized_pagerank(&idx, sids, 0.15, 40)
			if json_out {
				println(json2.encode(ranked))
			} else {
				println('=== es-solution-graph --impact-rank ${arg1} (${ranked.len} ranked) ===')
				lim := if ranked.len < 25 { ranked.len } else { 25 }
				for k := 0; k < lim; k++ {
					r := ranked[k]
					println('  ${r.score:.6f} ${r.node_id} (via ${r.via_file}:${r.via_lines})')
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
