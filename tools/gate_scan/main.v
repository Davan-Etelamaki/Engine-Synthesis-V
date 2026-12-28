module main

import os

struct MonolithHit {
	rel string
	loc int
}

fn run_monoliths(repo_root string, max_loc int) int {
	clean_root := repo_root.trim_right('/')
	scan_roots := ['src', 'kernels', 'tests', 'scripts']
	mut all_files := []string{cap: 1500}
	skip := default_skip_dirs()
	for sr in scan_roots {
		dir := '${clean_root}/${sr}'
		if os.is_dir(dir) {
			files := walk_corpus(dir, skip)
			for f in files {
				if f.ends_with('.v') || f.ends_with('.cu') || f.ends_with('.cuh')
					|| f.ends_with('.c') || f.ends_with('.h') || f.ends_with('.sh') {
					all_files << f
				}
			}
		}
	}

	prefix := clean_root + '/'
	worker_hits := parallel_map[[]MonolithHit](all_files, fn [prefix, max_loc] (chunk []string) []MonolithHit {
		mut hits := []MonolithHit{}
		for f in chunk {
			mut mf := open_mapped_file(f) or { continue }
			loc := count_newlines_fast(mf.bytes())
			mf.close()
			if loc > max_loc {
				rel := if f.starts_with(prefix) { f[prefix.len..] } else { f }
				hits << MonolithHit{
					rel: rel
					loc: loc
				}
			}
		}
		return hits
	})

	mut violations := []MonolithHit{}
	for wh in worker_hits {
		for h in wh {
			violations << h
		}
	}
	violations.sort(a.rel < b.rel)

	if violations.len > 0 {
		for v in violations {
			eprintln('FAIL [monolith] ${v.rel}: ${v.loc} LOC > max ${max_loc}')
		}
		eprintln('VERDICT: RED (${violations.len} monolith violations across ${all_files.len} files)')
		return 1
	}
	println('[PASS] monoliths (0 violations > ${max_loc} LOC across ${all_files.len} files)')
	return 0
}

fn print_usage() {
	eprintln('Usage: es_gate_scan <subcommand> <repo_root> [options]')
	eprintln('Subcommands:')
	eprintln('  public-hygiene <repo_root> [--files <file1> ...]')
	eprintln('  symbol-coverage <repo_root> [--report-only]')
	eprintln('  zero-unwired <repo_root> [--report-only] [--json]')
	eprintln('  monoliths <repo_root> [--max-loc 1500]')
	eprintln('  arch-health <repo_root> [--json]')
	eprintln('  escape-rca <repo_root> [--with-ext] [--no-ext]')
	eprintln('  escape-rca-ext <repo_root>')
	eprintln('  safety-lint <repo_root> [--files <file1> ...]')
	eprintln('  scan-all <repo_root> [--profile-json] [--max-loc 1500] [--baseline <path>]')
	eprintln('  check-placeholders <repo_root> [--files <file1> ...]')
	eprintln('  check-egress-allowlist <repo_root> [--files <file1> ...]')
	eprintln('  check-pipes <repo_root> [--files <file1> ...]')
}

fn main() {
	args := os.args[1..]
	if args.len < 2 {
		print_usage()
		exit(2)
	}
	cmd := args[0]
	repo_root := args[1]
	rest := args[2..]

	match cmd {
		'public-hygiene' {
			mut explicit_files := []string{}
			mut i := 0
			for i < rest.len {
				if rest[i] == '--files' {
					i++
					for i < rest.len && !rest[i].starts_with('--') {
						explicit_files << rest[i]
						i++
					}
				} else {
					i++
				}
			}
			exit(run_public_hygiene(repo_root, explicit_files))
		}
		'symbol-coverage' {
			mut report_only := false
			for a in rest {
				if a == '--report-only' {
					report_only = true
				}
			}
			exit(run_symbol_coverage(repo_root, report_only))
		}
		'zero-unwired' {
			mut report_only := false
			mut json_out := false
			for a in rest {
				if a == '--report-only' {
					report_only = true
				} else if a == '--json' {
					json_out = true
				}
			}
			exit(run_zero_unwired(repo_root, report_only, json_out))
		}
		'monoliths' {
			mut max_loc := 1500
			mut i := 0
			for i < rest.len {
				if rest[i] == '--max-loc' && i + 1 < rest.len {
					max_loc = rest[i + 1].int()
					i += 2
				} else {
					i++
				}
			}
			exit(run_monoliths(repo_root, max_loc))
		}
		'arch-health' {
			mut json_out := false
			for a in rest {
				if a == '--json' {
					json_out = true
				}
			}
			exit(run_arch_health(repo_root, json_out))
		}
		'escape-rca' {
			mut force_ext := false
			mut no_ext := false
			for a in rest {
				if a == '--with-ext' {
					force_ext = true
				} else if a == '--no-ext' {
					no_ext = true
				}
			}
			exit(run_escape_rca(repo_root, force_ext, no_ext))
		}
		'escape-rca-ext' {
			exit(run_escape_rca_ext(repo_root))
		}
		'safety-lint' {
			mut explicit_files := []string{}
			mut i := 0
			for i < rest.len {
				if rest[i] == '--files' {
					i++
					for i < rest.len && !rest[i].starts_with('--') {
						explicit_files << rest[i]
						i++
					}
				} else {
					i++
				}
			}
			exit(run_safety_lint(repo_root, explicit_files))
		}
		'scan-all' {
			mut profile_json := false
			mut max_loc := 1500
			mut baselines := []string{}
			mut i := 0
			for i < rest.len {
				match rest[i] {
					'--profile-json' {
						profile_json = true
						i++
					}
					'--max-loc' {
						if i + 1 >= rest.len {
							eprintln('FATAL: --max-loc requires a positive integer argument')
							exit(2)
						}
						raw_max := rest[i + 1]
						parsed_max := raw_max.int()
						if parsed_max <= 0 || parsed_max.str() != raw_max {
							eprintln('FATAL: invalid --max-loc value: ${raw_max} (expected positive integer)')
							exit(2)
						}
						max_loc = parsed_max
						i += 2
					}
					'--baseline' {
						if i + 1 >= rest.len || rest[i + 1].len == 0 {
							eprintln('FATAL: --baseline requires a path argument')
							exit(2)
						}
						baselines << rest[i + 1]
						i += 2
					}
					else {
						eprintln('FATAL: unknown scan-all option: ${rest[i]}')
						print_usage()
						exit(2)
					}
				}
			}
			exit(run_scan_all(repo_root, profile_json, max_loc, baselines))
		}
		'check-placeholders' {
			mut explicit_files := []string{}
			mut i := 0
			for i < rest.len {
				if rest[i] == '--files' {
					i++
					for i < rest.len && !rest[i].starts_with('--') {
						explicit_files << rest[i]
						i++
					}
				} else {
					eprintln('FATAL: unknown check-placeholders option: ${rest[i]}')
					exit(2)
				}
			}
			exit(run_check_placeholders(repo_root, explicit_files))
		}
		'check-egress-allowlist' {
			mut explicit_files := []string{}
			mut i := 0
			for i < rest.len {
				if rest[i] == '--files' {
					i++
					for i < rest.len && !rest[i].starts_with('--') {
						explicit_files << rest[i]
						i++
					}
				} else {
					eprintln('FATAL: unknown check-egress-allowlist option: ${rest[i]}')
					exit(2)
				}
			}
			exit(run_check_egress_allowlist(repo_root, explicit_files))
		}
		'check-pipes' {
			mut explicit_files := []string{}
			mut i := 0
			for i < rest.len {
				if rest[i] == '--files' {
					i++
					for i < rest.len && !rest[i].starts_with('--') {
						explicit_files << rest[i]
						i++
					}
				} else {
					eprintln('FATAL: unknown check-pipes option: ${rest[i]}')
					exit(2)
				}
			}
			exit(run_check_pipes(repo_root, explicit_files))
		}
		else {
			eprintln('Unknown subcommand: ${cmd}')
			print_usage()
			exit(2)
		}
	}
}
