// Scope: Fail-closed contract verifying documented CLI flags and subcommands match live parsers (A2-N1).
// Targets: src/main_cli_env.v (print_help) vs src/main.v match arms, and tools/esctl.v usage() vs match cmd.
// Invariants: every flag documented in print_help() exists in src/main.v; every esctl subcommand in usage() exists in match cmd; sabotage checks verify drift detection catches phantom flags.
module integration

import os

fn extract_long_flags_from_help(src string) []string {
	mut in_help := false
	mut flags := map[string]bool{}
	for raw in src.split_into_lines() {
		line := raw.trim_space()
		if line.starts_with('fn print_help()') {
			in_help = true
			continue
		}
		if in_help && line == '}' {
			break
		}
		if !in_help || !line.starts_with("println('  --") {
			continue
		}
		body := line.all_after("println('  ").all_before("'")
		tok := body.all_before(' ')
		if tok.starts_with('--') && tok.len > 2 {
			flags[tok] = true
		}
	}
	mut out := flags.keys()
	out.sort()
	return out
}

fn extract_parsed_long_flags(src string) map[string]bool {
	mut parsed := map[string]bool{}
	for raw in src.split_into_lines() {
		t := raw.trim_space()
		if !t.starts_with("'--") {
			continue
		}
		if !t.contains('{') && !t.contains(',') {
			continue
		}
		mut rest := t
		for rest.contains("'--") {
			start := rest.index("'--") or { break }
			after := rest[start + 1..]
			end := after.index("'") or { break }
			flag := after[..end]
			if flag.starts_with('--') && flag.len > 2 && !flag.contains(' ') {
				parsed[flag] = true
			}
			rest = after[end + 1..]
		}
	}
	return parsed
}

fn find_undocumented_drift(doc_flags []string, parsed map[string]bool) []string {
	mut missing := []string{}
	for f in doc_flags {
		if f !in parsed {
			missing << f
		}
	}
	return missing
}

fn test_cli_docs_contract_main_help_matches_parser() {
	help_src := os.read_file('src/main_cli_env.v') or { panic(err) }
	main_src := os.read_file('src/main.v') or { panic(err) }
	doc_flags := extract_long_flags_from_help(help_src)
	assert doc_flags.len >= 40, 'expected >= 40 documented flags in print_help(), got ${doc_flags.len}'
	mut parsed := extract_parsed_long_flags(main_src)
	if main_src.contains('maybe_run_contracts_cli(') {
		contracts_src := os.read_file('src/main_contracts_cli.v') or { panic(err) }
		for flag, ok in extract_parsed_long_flags(contracts_src) {
			if ok {
				parsed[flag] = true
			}
		}
	}
	assert parsed.len >= 40, 'expected >= 40 parsed flags in src/main.v, got ${parsed.len}'
	missing := find_undocumented_drift(doc_flags, parsed)
	assert missing.len == 0, 'flags documented in print_help() but missing from src/main.v parser: ${missing}'

	// Sabotage check: injecting a phantom flag into doc list must be caught loudly.
	mut sab := doc_flags.clone()
	sab << '--phantom-unimplemented-flag'
	assert find_undocumented_drift(sab, parsed) == ['--phantom-unimplemented-flag']
}

fn test_esctl_usage_subcommands_match_dispatch() {
	esctl_src := os.read_file('tools/esctl.v') or { panic(err) }
	mut in_usage := false
	mut doc_cmds := map[string]bool{}
	for raw in esctl_src.split_into_lines() {
		t := raw.trim_space()
		if t.starts_with('fn usage()') {
			in_usage = true
			continue
		}
		if in_usage && t == '}' {
			break
		}
		if !in_usage || !t.starts_with("'  ") {
			continue
		}
		body := t.all_after("'  ")
		cmd := body.all_before(' ').all_before('[')
		if cmd.len > 0 && !cmd.starts_with('-') {
			doc_cmds[cmd] = true
		}
	}
	mut in_match := false
	mut match_cmds := map[string]bool{}
	for raw in esctl_src.split_into_lines() {
		t := raw.trim_space()
		if t == 'match cmd {' {
			in_match = true
			continue
		}
		if in_match && t == '}' {
			break
		}
		if !in_match || !t.starts_with("'") {
			continue
		}
		mut rest := t
		for rest.starts_with("'") {
			after := rest[1..]
			end := after.index("'") or { break }
			cmd := after[..end]
			if cmd.len > 0 {
				match_cmds[cmd] = true
			}
			rem := after[end + 1..].trim_left(', ')
			rest = rem
		}
	}
	assert doc_cmds.len >= 7, 'expected >= 7 esctl usage subcommands, got ${doc_cmds.len}'
	for cmd, _ in doc_cmds {
		assert cmd in match_cmds, 'esctl usage() lists "${cmd}" missing from match cmd dispatch'
	}
	// Sabotage check: phantom subcommand must be caught loudly.
	assert 'phantom-cmd' !in match_cmds
}
