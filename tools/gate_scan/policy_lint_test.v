// Scope: Positive and sabotage unit tests for WP-06b policy scanners:
// disallowed-methods canonical-shim rule, REPLACE_ME build refusal,
// zero-wildcard egress allowlist, hidden-exit-code shell pipes, and HookDisposition.
module main

fn test_hook_disposition_mapping_and_json() {
	d_ok := disposition_for_status('monoliths', 'pass', 0, '')
	assert d_ok.kind == .allow && d_ok.exit_code == 0
	d_warn := disposition_for_status('arch-health', 'warn', 2, 'advisory')
	assert d_warn.kind == .warn && d_warn.exit_code == 0
	d_deny := disposition_for_status('safety-lint', 'fail', 3, 'unsafe')
	assert d_deny.kind == .deny && d_deny.exit_code == 1
	d_err := disposition_for_status('x', 'error', 0, 'boom')
	assert d_err.kind == .error_abort && d_err.exit_code == 2
	js := format_hook_disposition_json(d_deny)
	assert js.contains('"kind":"deny"') && js.contains('"exit_code":1')
}

fn test_disallowed_methods_positive_and_sabotage() {
	// Canonical shim allowed; comments/strings ignored.
	shim := 'module telemetry\nimport os\npub fn run(a []string) { _ = os.exec(a) }\n'
	assert scan_disallowed_methods('src/sys/telemetry/process.v', shim).len == 0
	clean := 'module demo\n// http.get("https://example.invalid")\nconst msg = "os.exec(x)"\n'
	assert scan_disallowed_methods('src/demo/a.v', clean).len == 0

	// Raw call outside canonical shim fails RED.
	bad := 'module demo\nfn fetch_it() {\n\t_ = http.get("https://example.invalid")\n\t_ = os.execute("ls")\n}\n'
	hits := scan_disallowed_methods('src/demo/bad.v', bad)
	assert hits.len == 2
	assert hits[0].code == 'DISALLOWED_METHOD' && hits[1].code == 'DISALLOWED_METHOD'
}

fn test_placeholders_and_egress_allowlist() {
	marker := 'REPLACE' + '_ME'
	assert scan_placeholders('src/demo/ok.v', 'pub fn ok() int { return 1 }\n').len == 0
	ph_hits := scan_placeholders('src/demo/bad.v', 'const key = "${marker}"\n')
	assert ph_hits.len == 1 && ph_hits[0].code == 'REPLACE_ME'

	// Wildcard egress: comments clean, live wildcards fail RED.
	clean_eg := '// allowed_cidrs = ["0.0.0.0/0"]\nconst allowed = ["127.0.0.1/32"]\n'
	assert scan_egress_allowlist('src/server/egress.v', clean_eg).len == 0
	bad_eg := [
		'const cidrs = ["0.0.0.0/0"]',
		'const hdr = "Access-Control-Allow-Origin: *"',
		'allowed_origins = ["*"]',
	].join('\n') + '\n'
	eg_hits := scan_egress_allowlist('src/server/egress.v', bad_eg)
	assert eg_hits.len == 3
	for h in eg_hits {
		assert h.code == 'EGRESS_WILDCARD'
	}
}

fn test_hidden_pipe_exit_scanner_quotes_and_pipefail() {
	// With pipefail -> clean.
	ok_sh := '#!/usr/bin/env bash\nset -euo pipefail\necho a | wc -l\n'
	assert scan_sh_hidden_pipe_exit('scripts/ok.sh', ok_sh).len == 0

	// Pipe inside quotes, comment, ||, case label, and heredoc -> clean.
	quoted_sh := [
		'#!/usr/bin/env bash',
		'# a | b',
		'echo "a | b"',
		"printf 'x | y\\n'",
		'true || false',
		'case "\$x" in',
		'  a|b) echo matched ;;',
		'esac',
		'cat <<EOF',
		'raw | text inside heredoc',
		'EOF',
	].join('\n') + '\n'
	assert scan_sh_hidden_pipe_exit('scripts/quoted.sh', quoted_sh).len == 0

	// Unprotected pipe without pipefail -> RED.
	bad_sh := '#!/usr/bin/env bash\nset -eu\necho a | wc -l\n'
	bhits := scan_sh_hidden_pipe_exit('scripts/bad.sh', bad_sh)
	assert bhits.len == 1 && bhits[0].code == 'PIPE_WITHOUT_PIPEFAIL' && bhits[0].line == 3

	// Re-disabled pipefail via set +o pipefail -> RED.
	off_sh := '#!/usr/bin/env bash\nset -o pipefail\nset +o pipefail\necho a | wc -l\n'
	ohits := scan_sh_hidden_pipe_exit('scripts/off.sh', off_sh)
	assert ohits.len == 1 && ohits[0].code == 'PIPE_WITHOUT_PIPEFAIL' && ohits[0].line == 4
}
