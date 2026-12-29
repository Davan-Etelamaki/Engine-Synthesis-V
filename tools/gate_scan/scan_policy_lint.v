// Scope: Policy and shell-safety scanners for es_gate_scan: canonical-shim
// disallowed-methods, REPLACE_ME placeholder refusal, zero-wildcard egress
// allowlist enforcement, hidden-exit-code pipe scanner, and HookDisposition.
module main

import corpus
import os

enum HookDispositionKind {
	allow
	warn
	deny
	error_abort
}

struct HookDisposition {
	kind       HookDispositionKind
	checker_id string
	exit_code  int
	findings   int
	reason     string
}

fn (k HookDispositionKind) str() string {
	return match k {
		.allow { 'allow' }
		.warn { 'warn' }
		.deny { 'deny' }
		.error_abort { 'error_abort' }
	}
}

fn disposition_for_status(checker_id string, status string, findings int, reason string) HookDisposition {
	return match status {
		'pass' {
			HookDisposition{
				kind:       .allow
				checker_id: checker_id
				exit_code:  0
				findings:   findings
				reason:     if reason.len > 0 { reason } else { 'ok' }
			}
		}
		'warn' {
			HookDisposition{
				kind:       .warn
				checker_id: checker_id
				exit_code:  0
				findings:   findings
				reason:     if reason.len > 0 { reason } else { 'advisory findings' }
			}
		}
		'fail' {
			HookDisposition{
				kind:       .deny
				checker_id: checker_id
				exit_code:  1
				findings:   findings
				reason:     if reason.len > 0 { reason } else { 'blocking findings' }
			}
		}
		else {
			HookDisposition{
				kind:       .error_abort
				checker_id: checker_id
				exit_code:  2
				findings:   findings
				reason:     if reason.len > 0 { reason } else { 'checker error' }
			}
		}
	}
}

fn format_hook_disposition_json(d HookDisposition) string {
	return '{"kind":"${arch_json_escape(d.kind.str())}","checker_id":"${arch_json_escape(d.checker_id)}","exit_code":${d.exit_code},"findings":${d.findings},"reason":"${arch_json_escape(d.reason)}"}'
}

fn is_canonical_transport_shim(rel string) bool {
	return rel.starts_with('src/sys/telemetry/') || rel.starts_with('src/server/egress')
		|| rel.starts_with('src/server/http_client')
}

// scan_disallowed_methods flags direct raw HTTP/exec calls in production src/*.v
// outside canonical transport/process shim files (comment/string-aware).
fn scan_disallowed_methods(rel string, content string) []SafetyFinding {
	if !rel.starts_with('src/') || !rel.ends_with('.v') || rel.ends_with('_test.v') {
		return []SafetyFinding{}
	}
	if is_canonical_transport_shim(rel) {
		return []SafetyFinding{}
	}
	code := strip_to_code_bytes(content.bytes(), .lang_v)
	banned := ['http.get', 'http.post', 'http.fetch', 'os.exec', 'os.execute']
	mut out := []SafetyFinding{}
	mut line_no := 1
	mut start := 0
	for i := 0; i <= code.len; i++ {
		if i == code.len || code[i] == `\n` {
			line := code[start..i].bytestr()
			for pat in banned {
				mut pos := 0
				for {
					idx := line.index_after_(pat, pos)
					if idx < 0 {
						break
					}
					left_ok := idx == 0 || !corpus.is_ident_char(line[idx - 1])
					mut q := idx + pat.len
					for q < line.len && is_space(line[q]) {
						q++
					}
					if left_ok && q < line.len && line[q] == `(` {
						out << SafetyFinding{
							code:   'DISALLOWED_METHOD'
							rel:    rel
							line:   line_no
							detail: 'raw ${pat}() outside canonical transport/process shim'
						}
					}
					pos = idx + pat.len
				}
			}
			line_no++
			start = i + 1
		}
	}
	return out
}

// scan_placeholders detects unresolved placeholder markers (build-refusal rule).
fn scan_placeholders(rel string, content string) []SafetyFinding {
	if rel.ends_with('_test.v') || rel == 'tools/gate_scan/scan_policy_lint.v' {
		return []SafetyFinding{}
	}
	markers := ['REPLACE' + '_ME', 'CHANGE' + '_ME_IN_PROD']
	mut out := []SafetyFinding{}
	for idx, raw_line in content.split_into_lines() {
		line_no := idx + 1
		for m in markers {
			mut pos := 0
			for {
				hit := raw_line.index_after_(m, pos)
				if hit < 0 {
					break
				}
				left_ok := hit == 0 || !corpus.is_ident_char(raw_line[hit - 1])
				right_i := hit + m.len
				right_ok := right_i >= raw_line.len || !corpus.is_ident_char(raw_line[right_i])
				if left_ok && right_ok {
					out << SafetyFinding{
						code:   'REPLACE_ME'
						rel:    rel
						line:   line_no
						detail: 'unresolved placeholder marker ${m}'
					}
				}
				pos = hit + m.len
			}
		}
	}
	return out
}

fn line_has_wildcard_egress(line string) string {
	lower := line.to_lower()
	if lower.contains('0.0.0.0/0') {
		return '0.0.0.0/0'
	}
	if lower.contains('::/0') {
		return '::/0'
	}
	if lower.contains('access-control-allow-origin') && lower.contains('*') {
		return 'Access-Control-Allow-Origin: *'
	}
	for key in ['allowed_origins', 'allowed_hosts', 'allowed_cidrs', 'egress_allow',
		'egress_allowlist'] {
		if lower.contains(key) {
			after := lower.all_after(key)
			if after.contains("'*'") || after.contains('"*"') || after.contains('= *')
				|| after.contains(': *') {
				return '${key} wildcard *'
			}
		}
	}
	return ''
}

// strip_comments_keep_strings strips line/block comments while preserving string
// literals so egress/CIDR/CORS wildcard scanners inspect actual string values.
fn strip_comments_keep_strings(content string, hash_comments bool) string {
	mut out := []u8{len: content.len, init: ` `}
	mut i := 0
	n := content.len
	mut in_str := u8(0)
	mut in_blk := false
	for i < n {
		c := content[i]
		if c == `\n` {
			out[i] = `\n`
			i++
			continue
		}
		if in_blk {
			if c == `*` && i + 1 < n && content[i + 1] == `/` {
				in_blk = false
				i += 2
			} else {
				i++
			}
			continue
		}
		if in_str != 0 {
			out[i] = c
			if c == `\\` && i + 1 < n {
				out[i + 1] = content[i + 1]
				i += 2
				continue
			}
			if c == in_str {
				in_str = 0
			}
			i++
			continue
		}
		if hash_comments && c == `#` {
			for i < n && content[i] != `\n` {
				i++
			}
			continue
		}
		if !hash_comments && c == `/` && i + 1 < n && content[i + 1] == `/` {
			for i < n && content[i] != `\n` {
				i++
			}
			continue
		}
		if !hash_comments && c == `/` && i + 1 < n && content[i + 1] == `*` {
			in_blk = true
			i += 2
			continue
		}
		if c == `'` || c == `"` {
			in_str = c
		}
		out[i] = c
		i++
	}
	return out.bytestr()
}

// scan_egress_allowlist enforces zero-wildcard egress/CORS/CIDR allowlists outside comments.
fn scan_egress_allowlist(rel string, content string) []SafetyFinding {
	if rel.ends_with('_test.v') || rel.contains('tests/')
		|| rel == 'tools/gate_scan/scan_policy_lint.v' {
		return []SafetyFinding{}
	}
	no_comments := if rel.ends_with('.json') {
		content
	} else {
		strip_comments_keep_strings(content, rel.ends_with('.sh') || rel.ends_with('.env')
			|| rel.ends_with('.conf'))
	}
	mut out := []SafetyFinding{}
	for idx, raw_line in no_comments.split_into_lines() {
		t := raw_line.trim_space()
		if t.len == 0 {
			continue
		}
		hit := line_has_wildcard_egress(t)
		if hit.len > 0 {
			out << SafetyFinding{
				code:   'EGRESS_WILDCARD'
				rel:    rel
				line:   idx + 1
				detail: 'wildcard egress/allowlist entry forbidden: ${hit}'
			}
		}
	}
	return out
}

fn line_enables_pipefail(line string) bool {
	t := line.trim_space()
	if !t.starts_with('set ') {
		return false
	}
	fields := t.fields()
	for i := 1; i < fields.len; i++ {
		f := fields[i]
		if f == '-o' && i + 1 < fields.len && fields[i + 1] == 'pipefail' {
			return true
		}
		if f.starts_with('-') && !f.starts_with('--') && f.ends_with('o') && i + 1 < fields.len
			&& fields[i + 1] == 'pipefail' {
			return true
		}
		if f == '-opipefail' {
			return true
		}
	}
	return false
}

fn line_disables_pipefail(line string) bool {
	t := line.trim_space()
	if !t.starts_with('set ') {
		return false
	}
	fields := t.fields()
	for i := 1; i < fields.len; i++ {
		if fields[i] == '+o' && i + 1 < fields.len && fields[i + 1] == 'pipefail' {
			return true
		}
	}
	return false
}

fn blank_sh_quotes_and_comments(line string) string {
	mut out := []u8{len: line.len, init: ` `}
	mut in_sq := false
	mut in_dq := false
	mut i := 0
	for i < line.len {
		c := line[i]
		if in_sq {
			if c == `'` {
				in_sq = false
			}
			i++
			continue
		}
		if in_dq {
			if c == `\\` && i + 1 < line.len {
				i += 2
				continue
			}
			if c == `"` {
				in_dq = false
			}
			i++
			continue
		}
		if c == `\\` && i + 1 < line.len {
			i += 2
			continue
		}
		if c == `#` && (i == 0 || is_space(line[i - 1]) || line[i - 1] == `;`) {
			break
		}
		if c == `'` {
			in_sq = true
			i++
			continue
		}
		if c == `"` {
			in_dq = true
			i++
			continue
		}
		out[i] = c
		i++
	}
	return out.bytestr()
}

fn detect_heredoc_delim(clean_line string) string {
	idx := clean_line.index('<<') or { return '' }
	if idx + 2 < clean_line.len && clean_line[idx + 2] == `<` {
		// Here-string `<<<`, not heredoc.
		return ''
	}
	mut rest := clean_line[idx + 2..].trim_left('- \t')
	rest = rest.trim_left('\'"')
	mut end := 0
	for end < rest.len && (corpus.is_ident_char(rest[end]) || rest[end] == `-`) {
		end++
	}
	return if end > 0 { rest[..end] } else { '' }
}

// scan_sh_hidden_pipe_exit flags unquoted `|` / `|&` pipelines in shell scripts
// executed without `set -o pipefail`, blanking comments, quotes, case labels, and heredocs.
fn scan_sh_hidden_pipe_exit(rel string, content string) []SafetyFinding {
	if !rel.ends_with('.sh') {
		return []SafetyFinding{}
	}
	mut out := []SafetyFinding{}
	mut pipefail_on := false
	mut case_depth := 0
	mut heredoc_delim := ''
	for idx, raw_line in content.split_into_lines() {
		line_no := idx + 1
		if heredoc_delim.len > 0 {
			if raw_line.trim_space() == heredoc_delim {
				heredoc_delim = ''
			}
			continue
		}
		clean := blank_sh_quotes_and_comments(raw_line)
		t := clean.trim_space()
		if t.len == 0 {
			continue
		}
		if line_enables_pipefail(t) {
			pipefail_on = true
		} else if line_disables_pipefail(t) {
			pipefail_on = false
		}
		if t.starts_with('case ') {
			case_depth++
		} else if t == 'esac' && case_depth > 0 {
			case_depth--
		}
		if !pipefail_on {
			mut scan_from := 0
			if case_depth > 0 {
				if close_p := clean.index(')') {
					// Skip pattern alternations like `a|b) cmd ;;` inside case blocks.
					if !clean[..close_p].contains('$(') {
						scan_from = close_p + 1
					}
				}
			}
			// Skip `||` boolean OR; flag single `|` and `|&`.
			for i := scan_from; i < clean.len; i++ {
				if clean[i] == `|` {
					prev_pipe := i > 0 && clean[i - 1] == `|`
					next_pipe := i + 1 < clean.len && clean[i + 1] == `|`
					if !prev_pipe && !next_pipe {
						out << SafetyFinding{
							code:   'PIPE_WITHOUT_PIPEFAIL'
							rel:    rel
							line:   line_no
							detail: 'shell pipeline without active `set -o pipefail` masks left-hand exit code'
						}
						break
					}
				}
			}
		}
		hd := detect_heredoc_delim(clean)
		if hd.len > 0 {
			heredoc_delim = hd
		}
	}
	return out
}

fn collect_policy_files(repo_root string, explicit_files []string, exts []string) []string {
	clean_root := repo_root.trim_right('/')
	if explicit_files.len > 0 {
		mut out := []string{}
		for f in explicit_files {
			full := if f.starts_with('/') { f } else { '${clean_root}/${f}' }
			if os.is_file(full) {
				out << full
			}
		}
		return out
	}
	mut files := []string{}
	mut skip := corpus.default_skip_dirs()
	skip << '.scratch'
	for f in corpus.walk_corpus(clean_root, skip) {
		for ext in exts {
			if f.ends_with(ext) {
				files << f
				break
			}
		}
	}
	files.sort()
	return files
}

fn emit_policy_findings(checker_id string, all []SafetyFinding, n_files int) int {
	for f in all {
		eprintln('FAIL [${f.code}] ${f.rel}:${f.line}: ${f.detail}')
	}
	status := if all.len > 0 { 'fail' } else { 'pass' }
	disp := disposition_for_status(checker_id, status, all.len, '')
	if all.len > 0 {
		eprintln('VERDICT: RED (${all.len} ${checker_id} finding(s) across ${n_files} files, disposition=${disp.kind.str()})')
		return disp.exit_code
	}
	println('[PASS] ${checker_id} (0 findings across ${n_files} files, disposition=${disp.kind.str()})')
	return disp.exit_code
}

fn open_policy_file_or_abort(checker_id string, path string) corpus.MappedFile {
	return corpus.open_mapped_file(path) or {
		eprintln('FATAL [${checker_id}] cannot open ${path}: ${err}')
		exit(2)
	}
}

fn run_check_placeholders(repo_root string, explicit_files []string) int {
	clean_root := repo_root.trim_right('/')
	prefix := clean_root + '/'
	files := collect_policy_files(clean_root, explicit_files, ['.v', '.c', '.h', '.cu', '.cuh',
		'.sh', '.html', '.js', '.json', '.md'])
	mut all := []SafetyFinding{}
	for f in files {
		mut mf := open_policy_file_or_abort('check-placeholders', f)
		if !corpus.is_binary_buffer(mf.bytes()) {
			rel := if f.starts_with(prefix) { f[prefix.len..] } else { f }
			all << scan_placeholders(rel, mf.bytes().bytestr())
		}
		mf.close()
	}
	return emit_policy_findings('check-placeholders', all, files.len)
}

fn run_check_egress_allowlist(repo_root string, explicit_files []string) int {
	clean_root := repo_root.trim_right('/')
	prefix := clean_root + '/'
	files := collect_policy_files(clean_root, explicit_files, ['.v', '.json', '.conf', '.env',
		'.sh'])
	mut all := []SafetyFinding{}
	for f in files {
		mut mf := open_policy_file_or_abort('check-egress-allowlist', f)
		if !corpus.is_binary_buffer(mf.bytes()) {
			rel := if f.starts_with(prefix) { f[prefix.len..] } else { f }
			all << scan_egress_allowlist(rel, mf.bytes().bytestr())
		}
		mf.close()
	}
	return emit_policy_findings('check-egress-allowlist', all, files.len)
}

fn run_check_pipes(repo_root string, explicit_files []string) int {
	clean_root := repo_root.trim_right('/')
	prefix := clean_root + '/'
	files := collect_policy_files(clean_root, explicit_files, ['.sh'])
	mut all := []SafetyFinding{}
	for f in files {
		mut mf := open_policy_file_or_abort('check-pipes', f)
		if !corpus.is_binary_buffer(mf.bytes()) {
			rel := if f.starts_with(prefix) { f[prefix.len..] } else { f }
			all << scan_sh_hidden_pipe_exit(rel, mf.bytes().bytestr())
		}
		mf.close()
	}
	return emit_policy_findings('check-pipes', all, files.len)
}
