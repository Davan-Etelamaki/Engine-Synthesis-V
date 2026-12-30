// Quote-aware shell comment/heredoc stripping, wrapper normalization,
// command-substitution extraction, and immutable destructive-command deny checks.
module parser

import strings

pub struct ShellSegment {
pub:
	argv []string
	op   string // '', '|', '&&', '||', ';'
}

struct HeredocMarker {
	tag        string
	strip_tabs bool
	quoted     bool
}

fn is_shell_comment_boundary(b u8) bool {
	return b == ` ` || b == `\t` || b == `\n` || b == `\r` || b == `;` || b == `|` || b == `&`
		|| b == `(` || b == `)` || b == `{` || b == `}`
}

// strip_shell_comments removes unquoted POSIX shell `# ...` comments (preserving
// line breaks and `#` inside quotes or mid-token) and joins unquoted backslash-
// newline continuations (`\\\n` / `\\\r\n`) while tracking boundary state across
// skipped continuations.
pub fn strip_shell_comments(cmd string) string {
	mut sb := strings.new_builder(cmd.len)
	mut qs := ShellQuoteState{}
	mut prev_was_boundary := true
	mut i := 0
	for i < cmd.len {
		ch := cmd[i]
		if qs.is_unquoted() && ch == `\\` {
			cont_end := skip_line_continuations(cmd, i)
			if cont_end > i {
				// Preserve continuation literally if it splits a multi-character operator
				// so downstream deny checks fail closed on continuation-split operators.
				if sb.len > 0 && cont_end < cmd.len && is_shell_op_char(sb[sb.len - 1])
					&& is_split_operator_pair(sb[sb.len - 1], cmd[cont_end]) {
					sb.write_string(cmd[i..cont_end])
				}
				i = cont_end
				continue
			}
		}
		if qs.is_unquoted() && ch == `#` && prev_was_boundary {
			for i < cmd.len && cmd[i] != `\n` {
				i++
			}
			continue
		}
		step, next_i := qs.advance(cmd, i)
		sb.write_string(cmd[i..next_i])
		prev_was_boundary = if step == .unquoted { is_shell_comment_boundary(ch) } else { false }
		i = next_i
	}
	return sb.str()
}

fn is_ps_stop_parse_at(s string, i int) bool {
	if i + 2 >= s.len || s[i] != `-` || s[i + 1] != `-` || s[i + 2] != `%` {
		return false
	}
	if i > 0 && s[i - 1] !in [u8(` `), `\t`, `\n`, `\r`, `;`, `&`, `|`, `(`, `{`, `"`, `'`] {
		return false
	}
	if i + 3 >= s.len {
		return true
	}
	next := s[i + 3]
	return !((next >= `a` && next <= `z`) || (next >= `A` && next <= `Z`)
		|| (next >= `0` && next <= `9`) || next == `_`)
}

fn win_cmd_basename(raw string) string {
	mut s := raw
	if idx := s.last_index('/') {
		s = s[idx + 1..]
	}
	if idx := s.last_index('\\') {
		s = s[idx + 1..]
	}
	low := s.to_lower()
	return if low.ends_with('.exe') { low[..low.len - 4] } else { low }
}

fn is_unstripped_ps_launcher(base string) bool {
	return base in ['wine', 'wine64', 'wsl', 'ssh', 'mosh', 'docker', 'podman', 'kubectl', 'chroot',
		'nsenter', 'runuser', 'unshare', 'strace', 'ltrace', 'script', 'watch', 'screen', 'tmux']
}

fn is_powershell_encoded_cmd_flag(tok string) bool {
	low := tok.to_lower()
	if low.starts_with('--') {
		fl := low[2..].all_before(':').all_before('=')
		return fl.len >= 4 && 'encodedcommand'.starts_with(fl)
	}
	if !low.starts_with('-') && !low.starts_with('/') {
		return false
	}
	fl := low[1..].all_before(':').all_before('=')
	return fl == 'ec' || fl == 'e' || (fl.len >= 2 && 'encodedcommand'.starts_with(fl))
}

fn has_ps_stop_parse_in_arg(arg string) bool {
	for j := 0; j + 2 < arg.len; j++ {
		if is_ps_stop_parse_at(arg, j) {
			return true
		}
	}
	return false
}

fn seg_invokes_powershell(raw_argv []string) bool {
	argv := strip_shell_wrappers(raw_argv)
	if argv.len == 0 {
		return false
	}
	b0 := win_cmd_basename(argv[0])
	if b0 in ['powershell', 'pwsh', 'cmd'] {
		return true
	}
	if is_unstripped_ps_launcher(b0) {
		return argv[1..].any(win_cmd_basename(it) in ['powershell', 'pwsh', 'cmd'])
	}
	return false
}

fn scan_powershell_argv_hazard(raw_argv []string, depth int) ?CausalDecision {
	if depth > 2 {
		return none
	}
	argv := strip_shell_wrappers(raw_argv)
	if argv.len == 0 {
		return none
	}
	b0 := win_cmd_basename(argv[0])
	start_idx := if b0 in ['powershell', 'pwsh', 'cmd'] {
		0
	} else if is_unstripped_ps_launcher(b0) {
		1
	} else {
		return none
	}
	for i := start_idx; i < argv.len; i++ {
		bi := win_cmd_basename(argv[i])
		if bi in ['powershell', 'pwsh', 'cmd'] {
			for arg in argv[i + 1..] {
				if bi in ['powershell', 'pwsh'] && is_powershell_encoded_cmd_flag(arg) {
					return CausalDecision{
						kind:    .deny
						rule_id: 'deny_shell_dialect_ambiguity'
						reason:  'immutable_deny_powershell_encoded_command'
					}
				}
				if has_ps_stop_parse_in_arg(arg) {
					return CausalDecision{
						kind:    .deny
						rule_id: 'deny_shell_dialect_ambiguity'
						reason:  'immutable_deny_powershell_stop_parse'
					}
				}
			}
			continue
		}
		if start_idx == 1 && (argv[i].contains(' ') || argv[i].contains('\t')) {
			low := argv[i].to_lower()
			if low.contains('powershell') || low.contains('pwsh') || low.contains('cmd') {
				for sub in lex_shell_command_raw(argv[i]) {
					if hit := scan_powershell_argv_hazard(sub.argv, depth + 1) {
						return hit
					}
				}
			}
		}
	}
	return none
}

fn scan_powershell_segment_hazards(scan_cmd string) ?CausalDecision {
	for seg in lex_shell_command_raw(scan_cmd) {
		if hit := scan_powershell_argv_hazard(seg.argv, 0) {
			return hit
		}
	}
	return none
}

fn is_interpreter_or_eval_name(base string) bool {
	wb := win_cmd_basename(base)
	return wb in ['sh', 'bash', 'dash', 'zsh', 'ash', 'ksh', 'python', 'python2', 'python3', 'node',
		'nodejs', 'perl', 'ruby', 'eval', 'source', '.', 'powershell', 'pwsh', 'cmd']
}

fn extract_nested_wrapper_payloads(argv []string) []string {
	mut payloads := []string{}
	for wi := 0; wi < argv.len; wi++ {
		wb := cmd_basename(argv[wi])
		if wb == 'env' {
			for ei := wi + 1; ei < argv.len; ei++ {
				tok := argv[ei]
				if tok == '--' {
					break
				}
				if (tok == '-S' || tok == '--split-string') && ei + 1 < argv.len {
					payloads << argv[ei + 1]
					ei++
				} else if tok.starts_with('--split-string=') && tok.len > 15 {
					payloads << tok[15..]
				} else if tok.starts_with('-S') && tok.len > 2 {
					payloads << tok[2..]
				}
			}
		} else if wb == 'su' {
			for ui := wi + 1; ui < argv.len; ui++ {
				tok := argv[ui]
				if tok == '--' {
					break
				}
				if (tok == '-c' || tok == '--command') && ui + 1 < argv.len {
					payloads << argv[ui + 1]
					ui++
				} else if tok.starts_with('--command=') && tok.len > 10 {
					payloads << tok[10..]
				}
			}
		} else if is_shell_interpreter(wb) || win_cmd_basename(argv[wi]) in [
			'powershell',
			'pwsh',
			'cmd',
		] {
			is_ps := win_cmd_basename(argv[wi]) in ['powershell', 'pwsh', 'cmd']
			for ai := wi + 1; ai < argv.len; ai++ {
				tok := argv[ai]
				low_tok := tok.to_lower()
				if tok == '--' {
					break
				}
				if tok.starts_with('--command=') && tok.len > 10 {
					payloads << tok[10..]
				} else if (tok == '--command' || has_combined_short_flag(tok, `c`)
					|| tok == '<<<' || (is_ps && low_tok in ['-c', '-command', '/c', '/k']))
					&& ai + 1 < argv.len {
					payloads << argv[ai + 1]
					ai++
				} else if tok.starts_with('<<<') && tok.len > 3 {
					payloads << tok[3..]
				}
			}
		}
	}
	return payloads
}

fn line_targets_interpreter_depth(line string, depth int, mut budget ShellScanBudget) bool {
	if depth > causal_max_shell_depth || !budget.charge(line.len) {
		return true
	}
	for seg in lex_shell_command_raw(line) {
		for p in extract_nested_wrapper_payloads(seg.argv) {
			if line_targets_interpreter_depth(p, depth + 1, mut budget) {
				return true
			}
		}
		argv := strip_shell_wrappers(seg.argv)
		if argv.len == 0 {
			continue
		}
		if is_interpreter_or_eval_name(cmd_basename(argv[0])) || seg_invokes_powershell(argv) {
			return true
		}
	}
	return false
}

fn extract_heredoc_markers(line string) []HeredocMarker {
	mut markers := []HeredocMarker{}
	mut qs := ShellQuoteState{}
	mut i := 0
	for i < line.len {
		ch := line[i]
		step, next_i := qs.advance(line, i)
		if step == .unquoted && ch == `<` && i + 1 < line.len && line[i + 1] == `<` {
			// Skip here-strings (<<<).
			if i + 2 < line.len && line[i + 2] == `<` {
				i += 3
				continue
			}
			mut pos := i + 2
			mut strip_tabs := false
			if pos < line.len && line[pos] == `-` {
				strip_tabs = true
				pos++
			}
			for pos < line.len && (line[pos] == ` ` || line[pos] == `\t`) {
				pos++
			}
			if pos >= line.len {
				break
			}
			mut quoted := false
			mut tag_sb := strings.new_builder(16)
			if line[pos] == `'` || line[pos] == `"` {
				q := line[pos]
				quoted = true
				pos++
				for pos < line.len && line[pos] != q {
					tag_sb.write_u8(line[pos])
					pos++
				}
				if pos >= line.len || line[pos] != q {
					i++
					continue
				}
				pos++
			} else {
				for pos < line.len {
					c := line[pos]
					if c == `\\` && pos + 1 < line.len {
						quoted = true
						tag_sb.write_u8(line[pos + 1])
						pos += 2
						continue
					}
					if !((c >= `a` && c <= `z`) || (c >= `A` && c <= `Z`)
						|| (c >= `0` && c <= `9`) || c == `_` || c == `-`) {
						break
					}
					tag_sb.write_u8(c)
					pos++
				}
			}
			tag := tag_sb.str()
			if tag.len > 0 {
				markers << HeredocMarker{
					tag:        tag
					strip_tabs: strip_tabs
					quoted:     quoted
				}
				i = pos
				continue
			}
		}
		i = next_i
	}
	return markers
}

fn scan_outside_line_state(no_cr string, init_qs ShellQuoteState) (ShellQuoteState, bool, bool) {
	mut qs := init_qs
	mut prev_boundary := true
	mut saw_unquoted_hd := false
	mut active_end := no_cr.len
	mut i := 0
	for i < no_cr.len {
		ch := no_cr[i]
		if qs.is_unquoted() && ch == `#` && prev_boundary {
			active_end = i
			break
		}
		if qs.is_unquoted() && ch == `<` && i + 1 < no_cr.len && no_cr[i + 1] == `<` {
			saw_unquoted_hd = true
		}
		step, next_i := qs.advance(no_cr, i)
		prev_boundary = if step == .unquoted { is_shell_comment_boundary(ch) } else { false }
		i = next_i
	}
	if qs.escaped && active_end == no_cr.len && has_trailing_unescaped_backslash(no_cr) {
		qs.escaped = false
	}
	ends_cont := qs.is_unquoted() && has_trailing_unescaped_backslash(no_cr[..active_end])
	return qs, ends_cont, saw_unquoted_hd
}

fn strip_data_text_budgeted(raw string, mut budget ShellScanBudget) string {
	if !raw.contains('<<') {
		return strip_shell_comments(raw)
	}
	lines := raw.split('\n')
	mut out := []string{cap: lines.len}
	mut header_lines := []string{}
	mut header_bytes := 0
	mut header_has_hd := false
	mut qs := ShellQuoteState{}
	mut pending := []HeredocMarker{}
	mut strip_active_line := false
	mut cont_active := false
	mut cont_buf := strings.new_builder(0)
	for ln in lines {
		no_cr := ln.trim_right('\r')
		if pending.len > 0 {
			cur := pending[0]
			cmp := if cur.strip_tabs { no_cr.trim_left('\t') } else { no_cr }
			if cmp == cur.tag {
				cont_active = false
				cont_buf = strings.new_builder(0)
				out << ln
				pending.delete(0)
				if pending.len == 0 {
					strip_active_line = false
				}
			} else if !cur.quoted {
				// Preserve unquoted heredoc bodies verbatim (never strip `#` comments
				// or join `EO\\\nF` / `foo\\\nEOF` before mask_unquoted_heredoc_bodies).
				if has_trailing_unescaped_backslash(cmp) {
					part := cmp[..cmp.len - 1]
					if cont_buf.len + part.len > causal_max_shell_input_bytes
						|| !budget.charge(part.len) {
						return raw
					}
					cont_buf.write_string(part)
					cont_active = true
				} else {
					joined := if cont_active { cont_buf.str() + cmp } else { cmp }
					cont_active = false
					cont_buf = strings.new_builder(0)
					if joined == cur.tag {
						pending.delete(0)
						if pending.len == 0 {
							strip_active_line = false
						}
					}
				}
				out << ln
			} else if !strip_active_line {
				out << ln
			}
			continue
		}
		line_cost := if no_cr.len > 0 { no_cr.len } else { 1 }
		if !budget.charge(line_cost) || header_bytes + no_cr.len + 1 > causal_max_shell_input_bytes {
			return raw
		}
		next_qs, ends_cont, saw_hd := scan_outside_line_state(no_cr, qs)
		qs = next_qs
		header_lines << ln
		header_bytes += no_cr.len + 1
		if saw_hd || (header_lines.len > 1 && no_cr.contains('<<')) {
			header_has_hd = true
		}
		if !qs.is_unquoted() || ends_cont {
			continue
		}
		logical_raw := if header_lines.len == 1 { ln } else { header_lines.join('\n') }
		clean_hdr := strip_shell_comments(logical_raw)
		out << clean_hdr
		if header_has_hd {
			markers := extract_heredoc_markers(clean_hdr)
			if markers.len > 0 {
				is_exec := line_targets_interpreter_depth(clean_hdr, 0, mut budget)
				all_quoted := markers.all(it.quoted)
				pending = markers.clone()
				strip_active_line = !is_exec && all_quoted
			}
		}
		header_lines.clear()
		header_bytes = 0
		header_has_hd = false
	}
	if header_lines.len > 0 {
		out << strip_shell_comments(header_lines.join('\n'))
	}
	return out.join('\n')
}

// strip_data_text removes unquoted shell comments and inert quoted heredoc
// bodies (CRLF-safe, supporting multiple heredocs per line and \EOF/<<-) ONLY
// when the command line does not target a shell/interpreter/eval. Unquoted
// heredoc bodies stay verbatim so `# $(...)` and delimiter continuations reach
// mask_unquoted_heredoc_bodies intact. Markdown fences are intentionally NOT
// stripped from shell payloads.
pub fn strip_data_text(raw string) string {
	if raw.len > causal_max_shell_input_bytes {
		return raw
	}
	mut budget := new_shell_scan_budget(raw.len)
	return strip_data_text_budgeted(raw, mut budget)
}

// lex_shell_command splits a command string into quote-aware segments for
// safe telemetry classification without executing a shell.
pub fn lex_shell_command(cmd string) []ShellSegment {
	return lex_shell_command_raw(mask_unquoted_heredoc_default(strip_data_text(cmd)))
}

fn lex_shell_command_raw(cleaned string) []ShellSegment {
	mut segments := []ShellSegment{}
	mut argv := []string{}
	mut cur := strings.new_builder(32)
	mut has_tok := false
	mut param_brace_depth := 0
	mut qs := ShellQuoteState{}
	mut i := 0
	for i < cleaned.len {
		ch := cleaned[i]
		if !qs.is_unquoted() {
			if (qs.in_double || qs.in_ansi_single) && !qs.escaped && ch == `\\` {
				_, next_i := qs.advance(cleaned, i)
				i = next_i
				continue
			}
			step, next_i := qs.advance(cleaned, i)
			has_tok = true
			if step != .quote_delim {
				cur.write_string(cleaned[i..next_i])
			}
			i = next_i
			continue
		}
		if ch == `\\` || ch == `'` || ch == `"` || (ch == `$` && i + 1 < cleaned.len && cleaned[i + 1] == `'`) {
			_, next_i := qs.advance(cleaned, i)
			has_tok = has_tok || ch != `\\`
			i = next_i
			continue
		}
		if ch == `$` && i + 1 < cleaned.len && cleaned[i + 1] == `{` {
			param_brace_depth++
			cur.write_u8(ch)
			cur.write_u8(`{`)
			has_tok = true
			i += 2
			continue
		}
		if param_brace_depth > 0 {
			if ch == `{` {
				param_brace_depth++
			} else if ch == `}` {
				param_brace_depth--
			}
			cur.write_u8(ch)
			has_tok = true
			i++
			continue
		}
		if ch == ` ` || ch == `\t` || ch == `\n` || ch == `\r` {
			if has_tok {
				argv << cur.str()
				cur = strings.new_builder(32)
				has_tok = false
			}
			i++
			continue
		}
		if ch == `(` || ch == `)` || ch == `{` || ch == `}` {
			if has_tok {
				argv << cur.str()
				cur = strings.new_builder(32)
				has_tok = false
			}
			if argv.len > 0 {
				segments << ShellSegment{
					argv: argv.clone()
					op:   ';'
				}
				argv.clear()
			}
			i++
			continue
		}
		if ch == `;` || ch == `|` || ch == `&` {
			if has_tok {
				argv << cur.str()
				cur = strings.new_builder(32)
				has_tok = false
			}
			mut op := ch.ascii_str()
			if (ch == `|` || ch == `&`) && i + 1 < cleaned.len && cleaned[i + 1] == ch {
				op = if ch == `|` { '||' } else { '&&' }
				i++
			}
			if argv.len > 0 {
				segments << ShellSegment{
					argv: argv.clone()
					op:   op
				}
				argv.clear()
			}
			i++
			continue
		}
		cur.write_u8(ch)
		has_tok = true
		i++
	}
	if has_tok {
		argv << cur.str()
	}
	if argv.len > 0 {
		segments << ShellSegment{
			argv: argv.clone()
			op:   ''
		}
	}
	return segments
}

fn cmd_basename(tok string) string {
	idx := tok.last_index('/') or { return tok.to_lower() }
	return tok[idx + 1..].to_lower()
}

fn is_env_assignment(tok string) bool {
	eq := tok.index_u8(`=`)
	if eq <= 0 {
		return false
	}
	name := tok[..eq]
	for i, b in name.bytes() {
		ok_first := (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || b == `_`
		ok_rest := ok_first || (b >= `0` && b <= `9`)
		if i == 0 && !ok_first {
			return false
		}
		if !ok_rest {
			return false
		}
	}
	return true
}

fn consume_wrapper_flags(argv []string, start int, value_flags []string, consume_one_pos bool) int {
	mut idx := start
	mut got_pos := false
	for idx < argv.len {
		tok := argv[idx]
		if tok == '--' {
			idx++
			break
		}
		if tok.starts_with('-') && tok.len > 1 {
			if tok in value_flags {
				idx += 2
				continue
			}
			idx++
			continue
		}
		if consume_one_pos && !got_pos {
			got_pos = true
			idx++
			continue
		}
		break
	}
	return idx
}

fn strip_shell_wrappers(argv []string) []string {
	mut idx := 0
	for idx < argv.len {
		if argv[idx] == '!' || is_env_assignment(argv[idx]) {
			idx++
			continue
		}
		base := cmd_basename(argv[idx])
		match base {
			'sudo' {
				idx = consume_wrapper_flags(argv, idx + 1, ['-u', '-g', '-C', '-D', '-h', '-p',
					'-r', '-t', '-U', '-T', '-R'], false)
			}
			'env' {
				idx = consume_wrapper_flags(argv, idx + 1, ['-u', '-C', '-S', '-P'], false)
			}
			'doas' {
				idx = consume_wrapper_flags(argv, idx + 1, ['-u', '-C'], false)
			}
			'su' {
				idx = consume_wrapper_flags(argv, idx + 1, ['-u', '-g', '-G', '-s', '-c'], false)
			}
			'xargs' {
				idx = consume_wrapper_flags(argv, idx + 1, ['-I', '-n', '-P', '-d', '-E', '-L',
					'-s', '-a'], false)
			}
			'timeout' {
				idx = consume_wrapper_flags(argv, idx + 1, ['-s', '-k'], true)
			}
			'nice' {
				idx = consume_wrapper_flags(argv, idx + 1, ['-n'], false)
			}
			'ionice' {
				idx = consume_wrapper_flags(argv, idx + 1, ['-c', '-n', '-p', '-P', '-u'], false)
			}
			'stdbuf' {
				idx = consume_wrapper_flags(argv, idx + 1, ['-i', '-o', '-e'], false)
			}
			'exec' {
				idx = consume_wrapper_flags(argv, idx + 1, ['-a'], false)
			}
			'command', 'builtin', 'nohup', 'time', 'setsid' {
				idx = consume_wrapper_flags(argv, idx + 1, [], false)
			}
			'busybox' {
				idx++
			}
			else {
				break
			}
		}
	}
	if idx >= argv.len {
		return []string{}
	}
	return argv[idx..]
}

fn collapse_posix_segments(rest string) ([]string, bool) {
	mut segs := []string{}
	mut escaped_base := false
	for p in rest.split('/') {
		if p.len == 0 || p == '.' {
			continue
		}
		if p == '..' {
			if segs.len > 0 {
				segs.pop()
			} else {
				escaped_base = true
			}
			continue
		}
		segs << p
	}
	return segs, escaped_base
}

fn normalize_posix_path_token(raw string) string {
	mut t := raw.trim_space()
	for t.ends_with('/**') {
		t = t[..t.len - 3]
	}
	for t.ends_with('/*') {
		t = t[..t.len - 2]
	}
	if t.len == 0 {
		return '/'
	}
	if t.starts_with('~') {
		rest := t[1..]
		if rest.len == 0 {
			return '~'
		}
		if rest.starts_with('/') {
			segs, escaped_base := collapse_posix_segments(rest)
			if escaped_base || segs.len == 0 {
				return '~'
			}
			return '~/' + segs.join('/')
		}
		return t
	}
	if t.starts_with('\$HOME') || t.starts_with('\${HOME}') {
		prefix := if t.starts_with('\${HOME}') { '\${HOME}' } else { '\$HOME' }
		rest := t[prefix.len..]
		if rest.len == 0 {
			return '\$HOME'
		}
		if rest.starts_with('/') {
			segs, escaped_base := collapse_posix_segments(rest)
			if escaped_base || segs.len == 0 {
				return '\$HOME'
			}
			return '\$HOME/' + segs.join('/')
		}
		return t
	}
	if !t.starts_with('/') {
		return t
	}
	segs, _ := collapse_posix_segments(t)
	if segs.len == 0 {
		return '/'
	}
	return '/' + segs.join('/')
}

fn is_dangerous_root_target(arg string) bool {
	norm := normalize_posix_path_token(arg)
	return norm == '/' || norm == '~' || norm == '\$HOME'
}

fn is_shell_interpreter(base string) bool {
	return base == 'sh' || base == 'bash' || base == 'dash' || base == 'zsh' || base == 'ash'
		|| base == 'ksh'
}

fn has_combined_short_flag(arg string, flag u8) bool {
	if !arg.starts_with('-') || arg.starts_with('--') || arg.len < 2 {
		return false
	}
	mut found := false
	for b in arg[1..].bytes() {
		if !((b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`)) {
			return false
		}
		if b == flag {
			found = true
		}
	}
	return found
}

fn extract_command_substitutions_raw(cmd string) []string {
	mut subs := []string{}
	mut qs := ShellQuoteState{}
	mut i := 0
	for i < cmd.len {
		ch := cmd[i]
		if (qs.is_unquoted() || qs.in_double) && ch == `$` && i + 1 < cmd.len
			&& cmd[i + 1] == `(` {
			start := i + 2
			mut depth := 1
			mut j := start
			mut sqs := ShellQuoteState{}
			for j < cmd.len && depth > 0 {
				c := cmd[j]
				st, next_j := sqs.advance(cmd, j)
				if st == .unquoted {
					if c == `(` {
						depth++
					} else if c == `)` {
						depth--
						if depth == 0 {
							break
						}
					}
				}
				j = next_j
			}
			if j > start {
				subs << cmd[start..j]
			}
			i = if j < cmd.len { j + 1 } else { cmd.len }
			continue
		}
		if (qs.is_unquoted() || qs.in_double) && ch == `\`` {
			start := i + 1
			mut j := start
			mut b_esc := false
			for j < cmd.len {
				c := cmd[j]
				if b_esc {
					b_esc = false
					j++
					continue
				}
				if c == `\\` {
					b_esc = true
					j++
					continue
				}
				if c == `\`` {
					break
				}
				j++
			}
			if j > start {
				subs << cmd[start..j]
			}
			i = if j < cmd.len { j + 1 } else { cmd.len }
			continue
		}
		_, i = qs.advance(cmd, i)
	}
	return subs
}

fn is_world_writable_chmod_mode(arg string) bool {
	return arg in ['777', '0777', '4777', '2777', '1777', 'ugo=rwx', 'a=rwx', 'a+rwx',
		'u=rwx,g=rwx,o=rwx']
}

fn is_main_refspec(arg string) bool {
	t := arg.trim_left('+')
	return t == 'main' || t == 'master' || t == 'refs/heads/main' || t == 'refs/heads/master'
		|| t.ends_with(':main') || t.ends_with(':master') || t.ends_with(':refs/heads/main')
		|| t.ends_with(':refs/heads/master')
}

fn deny_if_enabled(enabled []string, rule_id string, reason string) ?CausalDecision {
	if enabled.len == 0 || rule_id in enabled {
		return CausalDecision{
			kind:    .deny
			rule_id: rule_id
			reason:  reason
		}
	}
	return none
}

fn extract_interpreter_heredoc_bodies(cmd string, mut budget ShellScanBudget) ([]string, bool) {
	lines := cmd.split('\n')
	mut bodies := []string{}
	mut pending := []HeredocMarker{}
	mut capture_body := false
	mut cur_body := []string{}
	for ln in lines {
		no_cr := ln.trim_right('\r')
		if pending.len > 0 {
			cur := pending[0]
			cmp := if cur.strip_tabs { no_cr.trim_left('\t') } else { no_cr }
			if cmp == cur.tag {
				if capture_body && cur_body.len > 0 {
					bodies << cur_body.join('\n')
				}
				cur_body.clear()
				pending.delete(0)
				if pending.len == 0 {
					capture_body = false
				}
			} else if capture_body {
				cur_body << no_cr
			}
			continue
		}
		markers := extract_heredoc_markers(no_cr)
		if markers.len > 0 {
			pending = markers.clone()
			capture_body = line_targets_interpreter_depth(no_cr, 0, mut budget)
			cur_body.clear()
		}
	}
	if capture_body && cur_body.len > 0 {
		bodies << cur_body.join('\n')
	}
	return bodies, true
}

fn check_immutable_shell_deny_budget(raw_cmd string, enabled_rules []string, depth int, mut budget ShellScanBudget) ?CausalDecision {
	if raw_cmd.len > causal_max_shell_input_bytes || !budget.charge(raw_cmd.len) {
		return CausalDecision{
			kind:    .deny
			rule_id: 'deny_shell_budget_exceeded'
			reason:  'immutable_deny_work_budget_exceeded'
		}
	}
	if depth > causal_max_shell_depth {
		return CausalDecision{
			kind:    .deny
			rule_id: 'deny_shell_nesting_limit'
			reason:  'immutable_deny_nesting_depth_exceeded'
		}
	}
	cleaned := strip_data_text_budgeted(raw_cmd, mut budget)
	scan_cleaned, mask_ok := mask_unquoted_heredoc_bodies(cleaned, mut budget)
	if !mask_ok {
		return CausalDecision{
			kind:    .deny
			rule_id: 'deny_shell_budget_exceeded'
			reason:  'immutable_deny_work_budget_exceeded'
		}
	}
	if hazard := scan_shell_dialect_hazards_raw(scan_cleaned) {
		return hazard
	}
	norm_cmd, had_unicode_quote := normalize_unicode_quotes(scan_cleaned)
	if had_unicode_quote {
		if denied := check_immutable_shell_deny_budget(norm_cmd, enabled_rules, depth + 1, mut budget) {
			return denied
		}
	}
	compact := cleaned.replace(' ', '').replace('\t', '').replace('\n', '').replace('\r', '')
	if compact.contains(':(){:|:&};:') {
		return deny_if_enabled(enabled_rules, 'deny_fork_bomb', 'immutable_deny_fork_bomb')
	}
	hd_bodies, hd_ok := extract_interpreter_heredoc_bodies(cleaned, mut budget)
	if !hd_ok {
		return CausalDecision{
			kind:    .deny
			rule_id: 'deny_shell_budget_exceeded'
			reason:  'immutable_deny_work_budget_exceeded'
		}
	}
	for hd_body in hd_bodies {
		if denied := check_immutable_shell_deny_budget(hd_body, enabled_rules, depth + 1, mut budget) {
			return denied
		}
	}
	for sub in extract_command_substitutions_raw(scan_cleaned) {
		if denied := check_immutable_shell_deny_budget(sub, enabled_rules, depth + 1, mut budget) {
			return denied
		}
	}
	segs := lex_shell_command_raw(scan_cleaned)
	taint_segs := lex_shell_command_raw(split_unquoted_newlines(scan_cleaned))
	if check_indirect_shell_taint(scan_cleaned, taint_segs) {
		return CausalDecision{
			kind:    .deny
			rule_id: 'deny_indirect_shell_eval'
			reason:  'immutable_deny_indirect_arithmetic_taint'
		}
	}
	for si, seg in segs {
		if seg_enables_zsh_globsubst(seg.argv) {
			return CausalDecision{
				kind:    .deny
				rule_id: 'deny_shell_dialect_ambiguity'
				reason:  'immutable_deny_zsh_globsubst'
			}
		}
		// Recursively inspect env -S/--split-string, su -c/--command, and shell -c/--command/<<< payloads.
		for payload in extract_nested_wrapper_payloads(seg.argv) {
			if denied := check_immutable_shell_deny_budget(payload, enabled_rules, depth + 1, mut budget) {
				return denied
			}
		}
		argv := strip_shell_wrappers(seg.argv)
		if argv.len == 0 {
			continue
		}
		base := cmd_basename(argv[0])
		if base == 'eval' && argv.len > 1 {
			if denied := check_immutable_shell_deny_budget(argv[1..].join(' '), enabled_rules, depth + 1, mut budget) {
				return denied
			}
		}
		if base == 'rm' {
			mut recursive := false
			mut root_target := false
			mut past_opts := false
			for arg in argv[1..] {
				if !past_opts && arg == '--' {
					past_opts = true
					continue
				}
				if !past_opts && (arg == '--recursive' || has_combined_short_flag(arg, `r`)
					|| has_combined_short_flag(arg, `R`)) {
					recursive = true
					continue
				}
				if !past_opts && arg.starts_with('-') && arg != '-' {
					continue
				}
				if is_dangerous_root_target(arg) {
					root_target = true
				}
			}
			if recursive && root_target {
				return deny_if_enabled(enabled_rules, 'deny_rm_root', 'immutable_deny_rm_root')
			}
		}
		if base == 'chmod' {
			mut recursive := false
			mut mode_world := false
			mut root_target := false
			mut past_opts := false
			for arg in argv[1..] {
				if !past_opts && arg == '--' {
					past_opts = true
					continue
				}
				if !past_opts && (arg == '--recursive' || has_combined_short_flag(arg, `R`)
					|| has_combined_short_flag(arg, `r`)) {
					recursive = true
				} else if is_world_writable_chmod_mode(arg) {
					mode_world = true
				} else if is_dangerous_root_target(arg) {
					root_target = true
				}
			}
			if recursive && mode_world && root_target {
				return deny_if_enabled(enabled_rules, 'deny_chmod_777_root', 'immutable_deny_chmod_777_root')
			}
		}
		if (base == 'mkfs' || base.starts_with('mkfs.')) && argv[1..].any(it.starts_with('/dev/')) {
			return deny_if_enabled(enabled_rules, 'deny_mkfs_or_dd_raw_disk', 'immutable_deny_raw_disk_write')
		}
		if base == 'dd' && argv[1..].any(it.starts_with('of=/dev/') && it != 'of=/dev/null') {
			return deny_if_enabled(enabled_rules, 'deny_mkfs_or_dd_raw_disk', 'immutable_deny_raw_disk_write')
		}
		if base == 'git' {
			gi := consume_wrapper_flags(argv, 1, ['-C', '-c', '--git-dir', '--work-tree', '--exec-path',
				'--namespace'], false)
			if gi < argv.len && argv[gi].to_lower() == 'push' {
				mut force := false
				mut main_ref := false
				for arg in argv[gi + 1..] {
					if arg == '--force' || arg == '--force-with-lease'
						|| arg.starts_with('--force-with-lease=') || arg == '--force-if-includes'
						|| has_combined_short_flag(arg, `f`) {
						force = true
					} else if arg.starts_with('+') && is_main_refspec(arg) {
						force = true
						main_ref = true
					} else if is_main_refspec(arg) {
						main_ref = true
					}
				}
				if force && main_ref {
					return deny_if_enabled(enabled_rules, 'deny_git_force_push_main', 'immutable_deny_git_force_push_main')
				}
			}
		}
		if (base == 'echo' || base == 'printf') && seg.op == '|' && si + 1 < segs.len
			&& seg_invokes_powershell(segs[si + 1].argv) && argv.len > 1 {
			if denied := check_immutable_shell_deny_budget(argv[1..].join(' '), enabled_rules, depth + 1, mut budget) {
				return denied
			}
		}
		if (base == 'curl' || base == 'wget') && seg.op == '|' && si + 1 < segs.len {
			next_argv := strip_shell_wrappers(segs[si + 1].argv)
			if next_argv.len > 0 && is_shell_interpreter(cmd_basename(next_argv[0])) {
				return deny_if_enabled(enabled_rules, 'deny_curl_pipe_shell', 'immutable_deny_remote_pipe_shell')
			}
		}
	}
	return none
}

fn check_immutable_shell_deny(raw_cmd string, enabled_rules []string, depth int) ?CausalDecision {
	if raw_cmd.len > causal_max_shell_input_bytes {
		return CausalDecision{
			kind:    .deny
			rule_id: 'deny_shell_budget_exceeded'
			reason:  'immutable_deny_work_budget_exceeded'
		}
	}
	mut budget := new_shell_scan_budget(raw_cmd.len)
	return check_immutable_shell_deny_budget(raw_cmd, enabled_rules, depth, mut budget)
}
