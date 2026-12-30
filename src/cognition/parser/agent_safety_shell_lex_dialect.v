// Shared shell quote-state machine (incl. ANSI-C $'...'), work budget,
// dialect-ambiguity hazards (Dash &>, continuation-split operators, Zsh globsubst,
// PowerShell --% stop-parsing, Unicode smart-quote smuggling), and delayed
// indirect arithmetic/variable-sink taint checks.
module parser

import strings

const causal_max_shell_depth = 4
const causal_max_shell_input_bytes = 65536

struct ShellScanBudget {
mut:
	remaining int
}

fn new_shell_scan_budget(raw_len int) ShellScanBudget {
	mut base := if raw_len > 0 { raw_len } else { 1 }
	if base > causal_max_shell_input_bytes {
		base = causal_max_shell_input_bytes
	}
	return ShellScanBudget{
		remaining: base * causal_max_shell_depth
	}
}

fn (mut b ShellScanBudget) charge(cost int) bool {
	c := if cost > 0 { cost } else { 1 }
	if b.remaining < c {
		b.remaining = 0
		return false
	}
	b.remaining -= c
	return true
}

enum QuoteStepKind {
	unquoted
	quote_delim
	escaped_char
	in_single
	in_double
}

struct ShellQuoteState {
mut:
	in_single      bool
	in_ansi_single bool
	in_double      bool
	escaped        bool
}

fn (q &ShellQuoteState) is_unquoted() bool {
	return !q.in_single && !q.in_ansi_single && !q.in_double && !q.escaped
}

fn preceded_by_odd_unescaped_dollars(cmd string, i int) bool {
	mut dollars := 0
	mut j := i - 1
	for j >= 0 && cmd[j] == `$` {
		dollars++
		j--
	}
	if dollars == 0 {
		return false
	}
	mut bs := 0
	for j >= 0 && cmd[j] == `\\` {
		bs++
		j--
	}
	if (bs & 1) == 1 {
		dollars--
	}
	return (dollars & 1) == 1
}

// advance steps one quote-aware transition across POSIX single quotes,
// ANSI-C $'...' (honoring \' and \\, without treating $$'...' as ANSI-C),
// double quotes, and backslash escapes.
fn (mut q ShellQuoteState) advance(cmd string, i int) (QuoteStepKind, int) {
	ch := cmd[i]
	if q.escaped {
		q.escaped = false
		return .escaped_char, i + 1
	}
	if q.in_ansi_single {
		if ch == `\\` {
			q.escaped = true
			return .in_single, i + 1
		}
		if ch == `'` {
			q.in_ansi_single = false
			return .quote_delim, i + 1
		}
		return .in_single, i + 1
	}
	if q.in_single {
		if ch == `'` {
			q.in_single = false
			return .quote_delim, i + 1
		}
		return .in_single, i + 1
	}
	if q.in_double {
		if ch == `\\` {
			q.escaped = true
			return .in_double, i + 1
		}
		if ch == `"` {
			q.in_double = false
			return .quote_delim, i + 1
		}
		return .in_double, i + 1
	}
	if ch == `\\` {
		q.escaped = true
		return .escaped_char, i + 1
	}
	if ch == `$` && i + 1 < cmd.len && cmd[i + 1] == `'`
		&& !preceded_by_odd_unescaped_dollars(cmd, i) {
		q.in_ansi_single = true
		return .quote_delim, i + 2
	}
	if ch == `'` {
		q.in_single = true
		return .quote_delim, i + 1
	}
	if ch == `"` {
		q.in_double = true
		return .quote_delim, i + 1
	}
	return .unquoted, i + 1
}

fn is_shell_op_char(b u8) bool {
	return b == `&` || b == `|` || b == `<` || b == `>` || b == `;`
}

fn is_split_operator_pair(a u8, b u8) bool {
	return (a == `&` && (b == `&` || b == `>`)) || (a == `|` && (b == `|` || b == `&`))
		|| (a == `<` && (b == `<` || b == `&` || b == `>`))
		|| (a == `>` && (b == `>` || b == `&` || b == `|`)) || (a == `;` && b == `;`)
}

fn skip_line_continuations(cmd string, start int) int {
	mut pos := start
	for pos < cmd.len && cmd[pos] == `\\` {
		if pos + 1 < cmd.len && cmd[pos + 1] == `\n` {
			pos += 2
			continue
		}
		if pos + 2 < cmd.len && cmd[pos + 1] == `\r` && cmd[pos + 2] == `\n` {
			pos += 3
			continue
		}
		break
	}
	return pos
}

// extract_expandable_heredoc_tokens extracts shell-expandable constructs (${...}, $(...),
// $((...)), $[...], `...`) from an unquoted non-interpreter heredoc body line so prose
// apostrophes like "don't" cannot desync quoting while active expansions remain scanned.
fn extract_expandable_heredoc_tokens(ln string) string {
	if !ln.contains('\$') && !ln.contains('`') {
		return ''
	}
	mut kept := []string{}
	mut i := 0
	for i < ln.len {
		if ln[i] == `\\` && i + 1 < ln.len {
			i += 2
			continue
		}
		if ln[i] == `$` && i + 1 < ln.len && ln[i + 1] in [`{`, `(`, `[`] {
			open_ch := ln[i + 1]
			close_ch := if open_ch == `{` {
				u8(`}`)
			} else if open_ch == `(` {
				u8(`)`)
			} else {
				u8(`]`)
			}
			_, next_i := scan_balanced_arith(ln, i + 2, open_ch, close_ch, 1)
			kept << ln[i..next_i]
			i = next_i
			continue
		}
		if ln[i] == `\`` {
			mut j := i + 1
			for j < ln.len {
				if ln[j] == `\\` && j + 1 < ln.len {
					j += 2
					continue
				}
				if ln[j] == `\`` {
					j++
					break
				}
				j++
			}
			kept << ln[i..j]
			i = j
			continue
		}
		i++
	}
	return kept.join(' ')
}

fn has_trailing_unescaped_backslash(s string) bool {
	mut bs := 0
	for i := s.len - 1; i >= 0 && s[i] == `\\`; i-- {
		bs++
	}
	return (bs & 1) == 1
}

// mask_unquoted_heredoc_bodies replaces non-interpreter unquoted heredoc body lines with
// only their expandable tokens (preserving line breaks and terminating each closed heredoc
// with `;`), handling backslash-continued delimiter lines and Dash non-joining termination
// with a bounded line buffer and O(N) strings.Builder accumulation.
fn mask_unquoted_heredoc_bodies(cmd string, mut budget ShellScanBudget) (string, bool) {
	if !cmd.contains('<<') {
		return cmd, true
	}
	lines := cmd.split('\n')
	mut out := []string{cap: lines.len}
	mut hdr_lines := []string{}
	mut hdr_cont := false
	mut pending := []HeredocMarker{}
	mut mask_body := false
	mut cont_active := false
	mut cont_buf := strings.new_builder(0)
	for ln in lines {
		no_cr := ln.trim_right('\r')
		if no_cr.len > causal_max_shell_input_bytes {
			return out.join('\n'), false
		}
		if pending.len > 0 {
			cur := pending[0]
			cmp := if cur.strip_tabs { no_cr.trim_left('\t') } else { no_cr }
			if cmp == cur.tag {
				if cont_active {
					if flushed := non_empty_heredoc_tokens(cont_buf.str()) {
						out << flushed
					}
					cont_active = false
					cont_buf = strings.new_builder(0)
				}
				out << no_cr + ';'
				pending.delete(0)
				if pending.len == 0 {
					mask_body = false
				}
			} else if !mask_body || cur.quoted {
				cont_active = false
				cont_buf = strings.new_builder(0)
				out << ln
			} else if has_trailing_unescaped_backslash(cmp) {
				part := cmp[..cmp.len - 1]
				if cont_buf.len + part.len > causal_max_shell_input_bytes || !budget.charge(part.len) {
					return out.join('\n'), false
				}
				cont_buf.write_string(part)
				cont_active = true
				out << ''
			} else {
				joined := if cont_active { cont_buf.str() + cmp } else { cmp }
				cont_active = false
				cont_buf = strings.new_builder(0)
				if joined == cur.tag {
					out << no_cr + ';'
					pending.delete(0)
					if pending.len == 0 {
						mask_body = false
					}
				} else {
					out << extract_expandable_heredoc_tokens(joined)
				}
			}
			continue
		}
		out << ln
		if hdr_cont || has_trailing_unescaped_backslash(no_cr) {
			hdr_lines << no_cr
			if has_trailing_unescaped_backslash(no_cr) {
				hdr_cont = true
				continue
			}
			logical_hdr := hdr_lines.join('\n')
			hdr_lines.clear()
			hdr_cont = false
			markers := extract_heredoc_markers(logical_hdr)
			if markers.len > 0 {
				pending = markers.clone()
				mask_body = !line_targets_interpreter_depth(logical_hdr, 0, mut budget)
					&& !markers.all(it.quoted)
			}
			continue
		}
		markers := extract_heredoc_markers(no_cr)
		if markers.len > 0 {
			pending = markers.clone()
			mask_body = !line_targets_interpreter_depth(no_cr, 0, mut budget)
				&& !markers.all(it.quoted)
		}
	}
	if cont_active {
		if flushed := non_empty_heredoc_tokens(cont_buf.str()) {
			out << flushed
		}
	}
	return out.join('\n'), true
}

fn non_empty_heredoc_tokens(s string) ?string {
	toks := extract_expandable_heredoc_tokens(s)
	return if toks.len > 0 { toks } else { none }
}

// split_unquoted_newlines replaces unquoted LF/CRLF line breaks with `;` so
// multi-line assignment-then-sink scripts (`cat <<EOF\n...\nEOF\nx=...`) segment cleanly
// for indirect taint analysis without altering quoted multiline literals.
fn split_unquoted_newlines(cmd string) string {
	if !cmd.contains('\n') {
		return cmd
	}
	mut qs := ShellQuoteState{}
	mut out := []u8{cap: cmd.len}
	mut i := 0
	for i < cmd.len {
		ch := cmd[i]
		if qs.is_unquoted() && ch == `\n` {
			out << `;`
			i++
			continue
		}
		_, next_i := qs.advance(cmd, i)
		for k := i; k < next_i; k++ {
			out << cmd[k]
		}
		i = next_i
	}
	return out.bytestr()
}

fn mask_unquoted_heredoc_default(cmd string) string {
	if !cmd.contains('<<') {
		return cmd
	}
	mut b := new_shell_scan_budget(cmd.len)
	masked, ok := mask_unquoted_heredoc_bodies(cmd, mut b)
	return if ok { masked } else { cmd }
}

fn skip_delimited_zsh_flag_arg(s string, start int, mut budget ShellScanBudget) (int, u8, bool) {
	if start >= s.len {
		return start, 0, true
	}
	delim := s[start]
	close_delim := match delim {
		`(` { u8(`)`) }
		`[` { u8(`]`) }
		`{` { u8(`}`) }
		`<` { u8(`>`) }
		else { delim }
	}
	mut pos := start + 1
	for pos < s.len {
		if !budget.charge(1) {
			return pos, delim, false
		}
		if s[pos] == close_delim {
			return pos + 1, delim, true
		}
		pos++
	}
	return pos, delim, true
}

// find_matching_rbracket returns the index immediately after the matching unquoted `]`
// for `s[open_idx] == '['`, honoring single/double/ANSI-C quotes and backslash escapes.
fn find_matching_rbracket(s string, open_idx int, mut budget ShellScanBudget) (int, bool) {
	mut depth := 1
	mut qs := ShellQuoteState{}
	mut pos := open_idx + 1
	for pos < s.len && depth > 0 {
		if !budget.charge(1) {
			return -1, false
		}
		ch := s[pos]
		step, next_pos := qs.advance(s, pos)
		if step == .unquoted {
			if ch == `[` {
				depth++
			} else if ch == `]` {
				depth--
			}
		}
		pos = next_pos
	}
	return if depth == 0 { pos } else { -1 }, true
}

fn is_zsh_delimited_flag(c u8) bool {
	return c in [u8(`s`), `j`, `I`, `g`, `l`, `r`, `Z`]
}

fn skip_zsh_flag_group(s string, start int, mut budget ShellScanBudget) (int, bool, bool, bool) {
	mut pos := start + 1
	mut has_eval := false
	mut has_indirect := false
	for pos < s.len {
		if !budget.charge(1) {
			return pos, false, false, false
		}
		c := s[pos]
		if c == `)` {
			return pos + 1, has_eval, has_indirect, true
		}
		if c == `e` {
			has_eval = true
			pos++
			continue
		}
		if c == `P` {
			has_indirect = true
			pos++
			continue
		}
		if is_zsh_delimited_flag(c) && pos + 1 < s.len {
			next_pos, delim, ok := skip_delimited_zsh_flag_arg(s, pos + 1, mut budget)
			if !ok {
				return pos, false, false, false
			}
			pos = next_pos
			if c in [u8(`l`), `r`] {
				for _ in 0 .. 2 {
					if pos >= s.len || s[pos] != delim {
						break
					}
					np, _, ok2 := skip_delimited_zsh_flag_arg(s, pos, mut budget)
					if !ok2 {
						return pos, false, false, false
					}
					pos = np
				}
			}
			continue
		}
		pos++
	}
	return pos, has_eval, has_indirect, true
}

// scan_zsh_param_flags_at inspects the prefix right after `${` for Zsh `(e)`
// evaluation flags and `~` globsubst modifiers (incl. flag-prefixed `${(f)~x}`).
fn scan_zsh_param_flags_at(s string, start int, mut budget ShellScanBudget) (bool, bool, bool) {
	mut pos := start
	mut has_eval := false
	if pos < s.len && s[pos] == `(` {
		np, ev, _, ok := skip_zsh_flag_group(s, pos, mut budget)
		if !ok {
			return false, false, false
		}
		has_eval = ev
		pos = np
	}
	for pos < s.len && s[pos] in [u8(`~`), `=`, `^`, `+`, `#`] {
		if !budget.charge(1) {
			return false, false, false
		}
		if s[pos] == `~` {
			return has_eval, true, true
		}
		pos++
	}
	return has_eval, false, true
}

// has_bash_param_transform_eval_at matches Bash `${name@E}` / `${name@P}`
// (incl. `${arr[@]@P}`, `${arr["]"]@P}`, and `${!name@E}`) escape/prompt evaluation.
fn has_bash_param_transform_eval_at(s string, start int, mut budget ShellScanBudget) (bool, bool) {
	mut pos := start
	if pos < s.len && s[pos] == `!` {
		pos++
	}
	if pos >= s.len {
		return false, true
	}
	ch := s[pos]
	if (ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) || ch == `_` {
		pos++
		for pos < s.len {
			c := s[pos]
			if !((c >= `a` && c <= `z`) || (c >= `A` && c <= `Z`) || (c >= `0` && c <= `9`)
				|| c == `_`) {
				break
			}
			pos++
		}
	} else if ch in [u8(`@`), `*`, `?`, `#`, `$`, `-`, `!`] || (ch >= `0` && ch <= `9`) {
		pos++
	} else {
		return false, true
	}
	if pos < s.len && s[pos] == `[` {
		rb, ok := find_matching_rbracket(s, pos, mut budget)
		if !ok {
			return false, false
		}
		if rb < 0 {
			return false, true
		}
		pos = rb
	}
	if pos + 2 < s.len && s[pos] == `@` && (s[pos + 1] == `E` || s[pos + 1] == `P`)
		&& s[pos + 2] == `}` {
		return true, true
	}
	return false, true
}

fn read_shell_keyword_at(s string, i int) string {
	ch := s[i]
	if ch < `a` || ch > `z` {
		return ''
	}
	if i > 0 && s[i - 1] !in [u8(` `), `\t`, `\n`, `\r`, `;`, `&`, `|`, `(`, `{`] {
		return ''
	}
	mut end := i + 1
	for end < s.len && s[end] >= `a` && s[end] <= `z` {
		end++
	}
	if end < s.len && s[end] !in [u8(` `), `\t`, `\n`, `\r`, `;`, `&`, `|`, `(`, `)`, `{`, `}`] {
		return ''
	}
	return s[i..end]
}

fn normalize_unicode_quotes(s string) (string, bool) {
	mut qs := ShellQuoteState{}
	mut changed := false
	mut sb := strings.new_builder(0)
	mut i := 0
	for i < s.len {
		b0 := s[i]
		in_ascii_single := qs.in_single || qs.in_ansi_single
		mut repl := u8(0)
		if i + 2 < s.len && b0 == 0xe2 && s[i + 1] == 0x80 {
			match s[i + 2] {
				0x98, 0xb2 { repl = `'` } // U+2018, U+2032
				0x99 {
					if !in_ascii_single {
						repl = `'` // U+2019 (preserve inside ASCII single quotes)
					}
				}
				0x9c, 0x9d, 0xb3 { repl = `"` } // U+201C, U+201D, U+2033
				else {}
			}
		} else if i + 2 < s.len && b0 == 0xef && s[i + 1] == 0xbc {
			match s[i + 2] {
				0x82 { repl = `"` } // U+FF02
				0x87 { repl = `'` } // U+FF07
				else {}
			}
		}
		if repl != 0 {
			if !changed {
				sb = strings.new_builder(s.len)
				if i > 0 {
					sb.write_string(s[..i])
				}
				changed = true
			}
			sb.write_u8(repl)
			i += 3
			continue
		}
		_, next_i := qs.advance(s, i)
		if changed {
			sb.write_string(s[i..next_i])
		}
		i = next_i
	}
	return if changed { sb.str() } else { s }, changed
}

// scan_shell_dialect_hazards_raw detects continuation-split operators, Dash `&>` / `$'...'`
// divergence, POSIX `((...))` dual-subshell ambiguity, Zsh `${(f)~...}` / `${(e)...}` flags,
// Bash `${name@E}` / `${name@P}` expansions, and PowerShell `--%` / `-EncodedCommand`
// on heredoc-masked input (Unicode smart-quote re-scan runs in check_immutable_shell_deny_budget).
fn scan_shell_dialect_hazards_raw(scan_cmd string) ?CausalDecision {
	mut qs := ShellQuoteState{}
	mut quote_stack := []ShellQuoteState{}
	mut prev_op := u8(0)
	// Paren stack tags: 0=subshell, 1=outer $(( (saved qs), 2=inner $((, 3=arith (), 4=$( (saved qs).
	mut paren_stack := []u8{}
	// Case stacks track `case` (0) -> `in` (1, pattern) -> `)` (2, body) -> `;;`/`;&` (1) -> `esac`.
	mut case_depths := []int{}
	mut case_states := []u8{}
	mut at_cmd_pos := true
	mut param_budget := new_shell_scan_budget(scan_cmd.len)
	mut i := 0
	for i < scan_cmd.len {
		ch := scan_cmd[i]
		was_unquoted := qs.is_unquoted()
		if was_unquoted && ch == `\\` {
			cont_end := skip_line_continuations(scan_cmd, i)
			if cont_end > i {
				if prev_op != 0 && cont_end < scan_cmd.len
					&& is_split_operator_pair(prev_op, scan_cmd[cont_end]) {
					return CausalDecision{
						kind:    .deny
						rule_id: 'deny_continuation_split_operator'
						reason:  'immutable_deny_continuation_split_operator'
					}
				}
				i = cont_end
				continue
			}
		}
		if was_unquoted && ch == `$` && i + 1 < scan_cmd.len && scan_cmd[i + 1] == `'`
			&& !preceded_by_odd_unescaped_dollars(scan_cmd, i) {
			return CausalDecision{
				kind:    .deny
				rule_id: 'deny_shell_dialect_ambiguity'
				reason:  'immutable_deny_posix_ansi_c_quote'
			}
		}
		if (was_unquoted || qs.in_double) && !qs.escaped && ch == `$` && i + 1 < scan_cmd.len {
			if scan_cmd[i + 1] == `(` {
				quote_stack << qs
				qs = ShellQuoteState{}
				prev_op = 0
				at_cmd_pos = true
				if i + 2 < scan_cmd.len && scan_cmd[i + 2] == `(` {
					paren_stack << u8(1)
					paren_stack << u8(2)
					i += 3
					continue
				}
				paren_stack << u8(4)
				i += 2
				continue
			}
			if scan_cmd[i + 1] == `{` {
				has_eval, has_globsubst, ok_z := scan_zsh_param_flags_at(scan_cmd, i + 2, mut param_budget)
				if !ok_z {
					return CausalDecision{
						kind:    .deny
						rule_id: 'deny_shell_budget_exceeded'
						reason:  'immutable_deny_work_budget_exceeded'
					}
				}
				if has_eval {
					return CausalDecision{
						kind:    .deny
						rule_id: 'deny_shell_dialect_ambiguity'
						reason:  'immutable_deny_zsh_eval_flag'
					}
				}
				if has_globsubst {
					return CausalDecision{
						kind:    .deny
						rule_id: 'deny_shell_dialect_ambiguity'
						reason:  'immutable_deny_zsh_globsubst'
					}
				}
				has_tr, ok_b := has_bash_param_transform_eval_at(scan_cmd, i + 2, mut param_budget)
				if !ok_b {
					return CausalDecision{
						kind:    .deny
						rule_id: 'deny_shell_budget_exceeded'
						reason:  'immutable_deny_work_budget_exceeded'
					}
				}
				if has_tr {
					return CausalDecision{
						kind:    .deny
						rule_id: 'deny_shell_dialect_ambiguity'
						reason:  'immutable_deny_bash_prompt_eval'
					}
				}
			}
		}
		if was_unquoted && ch == `-` && is_ps_stop_parse_at(scan_cmd, i) {
			return CausalDecision{
				kind:    .deny
				rule_id: 'deny_shell_dialect_ambiguity'
				reason:  'immutable_deny_powershell_stop_parse'
			}
		}
		if was_unquoted && ch >= `a` && ch <= `z` {
			in_case_pat_kw := case_states.len > 0 && case_depths.last() == paren_stack.len
				&& case_states.last() == 1
			kw := read_shell_keyword_at(scan_cmd, i)
			if kw == 'case' && at_cmd_pos && !in_case_pat_kw {
				case_depths << paren_stack.len
				case_states << u8(0)
				at_cmd_pos = false
			} else if kw == 'in' && case_states.len > 0 && case_depths.last() == paren_stack.len
				&& case_states.last() == 0 {
				case_states[case_states.len - 1] = u8(1)
				at_cmd_pos = false
			} else if kw == 'esac' && at_cmd_pos && case_states.len > 0
				&& case_depths.last() == paren_stack.len {
				case_depths.pop()
				case_states.pop()
				at_cmd_pos = false
			} else if kw in ['then', 'do', 'else', 'elif'] && at_cmd_pos {
				at_cmd_pos = true
			} else if kw.len > 0 {
				at_cmd_pos = false
			}
		}
		step, next_i := qs.advance(scan_cmd, i)
		if step == .unquoted {
			in_case_pat := case_states.len > 0 && case_depths.last() == paren_stack.len
				&& case_states.last() == 1
			in_case_body := case_states.len > 0 && case_depths.last() == paren_stack.len
				&& case_states.last() == 2
			if ch == `(` {
				if i + 1 < scan_cmd.len && scan_cmd[i + 1] == `(`
					&& (paren_stack.len == 0 || paren_stack.last() in [u8(0), 4]) {
					return CausalDecision{
						kind:    .deny
						rule_id: 'deny_shell_dialect_ambiguity'
						reason:  'immutable_deny_posix_dual_subshell'
					}
				}
				if !in_case_pat {
					paren_stack << if paren_stack.len > 0 && paren_stack.last() in [
						u8(2),
						3,
					] {
						u8(3)
					} else {
						u8(0)
					}
					at_cmd_pos = true
				}
			} else if ch == `)` {
				if in_case_pat {
					case_states[case_states.len - 1] = u8(2)
					at_cmd_pos = true
				} else if paren_stack.len > 0 {
					tag := paren_stack.pop()
					if tag in [u8(1), 4] && quote_stack.len > 0 {
						qs = quote_stack.pop()
					}
					at_cmd_pos = false
				}
			} else if ch == `;` {
				if paren_stack.len > 0 && paren_stack.last() == 2 {
					return CausalDecision{
						kind:    .deny
						rule_id: 'deny_shell_dialect_ambiguity'
						reason:  'immutable_deny_posix_dual_subshell'
					}
				}
				if in_case_body && i + 1 < scan_cmd.len && scan_cmd[i + 1] in [
					u8(`;`),
					`&`,
				] {
					case_states[case_states.len - 1] = u8(1)
					at_cmd_pos = false
				} else {
					at_cmd_pos = true
				}
			} else if ch in [u8(`\n`), `\r`, `|`, `&`, `{`] {
				at_cmd_pos = true
			} else if ch != ` ` && ch != `\t` {
				at_cmd_pos = false
			}
			if ch == `&` && i + 1 < scan_cmd.len && scan_cmd[i + 1] == `>` {
				return CausalDecision{
					kind:    .deny
					rule_id: 'deny_shell_dialect_ambiguity'
					reason:  'immutable_deny_dash_amp_redir'
				}
			}
			prev_op = if is_shell_op_char(ch) { ch } else { u8(0) }
		} else {
			prev_op = 0
		}
		i = next_i
	}
	low_scan := scan_cmd.to_lower()
	if scan_cmd.contains('--%') || low_scan.contains('powershell') || low_scan.contains('pwsh') {
		if hit := scan_powershell_segment_hazards(scan_cmd) {
			return hit
		}
	}
	return none
}

fn is_zsh_globsubst_opt(raw string, negated bool) bool {
	want := if negated { 'noglobsubst' } else { 'globsubst' }
	return raw.trim_space().to_lower().replace('_', '') == want
}

fn short_cluster_sets_globsubst(argv []string, idx int, negated bool) (bool, int) {
	tok := argv[idx]
	if tok.len < 2 || tok.starts_with('--') {
		return false, idx
	}
	flag_ch := if negated { `+` } else { `-` }
	if tok[0] != flag_ch {
		return false, idx
	}
	for ci := 1; ci < tok.len; ci++ {
		if tok[ci] == `o` {
			if ci + 1 < tok.len {
				return is_zsh_globsubst_opt(tok[ci + 1..], negated), idx
			}
			if idx + 1 < argv.len {
				return is_zsh_globsubst_opt(argv[idx + 1], negated), idx + 1
			}
			return false, idx
		}
		c := tok[ci]
		if !((c >= `a` && c <= `z`) || (c >= `A` && c <= `Z`)) {
			return false, idx
		}
	}
	return false, idx
}

fn seg_enables_zsh_globsubst(raw_argv []string) bool {
	argv := strip_shell_wrappers(raw_argv)
	if argv.len == 0 {
		return false
	}
	base := cmd_basename(argv[0])
	if base == 'setopt' {
		for i := 1; i < argv.len; i++ {
			tok := argv[i]
			if tok == '+o' && i + 1 < argv.len {
				if is_zsh_globsubst_opt(argv[i + 1], true) {
					return true
				}
				i++
			} else if tok.starts_with('+o') && tok.len > 2 {
				if is_zsh_globsubst_opt(tok[2..], true) {
					return true
				}
			} else if is_zsh_globsubst_opt(tok, false) {
				return true
			}
		}
		return false
	}
	if base == 'unsetopt' {
		return argv[1..].any(is_zsh_globsubst_opt(it, true))
	}
	if base == 'set' || is_shell_interpreter(base) {
		for i := 1; i < argv.len; i++ {
			if argv[i] == '--' {
				break
			}
			hit_minus, next_m := short_cluster_sets_globsubst(argv, i, false)
			if hit_minus {
				return true
			}
			if next_m != i {
				i = next_m
				continue
			}
			hit_plus, next_p := short_cluster_sets_globsubst(argv, i, true)
			if hit_plus {
				return true
			}
			if next_p != i {
				i = next_p
			}
		}
	}
	return false
}

fn has_cmd_or_proc_subst(s string) bool {
	return s.contains('\$(') || s.contains('`') || s.contains('<(') || s.contains('>(')
}

fn val_has_dynamic_eval_or_subscript(val string) bool {
	if has_cmd_or_proc_subst(val) {
		return true
	}
	lb := val.index_u8(`[`)
	if lb >= 0 {
		if rb := val.index_after(']', lb) {
			return rb > lb
		}
	}
	return false
}

fn expr_has_subscript_or_cmd_eval(expr string) bool {
	return has_cmd_or_proc_subst(expr)
		|| (expr.contains('[') && (expr.contains('$') || expr.contains('`')))
}

fn expr_uses_tainted_var(expr string, tainted map[string]bool) bool {
	if tainted.len == 0 {
		return false
	}
	mut i := 0
	for i < expr.len {
		ch := expr[i]
		if !((ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) || ch == `_`) {
			i++
			continue
		}
		start := i
		i++
		for i < expr.len {
			c := expr[i]
			if !((c >= `a` && c <= `z`) || (c >= `A` && c <= `Z`) || (c >= `0` && c <= `9`)
				|| c == `_`) {
				break
			}
			i++
		}
		if expr[start..i] in tainted {
			return true
		}
	}
	return false
}

fn is_shell_ident_name(name string) bool {
	if name.len == 0 {
		return false
	}
	for i, b in name.bytes() {
		ok_first := (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || b == `_`
		if (i == 0 && !ok_first) || (!ok_first && !(b >= `0` && b <= `9`)) {
			return false
		}
	}
	return true
}

fn scan_balanced_arith(cmd string, start int, open_ch u8, close_ch u8, init_depth int) (string, int) {
	mut depth := init_depth
	mut qs := ShellQuoteState{}
	mut j := start
	for j < cmd.len && depth > 0 {
		c := cmd[j]
		step, next_j := qs.advance(cmd, j)
		if step == .unquoted {
			if c == open_ch {
				depth++
			} else if c == close_ch {
				depth--
				if depth == 0 {
					break
				}
			}
		}
		j = next_j
	}
	trim := if init_depth == 2 && j > start && cmd[j - 1] == close_ch { j - 1 } else { j }
	slice := if trim > start { cmd[start..trim] } else { '' }
	return slice, if j < cmd.len { j + 1 } else { cmd.len }
}

fn extract_param_slice_exprs(body string) []string {
	mut out := []string{}
	colon := body.index_u8(`:`)
	if colon <= 0 || colon + 1 >= body.len {
		return out
	}
	after := body[colon + 1..]
	if after[0] in [`=`, `?`, `+`] || (after[0] == `-` && after.len > 1 && after[1] != ` `) {
		return out
	}
	parts := after.split(':')
	for p in parts {
		if p.trim_space().len > 0 {
			out << p
		}
	}
	return out
}

// Zsh treats these special hashes/strings/hook arrays as dynamic-eval or readonly
// shell control state; benign scripts should use distinct names (e.g. my_options).
fn is_zsh_dynamic_eval_param(name string) bool {
	return name in ['READNULLCMD', 'NULLCMD', 'functions', 'aliases', 'galiases', 'saliases',
		'dis_functions', 'dis_aliases', 'dis_galiases', 'dis_saliases', 'options', 'commands',
		'precmd_functions', 'preexec_functions', 'chpwd_functions', 'periodic_functions',
		'zshexit_functions', 'zshaddhistory_functions']
}

fn skip_zsh_param_prefix(body string, mut budget ShellScanBudget) (int, bool, bool) {
	mut pos := 0
	mut has_indirect := false
	for pos < body.len {
		if !budget.charge(1) {
			return pos, false, false
		}
		c := body[pos]
		if c == `!` {
			has_indirect = true
			pos++
		} else if c in [u8(`+`), `#`, `=`, `^`, `~`] {
			pos++
		} else if c == `(` {
			np, _, ind, ok := skip_zsh_flag_group(body, pos, mut budget)
			if !ok {
				return pos, false, false
			}
			if ind {
				has_indirect = true
			}
			pos = np
		} else {
			break
		}
	}
	return pos, has_indirect, true
}

fn is_zsh_dynamic_eval_param_expansion(body string, mut budget ShellScanBudget) (bool, bool) {
	pos0, _, ok := skip_zsh_param_prefix(body, mut budget)
	if !ok {
		return false, false
	}
	mut pos := pos0
	for pos < body.len {
		if !budget.charge(1) {
			return false, false
		}
		c := body[pos]
		if !((c >= `a` && c <= `z`) || (c >= `A` && c <= `Z`) || (c >= `0` && c <= `9`)
			|| c == `_`) {
			break
		}
		pos++
	}
	if pos <= pos0 || pos >= body.len {
		return false, true
	}
	return is_zsh_dynamic_eval_param(body[pos0..pos]) && body[pos] in [u8(`[`), `=`, `:`], true
}

fn extract_indirect_param_target(body string, mut budget ShellScanBudget) (string, bool) {
	start, has_indirect, ok := skip_zsh_param_prefix(body, mut budget)
	if !ok {
		return '', false
	}
	if !has_indirect || start >= body.len {
		return '', true
	}
	rest := body[start..]
	c0 := rest[0]
	if !((c0 >= `a` && c0 <= `z`) || (c0 >= `A` && c0 <= `Z`) || c0 == `_`) {
		return '', true
	}
	mut end := 1
	for end < rest.len {
		c := rest[end]
		if !((c >= `a` && c <= `z`) || (c >= `A` && c <= `Z`) || (c >= `0` && c <= `9`)
			|| c == `_`) {
			break
		}
		end++
	}
	if end < rest.len {
		if (rest[end] == `*` || rest[end] == `@`) && end + 1 == rest.len {
			return '', true
		}
		if rest[end] == `[` {
			rb, ok_rb := find_matching_rbracket(rest, end, mut budget)
			if !ok_rb {
				return '', false
			}
			if rb > end + 1 {
				inner := rest[end + 1..rb - 1]
				if inner == '@' || inner == '*' {
					return '', true
				}
				return rest[..rb], true
			}
		}
	}
	return rest[..end], true
}

fn extract_arith_expressions_depth(cmd string, depth int) ([]string, string) {
	if depth > causal_max_shell_depth * 2 {
		return []string{}, 'depth'
	}
	mut exprs := []string{}
	mut qs := ShellQuoteState{}
	mut budget := new_shell_scan_budget(cmd.len)
	mut i := 0
	for i < cmd.len {
		ch := cmd[i]
		if ch == `$` && i + 2 < cmd.len && cmd[i + 1] == `(` && cmd[i + 2] == `(`
			&& (qs.is_unquoted() || qs.in_double) {
			ex, next_i := scan_balanced_arith(cmd, i + 3, `(`, `)`, 2)
			if ex.len > 0 {
				exprs << ex
			}
			i = next_i
			continue
		}
		if ch == `$` && i + 1 < cmd.len && cmd[i + 1] == `[` && (qs.is_unquoted() || qs.in_double) {
			ex, next_i := scan_balanced_arith(cmd, i + 2, `[`, `]`, 1)
			if ex.len > 0 {
				exprs << ex
			}
			i = next_i
			continue
		}
		if ch == `$` && i + 1 < cmd.len && cmd[i + 1] == `{` && (qs.is_unquoted() || qs.in_double) {
			body, next_i := scan_balanced_arith(cmd, i + 2, `{`, `}`, 1)
			if body.len > 0 {
				is_zsh_sp, ok_sp := is_zsh_dynamic_eval_param_expansion(body, mut budget)
				if !ok_sp {
					return exprs, 'budget'
				}
				if is_zsh_sp {
					return exprs, 'zsh_special'
				}
				indirect_target, ok_ind := extract_indirect_param_target(body, mut budget)
				if !ok_ind {
					return exprs, 'budget'
				}
				if indirect_target.len > 0 {
					exprs << indirect_target
				}
				slices := extract_param_slice_exprs(body)
				if slices.len > 0 {
					exprs << slices
				}
				sub_exprs, sub_err := extract_arith_expressions_depth(body, depth + 1)
				if sub_err.len > 0 {
					return exprs, sub_err
				}
				exprs << sub_exprs
			}
			i = next_i
			continue
		}
		if qs.is_unquoted() && ch == `(` && i + 1 < cmd.len && cmd[i + 1] == `(`
			&& (i == 0 || cmd[i - 1] != `$`) {
			ex, next_i := scan_balanced_arith(cmd, i + 2, `(`, `)`, 2)
			if ex.len > 0 {
				exprs << ex
			}
			i = next_i
			continue
		}
		_, i = qs.advance(cmd, i)
	}
	return exprs, ''
}

fn has_dynamic_subscript_assign_raw(cmd string, tainted map[string]bool) bool {
	mut qs := ShellQuoteState{}
	mut budget := new_shell_scan_budget(cmd.len)
	mut i := 0
	for i < cmd.len {
		ch := cmd[i]
		step, next_i := qs.advance(cmd, i)
		if step == .unquoted && ch == `[` && i > 0 {
			rb, ok_rb := find_matching_rbracket(cmd, i, mut budget)
			if !ok_rb {
				return true
			}
			if rb > i && rb < cmd.len
				&& (cmd[rb] == `=` || (rb + 1 < cmd.len && cmd[rb] == `+` && cmd[rb + 1] == `=`)) {
				mut bstart := i
				for bstart > 0 {
					bc := cmd[bstart - 1]
					if !((bc >= `a` && bc <= `z`) || (bc >= `A` && bc <= `Z`)
						|| (bc >= `0` && bc <= `9`) || bc == `_`) {
						break
					}
					bstart--
				}
				if bstart < i && is_zsh_dynamic_eval_param(cmd[bstart..i]) {
					return true
				}
				inner := cmd[i + 1..rb - 1]
				if expr_has_subscript_or_cmd_eval(inner) || inner.contains('\$')
					|| inner.contains('`') || expr_uses_tainted_var(inner, tainted) {
					return true
				}
			}
		}
		i = next_i
	}
	return false
}

fn mark_var_tainted(name string, mut tainted map[string]bool, namerefs map[string]string) {
	tainted[name] = true
	mut changed := true
	for changed {
		changed = false
		for ref, target in namerefs {
			if target in tainted && ref !in tainted {
				tainted[ref] = true
				changed = true
			}
		}
	}
}

fn check_indirect_shell_taint(cleaned string, segs []ShellSegment) bool {
	// Taint is strictly monotonic (never deleted on conditional/subshell/later writes)
	// so `false && x=ok`, `(x=ok)`, and `true || printf -v x ok` fail closed.
	mut tainted := map[string]bool{}
	mut namerefs := map[string]string{}
	for seg in segs {
		mut ai := 0
		mut is_nameref := false
		mut is_int_decl := false
		for ai < seg.argv.len {
			tok := seg.argv[ai]
			if tok == '!' {
				ai++
				continue
			}
			wbase := cmd_basename(tok)
			if wbase in ['export', 'local', 'declare', 'typeset', 'readonly', 'builtin', 'command',
				'env', 'sudo'] {
				ai++
				for ai < seg.argv.len && seg.argv[ai].starts_with('-') {
					fl := seg.argv[ai]
					if fl == '--' {
						ai++
						break
					}
					if has_combined_short_flag(fl, `n`) {
						is_nameref = true
					}
					if has_combined_short_flag(fl, `i`) {
						is_int_decl = true
					}
					if (wbase == 'env' && fl in ['-u', '-C', '-S', '-P'])
						|| (wbase == 'sudo' && fl in ['-u', '-g', '-C', '-D', '-h', '-p', '-r',
							'-t', '-U', '-T', '-R']) {
						ai += 2
						continue
					}
					ai++
				}
				continue
			}
			eq := tok.index_u8(`=`)
			if eq <= 0 {
				break
			}
			mut lhs := tok[..eq]
			is_append := lhs.ends_with('+')
			if is_append {
				lhs = lhs[..lhs.len - 1]
			}
			rhs := tok[eq + 1..]
			lb := lhs.index_u8(`[`)
			if lb > 0 && lhs.ends_with(']') {
				if is_zsh_dynamic_eval_param(lhs[..lb]) {
					return true
				}
				idx_expr := lhs[lb + 1..lhs.len - 1]
				if expr_has_subscript_or_cmd_eval(idx_expr) || expr_uses_tainted_var(idx_expr, tainted) {
					return true
				}
			} else if is_shell_ident_name(lhs) {
				if is_zsh_dynamic_eval_param(lhs) {
					return true
				}
				if lhs == 'PS4' && (rhs.contains('\$') || rhs.contains('`')
					|| expr_uses_tainted_var(rhs, tainted)) {
					return true
				}
				if is_int_decl && (expr_has_subscript_or_cmd_eval(rhs)
					|| expr_uses_tainted_var(rhs, tainted)) {
					return true
				}
				if is_nameref {
					if rhs.contains('[') || rhs.contains('\$') || rhs.contains('`') {
						return true
					}
					if is_shell_ident_name(rhs) {
						namerefs[lhs] = rhs
						if rhs in tainted {
							mark_var_tainted(lhs, mut tainted, namerefs)
						}
					}
				}
				if val_has_dynamic_eval_or_subscript(rhs)
					|| (is_append && (rhs.contains('[') || rhs.contains(']')))
					|| (rhs.contains('\$') && expr_uses_tainted_var(rhs, tainted)) {
					mark_var_tainted(lhs, mut tainted, namerefs)
				}
			}
			ai++
		}
		if ai >= seg.argv.len {
			continue
		}
		argv := strip_shell_wrappers(seg.argv[ai..])
		if argv.len == 0 {
			continue
		}
		base := cmd_basename(argv[0])
		if base == 'let' {
			for arg in argv[1..] {
				if arg != '--' && (expr_has_subscript_or_cmd_eval(arg)
					|| expr_uses_tainted_var(arg, tainted)) {
					return true
				}
			}
		} else if base in ['[[', '[', 'test'] {
			for ti := 1; ti < argv.len; ti++ {
				if argv[ti] in ['-eq', '-ne', '-lt', '-le', '-gt', '-ge'] {
					if ti > 1 && (expr_has_subscript_or_cmd_eval(argv[ti - 1])
						|| expr_uses_tainted_var(argv[ti - 1], tainted)) {
						return true
					}
					if ti + 1 < argv.len && (expr_has_subscript_or_cmd_eval(argv[ti + 1])
						|| expr_uses_tainted_var(argv[ti + 1], tainted)) {
						return true
					}
				} else if argv[ti] == '-t' && ti + 1 < argv.len {
					next := argv[ti + 1]
					if next.contains('[') || expr_has_subscript_or_cmd_eval(next)
						|| expr_uses_tainted_var(next, tainted) {
						return true
					}
				} else if argv[ti] in ['-v', '-R'] && ti + 1 < argv.len {
					next := argv[ti + 1]
					if expr_has_subscript_or_cmd_eval(next)
						|| ((next.contains('[') || next.contains('\$'))
							&& expr_uses_tainted_var(next, tainted)) {
						return true
					}
				}
			}
		} else if base == 'printf' {
			for pi := 1; pi < argv.len; pi++ {
				ptok := argv[pi]
				if ptok == '--' {
					break
				}
				mut target := ''
				if ptok == '-v' && pi + 1 < argv.len {
					target = argv[pi + 1]
					pi++
				} else if ptok.starts_with('-v') && ptok.len > 2 {
					target = ptok[2..]
				} else {
					continue
				}
				if target.contains('[') || target.contains('\$') || target.contains('`')
					|| target == 'PS4' || is_zsh_dynamic_eval_param(target.all_before('[')) {
					return true
				}
				rest := if pi + 1 < argv.len { argv[pi + 1..].join(' ') } else { '' }
				if is_shell_ident_name(target) && (val_has_dynamic_eval_or_subscript(rest)
					|| (rest.contains('\$') && expr_uses_tainted_var(rest, tainted))) {
					mark_var_tainted(target, mut tainted, namerefs)
				}
			}
		}
	}
	if has_dynamic_subscript_assign_raw(cleaned, tainted) {
		return true
	}
	arith_exprs, arith_err := extract_arith_expressions_depth(cleaned, 0)
	if arith_err.len > 0 {
		return true
	}
	return arith_exprs.any(expr_has_subscript_or_cmd_eval(it)
		|| expr_uses_tainted_var(it, tainted))
}
