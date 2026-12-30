// Shared shell quote-state machine (incl. ANSI-C $'...'), work budget,
// dialect-ambiguity hazards (Dash &>, continuation-split operators, Zsh globsubst),
// and delayed indirect arithmetic/variable-sink taint checks.
module parser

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

// advance steps one quote-aware transition across POSIX single quotes,
// ANSI-C $'...' (honoring \' and \\), double quotes, and backslash escapes.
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
	if ch == `$` && i + 1 < cmd.len && cmd[i + 1] == `'` {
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

// mask_unquoted_heredoc_bodies replaces non-interpreter unquoted heredoc body lines with
// only their expandable tokens (preserving line breaks), using the caller's work budget.
fn mask_unquoted_heredoc_bodies(cmd string, mut budget ShellScanBudget) (string, bool) {
	if !cmd.contains('<<') {
		return cmd, true
	}
	lines := cmd.split('\n')
	mut out := []string{cap: lines.len}
	mut pending := []HeredocMarker{}
	mut mask_body := false
	for ln in lines {
		no_cr := ln.trim_right('\r')
		if pending.len > 0 {
			cur := pending[0]
			cmp := if cur.strip_tabs { no_cr.trim_left('\t') } else { no_cr }
			if cmp == cur.tag {
				out << ln
				pending.delete(0)
				if pending.len == 0 {
					mask_body = false
				}
			} else if !mask_body || cur.quoted {
				out << ln
			} else {
				out << extract_expandable_heredoc_tokens(no_cr)
			}
			continue
		}
		out << ln
		markers := extract_heredoc_markers(no_cr)
		if markers.len > 0 {
			pending = markers.clone()
			if !budget.charge(no_cr.len) {
				return out.join('\n'), false
			}
			mask_body = !line_targets_interpreter_depth(no_cr, 0, mut budget)
				&& !markers.all(it.quoted)
		}
	}
	return out.join('\n'), true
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

// scan_shell_dialect_hazards_raw detects continuation-split operators, unquoted Dash `&>`
// redirects, and Zsh `${~...}` globsubst expansions on already-heredoc-masked input.
fn scan_shell_dialect_hazards_raw(scan_cmd string) ?CausalDecision {
	mut qs := ShellQuoteState{}
	mut prev_op := u8(0)
	mut i := 0
	for i < scan_cmd.len {
		ch := scan_cmd[i]
		if qs.is_unquoted() && ch == `\\` {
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
		step, next_i := qs.advance(scan_cmd, i)
		if step == .in_double || step == .unquoted {
			if ch == `$` && i + 2 < scan_cmd.len && scan_cmd[i + 1] == `{` && scan_cmd[i + 2] == `~` {
				return CausalDecision{
					kind:    .deny
					rule_id: 'deny_shell_dialect_ambiguity'
					reason:  'immutable_deny_zsh_globsubst'
				}
			}
		}
		if step == .unquoted {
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

fn extract_arith_expressions_depth(cmd string, depth int) ([]string, bool) {
	if depth > causal_max_shell_depth * 2 {
		return []string{}, false
	}
	mut exprs := []string{}
	mut qs := ShellQuoteState{}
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
				slices := extract_param_slice_exprs(body)
				if slices.len > 0 {
					exprs << slices
				} else {
					colon := body.index_u8(`:`)
					sub_idx := if colon >= 0 && colon + 1 < body.len { colon + 1 } else { 0 }
					sub_exprs, sub_ok := extract_arith_expressions_depth(body[sub_idx..], depth + 1)
					if !sub_ok {
						return exprs, false
					}
					exprs << sub_exprs
				}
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
	return exprs, true
}

fn has_dynamic_subscript_assign_raw(cmd string, tainted map[string]bool) bool {
	mut qs := ShellQuoteState{}
	mut i := 0
	for i < cmd.len {
		ch := cmd[i]
		step, next_i := qs.advance(cmd, i)
		if step == .unquoted && ch == `[` && i > 0 {
			mut depth := 1
			mut j := i + 1
			for j < cmd.len && depth > 0 {
				depth += if cmd[j] == `[` {
					1
				} else if cmd[j] == `]` {
					-1
				} else {
					0
				}
				j++
			}
			if depth == 0 && j < cmd.len
				&& (cmd[j] == `=` || (j + 1 < cmd.len && cmd[j] == `+` && cmd[j + 1] == `=`)) {
				inner := cmd[i + 1..j - 1]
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
				idx_expr := lhs[lb + 1..lhs.len - 1]
				if expr_has_subscript_or_cmd_eval(idx_expr) || expr_uses_tainted_var(idx_expr, tainted) {
					return true
				}
			} else if is_shell_ident_name(lhs) {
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
		} else if base == '[[' {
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
					|| target == 'PS4' {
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
	arith_exprs, arith_ok := extract_arith_expressions_depth(cleaned, 0)
	if !arith_ok {
		return true
	}
	return arith_exprs.any(expr_has_subscript_or_cmd_eval(it)
		|| expr_uses_tainted_var(it, tainted))
}
