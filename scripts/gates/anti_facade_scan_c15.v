// anti_facade_scan_c15.v — Checks 15a-15d for anti_facade_scan.v:
//   Check 15a: Calls passing numeric literal array args (len >= 2) whose return
//              value is discarded, only formatted into notes/logs, or never
//              returned / stored / passed to a non-formatting callee.
//   Check 15b: Throwaway `mut x := [pkg.]new_*(...)` locals receiving mutating
//              method calls that are never returned, assigned to a field/index,
//              or passed to a non-formatting callee (dropped after notes/logs).
//   Check 15c: `os.getenv('ES_*_CHECK'|'*_SELFTEST'|'*_PROBE')` blocks inside
//              src/{model,kv,scheduler,diffusion,server}/ declaring literal
//              numeric array vectors feeding only notes/eprintln.
//   Check 15d: Structurally unreachable `if ... && <x>.dry_run` nested inside
//              `if !<x>.dry_run` (or vice versa).
module main

fn is_formatting_callee(callee string) bool {
	base_dot := callee.last_index('.') or { -1 }
	short := if base_dot >= 0 { callee[base_dot + 1..callee.len] } else { callee }
	return short in ['eprintln', 'println', 'print', 'eprint', 'panic']
}

fn is_note_sink_lhs(lhs string) bool {
	t := trim_ws(lhs)
	return t == 'notes' || ends_with_str(t, '.notes') || t == 'logs' || ends_with_str(t, '.logs')
		|| t == 'warnings' || ends_with_str(t, '.warnings') || t == 'msgs' || ends_with_str(t, '.msgs')
}

fn is_simple_ident(raw string) bool {
	t := trim_ws(raw)
	if t.len == 0 || !is_ident_start(t[0]) {
		return false
	}
	for i := 1; i < t.len; i++ {
		if !is_ident_char(t[i]) {
			return false
		}
	}
	return true
}

fn is_numeric_array_elem(raw string) (bool, bool) {
	t := trim_ws(raw)
	if t.len == 0 {
		return false, false
	}
	if is_numeric_literal_str(t) {
		return true, true
	}
	for cast_name in ['int(', 'i32(', 'i64(', 'u8(', 'u16(', 'u32(', 'u64(', 'f32(', 'f64(', 'usize('] {
		if starts_with_str(t, cast_name) && ends_with_str(t, ')') {
			inner := trim_ws(t[cast_name.len..t.len - 1])
			if is_numeric_literal_str(inner) {
				return true, true
			}
			if is_simple_ident(inner) {
				return true, false
			}
			return false, false
		}
	}
	return false, false
}

fn extract_numeric_literal_array(raw string, min_len int) (string, bool) {
	t := trim_ws(raw)
	if t.len < 2 || t[0] != 91 || t[t.len - 1] != 93 {
		return '', false
	}
	inner := trim_ws(t[1..t.len - 1])
	if inner.len == 0 {
		return '', false
	}
	elems := split_top_args(inner)
	if elems.len < min_len {
		return '', false
	}
	mut lit_cnt := 0
	for e in elems {
		ok, has_lit := is_numeric_array_elem(e)
		if !ok {
			return '', false
		}
		if has_lit {
			lit_cnt++
		}
	}
	if lit_cnt == 0 {
		return '', false
	}
	return t, true
}

fn has_numeric_array_literal_in_line(ms string, min_len int) bool {
	mut i := 0
	for i < ms.len {
		if ms[i] == 91 {
			mut d := 1
			mut j := i + 1
			for j < ms.len && d > 0 {
				if ms[j] == 91 {
					d++
				} else if ms[j] == 93 {
					d--
				}
				j++
			}
			if d == 0 {
				_, ok := extract_numeric_literal_array(ms[i..j], min_len)
				if ok {
					return true
				}
				i = j
				continue
			}
		}
		i++
	}
	return false
}

fn extract_var_assign_lhs(seg string) (string, int, bool) {
	ms := mask_strings(seg)
	ce := index_from(ms, 0, ':=')
	if ce <= 0 {
		return '', -1, false
	}
	mut lhs := trim_ws(ms[0..ce])
	if starts_with_str(lhs, 'mut ') {
		lhs = trim_ws(lhs[4..lhs.len])
	}
	if !is_simple_ident(lhs) {
		return '', -1, false
	}
	return lhs, ce + 2, true
}

fn is_formatting_call_line(ms string, var_name string) bool {
	t := trim_ws(ms)
	if starts_with_str(t, '_ =') {
		return true
	}
	if has_substr(ms, '<<') {
		pos := index_from(ms, 0, '<<')
		lhs := trim_ws(ms[0..pos])
		if is_note_sink_lhs(lhs) {
			return true
		}
	}
	for pfx in ['eprintln(', 'println(', 'print(', 'eprint(', 'panic('] {
		if starts_with_str(t, pfx) && has_ident_tok(ms, var_name) {
			return true
		}
	}
	return false
}

fn has_non_fmt_call_with_var(ms string, var_name string) bool {
	mut i := 0
	for i < ms.len {
		if ms[i] == 125 {
			j := skip_spaces(ms, i + 1)
			if j < ms.len && ms[j] == 40 {
				args := extract_call_args(ms[j + 1..ms.len])
				if has_ident_tok(args, var_name) {
					return true
				}
			}
			i++
			continue
		}
		if is_ident_start(ms[i]) && (i == 0 || !is_ident_char(ms[i - 1])) {
			cs := i
			for i < ms.len && (is_ident_char(ms[i]) || ms[i] == 46) {
				i++
			}
			callee := ms[cs..i]
			j := skip_spaces(ms, i)
			if j < ms.len && ms[j] == 40 {
				args := extract_call_args(ms[j + 1..ms.len])
				if has_ident_tok(args, var_name) {
					if !is_formatting_callee(callee) {
						return true
					}
				}
			}
		} else {
			i++
		}
	}
	return false
}

fn has_inline_return_with_var(raw string, var_name string) bool {
	// Handles single-line `if cond { return sb.str() }`, `match ... { a { return x } }`,
	// and semicolon-separated statements containing `return ... var ...`.
	mi := mask_strings_keep_interp(raw)
	mut pos := 0
	for {
		idx := index_from(mi, pos, 'return')
		if idx < 0 {
			break
		}
		left_ok := idx == 0 || !is_ident_char(mi[idx - 1])
		right_pos := idx + 6
		right_ok := right_pos >= mi.len || is_space(mi[right_pos])
		if left_ok && right_ok {
			mut end := right_pos
			for end < mi.len && mi[end] != 59 && mi[end] != 125 {
				end++
			}
			if has_ident_tok(mi[right_pos..end], var_name) {
				return true
			}
		}
		pos = right_pos
	}
	return false
}

fn is_val_expr_header(t string) bool {
	if starts_with_str(t, 'match ') || starts_with_str(t, 'return if ') || starts_with_str(t, 'return match ') {
		return true
	}
	return has_substr(t, ':= if ') || has_substr(t, '= if ') || has_substr(t, ':= match ')
		|| has_substr(t, '= match ')
}

fn is_var_method_with_mut_arg(mi string, var_name string) bool {
	pfx := var_name + '.'
	mut pos := 0
	for {
		idx := index_from(mi, pos, pfx)
		if idx < 0 {
			break
		}
		if idx == 0 || !is_ident_char(mi[idx - 1]) {
			mut j := idx + pfx.len
			for j < mi.len && is_ident_char(mi[j]) {
				j++
			}
			j = skip_spaces(mi, j)
			if j < mi.len && mi[j] == 40 {
				args := extract_call_args(mi[j + 1..mi.len])
				if has_substr(args, 'mut ') {
					return true
				}
			}
		}
		pos = idx + pfx.len
	}
	return false
}

fn var_escapes_in_lines(fn_lines []string, decl_off int, var_name string, allow_own_methods bool) bool {
	mut acc := ''
	mut pd := 0
	mut brace_depth := 0
	mut val_expr_depths := []int{}
	mut sstate := InterpLexState{}
	for off := 0; off < fn_lines.len; off++ {
		line := fn_lines[off]
		mline := mask_strings_line_stateful(line, mut sstate)
		line_open := count_byte(mline, 123)
		line_close := count_byte(mline, 125)
		lt := trim_ws(mline)
		if starts_with_str(lt, '}') {
			// Pop closed value-expression blocks before checking `} else {`.
			brace_depth -= line_close
			if brace_depth < 0 {
				brace_depth = 0
			}
			mut popped_val := false
			for val_expr_depths.len > 0 && val_expr_depths[val_expr_depths.len - 1] > brace_depth {
				val_expr_depths.pop()
				popped_val = true
			}
			if popped_val && has_substr(lt, 'else') && line_open > 0 {
				brace_depth += line_open
				val_expr_depths << brace_depth
			} else if line_open > 0 {
				brace_depth += line_open
			}
		} else {
			if is_val_expr_header(lt) && line_open > 0 {
				brace_depth += line_open - line_close
				if line_open > line_close {
					val_expr_depths << brace_depth
				}
			} else {
				brace_depth += line_open - line_close
			}
			if brace_depth < 0 {
				brace_depth = 0
			}
			for val_expr_depths.len > 0 && val_expr_depths[val_expr_depths.len - 1] > brace_depth {
				val_expr_depths.pop()
			}
		}
		if off <= decl_off {
			continue
		}
		dd := scan_deltas(mline)
		if pd > 0 {
			acc = acc + ' ' + line
			pd += dd.p
			if pd < 0 {
				pd = 0
			}
			if pd > 0 {
				continue
			}
		} else {
			acc = line
			pd = dd.p
			if pd > 0 {
				if !has_ident_tok(line, var_name) {
					continue
				}
			}
		}
		raw := acc
		if pd > 0 {
			t_part := trim_ws(mask_strings(line))
			if !starts_with_str(t_part, 'return ') && !starts_with_str(t_part, 'return\t')
				&& !has_inline_return_with_var(line, var_name) {
				continue
			}
		}
		if !has_ident_tok(raw, var_name) {
			continue
		}
		ms := mask_strings(raw)
		mi := mask_strings_keep_interp(raw)
		if !has_ident_tok(mi, var_name) {
			// Appeared only inside a plain/raw string literal (not code or interpolation).
			continue
		}
		if has_inline_return_with_var(raw, var_name) {
			return true
		}
		t := trim_ws(ms)
		if has_substr(ms, '<<') {
			pos := index_from(ms, 0, '<<')
			lhs := trim_ws(ms[0..pos])
			rhs_i := mask_strings_keep_interp(raw[pos + 2..raw.len])
			if has_ident_tok(rhs_i, var_name) && !is_note_sink_lhs(lhs) {
				return true
			}
			continue
		}
		if is_formatting_call_line(ms, var_name) {
			continue
		}
		// Check assignment to a struct field, slice index, deref, or another var.
		eq := index_from(ms, 0, '=')
		if eq > 0 && (eq + 1 >= ms.len || ms[eq + 1] != 61) && ms[eq - 1] != 33 && ms[eq - 1] != 60 && ms[eq - 1] != 62 {
			lhs := trim_ws(ms[0..eq])
			rhs_i := mask_strings_keep_interp(raw[eq + 1..raw.len])
			if lhs != '_' && has_ident_tok(rhs_i, var_name) {
				if has_substr(lhs, '.') || has_substr(lhs, '[') || starts_with_str(lhs, '*') {
					return true
				}
				if has_non_fmt_call_with_var(rhs_i, var_name) {
					return true
				}
				if !is_note_sink_lhs(lhs) {
					return true
				}
			}
		}
		if has_non_fmt_call_with_var(mi, var_name) {
			return true
		}
		if allow_own_methods {
			if (starts_with_str(t, 'if ') || starts_with_str(t, 'else if ')) && has_ident_tok(mi, var_name) {
				return true
			}
			if is_var_method_with_mut_arg(mi, var_name) {
				return true
			}
			if starts_with_str(t, '${var_name}.') {
				// Pure tail expression inside a value-producing `:= if` / `:= match` / `return if` block escapes.
				if val_expr_depths.len > 0 && brace_depth >= val_expr_depths[val_expr_depths.len - 1] {
					next_is_close := off + 1 < fn_lines.len && starts_with_str(trim_ws(fn_lines[off + 1]), '}')
					if next_is_close || ends_with_str(t, '.str()') {
						return true
					}
				}
				continue
			}
		}
		// Struct literal field init: `field: x` / `field: &x`.
		if has_substr(ms, ':') && !has_substr(ms, ':=') {
			colon := index_from(ms, 0, ':')
			if colon > 0 && has_ident_tok(mask_strings_keep_interp(raw[colon + 1..raw.len]), var_name) {
				return true
			}
		}
	}
	return false
}

struct InterpLexState {
mut:
	in_str        bool
	str_quote     u8
	str_raw       bool
	quote_stack   []u8
	raw_stack     []bool
	interp_depths []int
}

fn mask_strings_line_stateful(line string, mut st InterpLexState) string {
	// Tracks single-line and multi-line V strings (including nested `${...}` blocks
	// and inner quoted strings) so brace-depth scans stay exact across lines.
	mut out := []u8{cap: line.len}
	mut i := 0
	n := line.len
	for i < n {
		c := line[i]
		if st.in_str {
			if !st.str_raw && c == 92 {
				out << u8(32)
				if i + 1 < n {
					out << u8(32)
					i += 2
				} else {
					i++
				}
				continue
			}
			if !st.str_raw && c == 36 && i + 1 < n && line[i + 1] == 123 {
				st.quote_stack << st.str_quote
				st.raw_stack << st.str_raw
				st.interp_depths << 1
				st.in_str = false
				st.str_quote = 0
				st.str_raw = false
				out << u8(32)
				out << u8(32)
				i += 2
				continue
			}
			out << u8(32)
			i++
			if c == st.str_quote {
				st.in_str = false
				st.str_quote = 0
				st.str_raw = false
			}
			continue
		}
		if st.interp_depths.len > 0 {
			if is_quote(c) {
				st.in_str = true
				st.str_quote = c
				st.str_raw = is_raw_quote_at(line, i)
				out << u8(32)
				i++
				continue
			}
			if c == 123 {
				st.interp_depths[st.interp_depths.len - 1]++
				out << u8(32)
				i++
				continue
			}
			if c == 125 {
				st.interp_depths[st.interp_depths.len - 1]--
				out << u8(32)
				i++
				if st.interp_depths[st.interp_depths.len - 1] == 0 {
					st.interp_depths.pop()
					st.str_quote = st.quote_stack.pop()
					st.str_raw = st.raw_stack.pop()
					st.in_str = true
				}
				continue
			}
			out << u8(32)
			i++
			continue
		}
		if is_quote(c) {
			st.in_str = true
			st.str_quote = c
			st.str_raw = is_raw_quote_at(line, i)
			out << u8(32)
			i++
			continue
		}
		out << c
		i++
	}
	return out.bytestr()
}

fn find_call_with_num_array(seg string, min_len int) (string, string, bool) {
	ms := mask_strings(seg)
	mut i := 0
	for i < ms.len {
		if !is_ident_start(ms[i]) || (i > 0 && is_ident_char(ms[i - 1])) {
			i++
			continue
		}
		cstart := i
		for i < ms.len && (is_ident_char(ms[i]) || ms[i] == 46) {
			i++
		}
		callee := seg[cstart..i]
		j := skip_spaces(ms, i)
		if j >= ms.len || ms[j] != 40 {
			continue
		}
		if is_formatting_callee(callee) {
			i = j + 1
			continue
		}
		args_s := if j + 1 <= seg.len {
			extract_call_args(seg[j + 1..seg.len])
		} else {
			''
		}
		args := split_top_args(args_s)
		for a in args {
			arr_txt, ok := extract_numeric_literal_array(a, min_len)
			if ok {
				return callee, arr_txt, true
			}
		}
		i = j + 1
	}
	return '', '', false
}

fn check_literal_array_discard_15a(files []ScannedFile, mut hits []string) {
	for sf in files {
		rel := sf.rel
		lines := sf.stripped_lines
		mut in_fn := false
		mut fn_name := ''
		mut fn_start := 0
		mut depth := 0
		mut fn_lines := []string{}
		mut sstate := InterpLexState{}
		for idx, c in lines {
			mc := mask_strings_line_stateful(c, mut sstate)
			if !in_fn {
				name, ok := extract_fn_name_from_decl(c)
				if ok && count_byte(mc, 123) > 0 {
					in_fn = true
					fn_name = name
					fn_start = idx + 1
					fn_lines = [c]
					depth = count_byte(mc, 123) - count_byte(mc, 125)
					if depth > 0 {
						continue
					}
				} else {
					continue
				}
			} else {
				fn_lines << c
				depth += count_byte(mc, 123) - count_byte(mc, 125)
			}
			if depth <= 0 {
				fn_stmts := file_statements_from_stripped(fn_lines)
				for st in fn_stmts {
					for seg in split_statements(st.s) {
						t := trim_ws(seg)
						if starts_with_str(t, 'const ') || starts_with_str(t, 'return ') || starts_with_str(t, 'return\t') {
							continue
						}
						callee, arr_txt, found := find_call_with_num_array(seg, 2)
						if !found {
							continue
						}
						lno := fn_start + st.line - 1
						ms := mask_strings(seg)
						tms := trim_ws(ms)
						if starts_with_str(tms, '_ =') {
							hits << '${rel}:${lno}: discarded call `_ = ${callee}(...${arr_txt}...)` with numeric literal array in ${fn_name}'
							continue
						}
						if has_substr(ms, '<<') {
							pos := index_from(ms, 0, '<<')
							if is_note_sink_lhs(ms[0..pos]) {
								hits << '${rel}:${lno}: numeric literal array call `${callee}(...${arr_txt}...)` feeds only note/log sink in ${fn_name}'
							}
							continue
						}
						if starts_with_str(tms, 'eprintln(') || starts_with_str(tms, 'println(') || starts_with_str(tms, 'eprint(') || starts_with_str(tms, 'print(') {
							hits << '${rel}:${lno}: numeric literal array call `${callee}(...${arr_txt}...)` feeds only log output in ${fn_name}'
							continue
						}
						lhs, _, is_assign := extract_var_assign_lhs(seg)
						if is_assign {
							if !var_escapes_in_lines(fn_lines, st.line - 1, lhs, false) {
								hits << '${rel}:${lno}: numeric literal array call `${lhs} := ${callee}(...${arr_txt}...)` never escapes to return/field/non-fmt callee in ${fn_name}'
							}
						}
					}
				}
				in_fn = false
				fn_name = ''
				depth = 0
				fn_lines = []string{}
			}
		}
	}
}

fn is_new_factory_rhs(rhs string) (string, bool) {
	trhs := trim_ws(rhs)
	ms := mask_strings(trhs)
	mut i := 0
	for i < ms.len && (is_ident_char(ms[i]) || ms[i] == 46) {
		i++
	}
	if i == 0 || i >= ms.len || ms[i] != 40 {
		return '', false
	}
	callee := trim_ws(trhs[0..i])
	dot := callee.last_index('.') or { -1 }
	short := if dot >= 0 { callee[dot + 1..callee.len] } else { callee }
	if !starts_with_str(short, 'new_') {
		return '', false
	}
	return callee, true
}

fn has_method_call_on_var(fn_lines []string, decl_off int, var_name string) bool {
	pfx := var_name + '.'
	for off := decl_off + 1; off < fn_lines.len; off++ {
		ms := mask_strings(fn_lines[off])
		mut pos := 0
		for {
			idx := index_from(ms, pos, pfx)
			if idx < 0 {
				break
			}
			if idx == 0 || !is_ident_char(ms[idx - 1]) {
				mut j := idx + pfx.len
				for j < ms.len && is_ident_char(ms[j]) {
					j++
				}
				mname := ms[idx + pfx.len..j]
				k := skip_spaces(ms, j)
				if k < ms.len && ms[k] == 40 && mname !in ['str', 'msg', 'hex'] {
					return true
				}
			}
			pos = idx + pfx.len
		}
	}
	return false
}

fn check_throwaway_new_local_15b(files []ScannedFile, mut hits []string) {
	for sf in files {
		rel := sf.rel
		lines := sf.stripped_lines
		mut in_fn := false
		mut fn_name := ''
		mut fn_start := 0
		mut depth := 0
		mut fn_lines := []string{}
		mut sstate := InterpLexState{}
		for idx, c in lines {
			mc := mask_strings_line_stateful(c, mut sstate)
			if !in_fn {
				name, ok := extract_fn_name_from_decl(c)
				if ok && count_byte(mc, 123) > 0 {
					in_fn = true
					fn_name = name
					fn_start = idx + 1
					fn_lines = [c]
					depth = count_byte(mc, 123) - count_byte(mc, 125)
					if depth > 0 {
						continue
					}
				} else {
					continue
				}
			} else {
				fn_lines << c
				depth += count_byte(mc, 123) - count_byte(mc, 125)
			}
			if depth <= 0 {
				for off, fc in fn_lines {
					t := trim_ws(fc)
					if !starts_with_str(t, 'mut ') {
						continue
					}
					lhs, rhs_pos, ok := extract_var_assign_lhs(fc)
					if !ok || rhs_pos >= fc.len {
						continue
					}
					callee, is_new := is_new_factory_rhs(fc[rhs_pos..fc.len])
					if !is_new {
						continue
					}
					if !has_method_call_on_var(fn_lines, off, lhs) {
						continue
					}
					if !var_escapes_in_lines(fn_lines, off, lhs, true) {
						lno := fn_start + off
						hits << '${rel}:${lno}: throwaway `mut ${lhs} := ${callee}(...)` receives method calls but is dropped without return/field/non-fmt use in ${fn_name}'
					}
				}
				in_fn = false
				fn_name = ''
				depth = 0
				fn_lines = []string{}
			}
		}
	}
}

fn is_c15c_target_pkg(rel string) bool {
	return starts_with_str(rel, 'src/model/') || starts_with_str(rel, 'src/kv/')
		|| starts_with_str(rel, 'src/scheduler/') || starts_with_str(rel, 'src/diffusion/')
		|| starts_with_str(rel, 'src/server/')
}

fn extract_probe_getenv_key(raw string) (string, bool) {
	for fn_pat in ['os.getenv(', 'os.getenv_opt('] {
		idx := index_from(raw, 0, fn_pat)
		if idx < 0 {
			continue
		}
		args := extract_call_args(raw[idx + fn_pat.len..raw.len])
		t := trim_ws(args)
		if t.len < 4 || (t[0] != 39 && t[0] != 34) {
			continue
		}
		q := t[0]
		endq := index_from(t, 1, t[0..1])
		if endq <= 1 || t[endq] != q {
			continue
		}
		key := t[1..endq]
		if starts_with_str(key, 'ES_') && (ends_with_str(key, '_CHECK') || ends_with_str(key, '_SELFTEST') || ends_with_str(key, '_PROBE')) {
			return key, true
		}
	}
	return '', false
}

fn check_env_probe_vector_block_15c(files []ScannedFile, mut hits []string) {
	for sf in files {
		rel := sf.rel
		if !is_c15c_target_pkg(rel) {
			continue
		}
		lines := sf.stripped_lines
		for idx, c in lines {
			key, ok := extract_probe_getenv_key(c)
			if !ok {
				continue
			}
			// If assigned to a flag variable, locate the `if <flag>` block inside the same function.
			mut block_start := idx
			if !has_substr(mask_strings(c), '{') {
				flag_var, _, is_assign := extract_var_assign_lhs(c)
				if !is_assign {
					continue
				}
				mut found_if := -1
				mut d := 0
				for k := idx + 1; k < lines.len && d >= 0; k++ {
					lk := lines[k]
					mk := mask_strings(lk)
					tk := trim_ws(mk)
					if starts_with_str(tk, 'if ') && has_ident_tok(mk, flag_var) && has_substr(mk, '{') {
						found_if = k
						break
					}
					d += count_byte(mk, 123) - count_byte(mk, 125)
				}
				if found_if < 0 {
					continue
				}
				block_start = found_if
			}
			bpos := index_from(mask_strings(lines[block_start]), 0, '{')
			if bpos < 0 {
				continue
			}
			mut bd := count_byte(mask_strings(lines[block_start]), 123) - count_byte(mask_strings(lines[block_start]), 125)
			mut has_num_arr := false
			mut has_sink := false
			mut has_return := false
			for k := block_start; k < lines.len; k++ {
				mk := mask_strings(lines[k])
				if k > block_start {
					bd += count_byte(mk, 123) - count_byte(mk, 125)
				}
				if has_numeric_array_literal_in_line(mk, 1) {
					has_num_arr = true
				}
				if has_substr(mk, 'eprintln(') || has_substr(mk, 'println(') {
					has_sink = true
				}
				if has_substr(mk, '<<') {
					pos := index_from(mk, 0, '<<')
					if is_note_sink_lhs(mk[0..pos]) {
						has_sink = true
					}
				}
				tk := trim_ws(mk)
				if starts_with_str(tk, 'return ') || tk == 'return' {
					has_return = true
				}
				if bd <= 0 {
					break
				}
			}
			if has_num_arr && has_sink && !has_return {
				hits << '${rel}:${idx + 1}: env probe block `${key}` declares literal numeric vector feeding only notes/eprintln'
			}
		}
	}
}

struct DryGuardFrame {
	depth  int
	guards []DryGuard
}

struct DryGuard {
	var_name string
	val      bool
	line     int
	expr     string
}

fn split_top_level_op(s string, op string) []string {
	mut out := []string{}
	mut pd := 0
	mut sd := 0
	mut bd := 0
	mut start := 0
	mut i := 0
	for i < s.len {
		ch := s[i]
		if ch == 40 {
			pd++
		} else if ch == 41 {
			if pd > 0 {
				pd--
			}
		} else if ch == 91 {
			sd++
		} else if ch == 93 {
			if sd > 0 {
				sd--
			}
		} else if ch == 123 {
			bd++
		} else if ch == 125 {
			if bd > 0 {
				bd--
			}
		} else if pd == 0 && sd == 0 && bd == 0 && starts_with_at(s, i, op) {
			out << trim_ws(s[start..i])
			i += op.len
			start = i
			continue
		}
		i++
	}
	out << trim_ws(s[start..s.len])
	return out
}

fn parse_dry_run_guard(raw string, line_no int) (DryGuard, bool) {
	mut t := trim_ws(raw)
	for t.len >= 2 && t[0] == 40 && t[t.len - 1] == 41 {
		t = trim_ws(t[1..t.len - 1])
	}
	mut val := true
	if starts_with_str(t, '!') {
		val = false
		t = trim_ws(t[1..t.len])
	}
	if ends_with_str(t, '== false') {
		val = !val
		t = trim_ws(t[0..t.len - 8])
	} else if ends_with_str(t, '== true') {
		t = trim_ws(t[0..t.len - 7])
	} else if ends_with_str(t, '!= true') {
		val = !val
		t = trim_ws(t[0..t.len - 7])
	} else if ends_with_str(t, '!= false') {
		t = trim_ws(t[0..t.len - 8])
	}
	if t == 'dry_run' || ends_with_str(t, '.dry_run') {
		for i := 0; i < t.len; i++ {
			if !is_ident_char(t[i]) && t[i] != 46 {
				return DryGuard{}, false
			}
		}
		return DryGuard{
			var_name: t
			val:      val
			line:     line_no
			expr:     trim_ws(raw)
		}, true
	}
	return DryGuard{}, false
}

fn extract_if_dry_guards(cond string, line_no int) []DryGuard {
	mut out := []DryGuard{}
	if split_top_level_op(cond, '||').len > 1 {
		return out
	}
	for part in split_top_level_op(cond, '&&') {
		g, ok := parse_dry_run_guard(part, line_no)
		if ok {
			out << g
		}
	}
	return out
}

fn check_unreachable_dry_run_15d(files []ScannedFile, mut hits []string) {
	for sf in files {
		rel := sf.rel
		mut depth := 0
		mut frames := []DryGuardFrame{}
		for idx, c in sf.stripped_lines {
			line_no := idx + 1
			ms := mask_strings(c)
			t := trim_ws(ms)
			// Handle `} else if ... {` / `} else {` by flipping a single-guard frame before re-checking.
			if starts_with_str(t, '} else') {
				depth -= 1
				mut prev_guards := []DryGuard{}
				for frames.len > 0 && frames[frames.len - 1].depth > depth {
					f := frames.pop()
					if f.depth == depth + 1 {
						prev_guards = f.guards.clone()
					}
				}
				mut new_guards := []DryGuard{}
				if prev_guards.len == 1 {
					pg := prev_guards[0]
					new_guards << DryGuard{
						var_name: pg.var_name
						val:      !pg.val
						line:     line_no
						expr:     'else(${pg.expr})'
					}
				}
				if has_substr(t, 'else if ') {
					eif := index_from(t, 0, 'else if ')
					bpos := index_from(t, eif, '{')
					if bpos > eif {
						cond := t[eif + 8..bpos]
						for g in extract_if_dry_guards(cond, line_no) {
							new_guards << g
						}
					}
				}
				for ng in new_guards {
					for f in frames {
						for eg in f.guards {
							if eg.var_name == ng.var_name && eg.val != ng.val {
								hits << '${rel}:${line_no}: unreachable dry_run condition `${ng.expr}` nested inside opposite guard `${eg.expr}` (line ${eg.line})'
							}
						}
					}
				}
				if has_substr(t, '{') {
					depth += 1
					if new_guards.len > 0 {
						frames << DryGuardFrame{
							depth:  depth
							guards: new_guards
						}
					}
				}
				continue
			}
			if starts_with_str(t, 'if ') {
				bpos := index_from(t, 0, '{')
				if bpos > 3 {
					cond := t[3..bpos]
					guards := extract_if_dry_guards(cond, line_no)
					for ng in guards {
						for f in frames {
							for eg in f.guards {
								if eg.var_name == ng.var_name && eg.val != ng.val {
									hits << '${rel}:${line_no}: unreachable dry_run condition `${ng.expr}` nested inside opposite guard `${eg.expr}` (line ${eg.line})'
								}
							}
						}
					}
					open_b := count_byte(ms, 123)
					close_b := count_byte(ms, 125)
					depth += open_b - close_b
					if open_b > close_b && guards.len > 0 {
						frames << DryGuardFrame{
							depth:  depth
							guards: guards
						}
					}
					for frames.len > 0 && frames[frames.len - 1].depth > depth {
						frames.pop()
					}
					continue
				}
			}
			depth += count_byte(ms, 123) - count_byte(ms, 125)
			if depth < 0 {
				depth = 0
			}
			for frames.len > 0 && frames[frames.len - 1].depth > depth {
				frames.pop()
			}
		}
	}
}
