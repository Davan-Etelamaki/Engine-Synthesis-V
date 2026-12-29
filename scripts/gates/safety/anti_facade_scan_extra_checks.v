// anti_facade_scan_extra_checks.v — Checks 10-13 for anti_facade_scan.v:
//   Check 10: Single discarded-return `_ = fn(...literals...)` call containing bare
//             numeric/bool/empty-literal dummy args (e.g. 0, 1, true, false, '', []T{}).
//   Check 11: Generalized write-only struct fields (any non-test struct field assigned
//             via `.field =` with 0 reads outside declaration/assignment LHS).
//   Check 12: Unassigned gating struct fields guarding `new_*/register_*/open_*` calls
//             (`if ... obj.<field> ...` with 0 production writes to `<field>`).
//   Check 13: `encode_*(...)` immediately fed into `_ = decode_*(...)` self-round-trip
//             without writing/returning the encoded bytes to I/O, param, or field.
//   Check 14: Tautological self-checks (`obj.method(obj.field)` on check/validate/
//             verify/match/sync/compare/update helpers) and `normalize_*(...)`
//             constant/bool-arg facades (e.g. `normalize_*(true, false, err.msg())`).
module main

fn is_numeric_literal_str(s string) bool {
	if s.len == 0 {
		return false
	}
	mut i := 0
	if s[i] == 45 || s[i] == 43 {
		i++
		if i >= s.len {
			return false
		}
	}
	if i + 2 < s.len && s[i] == 48 && (s[i + 1] == 120 || s[i + 1] == 88) {
		i += 2
		mut hex_cnt := 0
		for i < s.len {
			c := s[i]
			if (c >= 48 && c <= 57) || (c >= 65 && c <= 70) || (c >= 97 && c <= 102) || c == 95 {
				i++
				hex_cnt++
			} else {
				return false
			}
		}
		return hex_cnt > 0
	}
	mut digits := 0
	mut dots := 0
	for i < s.len {
		c := s[i]
		if c >= 48 && c <= 57 {
			digits++
			i++
		} else if c == 46 && dots == 0 {
			dots++
			i++
		} else if c == 95 && digits > 0 {
			i++
		} else {
			return false
		}
	}
	return digits > 0
}

fn is_dummy_literal_arg(raw string) bool {
	t := trim_ws(raw)
	if t.len == 0 {
		return false
	}
	if t == 'true' || t == 'false' || t == "''" || t == '""' {
		return true
	}
	if is_numeric_literal_str(t) {
		return true
	}
	if starts_with_str(t, '[]') && ends_with_str(t, '{}') {
		return true
	}
	if starts_with_str(t, 'map[') && ends_with_str(t, '{}') {
		return true
	}
	for cast_name in ['int(', 'i32(', 'i64(', 'u8(', 'u16(', 'u32(', 'u64(', 'f32(', 'f64(', 'usize('] {
		if starts_with_str(t, cast_name) && ends_with_str(t, ')') {
			inner := trim_ws(t[cast_name.len..t.len - 1])
			if is_numeric_literal_str(inner) {
				return true
			}
		}
	}
	return false
}

fn is_discard_boundary(ms string, pos int) bool {
	if pos == 0 {
		return true
	}
	mut k := pos - 1
	for k >= 0 && is_space(ms[k]) {
		k--
	}
	if k < 0 {
		return true
	}
	return ms[k] == 123 || ms[k] == 59 || ms[k] == 125
}

fn check_discarded_dummy_args(files []ScannedFile, mut hits []string) {
	for sf in files {
		rel := sf.rel
		for st in sf.stmts {
			segs := split_statements(st.s)
			for seg in segs {
				ms := mask_strings(seg)
				mut scan := 0
				for scan < ms.len {
					if ms[scan] != 95 || !is_discard_boundary(ms, scan) {
						scan++
						continue
					}
					mut i := scan + 1
					if i < ms.len && is_ident_char(ms[i]) {
						scan = i
						continue
					}
					i = skip_spaces(ms, i)
					if i >= ms.len || ms[i] != 61 {
						scan++
						continue
					}
					i++
					i = skip_spaces(ms, i)
					if i >= ms.len || !is_ident_start(ms[i]) {
						scan++
						continue
					}
					cstart := i
					for i < ms.len && (is_ident_char(ms[i]) || ms[i] == 46) {
						i++
					}
					callee := seg[cstart..i]
					i = skip_spaces(ms, i)
					if i >= ms.len || ms[i] != 40 {
						scan = i
						continue
					}
					args_s := if i + 1 <= seg.len {
						extract_call_args(seg[i + 1..seg.len])
					} else {
						''
					}
					scan = i + 1
					if starts_with_str(callee, 'C.') || trim_ws(args_s) == '' {
						continue
					}
					args := split_top_args(args_s)
					mut dummy := []string{}
					for a in args {
						if is_dummy_literal_arg(a) {
							dummy << trim_ws(a)
						}
					}
					if dummy.len > 0 {
						hits << '${rel}:${st.line}: discarded call `_ = ${callee}(...)` passes bare literal dummy arg(s): ${dummy.join(", ")}'
					}
				}
			}
		}
	}
}

fn parse_struct_field_decl(c string) (string, bool) {
	t := trim_ws(c)
	if t.len == 0 || t == '}' || t == '{' || ends_with_str(t, ':') {
		return '', false
	}
	if starts_with_str(t, 'fn ') || starts_with_str(t, 'pub ') || starts_with_str(t, 'mut ') {
		return '', false
	}
	if !is_ident_start(t[0]) {
		return '', false
	}
	mut i := 0
	for i < t.len && is_ident_char(t[i]) {
		i++
	}
	if i >= t.len || !is_space(t[i]) {
		return '', false
	}
	fname := t[0..i]
	j := skip_spaces(t, i)
	if j >= t.len {
		return '', false
	}
	if !is_ident_start(t[j]) && t[j] != 38 && t[j] != 91 && t[j] != 63 && t[j] != 33 {
		return '', false
	}
	return fname, true
}

fn is_numeric_before_dot(s string, dot_pos int) bool {
	if dot_pos <= 0 {
		return false
	}
	mut b := dot_pos - 1
	if !(s[b] >= 48 && s[b] <= 57) {
		return false
	}
	for b > 0 && is_ident_char(s[b - 1]) {
		b--
	}
	return s[b] >= 48 && s[b] <= 57
}

fn find_any_field_ref_mode(s string, from int, include_calls bool) (FieldRef, bool) {
	mut i := from
	n := s.len
	for i < n {
		if s[i] == 46 {
			// Skip numeric floats (e.g. `1.5`, `1.e5`) and `..` ranges,
			// but never skip ident-ending-in-digit receivers like `c0.field` or `exl3.d_suh`.
			if is_numeric_before_dot(s, i) {
				i++
				continue
			}
			if i + 1 < n && s[i + 1] == 46 {
				i += 2
				continue
			}
			j := skip_spaces(s, i + 1)
			if j < n && is_ident_start(s[j]) {
				mut k := j + 1
				for k < n && is_ident_char(s[k]) {
					k++
				}
				next_ws := skip_spaces(s, k)
				is_call := next_ws < n && s[next_ws] == 40
				if is_call && !include_calls {
					i = k
					continue
				}
				return FieldRef{
					start: j
					end:   k
				}, is_call
			}
		}
		i++
	}
	return FieldRef{
		start: -1
		end:   -1
	}, false
}

fn find_any_field_ref(s string, from int) FieldRef {
	r, _ := find_any_field_ref_mode(s, from, false)
	return r
}

fn is_append_start(after string) bool {
	i := skip_spaces(after, 0)
	return i + 1 < after.len && after[i] == 60 && after[i + 1] == 60
}

fn is_fn_field_decl_line(c string) bool {
	return has_substr(c, ' fn(') || has_substr(c, ' fn (') || has_substr(c, '\tfn(')
		|| has_substr(c, '\tfn (')
}

fn mark_parent_chain_written(ms string, field_start int, mut written map[string]bool) {
	// Walk backward across `.parent` field segments immediately before `field_start`.
	mut pos := field_start - 1
	for pos >= 0 && (ms[pos] == 32 || ms[pos] == 9) {
		pos--
	}
	for pos >= 0 && ms[pos] == 46 {
		mut end := pos - 1
		for end >= 0 && (ms[end] == 32 || ms[end] == 9) {
			end--
		}
		mut start := end
		for start >= 0 && is_ident_char(ms[start]) {
			start--
		}
		if end >= start + 1 {
			prev_dot := start
			mut pd := prev_dot
			for pd >= 0 && (ms[pd] == 32 || ms[pd] == 9) {
				pd--
			}
			if pd >= 0 && ms[pd] == 46 {
				written[ms[start + 1..end + 1]] = true
				pos = pd
				continue
			}
		}
		break
	}
}

fn check_write_only_all_fields(files []ScannedFile, mut hits []string) {
	mut declared := map[string]string{}
	mut cb_fields := map[string]bool{}
	mut assigned := map[string]string{}
	mut reads := map[string]int{}
	// Pass 1: collect all declared struct fields and callback (fn-typed) fields first
	// so indirect `.cb_field(...)` calls in alphabetically earlier files count as reads.
	for sf in files {
		rel := sf.rel
		mut in_struct := false
		mut cur_struct := ''
		mut depth := 0
		for idx, c in sf.stripped_lines {
			line_no := idx + 1
			if !in_struct {
				if is_struct_start(c) {
					in_struct = true
					cur_struct = extract_struct_name(c)
					depth = count_byte(c, 123) - count_byte(c, 125)
					if depth <= 0 {
						in_struct = false
						cur_struct = ''
					}
				}
			} else {
				if depth == 1 {
					fld, ok := parse_struct_field_decl(c)
					if ok {
						skey := '${cur_struct}.${fld}'
						if !(skey in declared) {
							declared[skey] = '${rel}:${line_no}'
						}
						if is_fn_field_decl_line(c) {
							cb_fields[fld] = true
						}
					}
				}
				depth += count_byte(c, 123) - count_byte(c, 125)
				if depth <= 0 {
					in_struct = false
					cur_struct = ''
				}
			}
		}
	}
	// Pass 2: collect field assignments and reads (including indirect callback calls).
	for sf in files {
		rel := sf.rel
		mut in_struct := false
		mut depth := 0
		for idx, c in sf.stripped_lines {
			line_no := idx + 1
			mut is_decl := false
			if !in_struct {
				if is_struct_start(c) {
					in_struct = true
					depth = count_byte(c, 123) - count_byte(c, 125)
					if depth <= 0 {
						in_struct = false
					}
				}
			} else {
				if depth == 1 {
					_, ok := parse_struct_field_decl(c)
					if ok {
						is_decl = true
					}
				}
				depth += count_byte(c, 123) - count_byte(c, 125)
				if depth <= 0 {
					in_struct = false
				}
			}
			if !is_decl {
				ms := mask_strings_keep_interp(c)
				mut from := 0
				for {
					m, is_call := find_any_field_ref_mode(ms, from, true)
					if m.start < 0 {
						break
					}
					tok := ms[m.start..m.end]
					if is_call {
						if tok in cb_fields {
							reads[tok] = reads[tok] + 1
						}
						from = m.end
						continue
					}
					after := ms[m.end..ms.len]
					if is_assignment_start(after) || is_append_start(after) {
						if !(tok in assigned) {
							assigned[tok] = '${rel}:${line_no}'
						}
					} else {
						reads[tok] = reads[tok] + 1
					}
					from = m.end
				}
			}
		}
	}
	for skey, decl_at in declared {
		dot := index_from(skey, 0, '.')
		if dot < 0 {
			continue
		}
		fld := skey[dot + 1..skey.len]
		if fld in assigned && reads[fld] == 0 {
			hits << '${decl_at}: write-only struct field ${skey} (assigned at ${assigned[fld]}, 0 reads)'
		}
	}
}

fn has_factory_call(body string) bool {
	ms := mask_strings(body)
	for pfx in ['new_', 'register_', 'open_'] {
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
				j = skip_spaces(ms, j)
				if j < ms.len && ms[j] == 40 {
					return true
				}
			}
			pos = idx + pfx.len
		}
	}
	return false
}

fn collect_struct_field_writes(files []ScannedFile) (map[string]string, map[string]bool) {
	mut declared := map[string]string{}
	mut written := map[string]bool{}
	for sf in files {
		rel := sf.rel
		mut in_struct := false
		mut cur_struct := ''
		mut depth := 0
		for idx, c in sf.stripped_lines {
			line_no := idx + 1
			mut is_decl := false
			if !in_struct {
				if is_struct_start(c) {
					in_struct = true
					cur_struct = extract_struct_name(c)
					depth = count_byte(c, 123) - count_byte(c, 125)
					if depth <= 0 {
						in_struct = false
						cur_struct = ''
					}
				}
			} else {
				if depth == 1 {
					fld, ok := parse_struct_field_decl(c)
					if ok {
						if !(fld in declared) {
							declared[fld] = '${cur_struct}.${fld} (${rel}:${line_no})'
						}
						is_decl = true
					}
				}
				depth += count_byte(c, 123) - count_byte(c, 125)
				if depth <= 0 {
					in_struct = false
					cur_struct = ''
				}
			}
			if !is_decl {
				ms := mask_strings_keep_interp(c)
				mut from := 0
				for {
					m := find_any_field_ref(ms, from)
					if m.start < 0 {
						break
					}
					tok := ms[m.start..m.end]
					after := ms[m.end..ms.len]
					if is_assignment_start(after) || is_append_start(after) {
						written[tok] = true
						mark_parent_chain_written(ms, m.start, mut written)
					}
					if m.start >= 2 && ms[m.start - 1] == 46 {
						mut k := m.start - 2
						for k >= 0 && (is_ident_char(ms[k]) || ms[k] == 46) {
							k--
						}
						if k >= 0 && ms[k] == 38 {
							written[tok] = true
						}
					}
					from = m.end
				}
				// Also record struct literal field initializers (`field: val`).
				mut i := 0
				for i < ms.len {
					if is_ident_start(ms[i]) && (i == 0 || !is_ident_char(ms[i - 1])) {
						fstart := i
						for i < ms.len && is_ident_char(ms[i]) {
							i++
						}
						fname := ms[fstart..i]
						j := skip_spaces(ms, i)
						if j < ms.len && ms[j] == 58 && (j + 1 >= ms.len || ms[j + 1] != 61) {
							// Exclude `case`/`default`/labels by requiring value after `:`.
							if skip_spaces(ms, j + 1) < ms.len {
								written[fname] = true
							}
						}
					} else {
						i++
					}
				}
			}
		}
	}
	return declared, written
}

fn collect_knob_descriptor_keys(files []ScannedFile) map[string]bool {
	mut keys := map[string]bool{}
	for sf in files {
		if sf.rel != 'src/config/knob_descriptors.v' {
			continue
		}
		for c in sf.stripped_lines {
			if !has_substr(c, 'KnobDescriptor{') {
				continue
			}
			t := trim_ws(c)
			if !starts_with_str(t, "d['") {
				continue
			}
			endq := index_from(t, 3, "'")
			if endq > 3 {
				keys[t[3..endq]] = true
			}
		}
	}
	return keys
}

fn check_unassigned_gating_fields(files []ScannedFile, mut hits []string) {
	declared, written := collect_struct_field_writes(files)
	knob_keys := collect_knob_descriptor_keys(files)
	mut seen := map[string]bool{}
	for sf in files {
		rel := sf.rel
		lines := sf.stripped_lines
		for idx, c in lines {
			ms := mask_strings(c)
			t := trim_ws(ms)
			if !starts_with_str(t, 'if ') {
				continue
			}
			bpos := index_from(ms, 0, '{')
			if bpos < 0 {
				continue
			}
			cond := ms[0..bpos]
			mut bd := 1
			mut end_idx := idx
			mut rest := ms[bpos + 1..ms.len]
			mut body := rest
			bd += count_byte(rest, 123) - count_byte(rest, 125)
			for bd > 0 && end_idx + 1 < lines.len {
				end_idx++
				nl := lines[end_idx]
				body = body + ' ' + nl
				bd += count_byte(mask_strings(nl), 123) - count_byte(mask_strings(nl), 125)
			}
			if !has_factory_call(body) {
				continue
			}
			mut from := 0
			for {
				m := find_any_field_ref(cond, from)
				if m.start < 0 {
					break
				}
				fld := cond[m.start..m.end]
				if fld in declared && !(fld in written) {
					decl_info := declared[fld]
					if starts_with_str(decl_info, 'RuntimeConfig.') && fld in knob_keys {
						from = m.end
						continue
					}
					key := '${rel}:${idx + 1}:${fld}'
					if !(key in seen) {
						seen[key] = true
						hits << '${rel}:${idx + 1}: unassigned gating field `.${fld}` (declared ${decl_info}) guards new_*/register_*/open_* call with 0 production writes'
					}
				}
				from = m.end
			}
		}
	}
}

fn has_ident_tok(s string, ident string) bool {
	mut pos := 0
	for {
		idx := index_from(s, pos, ident)
		if idx < 0 {
			return false
		}
		left_ok := idx == 0 || !is_ident_char(s[idx - 1])
		right_pos := idx + ident.len
		right_ok := right_pos >= s.len || !is_ident_char(s[right_pos])
		if left_ok && right_ok {
			return true
		}
		pos = idx + ident.len
	}
	return false
}

fn line_uses_var_as_output(ms string, var_name string) bool {
	if !has_ident_tok(ms, var_name) {
		return false
	}
	t := trim_ws(ms)
	if starts_with_str(t, 'return ') || starts_with_str(t, 'return\t') {
		return true
	}
	if has_substr(ms, '<<') {
		return true
	}
	// Field / index / deref assignment whose RHS mentions var_name.
	eq := index_from(ms, 0, '=')
	if eq > 0 && (eq + 1 >= ms.len || ms[eq + 1] != 61) && ms[eq - 1] != 33 && ms[eq - 1] != 60 && ms[eq - 1] != 62 {
		lhs := trim_ws(ms[0..eq])
		rhs := ms[eq + 1..ms.len]
		if lhs != '_' && has_ident_tok(rhs, var_name) && (has_substr(lhs, '.') || has_substr(lhs, '[') || starts_with_str(lhs, '*')) {
			return true
		}
	}
	// Passed to any non-decode_* call (I/O, write, send, return helper, etc.).
	mut i := 0
	for i < ms.len {
		if is_ident_start(ms[i]) && (i == 0 || !is_ident_char(ms[i - 1])) {
			cs := i
			for i < ms.len && (is_ident_char(ms[i]) || ms[i] == 46) {
				i++
			}
			callee := ms[cs..i]
			j := skip_spaces(ms, i)
			if j < ms.len && ms[j] == 40 {
				args := extract_call_args(ms[j + 1..ms.len])
				if has_ident_tok(args, var_name) && !has_substr(callee, 'decode_') && !has_substr(callee, 'encode_') {
					return true
				}
			}
		} else {
			i++
		}
	}
	return false
}

fn check_encode_decode_self_roundtrip(files []ScannedFile, mut hits []string) {
	for sf in files {
		rel := sf.rel
		lines := sf.stripped_lines
		mut in_fn := false
		mut fn_name := ''
		mut fn_start := 0
		mut depth := 0
		mut fn_lines := []string{}
		for idx, c in lines {
			if !in_fn {
				name, ok := extract_fn_name_from_decl(c)
				if ok && count_byte(c, 123) > 0 {
					in_fn = true
					fn_name = name
					fn_start = idx + 1
					fn_lines = [c]
					depth = count_byte(c, 123) - count_byte(c, 125)
					if depth > 0 {
						continue
					}
				} else {
					continue
				}
			} else {
				fn_lines << c
				depth += count_byte(c, 123) - count_byte(c, 125)
			}
			if depth <= 0 {
				mut enc_vars := map[string]int{}
				mut disc_dec_vars := map[string]int{}
				for off, fc in fn_lines {
					lno := fn_start + off
					ms := mask_strings(fc)
					if has_substr(ms, 'decode_') && has_substr(ms, 'encode_') && has_substr(ms, '_ =') {
						hits << '${rel}:${lno}: inline encode_*(...) immediately fed into discarded decode_*(...) in ${fn_name}'
					}
					if has_substr(ms, 'encode_') && has_substr(ms, ':=') {
						ce := index_from(ms, 0, ':=')
						if ce > 0 {
							mut lhs := trim_ws(ms[0..ce])
							if starts_with_str(lhs, 'mut ') {
								lhs = trim_ws(lhs[4..lhs.len])
							}
							if lhs.len > 0 && is_ident_start(lhs[0]) && !has_substr(lhs, ',') && !has_substr(lhs, ' ') {
								enc_vars[lhs] = lno
							}
						}
					}
					if has_substr(ms, '_ =') && has_substr(ms, 'decode_') {
						for vname, _ in enc_vars {
							if has_ident_tok(ms, vname) {
								disc_dec_vars[vname] = lno
							}
						}
					}
				}
				for vname, dec_lno in disc_dec_vars {
					mut used_out := false
					for fc in fn_lines {
						ms := mask_strings(fc)
						if line_uses_var_as_output(ms, vname) {
							used_out = true
							break
						}
					}
					if !used_out {
						hits << '${rel}:${dec_lno}: encode_* output `${vname}` immediately fed into discarded `_ = decode_*(...)` in ${fn_name} without returning/writing it'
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

fn is_tautological_self_method(method string) bool {
	for pfx in ['check', 'verify', 'validate', 'match', 'compare', 'sync', 'assert', 'self_check', 'update', 'reconcile', 'eq'] {
		if starts_with_str(method, pfx) {
			return true
		}
	}
	return false
}

fn is_const_or_err_msg_arg(raw string) bool {
	t := trim_ws(raw)
	if is_dummy_literal_arg(t) {
		return true
	}
	return ends_with_str(t, '.msg()') || ends_with_str(t, '.str()')
}

fn check_tautological_const_facades(files []ScannedFile, mut hits []string) {
	for sf in files {
		rel := sf.rel
		for st in sf.stmts {
			segs := split_statements(st.s)
			for seg in segs {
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
					args_s := if j + 1 <= seg.len {
						extract_call_args(seg[j + 1..seg.len])
					} else {
						''
					}
					if trim_ws(args_s) == '' {
						continue
					}
					args := split_top_args(args_s)
					// 14a: normalize_*(...) called with bare bool/constant/err.msg() args only.
					base_dot := callee.last_index('.') or { -1 }
					short_name := if base_dot >= 0 { callee[base_dot + 1..callee.len] } else { callee }
					if starts_with_str(short_name, 'normalize_') {
						mut has_bool := false
						mut all_const := true
						for a in args {
							at := trim_ws(a)
							if at == 'true' || at == 'false' {
								has_bool = true
							}
							if !is_const_or_err_msg_arg(at) {
								all_const = false
							}
						}
						if has_bool && all_const {
							hits << '${rel}:${st.line}: constant-arg facade `${callee}(${args_s})`'
						}
					}
					// 14b: obj.method(...) tautological self-check/self-update when >= 1 arg
					// is recv.<field> and EVERY arg is either recv.* or a dummy literal.
					if base_dot > 0 && is_tautological_self_method(short_name) {
						recv := trim_ws(callee[0..base_dot])
						recv_dot := recv + '.'
						mut has_self_field := false
						mut all_self_or_dummy := true
						for a in args {
							at := trim_ws(a)
							is_self := starts_with_str(at, recv_dot) && !has_substr(at, '(') && !has_substr(at, '{')
							if is_self {
								has_self_field = true
							} else if !is_dummy_literal_arg(at) {
								all_self_or_dummy = false
							}
						}
						if has_self_field && all_self_or_dummy {
							hits << '${rel}:${st.line}: tautological self-call `${callee}(${args_s})`'
						}
					}
				}
			}
		}
	}
}
