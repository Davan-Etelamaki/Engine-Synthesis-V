// anti_facade_scan_checks.v — The six anti-facade checks for anti_facade_scan.v.
module main

import strings

fn flush_shadow(mut st ShadowState, mut hits []string) {
	lname := st.struct_name.to_lower()
	qualifies := st.in_struct && st.shadow_cnt >= 2 && (st.shadow_cnt >= 4 || has_substr(lname, 'wiring') || has_substr(lname, 'integration') || has_substr(lname, 'facade'))
	if qualifies {
		hits << '${st.struct_file}:${st.struct_line}: struct ${st.struct_name} has ${st.shadow_cnt} shadow_ fields (${st.shadow_fields})'
	}
	st.in_struct = false
	st.depth = 0
	st.shadow_cnt = 0
	st.shadow_fields = ''
	st.struct_name = ''
	st.struct_file = ''
	st.struct_line = 0
}

fn match_pub_fn_prefix(s string) FnPrefix {
	i := skip_spaces(s, 0)
	if starts_with_at(s, i, 'pub') {
		mut j := i + 3
		if j < s.len && is_space(s[j]) {
			j = skip_spaces(s, j)
			if starts_with_at(s, j, 'fn') && j + 2 < s.len && is_space(s[j + 2]) {
				return FnPrefix{
					pos: skip_spaces(s, j + 2)
					ok:  true
				}
			}
		}
	}
	if starts_with_at(s, i, 'fn') && i + 2 < s.len && is_space(s[i + 2]) {
		return FnPrefix{
			pos: skip_spaces(s, i + 2)
			ok:  true
		}
	}
	return FnPrefix{}
}

fn is_wiring_facade_fn(c string) bool {
	pre := match_pub_fn_prefix(c)
	if !pre.ok {
		return false
	}
	mut pos := pre.pos
	if pos < c.len && c[pos] == 40 {
		p := index_from(c, pos, ')')
		if p < 0 {
			return false
		}
		q := p + 1
		if q >= c.len || !is_space(c[q]) {
			return false
		}
		pos = skip_spaces(c, q)
	}
	name_start := pos
	if pos >= c.len || !is_ident_start(c[pos]) {
		return false
	}
	pos++
	for pos < c.len && is_ident_char(c[pos]) {
		pos++
	}
	name_end := pos
	name := c[name_start..name_end]
	pos = skip_spaces(c, pos)
	if pos >= c.len || c[pos] != 40 {
		return false
	}
	wire_ok := starts_with_str(name, 'wire_') && ends_with_str(name, '_integrations') && name.len >= 18
	new_ok := starts_with_str(name, 'new_') && ends_with_str(name, '_wiring_state') && name.len >= 17
	return wire_ok || new_ok
}

fn is_struct_start(c string) bool {
	mut i := skip_spaces(c, 0)
	if starts_with_at(c, i, 'pub') {
		j := i + 3
		if j < c.len && is_space(c[j]) {
			i = skip_spaces(c, j)
		} else {
			return false
		}
	}
	if !starts_with_at(c, i, 'struct') {
		return false
	}
	mut k := i + 6
	if k >= c.len || !is_space(c[k]) {
		return false
	}
	k = skip_spaces(c, k)
	if k >= c.len || !is_ident_start(c[k]) {
		return false
	}
	k++
	for k < c.len && is_ident_char(c[k]) {
		k++
	}
	k = skip_spaces(c, k)
	return k < c.len && c[k] == 123
}

fn extract_struct_name(c string) string {
	mut i := skip_spaces(c, 0)
	if starts_with_at(c, i, 'pub') {
		i += 3
		i = skip_spaces(c, i)
	}
	if starts_with_at(c, i, 'struct') {
		i += 6
	}
	i = skip_spaces(c, i)
	start := i
	for i < c.len && is_ident_char(c[i]) {
		i++
	}
	return c[start..i]
}

fn shadow_field_decl(c string) (string, bool) {
	start := skip_spaces(c, 0)
	if !starts_with_at(c, start, 'shadow_') {
		return '', false
	}
	mut i := start
	for i < c.len && is_ident_char(c[i]) {
		i++
	}
	if i >= c.len || !is_space(c[i]) {
		return '', false
	}
	return c[start..i], true
}

fn check_shadow_wiring(files []ScannedFile, mut hits []string) {
	mut st := ShadowState{}
	for sf in files {
		rel := sf.rel
		for idx, c in sf.stripped_lines {
			line_no := idx + 1
			if is_wiring_facade_fn(c) {
				hits << '${rel}:${line_no}: forbidden wiring facade function: ${c}'
			}
			if !st.in_struct {
				if is_struct_start(c) {
					st.in_struct = true
					st.struct_name = extract_struct_name(c)
					st.struct_file = rel
					st.struct_line = line_no
					st.shadow_cnt = 0
					st.shadow_fields = ''
					st.depth = count_byte(c, 123) - count_byte(c, 125)
					if st.depth <= 0 {
						flush_shadow(mut st, mut hits)
					}
				}
			} else {
				fld, ok := shadow_field_decl(c)
				if ok {
					st.shadow_cnt++
					if st.shadow_fields == '' {
						st.shadow_fields = fld
					} else {
						st.shadow_fields = st.shadow_fields + ',' + fld
					}
				}
				st.depth += count_byte(c, 123) - count_byte(c, 125)
				if st.depth <= 0 {
					flush_shadow(mut st, mut hits)
				}
			}
		}
		flush_shadow(mut st, mut hits)
	}
}

fn check_cuda_calls(files []ScannedFile, mut hits []string) {
	for sf in files {
		rel := sf.rel
		for st in sf.stmts {
			segs := split_statements(st.s)
			for seg in segs {
				process_stmt_one(seg, rel, st.line, mut hits)
			}
		}
	}
}

fn check_discarded_density(files []ScannedFile, mut hits []string) {
	for sf in files {
		rel := sf.rel
		mut disc_cnt := 0
		for st in sf.stmts {
			segs := split_statements(st.s)
			for seg in segs {
				ms := mask_strings(seg)
				if starts_with_discarded_density(ms) {
					disc_cnt++
				}
			}
		}
		if disc_cnt >= 8 {
			hits << '${rel}: ${disc_cnt} discarded-call statements (`_ = fn(...)`)'
		}
	}
}

fn check_server_fixtures(files []ScannedFile, mut hits []string) {
	for sf in files {
		rel := sf.rel
		mut is_runtime_srv := false
		if starts_with_str(rel, 'src/server/runtime_') && ends_with_str(rel, '.v') {
			prefix := 'src/server/'
			rest := rel[prefix.len..rel.len]
			is_runtime_srv = !has_substr(rest, '/')
		}
		for idx, c in sf.stripped_lines {
			line_no := idx + 1
			if is_runtime_srv && has_substr(c, 'create_private_temp_dir') {
				hits << '${rel}:${line_no}: forbidden create_private_temp_dir in server runtime file'
			}
			if has_substr(c, '0xCAFEBABE') {
				hits << '${rel}:${line_no}: forbidden sentinel literal 0xCAFEBABE'
			}
			if has_substr(c, "'rt-sess-1'") {
				hits << '${rel}:${line_no}: forbidden sentinel literal rt-sess-1'
			}
			if has_substr(c, "'diagnostic query'") {
				hits << '${rel}:${line_no}: forbidden sentinel literal diagnostic query'
			}
			if has_substr(c, "'diagnostic body'") {
				hits << '${rel}:${line_no}: forbidden sentinel literal diagnostic body'
			}
		}
	}
}

fn is_last_field_decl(c string) (string, bool) {
	start := skip_spaces(c, 0)
	if !starts_with_at(c, start, 'last_') {
		return '', false
	}
	mut i := start + 5
	mut count := 0
	for i < c.len && ((c[i] >= 97 && c[i] <= 122) || (c[i] >= 48 && c[i] <= 57) || c[i] == 95) {
		i++
		count++
	}
	if count == 0 || i >= c.len || !is_space(c[i]) {
		return '', false
	}
	return c[start..i], true
}

fn find_last_field_ref(s string) FieldRef {
	mut i := 0
	n := s.len
	for i < n {
		if s[i] == 46 {
			j := skip_spaces(s, i + 1)
			if starts_with_at(s, j, 'last_') {
				mut k := j + 5
				mut count := 0
				for k < n && ((s[k] >= 97 && s[k] <= 122) || (s[k] >= 48 && s[k] <= 57) || s[k] == 95) {
					k++
					count++
				}
				if count > 0 {
					return FieldRef{
						start: i
						end:   k
					}
				}
			}
		}
		i++
	}
	return FieldRef{
		start: -1
		end:   -1
	}
}

fn strip_all_spaces(s string) string {
	mut out := strings.new_builder(s.len)
	for i in 0 .. s.len {
		if !is_space(s[i]) {
			out.write_u8(s[i])
		}
	}
	return out.str()
}

fn is_assignment_start(after string) bool {
	i := skip_spaces(after, 0)
	if i >= after.len {
		return false
	}
	if after[i] == 61 {
		if i + 1 >= after.len {
			return true
		}
		return after[i + 1] != 61
	}
	if i + 1 < after.len && after[i + 1] == 61 {
		return after[i] == 43 || after[i] == 45 || after[i] == 42 || after[i] == 47
	}
	return false
}

fn check_write_only_fields(files []ScannedFile, mut hits []string) {
	mut declared := map[string]string{}
	mut declared_by_name := map[string][]string{}
	mut assigned := map[string]string{}
	mut reads := map[string]int{}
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
				fld, ok := is_last_field_decl(c)
				if ok {
					skey := '${cur_struct}.${fld}'
					if !(skey in declared) {
						declared[skey] = '${rel}:${line_no}'
						if !(fld in declared_by_name) {
							declared_by_name[fld] = []string{}
						}
						declared_by_name[fld] << skey
					}
					is_decl = true
				}
				depth += count_byte(c, 123) - count_byte(c, 125)
				if depth <= 0 {
					in_struct = false
					cur_struct = ''
				}
			}
			if !is_decl {
				mut rest := mask_strings_keep_interp(c)
				for {
					m := find_last_field_ref(rest)
					if m.start < 0 {
						break
					}
					tok := strip_all_spaces(rest[m.start + 1..m.end])
					after := rest[m.end..rest.len]
					if is_assignment_start(after) {
						if !(tok in assigned) {
							assigned[tok] = '${rel}:${line_no}'
						}
					} else {
						if tok in reads {
							reads[tok] = reads[tok] + 1
						} else {
							reads[tok] = 1
						}
					}
					rest = after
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
		if fld in assigned {
			read_count := if fld in reads { reads[fld] } else { 0 }
			if read_count == 0 {
				assigned_at := assigned[fld]
				hits << '${decl_at}: write-only struct field ${skey} (assigned at ${assigned_at}, 0 reads)'
			} else if declared_by_name[fld].len > 1 {
				// Multiple distinct structs declare the same `last_*` field name.
				// Require at least one read per declaring struct to avoid blind masking.
				if read_count < declared_by_name[fld].len {
					assigned_at := assigned[fld]
					hits << '${decl_at}: ambiguous write-only risk on ${skey} (${declared_by_name[fld].len} structs declare ${fld}, assigned at ${assigned_at}, only ${read_count} total reads)'
				}
			}
		}
	}
}

fn match_dry_run_true(s string) bool {
	n := s.len
	mut i := 0
	for i < n {
		if (i == 0 || !is_ident_char(s[i - 1])) && starts_with_at(s, i, 'dry_run') {
			mut j := i + 7
			j = skip_spaces(s, j)
			if j < n && s[j] == 58 {
				j++
				j = skip_spaces(s, j)
				if starts_with_at(s, j, 'true') {
					k := j + 4
					if k == n || !is_ident_char(s[k]) {
						return true
					}
				}
			}
		}
		i++
	}
	return false
}

fn has_dry_run_call(s string) bool {
	n := s.len
	mut i := 0
	for i < n {
		if (i == 0 || !is_ident_char(s[i - 1])) && starts_with_at(s, i, 'dry_run_') {
			mut j := i + 8
			for j < n && is_ident_char(s[j]) {
				j++
			}
			j = skip_spaces(s, j)
			if j < n && s[j] == 40 {
				return true
			}
		}
		i++
	}
	return false
}

fn is_dry_run_fn_decl(c string) bool {
	pre := match_pub_fn_prefix(c)
	if !pre.ok {
		return false
	}
	mut p := pre.pos
	if p < c.len && c[p] == 40 {
		close_pos := index_from(c, p, ')')
		if close_pos < 0 {
			return false
		}
		q := close_pos + 1
		if q >= c.len || !is_space(c[q]) {
			return false
		}
		p = skip_spaces(c, q)
	}
	if !starts_with_at(c, p, 'dry_run_') {
		return false
	}
	p += 8
	for p < c.len && is_ident_char(c[p]) {
		p++
	}
	p = skip_spaces(c, p)
	return p < c.len && c[p] == 40
}

fn check_dry_run_facade(files []ScannedFile, mut hits []string) {
	for sf in files {
		rel := sf.rel
		is_runtime_pkg := starts_with_str(rel, 'src/server/') || starts_with_str(rel, 'src/scheduler/') || starts_with_str(rel, 'src/model/') || starts_with_str(rel, 'src/diffusion/')
		for idx, c in sf.stripped_lines {
			line_no := idx + 1
			if is_runtime_pkg && match_dry_run_true(c) {
				hits << '${rel}:${line_no}: hardcoded dry_run: true in runtime package'
			}
			pre := match_pub_fn_prefix(c)
			is_fn_decl := pre.ok
			if is_fn_decl {
				if is_dry_run_fn_decl(c) {
					hits << '${rel}:${line_no}: synthetic dry_run_* facade helper definition in prod source: ${c}'
				}
			} else if has_dry_run_call(c) {
				hits << '${rel}:${line_no}: synthetic dry_run_* facade call in prod source: ${c}'
			}
		}
	}
}

fn collect_struct_ptr_fields(files []ScannedFile) map[string]map[string]bool {
	mut out := map[string]map[string]bool{}
	for sf in files {
		mut in_struct := false
		mut depth := 0
		mut sname := ''
		for c in sf.stripped_lines {
			if !in_struct {
				if is_struct_start(c) {
					in_struct = true
					sname = extract_struct_name(c)
					if !(sname in out) {
						out[sname] = map[string]bool{}
					}
					depth = count_byte(c, 123) - count_byte(c, 125)
					if depth <= 0 {
						in_struct = false
					}
				}
			} else {
				trimmed := trim_ws(c)
				if trimmed.len > 0 && !ends_with_str(trimmed, ':') && trimmed != '}' {
					mut i := 0
					for i < trimmed.len && is_ident_char(trimmed[i]) {
						i++
					}
					if i > 0 && i < trimmed.len && is_space(trimmed[i]) {
						fname := trimmed[0..i]
						j := skip_spaces(trimmed, i)
						if j < trimmed.len {
							mut k := j
							for k < trimmed.len && !is_space(trimmed[k]) {
								k++
							}
							ftype := trimmed[j..k]
							if ftype == 'voidptr' || starts_with_str(ftype, '&') {
								out[sname][fname] = true
							}
						}
					}
				}
				depth += count_byte(c, 123) - count_byte(c, 125)
				if depth <= 0 {
					in_struct = false
				}
			}
		}
	}
	return out
}

fn is_dispatch_or_wiring_file(rel string) bool {
	if !ends_with_str(rel, '.v') {
		return false
	}
	return ends_with_str(rel, '_dispatch.v') || has_substr(rel, '_wiring')
}

fn extract_fn_name_from_decl(c string) (string, bool) {
	pre := match_pub_fn_prefix(c)
	if !pre.ok {
		return '', false
	}
	mut pos := pre.pos
	if pos < c.len && c[pos] == 40 {
		p := index_from(c, pos, ')')
		if p < 0 {
			return '', false
		}
		q := p + 1
		if q >= c.len || !is_space(c[q]) {
			return '', false
		}
		pos = skip_spaces(c, q)
	}
	start := pos
	if pos >= c.len || !is_ident_start(c[pos]) {
		return '', false
	}
	pos++
	for pos < c.len && is_ident_char(c[pos]) {
		pos++
	}
	name := c[start..pos]
	pos = skip_spaces(c, pos)
	if pos >= c.len || c[pos] != 40 {
		return '', false
	}
	return name, true
}

fn is_nil_rhs(expr string) bool {
	t := strip_all_spaces(expr)
	return t == '' || t == 'nil' || t == 'unsafe{nil}' || t == '0' || t == 'voidptr(0)'
		|| t == 'voidptr(nil)' || has_substr(t, 'unsafe{nil}')
}

fn looks_like_ptr_assignment(field string, expr string) bool {
	if is_nil_rhs(expr) {
		return false
	}
	if has_substr(expr, '.act.') || has_substr(expr, '.kv_bufs.') || has_substr(expr, '.gdn_bufs.')
		|| has_substr(expr, '.arena.') || has_substr(expr, 'voidptr(')
		|| starts_with_str(trim_ws(expr), 'd_') {
		return true
	}
	return ends_with_str(field, '_buf') || ends_with_str(field, '_ptr')
		|| ends_with_str(field, '_in') || ends_with_str(field, '_out')
		|| ends_with_str(field, '_f16') || ends_with_str(field, '_f32')
		|| ends_with_str(field, '_bf16') || ends_with_str(field, '_i8')
		|| ends_with_str(field, '_u8') || ends_with_str(field, '_i32')
		|| field == 'x' || field == 'y' || field == 'q' || field == 'k' || field == 'v'
		|| field == 'out' || field == 'scratch' || field == 'state'
}

fn count_struct_ptr_assigns(body string, struct_type string, ptr_table map[string]map[string]bool) int {
	has_schema := struct_type in ptr_table && ptr_table[struct_type].len > 0
	mut count := 0
	mut i := 0
	n := body.len
	for i < n {
		for i < n && (is_space(body[i]) || body[i] == 44) {
			i++
		}
		if i >= n || !is_ident_start(body[i]) {
			mut depth := 0
			for i < n {
				ch := body[i]
				if ch == 40 || ch == 123 || ch == 91 {
					depth++
				} else if ch == 41 || ch == 125 || ch == 93 {
					if depth > 0 {
						depth--
					}
				} else if depth == 0 && (ch == 44 || ch == 10) {
					i++
					break
				}
				i++
			}
			continue
		}
		fstart := i
		for i < n && is_ident_char(body[i]) {
			i++
		}
		fname := body[fstart..i]
		i = skip_spaces(body, i)
		if i >= n || body[i] != 58 {
			continue
		}
		i++
		vstart := i
		mut depth := 0
		for i < n {
			ch := body[i]
			if ch == 40 || ch == 123 || ch == 91 {
				depth++
			} else if ch == 41 || ch == 125 || ch == 93 {
				if depth > 0 {
					depth--
				}
			} else if depth == 0 && (ch == 44 || ch == 10) {
				break
			}
			if depth == 0 && is_space(ch) {
				ns := skip_spaces(body, i)
				if ns < n && is_ident_start(body[ns]) {
					mut nk := ns
					for nk < n && is_ident_char(body[nk]) {
						nk++
					}
					nk = skip_spaces(body, nk)
					if nk < n && body[nk] == 58 {
						break
					}
				}
			}
			i++
		}
		val := trim_ws(body[vstart..i])
		if has_schema {
			if fname in ptr_table[struct_type] && !is_nil_rhs(val) {
				count++
			}
		} else if looks_like_ptr_assignment(fname, val) {
			count++
		}
	}
	return count
}

fn check_nil_pointer_dispatch_facade(files []ScannedFile, mut hits []string) {
	ptr_table := collect_struct_ptr_fields(files)
	for sf in files {
		rel := sf.rel
		if !is_dispatch_or_wiring_file(rel) {
			continue
		}
		mut fn_names := []string{len: sf.stripped_lines.len + 1}
		mut fn_lines := []int{len: sf.stripped_lines.len + 1}
		mut cur_fn := ''
		mut cur_fn_line := 0
		mut depth := 0
		for idx, c in sf.stripped_lines {
			line_no := idx + 1
			if depth == 0 {
				name, ok := extract_fn_name_from_decl(c)
				if ok {
					cur_fn = name
					cur_fn_line = line_no
				}
			}
			if cur_fn != '' {
				fn_names[line_no] = cur_fn
				fn_lines[line_no] = cur_fn_line
			}
			depth += count_byte(c, 123) - count_byte(c, 125)
			if depth <= 0 {
				depth = 0
				cur_fn = ''
				cur_fn_line = 0
			}
		}
		mut fn_disc_calls := map[string]int{}
		mut fn_ptr_assigns := map[string]int{}
		mut fn_first_line := map[string]int{}
		for st in sf.stmts {
			segs := split_statements(st.s)
			for seg in segs {
				ms := mask_strings(seg)
				mut i := skip_spaces(ms, 0)
				if i >= ms.len || ms[i] != 95 {
					continue
				}
				i++
				if i < ms.len && is_ident_char(ms[i]) {
					continue
				}
				i = skip_spaces(ms, i)
				if i >= ms.len || ms[i] != 61 {
					continue
				}
				i++
				i = skip_spaces(ms, i)
				if !starts_with_at(ms, i, 'dispatch_') {
					continue
				}
				mut j := i + 9
				for j < ms.len && is_ident_char(ms[j]) {
					j++
				}
				j = skip_spaces(ms, j)
				if j >= ms.len || ms[j] != 40 {
					continue
				}
				mut k := skip_spaces(ms, j + 1)
				if k >= ms.len || !is_ident_start(ms[k]) {
					continue
				}
				tstart := k
				for k < ms.len && is_ident_char(ms[k]) {
					k++
				}
				struct_type := ms[tstart..k]
				k = skip_spaces(ms, k)
				if k >= ms.len || ms[k] != 123 {
					continue
				}
				bstart := k + 1
				mut bd := 1
				mut p := bstart
				for p < ms.len && bd > 0 {
					if ms[p] == 123 {
						bd++
					} else if ms[p] == 125 {
						bd--
					}
					p++
				}
				if bd != 0 {
					continue
				}
				body := seg[bstart..p - 1]
				if struct_type in ptr_table && ptr_table[struct_type].len == 0 {
					continue
				}
				fname := if st.line < fn_names.len && fn_names[st.line] != '' {
					fn_names[st.line]
				} else {
					'<top>'
				}
				fline := if st.line < fn_lines.len && fn_lines[st.line] > 0 {
					fn_lines[st.line]
				} else {
					st.line
				}
				key := '${fname}@${fline}'
				fn_disc_calls[key] = fn_disc_calls[key] + 1
				if !(key in fn_first_line) {
					fn_first_line[key] = st.line
				}
				fn_ptr_assigns[key] = fn_ptr_assigns[key] + count_struct_ptr_assigns(body,
					struct_type, ptr_table)
			}
		}
		for key, dcnt in fn_disc_calls {
			if dcnt > 0 && fn_ptr_assigns[key] == 0 {
				lno := fn_first_line[key]
				hits << '${rel}:${lno}: nil-pointer dispatch facade in ${key} (${dcnt} discarded _ = dispatch_* call(s) with 0 device-pointer assignments)'
			}
		}
	}
}
