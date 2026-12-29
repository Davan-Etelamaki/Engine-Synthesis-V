// test_integrity_scan_checks.v — Checks 2-9 + CLI dispatch for test_integrity_scan.v.
module main

import os

// ---------- Check 2: numerical parity docblocks ----------

fn contains_numerical_parity(content string) bool {
	low := content.to_lower()
	mut pos := index_from(low, 0, 'numerical')
	for pos >= 0 {
		mut i := pos + 9
		if i >= low.len || !is_space(low[i]) {
			pos = index_from(low, pos + 1, 'numerical')
			continue
		}
		for i < low.len && is_space(low[i]) {
			i++
		}
		if starts_with_at(low, i, 'parity') {
			return true
		}
		pos = index_from(low, pos + 1, 'numerical')
	}
	return false
}

fn contains_assert_token(c string) bool {
	mut pos := index_from(c, 0, 'assert')
	for pos >= 0 {
		before_ok := pos == 0 || is_space(c[pos - 1])
		after := pos + 6
		after_ok := after < c.len && (is_space(c[after]) || c[after] == 40)
		if before_ok && after_ok {
			return true
		}
		pos = index_from(c, pos + 1, 'assert')
	}
	return false
}

fn find_comma_quote(s string) int {
	mut pos := index_from(s, 0, ',')
	for pos >= 0 {
		mut i := pos + 1
		for i < s.len && is_space(s[i]) {
			i++
		}
		if i < s.len && (s[i] == 34 || s[i] == 39) {
			return pos
		}
		pos = index_from(s, pos + 1, ',')
	}
	return -1
}

fn parity_extract_cond(c string) string {
	mut cond := c
	tl := trim_left(cond)
	if starts_with_str(tl, 'assert') {
		if tl.len > 6 && is_space(tl[6]) {
			mut i := 6
			for i < tl.len && is_space(tl[i]) {
				i++
			}
			cond = tl[i..tl.len]
		}
	}
	comma := find_comma_quote(cond)
	if comma >= 0 {
		cond = cond[0..comma]
	}
	return trim_right(cond)
}

fn ident_end_at(s string, pos int) int {
	if pos < 0 || pos >= s.len || !is_ident_start(s[pos]) {
		return pos
	}
	mut i := pos + 1
	for i < s.len && is_ident_char(s[i]) {
		i++
	}
	return i
}

fn matches_ok_only(c2 string) bool {
	t := trim_ws(c2)
	if t.len < 4 {
		return false
	}
	dot := t.len - 3
	if t[dot] != 46 || t[dot + 1] != 111 || t[dot + 2] != 107 {
		return false
	}
	name := t[0..dot]
	if name.len == 0 || !is_ident_start(name[0]) {
		return false
	}
	for i := 1; i < name.len; i++ {
		if !is_ident_char(name[i]) {
			return false
		}
	}
	return true
}

fn matches_eq_zero(c2 string) bool {
	t := trim_ws(c2)
	mut eq := -1
	mut i := 0
	for i + 1 < t.len {
		if t[i] == 61 && t[i + 1] == 61 {
			eq = i
			break
		}
		i++
	}
	if eq < 0 {
		return false
	}
	left := trim_right(t[0..eq])
	right := trim_ws(t[eq + 2..t.len])
	if right != '0' {
		return false
	}
	if left.len == 0 || !is_ident_start(left[0]) {
		return false
	}
	for j := 1; j < left.len; j++ {
		if !(is_ident_char(left[j]) || left[j] == 46) {
			return false
		}
	}
	return true
}

fn ends_with_gt_zero(t string) bool {
	mut e := t.len
	for e > 0 && is_space(t[e - 1]) {
		e--
	}
	if e == 0 {
		return false
	}
	mut s := t[0..e]
	// Strip optional `.0+` suffix.
	mut dot := -1
	mut j := s.len - 1
	for j >= 0 {
		if s[j] == 46 {
			dot = j
			break
		}
		j--
	}
	if dot >= 0 && dot + 1 < s.len {
		mut all_zero := true
		for k := dot + 1; k < s.len; k++ {
			if s[k] != 48 {
				all_zero = false
				break
			}
		}
		if all_zero {
			s = s[0..dot]
		}
	}
	if s.len == 0 || s[s.len - 1] != 48 {
		return false
	}
	mut k := s.len - 2
	for k >= 0 && is_space(s[k]) {
		k--
	}
	return k >= 0 && s[k] == 62
}

fn is_simple_gt_zero_term(term string) bool {
	t := trim_ws(term)
	end := ident_end_at(t, 0)
	if end == 0 {
		return false
	}
	mut i := end
	for i < t.len && is_space(t[i]) {
		i++
	}
	if i >= t.len || t[i] != 62 {
		return false
	}
	i++
	for i < t.len && is_space(t[i]) {
		i++
	}
	if i >= t.len || t[i] != 48 {
		return false
	}
	i++
	if i + 1 < t.len && t[i] == 46 {
		i++
		if i >= t.len || t[i] != 48 {
			return false
		}
		for i < t.len && t[i] == 48 {
			i++
		}
	}
	return i == t.len
}

fn has_dot_len_ge_zero(t string) bool {
	needles := ['.len', '.size']
	for needle in needles {
		mut pos := index_from(t, 0, needle)
		for pos >= 0 {
			mut i := pos + needle.len
			for i < t.len && is_space(t[i]) {
				i++
			}
			if i + 1 < t.len && t[i] == 62 && t[i + 1] == 61 {
				i += 2
				for i < t.len && is_space(t[i]) {
					i++
				}
				if i < t.len && t[i] == 48 {
					return true
				}
			}
			pos = index_from(t, pos + 1, needle)
		}
	}
	return false
}

fn has_capacity_ge_zero(t string) bool {
	kws := ['capacity', '_count']
	for kw in kws {
		mut pos := index_from(t, 0, kw)
		for pos >= 0 {
			mut i := pos + kw.len
			for i < t.len && is_space(t[i]) {
				i++
			}
			if i + 1 < t.len && t[i] == 40 && t[i + 1] == 41 {
				i += 2
			}
			for i < t.len && is_space(t[i]) {
				i++
			}
			if i + 1 < t.len && t[i] == 62 && t[i + 1] == 61 {
				i += 2
				for i < t.len && is_space(t[i]) {
					i++
				}
				if i < t.len && t[i] == 48 {
					return true
				}
			}
			pos = index_from(t, pos + 1, kw)
		}
	}
	return false
}

fn has_lt_ident(t string) bool {
	mut pos := index_from(t, 0, '<')
	for pos >= 0 {
		mut i := pos + 1
		if i < t.len && t[i] == 61 {
			i++
		}
		for i < t.len && is_space(t[i]) {
			i++
		}
		if i < t.len {
			c := t[i]
			if is_ident_char(c) || c == 46 || c == 40 || c == 41 {
				return true
			}
		}
		pos = index_from(t, pos + 1, '<')
	}
	return false
}

fn nontrivial_parity_cond(t string) bool {
	if t == 'true' {
		return false
	}
	if matches_ok_only(t) {
		return false
	}
	if has_dot_len_ge_zero(t) || has_capacity_ge_zero(t) {
		return false
	}
	if is_simple_gt_zero_term(t) {
		return false
	}
	return true
}

fn record_parity_dest(line string, mut dests []string) bool {
	mut found := false
	mut pos := index_from(line, 0, 'device_to_host')
	for pos >= 0 {
		mut i := pos + 14
		for i < line.len && is_space(line[i]) {
			i++
		}
		if i < line.len && line[i] == 40 {
			i++
			for i < line.len && is_space(line[i]) {
				i++
			}
			if starts_with_at(line, i, 'mut') && i + 3 < line.len && is_space(line[i + 3]) {
				i += 3
				for i < line.len && is_space(line[i]) {
					i++
				}
			}
			if i < line.len && line[i] == 38 {
				i++
			}
			if i < line.len && is_ident_start(line[i]) {
				mut j := i + 1
				for j < line.len && is_ident_char(line[j]) {
					j++
				}
				d := line[i..j]
				if d !in dests {
					dests << d
				}
				found = true
			}
		}
		pos = index_from(line, pos + 1, 'device_to_host')
	}
	return found
}

fn ident_boundary_contains(s string, d string) bool {
	if d.len == 0 {
		return false
	}
	mut pos := index_from(s, 0, d)
	for pos >= 0 {
		before_ok := pos == 0 || !is_ident_char(s[pos - 1])
		after := pos + d.len
		after_ok := after >= s.len || !is_ident_char(s[after])
		if before_ok && after_ok {
			return true
		}
		pos = index_from(s, pos + 1, d)
	}
	return false
}

fn scan_parity_docblock_no_d2h(root string, mut cache FileCache) []string {
	mut hits := []string{}
	for path in collect_gpu_tests(root, mut cache) {
		content := cache.read(path)
		if !contains_numerical_parity(content) {
			continue
		}
		lines := split_lines(content)
		mut lex := LexState{}
		mut dests := []string{}
		mut d2h := false
		mut used := false
		mut nontrivial := false
		mut in_fn := false
		mut fn_name := ''
		mut fn_line := 0
		mut fn_depth := 0
		mut fn_dests := []string{}
		mut fn_d2h := false
		mut fn_used := false
		mut fn_nontrivial := false
		mut fn_hit_count := 0
		for idx, raw in lines {
			line_no := idx + 1
			c, ms := lex_v_line(raw, mut lex)
			if !in_fn && starts_fn_line(ms) {
				in_fn = true
				fn_line = line_no
				fn_dests = []string{}
				fn_d2h = false
				fn_used = false
				fn_nontrivial = false
				mut nm := trim_left(ms)
				brace := index_from(nm, 0, '{')
				if brace >= 0 {
					nm = trim_right(nm[0..brace])
				}
				fn_name = nm
				fn_depth = 0
			}
			if has_substr(c, 'device_to_host') {
				if record_parity_dest(c, mut dests) {
					d2h = true
				}
				if in_fn && record_parity_dest(c, mut fn_dests) {
					fn_d2h = true
				}
			}
			if contains_assert_token(c) {
				cond := parity_extract_cond(c)
				is_nt := nontrivial_parity_cond(cond)
				if is_nt {
					nontrivial = true
					if in_fn {
						fn_nontrivial = true
					}
				}
				for d in dests {
					if ident_boundary_contains(c, d) {
						used = true
					}
				}
				if in_fn {
					for d in fn_dests {
						if ident_boundary_contains(c, d) {
							fn_used = true
						}
					}
				}
			}
			if in_fn {
				opens := count_byte(ms, 123)
				closes := count_byte(ms, 125)
				fn_depth += opens - closes
				if fn_depth <= 0 && (opens > 0 || closes > 0 || line_no > fn_line) {
					if has_fn_test_indicator(fn_name) && fn_d2h {
						if !fn_used {
							hits << '${path}:${fn_line}: ${fn_name} D2H readback destination never used in an assertion inside the same test function'
							fn_hit_count++
						} else if !fn_nontrivial {
							hits << '${path}:${fn_line}: ${fn_name} has D2H readback without a non-trivial oracle assertion inside the same test function'
							fn_hit_count++
						}
					}
					in_fn = false
				}
			}
		}
		if fn_hit_count == 0 {
			if !d2h {
				hits << '${path}:1: numerical parity docblock without non-comment device_to_host readback'
			} else if !used {
				hits << '${path}:1: numerical parity D2H readback destination never used in an assertion'
			} else if !nontrivial {
				hits << '${path}:1: numerical parity test has no non-trivial oracle assertion alongside D2H'
			}
		}
	}
	return hits
}

// ---------- Check 3: coverage exclusions ----------

fn scan_coverage_exclusions(root string, mut cache FileCache) []string {
	mut hits := []string{}
	mut dirs := []string{}
	names := ['src', 'kernels']
	for name in names {
		p := os.join_path(root, name)
		if os.is_dir(p) {
			dirs << p
		}
	}
	for dir in dirs {
		for path in cache.all_sorted(dir) {
			content := cache.read(path)
			lines := split_lines(content)
			for idx, raw in lines {
				if has_substr(raw, 'GCOV_EXCL') || has_substr(raw, 'LCOV_EXCL') {
					hits << '${path}:${idx + 1}:${raw}'
				}
			}
		}
	}
	return hits
}

// ---------- Check 4: gate swallowed errors ----------

fn has_pipe_true_or_colon(s string) bool {
	mut pos := index_from(s, 0, '||')
	for pos >= 0 {
		mut i := pos + 2
		for i < s.len && is_space(s[i]) {
			i++
		}
		mut matched := false
		if starts_with_at(s, i, 'true') {
			i += 4
			matched = true
		} else if i < s.len && s[i] == 58 {
			i++
			matched = true
		}
		if matched {
			for i < s.len && is_space(s[i]) {
				i++
			}
			if i >= s.len || s[i] == 41 || s[i] == 59 || s[i] == 38 || s[i] == 35 {
				return true
			}
		}
		pos = index_from(s, pos + 1, '||')
	}
	return false
}

fn has_git_subcmd_with_flags(s string, subcmd string) bool {
	mut pos := index_from(s, 0, 'git')
	for pos >= 0 {
		before_ok := pos == 0 || !is_ident_char(s[pos - 1])
		mut i := pos + 3
		if before_ok && i < s.len && is_space(s[i]) {
			for i < s.len && is_space(s[i]) {
				i++
			}
			// Skip optional global git flags (e.g., -C <path>, -c <k=v>, --git-dir=<dir>, --no-pager).
			for i < s.len && s[i] == 45 {
				if starts_with_at(s, i, '-C') || starts_with_at(s, i, '-c') {
					i += 2
					for i < s.len && is_space(s[i]) {
						i++
					}
					// Skip argument token (quoted or unquoted).
					if i < s.len && (s[i] == 34 || s[i] == 39) {
						q := s[i]
						i++
						for i < s.len && s[i] != q {
							i++
						}
						if i < s.len {
							i++
						}
					} else {
						for i < s.len && !is_space(s[i]) {
							i++
						}
					}
				} else {
					for i < s.len && !is_space(s[i]) {
						i++
					}
				}
				for i < s.len && is_space(s[i]) {
					i++
				}
			}
			if starts_with_at(s, i, subcmd) {
				after := i + subcmd.len
				if after >= s.len || !is_ident_char(s[after]) {
					return true
				}
			}
		}
		pos = index_from(s, pos + 1, 'git')
	}
	return false
}

fn has_swallow_tool(s string) bool {
	if has_or_word_pair(s, 'git', 'status') || has_git_subcmd_with_flags(s, 'status')
		|| has_git_subcmd_with_flags(s, 'rev-parse') {
		return true
	}
	kws := ['awk', 'grep', 'egrep', 'fgrep', 'rg', 'xargs']
	return has_any_word(s, kws)
}

fn flush_swallow(acc string, file string, line_no int, mut hits []string) {
	if acc == '' {
		return
	}
	if starts_with_str(trim_left(acc), '#') {
		return
	}
	if has_pipe_true_or_colon(acc) && has_swallow_tool(acc) {
		hits << '${file}:${line_no}: ${trim_left(acc)}'
	}
}

fn scan_gate_swallowed_errors(root string, mut cache FileCache) []string {
	mut hits := []string{}
	scripts_dir := os.join_path(root, 'scripts')
	if !os.is_dir(scripts_dir) {
		return hits
	}
	mut files := []string{}
	for p in cache.all_sorted(scripts_dir) {
		if ends_with_str(p, '.sh') {
			files << p
		}
	}
	for path in files {
		content := cache.read(path)
		lines := split_lines(content)
		mut acc := ''
		mut acc_line := 0
		for idx, raw in lines {
			line_no := idx + 1
			mut line := raw
			if starts_with_str(trim_left(line), '#') {
				continue
			}
			hash := index_from(line, 0, '#')
			if hash >= 0 {
				line = trim_right(line[0..hash])
			}
			trimmed_line := trim_right(line)
			if trimmed_line.len > 0 && trimmed_line[trimmed_line.len - 1] == 92 {
				line = trimmed_line[0..trimmed_line.len - 1]
				if acc == '' {
					acc = line
					acc_line = line_no
				} else {
					acc = acc + ' ' + line
				}
				continue
			}
			if acc == '' {
				acc = line
				acc_line = line_no
			} else {
				acc = acc + ' ' + line
			}
			t := trim_ws(acc)
			if ends_with_str(t, '\\') || ends_with_str(t, '&&') || ends_with_str(t, '||') || ends_with_str(t, '|') {
				continue
			}
			flush_swallow(acc, path, acc_line, mut hits)
			acc = ''
			acc_line = 0
		}
		if acc != '' {
			flush_swallow(acc, path, acc_line, mut hits)
		}
	}
	return hits
}

// ---------- Check 5: qwen4_mtp fallback dims ----------

fn has_else_default_literal(line string) bool {
	mut pos := index_from(line, 0, 'else')
	for pos >= 0 {
		mut i := pos + 4
		for i < line.len && is_space(line[i]) {
			i++
		}
		if i < line.len && line[i] == 123 {
			i++
			for i < line.len && is_space(line[i]) {
				i++
			}
			mut digits := 0
			for i < line.len && is_digit(line[i]) {
				digits++
				i++
			}
			if digits >= 3 && digits <= 6 {
				for i < line.len && is_space(line[i]) {
					i++
				}
				if i < line.len && line[i] == 125 {
					return true
				}
			}
		}
		pos = index_from(line, pos + 1, 'else')
	}
	return false
}

fn has_le_zero_if(line string) bool {
	mut pos := index_from(line, 0, 'if')
	for pos >= 0 {
		before_ok := pos == 0 || !is_ident_char(line[pos - 1])
		after := pos + 2
		if before_ok && after < line.len && is_space(line[after]) {
			mut i := after + 1
			le := index_from(line, i, '<=')
			if le >= 0 {
				mut j := le + 2
				for j < line.len && is_space(line[j]) {
					j++
				}
				if j < line.len && line[j] == 48 {
					j++
					for j < line.len && is_space(line[j]) {
						j++
					}
					if j < line.len && line[j] == 123 {
						return true
					}
				}
			}
		}
		pos = index_from(line, pos + 1, 'if')
	}
	return false
}

fn has_assign_digits(line string) bool {
	mut i := 0
	for i < line.len {
		mut after := -1
		if line[i] == 58 && i + 1 < line.len && line[i + 1] == 61 {
			after = i + 2
		} else if line[i] == 61 {
			after = i + 1
		}
		if after >= 0 {
			mut j := after
			for j < line.len && is_space(line[j]) {
				j++
			}
			mut digits := 0
			for j < line.len && is_digit(line[j]) && digits < 7 {
				digits++
				j++
			}
			if digits >= 3 && digits <= 6 {
				if j >= line.len || (!is_digit(line[j]) && line[j] != 46) {
					return true
				}
			}
		}
		i++
	}
	return false
}

fn scan_qwen4_mtp_fallback_dims(root string, mut cache FileCache) []string {
	mut hits := []string{}
	model_dir := os.join_path(root, 'src/model')
	if !os.is_dir(model_dir) {
		return hits
	}
	mut files := []string{}
	for p in collect_direct_filtered(model_dir, cache) {
		name := os.base(p)
		if starts_with_str(name, 'qwen4_mtp') && ends_with_str(name, '.v') && !ends_with_str(name, '_test.v') {
			files << p
		}
	}
	for path in files {
		content := cache.read(path)
		lines := split_lines(content)
		mut in_le_zero_if := false
		mut if_depth := 0
		mut if_line := 0
		for idx, raw in lines {
			line_no := idx + 1
			trimmed := trim_left(raw)
			if starts_with_str(trimmed, '//') {
				continue
			}
			if has_else_default_literal(raw) {
				hits << '${path}:${line_no}: ${trimmed}'
			}
			if !in_le_zero_if {
				if has_le_zero_if(raw) {
					in_le_zero_if = true
					if_depth = 0
					if_line = line_no
				}
			}
			if in_le_zero_if {
				opens := count_byte(raw, 123)
				closes := count_byte(raw, 125)
				if_depth += opens - closes
				if has_assign_digits(raw) {
					hits << '${path}:${line_no}: ${trimmed}'
				}
				if if_depth <= 0 && (closes > 0 || line_no > if_line) {
					in_le_zero_if = false
					if_depth = 0
					if_line = 0
				}
			}
		}
	}
	return hits
}

// ---------- Check 6: e2e silent file-size skip ----------

fn has_double_bracket_s(s string) bool {
	mut pos := index_from(s, 0, '[[')
	for pos >= 0 {
		mut i := pos + 2
		if i < s.len && is_space(s[i]) {
			for i < s.len && is_space(s[i]) {
				i++
			}
			if starts_with_at(s, i, '-s') && i + 2 < s.len && is_space(s[i + 2]) {
				return true
			}
		}
		pos = index_from(s, pos + 1, '[[')
	}
	return false
}

fn has_or_true(s string) bool {
	mut pos := index_from(s, 0, '||')
	for pos >= 0 {
		mut i := pos + 2
		for i < s.len && is_space(s[i]) {
			i++
		}
		if starts_with_at(s, i, 'true') {
			return true
		}
		pos = index_from(s, pos + 1, '||')
	}
	return false
}

fn scan_e2e_silent_file_size_skip(root string, mut cache FileCache) []string {
	mut hits := []string{}
	path := os.join_path(root, 'scripts/e2e/checks.sh')
	if !os.is_file(path) {
		return hits
	}
	content := cache.read(path)
	lines := split_lines(content)
	mut prev_line := ''
	for idx, raw in lines {
		trimmed := trim_left(raw)
		if trimmed == '' || starts_with_str(trimmed, '#') {
			continue
		}
		if has_double_bracket_s(trimmed) {
			if has_or_true(trimmed) || has_or_true(prev_line) {
				hits << '${path}:${idx + 1}: ${trimmed}'
			}
		}
		prev_line = trimmed
	}
	return hits
}

// ---------- Check 7: cfg_scale > 1 only ----------

fn has_cfg_scale_gt_one(s string) bool {
	mut pos := index_from(s, 0, 'cfg_scale')
	for pos >= 0 {
		mut i := pos + 9
		for i < s.len && is_space(s[i]) {
			i++
		}
		if i < s.len && s[i] == 62 {
			i++
			for i < s.len && is_space(s[i]) {
				i++
			}
			if starts_with_at(s, i, 'f32(') || starts_with_at(s, i, 'f64(') {
				i += 4
			}
			if i < s.len && s[i] == 49 {
				i++
				if i < s.len && s[i] == 46 {
					mut j := i + 1
					if j < s.len && s[j] == 48 {
						for j < s.len && s[j] == 48 {
							j++
						}
						i = j
					}
				}
				if i < s.len && s[i] == 41 {
					i++
				}
				if i >= s.len || (!is_digit(s[i]) && s[i] != 46) {
					return true
				}
			}
		}
		pos = index_from(s, pos + 1, 'cfg_scale')
	}
	return false
}

fn scan_cfg_scale_gt_one_only(root string, mut cache FileCache) []string {
	mut hits := []string{}
	diff_dir := os.join_path(root, 'src/diffusion')
	if !os.is_dir(diff_dir) {
		return hits
	}
	mut files := []string{}
	for p in collect_direct_filtered(diff_dir, cache) {
		name := os.base(p)
		if ends_with_str(name, '.v') && !ends_with_str(name, '_test.v') {
			files << p
		}
	}
	for path in files {
		content := cache.read(path)
		lines := split_lines(content)
		for idx, raw in lines {
			trimmed := trim_left(raw)
			if starts_with_str(trimmed, '//') {
				continue
			}
			if has_cfg_scale_gt_one(raw) {
				hits << '${path}:${idx + 1}: ${trimmed}'
			}
		}
	}
	return hits
}

// ---------- Check 8: tree verify commit readback ----------

fn scan_tree_verify_commit_readback(root string, mut cache FileCache) []string {
	mut hits := []string{}
	src_dir := os.join_path(root, 'src')
	if !os.is_dir(src_dir) {
		return hits
	}
	for path in cache.all_sorted(src_dir) {
		if !ends_with_str(path, '_gpu_test.v') {
			continue
		}
		content := cache.read(path)
		if !has_substr(content, 'commit_tree_verify_state_slot') {
			continue
		}
		if !has_substr(content, 'no GDN commit path available') {
			hits << '${path}:1: calls commit_tree_verify_state_slot without fail-closed \'no GDN commit path available\' check'
		}
		mut readback := false
		for line in split_lines(content) {
			if has_substr(line, 'device_to_host') && has_substr(line, 'base_ssm_state') {
				readback = true
				break
			}
		}
		if !readback {
			hits << '${path}:1: calls commit_tree_verify_state_slot without device_to_host readback referencing base_ssm_state'
		}
	}
	return hits
}

// ---------- Check 9: weak oracles ----------

fn has_fn_test_indicator(fn_name string) bool {
	mut sig := fn_name
	paren := index_from(sig, 0, '(')
	if paren >= 0 {
		sig = sig[0..paren]
	}
	mut pos := index_from(sig, 0, 'test_')
	for pos >= 0 {
		before_ok := pos == 0 || !is_ident_char(sig[pos - 1])
		if before_ok {
			return true
		}
		pos = index_from(sig, pos + 1, 'test_')
	}
	return false
}

fn weak_check_cond(cond string, file string, line_no int, mut hits []string) bool {
	t := trim_ws(cond)
	if t == 'true' {
		hits << '${file}:${line_no}: tautological assertion `assert true`'
		return true
	}
	if (has_dot_len_ge_zero(t) || has_capacity_ge_zero(t)) && !has_lt_ident(t) {
		hits << '${file}:${line_no}: tautological length/count `>= 0` assertion: ${t}'
		return true
	}
	low := t.to_lower()
	if ends_with_gt_zero(t) && (has_substr(low, 'diff') || has_substr(low, 'delta')) {
		terms := split_literal(t, '&&')
		mut all_diff := true
		for term in terms {
			tt := trim_ws(term)
			if !is_simple_gt_zero_term(tt) {
				all_diff = false
				break
			}
			gt := index_from(tt, 0, '>')
			name := trim_right(tt[0..gt])
			low_name := name.to_lower()
			if !(has_substr(low_name, 'diff') || has_substr(low_name, 'delta')) {
				all_diff = false
				break
			}
		}
		if all_diff {
			hits << '${file}:${line_no}: bare diff/delta > 0 oracle with no bound: ${t}'
			return true
		}
	}
	return false
}

struct WeakState {
mut:
	in_fn               bool
	fn_file             string
	fn_line             int
	fn_name             string
	fn_asserts          int
	fn_has_panic        bool
	fn_ok_all           bool
	fn_single_eq0       bool
	fn_line_eq0_flagged bool
	depth               int
}

fn finish_weak_fn(mut st WeakState, mut hits []string) {
	if st.in_fn {
		if has_fn_test_indicator(st.fn_name) {
			if st.fn_asserts == 0 && !st.fn_has_panic {
				hits << '${st.fn_file}:${st.fn_line}: ${st.fn_name} has 0 assertions'
			} else if st.fn_asserts > 0 && st.fn_ok_all {
				hits << '${st.fn_file}:${st.fn_line}: ${st.fn_name} asserts only res.ok/result.ok without behavioral oracle'
			} else if st.fn_asserts == 1 && st.fn_single_eq0 && !st.fn_line_eq0_flagged {
				hits << '${st.fn_file}:${st.fn_line}: ${st.fn_name} has only a success-code `== 0` assertion and no behavioral oracle'
			}
		}
	}
	st.in_fn = false
	st.fn_asserts = 0
	st.fn_has_panic = false
	st.fn_ok_all = true
	st.fn_single_eq0 = false
	st.fn_line_eq0_flagged = false
	st.depth = 0
}

fn is_weak_assert_line(ms string) bool {
	t := trim_left(ms)
	if !starts_with_str(t, 'assert') {
		return false
	}
	return t.len > 6 && is_space(t[6])
}

fn weak_extract_cond(c string) string {
	t := trim_left(c)
	mut cond := c
	if starts_with_str(t, 'assert') && t.len > 6 && is_space(t[6]) {
		mut i := 6
		for i < t.len && is_space(t[i]) {
			i++
		}
		cond = t[i..t.len]
	}
	comma := find_comma_quote(cond)
	if comma >= 0 {
		cond = cond[0..comma]
	}
	return trim_right(cond)
}

fn scan_weak_oracles(root string, mut cache FileCache) []string {
	mut hits := []string{}
	src_dir := os.join_path(root, 'src')
	if !os.is_dir(src_dir) {
		return hits
	}
	mut files := []string{}
	for p in cache.all_sorted(src_dir) {
		if ends_with_str(p, '_test.v') {
			files << p
		}
	}
	for path in files {
		content := cache.read(path)
		lines := split_lines(content)
		mut lex := LexState{}
		mut st := WeakState{}
		for idx, raw in lines {
			line_no := idx + 1
			c, ms := lex_v_line(raw, mut lex)
			if !st.in_fn {
				if starts_fn_line(ms) {
					st.in_fn = true
					st.fn_file = path
					st.fn_line = line_no
					mut fn_name := trim_left(ms)
					brace := index_from(fn_name, 0, '{')
					if brace >= 0 {
						fn_name = trim_right(fn_name[0..brace])
					}
					st.fn_name = fn_name
					st.fn_asserts = 0
					st.fn_has_panic = false
					st.fn_ok_all = true
					st.fn_single_eq0 = false
					st.fn_line_eq0_flagged = false
					st.depth = 0
				} else {
					continue
				}
			}
			if has_substr(ms, 'panic(') {
				st.fn_has_panic = true
			}
			if is_weak_assert_line(ms) {
				cond := weak_extract_cond(c)
				c2 := trim_left(cond)
				st.fn_asserts++
				if !matches_ok_only(c2) {
					st.fn_ok_all = false
				}
				if st.fn_asserts == 1 && matches_eq_zero(c2) {
					st.fn_single_eq0 = true
				}
				if weak_check_cond(c2, path, line_no, mut hits) {
					if st.fn_asserts == 1 && matches_eq_zero(c2) {
						st.fn_line_eq0_flagged = true
					}
				}
			}
			opens := count_byte(ms, 123)
			closes := count_byte(ms, 125)
			st.depth += opens - closes
			if st.depth <= 0 && (opens > 0 || closes > 0 || line_no > st.fn_line) {
				finish_weak_fn(mut st, mut hits)
			}
		}
		finish_weak_fn(mut st, mut hits)
	}
	return hits
}

// ---------- Check 10: `$if cuda` inside non-_gpu_test.v test files ----------

fn scan_cuda_in_non_gpu_test(root string, mut cache FileCache) []string {
	mut hits := []string{}
	src_dir := os.join_path(root, 'src')
	if !os.is_dir(src_dir) {
		return hits
	}
	for path in cache.all_sorted(src_dir) {
		if !ends_with_str(path, '_test.v') {
			continue
		}
		if ends_with_str(path, '_gpu_test.v') || ends_with_str(path, '_gpu_integration_test.v') {
			continue
		}
		content := cache.read(path)
		lines := split_lines(content)
		mut lex := LexState{}
		for idx, raw in lines {
			c, _ := lex_v_line(raw, mut lex)
			if has_substr(c, dollar() + 'if cuda') {
				hits << '${path}:${idx + 1}: `${dollar()}if cuda` in non-_gpu_test.v file (rename to *_gpu_test.v so fast_verify runs it with -d cuda)'
			}
		}
	}
	return hits
}

// ---------- dispatch ----------

fn run_check(check string, root string, mut cache FileCache) []string {
	if check == 'silent-gpu-skips' {
		return scan_silent_gpu_skips(root, mut cache)
	}
	if check == 'parity-docblock-no-d2h' {
		return scan_parity_docblock_no_d2h(root, mut cache)
	}
	if check == 'coverage-exclusions' {
		return scan_coverage_exclusions(root, mut cache)
	}
	if check == 'gate-swallowed-errors' {
		return scan_gate_swallowed_errors(root, mut cache)
	}
	if check == 'qwen4-mtp-fallback-dims' {
		return scan_qwen4_mtp_fallback_dims(root, mut cache)
	}
	if check == 'e2e-silent-file-size-skip' {
		return scan_e2e_silent_file_size_skip(root, mut cache)
	}
	if check == 'cfg-scale-gt-one-only' {
		return scan_cfg_scale_gt_one_only(root, mut cache)
	}
	if check == 'tree-verify-commit-readback' {
		return scan_tree_verify_commit_readback(root, mut cache)
	}
	if check == 'weak-oracles' {
		return scan_weak_oracles(root, mut cache)
	}
	if check == 'cuda-in-non-gpu-test' {
		return scan_cuda_in_non_gpu_test(root, mut cache)
	}
	eprintln('[test_integrity_gate] ERROR: unknown check: ${check}')
	exit(2)
}

fn emit_hits(hits []string) {
	for h in hits {
		println(h)
	}
}

fn emit_prefixed(prefix string, hits []string) {
	for h in hits {
		println(prefix + h)
	}
}

fn main() {
	mut root := ''
	mut check := ''
	mut all := false
	mut i := 0
	for i < os.args.len {
		arg := os.args[i]
		if arg == '--root' {
			if i + 1 >= os.args.len {
				eprintln('FATAL: --root requires a directory path')
				exit(2)
			}
			root = os.args[i + 1]
			i += 2
			continue
		}
		if arg == '--check' {
			if i + 1 >= os.args.len {
				eprintln('FATAL: --check requires a check name')
				exit(2)
			}
			check = os.args[i + 1]
			i += 2
			continue
		}
		if arg == '--all' {
			all = true
			i++
			continue
		}
		if i == 0 {
			i++
			continue
		}
		eprintln('Unknown argument: ${arg}')
		exit(2)
	}
	if root == '' {
		eprintln('FATAL: --root is required')
		exit(2)
	}
	if !os.is_dir(root) {
		eprintln('[test_integrity_gate] ERROR: root does not exist: ${root}')
		exit(2)
	}
	if !all && check == '' {
		eprintln('FATAL: --check is required (or use --all)')
		exit(2)
	}
	mut cache := FileCache{}
	cache.init_tracked(root)
	if all {
		emit_prefixed('CHECK1:', scan_silent_gpu_skips(root, mut cache))
		emit_prefixed('CHECK2:', scan_parity_docblock_no_d2h(root, mut cache))
		emit_prefixed('CHECK3:', scan_coverage_exclusions(root, mut cache))
		emit_prefixed('CHECK4:', scan_gate_swallowed_errors(root, mut cache))
		emit_prefixed('CHECK5:', scan_qwen4_mtp_fallback_dims(root, mut cache))
		emit_prefixed('CHECK6:', scan_e2e_silent_file_size_skip(root, mut cache))
		emit_prefixed('CHECK7:', scan_cfg_scale_gt_one_only(root, mut cache))
		emit_prefixed('CHECK8:', scan_tree_verify_commit_readback(root, mut cache))
		emit_prefixed('CHECK9:', scan_weak_oracles(root, mut cache))
		return
	}
	emit_hits(run_check(check, root, mut cache))
}
