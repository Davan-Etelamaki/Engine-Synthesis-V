module main

import os
import strings

struct ScanState {
mut:
	in_block bool
	in_sq    bool
	in_dq    bool
	in_bt    bool
}

fn read_text(path string) string {
	return os.read_file(path) or {
		eprintln('escape_rca_scan: cannot read file: ${path}')
		panic('escape_rca_scan read failed')
	}
}

fn starts_with_at(s string, at int, sub string) bool {
	if at < 0 || at + sub.len > s.len {
		return false
	}
	mut i := 0
	for i < sub.len {
		if s[at + i] != sub[i] {
			return false
		}
		i++
	}
	return true
}

fn starts_with_str(s string, sub string) bool {
	return starts_with_at(s, 0, sub)
}

fn ends_with_str(s string, suffix string) bool {
	if suffix.len > s.len {
		return false
	}
	return s[s.len - suffix.len..s.len] == suffix
}

fn index_from(s string, from int, sub string) int {
	if sub.len == 0 {
		return from
	}
	if from < 0 || from + sub.len > s.len {
		return -1
	}
	return s.index_after_(sub, from)
}

fn has_substr(s string, sub string) bool {
	return index_from(s, 0, sub) >= 0
}

fn is_space(c u8) bool {
	return c == 32 || c == 9 || c == 10 || c == 13 || c == 11 || c == 12
}

fn is_blank(c u8) bool {
	return c == 32 || c == 9
}

fn is_ident_char(c u8) bool {
	return (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || (c >= 48 && c <= 57) || c == 95
}

fn is_id_char(c u8) bool {
	return is_ident_char(c) || c == 45
}

fn is_alpha(c u8) bool {
	return (c >= 65 && c <= 90) || (c >= 97 && c <= 122)
}

fn is_js_ident_char(c u8) bool {
	return is_ident_char(c) || c == 36
}

fn regex_prefix_keyword(word string) bool {
	return word == 'return' || word == 'typeof' || word == 'instanceof' || word == 'in' || word == 'of' || word == 'new' || word == 'delete' || word == 'void' || word == 'throw' || word == 'case' || word == 'do' || word == 'else' || word == 'yield' || word == 'await' || word == 'export' || word == 'default'
}

fn regex_allowed_before(line string, at int, fallback bool) bool {
	mut j := at - 1
	for j >= 0 && is_space(line[j]) {
		j--
	}
	if j < 0 {
		return fallback
	}
	c := line[j]
	if c == 47 {
		return false
	}
	if is_js_ident_char(c) {
		mut start := j
		for start > 0 && is_js_ident_char(line[start - 1]) {
			start--
		}
		return regex_prefix_keyword(line[start..j + 1])
	}
	if c >= 48 && c <= 57 {
		return false
	}
	if c == 41 || c == 93 || c == 46 || c == 34 || c == 39 || c == 96 {
		return false
	}
	if (c == 43 || c == 45) && j > 0 && line[j - 1] == c {
		return false
	}
	return true
}

fn regex_literal_end(s string, start int) int {
	n := s.len
	mut i := start + 1
	mut in_class := false
	for i < n {
		c := s[i]
		if c == 10 || c == 13 {
			return -1
		}
		if c == 92 {
			if i + 1 >= n {
				return -1
			}
			i += 2
			continue
		}
		if in_class {
			if c == 93 {
				in_class = false
			}
			i++
			continue
		}
		if c == 91 {
			in_class = true
			i++
			continue
		}
		if c == 47 {
			i++
			for i < n && is_alpha(s[i]) {
				i++
			}
			return i
		}
		i++
	}
	return -1
}

fn split_lines(content string) []string {
	mut lines := []string{}
	if content.len == 0 {
		return lines
	}
	mut start := 0
	mut i := 0
	for i < content.len {
		if content[i] == 10 {
			lines << content[start..i]
			start = i + 1
		}
		i++
	}
	if start < content.len {
		lines << content[start..content.len]
	}
	return lines
}

fn strip_cr_end(line string) string {
	if line.len > 0 && line[line.len - 1] == 13 {
		return line[0..line.len - 1]
	}
	return line
}

fn is_js_path(path string) bool {
	low := path.to_lower()
	return ends_with_str(low, '.js') || ends_with_str(low, '.mjs') || ends_with_str(low, '.cjs')
}

fn strip_c_file(path string) string {
	is_js := is_js_path(path)
	content := read_text(path)
	lines := split_lines(content)
	mut out := strings.new_builder(content.len)
	mut st := ScanState{}
	mut regex_ok := true
	for raw in lines {
		line := strip_cr_end(raw)
		mut i := 0
		n := line.len
		for i < n {
			c := line[i]
			nc := if i + 1 < n { line[i + 1] } else { u8(0) }
			if st.in_block {
				if c == 42 && nc == 47 {
					st.in_block = false
					i += 2
					continue
				}
				i++
				continue
			}
			if st.in_sq {
				out.write_u8(c)
				if c == 92 && i + 1 < n {
					i++
					out.write_u8(line[i])
				} else if c == 39 {
					st.in_sq = false
					regex_ok = false
				}
				i++
				continue
			}
			if st.in_dq {
				out.write_u8(c)
				if c == 92 && i + 1 < n {
					i++
					out.write_u8(line[i])
				} else if c == 34 {
					st.in_dq = false
					regex_ok = false
				}
				i++
				continue
			}
			if st.in_bt {
				out.write_u8(c)
				if c == 92 && i + 1 < n {
					i++
					out.write_u8(line[i])
				} else if c == 96 {
					st.in_bt = false
					regex_ok = false
				}
				i++
				continue
			}
			if c == 47 && nc == 47 {
				break
			}
			if c == 47 && nc == 42 {
				st.in_block = true
				i += 2
				continue
			}
			if is_js && c == 47 {
				if regex_allowed_before(line, i, regex_ok) {
					end := regex_literal_end(line, i)
					if end > 0 {
						out.write_string(line[i..end])
						i = end
						regex_ok = false
						continue
					}
				}
				regex_ok = true
				out.write_u8(c)
				i++
				continue
			}
			if is_js && is_js_ident_char(c) {
				mut e := i + 1
				for e < n && is_js_ident_char(line[e]) {
					e++
				}
				word := line[i..e]
				regex_ok = regex_prefix_keyword(word)
				out.write_string(word)
				i = e
				continue
			}
			if is_js {
				if c == 41 || c == 93 || c == 46 {
					regex_ok = false
				} else if c == 43 || c == 45 {
					if nc == c {
						out.write_string(line[i..i + 2])
						i += 2
						regex_ok = false
						continue
					}
					regex_ok = true
				} else if !is_space(c) {
					regex_ok = true
				}
			}
			if c == 39 {
				st.in_sq = true
			}
			if c == 34 {
				st.in_dq = true
			}
			if c == 96 {
				st.in_bt = true
			}
			out.write_u8(c)
			i++
		}
		out.write_u8(10)
	}
	return out.str()
}

fn strip_html_file(path string) string {
	content := read_text(path)
	lines := split_lines(content)
	mut out := strings.new_builder(content.len)
	mut in_cmt := false
	for raw in lines {
		line := strip_cr_end(raw)
		mut rest := line
		for rest.len > 0 {
			if in_cmt {
				idx := index_from(rest, 0, '-->')
				if idx < 0 {
					rest = ''
				} else {
					rest = rest[idx + 3..rest.len]
					in_cmt = false
				}
			} else {
				idx := index_from(rest, 0, '<!--')
				if idx < 0 {
					out.write_string(rest)
					rest = ''
				} else {
					out.write_string(rest[0..idx])
					rest = rest[idx + 4..rest.len]
					in_cmt = true
				}
			}
		}
		out.write_u8(10)
	}
	return out.str()
}

fn strip_hash_comments_file(path string) string {
	content := read_text(path)
	lines := split_lines(content)
	mut out := strings.new_builder(content.len)
	for raw in lines {
		line := strip_cr_end(raw)
		mut i := 0
		for i < line.len && is_blank(line[i]) {
			i++
		}
		if i < line.len && line[i] == 35 {
			continue
		}
		out.write_string(line)
		out.write_u8(10)
	}
	return out.str()
}

fn fn_start_line(line string, target string) bool {
	n := line.len
	mut i := 0
	for i < n {
		is_kw := starts_with_at(line, i, 'function') || starts_with_at(line, i, 'fn')
		if (i == 0 || !is_ident_char(line[i - 1])) && is_kw {
			mut j := i
			if starts_with_at(line, j, 'function') {
				j += 8
			} else {
				j += 2
			}
			if j >= n || !is_blank(line[j]) {
				i++
				continue
			}
			for j < n && is_blank(line[j]) {
				j++
			}
			if j < n && line[j] == 40 {
				close_pos := index_from(line, j, ')')
				if close_pos < 0 {
					i++
					continue
				}
				j = close_pos + 1
				if j >= n || !is_blank(line[j]) {
					i++
					continue
				}
				for j < n && is_blank(line[j]) {
					j++
				}
			}
			if starts_with_at(line, j, target) {
				mut k := j + target.len
				for k < n && is_blank(line[k]) {
					k++
				}
				if k < n && line[k] == 40 {
					return true
				}
			}
		}
		i++
	}
	return false
}

fn extract_fn(content string, target string, is_js bool) string {
	lines := split_lines(content)
	mut out := strings.new_builder(content.len)
	mut started := false
	mut in_sq := false
	mut in_dq := false
	mut in_bt := false
	mut regex_ok := true
	mut depth := 0
	mut opened := false
	mut found := false
	for raw in lines {
		line := raw
		if !started {
			if !fn_start_line(line, target) {
				continue
			}
			started = true
		}
		n := line.len
		mut i := 0
		for i < n {
			c := line[i]
			if in_sq {
				if c == 92 && i + 1 < n {
					i += 2
					continue
				}
				if c == 39 {
					in_sq = false
					regex_ok = false
				}
				i++
				continue
			}
			if in_dq {
				if c == 92 && i + 1 < n {
					i += 2
					continue
				}
				if c == 34 {
					in_dq = false
					regex_ok = false
				}
				i++
				continue
			}
			if in_bt {
				if c == 92 && i + 1 < n {
					i += 2
					continue
				}
				if c == 96 {
					in_bt = false
					regex_ok = false
				}
				i++
				continue
			}
			if is_js && c == 47 {
				if regex_allowed_before(line, i, regex_ok) {
					end := regex_literal_end(line, i)
					if end > 0 {
						i = end
						regex_ok = false
						continue
					}
				}
				regex_ok = true
				i++
				continue
			}
			if is_js && is_js_ident_char(c) {
				mut e := i + 1
				for e < n && is_js_ident_char(line[e]) {
					e++
				}
				regex_ok = regex_prefix_keyword(line[i..e])
				i = e
				continue
			}
			if c == 39 {
				in_sq = true
				i++
				continue
			}
			if c == 34 {
				in_dq = true
				i++
				continue
			}
			if c == 96 {
				in_bt = true
				i++
				continue
			}
			if is_js {
				if c == 41 || c == 93 || c == 46 {
					regex_ok = false
				} else if c == 43 || c == 45 {
					if i + 1 < n && line[i + 1] == c {
						regex_ok = false
						i += 2
						continue
					}
					regex_ok = true
				} else if !is_space(c) {
					regex_ok = true
				}
			}
			if c == 123 {
				depth++
				opened = true
			} else if c == 125 && opened {
				depth--
			}
			i++
		}
		out.write_string(line)
		out.write_u8(10)
		if opened && depth == 0 {
			found = true
			break
		}
	}
	if !found {
		exit(1)
	}
	return out.str()
}

fn arm_start_line(line string, key string) bool {
	needle := "'" + key + "'"
	n := line.len
	mut i := 0
	limit := n - needle.len
	for i <= limit {
		if starts_with_at(line, i, needle) {
			mut j := i + needle.len
			for j < n && is_blank(line[j]) {
				j++
			}
			if j < n && line[j] == 123 {
				return true
			}
		}
		i++
	}
	return false
}

fn extract_arm(content string, key string) string {
	lines := split_lines(content)
	mut out := strings.new_builder(content.len)
	mut started := false
	mut depth := 0
	mut opened := false
	mut found := false
	for line in lines {
		if !started {
			if !arm_start_line(line, key) {
				continue
			}
			started = true
		}
		for i in 0 .. line.len {
			c := line[i]
			if c == 123 {
				depth++
				opened = true
			} else if c == 125 && opened {
				depth--
			}
		}
		out.write_string(line)
		out.write_u8(10)
		if opened && depth == 0 {
			found = true
			break
		}
	}
	if !found {
		exit(1)
	}
	return out.str()
}

fn line_has_const_assign(line string, name string) bool {
	needle := 'const'
	n := line.len
	mut i := 0
	for i + needle.len <= n {
		if starts_with_at(line, i, needle) {
			j := i + needle.len
			if j < n && is_blank(line[j]) {
				mut k := j
				for k < n && is_blank(line[k]) {
					k++
				}
				if starts_with_at(line, k, name) {
					mut m := k + name.len
					for m < n && is_blank(line[m]) {
						m++
					}
					if m < n && line[m] == 61 {
						return true
					}
				}
			}
		}
		i++
	}
	return false
}

fn slice_window(lines []string, start_line int, after int) string {
	mut out := strings.new_builder(256)
	if start_line < 0 || start_line >= lines.len {
		return ''
	}
	mut end := start_line + after + 1
	if end > lines.len {
		end = lines.len
	}
	for i in start_line .. end {
		out.write_string(lines[i])
		out.write_u8(10)
	}
	return out.str()
}

fn find_literal_line(lines []string, needle string) int {
	for i in 0 .. lines.len {
		if has_substr(lines[i], needle) {
			return i
		}
	}
	return -1
}

fn find_const_line(lines []string, name string) int {
	for i in 0 .. lines.len {
		if line_has_const_assign(lines[i], name) {
			return i
		}
	}
	return -1
}

fn window_literal(content string, needle string, after int) string {
	lines := split_lines(content)
	return slice_window(lines, find_literal_line(lines, needle), after)
}

fn window_rev_retry(content string, after int) string {
	lines := split_lines(content)
	mut start := -1
	for i in 0 .. lines.len {
		if line_has_rev_retry(lines[i]) {
			start = i
			break
		}
	}
	return slice_window(lines, start, after)
}

fn window_const(content string, name string, after int) string {
	lines := split_lines(content)
	return slice_window(lines, find_const_line(lines, name), after)
}

fn const_list(content string, name string, end_marker string) string {
	lines := split_lines(content)
	start := find_const_line(lines, name)
	if start < 0 {
		return ''
	}
	mut out := strings.new_builder(256)
	for i in start .. lines.len {
		out.write_string(lines[i])
		out.write_u8(10)
		if has_substr(lines[i], end_marker) {
			break
		}
	}
	return out.str()
}

fn line_has_rev_retry(line string) bool {
	needle := 'rev.strict_retry'
	n := line.len
	mut i := 0
	for i + needle.len <= n {
		if starts_with_at(line, i, needle) {
			mut j := i - 1
			mut blanks := 0
			for j >= 0 && is_blank(line[j]) {
				blanks++
				j--
			}
			if blanks >= 1 && j >= 1 && line[j] == 102 && line[j - 1] == 105 {
				return true
			}
		}
		i++
	}
	return false
}

fn line_has_capture_layer(line string) bool {
	needle := 'capture_layer'
	n := line.len
	mut i := 0
	for i + needle.len <= n {
		if starts_with_at(line, i, needle) {
			mut j := i - 1
			mut blanks := 0
			for j >= 0 && is_blank(line[j]) {
				blanks++
				j--
			}
			if blanks >= 1 && j >= 1 && line[j] == 102 && line[j - 1] == 105 {
				mut k := i + needle.len
				for k < n && is_blank(line[k]) {
					k++
				}
				if k + 1 < n && line[k] == 38 && line[k + 1] == 38 {
					k += 2
					for k < n && is_blank(line[k]) {
						k++
					}
					if starts_with_at(line, k, '!use_penultimate') {
						return true
					}
				}
			}
		}
		i++
	}
	return false
}

fn capture_layer_ok(content string) bool {
	lines := split_lines(content)
	mut started := false
	mut seen := 0
	for line in lines {
		if !started {
			if !line_has_capture_layer(line) {
				continue
			}
			started = true
		}
		seen++
		if has_substr(line, 'diff_layernorm_bf16') {
			return true
		}
		if seen > 5 {
			return false
		}
	}
	return false
}

fn launch_engine_ok(content string) string {
	lines := split_lines(content)
	mut out := strings.new_builder(256)
	mut started := false
	for line in lines {
		if !started {
			if !starts_with_str(line, 'launch_engine') {
				continue
			}
			mut j := 'launch_engine'.len
			for j < line.len && is_blank(line[j]) {
				j++
			}
			if j + 1 >= line.len || line[j] != 40 || line[j + 1] != 41 {
				continue
			}
			started = true
		}
		out.write_string(line)
		out.write_u8(10)
		if line.len > 0 && line[0] == 125 {
			break
		}
	}
	return out.str()
}

fn count_lines(path string) int {
	content := read_text(path)
	mut n := 0
	for i in 0 .. content.len {
		if content[i] == 10 {
			n++
		}
	}
	return n
}

fn walk_sh(dir string, mut out []string) {
	entries := os.ls(dir) or { return }
	for name in entries {
		if name == '.' || name == '..' {
			continue
		}
		p := os.join_path(dir, name)
		if os.is_dir(p) {
			walk_sh(p, mut out)
		} else if os.is_file(p) && ends_with_str(name, '.sh') {
			out << p
		}
	}
}

fn list_sh_files(dir string) []string {
	mut out := []string{}
	if !os.is_dir(dir) {
		return out
	}
	walk_sh(dir, mut out)
	out.sort()
	return out
}

fn dom_ids(content string) []string {
	mut seen := map[string]bool{}
	mut out := []string{}
	n := content.len
	mut i := 0
	for i < n {
		mut name_len := 0
		if starts_with_at(content, i, 'getElementById') {
			name_len = 15
		} else if starts_with_at(content, i, 'clickBtn') {
			name_len = 8
		} else if starts_with_at(content, i, 'setVal') {
			name_len = 6
		}
		if name_len == 0 {
			i++
			continue
		}
		mut j := i + name_len
		if j >= n || content[j] != 40 {
			i++
			continue
		}
		j++
		for j < n && is_space(content[j]) {
			j++
		}
		if j >= n || (content[j] != 39 && content[j] != 34) {
			i++
			continue
		}
		quote := content[j]
		j++
		start := j
		for j < n && is_id_char(content[j]) {
			j++
		}
		if j > start && j < n && (content[j] == 39 || content[j] == 34 || content[j] == quote) {
			id := content[start..j]
			if id !in seen {
				seen[id] = true
				out << id
			}
			i = j + 1
			continue
		}
		i++
	}
	out.sort()
	return out
}

fn main() {
	if os.args.len < 2 {
		eprintln('usage: escape_rca_scan <subcommand> ...')
		exit(2)
	}
	cmd := os.args[1]
	if cmd == 'strip-c' && os.args.len >= 3 {
		print(strip_c_file(os.args[2]))
		return
	}
	if cmd == 'strip-html' && os.args.len >= 3 {
		print(strip_html_file(os.args[2]))
		return
	}
	if cmd == 'strip-hash-comments' && os.args.len >= 3 {
		print(strip_hash_comments_file(os.args[2]))
		return
	}
	if cmd == 'extract-fn' && os.args.len >= 4 {
		path := os.args[3]
		print(extract_fn(strip_c_file(path), os.args[2], is_js_path(path)))
		return
	}
	if cmd == 'extract-arm' && os.args.len >= 4 {
		print(extract_arm(strip_c_file(os.args[3]), os.args[2]))
		return
	}
	if cmd == 'window-c' && os.args.len >= 5 {
		after := os.args[3].int()
		print(window_literal(strip_c_file(os.args[4]), os.args[2], after))
		return
	}
	if cmd == 'window-rev-retry-c' && os.args.len >= 4 {
		after := os.args[2].int()
		print(window_rev_retry(strip_c_file(os.args[3]), after))
		return
	}
	if cmd == 'window-const-c' && os.args.len >= 5 {
		after := os.args[3].int()
		print(window_const(strip_c_file(os.args[4]), os.args[2], after))
		return
	}
	if cmd == 'const-list-c' && os.args.len >= 5 {
		print(const_list(strip_c_file(os.args[4]), os.args[2], os.args[3]))
		return
	}
	if cmd == 'capture-layer-check' && os.args.len >= 3 {
		if capture_layer_ok(strip_c_file(os.args[2])) {
			exit(0)
		}
		exit(1)
	}
	if cmd == 'launch-engine' && os.args.len >= 3 {
		print(launch_engine_ok(read_text(os.args[2])))
		return
	}
	if cmd == 'line-count' && os.args.len >= 3 {
		println(count_lines(os.args[2]))
		return
	}
	if cmd == 'list-sh-files' && os.args.len >= 3 {
		for p in list_sh_files(os.args[2]) {
			println(p)
		}
		return
	}
	if cmd == 'dom-ids-fn' && os.args.len >= 4 {
		path := os.args[3]
		for id in dom_ids(extract_fn(strip_c_file(path), os.args[2], is_js_path(path))) {
			println(id)
		}
		return
	}
	eprintln('escape_rca_scan: invalid arguments for ${cmd}')
	exit(2)
}
