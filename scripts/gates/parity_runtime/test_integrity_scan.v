// test_integrity_scan.v — Compiled single-pass scanner for scripts/gates/parity_runtime/test_integrity_gate.sh.
// Implements all Rule 49 test-integrity checks with byte-level scanning and no shell text utilities.
module main

import os
import strings

struct FileCache {
mut:
	root      string
	has_git   bool
	tracked   map[string]bool
	data      map[string]string
	dir_files map[string][]string
}

fn (mut c FileCache) init_tracked(root string) {
	c.root = root
	c.has_git = os.exists(os.join_path(root, '.git'))
	c.tracked = map[string]bool{}
	if !c.has_git {
		return
	}
	res := os.exec(['git', '-C', root, 'ls-files'])
	if res.exit_code != 0 {
		// Fail closed: if git listing fails, do not exclude any bundle test name.
		c.has_git = false
		return
	}
	for line in split_lines(res.output) {
		if line.len > 0 {
			c.tracked[line] = true
		}
	}
}

fn (c &FileCache) rel_path(full_path string) string {
	prefix := c.root + '/'
	if starts_with_str(full_path, prefix) {
		return full_path[prefix.len..full_path.len]
	}
	return full_path
}

fn (c &FileCache) should_skip_bundle(full_path string, name string) bool {
	if !is_transient_bundle_test_name(name) {
		return false
	}
	// Never hide checked-in files or non-git fixture files; exclude only untracked scratch bundles.
	if !c.has_git {
		return false
	}
	rel := c.rel_path(full_path)
	return !(rel in c.tracked)
}

fn (mut c FileCache) read(path string) string {
	if path in c.data {
		return c.data[path]
	}
	content := os.read_file(path) or {
		eprintln('[test_integrity_gate] ERROR: cannot read file: ${path}')
		exit(2)
	}
	c.data[path] = content
	return content
}

fn (mut c FileCache) all_sorted(dir string) []string {
	if dir in c.dir_files {
		return c.dir_files[dir]
	}
	mut files := []string{}
	if os.is_dir(dir) {
		walk_all_filtered(dir, c, mut files)
		files.sort()
	}
	c.dir_files[dir] = files
	return files
}

struct LexState {
mut:
	in_block  bool
	in_str    bool
	str_quote u8
	str_raw   bool
}

fn is_space(c u8) bool {
	return c == 32 || c == 9 || c == 10 || c == 13 || c == 11 || c == 12
}

fn is_digit(c u8) bool {
	return c >= 48 && c <= 57
}

fn is_ident_start(c u8) bool {
	return (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c == 95
}

fn is_ident_char(c u8) bool {
	return is_ident_start(c) || is_digit(c)
}

fn is_quote_v(c u8) bool {
	return c == 34 || c == 39
}

fn starts_with_at(s string, pos int, prefix string) bool {
	if pos < 0 || pos + prefix.len > s.len {
		return false
	}
	mut i := 0
	for i < prefix.len {
		if s[pos + i] != prefix[i] {
			return false
		}
		i++
	}
	return true
}

fn starts_with_str(s string, prefix string) bool {
	return starts_with_at(s, 0, prefix)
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

fn trim_left(s string) string {
	mut i := 0
	for i < s.len && is_space(s[i]) {
		i++
	}
	return s[i..s.len]
}

fn trim_right(s string) string {
	mut e := s.len
	for e > 0 && is_space(s[e - 1]) {
		e--
	}
	return s[0..e]
}

fn trim_ws(s string) string {
	return trim_right(trim_left(s))
}

fn count_byte(s string, target u8) int {
	mut n := 0
	for i in 0 .. s.len {
		if s[i] == target {
			n++
		}
	}
	return n
}

fn has_word(s string, word string) bool {
	if word.len == 0 {
		return false
	}
	mut pos := index_from(s, 0, word)
	for pos >= 0 {
		before_ok := pos == 0 || !is_ident_char(s[pos - 1])
		after := pos + word.len
		after_ok := after >= s.len || !is_ident_char(s[after])
		if before_ok && after_ok {
			return true
		}
		pos = index_from(s, pos + 1, word)
	}
	return false
}

fn has_any_word(s string, words []string) bool {
	for w in words {
		if has_word(s, w) {
			return true
		}
	}
	return false
}

fn has_any_substr(s string, words []string) bool {
	for w in words {
		if has_substr(s, w) {
			return true
		}
	}
	return false
}

fn dollar() string {
	return [u8(36)].bytestr()
}

fn split_literal(s string, sep string) []string {
	mut out := []string{}
	if sep.len == 0 {
		out << s
		return out
	}
	mut start := 0
	mut pos := index_from(s, 0, sep)
	for pos >= 0 {
		out << s[start..pos]
		start = pos + sep.len
		pos = index_from(s, start, sep)
	}
	out << s[start..s.len]
	return out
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
			mut line := content[start..i]
			if line.len > 0 && line[line.len - 1] == 13 {
				line = line[0..line.len - 1]
			}
			lines << line
			start = i + 1
		}
		i++
	}
	if start < content.len {
		mut line := content[start..content.len]
		if line.len > 0 && line[line.len - 1] == 13 {
			line = line[0..line.len - 1]
		}
		lines << line
	}
	return lines
}

fn is_transient_bundle_test_name(name string) bool {
	if !ends_with_str(name, '_test.v') {
		return false
	}
	return starts_with_str(name, '_es_bundle_') || starts_with_str(name, '_es_vcov_bundle_')
		|| starts_with_str(name, '_es_gpu_bundle_')
}

fn walk_all_filtered(dir string, c &FileCache, mut out []string) {
	entries := os.ls(dir) or { return }
	for name in entries {
		if name == '.' || name == '..' {
			continue
		}
		p := os.join_path(dir, name)
		if c.should_skip_bundle(p, name) {
			continue
		}
		if os.is_dir(p) {
			walk_all_filtered(p, c, mut out)
		} else if os.is_file(p) {
			out << p
		}
	}
}

fn collect_direct_filtered(dir string, c &FileCache) []string {
	mut files := []string{}
	if !os.is_dir(dir) {
		return files
	}
	entries := os.ls(dir) or { return files }
	for name in entries {
		if name == '.' || name == '..' {
			continue
		}
		p := os.join_path(dir, name)
		if c.should_skip_bundle(p, name) {
			continue
		}
		if os.is_file(p) {
			files << p
		}
	}
	files.sort()
	return files
}

fn collect_gpu_tests(root string, mut cache FileCache) []string {
	mut out := []string{}
	for p in cache.all_sorted(os.join_path(root, 'src')) {
		if ends_with_str(p, '_gpu_test.v') || ends_with_str(p, '_gpu_integration_test.v') {
			out << p
		}
	}
	return out
}

fn collect_cu_tests(root string, mut cache FileCache) []string {
	mut out := []string{}
	for p in cache.all_sorted(os.join_path(root, 'tests/cuda')) {
		if ends_with_str(p, '.cu') {
			out << p
		}
	}
	return out
}

fn strip_comments_raw(line string, mut st LexState) string {
	mut out := strings.new_builder(line.len)
	mut i := 0
	n := line.len
	for i < n {
		if st.in_block {
			if i + 1 < n && line[i] == 42 && line[i + 1] == 47 {
				st.in_block = false
				i += 2
				continue
			}
			i++
			continue
		}
		if i + 1 < n && line[i] == 47 && line[i + 1] == 47 {
			break
		}
		if i + 1 < n && line[i] == 47 && line[i + 1] == 42 {
			st.in_block = true
			i += 2
			continue
		}
		out.write_u8(line[i])
		i++
	}
	return out.str()
}

fn lex_v_line(line string, mut st LexState) (string, string) {
	mut stripped := strings.new_builder(line.len)
	mut masked := strings.new_builder(line.len)
	mut i := 0
	n := line.len
	for i < n {
		if st.in_block {
			p := index_from(line, i, '*/')
			if p < 0 {
				break
			}
			i = p + 2
			st.in_block = false
			continue
		}
		if st.in_str {
			ch := line[i]
			if !st.str_raw && ch == 92 {
				stripped.write_u8(ch)
				masked.write_u8(32)
				if i + 1 < n {
					stripped.write_u8(line[i + 1])
					masked.write_u8(32)
					i += 2
				} else {
					i++
				}
				continue
			}
			stripped.write_u8(ch)
			masked.write_u8(32)
			i++
			if ch == st.str_quote {
				st.in_str = false
				st.str_quote = 0
				st.str_raw = false
			}
			continue
		}
		ch := line[i]
		if ch == 47 && i + 1 < n {
			if line[i + 1] == 47 {
				break
			}
			if line[i + 1] == 42 {
				st.in_block = true
				i += 2
				continue
			}
		}
		if is_quote_v(ch) {
			is_raw := i > 0 && line[i - 1] == 114 && (i == 1 || !is_ident_char(line[i - 2]))
			st.in_str = true
			st.str_quote = ch
			st.str_raw = is_raw
			stripped.write_u8(ch)
			masked.write_u8(32)
			i++
			continue
		}
		stripped.write_u8(ch)
		masked.write_u8(ch)
		i++
	}
	return stripped.str(), masked.str()
}

// ---------- Check 1: silent GPU skips ----------

fn cuda_runtime_keywords() []string {
	return ['is_cuda_enabled', 'device_count', 'cuda_available', 'cuda_enabled', 'is_cuda_available', 'has_cuda', 'gpu_available', 'gpu_present', 'gpu_usable', 'has_gpu']
}

fn has_cuda_runtime_keyword(s string) bool {
	return has_any_substr(s.to_lower(), cuda_runtime_keywords())
}

fn has_sm_digit(s string) bool {
	mut pos := index_from(s, 0, 'sm')
	for pos >= 0 {
		if pos + 2 < s.len && is_digit(s[pos + 2]) {
			return true
		}
		pos = index_from(s, pos + 1, 'sm')
	}
	return false
}

fn is_compile_if_not_cuda(txt string) bool {
	t := trim_left(txt)
	d := dollar() + 'if'
	if !starts_with_str(t, d) {
		return false
	}
	mut i := d.len
	if i >= t.len || !is_space(t[i]) {
		return false
	}
	for i < t.len && is_space(t[i]) {
		i++
	}
	if !starts_with_at(t, i, '!cuda') {
		return false
	}
	i += 5
	for i < t.len && is_space(t[i]) {
		i++
	}
	return i < t.len && t[i] == 63
}

fn is_compile_if_cuda(line string, negated bool) bool {
	needle := dollar() + 'if'
	mut pos := index_from(line, 0, needle)
	for pos >= 0 {
		mut i := pos + needle.len
		if i >= line.len || !is_space(line[i]) {
			pos = index_from(line, pos + 1, needle)
			continue
		}
		for i < line.len && is_space(line[i]) {
			i++
		}
		if negated {
			if !starts_with_at(line, i, '!cuda') {
				pos = index_from(line, pos + 1, needle)
				continue
			}
			i += 5
		} else {
			if !starts_with_at(line, i, 'cuda') {
				pos = index_from(line, pos + 1, needle)
				continue
			}
			i += 4
		}
		for i < line.len && is_space(line[i]) {
			i++
		}
		if i < line.len && line[i] == 63 {
			return true
		}
		pos = index_from(line, pos + 1, needle)
	}
	return false
}

fn starts_if_or_else_if(txt string) bool {
	t := trim_left(txt)
	mut i := 0
	if starts_with_str(t, 'else') {
		if t.len <= 4 || !is_space(t[4]) {
			return false
		}
		i = 5
		for i < t.len && is_space(t[i]) {
			i++
		}
	}
	if !starts_with_at(t, i, 'if') {
		return false
	}
	i += 2
	if i >= t.len {
		return false
	}
	c := t[i]
	return is_space(c) || c == 40
}

fn has_kw_then_lt_digit(s string, kws []string) bool {
	for kw in kws {
		mut pos := index_from(s, 0, kw)
		for pos >= 0 {
			mut i := pos + kw.len
			for i < s.len && s[i] != 59 {
				if s[i] == 60 {
					i++
					if i < s.len && s[i] == 61 {
						i++
					}
					for i < s.len && is_space(s[i]) {
						i++
					}
					if i < s.len && is_digit(s[i]) {
						return true
					}
				}
				i++
			}
			pos = index_from(s, pos + 1, kw)
		}
	}
	return false
}

fn cond_lt_or_eqzero_from(s string, start int) bool {
	mut i := start
	for i < s.len && s[i] != 59 {
		if s[i] == 60 {
			mut j := i + 1
			if j < s.len && s[j] == 61 {
				j++
			}
			for j < s.len && is_space(s[j]) {
				j++
			}
			if j < s.len && is_digit(s[j]) {
				return true
			}
		}
		if i + 1 < s.len && s[i] == 61 && s[i + 1] == 61 {
			mut j := i + 2
			for j < s.len && is_space(s[j]) {
				j++
			}
			if j < s.len && s[j] == 48 {
				return true
			}
		}
		i++
	}
	return false
}

fn has_device_count_condition(s string) bool {
	for i in 0 .. s.len {
		if starts_with_at(s, i, 'device_count') {
			if cond_lt_or_eqzero_from(s, i + 12) {
				return true
			}
		}
		if starts_with_at(s, i, 'sm_') && i + 3 < s.len && is_digit(s[i + 3]) {
			if cond_lt_or_eqzero_from(s, i + 3) {
				return true
			}
		}
		if starts_with_at(s, i, 'arch') {
			before_ok := i == 0 || !is_ident_char(s[i - 1])
			after_ok := i + 4 >= s.len || !is_ident_char(s[i + 4])
			if before_ok && after_ok {
				if cond_lt_or_eqzero_from(s, i + 4) {
					return true
				}
			}
		}
	}
	return false
}

fn has_eq_false_condition(s string) bool {
	kws := ['is_cuda_enabled', 'cuda_available', 'cuda_enabled', 'is_cuda_available', 'has_cuda', 'gpu_available', 'gpu_present', 'gpu_usable', 'has_gpu']
	for kw in kws {
		mut pos := index_from(s, 0, kw)
		for pos >= 0 {
			mut i := pos + kw.len
			for i < s.len && is_space(s[i]) {
				i++
			}
			if i + 1 < s.len && s[i] == 61 && s[i + 1] == 61 {
				i += 2
				for i < s.len && is_space(s[i]) {
					i++
				}
				if starts_with_at(s, i, 'false') {
					after := i + 5
					if after >= s.len || !is_ident_char(s[after]) {
						return true
					}
				}
				if i < s.len && s[i] == 48 {
					return true
				}
			}
			pos = index_from(s, pos + 1, kw)
		}
	}
	return false
}

fn has_neg_cuda_condition(s string) bool {
	kws := ['is_cuda_enabled', 'device_count', 'cuda_available', 'cuda_enabled', 'is_cuda_available', 'has_cuda', 'gpu_available', 'gpu_present', 'gpu_usable', 'has_gpu']
	mut pos := index_from(s, 0, '!')
	for pos >= 0 {
		mut i := pos + 1
		for i < s.len && is_space(s[i]) {
			i++
		}
		if i < s.len && s[i] == 40 {
			i++
			for i < s.len && is_space(s[i]) {
				i++
			}
		}
		if starts_with_at(s, i, 'cuda.') {
			i += 5
		}
		for kw in kws {
			if starts_with_at(s, i, kw) {
				after := i + kw.len
				if after >= s.len || !is_ident_char(s[after]) {
					return true
				}
			}
		}
		pos = index_from(s, pos + 1, '!')
	}
	return false
}

fn starts_runtime_guard(txt string) bool {
	if is_compile_if_not_cuda(txt) {
		return true
	}
	if !starts_if_or_else_if(txt) {
		return false
	}
	if has_kw_then_lt_digit(txt, ['major', 'cc_major', 'cc_minor']) {
		return true
	}
	if has_device_count_condition(txt) {
		return true
	}
	if has_eq_false_condition(txt) {
		return true
	}
	if has_neg_cuda_condition(txt) {
		return true
	}
	return false
}

fn at_line_fail_closed(txt string) bool {
	low := txt.to_lower()
	if has_word(low, 'assert') && has_cuda_runtime_keyword(txt) {
		return true
	}
	if has_word(low, 'panic') {
		if has_substr(txt, "'") || has_substr(txt, '"') {
			if has_substr(low, 'cuda') || has_substr(low, 'gpu') || has_substr(low, 'device') || has_substr(low, 'arch') || has_substr(low, 'sm_') || has_sm_digit(low) || has_substr(low, 'compute') {
				return true
			}
		}
	}
	return false
}

struct GuardState {
mut:
	in_guard        bool
	pending_if      bool
	pending_line    int
	pending_text    string
	guard_file      string
	guard_line      int
	guard_text      string
	saw_skip        bool
	saw_fail_closed bool
	brace_depth     int
}

fn finish_guard(mut st GuardState, mut hits []string) {
	if st.in_guard && st.saw_skip && !st.saw_fail_closed {
		hits << '${st.guard_file}:${st.guard_line}: ${st.guard_text}'
	}
	st.in_guard = false
	st.pending_if = false
	st.pending_line = 0
	st.pending_text = ''
	st.guard_file = ''
	st.guard_line = 0
	st.guard_text = ''
	st.saw_skip = false
	st.saw_fail_closed = false
	st.brace_depth = 0
}

fn check_runtime_guards(file string, lines []string, mut hits []string) {
	mut st := GuardState{}
	mut lex := LexState{}
	for idx, raw in lines {
		line_no := idx + 1
		line := strip_comments_raw(raw, mut lex)
		if st.pending_if {
			st.pending_text = st.pending_text + ' ' + line
			if index_from(line, 0, '{') < 0 {
				continue
			}
			st.in_guard = true
			st.guard_file = file
			st.guard_line = st.pending_line
			st.guard_text = trim_left(st.pending_text)
			st.pending_if = false
		} else if !st.in_guard {
			if !starts_runtime_guard(line) {
				continue
			}
			if index_from(line, 0, '{') < 0 {
				st.pending_if = true
				st.pending_line = line_no
				st.pending_text = line
				continue
			}
			st.in_guard = true
			st.guard_file = file
			st.guard_line = line_no
			st.guard_text = trim_left(line)
			st.saw_skip = false
			st.saw_fail_closed = false
			st.brace_depth = 0
		}
		if st.in_guard {
			opens := count_byte(line, 123)
			closes := count_byte(line, 125)
			st.brace_depth += opens - closes
			if has_word(line, 'return') || has_word(line, 'continue') || has_word(line, 'break') {
				st.saw_skip = true
			}
			if at_line_fail_closed(line) {
				st.saw_fail_closed = true
			}
			if st.brace_depth <= 0 && (opens > 0 || closes > 0 || line_no > st.guard_line) {
				finish_guard(mut st, mut hits)
			}
		}
	}
	finish_guard(mut st, mut hits)
}

fn starts_fn_line(txt string) bool {
	t := trim_left(txt)
	mut i := 0
	if starts_with_str(t, 'pub') {
		if t.len <= 3 || !is_space(t[3]) {
			return false
		}
		i = 3
		for i < t.len && is_space(t[i]) {
			i++
		}
	}
	if !starts_with_at(t, i, 'fn') {
		return false
	}
	i += 2
	return i < t.len && is_space(t[i])
}

struct CompileState {
mut:
	in_fn            bool
	fn_file          string
	fn_line          int
	fn_name          string
	saw_cuda_guard   bool
	fn_fail_closed   bool
	depth            int
	in_neg_guard     bool
	neg_depth        int
}

fn finish_compile_fn(mut st CompileState, mut hits []string) {
	if st.in_fn && st.saw_cuda_guard && !st.fn_fail_closed {
		msg := 'compile-time `' + dollar() + 'if cuda ?` test body has no fail-closed `' + dollar() + 'if !cuda ?` guard'
		hits << '${st.fn_file}:${st.fn_line}: ${st.fn_name} (${msg})'
	}
	st.in_fn = false
	st.saw_cuda_guard = false
	st.fn_fail_closed = false
	st.depth = 0
	st.in_neg_guard = false
	st.neg_depth = 0
}

fn compile_line_fail_closed(line string) bool {
	if has_any_substr(line.to_lower(), ['is_cuda_enabled', 'device_count', 'cuda_available', 'cuda_enabled', 'is_cuda_available', 'has_cuda', 'gpu_available']) && has_word(line, 'assert') {
		return true
	}
	if has_word(line, 'panic') && (has_substr(line, "'") || has_substr(line, '"')) {
		return true
	}
	return false
}

fn check_compile_guards(file string, lines []string, mut hits []string) {
	mut st := CompileState{}
	mut lex := LexState{}
	for idx, raw in lines {
		line_no := idx + 1
		line, ms := lex_v_line(raw, mut lex)
		if !st.in_fn {
			if !starts_fn_line(ms) {
				continue
			}
			st.in_fn = true
			st.fn_file = file
			st.fn_line = line_no
			st.fn_name = trim_left(ms)
			st.saw_cuda_guard = false
			st.fn_fail_closed = false
			st.depth = 0
			st.in_neg_guard = false
			st.neg_depth = 0
		}
		opens := count_byte(ms, 123)
		closes := count_byte(ms, 125)
		if is_compile_if_cuda(ms, false) {
			st.saw_cuda_guard = true
		}
		if is_compile_if_cuda(ms, true) {
			st.in_neg_guard = true
			st.neg_depth = 0
		}
		if st.in_neg_guard {
			if compile_line_fail_closed(line) {
				st.fn_fail_closed = true
			}
			st.neg_depth += opens - closes
			if st.neg_depth <= 0 && (opens > 0 || closes > 0 || has_substr(ms, '}')) {
				st.in_neg_guard = false
			}
		}
		st.depth += opens - closes
		if st.depth <= 0 && (opens > 0 || closes > 0 || line_no > st.fn_line) {
			finish_compile_fn(mut st, mut hits)
		}
	}
	finish_compile_fn(mut st, mut hits)
}

fn literal_has_bracket_label(lit string) bool {
	low := lit.to_lower()
	mut i := 0
	for i < low.len {
		if low[i] == 91 {
			end := index_from(low, i + 1, ']')
			if end >= 0 {
				inner := low[i + 1..end]
				if has_any_substr(inner, ['skip', 'skipped', 'unsupported', 'not_applicable', 'not_supported', 'exempt', 'gated', 'disabled', 'unavailable']) {
					return true
				}
				i = end + 1
				continue
			}
		}
		i++
	}
	return false
}

fn literal_has_skip_label(lit string) bool {
	if literal_has_bracket_label(lit) {
		return true
	}
	low := lit.to_lower()
	kws := ['skip', 'skipped', 'unsupported', 'not_applicable', 'not_supported', 'arch_gated_exempt', 'gated_exempt']
	for kw in kws {
		mut pos := index_from(low, 0, kw)
		for pos >= 0 {
			before_ok := pos == 0 || !is_ident_char(low[pos - 1])
			if before_ok {
				mut i := pos + kw.len
				for i < low.len && is_space(low[i]) {
					i++
				}
				if i < low.len && low[i] == 58 {
					return true
				}
			}
			pos = index_from(low, pos + 1, kw)
		}
	}
	return false
}

fn line_has_literal_label(out string, allow_single bool) bool {
	mut i := 0
	for i < out.len {
		c := out[i]
		if c == 34 || (allow_single && c == 39) {
			q := c
			mut j := i + 1
			for j < out.len && out[j] != q {
				j++
			}
			if j < out.len {
				lit := out[i + 1..j]
				if literal_has_skip_label(lit) {
					return true
				}
				i = j + 1
				continue
			}
		}
		i++
	}
	return false
}

fn line_has_double_literal_label(out string) bool {
	mut i := 0
	for i < out.len {
		if out[i] == 34 {
			end := index_from(out, i + 1, '"')
			if end >= 0 {
				lit := out[i + 1..end]
				if literal_has_bracket_label(lit) {
					return true
				}
				i = end + 1
				continue
			}
		}
		i++
	}
	return false
}

fn check_v_skip_labels(file string, lines []string, mut hits []string) {
	mut lex := LexState{}
	for idx, raw in lines {
		out := strip_comments_raw(raw, mut lex)
		if line_has_literal_label(out, true) {
			hits << '${file}:${idx + 1}: ${trim_left(raw)}'
		}
	}
}

fn check_cu_skip_labels(file string, lines []string, mut hits []string) {
	mut lex := LexState{}
	for idx, raw in lines {
		out := strip_comments_raw(raw, mut lex)
		if line_has_literal_label(out, false) {
			hits << '${file}:${idx + 1}: ${trim_left(raw)}'
		}
	}
}

fn cond_is_arch_device(s string) bool {
	kws := ['major', 'cc_major', 'cc_minor', 'sm_', 'compute_cap', 'ComputeCapability', 'device_count', 'is_cuda_enabled', 'cuda_available', 'cuda_enabled', 'has_cuda', 'CUDA_ARCH', 'get_sm_major', 'arch']
	return has_any_substr(s, kws)
}

fn has_lt_digit_cu(s string) bool {
	mut pos := index_from(s, 0, '<')
	for pos >= 0 {
		mut i := pos + 1
		if i < s.len && s[i] == 61 {
			i++
		}
		for i < s.len && is_space(s[i]) {
			i++
		}
		if i < s.len && is_digit(s[i]) {
			return true
		}
		pos = index_from(s, pos + 1, '<')
	}
	return false
}

fn has_eq_zero_cu(s string) bool {
	mut pos := index_from(s, 0, '==')
	for pos >= 0 {
		mut i := pos + 2
		for i < s.len && is_space(s[i]) {
			i++
		}
		if i < s.len && s[i] == 48 {
			return true
		}
		pos = index_from(s, pos + 1, '==')
	}
	return false
}

fn has_neg_letter_cu(s string) bool {
	mut pos := index_from(s, 0, '!')
	for pos >= 0 {
		mut i := pos + 1
		for i < s.len && is_space(s[i]) {
			i++
		}
		if i < s.len && (is_ident_start(s[i])) {
			return true
		}
		pos = index_from(s, pos + 1, '!')
	}
	return false
}

fn cond_is_fail_style(s string) bool {
	if has_lt_digit_cu(s) || has_eq_zero_cu(s) || has_neg_letter_cu(s) {
		return true
	}
	if has_any_substr(s, ['cuda_available', 'cuda_enabled', 'is_cuda_enabled', 'has_cuda', 'device_count']) {
		if has_substr(s, '! ') || has_eq_zero_cu(s) {
			return true
		}
	}
	return false
}

fn starts_cu_if_cond(out string) bool {
	t := trim_left(out)
	mut i := 0
	if starts_with_str(t, 'else') {
		if t.len <= 4 || !is_space(t[4]) {
			return false
		}
		i = 5
		for i < t.len && is_space(t[i]) {
			i++
		}
	}
	if !starts_with_at(t, i, 'if') {
		return false
	}
	i += 2
	for i < t.len && is_space(t[i]) {
		i++
	}
	return i < t.len && t[i] == 40
}

fn has_or_word_pair(s string, a string, b string) bool {
	mut pos := index_from(s, 0, a)
	for pos >= 0 {
		after := pos + a.len
		if after < s.len {
			mut i := after
			// allow optional spaces then b
			for i < s.len && is_space(s[i]) {
				i++
			}
			if starts_with_at(s, i, b) {
				// boundary before a and after b
				before_ok := pos == 0 || !is_ident_char(s[pos - 1])
				bafter := i + b.len
				mut bafter_ok := true
				if b.len > 0 && is_ident_start(b[0]) {
					bafter_ok = bafter >= s.len || !is_ident_char(s[bafter])
				}
				if before_ok && bafter_ok {
					return true
				}
			}
		}
		pos = index_from(s, pos + 1, a)
	}
	return false
}

fn has_cu_fail_closed(s string) bool {
	if has_substr(s, '++') && has_or_word_pair(s, '++', 'fails') {
		return true
	}
	// ++<space>fails or fails<space>++
	mut pos := index_from(s, 0, '++')
	for pos >= 0 {
		mut i := pos + 2
		for i < s.len && is_space(s[i]) {
			i++
		}
		if starts_with_at(s, i, 'fails') {
			return true
		}
		pos = index_from(s, pos + 1, '++')
	}
	pos = index_from(s, 0, 'fails')
	for pos >= 0 {
		mut i := pos + 5
		for i < s.len && is_space(s[i]) {
			i++
		}
		if starts_with_at(s, i, '++') {
			return true
		}
		pos = index_from(s, pos + 1, 'fails')
	}
	// fail/fails = 1
	mut fail_pos := index_from(s, 0, 'fail')
	for fail_pos >= 0 {
		mut i := fail_pos + 4
		if i < s.len && s[i] == 115 {
			i++
		}
		for i < s.len && is_space(s[i]) {
			i++
		}
		if i < s.len && s[i] == 61 {
			i++
			for i < s.len && is_space(s[i]) {
				i++
			}
			if i < s.len && s[i] == 49 {
				return true
			}
		}
		fail_pos = index_from(s, fail_pos + 1, 'fail')
	}
	pos = index_from(s, 0, 'return')
	for pos >= 0 {
		mut i := pos + 6
		for i < s.len && is_space(s[i]) {
			i++
		}
		if i < s.len && s[i] >= 49 && s[i] <= 57 {
			after := i + 1
			if after >= s.len || !is_ident_char(s[after]) {
				return true
			}
		}
		pos = index_from(s, pos + 1, 'return')
	}
	if has_substr(s, 'std::abort') {
		return true
	}
	if has_or_word_pair(s, 'std::exit', '(') || has_or_word_pair(s, 'abort', '(') || has_or_word_pair(s, 'assert', '(') || has_or_word_pair(s, 'REQUIRE', '(') {
		return true
	}
	return false
}

struct CuGuardState {
mut:
	in_guard          bool
	g_file            string
	g_line            int
	g_text            string
	body_skip         bool
	body_label        bool
	body_fail_closed  bool
	g_depth           int
	cond_active       bool
	cond_acc          string
	cond_line         int
	cond_paren        int
}

fn finish_cu_guard(mut st CuGuardState, mut hits []string) {
	if st.in_guard {
		if st.body_skip && !st.body_fail_closed {
			hits << '${st.g_file}:${st.g_line}: arch/device-gated fail-open early exit in CUDA test: ${st.g_text}'
		} else if st.body_label {
			hits << '${st.g_file}:${st.g_line}: arch/device-gated skip label in CUDA test: ${st.g_text}'
		}
	}
	st.in_guard = false
	st.body_skip = false
	st.body_label = false
	st.body_fail_closed = false
	st.g_depth = 0
	st.cond_acc = ''
	st.cond_active = false
	st.cond_paren = 0
}

fn check_cu_arch_guards(file string, lines []string, mut hits []string) {
	mut st := CuGuardState{}
	mut lex := LexState{}
	for idx, raw in lines {
		line_no := idx + 1
		out := strip_comments_raw(raw, mut lex)
		if !st.in_guard && !st.cond_active && starts_cu_if_cond(out) {
			st.cond_acc = out
			st.cond_active = true
			st.cond_line = line_no
			st.cond_paren = count_byte(out, 40) - count_byte(out, 41)
			if st.cond_paren <= 0 {
				if cond_is_arch_device(st.cond_acc) && cond_is_fail_style(st.cond_acc) {
					st.in_guard = true
					st.g_file = file
					st.g_line = st.cond_line
					st.g_text = trim_left(st.cond_acc)
					st.body_skip = has_word(out, 'return') || has_word(out, 'continue') || has_word(out, 'break')
					st.body_label = false
					st.body_fail_closed = has_cu_fail_closed(out)
					st.g_depth = 0
				}
				st.cond_active = false
				st.cond_acc = ''
			}
			continue
		}
		if st.cond_active {
			st.cond_acc = st.cond_acc + ' ' + out
			st.cond_paren = count_byte(st.cond_acc, 40) - count_byte(st.cond_acc, 41)
			if st.cond_paren <= 0 {
				if cond_is_arch_device(st.cond_acc) && cond_is_fail_style(st.cond_acc) {
					st.in_guard = true
					st.g_file = file
					st.g_line = st.cond_line
					st.g_text = trim_left(st.cond_acc)
					st.body_skip = has_word(st.cond_acc, 'return') || has_word(st.cond_acc, 'continue') || has_word(st.cond_acc, 'break')
					st.body_label = false
					st.body_fail_closed = false
					st.g_depth = 0
				}
				st.cond_active = false
				st.cond_acc = ''
			}
			continue
		}
		if st.in_guard {
			opens := count_byte(out, 123)
			closes := count_byte(out, 125)
			st.g_depth += opens - closes
			if has_word(out, 'return') || has_word(out, 'continue') || has_word(out, 'break') {
				st.body_skip = true
			}
			if has_cu_fail_closed(out) {
				st.body_fail_closed = true
			}
			if has_substr(out, '"') && line_has_double_literal_label(out) {
				st.body_label = true
			}
			if st.g_depth <= 0 && (opens > 0 || closes > 0) {
				finish_cu_guard(mut st, mut hits)
			}
		}
	}
	finish_cu_guard(mut st, mut hits)
}

fn scan_silent_gpu_skips(root string, mut cache FileCache) []string {
	mut hits := []string{}
	for path in collect_gpu_tests(root, mut cache) {
		content := cache.read(path)
		lines := split_lines(content)
		check_runtime_guards(path, lines, mut hits)
		check_compile_guards(path, lines, mut hits)
		check_v_skip_labels(path, lines, mut hits)
	}
	for path in collect_cu_tests(root, mut cache) {
		content := cache.read(path)
		lines := split_lines(content)
		check_cu_skip_labels(path, lines, mut hits)
		check_cu_arch_guards(path, lines, mut hits)
	}
	return hits
}

