module escape

import corpus
import os
import strings

#include <string.h>

fn C.memchr(s voidptr, c int, n u64) voidptr

const rca_mode_c = u8(1)
const rca_mode_html = u8(2)
const rca_mode_sh = u8(4)
const rca_mode_hash = u8(8)
const rca_mode_raw = u8(16)
const rca_mode_lines = u8(32)

struct RcaFileTask {
	rel  string
	path string
	mode u8
}

struct RcaFileData {
mut:
	rel        string
	exists     bool
	raw        string
	c_clean    string
	html_clean string
	sh_clean   string
	hash_clean string
	lines      int
}

struct RcaRepoCache {
	root string
mut:
	files map[string]RcaFileData
}

fn (c &RcaRepoCache) has_file(rel string) bool {
	if f := c.files[rel] {
		return f.exists
	}
	return os.is_file('${c.root}/${rel}')
}

fn (mut c RcaRepoCache) get_c(rel string) ?string {
	if f := c.files[rel] {
		if !f.exists {
			return none
		}
		if f.c_clean.len > 0 || f.lines == 0 {
			return f.c_clean
		}
	}
	full := '${c.root}/${rel}'
	if !os.is_file(full) {
		return none
	}
	mut mf := corpus.open_mapped_file(full) or { return none }
	defer {
		mf.close()
	}
	cleaned := rca_strip_c_bytes(mf.bytes(), rca_is_js_path(rel))
	if mut existing := c.files[rel] {
		existing.c_clean = cleaned
		existing.exists = true
		c.files[rel] = existing
	} else {
		c.files[rel] = RcaFileData{
			rel:     rel
			exists:  true
			c_clean: cleaned
		}
	}
	return cleaned
}

fn (mut c RcaRepoCache) get_html(rel string) ?string {
	if f := c.files[rel] {
		if !f.exists {
			return none
		}
		if f.html_clean.len > 0 || f.lines == 0 {
			return f.html_clean
		}
	}
	full := '${c.root}/${rel}'
	if !os.is_file(full) {
		return none
	}
	mut mf := corpus.open_mapped_file(full) or { return none }
	defer {
		mf.close()
	}
	cleaned := rca_strip_html_bytes(mf.bytes())
	if mut existing := c.files[rel] {
		existing.html_clean = cleaned
		existing.exists = true
		c.files[rel] = existing
	} else {
		c.files[rel] = RcaFileData{
			rel:        rel
			exists:     true
			html_clean: cleaned
		}
	}
	return cleaned
}

fn (mut c RcaRepoCache) get_sh(rel string) ?string {
	if f := c.files[rel] {
		if !f.exists {
			return none
		}
		if f.sh_clean.len > 0 || f.lines == 0 {
			return f.sh_clean
		}
	}
	full := '${c.root}/${rel}'
	if !os.is_file(full) {
		return none
	}
	mut mf := corpus.open_mapped_file(full) or { return none }
	defer {
		mf.close()
	}
	cleaned := rca_strip_sh_bytes(mf.bytes())
	if mut existing := c.files[rel] {
		existing.sh_clean = cleaned
		existing.exists = true
		c.files[rel] = existing
	} else {
		c.files[rel] = RcaFileData{
			rel:      rel
			exists:   true
			sh_clean: cleaned
		}
	}
	return cleaned
}

fn (mut c RcaRepoCache) get_hash(rel string) ?string {
	if f := c.files[rel] {
		if !f.exists {
			return none
		}
		if f.hash_clean.len > 0 || f.lines == 0 {
			return f.hash_clean
		}
	}
	full := '${c.root}/${rel}'
	if !os.is_file(full) {
		return none
	}
	mut mf := corpus.open_mapped_file(full) or { return none }
	defer {
		mf.close()
	}
	cleaned := rca_strip_hash_lines_bytes(mf.bytes())
	if mut existing := c.files[rel] {
		existing.hash_clean = cleaned
		existing.exists = true
		c.files[rel] = existing
	} else {
		c.files[rel] = RcaFileData{
			rel:        rel
			exists:     true
			hash_clean: cleaned
		}
	}
	return cleaned
}

fn (mut c RcaRepoCache) get_raw(rel string) ?string {
	if f := c.files[rel] {
		if !f.exists {
			return none
		}
		if f.raw.len > 0 || f.lines == 0 {
			return f.raw
		}
	}
	full := '${c.root}/${rel}'
	if !os.is_file(full) {
		return none
	}
	mut mf := corpus.open_mapped_file(full) or { return none }
	defer {
		mf.close()
	}
	raw := rca_bytes_to_string(mf.bytes())
	if mut existing := c.files[rel] {
		existing.raw = raw
		existing.exists = true
		c.files[rel] = existing
	} else {
		c.files[rel] = RcaFileData{
			rel:    rel
			exists: true
			raw:    raw
		}
	}
	return raw
}

fn (mut c RcaRepoCache) get_lines(rel string) int {
	if f := c.files[rel] {
		if f.exists && f.lines >= 0 {
			return f.lines
		}
	}
	full := '${c.root}/${rel}'
	mut mf := corpus.open_mapped_file(full) or { return 0 }
	defer {
		mf.close()
	}
	return rca_count_lf(mf.bytes())
}

fn rca_preload_cache(root string, mode_map map[string]u8) RcaRepoCache {
	clean_root := root.trim_right('/')
	mut keys := []string{cap: mode_map.len}
	for k, _ in mode_map {
		keys << k
	}
	worker_results := corpus.parallel_map[[]RcaFileData](keys, fn [clean_root, mode_map] (chunk []string) []RcaFileData {
		mut out := []RcaFileData{cap: chunk.len}
		for rel in chunk {
			mode := mode_map[rel]
			full := '${clean_root}/${rel}'
			if !os.is_file(full) {
				out << RcaFileData{
					rel:    rel
					exists: false
					lines:  -1
				}
				continue
			}
			mut mf := corpus.open_mapped_file(full) or {
				out << RcaFileData{
					rel:    rel
					exists: false
					lines:  -1
				}
				continue
			}
			data := mf.bytes()
			mut fd := RcaFileData{
				rel:    rel
				exists: true
				lines:  if (mode & rca_mode_lines) != 0 { rca_count_lf(data) } else { -1 }
			}
			if (mode & rca_mode_c) != 0 {
				fd.c_clean = rca_strip_c_bytes(data, rca_is_js_path(rel))
			}
			if (mode & rca_mode_html) != 0 {
				fd.html_clean = rca_strip_html_bytes(data)
			}
			if (mode & rca_mode_sh) != 0 {
				fd.sh_clean = rca_strip_sh_bytes(data)
			}
			if (mode & rca_mode_hash) != 0 {
				fd.hash_clean = rca_strip_hash_lines_bytes(data)
			}
			if (mode & rca_mode_raw) != 0 {
				fd.raw = rca_bytes_to_string(data)
			}
			mf.close()
			out << fd
		}
		return out
	})
	mut files := map[string]RcaFileData{}
	for batch in worker_results {
		for fd in batch {
			files[fd.rel] = fd
		}
	}
	return RcaRepoCache{
		root:  clean_root
		files: files
	}
}

@[inline]
fn rca_is_js_path(path string) bool {
	return path.ends_with('.js') || path.ends_with('.mjs') || path.ends_with('.cjs')
}

@[inline]
fn rca_is_blank(c u8) bool {
	return c == ` ` || c == `\t`
}

@[inline]
fn rca_is_ws(c u8) bool {
	return c == ` ` || c == `\t` || c == `\n` || c == `\r` || c == 11 || c == 12
}

@[inline]
fn rca_is_alpha(c u8) bool {
	return (c >= `a` && c <= `z`) || (c >= `A` && c <= `Z`)
}

@[inline]
fn rca_is_js_ident(c u8) bool {
	return corpus.is_ident_char(c) || c == `$`
}

@[inline]
fn rca_is_dom_id_char(c u8) bool {
	return corpus.is_ident_char(c) || c == `-`
}

fn rca_bytes_to_string(data []u8) string {
	if data.len == 0 {
		return ''
	}
	return unsafe { tos(data.data, data.len).clone() }
}

fn rca_count_lf(data []u8) int {
	if data.len == 0 {
		return 0
	}
	mut count := 0
	mut pos := u64(0)
	total := u64(data.len)
	base := u64(data.data)
	for pos < total {
		p := C.memchr(unsafe { voidptr(base + pos) }, int(`\n`), total - pos)
		if p == unsafe { nil } {
			break
		}
		count++
		pos = (u64(p) - base) + 1
	}
	return count
}

fn rca_regex_prefix_kw(word string) bool {
	return word == 'return' || word == 'typeof' || word == 'instanceof' || word == 'in'
		|| word == 'of' || word == 'new' || word == 'delete' || word == 'void'
		|| word == 'throw' || word == 'case' || word == 'do' || word == 'else'
		|| word == 'yield' || word == 'await' || word == 'export' || word == 'default'
}

fn rca_regex_allowed_before_bytes(data []u8, line_start int, at int, fallback bool) bool {
	mut j := at - 1
	for j >= line_start && rca_is_ws(data[j]) {
		j--
	}
	if j < line_start {
		return fallback
	}
	c := data[j]
	if c == `/` {
		return false
	}
	if rca_is_js_ident(c) {
		mut start := j
		for start > line_start && rca_is_js_ident(data[start - 1]) {
			start--
		}
		word := unsafe { tos(&data[start], j - start + 1) }
		return rca_regex_prefix_kw(word)
	}
	if c >= `0` && c <= `9` {
		return false
	}
	if c == `)` || c == `]` || c == `.` || c == `"` || c == `'` || c == 96 {
		return false
	}
	if (c == `+` || c == `-`) && j > line_start && data[j - 1] == c {
		return false
	}
	return true
}

fn rca_regex_literal_end_bytes(data []u8, start int, line_end int) int {
	mut i := start + 1
	mut in_class := false
	for i < line_end {
		c := data[i]
		if c == `\n` || c == `\r` {
			return -1
		}
		if c == `\\` {
			if i + 1 >= line_end {
				return -1
			}
			i += 2
			continue
		}
		if in_class {
			if c == `]` {
				in_class = false
			}
			i++
			continue
		}
		if c == `[` {
			in_class = true
			i++
			continue
		}
		if c == `/` {
			i++
			for i < line_end && rca_is_alpha(data[i]) {
				i++
			}
			return i
		}
		i++
	}
	return -1
}

// Strip // and /* */ comments while preserving string literals (and JS regex literals).
fn rca_strip_c_bytes(data []u8, is_js bool) string {
	n := data.len
	if n == 0 {
		return ''
	}
	mut out := strings.new_builder(n)
	mut in_block := false
	mut in_sq := false
	mut in_dq := false
	mut in_bt := false
	mut regex_ok := true
	mut line_start := 0
	for line_start < n {
		mut line_end := line_start
		for line_end < n && data[line_end] != `\n` {
			line_end++
		}
		mut eff_end := line_end
		if eff_end > line_start && data[eff_end - 1] == `\r` {
			eff_end--
		}
		mut i := line_start
		for i < eff_end {
			c := data[i]
			nc := if i + 1 < eff_end { data[i + 1] } else { u8(0) }
			if in_block {
				if c == `*` && nc == `/` {
					in_block = false
					i += 2
					continue
				}
				i++
				continue
			}
			if in_sq {
				out.write_u8(c)
				if c == `\\` && i + 1 < eff_end {
					i++
					out.write_u8(data[i])
				} else if c == `'` {
					in_sq = false
					regex_ok = false
				}
				i++
				continue
			}
			if in_dq {
				out.write_u8(c)
				if c == `\\` && i + 1 < eff_end {
					i++
					out.write_u8(data[i])
				} else if c == `"` {
					in_dq = false
					regex_ok = false
				}
				i++
				continue
			}
			if in_bt {
				out.write_u8(c)
				if c == `\\` && i + 1 < eff_end {
					i++
					out.write_u8(data[i])
				} else if c == 96 {
					in_bt = false
					regex_ok = false
				}
				i++
				continue
			}
			if c == `/` && nc == `/` {
				break
			}
			if c == `/` && nc == `*` {
				in_block = true
				i += 2
				continue
			}
			if is_js && c == `/` {
				if rca_regex_allowed_before_bytes(data, line_start, i, regex_ok) {
					end := rca_regex_literal_end_bytes(data, i, eff_end)
					if end > 0 {
						out.write(data[i..end]) or {}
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
			if is_js && rca_is_js_ident(c) {
				mut e := i + 1
				for e < eff_end && rca_is_js_ident(data[e]) {
					e++
				}
				word := unsafe { tos(&data[i], e - i) }
				regex_ok = rca_regex_prefix_kw(word)
				out.write(data[i..e]) or {}
				i = e
				continue
			}
			if is_js {
				if c == `)` || c == `]` || c == `.` {
					regex_ok = false
				} else if c == `+` || c == `-` {
					if nc == c {
						out.write(data[i..i + 2]) or {}
						i += 2
						regex_ok = false
						continue
					}
					regex_ok = true
				} else if !rca_is_ws(c) {
					regex_ok = true
				}
			}
			if c == `'` {
				in_sq = true
			} else if c == `"` {
				in_dq = true
			} else if c == 96 {
				in_bt = true
			}
			out.write_u8(c)
			i++
		}
		out.write_u8(`\n`)
		line_start = line_end + 1
	}
	return out.str()
}

fn rca_strip_html_bytes(data []u8) string {
	n := data.len
	if n == 0 {
		return ''
	}
	mut out := strings.new_builder(n)
	mut in_cmt := false
	mut i := 0
	for i < n {
		c := data[i]
		if c == `\r` {
			i++
			continue
		}
		if in_cmt {
			if c == `-` && i + 2 < n && data[i + 1] == `-` && data[i + 2] == `>` {
				in_cmt = false
				i += 3
				continue
			}
			if c == `\n` {
				out.write_u8(`\n`)
			}
			i++
			continue
		}
		if c == `<` && i + 3 < n && data[i + 1] == `!` && data[i + 2] == `-` && data[i + 3] == `-` {
			in_cmt = true
			i += 4
			continue
		}
		out.write_u8(c)
		i++
	}
	return out.str()
}

fn rca_strip_sh_bytes(data []u8) string {
	n := data.len
	if n == 0 {
		return ''
	}
	mut out := strings.new_builder(n)
	mut line_start := 0
	for line_start < n {
		mut line_end := line_start
		for line_end < n && data[line_end] != `\n` {
			line_end++
		}
		mut eff_end := line_end
		if eff_end > line_start && data[eff_end - 1] == `\r` {
			eff_end--
		}
		mut in_sq := false
		mut in_dq := false
		mut i := line_start
		for i < eff_end {
			c := data[i]
			if in_sq {
				out.write_u8(c)
				if c == `'` {
					in_sq = false
				}
				i++
				continue
			}
			if in_dq {
				out.write_u8(c)
				if c == `\\` && i + 1 < eff_end {
					i++
					out.write_u8(data[i])
				} else if c == `"` {
					in_dq = false
				}
				i++
				continue
			}
			if c == `'` {
				in_sq = true
				out.write_u8(c)
				i++
				continue
			}
			if c == `"` {
				in_dq = true
				out.write_u8(c)
				i++
				continue
			}
			if c == `#` {
				if i == line_start || data[i - 1] == ` ` || data[i - 1] == `\t`
					|| data[i - 1] == `;` {
					break
				}
			}
			out.write_u8(c)
			i++
		}
		out.write_u8(`\n`)
		line_start = line_end + 1
	}
	return out.str()
}

fn rca_strip_hash_lines_bytes(data []u8) string {
	n := data.len
	if n == 0 {
		return ''
	}
	mut out := strings.new_builder(n)
	mut line_start := 0
	for line_start < n {
		mut line_end := line_start
		for line_end < n && data[line_end] != `\n` {
			line_end++
		}
		mut eff_end := line_end
		if eff_end > line_start && data[eff_end - 1] == `\r` {
			eff_end--
		}
		mut i := line_start
		for i < eff_end && rca_is_blank(data[i]) {
			i++
		}
		if !(i < eff_end && data[i] == `#`) {
			if eff_end > line_start {
				out.write(data[line_start..eff_end]) or {}
			}
			out.write_u8(`\n`)
		}
		line_start = line_end + 1
	}
	return out.str()
}

fn rca_join_sh_continuations(text string) string {
	mut out := strings.new_builder(text.len)
	for line in text.split('\n') {
		if line.ends_with('\\') {
			out.write_string(line[..line.len - 1])
			out.write_u8(` `)
		} else {
			out.write_string(line)
			out.write_u8(`\n`)
		}
	}
	return out.str()
}

@[inline]
fn rca_starts_at(s string, at int, sub string) bool {
	if at < 0 || at + sub.len > s.len {
		return false
	}
	for i := 0; i < sub.len; i++ {
		if s[at + i] != sub[i] {
			return false
		}
	}
	return true
}

fn rca_has_word(text string, word string) bool {
	if word.len == 0 || text.len < word.len {
		return false
	}
	mut pos := 0
	for pos <= text.len - word.len {
		idx := text.index_after_(word, pos)
		if idx < 0 {
			return false
		}
		left_ok := idx == 0 || !corpus.is_ident_char(text[idx - 1])
		right_pos := idx + word.len
		right_ok := right_pos >= text.len || !corpus.is_ident_char(text[right_pos])
		if left_ok && right_ok {
			return true
		}
		pos = idx + 1
	}
	return false
}

fn rca_has_fn_decl(text string, name string) bool {
	mut pos := 0
	for pos < text.len {
		idx := text.index_after_(name, pos)
		if idx < 0 {
			return false
		}
		// Check after name: optional spaces then '('
		mut k := idx + name.len
		for k < text.len && rca_is_ws(text[k]) {
			k++
		}
		if k < text.len && text[k] == `(` && idx >= 3 {
			// Check before name: spaces then 'fn' with word boundary
			mut j := idx - 1
			mut sp := 0
			for j >= 0 && rca_is_ws(text[j]) {
				sp++
				j--
			}
			if sp >= 1 && j >= 1 && text[j] == `n` && text[j - 1] == `f`
				&& (j - 1 == 0 || !corpus.is_ident_char(text[j - 2])) {
				return true
			}
		}
		pos = idx + 1
	}
	return false
}

fn rca_has_js_fn_decl(text string, name string) bool {
	mut pos := 0
	for pos < text.len {
		idx := text.index_after_(name, pos)
		if idx < 0 {
			return false
		}
		mut k := idx + name.len
		for k < text.len && rca_is_ws(text[k]) {
			k++
		}
		if k < text.len && text[k] == `(` && idx >= 9 {
			mut j := idx - 1
			mut sp := 0
			for j >= 0 && rca_is_ws(text[j]) {
				sp++
				j--
			}
			if sp >= 1 && j >= 7 && rca_starts_at(text, j - 7, 'function')
				&& (j - 7 == 0 || !corpus.is_ident_char(text[j - 8])) {
				return true
			}
		}
		pos = idx + 1
	}
	return false
}

fn rca_has_call(text string, name string) bool {
	mut pos := 0
	for pos < text.len {
		idx := text.index_after_(name, pos)
		if idx < 0 {
			return false
		}
		left_ok := idx == 0 || !corpus.is_ident_char(text[idx - 1])
		if left_ok {
			mut k := idx + name.len
			for k < text.len && rca_is_ws(text[k]) {
				k++
			}
			if k < text.len && text[k] == `(` {
				return true
			}
		}
		pos = idx + 1
	}
	return false
}

fn rca_fn_start_line(line string, target string) bool {
	n := line.len
	mut i := 0
	for i < n {
		is_func := rca_starts_at(line, i, 'function')
		is_fn := !is_func && rca_starts_at(line, i, 'fn')
		if (is_func || is_fn) && (i == 0 || !corpus.is_ident_char(line[i - 1])) {
			mut j := i + if is_func { 8 } else { 2 }
			if j >= n || !rca_is_blank(line[j]) {
				i++
				continue
			}
			for j < n && rca_is_blank(line[j]) {
				j++
			}
			if j < n && line[j] == `(` {
				close_pos := line.index_after_(')', j)
				if close_pos < 0 {
					i++
					continue
				}
				j = close_pos + 1
				if j >= n || !rca_is_blank(line[j]) {
					i++
					continue
				}
				for j < n && rca_is_blank(line[j]) {
					j++
				}
			}
			if rca_starts_at(line, j, target) {
				mut k := j + target.len
				for k < n && rca_is_blank(line[k]) {
					k++
				}
				if k < n && line[k] == `(` {
					return true
				}
			}
		}
		i++
	}
	return false
}

fn rca_extract_fn(content string, target string, is_js bool) ?string {
	lines := content.split('\n')
	mut out := strings.new_builder(256)
	mut started := false
	mut in_sq := false
	mut in_dq := false
	mut in_bt := false
	mut regex_ok := true
	mut depth := 0
	mut opened := false
	for line in lines {
		if !started {
			if !line.contains(target) || !rca_fn_start_line(line, target) {
				continue
			}
			started = true
		}
		n := line.len
		mut i := 0
		for i < n {
			c := line[i]
			if in_sq {
				if c == `\\` && i + 1 < n {
					i += 2
					continue
				}
				if c == `'` {
					in_sq = false
					regex_ok = false
				}
				i++
				continue
			}
			if in_dq {
				if c == `\\` && i + 1 < n {
					i += 2
					continue
				}
				if c == `"` {
					in_dq = false
					regex_ok = false
				}
				i++
				continue
			}
			if in_bt {
				if c == `\\` && i + 1 < n {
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
			if is_js && c == `/` {
				bytes_view := unsafe { line.str.vbytes(n) }
				if rca_regex_allowed_before_bytes(bytes_view, 0, i, regex_ok) {
					end := rca_regex_literal_end_bytes(bytes_view, i, n)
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
			if is_js && rca_is_js_ident(c) {
				mut e := i + 1
				for e < n && rca_is_js_ident(line[e]) {
					e++
				}
				regex_ok = rca_regex_prefix_kw(line[i..e])
				i = e
				continue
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
			if c == 96 {
				in_bt = true
				i++
				continue
			}
			if is_js {
				if c == `)` || c == `]` || c == `.` {
					regex_ok = false
				} else if c == `+` || c == `-` {
					if i + 1 < n && line[i + 1] == c {
						regex_ok = false
						i += 2
						continue
					}
					regex_ok = true
				} else if !rca_is_ws(c) {
					regex_ok = true
				}
			}
			if c == `{` {
				depth++
				opened = true
			} else if c == `}` && opened {
				depth--
			}
			i++
		}
		out.write_string(line)
		out.write_u8(`\n`)
		if opened && depth == 0 {
			return out.str()
		}
	}
	return none
}

fn rca_extract_arm(content string, key string) ?string {
	needle := "'${key}'"
	lines := content.split('\n')
	mut out := strings.new_builder(256)
	mut started := false
	mut depth := 0
	mut opened := false
	for line in lines {
		if !started {
			mut matched := false
			mut pos := 0
			for pos <= line.len - needle.len {
				idx := line.index_after_(needle, pos)
				if idx < 0 {
					break
				}
				mut j := idx + needle.len
				for j < line.len && rca_is_blank(line[j]) {
					j++
				}
				if j < line.len && line[j] == `{` {
					matched = true
					break
				}
				pos = idx + 1
			}
			if !matched {
				continue
			}
			started = true
		}
		for i := 0; i < line.len; i++ {
			c := line[i]
			if c == `{` {
				depth++
				opened = true
			} else if c == `}` && opened {
				depth--
			}
		}
		out.write_string(line)
		out.write_u8(`\n`)
		if opened && depth == 0 {
			return out.str()
		}
	}
	return none
}

fn rca_line_has_const_assign(line string, name string) bool {
	mut pos := 0
	for pos < line.len {
		idx := line.index_after_('const', pos)
		if idx < 0 {
			return false
		}
		mut j := idx + 5
		if j < line.len && rca_is_blank(line[j]) {
			for j < line.len && rca_is_blank(line[j]) {
				j++
			}
			if rca_starts_at(line, j, name) {
				mut m := j + name.len
				for m < line.len && rca_is_blank(line[m]) {
					m++
				}
				if m < line.len && line[m] == `=` {
					return true
				}
			}
		}
		pos = idx + 1
	}
	return false
}

fn rca_window_literal(content string, needle string, after int) string {
	lines := content.split('\n')
	mut start := -1
	for i, line in lines {
		if line.contains(needle) {
			start = i
			break
		}
	}
	if start < 0 {
		return ''
	}
	mut end := start + after + 1
	if end > lines.len {
		end = lines.len
	}
	return lines[start..end].join('\n')
}

fn rca_window_const(content string, name string, after int) string {
	lines := content.split('\n')
	mut start := -1
	for i, line in lines {
		if rca_line_has_const_assign(line, name) {
			start = i
			break
		}
	}
	if start < 0 {
		return ''
	}
	mut end := start + after + 1
	if end > lines.len {
		end = lines.len
	}
	return lines[start..end].join('\n')
}

fn rca_window_rev_retry(content string, after int) string {
	lines := content.split('\n')
	mut start := -1
	for i, line in lines {
		mut pos := 0
		for pos < line.len {
			idx := line.index_after_('rev.strict_retry', pos)
			if idx < 0 {
				break
			}
			mut j := idx - 1
			mut blanks := 0
			for j >= 0 && rca_is_blank(line[j]) {
				blanks++
				j--
			}
			if blanks >= 1 && j >= 1 && line[j] == `f` && line[j - 1] == `i` {
				start = i
				break
			}
			pos = idx + 1
		}
		if start >= 0 {
			break
		}
	}
	if start < 0 {
		return ''
	}
	mut end := start + after + 1
	if end > lines.len {
		end = lines.len
	}
	return lines[start..end].join('\n')
}

fn rca_const_list(content string, name string, end_marker string) string {
	lines := content.split('\n')
	mut start := -1
	for i, line in lines {
		if rca_line_has_const_assign(line, name) {
			start = i
			break
		}
	}
	if start < 0 {
		return ''
	}
	mut out := strings.new_builder(256)
	for i := start; i < lines.len; i++ {
		out.write_string(lines[i])
		out.write_u8(`\n`)
		if lines[i].contains(end_marker) {
			break
		}
	}
	return out.str()
}

fn rca_capture_layer_ok(content string) bool {
	lines := content.split('\n')
	mut started := false
	mut seen := 0
	for line in lines {
		if !started {
			mut matched := false
			mut pos := 0
			for pos < line.len {
				idx := line.index_after_('capture_layer', pos)
				if idx < 0 {
					break
				}
				mut j := idx - 1
				mut blanks := 0
				for j >= 0 && rca_is_blank(line[j]) {
					blanks++
					j--
				}
				if blanks >= 1 && j >= 1 && line[j] == `f` && line[j - 1] == `i` {
					mut k := idx + 13
					for k < line.len && rca_is_blank(line[k]) {
						k++
					}
					if k + 1 < line.len && line[k] == `&` && line[k + 1] == `&` {
						k += 2
						for k < line.len && rca_is_blank(line[k]) {
							k++
						}
						if rca_starts_at(line, k, '!use_penultimate') {
							matched = true
							break
						}
					}
				}
				pos = idx + 1
			}
			if !matched {
				continue
			}
			started = true
		}
		seen++
		if line.contains('diff_layernorm_bf16') {
			return true
		}
		if seen > 5 {
			return false
		}
	}
	return false
}

fn rca_launch_engine_body(content string) string {
	lines := content.split('\n')
	mut out := strings.new_builder(256)
	mut started := false
	for line in lines {
		if !started {
			if !line.starts_with('launch_engine') {
				continue
			}
			mut j := 13
			for j < line.len && rca_is_blank(line[j]) {
				j++
			}
			if j + 1 >= line.len || line[j] != `(` || line[j + 1] != `)` {
				continue
			}
			started = true
		}
		out.write_string(line)
		out.write_u8(`\n`)
		if line.len > 0 && line[0] == `}` {
			break
		}
	}
	return out.str()
}

fn rca_dom_ids(content string) []string {
	mut seen := map[string]bool{}
	mut out := []string{}
	n := content.len
	mut i := 0
	for i < n {
		mut name_len := 0
		if rca_starts_at(content, i, 'getElementById') {
			name_len = 14
		} else if rca_starts_at(content, i, 'clickBtn') {
			name_len = 8
		} else if rca_starts_at(content, i, 'setVal') {
			name_len = 6
		}
		if name_len == 0 {
			i++
			continue
		}
		mut j := i + name_len
		if j >= n || content[j] != `(` {
			i++
			continue
		}
		j++
		for j < n && rca_is_ws(content[j]) {
			j++
		}
		if j >= n || (content[j] != `'` && content[j] != `"`) {
			i++
			continue
		}
		quote := content[j]
		j++
		start := j
		for j < n && rca_is_dom_id_char(content[j]) {
			j++
		}
		if j > start && j < n && content[j] == quote {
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

fn rca_parse_const_expr(raw string) i64 {
	mut s := strings.new_builder(raw.len)
	for i := 0; i < raw.len; i++ {
		c := raw[i]
		if c == ` ` || c == `\t` || c == `\r` || c == `\n` || c == `_` {
			continue
		}
		s.write_u8(c)
	}
	cleaned := s.str()
	if cleaned.len == 0 {
		return -1
	}
	parts := cleaned.split('*')
	mut prod := i64(1)
	for part in parts {
		mut tok := part
		if tok.starts_with('u64(') && tok.ends_with(')') {
			tok = tok[4..tok.len - 1]
		}
		if tok.len == 0 {
			return -1
		}
		for i := 0; i < tok.len; i++ {
			if !corpus.is_digit(tok[i]) {
				return -1
			}
		}
		prod *= tok.i64()
	}
	return prod
}

fn rca_const_value(text string, name string) i64 {
	for line in text.split('\n') {
		trimmed := line.trim_left(' \t')
		mut rest := trimmed
		if rest.starts_with('pub ') || rest.starts_with('pub\t') {
			rest = rest[3..].trim_left(' \t')
		}
		if !rest.starts_with('const') || rest.len <= 5 || !rca_is_blank(rest[5]) {
			continue
		}
		rest = rest[5..].trim_left(' \t')
		if !rest.starts_with(name) {
			continue
		}
		after := rest[name.len..].trim_left(' \t')
		if !after.starts_with('=') {
			continue
		}
		return rca_parse_const_expr(after[1..])
	}
	return -1
}

fn rca_list_dir_matching(dir string, prefix string, suffix string, exclude_suffix string) []string {
	entries := os.ls(dir) or { return []string{} }
	mut out := []string{}
	for name in entries {
		if prefix.len > 0 && !name.starts_with(prefix) {
			continue
		}
		if suffix.len > 0 && !name.ends_with(suffix) {
			continue
		}
		if exclude_suffix.len > 0 && name.ends_with(exclude_suffix) {
			continue
		}
		full := '${dir}/${name}'
		if os.is_file(full) {
			out << full
		}
	}
	out.sort()
	return out
}
