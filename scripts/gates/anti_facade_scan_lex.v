// anti_facade_scan_lex.v — Shared structs and lexing/statement helpers for anti_facade_scan.v.
module main

import strings

struct Deltas {
mut:
	p int
	b int
	s int
}

struct LexState {
mut:
	block_depth int
	in_str      bool
	str_quote   u8
	str_raw     bool
}

struct ScannedFile {
	path           string
	rel            string
	stripped_lines []string
	stmts          []Stmt
}

struct Stmt {
	s    string
	line int
}

struct ShadowState {
mut:
	in_struct     bool
	depth         int
	shadow_cnt    int
	shadow_fields string
	struct_name   string
	struct_file   string
	struct_line   int
}

struct CudaMatch {
	found      bool
	fn_name    string
	open_paren int
}

struct FnPrefix {
	pos int
	ok  bool
}

struct FieldRef {
	start int
	end   int
}

fn is_space(c u8) bool {
	return c == 32 || c == 9 || c == 10 || c == 13 || c == 11 || c == 12
}

fn is_ident_start(c u8) bool {
	return (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || c == 95
}

fn is_ident_char(c u8) bool {
	return is_ident_start(c) || (c >= 48 && c <= 57)
}

fn is_quote(c u8) bool {
	return c == 34 || c == 39 || c == 96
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

fn trim_ws(s string) string {
	mut start := 0
	mut end := s.len
	for start < end && is_space(s[start]) {
		start++
	}
	for end > start && is_space(s[end - 1]) {
		end--
	}
	return s[start..end]
}

fn skip_spaces(s string, from int) int {
	mut i := from
	for i < s.len && is_space(s[i]) {
		i++
	}
	return i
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

fn write_spaces(mut b strings.Builder, count int) {
	mut remaining := count
	for remaining > 0 {
		b.write_string(' ')
		remaining--
	}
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

fn is_raw_quote_at(s string, pos int) bool {
	if pos <= 0 || pos >= s.len {
		return false
	}
	ch := s[pos]
	if ch != 39 && ch != 34 {
		return false
	}
	if s[pos - 1] != 114 {
		return false
	}
	return pos == 1 || !is_ident_char(s[pos - 2])
}

fn strip_comments(line string, mut st LexState) string {
	mut out := strings.new_builder(line.len)
	mut i := 0
	n := line.len
	for i < n {
		if st.block_depth > 0 {
			if line[i] == 47 && i + 1 < n && line[i + 1] == 42 {
				st.block_depth++
				i += 2
				continue
			}
			if line[i] == 42 && i + 1 < n && line[i + 1] == 47 {
				st.block_depth--
				i += 2
				continue
			}
			i++
			continue
		}
		if st.in_str {
			c := line[i]
			if !st.str_raw && c == 92 {
				if i + 1 < n {
					out.write_u8(line[i])
					out.write_u8(line[i + 1])
					i += 2
				} else {
					out.write_u8(line[i])
					i++
				}
				continue
			}
			out.write_u8(c)
			i++
			if c == st.str_quote {
				st.in_str = false
				st.str_quote = 0
				st.str_raw = false
			}
			continue
		}
		mut p := -1
		mut kind := u8(0)
		mut j := i
		for j < n {
			ch := line[j]
			if is_quote(ch) || ch == 47 {
				p = j
				kind = ch
				break
			}
			j++
		}
		if p < 0 {
			out.write_string(line[i..n])
			break
		}
		if p > i {
			out.write_string(line[i..p])
		}
		if kind == 47 {
			if p + 1 < n && line[p + 1] == 47 {
				break
			}
			if p + 1 < n && line[p + 1] == 42 {
				st.block_depth = 1
				i = p + 2
				continue
			}
			out.write_u8(47)
			i = p + 1
			continue
		}
		st.in_str = true
		st.str_quote = kind
		st.str_raw = is_raw_quote_at(line, p)
		out.write_u8(kind)
		i = p + 1
	}
	return out.str()
}

fn mask_strings(s string) string {
	mut out := strings.new_builder(s.len)
	mut i := 0
	n := s.len
	for i < n {
		mut p := -1
		mut kind := u8(0)
		mut j := i
		for j < n {
			ch := s[j]
			if is_quote(ch) {
				p = j
				kind = ch
				break
			}
			j++
		}
		if p < 0 {
			out.write_string(s[i..n])
			break
		}
		if p > i {
			out.write_string(s[i..p])
		}
		is_raw := is_raw_quote_at(s, p)
		mut k := p + 1
		mut end := n
		for k < n {
			c := s[k]
			if !is_raw && c == 92 {
				if k + 1 < n {
					k += 2
				} else {
					k++
				}
				continue
			}
			if c == kind {
				end = k + 1
				break
			}
			k++
		}
		write_spaces(mut out, end - p)
		i = end
	}
	return out.str()
}

fn mask_quoted_keep_interp(s string, p int, kind u8, mut out strings.Builder) int {
	n := s.len
	is_raw := is_raw_quote_at(s, p)
	out.write_u8(32)
	mut k := p + 1
	for k < n {
		c := s[k]
		if !is_raw && c == 92 {
			if k + 1 < n {
				out.write_string('  ')
				k += 2
			} else {
				out.write_u8(32)
				k++
			}
			continue
		}
		if !is_raw && c == 36 && k + 1 < n && s[k + 1] == 123 {
			out.write_string('  ')
			k += 2
			mut bd := 1
			for k < n && bd > 0 {
				ec := s[k]
				if is_quote(ec) {
					k = mask_quoted_keep_interp(s, k, ec, mut out)
					continue
				}
				if ec == 123 {
					bd++
					out.write_u8(ec)
					k++
				} else if ec == 125 {
					bd--
					if bd == 0 {
						out.write_u8(32)
					} else {
						out.write_u8(ec)
					}
					k++
				} else {
					out.write_u8(ec)
					k++
				}
			}
			continue
		}
		out.write_u8(32)
		k++
		if c == kind {
			break
		}
	}
	return k
}

fn mask_strings_keep_interp(s string) string {
	mut out := strings.new_builder(s.len)
	mut i := 0
	n := s.len
	for i < n {
		ch := s[i]
		if is_quote(ch) {
			i = mask_quoted_keep_interp(s, i, ch, mut out)
			continue
		}
		out.write_u8(ch)
		i++
	}
	return out.str()
}

fn split_statements(s string) []string {
	mut out := []string{}
	mut pd := 0
	mut bd := 0
	mut sd := 0
	mut start := 0
	mut i := 0
	n := s.len
	for i < n {
		ch := s[i]
		if is_quote(ch) {
			q := ch
			is_raw := is_raw_quote_at(s, i)
			i++
			for i < n {
				c := s[i]
				if !is_raw && c == 92 {
					if i + 1 < n {
						i += 2
					} else {
						i++
					}
					continue
				}
				if c == q {
					i++
					break
				}
				i++
			}
			continue
		}
		if ch == 59 {
			if pd == 0 && bd == 0 && sd == 0 {
				part := trim_ws(s[start..i])
				if part != '' {
					out << part
				}
				start = i + 1
			}
			i++
			continue
		}
		if ch == 40 {
			pd++
		} else if ch == 41 {
			pd--
		} else if ch == 123 {
			bd++
		} else if ch == 125 {
			bd--
		} else if ch == 91 {
			sd++
		} else if ch == 93 {
			sd--
		}
		i++
	}
	part := trim_ws(s[start..n])
	if part != '' {
		out << part
	}
	return out
}

fn scan_deltas(s string) Deltas {
	mut d := Deltas{}
	mut i := 0
	n := s.len
	for i < n {
		mut p := -1
		mut kind := u8(0)
		mut j := i
		for j < n {
			ch := s[j]
			if is_quote(ch) {
				p = j
				kind = ch
				break
			}
			j++
		}
		if p < 0 {
			for k := i; k < n; k++ {
				c := s[k]
				if c == 40 {
					d.p++
				} else if c == 41 {
					d.p--
				} else if c == 123 {
					d.b++
				} else if c == 125 {
					d.b--
				} else if c == 91 {
					d.s++
				} else if c == 93 {
					d.s--
				}
			}
			break
		}
		for k := i; k < p; k++ {
			c := s[k]
			if c == 40 {
				d.p++
			} else if c == 41 {
				d.p--
			} else if c == 123 {
				d.b++
			} else if c == 125 {
				d.b--
			} else if c == 91 {
				d.s++
			} else if c == 93 {
				d.s--
			}
		}
		is_raw := is_raw_quote_at(s, p)
		i = p + 1
		for i < n {
			c := s[i]
			if !is_raw && c == 92 {
				if i + 1 < n {
					i += 2
				} else {
					i++
				}
				continue
			}
			if c == kind {
				i++
				break
			}
			i++
		}
	}
	return d
}

fn ends_with_operator(t string) bool {
	if t.len == 0 {
		return false
	}
	last := t[t.len - 1]
	if last == 43 || last == 45 || last == 42 || last == 47 || last == 63 || last == 58 {
		return true
	}
	return ends_with_str(t, '&&') || ends_with_str(t, '||')
}

fn file_statements_from_stripped(stripped_lines []string) []Stmt {
	mut stmts := []Stmt{}
	mut stmt := ''
	mut stmt_line := 0
	mut pd := 0
	mut bd := 0
	mut sd := 0
	for idx, c in stripped_lines {
		line_no := idx + 1
		t := trim_ws(c)
		if t == '' {
			if stmt != '' {
				stmts << Stmt{
					s:    stmt
					line: stmt_line
				}
				stmt = ''
				pd = 0
				bd = 0
				sd = 0
			}
			continue
		}
		dd := scan_deltas(c)
		if stmt == '' {
			stmt = c
			stmt_line = line_no
			pd = dd.p
			bd = dd.b
			sd = dd.s
		} else {
			stmt = stmt + ' ' + c
			pd += dd.p
			bd += dd.b
			sd += dd.s
		}
		if pd < 0 {
			pd = 0
		}
		if bd < 0 {
			bd = 0
		}
		if sd < 0 {
			sd = 0
		}
		if ends_with_str(t, ';') {
			stmts << Stmt{
				s:    stmt
				line: stmt_line
			}
			stmt = ''
			pd = 0
			bd = 0
			sd = 0
			continue
		}
		mut cont := false
		lastc := t[t.len - 1]
		if pd > 0 || sd > 0 {
			cont = true
		} else if bd > 0 {
			if has_substr(stmt, '_ =') || has_substr(stmt, ':=') || has_substr(stmt, 'return ') || has_substr(stmt, 'cuda.') {
				cont = true
			}
		} else {
			if lastc == 44 || lastc == 61 || lastc == 40 || lastc == 123 || lastc == 91 {
				cont = true
			}
			if ends_with_operator(t) {
				cont = true
			}
		}
		if !cont {
			stmts << Stmt{
				s:    stmt
				line: stmt_line
			}
			stmt = ''
			pd = 0
			bd = 0
			sd = 0
		}
	}
	if stmt != '' {
		stmts << Stmt{
			s:    stmt
			line: stmt_line
		}
	}
	return stmts
}
