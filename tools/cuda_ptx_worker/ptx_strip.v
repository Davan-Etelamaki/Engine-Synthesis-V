module main

// Fixed-point reachability pass stripping unused module-scope PTX .global definitions.
// Comment- and string-literal-aware; preserves .entry, .func, and transitively referenced
// .global symbols; fails closed on unbalanced braces or malformed .global declarations.

struct PtxGlobalDef {
	name       string
	start_line int
	end_line   int
	body       string
}

fn strip_ptx_comments_and_strings(src string) string {
	mut out := []u8{cap: src.len}
	mut i := 0
	for i < src.len {
		ch := src[i]
		if ch == `/` && i + 1 < src.len && src[i + 1] == `/` {
			i += 2
			for i < src.len && src[i] != `\n` {
				i++
			}
			continue
		}
		if ch == `/` && i + 1 < src.len && src[i + 1] == `*` {
			i += 2
			for i + 1 < src.len && !(src[i] == `*` && src[i + 1] == `/`) {
				if src[i] == `\n` {
					out << `\n`
				}
				i++
			}
			if i + 1 < src.len {
				i += 2
			}
			continue
		}
		if ch == `"` {
			i++
			for i < src.len {
				if src[i] == `\\` && i + 1 < src.len {
					i += 2
					continue
				}
				if src[i] == `"` {
					i++
					break
				}
				i++
			}
			out << ` `
			continue
		}
		out << ch
		i++
	}
	return out.bytestr()
}

fn is_ptx_ident_char(ch u8) bool {
	return (ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) || (ch >= `0` && ch <= `9`)
		|| ch == `_` || ch == `$` || ch == `%` || ch == `.`
}

fn extract_global_def_name(stmt string) !string {
	clean := strip_ptx_comments_and_strings(stmt).trim_space()
	semi := clean.index(';') or { return error('malformed .global declaration missing semicolon') }
	head := clean[..semi].trim_space()
	eq_pos := head.index('=') or { -1 }
	lhs := if eq_pos >= 0 { head[..eq_pos].trim_space() } else { head }
	br_pos := lhs.index('[') or { -1 }
	name_part := if br_pos >= 0 { lhs[..br_pos].trim_space() } else { lhs }
	tokens := name_part.split_any(' \t\r\n').filter(it.len > 0)
	if tokens.len < 2 {
		return error('malformed .global declaration: missing identifier')
	}
	name := tokens[tokens.len - 1]
	if name.len == 0 || name.starts_with('.') {
		return error('malformed .global identifier: ${name}')
	}
	return name
}

fn collect_referenced_idents(text string) map[string]bool {
	clean := strip_ptx_comments_and_strings(text)
	mut refs := map[string]bool{}
	mut i := 0
	for i < clean.len {
		if is_ptx_ident_char(clean[i]) {
			start := i
			for i < clean.len && is_ptx_ident_char(clean[i]) {
				i++
			}
			tok := clean[start..i]
			if tok.len > 0 {
				refs[tok] = true
			}
			continue
		}
		i++
	}
	return refs
}

pub fn strip_unused_ptx_globals(ptx string) !(string, int) {
	// Verify balanced braces outside comments and string literals.
	clean_all := strip_ptx_comments_and_strings(ptx)
	mut depth := 0
	for i := 0; i < clean_all.len; i++ {
		if clean_all[i] == `{` {
			depth++
		} else if clean_all[i] == `}` {
			depth--
			if depth < 0 {
				return error('unbalanced closing brace in PTX')
			}
		}
	}
	if depth != 0 {
		return error('unbalanced opening brace in PTX')
	}

	lines := ptx.split_into_lines()
	mut defs := []PtxGlobalDef{}
	mut keep_lines := []bool{len: lines.len, init: true}
	mut cur_depth := 0
	mut i := 0
	for i < lines.len {
		clean_line := strip_ptx_comments_and_strings(lines[i])
		trimmed := clean_line.trim_space()
		if cur_depth == 0 && (trimmed.starts_with('.global ') || trimmed.starts_with('.global\t')) {
			start := i
			mut stmt := lines[i]
			mut has_semi := clean_line.contains(';')
			for !has_semi && i + 1 < lines.len {
				i++
				stmt += '\n' + lines[i]
				if strip_ptx_comments_and_strings(lines[i]).contains(';') {
					has_semi = true
				}
			}
			if !has_semi {
				return error('unterminated .global declaration at line ${start + 1}')
			}
			name := extract_global_def_name(stmt)!
			defs << PtxGlobalDef{
				name:       name
				start_line: start
				end_line:   i
				body:       stmt
			}
			for j := start; j <= i; j++ {
				keep_lines[j] = false
			}
		} else {
			for k := 0; k < clean_line.len; k++ {
				if clean_line[k] == `{` {
					cur_depth++
				} else if clean_line[k] == `}` {
					cur_depth--
				}
			}
		}
		i++
	}

	if defs.len == 0 {
		return ptx, 0
	}

	// Build initial root text from all non-.global lines (.entry, .func, directives).
	mut root_buf := []string{}
	for idx, line in lines {
		if keep_lines[idx] {
			root_buf << line
		}
	}
	mut reached := map[string]bool{}
	mut refs := collect_referenced_idents(root_buf.join('\n'))
	for d in defs {
		if refs[d.name] {
			reached[d.name] = true
		}
	}

	// Fixed-point propagation through live .global initializers.
	mut changed := true
	for changed {
		changed = false
		for d in defs {
			if !reached[d.name] {
				continue
			}
			eq_pos := d.body.index('=') or { -1 }
			if eq_pos < 0 {
				continue
			}
			init_refs := collect_referenced_idents(d.body[eq_pos + 1..])
			for cand in defs {
				if !reached[cand.name] && init_refs[cand.name] {
					reached[cand.name] = true
					changed = true
				}
			}
		}
	}

	mut stripped := 0
	for d in defs {
		if reached[d.name] {
			for j := d.start_line; j <= d.end_line; j++ {
				keep_lines[j] = true
			}
		} else {
			stripped++
		}
	}

	mut out_lines := []string{cap: lines.len}
	for idx, line in lines {
		if keep_lines[idx] {
			out_lines << line
		}
	}
	return out_lines.join('\n'), stripped
}
