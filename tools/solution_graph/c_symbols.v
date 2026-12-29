// Scope: Comment/string-aware multi-line C symbol definition parser and
// conservative public API signature hasher for early-cutoff change detection.
module main

import model
import crypto.sha256
import strings

enum CTokKind {
	ident
	l_paren
	r_paren
	l_brace
	r_brace
	semi
	eq
	comma
	star
	other
}

struct CTok {
	kind CTokKind
	text string
	line int
}

fn is_c_ident_start(c u8) bool {
	return (c >= `a` && c <= `z`) || (c >= `A` && c <= `Z`) || c == `_`
}

fn is_c_ident_part(c u8) bool {
	return is_c_ident_start(c) || (c >= `0` && c <= `9`)
}

// tokenize_c_source strips /*...*/, //..., string/char literals (with escapes),
// and backslash-continued preprocessor directives while tracking line numbers.
fn tokenize_c_source(raw string) []CTok {
	mut toks := []CTok{cap: raw.len / 6 + 8}
	n := raw.len
	mut i := 0
	mut line := 1
	mut at_line_start := true

	for i < n {
		c := raw[i]
		if c == `\n` {
			line++
			at_line_start = true
			i++
			continue
		}
		if c == ` ` || c == `\t` || c == `\r` || c == `\f` || c == `\v` {
			i++
			continue
		}
		// Line comment (supports trailing backslash continuation).
		if c == `/` && i + 1 < n && raw[i + 1] == `/` {
			i += 2
			mut escaped_nl := false
			for i < n {
				ch := raw[i]
				if ch == `\n` {
					line++
					i++
					if !escaped_nl {
						at_line_start = true
						break
					}
					escaped_nl = false
					continue
				}
				if ch == `\\` {
					escaped_nl = true
				} else if ch != `\r` {
					escaped_nl = false
				}
				i++
			}
			continue
		}
		// Block comment /* ... */.
		if c == `/` && i + 1 < n && raw[i + 1] == `*` {
			i += 2
			for i < n {
				if raw[i] == `\n` {
					line++
				}
				if raw[i] == `*` && i + 1 < n && raw[i + 1] == `/` {
					i += 2
					break
				}
				i++
			}
			continue
		}
		// Preprocessor directive (# ... including backslash-continued lines).
		if at_line_start && c == `#` {
			i++
			mut escaped_nl := false
			for i < n {
				ch := raw[i]
				if ch == `\n` {
					line++
					i++
					if !escaped_nl {
						at_line_start = true
						break
					}
					escaped_nl = false
					continue
				}
				if ch == `/` && i + 1 < n && raw[i + 1] == `*` {
					i += 2
					for i < n {
						if raw[i] == `\n` {
							line++
						}
						if raw[i] == `*` && i + 1 < n && raw[i + 1] == `/` {
							i += 2
							break
						}
						i++
					}
					escaped_nl = false
					continue
				}
				if ch == `/` && i + 1 < n && raw[i + 1] == `/` {
					i += 2
					for i < n && raw[i] != `\n` {
						i++
					}
					escaped_nl = false
					continue
				}
				if ch == `\\` {
					escaped_nl = true
				} else if ch != `\r` {
					escaped_nl = false
				}
				i++
			}
			continue
		}
		at_line_start = false
		// String literal or char literal with escape sequences.
		if c == `"` || c == `'` {
			q := c
			tok_line := line
			start := i
			i++
			for i < n {
				ch := raw[i]
				if ch == `\\` && i + 1 < n {
					if raw[i + 1] == `\n` {
						line++
					}
					i += 2
					continue
				}
				if ch == `\n` {
					line++
				}
				i++
				if ch == q {
					break
				}
			}
			lit := raw[start..i]
			toks << CTok{
				kind: .other
				text: lit
				line: tok_line
			}
			continue
		}
		if is_c_ident_start(c) {
			tok_line := line
			start := i
			i++
			for i < n && is_c_ident_part(raw[i]) {
				i++
			}
			toks << CTok{
				kind: .ident
				text: raw[start..i]
				line: tok_line
			}
			continue
		}
		kind := match c {
			`(` { CTokKind.l_paren }
			`)` { CTokKind.r_paren }
			`{` { CTokKind.l_brace }
			`}` { CTokKind.r_brace }
			`;` { CTokKind.semi }
			`=` { CTokKind.eq }
			`,` { CTokKind.comma }
			`*` { CTokKind.star }
			else { CTokKind.other }
		}
		toks << CTok{
			kind: kind
			text: raw[i..i + 1]
			line: line
		}
		i++
	}
	return toks
}

fn is_c_disallowed_fn_name(name string) bool {
	return name in ['if', 'for', 'while', 'switch', 'return', 'sizeof', 'typeof', 'alignof',
		'__attribute__', '__declspec', 'decltype']
}

fn skip_c_trailing_quals(toks []CTok, start int) int {
	mut p := start
	for p < toks.len {
		t := toks[p]
		if t.kind == .ident && t.text in ['const', 'volatile', 'noexcept', 'override', 'final'] {
			p++
			continue
		}
		if t.kind == .ident && t.text in ['__attribute__', '__declspec'] {
			p++
			if p < toks.len && toks[p].kind == .l_paren {
				mut pd := 1
				p++
				for p < toks.len && pd > 0 {
					if toks[p].kind == .l_paren {
						pd++
					} else if toks[p].kind == .r_paren {
						pd--
					}
					p++
				}
			}
			continue
		}
		break
	}
	return p
}

// parse_cpu_c_symbols_from_text parses top-level C/C++ function declarations and
// definitions (including inside `extern "C" { ... }`), recording linkage qualifiers.
pub fn parse_cpu_c_symbols_from_text(raw string, is_header bool, file string) []model.CpuCSymbolInfo {
	_ = is_header
	toks := tokenize_c_source(raw)
	mut out := []model.CpuCSymbolInfo{}
	mut scope_stack := []bool{} // true = extern "C" wrapper treated as file scope
	mut brace_depth := 0
	mut stmt_start := 0
	mut i := 0

	for i < toks.len {
		t := toks[i]
		// Track `extern "C" { ... }` blocks so inner symbols remain file-scope.
		if brace_depth == scope_stack.len && t.kind == .ident && t.text == 'extern'
			&& i + 2 < toks.len && toks[i + 1].text == '"C"' && toks[i + 2].kind == .l_brace {
			scope_stack << true
			brace_depth++
			i += 3
			stmt_start = i
			continue
		}
		if t.kind == .l_brace {
			brace_depth++
			i++
			continue
		}
		if t.kind == .r_brace {
			if brace_depth > 0 {
				if scope_stack.len > 0 && brace_depth == scope_stack.len {
					scope_stack.pop()
				}
				brace_depth--
			}
			i++
			if brace_depth == scope_stack.len {
				stmt_start = i
			}
			continue
		}
		if brace_depth != scope_stack.len {
			i++
			continue
		}
		if t.kind == .semi {
			i++
			stmt_start = i
			continue
		}
		// Match `<return type / qualifiers...> <ident>( <params> ) <quals> { | ;`
		if t.kind == .ident && i + 1 < toks.len && toks[i + 1].kind == .l_paren
			&& t.text.starts_with('es_') && t.text.len > 3 && !is_c_disallowed_fn_name(t.text) {
			// Scan prefix tokens between stmt_start and i for qualifiers and disqualifiers.
			mut has_type_tok := false
			mut is_static := false
			mut is_inline := false
			mut is_extern := false
			mut disqual := false
			mut paren_in_prefix := 0
			for p := stmt_start; p < i; p++ {
				pt := toks[p]
				if pt.kind == .l_paren {
					paren_in_prefix++
					continue
				}
				if pt.kind == .r_paren {
					if paren_in_prefix > 0 {
						paren_in_prefix--
					}
					continue
				}
				if paren_in_prefix > 0 {
					continue
				}
				if pt.kind in [.eq, .comma] {
					disqual = true
					break
				}
				if pt.kind == .ident {
					match pt.text {
						'static' { is_static = true }
						'inline', '__inline', '__inline__', '__forceinline' { is_inline = true }
						'extern' { is_extern = true }
						'typedef', 'struct', 'union', 'enum', 'return' {
							if pt.text == 'typedef' || pt.text == 'return' {
								disqual = true
								break
							}
							has_type_tok = true
						}
						'__attribute__', '__declspec' {}
						else {
							has_type_tok = true
						}
					}
				} else if pt.kind == .star {
					has_type_tok = true
				}
			}
			if !disqual && has_type_tok {
				// Find matching `)` of parameter list (multi-line safe).
				mut pd := 1
				mut j := i + 2
				for j < toks.len && pd > 0 {
					if toks[j].kind == .l_paren {
						pd++
					} else if toks[j].kind == .r_paren {
						pd--
					}
					j++
				}
				if pd == 0 {
					after := skip_c_trailing_quals(toks, j)
					if after < toks.len && (toks[after].kind == .l_brace || toks[after].kind == .semi) {
						is_proto := toks[after].kind == .semi
						out << model.CpuCSymbolInfo{
							name:      t.text
							is_static: is_static
							is_inline: is_inline
							is_extern: is_extern
							is_proto:  is_proto
							file:      file
							line:      t.line
						}
						if is_proto {
							i = after + 1
							stmt_start = i
							continue
						}
						// Enter function body brace cleanly.
						brace_depth++
						i = after + 1
						continue
					}
				}
			}
		}
		i++
	}
	return out
}

// is_c_symbol_exported_for_ffi returns true if a parsed C/H symbol provides a
// callable definition usable via V C.es_* FFI across translation units.
fn is_c_symbol_exported_for_ffi(info model.CpuCSymbolInfo, is_header bool) bool {
	if info.is_proto {
		return false
	}
	if is_header {
		// Headers provide callable definitions via inline/static-inline or non-static bodies.
		return info.is_inline || !info.is_static
	}
	// .c files only export non-static, non-extern definitions across TUs.
	return !info.is_static && !info.is_extern
}

enum VApiTokKind {
	ident
	dot
	l_paren
	r_paren
	l_brace
	r_brace
	l_bracket
	r_bracket
	other
}

struct VApiTok {
	kind VApiTokKind
	text string
	line int
}

// tokenize_v_for_api_sig strips comments and string/rune literals while checking for
// balanced delimiters and flagging constructs that force conservative fallback to impl_sha256.
fn tokenize_v_for_api_sig(src string) ([]VApiTok, bool) {
	mut toks := []VApiTok{cap: src.len / 6 + 8}
	n := src.len
	mut i := 0
	mut line := 1
	mut blk_depth := 0
	mut paren_d := 0
	mut brace_d := 0
	mut bracket_d := 0

	for i < n {
		c := src[i]
		if c == `\n` {
			line++
			i++
			continue
		}
		if blk_depth > 0 {
			if c == `/` && i + 1 < n && src[i + 1] == `*` {
				blk_depth++
				i += 2
				continue
			}
			if c == `*` && i + 1 < n && src[i + 1] == `/` {
				blk_depth--
				i += 2
				continue
			}
			i++
			continue
		}
		if c == ` ` || c == `\t` || c == `\r` {
			i++
			continue
		}
		// Line comment.
		if c == `/` && i + 1 < n && src[i + 1] == `/` {
			i += 2
			for i < n && src[i] != `\n` {
				i++
			}
			continue
		}
		// Nested block comment.
		if c == `/` && i + 1 < n && src[i + 1] == `*` {
			blk_depth = 1
			i += 2
			continue
		}
		// Raw string literal r'...' or r"...".
		if c == `r` && i + 1 < n && (src[i + 1] == `'` || src[i + 1] == `"`) {
			q := src[i + 1]
			tok_line := line
			i += 2
			mut closed := false
			for i < n {
				if src[i] == `\n` {
					line++
				}
				if src[i] == q {
					i++
					closed = true
					break
				}
				i++
			}
			if !closed {
				return toks, false
			}
			toks << VApiTok{ kind: .other, text: '<str>', line: tok_line }
			continue
		}
		// String literal '...' or "..." (conservative fallback if interpolation references C.* / comptime).
		if c == `'` || c == `"` {
			q := c
			tok_line := line
			start := i
			i++
			mut closed := false
			for i < n {
				ch := src[i]
				if ch == `\\` && i + 1 < n {
					if src[i + 1] == `\n` {
						line++
					}
					i += 2
					continue
				}
				if ch == `\n` {
					line++
				}
				if ch == q {
					i++
					closed = true
					break
				}
				i++
			}
			if !closed {
				return toks, false
			}
			lit := src[start..i]
			if lit.contains('\${') && (lit.contains('C.') || lit.contains('\$if')
				|| lit.contains('\$for')) {
				return toks, false
			}
			toks << VApiTok{ kind: .other, text: lit, line: tok_line }
			continue
		}
		// Backtick rune literal.
		if c == u8(96) {
			tok_line := line
			i++
			mut closed := false
			for i < n {
				if src[i] == `\\` && i + 1 < n {
					i += 2
					continue
				}
				if src[i] == u8(96) {
					i++
					closed = true
					break
				}
				i++
			}
			if !closed {
				return toks, false
			}
			toks << VApiTok{ kind: .other, text: '<rune>', line: tok_line }
			continue
		}
		// Comptime directive ($if, $for, $else, $embed_file, $tmpl, $compile_error, $d, etc.).
		if c == `$` {
			return toks, false
		}
		if is_c_ident_start(c) {
			tok_line := line
			start := i
			i++
			for i < n && is_c_ident_part(src[i]) {
				i++
			}
			word := src[start..i]
			// Conservative fallback on globals, inline asm, or unresolved C interop.
			if word in ['__global', 'asm'] {
				return toks, false
			}
			toks << VApiTok{ kind: .ident, text: word, line: tok_line }
			continue
		}
		if c == `.` {
			if toks.len > 0 && toks[toks.len - 1].kind == .ident && toks[toks.len - 1].text == 'C' {
				return toks, false
			}
			toks << VApiTok{ kind: .dot, text: '.', line: line }
			i++
			continue
		}
		if c == `(` {
			paren_d++
			toks << VApiTok{ kind: .l_paren, text: '(', line: line }
			i++
			continue
		}
		if c == `)` {
			paren_d--
			if paren_d < 0 {
				return toks, false
			}
			toks << VApiTok{ kind: .r_paren, text: ')', line: line }
			i++
			continue
		}
		if c == `{` {
			brace_d++
			toks << VApiTok{ kind: .l_brace, text: '{', line: line }
			i++
			continue
		}
		if c == `}` {
			brace_d--
			if brace_d < 0 {
				return toks, false
			}
			toks << VApiTok{ kind: .r_brace, text: '}', line: line }
			i++
			continue
		}
		if c == `[` {
			bracket_d++
			toks << VApiTok{ kind: .l_bracket, text: '[', line: line }
			i++
			continue
		}
		if c == `]` {
			bracket_d--
			if bracket_d < 0 {
				return toks, false
			}
			toks << VApiTok{ kind: .r_bracket, text: ']', line: line }
			i++
			continue
		}
		if c == `@` && i + 1 < n && src[i + 1] == `[` {
			toks << VApiTok{ kind: .other, text: '@', line: line }
			i++
			continue
		}
		toks << VApiTok{ kind: .other, text: src[i..i + 1], line: line }
		i++
	}
	if blk_depth != 0 || paren_d != 0 || brace_d != 0 || bracket_d != 0 {
		return toks, false
	}
	return toks, true
}

// compute_api_sig_sha256 hashes the canonical public API/signature surface of a V
// source file for early-cutoff dependent invalidation. Conservatively returns impl_sha
// whenever parse_ok is false, the file is non-V/test, uses C.* / comptime / __global /
// asm / @[export:] / @[callconv:], or exhibits ambiguous/unbalanced syntax.
pub fn compute_api_sig_sha256(rel_path string, raw_src string, impl_sha string, fg model.FileGraph) string {
	if !fg.parse_ok || impl_sha.len == 0 || !rel_path.ends_with('.v') || fg.is_test
		|| fg.global_types.len > 0 || raw_src.len == 0 {
		return impl_sha
	}
	toks, clean := tokenize_v_for_api_sig(raw_src)
	if !clean {
		return impl_sha
	}
	mut sb := strings.new_builder(256)
	sb.write_string('module:${fg.module_name}\n')
	mut imps := fg.imports.clone()
	imps.sort()
	for imp in imps {
		sb.write_string('import:${imp}\n')
	}

	mut depth := 0
	mut pending_attrs := []string{}
	mut i := 0
	for i < toks.len {
		t := toks[i]
		// Capture top-level @[...] attributes immediately preceding a pub declaration.
		if depth == 0 && t.text == '@' && i + 1 < toks.len && toks[i + 1].kind == .l_bracket {
			mut bd := 0
			mut attr_sb := strings.new_builder(32)
			mut j := i
			for j < toks.len {
				attr_sb.write_string(toks[j].text)
				if toks[j].kind == .l_bracket {
					bd++
				} else if toks[j].kind == .r_bracket {
					bd--
					if bd == 0 {
						j++
						break
					}
				}
				j++
			}
			attr_txt := attr_sb.str()
			if attr_txt.contains('export:') || attr_txt.contains('callconv:') {
				return impl_sha
			}
			pending_attrs << attr_txt
			i = j
			continue
		}
		if depth == 0 && t.kind == .ident && t.text == 'pub' {
			for a in pending_attrs {
				sb.write_string('attr:${a}\n')
			}
			pending_attrs.clear()
			if i + 1 >= toks.len || toks[i + 1].kind != .ident {
				return impl_sha
			}
			decl_kw := toks[i + 1].text
			if decl_kw == 'fn' {
				// Hash full signature tokens up to `{` (or next top-level decl/EOF if bodyless),
				// excluding the function body so private implementation edits preserve the digest.
				mut sig_sb := strings.new_builder(64)
				mut j := i
				mut pd := 0
				mut found_body := false
				for j < toks.len {
					tj := toks[j]
					if tj.kind == .l_brace && pd == 0 {
						found_body = true
						break
					}
					if j > i + 1 && pd == 0 && tj.line > toks[j - 1].line
						&& tj.kind == .ident && tj.text in ['pub', 'fn', 'struct', 'enum', 'interface', 'type', 'const'] {
						break
					}
					if tj.kind == .l_paren {
						pd++
					} else if tj.kind == .r_paren {
						pd--
					}
					if j > i {
						sig_sb.write_u8(` `)
					}
					sig_sb.write_string(tj.text)
					j++
				}
				if pd != 0 {
					return impl_sha
				}
				sb.write_string('sig:${sig_sb.str()}\n')
				if found_body {
					depth++
					i = j + 1
				} else {
					i = j
				}
				continue
			} else if decl_kw in ['struct', 'enum', 'interface'] {
				// Hash entire declaration including fields/variants/methods.
				mut decl_sb := strings.new_builder(128)
				mut j := i
				mut bd := 0
				mut saw_open := false
				for j < toks.len {
					tj := toks[j]
					if j > i {
						decl_sb.write_u8(` `)
					}
					decl_sb.write_string(tj.text)
					if tj.kind == .l_brace {
						bd++
						saw_open = true
					} else if tj.kind == .r_brace {
						bd--
						if saw_open && bd == 0 {
							j++
							break
						}
					}
					j++
				}
				if bd != 0 {
					return impl_sha
				}
				sb.write_string('decl:${decl_sb.str()}\n')
				i = j
				continue
			} else if decl_kw == 'const' {
				mut decl_sb := strings.new_builder(64)
				mut j := i
				start_line := t.line
				if i + 2 < toks.len && toks[i + 2].kind == .l_paren {
					mut pd := 0
					for j < toks.len {
						tj := toks[j]
						if j > i {
							decl_sb.write_u8(` `)
						}
						decl_sb.write_string(tj.text)
						if tj.kind == .l_paren {
							pd++
						} else if tj.kind == .r_paren {
							pd--
							if pd == 0 {
								j++
								break
							}
						}
						j++
					}
					if pd != 0 {
						return impl_sha
					}
				} else {
					mut pd := 0
					mut bd := 0
					mut brd := 0
					for j < toks.len {
						tj := toks[j]
						if j > i + 1 && pd == 0 && bd == 0 && brd == 0 && tj.line > start_line
							&& tj.kind == .ident
							&& tj.text in ['pub', 'fn', 'struct', 'enum', 'interface', 'type', 'const']
							&& !is_v_cont_op(toks[j - 1].text) {
							break
						}
						if j > i + 1 && pd == 0 && bd == 0 && brd == 0 && tj.line > toks[j - 1].line {
							if is_v_cont_op(toks[j - 1].text) || is_v_cont_op(tj.text) {
								// Multi-line operator continuation: keep hashing continuation tokens.
							} else {
								break
							}
						}
						if j > i {
							decl_sb.write_u8(` `)
						}
						decl_sb.write_string(tj.text)
						match tj.kind {
							.l_paren { pd++ }
							.r_paren { pd-- }
							.l_brace { bd++ }
							.r_brace { bd-- }
							.l_bracket { brd++ }
							.r_bracket { brd-- }
							else {}
						}
						j++
					}
					if pd != 0 || bd != 0 || brd != 0 {
						return impl_sha
					}
				}
				sb.write_string('const:${decl_sb.str()}\n')
				i = j
				continue
			} else if decl_kw == 'type' {
				mut decl_sb := strings.new_builder(64)
				mut j := i
				mut pd := 0
				mut bd := 0
				mut brd := 0
				for j < toks.len {
					tj := toks[j]
					if j > i + 1 && pd == 0 && bd == 0 && brd == 0 && tj.line > toks[j - 1].line {
						if is_v_cont_op(toks[j - 1].text) || is_v_cont_op(tj.text) {
							// Multi-line operator/sum-type continuation: keep hashing continuation tokens.
						} else {
							break
						}
					}
					if j > i {
						decl_sb.write_u8(` `)
					}
					decl_sb.write_string(tj.text)
					match tj.kind {
						.l_paren { pd++ }
						.r_paren { pd-- }
						.l_brace { bd++ }
						.r_brace { bd-- }
						.l_bracket { brd++ }
						.r_bracket { brd-- }
						else {}
					}
					j++
				}
				if pd != 0 || bd != 0 || brd != 0 {
					return impl_sha
				}
				sb.write_string('type:${decl_sb.str()}\n')
				i = j
				continue
			} else {
				return impl_sha
			}
		}
		if depth == 0 && pending_attrs.len > 0 {
			pending_attrs.clear()
		}
		if t.kind == .l_brace {
			depth++
		} else if t.kind == .r_brace {
			depth--
			if depth < 0 {
				return impl_sha
			}
		}
		i++
	}
	return sha256.hexhash(sb.str())
}

fn is_v_cont_op(tok string) bool {
	return tok in ['+', '-', '*', '/', '%', '|', '&', '^', '=', ',', '?', ':', '!', '<', '>', '.']
}
