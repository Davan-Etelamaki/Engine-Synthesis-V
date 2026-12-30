// Scope: Sound fail-closed file-level transitive V dependency closure and
// zero-bust legacy mega-bundle pass-receipt promotion for es_test_runner.
// Isolates edits to unrelated files inside high-fan-in packages (e.g.
// src/sys/http_pinned.c.v) while guaranteeing full invalidation on cross-file
// methods, static methods, fn init()/__global roots, #flag/#include/#insert/
// #pkgconfig directives (at any brace/$if depth), [pub] fn/struct C.* decls,
// selective imports, comptime reflection, and unresolvable symbols.
module main

import crypto.sha256
import os
import strings

struct VQualifiedRef {
	mod_path string
	sym      string
}

struct VFileSymMeta {
	import_aliases       map[string]string
	selective_refs       []VQualifiedRef
	unparsed_import_mods []string
	defined_syms         []string
	method_recv_types    []string
	qualified_refs       []VQualifiedRef
	bare_idents          []string
	c_refs               []string
	directive_sig        string
	is_always_root       bool
	has_c_interop        bool
	has_comptime_reflect bool
}

struct VPackageSymIndex {
	pkg             string
	v_files         []string
	non_v_files     []string
	always_roots    []string
	c_v_files       []string
	sym_to_files    map[string][]string
	recv_to_files   map[string][]string
	directives_hash string
}

struct VDepGraph {
	file_hash     map[string]string
	file_sym_meta map[string]VFileSymMeta
	pkg_index     map[string]VPackageSymIndex
	mod_to_pkg    map[string]string
}

struct VFileClosureResult {
	reached_files []string
	reached_pkgs  []string
	v_dep_hash    string
}

fn is_v_ident_start(ch u8) bool {
	return (ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) || ch == `_`
}

fn is_v_ident_cont(ch u8) bool {
	return is_v_ident_start(ch) || (ch >= `0` && ch <= `9`)
}

// is_v_keyword_skip returns true ONLY for true V reserved keywords and builtin
// primitive type keywords (never valid user identifiers like data/error/index/str/len/cap/err).
fn is_v_keyword_skip(s string) bool {
	if s.len == 0 || s == '_' {
		return true
	}
	return s in ['as', 'asm', 'assert', 'atomic', 'break', 'const', 'continue', 'defer', 'else',
		'enum', 'false', 'fn', 'for', 'go', 'goto', 'if', 'implements', 'import', 'in', 'interface',
		'is', 'isreftype', 'lock', 'match', 'module', 'mut', 'nil', 'none', 'or', 'pub', 'return',
		'rlock', 'select', 'shared', 'sizeof', 'spawn', 'static', 'struct', 'true', 'type',
		'typeof', 'union', 'unsafe', 'volatile', '__global', '__offsetof', 'bool', 'byte', 'char',
		'f32', 'f64', 'i8', 'i16', 'i32', 'i64', 'int', 'isize', 'rune', 'string', 'u8', 'u16',
		'u32', 'u64', 'usize', 'voidptr']
}

// strip_leading_v_comments_and_attrs strips leading single-line `/* ... */`
// comments and `@[...]` attributes (respecting quoted strings inside `@[...]`).
fn strip_leading_v_comments_and_attrs(s string) string {
	mut cur := s.trim_space()
	for {
		if cur.starts_with('/*') {
			mut depth := 1
			mut i := 2
			for i < cur.len && depth > 0 {
				if cur[i] == `/` && i + 1 < cur.len && cur[i + 1] == `*` {
					depth++
					i += 2
					continue
				}
				if cur[i] == `*` && i + 1 < cur.len && cur[i + 1] == `/` {
					depth--
					i += 2
					continue
				}
				i++
			}
			if depth > 0 {
				break
			}
			cur = cur[i..].trim_space()
			continue
		}
		if cur.starts_with('@[') {
			mut i := 2
			mut q := u8(0)
			mut bdepth := 1
			for i < cur.len && bdepth > 0 {
				c := cur[i]
				if q != 0 {
					if c == `\\` && i + 1 < cur.len {
						i += 2
						continue
					}
					if c == q {
						q = 0
					}
					i++
					continue
				}
				if c == `'` || c == `"` || c == `\`` {
					q = c
				} else if c == `[` {
					bdepth++
				} else if c == `]` {
					bdepth--
				}
				i++
			}
			if bdepth > 0 {
				break
			}
			cur = cur[i..].trim_space()
			continue
		}
		break
	}
	return cur
}

// strip_line_trailing_comment strips an unquoted `//` comment from a single line.
fn strip_line_trailing_comment(line string) string {
	mut q := u8(0)
	mut raw_q := false
	mut i := 0
	for i < line.len {
		c := line[i]
		if q != 0 {
			if !raw_q && c == `\\` && i + 1 < line.len {
				i += 2
				continue
			}
			if c == q {
				q = 0
				raw_q = false
			}
			i++
			continue
		}
		if c == `/` && i + 1 < line.len && line[i + 1] == `/` {
			return line[..i]
		}
		if c == `'` || c == `"` || c == `\`` {
			raw_q = (c == `'` || c == `"`) && i > 0 && line[i - 1] == `r`
				&& (i == 1 || !is_v_ident_cont(line[i - 2]))
			q = c
		}
		i++
	}
	return line
}

// find_matching_rparen_line returns the index of the `)` balancing `(` at
// open_idx on a single line (respecting quotes), or -1 if unclosed on this line.
fn find_matching_rparen_line(line string, open_idx int) int {
	mut q := u8(0)
	mut raw_q := false
	mut pdepth := 0
	mut i := open_idx
	for i < line.len {
		c := line[i]
		if q != 0 {
			if !raw_q && c == `\\` && i + 1 < line.len {
				i += 2
				continue
			}
			if c == q {
				q = 0
				raw_q = false
			}
			i++
			continue
		}
		if c == `'` || c == `"` || c == `\`` {
			raw_q = (c == `'` || c == `"`) && i > 0 && line[i - 1] == `r`
				&& (i == 1 || !is_v_ident_cont(line[i - 2]))
			q = c
		} else if c == `(` {
			pdepth++
		} else if c == `)` {
			pdepth--
			if pdepth == 0 {
				return i
			}
		}
		i++
	}
	return -1
}

fn parse_recv_base_type(recv_part string) string {
	mut toks := recv_part.fields()
	if toks.len == 0 {
		return ''
	}
	mut raw := toks[toks.len - 1]
	for raw.len > 0 {
		if raw.starts_with('&') || raw.starts_with('?') || raw.starts_with('!') {
			raw = raw[1..]
		} else if raw.starts_with('[]') {
			raw = raw[2..]
		} else if raw.starts_with('[') {
			if rb := raw.index(']') {
				raw = raw[rb + 1..]
			} else {
				break
			}
		} else {
			break
		}
	}
	if lb := raw.index('[') {
		raw = raw[..lb]
	}
	if dot := raw.last_index('.') {
		raw = raw[dot + 1..]
	}
	id := read_ident(raw, 0)
	return if id.len > 0 && id == raw { id } else { '' }
}

fn parse_single_v_import(trimmed string, mut import_aliases map[string]string, mut selective_refs []VQualifiedRef, mut unparsed_mods []string) {
	if !trimmed.starts_with('import ') {
		return
	}
	mut rest := trimmed[7..]
	if ci := rest.index('//') {
		rest = rest[..ci]
	}
	if bi := rest.index('/*') {
		rest = rest[..bi]
	}
	rest = rest.trim_space()
	if rest.len == 0 {
		return
	}
	if lb := rest.index('{') {
		mod_part := rest[..lb].trim_space()
		rb := rest.index_after('}', lb + 1) or { -1 }
		mod_toks := mod_part.fields()
		if mod_toks.len == 0 {
			return
		}
		mod_path := mod_toks[0]
		if rb <= lb {
			if mod_path !in unparsed_mods {
				unparsed_mods << mod_path
			}
			return
		}
		inner := rest[lb + 1..rb]
		mut added := 0
		for part in inner.split(',') {
			sym := part.trim_space()
			if sym.len == 0 {
				continue
			}
			if sym.contains(' as ') {
				stoks := sym.fields()
				if stoks.len >= 1 && is_valid_import_ident(stoks[0]) {
					selective_refs << VQualifiedRef{
						mod_path: mod_path
						sym:      stoks[0]
					}
					added++
				} else if mod_path !in unparsed_mods {
					unparsed_mods << mod_path
				}
			} else if is_valid_import_ident(sym) {
				selective_refs << VQualifiedRef{
					mod_path: mod_path
					sym:      sym
				}
				added++
			} else if mod_path !in unparsed_mods {
				unparsed_mods << mod_path
			}
		}
		if added == 0 && mod_path !in unparsed_mods {
			unparsed_mods << mod_path
		}
		if mod_toks.len == 1 {
			parts := mod_path.split('.')
			if parts.len > 0 && is_valid_import_ident(parts[parts.len - 1]) {
				import_aliases[parts[parts.len - 1]] = mod_path
			}
		} else if mod_toks.len == 3 && mod_toks[1] == 'as' && is_valid_import_ident(mod_toks[2]) {
			import_aliases[mod_toks[2]] = mod_path
		}
		return
	}
	ok_s, _, mod_path, alias := parse_simple_import_line(trimmed)
	if ok_s {
		import_aliases[alias] = mod_path
		return
	}
	toks := rest.fields()
	if toks.len > 0 && toks[0].len > 0 && toks[0] !in unparsed_mods {
		unparsed_mods << toks[0]
	}
}

fn parse_v_import_stmt(trimmed string, mut import_aliases map[string]string, mut selective_refs []VQualifiedRef, mut unparsed_mods []string) {
	clean := strip_line_trailing_comment(trimmed).trim_space()
	if !clean.contains(';') {
		parse_single_v_import(clean, mut import_aliases, mut selective_refs, mut unparsed_mods)
		return
	}
	for seg in clean.split(';') {
		s := seg.trim_space()
		if s.starts_with('import ') {
			parse_single_v_import(s, mut import_aliases, mut selective_refs, mut unparsed_mods)
		}
	}
}

fn vdep_add_unique(sym string, mut out []string, mut seen map[string]bool) {
	if sym.len > 0 && !seen[sym] {
		seen[sym] = true
		out << sym
	}
}

fn vdep_enqueue_file(rel string, mut visited_files map[string]bool, mut q []string) {
	if rel.len > 0 && !visited_files[rel] {
		visited_files[rel] = true
		q << rel
	}
}

fn (g &VDepGraph) vdep_mark_pkg_full(pkg string, mut visited_pkgs map[string]bool, mut full_pkgs map[string]bool, mut visited_files map[string]bool, mut q []string) {
	visited_pkgs[pkg] = true
	if full_pkgs[pkg] {
		return
	}
	full_pkgs[pkg] = true
	if pidx := g.pkg_index[pkg] {
		for vf in pidx.v_files {
			vdep_enqueue_file(vf, mut visited_files, mut q)
		}
	}
}

fn (g &VDepGraph) vdep_touch_pkg_roots(pkg string, mut visited_pkgs map[string]bool, mut visited_files map[string]bool, mut q []string) {
	visited_pkgs[pkg] = true
	if pidx := g.pkg_index[pkg] {
		for ar in pidx.always_roots {
			vdep_enqueue_file(ar, mut visited_files, mut q)
		}
	}
}

fn is_v_c_directive_line(trimmed string) bool {
	return trimmed.starts_with('#flag ') || trimmed.starts_with('#flag\t')
		|| trimmed.starts_with('#include ') || trimmed.starts_with('#include\t')
		|| trimmed.starts_with('#insert ') || trimmed.starts_with('#insert\t')
		|| trimmed.starts_with('#pkgconfig ') || trimmed.starts_with('#pkgconfig\t')
}

fn extract_c_decl_symbol(decl string) string {
	if decl.starts_with('fn C.') {
		c := read_ident(decl, 5)
		return if c.len > 0 { 'C.${c}' } else { '' }
	}
	if decl.starts_with('pub fn C.') {
		c := read_ident(decl, 9)
		return if c.len > 0 { 'C.${c}' } else { '' }
	}
	if decl.starts_with('struct C.') {
		c := read_ident(decl, 9)
		return if c.len > 0 { 'C.${c}' } else { '' }
	}
	if decl.starts_with('pub struct C.') {
		c := read_ident(decl, 13)
		return if c.len > 0 { 'C.${c}' } else { '' }
	}
	return ''
}

fn extract_v_file_sym_meta(data []u8) VFileSymMeta {
	mut import_aliases := map[string]string{}
	mut selective_refs := []VQualifiedRef{}
	mut unparsed_mods := []string{}
	mut defined_syms := []string{}
	mut def_seen := map[string]bool{}
	mut recv_types := []string{}
	mut recv_seen := map[string]bool{}
	mut qual_refs := []VQualifiedRef{}
	mut qref_seen := map[string]bool{}
	mut bare_idents := []string{}
	mut bare_seen := map[string]bool{}
	mut c_refs := []string{}
	mut cref_seen := map[string]bool{}
	mut dir_lines := []string{}
	mut is_always_root := false
	mut has_c_interop := false
	mut has_comptime_reflect := false

	n := data.len
	mut i := 0
	mut depth := 0
	mut bc := 0
	mut in_const_block := false
	mut quote := u8(0)
	mut raw_quote := false
	mut interp_quotes := []u8{}
	mut interp_raw := []bool{}
	mut interp_depths := []int{}
	for i < n {
		line_start := i
		for i < n && data[i] != `\n` {
			i++
		}
		line_end := i
		if i < n {
			i++
		}
		if line_end <= line_start {
			continue
		}
		raw_line := unsafe { tos(&data[line_start], line_end - line_start) }
		trimmed := raw_line.trim_space()
		mut is_directive := false

		// Extract C directives and [pub] fn/struct C.* at ANY brace depth (e.g. inside $if cuda ? { ... }).
		if bc == 0 && quote == 0 && interp_depths.len == 0 && trimmed.len > 0
			&& !trimmed.starts_with('//') {
			if is_v_c_directive_line(trimmed) {
				is_directive = true
				has_c_interop = true
				dir_lines << trimmed.clone()
			} else {
				decl_any := strip_leading_v_comments_and_attrs(trimmed)
				csym := extract_c_decl_symbol(decl_any)
				if csym.len > 0 {
					has_c_interop = true
					vdep_add_unique(csym, mut defined_syms, mut def_seen)
				}
			}
		}

		if depth == 0 && bc == 0 && quote == 0 && interp_depths.len == 0 && trimmed.len > 0
			&& !trimmed.starts_with('//') && !is_directive {
			if in_const_block {
				clean_cb := strip_line_trailing_comment(trimmed).trim_space()
				if clean_cb.starts_with(')') {
					in_const_block = false
				} else {
					cname := read_ident(clean_cb, 0)
					if cname.len > 0 {
						vdep_add_unique(cname, mut defined_syms, mut def_seen)
					}
				}
			} else if trimmed.starts_with('import ') {
				parse_v_import_stmt(trimmed, mut import_aliases, mut selective_refs, mut
					unparsed_mods)
				if trimmed.contains('v.reflection') {
					has_comptime_reflect = true
				}
			} else {
				decl := strip_leading_v_comments_and_attrs(trimmed)
				if decl.starts_with('__global') {
					is_always_root = true
				} else if decl.starts_with('fn ') || decl.starts_with('pub fn ') {
					if extract_c_decl_symbol(decl).len == 0 {
						mut pos := if decl.starts_with('pub fn ') { 7 } else { 3 }
						pos = skip_ws(decl, pos)
						if pos < decl.len && decl[pos] == `(` {
							close_idx := decl.index_after(')', pos) or { -1 }
							if close_idx > pos {
								recv_base := parse_recv_base_type(decl[pos + 1..close_idx])
								if recv_base.len > 0 {
									vdep_add_unique(recv_base, mut recv_types, mut recv_seen)
								}
							}
						} else if pos < decl.len {
							fname := read_ident(decl, pos)
							if fname == 'init' {
								is_always_root = true
							} else if fname.len > 0 {
								after_pos := pos + fname.len
								if after_pos < decl.len && decl[after_pos] == `.` {
									vdep_add_unique(fname, mut recv_types, mut recv_seen)
									vdep_add_unique(fname, mut defined_syms, mut def_seen)
								} else {
									vdep_add_unique(fname, mut defined_syms, mut def_seen)
								}
							}
						}
					}
				} else if decl.starts_with('struct ') || decl.starts_with('pub struct ') {
					if extract_c_decl_symbol(decl).len == 0 {
						pos := skip_ws(decl, if decl.starts_with('pub ') { 11 } else { 7 })
						vdep_add_unique(read_ident(decl, pos), mut defined_syms, mut def_seen)
					}
				} else if decl.starts_with('enum ') || decl.starts_with('pub enum ') {
					pos := skip_ws(decl, if decl.starts_with('pub ') { 9 } else { 5 })
					vdep_add_unique(read_ident(decl, pos), mut defined_syms, mut def_seen)
				} else if decl.starts_with('type ') || decl.starts_with('pub type ') {
					pos := skip_ws(decl, if decl.starts_with('pub ') { 9 } else { 5 })
					vdep_add_unique(read_ident(decl, pos), mut defined_syms, mut def_seen)
				} else if decl.starts_with('interface ') || decl.starts_with('pub interface ') {
					pos := skip_ws(decl, if decl.starts_with('pub ') { 14 } else { 10 })
					vdep_add_unique(read_ident(decl, pos), mut defined_syms, mut def_seen)
				} else if decl.starts_with('const ') || decl.starts_with('pub const ') {
					clean_decl := strip_line_trailing_comment(decl).trim_space()
					pos := skip_ws(clean_decl, if clean_decl.starts_with('pub ') { 10 } else { 6 })
					if pos < clean_decl.len && clean_decl[pos] == `(` {
						rp := find_matching_rparen_line(clean_decl, pos)
						if rp > pos {
							inner := clean_decl[pos + 1..rp]
							for part in inner.split(';') {
								p := part.trim_space()
								cname := read_ident(p, 0)
								if cname.len > 0 {
									vdep_add_unique(cname, mut defined_syms, mut def_seen)
								}
							}
						} else {
							in_const_block = true
							after_lp := clean_decl[pos + 1..].trim_space()
							if after_lp.len > 0 {
								for part in after_lp.split(';') {
									p := part.trim_space()
									cname := read_ident(p, 0)
									if cname.len > 0 {
										vdep_add_unique(cname, mut defined_syms, mut def_seen)
									}
								}
							}
						}
					} else {
						vdep_add_unique(read_ident(clean_decl, pos), mut defined_syms, mut def_seen)
					}
				}
			}
		}

		skip_scan := is_directive || (depth == 0 && bc == 0 && quote == 0 && interp_depths.len == 0
			&& (trimmed.starts_with('import ') || trimmed.starts_with('module ')))
		mut j := 0
		llen := raw_line.len
		for j < llen {
			c := raw_line[j]
			if quote != 0 {
				if !raw_quote && c == `\\` && j + 1 < llen {
					j += 2
					continue
				}
				if !raw_quote && quote != `\`` && c == `$` && j + 1 < llen && raw_line[j + 1] == `{` {
					interp_quotes << quote
					interp_raw << raw_quote
					interp_depths << 0
					quote = 0
					raw_quote = false
					j += 2
					continue
				}
				if c == quote {
					quote = 0
					raw_quote = false
				}
				j++
				continue
			}
			if bc > 0 {
				if c == `/` && j + 1 < llen && raw_line[j + 1] == `*` {
					bc++
					j += 2
					continue
				}
				if c == `*` && j + 1 < llen && raw_line[j + 1] == `/` {
					bc--
					j += 2
					continue
				}
				j++
				continue
			}
			if c == `/` && j + 1 < llen && raw_line[j + 1] == `/` {
				break
			}
			if c == `/` && j + 1 < llen && raw_line[j + 1] == `*` {
				bc++
				j += 2
				continue
			}
			if c == `'` || c == `"` || c == `\`` {
				raw_quote = (c == `'` || c == `"`) && j > 0 && raw_line[j - 1] == `r`
					&& (j == 1 || !is_v_ident_cont(raw_line[j - 2]))
				quote = c
				j++
				continue
			}
			if c == `{` {
				if interp_depths.len > 0 {
					interp_depths[interp_depths.len - 1]++
				} else {
					depth++
				}
				j++
				continue
			}
			if c == `}` {
				if interp_depths.len > 0 {
					top := interp_depths.len - 1
					if interp_depths[top] == 0 {
						quote = interp_quotes.pop()
						raw_quote = interp_raw.pop()
						_ = interp_depths.pop()
						j++
						continue
					}
					interp_depths[top]--
				} else if depth > 0 {
					depth--
				}
				j++
				continue
			}
			if skip_scan {
				j++
				continue
			}
			if c == `$` && j + 4 <= llen && raw_line[j + 1] == `f` && raw_line[j + 2] == `o`
				&& raw_line[j + 3] == `r`
				&& (j + 4 == llen || !is_v_ident_cont(raw_line[j + 4])) {
				has_comptime_reflect = true
				j += 4
				continue
			}
			if is_v_ident_start(c) {
				prev_dot := j > 0 && raw_line[j - 1] == `.`
				start := j
				j++
				for j < llen && is_v_ident_cont(raw_line[j]) {
					j++
				}
				tok := raw_line[start..j]
				if !prev_dot && j + 1 < llen && raw_line[j] == `.` && is_v_ident_start(raw_line[j + 1]) {
					if tok == 'C' {
						mut k := j + 1
						for k < llen && is_v_ident_cont(raw_line[k]) {
							k++
						}
						csym := 'C.' + raw_line[j + 1..k].clone()
						vdep_add_unique(csym, mut c_refs, mut cref_seen)
						vdep_add_unique(csym, mut bare_idents, mut bare_seen)
						j = k
						continue
					}
					if mod_path := import_aliases[tok] {
						mut k := j + 1
						for k < llen && is_v_ident_cont(raw_line[k]) {
							k++
						}
						sym := raw_line[j + 1..k].clone()
						qk := '${mod_path}:${sym}'
						if !qref_seen[qk] {
							qref_seen[qk] = true
							qual_refs << VQualifiedRef{
								mod_path: mod_path
								sym:      sym
							}
						}
						// Also record tok in bare_idents in case an import alias is shadowed locally.
						if !is_v_keyword_skip(tok) {
							vdep_add_unique(tok.clone(), mut bare_idents, mut bare_seen)
						}
						j = k
						continue
					}
				}
				if !prev_dot && !is_v_keyword_skip(tok) {
					vdep_add_unique(tok.clone(), mut bare_idents, mut bare_seen)
				}
				continue
			}
			j++
		}
	}

	dir_lines.sort()
	dir_sig := if dir_lines.len > 0 {
		sha256.sum(dir_lines.join('\n').bytes()).hex()
	} else {
		''
	}
	return VFileSymMeta{
		import_aliases:       import_aliases
		selective_refs:       selective_refs
		unparsed_import_mods: unparsed_mods
		defined_syms:         defined_syms
		method_recv_types:    recv_types
		qualified_refs:       qual_refs
		bare_idents:          bare_idents
		c_refs:               c_refs
		directive_sig:        dir_sig
		is_always_root:       is_always_root
		has_c_interop:        has_c_interop
		has_comptime_reflect: has_comptime_reflect
	}
}

fn build_v_dep_graph(file_hash map[string]string, file_sym_meta map[string]VFileSymMeta, pkg_non_test_files map[string][]string, mod_to_pkg map[string]string) VDepGraph {
	mut pkg_index := map[string]VPackageSymIndex{}
	for pkg, flist in pkg_non_test_files {
		mut v_files := []string{cap: flist.len}
		mut non_v := []string{}
		for f in flist {
			if f.ends_with('.v') {
				v_files << f
			} else {
				non_v << f
			}
		}
		v_files.sort()
		non_v.sort()
		mut always_roots := []string{}
		mut c_v_files := []string{}
		mut sym_to_files := map[string][]string{}
		mut recv_to_files := map[string][]string{}
		mut dir_sb := strings.new_builder(v_files.len * 80)
		for vf in v_files {
			meta := file_sym_meta[vf] or { continue }
			if meta.is_always_root {
				always_roots << vf
			}
			if vf.ends_with('.c.v') || meta.has_c_interop {
				c_v_files << vf
			}
			if meta.directive_sig.len > 0 {
				dir_sb.write_string('${vf}:${meta.directive_sig}\n')
			}
			for sym in meta.defined_syms {
				if vf !in sym_to_files[sym] {
					sym_to_files[sym] << vf
				}
			}
			for rt in meta.method_recv_types {
				if vf !in recv_to_files[rt] {
					recv_to_files[rt] << vf
				}
			}
		}
		dir_h := if dir_sb.len > 0 { sha256.sum(dir_sb.str().bytes()).hex() } else { '' }
		pkg_index[pkg] = VPackageSymIndex{
			pkg:             pkg
			v_files:         v_files
			non_v_files:     non_v
			always_roots:    always_roots
			c_v_files:       c_v_files
			sym_to_files:    sym_to_files
			recv_to_files:   recv_to_files
			directives_hash: dir_h
		}
	}
	return VDepGraph{
		file_hash:     file_hash
		file_sym_meta: file_sym_meta
		pkg_index:     pkg_index
		mod_to_pkg:    mod_to_pkg
	}
}

fn (g &VDepGraph) compute_v_file_closure(own_pkgs []string, member_files []string, file_imports map[string][]string) VFileClosureResult {
	mut visited_files := map[string]bool{}
	mut member_set := map[string]bool{}
	mut visited_pkgs := map[string]bool{}
	mut full_pkgs := map[string]bool{}
	mut q := []string{cap: member_files.len + 32}

	for mf in member_files {
		member_set[mf] = true
		vdep_enqueue_file(mf, mut visited_files, mut q)
	}
	for op in own_pkgs {
		g.vdep_mark_pkg_full(op, mut visited_pkgs, mut full_pkgs, mut visited_files, mut q)
	}

	mut qi := 0
	for qi < q.len {
		cur := q[qi]
		qi++
		meta := g.file_sym_meta[cur] or { continue }
		cur_pkg := os.dir(cur)

		// Intra-package closure for reached non-test .v files inside imported packages.
		if !member_set[cur] && !full_pkgs[cur_pkg] {
			if pidx := g.pkg_index[cur_pkg] {
				for def_sym in meta.defined_syms {
					if rfiles := pidx.recv_to_files[def_sym] {
						for rf in rfiles {
							vdep_enqueue_file(rf, mut visited_files, mut q)
						}
					}
				}
				for ident in meta.bare_idents {
					if sfiles := pidx.sym_to_files[ident] {
						for sf in sfiles {
							vdep_enqueue_file(sf, mut visited_files, mut q)
						}
					}
					if rfiles := pidx.recv_to_files[ident] {
						for rf in rfiles {
							vdep_enqueue_file(rf, mut visited_files, mut q)
						}
					}
				}
				// Fail closed on unmapped C.<sym> references: pull all C-interop files of cur_pkg.
				for cref in meta.c_refs {
					if cref !in pidx.sym_to_files {
						for cf in pidx.c_v_files {
							vdep_enqueue_file(cf, mut visited_files, mut q)
						}
						break
					}
				}
			}
		}

		for imp in file_imports[cur] {
			if tpkg := g.mod_to_pkg[imp] {
				if meta.has_comptime_reflect {
					g.vdep_mark_pkg_full(tpkg, mut visited_pkgs, mut full_pkgs, mut visited_files, mut
						q)
				} else {
					g.vdep_touch_pkg_roots(tpkg, mut visited_pkgs, mut visited_files, mut q)
				}
			}
		}
		for umod in meta.unparsed_import_mods {
			if tpkg := g.mod_to_pkg[umod] {
				g.vdep_mark_pkg_full(tpkg, mut visited_pkgs, mut full_pkgs, mut visited_files, mut
					q)
			}
		}

		for ref in meta.qualified_refs {
			tpkg := g.mod_to_pkg[ref.mod_path] or { continue }
			g.vdep_touch_pkg_roots(tpkg, mut visited_pkgs, mut visited_files, mut q)
			if full_pkgs[tpkg] {
				continue
			}
			pidx := g.pkg_index[tpkg] or { continue }
			mut matched := false
			if sfiles := pidx.sym_to_files[ref.sym] {
				for sf in sfiles {
					vdep_enqueue_file(sf, mut visited_files, mut q)
				}
				matched = true
			}
			if rfiles := pidx.recv_to_files[ref.sym] {
				for rf in rfiles {
					vdep_enqueue_file(rf, mut visited_files, mut q)
				}
				matched = true
			}
			if !matched {
				g.vdep_mark_pkg_full(tpkg, mut visited_pkgs, mut full_pkgs, mut visited_files, mut
					q)
			}
		}
		for ref in meta.selective_refs {
			tpkg := g.mod_to_pkg[ref.mod_path] or { continue }
			g.vdep_touch_pkg_roots(tpkg, mut visited_pkgs, mut visited_files, mut q)
			if full_pkgs[tpkg] {
				continue
			}
			pidx := g.pkg_index[tpkg] or { continue }
			mut matched := false
			if sfiles := pidx.sym_to_files[ref.sym] {
				for sf in sfiles {
					vdep_enqueue_file(sf, mut visited_files, mut q)
				}
				matched = true
			}
			if rfiles := pidx.recv_to_files[ref.sym] {
				for rf in rfiles {
					vdep_enqueue_file(rf, mut visited_files, mut q)
				}
				matched = true
			}
			if !matched {
				g.vdep_mark_pkg_full(tpkg, mut visited_pkgs, mut full_pkgs, mut visited_files, mut
					q)
			}
		}
	}

	mut reached_files := []string{cap: visited_files.len}
	for rel, _ in visited_files {
		if !member_set[rel] {
			reached_files << rel
		}
	}
	reached_files.sort()

	mut reached_pkgs := visited_pkgs.keys()
	reached_pkgs.sort()

	mut sb := strings.new_builder(reached_files.len * 80 + reached_pkgs.len * 80)
	for rf in reached_files {
		if h := g.file_hash[rf] {
			sb.write_string('f:${rf}:${h}\n')
		}
	}
	for rp in reached_pkgs {
		if pidx := g.pkg_index[rp] {
			if pidx.directives_hash.len > 0 {
				sb.write_string('d:${rp}:${pidx.directives_hash}\n')
			}
			for nv in pidx.non_v_files {
				if h := g.file_hash[nv] {
					sb.write_string('a:${nv}:${h}\n')
				}
			}
		}
	}
	return VFileClosureResult{
		reached_files: reached_files
		reached_pkgs:  reached_pkgs
		v_dep_hash:    sha256.sum(sb.str().bytes()).hex()
	}
}

// collect_legacy_mega_verified_files checks whether any pre-upgrade coarse
// mega-bundle pass receipt still matches the exact current source tree verbatim.
// Never promotes legacy receipts for src/server/admin consumers because legacy
// keys did not bind web_admin_hash for src/server/admin.
fn collect_legacy_mega_verified_files(cfg RunnerConfig, test_files []string, file_hash map[string]string, file_imports map[string][]string, file_excl_gpu map[string]bool, pkg_imports map[string][]string, pkg_hash map[string]string, pkg_non_test_files map[string][]string, mod_to_pkg map[string]string, dep_graph DepGraph, web_admin_hash string, compiler_ver string, timings map[string]TimingRecord, pass_dir string, obj_idx ObjSymIndex, base_env map[string]string) map[string]bool {
	mut verified := map[string]bool{}
	if cfg.mode != 'cpu' && cfg.mode != 'gpu' {
		return verified
	}
	legacy_specs := plan_legacy_mega_bundles(cfg.repo, test_files, cfg.mode, file_excl_gpu,
		timings)
	for spec in legacy_specs {
		if spec.pkg_shards.len == 0 {
			continue
		}
		mut seen_q := map[string]bool{}
		mut queue := []string{}
		for ps in spec.pkg_shards {
			for p in compute_pkg_closure(ps.pkg, ps.files, file_imports, pkg_imports, mod_to_pkg) {
				if !seen_q[p] {
					seen_q[p] = true
					queue << p
				}
			}
		}
		queue.sort()
		// Fail closed: legacy mega keys never bound web_admin_hash for src/server/admin.
		if web_admin_hash.len > 0 && 'src/server/admin' in queue && 'src/server' !in queue {
			continue
		}
		c_dep_hash := dep_graph.closure_c_dep_hash(cfg.mode, spec.all_files, queue,
			pkg_non_test_files)
		mut key_sb := strings.new_builder(1024)
		key_sb.write_string('es_${cfg.mode}_mega_v1\n${cfg.v_bin}:${compiler_ver}\n${cfg.mode}:${cfg.cc_mode}\ncdep:${c_dep_hash}\n')
		if web_admin_hash.len > 0 && 'src/server' in queue {
			key_sb.write_string('web:${web_admin_hash}\n')
		}
		for mf in spec.all_files {
			key_sb.write_string('${mf}:${file_hash[mf]}\n')
		}
		for p in queue {
			if ph := pkg_hash[p] {
				key_sb.write_string('${p}:${ph}\n')
			}
		}
		old_compile_key := sha256.sum(key_sb.str().bytes()).hex()
		mut old_pass_key := old_compile_key
		if cfg.mode == 'gpu' {
			slug := spec.label.replace('/', '__').replace(':', '_').replace('(', '_').replace(')',
				'')
			old_bin := os.join_path(cfg.cache_dir, '${slug}.${old_compile_key[..32]}')
			bin_syms := read_or_extract_bin_es_syms(old_bin, cfg.repo, base_env) or { continue }
			obj_h, _ := obj_idx.resolve_gpu_dep_hash(bin_syms, dep_graph.declared_es, true,
				cfg.local_cuda_sha)
			old_pass_key = compute_gpu_pass_key(old_compile_key, cfg.local_cuda_dir, obj_h)
		}
		pr_path := pass_receipt_path(pass_dir, spec.label, old_pass_key)
		if pass_receipt_read_ok(pr_path, old_pass_key) {
			for mf in spec.all_files {
				verified[mf] = true
			}
		}
	}
	return verified
}
