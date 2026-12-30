// Scope: Per-package consolidated V test bundler for es_test_runner.
// Groups *_test.v files by (package, module, exclusive_gpu) into conflict-free
// LPT-balanced bundle binaries for cpu, gpu, and vcov modes while isolating env
// mutations with pure-V snapshot/restore helpers and executing every test_*.
module main

import crypto.sha256
import os
import strings

struct GpuBundleUnit {
	rel             string
	pkg             string
	mod_name        string
	excl_gpu        bool
	has_env_mutator bool
	bundleable      bool
	est_ms          i64
	directives           []string
	imports              []string
	import_syms          []string
	import_path_by_alias map[string]string
	import_alias_by_path map[string]string
	local_decls          map[string]bool
	c_decls              map[string]string
	symbols              []string
}

struct GpuBundleSpec {
	label    string
	pkg      string
	mod_name string
	excl_gpu bool
	files    []string
	est_ms   i64
}

fn is_ident_char(ch u8) bool {
	return (ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) || (ch >= `0` && ch <= `9`)
		|| ch == `_`
}

fn read_ident(s string, start int) string {
	mut i := start
	for i < s.len && is_ident_char(s[i]) {
		i++
	}
	if i > start {
		return s[start..i]
	}
	return ''
}

fn skip_ws(s string, start int) int {
	mut i := start
	for i < s.len && (s[i] == ` ` || s[i] == `\t`) {
		i++
	}
	return i
}

// update_brace_depth updates brace and block-comment depth across a single line,
// ignoring braces and comment tokens inside single/double/backtick string literals.
fn update_brace_depth(line string, start_depth int, start_bc int) (int, int) {
	mut depth := start_depth
	mut bc := start_bc
	mut i := 0
	n := line.len
	mut quote := u8(0)
	for i < n {
		c := line[i]
		if quote != 0 {
			if c == `\\` && quote != `\`` && i + 1 < n {
				i += 2
				continue
			}
			if c == quote {
				quote = 0
			}
			i++
			continue
		}
		if bc > 0 {
			if c == `/` && i + 1 < n && line[i + 1] == `*` {
				bc++
				i += 2
				continue
			}
			if c == `*` && i + 1 < n && line[i + 1] == `/` {
				bc--
				i += 2
				continue
			}
			i++
			continue
		}
		if c == `/` && i + 1 < n && line[i + 1] == `/` {
			break
		}
		if c == `/` && i + 1 < n && line[i + 1] == `*` {
			bc++
			i += 2
			continue
		}
		if c == `'` || c == `"` || c == `\`` {
			quote = c
			i++
			continue
		}
		if c == `{` {
			depth++
		} else if c == `}` && depth > 0 {
			depth--
		}
		i++
	}
	return depth, bc
}

fn extract_param_list_decls(params string, mut decls map[string]bool) {
	for part in params.split(',') {
		mut p := part.trim_space()
		if p.starts_with('mut ') {
			p = p[4..].trim_space()
		}
		if p.starts_with('shared ') {
			p = p[7..].trim_space()
		}
		id := read_ident(p, 0)
		if id.len > 0 && id != '_' {
			decls[id] = true
		}
	}
}

fn extract_line_local_decls(trimmed string, mut decls map[string]bool) {
	if trimmed.len == 0 || trimmed.starts_with('//') || trimmed.starts_with('/*')
		|| trimmed.starts_with('import ') || trimmed.starts_with('module ') {
		return
	}
	// Check for `:=` short variable declarations (including `mut a, mut b :=` and `for k, v in`).
	if assign_idx := trimmed.index(':=') {
		lhs := trimmed[..assign_idx]
		for part in lhs.split(',') {
			mut p := part.trim_space()
			if p.starts_with('mut ') {
				p = p[4..].trim_space()
			}
			if p.starts_with('if ') {
				p = p[3..].trim_space()
			}
			if p.starts_with('for ') {
				p = p[4..].trim_space()
			}
			id := read_ident(p, 0)
			if id.len > 0 && id == p {
				decls[id] = true
			}
		}
	}
	// Check for `for <ident> in ` or `for <k>, <v> in `.
	if trimmed.starts_with('for ') {
		if in_idx := trimmed.index(' in ') {
			lhs := trimmed[4..in_idx]
			for part in lhs.split(',') {
				p := part.trim_space()
				id := read_ident(p, 0)
				if id.len > 0 && id == p && id != '_' {
					decls[id] = true
				}
			}
		}
	}
	// Check for function/method/closure parameters: `fn foo(a T)`, `fn (r T) m(a T)`, `cb := fn (a T)`.
	mut scan := 0
	for scan < trimmed.len {
		fpos := trimmed.index_after('fn ', scan) or { break }
		if fpos > 0 && is_ident_char(trimmed[fpos - 1]) {
			scan = fpos + 3
			continue
		}
		mut p := skip_ws(trimmed, fpos + 3)
		// Optional closure capture list `fn [a, b] (...)`.
		if p < trimmed.len && trimmed[p] == `[` {
			rb := trimmed.index_after(']', p) or { break }
			p = skip_ws(trimmed, rb + 1)
		}
		if p >= trimmed.len {
			break
		}
		if trimmed[p] == `(` {
			rp := trimmed.index_after(')', p) or { break }
			extract_param_list_decls(trimmed[p + 1..rp], mut decls)
			// Method declaration `fn (r Type) m(core Other)` has a second `(...)` after the method name.
			mut after := skip_ws(trimmed, rp + 1)
			mname := read_ident(trimmed, after)
			if mname.len > 0 {
				after = skip_ws(trimmed, after + mname.len)
				if after < trimmed.len && trimmed[after] == `[` {
					if grb := trimmed.index_after(']', after) {
						after = skip_ws(trimmed, grb + 1)
					}
				}
				if after < trimmed.len && trimmed[after] == `(` {
					if rp2 := trimmed.index_after(')', after) {
						extract_param_list_decls(trimmed[after + 1..rp2], mut decls)
						scan = rp2 + 1
						continue
					}
				}
			}
			scan = rp + 1
			continue
		}
		if lp := trimmed.index_after('(', p) {
			if rp := trimmed.index_after(')', lp) {
				extract_param_list_decls(trimmed[lp + 1..rp], mut decls)
				scan = rp + 1
				continue
			}
		}
		scan = fpos + 3
	}
}

fn is_valid_import_ident(s string) bool {
	if s.len == 0 || (s[0] >= `0` && s[0] <= `9`) {
		return false
	}
	for i := 0; i < s.len; i++ {
		if !is_ident_char(s[i]) {
			return false
		}
	}
	return true
}

fn parse_simple_import_line(trimmed string) (bool, string, string, string) {
	if !trimmed.starts_with('import ') || trimmed.contains('/*') || trimmed.contains('{') {
		return false, '', '', ''
	}
	mut rest := trimmed[7..]
	if cidx := rest.index('//') {
		rest = rest[..cidx]
	}
	mut tokens := []string{}
	for part in rest.replace('\t', ' ').split(' ') {
		if part.len > 0 {
			tokens << part
		}
	}
	mut mod_path := ''
	mut alias := ''
	if tokens.len == 1 {
		mod_path = tokens[0]
	} else if tokens.len == 3 && tokens[1] == 'as' {
		mod_path = tokens[0]
		alias = tokens[2]
	} else {
		return false, '', '', ''
	}
	dot_parts := mod_path.split('.')
	if dot_parts.len == 0 {
		return false, '', '', ''
	}
	for seg in dot_parts {
		if !is_valid_import_ident(seg) {
			return false, '', '', ''
		}
	}
	default_alias := dot_parts[dot_parts.len - 1]
	if alias.len == 0 {
		alias = default_alias
	} else if !is_valid_import_ident(alias) {
		return false, '', '', ''
	}
	norm_imp := if alias == default_alias {
		'import ${mod_path}'
	} else {
		'import ${mod_path} as ${alias}'
	}
	return true, norm_imp, mod_path, alias
}

fn unit_has_module_sym(syms []string, name string) bool {
	fn_k := 'fn:${name}'
	const_k := 'const:${name}'
	type_k := 'type:${name}'
	for s in syms {
		if s == fn_k || s == const_k || s == type_k {
			return true
		}
	}
	return false
}

// mega_units_conflict checks module-level conflicts for multi-file mega-bundles
// where each source test is emitted into its own .v file. Per-file import aliases
// (both differing aliases for the same module and colliding aliases for different
// modules, which assemble_mega_pkg_files disambiguates per-file to avoid V 0.5.3's
// module-wide type-alias cgen bug) do not split shards unless a colliding alias is
// also shadowed by a local_decl or a module-level symbol/C-decl conflicts.
fn mega_units_conflict(a &GpuBundleUnit, b &GpuBundleUnit) bool {
	for sym in a.symbols {
		if sym in b.symbols {
			return true
		}
	}
	// V 0.5.3 cgen bug workaround: `tools/es_cli/cli_tools.v` imports `kv.core as kv`
	// (aliasing a dotted module to its own parent segment). Mixing `es_cli` in the same
	// shard as files importing `kv.core`/`diffusion.core` triggers double-expansion in
	// V's `resolve_imported_type_text` (`kv__core__core__RadixImageSpan`). Keep `es_cli`
	// importers in their own conflict-isolated shard.
	if ('es_cli' in a.import_alias_by_path) != ('es_cli' in b.import_alias_by_path) {
		return true
	}
	for alias, path in a.import_path_by_alias {
		if existing := b.import_path_by_alias[alias] {
			if existing != path && (alias in a.local_decls || alias in b.local_decls) {
				return true
			}
		}
	}
	for imp in a.import_syms {
		if unit_has_module_sym(b.symbols, imp) {
			return true
		}
	}
	for imp in b.import_syms {
		if unit_has_module_sym(a.symbols, imp) {
			return true
		}
	}
	for cname, decl in a.c_decls {
		if existing := b.c_decls[cname] {
			if existing != decl {
				return true
			}
		}
	}
	return false
}

struct InterpFrame {
	quote u8
mut:
	depth int
}

// rewrite_import_alias_qualifiers rewrites per-file module qualifiers `alias.` -> `new_alias.`
// in code and `${...}` string interpolations while preserving comments, raw/plain strings,
// rune literals, `#flag` lines, and member accesses (`obj.alias.field`).
fn rewrite_import_alias_qualifiers(body string, renames map[string]string) string {
	if renames.len == 0 {
		return body
	}
	mut sb := strings.new_builder(body.len + 128)
	mut i := 0
	n := body.len
	mut quote := u8(0)
	mut is_raw := false
	mut bc := 0
	mut line_comment := false
	mut at_line_start := true
	mut interp_stack := []InterpFrame{}
	for i < n {
		c := body[i]
		if line_comment {
			sb.write_u8(c)
			if c == `\n` {
				line_comment = false
				at_line_start = true
			}
			i++
			continue
		}
		if bc > 0 {
			sb.write_u8(c)
			if c == `/` && i + 1 < n && body[i + 1] == `*` {
				sb.write_u8(body[i + 1])
				bc++
				i += 2
				continue
			}
			if c == `*` && i + 1 < n && body[i + 1] == `/` {
				sb.write_u8(body[i + 1])
				bc--
				i += 2
				continue
			}
			if c == `\n` {
				at_line_start = true
			}
			i++
			continue
		}
		if quote != 0 {
			if !is_raw && c == `\\` && i + 1 < n {
				sb.write_u8(c)
				sb.write_u8(body[i + 1])
				i += 2
				continue
			}
			if !is_raw && quote != `\`` && c == `$` && i + 1 < n && body[i + 1] == `{` {
				sb.write_u8(c)
				sb.write_u8(`{`)
				interp_stack << InterpFrame{
					quote: quote
					depth: 0
				}
				quote = 0
				at_line_start = false
				i += 2
				continue
			}
			sb.write_u8(c)
			if c == quote {
				quote = 0
				is_raw = false
			}
			if c == `\n` {
				at_line_start = true
			}
			i++
			continue
		}
		if interp_stack.len > 0 {
			if c == `{` {
				interp_stack[interp_stack.len - 1].depth++
				sb.write_u8(c)
				at_line_start = false
				i++
				continue
			}
			if c == `}` {
				if interp_stack[interp_stack.len - 1].depth == 0 {
					frame := interp_stack.pop()
					quote = frame.quote
					is_raw = false
					sb.write_u8(c)
					i++
					continue
				}
				interp_stack[interp_stack.len - 1].depth--
				sb.write_u8(c)
				at_line_start = false
				i++
				continue
			}
		}
		if at_line_start && c == `#` && ((i + 5 <= n && body[i..i + 5] == '#flag')
			|| (i + 8 <= n && body[i..i + 8] == '#include')
			|| (i + 7 <= n && body[i..i + 7] == '#insert')
			|| (i + 7 <= n && body[i..i + 7] == '#define')) {
			for i < n {
				fc := body[i]
				sb.write_u8(fc)
				i++
				if fc == `\n` {
					at_line_start = true
					break
				}
			}
			continue
		}
		if c == `/` && i + 1 < n && body[i + 1] == `/` {
			line_comment = true
			at_line_start = false
			sb.write_u8(c)
			sb.write_u8(body[i + 1])
			i += 2
			continue
		}
		if c == `/` && i + 1 < n && body[i + 1] == `*` {
			bc++
			at_line_start = false
			sb.write_u8(c)
			sb.write_u8(body[i + 1])
			i += 2
			continue
		}
		if (c == `r` || c == `c`) && i + 1 < n && (body[i + 1] == `'` || body[i + 1] == `"`)
			&& (i == 0 || !is_ident_char(body[i - 1])) {
			quote = body[i + 1]
			is_raw = c == `r`
			at_line_start = false
			sb.write_u8(c)
			sb.write_u8(body[i + 1])
			i += 2
			continue
		}
		if c == `'` || c == `"` || c == `\`` {
			quote = c
			is_raw = false
			at_line_start = false
			sb.write_u8(c)
			i++
			continue
		}
		if (c >= `a` && c <= `z`) || (c >= `A` && c <= `Z`) || c == `_` {
			prev_is_dot_or_id := i > 0 && (body[i - 1] == `.` || is_ident_char(body[i - 1]))
			mut end := i + 1
			for end < n && is_ident_char(body[end]) {
				end++
			}
			tok := body[i..end]
			if !prev_is_dot_or_id && end < n && body[end] == `.` {
				if repl := renames[tok] {
					sb.write_string(repl)
					at_line_start = false
					i = end
					continue
				}
			}
			sb.write_string(tok)
			at_line_start = false
			i = end
			continue
		}
		sb.write_u8(c)
		if c == `\n` {
			at_line_start = true
		} else if c != ` ` && c != `\t` {
			at_line_start = false
		}
		i++
	}
	return sb.str()
}

fn gpu_units_conflict(a &GpuBundleUnit, b &GpuBundleUnit) bool {
	for sym in a.symbols {
		if sym in b.symbols {
			return true
		}
	}
	for alias, path in a.import_path_by_alias {
		if existing := b.import_path_by_alias[alias] {
			if existing != path {
				return true
			}
		}
	}
	for mod_path, alias in a.import_alias_by_path {
		if existing := b.import_alias_by_path[mod_path] {
			if existing != alias {
				return true
			}
		}
	}
	for imp in a.import_syms {
		if imp in b.local_decls {
			return true
		}
	}
	for imp in b.import_syms {
		if imp in a.local_decls {
			return true
		}
	}
	for cname, decl in a.c_decls {
		if existing := b.c_decls[cname] {
			if existing != decl {
				return true
			}
		}
	}
	return false
}

fn parse_gpu_bundle_unit(repo string, rel string, excl_gpu bool, est_ms i64, want_body bool) !(GpuBundleUnit, string) {
	abs_path := os.join_path(repo, rel)
	content := os.read_file(abs_path)!
	lines := content.split_into_lines()
	mut mod_name := ''
	mut has_env_mutator := false
	mut bundleable := true
	mut directives := []string{}
	mut imports := []string{}
	mut import_syms := []string{}
	mut import_path_by_alias := map[string]string{}
	mut import_alias_by_path := map[string]string{}
	mut local_decls := map[string]bool{}
	mut c_decls := map[string]string{}
	mut symbols := []string{}
	mut body_sb := strings.new_builder(if want_body { content.len } else { 0 })

	mut depth := 0
	mut bc := 0
	mut in_const_block := false

	for line in lines {
		trimmed := line.trim_space()
		at_top := depth == 0 && bc == 0
		mut strip_line := false

		if bc == 0 {
			if !trimmed.starts_with('//') {
				if trimmed.contains('os.setenv(') || trimmed.contains('os.unsetenv(') {
					has_env_mutator = true
				}
				if trimmed.contains('\$comptime(') {
					// V 0.5.3 hits a codegen bug when `$comptime(...)` shares a compile unit with `json2`.
					bundleable = false
				}
			}
			extract_line_local_decls(trimmed, mut local_decls)
		}

		if at_top && trimmed.len > 0 && !trimmed.starts_with('//') && !trimmed.starts_with('/*') {
			if in_const_block {
				if trimmed.starts_with(')') {
					in_const_block = false
				} else {
					cname := read_ident(trimmed, 0)
					if cname.len > 0 {
						symbols << 'const:${cname}'
					}
				}
			} else if trimmed.starts_with('module ') {
				m := read_ident(trimmed, skip_ws(trimmed, 7))
				if m.len > 0 {
					mod_name = m
					strip_line = true
				}
			} else if trimmed.starts_with('#flag ') || trimmed.starts_with('#include ')
				|| trimmed.starts_with('#pkgconfig ') {
				directives << trimmed
				strip_line = true
			} else if trimmed.starts_with('import ') {
				ok_imp, norm_imp, mod_path, alias := parse_simple_import_line(trimmed)
				if !ok_imp {
					bundleable = false
				} else {
					mut imp_ok := true
					if existing := import_path_by_alias[alias] {
						if existing != mod_path {
							imp_ok = false
						}
					} else {
						import_path_by_alias[alias] = mod_path
					}
					if existing_alias := import_alias_by_path[mod_path] {
						if existing_alias != alias {
							imp_ok = false
						}
					} else {
						import_alias_by_path[mod_path] = alias
					}
					if !imp_ok {
						bundleable = false
					} else {
						if norm_imp !in imports {
							imports << norm_imp
						}
						if alias !in import_syms {
							import_syms << alias
						}
						strip_line = true
					}
				}
			} else if trimmed.starts_with('__global') {
				bundleable = false
			} else if trimmed.starts_with('fn C.') {
				cname := read_ident(trimmed, 5)
				if cname.len > 0 {
					c_decls[cname] = trimmed
					strip_line = true
				} else {
					bundleable = false
				}
			} else if trimmed.starts_with('struct C.') {
				bundleable = false
			} else if trimmed.starts_with('fn ') || trimmed.starts_with('pub fn ') {
				mut pos := if trimmed.starts_with('pub fn ') { 7 } else { 3 }
				pos = skip_ws(trimmed, pos)
				if pos < trimmed.len && trimmed[pos] == `(` {
					// Method receiver: fn (r Type) method_name(
					close_idx := trimmed.index_after(')', pos) or { -1 }
					if close_idx > pos {
						recv_part := trimmed[pos + 1..close_idx].trim_space()
						mpos := skip_ws(trimmed, close_idx + 1)
						mname := read_ident(trimmed, mpos)
						if mname.len > 0 {
							recv_tokens := recv_part.split(' ')
							recv_type := if recv_tokens.len > 0 {
								recv_tokens[recv_tokens.len - 1].trim_left('&')
							} else {
								''
							}
							symbols << 'method:${recv_type}.${mname}'
						}
					}
				} else {
					fname := read_ident(trimmed, pos)
					if fname.len > 0 {
						if fname == 'init' || fname == 'main' || fname.starts_with('testsuite_') {
							bundleable = false
						}
						symbols << 'fn:${fname}'
					}
				}
			} else if trimmed.starts_with('struct ') || trimmed.starts_with('pub struct ') {
				pos := skip_ws(trimmed, if trimmed.starts_with('pub ') { 11 } else { 7 })
				tname := read_ident(trimmed, pos)
				if tname.len > 0 {
					symbols << 'type:${tname}'
				}
			} else if trimmed.starts_with('enum ') || trimmed.starts_with('pub enum ') {
				pos := skip_ws(trimmed, if trimmed.starts_with('pub ') { 9 } else { 5 })
				tname := read_ident(trimmed, pos)
				if tname.len > 0 {
					symbols << 'type:${tname}'
				}
			} else if trimmed.starts_with('type ') || trimmed.starts_with('pub type ') {
				pos := skip_ws(trimmed, if trimmed.starts_with('pub ') { 9 } else { 5 })
				tname := read_ident(trimmed, pos)
				if tname.len > 0 {
					symbols << 'type:${tname}'
				}
			} else if trimmed.starts_with('interface ') || trimmed.starts_with('pub interface ') {
				pos := skip_ws(trimmed, if trimmed.starts_with('pub ') { 14 } else { 10 })
				tname := read_ident(trimmed, pos)
				if tname.len > 0 {
					symbols << 'type:${tname}'
				}
			} else if trimmed.starts_with('const ') || trimmed.starts_with('pub const ') {
				pos := skip_ws(trimmed, if trimmed.starts_with('pub ') { 10 } else { 6 })
				if pos < trimmed.len && trimmed[pos] == `(` {
					in_const_block = true
				} else {
					cname := read_ident(trimmed, pos)
					if cname.len > 0 {
						symbols << 'const:${cname}'
					}
				}
			}
		}

		if want_body && !strip_line {
			body_sb.write_string(line)
			body_sb.write_u8(`\n`)
		}
		depth, bc = update_brace_depth(line, depth, bc)
	}

	if mod_name.len == 0 {
		bundleable = false
	}
	unit := GpuBundleUnit{
		rel:             rel
		pkg:             os.dir(rel)
		mod_name:        mod_name
		excl_gpu:        excl_gpu
		has_env_mutator: has_env_mutator
		bundleable:      bundleable
		est_ms:          est_ms
		directives:           directives
		imports:              imports
		import_syms:          import_syms
		import_path_by_alias: import_path_by_alias
		import_alias_by_path: import_alias_by_path
		local_decls:          local_decls
		c_decls:              c_decls
		symbols:              symbols
	}
	return unit, if want_body { body_sb.str() } else { '' }
}

struct ShardAccum {
mut:
	units                    []GpuBundleUnit
	symbols                  map[string]bool
	import_syms              map[string]bool
	import_path_by_alias     map[string]string
	colliding_import_aliases map[string]bool
	import_alias_by_path     map[string]string
	local_decls              map[string]bool
	c_decls                  map[string]string
	est_ms                   i64
}

fn (s &ShardAccum) conflicts_with_mega(u &GpuBundleUnit) bool {
	for sym in u.symbols {
		if sym in s.symbols {
			return true
		}
	}
	if s.units.len > 0 {
		if ('es_cli' in s.import_alias_by_path) != ('es_cli' in u.import_alias_by_path) {
			return true
		}
	}
	for alias, path in u.import_path_by_alias {
		if alias in s.colliding_import_aliases && alias in u.local_decls {
			return true
		}
		if existing := s.import_path_by_alias[alias] {
			if existing != path && (alias in u.local_decls || alias in s.local_decls) {
				return true
			}
		}
	}
	for imp in u.import_syms {
		if 'fn:${imp}' in s.symbols || 'const:${imp}' in s.symbols || 'type:${imp}' in s.symbols {
			return true
		}
	}
	for imp, _ in s.import_syms {
		if unit_has_module_sym(u.symbols, imp) {
			return true
		}
	}
	for cname, decl in u.c_decls {
		if existing := s.c_decls[cname] {
			if existing != decl {
				return true
			}
		}
	}
	return false
}

fn (s &ShardAccum) conflicts_with(u &GpuBundleUnit) bool {
	for sym in u.symbols {
		if sym in s.symbols {
			return true
		}
	}
	for alias, path in u.import_path_by_alias {
		if existing := s.import_path_by_alias[alias] {
			if existing != path {
				return true
			}
		}
	}
	for mod_path, alias in u.import_alias_by_path {
		if existing := s.import_alias_by_path[mod_path] {
			if existing != alias {
				return true
			}
		}
	}
	for imp in u.import_syms {
		if imp in s.local_decls {
			return true
		}
	}
	for imp, _ in s.import_syms {
		if imp in u.local_decls {
			return true
		}
	}
	for cname, decl in u.c_decls {
		if existing := s.c_decls[cname] {
			if existing != decl {
				return true
			}
		}
	}
	return false
}

fn (mut s ShardAccum) add(u GpuBundleUnit) {
	s.units << u
	for sym in u.symbols {
		s.symbols[sym] = true
	}
	for imp in u.import_syms {
		s.import_syms[imp] = true
	}
	for alias, path in u.import_path_by_alias {
		if existing := s.import_path_by_alias[alias] {
			if existing != path {
				s.colliding_import_aliases[alias] = true
			}
		} else {
			s.import_path_by_alias[alias] = path
		}
	}
	for mod_path, alias in u.import_alias_by_path {
		s.import_alias_by_path[mod_path] = alias
	}
	for ld, _ in u.local_decls {
		s.local_decls[ld] = true
	}
	for cname, decl in u.c_decls {
		s.c_decls[cname] = decl
	}
	s.est_ms += u.est_ms
}

fn plan_v_bundles(repo string, test_files []string, mode string, excl_map map[string]bool, timings map[string]TimingRecord, min_shards bool) []GpuBundleSpec {
	mut groups := map[string][]GpuBundleUnit{}
	mut standalone := []GpuBundleSpec{}

	for rel in test_files {
		excl := if mode == 'gpu' { excl_map[rel] or { false } } else { false }
		tkey := '${mode}:${rel}'
		raw_est := if rec := timings[tkey] { rec.run_ms } else { i64(600) }
		est_ms := if raw_est > 225 { raw_est - 200 } else { i64(25) }
		// Keep tools tests and full-model *_gpu_integration_test.v files standalone.
		if !rel.starts_with('src/') || rel.ends_with('_gpu_integration_test.v')
			|| rel == 'src/cuda/ffi_nemochonk_moe_mxfp4_gpu_test.v' {
			standalone << GpuBundleSpec{
				label:    rel
				pkg:      os.dir(rel)
				mod_name: ''
				excl_gpu: excl
				files:    [rel]
				est_ms:   est_ms
			}
			continue
		}
		unit, _ := parse_gpu_bundle_unit(repo, rel, excl, est_ms, false) or {
			standalone << GpuBundleSpec{
				label:    rel
				pkg:      os.dir(rel)
				mod_name: ''
				excl_gpu: excl
				files:    [rel]
				est_ms:   est_ms
			}
			continue
		}
		if !unit.bundleable {
			standalone << GpuBundleSpec{
				label:    rel
				pkg:      unit.pkg
				mod_name: unit.mod_name
				excl_gpu: excl
				files:    [rel]
				est_ms:   est_ms
			}
			continue
		}
		gkey := '${unit.pkg}|${unit.mod_name}|${if excl { 'excl' } else { 'par' }}'
		groups[gkey] << unit
	}

	mut specs := []GpuBundleSpec{cap: standalone.len + groups.len * 2}
	for s in standalone {
		specs << s
	}

	mut gkeys := groups.keys()
	gkeys.sort()
	for gk in gkeys {
		units := groups[gk].clone()
		if units.len <= 1 {
			u := units[0]
			specs << GpuBundleSpec{
				label:    u.rel
				pkg:      u.pkg
				mod_name: u.mod_name
				excl_gpu: u.excl_gpu
				files:    [u.rel]
				est_ms:   u.est_ms
			}
			continue
		}
		// Compute pairwise conflict degree so constrained files (e.g. import-shadowing or
		// env-mutating tests) are placed first across shards instead of forcing an extra shard.
		mut deg := []int{len: units.len}
		for i := 0; i < units.len; i++ {
			for j := i + 1; j < units.len; j++ {
				if gpu_units_conflict(&units[i], &units[j]) {
					deg[i]++
					deg[j]++
				}
			}
		}
		mut order := []int{len: units.len, init: index}
		order.sort_with_compare(fn [units, deg] (a &int, b &int) int {
			ai := *a
			bi := *b
			ac := deg[ai] > 0
			bc := deg[bi] > 0
			if ac != bc {
				return if ac { -1 } else { 1 }
			}
			if units[ai].est_ms != units[bi].est_ms {
				return if units[ai].est_ms > units[bi].est_ms { -1 } else { 1 }
			}
			if units[ai].rel < units[bi].rel {
				return -1
			}
			if units[ai].rel > units[bi].rel {
				return 1
			}
			return 0
		})
		mut sorted_units := []GpuBundleUnit{cap: units.len}
		for idx in order {
			sorted_units << units[idx]
		}

		excl := sorted_units[0].excl_gpu
		mut target_shards := 1
		if !min_shards && !excl {
			divisor := if mode == 'cpu' { 18 } else { 11 }
			target_shards = (sorted_units.len + divisor - 1) / divisor
			if target_shards > 4 {
				target_shards = 4
			}
			if target_shards < 1 {
				target_shards = 1
			}
		}

		mut shards := []ShardAccum{len: target_shards}
		for u in sorted_units {
			mut best_idx := -1
			for si := 0; si < shards.len; si++ {
				if shards[si].conflicts_with(&u) {
					continue
				}
				if best_idx < 0 || shards[si].est_ms < shards[best_idx].est_ms
					|| (shards[si].est_ms == shards[best_idx].est_ms
						&& shards[si].units.len < shards[best_idx].units.len) {
					best_idx = si
				}
			}
			if best_idx < 0 {
				shards << ShardAccum{}
				best_idx = shards.len - 1
			}
			shards[best_idx].add(u)
		}

		mut non_empty := []ShardAccum{}
		for sh in shards {
			if sh.units.len > 0 {
				non_empty << sh
			}
		}

		pkg := sorted_units[0].pkg
		mod_name := sorted_units[0].mod_name
		tag := if mode == 'gpu' {
			if excl { 'excl' } else { 'par' }
		} else {
			mode
		}
		for si, sh in non_empty {
			mut files := []string{cap: sh.units.len}
			for u in sh.units {
				files << u.rel
			}
			files.sort()
			label := if files.len == 1 {
				files[0]
			} else {
				'bundle:${pkg}:${tag}:s${si}(${files.len})'
			}
			specs << GpuBundleSpec{
				label:    label
				pkg:      pkg
				mod_name: mod_name
				excl_gpu: excl
				files:    files
				est_ms:   sh.est_ms
			}
		}
	}

	// Order specs: parallel bundles first (heaviest est_ms first), exclusive bundles last.
	specs.sort_with_compare(fn (a &GpuBundleSpec, b &GpuBundleSpec) int {
		if a.excl_gpu != b.excl_gpu {
			return if a.excl_gpu { 1 } else { -1 }
		}
		if a.est_ms != b.est_ms {
			return if a.est_ms > b.est_ms { -1 } else { 1 }
		}
		if a.label < b.label {
			return -1
		}
		if a.label > b.label {
			return 1
		}
		return 0
	})
	return specs
}

fn assemble_v_bundle_source(repo string, mod_name string, files []string) !string {
	mut seen_dir := map[string]bool{}
	mut all_dirs := []string{}
	mut seen_imp := map[string]bool{}
	mut all_imps := []string{}
	mut seen_c := map[string]bool{}
	mut all_c := []string{}
	mut all_fn_syms := map[string]bool{}
	mut bodies := []string{cap: files.len}
	mut has_env := []bool{cap: files.len}
	mut any_env_mut := false

	for rel in files {
		unit, body := parse_gpu_bundle_unit(repo, rel, false, 0, true)!
		for d in unit.directives {
			if !seen_dir[d] {
				seen_dir[d] = true
				all_dirs << d
			}
		}
		for imp in unit.imports {
			if !seen_imp[imp] {
				seen_imp[imp] = true
				all_imps << imp
			}
		}
		mut ckeys := unit.c_decls.keys()
		ckeys.sort()
		for ck in ckeys {
			decl := unit.c_decls[ck]
			if !seen_c[ck] {
				seen_c[ck] = true
				all_c << decl
			}
		}
		for sym in unit.symbols {
			if sym.starts_with('fn:') {
				all_fn_syms[sym[3..]] = true
			}
		}
		has_env << unit.has_env_mutator
		if unit.has_env_mutator {
			any_env_mut = true
		}
		bodies << '// === SOURCE: ${rel} ===\n${body}'
	}

	tag := sha256.sum(files.join('\n').bytes()).hex()[..8]
	mut sfx := ''
	if any_env_mut {
		if !seen_imp['import os'] {
			seen_imp['import os'] = true
			all_imps << 'import os'
		}
		mut needs_sfx := 'es_benv_path' in all_fn_syms || 'es_benv_hex_enc' in all_fn_syms
			|| 'es_benv_hex_dec' in all_fn_syms || 'test_000_es_bundle_env_snap' in all_fn_syms
			|| 'test_zzzzzz_es_bundle_env_clean' in all_fn_syms
		for idx := 0; idx < files.len && !needs_sfx; idx++ {
			if has_env[idx] && 'test_zzz_es_bundle_env_restore_${idx}' in all_fn_syms {
				needs_sfx = true
			}
		}
		if needs_sfx {
			sfx = '_${tag}'
		}
	}

	mut sb := strings.new_builder(65536)
	sb.write_string('// Auto-generated consolidated V test bundle (temporary compile unit).\n')
	sb.write_string('module ${mod_name}\n\n')
	for imp in all_imps {
		sb.write_string(imp)
		sb.write_u8(`\n`)
	}
	if all_imps.len > 0 {
		sb.write_u8(`\n`)
	}
	for d in all_dirs {
		sb.write_string(d)
		sb.write_u8(`\n`)
	}
	if all_dirs.len > 0 {
		sb.write_u8(`\n`)
	}
	for cd in all_c {
		sb.write_string(cd)
		sb.write_u8(`\n`)
	}
	if all_c.len > 0 {
		sb.write_u8(`\n`)
	}
	if any_env_mut {
		p_fn := 'es_benv_path${sfx}'
		enc_fn := 'es_benv_hex_enc${sfx}'
		dec_fn := 'es_benv_hex_dec${sfx}'
		sb.write_string('fn ${p_fn}() string {\n')
		sb.write_string("\treturn os.join_path(os.temp_dir(), 'es_benv_\${os.getpid()}_${tag}.dat')\n")
		sb.write_string('}\n\n')
		sb.write_string('fn ${enc_fn}(s string) string {\n')
		sb.write_string('\treturn s.bytes().hex()\n')
		sb.write_string('}\n\n')
		sb.write_string('fn ${dec_fn}(h string) string {\n')
		sb.write_string('\tif h.len == 0 || (h.len % 2) != 0 {\n')
		sb.write_string("\t\treturn ''\n")
		sb.write_string('\t}\n')
		sb.write_string('\tmut out := []u8{cap: h.len / 2}\n')
		sb.write_string('\tfor i := 0; i < h.len; i += 2 {\n')
		sb.write_string('\t\tmut hi := u8(0)\n')
		sb.write_string('\t\tc1 := h[i]\n')
		sb.write_string('\t\tif c1 >= `0` && c1 <= `9` {\n\t\t\thi = c1 - `0`\n')
		sb.write_string('\t\t} else if c1 >= `a` && c1 <= `f` {\n\t\t\thi = c1 - `a` + 10\n')
		sb.write_string('\t\t} else if c1 >= `A` && c1 <= `F` {\n\t\t\thi = c1 - `A` + 10\n\t\t}\n')
		sb.write_string('\t\tmut lo := u8(0)\n')
		sb.write_string('\t\tc2 := h[i + 1]\n')
		sb.write_string('\t\tif c2 >= `0` && c2 <= `9` {\n\t\t\tlo = c2 - `0`\n')
		sb.write_string('\t\t} else if c2 >= `a` && c2 <= `f` {\n\t\t\tlo = c2 - `a` + 10\n')
		sb.write_string('\t\t} else if c2 >= `A` && c2 <= `F` {\n\t\t\tlo = c2 - `A` + 10\n\t\t}\n')
		sb.write_string('\t\tout << (hi << 4) | lo\n')
		sb.write_string('\t}\n')
		sb.write_string('\treturn out.bytestr()\n')
		sb.write_string('}\n\n')
		sb.write_string('fn test_000_es_bundle_env_snap${sfx}() {\n')
		sb.write_string('\tmut lines := []string{}\n')
		sb.write_string('\tfor k, v in os.environ() {\n')
		sb.write_string("\t\tlines << '\${${enc_fn}(k)}=\${${enc_fn}(v)}'\n")
		sb.write_string('\t}\n')
		sb.write_string("\tos.write_file(${p_fn}(), lines.join('\\n')) or {}\n")
		sb.write_string('}\n\n')
	}
	for idx, b in bodies {
		sb.write_string(b)
		sb.write_u8(`\n`)
		if any_env_mut && has_env[idx] {
			p_fn := 'es_benv_path${sfx}'
			dec_fn := 'es_benv_hex_dec${sfx}'
			sb.write_string('fn test_zzz_es_bundle_env_restore_${idx}${sfx}() {\n')
			sb.write_string('\traw := os.read_file(${p_fn}()) or { return }\n')
			sb.write_string('\tmut snap := map[string]string{}\n')
			sb.write_string('\tfor ln in raw.split_into_lines() {\n')
			sb.write_string("\t\tif eq := ln.index('=') {\n")
			sb.write_string('\t\t\tk := ${dec_fn}(ln[..eq])\n')
			sb.write_string('\t\t\tv := ${dec_fn}(ln[eq + 1..])\n')
			sb.write_string('\t\t\tsnap[k] = v\n')
			sb.write_string('\t\t}\n')
			sb.write_string('\t}\n')
			sb.write_string('\tcur := os.environ()\n')
			sb.write_string('\tfor k, _ in cur {\n')
			sb.write_string('\t\tif k !in snap {\n')
			sb.write_string('\t\t\tos.unsetenv(k)\n')
			sb.write_string('\t\t}\n')
			sb.write_string('\t}\n')
			sb.write_string('\tfor k, v in snap {\n')
			sb.write_string('\t\tcur_v := cur[k] or { os.unsetenv(k); os.setenv(k, v, true); continue }\n')
			sb.write_string('\t\tif cur_v != v {\n')
			sb.write_string('\t\t\tos.setenv(k, v, true)\n')
			sb.write_string('\t\t}\n')
			sb.write_string('\t}\n')
			sb.write_string('}\n\n')
		}
	}
	if any_env_mut {
		sb.write_string('fn test_zzzzzz_es_bundle_env_clean${sfx}() {\n')
		sb.write_string('\tos.rm(es_benv_path${sfx}()) or {}\n')
		sb.write_string('}\n')
	}
	return sb.str()
}

fn extract_bundle_pid(name string) int {
	if !name.ends_with('_test.v') {
		return 0
	}
	mut rest := ''
	for pfx in ['_es_vcov_bundle_', '_es_gpu_bundle_', '_es_bundle_'] {
		if name.starts_with(pfx) {
			rest = name[pfx.len..]
			break
		}
	}
	if rest.len == 0 {
		return 0
	}
	mut i := 0
	for i < rest.len && rest[i].is_digit() {
		i++
	}
	if i == 0 || i >= rest.len || rest[i] != `_` {
		return 0
	}
	return rest[..i].int()
}

fn sweep_bundle_files_for_pid(dir string, target_pid int) int {
	if target_pid <= 0 || !os.is_dir(dir) {
		return 0
	}
	mut removed := 0
	entries := os.ls(dir) or { return 0 }
	for name in entries {
		if name.starts_with('.') {
			continue
		}
		full := os.join_path(dir, name)
		if os.is_link(full) {
			continue
		}
		if os.is_dir(full) {
			removed += sweep_bundle_files_for_pid(full, target_pid)
		} else if os.is_file(full) {
			pid := extract_bundle_pid(name)
			if pid == target_pid {
				os.rm(full) or { continue }
				removed++
			}
		}
	}
	return removed
}

fn sweep_stale_bundle_files(dir string) int {
	if !os.is_dir(dir) {
		return 0
	}
	mut removed := 0
	entries := os.ls(dir) or { return 0 }
	for name in entries {
		if name.starts_with('.') {
			continue
		}
		full := os.join_path(dir, name)
		if os.is_link(full) {
			continue
		}
		if os.is_dir(full) {
			removed += sweep_stale_bundle_files(full)
		} else if os.is_file(full) {
			pid := extract_bundle_pid(name)
			if pid > 0 && !os.exists('/proc/${pid}') {
				os.rm(full) or { continue }
				removed++
			}
		}
	}
	return removed
}
