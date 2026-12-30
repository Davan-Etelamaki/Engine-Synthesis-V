module main

// Incremental C-project normalization and sound per-chunk dependency hashing:
// 1. Content-hashed `_SL` string-literal extraction & C-lexer-aware rewriting
//    (skipping strings/chars/comments, `#include`, macro names, `##` pasting,
//    `.ident`/`->ident`, and colliding non-`_SL` declarations).
// 2. Conservative fail-closed top-level declaration parser & transitive graph:
//    - `#pragma pack` regions fold directly into `base_sb` (ABI-sound).
//    - `base_sb` transitive closure over indexed declarations folds into `base_sig`.
//    - Ambiguous declarators (`(*`, `__attribute__`, `(name)(...)`, multi-decls,
//      comments in enums, `struct {} var;`, fn typedefs) fail closed into `base_sb`.
// 3. Module/type-prefix chunk grouping with stable bucket IDs and deterministic
//    in-bucket sorting.

import crypto.sha256
import strings

struct StringLitTable {
mut:
	orig_to_stable map[string]string
	stable_to_rest map[string]string
	orig_to_raw    map[string]string
}

struct GroupedChunk {
	bucket_id int
	body      string
}

fn is_c_ident_start(b u8) bool {
	return (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || b == `_`
}

fn is_c_ident_char(b u8) bool {
	return is_c_ident_start(b) || (b >= `0` && b <= `9`)
}

fn is_valid_c_ident(s string) bool {
	if s.len == 0 || !is_c_ident_start(s[0]) {
		return false
	}
	for i := 1; i < s.len; i++ {
		if !is_c_ident_char(s[i]) {
			return false
		}
	}
	return true
}

fn is_sl_orig_ident(s string) bool {
	if s.len < 3 || s[0] != `_` || s[1] != `s` {
		return false
	}
	for i := 2; i < s.len; i++ {
		if s[i] < `0` || s[i] > `9` {
			return false
		}
	}
	return true
}

// skip_line_comment advances past a `//` comment including `\` line continuations.
fn skip_line_comment(src string, start int) int {
	mut i := start
	n := src.len
	for i < n {
		if src[i] == `\n` {
			mut k := i - 1
			if k >= start && src[k] == `\r` {
				k--
			}
			if k >= start && src[k] == `\\` {
				i++
				continue
			}
			return i
		}
		i++
	}
	return n
}

// extract_string_literals strips V's `_SL(_sN, "lit", len);` block out of
// `prefix`, building a content-addressed `_vsl_<24hex>` table and returning
// (stripped_prefix, insert_offset, table).
fn extract_string_literals(prefix string) (string, int, StringLitTable) {
	mut tbl := StringLitTable{}
	mut out := strings.new_builder(prefix.len / 2 + 64)
	mut insert_pos := -1
	mut pos := 0
	n := prefix.len
	for pos < n {
		nl := prefix.index_after('\n', pos) or { -1 }
		line_end := if nl >= 0 { nl + 1 } else { n }
		raw_line := prefix[pos..line_end]
		line := if nl >= 0 { prefix[pos..nl] } else { raw_line }
		trimmed := line.trim_space()
		if trimmed == '#pragma push_macro("_SL")' {
			mut l2_end := line_end
			if nl2 := prefix.index_after('\n', line_end) {
				l2_end = nl2 + 1
			} else {
				l2_end = n
			}
			l2 := prefix[line_end..l2_end].trim_space()
			mut l3_end := l2_end
			if nl3 := prefix.index_after('\n', l2_end) {
				l3_end = nl3 + 1
			} else {
				l3_end = n
			}
			l3 := prefix[l2_end..l3_end].trim_space()
			if l2 == '#undef _SL' && l3.starts_with('#define _SL(id, s, n)') {
				mut block_scan := l3_end
				mut pop_end := -1
				for block_scan < n {
					bnl := prefix.index_after('\n', block_scan) or { -1 }
					bend := if bnl >= 0 { bnl + 1 } else { n }
					bline := prefix[block_scan..bend].trim_space()
					if bline == '#pragma pop_macro("_SL")' {
						pop_end = bend
						break
					}
					block_scan = bend
				}
				if pop_end > 0 {
					if insert_pos < 0 {
						insert_pos = out.len
					}
					mut cur := l3_end
					mut kept := strings.new_builder(256)
					for cur < pop_end {
						cnl := prefix.index_after('\n', cur) or { -1 }
						mut cend := if cnl >= 0 { cnl + 1 } else { n }
						mut craw := prefix[cur..cend]
						mut ctrim := craw.trim_space()
						if ctrim == '#undef _SL' || ctrim == '#pragma pop_macro("_SL")' {
							cur = cend
							continue
						}
						if ctrim.starts_with('_SL(') && !ctrim.ends_with(');') {
							mut acc := strings.new_builder(craw.len * 2)
							acc.write_string(craw)
							mut scan_ml := cend
							for scan_ml < pop_end {
								mnl := prefix.index_after('\n', scan_ml) or { -1 }
								mend := if mnl >= 0 { mnl + 1 } else { n }
								mraw := prefix[scan_ml..mend]
								mtrim := mraw.trim_space()
								if mtrim == '#undef _SL' || mtrim == '#pragma pop_macro("_SL")' {
									break
								}
								acc.write_string(mraw)
								scan_ml = mend
								if mtrim.ends_with(');') {
									break
								}
							}
							craw = acc.str()
							ctrim = craw.trim_space()
							cend = scan_ml
						}
						if !parse_and_record_sl_line(ctrim, craw, mut tbl) {
							kept.write_string(craw)
						}
						cur = cend
					}
					if kept.len > 0 {
						out.write_string('#pragma push_macro("_SL")\n#undef _SL\n#define _SL(id, s, n) static const string id = {(u8*)s, n, 1}\n')
						out.write_string(kept.str())
						out.write_string('#undef _SL\n#pragma pop_macro("_SL")\n')
					}
					pos = pop_end
					continue
				}
			}
		}
		if trimmed.starts_with('_SL(') && parse_and_record_sl_line(trimmed, raw_line, mut tbl) {
			if insert_pos < 0 {
				insert_pos = out.len
			}
			pos = line_end
			continue
		}
		out.write_string(raw_line)
		pos = line_end
	}
	res := out.str()
	if insert_pos < 0 {
		insert_pos = res.len
	}
	return res, insert_pos, tbl
}

fn parse_and_record_sl_line(trimmed string, raw_entry string, mut tbl StringLitTable) bool {
	if !trimmed.starts_with('_SL(') || !trimmed.ends_with(');') {
		return false
	}
	inner := trimmed[4..trimmed.len - 2]
	comma := inner.index(',') or { return false }
	orig_id := inner[..comma].trim_space()
	rest := inner[comma + 1..].trim_space()
	if !is_sl_orig_ident(orig_id) || rest.len == 0 {
		return false
	}
	base_hex := sha256.hexhash(rest)[..24]
	mut stable_id := '_vsl_${base_hex}'
	mut suffix := 1
	for {
		if existing := tbl.stable_to_rest[stable_id] {
			if existing == rest {
				break
			}
			stable_id = '_vsl_${base_hex}_${suffix}'
			suffix++
		} else {
			tbl.stable_to_rest[stable_id] = rest
			break
		}
	}
	tbl.orig_to_stable[orig_id] = stable_id
	tbl.orig_to_raw[orig_id] = raw_entry
	return true
}

// exclude_colliding_sl_names scans non-`_SL` C source for declarations, macro
// names, or `##` token pastes that collide with any `_s<N>` in `tbl`, removes
// those entries from `tbl.orig_to_stable`, and returns a `_SL` block preserving
// their original `_s<N>` definitions verbatim (fail-closed).
fn exclude_colliding_sl_names(sources []string, mut tbl StringLitTable) string {
	if tbl.orig_to_stable.len == 0 {
		return ''
	}
	mut collisions := map[string]bool{}
	for src in sources {
		scan_sl_collisions(src, &tbl, mut collisions)
	}
	if collisions.len == 0 {
		return ''
	}
	mut cnames := collisions.keys()
	cnames.sort()
	mut sb := strings.new_builder(cnames.len * 80 + 128)
	sb.writeln('#pragma push_macro("_SL")')
	sb.writeln('#undef _SL')
	sb.writeln('#define _SL(id, s, n) static const string id = {(u8*)s, n, 1}')
	for name in cnames {
		tbl.orig_to_stable.delete(name)
		if raw := tbl.orig_to_raw[name] {
			sb.write_string(raw)
			if !raw.ends_with('\n') {
				sb.write_u8(`\n`)
			}
		}
	}
	sb.writeln('#undef _SL')
	sb.writeln('#pragma pop_macro("_SL")')
	return sb.str()
}

fn scan_sl_collisions(src string, tbl &StringLitTable, mut collisions map[string]bool) {
	mut i := 0
	n := src.len
	mut at_line_start := true
	mut prev_ident := ''
	mut prev_sig := u8(0)
	mut prev_prev_sig := u8(0)
	mut after_defined := false
	for i < n {
		ch := src[i]
		if ch == `\n` {
			at_line_start = true
			after_defined = false
			i++
			continue
		}
		if at_line_start && (ch == ` ` || ch == `\t` || ch == `\r`) {
			i++
			continue
		}
		if at_line_start && ch == `#` {
			at_line_start = false
			i++
			for i < n && (src[i] == ` ` || src[i] == `\t`) {
				i++
			}
			dstart := i
			for i < n && is_c_ident_char(src[i]) {
				i++
			}
			dir := src[dstart..i]
			if dir in ['include', 'include_next'] {
				for i < n && src[i] != `\n` {
					i++
				}
				continue
			}
			if dir in ['define', 'ifdef', 'ifndef', 'undef'] {
				for i < n && (src[i] == ` ` || src[i] == `\t`) {
					i++
				}
				nstart := i
				for i < n && is_c_ident_char(src[i]) {
					i++
				}
				mname := src[nstart..i]
				if mname in tbl.orig_to_stable {
					collisions[mname] = true
				}
			}
			prev_ident = ''
			prev_prev_sig = 0
			prev_sig = 0
			continue
		}
		at_line_start = false
		if ch == `"` || ch == `'` {
			quote := ch
			i++
			for i < n {
				c := src[i]
				if c == `\\` && i + 1 < n {
					i += 2
					continue
				}
				i++
				if c == quote {
					break
				}
			}
			prev_ident = ''
			prev_prev_sig = prev_sig
			prev_sig = quote
			continue
		}
		if ch == `/` && i + 1 < n {
			if src[i + 1] == `/` {
				i = skip_line_comment(src, i + 2)
				continue
			}
			if src[i + 1] == `*` {
				i += 2
				for i + 1 < n && !(src[i] == `*` && src[i + 1] == `/`) {
					i++
				}
				i = if i + 1 < n { i + 2 } else { n }
				continue
			}
		}
		if is_c_ident_start(ch) {
			start := i
			i++
			for i < n && is_c_ident_char(src[i]) {
				i++
			}
			ident := src[start..i]
			if ident == 'defined' {
				after_defined = true
				prev_ident = ident
				prev_prev_sig = prev_sig
				prev_sig = src[i - 1]
				continue
			}
			if is_sl_orig_ident(ident) && ident in tbl.orig_to_stable {
				// Look ahead for `(` or `##` past whitespace.
				mut la := i
				for la < n && (src[la] == ` ` || src[la] == `\t`) {
					la++
				}
				next_is_call := la < n && src[la] == `(`
				next_is_paste := la + 1 < n && src[la] == `#` && src[la + 1] == `#`
				prev_is_paste := prev_prev_sig == `#` && prev_sig == `#`
				prev_is_type_decl := prev_sig == `*`
					|| (prev_ident.len > 0 && prev_ident !in ['return', 'case', 'else', 'sizeof',
						'typeof', 'goto'])
				if after_defined || next_is_call || next_is_paste || prev_is_paste
					|| prev_is_type_decl {
					collisions[ident] = true
				}
			}
			after_defined = false
			prev_ident = ident
			prev_prev_sig = prev_sig
			prev_sig = src[i - 1]
			continue
		}
		if ch != ` ` && ch != `\t` && ch != `\r` {
			if ch != `(` {
				after_defined = false
			}
			prev_ident = ''
			prev_prev_sig = prev_sig
			prev_sig = ch
		}
		i++
	}
}

// rewrite_sl_refs replaces whole-identifier `_s<N>` tokens (outside strings,
// char literals, comments, `#include`, macro names, `##` pasting, and
// `.`/`->` member accesses) with their stable `_vsl_<24hex>` names.
fn rewrite_sl_refs(src string, tbl &StringLitTable) (string, []string) {
	if tbl.orig_to_stable.len == 0 || src.len == 0 {
		return src, []string{}
	}
	mut out := strings.new_builder(src.len + src.len / 16)
	mut used := map[string]bool{}
	mut i := 0
	mut seg_start := 0
	mut at_line_start := true
	mut prev_sig := u8(0)
	mut prev_prev_sig := u8(0)
	mut after_defined := false
	n := src.len
	for i < n {
		ch := src[i]
		if ch == `\n` {
			at_line_start = true
			after_defined = false
			i++
			continue
		}
		if at_line_start && (ch == ` ` || ch == `\t` || ch == `\r`) {
			i++
			continue
		}
		if at_line_start && ch == `#` {
			at_line_start = false
			i++
			for i < n && (src[i] == ` ` || src[i] == `\t`) {
				i++
			}
			dstart := i
			for i < n && is_c_ident_char(src[i]) {
				i++
			}
			dir := src[dstart..i]
			if dir in ['include', 'include_next'] {
				for i < n && src[i] != `\n` {
					i++
				}
				prev_prev_sig = 0
				prev_sig = 0
				continue
			}
			if dir in ['define', 'ifdef', 'ifndef', 'undef'] {
				for i < n && (src[i] == ` ` || src[i] == `\t`) {
					i++
				}
				for i < n && is_c_ident_char(src[i]) {
					i++
				}
			}
			prev_prev_sig = 0
			prev_sig = 0
			continue
		}
		at_line_start = false
		if ch == `"` || ch == `'` {
			quote := ch
			i++
			for i < n {
				c := src[i]
				if c == `\\` && i + 1 < n {
					i += 2
					continue
				}
				i++
				if c == quote {
					break
				}
			}
			prev_prev_sig = prev_sig
			prev_sig = quote
			continue
		}
		if ch == `/` && i + 1 < n {
			nxt := src[i + 1]
			if nxt == `/` {
				i = skip_line_comment(src, i + 2)
				continue
			}
			if nxt == `*` {
				i += 2
				for i + 1 < n && !(src[i] == `*` && src[i + 1] == `/`) {
					i++
				}
				i = if i + 1 < n { i + 2 } else { n }
				continue
			}
		}
		if is_c_ident_start(ch) {
			start := i
			i++
			for i < n && is_c_ident_char(src[i]) {
				i++
			}
			if src[start..i] == 'defined' {
				after_defined = true
				prev_prev_sig = prev_sig
				prev_sig = src[i - 1]
				continue
			}
			is_dot_member := prev_sig == `.`
			is_arrow_member := prev_prev_sig == `-` && prev_sig == `>`
			is_prev_paste := prev_prev_sig == `#` && prev_sig == `#`
			if !after_defined && !is_dot_member && !is_arrow_member && !is_prev_paste
				&& i - start >= 3 && src[start] == `_` && src[start + 1] == `s` {
				mut all_digits := true
				for j := start + 2; j < i; j++ {
					if src[j] < `0` || src[j] > `9` {
						all_digits = false
						break
					}
				}
				if all_digits {
					mut la := i
					for la < n && (src[la] == ` ` || src[la] == `\t`) {
						la++
					}
					is_next_paste := la + 1 < n && src[la] == `#` && src[la + 1] == `#`
					if !is_next_paste {
						orig := src[start..i]
						if stable_id := tbl.orig_to_stable[orig] {
							out.write_string(src[seg_start..start])
							out.write_string(stable_id)
							seg_start = i
							used[stable_id] = true
						}
					}
				}
			}
			after_defined = false
			prev_prev_sig = prev_sig
			prev_sig = src[i - 1]
			continue
		}
		if ch != ` ` && ch != `\t` && ch != `\r` {
			if ch != `(` {
				after_defined = false
			}
			prev_prev_sig = prev_sig
			prev_sig = ch
		}
		i++
	}
	if seg_start == 0 {
		return src, []string{}
	}
	out.write_string(src[seg_start..n])
	mut used_ids := used.keys()
	used_ids.sort()
	return out.str(), used_ids
}

fn format_sl_block(used_ids []string, tbl &StringLitTable) string {
	if used_ids.len == 0 {
		return ''
	}
	mut sb := strings.new_builder(used_ids.len * 80 + 128)
	sb.writeln('#pragma push_macro("_SL")')
	sb.writeln('#undef _SL')
	sb.writeln('#define _SL(id, s, n) static const string id = {(u8*)s, n, 1}')
	for sid in used_ids {
		if rest := tbl.stable_to_rest[sid] {
			sb.writeln('_SL(${sid}, ${rest});')
		}
	}
	sb.writeln('#undef _SL')
	sb.writeln('#pragma pop_macro("_SL")')
	return sb.str()
}

fn filter_out_sl_ids(used_ids []string, skip map[string]bool) []string {
	if skip.len == 0 || used_ids.len == 0 {
		return used_ids
	}
	mut filtered := []string{cap: used_ids.len}
	for sid in used_ids {
		if sid !in skip {
			filtered << sid
		}
	}
	return filtered
}

// insert_sl_block_in_header places header-referenced `_SL` definitions AFTER
// both `struct string { ... };` and `typedef struct string string;` (never at
// line 1 before `string` is defined) so PCH and chunks see a complete type.
fn insert_sl_block_in_header(hdr_rw string, sl_block string) string {
	if sl_block.len == 0 {
		return hdr_rw
	}
	mut anchor := -1
	for needle in ['\nstruct string {', '\ntypedef struct string {', 'struct string {',
		'typedef struct string {'] {
		if idx := hdr_rw.index(needle) {
			// Handle both `struct string { ... };` and `typedef struct string { ... } string;`
			if rbrace := hdr_rw.index_after('}', idx) {
				if semi := hdr_rw.index_after(';', rbrace) {
					mut pos := semi + 1
					for pos < hdr_rw.len && hdr_rw[pos] != `\n` {
						pos++
					}
					if pos < hdr_rw.len {
						pos++
					}
					if pos > anchor {
						anchor = pos
					}
				}
			}
		}
	}
	for td in ['\ntypedef struct string string;', 'typedef struct string string;'] {
		if idx := hdr_rw.index(td) {
			mut pos := idx + td.len
			for pos < hdr_rw.len && hdr_rw[pos] != `\n` {
				pos++
			}
			if pos < hdr_rw.len {
				pos++
			}
			if pos > anchor {
				anchor = pos
			}
		}
	}
	if anchor < 0 {
		if vi := hdr_rw.index('\nvoid _vinit(void);') {
			anchor = vi + 1
		} else {
			return '${hdr_rw}\n${sl_block}'
		}
	}
	return '${hdr_rw[..anchor]}${sl_block}\n${hdr_rw[anchor..]}'
}

struct HeaderDeclIndex {
	base_sig      string
	decl_hashes   []string
	decl_edges    [][]int
	name_to_decls map[string][]int
}

fn is_c_keyword(s string) bool {
	return match s {
		'if', 'else', 'for', 'while', 'do', 'switch', 'case', 'default', 'break', 'continue',
		'return', 'goto', 'struct', 'union', 'enum', 'typedef', 'extern', 'static', 'const',
		'volatile', 'inline', 'restrict', 'signed', 'unsigned', 'void', 'sizeof', 'typeof',
		'register', 'auto', 'NULL', 'V_NULL', 'true', 'false', '__attribute__', '__attribute',
		'__extension__', '__inline', '__inline__', '__restrict', '__restrict__', '__typeof__',
		'_Alignas', '_Alignof', '_Atomic', '_Generic', '_Noreturn', '_Static_assert',
		'_Thread_local', 'V_CRT_CALL', 'V_CRT_LINKAGE', 'V_WEAK', 'V_NOINLINE', 'V_THREAD_LOCAL' {
			true
		}
		else {
			false
		}
	}
}

fn scan_c_identifiers_into(src string, mut seen map[string]bool) {
	mut i := 0
	n := src.len
	for i < n {
		ch := src[i]
		if ch == `"` || ch == `'` {
			quote := ch
			i++
			for i < n {
				c := src[i]
				if c == `\\` && i + 1 < n {
					i += 2
					continue
				}
				i++
				if c == quote {
					break
				}
			}
			continue
		}
		if ch == `/` && i + 1 < n {
			nxt := src[i + 1]
			if nxt == `/` {
				i = skip_line_comment(src, i + 2)
				continue
			}
			if nxt == `*` {
				i += 2
				for i + 1 < n && !(src[i] == `*` && src[i + 1] == `/`) {
					i++
				}
				i = if i + 1 < n { i + 2 } else { n }
				continue
			}
		}
		if is_c_ident_start(ch) {
			start := i
			i++
			for i < n && is_c_ident_char(src[i]) {
				i++
			}
			ident := src[start..i]
			if !is_c_keyword(ident) {
				seen[ident] = true
			}
			continue
		}
		i++
	}
}

fn update_line_scan_state(line string, in_comment_in bool, brace_in int) (bool, int, u8) {
	mut in_comment := in_comment_in
	mut brace := brace_in
	mut last_sig := u8(0)
	mut i := 0
	n := line.len
	for i < n {
		ch := line[i]
		if in_comment {
			if ch == `*` && i + 1 < n && line[i + 1] == `/` {
				in_comment = false
				i += 2
			} else {
				i++
			}
			continue
		}
		if ch == `"` || ch == `'` {
			quote := ch
			i++
			for i < n {
				c := line[i]
				if c == `\\` && i + 1 < n {
					i += 2
					continue
				}
				i++
				if c == quote {
					break
				}
			}
			last_sig = quote
			continue
		}
		if ch == `/` && i + 1 < n {
			if line[i + 1] == `/` {
				break
			}
			if line[i + 1] == `*` {
				in_comment = true
				i += 2
				continue
			}
		}
		if ch == `{` {
			brace++
			last_sig = ch
		} else if ch == `}` {
			if brace > 0 {
				brace--
			}
			last_sig = ch
		} else if ch != ` ` && ch != `\t` && ch != `\r` && ch != `\n` {
			last_sig = ch
		}
		i++
	}
	return in_comment, brace, last_sig
}

fn extract_last_ident_before(s string, end_pos int) string {
	mut end := end_pos
	for end > 0 && !is_c_ident_char(s[end - 1]) {
		end--
	}
	mut start := end
	for start > 0 && is_c_ident_char(s[start - 1]) {
		start--
	}
	if start < end && is_c_ident_start(s[start]) {
		return s[start..end]
	}
	return ''
}

fn find_matching_rparen(s string, lparen int) int {
	mut depth := 0
	for i := lparen; i < s.len; i++ {
		if s[i] == `(` {
			depth++
		} else if s[i] == `)` {
			depth--
			if depth == 0 {
				return i
			}
		}
	}
	return -1
}

fn update_pragma_pack_state(trimmed string, pack_depth int, pack_active bool) (int, bool) {
	if !trimmed.starts_with('#pragma') {
		return pack_depth, pack_active
	}
	rest := trimmed['#pragma'.len..].trim_space()
	if !rest.starts_with('pack') {
		return pack_depth, pack_active
	}
	after_pack := rest['pack'.len..].trim_space()
	if !after_pack.starts_with('(') {
		return pack_depth, pack_active
	}
	rp := find_matching_rparen(after_pack, 0)
	if rp < 0 {
		return pack_depth, true
	}
	inner := after_pack[1..rp].trim_space()
	if inner.len == 0 {
		return pack_depth, false
	}
	if inner == 'push' || inner.starts_with('push,') || inner.starts_with('push ') {
		return pack_depth + 1, pack_active
	}
	if inner == 'pop' || inner.starts_with('pop,') || inner.starts_with('pop ') {
		if pack_depth > 0 {
			return pack_depth - 1, pack_active
		}
		return 0, false
	}
	return pack_depth, true
}

fn is_v_generated_type_name(name string) bool {
	return name.contains('__') || name.starts_with('_fn_ptr_') || name.starts_with('Array_')
		|| name.starts_with('Map_') || name.starts_with('Option_') || name.starts_with('Result_')
		|| name.starts_with('multi_return_') || name.starts_with('_v_embed_')
}

fn classify_header_decl_names(item string) []string {
	trimmed := item.trim_space()
	if trimmed.len == 0 || trimmed.starts_with('/*') || trimmed.starts_with('//') {
		return []string{}
	}
	// Object-like V `#define mod__const (...)`
	if trimmed.starts_with('#define ') {
		rest := trimmed['#define '.len..].trim_left(' \t')
		mut end := 0
		for end < rest.len && is_c_ident_char(rest[end]) {
			end++
		}
		if end == 0 || end >= rest.len {
			return []string{}
		}
		// Never index function-like macros (`#define FOO(x) ...`) — keep in base.
		if rest[end] != ` ` && rest[end] != `\t` {
			return []string{}
		}
		name := rest[..end]
		if name.contains('__') && is_valid_c_ident(name) && !is_c_keyword(name) {
			return [name]
		}
		return []string{}
	}
	if trimmed.starts_with('#') {
		return []string{}
	}
	// Fail closed to `base_sb` on any embedded comments or compiler attributes.
	if trimmed.contains('/*') || trimmed.contains('//') || trimmed.contains('__attribute__') {
		return []string{}
	}
	// `typedef ... (*Name)(...);` (including `typedef struct Ret (*Name)(...);`)
	if trimmed.starts_with('typedef ') && trimmed.ends_with(';') && !trimmed.contains('{') {
		if fp_idx := trimmed.index('(*') {
			// Reject nested function-pointer declarators or multiple `(*`.
			if trimmed.index_after('(*', fp_idx + 2) != none {
				return []string{}
			}
			rp_idx := trimmed.index_after(')', fp_idx + 2) or { return []string{} }
			name := trimmed[fp_idx + 2..rp_idx].trim_space()
			if !is_valid_c_ident(name) || is_c_keyword(name) {
				return []string{}
			}
			// Require parameter list immediately following `(*Name)` ending at `);`.
			after_rp := trimmed[rp_idx + 1..trimmed.len - 1].trim_space()
			if after_rp.starts_with('(') && find_matching_rparen(after_rp, 0) == after_rp.len - 1 {
				return [name]
			}
			return []string{}
		}
	}
	// `typedef enum [Tag] { A = 0, B = 1 } Name;`
	if trimmed.starts_with('typedef enum') && trimmed.ends_with(';') {
		lbrace := trimmed.index('{') or { return []string{} }
		rbrace := trimmed.last_index('}') or { return []string{} }
		if rbrace <= lbrace {
			return []string{}
		}
		alias := trimmed[rbrace + 1..trimmed.len - 1].trim_space()
		if !is_valid_c_ident(alias) || is_c_keyword(alias) {
			return []string{}
		}
		mut names := [alias]
		tag := trimmed['typedef enum'.len..lbrace].trim_space()
		if tag.len > 0 {
			if !is_valid_c_ident(tag) || is_c_keyword(tag) {
				return []string{}
			}
			if tag != alias {
				names << tag
			}
		}
		body := trimmed[lbrace + 1..rbrace]
		for entry in body.split(',') {
			e := entry.trim_space()
			if e.len == 0 {
				continue
			}
			lhs := if eq := e.index('=') { e[..eq].trim_space() } else { e }
			if !is_valid_c_ident(lhs) || is_c_keyword(lhs) {
				return []string{}
			}
			names << lhs
		}
		return names
	}
	// `typedef struct [Tag] { ... } Name;` or `typedef union [Tag] { ... } Name;`
	if (trimmed.starts_with('typedef struct') || trimmed.starts_with('typedef union'))
		&& trimmed.ends_with(';') {
		if rbrace := trimmed.last_index('}') {
			alias := trimmed[rbrace + 1..trimmed.len - 1].trim_space()
			if !is_valid_c_ident(alias) || is_c_keyword(alias) {
				return []string{}
			}
			mut names := [alias]
			if lbrace := trimmed.index('{') {
				kw_len := if trimmed.starts_with('typedef struct') { 14 } else { 13 }
				tag := trimmed[kw_len..lbrace].trim_space()
				if tag.len > 0 {
					if !is_valid_c_ident(tag) || is_c_keyword(tag) {
						return []string{}
					}
					if tag != alias {
						names << tag
					}
				}
			}
			return names
		}
		if trimmed.contains('(') || trimmed.contains(',') {
			return []string{}
		}
		// Array typedef `typedef struct Tag Array_fixed_...[N];`
		if lb := trimmed.index('[') {
			tail := trimmed[..lb].trim_space()
			name := extract_last_ident_before(tail, tail.len)
			if is_valid_c_ident(name) && !is_c_keyword(name) && is_v_generated_type_name(name) {
				return [name]
			}
			return []string{}
		}
		// Forward typedef: `typedef struct Foo Foo;`
		parts := trimmed[..trimmed.len - 1].fields()
		if parts.len == 4 && is_valid_c_ident(parts[2]) && is_valid_c_ident(parts[3])
			&& !is_c_keyword(parts[2]) && !is_c_keyword(parts[3]) {
			if parts[2] == parts[3] {
				return [parts[3]]
			}
			return [parts[2], parts[3]]
		}
		return []string{}
	}
	// `struct Name { ... };` or `union Name { ... };` (reject `struct Name { ... } var;`)
	if (trimmed.starts_with('struct ') || trimmed.starts_with('union ')) && trimmed.ends_with(';') {
		lbrace := trimmed.index('{') or { return []string{} }
		rbrace := trimmed.last_index('}') or { return []string{} }
		if rbrace <= lbrace || trimmed[rbrace + 1..trimmed.len - 1].trim_space().len != 0 {
			return []string{}
		}
		kw_len := if trimmed.starts_with('struct ') { 7 } else { 6 }
		name := trimmed[kw_len..lbrace].trim_space()
		if is_valid_c_ident(name) && !is_c_keyword(name) {
			return [name]
		}
		return []string{}
	}
	// `typedef <type> Name;` or `typedef <type> Name[N];` (reject fn typedefs & multi-decls)
	if trimmed.starts_with('typedef ') && trimmed.ends_with(';') && !trimmed.contains('{')
		&& !trimmed.contains('(') && !trimmed.contains(',') {
		mut tail := trimmed[..trimmed.len - 1].trim_space()
		if lb := tail.index('[') {
			tail = tail[..lb].trim_space()
		}
		name := extract_last_ident_before(tail, tail.len)
		if is_valid_c_ident(name) && !is_c_keyword(name) && is_v_generated_type_name(name) {
			return [name]
		}
		return []string{}
	}
	// `extern <type> Name;` or `extern <type> Name[N];` (reject multi-decls & fn-ptrs)
	if trimmed.starts_with('extern ') && trimmed.ends_with(';') && !trimmed.contains('(')
		&& !trimmed.contains('{') && !trimmed.contains(',') {
		mut tail := trimmed[..trimmed.len - 1].trim_space()
		if lb := tail.index('[') {
			tail = tail[..lb].trim_space()
		}
		name := extract_last_ident_before(tail, tail.len)
		if is_valid_c_ident(name) && !is_c_keyword(name) && is_v_generated_type_name(name) {
			return [name]
		}
		return []string{}
	}
	// `static ... Name(...) { ... }` (V thread wrappers & module static helpers)
	if trimmed.starts_with('static ') && trimmed.contains('{') {
		lbrace := trimmed.index('{') or { return []string{} }
		sig := trimmed[..lbrace].trim_space()
		if sig.contains('(*') {
			return []string{}
		}
		lparen := sig.index('(') or { return []string{} }
		if find_matching_rparen(sig, lparen) != sig.len - 1 {
			return []string{}
		}
		before := sig[..lparen].trim_space()
		if before.contains(',') || before.contains('=') {
			return []string{}
		}
		name := extract_last_ident_before(before, before.len)
		if is_valid_c_ident(name) && !is_c_keyword(name) && name.contains('__') {
			return [name]
		}
		return []string{}
	}
	// Top-level function prototype: `RetType Name(...);`
	// Reject `(*`, `(name)(...)`, multi-declarators, and keyword/macro mis-keys.
	if trimmed.ends_with(');') && !trimmed.contains('{') && !trimmed.starts_with('typedef ')
		&& !trimmed.contains('(*') {
		lparen := trimmed.index('(') or { return []string{} }
		if find_matching_rparen(trimmed, lparen) != trimmed.len - 2 {
			return []string{}
		}
		before := trimmed[..lparen].trim_space()
		if before.len == 0 || before.contains(',') || before.contains('=') {
			return []string{}
		}
		name := extract_last_ident_before(before, before.len)
		if before.ends_with(name) && is_valid_c_ident(name) && !is_c_keyword(name) {
			return [name]
		}
	}
	return []string{}
}

// build_header_decl_index parses `header` into `base_sig` (always included in
// every chunk key, INCLUDING transitive closure of indexed decls referenced by
// `base_sb` AND any declarations inside `#pragma pack`) and indexed named
// declarations with precomputed directed transitive edges.
fn build_header_decl_index(header string) HeaderDeclIndex {
	mut base_sb := strings.new_builder(header.len / 8 + 1024)
	mut decl_texts := []string{cap: 16384}
	mut decl_hashes := []string{cap: 16384}
	mut name_to_decls := map[string][]int{}

	mut pos := 0
	n := header.len
	mut pp_depth := 0
	mut brace_depth := 0
	mut in_comment := false
	mut pack_depth := 0
	mut pack_active := false
	mut item_sb := strings.new_builder(256)
	mut item_is_pp_block := false
	mut item_is_define := false

	for pos < n {
		nl := header.index_after('\n', pos) or { -1 }
		line_end := if nl >= 0 { nl + 1 } else { n }
		raw_line := header[pos..line_end]
		line := if nl >= 0 { header[pos..nl] } else { raw_line }
		trimmed := line.trim_space()
		pos = line_end

		if item_sb.len == 0 {
			if trimmed.len == 0 && !in_comment {
				continue
			}
			if !in_comment && pp_depth == 0 && brace_depth == 0 {
				if trimmed.starts_with('#if') {
					pp_depth = 1
					item_is_pp_block = true
					item_sb.write_string(raw_line)
					continue
				}
				if trimmed.starts_with('#define ') {
					item_sb.write_string(raw_line)
					if trimmed.ends_with('\\') {
						item_is_define = true
						continue
					}
					item_text := item_sb.str()
					item_sb = strings.new_builder(256)
					if pack_depth > 0 || pack_active {
						base_sb.write_string(item_text)
					} else {
						record_header_item(item_text, mut base_sb, mut decl_texts, mut decl_hashes,
							mut name_to_decls)
					}
					continue
				}
				if trimmed.starts_with('#') {
					pack_depth, pack_active = update_pragma_pack_state(trimmed, pack_depth, pack_active)
					base_sb.write_string(raw_line)
					continue
				}
			}
		}

		if item_is_pp_block {
			item_sb.write_string(raw_line)
			if trimmed.starts_with('#pragma') {
				pack_depth, pack_active = update_pragma_pack_state(trimmed, pack_depth, pack_active)
			}
			if trimmed.starts_with('#if') {
				pp_depth++
			} else if trimmed.starts_with('#endif') && pp_depth > 0 {
				pp_depth--
				if pp_depth == 0 {
					base_sb.write_string(item_sb.str())
					item_sb = strings.new_builder(256)
					item_is_pp_block = false
				}
			}
			continue
		}

		if item_is_define {
			item_sb.write_string(raw_line)
			if !trimmed.ends_with('\\') {
				item_text := item_sb.str()
				item_sb = strings.new_builder(256)
				item_is_define = false
				if pack_depth > 0 || pack_active {
					base_sb.write_string(item_text)
				} else {
					record_header_item(item_text, mut base_sb, mut decl_texts, mut decl_hashes,
						mut name_to_decls)
				}
			}
			continue
		}

		item_sb.write_string(raw_line)
		new_comment, new_brace, last_sig := update_line_scan_state(line, in_comment, brace_depth)
		in_comment = new_comment
		brace_depth = new_brace
		if !in_comment && brace_depth == 0 && (last_sig == `;` || last_sig == `}`) {
			item_text := item_sb.str()
			item_sb = strings.new_builder(256)
			if pack_depth > 0 || pack_active {
				base_sb.write_string(item_text)
			} else {
				record_header_item(item_text, mut base_sb, mut decl_texts, mut decl_hashes, mut
					name_to_decls)
			}
		}
	}
	if item_sb.len > 0 {
		base_sb.write_string(item_sb.str())
	}

	// Precompute decl -> decl directed edges via referenced identifiers.
	mut decl_edges := [][]int{len: decl_texts.len}
	for i, txt in decl_texts {
		mut seen := map[string]bool{}
		scan_c_identifiers_into(txt, mut seen)
		mut edge_seen := map[int]bool{}
		mut edges := []int{}
		for ident, _ in seen {
			if targets := name_to_decls[ident] {
				for tgt in targets {
					if tgt != i && !edge_seen[tgt] {
						edge_seen[tgt] = true
						edges << tgt
					}
				}
			}
		}
		decl_edges[i] = edges
	}

	// Fold transitive closure of all indexed decls reachable from `base_sb`
	// (e.g., macros like `array_set` -> `array__set`) into `base_sig`.
	base_text := base_sb.str()
	mut base_idents := map[string]bool{}
	scan_c_identifiers_into(base_text, mut base_idents)
	mut b_visited := []bool{len: decl_hashes.len}
	mut b_queue := []int{cap: 256}
	for ident, _ in base_idents {
		if targets := name_to_decls[ident] {
			for d in targets {
				if !b_visited[d] {
					b_visited[d] = true
					b_queue << d
				}
			}
		}
	}
	mut b_head := 0
	for b_head < b_queue.len {
		u := b_queue[b_head]
		b_head++
		for v in decl_edges[u] {
			if !b_visited[v] {
				b_visited[v] = true
				b_queue << v
			}
		}
	}
	mut base_dep_hashes := []string{cap: b_queue.len}
	for d in b_queue {
		base_dep_hashes << decl_hashes[d]
	}
	base_dep_hashes.sort()
	base_sig := sha256.hexhash('${sha256.hexhash(base_text)}\x00${base_dep_hashes.join('\n')}')

	return HeaderDeclIndex{
		base_sig:      base_sig
		decl_hashes:   decl_hashes
		decl_edges:    decl_edges
		name_to_decls: name_to_decls
	}
}

fn record_header_item(item_text string, mut base_sb strings.Builder, mut decl_texts []string, mut decl_hashes []string, mut name_to_decls map[string][]int) {
	trimmed := item_text.trim_space()
	if trimmed.len == 0 {
		return
	}
	names := classify_header_decl_names(trimmed)
	if names.len == 0 {
		base_sb.write_string(item_text)
		return
	}
	idx := decl_texts.len
	decl_texts << trimmed
	decl_hashes << sha256.hexhash(trimmed)
	for name in names {
		name_to_decls[name] << idx
	}
}

// chunk_decls_signature computes the canonical order-invariant SHA-256 of the
// transitive closure of declarations in `idx` referenced by `chunk`.
fn chunk_decls_signature(chunk string, idx &HeaderDeclIndex) string {
	mut visited := []bool{len: idx.decl_hashes.len}
	mut queue := []int{cap: 512}
	mut idents := map[string]bool{}
	scan_c_identifiers_into(chunk, mut idents)
	for ident, _ in idents {
		if targets := idx.name_to_decls[ident] {
			for d in targets {
				if !visited[d] {
					visited[d] = true
					queue << d
				}
			}
		}
	}
	mut head := 0
	for head < queue.len {
		u := queue[head]
		head++
		for v in idx.decl_edges[u] {
			if !visited[v] {
				visited[v] = true
				queue << v
			}
		}
	}
	mut hashes := []string{cap: queue.len}
	for d in queue {
		hashes << idx.decl_hashes[d]
	}
	hashes.sort()
	return sha256.hexhash(hashes.join('\n'))
}

// fn_module_group_key groups functions by 2-level module/type prefix
// (`mod__Type` when >= 2 `__` separators exist, `mod` when 1 exists, else
// `_global`) so single-module edits stay localized to 1-2 chunks.
fn fn_module_group_key(fn_name string) string {
	first := fn_name.index('__') or { return '_global' }
	if second := fn_name.index_after('__', first + 2) {
		return fn_name[..second]
	}
	return fn_name[..first]
}

struct ChunkFnItem {
	key  string
	body string
}

fn split_body_into_chunks_grouped(body string, num_chunks int) []GroupedChunk {
	mut buckets := [][]ChunkFnItem{len: num_chunks}
	mut item_start := 0
	mut line_start := 0
	mut pp_depth := 0
	for line_start < body.len {
		line_end := body.index_after('\n', line_start) or { body.len }
		line := body[line_start..line_end]
		if line.starts_with('#if') {
			pp_depth++
		} else if line.starts_with('#endif') && pp_depth > 0 {
			pp_depth--
		}
		next_pos := if line_end < body.len { line_end + 1 } else { body.len }
		if line == '}' && pp_depth == 0 {
			item := body[item_start..next_pos]
			fn_name := extract_fn_bucket_key(item)
			group := fn_module_group_key(fn_name)
			idx := int(fnv1a_64(group) % u64(num_chunks))
			buckets[idx] << ChunkFnItem{
				key:  fn_name
				body: item
			}
			item_start = next_pos
		}
		line_start = next_pos
	}
	if item_start < body.len {
		tail := body[item_start..]
		if tail.trim_space().len > 0 {
			buckets[0] << ChunkFnItem{
				key:  '~tail'
				body: tail
			}
		}
	}
	mut chunks := []GroupedChunk{cap: num_chunks}
	for bid, mut b in buckets {
		if b.len == 0 {
			continue
		}
		b.sort_with_compare(fn (a &ChunkFnItem, c &ChunkFnItem) int {
			if a.key < c.key {
				return -1
			}
			if a.key > c.key {
				return 1
			}
			if a.body < c.body {
				return -1
			}
			if a.body > c.body {
				return 1
			}
			return 0
		})
		mut sb := strings.new_builder(b.len * 1024)
		for it in b {
			sb.write_string(it.body)
		}
		chunks << GroupedChunk{
			bucket_id: bid
			body:      sb.str()
		}
	}
	return chunks
}
