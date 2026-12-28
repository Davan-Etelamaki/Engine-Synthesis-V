// Scope: Strict bounded JSON pre-parse validator (size, depth, array/object
// cardinality, UTF-8, lone surrogates, control/bidi chars, canonical-key dedup),
// canonical/volatile-free JSON SHA-256 hashing, and assert-free markdown table
// header/unit/arithmetic verification for es-receipt-verify.
module main

import crypto.sha256
import math
import strings

const max_receipt_bytes = 1_048_576
const max_json_depth = 64
const max_json_array_items = 1000
const max_json_object_fields = 1000

enum JKind {
	j_null
	j_bool
	j_num
	j_str
	j_arr
	j_obj
}

struct JField {
	key string
	val JNode
}

struct JNode {
	kind     JKind
	bool_val bool
	num_raw  string
	str_val  string
	arr_vals []JNode
	obj_vals []JField
}

struct StrictJsonParser {
	data []u8
mut:
	pos int
}

fn is_forbidden_ctrl_or_bidi(cp u32) bool {
	if cp < 0x20 || cp == 0x7f || (cp >= 0x80 && cp <= 0x9f) {
		return true
	}
	if cp == 0x061c || cp == 0x200e || cp == 0x200f {
		return true
	}
	if cp >= 0x202a && cp <= 0x202e {
		return true
	}
	if cp >= 0x2066 && cp <= 0x2069 {
		return true
	}
	return false
}

fn validate_strict_utf8(data []u8) ! {
	n := data.len
	mut i := 0
	for i < n {
		b0 := data[i]
		if b0 < 0x80 {
			i++
			continue
		}
		if b0 >= 0xc2 && b0 <= 0xdf {
			if i + 1 >= n {
				return error('truncated 2-byte UTF-8 sequence at byte ${i}')
			}
			b1 := data[i + 1]
			if (b1 & 0xc0) != 0x80 {
				return error('invalid 2-byte UTF-8 continuation at byte ${i}')
			}
			cp := (u32(b0 & 0x1f) << 6) | u32(b1 & 0x3f)
			if is_forbidden_ctrl_or_bidi(cp) {
				return error('forbidden control/bidi codepoint U+${cp:04X} at byte ${i}')
			}
			i += 2
			continue
		}
		if b0 >= 0xe0 && b0 <= 0xef {
			if i + 2 >= n {
				return error('truncated 3-byte UTF-8 sequence at byte ${i}')
			}
			b1 := data[i + 1]
			b2 := data[i + 2]
			if (b1 & 0xc0) != 0x80 || (b2 & 0xc0) != 0x80 {
				return error('invalid 3-byte UTF-8 continuation at byte ${i}')
			}
			if b0 == 0xe0 && b1 < 0xa0 {
				return error('overlong 3-byte UTF-8 sequence at byte ${i}')
			}
			if b0 == 0xed && b1 >= 0xa0 {
				return error('UTF-8 surrogate codepoint forbidden at byte ${i}')
			}
			cp := (u32(b0 & 0x0f) << 12) | (u32(b1 & 0x3f) << 6) | u32(b2 & 0x3f)
			if is_forbidden_ctrl_or_bidi(cp) {
				return error('forbidden control/bidi codepoint U+${cp:04X} at byte ${i}')
			}
			i += 3
			continue
		}
		if b0 >= 0xf0 && b0 <= 0xf4 {
			if i + 3 >= n {
				return error('truncated 4-byte UTF-8 sequence at byte ${i}')
			}
			b1 := data[i + 1]
			b2 := data[i + 2]
			b3 := data[i + 3]
			if (b1 & 0xc0) != 0x80 || (b2 & 0xc0) != 0x80 || (b3 & 0xc0) != 0x80 {
				return error('invalid 4-byte UTF-8 continuation at byte ${i}')
			}
			if b0 == 0xf0 && b1 < 0x90 {
				return error('overlong 4-byte UTF-8 sequence at byte ${i}')
			}
			if b0 == 0xf4 && b1 > 0x8f {
				return error('UTF-8 codepoint exceeds U+10FFFF at byte ${i}')
			}
			i += 4
			continue
		}
		return error('invalid UTF-8 lead byte 0x${b0:02x} at byte ${i}')
	}
}

fn (mut p StrictJsonParser) skip_ws() {
	for p.pos < p.data.len {
		c := p.data[p.pos]
		if c == ` ` || c == `\t` || c == `\r` || c == `\n` {
			p.pos++
		} else {
			break
		}
	}
}

fn hex_digit_val(b u8) !u32 {
	if b >= `0` && b <= `9` {
		return u32(b - `0`)
	}
	if b >= `a` && b <= `f` {
		return u32(b - `a` + 10)
	}
	if b >= `A` && b <= `F` {
		return u32(b - `A` + 10)
	}
	return error('invalid hex digit in \\u escape')
}

fn (mut p StrictJsonParser) parse_u16_hex() !u32 {
	if p.pos + 4 > p.data.len {
		return error('truncated \\uXXXX escape at byte ${p.pos}')
	}
	mut v := u32(0)
	for _ in 0 .. 4 {
		d := hex_digit_val(p.data[p.pos])!
		v = (v << 4) | d
		p.pos++
	}
	return v
}

fn append_utf8_cp(mut sb strings.Builder, cp u32) {
	if cp < 0x80 {
		sb.write_u8(u8(cp))
	} else if cp < 0x800 {
		sb.write_u8(u8(0xc0 | (cp >> 6)))
		sb.write_u8(u8(0x80 | (cp & 0x3f)))
	} else if cp < 0x10000 {
		sb.write_u8(u8(0xe0 | (cp >> 12)))
		sb.write_u8(u8(0x80 | ((cp >> 6) & 0x3f)))
		sb.write_u8(u8(0x80 | (cp & 0x3f)))
	} else {
		sb.write_u8(u8(0xf0 | (cp >> 18)))
		sb.write_u8(u8(0x80 | ((cp >> 12) & 0x3f)))
		sb.write_u8(u8(0x80 | ((cp >> 6) & 0x3f)))
		sb.write_u8(u8(0x80 | (cp & 0x3f)))
	}
}

fn (mut p StrictJsonParser) parse_string() !string {
	if p.pos >= p.data.len || p.data[p.pos] != `"` {
		return error('expected opening quote at byte ${p.pos}')
	}
	p.pos++
	mut sb := strings.new_builder(32)
	for p.pos < p.data.len {
		c := p.data[p.pos]
		if c == `"` {
			p.pos++
			return sb.str()
		}
		if c < 0x20 {
			return error('unescaped control byte 0x${c:02x} in JSON string at byte ${p.pos}')
		}
		if c == `\\` {
			p.pos++
			if p.pos >= p.data.len {
				return error('truncated escape sequence at EOF')
			}
			esc := p.data[p.pos]
			p.pos++
			match esc {
				`"` { sb.write_u8(`"`) }
				`\\` { sb.write_u8(`\\`) }
				`/` { sb.write_u8(`/`) }
				`b` { return error('forbidden control escape \\b in receipt JSON') }
				`f` { return error('forbidden control escape \\f in receipt JSON') }
				`n` { sb.write_u8(`\n`) }
				`r` { sb.write_u8(`\r`) }
				`t` { sb.write_u8(`\t`) }
				`u` {
					hi := p.parse_u16_hex()!
					if hi >= 0xdc00 && hi <= 0xdfff {
						return error('lone low surrogate \\u${hi:04X} forbidden')
					}
					mut cp := hi
					if hi >= 0xd800 && hi <= 0xdbff {
						if p.pos + 2 > p.data.len || p.data[p.pos] != `\\`
							|| p.data[p.pos + 1] != `u` {
							return error('lone high surrogate \\u${hi:04X} forbidden')
						}
						p.pos += 2
						lo := p.parse_u16_hex()!
						if lo < 0xdc00 || lo > 0xdfff {
							return error('invalid low surrogate \\u${lo:04X} after high surrogate')
						}
						cp = 0x10000 + (((hi - 0xd800) << 10) | (lo - 0xdc00))
					}
					if is_forbidden_ctrl_or_bidi(cp) {
						return error('forbidden control/bidi escape \\u${cp:04X} in receipt JSON')
					}
					append_utf8_cp(mut sb, cp)
				}
				else {
					return error('invalid JSON escape \\${rune(esc)} at byte ${p.pos - 1}')
				}
			}
			continue
		}
		sb.write_u8(c)
		p.pos++
	}
	return error('unterminated JSON string')
}

fn (mut p StrictJsonParser) parse_number() !string {
	start := p.pos
	if p.pos < p.data.len && p.data[p.pos] == `-` {
		p.pos++
	}
	if p.pos >= p.data.len {
		return error('truncated JSON number')
	}
	if p.data[p.pos] == `0` {
		p.pos++
		if p.pos < p.data.len && p.data[p.pos] >= `0` && p.data[p.pos] <= `9` {
			return error('leading zero forbidden in JSON number at byte ${start}')
		}
	} else if p.data[p.pos] >= `1` && p.data[p.pos] <= `9` {
		for p.pos < p.data.len && p.data[p.pos] >= `0` && p.data[p.pos] <= `9` {
			p.pos++
		}
	} else {
		return error('invalid JSON number at byte ${start}')
	}
	if p.pos < p.data.len && p.data[p.pos] == `.` {
		p.pos++
		if p.pos >= p.data.len || p.data[p.pos] < `0` || p.data[p.pos] > `9` {
			return error('invalid fractional JSON number at byte ${start}')
		}
		for p.pos < p.data.len && p.data[p.pos] >= `0` && p.data[p.pos] <= `9` {
			p.pos++
		}
	}
	if p.pos < p.data.len && (p.data[p.pos] == `e` || p.data[p.pos] == `E`) {
		p.pos++
		if p.pos < p.data.len && (p.data[p.pos] == `+` || p.data[p.pos] == `-`) {
			p.pos++
		}
		if p.pos >= p.data.len || p.data[p.pos] < `0` || p.data[p.pos] > `9` {
			return error('invalid exponent in JSON number at byte ${start}')
		}
		for p.pos < p.data.len && p.data[p.pos] >= `0` && p.data[p.pos] <= `9` {
			p.pos++
		}
	}
	return p.data[start..p.pos].bytestr()
}

fn canonical_key_for_dedup(k string) string {
	return if k == '-0' { '0' } else { k }
}

fn (mut p StrictJsonParser) parse_value(depth int) !JNode {
	p.skip_ws()
	if p.pos >= p.data.len {
		return error('unexpected EOF in JSON value')
	}
	c := p.data[p.pos]
	if c == `{` {
		next_depth := depth + 1
		if next_depth > max_json_depth {
			return error('JSON nesting depth exceeds max ${max_json_depth}')
		}
		p.pos++
		p.skip_ws()
		mut fields := []JField{}
		mut seen_keys := map[string]bool{}
		if p.pos < p.data.len && p.data[p.pos] == `}` {
			p.pos++
			return JNode{ kind: .j_obj, obj_vals: fields }
		}
		for {
			if fields.len >= max_json_object_fields {
				return error('JSON object exceeds max ${max_json_object_fields} fields')
			}
			p.skip_ws()
			key := p.parse_string()!
			ckey := canonical_key_for_dedup(key)
			if ckey in seen_keys {
				return error('duplicate JSON object key "${key}" (canonical "${ckey}")')
			}
			seen_keys[ckey] = true
			p.skip_ws()
			if p.pos >= p.data.len || p.data[p.pos] != `:` {
				return error('expected : after JSON object key at byte ${p.pos}')
			}
			p.pos++
			val := p.parse_value(next_depth)!
			fields << JField{ key: ckey, val: val }
			p.skip_ws()
			if p.pos >= p.data.len {
				return error('unterminated JSON object')
			}
			if p.data[p.pos] == `,` {
				p.pos++
				continue
			}
			if p.data[p.pos] == `}` {
				p.pos++
				return JNode{ kind: .j_obj, obj_vals: fields }
			}
			return error('expected , or } in JSON object at byte ${p.pos}')
		}
	}
	if c == `[` {
		next_depth := depth + 1
		if next_depth > max_json_depth {
			return error('JSON nesting depth exceeds max ${max_json_depth}')
		}
		p.pos++
		p.skip_ws()
		mut items := []JNode{}
		if p.pos < p.data.len && p.data[p.pos] == `]` {
			p.pos++
			return JNode{ kind: .j_arr, arr_vals: items }
		}
		for {
			if items.len >= max_json_array_items {
				return error('JSON array exceeds max ${max_json_array_items} items')
			}
			items << p.parse_value(next_depth)!
			p.skip_ws()
			if p.pos >= p.data.len {
				return error('unterminated JSON array')
			}
			if p.data[p.pos] == `,` {
				p.pos++
				continue
			}
			if p.data[p.pos] == `]` {
				p.pos++
				return JNode{ kind: .j_arr, arr_vals: items }
			}
			return error('expected , or ] in JSON array at byte ${p.pos}')
		}
	}
	if c == `"` {
		return JNode{ kind: .j_str, str_val: p.parse_string()! }
	}
	if c == `t` {
		if p.pos + 4 <= p.data.len && p.data[p.pos..p.pos + 4].bytestr() == 'true' {
			p.pos += 4
			return JNode{ kind: .j_bool, bool_val: true }
		}
		return error('invalid literal at byte ${p.pos}')
	}
	if c == `f` {
		if p.pos + 5 <= p.data.len && p.data[p.pos..p.pos + 5].bytestr() == 'false' {
			p.pos += 5
			return JNode{ kind: .j_bool, bool_val: false }
		}
		return error('invalid literal at byte ${p.pos}')
	}
	if c == `n` {
		if p.pos + 4 <= p.data.len && p.data[p.pos..p.pos + 4].bytestr() == 'null' {
			p.pos += 4
			return JNode{ kind: .j_null }
		}
		return error('invalid literal at byte ${p.pos}')
	}
	if c == `-` || (c >= `0` && c <= `9`) {
		return JNode{ kind: .j_num, num_raw: p.parse_number()! }
	}
	return error('unexpected byte 0x${c:02x} in JSON value at byte ${p.pos}')
}

// validate_receipt_json_strict runs bounded pre-parse validation BEFORE json2.decode.
fn validate_receipt_json_strict(raw string) !JNode {
	if raw.len == 0 {
		return error('empty JSON payload')
	}
	if raw.len > max_receipt_bytes {
		return error('JSON payload exceeds max ${max_receipt_bytes} bytes (got ${raw.len})')
	}
	data := raw.bytes()
	validate_strict_utf8(data)!
	mut p := StrictJsonParser{ data: data }
	root := p.parse_value(0)!
	p.skip_ws()
	if p.pos != data.len {
		return error('trailing non-whitespace content at byte ${p.pos}')
	}
	return root
}

fn is_volatile_receipt_key(k string) bool {
	return k in ['id', 'ts', 'timestamp', 'created_at', 'updated_at', 'generated_at',
		'generated_at_ms', 'run_id', 'nonce']
}

fn canonical_num_str(raw string) string {
	val := raw.f64()
	if val == 0.0 || raw == '-0' || raw == '-0.0' {
		return '0'
	}
	if !raw.contains('.') && !raw.contains('e') && !raw.contains('E') {
		return raw
	}
	// Strip trailing fractional zeros on non-exponent fixed forms (e.g. 1.50 -> 1.5, 2.0 -> 2).
	if !raw.contains('e') && !raw.contains('E') {
		trimmed := raw.trim_right('0').trim_right('.')
		if trimmed == '-0' || trimmed.len == 0 {
			return '0'
		}
		return trimmed
	}
	return raw.to_lower()
}

fn write_canonical_json_str(mut sb strings.Builder, s string) {
	sb.write_u8(`"`)
	for b in s.bytes() {
		match b {
			`"` { sb.write_string('\\"') }
			`\\` { sb.write_string('\\\\') }
			`\n` { sb.write_string('\\n') }
			`\r` { sb.write_string('\\r') }
			`\t` { sb.write_string('\\t') }
			else { sb.write_u8(b) }
		}
	}
	sb.write_u8(`"`)
}

fn write_canonical_json(mut sb strings.Builder, node JNode, drop_volatile bool) {
	match node.kind {
		.j_null { sb.write_string('null') }
		.j_bool { sb.write_string(if node.bool_val { 'true' } else { 'false' }) }
		.j_num { sb.write_string(canonical_num_str(node.num_raw)) }
		.j_str { write_canonical_json_str(mut sb, node.str_val) }
		.j_arr {
			sb.write_u8(`[`)
			for i, item in node.arr_vals {
				if i > 0 {
					sb.write_u8(`,`)
				}
				write_canonical_json(mut sb, item, drop_volatile)
			}
			sb.write_u8(`]`)
		}
		.j_obj {
			mut kept := []JField{cap: node.obj_vals.len}
			for f in node.obj_vals {
				if drop_volatile && is_volatile_receipt_key(f.key) {
					continue
				}
				kept << f
			}
			kept.sort(a.key < b.key)
			sb.write_u8(`{`)
			for i, f in kept {
				if i > 0 {
					sb.write_u8(`,`)
				}
				write_canonical_json_str(mut sb, f.key)
				sb.write_u8(`:`)
				write_canonical_json(mut sb, f.val, drop_volatile)
			}
			sb.write_u8(`}`)
		}
	}
}

fn canonical_json_encode(raw string, drop_volatile bool) !string {
	root := validate_receipt_json_strict(raw)!
	mut sb := strings.new_builder(raw.len)
	write_canonical_json(mut sb, root, drop_volatile)
	return sb.str()
}

fn canonical_json_sha256(raw string) !string {
	canon := canonical_json_encode(raw, false)!
	return sha256.hexhash(canon)
}

fn volatile_free_sidecar_sha256(raw string) !string {
	canon := canonical_json_encode(raw, true)!
	return sha256.hexhash(canon)
}

// --- Assert-free markdown/scorecard table consistency verifier (A1-#35) ---

struct ParsedCellNum {
	ok     bool
	val    f64
	is_int bool
	unit   string
}

fn parse_md_table_row(line string) []string {
	mut t := line.trim_space()
	if t.starts_with('|') {
		t = t[1..]
	}
	if t.ends_with('|') {
		t = t[..t.len - 1]
	}
	parts := t.split('|')
	mut out := []string{cap: parts.len}
	for p in parts {
		out << p.trim_space()
	}
	return out
}

fn is_md_separator_row(cells []string) bool {
	if cells.len == 0 {
		return false
	}
	for c in cells {
		s := c.trim_space()
		if s.len == 0 {
			return false
		}
		mut dashes := 0
		for i, b in s.bytes() {
			if b == `-` {
				dashes++
			} else if b == `:` && (i == 0 || i == s.len - 1) {
				continue
			} else {
				return false
			}
		}
		if dashes == 0 {
			return false
		}
	}
	return true
}

fn extract_header_unit(hdr string) string {
	if lp := hdr.index('(') {
		if rp := hdr.index_after(')', lp) {
			u := hdr[lp + 1..rp].trim_space().to_lower()
			if u in ['ns', 'us', 'ms', 's', 'b', 'kb', 'mb', 'gb', 'tb', 'kib', 'mib', 'gib',
				'%', 'tok/s', 'gb/s', 'x'] {
				return u
			}
		}
	}
	return ''
}

fn parse_cell_num_and_unit(raw_cell string) ParsedCellNum {
	mut s := raw_cell.trim_space().trim('*').trim('`').trim_space()
	if s.len == 0 || s in ['-', '—', 'N/A', 'n/a'] {
		return ParsedCellNum{ ok: false }
	}
	// Strip thousands separators cleanly.
	s = s.replace(',', '')
	mut i := 0
	if s[i] == `+` || s[i] == `-` {
		i++
	}
	start_digits := i
	mut has_digit := false
	mut has_dot := false
	for i < s.len {
		b := s[i]
		if b >= `0` && b <= `9` {
			has_digit = true
			i++
		} else if b == `.` && !has_dot {
			has_dot = true
			i++
		} else {
			break
		}
	}
	if !has_digit || i == start_digits {
		return ParsedCellNum{ ok: false }
	}
	num_str := s[..i]
	unit := s[i..].trim_space().to_lower()
	return ParsedCellNum{
		ok:     true
		val:    num_str.f64()
		is_int: !has_dot
		unit:   unit
	}
}

fn verify_single_md_table(table_idx int, headers []string, rows [][]string) []string {
	mut errs := []string{}
	ncols := headers.len
	if ncols == 0 {
		return ['table #${table_idx}: empty header row']
	}
	for r_i, row in rows {
		if row.len != ncols {
			errs << 'table #${table_idx} row ${r_i + 1}: column count ${row.len} != header count ${ncols}'
		}
	}
	if errs.len > 0 {
		return errs
	}
	// Track unit consistency and separate summary rows (Total/Sum/Avg/Mean/Average).
	mut data_rows := [][]string{}
	mut summary_rows := [][]string{}
	for row in rows {
		label := row[0].trim_space().trim('*').trim('`').trim_space().to_lower()
		if label in ['total', 'sum', 'avg', 'mean', 'average'] {
			summary_rows << row
		} else {
			data_rows << row
		}
	}
	mut col_units := []string{len: ncols, init: ''}
	for col := 0; col < ncols; col++ {
		hdr_unit := extract_header_unit(headers[col])
		mut seen_unit := hdr_unit
		for r_i, row in rows {
			cn := parse_cell_num_and_unit(row[col])
			if !cn.ok || cn.unit.len == 0 {
				continue
			}
			if seen_unit.len == 0 {
				seen_unit = cn.unit
			} else if cn.unit != seen_unit {
				errs << 'table #${table_idx} col "${headers[col]}" row ${r_i + 1}: unit mismatch "${cn.unit}" != "${seen_unit}"'
			}
		}
		col_units[col] = seen_unit
	}
	// Arithmetic check on Total/Sum and Avg/Mean/Average summary rows.
	for srow in summary_rows {
		label := srow[0].trim_space().trim('*').trim('`').trim_space().to_lower()
		is_avg := label in ['avg', 'mean', 'average']
		for col := 1; col < ncols; col++ {
			stated := parse_cell_num_and_unit(srow[col])
			if !stated.ok {
				continue
			}
			mut sum := 0.0
			mut cnt := 0
			mut all_int := stated.is_int
			for drow in data_rows {
				dn := parse_cell_num_and_unit(drow[col])
				if !dn.ok {
					continue
				}
				sum += dn.val
				cnt++
				if !dn.is_int {
					all_int = false
				}
			}
			if cnt < 2 {
				continue
			}
			if is_avg {
				expected := sum / f64(cnt)
				tol := math.max(0.011, 0.005 * math.max(1.0, math.abs(expected)))
				if math.abs(stated.val - expected) > tol {
					errs << 'table #${table_idx} col "${headers[col]}" ${label}: stated ${stated.val} != expected ${expected:.4f}'
				}
			} else {
				tol := if all_int {
					0.0
				} else {
					math.max(1e-6, 0.01 * math.max(1.0, math.abs(sum)))
				}
				if math.abs(stated.val - sum) > tol {
					errs << 'table #${table_idx} col "${headers[col]}" ${label}: stated ${stated.val} != expected ${sum:.4f}'
				}
			}
		}
	}
	// Delta/Diff column consistency check when Before/After or Prev/Curr exist.
	mut before_col := -1
	mut after_col := -1
	mut delta_col := -1
	for col, h in headers {
		hl := h.to_lower()
		if hl.contains('before') || hl.contains('prev') {
			before_col = col
		} else if hl.contains('after') || hl.contains('curr') {
			after_col = col
		} else if hl.contains('delta') || hl.contains('diff') {
			delta_col = col
		}
	}
	if before_col >= 0 && after_col >= 0 && delta_col >= 0 {
		for r_i, row in data_rows {
			b := parse_cell_num_and_unit(row[before_col])
			a := parse_cell_num_and_unit(row[after_col])
			d := parse_cell_num_and_unit(row[delta_col])
			if b.ok && a.ok && d.ok {
				expected := a.val - b.val
				tol := math.max(0.011, 0.005 * math.max(1.0, math.abs(expected)))
				if math.abs(d.val - expected) > tol {
					errs << 'table #${table_idx} row ${r_i + 1} delta mismatch: stated ${d.val} != after-before ${expected:.4f}'
				}
			}
		}
	}
	return errs
}

fn verify_markdown_tables(md string) ReceiptVerifyResult {
	lines := md.split_into_lines()
	mut errs := []string{}
	mut tables_found := 0
	mut i := 0
	for i + 1 < lines.len {
		cur := lines[i].trim_space()
		nxt := lines[i + 1].trim_space()
		if cur.contains('|') && nxt.contains('|') {
			headers := parse_md_table_row(cur)
			sep := parse_md_table_row(nxt)
			if headers.len >= 2 && sep.len == headers.len && is_md_separator_row(sep) {
				tables_found++
				mut rows := [][]string{}
				mut j := i + 2
				for j < lines.len {
					rl := lines[j].trim_space()
					if rl.len == 0 || !rl.contains('|') {
						break
					}
					rows << parse_md_table_row(rl)
					j++
				}
				errs << verify_single_md_table(tables_found, headers, rows)
				i = j
				continue
			} else if headers.len >= 2 && is_md_separator_row(sep) && sep.len != headers.len {
				tables_found++
				errs << 'table #${tables_found}: separator column count ${sep.len} != header count ${headers.len}'
				i += 2
				continue
			}
		}
		i++
	}
	if tables_found == 0 {
		errs << 'no markdown tables found'
	}
	return ReceiptVerifyResult{
		ok:     errs.len == 0
		errors: errs
	}
}
