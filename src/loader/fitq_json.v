module loader

import math

// Strict JSON reader for FITQ headers (FORMAT.md §3.2, §4.2.1).
// Keeps byte spans of every value so meta.signature and meta.weights_sha256 can be
// verified over the stored header bytes without re-encoding, and rejects duplicate
// object keys at any depth. Header text must be printable ASCII with no whitespace.

pub enum FitqJsonKind {
	nullv
	boolv
	intv
	realv
	strv
	arrv
	objv
}

pub struct FitqJsonNode {
pub:
	kind    FitqJsonKind
	b       bool
	int_raw string // integer text as stored (arbitrary size allowed)
	real    f64
	s       string
	arr     []int
	obj     map[string]int
	start   int // byte offset of the value's first byte in the header text
	end     int // byte offset one past the value's last byte
}

pub struct FitqJsonDoc {
pub:
	root  int
	nodes []FitqJsonNode
}

const fitq_ch_tab = u8(0x09)
const fitq_ch_nl = u8(0x0A)
const fitq_ch_cr = u8(0x0D)
const fitq_ch_space = u8(0x20)
const fitq_ch_dquote = u8(0x22)
const fitq_ch_plus = u8(0x2B)
const fitq_ch_comma = u8(0x2C)
const fitq_ch_minus = u8(0x2D)
const fitq_ch_dot = u8(0x2E)
const fitq_ch_slash = u8(0x2F)
const fitq_ch_0 = u8(0x30)
const fitq_ch_1 = u8(0x31)
const fitq_ch_9 = u8(0x39)
const fitq_ch_colon = u8(0x3A)
const fitq_ch_upper_a = u8(0x41)
const fitq_ch_upper_e = u8(0x45)
const fitq_ch_upper_f = u8(0x46)
const fitq_ch_lbracket = u8(0x5B)
const fitq_ch_backslash = u8(0x5C)
const fitq_ch_rbracket = u8(0x5D)
const fitq_ch_a = u8(0x61)
const fitq_ch_b = u8(0x62)
const fitq_ch_e = u8(0x65)
const fitq_ch_f = u8(0x66)
const fitq_ch_n = u8(0x6E)
const fitq_ch_r = u8(0x72)
const fitq_ch_t = u8(0x74)
const fitq_ch_u = u8(0x75)
const fitq_ch_lbrace = u8(0x7B)
const fitq_ch_rbrace = u8(0x7D)
const fitq_ch_tilde = u8(0x7E)

struct FitqJsonParser {
	text string
mut:
	pos   int
	nodes []FitqJsonNode
}

fn fitq_json_hex_val(c u8) !u32 {
	if c >= fitq_ch_0 && c <= fitq_ch_9 {
		return u32(c - fitq_ch_0)
	}
	if c >= fitq_ch_a && c <= fitq_ch_f {
		return u32(c - fitq_ch_a) + 10
	}
	if c >= fitq_ch_upper_a && c <= fitq_ch_upper_f {
		return u32(c - fitq_ch_upper_a) + 10
	}
	return error('FITQ header JSON: invalid hex digit in \\u escape')
}

fn fitq_json_append_cp(mut out []u8, cp u32) {
	if cp < 0x80 {
		out << u8(cp)
	} else if cp < 0x800 {
		out << u8(0xC0 | (cp >> 6))
		out << u8(0x80 | (cp & 0x3F))
	} else if cp < 0x10000 {
		out << u8(0xE0 | (cp >> 12))
		out << u8(0x80 | ((cp >> 6) & 0x3F))
		out << u8(0x80 | (cp & 0x3F))
	} else {
		out << u8(0xF0 | (cp >> 18))
		out << u8(0x80 | ((cp >> 12) & 0x3F))
		out << u8(0x80 | ((cp >> 6) & 0x3F))
		out << u8(0x80 | (cp & 0x3F))
	}
}

fn (mut p FitqJsonParser) parse_hex4() !u32 {
	if p.pos + 4 > p.text.len {
		return error('FITQ header JSON: truncated \\u escape')
	}
	mut v := u32(0)
	for i in 0 .. 4 {
		v = (v << 4) | fitq_json_hex_val(p.text[p.pos + i])!
	}
	p.pos += 4
	return v
}

fn (mut p FitqJsonParser) parse_string() !string {
	if p.text[p.pos] != fitq_ch_dquote {
		return error('FITQ header JSON: expected string')
	}
	p.pos++
	mut out := []u8{}
	for {
		if p.pos >= p.text.len {
			return error('FITQ header JSON: unterminated string')
		}
		c := p.text[p.pos]
		if c == fitq_ch_dquote {
			p.pos++
			return out.bytestr()
		}
		if c < fitq_ch_space {
			return error('FITQ header JSON: raw control character in string')
		}
		if c != fitq_ch_backslash {
			if c > fitq_ch_tilde {
				return error('FITQ header JSON: non-ASCII byte in header text')
			}
			out << c
			p.pos++
			continue
		}
		p.pos++
		if p.pos >= p.text.len {
			return error('FITQ header JSON: truncated escape')
		}
		e := p.text[p.pos]
		p.pos++
		match e {
			fitq_ch_dquote { out << fitq_ch_dquote }
			fitq_ch_backslash { out << fitq_ch_backslash }
			fitq_ch_slash { out << fitq_ch_slash }
			fitq_ch_b { out << u8(0x08) }
			fitq_ch_f { out << u8(0x0C) }
			fitq_ch_n { out << fitq_ch_nl }
			fitq_ch_r { out << fitq_ch_cr }
			fitq_ch_t { out << fitq_ch_tab }
			fitq_ch_u {
				cp := p.parse_hex4()!
				if cp >= 0xD800 && cp <= 0xDBFF {
					if p.pos + 2 > p.text.len || p.text[p.pos] != fitq_ch_backslash
						|| p.text[p.pos + 1] != fitq_ch_u {
						return error('FITQ header JSON: lone high surrogate')
					}
					p.pos += 2
					lo := p.parse_hex4()!
					if lo < 0xDC00 || lo > 0xDFFF {
						return error('FITQ header JSON: invalid low surrogate')
					}
					combined := u32(0x10000) + ((cp - 0xD800) << 10) + (lo - 0xDC00)
					fitq_json_append_cp(mut out, combined)
				} else if cp >= 0xDC00 && cp <= 0xDFFF {
					return error('FITQ header JSON: lone low surrogate')
				} else {
					fitq_json_append_cp(mut out, cp)
				}
			}
			else {
				return error('FITQ header JSON: invalid escape')
			}
		}
	}
	return out.bytestr()
}

fn (mut p FitqJsonParser) parse_number() !FitqJsonNode {
	start := p.pos
	mut is_real := false
	if p.text[p.pos] == fitq_ch_minus {
		p.pos++
		if p.pos >= p.text.len {
			return error('FITQ header JSON: truncated number')
		}
	}
	if p.text[p.pos] == fitq_ch_0 {
		p.pos++
		if p.pos < p.text.len && p.text[p.pos] >= fitq_ch_0 && p.text[p.pos] <= fitq_ch_9 {
			return error('FITQ header JSON: leading zero in number')
		}
	} else if p.text[p.pos] >= fitq_ch_1 && p.text[p.pos] <= fitq_ch_9 {
		for p.pos < p.text.len && p.text[p.pos] >= fitq_ch_0 && p.text[p.pos] <= fitq_ch_9 {
			p.pos++
		}
	} else {
		return error('FITQ header JSON: invalid number')
	}
	if p.pos < p.text.len && p.text[p.pos] == fitq_ch_dot {
		is_real = true
		p.pos++
		if p.pos >= p.text.len || p.text[p.pos] < fitq_ch_0 || p.text[p.pos] > fitq_ch_9 {
			return error('FITQ header JSON: missing fraction digits')
		}
		for p.pos < p.text.len && p.text[p.pos] >= fitq_ch_0 && p.text[p.pos] <= fitq_ch_9 {
			p.pos++
		}
	}
	if p.pos < p.text.len && (p.text[p.pos] == fitq_ch_e || p.text[p.pos] == fitq_ch_upper_e) {
		is_real = true
		p.pos++
		if p.pos < p.text.len && (p.text[p.pos] == fitq_ch_plus || p.text[p.pos] == fitq_ch_minus) {
			p.pos++
		}
		if p.pos >= p.text.len || p.text[p.pos] < fitq_ch_0 || p.text[p.pos] > fitq_ch_9 {
			return error('FITQ header JSON: missing exponent digits')
		}
		for p.pos < p.text.len && p.text[p.pos] >= fitq_ch_0 && p.text[p.pos] <= fitq_ch_9 {
			p.pos++
		}
	}
	raw := p.text[start..p.pos]
	end := p.pos
	if is_real {
		v := raw.f64()
		if math.is_nan(v) || math.is_inf(v, 0) {
			return error('FITQ header JSON: non-finite number')
		}
		return FitqJsonNode{
			kind:  .realv
			real:  v
			start: start
			end:   end
		}
	}
	return FitqJsonNode{
		kind:    .intv
		int_raw: raw
		start:   start
		end:     end
	}
}

fn (mut p FitqJsonParser) parse_value(depth int) !int {
	if depth > 256 {
		return error('FITQ header JSON: nesting depth exceeds 256')
	}
	if p.pos >= p.text.len {
		return error('FITQ header JSON: unexpected end of text')
	}
	c := p.text[p.pos]
	start := p.pos
	if c == fitq_ch_lbrace {
		p.pos++
		mut obj := map[string]int{}
		if p.pos < p.text.len && p.text[p.pos] == fitq_ch_rbrace {
			p.pos++
			idx := p.nodes.len
			p.nodes << FitqJsonNode{
				kind:  .objv
				obj:   obj
				start: start
				end:   p.pos
			}
			return idx
		}
		for {
			if p.pos >= p.text.len || p.text[p.pos] != fitq_ch_dquote {
				return error('FITQ header JSON: object key must be a string')
			}
			key := p.parse_string()!
			if key in obj {
				return error('FITQ header JSON: duplicate key ${key}')
			}
			if p.pos >= p.text.len || p.text[p.pos] != fitq_ch_colon {
				return error('FITQ header JSON: expected colon after key ${key}')
			}
			p.pos++
			child := p.parse_value(depth + 1)!
			obj[key] = child
			if p.pos >= p.text.len {
				return error('FITQ header JSON: unterminated object')
			}
			if p.text[p.pos] == fitq_ch_comma {
				p.pos++
				continue
			}
			if p.text[p.pos] == fitq_ch_rbrace {
				p.pos++
				break
			}
			return error('FITQ header JSON: expected comma or closing brace')
		}
		idx := p.nodes.len
		p.nodes << FitqJsonNode{
			kind:  .objv
			obj:   obj
			start: start
			end:   p.pos
		}
		return idx
	}
	if c == fitq_ch_lbracket {
		p.pos++
		mut arr := []int{}
		if p.pos < p.text.len && p.text[p.pos] == fitq_ch_rbracket {
			p.pos++
			idx := p.nodes.len
			p.nodes << FitqJsonNode{
				kind:  .arrv
				arr:   arr
				start: start
				end:   p.pos
			}
			return idx
		}
		for {
			child := p.parse_value(depth + 1)!
			arr << child
			if p.pos >= p.text.len {
				return error('FITQ header JSON: unterminated array')
			}
			if p.text[p.pos] == fitq_ch_comma {
				p.pos++
				continue
			}
			if p.text[p.pos] == fitq_ch_rbracket {
				p.pos++
				break
			}
			return error('FITQ header JSON: expected comma or closing bracket')
		}
		idx := p.nodes.len
		p.nodes << FitqJsonNode{
			kind:  .arrv
			arr:   arr
			start: start
			end:   p.pos
		}
		return idx
	}
	if c == fitq_ch_dquote {
		s := p.parse_string()!
		idx := p.nodes.len
		p.nodes << FitqJsonNode{
			kind:  .strv
			s:     s
			start: start
			end:   p.pos
		}
		return idx
	}
	if c == fitq_ch_t {
		if p.pos + 4 > p.text.len || p.text[p.pos..p.pos + 4] != 'true' {
			return error('FITQ header JSON: invalid literal')
		}
		p.pos += 4
		idx := p.nodes.len
		p.nodes << FitqJsonNode{
			kind:  .boolv
			b:     true
			start: start
			end:   p.pos
		}
		return idx
	}
	if c == fitq_ch_f {
		if p.pos + 5 > p.text.len || p.text[p.pos..p.pos + 5] != 'false' {
			return error('FITQ header JSON: invalid literal')
		}
		p.pos += 5
		idx := p.nodes.len
		p.nodes << FitqJsonNode{
			kind:  .boolv
			b:     false
			start: start
			end:   p.pos
		}
		return idx
	}
	if c == fitq_ch_n {
		if p.pos + 4 > p.text.len || p.text[p.pos..p.pos + 4] != 'null' {
			return error('FITQ header JSON: invalid literal')
		}
		p.pos += 4
		idx := p.nodes.len
		p.nodes << FitqJsonNode{
			kind:  .nullv
			start: start
			end:   p.pos
		}
		return idx
	}
	if c == fitq_ch_minus || (c >= fitq_ch_0 && c <= fitq_ch_9) {
		node := p.parse_number()!
		idx := p.nodes.len
		p.nodes << node
		return idx
	}
	return error('FITQ header JSON: unexpected character')
}

// Parse one JSON value from header text; the header must be pure ASCII canonical JSON with no
// whitespace between tokens. Refuses duplicate keys, non-JSON constants and trailing data.
pub fn fitq_json_parse(text string) !FitqJsonDoc {
	if text.len == 0 {
		return error('FITQ header JSON: empty text')
	}
	for i in 0 .. text.len {
		b := text[i]
		if b < fitq_ch_space || b > fitq_ch_tilde {
			return error('FITQ header JSON: byte 0x${b:02x} at offset ${i} is not printable ASCII (canonical headers escape all other characters)')
		}
	}
	mut p := FitqJsonParser{
		text: text
	}
	root := p.parse_value(0)!
	if p.pos != text.len {
		return error('FITQ header JSON: trailing bytes after JSON value')
	}
	return FitqJsonDoc{
		root:  root
		nodes: p.nodes
	}
}

pub fn (d &FitqJsonDoc) node(i int) FitqJsonNode {
	return d.nodes[i]
}

pub fn (d &FitqJsonDoc) obj_get(obj_idx int, key string) ?int {
	if obj_idx < 0 || obj_idx >= d.nodes.len {
		return none
	}
	n := d.nodes[obj_idx]
	if n.kind != .objv {
		return none
	}
	if key !in n.obj {
		return none
	}
	return n.obj[key]
}

// Parse a JSON integer (arbitrary-size safe) into i64, refusing overflow.
pub fn fitq_json_i64(n &FitqJsonNode) !i64 {
	if n.kind != .intv {
		return error('FITQ header JSON: integer expected')
	}
	raw := n.int_raw
	if raw == '-0' {
		return 0
	}
	v := raw.i64()
	if v.str() != raw {
		return error('FITQ header JSON: integer ${raw} out of i64 range')
	}
	return v
}

pub fn fitq_json_u64(n &FitqJsonNode) !u64 {
	if n.kind != .intv || n.int_raw.starts_with('-') {
		return error('FITQ header JSON: non-negative integer expected')
	}
	raw := n.int_raw
	v := raw.u64()
	if v.str() != raw {
		return error('FITQ header JSON: integer ${raw} out of u64 range')
	}
	return v
}
