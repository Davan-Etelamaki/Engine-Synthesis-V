module cognition

import strings

const regex_max_depth = 64
const regex_max_repeat = 128

struct RegexGbnfParser {
	src string
mut:
	pos   int
	depth int
}

fn gbnf_escape_char(b u8) string {
	return match b {
		`"` { '\\"' }
		`\\` { '\\\\' }
		`\n` { '\\n' }
		`\r` { '\\r' }
		`\t` { '\\t' }
		else {
			if b >= 0x20 && b <= 0x7e {
				b.ascii_str()
			} else {
				'\\x${b:02x}'
			}
		}
	}
}

fn gbnf_escape_class_char(b u8) string {
	return match b {
		`]` { '\\]' }
		`\\` { '\\\\' }
		`-` { '\\-' }
		`^` { '\\x5e' }
		`\n` { '\\n' }
		`\r` { '\\r' }
		`\t` { '\\t' }
		else {
			if b >= 0x20 && b <= 0x7e {
				b.ascii_str()
			} else {
				'\\x${b:02x}'
			}
		}
	}
}

fn gbnf_quote_byte(b u8) string {
	return '"${gbnf_escape_char(b)}"'
}

fn (mut p RegexGbnfParser) parse_hex_byte() !u8 {
	if p.pos + 2 > p.src.len {
		return error('regex: truncated \\x escape at byte ${p.pos}')
	}
	hi := hex_val(p.src[p.pos])
	lo := hex_val(p.src[p.pos + 1])
	if hi < 0 || lo < 0 {
		return error('regex: invalid \\x hex escape at byte ${p.pos}')
	}
	p.pos += 2
	return u8((hi << 4) | lo)
}

fn (mut p RegexGbnfParser) parse_escape_atom() !string {
	if p.pos >= p.src.len {
		return error('regex: trailing backslash at end of pattern')
	}
	ch := p.src[p.pos]
	p.pos++
	return match ch {
		`d` { '[0-9]' }
		`D` { '[^0-9]' }
		`w` { '[a-zA-Z0-9_]' }
		`W` { '[^a-zA-Z0-9_]' }
		`s` { '[ \\t\\n\\r\\x0c\\x0b]' }
		`S` { '[^ \\t\\n\\r\\x0c\\x0b]' }
		`n` { '"\\n"' }
		`t` { '"\\t"' }
		`r` { '"\\r"' }
		`f` { '"\\x0c"' }
		`v` { '"\\x0b"' }
		`x` { gbnf_quote_byte(p.parse_hex_byte()!) }
		else { gbnf_quote_byte(ch) }
	}
}

fn (mut p RegexGbnfParser) parse_char_class() !string {
	// Opening '[' already verified.
	p.pos++
	if p.pos >= p.src.len {
		return error('regex: unterminated character class')
	}
	mut sb := strings.new_builder(32)
	sb.write_u8(`[`)
	if p.src[p.pos] == `^` {
		sb.write_u8(`^`)
		p.pos++
	}
	mut first := true
	for p.pos < p.src.len {
		ch := p.src[p.pos]
		if !first && ch == `]` {
			p.pos++
			sb.write_u8(`]`)
			return sb.str()
		}
		first = false
		if ch == `\\` {
			p.pos++
			if p.pos >= p.src.len {
				return error('regex: unterminated escape inside character class')
			}
			esc := p.src[p.pos]
			p.pos++
			match esc {
				`d` { sb.write_string('0-9') }
				`w` { sb.write_string('a-zA-Z0-9_') }
				`s` { sb.write_string(' \\t\\n\\r\\x0c\\x0b') }
				`n` { sb.write_string('\\n') }
				`t` { sb.write_string('\\t') }
				`r` { sb.write_string('\\r') }
				`x` { sb.write_string(gbnf_escape_class_char(p.parse_hex_byte()!)) }
				else { sb.write_string(gbnf_escape_class_char(esc)) }
			}
			continue
		}
		p.pos++
		// Preserve valid range a-z when '-' is followed by a non-']' char.
		if ch == `-` && (p.pos >= p.src.len || p.src[p.pos] == `]` || sb.len <= 1) {
			sb.write_string('\\-')
		} else if ch == `-` {
			sb.write_u8(`-`)
		} else {
			sb.write_string(gbnf_escape_class_char(ch))
		}
	}
	return error('regex: unterminated character class')
}

fn (mut p RegexGbnfParser) parse_braced_quantifier(atom string) !string {
	// Opening '{' already verified.
	save_pos := p.pos
	p.pos++
	mut min_n := 0
	mut has_min := false
	for p.pos < p.src.len && p.src[p.pos] >= `0` && p.src[p.pos] <= `9` {
		has_min = true
		min_n = min_n * 10 + int(p.src[p.pos] - `0`)
		if min_n > regex_max_repeat {
			return error('regex: quantifier repeat count exceeds max ${regex_max_repeat}')
		}
		p.pos++
	}
	if !has_min || p.pos >= p.src.len {
		p.pos = save_pos
		return ''
	}
	mut has_comma := false
	mut has_max := false
	mut max_n := min_n
	if p.src[p.pos] == `,` {
		has_comma = true
		p.pos++
		max_n = 0
		for p.pos < p.src.len && p.src[p.pos] >= `0` && p.src[p.pos] <= `9` {
			has_max = true
			max_n = max_n * 10 + int(p.src[p.pos] - `0`)
			if max_n > regex_max_repeat {
				return error('regex: quantifier max repeat count exceeds max ${regex_max_repeat}')
			}
			p.pos++
		}
	}
	if p.pos >= p.src.len || p.src[p.pos] != `}` {
		p.pos = save_pos
		return ''
	}
	p.pos++
	// Strip optional lazy modifier '?' (e.g. {1,3}?).
	if p.pos < p.src.len && p.src[p.pos] == `?` {
		p.pos++
	}
	if has_comma && has_max && max_n < min_n {
		return error('regex: quantifier max ${max_n} < min ${min_n}')
	}
	mut parts := []string{}
	for _ in 0 .. min_n {
		parts << atom
	}
	if has_comma {
		if has_max {
			for _ in min_n .. max_n {
				parts << '${atom}?'
			}
		} else {
			parts << '${atom}*'
		}
	}
	if parts.len == 0 {
		return '""'
	}
	if parts.len == 1 {
		return parts[0]
	}
	return '(${parts.join(' ')})'
}

fn (mut p RegexGbnfParser) parse_atom() !string {
	if p.pos >= p.src.len {
		return error('regex: unexpected end of pattern')
	}
	ch := p.src[p.pos]
	mut atom := ''
	match ch {
		`(` {
			if p.depth >= regex_max_depth {
				return error('regex: group nesting exceeds max depth ${regex_max_depth}')
			}
			p.depth++
			p.pos++
			// Handle non-capturing group (?:...) and reject unsupported lookarounds.
			if p.pos + 1 < p.src.len && p.src[p.pos] == `?` {
				nxt := p.src[p.pos + 1]
				if nxt == `:` {
					p.pos += 2
				} else {
					return error('regex: unsupported group modifier (?${nxt.ascii_str()}...)')
				}
			}
			inner := p.parse_alternation(true)!
			p.depth--
			if p.pos >= p.src.len || p.src[p.pos] != `)` {
				return error('regex: unclosed group "("')
			}
			p.pos++
			atom = '(${inner})'
		}
		`[` {
			atom = p.parse_char_class()!
		}
		`.` {
			p.pos++
			atom = '[^\\n]'
		}
		`\\` {
			p.pos++
			atom = p.parse_escape_atom()!
		}
		`*`, `+`, `?` {
			return error('regex: nothing to repeat before "${ch.ascii_str()}" at byte ${p.pos}')
		}
		`)` {
			return error('regex: unmatched ")" at byte ${p.pos}')
		}
		else {
			p.pos++
			atom = gbnf_quote_byte(ch)
		}
	}

	// Optional postfix quantifier (*, +, ?, {m}, {m,}, {m,n})
	if p.pos < p.src.len {
		q := p.src[p.pos]
		if q == `*` || q == `+` || q == `?` {
			p.pos++
			// Strip optional lazy modifier (e.g. *?, +?, ??).
			if p.pos < p.src.len && p.src[p.pos] == `?` {
				p.pos++
			}
			return '${atom}${q.ascii_str()}'
		}
		if q == `{` {
			expanded := p.parse_braced_quantifier(atom)!
			if expanded.len > 0 {
				return expanded
			}
		}
	}
	return atom
}

fn (mut p RegexGbnfParser) parse_sequence(in_group bool) !string {
	mut parts := []string{}
	for p.pos < p.src.len {
		ch := p.src[p.pos]
		if ch == `|` || (in_group && ch == `)`) {
			break
		}
		parts << p.parse_atom()!
	}
	if parts.len == 0 {
		return '""'
	}
	return parts.join(' ')
}

fn (mut p RegexGbnfParser) parse_alternation(in_group bool) !string {
	mut alts := []string{}
	alts << p.parse_sequence(in_group)!
	for p.pos < p.src.len && p.src[p.pos] == `|` {
		p.pos++
		alts << p.parse_sequence(in_group)!
	}
	return alts.join(' | ')
}

// regex_to_gbnf compiles a regular expression into a GBNF grammar string
// accepted by `parse_gbnf`. Supports literals, escapes (\d/\D/\w/\W/\s/\S/\n/\t/\r/\xHH
// and escaped metacharacters), dot (.), character classes ([a-z0-9], [^...]),
// capturing and non-capturing groups ((...), (?:...)), alternations (|),
// and quantifiers (*, +, ?, {m}, {m,}, {m,n}).
pub fn regex_to_gbnf(pattern string) !string {
	mut src := pattern
	if src.len == 0 {
		return error('regex: pattern must not be empty')
	}
	// Strip outer full-match anchors (^ and unescaped $) since GBNF always matches the full output.
	if src.starts_with('^') {
		src = src[1..]
	}
	if src.ends_with('$') {
		mut backslashes := 0
		for i := src.len - 2; i >= 0 && src[i] == `\\`; i-- {
			backslashes++
		}
		if (backslashes & 1) == 0 {
			src = src[..src.len - 1]
		}
	}
	if src.len == 0 {
		return 'root ::= ""'
	}
	mut p := RegexGbnfParser{
		src: src
	}
	body := p.parse_alternation(false)!
	if p.pos < p.src.len {
		return error('regex: unexpected trailing character "${p.src[p.pos].ascii_str()}" at byte ${p.pos}')
	}
	return 'root ::= ${body}'
}
