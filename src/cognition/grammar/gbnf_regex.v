module grammar

import cognition.dfa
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

fn strip_regex_outer_anchors(pattern string) string {
	mut src := pattern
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
	return src
}

fn byte_class_to_gbnf_atom(cls &dfa.ByteClassAtom) string {
	mut count := 0
	mut single := u8(0)
	for b in 0 .. dfa.dfa_byte_alpha {
		if cls.allowed[b] {
			count++
			single = u8(b)
		}
	}
	if count == 0 {
		return '""'
	}
	if count == dfa.dfa_byte_alpha {
		return '[\\x00-\\xff]'
	}
	if count == dfa.dfa_byte_alpha - 1 && !cls.allowed[int(`\n`)] {
		return '[^\\n]'
	}
	if count == 1 {
		return gbnf_quote_byte(single)
	}
	mut ranges := []string{}
	mut b := 0
	for b < dfa.dfa_byte_alpha {
		if !cls.allowed[b] {
			b++
			continue
		}
		start := b
		for b + 1 < dfa.dfa_byte_alpha && cls.allowed[b + 1] {
			b++
		}
		if start == b {
			ranges << gbnf_escape_class_char(u8(start))
		} else {
			ranges << '${gbnf_escape_class_char(u8(start))}-${gbnf_escape_class_char(u8(b))}'
		}
		b++
	}
	return '[${ranges.join('')}]'
}

fn linear_dfa_to_gbnf(ldfa &dfa.LinearByteDfa) string {
	if ldfa.is_one {
		mut parts := []string{cap: ldfa.literal.len}
		for ch in ldfa.literal.bytes() {
			parts << gbnf_quote_byte(ch)
		}
		return 'root ::= ${parts.join(' ')}'
	}
	mut parts := []string{cap: ldfa.atoms.len}
	for atom in ldfa.atoms {
		base := byte_class_to_gbnf_atom(&atom.cls)
		match atom.quant {
			.one { parts << base }
			.opt { parts << '${base}?' }
			.star { parts << '${base}*' }
			.plus { parts << '${base}+' }
		}
	}
	return 'root ::= ${parts.join(' ')}'
}

fn pattern_has_unescaped_trailing_dollar(s string) bool {
	if s.len == 0 || s[s.len - 1] != `$` {
		return false
	}
	mut escaped := false
	mut in_class := false
	for i := 0; i < s.len; i++ {
		c := s[i]
		if escaped {
			escaped = false
			continue
		}
		if c == `\\` {
			escaped = true
			continue
		}
		if in_class {
			if c == `]` {
				in_class = false
			}
			continue
		}
		if c == `[` {
			in_class = true
			continue
		}
		if i == s.len - 1 && c == `$` {
			return true
		}
	}
	return false
}

fn split_outer_regex_anchors(pattern string) (bool, bool, string) {
	mut src := pattern
	start_anchored := src.starts_with('^')
	if start_anchored {
		src = src[1..]
	}
	end_anchored := pattern_has_unescaped_trailing_dollar(src)
	if end_anchored {
		src = src[..src.len - 1]
	}
	return start_anchored, end_anchored, src
}

fn split_top_level_regex_alts(pattern string) []string {
	mut alts := []string{}
	mut start := 0
	mut escaped := false
	mut in_class := false
	mut depth := 0
	for i := 0; i < pattern.len; i++ {
		c := pattern[i]
		if escaped {
			escaped = false
			continue
		}
		if c == `\\` {
			escaped = true
			continue
		}
		if in_class {
			if c == `]` {
				in_class = false
			}
			continue
		}
		if c == `[` {
			in_class = true
		} else if c == `(` {
			depth++
		} else if c == `)` && depth > 0 {
			depth--
		} else if c == `|` && depth == 0 {
			alts << pattern[start..i]
			start = i + 1
		}
	}
	alts << pattern[start..]
	return alts
}

fn dfa_matches_prefix(ldfa &dfa.LinearByteDfa, input string) bool {
	if ldfa.can_reach.len > 0 && !ldfa.can_reach[0] {
		return false
	}
	n := ldfa.atoms.len
	if n == 0 {
		return true
	}
	mut cur := []bool{len: n + 1}
	mut nxt := []bool{len: n + 1}
	cur[0] = true
	dfa.dfa_epsilon_close(ldfa.atoms, mut cur)
	if cur[n] {
		return true
	}
	for pos := 0; pos < input.len; pos++ {
		b := input[pos]
		for k in 0 .. n + 1 {
			nxt[k] = false
		}
		mut any_live := false
		for i := 0; i < n; i++ {
			if !cur[i] || !ldfa.atoms[i].cls.matches(b) {
				continue
			}
			match ldfa.atoms[i].quant {
				.one, .opt {
					nxt[i + 1] = true
					any_live = true
				}
				.star, .plus {
					nxt[i] = true
					nxt[i + 1] = true
					any_live = true
				}
			}
		}
		if !any_live {
			return false
		}
		dfa.dfa_epsilon_close(ldfa.atoms, mut nxt)
		if nxt[n] {
			return true
		}
		for k in 0 .. n + 1 {
			cur[k] = nxt[k]
		}
	}
	return false
}

fn gbnf_compile_body(body string) !GbnfGrammar {
	gbnf_src := regex_to_gbnf('^${body}$')!
	return parse_gbnf(gbnf_src)!
}

fn gbnf_matches_prefix(body string, input string) !bool {
	g := gbnf_compile_body(body)!
	mut st := g.new_state()
	if g.is_complete(st) {
		return true
	}
	for b in input.bytes() {
		st = g.advance_byte(st, b) or { return false }
		if g.is_complete(st) {
			return true
		}
	}
	return false
}

fn gbnf_matches_suffix(body string, input string) !bool {
	g := gbnf_compile_body(body)!
	for start := 0; start <= input.len; start++ {
		mut st := g.new_state()
		mut ok := true
		for i := start; i < input.len; i++ {
			st = g.advance_byte(st, input[i]) or {
				ok = false
				break
			}
		}
		if ok && g.is_complete(st) {
			return true
		}
	}
	return false
}

fn gbnf_matches_substring(body string, input string) !bool {
	g := gbnf_compile_body(body)!
	for start := 0; start <= input.len; start++ {
		mut st := g.new_state()
		if g.is_complete(st) {
			return true
		}
		for i := start; i < input.len; i++ {
			st = g.advance_byte(st, input[i]) or { break }
			if g.is_complete(st) {
				return true
			}
		}
	}
	return false
}

// regex_matches_pattern implements JSON Schema "pattern" matching semantics:
// full-anchored (^...$), start-anchored (^pat), end-anchored (pat$), and
// unanchored substring matching, with top-level alternation splitting.
pub fn regex_matches_pattern(pattern string, input string) !bool {
	if pattern.len == 0 {
		return error('regex: pattern must not be empty')
	}
	alts := split_top_level_regex_alts(pattern)
	if alts.len > 1 {
		for alt in alts {
			if alt.len == 0 {
				return true
			}
			if regex_matches_pattern(alt, input)! {
				return true
			}
		}
		return false
	}
	start_anc, end_anc, body := split_outer_regex_anchors(pattern)
	if body.len == 0 {
		return if start_anc && end_anc { input.len == 0 } else { true }
	}
	if start_anc && end_anc {
		return regex_matches_full_fast(pattern, input)
	}
	if ldfa := dfa.compile_simple_byte_dfa(body) {
		if !start_anc && !end_anc {
			mut memo := dfa.LinearDfaMemo{}
			if _, _ := ldfa.find_match_span(input, 0, mut memo) {
				return true
			}
			return false
		}
		if start_anc {
			return dfa_matches_prefix(&ldfa, input)
		}
		rev := ldfa.reverse()
		mut rev_bytes := []u8{len: input.len}
		for i in 0 .. input.len {
			rev_bytes[i] = input[input.len - 1 - i]
		}
		return dfa_matches_prefix(&rev, rev_bytes.bytestr())
	}
	if !start_anc && !end_anc {
		return gbnf_matches_substring(body, input)
	}
	if start_anc {
		return gbnf_matches_prefix(body, input)
	}
	return gbnf_matches_suffix(body, input)
}

// regex_matches_full_fast evaluates full-string regex membership using the
// O(n * atoms) LinearByteDfa fast path for linear grammars (with reverse-DFA
// trailing-literal fast-reject), falling back to GBNF parsing for groups,
// alternations, or braced quantifiers.
pub fn regex_matches_full_fast(pattern string, input string) !bool {
	if pattern.len == 0 {
		return error('regex: pattern must not be empty')
	}
	src := strip_regex_outer_anchors(pattern)
	if src.len == 0 {
		return input.len == 0
	}
	if ldfa := dfa.compile_simple_byte_dfa(src) {
		if ldfa.atoms.len >= 2 && (ldfa.atoms[0].quant == .star || ldfa.atoms[0].quant == .plus)
			&& ldfa.atoms[ldfa.atoms.len - 1].quant == .one {
			return ldfa.matches_reverse(input)
		}
		return ldfa.matches_full(input)
	}
	if op := dfa.compile_onepass_dfa(src) {
		return op.matches_full(input)
	}
	gbnf_src := regex_to_gbnf(pattern)!
	g := parse_gbnf(gbnf_src)!
	mut st := g.new_state()
	for b in input.bytes() {
		nxt := g.advance_byte(st, b) or { return false }
		st = nxt
	}
	return g.is_complete(st)
}

// regex_to_gbnf compiles a regular expression into a GBNF grammar string
// accepted by `parse_gbnf`. Supports literals, escapes (\d/\D/\w/\W/\s/\S/\n/\t/\r/\xHH
// and escaped metacharacters), dot (.), character classes ([a-z0-9], [^...]),
// capturing and non-capturing groups ((...), (?:...)), alternations (|),
// and quantifiers (*, +, ?, {m}, {m,}, {m,n}).
pub fn regex_to_gbnf(pattern string) !string {
	if pattern.len == 0 {
		return error('regex: pattern must not be empty')
	}
	src := strip_regex_outer_anchors(pattern)
	if src.len == 0 {
		return 'root ::= ""'
	}
	if ldfa := dfa.compile_simple_byte_dfa(src) {
		return linear_dfa_to_gbnf(&ldfa)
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
