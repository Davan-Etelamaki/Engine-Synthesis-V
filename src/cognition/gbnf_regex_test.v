// Unit proofs for regex_to_gbnf compilation and real GBNF grammar matching
// across literals, escapes, char classes, groups, alternations, and quantifiers.
// Verifies positive matches, rejections, and fail-closed syntax error handling.
module cognition

fn gbnf_matches_full(g &GbnfGrammar, input string) bool {
	mut st := g.new_state()
	for b in input.bytes() {
		nxt := g.advance_byte(st, b) or { return false }
		st = nxt
	}
	return g.is_complete(st)
}

fn test_regex_to_gbnf_digits_and_rejection() {
	gbnf_src := regex_to_gbnf('[0-9]+') or { panic('regex_to_gbnf failed: ${err}') }
	g := parse_gbnf(gbnf_src) or { panic('parse_gbnf failed for `${gbnf_src}`: ${err}') }
	assert gbnf_matches_full(&g, '12345')
	assert gbnf_matches_full(&g, '0')
	assert !gbnf_matches_full(&g, 'abc')
	assert !gbnf_matches_full(&g, '123a')
	assert !gbnf_matches_full(&g, '')
}

fn test_regex_to_gbnf_escapes_groups_alternation_and_quantifiers() {
	// Date pattern with \d, literal -, and {m} / {m,n} quantifiers
	date_src := regex_to_gbnf('^\\d{4}-\\d{2}-\\d{2}$') or { panic('${err}') }
	date_g := parse_gbnf(date_src) or { panic('parse_gbnf failed for `${date_src}`: ${err}') }
	assert gbnf_matches_full(&date_g, '2026-12-24')
	assert !gbnf_matches_full(&date_g, '26-12-24')
	assert !gbnf_matches_full(&date_g, '2026/12/24')

	// Non-capturing group, alternation, optional, char class negation
	alt_src := regex_to_gbnf('(?:yes|no)-[a-z]{1,3}[^0-9]?') or { panic('${err}') }
	alt_g := parse_gbnf(alt_src) or { panic('parse_gbnf failed for `${alt_src}`: ${err}') }
	assert gbnf_matches_full(&alt_g, 'yes-ab')
	assert gbnf_matches_full(&alt_g, 'no-x!')
	assert gbnf_matches_full(&alt_g, 'yes-abcd')
	assert !gbnf_matches_full(&alt_g, 'maybe-ab')
	assert !gbnf_matches_full(&alt_g, 'yes-abcde')
	assert !gbnf_matches_full(&alt_g, 'yes-a5')

	// Escaped metachars, \w, \s, dot
	esc_src := regex_to_gbnf('\\w+\\s+v\\d+\\.\\d+.*') or { panic('${err}') }
	esc_g := parse_gbnf(esc_src) or { panic('parse_gbnf failed for `${esc_src}`: ${err}') }
	assert gbnf_matches_full(&esc_g, 'app_1 v2.3 ok')
	assert !gbnf_matches_full(&esc_g, 'app_1 v2x3')
}

fn test_regex_to_gbnf_rejects_malformed_patterns() {
	for bad in ['', '[unclosed', '(abc', 'abc)', '*bad', '(?=lookahead)', 'a{5,2}'] {
		if _ := regex_to_gbnf(bad) {
			assert false, 'expected regex_to_gbnf to fail on `${bad}`'
		}
	}
}

fn test_gbnf_escape_printable_ascii_boundaries() {
	// Boundary checks for printable ASCII [0x20..0x7e] (kills >= -> > and <= -> <).
	assert gbnf_escape_char(u8(0x20)) == ' '
	assert gbnf_escape_char(u8(0x7e)) == '~'
	assert gbnf_escape_char(u8(0x1f)) == '\\x1f'
	assert gbnf_escape_char(u8(0x7f)) == '\\x7f'
	assert gbnf_escape_class_char(u8(0x20)) == ' '
	assert gbnf_escape_class_char(u8(0x7e)) == '~'
	assert gbnf_escape_class_char(u8(0x1f)) == '\\x1f'
	assert gbnf_escape_class_char(u8(0x7f)) == '\\x7f'
}
