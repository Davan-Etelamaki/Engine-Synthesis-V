// Unit proofs for regex_to_gbnf compilation and real GBNF grammar matching
// across literals, escapes, char classes, groups, alternations, and quantifiers.
// Verifies positive matches, rejections, and fail-closed syntax error handling.
module grammar

import cognition.dfa
import json2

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

fn test_byte_class_to_gbnf_atom_not_newline() {
	mut cls := dfa.ByteClassAtom{}
	for b in 0 .. dfa.dfa_byte_alpha {
		cls.allowed[b] = b != int(`\n`)
	}
	assert byte_class_to_gbnf_atom(&cls) == '[^\\n]'
}

fn test_regex_matches_full_fast_linear_and_fallback() {
	// Linear fast-path patterns handled by LinearByteDfa.
	assert regex_matches_full_fast('[0-9]+', '42') or { panic(err) }
	assert !(regex_matches_full_fast('[0-9]+', '42a') or { panic(err) })
	assert regex_matches_full_fast('^[a-z]+_\\d+$', 'item_99') or { panic(err) }
	assert !(regex_matches_full_fast('^[a-z]+_\\d+$', 'ITEM_99') or { panic(err) })
	assert regex_matches_full_fast('colou?r', 'color') or { panic(err) }
	assert regex_matches_full_fast('colou?r', 'colour') or { panic(err) }
	assert !(regex_matches_full_fast('colou?r', 'colouur') or { panic(err) })
	assert regex_matches_full_fast('^hello$', 'hello') or { panic(err) }
	assert !(regex_matches_full_fast('^hello$', 'hell') or { panic(err) })
	// Larger >= 8 atom table_dfa path and OnePass capturing group fast path.
	assert regex_matches_full_fast('^id_[a-z]+_v\\d+_ok$', 'id_run_v10_ok') or { panic(err) }
	assert !(regex_matches_full_fast('^id_[a-z]+_v\\d+_ok$', 'id_run_v10_bad') or { panic(err) })
	assert regex_matches_full_fast('^([a-z]+)_(\\d+)$', 'task_7') or { panic(err) }
	assert !(regex_matches_full_fast('^([a-z]+)_(\\d+)$', 'task_x') or { panic(err) })

	// Non-linear patterns fall back cleanly to GBNF parser.
	assert regex_matches_full_fast('^\\d{4}-\\d{2}-\\d{2}$', '2026-12-27') or { panic(err) }
	assert !(regex_matches_full_fast('^\\d{4}-\\d{2}-\\d{2}$', '26-12-27') or { panic(err) })
	assert regex_matches_full_fast('(?:yes|no)-[a-z]{1,3}[^0-9]?', 'yes-ab') or { panic(err) }
	assert !(regex_matches_full_fast('(?:yes|no)-[a-z]{1,3}[^0-9]?', 'maybe-ab') or { panic(err) })
}

fn test_json_schema_optional_properties_linear_and_default_additional() {
	// 32 optional properties must compile in O(N) grammar size (no 2^N blowup).
	mut prop_defs := []string{cap: 32}
	for i := 0; i < 32; i++ {
		prop_defs << '"p${i:02d}":{"type":"integer"}'
	}
	schema := '{"type":"object","properties":{${prop_defs.join(',')}}}'
	src := compile_json_schema_to_gbnf_src(schema) or { panic('32 optional props failed: ${err}') }
	assert src.len < 8192, 'expected linear O(N) grammar size for 32 optional props, got ${src.len}'
	// Omitted additionalProperties defaults to true per JSON Schema.
	assert src.contains('addl_kv_'), 'expected default additionalProperties rule when omitted'

	// Verify grammar parses and accepts empty object, subset, and extra key.
	g := parse_gbnf(src) or { panic(err) }
	assert gbnf_matches_full(&g, '{}')
	assert gbnf_matches_full(&g, '{"p00":1,"p31":2}')
	assert gbnf_matches_full(&g, '{"extra":"ok"}')

	// Explicit additionalProperties:false still rejects extra keys.
	closed_schema := '{"type":"object","properties":{"p0":{"type":"integer"}},"additionalProperties":false}'
	closed_src := compile_json_schema_to_gbnf_src(closed_schema) or { panic(err) }
	closed_g := parse_gbnf(closed_src) or { panic(err) }
	assert !gbnf_matches_full(&closed_g, '{"p0":1,"extra":2}')

	// Exceeding json_schema_max_object_properties fails closed.
	mut too_many := []string{cap: json_schema_max_object_properties + 1}
	for i := 0; i <= json_schema_max_object_properties; i++ {
		too_many << '"k${i}":{"type":"boolean"}'
	}
	mut cap_err := false
	_ := compile_json_schema_to_gbnf_src('{"type":"object","properties":{${too_many.join(',')}}}') or {
		cap_err = true
		''
	}
	assert cap_err, 'expected >${json_schema_max_object_properties} properties to fail closed'
}

fn pda_accepts_complete(schema string, payload string) bool {
	mut pda := new_json_schema_pda(schema, false) or { panic('schema compile failed: ${err}') }
	if !pda.feed_text(payload) {
		return false
	}
	return pda.validate_complete_json()
}

fn test_json_schema_pda_recursive_validation_and_additional_properties() {
	// Omitted additionalProperties allows extra keys while still enforcing declared property types.
	s_omit := '{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}'
	assert pda_accepts_complete(s_omit, '{"ok":true,"extra":"allowed"}')
	assert !pda_accepts_complete(s_omit, '{"ok":"yes"}')
	assert !pda_accepts_complete(s_omit, '{"extra":"missing_ok"}')

	// Explicit additionalProperties: true allows extra keys while still enforcing declared property types.
	s_true := '{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":true}'
	assert pda_accepts_complete(s_true, '{"ok":true,"extra":1}')
	assert !pda_accepts_complete(s_true, '{"ok":"yes"}')

	// Explicit additionalProperties: false rejects extra keys.
	s_false := '{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}'
	assert pda_accepts_complete(s_false, '{"ok":true}')
	assert !pda_accepts_complete(s_false, '{"ok":true,"extra":1}')

	// Nested object property wrong type is rejected.
	s_nested := '{"type":"object","properties":{"meta":{"type":"object","properties":{"count":{"type":"integer"}},"required":["count"]}},"required":["meta"]}'
	assert pda_accepts_complete(s_nested, '{"meta":{"count":3}}')
	assert !pda_accepts_complete(s_nested, '{"meta":{"count":"bad"}}')

	// integer rejects non-integral float and boolean; const/enum/minLength/maxLength/minItems/maxItems.
	s_int := '{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}'
	assert pda_accepts_complete(s_int, '{"n":4}')
	assert !pda_accepts_complete(s_int, '{"n":1.5}')
	assert !pda_accepts_complete(s_int, '{"n":true}')

	s_consts := '{"type":"object","properties":{"a":{"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":2},"c":{"const":"v1"},"e":{"enum":[1,2]},"s":{"type":"string","minLength":2,"maxLength":3}},"required":["a","c","e","s"]}'
	assert pda_accepts_complete(s_consts, '{"a":[7],"c":"v1","e":2,"s":"éé"}')
	assert !pda_accepts_complete(s_consts, '{"a":[7],"c":"v2","e":2,"s":"ab"}')
	assert !pda_accepts_complete(s_consts, '{"a":[7],"c":"v1","e":3,"s":"ab"}')
	assert !pda_accepts_complete(s_consts, '{"a":[7],"c":"v1","e":2,"s":"a"}')
	assert !pda_accepts_complete(s_consts, '{"a":[7],"c":"v1","e":2,"s":"abcd"}')
	assert !pda_accepts_complete(s_consts, '{"a":[],"c":"v1","e":2,"s":"ab"}')
	assert !pda_accepts_complete(s_consts, '{"a":[1,2,3],"c":"v1","e":2,"s":"ab"}')
	assert !pda_accepts_complete(s_consts, '{"a":["x"],"c":"v1","e":2,"s":"ab"}')

	// allOf / anyOf / oneOf / $ref.
	s_comb := '{"\$defs":{"pos":{"type":"integer","minimum":1}},"type":"object","properties":{"x":{"allOf":[{"\$ref":"#/\$defs/pos"},{"maximum":5}]},"y":{"anyOf":[{"type":"string"},{"type":"boolean"}]},"z":{"oneOf":[{"type":"integer"},{"type":"number"}]}},"required":["x","y","z"]}'
	assert pda_accepts_complete(s_comb, '{"x":3,"y":"hi","z":2.5}')
	assert !pda_accepts_complete(s_comb, '{"x":3,"y":"hi","z":2}')
	assert !pda_accepts_complete(s_comb, '{"x":6,"y":"hi","z":2.5}')
	assert !pda_accepts_complete(s_comb, '{"x":3,"y":123,"z":2.5}')
}

fn test_b4_all_ten_sub_issues_and_b15_overflow() {
	// 1. merge_all_of cycle detection + sibling properties/required preservation.
	s_cyc := '{"\$defs":{"A":{"allOf":[{"\$ref":"#/\$defs/B"}]},"B":{"allOf":[{"\$ref":"#/\$defs/A"}]}},"allOf":[{"\$ref":"#/\$defs/A"}]}'
	if _ := compile_json_schema_to_gbnf_src(s_cyc) {
		assert false, 'cyclic allOf ref must fail closed'
	}
	s_sib := '{"\$defs":{"Base":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}},"allOf":[{"\$ref":"#/\$defs/Base","properties":{"b":{"type":"string"}},"required":["b"]}],"properties":{"c":{"type":"boolean"}},"required":["c"]}'
	assert pda_accepts_complete(s_sib, '{"a":1,"b":"ok","c":true}')
	assert !pda_accepts_complete(s_sib, '{"a":1,"c":true}')
	assert !pda_accepts_complete(s_sib, '{"a":1,"b":"ok"}')

	// 2. json_any_to_f64 rejects strings + union branches do not overwrite bounds_map.
	if _ := json_any_to_f64('123') {
		assert false, 'json_any_to_f64 must not parse strings'
	}
	s_union := '{"type":"object","properties":{"v":{"oneOf":[{"type":"integer","minimum":10},{"type":"integer","maximum":5}]}},"required":["v"]}'
	_, u_bounds := compile_json_schema_to_gbnf_src_with_bounds(s_union) or { panic(err) }
	assert 'v' !in u_bounds, 'union branch must not overwrite shared bounds_map[v]'
	assert pda_accepts_complete(s_union, '{"v":3}')
	assert pda_accepts_complete(s_union, '{"v":12}')
	assert !pda_accepts_complete(s_union, '{"v":7}')

	// 3. Malformed numeric bounds fail closed at compile time.
	for bad_num in ['{"type":"number","minimum":"bad"}', '{"type":"number","multipleOf":0}',
		'{"type":"number","multipleOf":-2}'] {
		if _ := compile_json_schema_to_gbnf_src(bad_num) {
			assert false, 'malformed bound must fail closed: ${bad_num}'
		}
	}

	// 4. compile_node depth > 32 fails closed (no silent json_val fallback).
	mut deep := '{"type":"integer"}'
	for _ in 0 .. 35 {
		deep = '{"type":"object","properties":{"x":${deep}}}'
	}
	if _ := compile_json_schema_to_gbnf_src(deep) {
		assert false, 'depth > 32 schema must fail closed'
	}

	// 5. minItems > maxItems fails closed, minItems > 64 fails closed, maxItems > 16 enforced.
	if _ := compile_json_schema_to_gbnf_src('{"type":"array","items":{"type":"integer"},"minItems":5,"maxItems":2}') {
		assert false, 'minItems > maxItems must fail closed'
	}
	if _ := compile_json_schema_to_gbnf_src('{"type":"array","items":{"type":"integer"},"minItems":65}') {
		assert false, 'minItems > 64 must fail closed'
	}
	s_arr20 := '{"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":20}'
	mut items20 := []string{cap: 20}
	mut items21 := []string{cap: 21}
	for i in 0 .. 20 {
		items20 << '${i}'
		items21 << '${i}'
	}
	items21 << '20'
	assert pda_accepts_complete(s_arr20, '[${items20.join(',')}]')
	assert !pda_accepts_complete(s_arr20, '[${items21.join(',')}]')

	// 6. Unified #/... $ref works in compile + validate; external refs fail closed.
	s_ptr := '{"custom":{"code":{"type":"string","pattern":"^[A-Z]{2}$"}},"type":"object","properties":{"k":{"\$ref":"#/custom/code"}},"required":["k"]}'
	assert pda_accepts_complete(s_ptr, '{"k":"OK"}')
	assert !pda_accepts_complete(s_ptr, '{"k":"ok"}')
	if _ := compile_json_schema_to_gbnf_src('{"\$ref":"https://example.com/s.json"}') {
		assert false, 'external ref must fail closed'
	}

	// 7. Tight multipleOf precision: 1e10 + 5.0 must NOT pass multipleOf=100.0.
	b_mult := NumBounds{
		has_mult:    true
		multiple_of: 100.0
	}
	assert validate_num_bounds(1e10, b_mult)
	assert !validate_num_bounds(1e10 + 5.0, b_mult)
	assert validate_num_bounds(0.3, NumBounds{ has_mult: true, multiple_of: 0.1 })
	assert !validate_num_bounds(0.35, NumBounds{ has_mult: true, multiple_of: 0.1 })

	// 8. Exact i64/u64 equality beyond 2^53 without lossy f64 cast.
	assert !json_any_values_equal(i64(9007199254740993), i64(9007199254740992))
	assert json_any_values_equal(i64(9007199254740993), i64(9007199254740993))
	assert !json_any_values_equal(u64(18446744073709551615), u64(18446744073709551614))
	assert json_any_values_equal(i64(42), u64(42))
	assert !json_any_values_equal(i64(-1), u64(18446744073709551615))

	// 9. required keys outside properties included in GBNF; CTL bytes escaped.
	s_req_only := '{"type":"object","required":["must_have"]}'
	g_req_only := compile_json_schema_to_gbnf_src(s_req_only) or { panic(err) }
	assert g_req_only.contains('must_have'), 'required key outside properties missing in GBNF'
	assert pda_accepts_complete(s_req_only, '{"must_have":1}')
	assert !pda_accepts_complete(s_req_only, '{}')
	esc := gbnf_escape_literal('a\x01b\x7fc')
	assert esc == '"a\\x01b\\x7fc"', 'expected escaped CTL bytes, got ${esc}'

	// 10. Recursive pattern enforcement across nested object, array items, and additionalProperties.
	s_pat := '{"type":"object","properties":{"tags":{"type":"array","items":{"type":"string","pattern":"^[a-z]+$"}},"nested":{"type":"object","properties":{"id":{"type":"string","pattern":"^id_[0-9]+$"}},"required":["id"]}},"additionalProperties":{"type":"string","pattern":"^x_"},"required":["nested","tags"]}'
	assert pda_accepts_complete(s_pat, '{"nested":{"id":"id_42"},"tags":["ok"],"extra":"x_val"}')
	assert !pda_accepts_complete(s_pat, '{"nested":{"id":"bad"},"tags":["ok"]}')
	assert !pda_accepts_complete(s_pat, '{"nested":{"id":"id_42"},"tags":["BAD"]}')
	assert !pda_accepts_complete(s_pat, '{"nested":{"id":"id_42"},"tags":["ok"],"extra":"no"}')

	// B15. Checked i64 multiplication in TableByteDfa.intern_state rejects i32-overflowing max_states.
	ldfa := dfa.compile_simple_byte_dfa('a') or { panic(err) }
	base_td := ldfa.new_table_dfa()
	mut td := dfa.TableByteDfa{
		nfa_atoms:      base_td.nfa_atoms
		can_reach:      base_td.can_reach
		word_len:       base_td.word_len
		max_states:     0x01000000
		max_dead_words: base_td.max_dead_words
		accept:         []bool{}
		state_sets:     [][]u64{}
		state_map:      map[string]int{}
		trans:          []int{}
	}
	mut words := []u64{len: td.word_len}
	words[0] = u64(1)
	if _ := td.intern_state(words) {
		assert false, 'overflowing max_states must fail closed'
	}
	assert td.truncated
}

fn test_regex_matches_pattern_anchor_modes_and_reverse_fast_reject() {
	// 1. Full anchored (^...$).
	assert regex_matches_pattern('^[0-9]+$', '12345') or { panic(err) }
	assert !(regex_matches_pattern('^[0-9]+$', 'abc123def') or { panic(err) })
	assert !(regex_matches_pattern('^$', 'x') or { panic(err) })
	assert regex_matches_pattern('^$', '') or { panic(err) }

	// 2. Unanchored (JSON Schema substring semantics).
	assert regex_matches_pattern('[0-9]+', 'abc123def') or { panic(err) }
	assert !(regex_matches_pattern('[0-9]+', 'abcdef') or { panic(err) })
	assert regex_matches_pattern('[A-Z]{2}-[0-9]{3}', 'xxAB-123yy') or { panic(err) }
	assert !(regex_matches_pattern('[A-Z]{2}-[0-9]{3}', 'xxab-123yy') or { panic(err) })

	// 3. Start-anchored only (^pat).
	assert regex_matches_pattern('^id_[0-9]+', 'id_42_tail') or { panic(err) }
	assert !(regex_matches_pattern('^id_[0-9]+', 'xxid_42') or { panic(err) })
	assert regex_matches_pattern('^([a-z]{2})', 'ab99') or { panic(err) }
	assert !(regex_matches_pattern('^([a-z]{2})', '99ab') or { panic(err) })

	// 4. End-anchored only (pat$).
	assert regex_matches_pattern('[0-9]+_end$', 'lead_77_end') or { panic(err) }
	assert !(regex_matches_pattern('[0-9]+_end$', 'lead_77_endx') or { panic(err) })
	assert regex_matches_pattern('[A-Z]{2}$', 'abcXY') or { panic(err) }
	assert !(regex_matches_pattern('[A-Z]{2}$', 'abcXYz') or { panic(err) })

	// 5. Escaped anchors and negated char classes stay literal (not anchors).
	assert regex_matches_pattern('\\^abc', 'x^abcy') or { panic(err) }
	assert !(regex_matches_pattern('\\^abc', 'abc') or { panic(err) })
	assert regex_matches_pattern('abc\\$', 'xabc$y') or { panic(err) }
	assert !(regex_matches_pattern('abc\\$', 'abc') or { panic(err) })
	assert regex_matches_pattern('[^0-9]+$', '123abc') or { panic(err) }
	assert !(regex_matches_pattern('[^0-9]+$', 'abc123') or { panic(err) })
	assert regex_matches_pattern('[a$]$', 'zz$') or { panic(err) }
	assert regex_matches_pattern('[a$]', 'z$z') or { panic(err) }

	// 6. Top-level alternation preserves per-branch anchors.
	assert regex_matches_pattern('^foo|bar$', 'fooxxx') or { panic(err) }
	assert regex_matches_pattern('^foo|bar$', 'xxxbar') or { panic(err) }
	assert !(regex_matches_pattern('^foo|bar$', 'xfooxbarx') or { panic(err) })

	// 7. Trailing-literal fast-reject via matches_reverse in regex_matches_full_fast.
	assert regex_matches_full_fast('a*b', 'aaaaaab') or { panic(err) }
	assert !(regex_matches_full_fast('a*b', 'a'.repeat(128) + 'X') or { panic(err) })
	assert regex_matches_full_fast('[a-z]+_ok', 'alpha_ok') or { panic(err) }
	assert !(regex_matches_full_fast('[a-z]+_ok', 'alpha_no') or { panic(err) })
	assert regex_matches_full_fast('^[0-9]+X$', '9X') or { panic(err) }
	assert !(regex_matches_full_fast('^[0-9]+X$', '9Y') or { panic(err) })

	// Sabotage check: empty pattern fails closed.
	if _ := regex_matches_pattern('', 'abc') {
		assert false, 'empty pattern must fail closed'
	}
	assert (json_any_to_int(json2.Any(42)) or { panic('int') }) == 42
	assert (json_any_to_int(json2.Any(i64(7))) or { panic('i64') }) == 7
	assert (json_any_to_int(json2.Any(f64(9.0))) or { panic('f64') }) == 9
	assert json_any_to_int(json2.Any('7')) == none
}
