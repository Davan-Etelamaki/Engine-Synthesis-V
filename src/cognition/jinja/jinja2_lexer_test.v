// Scope: White-box unit tests for Jinja2 value comparison, truthiness, template tokenization, and expression lexing.
// Targets: jval_cmp, jval_eq, JVal.is_truthy, tokenize_jinja_template, and lex_jinja_expr.
// Invariants: numeric/string ordering and equality hold across variants; adjacent trim tags clear strip state; string escapes, float boundaries, and trailing ops handle EOF safely.
module jinja

fn test_jval_cmp_int_float_ordering_and_equality() {
	i1 := j_int(1)
	i2 := j_int(2)
	f1 := j_float(1.0)
	f1_5 := j_float(1.5)
	f2 := j_float(2.0)
	// Equal numeric values must return 0 (kills < -> <= and > -> >=).
	assert jval_cmp(&i1, &f1) == 0
	assert jval_cmp(&f1, &i1) == 0
	assert jval_cmp(&f1, &f1) == 0
	assert jval_cmp(&i1, &i1) == 0
	// Strict ordering across int/int, int/float, and float/float pairs.
	assert jval_cmp(&i1, &i2) == -1
	assert jval_cmp(&i2, &i1) == 1
	assert jval_cmp(&i1, &f2) == -1
	assert jval_cmp(&f2, &i1) == 1
	assert jval_cmp(&f1_5, &f2) == -1
	assert jval_cmp(&f2, &f1_5) == 1
	// String comparison ordering and equality (kills sa < sb -> <=).
	sa := j_str('alpha')
	sb := j_str('beta')
	assert jval_cmp(&sa, &sa) == 0
	assert jval_cmp(&sa, &sb) == -1
	assert jval_cmp(&sb, &sa) == 1
}

fn test_jval_is_truthy_and_equality_variants() {
	none_v := j_none()
	undef_v := j_undef()
	b_false := j_bool(false)
	b_true := j_bool(true)
	i0 := j_int(0)
	i7a := j_int(7)
	i7b := j_int(7)
	i_8 := j_int(8)
	f0 := j_float(0.0)
	f7 := j_float(7.0)
	f7_5 := j_float(7.5)
	s_empty := j_str('')
	s_nonempty := j_str('x')

	assert !none_v.is_truthy()
	assert !undef_v.is_truthy()
	assert !b_false.is_truthy()
	assert b_true.is_truthy()
	assert !i0.is_truthy()
	assert i7a.is_truthy()
	assert !f0.is_truthy()
	assert f7_5.is_truthy()
	assert !s_empty.is_truthy()
	assert s_nonempty.is_truthy()

	assert jval_eq(&i7a, &i7b)
	assert !jval_eq(&i7a, &i_8)
	assert jval_eq(&i7a, &f7)
	assert jval_eq(&f7, &i7a)
	assert !jval_eq(&i7a, &f7_5)
	assert !jval_eq(&f7_5, &i7a)
	assert !jval_eq(&i7a, &s_nonempty)
}

fn test_lex_jinja_expr_strings_floats_and_trailing_operator() {
	// Escaped string literal and plain string literal.
	str_toks := lex_jinja_expr('\'a\\nb\\t\\\\\\\'\' + "ok"') or { panic(err) }
	assert str_toks.len == 4
	assert str_toks[0].kind == .str_lit
	assert str_toks[0].val == "a\nb\t\\'"
	assert str_toks[1].kind == .plus
	assert str_toks[2].kind == .str_lit
	assert str_toks[2].val == 'ok'
	assert str_toks[3].kind == .eof

	// Unterminated string ending with a trailing backslash must fail cleanly (not read past EOF).
	if _ := lex_jinja_expr("'abc\\") {
		assert false, 'expected unterminated trailing-backslash string to fail'
	}

	// Float literal ending in '9' and non-digit-dot edge case (kills +1 -> -1 and <= -> <).
	flt_toks := lex_jinja_expr('1.09 3.a') or { panic(err) }
	assert flt_toks.len == 5
	assert flt_toks[0].kind == .float_lit
	assert flt_toks[0].val == '1.09'
	assert flt_toks[1].kind == .int_lit
	assert flt_toks[1].val == '3'
	assert flt_toks[2].kind == .dot
	assert flt_toks[3].kind == .ident
	assert flt_toks[3].val == 'a'
	assert flt_toks[4].kind == .eof

	// Trailing dot at EOF hits i + 1 == src.len (panics OOB if `<` becomes `<=`).
	trail_dot := lex_jinja_expr('2.') or { panic(err) }
	assert trail_dot.len == 3
	assert trail_dot[0].kind == .int_lit
	assert trail_dot[0].val == '2'
	assert trail_dot[1].kind == .dot
	assert trail_dot[2].kind == .eof

	// Hits i + 1 == src.len on the 2-char operator lookahead (panics OOB if `<` becomes `<=`).
	single := lex_jinja_expr('+') or { panic(err) }
	assert single.len == 2
	assert single[0].kind == .plus
	assert single[0].val == '+'
	assert single[1].kind == .eof

	trailing := lex_jinja_expr('a +') or { panic(err) }
	assert trailing.len == 3
	assert trailing[0].kind == .ident
	assert trailing[0].val == 'a'
	assert trailing[1].kind == .plus
	assert trailing[1].val == '+'
	assert trailing[2].kind == .eof
}

fn test_tokenize_jinja_template_adjacent_strip_tags() {
	// Exercises next_i == pos while strip_next_leading_ws is true across adjacent tags.
	toks := tokenize_jinja_template('{%- if a -%}{{ b }}{%- endif -%}') or { panic(err) }
	assert toks.len == 3
	assert toks[0].kind == .stmt
	assert toks[0].body == 'if a'
	assert toks[1].kind == .expr
	assert toks[1].body == 'b'
	assert toks[2].kind == .stmt
	assert toks[2].body == 'endif'

	// Confirms strip_next_leading_ws is cleared at `{{ b }}` and does not trim later text.
	toks_after := tokenize_jinja_template('{%- if a -%}{{ b }}  c{%- endif -%}') or { panic(err) }
	assert toks_after.len == 4
	assert toks_after[0].kind == .stmt
	assert toks_after[0].body == 'if a'
	assert toks_after[1].kind == .expr
	assert toks_after[1].body == 'b'
	assert toks_after[2].kind == .text
	assert toks_after[2].body == '  c'
	assert toks_after[3].kind == .stmt
	assert toks_after[3].body == 'endif'
}
