// Scope: White-box unit tests for Jinja2 value comparison semantics.
// Targets: jval_cmp across int/float equality and strict ordering.
// Invariants: equal numeric values compare 0 across int and float variants; strict ordering matches numeric value.
module jinja

fn test_jval_cmp_int_float_ordering_and_equality() {
	i1 := JVal{
		kind: .j_int
		i:    1
	}
	f1 := JVal{
		kind: .j_float
		f:    1.0
	}
	f1_5 := JVal{
		kind: .j_float
		f:    1.5
	}
	f2 := JVal{
		kind: .j_float
		f:    2.0
	}
	// Equal numeric values must return 0 (kills < -> <= and > -> >=).
	assert jval_cmp(&i1, &f1) == 0
	assert jval_cmp(&f1, &i1) == 0
	assert jval_cmp(&f1, &f1) == 0
	// Strict ordering across int/float and float/float pairs.
	assert jval_cmp(&i1, &f2) == -1
	assert jval_cmp(&f2, &i1) == 1
	assert jval_cmp(&f1_5, &f2) == -1
	assert jval_cmp(&f2, &f1_5) == 1
}

fn test_jval_is_truthy_string_and_int_equality() {
	s_empty := JVal{
		kind: .j_str
		s:    ''
	}
	s_nonempty := JVal{
		kind: .j_str
		s:    'x'
	}
	// Kills `v.s.len > 0` -> `>= 0` on jinja2_lexer.v:120.
	assert !s_empty.is_truthy()
	assert s_nonempty.is_truthy()

	i1a := JVal{
		kind: .j_int
		i:    7
	}
	i1b := JVal{
		kind: .j_int
		i:    7
	}
	i2 := JVal{
		kind: .j_int
		i:    8
	}
	// Kills `a.i == b.i` -> `!=` on jinja2_lexer.v:245.
	assert jval_eq(&i1a, &i1b)
	assert !jval_eq(&i1a, &i2)
}
