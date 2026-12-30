// Scope: White-box unit and adversarial tests for cognition linear byte DFA and OnePass capture matcher.
// Targets: compile_simple_byte_dfa, LinearByteDfa.matches_full, TableByteDfa, LinearDfaMemo, compile_onepass_dfa.
// Invariants: zero exponential backtracking, table path engages at dfa_table_atom_threshold, dead-state memoization, exact OnePass captures and ambiguity rejection.
module dfa

fn test_linear_byte_dfa_matches_and_no_backtrack_explosion() {
	lit := compile_simple_byte_dfa('hello') or { panic(err) }
	assert lit.is_one
	assert lit.matches_full('hello')
	assert !lit.matches_full('hell')

	re := compile_simple_byte_dfa('[a-z]+_\\d+') or { panic(err) }
	assert !re.is_one
	assert re.matches_full('item_42')
	assert re.matches_full('a_0')
	assert !re.matches_full('item_')
	assert !re.matches_full('ITEM_42')

	opt := compile_simple_byte_dfa('colou?r') or { panic(err) }
	assert opt.matches_full('color')
	assert opt.matches_full('colour')
	assert !opt.matches_full('colouur')

	neg := compile_simple_byte_dfa('[^0-9]+') or { panic(err) }
	assert neg.matches_full('abc_')
	assert !neg.matches_full('ab3c')
	assert !neg.matches_full('')

	for unsupported in ['(ab)+', 'a{2,3}', 'yes|no', '\\D+'] {
		if _ := compile_simple_byte_dfa(unsupported) {
			assert false, 'expected compile_simple_byte_dfa to reject `${unsupported}`'
		}
	}

	pat := compile_simple_byte_dfa('a*a*a*a*b') or { panic(err) }
	assert pat.matches_full('aaaaaaaaab')
	// Adversarial non-matching input finishes immediately in linear time.
	assert !pat.matches_full('a'.repeat(128))
}

fn test_linear_dfa_table_reverse_dead_memo_and_onepass_captures() {
	// 1. table_dfa path auto-engages for patterns with >= dfa_table_atom_threshold atoms.
	big := compile_simple_byte_dfa('id_[a-z]+_v\\d+_ok') or { panic(err) }
	assert big.use_table
	assert big.atoms.len >= dfa_table_atom_threshold
	m1, used1 := big.matches_full_table('id_alpha_v12_ok')
	assert m1 && used1
	m2, used2 := big.matches_full_table('id_alpha_v12_no')
	assert !m2 && used2
	assert big.matches_full('id_beta_v0_ok')
	assert !big.matches_full('id__v0_ok')

	// Empty-atom pattern matches only empty input without engaging table DFA (kills `atoms.len == 0` -> `!=` on linear_dfa.v:588).
	empty_dfa := LinearByteDfa{}
	em1, eu1 := empty_dfa.matches_full_table('')
	assert em1 && !eu1
	em2, eu2 := empty_dfa.matches_full_table('a')
	assert !em2 && !eu2

	// Empty character class marks can_reach[0] == false and rejects immediately.
	impossible := compile_simple_byte_dfa('a[]b') or { panic(err) }
	assert impossible.has_empty_cls
	assert !impossible.can_reach[0]
	assert !impossible.matches_full('ab')
	mut tbl := big.new_table_dfa()
	tm1, tok1 := tbl.matches_full('id_z_v9_ok')
	assert tm1 && tok1
	tm2, tok2 := tbl.matches_full('ZZZ_dead_prefix')
	assert !tm2 && tok2
	assert tbl.is_dead_state(dfa_dead_state)

	// 2. Reverse DFA equivalence and unanchored span recovery with lazy Dead memo.
	assert big.matches_reverse('id_gamma_v77_ok')
	assert !big.matches_reverse('id_gamma_v77_xx')
	lit := compile_simple_byte_dfa('hello') or { panic(err) }
	assert lit.reverse().literal == 'olleh'
	assert lit.matches_reverse('hello')
	assert !lit.matches_reverse('world')

	mut memo := LinearDfaMemo{}
	span_s, span_e := big.find_match_span('xx id_foo_v3_ok yy', 0, mut memo) or {
		panic('expected match span')
	}
	assert span_s == 3 && span_e == 15
	assert 'xx id_foo_v3_ok yy'[span_s..span_e] == 'id_foo_v3_ok'
	if _, _ := big.find_match_span('no match anywhere here', 0, mut memo) {
		assert false, 'expected no match span'
	}
	assert memo.is_dead(0)
	// Direct LinearDfaMemo.reset/mark_dead/is_dead bounds checks.
	memo.reset(16)
	assert !memo.is_dead(3)
	memo.mark_dead(3)
	assert memo.is_dead(3)
	assert !memo.is_dead(4)
	assert !memo.is_dead(-1)
	assert !memo.is_dead(200)

	// 3. OnePass capture mode: exact single-pass capture extraction and ambiguity rejection.
	op := compile_onepass_dfa('([a-z]+)_(\\d+)') or { panic(err) }
	caps := op.captures_full('item_42') or { panic('expected one-pass capture match') }
	assert caps.len == 3
	assert caps[0].matched && caps[0].start == 0 && caps[0].end == 7
	assert caps[1].matched && 'item_42'[caps[1].start..caps[1].end] == 'item'
	assert caps[2].matched && 'item_42'[caps[2].start..caps[2].end] == '42'
	assert !op.matches_full('item_')
	assert !op.matches_full('ITEM_42')

	op_opt := compile_onepass_dfa('([a-z]*)_(\\d+)') or { panic(err) }
	caps_opt := op_opt.captures_full('_99') or { panic('expected nullable group match') }
	assert caps_opt[1].matched && caps_opt[1].start == 0 && caps_opt[1].end == 0
	assert caps_opt[2].matched && '_99'[caps_opt[2].start..caps_opt[2].end] == '99'

	op_empty := compile_onepass_dfa('()') or { panic(err) }
	caps_empty := op_empty.captures_full('') or { panic('expected empty group match') }
	assert caps_empty.len == 2 && caps_empty[1].matched && caps_empty[1].start == 0
		&& caps_empty[1].end == 0

	for ambig in ['(\\d+)(\\d+)', '(\\d+)(\\w+)', '([a-z]?)([a-z]+)', '((a))', '(ab)+'] {
		if _ := compile_onepass_dfa(ambig) {
			assert false, 'expected compile_onepass_dfa to reject `${ambig}`'
		}
	}
}

fn test_json_fsm_and_dfa_helper_primitives() {
	assert is_json_ws(` `) && is_json_ws(`\n`) && !is_json_ws(`a`)
	assert is_json_hex_digit(`0`) && is_json_hex_digit(`f`) && is_json_hex_digit(`A`)
		&& !is_json_hex_digit(`g`)
	assert is_valid_json_escape(`n`) && is_valid_json_escape(`u`) && !is_valid_json_escape(`z`)
	assert JsonGrammarFsm{ lit_kind: 1 }.lit_target() == 'true'
	assert JsonGrammarFsm{ lit_kind: 2 }.lit_target() == 'false'
	assert JsonGrammarFsm{ lit_kind: 3 }.lit_target() == 'null'
	assert JsonGrammarFsm{}.lit_target() == ''
	mut cls := ByteClassAtom{}
	cls.allowed[`x`] = true
	assert cls.matches(`x`) && !cls.matches(`y`)
	mut cur := [true, false, false]
	dfa_epsilon_close([DfaAtom{ quant: .opt }, DfaAtom{ quant: .star }], mut cur)
	assert cur[0] && cur[1] && cur[2]
}

fn test_linear_dfa_memo_and_table_oob_boundaries() {
	mut m := LinearDfaMemo{}
	m.reset(0)
	assert m.dead_bits.len == 1
	m.mark_dead(m.dead_bits.len * 64)
	assert !m.is_dead(m.dead_bits.len * 64)
	m.mark_dead(0)
	assert m.is_dead(0)
	assert !m.is_dead(-1)

	t := TableByteDfa{
		num_states: 2
		dead_memo:  [u64(1) << 2]
	}
	assert !t.is_dead_state(-1)
	assert !t.is_dead_state(-3)
	assert !t.is_dead_state(t.num_states)
	assert t.is_dead_state(dfa_dead_state)
}
