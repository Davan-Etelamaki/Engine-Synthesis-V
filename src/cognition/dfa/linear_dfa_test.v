// Scope: White-box unit and adversarial tests for cognition linear byte DFA, OnePass capture matcher, and JsonGrammarFsm RFC 3629 UTF-8.
// Targets: compile_simple_byte_dfa, LinearByteDfa.matches_full, TableByteDfa, LinearDfaMemo, compile_onepass_dfa, JsonGrammarFsm.
// Invariants: zero exponential backtracking, table path engages at dfa_table_atom_threshold, dead-state memoization, exact OnePass captures, strict UTF-8 bounds and pda_state_signature uniqueness.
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

fn test_json_fsm_strict_utf8_rfc3629() {
	valid_docs := [
		'{"s":"caf\xC3\xA9"}', // 2-byte U+00E9
		'{"\xC2\x80":"\xDF\xBF"}', // 2-byte min/max (U+0080, U+07FF)
		'{"s":"\xE0\xA0\x80\xED\x9F\xBF\xE2\x82\xAC"}', // 3-byte boundaries + Euro sign
		'{"s":"\xF0\x90\x80\x80\xF4\x8F\xBF\xBF\xF0\x9F\x98\x80"}', // 4-byte boundaries + emoji
	]
	for doc in valid_docs {
		mut fsm := new_json_grammar_fsm()
		assert fsm.feed_str(doc), 'expected valid UTF-8 JSON doc to pass: ${doc.bytes()}'
		assert fsm.complete()
	}

	// Valid 2-, 3-, and 4-byte UTF-8 sequences split across separate feeds.
	mut split_fsm := new_json_grammar_fsm()
	split_chunks := ['{"s":"', '\xC3', '\xA9', '\xE2', '\x82', '\xAC', '\xF0', '\x9F', '\x98',
		'\x80', '"}']
	for i, ch in split_chunks {
		assert split_fsm.feed_str(ch), 'split chunk ${i} rejected: ${ch.bytes()}'
		if i < split_chunks.len - 1 {
			assert !split_fsm.complete()
		}
	}
	assert split_fsm.complete()

	// Invalid UTF-8 sequences in string values and keys must reject cleanly.
	invalid_payloads := [
		[u8(0x80)], // stray continuation
		[u8(0x9F)], // stray continuation
		[u8(0xBF)], // stray continuation
		[u8(0xC0), 0xAF], // overlong 2-byte
		[u8(0xC1), 0xBF], // overlong 2-byte
		[u8(0xE0), 0x80, 0xAF], // overlong 3-byte
		[u8(0xE0), 0x9F, 0xBF], // overlong 3-byte upper edge
		[u8(0xED), 0xA0, 0x80], // UTF-16 high surrogate U+D800
		[u8(0xED), 0xBF, 0xBF], // UTF-16 low surrogate U+DFFF
		[u8(0xF0), 0x80, 0x80, 0xAF], // overlong 4-byte
		[u8(0xF0), 0x8F, 0xBF, 0xBF], // overlong 4-byte upper edge
		[u8(0xF4), 0x90, 0x80, 0x80], // > U+10FFFF
		[u8(0xF5), 0x80, 0x80, 0x80], // invalid lead 0xF5
		[u8(0xF6), 0x80, 0x80, 0x80], // invalid lead 0xF6
		[u8(0xF7), 0x80, 0x80, 0x80], // invalid lead 0xF7
		[u8(0xF8), 0x80, 0x80, 0x80], // invalid lead 0xF8
		[u8(0xF9), 0x80, 0x80, 0x80], // invalid lead 0xF9
		[u8(0xFA), 0x80, 0x80, 0x80], // invalid lead 0xFA
		[u8(0xFB), 0x80, 0x80, 0x80], // invalid lead 0xFB
		[u8(0xFC), 0x80, 0x80, 0x80], // invalid lead 0xFC
		[u8(0xFD), 0x80, 0x80, 0x80], // invalid lead 0xFD
		[u8(0xFE), 0x80, 0x80, 0x80], // invalid lead 0xFE
		[u8(0xFF)], // invalid lead 0xFF
		[u8(0xC2), `"`], // truncated 2-byte before quote
		[u8(0xE2), 0x82, `"`], // truncated 3-byte before quote
		[u8(0xE2), 0x82, `\\`, `u`, `0`, `0`, `4`, `1`], // escape on 3rd byte
		[u8(0xE2), 0x82, `\\`], // backslash on 3rd byte
		[u8(0xF0), 0x9F, 0x98, `"`], // truncated 4-byte before quote
		[u8(0xF0), 0x9F, 0x98, `\\`, `u`, `0`, `0`, `4`, `1`], // escape on 4th byte
		[u8(0xF0), 0x9F, 0x98, `\\`], // backslash on 4th byte
	]
	for bad in invalid_payloads {
		mut fsm_val := new_json_grammar_fsm()
		assert fsm_val.feed_str('{"s":"')
		sig_before := fsm_val.pda_state_signature()
		assert !fsm_val.feed_str(bad.bytestr() + '"}'), 'expected invalid UTF-8 value rejection: ${bad}'
		assert fsm_val.pda_state_signature() == sig_before

		mut fsm_key := new_json_grammar_fsm()
		assert fsm_key.feed_str('{"')
		assert !fsm_key.feed_str(bad.bytestr() + '":1}'), 'expected invalid UTF-8 key rejection: ${bad}'
	}

	// Exhaustive second-byte continuation bounds for restricted lead bytes.
	restricted := [
		[u8(0xE0), 0xA0, 0xBF],
		[u8(0xED), 0x80, 0x9F],
		[u8(0xE1), 0x80, 0xBF],
		[u8(0xF0), 0x90, 0xBF],
		[u8(0xF4), 0x80, 0x8F],
		[u8(0xF1), 0x80, 0xBF],
		[u8(0xC2), 0x80, 0xBF],
	]
	for spec in restricted {
		lead, min_b, max_b := spec[0], spec[1], spec[2]
		mut base := new_json_grammar_fsm()
		assert base.feed_str('{"s":"')
		assert base.feed_byte(lead)
		assert base.utf8_rem > 0 && base.utf8_min_b == min_b && base.utf8_max_b == max_b
		assert !base.complete()
		for b := 0; b < 256; b++ {
			mut probe := base
			want := b >= int(min_b) && b <= int(max_b)
			assert probe.feed_byte(u8(b)) == want, 'lead=0x${lead:02x} second=0x${b:02x}: expected ${want}'
		}
	}

	// Exhaustive 3rd/4th continuation-byte checks (0x80..0xBF only) after restricted 2nd bytes.
	tail_prefixes := [
		[u8(0xE0), 0xA0], // 3rd (final) byte of 3-byte sequence
		[u8(0xF0), 0x90], // 3rd byte of 4-byte sequence
		[u8(0xF0), 0x90, 0x80], // 4th (final) byte of 4-byte sequence
	]
	for tp in tail_prefixes {
		mut tail_base := new_json_grammar_fsm()
		assert tail_base.feed_str('{"s":"' + tp.bytestr())
		assert tail_base.utf8_rem > 0 && tail_base.utf8_min_b == 0x80
			&& tail_base.utf8_max_b == 0xBF
		assert !tail_base.complete()
		for b := 0; b < 256; b++ {
			mut probe := tail_base
			want := b >= 0x80 && b <= 0xBF
			assert probe.feed_byte(u8(b)) == want, 'prefix=${tp} byte=0x${b:02x}: expected ${want}'
		}
	}

	// pda_state_signature must distinguish utf8_rem, utf8_min_b, and utf8_max_b
	// (including f_c2, f_e1, f_f1 which share 0x80..0xBF and differ only in utf8_rem).
	mut f_base := new_json_grammar_fsm()
	assert f_base.feed_str('{"s":"')
	mut f_c2 := f_base
	mut f_e0 := f_base
	mut f_e1 := f_base
	mut f_ed := f_base
	mut f_f0 := f_base
	mut f_f1 := f_base
	mut f_f4 := f_base
	assert f_c2.feed_byte(0xC2)
	assert f_e0.feed_byte(0xE0)
	assert f_e1.feed_byte(0xE1)
	assert f_ed.feed_byte(0xED)
	assert f_f0.feed_byte(0xF0)
	assert f_f1.feed_byte(0xF1)
	assert f_f4.feed_byte(0xF4)
	sigs := [f_base.pda_state_signature(), f_c2.pda_state_signature(), f_e0.pda_state_signature(),
		f_e1.pda_state_signature(), f_ed.pda_state_signature(), f_f0.pda_state_signature(),
		f_f1.pda_state_signature(), f_f4.pda_state_signature()]
	for i := 0; i < sigs.len; i++ {
		for j := i + 1; j < sigs.len; j++ {
			assert sigs[i] != sigs[j], 'pda_state_signature collision between ${i} and ${j}'
		}
	}
	// Completing a multibyte sequence resets utf8_rem/min/max back to canonical state.
	assert f_e0.feed_str('\xA0\x80')
	assert f_e0.utf8_rem == 0 && f_e0.utf8_min_b == 0x80 && f_e0.utf8_max_b == 0xBF
	assert f_e0.pda_state_signature() == f_base.pda_state_signature()
}

fn test_json_fsm_surrogate_pair_and_bmp_escapes() {
	// Kills json_fsm.v:330/331 [rel_eq] == -> != for both BMP escapes and low-surrogate hex validation.
	for valid in [
		r'{"s":"\u0041"}',
		r'{"s":"\u00e9"}',
		r'{"s":"\uD7FF"}',
		r'{"s":"\uE000"}',
		r'{"s":"\uD83D\uDE00"}',
		r'{"s":"\ud800\udc00"}',
		r'{"s":"\uDBFF\uDFFF"}',
	] {
		mut fsm := new_json_grammar_fsm()
		assert fsm.feed_str(valid), 'expected valid escape doc to pass: `${valid}`'
		assert fsm.complete(), 'expected valid escape doc to complete: `${valid}`'
	}

	// Fail-fast step-level check: first low-surrogate hex digit must be 'd'/'D',
	// second hex digit must be 'c'..'f'/'C'..'F', and 3rd/4th accept any hex digit.
	mut fs := new_json_grammar_fsm()
	assert fs.feed_str(r'{"s":"\uD83D\u')
	assert fs.await_low_surrogate == 3 && fs.unicode_hex_rem == 4
	assert !fs.complete()
	mut bad_d1 := fs
	assert !bad_d1.feed_byte(`0`)
	mut bad_d1_e := fs
	assert !bad_d1_e.feed_byte(`E`)
	assert fs.feed_byte(`D`)
	assert fs.unicode_hex_rem == 3
	mut bad_d2 := fs
	assert !bad_d2.feed_byte(`B`)
	assert fs.feed_byte(`E`)
	assert fs.unicode_hex_rem == 2
	assert fs.feed_byte(`0`)
	assert fs.feed_byte(`0`)
	assert fs.await_low_surrogate == 0 && fs.unicode_hex_rem == 0
	assert fs.feed_str('"}')
	assert fs.complete()

	for bad_doc in [
		r'{"s":"\uD800"}',
		r'{"s":"\uDC00"}',
		r'{"s":"\uDFFF"}',
		r'{"s":"\uD83D\u0041"}',
		r'{"s":"\uD83D\uDBFF"}',
		r'{"s":"\uD83D\uE000"}',
		r'{"s":"\uD83Dx"}',
	] {
		mut fb := new_json_grammar_fsm()
		assert !fb.feed_str(bad_doc), 'expected invalid surrogate doc rejection: `${bad_doc}`'
	}
}
