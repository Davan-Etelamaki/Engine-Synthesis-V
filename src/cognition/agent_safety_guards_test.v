// Scope: Unit and adversarial tests for L3.2c cognition linear byte DFA and safety guards.
// Targets: compile_simple_byte_dfa, LinearByteDfa.matches_full, ToolLoopDetector, CodeFenceTracker, format_error_context_budget, validate_tool_exposure_name, has_unterminated_string, lex_shell_command, redact_outgoing_pii, normalize_post_tool_use_result.
// Invariants: zero exponential backtracking, sorted-key loop detection soft=3/hard=5, code-fence suppression, 256/512 UTF-8 safe error truncation, reserved/banned tool rejection, quote-aware shell lexing, outgoing PII masking, is_error never masked.
module cognition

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

fn test_regex_matches_pattern_anchor_modes_and_reverse_fast_reject() {
	// 1. Full anchored (^...$).
	assert (regex_matches_pattern('^[0-9]+$', '12345') or { panic(err) })
	assert !(regex_matches_pattern('^[0-9]+$', 'abc123def') or { panic(err) })
	assert !(regex_matches_pattern('^$', 'x') or { panic(err) })
	assert (regex_matches_pattern('^$', '') or { panic(err) })

	// 2. Unanchored (JSON Schema substring semantics).
	assert (regex_matches_pattern('[0-9]+', 'abc123def') or { panic(err) })
	assert !(regex_matches_pattern('[0-9]+', 'abcdef') or { panic(err) })
	assert (regex_matches_pattern('[A-Z]{2}-[0-9]{3}', 'xxAB-123yy') or { panic(err) })
	assert !(regex_matches_pattern('[A-Z]{2}-[0-9]{3}', 'xxab-123yy') or { panic(err) })

	// 3. Start-anchored only (^pat).
	assert (regex_matches_pattern('^id_[0-9]+', 'id_42_tail') or { panic(err) })
	assert !(regex_matches_pattern('^id_[0-9]+', 'xxid_42') or { panic(err) })
	assert (regex_matches_pattern('^([a-z]{2})', 'ab99') or { panic(err) })
	assert !(regex_matches_pattern('^([a-z]{2})', '99ab') or { panic(err) })

	// 4. End-anchored only (pat$).
	assert (regex_matches_pattern('[0-9]+_end$', 'lead_77_end') or { panic(err) })
	assert !(regex_matches_pattern('[0-9]+_end$', 'lead_77_endx') or { panic(err) })
	assert (regex_matches_pattern('[A-Z]{2}$', 'abcXY') or { panic(err) })
	assert !(regex_matches_pattern('[A-Z]{2}$', 'abcXYz') or { panic(err) })

	// 5. Escaped anchors and negated char classes stay literal (not anchors).
	assert (regex_matches_pattern('\\^abc', 'x^abcy') or { panic(err) })
	assert !(regex_matches_pattern('\\^abc', 'abc') or { panic(err) })
	assert (regex_matches_pattern('abc\\$', 'xabc$y') or { panic(err) })
	assert !(regex_matches_pattern('abc\\$', 'abc') or { panic(err) })
	assert (regex_matches_pattern('[^0-9]+$', '123abc') or { panic(err) })
	assert !(regex_matches_pattern('[^0-9]+$', 'abc123') or { panic(err) })
	assert (regex_matches_pattern('[a$]$', 'zz$') or { panic(err) })
	assert (regex_matches_pattern('[a$]', 'z$z') or { panic(err) })

	// 6. Top-level alternation preserves per-branch anchors.
	assert (regex_matches_pattern('^foo|bar$', 'fooxxx') or { panic(err) })
	assert (regex_matches_pattern('^foo|bar$', 'xxxbar') or { panic(err) })
	assert !(regex_matches_pattern('^foo|bar$', 'xfooxbarx') or { panic(err) })

	// 7. Trailing-literal fast-reject via matches_reverse in regex_matches_full_fast.
	assert (regex_matches_full_fast('a*b', 'aaaaaab') or { panic(err) })
	assert !(regex_matches_full_fast('a*b', 'a'.repeat(128) + 'X') or { panic(err) })
	assert (regex_matches_full_fast('[a-z]+_ok', 'alpha_ok') or { panic(err) })
	assert !(regex_matches_full_fast('[a-z]+_ok', 'alpha_no') or { panic(err) })
	assert (regex_matches_full_fast('^[0-9]+X$', '9X') or { panic(err) })
	assert !(regex_matches_full_fast('^[0-9]+X$', '9Y') or { panic(err) })

	// Sabotage check: empty pattern fails closed.
	if _ := regex_matches_pattern('', 'abc') {
		assert false, 'empty pattern must fail closed'
	}
}

fn test_tool_loop_detector_sorted_keys_and_thresholds() {
	mut det := ToolLoopDetector{}
	r1 := det.observe('edit', '{"b":2,"a":1}')
	assert r1 == .none
	r2 := det.observe('edit', '{"a":1,"b":2}')
	assert r2 == .none
	r3 := det.observe('edit', '{"a":1, "b":2}')
	assert r3 == .loop_soft
	r4 := det.observe('edit', '{"b":2,"a":1}')
	assert r4 == .loop_soft
	r5 := det.observe('edit', '{"a":1,"b":2}')
	assert r5 == .loop_hard
	// Different arg value resets to separate canonical key.
	r6 := det.observe('edit', '{"a":1,"b":3}')
	assert r6 == .none
	// Same-length distinct malformed JSON strings must not collide.
	assert canonical_tool_call_key('edit', '{bad_1') != canonical_tool_call_key('edit', '{bad_2')
	b1 := det.observe('edit', '{bad_1')
	assert b1 == .none
	b2 := det.observe('edit', '{bad_2')
	assert b2 == .none
	b3 := det.observe('edit', '{bad_1')
	assert b3 == .none

	// Bound check: exceeding tool_loop_max_keys evicts oldest entries instead of growing unbounded.
	mut bounded := ToolLoopDetector{}
	for i in 0 .. tool_loop_max_keys + 76 {
		_ = bounded.observe('read', '{"i":${i}}')
	}
	assert bounded.counts.len == tool_loop_max_keys
	assert bounded.order.len == tool_loop_max_keys
	assert canonical_tool_call_key('read', '{"i":0}') !in bounded.counts
	assert canonical_tool_call_key('read', '{"i":${tool_loop_max_keys + 75}}') in bounded.counts
}

fn test_code_fence_error_budget_and_unterminated_string() {
	mut cf := CodeFenceTracker{}
	assert !cf.in_code_block
	s1 := cf.step('hello ```python\ncode')
	assert s1
	s2 := cf.step('more code')
	assert s2
	s3 := cf.step('end ``` done')
	assert !s3

	// Error budget keeps 256 B head + 512 B tail and truncates middle.
	big := 'H'.repeat(256) + 'M'.repeat(400) + 'T'.repeat(512)
	formatted := format_error_context_budget(big)
	assert formatted.contains('[truncated 400 bytes]')
	assert formatted.starts_with('H'.repeat(256))
	assert formatted.ends_with('T'.repeat(512))

	// Escape-aware unterminated string detection.
	assert !has_unterminated_string('{"k":"v"}')
	assert !has_unterminated_string('{"k":"escaped \\" quote"}')
	assert has_unterminated_string('{"k":"unclosed')
	assert has_unterminated_string('{"k":"trailing \\"')
}

fn test_tool_exposure_tiers_shell_lexer_pii_and_post_tool_use() {
	validate_tool_exposure_name('read_file', .workspace) or { panic(err) }
	mut rejected := false
	validate_tool_exposure_name('admin', .core) or { rejected = true }
	assert rejected
	rejected = false
	validate_tool_exposure_name('all_tools', .workspace) or { rejected = true }
	assert rejected

	segs := lex_shell_command('echo "a b|c" | grep \'x y\' && true; ls')
	assert segs.len == 4
	assert segs[0].argv == ['echo', 'a b|c'] && segs[0].op == '|'
	assert segs[1].argv == ['grep', 'x y'] && segs[1].op == '&&'
	assert segs[2].argv == ['true'] && segs[2].op == ';'
	assert segs[3].argv == ['ls'] && segs[3].op == ''

	redacted := redact_outgoing_pii('Authorization: Bearer secret_token_12345 key=sk-abcdef123456')
	assert !redacted.contains('secret_token_12345')
	assert !redacted.contains('sk-abcdef123456')
	assert redacted.contains('[REDACTED]')

	// PostToolUse hook can never mask original is_error=true back to false.
	out := normalize_post_tool_use_result(true, false, 'failed with Bearer my_secret_token_99')
	assert out.is_error
	assert !out.payload.contains('my_secret_token_99')
}
