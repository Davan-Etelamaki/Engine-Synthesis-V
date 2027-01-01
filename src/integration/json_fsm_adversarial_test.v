// Scope: Adversarial edge cases for the streaming JSON finite-state machine and schema PDA.
// Targets: nested depth-16 containers, escapes, scientific numbers, truncated EOF, and post-think latching.
// Invariants: strict rejection of mismatched brackets, trailing commas, and unquoted keys without panics.
module integration

import cognition.dfa
import cognition.grammar
import contracts
import json2

fn feed_all(mut f dfa.JsonGrammarFsm, s string) bool {
	for i := 0; i < s.len; i++ {
		if !f.feed_byte(s[i]) {
			return false
		}
	}
	return true
}

fn is_valid_json(s string) bool {
	mut f := dfa.new_json_grammar_fsm()
	return feed_all(mut f, s) && f.complete()
}

fn test_json_fsm_depth16_nested_valid_and_mismatched() {
	// Depth-16 alternating objects and arrays: {"a":[{"a":[{"a":[...]}]}]}
	mut valid_open := ''
	mut valid_close := ''
	for i := 0; i < 16; i++ {
		if i % 2 == 0 {
			valid_open += '{"k":'
			valid_close = '}' + valid_close
		} else {
			valid_open += '['
			valid_close = ']' + valid_close
		}
	}
	valid_doc := valid_open + '42' + valid_close

	mut f_byte := dfa.new_json_grammar_fsm()
	assert feed_all(mut f_byte, valid_doc)
	assert f_byte.complete()
	assert f_byte.depth == 0

	mut f_str := dfa.new_json_grammar_fsm()
	assert f_str.feed_str(valid_doc)
	assert f_str.complete()

	// Mismatched brackets
	assert !is_valid_json('{"a":[}]}')
	assert !is_valid_json('[{"a":1}}]')
	assert !is_valid_json('{]')
	assert !is_valid_json('[}')

	// Depth-16 with final closing bracket swapped (`}` -> `]`)
	bad_close := valid_close[..valid_close.len - 1] + ']'
	assert !is_valid_json(valid_open + '42' + bad_close)

	// Depth-256 (json_pda_max_depth) must succeed; depth-257 must reject
	assert dfa.json_pda_max_depth == 256
	mut dmax := ''
	for _ in 0 .. dfa.json_pda_max_depth {
		dmax += '['
	}
	for _ in 0 .. dfa.json_pda_max_depth {
		dmax += ']'
	}
	assert is_valid_json(dmax)

	mut d_over := '[' + dmax + ']'
	assert !is_valid_json(d_over)
}

fn test_json_fsm_string_escapes_unicode_and_control_chars() {
	// Valid escapes: \", \\, \/, \b, \f, \n, \r, \t, \uXXXX
	assert is_valid_json(r'{"s":"hello \"world\""}')
	assert is_valid_json(r'{"s":"trail\\"}')
	assert is_valid_json(r'{"s":"a\\\"b"}')
	assert is_valid_json(r'{"s":"\/ \b \f \n \r \t \u0041 \uabcd \uABCD"}')
	assert is_valid_json(r'{"\u0041":1}')

	// Double backslash closes the string, so trailing chars before `}` must reject
	assert !is_valid_json(r'{"s":"trail\\"extra"}')
	// Triple backslash + quote escapes the quote, leaving string unclosed at EOF
	assert !is_valid_json(r'{"s":"a\\\"}')

	// Invalid unicode escapes
	assert !is_valid_json(r'{"s":"\uZZZZ"}')
	assert !is_valid_json(r'{"s":"\u123G"}')
	assert !is_valid_json(r'{"s":"\u004"}')
	assert !is_valid_json(r'{"s":"\u12"}')
	assert !is_valid_json(r'{"s":"\u"}')

	// Invalid non-RFC-8259 escape sequences
	assert !is_valid_json(r'{"s":"\a"}')
	assert !is_valid_json(r'{"s":"\x41"}')
	assert !is_valid_json(r'{"s":"\0"}')
	assert !is_valid_json('{"s":"\\\'"}')

	// Every raw ASCII control character (0x00 .. 0x1f) inside a string must be rejected
	for b := u8(0); b < 0x20; b++ {
		mut f := dfa.new_json_grammar_fsm()
		assert f.feed_str('{"s":"')
		assert !f.feed_byte(b)
	}

	// Strict RFC 8259 UTF-16 surrogate validation: valid pair passes, lone/mismatched reject.
	assert is_valid_json(r'{"emoji":"\uD83D\uDE00"}')
	assert is_valid_json(r'{"emoji":"\ud83d\ude00"}')
	for bad_sur in [
		r'{"s":"\uD800"}',
		r'{"s":"\uDBFF"}',
		r'{"s":"\uDC00"}',
		r'{"s":"\uDFFF"}',
		r'{"s":"\uD800\u0041"}',
		r'{"s":"\uD800\uD800"}',
		r'{"s":"\uD800\n"}',
		r'{"s":"\uD800x"}',
	] {
		assert !is_valid_json(bad_sur), 'expected lone/invalid surrogate rejection for `${bad_sur}`'
	}
	// Truncated high surrogate waiting for low surrogate must fail complete() and keep feed_str atomic.
	mut fs_trunc := dfa.new_json_grammar_fsm()
	assert fs_trunc.feed_str(r'{"s":"\uD83D')
	assert fs_trunc.await_low_surrogate == 1
	assert !fs_trunc.complete()
	sig_before := fs_trunc.pda_state_signature()
	assert !fs_trunc.feed_str(r'\u0041"}')
	assert fs_trunc.pda_state_signature() == sig_before
	assert fs_trunc.feed_str(r'\uDE00"}')
	assert fs_trunc.complete()
}

fn assert_allowed_bytes_match_feed_byte(fsm dfa.JsonGrammarFsm, label string) {
	mask := grammar.json_fsm_allowed_bytes(fsm)
	for b in 0 .. 256 {
		mut probe := fsm
		got_feed := probe.feed_byte(u8(b))
		got_mask := (mask[b >> 6] & (u64(1) << (b & 63))) != 0
		assert got_mask == got_feed, '${label}: mismatch at byte 0x${b:02x} (mask=${got_mask}, feed=${got_feed})'
	}
}

fn test_json_fsm_allowed_bytes_surrogate_parity() {
	// Verify all 256 bytes match feed_byte across every await_low_surrogate state
	// and lone-low-surrogate final hex digit.
	prefixes := [
		r'{"s":"\uD83D',
		r'{"s":"\uD83D\',
		r'{"s":"\uD83D\u',
		r'{"s":"\uD83D\uD',
		r'{"s":"\uD83D\uDE',
		r'{"s":"\uD83D\uDE0',
		r'{"s":"\uDC0',
		r'{"s":"\u004',
	]
	for p in prefixes {
		mut fsm := dfa.new_json_grammar_fsm()
		assert fsm.feed_str(p), 'expected valid prefix `${p}`'
		assert_allowed_bytes_match_feed_byte(fsm, p)
	}
}

fn test_json_fsm_scientific_notation_and_invalid_numbers() {
	valid_nums := [
		'0',
		'-0',
		'-0.0',
		'1.5e-10',
		'1E+5',
		'0e0',
		'1e01',
		'42',
		'-1234567890.0987654321e+12',
	]
	for n in valid_nums {
		assert dfa.is_valid_json_number_literal(n)
		assert is_valid_json('{"n":${n}}')
		assert is_valid_json('[${n}]')
	}

	invalid_nums := [
		'01',
		'-01',
		'00',
		'.5',
		'-.5',
		'1.',
		'1.e5',
		'--1',
		'+1',
		'-',
		'1e',
		'1e+',
		'1e-',
		'1e++5',
		'1e5.2',
		'NaN',
		'Infinity',
	]
	for n in invalid_nums {
		assert !dfa.is_valid_json_number_literal(n)
		assert !is_valid_json('{"n":${n}}')
		assert !is_valid_json('[${n}]')
	}

	// Integer-only number parser must reject decimal point and exponent
	_, ok_dot := dfa.parse_json_number_state('1.5', false)
	assert !ok_dot
	_, ok_exp := dfa.parse_json_number_state('1e5', false)
	assert !ok_exp
	st_int, ok_int := dfa.parse_json_number_state('-42', false)
	assert ok_int && st_int.can_end()
}

fn test_json_fsm_trailing_commas_unquoted_keys_and_atomicity() {
	// Trailing commas must reject
	assert !is_valid_json('{"a":1,}')
	assert !is_valid_json('[1,2,]')
	assert !is_valid_json('{"a":[1,]}')
	assert !is_valid_json('{"a":{"b":2,}}')
	assert !is_valid_json('[,]')
	assert !is_valid_json('{,}')

	// Unquoted keys must reject
	assert !is_valid_json('{a:1}')
	assert !is_valid_json('{"a":1,b:2}')
	assert !is_valid_json('{1:2}')
	assert !is_valid_json('{true:1}')

	// Trailing garbage after complete root must reject; trailing whitespace must pass
	assert !is_valid_json('{}{}')
	assert !is_valid_json('{} 1')
	assert !is_valid_json('[]true')
	assert !is_valid_json('{"a":1},')
	assert is_valid_json('{"a":1} \t\r\n')

	// feed_str failure must be atomic (does not mutate fsm state or signature)
	mut f := dfa.new_json_grammar_fsm()
	assert f.feed_str('{"a":')
	sig_before := f.pda_state_signature()
	assert !f.feed_str('01}')
	assert f.pda_state_signature() == sig_before
	assert f.feed_str('1}')
	assert f.complete()
}

fn test_json_fsm_truncated_eof_at_every_state() {
	doc := r'{"k1":"v\u0041\\\"\n","k2":[1.5e-10,-0.0,true,false,null,{"nested":[]}]}'
	for cut := 0; cut < doc.len; cut++ {
		prefix := doc[..cut]
		mut f := dfa.new_json_grammar_fsm()
		ok := feed_all(mut f, prefix)
		assert ok
		assert !f.complete()
	}
	assert is_valid_json(doc)
}

fn test_json_fsm_think_tags_inside_string_value() {
	doc1 := r'{"thought":"<think>reasoning with {\"nested\": true} and [1,2]</think>","answer":"done"}'
	assert is_valid_json(doc1)

	doc2 := '{"<think>key</think>":"</think><think>"}'
	assert is_valid_json(doc2)

	// Token-chunked streaming with <think> and </think> tokens inside a JSON string
	mut f := dfa.new_json_grammar_fsm()
	chunks := ['{"reasoning":"', '<think>', 'step 1: 1+1=2', '</think>', '","ok":true}']
	for ch in chunks {
		assert f.allows_token_str(ch)
		assert f.feed_str(ch)
	}
	assert f.complete()
}

// =========================================================================
// JSON Schema PDA & after_think Tests & Proofs (JSON Schema PDA, after_think,
// LaTeX escape repair, gr_forced, speculative grammar preview, starvation)
// =========================================================================

// D3-08: Full JSON Schema PDA ($ref, $defs, oneOf, anyOf, allOf, NumBounds, minItems) +
// after_think activation + LaTeX escape repair + structured logprob_span.
fn test_d3_08_full_json_schema_pda_after_think_and_latex() {
	schema := r'{
		"$defs": {
			"Node": {
				"type": "object",
				"properties": {
					"id": {"type": "integer", "minimum": 1, "maximum": 100},
					"kind": {"oneOf": [{"const": "leaf"}, {"const": "branch"}]}
				},
				"required": ["id", "kind"],
				"additionalProperties": false
			}
		},
		"allOf": [
			{"type": "object", "properties": {"node": {"$ref": "#/$defs/Node"}}, "required": ["node"]},
			{"type": "object", "properties": {"tags": {"type": "array", "items": {"type": "string"}, "minItems": 1}}, "required": ["tags"]}
		]
	}'

	// 1. after_think activation: free text inside <think>...</think> passes unconstrained,
	// then JSON Schema PDA activates immediately after </think>.
	mut pda := grammar.new_json_schema_pda(schema, true) or {
		assert false, 'new_json_schema_pda failed: ${err}'
		return
	}
	assert !pda.grammar_active
	assert pda.feed_text('<think>Let me think freely: not valid JSON at all! {{{ </think>')
	assert pda.grammar_active
	assert pda.feed_text('{"node":{"id":42,"kind":"leaf"},"tags":["ok"]}')
	assert pda.is_complete()
	assert pda.validate_complete_json()

	// 2. Adversarial / negative-control sabotage proofs:
	// (a) Out-of-bounds number (id=150 > maximum 100) rejected by NumBounds validation
	mut pda_oob := grammar.new_json_schema_pda(schema, false) or {
		assert false
		return
	}
	assert pda_oob.feed_text('{"node":{"id":150,"kind":"leaf"},"tags":["ok"]}')
	assert pda_oob.is_complete()
	assert !pda_oob.validate_complete_json()

	// (b) Negative integer rejected at GBNF PDA level because minimum >= 0
	mut pda_neg := grammar.new_json_schema_pda(schema, false) or {
		assert false
		return
	}
	assert !pda_neg.feed_text('{"node":{"id":-5,"kind":"leaf"},"tags":["ok"]}')

	// (c) Violating oneOf ("invalid" not in leaf|branch) rejected by PDA
	mut pda_oneof := grammar.new_json_schema_pda(schema, false) or {
		assert false
		return
	}
	assert !pda_oneof.feed_text('{"node":{"id":5,"kind":"invalid"},"tags":["ok"]}')

	// (d) Violating minItems: 1 (empty array []) rejected by PDA
	mut pda_min := grammar.new_json_schema_pda(schema, false) or {
		assert false
		return
	}
	assert !pda_min.feed_text('{"node":{"id":5,"kind":"leaf"},"tags":[]}')

	// (e) Recursive $ref must compile cleanly without infinite recursion
	rec_schema := r'{
		"$defs": {
			"Tree": {
				"type": "object",
				"properties": {
					"val": {"type": "integer"},
					"child": {"$ref": "#/$defs/Tree"}
				},
				"required": ["val"]
			}
		},
		"$ref": "#/$defs/Tree"
	}'
	mut pda_rec := grammar.new_json_schema_pda(rec_schema, false) or {
		assert false, 'recursive $ref schema failed: ${err}'
		return
	}
	assert pda_rec.feed_text('{"val":1,"child":{"val":2}}')
	assert pda_rec.is_complete()

	// 3. LaTeX escape repair: broken JSON with \frac, \alpha, \theta, \sqrt repairs cleanly
	broken_latex := r'{"math": "\frac{1}{2} + \alpha \cdot \theta = \sqrt{x}", "ok": "line1\nline2"}'
	repaired := contracts.repair_latex_json_escapes(broken_latex)
	dec := json2.decode[json2.Any](repaired) or {
		assert false, 'repaired LaTeX JSON must decode: ${err}'
		return
	}
	m_obj := dec as map[string]json2.Any
	assert (m_obj['math'] or { json2.null }).str() == r'\frac{1}{2} + \alpha \cdot \theta = \sqrt{x}'
	assert (m_obj['ok'] or { json2.null }).str() == 'line1\nline2'

	// 4. Structured logprob_span extraction
	spans := grammar.extract_structured_logprob_spans('{"a": 123, "b": "hi"}')
	assert spans.len == 2
	assert spans[0].field_path == 'a' && spans[0].raw_value == '123'
	assert spans[1].field_path == 'b' && spans[1].raw_value == '"hi"'
}

// D3-09: gr_forced deterministic forced-token fast path + JsonSchemaLookahead +
// multi-row forked speculative grammar preview + per-slot starvation abort.
fn test_d3_09_gr_forced_spec_preview_and_starvation_abort() {
	g := grammar.parse_gbnf('root ::= "{\\"status\\":\\"" ("ok" | "err") "}"') or {
		assert false, 'parse_gbnf failed: ${err}'
		return
	}
	st0 := g.new_state()
	// 1. gr_forced deterministic bytes: `{"status":"` is 100% forced before the (ok|err) branch!
	forced := g.forced_bytes(st0, 64)
	assert forced.bytestr() == '{"status":"'

	// 2. gr_forced deterministic tokens: greedily packs forced bytes into longest vocab tokens.
	vocab := [
		'{"status":', // 0
		'"', // 1
		'ok', // 2
		'err', // 3
		'}', // 4
		'bad', // 5
	]
	ftoks := g.forced_tokens(st0, vocab, 16)
	assert ftoks == [0, 1]

	// 3. Multi-row forked speculative grammar preview (does NOT mutate committed state st0!)
	acc_ok, st_after_ok := g.preview_draft_tokens(st0, [0, 1, 2, 4], vocab)
	assert acc_ok == 4
	assert g.is_complete(st_after_ok)
	assert !g.is_complete(st0) // invariant: st0 remains unmutated

	// Partial draft with invalid token at index 2 ('bad') accepts exact prefix length 2
	branches := [
		[0, 1, 2, 4], // all 4 valid
		[0, 1, 5, 4], // fails at token 5 ('bad') -> 2 accepted
		[5, 0, 1], // fails at token 0 -> 0 accepted
	]
	br_acc := g.preview_draft_branches(st0, branches, vocab)
	assert br_acc == [4, 2, 0]

	// 4. JsonSchemaLookahead wrapper
	mut lh := grammar.new_json_schema_lookahead('{"type":"object","properties":{"code":{"const":"OK"}},"required":["code"]}',
		false) or {
		assert false, 'new_json_schema_lookahead failed: ${err}'
		return
	}
	lh_vocab := ['{', '"code"', ':', '"OK"', '}', 'invalid']
	assert lh.preview_draft([0, 1, 2, 3, 4], lh_vocab) == 5
	assert lh.preview_draft([0, 5], lh_vocab) == 1

	// 5. Per-slot starvation abort: empty mask & consecutive rejects trip starvation cleanly.
	mut sg1 := grammar.new_grammar_starvation_guard(4)
	assert sg1.observe_mask_words([u32(0), u32(0)])
	assert sg1.starved && sg1.reason == 'empty_allowed_mask'

	mut sg2 := grammar.new_grammar_starvation_guard(3)
	assert !sg2.observe_step(false)
	assert !sg2.observe_step(false)
	assert sg2.observe_step(false)
	assert sg2.starved && sg2.reason == 'max_consecutive_rejects'
	// Starvation latch must remain sticky across subsequent non-empty masks and accepted steps.
	assert sg1.observe_mask_words([u32(1)])
	assert sg1.observe_step(true)
	assert sg1.starved && sg1.reason == 'empty_allowed_mask'
	assert sg2.observe_step(true)
	assert sg2.observe_mask_words([u32(1)])
	assert sg2.starved && sg2.reason == 'max_consecutive_rejects'

	// 6. Non-complete state with completed alt frame (elem_idx == alt.len) must not OOB in union_first_byte_mask (kills && -> ||).
	done_alt_len := g.rules[g.root_id].alts[0].len
	st_done_frame := grammar.GbnfState{
		stacks: [
			[
				grammar.GbnfPos{
					rule_id:  g.root_id
					alt_idx:  0
					elem_idx: done_alt_len
				},
			],
		]
	}
	assert !g.is_complete(st_done_frame)
	assert g.forced_bytes(st_done_frame, 8).len == 0
}
