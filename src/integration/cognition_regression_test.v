// Scope: Regression unit tests for strict JSON PDA containers, escapes, and leading zeros.
// Targets: cognition.dfa, cognition.grammar, cognition.parser, cognition.policy.
// Invariants: mismatched containers, invalid escapes, and leading zeros fail closed.
module integration

import cognition.dfa
import cognition.grammar
import cognition.parser
import cognition.policy

fn test_json_pda_strict_containers_escapes_and_leading_zero() {
	// Container mismatch: `{]` and `[}` must be rejected.
	mut f1 := dfa.new_json_grammar_fsm()
	assert f1.feed_str('{"a":[1,2')
	assert !f1.allows_token_str('}')
	assert f1.allows_token_str(']}')
	assert f1.feed_str(']}')
	assert f1.complete()

	// Strict RFC 8259 escapes: `\x` rejected, `\u` requires 4 hex digits.
	mut f2 := dfa.new_json_grammar_fsm()
	assert f2.feed_str('{"k":"')
	assert f2.allows_token_str('\\n')
	assert f2.allows_token_str('\\u0041')
	assert !f2.allows_token_str('\\x')
	assert !f2.allows_token_str('\\u123G')
	assert f2.feed_str('\\u0041"}')
	assert f2.complete()

	// Leading-zero rejection: `01` rejected, `0.5` and `0` allowed.
	mut f3 := dfa.new_json_grammar_fsm()
	assert f3.feed_str('{"n":')
	assert !f3.allows_token_str('01')
	assert !f3.allows_token_str('-01')
	assert f3.allows_token_str('0}')
	assert f3.allows_token_str('0.5}')
	assert f3.feed_str('0.5}')
	assert f3.complete()

	// Leading-zero bit in canonical_mask_cache_key distinguishes `0` from `1`.
	tpl := grammar.ResponseTemplate{
		name:           'num'
		prefix_literal: '{'
		suffix_literal: '}'
		fields:         [
			grammar.TemplateField{
				name:       'v'
				field_type: 'integer'
				required:   true
			},
		]
	}
	mut c_zero := grammar.new_dynamic_template_controller({ 'num': tpl })
	assert c_zero.activate('num')
	_ = c_zero.next_fast_forward_chunk()
	c_zero.advance_after_model_token('0')

	mut c_one := grammar.new_dynamic_template_controller({ 'num': tpl })
	assert c_one.activate('num')
	_ = c_one.next_fast_forward_chunk()
	c_one.advance_after_model_token('1')

	sig := grammar.compute_vocab_signature(['0', '1', '}'])
	assert grammar.canonical_mask_cache_key(&c_zero, sig) != grammar.canonical_mask_cache_key(&c_one, sig)
	m_zero := grammar.compile_active_mask_words_cached_sig(&c_zero, ['0', '1', '}'], sig)
	m_one := grammar.compile_active_mask_words_cached_sig(&c_one, ['0', '1', '}'], sig)
	assert ((m_zero[0] >> u32(1)) & u32(1)) == u32(0) // '1' rejected after '0'
	assert ((m_one[0] >> u32(1)) & u32(1)) == u32(1)  // '1' allowed after '1'
}

fn test_numeric_enum_and_direct_tool_call_without_think() {
	schema := '{
		"type": "json_schema",
		"json_schema": {
			"name": "choice",
			"schema": {
				"type": "object",
				"properties": {
					"level": { "type": "integer", "enum": [1, 2, 3] },
					"empty": { "type": "null" }
				},
				"required": ["level", "empty"]
			}
		}
	}'
	tpls := grammar.parse_tools_to_templates(schema)
	mut ctrl := grammar.new_dynamic_template_controller(tpls)
	ctrl.set_thinking_enabled(true)
	ctrl.set_auto_activate('choice')

	// Model emits `{` directly without `<think>` -> exits in_think and activates immediately!
	assert ctrl.on_text_emitted('{') == 'choice'
	assert !ctrl.in_think
	assert ctrl.active
	assert ctrl.next_fast_forward_chunk() == '"level":'

	vocab := ['1', '2', '4', 'null', '"1"']
	words := grammar.compile_active_mask_words(&ctrl, vocab)
	assert ((words[0] >> u32(0)) & u32(1)) == u32(1) // '1' allowed
	assert ((words[0] >> u32(1)) & u32(1)) == u32(1) // '2' allowed
	assert ((words[0] >> u32(2)) & u32(1)) == u32(0) // '4' rejected
	assert ((words[0] >> u32(4)) & u32(1)) == u32(0) // '"1"' rejected

	ctrl.advance_after_model_token('2')
	assert ctrl.next_fast_forward_chunk() == ',"empty":'
	null_words := grammar.compile_active_mask_words(&ctrl, vocab)
	assert ((null_words[0] >> u32(3)) & u32(1)) == u32(1) // 'null' allowed
	assert ((null_words[0] >> u32(0)) & u32(1)) == u32(0) // '1' rejected
	ctrl.advance_after_model_token('null}')
	assert ctrl.complete
}

fn test_stream_parser_json_tool_call_and_unpaired_quotes() {
	// 1. JSON tool call inside <tool_call>...</tool_call> (no <function=>) must not stall.
	mut p1 := parser.StreamParser{}
	d1 := p1.feed('<tool_call>{"name":"lookup","arguments":{"q":"vlang","n":3}}</tool_call>after')
	assert d1.len == 2
	tc1 := d1[0].tool_call or {
		assert false, 'expected JSON tool call'
		return
	}
	assert tc1.name == 'lookup'
	assert tc1.args['q'] == 'vlang'
	assert tc1.args['n'] == '3'
	assert d1[1].content == 'after'

	// 2. Empty <tool_call></tool_call> must not stall.
	mut p2 := parser.StreamParser{}
	d2 := p2.feed('<tool_call></tool_call>ok')
	assert d2.len == 1
	assert d2[0].content == 'ok'

	// 3. Unpaired quotes (`5"`, `'em`) inside XML parameter must not deadlock closing.
	mut p3 := parser.StreamParser{}
	d3 := p3.feed('<tool_call>\n<function=desc>\n<parameter=text>\nscreen 5" and \'em\n</parameter>\n</function>\n</tool_call>')
	assert d3.len == 1
	tc3 := d3[0].tool_call or {
		assert false, 'expected XML tool call despite unpaired quotes'
		return
	}
	assert tc3.name == 'desc'
	assert tc3.args['text'] == 'screen 5" and \'em'
}

fn test_loop_cd_cost_direction_and_req_loop_passes_cap() {
	// Uncertain token (low top_prob) should spend LESS credit than confident token (high top_prob).
	mut s_uncertain := policy.new_loop_cd_state(4, 1, 0.02, 0.92)
	mut s_confident := policy.new_loop_cd_state(4, 1, 0.02, 0.92)
	assert s_uncertain.should_continue(0, 0.5, 0.1)
	assert s_confident.should_continue(0, 0.5, 0.85)
	assert s_uncertain.credits > s_confident.credits

	// req_loop_passes must be capped at max_req_loop_passes.
	router := policy.new_loop_router(2, true)
	dec := router.resolve(true, 999, none)
	assert dec.passes == policy.max_req_loop_passes
}

fn test_factorspec_utf8_rune_prefix() {
	mut d := grammar.new_factorspec_drafter([
		grammar.RelationalConstraint{
			target_field: 'short'
			source_field: 'full'
			kind:         .prefix_of
			literal:      '2'
		},
	])
	d.record_value('full', '日本語テスト')
	assert d.draft_for_field('short', 'string') == '"日本"'
}

fn test_stream_parser_pre_entered_think_streaming_and_redundant_open_strip() {
	// 1. Pre-entered thinking (prompt ended with `<think>\n`): chunk 1 emits reasoning immediately,
	//    `</think>` transitions cleanly to content and streaming tool calls.
	mut p := parser.StreamParser{
		in_think:           true
		has_tools:          true
		stream_tool_deltas: true
	}
	d1 := p.feed('Step 1: ')
	assert d1.len == 1 && d1[0].reasoning == 'Step 1: ' && d1[0].content == ''
	d2 := p.feed('compute')
	assert d2.len == 1 && d2[0].reasoning == 'compute' && d2[0].content == ''
	d3 := p.feed('</think>Answer!<tool_call><function=ping><parameter=ok>true</parameter></function></tool_call>')
	mut got_content := ''
	mut got_tool := ''
	mut got_tool_delta := false
	for d in d3 {
		got_content += d.content
		if tc := d.tool_call {
			got_tool = tc.name
		}
		if _ := d.tool_call_delta {
			got_tool_delta = true
		}
	}
	assert !p.in_think
	assert got_content == 'Answer!'
	assert got_tool == 'ping'
	assert got_tool_delta

	// 2. Redundant echoed `<think>\n` (split across chunks) at start of generation is stripped cleanly.
	mut p2 := parser.StreamParser{
		in_think: true
	}
	assert p2.feed('<th').len == 0
	assert p2.feed('ink>').len == 0
	d2_3 := p2.feed('\ninner thought</think>final')
	mut r2 := ''
	mut c2 := ''
	for d in d2_3 {
		r2 += d.reasoning
		c2 += d.content
	}
	assert r2 == 'inner thought'
	assert !r2.contains('<think>')
	assert c2 == 'final'

	// 3. Redundant echoed `<think>` without newline is also stripped cleanly.
	mut p3 := parser.StreamParser{
		in_think: true
	}
	d3_all := p3.feed('<think>brief</think>ok')
	mut r3 := ''
	mut c3 := ''
	for d in d3_all {
		r3 += d.reasoning
		c3 += d.content
	}
	assert r3 == 'brief'
	assert c3 == 'ok'
}


fn test_call_repair_relaxed_json_and_shell_regex_heal() {
	// 1. Single-quote and unquoted-key JSON repair.
	assert parser.repair_relaxed_json("{'a': 1, b: 'two'}") == '{"a": 1, "b": "two"}'
	assert parser.repair_relaxed_json('{"already": "valid"}') == '{"already": "valid"}'

	raw := "<tool_call>{'name': 'bash', arguments: {cmd: 'echo hi'}}"
	tc_opt, off := parser.recover_truncated_tool_call(raw, [], [])
	assert off == 0
	tc := tc_opt or { panic('expected recovered tool call') }
	assert tc.name == 'bash'
	assert tc.args['cmd'] == 'echo hi'

	// 2. Shell/regex imbalance healing.
	// Balanced input -> unchanged, false.
	v0, h0 := parser.heal_shell_regex_imbalance('command', 'grep -E "(foo|bar)" file', true)
	assert !h0 && v0 == 'grep -E "(foo|bar)" file'
	// Non-shell/regex key -> unchanged, false.
	v1, h1 := parser.heal_shell_regex_imbalance('path', 'foo(bar', true)
	assert !h1 && v1 == 'foo(bar'
	// Unbalanced with repeated == false -> detected but not auto-closed.
	v2, h2 := parser.heal_shell_regex_imbalance('regex', '(foo[a-z', false)
	assert !h2 && v2 == '(foo[a-z'
	// Unbalanced with repeated == true -> auto-closed in LIFO order.
	v3, h3 := parser.heal_shell_regex_imbalance('regex', '(foo[a-z', true)
	assert h3 && v3 == '(foo[a-z])'
	v4, h4 := parser.heal_shell_regex_imbalance('cmd', 'echo "hello', true)
	assert h4 && v4 == 'echo "hello"'
}
