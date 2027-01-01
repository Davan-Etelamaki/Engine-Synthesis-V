// Scope: Structured response template latching, bitmask compilation, and XML/JSON fast-forward.
// Targets: TagDispatcher, multi-word u32 masks, FactorSpec drafting, and optional/partial XML fields.
// Invariants: exact mask word layouts, think-block suppression, and zero duplicate parameter tags.
module grammar

import cognition.dfa
import cognition.parser
import json2

fn test_static_const_property_fast_forward() {
	rf_json := '{
		"type": "json_schema",
		"json_schema": {
			"name": "eval_result",
			"schema": {
				"type": "object",
				"properties": {
					"type": { "const": "result" },
					"version": { "const": 1 },
					"summary": { "type": "string" },
					"ok": { "const": true }
				},
				"required": ["type", "version", "summary", "ok"]
			}
		}
	}'
	tpls := parse_tools_to_templates(rf_json)
	assert 'eval_result' in tpls
	mut ctrl := new_dynamic_template_controller(tpls)
	assert ctrl.activate('eval_result')

	ff1 := ctrl.next_fast_forward_chunk()
	assert ff1 == '{"type":"result","version":1,"summary":"'
	assert ctrl.awaiting_value
	assert ctrl.next_fast_forward_chunk() == ''

	// Escaped quote inside string must not close the dynamic value prematurely.
	ctrl.advance_after_model_token('all \\"checks\\" ')
	assert ctrl.awaiting_value
	assert ctrl.next_fast_forward_chunk() == ''

	ctrl.advance_after_model_token('passed"')
	assert !ctrl.awaiting_value

	ff2 := ctrl.next_fast_forward_chunk()
	assert ff2 == ',"ok":true}'
	assert ctrl.complete
	assert !ctrl.active

	full_json := ff1 + 'all \\"checks\\" passed"' + ff2
	parsed := (json2.decode[json2.Any](full_json) or {
		assert false, 'invalid JSON: ${full_json}'
		return
	}).as_map()
	assert parsed['type']!.str() == 'result'
	assert parsed['version']!.int() == 1
	assert parsed['summary']!.str() == 'all "checks" passed'
	assert parsed['ok']!.bool() == true
}

fn test_midstream_json_tool_latching_and_fast_forward() {
	tools_json := '[
		{
			"type": "function",
			"function": {
				"name": "get_weather",
				"description": "Fetch weather",
				"parameters": {
					"type": "object",
					"properties": {
						"city": { "type": "string" },
						"units": { "type": "string", "const": "metric" },
						"optional_note": { "type": "string" }
					},
					"required": ["city", "units"]
				}
			}
		}
	]'
	tpls := parse_tools_to_templates(tools_json)
	assert 'get_weather' in tpls

	mut ctrl := new_dynamic_template_controller(tpls)
	mut fsm := dfa.new_json_grammar_fsm()
	mut out := ''

	// Stream tokens incrementally before latching.
	pre_tokens := ['{"', 'name', '": ', '"get_', 'weather', '"']
	mut latched := ''
	for tok in pre_tokens {
		out += tok
		assert fsm.feed_str(tok)
		l := ctrl.on_text_emitted(tok)
		if l.len > 0 {
			latched = l
		}
	}
	assert latched == 'get_weather'
	assert ctrl.active

	ff1 := try_fast_forward_template(mut ctrl, mut fsm)
	assert ff1 == ',"arguments":{"city":"'
	out += ff1
	assert fsm.in_string
	assert fsm.depth == 2

	// Model generates city value across two tokens.
	tok_a := 'San '
	out += tok_a
	assert fsm.feed_str(tok_a)
	ctrl.advance_after_model_token(tok_a)
	assert ctrl.next_fast_forward_chunk() == ''

	tok_b := 'Francisco"'
	out += tok_b
	assert fsm.feed_str(tok_b)
	ctrl.advance_after_model_token(tok_b)

	// Fast-forward static const field `units`, then pause at optional boundary so `optional_note` stays accessible.
	ff2 := try_fast_forward_template(mut ctrl, mut fsm)
	assert ff2 == ',"units":"metric"'
	out += ff2
	assert ctrl.active
	assert ctrl.awaiting_optional_key

	// Model chooses to emit the optional property `optional_note` and then closes `}}`.
	opt_tok := ',"optional_note":"bring umbrella"}}'
	out += opt_tok
	assert fsm.feed_str(opt_tok)
	ctrl.advance_after_model_token(opt_tok)
	assert ctrl.complete
	assert !ctrl.active
	assert fsm.complete()
	assert out == '{"name": "get_weather","arguments":{"city":"San Francisco","units":"metric","optional_note":"bring umbrella"}}'

	parsed := (json2.decode[json2.Any](out) or {
		assert false, 'invalid JSON: ${out}'
		return
	}).as_map()
	assert parsed['name']!.str() == 'get_weather'
	args := parsed['arguments']!.as_map()
	assert args['city']!.str() == 'San Francisco'
	assert args['units']!.str() == 'metric'
	assert args['optional_note']!.str() == 'bring umbrella'
}

fn test_tool_call_wrapper_and_template_tag_and_bpe_comma() {
	tools_json := '[
		{
			"type": "function",
			"function": {
				"name": "read_file",
				"parameters": {
					"type": "object",
					"properties": {
						"path": { "type": "string" },
						"encoding": { "enum": ["utf-8"] }
					},
					"required": ["path", "encoding"]
				}
			}
		}
	]'
	mut ctrl := new_dynamic_template_controller(parse_tools_to_templates(tools_json))

	// Wrapped in <tool_call>{...} -> suffix auto-appends </tool_call>.
	assert ctrl.on_text_emitted('<tool_call>{"name":"read_file"') == 'read_file'
	ff1 := ctrl.next_fast_forward_chunk()
	assert ff1 == ',"arguments":{"path":"'

	// Simulate BPE token merging closing quote + comma (`",`) — must not emit double comma.
	ctrl.advance_after_model_token('/etc/hosts",')
	ff2 := ctrl.next_fast_forward_chunk()
	assert ff2 == '"encoding":"utf-8"}}</tool_call>'
	assert ctrl.complete
	assert !ctrl.active

	full := '<tool_call>{"name":"read_file"' + ff1 + '/etc/hosts",' + ff2
	assert full == '<tool_call>{"name":"read_file","arguments":{"path":"/etc/hosts","encoding":"utf-8"}}</tool_call>'
	inner := full['<tool_call>'.len..full.len - '</tool_call>'.len]
	parsed := (json2.decode[json2.Any](inner) or {
		assert false, 'invalid wrapped JSON: ${inner}'
		return
	}).as_map()
	assert parsed['name']!.str() == 'read_file'
	assert parsed['arguments']!.as_map()['path']!.str() == '/etc/hosts'
	assert parsed['arguments']!.as_map()['encoding']!.str() == 'utf-8'

	// Explicit <template:...> selector with custom prefix '{"' (no double quote).
	ctrl.register(ResponseTemplate{
		name:           'ping'
		prefix_literal: '{"'
		suffix_literal: '}'
		fields:         [
			TemplateField{
				name:        'status'
				field_type:  'const'
				const_value: 'ok'
				required:    true
			},
			TemplateField{
				name:        'code'
				field_type:  'const'
				const_value: '200'
				required:    true
			},
		]
	})
	assert ctrl.on_text_emitted('Choosing <template:ping>') == 'ping'
	ff_ping := ctrl.next_fast_forward_chunk()
	assert ff_ping == '{"status":"ok","code":200}'
	assert ctrl.complete
	ping_obj := (json2.decode[json2.Any](ff_ping) or {
		assert false, 'invalid ping JSON: ${ff_ping}'
		return
	}).as_map()
	assert ping_obj['status']!.str() == 'ok'
	assert ping_obj['code']!.int() == 200
}

fn test_all_json_field_types_and_mask_compilation() {
	tpl := ResponseTemplate{
		name:           'typed_record'
		prefix_literal: '{'
		suffix_literal: '}'
		fields:         [
			TemplateField{
				name:       'count'
				field_type: 'integer'
				required:   true
			},
			TemplateField{
				name:       'ratio'
				field_type: 'number'
				required:   true
			},
			TemplateField{
				name:       'enabled'
				field_type: 'boolean'
				required:   true
			},
			TemplateField{
				name:       'tags'
				field_type: 'array'
				required:   true
			},
			TemplateField{
				name:       'meta'
				field_type: 'object'
				required:   true
			},
			TemplateField{
				name:       'label'
				field_type: 'string'
				required:   true
			},
		]
	}
	mut ctrl := new_dynamic_template_controller({
		'typed_record': tpl
	})
	mut fsm := dfa.new_json_grammar_fsm()
	assert ctrl.activate('typed_record')

	vocab := [
		'42', // 0: integer
		'3.14', // 1: float
		'true', // 2: boolean
		'false', // 3: boolean
		'"hello"', // 4: quoted string
		'hello', // 5: bare word (valid inside string)
		'"', // 6: closing quote
		'",', // 7: quote + comma
		'"}', // 8: quote + close brace
		',', // 9: comma
		'}', // 10: close brace
		'["a","b"]', // 11: array
		'{"k":1}', // 12: object
		'-7', // 13: negative int
		'abc', // 14: invalid scalar
	]
	mut out := ''

	// 1. integer field: `count`
	out += try_fast_forward_template(mut ctrl, mut fsm)
	assert out == '{"count":'
	int_mask := compile_template_mask(&ctrl, &fsm, vocab)
	int_words := compile_template_mask_words(&ctrl, &fsm, vocab)
	assert int_words.len == (vocab.len + 31) / 32
	assert int_words == int_mask.as_u32_words()
	assert int_mask.is_allowed(0) // '42'
	assert int_mask.is_allowed(13) // '-7'
	assert !int_mask.is_allowed(1) // '3.14' rejected for integer
	assert !int_mask.is_allowed(2) // 'true' rejected
	assert !int_mask.is_allowed(5) // 'hello' rejected
	assert !int_mask.is_allowed(10) // '}' rejected (no digits yet & more fields remain)
	// Verify bit layout directly in []u32 word 0 for cuda.apply_token_bitmask_f32.
	assert ((int_words[0] >> u32(0)) & u32(1)) == u32(1)
	assert ((int_words[0] >> u32(1)) & u32(1)) == u32(0)

	out += '42,'
	assert fsm.feed_str('42,')
	ctrl.advance_after_model_token('42,')

	// 2. number field: `ratio` (comma already emitted by model)
	ff_ratio := try_fast_forward_template(mut ctrl, mut fsm)
	assert ff_ratio == '"ratio":'
	out += ff_ratio
	num_mask := compile_template_mask(&ctrl, &fsm, vocab)
	assert num_mask.is_allowed(0)
	assert num_mask.is_allowed(1) // '3.14' allowed for number
	assert !num_mask.is_allowed(14) // 'abc' rejected

	out += '3.14 '
	assert fsm.feed_str('3.14 ')
	ctrl.advance_after_model_token('3.14 ')

	// 3. boolean field: `enabled`
	ff_en := try_fast_forward_template(mut ctrl, mut fsm)
	assert ff_en == ',"enabled":'
	out += ff_en
	bool_mask := compile_template_mask(&ctrl, &fsm, vocab)
	assert bool_mask.is_allowed(2) // 'true'
	assert bool_mask.is_allowed(3) // 'false'
	assert !bool_mask.is_allowed(0) // '42' rejected
	assert !bool_mask.is_allowed(5) // 'hello' rejected

	out += 'true'
	assert fsm.feed_str('true')
	ctrl.advance_after_model_token('true')

	// 4. array field: `tags`
	ff_tags := try_fast_forward_template(mut ctrl, mut fsm)
	assert ff_tags == ',"tags":'
	out += ff_tags
	arr_mask := compile_template_mask(&ctrl, &fsm, vocab)
	assert arr_mask.is_allowed(11) // '["a","b"]'
	assert !arr_mask.is_allowed(12) // '{"k":1}' rejected for array

	out += '["a","b"]'
	assert fsm.feed_str('["a","b"]')
	ctrl.advance_after_model_token('["a","b"]')

	// 5. object field: `meta`
	ff_meta := try_fast_forward_template(mut ctrl, mut fsm)
	assert ff_meta == ',"meta":'
	out += ff_meta
	obj_mask := compile_template_mask(&ctrl, &fsm, vocab)
	assert obj_mask.is_allowed(12) // '{"k":1}'
	assert !obj_mask.is_allowed(11) // '["a","b"]' rejected for object

	out += '{"k":1}'
	assert fsm.feed_str('{"k":1}')
	ctrl.advance_after_model_token('{"k":1}')

	// 6. final string field: `label` — comma must be rejected after closing quote, `}` allowed!
	ff_label := try_fast_forward_template(mut ctrl, mut fsm)
	assert ff_label == ',"label":"'
	out += ff_label
	str_mask := compile_template_mask(&ctrl, &fsm, vocab)
	assert str_mask.is_allowed(5) // 'hello' (fast-path context-independent string token)
	assert str_mask.is_allowed(6) // '"'
	assert !str_mask.is_allowed(7) // '",' rejected on final field
	assert str_mask.is_allowed(8) // '"}' allowed on final field

	out += 'hello"'
	assert fsm.feed_str('hello"')
	ctrl.advance_after_model_token('hello"')

	ff_end := try_fast_forward_template(mut ctrl, mut fsm)
	assert ff_end == '}'
	out += ff_end
	assert ctrl.complete
	assert fsm.complete()

	parsed := (json2.decode[json2.Any](out) or {
		assert false, 'invalid typed JSON: ${out}'
		return
	}).as_map()
	assert parsed['count']!.int() == 42
	assert parsed['enabled']!.bool() == true
	assert parsed['tags']!.as_array().len == 2
	assert parsed['meta']!.as_map()['k']!.int() == 1
	assert parsed['label']!.str() == 'hello'
}

fn test_qwen4_native_xml_tool_call_fast_forward() {
	tools_json := '[
		{
			"type": "function",
			"function": {
				"name": "get_weather",
				"parameters": {
					"type": "object",
					"properties": {
						"city": { "type": "string" },
						"units": { "type": "string", "const": "metric" }
					},
					"required": ["city", "units"]
				}
			}
		}
	]'
	mut ctrl := new_dynamic_template_controller(parse_tools_to_templates(tools_json))
	mut out := ''

	// Model streams Qwen4 native XML tool-call header.
	for tok in ['<tool_call>\n', '<function=', 'get_weather>'] {
		out += tok
		latched := ctrl.on_text_emitted(tok)
		if tok == 'get_weather>' {
			assert latched == 'get_weather'
		} else {
			assert latched == ''
		}
	}
	assert ctrl.active
	assert ctrl.active_syntax == .qwen_xml

	// Fast-forwards opening parameter tag for first dynamic field.
	ff1 := ctrl.next_fast_forward_chunk()
	assert ff1 == '\n<parameter=city>\n'
	out += ff1

	// Quoted `</parameter>` inside value must not prematurely close the parameter.
	quoted_chunk := 'note "</parameter>" in '
	out += quoted_chunk
	ctrl.advance_after_model_token(quoted_chunk)
	assert ctrl.awaiting_value
	assert ctrl.next_fast_forward_chunk() == ''

	// Real closing tag finishes `city`.
	close_chunk := 'Tokyo\n</parameter>'
	out += close_chunk
	ctrl.advance_after_model_token(close_chunk)
	assert !ctrl.awaiting_value

	// Fast-forwards static const `units` parameter + `</function>\n</tool_call>`!
	ff2 := ctrl.next_fast_forward_chunk()
	assert ff2 == '\n<parameter=units>\nmetric\n</parameter>\n</function>\n</tool_call>'
	out += ff2
	assert ctrl.complete
	assert !ctrl.active

	// Round-trip verify with engine-synthesis-v's own StreamParser from loop_router.v!
	mut sp := parser.StreamParser{}
	deltas := sp.feed(out)
	mut found_call := false
	for d in deltas {
		if tc := d.tool_call {
			found_call = true
			assert tc.name == 'get_weather'
			assert tc.args['city'] == 'note "</parameter>" in Tokyo'
			assert tc.args['units'] == 'metric'
		}
	}
	assert found_call
}

fn test_json_mask_words_and_legacy_fast_forward() {
	mut fsm := dfa.new_json_grammar_fsm()
	assert fsm.feed_str('{"city":"')
	vocab := ['Tokyo', '"', '\n', '}', 'Paris']
	mask := compile_json_mask(fsm, vocab)
	words := mask.as_u32_words()
	assert words.len == 1
	assert mask.words == words
	assert mask.is_allowed(0) // 'Tokyo'
	assert mask.is_allowed(1) // '"'
	assert !mask.is_allowed(2) // raw newline invalid in JSON string
	assert mask.is_allowed(3) // '}' valid inside string
	assert mask.is_allowed(4) // 'Paris'
	assert mask.allowed_count() == 4
}

fn test_bpe_close_brace_and_multiword_bitmask_and_sequential_tools() {
	tools_json := '[
		{
			"type": "function",
			"function": {
				"name": "lookup",
				"parameters": {
					"type": "object",
					"properties": {
						"query": { "type": "string" }
					},
					"required": ["query"]
				}
			}
		},
		{
			"type": "function",
			"function": {
				"name": "get_time",
				"parameters": {
					"type": "object",
					"properties": {}
				}
			}
		},
		{
			"type": "function",
			"function": {
				"name": "complex_const",
				"parameters": {
					"type": "object",
					"properties": {
						"cfg": { "const": {"mode": "fast"} },
						"ids": { "const": [1, 2] },
						"tag": { "type": "string" }
					},
					"required": ["cfg", "ids", "tag"]
				}
			}
		}
	]'
	mut ctrl := new_dynamic_template_controller(parse_tools_to_templates(tools_json))

	// Tool 1: BPE merges closing quote + first brace (`"}`) on last field of `}}`.
	assert ctrl.on_text_emitted('{"name":"lookup"') == 'lookup'
	ff1 := ctrl.next_fast_forward_chunk()
	assert ff1 == ',"arguments":{"query":"'
	ctrl.advance_after_model_token('vlang"}')
	ff2 := ctrl.next_fast_forward_chunk()
	assert ff2 == '}'
	assert ctrl.complete
	assert !ctrl.active
	full1 := '{"name":"lookup"' + ff1 + 'vlang"}' + ff2
	p1 := (json2.decode[json2.Any](full1) or {
		assert false, 'invalid BPE-brace JSON: ${full1}'
		return
	}).as_map()
	assert p1['arguments']!.as_map()['query']!.str() == 'vlang'

	// Tool 2 (sequential in same controller): zero-arg Qwen4 XML tool call.
	assert ctrl.on_text_emitted('\n<tool_call>\n<function=get_time>') == 'get_time'
	ff_xml_zero := ctrl.next_fast_forward_chunk()
	assert ff_xml_zero == '\n</function>\n</tool_call>'
	assert ctrl.complete
	assert !ctrl.active
	mut sp := parser.StreamParser{}
	deltas := sp.feed('<tool_call>\n<function=get_time>' + ff_xml_zero)
	assert deltas.len == 1
	tc := deltas[0].tool_call or {
		assert false, 'expected tool_call'
		return
	}
	assert tc.name == 'get_time'
	assert tc.args.len == 0

	// Tool 3: Qwen4 XML with explicit close_current_xml_parameter() and object/array consts.
	assert ctrl.on_text_emitted('<tool_call>\n<function=lookup>\n') == 'lookup'
	assert ctrl.next_fast_forward_chunk() == '<parameter=query>\n'
	xml_close := ctrl.close_current_xml_parameter()
	assert xml_close == '\n</parameter>\n</function>\n</tool_call>'
	assert ctrl.complete

	// Tool 4: Complex object & array const values in JSON.
	assert ctrl.on_text_emitted('{"name":"complex_const"') == 'complex_const'
	ff_cc := ctrl.next_fast_forward_chunk()
	ctrl.advance_after_model_token('ok"')
	ff_cc_end := ctrl.next_fast_forward_chunk()
	full_cc := '{"name":"complex_const"' + ff_cc + 'ok"' + ff_cc_end
	p_cc := (json2.decode[json2.Any](full_cc) or {
		assert false, 'invalid complex const JSON: ${full_cc}'
		return
	}).as_map()
	cc_args := p_cc['arguments']!.as_map()
	assert cc_args['cfg']!.as_map()['mode']!.str() == 'fast'
	assert cc_args['ids']!.as_array().len == 2
	assert cc_args['tag']!.str() == 'ok'

	// Multi-word VocabBitmask (>32 tokens -> 2 u32 words, check word[1] bit 0).
	mut big_vocab := []string{cap: 35}
	for i := 0; i < 32; i++ {
		big_vocab << 'bad_${i}'
	}
	big_vocab << '123' // id 32 -> word[1] bit 0
	big_vocab << 'xyz' // id 33 -> word[1] bit 1
	big_vocab << '-9' // id 34 -> word[1] bit 2

	mut int_ctrl := new_dynamic_template_controller({
		'num': ResponseTemplate{
			name:           'num'
			prefix_literal: '{'
			suffix_literal: '}'
			fields:         [
				TemplateField{
					name:       'n'
					field_type: 'integer'
					required:   true
				},
			]
		}
	})
	mut fsm := dfa.new_json_grammar_fsm()
	assert int_ctrl.activate('num')
	assert try_fast_forward_template(mut int_ctrl, mut fsm) == '{"n":'
	words := compile_template_mask_words(&int_ctrl, &fsm, big_vocab)
	assert words.len == 2
	assert words[0] == u32(0)
	assert ((words[1] >> u32(0)) & u32(1)) == u32(1) // id 32 ('123') allowed
	assert ((words[1] >> u32(1)) & u32(1)) == u32(0) // id 33 ('xyz') masked
	assert ((words[1] >> u32(2)) & u32(1)) == u32(1) // id 34 ('-9') allowed

	active_words := compile_active_mask_words(&int_ctrl, big_vocab)
	assert active_words == words
	int_ctrl.advance_after_model_token('123}')
	assert compile_active_mask_words(&int_ctrl, big_vocab).len == 0
}

fn test_think_suppresses_latch_and_post_think_tool_call_latches() {
	tools_json := '[
		{
			"type": "function",
			"function": {
				"name": "get_weather",
				"parameters": {
					"type": "object",
					"properties": {
						"city": { "type": "string" },
						"units": { "type": "string", "const": "metric" }
					},
					"required": ["city", "units"]
				}
			}
		}
	]'
	mut ctrl := new_dynamic_template_controller(parse_tools_to_templates(tools_json))

	// Explicit <think>...</think>: neither XML nor JSON triggers may latch inside <think>.
	for chunk in [
		'<thi',
		'nk>I should call <function=get_weather> or <tool_call><function=get_weather></tool_call>',
		' or {"name": "get_weather"} first.',
		'</thi',
		'nk>',
	] {
		assert ctrl.on_text_emitted(chunk) == ''
		assert !ctrl.active
	}
	assert !ctrl.in_think
	assert ctrl.think_closed
	assert !ctrl.in_tool_call

	// Outside <think> but outside <tool_call>, bare XML or prose JSON name must not latch.
	assert ctrl.on_text_emitted('Mentioning <function=get_weather> and "name": "get_weather" in prose.\n') == ''
	assert !ctrl.active

	// Real <tool_call><function=get_weather> after </think> latches and fast-forwards <parameter=city>.
	assert ctrl.on_text_emitted('<tool_') == ''
	assert ctrl.on_text_emitted('call>\n') == ''
	assert ctrl.in_tool_call
	assert ctrl.on_text_emitted('<function=get_weather>') == 'get_weather'
	assert ctrl.active
	assert ctrl.active_syntax == .qwen_xml

	ff1 := ctrl.next_fast_forward_chunk()
	assert ff1 == '\n<parameter=city>\n'
	assert ctrl.awaiting_value

	ctrl.advance_after_model_token('Paris\n</parameter>')
	ff2 := ctrl.next_fast_forward_chunk()
	assert ff2 == '\n<parameter=units>\nmetric\n</parameter>\n</function>\n</tool_call>'
	assert ctrl.complete
	assert !ctrl.active
	assert !ctrl.in_tool_call
}

fn test_implicit_thinking_and_auto_activate_json_schema() {
	rf_json := '{
		"type": "json_schema",
		"json_schema": {
			"name": "eval_result",
			"schema": {
				"type": "object",
				"properties": {
					"status": { "const": "ok" },
					"score": { "type": "integer" }
				},
				"required": ["status", "score"]
			}
		}
	}'
	mut ctrl := new_dynamic_template_controller(parse_tools_to_templates(rf_json))
	ctrl.set_thinking_enabled(true)
	ctrl.set_auto_activate('eval_result')
	assert ctrl.in_think
	assert !ctrl.think_closed
	assert !ctrl.active

	// While in implicit think mode, nothing latches and active mask is empty.
	vocab := ['42', 'abc', '}', ',']
	assert compile_active_mask_words(&ctrl, vocab).len == 0
	assert ctrl.on_text_emitted('Reasoning about {"name":"eval_result"} and <function=eval_result>...') == ''
	assert !ctrl.active
	assert ctrl.in_think

	// Split </think> closes thinking and immediately auto-activates eval_result.
	assert ctrl.on_text_emitted('</thi') == ''
	assert !ctrl.active
	assert ctrl.on_text_emitted('nk>\n') == 'eval_result'
	assert !ctrl.in_think
	assert ctrl.think_closed
	assert ctrl.active
	assert ctrl.active_name == 'eval_result'

	// Token 0 before next_fast_forward_chunk is masked (allows `{` / valid prefix, rejects `abc`).
	tok0_vocab := ['{', 'abc', '}', ',']
	tok0_words := compile_active_mask_words(&ctrl, tok0_vocab)
	assert tok0_words.len == 1
	assert ((tok0_words[0] >> u32(0)) & u32(1)) == u32(1)
	assert ((tok0_words[0] >> u32(1)) & u32(1)) == u32(0)

	ff1 := ctrl.next_fast_forward_chunk()
	assert ff1 == '{"status":"ok","score":'
	assert ctrl.awaiting_value

	// Active mask constrains integer field `score`: '42' allowed, 'abc' masked.
	words := compile_active_mask_words(&ctrl, vocab)
	assert words.len == 1
	assert ((words[0] >> u32(0)) & u32(1)) == u32(1)
	assert ((words[0] >> u32(1)) & u32(1)) == u32(0)

	ctrl.advance_after_model_token('42}')
	ff2 := ctrl.next_fast_forward_chunk()
	assert ff2 == ''
	assert ctrl.complete
	assert !ctrl.active
	assert compile_active_mask_words(&ctrl, vocab).len == 0
}

fn test_auto_activate_leading_json_prefix_overlap() {
	schema := '{"type":"json_schema","json_schema":{"name":"invoice_extract","strict":true,"schema":{"type":"object","properties":{"invoice_number":{"type":["string","null"]},"total":{"type":["number","null"]}},"required":["invoice_number","total"]}}}'
	templates := parse_tools_to_templates(schema)
	assert 'invoice_extract' in templates

	// Case 1: Model emits `{` on token 0 before next_fast_forward_chunk() runs.
	// Nullable `["string","null"]` does NOT force an opening `"` so `null` remains valid.
	mut c1 := new_dynamic_template_controller(templates)
	assert c1.activate('invoice_extract')
	c1.advance_after_model_token('{')
	ff1 := c1.next_fast_forward_chunk()
	assert ff1 == '"invoice_number":'
	mut out1 := '{' + ff1
	c1.advance_after_model_token('"INV-2291"')
	out1 += '"INV-2291"'
	ff1_b := c1.next_fast_forward_chunk()
	assert ff1_b == ',"total":'
	out1 += ff1_b
	c1.advance_after_model_token('1080.00}')
	out1 += '1080.00}'
	ff1_c := c1.next_fast_forward_chunk()
	assert ff1_c == ''
	assert c1.complete
	obj1 := (json2.decode[json2.Any](out1) or {
		assert false, 'invalid JSON out1=${out1}'
		return
	}).as_map()
	assert obj1['invoice_number']!.str() == 'INV-2291'
	assert obj1['total']!.f64() == 1080.0

	// Case 2: Model emits `{\n  "` with whitespace before fast-forward.
	mut c2 := new_dynamic_template_controller(templates)
	assert c2.activate('invoice_extract')
	c2.advance_after_model_token('{\n  "')
	ff2 := c2.next_fast_forward_chunk()
	assert ff2 == 'invoice_number":'

	// Case 3: Model emits `{"invoice_number":` before fast-forward, then emits `null`.
	mut c3 := new_dynamic_template_controller(templates)
	assert c3.activate('invoice_extract')
	c3.advance_after_model_token('{"invoice_number":')
	ff3 := c3.next_fast_forward_chunk()
	assert ff3 == ''
	assert c3.awaiting_value
	c3.advance_after_model_token('null,')
	assert c3.next_fast_forward_chunk() == '"total":'
	c3.advance_after_model_token('null}')
	assert c3.complete

	// Case 4: Model emits single BPE token `","` closing string value + comma + next key opening quote.
	mut c4 := new_dynamic_template_controller(templates)
	assert c4.activate('invoice_extract')
	mut out4 := c4.next_fast_forward_chunk()
	assert out4 == '{"invoice_number":'
	c4.advance_after_model_token('"INV-2291","')
	out4 += '"INV-2291","'
	ff4 := c4.next_fast_forward_chunk()
	assert ff4 == 'total":'
	out4 += ff4
	c4.advance_after_model_token('1080.00}')
	out4 += '1080.00}'
	assert c4.next_fast_forward_chunk() == ''
	assert c4.complete
	obj4 := (json2.decode[json2.Any](out4) or {
		assert false, 'invalid JSON out4=${out4}'
		return
	}).as_map()
	assert obj4['invoice_number']!.str() == 'INV-2291'
	assert obj4['total']!.f64() == 1080.0
}

fn test_xgrammar_cross_grammar_mask_cache() {
	mut cache := unsafe { global_mask_cache() }
	cache.clear()

	invoice_schema := '{
		"type": "json_schema",
		"json_schema": {
			"name": "invoice",
			"schema": {
				"type": "object",
				"properties": {
					"invoice_id": { "type": "string" },
					"amount": { "type": "number" },
					"paid": { "type": "boolean" }
				},
				"required": ["invoice_id", "amount", "paid"]
			}
		}
	}'
	ticket_schema := '{
		"type": "json_schema",
		"json_schema": {
			"name": "ticket",
			"schema": {
				"type": "object",
				"properties": {
					"subject": { "type": "string" },
					"priority_score": { "type": "number" },
					"resolved": { "type": "boolean" }
				},
				"required": ["subject", "priority_score", "resolved"]
			}
		}
	}'

	vocab := [
		'42',
		'19.95',
		'true',
		'false',
		'hello',
		'"',
		'",',
		'"}',
		',',
		'}',
		'abc',
		'-3',
		'\n',
	]

	mut inv_ctrl := new_dynamic_template_controller(parse_tools_to_templates(invoice_schema))
	assert inv_ctrl.activate('invoice')

	// Schema 1 (`invoice`): string -> number -> boolean (populates cache on misses).
	vsig := compute_vocab_signature(vocab)
	assert inv_ctrl.next_fast_forward_chunk() == '{"invoice_id":"'
	inv_str_direct := compile_active_mask_words(&inv_ctrl, vocab)
	inv_str_cached := compile_active_mask_words_cached_sig(&inv_ctrl, vocab, vsig)
	assert inv_str_cached == inv_str_direct

	inv_ctrl.advance_after_model_token('INV-100"')
	assert inv_ctrl.next_fast_forward_chunk() == ',"amount":'
	inv_num_direct := compile_active_mask_words(&inv_ctrl, vocab)
	inv_num_cached := compile_active_mask_words_cached_sig(&inv_ctrl, vocab, vsig)
	assert inv_num_cached == inv_num_direct

	inv_ctrl.advance_after_model_token('19.95,')
	assert inv_ctrl.next_fast_forward_chunk() == '"paid":'
	inv_bool_direct := compile_active_mask_words(&inv_ctrl, vocab)
	inv_bool_cached := compile_active_mask_words_cached_sig(&inv_ctrl, vocab, vsig)
	assert inv_bool_cached == inv_bool_direct

	hits_after_inv, misses_after_inv := cache.stats()
	assert hits_after_inv == 0
	assert misses_after_inv == 3

	// Schema 2 (`ticket`): completely different schema & field names sharing
	// string / number / boolean sub-grammar states -> all 3 must hit cache!
	mut tkt_ctrl := new_dynamic_template_controller(parse_tools_to_templates(ticket_schema))
	assert tkt_ctrl.activate('ticket')

	assert tkt_ctrl.next_fast_forward_chunk() == '{"subject":"'
	tkt_str_direct := compile_active_mask_words(&tkt_ctrl, vocab)
	tkt_str_cached := compile_active_mask_words_cached_sig(&tkt_ctrl, vocab, vsig)
	assert tkt_str_cached == tkt_str_direct

	tkt_ctrl.advance_after_model_token('login issue"')
	assert tkt_ctrl.next_fast_forward_chunk() == ',"priority_score":'
	tkt_num_direct := compile_active_mask_words(&tkt_ctrl, vocab)
	tkt_num_cached := compile_active_mask_words_cached_sig(&tkt_ctrl, vocab, vsig)
	assert tkt_num_cached == tkt_num_direct

	tkt_ctrl.advance_after_model_token('42,')
	assert tkt_ctrl.next_fast_forward_chunk() == '"resolved":'
	tkt_bool_direct := compile_active_mask_words(&tkt_ctrl, vocab)
	tkt_bool_cached := compile_active_mask_words_cached_sig(&tkt_ctrl, vocab, vsig)
	assert tkt_bool_cached == tkt_bool_direct

	hits_after_tkt, misses_after_tkt := cache.stats()
	assert hits_after_tkt >= 3
	assert misses_after_tkt == misses_after_inv

	// Verify TagDispatcher across <think>, <tool_call><function=...>, <template:...>, and JSON tool call.
	mut tpls := parse_tools_to_templates(invoice_schema)
	for k, v in parse_tools_to_templates(ticket_schema) {
		tpls[k] = v
	}
	mut td := new_default_tag_dispatcher()
	assert !td.feed('<think><tool_call><function=invoice></tool_call>', tpls).matched
	assert td.in_suppressed
	assert !td.feed('{"name":"ticket"}</think>', tpls).matched
	assert !td.in_suppressed
	assert td.suppress_closed

	ev_xml := td.feed('<tool_call><function=invoice>', tpls)
	assert ev_xml.matched
	assert ev_xml.action == .activate_xml_tool
	assert ev_xml.target_name == 'invoice'

	ev_tpl := td.feed('<template:ticket>', tpls)
	assert ev_tpl.matched
	assert ev_tpl.action == .activate_template
	assert ev_tpl.target_name == 'ticket'

	ev_json := td.feed('{"name":"invoice"', tpls)
	assert ev_json.matched
	assert ev_json.action == .activate_json_tool
	assert ev_json.target_name == 'invoice'
}

fn test_factorspec_relational_speculative_drafting() {
	schema := '{
		"type": "json_schema",
		"json_schema": {
			"name": "invoice_confirmation",
			"schema": {
				"type": "object",
				"properties": {
					"invoice_number": { "type": "string" },
					"currency": { "type": "string" },
					"confirm_code": { "type": "string" },
					"series_prefix": { "type": "string" },
					"issue_date": { "type": "string", "format": "date" }
				},
				"required": ["invoice_number", "currency", "confirm_code", "series_prefix", "issue_date"]
			}
		}
	}'

	mut ctrl := new_dynamic_template_controller(parse_tools_to_templates(schema))
	mut rules := compile_factorspec_from_schema(schema)
	rules << RelationalConstraint{
		target_field: 'currency'
		kind:         .const_val
		literal:      'USD'
	}
	rules << RelationalConstraint{
		target_field: 'confirm_code'
		source_field: 'invoice_number'
		kind:         .equals_field
	}
	rules << RelationalConstraint{
		target_field: 'series_prefix'
		source_field: 'invoice_number'
		kind:         .prefix_of
		literal:      '-'
	}
	ctrl.attach_relational_constraints(rules)
	assert ctrl.activate('invoice_confirmation')

	// Step 1: fast-forward opening prefix + first dynamic field key.
	d1 := ctrl.next_speculative_draft()
	assert d1 == '{"invoice_number":"'
	mut out := d1

	// Model generates `invoice_number` value.
	ctrl.advance_after_model_token('INV-2291"')
	out += 'INV-2291"'

	// Step 2: FactorSpec deterministically drafts `currency` ("USD"),
	// `confirm_code` (copied "INV-2291"), `series_prefix` ("INV"), and opens `issue_date`!
	d2 := ctrl.next_speculative_draft()
	assert d2 == ',"currency":"USD","confirm_code":"INV-2291","series_prefix":"INV","issue_date":"'
	out += d2
	assert ctrl.awaiting_value

	// Step 3: ISO date_sep drafts '-' separators after YYYY and YYYY-MM.
	ctrl.advance_after_model_token('2026')
	out += '2026'
	sep1 := ctrl.next_speculative_draft()
	assert sep1 == '-'
	out += sep1

	ctrl.advance_after_model_token('12')
	out += '12'
	sep2 := ctrl.next_speculative_draft()
	assert sep2 == '-'
	out += sep2

	ctrl.advance_after_model_token('10"')
	out += '10"'
	d3 := ctrl.next_speculative_draft()
	assert d3 == '}'
	out += d3
	assert ctrl.complete
	assert !ctrl.active

	parsed := (json2.decode[json2.Any](out) or {
		assert false, 'invalid FactorSpec JSON: ${out}'
		return
	}).as_map()
	assert parsed['invoice_number']!.str() == 'INV-2291'
	assert parsed['currency']!.str() == 'USD'
	assert parsed['confirm_code']!.str() == 'INV-2291'
	assert parsed['series_prefix']!.str() == 'INV'
	assert parsed['issue_date']!.str() == '2026-12-10'
}

fn test_responses_api_flat_json_schema_not_misparsed_as_tool() {
	flat_rf := '{"type":"json_schema","name":"person","schema":{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"]}}'
	tpls := parse_tools_to_templates(flat_rf)
	assert 'person' in tpls
	tpl := tpls['person'] or { panic('missing person template') }
	assert tpl.prefix_literal == '{'
	assert tpl.suffix_literal == '}'
	assert tpl.fields.len == 2

	// json_object with no schema must never fall through to parse_tool_entry
	empty_jo := '{"type":"json_object"}'
	assert parse_tools_to_templates(empty_jo).len == 0
}

fn test_xml_fast_forward_yields_for_optional_tool_fields() {
	tools_json := '[{"type":"function","function":{"name":"search_code","parameters":{"type":"object","properties":{"query":{"type":"string"},"paths":{"type":"array"}},"required":["query"]}}}]'
	mut ctrl := new_dynamic_template_controller(parse_tools_to_templates(tools_json))
	assert ctrl.on_text_emitted('<tool_call>\n<function=search_code>') == 'search_code'
	ff1 := ctrl.next_fast_forward_chunk()
	assert ff1.contains('<parameter=query>')
	ctrl.advance_after_model_token('hello\n</parameter>')
	ff2 := ctrl.next_fast_forward_chunk()
	// Must NOT force-close </function></tool_call> when optional field `paths` remains
	assert !ff2.contains('</function>')
	assert !ctrl.active
}

fn test_xml_fast_forward_never_duplicates_pre_emitted_parameter_tag() {
	tools_json := '[{"type":"function","function":{"name":"run_command","parameters":{"type":"object","properties":{"description":{"type":"string"},"command":{"type":"string"}},"required":["description","command"]}}}]'

	// Case 1: Model already emitted ` <parameter` after `<function=run_command>` in one burst.
	mut c1 := new_dynamic_template_controller(parse_tools_to_templates(tools_json))
	assert c1.on_text_emitted('<tool_call><function=run_command> <parameter') == 'run_command'
	ff1 := c1.next_fast_forward_chunk()
	assert ff1 == '=description>\n'
	assert !ff1.contains('<parameter')

	// Case 2: Model emits `</parameter>` then ` <parameter` before fast-forward runs.
	c1.advance_after_model_token('Read punchlist ranked open items </parameter>')
	c1.advance_after_model_token(' <parameter')
	ff2 := c1.next_fast_forward_chunk()
	assert ff2 == '=command>\n'
	assert !ff2.contains('<parameter')

	// Case 3: Model emits `</parameter> <parameter=command>` in a single speculative burst.
	mut c2 := new_dynamic_template_controller(parse_tools_to_templates(tools_json))
	assert c2.on_text_emitted('<tool_call>\n<function=run_command>') == 'run_command'
	assert c2.next_fast_forward_chunk() == '\n<parameter=description>\n'
	c2.advance_after_model_token('Read items </parameter> <parameter=command>')
	ff2_b := c2.next_fast_forward_chunk()
	assert ff2_b == '\n'
	assert !ff2_b.contains('<parameter')

	// Case 4: Model chooses a different parameter order/name (`<parameter=command>` before `description`):
	// controller MUST disarm cleanly instead of injecting colliding `<parameter=description>`.
	mut c3 := new_dynamic_template_controller(parse_tools_to_templates(tools_json))
	assert c3.on_text_emitted('<tool_call>\n<function=run_command> <parameter=command>') == 'run_command'
	ff3 := c3.next_fast_forward_chunk()
	assert ff3 == ''
	assert !c3.active
}

fn test_xml_partial_param_close_tag_does_not_panic_and_closes_cleanly() {
	tools_json := '[{"type":"function","function":{"name":"write_file","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}}]'

	// Case 1: Partial `</parameter` arrives without `>` first, then `>` arrives next.
	mut c1 := new_dynamic_template_controller(parse_tools_to_templates(tools_json))
	c1.attach_relational_constraints([
		RelationalConstraint{
			target_field: '_unused'
			kind:         .const_val
			literal:      'x'
		},
	])
	assert c1.on_text_emitted('<tool_call>\n<function=write_file>') == 'write_file'
	assert c1.next_fast_forward_chunk() == '\n<parameter=path>\n'
	assert c1.awaiting_value

	c1.advance_after_model_token('/tmp/demo_sort.py\n</parameter')
	assert c1.awaiting_value
	assert 'path' !in c1.emitted_fields

	c1.advance_after_model_token('>')
	assert !c1.awaiting_value
	assert 'path' in c1.emitted_fields
	assert c1.factorspec.recorded_values['path'] == '/tmp/demo_sort.py'
	ff_next := c1.next_fast_forward_chunk()
	assert ff_next == '\n<parameter=content>\n'

	// Case 2: Full close tag plus next parameter open tag in a single chunk.
	mut c2 := new_dynamic_template_controller(parse_tools_to_templates(tools_json))
	c2.attach_relational_constraints([
		RelationalConstraint{
			target_field: '_unused'
			kind:         .const_val
			literal:      'x'
		},
	])
	assert c2.on_text_emitted('<tool_call>\n<function=write_file>') == 'write_file'
	assert c2.next_fast_forward_chunk() == '\n<parameter=path>\n'
	assert c2.awaiting_value

	c2.advance_after_model_token('/tmp/demo_sort.py\n</parameter>\n<parameter=content>')
	assert !c2.awaiting_value
	assert 'path' in c2.emitted_fields
	assert c2.factorspec.recorded_values['path'] == '/tmp/demo_sort.py'
	ff2 := c2.next_fast_forward_chunk()
	assert ff2 == '\n'
	assert c2.awaiting_value
}

fn test_think_closed_blocks_reentry_and_emitted_ff_bytes_cap() {
	tools_json := '[{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{"msg":{"type":"string"}},"required":["msg"]}}}]'
	mut ctrl := new_dynamic_template_controller(parse_tools_to_templates(tools_json))
	assert ctrl.on_text_emitted('<think>draft</think>') == ''
	assert ctrl.think_closed && !ctrl.in_think

	// Once think_closed is true, a later literal <think> or [THINK] must not suppress latching.
	assert ctrl.on_text_emitted('<think>[THINK]<tool_call><function=ping>') == 'ping'
	assert ctrl.think_closed && !ctrl.in_think && ctrl.active

	// Fast-forward and speculative draft helpers emit at max_emitted_ff_bytes - 1
	// and stop cleanly at max_emitted_ff_bytes.
	ctrl.emitted_ff_bytes = max_emitted_ff_bytes - 1
	assert ctrl.next_fast_forward_chunk() == '\n<parameter=msg>\n'

	mut ctrl_draft := new_dynamic_template_controller(parse_tools_to_templates(tools_json))
	assert ctrl_draft.on_text_emitted('<tool_call><function=ping>') == 'ping'
	ctrl_draft.emitted_ff_bytes = max_emitted_ff_bytes - 1
	assert ctrl_draft.next_speculative_draft() == '\n<parameter=msg>\n'

	mut ctrl_cap := new_dynamic_template_controller(parse_tools_to_templates(tools_json))
	assert ctrl_cap.on_text_emitted('<tool_call><function=ping>') == 'ping'
	ctrl_cap.emitted_ff_bytes = max_emitted_ff_bytes
	assert ctrl_cap.next_fast_forward_chunk() == ''
	assert ctrl_cap.next_speculative_draft() == ''
}

fn test_qwen_xml_compile_template_mask_enforces_tags_and_types() {
	tools_json := '[
		{
			"type": "function",
			"function": {
				"name": "set_alarm",
				"parameters": {
					"type": "object",
					"properties": {
						"hour": { "type": "integer" },
						"enabled": { "type": "boolean" },
						"label": { "type": "string" }
					},
					"required": ["hour", "enabled", "label"]
				}
			}
		}
	]'
	mut ctrl := new_dynamic_template_controller(parse_tools_to_templates(tools_json))
	empty_fsm := dfa.new_json_grammar_fsm()
	assert ctrl.on_text_emitted('<tool_call>\n<function=set_alarm>') == 'set_alarm'
	assert ctrl.active_syntax == .qwen_xml

	// Pending tag state: only <parameter=hour>\n (with optional leading whitespace) allowed.
	pend_vocab := ['\n<parameter=hour>\n', '<parameter=wrong>\n', '</function>\n</tool_call>',
		'garbage', '<parameter=hour>\n garbage']
	pend_mask := compile_template_mask(&ctrl, &empty_fsm, pend_vocab)
	assert pend_mask.is_allowed(0)
	assert !pend_mask.is_allowed(1)
	assert !pend_mask.is_allowed(2)
	assert !pend_mask.is_allowed(3)
	assert !pend_mask.is_allowed(4)

	// Enter integer field `hour`: allow digits & close-after-digit, reject alpha/float/outer tags.
	assert ctrl.next_fast_forward_chunk() == '\n<parameter=hour>\n'
	assert ctrl.awaiting_value
	int_vocab := ['7', 'abc', '.5', '<function=evil>', '</parameter>']
	int_mask := compile_template_mask(&ctrl, &empty_fsm, int_vocab)
	assert int_mask.is_allowed(0)
	assert !int_mask.is_allowed(1)
	assert !int_mask.is_allowed(2)
	assert !int_mask.is_allowed(3)
	assert !int_mask.is_allowed(4)

	ctrl.advance_after_model_token('7')
	int_close_mask := compile_template_mask(&ctrl, &empty_fsm, ['\n</parameter>', '</parameter>',
		',', 'abc', '</function>', '</parameter>\n</function>\ngarbage', '</parameter>\n</tool_call>',
		'</parameter>\n</function>\n</tool_call>'])
	assert int_close_mask.is_allowed(0)
	assert int_close_mask.is_allowed(1)
	assert !int_close_mask.is_allowed(2)
	assert !int_close_mask.is_allowed(3)
	assert !int_close_mask.is_allowed(4)
	assert !int_close_mask.is_allowed(5)
	assert !int_close_mask.is_allowed(6)
	assert int_close_mask.is_allowed(7)
	ctrl.advance_after_model_token('\n</parameter>')

	// Enter boolean field `enabled`: allow true/false, reject arbitrary text/tags.
	assert ctrl.next_fast_forward_chunk() == '\n<parameter=enabled>\n'
	bool_mask := compile_template_mask(&ctrl, &empty_fsm, ['true', 'false', 'maybe', '<tool_call>'])
	assert bool_mask.is_allowed(0)
	assert bool_mask.is_allowed(1)
	assert !bool_mask.is_allowed(2)
	assert !bool_mask.is_allowed(3)
	ctrl.advance_after_model_token('true\n</parameter>')

	// Enter string field `label`: allow prose, close tag, and quoted tags; reject unquoted outer tags.
	assert ctrl.next_fast_forward_chunk() == '\n<parameter=label>\n'
	str_mask := compile_template_mask(&ctrl, &empty_fsm, ['wake up', '"</parameter>"', '\n</parameter>',
		'<function=evil>', '</tool_call>', "don't <function=evil>"])
	assert str_mask.is_allowed(0)
	assert str_mask.is_allowed(1)
	assert str_mask.is_allowed(2)
	assert !str_mask.is_allowed(3)
	assert !str_mask.is_allowed(4)
	assert !str_mask.is_allowed(5)
	// Split unquoted outer tag across two chunks must be masked.
	ctrl.advance_after_model_token('<tool_')
	split_mask := compile_template_mask(&ctrl, &empty_fsm, ['call>', 'box'])
	assert !split_mask.is_allowed(0)
	assert split_mask.is_allowed(1)

	// Optional field pending mask must allow full <parameter=notes>\n and continue after partial '<parameter='.
	mut ctrl_opt := new_dynamic_template_controller(map[string]ResponseTemplate{})
	ctrl_opt.register(ResponseTemplate{
		name:   'note_tool'
		syntax: .qwen_xml
		fields: [
			TemplateField{
				name:       'notes'
				field_type: 'string'
				required:   false
			},
		]
	})
	assert ctrl_opt.on_text_emitted('<tool_call>\n<function=note_tool>') == 'note_tool'
	opt_mask := compile_template_mask(&ctrl_opt, &empty_fsm, ['<parameter=notes>\n',
		'<parameter=unknown>\n', '</function>\n</tool_call>'])
	assert opt_mask.is_allowed(0)
	assert !opt_mask.is_allowed(1)
	assert opt_mask.is_allowed(2)
	ctrl_opt.pre_emitted_buf = '<parameter='
	opt_cont_mask := compile_template_mask(&ctrl_opt, &empty_fsm, ['notes>\n', 'unknown>\n'])
	assert opt_cont_mask.is_allowed(0)
	assert !opt_cont_mask.is_allowed(1)

	// Empty or unknown field_type must still scan string state and mask unquoted/split outer tags.
	for unk_ft in ['', 'custom'] {
		mut ctrl_unk := new_dynamic_template_controller(map[string]ResponseTemplate{})
		ctrl_unk.register(ResponseTemplate{
			name:   'unk_tool'
			syntax: .qwen_xml
			fields: [
				TemplateField{
					name:       'body'
					field_type: unk_ft
					required:   true
				},
			]
		})
		assert ctrl_unk.on_text_emitted('<tool_call>\n<function=unk_tool>') == 'unk_tool'
		assert ctrl_unk.next_fast_forward_chunk() == '\n<parameter=body>\n'
		unk_mask := compile_template_mask(&ctrl_unk, &empty_fsm, ['<function=evil>', '"</parameter>"'])
		assert !unk_mask.is_allowed(0)
		assert unk_mask.is_allowed(1)
		ctrl_unk.advance_after_model_token('<tool_')
		unk_split := compile_template_mask(&ctrl_unk, &empty_fsm, ['call>', 'box'])
		assert !unk_split.is_allowed(0)
		assert unk_split.is_allowed(1)
	}
}

fn test_qwen_xml_direct_vs_cached_mask_parity() {
	tools_json := '[
		{
			"type": "function",
			"function": {
				"name": "set_alarm",
				"parameters": {
					"type": "object",
					"properties": {
						"hour": { "type": "integer" },
						"label": { "type": "string" }
					},
					"required": ["hour", "label"]
				}
			}
		}
	]'
	mut ctrl := new_dynamic_template_controller(parse_tools_to_templates(tools_json))
	vocab := ['\n<parameter=hour>\n', '<parameter=wrong>\n', '7', 'abc',
		'\n</parameter>', '</parameter>\n</function>\n</tool_call>',
		'</parameter>\n</tool_call>', '</parameter>\n</function>\ngarbage',
		'wake up', '<function=evil>']
	vsig := u64(0x123456789abcdef0)
	assert ctrl.on_text_emitted('<tool_call>\n<function=set_alarm>') == 'set_alarm'
	assert ctrl.active_syntax == .qwen_xml

	// 1. Open/pending tag state: cache key stays empty and cached == direct.
	assert canonical_mask_cache_key(&ctrl, vsig) == ''
	open_direct := compile_active_mask_words(&ctrl, vocab)
	open_cached := compile_active_mask_words_cached_sig(&ctrl, vocab, vsig)
	assert open_direct.len > 0 && open_direct == open_cached

	// 2. Closing tag state after integer value: cached == direct.
	assert ctrl.next_fast_forward_chunk() == '\n<parameter=hour>\n'
	ctrl.advance_after_model_token('7')
	assert canonical_mask_cache_key(&ctrl, vsig) == ''
	close_direct := compile_active_mask_words(&ctrl, vocab)
	close_cached := compile_active_mask_words_cached_sig(&ctrl, vocab, vsig)
	assert close_direct.len > 0 && close_direct == close_cached
	ctrl.advance_after_model_token('\n</parameter>')

	// 3. Active string parameter state: cached == direct.
	assert ctrl.next_fast_forward_chunk() == '\n<parameter=label>\n'
	assert canonical_mask_cache_key(&ctrl, vsig) == ''
	str_direct := compile_active_mask_words(&ctrl, vocab)
	str_cached := compile_active_mask_words_cached_sig(&ctrl, vocab, vsig)
	assert str_direct.len > 0 && str_direct == str_cached
}
