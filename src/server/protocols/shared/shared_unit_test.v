// Scope: Unit tests for server.protocols.shared protocol helpers.
// Targets: response_format_requires_json_schema, anthropic_tools_to_template_json, map_template_reasoning_effort, resolve_endpoint_thinking_flags, extract_recent_tool_history, with_grammar_src.
// Invariants: malformed JSON fails closed, effort mapping preserves canonical levels, explicit thinking overrides default/effort, empty tool names excluded, grammar_src replacement preserves sibling fields.
module shared

import contracts
import json2
import server.infra
import tokenizer

fn test_response_format_requires_json_schema() {
	req_empty, bad_empty := response_format_requires_json_schema('')
	assert !req_empty && !bad_empty

	req_text, bad_text := response_format_requires_json_schema('{"type":"text"}')
	assert !req_text && !bad_text

	req_js, bad_js := response_format_requires_json_schema('{"type":"json_schema","json_schema":{"schema":{"type":"object"}}}')
	assert req_js && !bad_js

	req_props, bad_props := response_format_requires_json_schema('{"type":"object","properties":{"ok":{"type":"boolean"}}}')
	assert req_props && !bad_props

	req_bad, bad_bad := response_format_requires_json_schema('{not valid json')
	assert req_bad && bad_bad
}

fn test_anthropic_tools_to_template_json() {
	assert anthropic_tools_to_template_json([]tokenizer.ChatTool{}) == ''

	tools := [
		tokenizer.ChatTool{
			tool_type: 'function'
			function:  tokenizer.ChatToolFunction{
				name:        'read_file'
				description: 'Reads "text"'
				parameters:  ''
			}
		},
		tokenizer.ChatTool{
			tool_type: 'function'
			function:  tokenizer.ChatToolFunction{
				name:        'search'
				description: 'Find items'
				parameters:  '{"type":"object","properties":{"q":{"type":"string"}}}'
			}
		},
	]
	out := anthropic_tools_to_template_json(tools)
	assert out.contains('"name":"read_file"')
	assert out.contains('"description":"Reads \\"text\\""')
	assert out.contains('"parameters":{}')
	assert out.contains('"name":"search"')
	assert out.contains('"properties":{"q":{"type":"string"}}')
}

fn test_map_template_reasoning_effort() {
	assert map_template_reasoning_effort('minimal') == 'low'
	assert map_template_reasoning_effort(' LOW ') == 'low'
	assert map_template_reasoning_effort('medium') == 'medium'
	assert map_template_reasoning_effort('High') == 'high'
	assert map_template_reasoning_effort('xhigh') == 'xhigh'
	assert map_template_reasoning_effort('max') == 'max'
	assert map_template_reasoning_effort('off') == ''
	assert map_template_reasoning_effort('') == ''
}

fn test_resolve_endpoint_thinking_flags() {
	empty := map[string]json2.Any{}
	en_def, pres_def := resolve_endpoint_thinking_flags(empty, 'true', '')
	assert en_def && pres_def

	en_off_def, _ := resolve_endpoint_thinking_flags(empty, 'off', '')
	assert !en_off_def

	en_eff_dis, _ := resolve_endpoint_thinking_flags(empty, 'true', 'disabled')
	assert !en_eff_dis

	en_eff_auto, _ := resolve_endpoint_thinking_flags(empty, 'false', 'adaptive')
	assert en_eff_auto

	mut explicit_en := map[string]json2.Any{}
	explicit_en['thinking'] = json2.Any({
		'type': json2.Any('enabled')
	})
	en_ov, _ := resolve_endpoint_thinking_flags(explicit_en, 'off', 'disabled')
	assert en_ov

	mut explicit_dis := map[string]json2.Any{}
	explicit_dis['thinking'] = json2.Any({
		'type': json2.Any('disabled')
	})
	explicit_dis['preserve_thinking'] = json2.Any(false)
	en_dis, pres_dis := resolve_endpoint_thinking_flags(explicit_dis, 'true', 'auto')
	assert !en_dis && !pres_dis
}

fn test_extract_recent_tool_history_and_with_grammar_src() {
	msgs := [
		tokenizer.ChatMessage{
			role:    'user'
			content: 'hi'
		},
		tokenizer.ChatMessage{
			role:       'assistant'
			tool_calls: [
				tokenizer.ChatToolCall{
					id:   '1'
					name: 'inspect'
				},
				tokenizer.ChatToolCall{
					id:   '2'
					name: ''
				},
				tokenizer.ChatToolCall{
					id:   '3'
					name: 'edit'
				},
			]
		},
	]
	hist := extract_recent_tool_history(msgs)
	assert hist == ['inspect', 'edit']

	base := infra.RequestForwardExtras{
		request_id:             'req_42'
		min_tokens:             7
		thinking_budget_tokens: 512
		grammar_src:            'root ::= "old"'
		return_progress:        true
	}
	updated := with_grammar_src(&base, 'root ::= "new"')
	assert updated.grammar_src == 'root ::= "new"'
	assert updated.request_id == 'req_42'
	assert updated.min_tokens == 7
	assert updated.thinking_budget_tokens == 512
	assert updated.return_progress
	assert base.grammar_src == 'root ::= "old"'
}

fn test_validate_structured_json_schema_response_with_hooks() {
	rf := '{"type":"json_schema","json_schema":{"name":"code_out","schema":{"type":"object","properties":{"code":{"type":"string","pattern":"^[A-Z]+-[0-9]+$"}},"required":["code"]}}}'
	mut schema_called := [false]
	pass_schema := fn [mut schema_called] (_schema string, out string, _vocab []string) bool {
		schema_called[0] = true
		return out.contains('"code"')
	}
	regex_hooks := contracts.CognitionProtocolHooks{
		regex_matches_pattern: fn (pat string, input string) !bool {
			if pat == '^[A-Z]+-[0-9]+$' {
				return input == 'AB-123'
			}
			return false
		}
	}
	// Fail-closed when schema_check_fn is nil or regex hook is unwired.
	assert !validate_structured_json_schema_response_with_hooks(regex_hooks, unsafe { nil }, rf, '{"code":"AB-123"}', [])
	assert !validate_structured_json_schema_response_with_hooks(contracts.CognitionProtocolHooks{}, pass_schema, rf, '{"code":"AB-123"}', [])
	// Rejects malformed format, non-matching pattern, and accepts valid output.
	assert !validate_structured_json_schema_response_with_hooks(regex_hooks, pass_schema, '{bad', '{"code":"AB-123"}', [])
	assert !validate_structured_json_schema_response_with_hooks(regex_hooks, pass_schema, rf, '{"code":"ab-12"}', [])
	assert validate_structured_json_schema_response_with_hooks(regex_hooks, pass_schema, rf, '{"code":"AB-123"}', [])
	assert schema_called[0]
}

fn test_prune_oversized_tool_outputs_and_auto_truncation() {
	big_tool := '0123456789abcdef'.repeat(40)
	msgs := [
		tokenizer.ChatMessage{
			role:    'user'
			content: 'summarize'
		},
		tokenizer.ChatMessage{
			role:    'tool'
			content: big_tool
		},
	]
	char_tok := fn (s string) []u32 {
		return []u32{len: s.len}
	}
	pruned, changed := prune_oversized_tool_outputs_for_budget(msgs, 400, char_tok)
	assert changed
	assert pruned[1].content.contains('...[truncated ')
	assert pruned[1].content.len < big_tool.len

	mut untouched := msgs.clone()
	req_disabled := map[string]json2.Any{}
	res_dis := apply_auto_truncation_if_needed(char_tok, req_disabled, 400, mut untouched,
		[]tokenizer.ChatTool{}, false, false, '', big_tool) or { '' }
	assert res_dis == big_tool
	assert untouched[1].content == big_tool

	mut auto_msgs := msgs.clone()
	mut req_auto := map[string]json2.Any{}
	req_auto['truncation'] = json2.Any('auto')
	res_auto := apply_auto_truncation_if_needed(char_tok, req_auto, 400, mut auto_msgs,
		[]tokenizer.ChatTool{}, false, false, '', big_tool) or { '' }
	assert res_auto.contains('...[truncated ')
	assert auto_msgs[1].content.len < big_tool.len
}

fn test_apply_nonstream_wire_dialect_and_resolve_thinking_template_flags() {
	// Fail-closed error when dialect hooks are unwired.
	if _, _, _ := apply_nonstream_wire_dialect(contracts.CognitionProtocolHooks{}, map[string]json2.Any{},
		'raw', '', true, false, true) {
		assert false, 'expected unwired dialect hook error'
	}
	hooks := contracts.CognitionProtocolHooks{
		parse_wire_dialect:      fn (_name string) contracts.WireDialect {
			return .auto_detect
		}
		detect_wire_dialect:     fn (raw string) contracts.WireDialect {
			return if raw.contains('<ALT>') { .dsml } else { .qwen }
		}
		parse_with_wire_dialect: fn (_raw string, _d contracts.WireDialect, allow_tools bool) ([]contracts.StreamDelta, contracts.WireTranslationResult) {
			mut ds := [
				contracts.StreamDelta{
					content:   'clean'
					reasoning: 'think'
				},
			]
			if allow_tools {
				ds << contracts.StreamDelta{
					tool_call: contracts.ParsedToolCall{
						name: 't1'
					}
				}
				ds << contracts.StreamDelta{
					tool_call: contracts.ParsedToolCall{
						name: 't2'
					}
				}
			}
			return ds, contracts.WireTranslationResult{}
		}
	}
	c_one, r_one, t_one := apply_nonstream_wire_dialect(hooks, map[string]json2.Any{}, '<ALT>x',
		'pre:', true, false, false) or {
		assert false, err.msg()
		return
	}
	assert c_one == 'clean'
	assert r_one == 'pre:think'
	assert t_one.len == 1 && t_one[0].name == 't1'

	_, _, t_none := apply_nonstream_wire_dialect(hooks, map[string]json2.Any{}, '<ALT>x',
		'', true, true, true) or {
		assert false, err.msg()
		return
	}
	assert t_none.len == 0

	mut m := map[string]json2.Any{}
	m['chat_template_kwargs'] = json2.Any({
		'enable_thinking':   json2.Any(false)
		'preserve_thinking': json2.Any(false)
	})
	en, exp, pres := infra.resolve_thinking_template_flags(m, true)
	assert !en && exp && !pres

	utf8_s := 'a😀中b'
	assert utf8_floor_boundary(utf8_s, 0) == 0
	assert utf8_floor_boundary(utf8_s, 3) == 1
	assert utf8_floor_boundary(utf8_s, 99) == utf8_s.len
	assert utf8_ceil_boundary(utf8_s, -1) == 0
	assert utf8_ceil_boundary(utf8_s, 2) == 5
	assert utf8_ceil_boundary(utf8_s, 99) == utf8_s.len
}
