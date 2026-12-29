// Multimodal image eviction, M-RoPE architecture gating, GBNF tag dispatch,
// Anthropic media-order/role validation, endpoint thinking flags, and streamed
// or non-streaming tool-call argument serialization tests.
//
// Invariants covered:
//   - Pixtral single-row and multi-row eviction preserves preceding text tokens
//     and shifts surviving image span positions accurately.
//   - M-RoPE position deltas stay zero for non-Qwen4 architectures and include
//     explicit EOS/fallback stop IDs.
//   - GBNF stays disengaged while suppressed or before tag engagement.
//   - Anthropic user turns renumber media markers in emitted message order and
//     reject images on assistant turns.
//   - Streamed tool-call JSON escapes trailing backslashes without doubling and
//     preserves raw JSON primitives/arrays/null and empty strings.
module integration

import json2
import contracts
import tokenizer
import cognition.grammar
import cognition.parser
import scheduler
import server.http as server_http
import server.infra
import server.protocols.anthropic
import server.protocols.openai
import server.security

fn make_tool_parser_hooks() infra.ToolParserHooks {
	return infra.ToolParserHooks{
		repair_tool_call_fn:            fn (tc contracts.ParsedToolCall, offered_tools []tokenizer.ChatTool, recent_history []string) infra.ToolCallRepairResult {
			rep := parser.repair_tool_call(parser.ParsedToolCall{
				id:   tc.id
				name: tc.name
				args: tc.args.clone()
			}, offered_tools, recent_history)
			return infra.ToolCallRepairResult{
				name:     rep.name
				args:     rep.args.clone()
				call_id:  rep.call_id
				repaired: rep.repaired
				reason:   rep.reason
			}
		}
		normalize_tool_args_json_fn:    parser.normalize_tool_args_json
		recover_truncated_tool_call_fn: fn (raw string, offered []tokenizer.ChatTool, hist []string) infra.ToolCallRecovery {
			rec, pos := parser.recover_truncated_tool_call(raw, offered, hist)
			return infra.ToolCallRecovery{
				call:    rec
				tag_pos: pos
			}
		}
	}
}

fn test_leave_out_image_eviction_pixtral_and_multirow() {
	// Pixtral layout (v_start == 0 omitted):
	// [10, 20, img0(101,102,103), v_end(13), 30, img1(201,202,203), v_end(13), 40]
	toks := [u32(10), 20, 101, 102, 103, 13, 30, 201, 202, 203, 13, 40]
	spans := [
		contracts.ImageEmbedSpan{ start_pos: 2, num_tokens: 3, img_hash: 111 },
		contracts.ImageEmbedSpan{ start_pos: 7, num_tokens: 3, img_hash: 222 },
	]
	new_toks, new_spans := anthropic.apply_leave_out_image_eviction_with_start(toks, spans, 0, 8, false)
	assert new_spans.len == 1
	assert new_spans[0].img_hash == 222
	assert new_spans[0].start_pos == 3
	// Preceding text tokens [10, 20] must survive intact.
	assert new_toks == [u32(10), 20, 30, 201, 202, 203, 13, 40]

	// Multi-row Pixtral layout with [IMG_BREAK](12) between row 0 and row 1 of img0:
	// [5, img0_r0(101,102), break(12), img0_r1(103,104), v_end(13), 6, img1(201,202), v_end(13), 7]
	mr_toks := [u32(5), 101, 102, 12, 103, 104, 13, 6, 201, 202, 13, 7]
	mr_spans := [
		contracts.ImageEmbedSpan{ start_pos: 1, num_tokens: 2, img_hash: 999 },
		contracts.ImageEmbedSpan{ start_pos: 4, num_tokens: 2, img_hash: 999 },
		contracts.ImageEmbedSpan{ start_pos: 8, num_tokens: 2, img_hash: 888 },
	]
	mr_new_toks, mr_new_spans := anthropic.apply_leave_out_image_eviction_with_start(mr_toks, mr_spans, 1, 0, false)
	assert mr_new_spans.len == 1
	assert mr_new_spans[0].img_hash == 888
	assert mr_new_spans[0].start_pos == 2
	assert mr_new_toks == [u32(5), 6, 201, 202, 13, 7]
}

fn test_mrope_arch_gate_and_stop_tokens() {
	span := [
		contracts.ImageEmbedSpan{ start_pos: 3, num_tokens: 12, grid_t: 1, grid_h: 3, grid_w: 4, img_hash: 1 },
	]
	assert server_http.compute_mrope_pos_delta_for_arch(span, .nemochonk) == 0
	assert server_http.compute_mrope_pos_delta_for_arch(span, .mistral_large4) == 0
	assert server_http.compute_mrope_pos_delta_for_arch(span, .deepseek_v41) == 0
	assert server_http.compute_mrope_pos_delta_for_arch(span, .gemma4) == 0
	assert server_http.compute_mrope_pos_delta_for_arch(span, .qwen4_exp) == -8

	// Fallback stop tokens are [151643, 151645]; explicit model eos_token_id (e.g. Tekken </s> = 2) overrides fallback.
	fb_stops := server_http.resolve_stop_tokens_from_tok_and_eos(none, -1)
	assert fb_stops == [u32(151643), u32(151645)]
	tekken_stops := server_http.resolve_stop_tokens_from_tok_and_eos(none, 2)
	assert tekken_stops == [u32(2)]
	custom_stops := server_http.resolve_stop_tokens_from_tok_and_eos(none, 42)
	assert u32(42) in custom_stops
}

fn test_gbnf_tag_dispatcher_and_effort_mapping() {
	mut st := server_http.JobForwardState{
		has_gbnf:           true
		has_tag_dispatcher: true
		tag_close_tag:      '</tool_call>'
		tag_gbnf_engaged:   false
	}
	st.tag_dispatcher.in_suppressed = true
	assert !server_http.is_gbnf_engaged(&st, true)
	st.tag_dispatcher.in_suppressed = false
	assert !server_http.is_gbnf_engaged(&st, true)
	st.tag_gbnf_engaged = true
	assert server_http.is_gbnf_engaged(&st, true)

	assert infra.map_template_reasoning_effort('low') == 'low'
	assert infra.map_template_reasoning_effort('minimal') == 'low'
	assert infra.map_template_reasoning_effort('medium') == 'medium'
	assert infra.map_template_reasoning_effort('high') == 'high'
	assert infra.map_template_reasoning_effort('max') == 'max'
	assert infra.map_template_reasoning_effort('xhigh') == 'xhigh'
}

fn test_anthropic_media_order_role_validation() {
	// Parent text+image appears alongside tool_result+image in the same user turn.
	// tool_results are emitted before parent text_sb, so markers must be renumbered strictly 0 -> 1.
	raw_json := '{"messages":[{"role":"user","content":[{"type":"text","text":"before "},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"PARENT_IMG"}},{"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"res "},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"TOOL_IMG"}}]}]}]}'
	req_map := infra.decode_json_object(raw_json) or { panic(err) }
	mut nil_sig := &security.AnthropicSigSecretState(unsafe { nil })
	msgs, media, _, _ := anthropic.parse_anthropic_messages_full_with_ttls_in(mut nil_sig, anthropic.AnthropicSigConfig{}, req_map) or { panic(err) }
	assert msgs.len == 2
	assert media.len == 2
	assert msgs[0].role == 'tool'
	assert msgs[0].content.contains('<|esv_media_0|>')
	assert media[0].url.contains('TOOL_IMG')
	assert msgs[1].role == 'user'
	assert msgs[1].content.contains('<|esv_media_1|>')
	assert media[1].url.contains('PARENT_IMG')

	// Assistant role with image must be rejected.
	bad_json := '{"messages":[{"role":"assistant","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"BAD"}}]}]}'
	bad_map := infra.decode_json_object(bad_json) or { panic(err) }
	mut rejected := false
	mut nil_sig_bad := &security.AnthropicSigSecretState(unsafe { nil })
	_ = anthropic.parse_anthropic_messages_full_with_ttls_in(mut nil_sig_bad, anthropic.AnthropicSigConfig{}, bad_map) or {
		rejected = true
		return
	}
	assert rejected
}

fn test_anthropic_stop_reason_and_expanded_counts() {
	assert anthropic.finalize_anthropic_stop_reason('tool_use', 0) == 'end_turn'
	assert anthropic.finalize_anthropic_stop_reason('end_turn', 1) == 'tool_use'
	assert anthropic.finalize_anthropic_stop_reason('max_tokens', 1) == 'max_tokens'
	assert anthropic.finalize_anthropic_stop_reason('stop_sequence', 1) == 'stop_sequence'
	assert anthropic.finalize_anthropic_stop_reason('end_turn', 0) == 'end_turn'

	// Expanded media token counts: Qwen single span (has_start=true -> num_tokens + 2)
	q_spans := [
		contracts.ImageEmbedSpan{ start_pos: 1, num_tokens: 4, img_hash: 10 },
	]
	assert anthropic.compute_media_expanded_token_counts(q_spans, 1, true) == [6]
	// Multi-row Pixtral (has_start=false -> r0(2) + break(1) + r1(2) + v_end(1) = 6)
	p_spans := [
		contracts.ImageEmbedSpan{ start_pos: 0, num_tokens: 2, img_hash: 20 },
		contracts.ImageEmbedSpan{ start_pos: 3, num_tokens: 2, img_hash: 20 },
	]
	assert anthropic.compute_media_expanded_token_counts(p_spans, 1, false) == [6]
}

fn test_shared_thinking_flags() {
	empty := map[string]json2.Any{}
	en_off, _ := infra.resolve_endpoint_thinking_flags(empty, 'false', '')
	assert !en_off
	en_on, _ := infra.resolve_endpoint_thinking_flags(empty, 'true', '')
	assert en_on
	en_auto, _ := infra.resolve_endpoint_thinking_flags(empty, 'auto', '')
	assert en_auto
	en_none, _ := infra.resolve_endpoint_thinking_flags(empty, 'true', 'none')
	assert !en_none
	en_adapt_eff, _ := infra.resolve_endpoint_thinking_flags(empty, 'false', 'adaptive')
	assert en_adapt_eff

	th_adapt := infra.decode_json_object('{"thinking":{"type":"adaptive"}}') or { panic(err) }
	en_th_a, _ := infra.resolve_endpoint_thinking_flags(th_adapt, 'false', 'none')
	assert en_th_a
	th_dis := infra.decode_json_object('{"thinking":{"type":"disabled"}}') or { panic(err) }
	en_th_d, _ := infra.resolve_endpoint_thinking_flags(th_dis, 'true', 'high')
	assert !en_th_d
}

fn test_streamed_tool_args_raw_json_empty_and_backslash() {
	hooks := make_tool_parser_hooks()
	assert infra.count_trailing_backslashes('abc') == 0
	assert infra.count_trailing_backslashes('abc\\') == 1
	assert infra.count_trailing_backslashes('abc\\\\') == 2
	assert infra.count_trailing_backslashes('abc\\\\\\') == 3

	// Odd trailing backslash appends one backslash; even does not double into \\".
	odd_st := infra.StreamedToolArgState{ cur_key: 'p', cur_val: '\x00STREAM', cur_args: 'C:\\' }
	assert infra.closing_tool_args_fragment_with_hooks(hooks, &odd_st, '') == '\\"}'
	even_st := infra.StreamedToolArgState{ cur_key: 'p', cur_val: '\x00STREAM', cur_args: 'C:\\\\' }
	assert infra.closing_tool_args_fragment_with_hooks(hooks, &even_st, '') == '"}'

	// Full streaming sequence: raw int, raw bool, raw array, raw null, empty string "".
	mut st := infra.StreamedToolArgState{}
	mut out := '{'
	out += infra.advance_streamed_tool_arg_with_hooks(hooks, mut st, &parser.ToolCallDelta{
		arg_key:     'count'
		arg_delta:   '42'
		is_raw_json: true
	}, '')
	out += infra.advance_streamed_tool_arg_with_hooks(hooks, mut st, &parser.ToolCallDelta{
		arg_key:     'ok'
		arg_delta:   'true'
		is_raw_json: true
	}, '')
	out += infra.advance_streamed_tool_arg_with_hooks(hooks, mut st, &parser.ToolCallDelta{
		arg_key:     'tags'
		arg_delta:   '["a","b"]'
		is_raw_json: true
	}, '')
	out += infra.advance_streamed_tool_arg_with_hooks(hooks, mut st, &parser.ToolCallDelta{
		arg_key:     'empty_val'
		arg_delta:   'null'
		is_raw_json: true
	}, '')
	out += infra.advance_streamed_tool_arg_with_hooks(hooks, mut st, &parser.ToolCallDelta{
		arg_key:     'note'
		arg_delta:   ''
		is_raw_json: false
	}, '')
	out += infra.closing_tool_args_fragment_with_hooks(hooks, &st, '')
	assert out == '{"count":42,"ok":true,"tags":["a","b"],"empty_val":null,"note":""}'
	_ := json2.decode[json2.Any](out) or { panic('invalid streamed json: ${out} (${err})') }
}

fn test_truncated_stream_fallback_emits_no_tool_calls() {
	tools := [
		tokenizer.ChatTool{
			tool_type: 'function'
			function:  tokenizer.ChatToolFunction{
				name:       'get_weather'
				parameters: '{"type":"object","properties":{"city":{"type":"string"}}}'
			}
		},
	]
	raw_prefix := '[TOOL_CALLS] [{"name":"get_weather","arguments":{"city":"Paris"}}]'
	req_map := {
		'wire_dialect': json2.Any('mistral')
	}

	// Positive control: the prefix parses into one tool call when capture is intact.
	mut oai_ctx := openai.new_openai_protocol_state()
	oai_ctx.cognition_ops = scheduler.build_cognition_protocol_hooks()
	mut control_cap := infra.StreamFallbackCapture{}
	control_cap.append(raw_prefix)
	control := openai.collect_stream_fallback_tool_calls(mut oai_ctx, mut control_cap, tools, 'stop',
		[]tokenizer.ChatMessage{}, req_map, false, true, 'req_ok', '/v1/chat/completions')
	assert control.len == 1
	assert control[0].name == 'get_weather'
	assert control_cap.len() == 0

	// Force truncation with the same valid prefix at the start of the capture.
	mut cap := infra.StreamFallbackCapture{}
	cap.append(raw_prefix)
	fill_chunk := '0123456789abcdef'
	fill_loops := infra.stream_fallback_capture_max_bytes / fill_chunk.len
	for _ in 0 .. fill_loops {
		cap.append(fill_chunk)
	}
	cap.append('x')
	assert cap.truncated
	assert cap.len() == infra.stream_fallback_capture_max_bytes
	truncated := openai.collect_stream_fallback_tool_calls(mut oai_ctx, mut cap, tools, 'stop',
		[]tokenizer.ChatMessage{}, req_map, false, true, 'req_trunc', '/v1/chat/completions')
	assert truncated.len == 0
	assert cap.len() == 0
}

fn test_nonstream_choice_post_processing() {
	tools := [
		tokenizer.ChatTool{
			tool_type: 'function'
			function:  tokenizer.ChatToolFunction{
				name:       'get_temp'
				parameters: '{"type":"object","properties":{"days":{"type":"integer"}}}'
			}
		},
	]
	deltas := [
		parser.StreamDelta{
			tool_call: parser.ParsedToolCall{
				name: 'get_temp'
				args: {
					'days': '7'
				}
			}
		},
	]
	res := openai.process_nonstream_chat_choice(make_tool_parser_hooks(), scheduler.build_cognition_protocol_hooks(), map[string]json2.Any{}, []tokenizer.ChatMessage{},
		tools, deltas, 'stop', 'req1', 1, false, true) or { panic(err) }
	assert res.finish_reason == 'tool_calls'
	assert res.tc_json_list.len == 1
	assert res.tc_json_list[0].contains('call_req1_1_0')
	assert res.tc_json_list[0].contains('\\"days\\":7')
}

fn test_chat_stream_tool_call_delta_dedup_and_parallel() {
	tools := [
		tokenizer.ChatTool{
			tool_type: 'function'
			function:  tokenizer.ChatToolFunction{
				name:       'plan_trip'
				parameters: '{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"ok":{"type":"boolean"},"tags":{"type":"array"}}}'
			}
		},
		tokenizer.ChatTool{
			tool_type: 'function'
			function:  tokenizer.ChatToolFunction{
				name:       'get_weather'
				parameters: '{"type":"object","properties":{"city":{"type":"string"}}}'
			}
		},
	]
	choice_pfx := 'data: {"id":"req1","object":"chat.completion.chunk","choices":[{"index":0,"delta":'

	hooks := make_tool_parser_hooks()
	// Single tool call: is_start -> arg deltas -> is_end -> duplicate d.tool_call
	mut st := openai.ChatStreamToolState{}
	mut tool_idx := 0
	mut evts := []string{}
	d_list, next0 := openai.process_chat_stream_tool_call_delta(hooks, mut st, tool_idx, &parser.ToolCallDelta{
		index:    0
		name:     'plan_trip'
		is_start: true
	}, tools, 'req1', 0, choice_pfx, true, false)
	evts << d_list
	tool_idx = next0
	for td in [
		parser.ToolCallDelta{ index: 0, name: 'plan_trip', arg_key: 'city', arg_delta: 'Paris' },
		parser.ToolCallDelta{ index: 0, name: 'plan_trip', arg_key: 'days', arg_delta: '5', is_raw_json: true },
		parser.ToolCallDelta{ index: 0, name: 'plan_trip', arg_key: 'ok', arg_delta: 'true', is_raw_json: true },
		parser.ToolCallDelta{ index: 0, name: 'plan_trip', arg_key: 'tags', arg_delta: '["art","food"]', is_raw_json: true },
		parser.ToolCallDelta{ index: 0, name: 'plan_trip', is_end: true },
	] {
		more, ni := openai.process_chat_stream_tool_call_delta(hooks, mut st, tool_idx, &td, tools, 'req1', 0, choice_pfx, true, false)
		evts << more
		tool_idx = ni
	}
	dup_evts, next1 := openai.process_chat_stream_tool_call(hooks, mut st, tool_idx, parser.ParsedToolCall{
		name: 'plan_trip'
		args: {
			'city': 'Paris'
			'days': '5'
			'ok':   'true'
			'tags': '["art","food"]'
		}
	}, tools, 'req1', 0, choice_pfx, true, false)
	evts << dup_evts
	tool_idx = next1

	assert tool_idx == 1
	assert dup_evts.len == 0
	mut names := map[int]string{}
	mut args_buf := map[int]string{}
	for evt in evts {
		payload := evt.trim_string_left('data: ').trim_space()
		obj := infra.decode_json_object(payload) or { panic('invalid sse json: ${payload} (${err})') }
		choices := obj['choices'] or { panic('missing choices') }
		c0 := choices.as_array()[0].as_map()
		delta := c0['delta'] or { panic('missing delta') }
		tcs := (delta.as_map()['tool_calls'] or { continue }).as_array()
		for tc_any in tcs {
			tm := tc_any.as_map()
			idx := (tm['index'] or { json2.Any(0) }).int()
			fm := (tm['function'] or { panic('missing function') }).as_map()
			if nm := fm['name'] {
				names[idx] = (names[idx] or { '' }) + nm.str()
			}
			if ag := fm['arguments'] {
				args_buf[idx] = (args_buf[idx] or { '' }) + ag.str()
			}
		}
	}
	assert names.len == 1
	assert names[0] == 'plan_trip'
	parsed_args := infra.decode_json_object(args_buf[0]) or { panic('invalid args json: ${args_buf[0]} (${err})') }
	assert (parsed_args['city'] or { json2.Any('') }).str() == 'Paris'
	assert (parsed_args['days'] or { json2.Any(0) }).int() == 5
	assert (parsed_args['ok'] or { json2.Any(false) }).bool() == true

	// Parallel distinct tool calls: both must emit exactly once (indices 0 and 1).
	mut pst := openai.ChatStreamToolState{}
	mut pidx := 0
	mut pevts := []string{}
	for seq in [
		parser.StreamDelta{ tool_call_delta: parser.ToolCallDelta{ index: 0, name: 'plan_trip', is_start: true } },
		parser.StreamDelta{ tool_call_delta: parser.ToolCallDelta{ index: 0, name: 'plan_trip', arg_key: 'city', arg_delta: 'Rome' } },
		parser.StreamDelta{ tool_call_delta: parser.ToolCallDelta{ index: 0, name: 'plan_trip', is_end: true } },
		parser.StreamDelta{ tool_call: parser.ParsedToolCall{ name: 'plan_trip', args: {
			'city': 'Rome'
		} } },
		parser.StreamDelta{ tool_call_delta: parser.ToolCallDelta{ index: 1, name: 'get_weather', is_start: true } },
		parser.StreamDelta{ tool_call_delta: parser.ToolCallDelta{ index: 1, name: 'get_weather', arg_key: 'city', arg_delta: 'Rome' } },
		parser.StreamDelta{ tool_call_delta: parser.ToolCallDelta{ index: 1, name: 'get_weather', is_end: true } },
		parser.StreamDelta{ tool_call: parser.ParsedToolCall{ name: 'get_weather', args: {
			'city': 'Rome'
		} } },
	] {
		if td := seq.tool_call_delta {
			more, ni := openai.process_chat_stream_tool_call_delta(hooks, mut pst, pidx, &td, tools, 'req2', 0, choice_pfx, true, false)
			pevts << more
			pidx = ni
		}
		if tc := seq.tool_call {
			more, ni := openai.process_chat_stream_tool_call(hooks, mut pst, pidx, tc, tools, 'req2', 0, choice_pfx, true, false)
			pevts << more
			pidx = ni
		}
	}
	assert pidx == 2
	mut pnames := map[int]string{}
	mut pargs := map[int]string{}
	for evt in pevts {
		payload := evt.trim_string_left('data: ').trim_space()
		obj := infra.decode_json_object(payload) or { panic('invalid parallel sse json: ${payload} (${err})') }
		c0 := (obj['choices'] or { panic('missing choices') }).as_array()[0].as_map()
		delta := (c0['delta'] or { panic('missing delta') }).as_map()
		for tc_any in (delta['tool_calls'] or { continue }).as_array() {
			tm := tc_any.as_map()
			idx := (tm['index'] or { json2.Any(0) }).int()
			fm := (tm['function'] or { panic('missing function') }).as_map()
			if nm := fm['name'] {
				pnames[idx] = (pnames[idx] or { '' }) + nm.str()
			}
			if ag := fm['arguments'] {
				pargs[idx] = (pargs[idx] or { '' }) + ag.str()
			}
		}
	}
	assert pnames.len == 2
	assert pnames[0] == 'plan_trip'
	assert pnames[1] == 'get_weather'
	p0 := infra.decode_json_object(pargs[0]) or { panic('invalid parallel args[0]: ${pargs[0]} (${err})') }
	p1 := infra.decode_json_object(pargs[1]) or { panic('invalid parallel args[1]: ${pargs[1]} (${err})') }
	assert (p0['city'] or { json2.Any('') }).str() == 'Rome'
	assert (p1['city'] or { json2.Any('') }).str() == 'Rome'
}

fn test_stop_holdback_flush_feeds_marker_parser() {
	// Stop holdback must release buffered suffix through the marker-aware parser,
	// not by appending raw text to parser.buf. A completed tool call followed by a
	// held stop-prefix exercises both the streaming tool parser and the final flush.
	mut stop_parser := infra.new_bounded_stream_holdback_parser(infra.StreamHoldbackConfig{
		think_start: ''
		think_end:   ''
		tool_start:  ''
		stop_strs:   ['STOP']
	})
	mut tp := parser.new_streaming_tool_parser()
	first := stop_parser.feed('hello <tool_call>{"name":"plan_trip","arguments":{"city":"Paris"}}</tool_call>ST')
	assert !first.stopped
	mut saw_tool_call := false
	mut first_text := ''
	for d in tp.feed(first.content) {
		if _ := d.tool_call {
			saw_tool_call = true
		}
		first_text += d.content
	}
	assert saw_tool_call
	assert first_text == 'hello '
	flushed := stop_parser.flush()
	assert flushed.content == 'ST'
	mut trailing := ''
	mut extra_tool := false
	for d in tp.feed(flushed.content) {
		if _ := d.tool_call {
			extra_tool = true
		}
		trailing += d.content
	}
	assert !extra_tool
	for d in tp.flush() {
		if _ := d.tool_call {
			extra_tool = true
		}
		trailing += d.content
	}
	assert !extra_tool
	assert trailing == 'ST'
}

fn test_chat_stream_tool_call_delta_strips_bled_call_id_and_dedups_close() {
	tools := [
		tokenizer.ChatTool{
			function: tokenizer.ChatToolFunction{
				name:       'inspect_result'
				parameters: '{"type":"object","properties":{}}'
			}
		},
		tokenizer.ChatTool{
			function: tokenizer.ChatToolFunction{
				name:       'analyze_image_region'
				parameters: '{"type":"object","properties":{"region":{"type":"array"}}}'
			}
		},
		tokenizer.ChatTool{
			function: tokenizer.ChatToolFunction{
				name:       'run_diffusion_edit'
				parameters: '{"type":"object","properties":{"prompt":{"type":"string"}}}'
			}
		},
	]
	choice_pfx := 'data: {"id":"req","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":'
	mut st := openai.ChatStreamToolState{}
	mut tool_idx := 0
	mut all_evts := []string{}

	hooks := make_tool_parser_hooks()
	// 1. Bled Tekken v15 tool name in streaming delta repairs on is_start and deduplicates final ParsedToolCall.
	e1, i1 := openai.process_chat_stream_tool_call_delta(hooks, mut st, tool_idx, &parser.ToolCallDelta{
		index:    0
		name:     'inspect_resultorec00000019'
		is_start: true
	}, tools, 'req_bled', 0, choice_pfx, true, false)
	all_evts << e1
	tool_idx = i1
	e2, i2 := openai.process_chat_stream_tool_call_delta(hooks, mut st, tool_idx, &parser.ToolCallDelta{
		index:  0
		name:   'inspect_resultorec00000019'
		is_end: true
	}, tools, 'req_bled', 0, choice_pfx, true, false)
	all_evts << e2
	tool_idx = i2
	// Final ParsedToolCall carrying raw name MUST be deduplicated (zero duplicate emission).
	e3, i3 := openai.process_chat_stream_tool_call(hooks, mut st, tool_idx, parser.ParsedToolCall{
		name: 'inspect_resultorec00000019'
		args: map[string]string{}
	}, tools, 'req_bled', 0, choice_pfx, true, false)
	assert e3.len == 0
	assert i3 == 1
	assert all_evts[0].contains('"name":"inspect_result"')
	assert !all_evts[0].contains('inspect_resultorec00000019')

	// 2. Unknown tool with bled suffix MUST NOT be rewritten to a known tool.
	mut st_unk := openai.ChatStreamToolState{}
	eu, _ := openai.process_chat_stream_tool_call_delta(hooks, mut st_unk, 0, &parser.ToolCallDelta{
		index:    0
		name:     'delete_databaseorec00000019'
		is_start: true
	}, tools, 'req_unk', 0, choice_pfx, true, false)
	assert eu.len == 1
	assert eu[0].contains('"name":"delete_databaseorec00000019"')

	// 3. Live-prod `_yu00000011` / `_yu00000013` streamed delta strips name and populates id.
	mut st_yu := openai.ChatStreamToolState{}
	ey, iy := openai.process_chat_stream_tool_call_delta(hooks, mut st_yu, 0, &parser.ToolCallDelta{
		index:    0
		name:     'run_diffusion_edit_yu00000011'
		is_start: true
	}, tools, 'req_yu', 0, choice_pfx, true, false)
	assert ey.len == 1
	assert iy == 0
	assert ey[0].contains('"name":"run_diffusion_edit"')
	assert ey[0].contains('"id":"yu00000011"')
	assert !ey[0].contains('run_diffusion_edit_yu00000011')

	// 4. finalize_tool_calls_with_repair splits name + populates empty/synthesized id, fails closed on unknown/alpha-only.
	rep_fin, _, any_rep := infra.finalize_tool_calls_with_repair_with_hooks(hooks, [
		parser.ParsedToolCall{
			id:   ''
			name: 'inspect_result_yu00000013'
			args: map[string]string{}
		},
		parser.ParsedToolCall{
			id:   'call_chatcmpl-9_0'
			name: 'run_diffusion_edit_yu00000011'
			args: {
				'prompt': 'fix'
			}
		},
		parser.ParsedToolCall{
			id:   'keep_id'
			name: 'run_diffusion_edit_extra'
			args: map[string]string{}
		},
		parser.ParsedToolCall{
			id:   ''
			name: 'unknown_foo_yu00000011'
			args: map[string]string{}
		},
	], '', 'tool_calls', tools, []string{})
	assert any_rep
	assert rep_fin[0].name == 'inspect_result' && rep_fin[0].id == 'yu00000013'
	assert rep_fin[1].name == 'run_diffusion_edit' && rep_fin[1].id == 'yu00000011'
	assert rep_fin[2].name == 'run_diffusion_edit_extra' && rep_fin[2].id == 'keep_id'
	assert rep_fin[3].name == 'unknown_foo_yu00000011'
}

fn test_gbnf_complete_allows_stop_tokens_without_mutating_cached_mask() {
	g := grammar.parse_gbnf(grammar.json_object_gbnf_src()) or {
		assert false, 'parse json_object_gbnf_src failed: ${err}'
		return
	}
	mut vocab := []string{len: 40, init: 'x'}
	vocab[0] = '{'
	vocab[1] = '}'
	vocab[2] = ' '
	vocab[3] = '</s>'
	vocab[35] = '<|eot|>'
	stop_ids := [u32(3), u32(35)]

	// Incomplete state (after `{`): stop_ids MUST NOT be added.
	st_open := g.advance_byte(g.new_state(), u8(`{`)) or {
		assert false, 'advance `{` failed'
		return
	}
	assert !g.is_complete(st_open)
	open_mask := g.build_allowed_bitmask(st_open, vocab)
	assert (open_mask[0] & (u32(1) << 3)) == 0
	assert (open_mask[1] & (u32(1) << (35 & 31))) == 0
	open_out := server_http.allow_stop_tokens_if_gbnf_complete(open_mask, &g, st_open, stop_ids, vocab.len)
	assert (open_out[0] & (u32(1) << 3)) == 0
	assert (open_out[1] & (u32(1) << (35 & 31))) == 0

	// Complete state (after `{}`): trailing `ws` allows `' '` and blocks `</s>`,
	// so helper must clone and enable stop_ids without mutating the cached mask.
	st_done := g.advance_byte(st_open, u8(`}`)) or {
		assert false, 'advance `}` failed'
		return
	}
	assert g.is_complete(st_done)
	gsig := grammar.gbnf_grammar_signature(&g)
	trie := grammar.new_tokenizer_prefix_tree(vocab)
	cached_mask := grammar.compile_gbnf_mask_words_cached(&g, st_done, &trie, vocab, gsig,
		u64(0x41424344))
	assert cached_mask.len == 2
	assert (cached_mask[0] & (u32(1) << 2)) != 0
	assert (cached_mask[0] & (u32(1) << 3)) == 0
	assert (cached_mask[1] & (u32(1) << (35 & 31))) == 0

	out_mask := server_http.allow_stop_tokens_if_gbnf_complete(cached_mask, &g, st_done, stop_ids, vocab.len)
	// Returned mask allows both original whitespace bit and stop_ids across words 0 and 1.
	assert (out_mask[0] & (u32(1) << 2)) != 0
	assert (out_mask[0] & (u32(1) << 3)) != 0
	assert (out_mask[1] & (u32(1) << (35 & 31))) != 0
	// Original cached slice (and subsequent cache lookup) must remain unmutated.
	assert (cached_mask[0] & (u32(1) << 3)) == 0
	assert (cached_mask[1] & (u32(1) << (35 & 31))) == 0
	cached_again := grammar.compile_gbnf_mask_words_cached(&g, st_done, &trie, vocab, gsig,
		u64(0x41424344))
	assert (cached_again[0] & (u32(1) << 3)) == 0
	assert (cached_again[1] & (u32(1) << (35 & 31))) == 0

	// Out-of-bounds stop IDs and short mask / empty inputs must not panic or corrupt bits.
	oob_stops := [u32(3), u32(40), u32(0xffffffff)]
	short_mask := [u32(0x4)]
	short_out := server_http.allow_stop_tokens_if_gbnf_complete(short_mask, &g, st_done, oob_stops, 64)
	assert short_out.len == 1
	assert short_out[0] == (u32(0x4) | (u32(1) << 3))
	assert short_mask[0] == u32(0x4)
	assert server_http.allow_stop_tokens_if_gbnf_complete([]u32{}, &g, st_done, stop_ids, vocab.len).len == 0
	assert server_http.allow_stop_tokens_if_gbnf_complete(short_mask, &g, st_done, []u32{}, vocab.len)[0] == u32(0x4)
	assert server_http.allow_stop_tokens_if_gbnf_complete(short_mask, &g, st_done, stop_ids, 0)[0] == u32(0x4)
	assert server_http.allow_stop_tokens_if_gbnf_complete(short_mask, unsafe { nil }, st_done, stop_ids,
		vocab.len)[0] == u32(0x4)

	// Tag-scoped grammars awaiting a closing tag must not allow EOS or mark completion.
	plain_st := server_http.JobForwardState{
		has_gbnf: true
	}
	assert server_http.gbnf_should_allow_stop_on_complete(&plain_st)
	tag_open_st := server_http.JobForwardState{
		has_gbnf:         true
		tag_gbnf_engaged: true
		tag_close_tag:    '</tool_call>'
	}
	assert !server_http.gbnf_should_allow_stop_on_complete(&tag_open_st)
	tag_closed_st := server_http.JobForwardState{
		has_gbnf:         true
		tag_gbnf_engaged: false
		tag_close_tag:    '</tool_call>'
	}
	assert server_http.gbnf_should_allow_stop_on_complete(&tag_closed_st)
	tag_empty_close_st := server_http.JobForwardState{
		has_gbnf:         true
		tag_gbnf_engaged: true
		tag_close_tag:    ''
	}
	assert server_http.gbnf_should_allow_stop_on_complete(&tag_empty_close_st)
}
