// Scope: Server-tool execution helpers, non-streaming/streaming follow-up loops, and delta collection.
// Targets: src/server/server_tools_exec.v (followup_round_extras, appended_json_to_chat_msgs,
//   maybe_run_chat/responses/anthropic_server_tools, stream_chat/responses/anthropic_server_tool_followup).
// Invariants: round-0 preservation, empty-reasoning suppression, override_prompt_ids clearing, and wire role fidelity.
module integration

import cognition.parser
import cognition.policy
import config
import kv.core
import net
import server.http as srv_http
import server.infra
import server.protocols.anthropic
import server.protocols.openai
import server.web_tools
import strings
import tokenizer
import x.json2

fn new_exec_test_handler(chunks []string) (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name:          'test-exec-model'
		server_tools_enabled: true
	})
	mut pt := core.new_page_table(32, 256, true, true)
	reply_chunks := chunks.clone()
	infer := srv_http.InferenceHook(fn [reply_chunks] (_prompt_tokens []u32, _params policy.SamplerParams, _loop_dec policy.LoopDecision) srv_http.InferenceResult {
		return srv_http.InferenceResult{
			chunks:            reply_chunks
			completion_tokens: reply_chunks.len
			finish_reason:     'stop'
		}
	})
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		infer_fn: infer
	})
	return cs, h
}

fn new_loopback_tcp_pair() !(net.TcpConn, net.TcpConn) {
	mut ln := net.listen_tcp(.ip, '127.0.0.1:0')!
	defer {
		ln.close() or {}
	}
	port := ln.addr()!.port()!
	mut client := net.dial_tcp('127.0.0.1:${port}')!
	mut server_conn := ln.accept()!
	return *server_conn, *client
}

fn test_exec_helpers_and_appended_json_to_chat_msgs() {
	// followup_round_extras clears override_prompt_ids and preserves/falls back request_id.
	base_ex := infra.RequestForwardExtras{
		override_prompt_ids: [u32(10), 20]
		request_id:          'req-abc'
	}
	r_ex := web_tools.followup_round_extras(&base_ex, 'req-fb')
	assert r_ex.override_prompt_ids.len == 0
	assert r_ex.request_id == 'req-abc'

	empty_ex := infra.RequestForwardExtras{
		override_prompt_ids: [u32(7)]
	}
	assert web_tools.followup_round_extras(&empty_ex, 'req-fb').request_id == 'req-fb'

	// all_parsed_are_server_tools
	assert !web_tools.all_parsed_are_server_tools([]parser.ParsedToolCall{})
	assert web_tools.all_parsed_are_server_tools([
		parser.ParsedToolCall{
			name: 'get_current_datetime'
			args: map[string]string{}
		},
	])
	assert !web_tools.all_parsed_are_server_tools([
		parser.ParsedToolCall{
			name: 'get_current_datetime'
			args: map[string]string{}
		},
		parser.ParsedToolCall{
			name: 'client_bash'
			args: map[string]string{}
		},
	])

	// appended_json_to_chat_msgs converts assistant + tool + function_call + tool_result accurately.
	base_msgs := [
		tokenizer.ChatMessage{
			role:    'user'
			content: 'What time is it?'
		},
	]
	mut fn_obj := map[string]json2.Any{}
	fn_obj['name'] = json2.Any('get_current_datetime')
	fn_obj['arguments'] = json2.Any('{}')
	mut tc_obj := map[string]json2.Any{}
	tc_obj['id'] = json2.Any('call_1')
	tc_obj['type'] = json2.Any('function')
	tc_obj['function'] = json2.Any(fn_obj)
	mut asst_m := map[string]json2.Any{}
	asst_m['role'] = json2.Any('assistant')
	asst_m['content'] = json2.Any('Checking date')
	asst_m['tool_calls'] = json2.Any([json2.Any(tc_obj)])

	mut tool_m := map[string]json2.Any{}
	tool_m['role'] = json2.Any('tool')
	tool_m['name'] = json2.Any('get_current_datetime')
	tool_m['tool_call_id'] = json2.Any('call_1')
	tool_m['content'] = json2.Any('{"success":true}')

	mut fc_m := map[string]json2.Any{}
	fc_m['type'] = json2.Any('function_call')
	fc_m['call_id'] = json2.Any('fc_2')
	fc_m['name'] = json2.Any('get_current_datetime')
	fc_m['arguments'] = json2.Any('{}')

	mut fco_m := map[string]json2.Any{}
	fco_m['type'] = json2.Any('function_call_output')
	fco_m['call_id'] = json2.Any('fc_2')
	fco_m['output'] = json2.Any('{"utc":"2026-12-24"}')

	converted := web_tools.appended_json_to_chat_msgs(base_msgs, [asst_m, tool_m, fc_m, fco_m])
	assert converted.len == 5
	assert converted[1].role == 'assistant'
	assert converted[1].content == 'Checking date'
	assert converted[1].tool_calls.len == 1
	assert converted[1].tool_calls[0].id == 'call_1'
	assert converted[1].tool_calls[0].name == 'get_current_datetime'
	assert converted[2].role == 'tool'
	assert converted[2].tool_call_id == 'call_1'
	assert converted[2].content == '{"success":true}'
	assert converted[3].role == 'assistant'
	assert converted[3].tool_calls.len == 1
	assert converted[3].tool_calls[0].id == 'fc_2'
	assert converted[4].role == 'tool'
	assert converted[4].tool_call_id == 'fc_2'
	assert converted[4].content == '{"utc":"2026-12-24"}'

	// collect_round_deltas
	c_txt, r_txt, tcs := web_tools.collect_round_deltas([
		parser.StreamDelta{
			reasoning: 'plan '
		},
		parser.StreamDelta{
			content: 'ans'
		},
		parser.StreamDelta{
			tool_call: parser.ParsedToolCall{
				name: 'get_current_datetime'
				args: map[string]string{}
			}
		},
	])
	assert c_txt == 'ans'
	assert r_txt == 'plan '
	assert tcs.len == 1
}

fn test_maybe_run_responses_chat_and_anthropic_server_tools() {
	_, mut h := new_exec_test_handler(['Followup final answer'])
	h.bind_handler_callbacks()
	msgs := [
		tokenizer.ChatMessage{
			role:    'user'
			content: 'What is the current UTC date?'
		},
	]
	params := policy.SamplerParams{
		temperature: 0.0
		max_tokens:  32
	}
	loop_dec := policy.LoopDecision{
		enable_thinking: false
		passes:          1
	}
	prep := openai.PreparedResponsesRequest{
		msgs:           msgs
		params:         params
		loop_dec:       loop_dec
		enable_think:   false
		preserve_think: false
		fwd_extras:     infra.RequestForwardExtras{
			override_prompt_ids: [u32(1), 2, 3]
			request_id:          'resp-test-1'
		}
	}

	// Responses non-streaming server tool loop: kills `if round == 0` -> `if false`.
	mut resp_tcs := [
		parser.ParsedToolCall{
			name: 'get_current_datetime'
			args: map[string]string{}
		},
	]
	r_text, _, r_fr, r_pt, r_ct := h.web_tools_st.maybe_run_responses_server_tools(&prep, 'resp-1',
		'', '', mut resp_tcs, 'tool_calls', 10, 5)
	assert r_text == 'Followup final answer', 'expected followup answer, got: ${r_text}'
	assert r_fr == 'stop'
	assert r_pt > 10
	assert r_ct > 5
	assert resp_tcs.len == 0

	// Chat non-streaming server tool loop
	mut chat_tcs := [
		parser.ParsedToolCall{
			name: 'get_current_datetime'
			args: map[string]string{}
		},
	]
	mut tc_json_list := ['{"id":"call_0"}']
	fwd := infra.RequestForwardExtras{
		override_prompt_ids: [u32(9)]
		request_id:          'chat-test-1'
	}
	c_text, _, c_fr, c_pt, c_ct := h.web_tools_st.maybe_run_chat_server_tools(msgs, []tokenizer.ChatTool{},
		false, false, '', &params, loop_dec, false, '', '', &fwd, 'chat-1', '', '', mut
		chat_tcs, mut tc_json_list, 'tool_calls', 12, 4)
	assert c_text == 'Followup final answer'
	assert c_fr == 'stop'
	assert c_pt > 12
	assert c_ct > 4
	assert chat_tcs.len == 0
	assert tc_json_list.len == 0

	// Anthropic non-streaming server tool loop
	mut anth_tcs := [
		parser.ParsedToolCall{
			name: 'get_current_datetime'
			args: map[string]string{}
		},
	]
	a_text, _, a_sr, a_pt, a_ct := h.web_tools_st.maybe_run_anthropic_server_tools(msgs, []tokenizer.ChatTool{},
		false, &params, loop_dec, '', '', &fwd, 'msg-1', '', '', mut anth_tcs, 'tool_use',
		11, 3)
	assert a_text == 'Followup final answer'
	assert a_sr == 'end_turn'
	assert a_pt > 11
	assert a_ct > 3
	assert anth_tcs.len == 0
}

fn test_stream_chat_server_tool_followup_suppresses_empty_reasoning() {
	_, mut h := new_exec_test_handler(['Streamed final answer'])
	h.bind_handler_callbacks()
	mut srv_conn, mut cli_conn := new_loopback_tcp_pair() or { panic(err) }
	defer {
		cli_conn.close() or {}
	}
	mut emit := infra.SseEmitState{
		write_ok: true
	}
	msgs := [
		tokenizer.ChatMessage{
			role:    'user'
			content: 'Current datetime please'
		},
	]
	params := policy.SamplerParams{
		temperature: 0.0
		max_tokens:  32
	}
	loop_dec := policy.LoopDecision{
		enable_thinking: false
		passes:          1
	}
	extras := infra.RequestForwardExtras{
		override_prompt_ids: [u32(1), 2]
		request_id:          'stream-chat-1'
	}
	init_tcs := [
		parser.ParsedToolCall{
			name: 'get_current_datetime'
			args: map[string]string{}
		},
	]
	choice_pfx := 'data: {"id":"chatcmpl-test","choices":[{"index":0,"delta":'
	fr, pt, ct, _, _ := h.web_tools_st.stream_chat_server_tool_followup(mut srv_conn, mut emit, choice_pfx,
		msgs, []tokenizer.ChatTool{}, false, false, '', &params, loop_dec, false, '', '',
		&extras, 'stream-chat-1', init_tcs, 8, 2, 0, 0)
	srv_conn.close() or {}

	mut sb := strings.new_builder(512)
	mut buf := []u8{len: 4096}
	for {
		n := cli_conn.read(mut buf) or { break }
		if n <= 0 {
			break
		}
		sb.write_string(buf[..n].bytestr())
	}
	sse_out := sb.str()
	assert emit.write_ok
	assert fr == 'stop'
	assert pt > 8
	assert ct > 2
	assert sse_out.contains('get_current_datetime')
	assert sse_out.contains('Streamed final answer')
	// Kills `if d.reasoning.len > 0` -> `>= 0` (must NOT emit empty reasoning_content chunks).
	assert !sse_out.contains('"reasoning_content"'), 'unexpected reasoning_content emitted: ${sse_out}'
}

fn test_stream_responses_server_tool_followup_and_guards() {
	_, mut h := new_exec_test_handler(['<think>plan 1 ', 'plan 2</think>', 'Responses streamed answer'])
	h.bind_handler_callbacks()
	msgs := [
		tokenizer.ChatMessage{
			role:    'user'
			content: 'Tell me the UTC date'
		},
	]
	params := policy.SamplerParams{
		temperature: 0.0
		max_tokens:  32
	}
	loop_dec := policy.LoopDecision{
		enable_thinking: true
		passes:          1
	}
	prep := openai.PreparedResponsesRequest{
		msgs:           msgs
		params:         params
		loop_dec:       loop_dec
		enable_think:   true
		preserve_think: false
		fwd_extras:     infra.RequestForwardExtras{
			override_prompt_ids: [u32(1), 2]
			request_id:          'resp-stream-1'
		}
	}

	// Guard check: empty or non-server tool calls break immediately (kills line 492 || -> && and == -> !=).
	mut st_skip := openai.ResponsesStreamState{
		write_ok: true
	}
	mut skip_events := []string{}
	mut skip_events_ptr := &skip_events
	send_skip := fn [mut skip_events_ptr] (ev string, data string) bool {
		skip_events_ptr << '${ev}:${data}'
		return true
	}
	fr_empty, pt_empty, ct_empty := h.web_tools_st.stream_responses_server_tool_followup(&prep, 'resp-empty',
		send_skip, mut st_skip, []parser.ParsedToolCall{}, 7, 3)
	assert fr_empty == 'stop' && pt_empty == 7 && ct_empty == 3 && skip_events.len == 0

	fr_cli, pt_cli, ct_cli := h.web_tools_st.stream_responses_server_tool_followup(&prep, 'resp-cli',
		send_skip, mut st_skip, [
		parser.ParsedToolCall{
			name: 'client_tool'
			args: map[string]string{}
		},
	], 7, 3)
	assert fr_cli == 'stop' && pt_cli == 7 && ct_cli == 3 && skip_events.len == 0

	// Live streaming follow-up with reasoning + content (kills line 581 > -> >= and false).
	mut st := openai.ResponsesStreamState{
		write_ok: true
	}
	mut events := []string{}
	mut events_ptr := &events
	send_ev := fn [mut events_ptr] (ev string, data string) bool {
		events_ptr << '${ev}:${data}'
		return true
	}
	fr, pt, ct := h.web_tools_st.stream_responses_server_tool_followup(&prep, 'resp-stream-1', send_ev, mut
		st, [
		parser.ParsedToolCall{
			name: 'get_current_datetime'
			args: map[string]string{}
		},
	], 9, 4)
	assert fr == 'stop'
	assert pt > 9
	assert ct > 4
	reasoning_out := st.reasoning_sb.str()
	text_out := st.text_sb.str()
	assert reasoning_out.contains('plan 1 ')
	assert reasoning_out.contains('plan 2')
	assert text_out.contains('Responses streamed answer')
	// Kills line 581 `if d.content.len > 0` -> `>= 0` (must NOT close reasoning or open extra message on empty content).
	reasoning_added := events.filter(it.starts_with('response.output_item.added:')
		&& it.contains('"type":"reasoning"')).len
	message_added := events.filter(it.starts_with('response.output_item.added:')
		&& it.contains('"type":"message"')).len
	assert reasoning_added == 1, 'expected 1 reasoning item added, got ${reasoning_added}: ${events}'
	assert message_added == 2, 'expected 2 message items added (notice + final), got ${message_added}: ${events}'
}

fn test_stream_anthropic_server_tool_followup_thinking_blocks() {
	_, mut h := new_exec_test_handler(['<think>step 1 ', 'step 2</think>', 'Anthropic final answer'])
	h.bind_handler_callbacks()
	mut srv_conn, mut cli_conn := new_loopback_tcp_pair() or { panic(err) }
	defer {
		cli_conn.close() or {}
	}
	mut emit := infra.SseEmitState{
		write_ok: true
	}
	msgs := [
		tokenizer.ChatMessage{
			role:    'user'
			content: 'Current datetime please'
		},
	]
	params := policy.SamplerParams{
		temperature: 0.0
		max_tokens:  32
	}
	loop_dec := policy.LoopDecision{
		enable_thinking: true
		passes:          1
	}
	extras := infra.RequestForwardExtras{
		override_prompt_ids: [u32(5)]
		request_id:          'anth-stream-1'
	}
	init_tcs := [
		parser.ParsedToolCall{
			name: 'get_current_datetime'
			args: map[string]string{}
		},
	]
	sr, ct := h.web_tools_st.stream_anthropic_server_tool_followup(mut srv_conn, mut emit, 'msg_test_1',
		msgs, []tokenizer.ChatTool{}, true, &params, loop_dec, '', '', &extras, init_tcs, 6)
	srv_conn.close() or {}

	mut sb := strings.new_builder(512)
	mut buf := []u8{len: 4096}
	for {
		n := cli_conn.read(mut buf) or { break }
		if n <= 0 {
			break
		}
		sb.write_string(buf[..n].bytestr())
	}
	sse_out := sb.str()
	assert emit.write_ok
	assert sr == 'end_turn'
	assert ct > 6
	// Kills line 726 `if emit.blk_type != 'thinking'` -> `==` (must open exactly 1 thinking block).
	assert sse_out.count('"type":"thinking"') == 1, 'expected exactly 1 thinking block: ${sse_out}'
	assert sse_out.contains('step 1 ')
	assert sse_out.contains('step 2')
	assert sse_out.contains('Anthropic final answer')
	sec := anthropic.anthropic_sig_secret(mut h.anthropic_st.sig_state, h.anthropic_st.sig_cfg) or { panic(err) }
	served := h.cfg_store.snapshot().served_name
	expected_sig := anthropic.anthropic_thinking_signature_model('msg_test_1', served, 'step 1 step 2', sec) or {
		panic(err)
	}
	default_sig := anthropic.anthropic_thinking_signature_model('msg_test_1', 'default', 'step 1 step 2', sec) or {
		panic(err)
	}
	assert sse_out.contains('"signature":"${expected_sig}"'), 'followup signature must bind served model_name'
	assert !sse_out.contains('"signature":"${default_sig}"'), 'followup signature must not use default model'
}
