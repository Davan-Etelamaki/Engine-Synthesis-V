// Scope: Anthropic /v1/messages SSE streaming state-machine and StreamDelta.error_code tests.
// Targets: anthropic_messages.v (handle_anthropic_messages, stream_anthropic_messages_map,
//   emit_anthropic_stream_delta_with_sig) suppressed/back-to-back tools and strict error_code allowlist.
// Invariants: buffered thinking/text events are never dropped on suppressed tool calls,
//   back-to-back td.is_start closes prior calls cleanly, and only allowlisted error codes emit (H154/Rule 43).
module integration

import json2
import net
import strings
import time
import tokenizer
import cognition.parser
import config
import contracts
import net.http
import scheduler
import server.infra
import server.protocols.anthropic
import server.security
import server.web_tools

fn make_anth_tool_parser_hooks() infra.ToolParserHooks {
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

fn anth_loopback_pair() (&net.TcpListener, &net.TcpConn, &net.TcpConn) {
	mut listener := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	addr := listener.addr() or { panic(err) }
	mut cli := net.dial_tcp(addr.str()) or { panic(err) }
	cli.set_read_timeout(3 * time.second)
	mut srv := listener.accept() or { panic(err) }
	return listener, cli, srv
}

fn anth_read_all(mut cli net.TcpConn) string {
	mut out := []u8{}
	mut buf := []u8{len: 4096}
	for {
		n := cli.read(mut buf) or { break }
		if n <= 0 {
			break
		}
		out << buf[..n]
	}
	return out.bytestr()
}

fn anth_sample_tools() []tokenizer.ChatTool {
	return [
		tokenizer.ChatTool{
			function: tokenizer.ChatToolFunction{
				name:        'get_weather'
				description: 'Get weather'
				parameters:  '{"type":"object","properties":{"city":{"type":"string"}}}'
			}
		},
		tokenizer.ChatTool{
			function: tokenizer.ChatToolFunction{
				name:        'get_time'
				description: 'Get time'
				parameters:  '{"type":"object","properties":{"tz":{"type":"string"}}}'
			}
		},
	]
}

fn test_anthropic_sse_suppressed_tool_call_flushes_buffered_thinking_and_text() {
	tools := anth_sample_tools()

	// Case A: anth_tc_none == true with reasoning + content + suppressed tool_call in same delta.
	{
		mut listener, mut cli, mut srv := anth_loopback_pair()
		defer {
			cli.close() or {}
			listener.close() or {}
		}
		mut emit := &infra.SseEmitState{
			headers_sent: true
		}
		mut srv_buf := &web_tools.StreamServerToolBuf{}
		mut tc_st := &anthropic.AnthropicToolStreamState{}
		mut stream_content := &infra.StreamFallbackCapture{}
		mut sig_st := security.AnthropicSigSecretState{}
		sig_cfg := anthropic.AnthropicSigConfig{}
		req_id_st := &infra.RequestIdStateBox{}

		d1 := parser.StreamDelta{
			reasoning: 'step one reasoning'
			content:   'visible answer'
			tool_call: parser.ParsedToolCall{
				name: 'get_weather'
				args: {
					'city': 'NYC'
				}
			}
		}
		ok1 := anthropic.emit_anthropic_stream_delta_with_sig(make_anth_tool_parser_hooks(), d1, mut emit, mut srv, mut srv_buf, mut tc_st,
			mut stream_content, false, 'msg_tc_none', 'test-model', true, true, tools, false, mut sig_st, sig_cfg, req_id_st)
		assert ok1 && emit.write_ok
		assert emit.blk_type == 'text'
		assert emit.blk_idx == 1
		assert emit.tool_idx == 0

		// Subsequent text delta must stay synchronized on index 1 without duplicate content_block_start.
		d2 := parser.StreamDelta{
			content: ' continued'
		}
		ok2 := anthropic.emit_anthropic_stream_delta_with_sig(make_anth_tool_parser_hooks(), d2, mut emit, mut srv, mut srv_buf, mut tc_st,
			mut stream_content, false, 'msg_tc_none', 'test-model', true, true, tools, false, mut sig_st, sig_cfg, req_id_st)
		assert ok2 && emit.write_ok
		srv.close() or {}

		wire := anth_read_all(mut cli)
		assert wire.contains('"type":"thinking","thinking":""'), 'missing thinking block start: ${wire}'
		assert wire.contains('"thinking_delta","thinking":"step one reasoning"'), 'missing thinking delta: ${wire}'
		assert wire.contains('"type":"signature_delta"'), 'missing signature_delta before text: ${wire}'
		sec := anthropic.anthropic_sig_secret(mut sig_st, sig_cfg) or { panic(err) }
		expected_sig := anthropic.anthropic_thinking_signature_model('msg_tc_none', 'test-model',
			'step one reasoning', sec) or { panic(err) }
		default_sig := anthropic.anthropic_thinking_signature_model('msg_tc_none', 'default',
			'step one reasoning', sec) or { panic(err) }
		assert wire.contains('"signature":"${expected_sig}"'), 'SSE signature must bind real model_name'
		assert !wire.contains('"signature":"${default_sig}"'), 'SSE signature must not use default model'
		assert wire.contains('"type":"content_block_stop","index":0'), 'missing thinking stop index 0: ${wire}'
		assert wire.contains('"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}'), 'missing text start index 1: ${wire}'
		assert wire.contains('"text_delta","text":"visible answer"'), 'missing flushed text delta: ${wire}'
		assert wire.contains('"text_delta","text":" continued"'), 'missing follow-up text delta: ${wire}'
		assert !wire.contains('"type":"tool_use"'), 'suppressed tool_call must not emit tool_use: ${wire}'
	}

	// Case B: !allow_parallel_tools && emit.tool_idx >= 1 with buffered text + suppressed second tool_call.
	{
		mut listener, mut cli, mut srv := anth_loopback_pair()
		defer {
			cli.close() or {}
			listener.close() or {}
		}
		mut emit := &infra.SseEmitState{
			headers_sent: true
			blk_idx:      1
			tool_idx:     1
		}
		mut srv_buf := &web_tools.StreamServerToolBuf{}
		mut tc_st := &anthropic.AnthropicToolStreamState{}
		mut stream_content := &infra.StreamFallbackCapture{}

		d := parser.StreamDelta{
			content:   'after first tool'
			tool_call: parser.ParsedToolCall{
				name: 'get_time'
				args: {
					'tz': 'UTC'
				}
			}
		}
		mut sig_st_b := security.AnthropicSigSecretState{}
		sig_cfg_b := anthropic.AnthropicSigConfig{}
		req_id_st_b := infra.new_request_id_state_box()
		ok := anthropic.emit_anthropic_stream_delta_with_sig(make_anth_tool_parser_hooks(), d, mut emit, mut srv, mut srv_buf, mut tc_st,
			mut stream_content, false, 'msg_no_par', 'test-model', false, false, tools, false, mut sig_st_b, sig_cfg_b, req_id_st_b)
		assert ok && emit.write_ok
		assert emit.blk_type == 'text'
		assert emit.blk_idx == 1
		assert emit.tool_idx == 1
		srv.close() or {}

		wire := anth_read_all(mut cli)
		assert wire.contains('"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}'), 'missing text start: ${wire}'
		assert wire.contains('"text_delta","text":"after first tool"'), 'missing buffered text flush: ${wire}'
		assert !wire.contains('"type":"tool_use"'), 'second tool_call must be suppressed: ${wire}'
	}
}

fn collect_tool_json_by_index(wire string) map[int]string {
	mut acc := map[int]strings.Builder{}
	for line in wire.split('\n') {
		if !line.starts_with('data: ') {
			continue
		}
		payload := line[6..].trim_space()
		obj := infra.decode_json_object(payload) or { continue }
		if (obj['type'] or { json2.Any('') }).str() != 'content_block_delta' {
			continue
		}
		idx := (obj['index'] or { json2.Any(-1) }).int()
		delta_any := obj['delta'] or { continue }
		if delta_any is map[string]json2.Any {
			if (delta_any['type'] or { json2.Any('') }).str() == 'input_json_delta' {
				pj := (delta_any['partial_json'] or { json2.Any('') }).str()
				if idx !in acc {
					acc[idx] = strings.new_builder(64)
				}
				acc[idx].write_string(pj)
			}
		}
	}
	mut out := map[int]string{}
	for k, mut sb in acc {
		out[k] = sb.str()
	}
	return out
}

fn test_anthropic_sse_back_to_back_streamed_tool_calls_without_is_end() {
	tools := anth_sample_tools()

	// Case A: allow_parallel_tools == true — second td.is_start arrives while first tool call is still live.
	{
		mut listener, mut cli, mut srv := anth_loopback_pair()
		defer {
			cli.close() or {}
			listener.close() or {}
		}
		mut emit := &infra.SseEmitState{
			headers_sent: true
		}
		mut srv_buf := &web_tools.StreamServerToolBuf{}
		mut tc_st := &anthropic.AnthropicToolStreamState{}
		mut stream_content := &infra.StreamFallbackCapture{}

		d1 := parser.StreamDelta{
			tool_call_delta: parser.ToolCallDelta{
				is_start:  true
				name:      'get_weather'
				arg_key:   'city'
				arg_delta: 'NYC'
				is_end:    false
			}
		}
		d2 := parser.StreamDelta{
			tool_call_delta: parser.ToolCallDelta{
				is_start:  true
				name:      'get_time'
				arg_key:   'tz'
				arg_delta: 'UTC'
				is_end:    true
			}
		}
		mut sig_st_p := security.AnthropicSigSecretState{}
		sig_cfg_p := anthropic.AnthropicSigConfig{}
		req_id_st_p := infra.new_request_id_state_box()
		assert anthropic.emit_anthropic_stream_delta_with_sig(make_anth_tool_parser_hooks(), d1, mut emit, mut srv, mut srv_buf, mut tc_st,
			mut stream_content, false, 'msg_par', 'test-model', true, false, tools, false, mut sig_st_p, sig_cfg_p, req_id_st_p)
		assert tc_st.tc_live && tc_st.tc_name == 'get_weather'
		assert anthropic.emit_anthropic_stream_delta_with_sig(make_anth_tool_parser_hooks(), d2, mut emit, mut srv, mut srv_buf, mut tc_st,
			mut stream_content, false, 'msg_par', 'test-model', true, false, tools, false, mut sig_st_p, sig_cfg_p, req_id_st_p)
		assert !tc_st.tc_live
		assert emit.blk_idx == 2
		assert emit.tool_idx == 2
		srv.close() or {}

		wire := anth_read_all(mut cli)
		assert wire.contains('"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_msg_par_0","name":"get_weather","input":{}}')
		assert wire.contains('"type":"content_block_stop","index":0')
		assert wire.contains('"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_msg_par_1","name":"get_time","input":{}}')
		assert wire.contains('"type":"content_block_stop","index":1')

		by_idx := collect_tool_json_by_index(wire)
		j0 := infra.decode_json_object(by_idx[0]) or {
			assert false, 'tool 0 JSON invalid: ${by_idx[0]}'
			return
		}
		j1 := infra.decode_json_object(by_idx[1]) or {
			assert false, 'tool 1 JSON invalid: ${by_idx[1]}'
			return
		}
		assert (j0['city'] or { json2.Any('') }).str() == 'NYC'
		assert 'tz' !in j0
		assert (j1['tz'] or { json2.Any('') }).str() == 'UTC'
		assert 'city' !in j1
	}

	// Case B: allow_parallel_tools == false — second td.is_start closes tool 0 cleanly and suppresses tool 1.
	{
		mut listener, mut cli, mut srv := anth_loopback_pair()
		defer {
			cli.close() or {}
			listener.close() or {}
		}
		mut emit := &infra.SseEmitState{
			headers_sent: true
		}
		mut srv_buf := &web_tools.StreamServerToolBuf{}
		mut tc_st := &anthropic.AnthropicToolStreamState{}
		mut stream_content := &infra.StreamFallbackCapture{}

		d1 := parser.StreamDelta{
			tool_call_delta: parser.ToolCallDelta{
				is_start:  true
				name:      'get_weather'
				arg_key:   'city'
				arg_delta: 'NYC'
				is_end:    false
			}
		}
		d2 := parser.StreamDelta{
			tool_call_delta: parser.ToolCallDelta{
				is_start:  true
				name:      'get_time'
				arg_key:   'tz'
				arg_delta: 'UTC'
				is_end:    true
			}
		}
		mut sig_st_s := security.AnthropicSigSecretState{}
		sig_cfg_s := anthropic.AnthropicSigConfig{}
		req_id_st_s := infra.new_request_id_state_box()
		assert anthropic.emit_anthropic_stream_delta_with_sig(make_anth_tool_parser_hooks(), d1, mut emit, mut srv, mut srv_buf, mut tc_st,
			mut stream_content, false, 'msg_seq', 'test-model', false, false, tools, false, mut sig_st_s, sig_cfg_s, req_id_st_s)
		assert anthropic.emit_anthropic_stream_delta_with_sig(make_anth_tool_parser_hooks(), d2, mut emit, mut srv, mut srv_buf, mut tc_st,
			mut stream_content, false, 'msg_seq', 'test-model', false, false, tools, false, mut sig_st_s, sig_cfg_s, req_id_st_s)
		assert !tc_st.tc_live
		assert emit.blk_idx == 1
		assert emit.tool_idx == 1
		srv.close() or {}

		wire := anth_read_all(mut cli)
		assert wire.contains('"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_msg_seq_0","name":"get_weather","input":{}}')
		assert wire.contains('"type":"content_block_stop","index":0')
		assert !wire.contains('get_time'), 'second tool must be suppressed when allow_parallel_tools=false: ${wire}'
		assert !wire.contains('UTC'), 'second tool args must not leak into first tool: ${wire}'

		by_idx := collect_tool_json_by_index(wire)
		j0 := infra.decode_json_object(by_idx[0]) or {
			assert false, 'tool 0 JSON invalid: ${by_idx[0]}'
			return
		}
		assert (j0['city'] or { json2.Any('') }).str() == 'NYC'
		assert 1 !in by_idx
	}
}

fn test_l24b_anthropic_signatures_effort_stop_reasons_and_validation() {
	// Model-bound HMAC-SHA256 thinking signature rejects missing secret, wrong model, or tamper.
	secret := 'test-hmac-secret-32-bytes-value!'.bytes()
	sig_a := anthropic.anthropic_thinking_signature_model('msg_1', 'model-a', 'plan', secret) or {
		panic(err)
	}
	sig_b := anthropic.anthropic_thinking_signature_model('msg_1', 'model-b', 'plan', secret) or {
		panic(err)
	}
	assert sig_a != sig_b
	assert anthropic.verify_anthropic_thinking_signature('msg_1', 'model-a', 'plan', sig_a, secret)
	assert !anthropic.verify_anthropic_thinking_signature('msg_1', 'model-b', 'plan', sig_a, secret)
	assert !anthropic.verify_anthropic_thinking_signature('msg_1', 'model-a', 'tampered', sig_a, secret)
	mut no_sec_err := false
	_ = anthropic.anthropic_thinking_signature_model('msg_1', 'model-a', 'plan', []u8{}) or {
		no_sec_err = true
		''
	}
	assert no_sec_err

	// Unknown effort must NOT escalate to 'xhigh'.
	assert infra.map_template_reasoning_effort('bogus_effort') == ''
	assert infra.map_template_reasoning_effort('') == ''
	assert infra.map_template_reasoning_effort('high') == 'high'

	// refusal / pause_turn / model_context_window_exceeded stop reasons preserved.
	assert anthropic.finalize_anthropic_stop_reason('refusal', 0) == 'refusal'
	assert anthropic.finalize_anthropic_stop_reason('refusal', 1) == 'refusal'
	assert anthropic.finalize_anthropic_stop_reason('pause_turn', 1) == 'pause_turn'
	assert anthropic.finalize_anthropic_stop_reason('model_context_window_exceeded', 1) == 'model_context_window_exceeded'

	// cache_control.ttl validation rejects invalid TTL.
	bad_cc := infra.decode_json_object('{"cache_control":{"type":"ephemeral","ttl":"99m"}}') or {
		panic(err)
	}
	mut bad_ttl := false
	_ = anthropic.parse_cache_control_ttl(bad_cc) or {
		bad_ttl = true
		''
	}
	assert bad_ttl
	ok_cc := infra.decode_json_object('{"cache_control":{"type":"ephemeral","ttl":"1h"}}') or {
		panic(err)
	}
	assert (anthropic.parse_cache_control_ttl(ok_cc) or { panic(err) }) == '1h'

	// Non-object cache_control fails closed without panicking.
	non_obj_cc := infra.decode_json_object('{"cache_control":"ephemeral"}') or { panic(err) }
	assert !anthropic.has_ephemeral_cache_control(non_obj_cc)
	mut non_obj_err := false
	_ = anthropic.parse_cache_control_ttl(non_obj_cc) or {
		non_obj_err = true
		''
	}
	assert non_obj_err

	// Length-prefixed thinking HMAC prevents delimiter-shift collisions.
	s_shift_1 := anthropic.anthropic_thinking_signature_model('a|b', 'c', 'd', secret) or { panic(err) }
	s_shift_2 := anthropic.anthropic_thinking_signature_model('a', 'b|c', 'd', secret) or { panic(err) }
	assert s_shift_1 != s_shift_2
}

fn test_anthropic_structured_output_schema_validation() {
	schema_rf := '{"type":"json_schema","json_schema":{"name":"person","schema":{"type":"object","properties":{"name":{"type":"string"},"count":{"type":"integer"}},"required":["name","count"],"additionalProperties":false}}}'
	hooks := scheduler.build_cognition_protocol_hooks()
	assert anthropic.validate_anthropic_structured_output(hooks, scheduler.validate_json_schema_output_for_protocol, schema_rf, '{"count":3,"name":"alice"}', []string{})
	assert !anthropic.validate_anthropic_structured_output(hooks, scheduler.validate_json_schema_output_for_protocol, schema_rf, '{"count":"three","name":"alice"}', []string{})
	assert !anthropic.validate_anthropic_structured_output(hooks, scheduler.validate_json_schema_output_for_protocol, schema_rf, '{}', []string{})
	assert !anthropic.validate_anthropic_structured_output(hooks, scheduler.validate_json_schema_output_for_protocol, schema_rf, 'not json', []string{})
	assert !anthropic.validate_anthropic_structured_output(hooks, scheduler.validate_json_schema_output_for_protocol, '{malformed-json', '{"count":3,"name":"alice"}', []string{})
	assert anthropic.validate_anthropic_structured_output(hooks, scheduler.validate_json_schema_output_for_protocol, '', 'plain text ok', []string{})
}

fn test_anthropic_inbound_thinking_signature_verification() {
	mut sig_st := security.AnthropicSigSecretState{}
	sig_cfg := anthropic.AnthropicSigConfig{}
	sec := anthropic.anthropic_sig_secret(mut sig_st, sig_cfg) or { panic(err) }
	valid_sig := anthropic.anthropic_thinking_signature_model('msg_turn1', 'model-a', 'step 1', sec) or {
		panic(err)
	}
	ok_req := infra.decode_json_object('{"model":"model-a","messages":[{"role":"assistant","id":"msg_turn1","content":[{"type":"thinking","thinking":"step 1","signature":"${valid_sig}"},{"type":"text","text":"done"}]}]}') or {
		panic(err)
	}
	msgs, _, _, _ := anthropic.parse_anthropic_messages_full_with_ttls_in(mut sig_st, sig_cfg, ok_req) or { panic(err) }
	assert msgs.len == 1

	// Tampered thinking text with same signature must fail closed.
	bad_req := infra.decode_json_object('{"model":"model-a","messages":[{"role":"assistant","id":"msg_turn1","content":[{"type":"thinking","thinking":"tampered","signature":"${valid_sig}"},{"type":"text","text":"done"}]}]}') or {
		panic(err)
	}
	mut bad_sig_err := false
	_, _, _, _ = anthropic.parse_anthropic_messages_full_with_ttls_in(mut sig_st, sig_cfg, bad_req) or {
		bad_sig_err = true
		[]tokenizer.ChatMessage{}, []infra.MediaAttachment{}, []int{}, []string{}
	}
	assert bad_sig_err

	// Model mismatch with same signature must fail closed.
	wrong_model_req := infra.decode_json_object('{"model":"model-b","messages":[{"role":"assistant","id":"msg_turn1","content":[{"type":"thinking","thinking":"step 1","signature":"${valid_sig}"},{"type":"text","text":"done"}]}]}') or {
		panic(err)
	}
	mut wrong_model_err := false
	_, _, _, _ = anthropic.parse_anthropic_messages_full_with_ttls_in(mut sig_st, sig_cfg, wrong_model_req) or {
		wrong_model_err = true
		[]tokenizer.ChatMessage{}, []infra.MediaAttachment{}, []int{}, []string{}
	}
	assert wrong_model_err
}

fn test_anthropic_cache_ttl_consumption_and_orphan_tool_use_guards() {
	// Empty model_name must fail closed on thinking signature helper.
	mut sig_st_e := security.AnthropicSigSecretState{}
	assert anthropic.anthropic_thinking_signature_for_model_in(mut sig_st_e, anthropic.AnthropicSigConfig{}, 'msg_x', '', 'plan') == ''
	assert anthropic.anthropic_thinking_signature_for_model_in(mut sig_st_e, anthropic.AnthropicSigConfig{}, 'msg_x', '   ', 'plan') == ''

	// cache_control.ttl values propagate instead of being discarded.
	cc_req := infra.decode_json_object('{"system":[{"type":"text","text":"sys","cache_control":{"type":"ephemeral","ttl":"1h"}}],"messages":[{"role":"user","content":[{"type":"text","text":"hi","cache_control":{"type":"ephemeral"}}]}]}') or {
		panic(err)
	}
	mut nil_sig := &security.AnthropicSigSecretState(unsafe { nil })
	_, _, ckpts, ttls := anthropic.parse_anthropic_messages_full_with_ttls_in(mut nil_sig, anthropic.AnthropicSigConfig{}, cc_req) or { panic(err) }
	assert ckpts.len == 2 && ttls.len == 2
	assert ttls[0] == '1h'
	assert ttls[1] == '5m'
	assert anthropic.anthropic_effective_cache_ttl(ttls) == '1h'
	assert anthropic.anthropic_cache_creation_json(42, ttls).contains('"ephemeral_1h_input_tokens":42')
	assert anthropic.anthropic_cache_creation_json(42, ['5m']).contains('"ephemeral_5m_input_tokens":42')

	// Empty tool_use_id and tool_result in assistant role fail closed.
	for bad_json in [
		'{"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"  ","content":"x"}]}]}',
		'{"messages":[{"role":"assistant","content":[{"type":"tool_result","tool_use_id":"tu_1","content":"x"}]}]}',
	] {
		bad_map := infra.decode_json_object(bad_json) or { panic(err) }
		mut rejected := false
		_, _, _, _ = anthropic.parse_anthropic_messages_full_with_ttls_in(mut nil_sig, anthropic.AnthropicSigConfig{}, bad_map) or {
			rejected = true
			[]tokenizer.ChatMessage{}, []infra.MediaAttachment{}, []int{}, []string{}
		}
		assert rejected, 'expected rejection for ${bad_json}'
	}

	// Unanswered assistant tool_use_id is self-healed before subsequent user text.
	orphan_req := infra.decode_json_object('{"messages":[{"role":"assistant","content":[{"type":"tool_use","id":"tu_ok","name":"f","input":{}},{"type":"tool_use","id":"tu_miss","name":"g","input":{}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"tu_ok","content":"done"},{"type":"text","text":"continue"}]}]}') or {
		panic(err)
	}
	omsgs, _, _, _ := anthropic.parse_anthropic_messages_full_with_ttls_in(mut nil_sig, anthropic.AnthropicSigConfig{}, orphan_req) or { panic(err) }
	assert omsgs.len == 4
	assert omsgs[0].role == 'assistant'
	assert omsgs[1].role == 'tool' && omsgs[1].tool_call_id == 'tu_ok' && omsgs[1].content == 'done'
	assert omsgs[2].role == 'tool' && omsgs[2].tool_call_id == 'tu_miss' && omsgs[2].content.contains('[tool_error]')
	assert omsgs[3].role == 'user' && omsgs[3].content == 'continue'
}

fn test_anthropic_sig_secret_env_min_length() {
	mut sig_st := security.AnthropicSigSecretState{}
	mut rejected := false
	_ = anthropic.anthropic_sig_secret(mut sig_st, anthropic.AnthropicSigConfig{
		thinking_sig_key: 'short-key-under-32'
	}) or {
		rejected = true
		[]u8{}
	}
	assert rejected, 'thinking_sig_key shorter than 32 bytes must fail'

	good_key := 'anthropic-sig-key-32-bytes-long!'
	got := anthropic.anthropic_sig_secret(mut sig_st, anthropic.AnthropicSigConfig{
		thinking_sig_key: good_key
	}) or { panic(err) }
	assert got == good_key.bytes()
}

fn make_anth_error_test_ctx(mut cs config.ConfigStore, req_id_st &infra.RequestIdStateBox) anthropic.AnthropicCtx {
	hooks := scheduler.build_cognition_protocol_hooks()
	return anthropic.AnthropicCtx{
		cfg_store:                       &cs
		req_id_state:                    req_id_st
		cognition_ops:                   hooks
		tool_parser_hooks:               make_anth_tool_parser_hooks()
		canonicalize_tools_fn:           fn (tools []tokenizer.ChatTool) []tokenizer.ChatTool {
			return tools
		}
		resolve_loop_decision_fn:        fn (_ int, _ bool, _ bool, _ int, _ ?bool) contracts.LoopDecision {
			return contracts.LoopDecision{}
		}
		parse_request_budget_extras_fn:  fn (_ map[string]json2.Any, _ map[int]f32, _ bool, _ int) !infra.RequestForwardExtras {
			return infra.RequestForwardExtras{}
		}
		apply_output_security_guards_fn: fn (_ map[string]json2.Any, _ string, _ string, text string, _ []contracts.ParsedToolCall, _ string) (string, bool) {
			return text, true
		}
		next_hex_id_fn:                  fn (pfx string) !string {
			return '${pfx}_errtest'
		}
	}
}

fn test_anthropic_stream_delta_error_code_sanitized_stream_and_nonstream() {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
		max_seq_len: 1024
	})
	req_id_st := infra.new_request_id_state_box()
	mut ctx := make_anth_error_test_ctx(mut cs, req_id_st)

	// 1. Positive non-stream control: empty error_code returns HTTP 200.
	ctx.run_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, string, int) {
		return [contracts.StreamDelta{
			content: 'ok'
		}], 2, 1, 0, 0, 'stop', -1, '', 0
	}
	r_pos := anthropic.handle_anthropic_messages(mut ctx, http.Request{
		method: .post
		data:   '{"model":"test-model","messages":[{"role":"user","content":"hi"}]}'
	})
	assert r_pos.status_code == 200 && r_pos.body.contains('"ok"')

	// 2. Non-stream error_code fails closed with HTTP 502 and strict allowlist (zero raw payload fragments).
	ctx.run_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, string, int) {
		return [contracts.StreamDelta{
			error_code: 'tool_call_truncated:<secret prompt>\n'
		}], 2, 1, 0, 0, 'stop', -1, '', 0
	}
	r_ns := anthropic.handle_anthropic_messages(mut ctx, http.Request{
		method: .post
		data:   '{"model":"test-model","messages":[{"role":"user","content":"hi"}]}'
	})
	assert r_ns.status_code == 502
	assert r_ns.body.contains('Stream parser error: stream_parser_error')
	assert !r_ns.body.contains('secret') && !r_ns.body.contains('prompt')
	assert !r_ns.body.contains('<') && !r_ns.body.contains('>') && !r_ns.body.contains('\\n')

	// 2b. Exact allowlisted producer codes pass through verbatim.
	for ok_code in ['tool_call_truncated', 'tool_call_truncated:131072', 'tool_call_repetition_loop',
		'content_repetition_loop:repeated_block', 'thinking_repetition_loop:repeated_tail'] {
		if ok_code == 'tool_call_truncated' {
			ctx.run_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, string, int) {
				return [contracts.StreamDelta{
					error_code: 'tool_call_truncated'
				}], 2, 1, 0, 0, 'stop', -1, '', 0
			}
		} else if ok_code == 'tool_call_truncated:131072' {
			ctx.run_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, string, int) {
				return [contracts.StreamDelta{
					error_code: 'tool_call_truncated:131072'
				}], 2, 1, 0, 0, 'stop', -1, '', 0
			}
		} else if ok_code == 'tool_call_repetition_loop' {
			ctx.run_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, string, int) {
				return [contracts.StreamDelta{
					error_code: 'tool_call_repetition_loop'
				}], 2, 1, 0, 0, 'stop', -1, '', 0
			}
		} else if ok_code == 'content_repetition_loop:repeated_block' {
			ctx.run_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, string, int) {
				return [contracts.StreamDelta{
					error_code: 'content_repetition_loop:repeated_block'
				}], 2, 1, 0, 0, 'stop', -1, '', 0
			}
		} else {
			ctx.run_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, string, int) {
				return [contracts.StreamDelta{
					error_code: 'thinking_repetition_loop:repeated_tail'
				}], 2, 1, 0, 0, 'stop', -1, '', 0
			}
		}
		r_allow := anthropic.handle_anthropic_messages(mut ctx, http.Request{
			method: .post
			data:   '{"model":"test-model","messages":[{"role":"user","content":"hi"}]}'
		})
		assert r_allow.status_code == 502 && r_allow.body.contains('Stream parser error: ${ok_code}')
	}

	// 3. Unknown / empty-after-sanitization / oversized error_code all collapse to stream_parser_error.
	ctx.run_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, string, int) {
		return [contracts.StreamDelta{
			error_code: '< >\n'
		}], 2, 1, 0, 0, 'stop', -1, '', 0
	}
	r_fb := anthropic.handle_anthropic_messages(mut ctx, http.Request{
		method: .post
		data:   '{"model":"test-model","messages":[{"role":"user","content":"hi"}]}'
	})
	assert r_fb.status_code == 502 && r_fb.body.contains('stream_parser_error')

	ctx.run_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, string, int) {
		return [contracts.StreamDelta{
			error_code: 'tool_call_truncated:' + '9'.repeat(60)
		}], 2, 1, 0, 0, 'stop', -1, '', 0
	}
	r_len := anthropic.handle_anthropic_messages(mut ctx, http.Request{
		method: .post
		data:   '{"model":"test-model","messages":[{"role":"user","content":"hi"}]}'
	})
	assert r_len.status_code == 502
	assert r_len.body.contains('Stream parser error: stream_parser_error')

	// 4a. handle_anthropic_messages stream=true with error_code on delta[0] returns HTTP 502 before message_start.
	ctx.run_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, string, int) {
		return [contracts.StreamDelta{
			error_code: 'tool_call_truncated:131072'
		}], 2, 1, 0, 0, 'stop', -1, '', 0
	}
	r_sse0 := anthropic.handle_anthropic_messages(mut ctx, http.Request{
		method: .post
		data:   '{"model":"test-model","stream":true,"messages":[{"role":"user","content":"hi"}]}'
	})
	assert r_sse0.status_code == 502
	assert !r_sse0.body.contains('message_start')
	assert r_sse0.body.contains('tool_call_truncated:131072')

	// 4a2. Suppressed tool delta followed by error_code still returns HTTP 502 before message_start.
	ctx.run_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, string, int) {
		return [
			contracts.StreamDelta{
				tool_call: contracts.ParsedToolCall{
					name: 'get_weather'
					args: {
						'city': 'NYC'
					}
				}
			},
			contracts.StreamDelta{
				error_code: 'tool_call_repetition_loop'
			},
		], 2, 1, 0, 0, 'stop', -1, '', 0
	}
	r_sse_sup := anthropic.handle_anthropic_messages(mut ctx, http.Request{
		method: .post
		data:   '{"model":"test-model","stream":true,"tool_choice":{"type":"none"},"messages":[{"role":"user","content":"hi"}]}'
	})
	assert r_sse_sup.status_code == 502
	assert !r_sse_sup.body.contains('message_start')
	assert r_sse_sup.body.contains('tool_call_repetition_loop')

	// 4b. handle_anthropic_messages stream=true closes prior thinking block (with signature_delta) and emits in-band SSE event: error (H154).
	ctx.run_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, string, int) {
		return [
			contracts.StreamDelta{
				reasoning: 'checking'
			},
			contracts.StreamDelta{
				error_code: 'content_repetition_loop:<bad>\n'
			},
		], 2, 1, 0, 0, 'stop', -1, '', 0
	}
	r_sse := anthropic.handle_anthropic_messages(mut ctx, http.Request{
		method: .post
		data:   '{"model":"test-model","stream":true,"messages":[{"role":"user","content":"hi"}]}'
	})
	assert r_sse.status_code == 200
	assert r_sse.body.contains('"type":"signature_delta"')
	assert r_sse.body.contains('"type":"content_block_stop","index":0')
	assert r_sse.body.contains('event: error')
	assert r_sse.body.contains('Stream parser error: stream_parser_error')
	assert !r_sse.body.contains('bad')
	assert !r_sse.body.contains('event: message_stop')

	// 5. stream_anthropic_messages_map post-flush emits single event: error (no duplicate on finish_reason=error).
	{
		mut listener, mut cli, mut srv := anth_loopback_pair()
		defer {
			cli.close() or {}
			listener.close() or {}
		}
		ctx.stream_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras, on_start fn (int) bool, on_delta fn (contracts.StreamDelta) bool) (int, int, int, int, string, int, string, int) {
			assert on_start(2)
			assert on_delta(contracts.StreamDelta{
				content: 'chunk'
			})
			assert !on_delta(contracts.StreamDelta{
				error_code: 'content_repetition_loop:<secret>\n'
			})
			return 2, 1, 0, 0, 'error', -1, '', 0
		}
		req_map := infra.decode_json_object('{"model":"test-model","stream":true,"messages":[{"role":"user","content":"hi"}]}') or {
			panic(err)
		}
		anthropic.stream_anthropic_messages_map(mut ctx, req_map, mut srv)
		srv.close() or {}
		wire := anth_read_all(mut cli)
		assert wire.contains('event: message_start')
		assert wire.contains('"type":"content_block_stop","index":0')
		assert wire.count('event: error') == 1
		assert wire.contains('Stream parser error: stream_parser_error')
		assert !wire.contains('secret')
		assert !wire.contains('event: message_stop')
	}

	// 6. stream_anthropic_messages_map pre-headers emits HTTP 502 JSON error with strict allowlist.
	{
		mut listener, mut cli, mut srv := anth_loopback_pair()
		defer {
			cli.close() or {}
			listener.close() or {}
		}
		ctx.stream_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras, _ fn (int) bool, on_delta fn (contracts.StreamDelta) bool) (int, int, int, int, string, int, string, int) {
			assert !on_delta(contracts.StreamDelta{
				error_code: 'thinking_repetition_loop:<raw>\n'
			})
			return 2, 1, 0, 0, 'error', -1, '', 0
		}
		req_map := infra.decode_json_object('{"model":"test-model","stream":true,"messages":[{"role":"user","content":"hi"}]}') or {
			panic(err)
		}
		anthropic.stream_anthropic_messages_map(mut ctx, req_map, mut srv)
		srv.close() or {}
		wire := anth_read_all(mut cli)
		assert wire.contains('502')
		assert wire.contains('Stream parser error: stream_parser_error')
		assert !wire.contains('raw')
		assert !wire.contains('event: error')
	}
}
