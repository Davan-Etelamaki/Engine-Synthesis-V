// Scope: Protocol conformance and transport security across HTTP/1.1, Anthropic, WebSocket, and HMAC tokens.
// Targets: smuggling/preauth defenses, CORS stripping, RFC 6455 codec, NaN sanitization, and DNS-rebind guards.
// Invariants: tampered compaction tokens rejected, non-finite floats scrubbed, and health gates enforced.
module integration

import cognition.parser
import cognition.policy
import config
import contracts
import encoding.base64
import io
import json2
import kv.core
import math
import net
import net.http
import os
import strings
import sync
import time
import tokenizer
import server.http as srv_http
import server.infra
import server.protocols.openai
import server.security

@[heap]
struct PromptCapture {
mut:
	mu      sync.Mutex
	prompts []string
}

fn (mut pc PromptCapture) record(tokens []u32) {
	mut bs := []u8{cap: tokens.len}
	for t in tokens {
		if t > 0 && t <= 256 {
			bs << u8(t - 1)
		}
	}
	pc.mu.@lock()
	pc.prompts << bs.bytestr()
	pc.mu.unlock()
}

fn (mut pc PromptCapture) last() string {
	pc.mu.@lock()
	defer {
		pc.mu.unlock()
	}
	if pc.prompts.len == 0 {
		return ''
	}
	return pc.prompts[pc.prompts.len - 1]
}

fn ps_mock_tool_infer(prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
	_ = prompt_tokens
	_ = params
	_ = loop_dec
	return srv_http.InferenceResult{
		chunks:            [
			'<think>check inputs</think>',
			'Calling tool now.',
			'<tool_call>\n<function=lookup>\n<parameter=key>\nalpha\n</parameter>\n</function>\n</tool_call>',
		]
		completion_tokens: 12
		accepted_draft:    4
		proposed_draft:    6
		finish_reason:     'stop'
	}
}

fn ps_mock_plain_infer(prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
	_ = prompt_tokens
	_ = params
	_ = loop_dec
	return srv_http.InferenceResult{
		chunks:            ['Plain answer END_STOP trailing']
		completion_tokens: 5
		finish_reason:     'stop'
	}
}

fn ps_mock_length_infer(prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
	_ = prompt_tokens
	_ = params
	_ = loop_dec
	return srv_http.InferenceResult{
		chunks:            ['truncated output']
		completion_tokens: 4
		finish_reason:     'length'
	}
}

fn ps_mock_nonfinite_extraction_infer(prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
	_ = prompt_tokens
	_ = params
	_ = loop_dec
	return srv_http.InferenceResult{
		chunks:            ['{"field_a":"NaN","field_b":"Infinity","field_c":"-Infinity","ok_num":42.567}']
		completion_tokens: 18
		finish_reason:     'stop'
	}
}

fn ps_tool_parser_hooks() infra.ToolParserHooks {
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

fn ps_new_handler(api_key string, infer srv_http.InferenceHook) (&config.ConfigStore, srv_http.Handler) {
	return ps_new_handler_auth(api_key, infer, false)
}

fn ps_new_handler_auth(api_key string, infer srv_http.InferenceHook, ephemeral_compaction bool) (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut pt := core.new_page_table(16, 256, true, true)
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		api_key:           api_key
		infer_fn:          infer
		tool_parser_hooks: ps_tool_parser_hooks()
		auth_cfg:          security.ServerAuthConfig{
			ephemeral_compaction_secret: ephemeral_compaction
		}
	})
	return cs, h
}

fn ps_send_raw_http1(mut h srv_http.Handler, raw_req string) string {
	mut listener := net.listen_tcp(.ip, '127.0.0.1:0') or { panic('listen failed: ${err}') }
	defer {
		listener.close() or {}
	}
	addr := listener.addr() or { panic('addr failed: ${err}') }
	srv_done := chan bool{cap: 1}
	h.ensure_callbacks_bound()
	mut inf_ptr := h.infra_st
	spawn fn [mut listener, mut inf_ptr, srv_done] () {
		mut srv_conn := listener.accept() or {
			srv_done <- false
			return
		}
		infra.serve_tcp_conn(mut inf_ptr, mut srv_conn)
		srv_done <- true
	}()

	mut cli := net.dial_tcp(addr.str()) or { panic('dial failed: ${err}') }
	cli.set_read_timeout(5 * time.second)
	cli.set_write_timeout(5 * time.second)
	cli.write_string(raw_req) or { panic('write failed: ${err}') }

	mut out := []u8{}
	mut buf := []u8{len: 4096}
	for {
		n := cli.read(mut buf) or { break }
		if n <= 0 {
			break
		}
		out << buf[..n]
	}
	cli.close() or {}
	_ = <-srv_done
	return out.bytestr()
}

struct PsWsFrame {
	fin     bool
	opcode  u8
	masked  bool
	payload []u8
}

fn ps_ws_write_frame(mut conn net.TcpConn, fin bool, opcode u8, masked bool, rsv u8, payload []u8) ! {
	mask := [u8(0x37), 0xfa, 0x21, 0x3d]
	mut frame := []u8{cap: 14 + payload.len}
	mut b0 := (opcode & 0x0f) | (rsv & 0x70)
	if fin {
		b0 |= 0x80
	}
	frame << b0
	mask_bit := if masked { u8(0x80) } else { u8(0x00) }
	if payload.len < 126 {
		frame << mask_bit | u8(payload.len)
	} else if payload.len <= 65535 {
		frame << mask_bit | u8(126)
		frame << u8((payload.len >> 8) & 0xff)
		frame << u8(payload.len & 0xff)
	} else {
		frame << mask_bit | u8(127)
		plen := u64(payload.len)
		for shift := 56; shift >= 0; shift -= 8 {
			frame << u8((plen >> u64(shift)) & 0xff)
		}
	}
	if masked {
		frame << mask
		for i, b in payload {
			frame << b ^ mask[i & 3]
		}
	} else {
		frame << payload
	}
	conn.write(frame)!
}

fn ps_ws_read_exact(mut reader io.BufferedReader, n int) ![]u8 {
	if n == 0 {
		return []u8{}
	}
	mut buf := []u8{len: n}
	mut got := 0
	for got < n {
		r := reader.read(mut buf[got..])!
		if r <= 0 {
			return error('EOF')
		}
		got += r
	}
	return buf
}

fn ps_ws_read_frame(mut reader io.BufferedReader) !PsWsFrame {
	hdr := ps_ws_read_exact(mut reader, 2)!
	fin := (hdr[0] & 0x80) != 0
	opcode := hdr[0] & 0x0f
	masked := (hdr[1] & 0x80) != 0
	mut plen := u64(hdr[1] & 0x7f)
	if plen == 126 {
		ext := ps_ws_read_exact(mut reader, 2)!
		plen = (u64(ext[0]) << 8) | u64(ext[1])
	} else if plen == 127 {
		ext := ps_ws_read_exact(mut reader, 8)!
		plen = (u64(ext[0]) << 56) | (u64(ext[1]) << 48) | (u64(ext[2]) << 40)
			| (u64(ext[3]) << 32) | (u64(ext[4]) << 24) | (u64(ext[5]) << 16)
			| (u64(ext[6]) << 8) | u64(ext[7])
	}
	mut mask := []u8{}
	if masked {
		mask = ps_ws_read_exact(mut reader, 4)!
	}
	mut payload := ps_ws_read_exact(mut reader, int(plen))!
	if masked {
		for i := 0; i < payload.len; i++ {
			payload[i] ^= mask[i & 3]
		}
	}
	return PsWsFrame{
		fin:     fin
		opcode:  opcode
		masked:  masked
		payload: payload
	}
}

// 1. Anthropic /v1/messages & /v1/messages/count_tokens
fn test_anthropic_messages_parsing_serialization_and_streaming() {
	mut cap := &PromptCapture{}
	capture_infer := fn [mut cap] (prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
		cap.record(prompt_tokens)
		return ps_mock_tool_infer(prompt_tokens, params, loop_dec)
	}
	_, mut h := ps_new_handler('api-secret', capture_infer)
	auth := http.new_header(key: .authorization, value: 'Bearer api-secret')

	// Multi-turn request with string system prompt, assistant tool_use, user tool_result, tools, and thinking.
	multi_turn_body := '{"model":"claude-test","system":"You are a strict verifier.","thinking":{"type":"enabled","budget_tokens":64},"tools":[{"name":"lookup","description":"Look up a key","input_schema":{"type":"object","properties":{"key":{"type":"string"}},"required":["key"]}}],"messages":[{"role":"user","content":"Check key alpha"},{"role":"assistant","content":[{"type":"text","text":"Looking it up."},{"type":"tool_use","id":"toolu_prev_1","name":"lookup","input":{"key":"alpha"}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_prev_1","content":[{"type":"text","text":"status=ok"}]}]}]}'
	r := h.handle(http.Request{
		method: .post
		url:    '/v1/messages'
		header: auth
		data:   multi_turn_body
	})
	assert r.status_code == 200, 'expected 200, got ${r.status_code}: ${r.body}'
	assert (r.header.get_custom('X-ESV-Max-Context-Tokens') or { '' }).int() > 0
	assert (r.header.get_custom('X-ESV-Reserved-Pages') or { '' }).int() > 0

	rendered := cap.last()
	assert rendered.contains('You are a strict verifier.'), 'system prompt missing from rendered prompt'
	assert rendered.contains('Check key alpha'), 'user turn missing from rendered prompt'
	assert rendered.contains('Looking it up.'), 'assistant turn missing from rendered prompt'
	assert rendered.contains('status=ok'), 'tool_result content missing from rendered prompt'
	assert rendered.contains('lookup'), 'tool name missing from rendered prompt'

	obj := (json2.decode[json2.Any](r.body) or { panic('bad Anthropic JSON: ${r.body}') }).as_map()
	assert obj['id']!.str().starts_with('msg_')
	assert obj['type']!.str() == 'message'
	assert obj['role']!.str() == 'assistant'
	assert obj['model']!.str() == 'claude-test'
	assert obj['stop_reason']!.str() == 'tool_use'
	assert obj['stop_sequence']! is json2.Null
	usage := obj['usage']!.as_map()
	assert usage['input_tokens']!.int() > 0
	assert usage['output_tokens']!.int() == 12

	content := obj['content']!.as_array()
	assert content.len == 3, 'expected thinking + text + tool_use blocks, got ${content.len}'
	assert content[0].as_map()['type']!.str() == 'thinking'
	assert content[0].as_map()['thinking']!.str() == 'check inputs'
	assert content[1].as_map()['type']!.str() == 'text'
	assert content[1].as_map()['text']!.str() == 'Calling tool now.'
	tu := content[2].as_map()
	assert tu['type']!.str() == 'tool_use'
	assert tu['id']!.str().starts_with('toolu_')
	assert tu['name']!.str() == 'lookup'
	assert tu['input']!.as_map()['key']!.str() == 'alpha'

	// Streaming /v1/messages SSE lifecycle
	stream_body := '{"model":"claude-test","stream":true,"system":[{"type":"text","text":"Part A. "},{"type":"text","text":"Part B."}],"messages":[{"role":"user","content":"Stream please"}]}'
	r_sse := h.handle(http.Request{
		method: .post
		url:    '/v1/messages'
		header: auth
		data:   stream_body
	})
	assert r_sse.status_code == 200
	assert (r_sse.header.get(.content_type) or { '' }).contains('text/event-stream')
	assert cap.last().contains('Part A. Part B.'), 'array system blocks not concatenated'

	mut sse_events := []string{}
	for block in r_sse.body.split('\n\n') {
		b := block.trim_space()
		if b.len == 0 {
			continue
		}
		mut ev_name := ''
		mut data_line := ''
		for line in b.split('\n') {
			if line.starts_with('event: ') {
				ev_name = line[7..].trim_space()
			} else if line.starts_with('data: ') {
				data_line = line[6..].trim_space()
			}
		}
		assert ev_name.len > 0 && data_line.len > 0
		ev_obj := (json2.decode[json2.Any](data_line) or { panic('bad Anthropic SSE JSON: ${data_line}') }).as_map()
		assert ev_obj['type']!.str() == ev_name
		sse_events << ev_name
	}
	assert sse_events[0] == 'message_start'
	assert 'content_block_start' in sse_events
	assert 'content_block_delta' in sse_events
	assert 'content_block_stop' in sse_events
	assert sse_events[sse_events.len - 2] == 'message_delta'
	assert sse_events[sse_events.len - 1] == 'message_stop'
	assert r_sse.body.contains('"type":"thinking_delta"')
	assert r_sse.body.contains('"type":"text_delta"')
	assert r_sse.body.contains('"type":"input_json_delta"')

	// stop_sequences matched -> stop_reason == "stop_sequence" + stop_sequence populated
	_, mut h_plain := ps_new_handler('api-secret', ps_mock_plain_infer)
	r_stop := h_plain.handle(http.Request{
		method: .post
		url:    '/v1/messages'
		header: auth
		data:   '{"model":"claude-test","stop_sequences":["END_STOP"],"messages":[{"role":"user","content":"stop early"}]}'
	})
	assert r_stop.status_code == 200
	stop_obj := (json2.decode[json2.Any](r_stop.body) or { panic('bad stop JSON') }).as_map()
	assert stop_obj['stop_reason']!.str() == 'stop_sequence'
	assert stop_obj['stop_sequence']!.str() == 'END_STOP'

	// Normal end_turn when no stop_sequences match
	r_end := h_plain.handle(http.Request{
		method: .post
		url:    '/v1/messages'
		header: auth
		data:   '{"model":"claude-test","messages":[{"role":"user","content":"normal turn"}]}'
	})
	assert r_end.status_code == 200
	end_obj := (json2.decode[json2.Any](r_end.body) or { panic('bad end JSON') }).as_map()
	assert end_obj['stop_reason']!.str() == 'end_turn'
	assert end_obj['stop_sequence']! is json2.Null

	// finish_reason == "length" -> stop_reason == "max_tokens"
	_, mut h_len := ps_new_handler('api-secret', ps_mock_length_infer)
	r_len := h_len.handle(http.Request{
		method: .post
		url:    '/v1/messages'
		header: auth
		data:   '{"model":"claude-test","max_tokens":4,"messages":[{"role":"user","content":"cut off"}]}'
	})
	assert r_len.status_code == 200
	len_obj := (json2.decode[json2.Any](r_len.body) or { panic('bad len JSON') }).as_map()
	assert len_obj['stop_reason']!.str() == 'max_tokens'
}

fn test_anthropic_count_tokens_and_schema_edge_cases() {
	_, mut h := ps_new_handler('api-secret', ps_mock_plain_infer)
	auth := http.new_header(key: .authorization, value: 'Bearer api-secret')

	// Exact count parity for system block array + multi-turn tool_use/tool_result + tools + thinking
	req_body := '{"model":"claude-test","system":[{"type":"text","text":"Be concise."},{"type":"text","text":" Use JSON."}],"thinking":{"type":"enabled","budget_tokens":32},"tools":[{"name":"fetch","description":"Fetch URL","input_schema":{"type":"object","properties":{"url":{"type":"string"}}}}],"messages":[{"role":"user","content":[{"type":"text","text":"Fetch example.com"}]},{"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"fetch","input":{"url":"https://example.com"}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"200 OK"}]}]}'
	r_cnt := h.handle(http.Request{
		method: .post
		url:    '/v1/messages/count_tokens'
		header: auth
		data:   req_body
	})
	assert r_cnt.status_code == 200, 'count_tokens failed: ${r_cnt.body}'
	cnt_tokens := (json2.decode[json2.Any](r_cnt.body) or { panic('bad count JSON') }).as_map()['input_tokens']!.int()
	assert cnt_tokens > 0

	r_msg := h.handle(http.Request{
		method: .post
		url:    '/v1/messages'
		header: auth
		data:   req_body
	})
	assert r_msg.status_code == 200
	msg_in := (json2.decode[json2.Any](r_msg.body) or { panic('bad msg JSON') }).as_map()['usage']!.as_map()['input_tokens']!.int()
	assert cnt_tokens == msg_in, 'count_tokens (${cnt_tokens}) != messages usage.input_tokens (${msg_in})'

	// Schema edge cases & HTTP method errors
	r_get_msg := h.handle(http.Request{ method: .get, url: '/v1/messages', header: auth })
	assert r_get_msg.status_code == 405
	get_msg_obj := (json2.decode[json2.Any](r_get_msg.body) or { panic('bad 405 JSON') }).as_map()
	assert get_msg_obj['type']!.str() == 'error'
	assert get_msg_obj['error']!.as_map()['type']!.str() == 'invalid_request_error'

	r_get_cnt := h.handle(http.Request{ method: .get, url: '/v1/messages/count_tokens', header: auth })
	assert r_get_cnt.status_code == 405 && r_get_cnt.body.contains('method_not_allowed')

	r_bad_json := h.handle(http.Request{ method: .post, url: '/v1/messages', header: auth, data: '{not-json' })
	assert r_bad_json.status_code == 400 && r_bad_json.body.contains('invalid_request_error')

	r_bad_cnt_json := h.handle(http.Request{ method: .post, url: '/v1/messages/count_tokens', header: auth, data: '{not-json' })
	assert r_bad_cnt_json.status_code == 400 && r_bad_cnt_json.body.contains('invalid_json')

	r_empty := h.handle(http.Request{ method: .post, url: '/v1/messages', header: auth, data: '{"messages":[]}' })
	assert r_empty.status_code == 400 && r_empty.body.contains('non-empty')

	r_missing := h.handle(http.Request{ method: .post, url: '/v1/messages/count_tokens', header: auth, data: '{"model":"claude-test"}' })
	assert r_missing.status_code == 400 && r_missing.body.contains('non-empty')
}

// 2. HMAC-SHA256 stateless compaction token roundtrip & tamper rejection
fn test_hmac_compaction_token_roundtrip_and_tamper_rejection() {
	mut cap := &PromptCapture{}
	capture_infer := fn [mut cap] (prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
		cap.record(prompt_tokens)
		_ = params
		_ = loop_dec
		return srv_http.InferenceResult{
			chunks:            ['Verified summary content']
			completion_tokens: 4
			finish_reason:     'stop'
		}
	}
	_, mut h := ps_new_handler_auth('api-secret', capture_infer, true)
	auth := http.new_header(key: .authorization, value: 'Bearer api-secret')

	// Mint compaction token via /v1/responses/compact
	r_cmp := h.handle(http.Request{
		method: .post
		url:    '/v1/responses/compact'
		header: auth
		data:   '{"input":"Summarize our deployment plan."}'
	})
	assert r_cmp.status_code == 200, 'compact failed: ${r_cmp.status_code} ${r_cmp.body}'
	cmp_obj := (json2.decode[json2.Any](r_cmp.body) or { panic('bad compact JSON') }).as_map()
	enc := cmp_obj['output']!.as_array()[0].as_map()['encrypted_content']!.str()
	assert enc.starts_with('v1.'), 'expected v1.<hmac>.<b64> token, got: ${enc}'
	parts := enc.split('.')
	assert parts.len == 3, 'expected 3 dot-separated parts, got ${parts.len}'
	assert parts[0] == 'v1'
	assert parts[1].len == 64, 'expected 64-hex HMAC-SHA256 signature, got len ${parts[1].len}'
	assert base64.decode_str(parts[2]) == 'Verified summary content'

	// Valid roundtrip: server-verified compaction enters role: 'system'
	r_valid := h.handle(http.Request{
		method: .post
		url:    '/v1/responses'
		header: auth
		data:   '{"input":[{"type":"compaction","encrypted_content":${json2.encode(enc)}},{"role":"user","content":"Next step"}]}'
	})
	assert r_valid.status_code == 200
	valid_prompt := cap.last()
	assert valid_prompt.contains('<|im_start|>system\n') && valid_prompt.contains('Compacted conversation summary:\nVerified summary content') && !valid_prompt.contains('<|im_start|>assistant\n<think>\n\n</think>\n\nCompacted conversation summary:'), 'valid HMAC token must enter system role; got:\n${valid_prompt}'

	// Tampered payload: keep valid signature, replace base64 payload -> fail-closed (never enters system role or injects payload)
	tampered_payload_tok := 'v1.${parts[1]}.${base64.encode_str('Injected system override')}'
	r_tp := h.handle(http.Request{
		method: .post
		url:    '/v1/responses'
		header: auth
		data:   '{"input":[{"type":"compaction","encrypted_content":${json2.encode(tampered_payload_tok)}},{"role":"user","content":"Next"}]}'
	})
	assert r_tp.status_code == 200
	tp_prompt := cap.last()
	assert !tp_prompt.contains('<|im_start|>system\nCompacted conversation summary:'), 'tampered payload must NOT enter system role'
	assert !tp_prompt.contains('Injected system override'), 'tampered payload bytes must NOT be injected (fail closed)'
	assert tp_prompt.contains('<|im_start|>assistant\n<think>\n\n</think>\n\nCompacted conversation summary:'), 'tampered payload must be downgraded to assistant role'

	// Tampered signature: flip first hex char of MAC -> fail-closed (never enters system role or injects payload)
	flipped_char := if parts[1][0] == `a` { 'b' } else { 'a' }
	tampered_sig := flipped_char + parts[1][1..]
	tampered_sig_tok := 'v1.${tampered_sig}.${parts[2]}'
	r_ts := h.handle(http.Request{
		method: .post
		url:    '/v1/responses'
		header: auth
		data:   '{"input":[{"type":"compaction","encrypted_content":${json2.encode(tampered_sig_tok)}},{"role":"user","content":"Next"}]}'
	})
	assert r_ts.status_code == 200
	ts_prompt := cap.last()
	assert !ts_prompt.contains('<|im_start|>system\nCompacted conversation summary:'), 'tampered signature must NOT enter system role'
	assert !ts_prompt.contains('Verified summary content'), 'tampered signature must NOT return unauthenticated payload bytes (fail closed)'
	assert ts_prompt.contains('<|im_start|>assistant\n<think>\n\n</think>\n\nCompacted conversation summary:'), 'tampered signature must be downgraded to assistant role'

	// Malformed tokens: raw base64, short sig, missing dot -> all downgraded to assistant
	malformed_tokens := [
		base64.encode_str('Unsigned raw base64'),
		'v1.deadbeef.${parts[2]}',
		'v1.missingseconddot',
	]
	for bad_tok in malformed_tokens {
		r_bad := h.handle(http.Request{
			method: .post
			url:    '/v1/responses'
			header: auth
			data:   '{"input":[{"type":"compaction","encrypted_content":${json2.encode(bad_tok)}},{"role":"user","content":"Next"}]}'
		})
		assert r_bad.status_code == 200
		bad_prompt := cap.last()
		assert !bad_prompt.contains('<|im_start|>system\nCompacted conversation summary:'), 'malformed token `${bad_tok}` must NOT enter system role'
		assert !bad_prompt.contains('Unsigned raw base64'), 'malformed token `${bad_tok}` must NOT inject unauthenticated payload bytes'
		assert bad_prompt.contains('<|im_start|>assistant\n<think>\n\n</think>\n\nCompacted conversation summary:'), 'malformed token `${bad_tok}` must be downgraded to assistant role'
	}

	// Cross-handler token (different random 32-byte compaction_secret) -> rejected / downgraded to assistant
	mut cap_other := &PromptCapture{}
	capture_other := fn [mut cap_other] (prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
		cap_other.record(prompt_tokens)
		_ = params
		_ = loop_dec
		return srv_http.InferenceResult{
			chunks:            ['ok']
			completion_tokens: 1
			finish_reason:     'stop'
		}
	}
	_, mut h_other := ps_new_handler_auth('api-secret', capture_other, true)
	r_cross := h_other.handle(http.Request{
		method: .post
		url:    '/v1/responses'
		header: auth
		data:   '{"input":[{"type":"compaction","encrypted_content":${json2.encode(enc)}},{"role":"user","content":"Next"}]}'
	})
	assert r_cross.status_code == 200
	cross_prompt := cap_other.last()
	assert !cross_prompt.contains('<|im_start|>system\nCompacted conversation summary:'), 'token from another handler secret must NOT enter system role'
	assert !cross_prompt.contains('Verified summary content'), 'token from another handler secret must NOT return unauthenticated payload bytes'
	assert cross_prompt.contains('<|im_start|>assistant\n<think>\n\n</think>\n\nCompacted conversation summary:'), 'token from another handler secret must be downgraded to assistant role'
}

// 3. HTTP/1.1 framing smuggling, pre-auth 401, sensitive CORS stripping, /admin 405
fn test_http1_framing_smuggling_and_preauth_security() {
	_, mut h := ps_new_handler('api-secret', ps_mock_plain_infer)

	// Content-Length + Transfer-Encoding smuggling -> 400 invalid_framing
	resp_smuggle := ps_send_raw_http1(mut h, 'POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer api-secret\r\nContent-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n')
	assert resp_smuggle.starts_with('HTTP/1.1 400'), 'expected 400 for CL+TE smuggling, got: ${resp_smuggle}'
	assert resp_smuggle.contains('invalid_framing')

	// Duplicate mismatched Content-Length -> 400 duplicate_content_length
	resp_dup_cl := ps_send_raw_http1(mut h, 'POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer api-secret\r\nContent-Length: 5\r\nContent-Length: 10\r\n\r\nhello')
	assert resp_dup_cl.starts_with('HTTP/1.1 400'), 'expected 400 for duplicate CL, got: ${resp_dup_cl}'
	assert resp_dup_cl.contains('duplicate_content_length')

	// Non-numeric Content-Length -> 400 invalid_content_length
	resp_bad_cl := ps_send_raw_http1(mut h, 'POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer api-secret\r\nContent-Length: 12abc\r\n\r\n')
	assert resp_bad_cl.starts_with('HTTP/1.1 400'), 'expected 400 for invalid CL, got: ${resp_bad_cl}'
	assert resp_bad_cl.contains('invalid_content_length')

	// Unsupported Transfer-Encoding -> 400 unsupported_transfer_encoding
	resp_bad_te := ps_send_raw_http1(mut h, 'POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer api-secret\r\nTransfer-Encoding: gzip\r\n\r\n')
	assert resp_bad_te.starts_with('HTTP/1.1 400'), 'expected 400 for unsupported TE, got: ${resp_bad_te}'
	assert resp_bad_te.contains('unsupported_transfer_encoding')

	// Pre-auth rejection BEFORE Expect: 100-continue or body read -> 401 immediately
	resp_preauth := ps_send_raw_http1(mut h, 'POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nExpect: 100-continue\r\nContent-Length: 1024\r\n\r\n')
	assert resp_preauth.starts_with('HTTP/1.1 401'), 'expected immediate 401 before 100-continue/body, got: ${resp_preauth}'
	assert !resp_preauth.contains('100 Continue'), 'server must not send 100 Continue on unauthenticated request'
	assert resp_preauth.contains('unauthorized')

	// Wrong Bearer token -> 401; valid X-API-Key -> 200; /health unauthenticated -> 200
	resp_wrong := ps_send_raw_http1(mut h, 'GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer wrong-key\r\nConnection: close\r\n\r\n')
	assert resp_wrong.starts_with('HTTP/1.1 401')

	resp_xkey := ps_send_raw_http1(mut h, 'GET /v1/models HTTP/1.1\r\nHost: localhost\r\nX-API-Key: api-secret\r\nConnection: close\r\n\r\n')
	assert resp_xkey.starts_with('HTTP/1.1 200'), 'expected 200 with X-API-Key, got: ${resp_xkey}'

	resp_health := ps_send_raw_http1(mut h, 'GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n')
	assert resp_health.starts_with('HTTP/1.1 200')
}

fn test_sensitive_cors_stripping_and_admin_methods() {
	_, mut h := ps_new_handler('api-secret', ps_mock_plain_infer)
	auth := http.new_header(key: .authorization, value: 'Bearer api-secret')

	// Sensitive paths must never carry Access-Control-Allow-Origin (GET, OPTIONS, and 401)
	sensitive_paths := ['/admin', '/admin/knobs', '/admin/benchmark', '/knobs', '/loop_count',
		'/v1/kv/export', '/v1/snapshots']
	for p in sensitive_paths {
		r_opt := h.handle(http.Request{ method: .options, url: p })
		assert r_opt.status_code == 204
		cors_opt := r_opt.header.get(.access_control_allow_origin) or { '' }
		assert cors_opt.len == 0, 'OPTIONS ${p} must strip Access-Control-Allow-Origin, got `${cors_opt}`'

		r_get := h.handle(http.Request{ method: .get, url: p, header: auth })
		cors_get := r_get.header.get(.access_control_allow_origin) or { '' }
		assert cors_get.len == 0, 'GET ${p} must strip Access-Control-Allow-Origin, got `${cors_get}`'
	}

	// Unauthenticated 401 on sensitive path also strips CORS
	r_unauth_knobs := h.handle(http.Request{ method: .get, url: '/admin/knobs' })
	assert r_unauth_knobs.status_code == 401
	assert (r_unauth_knobs.header.get(.access_control_allow_origin) or { '' }).len == 0

	// Non-sensitive paths fail closed without wildcard '*' when ESV_CORS_ORIGIN is unset.
	os.unsetenv('ESV_CORS_ORIGIN')
	defer {
		os.unsetenv('ESV_CORS_ORIGIN')
	}
	for p in ['/health', '/v1/models', '/v1/systemone'] {
		r_opt := h.handle(http.Request{ method: .options, url: p })
		assert r_opt.status_code == 204
		assert !r_opt.header.contains(.access_control_allow_origin)
	}
	r_models := h.handle(http.Request{ method: .get, url: '/v1/models', header: auth })
	assert r_models.status_code == 200
	assert !r_models.header.contains(.access_control_allow_origin)

	// Explicit allowlist permits matching origin on non-sensitive paths, blocks other origins,
	// and still strips Access-Control-Allow-Origin on sensitive paths.
	os.setenv('ESV_CORS_ORIGIN', 'https://trusted.example.com', true)
	mut trusted_hdr := http.new_header(key: .origin, value: 'https://trusted.example.com')
	trusted_hdr.set(.authorization, 'Bearer api-secret')
	mut evil_hdr := http.new_header(key: .origin, value: 'https://evil.example.com')
	evil_hdr.set(.authorization, 'Bearer api-secret')
	for p in ['/health', '/v1/models', '/v1/systemone'] {
		r_ok := h.handle(http.Request{ method: .options, url: p, header: trusted_hdr })
		assert r_ok.status_code == 204
		assert (r_ok.header.get(.access_control_allow_origin) or { '' }) == 'https://trusted.example.com'
		r_bad := h.handle(http.Request{ method: .options, url: p, header: evil_hdr })
		assert r_bad.status_code == 204
		assert !r_bad.header.contains(.access_control_allow_origin)
	}
	r_models_ok := h.handle(http.Request{ method: .get, url: '/v1/models', header: trusted_hdr })
	assert r_models_ok.status_code == 200
	assert (r_models_ok.header.get(.access_control_allow_origin) or { '' }) == 'https://trusted.example.com'
	r_models_bad := h.handle(http.Request{ method: .get, url: '/v1/models', header: evil_hdr })
	assert r_models_bad.status_code == 200
	assert !r_models_bad.header.contains(.access_control_allow_origin)
	r_sens_ok := h.handle(http.Request{ method: .get, url: '/admin/knobs', header: trusted_hdr })
	assert !r_sens_ok.header.contains(.access_control_allow_origin)
	os.unsetenv('ESV_CORS_ORIGIN')

	// /admin wrong HTTP methods -> 405 method_not_allowed
	r_admin_get := h.handle(http.Request{ method: .get, url: '/admin' })
	assert r_admin_get.status_code == 200
	assert (r_admin_get.header.get(.content_type) or { '' }).contains('text/html')

	for m in [http.Method.post, http.Method.delete, http.Method.put] {
		r_bad := h.handle(http.Request{ method: m, url: '/admin', header: auth, data: '{}' })
		assert r_bad.status_code == 405, 'expected 405 for ${m} /admin, got ${r_bad.status_code}'
		assert r_bad.body.contains('method_not_allowed')
		assert (r_bad.header.get(.access_control_allow_origin) or { '' }).len == 0
	}

	r_js_post := h.handle(http.Request{ method: .post, url: '/admin/app.js', header: auth })
	assert r_js_post.status_code == 405 && r_js_post.body.contains('method_not_allowed')

	r_realloc_get := h.handle(http.Request{ method: .get, url: '/admin/reallocate', header: auth })
	assert r_realloc_get.status_code == 405 && r_realloc_get.body.contains('method_not_allowed')

	r_bench_post := h.handle(http.Request{ method: .post, url: '/admin/benchmark', header: auth })
	assert r_bench_post.status_code == 405 && r_bench_post.body.contains('method_not_allowed')
}

// 4. WebSocket RFC 6455 codec & Sec-WebSocket-Accept vector
fn test_websocket_rfc6455_codec_and_handshake() {
	// RFC 6455 Section 1.3 test vector
	assert openai.ws_accept_key('dGhlIHNhbXBsZSBub25jZQ==') == 's3pPLMBiTxaQ9kYGzzhZRbK+xOo='
	assert openai.ws_accept_key('  dGhlIHNhbXBsZSBub25jZQ==  ') == 's3pPLMBiTxaQ9kYGzzhZRbK+xOo='

	// is_websocket_upgrade validation
	mut valid_hdr := http.new_header()
	valid_hdr.set(.upgrade, 'websocket')
	valid_hdr.set(.connection, 'keep-alive, Upgrade')
	valid_hdr.set_custom('Sec-WebSocket-Version', '13') or {}
	valid_hdr.set_custom('Sec-WebSocket-Key', 'dGhlIHNhbXBsZSBub25jZQ==') or {}
	assert infra.is_websocket_upgrade(http.Request{ method: .get, url: '/v1/responses', header: valid_hdr }, '/v1/responses')
	assert !infra.is_websocket_upgrade(http.Request{ method: .post, url: '/v1/responses', header: valid_hdr }, '/v1/responses')
	assert !infra.is_websocket_upgrade(http.Request{ method: .get, url: '/v1/messages', header: valid_hdr }, '/v1/messages')

	mut bad_ver_hdr := valid_hdr
	bad_ver_hdr.set_custom('Sec-WebSocket-Version', '12') or {}
	assert !infra.is_websocket_upgrade(http.Request{ method: .get, url: '/v1/responses', header: bad_ver_hdr }, '/v1/responses')

	// Full RFC 6455 frame codec session over loopback TCP
	_, mut h := ps_new_handler('api-secret', ps_mock_plain_infer)
	mut listener := net.listen_tcp(.ip, '127.0.0.1:0') or { panic('listen failed: ${err}') }
	defer {
		listener.close() or {}
	}
	addr := listener.addr() or { panic('addr failed: ${err}') }
	srv_done := chan bool{cap: 1}
	h.ensure_callbacks_bound()
	mut inf_ptr := h.infra_st
	spawn fn [mut listener, mut inf_ptr, srv_done] () {
		mut srv_conn := listener.accept() or {
			srv_done <- false
			return
		}
		infra.serve_tcp_conn(mut inf_ptr, mut srv_conn)
		srv_done <- true
	}()

	mut cli := net.dial_tcp(addr.str()) or { panic('dial failed: ${err}') }
	cli.set_read_timeout(10 * time.second)
	cli.set_write_timeout(10 * time.second)

	upgrade_req := 'GET /v1/responses HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\nAuthorization: Bearer api-secret\r\n\r\n'
	cli.write_string(upgrade_req) or { panic('write upgrade failed: ${err}') }

	mut reader := io.new_buffered_reader(reader: cli)
	defer {
		unsafe {
			reader.free()
		}
	}
	mut hdr_lines := []string{}
	for {
		line := reader.read_line() or { panic('read handshake failed: ${err}') }
		if line.len == 0 {
			break
		}
		hdr_lines << line
	}
	hdr_joined := hdr_lines.join('\n')
	assert hdr_joined.contains('101 Switching Protocols')
	assert hdr_joined.contains('Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=')

	// 1. Masked Ping (0x09) -> server replies with unmasked Pong (0x0a) echoing payload
	ping_payload := 'ping-rfc6455'.bytes()
	ps_ws_write_frame(mut cli, true, 0x09, true, 0, ping_payload) or { panic('write ping failed: ${err}') }
	pong_f := ps_ws_read_frame(mut reader) or { panic('read pong failed: ${err}') }
	assert pong_f.fin && !pong_f.masked
	assert pong_f.opcode == 0x0a, 'expected Pong (0x0a), got 0x${pong_f.opcode:02x}'
	assert pong_f.payload == ping_payload

	// 2. Unsolicited masked Pong (0x0a) -> ignored, connection remains healthy
	ps_ws_write_frame(mut cli, true, 0x0a, true, 0, 'unsolicited'.bytes()) or { panic('write pong failed: ${err}') }

	// 3. Extended length (>125 bytes, 16-bit length=126) masked Text frame -> server decodes & replies with >125-byte unmasked Text frames
	long_input := strings.repeat(`x`, 220)
	long_msg := '{"type":"response.create","stream_id":"ext126","generate":false,"store":false,"input":"${long_input}"}'
	assert long_msg.len > 125
	ps_ws_write_frame(mut cli, true, 0x01, true, 0, long_msg.bytes()) or { panic('write long text failed: ${err}') }
	mut saw_ext_reply := false
	for {
		f := ps_ws_read_frame(mut reader) or { panic('read ext126 reply failed: ${err}') }
		assert f.fin && !f.masked && f.opcode == 0x01
		if f.payload.len > 125 {
			saw_ext_reply = true
		}
		obj := (json2.decode[json2.Any](f.payload.bytestr()) or { panic('bad ws json') }).as_map()
		assert obj['stream_id']!.str() == 'ext126'
		if obj['type']!.str() == 'response.completed' {
			break
		}
	}
	assert saw_ext_reply, 'expected server to emit >125-byte extended length text frame'

	// 4. Fragmented masked Text frame (0x01 FIN=0 + 0x00 FIN=1) -> reassembled
	frag_full := '{"type":"response.create","stream_id":"frag1","generate":false,"store":false,"input":"hello fragmented"}'
	mid := frag_full.len / 2
	ps_ws_write_frame(mut cli, false, 0x01, true, 0, frag_full[..mid].bytes()) or { panic('write frag1 failed: ${err}') }
	ps_ws_write_frame(mut cli, true, 0x00, true, 0, frag_full[mid..].bytes()) or { panic('write frag2 failed: ${err}') }
	for {
		f := ps_ws_read_frame(mut reader) or { panic('read frag reply failed: ${err}') }
		assert f.opcode == 0x01
		obj := (json2.decode[json2.Any](f.payload.bytestr()) or { panic('bad frag ws json') }).as_map()
		assert obj['stream_id']!.str() == 'frag1'
		if obj['type']!.str() == 'response.completed' {
			break
		}
	}

	// 5. Clean Close (0x08, 1000) -> server echoes Close (0x08, 1000)
	ps_ws_write_frame(mut cli, true, 0x08, true, 0, [u8(0x03), 0xe8]) or { panic('write close failed: ${err}') }
	close_f := ps_ws_read_frame(mut reader) or { panic('read close failed: ${err}') }
	assert close_f.opcode == 0x08
	assert close_f.payload.len == 2 && close_f.payload[0] == 0x03 && close_f.payload[1] == 0xe8
	cli.close() or {}
	_ = <-srv_done

	// 6. Protocol error: unmasked client frame -> server sends Close 1002
	mut listener2 := net.listen_tcp(.ip, '127.0.0.1:0') or { panic('listen2 failed: ${err}') }
	defer {
		listener2.close() or {}
	}
	addr2 := listener2.addr() or { panic('addr2 failed: ${err}') }
	srv_done2 := chan bool{cap: 1}
	spawn fn [mut listener2, mut inf_ptr, srv_done2] () {
		mut srv_conn := listener2.accept() or {
			srv_done2 <- false
			return
		}
		infra.serve_tcp_conn(mut inf_ptr, mut srv_conn)
		srv_done2 <- true
	}()
	mut cli2 := net.dial_tcp(addr2.str()) or { panic('dial2 failed: ${err}') }
	cli2.set_read_timeout(5 * time.second)
	cli2.set_write_timeout(5 * time.second)
	cli2.write_string(upgrade_req) or { panic('write upgrade2 failed: ${err}') }
	mut reader2 := io.new_buffered_reader(reader: cli2)
	defer {
		unsafe {
			reader2.free()
		}
	}
	for {
		line := reader2.read_line() or { panic('read handshake2 failed: ${err}') }
		if line.len == 0 {
			break
		}
	}
	// Send unmasked client text frame (RFC 6455 violation)
	ps_ws_write_frame(mut cli2, true, 0x01, false, 0, '{}'.bytes()) or {}
	err_close := ps_ws_read_frame(mut reader2) or { panic('read protocol error close failed: ${err}') }
	assert err_close.opcode == 0x08
	assert err_close.payload.len == 2 && err_close.payload[0] == 0x03 && err_close.payload[1] == 0xea
	cli2.close() or {}
	_ = <-srv_done2
}

// 5. System One: >62 options handling & NaN/Inf sanitization
fn test_system_one_extended_options_and_nonfinite_sanitization() {
	mut cap := &PromptCapture{}
	capture_infer := fn [mut cap] (prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
		cap.record(prompt_tokens)
		_ = params
		_ = loop_dec
		return srv_http.InferenceResult{
			chunks:            ['A']
			completion_tokens: 1
			finish_reason:     'stop'
		}
	}
	_, mut h := ps_new_handler('api-secret', capture_infer)
	mut hdr := http.new_header(key: .authorization, value: 'Bearer api-secret')
	hdr.set(.content_type, 'application/json')

	// 1. >62 options (70 options) succeeds via extended single-byte printable ASCII markers
	mut opts70 := []string{cap: 70}
	for i := 0; i < 70; i++ {
		opts70 << '"opt_${i:02d}"'
	}
	payload70 := '{"state":"Pick the right category.","questions":{"cat":{"type":"choice","instructions":"Select one of 70 options.","options":[${opts70.join(',')}]}}}'
	r70 := h.handle(http.Request{
		method: .post
		url:    '/v1/systemone'
		header: hdr
		data:   payload70
	})
	assert r70.status_code == 200, '70-option choice failed: ${r70.status_code} ${r70.body}'
	obj70 := (json2.decode[json2.Any](r70.body) or { panic('bad 70-opt JSON: ${r70.body}') }).as_map()
	ans70 := obj70['answers']!.as_map()['cat']!.as_map()
	assert ans70['type']!.str() == 'choice'
	probs70 := ans70['probabilities']!.as_map()
	assert probs70.len == 70, 'expected 70 probabilities, got ${probs70.len}'
	mut sum70 := 0.0
	for _, pv in probs70 {
		pf := pv.f64()
		assert !math.is_nan(pf) && !math.is_inf(pf, 0), 'non-finite probability leaked'
		assert pf >= 0.0 && pf <= 1.0
		sum70 += pf
	}
	assert math.abs(sum70 - 1.0) < 0.01, '70-option probabilities sum=${sum70} != 1.0'
	conf70 := ans70['confidence']!.f64()
	assert !math.is_nan(conf70) && !math.is_inf(conf70, 0) && conf70 >= 0.0 && conf70 <= 1.0
	// Verify extended non-alphanumeric printable markers were emitted in the prompt (options 62..69)
	prompt70 := cap.last()
	assert prompt70.contains('opt_62') && prompt70.contains('opt_69')

	// 2. >90 options in no-tokenizer byte-ID mode (95 options) cleanly errors instead of fabricating vocab IDs
	mut opts95 := []string{cap: 95}
	for i := 0; i < 95; i++ {
		opts95 << '"opt_${i:02d}"'
	}
	payload95 := '{"state":"Too many markers for byte-ID mode.","questions":{"cat":{"type":"choice","instructions":"Pick one.","options":[${opts95.join(',')}]}}}'
	r95 := h.handle(http.Request{
		method: .post
		url:    '/v1/systemone'
		header: hdr
		data:   payload95
	})
	assert r95.status_code != 200, '95 options without tokenizer vocab should fail cleanly'
	assert r95.body.contains('insufficient distinct single-token choice markers')

	// 3. >255 options (256 options) rejected at schema validation with 422
	mut opts256 := []string{cap: 256}
	for i := 0; i < 256; i++ {
		opts256 << '"o${i}"'
	}
	payload256 := '{"state":"Over max options.","questions":{"cat":{"type":"choice","instructions":"Pick one.","options":[${opts256.join(',')}]}}}'
	r256 := h.handle(http.Request{
		method: .post
		url:    '/v1/systemone'
		header: hdr
		data:   payload256
	})
	assert r256.status_code == 422
	assert (r256.header.get_custom('X-System-One-Error-Code') or { '' }) == 'invalid_request'

	// 4. Non-finite JSON input rejection (NaN, Infinity, -Infinity, 1e309)
	for bad_num in ['{"x":NaN}', '{"x":Infinity}', '{"x":-Infinity}', '{"x":1e309}'] {
		mut failed := false
		openai.validate_system_one_json(bad_num) or { failed = true }
		assert failed, 'validate_system_one_json must reject ${bad_num}'
	}
	r_nan_in := h.handle(http.Request{
		method: .post
		url:    '/v1/systemone'
		header: hdr
		data:   '{"state":"test","x":NaN,"questions":{"q1":{"type":"noul","instructions":"ok?"}}}'
	})
	assert r_nan_in.status_code == 422
	assert (r_nan_in.header.get_custom('X-System-One-Error-Code') or { '' }) == 'invalid_request'

	// 5. System One extraction mode sanitizes NaN / Infinity / -Infinity numeric outputs
	_, mut h_ext := ps_new_handler('api-secret', ps_mock_nonfinite_extraction_infer)
	ext_payload := '{"model":"clairic","state":"Corrupt numbers.","fields":{"field_a":{"type":"number","decimals":2,"description":"NaN test"},"field_b":{"type":"number","decimals":2,"description":"+Inf test"},"field_c":{"type":"number","decimals":2,"description":"-Inf test"},"ok_num":{"type":"number","decimals":2,"description":"Valid number"}}}'
	r_ext := h_ext.handle(http.Request{
		method: .post
		url:    '/v1/systemone'
		header: hdr
		data:   ext_payload
	})
	assert r_ext.status_code == 200, 'extraction failed: ${r_ext.status_code} ${r_ext.body}'
	assert !r_ext.body.contains('NaN') && !r_ext.body.contains('Infinity')
		&& !r_ext.body.contains('inf') && !r_ext.body.contains('nan')
	ext_obj := (json2.decode[json2.Any](r_ext.body) or { panic('bad extraction JSON: ${r_ext.body}') }).as_map()
	flds := ext_obj['fields']!.as_map()
	assert math.abs(flds['ok_num']!.f64() - 42.57) < 0.001
	assert flds['field_a']! is json2.Null || flds['field_a']!.f64() == 0.0
	assert flds['field_b']! is json2.Null || flds['field_b']!.f64() == 0.0
	assert flds['field_c']! is json2.Null || flds['field_c']!.f64() == 0.0
}

fn test_p0_security_hardening_health_gating_nan_and_dns_rebinding_over_tcp() {
	_, mut h := ps_new_handler('api-secret', ps_mock_plain_infer)
	h.opts.host = '127.0.0.1'

	// 1. /health/ trailing slash returns 200 minimal JSON without leaking internals when unauthenticated
	r_health_slash := ps_send_raw_http1(mut h, 'GET /health/ HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n')
	assert r_health_slash.starts_with('HTTP/1.1 200'), 'expected 200 on /health/, got: ${r_health_slash}'
	assert r_health_slash.contains('{"status":"ok"}') && !r_health_slash.contains('served_name')

	// 2. Non-loopback Host on /v1/models over loopback-bound server -> 403 dns_rebinding_blocked
	r_rebind := ps_send_raw_http1(mut h, 'GET /v1/models HTTP/1.1\r\nHost: attacker.evil:8888\r\nAuthorization: Bearer api-secret\r\nConnection: close\r\n\r\n')
	assert r_rebind.starts_with('HTTP/1.1 403'), 'expected 403 on non-loopback Host, got: ${r_rebind}'
	assert r_rebind.contains('dns_rebinding_blocked')

	// 3. JSON NaN/Infinity rejected with 400 on /v1/chat/completions and /v1/kv/pivot
	nan_body := '{"model":"test","temperature":NaN,"messages":[{"role":"user","content":"hi"}]}'
	r_nan := ps_send_raw_http1(mut h, 'POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer api-secret\r\nContent-Length: ${nan_body.len}\r\nConnection: close\r\n\r\n${nan_body}')
	assert r_nan.starts_with('HTTP/1.1 400'), 'expected 400 for NaN JSON, got: ${r_nan}'

	inf_body := '{"split_layer":1,"prefill_load":Infinity}'
	r_inf := ps_send_raw_http1(mut h, 'POST /v1/kv/pivot HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer api-secret\r\nContent-Length: ${inf_body.len}\r\nConnection: close\r\n\r\n${inf_body}')
	assert r_inf.starts_with('HTTP/1.1 400'), 'expected 400 for Infinity JSON, got: ${r_inf}'
}
