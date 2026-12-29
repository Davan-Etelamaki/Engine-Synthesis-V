// Scope: Adversarial OpenAI completions, responses, request runner, and HTTP chunked transport tests.
// Targets: array prompts, stop trimming, error propagation, malformed chunked/percent encoding, and SSE think.
// Invariants: clean rejection of malformed framing and path traversal, and complete SSE lifecycle closure.
module integration

import cognition.parser
import cognition.policy
import config
import contracts
import es_cli
import json2
import kv.core
import net
import net.http
import scheduler.core as sched_core
import server.http as srv_http
import server.infra
import strings
import time
import tokenizer

#include <sys/socket.h>

fn C.shutdown(sockfd int, how int) int

fn adv_tool_parser_hooks() infra.ToolParserHooks {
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

fn adv_new_handler(infer ?srv_http.InferenceHook) (&config.ConfigStore, srv_http.Handler) {
	assert !es_cli.maybe_run_cli_tool(['--serve'])
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
	})
	mut pt := core.new_page_table(32, 256, true, true)
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		infer_fn:          infer
		tool_parser_hooks: adv_tool_parser_hooks()
	})
	return cs, h
}

fn adv_send_raw_http1(mut h srv_http.Handler, raw_req string, half_close_write bool) string {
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
	if half_close_write {
		// Half-close write side (SHUT_WR = 1) so server sees EOF on read
		// while we can still read its HTTP error response.
		C.shutdown(cli.sock.handle, 1)
	}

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

fn adv_post(url string, body string) http.Request {
	mut hdr := http.new_header(key: .content_type, value: 'application/json')
	return http.Request{
		method: .post
		url:    url
		header: hdr
		data:   body
	}
}

// =========================================================================
// 1. openai_completions.v (/v1/completions)
// =========================================================================

fn test_completions_string_prompt_echo_and_suffix() {
	_, mut h := adv_new_handler(fn (prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
		_ = prompt_tokens
		_ = params
		_ = loop_dec
		return srv_http.InferenceResult{
			chunks:            [' world']
			completion_tokens: 1
			finish_reason:     'stop'
		}
	})

	// Basic string prompt
	r1 := h.handle(adv_post('/v1/completions', '{"model":"test-model","prompt":"Hello"}'))
	assert r1.status_code == 200, 'expected 200, got ${r1.status_code}: ${r1.body}'
	m1 := infra.decode_json_object(r1.body) or { panic('bad json: ${err}') }
	assert (m1['object'] or { json2.Any('') }).str() == 'text_completion'
	c1 := (m1['choices'] or { json2.Any([]json2.Any{}) }).as_array()
	assert c1.len == 1
	assert (c1[0].as_map()['text'] or { json2.Any('') }).str() == ' world'

	// echo: true
	r2 := h.handle(adv_post('/v1/completions', '{"model":"test-model","prompt":"Hello","echo":true}'))
	assert r2.status_code == 200
	m2 := infra.decode_json_object(r2.body) or { panic('bad json: ${err}') }
	c2 := (m2['choices'] or { json2.Any([]json2.Any{}) }).as_array()
	assert (c2[0].as_map()['text'] or { json2.Any('') }).str() == 'Hello world', 'echo:true must prepend prompt, got: ${r2.body}'

	// suffix
	r3 := h.handle(adv_post('/v1/completions', '{"model":"test-model","prompt":"Hello","suffix":" [END]"}'))
	assert r3.status_code == 200
	m3 := infra.decode_json_object(r3.body) or { panic('bad json: ${err}') }
	c3 := (m3['choices'] or { json2.Any([]json2.Any{}) }).as_array()
	assert (c3[0].as_map()['text'] or { json2.Any('') }).str() == ' world [END]', 'suffix must be appended, got: ${r3.body}'

	// Both echo: true and suffix
	r4 := h.handle(adv_post('/v1/completions', '{"model":"test-model","prompt":"Hello","echo":true,"suffix":"!"}'))
	assert r4.status_code == 200
	m4 := infra.decode_json_object(r4.body) or { panic('bad json: ${err}') }
	c4 := (m4['choices'] or { json2.Any([]json2.Any{}) }).as_array()
	assert (c4[0].as_map()['text'] or { json2.Any('') }).str() == 'Hello world!', 'echo+suffix mismatch: ${r4.body}'
}

fn test_completions_array_of_prompts() {
	mut call_idx := 0
	mut call_idx_ptr := &call_idx
	_, mut h := adv_new_handler(fn [mut call_idx_ptr] (prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
		_ = params
		_ = loop_dec
		unsafe {
			*call_idx_ptr += 1
		}
		// Distinguish prompts by byte length ("p1" = 2 bytes, "prompt_two" = 10 bytes)
		out := if prompt_tokens.len == 2 { '-ans1' } else { '-ans2' }
		return srv_http.InferenceResult{
			chunks:            [out]
			completion_tokens: 2
			finish_reason:     'stop'
		}
	})

	r := h.handle(adv_post('/v1/completions', '{"model":"test-model","prompt":["p1","prompt_two"],"echo":true,"suffix":"."}'))
	assert r.status_code == 200, 'expected 200, got ${r.status_code}: ${r.body}'
	assert call_idx == 2, 'infer_fn must be invoked once per prompt, got ${call_idx}'
	m := infra.decode_json_object(r.body) or { panic('bad json: ${err}') }
	choices := (m['choices'] or { json2.Any([]json2.Any{}) }).as_array()
	assert choices.len == 2, 'expected 2 choices for 2 prompts, got ${choices.len}: ${r.body}'
	ch0 := choices[0].as_map()
	ch1 := choices[1].as_map()
	assert (ch0['index'] or { json2.Any(-1) }).int() == 0
	assert (ch1['index'] or { json2.Any(-1) }).int() == 1
	assert (ch0['text'] or { json2.Any('') }).str() == 'p1-ans1.'
	assert (ch1['text'] or { json2.Any('') }).str() == 'prompt_two-ans2.'
	usage := (m['usage'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	assert (usage['prompt_tokens'] or { json2.Any(0) }).int() == 12
	assert (usage['completion_tokens'] or { json2.Any(0) }).int() == 4
	assert (usage['total_tokens'] or { json2.Any(0) }).int() == 16
}

fn test_completions_max_tokens_zero_and_negative() {
	mut calls := 0
	mut calls_ptr := &calls
	_, mut h := adv_new_handler(fn [mut calls_ptr] (prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
		_ = prompt_tokens
		_ = params
		_ = loop_dec
		unsafe {
			*calls_ptr += 1
		}
		return srv_http.InferenceResult{
			chunks:            ['SHOULD_NOT_GENERATE']
			completion_tokens: 5
			finish_reason:     'stop'
		}
	})

	// max_tokens: 0 must not generate any completion tokens
	r0 := h.handle(adv_post('/v1/completions', '{"model":"test-model","prompt":"Hello","max_tokens":0}'))
	assert r0.status_code == 200, 'expected 200, got ${r0.status_code}: ${r0.body}'
	assert calls == 0, 'max_tokens:0 must not invoke generation, got ${calls} calls'
	m0 := infra.decode_json_object(r0.body) or { panic('bad json: ${err}') }
	c0 := (m0['choices'] or { json2.Any([]json2.Any{}) }).as_array()[0].as_map()
	assert (c0['text'] or { json2.Any('x') }).str() == ''
	assert (c0['finish_reason'] or { json2.Any('') }).str() == 'length'
	u0 := (m0['usage'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	assert (u0['completion_tokens'] or { json2.Any(-1) }).int() == 0
	assert (u0['prompt_tokens'] or { json2.Any(0) }).int() == 5

	// max_tokens: 0 with echo: true and suffix
	r1 := h.handle(adv_post('/v1/completions', '{"model":"test-model","prompt":"Hello","max_tokens":0,"echo":true,"suffix":"!"}'))
	assert r1.status_code == 200
	assert calls == 0
	m1 := infra.decode_json_object(r1.body) or { panic('bad json: ${err}') }
	c1 := (m1['choices'] or { json2.Any([]json2.Any{}) }).as_array()[0].as_map()
	assert (c1['text'] or { json2.Any('') }).str() == 'Hello!'

	// Negative max_tokens -> 400
	r_neg := h.handle(adv_post('/v1/completions', '{"model":"test-model","prompt":"Hello","max_tokens":-3}'))
	assert r_neg.status_code == 400, 'expected 400 for negative max_tokens, got ${r_neg.status_code}'
}

fn test_completions_stop_sequences_single_and_array() {
	_, mut h := adv_new_handler(fn (prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
		_ = prompt_tokens
		_ = params
		_ = loop_dec
		return srv_http.InferenceResult{
			chunks:            ['alpha ', 'END_', 'TAG', ' trailing']
			completion_tokens: 4
			finish_reason:     'stop'
		}
	})

	// Single string stop split across chunks
	r1 := h.handle(adv_post('/v1/completions', '{"model":"test-model","prompt":"Go","stop":"END_TAG"}'))
	assert r1.status_code == 200
	m1 := infra.decode_json_object(r1.body) or { panic('bad json: ${err}') }
	c1 := (m1['choices'] or { json2.Any([]json2.Any{}) }).as_array()[0].as_map()
	assert (c1['text'] or { json2.Any('') }).str() == 'alpha ', 'split single stop not stripped: ${r1.body}'
	assert (c1['finish_reason'] or { json2.Any('') }).str() == 'stop'

	// Array of stop sequences
	r2 := h.handle(adv_post('/v1/completions', '{"model":"test-model","prompt":"Go","stop":["###","END_TAG"]}'))
	assert r2.status_code == 200
	m2 := infra.decode_json_object(r2.body) or { panic('bad json: ${err}') }
	c2 := (m2['choices'] or { json2.Any([]json2.Any{}) }).as_array()[0].as_map()
	assert (c2['text'] or { json2.Any('') }).str() == 'alpha ', 'split array stop not stripped: ${r2.body}'
	assert (c2['finish_reason'] or { json2.Any('') }).str() == 'stop'
}

fn test_completions_streaming_sse_and_done() {
	_, mut h := adv_new_handler(fn (prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
		_ = prompt_tokens
		_ = params
		_ = loop_dec
		return srv_http.InferenceResult{
			chunks:            ['one ', 'two']
			completion_tokens: 2
			finish_reason:     'stop'
		}
	})

	// Non-TCP handler path with stream: true
	r := h.handle(adv_post('/v1/completions', '{"model":"test-model","prompt":"Hi ","echo":true,"suffix":"!","stream":true}'))
	assert r.status_code == 200
	assert (r.header.get(.content_type) or { '' }).contains('text/event-stream')
	assert r.body.contains('"text":"Hi "')
	assert r.body.contains('"text":"one "')
	assert r.body.contains('"text":"two"')
	assert r.body.contains('"text":"!"')
	assert r.body.trim_space().ends_with('data: [DONE]'), 'SSE stream must end with data: [DONE], got:\n${r.body}'

	// Live TCP streaming path (stream_completions_map)
	body := '{"model":"test-model","prompt":["A","B"],"echo":true,"suffix":"!","stream":true}'
	raw_req := 'POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
	raw_resp := adv_send_raw_http1(mut h, raw_req, false)
	assert raw_resp.starts_with('HTTP/1.1 200 OK'), 'expected 200 OK, got:\n${raw_resp}'
	assert raw_resp.contains('Content-Type: text/event-stream')
	assert raw_resp.contains('"index":0')
	assert raw_resp.contains('"index":1')
	assert raw_resp.contains('data: [DONE]')
}

fn test_completions_invalid_json_and_missing_prompt() {
	_, mut h := adv_new_handler(fn (prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
		_ = prompt_tokens
		_ = params
		_ = loop_dec
		return srv_http.InferenceResult{
			chunks:            ['ok']
			completion_tokens: 1
		}
	})

	// Invalid JSON -> 400
	r_bad := h.handle(adv_post('/v1/completions', '{not-json'))
	assert r_bad.status_code == 400

	// Missing prompt -> 400
	r_miss := h.handle(adv_post('/v1/completions', '{"model":"test-model","max_tokens":5}'))
	assert r_miss.status_code == 400, 'missing prompt must return 400, got ${r_miss.status_code}: ${r_miss.body}'

	// Null prompt -> 400
	r_null := h.handle(adv_post('/v1/completions', '{"model":"test-model","prompt":null}'))
	assert r_null.status_code == 400, 'null prompt must return 400, got ${r_null.status_code}'

	// Empty array prompt -> 400
	r_empty := h.handle(adv_post('/v1/completions', '{"model":"test-model","prompt":[]}'))
	assert r_empty.status_code == 400, 'empty array prompt must return 400, got ${r_empty.status_code}'

	// Object prompt -> 400
	r_obj := h.handle(adv_post('/v1/completions', '{"model":"test-model","prompt":{"a":1}}'))
	assert r_obj.status_code == 400, 'object prompt must return 400, got ${r_obj.status_code}'

	// Missing prompt with stream:true over live TCP -> 400 (NOT 200 SSE)
	body := '{"model":"test-model","stream":true}'
	raw_req := 'POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
	raw_resp := adv_send_raw_http1(mut h, raw_req, false)
	assert raw_resp.starts_with('HTTP/1.1 400'), 'streaming missing prompt must return 400, got:\n${raw_resp}'
}

// =========================================================================
// 2. openai_responses.v (/v1/responses)
// =========================================================================

fn test_responses_function_call_and_output_multiturn() {
	mut turn := 0
	mut turn_ptr := &turn
	mut seen_prompts := []string{}
	mut seen_ptr := &seen_prompts
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
		api_key:     'adv-test-key'
	})
	mut pt := core.new_page_table(32, 256, true, true)
	mut h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		api_key:           'adv-test-key'
		tool_parser_hooks: adv_tool_parser_hooks()
		infer_fn:          fn [mut turn_ptr, mut seen_ptr] (prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
		_ = params
		_ = loop_dec
		// Decode fallback byte-IDs (b + 1) back to string to inspect rendered prompt
		mut bytes := []u8{cap: prompt_tokens.len}
		for tid in prompt_tokens {
			if tid > 0 && tid <= 256 {
				bytes << u8(tid - 1)
			}
		}
		pstr := bytes.bytestr()
		unsafe {
			*turn_ptr += 1
			*seen_ptr << pstr
		}
		cur := unsafe { *turn_ptr }
		if cur == 1 {
			return srv_http.InferenceResult{
				chunks:            ['<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>']
				completion_tokens: 12
				finish_reason:     'stop'
			}
		}
		return srv_http.InferenceResult{
			chunks:            ['It is 22C in Paris.']
			completion_tokens: 6
			finish_reason:     'stop'
		}
	}
	})

	mut post_hdr := http.new_header(key: .content_type, value: 'application/json')
	post_hdr.set(.authorization, 'Bearer adv-test-key')

	// Turn 1: model emits function_call
	req1 := '{"model":"test-model","enable_thinking":false,"input":"Weather in Paris?","store":true,"tools":[{"type":"function","name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}]}'
	r1 := h.handle(http.Request{ method: .post, url: '/v1/responses', header: post_hdr, data: req1 })
	assert r1.status_code == 200, 'turn 1 failed: ${r1.status_code} ${r1.body}'
	m1 := infra.decode_json_object(r1.body) or { panic('bad json: ${err}') }
	resp1_id := (m1['id'] or { json2.Any('') }).str()
	assert resp1_id.starts_with('resp_')
	assert (m1['status'] or { json2.Any('') }).str() == 'completed'
	out1 := (m1['output'] or { json2.Any([]json2.Any{}) }).as_array()
	mut fc_call_id := ''
	for item in out1 {
		im := item.as_map()
		if (im['type'] or { json2.Any('') }).str() == 'function_call' {
			assert (im['name'] or { json2.Any('') }).str() == 'get_weather'
			assert (im['arguments'] or { json2.Any('') }).str().contains('Paris')
			fc_call_id = (im['call_id'] or { json2.Any('') }).str()
		}
	}
	assert fc_call_id.len > 0, 'turn 1 must emit function_call item with call_id: ${r1.body}'

	// Turn 2: continuation via previous_response_id + function_call_output
	req2 := '{"model":"test-model","enable_thinking":false,"previous_response_id":${infra.jstr(resp1_id)},"input":[{"type":"function_call_output","call_id":${infra.jstr(fc_call_id)},"output":"{\\"temp_c\\":22}"}]}'
	r2 := h.handle(http.Request{ method: .post, url: '/v1/responses', header: post_hdr, data: req2 })
	assert r2.status_code == 200, 'turn 2 failed: ${r2.status_code} ${r2.body}'
	m2 := infra.decode_json_object(r2.body) or { panic('bad json: ${err}') }
	assert (m2['previous_response_id'] or { json2.Any('') }).str() == resp1_id
	assert (m2['status'] or { json2.Any('') }).str() == 'completed'
	assert (m2['output_text'] or { json2.Any('') }).str() == 'It is 22C in Paris.'
	assert seen_prompts.len == 2
	// Turn 2 rendered prompt must carry turn 1 user prompt, function call, and tool output
	assert seen_prompts[1].contains('Weather in Paris?')
	assert seen_prompts[1].contains('get_weather')
	assert seen_prompts[1].contains('temp_c')

	// Turn 3: explicit stateless function_call + function_call_output array
	req3 := '{"model":"test-model","enable_thinking":false,"input":[{"role":"user","content":"Check Lyon"},{"type":"function_call","call_id":"call_manual_1","name":"get_weather","arguments":"{\\"city\\":\\"Lyon\\"}"},{"type":"function_call_output","call_id":"call_manual_1","output":"sunny"}]}'
	r3 := h.handle(http.Request{ method: .post, url: '/v1/responses', header: post_hdr, data: req3 })
	assert r3.status_code == 200, 'stateless continuation failed: ${r3.status_code} ${r3.body}'
	assert seen_prompts.len == 3
	assert seen_prompts[2].contains('Check Lyon')
	assert seen_prompts[2].contains('sunny')
}

fn test_responses_missing_previous_response_id() {
	_, mut h := adv_new_handler(fn (_p []u32, _s policy.SamplerParams, _l policy.LoopDecision) srv_http.InferenceResult {
		return srv_http.InferenceResult{}
	})
	r := h.handle(adv_post('/v1/responses', '{"model":"test-model","previous_response_id":"resp_nonexistent_999","input":"continue"}'))
	assert r.status_code == 400 || r.status_code == 404, 'expected 400 or 404, got ${r.status_code}: ${r.body}'
	m := infra.decode_json_object(r.body) or { panic('bad json: ${err}') }
	err_obj := (m['error'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	assert (err_obj['code'] or { json2.Any('') }).str() == 'previous_response_not_found'
}

fn test_responses_max_output_tokens_incomplete() {
	_, mut h := adv_new_handler(fn (prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
		_ = prompt_tokens
		_ = params
		_ = loop_dec
		return srv_http.InferenceResult{
			chunks:            ['tok1 ', 'tok2 ', 'tok3']
			completion_tokens: 3
			finish_reason:     'length'
		}
	})

	// Non-streaming incomplete
	r := h.handle(adv_post('/v1/responses', '{"model":"test-model","enable_thinking":false,"input":"write a poem","max_output_tokens":3}'))
	assert r.status_code == 200, 'expected 200, got ${r.status_code}: ${r.body}'
	m := infra.decode_json_object(r.body) or { panic('bad json: ${err}') }
	assert (m['status'] or { json2.Any('') }).str() == 'incomplete', 'expected incomplete status: ${r.body}'
	inc := (m['incomplete_details'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	assert (inc['reason'] or { json2.Any('') }).str() == 'max_output_tokens'

	// Streaming incomplete
	rs := h.handle(adv_post('/v1/responses', '{"model":"test-model","enable_thinking":false,"input":"write a poem","max_output_tokens":3,"stream":true}'))
	assert rs.status_code == 200
	assert rs.body.contains('event: response.created\n')
	assert rs.body.contains('event: response.in_progress\n')
	assert rs.body.contains('event: response.output_text.delta\n')
	assert rs.body.contains('event: response.output_text.done\n')
	assert rs.body.contains('event: response.incomplete\n')
	assert !rs.body.contains('event: response.completed\n')
	assert rs.body.contains('"reason":"max_output_tokens"')
}

fn test_responses_streaming_sse_lifecycle() {
	_, mut h := adv_new_handler(fn (prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
		_ = prompt_tokens
		_ = params
		_ = loop_dec
		return srv_http.InferenceResult{
			chunks:            ['Hello', ', ', 'world!']
			completion_tokens: 3
			finish_reason:     'stop'
		}
	})

	r := h.handle(adv_post('/v1/responses', '{"model":"test-model","enable_thinking":false,"input":"greet","stream":true}'))
	assert r.status_code == 200
	assert (r.header.get(.content_type) or { '' }).contains('text/event-stream')

	mut events := []string{}
	mut seqs := []int{}
	for block in r.body.split('\n\n') {
		b := block.trim_space()
		if b.len == 0 {
			continue
		}
		mut ev_name := ''
		mut data_str := ''
		for line in b.split('\n') {
			if line.starts_with('event: ') {
				ev_name = line['event: '.len..].trim_space()
			} else if line.starts_with('data: ') {
				data_str = line['data: '.len..].trim_space()
			}
		}
		if ev_name.len > 0 {
			events << ev_name
			dm := infra.decode_json_object(data_str) or { panic('bad SSE JSON for ${ev_name}: ${err}') }
			seqs << (dm['sequence_number'] or { json2.Any(-1) }).int()
		}
	}

	expected_order := [
		'response.created',
		'response.in_progress',
		'response.output_item.added',
		'response.content_part.added',
		'response.output_text.delta',
		'response.output_text.delta',
		'response.output_text.delta',
		'response.output_text.done',
		'response.content_part.done',
		'response.output_item.done',
		'response.completed',
	]
	assert events == expected_order, 'unexpected SSE lifecycle order:\ngot:  ${events}\nwant: ${expected_order}'
	for i, sn in seqs {
		assert sn == i, 'sequence_number must be monotonic 0..N, got ${sn} at index ${i}'
	}

	// Also verify over live loopback TCP (stream_responses_map)
	body := '{"model":"test-model","enable_thinking":false,"input":"greet","stream":true}'
	raw_req := 'POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
	raw_resp := adv_send_raw_http1(mut h, raw_req, false)
	assert raw_resp.starts_with('HTTP/1.1 200 OK')
	assert raw_resp.contains('event: response.created\n')
	assert raw_resp.contains('event: response.in_progress\n')
	assert raw_resp.contains('event: response.output_text.delta\n')
	assert raw_resp.contains('event: response.output_text.done\n')
	assert raw_resp.contains('event: response.completed\n')
	assert raw_resp.contains('"output_text":"Hello, world!"')
	assert raw_resp.contains('Transfer-Encoding: chunked')
	assert raw_resp.ends_with('0\r\n\r\n')
}

// =========================================================================
// 3. request_runner.v
// =========================================================================

fn test_request_runner_split_stop_sequence_trimming() {
	// 3A. Non-streaming hook path: "END_TAG" split across "END_" + "TAG"
	_, mut h1 := adv_new_handler(fn (prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
		_ = prompt_tokens
		_ = params
		_ = loop_dec
		return srv_http.InferenceResult{
			chunks:            ['Hello ', 'END_', 'TAG', ' MUST_NOT_APPEAR']
			completion_tokens: 4
			finish_reason:     'stop'
		}
	})
	mut params := policy.normalize_sampler_params(policy.SamplerParams{
		max_tokens: 32
		stop:       ['END_TAG']
	})
	loop_dec := policy.LoopDecision{
		enable_thinking: false
		passes:          1
	}
	deltas, _, _, _, _, fin1, _, _, matched1 := h1.run_scheduled_request_with_meta('hi', &params,
		loop_dec, false, '', '', &infra.RequestForwardExtras{})
	mut out1 := strings.new_builder(64)
	for d in deltas {
		out1.write_string(d.content)
	}
	assert out1.str() == 'Hello ', 'non-stream split stop leaked: ${out1.str()}'
	assert fin1 == 'stop'
	assert matched1 == 'END_TAG', 'expected matched_stop=END_TAG, got ${matched1}'

	// 3B. Streaming hook path: "END_TAG" split across 3 tokens "EN" + "D_" + "TAG"
	_, mut h2 := adv_new_handler(fn (prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
		_ = prompt_tokens
		_ = params
		_ = loop_dec
		return srv_http.InferenceResult{
			chunks:            ['Part1 ', 'EN', 'D_', 'TAG', ' LEAKED']
			completion_tokens: 5
			finish_reason:     'stop'
		}
	})
	mut s_out := strings.new_builder(64)
	mut s_out_ptr := &s_out
	_, _, _, _, fin2, _, matched2, _ := h2.stream_scheduled_request_with_cache('hi', &params, loop_dec,
		false, '', '', &infra.RequestForwardExtras{}, fn (_ int) bool {
		return true
	}, fn [mut s_out_ptr] (d parser.StreamDelta) bool {
		s_out_ptr.write_string(d.content)
		return true
	})
	assert s_out.str() == 'Part1 ', 'stream split stop leaked: ${s_out.str()}'
	assert fin2 == 'stop'
	assert matched2 == 'END_TAG', 'expected stream matched_stop=END_TAG, got ${matched2}'

	// 3C. False-alarm partial prefix at EOF must be flushed, not dropped!
	_, mut h3 := adv_new_handler(fn (prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
		_ = prompt_tokens
		_ = params
		_ = loop_dec
		return srv_http.InferenceResult{
			chunks:            ['Keep ', 'END_']
			completion_tokens: 2
			finish_reason:     'stop'
		}
	})
	mut f_out := strings.new_builder(64)
	mut f_out_ptr := &f_out
	_, _, _, _, _, _, matched3, _ := h3.stream_scheduled_request_with_cache('hi', &params, loop_dec,
		false, '', '', &infra.RequestForwardExtras{}, fn (_ int) bool {
		return true
	}, fn [mut f_out_ptr] (d parser.StreamDelta) bool {
		f_out_ptr.write_string(d.content)
		return true
	})
	assert f_out.str() == 'Keep END_', 'partial stop prefix at EOF must flush, got: ${f_out.str()}'
	assert matched3 == ''

	// 3D. Non-owner scheduler forward_fn path: verify generation STOPS early when "END_" + "TAG" completes!
	mut fwd_steps := 0
	mut fwd_steps_ptr := &fwd_steps
	tok_seq := [u32(10), u32(11), u32(12), u32(13), u32(14)]
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
	})
	mut pt := core.new_page_table(32, 256, true, true)
	mut h4 := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		forward_fn: fn [mut fwd_steps_ptr, tok_seq] (inp sched_core.ForwardVerifyInput) !sched_core.ForwardVerifyOutput {
			if inp.is_prefill {
				return sched_core.ForwardVerifyOutput{}
			}
			idx := unsafe { *fwd_steps_ptr }
			unsafe {
				*fwd_steps_ptr = idx + 1
			}
			tid := if idx < tok_seq.len { tok_seq[idx] } else { u32(14) }
			return sched_core.ForwardVerifyOutput{
				accepted_count: 0
				next_token:     tid
			}
		}
	})
	// Stop owner loop cleanly before exercising the non-owner has_sched_fwd branch
	if h4.owner != unsafe { nil } {
		h4.owner.stop()
		h4.owner = unsafe { nil }
	}
	h4.tok = tokenizer.new_bpe_tokenizer({
		'Hi':    u32(10)
		'END_':  u32(11)
		'TAG':   u32(12)
		'EXTRA': u32(13)
		'MORE':  u32(14)
	}, []string{}, map[string]u32{})

	d4, _, _, _, _, fin4, _, _, matched4 := h4.run_scheduled_request_with_meta('Hi', &params,
		loop_dec, false, '', '', &infra.RequestForwardExtras{})
	mut out4 := strings.new_builder(64)
	for d in d4 {
		out4.write_string(d.content)
	}
	assert out4.str() == 'Hi', 'scheduler path split stop leaked: ${out4.str()}'
	assert fin4 == 'stop'
	assert matched4 == 'END_TAG'
	// Must have stopped after step 3 ('Hi', 'END_', 'TAG') instead of running all 32 max_tokens!
	assert fwd_steps <= 4, 'scheduler path did not stop on split stop sequence; ran ${fwd_steps} steps'
}

fn test_request_runner_error_propagation_and_midstream_cancellation() {
	loop_dec := policy.LoopDecision{
		enable_thinking: false
		passes:          1
	}

	// 1. Error propagation from infer_fn must NOT be masked by comp_toks >= max_tokens
	_, mut h_err := adv_new_handler(fn (prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
		_ = prompt_tokens
		_ = params
		_ = loop_dec
		return srv_http.InferenceResult{
			chunks:            ['partial']
			completion_tokens: 1
			finish_reason:     'error'
		}
	})
	p1 := policy.normalize_sampler_params(policy.SamplerParams{
		max_tokens: 1
	})
	_, _, _, _, _, fin_err1, _, _, _ := h_err.run_scheduled_request_with_meta('hi', &p1, loop_dec,
		false, '', '', &infra.RequestForwardExtras{})
	assert fin_err1 == 'error', 'non-stream error finish_reason was masked as: ${fin_err1}'

	_, _, _, _, fin_err2, _, _, _ := h_err.stream_scheduled_request_with_cache('hi', &p1, loop_dec,
		false, '', '', &infra.RequestForwardExtras{}, fn (_ int) bool {
		return true
	}, fn (_ parser.StreamDelta) bool {
		return true
	})
	assert fin_err2 == 'error', 'stream error finish_reason was masked as: ${fin_err2}'

	// 2. Error propagation from forward_fn returning error in non-owner scheduler path
	mut cs_e := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
	})
	mut pt_e := core.new_page_table(32, 256, true, true)
	mut h_fwd_err := srv_http.new_handler(mut cs_e, mut pt_e, srv_http.ServerOptions{
		forward_fn: fn (inp sched_core.ForwardVerifyInput) !sched_core.ForwardVerifyOutput {
			_ = inp
			return error('simulated cuda fault')
		}
	})
	if h_fwd_err.owner != unsafe { nil } {
		h_fwd_err.owner.stop()
		h_fwd_err.owner = unsafe { nil }
	}
	p5 := policy.normalize_sampler_params(policy.SamplerParams{
		max_tokens: 5
	})
	_, _, _, _, _, fin_fe1, _, _, _ := h_fwd_err.run_scheduled_request_with_meta('hi', &p5,
		loop_dec, false, '', '', &infra.RequestForwardExtras{})
	assert fin_fe1 == 'fault' || fin_fe1 == 'error', 'forward_fn error must propagate as fault/error (non-stream), got: ${fin_fe1}'

	_, _, _, _, fin_fe2, _, _, _ := h_fwd_err.stream_scheduled_request_with_cache('hi', &p5, loop_dec,
		false, '', '', &infra.RequestForwardExtras{}, fn (_ int) bool {
		return true
	}, fn (_ parser.StreamDelta) bool {
		return true
	})
	assert fin_fe2 == 'fault' || fin_fe2 == 'error', 'forward_fn error must propagate as fault/error (stream), got: ${fin_fe2}'

	// 3. Mid-stream cancellation via on_delta returning false (hook path)
	_, mut h_can := adv_new_handler(fn (prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
		_ = prompt_tokens
		_ = params
		_ = loop_dec
		return srv_http.InferenceResult{
			chunks:            ['c1', 'c2', 'c3', 'c4', 'c5']
			completion_tokens: 5
			finish_reason:     'stop'
		}
	})
	mut got_chunks := []string{}
	mut got_ptr := &got_chunks
	_, _, _, _, fin_can, _, _, _ := h_can.stream_scheduled_request_with_cache('hi', &p5, loop_dec,
		false, '', '', &infra.RequestForwardExtras{}, fn (_ int) bool {
		return true
	}, fn [mut got_ptr] (d parser.StreamDelta) bool {
		if d.content.len > 0 {
			unsafe {
				*got_ptr << d.content
			}
			if unsafe { (*got_ptr).len >= 2 } {
				return false
			}
		}
		return true
	})
	assert got_chunks == ['c1', 'c2'], 'cancellation must stop emitting deltas immediately, got: ${got_chunks}'
	assert fin_can == 'cancelled', 'expected finish_reason=cancelled on mid-stream abort, got: ${fin_can}'

	// 4. Early cancellation when on_start returns false must not invoke hook or on_delta
	mut hook_ran := false
	mut hook_ran_ptr := &hook_ran
	_, mut h_start_can := adv_new_handler(fn [mut hook_ran_ptr] (prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
		_ = prompt_tokens
		_ = params
		_ = loop_dec
		unsafe {
			*hook_ran_ptr = true
		}
		return srv_http.InferenceResult{
			chunks:            ['never']
			completion_tokens: 1
		}
	})
	mut delta_ran := false
	mut delta_ran_ptr := &delta_ran
	_, _, _, _, fin_sc, _, _, _ := h_start_can.stream_scheduled_request_with_cache('hi', &p5, loop_dec,
		false, '', '', &infra.RequestForwardExtras{}, fn (_ int) bool {
		return false
	}, fn [mut delta_ran_ptr] (_ parser.StreamDelta) bool {
		unsafe {
			*delta_ran_ptr = true
		}
		return true
	})
	assert !hook_ran, 'on_start returning false must skip infer_fn'
	assert !delta_ran, 'on_start returning false must not invoke on_delta'
	assert fin_sc == 'cancelled'

	// 5. Mid-stream cancellation in non-owner forward_fn scheduler path
	mut sched_steps := 0
	mut sched_steps_ptr := &sched_steps
	mut cs_c := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
	})
	mut pt_c := core.new_page_table(32, 256, true, true)
	mut h_sched_can := srv_http.new_handler(mut cs_c, mut pt_c, srv_http.ServerOptions{
		forward_fn: fn [mut sched_steps_ptr] (inp sched_core.ForwardVerifyInput) !sched_core.ForwardVerifyOutput {
			_ = inp
			unsafe {
				*sched_steps_ptr += 1
			}
			return sched_core.ForwardVerifyOutput{
				accepted_count: 0
				next_token:     u32(10)
			}
		}
	})
	if h_sched_can.owner != unsafe { nil } {
		h_sched_can.owner.stop()
		h_sched_can.owner = unsafe { nil }
	}
	h_sched_can.tok = tokenizer.new_bpe_tokenizer({
		'x': u32(10)
	}, []string{}, map[string]u32{})
	p20 := policy.normalize_sampler_params(policy.SamplerParams{
		max_tokens: 20
	})
	mut recv_n := 0
	mut recv_n_ptr := &recv_n
	_, _, _, _, fin_sched_can, _, _, _ := h_sched_can.stream_scheduled_request_with_cache('x', &p20,
		loop_dec, false, '', '', &infra.RequestForwardExtras{}, fn (_ int) bool {
		return true
	}, fn [mut recv_n_ptr] (d parser.StreamDelta) bool {
		if d.content.len > 0 {
			unsafe {
				*recv_n_ptr += 1
			}
			return unsafe { *recv_n_ptr < 2 }
		}
		return true
	})
	assert recv_n == 2
	assert sched_steps <= 4, 'cancelled scheduler job kept stepping: ${sched_steps} steps'
	assert h_sched_can.sched.jobs.len == 0, 'cancelled job was not cleaned up from scheduler'
	assert fin_sched_can == 'cancelled'
}

// =========================================================================
// 4. router_transport.v (Loopback TCP chunked, oversized headers, path checks)
// =========================================================================

fn test_transport_chunked_valid_reassembly() {
	_, mut h := adv_new_handler(fn (prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
		_ = prompt_tokens
		_ = params
		_ = loop_dec
		return srv_http.InferenceResult{
			chunks:            ['-reassembled']
			completion_tokens: 1
			finish_reason:     'stop'
		}
	})

	// Split JSON across 3 chunks + chunk extension + trailer
	c1 := '{"model":"test-model",'
	c2 := '"prompt":"chunked",'
	c3 := '"echo":true}'
	raw_req := 'POST /v1/completions HTTP/1.1\r\n' +
		'Host: localhost\r\n' +
		'Content-Type: application/json\r\n' +
		'Transfer-Encoding: chunked\r\n' +
		'Connection: close\r\n\r\n' +
		'${c1.len:x};ext=val\r\n${c1}\r\n' +
		'${c2.len:x}\r\n${c2}\r\n' +
		'${c3.len:x}\r\n${c3}\r\n' +
		'0\r\nX-Trailer: ok\r\n\r\n'
	raw_resp := adv_send_raw_http1(mut h, raw_req, false)
	assert raw_resp.starts_with('HTTP/1.1 200 OK'), 'valid chunked request failed:\n${raw_resp}'
	assert raw_resp.contains('"text":"chunked-reassembled"')
}

fn test_transport_chunked_malformed_hex_and_truncated() {
	_, mut h := adv_new_handler(none)

	// Malformed hex chunk size -> 400
	bad_hex := 'POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\nZZ\r\nhello\r\n0\r\n\r\n'
	r_hex := adv_send_raw_http1(mut h, bad_hex, false)
	assert r_hex.starts_with('HTTP/1.1 400'), 'malformed hex chunk must return 400, got:\n${r_hex}'

	// Negative chunk size -> 400
	neg_hex := 'POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n-4\r\ntest\r\n0\r\n\r\n'
	r_neg := adv_send_raw_http1(mut h, neg_hex, false)
	assert r_neg.starts_with('HTTP/1.1 400'), 'negative chunk size must return 400, got:\n${r_neg}'

	// Truncated chunk (declares 10 bytes, sends 4 bytes + write-side EOF) -> 400
	trunc := 'POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\na\r\n1234'
	r_trunc := adv_send_raw_http1(mut h, trunc, true)
	assert r_trunc.starts_with('HTTP/1.1 400'), 'truncated chunk must return 400, got:\n${r_trunc}'

	// Missing CRLF after chunk payload -> 400
	bad_crlf := 'POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n5\r\nhelloXX0\r\n\r\n'
	r_crlf := adv_send_raw_http1(mut h, bad_crlf, false)
	assert r_crlf.starts_with('HTTP/1.1 400'), 'missing chunk CRLF must return 400, got:\n${r_crlf}'
}

fn test_transport_oversized_header_block() {
	_, mut h := adv_new_handler(none)

	// Exceed V's 64 KiB default_max_http1_request_head_size
	huge_hdr := 'GET /health HTTP/1.1\r\nHost: localhost\r\nX-Huge: ' + 'A'.repeat(70000) +
		'\r\nConnection: close\r\n\r\n'
	r_huge := adv_send_raw_http1(mut h, huge_hdr, false)
	assert r_huge.starts_with('HTTP/1.1 431') || r_huge.starts_with('HTTP/1.1 400'), 'oversized header block must return 431 or 400, got:\n${r_huge}'
}

fn test_transport_malformed_percent_encoding_and_path_traversal() {
	_, mut h := adv_new_handler(none)

	bad_paths := [
		'/v1/responses/%ZZ',
		'/health%2',
		'/v1/%G0models',
		'/admin/../health',
		'/v1/responses/../../admin/knobs',
		'/%2e%2e/health',
		'/v1/responses/..%2f..%2fetc%2fpasswd',
		'/v1/responses/foo%00bar',
		'/v1/responses/..%5cetc',
	]
	for bp in bad_paths {
		// Direct Handler.handle check
		rh := h.handle(http.Request{
			method: .get
			url:    bp
		})
		assert rh.status_code == 400, 'Handler.handle(${bp}) must return 400, got ${rh.status_code}: ${rh.body}'

		// Live loopback TCP check
		raw_req := 'GET ${bp} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n'
		raw_resp := adv_send_raw_http1(mut h, raw_req, false)
		assert raw_resp.starts_with('HTTP/1.1 400'), 'TCP GET ${bp} must return 400, got:\n${raw_resp}'
	}

	// Valid paths must remain accepted
	r_ok1 := h.handle(http.Request{
		method: .get
		url:    '/health'
	})
	assert r_ok1.status_code == 200
	r_ok2 := h.handle(http.Request{
		method: .get
		url:    '/admin/app.js'
	})
	assert r_ok2.status_code == 200
}

fn test_loopback_sse_streaming_thinking_all_three_endpoints() {
	// Model starts directly inside `<think>` (no opening `<think>` token), emits reasoning, closes `</think>`, then emits content.
	_, mut h := adv_new_handler(fn (_p []u32, _s policy.SamplerParams, _l policy.LoopDecision) srv_http.InferenceResult {
		return srv_http.InferenceResult{
			chunks:            ['step one, ', 'step two', '</think>', 'Final ', 'answer']
			completion_tokens: 5
			finish_reason:     'stop'
		}
	})

	// 1. /v1/chat/completions (default enable_thinking=true)
	chat_body := '{"model":"test-model","stream":true,"messages":[{"role":"user","content":"Solve"}]}'
	chat_raw := 'POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: ${chat_body.len}\r\nConnection: close\r\n\r\n${chat_body}'
	chat_resp := adv_send_raw_http1(mut h, chat_raw, false)
	assert chat_resp.starts_with('HTTP/1.1 200 OK'), 'chat SSE failed:\n${chat_resp}'
	assert chat_resp.contains('"reasoning_content":"step one, "')
	assert chat_resp.contains('"reasoning_content":"step two"')
	assert chat_resp.contains('"content":"Final "')
	assert chat_resp.contains('"content":"answer"')

	// 2. /v1/responses (default enable_thinking=true)
	resp_body := '{"model":"test-model","stream":true,"input":"Solve"}'
	resp_raw := 'POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: ${resp_body.len}\r\nConnection: close\r\n\r\n${resp_body}'
	resp_out := adv_send_raw_http1(mut h, resp_raw, false)
	assert resp_out.starts_with('HTTP/1.1 200 OK'), 'responses SSE failed:\n${resp_out}'
	assert resp_out.contains('event: response.reasoning_summary_text.delta')
	assert resp_out.contains('"delta":"step one, "')
	assert resp_out.contains('event: response.output_text.delta')
	assert resp_out.contains('"delta":"Final "')

	// 3. /v1/messages (default from cfg.default_enable_thinking='auto' -> true, and adaptive)
	for anth_body in [
		'{"model":"test-model","stream":true,"messages":[{"role":"user","content":"Solve"}]}',
		'{"model":"test-model","stream":true,"thinking":{"type":"adaptive"},"messages":[{"role":"user","content":"Solve"}]}',
	] {
		anth_raw := 'POST /v1/messages HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: ${anth_body.len}\r\nConnection: close\r\n\r\n${anth_body}'
		anth_out := adv_send_raw_http1(mut h, anth_raw, false)
		assert anth_out.starts_with('HTTP/1.1 200 OK'), 'messages SSE failed:\n${anth_out}'
		assert anth_out.contains('"type":"thinking_delta","thinking":"step one, "')
		assert anth_out.contains('"type":"thinking_delta","thinking":"step two"')
		assert anth_out.contains('"type":"signature_delta"')
		assert anth_out.contains('"type":"text_delta","text":"Final "')
		assert anth_out.contains('"type":"text_delta","text":"answer"')
	}
}
