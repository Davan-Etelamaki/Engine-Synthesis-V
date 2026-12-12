module server

import cognition
import config
import encoding.base64
import io
import json2
import kv
import math
import model
import net
import net.http
import os
import strings
import time
import tokenizer

// =========================================================================
// Shared helpers for api_full_coverage_test.v
// =========================================================================

fn cov_new_handler(infer ?InferenceHook) (&config.ConfigStore, Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
	})
	mut pt := kv.new_page_table(32, 256, true, true)
	h := new_handler(mut cs, mut pt, ServerOptions{
		infer_fn: infer
	})
	return cs, h
}

fn cov_new_handler_with_key(api_key string, infer ?InferenceHook) (&config.ConfigStore, Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
		api_key:     api_key
	})
	mut pt := kv.new_page_table(32, 256, true, true)
	h := new_handler(mut cs, mut pt, ServerOptions{
		api_key:  api_key
		infer_fn: infer
	})
	return cs, h
}

fn cov_post(url string, body string) http.Request {
	mut hdr := http.new_header(key: .content_type, value: 'application/json')
	return http.Request{
		method: .post
		url:    url
		header: hdr
		data:   body
	}
}

fn cov_get(url string) http.Request {
	return http.Request{
		method: .get
		url:    url
		header: http.new_header()
	}
}

fn cov_approx_eq(a f64, b f64, eps f64) bool {
	return math.abs(a - b) <= eps
}

// In-memory io.Reader for testing ws_read_frame / ws_read_exact deterministically.
struct MemByteReader {
	data []u8
mut:
	pos int
}

fn (mut r MemByteReader) read(mut buf []u8) !int {
	if r.pos >= r.data.len {
		return io.Eof{}
	}
	mut n := r.data.len - r.pos
	if n > buf.len {
		n = buf.len
	}
	for i := 0; i < n; i++ {
		buf[i] = r.data[r.pos + i]
	}
	r.pos += n
	return n
}

fn build_client_ws_frame(fin bool, rsv u8, opcode u8, masked bool, mask [4]u8, payload []u8) []u8 {
	mut out := []u8{cap: 14 + payload.len}
	mut b0 := (rsv & 0x70) | (opcode & 0x0f)
	if fin {
		b0 |= 0x80
	}
	out << b0
	mask_bit := if masked { u8(0x80) } else { u8(0x00) }
	plen := u64(payload.len)
	if plen < 126 {
		out << mask_bit | u8(plen)
	} else if plen <= 65535 {
		out << mask_bit | u8(126)
		out << u8((plen >> 8) & 0xff)
		out << u8(plen & 0xff)
	} else {
		out << mask_bit | u8(127)
		for shift := 56; shift >= 0; shift -= 8 {
			out << u8((plen >> u64(shift)) & 0xff)
		}
	}
	if masked {
		out << mask[0]
		out << mask[1]
		out << mask[2]
		out << mask[3]
		for i, b in payload {
			out << b ^ mask[i & 3]
		}
	} else {
		out << payload
	}
	return out
}

// =========================================================================
// 1. anthropic_messages.v (POST /v1/messages)
// =========================================================================

fn test_anthropic_error_and_tools_and_text_blocks() {
	// anthropic_err_resp
	er := anthropic_err_resp(.bad_request, 'invalid_request_error', 'bad "input"\nline2')
	assert er.status_code == 400
	em := decode_json_object(er.body) or { panic('bad err json: ${err}') }
	assert (em['type'] or { json2.Any('') }).str() == 'error'
	eobj := (em['error'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	assert (eobj['type'] or { json2.Any('') }).str() == 'invalid_request_error'
	assert (eobj['message'] or { json2.Any('') }).str() == 'bad "input"\nline2'

	// parse_anthropic_text_blocks: string, array of strings & text blocks, ignores non-text
	assert parse_anthropic_text_blocks(json2.Any('hello')) == 'hello'
	blocks_any := json2.decode[json2.Any]('["a",{"type":"text","text":"b"},{"type":"image","source":{}},{"type":"text","text":"c"}]') or {
		panic('${err}')
	}
	assert parse_anthropic_text_blocks(blocks_any) == 'abc'

	// parse_anthropic_tools & anthropic_tools_to_template_json
	assert anthropic_tools_to_template_json([]tokenizer.ChatTool{}) == ''
	t_req := decode_json_object('{"tools":[{"name":"get_weather","description":"Get weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}},{"name":"","description":"skip empty"}]}') or {
		panic('${err}')
	}
	tools := parse_anthropic_tools(t_req)
	assert tools.len == 1
	assert tools[0].function.name == 'get_weather'
	assert tools[0].function.description == 'Get weather'
	assert tools[0].function.parameters.contains('"city"')
	tpl_json := anthropic_tools_to_template_json(tools)
	tpl_arr := (json2.decode[json2.Any](tpl_json) or { panic('invalid tools template json: ${err}') }).as_array()
	assert tpl_arr.len == 1
	assert (tpl_arr[0].as_map()['type'] or { json2.Any('') }).str() == 'function'
}

fn test_anthropic_parse_messages_system_blocks_and_tools() {
	// System as string + user text blocks + assistant tool_use + user tool_result
	body := '{"system":[{"type":"text","text":"Be concise."},{"type":"text","text":" No fluff."}],"messages":[{"role":"user","content":[{"type":"text","text":"Check "},{"type":"text","text":"NYC"}]},{"role":"assistant","content":[{"type":"text","text":"Calling tool"},{"type":"tool_use","id":"toolu_1","name":"weather","input":{"city":"NYC","units":"c"}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":[{"type":"text","text":"22C sunny"}]}]}]}'
	req_map := decode_json_object(body) or { panic('${err}') }
	msgs, _, _ := parse_anthropic_messages_full(req_map)
	assert msgs.len == 4
	assert msgs[0].role == 'system'
	assert msgs[0].content == 'Be concise. No fluff.'
	assert msgs[1].role == 'user'
	assert msgs[1].content == 'Check NYC'
	assert msgs[2].role == 'assistant'
	assert msgs[2].content == 'Calling tool'
	assert msgs[2].tool_calls.len == 1
	assert msgs[2].tool_calls[0].id == 'toolu_1'
	assert msgs[2].tool_calls[0].name == 'weather'
	assert msgs[2].tool_calls[0].arguments.contains('"NYC"')
	assert msgs[3].role == 'tool'
	assert msgs[3].tool_call_id == 'toolu_1'
	assert msgs[3].content == '22C sunny'
}

fn test_anthropic_messages_validation_and_rejection() {
	_, mut h := cov_new_handler(fn (_p []u32, _s cognition.SamplerParams, _l cognition.LoopDecision) InferenceResult {
		return InferenceResult{
			chunks:            ['ok']
			completion_tokens: 1
			finish_reason:     'stop'
		}
	})

	// GET -> 405
	r_get := h.handle(cov_get('/v1/messages'))
	assert r_get.status_code == 405
	assert r_get.body.contains('"type":"error"')

	// Malformed JSON -> 400
	r_bad := h.handle(cov_post('/v1/messages', '{not-json'))
	assert r_bad.status_code == 400
	assert r_bad.body.contains('invalid_request_error')

	// Missing messages -> 400
	r_empty := h.handle(cov_post('/v1/messages', '{"model":"test-model"}'))
	assert r_empty.status_code == 400

	// Adversarial: system provided, messages empty array -> MUST still be 400!
	r_sys_only := h.handle(cov_post('/v1/messages', '{"model":"test-model","system":"You are helpful","messages":[]}'))
	assert r_sys_only.status_code == 400, 'system + empty messages must return 400, got ${r_sys_only.status_code}: ${r_sys_only.body}'

	// Adversarial: system provided, messages missing -> MUST still be 400!
	r_sys_no_msgs := h.handle(cov_post('/v1/messages', '{"model":"test-model","system":"You are helpful"}'))
	assert r_sys_no_msgs.status_code == 400, 'system without messages must return 400, got ${r_sys_no_msgs.status_code}: ${r_sys_no_msgs.body}'
}

fn test_anthropic_messages_non_stream_stop_reasons_and_thinking_and_tools() {
	// 1. end_turn + thinking + text
	_, mut h1 := cov_new_handler(fn (_p []u32, _s cognition.SamplerParams, _l cognition.LoopDecision) InferenceResult {
		return InferenceResult{
			chunks:            ['<think>pondering</think>Final answer']
			completion_tokens: 4
			finish_reason:     'stop'
		}
	})
	r1 := h1.handle(cov_post('/v1/messages', '{"model":"test-model","thinking":{"type":"enabled","budget_tokens":128},"messages":[{"role":"user","content":"Hi"}]}'))
	assert r1.status_code == 200
	m1 := decode_json_object(r1.body) or { panic('bad json: ${err}') }
	assert (m1['type'] or { json2.Any('') }).str() == 'message'
	assert (m1['role'] or { json2.Any('') }).str() == 'assistant'
	assert (m1['id'] or { json2.Any('') }).str().starts_with('msg_')
	assert (m1['stop_reason'] or { json2.Any('') }).str() == 'end_turn'
	c1 := (m1['content'] or { json2.Any([]json2.Any{}) }).as_array()
	assert c1.len == 2
	assert (c1[0].as_map()['type'] or { json2.Any('') }).str() == 'thinking'
	assert (c1[0].as_map()['thinking'] or { json2.Any('') }).str() == 'pondering'
	assert (c1[1].as_map()['type'] or { json2.Any('') }).str() == 'text'
	assert (c1[1].as_map()['text'] or { json2.Any('') }).str() == 'Final answer'
	assert (r1.header.get_custom('X-ESV-Max-Context-Tokens') or { '' }).len > 0

	// 2. length -> max_tokens
	_, mut h2 := cov_new_handler(fn (_p []u32, _s cognition.SamplerParams, _l cognition.LoopDecision) InferenceResult {
		return InferenceResult{
			chunks:            ['truncated']
			completion_tokens: 1
			finish_reason:     'length'
		}
	})
	r2 := h2.handle(cov_post('/v1/messages', '{"model":"test-model","max_tokens":1,"messages":[{"role":"user","content":"Go"}]}'))
	assert r2.status_code == 200
	m2 := decode_json_object(r2.body) or { panic('${err}') }
	assert (m2['stop_reason'] or { json2.Any('') }).str() == 'max_tokens'

	// 3. stop_sequences -> stop_sequence
	_, mut h3 := cov_new_handler(fn (_p []u32, _s cognition.SamplerParams, _l cognition.LoopDecision) InferenceResult {
		return InferenceResult{
			chunks:            ['hello STOP_HERE trailing']
			completion_tokens: 3
			finish_reason:     'stop'
		}
	})
	r3 := h3.handle(cov_post('/v1/messages', '{"model":"test-model","stop_sequences":["STOP_HERE"],"messages":[{"role":"user","content":"Say"}]}'))
	assert r3.status_code == 200
	m3 := decode_json_object(r3.body) or { panic('${err}') }
	assert (m3['stop_reason'] or { json2.Any('') }).str() == 'stop_sequence'
	assert (m3['stop_sequence'] or { json2.Any('') }).str() == 'STOP_HERE'

	// 4. tool_calls -> tool_use
	_, mut h4 := cov_new_handler(fn (_p []u32, _s cognition.SamplerParams, _l cognition.LoopDecision) InferenceResult {
		return InferenceResult{
			chunks:            ['<tool_call><function=lookup><parameter=id>42</parameter></function></tool_call>']
			completion_tokens: 5
			finish_reason:     'stop'
		}
	})
	r4 := h4.handle(cov_post('/v1/messages', '{"model":"test-model","thinking":{"type":"disabled"},"messages":[{"role":"user","content":"Lookup 42"}]}'))
	assert r4.status_code == 200
	m4 := decode_json_object(r4.body) or { panic('${err}') }
	assert (m4['stop_reason'] or { json2.Any('') }).str() == 'tool_use'
	assert r4.body.contains('"type":"tool_use"')
	assert r4.body.contains('"name":"lookup"')
	assert r4.body.contains('"id":42')

	// 5. overloaded -> 503 overloaded_error
	_, mut h5 := cov_new_handler(fn (_p []u32, _s cognition.SamplerParams, _l cognition.LoopDecision) InferenceResult {
		return InferenceResult{
			finish_reason: 'overloaded'
		}
	})
	r5 := h5.handle(cov_post('/v1/messages', '{"model":"test-model","messages":[{"role":"user","content":"Hi"}]}'))
	assert r5.status_code == 503
	assert r5.body.contains('overloaded_error')
}

fn test_anthropic_messages_sse_streaming_lifecycle() {
	_, mut h := cov_new_handler(fn (_p []u32, _s cognition.SamplerParams, _l cognition.LoopDecision) InferenceResult {
		return InferenceResult{
			chunks:            ['<think>hmm</think>', 'Hello ', 'world', '<tool_call><function=ping><parameter=ok>true</parameter></function></tool_call>']
			completion_tokens: 6
			finish_reason:     'stop'
		}
	})
	r := h.handle(cov_post('/v1/messages', '{"model":"test-model","stream":true,"thinking":{"type":"enabled"},"messages":[{"role":"user","content":"Hi"}]}'))
	assert r.status_code == 200
	assert (r.header.get(.content_type) or { '' }).contains('text/event-stream')
	idx_start := r.body.index('event: message_start\n') or { -1 }
	idx_think := r.body.index('"type":"thinking_delta"') or { -1 }
	idx_text := r.body.index('"type":"text_delta"') or { -1 }
	idx_tool := r.body.index('"type":"input_json_delta"') or { -1 }
	idx_mdelta := r.body.index('event: message_delta\n') or { -1 }
	idx_mstop := r.body.index('event: message_stop\n') or { -1 }
	assert idx_start >= 0
	assert idx_think > idx_start
	assert idx_text > idx_think
	assert idx_tool > idx_text
	assert idx_mdelta > idx_tool
	assert idx_mstop > idx_mdelta
	assert r.body.contains('"stop_reason":"tool_use"')
}

// =========================================================================
// 2. openai_decisions.v (POST /v1/decisions)
// =========================================================================

fn test_openai_decisions_parsers_and_validation() {
	// oai_dec_err
	er := oai_dec_err(.bad_request, 'bad param', 'invalid_request_error', 'input', 'invalid_value')
	assert er.status_code == 400
	em := decode_json_object(er.body) or { panic('${err}') }
	eobj := (em['error'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	assert (eobj['param'] or { json2.Any('') }).str() == 'input'
	assert (eobj['code'] or { json2.Any('') }).str() == 'invalid_value'

	// parse_oai_text_parts
	parts_ok := (json2.decode[json2.Any]('[{"type":"input_text","text":"line1"},{"type":"text","text":"line2"},{"type":"input_json","data":{"k":1}}]') or {
		panic('${err}')
	}).as_array()
	txt := parse_oai_text_parts(parts_ok, 'f') or { panic('${err}') }
	assert txt.contains('line1\nline2\n')
	assert txt.contains('"k":1')

	// Reject image input
	parts_img := (json2.decode[json2.Any]('[{"type":"input_image","url":"x"}]') or { panic('${err}') }).as_array()
	if _ := parse_oai_text_parts(parts_img, 'f') {
		assert false, 'input_image must be rejected'
	}

	// format_oai_decisions_input: string, whitespace rejected, array with roles & tool calls
	assert (format_oai_decisions_input(json2.Any('doc text')) or { panic('${err}') }) == 'doc text'
	if _ := format_oai_decisions_input(json2.Any('   ')) {
		assert false, 'whitespace input must fail'
	}
	arr_in := json2.decode[json2.Any]('[{"role":"developer","content":"rules"},{"role":"user","content":[{"type":"input_text","text":"hello"}]},{"type":"function_call","name":"f","call_id":"c1","arguments":{"a":1}},{"type":"function_call_output","call_id":"c1","output":"ok"}]') or {
		panic('${err}')
	}
	fmt_in := format_oai_decisions_input(arr_in) or { panic('${err}') }
	assert fmt_in.contains('[developer]\nrules')
	assert fmt_in.contains('[user]\nhello')
	assert fmt_in.contains('[function_call name=f call_id=c1]')
	assert fmt_in.contains('[function_call_output call_id=c1]\nok')

	// parse_oai_choice_value: string, bool, int, f64, reject empty & NaN
	vj_s, vd_s := parse_oai_choice_value(json2.Any('optA'), 0, 0) or { panic('${err}') }
	assert vj_s == '"optA"' && vd_s == 'optA'
	vj_b, _ := parse_oai_choice_value(json2.Any(true), 0, 0) or { panic('${err}') }
	assert vj_b == 'true'
	vj_i, _ := parse_oai_choice_value(json2.Any(i64(7)), 0, 0) or { panic('${err}') }
	assert vj_i == '7'
	if _, _ := parse_oai_choice_value(json2.Any('  '), 0, 0) {
		assert false, 'empty string choice must fail'
	}
	if _, _ := parse_oai_choice_value(json2.Any(math.nan()), 0, 0) {
		assert false, 'NaN choice must fail'
	}

	// parse_oai_decisions_questions: predicate, choice, score + error cases
	qs_any := json2.decode[json2.Any]('[{"type":"predicate","name":"is_urgent","instructions":"Is it urgent?"},{"type":"choice","name":"cat","instructions":"Pick category","choices":["billing",{"value":2,"description":"tech"}]},{"type":"score","name":"sev","instructions":"Severity","levels":["low",{"label":"med","description":"moderate"},{"description":"high_only"}]}]') or {
		panic('${err}')
	}
	qs := parse_oai_decisions_questions(qs_any) or { panic('${err}') }
	assert qs.len == 3
	assert qs[0].qtype == 'predicate' && qs[0].name == 'is_urgent'
	assert qs[1].choices.len == 2 && cov_approx_eq(qs[1].choices[1].value_json.f64(), 2.0, 1e-9)
	assert qs[2].levels.len == 3 && qs[2].levels[2].label == 'high_only'

	// Reject choice with <2 choices & score with >10 levels
	bad_choice := json2.decode[json2.Any]('[{"type":"choice","instructions":"x","choices":["only_one"]}]') or {
		panic('${err}')
	}
	if _ := parse_oai_decisions_questions(bad_choice) {
		assert false, 'choice with 1 item must fail'
	}
	bad_score := json2.decode[json2.Any]('[{"type":"score","instructions":"x","levels":["0","1","2","3","4","5","6","7","8","9","10"]}]') or {
		panic('${err}')
	}
	if _ := parse_oai_decisions_questions(bad_score) {
		assert false, 'score with 11 levels must fail'
	}
}

fn test_openai_decisions_handler_end_to_end() {
	_, mut h := cov_new_handler(fn (_p []u32, _s cognition.SamplerParams, _l cognition.LoopDecision) InferenceResult {
		return InferenceResult{
			chunks:            ['Yes']
			completion_tokens: 1
			finish_reason:     'stop'
		}
	})

	// Method check
	assert h.handle(cov_get('/v1/decisions')).status_code == 405
	// Bad JSON & non-object JSON
	assert h.handle(cov_post('/v1/decisions', 'bad')).status_code == 400
	assert h.handle(cov_post('/v1/decisions', '[1,2]')).status_code == 400
	// Unknown model -> 404
	r_nf := h.handle(cov_post('/v1/decisions', '{"model":"no-such-model","input":"hi","questions":[{"type":"predicate","instructions":"ok?"}]}'))
	assert r_nf.status_code == 404
	assert r_nf.body.contains('model_not_found')
	// Missing input / questions -> 400
	assert h.handle(cov_post('/v1/decisions', '{"questions":[{"type":"predicate","instructions":"ok?"}]}')).status_code == 400
	assert h.handle(cov_post('/v1/decisions', '{"input":"hello"}')).status_code == 400

	// Multi-question parallel evaluation (predicate + choice + score) with gpt-6-luna alias
	req_body := '{"model":"gpt-6-luna","input":"Server disk is 99% full.","questions":[{"type":"predicate","name":"critical","instructions":"Is this critical?"},{"type":"choice","name":"team","instructions":"Route to team","choices":["infra","sales"]},{"type":"score","name":"urgency","instructions":"Rate urgency","levels":["low","medium","high"]}]}'
	r := h.handle(cov_post('/v1/decisions', req_body))
	assert r.status_code == 200, 'expected 200, got ${r.status_code}: ${r.body}'
	m := decode_json_object(r.body) or { panic('bad json: ${err}') }
	assert (m['object'] or { json2.Any('') }).str() == 'decision'
	assert (m['id'] or { json2.Any('') }).str().starts_with('dec_')
	assert (m['model'] or { json2.Any('') }).str() == 'test-model'
	ans := (m['answers'] or { json2.Any([]json2.Any{}) }).as_array()
	assert ans.len == 3
	a0 := ans[0].as_map()
	assert (a0['type'] or { json2.Any('') }).str() == 'predicate'
	p0 := (a0['probability'] or { json2.Any(-1.0) }).f64()
	assert p0 >= 0.0 && p0 <= 1.0
	a1 := ans[1].as_map()
	assert (a1['type'] or { json2.Any('') }).str() == 'choice'
	assert (a1['probabilities'] or { json2.Any([]json2.Any{}) }).as_array().len == 2
	a2 := ans[2].as_map()
	assert (a2['type'] or { json2.Any('') }).str() == 'score'
	assert (a2['probabilities'] or { json2.Any([]json2.Any{}) }).as_array().len == 3
	usage := (m['usage'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	assert (usage['input_tokens'] or { json2.Any(0) }).int() > 0
	assert (usage['output_tokens'] or { json2.Any(-1) }).int() == 0
}

// =========================================================================
// 3. admin_assets.v (GET /admin, GET /admin/app.js + path traversal)
// =========================================================================

fn test_admin_assets_and_security() {
	html := admin_html()
	js := admin_js()
	assert html.starts_with('<!DOCTYPE html>')
	assert html.contains('<title>ESV Console</title>')
	assert html.contains('/admin/app.js')
	assert js.starts_with('"use strict";')
	assert js.contains('/admin/knobs')
	assert js.contains('/metrics')

	_, mut h := cov_new_handler_with_key('secret-admin-key', none)

	// Unauthenticated GET /admin and /admin/app.js succeed; CORS stripped on sensitive admin paths
	r_html := h.handle(cov_get('/admin'))
	assert r_html.status_code == 200
	assert (r_html.header.get(.content_type) or { '' }) == 'text/html; charset=utf-8'
	assert r_html.body == html
	assert !r_html.header.contains(.access_control_allow_origin)

	r_js := h.handle(cov_get('/admin/app.js'))
	assert r_js.status_code == 200
	assert (r_js.header.get(.content_type) or { '' }) == 'application/javascript; charset=utf-8'
	assert r_js.body == js
	assert !r_js.header.contains(.access_control_allow_origin)

	// Unauthenticated POST on static admin routes blocked by auth (401); authenticated POST -> 405
	assert h.handle(cov_post('/admin', '')).status_code == 401
	assert h.handle(cov_post('/admin/app.js', '')).status_code == 401
	mut authed_post_admin := cov_post('/admin', '')
	authed_post_admin.header.set_custom('X-API-Key', 'secret-admin-key') or {}
	assert h.handle(authed_post_admin).status_code == 405
	mut authed_post_js := cov_post('/admin/app.js', '')
	authed_post_js.header.set_custom('X-API-Key', 'secret-admin-key') or {}
	assert h.handle(authed_post_js).status_code == 405

	// Missing asset -> 401 when unauth, 404 when auth
	assert h.handle(cov_get('/admin/missing.js')).status_code == 401
	mut authed_missing := cov_get('/admin/missing.js')
	authed_missing.header.set_custom('X-API-Key', 'secret-admin-key') or {}
	assert h.handle(authed_missing).status_code == 404

	// Path traversal rejection (always 400 before auth/routing)
	for bad_path in ['/admin/../health', '/admin/%2e%2e/health', '/admin/%2fetc/passwd',
		'/admin/..%5chealth', '/admin/%00foo', '/admin/./app.js'] {
		rb := h.handle(cov_get(bad_path))
		assert rb.status_code == 400, 'path ${bad_path} must be rejected with 400, got ${rb.status_code}'
		assert rb.body.contains('invalid_request_path')
	}
}

// =========================================================================
// 4. openai_responses.v (POST/GET/DELETE /v1/responses)
// =========================================================================

fn test_responses_compaction_hmac_and_parsers() {
	secret := '0123456789abcdef0123456789abcdef'.bytes()
	signed := sign_compaction_summary(secret, 'Prior summary text')
	assert signed.starts_with('v1.')
	dec_ok, verified := verify_compaction_summary(secret, signed)
	assert verified
	assert dec_ok == 'Prior summary text'

	// Tampered signature must fail verification
	tampered := signed[..10] + (if signed[10] == `a` { 'b' } else { 'a' }) + signed[11..]
	_, verified_bad := verify_compaction_summary(secret, tampered)
	assert !verified_bad

	// Unsigned / empty secret
	unsigned := sign_compaction_summary([]u8{}, 'raw')
	dec_u, ver_u := verify_compaction_summary(secret, unsigned)
	assert !ver_u && dec_u == 'raw'

	// parse_responses_tools (flat & nested)
	tm := decode_json_object('{"tools":[{"type":"function","name":"flat_fn","description":"d1","parameters":{"type":"object"}},{"type":"function","function":{"name":"nested_fn","description":"d2","parameters":{"type":"object"}}},{"type":"web_search"}]}') or {
		panic('${err}')
	}
	rtools, rtjson, _ := parse_responses_tools(tm) or { panic('${err}') }
	assert rtools.len == 2
	assert rtools[0].function.name == 'flat_fn'
	assert rtools[1].function.name == 'nested_fn'
	assert rtjson.contains('"flat_fn"') && rtjson.contains('"nested_fn"')

	// parse_responses_text_format
	s_obj, rf_obj, g_obj := parse_responses_text_format(decode_json_object('{"text":{"format":{"type":"json_object"}}}') or {
		panic('${err}')
	}) or { panic('${err}') }
	assert s_obj.contains('JSON object') && rf_obj.contains('json_object') && g_obj.len > 0
	s_sch, rf_sch, g_sch := parse_responses_text_format(decode_json_object('{"text":{"format":{"type":"json_schema","schema":{"type":"object"}}}}') or {
		panic('${err}')
	}) or { panic('${err}') }
	assert s_sch.contains('schema') && rf_sch.contains('json_schema') && g_sch.len > 0
	if _, _, _ := parse_responses_text_format(decode_json_object('{"text":{"format":{"type":"xml"}}}') or {
		panic('${err}')
	})
	{
		assert false, 'unsupported format type xml must fail'
	}

	// parse_responses_input_items: compaction signed vs unsigned, function_call & output, reasoning skipped
	inp_map := decode_json_object('{"input":[{"type":"compaction","encrypted_content":${jstr(signed)}},{"type":"compaction","summary":"untrusted"},{"type":"reasoning","id":"rs_1"},{"type":"function_call","call_id":"c1","name":"calc","arguments":"{\\"x\\":1}"},{"type":"function_call_output","call_id":"c1","output":"2"},{"role":"user","content":[{"type":"input_text","text":"next"}]}]}') or {
		panic('${err}')
	}
	imsgs, _ := parse_responses_input_items_with_media(inp_map, false, secret, 0) or { panic('${err}') }
	assert imsgs.len == 5
	assert imsgs[0].role == 'system' && imsgs[0].content.contains('Prior summary text')
	assert imsgs[1].role == 'assistant' && imsgs[1].content.contains('untrusted')
	assert imsgs[2].role == 'assistant' && imsgs[2].tool_calls.len == 1
	assert imsgs[3].role == 'tool' && imsgs[3].tool_call_id == 'c1' && imsgs[3].content == '2'
	assert imsgs[4].role == 'user' && imsgs[4].content == 'next'
}

fn test_responses_chaining_integer_sampling_params_and_sse_lifecycle() {
	_, mut h := cov_new_handler(fn (_p []u32, _s cognition.SamplerParams, _l cognition.LoopDecision) InferenceResult {
		return InferenceResult{
			chunks:            ['<think>step1</think>', 'Hello ', 'chained!', '<tool_call><function=add><parameter=x>3</parameter></function></tool_call>']
			completion_tokens: 5
			finish_reason:     'stop'
		}
	})

	// Integer temperature: 1 and top_p: 1 MUST be accepted as valid numbers (regression for i64 in json2)
	r1 := h.handle(cov_post('/v1/responses', '{"model":"test-model","instructions":"System 1","input":"Turn 1","temperature":1,"top_p":1,"max_output_tokens":32,"store":true}'))
	assert r1.status_code == 200, 'expected 200 with integer temperature/top_p, got ${r1.status_code}: ${r1.body}'
	m1 := decode_json_object(r1.body) or { panic('bad json: ${err}') }
	resp_id := (m1['id'] or { json2.Any('') }).str()
	assert resp_id.starts_with('resp_')
	assert (m1['status'] or { json2.Any('') }).str() == 'completed'
	assert (m1['output_text'] or { json2.Any('') }).str() == 'Hello chained!'

	// GET /v1/responses/{id}
	rg := h.handle(cov_get('/v1/responses/${resp_id}'))
	assert rg.status_code == 200
	assert rg.body.contains(resp_id)

	// Chain with previous_response_id + stream: true
	r2 := h.handle(cov_post('/v1/responses', '{"model":"test-model","previous_response_id":${jstr(resp_id)},"input":"Turn 2","stream":true}'))
	assert r2.status_code == 200, 'expected 200 for chained stream, got ${r2.status_code}: ${r2.body}'
	assert (r2.header.get(.content_type) or { '' }).contains('text/event-stream')
	i_created := r2.body.index('event: response.created\n') or { -1 }
	i_inprog := r2.body.index('event: response.in_progress\n') or { -1 }
	i_rs_added := r2.body.index('event: response.reasoning_summary_part.added\n') or { -1 }
	i_rs_delta := r2.body.index('event: response.reasoning_summary_text.delta\n') or { -1 }
	i_rs_done := r2.body.index('event: response.reasoning_summary_text.done\n') or { -1 }
	i_rdelta := r2.body.index('event: response.reasoning_text.delta\n') or { -1 }
	i_tdelta := r2.body.index('event: response.output_text.delta\n') or { -1 }
	i_fdelta := r2.body.index('event: response.function_call_arguments.delta\n') or { -1 }
	i_comp := r2.body.index('event: response.completed\n') or { -1 }
	assert i_created >= 0 && i_inprog > i_created && i_rs_added > i_inprog && i_rs_delta > i_rs_added
		&& i_rdelta > i_rs_delta && i_rs_done > i_rdelta && i_tdelta > i_rs_done
		&& i_fdelta > i_tdelta && i_comp > i_fdelta
	assert r2.body.contains('"summary":[{"type":"summary_text"')

	// DELETE /v1/responses/{id} -> 200, then GET -> 404, DELETE -> 404
	rd := h.handle(http.Request{
		method: .delete
		url:    '/v1/responses/${resp_id}'
		header: http.new_header()
	})
	assert rd.status_code == 200
	assert rd.body.contains('"deleted":true')
	assert h.handle(cov_get('/v1/responses/${resp_id}')).status_code == 404
	// Unknown previous_response_id -> 400 previous_response_not_found
	r_miss := h.handle(cov_post('/v1/responses', '{"model":"test-model","previous_response_id":"resp_does_not_exist","input":"hi"}'))
	assert r_miss.status_code == 400
	assert r_miss.body.contains('previous_response_not_found')

	// Validation errors: background:true, temperature out of range, float max_output_tokens
	assert h.handle(cov_post('/v1/responses', '{"model":"test-model","input":"hi","background":true}')).status_code == 400
	assert h.handle(cov_post('/v1/responses', '{"model":"test-model","input":"hi","temperature":2.5}')).status_code == 400
	assert h.handle(cov_post('/v1/responses', '{"model":"test-model","input":"hi","max_output_tokens":3.5}')).status_code == 400
	assert h.handle(cov_post('/v1/responses', '{"model":"wrong-model","input":"hi"}')).status_code == 404
}

// =========================================================================
// 5. openai_websocket.v (RFC 6455 handshake, frames, session store)
// =========================================================================

fn test_websocket_rfc6455_handshake_and_helpers() {
	// RFC 6455 §1.3 official test vector
	assert ws_accept_key('dGhlIHNhbXBsZSBub25jZQ==') == 's3pPLMBiTxaQ9kYGzzhZRbK+xOo='
	assert ws_accept_key('  dGhlIHNhbXBsZSBub25jZQ==  ') == 's3pPLMBiTxaQ9kYGzzhZRbK+xOo='

	// is_websocket_upgrade positive & negative cases
	mut hdr := http.new_header()
	hdr.set(.upgrade, 'websocket')
	hdr.set(.connection, 'keep-alive, Upgrade')
	hdr.set_custom('Sec-WebSocket-Version', '13') or {}
	hdr.set_custom('Sec-WebSocket-Key', 'dGhlIHNhbXBsZSBub25jZQ==') or {}
	req_ok := http.Request{
		method: .get
		url:    '/v1/responses'
		header: hdr
	}
	assert is_websocket_upgrade(req_ok, '/v1/responses')
	assert !is_websocket_upgrade(req_ok, '/v1/chat/completions')
	mut req_post := req_ok
	req_post.method = .post
	assert !is_websocket_upgrade(req_post, '/v1/responses')

	mut bad_ver := hdr
	bad_ver.set_custom('Sec-WebSocket-Version', '12') or {}
	assert !is_websocket_upgrade(http.Request{
		method: .get
		url:    '/v1/responses'
		header: bad_ver
	}, '/v1/responses')

	// ws_valid_stream_id & ws_inject_stream_id
	assert ws_valid_stream_id('lane_1.a-Z')
	assert !ws_valid_stream_id('')
	assert !ws_valid_stream_id('bad space')
	assert !ws_valid_stream_id(strings.repeat(`a`, 257))
	assert ws_inject_stream_id('{"type":"ping"}', 'lane1') == '{"stream_id":"lane1","type":"ping"}'
	assert ws_inject_stream_id('{"type":"ping"}', '') == '{"type":"ping"}'
	assert ws_inject_stream_id('[1,2]', 'lane1') == '[1,2]'
}

fn test_websocket_frame_decode_and_malformed_rejection() {
	mask := [u8(0x37), 0xfa, 0x21, 0x3d]!

	// 1. Small masked text frame (<126 bytes)
	raw_small := build_client_ws_frame(true, 0, 0x01, true, mask, 'hello websocket'.bytes())
	mut mr1 := MemByteReader{
		data: raw_small
	}
	mut br1 := io.new_buffered_reader(reader: mr1)
	f1 := ws_read_frame(mut br1) or { panic('small frame failed: ${err}') }
	assert f1.fin && f1.opcode == 0x01 && f1.payload.bytestr() == 'hello websocket'

	// 2. Extended 16-bit length (126): 300 bytes
	p300 := strings.repeat(`A`, 300).bytes()
	mut mr2 := MemByteReader{
		data: build_client_ws_frame(true, 0, 0x01, true, mask, p300)
	}
	mut br2 := io.new_buffered_reader(reader: mr2)
	f2 := ws_read_frame(mut br2) or { panic('16-bit frame failed: ${err}') }
	assert f2.fin && f2.opcode == 0x01 && f2.payload.len == 300 && f2.payload[299] == `A`

	// 3. Extended 64-bit length (127): 70000 bytes
	p70k := strings.repeat(`B`, 70000).bytes()
	mut mr3 := MemByteReader{
		data: build_client_ws_frame(true, 0, 0x02, true, mask, p70k)
	}
	mut br3 := io.new_buffered_reader(reader: mr3)
	f3 := ws_read_frame(mut br3) or { panic('64-bit frame failed: ${err}') }
	assert f3.fin && f3.opcode == 0x02 && f3.payload.len == 70000 && f3.payload[69999] == `B`

	// 4. Fragmented frames (fin=false opcode=0x01 + fin=true opcode=0x00)
	mut frag_stream := build_client_ws_frame(false, 0, 0x01, true, mask, 'part1-'.bytes())
	frag_stream << build_client_ws_frame(true, 0, 0x00, true, mask, 'part2'.bytes())
	mut mr4 := MemByteReader{
		data: frag_stream
	}
	mut br4 := io.new_buffered_reader(reader: mr4)
	fa := ws_read_frame(mut br4) or { panic('${err}') }
	fb := ws_read_frame(mut br4) or { panic('${err}') }
	assert !fa.fin && fa.opcode == 0x01 && fa.payload.bytestr() == 'part1-'
	assert fb.fin && fb.opcode == 0x00 && fb.payload.bytestr() == 'part2'

	// 5. Control frames: ping (0x09), pong (0x0a), close (0x08)
	mut ctrl_stream := build_client_ws_frame(true, 0, 0x09, true, mask, 'hi'.bytes())
	ctrl_stream << build_client_ws_frame(true, 0, 0x0a, true, mask, 'hi'.bytes())
	ctrl_stream << build_client_ws_frame(true, 0, 0x08, true, mask, [u8(0x03), 0xe8])
	mut mr5 := MemByteReader{
		data: ctrl_stream
	}
	mut br5 := io.new_buffered_reader(reader: mr5)
	assert (ws_read_frame(mut br5) or { panic('${err}') }).opcode == 0x09
	assert (ws_read_frame(mut br5) or { panic('${err}') }).opcode == 0x0a
	assert (ws_read_frame(mut br5) or { panic('${err}') }).opcode == 0x08

	// 6. Reject unmasked client frame
	mut mr_unmask := MemByteReader{
		data: build_client_ws_frame(true, 0, 0x01, false, mask, 'no mask'.bytes())
	}
	mut br_unmask := io.new_buffered_reader(reader: mr_unmask)
	if _ := ws_read_frame(mut br_unmask) {
		assert false, 'unmasked frame must fail'
	}

	// 7. Reject nonzero RSV bits
	mut mr_rsv := MemByteReader{
		data: build_client_ws_frame(true, 0x40, 0x01, true, mask, 'rsv'.bytes())
	}
	mut br_rsv := io.new_buffered_reader(reader: mr_rsv)
	if _ := ws_read_frame(mut br_rsv) {
		assert false, 'nonzero RSV must fail'
	}

	// 8. Reject fragmented control frame & oversized control frame (>125)
	mut mr_fctrl := MemByteReader{
		data: build_client_ws_frame(false, 0, 0x09, true, mask, 'p'.bytes())
	}
	mut br_fctrl := io.new_buffered_reader(reader: mr_fctrl)
	if _ := ws_read_frame(mut br_fctrl) {
		assert false, 'fragmented ping must fail'
	}
	mut mr_octrl := MemByteReader{
		data: build_client_ws_frame(true, 0, 0x09, true, mask, strings.repeat(`x`, 126).bytes())
	}
	mut br_octrl := io.new_buffered_reader(reader: mr_octrl)
	if _ := ws_read_frame(mut br_octrl) {
		assert false, 'oversized ping (>125) must fail'
	}

	// 9. Reject 64-bit length with MSB set & >16 MiB frame
	msb_hdr := [u8(0x81), 0xff, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01]
	mut mr_msb := MemByteReader{
		data: msb_hdr
	}
	mut br_msb := io.new_buffered_reader(reader: mr_msb)
	if _ := ws_read_frame(mut br_msb) {
		assert false, 'MSB=1 64-bit length must fail'
	}
	too_big_hdr := [u8(0x81), 0xff, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x01] // 16 MiB + 1
	mut mr_big := MemByteReader{
		data: too_big_hdr
	}
	mut br_big := io.new_buffered_reader(reader: mr_big)
	if _ := ws_read_frame(mut br_big) {
		assert false, 'frame > 16 MiB must fail'
	}
}

fn test_websocket_local_session_store_lru_and_eviction() {
	mut sess := &WsResponsesSession{
		local_store:   map[string]StoredResponse{}
		local_order:   []string{}
		lane_last_ids: map[string][]string{}
		seen_streams:  map[string]bool{}
		started_at:    time.now()
	}
	r1 := StoredResponse{
		id:          'resp_1'
		model:       'test-model'
		output_text: 'one'
	}
	r2 := StoredResponse{
		id:          'resp_2'
		model:       'test-model'
		output_text: 'two'
	}
	assert estimate_stored_response_bytes(r1) > 256
	sess.record_local('laneA', r1)
	sess.record_local('laneB', r2)
	got1 := sess.lookup_local('resp_1') or { panic('expected resp_1') }
	assert got1.output_text == 'one'
	// Touching resp_1 moves it to the back of LRU
	assert sess.local_order[sess.local_order.len - 1] == 'resp_1'
	sess.evict_lane_state('laneA')
	assert sess.lookup_local('resp_1') == none
	assert sess.lookup_local('resp_2') != none
}

// =========================================================================
// 6. system_one.v (strict JSON, idempotency, decisions, extraction, config)
// =========================================================================

fn test_system_one_strict_json_validator() {
	validate_system_one_json('{"a":1,"b":[true,false,null,"\\n\\t\\"\\\\\\/\\b\\f\\r\\u0041\\uD83D\\uDE00"],"c":-0.5e+2}') or {
		panic('valid json failed: ${err}')
	}
	// Duplicate key including via unicode escape
	if _ := validate_system_one_json('{"a":1,"a":2}') {
		assert false, 'duplicate key must fail'
	}
	if _ := validate_system_one_json('{"a":1,"\\u0061":2}') {
		assert false, 'unicode-escaped duplicate key must fail'
	}
	// Depth > 32
	deep := strings.repeat(`[`, 33) + strings.repeat(`]`, 33)
	if _ := validate_system_one_json(deep) {
		assert false, 'depth > 32 must fail'
	}
	// Leading zero, NaN, Infinity, trailing garbage, unpaired surrogate, control char
	for bad in ['', '   ', '{"a":01}', '{"a":NaN}', '{"a":Infinity}', '{"a":-Infinity}',
		'{"a":1} extra', '{"a":"\\uD800"}', '{"a":"\\uDC00"}', '{"a":"raw\nnewline"}'] {
		if _ := validate_system_one_json(bad) {
			assert false, 'expected failure for strict json: ${bad}'
		}
	}
}

fn test_system_one_idempotency_store_lifecycle() {
	mut st := new_system_one_idem_store()
	o1 := st.begin('k1', '{"x":1}', 'req1')
	assert o1.action == .proceed
	assert st.begin('k1', '{"x":1}', 'req2').action == .in_progress
	assert st.begin('k1', '{"x":2}', 'req3').action == .conflict
	st.complete('k1', 200, '{"ok":true}', 'req1')
	o_rep := st.begin('k1', '{"x":1}', 'req4')
	assert o_rep.action == .replay && o_rep.status_code == 200 && o_rep.body == '{"ok":true}'
		&& o_rep.request_id == 'req1'

	_ = st.begin('k2', '{"y":1}', 'req5')
	st.fail('k2')
	assert st.begin('k2', '{"y":1}', 'req6').action == .failed
	st.release('k2')
	assert st.begin('k2', '{"y":1}', 'req7').action == .proceed
}

fn test_system_one_parsers_coercion_and_endpoints() {
	assert is_valid_s1_idempotency_key('idem-key-123')
	assert !is_valid_s1_idempotency_key('')
	assert !is_valid_s1_idempotency_key('   ')
	assert !is_valid_s1_idempotency_key('bad\nkey')
	assert is_valid_s1_question_id('q_1.a-b')
	assert !is_valid_s1_question_id('bad space')
	assert is_supported_s1_model('clairic', 'test-model')
	assert is_supported_s1_model('test-model', 'test-model')
	assert !is_supported_s1_model('unknown-model', 'test-model')

	// format_rounded_number avoids -0.00
	assert format_rounded_number(-0.0001, 2) == '0.00'
	assert format_rounded_number(3.14159, 2) == '3.14'
	assert format_rounded_number(2.7, 0) == '3'
	assert extract_json_object_text('prefix {"a":1} suffix') == '{"a":1}'

	// parse_s1_fields with integer decimals (regression check for i64 in json2)
	f_any := json2.decode[json2.Any]('{"amount":{"type":"number","decimals":2},"status":{"type":"enum","values":["Open","Closed"]},"flag":{"type":"boolean"},"note":{"type":"text","nullable":true}}') or {
		panic('${err}')
	}
	fields := parse_s1_fields(f_any) or { panic('parse_s1_fields failed: ${err}') }
	assert fields.len == 4
	coerced := coerce_s1_extracted_fields('{"amount":12.345,"status":"closed","flag":"true","note":null}',
		fields)
	cm := decode_json_object(coerced) or { panic('bad coerced json: ${err}') }
	assert cov_approx_eq((cm['amount'] or { json2.Any(0.0) }).f64(), 12.35, 1e-6)
	assert (cm['status'] or { json2.Any('') }).str() == 'Closed'
	assert (cm['flag'] or { json2.Any(false) }).bool() == true

	// Endpoints: GET /api/system-one/config + POST /v1/systemone (decisions + idempotency + extraction)
	_, mut h := cov_new_handler(fn (prompt_tokens []u32, _s cognition.SamplerParams, _l cognition.LoopDecision) InferenceResult {
		_ = prompt_tokens
		return InferenceResult{
			chunks:            ['{"amount":42.5,"status":"Open","flag":true,"note":null}']
			completion_tokens: 8
			finish_reason:     'stop'
		}
	})
	rcfg := h.handle(cov_get('/api/system-one/config'))
	assert rcfg.status_code == 200
	assert rcfg.body.contains('"contract":"typesafe-2026-09-18"')
	assert h.handle(cov_post('/api/system-one/config', '{}')).status_code == 405

	// Error paths on /v1/systemone
	assert h.handle(cov_get('/v1/systemone')).status_code == 405
	mut bad_ct := http.Request{
		method: .post
		url:    '/v1/systemone'
		header: http.new_header(key: .content_type, value: 'text/plain')
		data:   '{}'
	}
	assert h.handle(bad_ct).status_code == 415
	// Body > 64 KiB -> 413
	assert h.handle(cov_post('/v1/systemone', strings.repeat(` `, s1_max_body_bytes + 1))).status_code == 413
	// Both questions and fields -> 422
	assert h.handle(cov_post('/v1/systemone', '{"state":"s","questions":{"q1":{"type":"noul","instructions":"ok?"}},"fields":{"a":{"type":"text"}}}')).status_code == 422
	// Unsupported model -> 422
	r_um := h.handle(cov_post('/v1/systemone', '{"model":"bogus","state":"s","questions":{"q1":{"type":"noul","instructions":"ok?"}}}'))
	assert r_um.status_code == 422 && r_um.body.contains('unsupported_model')

	// Decision mode + Idempotency-Key replay & conflict
	dec_payload := '{"model":"clairic","state":"Invoice overdue by 30 days.","questions":{"q_late":{"type":"noul","instructions":"Is it overdue?","criteria":{"true":"past due","false":"on time"}},"q_act":{"type":"choice","instructions":"Action","options":{"remind":"send reminder","escalate":"call manager"}},"q_sev":{"type":"score","instructions":"Severity","levels":["low","med","high"]}}}'
	mut req_d1 := cov_post('/v1/systemone', dec_payload)
	req_d1.header.set_custom('Idempotency-Key', 'idem-dec-1') or {}
	rd1 := h.handle(req_d1)
	assert rd1.status_code == 200, 'expected 200, got ${rd1.status_code}: ${rd1.body}'
	assert (rd1.header.get_custom('X-Idempotency-Replayed') or { '' }) == ''
	assert rd1.body.contains('"q_late"') && rd1.body.contains('"q_act"') && rd1.body.contains('"q_sev"')

	// Replay with same key + same body -> X-Idempotency-Replayed: true
	rd2 := h.handle(req_d1)
	assert rd2.status_code == 200
	assert (rd2.header.get_custom('X-Idempotency-Replayed') or { '' }) == 'true'
	assert rd2.body == rd1.body

	// Conflict with same key + different body -> 409
	mut req_d_conf := cov_post('/v1/systemone', '{"model":"clairic","state":"Different state","questions":{"q_late":{"type":"noul","instructions":"Is it overdue?"}}}')
	req_d_conf.header.set_custom('Idempotency-Key', 'idem-dec-1') or {}
	assert h.handle(req_d_conf).status_code == 409

	// Extraction mode
	ext_payload := '{"model":"clairic","state":"Total 42.50 status Open","reference_date":"2026-12-10","fields":{"amount":{"type":"number","decimals":2},"status":{"type":"enum","values":["Open","Closed"]},"flag":{"type":"boolean"},"note":{"type":"text","nullable":true}}}'
	rext := h.handle(cov_post('/evaluate', ext_payload))
	assert rext.status_code == 200, 'expected 200, got ${rext.status_code}: ${rext.body}'
	assert rext.body.contains('"amount":42.50')
	assert rext.body.contains('"status":"Open"')
	assert (rext.header.get_custom('X-ESV-Max-Context-Tokens') or { '' }).len > 0
}

// =========================================================================
// 7. http_helpers.v (headers, JSON escape, query, auth, CORS, budget)
// =========================================================================

fn test_http_helpers_complete_surface() {
	// jstr escaping
	assert jstr('a"b\\c\nd\te') == '"a\\"b\\\\c\\nd\\te"'

	// CORS sensitive path stripping & preflight
	assert is_sensitive_cors_path('/admin')
	assert is_sensitive_cors_path('/admin/knobs')
	assert is_sensitive_cors_path('/v1/kv/export')
	assert !is_sensitive_cors_path('/v1/models')
	r_pub := strip_cors_if_sensitive(json_resp(.ok, '{}'), '/v1/models')
	assert (r_pub.header.get(.access_control_allow_origin) or { '' }) == '*'
	r_priv := strip_cors_if_sensitive(json_resp(.ok, '{}'), '/admin/knobs')
	assert !r_priv.header.contains(.access_control_allow_origin)
	pf_pub := cors_preflight_resp_for_req(http.Request{}, '')
	assert pf_pub.status_code == 204
	assert (pf_pub.header.get(.access_control_allow_origin) or { '' }) == '*'
	pf_priv := cors_preflight_resp_for_req(http.Request{}, '/admin/knobs')
	assert !pf_priv.header.contains(.access_control_allow_origin)

	// knob_err_resp (untagged & tagged)
	ke_plain := knob_err_resp('unknown knob: foo')
	assert ke_plain.status_code == 400 && ke_plain.body.contains('"code":"invalid_knob"')

	// hex_digit_val, url_decode_query_component, parse_query_params
	assert hex_digit_val(`0`) == 0 && hex_digit_val(`a`) == 10 && hex_digit_val(`F`) == 15
	assert hex_digit_val(`g`) == -1
	assert url_decode_query_component('hello+world%21%20%3D%ZZ') == 'hello world! =%ZZ'
	qp := parse_query_params('/metrics?format=json&a=1+2&flag&x=%2Fpath')
	assert qp['format'] == 'json' && qp['a'] == '1 2' && qp['flag'] == '' && qp['x'] == '/path'

	// has_header_token
	assert has_header_token('keep-alive, Upgrade', 'upgrade')
	assert !has_header_token('keep-alive', 'upgrade')

	// decode_json_object
	assert (decode_json_object('{"a":1}') or { panic('${err}') }).len == 1
	if _ := decode_json_object('[1,2]') {
		assert false, 'array must not decode as object'
	}

	// sanitize_f64 & sanitize_f32
	assert sanitize_f64(math.nan()) == 0.0
	assert sanitize_f64(math.inf(1)) == 0.0
	assert sanitize_f64(2.5) == 2.5
	assert sanitize_f32(f32(math.nan())) == f32(0.0)
	assert sanitize_f32(f32(1.5)) == f32(1.5)

	// constant_time_eq & check_auth
	assert constant_time_eq('abc', 'abc')
	assert !constant_time_eq('abc', 'abd')
	assert !constant_time_eq('abc', 'ab')
	_, mut h := cov_new_handler_with_key('my-secret-token', none)
	assert h.active_api_key() == 'my-secret-token'
	assert h.check_auth(cov_get('/health'), '/health')
	assert !h.check_auth(cov_get('/v1/models'), '/v1/models')
	mut req_bearer := cov_get('/v1/models')
	req_bearer.header.set(.authorization, 'bEaReR my-secret-token')
	assert h.check_auth(req_bearer, '/v1/models')
	mut req_xkey := cov_get('/v1/models')
	req_xkey.header.set_custom('X-API-Key', 'my-secret-token') or {}
	assert h.check_auth(req_xkey, '/v1/models')
	mut req_wrong := cov_get('/v1/models')
	req_wrong.header.set(.authorization, 'Bearer wrong')
	assert !h.check_auth(req_wrong, '/v1/models')

	// parse_tools, parse_messages, parse_sampler_params, parse_logit_bias, parse_logprobs_opts
	pm := decode_json_object('{"tools":[{"type":"function","function":{"name":"f1","description":"d","parameters":{"type":"object"}}}],"messages":[{"role":"user","content":[{"type":"text","text":"hi "}]},{"role":"assistant","content":"","reasoning_content":"r","tool_calls":[{"id":"c1","type":"function","function":{"name":"f1","arguments":{"k":1}}}]}],"max_completion_tokens":64,"stop":["END","STOP"],"temperature":0.5,"logit_bias":{"0":-5.0,"42":1.5,"bad":2.0},"logprobs":5,"top_logprobs":99,"min_tokens":4,"n":2,"best_of":3,"thinking":{"budget_tokens":200},"reasoning":{"effort":"high"}}') or {
		panic('${err}')
	}
	assert parse_tools(pm).len == 1
	pmsgs := parse_messages(pm)
	assert pmsgs.len == 2 && pmsgs[0].content == 'hi ' && pmsgs[1].tool_calls.len == 1
	sp := parse_sampler_params(pm)
	assert sp.max_tokens == 64 && sp.stop.len == 2
	lb := parse_logit_bias(pm)
	assert lb[0] == f32(-5.0) && lb[42] == f32(1.5) && lb.len == 2
	want_lp, top_lp := parse_logprobs_opts(pm)
	assert want_lp && top_lp == 20 // clamped to 20
	// Also test logprobs integer alone (no top_logprobs) -> regression check for i64 in json2
	want_lp2, top_lp2 := parse_logprobs_opts(decode_json_object('{"logprobs":3}') or { panic('${err}') })
	assert want_lp2 && top_lp2 == 3, 'integer logprobs:3 must enable logprobs with top_n=3, got (${want_lp2}, ${top_lp2})'

	extras := parse_request_budget_extras(pm, lb, want_lp, top_lp)
	assert extras.min_tokens == 4 && extras.n_branches == 2 && extras.best_of == 3
		&& extras.thinking_budget_tokens == 200 && extras.reasoning_effort == 'high'

	// encode_json_typed_value: valid JSON guaranteed for every input!
	assert encode_json_typed_value('true') == 'true'
	assert encode_json_typed_value('null') == 'null'
	assert encode_json_typed_value('{"a":1}') == '{"a":1}'
	assert encode_json_typed_value('-42.5') == '-42.5'
	// Adversarial malformed numeric-looking strings MUST be JSON-quoted so output stays valid JSON!
	for tricky in ['-.', '.5', '5.', '007', '-01', '01.5'] {
		enc := encode_json_typed_value(tricky)
		_ = json2.decode[json2.Any](enc) or {
			panic('encode_json_typed_value(${tricky}) produced invalid JSON: ${enc} (${err})')
		}
	}

	// encode_tool_call_json
	tc_json := encode_tool_call_json(cognition.ParsedToolCall{
		name: 'calc'
		args: {
			'b': '2'
			'a': 'true'
		}
	}, 0, 'call_1')
	assert tc_json.contains('"name":"calc"') && tc_json.contains('\\"a\\":true,\\"b\\":2')

	// extract_template_json, with_budget_headers, with_step_header, next_req_id
	tj, rfj := extract_template_json(decode_json_object('{"tools":[{"type":"function"}],"response_format":{"type":"json_object"},"response_templates":{"t":1}}') or {
		panic('${err}')
	})
	assert tj.len > 0 && rfj.contains('response_format') && rfj.contains('response_templates')
	b_resp := with_step_header(with_budget_headers(json_resp(.ok, '{}'), h.compute_budget_for_request(10,
		sp, false, extras)), 7)
	assert (b_resp.header.get_custom('x-esv-step-index') or { '' }) == '7'
	assert (b_resp.header.get_custom('X-ESV-Max-Context-Tokens') or { '' }).len > 0
	no_step := with_step_header(json_resp(.ok, '{}'), -1)
	assert !no_step.header.contains_custom('x-esv-step-index')
	id_a := h.next_req_id('req')
	id_b := h.next_req_id('req')
	assert id_a != id_b && id_a.starts_with('req-')
}

// =========================================================================
// 8. http.v (resolve_stop_tokens_from_tok, sched_owner_mode_from_env, new_handler, serve_tcp_conn_bounded)
// =========================================================================

fn test_http_core_setup_and_bounded_conn() {
	// resolve_stop_tokens_from_tok fallback & with tokenizer
	def_stops := resolve_stop_tokens_from_tok(none)
	assert def_stops == [u32(151643), u32(151645)]
	tok := tokenizer.BpeTokenizer{
		added_tokens: {
			'<|endoftext|>': u32(10)
		}
		vocab:        {
			'<|im_end|>': u32(20)
		}
	}
	custom_stops := resolve_stop_tokens_from_tok(tok)
	assert custom_stops == [u32(10), u32(20)]

	// sched_owner_mode_from_env
	prev_env := os.getenv('ESV_SCHED_OWNER')
	defer {
		if prev_env.len > 0 {
			os.setenv('ESV_SCHED_OWNER', prev_env, true)
		} else {
			os.unsetenv('ESV_SCHED_OWNER')
		}
	}
	os.setenv('ESV_SCHED_OWNER', 'off', true)
	assert sched_owner_mode_from_env() == .off
	os.setenv('ESV_SCHED_OWNER', 'serial', true)
	assert sched_owner_mode_from_env() == .serial
	os.setenv('ESV_SCHED_OWNER', 'continuous', true)
	assert sched_owner_mode_from_env() == .continuous

	// new_handler invariants
	_, mut h := cov_new_handler(none)
	assert h.compaction_secret.len == 32
	assert h.stop_ids.len >= 2
	assert h.s1_idem != unsafe { nil }
	assert h.resp_store != unsafe { nil }

	// serve_tcp_conn_bounded releases semaphore slot cleanly on connection close
	mut ln := net.listen_tcp(.ip, '127.0.0.1:0') or { panic('listen failed: ${err}') }
	defer {
		ln.close() or {}
	}
	addr := ln.addr() or { panic('${err}') }
	sem := chan bool{cap: 1}
	sem <- true
	mut h_ptr := &h
	th := spawn fn [mut ln, mut h_ptr, sem] () {
		mut c := ln.accept() or { return }
		serve_tcp_conn_bounded(mut h_ptr, mut c, sem)
	}()
	mut cli := net.dial_tcp(addr.str()) or { panic('dial failed: ${err}') }
	cli.set_read_timeout(3 * time.second)
	cli.write_string('GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n') or {
		panic('${err}')
	}
	mut buf := []u8{len: 4096}
	n := cli.read(mut buf) or { 0 }
	cli.close() or {}
	th.wait()
	assert n > 0 && buf[..n].bytestr().contains('200 OK')
	// Semaphore slot must have been released so we can acquire again without blocking
	mut reacquired := false
	select {
		sem <- true {
			reacquired = true
		}
		else {
			reacquired = false
		}
	}
	assert reacquired, 'serve_tcp_conn_bounded must release semaphore slot on exit'
}

fn test_endpoints_auth_multimodal_and_grammar() {
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut pt := kv.new_page_table(16, 256, true, true)
	mut h := new_handler(mut cs, mut pt, ServerOptions{
		host:    '127.0.0.1'
		api_key: 'w2c-key'
		infer_fn: fn (_p []u32, _s cognition.SamplerParams, _l cognition.LoopDecision) InferenceResult {
			return InferenceResult{
				chunks:            ['hello world']
				completion_tokens: 2
				finish_reason:     'stop'
			}
		}
	})
	mut xkey_hdr := http.new_header()
	xkey_hdr.add_custom('x-api-key', 'w2c-key') or {}

	// 1. x-api-key auth + /v1/telemetry
	r_tel := h.handle(http.Request{ method: .get, url: '/v1/telemetry', header: xkey_hdr })
	assert r_tel.status_code == 200
	assert r_tel.body.contains('"kv_tiers"') && r_tel.body.contains('"nvml"') && r_tel.body.contains('"ecu"')

	// 2. /api/expert-heat & /debug/kernel-coverage
	r_eh := h.handle(http.Request{ method: .get, url: '/api/expert-heat', header: xkey_hdr })
	assert r_eh.status_code == 200 && r_eh.body.contains('"num_experts"')
	r_kc := h.handle(http.Request{ method: .get, url: '/debug/kernel-coverage', header: xkey_hdr })
	assert r_kc.status_code == 200 && r_kc.body.contains('"graph_hits"')

	// 3. /v1/prewarm
	r_pw := h.handle(http.Request{
		method: .post
		url:    '/v1/prewarm'
		header: xkey_hdr
		data:   '{"prompt":"hello prewarm prefix"}'
	})
	assert r_pw.status_code == 200 && r_pw.body.contains('"ok":true')

	// 4. /mcp JSON-RPC initialize & tools/list
	r_mcp := h.handle(http.Request{
		method: .post
		url:    '/mcp'
		header: xkey_hdr
		data:   '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
	})
	assert r_mcp.status_code == 200 && r_mcp.body.contains('esv_telemetry')

	// 5. /v1/ws/prefill
	r_ws := h.handle(http.Request{
		method: .post
		url:    '/v1/ws/prefill'
		header: xkey_hdr
		data:   '{"text":"hello world partial"}'
	})
	assert r_ws.status_code == 200 && r_ws.body.contains('"stable_len":12')

	// 6. /sleep & /wake
	r_sl := h.handle(http.Request{ method: .post, url: '/sleep', header: xkey_hdr })
	assert r_sl.status_code == 200 && r_sl.body.contains('"sleeping":true')
	r_wk := h.handle(http.Request{ method: .post, url: '/wake', header: xkey_hdr })
	assert r_wk.status_code == 200 && r_wk.body.contains('"sleeping":false')

	// 7. /v1/cache/memory & /v1/replica/identity
	r_cm := h.handle(http.Request{ method: .get, url: '/v1/cache/memory', header: xkey_hdr })
	assert r_cm.status_code == 200 && r_cm.body.contains('"namespace_hash"')
	r_ri := h.handle(http.Request{ method: .get, url: '/v1/replica/identity', header: xkey_hdr })
	assert r_ri.status_code == 200 && r_ri.body.contains('"kv_codec":"nvfp4"')

	// 8. /slots/:id save/restore/erase
	r_ss := h.handle(http.Request{ method: .post, url: '/slots/0?action=save', header: xkey_hdr, data: '{"filename":"s0.bin"}' })
	assert r_ss.status_code == 200 && r_ss.body.contains('"action":"save"')
	r_sr := h.handle(http.Request{ method: .post, url: '/slots/0?action=restore', header: xkey_hdr })
	assert r_sr.status_code == 200 && r_sr.body.contains('"filename":"s0.bin"')
	r_se := h.handle(http.Request{ method: .post, url: '/slots/0?action=erase', header: xkey_hdr })
	assert r_se.status_code == 200 && r_se.body.contains('"action":"erase"')

	// 9. /v1/v1/messages alias + cache_control
	r_am := h.handle(http.Request{
		method: .post
		url:    '/v1/v1/messages'
		header: xkey_hdr
		data:   '{"model":"engine-synthesis","max_tokens":16,"messages":[{"role":"user","content":[{"type":"text","text":"hi","cache_control":{"type":"ephemeral"}}]}]}'
	})
	assert r_am.status_code == 200 && r_am.body.contains('"type":"message"')

	// 10. stream_options.include_usage (true vs false)
	r_iu_true := h.handle(http.Request{
		method: .post
		url:    '/v1/chat/completions'
		header: xkey_hdr
		data:   '{"model":"engine-synthesis","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"hi"}]}'
	})
	assert r_iu_true.status_code == 200 && r_iu_true.body.contains('"usage":')
	r_iu_false := h.handle(http.Request{
		method: .post
		url:    '/v1/chat/completions'
		header: xkey_hdr
		data:   '{"model":"engine-synthesis","stream":true,"stream_options":{"include_usage":false},"messages":[{"role":"user","content":"hi"}]}'
	})
	assert r_iu_false.status_code == 200 && !r_iu_false.body.contains('"usage":')

	// 11. Image parsing + clear HTTP 400 when vision encoder is absent (never silently dropped)
	r_img_oai := h.handle(http.Request{
		method: .post
		url:    '/v1/chat/completions'
		header: xkey_hdr
		data:   '{"model":"engine-synthesis","messages":[{"role":"user","content":[{"type":"text","text":"describe"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}]}'
	})
	assert r_img_oai.status_code == 400 && r_img_oai.body.contains('invalid_multimodal_input')
	r_img_anth := h.handle(http.Request{
		method: .post
		url:    '/v1/messages'
		header: xkey_hdr
		data:   '{"model":"engine-synthesis","max_tokens":16,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}}]}]}'
	})
	assert r_img_anth.status_code == 400 && r_img_anth.body.contains('Multimodal input error')

	// 12. GBNF grammar valid vs invalid
	r_gbnf_ok := h.handle(http.Request{
		method: .post
		url:    '/v1/chat/completions'
		header: xkey_hdr
		data:   '{"model":"engine-synthesis","grammar":"root ::= \\"yes\\" | \\"no\\"","messages":[{"role":"user","content":"pick"}]}'
	})
	assert r_gbnf_ok.status_code == 200
	r_gbnf_bad := h.handle(http.Request{
		method: .post
		url:    '/v1/chat/completions'
		header: xkey_hdr
		data:   '{"model":"engine-synthesis","grammar":"::: invalid","messages":[{"role":"user","content":"pick"}]}'
	})
	assert r_gbnf_bad.status_code == 400 && r_gbnf_bad.body.contains('invalid_grammar')

	// 13. Loopback DNS-rebinding guard blocks evil Host on /admin/knobs
	mut evil_hdr := http.new_header(key: .host, value: 'evil.attacker.com:8888')
	evil_hdr.add_custom('x-api-key', 'w2c-key') or {}
	r_rebind := h.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: evil_hdr
		data:   '{"chunk_size":1024}'
	})
	assert r_rebind.status_code == 403 && r_rebind.body.contains('dns_rebinding_blocked')
}

fn test_responses_api_null_fields_developer_role_and_reasoning_none() {
	_, mut h := cov_new_handler(none)
	req_body := '{"model":"test-model","instructions":"Be concise.","input":[{"role":"developer","content":"Use English."},{"role":"user","content":"Hi"}],"tools":null,"temperature":null,"top_p":null,"max_output_tokens":null,"text":null,"stop":null,"store":null,"stream":null,"background":null,"reasoning":{"effort":"none"},"stream_options":{"include_obfuscation":false}}'
	m := decode_json_object(req_body) or { panic('${err}') }
	prep := h.prepare_responses_prompt(m, none, false) or {
		assert false, 'prepare_responses_prompt rejected valid null fields: ${err}'
		return
	}
	assert !prep.enable_think
	assert !prep.prompt.contains('<|im_start|>developer')
	assert prep.prompt.contains('<|im_start|>system\nUse English.')

	r := h.handle(http.Request{
		method: .post
		url:    '/v1/responses'
		data:   req_body
	})
	assert r.status_code == 200, 'expected 200 on null optional fields, got ${r.status_code}: ${r.body}'
}

fn test_multimodal_image_and_video_parsing_across_all_apis() {
	// 1. Chat completions: PNG + WebP + multi-frame video array + MP4 video_url
	chat_json := '{"model":"test-model","messages":[{"role":"user","content":[{"type":"text","text":"Inspect:"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}},{"type":"image_url","image_url":"data:image/webp;base64,UklGRg=="},{"type":"video","video":["data:image/png;base64,AA==","data:image/png;base64,BB==","data:image/png;base64,CC=="],"fps":1.5},{"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAAIGZ0eXBpc29t","fps":2.0}}]}]}'
	chat_map := decode_json_object(chat_json) or { panic('${err}') }
	chat_msgs, chat_media := parse_messages_with_media(chat_map)
	assert chat_msgs.len == 1
	assert chat_media.len == 4
	assert chat_media[0].kind == 'image' && chat_media[0].url.starts_with('data:image/png')
	assert chat_media[1].kind == 'image' && chat_media[1].url.starts_with('data:image/webp')
	assert chat_media[2].kind == 'video' && chat_media[2].frame_urls.len == 3 && chat_media[2].fps == f32(1.5)
	assert chat_media[3].kind == 'video' && chat_media[3].url.starts_with('data:video/mp4') && chat_media[3].fps == f32(2.0)

	// 2. OpenAI Responses API: input_image + input_video frames
	resp_json := '{"model":"test-model","input":[{"role":"user","content":[{"type":"input_text","text":"Watch:"},{"type":"input_image","image_url":"data:image/jpeg;base64,/9j/"},{"type":"input_video","frames":["data:image/png;base64,AA==","data:image/png;base64,BB=="],"fps":4.0}]}]}'
	resp_map := decode_json_object(resp_json) or { panic('${err}') }
	resp_msgs, resp_media := parse_responses_input_items_with_media(resp_map, false, []u8{}, 0) or {
		assert false, 'parse_responses_input_items_with_media failed: ${err}'
		return
	}
	assert resp_msgs.len == 1
	assert resp_media.len == 2
	assert resp_media[0].kind == 'image'
	assert resp_media[1].kind == 'video' && resp_media[1].frame_urls.len == 2 && resp_media[1].fps == f32(4.0)

	// 3. Anthropic /v1/messages: base64 image + video_url
	anth_json := '{"model":"test-model","max_tokens":16,"messages":[{"role":"user","content":[{"type":"text","text":"See:"},{"type":"image","source":{"type":"base64","media_type":"image/webp","data":"UklGRg=="}},{"type":"video_url","video_url":{"url":"data:video/mp4;base64,AAAAIGZ0eXBpc29t"}}]}]}'
	anth_map := decode_json_object(anth_json) or { panic('${err}') }
	anth_msgs, anth_media, _ := parse_anthropic_messages_full(anth_map)
	assert anth_msgs.len == 1
	assert anth_media.len == 2
	assert anth_media[0].kind == 'image' && anth_media[0].url == 'data:image/webp;base64,UklGRg=='
	assert anth_media[1].kind == 'video' && anth_media[1].url.starts_with('data:video/mp4')

	// 4. Token estimation handles both images and multi-frame videos
	_, h := cov_new_handler(none)
	est := h.estimate_media_tokens(chat_media)
	assert est > 0
}

fn test_completions_null_sampler_fields_preserve_defaults_and_http_200() {
	null_req := '{"model":"test-model","messages":[{"role":"user","content":"Hello"}],"temperature":null,"top_p":null,"top_k":null,"min_p":null,"repetition_penalty":null,"presence_penalty":null,"frequency_penalty":null,"seed":null,"max_tokens":null,"max_completion_tokens":null,"stop":null,"tools":null,"tool_choice":null,"response_format":null,"stream_options":null,"enable_thinking":null,"reasoning_effort":"none"}'
	req_map := decode_json_object(null_req) or { panic('${err}') }
	sp := parse_sampler_params(req_map)
	// Null fields MUST preserve SamplerParams defaults (never collapse to unfiltered top_p=1/top_k=0/min_p=0 or max_tokens=1)
	assert sp.temperature == f32(0.8)
	assert sp.top_p == f32(0.8)
	assert sp.top_k == 40
	assert sp.min_p == f32(0.05)
	assert sp.max_tokens == 4096

	// max_tokens: null must still fall through to max_completion_tokens
	mct_map := decode_json_object('{"max_tokens":null,"max_completion_tokens":256}') or { panic('${err}') }
	sp2 := parse_sampler_params(mct_map)
	assert sp2.max_tokens == 256

	_, mut h := cov_new_handler(none)
	r := h.handle(http.Request{
		method: .post
		url:    '/v1/chat/completions'
		data:   null_req
	})
	assert r.status_code == 200, 'expected 200 on /v1/chat/completions with null fields, got ${r.status_code}: ${r.body}'

	// CORS preflight must echo custom SDK headers on non-sensitive paths
	mut cors_hdr := http.new_header()
	cors_hdr.set_custom('Access-Control-Request-Headers', 'authorization, content-type, x-stainless-os, openai-beta') or {}
	r_opt := h.handle(http.Request{
		method: .options
		url:    '/v1/chat/completions'
		header: cors_hdr
	})
	assert r_opt.status_code == 204
	allow_h := r_opt.header.get(.access_control_allow_headers) or { '' }
	assert allow_h.contains('x-stainless-os') && allow_h.contains('openai-beta')

	// GET /v1/models/{id} returns 200 for served_name and 404 for unknown
	r_m_ok := h.handle(cov_get('/v1/models/test-model'))
	assert r_m_ok.status_code == 200 && r_m_ok.body.contains('"id":"test-model"')
	r_m_404 := h.handle(cov_get('/v1/models/does-not-exist'))
	assert r_m_404.status_code == 404 && r_m_404.body.contains('model_not_found')
}

fn test_symlink_model_dir_retarget_changes_namespace_hash() {
	tmp := os.join_path(os.temp_dir(), 'es_symlink_ns_test_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	dir_a := os.join_path(tmp, 'model_a')
	dir_b := os.join_path(tmp, 'model_b')
	disk_dir := os.join_path(tmp, 'disk_tier')
	link_path := os.join_path(tmp, 'medium')
	os.mkdir_all(dir_a) or { panic('${err}') }
	os.mkdir_all(dir_b) or { panic('${err}') }
	defer {
		os.rmdir_all(tmp) or {}
	}

	os.symlink(dir_a, link_path) or { panic('symlink a failed: ${err}') }
	mut cs1 := config.new_config_store(config.RuntimeConfig{
		served_name:    'medium'
		model_dir:      link_path
		disk_tier_path: disk_dir
	})
	mut pt1 := kv.new_page_table(32, 256, true, true)
	h1 := new_handler(mut cs1, mut pt1, ServerOptions{})

	os.rm(link_path) or { panic('rm symlink failed: ${err}') }
	os.symlink(dir_b, link_path) or { panic('symlink b failed: ${err}') }
	mut cs2 := config.new_config_store(config.RuntimeConfig{
		served_name:    'medium'
		model_dir:      link_path
		disk_tier_path: disk_dir
	})
	mut pt2 := kv.new_page_table(32, 256, true, true)
	h2 := new_handler(mut cs2, mut pt2, ServerOptions{})

	assert h1.namespace_hash != 0
	assert h2.namespace_hash != 0
	assert h1.namespace_hash != h2.namespace_hash, 'retargeting model alias symlink must change DiskTier namespace_hash'
}

fn test_responses_previous_response_id_multimodal_media_preservation_and_no_bleed() {
	_, mut h := cov_new_handler(none)
	att_a := MediaAttachment{
		kind: 'image'
		url:  'data:image/png;base64,IMAGE_A_BASE64_PAYLOAD'
	}
	att_b_url := 'data:image/png;base64,IMAGE_B_BASE64_PAYLOAD'
	h.resp_store.put(StoredResponse{
		id:         'resp_turn1_img_a'
		created_at: time.now().unix()
		model:      'test-model'
		status:     'completed'
		messages:   [
			tokenizer.ChatMessage{
				role:    'user'
				content: 'Describe image A: <|esv_media_0|>'
			},
			tokenizer.ChatMessage{
				role:    'assistant'
				content: 'Image A shows a red square.'
			},
		]
		media:       [att_a]
		output_text: 'Image A shows a red square.'
		stored:      true
	})

	// Turn 2 with Image B: must preserve Turn 1 media[0]=A and assign Turn 2 media[1]=B with <|esv_media_1|>
	turn2_img_body := '{"model":"test-model","previous_response_id":"resp_turn1_img_a","input":[{"role":"user","content":[{"type":"input_text","text":"Now describe image B: "},{"type":"input_image","image_url":${jstr(att_b_url)}}]}]}'
	turn2_img_map := decode_json_object(turn2_img_body) or { panic('${err}') }
	prep_img := h.prepare_responses_prompt(turn2_img_map, none, true) or {
		assert false, 'prepare_responses_prompt (turn 2 image B) failed: ${err}'
		return
	}
	assert prep_img.media.len == 2
	assert prep_img.media[0].url == att_a.url
	assert prep_img.media[1].url == att_b_url
	idx_t1 := prep_img.prompt.index('Describe image A: ') or { -1 }
	idx_m0 := prep_img.prompt.index('<|esv_media_0|>') or { -1 }
	idx_t2 := prep_img.prompt.index('Now describe image B: ') or { -1 }
	idx_m1 := prep_img.prompt.index('<|esv_media_1|>') or { -1 }
	assert idx_t1 >= 0 && idx_m0 > idx_t1 && idx_t2 > idx_m0 && idx_m1 > idx_t2
	assert prep_img.prompt.count('<|esv_media_0|>') == 1
	assert prep_img.prompt.count('<|esv_media_1|>') == 1

	// Turn 2 text-only: must preserve Turn 1 Image A in prep.media
	turn2_txt_body := '{"model":"test-model","previous_response_id":"resp_turn1_img_a","input":"What color was the first image?"}'
	turn2_txt_map := decode_json_object(turn2_txt_body) or { panic('${err}') }
	prep_txt := h.prepare_responses_prompt(turn2_txt_map, none, true) or {
		assert false, 'prepare_responses_prompt (turn 2 text-only) failed: ${err}'
		return
	}
	assert prep_txt.media.len == 1
	assert prep_txt.media[0].url == att_a.url
	assert prep_txt.prompt.count('<|esv_media_0|>') == 1
	assert !prep_txt.prompt.contains('<|esv_media_1|>')
}

fn test_tool_output_image_extraction_responses_and_anthropic() {
	// 1. /v1/responses function_call_output array containing input_image
	fco_json := '{"input":[{"type":"function_call_output","call_id":"call_img_1","output":[{"type":"input_text","text":"Captured screen: "},{"type":"input_image","image_url":"data:image/png;base64,FCO_IMG_DATA"}]}]}'
	fco_map := decode_json_object(fco_json) or { panic('${err}') }
	fco_msgs, fco_media := parse_responses_input_items_with_media(fco_map, false, []u8{}, 0) or {
		assert false, 'parse_responses_input_items_with_media failed: ${err}'
		return
	}
	assert fco_media.len == 1
	assert fco_media[0].kind == 'image'
	assert fco_media[0].url == 'data:image/png;base64,FCO_IMG_DATA'
	assert fco_msgs.len == 1
	assert fco_msgs[0].role == 'tool'
	assert fco_msgs[0].tool_call_id == 'call_img_1'
	assert fco_msgs[0].content == 'Captured screen: <|esv_media_0|>'
	assert !fco_msgs[0].content.contains('FCO_IMG_DATA')

	// Non-zero media_offset shifts placeholder index cleanly
	fco_msgs_off, fco_media_off := parse_responses_input_items_with_media(fco_map, false, []u8{}, 2) or {
		assert false, 'parse_responses_input_items_with_media(offset=2) failed: ${err}'
		return
	}
	assert fco_media_off.len == 1
	assert fco_msgs_off[0].content == 'Captured screen: <|esv_media_2|>'

	// 2. Anthropic /v1/messages tool_result containing image block
	anth_json := '{"model":"test-model","max_tokens":16,"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_img_1","content":[{"type":"text","text":"Tool screenshot: "},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"ANTH_TOOL_IMG_B64"}}]}]}]}'
	anth_map := decode_json_object(anth_json) or { panic('${err}') }
	anth_msgs, anth_media, _ := parse_anthropic_messages_full(anth_map)
	assert anth_media.len == 1
	assert anth_media[0].kind == 'image'
	assert anth_media[0].url == 'data:image/png;base64,ANTH_TOOL_IMG_B64'
	assert anth_msgs.len == 1
	assert anth_msgs[0].role == 'tool'
	assert anth_msgs[0].tool_call_id == 'toolu_img_1'
	assert anth_msgs[0].content == 'Tool screenshot: <|esv_media_0|>'
	assert !anth_msgs[0].content.contains('ANTH_TOOL_IMG_B64')
}

fn test_compute_mrope_pos_delta_and_stored_response_media_bytes() {
	// compute_mrope_pos_delta across 0, 1, and 2 image spans (plus video & zero-grid clamp)
	assert compute_mrope_pos_delta([]model.ImageEmbedSpan{}) == 0

	one_span := [
		model.ImageEmbedSpan{
			start_pos:  5
			num_tokens: 12
			grid_t:     1
			grid_h:     3
			grid_w:     4
		},
	]
	assert compute_mrope_pos_delta(one_span) == -8 // max(1,3,4) - 12

	two_spans := [
		model.ImageEmbedSpan{
			start_pos:  3
			num_tokens: 12
			grid_t:     1
			grid_h:     2
			grid_w:     6
		},
		model.ImageEmbedSpan{
			start_pos:  17
			num_tokens: 12
			grid_t:     1
			grid_h:     4
			grid_w:     3
		},
	]
	assert compute_mrope_pos_delta(two_spans) == -14 // (6 - 12) + (4 - 12)

	video_span := [
		model.ImageEmbedSpan{
			start_pos:  2
			num_tokens: 60
			grid_t:     4
			grid_h:     3
			grid_w:     5
		},
	]
	assert compute_mrope_pos_delta(video_span) == -55 // max(4,3,5) - 60

	// estimate_stored_response_bytes must account for media URL and frame_urls bytes
	base := StoredResponse{
		id:          'resp_bytes_1'
		model:       'test-model'
		output_text: 'ok'
	}
	img_url := 'data:image/png;base64,' + strings.repeat(`A`, 4096)
	frame_url := 'data:image/png;base64,' + strings.repeat(`B`, 512)
	with_media := StoredResponse{
		id:          base.id
		model:       base.model
		output_text: base.output_text
		media:       [
			MediaAttachment{
				kind:       'image'
				url:        img_url
				frame_urls: [frame_url]
			},
		]
	}
	base_sz := estimate_stored_response_bytes(base)
	media_sz := estimate_stored_response_bytes(with_media)
	assert media_sz > base_sz
	assert media_sz - base_sz == 'image'.len + img_url.len + 32 + frame_url.len + 16
}

fn test_sse_headers_and_trailing_slash_detection() {
	hdr := sse_headers_string()
	assert hdr.contains('Content-Type: text/event-stream\r\n')
	assert hdr.contains('Transfer-Encoding: chunked\r\n')
	assert hdr.contains('Cache-Control: no-cache, no-transform\r\n')
	assert hdr.contains('X-Accel-Buffering: no\r\n')
	assert hdr.contains('Connection: close\r\n')
	assert hdr.contains('Access-Control-Allow-Origin: *\r\n')

	stream_body := '{"model":"test-model","stream":true,"messages":[{"role":"user","content":"hi"}]}'
	ok_chat, _ := detect_streaming_sse_request(cov_post('/v1/chat/completions/', stream_body),
		'/v1/chat/completions/')
	assert ok_chat

	ok_resp, _ := detect_streaming_sse_request(cov_post('/v1/responses/', '{"model":"test-model","stream":true,"input":"hi"}'),
		'/v1/responses/')
	assert ok_resp

	not_stream, _ := detect_streaming_sse_request(cov_post('/v1/chat/completions/', '{"model":"test-model","stream":false,"messages":[]}'),
		'/v1/chat/completions/')
	assert !not_stream
}

fn cov_ws_mask_frame(opcode u8, payload []u8) []u8 {
	mask := [u8(0x37), 0xfa, 0x21, 0x3d]
	mut out := []u8{cap: payload.len + 14}
	out << u8(0x80) | (opcode & 0x0f)
	if payload.len < 126 {
		out << u8(0x80 | u8(payload.len))
	} else {
		out << u8(0x80 | 126)
		out << u8((payload.len >> 8) & 0xff)
		out << u8(payload.len & 0xff)
	}
	out << mask
	for i, b in payload {
		out << b ^ mask[i & 3]
	}
	return out
}

fn cov_ws_read_server_frame(mut cli net.TcpConn) !(u8, string) {
	mut hdr := []u8{len: 2}
	mut got := 0
	for got < 2 {
		n := cli.read(mut hdr[got..])!
		if n <= 0 {
			return error('eof')
		}
		got += n
	}
	opcode := hdr[0] & 0x0f
	mut plen := int(hdr[1] & 0x7f)
	if plen == 126 {
		mut ext := []u8{len: 2}
		mut eg := 0
		for eg < 2 {
			n := cli.read(mut ext[eg..])!
			if n <= 0 {
				return error('eof')
			}
			eg += n
		}
		plen = (int(ext[0]) << 8) | int(ext[1])
	}
	mut body := []u8{len: plen}
	mut bg := 0
	for bg < plen {
		n := cli.read(mut body[bg..])!
		if n <= 0 {
			return error('eof')
		}
		bg += n
	}
	return opcode, body.bytestr()
}

fn cov_p0_mock_infer(_p []u32, _params cognition.SamplerParams, _ld cognition.LoopDecision) InferenceResult {
	return InferenceResult{
		chunks:            ['hello ', 'world']
		completion_tokens: 2
		finish_reason:     'stop'
	}
}

fn test_ws_prefill_rfc6455_upgrade_prefill_commit_and_waking() {
	mut ws_hdr := http.new_header()
	ws_hdr.set(.upgrade, 'websocket')
	ws_hdr.set(.connection, 'Upgrade')
	ws_hdr.set_custom('Sec-WebSocket-Version', '13') or {}
	ws_hdr.set_custom('Sec-WebSocket-Key', 'dGhlIHNhbXBsZSBub25jZQ==') or {}
	ws_req := http.Request{
		method: .get
		url:    '/v1/ws/prefill'
		header: ws_hdr
	}
	assert is_websocket_upgrade(ws_req, '/v1/ws/prefill')

	// HTTP POST fallback still works and reports session_state
	_, mut h_post := cov_new_handler(cov_p0_mock_infer)
	r_post := h_post.handle(cov_post('/v1/ws/prefill', '{"prompt":"Hello world "}'))
	assert r_post.status_code == 200
	assert r_post.body.contains('"session_state":"ready"')
	assert r_post.body.contains('"stable_len":12')

	// Waking state when guest_guard is active
	h_post.guest_guard.active = true
	r_wake_post := h_post.handle(cov_post('/v1/ws/prefill', '{"prompt":"Hello "}'))
	assert r_wake_post.status_code == 200 && r_wake_post.body.contains('"session_state":"waking"')
	h_post.guest_guard.active = false

	// Live RFC-6455 WebSocket upgrade on /v1/ws/prefill
	mut ln := net.listen_tcp(.ip, '127.0.0.1:0') or { panic('listen: ${err}') }
	defer {
		ln.close() or {}
	}
	addr := ln.addr() or { panic('addr: ${err}') }
	mut h_ptr := &h_post
	t := spawn fn [mut h_ptr, mut ln] () {
		mut sconn := ln.accept() or { return }
		serve_tcp_conn(mut h_ptr, mut sconn)
	}()

	mut cli := net.dial_tcp(addr.str()) or { panic('dial: ${err}') }
	defer {
		cli.close() or {}
	}
	cli.set_read_timeout(5 * time.second)
	cli.write_string('GET /v1/ws/prefill HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n') or {
		panic('write upgrade: ${err}')
	}
	mut hs_buf := []u8{}
	mut one := []u8{len: 1}
	for {
		n := cli.read(mut one) or { panic('read hs: ${err}') }
		if n <= 0 {
			break
		}
		hs_buf << one[0]
		if hs_buf.len >= 4 && hs_buf[hs_buf.len - 4..].bytestr() == '\r\n\r\n' {
			break
		}
	}
	hs := hs_buf.bytestr()
	assert hs.starts_with('HTTP/1.1 101 Switching Protocols'), 'expected 101, got: ${hs}'

	// 1. Send prefill frame
	cli.write(cov_ws_mask_frame(0x01, '{"type":"prefill","prompt":"Hello world "}'.bytes())) or {
		panic('write prefill: ${err}')
	}
	op1, msg1 := cov_ws_read_server_frame(mut cli) or { panic('read prefill ack: ${err}') }
	assert op1 == 0x01
	assert msg1.contains('"type":"prefill.ack"')
	assert msg1.contains('"session_state":"ready"')
	assert msg1.contains('"prefilled":true')

	// 2. Send commit frame and receive commit.started + commit.delta + commit.done
	cli.write(cov_ws_mask_frame(0x01, '{"type":"commit","prompt":"Hello world "}'.bytes())) or {
		panic('write commit: ${err}')
	}
	mut saw_started := false
	mut saw_delta := false
	mut saw_done := false
	for _ in 0 .. 16 {
		op, msg := cov_ws_read_server_frame(mut cli) or { panic('read commit frame: ${err}') }
		assert op == 0x01
		if msg.contains('"type":"commit.started"') {
			saw_started = true
		} else if msg.contains('"type":"commit.delta"') {
			saw_delta = true
		} else if msg.contains('"type":"commit.done"') {
			saw_done = true
			break
		}
	}
	assert saw_started && saw_delta && saw_done

	// Close cleanly
	cli.write(cov_ws_mask_frame(0x08, [u8(0x03), 0xe8])) or {}
	t.wait()
}

fn test_slots_list_save_restore_erase_and_sleep_wake() {
	_, mut h := cov_new_handler(cov_p0_mock_infer)
	// Seed a page in PageTable for slot 2 with real non-zero payload
	h.pt.pages[0].state = .fp16_tail
	h.pt.pages[0].seq_id = 2
	h.pt.pages[0].phash = 0xdeadbeefcafebabe
	h.pt.pages[0].tok_count = 16
	h.pt.pages[0].data = [u8(1), 2, 3, 4, 5, 6, 7, 8]
	h.pt.seq_pages[2] = [0]
	h.pt.seq_lens[2] = 16

	// GET /slots
	r_list := h.handle(cov_get('/slots'))
	assert r_list.status_code == 200
	assert r_list.body.contains('"slots":[') && r_list.body.contains('"saved_slots":[')

	// POST /slots/2?action=save -> creates real snapshot + page hashes
	r_save := h.handle(cov_post('/slots/2?action=save', '{"filename":"slot2_test.json"}'))
	assert r_save.status_code == 200, 'save failed: ${r_save.body}'
	assert r_save.body.contains('"snapshot_id":')
	assert r_save.body.contains('deadbeefcafebabe')
	assert h.pt.snapshots.len == 1

	// Path traversal filename rejected
	r_bad := h.handle(cov_post('/slots/2?action=save', '{"filename":"../escape.json"}'))
	assert r_bad.status_code == 400 && r_bad.body.contains('invalid_filename')

	// POST /slots/2?action=restore
	r_rest := h.handle(cov_post('/slots/2?action=restore', '{}'))
	assert r_rest.status_code == 200 && r_rest.body.contains('"attached_pages":1')

	// POST /slots/2?action=erase -> releases snapshot
	r_erase := h.handle(cov_post('/slots/2?action=erase', '{}'))
	assert r_erase.status_code == 200 && h.pt.snapshots.len == 0

	// POST /sleep & /wake spills real page data (8 bytes, not dummy 64-byte zeros)
	r_sleep := h.handle(cov_post('/sleep', '{}'))
	assert r_sleep.status_code == 200
	assert r_sleep.body.contains('"sleeping":true')
	assert r_sleep.body.contains('"spilled_pages":1')
	assert r_sleep.body.contains('"spilled_bytes":8')

	r_wake := h.handle(cov_post('/wake', '{}'))
	assert r_wake.status_code == 200
	assert r_wake.body.contains('"sleeping":false')
	assert r_wake.body.contains('"restored_pages":1')
}

fn test_logprobs_bytes_top_logprobs_echo_and_cache_accounting() {
	_, mut h := cov_new_handler(cov_p0_mock_infer)

	// 1. /v1/chat/completions non-streaming with logprobs + top_logprobs
	r_chat := h.handle(cov_post('/v1/chat/completions', '{"model":"test-model","enable_thinking":false,"messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":2}'))
	assert r_chat.status_code == 200
	assert r_chat.body.contains('"prompt_tokens_details":{"cached_tokens":')
	assert r_chat.body.contains('"bytes":[') && !r_chat.body.contains('"bytes":null')
	assert r_chat.body.contains('"top_logprobs":[{')

	// 2. /v1/chat/completions streaming with logprobs + top_logprobs
	r_chat_s := h.handle(cov_post('/v1/chat/completions', '{"model":"test-model","enable_thinking":false,"stream":true,"messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":2}'))
	assert r_chat_s.status_code == 200
	assert r_chat_s.body.contains('"logprobs":{"content":[')
	assert r_chat_s.body.contains('"prompt_tokens_details":{"cached_tokens":')

	// 3. /v1/completions echo: true + logprobs (non-stream & stream)
	r_cmpl := h.handle(cov_post('/v1/completions', '{"model":"test-model","prompt":"PREFIX:","echo":true,"logprobs":2}'))
	assert r_cmpl.status_code == 200
	assert r_cmpl.body.contains('PREFIX:')
	assert r_cmpl.body.contains('"top_logprobs":[{')

	r_cmpl_s := h.handle(cov_post('/v1/completions', '{"model":"test-model","stream":true,"prompt":"PREFIX:","echo":true,"logprobs":2}'))
	assert r_cmpl_s.status_code == 200
	assert r_cmpl_s.body.contains('"text":"PREFIX:"')
	assert r_cmpl_s.body.contains('"logprobs":{"tokens":[')

	// 4. /v1/responses emits prompt_tokens_details & input_tokens_details
	r_resp := h.handle(cov_post('/v1/responses', '{"model":"test-model","input":"hello"}'))
	assert r_resp.status_code == 200
	assert r_resp.body.contains('"prompt_tokens_details":{"cached_tokens":')
	assert r_resp.body.contains('"input_tokens_details":{"cached_tokens":')
}

fn test_anthropic_fidelity_tool_choice_parallel_and_banned_strings() {
	multi_tool_infer := fn (_p []u32, _params cognition.SamplerParams, _ld cognition.LoopDecision) InferenceResult {
		return InferenceResult{
			chunks:            ['<think>plan</think><tool_call><function=fn_a><parameter=x>1</parameter></function></tool_call><tool_call><function=fn_b><parameter=y>2</parameter></function></tool_call>']
			completion_tokens: 12
			finish_reason:     'stop'
		}
	}
	_, mut h := cov_new_handler(multi_tool_infer)

	// 1. Anthropic input thinking block + tool_result.is_error parsing
	anth_in := decode_json_object('{"messages":[{"role":"assistant","content":[{"type":"thinking","thinking":"prior thought","signature":"sig1"},{"type":"text","text":"calling"}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","is_error":true,"content":"boom"}]}]}') or {
		panic('${err}')
	}
	parsed_msgs, _, _ := parse_anthropic_messages_full(anth_in)
	assert parsed_msgs.len == 2
	assert parsed_msgs[0].reasoning_content == 'prior thought'
	assert parsed_msgs[1].role == 'tool' && parsed_msgs[1].content.contains('[tool_error] boom')

	// 2. Anthropic non-stream: signature on thinking + disable_parallel_tool_use caps to 1 tool_use + cache token fields
	r_anth := h.handle(cov_post('/v1/messages', '{"model":"test-model","max_tokens":64,"tools":[{"name":"fn_a","input_schema":{}},{"name":"fn_b","input_schema":{}}],"tool_choice":{"type":"any","disable_parallel_tool_use":true},"messages":[{"role":"user","content":"go"}]}'))
	assert r_anth.status_code == 200, 'anth failed: ${r_anth.body}'
	assert r_anth.body.contains('"signature":"')
	assert r_anth.body.contains('"cache_read_input_tokens":')
	assert r_anth.body.contains('"cache_creation_input_tokens":')
	assert r_anth.body.contains('"name":"fn_a"') && !r_anth.body.contains('"name":"fn_b"')

	// 3. Anthropic streaming: signature_delta emitted before content_block_stop
	r_anth_s := h.handle(cov_post('/v1/messages', '{"model":"test-model","max_tokens":64,"stream":true,"tools":[{"name":"fn_a","input_schema":{}},{"name":"fn_b","input_schema":{}}],"tool_choice":{"type":"any","disable_parallel_tool_use":true},"messages":[{"role":"user","content":"go"}]}'))
	assert r_anth_s.status_code == 200
	assert r_anth_s.body.contains('"type":"signature_delta"')
	assert r_anth_s.body.contains('"name":"fn_a"') && !r_anth_s.body.contains('"name":"fn_b"')

	// 4. OpenAI parallel_tool_calls: false caps to 1 tool_call; tool_choice required without tools -> 400
	r_oai := h.handle(cov_post('/v1/chat/completions', '{"model":"test-model","parallel_tool_calls":false,"tools":[{"type":"function","function":{"name":"fn_a"}},{"type":"function","function":{"name":"fn_b"}}],"tool_choice":"required","messages":[{"role":"user","content":"go"}]}'))
	assert r_oai.status_code == 200
	assert r_oai.body.contains('"name":"fn_a"') && !r_oai.body.contains('"name":"fn_b"')

	r_bad_tc := h.handle(cov_post('/v1/chat/completions', '{"model":"test-model","tool_choice":"required","messages":[{"role":"user","content":"go"}]}'))
	assert r_bad_tc.status_code == 400 && r_bad_tc.body.contains('invalid_tool_choice')

	// 5. banned_strings folded into params.stop & banned_tokens folded into logit_bias
	bs_map := decode_json_object('{"banned_strings":["FORBIDDEN"],"banned_tokens":[42]}') or {
		panic('${err}')
	}
	sp_bs := parse_sampler_params(bs_map)
	assert 'FORBIDDEN' in sp_bs.stop
	lb_bt := parse_logit_bias(bs_map)
	assert lb_bt[42] < -1000.0
}

fn test_telemetry_active_slots_array_and_mcp_prewarm() {
	_, mut h := cov_new_handler(cov_p0_mock_infer)
	r_tel := h.handle(cov_get('/v1/telemetry'))
	assert r_tel.status_code == 200
	assert r_tel.body.contains('"active_slots":[')
	assert r_tel.body.contains('"active_slot_count":0')

	r_mcp := h.handle(cov_post('/mcp', '{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"esv_prewarm","arguments":{"prompt":"warm this prefix"}}}'))
	assert r_mcp.status_code == 200
	assert r_mcp.body.contains('\\"prefilled\\":true')
}

fn test_security_p0_dns_rebinding_cors_health_ratelimit_and_nan() {
	// 1. decode_json_object rejects NaN/Infinity outside strings, accepts inside strings
	for bad in ['{"x":NaN}', '{"x":Infinity}', '{"x":-Infinity}'] {
		mut failed := false
		_ = decode_json_object(bad) or {
			failed = true
			map[string]json2.Any{}
		}
		assert failed, 'expected decode_json_object to reject ${bad}'
	}
	ok_str := decode_json_object('{"msg":"NaN and Infinity are fine in strings"}') or {
		panic('string containing NaN should decode: ${err}')
	}
	assert ok_str['msg']!.str().contains('NaN')

	// 2. Loopback DNS-rebinding applies across ALL routes (e.g. /v1/models), not just /admin
	_, mut h := cov_new_handler_with_key('sec-key', cov_p0_mock_infer)
	h.opts.host = '127.0.0.1'
	mut evil_hdr := http.new_header(key: .host, value: 'evil.attacker.com:8888')
	evil_hdr.set(.authorization, 'Bearer sec-key')
	r_rebind := h.handle(http.Request{
		method: .get
		url:    '/v1/models'
		header: evil_hdr
	})
	assert r_rebind.status_code == 403 && r_rebind.body.contains('dns_rebinding_blocked')

	// 3. /health/ trailing slash passes auth; /health hides internals when unauthenticated with api_key
	r_h_slash := h.handle(cov_get('/health/'))
	assert r_h_slash.status_code == 200
	assert r_h_slash.body == '{"status":"ok"}'
	mut ok_hdr := http.new_header(key: .authorization, value: 'Bearer sec-key')
	r_h_auth := h.handle(http.Request{
		method: .get
		url:    '/health'
		header: ok_hdr
	})
	assert r_h_auth.status_code == 200 && r_h_auth.body.contains('"served_name":')

	// 4. ESV_CORS_ORIGIN strict allowlist
	os.setenv('ESV_CORS_ORIGIN', 'https://app.example.com', true)
	defer {
		os.unsetenv('ESV_CORS_ORIGIN')
	}
	mut orig_ok := http.new_header(key: .origin, value: 'https://app.example.com')
	orig_ok.set(.authorization, 'Bearer sec-key')
	h.opts.host = '0.0.0.0'
	r_cors_ok := h.handle(http.Request{
		method: .get
		url:    '/v1/models'
		header: orig_ok
	})
	assert (r_cors_ok.header.get(.access_control_allow_origin) or { '' }) == 'https://app.example.com'
	mut orig_bad := http.new_header(key: .origin, value: 'https://evil.example.com')
	orig_bad.set(.authorization, 'Bearer sec-key')
	r_cors_bad := h.handle(http.Request{
		method: .get
		url:    '/v1/models'
		header: orig_bad
	})
	assert !r_cors_bad.header.contains(.access_control_allow_origin)

	// 5. Per-client token-bucket rate limiter
	rate_limit_reset()
	os.setenv('ESV_RATE_LIMIT_RPS', '2', true)
	defer {
		os.unsetenv('ESV_RATE_LIMIT_RPS')
		rate_limit_reset()
	}
	mut rl_hdr := http.new_header(key: .authorization, value: 'Bearer sec-key')
	rl_hdr.set_custom('X-Forwarded-For', '10.0.0.99') or {}
	r1 := h.handle(http.Request{ method: .get, url: '/v1/models', header: rl_hdr })
	r2 := h.handle(http.Request{ method: .get, url: '/v1/models', header: rl_hdr })
	r3 := h.handle(http.Request{ method: .get, url: '/v1/models', header: rl_hdr })
	assert r1.status_code == 200 && r2.status_code == 200 && r3.status_code == 429
	assert r3.body.contains('rate_limit_exceeded')
}


// ===== Extended API Tests, Adversarial Edge Cases & Invariant Proofs =====

fn test_d1_07_prompt_logprobs_chunked_and_invariants() {
	// 1. Logic correctness: chunked extraction bounds peak rows per chunk to <= chunk_size
	//    and produces exact 1:1 alignment with prompt_ids (pos 0 = 0.0 / null, pos i = teacher-forced lp).
	mut ids := []u32{cap: 300}
	for i := 0; i < 300; i++ {
		ids << u32(10 + i)
	}
	mut observed_chunks := []int{}
	mut obs_ptr := &observed_chunks
	lps := extract_chunked_prompt_logprobs(ids, 64, fn [mut obs_ptr] (chunk []u32, start_pos int) []f32 {
		unsafe {
			(*obs_ptr) << chunk.len
		}
		mut out := []f32{len: chunk.len}
		for i, _ in chunk {
			out[i] = -f32(start_pos + i + 1) * f32(0.01)
		}
		return out
	})
	// Invariant: 299 transitions across chunk_size=64 => 4 chunks of 64 + 1 tail chunk of 43 = 5 chunks, all <= 64.
	assert lps.len == 300
	assert observed_chunks == [64, 64, 64, 64, 43]
	for cl in observed_chunks {
		assert cl <= 64
	}
	assert lps[0].token_id == ids[0] && lps[0].logprob == f32(0.0)
	assert lps[1].token_id == ids[1] && lps[1].logprob < f32(0.0)
	assert lps[299].token_id == ids[299] && lps[299].logprob < f32(-2.98)

	// 2. End-to-end HTTP wiring on /v1/chat/completions and /v1/completions
	os.setenv('HQ_PROMPT_LOGPROBS_CHUNK', '32', true)
	defer {
		os.unsetenv('HQ_PROMPT_LOGPROBS_CHUNK')
	}
	assert prompt_logprobs_chunk_size() == 32
	_, mut h := cov_new_handler(cov_p0_mock_infer)
	r_chat := h.handle(cov_post('/v1/chat/completions', '{"model":"qwen4-test","messages":[{"role":"user","content":"Hello chunked prompt logprobs"}],"prompt_logprobs":2}'))
	assert r_chat.status_code == 200
	chat_m := decode_json_object(r_chat.body) or { panic('chat json: ${err}') }
	plp_arr := (chat_m['prompt_logprobs'] or { panic('missing prompt_logprobs') }).as_array()
	assert plp_arr.len > 5
	assert plp_arr[0] is json2.Null
	assert plp_arr[1] is map[string]json2.Any

	r_cmpl := h.handle(cov_post('/v1/completions', '{"model":"qwen4-test","prompt":"hello world","prompt_logprobs":true}'))
	assert r_cmpl.status_code == 200
	assert r_cmpl.body.contains('"prompt_logprobs":[null,')

	// 3. Adversarial edge cases: empty prompt_ids, negative/huge prompt_logprobs clamped, NaN chunk sanitized
	assert extract_chunked_prompt_logprobs([]u32{}, 64, fn (c []u32, _ int) []f32 {
		return []f32{len: c.len}
	}).len == 0
	neg_m := decode_json_object('{"prompt_logprobs":-5}') or { panic(err) }
	assert parse_prompt_logprobs_opt(neg_m) == 0
	huge_m := decode_json_object('{"prompt_logprobs":999}') or { panic(err) }
	assert parse_prompt_logprobs_opt(huge_m) == 20
	os.setenv('HQ_PROMPT_LOGPROBS_CHUNK', '0', true)
	assert prompt_logprobs_chunk_size() == 128

	// 4. Negative-control (sabotage) proof: omitting prompt_logprobs MUST NOT emit the field
	r_no_plp := h.handle(cov_post('/v1/completions', '{"model":"qwen4-test","prompt":"hello world"}'))
	assert r_no_plp.status_code == 200
	assert !r_no_plp.body.contains('"prompt_logprobs"')
}

fn test_d1_08_return_progress_timings_and_health_capabilities() {
	// 1. Logic correctness: RequestTimings math invariants
	tm := build_request_timings(100, 40, 20.0, 50, 100.0, 20.0, 120.0)
	assert tm.prompt_n == 100
	assert tm.cache_n == 40
	assert tm.predicted_n == 50
	// eval_prompt = 100 - 40 = 60 tokens in 20ms => 3000 tok/s, 0.3333 ms/tok
	assert tm.prompt_per_second > 2999.0 && tm.prompt_per_second < 3001.0
	// 50 tokens in 100ms => 500 tok/s, 2.0 ms/tok
	assert tm.predicted_per_second > 499.0 && tm.predicted_per_second < 501.0
	assert tm.predicted_per_token_ms > 1.99 && tm.predicted_per_token_ms < 2.01
	tm_json := tm.to_json()
	assert tm_json.contains('"prompt_n":100') && tm_json.contains('"cache_n":40') && tm_json.contains('"predicted_n":50')

	// 2. End-to-end HTTP: return_progress via JSON & X-ES-Include-Progress header + timings
	_, mut h := cov_new_handler(cov_p0_mock_infer)
	r_prog := h.handle(cov_post('/v1/chat/completions', '{"model":"qwen4-test","stream":true,"return_progress":true,"messages":[{"role":"user","content":"progress test"}]}'))
	assert r_prog.status_code == 200
	assert r_prog.body.contains('"prompt_progress":{"total":')
	assert r_prog.body.contains('"timings":{')

	mut prog_hdr := http.new_header(key: .content_type, value: 'application/json')
	prog_hdr.set_custom('X-ES-Include-Progress', 'true') or {}
	r_hdr_prog := h.handle(http.Request{
		method: .post
		url:    '/v1/chat/completions'
		header: prog_hdr
		data:   '{"model":"qwen4-test","stream":true,"messages":[{"role":"user","content":"header progress"}]}'
	})
	assert r_hdr_prog.status_code == 200
	assert r_hdr_prog.body.contains('"prompt_progress":{')

	// Non-streaming chat & completions include timings
	r_ns := h.handle(cov_post('/v1/chat/completions', '{"model":"qwen4-test","messages":[{"role":"user","content":"timings test"}]}'))
	assert r_ns.status_code == 200 && r_ns.body.contains('"timings":{"prompt_n":')

	// 3. /health capabilities array
	r_health := h.handle(cov_get('/health'))
	assert r_health.status_code == 200
	assert r_health.body.contains('"capabilities":[')
	assert r_health.body.contains('"prompt_progress"')
	assert r_health.body.contains('"prompt_logprobs"')
	assert r_health.body.contains('"ollama_discovery"')
	assert r_health.body.contains('"loopcd_override"')

	// 4. Adversarial edge cases: zero/negative durations never produce NaN/Inf
	tm_zero := build_request_timings(0, 0, -5.0, 0, 0.0, -1.0, 0.0)
	tz_json := tm_zero.to_json()
	assert !tz_json.contains('NaN') && !tz_json.contains('Inf') && !tz_json.contains('inf')

	// 5. Negative-control (sabotage) proof: return_progress=false omits prompt_progress
	r_no_prog := h.handle(cov_post('/v1/chat/completions', '{"model":"qwen4-test","stream":true,"return_progress":false,"messages":[{"role":"user","content":"no progress"}]}'))
	assert r_no_prog.status_code == 200
	assert !r_no_prog.body.contains('"prompt_progress"')
}

fn test_d1_09_responses_encrypted_reasoning_namespace_and_custom_tools() {
	// 1. Logic correctness: reasoning.encrypted_content emission + HMAC verification + input replay
	_, mut h := cov_new_handler(fn (_p []u32, _s cognition.SamplerParams, _l cognition.LoopDecision) InferenceResult {
		return InferenceResult{
			chunks:            ['<think>secret chain of thought</think>Final answer.']
			completion_tokens: 8
			finish_reason:     'stop'
		}
	})
	r1 := h.handle(cov_post('/v1/responses', '{"model":"test-model","input":"Think deeply","include":["reasoning.encrypted_content"]}'))
	assert r1.status_code == 200
	m1 := decode_json_object(r1.body) or { panic(err) }
	out1 := m1['output']!.as_array()
	mut enc_tok := ''
	for it in out1 {
		im := it.as_map()
		if (im['type'] or { json2.Any('') }).str() == 'reasoning' {
			enc_tok = (im['encrypted_content'] or { json2.Any('') }).str()
		}
	}
	assert enc_tok.starts_with('v1.'), 'expected signed v1 encrypted_content, got ${enc_tok}'
	decoded_r, verified_r := verify_compaction_summary(h.compaction_secret, enc_tok)
	assert verified_r && decoded_r == 'secret chain of thought'

	// Replay verified encrypted_content in input -> lands in assistant reasoning_content
	replay_m := decode_json_object('{"input":[{"type":"reasoning","encrypted_content":${jstr(enc_tok)}},{"role":"user","content":"next"}]}') or { panic(err) }
	replayed_msgs, _ := parse_responses_input_items_with_media(replay_m, false, h.compaction_secret, 0) or { panic(err) }
	assert replayed_msgs.len == 2
	assert replayed_msgs[0].role == 'assistant' && replayed_msgs[0].reasoning_content == 'secret chain of thought'

	// Adversarial / negative-control (sabotage) proof: tampered HMAC signature MUST NOT be replayed
	tampered := 'v1.0000000000000000000000000000000000000000000000000000000000000000.${enc_tok.all_after_last('.')}'
	tamper_m := decode_json_object('{"input":[{"type":"reasoning","encrypted_content":${jstr(tampered)}},{"role":"user","content":"next"}]}') or { panic(err) }
	tamper_msgs, _ := parse_responses_input_items_with_media(tamper_m, false, h.compaction_secret, 0) or { panic(err) }
	assert tamper_msgs.len == 1 && tamper_msgs[0].role == 'user', 'tampered encrypted_content must be rejected'

	// 2. Logic correctness: namespace tool flattening + hosted-tool filtering + custom tool synthesis
	tools_m := decode_json_object('{"tools":[{"type":"web_search"},{"type":"namespace","name":"git","description":"Git ops","tools":[{"type":"function","name":"status","parameters":{"type":"object"}}]},{"type":"custom","name":"apply_patch","description":"Apply unified diff","format":{"type":"grammar","syntax":"lark","definition":"start: /.+/"}}]}') or { panic(err) }
	parsed_tools, _, custom_map := parse_responses_tools(tools_m) or { panic(err) }
	assert parsed_tools.len == 2
	assert parsed_tools[0].function.name == 'git__status'
	assert parsed_tools[1].function.name == 'apply_patch'
	assert custom_map['apply_patch'] == true
	assert !custom_map['git__status']

	// End-to-end custom tool call emission (non-streaming and streaming)
	_, mut h_ct := cov_new_handler(fn (_p []u32, _s cognition.SamplerParams, _l cognition.LoopDecision) InferenceResult {
		return InferenceResult{
			chunks:            ['<tool_call>\n<function=apply_patch>\n<parameter=input>*** Begin Patch</parameter>\n</function>\n</tool_call>']
			completion_tokens: 10
			finish_reason:     'stop'
		}
	})
	r_ct := h_ct.handle(cov_post('/v1/responses', '{"model":"test-model","enable_thinking":false,"input":"patch it","tools":[{"type":"custom","name":"apply_patch","description":"Patch tool"}]}'))
	assert r_ct.status_code == 200
	assert r_ct.body.contains('"type":"custom_tool_call"')
	assert r_ct.body.contains('"name":"apply_patch"')
	assert r_ct.body.contains('"input":"*** Begin Patch"')

	r_ct_sse := h_ct.handle(cov_post('/v1/responses', '{"model":"test-model","enable_thinking":false,"stream":true,"input":"patch it","tools":[{"type":"custom","name":"apply_patch"}]}'))
	assert r_ct_sse.status_code == 200
	assert r_ct_sse.body.contains('event: response.custom_tool_call_input.delta')
	assert r_ct_sse.body.contains('event: response.custom_tool_call_input.done')

	// Adversarial: custom tool without name must return 400
	r_bad_ct := h_ct.handle(cov_post('/v1/responses', '{"model":"test-model","input":"x","tools":[{"type":"custom","name":""}]}'))
	assert r_bad_ct.status_code == 400
}

fn test_d1_10_anthropic_output_config_format() {
	// 1. Logic correctness: output_config.format json_schema & output_format alias
	oc_m := decode_json_object('{"output_config":{"format":{"type":"json_schema","schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}}') or { panic(err) }
	sys_inst, rf_json, gbnf_json := parse_anthropic_output_config(oc_m) or { panic(err) }
	assert sys_inst.contains('Respond with valid JSON conforming to this schema:')
	assert rf_json.contains('"type":"json_schema"') && rf_json.contains('"anthropic_output"')
	assert gbnf_json.contains('root ::=') && gbnf_json.contains('city')

	of_m := decode_json_object('{"output_format":{"type":"json_object"}}') or { panic(err) }
	sys_obj, rf_obj, gbnf_obj := parse_anthropic_output_config(of_m) or { panic(err) }
	assert sys_obj.contains('valid JSON object') && rf_obj == '{"type":"json_object"}'
	assert gbnf_obj.contains('root ::=')

	// End-to-end /v1/messages verifies prompt carries schema instruction
	mut saw_schema_prompt := false
	mut saw_ptr := &saw_schema_prompt
	_, mut h := cov_new_handler(fn [mut saw_ptr] (prompt_ids []u32, _s cognition.SamplerParams, _l cognition.LoopDecision) InferenceResult {
		// Decode fallback bytes (tok_id - 1) to inspect rendered prompt
		mut bs := []u8{cap: prompt_ids.len}
		for tid in prompt_ids {
			if tid > 0 && tid <= 256 {
				bs << u8(tid - 1)
			}
		}
		if bs.bytestr().contains('"city"') {
			unsafe {
				*saw_ptr = true
			}
		}
		return InferenceResult{
			chunks:            ['{"city":"Helsinki"}']
			completion_tokens: 5
			finish_reason:     'stop'
		}
	})
	r_ok := h.handle(cov_post('/v1/messages', '{"model":"qwen4-test","max_tokens":64,"messages":[{"role":"user","content":"Give city"}],"output_config":{"format":{"type":"json_schema","schema":{"type":"object","properties":{"city":{"type":"string"}}}}}}'))
	assert r_ok.status_code == 200
	assert saw_schema_prompt, 'output_config.format schema must be wired into rendered prompt'
	assert r_ok.body.contains('Helsinki')

	// 2. Adversarial & negative-control (sabotage) proofs:
	//    missing schema, non-object schema, unsupported type must all fail with 400
	r_missing_schema := h.handle(cov_post('/v1/messages', '{"model":"qwen4-test","max_tokens":32,"messages":[{"role":"user","content":"hi"}],"output_config":{"format":{"type":"json_schema"}}}'))
	assert r_missing_schema.status_code == 400
	r_bad_schema := h.handle(cov_post('/v1/messages', '{"model":"qwen4-test","max_tokens":32,"messages":[{"role":"user","content":"hi"}],"output_config":{"format":{"type":"json_schema","schema":"not-an-object"}}}'))
	assert r_bad_schema.status_code == 400
	r_bad_type := h.handle(cov_post('/v1/messages', '{"model":"qwen4-test","max_tokens":32,"messages":[{"role":"user","content":"hi"}],"output_config":{"format":{"type":"xml_bogus"}}}'))
	assert r_bad_type.status_code == 400
}

fn test_d1_14_early_sse_keepalive_and_drain_before_close() {
	// 1. Keepalive interval invariant: default 15s, configurable via ESV_SSE_KEEPALIVE_SEC, clamped
	os.unsetenv('ESV_SSE_KEEPALIVE_SEC')
	assert sse_keepalive_interval_ns() == u64(15_000_000_000)
	os.setenv('ESV_SSE_KEEPALIVE_SEC', '2', true)
	assert sse_keepalive_interval_ns() == u64(2_000_000_000)
	os.setenv('ESV_SSE_KEEPALIVE_SEC', '9999', true)
	assert sse_keepalive_interval_ns() == u64(15_000_000_000)
	os.unsetenv('ESV_SSE_KEEPALIVE_SEC')

	// 2. drain_before_close_fd logic + adversarial invalid fd proof
	assert drain_before_close_fd(-1, 1024) == 0
	// Real loopback socket pair: peer writes unread body, server drains up to max_bytes cleanly
	mut ln := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	defer {
		ln.close() or {}
	}
	port := ln.addr() or { panic(err) }.port() or { panic(err) }
	mut cli := net.dial_tcp('127.0.0.1:${port}') or { panic(err) }
	defer {
		cli.close() or {}
	}
	mut srv := ln.accept() or { panic(err) }
	defer {
		srv.close() or {}
	}
	payload := 'A'.repeat(2048)
	cli.write_string(payload) or { panic(err) }
	drained := drain_before_close(mut srv, 1024)
	assert drained > 0 && drained <= 1024

	// 3. Queued early SSE headers: on_keepalive BEFORE on_start emits HTTP 200 SSE headers + keepalive chunk
	mut ln2 := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	defer {
		ln2.close() or {}
	}
	port2 := ln2.addr() or { panic(err) }.port() or { panic(err) }
	mut cli2 := net.dial_tcp('127.0.0.1:${port2}') or { panic(err) }
	defer {
		cli2.close() or {}
	}
	mut srv2 := ln2.accept() or { panic(err) }
	defer {
		srv2.close() or {}
	}
	mut emit := &SseEmitState{}
	early_ka := fn [mut emit, mut srv2] () bool {
		if !emit.headers_sent {
			write_sse_headers(mut srv2) or { return false }
			emit.headers_sent = true
		}
		write_sse_chunk(mut srv2, ': keep-alive\n\n') or { return false }
		return true
	}
	assert !emit.headers_sent
	assert early_ka() == true
	assert emit.headers_sent == true
	cli2.set_read_timeout(2 * time.second)
	mut rbuf := []u8{len: 512}
	nread := cli2.read(mut rbuf) or { 0 }
	wire := rbuf[..nread].bytestr()
	assert wire.starts_with('HTTP/1.1 200 OK') && wire.contains('text/event-stream') && wire.contains(': keep-alive')
}

fn test_d1_15_cancel_pipe_and_aba_safe_cancel_epoch() {
	// 1. Logic correctness: non-blocking pipe creation, monotonic cancel_epoch, instant signal & drain
	mut cp := new_cancel_pipe()
	defer {
		cp.close()
	}
	assert cp.read_fd >= 0 && cp.write_fd >= 0
	ep1 := cp.register_job(42)
	assert ep1 > 1
	assert !cp.is_cancelled(42, ep1)
	assert cp.signal_cancel(42, ep1) == true
	assert cp.is_cancelled(42, ep1) == true
	drained := cp.drain_pipe()
	assert drained >= 1

	// 2. Adversarial / ABA-safety invariant proof:
	//    Job ID 42 is recycled with a NEW epoch ep2; a stale cancel with old ep1 MUST NOT cancel ep2!
	ep2 := cp.register_job(42)
	assert ep2 > ep1
	assert !cp.is_cancelled(42, ep2)
	// Sabotage: attempt stale cancel using ep1
	assert cp.signal_cancel(42, ep1) == false, 'ABA violation: stale epoch cancelled recycled job'
	assert !cp.is_cancelled(42, ep2), 'recycled job must remain active after stale cancel'
	// Valid cancel with ep2 succeeds
	assert cp.signal_cancel(42, ep2) == true
	assert cp.is_cancelled(42, ep2) == true
	assert cp.drain_pipe() >= 1

	// 3. Adversarial: zero/negative epoch is never cancelled and cannot signal
	assert !cp.is_cancelled(42, 0)
	assert !cp.signal_cancel(42, 0)
	assert !cp.signal_cancel(999, 12345)

	// 4. End-to-end wiring: Handler initializes live cancel_pipe and unregisters cleanly after request
	_, mut h := cov_new_handler(cov_p0_mock_infer)
	assert h.cancel_pipe != unsafe { nil } && h.cancel_pipe.read_fd >= 0
	r := h.handle(cov_post('/v1/chat/completions', '{"model":"qwen4-test","messages":[{"role":"user","content":"cancel pipe check"}]}'))
	assert r.status_code == 200
}

fn test_d1_16_unified_api_error_retry_after_and_buffer_pool() {
	// 1. Logic correctness: ApiError classifies status codes and emits Retry-After on 503 & 429
	e503 := api_error_classify(.service_unavailable, 'Queue full', 'overloaded')
	assert e503.err_type == 'overloaded_error' && e503.retry_after_s == 1
	r503 := e503.to_http_response()
	assert r503.status_code == 503
	assert (r503.header.get(.retry_after) or { '' }) == '1'
	assert r503.body.contains('"type":"overloaded_error"') && r503.body.contains('"code":"overloaded"')

	e429 := api_error_classify(.too_many_requests, 'Slow down', 'rate_limit_exceeded')
	assert e429.err_type == 'rate_limit_error' && e429.retry_after_s == 2
	r429 := e429.to_http_response()
	assert r429.status_code == 429 && (r429.header.get(.retry_after) or { '' }) == '2'

	r_anth := anthropic_err_resp(.service_unavailable, 'overloaded_error', 'Busy')
	assert r_anth.status_code == 503 && (r_anth.header.get(.retry_after) or { '' }) == '1'
	assert r_anth.body.contains('"type":"overloaded_error"')

	// Negative-control proof: 400 Bad Request MUST NOT include Retry-After
	r400 := err_resp(.bad_request, 'Bad input', 'invalid_json')
	assert r400.status_code == 400
	assert !r400.header.contains(.retry_after)

	// 2. Pooled response buffers (ServerBufferPool): acquire -> release -> reuse hit, oversized dropped
	mut pool := new_server_buffer_pool()
	mut b1 := pool.acquire(512)
	b1 << 'hello'.bytes()
	pool.release(mut b1)
	mut b2 := pool.acquire(512)
	assert b2.len == 0, 'reacquired buffer must be cleared'
	pool.release(mut b2)
	acq, hits, rel, cur := pool.stats()
	assert acq == 2 && hits == 1 && rel == 2 && cur == 1

	// Adversarial: oversized buffer (> max_buf_cap) is dropped instead of retained
	mut huge := []u8{cap: 512 * 1024}
	pool.release(mut huge)
	_, _, _, cur_after := pool.stats()
	assert cur_after == 1 && pool.drops == 1
}

fn test_d1_19_ollama_discovery_routes() {
	_, mut h := cov_new_handler(cov_p0_mock_infer)

	// 1. GET / and HEAD /
	r_root := h.handle(cov_get('/'))
	assert r_root.status_code == 200 && r_root.body == 'Ollama is running'
	r_head := h.handle(http.Request{ method: .head, url: '/' })
	assert r_head.status_code == 200 && r_head.body.len == 0

	// 2. GET /api/version
	r_ver := h.handle(cov_get('/api/version'))
	assert r_ver.status_code == 200 && r_ver.body.contains('"version":"0.6.8"')
	assert h.handle_ollama_version(cov_get('/api/version')).body == r_ver.body

	// 3. GET /api/tags
	r_tags := h.handle(cov_get('/api/tags'))
	assert r_tags.status_code == 200
	tm := decode_json_object(r_tags.body) or { panic(err) }
	models := tm['models']!.as_array()
	assert models.len == 1
	m0 := models[0].as_map()
	assert m0['name']!.str() == 'test-model'
	assert m0['digest']!.str().len == 64

	// 4. GET /api/ps
	r_ps := h.handle(cov_get('/api/ps'))
	assert r_ps.status_code == 200 && r_ps.body.contains('"size_vram":') && r_ps.body.contains('"context_length":')

	// 5. POST /api/show (exact name and :latest tag)
	r_show := h.handle(cov_post('/api/show', '{"name":"test-model:latest"}'))
	assert r_show.status_code == 200
	assert r_show.body.contains('"modelfile":') && r_show.body.contains('"capabilities":[')
	assert r_show.body.contains('"general.context_length":')

	// 6. Adversarial & negative-control proofs:
	//    unknown model -> 404, wrong HTTP verb -> 405, invalid JSON -> 400
	r_404 := h.handle(cov_post('/api/show', '{"name":"nonexistent-model"}'))
	assert r_404.status_code == 404 && r_404.body.contains('model_not_found')
	r_405 := h.handle(cov_post('/api/tags', '{}'))
	assert r_405.status_code == 405
	r_400 := h.handle(cov_post('/api/show', '{invalid-json'))
	assert r_400.status_code == 400
}

fn test_d1_20_per_request_loopcd_overrides() {
	// 1. Logic correctness: valid loopcd_omega & loopcd_ref parsed into RequestForwardExtras
	ok_m := decode_json_object('{"loopcd_omega":0.45,"loopcd_ref":2}') or { panic(err) }
	has_w, w, has_r, r := parse_loopcd_overrides(ok_m) or { panic(err) }
	assert has_w && w > f32(0.44) && w < f32(0.46)
	assert has_r && r == 2

	extras := parse_request_budget_extras(ok_m, map[int]f32{}, false, 0)
	assert extras.has_loopcd_omega && extras.loopcd_omega == w
	assert extras.has_loopcd_ref && extras.loopcd_ref == 2

	// 2. End-to-end HTTP acceptance across OpenAI Chat, Completions, Responses, and Anthropic
	_, mut h := cov_new_handler(cov_p0_mock_infer)
	assert h.handle(cov_post('/v1/chat/completions', '{"model":"qwen4-test","messages":[{"role":"user","content":"hi"}],"loopcd_omega":0.35,"loopcd_ref":1}')).status_code == 200
	assert h.handle(cov_post('/v1/completions', '{"model":"qwen4-test","prompt":"hi","loopcd_omega":0.5,"loopcd_ref":0}')).status_code == 200
	assert h.handle(cov_post('/v1/responses', '{"model":"test-model","input":"hi","loopcd_omega":0.25,"loopcd_ref":1}')).status_code == 200
	assert h.handle(cov_post('/v1/messages', '{"model":"test-model","max_tokens":16,"messages":[{"role":"user","content":"hi"}],"loopcd_omega":0.4,"loopcd_ref":2}')).status_code == 200

	// 3. Adversarial & negative-control (sabotage) proofs:
	//    out-of-range omega (<0 or >2.0), out-of-range ref (<0 or >4), fractional ref, wrong type -> HTTP 400
	for bad_payload in [
		'{"model":"qwen4-test","messages":[{"role":"user","content":"hi"}],"loopcd_omega":-0.1}',
		'{"model":"qwen4-test","messages":[{"role":"user","content":"hi"}],"loopcd_omega":2.5}',
		'{"model":"qwen4-test","messages":[{"role":"user","content":"hi"}],"loopcd_ref":-1}',
		'{"model":"qwen4-test","messages":[{"role":"user","content":"hi"}],"loopcd_ref":5}',
		'{"model":"qwen4-test","messages":[{"role":"user","content":"hi"}],"loopcd_ref":1.5}',
		'{"model":"qwen4-test","messages":[{"role":"user","content":"hi"}],"loopcd_omega":"high"}',
	] {
		rb := h.handle(cov_post('/v1/chat/completions', bad_payload))
		assert rb.status_code == 400, 'expected 400 for ${bad_payload}, got ${rb.status_code}'
		assert rb.body.contains('invalid_loopcd')
	}
	// Responses and Anthropic also reject invalid loopcd_omega with 400
	assert h.handle(cov_post('/v1/responses', '{"model":"test-model","input":"hi","loopcd_omega":3.0}')).status_code == 400
	assert h.handle(cov_post('/v1/messages', '{"model":"test-model","max_tokens":16,"messages":[{"role":"user","content":"hi"}],"loopcd_ref":9}')).status_code == 400
}

fn test_admin_hosts_runtime_config_and_public_repo_privacy_guard() {
	_, mut h := cov_new_handler(cov_p0_mock_infer)
	// 1. Default unconfigured state returns empty hosts list
	r_empty := h.handle(cov_get('/admin/hosts'))
	assert r_empty.status_code == 200
	assert r_empty.body == '{"hosts":[]}'

	// 2. Method guard
	assert h.handle(cov_post('/admin/hosts', '{}')).status_code == 405

	// 3. Valid runtime cluster_hosts parsing (RFC 2606 example domains) + adversarial scheme/CRLF rejection
	_ = h.cfg_store.set_knob('cluster_hosts', 'NodeA=https://node-a.example.com/admin,NodeB=http://node-b.example.org:8888/admin,Evil=javascript:alert(1),File=file:///etc/passwd,Inject=http://good.example.net/\r\nX: 1') or {
		panic('set_knob cluster_hosts failed: ${err}')
	}
	r_cfg := h.handle(cov_get('/admin/hosts'))
	assert r_cfg.status_code == 200
	assert r_cfg.body.contains('"label":"NodeA","url":"https://node-a.example.com/admin"')
	assert r_cfg.body.contains('"label":"NodeB","url":"http://node-b.example.org:8888/admin"')
	assert !r_cfg.body.contains('javascript:')
	assert !r_cfg.body.contains('file:///')
	assert !r_cfg.body.contains('Inject')

	// 4. Structural privacy guard on served /admin/app.js:
	//    DEFAULT_HOSTS must contain ONLY ['this engine', ''] and ZERO hardcoded http(s):// peer URLs.
	r_js := h.handle(cov_get('/admin/app.js'))
	assert r_js.status_code == 200
	assert r_js.body.contains('const DEFAULT_HOSTS = [')
	hosts_slice := r_js.body.all_after('const DEFAULT_HOSTS = [').all_before('];')
	assert hosts_slice.contains("'this engine'")
	assert !hosts_slice.contains('http://'), 'DEFAULT_HOSTS must not hardcode http:// peer URLs'
	assert !hosts_slice.contains('https://'), 'DEFAULT_HOSTS must not hardcode https:// peer URLs'
	assert r_js.body.contains('/admin/hosts')
}

fn cov_delete(path string) http.Request {
	mut r := http.Request{
		method: .delete
		url:    path
	}
	return r
}

fn test_d1_21_lifecycle_deep_sleep_vram_instances_hf() {
	p3_compat_state().reset_for_test()
	_, mut h := cov_new_handler(cov_p0_mock_infer)

	// 1. Unload -> Load -> Deep Sleep Checkpoint -> Wake Checkpoint VRAM conservation proof
	r_un := h.handle(cov_post('/unload', '{}'))
	assert r_un.status_code == 200 && r_un.body.contains('"state":"unloaded"')
	r_ld := h.handle(cov_post('/load', '{"model":"test-model"}'))
	assert r_ld.status_code == 200 && r_ld.body.contains('"state":"loaded"')

	r_sl := h.handle(cov_post('/sleep/checkpoint', '{}'))
	assert r_sl.status_code == 200 && r_sl.body.contains('"state":"deep_sleep_ckpt"') && r_sl.body.contains('cu_ckpt_')
	r_v1 := h.handle(cov_get('/v1/vram'))
	assert r_v1.status_code == 200 && r_v1.body.contains('"vram_used_mb":256')
	r_wk := h.handle(cov_post('/wake/checkpoint', '{}'))
	assert r_wk.status_code == 200 && r_wk.body.contains('"vram_used_mb":18432')

	// Non-draining VRAM adjustment
	r_vp := h.handle(cov_post('/v1/vram', '{"expert_cache_mb":2048}'))
	assert r_vp.status_code == 200 && r_vp.body.contains('"non_draining":true') && r_vp.body.contains('"expert_cache_mb":2048')

	// 2. Instances CRUD
	assert h.handle(cov_post('/api/v1/instances', '{"id":"inst-a","model":"test-model","vram_mb":4096}')).status_code == 200
	r_il := h.handle(cov_get('/api/v1/instances'))
	assert r_il.status_code == 200 && r_il.body.contains('"id":"inst-a"')
	assert h.handle(cov_delete('/api/v1/instances/inst-a')).status_code == 200
	assert h.handle(cov_delete('/api/v1/instances/inst-a')).status_code == 404

	// 3. HF models + Download job CRUD + sabotage path-traversal rejection
	assert h.handle(cov_get('/api/hf/models')).status_code == 200
	r_dl := h.handle(cov_post('/api/download', '{"repo_id":"example-org/qwen-model","revision":"main"}'))
	assert r_dl.status_code == 200 && r_dl.body.contains('"status":"queued"')
	assert h.handle(cov_get('/api/download')).body.contains('example-org/qwen-model')
	assert h.handle(cov_post('/api/download', '{"repo_id":"../../etc/passwd"}')).status_code == 400
}

fn test_d1_22_audio_asr_tts_diffusion_images_and_doc_extract() {
	p3_compat_state().reset_for_test()
	_, mut h := cov_new_handler(cov_p0_mock_infer)

	// 1. TTS (/v1/audio/speech) -> ASR (/v1/audio/transcriptions) full HTTP round-trip
	r_tts := h.handle(cov_post('/v1/audio/speech', '{"input":"hello world","voice":"lfm3","speed":1.0}'))
	assert r_tts.status_code == 200 && r_tts.body.len > 44 && r_tts.body[0..4] == 'RIFF'
	b64_wav := base64.encode(r_tts.body.bytes())
	r_asr := h.handle(cov_post('/v1/audio/transcriptions', '{"audio_base64":"${b64_wav}","language":"en"}'))
	assert r_asr.status_code == 200 && r_asr.body.contains('"dmel_bands":80') && r_asr.body.contains('dmel80')

	// 2. Diffusion generation -> image file serving -> edit mode
	r_gen := h.handle(cov_post('/v1/images/generations', '{"prompt":"blue ocean wave","width":32,"height":32,"steps":4,"seed":99}'))
	assert r_gen.status_code == 200 && r_gen.body.contains('"steps_completed":4')
	img_id := r_gen.body.all_after('"image_id":"').all_before('"')
	assert img_id.starts_with('img_')
	r_file := h.handle(cov_get('/v1/images/files/${img_id}'))
	assert r_file.status_code == 200 && r_file.body.len > 54 && r_file.body[0..2] == 'BM'
	r_edit := h.handle(cov_post('/v1/images/edits', '{"prompt":"sunset tint","width":32,"height":32,"steps":4,"seed":99}'))
	assert r_edit.status_code == 200 && r_edit.body.contains('"steps_completed":4')

	// 3. /doc/extract + XXE sabotage rejection
	r_doc := h.handle(cov_post('/doc/extract', '{"filename":"notes.html","content":"<html><body><script>x</script><p>Safe Text</p></body></html>"}'))
	assert r_doc.status_code == 200 && r_doc.body.contains('"text":"Safe Text"')
	r_xxe := h.handle(cov_post('/doc/extract', '{"filename":"bad.xml","content":"<!DOCTYPE a [<!ENTITY x SYSTEM \\"file:///etc/passwd\\">]><a/>"}'))
	assert r_xxe.status_code == 400 && r_xxe.body.contains('doc_extract_rejected')
}

fn test_d1_23_outbound_mcp_hub_and_tool_media() {
	p3_compat_state().reset_for_test()
	_, mut h := cov_new_handler(cov_p0_mock_infer)

	// 1. Register stdio + streamable_http MCP servers
	r1 := h.handle(cov_post('/v1/mcp/hub/servers', '{"name":"fs-tools","transport":"stdio","endpoint":"mcp-fs","max_restarts":2}'))
	assert r1.status_code == 200 && r1.body.contains('"healthy":true')
	r2 := h.handle(cov_post('/v1/mcp/hub/servers', '{"name":"web-tools","transport":"streamable_http","endpoint":"https://mcp.example.com/sse"}'))
	assert r2.status_code == 200
	assert h.handle(cov_get('/v1/mcp/hub/servers')).body.contains('"count":2')

	// 2. Bounded auto-restart + circuit breaker sabotage proof
	assert h.handle(cov_post('/v1/mcp/hub/restart', '{"name":"fs-tools"}')).status_code == 200
	assert h.handle(cov_post('/v1/mcp/hub/restart', '{"name":"fs-tools"}')).status_code == 200
	r_open := h.handle(cov_post('/v1/mcp/hub/restart', '{"name":"fs-tools"}'))
	assert r_open.status_code == 503 && r_open.body.contains('mcp_circuit_open')

	// 3. /tool-media/* blob store + invalid transport sabotage proof
	assert h.handle(cov_post('/tool-media/chart_01.bin', 'BINARY_MEDIA_BLOB')).status_code == 200
	r_m := h.handle(cov_get('/tool-media/chart_01.bin'))
	assert r_m.status_code == 200 && r_m.body == 'BINARY_MEDIA_BLOB'
	assert h.handle(cov_post('/v1/mcp/hub/servers', '{"name":"bad","transport":"ftp","endpoint":"x"}')).status_code == 400
}

fn test_d1_24_extensions_harness_proxy_and_400_enum_learning() {
	p3_compat_state().reset_for_test()
	_, mut h := cov_new_handler(fn (_p []u32, _s cognition.SamplerParams, _l cognition.LoopDecision) InferenceResult {
		return InferenceResult{
			chunks:            ['<｜DSML｜function_calls><｜DSML｜invoke name="get_weather"><｜DSML｜parameter name="city">Berlin</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>']
			completion_tokens: 8
			finish_reason:     'stop'
		}
	})

	// 1. engine-ext-v1 SP1..SP4 registration + sabotage invalid SP9
	assert h.handle(cov_post('/v1/extensions', '{"id":"ext-audit","api_version":"engine-ext-v1","service_points":["SP1","SP3"]}')).status_code == 200
	assert h.handle(cov_get('/v1/extensions')).body.contains('"id":"ext-audit"')
	assert h.handle(cov_post('/v1/extensions', '{"id":"ext-bad","api_version":"engine-ext-v1","service_points":["SP9"]}')).status_code == 400

	// 2. Harness routing proxies (Claude Code / Codex / Hermes) + mode aliases + failover
	r_cc := h.handle(cov_post('/v1/proxy/route', '{"model":"qwen4-consensus","harness":"claude-code","local_healthy":true}'))
	assert r_cc.status_code == 200 && r_cc.body.contains('"mode":"consensus"') && r_cc.body.contains('"quorum_required":true') && r_cc.body.contains('"target_backend":"local"')
	r_fo := h.handle(cov_post('/v1/proxy/route', '{"model":"qwen4-auto","harness":"codex","local_healthy":false}'))
	assert r_fo.status_code == 200 && r_fo.body.contains('"target_backend":"cloud_failover"') && r_fo.body.contains('"retry_hollow":true')

	// 3. 400-enum auto-learning
	r_lr := h.handle(cov_post('/v1/proxy/learn-400', '{"param":"reasoning_effort","error_body":"Invalid reasoning_effort: must be one of: low, medium, high."}'))
	assert r_lr.status_code == 200 && r_lr.body.contains('"low"') && r_lr.body.contains('"high"')

	// 4. Live /v1/chat/completions wiring for D3-15 (DSML auto-translation) + D3-16 (-consensus Quorum-2 + audit header)
	r_chat := h.handle(cov_post('/v1/chat/completions', '{"model":"test-model-consensus","enable_thinking":false,"messages":[{"role":"user","content":"weather"}]}'))
	assert r_chat.status_code == 200
	assert r_chat.body.contains('"get_weather"') && r_chat.body.contains('Berlin')
	assert (r_chat.header.get_custom('X-ESV-Quorum-Reached') or { '' }) == 'true'
	assert (r_chat.header.get_custom('X-ESV-Audit-Passed') or { '' }) == 'true'
}

fn test_d1_25_observability_requests_settings_debug_openapi_vllm_histograms() {
	p3_compat_state().reset_for_test()
	_, mut h := cov_new_handler(cov_p0_mock_infer)

	// 1. Settings persistence
	assert h.handle(cov_post('/settings', '{"theme":"dark","default_temp":"0.6"}')).status_code == 200
	r_set := h.handle(cov_get('/config'))
	assert r_set.status_code == 200 && r_set.body.contains('"theme":"dark"')

	// 2. Debug routes + OpenAPI + Laya/Narrator/Shadow controls
	assert h.handle(cov_get('/debug/profile?counters=1')).body.contains('"counters"')
	assert h.handle(cov_get('/debug/ecu')).status_code == 200
	r_rst := h.handle(cov_post('/debug/kernel-coverage/reset', '{}'))
	assert r_rst.status_code == 200 && r_rst.body.contains('"reset_count":1')
	assert h.handle(cov_get('/openapi.json')).body.contains('"openapi":"3.1.0"')
	assert h.handle(cov_post('/v1/laya/control', '{"enabled":true,"profile":"turbo"}')).body.contains('"profile":"turbo"')
	assert h.handle(cov_post('/v1/narrator/control', '{"enabled":true,"voice":"nova"}')).body.contains('"voice":"nova"')
	assert h.handle(cov_post('/v1/shadow/control', '{"enabled":true,"sample_pct":12.5}')).body.contains('"sample_pct":12.50')

	// 3. Live request history & recent traces reflect real requests
	assert h.handle(cov_get('/api/requests')).body.contains('/openapi.json')
	assert h.handle(cov_get('/debug/traces/recent')).body.contains('/v1/shadow/control')

	// 4. vLLM Prometheus histogram monotonicity proof on /metrics
	mut st := p3_compat_state()
	st.observe_vllm_latency(0.03, 0.008)
	st.observe_vllm_latency(0.20, 0.040)
	r_met := h.handle(cov_get('/metrics'))
	assert r_met.status_code == 200
	assert r_met.body.contains('vllm:time_to_first_token_seconds_bucket{le="0.050"} 1')
	assert r_met.body.contains('vllm:time_to_first_token_seconds_bucket{le="0.250"} 2')
	assert r_met.body.contains('vllm:time_to_first_token_seconds_count 2')
	assert r_met.body.contains('vllm:time_per_output_token_seconds_count 2')
}

fn test_d1_26_supervisor_watchdog_pause_resume_503_restarting() {
	p3_compat_state().reset_for_test()
	_, mut h := cov_new_handler(cov_p0_mock_infer)

	// 1. Trigger keep_engine restart -> inference routes return 503 restarting + Retry-After
	r_rs := h.handle(cov_post('/v1/supervisor/restart', '{}'))
	assert r_rs.status_code == 200 && r_rs.body.contains('"restarting":true')

	r_503 := h.handle(cov_post('/v1/chat/completions', '{"model":"test-model","messages":[{"role":"user","content":"hi"}]}'))
	assert r_503.status_code == 503 && r_503.body.contains('restarting')
	assert (r_503.header.get(.retry_after) or { '' }) == '5'

	// Control routes stay reachable while restarting!
	assert h.handle(cov_get('/health')).status_code == 200
	assert h.handle(cov_get('/v1/supervisor/status')).body.contains('"restarting":true')

	// 2. Resume -> inference routes immediately recover to 200 OK
	assert h.handle(cov_post('/v1/supervisor/resume', '{}')).status_code == 200
	r_ok := h.handle(cov_post('/v1/chat/completions', '{"model":"test-model","messages":[{"role":"user","content":"hi"}]}'))
	assert r_ok.status_code == 200

	// 3. Explicit scheduler pause also shields inference with 503 scheduler_paused
	assert h.handle(cov_post('/v1/supervisor/pause', '{"reason":"vram_rebalance"}')).status_code == 200
	r_p := h.handle(cov_post('/v1/messages', '{"model":"test-model","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}'))
	assert r_p.status_code == 503 && r_p.body.contains('scheduler_paused')
	assert h.handle(cov_post('/v1/supervisor/resume', '{}')).status_code == 200
}

fn test_w5_01_w5_02_adaptive_think_kv_preservation_and_rejected_defaults() {
	// 1. Live /v1/chat/completions with reasoning_effort="auto" on clean 'stop'
	_, mut h_clean := cov_new_handler(fn (_p []u32, _s cognition.SamplerParams, _l cognition.LoopDecision) InferenceResult {
		return InferenceResult{
			chunks:            ['<think>step 1</think>final answer']
			completion_tokens: 12
			finish_reason:     'stop'
		}
	})
	r_auto := h_clean.handle(cov_post('/v1/chat/completions', '{"model":"test-model","reasoning_effort":"auto","max_tokens":4096,"messages":[{"role":"user","content":"solve"}]}'))
	assert r_auto.status_code == 200
	assert (r_auto.header.get_custom('X-ESV-Adaptive-Think') or { '' }) == 'true'
	assert (r_auto.header.get_custom('X-ESV-KV-Prefix-Preserved') or { '' }) == 'true'

	// Streaming path also attaches adaptive-think & KV prefix preservation headers
	r_auto_s := h_clean.handle(cov_post('/v1/chat/completions', '{"model":"test-model","reasoning_effort":"auto","stream":true,"max_tokens":4096,"messages":[{"role":"user","content":"solve"}]}'))
	assert r_auto_s.status_code == 200
	assert (r_auto_s.header.get_custom('X-ESV-Adaptive-Think') or { '' }) == 'true'
	assert (r_auto_s.header.get_custom('X-ESV-KV-Prefix-Preserved') or { '' }) == 'true'

	// 2. Sabotage proof: finish_reason == 'length' blocks post-decode KV prefix overwrite
	_, mut h_len := cov_new_handler(fn (_p []u32, _s cognition.SamplerParams, _l cognition.LoopDecision) InferenceResult {
		return InferenceResult{
			chunks:            ['truncated output']
			completion_tokens: 64
			finish_reason:     'length'
		}
	})
	r_len := h_len.handle(cov_post('/v1/chat/completions', '{"model":"test-model","reasoning_effort":"auto","max_tokens":64,"messages":[{"role":"user","content":"long"}]}'))
	assert r_len.status_code == 200
	assert (r_len.header.get_custom('X-ESV-KV-Prefix-Preserved') or { '' }) == 'false'

	// 3. Sabotage proof on JobForwardState: forced intervention sets first_forced_at >= 0,
	//    preserves the EARLIEST forced index, and blocks post-decode KV snapshot even on 'stop'.
	mut cap := &JobCapture{}
	mut st := JobForwardState{
		has_think_ctrl: true
		think_ctrl:     cognition.new_thinking_budget_controller(0, 'auto', f32(-1.0), true)
		capture:        cap
	}
	assert st.first_forced_at == -1 && st.keep_decoded_kv
	assert should_keep_decoded_stream(st.first_forced_at, 'stop')

	record_forced_intervention(mut st, 17)
	record_forced_intervention(mut st, 99) // second intervention must NOT overwrite first_forced_at
	assert st.first_forced_at == 17
	assert !st.keep_decoded_kv
	assert !finalize_decoded_stream_kv_policy(mut st, 'stop')
	assert cap.first_forced_at == 17 && !cap.kv_prefix_preserved

	// 4. Bounded-vocab compute_live_signal_from_step + in_cand guard sabotage proof
	// Valid candidate: next_tok=10 in [10, 20] with logits [2.0, 2.0] -> NLL = ln(2) ≈ 0.6931, conf = 0.5
	conf_ok, has_c_ok, nll_ok, nll_v_ok := compute_live_signal_from_step(u32(10), [u32(10), 20],
		[f32(2.0), 2.0], f32(0.0), false)
	assert has_c_ok && nll_v_ok
	assert math.abs(f64(nll_ok) - math.log(2.0)) < 1e-4
	assert math.abs(f64(conf_ok) - 0.5) < 1e-4

	// Sabotage: next_tok=99 NOT in candidate shortlist -> in_cand=false -> (0, false, 0, false)
	conf_ooc, has_c_ooc, nll_ooc, nll_v_ooc := compute_live_signal_from_step(u32(99), [u32(10), 20],
		[f32(2.0), 2.0], f32(-5.0), true)
	assert !has_c_ooc && !nll_v_ooc && conf_ooc == f32(0.0) && nll_ooc == f32(0.0)

	// 5. Rejected-optimization defaults stay OFF in server RuntimeConfig
	def_rc := config.RuntimeConfig{}
	assert def_rc.answer_temp == f32(-1.0)
	assert cognition.verify_rejected_optimizations_off(def_rc.answer_temp, os.getenv('DRAFT_CONFIDENCE'))
}

fn test_all_subsystem_wiring_alarms_and_healthy_green() {
	// Healthy DFlash2 + DiskTier + vLLM histograms + 0 faults => 0 alarms
	mut ok_cfg := config.RuntimeConfig{
		draft_mode:       'dflash'
		dflash_model_dir: '/models/dflash2'
		draft_tokens:     8
		disk_cache_mb:    8192
	}
	healthy := evaluate_wiring_alarms_from_input(WiringAlarmInput{
		cfg:                  ok_cfg
		has_model:            true
		dflash_ready:         true
		dflash_block_size:    8
		dflash_drafts:        32
		dflash_ctx_appends:   128
		has_disk:             true
		requests_total:       10
		decode_tokens_total:  200
		active_jobs:          1
		faulted_jobs_total:   0
		draft_proposed_total: 100
		draft_accepted_total: 65
		vllm_ttft_count:      10
		eager_fallback:       false
	})
	assert healthy.len == 0, 'expected 0 alarms on healthy state, got ${healthy}'

	// Broken state: every subsystem alarm must fire!
	bad_cfg := config.RuntimeConfig{
		draft_mode:       'dflash'
		dflash_model_dir: '/models/dflash2'
		draft_tokens:     3
		disk_cache_mb:    8192
	}
	bad_a := evaluate_wiring_alarms_from_input(WiringAlarmInput{
		cfg:                  bad_cfg
		has_model:            true
		dflash_ready:         true
		dflash_block_size:    8
		dflash_drafts:        20
		dflash_ctx_appends:   0
		has_disk:             false
		requests_total:       10
		decode_tokens_total:  200
		active_jobs:          1
		faulted_jobs_total:   2
		draft_proposed_total: 23
		draft_accepted_total: 0
		vllm_ttft_count:      0
		eager_fallback:       true
	})
	mut codes := map[string]bool{}
	for a in bad_a {
		codes[a.code] = true
	}
	assert codes['dflash_zero_context_kv']
	assert codes['dflash_zero_acceptance']
	assert codes['dflash_truncated_width']
	assert codes['disk_tier_configured_not_mounted']
	assert codes['vllm_histograms_inert']
	assert codes['eager_fallback_stuck']
	assert codes['faulted_jobs_nonzero']

	// DFlash configured but not loaded + spec dead under load
	not_loaded := evaluate_wiring_alarms_from_input(WiringAlarmInput{
		cfg:                 ok_cfg
		has_model:           true
		dflash_ready:        false
		has_disk:            true
		requests_total:      1
		decode_tokens_total: 128
		active_jobs:         1
		vllm_ttft_count:     1
	})
	mut nl_codes := map[string]bool{}
	for a in not_loaded {
		nl_codes[a.code] = true
	}
	assert nl_codes['dflash_configured_not_loaded']
	assert nl_codes['spec_dead_under_load']
}

fn test_responses_streaming_incremental_tool_call_deltas_and_schema_coercion() {
	_, mut h := cov_new_handler(fn (_p []u32, _s cognition.SamplerParams, _l cognition.LoopDecision) InferenceResult {
		return InferenceResult{
			chunks:            [
				'<tool_call><function=write_file>',
				'<parameter=path>src/demo.v</parameter>',
				'<parameter=content>fn main() {\n    println("hello world from streaming tool call")\n    println("second line of streamed payload")\n}</parameter>',
				'<parameter=overwrite>true</parameter>',
				'</function></tool_call>',
			]
			completion_tokens: 40
			finish_reason:     'stop'
		}
	})
	body := '{"model":"test-model","enable_thinking":false,"stream":true,"input":"write demo","tools":[{"type":"function","name":"write_file","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"},"overwrite":{"type":"boolean"}}}}]}'
	r := h.handle(cov_post('/v1/responses', body))
	assert r.status_code == 200
	assert r.body.contains('response.output_item.added')
	assert r.body.contains('response.function_call_arguments.delta')
	assert r.body.contains('response.function_call_arguments.done')
	assert r.body.contains('\\"overwrite\\":true')
	// Prove multiple incremental delta events fired before .done!
	delta_cnt := r.body.count('event: response.function_call_arguments.delta')
	assert delta_cnt >= 3, 'expected >=3 incremental function_call_arguments.delta events, got ${delta_cnt}'
}
