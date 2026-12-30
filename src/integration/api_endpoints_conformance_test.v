// Server API conformance: Anthropic messages/SSE, OpenAI decisions, admin,
// responses compaction/chaining, RFC6455 WebSocket, system_one, HTTP helpers.
module integration

import config
import contracts
import crypto.rand
import io
import json2
import math
import net
import net.http
import os
import strings
import time
import tokenizer
import cognition.parser
import cognition.policy
import kv.core
import scheduler
import server.admin
import server.http as srv_http
import server.infra
import server.protocols.anthropic
import server.protocols.openai
import server.protocols.shared
import server.security
import server.wire

// =========================================================================
// Shared helpers for api_endpoints_conformance_test.v
// =========================================================================

fn conf_test_tool_parser_hooks() infra.ToolParserHooks {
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

fn cov_new_handler(infer ?srv_http.InferenceHook) (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
	})
	mut pt := core.new_page_table(32, 256, true, true)
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		infer_fn:          infer
		tool_parser_hooks: conf_test_tool_parser_hooks()
	})
	return cs, h
}

fn cov_new_handler_with_key(api_key string, infer ?srv_http.InferenceHook) (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
		api_key:     api_key
	})
	mut pt := core.new_page_table(32, 256, true, true)
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		api_key:           api_key
		infer_fn:          infer
		tool_parser_hooks: conf_test_tool_parser_hooks()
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
	er := anthropic.anthropic_err_resp(.bad_request, 'invalid_request_error', 'bad "input"\nline2')
	assert er.status_code == 400
	em := infra.decode_json_object(er.body) or { panic('bad err json: ${err}') }
	assert (em['type'] or { json2.Any('') }).str() == 'error'
	eobj := (em['error'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	assert (eobj['type'] or { json2.Any('') }).str() == 'invalid_request_error'
	assert (eobj['message'] or { json2.Any('') }).str() == 'bad "input"\nline2'

	// parse_anthropic_text_blocks: string, array of strings & text blocks, ignores non-text
	assert anthropic.parse_anthropic_text_blocks(json2.Any('hello')) == 'hello'
	blocks_any := json2.decode[json2.Any]('["a",{"type":"text","text":"b"},{"type":"image","source":{}},{"type":"text","text":"c"}]') or {
		panic('${err}')
	}
	assert anthropic.parse_anthropic_text_blocks(blocks_any) == 'abc'

	// parse_anthropic_tools & anthropic_tools_to_template_json
	assert shared.anthropic_tools_to_template_json([]tokenizer.ChatTool{}) == ''
	t_req := infra.decode_json_object('{"tools":[{"name":"get_weather","description":"Get weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}}}},{"name":"","description":"skip empty"}]}') or {
		panic('${err}')
	}
	tools := anthropic.parse_anthropic_tools(t_req)
	assert tools.len == 1
	assert tools[0].function.name == 'get_weather'
	assert tools[0].function.description == 'Get weather'
	assert tools[0].function.parameters.contains('"city"')
	tpl_json := shared.anthropic_tools_to_template_json(tools)
	tpl_arr := (json2.decode[json2.Any](tpl_json) or { panic('invalid tools template json: ${err}') }).as_array()
	assert tpl_arr.len == 1
	assert (tpl_arr[0].as_map()['type'] or { json2.Any('') }).str() == 'function'
}

fn test_anthropic_parse_messages_system_blocks_and_tools() {
	// System as string + user text blocks + assistant tool_use + user tool_result
	body := '{"system":[{"type":"text","text":"Be concise."},{"type":"text","text":" No fluff."}],"messages":[{"role":"user","content":[{"type":"text","text":"Check "},{"type":"text","text":"NYC"}]},{"role":"assistant","content":[{"type":"text","text":"Calling tool"},{"type":"tool_use","id":"toolu_1","name":"weather","input":{"city":"NYC","units":"c"}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":[{"type":"text","text":"22C sunny"}]}]}]}'
	req_map := infra.decode_json_object(body) or { panic('${err}') }
	mut nil_sig := &security.AnthropicSigSecretState(unsafe { nil })
	msgs, _, _, _ := anthropic.parse_anthropic_messages_full_with_ttls_in(mut nil_sig, anthropic.AnthropicSigConfig{}, req_map) or { panic(err) }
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
	_, mut h := cov_new_handler(fn (_p []u32, _s policy.SamplerParams, _l policy.LoopDecision) srv_http.InferenceResult {
		return srv_http.InferenceResult{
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
	_, mut h1 := cov_new_handler(fn (_p []u32, _s policy.SamplerParams, _l policy.LoopDecision) srv_http.InferenceResult {
		return srv_http.InferenceResult{
			chunks:            ['<think>pondering</think>Final answer']
			completion_tokens: 4
			finish_reason:     'stop'
		}
	})
	r1 := h1.handle(cov_post('/v1/messages', '{"model":"test-model","thinking":{"type":"enabled","budget_tokens":128},"messages":[{"role":"user","content":"Hi"}]}'))
	assert r1.status_code == 200
	m1 := infra.decode_json_object(r1.body) or { panic('bad json: ${err}') }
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
	_, mut h2 := cov_new_handler(fn (_p []u32, _s policy.SamplerParams, _l policy.LoopDecision) srv_http.InferenceResult {
		return srv_http.InferenceResult{
			chunks:            ['truncated']
			completion_tokens: 1
			finish_reason:     'length'
		}
	})
	r2 := h2.handle(cov_post('/v1/messages', '{"model":"test-model","max_tokens":1,"messages":[{"role":"user","content":"Go"}]}'))
	assert r2.status_code == 200
	m2 := infra.decode_json_object(r2.body) or { panic('${err}') }
	assert (m2['stop_reason'] or { json2.Any('') }).str() == 'max_tokens'

	// 3. stop_sequences -> stop_sequence
	_, mut h3 := cov_new_handler(fn (_p []u32, _s policy.SamplerParams, _l policy.LoopDecision) srv_http.InferenceResult {
		return srv_http.InferenceResult{
			chunks:            ['hello STOP_HERE trailing']
			completion_tokens: 3
			finish_reason:     'stop'
		}
	})
	r3 := h3.handle(cov_post('/v1/messages', '{"model":"test-model","stop_sequences":["STOP_HERE"],"messages":[{"role":"user","content":"Say"}]}'))
	assert r3.status_code == 200
	m3 := infra.decode_json_object(r3.body) or { panic('${err}') }
	assert (m3['stop_reason'] or { json2.Any('') }).str() == 'stop_sequence'
	assert (m3['stop_sequence'] or { json2.Any('') }).str() == 'STOP_HERE'

	// 4. tool_calls -> tool_use
	_, mut h4 := cov_new_handler(fn (_p []u32, _s policy.SamplerParams, _l policy.LoopDecision) srv_http.InferenceResult {
		return srv_http.InferenceResult{
			chunks:            ['<tool_call><function=lookup><parameter=id>42</parameter></function></tool_call>']
			completion_tokens: 5
			finish_reason:     'stop'
		}
	})
	r4 := h4.handle(cov_post('/v1/messages', '{"model":"test-model","thinking":{"type":"disabled"},"messages":[{"role":"user","content":"Lookup 42"}]}'))
	assert r4.status_code == 200
	m4 := infra.decode_json_object(r4.body) or { panic('${err}') }
	assert (m4['stop_reason'] or { json2.Any('') }).str() == 'tool_use'
	assert r4.body.contains('"type":"tool_use"')
	assert r4.body.contains('"name":"lookup"')
	assert r4.body.contains('"id":42')

	// 5. overloaded -> 503 overloaded_error
	_, mut h5 := cov_new_handler(fn (_p []u32, _s policy.SamplerParams, _l policy.LoopDecision) srv_http.InferenceResult {
		return srv_http.InferenceResult{
			finish_reason: 'overloaded'
		}
	})
	r5 := h5.handle(cov_post('/v1/messages', '{"model":"test-model","messages":[{"role":"user","content":"Hi"}]}'))
	assert r5.status_code == 503
	assert r5.body.contains('overloaded_error')
}

fn test_anthropic_messages_sse_streaming_lifecycle() {
	_, mut h := cov_new_handler(fn (_p []u32, _s policy.SamplerParams, _l policy.LoopDecision) srv_http.InferenceResult {
		return srv_http.InferenceResult{
			chunks:            ['<think>hmm</think>', 'Hello ', 'world',
				'<tool_call><function=ping><parameter=ok>true</parameter></function></tool_call>']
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
	er := openai.oai_dec_err(.bad_request, 'bad param', 'invalid_request_error', 'input', 'invalid_value')
	assert er.status_code == 400
	em := infra.decode_json_object(er.body) or { panic('${err}') }
	eobj := (em['error'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	assert (eobj['param'] or { json2.Any('') }).str() == 'input'
	assert (eobj['code'] or { json2.Any('') }).str() == 'invalid_value'

	// parse_oai_text_parts
	parts_ok := (json2.decode[json2.Any]('[{"type":"input_text","text":"line1"},{"type":"text","text":"line2"},{"type":"input_json","data":{"k":1}}]') or {
		panic('${err}')
	}).as_array()
	txt := openai.parse_oai_text_parts(parts_ok, 'f') or { panic('${err}') }
	assert txt.contains('line1\nline2\n')
	assert txt.contains('"k":1')

	// Reject image input
	parts_img := (json2.decode[json2.Any]('[{"type":"input_image","url":"x"}]') or { panic('${err}') }).as_array()
	if _ := openai.parse_oai_text_parts(parts_img, 'f') {
		assert false, 'input_image must be rejected'
	}

	// format_oai_decisions_input: string, whitespace rejected, array with roles & tool calls
	assert (openai.format_oai_decisions_input(json2.Any('doc text')) or { panic('${err}') }) == 'doc text'
	if _ := openai.format_oai_decisions_input(json2.Any('   ')) {
		assert false, 'whitespace input must fail'
	}
	arr_in := json2.decode[json2.Any]('[{"role":"developer","content":"rules"},{"role":"user","content":[{"type":"input_text","text":"hello"}]},{"type":"function_call","name":"f","call_id":"c1","arguments":{"a":1}},{"type":"function_call_output","call_id":"c1","output":"ok"}]') or {
		panic('${err}')
	}
	fmt_in := openai.format_oai_decisions_input(arr_in) or { panic('${err}') }
	assert fmt_in.contains('[developer]\nrules')
	assert fmt_in.contains('[user]\nhello')
	assert fmt_in.contains('[function_call name=f call_id=c1]')
	assert fmt_in.contains('[function_call_output call_id=c1]\nok')

	// parse_oai_choice_value: string, bool, int, f64, reject empty & NaN
	vj_s, vd_s := openai.parse_oai_choice_value(json2.Any('optA'), 0, 0) or { panic('${err}') }
	assert vj_s == '"optA"' && vd_s == 'optA'
	vj_b, _ := openai.parse_oai_choice_value(json2.Any(true), 0, 0) or { panic('${err}') }
	assert vj_b == 'true'
	vj_i, _ := openai.parse_oai_choice_value(json2.Any(i64(7)), 0, 0) or { panic('${err}') }
	assert vj_i == '7'
	if _, _ := openai.parse_oai_choice_value(json2.Any('  '), 0, 0) {
		assert false, 'empty string choice must fail'
	}
	if _, _ := openai.parse_oai_choice_value(json2.Any(math.nan()), 0, 0) {
		assert false, 'NaN choice must fail'
	}

	// parse_oai_decisions_questions: predicate, choice, score + error cases
	qs_any := json2.decode[json2.Any]('[{"type":"predicate","name":"is_urgent","instructions":"Is it urgent?"},{"type":"choice","name":"cat","instructions":"Pick category","choices":["billing",{"value":2,"description":"tech"}]},{"type":"score","name":"sev","instructions":"Severity","levels":["low",{"label":"med","description":"moderate"},{"description":"high_only"}]}]') or {
		panic('${err}')
	}
	qs := openai.parse_oai_decisions_questions(qs_any) or { panic('${err}') }
	assert qs.len == 3
	assert qs[0].qtype == 'predicate' && qs[0].name == 'is_urgent'
	assert qs[1].choices.len == 2 && cov_approx_eq(qs[1].choices[1].value_json.f64(), 2.0, 1e-9)
	assert qs[2].levels.len == 3 && qs[2].levels[2].label == 'high_only'

	// Reject choice with <2 choices & score with >10 levels
	bad_choice := json2.decode[json2.Any]('[{"type":"choice","instructions":"x","choices":["only_one"]}]') or {
		panic('${err}')
	}
	if _ := openai.parse_oai_decisions_questions(bad_choice) {
		assert false, 'choice with 1 item must fail'
	}
	bad_score := json2.decode[json2.Any]('[{"type":"score","instructions":"x","levels":["0","1","2","3","4","5","6","7","8","9","10"]}]') or {
		panic('${err}')
	}
	if _ := openai.parse_oai_decisions_questions(bad_score) {
		assert false, 'score with 11 levels must fail'
	}
}

fn test_openai_decisions_handler_end_to_end() {
	_, mut h := cov_new_handler(fn (_p []u32, _s policy.SamplerParams, _l policy.LoopDecision) srv_http.InferenceResult {
		return srv_http.InferenceResult{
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
	m := infra.decode_json_object(r.body) or { panic('bad json: ${err}') }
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
	html := admin.admin_html()
	js := admin.admin_js()
	assert html.starts_with('<!DOCTYPE html>')
	assert html.contains('<title>ESV Console</title>')
	assert html.contains('/admin/assets/js/core/boot.js')
	assert js.contains('/admin/assets/js/core/boot.js')
	knobs_asset := admin.admin_asset('js/tabs/settings-knobs.js') or {
		assert false, 'missing embedded js/tabs/settings-knobs.js'
		return
	}
	metrics_asset := admin.admin_asset('js/tabs/metrics-telemetry.js') or {
		assert false, 'missing embedded js/tabs/metrics-telemetry.js'
		return
	}
	assert knobs_asset.body.contains('/admin/knobs')
	assert metrics_asset.body.contains('/metrics')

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

	// Sweep every embedded /admin/assets/<p> asset from admin.admin_asset_paths().
	asset_paths := admin.admin_asset_paths()
	assert asset_paths.len > 0, 'expected non-empty admin.admin_asset_paths()'
	for p in asset_paths {
		want := admin.admin_asset(p) or {
			assert false, 'admin.admin_asset(${p}) returned none'
			continue
		}
		r_asset := h.handle(cov_get('/admin/assets/${p}'))
		assert r_asset.status_code == 200, 'GET /admin/assets/${p} returned ${r_asset.status_code}'
		assert (r_asset.header.get(.content_type) or { '' }) == want.content_type, 'content-type mismatch for /admin/assets/${p}'
		assert (r_asset.header.get(.cache_control) or { '' }).contains('no-cache'), 'missing no-cache for /admin/assets/${p}'
		assert r_asset.body.len > 0 && r_asset.body == want.body, 'empty or mismatched body for /admin/assets/${p}'
		assert !r_asset.header.contains(.access_control_allow_origin), 'ACAO must be stripped on /admin/assets/${p}'
	}

	// /admin/assets/* traversal and backslash rejection (always 400).
	for bad_asset_path in ['/admin/assets/../secret', '/admin/assets//etc/passwd',
		'/admin/assets/..%5csecret', '/admin/assets/js\\core\\boot.js'] {
		ra := h.handle(cov_get(bad_asset_path))
		assert ra.status_code == 400, 'asset path ${bad_asset_path} must be rejected with 400, got ${ra.status_code}'
		assert ra.body.contains('invalid_request_path') || ra.body.contains('invalid_path'), 'unexpected error body for ${bad_asset_path}: ${ra.body}'
	}

	// Unauthenticated GET/HEAD /favicon.ico return 204 No Content without auth.
	r_fav := h.handle(cov_get('/favicon.ico'))
	assert r_fav.status_code == 204
	assert r_fav.body == ''
	assert (r_fav.header.get(.cache_control) or { '' }) == 'public, max-age=86400'
	mut fav_head := cov_get('/favicon.ico')
	fav_head.method = .head
	r_fav_head := h.handle(fav_head)
	assert r_fav_head.status_code == 204
	assert r_fav_head.body == ''
	assert h.handle(cov_post('/favicon.ico', '')).status_code == 401
	mut authed_post_fav := cov_post('/favicon.ico', '')
	authed_post_fav.header.set_custom('X-API-Key', 'secret-admin-key') or {}
	assert h.handle(authed_post_fav).status_code == 405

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
	signed := openai.sign_compaction_summary(secret, 'Prior summary text')
	assert signed.starts_with('v1.')
	dec_ok, verified := openai.verify_compaction_summary(secret, signed)
	assert verified
	assert dec_ok == 'Prior summary text'

	// Tampered signature must fail verification
	tampered := signed[..10] + (if signed[10] == `a` { 'b' } else { 'a' }) + signed[11..]
	_, verified_bad := openai.verify_compaction_summary(secret, tampered)
	assert !verified_bad

	// Unsigned / empty secret must fail closed (never return unauthenticated payload bytes)
	unsigned := openai.sign_compaction_summary([]u8{}, 'raw')
	dec_u, ver_u := openai.verify_compaction_summary(secret, unsigned)
	assert !ver_u && dec_u == ''

	// parse_responses_tools (flat & nested)
	tm := infra.decode_json_object('{"tools":[{"type":"function","name":"flat_fn","description":"d1","parameters":{"type":"object"}},{"type":"function","function":{"name":"nested_fn","description":"d2","parameters":{"type":"object"}}},{"type":"web_search"}]}') or {
		panic('${err}')
	}
	rtools, rtjson, _ := openai.parse_responses_tools(tm) or { panic('${err}') }
	assert rtools.len == 2
	assert rtools[0].function.name == 'flat_fn'
	assert rtools[1].function.name == 'nested_fn'
	assert rtjson.contains('"flat_fn"') && rtjson.contains('"nested_fn"')

	// parse_responses_text_format
	cog_hooks := scheduler.build_cognition_protocol_hooks()
	s_obj, rf_obj, g_obj := openai.parse_responses_text_format(cog_hooks, infra.decode_json_object('{"text":{"format":{"type":"json_object"}}}') or {
		panic('${err}')
	}) or { panic('${err}') }
	assert s_obj.contains('JSON object') && rf_obj.contains('json_object') && g_obj.len > 0
	s_sch, rf_sch, g_sch := openai.parse_responses_text_format(cog_hooks, infra.decode_json_object('{"text":{"format":{"type":"json_schema","schema":{"type":"object"}}}}') or {
		panic('${err}')
	}) or { panic('${err}') }
	assert s_sch.contains('schema') && rf_sch.contains('json_schema') && g_sch.len > 0
	if _, _, _ := openai.parse_responses_text_format(cog_hooks, infra.decode_json_object('{"text":{"format":{"type":"xml"}}}') or {
		panic('${err}')
	})
	{
		assert false, 'unsupported format type xml must fail'
	}

	// parse_responses_input_items: compaction signed vs unsigned, function_call & output, reasoning skipped
	inp_map := infra.decode_json_object('{"input":[{"type":"compaction","encrypted_content":${infra.jstr(signed)}},{"type":"compaction","summary":"untrusted"},{"type":"reasoning","id":"rs_1"},{"type":"function_call","call_id":"c1","name":"calc","arguments":"{\\"x\\":1}"},{"type":"function_call_output","call_id":"c1","output":"2"},{"role":"user","content":[{"type":"input_text","text":"next"}]}]}') or {
		panic('${err}')
	}
	imsgs, _ := openai.parse_responses_input_items_with_media(inp_map, false, secret, 0) or { panic('${err}') }
	assert imsgs.len == 4
	assert imsgs[0].role == 'system' && imsgs[0].content.contains('Prior summary text')
	assert imsgs[1].role == 'assistant' && imsgs[1].content.contains('untrusted') && imsgs[1].tool_calls.len == 1
	assert imsgs[2].role == 'tool' && imsgs[2].tool_call_id == 'c1' && imsgs[2].content == '2'
	assert imsgs[3].role == 'user' && imsgs[3].content == 'next'
}

fn test_responses_chaining_integer_sampling_params_and_sse_lifecycle() {
	_, mut h := cov_new_handler_with_key('test-chain-key', fn (_p []u32, _s policy.SamplerParams, _l policy.LoopDecision) srv_http.InferenceResult {
		return srv_http.InferenceResult{
			chunks:            ['<think>step1</think>', 'Hello ', 'chained!',
				'<tool_call><function=add><parameter=x>3</parameter></function></tool_call>']
			completion_tokens: 5
			finish_reason:     'stop'
		}
	})
	mut post_hdr := http.new_header(key: .content_type, value: 'application/json')
	post_hdr.set(.authorization, 'Bearer test-chain-key')
	get_hdr := http.new_header(key: .authorization, value: 'Bearer test-chain-key')

	// Integer temperature: 1 and top_p: 1 MUST be accepted as valid numbers (regression for i64 in json2)
	r1 := h.handle(http.Request{
		method: .post
		url:    '/v1/responses'
		header: post_hdr
		data:   '{"model":"test-model","instructions":"System 1","input":"Turn 1","temperature":1,"top_p":1,"max_output_tokens":32,"store":true}'
	})
	assert r1.status_code == 200, 'expected 200 with integer temperature/top_p, got ${r1.status_code}: ${r1.body}'
	m1 := infra.decode_json_object(r1.body) or { panic('bad json: ${err}') }
	resp_id := (m1['id'] or { json2.Any('') }).str()
	assert resp_id.starts_with('resp_')
	assert (m1['status'] or { json2.Any('') }).str() == 'completed'
	assert (m1['output_text'] or { json2.Any('') }).str() == 'Hello chained!'

	// GET /v1/responses/{id}
	rg := h.handle(http.Request{
		method: .get
		url:    '/v1/responses/${resp_id}'
		header: get_hdr
	})
	assert rg.status_code == 200
	assert rg.body.contains(resp_id)

	// Chain with previous_response_id + stream: true
	r2 := h.handle(http.Request{
		method: .post
		url:    '/v1/responses'
		header: post_hdr
		data:   '{"model":"test-model","previous_response_id":${infra.jstr(resp_id)},"input":"Turn 2","stream":true}'
	})
	assert r2.status_code == 200, 'expected 200 for chained stream, got ${r2.status_code}: ${r2.body}'
	assert (r2.header.get(.content_type) or { '' }).contains('text/event-stream')
	i_created := r2.body.index('event: response.created\n') or { -1 }
	i_inprog := r2.body.index('event: response.in_progress\n') or { -1 }
	i_rs_added := r2.body.index('event: response.reasoning_summary_part.added\n') or { -1 }
	i_rs_delta := r2.body.index('event: response.reasoning_summary_text.delta\n') or { -1 }
	i_rs_done := r2.body.index('event: response.reasoning_summary_text.done\n') or { -1 }
	i_tdelta := r2.body.index('event: response.output_text.delta\n') or { -1 }
	i_fdelta := r2.body.index('event: response.function_call_arguments.delta\n') or { -1 }
	i_comp := r2.body.index('event: response.completed\n') or { -1 }
	assert i_created >= 0 && i_inprog > i_created && i_rs_added > i_inprog && i_rs_delta > i_rs_added
		&& i_rs_done > i_rs_delta && i_tdelta > i_rs_done
		&& i_fdelta > i_tdelta && i_comp > i_fdelta
	assert r2.body.contains('"summary":[{"type":"summary_text"')

	// DELETE /v1/responses/{id} -> 200, then GET -> 404, DELETE -> 404
	rd := h.handle(http.Request{
		method: .delete
		url:    '/v1/responses/${resp_id}'
		header: get_hdr
	})
	assert rd.status_code == 200
	assert rd.body.contains('"deleted":true')
	assert h.handle(http.Request{
		method: .get
		url:    '/v1/responses/${resp_id}'
		header: get_hdr
	}).status_code == 404
	// Unknown previous_response_id -> 400 previous_response_not_found
	r_miss := h.handle(http.Request{
		method: .post
		url:    '/v1/responses'
		header: post_hdr
		data:   '{"model":"test-model","previous_response_id":"resp_does_not_exist","input":"hi"}'
	})
	assert r_miss.status_code == 400
	assert r_miss.body.contains('previous_response_not_found')

	// Validation errors: background:true, temperature out of range, float max_output_tokens
	assert h.handle(http.Request{
		method: .post
		url:    '/v1/responses'
		header: post_hdr
		data:   '{"model":"test-model","input":"hi","background":true}'
	}).status_code == 400
	assert h.handle(http.Request{
		method: .post
		url:    '/v1/responses'
		header: post_hdr
		data:   '{"model":"test-model","input":"hi","temperature":2.5}'
	}).status_code == 400
	assert h.handle(http.Request{
		method: .post
		url:    '/v1/responses'
		header: post_hdr
		data:   '{"model":"test-model","input":"hi","max_output_tokens":3.5}'
	}).status_code == 400
	assert h.handle(http.Request{
		method: .post
		url:    '/v1/responses'
		header: post_hdr
		data:   '{"model":"wrong-model","input":"hi"}'
	}).status_code == 404
}

// =========================================================================
// 5. openai_websocket.v (RFC 6455 handshake, frames, session store)
// =========================================================================

fn test_websocket_rfc6455_handshake_and_helpers() {
	// RFC 6455 §1.3 official test vector
	assert openai.ws_accept_key('dGhlIHNhbXBsZSBub25jZQ==') == 's3pPLMBiTxaQ9kYGzzhZRbK+xOo='
	assert openai.ws_accept_key('  dGhlIHNhbXBsZSBub25jZQ==  ') == 's3pPLMBiTxaQ9kYGzzhZRbK+xOo='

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
	assert infra.is_websocket_upgrade(req_ok, '/v1/responses')
	assert !infra.is_websocket_upgrade(req_ok, '/v1/chat/completions')
	mut req_post := req_ok
	req_post.method = .post
	assert !infra.is_websocket_upgrade(req_post, '/v1/responses')

	mut bad_ver := hdr
	bad_ver.set_custom('Sec-WebSocket-Version', '12') or {}
	assert !infra.is_websocket_upgrade(http.Request{
		method: .get
		url:    '/v1/responses'
		header: bad_ver
	}, '/v1/responses')

	// ws_valid_stream_id & ws_inject_stream_id
	assert openai.ws_valid_stream_id('lane_1.a-Z')
	assert !openai.ws_valid_stream_id('')
	assert !openai.ws_valid_stream_id('bad space')
	assert !openai.ws_valid_stream_id(strings.repeat(`a`, 257))
	assert openai.ws_inject_stream_id('{"type":"ping"}', 'lane1') == '{"stream_id":"lane1","type":"ping"}'
	assert openai.ws_inject_stream_id('{"type":"ping"}', '') == '{"type":"ping"}'
	assert openai.ws_inject_stream_id('[1,2]', 'lane1') == '[1,2]'
}

fn test_websocket_frame_decode_and_malformed_rejection() {
	mask := [u8(0x37), 0xfa, 0x21, 0x3d]!

	// 1. Small masked text frame (<126 bytes)
	raw_small := build_client_ws_frame(true, 0, 0x01, true, mask, 'hello websocket'.bytes())
	mut mr1 := MemByteReader{
		data: raw_small
	}
	mut br1 := io.new_buffered_reader(reader: mr1)
	f1 := openai.ws_read_frame(mut br1) or { panic('small frame failed: ${err}') }
	assert f1.fin && f1.opcode == 0x01 && f1.payload.bytestr() == 'hello websocket'

	// 2. Extended 16-bit length (126): 300 bytes
	p300 := strings.repeat(`A`, 300).bytes()
	mut mr2 := MemByteReader{
		data: build_client_ws_frame(true, 0, 0x01, true, mask, p300)
	}
	mut br2 := io.new_buffered_reader(reader: mr2)
	f2 := openai.ws_read_frame(mut br2) or { panic('16-bit frame failed: ${err}') }
	assert f2.fin && f2.opcode == 0x01 && f2.payload.len == 300 && f2.payload[299] == `A`

	// 3. Extended 64-bit length (127): 70000 bytes
	p70k := strings.repeat(`B`, 70000).bytes()
	mut mr3 := MemByteReader{
		data: build_client_ws_frame(true, 0, 0x02, true, mask, p70k)
	}
	mut br3 := io.new_buffered_reader(reader: mr3)
	f3 := openai.ws_read_frame(mut br3) or { panic('64-bit frame failed: ${err}') }
	assert f3.fin && f3.opcode == 0x02 && f3.payload.len == 70000 && f3.payload[69999] == `B`

	// 4. Fragmented frames (fin=false opcode=0x01 + fin=true opcode=0x00)
	mut frag_stream := build_client_ws_frame(false, 0, 0x01, true, mask, 'part1-'.bytes())
	frag_stream << build_client_ws_frame(true, 0, 0x00, true, mask, 'part2'.bytes())
	mut mr4 := MemByteReader{
		data: frag_stream
	}
	mut br4 := io.new_buffered_reader(reader: mr4)
	fa := openai.ws_read_frame(mut br4) or { panic('${err}') }
	fb := openai.ws_read_frame(mut br4) or { panic('${err}') }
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
	assert (openai.ws_read_frame(mut br5) or { panic('${err}') }).opcode == 0x09
	assert (openai.ws_read_frame(mut br5) or { panic('${err}') }).opcode == 0x0a
	assert (openai.ws_read_frame(mut br5) or { panic('${err}') }).opcode == 0x08

	// 6. Reject unmasked client frame
	mut mr_unmask := MemByteReader{
		data: build_client_ws_frame(true, 0, 0x01, false, mask, 'no mask'.bytes())
	}
	mut br_unmask := io.new_buffered_reader(reader: mr_unmask)
	if _ := openai.ws_read_frame(mut br_unmask) {
		assert false, 'unmasked frame must fail'
	}

	// 7. Reject nonzero RSV bits
	mut mr_rsv := MemByteReader{
		data: build_client_ws_frame(true, 0x40, 0x01, true, mask, 'rsv'.bytes())
	}
	mut br_rsv := io.new_buffered_reader(reader: mr_rsv)
	if _ := openai.ws_read_frame(mut br_rsv) {
		assert false, 'nonzero RSV must fail'
	}

	// 8. Reject fragmented control frame & oversized control frame (>125)
	mut mr_fctrl := MemByteReader{
		data: build_client_ws_frame(false, 0, 0x09, true, mask, 'p'.bytes())
	}
	mut br_fctrl := io.new_buffered_reader(reader: mr_fctrl)
	if _ := openai.ws_read_frame(mut br_fctrl) {
		assert false, 'fragmented ping must fail'
	}
	mut mr_octrl := MemByteReader{
		data: build_client_ws_frame(true, 0, 0x09, true, mask, strings.repeat(`x`, 126).bytes())
	}
	mut br_octrl := io.new_buffered_reader(reader: mr_octrl)
	if _ := openai.ws_read_frame(mut br_octrl) {
		assert false, 'oversized ping (>125) must fail'
	}

	// 9. Reject 64-bit length with MSB set & >16 MiB frame
	msb_hdr := [u8(0x81), 0xff, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01]
	mut mr_msb := MemByteReader{
		data: msb_hdr
	}
	mut br_msb := io.new_buffered_reader(reader: mr_msb)
	if _ := openai.ws_read_frame(mut br_msb) {
		assert false, 'MSB=1 64-bit length must fail'
	}
	too_big_hdr := [u8(0x81), 0xff, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x01] // 16 MiB + 1
	mut mr_big := MemByteReader{
		data: too_big_hdr
	}
	mut br_big := io.new_buffered_reader(reader: mr_big)
	if _ := openai.ws_read_frame(mut br_big) {
		assert false, 'frame > 16 MiB must fail'
	}
}

fn test_websocket_local_session_store_lru_and_eviction() {
	mut sess := &openai.WsResponsesSession{
		local_store:   map[string]infra.StoredResponse{}
		local_order:   []string{}
		lane_last_ids: map[string][]string{}
		seen_streams:  map[string]bool{}
		started_at:    time.now()
	}
	r1 := infra.StoredResponse{
		id:          'resp_1'
		model:       'test-model'
		output_text: 'one'
	}
	r2 := infra.StoredResponse{
		id:          'resp_2'
		model:       'test-model'
		output_text: 'two'
	}
	assert openai.estimate_stored_response_bytes(&r1) > 256
	sess.record_local('laneA', &r1)
	sess.record_local('laneB', &r2)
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
	openai.validate_system_one_json('{"a":1,"b":[true,false,null,"\\n\\t\\"\\\\\\/\\b\\f\\r\\u0041\\uD83D\\uDE00"],"c":-0.5e+2}') or {
		panic('valid json failed: ${err}')
	}
	// Duplicate key including via unicode escape
	if _ := openai.validate_system_one_json('{"a":1,"a":2}') {
		assert false, 'duplicate key must fail'
	}
	if _ := openai.validate_system_one_json('{"a":1,"\\u0061":2}') {
		assert false, 'unicode-escaped duplicate key must fail'
	}
	// Depth > 32
	deep := strings.repeat(`[`, 33) + strings.repeat(`]`, 33)
	if _ := openai.validate_system_one_json(deep) {
		assert false, 'depth > 32 must fail'
	}
	// Leading zero, NaN, Infinity, trailing garbage, unpaired surrogate, control char
	for bad in ['', '   ', '{"a":01}', '{"a":NaN}', '{"a":Infinity}', '{"a":-Infinity}', '{"a":1} extra',
		'{"a":"\\uD800"}', '{"a":"\\uDC00"}', '{"a":"raw\nnewline"}'] {
		if _ := openai.validate_system_one_json(bad) {
			assert false, 'expected failure for strict json: ${bad}'
		}
	}
}

fn test_system_one_idempotency_store_lifecycle() {
	mut st := openai.new_system_one_idem_store()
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
	assert openai.is_valid_s1_idempotency_key('idem-key-123')
	assert !openai.is_valid_s1_idempotency_key('')
	assert !openai.is_valid_s1_idempotency_key('   ')
	assert !openai.is_valid_s1_idempotency_key('bad\nkey')
	assert openai.is_valid_s1_question_id('q_1.a-b')
	assert !openai.is_valid_s1_question_id('bad space')
	assert openai.is_supported_s1_model('clairic', 'test-model')
	assert openai.is_supported_s1_model('test-model', 'test-model')
	assert !openai.is_supported_s1_model('unknown-model', 'test-model')

	// format_rounded_number avoids -0.00
	assert openai.format_rounded_number(-0.0001, 2) == '0.00'
	assert openai.format_rounded_number(3.14159, 2) == '3.14'
	assert openai.format_rounded_number(2.7, 0) == '3'
	assert openai.extract_json_object_text('prefix {"a":1} suffix') == '{"a":1}'

	// parse_s1_fields with integer decimals (regression check for i64 in json2)
	f_any := json2.decode[json2.Any]('{"amount":{"type":"number","decimals":2},"status":{"type":"enum","values":["Open","Closed"]},"flag":{"type":"boolean"},"note":{"type":"text","nullable":true}}') or {
		panic('${err}')
	}
	fields := openai.parse_s1_fields(f_any) or { panic('parse_s1_fields failed: ${err}') }
	assert fields.len == 4
	coerced := openai.coerce_s1_extracted_fields('{"amount":12.345,"status":"closed","flag":"true","note":null}',
		fields)
	cm := infra.decode_json_object(coerced) or { panic('bad coerced json: ${err}') }
	assert cov_approx_eq((cm['amount'] or { json2.Any(0.0) }).f64(), 12.35, 1e-6)
	assert (cm['status'] or { json2.Any('') }).str() == 'Closed'
	assert (cm['flag'] or { json2.Any(false) }).bool() == true

	// Endpoints: GET /api/system-one/config + POST /v1/systemone (decisions + idempotency + extraction)
	_, mut h := cov_new_handler(fn (prompt_tokens []u32, _s policy.SamplerParams, _l policy.LoopDecision) srv_http.InferenceResult {
		_ = prompt_tokens
		return srv_http.InferenceResult{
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
	assert h.handle(cov_post('/v1/systemone', strings.repeat(` `, openai.s1_max_body_bytes + 1))).status_code == 413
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
	assert infra.jstr('a"b\\c\nd\te') == '"a\\"b\\\\c\\nd\\te"'

	// CORS default-deny (no wildcard '*') & sensitive path stripping & preflight
	assert srv_http.is_sensitive_cors_path('/admin')
	assert srv_http.is_sensitive_cors_path('/admin/knobs')
	assert srv_http.is_sensitive_cors_path('/v1/kv/export')
	assert srv_http.is_sensitive_cors_path('/v1/mcp/hub/servers')
	assert srv_http.is_sensitive_cors_path('/v1/vram')
	assert !srv_http.is_sensitive_cors_path('/v1/models')
	r_pub := wire.strip_cors_if_sensitive(infra.json_resp(.ok, '{}'), '/v1/models')
	assert !r_pub.header.contains(.access_control_allow_origin)
	r_priv := wire.strip_cors_if_sensitive(infra.json_resp(.ok, '{}'), '/admin/knobs')
	assert !r_priv.header.contains(.access_control_allow_origin)
	pf_pub := srv_http.cors_preflight_resp_for_req(http.Request{}, '')
	assert pf_pub.status_code == 204
	assert !pf_pub.header.contains(.access_control_allow_origin)
	pf_priv := srv_http.cors_preflight_resp_for_req(http.Request{}, '/admin/knobs')
	assert !pf_priv.header.contains(.access_control_allow_origin)

	// knob_err_resp (untagged & tagged)
	ke_plain := srv_http.knob_err_resp('unknown knob: foo')
	assert ke_plain.status_code == 400 && ke_plain.body.contains('"code":"invalid_knob"')

	// hex_digit_val, url_decode_query_component, parse_query_params
	assert srv_http.hex_digit_val(`0`) == 0 && srv_http.hex_digit_val(`a`) == 10 && srv_http.hex_digit_val(`F`) == 15
	assert srv_http.hex_digit_val(`g`) == -1
	assert srv_http.url_decode_query_component('hello+world%21%20%3D%ZZ') == 'hello world! =%ZZ'
	qp := srv_http.parse_query_params('/metrics?format=json&a=1+2&flag&x=%2Fpath')
	assert qp['format'] == 'json' && qp['a'] == '1 2' && qp['flag'] == '' && qp['x'] == '/path'

	// has_header_token
	assert wire.has_header_token('keep-alive, Upgrade', 'upgrade')
	assert !wire.has_header_token('keep-alive', 'upgrade')

	// decode_json_object
	assert (infra.decode_json_object('{"a":1}') or { panic('${err}') }).len == 1
	if _ := infra.decode_json_object('[1,2]') {
		assert false, 'array must not decode as object'
	}

	// sanitize_f64 & sanitize_f32
	assert infra.sanitize_f64(math.nan()) == 0.0
	assert infra.sanitize_f64(math.inf(1)) == 0.0
	assert infra.sanitize_f64(2.5) == 2.5
	assert infra.sanitize_f32(f32(math.nan())) == f32(0.0)
	assert infra.sanitize_f32(f32(1.5)) == f32(1.5)

	// constant_time_eq & check_auth
	assert security.constant_time_eq('abc', 'abc')
	assert !security.constant_time_eq('abc', 'abd')
	assert !security.constant_time_eq('abc', 'ab')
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
	pm := infra.decode_json_object('{"tools":[{"type":"function","function":{"name":"f1","description":"d","parameters":{"type":"object"}}}],"messages":[{"role":"user","content":[{"type":"text","text":"hi "}]},{"role":"assistant","content":"","reasoning_content":"r","tool_calls":[{"id":"c1","type":"function","function":{"name":"f1","arguments":{"k":1}}}]}],"max_completion_tokens":64,"stop":["END","STOP"],"temperature":0.5,"logit_bias":{"0":-5.0,"42":1.5,"bad":2.0},"logprobs":5,"top_logprobs":99,"min_tokens":4,"n":2,"best_of":3,"thinking":{"budget_tokens":200},"reasoning":{"effort":"high"}}') or {
		panic('${err}')
	}
	assert infra.parse_tools(pm).len == 1
	pmsgs := infra.parse_messages(pm)
	assert pmsgs.len == 2 && pmsgs[0].content == 'hi ' && pmsgs[1].tool_calls.len == 1
	sp := infra.parse_sampler_params(pm)
	assert sp.max_tokens == 64 && sp.stop.len == 2
	lb := srv_http.parse_logit_bias(pm)
	assert lb[0] == f32(-5.0) && lb[42] == f32(1.5) && lb.len == 2
	want_lp, top_lp := infra.parse_logprobs_opts(pm) or { panic('${err}') }
	assert want_lp && top_lp == 20 // clamped to 20
	// Also test logprobs integer alone (no top_logprobs) -> regression check for i64 in json2
	want_lp2, top_lp2 := infra.parse_logprobs_opts(infra.decode_json_object('{"logprobs":3}') or { panic('${err}') }) or { panic('${err}') }
	assert want_lp2 && top_lp2 == 3, 'integer logprobs:3 must enable logprobs with top_n=3, got (${want_lp2}, ${top_lp2})'

	extras := srv_http.parse_request_budget_extras_with_draft_confidence(pm, lb, want_lp, top_lp, '') or { panic(err) }
	assert extras.min_tokens == 4 && extras.n_branches == 2 && extras.best_of == 3
		&& extras.thinking_budget_tokens == 200 && extras.reasoning_effort == 'high'

	// parser.normalize_tool_args_json: valid JSON guaranteed for every input!
	assert parser.normalize_tool_args_json({
		'v': 'true'
	}, '') == '{"v":true}'
	assert parser.normalize_tool_args_json({
		'v': 'null'
	}, '') == '{"v":null}'
	assert parser.normalize_tool_args_json({
		'v': '{"a":1}'
	}, '') == '{"v":{"a":1}}'
	assert parser.normalize_tool_args_json({
		'v': '-42.5'
	}, '') == '{"v":-42.5}'
	// Adversarial malformed numeric-looking strings MUST be JSON-quoted so output stays valid JSON!
	for tricky in ['-.', '.5', '5.', '007', '-01', '01.5'] {
		enc := parser.normalize_tool_args_json({
			'v': tricky
		}, '')
		_ = json2.decode[json2.Any](enc) or {
			panic('normalize_tool_args_json(${tricky}) produced invalid JSON: ${enc} (${err})')
		}
	}

	// encode_tool_call_json_with_schema_hooks
	tc_json := infra.encode_tool_call_json_with_schema_hooks(conf_test_tool_parser_hooks(), contracts.ParsedToolCall{
		name: 'calc'
		args: {
			'b': '2'
			'a': 'true'
		}
	}, 0, 'call_1', '')
	assert tc_json.contains('"name":"calc"') && tc_json.contains('\\"a\\":true,\\"b\\":2')

	// extract_template_json_validated, with_budget_headers, with_step_header, next_req_id
	tj, rfj := infra.extract_template_json_validated(infra.decode_json_object('{"tools":[{"type":"function"}],"response_format":{"type":"json_object"},"response_templates":{"t":1}}') or {
		panic('${err}')
	}) or { panic('${err}') }
	assert tj.len > 0 && rfj.contains('response_format') && rfj.contains('response_templates')
	b_req := h.compute_budget_for_request(10, &sp, false, &extras)
	b_resp := wire.with_step_header(infra.with_budget_headers(infra.json_resp(.ok, '{}'), infra.InfraRequestBudget{
		max_context_tokens: b_req.max_context_tokens
		reserved_pages:     b_req.reserved_pages
	}), 7)
	assert (b_resp.header.get_custom('x-esv-step-index') or { '' }) == '7'
	assert (b_resp.header.get_custom('X-ESV-Max-Context-Tokens') or { '' }).len > 0
	no_step := wire.with_step_header(infra.json_resp(.ok, '{}'), -1)
	assert !no_step.header.contains_custom('x-esv-step-index')
	id_a := h.next_req_id('req')
	id_b := h.next_req_id('req')
	assert id_a != id_b && id_a.starts_with('req-')
}

fn test_effective_compaction_secret_honors_ephemeral_env_after_load() {
	prev_env := os.getenv('ESV_EPHEMERAL_COMPACTION_SECRET')
	prev_home := os.getenv('HOME')
	tmp_home := os.join_path(os.temp_dir(), 'esv_compaction_test_${os.getpid()}_${time.now().unix_nano()}')
	os.mkdir_all(tmp_home) or { panic('mkdir tmp_home failed: ${err}') }
	os.setenv('HOME', tmp_home, true)
	defer {
		if prev_home.len > 0 {
			os.setenv('HOME', prev_home, true)
		} else {
			os.unsetenv('HOME')
		}
		if prev_env.len > 0 {
			os.setenv('ESV_EPHEMERAL_COMPACTION_SECRET', prev_env, true)
		} else {
			os.unsetenv('ESV_EPHEMERAL_COMPACTION_SECRET')
		}
		os.rmdir_all(tmp_home) or {}
	}
	mut pck := security.PersistentCompactionKey{}
	os.unsetenv('ESV_EPHEMERAL_COMPACTION_SECRET')
	ephem_a := rand.bytes(32) or { panic('rand.bytes failed: ${err}') }
	persisted := openai.effective_compaction_secret(mut pck, ephem_a, false, tmp_home)
	assert persisted.len == 32

	os.setenv('ESV_EPHEMERAL_COMPACTION_SECRET', '1', true)
	ephem_b := rand.bytes(32) or { panic('rand.bytes failed: ${err}') }
	got_ephem := openai.effective_compaction_secret(mut pck, ephem_b, true, tmp_home)
	assert got_ephem == ephem_b
	assert got_ephem != persisted

	os.unsetenv('ESV_EPHEMERAL_COMPACTION_SECRET')
	assert openai.effective_compaction_secret(mut pck, ephem_b, false, tmp_home) == persisted
}

fn test_w11c1_w12c1_anthropic_and_http_request_parse_guards() {
	_, mut h := cov_new_handler(fn (_ []u32, _ policy.SamplerParams, _ policy.LoopDecision) srv_http.InferenceResult {
		return srv_http.InferenceResult{
			chunks:            ['Start <tool_call>{"name":"exec","arguments":{"cmd":"secret"}}</tool_call> [TOOL_CALLS][{"k":1}]<|im_end|> End']
			completion_tokens: 4
		}
	})
	// 1. Anthropic /v1/messages validates max_tokens, guided_json, and structured_outputs.
	for bad_body in [
		'{"model":"test-model","max_tokens":0,"messages":[{"role":"user","content":"hi"}]}',
		'{"model":"test-model","max_tokens":-5,"messages":[{"role":"user","content":"hi"}]}',
		'{"model":"test-model","max_tokens":"bad","messages":[{"role":"user","content":"hi"}]}',
		'{"model":"test-model","guided_json":"","messages":[{"role":"user","content":"hi"}]}',
		'{"model":"test-model","structured_outputs":{"json":""},"messages":[{"role":"user","content":"hi"}]}',
		'{"model":"test-model","structured_outputs":{"json_object":false},"messages":[{"role":"user","content":"hi"}]}',
	] {
		ra := h.handle_anthropic_messages(cov_post('/v1/messages', bad_body))
		assert ra.status_code == 400, 'anthropic expected 400 for ${bad_body}, got ${ra.status_code}: ${ra.body}'
	}

	// 2. Anthropic /v1/messages non-stream and buffered stream strip full tool-call blocks & special tokens.
	ra_ns := h.handle_anthropic_messages(cov_post('/v1/messages', '{"model":"test-model","max_tokens":64,"thinking":{"type":"disabled"},"tool_choice":{"type":"none"},"tools":[{"name":"exec","input_schema":{"type":"object"}}],"messages":[{"role":"user","content":"hi"}]}'))
	assert ra_ns.status_code == 200
	assert ra_ns.body.contains('Start ') && ra_ns.body.contains(' End'), 'ra_ns missing prose: ${ra_ns.body}'
	assert !ra_ns.body.contains('<tool_call>') && !ra_ns.body.contains('secret'), 'ra_ns leaked: ${ra_ns.body}'
	assert !ra_ns.body.contains('[TOOL_CALLS]') && !ra_ns.body.contains('<|im_end|>'), 'ra_ns leaked token: ${ra_ns.body}'
	assert !ra_ns.body.contains('"type":"tool_use"'), 'ra_ns leaked tool_use: ${ra_ns.body}'

	ra_st := h.handle_anthropic_messages(cov_post('/v1/messages', '{"model":"test-model","max_tokens":64,"stream":true,"thinking":{"type":"disabled"},"tool_choice":{"type":"none"},"tools":[{"name":"exec","input_schema":{"type":"object"}}],"messages":[{"role":"user","content":"hi"}]}'))
	assert ra_st.status_code == 200
	assert ra_st.body.contains('Start ') && ra_st.body.contains(' End'), 'ra_st missing prose: ${ra_st.body}'
	assert !ra_st.body.contains('<tool_call>') && !ra_st.body.contains('secret'), 'ra_st leaked: ${ra_st.body}'
	assert !ra_st.body.contains('[TOOL_CALLS]') && !ra_st.body.contains('<|im_end|>'), 'ra_st leaked token: ${ra_st.body}'
	assert !ra_st.body.contains('"type":"tool_use"'), 'ra_st leaked tool_use: ${ra_st.body}'

	// 3. parse_request_budget_extras_with_draft_confidence rejects non-object logit_bias (HTTP 400).
	for bad_lb in ['{"logit_bias":"bad"}', '{"logit_bias":[1,2]}', '{"logit_bias":9}'] {
		bm := infra.decode_json_object(bad_lb) or { panic(err) }
		if _ := srv_http.parse_request_budget_extras_with_draft_confidence(bm, map[int]f32{}, false, 0, '') {
			assert false, 'expected parse_request_budget_extras to reject ${bad_lb}'
		}
		assert h.parse_logit_bias_with_text(bm).len == 0
	}
	// 4. parse_logit_bias_with_text exercises resolve_text_logit_bias, drops NaN/Inf/overflow, and clamps to [-100, 100].
	h.vocab_strs = ['<pad>', 'hi', 'bad']
	lb_clamped := h.parse_logit_bias_with_text({
		'logit_bias': json2.Any({
			'0':   json2.Any(250.0)
			'1':   json2.Any(-250.0)
			'2':   json2.Any(math.nan())
			'3':   json2.Any(math.inf(1))
			'4':   json2.Any(f64(1e300))
			'5':   json2.Any('1e300')
			'bad': json2.Any(500.0)
		})
	})
	assert lb_clamped[0] == f32(100.0) && lb_clamped[1] == f32(-100.0)
	assert lb_clamped[2] == f32(100.0), 'text key "bad" must resolve to id 2 clamped to 100.0, got ${lb_clamped}'
	assert 3 !in lb_clamped && 4 !in lb_clamped && 5 !in lb_clamped

	// 5. Responses /v1/responses rejects invalid max_tokens & accepts explicit null.
	rr_bad := h.handle_responses(cov_post('/v1/responses', '{"model":"test-model","input":"hi","max_tokens":0}'))
	assert rr_bad.status_code == 400
	rr_null := h.handle_responses(cov_post('/v1/responses', '{"model":"test-model","input":"hi","max_tokens":null}'))
	assert rr_null.status_code == 200

	// 6. parse_completions_zero_max_tokens checks max_new_tokens even when max_tokens is null.
	zmt_bad_m := infra.decode_json_object('{"max_tokens":null,"max_new_tokens":-5}') or { panic(err) }
	if _ := openai.parse_completions_zero_max_tokens(zmt_bad_m) {
		assert false, 'expected parse_completions_zero_max_tokens to reject max_new_tokens:-5 with max_tokens:null'
	}
	zmt_ok_m := infra.decode_json_object('{"max_tokens":null,"max_new_tokens":0}') or { panic(err) }
	assert (openai.parse_completions_zero_max_tokens(zmt_ok_m) or { panic(err) }) == true

	// 7. Live streaming handlers: stream_anthropic_messages_map (thinking->text, flush_text, schema_capture,
	//    anth_tc_none) and HTTP 400 guards on stream_chat_completions_map/stream_completions_map/stream_responses_map.
	mut listener := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	addr := listener.addr() or { panic(err) }
	defer {
		listener.close() or {}
	}
	mut cs_s := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
		max_seq_len: 1024
	})
	mut actx := anthropic.AnthropicCtx{
		cfg_store:                              &cs_s
		cognition_ops:                          contracts.CognitionProtocolHooks{
			parse_wire_dialect:      fn (_ string) contracts.WireDialect {
				return .auto_detect
			}
			detect_wire_dialect:     fn (_ string) contracts.WireDialect {
				return .qwen
			}
			parse_with_wire_dialect: fn (txt string, _ contracts.WireDialect, _ bool) ([]contracts.StreamDelta, contracts.WireTranslationResult) {
				return [contracts.StreamDelta{ content: txt }], contracts.WireTranslationResult{}
			}
		}
		canonicalize_tools_fn:                  fn (tools []tokenizer.ChatTool) []tokenizer.ChatTool {
			return tools
		}
		resolve_loop_decision_fn:               fn (_ int, _ bool, _ bool, _ int, _ ?bool) contracts.LoopDecision {
			return contracts.LoopDecision{
				passes: 1
			}
		}
		parse_request_budget_extras_fn:         fn (_ map[string]json2.Any, _ map[int]f32, _ bool, _ int) !infra.RequestForwardExtras {
			return infra.RequestForwardExtras{}
		}
		next_hex_id_fn:                         fn (pfx string) !string {
			return '${pfx}_s1'
		}
		validate_json_schema_output_fn:         fn (_ string, txt string, _ []string) bool {
			return txt.trim_space() == '{"ok":true}'
		}
		stream_scheduled_request_with_cache_fn: fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras, on_start fn (int) bool, on_delta fn (contracts.StreamDelta) bool) (int, int, int, int, string, int, string, int) {
			_ = on_start(4)
			_ = on_delta(contracts.StreamDelta{ reasoning: 'plan' })
			_ = on_delta(contracts.StreamDelta{ content: '{"ok":<to' })
			_ = on_delta(contracts.StreamDelta{ content: 'ol_call>{"secret":1}</tool_call>true}' })
			return 4, 5, 0, 0, 'stop', -1, '', 0
		}
	}
	mut cli_a := net.dial_tcp(addr.str()) or { panic(err) }
	mut srv_a := listener.accept() or { panic(err) }
	amap := (infra.decode_json_object('{"model":"test-model","max_tokens":32,"stream":true,"tool_choice":{"type":"none"},"response_format":{"type":"json_schema","json_schema":{"name":"s","schema":{"type":"object"}}},"messages":[{"role":"user","content":"hi"}]}') or {
		panic(err)
	})
	anthropic.stream_anthropic_messages_map(mut actx, amap, mut srv_a)
	srv_a.close() or {}
	mut anth_sse := []u8{}
	mut abuf := []u8{len: 4096}
	for {
		n := cli_a.read(mut abuf) or { break }
		if n <= 0 {
			break
		}
		anth_sse << abuf[..n]
	}
	cli_a.close() or {}
	anth_wire := anth_sse.bytestr()
	assert anth_wire.contains('"type":"thinking_delta"') && anth_wire.contains('"type":"signature_delta"')
	assert anth_wire.contains('"type":"text_delta"') && !anth_wire.contains('secret') && !anth_wire.contains('<tool_call>')
	assert !anth_wire.contains('"type":"error"'), 'schema_capture should see stripped JSON: ${anth_wire}'

	mut octx := openai.OpenAiProtocolState{
		cfg_store:                          &cs_s
		cognition_ops:                      actx.cognition_ops
		canonicalize_chat_history_fn:       fn (msgs []tokenizer.ChatMessage, s string) ([]tokenizer.ChatMessage, string) {
			return msgs, s
		}
		canonicalize_tools_fn:              actx.canonicalize_tools_fn
		apply_auto_truncation_if_needed_fn: fn (_ map[string]json2.Any, _ int, mut _ []tokenizer.ChatMessage, _ []tokenizer.ChatTool, _ bool, _ bool, _ string, prompt string) !string {
			return prompt
		}
		apply_output_security_guards_fn:    fn (_ map[string]json2.Any, _ string, _ string, text string, _ []contracts.ParsedToolCall, _ string) (string, infra.ServerGuardResult) {
			return text, infra.ServerGuardResult{ audit_passed: true }
		}
		resolve_loop_decision_fn:           actx.resolve_loop_decision_fn
		parse_request_budget_extras_fn:     fn (_ map[string]json2.Any, _ map[int]f32, want_lp bool, top_lp int) !infra.RequestForwardExtras {
			return infra.RequestForwardExtras{
				want_logprobs: want_lp
				top_logprobs:  top_lp
			}
		}
	}
	// Non-stream /v1/responses strips resp_lps under tool_choice:"none".
	raw_r := 'Hi <tool_call>{"a":1}</tool_call> Bye'.bytes()
	mut resp_lps := []infra.TokenLogprob{cap: raw_r.len}
	for b in raw_r {
		resp_lps << infra.TokenLogprob{
			token_id: u32(b) + 1
			logprob:  f32(-0.2)
		}
	}
	octx.run_scheduled_request_with_cache_fn = fn [resp_lps] (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []infra.TokenLogprob, string, int) {
		return [contracts.StreamDelta{ content: 'Hi <tool_call>{"a":1}</tool_call> Bye' }], 4, resp_lps.len, 0, 0, 'stop', -1, resp_lps, '', 0
	}
	rr_lp := openai.handle_responses(mut octx, cov_post('/v1/responses', '{"model":"test-model","input":"hi","logprobs":true,"tool_choice":"none"}'))
	assert rr_lp.status_code == 200, 'rr_lp status=${rr_lp.status_code}: ${rr_lp.body}'
	assert !rr_lp.body.contains('"token":"<"') && !rr_lp.body.contains('"token":"{"'), 'rr_lp leaked: ${rr_lp.body}'
	assert rr_lp.body.contains('"token":"H"') && rr_lp.body.contains('"token":"B"'), 'rr_lp missing prose lps: ${rr_lp.body}'

	// Streaming endpoints reject string logprobs and empty guided_json with HTTP 400.
	for bad_json in [
		'{"model":"test-model","stream":true,"prompt":"hi","messages":[{"role":"user","content":"hi"}],"input":"hi","logprobs":"3"}',
		'{"model":"test-model","stream":true,"prompt":"hi","messages":[{"role":"user","content":"hi"}],"input":"hi","guided_json":""}',
	] {
		bad_oai_map := infra.decode_json_object(bad_json) or { panic(err) }
		for kind in ['chat', 'cmpl', 'resp'] {
			mut cli_e := net.dial_tcp(addr.str()) or { panic(err) }
			mut srv_e := listener.accept() or { panic(err) }
			match kind {
				'chat' { openai.stream_chat_completions_map(mut octx, bad_oai_map, mut srv_e) }
				'cmpl' { openai.stream_completions_map(mut octx, bad_oai_map, mut srv_e) }
				else { openai.stream_responses_map(mut octx, bad_oai_map, mut srv_e) }
			}
			srv_e.close() or {}
			mut ebytes := []u8{}
			for {
				n := cli_e.read(mut abuf) or { break }
				if n <= 0 {
					break
				}
				ebytes << abuf[..n]
			}
			cli_e.close() or {}
			assert ebytes.bytestr().contains('400'), '${kind} stream expected 400 for ${bad_json}, got: ${ebytes.bytestr()}'
		}
	}
}
