// Scope: Top-level HTTP API parsing, SSE formatting, System One modes, Decisions, Responses, and WebSocket.
// Targets: OpenAI chat/completions/decisions/responses, XML template integration, idempotency, and compaction.
// Invariants: accurate SSE framing, idempotent error handling, and valid CORS/public config payloads.
module integration

import cognition.grammar
import cognition.parser as cog_parser
import cognition.policy
import config
import io
import json2
import kv.core
import math
import net
import net.http
import os
import strings
import time
import server.http as srv_http
import server.infra
import server.protocols.openai

fn mock_api_infer(prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
	_ = prompt_tokens
	_ = params
	_ = loop_dec
	return srv_http.InferenceResult{
		chunks:            [
			'<think>plan</think>',
			'Hello world',
			'<tool_call>\n<function=ping>\n<parameter=host>\n127.0.0.1\n</parameter>\n</function>\n</tool_call>',
		]
		completion_tokens: 12
		accepted_draft:    6
		proposed_draft:    8
		finish_reason:     'stop'
	}
}

fn new_test_server_handler() (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut pt := core.new_page_table(16, 256, true, true)
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		api_key:  'api-secret'
		infer_fn: mock_api_infer
	})
	return cs, h
}

fn test_openai_chat_and_completions_parsing() {
	_, mut h := new_test_server_handler()
	auth := http.new_header(key: .authorization, value: 'Bearer api-secret')

	// Non-stream /v1/chat/completions with multipart content, n=2, and json_object.
	r_chat := h.handle(http.Request{
		method: .post
		url:    '/v1/chat/completions'
		header: auth
		data:   '{"model":"qwen4","n":2,"temperature":0.5,"repetition_penalty":1.0,"response_format":{"type":"json_object"},"messages":[{"role":"user","content":[{"type":"text","text":"ping"}]}]}'
	})
	assert r_chat.status_code == 200
	chat_obj := (json2.decode[json2.Any](r_chat.body) or { panic('bad chat JSON: ${r_chat.body}') }).as_map()
	assert chat_obj['object']!.str() == 'chat.completion'
	choices := chat_obj['choices']!.as_array()
	assert choices.len == 2
	msg0 := choices[0].as_map()['message']!.as_map()
	assert msg0['content']!.str() == 'Hello world'
	assert msg0['reasoning_content']!.str() == 'plan'
	assert msg0['tool_calls']!.as_array().len == 1
	usage := chat_obj['usage']!.as_map()
	assert usage['prompt_tokens']!.int() > 0
	assert usage['completion_tokens']!.int() == 24

	// Non-stream /v1/completions.
	r_cmpl := h.handle(http.Request{
		method: .post
		url:    '/v1/completions'
		header: auth
		data:   '{"model":"qwen4","prompt":"hi","max_tokens":16}'
	})
	assert r_cmpl.status_code == 200
	cmpl_obj := (json2.decode[json2.Any](r_cmpl.body) or { panic('bad cmpl JSON: ${r_cmpl.body}') }).as_map()
	assert cmpl_obj['object']!.str() == 'text_completion'
	assert cmpl_obj['choices']!.as_array().len == 1

	// Validation errors: malformed JSON, out-of-range n, unsupported response_format.
	r_bad_json := h.handle(http.Request{ method: .post, url: '/v1/chat/completions', header: auth, data: '{bad' })
	assert r_bad_json.status_code == 400 && r_bad_json.body.contains('invalid_json')

	r_bad_n := h.handle(http.Request{ method: .post, url: '/v1/chat/completions', header: auth, data: '{"n":99,"messages":[]}' })
	assert r_bad_n.status_code == 400 && r_bad_n.body.contains('invalid_n')

	r_bad_rf := h.handle(http.Request{ method: .post, url: '/v1/chat/completions', header: auth, data: '{"response_format":{"type":"xml"},"messages":[]}' })
	assert r_bad_rf.status_code == 400 && r_bad_rf.body.contains('unsupported_feature')
}

fn test_openai_sse_chunk_formatting() {
	_, mut h := new_test_server_handler()
	auth := http.new_header(key: .authorization, value: 'Bearer api-secret')

	r_sse := h.handle(http.Request{
		method: .post
		url:    '/v1/chat/completions'
		header: auth
		data:   '{"model":"qwen4","stream":true,"messages":[{"role":"user","content":"hi"}]}'
	})
	assert r_sse.status_code == 200
	ct := r_sse.header.get(.content_type) or { '' }
	assert ct.contains('text/event-stream')
	assert r_sse.body.contains('"object":"chat.completion.chunk"')
	assert r_sse.body.contains('"reasoning_content":"plan"')
	assert r_sse.body.contains('"content":"Hello world"')
	assert r_sse.body.contains('"tool_calls":[')
	assert r_sse.body.contains('"finish_reason":"tool_calls"')
	assert r_sse.body.ends_with('data: [DONE]\n\n')

	r_cmpl_sse := h.handle(http.Request{
		method: .post
		url:    '/v1/completions'
		header: auth
		data:   '{"model":"qwen4","stream":true,"prompt":"hi"}'
	})
	assert r_cmpl_sse.status_code == 200
	assert r_cmpl_sse.body.contains('"object":"text_completion"')
	assert r_cmpl_sse.body.ends_with('data: [DONE]\n\n')
}

fn test_admin_benchmark_telemetry_json() {
	mut cs, mut h := new_test_server_handler()
	auth := http.new_header(key: .authorization, value: 'Bearer api-secret')
	_ = cs.set_knob('profile_stages', 'true') or { panic('set_knob failed: ${err}') }

	// Run one request so request/token counters advance.
	_ = h.handle(http.Request{
		method: .post
		url:    '/v1/completions'
		header: auth
		data:   '{"prompt":"bench","max_tokens":8}'
	})

	r_bench := h.handle(http.Request{
		method: .get
		url:    '/admin/benchmark'
		header: auth
	})
	assert r_bench.status_code == 200
	bm := (json2.decode[json2.Any](r_bench.body) or { panic('bad benchmark JSON: ${r_bench.body}') }).as_map()
	assert bm['requests_total']!.int() >= 1
	assert bm['profile_stages']!.bool() == true
	assert bm['stage_profiling_enabled']!.bool() == true
	assert bm['ev_draft_enabled']!.bool() == true
	assert bm['total_kv_tokens']!.i64() > 0

	stages := bm['stages']!.as_map()
	for k in ['ple_ms', 'gr_mix_ms', 'gdn_proj_ms', 'gdn_recur_ms', 'qsa_proj_ms', 'qsa_attn_ms',
		'moe_route_ms', 'moe_experts_ms', 'shared_expert_ms', 'lm_head_sample_ms'] {
		assert k in stages, 'missing stage key ${k}'
	}

	r_post := h.handle(http.Request{ method: .post, url: '/admin/benchmark', header: auth, data: '{}' })
	assert r_post.status_code == 405 && r_post.body.contains('method_not_allowed')
}

fn test_xml_tool_call_and_response_template_integration() {
	tools_json := '[{"type":"function","function":{"name":"search","parameters":{"type":"object","properties":{"query":{"type":"string"},"mode":{"type":"string","const":"fast"}},"required":["query","mode"]}}}]'
	mut ctrl := grammar.new_dynamic_template_controller(grammar.parse_tools_to_templates(tools_json))
	mut out := '<tool_call>\n<function=search>'
	assert ctrl.on_text_emitted(out) == 'search'
	assert ctrl.active_syntax == .qwen_xml

	ff1 := ctrl.next_fast_forward_chunk()
	assert ff1 == '\n<parameter=query>\n'
	out += ff1

	val := 'vlang\n</parameter>'
	out += val
	ctrl.advance_after_model_token(val)

	ff2 := ctrl.next_fast_forward_chunk()
	assert ff2 == '\n<parameter=mode>\nfast\n</parameter>\n</function>\n</tool_call>'
	out += ff2
	assert ctrl.complete

	mut parser := cog_parser.StreamParser{}
	deltas := parser.feed(out)
	mut matched := false
	for d in deltas {
		if tc := d.tool_call {
			matched = true
			assert tc.name == 'search'
			assert tc.args['query'] == 'vlang'
			assert tc.args['mode'] == 'fast'
		}
	}
	assert matched
}

fn mock_extraction_infer(prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
	_ = prompt_tokens
	_ = params
	_ = loop_dec
	return srv_http.InferenceResult{
		chunks:            ['{"company":"Acme Corp","revenue":123.4567}']
		completion_tokens: 14
		finish_reason:     'stop'
	}
}

fn s1_json_headers(api_key string, idem_key string) http.Header {
	mut hdr := http.new_header(key: .authorization, value: 'Bearer ${api_key}')
	hdr.set(.content_type, 'application/json')
	if idem_key.len > 0 {
		hdr.set_custom('Idempotency-Key', idem_key) or {}
	}
	return hdr
}

fn test_validate_system_one_json() {
	// Valid JSON passes
	openai.validate_system_one_json('{"state":"hello","questions":{"q1":{"type":"noul","instructions":"ok?"}}}') or {
		panic('valid JSON rejected: ${err}')
	}

	// Duplicate keys rejected
	mut dup_failed := false
	openai.validate_system_one_json('{"a":1,"a":2}') or { dup_failed = true }
	assert dup_failed, 'duplicate key should be rejected'

	// Escaped duplicate keys (\u0061 == "a") rejected
	mut esc_dup_failed := false
	openai.validate_system_one_json('{"a":1,"\\u0061":2}') or { esc_dup_failed = true }
	assert esc_dup_failed, 'escaped duplicate key should be rejected'

	// Nesting depth > 32 rejected
	deep := strings.repeat(`[`, 33) + '1' + strings.repeat(`]`, 33)
	mut depth_failed := false
	openai.validate_system_one_json(deep) or { depth_failed = true }
	assert depth_failed, 'depth > 32 should be rejected'

	// Depth == 32 allowed
	ok_depth := strings.repeat(`[`, 32) + '1' + strings.repeat(`]`, 32)
	openai.validate_system_one_json(ok_depth) or {
		panic('depth 32 should be allowed: ${err}')
	}

	// Non-finite numbers rejected
	mut nan_failed := false
	openai.validate_system_one_json('{"x":NaN}') or { nan_failed = true }
	assert nan_failed, 'NaN should be rejected'
	mut inf_failed := false
	openai.validate_system_one_json('{"x":1e309}') or { inf_failed = true }
	assert inf_failed, 'overflow Infinity should be rejected'
}

fn test_system_one_decision_mode_and_headers() {
	_, mut h := new_test_server_handler()
	hdr := s1_json_headers('api-secret', '')

	payload := '{"state":"Customer asks for a refund after 2 days.","questions":{"route":{"type":"choice","instructions":"Pick queue","options":{"billing":"Refunds and invoices","support":"General help","sales":"New orders"}},"urgency":{"type":"score","instructions":"Rate urgency","levels":["low","medium","high"]},"is_refund":{"type":"noul","instructions":"Is this a refund request?","criteria":{"true":"Mentions refund","false":"No refund"}}}}'
	r := h.handle(http.Request{
		method: .post
		url:    '/v1/systemone'
		header: hdr
		data:   payload
	})
	assert r.status_code == 200, 'expected 200, got ${r.status_code}: ${r.body}'
	req_id := r.header.get_custom('X-Request-Id') or { '' }
	assert req_id.starts_with('s1_')
	assert (r.header.get_custom('X-System-One-Credits') or { '' }) == '0'
	assert (r.header.get(.cache_control) or { '' }) == 'no-store'
	assert (r.header.get_custom('X-RateLimit-Limit') or { '' }) == '6000'
	assert (r.header.get_custom('X-ESV-Max-Context-Tokens') or { '' }).int() > 0
	assert (r.header.get_custom('X-ESV-Reserved-Pages') or { '' }).int() > 0

	obj := (json2.decode[json2.Any](r.body) or { panic('bad JSON: ${r.body}') }).as_map()
	usage := obj['usage']!.as_map()
	assert usage['input_tokens']!.int() > 0
	assert usage['output_tokens']!.int() == 0

	answers := obj['answers']!.as_map()
	// choice check
	c_ans := answers['route']!.as_map()
	assert c_ans['type']!.str() == 'choice'
	assert 'choice' in c_ans && 'confidence' in c_ans
	c_probs := c_ans['probabilities']!.as_map()
	assert c_probs.len == 3
	mut c_sum := 0.0
	for _, v in c_probs {
		c_sum += v.f64()
	}
	assert math.abs(c_sum - 1.0) < 0.01

	// score check
	s_ans := answers['urgency']!.as_map()
	assert s_ans['type']!.str() == 'score'
	assert 'score' in s_ans && 'confidence' in s_ans && 'legend' in s_ans
	s_legend := s_ans['legend']!.as_map()
	assert s_legend['0']!.str() == 'low'
	assert s_legend['2']!.str() == 'high'
	s_probs := s_ans['probabilities']!.as_map()
	mut s_sum := 0.0
	for _, v in s_probs {
		s_sum += v.f64()
	}
	assert math.abs(s_sum - 1.0) < 0.01

	// noul check (no confidence field per spec)
	n_ans := answers['is_refund']!.as_map()
	assert n_ans['type']!.str() == 'noul'
	n_val := n_ans['noul']!.f64()
	assert n_val >= 0.0 && n_val <= 1.0
	assert 'confidence' !in n_ans
}

fn test_system_one_extraction_mode_clairic() {
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut pt := core.new_page_table(16, 256, true, true)
	mut h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		api_key:  'api-secret'
		infer_fn: mock_extraction_infer
	})
	hdr := s1_json_headers('api-secret', '')
	payload := '{"model":"clairic","state":"Acme Corp reported revenue of 123.4567M.","fields":{"company":{"type":"text","description":"Company name"},"revenue":{"type":"number","decimals":2,"description":"Revenue"}}}'
	r := h.handle(http.Request{
		method: .post
		url:    '/v1/systemone'
		header: hdr
		data:   payload
	})
	assert r.status_code == 200, 'expected 200, got ${r.status_code}: ${r.body}'
	obj := (json2.decode[json2.Any](r.body) or { panic('bad JSON: ${r.body}') }).as_map()
	assert obj['model']!.str() == 'clairic'
	flds := obj['fields']!.as_map()
	assert flds['company']!.str() == 'Acme Corp'
	assert math.abs(flds['revenue']!.f64() - 123.46) < 0.001
	usage := obj['usage']!.as_map()
	assert usage['input_tokens']!.int() > 0
	assert usage['output_tokens']!.int() > 0
}

fn test_system_one_idempotency_and_errors() {
	_, mut h := new_test_server_handler()
	body1 := '{"state":"Order #42","questions":{"q1":{"type":"noul","instructions":"Valid order?"}}}'
	body2 := '{"state":"Order #99","questions":{"q1":{"type":"noul","instructions":"Valid order?"}}}'

	// 1. First request with Idempotency-Key
	r1 := h.handle(http.Request{
		method: .post
		url:    '/v1/systemone'
		header: s1_json_headers('api-secret', 'idem-key-001')
		data:   body1
	})
	assert r1.status_code == 200
	orig_id := r1.header.get_custom('X-Request-Id') or { '' }
	assert orig_id.starts_with('s1_')

	// 2. Replay with same key & body
	r2 := h.handle(http.Request{
		method: .post
		url:    '/v1/systemone'
		header: s1_json_headers('api-secret', 'idem-key-001')
		data:   body1
	})
	assert r2.status_code == 200
	assert (r2.header.get_custom('X-Idempotency-Replayed') or { '' }) == 'true'
	assert (r2.header.get_custom('X-System-One-Credits') or { '' }) == '0'
	assert (r2.header.get_custom('X-Request-Id') or { '' }) == orig_id
	assert r2.body == r1.body

	// 3. Conflict: same key, different body -> 409 idempotency_conflict
	r_conf := h.handle(http.Request{
		method: .post
		url:    '/v1/systemone'
		header: s1_json_headers('api-secret', 'idem-key-001')
		data:   body2
	})
	assert r_conf.status_code == 409
	assert (r_conf.header.get_custom('X-System-One-Error-Code') or { '' }) == 'idempotency_conflict'

	// 4. Invalid idempotency key (> 128 chars) -> 422 invalid_idempotency_key
	r_bad_ik := h.handle(http.Request{
		method: .post
		url:    '/v1/systemone'
		header: s1_json_headers('api-secret', strings.repeat(`k`, 129))
		data:   body1
	})
	assert r_bad_ik.status_code == 422
	assert (r_bad_ik.header.get_custom('X-System-One-Error-Code') or { '' }) == 'invalid_idempotency_key'

	// 5. 415 unsupported_media_type
	mut no_ct := http.new_header(key: .authorization, value: 'Bearer api-secret')
	r_415 := h.handle(http.Request{
		method: .post
		url:    '/v1/systemone'
		header: no_ct
		data:   body1
	})
	assert r_415.status_code == 415
	assert (r_415.header.get_custom('X-System-One-Error-Code') or { '' }) == 'unsupported_media_type'

	// 6. 413 request_too_large (> 65536 bytes)
	huge := '{"state":"' + strings.repeat(`a`, 66000) + '","questions":{"q1":{"type":"noul","instructions":"ok?"}}}'
	r_413 := h.handle(http.Request{
		method: .post
		url:    '/v1/systemone'
		header: s1_json_headers('api-secret', '')
		data:   huge
	})
	assert r_413.status_code == 413
	assert (r_413.header.get_custom('X-System-One-Error-Code') or { '' }) == 'request_too_large'

	// 7. 422 duplicate key
	r_dup := h.handle(http.Request{
		method: .post
		url:    '/v1/systemone'
		header: s1_json_headers('api-secret', '')
		data:   '{"state":"x","state":"y","questions":{"q1":{"type":"noul","instructions":"ok?"}}}'
	})
	assert r_dup.status_code == 422
	assert (r_dup.header.get_custom('X-System-One-Error-Code') or { '' }) == 'invalid_request'

	// 8. 422 unsupported_model
	r_mod := h.handle(http.Request{
		method: .post
		url:    '/v1/systemone'
		header: s1_json_headers('api-secret', '')
		data:   '{"model":"nonexistent-model","state":"x","questions":{"q1":{"type":"noul","instructions":"ok?"}}}'
	})
	assert r_mod.status_code == 422
	assert (r_mod.header.get_custom('X-System-One-Error-Code') or { '' }) == 'unsupported_model'

	// 9. 422 non-empty images
	r_img := h.handle(http.Request{
		method: .post
		url:    '/v1/systemone'
		header: s1_json_headers('api-secret', '')
		data:   '{"state":"x","images":["https://example.com/a.png"],"questions":{"q1":{"type":"noul","instructions":"ok?"}}}'
	})
	assert r_img.status_code == 422
	assert (r_img.header.get_custom('X-System-One-Error-Code') or { '' }) == 'invalid_request'

	// 10. 422 invalid question ID
	r_qid := h.handle(http.Request{
		method: .post
		url:    '/v1/systemone'
		header: s1_json_headers('api-secret', '')
		data:   '{"state":"x","questions":{"bad id!":{"type":"noul","instructions":"ok?"}}}'
	})
	assert r_qid.status_code == 422
	assert (r_qid.header.get_custom('X-System-One-Error-Code') or { '' }) == 'invalid_request'
}

fn test_system_one_cors_models_and_public_config() {
	_, mut h := new_test_server_handler()
	auth := http.new_header(key: .authorization, value: 'Bearer api-secret')

	// OPTIONS /v1/systemone -> 204 unauthenticated with fail-closed default-deny CORS (no wildcard '*')
	os.unsetenv('ESV_CORS_ORIGIN')
	defer {
		os.unsetenv('ESV_CORS_ORIGIN')
	}
	r_opt := h.handle(http.Request{
		method: .options
		url:    '/v1/systemone'
	})
	assert r_opt.status_code == 204
	assert !r_opt.header.contains(.access_control_allow_origin)
	assert (r_opt.header.get(.access_control_allow_headers) or { '' }).contains('Idempotency-Key')
	assert (r_opt.header.get_custom('Access-Control-Expose-Headers') or { '' }).contains('X-System-One-Credits')

	// Wildcard ESV_CORS_ORIGIN='*' is rejected; explicit configured origin is reflected.
	os.setenv('ESV_CORS_ORIGIN', '*', true)
	r_opt_wc := h.handle(http.Request{
		method: .options
		url:    '/v1/systemone'
		header: http.new_header(key: .origin, value: 'https://app.example.com')
	})
	assert r_opt_wc.status_code == 204
	assert !r_opt_wc.header.contains(.access_control_allow_origin)

	os.setenv('ESV_CORS_ORIGIN', 'https://app.example.com', true)
	r_opt_allow := h.handle(http.Request{
		method: .options
		url:    '/v1/systemone'
		header: http.new_header(key: .origin, value: 'https://app.example.com')
	})
	assert r_opt_allow.status_code == 204
	assert (r_opt_allow.header.get(.access_control_allow_origin) or { '' }) == 'https://app.example.com'
	assert (r_opt_allow.header.get(.vary) or { '' }) == 'Origin'
	r_opt_deny := h.handle(http.Request{
		method: .options
		url:    '/v1/systemone'
		header: http.new_header(key: .origin, value: 'https://evil.example.com')
	})
	assert r_opt_deny.status_code == 204
	assert !r_opt_deny.header.contains(.access_control_allow_origin)
	os.unsetenv('ESV_CORS_ORIGIN')

	// GET /v1/models -> includes both OpenAI `data` and System One `models`
	r_models := h.handle(http.Request{
		method: .get
		url:    '/v1/models'
		header: auth
	})
	assert r_models.status_code == 200
	m_obj := (json2.decode[json2.Any](r_models.body) or { panic('bad models JSON: ${r_models.body}') }).as_map()
	assert m_obj['data']!.as_array().len >= 1
	assert m_obj['models']!.as_array().len >= 2

	// GET /api/system-one/config -> requires auth when api_key is configured
	r_cfg_unauth := h.handle(http.Request{
		method: .get
		url:    '/api/system-one/config'
	})
	assert r_cfg_unauth.status_code == 401
	r_cfg := h.handle(http.Request{
		method: .get
		url:    '/api/system-one/config'
		header: auth
	})
	assert r_cfg.status_code == 200
	cfg_obj := (json2.decode[json2.Any](r_cfg.body) or { panic('bad config JSON: ${r_cfg.body}') }).as_map()
	assert cfg_obj['contract']!.str() == 'typesafe-2026-09-18'
	assert cfg_obj['ready']!.bool() == true
	assert cfg_obj['models']!.as_array().len >= 2
	assert 'limits' in cfg_obj && 'concurrency' in cfg_obj
}

fn test_openai_decisions_api() {
	_, mut h := new_test_server_handler()
	auth := http.new_header(key: .authorization, value: 'Bearer api-secret')

	// Full OpenAI Decisions API request: model alias gpt-6-luna, conversation + input_json + function_call/output,
	// and predicate + choice (object & string shorthand) + score (object levels) in one call.
	payload := '{"model":"gpt-6-luna","input":[{"role":"developer","content":"Classify support tickets accurately."},{"role":"user","content":[{"type":"input_text","text":"I was charged twice for order 8821."},{"type":"input_json","data":{"order_id":8821,"amount":49.99}}]},{"type":"function_call","call_id":"call_1","name":"lookup_order","arguments":"{\\"order_id\\":8821}"},{"type":"function_call_output","call_id":"call_1","output":"{\\"duplicate_charge\\":true}"}],"questions":[{"type":"predicate","name":"is_duplicate","instructions":"Did the customer experience a duplicate charge?"},{"type":"choice","name":"queue_obj","instructions":[{"type":"input_text","text":"Route to the best queue."}],"choices":[{"value":"billing","description":"Refunds and duplicate charges"},{"value":"support","description":"General technical help"},{"value":42,"description":"Escalation tier"}]},{"type":"choice","name":"queue_str","instructions":"Pick shorthand queue.","choices":["billing","support"]},{"type":"score","name":"urgency","instructions":"Rate urgency.","levels":[{"label":"low","description":"Can wait"},{"label":"medium","description":"Normal SLA"},{"label":"high","description":"Immediate action"}]}]}'

	r := h.handle(http.Request{
		method: .post
		url:    '/v1/decisions'
		header: auth
		data:   payload
	})
	assert r.status_code == 200, 'expected 200, got ${r.status_code}: ${r.body}'
	assert (r.header.get_custom('X-ESV-Max-Context-Tokens') or { '' }).int() > 0
	assert (r.header.get_custom('X-ESV-Reserved-Pages') or { '' }).int() > 0

	obj := (json2.decode[json2.Any](r.body) or { panic('bad decisions JSON: ${r.body}') }).as_map()
	assert obj['id']!.str().starts_with('dec_')
	assert obj['object']!.str() == 'decision'
	assert obj['model']!.str() == 'engine-synthesis'

	usage := obj['usage']!.as_map()
	assert usage['input_tokens']!.int() > 0
	assert usage['output_tokens']!.int() == 0
	assert usage['total_tokens']!.int() == usage['input_tokens']!.int()
	in_det := usage['input_tokens_details']!.as_map()
	assert in_det['cache_write_tokens']!.int() >= 0
	assert in_det['cached_tokens']!.int() >= 0
	out_det := usage['output_tokens_details']!.as_map()
	assert out_det['reasoning_tokens']!.int() == 0

	answers := obj['answers']!.as_array()
	assert answers.len == 4

	// 0: predicate
	a0 := answers[0].as_map()
	assert a0['type']!.str() == 'predicate'
	assert a0['name']!.str() == 'is_duplicate'
	p0 := a0['probability']!.f64()
	assert p0 >= 0.0 && p0 <= 1.0

	// 1: choice (object choices)
	a1 := answers[1].as_map()
	assert a1['type']!.str() == 'choice'
	assert a1['name']!.str() == 'queue_obj'
	assert 'choice' in a1 && 'confidence' in a1
	p1_arr := a1['probabilities']!.as_array()
	assert p1_arr.len == 3
	mut p1_sum := 0.0
	for item in p1_arr {
		pm := item.as_map()
		assert 'value' in pm && 'probability' in pm
		p1_sum += pm['probability']!.f64()
	}
	assert math.abs(p1_sum - 1.0) < 0.01

	// 2: choice (string shorthand)
	a2 := answers[2].as_map()
	assert a2['type']!.str() == 'choice'
	assert a2['name']!.str() == 'queue_str'
	p2_arr := a2['probabilities']!.as_array()
	assert p2_arr.len == 2

	// 3: score (object levels -> probabilities[] with {value, label, probability})
	a3 := answers[3].as_map()
	assert a3['type']!.str() == 'score'
	assert a3['name']!.str() == 'urgency'
	assert 'score' in a3 && 'confidence' in a3
	p3_arr := a3['probabilities']!.as_array()
	assert p3_arr.len == 3
	mut p3_sum := 0.0
	for idx, item in p3_arr {
		pm := item.as_map()
		assert pm['value']!.int() == idx
		assert pm['label']!.str().len > 0
		p3_sum += pm['probability']!.f64()
	}
	assert p3_arr[0].as_map()['label']!.str() == 'low'
	assert p3_arr[2].as_map()['label']!.str() == 'high'
	assert math.abs(p3_sum - 1.0) < 0.01

	// Error cases: input_image -> 400
	r_img := h.handle(http.Request{
		method: .post
		url:    '/v1/decisions'
		header: auth
		data:   '{"model":"gpt-6-luna","input":[{"role":"user","content":[{"type":"input_image","image_url":"https://example.com/x.png"}]}],"questions":[{"type":"predicate","instructions":"Has image?"}]}'
	})
	assert r_img.status_code == 400 && r_img.body.contains('image inputs are not supported')

	// Empty questions -> 400
	r_empty_q := h.handle(http.Request{
		method: .post
		url:    '/v1/decisions'
		header: auth
		data:   '{"model":"gpt-6-luna","input":"hello","questions":[]}'
	})
	assert r_empty_q.status_code == 400 && r_empty_q.body.contains('invalid_request_error')

	// Invalid question type -> 400
	r_bad_type := h.handle(http.Request{
		method: .post
		url:    '/v1/decisions'
		header: auth
		data:   '{"model":"gpt-6-luna","input":"hello","questions":[{"type":"bogus","instructions":"ok?"}]}'
	})
	assert r_bad_type.status_code == 400 && r_bad_type.body.contains('invalid_request_error')

	// Unknown model -> 404 model_not_found
	r_unk_mod := h.handle(http.Request{
		method: .post
		url:    '/v1/decisions'
		header: auth
		data:   '{"model":"no-such-model-999","input":"hello","questions":[{"type":"predicate","instructions":"ok?"}]}'
	})
	assert r_unk_mod.status_code == 404 && r_unk_mod.body.contains('model_not_found')

	// Non-POST method -> 405
	r_get := h.handle(http.Request{
		method: .get
		url:    '/v1/decisions'
		header: auth
	})
	assert r_get.status_code == 405
}

fn mock_length_infer(prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
	_ = prompt_tokens
	_ = params
	_ = loop_dec
	return srv_http.InferenceResult{
		chunks:            ['partial output']
		completion_tokens: 4
		finish_reason:     'length'
	}
}

fn test_responses_streaming_and_state() {
	_, mut h := new_test_server_handler()
	auth := http.new_header(key: .authorization, value: 'Bearer api-secret')

	// 1. Streaming /v1/responses with reasoning + text + function_call + flat tools
	r_sse := h.handle(http.Request{
		method: .post
		url:    '/v1/responses'
		header: auth
		data:   '{"stream":true,"input":"ping host","instructions":"Be concise.","tools":[{"type":"function","name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}]}'
	})
	assert r_sse.status_code == 200, 'expected 200, got ${r_sse.status_code}: ${r_sse.body}'
	assert !r_sse.body.contains('data: [DONE]'), 'Responses SSE must not emit [DONE]'

	mut ev_names := []string{}
	mut seqs := []int{}
	mut completed_resp_id := ''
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
		ev_names << ev_name
		ev_obj := (json2.decode[json2.Any](data_line) or { panic('bad SSE JSON: ${data_line}') }).as_map()
		assert ev_obj['type']!.str() == ev_name
		sn := ev_obj['sequence_number']!.int()
		seqs << sn
		if ev_name == 'response.completed' {
			resp_obj := ev_obj['response']!.as_map()
			completed_resp_id = resp_obj['id']!.str()
			assert resp_obj['created_at']!.i64() > 0
			assert resp_obj['output_text']!.str() == 'Hello world'
			assert resp_obj['output']!.as_array().len == 3
		}
	}
	assert ev_names[0] == 'response.created'
	assert ev_names[1] == 'response.in_progress'
	assert 'response.reasoning_summary_text.delta' in ev_names
	assert 'response.reasoning_summary_text.done' in ev_names
	assert 'response.output_text.delta' in ev_names
	assert 'response.output_text.done' in ev_names
	assert 'response.function_call_arguments.delta' in ev_names
	assert 'response.function_call_arguments.done' in ev_names
	assert ev_names[ev_names.len - 1] == 'response.completed'
	for i, sn in seqs {
		assert sn == i, 'non-monotonic sequence_number at ${i}: got ${sn}'
	}
	assert completed_resp_id.starts_with('resp_')

	// 2. GET /v1/responses/:id returns stored response
	r_get := h.handle(http.Request{
		method: .get
		url:    '/v1/responses/${completed_resp_id}'
		header: auth
	})
	assert r_get.status_code == 200, 'GET stored response failed: ${r_get.status_code} ${r_get.body}'
	got_obj := (json2.decode[json2.Any](r_get.body) or { panic('bad GET JSON') }).as_map()
	assert got_obj['id']!.str() == completed_resp_id
	assert got_obj['created_at']!.i64() > 0
	assert got_obj['output_text']!.str() == 'Hello world'

	// 3. previous_response_id chaining (nested Chat Completions tool format + json_object)
	r_chain := h.handle(http.Request{
		method: .post
		url:    '/v1/responses'
		header: auth
		data:   '{"previous_response_id":${json2.encode(completed_resp_id)},"input":"follow up","tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object"}}}],"text":{"format":{"type":"json_object"}}}'
	})
	assert r_chain.status_code == 200, 'chained response failed: ${r_chain.status_code} ${r_chain.body}'
	chain_obj := (json2.decode[json2.Any](r_chain.body) or { panic('bad chain JSON') }).as_map()
	assert chain_obj['previous_response_id']!.str() == completed_resp_id
	assert chain_obj['created_at']!.i64() > 0
	assert chain_obj['usage']!.as_map()['input_tokens']!.int() > got_obj['usage']!.as_map()['input_tokens']!.int()

	// 4. store: false does not persist to global store (also exercises text.format json_schema)
	r_nostore_bad := h.handle(http.Request{
		method: .post
		url:    '/v1/responses'
		header: auth
		data:   '{"store":false,"input":"ephemeral","text":{"format":{"type":"json_schema","name":"out","schema":{"type":"object","properties":{"ok":{"type":"boolean"}}}}}}'
	})
	assert r_nostore_bad.status_code == 422
	mut cs_js := config.new_config_store(config.RuntimeConfig{})
	mut pt_js := core.new_page_table(16, 256, true, true)
	mut h_js := srv_http.new_handler(mut cs_js, mut pt_js, srv_http.ServerOptions{
		api_key:  'api-secret'
		infer_fn: fn (_prompt_tokens []u32, _params policy.SamplerParams, _loop_dec policy.LoopDecision) srv_http.InferenceResult {
			return srv_http.InferenceResult{
				chunks:            ['<think>plan</think>{"ok":true}']
				completion_tokens: 4
				finish_reason:     'stop'
			}
		}
	})
	r_nostore := h_js.handle(http.Request{
		method: .post
		url:    '/v1/responses'
		header: auth
		data:   '{"store":false,"input":"ephemeral","text":{"format":{"type":"json_schema","name":"out","schema":{"type":"object","properties":{"ok":{"type":"boolean"}}}}}}'
	})
	assert r_nostore.status_code == 200
	ns_id := (json2.decode[json2.Any](r_nostore.body) or { panic('bad nostore JSON') }).as_map()['id']!.str()
	r_get_ns := h_js.handle(http.Request{
		method: .get
		url:    '/v1/responses/${ns_id}'
		header: auth
	})
	assert r_get_ns.status_code == 404

	// 5. DELETE /v1/responses/:id removes it
	r_del := h.handle(http.Request{
		method: .delete
		url:    '/v1/responses/${completed_resp_id}'
		header: auth
	})
	assert r_del.status_code == 200 && r_del.body.contains('"deleted":true')
	r_get_gone := h.handle(http.Request{
		method: .get
		url:    '/v1/responses/${completed_resp_id}'
		header: auth
	})
	assert r_get_gone.status_code == 404

	// 6. Unknown previous_response_id -> 400 previous_response_not_found; background:true -> 400 unsupported_feature
	r_bad_prev := h.handle(http.Request{
		method: .post
		url:    '/v1/responses'
		header: auth
		data:   '{"previous_response_id":"resp_does_not_exist","input":"hi"}'
	})
	assert r_bad_prev.status_code == 400 && r_bad_prev.body.contains('previous_response_not_found')

	r_bg := h.handle(http.Request{
		method: .post
		url:    '/v1/responses'
		header: auth
		data:   '{"background":true,"input":"hi"}'
	})
	assert r_bg.status_code == 400 && r_bg.body.contains('unsupported_feature')

	// 7. Streaming response.incomplete on finish_reason == 'length'
	mut cs_len := config.new_config_store(config.RuntimeConfig{})
	mut pt_len := core.new_page_table(16, 256, true, true)
	mut h_len := srv_http.new_handler(mut cs_len, mut pt_len, srv_http.ServerOptions{
		api_key:  'api-secret'
		infer_fn: mock_length_infer
	})
	r_inc := h_len.handle(http.Request{
		method: .post
		url:    '/v1/responses'
		header: auth
		data:   '{"stream":true,"input":"cut off","max_output_tokens":4}'
	})
	assert r_inc.status_code == 200
	assert r_inc.body.contains('event: response.incomplete')
	assert r_inc.body.contains('"reason":"max_output_tokens"')
}

fn test_token_counting_and_compaction() {
	_, mut h := new_test_server_handler()
	auth := http.new_header(key: .authorization, value: 'Bearer api-secret')

	// 1. /v1/responses/input_tokens exact match with /v1/responses (string input)
	body1 := '{"input":"Hello token counter!"}'
	r_cnt1 := h.handle(http.Request{ method: .post, url: '/v1/responses/input_tokens', header: auth, data: body1 })
	assert r_cnt1.status_code == 200, 'count1 failed: ${r_cnt1.body}'
	assert (r_cnt1.header.get_custom('X-ESV-Max-Context-Tokens') or { '' }).int() > 0
	assert (r_cnt1.header.get_custom('X-ESV-Reserved-Pages') or { '' }).int() > 0
	cnt1_obj := (json2.decode[json2.Any](r_cnt1.body) or { panic('bad cnt1') }).as_map()
	assert cnt1_obj['object']!.str() == 'response.input_tokens'
	r_resp1 := h.handle(http.Request{ method: .post, url: '/v1/responses', header: auth, data: body1 })
	assert r_resp1.status_code == 200
	resp1_obj := (json2.decode[json2.Any](r_resp1.body) or { panic('bad resp1') }).as_map()
	assert cnt1_obj['input_tokens']!.int() == resp1_obj['usage']!.as_map()['input_tokens']!.int()
	resp1_id := resp1_obj['id']!.str()

	// 2. Multi-turn + instructions + tools + previous_response_id exact match
	body2 := '{"previous_response_id":${json2.encode(resp1_id)},"instructions":"Use tools carefully.","tools":[{"type":"function","name":"lookup","description":"Lookup key","parameters":{"type":"object","properties":{"k":{"type":"string"}}}}],"input":[{"role":"user","content":[{"type":"input_text","text":"Check key alpha"}]}]}'
	r_cnt2 := h.handle(http.Request{ method: .post, url: '/v1/responses/input_tokens', header: auth, data: body2 })
	assert r_cnt2.status_code == 200, 'count2 failed: ${r_cnt2.body}'
	cnt2 := (json2.decode[json2.Any](r_cnt2.body) or { panic('bad cnt2') }).as_map()['input_tokens']!.int()
	r_resp2 := h.handle(http.Request{ method: .post, url: '/v1/responses', header: auth, data: body2 })
	assert r_resp2.status_code == 200
	resp2_in := (json2.decode[json2.Any](r_resp2.body) or { panic('bad resp2') }).as_map()['usage']!.as_map()['input_tokens']!.int()
	assert cnt2 == resp2_in, 'input_tokens mismatch: count=${cnt2} vs response=${resp2_in}'

	// 3. Omitted input with previous_response_id allowed on /v1/responses/input_tokens
	r_cnt_omit := h.handle(http.Request{
		method: .post
		url:    '/v1/responses/input_tokens'
		header: auth
		data:   '{"previous_response_id":${json2.encode(resp1_id)}}'
	})
	assert r_cnt_omit.status_code == 200
	assert (json2.decode[json2.Any](r_cnt_omit.body) or { panic('bad omit') }).as_map()['input_tokens']!.int() > 0

	// 4. Anthropic /v1/messages/count_tokens exact match with /v1/messages
	anth_body := '{"system":"You are helpful.","thinking":{"type":"enabled","budget_tokens":128},"tools":[{"name":"calc","description":"Calculate","input_schema":{"type":"object","properties":{"x":{"type":"number"}}}}],"messages":[{"role":"user","content":"Compute 2+2"}]}'
	r_acnt := h.handle(http.Request{ method: .post, url: '/v1/messages/count_tokens', header: auth, data: anth_body })
	assert r_acnt.status_code == 200, 'anthropic count failed: ${r_acnt.body}'
	assert (r_acnt.header.get_custom('X-ESV-Max-Context-Tokens') or { '' }).int() > 0
	assert (r_acnt.header.get_custom('X-ESV-Reserved-Pages') or { '' }).int() > 0
	acnt := (json2.decode[json2.Any](r_acnt.body) or { panic('bad acnt') }).as_map()['input_tokens']!.int()
	r_amsg := h.handle(http.Request{ method: .post, url: '/v1/messages', header: auth, data: anth_body })
	assert r_amsg.status_code == 200
	amsg_in := (json2.decode[json2.Any](r_amsg.body) or { panic('bad amsg') }).as_map()['usage']!.as_map()['input_tokens']!.int()
	assert acnt == amsg_in, 'anthropic count_tokens mismatch: ${acnt} vs ${amsg_in}'

	// 5. Stateless compaction + round-trip back into input_tokens and responses
	r_cmp := h.handle(http.Request{
		method: .post
		url:    '/v1/responses/compact'
		header: auth
		data:   '{"previous_response_id":${json2.encode(resp1_id)},"input":"Summarize our chat"}'
	})
	assert r_cmp.status_code == 200, 'compact failed: ${r_cmp.status_code} ${r_cmp.body}'
	cmp_obj := (json2.decode[json2.Any](r_cmp.body) or { panic('bad compact JSON') }).as_map()
	assert cmp_obj['object']!.str() == 'response.compaction'
	cmp_out := cmp_obj['output']!.as_array()
	assert cmp_out.len == 1
	cmp_item := cmp_out[0].as_map()
	assert cmp_item['type']!.str() == 'compaction'
	enc := cmp_item['encrypted_content']!.str()
	assert enc.len > 0

	rt_body := '{"input":[{"type":"compaction","encrypted_content":${json2.encode(enc)}},{"role":"user","content":"Continue from summary"}]}'
	r_rt_cnt := h.handle(http.Request{ method: .post, url: '/v1/responses/input_tokens', header: auth, data: rt_body })
	assert r_rt_cnt.status_code == 200
	rt_cnt := (json2.decode[json2.Any](r_rt_cnt.body) or { panic('bad rt_cnt') }).as_map()['input_tokens']!.int()
	r_rt_resp := h.handle(http.Request{ method: .post, url: '/v1/responses', header: auth, data: rt_body })
	assert r_rt_resp.status_code == 200
	rt_in := (json2.decode[json2.Any](r_rt_resp.body) or { panic('bad rt_resp') }).as_map()['usage']!.as_map()['input_tokens']!.int()
	assert rt_cnt == rt_in
}

fn ws_test_write_masked(mut conn net.TcpConn, opcode u8, payload []u8) ! {
	mask := [u8(0x37), 0xfa, 0x21, 0x3d]
	mut frame := []u8{cap: 14 + payload.len}
	frame << u8(0x80) | (opcode & 0x0f)
	if payload.len < 126 {
		frame << u8(0x80) | u8(payload.len)
	} else {
		frame << u8(0x80 | 126)
		frame << u8((payload.len >> 8) & 0xff)
		frame << u8(payload.len & 0xff)
	}
	frame << mask
	for i, b in payload {
		frame << b ^ mask[i & 3]
	}
	conn.write(frame)!
}

fn ws_test_read_exact(mut reader io.BufferedReader, n int) ![]u8 {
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

fn ws_test_read_text(mut reader io.BufferedReader) !string {
	hdr := ws_test_read_exact(mut reader, 2)!
	mut plen := u64(hdr[1] & 0x7f)
	if plen == 126 {
		ext := ws_test_read_exact(mut reader, 2)!
		plen = (u64(ext[0]) << 8) | u64(ext[1])
	} else if plen == 127 {
		ext := ws_test_read_exact(mut reader, 8)!
		plen = (u64(ext[0]) << 56) | (u64(ext[1]) << 48) | (u64(ext[2]) << 40)
			| (u64(ext[3]) << 32) | (u64(ext[4]) << 24) | (u64(ext[5]) << 16)
			| (u64(ext[6]) << 8) | u64(ext[7])
	}
	payload := ws_test_read_exact(mut reader, int(plen))!
	return payload.bytestr()
}

fn test_openai_websocket_mode() {
	// 1. RFC 6455 Sec-WebSocket-Accept vector
	assert openai.ws_accept_key('dGhlIHNhbXBsZSBub25jZQ==') == 's3pPLMBiTxaQ9kYGzzhZRbK+xOo='

	// 2. Real loopback TCP WebSocket session
	_, mut h := new_test_server_handler()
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
	assert hdr_joined.contains('101 Switching Protocols'), 'expected 101, got: ${hdr_joined}'
	assert hdr_joined.contains('Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=')

	// Warmup with generate: false, store: false (stored in connection local_store only)
	ws_test_write_masked(mut cli, 0x01, '{"type":"response.create","stream_id":"warmup","generate":false,"store":false,"input":"Shared prefix context"}'.bytes()) or {
		panic('write warmup failed: ${err}')
	}
	mut warmup_id := ''
	mut warmup_evs := []string{}
	for {
		txt := ws_test_read_text(mut reader) or { panic('read warmup failed: ${err}') }
		obj := (json2.decode[json2.Any](txt) or { panic('bad ws json: ${txt}') }).as_map()
		assert obj['stream_id']!.str() == 'warmup'
		ev_t := obj['type']!.str()
		warmup_evs << ev_t
		if ev_t == 'response.completed' {
			resp_obj := obj['response']!.as_map()
			warmup_id = resp_obj['id']!.str()
			assert resp_obj['output']!.as_array().len == 0
			assert resp_obj['usage']!.as_map()['input_tokens']!.int() > 0
			break
		}
	}
	assert warmup_evs == ['response.created', 'response.in_progress', 'response.completed']
	assert warmup_id.starts_with('resp_')

	// Launch 4 multiplexed stream_id lanes concurrently, each forking from warmup_id
	lanes := ['lane-1', 'lane-2', 'lane-3', 'lane-4']
	for lane in lanes {
		msg := '{"type":"response.create","stream_id":${json2.encode(lane)},"previous_response_id":${json2.encode(warmup_id)},"input":"Query for ${lane}"}'
		ws_test_write_masked(mut cli, 0x01, msg.bytes()) or { panic('write lane failed: ${err}') }
	}
	mut done_lanes := map[string]bool{}
	for done_lanes.len < lanes.len {
		txt := ws_test_read_text(mut reader) or { panic('read lane ev failed: ${err}') }
		obj := (json2.decode[json2.Any](txt) or { panic('bad lane json: ${txt}') }).as_map()
		sid := obj['stream_id']!.str()
		assert sid in lanes, 'unexpected stream_id: ${sid}'
		if obj['type']!.str() == 'response.completed' {
			resp_obj := obj['response']!.as_map()
			assert resp_obj['previous_response_id']!.str() == warmup_id
			assert resp_obj['output_text']!.str() == 'Hello world'
			done_lanes[sid] = true
		}
	}
	assert done_lanes.len == 4

	// Invalid stream_id returns error event with code invalid_stream_id
	ws_test_write_masked(mut cli, 0x01, '{"type":"response.create","stream_id":"bad stream!","input":"hi"}'.bytes()) or {
		panic('write bad stream_id failed: ${err}')
	}
	err_txt := ws_test_read_text(mut reader) or { panic('read err failed: ${err}') }
	err_obj := (json2.decode[json2.Any](err_txt) or { panic('bad err json: ${err_txt}') }).as_map()
	assert err_obj['type']!.str() == 'error'
	assert err_obj['error']!.as_map()['code']!.str() == 'invalid_stream_id'

	// Clean WebSocket close handshake
	ws_test_write_masked(mut cli, 0x08, [u8(0x03), 0xe8]) or {}
	cli.close() or {}
	_ = <-srv_done
}

fn test_system_one_template_prefill_fold_and_ff_cache() {
	rf_json := '{"type":"json_schema","json_schema":{"name":"system_one_extraction","strict":true,"schema":{"type":"object","properties":{"invoice_number":{"type":["string","null"]},"total":{"type":["number","null"]}},"required":["invoice_number","total"],"additionalProperties":false}}}'
	tpls := grammar.parse_tools_to_templates(rf_json)
	mut tc := grammar.new_dynamic_template_controller(tpls)
	assert tc.activate('system_one_extraction')
	init_pfx := tc.next_fast_forward_chunk()
	assert init_pfx == '{"invoice_number":'
	assert tc.awaiting_value
	// Simulated model starts directly at the first value token (nullable string allows `null` or `"..."`)
	tc.advance_after_model_token('"INV-2291"')
	ff_next := tc.next_fast_forward_chunk()
	assert ff_next == ',"total":'
	tc.advance_after_model_token('1080.00}')
	assert tc.next_fast_forward_chunk() == ''
	assert tc.complete
}
