// Scope: Structured JSONL logging, request-ID sanitization, and stream/tool error diagnostics.
// Targets: JSONL escaping, X-Request-Id echo rules, JEV schema ergonomics, and strict parameter errors.
// Invariants: valid escaped JSONL records and unsafe control characters stripped from echoed request IDs.
module integration

import cognition.policy
import config
import json2
import kv.core
import net.http
import os
import server.http as srv_http
import server.infra
import time

fn sl_new_handler() (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
	})
	mut pt := core.new_page_table(16, 256, true, true)
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		infer_fn: fn (prompt_tokens []u32, params policy.SamplerParams, loop_dec policy.LoopDecision) srv_http.InferenceResult {
			return srv_http.InferenceResult{
				chunks:            ['Yes']
				completion_tokens: 1
				finish_reason:     'stop'
			}
		}
	})
	return cs, h
}

fn sl_post(path string, body string, req_id string) http.Request {
	mut req := http.Request{
		method: .post
		url:    path
		data:   body
		header: http.new_header(key: .content_type, value: 'application/json')
	}
	if req_id.len > 0 {
		req.header.add_custom('X-Request-Id', req_id) or {}
	}
	return req
}

fn test_structured_jsonl_logger_format_and_escaping() {
	mut log_box := &infra.RequestIdStateBox{}
	line := infra.log_structured_event_with_box(log_box, &infra.StructuredLogEvent{
		level:      'info'
		event:      'http_request'
		request_id: 'req-abc-123'
		method:     'POST'
		path:       '/v1/chat/completions'
		status:     200
		latency_ms: 12.345
		stream:     false
		detail:     'quoted "msg"\nline2'
	})
	assert !line.contains('\n')
	decoded := json2.decode[json2.Any](line) or { panic('invalid JSONL: ${err} | ${line}') }
	m := decoded.as_map()
	assert m['level'] or { json2.Any('') }.str() == 'info'
	assert m['event'] or { json2.Any('') }.str() == 'http_request'
	assert m['request_id'] or { json2.Any('') }.str() == 'req-abc-123'
	assert m['path'] or { json2.Any('') }.str() == '/v1/chat/completions'
	assert m['status'] or { json2.Any(0) }.int() == 200
	assert m['detail'] or { json2.Any('') }.str() == 'quoted "msg"\nline2'
}

fn test_x_request_id_resolution_sanitization_and_echo() {
	// Sanitizes CRLF/unsafe chars and preserves clean caller X-Request-Id.
	cleaned := infra.sanitize_request_id('trace-99\r\nEvil: 1')
	assert !cleaned.contains('\r') && !cleaned.contains('\n')
	assert cleaned.starts_with('trace-99')
	req := sl_post('/v1/chat/completions', '{}', 'trace-99.abc:1')
	req_id_box := infra.new_request_id_state_box()
	assert infra.resolve_request_id(req_id_box, req) == 'trace-99.abc:1'

	// Generates unique IDs when absent.
	gen1 := infra.resolve_request_id(req_id_box, http.Request{})
	gen2 := infra.resolve_request_id(req_id_box, http.Request{})
	assert gen1.starts_with('req_')
	assert gen2.starts_with('req_')
	assert gen1 != gen2

	// Echoes X-Request-Id across all 4 OpenAI/Anthropic JSON endpoints.
	_, mut h := sl_new_handler()
	defer { h.close_resources() }
	endpoints := [
		['/v1/chat/completions', '{"model":"test-model","messages":[{"role":"user","content":"hi"}]}'],
		['/v1/completions', '{"model":"test-model","prompt":"hi"}'],
		['/v1/responses', '{"model":"test-model","input":"hi"}'],
		['/v1/messages', '{"model":"test-model","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}'],
	]
	for ep in endpoints {
		r_echo := h.handle(sl_post(ep[0], ep[1], 'cid-echo-42'))
		got_hdr := r_echo.header.get_custom('X-Request-Id') or { '' }
		assert got_hdr == 'cid-echo-42'

		r_gen := h.handle(sl_post(ep[0], ep[1], ''))
		gen_hdr := r_gen.header.get_custom('X-Request-Id') or { '' }
		assert gen_hdr.starts_with('req_')
	}

	// SSE headers helper echoes X-Request-Id cleanly.
	sse_hdr := infra.sse_headers_string_with_req_id('sse-trace-77')
	assert sse_hdr.contains('X-Request-Id: sse-trace-77\r\n')
	assert sse_hdr.ends_with('\r\n\r\n')
}

fn test_systemone_jev_schema_ergonomics_and_diagnostics() {
	_, mut h := sl_new_handler()
	defer { h.close_resources() }

	// 1. bool/boolean (case/whitespace-insensitive) -> noul, dict + list criteria,
	//    numeric score levels [1..5], and JSON object state.
	obj_payload := '{
		"state": {"ticket": 42, "status": "overdue"},
		"questions": {
			"q_bool": {
				"type": "  BOOLEAN ",
				"instructions": "Is the ticket overdue?",
				"criteria": ["status is overdue", "ticket > 0"]
			},
			"q_dict": {
				"type": "Bool",
				"instructions": "Is it urgent?",
				"criteria": {"true": "overdue", "false": "on time", "context": "SLA 24h"}
			},
			"q_score": {
				"type": "score",
				"instructions": "Rate severity",
				"levels": [1, 2, 3, 4, 5]
			},
			"q_choice": {
				"type": "choice",
				"instructions": "Pick bucket",
				"options": ["low", "high"]
			}
		}
	}'
	resp := h.handle(sl_post('/v1/systemone', obj_payload, 's1-req-1'))
	assert resp.status_code == 200
	assert (resp.header.get_custom('X-Request-Id') or { '' }) == 's1-req-1'
	decoded := json2.decode[json2.Any](resp.body) or { panic('invalid JSON: ${err}') }
	root := decoded.as_map()
	answers := (root['answers'] or { panic('missing answers') }).as_map()

	for qk in ['q_bool', 'q_dict', 'q_score', 'q_choice'] {
		ans := (answers[qk] or { panic('missing answer ${qk}') }).as_map()
		assert 'label_mass' in ans
		assert 'entropy' in ans
		assert 'argmax_is_label' in ans
		assert (ans['argmax_is_label'] or { json2.Any(false) }).bool() == true
		lm := (ans['label_mass'] or { json2.Any(0.0) }).f64()
		assert lm > 0.99 && lm <= 1.00001
	}
	q_bool_ans := (answers['q_bool'] or { panic('missing q_bool') }).as_map()
	assert (q_bool_ans['type'] or { json2.Any('') }).str() == 'noul'

	// 2. JSON array `state` is also accepted cleanly.
	arr_payload := '{"state":["event1","event2"],"questions":{"q1":{"type":"bool","instructions":"Any events?"}}}'
	resp_arr := h.handle(sl_post('/v1/systemone', arr_payload, 's1-req-2'))
	assert resp_arr.status_code == 200
	assert resp_arr.body.contains('"label_mass":')
	assert resp_arr.body.contains('"entropy":')
	assert resp_arr.body.contains('"argmax_is_label":true')

	// 3. Direct unit check of s1_diagnostics_json and apply_request_id_header.
	diag_str := infra.s1_diagnostics_json([0.5, 0.5], [f32(1.0), f32(1.0)])
	assert diag_str.contains('"label_mass":1.000000')
	assert diag_str.contains('"entropy":0.693147')
	assert diag_str.contains('"argmax_is_label":true')
	tagged := infra.apply_request_id_header(http.Response{ status_code: 200, body: '{}' }, 'req-direct-1')
	assert (tagged.header.get_custom('X-Request-Id') or { '' }) == 'req-direct-1'
}


fn test_stream_failure_and_tool_execution_logging_and_strict_params() {
	// 1. log_stream_failure: empty path is a safe no-op; valid path appends bounded JSONL.
	infra.log_stream_failure('', 'timeout', 'qwen', 1.25, 10, 'delta', 'hello')
	tmp_path := '/tmp/esv_test_stream_failure_${time.now().unix_milli()}.jsonl'
	defer {
		os.rm(tmp_path) or {}
	}
	long_preview := 'x'.repeat(400)
	infra.log_stream_failure(tmp_path, 'disconnect', 'qwen3', 2.5, 42, 'content_block_delta', long_preview)
	content := os.read_file(tmp_path) or { panic('expected log file') }
	assert content.contains('"event":"stream_failure"')
	assert content.contains('"kind":"disconnect"')
	assert content.contains('"chunk_count":42')
	assert content.contains('"last_chunk_len":400')
	assert !content.contains('last_chunk_preview')
	assert !content.contains('xxxx')
	assert content.len < 450

	// 2. log_tool_execution returns formatted JSONL line.
	tline := infra.log_tool_execution('req-1', 'conv-9', 'bash', true, 123)
	assert tline.contains('"event":"tool_execution"')
	assert tline.contains('"request_id":"req-1"')
	assert tline.contains('"conv_id":"conv-9"')
	assert tline.contains('"tool_name":"bash"')
	assert tline.contains('"ok":true')
	assert tline.contains('"elapsed_ms":123')

	// 3. Strict int parsing for min_tokens / n / best_of and typical_p coercion.
	mut req_map := map[string]json2.Any{}
	req_map['min_tokens'] = json2.Any(16)
	req_map['n'] = json2.Any(2)
	req_map['best_of'] = json2.Any(3)
	req_map['typical_p'] = json2.Any(0.75)
	extras := srv_http.parse_request_budget_extras_with_draft_confidence(req_map, map[int]f32{}, false, 0, '') or { panic(err) }
	assert extras.min_tokens == 16
	assert extras.n_branches == 2
	assert extras.best_of == 3
	sp := infra.parse_sampler_params(req_map)
	assert sp.top_p > 0.74 && sp.top_p < 0.76
}
