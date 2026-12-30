// Server API conformance: prompt logprobs, progress timings, encrypted
// reasoning, SSE keepalive, cancel pipe, discovery, lifecycle, observability.
module integration

import config
import contracts
import cuda
import encoding.base64
import json2
import math
import multimodal
import net
import net.http
import os
import time
import cognition.parser
import cognition.policy
import kv.core
import model.nemochonk
import model.qwen4
import model.qwen4.infra as q4infra
import server.admin
import server.http as srv_http
import server.infra
import server.protocols.anthropic
import server.protocols.openai
import scheduler
import server.security
import server.wire as srv_wire
import sys.telemetry
import tokenizer

// =========================================================================
// Shared helpers for api_endpoints_conformance_test.v
// =========================================================================

fn rlc_cov_tool_parser_hooks() infra.ToolParserHooks {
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

fn rlc_cov_new_handler(infer ?srv_http.InferenceHook) (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
	})
	mut pt := core.new_page_table(32, 256, true, true)
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		infer_fn:          infer
		tool_parser_hooks: rlc_cov_tool_parser_hooks()
	})
	return cs, h
}

fn rlc_cov_post(url string, body string) http.Request {
	mut hdr := http.new_header(key: .content_type, value: 'application/json')
	return http.Request{
		method: .post
		url:    url
		header: hdr
		data:   body
	}
}

fn rlc_cov_get(url string) http.Request {
	return http.Request{
		method: .get
		url:    url
		header: http.new_header()
	}
}

fn rlc_cov_p0_mock_infer(_p []u32, _params policy.SamplerParams, _ld policy.LoopDecision) srv_http.InferenceResult {
	return srv_http.InferenceResult{
		chunks:            ['hello ', 'world']
		completion_tokens: 2
		finish_reason:     'stop'
	}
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
	lps := srv_http.extract_chunked_prompt_logprobs(ids, 64, fn [mut obs_ptr] (chunk []u32, start_pos int) []f32 {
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
	_, mut h := rlc_cov_new_handler(rlc_cov_p0_mock_infer)
	h.infra_st.transport_cfg = infra.TransportConfig{
		...h.infra_st.transport_cfg
		prompt_lp_chunk_sz: 32
	}
	assert h.infra_st.prompt_logprobs_chunk_sz() == 32
	r_chat := h.handle(rlc_cov_post('/v1/chat/completions', '{"model":"qwen4-test","messages":[{"role":"user","content":"Hello chunked prompt logprobs"}],"prompt_logprobs":2}'))
	assert r_chat.status_code == 200
	chat_m := infra.decode_json_object(r_chat.body) or { panic('chat json: ${err}') }
	plp_arr := (chat_m['prompt_logprobs'] or { panic('missing prompt_logprobs') }).as_array()
	assert plp_arr.len > 5
	assert plp_arr[0] is json2.Null
	assert plp_arr[1] is map[string]json2.Any

	r_cmpl := h.handle(rlc_cov_post('/v1/completions', '{"model":"qwen4-test","prompt":"hello world","prompt_logprobs":1}'))
	assert r_cmpl.status_code == 200
	assert r_cmpl.body.contains('"prompt_logprobs":[null,')

	// 2b. Strict prompt_logprobs validation & streaming contract on /v1/completions and /v1/chat/completions (H512).
	for bad_plp in [
		'true',
		'false',
		'-5',
		'1.5',
		'"2"',
		'[]',
		'{}',
	] {
		r_bad := h.handle(rlc_cov_post('/v1/completions', '{"model":"qwen4-test","prompt":"hello","prompt_logprobs":${bad_plp}}'))
		assert r_bad.status_code == 400, 'expected 400 for /v1/completions prompt_logprobs=${bad_plp}, got ${r_bad.status_code}'
		assert r_bad.body.contains('invalid_prompt_logprobs'), 'missing invalid_prompt_logprobs for ${bad_plp}: ${r_bad.body}'
		r_chat_bad := h.handle(rlc_cov_post('/v1/chat/completions', '{"model":"qwen4-test","messages":[{"role":"user","content":"hello"}],"prompt_logprobs":${bad_plp}}'))
		assert r_chat_bad.status_code == 400, 'expected 400 for /v1/chat/completions prompt_logprobs=${bad_plp}, got ${r_chat_bad.status_code}'
		assert r_chat_bad.body.contains('invalid_prompt_logprobs'), 'missing invalid_prompt_logprobs for chat ${bad_plp}: ${r_chat_bad.body}'
	}
	r_stream_plp := h.handle(rlc_cov_post('/v1/completions', '{"model":"qwen4-test","prompt":"hello","stream":true,"prompt_logprobs":1}'))
	assert r_stream_plp.status_code == 400
	assert r_stream_plp.body.contains('invalid_prompt_logprobs')
	r_chat_stream_plp := h.handle(rlc_cov_post('/v1/chat/completions', '{"model":"qwen4-test","messages":[{"role":"user","content":"hello"}],"stream":true,"prompt_logprobs":1}'))
	assert r_chat_stream_plp.status_code == 400
	assert r_chat_stream_plp.body.contains('invalid_prompt_logprobs')

	// Live TCP streaming endpoints reject prompt_logprobs > 0 and invalid types with HTTP 400 (never silently drop).
	for tc in [
		['chat',
			'{"model":"qwen4-test","stream":true,"messages":[{"role":"user","content":"hi"}],"prompt_logprobs":1}'],
		['chat',
			'{"model":"qwen4-test","stream":true,"messages":[{"role":"user","content":"hi"}],"prompt_logprobs":true}'],
		['cmpl', '{"model":"qwen4-test","stream":true,"prompt":"hi","prompt_logprobs":1}'],
		['cmpl', '{"model":"qwen4-test","stream":true,"prompt":"hi","prompt_logprobs":-5}'],
	] {
		req_m := infra.decode_json_object(tc[1]) or { panic(err) }
		mut ln := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
		port := ln.addr() or { panic(err) }.port() or { panic(err) }
		mut cli := net.dial_tcp('127.0.0.1:${port}') or { panic(err) }
		cli.set_read_timeout(2 * time.second)
		mut srv := ln.accept() or { panic(err) }
		if tc[0] == 'chat' {
			openai.stream_chat_completions_map(mut h.openai_st, req_m, mut srv)
		} else {
			openai.stream_completions_map(mut h.openai_st, req_m, mut srv)
		}
		srv.close() or {}
		ln.close() or {}
		mut buf := []u8{len: 2048}
		nr := cli.read(mut buf) or { 0 }
		cli.close() or {}
		raw_resp := buf[..nr].bytestr()
		assert raw_resp.starts_with('HTTP/1.1 400'), 'expected HTTP 400 for ${tc[0]} ${tc[1]}, got: ${raw_resp}'
		assert raw_resp.contains('invalid_prompt_logprobs'), 'missing error code for ${tc[0]}: ${raw_resp}'
	}

	// 3. Adversarial edge cases: empty prompt_ids, negative prompt_logprobs rejected by validated parser
	//    (no contract documents clamping < 0; compat wrapper warns and returns 0 for unmigrated callers),
	//    huge value clamped to 20, NaN chunk sanitized.
	assert srv_http.extract_chunked_prompt_logprobs([]u32{}, 64, fn (c []u32, _ int) []f32 {
		return []f32{len: c.len}
	}).len == 0
	neg_m := infra.decode_json_object('{"prompt_logprobs":-5}') or { panic(err) }
	if _ := infra.parse_prompt_logprobs_opt_validated(neg_m) {
		assert false, 'expected parse_prompt_logprobs_opt_validated to reject -5'
	}
	assert srv_http.parse_prompt_logprobs_opt(neg_m) == 0
	huge_m := infra.decode_json_object('{"prompt_logprobs":999}') or { panic(err) }
	assert (infra.parse_prompt_logprobs_opt_validated(huge_m) or { panic(err) }) == 20
	assert srv_http.parse_prompt_logprobs_opt(huge_m) == 20
	h.infra_st.transport_cfg = infra.TransportConfig{
		...h.infra_st.transport_cfg
		prompt_lp_chunk_sz: 0
	}
	assert h.infra_st.prompt_logprobs_chunk_sz() == 128

	// 4. Negative-control (sabotage) proof: omitting prompt_logprobs MUST NOT emit the field
	r_no_plp := h.handle(rlc_cov_post('/v1/completions', '{"model":"qwen4-test","prompt":"hello world"}'))
	assert r_no_plp.status_code == 200
	assert !r_no_plp.body.contains('"prompt_logprobs"')
}

fn test_d1_08_return_progress_timings_and_health_capabilities() {
	// 1. Logic correctness: RequestTimings math invariants
	tm := srv_http.build_request_timings(100, 40, 20.0, 50, 100.0, 20.0, 120.0)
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
	_, mut h := rlc_cov_new_handler(rlc_cov_p0_mock_infer)
	r_prog := h.handle(rlc_cov_post('/v1/chat/completions', '{"model":"qwen4-test","stream":true,"return_progress":true,"messages":[{"role":"user","content":"progress test"}]}'))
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
	r_ns := h.handle(rlc_cov_post('/v1/chat/completions', '{"model":"qwen4-test","messages":[{"role":"user","content":"timings test"}]}'))
	assert r_ns.status_code == 200 && r_ns.body.contains('"timings":{"prompt_n":')

	// 3. /health capabilities array and live hardware resource snapshot
	r_health := h.handle(rlc_cov_get('/health'))
	assert r_health.status_code == 200
	assert r_health.body.contains('"capabilities":[')
	assert r_health.body.contains('"prompt_progress"')
	assert r_health.body.contains('"prompt_logprobs"')
	assert r_health.body.contains('"ollama_discovery"')
	assert r_health.body.contains('"loopcd_override"')
	health_m := infra.decode_json_object(r_health.body) or { panic('health json: ${err}') }
	hw_m := (health_m['hardware'] or { panic('missing hardware object in /health') }).as_map()
	assert (hw_m['host_ram_total_bytes'] or { panic('missing host_ram_total_bytes') }).i64() > 0
	assert (hw_m['bottleneck'] or { panic('missing bottleneck') }).str().len > 0
	for hw_key in ['host_ram_available_bytes', 'effective_available_bytes', 'allocatable_bytes',
		'reserve_headroom_bytes', 'inflight_reserved_bytes', 'pinned_live_bytes', 'cgroup_active',
		'cgroup_limit_bytes', 'gpu_vram_free_bytes', 'gpu_vram_total_bytes', 'disk_free_bytes',
		'host_ram_guard_denials_total'] {
		assert hw_key in hw_m, 'missing /health hardware field: ${hw_key}'
	}

	// 4. Adversarial edge cases: zero/negative durations never produce NaN/Inf
	tm_zero := srv_http.build_request_timings(0, 0, -5.0, 0, 0.0, -1.0, 0.0)
	tz_json := tm_zero.to_json()
	assert !tz_json.contains('NaN') && !tz_json.contains('Inf') && !tz_json.contains('inf')

	// 5. Negative-control (sabotage) proof: return_progress=false omits prompt_progress
	r_no_prog := h.handle(rlc_cov_post('/v1/chat/completions', '{"model":"qwen4-test","stream":true,"return_progress":false,"messages":[{"role":"user","content":"no progress"}]}'))
	assert r_no_prog.status_code == 200
	assert !r_no_prog.body.contains('"prompt_progress"')
}

fn test_d1_09_responses_encrypted_reasoning_namespace_and_custom_tools() {
	// 1. Logic correctness: reasoning.encrypted_content emission + HMAC verification + input replay
	_, mut h := rlc_cov_new_handler(fn (_p []u32, _s policy.SamplerParams, _l policy.LoopDecision) srv_http.InferenceResult {
		return srv_http.InferenceResult{
			chunks:            ['<think>secret chain of thought</think>Final answer.']
			completion_tokens: 8
			finish_reason:     'stop'
		}
	})
	r1 := h.handle(rlc_cov_post('/v1/responses', '{"model":"test-model","input":"Think deeply","include":["reasoning.encrypted_content"]}'))
	assert r1.status_code == 200
	m1 := infra.decode_json_object(r1.body) or { panic(err) }
	out1 := m1['output']!.as_array()
	mut enc_tok := ''
	for it in out1 {
		im := it.as_map()
		if (im['type'] or { json2.Any('') }).str() == 'reasoning' {
			enc_tok = (im['encrypted_content'] or { json2.Any('') }).str()
		}
	}
	assert enc_tok.starts_with('v1.'), 'expected signed v1 encrypted_content, got ${enc_tok}'
	eff_secret := openai.effective_compaction_secret(mut h.security_st.persistent_compaction_key,
		h.security_st.compaction_secret, h.openai_st.force_ephemeral_compaction_secret,
		h.openai_st.compaction_home_dir)
	decoded_r, verified_r := openai.verify_compaction_summary(eff_secret, enc_tok)
	assert verified_r && decoded_r == 'secret chain of thought'

	// Replay verified encrypted_content in input -> lands in assistant reasoning_content
	replay_m := infra.decode_json_object('{"input":[{"type":"reasoning","encrypted_content":${infra.jstr(enc_tok)}},{"role":"user","content":"next"}]}') or { panic(err) }
	replayed_msgs, _ := openai.parse_responses_input_items_with_media(replay_m, false, eff_secret, 0) or { panic(err) }
	assert replayed_msgs.len == 2
	assert replayed_msgs[0].role == 'assistant' && replayed_msgs[0].reasoning_content == 'secret chain of thought'

	// Adversarial / negative-control (sabotage) proof: tampered HMAC signature MUST NOT be replayed
	tampered := 'v1.0000000000000000000000000000000000000000000000000000000000000000.${enc_tok.all_after_last('.')}'
	tamper_m := infra.decode_json_object('{"input":[{"type":"reasoning","encrypted_content":${infra.jstr(tampered)}},{"role":"user","content":"next"}]}') or { panic(err) }
	tamper_msgs, _ := openai.parse_responses_input_items_with_media(tamper_m, false, eff_secret, 0) or { panic(err) }
	assert tamper_msgs.len == 1 && tamper_msgs[0].role == 'user', 'tampered encrypted_content must be rejected'

	// 2. Logic correctness: namespace tool flattening + hosted-tool filtering + custom tool synthesis
	tools_m := infra.decode_json_object('{"tools":[{"type":"web_search"},{"type":"namespace","name":"git","description":"Git ops","tools":[{"type":"function","name":"status","parameters":{"type":"object"}}]},{"type":"custom","name":"apply_patch","description":"Apply unified diff","format":{"type":"grammar","syntax":"lark","definition":"start: /.+/"}}]}') or { panic(err) }
	parsed_tools, _, custom_map := openai.parse_responses_tools(tools_m) or { panic(err) }
	assert parsed_tools.len == 2
	assert parsed_tools[0].function.name == 'git__status'
	assert parsed_tools[1].function.name == 'apply_patch'
	assert custom_map['apply_patch'] == true
	assert !custom_map['git__status']

	// End-to-end custom tool call emission (non-streaming and streaming)
	_, mut h_ct := rlc_cov_new_handler(fn (_p []u32, _s policy.SamplerParams, _l policy.LoopDecision) srv_http.InferenceResult {
		return srv_http.InferenceResult{
			chunks:            ['<tool_call>\n<function=apply_patch>\n<parameter=input>*** Begin Patch</parameter>\n</function>\n</tool_call>']
			completion_tokens: 10
			finish_reason:     'stop'
		}
	})
	r_ct := h_ct.handle(rlc_cov_post('/v1/responses', '{"model":"test-model","enable_thinking":false,"input":"patch it","tools":[{"type":"custom","name":"apply_patch","description":"Patch tool"}]}'))
	assert r_ct.status_code == 200
	assert r_ct.body.contains('"type":"custom_tool_call"')
	assert r_ct.body.contains('"name":"apply_patch"')
	assert r_ct.body.contains('"input":"*** Begin Patch"')

	r_ct_sse := h_ct.handle(rlc_cov_post('/v1/responses', '{"model":"test-model","enable_thinking":false,"stream":true,"input":"patch it","tools":[{"type":"custom","name":"apply_patch"}]}'))
	assert r_ct_sse.status_code == 200
	assert r_ct_sse.body.contains('event: response.custom_tool_call_input.delta')
	assert r_ct_sse.body.contains('event: response.custom_tool_call_input.done')

	// Adversarial: custom tool without name must return 400
	r_bad_ct := h_ct.handle(rlc_cov_post('/v1/responses', '{"model":"test-model","input":"x","tools":[{"type":"custom","name":""}]}'))
	assert r_bad_ct.status_code == 400
}

fn test_d1_10_anthropic_output_config_format() {
	// 1. Logic correctness: output_config.format json_schema & output_format alias
	oc_m := infra.decode_json_object('{"output_config":{"format":{"type":"json_schema","schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}}') or { panic(err) }
	cog_hooks := scheduler.build_cognition_protocol_hooks()
	sys_inst, rf_json, gbnf_json := anthropic.parse_anthropic_output_config(cog_hooks, oc_m) or { panic(err) }
	assert sys_inst.contains('Respond with valid JSON conforming to this schema:')
	assert rf_json.contains('"type":"json_schema"') && rf_json.contains('"anthropic_output"')
	assert gbnf_json.contains('root ::=') && gbnf_json.contains('city')

	of_m := infra.decode_json_object('{"output_format":{"type":"json_object"}}') or { panic(err) }
	sys_obj, rf_obj, gbnf_obj := anthropic.parse_anthropic_output_config(cog_hooks, of_m) or { panic(err) }
	assert sys_obj.contains('valid JSON object') && rf_obj == '{"type":"json_object"}'
	assert gbnf_obj.contains('root ::=')

	// End-to-end /v1/messages verifies prompt carries schema instruction
	mut saw_schema_prompt := false
	mut saw_ptr := &saw_schema_prompt
	_, mut h := rlc_cov_new_handler(fn [mut saw_ptr] (prompt_ids []u32, _s policy.SamplerParams, _l policy.LoopDecision) srv_http.InferenceResult {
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
		return srv_http.InferenceResult{
			chunks:            ['{"city":"Helsinki"}']
			completion_tokens: 5
			finish_reason:     'stop'
		}
	})
	r_ok := h.handle(rlc_cov_post('/v1/messages', '{"model":"qwen4-test","max_tokens":64,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"Give city"}],"output_config":{"format":{"type":"json_schema","schema":{"type":"object","properties":{"city":{"type":"string"}}}}}}'))
	assert r_ok.status_code == 200
	assert saw_schema_prompt, 'output_config.format schema must be wired into rendered prompt'
	assert r_ok.body.contains('"type":"text"') && r_ok.body.contains('Helsinki')

	// 2. Adversarial & negative-control (sabotage) proofs:
	//    missing schema, non-object schema, unsupported type must all fail with 400
	r_missing_schema := h.handle(rlc_cov_post('/v1/messages', '{"model":"qwen4-test","max_tokens":32,"messages":[{"role":"user","content":"hi"}],"output_config":{"format":{"type":"json_schema"}}}'))
	assert r_missing_schema.status_code == 400
	r_bad_schema := h.handle(rlc_cov_post('/v1/messages', '{"model":"qwen4-test","max_tokens":32,"messages":[{"role":"user","content":"hi"}],"output_config":{"format":{"type":"json_schema","schema":"not-an-object"}}}'))
	assert r_bad_schema.status_code == 400
	r_bad_type := h.handle(rlc_cov_post('/v1/messages', '{"model":"qwen4-test","max_tokens":32,"messages":[{"role":"user","content":"hi"}],"output_config":{"format":{"type":"xml_bogus"}}}'))
	assert r_bad_type.status_code == 400
}

fn test_d1_14_early_sse_keepalive_and_drain_before_close() {
	// 1. Keepalive interval invariant: default 15s, configurable via transport_cfg.sse_keepalive_sec, clamped
	mut ka_st := infra.ServerInfraState{}
	assert ka_st.sse_keepalive_ns() == u64(15_000_000_000)
	ka_st.transport_cfg = infra.TransportConfig{
		sse_keepalive_sec: 2
	}
	assert ka_st.sse_keepalive_ns() == u64(2_000_000_000)
	ka_st.transport_cfg = infra.TransportConfig{
		sse_keepalive_sec: 9999
	}
	assert ka_st.sse_keepalive_ns() == u64(15_000_000_000)

	// 2. drain_before_close_fd logic + adversarial invalid fd proof
	assert infra.drain_before_close_fd(-1, 1024) == 0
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
	drained := infra.drain_before_close(mut srv, 1024)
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
	mut emit := &infra.SseEmitState{}
	req_box := infra.new_request_id_state_box()
	early_ka := fn [mut emit, mut srv2, req_box] () bool {
		if !emit.headers_sent {
			infra.write_sse_headers(req_box, mut srv2) or { return false }
			emit.headers_sent = true
		}
		infra.write_sse_chunk(req_box, mut srv2, ': keep-alive\n\n') or { return false }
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
	mut cp := infra.new_cancel_pipe()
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
	_, mut h := rlc_cov_new_handler(rlc_cov_p0_mock_infer)
	assert h.infra_st.cancel_pipe != unsafe { nil } && h.infra_st.cancel_pipe.read_fd >= 0
	r := h.handle(rlc_cov_post('/v1/chat/completions', '{"model":"qwen4-test","messages":[{"role":"user","content":"cancel pipe check"}]}'))
	assert r.status_code == 200
}

fn test_d1_16_unified_api_error_retry_after_and_buffer_pool() {
	// 1. Logic correctness: ApiError classifies status codes and emits Retry-After on 503 & 429
	e503 := srv_wire.api_error_classify(.service_unavailable, 'Queue full', 'overloaded')
	assert e503.err_type == 'overloaded_error' && e503.retry_after_s == 1
	r503 := e503.to_http_response()
	assert r503.status_code == 503
	assert (r503.header.get(.retry_after) or { '' }) == '1'
	assert r503.body.contains('"type":"overloaded_error"') && r503.body.contains('"code":"overloaded"')

	e429 := srv_wire.api_error_classify(.too_many_requests, 'Slow down', 'rate_limit_exceeded')
	assert e429.err_type == 'rate_limit_error' && e429.retry_after_s == 2
	r429 := e429.to_http_response()
	assert r429.status_code == 429 && (r429.header.get(.retry_after) or { '' }) == '2'

	r_anth := anthropic.anthropic_err_resp(.service_unavailable, 'overloaded_error', 'Busy')
	assert r_anth.status_code == 503 && (r_anth.header.get(.retry_after) or { '' }) == '1'
	assert r_anth.body.contains('"type":"overloaded_error"')

	// Negative-control proof: 400 Bad Request MUST NOT include Retry-After
	r400 := infra.err_resp(.bad_request, 'Bad input', 'invalid_json')
	assert r400.status_code == 400
	assert !r400.header.contains(.retry_after)

	// 2. Pooled response buffers (ServerBufferPool): acquire -> release -> reuse hit, oversized dropped
	mut pool := infra.new_server_buffer_pool()
	mut b1 := pool.acquire(512)
	b1 << 'hello'.bytes()
	pool.release(mut b1)
	assert b1.len == 0 && b1.cap == 0, 'release must consume the caller slice header'
	mut b2 := pool.acquire(512)
	assert b2.len == 0, 'reacquired buffer must be cleared'
	pool.release(mut b2)
	acq, hits, rel, cur := pool.stats()
	assert acq == 2 && hits == 1 && rel == 2 && cur == 1

	// Adversarial: oversized buffer (> max_buf_cap) is dropped instead of retained
	mut huge := []u8{cap: 512 * 1024}
	pool.release(mut huge)
	assert huge.len == 0 && huge.cap == 0, 'dropped buffer must also consume caller header'
	_, _, _, cur_after := pool.stats()
	assert cur_after == 1 && pool.drops == 1

	// Adversarial: releasing a consumed header twice must be a drop, not a duplicate.
	mut b3 := pool.acquire(512)
	pool.release(mut b3)
	assert b3.len == 0 && b3.cap == 0
	_, _, rel_before, cur_before := pool.stats()
	pool.release(mut b3)
	_, _, rel_after, cur_after_dup := pool.stats()
	assert rel_after == rel_before && cur_after_dup == cur_before && pool.drops == 2
}

fn test_stream_fallback_capture_bounds() {
	mut cap := infra.StreamFallbackCapture{}
	assert cap.len() == 0 && !cap.truncated
	cap.append('')
	assert cap.len() == 0
	cap.append('hello')
	assert cap.len() == 5 && !cap.truncated
	chunk := 'abcdefgh'
	loops := infra.stream_fallback_capture_max_bytes / chunk.len + 2
	for _ in 0 .. loops {
		cap.append(chunk)
	}
	assert cap.len() == infra.stream_fallback_capture_max_bytes
	assert cap.truncated
	cap.append('tail')
	assert cap.len() == infra.stream_fallback_capture_max_bytes
	text := cap.take()
	assert text.len == infra.stream_fallback_capture_max_bytes
	assert cap.len() == 0

	// Exact-boundary overflow: a non-empty append when already at the cap must
	// leave the buffer unchanged and mark the capture truncated.
	mut exact := infra.StreamFallbackCapture{}
	exact_chunk := 'abcdefgh'
	fill_loops := infra.stream_fallback_capture_max_bytes / exact_chunk.len
	for _ in 0 .. fill_loops {
		exact.append(exact_chunk)
	}
	assert exact.len() == infra.stream_fallback_capture_max_bytes
	assert !exact.truncated
	exact.append('x')
	assert exact.len() == infra.stream_fallback_capture_max_bytes
	assert exact.truncated
}

fn test_d1_19_ollama_discovery_routes() {
	_, mut h := rlc_cov_new_handler(rlc_cov_p0_mock_infer)

	// 1. GET / and HEAD /
	r_root := h.handle(rlc_cov_get('/'))
	assert r_root.status_code == 200 && r_root.body == 'Ollama is running'
	r_head := h.handle(http.Request{ method: .head, url: '/' })
	assert r_head.status_code == 200 && r_head.body.len == 0

	// 2. GET /api/version
	r_ver := h.handle(rlc_cov_get('/api/version'))
	assert r_ver.status_code == 200 && r_ver.body.contains('"version":"0.6.8"')
	assert h.handle_ollama_version(rlc_cov_get('/api/version')).body == r_ver.body

	// 3. GET /api/tags
	r_tags := h.handle(rlc_cov_get('/api/tags'))
	assert r_tags.status_code == 200
	tm := infra.decode_json_object(r_tags.body) or { panic(err) }
	models := tm['models']!.as_array()
	assert models.len == 1
	m0 := models[0].as_map()
	assert m0['name']!.str() == 'test-model'
	assert m0['digest']!.str().len == 64

	// 4. GET /api/ps
	r_ps := h.handle(rlc_cov_get('/api/ps'))
	assert r_ps.status_code == 200 && r_ps.body.contains('"size_vram":') && r_ps.body.contains('"context_length":')

	// 5. POST /api/show (exact name and :latest tag)
	r_show := h.handle(rlc_cov_post('/api/show', '{"name":"test-model:latest"}'))
	assert r_show.status_code == 200
	assert r_show.body.contains('"modelfile":') && r_show.body.contains('"capabilities":[')
	assert r_show.body.contains('"general.context_length":')

	// 6. Adversarial & negative-control proofs:
	//    unknown model -> 404, wrong HTTP verb -> 405, invalid JSON -> 400
	r_404 := h.handle(rlc_cov_post('/api/show', '{"name":"nonexistent-model"}'))
	assert r_404.status_code == 404 && r_404.body.contains('model_not_found')
	r_405 := h.handle(rlc_cov_post('/api/tags', '{}'))
	assert r_405.status_code == 405
	r_400 := h.handle(rlc_cov_post('/api/show', '{invalid-json'))
	assert r_400.status_code == 400
}

fn test_d1_20_per_request_loopcd_overrides() {
	// 1. Logic correctness: valid loopcd_omega & loopcd_ref parsed into RequestForwardExtras
	ok_m := infra.decode_json_object('{"loopcd_omega":0.45,"loopcd_ref":2}') or { panic(err) }
	has_w, w, has_r, r := srv_http.parse_loopcd_overrides(ok_m) or { panic(err) }
	assert has_w && w > f32(0.44) && w < f32(0.46)
	assert has_r && r == 2

	extras := srv_http.parse_request_budget_extras_with_draft_confidence(ok_m, map[int]f32{}, false, 0, '') or { panic(err) }
	assert extras.has_loopcd_omega && extras.loopcd_omega == w
	assert extras.has_loopcd_ref && extras.loopcd_ref == 2

	// 2. End-to-end HTTP acceptance across OpenAI Chat, Completions, Responses, and Anthropic
	_, mut h := rlc_cov_new_handler(rlc_cov_p0_mock_infer)
	assert h.handle(rlc_cov_post('/v1/chat/completions', '{"model":"qwen4-test","messages":[{"role":"user","content":"hi"}],"loopcd_omega":0.35,"loopcd_ref":1}')).status_code == 200
	assert h.handle(rlc_cov_post('/v1/completions', '{"model":"qwen4-test","prompt":"hi","loopcd_omega":0.5,"loopcd_ref":0}')).status_code == 200
	assert h.handle(rlc_cov_post('/v1/responses', '{"model":"test-model","input":"hi","loopcd_omega":0.25,"loopcd_ref":1}')).status_code == 200
	assert h.handle(rlc_cov_post('/v1/messages', '{"model":"test-model","max_tokens":16,"messages":[{"role":"user","content":"hi"}],"loopcd_omega":0.4,"loopcd_ref":2}')).status_code == 200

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
		rb := h.handle(rlc_cov_post('/v1/chat/completions', bad_payload))
		assert rb.status_code == 400, 'expected 400 for ${bad_payload}, got ${rb.status_code}'
		assert rb.body.contains('invalid_loopcd')
	}
	// Responses and Anthropic also reject invalid loopcd_omega with 400
	assert h.handle(rlc_cov_post('/v1/responses', '{"model":"test-model","input":"hi","loopcd_omega":3.0}')).status_code == 400
	assert h.handle(rlc_cov_post('/v1/messages', '{"model":"test-model","max_tokens":16,"messages":[{"role":"user","content":"hi"}],"loopcd_ref":9}')).status_code == 400
}

fn test_admin_hosts_runtime_config_and_public_repo_privacy_guard() {
	_, mut h := rlc_cov_new_handler(rlc_cov_p0_mock_infer)
	// 1. Default unconfigured state returns empty hosts list
	r_empty := h.handle(rlc_cov_get('/admin/hosts'))
	assert r_empty.status_code == 200
	assert r_empty.body == '{"hosts":[]}'

	// 2. Method guard
	assert h.handle(rlc_cov_post('/admin/hosts', '{}')).status_code == 405

	// 3. Valid runtime cluster_hosts parsing (RFC 2606 example domains) + adversarial scheme/CRLF rejection
	_ = h.cfg_store.set_knob('cluster_hosts', 'NodeA=https://node-a.example.com/admin,NodeB=http://node-b.example.org:8888/admin,Evil=javascript:alert(1),File=file:///etc/passwd,Inject=http://good.example.net/\r\nX: 1') or {
		panic('set_knob cluster_hosts failed: ${err}')
	}
	r_cfg := h.handle(rlc_cov_get('/admin/hosts'))
	assert r_cfg.status_code == 200
	assert r_cfg.body.contains('"label":"NodeA","url":"https://node-a.example.com/admin"')
	assert r_cfg.body.contains('"label":"NodeB","url":"http://node-b.example.org:8888/admin"')
	assert !r_cfg.body.contains('javascript:')
	assert !r_cfg.body.contains('file:///')
	assert !r_cfg.body.contains('Inject')

	// 4. Structural privacy guard on served admin JS modules:
	//    DEFAULT_HOSTS must contain ONLY ['this engine', ''] and ZERO hardcoded http(s):// peer URLs.
	api_sse := admin.admin_asset('js/core/api-sse.js') or {
		assert false, 'missing embedded js/core/api-sse.js'
		return
	}
	assert api_sse.body.contains('const DEFAULT_HOSTS = [')
	hosts_slice := api_sse.body.all_after('const DEFAULT_HOSTS = [').all_before('];')
	assert hosts_slice.contains("'this engine'")
	assert !hosts_slice.contains('http://'), 'DEFAULT_HOSTS must not hardcode http:// peer URLs'
	assert !hosts_slice.contains('https://'), 'DEFAULT_HOSTS must not hardcode https:// peer URLs'
	boot_js := admin.admin_asset('js/core/boot.js') or {
		assert false, 'missing embedded js/core/boot.js'
		return
	}
	assert boot_js.body.contains("'/admin/hosts'")
}

fn cov_delete(path string) http.Request {
	mut r := http.Request{
		method: .delete
		url:    path
	}
	return r
}

fn cov_reset_p3_compat_state(mut s admin.P3CompatState) {
	s.mu.@lock()
	defer {
		s.mu.unlock()
	}
	s.residency = .loaded
	s.ckpt_id = ''
	s.ckpt_saved_vram_mb = 0
	s.vram_total_mb = 0
	s.vram_used_mb = 0
	s.elastic_vision_ctrl = multimodal.new_elastic_vision_controller(1024, 4096, 512, 30000)
	s.instances = map[string]admin.ModelInstanceEntry{}
	s.instances_order = []string{}
	s.downloads = map[string]admin.HfDownloadJob{}
	s.downloads_order = []string{}
	s.image_files = map[string][]u8{}
	s.image_files_order = []string{}
	s.image_files_bytes = 0
	s.mcp_servers = map[string]admin.McpUpstreamServer{}
	s.tool_media = map[string][]u8{}
	s.extensions = map[string]admin.EngineExtensionEntry{}
	s.learned_400_map = map[string][]string{}
	s.learned_400_order = []string{}
	s.request_seq = 0
	s.request_history = [256]admin.LiveRequestRecord{}
	s.request_history_head = 0
	s.request_history_count = 0
	s.settings = map[string]string{}
	s.ttft_hist_buckets = [8]u64{}
	s.ttft_hist_sum_bits = 0
	s.ttft_hist_count = 0
	s.tpot_hist_buckets = [8]u64{}
	s.tpot_hist_sum_bits = 0
	s.tpot_hist_count = 0
	s.control_modes = admin.ControlPlaneModeState{}
	s.kernel_cov_resets = 0
	s.supervisor = admin.EngineSupervisorState{}
}

fn test_d1_21_lifecycle_deep_sleep_vram_instances_hf() {
	_, mut h := rlc_cov_new_handler(rlc_cov_p0_mock_infer)
	mut st := admin.p3_compat_state(mut h.admin_st)
	cov_reset_p3_compat_state(mut st)

	// 1. Unimplemented LLM lifecycle stubs fail closed with HTTP 501 (Rule 2 / Rule 14).
	assert h.handle(rlc_cov_post('/unload', '{}')).status_code == 501
	assert h.handle(rlc_cov_post('/load', '{"model":"test-model"}')).status_code == 501
	assert h.handle(rlc_cov_post('/sleep/checkpoint', '{}')).status_code == 501
	r_v1 := h.handle(rlc_cov_get('/v1/vram'))
	assert r_v1.status_code == 200 || r_v1.status_code == 503
	if r_v1.status_code == 503 {
		assert r_v1.body.contains('vram_unavailable')
	} else {
		assert r_v1.body.contains('"vram_measured":true')
	}
	assert h.handle(rlc_cov_post('/wake/checkpoint', '{}')).status_code == 501

	// Unwired expert_cache_mb mutation fails closed with 501; vram_reserve_gib applies cleanly
	r_vp_bad := h.handle(rlc_cov_post('/v1/vram', '{"expert_cache_mb":2048}'))
	assert r_vp_bad.status_code == 501 && r_vp_bad.body.contains('unsupported_operation')
	r_vp := h.handle(rlc_cov_post('/v1/vram', '{"vram_reserve_gib":2.5}'))
	assert r_vp.status_code == 200 && r_vp.body.contains('"non_draining":true') && r_vp.body.contains('"vram_reserve_gib":2.50')

	// 2. Instances: read-only GET works; unwired POST/DELETE fail closed with 501
	assert h.handle(rlc_cov_post('/api/v1/instances', '{"id":"inst-a","model":"test-model","vram_mb":4096}')).status_code == 501
	r_il := h.handle(rlc_cov_get('/api/v1/instances'))
	assert r_il.status_code == 200
	assert h.handle(cov_delete('/api/v1/instances/inst-a')).status_code == 501

	// 3. HF models + Download: read-only GET works; unwired POST fails closed with 501
	assert h.handle(rlc_cov_get('/api/hf/models')).status_code == 200
	assert h.handle(rlc_cov_get('/api/download')).status_code == 200
	r_dl := h.handle(rlc_cov_post('/api/download', '{"repo_id":"example-org/qwen-model","revision":"main"}'))
	assert r_dl.status_code == 501 && r_dl.body.contains('unsupported_operation')
}

fn test_d1_22_audio_asr_tts_diffusion_images_and_doc_extract() {
	_, mut h := rlc_cov_new_handler(rlc_cov_p0_mock_infer)
	mut st := admin.p3_compat_state(mut h.admin_st)
	cov_reset_p3_compat_state(mut st)

	// 1. TTS (/v1/audio/speech) fails honestly when model backend is unloaded; ASR still parses valid WAV
	r_tts := h.handle(rlc_cov_post('/v1/audio/speech', '{"input":"hello world","voice":"lfm3","speed":1.0}'))
	assert r_tts.status_code == 400 && r_tts.body.contains('tts_error')
	mut test_wav := 'RIFF'.bytes()
	for _ in 0 .. 40 {
		test_wav << u8(0)
	}
	b64_wav := base64.encode(test_wav)
	r_asr := h.handle(rlc_cov_post('/v1/audio/transcriptions', '{"audio_base64":"${b64_wav}","language":"en"}'))
	assert r_asr.status_code == 200 || r_asr.status_code == 400

	// 2. Diffusion generation/edit fail honestly with 503 when diffusion backend is unloaded; missing file returns 404
	r_gen := h.handle(rlc_cov_post('/v1/images/generations', '{"prompt":"blue ocean wave","width":32,"height":32,"steps":4,"seed":99}'))
	assert r_gen.status_code == 503
	r_file := h.handle(rlc_cov_get('/v1/images/files/img_nonexistent'))
	assert r_file.status_code == 404
	r_edit := h.handle(rlc_cov_post('/v1/images/edits', '{"prompt":"sunset tint","width":32,"height":32,"steps":4,"seed":99}'))
	assert r_edit.status_code == 503

	// 3. /doc/extract + XXE sabotage rejection
	r_doc := h.handle(rlc_cov_post('/doc/extract', '{"filename":"notes.html","content":"<html><body><script>x</script><p>Safe Text</p></body></html>"}'))
	assert r_doc.status_code == 200 && r_doc.body.contains('"text":"Safe Text"')
	r_xxe := h.handle(rlc_cov_post('/doc/extract', '{"filename":"bad.xml","content":"<!DOCTYPE a [<!ENTITY x SYSTEM \\"file:///etc/passwd\\">]><a/>"}'))
	assert r_xxe.status_code == 400 && r_xxe.body.contains('doc_extract_rejected')
}

fn test_d1_23_outbound_mcp_hub_and_tool_media() {
	_, mut h := rlc_cov_new_handler(rlc_cov_p0_mock_infer)
	mut st := admin.p3_compat_state(mut h.admin_st)
	cov_reset_p3_compat_state(mut st)

	// 1. Outbound MCP hub mutators fail closed with 501; read-only GET remains 200
	assert h.handle(rlc_cov_get('/v1/mcp/hub/servers')).status_code == 200
	assert h.handle(rlc_cov_post('/v1/mcp/hub/servers', '{"name":"fs-tools","transport":"stdio","endpoint":"/bin/true","max_restarts":2}')).status_code == 501
	assert h.handle(rlc_cov_post('/v1/mcp/hub/restart', '{"name":"fs-tools"}')).status_code == 501

	// 2. /tool-media/* blob store
	assert h.handle(rlc_cov_post('/tool-media/chart_01.bin', 'BINARY_MEDIA_BLOB')).status_code == 200
	r_m := h.handle(rlc_cov_get('/tool-media/chart_01.bin'))
	assert r_m.status_code == 200 && r_m.body == 'BINARY_MEDIA_BLOB'
}

fn test_d1_24_extensions_harness_proxy_and_400_enum_learning() {
	_, mut h := rlc_cov_new_handler(fn (_p []u32, _s policy.SamplerParams, _l policy.LoopDecision) srv_http.InferenceResult {
		return srv_http.InferenceResult{
			chunks:            ['<｜DSML｜function_calls><｜DSML｜invoke name="get_weather"><｜DSML｜parameter name="city">Berlin</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>']
			completion_tokens: 8
			finish_reason:     'stop'
		}
	})
	mut st := admin.p3_compat_state(mut h.admin_st)
	cov_reset_p3_compat_state(mut st)

	// 1. engine-ext-v1 read-only GET works; unwired POST fails closed with 501
	assert h.handle(rlc_cov_get('/v1/extensions')).status_code == 200
	assert h.handle(rlc_cov_post('/v1/extensions', '{"id":"ext-audit","api_version":"engine-ext-v1","service_points":["SP1","SP3"]}')).status_code == 501

	// 2. Harness routing proxies (Claude Code / Codex / Hermes) + mode aliases + failover
	r_pr_get := h.handle(rlc_cov_get('/v1/proxy/route'))
	assert r_pr_get.status_code == 405 && r_pr_get.body.contains('method_not_allowed')
	r_cc := h.handle(rlc_cov_post('/v1/proxy/route', '{"model":"qwen4-consensus","harness":"claude-code","local_healthy":true}'))
	assert r_cc.status_code == 200 && r_cc.body.contains('"mode":"consensus"') && r_cc.body.contains('"quorum_required":true') && r_cc.body.contains('"target_backend":"local"')
	r_fo := h.handle(rlc_cov_post('/v1/proxy/route', '{"model":"qwen4-auto","harness":"codex","local_healthy":false}'))
	assert r_fo.status_code == 200 && r_fo.body.contains('"target_backend":"cloud_failover"') && r_fo.body.contains('"retry_hollow":true')

	// 3. Unwired 400-enum auto-learning mutator fails closed with 501
	r_lr := h.handle(rlc_cov_post('/v1/proxy/learn-400', '{"param":"reasoning_effort","error_body":"Invalid reasoning_effort: must be one of: low, medium, high."}'))
	assert r_lr.status_code == 501 && r_lr.body.contains('unsupported_operation')

	// 4. Live /v1/chat/completions wiring for D3-15 (DSML auto-translation) + D3-16 (-consensus Quorum-2 + audit header)
	r_chat := h.handle(rlc_cov_post('/v1/chat/completions', '{"model":"test-model-consensus","enable_thinking":false,"messages":[{"role":"user","content":"weather"}]}'))
	assert r_chat.status_code == 200
	assert r_chat.body.contains('"get_weather"') && r_chat.body.contains('Berlin')
	assert (r_chat.header.get_custom('X-ESV-Quorum-Reached') or { '' }) == 'true'
	assert (r_chat.header.get_custom('X-ESV-Audit-Passed') or { '' }) == 'true'
}

fn test_d1_25_observability_requests_settings_debug_openapi_vllm_histograms() {
	_, mut h := rlc_cov_new_handler(rlc_cov_p0_mock_infer)
	mut st_rst := admin.p3_compat_state(mut h.admin_st)
	cov_reset_p3_compat_state(mut st_rst)

	// 1. Settings: read-only GET works; unwired POST fails closed with 501
	assert h.handle(rlc_cov_post('/settings', '{"theme":"dark","default_temp":"0.6"}')).status_code == 501
	r_set := h.handle(rlc_cov_get('/config'))
	assert r_set.status_code == 200 && r_set.body.contains('"settings"')

	// 2. Debug routes + OpenAPI + Laya/Narrator/Shadow controls (POST -> 501, GET -> 200)
	assert h.handle(rlc_cov_get('/debug/profile?counters=1')).body.contains('"counters"')
	assert h.handle(rlc_cov_get('/debug/ecu')).status_code == 200
	r_rst := h.handle(rlc_cov_post('/debug/kernel-coverage/reset', '{}'))
	assert r_rst.status_code == 200 && r_rst.body.contains('"reset_count":1')
	assert h.handle(rlc_cov_get('/openapi.json')).body.contains('"openapi":"3.1.0"')
	assert h.handle(rlc_cov_post('/v1/laya/control', '{"enabled":true,"profile":"turbo"}')).status_code == 501
	assert h.handle(rlc_cov_post('/v1/narrator/control', '{"enabled":true,"voice":"nova"}')).status_code == 501
	assert h.handle(rlc_cov_post('/v1/shadow/control', '{"enabled":true,"sample_pct":12.5}')).status_code == 501
	assert h.handle(rlc_cov_get('/v1/shadow/control')).status_code == 200

	// 3. Live request history & recent traces reflect real requests
	assert h.handle(rlc_cov_get('/api/requests')).body.contains('/openapi.json')
	assert h.handle(rlc_cov_get('/debug/traces/recent')).body.contains('/v1/shadow/control')

	// 4. vLLM Prometheus histogram monotonicity proof on /metrics
	mut st := admin.p3_compat_state(mut h.admin_st)
	st.observe_vllm_latency(0.03, 0.008)
	st.observe_vllm_latency(0.20, 0.040)
	r_met := h.handle(rlc_cov_get('/metrics'))
	assert r_met.status_code == 200
	assert r_met.body.contains('vllm:time_to_first_token_seconds_bucket{le="0.050"} 1')
	assert r_met.body.contains('vllm:time_to_first_token_seconds_bucket{le="0.250"} 2')
	assert r_met.body.contains('vllm:time_to_first_token_seconds_count 2')
	assert r_met.body.contains('vllm:time_per_output_token_seconds_count 2')
}

fn test_d1_26_supervisor_watchdog_pause_resume_503_restarting() {
	_, mut h := rlc_cov_new_handler(rlc_cov_p0_mock_infer)
	mut st := admin.p3_compat_state(mut h.admin_st)
	cov_reset_p3_compat_state(mut st)

	// 1. Unwired /v1/supervisor/restart fails closed with 501; pause/resume gate inference with 503.
	assert h.handle(rlc_cov_post('/v1/supervisor/restart', '{}')).status_code == 501
	assert h.handle(rlc_cov_post('/v1/supervisor/pause', '{"reason":"maintenance"}')).status_code == 200

	r_503 := h.handle(rlc_cov_post('/v1/chat/completions', '{"model":"test-model","messages":[{"role":"user","content":"hi"}]}'))
	assert r_503.status_code == 503
	assert (r_503.header.get(.retry_after) or { '' }) == '5'

	// Control routes stay reachable while paused!
	assert h.handle(rlc_cov_get('/health')).status_code == 200
	assert h.handle(rlc_cov_get('/v1/supervisor/status')).body.contains('"paused":true')

	// 2. Resume -> inference routes immediately recover to 200 OK
	assert h.handle(rlc_cov_post('/v1/supervisor/resume', '{}')).status_code == 200
	r_ok := h.handle(rlc_cov_post('/v1/chat/completions', '{"model":"test-model","messages":[{"role":"user","content":"hi"}]}'))
	assert r_ok.status_code == 200

	// 3. Explicit scheduler pause also shields inference with 503 scheduler_paused
	assert h.handle(rlc_cov_post('/v1/supervisor/pause', '{"reason":"vram_rebalance"}')).status_code == 200
	r_p := h.handle(rlc_cov_post('/v1/messages', '{"model":"test-model","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}'))
	assert r_p.status_code == 503 && r_p.body.contains('scheduler_paused')
	assert h.handle(rlc_cov_post('/v1/supervisor/resume', '{}')).status_code == 200
}

fn test_w5_01_w5_02_adaptive_think_kv_preservation_and_rejected_defaults() {
	// 1. Live /v1/chat/completions with reasoning_effort="auto" on clean 'stop'
	_, mut h_clean := rlc_cov_new_handler(fn (_p []u32, _s policy.SamplerParams, _l policy.LoopDecision) srv_http.InferenceResult {
		return srv_http.InferenceResult{
			chunks:            ['<think>step 1</think>final answer']
			completion_tokens: 12
			finish_reason:     'stop'
		}
	})
	r_auto := h_clean.handle(rlc_cov_post('/v1/chat/completions', '{"model":"test-model","reasoning_effort":"auto","max_tokens":4096,"messages":[{"role":"user","content":"solve"}]}'))
	assert r_auto.status_code == 200
	assert (r_auto.header.get_custom('X-ESV-Adaptive-Think') or { '' }) == 'true'
	assert (r_auto.header.get_custom('X-ESV-KV-Prefix-Preserved') or { '' }) == 'true'

	// Streaming path also attaches adaptive-think & KV prefix preservation headers
	r_auto_s := h_clean.handle(rlc_cov_post('/v1/chat/completions', '{"model":"test-model","reasoning_effort":"auto","stream":true,"max_tokens":4096,"messages":[{"role":"user","content":"solve"}]}'))
	assert r_auto_s.status_code == 200
	assert (r_auto_s.header.get_custom('X-ESV-Adaptive-Think') or { '' }) == 'true'
	assert (r_auto_s.header.get_custom('X-ESV-KV-Prefix-Preserved') or { '' }) == 'true'

	// 2. Sabotage proof: finish_reason == 'length' blocks post-decode KV prefix overwrite
	_, mut h_len := rlc_cov_new_handler(fn (_p []u32, _s policy.SamplerParams, _l policy.LoopDecision) srv_http.InferenceResult {
		return srv_http.InferenceResult{
			chunks:            ['truncated output']
			completion_tokens: 64
			finish_reason:     'length'
		}
	})
	r_len := h_len.handle(rlc_cov_post('/v1/chat/completions', '{"model":"test-model","reasoning_effort":"auto","max_tokens":64,"messages":[{"role":"user","content":"long"}]}'))
	assert r_len.status_code == 200
	assert (r_len.header.get_custom('X-ESV-KV-Prefix-Preserved') or { '' }) == 'false'

	// 3. Sabotage proof on JobForwardState: forced intervention sets first_forced_at >= 0,
	//    preserves the EARLIEST forced index, and blocks post-decode KV snapshot even on 'stop'.
	mut cap := &srv_http.JobCapture{}
	mut st := srv_http.JobForwardState{
		has_think_ctrl: true
		think_ctrl:     policy.new_thinking_budget_controller(0, 'auto', f32(-1.0), true)
		capture:        cap
	}
	assert st.first_forced_at == -1 && st.keep_decoded_kv
	assert srv_http.should_keep_decoded_stream(st.first_forced_at, 'stop')

	srv_http.record_forced_intervention(mut st, 17)
	srv_http.record_forced_intervention(mut st, 99) // second intervention must NOT overwrite first_forced_at
	assert st.first_forced_at == 17
	assert !st.keep_decoded_kv
	assert !srv_http.finalize_decoded_stream_kv_policy(mut st, 'stop')
	assert cap.first_forced_at == 17 && !cap.kv_prefix_preserved

	// 4. Bounded-vocab compute_live_signal_from_step + in_cand guard sabotage proof
	// Valid candidate: next_tok=10 in [10, 20] with logits [2.0, 2.0] -> NLL = ln(2) ≈ 0.6931, conf = 0.5
	conf_ok, has_c_ok, nll_ok, nll_v_ok := srv_http.compute_live_signal_from_step(u32(10), [
		u32(10),
		20,
	],
		[f32(2.0), 2.0], f32(0.0), false)
	assert has_c_ok && nll_v_ok
	assert math.abs(f64(nll_ok) - math.log(2.0)) < 1e-4
	assert math.abs(f64(conf_ok) - 0.5) < 1e-4

	// Sabotage: next_tok=99 NOT in candidate shortlist -> in_cand=false -> (0, false, 0, false)
	conf_ooc, has_c_ooc, nll_ooc, nll_v_ooc := srv_http.compute_live_signal_from_step(u32(99), [
		u32(10),
		20,
	],
		[f32(2.0), 2.0], f32(-5.0), true)
	assert !has_c_ooc && !nll_v_ooc && conf_ooc == f32(0.0) && nll_ooc == f32(0.0)

	// 5. Rejected-optimization defaults stay OFF in server RuntimeConfig
	def_rc := config.RuntimeConfig{}
	assert def_rc.answer_temp == f32(-1.0)
	assert contracts.verify_rejected_optimizations_off(def_rc.answer_temp, os.getenv('DRAFT_CONFIDENCE'))
}

fn test_all_subsystem_wiring_alarms_and_healthy_green() {
	// Healthy DFlash2 + DiskTier + vLLM histograms + 0 faults => 0 alarms
	mut ok_cfg := config.RuntimeConfig{
		draft_mode:       'dflash'
		dflash_model_dir: '/models/dflash2'
		draft_tokens:     8
		disk_cache_mb:    8192
	}
	healthy := admin.evaluate_wiring_alarms_from_input(&admin.WiringAlarmInput{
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
	bad_a := admin.evaluate_wiring_alarms_from_input(&admin.WiringAlarmInput{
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
		mtp_desync_skips:     3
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
	assert codes['mtp_desync_skips_nonzero']

	// DFlash configured but not loaded + spec dead under load
	not_loaded := admin.evaluate_wiring_alarms_from_input(&admin.WiringAlarmInput{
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
	_, mut h := rlc_cov_new_handler(fn (_p []u32, _s policy.SamplerParams, _l policy.LoopDecision) srv_http.InferenceResult {
		return srv_http.InferenceResult{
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
	r := h.handle(rlc_cov_post('/v1/responses', body))
	assert r.status_code == 200
	assert r.body.contains('response.output_item.added')
	assert r.body.contains('response.function_call_arguments.delta')
	assert r.body.contains('response.function_call_arguments.done')
	assert r.body.contains('\\"overwrite\\":true')
	// Prove multiple incremental delta events fired before .done!
	delta_cnt := r.body.count('event: response.function_call_arguments.delta')
	assert delta_cnt >= 3, 'expected >=3 incremental function_call_arguments.delta events, got ${delta_cnt}'
}

fn test_logprobs_multi_entry_top_logprobs_json() {
	_, mut h := rlc_cov_new_handler(none)
	lps := [
		infra.TokenLogprob{
			token_id:   u32(66) // 'A' fallback
			logprob:    f32(-0.2)
			top_tokens: [
				infra.TopLogprobEntry{
					token_id: u32(66)
					logprob:  f32(-0.2)
				},
				infra.TopLogprobEntry{
					token_id: u32(67) // 'B'
					logprob:  f32(-1.5)
				},
				infra.TopLogprobEntry{
					token_id: u32(68) // 'C'
					logprob:  f32(-2.9)
				},
			]
		},
		infra.TokenLogprob{
			token_id: u32(69) // 'D' with empty top_tokens fallback
			logprob:  f32(-0.5)
		},
	]
	chat_json := openai.format_chat_logprobs_json(mut h.openai_st, lps, 2)
	chat_obj := infra.decode_json_object(chat_json) or { panic('bad chat logprobs json: ${err}') }
	content := (chat_obj['content'] or { json2.Any([]json2.Any{}) }).as_array()
	assert content.len == 2
	top0 := (content[0].as_map()['top_logprobs'] or { json2.Any([]json2.Any{}) }).as_array()
	assert top0.len == 2
	assert (top0[0].as_map()['token'] or { json2.Any('') }).str() == 'A'
	assert (top0[1].as_map()['token'] or { json2.Any('') }).str() == 'B'
	top1 := (content[1].as_map()['top_logprobs'] or { json2.Any([]json2.Any{}) }).as_array()
	assert top1.len == 1
	assert (top1[0].as_map()['token'] or { json2.Any('') }).str() == 'D'

	comp_json := openai.format_completion_logprobs_json(mut h.openai_st, lps, 3)
	comp_obj := infra.decode_json_object(comp_json) or { panic('bad completion logprobs json: ${err}') }
	ctops := (comp_obj['top_logprobs'] or { json2.Any([]json2.Any{}) }).as_array()
	assert ctops.len == 2
	ctop0 := ctops[0].as_map()
	assert ctop0.len == 3
	assert 'A' in ctop0 && 'B' in ctop0 && 'C' in ctop0
	ctop1 := ctops[1].as_map()
	assert ctop1.len == 1
	assert 'D' in ctop1
}

fn test_health_and_metrics_expose_live_eager_fallback_state() {
	_, mut h := rlc_cov_new_handler(none)

	// 1. Default healthy state: /health eager_fallback == false (boolean),
	//    /metrics emits es_eager_fallback 0, /metrics?format=json has eager_fallback: false.
	r_h0 := h.handle(rlc_cov_get('/health'))
	assert r_h0.status_code == 200
	h0_m := infra.decode_json_object(r_h0.body) or { panic('bad /health json: ${err}') }
	assert 'eager_fallback' in h0_m, 'missing eager_fallback in /health: ${r_h0.body}'
	assert !(h0_m['eager_fallback'] or { panic('missing eager_fallback') }).bool()

	r_m0 := h.handle(rlc_cov_get('/metrics'))
	assert r_m0.status_code == 200
	assert r_m0.body.contains('es_eager_fallback 0\n'), 'missing es_eager_fallback 0 in /metrics'

	r_mj0 := h.handle(rlc_cov_get('/metrics?format=json'))
	assert r_mj0.status_code == 200
	mj0_m := infra.decode_json_object(r_mj0.body) or { panic('bad /metrics?format=json: ${err}') }
	assert 'eager_fallback' in mj0_m, 'missing eager_fallback in /metrics?format=json'
	assert !(mj0_m['eager_fallback'] or { panic('missing eager_fallback') }).bool()

	// 2. Flip real scheduler recovery state -> eager_fallback = true and verify
	//    live propagation on /health and /metrics (text + JSON).
	assert h.sched != unsafe { nil }
	h.sched.recovery.eager_fallback = true
	h.refresh_telemetry_snapshot()
	r_h1 := h.handle(rlc_cov_get('/health'))
	assert r_h1.status_code == 200
	h1_m := infra.decode_json_object(r_h1.body) or { panic('bad /health json (eager): ${err}') }
	assert (h1_m['eager_fallback'] or { panic('missing eager_fallback') }).bool()

	r_m1 := h.handle(rlc_cov_get('/metrics'))
	assert r_m1.status_code == 200
	assert r_m1.body.contains('es_eager_fallback 1\n'), 'expected es_eager_fallback 1 in /metrics'

	r_mj1 := h.handle(rlc_cov_get('/metrics?format=json'))
	assert r_mj1.status_code == 200
	mj1_m := infra.decode_json_object(r_mj1.body) or { panic('bad /metrics?format=json (eager): ${err}') }
	assert (mj1_m['eager_fallback'] or { panic('missing eager_fallback') }).bool()
}

fn test_request_client_key_trusted_all_trusted_xff_uses_rightmost_hop() {
	trusted := security.parse_cidr_list('10.0.0.0/8') or { panic(err) }
	mut req := rlc_cov_get('/health')
	req.header.add_custom('X-Forwarded-For', '10.0.0.1, 10.0.0.2') or { panic(err) }
	// When all XFF hops are within trusted proxies, must select the rightmost non-empty hop (10.0.0.2), not peer_ip.
	got := srv_http.request_client_key_trusted(req, '10.0.0.3', trusted)
	assert got == '10.0.0.2', 'expected rightmost hop 10.0.0.2, got ${got}'
}

fn test_vram_cuda_fallback_and_fail_closed() {
	// 1. Pure resolver: NVML wins when available and in bounds.
	ok_n, used_n, tot_n, err_n := admin.resolve_measured_vram_mb(true, 1024, 24576, '', true,
		u64(1) << 30, u64(8) << 30, '')
	assert ok_n && used_n == 1024 && tot_n == 24576 && err_n == ''

	// 2. Desktop-safe NVML falls back to live CUDA bytes -> MiB.
	gib := u64(1024) * 1024 * 1024
	ok_c, used_c, tot_c, err_c := admin.resolve_measured_vram_mb(false, 0, 0, 'desktop_safe', true,
		6 * gib, 24 * gib, '')
	assert ok_c && used_c == 18 * 1024 && tot_c == 24 * 1024 && err_c == ''

	// 3. NVML unavailable + CUDA unavailable fails closed with NVML reason.
	ok_u, used_u, tot_u, err_u := admin.resolve_measured_vram_mb(false, 0, 0, 'desktop_safe', false, 0,
		0, '')
	assert !ok_u && used_u == 0 && tot_u == 0 && err_u == 'desktop_safe'

	// 4. NVML unavailable + CUDA error or invalid bounds fails closed.
	ok_e, _, _, err_e := admin.resolve_measured_vram_mb(false, 0, 0, 'desktop_safe', true, 0, 0,
		'rc=700')
	assert !ok_e && err_e == 'desktop_safe;cuda_mem_info_failed:rc=700'
	ok_inv1, _, _, err_inv1 := admin.resolve_measured_vram_mb(false, 0, 0, 'desktop_safe', true, 10, 5, '')
	assert !ok_inv1 && err_inv1 == 'desktop_safe;cuda_mem_info_invalid'
	ok_inv2, _, _, err_inv2 := admin.resolve_measured_vram_mb(false, 0, 0, 'desktop_safe', true, 0,
		512 * 1024, '')
	assert !ok_inv2 && err_inv2 == 'desktop_safe;cuda_mem_info_invalid'
	ok_ovf, used_ovf, tot_ovf, err_ovf := admin.resolve_measured_vram_mb(true, 10, u64(max_int) + 1,
		'nvml_out_of_range', true, 2 * gib, 8 * gib, '')
	assert ok_ovf && used_ovf == 6 * 1024 && tot_ovf == 8 * 1024 && err_ovf == ''
	ok_uovf, _, _, err_uovf := admin.resolve_measured_vram_mb(true, u64(max_int) + 1,
		u64(max_int) + 1, 'nvml_out_of_range', false, 0, 0, '')
	assert !ok_uovf && err_uovf == 'nvml_out_of_range'
	ok_ubgt, _, _, err_ubgt := admin.resolve_measured_vram_mb(true, 9000, 8192, 'nvml_out_of_range',
		false, 0, 0, '')
	assert !ok_ubgt && err_ubgt == 'nvml_out_of_range'

	// 5. End-to-end /v1/vram with NVML disabled: falls back to CUDA on GPU builds, 503 otherwise.
	_, mut h := rlc_cov_new_handler(rlc_cov_p0_mock_infer)
	mut st := admin.p3_compat_state(mut h.admin_st)
	cov_reset_p3_compat_state(mut st)
	orig_probe := h.admin_st.nvml_probe
	orig_infra_probe := h.infra_st.nvml_probe
	defer {
		h.admin_st.nvml_probe = orig_probe
		h.infra_st.nvml_probe = orig_infra_probe
	}
	prev_env := os.getenv('ESV_DISABLE_NVML')
	defer {
		if prev_env.len > 0 {
			os.setenv('ESV_DISABLE_NVML', prev_env, true)
		} else {
			os.unsetenv('ESV_DISABLE_NVML')
		}
	}
	os.setenv('ESV_DISABLE_NVML', '1', true)
	mut disabled_probe := &telemetry.NvmlProbe{
		cfg: telemetry.NvmlProbeConfig{
			disable_nvml: true
		}
	}
	assert !disabled_probe.init(0)
	defer {
		disabled_probe.close()
	}
	h.admin_st.nvml_probe = disabled_probe
	h.infra_st.nvml_probe = disabled_probe
	r := h.handle(rlc_cov_get('/v1/vram'))
	if cuda.is_cuda_enabled() && cuda.device_count() > 0 {
		assert r.status_code == 200, 'expected 200 via CUDA fallback on /v1/vram, got ${r.status_code}: ${r.body}'
		m := infra.decode_json_object(r.body) or { panic(err) }
		assert (m['vram_measured'] or { json2.Any(false) }).bool()
		tot := (m['vram_total_mb'] or { json2.Any(0) }).int()
		used := (m['vram_used_mb'] or { json2.Any(0) }).int()
		free_mb := (m['vram_free_mb'] or { json2.Any(0) }).int()
		assert tot > 0 && used >= 0 && used <= tot && free_mb == tot - used
	} else {
		assert r.status_code == 503, 'expected 503 fail-closed on /v1/vram without NVML/CUDA, got ${r.status_code}: ${r.body}'
		assert r.body.contains('vram_unavailable') && r.body.contains('disabled_by_env')
	}
}

fn test_metrics_mtp_desync_skips_distinct_from_batch_skipped_steps_and_alarm_wired() {
	mut nc_eng := &nemochonk.NemoChonkEngine{}
	mut mdl := &qwen4.Qwen4ExpModel{
		active_arch: q4infra.ArchFamilyDescriptor{
			family: .nemochonk
		}
		nc_engine:   nc_eng
	}
	mut cs := config.new_config_store(config.RuntimeConfig{
		draft_mode:   'hybrid'
		draft_tokens: 3
	})
	mut pt := core.new_page_table(32, 256, true, true)
	mut h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		model:    mdl
		dry_run:  true
		infer_fn: fn (_p []u32, _s policy.SamplerParams, _l policy.LoopDecision) srv_http.InferenceResult {
			return srv_http.InferenceResult{}
		}
	})
	h.sched.mtp_skipped_steps = 228
	assert mdl.mtp_desync_skips() == 0
	h.refresh_telemetry_snapshot()
	r_clean := h.handle(rlc_cov_get('/metrics'))
	assert r_clean.status_code == 200
	assert r_clean.body.contains('es_mtp_skipped_steps_total 228'), r_clean.body
	assert r_clean.body.contains('es_mtp_desync_skips_total 0'), r_clean.body
	assert r_clean.body.contains('es_wiring_alarms_total 0'), r_clean.body

	nc_eng.nc.telemetry.mtp_desync_skips = 2
	assert mdl.mtp_desync_skips() == 2
	h.refresh_telemetry_snapshot()
	r_desync := h.handle(rlc_cov_get('/metrics'))
	assert r_desync.status_code == 200
	assert r_desync.body.contains('es_mtp_desync_skips_total 2'), r_desync.body
	assert r_desync.body.contains('mtp_desync_skips_nonzero'), r_desync.body
	assert !r_desync.body.contains('es_wiring_alarms_total 0'), r_desync.body
}
