// Scope: Pure zero-upward-import unit tests for infra float/UTF-8/JSON sanitization,
//        strict Content-Length parsing, request ID sanitization, and SSE framing.
// Targets: sanitize_f32, sanitize_f64, sanitize_utf8, jstr, parse_content_length_strict,
//          sanitize_request_id, format_sse_frame, parse_strict_sse_seq.
// Invariants: NaN/Inf normalize to 0, invalid UTF-8 becomes U+FFFD, strict parsers reject
//             non-digits and overflow, and SSE/request-ID helpers block CRLF injection.
module infra

import contracts
import io
import json2
import math
import net
import net.http
import os
import server.wire
import strings
import sys.telemetry
import tokenizer

fn test_infra_sanitize_floats_utf8_and_jstr() {
	assert sanitize_f64(3.25) == 3.25
	assert sanitize_f64(-0.5) == -0.5
	assert sanitize_f64(math.nan()) == 0.0
	assert sanitize_f64(math.inf(1)) == 0.0
	assert sanitize_f64(math.inf(-1)) == 0.0

	assert sanitize_f32(f32(1.5)) == f32(1.5)
	assert sanitize_f32(f32(math.nan())) == f32(0.0)
	assert sanitize_f32(f32(math.inf(1))) == f32(0.0)
	assert sanitize_f32(f32(math.inf(-1))) == f32(0.0)

	raw_bad := [u8(0x61), 0xff, 0x62].bytestr()
	want_fixed := [u8(0x61), 0xef, 0xbf, 0xbd, 0x62].bytestr()
	assert wire.sanitize_utf8('hello') == 'hello'
	assert wire.sanitize_utf8(raw_bad) == want_fixed

	assert jstr('a"b\\c\nd') == '"a\\"b\\\\c\\nd"'
	bad_json := jstr(raw_bad)
	assert bad_json.starts_with('"') && bad_json.ends_with('"')
	assert bad_json.contains('a') && bad_json.contains('b')
	assert !bad_json.contains([u8(0xff)].bytestr())
}

fn test_infra_parse_content_length_strict() {
	assert (parse_content_length_strict('0') or { panic(err) }) == u64(0)
	assert (parse_content_length_strict(' 42 ') or { panic(err) }) == u64(42)

	for bad in ['', '   ', '-1', '12a', '99999999999999999999', '0'.repeat(21)] {
		if _ := parse_content_length_strict(bad) {
			assert false, 'expected strict content-length rejection for ${bad}'
		}
	}
}

fn test_infra_request_id_and_sse_framing() {
	assert sanitize_request_id('  req_12-a.b:c  ') == 'req_12-a.b:c'
	assert sanitize_request_id('ab\r\ncd ef/gh') == 'abcdefgh'
	assert sanitize_request_id('   ') == ''
	assert sanitize_request_id('x'.repeat(200)).len == 128

	frame := format_sse_frame('msg\r\nx', '{"a":\n1}', 7)
	assert frame == 'id: 7\nevent: msg  x\ndata: {"a": 1}\n\n'

	assert (parse_strict_sse_seq('') or { panic(err) }) == u64(0)
	assert (parse_strict_sse_seq(' 42 ') or { panic(err) }) == u64(42)
	for bad in ['-5', '12x', '999999999999999999999'] {
		if _ := parse_strict_sse_seq(bad) {
			assert false, 'expected strict sse seq rejection for ${bad}'
		}
	}
}

struct InfraSliceReader {
	data []u8
mut:
	pos int
}

fn (mut r InfraSliceReader) read(mut buf []u8) !int {
	if r.pos >= r.data.len {
		return io.Eof{}
	}
	mut n := r.data.len - r.pos
	if n > buf.len {
		n = buf.len
	}
	for i in 0 .. n {
		buf[i] = r.data[r.pos + i]
	}
	r.pos += n
	return n
}

fn test_infra_codec_pool_log_and_route_helpers() {
	assert json_any_is_num(json2.Any(42))
	assert !json_any_is_num(json2.Any('42'))
	assert canonical_json_any(json2.Any({ 'b': json2.Any(2), 'a': json2.Any(1) })) == '{"a":1,"b":2}'
	assert is_strict_float_str('3.14') && !is_strict_float_str('nan')
	assert (parse_strict_i64_any(json2.Any(17)) or { -1 }) == 17
	assert parse_strict_i64_any(json2.Any('nope')) == none

	ir := image_json_resp(.ok, '{"ok":true}')
	assert ir.status_code == 200 && ir.body == '{"ok":true}'
	ie := image_err_resp(.bad_request, 'bad', 'bad_req')
	assert ie.status_code == 400 && ie.body.contains('bad_req')

	mut sb := strings.new_builder(64)
	sse_named_event(mut sb, 'ping', '{"ok":true}')
	assert sb.str().contains('event: ping')

	assert is_allowed_top_key('questions')
	assert !is_allowed_top_key('__evil__')
	assert is_allowed_question_key('prompt') || is_allowed_question_key('type')
	assert !is_allowed_question_key('__evil__')
	assert raw_utf8_complete_len('a😀'.bytes()) == 5
	assert raw_utf8_complete_len([u8(`a`), 0xf0, 0x9f]) == 1

	assert parse_allowed_nets('127.0.0.0/8, bad').len == 1
	ips := resolve_host_ips('127.0.0.1') or { panic(err) }
	assert ips.len >= 1 && ips[0] == '127.0.0.1'

	mdir := os.join_path(os.temp_dir(), 'esv_infra_man_${os.getpid()}')
	os.rmdir_all(mdir) or {}
	os.mkdir_all(mdir) or { panic(err) }
	defer {
		os.rmdir_all(mdir) or {}
	}
	os.write_file(os.join_path(mdir, 'f.txt'), 'ok') or { panic(err) }
	if _ := verify_dir_sha256_manifest(mdir, '0'.repeat(64)) {
		assert false, 'bad manifest must fail'
	}

	d1 := compute_digest128('abc'.bytes())
	d2 := compute_digest128_parts(['a', 'bc'])
	assert d1.hi != 0 || d1.lo != 0
	assert d2.hi != 0 || d2.lo != 0

	assert is_audio_content_part_type('input_audio')
	assert is_media_content_part_type('image_url')
	att := extract_media_attachment({ 'type': json2.Any('image_url'), 'image_url': json2.Any({ 'url': json2.Any('data:image/png;base64,AA==') }) })
	assert att != none
	att2 := extract_media_attachment_with_fps({ 'type': json2.Any('image_url'), 'image_url': json2.Any({ 'url': json2.Any('data:image/png;base64,AA==') }) }, f32(2.0))
	assert att2 != none
	assert parse_reasoning_effort_opt({ 'reasoning_effort': json2.Any('low') }) == 'low'

	assert sanitize_log_f64(math.nan()) == 0.0
	assert sanitize_log_f64(2.5) == 2.5
	assert normalize_s1_qtype('NOUL') == 'noul'
	assert (parse_s1_state_any(json2.Any('ok')) or { '' }) == 'ok'
	if _, _ := parse_s1_noul_criteria('q1', json2.Any('bad')) {
		assert false, 'bad noul criteria must fail'
	}
	assert (parse_s1_score_level_item('q1', 0, json2.Any(123)) or { panic(err) }) == '123'
	if _ := parse_s1_score_level_item('q1', 0, json2.Any(true)) {
		assert false, 'bool score level must fail'
	}

	assert http_read_deadline_ns_from_sec(10) == u64(10_000_000_000)
	assert http_write_timeout_from_sec(10) > 0

	mut pool := new_http_bytes_pool()
	mut br := new_buffered_header_reader(mut pool)
	assert br.leftover_bytes().len == 0
	br.release(mut pool)
	mut r_cap := InfraSliceReader{ data: 'abcdef'.bytes() }
	got_cap, trunc_cap := read_all_capped_ex(mut r_cap, 4, 1_000_000_000_000_000_000) or { panic(err) }
	assert trunc_cap && got_cap.bytestr() == 'abcd'
	mut r_cap2 := InfraSliceReader{ data: 'yz'.bytes() }
	got_init, trunc_init := read_all_capped_with_initial(mut r_cap2, 'wx'.bytes(), 4, 1_000_000_000_000_000_000) or { panic(err) }
	assert !trunc_init && got_init.bytestr() == 'wxyz'

	mut hub := new_admin_event_hub()
	assert hub.seq == 0
	mut ltc := new_live_trace_collector()
	assert ltc.max_symbols > 0
	mut st := new_server_infra_state(LogConfig{}, TransportConfig{}, ServerToolConfig{}, unsafe { nil })
	st.configure_log(LogConfig{ format: 'json', level: 'info' })
	configure_structured_log('json', 'info')
	assert structured_log_enabled_in(st.req_id_state, 'info')
	_ = log_tool_execution_with_box(st.req_id_state, 'req1', 'conv1', 'web_search', true, 5)
	_ = log_http_completion(st.req_id_state, http.Request{ method: .get }, '/health', 'req1', json_resp(.ok, '{}'), u64(0))
	set_conn_request_context(st.req_id_state, 77, 'req-77', http.Request{
		method: .get
		url:    '/health'
	})
	set_conn_sse_outcome_box(st.req_id_state, 77, 200, 'ok')
	set_conn_sse_outcome(st.req_id_state, 78, 201, 'created')
	set_conn_sse_outcome_if_unset(st.req_id_state, 78, 500, 'ignored')
	req_id_ctx, req_ctx := get_conn_request_context(st.req_id_state, 77)
	assert req_id_ctx == 'req-77' && req_ctx.url == '/health'

	st.register_conn_fd(99, 42)
	assert st.conn_fds[99] == 42
	st.unregister_conn_fd(99)
	assert st.get_thread_conn_fd() == -1
	assert st.read_deadline_ns() > 0
	assert st.write_timeout_sec() > 0
	assert st.sse_keepalive_ns() > 0
	assert st.prompt_logprobs_chunk_sz() > 0
	st.record_api_monitor(telemetry.ApiMonitorRecord{ path: '/health', status: 200 })
	assert st.api_monitor_json().contains('/health')
	assert st.infra_telemetry_ports().buffer_acquires >= 0
	mut ran := [false]
	st.run_serialized(fn [mut ran] () { ran[0] = true })
	assert ran[0]

	live_trace_record_hit(mut st, 'route', '/health')
	sp_id, sp_t0 := live_trace_span_enter(mut st, 'route', '/health', u64(1))
	live_trace_span_exit(mut st, sp_id, u64(1), sp_t0)
	assert st.handle_admin_trace_activity(http.Request{ method: .get }, map[string]string{}).status_code == 200
	assert st.handle_admin_trace_treemap(http.Request{ method: .get }, map[string]string{}).status_code == 200
	assert st.handle_admin_trace_account(http.Request{ method: .get }, map[string]string{}).status_code == 200
	assert st.handle_admin_trace_export(http.Request{ method: .get }, map[string]string{}).status_code == 200
	assert st.handle_admin_trace_toggle(http.Request{ method: .get }).status_code == 405
	assert st.handle_api_events(http.Request{ method: .post }, map[string]string{}).status_code == 405
	assert st.handle_answer_now(http.Request{ method: .get }).status_code == 405
	assert st.handle_responses_compact(http.Request{ method: .get }).status_code == 405
	assert st.try_handle_runtime_integration_route(http.Request{ method: .get }, '/nope', map[string]string{}) == none

	lb_dec := eval_request_loop_breaker(mut st, [tokenizer.ChatMessage{ role: 'user', content: 'hi' }])
	assert lb_dec.action == 'pass'
	assert build_loop_hardstop_chat_resp('r1', 'm1', false, lb_dec).status_code == 200
	assert build_loop_hardstop_anthropic_resp('r1', 'm1', lb_dec).status_code == 200

	mut sm := ServerMetrics{}
	sm.record_step_us_ema(1.0, 0.5, 0.2, 0.3)
	sm.sync_dflash_metrics(contracts.DFlashMetricsSnapshot{ total_drafts: 3 })
	assert sm.dflash_drafts_total == 3

	assert responses_err_from('model|invalid_input|bad', 'input').status_code == 400
	assert find_tool_schema_json([tokenizer.ChatTool{ function: tokenizer.ChatToolFunction{ name: 't1', parameters: '{"type":"object"}' } }], 't1') == '{"type":"object"}'
	rep_tcs, _, _ := finalize_tool_calls_with_repair_with_hooks(ToolParserHooks{}, []contracts.ParsedToolCall{}, 'hi', 'stop', []tokenizer.ChatTool{}, []string{})
	assert rep_tcs.len == 0

	mut listener := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	addr := listener.addr() or { panic(err) }
	mut cli := net.dial_tcp(addr.str()) or { panic(err) }
	mut srv := listener.accept() or { panic(err) }
	defer {
		cli.close() or {}
		srv.close() or {}
		listener.close() or {}
	}
	write_http_response(st.req_id_state, mut srv, json_resp(.ok, '{}'), false) or { panic(err) }
	write_http_response_logged(mut srv, json_resp(.ok, '{}'), false, 'ut')
	assert write_sse_headers_logged(mut srv, 'ut')
	assert write_sse_chunk_logged(mut srv, 'data: hi\n\n', 'ut')
	mut chunk_sb := strings.new_builder(16)
	chunk_sb.write_string('data: ok\n\n')
	write_sse_chunk_sb(st.req_id_state, mut srv, mut chunk_sb) or { panic(err) }
	write_sse_end_logged(mut srv, 'ut')
	set_conn_request_context(st.req_id_state, srv.handle, 'req-sse-end', http.Request{})
	defer {
		clear_conn_request_id(st.req_id_state, srv.handle)
	}
	write_sse_end(st.req_id_state, mut srv) or { panic(err) }
	sse_end_st, sse_end_det := get_conn_sse_outcome(st.req_id_state, srv.handle)
	assert sse_end_st == 200 && sse_end_det == ''
	st.record_conn_write_error(mut srv, 'ut')
	n_sent := send_outbound_http_request_fd(mut st, srv.sock.handle, 'GET / HTTP/1.1\r\n\r\n'.bytes(), []u8{}) or { panic(err) }
	assert n_sent > 0
	mut wire_buf := []u8{len: 4096}
	n_read := cli.read(mut wire_buf) or { panic(err) }
	assert wire_buf[..n_read].bytestr().contains('0\r\n\r\n')
}
