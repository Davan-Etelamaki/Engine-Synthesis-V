// Scope: Pure zero-upward-import unit tests for infra float/UTF-8/JSON sanitization,
//        strict Content-Length parsing, request ID sanitization, and SSE framing.
// Targets: sanitize_f32, sanitize_f64, sanitize_utf8, jstr, parse_content_length_strict,
//          sanitize_request_id, format_sse_frame, parse_strict_sse_seq, write_http_response_pooled_ex,
//          strip_connection_hop_by_hop_headers, is_websocket_upgrade, LiveTraceCollector,
//          ServerInfraState.api_monitor_json, ServerInfraState.live_cidr_rules.
// Invariants: NaN/Inf normalize to 0, invalid UTF-8 becomes U+FFFD, strict parsers reject
//             non-digits and overflow, RFC 9110 multi-line Connection preserves protected headers,
//             and lock-free LiveTraceCollector chunks/span ring keep exact accounting under concurrency.
module infra

import contracts
import encoding.base64
import io
import json2
import math
import net
import net.http
import os
import server.security
import server.wire
import strings
import sync
import sync.stdatomic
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
	assert canonical_json_any(json2.Any({
		'b': json2.Any(2)
		'a': json2.Any(1)
	})) == '{"a":1,"b":2}'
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
	att := extract_media_attachment({
		'type':      json2.Any('image_url')
		'image_url': json2.Any({
			'url': json2.Any('data:image/png;base64,AA==')
		})
	})
	assert att != none
	att2 := extract_media_attachment_with_fps({
		'type':      json2.Any('image_url')
		'image_url': json2.Any({
			'url': json2.Any('data:image/png;base64,AA==')
		})
	}, f32(2.0))
	assert att2 != none
	assert parse_reasoning_effort_opt({
		'reasoning_effort': json2.Any('low')
	}) == 'low'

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

fn test_lane_b_pool_trace_store_log_and_tool_delta_fixes() {
	// 1. HttpBytesPool.acquire(>131072) returns empty slice with cap >= want (no leading NULs).
	mut hp := new_http_bytes_pool()
	mut big := hp.acquire(200_000)
	assert big.len == 0 && big.cap >= 200_000
	big << 'GET'.bytes()
	assert big.len == 3 && big.bytestr() == 'GET'

	// 2. TraceChunk.reserved prevents permanent 50k-spin wedge on retry drain.
	mut ltc := new_live_trace_collector_with_caps(8, 2, 4)
	sym_id := ltc.intern_symbol('route', '/health')
	assert sym_id >= 0
	mut ch := ltc.chunks[0]
	ch.events[0] = TraceEncounter{
		sym_id: sym_id
		ts_ms:  1234
	}
	ch.state = live_trace_chunk_full
	ch.write_idx = u64(ch.cap)
	ch.reserved = 1
	ch.committed = 1
	snap := ltc.snapshot_activity_at('all', 60_000, 2000)
	assert snap.total_hits == 1
	assert ch.state == live_trace_chunk_empty
	assert ch.reserved == 0 && ch.write_idx == 0 && ch.committed == 0
	assert live_trace_fnv1a_pair('route', '/health') == live_trace_fnv1a_pair('route', '/health')

	// 3. ResponseStateStore rejects entries > max_bytes, defaults created_at, counts all fields.
	mut rs := new_response_state_store()
	rs.max_bytes = 600
	ok_rec := StoredResponse{
		id:          'r_ok'
		model:       'm'
		status:      'completed'
		output_text: 'hi'
		created_at:  0
	}
	rs.put(&ok_rec)
	got_ok := rs.get('r_ok') or { panic('expected r_ok stored') }
	assert got_ok.created_at > 0
	big_rec := StoredResponse{
		id:                'r_big'
		status:            'incomplete'
		incomplete_reason: 'x'.repeat(700)
		owner_key_hash:    'h'.repeat(16)
		media:             [MediaAttachment{ kind: 'image', url: 'u', detail: 'high' }]
	}
	assert estimate_stored_response_bytes(&big_rec) > 700 + 256
	rs.put(&big_rec)
	assert rs.get('r_big') == none
	assert rs.get('r_ok') != none
	// Replacing an existing entry with an oversized payload removes the stale entry.
	big_replace := StoredResponse{
		id:                'r_ok'
		incomplete_reason: 'y'.repeat(700)
	}
	rs.put(&big_replace)
	assert rs.get('r_ok') == none
	assert rs.total_bytes == 0

	// 4. set_conn_request_context strips req.data and deletes conn_ids when req_id empty.
	mut box := new_request_id_state_box()
	set_conn_request_context(box, 12, 'req-12', http.Request{
		url:  '/v1/chat/completions'
		data: 'large-request-body'
	})
	id1, rq1 := get_conn_request_context(box, 12)
	assert id1 == 'req-12' && rq1.url == '/v1/chat/completions' && rq1.data == ''
	set_conn_request_context(box, 12, '', http.Request{
		url:  '/v1/models'
		data: 'ignored-body'
	})
	id2, rq2 := get_conn_request_context(box, 12)
	assert id2 == '' && rq2.url == '/v1/models' && rq2.data == ''
	assert 12 !in box.st.conn_ids

	// 5. StreamedToolArgState tracks raw blank/non-blank, split backslashes, and scalar coercion.
	hooks := ToolParserHooks{
		normalize_tool_args_json_fn: fn (args map[string]string, _ string) string {
			v := args['count'] or { '0' }
			return '{"count":${v}}'
		}
	}
	mut sas := StreamedToolArgState{}
	mut out_sb := strings.new_builder(128)
	out_sb.write_u8(`{`)
	out_sb.write_string(advance_streamed_tool_arg_with_hooks(hooks, mut sas, &contracts.ToolCallDelta{
		arg_key:   'path'
		arg_delta: 'C:'
	}, ''))
	out_sb.write_string(advance_streamed_tool_arg_with_hooks(hooks, mut sas, &contracts.ToolCallDelta{
		arg_key:   'path'
		arg_delta: '\\'
	}, ''))
	out_sb.write_string(advance_streamed_tool_arg_with_hooks(hooks, mut sas, &contracts.ToolCallDelta{
		arg_key:     'raw'
		arg_delta:   '   '
		is_raw_json: true
	}, ''))
	out_sb.write_string(advance_streamed_tool_arg_with_hooks(hooks, mut sas, &contracts.ToolCallDelta{
		arg_key:     'raw'
		arg_delta:   ' '
		is_raw_json: true
	}, ''))
	out_sb.write_string(advance_streamed_tool_arg_with_hooks(hooks, mut sas, &contracts.ToolCallDelta{
		arg_key:   'count'
		arg_delta: '4'
	}, '{"properties":{"count":{"type":"integer"}}}'))
	out_sb.write_string(advance_streamed_tool_arg_with_hooks(hooks, mut sas, &contracts.ToolCallDelta{
		arg_key:   'count'
		arg_delta: '2'
	}, '{"properties":{"count":{"type":"integer"}}}'))
	out_sb.write_string(closing_tool_args_fragment_with_hooks(hooks, &sas, '{"properties":{"count":{"type":"integer"}}}'))
	built_args := out_sb.str()
	assert built_args == '{"path":"C:\\\\","raw":    null,"count":42}', 'got ${built_args}'
	mut raw_odd := StreamedToolArgState{
		cur_key:  's'
		cur_val:  '\x00STREAM'
		cur_args: 'abc\\'
	}
	assert closing_tool_args_fragment_with_hooks(hooks, &raw_odd, '') == '\\"}'

	// 6. ServerInfraState default does not allocate a cancel pipe; RobotsTxtCache caps disallowed at 256.
	def_st := ServerInfraState{}
	assert def_st.cancel_pipe == unsafe { nil }
	mut st := new_server_infra_state(LogConfig{}, TransportConfig{}, ServerToolConfig{}, unsafe { nil })
	assert st.cancel_pipe == unsafe { nil }
	st.close_all()
	mut rc := RobotsTxtCache{}
	mut rob_sb := strings.new_builder(4096)
	rob_sb.write_string('User-agent: *\n')
	for i in 0 .. 300 {
		rob_sb.write_string('Disallow: /p${i}\n')
	}
	rc.put('https://example.com', rob_sb.str(), 10)
	assert rc.entries['https://example.com'].disallowed.len == 256

	// 7. SSE detection checks non-POST and extra_body.stream; finalize_sse_stream honors !write_ok.
	is_get_sse, _ := detect_streaming_sse_request(http.Request{
		method: .get
		data:   '{"stream":true}'
	}, '/v1/chat/completions')
	assert !is_get_sse
	is_eb_sse, _ := detect_streaming_sse_request(http.Request{
		method: .post
		data:   '{"extra_body":{"stream":true}}'
	}, '/v1/chat/completions')
	assert is_eb_sse
	mut emit := SseEmitState{
		headers_sent: true
		ended:        false
		write_ok:     false
	}
	mut dummy_conn := net.TcpConn{}
	finalize_sse_stream(mut dummy_conn, mut emit)
	assert !emit.ended

	// 8. Admin event diff + publish stays atomic with monotonic seq.
	st.admin_events.last_state_sig = ''
	observe_live_admin_events(mut st, 1, 'm1', 0, 0, 0, 0, 0, 0)
	observe_live_admin_events(mut st, 1, 'm1', 1, 0, 5, 2, 0, 0)
	observe_live_admin_events(mut st, 1, 'm2', 1, 0, 5, 2, 0, 0)
	cur_seq, _, _, evs := admin_events_since(mut st, 0, false)
	assert cur_seq == 2 && evs.len == 2 && evs[0].kind == 'changed' && evs[1].kind == 'index'
}

fn test_serve_tcp_conn_status() {
	mut st := new_server_infra_state(LogConfig{}, TransportConfig{
		read_deadline_sec: 2
		write_timeout_sec: 2
	}, ServerToolConfig{}, unsafe { nil })
	defer {
		st.close_all()
	}
	st.check_loopback_fn = fn (req http.Request, path string) bool {
		_ = req
		_ = path
		return true
	}
	st.check_scoped_auth_fn = fn (req http.Request, path string) (bool, http.Status, string) {
		_ = req
		_ = path
		return true, .ok, ''
	}
	st.handle_request_fn = fn (req http.Request, peer_ip string, already_admitted bool) http.Response {
		_ = peer_ip
		_ = already_admitted
		if req.url == '/health' {
			return json_resp(.ok, '{"ok":true}')
		}
		return json_resp(.not_found, '{"error":"not_found"}')
	}

	mut listener := net.listen_tcp(.ip, '127.0.0.1:0')!
	defer {
		listener.close() or {}
	}
	port := listener.addr()!.port()!
	addr := '127.0.0.1:${port}'

	// Valid keep-alive pair exercises req_count == 0 and req_count > 0 read paths.
	mut cli1 := net.dial_tcp(addr)!
	defer {
		cli1.close() or {}
	}
	mut srv1 := listener.accept()!
	cli1.write_string('GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\nGET /missing HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n')!
	status1 := serve_tcp_conn_status(mut st, mut srv1)
	assert status1 == 404
	mut buf1 := []u8{len: 2048}
	mut resp1_sb := strings.new_builder(512)
	for {
		n1 := cli1.read(mut buf1) or { break }
		if n1 <= 0 {
			break
		}
		resp1_sb.write_string(buf1[..n1].bytestr())
	}
	resp1 := resp1_sb.str()
	assert resp1.contains('200 OK') && resp1.contains('{"ok":true}')
	assert resp1.contains('404 Not Found') && resp1.contains('{"error":"not_found"}')

	// Malformed request returns 400 and exercises drain_before_close_checked -> drain_before_close.
	mut cli2 := net.dial_tcp(addr)!
	defer {
		cli2.close() or {}
	}
	mut srv2 := listener.accept()!
	cli2.write_string('BAD\r\n\r\n')!
	status2 := serve_tcp_conn_status(mut st, mut srv2)
	assert status2 == 400
	mut buf2 := []u8{len: 1024}
	n2 := cli2.read(mut buf2) or { 0 }
	resp2 := buf2[..n2].bytestr()
	assert resp2.contains('400 Bad Request')
}

fn test_smart_cooldown_prompt_template_sha_and_holdback_reuse() {
	// 1. Smart cooldown excludes 400/422 and caller-auth 401, keeps 404/408/429/5XX,
	//    restricts 401 tripping to operator health probes, and protects single-deployment pools.
	assert !should_trip_backend_cooldown(400, 3)
	assert !should_trip_backend_cooldown(422, 3)
	assert !should_trip_backend_cooldown(403, 3)
	assert !should_trip_backend_cooldown(401, 2)
	assert !should_trip_backend_cooldown_ex(401, 2, false)
	assert should_trip_backend_cooldown_ex(401, 2, true)
	assert !should_trip_backend_cooldown_ex(401, 1, true)
	assert !should_trip_backend_cooldown(503, 1)
	assert !should_trip_backend_cooldown(429, 0)
	assert should_trip_backend_cooldown(404, 2)
	assert should_trip_backend_cooldown(408, 2)
	assert should_trip_backend_cooldown(429, 2)
	assert should_trip_backend_cooldown(502, 2)
	assert should_trip_backend_cooldown_ex(404, 2, true)
	assert should_trip_backend_cooldown_ex(408, 2, true)
	assert should_trip_backend_cooldown_ex(429, 2, true)

	mut pool := OutboundConnPool{}
	k1 := OutboundPoolKey{
		scheme: 'http'
		host:   '127.0.0.1'
		port:   9001
	}
	k1_pol2 := OutboundPoolKey{
		scheme:     'http'
		host:       '127.0.0.1'
		port:       9001
		policy_key: 'alt'
	}
	k2 := OutboundPoolKey{
		scheme: 'http'
		host:   '127.0.0.1'
		port:   9002
	}
	k_v6 := OutboundPoolKey{
		scheme: 'http'
		host:   '::1'
		port:   9003
	}
	assert backend_cooldown_key(k_v6) == 'http://[::1]:9003'
	mut c1 := &net.TcpConn{}
	mut c1b := &net.TcpConn{}
	mut c2 := &net.TcpConn{}
	mut infra_st := new_server_infra_state(LogConfig{}, TransportConfig{}, ServerToolConfig{},
		unsafe { nil })
	pool.return_idle_conn(mut infra_st, k1, mut c1, 100, true)
	pool.return_idle_conn(mut infra_st, k1_pol2, mut c1b, 100, true)
	// Two policy variants of the SAME backend must still count as 1 distinct backend (no self-eject).
	assert !pool.record_backend_status(k1, 429, 0, 100, 1000)
	assert !pool.record_backend_status(k1, 422, 2, 100, 1000)
	assert !pool.record_backend_status(k1, 401, 2, 100, 1000)
	assert !pool.record_backend_status(k1, 429, 1, 100, 1000)
	assert pool.record_backend_status(k1, 429, 2, 100, 1000)
	// Single distinct backend is protected from self-ejection in take_idle_conn.
	assert pool.take_idle_conn(k1, 200) != none
	pool.return_idle_conn(mut infra_st, k1, mut c1, 200, true)
	pool.return_idle_conn(mut infra_st, k2, mut c2, 200, true)
	assert pool.take_idle_conn(k1, 250) == none, 'cooled-down host must be skipped when peer exists'
	assert pool.take_idle_conn(k1, 1200) != none, 'cooldown expiry restores host'
	pool.return_idle_conn(mut infra_st, k1, mut c1, 1200, true)
	// Caller-auth 401 must NOT cool down k1 even when peer k2 exists.
	assert !pool.record_backend_status(k1, 401, 2, 1200, 1000)
	assert pool.take_idle_conn(k1, 1250) != none, 'caller 401 must not trip shared backend cooldown'
	pool.return_idle_conn(mut infra_st, k1, mut c1, 1250, true)
	// Explicit operator health probe 401 trips cooldown when peer exists.
	assert pool.record_backend_status_ex(k1, 401, 2, 1300, 1000, true)
	assert pool.take_idle_conn(k1, 1350) == none, 'operator probe 401 must cool down backend'
	assert pool.take_idle_conn(k1, 2300) != none, 'operator probe 401 cooldown expiry restores host'
	// i64 deadline saturation and earliest-expiring eviction at outbound_cooldown_max_hosts.
	assert pool.record_backend_status(k_v6, 503, 2, outbound_max_i64 - 10, 500)
	assert pool.cooldown_until['http://[::1]:9003'] == outbound_max_i64
	for i in 0 .. outbound_cooldown_max_hosts + 2 {
		ki := OutboundPoolKey{
			scheme: 'http'
			host:   '10.0.${i / 200}.${i % 200}'
			port:   8000
		}
		assert pool.record_backend_status(ki, 502, 2, 1000, 100 + i64(i))
	}
	assert pool.cooldown_until.len == outbound_cooldown_max_hosts
	assert 'http://10.0.0.0:8000' !in pool.cooldown_until, 'earliest-expiring deadline must be evicted first'
	assert 'http://[::1]:9003' in pool.cooldown_until, 'saturated max deadline must remain retained'

	// 2. prompt_template_sha returns 8 lowercase hex chars with zero raw template text,
	//    and text format strips CRLF from method/path.
	assert prompt_template_sha('') == ''
	tsha := prompt_template_sha('secret_tool_schema|json_object|true')
	assert tsha.len == 8
	for ch in tsha.bytes() {
		assert (ch >= `0` && ch <= `9`) || (ch >= `a` && ch <= `f`)
	}
	mut box := new_request_id_state_box()
	configure_structured_log_with_cfg(mut box, 'json', 'info', 'json', false)
	ev_line := log_structured_event_with_box(box, &StructuredLogEvent{
		event:               'gen'
		request_id:          'r-sha'
		prompt_tokens:       10
		completion_tokens:   4
		prompt_template_sha: tsha
	})
	assert ev_line.contains('"prompt_template_sha":"${tsha}"')
	assert !ev_line.contains('secret_tool_schema')
	mut txt_box := new_request_id_state_box()
	configure_structured_log_with_cfg(mut txt_box, 'text', 'info', 'text', false)
	txt_line := log_structured_event_with_box(txt_box, &StructuredLogEvent{
		event:      'http_request'
		request_id: 'r-crlf'
		method:     'GET\r\nINJ'
		path:       '/health\nEVIL'
		status:     200
	})
	assert !txt_line.contains('\r') && !txt_line.contains('\n')

	// 3. BoundedStreamHoldbackParser reuses builders accurately across split markers & stop strings.
	mut hp := new_bounded_stream_holdback_parser(StreamHoldbackConfig{
		stop_strs: ['<END>']
	})
	d1 := hp.feed('hi <th')
	d2 := hp.feed('ink>reason</thi')
	d3 := hp.feed('nk>ans<E')
	d4 := hp.feed('ND>ignored')
	df := hp.flush()
	assert '${d1.content}${d2.content}${d3.content}${d4.content}${df.content}' == 'hi ans'
	assert '${d1.reasoning}${d2.reasoning}${d3.reasoning}${d4.reasoning}${df.reasoning}' == 'reason'
	assert d4.stopped && d4.matched_stop == '<END>'
}

fn test_6r_pooled_response_render_and_api_monitor_cache() {
	// 1. Pooled response rendering uses render_into_sb without Header.render temp Builder.
	mut ln := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	defer {
		ln.close() or { panic(err) }
	}
	addr := ln.addr() or { panic(err) }
	port := addr.port() or { panic(err) }
	srv_t := spawn fn [mut ln] () {
		mut sconn := ln.accept() or { return }
		defer {
			sconn.close() or { panic(err) }
		}
		mut pool := new_server_buffer_pool()
		box := new_request_id_state_box()
		mut hdr := http.new_header()
		hdr.set(.content_type, 'application/json')
		hdr.set(.connection, 'keep-alive')
		hdr.add_custom('X-Test', 'ok') or { panic(err) }
		r1 := http.Response{
			http_version: '1.1'
			status_code:  200
			status_msg:   'OK'
			header:       hdr
			body:         '{"ok":true}'
		}
		write_http_response_pooled_ex(box, mut sconn, mut pool, r1, false, false) or { panic(err) }
		mut hdr2 := http.new_header(key: .content_type, value: 'text/plain')
		hdr2.add_custom('X-Large', 'z'.repeat(420)) or { panic(err) }
		r2 := http.Response{
			http_version: '1.1'
			status_code:  200
			status_msg:   'OK'
			header:       hdr2
			body:         'abcdef'
		}
		write_http_response_pooled_ex(box, mut sconn, mut pool, r2, true, true) or { panic(err) }
		acq, hits, rel, _ := pool.stats()
		assert acq == 2 && hits == 1 && rel == 2
	}()
	mut cli := net.dial_tcp('127.0.0.1:${port}') or { panic(err) }
	defer {
		cli.close() or { panic(err) }
	}
	mut buf := [4096]u8{}
	mut wire_out := ''
	for {
		n := cli.read(mut buf[..]) or { break }
		if n <= 0 {
			break
		}
		wire_out += buf[..n].bytestr()
	}
	srv_t.wait()
	r1_end := wire_out.index('{"ok":true}') or { panic('missing r1 body') }
	r1_wire := wire_out[..r1_end + '{"ok":true}'.len]
	r2_wire := wire_out[r1_end + '{"ok":true}'.len..]
	assert r1_wire.contains('HTTP/1.1 200 OK\r\n')
	assert r1_wire.contains('Connection: close\r\n')
	assert !r1_wire.contains('Connection: keep-alive\r\n')
	assert r1_wire.contains('Content-Length: 11\r\n\r\n{"ok":true}')
	assert r1_wire.contains('X-Test: ok\r\n')
	assert r2_wire.contains('X-Large: ${'z'.repeat(420)}\r\n')
	assert r2_wire.contains('Content-Length: 6\r\nConnection: keep-alive\r\n\r\n')
	assert !r2_wire.contains('abcdef')

	// 2. Empty live_cidr_rules skips clone; api_monitor_json caches and invalidates on append, direct record, wrap, and reset.
	mut st := new_server_infra_state(LogConfig{}, TransportConfig{}, ServerToolConfig{},
		unsafe { nil })
	st.api_monitor = telemetry.new_api_monitor_ring(2)
	assert st.live_cidr_rules().len == 0
	assert st.api_monitor_json() == '{"capacity":2,"dropped":0,"records":[]}'
	st.record_api_monitor(telemetry.ApiMonitorRecord{
		request_id: 'a1'
		method:     'GET'
		path:       '/health'
		status:     200
		latency_ms: 1.0
		ts_unix:    10
	})
	j1 := st.api_monitor_json()
	j2 := st.api_monitor_json()
	assert j1 == j2 && j1.contains('"id":"a1"')
	assert voidptr(j1.str) == voidptr(j2.str), 'expected cached api_monitor_json hit'
	st.api_monitor.record(telemetry.ApiMonitorRecord{
		request_id: 'a2'
		method:     'GET'
		path:       '/metrics'
		status:     200
		latency_ms: 2.0
		ts_unix:    11
	})
	j3 := st.api_monitor_json()
	assert j3.contains('"id":"a1"') && j3.contains('"id":"a2"')
	st.record_api_monitor(telemetry.ApiMonitorRecord{
		request_id: 'a3'
		method:     'POST'
		path:       '/v1/models'
		status:     200
		latency_ms: 3.0
		ts_unix:    12
	})
	j4 := st.api_monitor_json()
	assert j4.contains('"dropped":1') && !j4.contains('"id":"a1"') && j4.contains('"id":"a3"')
	// Reset with same (cap, len, dropped) invalidates cached JSON.
	st.api_monitor.records = [
		telemetry.ApiMonitorRecord{
			request_id: 'r0'
			method:     'GET'
			path:       '/ping'
			status:     200
			latency_ms: 0.2
			ts_unix:    99
		},
		telemetry.ApiMonitorRecord{
			request_id: 'r1'
			method:     'GET'
			path:       '/ping'
			status:     200
			latency_ms: 0.3
			ts_unix:    100
		},
	]
	j5 := st.api_monitor_json()
	assert j5.contains('"id":"r0"') && !j5.contains('"id":"a3"')
}

fn test_rfc9110_multiline_connection_and_multi_upgrade_loopback() {
	// 1. Unit checks for multi-line Connection and conflicting/multi Upgrade lines.
	valid_key := base64.encode([]u8{len: 16, init: u8(0x42)})
	mut ws_ok := http.Request{
		method: .get
		url:    '/v1/responses'
		header: http.new_header()
	}
	ws_ok.header.add(.upgrade, 'websocket')
	ws_ok.header.add(.connection, 'X-Benign')
	ws_ok.header.add(.connection, 'keep-alive, Upgrade')
	ws_ok.header.add_custom('Sec-WebSocket-Version', '13') or { panic(err) }
	ws_ok.header.add_custom('Sec-WebSocket-Key', valid_key) or { panic(err) }
	assert is_websocket_upgrade(ws_ok, '/v1/responses')

	mut ws_close := ws_ok
	ws_close.header = ws_ok.header
	ws_close.header.add(.connection, 'close')
	assert !is_websocket_upgrade(ws_close, '/v1/responses')

	mut ws_multi_up := ws_ok
	ws_multi_up.header = ws_ok.header
	ws_multi_up.header.add(.upgrade, 'h2c')
	assert !is_websocket_upgrade(ws_multi_up, '/v1/responses')

	mut ws_dup_up := ws_ok
	ws_dup_up.header = ws_ok.header
	ws_dup_up.header.add(.upgrade, 'websocket')
	assert !is_websocket_upgrade(ws_dup_up, '/v1/responses')

	mut ws_conflict_single := http.Request{
		method: .get
		url:    '/v1/responses'
		header: http.new_header()
	}
	ws_conflict_single.header.add(.upgrade, 'websocket, h2c')
	ws_conflict_single.header.add(.connection, 'Upgrade')
	ws_conflict_single.header.add_custom('Sec-WebSocket-Version', '13') or { panic(err) }
	ws_conflict_single.header.add_custom('Sec-WebSocket-Key', valid_key) or { panic(err) }
	assert !is_websocket_upgrade(ws_conflict_single, '/v1/responses')

	// 1b. Direct assertions for header_values_have_token and strip_connection_hop_by_hop_headers.
	mut tok_hdr := http.new_header()
	assert !header_values_have_token(tok_hdr, .connection, 'close')
	tok_hdr.add(.connection, '  , X-Custom-Hop , Keep-Alive ')
	tok_hdr.add(.connection, 'CLOSE, Mcp-Session-Id, Connection, X-Other-Hop')
	tok_hdr.add_custom('X-Custom-Hop', 'drop-a') or { panic(err) }
	tok_hdr.add_custom('x-other-hop', 'drop-b') or { panic(err) }
	tok_hdr.add_custom('X-End-To-End', 'keep-e2e') or { panic(err) }
	tok_hdr.add_custom('Mcp-Session-Id', 's1') or { panic(err) }
	tok_hdr.add_custom('Mcp-Session-Id', 's2') or { panic(err) }
	assert header_values_have_token(tok_hdr, .connection, 'keep-alive')
	assert header_values_have_token(tok_hdr, .connection, 'close')
	assert header_values_have_token(tok_hdr, .connection, 'mcp-session-id')
	assert !header_values_have_token(tok_hdr, .connection, 'upgrade')
	assert !header_values_have_token(tok_hdr, .connection, '')
	stripped_names := strip_connection_hop_by_hop_headers(mut tok_hdr)
	assert stripped_names == ['x-custom-hop', 'x-other-hop']
	assert tok_hdr.custom_values('X-Custom-Hop').len == 0
	assert tok_hdr.custom_values('X-Other-Hop').len == 0
	assert tok_hdr.custom_values('X-End-To-End') == ['keep-e2e']
	assert tok_hdr.custom_values('Mcp-Session-Id') == ['s1', 's2']
	assert tok_hdr.values(.connection).len == 2

	// 2. Raw loopback TCP test: 2-line Connection strips both nominated hop-by-hop headers,
	//    preserves Authorization & X-Keep, honors close on line 2, and rejects multi-Upgrade.
	mut st := new_server_infra_state(LogConfig{}, TransportConfig{
		read_deadline_sec: 2
		write_timeout_sec: 2
	}, ServerToolConfig{}, unsafe { nil })
	defer {
		st.close_all()
	}
	st.check_loopback_fn = fn (_req http.Request, _path string) bool {
		return true
	}
	st.check_scoped_auth_fn = fn (_req http.Request, _path string) (bool, http.Status, string) {
		return true, .ok, ''
	}
	st.handle_request_fn = fn (req http.Request, _peer_ip string, _admitted bool) http.Response {
		has_benign := req.header.custom_values('X-Benign').len > 0
		has_secret := req.header.custom_values('X-Hop-Secret').len > 0
		has_keep := req.header.custom_values('X-Keep').len == 1
		has_auth := req.header.values(.authorization).len == 1
		has_pauth := req.header.custom_values('Proxy-Authorization').len == 1
		has_api_key := req.header.custom_values('X-Api-Key').len == 1
		has_cookie := req.header.values(.cookie).len == 1
		has_ct := req.header.values(.content_type).len == 1
		has_origin := req.header.values(.origin).len == 1
		has_xff := req.header.custom_values('X-Forwarded-For').len == 1
		has_mcp_sid := req.header.custom_values('Mcp-Session-Id').len == 2
		has_conn_hdr := req.header.values(.connection).len > 0
		mut resp := json_resp(.ok, '{"benign":${has_benign},"secret":${has_secret},"keep":${has_keep},"auth":${has_auth},"pauth":${has_pauth},"apikey":${has_api_key},"cookie":${has_cookie},"ct":${has_ct},"origin":${has_origin},"xff":${has_xff},"mcpsid":${has_mcp_sid},"conn":${has_conn_hdr},"path":${jstr(req.url)}}')
		if req.url == '/resp-conflict' {
			resp.header.add(.connection, 'keep-alive')
			resp.header.add(.connection, 'close')
		}
		return resp
	}

	mut listener := net.listen_tcp(.ip, '127.0.0.1:0')!
	defer {
		listener.close() or {}
	}
	addr := '127.0.0.1:${listener.addr()!.port()!}'

	// 2a. 2-line Connection: X-Benign + Connection: close, connection, X-Hop-Secret, and protected headers.
	mut cli1 := net.dial_tcp(addr)!
	defer {
		cli1.close() or {}
	}
	mut srv1 := listener.accept()!
	raw1 := 'GET /hop HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: X-Benign, connection, x-api-key, cookie, content-type, Mcp-Session-Id\r\nConnection: close, X-Hop-Secret, Authorization, Proxy-Authorization, Origin, X-Forwarded-For\r\nX-Benign: drop1\r\nX-Hop-Secret: drop2\r\nX-Keep: keep-val\r\nAuthorization: Bearer ok\r\nProxy-Authorization: Basic ok\r\nX-Api-Key: k1\r\nCookie: sid=1\r\nContent-Type: application/json\r\nOrigin: http://127.0.0.1\r\nX-Forwarded-For: 127.0.0.1\r\nMcp-Session-Id: s1\r\nMcp-Session-Id: s2\r\n\r\n'
	cli1.write_string(raw1)!
	st1 := serve_tcp_conn_status(mut st, mut srv1)
	assert st1 == 200
	mut buf1 := []u8{len: 2048}
	mut out1 := strings.new_builder(512)
	for {
		n := cli1.read(mut buf1) or { break }
		if n <= 0 {
			break
		}
		out1.write_string(buf1[..n].bytestr())
	}
	resp1 := out1.str()
	assert resp1.contains('200 OK'), 'expected 200 OK, got ${resp1}'
	assert resp1.contains('Connection: close'), '2nd Connection line close must force Connection: close, got ${resp1}'
	assert resp1.contains('"benign":false')
	assert resp1.contains('"secret":false')
	assert resp1.contains('"keep":true')
	assert resp1.contains('"auth":true')
	assert resp1.contains('"pauth":true')
	assert resp1.contains('"apikey":true')
	assert resp1.contains('"cookie":true')
	assert resp1.contains('"ct":true')
	assert resp1.contains('"origin":true')
	assert resp1.contains('"xff":true')
	assert resp1.contains('"mcpsid":true')
	assert resp1.contains('"conn":true')

	// 2a2. Conflicting resp.header Connection lines collapse to a single Connection: close.
	mut cli1b := net.dial_tcp(addr)!
	defer {
		cli1b.close() or {}
	}
	mut srv1b := listener.accept()!
	cli1b.write_string('GET /resp-conflict HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n')!
	st1b := serve_tcp_conn_status(mut st, mut srv1b)
	assert st1b == 200
	mut buf1b := []u8{len: 2048}
	mut out1b := strings.new_builder(256)
	for {
		n := cli1b.read(mut buf1b) or { break }
		if n <= 0 {
			break
		}
		out1b.write_string(buf1b[..n].bytestr())
	}
	resp1b := out1b.str()
	assert resp1b.count('Connection:') == 1, 'expected single Connection header line, got ${resp1b}'
	assert resp1b.contains('Connection: close\r\n')
	assert !resp1b.contains('Connection: keep-alive')

	// 2b. Multi-Upgrade fixture on /v1/responses must NOT upgrade to 101.
	mut cli2 := net.dial_tcp(addr)!
	defer {
		cli2.close() or {}
	}
	mut srv2 := listener.accept()!
	raw2 := 'GET /v1/responses HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nUpgrade: h2c\r\nConnection: X-Benign\r\nConnection: Upgrade, close\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: ${valid_key}\r\n\r\n'
	cli2.write_string(raw2)!
	st2 := serve_tcp_conn_status(mut st, mut srv2)
	assert st2 == 200, 'multi-Upgrade must fall through instead of 101, got ${st2}'
	mut buf2 := []u8{len: 2048}
	mut out2 := strings.new_builder(256)
	for {
		n := cli2.read(mut buf2) or { break }
		if n <= 0 {
			break
		}
		out2.write_string(buf2[..n].bytestr())
	}
	resp2 := out2.str()
	assert !resp2.contains('101 Switching') && resp2.contains('Connection: close')
}

fn test_live_trace_lockfree_chunks_and_span_ring_stress() {
	// 1. Non-rollover multi-thread span ring stress + concurrent snapshot reader.
	mut c := new_live_trace_collector_with_caps(64, 16, 16)
	c.rewind_threshold_ns = 0
	n_threads := 8
	per_thread := 400
	mut sym_ids := []int{cap: n_threads}
	for t in 0 .. n_threads {
		sid := c.intern_symbol('route', '/stress/${t}')
		assert sid >= 0
		sym_ids << sid
	}
	mut reader_done := stdatomic.new_atomic[bool](false)
	mut reader_wg := sync.new_waitgroup()
	reader_wg.add(1)
	spawn fn [mut c, mut reader_wg, mut reader_done, n_threads, per_thread] () {
		defer {
			reader_wg.done()
		}
		mut reads := 0
		for !reader_done.load() || reads < 10 {
			snaps := c.snapshot_spans()
			for sp in snaps {
				assert sp.tid < u64(n_threads)
				seq := sp.start_ns - (u64(1_000_000) + sp.tid * u64(10_000))
				assert seq < u64(per_thread)
				want_dur := u64(5_000) + sp.tid * u64(100) + seq
				assert sp.duration_ns == want_dur, 'torn/corrupt span detected: ${sp}'
			}
			reads++
		}
	}()
	mut writer_wg := sync.new_waitgroup()
	writer_wg.add(n_threads)
	for t in 0 .. n_threads {
		sid := sym_ids[t]
		spawn fn [mut c, mut writer_wg, t, sid, per_thread] () {
			defer {
				writer_wg.done()
			}
			tid := u64(t)
			for i in 0 .. per_thread {
				start := u64(1_000_000) + tid * u64(10_000) + u64(i)
				dur := u64(5_000) + tid * u64(100) + u64(i)
				assert c.span_record_window(sid, tid, start, start + dur)
			}
		}()
	}
	writer_wg.wait()
	reader_done.store(true)
	reader_wg.wait()

	all_spans := c.snapshot_spans()
	want_total := n_threads * per_thread
	assert all_spans.len == want_total, 'expected ${want_total} spans, got ${all_spans.len}'
	assert stdatomic.load_u64(&c.dropped_spans) == 0
	mut seen := map[u64]bool{}
	for sp in all_spans {
		seq := sp.start_ns - (u64(1_000_000) + sp.tid * u64(10_000))
		key := sp.tid * u64(per_thread) + seq
		assert key !in seen, 'duplicate span key ${key}'
		seen[key] = true
		assert sp.sym_id == sym_ids[int(sp.tid)]
		assert sp.duration_ns == u64(5_000) + sp.tid * u64(100) + seq
	}
	assert seen.len == want_total

	// 2. Rollover stress (> span_cap = 4096): exact retained + dropped_spans == total, zero corrupt.
	mut c_roll := new_live_trace_collector_with_caps(32, 16, 16)
	c_roll.rewind_threshold_ns = 0
	roll_sid := c_roll.intern_symbol('route', '/rollover')
	assert roll_sid >= 0
	roll_per := 800
	mut rwg := sync.new_waitgroup()
	rwg.add(n_threads)
	for t in 0 .. n_threads {
		spawn fn [mut c_roll, mut rwg, t, roll_sid, roll_per] () {
			defer {
				rwg.done()
			}
			tid := u64(t)
			for i in 0 .. roll_per {
				start := u64(2_000_000) + tid * u64(10_000) + u64(i)
				dur := u64(7_000) + tid * u64(100) + u64(i)
				_ = c_roll.span_record_window(roll_sid, tid, start, start + dur)
			}
		}()
	}
	rwg.wait()
	roll_spans := c_roll.snapshot_spans()
	roll_total := u64(n_threads * roll_per)
	roll_dropped := stdatomic.load_u64(&c_roll.dropped_spans)
	assert roll_spans.len == c_roll.span_cap
	assert u64(roll_spans.len) + roll_dropped == roll_total, 'retained ${roll_spans.len} + dropped ${roll_dropped} != ${roll_total}'
	for sp in roll_spans {
		assert sp.sym_id == roll_sid && sp.tid < u64(n_threads)
		seq := sp.start_ns - (u64(2_000_000) + sp.tid * u64(10_000))
		assert seq < u64(roll_per)
		assert sp.duration_ns == u64(7_000) + sp.tid * u64(100) + seq
	}

	// 3. Multi-thread chunk pool stress (no global active_chunk cursor) + concurrent snapshot reader.
	mut c_hits := new_live_trace_collector_with_caps(32, 8, 8)
	hit_per := 250
	mut hit_reader_done := stdatomic.new_atomic[bool](false)
	mut hrwg := sync.new_waitgroup()
	hrwg.add(1)
	spawn fn [mut c_hits, mut hrwg, mut hit_reader_done] () {
		defer {
			hrwg.done()
		}
		mut prev_total := i64(0)
		mut reads := 0
		for !hit_reader_done.load() || reads < 10 {
			snap := c_hits.snapshot_activity_at('all', 60_000, 11_000)
			assert snap.total_hits >= prev_total, 'total_hits regressed: ${snap.total_hits} < ${prev_total}'
			prev_total = snap.total_hits
			reads++
		}
	}()
	mut hwg := sync.new_waitgroup()
	hwg.add(n_threads)
	for t in 0 .. n_threads {
		spawn fn [mut c_hits, mut hwg, t, hit_per] () {
			defer {
				hwg.done()
			}
			for i in 0 .. hit_per {
				_ = c_hits.record_hit_at('route', '/hit/${t}', i64(10_000 + i))
			}
		}()
	}
	hwg.wait()
	hit_reader_done.store(true)
	hrwg.wait()
	hsnap := c_hits.snapshot_activity_at('all', 60_000, 11_000)
	assert hsnap.total_hits + hsnap.dropped_events == i64(n_threads * hit_per)
	assert hsnap.total_symbols == n_threads
	assert c_roll.toggle_state_json().contains('"dropped_spans":${roll_dropped}')
	assert c_roll.toggle_state_json().contains('"trace_overhead_ns_per_event":')
	roll_acc_json := c_roll.build_account_json('p99', 5)
	assert roll_acc_json.contains('"dropped_spans":${roll_dropped}')
	assert roll_acc_json.contains('"trace_overhead_ns_per_event":')
	assert roll_acc_json.contains('"unattributed_ns":')
	// Disjoint + overlapping spans reconcile exact wall_window_ns = attributed_ns + unattributed_ns.
	mut c_rec := new_live_trace_collector_with_caps(8, 2, 4)
	c_rec.rewind_threshold_ns = 0
	rsid, _ := c_rec.span_enter('route', '/reconcile', u64(1))
	assert c_rec.span_record_window(rsid, u64(1), u64(1_000), u64(5_000))
	assert c_rec.span_record_window(rsid, u64(2), u64(3_000), u64(8_000))
	assert c_rec.span_record_window(rsid, u64(1), u64(10_000), u64(13_000))
	rec_obj := decode_json_object(c_rec.build_account_json('p99', 5)) or {
		panic('bad reconcile json: ${err}')
	}
	assert rec_obj['wall_window_ns'] or { json2.Any(-1) }.i64() == 12_000
	assert rec_obj['attributed_ns'] or { json2.Any(-1) }.i64() == 10_000
	assert rec_obj['unattributed_ns'] or { json2.Any(-1) }.i64() == 2_000
	assert (rec_obj['trace_overhead_ns_per_event'] or { json2.Any(-1) }.i64()) >= 0
	// Empty, nested, and u64 wrap-overflow spans in reconcile_span_wall_clock.
	ew, ea, eu := reconcile_span_wall_clock([]LiveTraceSpanRecord{})
	assert ew == 0 && ea == 0 && eu == 0
	nw, na, nu := reconcile_span_wall_clock([
		LiveTraceSpanRecord{
			sym_id:      1
			tid:         1
			start_ns:    u64(1_000)
			duration_ns: u64(9_000)
		},
		LiveTraceSpanRecord{
			sym_id:      1
			tid:         2
			start_ns:    u64(3_000)
			duration_ns: u64(3_000)
		},
	])
	assert nw == 9_000 && na == 9_000 && nu == 0
	ww, wa, wu := reconcile_span_wall_clock([
		LiveTraceSpanRecord{
			sym_id:      1
			tid:         1
			start_ns:    u64(0xffffffff_fffffffa)
			duration_ns: u64(16)
		},
		LiveTraceSpanRecord{
			sym_id:      1
			tid:         1
			start_ns:    u64(2_000)
			duration_ns: u64(500)
		},
	])
	assert ww == 500 && wa == 500 && wu == 0
}

fn test_w11c1_w12c1_parse_strict_i64_template_logprobs_and_logit_bias() {
	// 1. parse_strict_i64_any rejects NaN, Inf, non-integer, and out-of-range f64/f32 without UB.
	limit_f64 := f64(u64(1) << 63)
	assert parse_strict_i64_any(json2.Any(math.nan())) == none
	assert parse_strict_i64_any(json2.Any(math.inf(1))) == none
	assert parse_strict_i64_any(json2.Any(math.inf(-1))) == none
	assert parse_strict_i64_any(json2.Any(1.5)) == none
	assert parse_strict_i64_any(json2.Any(limit_f64)) == none
	assert parse_strict_i64_any(json2.Any(f64(9223372036854775807.0))) == none
	assert parse_strict_i64_any(json2.Any(-limit_f64 - 2048.0)) == none
	assert (parse_strict_i64_any(json2.Any(-limit_f64)) or { 0 }) == i64(-9223372036854775807 - 1)
	assert (parse_strict_i64_any(json2.Any(f64(9223372036854774784.0))) or { 0 }) == i64(9223372036854774784)
	assert parse_strict_i64_any(json2.Any(f32(math.nan()))) == none
	assert parse_strict_i64_any(json2.Any(f32(math.inf(1)))) == none
	assert parse_strict_i64_any(json2.Any(f32(1e30))) == none
	assert (parse_strict_i64_any(json2.Any(f32(42.0))) or { -1 }) == 42

	// 2. extract_template_json_validated rejects empty guided_json, empty structured_outputs.json, and json_object:false.
	for bad_tpl in [
		'{"guided_json":""}',
		'{"guided_json":"   "}',
		'{"guided_json":{}}',
		'{"guided_json":"not-json"}',
		'{"guided_json":42}',
		'{"guided_json":"{\\"a\\":1,\\"a\\":2}"}',
		'{"guided_json":"{\\"bad\\":\\"\\\\q\\"}"}',
		'{"guided_json":"' + '{\\"a\\":'.repeat(65) + '1' + '}'.repeat(65) + '"}',
		'{"guided_json":[]}',
		'{"structured_outputs":{"json":""}}',
		'{"structured_outputs":{"json":{}}}',
		'{"structured_outputs":{"json_object":false}}',
		'{"structured_outputs":{"json_object":true}}',
		'{"structured_outputs":"bad"}',
		'{"structured_outputs":{}}',
		'{"structured_outputs":null}',
		'{"response_format":{"type":"json_object"},"structured_outputs":{"json_object":false}}',
	] {
		bm := decode_json_object(bad_tpl) or { panic('bad test json ${bad_tpl}: ${err}') }
		if _, _ := extract_template_json_validated(bm) {
			assert false, 'expected extract_template_json_validated to reject ${bad_tpl}'
		}
	}
	_, ok_gj := extract_template_json_validated(decode_json_object('{"guided_json":{"type":"object"}}') or { panic(err) }) or { panic(err) }
	assert ok_gj.contains('"guided"') && ok_gj.contains('"type":"object"')
	_, ok_gjs := extract_template_json_validated(decode_json_object('{"guided_json":"{\\"type\\":\\"object\\"}"}') or { panic(err) }) or { panic(err) }
	assert ok_gjs.contains('"guided"')
	_, ok_gjn := extract_template_json_validated(decode_json_object('{"guided_json":null}') or { panic(err) }) or { panic(err) }
	assert ok_gjn == ''
	_, ok_so := extract_template_json_validated(decode_json_object('{"structured_outputs":{"json":{"type":"object"}}}') or { panic(err) }) or { panic(err) }
	assert ok_so.contains('"structured"')
	_, ok_sog := extract_template_json_validated(decode_json_object('{"structured_outputs":{"grammar":"root ::= \\"ok\\""}}') or { panic(err) }) or { panic(err) }
	assert ok_sog == ''

	// 3. parse_logprobs_opts preserves null as absent and rejects negative/non-int values.
	for ok_lp in ['{}', '{"logprobs":null}', '{"top_logprobs":null}', '{"logprobs":false}',
		'{"logprobs":0}', '{"top_logprobs":0}'] {
		w, n := parse_logprobs_opts(decode_json_object(ok_lp) or { panic(err) }) or { panic('${ok_lp}: ${err}') }
		assert !w && n == 0, 'unexpected (${w}, ${n}) for ${ok_lp}'
	}
	w_t, n_t := parse_logprobs_opts(decode_json_object('{"logprobs":true}') or { panic(err) }) or { panic(err) }
	assert w_t && n_t == 0
	w_3, n_3 := parse_logprobs_opts(decode_json_object('{"logprobs":3}') or { panic(err) }) or { panic(err) }
	assert w_3 && n_3 == 3
	w_c, n_c := parse_logprobs_opts(decode_json_object('{"top_logprobs":99}') or { panic(err) }) or { panic(err) }
	assert w_c && n_c == 20
	for bad_lp in [
		'{"logprobs":-1}',
		'{"logprobs":1.5}',
		'{"logprobs":"3"}',
		'{"logprobs":"abc"}',
		'{"logprobs":[]}',
		'{"logprobs":{}}',
		'{"top_logprobs":-1}',
		'{"top_logprobs":1.5}',
		'{"top_logprobs":"5"}',
		'{"top_logprobs":true}',
		'{"top_logprobs":"abc"}',
		'{"top_logprobs":{}}',
	] {
		bm := decode_json_object(bad_lp) or { panic(err) }
		if _, _ := parse_logprobs_opts(bm) {
			assert false, 'expected parse_logprobs_opts to reject ${bad_lp}'
		}
	}

	// 3b. parse_prompt_logprobs_opt_validated strictly rejects non-int/bool/neg/float values (H512).
	for ok_plp in ['{}', '{"prompt_logprobs":null}', '{"prompt_logprobs":0}'] {
		assert (parse_prompt_logprobs_opt_validated(decode_json_object(ok_plp) or { panic(err) }) or { panic('${ok_plp}: ${err}') }) == 0
	}
	assert (parse_prompt_logprobs_opt_validated(decode_json_object('{"prompt_logprobs":2}') or { panic(err) }) or { panic(err) }) == 2
	assert (parse_prompt_logprobs_opt_validated(decode_json_object('{"prompt_logprobs":999}') or { panic(err) }) or { panic(err) }) == 20
	assert (parse_prompt_logprobs_opt_validated({
		'prompt_logprobs': json2.Any(f64(2.0))
	}) or { panic(err) }) == 2
	assert (parse_prompt_logprobs_opt_validated({
		'prompt_logprobs': json2.Any(f32(2.0))
	}) or { panic(err) }) == 2
	assert (parse_prompt_logprobs_opt_validated({
		'prompt_logprobs': json2.Any(f64(-0.0))
	}) or { panic(err) }) == 0
	for bad_plp in [
		'{"prompt_logprobs":-1}',
		'{"prompt_logprobs":-5}',
		'{"prompt_logprobs":1.5}',
		'{"prompt_logprobs":true}',
		'{"prompt_logprobs":false}',
		'{"prompt_logprobs":"2"}',
		'{"prompt_logprobs":"abc"}',
		'{"prompt_logprobs":[]}',
		'{"prompt_logprobs":{}}',
	] {
		bm := decode_json_object(bad_plp) or { panic(err) }
		if _ := parse_prompt_logprobs_opt_validated(bm) {
			assert false, 'expected parse_prompt_logprobs_opt_validated to reject ${bad_plp}'
		}
		assert parse_prompt_logprobs_opt(bm) == 0
	}
	for bad_plp_any in [
		json2.Any(math.nan()),
		json2.Any(math.inf(1)),
		json2.Any(math.inf(-1)),
		json2.Any(f32(math.nan())),
		json2.Any(f32(math.inf(1))),
		json2.Any(f32(math.inf(-1))),
		json2.Any(f32(1.5)),
		json2.Any(i64(1) << 40),
		json2.Any(-(i64(1) << 40)),
		json2.Any(i64(2147483648)),
	] {
		bm := {
			'prompt_logprobs': bad_plp_any
		}
		if _ := parse_prompt_logprobs_opt_validated(bm) {
			assert false, 'expected parse_prompt_logprobs_opt_validated to reject ${bad_plp_any}'
		}
		assert parse_prompt_logprobs_opt(bm) == 0
	}

	// 4. validate_logit_bias_field / parse_logit_bias_value / parse_logit_bias (W12C1-02).
	for ok_lb in ['{}', '{"logit_bias":null}', '{"logit_bias":{"0":1.5}}'] {
		validate_logit_bias_field(decode_json_object(ok_lb) or { panic(err) }) or {
			assert false, 'unexpected validate_logit_bias_field error for ${ok_lb}: ${err}'
		}
	}
	for bad_lb in ['{"logit_bias":"bad"}', '{"logit_bias":[1,2]}', '{"logit_bias":42}',
		'{"logit_bias":true}'] {
		bm := decode_json_object(bad_lb) or { panic(err) }
		if _ := validate_logit_bias_field(bm) {
			assert false, 'expected validate_logit_bias_field to reject ${bad_lb}'
		}
		assert parse_logit_bias(bm).len == 0
	}
	assert parse_finite_f32_any(json2.Any(f64(1e300))) == none
	assert parse_finite_f32_any(json2.Any(f64(-1e300))) == none
	assert parse_finite_f32_any(json2.Any('1e300')) == none
	assert parse_logit_bias_value(json2.Any(f64(1e300))) == none
	assert parse_logit_bias_value(json2.Any('1e300')) == none
	assert parse_logit_bias_value(json2.Any(math.nan())) == none
	assert parse_logit_bias_value(json2.Any(math.inf(1))) == none
	assert parse_logit_bias_value(json2.Any(math.inf(-1))) == none
	assert parse_logit_bias_value(json2.Any('nan')) == none
	assert parse_logit_bias_value(json2.Any('inf')) == none
	assert parse_logit_bias_value(json2.Any('bad')) == none
	assert parse_logit_bias_value(json2.Any(true)) == none
	assert (parse_logit_bias_value(json2.Any(250.0)) or { 0.0 }) == f32(100.0)
	assert (parse_logit_bias_value(json2.Any(-250.0)) or { 0.0 }) == f32(-100.0)
	lb_map := parse_logit_bias({
		'logit_bias': json2.Any({
			'0':                       json2.Any(-250.0)
			'42':                      json2.Any(250.0)
			'7':                       json2.Any(math.nan())
			'8':                       json2.Any(math.inf(1))
			'42abc':                   json2.Any(5.0)
			'99999999999999999999999': json2.Any(5.0)
		})
	})
	assert lb_map.len == 2 && lb_map[0] == f32(-100.0) && lb_map[42] == f32(100.0)
}

fn test_validate_decisions_optional_top_fields_edge_cases() {
	assert is_allowed_top_key('prompt_cache_key')
	assert is_allowed_top_key('prompt_cache_options')
	assert is_allowed_top_key('safety_identifier')

	k64 := 'k'.repeat(64)
	k65 := 'k'.repeat(65)
	assert validate_decisions_optional_top_fields({
		'prompt_cache_options': json2.Any({
			k64: json2.Any('ok')
		})
	}) == none

	for bad_key in ['', '  ', k65] {
		verr := validate_decisions_optional_top_fields({
			'prompt_cache_options': json2.Any({
				bad_key: json2.Any('v')
			})
		}) or { panic('expected rejection for prompt_cache_options key len=${bad_key.len}') }
		assert verr.status == 400 && verr.code == 'invalid_value'
		assert verr.param == 'prompt_cache_options'
		assert verr.message.contains('64 bytes')
		if bad_key.len > 0 {
			assert !verr.message.contains(bad_key)
		}
	}

	// Ensure invalid option values do not reflect untrusted option keys.
	verr_len := validate_decisions_optional_top_fields({
		'prompt_cache_options': json2.Any({
			'secret_opt_key': json2.Any('v'.repeat(129))
		})
	}) or { panic('expected rejection for oversized option value') }
	assert verr_len.status == 400 && verr_len.param == 'prompt_cache_options'
	assert verr_len.message.contains('128 bytes') && !verr_len.message.contains('secret_opt_key')

	verr_type := validate_decisions_optional_top_fields({
		'prompt_cache_options': json2.Any({
			'secret_opt_key': json2.Any(42)
		})
	}) or { panic('expected rejection for non-string option value') }
	assert verr_type.status == 400 && verr_type.code == 'invalid_type'
	assert verr_type.param == 'prompt_cache_options' && !verr_type.message.contains('secret_opt_key')

	verr_pck_len := validate_decisions_optional_top_fields({
		'prompt_cache_key': json2.Any('a'.repeat(257))
	}) or { panic('expected rejection for oversized prompt_cache_key') }
	assert verr_pck_len.status == 400 && verr_pck_len.message.contains('256 bytes')

	// Reject array and object values on string fields and array on prompt_cache_options.
	empty_arr := json2.Any([]json2.Any{})
	empty_obj := json2.Any(map[string]json2.Any{})
	for field in ['prompt_cache_key', 'safety_identifier'] {
		for bad_val in [empty_arr, empty_obj] {
			verr := validate_decisions_optional_top_fields({
				field: bad_val
			}) or { panic('expected type rejection for ${field}') }
			assert verr.status == 400 && verr.code == 'invalid_type' && verr.param == field
		}
	}
	verr_opts_arr := validate_decisions_optional_top_fields({
		'prompt_cache_options': empty_arr
	}) or { panic('expected type rejection for prompt_cache_options array') }
	assert verr_opts_arr.status == 400 && verr_opts_arr.code == 'invalid_type'
	assert verr_opts_arr.param == 'prompt_cache_options'
}

fn test_post_auth_guards_ws_and_sse_deny() {
	mut st := new_server_infra_state(LogConfig{}, TransportConfig{
		read_deadline_sec: 2
		write_timeout_sec: 2
	}, ServerToolConfig{}, unsafe { nil })
	defer {
		st.close_all()
	}
	st.check_loopback_fn = fn (_req http.Request, _path string) bool {
		return true
	}
	st.check_scoped_auth_fn = fn (_req http.Request, _path string) (bool, http.Status, string) {
		return true, .ok, ''
	}
	st.tenant_quotas.register_key(security.TenantKeyQuota{
		api_key:         'guard-k'
		tenant_id:       't1'
		max_concurrency: 1
		rps_limit:       100.0
	})
	st.lane_admission.configure_lane('inference', 1, true)
	mut listener := net.listen_tcp(.ip, '127.0.0.1:0')!
	defer {
		listener.close() or {}
	}
	addr := '127.0.0.1:${listener.addr()!.port()!}'
	ws_raw := 'GET /v1/responses HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer guard-k\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n'
	sse_raw := 'POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer guard-k\r\nContent-Type: application/json\r\nContent-Length: 15\r\n\r\n{"stream":true}'
	cases := [
		['nil', 'post_auth_guards_unwired'],
		['403', 'guard_forbidden'],
		['409', 'guard_conflict'],
		['503', 'guard_unavailable'],
	]
	for raw in [ws_raw, sse_raw] {
		for tc in cases {
			code := tc[1]
			exp_st := match tc[0] {
				'403' { 403 }
				'409' { 409 }
				else { 503 }
			}
			if tc[0] == 'nil' {
				st.check_post_auth_guards_fn = unsafe { nil }
			} else {
				status := match exp_st {
					403 { http.Status.forbidden }
					409 { http.Status.conflict }
					else { http.Status.service_unavailable }
				}
				st.check_post_auth_guards_fn = fn [status, code] (_req http.Request, _path string) ?http.Response {
					return err_resp(status, 'blocked', code)
				}
			}
			mut cli := net.dial_tcp(addr)!
			mut srv := listener.accept()!
			cli.write_string(raw)!
			got_st := serve_tcp_conn_status(mut st, mut srv)
			assert got_st == exp_st
			mut wire_sb := strings.new_builder(512)
			mut buf := []u8{len: 1024}
			for {
				n := cli.read(mut buf) or { break }
				if n <= 0 {
					break
				}
				wire_sb.write(buf[..n]) or { break }
			}
			cli.close() or {}
			wire_resp := wire_sb.str()
			assert wire_resp.starts_with('HTTP/1.1 ${exp_st} ')
			assert wire_resp.contains(code)
			dec := st.tenant_quotas.authenticate_and_acquire_at('guard-k', '', 1)
			assert dec.allowed && dec.in_flight == 1
			st.tenant_quotas.release_slot('guard-k')
			snap := st.lane_admission.lane_snapshot('inference')!
			assert snap.admitted_count == 0 && snap.in_flight_items == 0
		}
	}
}
