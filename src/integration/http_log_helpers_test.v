// Scope: Unit tests for JSON non-null string conversion and structured logger configuration.
// Targets: json_any_non_null_str, configure_structured_log.
// Invariants: Null maps to empty string; strings pass verbatim; format/level config applies cleanly under lock.
// Roofline: O(1) string/mutex configuration path.
module integration

import config
import io
import json2
import net
import net.http
import os
import time
import kv.core
import server.admin
import server.http as srv_http
import server.security
import server.infra

fn test_json_any_non_null_str() {
	assert infra.json_any_non_null_str(json2.Any(json2.Null{})) == ''
	assert infra.json_any_non_null_str(json2.Any('hello')) == 'hello'
	assert infra.json_any_non_null_str(json2.Any('')) == ''
	assert infra.json_any_non_null_str(json2.Any(42)) == '42'
	assert infra.json_any_non_null_str(json2.Any(true)) == 'true'
}

fn test_configure_structured_log_modes_and_levels() {
	mut box := infra.new_request_id_state_box()
	box.st.mu.@lock()
	orig_fmt := box.st.log_format
	orig_lvl := box.st.log_level
	orig_cfg := box.st.log_configured
	box.st.mu.unlock()
	defer {
		box.st.mu.@lock()
		box.st.log_format = orig_fmt
		box.st.log_level = orig_lvl
		box.st.log_configured = orig_cfg
		box.st.mu.unlock()
	}

	infra.configure_structured_log_with_cfg(mut box, 'text', 'warn', '', false)
	box.st.mu.@lock()
	assert box.st.log_format == 'text'
	assert box.st.log_level == 2
	assert box.st.log_configured == true
	box.st.mu.unlock()

	// Emit with text format and verify formatted bracket tag.
	txt_line := infra.log_structured_event_with_box(box, &infra.StructuredLogEvent{
		level:      'error'
		event:      'unit_probe'
		request_id: 'req-txt'
		method:     'GET'
		path:       '/health'
		status:     500
		latency_ms: 1.5
	})
	assert txt_line.contains('req-txt')
	assert !txt_line.starts_with('{')

	infra.configure_structured_log_with_cfg(mut box, 'JSON', 'debug', '', false)
	box.st.mu.@lock()
	assert box.st.log_format == 'json'
	assert box.st.log_level == 0
	assert box.st.log_configured == true
	box.st.mu.unlock()

	json_line := infra.log_structured_event_with_box(box, &infra.StructuredLogEvent{
		level:      'debug'
		event:      'unit_probe'
		request_id: 'req-json'
		method:     'GET'
		path:       '/health'
		status:     200
		latency_ms: 0.5
	})
	decoded := json2.decode[json2.Any](json_line) or { panic('expected valid JSON: ${err}') }
	m := decoded.as_map()
	assert (m['request_id'] or { json2.Any('') }).str() == 'req-json'
}

fn test_telemetry_snapshot_bus_escape_csprng_and_close() {
	mut bus := infra.new_telemetry_snapshot_bus()
	assert bus.read() == none
	bus.publish(&infra.TelemetrySnapshot{
		used_pages:  3
		total_pages: 16
	})
	got := bus.read() or {
		assert false, 'expected published telemetry snapshot'
		return
	}
	assert got.used_pages == 3 && got.total_pages == 16

	assert admin.prometheus_escape_label('plain-label') == 'plain-label'
	assert admin.prometheus_escape_label('a\\b"c\nd') == 'a\\\\b\\"c\\nd'

	assert srv_http.read_csprng_bytes(0).len == 0
	assert srv_http.read_csprng_bytes(-5).len == 0
	rb := srv_http.read_csprng_bytes(32)
	assert rb.len == 32
	mut non_zero := false
	for b in rb {
		if b != 0 {
			non_zero = true
			break
		}
	}
	assert non_zero

	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'snap-test'
	})
	mut pt := core.new_page_table(8, 16, false, false)
	mut h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{})
	defer {
		h.close_resources()
	}
	h.refresh_telemetry_snapshot()
	snap := h.get_telemetry_snapshot()
	assert snap.total_pages == 8
	assert snap.used_pages == 0
}

fn test_area9_cors_paths_and_rate_limit_reset() {
	sensitive := [
		'/api/expert-heat',
		'/debug/kernel-coverage',
		'/v1/replica/identity',
		'/props',
		'/v1/status',
		'/api/system-one/config',
	]
	for p in sensitive {
		assert srv_http.is_sensitive_cors_path(p), 'expected ${p} to be sensitive CORS path'
	}
	assert !srv_http.is_sensitive_cors_path('/v1/models')

	mut rl := security.new_rate_limiter()
	rl.mu.@lock()
	rl.buckets['k1'] = srv_http.ClientTokenBucket{
		tokens_milli: 1000
		last_refill:  1
	}
	rl.ring << 'k1'
	rl.ring_head = 1
	rl.mu.unlock()

	srv_http.rate_limit_reset_state(mut rl)

	rl.mu.@lock()
	assert rl.buckets.len == 0
	assert rl.ring.len == 0
	assert rl.ring_head == 0
	rl.mu.unlock()
}

fn test_area9_parse_tenant_quotas_env_fail_closed() {
	qs := srv_http.parse_tenant_quotas_env('t1:key1, t2:key2:8:25.5') or {
		assert false, 'unexpected error: ${err}'
		return
	}
	assert qs.len == 2
	assert qs[0].tenant_id == 't1' && qs[0].api_key == 'key1' && qs[0].max_concurrency == 4
		&& qs[0].rps_limit == 10.0
	assert qs[1].tenant_id == 't2' && qs[1].api_key == 'key2' && qs[1].max_concurrency == 8
		&& qs[1].rps_limit == 25.5

	bad_cases := [
		'onlyone',
		't1:',
		':key1',
		't1:key1:',
		't1:key1:0',
		't1:key1:-2',
		't1:key1:abc',
		't1:key1:4:',
		't1:key1:4:0',
		't1:key1:4:-1',
		't1:key1:4:nan',
		't1:key1:4:inf',
		't1:key1:4:xyz',
		't1:key1:4:1.0:extra',
	]
	for bc in bad_cases {
		if _ := srv_http.parse_tenant_quotas_env(bc) {
			assert false, 'expected malformed ESV_TENANT_QUOTAS "${bc}" to fail'
		}
	}
}

fn test_area9_head_omits_body_and_sse_cors_and_outcome() {
	// 1. HEAD omits body while keeping Content-Length; GET sends body.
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
	cli.set_read_timeout(2 * time.second)

	mut nil_pool := &infra.ServerBufferPool(unsafe { nil })
	req_id_box := infra.new_request_id_state_box()
	sample := http.new_response(
		status: .ok
		header: http.new_header(key: .content_type, value: 'text/plain')
		body:   'hello world'
	)
	infra.write_http_response_pooled_ex(req_id_box, mut srv, mut nil_pool, sample, true, true) or { panic(err) }
	mut buf := []u8{len: 512}
	n1 := cli.read(mut buf) or { 0 }
	head_wire := buf[..n1].bytestr()
	assert head_wire.contains('Content-Length: 11\r\n')
	assert head_wire.ends_with('\r\n\r\n')
	assert !head_wire.contains('hello world')

	infra.write_http_response_pooled_ex(req_id_box, mut srv, mut nil_pool, sample, true, false) or { panic(err) }
	n2 := cli.read(mut buf) or { 0 }
	get_wire := buf[..n2].bytestr()
	assert get_wire.contains('Content-Length: 11\r\n')
	assert get_wire.ends_with('\r\n\r\nhello world')

	// 2. write_sse_headers threads real http.Request for CORS and records outcome.
	prev_cors := os.getenv('ESV_CORS_ORIGIN')
	os.setenv('ESV_CORS_ORIGIN', 'https://allowed.example', true)
	defer {
		if prev_cors.len > 0 {
			os.setenv('ESV_CORS_ORIGIN', prev_cors, true)
		} else {
			os.unsetenv('ESV_CORS_ORIGIN')
		}
	}
	mut req_ok := http.Request{
		method: .post
		url:    '/v1/chat/completions'
		header: http.new_header(key: .origin, value: 'https://allowed.example')
	}
	infra.set_conn_request_context(req_id_box, srv.handle, 'sse-cors-1', req_ok)
	infra.write_sse_headers(req_id_box, mut srv) or { panic(err) }
	n3 := cli.read(mut buf) or { 0 }
	sse_wire := buf[..n3].bytestr()
	assert sse_wire.contains('Access-Control-Allow-Origin: https://allowed.example\r\n')
	assert sse_wire.contains('X-Request-Id: sse-cors-1\r\n')
	st_ok, det_ok := infra.get_conn_sse_outcome(req_id_box, srv.handle)
	assert st_ok == 200 && det_ok == ''

	// Empty req.url with matching Origin must fail closed (no ACAO).
	req_empty := http.Request{
		method: .post
		url:    ''
		header: http.new_header(key: .origin, value: 'https://allowed.example')
	}
	infra.set_conn_request_context(req_id_box, srv.handle, 'sse-cors-empty', req_empty)
	infra.write_sse_headers(req_id_box, mut srv) or { panic(err) }
	n_empty := cli.read(mut buf) or { 0 }
	empty_wire := buf[..n_empty].bytestr()
	assert !empty_wire.contains('Access-Control-Allow-Origin:')

	// Sensitive path (/admin) with matching Origin must suppress ACAO.
	req_admin := http.Request{
		method: .get
		url:    '/admin'
		header: http.new_header(key: .origin, value: 'https://allowed.example')
	}
	infra.set_conn_request_context(req_id_box, srv.handle, 'sse-cors-admin', req_admin)
	infra.write_sse_headers(req_id_box, mut srv) or { panic(err) }
	n_admin := cli.read(mut buf) or { 0 }
	admin_wire := buf[..n_admin].bytestr()
	assert !admin_wire.contains('Access-Control-Allow-Origin:')

	// Configured transport_cfg.cors_origin applies even when ESV_CORS_ORIGIN is unset.
	os.unsetenv('ESV_CORS_ORIGIN')
	mut st_cfg := infra.new_server_infra_state(infra.LogConfig{}, infra.TransportConfig{
		cors_origin: 'https://cfg.example'
	}, infra.ServerToolConfig{}, unsafe { nil })
	defer {
		st_cfg.close_all()
	}
	req_cfg := http.Request{
		method: .post
		url:    '/v1/chat/completions'
		header: http.new_header(key: .origin, value: 'https://cfg.example')
	}
	infra.set_conn_request_context(st_cfg.req_id_state, srv.handle, 'sse-cors-cfg', req_cfg)
	infra.write_sse_headers(st_cfg.req_id_state, mut srv) or { panic(err) }
	n_cfg := cli.read(mut buf) or { 0 }
	cfg_wire := buf[..n_cfg].bytestr()
	assert cfg_wire.contains('Access-Control-Allow-Origin: https://cfg.example\r\n')
	assert cfg_wire.contains('Vary: Origin\r\n')

	// Pre-stream HTTP error overrides SSE outcome.
	infra.write_http_response_pooled(req_id_box, mut srv, mut nil_pool, infra.err_resp(.bad_request, 'bad', 'bad_req'), false) or {
		panic(err)
	}
	st_err, det_err := infra.get_conn_sse_outcome(req_id_box, srv.handle)
	assert st_err == 400 && det_err == 'http_error'
	infra.clear_conn_request_id(req_id_box, srv.handle)
	st_clr, det_clr := infra.get_conn_sse_outcome(req_id_box, srv.handle)
	assert st_clr == 0 && det_clr == ''
}

fn test_sse_finalizer_emits_terminal_chunk_once() {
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
	cli.set_read_timeout(2 * time.second)
	req_id_box := infra.new_request_id_state_box()
	infra.set_conn_request_context(req_id_box, srv.handle, 'sse-finalizer-1', http.Request{
		method: .post
		url:    '/v1/chat/completions'
	})
	defer {
		infra.clear_conn_request_id(req_id_box, srv.handle)
	}

	// Case A (healthy stream): calling finalize_sse_stream twice emits 0\r\n\r\n once.
	mut emit := &infra.SseEmitState{}
	infra.write_sse_headers(req_id_box, mut srv) or { panic(err) }
	emit.headers_sent = true
	emit.write_ok = true
	infra.write_sse_chunk(req_id_box, mut srv, 'data: test\n\n') or { panic(err) }
	infra.finalize_sse_stream(mut srv, mut emit)
	infra.finalize_sse_stream(mut srv, mut emit)
	infra.clear_conn_request_id(req_id_box, srv.handle)
	srv.close() or {}

	mut wire := []u8{}
	mut buf := []u8{len: 4096}
	for {
		n := cli.read(mut buf) or { 0 }
		if n <= 0 {
			break
		}
		wire << buf[..n]
	}
	text := wire.bytestr()
	assert text.contains('Transfer-Encoding: chunked\r\n')
	assert text.ends_with('0\r\n\r\n')
	assert text.count('0\r\n\r\n') == 1
	assert emit.ended == true

	// Case B (failed-write stream): finalize_sse_stream must NOT emit 0\r\n\r\n so
	// RFC 9112 chunked clients detect premature truncation instead of a forged clean EOF.
	mut cli2 := net.dial_tcp('127.0.0.1:${port}') or { panic(err) }
	defer {
		cli2.close() or {}
	}
	mut srv2 := ln.accept() or { panic(err) }
	defer {
		srv2.close() or {}
	}
	cli2.set_read_timeout(2 * time.second)
	infra.set_conn_request_context(req_id_box, srv2.handle, 'sse-finalizer-2', http.Request{
		method: .post
		url:    '/v1/chat/completions'
	})
	defer {
		infra.clear_conn_request_id(req_id_box, srv2.handle)
	}

	mut emit2 := &infra.SseEmitState{}
	infra.write_sse_headers(req_id_box, mut srv2) or { panic(err) }
	emit2.headers_sent = true
	infra.write_sse_chunk(req_id_box, mut srv2, 'data: partial\n\n') or { panic(err) }
	emit2.write_ok = false
	infra.finalize_sse_stream(mut srv2, mut emit2)
	srv2.close() or {}

	mut wire2 := []u8{}
	for {
		n := cli2.read(mut buf) or { 0 }
		if n <= 0 {
			break
		}
		wire2 << buf[..n]
	}
	text2 := wire2.bytestr()
	assert text2.contains('Transfer-Encoding: chunked\r\n')
	assert !text2.ends_with('0\r\n\r\n')
	assert text2.count('0\r\n\r\n') == 0
	assert !emit2.ended
}

fn test_area9_slowloris_absolute_request_head_deadline() {
	prev_dl := os.getenv('ESV_READ_DEADLINE_SEC')
	os.setenv('ESV_READ_DEADLINE_SEC', '1', true)
	defer {
		if prev_dl.len > 0 {
			os.setenv('ESV_READ_DEADLINE_SEC', prev_dl, true)
		} else {
			os.unsetenv('ESV_READ_DEADLINE_SEC')
		}
	}
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'slowloris-test'
	})
	mut pt := core.new_page_table(8, 16, false, false)
	mut h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		transport_cfg: infra.TransportConfig{
			read_deadline_sec: 1
		}
	})
	defer {
		h.close_resources()
	}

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

	// Drip partial request headers every 350ms (>1s total while each gap < 1s).
	sender := spawn fn (mut c net.TcpConn) {
		chunks := ['GET /health ', 'HTTP/1.1\r\n', 'Host: 127.0.0.1\r\n', 'X-Pad: a\r\n',
			'X-Pad: b\r\n', 'X-Pad: c\r\n']
		for ch in chunks {
			c.write_string(ch) or { return }
			time.sleep(350 * time.millisecond)
		}
	}(mut cli)

	mut conn_reader := infra.TcpConnDeadlineReader{
		conn: srv
	}
	mut reader := io.new_buffered_reader(reader: conn_reader)
	defer {
		unsafe {
			reader.free()
		}
	}
	h.ensure_callbacks_bound()
	_, err_opt, ok := infra.read_http1_request_checked(mut h.infra_st, mut reader, mut srv, '127.0.0.1')
	sender.wait()
	assert ok == true
	err_r := err_opt or {
		assert false, 'expected 408 request_timeout on slowloris drip'
		return
	}
	assert err_r.status_code == 408
}
