// Scope: Live TCP loopback integration across HTTP/SSE, WebSocket frames, queueing, and disconnects.
// Targets: loopback server sockets, multi-slot batching, and active/queued client disconnect handling.
// Invariants: disconnected streaming and non-streaming requests release slots without leaking state.
module integration

import cognition.policy
import config
import io
import json2
import kv.core
import net
import scheduler.core as sched_core
import server.http as srv_http
import server.infra
import server.protocols.openai
import strings
import sync
import time

struct LoopbackServer {
mut:
	listener &net.TcpListener
	addr     string
	stop_mu  sync.Mutex
	stopped  bool
	done     chan bool
}

fn start_loopback_server(mut h srv_http.Handler) &LoopbackServer {
	mut ln := net.listen_tcp(.ip, '127.0.0.1:0') or { panic('listen_tcp failed: ${err}') }
	addr := (ln.addr() or { panic('addr failed: ${err}') }).str()
	ready := chan bool{cap: 1}
	done := chan bool{cap: 1}
	mut srv := &LoopbackServer{
		listener: ln
		addr:     addr
		done:     done
	}
	h.ensure_callbacks_bound()
	mut inf_ptr := h.infra_st
	spawn fn [mut srv, mut inf_ptr, ready, done] () {
		mut wg := sync.new_waitgroup()
		ready <- true
		for {
			mut conn := srv.listener.accept() or {
				srv.stop_mu.@lock()
				is_stopped := srv.stopped
				srv.stop_mu.unlock()
				if is_stopped {
					break
				}
				continue
			}
			wg.add(1)
			spawn fn [mut inf_ptr, mut conn, mut wg] () {
				defer {
					wg.done()
				}
				infra.serve_tcp_conn(mut inf_ptr, mut conn)
			}()
		}
		wg.wait()
		done <- true
	}()
	_ = <-ready
	return srv
}

fn (mut s LoopbackServer) close() {
	s.stop_mu.@lock()
	s.stopped = true
	s.stop_mu.unlock()
	s.listener.close() or {}
	_ = <-s.done
}

fn lb_raw_request(addr string, raw_http string) string {
	mut cli := net.dial_tcp(addr) or { panic('dial_tcp(${addr}) failed: ${err}') }
	defer {
		cli.close() or {}
	}
	cli.set_read_timeout(5 * time.second)
	cli.set_write_timeout(5 * time.second)
	cli.write_string(raw_http) or { panic('write failed: ${err}') }
	mut out := []u8{}
	mut buf := []u8{len: 8192}
	for {
		n := cli.read(mut buf) or { break }
		if n <= 0 {
			break
		}
		out << buf[..n]
	}
	return out.bytestr()
}

fn lb_http_get(addr string, path string) (int, string, string) {
	raw := lb_raw_request(addr, 'GET ${path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n')
	return lb_split_http_response(raw)
}

fn lb_http_delete(addr string, path string) (int, string, string) {
	raw := lb_raw_request(addr, 'DELETE ${path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n')
	return lb_split_http_response(raw)
}

fn lb_http_post(addr string, path string, body string) (int, string, string) {
	req := 'POST ${path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
	raw := lb_raw_request(addr, req)
	return lb_split_http_response(raw)
}

fn lb_split_http_response(raw string) (int, string, string) {
	sep := raw.index('\r\n\r\n') or { return 0, raw, '' }
	head := raw[..sep]
	body := raw[sep + 4..]
	first_line := head.all_before('\r\n')
	parts := first_line.split(' ')
	status := if parts.len >= 2 { parts[1].int() } else { 0 }
	return status, head, body
}

fn lb_decode_chunked_body(raw_chunked string) string {
	mut out := strings.new_builder(raw_chunked.len)
	mut pos := 0
	for pos < raw_chunked.len {
		crlf := raw_chunked.index_after('\r\n', pos) or { break }
		size_hex := raw_chunked[pos..crlf].all_before(';').trim_space()
		chunk_len := int(infra.parse_chunk_size_strict(size_hex, u64(16 * 1024 * 1024)) or { break })
		pos = crlf + 2
		if chunk_len == 0 {
			break
		}
		if pos + chunk_len > raw_chunked.len {
			break
		}
		out.write_string(raw_chunked[pos..pos + chunk_len])
		pos += chunk_len + 2 // skip trailing \r\n
	}
	return out.str()
}

fn lb_ws_read_server_frame(mut reader io.BufferedReader) !(u8, []u8) {
	hdr := openai.ws_read_exact(mut reader, 2)!
	opcode := hdr[0] & 0x0f
	masked := (hdr[1] & 0x80) != 0
	assert !masked, 'RFC 6455: server-to-client frame must not be masked'
	mut plen := u64(hdr[1] & 0x7f)
	if plen == 126 {
		ext := openai.ws_read_exact(mut reader, 2)!
		plen = (u64(ext[0]) << 8) | u64(ext[1])
	} else if plen == 127 {
		ext := openai.ws_read_exact(mut reader, 8)!
		plen = (u64(ext[0]) << 56) | (u64(ext[1]) << 48) | (u64(ext[2]) << 40) |
			(u64(ext[3]) << 32) | (u64(ext[4]) << 24) | (u64(ext[5]) << 16) |
			(u64(ext[6]) << 8) | u64(ext[7])
	}
	payload := openai.ws_read_exact(mut reader, int(plen))!
	return opcode, payload
}

fn lb_ws_encode_client_frame(opcode u8, payload []u8) []u8 {
	mask := [u8(0x12), 0x34, 0x56, 0x78]!
	mut out := []u8{cap: 14 + payload.len}
	out << u8(0x80) | (opcode & 0x0f)
	plen := u64(payload.len)
	if plen < 126 {
		out << u8(0x80) | u8(plen)
	} else if plen <= 65535 {
		out << u8(0x80) | u8(126)
		out << u8((plen >> 8) & 0xff)
		out << u8(plen & 0xff)
	} else {
		out << u8(0x80) | u8(127)
		for shift := 56; shift >= 0; shift -= 8 {
			out << u8((plen >> u64(shift)) & 0xff)
		}
	}
	out << mask[0]
	out << mask[1]
	out << mask[2]
	out << mask[3]
	for i, b in payload {
		out << b ^ mask[i & 3]
	}
	return out
}

fn lb_new_handler() (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'loopback-model'
	})
	mut pt := core.new_page_table(32, 256, true, true)
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		infer_fn: fn (_prompt_tokens []u32, _params policy.SamplerParams, _loop_dec policy.LoopDecision) srv_http.InferenceResult {
			return srv_http.InferenceResult{
				chunks:            ['Yes', ' indeed']
				completion_tokens: 2
				finish_reason:     'stop'
			}
		}
	})
	return cs, h
}

fn lb_http_get_auth(addr string, path string, key string) (int, string, string) {
	raw := lb_raw_request(addr, 'GET ${path} HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer ${key}\r\nConnection: close\r\n\r\n')
	return lb_split_http_response(raw)
}

fn lb_http_delete_auth(addr string, path string, key string) (int, string, string) {
	raw := lb_raw_request(addr, 'DELETE ${path} HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer ${key}\r\nConnection: close\r\n\r\n')
	return lb_split_http_response(raw)
}

fn lb_http_post_auth(addr string, path string, body string, key string) (int, string, string) {
	req := 'POST ${path} HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer ${key}\r\nContent-Type: application/json\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
	raw := lb_raw_request(addr, req)
	return lb_split_http_response(raw)
}

fn lb_new_handler_with_key(api_key string) (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'loopback-model'
		api_key:     api_key
	})
	mut pt := core.new_page_table(32, 256, true, true)
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		api_key:  api_key
		infer_fn: fn (_prompt_tokens []u32, _params policy.SamplerParams, _loop_dec policy.LoopDecision) srv_http.InferenceResult {
			return srv_http.InferenceResult{
				chunks:            ['Yes', ' indeed']
				completion_tokens: 2
				finish_reason:     'stop'
			}
		}
	})
	return cs, h
}

fn test_live_tcp_loopback_http_and_sse_endpoints() {
	api_key := 'lb-test-key'
	_, mut h := lb_new_handler_with_key(api_key)
	mut srv := start_loopback_server(mut h)
	defer {
		srv.close()
	}

	// 1. GET /health
	st_h, hdr_h, body_h := lb_http_get_auth(srv.addr, '/health', api_key)
	assert st_h == 200, 'GET /health failed: ${st_h} ${body_h}'
	assert hdr_h.to_lower().contains('content-type: application/json')
	mh := infra.decode_json_object(body_h) or { panic('bad /health json: ${err}') }
	assert (mh['status'] or { json2.Any('') }).str() == 'ok'
	assert (mh['served_name'] or { json2.Any('') }).str() == 'loopback-model'

	// 2. GET /v1/models
	st_m, _, body_m := lb_http_get_auth(srv.addr, '/v1/models', api_key)
	assert st_m == 200
	mm := infra.decode_json_object(body_m) or { panic('bad /v1/models json: ${err}') }
	assert (mm['object'] or { json2.Any('') }).str() == 'list'
	assert body_m.contains('"loopback-model"')

	// 3. POST /v1/tokenize
	st_t, _, body_t := lb_http_post_auth(srv.addr, '/v1/tokenize', '{"content":"hello world"}', api_key)
	assert st_t == 200, 'POST /v1/tokenize failed: ${st_t} ${body_t}'
	mt := infra.decode_json_object(body_t) or { panic('bad /v1/tokenize json: ${err}') }
	toks := (mt['tokens'] or { json2.Any([]json2.Any{}) }).as_array()
	tok_len := (mt['length'] or { json2.Any(-1) }).int()
	assert toks.len == 'hello world'.len
	assert tok_len == toks.len
	assert toks[0].int() == int(`h`) + 1
	assert toks[toks.len - 1].int() == int(`d`) + 1

	// 4. POST /v1/messages (non-stream + stream SSE)
	st_a, _, body_a := lb_http_post_auth(srv.addr, '/v1/messages', '{"model":"loopback-model","thinking":{"type":"disabled"},"messages":[{"role":"user","content":"Hi"}]}', api_key)
	assert st_a == 200, 'POST /v1/messages failed: ${st_a} ${body_a}'
	ma := infra.decode_json_object(body_a) or { panic('bad /v1/messages json: ${err}') }
	assert (ma['type'] or { json2.Any('') }).str() == 'message'
	assert body_a.contains('Yes indeed')

	st_as, hdr_as, body_as := lb_http_post_auth(srv.addr, '/v1/messages', '{"model":"loopback-model","thinking":{"type":"disabled"},"stream":true,"messages":[{"role":"user","content":"Hi"}]}', api_key)
	assert st_as == 200
	assert hdr_as.to_lower().contains('text/event-stream')
	assert hdr_as.to_lower().contains('transfer-encoding: chunked')
	sse_a := lb_decode_chunked_body(body_as)
	assert sse_a.contains('event: message_start\n')
	assert sse_a.contains('"type":"text_delta"')
	assert sse_a.contains('event: message_delta\n')
	assert sse_a.contains('event: message_stop\n')

	// 5. POST /v1/responses (non-stream + GET + stream SSE + DELETE)
	st_r, _, body_r := lb_http_post_auth(srv.addr, '/v1/responses', '{"model":"loopback-model","enable_thinking":false,"input":"Hello","store":true}', api_key)
	assert st_r == 200, 'POST /v1/responses failed: ${st_r} ${body_r}'
	mr := infra.decode_json_object(body_r) or { panic('bad /v1/responses json: ${err}') }
	resp_id := (mr['id'] or { json2.Any('') }).str()
	assert resp_id.starts_with('resp_')
	assert (mr['output_text'] or { json2.Any('') }).str() == 'Yes indeed'

	st_rg, _, body_rg := lb_http_get_auth(srv.addr, '/v1/responses/${resp_id}', api_key)
	assert st_rg == 200 && body_rg.contains(resp_id)

	st_rs, hdr_rs, body_rs := lb_http_post_auth(srv.addr, '/v1/responses', '{"model":"loopback-model","enable_thinking":false,"previous_response_id":${infra.jstr(resp_id)},"input":"Follow-up","stream":true}', api_key)
	assert st_rs == 200
	assert hdr_rs.to_lower().contains('text/event-stream')
	sse_r := lb_decode_chunked_body(body_rs)
	assert sse_r.contains('event: response.created\n')
	assert sse_r.contains('event: response.output_text.delta\n')
	assert sse_r.contains('event: response.completed\n')

	st_rd, _, body_rd := lb_http_delete_auth(srv.addr, '/v1/responses/${resp_id}', api_key)
	assert st_rd == 200 && body_rd.contains('"deleted":true')

	// 6. POST /v1/decisions
	st_d, _, body_d := lb_http_post_auth(srv.addr, '/v1/decisions', '{"model":"loopback-model","input":"CPU at 100%","questions":[{"type":"predicate","name":"hot","instructions":"Is CPU saturated?"},{"type":"choice","name":"act","instructions":"Pick action","choices":["scale","ignore"]}]}', api_key)
	assert st_d == 200, 'POST /v1/decisions failed: ${st_d} ${body_d}'
	md := infra.decode_json_object(body_d) or { panic('bad /v1/decisions json: ${err}') }
	assert (md['object'] or { json2.Any('') }).str() == 'decision'
	assert (md['answers'] or { json2.Any([]json2.Any{}) }).as_array().len == 2

	// 7. POST /v1/chat/completions (non-stream + stream SSE)
	st_c, _, body_c := lb_http_post_auth(srv.addr, '/v1/chat/completions', '{"model":"loopback-model","messages":[{"role":"user","content":"Ping"}]}', api_key)
	assert st_c == 200, 'POST /v1/chat/completions failed: ${st_c} ${body_c}'
	mc := infra.decode_json_object(body_c) or { panic('bad chat json: ${err}') }
	assert (mc['object'] or { json2.Any('') }).str() == 'chat.completion'
	assert body_c.contains('Yes indeed')

	st_cs, hdr_cs, body_cs := lb_http_post_auth(srv.addr, '/v1/chat/completions', '{"model":"loopback-model","stream":true,"messages":[{"role":"user","content":"Ping"}]}', api_key)
	assert st_cs == 200
	assert hdr_cs.to_lower().contains('text/event-stream')
	sse_c := lb_decode_chunked_body(body_cs)
	assert sse_c.contains('data: ') && sse_c.contains('data: [DONE]\n\n')

	// 8. Malformed-request error responses over raw TCP
	// 8a. Conflicting Transfer-Encoding + Content-Length -> 400
	st_conflict, _, body_conflict := lb_split_http_response(lb_raw_request(srv.addr,
		'POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}'))
	assert st_conflict == 400 && body_conflict.contains('invalid_framing')

	// 8b. Path traversal -> 400
	st_trav, _, body_trav := lb_http_get(srv.addr, '/v1/../health')
	assert st_trav == 400 && body_trav.contains('invalid_request_path')

	// 8c. Invalid JSON body -> 400
	st_badj, _, body_badj := lb_http_post_auth(srv.addr, '/v1/messages', '{not valid json', api_key)
	assert st_badj == 400 && body_badj.contains('invalid_request_error')

	// 8d. Malformed HTTP request line -> 400
	st_mal, _, _ := lb_split_http_response(lb_raw_request(srv.addr, 'NOT_A_VALID_HTTP_LINE\r\n\r\n'))
	assert st_mal == 400
}

fn test_live_tcp_loopback_websocket_upgrade_and_frames() {
	_, mut h := lb_new_handler()
	mut srv := start_loopback_server(mut h)
	defer {
		srv.close()
	}

	mut cli := net.dial_tcp(srv.addr) or { panic('dial failed: ${err}') }
	defer {
		cli.close() or {}
	}
	cli.set_read_timeout(5 * time.second)
	cli.set_write_timeout(5 * time.second)

	// RFC 6455 upgrade handshake using standard test vector key
	ws_key := 'dGhlIHNhbXBsZSBub25jZQ=='
	upgrade_req := 'GET /v1/responses HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: ${ws_key}\r\nSec-WebSocket-Version: 13\r\n\r\n'
	cli.write_string(upgrade_req) or { panic('write upgrade failed: ${err}') }

	mut reader := io.new_buffered_reader(reader: cli)
	defer {
		unsafe {
			reader.free()
		}
	}
	mut resp_hdr := strings.new_builder(256)
	for {
		line := reader.read_line() or { panic('handshake read failed: ${err}') }
		if line.len == 0 {
			break
		}
		resp_hdr.write_string(line)
		resp_hdr.write_string('\r\n')
	}
	hs := resp_hdr.str()
	assert hs.starts_with('HTTP/1.1 101 Switching Protocols'), 'expected 101, got:\n${hs}'
	assert hs.contains('Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo='), 'bad accept key:\n${hs}'

	// 1. Ping -> Pong roundtrip
	cli.write(lb_ws_encode_client_frame(0x09, 'ping-check'.bytes())) or { panic('${err}') }
	op_pong, pay_pong := lb_ws_read_server_frame(mut reader) or { panic('pong read failed: ${err}') }
	assert op_pong == 0x0a && pay_pong.bytestr() == 'ping-check'

	// 2. Send masked response.create text frame -> expect response.created .. response.completed
	ws_msg := '{"type":"response.create","stream_id":"lane-1","model":"loopback-model","enable_thinking":false,"input":"Hello over WS"}'
	cli.write(lb_ws_encode_client_frame(0x01, ws_msg.bytes())) or { panic('${err}') }

	mut seen_created := false
	mut seen_delta := false
	mut seen_completed := false
	for _ in 0 .. 32 {
		op, payload := lb_ws_read_server_frame(mut reader) or { panic('ws event read failed: ${err}') }
		assert op == 0x01
		txt := payload.bytestr()
		assert txt.contains('"stream_id":"lane-1"')
		if txt.contains('"type":"response.created"') {
			seen_created = true
		} else if txt.contains('"type":"response.output_text.delta"') {
			seen_delta = true
		} else if txt.contains('"type":"response.completed"') {
			seen_completed = true
			assert txt.contains('Yes indeed')
			break
		}
	}
	assert seen_created && seen_delta && seen_completed

	// 3. Send Close frame (1000) -> server responds with Close frame
	cli.write(lb_ws_encode_client_frame(0x08, [u8(0x03), 0xe8])) or { panic('${err}') }
	op_close, _ := lb_ws_read_server_frame(mut reader) or { panic('close read failed: ${err}') }
	assert op_close == 0x08
}

@[heap]
struct LbStepCounter {
mut:
	mu     sync.Mutex
	counts map[int]int
}

struct LbHttpResult {
	status int
	head   string
	body   string
}

fn lb_new_owner_handler(max_batch int, step_delay_ms int, max_steps_per_job int) (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name:    'loopback-owner'
		max_batch_size: max_batch
		draft_tokens:   0
	})
	mut pt := core.new_page_table(64, 256, true, true)
	mut counter := &LbStepCounter{
		counts: map[int]int{}
	}
	fwd := fn [mut counter, step_delay_ms, max_steps_per_job] (inp sched_core.ForwardVerifyInput) !sched_core.ForwardVerifyOutput {
		if inp.is_prefill {
			return sched_core.ForwardVerifyOutput{}
		}
		if step_delay_ms > 0 {
			time.sleep(step_delay_ms * time.millisecond)
		}
		counter.mu.@lock()
		c := (counter.counts[inp.job_id] or { 0 }) + 1
		counter.counts[inp.job_id] = c
		counter.mu.unlock()
		return sched_core.ForwardVerifyOutput{
			next_token: u32(65)
			finished:   c >= max_steps_per_job
		}
	}
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		forward_fn: fwd
	})
	assert h.owner != unsafe { nil }, 'expected owner loop to be armed by default'
	return cs, h
}

fn lb_active_jobs(h &srv_http.Handler) int {
	h.metrics.mu.@lock()
	n := h.metrics.active_jobs
	h.metrics.mu.unlock()
	return n
}

fn lb_wait_active_jobs(h &srv_http.Handler, want int, timeout_ms int) (bool, i64) {
	t0 := time.sys_mono_now()
	deadline := t0 + u64(timeout_ms) * 1_000_000
	for {
		if lb_active_jobs(h) == want {
			elapsed_ms := i64((time.sys_mono_now() - t0) / 1_000_000)
			return true, elapsed_ms
		}
		if time.sys_mono_now() >= deadline {
			elapsed_ms := i64((time.sys_mono_now() - t0) / 1_000_000)
			return false, elapsed_ms
		}
		time.sleep(10 * time.millisecond)
	}
	return false, i64(timeout_ms)
}

fn test_live_tcp_loopback_multi_slot_batching_and_queueing() {
	_, mut h := lb_new_owner_handler(2, 10, 4)
	mut srv := start_loopback_server(mut h)
	defer {
		srv.close()
		if h.owner != unsafe { nil } {
			h.owner.stop()
		}
	}

	res_ch := chan LbHttpResult{cap: 4}
	addr := srv.addr
	for i := 0; i < 4; i++ {
		idx := i
		spawn fn [addr, idx, res_ch] () {
			body := '{"model":"loopback-owner","stream":true,"max_tokens":4,"messages":[{"role":"user","content":"slot-${idx}"}]}'
			st, hdr, raw_body := lb_http_post(addr, '/v1/chat/completions', body)
			res_ch <- LbHttpResult{
				status: st
				head:   hdr
				body:   raw_body
			}
		}()
	}

	mut ok_cnt := 0
	for _ in 0 .. 4 {
		r := <-res_ch
		assert r.status == 200, 'expected HTTP 200 (no 503 under queueing), got ${r.status}: ${r.body}'
		assert r.head.to_lower().contains('text/event-stream')
		sse := lb_decode_chunked_body(r.body)
		assert sse.contains('data: [DONE]\n\n'), 'incomplete SSE stream: ${sse}'
		ok_cnt++
	}
	assert ok_cnt == 4
	drained, _ := lb_wait_active_jobs(&h, 0, 1000)
	assert drained, 'expected active_jobs == 0 after all 4 requests complete, got ${lb_active_jobs(&h)}'
}

fn test_live_tcp_loopback_streaming_client_disconnect_active_and_queued() {
	_, mut h := lb_new_owner_handler(1, 25, 200)
	mut srv := start_loopback_server(mut h)
	defer {
		srv.close()
		if h.owner != unsafe { nil } {
			h.owner.stop()
		}
	}

	body_long := '{"model":"loopback-owner","stream":true,"max_tokens":200,"messages":[{"role":"user","content":"long stream"}]}'
	raw_req := 'POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: ${body_long.len}\r\nConnection: close\r\n\r\n${body_long}'

	// Client 1: active in slot 0
	mut cli1 := net.dial_tcp(srv.addr) or { panic('dial cli1 failed: ${err}') }
	cli1.set_read_timeout(2 * time.second)
	cli1.set_write_timeout(2 * time.second)
	cli1.write_string(raw_req) or { panic('write cli1 failed: ${err}') }
	mut buf := []u8{len: 512}
	n1 := cli1.read(mut buf) or { panic('read cli1 header failed: ${err}') }
	assert n1 > 0 && buf[..n1].bytestr().starts_with('HTTP/1.1 200 OK')

	// Client 2: queued behind active client 1
	mut cli2 := net.dial_tcp(srv.addr) or { panic('dial cli2 failed: ${err}') }
	cli2.set_read_timeout(2 * time.second)
	cli2.set_write_timeout(2 * time.second)
	cli2.write_string(raw_req) or { panic('write cli2 failed: ${err}') }

	both_live, _ := lb_wait_active_jobs(&h, 2, 1000)
	assert both_live, 'expected active_jobs == 2 (1 active + 1 queued), got ${lb_active_jobs(&h)}'

	// Drop both queued and active clients abruptly
	cli2.close() or {}
	cli1.close() or {}

	drained, elapsed_ms := lb_wait_active_jobs(&h, 0, 1500)
	assert drained, 'expected active_jobs == 0 after streaming disconnects, got ${lb_active_jobs(&h)}'
	assert elapsed_ms < 1000, 'streaming disconnect cleanup took ${elapsed_ms}ms (>= 1000ms)'

	// Next request succeeds immediately
	st_next, _, body_next := lb_http_post(srv.addr, '/v1/chat/completions',
		'{"model":"loopback-owner","stream":true,"max_tokens":2,"messages":[{"role":"user","content":"after cancel"}]}')
	assert st_next == 200, 'next request after disconnect failed: ${st_next} ${body_next}'
	sse_next := lb_decode_chunked_body(body_next)
	assert sse_next.contains('data: [DONE]\n\n')
}

fn test_live_tcp_loopback_non_streaming_client_disconnect_frees_slot() {
	_, mut h := lb_new_owner_handler(1, 25, 200)
	mut srv := start_loopback_server(mut h)
	defer {
		srv.close()
		if h.owner != unsafe { nil } {
			h.owner.stop()
		}
	}

	body_long := '{"model":"loopback-owner","stream":false,"max_tokens":200,"messages":[{"role":"user","content":"long non-stream"}]}'
	raw_req := 'POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: ${body_long.len}\r\nConnection: close\r\n\r\n${body_long}'

	mut cli1 := net.dial_tcp(srv.addr) or { panic('dial cli1 failed: ${err}') }
	cli1.set_read_timeout(2 * time.second)
	cli1.set_write_timeout(2 * time.second)
	cli1.write_string(raw_req) or { panic('write cli1 failed: ${err}') }

	started, _ := lb_wait_active_jobs(&h, 1, 1000)
	assert started, 'expected active_jobs == 1 for non-streaming request, got ${lb_active_jobs(&h)}'

	// Drop non-streaming client abruptly before completion
	cli1.close() or {}

	drained, elapsed_ms := lb_wait_active_jobs(&h, 0, 1500)
	assert drained, 'expected active_jobs == 0 after non-streaming disconnect, got ${lb_active_jobs(&h)}'
	assert elapsed_ms < 1000, 'non-streaming disconnect cleanup took ${elapsed_ms}ms (>= 1000ms)'

	// Next non-streaming request succeeds immediately on the freed slot
	st_next, _, body_next := lb_http_post(srv.addr, '/v1/chat/completions',
		'{"model":"loopback-owner","stream":false,"max_tokens":2,"messages":[{"role":"user","content":"after non-stream cancel"}]}')
	assert st_next == 200, 'next non-streaming request failed: ${st_next} ${body_next}'
	mc := infra.decode_json_object(body_next) or { panic('bad json: ${err}') }
	assert (mc['object'] or { json2.Any('') }).str() == 'chat.completion'
}

fn test_live_tcp_loopback_shutdown_active_conns_breaks_idle_keepalive() {
	_, mut h := lb_new_owner_handler(1, 0, 2)
	mut srv := start_loopback_server(mut h)
	defer {
		srv.close()
		if h.owner != unsafe { nil } {
			h.owner.stop()
		}
	}

	assert !h.infra_st.is_shutdown_requested()

	mut cli := net.dial_tcp(srv.addr) or { panic('dial keepalive cli failed: ${err}') }
	defer {
		cli.close() or {}
	}
	cli.set_read_timeout(2 * time.second)
	cli.set_write_timeout(2 * time.second)
	cli.write_string('GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n') or {
		panic('write keepalive health failed: ${err}')
	}
	mut buf := []u8{len: 4096}
	n := cli.read(mut buf) or { panic('read keepalive health failed: ${err}') }
	assert n > 0
	assert buf[..n].bytestr().contains('200 OK')

	// Keep the socket idle and verify shutdown_active_conns signals it and sets flag.
	signaled := h.shutdown_active_conns()
	assert h.infra_st.is_shutdown_requested()
	assert signaled >= 1, 'expected at least 1 active socket signaled, got ${signaled}'

	// Subsequent read on the keep-alive socket should see EOF promptly rather than timing out.
	t0 := time.sys_mono_now()
	n2 := cli.read(mut buf) or { 0 }
	elapsed_ms := f64(time.sys_mono_now() - t0) / 1e6
	assert n2 == 0, 'expected EOF after shutdown(SHUT_RDWR), got ${n2} bytes'
	assert elapsed_ms < 500.0, 'expected prompt EOF after shutdown_active_conns, took ${elapsed_ms}ms'

	// Calling shutdown_active_conns again with an invalid fd must not error or panic.
	h.infra_st.conn_fds_mu.@lock()
	h.infra_st.conn_fds[u64(999999)] = 999999
	h.infra_st.conn_fds_mu.unlock()
	_ = h.shutdown_active_conns()
	h.infra_st.conn_fds_mu.@lock()
	h.infra_st.conn_fds.delete(u64(999999))
	h.infra_st.conn_fds_mu.unlock()
}
