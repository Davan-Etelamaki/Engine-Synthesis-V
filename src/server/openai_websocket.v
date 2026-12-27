module server

import cognition
import crypto.sha1
import encoding.base64
import io
import json2
import net
import net.http
import sync
import time

const ws_magic_guid = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11'
const ws_max_frame_bytes = 16 * 1024 * 1024
const ws_max_distinct_streams = 32
const ws_max_active_streams = 16
const ws_max_conn_duration = 60 * time.minute
const ws_idle_read_timeout = 120 * time.second
const ws_write_timeout = 15 * time.second
const ws_local_store_max_entries = 256
const ws_local_store_max_bytes = 16 * 1024 * 1024

struct WsFrame {
	opcode  u8
	fin     bool
	payload []u8
}

@[heap]
struct WsResponsesSession {
	req            http.Request
mut:
	write_mu       sync.Mutex
	state_mu       sync.Mutex
	wg             sync.WaitGroup
	local_store    map[string]StoredResponse
	local_order    []string
	local_bytes    int
	lane_last_ids  map[string][]string
	seen_streams   map[string]bool
	active_streams int
	started_at     time.Time
	closed         bool
}

pub fn is_websocket_upgrade(req http.Request, path string) bool {
	if req.method != .get || (path != '/v1/responses' && path != '/v1/ws/prefill') {
		return false
	}
	mut upgrade_val := ''
	if u := req.header.get(.upgrade) {
		upgrade_val = u
	} else if u2 := req.header.get_custom('Upgrade') {
		upgrade_val = u2
	}
	if !has_header_token(upgrade_val, 'websocket') {
		return false
	}
	conn_hdr := header_get_opt(req.header, .connection)
	if !has_header_token(conn_hdr, 'upgrade') {
		return false
	}
	ws_ver := header_get_custom_opt(req.header, 'Sec-WebSocket-Version')
	if ws_ver.trim_space() != '13' {
		return false
	}
	ws_key := header_get_custom_opt(req.header, 'Sec-WebSocket-Key')
	return ws_key.trim_space().len > 0
}

pub fn ws_accept_key(client_key string) string {
	digest := sha1.sum((client_key.trim_space() + ws_magic_guid).bytes())
	return base64.encode(digest)
}

fn ws_valid_stream_id(id string) bool {
	if id.len < 1 || id.len > 256 {
		return false
	}
	for b in id.bytes() {
		ok := (b >= `A` && b <= `Z`) || (b >= `a` && b <= `z`) || (b >= `0` && b <= `9`)
			|| b == `_` || b == `.` || b == `-`
		if !ok {
			return false
		}
	}
	return true
}

fn ws_inject_stream_id(payload string, stream_id string) string {
	if stream_id.len == 0 || payload.len == 0 || payload[0] != `{` {
		return payload
	}
	rest := payload[1..].trim_left(' \t\r\n')
	if rest.len == 0 || rest[0] == `}` {
		return '{"stream_id":${jstr(stream_id)}}'
	}
	return '{"stream_id":${jstr(stream_id)},${rest}'
}

fn ws_read_exact(mut reader io.BufferedReader, n int) ![]u8 {
	if n == 0 {
		return []u8{}
	}
	mut buf := []u8{len: n}
	mut got := 0
	for got < n {
		r := reader.read(mut buf[got..])!
		if r <= 0 {
			return error('unexpected EOF reading websocket frame')
		}
		got += r
	}
	return buf
}

fn ws_read_frame(mut reader io.BufferedReader) !WsFrame {
	hdr := ws_read_exact(mut reader, 2)!
	b0 := hdr[0]
	b1 := hdr[1]
	if (b0 & 0x70) != 0 {
		return error('protocol_error: nonzero RSV bits')
	}
	fin := (b0 & 0x80) != 0
	opcode := b0 & 0x0f
	masked := (b1 & 0x80) != 0
	if !masked {
		return error('protocol_error: client frame must be masked')
	}
	is_ctrl := (opcode & 0x08) != 0
	mut payload_len := u64(b1 & 0x7f)
	if is_ctrl {
		if !fin || payload_len > 125 {
			return error('protocol_error: invalid control frame')
		}
		if opcode !in [u8(0x08), u8(0x09), u8(0x0a)] {
			return error('protocol_error: unknown control opcode')
		}
	} else if opcode !in [u8(0x00), u8(0x01), u8(0x02)] {
		return error('protocol_error: unknown data opcode')
	}
	if payload_len == 126 {
		ext := ws_read_exact(mut reader, 2)!
		payload_len = (u64(ext[0]) << 8) | u64(ext[1])
	} else if payload_len == 127 {
		ext := ws_read_exact(mut reader, 8)!
		if (ext[0] & 0x80) != 0 {
			return error('protocol_error: invalid 64-bit payload length')
		}
		payload_len = (u64(ext[0]) << 56) | (u64(ext[1]) << 48) | (u64(ext[2]) << 40) |
			(u64(ext[3]) << 32) | (u64(ext[4]) << 24) | (u64(ext[5]) << 16) |
			(u64(ext[6]) << 8) | u64(ext[7])
	}
	if payload_len > u64(ws_max_frame_bytes) {
		return error('websocket frame exceeds 16 MiB limit')
	}
	mask := ws_read_exact(mut reader, 4)!
	mut payload := ws_read_exact(mut reader, int(payload_len))!
	for i := 0; i < payload.len; i++ {
		payload[i] ^= mask[i & 3]
	}
	return WsFrame{
		opcode:  opcode
		fin:     fin
		payload: payload
	}
}

fn (mut sess WsResponsesSession) write_frame(mut conn net.TcpConn, opcode u8, payload []u8) bool {
	sess.write_mu.@lock()
	defer {
		sess.write_mu.unlock()
	}
	if sess.closed {
		return false
	}
	mut hdr := []u8{cap: 10}
	hdr << u8(0x80) | (opcode & 0x0f)
	plen := u64(payload.len)
	if plen < 126 {
		hdr << u8(plen)
	} else if plen <= 65535 {
		hdr << u8(126)
		hdr << u8((plen >> 8) & 0xff)
		hdr << u8(plen & 0xff)
	} else {
		hdr << u8(127)
		for shift := 56; shift >= 0; shift -= 8 {
			hdr << u8((plen >> u64(shift)) & 0xff)
		}
	}
	conn.write(hdr) or {
		sess.closed = true
		return false
	}
	if payload.len > 0 {
		conn.write(payload) or {
			sess.closed = true
			return false
		}
	}
	return true
}

fn (mut sess WsResponsesSession) write_text_frame(mut conn net.TcpConn, text string) bool {
	return sess.write_frame(mut conn, 0x01, text.bytes())
}

fn (mut sess WsResponsesSession) write_pong(mut conn net.TcpConn, payload []u8) bool {
	return sess.write_frame(mut conn, 0x0a, payload)
}

fn (mut sess WsResponsesSession) write_close(mut conn net.TcpConn, code u16) bool {
	payload := [u8((code >> 8) & 0xff), u8(code & 0xff)]
	return sess.write_frame(mut conn, 0x08, payload)
}

fn (mut sess WsResponsesSession) send_error(mut conn net.TcpConn, status int, code string, msg string, stream_id string) bool {
	raw := '{"type":"error","status":${status},"error":{"type":"invalid_request_error","code":${jstr(code)},"message":${jstr(msg)}}}'
	return sess.write_text_frame(mut conn, ws_inject_stream_id(raw, stream_id))
}

fn (mut sess WsResponsesSession) write_text_checked(mut conn net.TcpConn, text string, stream_id string) {
	if !sess.write_text_frame(mut conn, text) {
		eprintln('[engine-synthesis] ws warn=write_text_failed stream_id=${stream_id}')
	}
}

fn (mut sess WsResponsesSession) write_pong_checked(mut conn net.TcpConn, payload []u8) {
	if !sess.write_pong(mut conn, payload) {
		eprintln('[engine-synthesis] ws warn=write_pong_failed')
	}
}

fn (mut sess WsResponsesSession) write_close_checked(mut conn net.TcpConn, code u16) {
	if !sess.write_close(mut conn, code) {
		eprintln('[engine-synthesis] ws warn=write_close_failed code=${code}')
	}
}

fn (mut sess WsResponsesSession) send_error_checked(mut conn net.TcpConn, status int, code string, msg string, stream_id string) {
	if !sess.send_error(mut conn, status, code, msg, stream_id) {
		eprintln('[engine-synthesis] ws warn=send_error_failed status=${status} code=${code} stream_id=${stream_id}')
	}
}

fn estimate_stored_response_bytes(rec &StoredResponse) int {
	mut sz := rec.id.len + rec.model.len + rec.output_json.len + rec.output_text.len +
		rec.usage_json.len + rec.instructions.len + rec.previous_response_id.len + 256
	for m in rec.messages {
		sz += m.role.len + m.content.len + m.reasoning_content.len + m.tool_call_id.len + m.name.len + 64
		for tc in m.tool_calls {
			sz += tc.id.len + tc.name.len + tc.arguments.len + 32
		}
	}
	for att in rec.media {
		sz += att.kind.len + att.url.len + 32
		for fu in att.frame_urls {
			sz += fu.len + 16
		}
	}
	return sz
}

fn (mut sess WsResponsesSession) evict_lane_state(stream_id string) {
	if stream_id.len == 0 {
		return
	}
	sess.state_mu.@lock()
	defer {
		sess.state_mu.unlock()
	}
	if ids := sess.lane_last_ids[stream_id] {
		mut evicted := map[string]bool{}
		for id in ids {
			if old := sess.local_store[id] {
				sess.local_bytes -= estimate_stored_response_bytes(&old)
				if sess.local_bytes < 0 {
					sess.local_bytes = 0
				}
				sess.local_store.delete(id)
				evicted[id] = true
			}
		}
		if evicted.len > 0 {
			sess.local_order = sess.local_order.filter(it !in evicted)
		}
		sess.lane_last_ids.delete(stream_id)
	}
}

fn (mut sess WsResponsesSession) record_local(stream_id string, rec &StoredResponse) {
	sess.state_mu.@lock()
	defer {
		sess.state_mu.unlock()
	}
	rec_sz := estimate_stored_response_bytes(rec)
	if old := sess.local_store[rec.id] {
		sess.local_bytes -= estimate_stored_response_bytes(&old)
		if sess.local_bytes < 0 {
			sess.local_bytes = 0
		}
		sess.local_order = sess.local_order.filter(it != rec.id)
	}
	sess.local_store[rec.id] = *rec
	sess.local_order << rec.id
	sess.local_bytes += rec_sz
	for sess.local_order.len > ws_local_store_max_entries
		|| (sess.local_bytes > ws_local_store_max_bytes && sess.local_order.len > 1) {
		oldest := sess.local_order[0]
		sess.local_order = sess.local_order[1..]
		if old := sess.local_store[oldest] {
			sess.local_bytes -= estimate_stored_response_bytes(&old)
			if sess.local_bytes < 0 {
				sess.local_bytes = 0
			}
			sess.local_store.delete(oldest)
		}
	}
	if stream_id.len > 0 {
		mut ids := sess.lane_last_ids[stream_id] or { []string{} }
		ids << rec.id
		if ids.len > ws_local_store_max_entries {
			ids = ids[ids.len - ws_local_store_max_entries..]
		}
		sess.lane_last_ids[stream_id] = ids
	}
}

fn (mut sess WsResponsesSession) lookup_local(id string) ?StoredResponse {
	if id.len == 0 {
		return none
	}
	sess.state_mu.@lock()
	defer {
		sess.state_mu.unlock()
	}
	if rec := sess.local_store[id] {
		// Touch LRU order.
		sess.local_order = sess.local_order.filter(it != id)
		sess.local_order << id
		return rec
	}
	return none
}

fn (mut h Handler) ws_handle_response_create(mut sess WsResponsesSession, mut conn net.TcpConn, req_map map[string]json2.Any, stream_id string) {
	defer {
		sess.state_mu.@lock()
		if sess.active_streams > 0 {
			sess.active_streams--
		}
		sess.state_mu.unlock()
		sess.wg.done()
	}

	mut store_false := false
	if sto := req_map['store'] {
		match sto {
			bool {
				if !sto {
					store_false = true
				}
			}
			else {}
		}
	}

	mut local_snap := map[string]StoredResponse{}
	if prev_any := req_map['previous_response_id'] {
		match prev_any {
			string {
				prev_id := prev_any.trim_space()
				if prev_id.len > 0 {
					if rec := sess.lookup_local(prev_id) {
						local_snap[prev_id] = rec
					}
				}
			}
			else {}
		}
	}
	prep := h.prepare_responses_prompt_for_req(sess.req, req_map, local_snap, false) or {
		if store_false {
			sess.evict_lane_state(stream_id)
		}
		parts := '${err}'.split('|')
		if parts.len == 3 {
			st := if parts[1] == 'model_not_found' || parts[1] == 'resource_not_found' {
				404
			} else {
				400
			}
			sess.send_error_checked(mut conn, st, parts[1], parts[2], stream_id)
		} else {
			sess.send_error_checked(mut conn, 400, 'invalid_input', '${err}', stream_id)
		}
		return
	}

	mut generate := true
	if gen_any := req_map['generate'] {
		match gen_any {
			bool { generate = gen_any }
			else {
				sess.send_error_checked(mut conn, 400, 'invalid_input', '`generate` must be a boolean.', stream_id)
				return
			}
		}
	}

	resp_id := h.next_hex_id('resp') or {
		sess.send_error_checked(mut conn, 500, 'server_error', 'ID generation failed', stream_id)
		return
	}
	created := time.now().unix()

	if !generate {
		prompt_ids := h.encode_prompt_tokens(prep.prompt)
		prompt_toks := prompt_ids.len
		cached_prefix := h.match_radix_prefix_tokens(prompt_ids)
		if h.opts.model != unsafe { nil } {
			warm_params := cognition.normalize_sampler_params(cognition.SamplerParams{
				temperature: 0.0
				top_p:       1.0
				max_tokens:  1
			})
			_, _, _, _, _, _, _ := h.run_scheduled_request_opts(prep.prompt, &warm_params,
				prep.loop_dec, false, prep.tools_json, prep.response_format_json, &prep.fwd_extras)
		}
		usage_json := resp_usage_json(prompt_toks, 0, 0, cached_prefix)
		rec := StoredResponse{
			id:                   resp_id
			created_at:           created
			model:                prep.model_name
			status:               'completed'
			messages:             prep.msgs.clone()
			media:                prep.media.clone()
			output_json:          ''
			output_text:          ''
			usage_json:           usage_json
			input_tokens:         prompt_toks
			output_tokens:        0
			instructions:         prep.sys_instructions
			previous_response_id: prep.previous_response_id
			owner_key_hash:       prep.owner_key_hash
			stored:               prep.store_flag
		}
		sess.record_local(stream_id, &rec)
		if prep.store_flag {
			h.resp_store.put(&rec)
		}
		in_prog := resp_object_json(resp_id, created, prep.model_name, 'in_progress', '', '', '', '', '', prep.previous_response_id, prep.store_flag)
		done_obj := resp_object_json(resp_id, created, prep.model_name, 'completed', '', '', '', '', usage_json, prep.previous_response_id, prep.store_flag)
		sess.write_text_checked(mut conn, ws_inject_stream_id('{"type":"response.created","sequence_number":0,"response":${in_prog}}', stream_id), stream_id)
		sess.write_text_checked(mut conn, ws_inject_stream_id('{"type":"response.in_progress","sequence_number":1,"response":${in_prog}}', stream_id), stream_id)
		sess.write_text_checked(mut conn, ws_inject_stream_id('{"type":"response.completed","sequence_number":2,"response":${done_obj}}', stream_id), stream_id)
		return
	}

	mut sess_ptr := &sess
	mut conn_ptr := &conn
	send_ev := fn [mut sess_ptr, mut conn_ptr, stream_id] (_ev_type string, payload string) bool {
		return sess_ptr.write_text_frame(mut conn_ptr, ws_inject_stream_id(payload, stream_id))
	}

	rec, finish_reason, _, _, _, ok := h.run_responses_stream(&prep, resp_id, created, send_ev)
	if !ok {
		if !prep.store_flag {
			sess.evict_lane_state(stream_id)
		}
		if finish_reason == 'overloaded' {
			sess.send_error_checked(mut conn, 503, 'overloaded', 'Scheduler queue/batch capacity exceeded', stream_id)
		}
		return
	}
	if rec.status == 'failed' {
		if !prep.store_flag {
			sess.evict_lane_state(stream_id)
		}
		return
	}
	sess.record_local(stream_id, &rec)
}

fn (mut h Handler) serve_responses_websocket(req http.Request, mut reader io.BufferedReader, mut conn net.TcpConn) {
	ws_key := header_get_custom_opt(req.header, 'Sec-WebSocket-Key')
	accept := ws_accept_key(ws_key)
	handshake := 'HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ${accept}\r\n\r\n'
	_ = conn.write_string(handshake) or {
		eprintln('[server] warning: websocket handshake write failed: ${err}')
		return
	}
	conn.set_write_timeout(ws_write_timeout)
	conn.set_read_timeout(ws_idle_read_timeout)

	mut sess := &WsResponsesSession{
		req:           req
		local_store:   map[string]StoredResponse{}
		local_order:   []string{}
		lane_last_ids: map[string][]string{}
		seen_streams:  map[string]bool{}
		started_at:    time.now()
	}
	defer {
		// Mark closed and close TCP socket BEFORE wg.wait() so active GPU streams
		// immediately fail send and cancel their scheduler jobs.
		sess.write_mu.@lock()
		sess.closed = true
		sess.write_mu.unlock()
		conn.close() or {}
		sess.wg.wait()
		sess.state_mu.@lock()
		sess.seen_streams.clear()
		sess.state_mu.unlock()
	}

	mut frag_buf := []u8{}
	mut in_frag := false

	ws_sem := chan bool{cap: ws_max_active_streams}
	for {
		elapsed := time.since(sess.started_at)
		if elapsed >= ws_max_conn_duration {
			sess.send_error_checked(mut conn, 400, 'websocket_connection_limit_reached', 'WebSocket connection limit of 60 minutes reached.', '')
			sess.write_close_checked(mut conn, 1000)
			break
		}
		rem := ws_max_conn_duration - elapsed
		conn.set_read_timeout(if rem < ws_idle_read_timeout { rem } else { ws_idle_read_timeout })
		frame := ws_read_frame(mut reader) or {
			if err.msg().starts_with('protocol_error:') {
				sess.write_close_checked(mut conn, 1002)
			}
			break
		}
		if time.since(sess.started_at) >= ws_max_conn_duration {
			sess.send_error_checked(mut conn, 400, 'websocket_connection_limit_reached', 'WebSocket connection limit of 60 minutes reached.', '')
			sess.write_close_checked(mut conn, 1000)
			break
		}
		match frame.opcode {
			0x08 {
				sess.write_close_checked(mut conn, 1000)
				break
			}
			0x09 {
				sess.write_pong_checked(mut conn, frame.payload)
				continue
			}
			0x0a {
				continue
			}
			0x01, 0x02 {
				if in_frag {
					sess.write_close_checked(mut conn, 1002)
					break
				}
				if frame.fin {
					in_frag = false
					frag_buf.clear()
				} else {
					in_frag = true
					frag_buf = frame.payload.clone()
					continue
				}
			}
			0x00 {
				if !in_frag {
					sess.write_close_checked(mut conn, 1002)
					break
				}
				if frag_buf.len + frame.payload.len > ws_max_frame_bytes {
					sess.send_error_checked(mut conn, 400, 'invalid_input', 'Fragmented message exceeds 16 MiB limit.', '')
					sess.write_close_checked(mut conn, 1009)
					break
				}
				frag_buf << frame.payload
				if !frame.fin {
					continue
				}
				in_frag = false
			}
			else {
				sess.write_close_checked(mut conn, 1002)
				break
			}
		}

		msg_text := if frame.opcode == 0x00 {
			s := frag_buf.bytestr()
			frag_buf.clear()
			s
		} else {
			frame.payload.bytestr()
		}

		req_map := decode_json_object(msg_text) or {
			sess.send_error_checked(mut conn, 400, 'invalid_json', 'Invalid JSON message.', '')
			continue
		}

		mut stream_id := ''
		if sid_any := req_map['stream_id'] {
			match sid_any {
				string {
					if !ws_valid_stream_id(sid_any) {
						sess.send_error_checked(mut conn, 400, 'invalid_stream_id', '`stream_id` must be 1..256 chars matching [A-Za-z0-9_.-]+.', '')
						continue
					}
					stream_id = sid_any
				}
				json2.Null {}
				else {
					sess.send_error_checked(mut conn, 400, 'invalid_stream_id', '`stream_id` must be a string.', '')
					continue
				}
			}
		}

		ev_type := (req_map['type'] or { json2.Any('') }).str()
		if ev_type != 'response.create' {
			sess.send_error_checked(mut conn, 400, 'invalid_event_type', 'Unsupported WebSocket event type: `${ev_type}`.', stream_id)
			continue
		}

		sess.state_mu.@lock()
		mut limit_err := ''
		if stream_id.len > 0 && stream_id !in sess.seen_streams {
			if sess.seen_streams.len >= ws_max_distinct_streams {
				limit_err = 'Maximum of ${ws_max_distinct_streams} distinct `stream_id` values per connection reached.'
			}
		}
		if limit_err.len == 0 && sess.active_streams >= ws_max_active_streams {
			limit_err = 'Maximum of ${ws_max_active_streams} concurrent active streams reached.'
		}
		if limit_err.len == 0 {
			if stream_id.len > 0 {
				sess.seen_streams[stream_id] = true
			}
			sess.active_streams++
		}
		sess.state_mu.unlock()

		if limit_err.len > 0 {
			sess.send_error_checked(mut conn, 429, 'websocket_stream_limit_reached', limit_err, stream_id)
			continue
		}

		mut sem_acquired := false
		select {
			ws_sem <- true {
				sem_acquired = true
			}
			else {
				sem_acquired = false
			}
		}
		if !sem_acquired {
			sess.state_mu.@lock()
			if sess.active_streams > 0 {
				sess.active_streams--
			}
			sess.state_mu.unlock()
			sess.send_error_checked(mut conn, 429, 'websocket_stream_limit_reached', 'Maximum of ${ws_max_active_streams} concurrent active streams reached.', stream_id)
			continue
		}
		sess.wg.add(1)
		mut h_ptr := &h
		mut conn_ptr := &conn
		spawn fn [mut h_ptr, mut sess, mut conn_ptr, req_map, stream_id, ws_sem] () {
			defer {
				_ = <-ws_sem
			}
			h_ptr.ws_handle_response_create(mut sess, mut conn_ptr, req_map, stream_id)
		}()
	}
}
