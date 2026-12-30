module openai

import contracts
import crypto.sha1
import encoding.base64
import encoding.binary
import encoding.utf8
import io
import json2
import net
import net.http
import server.infra
import server.wire
import sync
import sync.stdatomic
import sys
import time

const ws_magic_guid = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11'
const ws_max_frame_bytes = 16 * 1024 * 1024
const ws_max_ping_abuse = 128
const ws_max_distinct_streams = 32
const ws_max_active_streams = 16
const ws_max_conn_duration = 60 * time.minute
const ws_idle_read_timeout = 120 * time.second
const ws_write_timeout = 15 * time.second
const ws_local_store_max_entries = 256
const ws_local_store_max_bytes = 16 * 1024 * 1024

pub struct WsFrame {
pub:
	opcode  u8
	fin     bool
	payload []u8
}

const ws_max_unfragmented_header = 'x-esv-websocket-max-unfragmented-message-bytes'

@[heap]
pub struct WsResponsesSession {
pub:
	req                    http.Request
	max_unfragmented_bytes int
	started_mono_ns        u64
pub mut:
	wg            sync.WaitGroup
	local_store   map[string]infra.StoredResponse
	local_order   []string
	lane_last_ids map[string][]string
	seen_streams  map[string]bool
	started_at    time.Time
mut:
	write_mu       sync.Mutex
	state_mu       sync.Mutex
	local_head     int
	local_dead     map[string]bool
	local_bytes    int
	active_streams int
	closed         bool
	closed_flag    i64
}

fn ws_parse_max_unfragmented_message_bytes(req http.Request) !int {
	mut raw := ''
	for k in req.header.keys() {
		if k.to_lower() == ws_max_unfragmented_header {
			if v := req.header.get_custom(k) {
				if raw.len > 0 {
					return error('duplicate ${ws_max_unfragmented_header} header')
				}
				raw = v.trim_space()
			}
		}
	}
	if raw.len == 0 {
		return ws_max_frame_bytes
	}
	if raw.len > 10 {
		return error('invalid ${ws_max_unfragmented_header} header value')
	}
	mut val := i64(0)
	for ch in raw.bytes() {
		if ch < `0` || ch > `9` {
			return error('invalid ${ws_max_unfragmented_header} header value')
		}
		val = val * 10 + i64(ch - `0`)
	}
	if val <= 0 || val > i64(ws_max_frame_bytes) {
		return error('${ws_max_unfragmented_header} must be in 1..${ws_max_frame_bytes}')
	}
	return int(val)
}

pub fn ws_accept_key(client_key string) string {
	digest := sha1.sum((client_key.trim_space() + ws_magic_guid).bytes())
	return base64.encode(digest)
}

pub fn ws_valid_stream_id(id string) bool {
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

pub fn ws_inject_stream_id(payload string, stream_id string) string {
	if stream_id.len == 0 || payload.len == 0 || payload[0] != `{` {
		return payload
	}
	rest := payload[1..].trim_left(' \t\r\n')
	if rest.len == 0 || rest[0] == `}` {
		return '{"stream_id":${wire.jstr(stream_id)}}'
	}
	return '{"stream_id":${wire.jstr(stream_id)},${rest}'
}

pub fn ws_read_exact(mut reader io.BufferedReader, n int) ![]u8 {
	if n < 0 || n > ws_max_frame_bytes {
		return error('message_too_big: invalid websocket frame read length')
	}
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

fn ws_read_exact_bounded(mut reader io.BufferedReader, n int, deadline_ns i64, set_timeout fn (time.Duration)) ![]u8 {
	if n < 0 || n > ws_max_frame_bytes {
		return error('message_too_big: invalid websocket frame read length')
	}
	if n == 0 {
		return []u8{}
	}
	if deadline_ns > 0 {
		now_ns := i64(time.sys_mono_now())
		if now_ns < 0 || now_ns >= deadline_ns {
			return error('connection_limit: websocket connection deadline exceeded')
		}
	}
	// Fast-path: when bytes are already buffered or no deadline is active, delegate
	// directly to ws_read_exact without extra timeout syscalls.
	if deadline_ns <= 0 || reader.buffered() >= n {
		return ws_read_exact(mut reader, n)
	}
	mut buf := []u8{len: n}
	mut got := 0
	for got < n {
		now_ns := i64(time.sys_mono_now())
		if now_ns < 0 || now_ns >= deadline_ns {
			return error('connection_limit: websocket connection deadline exceeded')
		}
		rem := time.Duration(deadline_ns - now_ns)
		if set_timeout != unsafe { nil } {
			set_timeout(if rem < ws_idle_read_timeout { rem } else { ws_idle_read_timeout })
		}
		r := reader.read(mut buf[got..])!
		if r <= 0 {
			return error('unexpected EOF reading websocket frame')
		}
		got += r
	}
	return buf
}

fn ws_is_valid_close_code(code u16) bool {
	if code >= 3000 && code <= 4999 {
		return true
	}
	return code in [u16(1000), u16(1001), u16(1002), u16(1003), u16(1007), u16(1008), u16(1009),
		u16(1010), u16(1011)]
}

fn ws_unmask_payload_u64(mut payload []u8, mask []u8) {
	mask_bytes := [mask[0], mask[1], mask[2], mask[3], mask[0], mask[1], mask[2], mask[3]]
	mask64 := binary.little_endian_u64(mask_bytes[..])
	mut i := 0
	for i + 8 <= payload.len {
		word := binary.little_endian_u64(payload[i..i + 8]) ^ mask64
		binary.little_endian_put_u64(mut payload[i..i + 8], word)
		i += 8
	}
	for i < payload.len {
		payload[i] ^= mask[i & 3]
		i++
	}
}

pub fn ws_read_frame(mut reader io.BufferedReader) !WsFrame {
	return ws_read_frame_bounded(mut reader, i64(0), unsafe { nil })
}

fn ws_read_frame_bounded(mut reader io.BufferedReader, deadline_ns i64, set_timeout fn (time.Duration)) !WsFrame {
	hdr := ws_read_exact_bounded(mut reader, 2, deadline_ns, set_timeout)!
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
	len_code := b1 & 0x7f
	mut payload_len := u64(len_code)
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
	if len_code == 126 {
		ext := ws_read_exact_bounded(mut reader, 2, deadline_ns, set_timeout)!
		payload_len = (u64(ext[0]) << 8) | u64(ext[1])
		if payload_len < 126 {
			return error('protocol_error: non-minimal 16-bit frame length')
		}
	} else if len_code == 127 {
		ext := ws_read_exact_bounded(mut reader, 8, deadline_ns, set_timeout)!
		if (ext[0] & 0x80) != 0 {
			return error('protocol_error: invalid 64-bit payload length')
		}
		payload_len = (u64(ext[0]) << 56) | (u64(ext[1]) << 48) | (u64(ext[2]) << 40) |
			(u64(ext[3]) << 32) | (u64(ext[4]) << 24) | (u64(ext[5]) << 16) |
			(u64(ext[6]) << 8) | u64(ext[7])
		if payload_len <= 65535 {
			return error('protocol_error: non-minimal 64-bit frame length')
		}
	}
	if payload_len > u64(ws_max_frame_bytes) {
		return error('message_too_big: websocket frame exceeds 16 MiB limit')
	}
	mask := ws_read_exact_bounded(mut reader, 4, deadline_ns, set_timeout)!
	mut payload := ws_read_exact_bounded(mut reader, int(payload_len), deadline_ns, set_timeout)!
	ws_unmask_payload_u64(mut payload, mask)
	return WsFrame{
		opcode:  opcode
		fin:     fin
		payload: payload
	}
}

struct WsLoopState {
mut:
	frag_buf         []u8
	in_frag          bool
	frag_is_text     bool
	close_received   bool
	last_tick_ns     u64
	ping_abuse_count int
}

struct WsLoopMessage {
	text  string
	stop  bool
	code  u16
	err_m string
}

fn ws_has_complete_buffered_frame(mut reader io.BufferedReader) bool {
	avail := reader.buffered()
	if avail < 6 {
		return false
	}
	peek_n := if avail < 10 { avail } else { 10 }
	hdr := reader.peek(peek_n) or {
		eprintln('[ws] WARN: buffered frame peek(${peek_n}) failed (avail=${avail}): ${err}')
		return false
	}
	if hdr.len < 2 {
		return false
	}
	len_code := hdr[1] & 0x7f
	mut total := u64(6) + u64(len_code)
	if len_code == 126 {
		if avail < 8 || hdr.len < 4 {
			return false
		}
		total = u64(8) + ((u64(hdr[2]) << 8) | u64(hdr[3]))
	} else if len_code == 127 {
		if avail < 14 || hdr.len < 10 || (hdr[2] & 0x80) != 0 {
			return false
		}
		plen := (u64(hdr[2]) << 56) | (u64(hdr[3]) << 48) | (u64(hdr[4]) << 40)
			| (u64(hdr[5]) << 32) | (u64(hdr[6]) << 24) | (u64(hdr[7]) << 16)
			| (u64(hdr[8]) << 8) | u64(hdr[9])
		if plen > u64(ws_max_frame_bytes) {
			return false
		}
		total = u64(14) + plen
	}
	return u64(avail) >= total
}

// Unified RFC 6455 frame loop shared by /v1/responses and /v1/ws/prefill.
fn ws_next_data_message(mut sess WsResponsesSession, mut reader io.BufferedReader, mut conn net.TcpConn, mut st WsLoopState, limit_msg string) WsLoopMessage {
	max_unfrag := if sess.max_unfragmented_bytes > 0 {
		sess.max_unfragmented_bytes
	} else {
		ws_max_frame_bytes
	}
	for {
		if st.close_received {
			return WsLoopMessage{
				stop: true
			}
		}
		mut now_ns := time.sys_mono_now()
		if st.last_tick_ns > 0 && now_ns < st.last_tick_ns {
			now_ns = st.last_tick_ns
		}
		st.last_tick_ns = now_ns
		elapsed := if sess.started_mono_ns > 0 {
			if now_ns >= sess.started_mono_ns {
				time.Duration(now_ns - sess.started_mono_ns)
			} else {
				time.Duration(0)
			}
		} else {
			time.since(sess.started_at)
		}
		if elapsed >= ws_max_conn_duration {
			sess.send_error_checked(mut conn, 400, 'websocket_connection_limit_reached', limit_msg, '')
			return WsLoopMessage{
				stop: true
				code: 1000
			}
		}
		rem := ws_max_conn_duration - elapsed
		rem_ns := i64(rem)
		if rem_ns <= 0 {
			sess.send_error_checked(mut conn, 400, 'websocket_connection_limit_reached', limit_msg, '')
			return WsLoopMessage{
				stop: true
				code: 1000
			}
		}
		now_i64 := i64(now_ns)
		started_i64 := i64(sess.started_mono_ns)
		deadline_ns := if started_i64 > 0 {
			started_i64 + i64(ws_max_conn_duration)
		} else {
			now_i64 + rem_ns
		}
		if now_i64 < 0 || deadline_ns <= 0 || now_i64 >= deadline_ns {
			sess.send_error_checked(mut conn, 400, 'websocket_connection_limit_reached', limit_msg, '')
			return WsLoopMessage{
				stop: true
				code: 1000
			}
		}
		if conn.handle >= 0 {
			conn.set_read_timeout(if rem < ws_idle_read_timeout { rem } else { ws_idle_read_timeout })
		}
		mut conn_ptr := &conn
		set_to := fn [mut conn_ptr] (d time.Duration) {
			if conn_ptr.handle >= 0 {
				conn_ptr.set_read_timeout(d)
			}
		}
		frame := (if ws_has_complete_buffered_frame(mut reader) {
			ws_read_frame(mut reader)
		} else {
			ws_read_frame_bounded(mut reader, deadline_ns, set_to)
		}) or {
			if err.msg().starts_with('connection_limit:') {
				sess.send_error_checked(mut conn, 400, 'websocket_connection_limit_reached', limit_msg, '')
				return WsLoopMessage{
					stop: true
					code: 1000
				}
			}
			if err.msg().starts_with('message_too_big:') {
				return WsLoopMessage{
					stop:  true
					code:  1009
					err_m: 'Message exceeds 16 MiB limit.'
				}
			}
			if err.msg().starts_with('protocol_error:') {
				return WsLoopMessage{
					stop: true
					code: 1002
				}
			}
			return WsLoopMessage{
				stop: true
			}
		}
		match frame.opcode {
			0x08 {
				st.close_received = true
				if frame.payload.len == 1 {
					return WsLoopMessage{
						stop: true
						code: 1002
					}
				}
				if frame.payload.len >= 2 {
					cc := (u16(frame.payload[0]) << 8) | u16(frame.payload[1])
					if !ws_is_valid_close_code(cc) {
						return WsLoopMessage{
							stop: true
							code: 1002
						}
					}
					if frame.payload.len > 2 {
						reason := frame.payload[2..]
						if !utf8.validate(reason.data, reason.len) {
							return WsLoopMessage{
								stop: true
								code: 1007
							}
						}
					}
				}
				return WsLoopMessage{
					stop: true
					code: 1000
				}
			}
			0x09 {
				st.ping_abuse_count++
				if st.ping_abuse_count > ws_max_ping_abuse {
					return WsLoopMessage{
						stop:  true
						code:  1008
						err_m: 'PING flood limit exceeded.'
					}
				}
				sess.write_pong_checked(mut conn, frame.payload)
				continue
			}
			0x0a {
				continue
			}
			0x02 {
				return WsLoopMessage{
					stop:  true
					code:  1003
					err_m: 'Binary frames are not supported; send UTF-8 JSON text frames.'
				}
			}
			0x01 {
				if st.in_frag {
					return WsLoopMessage{
						stop: true
						code: 1002
					}
				}
				st.ping_abuse_count = 0
				if frame.fin {
					st.in_frag = false
					st.frag_buf = []u8{}
					if frame.payload.len > max_unfrag {
						return WsLoopMessage{
							stop:  true
							code:  1009
							err_m: 'Unfragmented message exceeds configured byte limit.'
						}
					}
					if !utf8.validate(frame.payload.data, frame.payload.len) {
						return WsLoopMessage{
							stop: true
							code: 1007
						}
					}
					return WsLoopMessage{
						text: frame.payload.bytestr()
					}
				}
				st.in_frag = true
				st.frag_is_text = true
				st.frag_buf = frame.payload.clone()
				continue
			}
			0x00 {
				if !st.in_frag {
					return WsLoopMessage{
						stop: true
						code: 1002
					}
				}
				if i64(st.frag_buf.len) + i64(frame.payload.len) > i64(ws_max_frame_bytes) {
					return WsLoopMessage{
						stop:  true
						code:  1009
						err_m: 'Fragmented message exceeds 16 MiB limit.'
					}
				}
				st.frag_buf << frame.payload
				if !frame.fin {
					continue
				}
				st.in_frag = false
				if st.frag_is_text && !utf8.validate(st.frag_buf.data, st.frag_buf.len) {
					st.frag_buf = []u8{}
					return WsLoopMessage{
						stop: true
						code: 1007
					}
				}
				s := st.frag_buf.bytestr()
				st.frag_buf = []u8{}
				return WsLoopMessage{
					text: s
				}
			}
			else {
				return WsLoopMessage{
					stop: true
					code: 1002
				}
			}
		}
	}
	return WsLoopMessage{
		stop: true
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
	if conn.sock.handle >= 0 {
		mut chunks := [hdr]
		if payload.len > 0 {
			chunks << payload
		}
		_ = infra.writev_all_fd(conn.sock.handle, chunks) or {
			sess.closed = true
			stdatomic.store_i64(&sess.closed_flag, 1)
			return false
		}
		return true
	}
	mut combined := []u8{cap: hdr.len + payload.len}
	combined << hdr
	if payload.len > 0 {
		combined << payload
	}
	conn.write(combined) or {
		sess.closed = true
		stdatomic.store_i64(&sess.closed_flag, 1)
		return false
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

fn ws_error_json(status int, code string, msg string, stream_id string, response_id string) string {
	rid_field := if response_id.len > 0 { ',"response_id":${wire.jstr(response_id)}' } else { '' }
	raw := '{"type":"error","status":${status}${rid_field},"error":{"type":"invalid_request_error","code":${wire.jstr(code)},"message":${wire.jstr(msg)}}}'
	return ws_inject_stream_id(raw, stream_id)
}

fn (mut sess WsResponsesSession) send_error(mut conn net.TcpConn, status int, code string, msg string, stream_id string) bool {
	return sess.write_text_frame(mut conn, ws_error_json(status, code, msg, stream_id, ''))
}

fn (mut sess WsResponsesSession) send_error_with_response_checked(mut conn net.TcpConn, status int, code string, msg string, stream_id string, response_id string) {
	if !sess.write_text_frame(mut conn, ws_error_json(status, code, msg, stream_id, response_id)) {
		eprintln('[engine-synthesis] ws warn=send_error_failed status=${status} code=${code} stream_id=${stream_id} response_id=${response_id}')
	}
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

pub fn estimate_stored_response_bytes(rec &infra.StoredResponse) int {
	return infra.estimate_stored_response_bytes(rec)
}

pub fn (mut sess WsResponsesSession) evict_lane_state(stream_id string) {
	if stream_id.len == 0 {
		return
	}
	sess.state_mu.@lock()
	defer {
		sess.state_mu.unlock()
	}
	if ids := sess.lane_last_ids[stream_id] {
		for id in ids {
			if old := sess.local_store[id] {
				sess.local_bytes -= estimate_stored_response_bytes(&old)
				if sess.local_bytes < 0 {
					sess.local_bytes = 0
				}
				sess.local_store.delete(id)
				sess.local_dead[id] = true
			}
		}
		sess.lane_last_ids.delete(stream_id)
		sess.compact_local_order_locked()
	}
}

fn (mut sess WsResponsesSession) erase_local_order_locked(id string) {
	for i := sess.local_head; i < sess.local_order.len; i++ {
		if sess.local_order[i] == id {
			sess.local_order[i] = ''
		}
	}
}

fn (mut sess WsResponsesSession) compact_local_order_locked() {
	if sess.local_head == 0 && sess.local_dead.len == 0 && sess.local_order.len <= ws_local_store_max_entries * 2 {
		return
	}
	if sess.local_order.len == 0 {
		sess.local_order.clear()
		sess.local_head = 0
		sess.local_dead.clear()
		return
	}
	if sess.local_head * 2 < sess.local_order.len
		&& sess.local_dead.len <= ws_local_store_max_entries
		&& sess.local_order.len <= ws_local_store_max_entries * 2 {
		return
	}
	mut next_order := []string{cap: sess.local_store.len}
	for i := sess.local_head; i < sess.local_order.len; i++ {
		id := sess.local_order[i]
		if id.len > 0 && id in sess.local_store && id !in sess.local_dead {
			next_order << id
		}
	}
	sess.local_order.clear()
	for id in next_order {
		sess.local_order << id
	}
	sess.local_head = 0
	sess.local_dead.clear()
}

pub fn (mut sess WsResponsesSession) record_local(stream_id string, rec &infra.StoredResponse) {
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
		sess.local_dead[rec.id] = true
	}
	sess.local_store[rec.id] = *rec
	sess.local_dead.delete(rec.id)
	sess.erase_local_order_locked(rec.id)
	sess.local_order << rec.id
	sess.local_bytes += rec_sz
	for sess.local_store.len > ws_local_store_max_entries
		|| (sess.local_bytes > ws_local_store_max_bytes && sess.local_store.len > 1) {
		if sess.local_head >= sess.local_order.len {
			break
		}
		oldest := sess.local_order[sess.local_head]
		sess.local_head++
		if oldest.len == 0 {
			continue
		}
		if oldest in sess.local_dead {
			sess.local_dead.delete(oldest)
			continue
		}
		if old := sess.local_store[oldest] {
			sess.local_bytes -= estimate_stored_response_bytes(&old)
			if sess.local_bytes < 0 {
				sess.local_bytes = 0
			}
			sess.local_store.delete(oldest)
		}
	}
	sess.compact_local_order_locked()
	if stream_id.len > 0 {
		mut ids := sess.lane_last_ids[stream_id] or { []string{} }
		ids << rec.id
		if ids.len > ws_local_store_max_entries {
			ids = ids[ids.len - ws_local_store_max_entries..]
		}
		sess.lane_last_ids[stream_id] = ids
	}
}

pub fn (mut sess WsResponsesSession) lookup_local(id string) ?infra.StoredResponse {
	if id.len == 0 {
		return none
	}
	sess.state_mu.@lock()
	defer {
		sess.state_mu.unlock()
	}
	if rec := sess.local_store[id] {
		// Touch LRU order without leaving duplicate live entries.
		sess.erase_local_order_locked(id)
		sess.local_order << id
		if sess.local_order.len > ws_local_store_max_entries * 2 {
			sess.compact_local_order_locked()
		}
		return rec
	}
	return none
}

pub fn ws_handle_response_create(mut ctx OpenAiProtocolState, mut sess WsResponsesSession, mut conn net.TcpConn, req_map map[string]json2.Any, stream_id string) {
	defer {
		sess.state_mu.@lock()
		if sess.active_streams > 0 {
			sess.active_streams--
		}
		sess.state_mu.unlock()
		sess.wg.done()
	}

	mut req_resp_id := ''
	if rid_any := req_map['response_id'] {
		if rid_any is string && ws_valid_stream_id(rid_any) {
			req_resp_id = rid_any
		}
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

	mut local_snap := map[string]infra.StoredResponse{}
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
	mut prep := prepare_responses_prompt_for_req(mut ctx, sess.req, req_map, local_snap, false) or {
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
			sess.send_error_with_response_checked(mut conn, st, parts[1], parts[2], stream_id, req_resp_id)
		} else {
			sess.send_error_with_response_checked(mut conn, 400, 'invalid_input', '${err}', stream_id, req_resp_id)
		}
		return
	}

	mut generate := true
	if gen_any := req_map['generate'] {
		match gen_any {
			bool { generate = gen_any }
			else {
				sess.send_error_with_response_checked(mut conn, 400, 'invalid_input', '`generate` must be a boolean.', stream_id, req_resp_id)
				return
			}
		}
	}

	resp_id := next_hex_id(mut ctx, 'resp') or {
		sess.send_error_with_response_checked(mut conn, 500, 'server_error', 'ID generation failed', stream_id, req_resp_id)
		return
	}
	created := time.now().unix()
	mut sess_disc := &sess
	prep.fwd_extras.is_disconnected = fn [sess_disc] () bool {
		return stdatomic.load_i64(&sess_disc.closed_flag) != 0
	}

	if !generate {
		prompt_ids := ctx.encode_prompt_tokens(prep.prompt)
		prompt_toks := prompt_ids.len
		cached_prefix := ctx.match_radix_prefix_tokens(prompt_ids)
		if ctx.has_model() {
			warm_params := contracts.normalize_sampler_params(contracts.SamplerParams{
				temperature: 0.0
				top_p:       1.0
				max_tokens:  1
			})
			_, _, _, _, _, _, _ := ctx.run_scheduled_request_opts(prep.prompt, &warm_params,
				prep.loop_dec, false, prep.tools_json, prep.response_format_json, &prep.fwd_extras)
		}
		usage_json := resp_usage_json(prompt_toks, 0, 0, cached_prefix)
		can_store := prep.store_flag && ctx.resp_store != unsafe { nil }
		rec := infra.StoredResponse{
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
			stored:               can_store
		}
		sess.record_local(stream_id, &rec)
		if can_store {
			ctx.resp_store.put(&rec)
		} else if prep.store_flag {
			eprintln('[server] err=resp_store_unwired resp_id=${resp_id}')
		}
		in_prog := resp_object_json(resp_id, created, prep.model_name, 'in_progress', '', '', '', '', '', prep.previous_response_id, can_store)
		done_obj := resp_object_json(resp_id, created, prep.model_name, 'completed', '', '', '', '', usage_json, prep.previous_response_id, can_store)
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

	rec, finish_reason, _, _, _, ok := run_responses_stream(mut ctx, &prep, resp_id, created, send_ev)
	if !ok {
		if !prep.store_flag {
			sess.evict_lane_state(stream_id)
		}
		if finish_reason == 'overloaded' {
			sess.send_error_with_response_checked(mut conn, 503, 'overloaded', 'Scheduler queue/batch capacity exceeded', stream_id, resp_id)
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

pub fn serve_responses_websocket(mut ctx OpenAiProtocolState, req http.Request, mut reader io.BufferedReader, mut conn net.TcpConn) {
	max_unfrag := ws_parse_max_unfragmented_message_bytes(req) or {
		infra.write_http_response_logged(mut conn, wire.err_resp(.bad_request, err.msg(), 'invalid_websocket_header'), false, 'ws_header')
		return
	}
	ws_key := infra.header_get_custom_opt(req.header, 'Sec-WebSocket-Key')
	accept := ws_accept_key(ws_key)
	handshake := 'HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ${accept}\r\n\r\n'
	_ = conn.write_string(handshake) or {
		eprintln('[server] warning: websocket handshake write failed: ${err}')
		return
	}
	conn.set_write_timeout(ws_write_timeout)
	conn.set_read_timeout(ws_idle_read_timeout)

	mut sess := &WsResponsesSession{
		req:                    req
		max_unfragmented_bytes: max_unfrag
		started_mono_ns:        time.sys_mono_now()
		local_store:            map[string]infra.StoredResponse{}
		local_order:            []string{}
		lane_last_ids:          map[string][]string{}
		seen_streams:           map[string]bool{}
		started_at:             time.now()
	}
	defer {
		// Mark closed and shut down TCP socket BEFORE wg.wait() so active GPU streams
		// immediately abort; serve_tcp_conn owns the single close(fd) lifetime.
		stdatomic.store_i64(&sess.closed_flag, 1)
		sess.write_mu.@lock()
		sess.closed = true
		sess.write_mu.unlock()
		if conn.handle >= 0 {
			rc := sys.shutdown_fd(conn.handle, sys.shut_rdwr)
			if rc < 0 {
				err_no := sys.last_errno()
				if err_no != sys.enotconn && err_no != sys.ebadf {
					eprintln('[ws_responses] warn=shutdown_failed fd=${conn.handle} errno=${err_no}')
				}
			}
		}
		sess.wg.wait()
		sess.state_mu.@lock()
		sess.seen_streams.clear()
		sess.state_mu.unlock()
	}

	mut ws_state := WsLoopState{}

	ws_sem := chan bool{cap: ws_max_active_streams}
	for {
		wmsg := ws_next_data_message(mut sess, mut reader, mut conn, mut ws_state,
			'WebSocket connection limit of 60 minutes reached.')
		if wmsg.stop {
			if wmsg.err_m.len > 0 {
				sess.send_error_checked(mut conn, 400, 'invalid_input', wmsg.err_m, '')
			}
			if wmsg.code > 0 {
				sess.write_close_checked(mut conn, wmsg.code)
			}
			break
		}
		msg_text := wmsg.text

		req_map := wire.decode_json_object(msg_text) or {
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
		mut ctx_ptr := &ctx
		mut conn_ptr := &conn
		spawn fn [mut ctx_ptr, mut sess, mut conn_ptr, req_map, stream_id, ws_sem] () {
			defer {
				_ = <-ws_sem
			}
			ws_handle_response_create(mut ctx_ptr, mut sess, mut conn_ptr, req_map, stream_id)
		}()
	}
}
