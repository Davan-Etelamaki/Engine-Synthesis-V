module main

// Standalone RFC 6455 WebSocket live probe for OpenAI Responses WebSocket Mode.
// Tests:
//   1. HTTP/1.1 101 Switching Protocols upgrade on GET /v1/responses
//   2. `generate: false` warmup returning `response.completed` + `resp_id`
//   3. 4 concurrent multiplexed `stream_id` lanes (`lane-a`..`lane-d`) with
//      cross-lane forking (`previous_response_id: resp_id`)
//   4. Clean RFC 6455 Close frame.
//
// Build: v -o bin/ws-probe tools/ws_probe.v
// Run:   ./bin/ws-probe --host 127.0.0.1 --port 8891 [--api-key KEY] [--model MODEL]

import crypto.sha1
import encoding.base64
import io
import json2
import net
import os
import time

fn ws_expected_accept(key string) string {
	return base64.encode(sha1.sum((key + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').bytes()))
}

fn ws_send_masked(mut conn net.TcpConn, opcode u8, payload []u8) ! {
	mut hdr := []u8{cap: 14}
	hdr << u8(0x80 | (opcode & 0x0f))
	plen := u64(payload.len)
	if plen < 126 {
		hdr << u8(0x80 | plen)
	} else if plen < 65536 {
		hdr << u8(0x80 | 126)
		hdr << u8((plen >> 8) & 0xff)
		hdr << u8(plen & 0xff)
	} else {
		hdr << u8(0x80 | 127)
		for i := 7; i >= 0; i-- {
			hdr << u8((plen >> (i * 8)) & 0xff)
		}
	}
	mask := [u8(0x37), 0xfa, 0x21, 0x3d]
	for b in mask {
		hdr << b
	}
	mut frame := []u8{cap: hdr.len + payload.len}
	frame << hdr
	for i, b in payload {
		frame << b ^ mask[i & 3]
	}
	conn.write(frame)!
}

fn read_exact(mut reader io.BufferedReader, n int) ![]u8 {
	mut buf := []u8{len: n}
	mut got := 0
	for got < n {
		r := reader.read(mut buf[got..])!
		if r <= 0 {
			return error('unexpected EOF reading ${n} bytes (got ${got})')
		}
		got += r
	}
	return buf
}

fn ws_read_frame(mut reader io.BufferedReader) !(u8, []u8) {
	h2 := read_exact(mut reader, 2)!
	opcode := h2[0] & 0x0f
	masked := (h2[1] & 0x80) != 0
	mut plen := u64(h2[1] & 0x7f)
	if plen == 126 {
		ext := read_exact(mut reader, 2)!
		plen = (u64(ext[0]) << 8) | u64(ext[1])
	} else if plen == 127 {
		ext := read_exact(mut reader, 8)!
		plen = 0
		for b in ext {
			plen = (plen << 8) | u64(b)
		}
	}
	mut mask := [u8(0), 0, 0, 0]
	if masked {
		m := read_exact(mut reader, 4)!
		for i in 0 .. 4 {
			mask[i] = m[i]
		}
	}
	mut payload := []u8{}
	if plen > 0 {
		payload = read_exact(mut reader, int(plen))!
		if masked {
			for i in 0 .. payload.len {
				payload[i] ^= mask[i & 3]
			}
		}
	}
	return opcode, payload
}

fn read_next_text_json(mut reader io.BufferedReader, mut conn net.TcpConn) !map[string]json2.Any {
	for {
		op, payload := ws_read_frame(mut reader)!
		if op == 0x9 {
			ws_send_masked(mut conn, 0xa, payload) or {}
			continue
		}
		if op == 0x8 {
			return error('server closed websocket')
		}
		if op == 0x1 {
			txt := payload.bytestr()
			raw := json2.decode[json2.Any](txt) or {
				return error('invalid JSON frame: ${txt}')
			}
			return raw.as_map()
		}
	}
	return error('unreachable')
}

fn main() {
	mut host := '127.0.0.1'
	mut port := 8891
	mut api_key := ''
	mut model_name := ''
	mut i := 1
	for i < os.args.len {
		arg := os.args[i]
		if arg == '--host' && i + 1 < os.args.len {
			host = os.args[i + 1]
			i += 2
		} else if arg == '--port' && i + 1 < os.args.len {
			port = os.args[i + 1].int()
			i += 2
		} else if arg == '--api-key' && i + 1 < os.args.len {
			api_key = os.args[i + 1]
			i += 2
		} else if arg == '--model' && i + 1 < os.args.len {
			model_name = os.args[i + 1]
			i += 2
		} else {
			i++
		}
	}

	mut conn := net.dial_tcp('${host}:${port}') or {
		eprintln('FAIL: dial ${host}:${port}: ${err}')
		exit(1)
	}
	defer {
		conn.close() or {}
	}
	conn.set_read_timeout(60 * time.second)
	conn.set_write_timeout(30 * time.second)

	client_key := 'dGhlIHNhbXBsZSBub25jZQ=='
	mut req := 'GET /v1/responses HTTP/1.1\r\nHost: ${host}:${port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: ${client_key}\r\nSec-WebSocket-Version: 13\r\n'
	if api_key.len > 0 {
		req += 'Authorization: Bearer ${api_key}\r\n'
	}
	req += '\r\n'
	conn.write_string(req) or {
		eprintln('FAIL: write upgrade request: ${err}')
		exit(1)
	}

	mut reader := io.new_buffered_reader(reader: conn)
	mut status_line := reader.read_line() or {
		eprintln('FAIL: read status line: ${err}')
		exit(1)
	}
	if !status_line.contains('101') {
		eprintln('FAIL: expected HTTP 101, got: ${status_line}')
		exit(1)
	}
	mut got_accept := ''
	for {
		line := reader.read_line() or { break }
		trimmed := line.trim_space()
		if trimmed.len == 0 {
			break
		}
		if trimmed.to_lower().starts_with('sec-websocket-accept:') {
			got_accept = trimmed.all_after(':').trim_space()
		}
	}
	want_accept := ws_expected_accept(client_key)
	if got_accept != want_accept {
		eprintln('FAIL: Sec-WebSocket-Accept mismatch: got=${got_accept} want=${want_accept}')
		exit(1)
	}
	println('[ws-probe] 101 Switching Protocols OK (accept=${got_accept})')

	model_kv := if model_name.len > 0 { '"model":"${model_name}",' } else { '' }

	// Step 1: generate: false warmup on lane-warm
	warmup_msg := '{"type":"response.create","stream_id":"lane-warm",${model_kv}"instructions":"You are a concise assistant. Reply in 1-5 words.","input":"Remember the code word: COBALT-42.","generate":false,"store":false}'
	ws_send_masked(mut conn, 0x1, warmup_msg.bytes()) or {
		eprintln('FAIL: send warmup: ${err}')
		exit(1)
	}
	mut warm_resp_id := ''
	mut warm_saw_created := false
	mut warm_saw_in_prog := false
	mut warm_done := false
	for !warm_done {
		ev := read_next_text_json(mut reader, mut conn) or {
			eprintln('FAIL: warmup read: ${err}')
			exit(1)
		}
		etype := (ev['type'] or { json2.Any('') }).str()
		sid := (ev['stream_id'] or { json2.Any('') }).str()
		if sid != 'lane-warm' {
			eprintln('FAIL: warmup stream_id mismatch: ${sid}')
			exit(1)
		}
		if etype == 'error' {
			eprintln('FAIL: warmup error event: ${ev}')
			exit(1)
		} else if etype == 'response.created' {
			warm_saw_created = true
		} else if etype == 'response.in_progress' {
			warm_saw_in_prog = true
		} else if etype == 'response.completed' {
			warm_done = true
			if r_any := ev['response'] {
				warm_resp_id = (r_any.as_map()['id'] or { json2.Any('') }).str()
			}
		}
	}
	if !warm_saw_created || !warm_saw_in_prog || warm_resp_id.len == 0 {
		eprintln('FAIL: warmup incomplete (created=${warm_saw_created} in_progress=${warm_saw_in_prog} id=${warm_resp_id})')
		exit(1)
	}
	println('[ws-probe] warmup generate:false OK (resp_id=${warm_resp_id})')

	// Step 2: 4 concurrent multiplexed lanes forking from warm_resp_id
	lanes := ['lane-a', 'lane-b', 'lane-c', 'lane-d']
	prompts := [
		'What is the code word?',
		'Repeat the code word only.',
		'State the code word.',
		'Say the code word now.',
	]
	for idx, lane in lanes {
		msg := '{"type":"response.create","stream_id":"${lane}",${model_kv}"previous_response_id":"${warm_resp_id}","input":"${prompts[idx]}","max_output_tokens":24,"temperature":0.0,"enable_thinking":false,"store":false}'
		ws_send_masked(mut conn, 0x1, msg.bytes()) or {
			eprintln('FAIL: send ${lane}: ${err}')
			exit(1)
		}
	}

	mut saw_created := map[string]bool{}
	mut saw_in_prog := map[string]bool{}
	mut saw_delta := map[string]int{}
	mut saw_done := map[string]bool{}
	mut completed_count := 0
	for completed_count < lanes.len {
		ev := read_next_text_json(mut reader, mut conn) or {
			eprintln('FAIL: multiplex read (completed=${completed_count}/${lanes.len}): ${err}')
			exit(1)
		}
		etype := (ev['type'] or { json2.Any('') }).str()
		sid := (ev['stream_id'] or { json2.Any('') }).str()
		if etype == 'error' {
			eprintln('FAIL: lane ${sid} error event: ${ev}')
			exit(1)
		}
		if etype == 'response.created' {
			saw_created[sid] = true
		} else if etype == 'response.in_progress' {
			saw_in_prog[sid] = true
		} else if etype == 'response.output_text.delta' {
			saw_delta[sid] = (saw_delta[sid] or { 0 }) + 1
		} else if etype == 'response.completed' || etype == 'response.incomplete' {
			if !(saw_done[sid] or { false }) {
				saw_done[sid] = true
				completed_count++
			}
		}
	}

	for lane in lanes {
		c := saw_created[lane] or { false }
		ip := saw_in_prog[lane] or { false }
		dc := saw_delta[lane] or { 0 }
		d := saw_done[lane] or { false }
		if !c || !ip || dc == 0 || !d {
			eprintln('FAIL: lane ${lane} incomplete (created=${c} in_progress=${ip} deltas=${dc} done=${d})')
			exit(1)
		}
	}
	println('[ws-probe] 4 multiplexed cross-lane forks PASS (lane-a..lane-d all created+in_progress+deltas+completed)')

	// Step 3: Clean Close frame
	ws_send_masked(mut conn, 0x8, [u8(0x03), 0xe8]) or {}
	println('[ws-probe] PASS')
}
