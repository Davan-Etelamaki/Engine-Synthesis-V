// Scope: Unit and adversarial tests for RFC 6455 WebSocket hardening (L2.3).
// Targets: is_websocket_upgrade, ws_is_valid_close_code, ws_unmask_payload_u64,
//          ws_read_frame, WsResponsesSession O(1) LRU record_local/evict_lane_state.
// Invariants: Only exact 16-byte base64 Sec-WebSocket-Key passes, non-minimal lengths fail,
//             64-bit XOR matches scalar oracle across all alignments, and close codes validate strictly.
module openai

import config
import encoding.base64
import json2
import server.infra
import io
import net
import net.http
import time
import tokenizer

struct WsTestReader {
	data []u8
mut:
	pos int
}

fn (mut r WsTestReader) read(mut buf []u8) !int {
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

fn make_ws_upgrade_req(ws_key string) http.Request {
	mut hdr := http.new_header()
	hdr.add(.upgrade, 'websocket')
	hdr.add(.connection, 'Upgrade')
	hdr.add_custom('Sec-WebSocket-Version', '13') or { panic(err) }
	hdr.add_custom('Sec-WebSocket-Key', ws_key) or { panic(err) }
	return http.Request{
		method: .get
		url:    '/v1/responses'
		header: hdr
	}
}

fn test_ws_upgrade_key_and_close_codes() {
	valid_key := base64.encode([]u8{len: 16, init: u8(0x42)})
	assert valid_key.len == 24
	assert infra.is_websocket_upgrade(make_ws_upgrade_req(valid_key), '/v1/responses')
	assert !infra.is_websocket_upgrade(make_ws_upgrade_req('dG9vc2hvcnQ='), '/v1/responses')
	assert !infra.is_websocket_upgrade(make_ws_upgrade_req(''), '/v1/responses')
	assert !infra.is_websocket_upgrade(make_ws_upgrade_req('A'.repeat(24)), '/v1/responses')

	for ok_code in [u16(1000), u16(1001), u16(1002), u16(1003), u16(1007), u16(1008), u16(1009),
		u16(1010), u16(1011), u16(3000), u16(4999)] {
		assert ws_is_valid_close_code(ok_code), 'expected valid close code ${ok_code}'
	}
	for bad_code in [u16(999), u16(1004), u16(1005), u16(1006), u16(1015), u16(2999), u16(5000)] {
		assert !ws_is_valid_close_code(bad_code), 'expected invalid close code ${bad_code}'
	}
}

fn test_ws_unmask_u64_parity_and_non_minimal_lengths() {
	mask := [u8(0x37), 0xfa, 0x21, 0x3d]
	for n in [0, 1, 3, 7, 8, 9, 15, 16, 31, 64] {
		mut fast := []u8{len: n, init: u8(index & 0xff)}
		mut ref := fast.clone()
		ws_unmask_payload_u64(mut fast, mask)
		for i := 0; i < ref.len; i++ {
			ref[i] ^= mask[i & 3]
		}
		assert fast == ref, 'XOR parity mismatch at len=${n}'
	}
	// Verify alignment-safe unmasking across unaligned slice start offsets.
	for off in [1, 2, 3, 5, 7] {
		mut backing := []u8{len: off + 23, init: u8((index * 7 + 3) & 0xff)}
		mut sub := unsafe { backing[off..] }
		mut ref := sub.clone()
		ws_unmask_payload_u64(mut sub, mask)
		for i := 0; i < ref.len; i++ {
			ref[i] ^= mask[i & 3]
		}
		assert sub == ref, 'unaligned XOR parity mismatch at offset=${off}'
	}

	// Non-minimal 16-bit length encoding (len=10 encoded with 126).
	nm16 := [u8(0x81), 0xfe, 0x00, 0x0a, 1, 2, 3, 4]
	mut r16 := io.new_buffered_reader(reader: &WsTestReader{ data: nm16 })
	if _ := ws_read_frame(mut r16) {
		assert false, 'non-minimal 16-bit frame length must be rejected'
	} else {
		assert err.msg().starts_with('protocol_error:')
	}

	// Non-minimal 64-bit length encoding (len=1000 encoded with 127).
	nm64 := [u8(0x81), 0xff, 0, 0, 0, 0, 0, 0, 0x03, 0xe8, 1, 2, 3, 4]
	mut r64 := io.new_buffered_reader(reader: &WsTestReader{ data: nm64 })
	if _ := ws_read_frame(mut r64) {
		assert false, 'non-minimal 64-bit frame length must be rejected'
	} else {
		assert err.msg().starts_with('protocol_error:')
	}

	// Oversized single frame must emit message_too_big (mapped to close code 1009).
	big := [u8(0x82), 0xff, 0, 0, 0, 0, 0x02, 0x00, 0x00, 0x00]
	mut r_big := io.new_buffered_reader(reader: &WsTestReader{ data: big })
	if _ := ws_read_frame(mut r_big) {
		assert false, 'oversized frame must be rejected'
	} else {
		assert err.msg().starts_with('message_too_big:')
	}
}

fn test_ws_local_store_o1_lru_eviction_and_lane_cleanup() {
	mut sess := &WsResponsesSession{
		local_store:   map[string]infra.StoredResponse{}
		local_order:   []string{}
		local_dead:    map[string]bool{}
		lane_last_ids: map[string][]string{}
		seen_streams:  map[string]bool{}
	}
	for i in 0 .. ws_local_store_max_entries + 32 {
		rec := infra.StoredResponse{
			id:     'resp_${i}'
			model:  'm'
			status: 'completed'
		}
		sess.record_local('lane-1', &rec)
	}
	assert sess.local_store.len == ws_local_store_max_entries
	assert 'resp_0' !in sess.local_store
	assert 'resp_${ws_local_store_max_entries + 31}' in sess.local_store
	sess.evict_lane_state('lane-1')
	assert sess.local_store.len == 0
}

fn make_masked_client_frame(opcode u8, fin bool, payload []u8) []u8 {
	mask := [u8(0x12), 0x34, 0x56, 0x78]
	mut out := []u8{}
	out << (if fin { u8(0x80) } else { u8(0x00) }) | (opcode & 0x0f)
	if payload.len < 126 {
		out << u8(0x80) | u8(payload.len)
	} else {
		out << u8(0x80 | 126)
		out << u8((payload.len >> 8) & 0xff)
		out << u8(payload.len & 0xff)
	}
	out << mask
	for i, b in payload {
		out << b ^ mask[i & 3]
	}
	return out
}

fn test_ws_binary_reject_max_unfragmented_close_guard_and_response_id() {
	// Pre-flight header parsing: absent -> default, valid -> exact, invalid/overflow/dup -> error.
	assert (ws_parse_max_unfragmented_message_bytes(make_ws_upgrade_req(base64.encode([]u8{len: 16, init: u8(1)}))) or {
		panic(err)
	}) == ws_max_frame_bytes
	mut req_cap := make_ws_upgrade_req(base64.encode([]u8{len: 16, init: u8(1)}))
	req_cap.header.add_custom('x-esv-websocket-max-unfragmented-message-bytes', '32') or { panic(err) }
	assert (ws_parse_max_unfragmented_message_bytes(req_cap) or { panic(err) }) == 32
	for bad_val in ['0', '-5', 'abc', '99999999999'] {
		mut bad_req := make_ws_upgrade_req(base64.encode([]u8{len: 16, init: u8(1)}))
		bad_req.header.add_custom('x-esv-websocket-max-unfragmented-message-bytes', bad_val) or {
			panic(err)
		}
		if _ := ws_parse_max_unfragmented_message_bytes(bad_req) {
			assert false, 'invalid max-unfragmented header must be rejected: ${bad_val}'
		}
	}

	// Binary frame opcode 0x02 rejected with RFC 6455 close code 1003.
	mut listener := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	addr := listener.addr() or { panic(err) }
	mut cli := net.dial_tcp(addr.str()) or { panic(err) }
	mut srv := listener.accept() or { panic(err) }
	defer {
		cli.close() or {}
		srv.close() or {}
		listener.close() or {}
	}
	mut sess := &WsResponsesSession{
		max_unfragmented_bytes: 8
		started_mono_ns:        time.sys_mono_now()
	}
	mut st := WsLoopState{}
	mut r_bin := io.new_buffered_reader(reader: &WsTestReader{
		data: make_masked_client_frame(0x02, true, [u8(0xde), 0xad])
	})
	m_bin := ws_next_data_message(mut sess, mut r_bin, mut srv, mut st, 'limit')
	assert m_bin.stop && m_bin.code == 1003
	assert st.last_tick_ns > 0

	// Unfragmented text frame exceeding max_unfragmented_bytes rejected with 1009.
	mut st2 := WsLoopState{}
	mut r_big := io.new_buffered_reader(reader: &WsTestReader{
		data: make_masked_client_frame(0x01, true, '0123456789'.bytes())
	})
	m_big := ws_next_data_message(mut sess, mut r_big, mut srv, mut st2, 'limit')
	assert m_big.stop && m_big.code == 1009

	// Close frame sets close_received and subsequent frame is ignored/stopped immediately.
	mut st3 := WsLoopState{}
	mut combined := make_masked_client_frame(0x08, true, [u8(0x03), 0xe8])
	combined << make_masked_client_frame(0x01, true, '{"type":"x"}'.bytes())
	mut r_close := io.new_buffered_reader(reader: &WsTestReader{ data: combined })
	m_c1 := ws_next_data_message(mut sess, mut r_close, mut srv, mut st3, 'limit')
	assert m_c1.stop && m_c1.code == 1000 && st3.close_received
	m_c2 := ws_next_data_message(mut sess, mut r_close, mut srv, mut st3, 'limit')
	assert m_c2.stop && m_c2.text.len == 0

	// Error JSON binds response_id when supplied.
	err_js := ws_error_json(503, 'overloaded', 'busy', 's1', 'resp_abc')
	assert err_js.contains('"stream_id":"s1"')
	assert err_js.contains('"response_id":"resp_abc"')
	err_no_rid := ws_error_json(400, 'bad', 'msg', '', '')
	assert !err_no_rid.contains('"response_id"')
}

fn test_openai_public_helpers_and_routes() {
	mut cs := config.new_config_store(config.RuntimeConfig{ served_name: 'test-m' })
	mut ctx := OpenAiProtocolState{
		cfg_store: &cs
	}
	if _ := get_eg2_engine(mut ctx, '/nonexistent_esv_eg2_dir') {
		assert false, 'missing eg2 dir must fail closed'
	}
	r_detok := handle_detokenize(mut ctx, http.Request{ method: .get })
	assert r_detok.status_code == 405
	r_tpl := handle_apply_template(mut ctx, http.Request{ method: .get })
	assert r_tpl.status_code == 405
	r_dec := handle_openai_decisions(mut ctx, http.Request{ method: .get })
	assert r_dec.status_code == 405
	r_s1 := handle_system_one(mut ctx, http.Request{ method: .get })
	assert r_s1.status_code == 405
	r_s1_cfg := handle_system_one_config(mut ctx, http.Request{ method: .get })
	assert r_s1_cfg.status_code == 200 || r_s1_cfg.status_code == 405
	s1_cat := system_one_models_catalog_json_with_vision(&config.RuntimeConfig{ served_name: 'test-m' }, true)
	assert s1_cat.contains('test-m')

	assert default_chat_template(&ctx, '') == ''
	assert default_chat_template(&ctx, 'custom_tpl') == 'custom_tpl'
	fb_tcs := collect_stream_fallback_tool_calls_raw(mut ctx, '', []tokenizer.ChatTool{}, 'stop',
		[]tokenizer.ChatMessage{}, map[string]json2.Any{}, true, false, 'req-1', '/v1/chat/completions')
	assert fb_tcs.len == 0

	cap_h := OpenAiJobCaptureHandle{}
	assert cap_h.timings_json().starts_with('{')
	assert cap_h.prompt_ms() == 0.0
	lps, cur := cap_h.logprobs_since(0)
	assert lps.len == 0 && cur == 0
	assert cap_h.prompt_logprobs().len == 0

	mut meta_st := ResponsesMetadataStore{}
	responses_meta_delete_in(mut meta_st, 'resp_missing')

	fc_json := resp_function_call_item_json('fc_1', 'c_1', 'fn_a', '{}', 'completed')
	assert fc_json.contains('"name":"fn_a"')
	re := responses_err_from('model|invalid_input|bad model', 'input')
	assert re.status_code == 400
	sl, cur_sl := slice_real_logprobs_for_chunk(mut ctx, [infra.TokenLogprob{ token_id: u32(1), logprob: f32(-0.5) }], 0, 'a', true)
	assert sl.len == 1 && cur_sl == 1
	assert format_completion_logprobs_json(mut ctx, []infra.TokenLogprob{}, 0) == 'null'
	assert format_completion_logprobs_json(mut ctx, sl, 1).contains('"tokens"')
	id1 := next_hex_id(mut ctx, 'resp_') or { panic(err) }
	id2 := next_hex_id(mut ctx, 'resp_') or { panic(err) }
	assert id1.starts_with('resp_') && id2.starts_with('resp_') && id1 != id2

	mut listener := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	addr := listener.addr() or { panic(err) }
	mut cli := net.dial_tcp(addr.str()) or { panic(err) }
	mut srv := listener.accept() or { panic(err) }
	defer {
		cli.close() or {}
		srv.close() or {}
		listener.close() or {}
	}
	stream_chat_completions_map(mut ctx, map[string]json2.Any{}, mut srv)
	stream_completions_map(mut ctx, map[string]json2.Any{}, mut srv)
	mut ws_r := io.new_buffered_reader(reader: &WsTestReader{ data: []u8{} })
	serve_responses_websocket(mut ctx, make_ws_upgrade_req('dGhlIHNhbXBsZSBub25jZQ=='), mut ws_r, mut srv)
	mut pre_r := io.new_buffered_reader(reader: &WsTestReader{ data: []u8{} })
	serve_prefill_websocket(mut ctx, make_ws_upgrade_req('dGhlIHNhbXBsZSBub25jZQ=='), mut pre_r, mut srv)
}
