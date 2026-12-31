// Scope: Unit and adversarial tests for RFC 6455 WebSocket hardening (L2.3).
// Targets: is_websocket_upgrade, ws_is_valid_close_code, ws_unmask_payload_u64,
//          ws_read_frame, WsResponsesSession O(1) LRU record_local/evict_lane_state.
// Invariants: Only exact 16-byte base64 Sec-WebSocket-Key passes, non-minimal lengths fail,
//             64-bit XOR matches scalar oracle across all alignments, and close codes validate strictly.
module openai

import config
import contracts
import encoding.base64
import json2
import server.infra
import server.protocols.shared
import strings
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
	mut r_bin := io.new_buffered_reader(
		reader: &WsTestReader{
			data: make_masked_client_frame(0x02, true, [u8(0xde), 0xad])
		}
	)
	m_bin := ws_next_data_message(mut sess, mut r_bin, mut srv, mut st, 'limit')
	assert m_bin.stop && m_bin.code == 1003
	assert st.last_tick_ns > 0

	// Unfragmented text frame exceeding max_unfragmented_bytes rejected with 1009.
	mut st2 := WsLoopState{}
	mut r_big := io.new_buffered_reader(
		reader: &WsTestReader{
			data: make_masked_client_frame(0x01, true, '0123456789'.bytes())
		}
	)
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
	mut pre_listener := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	pre_addr := pre_listener.addr() or { panic(err) }
	mut pre_cli := net.dial_tcp(pre_addr.str()) or { panic(err) }
	mut pre_srv := pre_listener.accept() or { panic(err) }
	defer {
		pre_cli.close() or {}
		pre_srv.close() or {}
		pre_listener.close() or {}
	}
	mut pre_r := io.new_buffered_reader(reader: &WsTestReader{ data: []u8{} })
	serve_prefill_websocket(mut ctx, make_ws_upgrade_req('dGhlIHNhbXBsZSBub25jZQ=='), mut pre_r, mut pre_srv)
}

fn test_ws_deadline_meta_idem_and_protocol_caps() {
	// Expired monotonic deadline rejects inside ws_read_exact_bounded before reading.
	mut r_exp := io.new_buffered_reader(reader: &WsTestReader{ data: [u8(1), 2] })
	if _ := ws_read_exact_bounded(mut r_exp, 2, i64(1), unsafe { nil }) {
		assert false, 'expired deadline must fail closed'
	} else {
		assert err.msg().starts_with('connection_limit:')
	}

	// ResponsesMetadataStore skips oversized single entries, tracks bytes, and enforces TTL.
	mut meta_st := ResponsesMetadataStore{}
	responses_meta_put_in(mut meta_st, 'k1', '{"ok":true}')
	assert responses_meta_get_in(mut meta_st, 'k1') == '{"ok":true}'
	oversized := 'x'.repeat(responses_meta_max_bytes + 1)
	responses_meta_put_in(mut meta_st, 'k1', oversized)
	assert responses_meta_get_in(mut meta_st, 'k1') == '{}'
	assert meta_st.total_bytes == 0
	responses_meta_put_in(mut meta_st, 'k_ttl', '{"v":1}')
	meta_st.created_at['k_ttl'] = time.now().unix() - responses_meta_ttl_sec - 1
	assert responses_meta_get_in(mut meta_st, 'k_ttl') == '{}'

	// SystemOneIdemStore skips single entries > s1_idem_max_bytes.
	mut idem := new_system_one_idem_store()
	big_idem := 'y'.repeat(s1_idem_max_bytes + 1)
	out_big := idem.begin(big_idem, '{}', 'r1')
	assert out_big.action == .proceed && idem.entries.len == 0 && idem.total_bytes == 0
	out_ok := idem.begin('k_ok', '{}', 'r2')
	assert out_ok.action == .proceed && idem.entries.len == 1
	idem.complete('k_ok', 200, big_idem, 'r2')
	assert idem.entries.len == 0 && idem.total_bytes == 0

	// Completions prompt/n/best_of caps.
	mut cs := config.new_config_store(config.RuntimeConfig{ served_name: 'test-m' })
	mut ctx := OpenAiProtocolState{
		cfg_store: &cs
	}
	mut arr17 := []string{cap: 17}
	for i in 0 .. 17 {
		arr17 << '"p${i}"'
	}
	r_p17 := handle_completions(mut ctx, http.Request{
		method: .post
		data:   '{"prompt":[${arr17.join(',')}]}'
	})
	assert r_p17.status_code == 400
	assert r_p17.body.contains('at most 16')

	// Decisions rejects both input+inputs and accepts inputs without missing-input error.
	r_both := handle_openai_decisions(mut ctx, http.Request{
		method: .post
		data:   '{"input":"a","inputs":["a"],"questions":[{"type":"predicate","instructions":"ok?"}]}'
	})
	assert r_both.status_code == 400
	assert r_both.body.contains('not both')
	r_inputs := handle_openai_decisions(mut ctx, http.Request{
		method: .post
		data:   '{"inputs":["hello"],"questions":[{"name":"q1","type":"predicate","instructions":"ok?"}]}'
	})
	assert r_inputs.status_code == 503, 'inputs payload should pass validation and hit overloaded: ${r_inputs.status_code} ${r_inputs.body}'

	// Embeddings / rerank / detokenize enforce <= 256 batch cap.
	mut s257 := []string{cap: 257}
	mut i257 := []string{cap: 257}
	for i in 0 .. 257 {
		s257 << '"d${i}"'
		i257 << '${i}'
	}
	r_emb := handle_embeddings(mut ctx, http.Request{
		method: .post
		data:   '{"input":[${s257.join(',')}]}'
	})
	assert r_emb.status_code == 400
	r_rr := handle_rerank(mut ctx, http.Request{
		method: .post
		data:   '{"query":"q","documents":[${s257.join(',')}]}'
	})
	assert r_rr.status_code == 400
	r_dt := handle_detokenize(mut ctx, http.Request{
		method: .post
		data:   '{"tokens":[${i257.join(',')}]}'
	})
	assert r_dt.status_code == 400

	// System One clamps oversized X-Request-Id and releases idempotency key on extraction failure.
	mut s1_hdr := http.new_header(key: .content_type, value: 'application/json')
	s1_hdr.add_custom('X-Request-Id', 'z'.repeat(200)) or { panic(err) }
	s1_hdr.add_custom('Idempotency-Key', 'idem-ext-1') or { panic(err) }
	ctx.resolve_loop_decision_fn = fn (_ int, _ bool, _ bool, _ int, _ ?bool) contracts.LoopDecision {
		return contracts.LoopDecision{ passes: 1 }
	}
	ctx.run_scheduled_request_opts_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int) {
		return []contracts.StreamDelta{}, 4, 0, 0, 0, 'error', -1
	}
	r_s1_err := handle_system_one(mut ctx, http.Request{
		method: .post
		header: s1_hdr
		data:   '{"state":"hello","fields":{"a":{"type":"text"}}}'
	})
	assert r_s1_err.status_code == 500
	got_rid := r_s1_err.header.get_custom('X-Request-Id') or { '' }
	assert got_rid.len > 0 && got_rid.len <= 128
	assert 'idem-ext-1' !in ctx.s1_idem.entries

	ctx.run_scheduled_request_opts_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int) {
		return [contracts.StreamDelta{ content: 'not-json' }], 4, 2, 0, 0, 'stop', -1
	}
	r_s1_bad := handle_system_one(mut ctx, http.Request{
		method: .post
		header: s1_hdr
		data:   '{"state":"hello","fields":{"a":{"type":"text"}}}'
	})
	assert r_s1_bad.status_code == 502
	assert 'idem-ext-1' !in ctx.s1_idem.entries

	// System One rejects ASCII space inside X-Request-Id (replaces with generated ID).
	mut sp_hdr := http.new_header(key: .content_type, value: 'application/json')
	sp_hdr.add_custom('X-Request-Id', 'bad req id') or { panic(err) }
	r_s1_sp := handle_system_one(mut ctx, http.Request{
		method: .post
		header: sp_hdr
		data:   '{"state":"hello","fields":{"a":{"type":"text"}}}'
	})
	sp_rid := r_s1_sp.header.get_custom('X-Request-Id') or { '' }
	assert sp_rid.len > 0 && !sp_rid.contains(' ')

	// Prefill WebSocket rejects invalid max-unfragmented header cleanly without closing socket.
	mut bad_pre := make_ws_upgrade_req(base64.encode([]u8{len: 16, init: u8(2)}))
	bad_pre.header.add_custom('x-esv-websocket-max-unfragmented-message-bytes', '0') or {
		panic(err)
	}
	mut listener := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	addr := listener.addr() or { panic(err) }
	mut cli := net.dial_tcp(addr.str()) or { panic(err) }
	mut srv := listener.accept() or { panic(err) }
	defer {
		cli.close() or {}
		srv.close() or {}
		listener.close() or {}
	}
	mut pre_r := io.new_buffered_reader(reader: &WsTestReader{ data: []u8{} })
	serve_prefill_websocket(mut ctx, bad_pre, mut pre_r, mut srv)
}

fn test_quorum_winner_finish_reason_and_responses_key_limit_failed_envelope() {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-m'
		max_seq_len: 1024
	})
	mut ctx := OpenAiProtocolState{
		cfg_store: &cs
	}
	mut seen_guard_fin := ['']
	mut call_idx := [0]
	ctx.parse_request_budget_extras_fn = fn (_ map[string]json2.Any, _ map[int]f32, _ bool, _ int) !infra.RequestForwardExtras {
		return infra.RequestForwardExtras{}
	}
	ctx.canonicalize_chat_history_fn = fn (msgs []tokenizer.ChatMessage, s string) ([]tokenizer.ChatMessage, string) {
		return msgs, s
	}
	ctx.canonicalize_tools_fn = fn (tools []tokenizer.ChatTool) []tokenizer.ChatTool {
		return tools
	}
	ctx.apply_auto_truncation_if_needed_fn = fn (_ map[string]json2.Any, _ int, mut _ []tokenizer.ChatMessage, _ []tokenizer.ChatTool, _ bool, _ bool, _ string, prompt string) !string {
		return prompt
	}
	ctx.resolve_loop_decision_fn = fn (_ int, _ bool, _ bool, _ int, _ ?bool) contracts.LoopDecision {
		return contracts.LoopDecision{ passes: 1 }
	}
	ctx.apply_output_security_guards_fn = fn [mut seen_guard_fin] (_ map[string]json2.Any, _ string, _ string, text string, _ []contracts.ParsedToolCall, fin string) (string, infra.ServerGuardResult) {
		if seen_guard_fin[0].len == 0 {
			seen_guard_fin[0] = fin
		}
		return text, infra.ServerGuardResult{ audit_passed: true }
	}
	ctx.cognition_ops = contracts.CognitionProtocolHooks{
		parse_wire_dialect:       fn (_ string) contracts.WireDialect {
			return .auto_detect
		}
		detect_wire_dialect:      fn (_ string) contracts.WireDialect {
			return .qwen
		}
		parse_with_wire_dialect:  fn (txt string, _ contracts.WireDialect, _ bool) ([]contracts.StreamDelta, contracts.WireTranslationResult) {
			return [contracts.StreamDelta{ content: txt }], contracts.WireTranslationResult{}
		}
		select_quorum2_consensus: fn (samples []contracts.QuorumSample) contracts.QuorumConsensusResult {
			return contracts.QuorumConsensusResult{
				selected_index: 0
				quorum_reached: samples.len >= 2
			}
		}
		mbr_select_candidate:     fn (_ []string, _ contracts.MbrMetric) contracts.MbrSelectionResult {
			return contracts.MbrSelectionResult{ selected_index: 0 }
		}
		audit_before_submit:      fn (_ string, _ []contracts.ParsedToolCall, _ bool) contracts.PreSubmitAuditResult {
			return contracts.PreSubmitAuditResult{ passed: true }
		}
	}
	// Sample 0 overloaded (via server-tool followup), samples 1-2 succeed with 'stop' -> winner finish_reason='stop'.
	ctx.maybe_run_chat_server_tools_fn = fn (_ []tokenizer.ChatMessage, _ []tokenizer.ChatTool, _ bool, _ bool, _ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras, _ string, c string, r string, mut _ []contracts.ParsedToolCall, mut _ []string, _ string, pt int, ct int) (string, string, string, int, int) {
		return c, r, 'overloaded', pt, ct
	}
	ctx.run_scheduled_request_with_cache_fn = fn [mut call_idx] (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []infra.TokenLogprob, string, int) {
		call_idx[0]++
		return []contracts.StreamDelta{}, 4, 1, 0, 0, 'stop', -1, []infra.TokenLogprob{}, '', 0
	}
	ctx.run_scheduled_request_with_meta_fn = fn [mut call_idx] (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []infra.TokenLogprob, string) {
		call_idx[0]++
		return [contracts.StreamDelta{ content: 'ok' }], 4, 2, 0, 0, 'stop', -1, []infra.TokenLogprob{}, ''
	}
	r_q := handle_chat_completions(mut ctx, http.Request{
		method: .post
		data:   '{"model":"test-m","quorum_consensus":true,"messages":[{"role":"user","content":"hi"}]}'
	})
	assert r_q.status_code == 200, 'quorum failed: ${r_q.status_code} ${r_q.body}'
	assert r_q.body.contains('"finish_reason":"stop"'), 'expected winner finish_reason: ${r_q.body}'
	assert !r_q.body.contains('"finish_reason":"overloaded"')
	assert seen_guard_fin[0] == 'stop', 'expected guard finish_reason=stop, got=${seen_guard_fin[0]}'

	// H8: Sample 0 generation error breaks early out of Quorum loop without calling extra samples.
	ctx.maybe_run_chat_server_tools_fn = unsafe { nil }
	call_idx[0] = 0
	ctx.run_scheduled_request_with_cache_fn = fn [mut call_idx] (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []infra.TokenLogprob, string, int) {
		call_idx[0]++
		return []contracts.StreamDelta{}, 4, 1, 0, 0, 'error', -1, []infra.TokenLogprob{}, '', 0
	}
	ctx.run_scheduled_request_with_meta_fn = fn [mut call_idx] (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []infra.TokenLogprob, string) {
		call_idx[0]++
		return [contracts.StreamDelta{ content: 'wasted' }], 4, 1, 0, 0, 'stop', -1, []infra.TokenLogprob{}, ''
	}
	r_q_all_err := handle_chat_completions(mut ctx, http.Request{
		method: .post
		data:   '{"model":"test-m","quorum_consensus":true,"messages":[{"role":"user","content":"hi"}]}'
	})
	assert r_q_all_err.status_code == 500
	assert call_idx[0] == 1, 'quorum must break early on saw_gen_error, got calls=${call_idx[0]}'

	// H8: Sample 1 generation error breaks early before sample 2.
	call_idx[0] = 0
	ctx.run_scheduled_request_with_cache_fn = fn [mut call_idx] (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []infra.TokenLogprob, string, int) {
		call_idx[0]++
		return [contracts.StreamDelta{ content: 'first' }], 4, 1, 0, 0, 'stop', -1, []infra.TokenLogprob{}, '', 0
	}
	ctx.run_scheduled_request_with_meta_fn = fn [mut call_idx] (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []infra.TokenLogprob, string) {
		call_idx[0]++
		return []contracts.StreamDelta{}, 4, 1, 0, 0, 'error', -1, []infra.TokenLogprob{}, ''
	}
	r_q_mid_err := handle_chat_completions(mut ctx, http.Request{
		method: .post
		data:   '{"model":"test-m","quorum_consensus":true,"messages":[{"role":"user","content":"hi"}]}'
	})
	assert r_q_mid_err.status_code == 200
	assert call_idx[0] == 2, 'quorum must break early on sample 1 error, got calls=${call_idx[0]}'

	// H1: finish_reason=length with unclosed code fence and failing heuristic audit returns HTTP 200 + X-ESV-Audit-Passed: false.
	ctx.cognition_ops = contracts.CognitionProtocolHooks{
		...ctx.cognition_ops
		audit_before_submit: fn (_ string, _ []contracts.ParsedToolCall, _ bool) contracts.PreSubmitAuditResult {
			return contracts.PreSubmitAuditResult{
				passed:   false
				failures: ['unclosed_code_fence']
			}
		}
	}
	ctx.run_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []infra.TokenLogprob, string, int) {
		return [contracts.StreamDelta{ content: '```python\nprint(1)' }], 4, 5, 0, 0, 'length', -1, []infra.TokenLogprob{}, '', 0
	}
	r_trunc := handle_chat_completions(mut ctx, http.Request{
		method: .post
		data:   '{"model":"test-m","messages":[{"role":"user","content":"code"}]}'
	})
	assert r_trunc.status_code == 200, 'truncated code fence must not 503: ${r_trunc.status_code} ${r_trunc.body}'
	assert (r_trunc.header.get_custom('X-ESV-Audit-Passed') or { '' }) == 'false'

	// H1: Unwired output guard still fails closed with HTTP 503.
	ctx.apply_output_security_guards_fn = unsafe { nil }
	r_unwired := handle_chat_completions(mut ctx, http.Request{
		method: .post
		data:   '{"model":"test-m","messages":[{"role":"user","content":"code"}]}'
	})
	assert r_unwired.status_code == 503

	// Restore guard for remaining stream tests.
	ctx.apply_output_security_guards_fn = fn (_ map[string]json2.Any, _ string, _ string, text string, _ []contracts.ParsedToolCall, _ string) (string, infra.ServerGuardResult) {
		return text, infra.ServerGuardResult{ audit_passed: true }
	}

	// H11: stream_options.include_usage=false is accepted and response.completed still includes usage.
	mut completed_ev := ['']
	ctx.stream_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras, on_start fn (int) bool, on_delta fn (contracts.StreamDelta) bool) (int, int, int, int, string, int, string, int) {
		_ = on_start(3)
		_ = on_delta(contracts.StreamDelta{ content: 'hi' })
		return 3, 2, 0, 0, 'stop', -1, '', 0
	}
	prep_u := PreparedResponsesRequest{
		model_name: 'test-m'
	}
	_, _, _, _, _, ok_u := run_responses_stream(mut ctx, &prep_u, 'resp_usage', 1234, fn [mut completed_ev] (ev string, payload string) bool {
		if ev == 'response.completed' {
			completed_ev[0] = payload
		}
		return true
	})
	assert ok_u
	assert completed_ev[0].contains('"usage":{"input_tokens":3'), 'expected usage in response.completed: ${completed_ev[0]}'
	r_opt_u := handle_responses(mut ctx, http.Request{
		method: .post
		data:   '{"model":"test-m","input":"hi","stream":true,"stream_options":{"include_usage":false}}'
	})
	assert r_opt_u.status_code == 200
		&& r_opt_u.body.contains('event: response.completed\n')
		&& r_opt_u.body.contains('"usage":{"input_tokens":3'), 'expected accepted stream_options.include_usage=false with usage in response.completed: ${r_opt_u.status_code} ${r_opt_u.body}'

	// Exact 512 unique tool-arg keys (including multi-chunk 512th key) succeeds cleanly.
	mut done_512_args := ['']
	ctx.stream_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras, on_start fn (int) bool, on_delta fn (contracts.StreamDelta) bool) (int, int, int, int, string, int, string, int) {
		_ = on_start(1)
		_ = on_delta(contracts.StreamDelta{
			tool_call_delta: contracts.ToolCallDelta{
				is_start: true
				name:     'fn_512'
			}
		})
		for i in 0 .. 511 {
			assert on_delta(contracts.StreamDelta{
				tool_call_delta: contracts.ToolCallDelta{
					arg_key:   'k${i}'
					arg_delta: 'v'
				}
			})
		}
		assert on_delta(contracts.StreamDelta{
			tool_call_delta: contracts.ToolCallDelta{
				arg_key:   'k511'
				arg_delta: 'a'
			}
		})
		assert on_delta(contracts.StreamDelta{
			tool_call_delta: contracts.ToolCallDelta{
				arg_key:   'k511'
				arg_delta: 'b'
				is_end:    true
			}
		})
		return 1, 1, 0, 0, 'stop', -1, '', 0
	}
	prep := PreparedResponsesRequest{
		model_name:          'test-m'
		parallel_tool_calls: true
	}
	_, _, _, _, _, ok_512 := run_responses_stream(mut ctx, &prep, 'resp_512_ok', 1234, fn [mut done_512_args] (ev string, payload string) bool {
		if ev == 'response.function_call_arguments.done' {
			done_512_args[0] = payload
		}
		return true
	})
	assert ok_512, 'exact 512 unique keys with multi-chunk 512th key must succeed'
	assert done_512_args[0].contains('\\"k511\\":\\"ab\\"'), 'expected multi-chunk 512th key in done args: ${done_512_args[0]}'

	// Responses 513th unique tool-arg key rejects immediately on chunk 1 with response.failed.
	mut failed_ev := ['']
	mut accepted_keys := [0]
	ctx.stream_scheduled_request_with_cache_fn = fn [mut accepted_keys] (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras, on_start fn (int) bool, on_delta fn (contracts.StreamDelta) bool) (int, int, int, int, string, int, string, int) {
		_ = on_start(1)
		_ = on_delta(contracts.StreamDelta{
			tool_call_delta: contracts.ToolCallDelta{
				is_start: true
				name:     'fn_many'
			}
		})
		for i in 0 .. 514 {
			if !on_delta(contracts.StreamDelta{
				tool_call_delta: contracts.ToolCallDelta{
					arg_key:   'k${i}'
					arg_delta: 'v'
				}
			}) {
				break
			}
			accepted_keys[0]++
		}
		return 1, 1, 0, 0, 'stop', -1, '', 0
	}
	_, _, _, _, _, ok_resp := run_responses_stream(mut ctx, &prep, 'resp_keylim', 1234, fn [mut failed_ev] (ev string, payload string) bool {
		if ev == 'response.failed' {
			failed_ev[0] = payload
		}
		return true
	})
	assert !ok_resp
	assert accepted_keys[0] == 512, 'expected exactly 512 accepted keys before 513th rejected, got ${accepted_keys[0]}'
	fe := failed_ev[0]
	assert fe.contains('"response":{') && fe.contains('"status":"failed"')
		&& fe.contains('"id":"resp_keylim"') && fe.contains('"code":"tool_args_key_limit_exceeded"'), 'expected response.failed envelope with failed response object: ${fe}'

	// handle_responses(stream=true) preserves emitted response.failed SSE event instead of discarding it as 500.
	r_stream_keylim := handle_responses(mut ctx, http.Request{
		method: .post
		data:   '{"model":"test-m","input":"hi","stream":true}'
	})
	assert r_stream_keylim.status_code == 200, 'expected 200 SSE carrying response.failed, got ${r_stream_keylim.status_code}: ${r_stream_keylim.body}'
	assert r_stream_keylim.body.contains('event: response.failed\n')
		&& r_stream_keylim.body.contains('"code":"tool_args_key_limit_exceeded"'), 'expected response.failed SSE body: ${r_stream_keylim.body}'

	// Phase B-Fix (H1 gap): streaming /v1/responses with a wired guard finding emits sanitized
	// output and completes cleanly; unwired guard emits response.failed.
	mut wired_done := ['']
	ctx.stream_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras, on_start fn (int) bool, on_delta fn (contracts.StreamDelta) bool) (int, int, int, int, string, int, string, int) {
		_ = on_start(2)
		_ = on_delta(contracts.StreamDelta{ content: 'raw unsafe' })
		return 2, 2, 0, 0, 'stop', -1, '', 0
	}
	ctx.apply_output_security_guards_fn = fn (_ map[string]json2.Any, _ string, _ string, _ string, _ []contracts.ParsedToolCall, _ string) (string, infra.ServerGuardResult) {
		return 'sanitized ok', infra.ServerGuardResult{
			audit_passed:  false
			audit_reasons: ['markdown_exfil_sanitized']
		}
	}
	_, _, _, _, _, ok_wired := run_responses_stream(mut ctx, &prep_u, 'resp_guard_ok', 1234, fn [mut wired_done] (ev string, payload string) bool {
		if ev == 'response.completed' {
			wired_done[0] = payload
		}
		return true
	})
	assert ok_wired
	assert wired_done[0].contains('"output_text":"sanitized ok"'), 'expected sanitized completed output: ${wired_done[0]}'

	mut unwired_fail := ['']
	ctx.apply_output_security_guards_fn = unsafe { nil }
	_, _, _, _, _, ok_unwired := run_responses_stream(mut ctx, &prep_u, 'resp_guard_unwired', 1234, fn [mut unwired_fail] (ev string, payload string) bool {
		if ev == 'response.failed' {
			unwired_fail[0] = payload
		}
		return true
	})
	assert !ok_unwired
	assert unwired_fail[0].contains('"code":"output_guard_failed"') && unwired_fail[0].contains('"status":"failed"'), 'expected response.failed on unwired guard: ${unwired_fail[0]}'

	// Non-streaming /v1/responses unwired guard returns HTTP 503.
	ctx.parse_request_budget_extras_fn = fn (_ map[string]json2.Any, _ map[int]f32, _ bool, _ int) !infra.RequestForwardExtras {
		return infra.RequestForwardExtras{}
	}
	ctx.run_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []infra.TokenLogprob, string, int) {
		return [contracts.StreamDelta{ content: 'hi' }], 2, 1, 0, 0, 'stop', -1, []infra.TokenLogprob{}, '', 0
	}
	r_ns_unwired := handle_responses(mut ctx, http.Request{
		method: .post
		data:   '{"model":"test-m","input":"hello"}'
	})
	assert r_ns_unwired.status_code == 503, 'expected 503 for non-stream unwired guard, got ${r_ns_unwired.status_code}: ${r_ns_unwired.body}'

	// Streaming /v1/responses unwired guard after stream started emits SSE response.failed.
	r_s_unwired_started := handle_responses(mut ctx, http.Request{
		method: .post
		data:   '{"model":"test-m","input":"hello","stream":true}'
	})
	assert r_s_unwired_started.status_code == 200
		&& r_s_unwired_started.body.contains('event: response.failed\n')
		&& r_s_unwired_started.body.contains('"code":"output_guard_failed"'), 'expected SSE response.failed after start: ${r_s_unwired_started.status_code} ${r_s_unwired_started.body}'

	// Streaming /v1/responses unwired guard before stream started emits ZERO SSE events
	// (so stream_responses_map keeps headers_sent=false) and returns HTTP 503 matching non-stream.
	ctx.stream_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras, _ fn (int) bool, _ fn (contracts.StreamDelta) bool) (int, int, int, int, string, int, string, int) {
		return 2, 0, 0, 0, 'stop', -1, '', 0
	}
	mut pre_ev_count := [0]
	_, fin_pre, _, _, _, ok_pre := run_responses_stream(mut ctx, &prep_u, 'resp_guard_pre', 1234, fn [mut pre_ev_count] (_ string, _ string) bool {
		pre_ev_count[0]++
		return true
	})
	assert !ok_pre && fin_pre == 'output_guard_unwired' && pre_ev_count[0] == 0, 'pre-start unwired guard must emit 0 SSE events: ok=${ok_pre} fin=${fin_pre} events=${pre_ev_count[0]}'
	r_s_unwired_pre := handle_responses(mut ctx, http.Request{
		method: .post
		data:   '{"model":"test-m","input":"hello","stream":true}'
	})
	assert r_s_unwired_pre.status_code == 503 && r_s_unwired_pre.body.contains('output_guard_unwired'), 'expected 503 before SSE start on unwired guard, got ${r_s_unwired_pre.status_code}: ${r_s_unwired_pre.body}'
}

fn read_all_tcp(mut cli net.TcpConn) string {
	cli.set_read_timeout(500 * time.millisecond)
	mut out := []u8{}
	mut chunk := []u8{len: 4096}
	for {
		n := cli.read(mut chunk) or { break }
		if n <= 0 {
			break
		}
		out << chunk[..n]
	}
	return out.bytestr()
}

fn test_no_synthesized_logprobs_and_stream_delta_error_code_sanitized() {
	// Sanitizer strips raw tool markup/newlines and enforces max 64-byte allowlisted error code.
	raw_bad := 'tool_call_truncated:<tool_call>secret prompt\n123'
	safe := sanitize_stream_error_code(raw_bad)
	assert safe == 'tool_call_truncated:tool_callsecretprompt123'
	assert !safe.contains('<') && !safe.contains('>') && !safe.contains(' ') && !safe.contains('\n')
	assert sanitize_stream_error_code('<script>').len > 0
	assert sanitize_stream_error_code('x'.repeat(120)).len == 64

	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-m'
		max_seq_len: 1024
	})
	mut ctx := OpenAiProtocolState{
		cfg_store: &cs
	}
	ctx.parse_request_budget_extras_fn = fn (_ map[string]json2.Any, _ map[int]f32, want_lp bool, top_lp int) !infra.RequestForwardExtras {
		return infra.RequestForwardExtras{
			want_logprobs: want_lp
			top_logprobs:  top_lp
		}
	}
	ctx.canonicalize_chat_history_fn = fn (msgs []tokenizer.ChatMessage, s string) ([]tokenizer.ChatMessage, string) {
		return msgs, s
	}
	ctx.canonicalize_tools_fn = fn (tools []tokenizer.ChatTool) []tokenizer.ChatTool {
		return tools
	}
	ctx.apply_auto_truncation_if_needed_fn = fn (_ map[string]json2.Any, _ int, mut _ []tokenizer.ChatMessage, _ []tokenizer.ChatTool, _ bool, _ bool, _ string, prompt string) !string {
		return prompt
	}
	ctx.resolve_loop_decision_fn = fn (_ int, _ bool, _ bool, _ int, _ ?bool) contracts.LoopDecision {
		return contracts.LoopDecision{ passes: 1 }
	}
	ctx.apply_output_security_guards_fn = fn (_ map[string]json2.Any, _ string, _ string, text string, _ []contracts.ParsedToolCall, _ string) (string, infra.ServerGuardResult) {
		return text, infra.ServerGuardResult{ audit_passed: true }
	}
	ctx.cognition_ops = contracts.CognitionProtocolHooks{
		parse_wire_dialect:      fn (_ string) contracts.WireDialect {
			return .auto_detect
		}
		detect_wire_dialect:     fn (_ string) contracts.WireDialect {
			return .qwen
		}
		parse_with_wire_dialect: fn (txt string, _ contracts.WireDialect, _ bool) ([]contracts.StreamDelta, contracts.WireTranslationResult) {
			return [contracts.StreamDelta{ content: txt }], contracts.WireTranslationResult{}
		}
		audit_before_submit:     fn (_ string, _ []contracts.ParsedToolCall, _ bool) contracts.PreSubmitAuditResult {
			return contracts.PreSubmitAuditResult{ passed: true }
		}
	}
	// Non-stream chat completions with logprobs=true and empty backend lps must NOT fabricate 0.0 logprobs.
	ctx.run_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []infra.TokenLogprob, string, int) {
		return [contracts.StreamDelta{ content: 'hello world' }], 3, 2, 0, 0, 'stop', -1, []infra.TokenLogprob{}, '', 0
	}
	r_chat_lp := handle_chat_completions(mut ctx, http.Request{
		method: .post
		data:   '{"model":"test-m","logprobs":true,"messages":[{"role":"user","content":"hi"}]}'
	})
	assert r_chat_lp.status_code == 200
	assert r_chat_lp.body.contains('"logprobs":null'), 'empty backend lps must emit null, not fabricated 0.0: ${r_chat_lp.body}'
	assert !r_chat_lp.body.contains('0.000000')

	// Stream chat completions with logprobs=true and empty backend lps must omit fake logprobs.
	r_chat_slp := handle_chat_completions(mut ctx, http.Request{
		method: .post
		data:   '{"model":"test-m","stream":true,"logprobs":true,"messages":[{"role":"user","content":"hi"}]}'
	})
	assert r_chat_slp.status_code == 200
	assert !r_chat_slp.body.contains('0.000000') && !r_chat_slp.body.contains('"content":[{')

	// StreamDelta.error_code fails closed with HTTP 502 and sanitized code (no raw markup leak).
	ctx.run_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []infra.TokenLogprob, string, int) {
		return [contracts.StreamDelta{ error_code: 'tool_call_truncated:<tool_call>bad\n' }], 3, 1, 0, 0, 'stop', -1, []infra.TokenLogprob{}, '', 0
	}
	r_chat_err := handle_chat_completions(mut ctx, http.Request{
		method: .post
		data:   '{"model":"test-m","messages":[{"role":"user","content":"hi"}]}'
	})
	assert r_chat_err.status_code == 502, 'expected 502 on StreamDelta.error_code, got ${r_chat_err.status_code}: ${r_chat_err.body}'
	assert !r_chat_err.body.contains('<tool_call>') && r_chat_err.body.contains('tool_call_truncated')

	r_chat_serr := handle_chat_completions(mut ctx, http.Request{
		method: .post
		data:   '{"model":"test-m","stream":true,"messages":[{"role":"user","content":"hi"}]}'
	})
	assert r_chat_serr.status_code == 502
	assert !r_chat_serr.body.contains('<tool_call>') && r_chat_serr.body.contains('tool_call_truncated')

	// /v1/responses streaming propagates StreamDelta.error_code via response.failed with zero raw markup.
	mut resp_failed_ev := ['']
	ctx.stream_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras, on_start fn (int) bool, on_delta fn (contracts.StreamDelta) bool) (int, int, int, int, string, int, string, int) {
		_ = on_start(2)
		_ = on_delta(contracts.StreamDelta{ error_code: 'tool_call_truncated:<secret>' })
		return 2, 1, 0, 0, 'stop', -1, '', 0
	}
	prep_e := PreparedResponsesRequest{ model_name: 'test-m' }
	_, _, _, _, _, ok_e := run_responses_stream(mut ctx, &prep_e, 'resp_delta_err', 1234, fn [mut resp_failed_ev] (ev string, payload string) bool {
		if ev == 'response.failed' {
			resp_failed_ev[0] = payload
		}
		return true
	})
	assert !ok_e
	assert resp_failed_ev[0].contains('tool_call_truncated') && !resp_failed_ev[0].contains('<secret>')

	// Non-streaming /v1/responses fails closed with HTTP 502 on StreamDelta.error_code (Finding #2).
	ctx.run_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []infra.TokenLogprob, string, int) {
		return [contracts.StreamDelta{ error_code: 'tool_call_truncated:<secret>' }], 2, 1, 0, 0, 'stop', -1, []infra.TokenLogprob{}, '', 0
	}
	r_resp_ns_err := handle_responses(mut ctx, http.Request{
		method: .post
		data:   '{"model":"test-m","input":"hi"}'
	})
	assert r_resp_ns_err.status_code == 502, 'expected 502 on non-stream /v1/responses error_code, got ${r_resp_ns_err.status_code}: ${r_resp_ns_err.body}'
	assert r_resp_ns_err.body.contains('tool_call_truncated') && !r_resp_ns_err.body.contains('<secret>')

	// /v1/completions non-stream & buffered stream omit fabricated logprobs and fail closed with 502.
	ctx.run_scheduled_request_with_meta_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []infra.TokenLogprob, string) {
		return [contracts.StreamDelta{ content: 'hello' }], 2, 1, 0, 0, 'stop', -1, []infra.TokenLogprob{}, ''
	}
	r_cmp_lp := handle_completions(mut ctx, http.Request{
		method: .post
		data:   '{"model":"test-m","prompt":"hi","logprobs":1}'
	})
	assert r_cmp_lp.status_code == 200 && r_cmp_lp.body.contains('"logprobs":null') && !r_cmp_lp.body.contains('0.000000')
	r_cmp_slp := handle_completions(mut ctx, http.Request{
		method: .post
		data:   '{"model":"test-m","prompt":"hi","stream":true,"logprobs":1}'
	})
	assert r_cmp_slp.status_code == 200 && !r_cmp_slp.body.contains('0.000000')
	ctx.run_scheduled_request_with_meta_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []infra.TokenLogprob, string) {
		return [contracts.StreamDelta{ error_code: 'tool_call_truncated:<secret>' }], 2, 1, 0, 0, 'stop', -1, []infra.TokenLogprob{}, ''
	}
	r_cmp_err := handle_completions(mut ctx, http.Request{
		method: .post
		data:   '{"model":"test-m","prompt":"hi"}'
	})
	assert r_cmp_err.status_code == 502 && r_cmp_err.body.contains('tool_call_truncated') && !r_cmp_err.body.contains('<secret>')
	r_cmp_serr := handle_completions(mut ctx, http.Request{
		method: .post
		data:   '{"model":"test-m","prompt":"hi","stream":true}'
	})
	assert r_cmp_serr.status_code == 502 && r_cmp_serr.body.contains('tool_call_truncated') && !r_cmp_serr.body.contains('<secret>')

	// Live stream_chat_completions_map mid-stream error_code + overloaded return must emit event: error once (Finding #9 & #12).
	mut listener := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	addr := listener.addr() or { panic(err) }
	defer {
		listener.close() or {}
	}
	ctx.stream_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras, on_start fn (int) bool, on_delta fn (contracts.StreamDelta) bool) (int, int, int, int, string, int, string, int) {
		_ = on_start(2)
		assert !on_delta(contracts.StreamDelta{ error_code: 'tool_call_truncated:<secret>' })
		return 2, 1, 0, 0, 'overloaded', -1, '', 0
	}
	mut cli1 := net.dial_tcp(addr.str()) or { panic(err) }
	mut srv1 := listener.accept() or { panic(err) }
	chat_map := (json2.decode[json2.Any]('{"model":"test-m","stream":true,"messages":[{"role":"user","content":"hi"}]}') or {
		panic(err)
	}).as_map()
	stream_chat_completions_map(mut ctx, chat_map, mut srv1)
	srv1.close() or {}
	s1 := read_all_tcp(mut cli1)
	cli1.close() or {}
	assert s1.contains('event: error') && s1.contains('tool_call_truncated'), 'expected chat SSE error: ${s1}'
	assert !s1.contains('<secret>') && !s1.contains('overloaded') && !s1.contains('"finish_reason":"stop"')

	// Live stream_completions_map mid-stream error_code + overloaded return must emit event: error once.
	ctx.stream_scheduled_request_opts_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras, on_start fn (int) bool, on_delta fn (contracts.StreamDelta) bool) (int, int, int, int, string, int) {
		_ = on_start(2)
		assert !on_delta(contracts.StreamDelta{ error_code: 'tool_call_truncated:<secret>' })
		return 2, 1, 0, 0, 'overloaded', -1
	}
	mut cli2 := net.dial_tcp(addr.str()) or { panic(err) }
	mut srv2 := listener.accept() or { panic(err) }
	cmp_map := (json2.decode[json2.Any]('{"model":"test-m","stream":true,"prompt":"hi"}') or {
		panic(err)
	}).as_map()
	stream_completions_map(mut ctx, cmp_map, mut srv2)
	srv2.close() or {}
	s2 := read_all_tcp(mut cli2)
	cli2.close() or {}
	assert s2.contains('event: error') && s2.contains('tool_call_truncated'), 'expected completions SSE error: ${s2}'
	assert !s2.contains('<secret>') && !s2.contains('overloaded') && !s2.contains('"finish_reason":"stop"')

	// Live serve_prefill_websocket commit error_code sends 502 sanitized error and skips commit.done.
	ctx.has_model_or_hooks = true
	ctx.guest_guard_active_fn = fn () bool {
		return false
	}
	payload := '{"type":"commit","prompt":"hello"}'.bytes()
	mask := [u8(0x12), 0x34, 0x56, 0x78]
	mut frame := []u8{cap: 6 + payload.len}
	frame << u8(0x81) // FIN + text
	frame << u8(0x80 | u8(payload.len)) // masked + len < 126
	frame << mask
	for i, b in payload {
		frame << b ^ mask[i & 3]
	}
	mut cli3 := net.dial_tcp(addr.str()) or { panic(err) }
	mut srv3 := listener.accept() or { panic(err) }
	mut ws_r3 := io.new_buffered_reader(reader: &WsTestReader{ data: frame })
	serve_prefill_websocket(mut ctx, make_ws_upgrade_req('dGhlIHNhbXBsZSBub25jZQ=='), mut ws_r3, mut srv3)
	srv3.close() or {}
	s3 := read_all_tcp(mut cli3)
	cli3.close() or {}
	assert s3.contains('502') && s3.contains('tool_call_truncated') && !s3.contains('<secret>') && !s3.contains('commit.done'), 'expected WS 502 without commit.done: ${s3}'
}

fn test_w9c1_05_tool_choice_none_strips_tool_call_delimiters_in_stream() {
	// Direct streaming stripper checks: split blocks, interior payload, mixed case, false prefixes, nested unclosed fail-closed, EOF flush.
	mut st := shared.ToolCallTagStripper{}
	mut out := ''
	for chunk in ['Hello <to', 'ol_call>payload</TO', 'OL_CALL> world <tool', 'box <to<tool_call>ok'] {
		seg, _ := st.feed_with_lps(chunk, []infra.TokenLogprob{}, []int{})
		out += seg
	}
	tail_s, _ := st.flush_with_lps()
	out += tail_s
	assert out == 'Hello  world <toolbox ', 'unexpected stripped output: `${out}`'

	mut st_tail := shared.ToolCallTagStripper{}
	head_s, _ := st_tail.feed_with_lps('end <tool', []infra.TokenLogprob{}, []int{})
	assert head_s == 'end '
	rem_s, _ := st_tail.flush_with_lps()
	assert rem_s == '<tool'

	// Byte-aligned logprob preservation across buffered prefix, stripped tag, and EOF flush.
	mut st_lp := shared.ToolCallTagStripper{}
	mk_lps := fn (text string, base_lp f32) ([]infra.TokenLogprob, []int) {
		mut lps := []infra.TokenLogprob{cap: text.len}
		mut lens := []int{cap: text.len}
		for i, b in text.bytes() {
			lps << infra.TokenLogprob{
				token_id: u32(b) + 1
				logprob:  base_lp - f32(i) * f32(0.01)
			}
			lens << 1
		}
		return lps, lens
	}
	l1, n1 := mk_lps('A<to', f32(-0.1))
	t1, p1 := st_lp.feed_with_lps('A<to', l1, n1)
	assert t1 == 'A' && p1.len == 1 && p1[0].token_id == u32(`A`) + 1
	l2, n2 := mk_lps('ol_call>{"k":1}</tool_call>x', f32(-0.2))
	t2, p2 := st_lp.feed_with_lps('ol_call>{"k":1}</tool_call>x', l2, n2)
	assert t2 == 'x' && p2.len == 1 && p2[0].token_id == u32(`x`) + 1
	l3, n3 := mk_lps('<to', f32(-0.3))
	t3, p3 := st_lp.feed_with_lps('<to', l3, n3)
	assert t3 == '' && p3.len == 0
	t4, p4 := st_lp.flush_with_lps()
	assert t4 == '<to' && p4.len == 3 && p4[0].token_id == u32(`<`) + 1 && p4[2].token_id == u32(`o`) + 1

	// Straddling multi-char token across pend_start keeps byte-level logprob alignment.
	mut st_strad_tag := shared.ToolCallTagStripper{}
	st_t1, st_p1 := st_strad_tag.feed_with_lps('a<to', [infra.TokenLogprob{ token_id: 901, logprob: f32(-0.1) }], [4])
	assert st_t1 == 'a' && st_p1.len == 0
	st_t2, st_p2 := st_strad_tag.feed_with_lps('ol_call>{"s":1}</tool_call>y', [
		infra.TokenLogprob{ token_id: 902, logprob: f32(-0.2) },
		infra.TokenLogprob{ token_id: u32(`y`) + 1, logprob: f32(-0.3) },
	], [27, 1])
	assert st_t2 == 'y' && st_p2.len == 1 && st_p2[0].token_id == u32(`y`) + 1

	mut st_strad_prose := shared.ToolCallTagStripper{}
	sp_t1, _ := st_strad_prose.feed_with_lps('a<to', [infra.TokenLogprob{ token_id: 911, logprob: f32(-0.1) }], [4])
	assert sp_t1 == 'a'
	sp_t2, sp_p2 := st_strad_prose.feed_with_lps('olbox', [infra.TokenLogprob{ token_id: 912, logprob: f32(-0.2) }], [5])
	assert sp_t2 == '<toolbox' && sp_p2.len == 2 && sp_p2[0].token_id == 911 && sp_p2[1].token_id == 912

	// End-to-end live SSE via stream_chat_completions_map with tool_choice: "none".
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-m'
		max_seq_len: 1024
	})
	mut ctx := OpenAiProtocolState{
		cfg_store: &cs
	}
	ctx.parse_request_budget_extras_fn = fn (_ map[string]json2.Any, _ map[int]f32, want_lp bool, top_lp int) !infra.RequestForwardExtras {
		return infra.RequestForwardExtras{
			want_logprobs: want_lp
			top_logprobs:  top_lp
		}
	}
	ctx.canonicalize_chat_history_fn = fn (msgs []tokenizer.ChatMessage, s string) ([]tokenizer.ChatMessage, string) {
		return msgs, s
	}
	ctx.canonicalize_tools_fn = fn (tools []tokenizer.ChatTool) []tokenizer.ChatTool {
		return tools
	}
	ctx.apply_auto_truncation_if_needed_fn = fn (_ map[string]json2.Any, _ int, mut _ []tokenizer.ChatMessage, _ []tokenizer.ChatTool, _ bool, _ bool, _ string, prompt string) !string {
		return prompt
	}
	ctx.apply_output_security_guards_fn = fn (_ map[string]json2.Any, _ string, _ string, text string, _ []contracts.ParsedToolCall, _ string) (string, infra.ServerGuardResult) {
		return text, infra.ServerGuardResult{ audit_passed: true }
	}
	ctx.cognition_ops = contracts.CognitionProtocolHooks{
		parse_wire_dialect:      fn (_ string) contracts.WireDialect {
			return .auto_detect
		}
		detect_wire_dialect:     fn (_ string) contracts.WireDialect {
			return .qwen
		}
		parse_with_wire_dialect: fn (txt string, _ contracts.WireDialect, _ bool) ([]contracts.StreamDelta, contracts.WireTranslationResult) {
			return [contracts.StreamDelta{ content: txt }], contracts.WireTranslationResult{}
		}
		audit_before_submit:     fn (_ string, _ []contracts.ParsedToolCall, _ bool) contracts.PreSubmitAuditResult {
			return contracts.PreSubmitAuditResult{ passed: true }
		}
	}
	ctx.resolve_loop_decision_fn = fn (_ int, _ bool, _ bool, _ int, _ ?bool) contracts.LoopDecision {
		return contracts.LoopDecision{
			passes: 1
		}
	}
	ctx.stream_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras, on_start fn (int) bool, on_delta fn (contracts.StreamDelta) bool) (int, int, int, int, string, int, string, int) {
		_ = on_start(4)
		_ = on_delta(contracts.StreamDelta{ content: 'Before <to' })
		_ = on_delta(contracts.StreamDelta{ content: 'ol_call>{"name":"exec"}</tool_call> After <tool' })
		_ = on_delta(contracts.StreamDelta{
			tool_call: contracts.ParsedToolCall{ name: 'exec' }
		})
		return 4, 3, 0, 0, 'stop', -1, '', 0
	}
	mut listener := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	addr := listener.addr() or { panic(err) }
	defer {
		listener.close() or {}
	}
	mut cli := net.dial_tcp(addr.str()) or { panic(err) }
	mut srv := listener.accept() or { panic(err) }
	req_map := (json2.decode[json2.Any]('{"model":"test-m","stream":true,"tool_choice":"none","tools":[{"type":"function","function":{"name":"exec","parameters":{"type":"object"}}}],"messages":[{"role":"user","content":"hi"}]}') or {
		panic(err)
	}).as_map()
	stream_chat_completions_map(mut ctx, req_map, mut srv)
	srv.close() or {}
	sse := read_all_tcp(mut cli)
	cli.close() or {}
	assert !sse.contains('<tool_call>') && !sse.contains('</tool_call>'), 'raw tool_call delimiter leaked: ${sse}'
	assert !sse.contains('"name":"exec"'), 'interior tool_call JSON leaked: ${sse}'
	assert !sse.contains('"tool_calls"'), 'tool_calls emitted under tool_choice=none: ${sse}'
	assert sse.contains('Before ') && sse.contains(' After ') && sse.contains('<tool'), 'prose or flushed tail lost: ${sse}'
	assert sse.contains('"finish_reason":"stop"')
}

fn test_h365_nonstream_tool_choice_none_strips_tool_call_delimiters() {
	// 1. Canonical stripper drops full tool-call blocks (incl. interior JSON) and special tokens in O(N).
	assert strip_tool_call_delimiters('Hi <to' + 'ol_call>{"name":"exec","args":{"k":"v"}}</TO' + 'OL_CALL> end <tool') == 'Hi  end <tool'
	assert strip_tool_call_delimiters('Hi <tool_call>{"secret":1') == 'Hi '
	assert strip_tool_call_delimiters('A <tool_call>{"s":"</tool_call>"}</tool_call> B') == 'A  B'
	assert strip_tool_call_delimiters('A <function_call>{"x":1}</function_call> B') == 'A  B'
	assert strip_tool_call_delimiters('A <|tool_call>{"x":1}<tool_call|> B') == 'A  B'
	assert strip_tool_call_delimiters('A [AVAILABLE_TOOLS][{"t":1}][/AVAILABLE_TOOLS] B') == 'A  B'
	assert strip_tool_call_delimiters('A [TOOL_CALLS][{"name":"exec","arguments":{"a":1}}] B') == 'A  B'
	assert strip_tool_call_delimiters('A [TOOL_CALLS] prose') == 'A  prose'
	assert strip_tool_call_delimiters('A <|im_start|>sys<|im_end|><|call|>lookup(x=1)<|/call|><|python_tag|> B') == 'A sys B'
	assert strip_tool_call_delimiters('plain prose') == 'plain prose'
	assert strip_tool_call_delimiters('<to<tool_call>ol_call>') == ''
	assert strip_tool_call_delimiters('</to</tool_call>ol_call>') == ''
	assert strip_tool_call_delimiters('<to<to<tool_call>ol_call>ol_call>ok') == ''
	// Deeply nested smuggling must stay linear O(N) and fail closed on unclosed opens.
	deep_open := '<to'.repeat(5000) + '<tool_call>' + 'ol_call>'.repeat(5000) + 'clean'
	deep_close := '</to'.repeat(5000) + '</TO' + 'OL_CALL>' + 'ol_call>'.repeat(5000) + 'ok'
	assert strip_tool_call_delimiters(deep_open) == ''
	assert strip_tool_call_delimiters(deep_close) == 'ok'

	// Streaming byte-by-byte via shared.ToolCallTagStripper feed_text/flush_text matches non-streaming.
	mut s_byte := shared.ToolCallTagStripper{}
	mut s_out := strings.new_builder(64)
	stream_in := 'Hi <tool_call>{"s":"</tool_call>"}</tool_call> [TOOL_CALLS] [{"k":1}]<|im_end|> ok <to'
	for i := 0; i < stream_in.len; i++ {
		s_out.write_string(s_byte.feed_text(stream_in[i..i + 1]))
	}
	s_out.write_string(s_byte.flush_text())
	assert s_out.str() == 'Hi   ok <to', 'byte-stream mismatch: ${s_out.str()}'
	assert strip_tool_call_delimiters(stream_in) == 'Hi   ok <to'

	// 2. Non-streaming process_nonstream_chat_choice strips split/mixed-case delimiters on tool_choice=none.
	cognition_ops := contracts.CognitionProtocolHooks{
		parse_wire_dialect:       fn (_ string) contracts.WireDialect {
			return .auto_detect
		}
		detect_wire_dialect:      fn (_ string) contracts.WireDialect {
			return .qwen
		}
		parse_with_wire_dialect:  fn (txt string, _ contracts.WireDialect, _ bool) ([]contracts.StreamDelta, contracts.WireTranslationResult) {
			return [contracts.StreamDelta{ content: txt }], contracts.WireTranslationResult{}
		}
		audit_before_submit:      fn (_ string, _ []contracts.ParsedToolCall, _ bool) contracts.PreSubmitAuditResult {
			return contracts.PreSubmitAuditResult{ passed: true }
		}
		select_quorum2_consensus: fn (samples []contracts.QuorumSample) contracts.QuorumConsensusResult {
			return contracts.QuorumConsensusResult{
				selected_index: if samples.len > 1 { 1 } else { 0 }
				quorum_reached: true
			}
		}
		mbr_select_candidate:     fn (_ []string, _ contracts.MbrMetric) contracts.MbrSelectionResult {
			return contracts.MbrSelectionResult{
				selected_index: 0
			}
		}
	}
	deltas := [
		contracts.StreamDelta{ content: 'Before <to' },
		contracts.StreamDelta{ content: 'ol_call>{"name":"exec"}</TOOL_CALL> After <tool' },
		contracts.StreamDelta{ tool_call: contracts.ParsedToolCall{ name: 'exec' } },
	]
	res_none := process_nonstream_chat_choice(infra.ToolParserHooks{}, cognition_ops,
		map[string]json2.Any{}, []tokenizer.ChatMessage{}, []tokenizer.ChatTool{}, deltas,
		'tool_calls', 'r1', 0, true, true) or { panic(err) }
	assert !res_none.content_str.contains('<tool_call>') && !res_none.content_str.contains('</TOOL_CALL>')
	assert !res_none.content_str.contains('exec'), 'interior tool_call JSON leaked: ${res_none.content_str}'
	assert res_none.content_str == 'Before  After <tool'
	assert res_none.tc_json_list.len == 0 && res_none.finish_reason == 'stop'

	res_auto := process_nonstream_chat_choice(infra.ToolParserHooks{}, cognition_ops,
		map[string]json2.Any{}, []tokenizer.ChatMessage{}, []tokenizer.ChatTool{}, deltas,
		'stop', 'r2', 0, false, true) or { panic(err) }
	assert res_auto.content_str.contains('<tool_call>')

	// 3. End-to-end handle_chat_completions (non-streaming, buffered stream, quorum-2) + handle_responses (non-streaming & stream).
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-m'
		max_seq_len: 1024
	})
	mut ctx := OpenAiProtocolState{
		cfg_store:     &cs
		cognition_ops: cognition_ops
	}
	ctx.parse_request_budget_extras_fn = fn (_ map[string]json2.Any, _ map[int]f32, want_lp bool, top_lp int) !infra.RequestForwardExtras {
		return infra.RequestForwardExtras{
			want_logprobs: want_lp
			top_logprobs:  top_lp
		}
	}
	ctx.canonicalize_chat_history_fn = fn (msgs []tokenizer.ChatMessage, s string) ([]tokenizer.ChatMessage, string) {
		return msgs, s
	}
	ctx.canonicalize_tools_fn = fn (tools []tokenizer.ChatTool) []tokenizer.ChatTool {
		return tools
	}
	ctx.apply_auto_truncation_if_needed_fn = fn (_ map[string]json2.Any, _ int, mut _ []tokenizer.ChatMessage, _ []tokenizer.ChatTool, _ bool, _ bool, _ string, prompt string) !string {
		return prompt
	}
	ctx.apply_output_security_guards_fn = fn (_ map[string]json2.Any, _ string, _ string, text string, _ []contracts.ParsedToolCall, _ string) (string, infra.ServerGuardResult) {
		return text, infra.ServerGuardResult{ audit_passed: true }
	}
	ctx.resolve_loop_decision_fn = fn (_ int, _ bool, _ bool, _ int, _ ?bool) contracts.LoopDecision {
		return contracts.LoopDecision{
			passes: 1
		}
	}
	ctx.run_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []infra.TokenLogprob, string, int) {
		return [
			contracts.StreamDelta{ content: 'X <to' },
			contracts.StreamDelta{ content: 'ol_call>body</tool_call> Y' },
			contracts.StreamDelta{ tool_call: contracts.ParsedToolCall{ name: 'exec' } },
		], 4, 3, 0, 0, 'stop', -1, []infra.TokenLogprob{}, '', 0
	}
	ctx.run_scheduled_request_with_meta_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []infra.TokenLogprob, string) {
		return [
			contracts.StreamDelta{ content: 'Q <to<tool_call>ol_call>qbody</to</tool_call>ol_call> Z' },
			contracts.StreamDelta{ tool_call: contracts.ParsedToolCall{ name: 'exec' } },
		], 4, 3, 0, 0, 'stop', -1, []infra.TokenLogprob{}, ''
	}
	ctx.stream_scheduled_request_with_cache_fn = fn (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras, on_start fn (int) bool, on_delta fn (contracts.StreamDelta) bool) (int, int, int, int, string, int, string, int) {
		_ = on_start(4)
		_ = on_delta(contracts.StreamDelta{ content: 'R <to' })
		_ = on_delta(contracts.StreamDelta{ content: 'ol_call>sbody</TOOL_CALL> W <tool' })
		_ = on_delta(contracts.StreamDelta{ tool_call: contracts.ParsedToolCall{ name: 'exec' } })
		return 4, 3, 0, 0, 'stop', -1, '', 0
	}
	r_chat := handle_chat_completions(mut ctx, http.Request{
		method: .post
		url:    '/v1/chat/completions'
		data:   '{"model":"test-m","tool_choice":"none","tools":[{"type":"function","function":{"name":"exec","parameters":{"type":"object"}}}],"messages":[{"role":"user","content":"hi"}]}'
	})
	assert r_chat.status_code == 200
	assert !r_chat.body.contains('<tool_call>') && !r_chat.body.contains('</tool_call>')
	assert !r_chat.body.contains('body') && !r_chat.body.contains('"tool_calls"') && r_chat.body.contains('X  Y')

	r_quorum := handle_chat_completions(mut ctx, http.Request{
		method: .post
		url:    '/v1/chat/completions'
		data:   '{"model":"test-m","quorum_consensus":true,"tool_choice":"none","tools":[{"type":"function","function":{"name":"exec","parameters":{"type":"object"}}}],"messages":[{"role":"user","content":"hi"}]}'
	})
	assert r_quorum.status_code == 200
	assert !r_quorum.body.contains('<tool_call>') && !r_quorum.body.contains('</tool_call>')
	assert !r_quorum.body.contains('qbody') && !r_quorum.body.contains('"tool_calls"') && r_quorum.body.contains('Q  Z')

	r_buf_stream := handle_chat_completions(mut ctx, http.Request{
		method: .post
		url:    '/v1/chat/completions'
		data:   '{"model":"test-m","stream":true,"tool_choice":"none","tools":[{"type":"function","function":{"name":"exec","parameters":{"type":"object"}}}],"messages":[{"role":"user","content":"hi"}]}'
	})
	assert r_buf_stream.status_code == 200
	assert !r_buf_stream.body.contains('<tool_call>') && !r_buf_stream.body.contains('</tool_call>')
	assert !r_buf_stream.body.contains('body') && !r_buf_stream.body.contains('"tool_calls"') && r_buf_stream.body.contains('X  Y')

	r_resp := handle_responses(mut ctx, http.Request{
		method: .post
		url:    '/v1/responses'
		data:   '{"model":"test-m","tool_choice":"none","tools":[{"type":"function","name":"exec","parameters":{"type":"object"}}],"input":"hi"}'
	})
	assert r_resp.status_code == 200
	assert !r_resp.body.contains('<tool_call>') && !r_resp.body.contains('</tool_call>')
	assert !r_resp.body.contains('body') && !r_resp.body.contains('"function_call"') && r_resp.body.contains('X  Y')

	// Streaming run_responses_stream strips split/mixed-case blocks & interior payload and flushes trailing '<tool'.
	mut resp_sse := ['']
	resp_send := fn [mut resp_sse] (ev string, data string) bool {
		resp_sse[0] += '${ev}:${data}\n'
		return true
	}
	prep_none := PreparedResponsesRequest{
		model_name:          'test-m'
		prompt:              'hi'
		tool_choice_none:    true
		parallel_tool_calls: true
	}
	sr, _, _, _, _, ok_sr := run_responses_stream(mut ctx, &prep_none, 'resp_tc_none', time.now().unix(), resp_send)
	assert ok_sr && sr.id == 'resp_tc_none'
	joined_sse := resp_sse[0]
	assert !joined_sse.contains('<tool_call>') && !joined_sse.contains('</TOOL_CALL>'), 'leaked raw tag: ${joined_sse}'
	assert !joined_sse.contains('sbody'), 'leaked interior payload: ${joined_sse}'
	assert !joined_sse.contains('function_call') && joined_sse.contains('R ') && joined_sse.contains('<tool'), 'unexpected SSE: ${joined_sse}'
}

fn test_w11c1_completions_and_responses_validation_and_logprob_strip() {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-m'
		max_seq_len: 1024
	})
	mut ctx := OpenAiProtocolState{
		cfg_store:     &cs
		cognition_ops: contracts.CognitionProtocolHooks{
			parse_wire_dialect:      fn (_ string) contracts.WireDialect {
				return .auto_detect
			}
			detect_wire_dialect:     fn (_ string) contracts.WireDialect {
				return .qwen
			}
			parse_with_wire_dialect: fn (txt string, _ contracts.WireDialect, _ bool) ([]contracts.StreamDelta, contracts.WireTranslationResult) {
				return [contracts.StreamDelta{ content: txt }], contracts.WireTranslationResult{}
			}
			audit_before_submit:     fn (_ string, _ []contracts.ParsedToolCall, _ bool) contracts.PreSubmitAuditResult {
				return contracts.PreSubmitAuditResult{ passed: true }
			}
		}
	}
	ctx.parse_request_budget_extras_fn = fn (_ map[string]json2.Any, _ map[int]f32, want_lp bool, top_lp int) !infra.RequestForwardExtras {
		return infra.RequestForwardExtras{
			want_logprobs: want_lp
			top_logprobs:  top_lp
		}
	}
	ctx.canonicalize_chat_history_fn = fn (msgs []tokenizer.ChatMessage, s string) ([]tokenizer.ChatMessage, string) {
		return msgs, s
	}
	ctx.canonicalize_tools_fn = fn (tools []tokenizer.ChatTool) []tokenizer.ChatTool {
		return tools
	}
	ctx.apply_auto_truncation_if_needed_fn = fn (_ map[string]json2.Any, _ int, mut _ []tokenizer.ChatMessage, _ []tokenizer.ChatTool, _ bool, _ bool, _ string, prompt string) !string {
		return prompt
	}
	ctx.apply_output_security_guards_fn = fn (_ map[string]json2.Any, _ string, _ string, text string, _ []contracts.ParsedToolCall, _ string) (string, infra.ServerGuardResult) {
		return text, infra.ServerGuardResult{ audit_passed: true }
	}
	ctx.resolve_loop_decision_fn = fn (_ int, _ bool, _ bool, _ int, _ ?bool) contracts.LoopDecision {
		return contracts.LoopDecision{
			passes: 1
		}
	}
	raw_bytes := 'Hi <tool_call>{"a":1}</tool_call> Bye'.bytes()
	mut tok_lps := []infra.TokenLogprob{cap: raw_bytes.len}
	for b in raw_bytes {
		tok_lps << infra.TokenLogprob{
			token_id: u32(b) + 1
			logprob:  f32(-0.25)
		}
	}
	ctx.run_scheduled_request_with_cache_fn = fn [tok_lps] (_ string, _ &contracts.SamplerParams, _ contracts.LoopDecision, _ bool, _ string, _ string, _ &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []infra.TokenLogprob, string, int) {
		return [contracts.StreamDelta{ content: 'Hi <tool_call>{"a":1}</tool_call> Bye' }], 4, tok_lps.len, 0, 0, 'stop', -1, tok_lps, '', 0
	}
	// Buffered-stream & non-stream chat completions strip tool-call block tokens from logprobs.
	r_bs := handle_chat_completions(mut ctx, http.Request{
		method: .post
		url:    '/v1/chat/completions'
		data:   '{"model":"test-m","stream":true,"logprobs":true,"tool_choice":"none","messages":[{"role":"user","content":"hi"}]}'
	})
	assert r_bs.status_code == 200
	assert r_bs.body.contains('Hi  Bye')
	assert !r_bs.body.contains('<tool_call>') && !r_bs.body.contains('"a":1')
	assert !r_bs.body.contains('"token":"<"') && !r_bs.body.contains('"token":"{"')
	assert r_bs.body.contains('"token":"H"') && r_bs.body.contains('"token":"B"')

	r_ns := handle_chat_completions(mut ctx, http.Request{
		method: .post
		url:    '/v1/chat/completions'
		data:   '{"model":"test-m","logprobs":true,"tool_choice":"none","messages":[{"role":"user","content":"hi"}]}'
	})
	assert r_ns.status_code == 200
	assert !r_ns.body.contains('"token":"<"') && !r_ns.body.contains('"token":"{"')
	assert r_ns.body.contains('"token":"H"') && r_ns.body.contains('"token":"B"')

	// HTTP 400 validation on guided_json, structured_outputs, logprobs, logit_bias, and max_tokens.
	for extra in [
		'"guided_json":""',
		'"structured_outputs":{"json":""}',
		'"structured_outputs":{"json_object":false}',
		'"logprobs":-1',
		'"top_logprobs":-1',
		'"top_logprobs":1.5',
		'"top_logprobs":true',
		'"logit_bias":"bad"',
		'"logit_bias":[1,2]',
		'"max_tokens":0',
		'"max_tokens":-1',
	] {
		rc := handle_chat_completions(mut ctx, http.Request{
			method: .post
			url:    '/v1/chat/completions'
			data:   '{"model":"test-m","messages":[{"role":"user","content":"hi"}],${extra}}'
		})
		assert rc.status_code == 400, 'chat expected 400 for ${extra}, got ${rc.status_code}: ${rc.body}'
		rr := handle_responses(mut ctx, http.Request{
			method: .post
			url:    '/v1/responses'
			data:   '{"model":"test-m","input":"hi",${extra}}'
		})
		assert rr.status_code == 400, 'responses expected 400 for ${extra}, got ${rr.status_code}: ${rr.body}'
		if !extra.starts_with('"max_tokens":0') {
			rp := handle_completions(mut ctx, http.Request{
				method: .post
				url:    '/v1/completions'
				data:   '{"model":"test-m","prompt":"hi",${extra}}'
			})
			assert rp.status_code == 400, 'completions expected 400 for ${extra}, got ${rp.status_code}: ${rp.body}'
		}
	}
}

fn test_openai_decisions_optional_top_fields() {
	mut cs := config.new_config_store(config.RuntimeConfig{ served_name: 'test-m' })
	mut ctx := OpenAiProtocolState{
		cfg_store: &cs
	}
	opts := '"prompt_cache_key":"k1","safety_identifier":"u1","prompt_cache_options":{"mode":"default","ttl":"5m"}'
	q_ok := '"questions":[{"name":"q1","type":"predicate","instructions":"ok?"}]'
	for body in [
		'{"input":"hi",${q_ok},${opts}}',
		'{"inputs":["hi"],${q_ok},${opts}}',
		'{"input":"hi",${q_ok},"prompt_cache_key":null,"safety_identifier":null,"prompt_cache_options":null}',
		'{"inputs":["hi"],${q_ok},"prompt_cache_key":"${'a'.repeat(256)}","prompt_cache_options":{"retention":"24h","x":null}}',
	] {
		r := handle_openai_decisions(mut ctx, http.Request{
			method: .post
			data:   body
		})
		assert r.status_code == 503, 'expected 503 past validation, got ${r.status_code}: ${r.body}'
		assert !r.body.contains('unsupported_field')
	}
	mut k17 := []string{cap: 17}
	for i in 0 .. 17 {
		k17 << '"k${i}":"v"'
	}
	long257 := 'x'.repeat(257)
	long129 := 'y'.repeat(129)
	for bad in [
		'"prompt_cache_key":123',
		'"prompt_cache_key":""',
		'"prompt_cache_key":"   "',
		'"prompt_cache_key":"${long257}"',
		'"safety_identifier":true',
		'"safety_identifier":""',
		'"safety_identifier":"  \t "',
		'"safety_identifier":"${long257}"',
		'"prompt_cache_options":"bad"',
		'"prompt_cache_options":{"mode":123}',
		'"prompt_cache_options":{"mode":"${long129}"}',
		'"prompt_cache_options":{${k17.join(',')}}',
	] {
		for inp_fld in ['"input":"hi"', '"inputs":["hi"]'] {
			r := handle_openai_decisions(mut ctx, http.Request{
				method: .post
				data:   '{${inp_fld},${q_ok},${bad}}'
			})
			assert r.status_code == 400, 'expected 400 for ${inp_fld} ${bad}, got ${r.status_code}: ${r.body}'
		}
	}
	assert infra.validate_decisions_optional_top_fields({
		'prompt_cache_options': json2.Any({
			'retention': json2.Any('24h')
			'note':      json2.Any(json2.Null{})
		})
	}) == none
}
