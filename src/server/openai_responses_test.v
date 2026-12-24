// Scope: /v1/responses cross-tenant IDOR & owner_key_hash regression tests.
// Targets: openai_responses.v (run_responses_stream, stream_responses_map),
//   openai_websocket.v (ws_handle_response_create !generate), and
//   openai_responses_input.v (prepare_responses_prompt_for_req previous_response_id).
// Invariants: Tenant B cannot read Tenant A's streaming/WS response or adopt Tenant A's previous_response_id.
module server

import cognition
import config
import kv
import net
import net.http
import time
import tokenizer

fn resp_idor_new_handler() (&config.ConfigStore, Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
	})
	mut pt := kv.new_page_table(32, 256, true, true)
	infer := InferenceHook(fn (_prompt_tokens []u32, _params cognition.SamplerParams, _loop_dec cognition.LoopDecision) InferenceResult {
		return InferenceResult{
			chunks:            ['secret alpha reply']
			completion_tokens: 3
			finish_reason:     'stop'
		}
	})
	h := new_handler(mut cs, mut pt, ServerOptions{
		infer_fn: infer
	})
	return cs, h
}

fn resp_idor_req(method http.Method, path string, api_key string, body string) http.Request {
	mut hdr := http.new_header()
	if api_key.len > 0 {
		hdr.add(.authorization, 'Bearer ${api_key}')
	}
	return http.Request{
		method: method
		url:    path
		header: hdr
		data:   body
	}
}

fn extract_resp_id_from_sse(sse string) string {
	marker := '"id":"resp_'
	idx := sse.index(marker) or { return '' }
	rest := sse[idx + 6..]
	end := rest.index('"') or { return '' }
	return rest[..end]
}

fn test_responses_stream_and_ws_populate_owner_key_hash_and_block_cross_tenant_read() {
	_, mut h := resp_idor_new_handler()
	tenant_a := 'sk-tenant-alpha-secret-key'
	tenant_b := 'sk-tenant-beta-secret-key'
	req_a_post := resp_idor_req(.post, '/v1/responses', tenant_a, '{"input":"hello alpha","stream":true,"store":true}')
	req_a_get := resp_idor_req(.get, '/v1/responses', tenant_a, '')
	req_b_get := resp_idor_req(.get, '/v1/responses', tenant_b, '')
	req_b_del := resp_idor_req(.delete, '/v1/responses', tenant_b, '')
	req_anon := resp_idor_req(.get, '/v1/responses', '', '')

	// 1. handle_responses with stream=true -> run_responses_stream must store owner_key_hash.
	stream_resp := h.handle_responses(req_a_post)
	assert stream_resp.status_code == 200
	stream_id := extract_resp_id_from_sse(stream_resp.body)
	assert stream_id.starts_with('resp_'), 'expected resp_ id in SSE body: ${stream_resp.body}'
	stored_stream := h.resp_store.get(stream_id) or {
		assert false, 'streaming response not stored'
		return
	}
	expected_hash_a := request_owner_key_hash(req_a_post)
	assert expected_hash_a.len == 64
	assert stored_stream.owner_key_hash == expected_hash_a

	// Tenant A can read; Tenant B and unauthenticated callers receive 404 resource_not_found.
	assert h.handle_get_response(req_a_get, stream_id).status_code == 200
	deny_b := h.handle_get_response(req_b_get, stream_id)
	assert deny_b.status_code == 404
	assert deny_b.body.contains('resource_not_found')
	assert h.handle_get_response(req_anon, stream_id).status_code == 404
	assert h.handle_delete_response(req_b_del, stream_id).status_code == 404
	assert h.resp_store.get(stream_id) != none

	// 2. stream_responses_map over TCP loopback must propagate conn request owner_key_hash.
	mut listener := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	defer {
		listener.close() or {}
	}
	addr := listener.addr() or { panic(err) }
	mut cli := net.dial_tcp(addr.str()) or { panic(err) }
	defer {
		cli.close() or {}
	}
	cli.set_read_timeout(3 * time.second)
	mut srv := listener.accept() or { panic(err) }
	defer {
		srv.close() or {}
	}
	set_conn_request_context(srv.handle, 'sse-tenant-a', req_a_post)
	defer {
		clear_conn_request_id(srv.handle)
	}
	sse_map := decode_json_object('{"input":"hello sse alpha","stream":true,"store":true}') or {
		panic(err)
	}
	h.stream_responses_map(sse_map, mut srv)
	srv.close() or {}
	mut sse_raw := []u8{}
	mut buf := []u8{len: 4096}
	for {
		n := cli.read(mut buf) or { break }
		if n <= 0 {
			break
		}
		sse_raw << buf[..n]
	}
	tcp_sse_id := extract_resp_id_from_sse(sse_raw.bytestr())
	assert tcp_sse_id.starts_with('resp_'), 'expected resp_ id from stream_responses_map'
	stored_tcp := h.resp_store.get(tcp_sse_id) or {
		assert false, 'stream_responses_map response not stored'
		return
	}
	assert stored_tcp.owner_key_hash == expected_hash_a
	assert h.handle_get_response(req_a_get, tcp_sse_id).status_code == 200
	assert h.handle_get_response(req_b_get, tcp_sse_id).status_code == 404

	// 3. ws_handle_response_create with generate=false must store owner_key_hash from sess.req.
	mut ws_listener := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	defer {
		ws_listener.close() or {}
	}
	ws_addr := ws_listener.addr() or { panic(err) }
	mut ws_cli := net.dial_tcp(ws_addr.str()) or { panic(err) }
	defer {
		ws_cli.close() or {}
	}
	ws_cli.set_read_timeout(3 * time.second)
	mut ws_srv := ws_listener.accept() or { panic(err) }
	defer {
		ws_srv.close() or {}
	}
	mut sess_a := &WsResponsesSession{
		req:           req_a_post
		local_store:   map[string]StoredResponse{}
		local_order:   []string{}
		lane_last_ids: map[string][]string{}
		seen_streams:  map[string]bool{}
		started_at:    time.now()
	}
	ws_req_map := decode_json_object('{"type":"response.create","input":"ws warmup alpha","generate":false,"store":true}') or {
		panic(err)
	}
	sess_a.wg.add(1)
	h.ws_handle_response_create(mut sess_a, mut ws_srv, ws_req_map, 'lane-a')
	ws_srv.close() or {}
	assert sess_a.local_order.len == 1
	ws_resp_id := sess_a.local_order[0]
	stored_ws := h.resp_store.get(ws_resp_id) or {
		assert false, 'ws !generate response not stored'
		return
	}
	assert stored_ws.owner_key_hash == expected_hash_a
	assert h.handle_get_response(req_a_get, ws_resp_id).status_code == 200
	assert h.handle_get_response(req_b_get, ws_resp_id).status_code == 404
}

fn test_responses_previous_response_id_blocks_cross_tenant_adoption() {
	_, mut h := resp_idor_new_handler()
	tenant_a := 'sk-tenant-alpha-chain-key'
	tenant_b := 'sk-tenant-beta-chain-key'
	req_a := resp_idor_req(.post, '/v1/responses', tenant_a, '')
	req_b := resp_idor_req(.post, '/v1/responses', tenant_b, '')

	// Seed Tenant A's response in h.resp_store with Tenant A's owner_key_hash.
	h.resp_store.put(&StoredResponse{
		id:             'resp_tenant_a_secret'
		created_at:     time.now().unix()
		model:          'test-model'
		status:         'completed'
		owner_key_hash: request_owner_key_hash(req_a)
		messages:       [
			tokenizer.ChatMessage{
				role:    'user'
				content: 'my secret password is ALPHA_SECRET_999'
			},
			tokenizer.ChatMessage{
				role:    'assistant'
				content: 'noted ALPHA_SECRET_999'
			},
		]
		output_text:    'noted ALPHA_SECRET_999'
		stored:         true
	})

	chain_map := decode_json_object('{"input":"repeat my secret","previous_response_id":"resp_tenant_a_secret"}') or {
		panic(err)
	}

	// Tenant A can adopt its own previous_response_id.
	prep_a := h.prepare_responses_prompt_for_req(req_a, chain_map, none, false) or {
		assert false, 'tenant A should be able to adopt own previous_response_id: ${err}'
		return
	}
	assert prep_a.msgs.len == 3
	assert prep_a.msgs[0].content.contains('ALPHA_SECRET_999')

	// Tenant B MUST be denied with previous_response_not_found.
	mut b_err := ''
	_ = h.prepare_responses_prompt_for_req(req_b, chain_map, none, false) or {
		b_err = '${err}'
		PreparedResponsesRequest{}
	}
	assert b_err.contains('previous_response_not_found'), 'expected previous_response_not_found for Tenant B, got: ${b_err}'

	// Full HTTP handle_responses path for Tenant B must reject with previous_response_not_found.
	http_b := resp_idor_req(.post, '/v1/responses', tenant_b, '{"input":"repeat my secret","previous_response_id":"resp_tenant_a_secret"}')
	resp_b := h.handle_responses(http_b)
	assert resp_b.status_code == 400
	assert resp_b.body.contains('previous_response_not_found')

	// Unauthenticated legacy wrapper prepare_responses_prompt must fail closed on tenant-owned response.
	mut anon_err := ''
	_ = h.prepare_responses_prompt(chain_map, none, false) or {
		anon_err = '${err}'
		PreparedResponsesRequest{}
	}
	assert anon_err.contains('previous_response_not_found'), 'expected fail-closed previous_response_not_found for unauthenticated caller, got: ${anon_err}'

	// Tenant B cannot bypass via local_store either if owner_key_hash differs.
	mut poisoned_local := map[string]StoredResponse{}
	poisoned_local['resp_tenant_a_secret'] = h.resp_store.get('resp_tenant_a_secret') or { panic('missing') }
	mut local_b_err := ''
	_ = h.prepare_responses_prompt_for_req(req_b, chain_map, poisoned_local, false) or {
		local_b_err = '${err}'
		PreparedResponsesRequest{}
	}
	assert local_b_err.contains('previous_response_not_found')
}
