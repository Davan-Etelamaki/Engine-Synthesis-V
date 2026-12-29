// Scope: /v1/responses cross-tenant IDOR & owner_key_hash regression tests.
// Targets: openai_responses.v (run_responses_stream, stream_responses_map),
//   openai_websocket.v (ws_handle_response_create !generate), and
//   openai_responses_input.v (prepare_responses_prompt_for_req previous_response_id).
// Invariants: Tenant B cannot read Tenant A's streaming/WS response or adopt Tenant A's previous_response_id.
module integration

import cognition.grammar
import cognition.policy
import config
import kv.core
import net
import net.http
import scheduler
import server.http as srv_http
import server.infra
import server.protocols.openai
import time
import tokenizer

fn resp_idor_new_handler() (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
	})
	mut pt := core.new_page_table(32, 256, true, true)
	infer := srv_http.InferenceHook(fn (_prompt_tokens []u32, _params policy.SamplerParams, _loop_dec policy.LoopDecision) srv_http.InferenceResult {
		return srv_http.InferenceResult{
			chunks:            ['secret alpha reply']
			completion_tokens: 3
			finish_reason:     'stop'
		}
	})
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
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
	stored_stream := h.infra_st.resp_store.get(stream_id) or {
		assert false, 'streaming response not stored'
		return
	}
	expected_hash_a := openai.request_owner_principal_hash(mut h.openai_st, req_a_post)
	assert expected_hash_a.len == 64
	assert stored_stream.owner_key_hash == expected_hash_a

	// Tenant A can read; Tenant B and unauthenticated callers receive 404 resource_not_found.
	assert h.handle_get_response(req_a_get, stream_id).status_code == 200
	deny_b := h.handle_get_response(req_b_get, stream_id)
	assert deny_b.status_code == 404
	assert deny_b.body.contains('resource_not_found')
	assert h.handle_get_response(req_anon, stream_id).status_code == 404
	assert h.handle_delete_response(req_b_del, stream_id).status_code == 404
	assert h.infra_st.resp_store.get(stream_id) != none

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
	req_id_box := h.infra_st.req_id_state
	infra.set_conn_request_context(req_id_box, srv.handle, 'sse-tenant-a', req_a_post)
	defer {
		infra.clear_conn_request_id(req_id_box, srv.handle)
	}
	sse_map := infra.decode_json_object('{"input":"hello sse alpha","stream":true,"store":true}') or {
		panic(err)
	}
	h.infra_st.stream_responses_map(sse_map, mut srv)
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
	stored_tcp := h.infra_st.resp_store.get(tcp_sse_id) or {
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
	mut sess_a := &openai.WsResponsesSession{
		req:           req_a_post
		local_store:   map[string]infra.StoredResponse{}
		local_order:   []string{}
		lane_last_ids: map[string][]string{}
		seen_streams:  map[string]bool{}
		started_at:    time.now()
	}
	ws_req_map := infra.decode_json_object('{"type":"response.create","input":"ws warmup alpha","generate":false,"store":true}') or {
		panic(err)
	}
	sess_a.wg.add(1)
	h.ensure_callbacks_bound()
	openai.ws_handle_response_create(mut h.openai_st, mut sess_a, mut ws_srv, ws_req_map,
		'lane-a')
	ws_srv.close() or {}
	assert sess_a.local_order.len == 1
	ws_resp_id := sess_a.local_order[0]
	stored_ws := h.infra_st.resp_store.get(ws_resp_id) or {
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

	// Seed Tenant A's response in h.infra_st.resp_store with Tenant A's owner_key_hash.
	h.infra_st.resp_store.put(&infra.StoredResponse{
		id:             'resp_tenant_a_secret'
		created_at:     time.now().unix()
		model:          'test-model'
		status:         'completed'
		owner_key_hash: openai.request_owner_principal_hash(mut h.openai_st, req_a)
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

	chain_map := infra.decode_json_object('{"input":"repeat my secret","previous_response_id":"resp_tenant_a_secret"}') or {
		panic(err)
	}

	// Tenant A can adopt its own previous_response_id.
	prep_a := h.infra_st.prepare_responses_prompt_for_req(req_a, chain_map, none, false) or {
		assert false, 'tenant A should be able to adopt own previous_response_id: ${err}'
		return
	}
	assert prep_a.msgs.len == 3
	assert prep_a.msgs[0].content.contains('ALPHA_SECRET_999')

	// Tenant B MUST be denied with previous_response_not_found.
	mut b_err := ''
	_ = h.infra_st.prepare_responses_prompt_for_req(req_b, chain_map, none, false) or {
		b_err = '${err}'
		infra.InfraPreparedResponsesRequest{}
	}
	assert b_err.contains('previous_response_not_found'), 'expected previous_response_not_found for Tenant B, got: ${b_err}'

	// Full HTTP handle_responses path for Tenant B must reject with previous_response_not_found.
	http_b := resp_idor_req(.post, '/v1/responses', tenant_b, '{"input":"repeat my secret","previous_response_id":"resp_tenant_a_secret"}')
	resp_b := h.handle_responses(http_b)
	assert resp_b.status_code == 400
	assert resp_b.body.contains('previous_response_not_found')

	// Unauthenticated legacy wrapper prepare_responses_prompt must fail closed on tenant-owned response.
	mut anon_err := ''
	_ = h.infra_st.prepare_responses_prompt_for_req(http.Request{}, chain_map, none, false) or {
		anon_err = '${err}'
		infra.InfraPreparedResponsesRequest{}
	}
	assert anon_err.contains('previous_response_not_found'), 'expected fail-closed previous_response_not_found for unauthenticated caller, got: ${anon_err}'

	// Tenant B cannot bypass via local_store either if owner_key_hash differs.
	mut poisoned_local := map[string]infra.StoredResponse{}
	poisoned_local['resp_tenant_a_secret'] = h.infra_st.resp_store.get('resp_tenant_a_secret') or { panic('missing') }
	mut local_b_err := ''
	_ = h.infra_st.prepare_responses_prompt_for_req(req_b, chain_map, poisoned_local, false) or {
		local_b_err = '${err}'
		infra.InfraPreparedResponsesRequest{}
	}
	assert local_b_err.contains('previous_response_not_found')
}

fn test_structured_json_schema_validation_fail_closed() {
	// Malformed response_format JSON must fail closed.
	assert !openai.validate_structured_json_schema_response_with_hooks(scheduler.build_cognition_protocol_hooks(), scheduler.validate_json_schema_output_for_protocol, '{not valid json', '{"name":"ok"}', [])
	// Missing schema field inside json_schema must fail closed.
	assert !openai.validate_structured_json_schema_response_with_hooks(scheduler.build_cognition_protocol_hooks(), scheduler.validate_json_schema_output_for_protocol, '{"type":"json_schema","json_schema":{"name":"x"}}',
		'{"name":"ok"}', [])
	// Invalid json_schema type must fail closed.
	assert !openai.validate_structured_json_schema_response_with_hooks(scheduler.build_cognition_protocol_hooks(), scheduler.validate_json_schema_output_for_protocol, '{"type":"json_schema","json_schema":"bad"}',
		'{"name":"ok"}', [])
	// Valid schema with invalid output text must fail closed.
	valid_rf := '{"type":"json_schema","json_schema":{"name":"person","schema":{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}}}'
	assert !openai.validate_structured_json_schema_response_with_hooks(scheduler.build_cognition_protocol_hooks(), scheduler.validate_json_schema_output_for_protocol, valid_rf, 'not json at all', [])
	assert !openai.validate_structured_json_schema_response_with_hooks(scheduler.build_cognition_protocol_hooks(), scheduler.validate_json_schema_output_for_protocol, valid_rf, '{}', [])
	assert openai.validate_structured_json_schema_response_with_hooks(scheduler.build_cognition_protocol_hooks(), scheduler.validate_json_schema_output_for_protocol, valid_rf, '{"name":"alice"}', [])

	// HTTP /v1/responses must reject invalid json_schema output with 422 schema_validation_failed.
	_, mut h := resp_idor_new_handler()
	req := resp_idor_req(.post, '/v1/responses', '', '{"input":"hi","text":{"format":${valid_rf}}}')
	resp := h.handle_responses(req)
	assert resp.status_code == 422, 'expected 422 for invalid structured output, got ${resp.status_code}: ${resp.body}'
	assert resp.body.contains('schema_validation_failed')
}

fn test_ephemeral_run_session_owner_and_ownerless_refusal() {
	_, mut h := resp_idor_new_handler()
	now := time.now().unix()
	tok_a := h.security_st.cookie_signer.sign_session('user-a', now + 3600) or {
		panic('sign_session A failed: ${err}')
	}
	tok_b := h.security_st.cookie_signer.sign_session('user-b', now + 3600) or {
		panic('sign_session B failed: ${err}')
	}
	rid := 'run_sess_owner_fr22'
	put_body := '{"payload":"secret-session-state","client_secret":"s123","ttl_sec":120}'

	// 1. Ownerless PUT (no API key, no valid session cookie) must be refused with 401.
	anon_resp := h.handle_cache_run(http.Request{
		method: .put
		url:    '/v1/cache/run/${rid}'
		data:   put_body
	}, rid)
	assert anon_resp.status_code == 401
	assert anon_resp.body.contains('owner_required')

	// 2. Session-cookie caller A PUT succeeds and records session principal owner.
	mut hdr_a := http.new_header()
	hdr_a.add(.cookie, 'esv_session=${tok_a}')
	put_a := h.handle_cache_run(http.Request{
		method: .put
		url:    '/v1/cache/run/${rid}'
		header: hdr_a
		data:   put_body
	}, rid)
	assert put_a.status_code == 200, 'session A PUT failed: ${put_a.status_code}: ${put_a.body}'

	// 3. Another session-cookie caller B cannot overwrite.
	mut hdr_b := http.new_header()
	hdr_b.add(.cookie, 'esv_session=${tok_b}')
	put_b := h.handle_cache_run(http.Request{
		method: .put
		url:    '/v1/cache/run/${rid}'
		header: hdr_b
		data:   '{"payload":"overwrite-b","client_secret":"s123","ttl_sec":120}'
	}, rid)
	assert put_b.status_code == 403

	// 4. Another API-key caller cannot overwrite either.
	put_k := h.handle_cache_run(resp_idor_req(.put, '/v1/cache/run/${rid}', 'sk-other-tenant',
		'{"payload":"overwrite-k","client_secret":"s123","ttl_sec":120}'), rid)
	assert put_k.status_code == 403

	// 5. Session A can still read its own entry; delete cleans up.
	mut get_hdr_a := http.new_header()
	get_hdr_a.add(.cookie, 'esv_session=${tok_a}')
	get_hdr_a.add_custom('X-Es-Client-Secret', 's123') or { panic(err) }
	get_a := h.handle_cache_run(http.Request{
		method: .get
		url:    '/v1/cache/run/${rid}'
		header: get_hdr_a
	}, rid)
	assert get_a.status_code == 200
	assert get_a.body.contains('secret-session-state')
	assert h.handle_cache_run(http.Request{
		method: .delete
		url:    '/v1/cache/run/${rid}'
		header: hdr_a
	}, rid).status_code == 200
}

fn test_responses_lru_meta_etag_req_id_error_code_and_cache_write_tokens() {
	// 1. LRU metadata store evicts oldest single entry (no 2,048 cliff wipe).
	mut meta_st := openai.ResponsesMetadataStore{}
	for i in 0 .. openai.responses_meta_max_entries + 10 {
		openai.responses_meta_put_in(mut meta_st, 'meta_lru_${i}', '{"i":${i}}')
	}
	assert openai.responses_meta_get_in(mut meta_st, 'meta_lru_0') == '{}'
	assert openai.responses_meta_get_in(mut meta_st, 'meta_lru_${openai.responses_meta_max_entries + 9}') == '{"i":${openai.responses_meta_max_entries + 9}}'

	// 2. usage JSON includes cache_write_tokens (0 default, exact value when populated).
	uj := openai.resp_usage_json(10, 5, 2, 4)
	assert uj.contains('"cache_write_tokens":0')
	uj_cw := openai.resp_usage_json_with_cache_write(10, 5, 2, 4, 6)
	assert uj_cw.contains('"cache_write_tokens":6')
	assert uj_cw.contains('"cached_tokens":4')

	// 2b. Retry-After emitted on 429 and 503 responses_err.
	r429 := openai.responses_err(.too_many_requests, 'slow down', 'rate_limit_error', '', 'rate_limit')
	assert r429.header.get(.retry_after) or { '' } == '2'
	r503 := openai.responses_err(.service_unavailable, 'busy', 'overloaded_error', '', 'overloaded')
	assert r503.header.get(.retry_after) or { '' } == '1'

	// 3. response.error includes explicit code field.
	err_obj := openai.resp_object_json_with_meta_code('resp_err_1', 123, 'm', 'failed', '', 'boom',
		'rate_limit_exceeded', '', '', uj, '', false, '{}')
	assert err_obj.contains('"code":"rate_limit_exceeded"')

	// 4. GET /v1/responses/{id} emits X-Request-Id + ETag and honors If-None-Match -> 304.
	_, mut h := resp_idor_new_handler()
	req_post := resp_idor_req(.post, '/v1/responses', 'sk-etag-a', '{"input":"hi","store":true,"metadata":{"tag":"v1"}}')
	created_resp := h.handle_responses(req_post)
	assert created_resp.status_code == 200
	assert created_resp.body.contains('"id":"resp_')
	assert created_resp.body.contains('"metadata":{"tag":"v1"}')
	assert (created_resp.header.get_custom('x-esv-turn-state') or { '' }).starts_with('ts_')
	assert (created_resp.header.get_custom('x-reasoning-included') or { '' }) in ['true', 'false']
	assert (created_resp.header.get_custom('x-esv-primary-used-percent') or { '' }).len > 0
	assert (created_resp.header.get_custom('x-esv-secondary-window-minutes') or { '' }) == '60'
	// Seed directly with known id for deterministic ETag assertion.
	h.infra_st.resp_store.put(&infra.StoredResponse{
		id:             'resp_etag_check_1'
		created_at:     time.now().unix()
		model:          'test-model'
		status:         'completed'
		output_text:    'ok'
		usage_json:     uj
		owner_key_hash: openai.request_owner_principal_hash(mut h.openai_st, req_post)
		stored:         true
	})
	r1 := h.handle_get_response(resp_idor_req(.get, '/v1/responses/resp_etag_check_1', 'sk-etag-a', ''),
		'resp_etag_check_1')
	assert r1.status_code == 200
	assert (r1.header.get_custom('x-esv-turn-state') or { '' }).starts_with('ts_')
	assert (r1.header.get_custom('x-reasoning-included') or { '' }) == 'false'
	etag := r1.header.get_custom('ETag') or { '' }
	req_id := r1.header.get_custom('X-Request-Id') or { '' }
	assert etag.starts_with('"') && etag.ends_with('"')
	assert req_id.len > 0

	mut inm_req := resp_idor_req(.get, '/v1/responses/resp_etag_check_1', 'sk-etag-a', '')
	inm_req.header.add_custom('If-None-Match', etag) or { panic(err) }
	r304 := h.handle_get_response(inm_req, 'resp_etag_check_1')
	assert r304.status_code == 304
	assert (r304.header.get_custom('ETag') or { '' }) == etag
	assert (r304.header.get_custom('X-Request-Id') or { '' }).len > 0
}

fn test_session_cookie_stream_and_ws_responses_enforce_owner_and_block_adoption() {
	_, mut h := resp_idor_new_handler()
	now := time.now().unix()
	tok_a := h.security_st.cookie_signer.sign_session('sess-a', now + 3600) or { panic(err) }
	tok_b := h.security_st.cookie_signer.sign_session('sess-b', now + 3600) or { panic(err) }

	mut hdr_a := http.new_header()
	hdr_a.add(.cookie, 'esv_session=${tok_a}')
	mut hdr_b := http.new_header()
	hdr_b.add(.cookie, 'esv_session=${tok_b}')

	// Empty owner_hash must fail closed (A-2).
	assert !openai.caller_can_access_response(mut h.openai_st, http.Request{ method: .get, header: hdr_a }, '')

	// Streaming /v1/responses created with session cookie A stores session A owner hash.
	req_stream_a := http.Request{
		method: .post
		url:    '/v1/responses'
		header: hdr_a
		data:   '{"input":"hello sess a","stream":true,"store":true}'
	}
	s_resp := h.handle_responses(req_stream_a)
	assert s_resp.status_code == 200
	sid := extract_resp_id_from_sse(s_resp.body)
	assert sid.starts_with('resp_')
	stored := h.infra_st.resp_store.get(sid) or { panic('missing stream response') }
	assert stored.owner_key_hash.len == 64

	// Owner A can GET; session B, API key, and anonymous MUST get 404.
	assert h.handle_get_response(http.Request{ method: .get, header: hdr_a }, sid).status_code == 200
	assert h.handle_get_response(http.Request{ method: .get, header: hdr_b }, sid).status_code == 404
	assert h.handle_get_response(resp_idor_req(.get, '/v1/responses', 'sk-other', ''), sid).status_code == 404
	assert h.handle_get_response(http.Request{ method: .get }, sid).status_code == 404

	// previous_response_id adoption denied for session B, API key, and anonymous.
	chain := infra.decode_json_object('{"input":"adopt","previous_response_id":"${sid}"}') or {
		panic(err)
	}
	if _ := h.infra_st.prepare_responses_prompt_for_req(http.Request{ method: .post, header: hdr_b }, chain, none, false) {
		assert false, 'session B must not adopt session A response'
	}
	if _ := h.infra_st.prepare_responses_prompt_for_req(resp_idor_req(.post, '/v1/responses', 'sk-other', ''), chain, none, false) {
		assert false, 'API key caller must not adopt session A response'
	}
	if _ := h.infra_st.prepare_responses_prompt_for_req(http.Request{ method: .post }, chain, none, false) {
		assert false, 'anonymous caller must not adopt session A response'
	}

	// Malformed response_format JSON without literal "json_schema" must fail closed (A-12).
	req_bad, is_bad := openai.response_format_requires_json_schema('{not valid json')
	assert req_bad && is_bad
	req_js, is_bad_js := openai.response_format_requires_json_schema('{"type":"json_schema","json_schema":{"schema":{"type":"object"}}}')
	assert req_js && !is_bad_js
	req_txt, is_bad_txt := openai.response_format_requires_json_schema('{"type":"text"}')
	assert !req_txt && !is_bad_txt
}

fn test_responses_request_options_and_unknown_key_sanitization() {
	m_ok := infra.decode_json_object('{"input":"hi","truncation":"auto","service_tier":"flex","stream_options":{"include_usage":true},"safety_identifier":"u-123","prompt_cache_options":{"retention":"24h"},"extra_field":"secret-val","bad key!":"raw-secret"}') or {
		panic(err)
	}
	trunc, tier, inc_u, saf_id, ret := openai.parse_responses_request_options(m_ok) or {
		panic('expected valid options: ${err}')
	}
	assert trunc == 'auto'
	assert tier == 'flex'
	assert inc_u
	assert saf_id == 'u-123'
	assert ret == '24h'

	uk := openai.sanitize_unknown_response_keys(m_ok)
	assert uk.len == 2
	assert '<redacted>' in uk
	assert 'extra_field' in uk
	assert !uk.join(',').contains('secret-val')
	assert !uk.join(',').contains('raw-secret')

	for bad_json in [
		'{"truncation":"drop_all"}',
		'{"service_tier":"vip"}',
		'{"prompt_cache_options":{"retention":"forever"}}',
		'{"stream_options":"nope"}',
		'{"stream_options":{"include_usage":"yes"}}',
	] {
		mb := infra.decode_json_object(bad_json) or { panic(err) }
		if _, _, _, _, _ := openai.parse_responses_request_options(mb) {
			assert false, 'invalid option must fail closed: ${bad_json}'
		}
	}
}

fn test_structured_json_schema_pattern_regex_validation() {
	pat_rf := '{"type":"json_schema","json_schema":{"name":"code_item","schema":{"type":"object","properties":{"code":{"type":"string","pattern":"[A-Z]{2}-[0-9]{3}"}},"required":["code"]}}}'
	assert openai.validate_structured_json_schema_response_with_hooks(scheduler.build_cognition_protocol_hooks(), scheduler.validate_json_schema_output_for_protocol, pat_rf, '{"code":"AB-123"}', [])
	assert openai.validate_structured_json_schema_response_with_hooks(scheduler.build_cognition_protocol_hooks(), scheduler.validate_json_schema_output_for_protocol, pat_rf, '{"code":"xxAB-123yy"}', [])
	assert !openai.validate_structured_json_schema_response_with_hooks(scheduler.build_cognition_protocol_hooks(), scheduler.validate_json_schema_output_for_protocol, pat_rf, '{"code":"ab-123"}', [])
	assert !openai.validate_structured_json_schema_response_with_hooks(scheduler.build_cognition_protocol_hooks(), scheduler.validate_json_schema_output_for_protocol, pat_rf, '{"code":"AB-12"}', [])

	unanc_rf := '{"type":"json_schema","json_schema":{"name":"digits_any","schema":{"type":"object","properties":{"code":{"type":"string","pattern":"[0-9]+"}},"required":["code"]}}}'
	assert openai.validate_structured_json_schema_response_with_hooks(scheduler.build_cognition_protocol_hooks(), scheduler.validate_json_schema_output_for_protocol, unanc_rf, '{"code":"abc123def"}', [])
	assert !openai.validate_structured_json_schema_response_with_hooks(scheduler.build_cognition_protocol_hooks(), scheduler.validate_json_schema_output_for_protocol, unanc_rf, '{"code":"abcdef"}', [])

	anc_rf := '{"type":"json_schema","json_schema":{"name":"digits_only","schema":{"type":"object","properties":{"code":{"type":"string","pattern":"^[0-9]+$"}},"required":["code"]}}}'
	assert openai.validate_structured_json_schema_response_with_hooks(scheduler.build_cognition_protocol_hooks(), scheduler.validate_json_schema_output_for_protocol, anc_rf, '{"code":"123"}', [])
	assert !openai.validate_structured_json_schema_response_with_hooks(scheduler.build_cognition_protocol_hooks(), scheduler.validate_json_schema_output_for_protocol, anc_rf, '{"code":"abc123def"}', [])

	// Flat OpenAI Responses API text.format shape (top-level `schema`).
	flat_rf := '{"type":"json_schema","name":"out","schema":{"type":"object","properties":{"ok":{"type":"boolean"}}}}'
	assert openai.validate_structured_json_schema_response_with_hooks(scheduler.build_cognition_protocol_hooks(), scheduler.validate_json_schema_output_for_protocol, flat_rf, '{"ok":true}', [])
	assert !openai.validate_structured_json_schema_response_with_hooks(scheduler.build_cognition_protocol_hooks(), scheduler.validate_json_schema_output_for_protocol, flat_rf, '{"ok":"yes"}', [])
	assert !openai.validate_structured_json_schema_response_with_hooks(scheduler.build_cognition_protocol_hooks(), scheduler.validate_json_schema_output_for_protocol, '{"type":"json_schema","name":"out","schema":"bad"}',
		'{"ok":true}', [])

	spans := grammar.extract_structured_logprob_spans('{"code":"AB-123"}')
	assert spans.len > 0
}
