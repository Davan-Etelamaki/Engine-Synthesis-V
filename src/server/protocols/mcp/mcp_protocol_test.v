// Scope: Unit tests for MCP JSON-RPC framing helpers and connection/principal-bound session pinning.
// Targets: mcp_id_json_scrubbed, mcp_ok_resp, new_mcp_session_pin_table, handle_mcp.
// Invariants: null fallback when id missing/oversized/non-primitive, secrets scrubbed, cross-conn/principal/token session hijack fails closed with opaque 403.
module mcp

import contracts
import json2
import net.http
import server.security

fn mcp_test_scrubber_factory(max_secrets int, min_secret_len int) contracts.SecretScrubberPort {
	mut sc := security.new_secret_scrubber(max_secrets, min_secret_len)
	return contracts.SecretScrubberPort(&sc)
}

fn mcp_req_with_headers(body string, token string, sid string) http.Request {
	mut hdr := http.Header{}
	if token.len > 0 {
		hdr.set(.authorization, 'Bearer ${token}')
	}
	if sid.len > 0 {
		hdr.set_custom('Mcp-Session-Id', sid) or { panic(err) }
	}
	return http.Request{
		method: .post
		url:    '/mcp'
		header: hdr
		data:   body
	}
}

fn test_mcp_jsonrpc_envelope_helpers() {
	mut sc := security.new_secret_scrubber(8, 6)
	sc.remember_secret('supersecretkey')
	port := contracts.SecretScrubberPort(&sc)
	empty := map[string]json2.Any{}
	assert mcp_id_json_scrubbed(empty, &port) == 'null'
	with_id := {
		'id': json2.Any(7)
	}
	assert mcp_id_json_scrubbed(with_id, &port) == '7'
	resp := mcp_ok_resp('7', '{"ok":true}')
	assert resp.status_code == 200
	assert resp.body == '{"jsonrpc":"2.0","id":7,"result":{"ok":true}}'
	assert mcp_id_json_scrubbed({
		'id': json2.Any('x'.repeat(200))
	}, &port) == 'null'
	assert mcp_id_json_scrubbed({
		'id': json2.Any({
			'nested': json2.Any(1)
		})
	}, &port) == 'null'
	assert mcp_id_json_scrubbed({
		'id': json2.Any(true)
	}, &port) == 'null'
	scrubbed := mcp_id_json_scrubbed({
		'id': json2.Any('req-supersecretkey')
	}, &port)
	assert !scrubbed.contains('supersecretkey')
}

fn test_mcp_session_pinning_positive_and_hijack_fail_closed() {
	pins := new_mcp_session_pin_table()
	alice_tok := 'alice_secret_token_987654'
	bob_tok := 'bob_secret_token_123456'
	mut alice_ctx := McpCtx{
		auth_ok:          true
		active_key:       alice_tok
		principal_id:     'alice'
		conn_scope:       'conn-1:127.0.0.1:41001'
		session_pins:     pins
		scrubber_factory: mcp_test_scrubber_factory
	}

	// Initialize issues a 64-hex CSPRNG session ID pinned to alice + token + conn-1.
	init_r := handle_mcp(mut alice_ctx, mcp_req_with_headers('{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}',
		alice_tok, ''))
	assert init_r.status_code == 200
	sid := init_r.header.get_custom(mcp_session_header) or { panic('missing Mcp-Session-Id') }
	assert sid.len == 64

	// Same connection, principal, and token succeeds on subsequent calls.
	list_ok := handle_mcp(mut alice_ctx, mcp_req_with_headers('{"jsonrpc":"2.0","id":2,"method":"tools/list"}',
		alice_tok, sid))
	assert list_ok.status_code == 200 && list_ok.body.contains('"esv_status"')
	ping_ok := handle_mcp(mut alice_ctx, mcp_req_with_headers('{"jsonrpc":"2.0","id":3,"method":"ping"}',
		alice_tok, sid))
	assert ping_ok.status_code == 200

	// Stateless call (no Mcp-Session-Id) remains supported for backwards compatibility.
	stateless_ok := handle_mcp(mut alice_ctx, mcp_req_with_headers('{"jsonrpc":"2.0","id":4,"method":"tools/list"}',
		alice_tok, ''))
	assert stateless_ok.status_code == 200

	// Cross-connection reuse (same principal + token, different conn_scope) fails closed identically.
	mut alice_conn2 := McpCtx{
		auth_ok:          true
		active_key:       alice_tok
		principal_id:     'alice'
		conn_scope:       'conn-2:127.0.0.1:41002'
		session_pins:     pins
		scrubber_factory: mcp_test_scrubber_factory
	}
	r_conn := handle_mcp(mut alice_conn2, mcp_req_with_headers('{"jsonrpc":"2.0","id":5,"method":"tools/list"}',
		alice_tok, sid))
	assert r_conn.status_code == 403 && r_conn.body.contains('"mcp_session_forbidden"')
	assert !r_conn.body.contains(sid) && !r_conn.body.contains(alice_tok)

	// Cross-principal reuse (same token + conn, different principal_id) fails closed.
	mut bob_same_conn := McpCtx{
		auth_ok:          true
		active_key:       alice_tok
		principal_id:     'bob'
		conn_scope:       'conn-1:127.0.0.1:41001'
		session_pins:     pins
		scrubber_factory: mcp_test_scrubber_factory
	}
	r_prin := handle_mcp(mut bob_same_conn, mcp_req_with_headers('{"jsonrpc":"2.0","id":6,"method":"tools/list"}',
		alice_tok, sid))
	assert r_prin.status_code == 403 && r_prin.body == r_conn.body

	// Cross-token reuse (same conn + principal, different bearer token) fails closed.
	r_tok := handle_mcp(mut alice_ctx, mcp_req_with_headers('{"jsonrpc":"2.0","id":7,"method":"tools/list"}',
		bob_tok, sid))
	assert r_tok.status_code == 403 && r_tok.body == r_conn.body

	// Unknown / forged session ID returns exact same opaque 403 (zero existence oracle).
	fake_sid := 'a'.repeat(64)
	r_fake := handle_mcp(mut alice_ctx, mcp_req_with_headers('{"jsonrpc":"2.0","id":8,"method":"tools/list"}',
		alice_tok, fake_sid))
	assert r_fake.status_code == 403 && r_fake.body == r_conn.body

	// Session fixation: client-supplied Mcp-Session-Id on initialize fails closed.
	r_fix := handle_mcp(mut alice_ctx, mcp_req_with_headers('{"jsonrpc":"2.0","id":9,"method":"initialize"}',
		alice_tok, sid))
	assert r_fix.status_code == 403 && r_fix.body == r_conn.body

	// Duplicate Mcp-Session-Id headers and invalid JSON with stolen session fail closed.
	mut dup_hdr := http.Header{}
	dup_hdr.set(.authorization, 'Bearer ${alice_tok}')
	dup_hdr.add_custom('Mcp-Session-Id', sid) or { panic(err) }
	dup_hdr.add_custom('mcp-session-id', fake_sid) or { panic(err) }
	r_dup := handle_mcp(mut alice_ctx, http.Request{
		method: .post
		url:    '/mcp'
		header: dup_hdr
		data:   '{"jsonrpc":"2.0","id":10,"method":"tools/list"}'
	})
	assert r_dup.status_code == 403 && r_dup.body == r_conn.body

	r_bad_json := handle_mcp(mut alice_conn2, mcp_req_with_headers('{invalid', alice_tok, sid))
	assert r_bad_json.status_code == 403 && r_bad_json.body == r_conn.body

	// Invalid space/oversized/CRLF session IDs rejected without feeding bad ID into scrubber.
	r_bad_sid := handle_mcp(mut alice_ctx, mcp_req_with_headers('{"jsonrpc":"2.0","id":11,"method":"ping"}',
		alice_tok, 'bad sid'))
	assert r_bad_sid.status_code == 403 && r_bad_sid.body == r_conn.body
	r_big_sid := handle_mcp(mut alice_ctx, mcp_req_with_headers('{"jsonrpc":"2.0","id":12,"method":"ping"}',
		alice_tok, 'b'.repeat(200)))
	assert r_big_sid.status_code == 403 && r_big_sid.body == r_conn.body
	ext_sid, ext_has, ext_bad := mcp_extract_session_id(mcp_req_with_headers('{}', '',
		'b'.repeat(200)))
	assert ext_sid == '' && ext_has && ext_bad
	assert !mcp_is_valid_session_id('bad\rsid\n')

	// Token extraction matches wire.extract_presented_api_key (X-API-Key > x-api-key > Bearer).
	mut both_hdr := http.Header{}
	both_hdr.set(.authorization, 'Bearer bearer_ignored_12345')
	both_hdr.set_custom('X-API-Key', 'xkey_wins_123456') or { panic(err) }
	init_k := handle_mcp(mut alice_ctx, http.Request{
		method: .post
		url:    '/mcp'
		header: both_hdr
		data:   '{"jsonrpc":"2.0","id":13,"method":"initialize"}'
	})
	assert init_k.status_code == 200
	sid_k := init_k.header.get_custom(mcp_session_header) or { panic('missing sid_k') }
	mut lo_hdr := http.Header{}
	lo_hdr.set_custom('x-api-key', 'xkey_wins_123456') or { panic(err) }
	lo_hdr.set_custom('Mcp-Session-Id', sid_k) or { panic(err) }
	lo_hdr.set(.authorization, 'Bearer different_bearer_999')
	assert handle_mcp(mut alice_ctx, http.Request{
		method: .post
		url:    '/mcp'
		header: lo_hdr
		data:   '{"jsonrpc":"2.0","id":14,"method":"ping"}'
	}).status_code == 200
	mut wrong_xkey_hdr := http.Header{}
	wrong_xkey_hdr.set_custom('x-api-key', 'xkey_wrong_99999') or { panic(err) }
	wrong_xkey_hdr.set_custom('Mcp-Session-Id', sid_k) or { panic(err) }
	wrong_xkey_hdr.set(.authorization, 'Bearer bearer_ignored_12345')
	assert handle_mcp(mut alice_ctx, http.Request{
		method: .post
		url:    '/mcp'
		header: wrong_xkey_hdr
		data:   '{"jsonrpc":"2.0","id":15,"method":"ping"}'
	}).status_code == 403

	// TTL expiry, clock-skew eviction, absolute max lifetime, and bounded-capacity eviction.
	mut bounded := new_mcp_session_pin_table()
	bounded.ttl_ns = 100
	bounded.max_entries = 2
	id_a := mcp_caller_identity(&alice_ctx, alice_tok)
	bounded.issue_at('s1', id_a, 1000)
	assert bounded.verify_at('s1', id_a, 1050)
	assert !bounded.verify_at('s1', id_a, 900) // backward clock skew evicts fail-closed
	assert !bounded.verify_at('s1', id_a, 1050) // evicted, no longer present even at valid time
	bounded.issue_at('s_life', id_a, 4000)
	assert bounded.verify_at('s_life', id_a, 4080)
	assert bounded.verify_at('s_life', id_a, 4160)
	assert bounded.verify_at('s_life', id_a, 4240)
	assert bounded.verify_at('s_life', id_a, 4320)
	assert !bounded.verify_at('s_life', id_a, 4400) // exceeds absolute max_lifetime (4 * ttl = 400)
	bounded.issue_at('s2', id_a, 2000)
	bounded.issue_at('s3', id_a, 2010)
	assert !bounded.verify_at('s2', id_a, 2110) // expired at ttl=100
	bounded.issue_at('s4', id_a, 3000)
	bounded.issue_at('s5', id_a, 3001)
	bounded.issue_at('s6', id_a, 3002)
	assert !bounded.verify_at('s4', id_a, 3010) // evicted by max_entries=2
	assert bounded.verify_at('s5', id_a, 3010) && bounded.verify_at('s6', id_a, 3010)
}
