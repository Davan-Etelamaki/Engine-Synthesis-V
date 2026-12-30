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

fn test_h151_json_preflight_limits_and_diagnostic_escaping() {
	mut ctx := McpCtx{
		auth_ok:          true
		active_key:       'tok_preflight_123456'
		principal_id:     'alice'
		conn_scope:       'conn-preflight'
		scrubber_factory: mcp_test_scrubber_factory
	}

	// Depth 64 passes; depth 65 fails closed pre-parse.
	d64 := '['.repeat(64) + ']'.repeat(64)
	mcp_preflight_json(d64) or { panic('depth 64 must pass preflight: ${err}') }
	d65 := '['.repeat(65) + ']'.repeat(65)
	r_d65 := handle_mcp(mut ctx, mcp_req_with_headers(d65, ctx.active_key, ''))
	assert r_d65.status_code == 200
	assert r_d65.body.contains('-32700') && r_d65.body.contains('nesting depth exceeds limit 64')

	// Per-container limit: 1000 object fields / array items pass; 1001 fail closed.
	mut obj_parts := []string{cap: 1001}
	for i := 0; i < 1000; i++ {
		obj_parts << '"k${i}":${i}'
	}
	obj_1000 := '{' + obj_parts.join(',') + '}'
	mcp_preflight_json(obj_1000) or { panic('1000 object fields must pass: ${err}') }
	obj_parts << '"k1000":1000'
	r_o1001 := handle_mcp(mut ctx, mcp_req_with_headers('{' + obj_parts.join(',') + '}',
		ctx.active_key, ''))
	assert r_o1001.body.contains('-32700') && r_o1001.body.contains('container entry count exceeds limit 1000')

	arr_1000 := '[' + ['0'].repeat(1000).join(',') + ']'
	mcp_preflight_json(arr_1000) or { panic('1000 array items must pass: ${err}') }
	arr_1001 := '[' + ['0'].repeat(1001).join(',') + ']'
	r_a1001 := handle_mcp(mut ctx, mcp_req_with_headers(arr_1001, ctx.active_key, ''))
	assert r_a1001.body.contains('-32700') && r_a1001.body.contains('container entry count exceeds limit 1000')

	// Scaled and full total-values limit (>500_000) rejected pre-parse.
	mcp_preflight_json_limits('[1,2,3]', 4, 10, 4) or { panic('exact value limit 4 must pass: ${err}') }
	mut scaled_err := false
	mcp_preflight_json_limits('[1,2,3,4]', 4, 10, 4) or { scaled_err = true }
	assert scaled_err
	inner_500 := '[' + ['0'].repeat(500).join(',') + ']'
	over_500k := '[' + [inner_500].repeat(1000).join(',') + ']' // 1 + 1000 + 500_000 = 501_001 values
	r_vals := handle_mcp(mut ctx, mcp_req_with_headers(over_500k, ctx.active_key, ''))
	assert r_vals.body.contains('-32700') && r_vals.body.contains('total value count exceeds limit 500000')

	// Malformed strings, escapes, surrogates, numbers, and containers rejected pre-parse.
	for bad_json in [
		'{"a":"unterminated',
		'{"a":"bad\x01ctrl"}',
		'{"a":"\\x20"}',
		'{"a":"\\uD800"}',
		'{"a":"\\uDC00"}',
		'{"a":"\\uD800\\u0041"}',
		'{"a":"\\u123"}',
		'{"a":1,}',
		'[1,2,]',
		'{"a":01}',
		'{"a":-01}',
		'{"a":1.}',
		'{"a":.1}',
		'{"a":1e}',
		'{"a":1e+}',
		'{"a":-}',
		'{"a":1.e2}',
		'{"a":"\xc0\xaf"}',
		'{"a":"\xf4\x90\x80\x80"}',
		'{"a":"\xed\xa0\x80"}',
		'{"a":"\xc2"}',
		'{"a":"\xe0\xa0"}',
		'{"a":"\xf0\x90\x80"}',
		'{"a":tru}',
		'{} trailing',
		'{"a":1',
		'',
	] {
		mut bad_err := false
		mcp_preflight_json(bad_json) or { bad_err = true }
		assert bad_err, 'preflight must reject malformed JSON: ${bad_json}'
	}

	// Object-root depth-64 payload passes end-to-end through handle_mcp; depth-65 fails with -32700.
	obj_d64 := '{"a":'.repeat(63) + '{"b":1}' + '}'.repeat(63)
	r_od64 := handle_mcp(mut ctx, mcp_req_with_headers(obj_d64, ctx.active_key, ''))
	assert r_od64.status_code == 200 && !r_od64.body.contains('-32700')
	assert r_od64.body.contains('-32600')
	obj_d65 := '{"a":'.repeat(64) + '{"b":1}' + '}'.repeat(64)
	r_od65 := handle_mcp(mut ctx, mcp_req_with_headers(obj_d65, ctx.active_key, ''))
	assert r_od65.body.contains('-32700') && r_od65.body.contains('nesting depth exceeds limit 64')

	// Valid JSON with valid surrogate pair, Unicode, 0e0, -0, \/, fraction, and exponent passes unaffected.
	r_ok := handle_mcp(mut ctx, mcp_req_with_headers('{"jsonrpc":"2.0","id":42,"method":"ping","params":{"ok":true,"n":-1.5e+2,"z":0e0,"nz":-0,"slash":"a\\/b","emoji":"\\uD83D\\uDE00","txt":"café"}}',
		ctx.active_key, ''))
	assert r_ok.status_code == 200 && r_ok.body == '{"jsonrpc":"2.0","id":42,"result":{}}'

	// Diagnostic escaping neutralizes Cc, Cf, bidi, U+2028/2029, default-ignorable, lone surrogates, and invalid UTF-8.
	raw_diag := 'bad\x00\x1b\x7f\u0085\u200b\u202e\u2066\u2069\u2028\u2029\ufeff\u00ad\u061c\U000e0041\xed\xa0\x80\xffcafé'
	esc := security.escape_unsafe_diagnostic_chars(raw_diag)
	assert esc.contains('\\u0000') && esc.contains('\\u001b') && esc.contains('\\u007f')
	assert esc.contains('\\u0085') && esc.contains('\\u200b') && esc.contains('\\u202e')
	assert esc.contains('\\u2066') && esc.contains('\\u2069') && esc.contains('\\u2028')
	assert esc.contains('\\u2029') && esc.contains('\\ufeff') && esc.contains('\\u00ad')
	assert esc.contains('\\u061c') && esc.contains('\\u{e0041}') && esc.contains('\\ud800')
	assert esc.contains('\\xff') && esc.ends_with('café')
	assert !esc.contains('\u202e') && !esc.contains('\u2028') && !esc.contains('\u2029')

	// Raw bidi/control bytes in handle_mcp input never appear unescaped in diagnostic output.
	r_bidi := handle_mcp(mut ctx, mcp_req_with_headers('{"\u202e":\x07}', ctx.active_key, ''))
	assert r_bidi.body.contains('-32700') && !r_bidi.body.contains('\u202e') && !r_bidi.body.contains('\x07')
}

fn test_w8c2_02_duplicate_json_keys_rejected_incl_unicode_and_surrogates() {
	mut ctx := McpCtx{
		auth_ok:          true
		active_key:       'tok_dup_key_123456'
		principal_id:     'alice'
		conn_scope:       'conn-dup'
		scrubber_factory: mcp_test_scrubber_factory
	}
	for dup_payload in [
		'{"tool":"read_only","tool":"admin_action"}',
		'{"\\u0074ool":"read_only","tool":"admin_action"}',
		'{"tool":"read_only","\\u0074\\u006f\\u006fl":"admin_action"}',
		'{"a\\/b":1,"a/b":2}',
		'{"\\n":1,"\\u000a":2}',
		'{"\\uD83D\\uDE00":1,"😀":2}',
		'{"":1,"":2}',
		'{"params":{"x":1,"\\u0078":2}}',
		'{"\\uD83D":1}',
		'{"\\uDE00":1}',
		'{"\\uD83D\\u0041":1}',
		'{"\\uDE00\\uD83D":1}',
		'{"\\b":1,"\\u0008":2}',
		'{"\\f":1,"\\u000c":2}',
		'{"\\r":1,"\\u000d":2}',
		'{"\\t":1,"\\u0009":2}',
		'{"\\"":1,"\\u0022":2}',
		'{"\\\\":1,"\\u005c":2}',
		'{"\\x41":1}',
	] {
		mut rejected := false
		mcp_preflight_json(dup_payload) or { rejected = true }
		assert rejected, 'preflight must reject duplicate/invalid key payload: ${dup_payload}'
		r := handle_mcp(mut ctx, mcp_req_with_headers(dup_payload, ctx.active_key, ''))
		assert r.body.contains('-32700'), 'handle_mcp must fail closed with -32700: ${r.body}'
	}
	// Identical key names in distinct sibling/nested object frames are valid.
	mcp_preflight_json('{"a":{"a":1},"b":[{"a":2},{"a":3}],"emoji":"\\uD83D\\uDE00"}') or {
		panic('distinct frame keys must pass: ${err}')
	}
	// Single-key, per-frame (256 KiB), and aggregate cross-frame (1 MiB) key-byte caps fail closed.
	big_key := 'k'.repeat(mcp_json_max_key_bytes + 1)
	mut key_too_big := false
	mcp_preflight_json('{"${big_key}":1}') or { key_too_big = true }
	assert key_too_big
	mut frame_parts := []string{cap: 17}
	for i in 0 .. 17 {
		pfx := 'f${i:02d}_'
		frame_parts << '"${pfx}' + 'a'.repeat(mcp_json_max_key_bytes - pfx.len) + '":0'
	}
	mut frame_too_big := false
	mcp_preflight_json('{' + frame_parts.join(',') + '}') or { frame_too_big = true }
	assert frame_too_big
	mut outer_parts := []string{cap: 5}
	for g in 0 .. 5 {
		mut inner := []string{cap: 14}
		for i in 0 .. 14 {
			pfx := 'g${g}_${i:02d}_'
			inner << '"${pfx}' + 'b'.repeat(mcp_json_max_key_bytes - pfx.len) + '":0'
		}
		outer_parts << '"o${g}":{' + inner.join(',') + '}'
	}
	mut total_too_big := false
	mcp_preflight_json('{' + outer_parts.join(',') + '}') or { total_too_big = true }
	assert total_too_big
}

fn test_w9c2_02_mcp_delete_revoke_partition_and_rollback() {
	pins := new_mcp_session_pin_table()
	alice_tok := 'alice_del_token_987654'
	bob_tok := 'bob_del_token_123456'
	mut alice_ctx := McpCtx{
		auth_ok:          true
		active_key:       alice_tok
		principal_id:     'alice'
		conn_scope:       'conn-a:1'
		session_pins:     pins
		scrubber_factory: mcp_test_scrubber_factory
	}
	mut bob_ctx := McpCtx{
		auth_ok:          true
		active_key:       bob_tok
		principal_id:     'bob'
		conn_scope:       'conn-a:1'
		session_pins:     pins
		scrubber_factory: mcp_test_scrubber_factory
	}
	// GET /mcp rejected with 405.
	r_get := handle_mcp(mut alice_ctx, http.Request{
		method: .get
		url:    '/mcp'
	})
	assert r_get.status_code == 405

	init_r := handle_mcp(mut alice_ctx, mcp_req_with_headers('{"jsonrpc":"2.0","id":1,"method":"initialize"}',
		alice_tok, ''))
	assert init_r.status_code == 200
	sid := init_r.header.get_custom(mcp_session_header) or { panic('missing Mcp-Session-Id') }

	// DELETE without session header fails closed with opaque 403.
	r_del_missing := handle_mcp(mut alice_ctx, http.Request{
		method: .delete
		url:    '/mcp'
		header: mcp_req_with_headers('', alice_tok, '').header
	})
	assert r_del_missing.status_code == 403 && r_del_missing.body.contains('mcp_session_forbidden')

	// Bob cannot revoke Alice's session; Alice's session remains active.
	r_del_bob := handle_mcp(mut bob_ctx, http.Request{
		method: .delete
		url:    '/mcp'
		header: mcp_req_with_headers('', bob_tok, sid).header
	})
	assert r_del_bob.status_code == 403 && r_del_bob.body == r_del_missing.body
	assert handle_mcp(mut alice_ctx, mcp_req_with_headers('{"jsonrpc":"2.0","id":2,"method":"ping"}',
		alice_tok, sid)).status_code == 200

	// Alice revokes her own session; subsequent ping and repeat DELETE fail closed 403.
	r_del_ok := handle_mcp(mut alice_ctx, http.Request{
		method: .delete
		url:    '/mcp'
		header: mcp_req_with_headers('', alice_tok, sid).header
	})
	assert r_del_ok.status_code == 200 && r_del_ok.body.contains('"revoked":true')
	assert handle_mcp(mut alice_ctx, mcp_req_with_headers('{"jsonrpc":"2.0","id":3,"method":"ping"}',
		alice_tok, sid)).status_code == 403
	r_del_again := handle_mcp(mut alice_ctx, http.Request{
		method: .delete
		url:    '/mcp'
		header: mcp_req_with_headers('', alice_tok, sid).header
	})
	assert r_del_again.status_code == 403 && r_del_again.body == r_del_missing.body

	// Rollback removes issued pin immediately.
	mut rb_tbl := new_mcp_session_pin_table()
	id_alice := mcp_caller_identity(&alice_ctx, alice_tok)
	rb_tbl.issue_at('rb_sid', id_alice, 100)
	assert rb_tbl.verify_at('rb_sid', id_alice, 101)
	rb_tbl.revoke_raw('rb_sid')
	assert !rb_tbl.verify_at('rb_sid', id_alice, 102)

	// Per-caller partitioning: Bob flooding cannot evict Alice under per-caller cap or global cap.
	mut part := new_mcp_session_pin_table()
	part.ttl_ns = 1000
	part.max_per_caller = 2
	part.max_entries = 10
	id_bob := mcp_caller_identity(&bob_ctx, bob_tok)
	part.issue_at('a1', id_alice, 100)
	part.issue_at('b1', id_bob, 101)
	part.issue_at('b2', id_bob, 102)
	part.issue_at('b3', id_bob, 103)
	assert part.verify_at('a1', id_alice, 110)
	assert !part.verify_at('b1', id_bob, 110)
	assert part.verify_at('b2', id_bob, 110) && part.verify_at('b3', id_bob, 110)

	// Even when global cap is reached (3), Bob issuing another session evicts Bob's oldest, not Alice's.
	part.max_per_caller = 10
	part.max_entries = 3
	part.issue_at('b4', id_bob, 111)
	assert part.verify_at('a1', id_alice, 120), 'Alice single session must survive Bob flood'
	assert !part.verify_at('b2', id_bob, 120)
	assert part.verify_at('b3', id_bob, 120) && part.verify_at('b4', id_bob, 120)

	// Re-issuing an existing session ID at full capacity must not evict another caller.
	part.issue_at('a1', id_alice, 125)
	assert part.verify_at('a1', id_alice, 130)
	assert part.verify_at('b3', id_bob, 130) && part.verify_at('b4', id_bob, 130)

	// Locked-clock `none` mode samples time.sys_mono_now() inside t.mu without external ordering races.
	mut live_tbl := new_mcp_session_pin_table()
	live_tbl.issue_at('live_sid', id_alice, none)
	assert live_tbl.verify_at('live_sid', id_alice, none)
	assert !live_tbl.revoke_at('live_sid', id_bob, none)
	assert live_tbl.revoke_at('live_sid', id_alice, none)
	assert !live_tbl.verify_at('live_sid', id_alice, none)
}

fn test_h439_mcp_control_and_ignorable_stripping_raw_bytes() {
	mut ctx := McpCtx{
		auth_ok:          true
		active_key:       'tok_h439_123456'
		principal_id:     'alice'
		conn_scope:       'conn-h439'
		authorize_scope:  fn (_ http.Request, _ string) (bool, string) {
			return true, ''
		}
		scrubber_factory: mcp_test_scrubber_factory
	}
	json_bad := '\\u0000\\u0007\\u001b\\u007f\\u0085\\u009b\\u202e\\u2028\\u034f\\ufe0f\\u180b\\u180f\\ufff0\\ufff8'
	raw_bad_seqs := [
		'\x00',
		'\x07',
		'\x1b',
		'\x7f',
		'\u0085',
		'\u009b',
		'\u202e',
		'\u2028',
		'\u034f',
		'\ufe0f',
		'\u180b',
		'\u180f',
		'\ufff0',
		'\ufff8',
	]
	// 1. id + method via handle_mcp (JSON-escaped sequences pass preflight and hit mcp_sanitize_control).
	r_id_m := handle_mcp(mut ctx, mcp_req_with_headers('{"jsonrpc":"2.0","id":"id${json_bad}ok","method":"m${json_bad}eth"}',
		ctx.active_key, ''))
	assert r_id_m.status_code == 200
	assert r_id_m.body.contains('"id":"idok"')
	assert r_id_m.body.contains('Method not found: meth')
	for seq in raw_bad_seqs {
		assert !r_id_m.body.contains(seq), 'id/method leaked raw bytes ${seq.bytes().hex()}'
	}
	// 2. tool_name via tools/call unknown tool (fallback mcp_sanitize_boundary path).
	r_tool := handle_mcp(mut ctx, mcp_req_with_headers('{"jsonrpc":"2.0","id":"t1","method":"tools/call","params":{"name":"t${json_bad}ool"}}',
		ctx.active_key, ''))
	assert r_tool.status_code == 200
	assert r_tool.body.contains('Unknown tool: tool')
	for seq in raw_bad_seqs {
		assert !r_tool.body.contains(seq), 'tool_name leaked raw bytes ${seq.bytes().hex()}'
	}
	// 3. Direct raw-byte check covering lone surrogates and invalid UTF-8 + non-nil sanitize_boundary_fn.
	raw_invalid := 'a' + raw_bad_seqs.join('') + [u8(0xed), 0xa0, 0x80].bytestr() +
		[u8(0xed), 0xbf, 0xbf].bytestr() + [u8(0xff)].bytestr() +
		[u8(0xc0), 0xaf].bytestr() + [u8(0xe2), 0x80].bytestr() + 'z'
	assert mcp_sanitize_control(raw_invalid) == 'az'
	assert mcp_sanitize_boundary(&ctx, raw_invalid) == 'az'
	assert security.strip_unsafe_control_runes(raw_invalid) == 'az'
	ctx.sanitize_boundary_fn = fn (s string) string {
		return s
	}
	assert mcp_sanitize_boundary(&ctx, raw_invalid) == 'az'
}
