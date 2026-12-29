// Scope: route-level auth/TTL/cookie-attribute contract for POST /admin/session
// and esv_session cookie validation against check_scoped_auth.
// Targets: router_dispatch.v /admin/session, http_helpers.v has_valid_session_cookie,
//          security.HmacCookieSigner and security.required_scope_for_route("/admin/*").
// Invariants: read/inference scoped keys are rejected with 403 insufficient_scope,
//             admin key mints a 12h HttpOnly SameSite=Strict cookie, tampered and
//             expired cookies are rejected on an admin route, TTL stays in 60..86400s,
//             and the configured `Secure` attribute follows cookie_secure.
// No sleeps, no live GPU, no network listener; deterministic clock-relative assertions.
module integration

import config
import json2
import net.http
import server.http as srv_http
import server.infra
import server.security
import time
import kv.core

fn asess_new_handler(cookie_secure bool) (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name:       'admin-session-test-model'
		max_seq_len:       4096
		chunk_size:        1024
		shared_chunk_size: 512
		page_size:         256
	})
	mut pt := core.new_page_table(32, 256, true, true)
	mut scoped := security.new_scoped_api_key_store()
	scoped.register_key('asess-read-key', [security.ApiKeyScope.read], 'asess-read')
	scoped.register_key('asess-infer-key', [security.ApiKeyScope.inference], 'asess-infer')
	scoped.register_key('asess-admin-key', [security.ApiKeyScope.admin], 'asess-admin')
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		dry_run:       true
		scoped_auth:   scoped
		cookie_secure: cookie_secure
	})
	return cs, h
}

fn asess_req(method http.Method, url string, api_key string, cookie string, body string) http.Request {
	mut hdr := http.new_header()
	if body.len > 0 {
		hdr.set(.content_type, 'application/json')
	}
	if api_key.len > 0 {
		hdr.set(.authorization, 'Bearer ${api_key}')
	}
	if cookie.len > 0 {
		hdr.set(.cookie, 'esv_session=${cookie}')
	}
	return http.Request{
		method: method
		url:    url
		header: hdr
		data:   body
	}
}

fn asess_json(resp http.Response) map[string]json2.Any {
	return infra.decode_json_object(resp.body) or {
		panic('expected valid JSON body (status=${resp.status_code}): ${err}; body=${resp.body}')
	}
}

fn asess_set_cookie(resp http.Response) string {
	return resp.header.get(.set_cookie) or { '' }
}

fn asess_cookie_value(set_cookie string) string {
	return set_cookie.all_after('esv_session=').all_before(';')
}

fn asess_max_age(set_cookie string) i64 {
	return set_cookie.all_after('Max-Age=').all_before(';').i64()
}

fn test_asess_scoped_keys_on_admin_session_route() {
	_, mut h := asess_new_handler(false)

	// Missing credentials fail closed on POST /admin/session.
	r_missing := h.handle(asess_req(.post, '/admin/session', '', '', ''))
	assert r_missing.status_code == 401
	assert r_missing.body.contains('unauthorized')
	assert asess_set_cookie(r_missing).len == 0

	// Read-scope and inference-scope keys are recognized but lack admin scope.
	for key in ['asess-read-key', 'asess-infer-key'] {
		r_low := h.handle(asess_req(.post, '/admin/session', key, '', ''))
		assert r_low.status_code == 403, '${key} must be rejected with 403, got ${r_low.status_code}'
		assert r_low.body.contains('insufficient_scope')
		assert asess_set_cookie(r_low).len == 0
	}

	// Admin key succeeds and mints a cookie.
	r_admin := h.handle(asess_req(.post, '/admin/session', 'asess-admin-key', '', ''))
	assert r_admin.status_code == 200
	m_admin := asess_json(r_admin)
	assert (m_admin['ok'] or { json2.Any(false) }).bool() == true
	sc := asess_set_cookie(r_admin)
	assert sc.starts_with('esv_session=')
	assert sc.contains('Path=/')
	assert sc.contains('HttpOnly')
	assert sc.contains('SameSite=Strict')
	assert !sc.contains('Secure'), 'plaintext-LAN default must not add Secure: ${sc}'

	// Method enforcement still applies after auth.
	r_get := h.handle(asess_req(.get, '/admin/session', 'asess-admin-key', '', ''))
	assert r_get.status_code == 405
	assert (asess_json(r_get)['error'] or { json2.Any('') }).str().len > 0
}

fn test_asess_cookie_validation_tamper_expiry_and_scope() {
	_, mut h := asess_new_handler(false)

	r_admin := h.handle(asess_req(.post, '/admin/session', 'asess-admin-key', '', ''))
	assert r_admin.status_code == 200
	cookie := asess_cookie_value(asess_set_cookie(r_admin))
	assert cookie.len > 64

	// Positive control: the minted cookie is accepted on an admin-scoped route
	// without any API key.
	r_ok := h.handle(asess_req(.get, '/admin/hosts', '', cookie, ''))
	assert r_ok.status_code == 200

	// Tampered signature (same payload, one hex nibble flipped) must fail.
	sig := cookie.all_after_last('.')
	assert sig.len == 64
	flipped := if sig[sig.len - 1] == `0` { '1' } else { '0' }
	tampered_sig := '${cookie.all_before_last('.')}.${sig[..sig.len - 1]}${flipped}'
	r_tampered_sig := h.handle(asess_req(.get, '/admin/hosts', '', tampered_sig, ''))
	assert r_tampered_sig.status_code == 401
	assert r_tampered_sig.body.contains('unauthorized')

	// Tampered payload (privileged user substituted, original signature kept)
	// must fail signature verification even with a well-formed cookie shape.
	tampered_payload := 'root:${cookie.all_after(':').all_before_last('.')}.${sig}'
	r_tampered_payload := h.handle(asess_req(.get, '/admin/hosts', '', tampered_payload, ''))
	assert r_tampered_payload.status_code == 401

	// Expired cookie signed by the server's own signer must be rejected.
	expired_cookie := h.security_st.cookie_signer.sign_session('admin', time.now().unix() - 1) or {
		panic('session signing failed: ${err}')
	}
	r_expired := h.handle(asess_req(.get, '/admin/hosts', '', expired_cookie, ''))
	assert r_expired.status_code == 401

	// The same signature shape with a live expiry is accepted: the expired
	// rejection above is attributable to expiry, not to malformed decoding.
	live_cookie := h.security_st.cookie_signer.sign_session('admin', time.now().unix() + 60) or {
		panic('session signing failed: ${err}')
	}
	r_live := h.handle(asess_req(.get, '/admin/hosts', '', live_cookie, ''))
	assert r_live.status_code == 200

	// Scope mapping: /admin/* stays admin-scoped for key auth.
	assert security.required_scope_for_route('POST', '/admin/session') == .admin
	assert security.required_scope_for_route('GET', '/admin/hosts') == .admin
}

fn test_asess_ttl_bounds_and_secure_attribute() {
	_, mut h := asess_new_handler(false)

	// Default TTL is exactly 12h (43200s); clock-relative bounds avoid sleeps.
	before := time.now().unix()
	r_default := h.handle(asess_req(.post, '/admin/session', 'asess-admin-key', '', ''))
	after := time.now().unix()
	assert r_default.status_code == 200
	m_default := asess_json(r_default)
	expires := (m_default['expires_unix'] or { json2.Any(i64(0)) }).int()
	assert expires - before >= 43200
	assert expires - after <= 43200
	sc_default := asess_set_cookie(r_default)
	assert asess_max_age(sc_default) == 43200
	assert sc_default.contains('Max-Age=43200')

	// Valid TTL bounds are honored: 60s lower bound and 86400s upper bound.
	r_min := h.handle(asess_req(.post, '/admin/session?ttl_s=60', 'asess-admin-key', '', ''))
	assert r_min.status_code == 200
	assert (asess_json(r_min)['expires_unix'] or { json2.Any(i64(0)) }).int() - time.now().unix() <= 60
	assert asess_max_age(asess_set_cookie(r_min)) == 60
	r_max := h.handle(asess_req(.post, '/admin/session?ttl_s=86400', 'asess-admin-key', '', ''))
	assert r_max.status_code == 200
	m_max := asess_json(r_max)
	exp_max := (m_max['expires_unix'] or { json2.Any(i64(0)) }).int()
	assert exp_max - time.now().unix() <= 86400
	assert asess_max_age(asess_set_cookie(r_max)) == 86400

	// Out-of-range / malformed TTLs fall back to the 43200s default bound
	// instead of minting an unbounded session.
	for raw in ['59', '86401', '0', '-1', 'abc', '999999999999'] {
		r_bad := h.handle(asess_req(.post, '/admin/session?ttl_s=${raw}', 'asess-admin-key', '', ''))
		assert r_bad.status_code == 200
		age := asess_max_age(asess_set_cookie(r_bad))
		assert age == 43200, 'ttl_s=${raw} must clamp to default 43200, got ${age}'
		exp_bad := (asess_json(r_bad)['expires_unix'] or { json2.Any(i64(0)) }).int()
		now_ref := time.now().unix()
		assert exp_bad - now_ref >= 43200 - 1
		assert exp_bad - now_ref <= 43200
	}

	// Config-driven Secure flag: enabled adds `Secure`; disabled omits it.
	_, mut h_secure := asess_new_handler(true)
	r_secure := h_secure.handle(asess_req(.post, '/admin/session', 'asess-admin-key', '', ''))
	assert r_secure.status_code == 200
	sc_secure := asess_set_cookie(r_secure)
	assert sc_secure.contains('esv_session=')
	assert sc_secure.contains('; Secure')
	assert sc_secure.contains('HttpOnly')
	assert sc_secure.contains('SameSite=Strict')
	assert sc_secure.ends_with('; Secure'), 'Secure must be the trailing attribute: ${sc_secure}'

	r_plain := h.handle(asess_req(.post, '/admin/session', 'asess-admin-key', '', ''))
	assert r_plain.status_code == 200
	assert !asess_set_cookie(r_plain).contains('Secure')
}
