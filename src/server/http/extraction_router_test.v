// Scope: End-to-end HTTP router dispatch, SSE error contract, post-auth guards, and named admin key tests.
// Targets: Handler.handle, router_dispatch, check_auth_for_scope, check_post_auth_guards, dispatch_sse_fn,
//          admin.is_memory_shed_route, P3CompatState.check_supervisor_inference_gate, admin.fast_trace_route_label.
// Method: Exercises POST /v1/extraction, GET 405, sleeping guest_guard_active_fn (503), lane_admission shed (429),
//         !has_llm_backend() (503) across HTTP and SSE with CORS + outcome box, cookie CSRF, nonce anti-replay,
//         and named admin key fail-closed auth without master api_key or scoped_auth.
module http

import config
import contracts
import json2
import kv.core as kv_core
import net
import net.http as nhttp
import server.admin
import server.infra
import time

fn ext_router_post(path string) nhttp.Request {
	return nhttp.Request{
		method: .post
		url:    path
		header: nhttp.new_header(key: .content_type, value: 'application/json')
		data:   '{"model":"clairic","state":"Order 77 paid 19.99","fields":{"order_id":{"type":"text"},"amount":{"type":"number","decimals":2}}}'
	}
}

fn new_ext_router_handler(with_llm bool) Handler {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'router-model'
		max_seq_len: 4096
		loop_passes: 1
	})
	mut pt := kv_core.new_page_table(16, 256, true, true)
	opts := if with_llm {
		ServerOptions{
			infer_fn: fn (_ []u32, _ contracts.SamplerParams, _ contracts.LoopDecision) InferenceResult {
				return InferenceResult{
					chunks:            ['{"order_id":"77","amount":19.99}']
					completion_tokens: 6
					finish_reason:     'stop'
				}
			}
		}
	} else {
		ServerOptions{}
	}
	return new_handler(mut cs, mut pt, opts)
}

fn test_extraction_router_dispatch_guards_and_admin_gates() {
	mut h := new_ext_router_handler(true)

	// Happy paths across canonical, alias, and trailing-slash routes + X-Request-Id monitor sync.
	for path in ['/v1/extraction', '/extraction', '/v1/extraction/'] {
		r := h.handle(ext_router_post(path))
		assert r.status_code == 200, 'expected 200 on ${path}, got ${r.status_code}: ${r.body}'
		assert r.body.contains('"order_id":"77"') && r.body.contains('"amount":19.99')
		rid := r.header.get_custom('X-Request-Id') or { '' }
		assert rid.starts_with('s1_')
		assert h.infra_st.api_monitor_json().contains(rid)
	}

	// Non-POST returns 405 with Allow: POST (even while guards would block POST).
	r_get := h.handle(nhttp.Request{
		method: .get
		url:    '/v1/extraction'
	})
	assert r_get.status_code == 405
	assert (r_get.header.get(.allow) or { '' }) == 'POST'

	// Sleeping guest guard blocks POST with 503 while GET stays 405.
	h.guest_guard_active_fn = fn () bool {
		return true
	}
	r_sleep := h.handle(ext_router_post('/v1/extraction'))
	assert r_sleep.status_code == 503 && r_sleep.body.contains('server_sleeping')
	assert h.handle(nhttp.Request{
		method: .get
		url:    '/v1/extraction'
	}).status_code == 405
	h.guest_guard_active_fn = unsafe { nil }

	// Saturated inference lane_admission sheds POST with 429 while GET stays 405.
	mut la := infra.new_lane_admission_controller()
	la.configure_lane('inference', 1, true)
	held := la.admit('inference', 2) or { panic('expected lane admission slot') }
	h.infra_st.lane_admission = la
	r_shed := h.handle(ext_router_post('/extraction'))
	assert r_shed.status_code == 429 && r_shed.body.contains('lane_admission_shed')
	assert h.handle(nhttp.Request{
		method: .get
		url:    '/extraction'
	}).status_code == 405
	mut held_mut := held
	la.release(mut held_mut)
	h.infra_st.lane_admission = unsafe { nil }

	// Missing LLM backend returns 503 llm_backend_unavailable on POST.
	mut h_no_llm := new_ext_router_handler(false)
	r_no_llm := h_no_llm.handle(ext_router_post('/v1/extraction'))
	assert r_no_llm.status_code == 503 && r_no_llm.body.contains('llm_backend_unavailable')

	// Admin gates and canonical trace labels cover extraction and decision/systemone routes.
	for p in ['/v1/decisions', '/v1/systemone', '/evaluate', '/v1/extraction', '/extraction'] {
		assert admin.is_memory_shed_route(p), 'expected ${p} in is_memory_shed_route'
		assert admin.fast_trace_route_label(.post, p) == 'POST ${p}'
	}
	mut p3 := admin.new_p3_compat_state()
	p3.supervisor.paused = true
	for p in ['/v1/decisions', '/v1/systemone', '/evaluate', '/v1/extraction', '/extraction'] {
		sup := p3.check_supervisor_inference_gate(p) or {
			panic('expected supervisor gate on ${p}')
		}
		assert sup.status_code == 503
	}
	assert format_capture_diag(&JobCapture{}) == 'kv_prefix_preserved=true adaptive_tier=0 adaptive_promotions=0'
	assert format_capture_diag(&JobCapture{
		kv_prefix_preserved: false
		adaptive_tier:       2
		adaptive_promotions: 3
	}) == 'kv_prefix_preserved=false adaptive_tier=2 adaptive_promotions=3'
}

fn run_sse_dispatch_case(mut h Handler, path string) (int, string, string) {
	mut ln := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	defer {
		ln.close() or { panic(err) }
	}
	addr := ln.addr() or { panic(err) }
	port := addr.port() or { panic(err) }
	mut hdr := nhttp.new_header()
	hdr.set(.origin, 'http://127.0.0.1')
	req := nhttp.Request{
		method: .post
		url:    path
		header: hdr
		data:   '{"stream":true}'
	}
	mut h_ptr := &h
	mut st_val := 0
	mut det_val := ''
	mut st_box := &st_val
	mut det_box := &det_val
	srv_t := spawn fn [mut ln, mut h_ptr, req, path, mut st_box, mut det_box] () {
		mut sconn := ln.accept() or { return }
		defer {
			infra.clear_conn_request_id(h_ptr.infra_st.req_id_state, sconn.handle)
			sconn.close() or { eprintln('sconn close failed: ${err}') }
		}
		infra.set_conn_request_context(h_ptr.infra_st.req_id_state, sconn.handle, 'req-sse-err', req)
		h_ptr.infra_st.dispatch_sse_fn(req, path, map[string]json2.Any{}, mut sconn)
		st, det := infra.get_conn_sse_outcome(h_ptr.infra_st.req_id_state, sconn.handle)
		unsafe {
			*st_box = st
			*det_box = det
		}
	}()
	mut cli := net.dial_tcp('127.0.0.1:${port}') or { panic(err) }
	defer {
		cli.close() or { panic(err) }
	}
	mut buf := [4096]u8{}
	mut raw := ''
	for {
		n := cli.read(mut buf[..]) or { break }
		if n <= 0 {
			break
		}
		raw += buf[..n].bytestr()
	}
	srv_t.wait()
	return st_val, det_val, raw
}

fn test_dispatch_sse_error_paths_cors_and_outcome_box() {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'sse-err-model'
		max_seq_len: 1024
	})
	mut pt := kv_core.new_page_table(8, 16, false, false)
	mut h := new_handler(mut cs, mut pt, ServerOptions{
		dry_run:       false
		transport_cfg: infra.TransportConfig{
			cors_origin: 'http://127.0.0.1'
		}
	})
	defer {
		h.close_resources()
	}
	h.image_agent_st = unsafe { nil }
	h.bind_handler_callbacks()

	for p in ['/v1/responses', '/v1/chat/completions', '/v1/completions', '/v1/messages'] {
		st, det, raw := run_sse_dispatch_case(mut h, p)
		assert st == 503 && det == 'llm_backend_unavailable', '${p}: got (${st}, ${det})'
		assert raw.contains('503 Service Unavailable')
		assert raw.contains('Access-Control-Allow-Origin: http://127.0.0.1')
		assert raw.contains('Vary: Origin')
		body := raw.all_after('\r\n\r\n')
		assert body.len > 0 && body.contains('LLM inference backend is not enabled')
	}

	ia_st, ia_det, ia_raw := run_sse_dispatch_case(mut h, '/v1/image/agent/edit')
	assert ia_st == 503 && ia_det == 'image_agent_unavailable'
	assert ia_raw.contains('503 Service Unavailable')
	assert !ia_raw.contains('Access-Control-Allow-Origin:')
	assert !ia_raw.contains('Vary: Origin')
	assert ia_raw.all_after('\r\n\r\n').contains('image_agent_unavailable')

	unk_st, unk_det, unk_raw := run_sse_dispatch_case(mut h, '/v1/unknown/sse')
	assert unk_st == 404 && unk_det == 'unknown_sse_route'
	assert unk_raw.contains('404 Not Found')
	assert unk_raw.contains('Access-Control-Allow-Origin: http://127.0.0.1')
	assert unk_raw.contains('Vary: Origin')
	assert unk_raw.all_after('\r\n\r\n').contains('unknown_sse_route')
}

fn test_check_post_auth_guards_csrf_nonce_and_sleeping() {
	mut h := new_ext_router_handler(true)
	defer {
		h.close_resources()
	}
	h.bind_handler_callbacks()
	cookie := h.security_st.cookie_signer.sign_session('admin', time.now().unix() + 60) or {
		panic(err)
	}
	mut csrf_bad_hdr := nhttp.new_header()
	csrf_bad_hdr.set(.cookie, 'esv_session=${cookie}')
	r_csrf := h.check_post_auth_guards(nhttp.Request{
		method: .post
		url:    '/admin/knobs'
		header: csrf_bad_hdr
	}, '/admin/knobs') or { panic('expected csrf 403') }
	assert r_csrf.status_code == 403 && r_csrf.body.contains('csrf_header_required')

	mut csrf_ok_hdr := nhttp.new_header()
	csrf_ok_hdr.set(.cookie, 'esv_session=${cookie}')
	csrf_ok_hdr.set_custom('X-ESV-Write', '1') or { panic(err) }
	assert h.check_post_auth_guards(nhttp.Request{
		method: .post
		url:    '/admin/knobs'
		header: csrf_ok_hdr
	}, '/admin/knobs') == none

	// Missing X-ESV-Timestamp fails closed with 400; duplicate X-ESV-Nonce fails with 409.
	mut no_ts_hdr := nhttp.new_header()
	no_ts_hdr.set_custom('X-ESV-Nonce', 'nonce-guard-1') or { panic(err) }
	r_no_ts := h.check_post_auth_guards(nhttp.Request{
		method: .post
		url:    '/admin/knobs'
		header: no_ts_hdr
	}, '/admin/knobs') or { panic('expected missing timestamp 400') }
	assert r_no_ts.status_code == 400 && r_no_ts.body.contains('missing_nonce_timestamp')

	mut nonce_hdr := nhttp.new_header()
	nonce_hdr.set_custom('X-ESV-Nonce', 'nonce-guard-2') or { panic(err) }
	nonce_hdr.set_custom('X-ESV-Timestamp', '${time.now().unix()}') or { panic(err) }
	nonce_req := nhttp.Request{
		method: .post
		url:    '/admin/knobs'
		header: nonce_hdr
	}
	assert h.check_post_auth_guards(nonce_req, '/admin/knobs') == none
	r_dup := h.check_post_auth_guards(nonce_req, '/admin/knobs') or {
		panic('expected duplicate nonce 409')
	}
	assert r_dup.status_code == 409 && r_dup.body.contains('replay_detected')

	// Sleeping guest guard blocks inference routes across direct and infra callback paths.
	h.guest_guard_active_fn = fn () bool {
		return true
	}
	r_sleep_chat := h.check_post_auth_guards(nhttp.Request{
		method: .post
		url:    '/v1/chat/completions'
	}, '/v1/chat/completions') or { panic('expected sleeping 503 on chat') }
	assert r_sleep_chat.status_code == 503 && r_sleep_chat.body.contains('server_sleeping')
	r_sleep_msg := h.infra_st.check_post_auth_guards_fn(nhttp.Request{
		method: .post
		url:    '/v1/messages/'
	}, '/v1/messages/') or { panic('expected sleeping 503 via infra callback') }
	assert r_sleep_msg.status_code == 503 && r_sleep_msg.body.contains('server_sleeping')
	assert h.check_post_auth_guards(nhttp.Request{
		method: .get
		url:    '/v1/extraction'
	}, '/v1/extraction') == none
}

// Placed in module http (not security_boundary_synth_test.v) because server.security
// cannot import server.http without creating a circular dependency.
fn test_named_admin_keys_fail_closed_without_master_or_scoped_auth() {
	ro_key := 'ro_01_0123456789abcdef0123456789ab'
	rw_key := 'rw_01_0123456789abcdef0123456789ab'
	wrong_key := 'xx_01_0123456789abcdef0123456789ab'
	master_key := 'mk_01_0123456789abcdef0123456789ab'
	make_key_req := fn (method nhttp.Method, url string, key string, body string) nhttp.Request {
		mut hdr := nhttp.new_header()
		if key.len > 0 {
			hdr.set_custom('X-API-Key', key) or { panic(err) }
		}
		if body.len > 0 {
			hdr.set(.content_type, 'application/json')
		}
		return nhttp.Request{
			method: method
			url:    url
			header: hdr
			data:   body
		}
	}

	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'named-admin-test'
		max_seq_len: 16384
		loop_passes: 1
	})
	mut pt := kv_core.new_page_table(8, 16, false, false)
	mut h := new_handler(mut cs, mut pt, ServerOptions{
		dry_run: true
	})
	defer {
		h.close_resources()
	}
	assert !h.security_st.scoped_auth.is_configured()
	assert h.active_api_key().len == 0
	h.security_st.token_store.register_named_admin_key('ro-ops', ro_key, false) or { panic(err) }
	h.security_st.token_store.register_named_admin_key('rw-ops', rw_key, true) or { panic(err) }

	assert h.handle(make_key_req(.get, '/admin', '', '')).status_code == 200
	assert h.handle(make_key_req(.get, '/favicon.ico', '', '')).status_code == 204
	assert h.handle(make_key_req(.get, '/v1/models', '', '')).status_code == 401
	assert h.handle(make_key_req(.get, '/v1/models', wrong_key, '')).status_code == 401
	assert h.handle(make_key_req(.get, '/v1/models', ro_key, '')).status_code == 200
	assert h.handle(make_key_req(.post, '/admin/knobs', ro_key, '{"loop_passes":1}')).status_code == 403
	assert h.handle(make_key_req(.post, '/admin/knobs', rw_key, '{"loop_passes":1}')).status_code == 200

	mut cs_m := config.new_config_store(config.RuntimeConfig{
		served_name: 'named-admin-master'
		api_key:     master_key
		max_seq_len: 16384
		loop_passes: 1
	})
	mut pt_m := kv_core.new_page_table(8, 16, false, false)
	mut h_m := new_handler(mut cs_m, mut pt_m, ServerOptions{
		dry_run: true
	})
	defer {
		h_m.close_resources()
	}
	h_m.security_st.token_store.register_named_admin_key('ro-ops', ro_key, false) or { panic(err) }
	assert h_m.handle(make_key_req(.post, '/admin/knobs', master_key, '{"loop_passes":1}')).status_code == 200
	assert h_m.handle(make_key_req(.post, '/admin/knobs', wrong_key, '{"loop_passes":1}')).status_code == 401
}
