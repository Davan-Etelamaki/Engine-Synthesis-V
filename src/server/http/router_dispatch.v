module http
import scheduler

import config
import json2
import net.http as nhttp
import strings
import server.admin
import server.image_routes
import server.infra
import server.protocols.anthropic
import server.protocols.openai
import server.security
import server.wire
import sys
import sys.telemetry
import time

pub type ClientTokenBucket = security.ClientTokenBucket
pub type RateLimiter = security.RateLimiter

pub fn rate_limit_allow_client_with_state(mut rl RateLimiter, client_key string, rps i64) bool {
	return security.rate_limit_allow_client_with_state(mut rl, client_key, rps)
}

pub type HttpNonceReplayState = security.HttpNonceReplayState

pub fn check_http_nonce_replay_with_state(mut st HttpNonceReplayState, nonce string) bool {
	return security.check_http_nonce_replay_with_state(mut st, nonce)
}

pub fn rate_limit_reset_state(mut rl RateLimiter) {
	security.rate_limit_reset_state(mut rl)
}

pub fn request_client_key_trusted(req nhttp.Request, peer_ip string, trusted_proxies []security.CidrRule) string {
	return security.request_client_key_trusted(req, peer_ip, trusted_proxies)
}

pub fn validate_request_path(raw_path string) ! {
	wire.validate_request_path(raw_path)!
}

pub fn extract_presented_api_key(req nhttp.Request) string {
	return wire.extract_presented_api_key(req)
}

fn (mut h Handler) verify_named_admin_key(candidate string, require_write bool) (bool, string, bool) {
	if candidate.len == 0 {
		return false, '', false
	}
	h.mu.@lock()
	defer {
		h.mu.unlock()
	}
	recognized, name := h.security_st.token_store.verify_named_admin_key(candidate, false)
	if !recognized {
		return false, '', false
	}
	if !require_write {
		return true, name, true
	}
	write_ok, write_name := h.security_st.token_store.verify_named_admin_key(candidate, true)
	return true, if write_ok { write_name } else { name }, write_ok
}

fn (mut h Handler) has_named_admin_keys() bool {
	h.mu.@lock()
	defer {
		h.mu.unlock()
	}
	return h.security_st.token_store.has_named_admin_keys()
}

fn (mut h Handler) has_valid_scoped_or_master_key(req nhttp.Request, path string) bool {
	presented := extract_presented_api_key(req)
	if presented.len == 0 {
		return false
	}
	master_key := h.active_api_key()
	if master_key.len > 0 && security.constant_time_eq(presented, master_key) {
		return true
	}
	req_scope := security.required_scope_for_route(req.method.str(), path)
	_, _, adm_ok := h.verify_named_admin_key(presented, req_scope == .admin)
	if adm_ok {
		return true
	}
	return h.security_st.scoped_auth.is_configured() && h.security_st.scoped_auth.authorize(presented, req_scope)
}

// check_scoped_auth enforces opt-in scoped API keys (read / inference / admin) when
// Handler.scoped_auth is configured. Has zero impact when scoped_auth is empty.
fn (mut h Handler) check_scoped_auth(req nhttp.Request, path string) (bool, nhttp.Status, string) {
	norm_path := if path.len > 1 { path.trim_right('/') } else { path }
	if req.method != .options && norm_path == '/metrics' && h.has_metrics_token() {
		presented := extract_presented_api_key(req)
		if !h.verify_metrics_token_locked(presented) {
			return false, .unauthorized, 'unauthorized'
		}
		return true, .ok, ''
	}
	if req.method == .options
		|| ((req.method == .get || req.method == .head)
			&& (norm_path == '/health' || norm_path == '/ping' || norm_path == '/ready'
				|| norm_path == '/health/ready')) {
		return true, .ok, ''
	}
	if h.has_valid_session_cookie(req) {
		return true, .ok, ''
	}
	if !h.security_st.scoped_auth.is_configured() {
		if h.has_named_admin_keys() {
			presented := extract_presented_api_key(req)
			req_scope := security.required_scope_for_route(req.method.str(), norm_path)
			adm_rec, _, adm_ok := h.verify_named_admin_key(presented, req_scope == .admin)
			if adm_rec {
				if adm_ok {
					return true, .ok, ''
				}
				return false, .forbidden, 'insufficient_scope'
			}
		}
		if h.check_auth(req, path) {
			return true, .ok, ''
		}
		return false, .unauthorized, 'unauthorized'
	}
	if req.method == .get && (norm_path == '/admin' || norm_path == '/admin/app.js'
		|| norm_path.starts_with('/admin/assets/')) {
		return true, .ok, ''
	}
	if (req.method == .get || req.method == .head) && norm_path == '/favicon.ico' {
		return true, .ok, ''
	}
	presented := extract_presented_api_key(req)
	if presented.len == 0 {
		return false, .unauthorized, 'unauthorized'
	}
	master_key := h.active_api_key()
	if master_key.len > 0 && security.constant_time_eq(presented, master_key) {
		return true, .ok, ''
	}
	req_scope := security.required_scope_for_route(req.method.str(), norm_path)
	adm_rec, _, adm_ok := h.verify_named_admin_key(presented, req_scope == .admin)
	if adm_rec {
		if adm_ok {
			return true, .ok, ''
		}
		return false, .forbidden, 'insufficient_scope'
	}
	recognized, allowed := h.security_st.scoped_auth.authorize_status(presented, req_scope)
	if !recognized {
		return false, .unauthorized, 'unauthorized'
	}
	if !allowed {
		return false, .forbidden, 'insufficient_scope'
	}
	return true, .ok, ''
}

pub fn (mut h Handler) handle(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.handle_with_peer_admitted(req, '127.0.0.1', false)
}

fn (h &Handler) resolve_req_cors_origin(req nhttp.Request) string {
	if !req.header.contains(.origin) {
		return ''
	}
	if h.infra_st != unsafe { nil } && h.infra_st.transport_cfg.cors_origin.len > 0 {
		return wire.resolve_cors_origin_with_allowlist(req, h.infra_st.transport_cfg.cors_origin)
	}
	return wire.resolve_cors_origin(req)
}

fn (h &Handler) apply_cors(resp nhttp.Response, req nhttp.Request, path string) nhttp.Response {
	if is_sensitive_cors_path(path) {
		mut r := resp
		r.header.delete(.access_control_allow_origin)
		return r
	}
	orig := h.resolve_req_cors_origin(req)
	mut r := resp
	if orig.len == 0 {
		r.header.delete(.access_control_allow_origin)
	} else {
		r.header.set(.access_control_allow_origin, orig)
		r.header.set(.vary, 'Origin')
	}
	return r
}

fn (h &Handler) cors_preflight_resp(req nhttp.Request, path string) nhttp.Response {
	if req.header.contains(.origin) && (h.infra_st == unsafe { nil }
		|| h.infra_st.transport_cfg.cors_origin.len == 0) {
		return cors_preflight_resp_for_req(req, path)
	}
	mut hdr := nhttp.new_header()
	sensitive := is_sensitive_cors_path(path)
	if !sensitive {
		orig := h.resolve_req_cors_origin(req)
		if orig.len > 0 {
			hdr.add(.access_control_allow_origin, orig)
			if orig != '*' {
				hdr.add(.vary, 'Origin')
			}
		}
	}
	hdr.add(.access_control_allow_methods, 'GET, POST, PUT, PATCH, DELETE, OPTIONS')
	mut allow_hdrs := if sensitive {
		'Authorization, Content-Type, X-API-Key, Idempotency-Key'
	} else {
		'Authorization, Content-Type, X-API-Key, Idempotency-Key, *'
	}
	if !sensitive {
		if req_hdrs := req.header.get_custom('Access-Control-Request-Headers') {
			clean := req_hdrs.replace('\r', '').replace('\n', '').trim_space()
			if clean.len > 0 && clean.len <= 1024 {
				allow_hdrs = clean
			}
		} else if req_hdrs2 := req.header.get(.access_control_request_headers) {
			clean := req_hdrs2.replace('\r', '').replace('\n', '').trim_space()
			if clean.len > 0 && clean.len <= 1024 {
				allow_hdrs = clean
			}
		}
	}
	hdr.add(.access_control_allow_headers, allow_hdrs)
	wire.header_set_custom_logged(mut hdr, 'Access-Control-Expose-Headers', s1_expose_headers)
	return nhttp.new_response(
		status: .no_content
		header: hdr
	)
}

fn canonical_trace_route_template(path string) string {
	match path {
		'/ping', '/ready', '/health/ready', '/v1/consensus/select', '/health', '/',
		'/api/version', '/api/status', '/api/tags', '/api/ps', '/api/show', '/v1/model',
		'/v1/models', '/v1/chat/completions', '/v1/completions', '/v1/responses',
		'/v1/responses/input_tokens', '/v1/responses/compact', '/v1/messages', '/v1/messages/',
		'/v1/v1/messages', '/v1/v1/messages/', '/v1/messages/count_tokens',
		'/v1/messages/count_tokens/', '/v1/v1/messages/count_tokens',
		'/v1/v1/messages/count_tokens/', '/v1/embeddings', '/v1/rerank', '/v1/systemone',
		'/evaluate', '/api/system-one/config', '/v1/decisions', '/tokenize', '/v1/tokenize',
		'/detokenize', '/v1/detokenize', '/apply-template', '/v1/apply-template', '/props',
		'/v1/status', '/v1/snapshots', '/v1/kv/export', '/v1/kv/import', '/v1/kv/pivot',
		'/v1/telemetry', '/v1/prewarm', '/api/expert-heat', '/debug/kernel-coverage', '/mcp',
		'/v1/ws/prefill', '/slots', '/sleep', '/wake', '/compact', '/v1/compact',
		'/v1/cache/peek', '/v1/cache/release', '/v1/cache/clear', '/v1/answer_now',
		'/v1/admin/hibernate', '/v1/admin/trace/activity', '/v1/admin/trace/treemap',
		'/v1/admin/trace/account', '/v1/admin/trace/export', '/v1/admin/trace/toggle',
		'/v1/cache/memory', '/v1/replica/identity', '/admin/knobs', '/knobs', '/v1/knobs',
		'/admin/reallocate', '/admin/loop_count', '/loop_count', '/admin/benchmark', '/metrics',
		'/favicon.ico', '/admin', '/admin/app.js', '/admin/config-schema', '/admin/session',
		'/admin/remote-ctl/plan', '/api/events', '/admin/hosts' {
			return path
		}
		else {
			if path.starts_with('/admin/assets/') {
				return '/admin/assets/*'
			}
			if path.starts_with('/v1/models/') {
				return '/v1/models/:id'
			}
			if path.starts_with('/v1/cache/run/') {
				return '/v1/cache/run/:id'
			}
			if path.starts_with('/slots/') {
				return '/slots/:id'
			}
			if path.starts_with('/v1/responses/') {
				return '/v1/responses/:id'
			}
			if path.starts_with('/v1/image/') {
				return '/v1/image/*'
			}
			if path.starts_with('/v1/images/') {
				return '/v1/images/*'
			}
			if path.starts_with('/sdapi/') {
				return '/sdapi/*'
			}
			return '/unmatched'
		}
	}
}

fn (mut h Handler) handle_with_peer_admitted(req nhttp.Request, peer_ip string, already_admitted bool) nhttp.Response {
	h.ensure_callbacks_bound()
	raw_path := req.url.all_before('?')
	if !already_admitted {
		validate_request_path(raw_path) or {
			return infra.err_resp(.bad_request, err.msg(), 'invalid_request_path')
		}
	}
	path := if raw_path.len > 1 { raw_path.trim_right('/') } else { raw_path }
	if req.method == .options {
		return h.cors_preflight_resp(req, path)
	}
	query := if req.url.contains('?') { parse_query_params(req.url) } else { map[string]string{} }
	if !already_admitted {
		if !h.check_loopback_dns_rebinding(req, path) {
			return h.apply_cors(infra.err_resp(.forbidden, 'Forbidden: non-loopback Host/Origin on loopback-bound endpoint', 'dns_rebinding_blocked'), req, path)
		}
		auth_ok, auth_status, auth_code := h.check_scoped_auth(req, path)
		if !auth_ok {
			auth_msg := if auth_status == .forbidden {
				'Forbidden: insufficient API key scope'
			} else {
				'Unauthorized'
			}
			return h.apply_cors(infra.err_resp(auth_status, auth_msg, auth_code), req, path)
		}
		if path != '/health' && h.security_st.rate_limiter != unsafe { nil }
			&& !rate_limit_allow_client_with_state(mut h.security_st.rate_limiter, request_client_key_trusted(req, peer_ip, h.security_st.trusted_proxies), h.security_st.rate_limit_rps) {
			mut rl_resp := infra.err_resp(.too_many_requests, 'Rate limit exceeded', 'rate_limit_exceeded')
			rl_resp.header.set(.retry_after, '1')
			infra.header_add_custom_logged(mut rl_resp.header, 'X-RateLimit-Window', '1')
			infra.header_add_custom_logged(mut rl_resp.header, 'X-RateLimit-Remaining', '0')
			return h.apply_cors(rl_resp, req, path)
		}
	}
	if req.method in [.post, .put, .patch, .delete] && h.has_valid_session_cookie(req)
		&& !h.has_valid_scoped_or_master_key(req, path) {
		write_hdr := infra.header_get_custom_opt(req.header, 'X-ESV-Write').trim_space()
		if write_hdr != '1' {
			return h.apply_cors(infra.err_resp(.forbidden, 'Forbidden: X-ESV-Write: 1 header required for cookie-authenticated writes', 'csrf_header_required'), req, path)
		}
	}
	if req.method in [.post, .put, .patch, .delete] {
		req_nonce := infra.header_get_custom_opt(req.header, 'X-ESV-Nonce').trim_space()
		if req_nonce.len > 0 && !check_http_nonce_replay_with_state(mut h.security_st.nonce_replay, req_nonce) {
			return h.apply_cors(infra.err_resp(.conflict, 'Duplicate X-ESV-Nonce detected', 'replay_detected'), req, path)
		}
	}
	mut acquired_tenant_key := ''
	if h.security_st.tenant_quotas.tenants.len > 0 && path != '/health' && path != '/ping'
		&& path != '/ready' && path != '/health/ready' && path != '/favicon.ico' {
		presented := extract_presented_api_key(req)
		if presented.len == 0 {
			return h.apply_cors(infra.err_resp(.unauthorized, 'Tenant API key required', 'missing_api_key'), req, path)
		}
		dec := h.security_st.tenant_quotas.authenticate_and_acquire_at(presented, '', i64(time.sys_mono_now()))
		if !dec.allowed {
			return h.apply_cors(infra.err_resp(dec.status, 'Tenant quota or authentication rejected', dec.error_code), req, path)
		}
		acquired_tenant_key = presented
	}
	defer {
		if acquired_tenant_key.len > 0 {
			h.security_st.tenant_quotas.release_slot(acquired_tenant_key)
		}
	}
	mut lane_res := infra.LaneAdmissionReservation{
		released: true
	}
	if h.infra_st.lane_admission != unsafe { nil }
		&& path in ['/v1/chat/completions', '/v1/completions', '/v1/responses', '/v1/messages',
			'/v1/v1/messages', '/v1/decisions'] {
		if res := h.infra_st.lane_admission.admit('inference', 1) {
			lane_res = res
			if lane_res.outcome == .shed_enforced {
				return h.apply_cors(infra.err_resp(.too_many_requests, 'Inference lane overloaded', 'lane_admission_shed'), req, path)
			}
		}
	}
	defer {
		if h.infra_st.lane_admission != unsafe { nil } && !lane_res.released {
			h.infra_st.lane_admission.release(mut lane_res)
		}
	}
	if h.guest_guard_active_fn != unsafe { nil }
		&& path in ['/v1/chat/completions', '/v1/completions', '/v1/responses', '/v1/messages',
			'/v1/v1/messages', '/v1/embeddings', '/v1/rerank', '/v1/decisions'] {
		if h.guest_guard_active_fn() {
			return h.apply_cors(infra.err_resp(.service_unavailable, 'Server is sleeping; call POST /wake to resume inference', 'server_sleeping'), req, path)
		}
	}
	mut p3_st := admin.p3_compat_state(mut h.admin_st)
	if sup_resp := p3_st.check_supervisor_inference_gate(path) {
		p3_st.record_live_request(req.method.str(), path, sup_resp.status_code, 0.0)
		return h.apply_cors(sup_resp, req, path)
	}
	t0 := time.sys_mono_now()
	req_id := infra.resolve_request_id(h.infra_st.req_id_state, req)
	mut routed_req := req
	if path != '/v1/systemone' && path != '/evaluate'
		&& infra.header_get_custom_opt(routed_req.header, 'X-Request-Id').trim_space().len == 0 {
		infra.header_add_custom_logged(mut routed_req.header, 'X-Request-Id', req_id)
	}
	span_tid := sys.current_thread_id()
	route_tmpl := canonical_trace_route_template(path)
	span_id, span_start_ns := infra.live_trace_span_enter(mut h.infra_st, 'route',
		'${req.method.str()} ${route_tmpl}', span_tid)
	raw_route_resp := h.handle_route(routed_req, path, query)
	infra.live_trace_span_exit(mut h.infra_st, span_id, span_tid, span_start_ns)
	resp := infra.apply_request_id_header(h.apply_cors(raw_route_resp, req, path), req_id)
	elapsed_ms := f64(time.sys_mono_now() - t0) / 1_000_000.0
	p3_st.record_live_request(req.method.str(), path, resp.status_code, elapsed_ms)
	h.infra_st.record_api_monitor(telemetry.ApiMonitorRecord{
		request_id: req_id
		method:     req.method.str()
		path:       path
		status:     resp.status_code
		latency_ms: elapsed_ms
		ts_unix:    time.now().unix()
	})
	return infra.log_http_completion(h.infra_st.req_id_state, req, path, req_id, resp, t0)
}

fn is_strict_port(p string) bool {
	if p.len == 0 || p.len > 5 {
		return false
	}
	mut val := 0
	for b in p.bytes() {
		if b < `0` || b > `9` {
			return false
		}
		val = val * 10 + int(b - `0`)
	}
	return val >= 1 && val <= 65535
}

fn parse_loopback_host_port(host_raw string) (string, int, bool) {
	mut h := host_raw.trim_space().to_lower()
	if h.len == 0 {
		return '', -1, false
	}
	mut port := -1
	if h.starts_with('http://') {
		h = h[7..]
		port = 80
	} else if h.starts_with('https://') {
		h = h[8..]
		port = 443
	}
	if slash := h.index('/') {
		h = h[..slash]
	}
	if h.len == 0 || h.contains('@') || h.contains('?') || h.contains('#') || h.contains('\\')
		|| h.contains(' ') || h.contains('\t') {
		return '', -1, false
	}
	if h.starts_with('[') {
		rb := h.index(']') or { return '', -1, false }
		suffix := h[rb + 1..]
		if suffix.len > 0 {
			if !suffix.starts_with(':') || !is_strict_port(suffix[1..]) {
				return '', -1, false
			}
			port = suffix[1..].int()
		}
		h = h[1..rb]
	} else if h != '::1' && h != '::ffff:127.0.0.1' {
		if colon := h.index(':') {
			port_str := h[colon + 1..]
			if !is_strict_port(port_str) {
				return '', -1, false
			}
			port = port_str.int()
			h = h[..colon]
		}
	}
	if h == '::ffff:127.0.0.1' {
		h = '127.0.0.1'
	}
	if h == 'localhost.' {
		h = 'localhost'
	}
	if h == 'localhost' || h == '127.0.0.1' || h == '::1' {
		return h, port, true
	}
	return '', -1, false
}

pub fn is_loopback_host(host_raw string) bool {
	_, _, ok := parse_loopback_host_port(host_raw)
	return ok
}

pub fn (h &Handler) check_loopback_dns_rebinding(req nhttp.Request, _path string) bool {
	mut bind_host := h.opts.host.trim_space().to_lower()
	mut bind_port := -1
	bh, bp, bh_ok := parse_loopback_host_port(bind_host)
	if bh_ok {
		bind_host = bh
		bind_port = bp
	} else if bind_host == '::ffff:127.0.0.1' {
		bind_host = '127.0.0.1'
	}
	is_loopback_bind := bind_host == '127.0.0.1' || bind_host == 'localhost' || bind_host == '::1'
	if !is_loopback_bind {
		return true
	}
	mut h_port := -1
	if host_hdr := req.header.get(.host) {
		_, parsed_hp, ok := parse_loopback_host_port(host_hdr)
		if !ok {
			return false
		}
		h_port = parsed_hp
		if bind_port > 0 {
			eff_h_port := if h_port > 0 { h_port } else { 80 }
			if eff_h_port != bind_port {
				return false
			}
		}
	} else if req.version == .v1_1 {
		return false
	}
	if orig_hdr := req.header.get(.origin) {
		_, o_port, ok := parse_loopback_host_port(orig_hdr)
		if !ok {
			return false
		}
		if bind_port > 0 && o_port > 0 && o_port != bind_port {
			return false
		}
		if h_port > 0 && o_port > 0 && o_port != h_port {
			return false
		}
	}
	return true
}

fn (h &Handler) has_llm_backend() bool {
	if h.opts.forward_fn != none || h.opts.infer_fn != none || h.opts.dry_run {
		return true
	}
	return h.opts.model != unsafe { nil } && h.opts.model.active_arch.family != .embedding_gemma2
}

fn health_hardware_json(tel_vram_used u64, tel_vram_total u64) string {
	hw := sys.probe_hardware_resources_cached('/', 2000)
	vram_total := if hw.gpu_vram_total_bytes > 0 { hw.gpu_vram_total_bytes } else { tel_vram_total }
	vram_free := if hw.gpu_vram_total_bytes > 0 {
		hw.gpu_vram_free_bytes
	} else if tel_vram_total >= tel_vram_used {
		tel_vram_total - tel_vram_used
	} else {
		u64(0)
	}
	gc := sys.read_host_gc_usage()
	denials, _, _ := sys.host_ram_guard_stats()
	return '{"host_ram_total_bytes":${hw.host_ram_total_bytes},"host_ram_available_bytes":${hw.host_ram_available_bytes},"effective_available_bytes":${hw.effective_available_bytes},"allocatable_bytes":${hw.allocatable_bytes},"reserve_headroom_bytes":${hw.reserve_headroom_bytes},"inflight_reserved_bytes":${hw.inflight_reserved_bytes},"pinned_live_bytes":${hw.pinned_live_bytes},"process_rss_bytes":${hw.process_rss_bytes},"gc_heap_bytes":${gc.heap_bytes},"gc_free_bytes":${gc.free_bytes},"gc_unmapped_bytes":${gc.unmapped_bytes},"cgroup_active":${hw.cgroup_active},"cgroup_limit_bytes":${hw.cgroup_limit_bytes},"cgroup_high_bytes":${hw.cgroup_high_bytes},"cgroup_max_bytes":${hw.cgroup_max_bytes},"gpu_vram_free_bytes":${vram_free},"gpu_vram_total_bytes":${vram_total},"disk_free_bytes":${hw.disk_free_bytes},"bottleneck":${infra.jstr(hw.bottleneck.str())},"host_ram_guard_denials_total":${denials}}'
}

pub fn (mut h Handler) handle_route(req nhttp.Request, path string, query map[string]string) nhttp.Response {
	h.ensure_callbacks_bound()
	if req.method == .trace || req.method == .connect {
		return infra.err_resp(.method_not_allowed, 'Method ${req.method.str()} is not allowed', 'method_not_allowed')
	}
	infra.live_trace_record_hit(mut h.infra_st, 'route',
		'${req.method.str()} ${canonical_trace_route_template(path)}')
	match path {
		'/ping' {
			return h.handle_ping(req)
		}
		'/ready', '/health/ready' {
			return h.handle_health_readiness(req)
		}
		'/v1/consensus/select' {
			return h.handle_consensus_select(req)
		}
		'/health' {
			if req.method != .get && req.method != .head {
				return infra.err_resp(.method_not_allowed, 'GET or HEAD required on /health', 'method_not_allowed')
			}
			if h.security_st.scoped_auth.is_configured() || h.has_named_admin_keys() {
				if !h.has_valid_scoped_or_master_key(req, '/health') {
					return infra.json_resp(.ok, '{"status":"ok"}')
				}
			} else if h.active_api_key().len > 0 && !h.has_valid_api_key(req) {
				return infra.json_resp(.ok, '{"status":"ok"}')
			}
			cfg := h.cfg_store.snapshot()
			h.metrics.mu.@lock()
			active := h.metrics.active_jobs
			h_req_tot := h.metrics.requests_total
			h_hook_acc := h.metrics.hook_accepted_draft
			h_hook_prop := h.metrics.hook_proposed_draft
			h_df_drafts := h.metrics.dflash_drafts_total
			h_df_ctx := h.metrics.dflash_ctx_kv_appends_total
			h.metrics.mu.unlock()
			h_tel := h.get_telemetry_snapshot()
			h_sched_m := h_tel.sched_m
			h_alarm_sched_m := infra_to_sched_metrics(&h_sched_m)
			h_alarms := h.collect_wiring_alarms(&cfg, &h_alarm_sched_m, h_req_tot,
				h_hook_acc + h_sched_m.acc_a, h_hook_prop + h_sched_m.acc_w, h_df_drafts,
				h_df_ctx, h_tel.eager_fallback)
			has_vision := h.opts.model != unsafe { nil } && h.opts.model.has_vision_encoder()
			mut caps := []string{}
			if h.has_llm_backend() {
				caps << '"chat_completions"'
				caps << '"completions"'
				caps << '"responses"'
				caps << '"anthropic_messages"'
			}
			caps << '"streaming_sse"'
			caps << '"prompt_progress"'
			caps << '"prompt_logprobs"'
			caps << '"timings"'
			caps << '"tool_calling"'
			caps << '"structured_outputs"'
			caps << '"ollama_discovery"'
			caps << '"loopcd_override"'
			if has_vision {
				caps << '"vision"'
			}
			if image_routes.image_engine_is_active(mut h.image_st) {
				caps << '"image_gen"'
			}
			mut ol_valid := false
			mut ol_start_ticks := u64(0)
			if h.owner != unsafe { nil } {
				pid := h.owner.process_identity()
				ol_valid = pid.valid
				ol_start_ticks = pid.start_ticks
			}
			return infra.json_resp(.ok, '{"status":"ok","served_name":${infra.jstr(cfg.served_name)},"epoch":${cfg.epoch},"active_jobs":${active},"sched_owner":"${h.owner_mode.mode_str()}","owner_loop_proc_identity_valid":${ol_valid},"owner_loop_proc_start_ticks":${ol_start_ticks},"eager_fallback":${h_tel.eager_fallback},"wiring_alarms_total":${h_alarms.len},"wiring_alarms":${admin.wiring_alarms_json(h_alarms)},"image_engine":${image_routes.image_engine_health_json(mut h.image_st)},"hardware":${health_hardware_json(h_tel.cuda_vram_used_bytes, h_tel.cuda_vram_total_bytes)},"capabilities":[${caps.join(',')}]}')
		}
		'/' {
			return h.handle_ollama_root(req)
		}
		'/api/version' {
			return h.handle_ollama_version(req)
		}
		'/api/status' {
			return h.handle_ollama_status(req)
		}
		'/api/tags' {
			return h.handle_ollama_tags(req)
		}
		'/api/ps' {
			return h.handle_ollama_ps(req)
		}
		'/api/show' {
			return h.handle_ollama_show(req)
		}
		'/v1/model' {
			if req.method != .get && req.method != .head {
				return infra.err_resp(.method_not_allowed, 'GET or HEAD required on /v1/model', 'method_not_allowed')
			}
			cfg := h.cfg_store.snapshot()
			anth_caps := anthropic.anthropic_capabilities_fields_json()
			return infra.json_resp(.ok, '{"id":${infra.jstr(cfg.served_name)},"object":"model","owned_by":"engine-synthesis",${anth_caps},"parameters":{"max_seq_len":${cfg.max_seq_len},"max_batch_size":${cfg.max_batch_size},"vram_reserve_gib":${cfg.vram_reserve_gib:.2f},"cache_mode":${infra.jstr(h.opts.cache_mode)},"page_size":${cfg.page_size},"chunk_size":${cfg.chunk_size},"draft_tokens":${cfg.draft_tokens},"hybrid_tokens":${cfg.hybrid_tokens},"loop_passes":${cfg.loop_passes},"sealkv_enabled":${cfg.sealkv_enabled},"xpool_reclaim":${cfg.xpool_reclaim},"cow_snapshots":${cfg.cow_snapshots},"gdn_staged":${cfg.gdn_staged}}}')
		}
		'/v1/models' {
			if req.method != .get && req.method != .head {
				return infra.err_resp(.method_not_allowed, 'GET or HEAD required on /v1/models', 'method_not_allowed')
			}
			cfg := h.cfg_store.snapshot()
			created := time.now().unix()
			has_vision := h.opts.model != unsafe { nil } && h.opts.model.has_vision_encoder()
			s1_models := openai.system_one_models_catalog_json_with_vision(&cfg, has_vision)
			anth_caps := anthropic.anthropic_capabilities_fields_json()
			return infra.json_resp(.ok, '{"object":"list","data":[{"id":${infra.jstr(cfg.served_name)},"object":"model","created":${created},"owned_by":"engine-synthesis","max_model_len":${cfg.max_seq_len},${anth_caps},"parameters":{"max_seq_len":${cfg.max_seq_len},"max_batch_size":${cfg.max_batch_size},"cache_mode":${infra.jstr(h.opts.cache_mode)},"loop_passes":${cfg.loop_passes},"draft_tokens":${cfg.draft_tokens},"hybrid_tokens":${cfg.hybrid_tokens}}}],"models":${s1_models}}')
		}
		'/v1/chat/completions' {
			if req.method == .post && !h.has_llm_backend() {
				return infra.err_resp(.service_unavailable, 'LLM inference backend is not enabled on this server', 'llm_backend_unavailable')
			}
			return h.handle_chat_completions(req)
		}
		'/v1/completions' {
			if req.method == .post && !h.has_llm_backend() {
				return infra.err_resp(.service_unavailable, 'LLM inference backend is not enabled on this server', 'llm_backend_unavailable')
			}
			return h.handle_completions(req)
		}
		'/v1/responses' {
			if req.method == .post && !h.has_llm_backend() {
				return infra.responses_err(.service_unavailable, 'LLM inference backend is not enabled on this server', 'api_error', '', 'llm_backend_unavailable')
			}
			return h.handle_responses(req)
		}
		'/v1/responses/input_tokens' {
			return h.handle_responses_input_tokens(req)
		}
		'/v1/responses/compact' {
			if req.method == .post && !h.has_llm_backend() {
				return infra.responses_err(.service_unavailable, 'LLM inference backend is not enabled on this server', 'api_error', '', 'llm_backend_unavailable')
			}
			return h.handle_responses_compact(req)
		}
		'/v1/messages', '/v1/messages/', '/v1/v1/messages', '/v1/v1/messages/' {
			if req.method == .post && !h.has_llm_backend() {
				return anthropic.anthropic_err_resp(.service_unavailable, 'api_error', 'LLM inference backend is not enabled on this server')
			}
			return h.handle_anthropic_messages(req)
		}
		'/v1/messages/count_tokens', '/v1/messages/count_tokens/', '/v1/v1/messages/count_tokens', '/v1/v1/messages/count_tokens/' {
			return h.handle_anthropic_count_tokens(req)
		}
		'/v1/embeddings' {
			return h.handle_embeddings(req)
		}
		'/v1/rerank' {
			return h.handle_rerank(req)
		}
		'/v1/systemone', '/evaluate' {
			return h.handle_system_one(req)
		}
		'/api/system-one/config' {
			return h.handle_system_one_config(req)
		}
		'/v1/decisions' {
			return h.handle_openai_decisions(req)
		}
		'/tokenize', '/v1/tokenize' {
			return h.handle_tokenize(req)
		}
		'/detokenize', '/v1/detokenize' {
			return h.handle_detokenize(req)
		}
		'/apply-template', '/v1/apply-template' {
			return h.handle_apply_template(req)
		}
		'/props', '/v1/status' {
			return h.handle_props_status(req)
		}
		'/v1/snapshots' {
			return h.handle_snapshots(req, query)
		}
		'/v1/kv/export' {
			return h.handle_kv_export(req)
		}
		'/v1/kv/import' {
			return h.handle_kv_import(req)
		}
		'/v1/kv/pivot' {
			return h.handle_kv_pivot(req)
		}
		'/v1/telemetry' {
			return h.handle_telemetry(req)
		}
		'/v1/prewarm' {
			if req.method == .post && !h.has_llm_backend() {
				return infra.err_resp(.service_unavailable, 'LLM inference backend is not enabled on this server', 'llm_backend_unavailable')
			}
			return h.handle_prewarm(req)
		}
		'/api/expert-heat' {
			if req.method != .get {
				return infra.err_resp(.method_not_allowed, 'GET required on /api/expert-heat', 'method_not_allowed')
			}
			mut body := if h.admin_st.expert_heat != unsafe { nil } {
				h.admin_st.expert_heat.to_json(16)
			} else {
				'{"num_layers":0,"num_experts":0,"total_routes":0,"top_experts":[],"layer_entropy":[]}'
			}
			mut map_metrics := '"layer_imbalance":[],"layer_entropy_norm":[]'
			if h.admin_st.expert_heat_map != unsafe { nil } {
				map_metrics = expert_heatmap_metrics_json(h.admin_st.expert_heat_map)
			}
			if body.ends_with('}') {
				body = '${body[..body.len - 1]},${map_metrics}}'
			}
			return infra.json_resp(.ok, body)
		}
		'/debug/kernel-coverage' {
			if req.method != .get {
				return infra.err_resp(.method_not_allowed, 'GET required on /debug/kernel-coverage', 'method_not_allowed')
			}
			base_body := if h.admin_st.kernel_watchdog != unsafe { nil } {
				h.admin_st.kernel_watchdog.to_json()
			} else {
				'{"status":"ok","graph_hits":0,"graph_misses":0,"graph_hit_rate":0.0000,"eager_fallbacks":0,"vision_calls":0,"disk_restores":0,"faulted_jobs":0}'
			}
			h.metrics.mu.@lock()
			sf := h.metrics.step_fwd_us
			sc := h.metrics.step_commit_us
			sa := h.metrics.step_aux_us
			sd := h.metrics.step_draft_us
			h.metrics.mu.unlock()
			flags_json := '"kernel_flags":{"deterministic":${scheduler.gpu_get_deterministic_mode()},"moe_ballot_verify":${scheduler.gpu_get_moe_ballot_verify_enabled() != 0},"moe_lda":${scheduler.gpu_get_moe_lda_enabled() != 0},"nvfp4_4over6":${scheduler.gpu_get_nvfp4_4over6_enabled() != 0},"prefill_nvfp4":${scheduler.gpu_get_prefill_nvfp4_enabled() != 0}},"step_us":{"fwd":${sf:.1f},"commit":${sc:.1f},"aux":${sa:.1f},"draft":${sd:.1f}}'
			body := if base_body.ends_with('}') {
				'${base_body[..base_body.len - 1]},${flags_json}}'
			} else {
				base_body
			}
			return infra.json_resp(.ok, body)
		}
		'/mcp' {
			return h.handle_mcp(req)
		}
		'/v1/ws/prefill' {
			ws_out := openai.handle_ws_prefill_message(mut h.openai_st, req.data)
			if ws_out.contains('"error"') {
				return infra.json_resp(.bad_request, ws_out)
			}
			return infra.json_resp(.ok, ws_out)
		}
		'/slots' {
			return h.handle_slots_list(req)
		}
		'/sleep' {
			return h.handle_sleep(req)
		}
		'/wake' {
			return h.handle_wake(req)
		}
		'/compact', '/v1/compact' {
			return h.handle_compact_continuation(req)
		}
		'/v1/cache/peek' {
			return h.handle_cache_peek(req)
		}
		'/v1/cache/release' {
			return h.handle_cache_release(req)
		}
		'/v1/cache/clear' {
			return h.handle_cache_clear(req)
		}
		'/v1/answer_now' {
			return h.handle_answer_now(req)
		}
		'/v1/admin/hibernate' {
			return h.handle_admin_hibernate(req)
		}
		'/v1/admin/trace/activity' {
			return h.handle_admin_trace_activity(req, query)
		}
		'/v1/admin/trace/treemap' {
			return h.handle_admin_trace_treemap(req, query)
		}
		'/v1/admin/trace/account' {
			return h.handle_admin_trace_account(req, query)
		}
		'/v1/admin/trace/export' {
			return h.handle_admin_trace_export(req, query)
		}
		'/v1/admin/trace/toggle' {
			return h.handle_admin_trace_toggle(req)
		}
		'/v1/cache/memory' {
			return h.handle_cache_memory(req)
		}
		'/v1/replica/identity' {
			return h.handle_replica_identity_v2(req)
		}
		'/admin/knobs', '/knobs', '/v1/knobs' {
			if req.method == .post {
				m := infra.decode_json_object(req.data) or {
					return infra.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
				}
				mut updates := map[string]string{}
				for k, v in m {
					updates[k] = v.str()
				}
				ep := h.apply_knobs_and_sync(updates) or {
					return knob_err_resp('${err}')
				}
				return infra.json_resp(.ok, '{"ok":true,"epoch":${ep}}')
			}
			if req.method != .get && req.method != .head {
				return infra.err_resp(.method_not_allowed, 'GET, HEAD, or POST required on ${path}', 'method_not_allowed')
			}
			cfg := h.cfg_store.snapshot()
			return infra.json_resp(.ok, cfg.knobs_json(true))
		}
		'/admin/reallocate' {
			if req.method != .post {
				return infra.err_resp(.method_not_allowed, 'POST required on /admin/reallocate', 'method_not_allowed')
			}
			m := infra.decode_json_object(req.data) or {
				return infra.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
			}
			mut req_batch := if v := m['max_batch_size'] { v.int() } else { 0 }
			req_seq := if v := m['max_seq_len'] { v.int() } else { 0 }
			req_total_kv := if v := m['total_kv_tokens'] { v.i64() } else { i64(-1) }
			has_reserve := 'vram_reserve_gib' in m
			req_reserve := if v := m['vram_reserve_gib'] { v.f64() } else { -1.0 }
			// Drain active requests (up to 5s) via drain_ch notification (no sleep poll).
			deadline := time.sys_mono_now() + 5_000_000_000
			for {
				h.metrics.mu.@lock()
				active := h.metrics.active_jobs
				h.metrics.mu.unlock()
				if active == 0 {
					break
				}
				rem_ns := deadline - time.sys_mono_now()
				if rem_ns <= 0 {
					return infra.err_resp(.conflict, 'Active requests did not drain within 5s (${active} active)', 'busy')
				}
				select {
					_ := <-h.infra_st.drain_ch {
					}
					time.Duration(rem_ns) {
						h.metrics.mu.@lock()
						still_active := h.metrics.active_jobs
						h.metrics.mu.unlock()
						if still_active > 0 {
							return infra.err_resp(.conflict, 'Active requests did not drain within 5s (${still_active} active)', 'busy')
						}
						break
					}
				}
			}
			mut resp := nhttp.Response{}
			mut resp_ptr := &resp
			mut cs_ref := h.cfg_store
			mut mdl_ref := h.opts.model
			mut pt_ref := h.pt
			mut sched_ref := h.sched
			mut metrics_ref := h.metrics
			h.run_serialized(fn [mut cs_ref, mut mdl_ref, mut pt_ref, mut sched_ref, mut metrics_ref, has_reserve, req_reserve, req_batch, req_seq, req_total_kv, mut resp_ptr] () {
				metrics_ref.mu.@lock()
				recheck := metrics_ref.active_jobs
				metrics_ref.mu.unlock()
				if recheck != 0 {
					unsafe {
						*resp_ptr = infra.err_resp(.conflict, 'Active requests did not drain (${recheck} active)', 'busy')
					}
					return
				}
				prev_cfg := cs_ref.snapshot()
				mut cand_cfg := prev_cfg
				cand_cfg.graph_buckets = prev_cfg.graph_buckets.clone()
				mut eff_batch := req_batch
				if has_reserve {
					cand_cfg.vram_reserve_gib = req_reserve
					config.validate_config(cand_cfg) or {
						unsafe {
							*resp_ptr = knob_err_resp('${err}')
						}
						return
					}
					if eff_batch <= 0 && mdl_ref != unsafe { nil } {
						kv_for_calc := if req_total_kv > 0 {
							req_total_kv
						} else {
							config.total_context_tokens(cand_cfg)
						}
						eff_batch = mdl_ref.dynamic_slots_for_reserve(req_reserve, kv_for_calc)
					}
				}
				if eff_batch > 0 {
					cand_cfg.max_batch_size = eff_batch
					cand_cfg.contexts = eff_batch
				}
				if req_seq > 0 {
					cand_cfg.max_seq_len = req_seq
				}
				if req_total_kv >= 0 {
					cand_cfg.total_kv_tokens = req_total_kv
				}
				config.validate_config(cand_cfg) or {
					unsafe {
						*resp_ptr = knob_err_resp('${err}')
					}
					return
				}
				// Transactional commit: perform GPU reallocation BEFORE mutating
				// live ConfigStore, page table, or radix cache so concurrent readers
				// never observe a torn/uncommitted configuration and failures leave
				// ConfigStore / scheduler / arena completely unchanged.
				mut reallocated_gpu := false
				if mdl_ref != unsafe { nil } {
					rc_sync := scheduler.gpu_stream_synchronize(mdl_ref.streams.compute)
					if rc_sync != 0 {
						unsafe {
							*resp_ptr = infra.err_resp(.internal_server_error, 'GPU stream synchronize failed before reallocation (rc=${rc_sync})', 'reallocate_failed')
						}
						return
					}
					mdl_ref.reallocate_kv_gdn_arenas(cand_cfg.max_batch_size, cand_cfg.max_seq_len,
						cand_cfg.total_kv_tokens) or {
						unsafe {
							*resp_ptr = infra.err_resp(.internal_server_error, 'GPU arena reallocation failed: ${err}', 'reallocate_failed')
						}
						return
					}
					reallocated_gpu = true
				}
				cand_cfg.epoch = prev_cfg.epoch + 1
				mut next_cfg := cand_cfg
				if has_reserve && eff_batch <= 0 && req_seq <= 0 && req_total_kv < 0 {
					next_cfg = cs_ref.set_vram_reserve_gib(req_reserve) or {
						unsafe {
							*resp_ptr = knob_err_resp('${err}')
						}
						return
					}
				} else {
					cs_ref.restore_snapshot(cand_cfg)
				}
				if mdl_ref != unsafe { nil } {
					mdl_ref.cfg = next_cfg
				}
				eff_kv := config.total_context_tokens(next_cfg)
				if pt_ref != unsafe { nil } {
					ps := if pt_ref.page_size > 0 { pt_ref.page_size } else { 256 }
					new_pages := int((eff_kv + i64(ps) - 1) / i64(ps))
					pt_ref.reset(new_pages)
				}
				sched_ref.reset_radix_cache()
				unsafe {
					*resp_ptr = infra.json_resp(.ok, '{"ok":true,"reallocated_gpu":${reallocated_gpu},"epoch":${next_cfg.epoch},"max_batch_size":${next_cfg.max_batch_size},"max_seq_len":${next_cfg.max_seq_len},"total_kv_tokens":${next_cfg.total_kv_tokens},"vram_reserve_gib":${next_cfg.vram_reserve_gib:.2f},"effective_kv_tokens":${eff_kv}}')
				}
			})
			return resp
		}
		'/admin/loop_count', '/loop_count' {
			if req.method == .post {
				m := infra.decode_json_object(req.data) or {
					return infra.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
				}
				n := (m['loop_count'] or { m['loop_passes'] or { json2.Any(1) } }).str()
				ep := h.cfg_store.set_knob('loop_passes', n) or {
					return knob_err_resp('${err}')
				}
				next_cfg := h.cfg_store.snapshot()
				mut mdl_ref := h.opts.model
				h.run_serialized(fn [next_cfg, mut mdl_ref] () {
					if mdl_ref != unsafe { nil } {
						mdl_ref.cfg = next_cfg
					}
				})
				return infra.json_resp(.ok, '{"ok":true,"loop_passes":${next_cfg.loop_passes},"epoch":${ep}}')
			}
			if req.method != .get && req.method != .head {
				return infra.err_resp(.method_not_allowed, 'GET, HEAD, or POST required on ${path}', 'method_not_allowed')
			}
			return infra.json_resp(.ok, '{"loop_passes":${h.cfg_store.snapshot().loop_passes}}')
		}
		'/admin/benchmark' {
			if req.method != .get {
				return infra.err_resp(.method_not_allowed, 'GET required on /admin/benchmark', 'method_not_allowed')
			}
			cfg := h.cfg_store.snapshot()
			h.metrics.mu.@lock()
			req_tot := h.metrics.requests_total
			prompt_tot := h.metrics.prompt_tokens_total
			comp_tot := h.metrics.completion_tokens_total
			ttft_sum := h.metrics.ttft_ms_sum
			ttft_n := h.metrics.ttft_samples
			dec_sum := h.metrics.decode_ms_sum
			lp_tok := h.metrics.last_prefill_tokens
			lp_ms := h.metrics.last_prefill_ms
			lp_tps := h.metrics.last_prefill_tps
			ld_tok := h.metrics.last_decode_tokens
			ld_ms := h.metrics.last_decode_ms
			ld_tps := h.metrics.last_decode_tps
			l_ttft := h.metrics.last_ttft_ms
			tpl_ff_chunks := h.metrics.tpl_ff_chunks
			tpl_ff_toks := h.metrics.tpl_ff_tokens
			b_hook_acc := h.metrics.hook_accepted_draft
			b_hook_prop := h.metrics.hook_proposed_draft
			b_df_drafts := h.metrics.dflash_drafts_total
			b_df_ctx := h.metrics.dflash_ctx_kv_appends_total
			h.metrics.mu.unlock()
			b_tel := h.get_telemetry_snapshot()
			sched_m := infra_to_sched_metrics(&b_tel.sched_m)
			sb := b_tel.stage_breakdown
			stage_profiling_enabled := if h.opts.model != unsafe { nil } {
				sb.enabled
			} else {
				cfg.profile_stages
			}
			disk_bytes := b_tel.disk_bytes
			radix_hits := sched_m.radix_prefix_hits
			radix_toks := sched_m.radix_prefix_tokens
			radix_pages := sched_m.radix_cached_pages
			avg_ttft := if ttft_n > 0 {
				ttft_sum / f64(ttft_n)
			} else if l_ttft > 0.0 {
				l_ttft
			} else {
				0.0
			}
			avg_dec_tps := if dec_sum > 0.0 {
				f64(comp_tot) / (dec_sum / 1000.0)
			} else if ld_tps > 0.0 {
				ld_tps
			} else {
				0.0
			}
			eff_kv := config.total_context_tokens(cfg)
			b_alarms := h.collect_wiring_alarms(&cfg, &sched_m, req_tot,
				b_hook_acc + sched_m.acc_a, b_hook_prop + sched_m.acc_w, b_df_drafts, b_df_ctx,
				b_tel.eager_fallback)
			return infra.json_resp(.ok, '{"epoch":${cfg.epoch},"requests_total":${req_tot},"prompt_tokens_total":${prompt_tot},"completion_tokens_total":${comp_tot},"avg_ttft_ms":${avg_ttft:.3f},"avg_decode_tps":${avg_dec_tps:.3f},"last_prefill_tokens":${lp_tok},"last_prefill_ms":${lp_ms:.3f},"last_prefill_tps":${lp_tps:.3f},"last_decode_tokens":${ld_tok},"last_decode_ms":${ld_ms:.3f},"last_decode_tps":${ld_tps:.3f},"last_ttft_ms":${l_ttft:.3f},"radix_prefix_hits":${radix_hits},"radix_prefix_tokens":${radix_toks},"radix_cached_pages":${radix_pages},"prefix_ram_pages":${sched_m.prefix_ram_pages},"prefix_disk_pages":${sched_m.prefix_disk_pages},"prefix_ram_hits":${sched_m.prefix_ram_hits},"prefix_disk_hits":${sched_m.prefix_disk_hits},"disk_tier_bytes":${disk_bytes},"sysmem_kv_mb":${cfg.sysmem_kv_mb},"sysmem_recurrent_mb":${cfg.sysmem_recurrent_mb},"disk_cache_mb":${cfg.disk_cache_mb},"tpl_ff_chunks":${tpl_ff_chunks},"tpl_ff_tokens":${tpl_ff_toks},"photon_enabled":${cfg.photon_enabled},"draft_tokens":${cfg.draft_tokens},"ev_draft_enabled":${cfg.ev_draft_enabled},"total_kv_tokens":${eff_kv},"dflash_drafts_total":${b_df_drafts},"dflash_ctx_kv_appends_total":${b_df_ctx},"wiring_alarms_total":${b_alarms.len},"wiring_alarms":${admin.wiring_alarms_json(b_alarms)},"profile_stages":${cfg.profile_stages},"stage_profiling_enabled":${stage_profiling_enabled},"stages":{"ple_ms":${sb.ple_ms:.3f},"gr_mix_ms":${sb.gr_mix_ms:.3f},"gdn_proj_ms":${sb.gdn_proj_ms:.3f},"gdn_recur_ms":${sb.gdn_recur_ms:.3f},"qsa_proj_ms":${sb.qsa_proj_ms:.3f},"qsa_attn_ms":${sb.qsa_attn_ms:.3f},"moe_route_ms":${sb.moe_route_ms:.3f},"moe_experts_ms":${sb.moe_experts_ms:.3f},"shared_expert_ms":${sb.shared_expert_ms:.3f},"lm_head_sample_ms":${sb.lm_head_sample_ms:.3f}}}')
		}
		'/metrics' {
			mut m_resp := h.handle_metrics_with_image(req, query)
			if m_resp.status_code == 200 {
				ct := infra.header_get_opt(m_resp.header, .content_type)
				if !ct.contains('application/json') {
					m_resp.body += h.owner_loop_metrics_prometheus()
				}
			}
			return m_resp
		}
		'/favicon.ico' {
			if req.method == .get || req.method == .head {
				mut hdr := nhttp.new_header()
				hdr.set(.cache_control, 'public, max-age=86400')
				return nhttp.new_response(
					status: .no_content
					header: hdr
					body:   ''
				)
			}
			return infra.err_resp(.method_not_allowed, 'method not allowed on /favicon.ico', 'method_not_allowed')
		}
		'/admin' {
			if req.method == .get {
				mut r := infra.text_resp(.ok, 'text/html; charset=utf-8', admin.admin_html())
				r.header.set(.cache_control, 'no-cache, no-store, must-revalidate')
				return r
			}
			return infra.err_resp(.method_not_allowed, 'method not allowed on /admin', 'method_not_allowed')
		}
		'/admin/app.js' {
			if req.method == .get {
				mut r := infra.text_resp(.ok, 'application/javascript; charset=utf-8', admin.admin_js())
				r.header.set(.cache_control, 'no-cache, no-store, must-revalidate')
				return r
			}
			return infra.err_resp(.method_not_allowed, 'method not allowed on /admin/app.js', 'method_not_allowed')
		}
		'/admin/config-schema' {
			if req.method == .get {
				return infra.json_resp(.ok, config.export_config_json_schema())
			}
			return infra.err_resp(.method_not_allowed, 'method not allowed on /admin/config-schema', 'method_not_allowed')
		}
		'/admin/session' {
			if req.method != .post {
				return infra.err_resp(.method_not_allowed, 'POST required on /admin/session', 'method_not_allowed')
			}
			if req.data.trim_space().len > 0 {
				_ := infra.decode_json_object(req.data) or {
					return infra.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
				}
			}
			mut ttl_s := i64(43200)
			if raw_ttl := query['ttl_s'] {
				parsed := raw_ttl.trim_space().i64()
				if parsed >= 60 && parsed <= 86400 {
					ttl_s = parsed
				}
			}
			expires := time.now().unix() + ttl_s
			cookie := h.security_st.cookie_signer.sign_session('admin', expires) or {
				return infra.err_resp(.internal_server_error, 'session signing unavailable', 'session_unavailable')
			}
			mut r := infra.json_resp(.ok, '{"ok":true,"expires_unix":${expires}}')
			secure_attr := if h.security_st.cookie_secure { '; Secure' } else { '' }
			r.header.set(.set_cookie, 'esv_session=${cookie}; Path=/; HttpOnly; SameSite=Strict; Max-Age=${ttl_s}${secure_attr}')
			return r
		}
		'/admin/remote-ctl/plan' {
			if req.method != .get && req.method != .post {
				return infra.err_resp(.method_not_allowed, 'GET or POST required on /admin/remote-ctl/plan', 'method_not_allowed')
			}
			host := query['host'] or { '' }
			user := query['user'] or { '' }
			mut port := 22
			if raw_port := query['port'] {
				parsed := raw_port.trim_space().int()
				if parsed >= 1 && parsed <= 65535 {
					port = parsed
				}
			}
			action_raw := (query['action'] or { 'status' }).trim_space().to_lower()
			action := match action_raw {
				'status' { security.RemoteCtlAction.status }
				'health' { security.RemoteCtlAction.health }
				'reload' { security.RemoteCtlAction.reload }
				'drain' { security.RemoteCtlAction.drain }
				'version' { security.RemoteCtlAction.version }
				else {
					return infra.err_resp(.bad_request, 'unknown remote control action', 'invalid_action')
				}
			}
			argv := security.build_engine_ctl_ssh_args(host, user, port, action) or {
				return infra.err_resp(.bad_request, err.msg(), 'invalid_remote_target')
			}
			mut argv_json := []string{cap: argv.len}
			for a in argv {
				argv_json << infra.jstr(a)
			}
			return infra.json_resp(.ok, '{"ok":true,"argv":[${argv_json.join(',')}]}')
		}
		'/api/events' {
			if (h.security_st.scoped_auth.is_configured() || h.has_named_admin_keys())
				&& !h.has_valid_session_cookie(req) {
				presented := extract_presented_api_key(req)
				master_key := h.active_api_key()
				is_master := master_key.len > 0 && security.constant_time_eq(presented, master_key)
				_, _, is_named_admin_write := h.verify_named_admin_key(presented, true)
				is_scoped_admin := h.security_st.scoped_auth.is_configured()
					&& h.security_st.scoped_auth.authorize(presented, .admin)
				if !is_master && !is_named_admin_write && !is_scoped_admin {
					return infra.err_resp(.forbidden, 'Forbidden: admin scope required on /api/events',
						'insufficient_scope')
				}
			}
			return h.handle_api_events(req, query)
		}
		'/admin/hosts' {
			if req.method != .get {
				return infra.err_resp(.method_not_allowed, 'GET required on /admin/hosts', 'method_not_allowed')
			}
			cfg := h.cfg_store.snapshot()
			return infra.json_resp(.ok, parse_cluster_hosts_json(cfg.cluster_hosts))
		}
		else {
			if path.starts_with('/admin/assets/') {
				if req.method != .get {
					return infra.err_resp(.method_not_allowed, 'method not allowed on /admin/assets/', 'method_not_allowed')
				}
				rel := path['/admin/assets/'.len..]
				if rel.len == 0 || rel.starts_with('/') || rel.contains('..') || rel.contains('\\')
					|| rel.bytes().contains(u8(0)) {
					return infra.err_resp(.bad_request, 'invalid admin asset path', 'invalid_path')
				}
				asset := admin.admin_asset(rel) or {
					return infra.err_resp(.not_found, 'admin asset not found', 'not_found')
				}
				mut r := infra.text_resp(.ok, asset.content_type, asset.body)
				r.header.set(.cache_control, 'no-cache, no-store, must-revalidate')
				infra.header_add_custom_logged(mut r.header, 'X-Content-Type-Options', 'nosniff')
				return r
			}
			if path.starts_with('/v1/models/') {
				want_id := path['/v1/models/'.len..].trim_space()
				if req.method != .get {
					return infra.err_resp(.method_not_allowed, 'GET required on /v1/models/{id}', 'method_not_allowed')
				}
				cfg := h.cfg_store.snapshot()
				if want_id.len > 0 && want_id == cfg.served_name {
					created := time.now().unix()
					anth_caps := anthropic.anthropic_capabilities_fields_json()
					return infra.json_resp(.ok, '{"id":${infra.jstr(cfg.served_name)},"object":"model","created":${created},"owned_by":"engine-synthesis","max_model_len":${cfg.max_seq_len},${anth_caps}}')
				}
				return infra.err_resp(.not_found, 'Model `${want_id}` not found', 'model_not_found')
			}
			if path.starts_with('/v1/cache/run/') {
				return h.handle_cache_run(req, path.all_after('/v1/cache/run/'))
			}
			if path.starts_with('/slots/') {
				slot_id_str := path.all_after('/slots/')
				if slot_id_str.len > 0 && !slot_id_str.contains('/') {
					return h.handle_slots_action(req, slot_id_str, query)
				}
			}
			if path.all_after('/v1/responses/') != path && path.starts_with('/v1/responses/') {
				id := path.all_after('/v1/responses/')
				if req.method == .get {
					return h.handle_get_response(req, id)
				}
				if req.method == .delete {
					return h.handle_delete_response(req, id)
				}
				return infra.responses_err(.method_not_allowed, 'Only GET and DELETE are defined for /v1/responses/{{id}}.', 'invalid_request_error', '', 'method_not_allowed')
			}
			if img_resp := h.try_handle_image_route(req, path, query) {
				return img_resp
			}
			if p3_resp := h.try_handle_p3_route(req, path, query) {
				return p3_resp
			}
			return infra.err_resp(.not_found, 'Unknown endpoint ${path}', 'not_found')
		}
	}
}

fn (mut h Handler) owner_loop_metrics_prometheus() string {
	if h.owner == unsafe { nil } {
		return 'es_owner_loop_proc_identity_valid 0\n'
	}
	snap := h.owner.resilience_stats_snapshot()
	pid := h.owner.process_identity()
	mut keys := snap.payload.keys()
	keys.sort()
	mut sb := strings.new_builder(256)
	for k in keys {
		v := snap.payload[k]
		sb.write_string('es_owner_loop_${k} ${v}\n')
	}
	valid_i := if pid.valid { 1 } else { 0 }
	sb.write_string('es_owner_loop_proc_identity_valid ${valid_i}\n')
	return sb.str()
}

pub fn (mut h Handler) live_cidr_rules() []security.CidrRule {
	h.mu.@lock()
	defer {
		h.mu.unlock()
	}
	return h.security_st.cidr_rules.clone()
}

fn (mut h Handler) has_metrics_token() bool {
	h.mu.@lock()
	defer {
		h.mu.unlock()
	}
	return h.security_st.token_store.metrics_token_hash.len > 0
}

fn (mut h Handler) verify_metrics_token_locked(candidate string) bool {
	h.mu.@lock()
	defer {
		h.mu.unlock()
	}
	return h.security_st.token_store.verify_metrics_token(candidate)
}

fn (mut h Handler) apply_knobs_and_sync(updates map[string]string) !u64 {
	has_metrics_tok := 'metrics_token' in updates
	mut next_metrics_empty := false
	mut next_metrics_hash := ''
	mut next_metrics_hashes := []string{}
	if has_metrics_tok {
		mut toks := []string{}
		for part in updates['metrics_token'].split(',') {
			t := part.trim_space()
			if t.len > 0 {
				toks << t
			}
		}
		if toks.len == 0 {
			next_metrics_empty = true
		} else {
			mut probe_store := security.HotTokenStore{}
			probe_store.rotate_metrics_tokens(toks) or {
				return error('invalid metrics_token update: ${err}')
			}
			next_metrics_hash = probe_store.metrics_token_hash
			next_metrics_hashes = probe_store.metrics_token_hashes
		}
	}
	has_cidrs := 'allowed_cidrs' in updates
	mut parsed_cidrs := []security.CidrRule{}
	if has_cidrs {
		parsed_cidrs = security.parse_cidr_list(updates['allowed_cidrs'].trim_space()) or {
			return error(config.tag_violation('invalid allowed_cidrs: ${err}', 'allowed_cidrs',
				'parse', '{"type":"string"}'))
		}
	}
	ep := h.cfg_store.update_knobs(updates)!
	next_cfg := h.cfg_store.snapshot()
	if has_metrics_tok || has_cidrs {
		h.mu.@lock()
		if has_metrics_tok {
			if next_metrics_empty {
				h.security_st.token_store.metrics_token_hash = ''
				h.security_st.token_store.metrics_token_hashes = []string{}
			} else {
				h.security_st.token_store.metrics_token_hash = next_metrics_hash
				h.security_st.token_store.metrics_token_hashes = next_metrics_hashes
				h.security_st.token_store.reload_count++
			}
		}
		if has_cidrs {
			h.security_st.cidr_rules = parsed_cidrs
		}
		h.mu.unlock()
	}
	mut mdl_ref := h.opts.model
	mut pt_ref := h.pt
	mut sched_ref := h.sched
	h.run_serialized(fn [next_cfg, mut mdl_ref, mut pt_ref, mut sched_ref] () {
		scheduler.gpu_set_moe_ballot_verify_enabled(if next_cfg.moe_ballot_verify_enabled {
			1
		} else {
			0
		})
		scheduler.gpu_set_nvfp4_4over6_enabled(if next_cfg.nvfp4_4over6_enabled {
			1
		} else {
			0
		})
		scheduler.gpu_set_moe_lda_enabled(if next_cfg.moe_lda_enabled { 1 } else { 0 })
		scheduler.gpu_set_pdl_enabled(if next_cfg.pdl_enabled { 1 } else { 0 })
		if pt_ref != unsafe { nil } {
			pt_ref.apply_kv_policy_config(next_cfg)
		}
		if sched_ref != unsafe { nil } {
			sched_ref.sync_runtime_knobs(next_cfg)
		}
		if mdl_ref != unsafe { nil } {
			// Always synchronize compute stream BEFORE destroying ANY CUDA graph,
			// and invalidate both graph_runner and mtp_head.step_graph on knob change.
			scheduler.gpu_stream_synchronize(mdl_ref.streams.compute)
			mdl_ref.cfg = next_cfg
			if mdl_ref.arenas != unsafe { nil } {
				mdl_ref.arenas.photon_hier.cfg.enabled = next_cfg.photon_enabled
			}
			mdl_ref.graph_runner.invalidate_captured()
			scheduler.destroy_mtp_step_graph(mut mdl_ref.mtp_head)
		}
	})
	h.refresh_telemetry_snapshot()
	infra.publish_admin_event_to(mut h.infra_st.admin_events, 'changed', '{"epoch":${ep},"source":"knobs"}')
	return ep
}

fn expert_heatmap_metrics_json(m &telemetry.ExpertHeatmap) string {
	mut imb := []string{cap: m.num_layers}
	mut ent := []string{cap: m.num_layers}
	for layer := 0; layer < m.num_layers; layer++ {
		imb << '${m.layer_imbalance_ratio(layer):.4f}'
		ent << '${m.layer_entropy_norm(layer):.4f}'
	}
	return '"layer_imbalance":[${imb.join(',')}],"layer_entropy_norm":[${ent.join(',')}]'
}

fn parse_cluster_hosts_json(raw string) string {
	trimmed := raw.trim_space()
	if trimmed.len == 0 {
		return '{"hosts":[]}'
	}
	mut items := []string{}
	for part in trimmed.split(',') {
		p := part.trim_space()
		if p.len == 0 || p.contains('\r') || p.contains('\n') {
			continue
		}
		mut label := ''
		mut url := ''
		if p.contains('=') {
			label = p.all_before('=').trim_space()
			url = p.all_after('=').trim_space()
		} else {
			url = p
			label = p.all_after('://').all_before('/')
		}
		low := url.to_lower()
		if !(low.starts_with('http://') || low.starts_with('https://')) {
			continue
		}
		if url.contains('\r') || url.contains('\n') || url.contains(' ') || label.contains('\r') || label.contains('\n') {
			continue
		}
		if label.len == 0 {
			label = url
		}
		items << '{"label":${infra.jstr(label)},"url":${infra.jstr(url)}}'
	}
	return '{"hosts":[${items.join(',')}]}'
}
