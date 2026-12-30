// Scope: Zero-hardcoded-list whole-application HTTP route dynamic contract sweep via Handler.handle().
// Targets: router_dispatch.v (handle_route), image_routes.v (try_handle_image_route),
//          compat_routes.v (try_handle_p3_route), runtime_integrations.v (try_handle_runtime_integration_route).
// Invariants: extracted route count >= 100, unauthenticated/unknown-key non-exempt routes return 401/403,
//             scoped read/inference keys default-deny higher-scope routes with 403 insufficient_scope,
//             malformed JSON POST reports exact status codes (no silent 404/405 pass on POST routes), emits ROUTE_COV.
module integration

import config
import json2
import net.http
import os
import kv.core
import server.admin
import server.http as srv_http
import server.infra
import server.security

struct RouteSourceSpec {
	filename string
	fn_sig   string
}

fn route_sweep_emit_cov(route_path string) {
	trace_path := os.getenv('ES_COV_TRACE_FILE').trim_space()
	if trace_path.len == 0 {
		return
	}
	mut f := os.open_append(trace_path) or {
		assert false, 'failed to open ES_COV_TRACE_FILE ${trace_path}: ${err.msg()}'
		return
	}
	f.writeln('ROUTE_COV ${route_path} ok') or {
		f.close()
		assert false, 'failed to write ROUTE_COV for ${route_path}: ${err.msg()}'
		return
	}
	f.close()
}

fn route_sweep_new_authed_handler(api_key string, read_key string, infer_key string) (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name:       'route-sweep-model'
		api_key:           api_key
		max_seq_len:       4096
		chunk_size:        1024
		shared_chunk_size: 512
		page_size:         256
	})
	mut pt := core.new_page_table(32, 256, true, true)
	mut scoped := security.new_scoped_api_key_store()
	scoped.register_key(read_key, [security.ApiKeyScope.read], 'sweep-read')
	scoped.register_key(infer_key, [security.ApiKeyScope.inference], 'sweep-infer')
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		dry_run:     true
		scoped_auth: scoped
	})
	return cs, h
}

fn route_sweep_req(method http.Method, url string, api_key string, body string) http.Request {
	mut hdr := http.new_header()
	if body.len > 0 {
		hdr.set(.content_type, 'application/json')
	}
	if api_key.len > 0 {
		hdr.set(.authorization, 'Bearer ${api_key}')
	}
	return http.Request{
		method: method
		url:    url
		header: hdr
		data:   body
	}
}

fn route_sweep_is_auth_exempt_get(path string) bool {
	return path in ['/health', '/ping', '/ready', '/health/ready', '/health/live', '/health/startup',
		'/admin', '/admin/app.js', '/favicon.ico'] || path.starts_with('/admin/assets/')
}

fn route_sweep_is_allowed_unavailable(resp http.Response) bool {
	if resp.status_code != 501 && resp.status_code != 503 {
		return false
	}
	root := infra.decode_json_object(resp.body) or { return false }
	err_any := root['error'] or { return false }
	if err_any !is map[string]json2.Any {
		return false
	}
	err_map := err_any.as_map()
	code_any := err_map['code'] or { return false }
	code := code_any.str().trim_space()
	return code in ['unsupported_operation', 'image_engine_unavailable', 'prompt_assist_unconfigured']
}

fn route_sweep_status_acceptable(resp http.Response) bool {
	return resp.status_code < 500 || route_sweep_is_allowed_unavailable(resp)
}

fn route_sweep_body_leak_marker(body string) string {
	low := body.to_lower()
	markers := [
		'/home/',
		'/root/',
		'/data/',
		'/etc/',
		'/var/',
		'/proc/',
		'traceback (most recent call last)',
		'stack trace',
		'panicked at',
		'panic:',
		'goroutine ',
	]
	for m in markers {
		if low.contains(m) {
			return m
		}
	}
	return ''
}

fn route_sweep_append_unique(mut routes []string, mut seen map[string]bool, raw string, is_prefix bool) {
	trimmed := raw.trim_space()
	if trimmed.len == 0 || !trimmed.starts_with('/') {
		return
	}
	normalized := if is_prefix && trimmed.len > 1 && trimmed.ends_with('/') {
		'${trimmed}sweep-test-id'
	} else {
		trimmed
	}
	if normalized !in seen {
		seen[normalized] = true
		routes << normalized
	}
}

fn route_sweep_extract_single_quoted_paths(line string) []string {
	mut out := []string{}
	mut i := 0
	for i < line.len {
		ch := line[i]
		// Skip single-line comments.
		if ch == `/` && i + 1 < line.len && line[i + 1] == `/` {
			break
		}
		if ch == `'` {
			start := i + 1
			mut j := start
			for j < line.len && line[j] != `'` {
				j++
			}
			if j < line.len {
				lit := line[start..j]
				if lit.starts_with('/') {
					out << lit
				}
				i = j + 1
				continue
			}
		}
		i++
	}
	return out
}

fn route_sweep_brace_delta_outside_strings(line string) int {
	mut delta := 0
	mut in_sq := false
	mut in_dq := false
	mut i := 0
	for i < line.len {
		ch := line[i]
		if !in_sq && !in_dq && ch == `/` && i + 1 < line.len && line[i + 1] == `/` {
			break
		}
		if ch == `\\` && (in_sq || in_dq) {
			i += 2
			continue
		}
		if ch == `'` && !in_dq {
			in_sq = !in_sq
		} else if ch == `"` && !in_sq {
			in_dq = !in_dq
		} else if !in_sq && !in_dq {
			if ch == `{` {
				delta++
			} else if ch == `}` {
				delta--
			}
		}
		i++
	}
	return delta
}

fn route_sweep_extract_from_file(full_path string, fn_sig string, mut routes []string, mut seen map[string]bool) {
	content := os.read_file(full_path) or {
		panic('failed to read ${full_path}: ${err.msg()}')
	}
	lines := content.split_into_lines()
	mut in_fn := false
	mut in_match := false
	mut match_depth := 0
	mut in_else := false
	mut else_depth := 0
	mut collecting_arm := false

	for raw_line in lines {
		line := raw_line.trim_space()
		if !in_fn {
			if raw_line.contains(fn_sig) {
				in_fn = true
			}
			continue
		}
		if !in_match {
			if line.starts_with('match path') && line.contains('{') {
				in_match = true
				match_depth = 1
			}
			continue
		}
		delta := route_sweep_brace_delta_outside_strings(line)
		if !in_else && match_depth == 1 {
			if line.starts_with('else {') || line == 'else{' {
				in_else = true
				else_depth = match_depth + delta
				match_depth += delta
				collecting_arm = false
				continue
			}
			if line.starts_with("'/") || collecting_arm {
				head := if line.contains('{') { line.all_before('{') } else { line }
				for lit in route_sweep_extract_single_quoted_paths(head) {
					route_sweep_append_unique(mut routes, mut seen, lit, false)
				}
				collecting_arm = !line.contains('{')
			}
		} else if in_else && line.contains("starts_with('/") {
			mut rem := line
			for {
				idx := rem.index("starts_with('/") or { break }
				after := rem[idx + "starts_with('".len..]
				end_q := after.index("'") or { break }
				route_sweep_append_unique(mut routes, mut seen, after[..end_q], true)
				rem = after[end_q + 1..]
			}
		}
		match_depth += delta
		if in_else && match_depth < else_depth {
			in_else = false
		}
		if match_depth <= 0 {
			break
		}
	}
	assert in_fn, 'function signature "${fn_sig}" not found in ${full_path}'
	assert in_match, 'match path block not found in "${fn_sig}" inside ${full_path}'
}

fn route_sweep_collect_all_routes() []string {
	server_dir := os.join_path(os.dir(os.dir(@FILE)), 'server')
	specs := [
		RouteSourceSpec{
			filename: 'http/router_dispatch.v'
			fn_sig:   'fn (mut h Handler) handle_route('
		},
		RouteSourceSpec{
			filename: 'image_routes/image_routes.v'
			fn_sig:   'pub fn (mut irh ImageRoutesHandler) try_handle_image_route('
		},
		RouteSourceSpec{
			filename: 'admin/compat_routes.v'
			fn_sig:   'pub fn (mut a AdminHandler) try_handle_p3_route('
		},
		RouteSourceSpec{
			filename: 'infra/runtime_integrations.v'
			fn_sig:   'pub fn (mut infra_st ServerInfraState) try_handle_runtime_integration_route('
		},
	]
	mut routes := []string{}
	mut seen := map[string]bool{}
	for spec in specs {
		full_path := os.join_path(server_dir, spec.filename)
		route_sweep_extract_from_file(full_path, spec.fn_sig, mut routes, mut seen)
	}
	assert routes.len >= 100, 'expected >= 100 dynamically extracted routes, got ${routes.len}'
	return routes
}

fn route_sweep_check_scoped_deny(mut h srv_http.Handler, method http.Method, route string, key string, label string, mut failures []string) bool {
	resp := h.handle(route_sweep_req(method, route, key, ''))
	if resp.status_code != 403 {
		snippet := resp.body.replace('\n', ' ').trim_space()
		failures << 'SCOPED_${label} ${method.str()} ${route} -> ${resp.status_code} (expected 403) body=${snippet}'
		return false
	}
	if !resp.body.contains('insufficient_scope') {
		snippet := resp.body.replace('\n', ' ').trim_space()
		failures << 'SCOPED_${label} ${method.str()} ${route} -> 403 MISSING_INSUFFICIENT_SCOPE body=${snippet}'
		return false
	}
	leak := route_sweep_body_leak_marker(resp.body)
	if leak.len > 0 {
		failures << 'SCOPED_${label} ${method.str()} ${route} -> 403 LEAK_MARKER=${leak}'
		return false
	}
	return true
}

fn test_dynamic_http_routes_auth_malformed_and_methods_sweep() {
	routes := route_sweep_collect_all_routes()
	eprintln('[route-sweep] extracted ${routes.len} unique routes from dispatchers')

	api_key := 'sweep-secret-key-012345'
	read_key := 'sweep-read-key-012345'
	infer_key := 'sweep-infer-key-012345'
	bogus_key := 'sweep-bogus-key-012345'
	_, mut h := route_sweep_new_authed_handler(api_key, read_key, infer_key)
	defer { h.close_resources() }

	mut auth_failures := []string{}
	mut scoped_failures := []string{}
	mut malformed_failures := []string{}
	mut method_failures := []string{}

	mut scoped_read_denied := 0
	mut scoped_infer_denied := 0
	mut post_status_counts := map[int]int{}
	mut post_404_routes := []string{}
	mut post_405_routes := []string{}
	mut post_bad_json_rejected := 0

	asset_paths := admin.admin_asset_paths()
	assert asset_paths.len > 0, 'admin.admin_asset_paths() must be non-empty'
	real_admin_asset_route := '/admin/assets/${asset_paths[0]}'

	for route in routes {
		// 1. Unauthenticated and unknown-key GET checks.
		probe_get_route := if route == '/admin/assets/sweep-test-id' {
			real_admin_asset_route
		} else {
			route
		}
		unauth_resp := h.handle(route_sweep_req(.get, probe_get_route, '', ''))
		mut unauth_ok := true
		if route_sweep_is_auth_exempt_get(route) {
			if route == '/admin/assets/sweep-test-id' {
				if unauth_resp.status_code != 200 {
					unauth_ok = false
					auth_failures << 'EXEMPT ${probe_get_route} -> ${unauth_resp.status_code} (expected 200)'
				}
				miss_resp := h.handle(route_sweep_req(.get, route, '', ''))
				if miss_resp.status_code != 404 {
					unauth_ok = false
					auth_failures << 'EXEMPT_MISS ${route} -> ${miss_resp.status_code} (expected 404)'
				}
			} else if unauth_resp.status_code >= 400 {
				unauth_ok = false
				auth_failures << 'EXEMPT ${route} -> ${unauth_resp.status_code} (expected < 400)'
			}
		} else {
			if unauth_resp.status_code != 401 && unauth_resp.status_code != 403 {
				unauth_ok = false
				auth_failures << 'UNAUTH ${route} -> ${unauth_resp.status_code} (expected 401/403)'
			}
			bogus_resp := h.handle(route_sweep_req(.get, route, bogus_key, ''))
			if bogus_resp.status_code != 401 {
				unauth_ok = false
				auth_failures << 'BOGUS_KEY ${route} -> ${bogus_resp.status_code} (expected 401)'
			}
		}

		// 1b. Scoped-key default-deny checks (read-only and inference keys must not access higher scopes).
		mut scoped_ok := true
		if !route_sweep_is_auth_exempt_get(route) {
			get_scope := security.required_scope_for_route('GET', route)
			if get_scope != .read {
				scoped_read_denied++
				if !route_sweep_check_scoped_deny(mut h, .get, route, read_key, 'READ', mut
					scoped_failures)
				{
					scoped_ok = false
				}
			}
			if get_scope == .admin {
				scoped_infer_denied++
				if !route_sweep_check_scoped_deny(mut h, .get, route, infer_key, 'INFER', mut
					scoped_failures)
				{
					scoped_ok = false
				}
			}
		}
		post_scope := security.required_scope_for_route('POST', route)
		if post_scope != .read {
			scoped_read_denied++
			if !route_sweep_check_scoped_deny(mut h, .post, route, read_key, 'READ', mut
				scoped_failures)
			{
				scoped_ok = false
			}
		}
		if post_scope == .admin {
			scoped_infer_denied++
			if !route_sweep_check_scoped_deny(mut h, .post, route, infer_key, 'INFER', mut
				scoped_failures)
			{
				scoped_ok = false
			}
		}
		del_scope := security.required_scope_for_route('DELETE', route)
		if del_scope == .admin {
			scoped_read_denied++
			if !route_sweep_check_scoped_deny(mut h, .delete, route, read_key, 'READ', mut
				scoped_failures)
			{
				scoped_ok = false
			}
			scoped_infer_denied++
			if !route_sweep_check_scoped_deny(mut h, .delete, route, infer_key, 'INFER', mut
				scoped_failures)
			{
				scoped_ok = false
			}
		}

		// 2. Authenticated malformed JSON POST check (track exact status codes).
		mut malformed_ok := true
		if !route.starts_with('/tool-media/') {
			bad_post_resp := h.handle(route_sweep_req(.post, route, api_key, '{not valid json'))
			st := bad_post_resp.status_code
			post_status_counts[st] = (post_status_counts[st] or { 0 }) + 1
			if st == 404 {
				post_404_routes << route
			} else if st == 405 {
				post_405_routes << route
			} else if st == 400 || st == 415 || st == 422 {
				post_bad_json_rejected++
			}
			if route == '/mcp' {
				if st != 200 {
					malformed_ok = false
					snippet := bad_post_resp.body.replace('\n', ' ').trim_space()
					malformed_failures << 'POST ${route} -> ${st} EXPECTED_JSONRPC_200 body=${snippet}'
				} else if root := infra.decode_json_object(bad_post_resp.body) {
					jsonrpc_ver := (root['jsonrpc'] or { json2.Any('') }).str()
					err_any := root['error'] or { json2.Any(json2.Null{}) }
					err_code := if err_any is map[string]json2.Any {
						(err_any.as_map()['code'] or { json2.Any(0) }).int()
					} else {
						0
					}
					if jsonrpc_ver != '2.0' || err_code != -32700 {
						malformed_ok = false
						snippet := bad_post_resp.body.replace('\n', ' ').trim_space()
						malformed_failures << 'POST ${route} -> 200 EXPECTED_JSONRPC_PARSE_ERROR(-32700) body=${snippet}'
					} else {
						post_bad_json_rejected++
					}
				} else {
					malformed_ok = false
					snippet := bad_post_resp.body.replace('\n', ' ').trim_space()
					malformed_failures << 'POST ${route} -> 200 INVALID_JSONRPC_RESPONSE body=${snippet}'
				}
			} else if st == 404 {
				malformed_ok = false
				snippet := bad_post_resp.body.replace('\n', ' ').trim_space()
				malformed_failures << 'POST ${route} -> 404 UNEXPECTED_NOT_FOUND_ON_EXTRACTED_ROUTE body=${snippet}'
			} else if st == 405 {
				get_check := h.handle(route_sweep_req(.get, route, api_key, ''))
				del_check := h.handle(route_sweep_req(.delete, route, api_key, ''))
				if !bad_post_resp.body.contains('method_not_allowed') {
					malformed_ok = false
					snippet := bad_post_resp.body.replace('\n', ' ').trim_space()
					malformed_failures << 'POST ${route} -> 405 MISSING_METHOD_NOT_ALLOWED_CODE body=${snippet}'
				} else if get_check.status_code == 405 && del_check.status_code == 405 {
					malformed_ok = false
					malformed_failures << 'POST ${route} -> 405 AND GET -> 405 AND DELETE -> 405 (NO_METHOD_ACCEPTED)'
				}
			} else if st >= 200 && st < 300 {
				malformed_ok = false
				snippet := bad_post_resp.body.replace('\n', ' ').trim_space()
				malformed_failures << 'POST ${route} -> ${st} ACCEPTED_MALFORMED_JSON body=${snippet}'
			} else if !route_sweep_status_acceptable(bad_post_resp) {
				malformed_ok = false
				snippet := bad_post_resp.body.replace('\n', ' ').trim_space()
				malformed_failures << 'POST ${route} -> ${st} body=${snippet}'
			} else if st >= 400 && st < 500 {
				if bad_post_resp.body.trim_space().len == 0 {
					malformed_ok = false
					malformed_failures << 'POST ${route} -> ${st} EMPTY_4XX_BODY'
				} else {
					leak := route_sweep_body_leak_marker(bad_post_resp.body)
					if leak.len > 0 {
						malformed_ok = false
						malformed_failures << 'POST ${route} -> ${st} LEAK_MARKER=${leak}'
					}
				}
			}
		}

		// 3. Unsupported/preflight methods check (OPTIONS, TRACE).
		opt_resp := h.handle(route_sweep_req(.options, route, api_key, ''))
		mut opt_ok := true
		if opt_resp.status_code != 204 {
			opt_ok = false
			snippet := opt_resp.body.replace('\n', ' ').trim_space()
			method_failures << 'OPTIONS ${route} -> ${opt_resp.status_code} (expected 204) body=${snippet}'
		} else if srv_http.is_sensitive_cors_path(route) && opt_resp.header.contains(.access_control_allow_origin) {
			opt_ok = false
			method_failures << 'OPTIONS ${route} -> 204 SENSITIVE_PATH_EMITTED_ACAO'
		}
		trace_resp := h.handle(route_sweep_req(.trace, route, api_key, ''))
		mut trace_ok := true
		if trace_resp.status_code >= 200 && trace_resp.status_code < 300 {
			trace_ok = false
			snippet := trace_resp.body.replace('\n', ' ').trim_space()
			method_failures << 'TRACE ${route} -> ${trace_resp.status_code} XST_RISK body=${snippet}'
		} else if !route_sweep_status_acceptable(trace_resp) {
			trace_ok = false
			snippet := trace_resp.body.replace('\n', ' ').trim_space()
			method_failures << 'TRACE ${route} -> ${trace_resp.status_code} body=${snippet}'
		}

		// 4. Emit coverage marker only when all sweep checks passed cleanly.
		if unauth_ok && scoped_ok && malformed_ok && opt_ok && trace_ok {
			route_sweep_emit_cov(route)
		}
	}

	mut status_keys := post_status_counts.keys()
	status_keys.sort()
	mut hist_parts := []string{}
	for code in status_keys {
		hist_parts << '${code}:${post_status_counts[code]}'
	}
	eprintln('[route-sweep] scoped denials checked: read=${scoped_read_denied} infer=${scoped_infer_denied}')
	eprintln('[route-sweep] POST malformed JSON status histogram: ${hist_parts.join(', ')} (explicit_bad_json=${post_bad_json_rejected})')
	if post_404_routes.len > 0 {
		eprintln('[route-sweep] POST 404 routes (${post_404_routes.len}): ${post_404_routes.join(', ')}')
	}
	if post_405_routes.len > 0 {
		eprintln('[route-sweep] POST 405 routes (${post_405_routes.len}): ${post_405_routes.join(', ')}')
	}

	if auth_failures.len > 0 {
		eprintln('[route-sweep] AUTH FAILURES (${auth_failures.len}):\n  ${auth_failures.join('\n  ')}')
	}
	if scoped_failures.len > 0 {
		eprintln('[route-sweep] SCOPED-KEY FAILURES (${scoped_failures.len}):\n  ${scoped_failures.join('\n  ')}')
	}
	if malformed_failures.len > 0 {
		eprintln('[route-sweep] MALFORMED POST FAILURES (${malformed_failures.len}):\n  ${malformed_failures.join('\n  ')}')
	}
	if method_failures.len > 0 {
		eprintln('[route-sweep] METHOD FAILURES (${method_failures.len}):\n  ${method_failures.join('\n  ')}')
	}

	assert scoped_read_denied >= 200, 'expected >= 200 read-key deny checks, got ${scoped_read_denied}'
	assert scoped_infer_denied >= 150, 'expected >= 150 infer-key deny checks, got ${scoped_infer_denied}'
	assert post_bad_json_rejected >= 70, 'expected >= 70 routes explicitly rejecting malformed JSON (400/415/422 or /mcp -32700), got ${post_bad_json_rejected}'
	assert post_404_routes.len == 0, 'extracted routes returned 404 on malformed POST: ${post_404_routes.join(', ')}'
	assert auth_failures.len == 0, 'unauthenticated/unknown-key sweep failed for ${auth_failures.len} routes: ${auth_failures.join('; ')}'
	assert scoped_failures.len == 0, 'scoped-key default-deny sweep failed for ${scoped_failures.len} routes: ${scoped_failures.join('; ')}'
	assert malformed_failures.len == 0, 'malformed JSON POST sweep failed for ${malformed_failures.len} routes: ${malformed_failures.join('; ')}'
	assert method_failures.len == 0, 'OPTIONS/TRACE sweep failed for ${method_failures.len} routes: ${method_failures.join('; ')}'
}
