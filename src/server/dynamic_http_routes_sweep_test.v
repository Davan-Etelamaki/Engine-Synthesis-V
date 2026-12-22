// Scope: Zero-hardcoded-list whole-application HTTP route dynamic contract sweep via Handler.handle().
// Targets: router_dispatch.v (handle_route), image_routes.v (try_handle_image_route),
//          compat_routes.v (try_handle_p3_route), runtime_integrations.v (try_handle_runtime_integration_route).
// Invariants: extracted route count >= 100, unauthenticated non-exempt routes return 401/403 (never 200),
//             malformed JSON POST and OPTIONS/TRACE fail closed without 500/502/504 or opaque 501/503, emits ROUTE_COV.
module server

import config
import json2
import kv
import net.http
import os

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

fn route_sweep_new_authed_handler(api_key string) (&config.ConfigStore, Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name:       'route-sweep-model'
		api_key:           api_key
		max_seq_len:       4096
		chunk_size:        1024
		shared_chunk_size: 512
		page_size:         256
	})
	mut pt := kv.new_page_table(32, 256, true, true)
	h := new_handler(mut cs, mut pt, ServerOptions{
		dry_run: true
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
	return path in ['/health', '/ping', '/ready', '/health/ready', '/admin', '/admin/app.js',
		'/favicon.ico']
}

fn route_sweep_is_allowed_unavailable(resp http.Response) bool {
	if resp.status_code != 501 && resp.status_code != 503 {
		return false
	}
	root := decode_json_object(resp.body) or { return false }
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

fn route_sweep_append_unique(mut routes []string, mut seen map[string]bool, raw string) {
	trimmed := raw.trim_space()
	if trimmed.len == 0 || !trimmed.starts_with('/') {
		return
	}
	normalized := if trimmed.len > 1 && trimmed.ends_with('/') {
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
					route_sweep_append_unique(mut routes, mut seen, lit)
				}
				collecting_arm = !line.contains('{')
			}
		} else if in_else && line.contains("starts_with('/") {
			mut rem := line
			for {
				idx := rem.index("starts_with('/") or { break }
				after := rem[idx + "starts_with('".len..]
				end_q := after.index("'") or { break }
				route_sweep_append_unique(mut routes, mut seen, after[..end_q])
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
	server_dir := os.dir(@FILE)
	specs := [
		RouteSourceSpec{
			filename: 'router_dispatch.v'
			fn_sig:   'fn (mut h Handler) handle_route('
		},
		RouteSourceSpec{
			filename: 'image_routes.v'
			fn_sig:   'fn (mut h Handler) try_handle_image_route('
		},
		RouteSourceSpec{
			filename: 'compat_routes.v'
			fn_sig:   'fn (mut h Handler) try_handle_p3_route('
		},
		RouteSourceSpec{
			filename: 'runtime_integrations.v'
			fn_sig:   'fn (mut h Handler) try_handle_runtime_integration_route('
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

fn test_dynamic_http_routes_auth_malformed_and_methods_sweep() {
	routes := route_sweep_collect_all_routes()
	eprintln('[route-sweep] extracted ${routes.len} unique routes from dispatchers')

	api_key := 'sweep-secret-key-012345'
	_, mut h := route_sweep_new_authed_handler(api_key)

	mut auth_failures := []string{}
	mut malformed_failures := []string{}
	mut method_failures := []string{}

	for route in routes {
		// 1. Unauthenticated GET check.
		unauth_resp := h.handle(route_sweep_req(.get, route, '', ''))
		mut unauth_ok := true
		if route_sweep_is_auth_exempt_get(route) {
			if unauth_resp.status_code >= 400 {
				unauth_ok = false
				auth_failures << 'EXEMPT ${route} -> ${unauth_resp.status_code} (expected < 400)'
			}
		} else {
			if unauth_resp.status_code != 401 && unauth_resp.status_code != 403 {
				unauth_ok = false
				auth_failures << 'UNAUTH ${route} -> ${unauth_resp.status_code} (expected 401/403)'
			}
		}

		// 2. Authenticated malformed JSON POST check.
		mut malformed_ok := true
		if !route.starts_with('/tool-media/') {
			bad_post_resp := h.handle(route_sweep_req(.post, route, api_key, '{not valid json'))
			if route == '/mcp' {
				if bad_post_resp.status_code != 200 {
					malformed_ok = false
					snippet := bad_post_resp.body.replace('\n', ' ').trim_space()
					malformed_failures << 'POST ${route} -> ${bad_post_resp.status_code} EXPECTED_JSONRPC_200 body=${snippet}'
				} else if root := decode_json_object(bad_post_resp.body) {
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
					}
				} else {
					malformed_ok = false
					snippet := bad_post_resp.body.replace('\n', ' ').trim_space()
					malformed_failures << 'POST ${route} -> 200 INVALID_JSONRPC_RESPONSE body=${snippet}'
				}
			} else if bad_post_resp.status_code >= 200 && bad_post_resp.status_code < 300 {
				malformed_ok = false
				snippet := bad_post_resp.body.replace('\n', ' ').trim_space()
				malformed_failures << 'POST ${route} -> ${bad_post_resp.status_code} ACCEPTED_MALFORMED_JSON body=${snippet}'
			} else if !route_sweep_status_acceptable(bad_post_resp) {
				malformed_ok = false
				snippet := bad_post_resp.body.replace('\n', ' ').trim_space()
				malformed_failures << 'POST ${route} -> ${bad_post_resp.status_code} body=${snippet}'
			} else if bad_post_resp.status_code >= 400 && bad_post_resp.status_code < 500 {
				if bad_post_resp.body.trim_space().len == 0 {
					malformed_ok = false
					malformed_failures << 'POST ${route} -> ${bad_post_resp.status_code} EMPTY_4XX_BODY'
				} else {
					leak := route_sweep_body_leak_marker(bad_post_resp.body)
					if leak.len > 0 {
						malformed_ok = false
						malformed_failures << 'POST ${route} -> ${bad_post_resp.status_code} LEAK_MARKER=${leak}'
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
		} else if is_sensitive_cors_path(route) && opt_resp.header.contains(.access_control_allow_origin) {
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
		if unauth_ok && malformed_ok && opt_ok && trace_ok {
			route_sweep_emit_cov(route)
		}
	}

	if auth_failures.len > 0 {
		eprintln('[route-sweep] AUTH FAILURES (${auth_failures.len}):\n  ${auth_failures.join('\n  ')}')
	}
	if malformed_failures.len > 0 {
		eprintln('[route-sweep] MALFORMED POST FAILURES (${malformed_failures.len}):\n  ${malformed_failures.join('\n  ')}')
	}
	if method_failures.len > 0 {
		eprintln('[route-sweep] METHOD FAILURES (${method_failures.len}):\n  ${method_failures.join('\n  ')}')
	}

	assert auth_failures.len == 0, 'unauthenticated sweep failed for ${auth_failures.len} routes: ${auth_failures.join('; ')}'
	assert malformed_failures.len == 0, 'malformed JSON POST sweep failed for ${malformed_failures.len} routes: ${malformed_failures.join('; ')}'
	assert method_failures.len == 0, 'OPTIONS/TRACE sweep failed for ${method_failures.len} routes: ${method_failures.join('; ')}'
}
