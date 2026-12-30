module mcp

import contracts
import json2
import net.http
import os
import server.security
import server.wire

const mcp_max_response_bytes = 256 * 1024
const mcp_untrusted_text_max_bytes = 64 * 1024
const mcp_max_id_bytes = 128
const mcp_max_passages = 256

// McpCtx carries narrow caller-injected capabilities for pure MCP JSON-RPC translation.
@[heap]
pub struct McpCtx {
pub mut:
	served_name       string
	max_seq_len       int
	auth_ok           bool
	active_key        string
	session_nonce     string
	authorize_scope   fn (http.Request, string) (bool, string)            = unsafe { nil }
	props_status      fn (http.Request) http.Response                     = unsafe { nil }
	telemetry_json_fn fn () (string, bool)                                = unsafe { nil }
	knobs_get_fn      fn () string                                        = unsafe { nil }
	knobs_set_fn      fn (map[string]string) !u64                         = unsafe { nil }
	sanitize_boundary_fn fn (string) string                               = unsafe { nil }
	benchmark_fn      fn () http.Response                                 = unsafe { nil }
	prewarm_fn        fn (string) (int, bool, string)                     = unsafe { nil }
	csr_search_fn     fn (string, []string, int, int) (string, bool)               = unsafe { nil }
	scrubber_factory  fn (max_secrets int, min_secret_len int) contracts.SecretScrubberPort = unsafe { nil }
}

fn mcp_err_http_resp(status http.Status, msg string, code string) http.Response {
	body := '{"error":{"message":${json2.encode(msg)},"type":"invalid_request_error","code":${json2.encode(code)}}}'
	return http.new_response(
		status: status
		header: http.new_header(key: .content_type, value: 'application/json')
		body:   body
	)
}

fn mcp_decode_json_obj(raw string) !map[string]json2.Any {
	dec := json2.decode[json2.Any](raw)!
	if dec is map[string]json2.Any {
		return dec
	}
	return error('JSON root must be an object')
}

fn mcp_sanitize_control(raw string) string {
	mut out := []u8{cap: raw.len}
	for b in raw.bytes() {
		if b >= 0x20 && b != 0x7f {
			out << b
		}
	}
	return out.bytestr().trim_space()
}

fn mcp_extract_bearer_or_key(req http.Request) string {
	if auth := req.header.get(.authorization) {
		tr := auth.trim_space()
		if tr.len > 7 && tr[..7].to_lower() == 'bearer ' {
			return tr[7..].trim_space()
		}
	}
	if xk := req.header.get_custom('X-API-Key') {
		return xk.trim_space()
	}
	return ''
}

fn mcp_id_json_scrubbed(m map[string]json2.Any, scrubber &contracts.SecretScrubberPort) string {
	v := m['id'] or { return 'null' }
	match v {
		string {
			clean := scrubber.scrub(mcp_sanitize_control(v))
			enc := json2.encode(clean)
			if enc.len <= mcp_max_id_bytes {
				return enc
			}
		}
		int, i64, u64, f64, f32, json2.Null {
			enc := v.json_str()
			if enc.len <= mcp_max_id_bytes {
				return enc
			}
		}
		else {}
	}
	return 'null'
}

fn mcp_ok_resp(id_json string, result_json string) http.Response {
	return wire.json_resp(.ok, '{"jsonrpc":"2.0","id":${id_json},"result":${result_json}}')
}

fn mcp_err_resp_scrubbed(id_json string, code int, msg string, scrubber &contracts.SecretScrubberPort) http.Response {
	clean_msg := scrubber.scrub(msg)
	prefix := '{"jsonrpc":"2.0","id":${id_json},"error":{"code":${code},"message":"'
	suffix := '"}}'
	mut buf := []u8{len: clean_msg.len, cap: prefix.len + clean_msg.len * 2 + suffix.len}
	for i := 0; i < clean_msg.len; i++ {
		buf[i] = clean_msg[i]
	}
	framed := security.json_escape_string_inplace_between(mut buf, prefix, suffix, mcp_max_response_bytes) or {
		return wire.json_resp(.ok, '{"jsonrpc":"2.0","id":${id_json},"error":{"code":${code},"message":"response_limit_exceeded"}}')
	}
	return wire.json_resp(.ok, framed.bytestr())
}

fn mcp_tool_result_scrubbed(id_json string, text string, is_error bool, scrubber &contracts.SecretScrubberPort) http.Response {
	mut clean_text := scrubber.scrub(text)
	if clean_text.len > mcp_untrusted_text_max_bytes {
		clean_text = security.cut_text(clean_text, mcp_untrusted_text_max_bytes, '[truncated]')
	}
	prefix := '{"jsonrpc":"2.0","id":${id_json},"result":{"content":[{"type":"text","text":"'
	suffix := '"}],"isError":${is_error}}}'
	mut buf := []u8{len: clean_text.len, cap: prefix.len + clean_text.len * 2 + suffix.len}
	for i := 0; i < clean_text.len; i++ {
		buf[i] = clean_text[i]
	}
	framed := security.json_escape_string_inplace_between(mut buf, prefix, suffix, mcp_max_response_bytes) or {
		return mcp_err_resp_scrubbed(id_json, -32002, 'MCP tool response exceeded byte limit',
			scrubber)
	}
	return wire.json_resp(.ok, framed.bytestr())
}

fn is_mcp_path_knob_key(key string) bool {
	k := key.to_lower()
	return k.ends_with('_path') || k.ends_with('_dir') || k.ends_with('_file') || k == 'path'
		|| k == 'dir'
}

fn mcp_tools_list_json() string {
	return '{"tools":[' +
		'{"name":"esv_status","description":"Get live engine status, model metadata, slot counts, and KV cache utilization.","inputSchema":{"type":"object","properties":{}}},' +
		'{"name":"esv_telemetry","description":"Get live scheduler, throughput, TTFT, and prefix cache telemetry snapshot.","inputSchema":{"type":"object","properties":{}}},' +
		'{"name":"esv_knobs_get","description":"Read all current runtime configuration knobs and their descriptors.","inputSchema":{"type":"object","properties":{}}},' +
		'{"name":"esv_knobs_set","description":"Hot-update one or more runtime knobs without restarting the engine.","inputSchema":{"type":"object","properties":{"knobs":{"type":"object","description":"Map of knob name to new value"}}}},' +
		'{"name":"esv_benchmark","description":"Read live benchmark counters and 10-stage GPU profiler breakdown.","inputSchema":{"type":"object","properties":{}}},' +
		'{"name":"esv_prewarm","description":"Tokenize and prewarm a prompt prefix to prime tokenizer and prefix caches.","inputSchema":{"type":"object","properties":{"prompt":{"type":"string","description":"Prompt text to prewarm"}},"required":["prompt"]}},' +
		'{"name":"esv_csr_search","description":"Run embedding-pruned CSR proximity graph beam search over passages using the live embedding model (fails closed if no embedding model is loaded).","inputSchema":{"type":"object","properties":{"query":{"type":"string","description":"Query text"},"passages":{"type":"array","items":{"type":"string"},"description":"Passage strings to index and search"},"top_k":{"type":"integer","description":"Maximum number of nearest passages to return"},"dimensions":{"type":"integer","description":"Embedding dimension (128, 256, 512, or 768; default 768)"}},"required":["query","passages"]}}' +
		']}'
}

fn mcp_required_scope_for_tool(tool_name string) string {
	return match tool_name {
		'esv_status', 'esv_telemetry', 'esv_knobs_get', 'esv_csr_search' { 'read' }
		'esv_knobs_set', 'esv_benchmark' { 'admin' }
		'esv_prewarm' { 'inference' }
		else { 'admin' }
	}
}

// handle_mcp implements the built-in MCP JSON-RPC 2.0 management server on POST /mcp.
pub fn handle_mcp(mut ctx McpCtx, req http.Request) http.Response {
	if !ctx.auth_ok {
		return mcp_err_http_resp(.forbidden, 'Forbidden: insufficient API key scope', 'forbidden')
	}
	if req.method != .post {
		return mcp_err_http_resp(.method_not_allowed, 'POST required on /mcp', 'method_not_allowed')
	}
	if ctx.scrubber_factory == unsafe { nil } {
		return mcp_err_http_resp(.service_unavailable, 'Secret scrubber unavailable', 'callback_unwired')
	}
	mut scrubber := ctx.scrubber_factory(contracts.default_scrubber_max_secrets, contracts.default_scrubber_min_secret_len)
	presented_key := mcp_extract_bearer_or_key(req)
	if presented_key.len > 0 {
		scrubber.remember_secret(presented_key)
	}
	if ctx.active_key.len > 0 {
		scrubber.remember_secret(ctx.active_key)
	}
	m := mcp_decode_json_obj(req.data) or {
		return mcp_err_resp_scrubbed('null', -32700, 'Parse error: invalid JSON', &scrubber)
	}
	id_json := mcp_id_json_scrubbed(m, &scrubber)
	raw_method := if v := m['method'] { v.str() } else { '' }
	method := mcp_sanitize_control(raw_method)
	if method.len == 0 {
		return mcp_err_resp_scrubbed(id_json, -32600, 'Invalid Request: missing method', &scrubber)
	}
	session_nonce := ctx.session_nonce
	match method {
		'initialize' {
			return mcp_ok_resp(id_json, '{"protocolVersion":"2024-11-05","capabilities":{"tools":{}},"serverInfo":{"name":"engine-synthesis-v","version":"1.0.0"}}')
		}
		'notifications/initialized', 'ping' {
			return mcp_ok_resp(id_json, '{}')
		}
		'tools/list' {
			return mcp_ok_resp(id_json, mcp_tools_list_json())
		}
		'tools/call' {
			params_any := m['params'] or {
				return mcp_err_resp_scrubbed(id_json, -32602, 'Invalid params: missing params object',
					&scrubber)
			}
			if params_any !is map[string]json2.Any {
				return mcp_err_resp_scrubbed(id_json, -32602, 'Invalid params: params must be an object',
					&scrubber)
			}
			params := params_any.as_map()
			raw_tool_name := if v := params['name'] { v.str() } else { '' }
			tool_name := mcp_sanitize_boundary(ctx, raw_tool_name).trim_space()
			mut args := map[string]json2.Any{}
			if v := params['arguments'] {
				if v !is map[string]json2.Any {
					return mcp_err_resp_scrubbed(id_json, -32602, 'Invalid params: arguments must be an object',
						&scrubber)
				}
				args = v.as_map()
			}
			return dispatch_mcp_tool(mut ctx, req, id_json, tool_name, args, session_nonce, &scrubber)
		}
		else {
			return mcp_err_resp_scrubbed(id_json, -32601, 'Method not found: ${method}', &scrubber)
		}
	}
}

fn dispatch_mcp_tool(mut ctx McpCtx, req http.Request, id_json string, tool_name string, args map[string]json2.Any, session_nonce string, scrubber &contracts.SecretScrubberPort) http.Response {
	req_scope := mcp_required_scope_for_tool(tool_name)
	auth_ok, auth_msg := if ctx.authorize_scope != unsafe { nil } {
		ctx.authorize_scope(req, req_scope)
	} else {
		false, 'Forbidden: MCP scope authorizer not configured'
	}
	if !auth_ok {
		return mcp_err_resp_scrubbed(id_json, -32001, auth_msg, scrubber)
	}
	match tool_name {
		'esv_status' {
			if ctx.props_status == unsafe { nil } {
				return mcp_err_resp_scrubbed(id_json, -32002, 'status handler unavailable', scrubber)
			}
			resp := ctx.props_status(http.Request{
				method: .get
				url:    '/v1/status'
			})
			return mcp_tool_result_scrubbed(id_json, resp.body, resp.status_code >= 400, scrubber)
		}
		'esv_telemetry' {
			if ctx.telemetry_json_fn == unsafe { nil } {
				return mcp_err_resp_scrubbed(id_json, -32002, 'telemetry handler unavailable', scrubber)
			}
			body, is_err := ctx.telemetry_json_fn()
			return mcp_tool_result_scrubbed(id_json, body, is_err, scrubber)
		}
		'esv_knobs_get' {
			if ctx.knobs_get_fn == unsafe { nil } {
				return mcp_err_resp_scrubbed(id_json, -32002, 'knobs handler unavailable', scrubber)
			}
			return mcp_tool_result_scrubbed(id_json, ctx.knobs_get_fn(), false, scrubber)
		}
		'esv_knobs_set' {
			if k := args['knobs'] {
				if k !is map[string]json2.Any {
					return mcp_err_resp_scrubbed(id_json, -32602, 'Invalid params: knobs must be an object',
						scrubber)
				}
			}
			if 'confined_root' in args {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":"confined_root is server-controlled and cannot be supplied by clients"}',
					true, scrubber)
			}
			server_root := os.getwd()
			src := if k := args['knobs'] { k.as_map() } else { args }
			mut updates := map[string]string{}
			for k, v in src {
				clean_k := mcp_sanitize_boundary(ctx, k).trim_space()
				if clean_k == 'confined_root' {
					return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":"confined_root is server-controlled and cannot be supplied by clients"}',
						true, scrubber)
				}
				val_s := v.str()
				if is_mcp_path_knob_key(clean_k) && val_s.len > 0 {
					confined := security.confine_path_to_root(server_root, val_s) or {
						return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":${wire.jstr(err.msg())}}',
							true, scrubber)
					}
					updates[clean_k] = confined
				} else {
					updates[clean_k] = val_s
				}
			}
			if updates.len == 0 {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":"no knobs provided"}',
					true, scrubber)
			}
			if ctx.knobs_set_fn == unsafe { nil } {
				return mcp_err_resp_scrubbed(id_json, -32002, 'knobs update handler unavailable', scrubber)
			}
			ep := ctx.knobs_set_fn(updates) or {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":${wire.jstr(err.msg())}}',
					true, scrubber)
			}
			return mcp_tool_result_scrubbed(id_json, '{"ok":true,"epoch":${ep},"updated":${updates.len}}',
				false, scrubber)
		}
		'esv_benchmark' {
			if ctx.benchmark_fn == unsafe { nil } {
				return mcp_err_resp_scrubbed(id_json, -32002, 'benchmark handler unavailable', scrubber)
			}
			resp := ctx.benchmark_fn()
			return mcp_tool_result_scrubbed(id_json, resp.body, resp.status_code >= 400, scrubber)
		}
		'esv_prewarm' {
			raw_prompt := if p := args['prompt'] { p.str() } else { '' }
			prompt := security.defuse_untrusted_text(raw_prompt, session_nonce).sanitized
			if prompt.len == 0 {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":"prompt is required"}',
					true, scrubber)
			}
			if ctx.prewarm_fn == unsafe { nil } {
				return mcp_err_resp_scrubbed(id_json, -32002, 'prewarm handler unavailable', scrubber)
			}
			tok_len, prefilled, err_msg := ctx.prewarm_fn(prompt)
			if err_msg.len > 0 {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":${wire.jstr(err_msg)}}',
					true, scrubber)
			}
			return mcp_tool_result_scrubbed(id_json, '{"ok":true,"chars":${prompt.len},"tokens":${tok_len},"prefilled":${prefilled}}',
				false, scrubber)
		}
		'esv_csr_search' {
			raw_query := if q := args['query'] { q.str() } else { '' }
			query := security.defuse_untrusted_text(raw_query, session_nonce).sanitized
			if query.len == 0 {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":"query is required"}',
					true, scrubber)
			}
			passages_any := args['passages'] or {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":"passages array is required"}',
					true, scrubber)
			}
			if passages_any !is []json2.Any {
				return mcp_err_resp_scrubbed(id_json, -32602, 'Invalid params: passages must be an array',
					scrubber)
			}
			passages_arr := passages_any.as_array()
			if passages_arr.len == 0 {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":"passages must be non-empty"}',
					true, scrubber)
			}
			if passages_arr.len > mcp_max_passages {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":"too_many_passages","detail":"passages exceeds maximum of ${mcp_max_passages}"}',
					true, scrubber)
			}
			mut defused_passages := []string{cap: passages_arr.len}
			for item in passages_arr {
				dp := security.defuse_untrusted_text(item.str(), session_nonce).sanitized
				defused_passages << dp
			}
			top_k_req := if tk := args['top_k'] { tk.int() } else { 5 }
			top_k := if top_k_req > 0 && top_k_req <= defused_passages.len {
				top_k_req
			} else if defused_passages.len < 5 {
				defused_passages.len
			} else {
				5
			}
			dim := if d := args['dimensions'] { d.int() } else { 768 }
			if dim <= 0 || dim !in contracts.eg2_mrl_dims {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":"invalid_dimension","detail":"supported dimensions are 128, 256, 512, 768"}',
					true, scrubber)
			}
			if ctx.csr_search_fn == unsafe { nil } {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":"embedding_model_unavailable","detail":"CSR search handler unavailable"}',
					true, scrubber)
			}
			raw_res, is_err := ctx.csr_search_fn(query, defused_passages, top_k, dim)
			return mcp_tool_result_scrubbed(id_json, raw_res, is_err, scrubber)
		}
		else {
			return mcp_err_resp_scrubbed(id_json, -32602, 'Unknown tool: ${tool_name}', scrubber)
		}
	}
}

fn mcp_map_confusable_homoglyph(r rune) rune {
	if r >= 0xFF01 && r <= 0xFF5E {
		return rune(u32(r) - 0xFEE0)
	}
	return match r {
		0x0410 { `A` }
		0x0412 { `B` }
		0x0421 { `C` }
		0x0415 { `E` }
		0x041D { `H` }
		0x0406 { `I` }
		0x0408 { `J` }
		0x041A { `K` }
		0x041C { `M` }
		0x041E { `O` }
		0x0420 { `P` }
		0x0405 { `S` }
		0x0422 { `T` }
		0x0425 { `X` }
		0x0430 { `a` }
		0x0441 { `c` }
		0x0435 { `e` }
		0x0456 { `i` }
		0x0458 { `j` }
		0x043E { `o` }
		0x0440 { `p` }
		0x0455 { `s` }
		0x0445 { `x` }
		0x0443 { `y` }
		0x0391 { `A` }
		0x0392 { `B` }
		0x0395 { `E` }
		0x0397 { `H` }
		0x0399 { `I` }
		0x039A { `K` }
		0x039C { `M` }
		0x039D { `N` }
		0x039F { `O` }
		0x03A1 { `P` }
		0x03A4 { `T` }
		0x03A7 { `X` }
		0x03BF { `o` }
		else { r }
	}
}

fn mcp_sanitize_boundary(ctx &McpCtx, raw string) string {
	if ctx.sanitize_boundary_fn != unsafe { nil } {
		return ctx.sanitize_boundary_fn(raw)
	}
	if raw.len == 0 {
		return ''
	}
	runes := raw.runes()
	mut out := []rune{cap: runes.len}
	for r in runes {
		if r == 0x08 {
			if out.len > 0 {
				out.pop()
			}
			continue
		}
		if (r >= 0xE0000 && r <= 0xE007F) || (r >= 0x202A && r <= 0x202E)
			|| (r >= 0x2066 && r <= 0x2069) || r == 0x061C || r == 0x200E || r == 0x200F
			|| (r >= 0x200B && r <= 0x200D) || r == 0xFEFF || r == 0x2060 || r == 0x180E {
			continue
		}
		out << mcp_map_confusable_homoglyph(r)
	}
	return out.string()
}
