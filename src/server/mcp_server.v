module server

import cognition
import json2
import net.http

fn mcp_id_json(m map[string]json2.Any) string {
	if v := m['id'] {
		return v.json_str()
	}
	return 'null'
}

fn mcp_ok_resp(id_json string, result_json string) http.Response {
	return json_resp(.ok, '{"jsonrpc":"2.0","id":${id_json},"result":${result_json}}')
}

fn mcp_err_resp(id_json string, code int, msg string) http.Response {
	return json_resp(.ok, '{"jsonrpc":"2.0","id":${id_json},"error":{"code":${code},"message":${jstr(msg)}}}')
}

fn mcp_tool_result(id_json string, text string, is_error bool) http.Response {
	return mcp_ok_resp(id_json, '{"content":[{"type":"text","text":${jstr(text)}}],"isError":${is_error}}')
}

fn mcp_tools_list_json() string {
	return '{"tools":[' +
		'{"name":"esv_status","description":"Get live engine status, model metadata, slot counts, and KV cache utilization.","inputSchema":{"type":"object","properties":{}}},' +
		'{"name":"esv_telemetry","description":"Get live scheduler, throughput, TTFT, and prefix cache telemetry snapshot.","inputSchema":{"type":"object","properties":{}}},' +
		'{"name":"esv_knobs_get","description":"Read all current runtime configuration knobs and their descriptors.","inputSchema":{"type":"object","properties":{}}},' +
		'{"name":"esv_knobs_set","description":"Hot-update one or more runtime knobs without restarting the engine.","inputSchema":{"type":"object","properties":{"knobs":{"type":"object","description":"Map of knob name to new value"}}}},' +
		'{"name":"esv_benchmark","description":"Read live benchmark counters and 10-stage GPU profiler breakdown.","inputSchema":{"type":"object","properties":{}}},' +
		'{"name":"esv_prewarm","description":"Tokenize and prewarm a prompt prefix to prime tokenizer and prefix caches.","inputSchema":{"type":"object","properties":{"prompt":{"type":"string","description":"Prompt text to prewarm"}},"required":["prompt"]}}' +
		']}'
}

// handle_mcp implements the built-in MCP JSON-RPC 2.0 management server on POST /mcp.
pub fn (mut h Handler) handle_mcp(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /mcp', 'method_not_allowed')
	}
	m := decode_json_object(req.data) or {
		return mcp_err_resp('null', -32700, 'Parse error: invalid JSON')
	}
	id_json := mcp_id_json(m)
	method := if v := m['method'] { v.str() } else { '' }
	if method.len == 0 {
		return mcp_err_resp(id_json, -32600, 'Invalid Request: missing method')
	}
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
				return mcp_err_resp(id_json, -32602, 'Invalid params: missing params object')
			}
			params := params_any.as_map()
			tool_name := if v := params['name'] { v.str() } else { '' }
			args := if v := params['arguments'] { v.as_map() } else { map[string]json2.Any{} }
			return h.dispatch_mcp_tool(id_json, tool_name, args)
		}
		else {
			return mcp_err_resp(id_json, -32601, 'Method not found: ${method}')
		}
	}
}

fn (mut h Handler) dispatch_mcp_tool(id_json string, tool_name string, args map[string]json2.Any) http.Response {
	match tool_name {
		'esv_status' {
			resp := h.handle_props_status(http.Request{
				method: .get
				url:    '/v1/status'
			})
			return mcp_tool_result(id_json, resp.body, resp.status_code >= 400)
		}
		'esv_telemetry' {
			cfg := h.cfg_store.snapshot()
			h.metrics.mu.@lock()
			active := h.metrics.active_jobs
			reqs := h.metrics.requests_total
			prompt_tot := h.metrics.prompt_tokens_total
			comp_tot := h.metrics.completion_tokens_total
			last_dec_tps := h.metrics.last_decode_tps
			last_pre_tps := h.metrics.last_prefill_tps
			last_ttft := h.metrics.last_ttft_ms
			h.metrics.mu.unlock()
			sm := h.sched.metrics()
			body := '{"served_name":${jstr(cfg.served_name)},"epoch":${cfg.epoch},"active_jobs":${active},"requests_total":${reqs},"prompt_tokens_total":${prompt_tot},"completion_tokens_total":${comp_tot},"last_decode_tps":${last_dec_tps:.3f},"last_prefill_tps":${last_pre_tps:.3f},"last_ttft_ms":${last_ttft:.3f},"radix_prefix_hits":${sm.radix_prefix_hits},"radix_prefix_tokens":${sm.radix_prefix_tokens},"radix_cached_pages":${sm.radix_cached_pages},"prefix_ram_hits":${sm.prefix_ram_hits},"prefix_disk_hits":${sm.prefix_disk_hits}}'
			return mcp_tool_result(id_json, body, false)
		}
		'esv_knobs_get' {
			cfg := h.cfg_store.snapshot()
			return mcp_tool_result(id_json, cfg.knobs_json(true), false)
		}
		'esv_knobs_set' {
			src := if k := args['knobs'] { k.as_map() } else { args }
			mut updates := map[string]string{}
			for k, v in src {
				updates[k] = v.str()
			}
			if updates.len == 0 {
				return mcp_tool_result(id_json, '{"ok":false,"error":"no knobs provided"}', true)
			}
			ep := h.cfg_store.update_knobs(updates) or {
				return mcp_tool_result(id_json, '{"ok":false,"error":${jstr(err.msg())}}', true)
			}
			return mcp_tool_result(id_json, '{"ok":true,"epoch":${ep},"updated":${updates.len}}',
				false)
		}
		'esv_benchmark' {
			resp := h.handle_route(http.Request{
				method: .get
				url:    '/admin/benchmark'
			}, '/admin/benchmark', map[string]string{})
			return mcp_tool_result(id_json, resp.body, resp.status_code >= 400)
		}
		'esv_prewarm' {
			prompt := if p := args['prompt'] { p.str() } else { '' }
			if prompt.len == 0 {
				return mcp_tool_result(id_json, '{"ok":false,"error":"prompt is required"}', true)
			}
			toks := h.encode_prompt(prompt)
			mut prefilled := false
			if h.opts.model != unsafe { nil } || h.opts.forward_fn != none || h.opts.infer_fn != none {
				params := cognition.normalize_sampler_params(cognition.SamplerParams{
					temperature: 0.0
					max_tokens:  1
				})
				loop_dec := cognition.LoopDecision{
					enable_thinking: false
					passes:          1
				}
				_, _, _, _, _, fin, _ := h.run_scheduled_request_opts(prompt, params, loop_dec, false,
					'', '', RequestForwardExtras{})
				if fin == 'overloaded' {
					return mcp_tool_result(id_json, '{"ok":false,"error":"Scheduler queue/batch capacity exceeded"}', true)
				}
				prefilled = true
			}
			return mcp_tool_result(id_json, '{"ok":true,"chars":${prompt.len},"tokens":${toks.len},"prefilled":${prefilled}}',
				false)
		}
		else {
			return mcp_err_resp(id_json, -32602, 'Unknown tool: ${tool_name}')
		}
	}
}
