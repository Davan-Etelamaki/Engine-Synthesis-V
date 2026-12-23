module server

import cognition
import json2
import net.http
import storage
import strings
import substrate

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
		'{"name":"esv_prewarm","description":"Tokenize and prewarm a prompt prefix to prime tokenizer and prefix caches.","inputSchema":{"type":"object","properties":{"prompt":{"type":"string","description":"Prompt text to prewarm"}},"required":["prompt"]}},' +
		'{"name":"esv_csr_search","description":"Run embedding-pruned CSR proximity graph beam search over passages with on-demand embedding recomputation.","inputSchema":{"type":"object","properties":{"query":{"type":"string","description":"Query text"},"passages":{"type":"array","items":{"type":"string"},"description":"Passage strings to index and search"},"top_k":{"type":"integer","description":"Maximum number of nearest passages to return"}},"required":["query","passages"]}}' +
		']}'
}

fn mcp_required_scope_for_tool(tool_name string) substrate.ApiKeyScope {
	return match tool_name {
		'esv_status', 'esv_telemetry', 'esv_knobs_get', 'esv_csr_search' { .read }
		'esv_knobs_set', 'esv_benchmark' { .admin }
		'esv_prewarm' { .inference }
		else { .admin }
	}
}

fn (mut h Handler) authorize_mcp_scope(req http.Request, required substrate.ApiKeyScope) (bool, string) {
	master_key := h.active_api_key()
	if !h.scoped_auth.is_configured() {
		if master_key.len == 0 {
			return true, ''
		}
		presented := extract_presented_api_key(req)
		if presented.len == 0 || !constant_time_eq(presented, master_key) {
			return false, 'Unauthorized'
		}
		return true, ''
	}
	presented := extract_presented_api_key(req)
	if presented.len == 0 {
		return false, 'Unauthorized'
	}
	if master_key.len > 0 && constant_time_eq(presented, master_key) {
		return true, ''
	}
	recognized, allowed := h.scoped_auth.authorize_status(presented, required)
	if !recognized {
		return false, 'Unauthorized'
	}
	if !allowed {
		return false, 'Forbidden: insufficient API key scope'
	}
	return true, ''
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
			if params_any !is map[string]json2.Any {
				return mcp_err_resp(id_json, -32602, 'Invalid params: params must be an object')
			}
			params := params_any.as_map()
			tool_name := if v := params['name'] { v.str() } else { '' }
			mut args := map[string]json2.Any{}
			if v := params['arguments'] {
				if v !is map[string]json2.Any {
					return mcp_err_resp(id_json, -32602, 'Invalid params: arguments must be an object')
				}
				args = v.as_map()
			}
			return h.dispatch_mcp_tool(req, id_json, tool_name, args)
		}
		else {
			return mcp_err_resp(id_json, -32601, 'Method not found: ${method}')
		}
	}
}

fn (mut h Handler) dispatch_mcp_tool(req http.Request, id_json string, tool_name string, args map[string]json2.Any) http.Response {
	req_scope := mcp_required_scope_for_tool(tool_name)
	auth_ok, auth_msg := h.authorize_mcp_scope(req, req_scope)
	if !auth_ok {
		return mcp_err_resp(id_json, -32001, auth_msg)
	}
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
			if k := args['knobs'] {
				if k !is map[string]json2.Any {
					return mcp_err_resp(id_json, -32602, 'Invalid params: knobs must be an object')
				}
			}
			src := if k := args['knobs'] { k.as_map() } else { args }
			mut updates := map[string]string{}
			for k, v in src {
				updates[k] = v.str()
			}
			if updates.len == 0 {
				return mcp_tool_result(id_json, '{"ok":false,"error":"no knobs provided"}', true)
			}
			ep := h.apply_knobs_and_sync(updates) or {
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
		'esv_csr_search' {
			query := if q := args['query'] { q.str() } else { '' }
			if query.len == 0 {
				return mcp_tool_result(id_json, '{"ok":false,"error":"query is required"}', true)
			}
			passages_any := args['passages'] or {
				return mcp_tool_result(id_json, '{"ok":false,"error":"passages array is required"}',
					true)
			}
			if passages_any !is []json2.Any {
				return mcp_err_resp(id_json, -32602, 'Invalid params: passages must be an array')
			}
			passages_arr := passages_any.as_array()
			if passages_arr.len == 0 {
				return mcp_tool_result(id_json, '{"ok":false,"error":"passages must be non-empty"}',
					true)
			}
			mut raw_passages := [][]u8{cap: passages_arr.len}
			for item in passages_arr {
				raw_passages << item.str().bytes()
			}
			top_k_req := if tk := args['top_k'] { tk.int() } else { 5 }
			top_k := if top_k_req > 0 && top_k_req <= raw_passages.len {
				top_k_req
			} else if raw_passages.len < 5 {
				raw_passages.len
			} else {
				5
			}
			dim := 16
			embed_bytes := fn (data []u8, d int) []f32 {
				mut vec := []f32{len: d, init: f32(0.0)}
				for i, b in data {
					slot := (int(b) + i * 31) % d
					vec[slot] += f32(1.0)
				}
				vec[0] += f32(1e-3)
				return vec
			}
			mut nodes := []storage.CsrGraphNodeSpec{cap: raw_passages.len}
			for i := 0; i < raw_passages.len; i++ {
				mut nbs := []int{}
				if i > 0 {
					nbs << i - 1
				}
				if i + 1 < raw_passages.len {
					nbs << i + 1
				}
				if i + 2 < raw_passages.len {
					nbs << i + 2
				}
				nodes << storage.CsrGraphNodeSpec{
					id:     i
					levels: [nbs]
				}
			}
			raw_graph := storage.build_pruned_csr_graph(nodes, 0, dim) or {
				return mcp_tool_result(id_json, '{"ok":false,"error":${jstr(err.msg())}}', true)
			}
			graph, relayout := storage.ldg_partition_and_relayout(&raw_graph, storage.LdgPartitionConfig{}) or {
				return mcp_tool_result(id_json, '{"ok":false,"error":${jstr(err.msg())}}', true)
			}
			savings_ratio := graph.storage_savings_ratio(4)
			mut relayout_passages := [][]u8{cap: raw_passages.len}
			for new_id := 0; new_id < raw_passages.len; new_id++ {
				orig_id := if new_id < relayout.new_to_old.len {
					relayout.new_to_old[new_id]
				} else {
					new_id
				}
				relayout_passages << raw_passages[orig_id]
			}
			pmap := storage.build_passage_offset_map(relayout_passages)
			q_vec := embed_bytes(query.bytes(), dim)
			embed_fn := fn [dim, embed_bytes] (_ []int, batch_passages [][]u8) ![][]f32 {
				mut out := [][]f32{cap: batch_passages.len}
				for bp in batch_passages {
					out << embed_bytes(bp, dim)
				}
				return out
			}
			hits, stats := storage.beam_search_on_demand(&graph, &pmap, q_vec, storage.BeamSearchConfig{
				top_k:     top_k
				ef_search: if top_k * 2 > 8 { top_k * 2 } else { 8 }
			}, embed_fn) or {
				return mcp_tool_result(id_json, '{"ok":false,"error":${jstr(err.msg())}}', true)
			}
			mut hits_sb := strings.new_builder(hits.len * 48 + 2)
			hits_sb.write_u8(`[`)
			for hi, hit in hits {
				if hi > 0 {
					hits_sb.write_u8(`,`)
				}
				orig_pid := if hit.passage_id >= 0 && hit.passage_id < relayout.new_to_old.len {
					relayout.new_to_old[hit.passage_id]
				} else {
					hit.passage_id
				}
				hits_sb.write_string('{"passage_id":${orig_pid},"distance":${hit.distance:.6f}}')
			}
			hits_sb.write_u8(`]`)
			body := '{"ok":true,"hits":${hits_sb.str()},"recomputed_nodes":${stats.recomputed_nodes},"recomputed_batches":${stats.recomputed_batches},"storage_savings_ratio":${savings_ratio:.6f},"cut_edges_before":${relayout.cut_edges_before},"cut_edges_after":${relayout.cut_edges_after},"num_blocks":${relayout.num_blocks}}'
			return mcp_tool_result(id_json, body, false)
		}
		else {
			return mcp_err_resp(id_json, -32602, 'Unknown tool: ${tool_name}')
		}
	}
}
