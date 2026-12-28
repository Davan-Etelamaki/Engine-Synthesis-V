module server

import cognition
import json2
import model
import net.http
import os
import storage
import strings
import substrate

const mcp_max_response_bytes = 256 * 1024
const mcp_untrusted_text_max_bytes = 64 * 1024

fn mcp_id_json(m map[string]json2.Any) string {
	if v := m['id'] {
		return v.json_str()
	}
	return 'null'
}

fn mcp_ok_resp(id_json string, result_json string) http.Response {
	return json_resp(.ok, '{"jsonrpc":"2.0","id":${id_json},"result":${result_json}}')
}

fn mcp_err_resp_scrubbed(id_json string, code int, msg string, scrubber &SecretScrubber) http.Response {
	clean_msg := scrubber.scrub(msg)
	prefix := '{"jsonrpc":"2.0","id":${id_json},"error":{"code":${code},"message":"'
	suffix := '"}}'
	mut buf := []u8{len: clean_msg.len, cap: prefix.len + clean_msg.len * 2 + suffix.len}
	for i := 0; i < clean_msg.len; i++ {
		buf[i] = clean_msg[i]
	}
	framed := json_escape_string_inplace_between(mut buf, prefix, suffix, mcp_max_response_bytes) or {
		return json_resp(.ok, '{"jsonrpc":"2.0","id":${id_json},"error":{"code":${code},"message":"response_limit_exceeded"}}')
	}
	return json_resp(.ok, framed.bytestr())
}

fn mcp_err_resp(id_json string, code int, msg string) http.Response {
	scrubber := new_secret_scrubber(default_scrubber_max_secrets, default_scrubber_min_secret_len)
	return mcp_err_resp_scrubbed(id_json, code, msg, &scrubber)
}

fn mcp_tool_result_scrubbed(id_json string, text string, is_error bool, scrubber &SecretScrubber) http.Response {
	mut clean_text := scrubber.scrub(text)
	if clean_text.len > mcp_untrusted_text_max_bytes {
		clean_text = cut_text(clean_text, mcp_untrusted_text_max_bytes, '[truncated]')
	}
	prefix := '{"jsonrpc":"2.0","id":${id_json},"result":{"content":[{"type":"text","text":"'
	suffix := '"}],"isError":${is_error}}}'
	mut buf := []u8{len: clean_text.len, cap: prefix.len + clean_text.len * 2 + suffix.len}
	for i := 0; i < clean_text.len; i++ {
		buf[i] = clean_text[i]
	}
	framed := json_escape_string_inplace_between(mut buf, prefix, suffix, mcp_max_response_bytes) or {
		return mcp_err_resp_scrubbed(id_json, -32002, 'MCP tool response exceeded byte limit',
			scrubber)
	}
	return json_resp(.ok, framed.bytestr())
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
	raw_method := if v := m['method'] { v.str() } else { '' }
	method := sanitize_control_text_boundary(raw_method).sanitized.trim_space()
	if method.len == 0 {
		return mcp_err_resp(id_json, -32600, 'Invalid Request: missing method')
	}
	session_nonce := generate_content_boundary_nonce()
	mut scrubber := new_secret_scrubber(default_scrubber_max_secrets, default_scrubber_min_secret_len)
	presented_key := extract_presented_api_key(req)
	if presented_key.len > 0 {
		scrubber.remember_secret(presented_key)
	}
	active_key := h.active_api_key()
	if active_key.len > 0 {
		scrubber.remember_secret(active_key)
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
				return mcp_err_resp_scrubbed(id_json, -32602, 'Invalid params: missing params object',
					&scrubber)
			}
			if params_any !is map[string]json2.Any {
				return mcp_err_resp_scrubbed(id_json, -32602, 'Invalid params: params must be an object',
					&scrubber)
			}
			params := params_any.as_map()
			raw_tool_name := if v := params['name'] { v.str() } else { '' }
			tool_name := sanitize_control_text_boundary(raw_tool_name).sanitized.trim_space()
			mut args := map[string]json2.Any{}
			if v := params['arguments'] {
				if v !is map[string]json2.Any {
					return mcp_err_resp_scrubbed(id_json, -32602, 'Invalid params: arguments must be an object',
						&scrubber)
				}
				args = v.as_map()
			}
			return h.dispatch_mcp_tool(req, id_json, tool_name, args, session_nonce, &scrubber)
		}
		else {
			return mcp_err_resp_scrubbed(id_json, -32601, 'Method not found: ${method}', &scrubber)
		}
	}
}

fn (mut h Handler) dispatch_mcp_tool(req http.Request, id_json string, tool_name string, args map[string]json2.Any, session_nonce string, scrubber &SecretScrubber) http.Response {
	req_scope := mcp_required_scope_for_tool(tool_name)
	auth_ok, auth_msg := h.authorize_mcp_scope(req, req_scope)
	if !auth_ok {
		return mcp_err_resp_scrubbed(id_json, -32001, auth_msg, scrubber)
	}
	match tool_name {
		'esv_status' {
			resp := h.handle_props_status(http.Request{
				method: .get
				url:    '/v1/status'
			})
			return mcp_tool_result_scrubbed(id_json, resp.body, resp.status_code >= 400, scrubber)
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
			h.mu.@lock()
			sm := h.sched.metrics()
			h.mu.unlock()
			body := '{"served_name":${jstr(cfg.served_name)},"epoch":${cfg.epoch},"active_jobs":${active},"requests_total":${reqs},"prompt_tokens_total":${prompt_tot},"completion_tokens_total":${comp_tot},"last_decode_tps":${last_dec_tps:.3f},"last_prefill_tps":${last_pre_tps:.3f},"last_ttft_ms":${last_ttft:.3f},"radix_prefix_hits":${sm.radix_prefix_hits},"radix_prefix_tokens":${sm.radix_prefix_tokens},"radix_cached_pages":${sm.radix_cached_pages},"prefix_ram_hits":${sm.prefix_ram_hits},"prefix_disk_hits":${sm.prefix_disk_hits}}'
			return mcp_tool_result_scrubbed(id_json, body, false, scrubber)
		}
		'esv_knobs_get' {
			cfg := h.cfg_store.snapshot()
			return mcp_tool_result_scrubbed(id_json, cfg.knobs_json(true), false, scrubber)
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
				clean_k := sanitize_control_text_boundary(k).sanitized.trim_space()
				if clean_k == 'confined_root' {
					return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":"confined_root is server-controlled and cannot be supplied by clients"}',
						true, scrubber)
				}
				val_s := v.str()
				if is_mcp_path_knob_key(clean_k) && val_s.len > 0 {
					confined := confine_path_to_root(server_root, val_s) or {
						return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":${jstr(err.msg())}}',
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
			ep := h.apply_knobs_and_sync(updates) or {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":${jstr(err.msg())}}',
					true, scrubber)
			}
			return mcp_tool_result_scrubbed(id_json, '{"ok":true,"epoch":${ep},"updated":${updates.len}}',
				false, scrubber)
		}
		'esv_benchmark' {
			resp := h.handle_route(http.Request{
				method: .get
				url:    '/admin/benchmark'
			}, '/admin/benchmark', map[string]string{})
			return mcp_tool_result_scrubbed(id_json, resp.body, resp.status_code >= 400, scrubber)
		}
		'esv_prewarm' {
			raw_prompt := if p := args['prompt'] { p.str() } else { '' }
			prompt := defuse_untrusted_text(raw_prompt, session_nonce).sanitized
			if prompt.len == 0 {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":"prompt is required"}',
					true, scrubber)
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
				_, _, _, _, _, fin, _ := h.run_scheduled_request_opts(prompt, &params, loop_dec, false,
					'', '', &RequestForwardExtras{
						request_id: h.next_req_id('mcp')
					})
				if fin == 'overloaded' {
					return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":"Scheduler queue/batch capacity exceeded"}',
						true, scrubber)
				}
				prefilled = true
			}
			return mcp_tool_result_scrubbed(id_json, '{"ok":true,"chars":${prompt.len},"tokens":${toks.len},"prefilled":${prefilled}}',
				false, scrubber)
		}
		'esv_csr_search' {
			raw_query := if q := args['query'] { q.str() } else { '' }
			query := defuse_untrusted_text(raw_query, session_nonce).sanitized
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
			mut defused_passages := []string{cap: passages_arr.len}
			mut raw_passages := [][]u8{cap: passages_arr.len}
			for item in passages_arr {
				dp := defuse_untrusted_text(item.str(), session_nonce).sanitized
				defused_passages << dp
				raw_passages << dp.bytes()
			}
			top_k_req := if tk := args['top_k'] { tk.int() } else { 5 }
			top_k := if top_k_req > 0 && top_k_req <= raw_passages.len {
				top_k_req
			} else if raw_passages.len < 5 {
				raw_passages.len
			} else {
				5
			}
			dim := if d := args['dimensions'] { d.int() } else { 768 }
			if dim <= 0 || dim !in model.eg2_mrl_dims {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":"invalid_dimension","detail":"supported dimensions are 128, 256, 512, 768"}',
					true, scrubber)
			}
			cfg := h.cfg_store.snapshot()
			eg2 := h.get_eg2_engine(cfg.model_dir) or {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":"embedding_model_unavailable","detail":${jstr(err.msg())}}',
					true, scrubber)
			}
			q_vecs := eg2.encode_embeddings_task([query], dim, .query) or {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":"embedding_failed","detail":${jstr(err.msg())}}',
					true, scrubber)
			}
			if q_vecs.len != 1 || q_vecs[0].len != dim {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":"embedding_failed","detail":"unexpected query embedding shape"}',
					true, scrubber)
			}
			q_vec := q_vecs[0]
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
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":${jstr(err.msg())}}',
					true, scrubber)
			}
			graph, relayout := storage.ldg_partition_and_relayout(&raw_graph, storage.LdgPartitionConfig{}) or {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":${jstr(err.msg())}}',
					true, scrubber)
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
			embed_fn := fn [eg2, dim] (_ []int, batch_passages [][]u8) ![][]f32 {
				mut texts := []string{cap: batch_passages.len}
				for bp in batch_passages {
					texts << bp.bytestr()
				}
				return eg2.encode_embeddings_task(texts, dim, .document)!
			}
			hits, stats := storage.beam_search_on_demand(&graph, &pmap, q_vec, storage.BeamSearchConfig{
				top_k:     top_k
				ef_search: if top_k * 2 > 8 { top_k * 2 } else { 8 }
			}, embed_fn) or {
				return mcp_tool_result_scrubbed(id_json, '{"ok":false,"error":${jstr(err.msg())}}',
					true, scrubber)
			}
			mut hits_sb := strings.new_builder(hits.len * 48 + 2)
			hits_sb.write_u8(`[`)
			mut top_passage_raw := ''
			for hi, hit in hits {
				if hi > 0 {
					hits_sb.write_u8(`,`)
				}
				orig_pid := if hit.passage_id >= 0 && hit.passage_id < relayout.new_to_old.len {
					relayout.new_to_old[hit.passage_id]
				} else {
					hit.passage_id
				}
				if hi == 0 && orig_pid >= 0 && orig_pid < defused_passages.len {
					top_passage_raw = defused_passages[orig_pid]
				}
				hits_sb.write_string('{"passage_id":${orig_pid},"distance":${hit.distance:.6f}}')
			}
			hits_sb.write_u8(`]`)
			framed_top := if top_passage_raw.len > 0 {
				sanitize_untrusted_boundary_payload(top_passage_raw, session_nonce, 'mcp:esv_csr_search',
					4096, scrubber)
			} else {
				''
			}
			body := '{"ok":true,"hits":${hits_sb.str()},"framed_top_passage":${jstr(framed_top)},"recomputed_nodes":${stats.recomputed_nodes},"recomputed_batches":${stats.recomputed_batches},"storage_savings_ratio":${savings_ratio:.6f},"cut_edges_before":${relayout.cut_edges_before},"cut_edges_after":${relayout.cut_edges_after},"num_blocks":${relayout.num_blocks}}'
			return mcp_tool_result_scrubbed(id_json, body, false, scrubber)
		}
		else {
			return mcp_err_resp_scrubbed(id_json, -32602, 'Unknown tool: ${tool_name}', scrubber)
		}
	}
}
