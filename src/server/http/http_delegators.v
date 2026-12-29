// Thin 1-line pub delegators preserving Handler's external API after splitting
// domain methods onto security.AuthSecurityState, admin.AdminHandler,
// image_routes.ImageRoutesHandler, and pure protocols/mcp.handle_mcp.
module http

import config
import contracts
import net
import net.http as nhttp
import scheduler
import server.admin
import server.infra
import server.protocols.anthropic
import server.protocols.mcp
import server.protocols.ollama
import server.protocols.openai
import server.security

pub fn (mut h Handler) handle_replica_identity_v2(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.security_st.handle_replica_identity_v2(req)
}

pub fn (mut h Handler) handle_ping(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.security_st.handle_ping(req)
}

pub fn (mut h Handler) handle_health_readiness(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.security_st.handle_health_readiness(req)
}

pub fn (mut h Handler) handle_consensus_select(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.security_st.handle_consensus_select(req)
}

pub fn (mut h Handler) handle_compact_continuation(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.security_st.handle_compact_continuation(req)
}

pub fn (mut h Handler) handle_cache_peek(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.security_st.handle_cache_peek(req)
}

pub fn (mut h Handler) handle_cache_release(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.security_st.handle_cache_release(req)
}

pub fn (mut h Handler) handle_cache_clear(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.security_st.handle_cache_clear(req)
}

pub fn (mut h Handler) handle_cache_run(req nhttp.Request, run_id string) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.security_st.handle_cache_run(req, run_id)
}

pub fn (mut h Handler) handle_admin_hibernate(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.security_st.handle_admin_hibernate(req)
}

pub fn (mut h Handler) try_handle_p3_route(req nhttp.Request, path string, query map[string]string) ?nhttp.Response {
	return h.admin_st.try_handle_p3_route(req, path, query)
}

pub fn (mut h Handler) try_handle_image_route(req nhttp.Request, path string, query map[string]string) ?nhttp.Response {
	return h.image_st.try_handle_image_route(req, path, query)
}

pub fn (mut h Handler) handle_metrics_with_image(req nhttp.Request, query map[string]string) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.image_st.handle_metrics_with_image(req, query)
}

pub fn (mut h Handler) handle_mcp(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	auth_ok, status, msg := h.check_scoped_auth(req, '/mcp')
	if !auth_ok {
		return infra.err_resp(status, msg, 'unauthorized')
	}
	cfg := h.cfg_store.snapshot()
	mut h_ref := h
	mut ctx := mcp.McpCtx{
		served_name:       cfg.served_name
		max_seq_len:       cfg.max_seq_len
		auth_ok:           true
		active_key:        h.active_api_key()
		session_nonce:     security.generate_content_boundary_nonce()
		authorize_scope:   fn [mut h_ref] (r nhttp.Request, scope string) (bool, string) {
			ok, _, err_msg := h_ref.check_scoped_auth(r, scope)
			return ok, err_msg
		}
		props_status:      fn [mut h_ref] (r nhttp.Request) nhttp.Response {
			return openai.handle_props_status(mut h_ref.openai_st, r)
		}
		telemetry_json_fn: fn [mut h_ref] () (string, bool) {
			resp := h_ref.admin_st.handle_telemetry(nhttp.Request{
				method: .get
				url:    '/v1/telemetry'
			})
			return resp.body, resp.status_code >= 400
		}
		knobs_get_fn:      fn [mut h_ref] () string {
			return h_ref.cfg_store.snapshot().knobs_json(true)
		}
		knobs_set_fn:      fn [mut h_ref] (updates map[string]string) !u64 {
			return h_ref.apply_knobs_and_sync(updates)
		}
		benchmark_fn:      fn [mut h_ref] () nhttp.Response {
			return h_ref.handle_route(nhttp.Request{
				method: .get
				url:    '/admin/benchmark'
			}, '/admin/benchmark', map[string]string{})
		}
		prewarm_fn:        fn [mut h_ref] (prompt string) (int, bool, string) {
			toks := h_ref.encode_prompt(prompt)
			if h_ref.opts.model != unsafe { nil } || h_ref.opts.forward_fn != none || h_ref.opts.infer_fn != none {
				params := contracts.normalize_sampler_params(contracts.SamplerParams{
					temperature: 0.0
					max_tokens:  1
				})
				loop_dec := contracts.LoopDecision{
					enable_thinking: false
					passes:          1
				}
				_, _, _, _, _, fin, _ := h_ref.run_scheduled_request_opts(prompt, &params, loop_dec, false,
					'', '', &infra.RequestForwardExtras{
						request_id: h_ref.next_req_id('mcp')
					})
				if fin == 'overloaded' {
					return toks.len, false, 'Scheduler queue/batch capacity exceeded'
				}
				return toks.len, true, ''
			}
			return toks.len, false, ''
		}
		csr_search_fn:     fn [mut h_ref] (query string, passages []string, top_k int, dim int) (string, bool) {
			return h_ref.run_mcp_csr_search(query, passages, top_k, dim)
		}
		scrubber_factory:  fn (max_s int, min_l int) contracts.SecretScrubberPort {
			mut sc := security.new_secret_scrubber(max_s, min_l)
			return &sc
		}
	}
	return mcp.handle_mcp(mut ctx, req)
}

pub fn (mut h Handler) shutdown_active_conns() int {
	return h.infra_st.shutdown_active_conns()
}

pub fn (mut h Handler) export_otlp_recent_requests(endpoint string) !int {
	return h.infra_st.export_otlp_recent_requests(endpoint)!
}

pub fn (mut h Handler) collect_wiring_alarms(cfg &config.RuntimeConfig, sched_m &scheduler.SchedulerMetrics, req_tot u64, acc_tot u64, prop_tot u64, dflash_drafts u64, dflash_ctx_appends u64, eager_fb bool) []admin.WiringAlarm {
	return h.admin_st.collect_wiring_alarms(cfg, sched_m, req_tot, acc_tot, prop_tot, dflash_drafts,
		dflash_ctx_appends, eager_fb)
}

pub fn (mut h Handler) handle_snapshots(req nhttp.Request, query map[string]string) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.admin_st.handle_snapshots(req, query)
}

pub fn (mut h Handler) handle_kv_export(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.admin_st.handle_kv_export(req)
}

pub fn (mut h Handler) handle_kv_import(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.admin_st.handle_kv_import(req)
}

pub fn (mut h Handler) handle_kv_pivot(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.admin_st.handle_kv_pivot(req)
}

pub fn (mut h Handler) handle_telemetry(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.admin_st.handle_telemetry(req)
}

pub fn (mut h Handler) handle_prewarm(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.admin_st.handle_prewarm(req)
}

pub fn (mut h Handler) handle_sleep(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	if req.method == .post && h.owner != unsafe { nil } && h.sched != unsafe { nil }
		&& h.admin_st.has_guest_guard && h.admin_st.sleep_spill_fn != unsafe { nil } {
		auth_ok, _, _ := h.check_scoped_auth(req, '/sleep')
		mut body_ok := true
		if req.data.trim_space().len > 0 {
			if _ := infra.decode_json_object(req.data) {
			} else {
				body_ok = false
			}
		}
		if auth_ok && body_ok {
			mut sched_ref := h.sched
			mut jids_box := [][]int{len: 1}
			h.owner.run_barrier(fn [mut sched_ref, mut jids_box] () {
				mut ids := []int{cap: sched_ref.jobs.len}
				for j in sched_ref.jobs {
					ids << j.id
				}
				jids_box[0] = ids
			})
			for jid in jids_box[0] {
				h.owner.preempt(jid)
			}
		}
	}
	return h.admin_st.handle_sleep(req)
}

pub fn (mut h Handler) handle_wake(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.admin_st.handle_wake(req)
}

pub fn (mut h Handler) handle_cache_memory(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.admin_st.handle_cache_memory(req)
}

pub fn (mut h Handler) handle_slots_list(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.admin_st.handle_slots_list(req)
}

pub fn (mut h Handler) handle_slots_action(req nhttp.Request, slot_id_str string, query map[string]string) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.admin_st.handle_slots_action(req, slot_id_str, query)
}

pub fn (mut h Handler) handle_anthropic_messages(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return anthropic.handle_anthropic_messages(mut h.anthropic_st, req)
}

fn (h &Handler) ollama_model_meta() ollama.OllamaModelMeta {
	cfg := h.cfg_store.snapshot()
	return ollama.OllamaModelMeta{
		served_name: cfg.served_name
		max_seq_len: cfg.max_seq_len
	}
}

pub fn (mut h Handler) handle_ollama_root(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return ollama.handle_ollama_root(req)
}

pub fn (mut h Handler) handle_ollama_version(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return ollama.handle_ollama_version(req)
}

pub fn (mut h Handler) handle_ollama_status(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	meta := h.ollama_model_meta()
	return ollama.handle_ollama_status(req, &meta)
}

pub fn (mut h Handler) handle_ollama_tags(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	meta := h.ollama_model_meta()
	return ollama.handle_ollama_tags(req, &meta)
}

pub fn (mut h Handler) handle_ollama_ps(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	meta := h.ollama_model_meta()
	return ollama.handle_ollama_ps(req, &meta)
}

pub fn (mut h Handler) handle_ollama_show(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	meta := h.ollama_model_meta()
	return ollama.handle_ollama_show(req, &meta)
}

pub fn (mut h Handler) handle_props_status(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return openai.handle_props_status(mut h.openai_st, req)
}

pub fn (mut h Handler) run_serialized(work fn ()) {
	h.infra_st.run_serialized(work)
}

pub fn (mut h Handler) get_thread_conn_fd() int {
	return h.infra_st.get_thread_conn_fd()
}

pub fn (mut h Handler) handle_anthropic_count_tokens(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.infra_st.handle_anthropic_count_tokens(req)
}

pub fn (mut h Handler) handle_answer_now(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.infra_st.handle_answer_now(req)
}

pub fn (mut h Handler) handle_admin_trace_activity(req nhttp.Request, query map[string]string) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.infra_st.handle_admin_trace_activity(req, query)
}

pub fn (mut h Handler) handle_admin_trace_treemap(req nhttp.Request, query map[string]string) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.infra_st.handle_admin_trace_treemap(req, query)
}

pub fn (mut h Handler) handle_admin_trace_account(req nhttp.Request, query map[string]string) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.infra_st.handle_admin_trace_account(req, query)
}

pub fn (mut h Handler) handle_admin_trace_export(req nhttp.Request, query map[string]string) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.infra_st.handle_admin_trace_export(req, query)
}

pub fn (mut h Handler) handle_admin_trace_toggle(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.infra_st.handle_admin_trace_toggle(req)
}

pub fn (mut h Handler) handle_api_events(req nhttp.Request, query map[string]string) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.infra_st.handle_api_events(req, query)
}

pub fn (mut h Handler) handle_responses_input_tokens(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.infra_st.handle_responses_input_tokens(req)
}

pub fn (mut h Handler) handle_responses_compact(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return h.infra_st.handle_responses_compact(req)
}

pub fn (mut h Handler) handle_get_response(req nhttp.Request, id string) nhttp.Response {
	h.ensure_callbacks_bound()
	return openai.handle_get_response(mut h.openai_st, req, id)
}

pub fn (mut h Handler) handle_delete_response(req nhttp.Request, id string) nhttp.Response {
	h.ensure_callbacks_bound()
	return openai.handle_delete_response(mut h.openai_st, req, id)
}

pub fn (mut h Handler) handle_chat_completions(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return openai.handle_chat_completions(mut h.openai_st, req)
}

pub fn (mut h Handler) handle_completions(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return openai.handle_completions(mut h.openai_st, req)
}

pub fn (mut h Handler) handle_responses(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return openai.handle_responses(mut h.openai_st, req)
}

pub fn (mut h Handler) handle_embeddings(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return openai.handle_embeddings(mut h.openai_st, req)
}

pub fn (mut h Handler) handle_rerank(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return openai.handle_rerank(mut h.openai_st, req)
}

pub fn (mut h Handler) handle_system_one(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return openai.handle_system_one(mut h.openai_st, req)
}

pub fn (mut h Handler) handle_system_one_config(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return openai.handle_system_one_config(mut h.openai_st, req)
}

pub fn (mut h Handler) handle_openai_decisions(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return openai.handle_openai_decisions(mut h.openai_st, req)
}

pub fn (mut h Handler) handle_tokenize(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return openai.handle_tokenize(mut h.openai_st, req)
}

pub fn (mut h Handler) handle_detokenize(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return openai.handle_detokenize(mut h.openai_st, req)
}

pub fn (mut h Handler) handle_apply_template(req nhttp.Request) nhttp.Response {
	h.ensure_callbacks_bound()
	return openai.handle_apply_template(mut h.openai_st, req)
}

fn (mut h Handler) run_mcp_csr_search(query string, defused_passages []string, top_k int, dim int) (string, bool) {
	cfg := h.cfg_store.snapshot()
	eg2 := openai.get_eg2_engine(mut h.openai_st, cfg.model_dir) or {
		return '{"ok":false,"error":"embedding_model_unavailable","detail":${infra.jstr(err.msg())}}', true
	}
	q_vecs := eg2.encode_embeddings_task([query], dim, .query) or {
		return '{"ok":false,"error":"embedding_failed","detail":${infra.jstr(err.msg())}}', true
	}
	if q_vecs.len != 1 || q_vecs[0].len != dim {
		return '{"ok":false,"error":"embedding_failed","detail":"unexpected query embedding shape"}', true
	}
	if h.opts.csr_graph_search_fn == unsafe { nil } {
		return '{"ok":false,"error":"csr_search_backend_unwired"}', true
	}
	mut raw_passages := [][]u8{cap: defused_passages.len}
	for dp in defused_passages {
		raw_passages << dp.bytes()
	}
	embed_fn := fn [eg2, dim] (_ []int, batch_passages [][]u8) ![][]f32 {
		mut texts := []string{cap: batch_passages.len}
		for bp in batch_passages {
			texts << bp.bytestr()
		}
		return eg2.encode_embeddings_task(texts, dim, .document)!
	}
	out := h.opts.csr_graph_search_fn(q_vecs[0], raw_passages, top_k, dim, embed_fn) or {
		return '{"ok":false,"error":${infra.jstr(err.msg())}}', true
	}
	top_passage_raw := if out.top_passage_idx >= 0 && out.top_passage_idx < defused_passages.len {
		defused_passages[out.top_passage_idx]
	} else {
		''
	}
	session_nonce := security.generate_content_boundary_nonce()
	scrubber := security.new_secret_scrubber(contracts.default_scrubber_max_secrets, contracts.default_scrubber_min_secret_len)
	framed_top := if top_passage_raw.len > 0 {
		security.sanitize_untrusted_boundary_payload(top_passage_raw, session_nonce, 'mcp:esv_csr_search',
			4096, &scrubber)
	} else {
		''
	}
	return '{"ok":true,"hits":${out.hits_json},"framed_top_passage":${infra.jstr(framed_top)},"recomputed_nodes":${out.recomputed_nodes},"recomputed_batches":${out.recomputed_batches},"storage_savings_ratio":${out.storage_savings_ratio:.6f},"cut_edges_before":${out.cut_edges_before},"cut_edges_after":${out.cut_edges_after},"num_blocks":${out.num_blocks}}', false
}

// serve_tcp_conn binds Handler-backed callbacks if needed before serving a connection.
pub fn (mut h Handler) serve_tcp_conn(mut conn net.TcpConn) {
	h.ensure_callbacks_bound()
	infra.serve_tcp_conn(mut h.infra_st, mut conn)
}
