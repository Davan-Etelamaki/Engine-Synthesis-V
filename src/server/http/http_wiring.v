// Callback binding between Handler's composed subpackage states and real
// production runtime helpers (heap-safe in new_handler; full Handler bindings
// after heap placement in start_server_with_opts).
module http

import config
import contracts
import crypto.sha256
import json2
import net
import net.http as nhttp
import scheduler
import server.admin
import server.image_agent
import server.image_routes
import server.infra
import server.prompt_assist
import server.protocols.anthropic
import server.protocols.mcp
import server.protocols.openai
import server.security
import server.web_tools
import server.wire
import strconv
import sync.stdatomic
import time
import tokenizer

const max_alarm_logged_codes = 256

@[heap]
struct AlarmLoggedCapState {
mut:
	warned bool
}

fn mark_alarm_code_logged(mut metrics_ref infra.ServerMetrics, code string, mut cap_state AlarmLoggedCapState) bool {
	metrics_ref.mu.@lock()
	defer {
		metrics_ref.mu.unlock()
	}
	if metrics_ref.alarm_logged[code] {
		return false
	}
	if metrics_ref.alarm_logged.len >= max_alarm_logged_codes {
		if !cap_state.warned {
			cap_state.warned = true
			eprintln('[http_wiring] warn=alarm_logged_cap_reached cap=${max_alarm_logged_codes}')
		}
		return false
	}
	metrics_ref.alarm_logged[code] = true
	return true
}

fn parse_digest128_hex(s string) ?infra.Digest128 {
	t := s.trim_space()
	if t.len != 32 {
		return none
	}
	hi := strconv.parse_uint(t[0..16], 16, 64) or {
		eprintln('[http_wiring] warn=invalid_digest128_hi err=${err}')
		return none
	}
	lo := strconv.parse_uint(t[16..32], 16, 64) or {
		eprintln('[http_wiring] warn=invalid_digest128_lo err=${err}')
		return none
	}
	return infra.Digest128{
		hi: hi
		lo: lo
	}
}

fn infra_to_sched_metrics(im &infra.InfraSchedMetrics) scheduler.SchedulerMetrics {
	return scheduler.SchedulerMetrics{
		active_jobs:         im.active_jobs
		prefill_jobs:        im.prefill_jobs
		decode_jobs:         im.decode_jobs
		completed_jobs:      im.completed_jobs
		cancelled_jobs:      im.cancelled_jobs
		faulted_jobs:        im.faulted_jobs
		preemptions:         im.preemptions
		total_decode_tokens: im.total_decode_tokens
		acc_a:               im.acc_a
		acc_w:               im.acc_w
		draft_accept_rate:   im.draft_accept_rate
		gs_hits:             im.gs_hits
		gs_misses:           im.gs_misses
		replay_hits:         im.replay_hits
		rewinds:             im.rewinds
		mtp_skipped_steps:   im.mtp_skipped_steps
		last_graph_bucket:   im.last_graph_bucket
		radix_prefix_hits:   im.radix_prefix_hits
		radix_prefix_tokens: im.radix_prefix_tokens
		radix_cached_pages:  im.radix_cached_pages
		prefix_ram_pages:    im.prefix_ram_pages
		prefix_disk_pages:   im.prefix_disk_pages
		prefix_ram_hits:     im.prefix_ram_hits
		prefix_disk_hits:    im.prefix_disk_hits
	}
}

fn telemetry_snap_to_openai(snap &infra.TelemetrySnapshot) openai.OpenAiTelemetrySnapshot {
	return openai.OpenAiTelemetrySnapshot{
		sched_m:           openai.OpenAiSchedMetricsSnapshot{
			active_jobs:        snap.sched_m.active_jobs
			prefill_jobs:       snap.sched_m.prefill_jobs
			decode_jobs:        snap.sched_m.decode_jobs
			radix_cached_pages: snap.sched_m.radix_cached_pages
		}
		total_pages:       snap.total_pages
		used_pages:        snap.used_pages
		disk_bytes:        snap.disk_bytes
		sm_count:          snap.sm_count
		page_size:         snap.page_size
		kv_vram_bytes:     snap.kv_vram_bytes
		radix_index_bytes: snap.radix_index_bytes
		evicted_pages:     snap.evicted_pages
		dropped_tokens:    snap.dropped_tokens
		xpool_evictions:   snap.xpool_evictions
		disk_encrypted:    snap.disk_encrypted
	}
}

// bind_heap_component_callbacks binds every callback that captures only
// heap-allocated component pointers, so callers of new_handler() never retain
// pointers into new_handler()'s stack frame.
fn bind_heap_component_callbacks(mut sec_st security.AuthSecurityState, mut infra_st infra.ServerInfraState, mut admin_st admin.AdminHandler, mut img_st image_routes.ImageRoutesHandler, mut agent_st image_agent.ImageAgentRouteState, mut pa_st prompt_assist.PromptAssistState, mut wt_st web_tools.WebToolsState, mut oai_st openai.OpenAiProtocolState, mut anth_st anthropic.AnthropicCtx, mut cfg_store config.ConfigStore, mut pt scheduler.PageTable, mut sched scheduler.Scheduler, mut metrics_ptr infra.ServerMetrics, mut fwd_state LiveForwardState, mut guest_guard scheduler.GuestModeGuard, mut branch_memo infra.BranchReadoutMemo, ns_hash u64, opts ServerOptions, tok_opt ?tokenizer.BpeTokenizer, vocab_strs []string, vocab_trie_ref &scheduler.TokenizerPrefixTree, owner_mode_str string) {
	mut cs_ref := &cfg_store
	mut pt_ref := &pt
	mut sched_ref := &sched
	mut metrics_ref := &metrics_ptr
	mut fs_ref := &fwd_state
	mut gg_ref := &guest_guard
	mut bm_ref := &branch_memo
	mut sec_ref := &sec_st
	mut infra_ref := &infra_st
	mut admin_ref := &admin_st
	mut wt_ref := &wt_st
	mut oai_ref := &oai_st
	mut img_ref := &img_st
	mut agent_ref := &agent_st
	mut pa_ref := &pa_st
	mut anth_ref := &anth_st

	// Shared telemetry & security closures (heap pointers only).
	sec_st.cfg_store = cs_ref
	sec_st.compaction_ops = scheduler.build_compaction_ops_hooks()
	sec_st.cognition_ops = scheduler.build_cognition_protocol_hooks()
	sec_st.namespace_hash = ns_hash
	sec_st.has_branch_memo = true
	sec_st.has_guest_guard = true
	sec_st.branch_memo_clear_fn = fn [mut bm_ref] () {
		bm_ref.clear()
	}
	sec_st.metrics_active_jobs_fn = fn [mut metrics_ref] () int {
		metrics_ref.mu.@lock()
		active := metrics_ref.active_jobs
		metrics_ref.mu.unlock()
		return active
	}

	oai_st.cognition_ops = scheduler.build_cognition_protocol_hooks()
	oai_st.canonicalize_tools_fn = scheduler.canonicalize_tools
	oai_st.canonicalize_chat_history_fn = scheduler.canonicalize_chat_history
	oai_st.resolve_loop_decision_fn = scheduler.resolve_loop_decision
	oai_st.render_chat_template_with_spans_fn = scheduler.render_chat_template_with_spans_for_protocol
	oai_st.pack_f16_multivector_fn = scheduler.pack_f16_multivector_for_protocol
	oai_st.validate_json_schema_output_fn = scheduler.validate_json_schema_output_for_protocol
	oai_st.load_eg2_fn = opts.load_eg2_fn
	admin_st.try_handle_runtime_integration_route_fn = fn [mut infra_ref] (req nhttp.Request, path string, query map[string]string) ?nhttp.Response {
		return infra_ref.try_handle_runtime_integration_route(req, path, query)
	}
	admin_st.api_monitor_json_fn = fn [mut infra_ref] () string {
		return infra_ref.api_monitor_json()
	}
	admin_st.infra_telemetry_fn = fn [infra_ref] () contracts.InfraTelemetryCounts {
		return infra_ref.infra_telemetry_ports()
	}
	if admin.admin_asset_paths().len == 0 {
		eprintln('[http_wiring] warn=admin_assets_empty')
	}
	admin_st.cfg_store = cs_ref
	admin_st.sched = sched_ref
	admin_st.buf_pool = infra_ref.buf_pool
	admin_st.branch_memo = bm_ref
	admin_st.lane_admission = infra_ref.lane_admission
	admin_st.image_st = img_ref
	admin_st.req_logger = infra_ref.req_logger
	admin_st.req_id_state = infra_ref.req_id_state
	admin_st.namespace_hash = ns_hash
	admin_st.has_model = opts.model != unsafe { nil }
	if opts.model != unsafe { nil } {
		admin_st.model_is_nemochonk = opts.model.active_arch.family == .nemochonk
		admin_st.model_dflash_ready = opts.model.dflash_ready()
		admin_st.model_dflash_block_size = if opts.model.dflash_ready() {
			opts.model.dflash.cfg.block_size
		} else {
			0
		}
	}
	admin_st.has_forward_fn = opts.forward_fn != none || opts.model != unsafe { nil } || opts.infer_fn != none
	admin_st.has_guest_guard = true
	admin_st.metrics_snap_fn = fn [metrics_ref] () admin.AdminMetricsSnapshot {
		ms := metrics_ref.read_snapshot()
		misses := if ms.hook_gs_lookups >= ms.hook_gs_hits {
			ms.hook_gs_lookups - ms.hook_gs_hits
		} else {
			u64(0)
		}
		return admin.AdminMetricsSnapshot{
			active_jobs:                 ms.active_jobs
			requests_total:              ms.requests_total
			prompt_tokens_total:         ms.prompt_tokens_total
			completion_tokens_total:     ms.completion_tokens_total
			decode_ms_sum:               ms.decode_ms_sum
			ttft_ms_sum:                 ms.ttft_ms_sum
			ttft_samples:                ms.ttft_samples
			last_ttft_ms:                ms.last_ttft_ms
			last_decode_tps:             ms.last_decode_tps
			last_prefill_tps:            ms.last_prefill_tps
			hook_accepted_draft:         ms.hook_accepted_draft
			hook_proposed_draft:         ms.hook_proposed_draft
			hook_gs_hits:                ms.hook_gs_hits
			hook_gs_lookups:             ms.hook_gs_lookups
			hook_gs_misses:              misses
			hook_gdn_discards:           ms.hook_gdn_discards
			tpl_ff_chunks:               ms.tpl_ff_chunks
			tpl_ff_tokens:               ms.tpl_ff_tokens
			dflash_drafts_total:         ms.dflash_drafts_total
			dflash_trimmed_tokens_total: ms.dflash_trimmed_tokens_total
			dflash_ctx_kv_appends:       ms.dflash_ctx_kv_appends_total
			dflash_avg_draft_us:         ms.dflash_avg_draft_us
			dflash_lm32k_active:         ms.dflash_lm32k_active
			dflash_block2_chains_total:  ms.dflash_block2_chains_total
		}
	}
	admin_st.recent_reqs_fn = fn [mut infra_ref] () []admin.AdminRecentReq {
		recent := infra_ref.snapshot_recent_requests()
		mut out := []admin.AdminRecentReq{cap: recent.len}
		for r in recent {
			out << admin.AdminRecentReq{
				timestamp_ms:      r.timestamp_ms
				prompt_tokens:     r.prompt_tokens
				completion_tokens: r.completion_tokens
				ttft_ms:           r.ttft_ms
				decode_tps:        r.decode_tps
				finish_reason:     r.finish_reason
			}
		}
		return out
	}
	mut alarm_cap := &AlarmLoggedCapState{}
	admin_st.alarm_mark_logged_fn = fn [mut metrics_ref, mut alarm_cap] (code string) bool {
		return mark_alarm_code_logged(mut metrics_ref, code, mut alarm_cap)
	}
	admin_st.gpu_health_json_fn = fn [mut metrics_ref] () string {
		if metrics_ref.gpu_health == unsafe { nil } {
			return '{}'
		}
		mut gh := metrics_ref.gpu_health
		return gh.snapshot().to_json()
	}
	admin_st.get_telemetry_snapshot_fn = fn [mut infra_ref, sched_ref, cs_ref] () infra.TelemetrySnapshot {
		if infra_ref.tel_bus != unsafe { nil } {
			if snap := infra_ref.tel_bus.read() {
				return snap
			}
		}
		if sched_ref == unsafe { nil } && cs_ref == unsafe { nil } {
			eprintln('[http_wiring] warn=telemetry_snapshot_refs_unavailable')
			return infra.TelemetrySnapshot{
				expert_heat_mode: 'unavailable'
			}
		}
		infra_ref.tel_snap_mu.@lock()
		defer {
			infra_ref.tel_snap_mu.unlock()
		}
		return admin.collect_telemetry_snapshot_from_refs(sched_ref, cs_ref)
	}
	if sched_ref != unsafe { nil } {
		mut mdl_vis := opts.model
		sched_ref.on_expert_heat_mode = fn [admin_ref] () string {
			if admin_ref.expert_heat != unsafe { nil } && admin_ref.expert_heat.num_layers > 0
				&& admin_ref.expert_heat.num_experts > 0 {
				return 'sampled'
			}
			return 'unavailable'
		}
		sched_ref.on_vision_cache_len = fn [mdl_vis] () int {
			if mdl_vis == unsafe { nil } || mdl_vis.vision_enc == unsafe { nil } {
				return 0
			}
			mut ve := mdl_vis.vision_enc
			enc_n := ve.encoder_cache.len()
			ve.cache.mu.@lock()
			mm_n := ve.cache.cached_embeds.len
			ve.cache.mu.unlock()
			return enc_n + mm_n
		}
	}

	// Infra heap-safe bindings.
	infra_st.cognition_ops = scheduler.build_cognition_protocol_hooks()
	infra_st.canonicalize_tools_fn = scheduler.canonicalize_tools
	infra_st.runtime_cognition_fn = fn [mut infra_ref, vocab_trie_ref] (req nhttp.Request) nhttp.Response {
		return admin.run_runtime_cognition_probe(mut infra_ref, vocab_trie_ref, req)
	}
	infra_st.runtime_parser_splade_fn = fn [mut infra_ref] (req nhttp.Request) nhttp.Response {
		return admin.run_runtime_parser_splade_probe(mut infra_ref, req)
	}
	infra_st.live_cidr_rules_fn = fn [mut sec_ref] () []security.CidrRule {
		return sec_ref.cidr_rules.clone()
	}
	infra_st.cjk_head_block_enabled = opts.cjk_head_block_enabled
	infra_st.tool_parser_hooks = opts.tool_parser_hooks
	infra_st.get_telemetry_snapshot_fn = admin_st.get_telemetry_snapshot_fn
	infra_st.collect_wiring_alarms_fn = fn [mut admin_ref] (cfg &config.RuntimeConfig, sched_m &infra.InfraSchedMetrics, req_tot u64, acc_tot u64, prop_tot u64, dflash_drafts u64, dflash_ctx_appends u64, eager_fb bool) []string {
		sm := infra_to_sched_metrics(sched_m)
		alarms := admin_ref.collect_wiring_alarms(cfg, &sm, req_tot, acc_tot, prop_tot,
			dflash_drafts, dflash_ctx_appends, eager_fb)
		mut out := []string{cap: alarms.len}
		for a in alarms {
			out << '${a.code}:${a.message}'
		}
		return out
	}
	infra_st.sched_snapshot_fn = fn [sched_ref] () infra.InfraSchedSnapshot {
		if sched_ref == unsafe { nil } {
			return infra.InfraSchedSnapshot{
				attached: false
			}
		}
		sm := sched_ref.metrics()
		return infra.InfraSchedSnapshot{
			attached:            true
			metrics:             admin.sched_metrics_to_infra(sm)
			eager_fallback:      sched_ref.recovery.is_eager_fallback()
			radix_prefix_tokens: sched_ref.radix_prefix_tokens_atomic()
		}
	}
	infra_st.kv_snapshot_fn = fn [pt_ref, gg_ref] (_ string) infra.InfraKvSnapshot {
		return infra.InfraKvSnapshot{
			pt_attached:          pt_ref != unsafe { nil }
			guest_guard_attached: gg_ref != unsafe { nil }
			total_pages:          if pt_ref != unsafe { nil } { pt_ref.pages.len } else { 0 }
			free_pages:           if pt_ref != unsafe { nil } { pt_ref.free_list.len } else { 0 }
			page_size:            if pt_ref != unsafe { nil } { pt_ref.page_size } else { 0 }
		}
	}
	infra_st.encode_prompt_fn = fn [infra_ref] (prompt string) []u32 {
		if tk := infra_ref.tok {
			return tk.encode_readonly(prompt)
		}
		return []u32{}
	}
	infra_st.default_chat_template_fn = fn [oai_ref] (req_tpl string) string {
		return openai.default_chat_template(oai_ref, req_tpl)
	}
	infra_st.prepare_server_tools_fn = fn [mut wt_ref] (mut req_map map[string]json2.Any, call_type string, path string) {
		wt_ref.prepare_server_tools_and_guards(mut req_map, call_type, path)
	}
	infra_st.next_hex_id_fn = fn [mut oai_ref] (prefix string) !string {
		return openai.next_hex_id(mut oai_ref, prefix)!
	}

	// WebTools heap-safe bindings.
	wt_st.infra_st = infra_ref
	wt_st.cfg_store = cs_ref
	wt_st.tool_parser_hooks = opts.tool_parser_hooks
	wt_st.tool_cfg = web_tools.WebToolsConfig{
		searxng_url:    opts.tool_cfg.searxng_url
		allowed_nets:   opts.tool_cfg.allowed_nets
		obscura_bin:    opts.tool_cfg.obscura_bin
		enable_obscura: opts.tool_cfg.enable_obscura
		home_dir:       opts.tool_cfg.home_dir
		tz:             opts.tool_cfg.tz
		no_proxy:       opts.tool_cfg.no_proxy
	}
	wt_st.thinking_sig_fn = fn [mut anth_ref] (msg_id string, model_name string, thinking_text string) string {
		return anthropic.anthropic_thinking_signature_for_model_in(mut anth_ref.sig_state,
			anth_ref.sig_cfg, msg_id, model_name, thinking_text)
	}

	// ImageAgent blob offload directory binding.
	agent_st.blob_offload_dir = cs_ref.snapshot().image_agent_blob_offload_dir

	// ImageRoutes heap-safe bindings.
	img_st.scoped_auth_configured_fn = fn [sec_ref] () bool {
		return sec_ref.scoped_auth.is_configured()
	}
	img_st.scoped_auth_authorize_fn = fn [sec_ref] (key string, scope string) bool {
		parsed := match scope.trim_space().to_lower() {
			'admin' { security.ApiKeyScope.admin }
			'inference' { security.ApiKeyScope.inference }
			else { security.ApiKeyScope.read }
		}
		return sec_ref.scoped_auth.authorize(key, parsed)
	}
	img_st.handle_metrics_fn = fn [mut admin_ref] (req nhttp.Request, query map[string]string) nhttp.Response {
		return admin_ref.handle_metrics(req, query)
	}
	img_st.handle_image_agent_commit_fn = fn [mut agent_ref] (req nhttp.Request) nhttp.Response {
		return agent_ref.handle_image_agent_commit(req)
	}
	img_st.handle_image_agent_steer_fn = fn [mut agent_ref] (req nhttp.Request) nhttp.Response {
		return agent_ref.handle_image_agent_steer(req)
	}
	img_st.handle_image_prompt_assist_fn = fn [mut pa_ref] (req nhttp.Request) nhttp.Response {
		return pa_ref.handle_image_prompt_assist(req)
	}
	img_st.handle_image_prompt_assist_stat_fn = fn [mut pa_ref] (req nhttp.Request) nhttp.Response {
		return pa_ref.handle_image_prompt_assist_status(req)
	}

	// OpenAI heap-safe state & callbacks.
	oai_st.cfg_store = cs_ref
	oai_st.tok = tok_opt
	oai_st.vocab_strs = vocab_strs
	oai_st.parse_logit_bias_with_text_fn = fn [vocab_strs] (req_map map[string]json2.Any) map[int]f32 {
		return parse_logit_bias_with_text_for_vocab(vocab_strs, req_map)
	}
	oai_st.has_infer_fn = opts.infer_fn != none
	oai_st.has_model_or_hooks = opts.model != unsafe { nil } || opts.forward_fn != none || opts.infer_fn != none
	oai_st.has_model_or_forward = opts.model != unsafe { nil } || opts.forward_fn != none
	oai_st.opts = openai.OpenAiOptionsView{
		cache_mode:   opts.cache_mode
		has_infer_fn: opts.infer_fn != none
		has_model:    opts.model != unsafe { nil }
	}
	oai_st.owner_mode_str = owner_mode_str
	oai_st.namespace_hash = ns_hash
	oai_st.resp_store = infra_ref.resp_store
	oai_st.req_id_state = infra_ref.req_id_state
	oai_st.compaction_secret = sec_ref.compaction_secret.clone()
	oai_st.force_ephemeral_compaction_secret = opts.auth_cfg.ephemeral_compaction_secret
	oai_st.compaction_home_dir = opts.auth_cfg.home_dir
	oai_st.compaction_key = sec_ref.persistent_compaction_key
	oai_st.cookie_signer = sec_ref.cookie_signer
	oai_st.scoped_auth = sec_ref.scoped_auth
	oai_st.metrics_snapshot_fn = fn [metrics_ref] () openai.OpenAiMetricsSnapshot {
		ms := metrics_ref.read_snapshot()
		return openai.OpenAiMetricsSnapshot{
			active_jobs:    ms.active_jobs
			requests_total: ms.requests_total
		}
	}
	oai_st.free_kv_pages_fn = fn [pt_ref] () int {
		if pt_ref == unsafe { nil } {
			return 0
		}
		return pt_ref.free_list.len
	}
	oai_st.radix_prefix_tokens_fn = fn [sched_ref] () u64 {
		if sched_ref == unsafe { nil } {
			return u64(0)
		}
		return sched_ref.radix_prefix_tokens_atomic()
	}
	oai_st.guest_guard_active_fn = fn [gg_ref] () bool {
		return gg_ref != unsafe { nil } && gg_ref.active
	}
	oai_st.branch_memo_get_fn = fn [mut bm_ref] (key_hex string) ?openai.OpenAiBranchReadoutValue {
		d := parse_digest128_hex(key_hex) or { return none }
		v := bm_ref.get(d) or { return none }
		return openai.OpenAiBranchReadoutValue{
			payload:       v.payload
			input_tokens:  v.input_tokens
			output_tokens: v.output_tokens
		}
	}
	oai_st.branch_memo_put_fn = fn [mut bm_ref] (key_hex string, val openai.OpenAiBranchReadoutValue) {
		d := parse_digest128_hex(key_hex) or { return }
		bm_ref.put(d, infra.BranchReadoutValue{
			payload:       val.payload
			input_tokens:  val.input_tokens
			output_tokens: val.output_tokens
		})
	}
	oai_st.fwd_lock_fn = fn [mut fs_ref] () {
		fs_ref.mu.@lock()
	}
	oai_st.fwd_unlock_fn = fn [mut fs_ref] () {
		fs_ref.mu.unlock()
	}
	oai_st.get_telemetry_snapshot_fn = fn [admin_ref] () openai.OpenAiTelemetrySnapshot {
		if admin_ref.get_telemetry_snapshot_fn == unsafe { nil } {
			eprintln('[http_wiring] warn=openai_telemetry_snapshot_fn_unwired')
			return openai.OpenAiTelemetrySnapshot{}
		}
		snap := admin_ref.get_telemetry_snapshot_fn()
		return telemetry_snap_to_openai(&snap)
	}
	oai_st.encode_prompt_tokens_fn = fn [mut infra_ref] (prompt string) []u32 {
		return infra_ref.encode_prompt_tokens(prompt)
	}
	oai_st.eval_request_loop_breaker_fn = fn [mut infra_ref] (msgs []tokenizer.ChatMessage) contracts.LoopBreakerDecision {
		return infra.eval_request_loop_breaker(mut infra_ref, msgs)
	}
	oai_st.apply_output_security_guards_fn = fn [mut wt_ref] (req_map map[string]json2.Any, path string, prompt_context string, response_text string, tools []contracts.ParsedToolCall, finish_reason string) (string, infra.ServerGuardResult) {
		return wt_ref.apply_output_security_guards(req_map, path, prompt_context, response_text,
			tools, finish_reason)
	}
	oai_st.prepare_server_tools_and_guards_fn = fn [mut wt_ref] (mut req_map map[string]json2.Any, call_type string, path string) {
		wt_ref.prepare_server_tools_and_guards(mut req_map, call_type, path)
	}
	oai_st.set_cjk_head_block_prompt_fn = opts.set_cjk_head_block_prompt_fn
	oai_st.tool_parser_hooks = opts.tool_parser_hooks
	oai_st.new_job_capture_fn = fn () openai.OpenAiJobCaptureHandle {
		mut cap := &JobCapture{}
		return openai.OpenAiJobCaptureHandle{
			raw:                voidptr(cap)
			timings_json_fn:    fn [cap] () string {
				return cap.timings.to_json()
			}
			prompt_ms_fn:       fn [cap] () f64 {
				return cap.timings.prompt_ms
			}
			first_forced_at_fn: fn [cap] () int {
				return cap.first_forced_at
			}
			logprobs_since_fn:  fn [cap] (cur int) ([]infra.TokenLogprob, int) {
				if cur >= 0 && cap.logprobs.len > cur {
					return cap.logprobs[cur..].clone(), cap.logprobs.len
				}
				return []infra.TokenLogprob{}, cap.logprobs.len
			}
			prompt_logprobs_fn: fn [cap] () []infra.TokenLogprob {
				return cap.prompt_logprobs.clone()
			}
		}
	}

	// Anthropic heap-safe state & callbacks.
	anth_st.cognition_ops = scheduler.build_cognition_protocol_hooks()
	anth_st.canonicalize_tools_fn = scheduler.canonicalize_tools
	anth_st.resolve_loop_decision_fn = scheduler.resolve_loop_decision
	anth_st.validate_json_schema_output_fn = scheduler.validate_json_schema_output_for_protocol
	anth_st.sig_state = sec_ref.anthropic_sig_state
	anth_st.sig_cfg = anthropic.AnthropicSigConfig{
		thinking_sig_key: opts.auth_cfg.thinking_sig_key
	}
	anth_st.cfg_store = cs_ref
	anth_st.req_id_state = infra_ref.req_id_state
	anth_st.vocab_strs = vocab_strs
	anth_st.tool_parser_hooks = opts.tool_parser_hooks
	anth_st.eval_loop_breaker_fn = fn [mut infra_ref] (msgs []tokenizer.ChatMessage) contracts.LoopBreakerDecision {
		return infra.eval_request_loop_breaker(mut infra_ref, msgs)
	}
	anth_st.prepare_server_tools_and_guards_fn = fn [mut wt_ref] (mut req_map map[string]json2.Any, call_type string, path string) {
		wt_ref.prepare_server_tools_and_guards(mut req_map, call_type, path)
	}
	anth_st.apply_output_security_guards_fn = fn [mut wt_ref] (req_map map[string]json2.Any, path string, prompt_context string, response_text string, tools []contracts.ParsedToolCall, finish_reason string) (string, bool) {
		san, g := wt_ref.apply_output_security_guards(req_map, path, prompt_context, response_text,
			tools, finish_reason)
		return san, g.audit_passed
	}
	anth_st.collect_stream_fallback_tool_calls_fn = fn [mut oai_ref] (raw_fb string, tools []tokenizer.ChatTool, finish_reason string, msgs []tokenizer.ChatMessage, req_map map[string]json2.Any, tool_choice_none bool, allow_parallel_tools bool, request_id string, path string) []contracts.ParsedToolCall {
		return openai.collect_stream_fallback_tool_calls_raw(mut oai_ref, raw_fb, tools,
			finish_reason, msgs, req_map, tool_choice_none, allow_parallel_tools, request_id,
			path)
	}
	bind_extended_component_callbacks(mut sec_st, mut infra_st, mut admin_st, mut img_st,
		mut agent_st, mut pa_st, mut wt_st, mut oai_st, mut anth_st, mut cfg_store, mut pt,
		mut sched, mut guest_guard, ns_hash, opts, tok_opt)
}

// ensure_callbacks_bound lazily binds Handler-backed callbacks on first dispatch
// when a Handler is constructed via new_handler() and returned by value without
// going through start_server_with_opts(). Once bound at the Handler's final
// address (or pre-bound before serving), this is a single pointer compare.
pub fn (mut h Handler) ensure_callbacks_bound() {
	cur := voidptr(&h)
	if unsafe { voidptr(stdatomic.load_u64(&u64(&h.callbacks_bound_ptr))) } != cur {
		h.bind_handler_callbacks()
	}
}

// bind_handler_callbacks binds callbacks that invoke Handler methods once the
// Handler lives on the heap (e.g. immediately inside start_server_with_opts).
pub fn (mut h Handler) bind_handler_callbacks() {
	cur := voidptr(&h)
	h.bind_mu.@lock()
	defer {
		h.bind_mu.unlock()
	}
	if unsafe { voidptr(stdatomic.load_u64(&u64(&h.callbacks_bound_ptr))) } == cur {
		return
	}
	mut h_ref := unsafe { &h }
	h.security_st.caller_can_access_response_fn = fn [mut h_ref] (req nhttp.Request, owner_hash string) bool {
		if owner_hash.len == 0 {
			return false
		}
		presented := wire.extract_presented_api_key(req)
		if presented.len > 0 {
			caller_hash := sha256.sum256(presented.bytes()).hex()
			if security.constant_time_eq(caller_hash, owner_hash) {
				return true
			}
			master_key := h_ref.active_api_key()
			if master_key.len > 0 && security.constant_time_eq(presented, master_key) {
				return true
			}
			return h_ref.security_st.scoped_auth.is_configured()
				&& h_ref.security_st.scoped_auth.authorize(presented, .admin)
		}
		cookie := wire.extract_session_cookie(req)
		if cookie.len > 0 && h_ref.security_st.cookie_signer.verify_session(cookie, time.now().unix()) {
			sess_hash := sha256.sum256('session:${cookie}'.bytes()).hex()
			return security.constant_time_eq(sess_hash, owner_hash)
		}
		return false
	}
	h.infra_st.owner_snapshot_fn = fn [h_ref] (_ int) infra.InfraOwnerSnapshot {
		if h_ref.owner == unsafe { nil } {
			return infra.InfraOwnerSnapshot{ owner_mode: h_ref.owner_mode.mode_str() }
		}
		ov := h_ref.owner.overlap_stats()
		return infra.InfraOwnerSnapshot{
			attached:        true
			owner_mode:      h_ref.owner.sched_mode().mode_str()
			preemption_debt: h_ref.owner.preemption_debt()
			ctrl_exec:       h_ref.owner.control_jobs_executed()
			step_index:      h_ref.owner.step_index()
			overlap_rounds:  ov.total_rounds
			bubbles_avoided: ov.bubbles_avoided
		}
	}
	h.infra_st.check_loopback_fn = fn [h_ref] (req nhttp.Request, path string) bool {
		return h_ref.check_loopback_dns_rebinding(req, path)
	}
	h.infra_st.live_cidr_rules_fn = fn [mut h_ref] () []security.CidrRule {
		return h_ref.live_cidr_rules()
	}
	h.admin_st.get_telemetry_snapshot_fn = fn [mut h_ref] () infra.TelemetrySnapshot {
		return h_ref.get_telemetry_snapshot()
	}
	h.infra_st.get_telemetry_snapshot_fn = h.admin_st.get_telemetry_snapshot_fn
	h.openai_st.get_telemetry_snapshot_fn = fn [mut h_ref] () openai.OpenAiTelemetrySnapshot {
		snap := h_ref.get_telemetry_snapshot()
		return telemetry_snap_to_openai(&snap)
	}
	h.infra_st.check_scoped_auth_fn = fn [mut h_ref] (req nhttp.Request, path string) (bool, nhttp.Status, string) {
		return h_ref.check_scoped_auth(req, path)
	}
	h.infra_st.check_supervisor_inference_gate_fn = fn [mut h_ref] (path string) ?nhttp.Response {
		return admin.p3_compat_state(mut h_ref.admin_st).check_supervisor_inference_gate(path)
	}
	h.infra_st.check_post_auth_guards_fn = fn [mut h_ref] (req nhttp.Request, path string) ?nhttp.Response {
		return h_ref.check_post_auth_guards(req, path)
	}
	h.infra_st.dispatch_sse_fn = fn [mut h_ref] (req nhttp.Request, path string, req_map map[string]json2.Any, mut conn net.TcpConn) {
		if admin.is_memory_shed_route(path) && h_ref.has_llm_backend() {
			if shed_resp := h_ref.check_memory_pressure_admission(path) {
				h_ref.write_sse_dispatch_error(mut conn, req, path, shed_resp, 503,
					'memory_pressure_high', 'dispatch_sse_mem_shed')
				return
			}
		}
		match path {
			'/v1/responses' {
				if !h_ref.has_llm_backend() {
					h_ref.write_sse_dispatch_error(mut conn, req, path, infra.responses_err(.service_unavailable, 'LLM inference backend is not enabled on this server', 'api_error', '', 'llm_backend_unavailable'), 503, 'llm_backend_unavailable', 'dispatch_sse_no_llm')
					return
				}
				openai.stream_responses_map(mut h_ref.openai_st, req_map, mut conn)
			}
			'/v1/chat/completions' {
				if !h_ref.has_llm_backend() {
					h_ref.write_sse_dispatch_error(mut conn, req, path, infra.err_resp(.service_unavailable, 'LLM inference backend is not enabled on this server', 'llm_backend_unavailable'), 503, 'llm_backend_unavailable', 'dispatch_sse_no_llm')
					return
				}
				openai.stream_chat_completions_map(mut h_ref.openai_st, req_map, mut conn)
			}
			'/v1/completions' {
				if !h_ref.has_llm_backend() {
					h_ref.write_sse_dispatch_error(mut conn, req, path, infra.err_resp(.service_unavailable, 'LLM inference backend is not enabled on this server', 'llm_backend_unavailable'), 503, 'llm_backend_unavailable', 'dispatch_sse_no_llm')
					return
				}
				openai.stream_completions_map(mut h_ref.openai_st, req_map, mut conn)
			}
			'/v1/messages', '/v1/messages/', '/v1/v1/messages', '/v1/v1/messages/' {
				if !h_ref.has_llm_backend() {
					h_ref.write_sse_dispatch_error(mut conn, req, path, anthropic.anthropic_err_resp(.service_unavailable, 'api_error', 'LLM inference backend is not enabled on this server'), 503, 'llm_backend_unavailable', 'dispatch_sse_no_llm')
					return
				}
				anthropic.stream_anthropic_messages_map(mut h_ref.anthropic_st, req_map, mut conn)
			}
			'/v1/image/agent/edit' {
				if h_ref.image_agent_st != unsafe { nil } {
					req_id := infra.resolve_request_id(h_ref.infra_st.req_id_state, req)
					h_ref.image_agent_st.stream_image_agent_edit_map(req_map, req_id, mut conn)
					return
				}
				h_ref.write_sse_dispatch_error(mut conn, req, path, infra.err_resp(.service_unavailable, 'Image agent backend is not enabled on this server', 'image_agent_unavailable'), 503, 'image_agent_unavailable', 'dispatch_sse_no_image_agent')
			}
			else {
				h_ref.write_sse_dispatch_error(mut conn, req, path, infra.err_resp(.not_found, 'Unknown SSE route', 'unknown_sse_route'), 404, 'unknown_sse_route', 'dispatch_sse_unknown_route')
			}
		}
	}
	h.infra_st.handle_request_fn = fn [mut h_ref] (req nhttp.Request, peer_ip string, already_admitted bool) nhttp.Response {
		return h_ref.handle_with_peer_admitted(req, peer_ip, already_admitted)
	}
	h.infra_st.owner_run_barrier_fn = fn [mut h_ref] (work fn ()) {
		if h_ref.owner != unsafe { nil } {
			h_ref.owner.run_barrier(work)
			return
		}
		h_ref.mu.@lock()
		defer {
			h_ref.mu.unlock()
		}
		work()
	}
	h.infra_st.encode_prompt_fn = fn [mut h_ref] (prompt string) []u32 {
		return h_ref.encode_prompt(prompt)
	}
	h.infra_st.compute_budget_fn = fn [mut h_ref] (prompt_toks int, params &contracts.SamplerParams, enable_think bool, extras &infra.RequestForwardExtras) infra.InfraRequestBudget {
		b := h_ref.compute_budget_for_request(prompt_toks, params, enable_think, extras)
		return infra.InfraRequestBudget{
			max_context_tokens: b.max_context_tokens
			reserved_pages:     b.reserved_pages
		}
	}
	h.infra_st.run_scheduled_request_fn = fn [mut h_ref] (prompt string, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int) {
		return h_ref.run_scheduled_request_opts(prompt, params, loop_dec, ban_eos, tools_json,
			response_format_json, extras)
	}

	// OpenAI Handler-backed callbacks.
	h.openai_st.active_api_key_fn = fn [mut h_ref] () string {
		return h_ref.active_api_key()
	}
	h.openai_st.apply_request_guest_and_sys_policy_fn = fn [mut h_ref] (mut extras infra.RequestForwardExtras, req nhttp.Request, prompt_tokens int, sys_tokens int, is_utility_route bool) {
		h_ref.apply_request_guest_and_sys_policy(mut extras, req, prompt_tokens, sys_tokens,
			is_utility_route)
	}
	h.openai_st.cached_stop_ids_fn = fn [mut h_ref] (ban_eos bool) []u32 {
		return h_ref.cached_stop_ids(ban_eos)
	}
	h.openai_st.compute_budget_for_request_fn = fn [mut h_ref] (prompt_toks int, params &contracts.SamplerParams, enable_think bool, extras &infra.RequestForwardExtras) openai.OpenAiContextBudget {
		b := h_ref.compute_budget_for_request(prompt_toks, params, enable_think, extras)
		return openai.OpenAiContextBudget{
			max_context_tokens: b.max_context_tokens
			reserved_pages:     b.reserved_pages
		}
	}
	h.openai_st.encode_prompt_fn = fn [mut h_ref] (prompt string) []u32 {
		return h_ref.encode_prompt(prompt)
	}
	h.openai_st.match_radix_prefix_tokens_fn = fn [mut h_ref] (prompt_ids []u32) int {
		return h_ref.match_radix_prefix_tokens(prompt_ids)
	}
	h.openai_st.maybe_run_chat_server_tools_fn = fn [mut h_ref] (msgs []tokenizer.ChatMessage, tools []tokenizer.ChatTool, enable_think bool, preserve_think bool, custom_tpl string, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, fwd_extras &infra.RequestForwardExtras, req_id string, content_str string, reasoning_str string, mut parsed_tcs []contracts.ParsedToolCall, mut tc_json_list []string, finish_reason string, prompt_toks int, comp_toks int) (string, string, string, int, int) {
		return h_ref.web_tools_st.maybe_run_chat_server_tools(msgs, tools, enable_think,
			preserve_think, custom_tpl, params, loop_dec, ban_eos, tools_json, response_format_json,
			fwd_extras, req_id, content_str, reasoning_str, mut parsed_tcs, mut tc_json_list,
			finish_reason, prompt_toks, comp_toks)
	}
	h.openai_st.next_req_id_fn = fn [mut h_ref] (prefix string) string {
		return h_ref.next_req_id(prefix)
	}
	h.openai_st.parse_logit_bias_with_text_fn = fn [h_ref] (req_map map[string]json2.Any) map[int]f32 {
		return h_ref.parse_logit_bias_with_text(req_map)
	}
	h.openai_st.prepare_multimodal_tokens_fn = fn [mut h_ref] (prompt string, media []infra.MediaAttachment) !([]u32, []contracts.ImageEmbedSpan) {
		return h_ref.prepare_multimodal_tokens(prompt, media)!
	}
	h.openai_st.run_decision_logits_fn = fn [mut h_ref] (prompt string, candidate_token_ids []u32) !([]f32, int, int, int) {
		return h_ref.run_decision_logits(prompt, candidate_token_ids)!
	}
	h.openai_st.run_scheduled_request_opts_fn = fn [mut h_ref] (prompt string, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int) {
		return h_ref.run_scheduled_request_opts(prompt, params, loop_dec, ban_eos, tools_json,
			response_format_json, extras)
	}
	h.openai_st.run_scheduled_request_with_cache_fn = fn [mut h_ref] (prompt string, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []infra.TokenLogprob, string, int) {
		return h_ref.run_scheduled_request_with_cache(prompt, params, loop_dec, ban_eos, tools_json,
			response_format_json, extras)
	}
	h.openai_st.run_scheduled_request_with_meta_fn = fn [mut h_ref] (prompt string, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []infra.TokenLogprob, string) {
		return h_ref.run_scheduled_request_with_meta(prompt, params, loop_dec, ban_eos, tools_json,
			response_format_json, extras)
	}
	h.openai_st.stream_chat_server_tool_followup_fn = fn [mut h_ref] (mut conn net.TcpConn, mut emit infra.SseEmitState, choice_pfx string, msgs []tokenizer.ChatMessage, tools []tokenizer.ChatTool, enable_think bool, preserve_think bool, custom_tpl string, c_params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, c_extras &infra.RequestForwardExtras, req_id string, init_tcs []contracts.ParsedToolCall, init_pt int, init_ct int, init_acc int, init_rej int) (string, int, int, int, int) {
		return h_ref.web_tools_st.stream_chat_server_tool_followup(mut conn, mut emit, choice_pfx,
			msgs, tools, enable_think, preserve_think, custom_tpl, c_params, loop_dec, ban_eos,
			tools_json, response_format_json, c_extras, req_id, init_tcs, init_pt, init_ct,
			init_acc, init_rej)
	}
	h.openai_st.stream_scheduled_request_opts_fn = fn [mut h_ref] (prompt string, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras &infra.RequestForwardExtras, on_start fn (int) bool, on_delta fn (contracts.StreamDelta) bool) (int, int, int, int, string, int) {
		return h_ref.stream_scheduled_request_opts(prompt, params, loop_dec, ban_eos, tools_json,
			response_format_json, extras, on_start, on_delta)
	}
	h.openai_st.stream_scheduled_request_with_cache_fn = fn [mut h_ref] (prompt string, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras &infra.RequestForwardExtras, on_start fn (int) bool, on_delta fn (contracts.StreamDelta) bool) (int, int, int, int, string, int, string, int) {
		return h_ref.stream_scheduled_request_with_cache(prompt, params, loop_dec, ban_eos,
			tools_json, response_format_json, extras, on_start, on_delta)
	}

	// Admin, Security, Anthropic, and WebTools Handler-backed callbacks.
	h.admin_st.run_serialized_fn = fn [mut h_ref] (work fn ()) {
		h_ref.infra_st.run_serialized(work)
	}
	h.admin_st.encode_prompt_fn = fn [mut h_ref] (prompt string) []u32 {
		return h_ref.encode_prompt(prompt)
	}
	h.admin_st.run_scheduled_request_opts_fn = fn [mut h_ref] (prompt string, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, req_id string) string {
		_, _, _, _, _, fin, _ := h_ref.run_scheduled_request_opts(prompt, params, loop_dec, ban_eos,
			tools_json, response_format_json, &infra.RequestForwardExtras{
				request_id: req_id
			})
		return fin
	}

	h.security_st.encode_prompt_fn = fn [mut h_ref] (prompt string) []u32 {
		return h_ref.encode_prompt(prompt)
	}
	h.security_st.run_serialized_fn = fn [mut h_ref] (work fn ()) {
		h_ref.infra_st.run_serialized(work)
	}

	h.anthropic_st.default_chat_template_fn = fn [h_ref] (req_tpl string) string {
		return openai.default_chat_template(h_ref.openai_st, req_tpl)
	}
	h.anthropic_st.encode_prompt_fn = fn [mut h_ref] (prompt string) []u32 {
		return h_ref.encode_prompt(prompt)
	}
	h.anthropic_st.next_hex_id_fn = fn [mut h_ref] (prefix string) !string {
		return openai.next_hex_id(mut h_ref.openai_st, prefix)!
	}
	h.anthropic_st.next_req_id_fn = fn [mut h_ref] (prefix string) string {
		return h_ref.next_req_id(prefix)
	}
	h.anthropic_st.prepare_multimodal_tokens_fn = fn [mut h_ref] (prompt string, media []infra.MediaAttachment) !([]u32, []contracts.ImageEmbedSpan) {
		return h_ref.prepare_multimodal_tokens(prompt, media)!
	}
	h.anthropic_st.match_radix_prefix_tokens_multimodal_fn = fn [mut h_ref] (prompt_ids []u32, image_spans []contracts.ImageEmbedSpan) int {
		return h_ref.match_radix_prefix_tokens_multimodal(prompt_ids, image_spans)
	}
	h.anthropic_st.compute_budget_for_request_fn = fn [mut h_ref] (prompt_toks int, params &contracts.SamplerParams, enable_think bool) infra.InfraRequestBudget {
		b := h_ref.compute_budget_for_request(prompt_toks, params, enable_think, &infra.RequestForwardExtras{})
		return infra.InfraRequestBudget{
			max_context_tokens: b.max_context_tokens
			reserved_pages:     b.reserved_pages
		}
	}
	h.anthropic_st.run_scheduled_request_with_cache_fn = fn [mut h_ref] (prompt string, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, string, int) {
		deltas, pt, ct, acc, rej, fin, step, _, ck, cp := h_ref.run_scheduled_request_with_cache(prompt,
			params, loop_dec, ban_eos, tools_json, response_format_json, extras)
		return deltas, pt, ct, acc, rej, fin, step, ck, cp
	}
	h.anthropic_st.stream_scheduled_request_with_cache_fn = fn [mut h_ref] (prompt string, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras &infra.RequestForwardExtras, on_start fn (int) bool, on_delta fn (contracts.StreamDelta) bool) (int, int, int, int, string, int, string, int) {
		return h_ref.stream_scheduled_request_with_cache(prompt, params, loop_dec, ban_eos,
			tools_json, response_format_json, extras, on_start, on_delta)
	}
	h.anthropic_st.maybe_run_anthropic_server_tools_fn = fn [mut h_ref] (msgs []tokenizer.ChatMessage, tools []tokenizer.ChatTool, enable_think bool, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, tools_json string, out_rf_json string, msg_id string, anth_text string, anth_reason string, mut anth_parsed_tcs []contracts.ParsedToolCall, stop_reason string, prompt_toks int, comp_toks int) (string, string, string, int, int) {
		return h_ref.web_tools_st.maybe_run_anthropic_server_tools(msgs, tools, enable_think,
			params, loop_dec, tools_json, out_rf_json, &infra.RequestForwardExtras{
				request_id: msg_id
			}, msg_id, anth_text, anth_reason, mut anth_parsed_tcs, stop_reason, prompt_toks,
			comp_toks)
	}
	h.anthropic_st.stream_anthropic_server_tool_followup_fn = fn [mut h_ref] (mut conn net.TcpConn, mut emit infra.SseEmitState, msg_id string, msgs []tokenizer.ChatMessage, tools []tokenizer.ChatTool, enable_think bool, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, tools_json string, response_format_json string, init_tcs []contracts.ParsedToolCall, init_ct int) (string, int) {
		return h_ref.web_tools_st.stream_anthropic_server_tool_followup(mut conn, mut emit, msg_id,
			msgs, tools, enable_think, params, loop_dec, tools_json, response_format_json,
			&infra.RequestForwardExtras{
				request_id: msg_id
			}, init_tcs, init_ct)
	}

	h.web_tools_st.run_scheduled_request_with_cache_fn = fn [mut h_ref] (prompt string, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, req_id string) ([]contracts.StreamDelta, int, int, string) {
		deltas, pt, ct, _, _, fin, _, _, _, _ := h_ref.run_scheduled_request_with_cache(prompt,
			params, loop_dec, ban_eos, tools_json, response_format_json, &infra.RequestForwardExtras{
				request_id: req_id
			})
		return deltas, pt, ct, fin
	}
	h.web_tools_st.next_hex_id_fn = fn [mut h_ref] (prefix string) !string {
		return openai.next_hex_id(mut h_ref.openai_st, prefix)!
	}
	h.openai_st.maybe_run_responses_server_tools_fn = fn [mut h_ref] (prep &openai.PreparedResponsesRequest, resp_id string, text string, reasoning_txt string, mut parsed_tcs []contracts.ParsedToolCall, finish_reason string, prompt_toks int, comp_toks int) (string, string, string, int, int) {
		return h_ref.web_tools_st.maybe_run_responses_server_tools(prep, resp_id, text,
			reasoning_txt, mut parsed_tcs, finish_reason, prompt_toks, comp_toks)
	}
	h.openai_st.stream_responses_server_tool_followup_fn = fn [mut h_ref] (prep &openai.PreparedResponsesRequest, resp_id string, send_ev fn (string, string) bool, mut st openai.ResponsesStreamState, init_tcs []contracts.ParsedToolCall, init_pt int, init_ct int) (string, int, int) {
		return h_ref.web_tools_st.stream_responses_server_tool_followup(prep, resp_id, send_ev,
			mut st, init_tcs, init_pt, init_ct)
	}
	h.web_tools_st.stream_scheduled_request_with_cache_fn = fn [mut h_ref] (prompt string, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, req_id string, on_start fn (int) bool, on_delta fn (contracts.StreamDelta) bool) (int, int, int, int, string) {
		pt, ct, acc, rej, fin, _, _, _ := h_ref.stream_scheduled_request_with_cache(prompt, params,
			loop_dec, ban_eos, tools_json, response_format_json, &infra.RequestForwardExtras{
				request_id: req_id
			}, on_start, on_delta)
		return pt, ct, acc, rej, fin
	}
	h.mcp_ctx_tmpl = mcp.McpCtx{
		authorize_scope:   fn [mut h_ref] (r nhttp.Request, scope string) (bool, string) {
			mut parsed_scope := security.ApiKeyScope.read
			match scope {
				'read' {
					parsed_scope = .read
				}
				'inference' {
					parsed_scope = .inference
				}
				'admin' {
					parsed_scope = .admin
				}
				else {
					return false, 'unknown_scope'
				}
			}
			ok, _, err_msg := h_ref.check_auth_for_scope(r, '/mcp', parsed_scope)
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
			if h_ref.opts.model != unsafe { nil } || h_ref.opts.forward_fn != none
				|| h_ref.opts.infer_fn != none {
				params := contracts.normalize_sampler_params(contracts.SamplerParams{
					temperature: 0.0
					max_tokens:  1
				})
				loop_dec := contracts.LoopDecision{
					enable_thinking: false
					passes:          1
				}
				_, _, _, _, _, fin, _ := h_ref.run_scheduled_request_opts(prompt, &params, loop_dec,
					false, '', '', &infra.RequestForwardExtras{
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
	// Publish bound pointer only after all closures and mcp_ctx_tmpl are populated.
	stdatomic.store_u64(unsafe { &u64(&h.callbacks_bound_ptr) }, u64(cur))
}

fn (mut h Handler) write_sse_dispatch_error(mut conn net.TcpConn, req nhttp.Request, path string, resp nhttp.Response, status int, code string, ctx string) {
	if h.infra_st.req_id_state != unsafe { nil } {
		infra.set_conn_sse_outcome_box(h.infra_st.req_id_state, conn.handle, status, code)
	}
	out_resp := h.apply_cors(resp, req, path)
	infra.write_http_response_logged(mut conn, out_resp, false, ctx)
}
