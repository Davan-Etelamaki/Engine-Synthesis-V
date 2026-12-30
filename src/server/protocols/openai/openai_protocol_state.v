// Composed OpenAiProtocolState and ResponsesMetadataStore owning per-server
// OpenAI protocol metadata, compaction key, System One idempotency store, and
// caller-injected narrow capability callbacks without Handler receivers or globals.
module openai

import config
import contracts
import json2
import net
import net.http
import server.infra
import server.security
import sync
import sync.stdatomic
import time
import tokenizer

pub const responses_meta_max_entries = 2048
pub const responses_meta_max_bytes = 64 * 1024 * 1024
pub const responses_meta_ttl_sec = i64(86400)

@[heap]
struct WorkerAbortFlag {
mut:
	flag i64
}

pub struct OpenAiOptionsView {
pub mut:
	cache_mode         string = 'NVFP4'
	has_infer_fn       bool
	has_model          bool
	has_vision_encoder bool
}

pub struct OpenAiMetricsSnapshot {
pub:
	active_jobs    int
	requests_total u64
}

pub struct OpenAiSchedMetricsSnapshot {
pub:
	active_jobs        int
	prefill_jobs       int
	decode_jobs        int
	radix_cached_pages int
	prefix_ram_pages   int
	prefix_disk_pages  int
	prefix_ram_hits    u64
	prefix_disk_hits   u64
}

pub struct OpenAiTelemetrySnapshot {
pub:
	sched_m           OpenAiSchedMetricsSnapshot
	total_pages       int
	used_pages        int
	disk_bytes        u64
	sm_count          int
	page_size         int
	kv_vram_bytes     u64
	radix_index_bytes u64
	evicted_pages     u64
	dropped_tokens    u64
	xpool_evictions   u64
	disk_encrypted    bool
}

pub struct OpenAiContextBudget {
pub:
	max_context_tokens int
	reserved_pages     int
}

pub struct OpenAiBranchReadoutValue {
pub:
	payload       string
	input_tokens  int
	output_tokens int
}

const zero_timings_json = '{"prompt_n":0,"prompt_ms":0.000,"prompt_per_token_ms":0.0000,"prompt_per_second":0.00,"predicted_n":0,"predicted_ms":0.000,"predicted_per_token_ms":0.0000,"predicted_per_second":0.00,"cache_n":0,"ttft_ms":0.000,"total_ms":0.000}'

// OpenAiJobCaptureHandle exposes a heap-backed server.http.JobCapture allocated
// via OpenAiProtocolState.new_job_capture_fn without importing server.http.
pub struct OpenAiJobCaptureHandle {
pub:
	raw                voidptr                                 = unsafe { nil }
	timings_json_fn    fn () string                            = unsafe { nil }
	prompt_ms_fn       fn () f64                               = unsafe { nil }
	first_forced_at_fn fn () int                               = unsafe { nil }
	logprobs_since_fn  fn (int) ([]infra.TokenLogprob, int)    = unsafe { nil }
	prompt_logprobs_fn fn () []infra.TokenLogprob              = unsafe { nil }
}

pub fn (c OpenAiJobCaptureHandle) timings_json() string {
	if c.timings_json_fn != unsafe { nil } {
		return c.timings_json_fn()
	}
	return zero_timings_json
}

pub fn (c OpenAiJobCaptureHandle) prompt_ms() f64 {
	if c.prompt_ms_fn != unsafe { nil } {
		return c.prompt_ms_fn()
	}
	return 0.0
}

pub fn (c OpenAiJobCaptureHandle) first_forced_at() int {
	if c.first_forced_at_fn != unsafe { nil } {
		return c.first_forced_at_fn()
	}
	return -1
}

pub fn (c OpenAiJobCaptureHandle) logprobs_since(cur int) ([]infra.TokenLogprob, int) {
	if c.logprobs_since_fn != unsafe { nil } {
		return c.logprobs_since_fn(cur)
	}
	return []infra.TokenLogprob{}, cur
}

pub fn (c OpenAiJobCaptureHandle) prompt_logprobs() []infra.TokenLogprob {
	if c.prompt_logprobs_fn != unsafe { nil } {
		return c.prompt_logprobs_fn()
	}
	return []infra.TokenLogprob{}
}

@[heap]
pub struct ResponsesMetadataStore {
mut:
	mu          sync.Mutex
	meta        map[string]string
	created_at  map[string]i64
	order       []string
	total_bytes i64
}

@[heap]
pub struct OpenAiProtocolState {
pub mut:
	responses_meta                    &ResponsesMetadataStore            = &ResponsesMetadataStore{}
	compaction_key                    &security.PersistentCompactionKey  = &security.PersistentCompactionKey{}
	s1_idem                           &SystemOneIdemStore                = new_system_one_idem_store()
	cfg_store                         &config.ConfigStore                = unsafe { nil }
	tok                               ?tokenizer.BpeTokenizer
	vocab_strs                        []string
	has_infer_fn                      bool
	has_model_or_hooks                bool
	has_model_or_forward              bool
	eg2_mu                            sync.Mutex
	eg2_engine                        ?contracts.EmbeddingEnginePort
	eg2_model_path                    string
	load_eg2_fn                       contracts.EmbeddingLoaderFn        = unsafe { nil }
	mu                                sync.Mutex
	fwd_mu                            sync.Mutex
	req_seq                           i64                                = 1
	opts                              OpenAiOptionsView
	owner_mode_str                    string                             = 'off'
	namespace_hash                    u64
	resp_store                        &infra.ResponseStateStore          = unsafe { nil }
	req_id_state                      &infra.RequestIdStateBox           = unsafe { nil }
	compaction_secret                 []u8
	force_ephemeral_compaction_secret bool
	compaction_home_dir               string
	cookie_signer                     security.HmacCookieSigner
	scoped_auth                       security.ScopedApiKeyStore
	metrics_snapshot_fn               fn () OpenAiMetricsSnapshot                                                                                                                                                                                                                                                                       = unsafe { nil }
	free_kv_pages_fn                  fn () int                                                                                                                                                                                                                                                                                         = unsafe { nil }
	radix_prefix_tokens_fn            fn () u64                                                                                                                                                                                                                                                                                         = unsafe { nil }
	guest_guard_active_fn             fn () bool                                                                                                                                                                                                                                                                                        = unsafe { nil }
	branch_memo_get_fn                fn (string) ?OpenAiBranchReadoutValue                                                                                                                                                                                                                                                             = unsafe { nil }
	branch_memo_put_fn                fn (string, OpenAiBranchReadoutValue)                                                                                                                                                                                                                                                             = unsafe { nil }
	fwd_lock_fn                       fn ()                                                                                                                                                                                                                                                                                             = unsafe { nil }
	fwd_unlock_fn                     fn ()                                                                                                                                                                                                                                                                                             = unsafe { nil }
	active_api_key_fn                 fn () string                                                                                                                                                                                                                                                                                      = unsafe { nil }
	apply_auto_truncation_if_needed_fn fn (map[string]json2.Any, int, mut []tokenizer.ChatMessage, []tokenizer.ChatTool, bool, bool, string, string) !string                                                                                                                                                                            = unsafe { nil }
	apply_output_security_guards_fn   fn (map[string]json2.Any, string, string, string, []contracts.ParsedToolCall, string) (string, infra.ServerGuardResult)                                                                                                                                                                           = unsafe { nil }
	apply_request_guest_and_sys_policy_fn fn (mut infra.RequestForwardExtras, http.Request, int, int, bool)                                                                                                                                                                                                                             = unsafe { nil }
	cached_stop_ids_fn                fn (bool) []u32                                                                                                                                                                                                                                                                                   = unsafe { nil }
	compute_budget_for_request_fn     fn (int, &contracts.SamplerParams, bool, &infra.RequestForwardExtras) OpenAiContextBudget                                                                                                                                                                                                         = unsafe { nil }
	encode_prompt_fn                  fn (string) []u32                                                                                                                                                                                                                                                                                 = unsafe { nil }
	encode_prompt_tokens_fn           fn (string) []u32                                                                                                                                                                                                                                                                                 = unsafe { nil }
	eval_request_loop_breaker_fn      fn ([]tokenizer.ChatMessage) contracts.LoopBreakerDecision                                                                                                                                                                                                                                        = unsafe { nil }
	get_telemetry_snapshot_fn         fn () OpenAiTelemetrySnapshot                                                                                                                                                                                                                                                                     = unsafe { nil }
	match_radix_prefix_tokens_fn      fn ([]u32) int                                                                                                                                                                                                                                                                                    = unsafe { nil }
	maybe_run_chat_server_tools_fn    fn ([]tokenizer.ChatMessage, []tokenizer.ChatTool, bool, bool, string, &contracts.SamplerParams, contracts.LoopDecision, bool, string, string, &infra.RequestForwardExtras, string, string, string, mut []contracts.ParsedToolCall, mut []string, string, int, int) (string, string, string, int, int) = unsafe { nil }
	maybe_run_responses_server_tools_fn fn (&PreparedResponsesRequest, string, string, string, mut []contracts.ParsedToolCall, string, int, int) (string, string, string, int, int)                                                                                                                                                     = unsafe { nil }
	next_req_id_fn                    fn (string) string                                                                                                                                                                                                                                                                                = unsafe { nil }
	parse_logit_bias_with_text_fn     fn (map[string]json2.Any) map[int]f32                                                                                                                                                                                                                                                             = unsafe { nil }
	prepare_multimodal_tokens_fn      fn (string, []infra.MediaAttachment) !([]u32, []contracts.ImageEmbedSpan)                                                                                                                                                                                                                       = unsafe { nil }
	prepare_server_tools_and_guards_fn fn (mut map[string]json2.Any, string, string)                                                                                                                                                                                                                                                    = unsafe { nil }
	run_decision_logits_fn            fn (string, []u32) !([]f32, int, int, int)                                                                                                                                                                                                                                                        = unsafe { nil }
	run_scheduled_request_opts_fn     fn (string, &contracts.SamplerParams, contracts.LoopDecision, bool, string, string, &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int)                                                                                                                       = unsafe { nil }
	run_scheduled_request_with_cache_fn fn (string, &contracts.SamplerParams, contracts.LoopDecision, bool, string, string, &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []infra.TokenLogprob, string, int)                                                                                  = unsafe { nil }
	run_scheduled_request_with_meta_fn fn (string, &contracts.SamplerParams, contracts.LoopDecision, bool, string, string, &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []infra.TokenLogprob, string)                                                                                          = unsafe { nil }
	stream_chat_server_tool_followup_fn fn (mut net.TcpConn, mut infra.SseEmitState, string, []tokenizer.ChatMessage, []tokenizer.ChatTool, bool, bool, string, &contracts.SamplerParams, contracts.LoopDecision, bool, string, string, &infra.RequestForwardExtras, string, []contracts.ParsedToolCall, int, int, int, int) (string, int, int, int, int) = unsafe { nil }
	stream_responses_server_tool_followup_fn fn (&PreparedResponsesRequest, string, fn (string, string) bool, mut ResponsesStreamState, []contracts.ParsedToolCall, int, int) (string, int, int)                                                                                                                                        = unsafe { nil }
	stream_scheduled_request_opts_fn  fn (string, &contracts.SamplerParams, contracts.LoopDecision, bool, string, string, &infra.RequestForwardExtras, fn (int) bool, fn (contracts.StreamDelta) bool) (int, int, int, int, string, int)                                                                                                = unsafe { nil }
	stream_scheduled_request_with_cache_fn fn (string, &contracts.SamplerParams, contracts.LoopDecision, bool, string, string, &infra.RequestForwardExtras, fn (int) bool, fn (contracts.StreamDelta) bool) (int, int, int, int, string, int, string, int)                                                                               = unsafe { nil }
	new_job_capture_fn                fn () OpenAiJobCaptureHandle                                                                                                                                                                                                                                                                      = unsafe { nil }
	set_cjk_head_block_prompt_fn      fn (string)                                                                                                                                                                                                                                                                                       = unsafe { nil }
	tool_parser_hooks                 infra.ToolParserHooks
	cognition_ops                     contracts.CognitionProtocolHooks
	canonicalize_tools_fn             fn ([]tokenizer.ChatTool) []tokenizer.ChatTool                                                                                                                                                                                                                                                    = unsafe { nil }
	canonicalize_chat_history_fn      fn ([]tokenizer.ChatMessage, string) ([]tokenizer.ChatMessage, string)                                                                                                                                                                                                                            = unsafe { nil }
	resolve_loop_decision_fn          fn (int, bool, bool, int, ?bool) contracts.LoopDecision                                                                                                                                                                                                                                           = unsafe { nil }
	render_chat_template_with_spans_fn fn (string, []tokenizer.ChatMessage, bool, bool, []tokenizer.ChatTool) !contracts.JinjaRenderResult                                                                                                                                                                                              = unsafe { nil }
	pack_f16_multivector_fn           fn ([][]f32) !([]u8, []contracts.MultivectorSliceDesc, []int)                                                                                                                                                                                                                                     = unsafe { nil }
	validate_json_schema_output_fn    fn (string, string, []string) bool                                                                                                                                                                                                                                                                = unsafe { nil }
	should_keep_decoded_stream_fn     fn (int, string) bool                                                                                                                                                                                                                                                                             = unsafe { nil }
	system_one_template_fast_forward_fn fn (string, string, bool) string                                                                                                                                                                                                                                                                = unsafe { nil }
	parse_request_budget_extras_fn      fn (map[string]json2.Any, map[int]f32, bool, int) !infra.RequestForwardExtras                                                                                                                                                                                                                   = unsafe { nil }
}

pub fn new_openai_protocol_state() &OpenAiProtocolState {
	return &OpenAiProtocolState{
		responses_meta: &ResponsesMetadataStore{}
		compaction_key: &security.PersistentCompactionKey{}
		s1_idem:        new_system_one_idem_store()
	}
}

fn openai_branch_digest_hex(parts []string) string {
	d := infra.compute_digest128_parts(parts)
	return '${d.hi:016x}${d.lo:016x}'
}

fn with_openai_budget_headers(resp http.Response, budget OpenAiContextBudget) http.Response {
	if budget.max_context_tokens <= 0 {
		return resp
	}
	mut r := resp
	infra.header_set_custom_logged(mut r.header, 'X-ESV-Max-Context-Tokens', budget.max_context_tokens.str())
	infra.header_set_custom_logged(mut r.header, 'X-ESV-Reserved-Pages', budget.reserved_pages.str())
	return r
}

fn (ctx &OpenAiProtocolState) has_infer() bool {
	return ctx.has_infer_fn || ctx.opts.has_infer_fn
}

fn (ctx &OpenAiProtocolState) has_model() bool {
	return ctx.opts.has_model
}

fn (ctx &OpenAiProtocolState) has_vision_encoder() bool {
	return ctx.opts.has_model && ctx.opts.has_vision_encoder
}

fn (ctx &OpenAiProtocolState) new_job_capture() OpenAiJobCaptureHandle {
	if ctx.new_job_capture_fn != unsafe { nil } {
		return ctx.new_job_capture_fn()
	}
	return OpenAiJobCaptureHandle{}
}

fn (ctx &OpenAiProtocolState) set_cjk_head_block_prompt(prompt string) {
	if ctx.set_cjk_head_block_prompt_fn != unsafe { nil } {
		ctx.set_cjk_head_block_prompt_fn(prompt)
	}
}

fn (ctx &OpenAiProtocolState) metrics_snapshot() OpenAiMetricsSnapshot {
	if ctx.metrics_snapshot_fn != unsafe { nil } {
		return ctx.metrics_snapshot_fn()
	}
	return OpenAiMetricsSnapshot{}
}

fn (ctx &OpenAiProtocolState) free_kv_pages() int {
	if ctx.free_kv_pages_fn != unsafe { nil } {
		return ctx.free_kv_pages_fn()
	}
	return 0
}

fn (ctx &OpenAiProtocolState) radix_prefix_tokens() u64 {
	if ctx.radix_prefix_tokens_fn != unsafe { nil } {
		return ctx.radix_prefix_tokens_fn()
	}
	return u64(0)
}

fn (ctx &OpenAiProtocolState) guest_guard_active() bool {
	if ctx.guest_guard_active_fn != unsafe { nil } {
		return ctx.guest_guard_active_fn()
	}
	return true
}

fn (ctx &OpenAiProtocolState) has_branch_memo() bool {
	return ctx.branch_memo_get_fn != unsafe { nil } && ctx.branch_memo_put_fn != unsafe { nil }
}

fn (ctx &OpenAiProtocolState) branch_memo_get(key string) ?OpenAiBranchReadoutValue {
	if ctx.branch_memo_get_fn != unsafe { nil } {
		return ctx.branch_memo_get_fn(key)
	}
	return none
}

fn (ctx &OpenAiProtocolState) branch_memo_put(key string, val OpenAiBranchReadoutValue) {
	if ctx.branch_memo_put_fn != unsafe { nil } {
		ctx.branch_memo_put_fn(key, val)
	}
}

fn (mut ctx OpenAiProtocolState) fwd_lock() {
	if ctx.fwd_lock_fn != unsafe { nil } && ctx.fwd_unlock_fn != unsafe { nil } {
		ctx.fwd_lock_fn()
		return
	}
	ctx.fwd_mu.@lock()
}

fn (mut ctx OpenAiProtocolState) fwd_unlock() {
	if ctx.fwd_lock_fn != unsafe { nil } && ctx.fwd_unlock_fn != unsafe { nil } {
		ctx.fwd_unlock_fn()
		return
	}
	ctx.fwd_mu.unlock()
}

fn (mut ctx OpenAiProtocolState) effective_compaction_secret_bytes() []u8 {
	secret := if ctx.compaction_key == unsafe { nil } {
		ctx.compaction_secret.clone()
	} else {
		effective_compaction_secret(mut ctx.compaction_key, ctx.compaction_secret,
			ctx.force_ephemeral_compaction_secret, ctx.compaction_home_dir)
	}
	if secret.len < 32 {
		eprintln('[server] err=compaction_secret_invalid len=${secret.len}')
		return []u8{}
	}
	return secret
}

fn (mut ctx OpenAiProtocolState) active_api_key() string {
	if ctx.active_api_key_fn != unsafe { nil } {
		return ctx.active_api_key_fn()
	}
	return ''
}

fn (mut ctx OpenAiProtocolState) apply_auto_truncation_if_needed(req_map map[string]json2.Any, max_seq_len int, mut msgs []tokenizer.ChatMessage, tools []tokenizer.ChatTool, enable_think bool, preserve_think bool, custom_tpl string, prompt string) !string {
	if ctx.apply_auto_truncation_if_needed_fn != unsafe { nil } {
		return ctx.apply_auto_truncation_if_needed_fn(req_map, max_seq_len, mut msgs, tools,
			enable_think, preserve_think, custom_tpl, prompt)
	}
	return error('auto-truncation handler not configured')
}

fn (mut ctx OpenAiProtocolState) apply_output_security_guards(req_map map[string]json2.Any, path string, prompt_context string, response_text string, tools []contracts.ParsedToolCall, finish_reason string) (string, infra.ServerGuardResult) {
	if ctx.apply_output_security_guards_fn != unsafe { nil } {
		return ctx.apply_output_security_guards_fn(req_map, path, prompt_context, response_text,
			tools, finish_reason)
	}
	eprintln('[server] err=output_guard_unwired path=${path}')
	return '', infra.ServerGuardResult{
		audit_passed:  false
		audit_reasons: ['output_guard_unwired']
	}
}

fn (ctx &OpenAiProtocolState) parse_request_budget_extras(req_map map[string]json2.Any, logit_bias map[int]f32, want_logprobs bool, top_logprobs int) !infra.RequestForwardExtras {
	if ctx.parse_request_budget_extras_fn == unsafe { nil } {
		return error('parse_request_budget_extras callback is not wired')
	}
	return ctx.parse_request_budget_extras_fn(req_map, logit_bias, want_logprobs, top_logprobs)
}

fn (mut ctx OpenAiProtocolState) apply_request_guest_and_sys_policy(mut extras infra.RequestForwardExtras, req http.Request, prompt_tokens int, sys_tokens int, is_utility_route bool) {
	if ctx.apply_request_guest_and_sys_policy_fn != unsafe { nil } {
		ctx.apply_request_guest_and_sys_policy_fn(mut extras, req, prompt_tokens, sys_tokens,
			is_utility_route)
		return
	}
	extras.guest_request = true
}

fn (mut ctx OpenAiProtocolState) cached_stop_ids(ban_eos bool) []u32 {
	if ctx.cached_stop_ids_fn != unsafe { nil } {
		return ctx.cached_stop_ids_fn(ban_eos)
	}
	return []u32{}
}

fn (mut ctx OpenAiProtocolState) compute_budget_for_request(prompt_toks int, params &contracts.SamplerParams, enable_thinking bool, extras &infra.RequestForwardExtras) OpenAiContextBudget {
	if ctx.compute_budget_for_request_fn != unsafe { nil } {
		return ctx.compute_budget_for_request_fn(prompt_toks, params, enable_thinking, extras)
	}
	return OpenAiContextBudget{}
}

fn (mut ctx OpenAiProtocolState) encode_prompt(prompt string) []u32 {
	if ctx.encode_prompt_fn != unsafe { nil } {
		return ctx.encode_prompt_fn(prompt)
	}
	return []u32{}
}

fn (mut ctx OpenAiProtocolState) encode_prompt_tokens(prompt string) []u32 {
	if ctx.encode_prompt_tokens_fn != unsafe { nil } {
		return ctx.encode_prompt_tokens_fn(prompt)
	}
	return []u32{}
}

fn (mut ctx OpenAiProtocolState) eval_request_loop_breaker(msgs []tokenizer.ChatMessage) contracts.LoopBreakerDecision {
	if ctx.eval_request_loop_breaker_fn != unsafe { nil } {
		return ctx.eval_request_loop_breaker_fn(msgs)
	}
	eprintln('[server] err=loop_breaker_unwired')
	return contracts.LoopBreakerDecision{}
}

fn (mut ctx OpenAiProtocolState) get_telemetry_snapshot() OpenAiTelemetrySnapshot {
	if ctx.get_telemetry_snapshot_fn != unsafe { nil } {
		return ctx.get_telemetry_snapshot_fn()
	}
	return OpenAiTelemetrySnapshot{}
}

fn (mut ctx OpenAiProtocolState) match_radix_prefix_tokens(prompt_ids []u32) int {
	if ctx.match_radix_prefix_tokens_fn != unsafe { nil } {
		return ctx.match_radix_prefix_tokens_fn(prompt_ids)
	}
	return 0
}

fn (mut ctx OpenAiProtocolState) maybe_run_chat_server_tools(msgs []tokenizer.ChatMessage, tools []tokenizer.ChatTool, enable_think bool, preserve_think bool, custom_tpl string, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, fwd_extras &infra.RequestForwardExtras, req_id string, content_str string, reasoning_str string, mut parsed_tcs []contracts.ParsedToolCall, mut tc_json_list []string, finish_reason string, prompt_toks int, comp_toks int) (string, string, string, int, int) {
	if ctx.maybe_run_chat_server_tools_fn != unsafe { nil } {
		return ctx.maybe_run_chat_server_tools_fn(msgs, tools, enable_think, preserve_think,
			custom_tpl, params, loop_dec, ban_eos, tools_json, response_format_json, fwd_extras,
			req_id, content_str, reasoning_str, mut parsed_tcs, mut tc_json_list, finish_reason,
			prompt_toks, comp_toks)
	}
	for tc in parsed_tcs {
		if security.is_server_tool(tc.name) {
			eprintln('[server] err=server_tools_unwired route=chat req_id=${req_id}')
			return '', '', 'error', prompt_toks, comp_toks
		}
	}
	if ctx.cfg_store != unsafe { nil } && ctx.cfg_store.snapshot().server_tools_enabled {
		eprintln('[server] err=server_tools_unwired route=chat req_id=${req_id}')
	}
	return content_str, reasoning_str, finish_reason, prompt_toks, comp_toks
}

fn (mut ctx OpenAiProtocolState) maybe_run_responses_server_tools(prep &PreparedResponsesRequest, resp_id string, text string, reasoning_txt string, mut parsed_tcs []contracts.ParsedToolCall, finish_reason string, prompt_toks int, comp_toks int) (string, string, string, int, int) {
	if ctx.maybe_run_responses_server_tools_fn != unsafe { nil } {
		return ctx.maybe_run_responses_server_tools_fn(prep, resp_id, text, reasoning_txt,
			mut parsed_tcs, finish_reason, prompt_toks, comp_toks)
	}
	for tc in parsed_tcs {
		if security.is_server_tool(tc.name) {
			eprintln('[server] err=server_tools_unwired route=responses resp_id=${resp_id}')
			return '', '', 'error', prompt_toks, comp_toks
		}
	}
	if ctx.cfg_store != unsafe { nil } && ctx.cfg_store.snapshot().server_tools_enabled {
		eprintln('[server] err=server_tools_unwired route=responses resp_id=${resp_id}')
	}
	return text, reasoning_txt, finish_reason, prompt_toks, comp_toks
}

fn (mut ctx OpenAiProtocolState) next_req_id(prefix string) string {
	if ctx.next_req_id_fn != unsafe { nil } {
		return ctx.next_req_id_fn(prefix)
	}
	seq := stdatomic.add_i64(&ctx.req_seq, 1)
	return '${prefix}-${seq}'
}

fn (ctx &OpenAiProtocolState) parse_logit_bias_with_text(req_map map[string]json2.Any) map[int]f32 {
	if ctx.parse_logit_bias_with_text_fn != unsafe { nil } {
		return ctx.parse_logit_bias_with_text_fn(req_map)
	}
	return map[int]f32{}
}

fn (mut ctx OpenAiProtocolState) prepare_multimodal_tokens(prompt string, media []infra.MediaAttachment) !([]u32, []contracts.ImageEmbedSpan) {
	if ctx.prepare_multimodal_tokens_fn != unsafe { nil } {
		return ctx.prepare_multimodal_tokens_fn(prompt, media)
	}
	return error('multimodal tokenizer handler not configured')
}

fn (mut ctx OpenAiProtocolState) prepare_server_tools_and_guards(mut req_map map[string]json2.Any, call_type string, path string) {
	if ctx.prepare_server_tools_and_guards_fn != unsafe { nil } {
		ctx.prepare_server_tools_and_guards_fn(mut req_map, call_type, path)
		return
	}
	eprintln('[server] err=prepare_server_tools_unwired path=${path}')
	req_map.delete('server_tools')
	req_map.delete('web_search')
	req_map.delete('tool_guards')
	if t_any := req_map['tools'] {
		if t_any is []json2.Any {
			mut filtered := []json2.Any{cap: t_any.len}
			for entry in t_any {
				if entry is map[string]json2.Any {
					t_type := (entry['type'] or { json2.Any('') }).str().trim_space().to_lower()
					mut t_name := (entry['name'] or { json2.Any('') }).str().trim_space()
					if fn_any := entry['function'] {
						if fn_any is map[string]json2.Any {
							t_name = (fn_any['name'] or { json2.Any(t_name) }).str().trim_space()
						}
					}
					if security.is_server_tool(t_name) || t_type.starts_with('web_search')
						|| t_type == 'file_search' || t_type == 'code_interpreter' {
						continue
					}
				}
				filtered << entry
			}
			req_map['tools'] = json2.Any(filtered)
		}
	}
}

fn (mut ctx OpenAiProtocolState) run_decision_logits(prompt string, candidate_token_ids []u32) !([]f32, int, int, int) {
	if ctx.run_decision_logits_fn != unsafe { nil } {
		return ctx.run_decision_logits_fn(prompt, candidate_token_ids)
	}
	return error('overloaded: decision logits handler not configured')
}

fn (mut ctx OpenAiProtocolState) run_scheduled_request_opts(prompt string, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int) {
	if ctx.run_scheduled_request_opts_fn != unsafe { nil } {
		return ctx.run_scheduled_request_opts_fn(prompt, params, loop_dec, ban_eos, tools_json,
			response_format_json, extras)
	}
	return []contracts.StreamDelta{}, 0, 0, 0, 0, 'overloaded', -1
}

fn (mut ctx OpenAiProtocolState) run_scheduled_request_with_cache(prompt string, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []infra.TokenLogprob, string, int) {
	if ctx.run_scheduled_request_with_cache_fn != unsafe { nil } {
		return ctx.run_scheduled_request_with_cache_fn(prompt, params, loop_dec, ban_eos,
			tools_json, response_format_json, extras)
	}
	return []contracts.StreamDelta{}, 0, 0, 0, 0, 'overloaded', -1, []infra.TokenLogprob{}, '', 0
}

fn (mut ctx OpenAiProtocolState) run_scheduled_request_with_meta(prompt string, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []infra.TokenLogprob, string) {
	if ctx.run_scheduled_request_with_meta_fn != unsafe { nil } {
		return ctx.run_scheduled_request_with_meta_fn(prompt, params, loop_dec, ban_eos,
			tools_json, response_format_json, extras)
	}
	return []contracts.StreamDelta{}, 0, 0, 0, 0, 'overloaded', -1, []infra.TokenLogprob{}, ''
}

fn (mut ctx OpenAiProtocolState) stream_chat_server_tool_followup(mut conn net.TcpConn, mut emit infra.SseEmitState, choice_pfx string, msgs []tokenizer.ChatMessage, tools []tokenizer.ChatTool, enable_think bool, preserve_think bool, custom_tpl string, c_params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, c_extras &infra.RequestForwardExtras, req_id string, init_tcs []contracts.ParsedToolCall, init_pt int, init_ct int, init_acc int, init_rej int) (string, int, int, int, int) {
	if ctx.stream_chat_server_tool_followup_fn != unsafe { nil } {
		return ctx.stream_chat_server_tool_followup_fn(mut conn, mut emit, choice_pfx, msgs, tools,
			enable_think, preserve_think, custom_tpl, c_params, loop_dec, ban_eos, tools_json,
			response_format_json, c_extras, req_id, init_tcs, init_pt, init_ct, init_acc, init_rej)
	}
	return 'error', init_pt, init_ct, init_acc, init_rej
}

fn (mut ctx OpenAiProtocolState) stream_responses_server_tool_followup(prep &PreparedResponsesRequest, resp_id string, send_ev fn (string, string) bool, mut st ResponsesStreamState, init_tcs []contracts.ParsedToolCall, init_pt int, init_ct int) (string, int, int) {
	if ctx.stream_responses_server_tool_followup_fn != unsafe { nil } {
		return ctx.stream_responses_server_tool_followup_fn(prep, resp_id, send_ev, mut st, init_tcs,
			init_pt, init_ct)
	}
	return 'error', init_pt, init_ct
}

fn (mut ctx OpenAiProtocolState) stream_scheduled_request_opts(prompt string, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras &infra.RequestForwardExtras, on_start fn (int) bool, on_delta fn (contracts.StreamDelta) bool) (int, int, int, int, string, int) {
	if ctx.stream_scheduled_request_opts_fn != unsafe { nil } {
		return ctx.stream_scheduled_request_opts_fn(prompt, params, loop_dec, ban_eos, tools_json,
			response_format_json, extras, on_start, on_delta)
	}
	return 0, 0, 0, 0, 'overloaded', -1
}

fn (mut ctx OpenAiProtocolState) stream_scheduled_request_with_cache(prompt string, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras &infra.RequestForwardExtras, on_start fn (int) bool, on_delta fn (contracts.StreamDelta) bool) (int, int, int, int, string, int, string, int) {
	if ctx.stream_scheduled_request_with_cache_fn != unsafe { nil } {
		return ctx.stream_scheduled_request_with_cache_fn(prompt, params, loop_dec, ban_eos,
			tools_json, response_format_json, extras, on_start, on_delta)
	}
	return 0, 0, 0, 0, 'overloaded', -1, '', 0
}

fn responses_meta_entry_bytes(id string, val string) i64 {
	return i64(id.len) + i64(val.len) + i64(64)
}

fn responses_meta_evict_locked(mut st ResponsesMetadataStore, now_sec i64) {
	mut kept := []string{cap: st.order.len}
	for k in st.order {
		if val := st.meta[k] {
			ts := st.created_at[k] or { now_sec }
			if now_sec - ts >= responses_meta_ttl_sec {
				st.total_bytes -= responses_meta_entry_bytes(k, val)
				if st.total_bytes < 0 {
					st.total_bytes = 0
				}
				st.meta.delete(k)
				st.created_at.delete(k)
				continue
			}
			kept << k
		}
	}
	st.order = kept
}

fn responses_meta_remove_order_locked(mut st ResponsesMetadataStore, id string) {
	for i := 0; i < st.order.len; i++ {
		if st.order[i] == id {
			st.order.delete(i)
			break
		}
	}
}

fn responses_meta_touch_locked(mut st ResponsesMetadataStore, id string) {
	responses_meta_remove_order_locked(mut st, id)
	st.order << id
}

pub fn responses_meta_put_in(mut st ResponsesMetadataStore, id string, meta_json string) {
	if id.len == 0 {
		return
	}
	val := if meta_json.len > 0 { meta_json } else { '{}' }
	entry_sz := responses_meta_entry_bytes(id, val)
	now_sec := time.now().unix()
	st.mu.@lock()
	defer {
		st.mu.unlock()
	}
	responses_meta_evict_locked(mut st, now_sec)
	if old := st.meta[id] {
		st.total_bytes -= responses_meta_entry_bytes(id, old)
		if st.total_bytes < 0 {
			st.total_bytes = 0
		}
		st.meta.delete(id)
		st.created_at.delete(id)
		responses_meta_remove_order_locked(mut st, id)
	}
	if entry_sz > i64(responses_meta_max_bytes) {
		return
	}
	for (st.meta.len >= responses_meta_max_entries
		|| st.total_bytes + entry_sz > i64(responses_meta_max_bytes)) && st.order.len > 0 {
		oldest := st.order[0]
		st.order.delete(0)
		if old := st.meta[oldest] {
			st.total_bytes -= responses_meta_entry_bytes(oldest, old)
			if st.total_bytes < 0 {
				st.total_bytes = 0
			}
			st.meta.delete(oldest)
		}
		st.created_at.delete(oldest)
	}
	st.meta[id] = val
	st.created_at[id] = now_sec
	st.total_bytes += entry_sz
	responses_meta_touch_locked(mut st, id)
}

pub fn responses_meta_get_in(mut st ResponsesMetadataStore, id string) string {
	now_sec := time.now().unix()
	st.mu.@lock()
	defer {
		st.mu.unlock()
	}
	v := st.meta[id] or { return '{}' }
	ts := st.created_at[id] or { now_sec }
	if now_sec - ts >= responses_meta_ttl_sec {
		st.total_bytes -= responses_meta_entry_bytes(id, v)
		if st.total_bytes < 0 {
			st.total_bytes = 0
		}
		st.meta.delete(id)
		st.created_at.delete(id)
		responses_meta_remove_order_locked(mut st, id)
		return '{}'
	}
	responses_meta_touch_locked(mut st, id)
	return v
}

pub fn responses_meta_delete_in(mut st ResponsesMetadataStore, id string) {
	st.mu.@lock()
	defer {
		st.mu.unlock()
	}
	if old := st.meta[id] {
		st.total_bytes -= responses_meta_entry_bytes(id, old)
		if st.total_bytes < 0 {
			st.total_bytes = 0
		}
		st.meta.delete(id)
	}
	st.created_at.delete(id)
	responses_meta_remove_order_locked(mut st, id)
}
