module http

import config
import scheduler
import strings
import contracts
import server.admin
import server.image_agent
import server.image_routes
import server.infra
import server.security
import sys.telemetry
import sync
import tokenizer

pub struct CsrSearchOutput {
pub:
	hits_json             string
	top_passage_idx       int = -1
	recomputed_nodes      int
	recomputed_batches    int
	storage_savings_ratio f64
	cut_edges_before      int
	cut_edges_after       int
	num_blocks            int
}

pub type CsrGraphSearchFn = fn (query_vec []f32, raw_passages [][]u8, top_k int, dim int, embed_fn fn ([]int, [][]u8) ![][]f32) !CsrSearchOutput

pub struct ServerOptions {
pub mut:
	host                         string = '0.0.0.0'
	api_key                      string
	cache_mode                   string = 'NVFP4'
	dry_run                      bool
	embed_only                   bool
	sched_owner_mode             string
	infer_fn                     ?InferenceHook
	forward_fn                   ?scheduler.ForwardFn
	model                        &scheduler.Qwen4ExpModel = unsafe { nil }
	auth_cfg                     security.ServerAuthConfig
	log_cfg                      infra.LogConfig
	transport_cfg                infra.TransportConfig
	tool_cfg                     infra.ServerToolConfig
	tool_parser_hooks            infra.ToolParserHooks
	image_opts                   image_routes.ImageWatchdogOptions
	skills_cfg                   image_agent.AgentSkillsConfig
	scoped_auth                  security.ScopedApiKeyStore
	token_store                  security.HotTokenStore
	cidr_rules                   []security.CidrRule
	trusted_proxies              []security.CidrRule
	gpu_health                   &contracts.GpuHealthProbePort    = unsafe { nil }
	req_logger                   &telemetry.RotatingRequestLogger = unsafe { nil }
	load_eg2_fn                  contracts.EmbeddingLoaderFn      = unsafe { nil }
	csr_graph_search_fn          CsrGraphSearchFn                 = unsafe { nil }
	cjk_head_block_enabled       bool
	cjk_head_block_raw           string
	set_cjk_head_block_vocab_fn  fn ([]string, string) = unsafe { nil }
	set_cjk_head_block_prompt_fn fn (string)           = unsafe { nil }
	// cookie_secure adds the `Secure` attribute to the admin session cookie
	// minted by POST /admin/session. The listener itself is plaintext HTTP and
	// expects TLS termination at a reverse proxy, so this is opt-in via
	// ESV_ADMIN_COOKIE_SECURE=1 when the admin UI is served through an HTTPS
	// proxy; it defaults to false so the plaintext-LAN admin session keeps
	// working.
	cookie_secure bool
}

pub struct InferenceResult {
pub:
	chunks            []string
	completion_tokens int
	accepted_draft    int
	proposed_draft    int
	gs_hits           int
	gs_lookups        int
	gdn_discards      int
	finish_reason     string = 'stop'
}

pub type InferenceHook = fn (prompt_tokens []u32, params contracts.SamplerParams, loop_dec contracts.LoopDecision) InferenceResult

// Server-side (HTTP-layer) counters. The `hook_*` fields are the LEDGER FOR THE
// INJECTION SEAM ONLY: `ServerOptions.infer_fn` produces an InferenceResult
// without ever touching the scheduler, so those draft / greedy-speculative / GDN
// events exist nowhere else. On the real scheduler paths the same events are
// counted once, engine-wide, by `Scheduler.acc_a/acc_w/rewinds` and
// `draft.MmapStore.gs_stats()`, and are NOT added here — previously they were
// accumulated per request from InferenceResult and then ADDED to the scheduler
// figures in handle_metrics, double-counting every event (and the owner-loop
// path populated only one of the two ledgers). handle_metrics therefore sums two
// disjoint populations: scheduler-global + injection-seam.
pub struct ApiServer {
pub mut:
	cfg_store &config.ConfigStore
	pt        &scheduler.PageTable
	opts      ServerOptions
}

@[heap]
pub struct JobCapture {
pub mut:
	candidate_logits    []f32
	logprobs            []infra.TokenLogprob
	prompt_logprobs     []infra.TokenLogprob
	timings             RequestTimings
	first_forced_at     int  = -1
	kv_prefix_preserved bool = true
	adaptive_tier       int
	adaptive_promotions int
	loop_detected       bool
	loop_cause          string
	last_error_msg      string
}

pub fn compute_step_rng_seed(temperature f32, seed i64, job_id int, rng_step u64) u64 {
	return admin.compute_step_rng_seed(temperature, seed, job_id, rng_step)
}

pub fn effective_logit_bias_with_min_tokens(base map[int]f32, min_tokens int, decoded_tokens int, stop_ids []u32) map[int]f32 {
	return admin.effective_logit_bias_with_min_tokens(base, min_tokens, decoded_tokens, stop_ids)
}

pub fn compute_mrope_pos_delta_for_arch(spans []contracts.ImageEmbedSpan, family contracts.ArchFamily) int {
	return admin.compute_mrope_pos_delta_for_arch(spans, family)
}

fn compute_mrope_pos_delta_for_model(spans []contracts.ImageEmbedSpan, mdl &scheduler.Qwen4ExpModel) int {
	if mdl == unsafe { nil } {
		return compute_mrope_pos_delta(spans)
	}
	if mdl.vision_enc != unsafe { nil } && mdl.vision_enc.vcfg.is_pixtral {
		return 0
	}
	return compute_mrope_pos_delta_for_arch(spans, mdl.active_arch.family)
}

pub fn compute_mrope_pos_delta(spans []contracts.ImageEmbedSpan) int {
	return admin.compute_mrope_pos_delta(spans)
}

pub struct JobForwardState {
pub mut:
	kv_synced_len           int
	params                  contracts.SamplerParams
	rng_step                u64 = 1
	has_tpl                 bool
	tpl_ctrl                scheduler.DynamicTemplateController
	has_gbnf                bool
	gbnf_completed          bool
	gbnf_grammar            scheduler.GbnfGrammar
	gbnf_state              scheduler.GbnfState
	gbnf_grammar_sig        u64
	gbnf_utf8_buf           []u8
	gbnf_pending_toks       []u32
	has_trigger_fsm         bool
	trigger_init_done       bool
	trigger_fsm             scheduler.TriggerGrammarFsm
	gbnf_state_history      []scheduler.GbnfState
	has_think_ctrl          bool
	think_ctrl              scheduler.ThinkingBudgetController
	loop_guard              scheduler.OutputLoopGuard
	loop_text_buf           string
	loop_text_sb            strings.Builder = strings.new_builder(128)
	loop_scan_tail          string
	loop_scan_off           int
	loop_text_toks          int
	loop_pending_toks       []u32
	guard_toks_resolved     bool
	guard_toks_single       bool
	tok_open_tool_call      u32
	has_tok_open_tool_call  bool
	tok_close_tool_call     u32
	has_tok_close_tool_call bool
	tok_open_think          u32
	has_tok_open_think      bool
	tok_close_think         u32
	has_tok_close_think     bool
	in_tool_call            bool
	in_think                bool
	loop_detected           bool
	loop_cause              string
	image_spans             []contracts.ImageEmbedSpan
	mrope_pos_delta         int
	mrope_delta_ready       bool
	logit_bias              map[int]f32
	want_logprobs           bool
	top_logprobs            int
	prompt_logprobs_n       int
	logprobs                []infra.TokenLogprob
	prompt_logprobs         []infra.TokenLogprob
	candidate_token_ids     []u32
	candidate_logits        []f32
	min_tokens              int
	n_branches              int = 1
	best_of                 int = 1
	thinking_budget_tokens  int
	reasoning_effort        string
	is_decision_only        bool
	is_extraction           bool
	extraction_fields       int
	prefilled_tpl_prefix    string
	has_loopcd_omega        bool
	loopcd_omega            f32
	weight_edits            []contracts.EphemeralUnitEdit
	has_loopcd_ref          bool
	loopcd_ref              int
	cancel_epoch            i64
	request_id              string
	answer_now              &infra.AnswerNowRegistry = unsafe { nil }
	first_forced_at         int                      = -1
	prompt_len              int
	decoded_tokens          int
	keep_decoded_kv         bool        = true
	capture                 &JobCapture = unsafe { nil }
	has_tag_dispatcher      bool
	tag_dispatch_init_done  bool
	tag_dispatcher          scheduler.TagDispatcher
	tag_gbnf_engaged        bool
	tag_close_tag           string
	tag_gbnf_grammars       map[string]scheduler.GbnfGrammar
	is_disconnected         ?fn () bool
	on_keepalive            ?fn () bool
	on_progress             ?fn (int, int, int) bool
}

// is_gbnf_engaged returns true when GBNF bitmasking should be active for this step,
// respecting XGrammar TagDispatcher suppression (e.g. inside <think>...</think>) and
// tag-scoped GBNF engagement (e.g. inside <tool_call>...</tool_call>).
pub fn is_gbnf_engaged(st &JobForwardState, xgrammar_cache_enabled bool) bool {
	if !st.has_gbnf {
		return false
	}
	if xgrammar_cache_enabled && st.has_tag_dispatcher {
		if st.tag_dispatcher.in_suppressed {
			return false
		}
		if st.tag_close_tag.len > 0 || st.tag_gbnf_grammars.len > 0 {
			return st.tag_gbnf_engaged
		}
	}
	return !st.has_trigger_fsm || st.trigger_fsm.is_engaged()
}

// Clean Auto KV prefix preservation gate: returns false whenever a forced
// warn/wrap/loop intervention occurred (`first_forced_at >= 0`) or generation
// ended via length truncation (`finish_reason == 'length'`).
pub fn should_keep_decoded_stream(first_forced_at int, finish_reason string) bool {
	return scheduler.should_keep_decoded_stream(first_forced_at, finish_reason)
}

// Record the first token index where any forced warn/wrap/loop intervention occurred.
// Preserves the earliest forced index and blocks post-decode KV prefix overwrite.
pub fn record_forced_intervention(mut st JobForwardState, token_idx int) {
	if st.first_forced_at < 0 {
		st.first_forced_at = if token_idx >= 0 { token_idx } else { 0 }
	}
	st.keep_decoded_kv = false
	if st.capture != unsafe { nil } {
		st.capture.first_forced_at = st.first_forced_at
		st.capture.kv_prefix_preserved = false
	}
}

// Finalize post-decode KV retention decision for a completed generation stream.
pub fn finalize_decoded_stream_kv_policy(mut st JobForwardState, finish_reason string) bool {
	keep := should_keep_decoded_stream(st.first_forced_at, finish_reason)
	st.keep_decoded_kv = keep
	if st.capture != unsafe { nil } {
		st.capture.first_forced_at = st.first_forced_at
		st.capture.kv_prefix_preserved = keep
	}
	return keep
}

// format_capture_diag formats per-request KV retention and adaptive-thinking
// capture counters for structured gen-event telemetry.
fn format_capture_diag(cap &JobCapture) string {
	return 'kv_prefix_preserved=${cap.kv_prefix_preserved} adaptive_tier=${cap.adaptive_tier} adaptive_promotions=${cap.adaptive_promotions}'
}

pub fn filter_draft_tokens_by_grammar(g &scheduler.GbnfGrammar, st scheduler.GbnfState, draft_tokens []u32, vocab_strs []string) []u32 {
	return admin.filter_draft_tokens_by_grammar(g, st, draft_tokens, vocab_strs)
}

pub fn filter_draft_tokens_by_mask(draft_tokens []u32, mask_words []u32) []u32 {
	return admin.filter_draft_tokens_by_mask(draft_tokens, mask_words)
}

pub fn advance_gbnf_utf8_buffered(g &scheduler.GbnfGrammar, mut st scheduler.GbnfState, mut utf8_buf []u8, raw_bytes []u8) bool {
	return admin.advance_gbnf_utf8_buffered(g, mut st, mut utf8_buf, raw_bytes)
}

pub fn advance_gbnf_tokens_buffered(g &scheduler.GbnfGrammar, mut st scheduler.GbnfState, mut pending_toks []u32, mut utf8_buf []u8, step_toks []u32, tok_opt ?tokenizer.BpeTokenizer) bool {
	return admin.advance_gbnf_tokens_buffered(g, mut st, mut pending_toks, mut utf8_buf, step_toks, tok_opt)
}

pub fn advance_trigger_grammar_with_spec(mut trigger_fsm scheduler.TriggerGrammarFsm, g &scheduler.GbnfGrammar, mut g_state scheduler.GbnfState, mut state_hist []scheduler.GbnfState, mut pending_toks []u32, mut utf8_buf []u8, draft_tokens []u32, accepted int, next_tok u32, tok_opt ?tokenizer.BpeTokenizer) bool {
	return admin.advance_trigger_grammar_with_spec(mut trigger_fsm, g, mut g_state, mut state_hist, mut pending_toks, mut utf8_buf, draft_tokens, accepted, next_tok, tok_opt)
}

pub fn gather_prompt_logprobs_from_logits(prompt_ids []u32, start_pos int, row_logits [][]f32, top_k int) []infra.TokenLogprob {
	return admin.gather_prompt_logprobs_from_logits(prompt_ids, start_pos, row_logits, top_k)
}

pub fn offer_reply_prefix_to_radix_multimodal(mut sched scheduler.Scheduler, mut pt scheduler.PageTable, job_id int, full_tokens []u32, image_spans []contracts.ImageEmbedSpan, gdn_slot int, page_size int) int {
	return admin.offer_reply_prefix_to_radix_multimodal(mut sched, mut pt, job_id, full_tokens, image_spans, gdn_slot, page_size)
}

pub fn compute_live_signal_from_step(next_tok u32, cand_ids []u32, cand_logits []f32, step_logprob f32, has_logprob bool) (f32, bool, f32, bool) {
	return admin.compute_live_signal_from_step(next_tok, cand_ids, cand_logits, step_logprob, has_logprob)
}

@[heap]
pub struct LiveForwardState {
pub mut:
	draft_windows        &scheduler.DraftWindowRuntime = unsafe { nil }
	jobs                 map[int]JobForwardState
	ff_tok_cache         map[string][]u32
	batch_bt_scratch     []i32
	batch_bt_prev_lens   []int
	batch_bt_prev_stride int
	// Reusable per-step scratch buffers for fwd_batch (owner-thread only).
	batch_toks_scratch     []u32
	batch_pos_scratch      []i32
	batch_rope_pos_scratch []i32
	batch_seq_lens_scratch []i32
	batch_slot_ids_scratch []i32
	batch_accepted_scratch []int
	batch_next_tok_scratch []u32
	batch_stop_hit_scratch []bool
	batch_keep_cnt_scratch []i32
	batch_df_orig_scratch  []int
	batch_df_roots_scratch []i32
	batch_df_slots_scratch []i32
	batch_df_ctx_scratch   []i32
	// R-3 §7.2 seam: once the owner loop is armed, forward_fn executes on
	// the owner thread (outside h.mu) while request threads register and
	// retire per-job rows, so the map needs its own lock. Lock order is
	// always h.mu -> fwd_state.mu; nothing takes them in reverse.
	mu sync.Mutex
}

pub fn (mut s LiveForwardState) reset_batch_scratch() {
	s.batch_toks_scratch.clear()
	s.batch_pos_scratch.clear()
	s.batch_rope_pos_scratch.clear()
	s.batch_seq_lens_scratch.clear()
	s.batch_slot_ids_scratch.clear()
	s.batch_accepted_scratch.clear()
	s.batch_next_tok_scratch.clear()
	s.batch_stop_hit_scratch.clear()
	s.batch_keep_cnt_scratch.clear()
	s.batch_df_orig_scratch.clear()
	s.batch_df_roots_scratch.clear()
	s.batch_df_slots_scratch.clear()
	s.batch_df_ctx_scratch.clear()
}
