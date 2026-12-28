module server

import cognition
import config
import kv
import math
import model
import scheduler
import strings
import substrate
import sync
import sync.stdatomic
import tokenizer

pub struct ServerOptions {
pub mut:
	host            string = '0.0.0.0'
	api_key         string
	cache_mode      string = 'NVFP4'
	dry_run         bool
	infer_fn        ?InferenceHook
	forward_fn      ?scheduler.ForwardFn
	model           &model.Qwen4ExpModel = unsafe { nil }
	scoped_auth     substrate.ScopedApiKeyStore
	token_store     substrate.HotTokenStore
	cidr_rules      []substrate.CidrRule
	trusted_proxies []substrate.CidrRule
	gpu_health      &substrate.GpuHealthProbe        = unsafe { nil }
	req_logger      &substrate.RotatingRequestLogger = unsafe { nil }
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

pub type InferenceHook = fn (prompt_tokens []u32, params cognition.SamplerParams, loop_dec cognition.LoopDecision) InferenceResult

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
// ServerMetricsSnapshot is a lock-free immutable copy of ServerMetrics scalar
// counters/gauges read by GET /metrics without acquiring ServerMetrics.mu.
pub struct ServerMetricsSnapshot {
pub:
	requests_total              u64
	active_jobs                 int
	prompt_tokens_total         u64
	completion_tokens_total     u64
	hook_accepted_draft         u64
	hook_proposed_draft         u64
	hook_gs_hits                u64
	hook_gs_lookups             u64
	hook_gdn_discards           u64
	ttft_ms_sum                 f64
	ttft_samples                u64
	decode_ms_sum               f64
	disk_tier_bytes             u64
	last_prefill_tokens         int
	last_prefill_ms             f64
	last_prefill_tps            f64
	last_decode_tokens          int
	last_decode_ms              f64
	last_decode_tps             f64
	last_ttft_ms                f64
	tpl_ff_chunks               u64
	tpl_ff_tokens               u64
	dflash_drafts_total         u64
	dflash_trimmed_tokens_total u64
	dflash_ctx_kv_appends_total u64
	dflash_avg_draft_us         f64
	dflash_lm32k_active         int
	dflash_block2_chains_total  u64
	step_fwd_us                 f64
	step_commit_us              f64
	step_aux_us                 f64
	step_draft_us               f64
}

pub struct ServerMetrics {
pub mut:
	mu                          sync.Mutex
	requests_total              u64
	active_jobs                 int
	prompt_tokens_total         u64
	completion_tokens_total     u64
	hook_accepted_draft         u64
	hook_proposed_draft         u64
	hook_gs_hits                u64
	hook_gs_lookups             u64
	hook_gdn_discards           u64
	ttft_ms_sum                 f64
	ttft_samples                u64
	decode_ms_sum               f64
	disk_tier_bytes             u64
	last_prefill_tokens         int
	last_prefill_ms             f64
	last_prefill_tps            f64
	last_decode_tokens          int
	last_decode_ms              f64
	last_decode_tps             f64
	last_ttft_ms                f64
	tpl_ff_chunks               u64
	tpl_ff_tokens               u64
	dflash_drafts_total         u64
	dflash_trimmed_tokens_total u64
	dflash_ctx_kv_appends_total u64
	dflash_avg_draft_us         f64
	dflash_lm32k_active         int
	dflash_block2_chains_total  u64
	step_fwd_us                 f64
	step_commit_us              f64
	step_aux_us                 f64
	step_draft_us               f64
	gpu_health                  &substrate.GpuHealthProbe = unsafe { nil }
	alarm_logged                map[string]bool
mut:
	snap_active u64
	snap_slots  [2]ServerMetricsSnapshot
}

fn (mut m ServerMetrics) publish_snapshot_locked() {
	next_idx := int((stdatomic.load_u64(&m.snap_active) + 1) & 1)
	m.snap_slots[next_idx] = ServerMetricsSnapshot{
		requests_total:              m.requests_total
		active_jobs:                 m.active_jobs
		prompt_tokens_total:         m.prompt_tokens_total
		completion_tokens_total:     m.completion_tokens_total
		hook_accepted_draft:         m.hook_accepted_draft
		hook_proposed_draft:         m.hook_proposed_draft
		hook_gs_hits:                m.hook_gs_hits
		hook_gs_lookups:             m.hook_gs_lookups
		hook_gdn_discards:           m.hook_gdn_discards
		ttft_ms_sum:                 m.ttft_ms_sum
		ttft_samples:                m.ttft_samples
		decode_ms_sum:               m.decode_ms_sum
		disk_tier_bytes:             m.disk_tier_bytes
		last_prefill_tokens:         m.last_prefill_tokens
		last_prefill_ms:             m.last_prefill_ms
		last_prefill_tps:            m.last_prefill_tps
		last_decode_tokens:          m.last_decode_tokens
		last_decode_ms:              m.last_decode_ms
		last_decode_tps:             m.last_decode_tps
		last_ttft_ms:                m.last_ttft_ms
		tpl_ff_chunks:               m.tpl_ff_chunks
		tpl_ff_tokens:               m.tpl_ff_tokens
		dflash_drafts_total:         m.dflash_drafts_total
		dflash_trimmed_tokens_total: m.dflash_trimmed_tokens_total
		dflash_ctx_kv_appends_total: m.dflash_ctx_kv_appends_total
		dflash_avg_draft_us:         m.dflash_avg_draft_us
		dflash_lm32k_active:         m.dflash_lm32k_active
		dflash_block2_chains_total:  m.dflash_block2_chains_total
		step_fwd_us:                 m.step_fwd_us
		step_commit_us:              m.step_commit_us
		step_aux_us:                 m.step_aux_us
		step_draft_us:               m.step_draft_us
	}
	stdatomic.store_u64(&m.snap_active, u64(next_idx))
}

fn (m &ServerMetrics) read_snapshot() ServerMetricsSnapshot {
	if m == unsafe { nil } {
		return ServerMetricsSnapshot{}
	}
	idx := int(stdatomic.load_u64(&m.snap_active) & 1)
	return m.snap_slots[idx]
}

pub struct ApiServer {
pub mut:
	cfg_store &config.ConfigStore
	pt        &kv.PageTable
	opts      ServerOptions
}

fn to_server_top_logprobs(src []model.ModelTopLogprob) []TopLogprobEntry {
	if src.len == 0 {
		return []TopLogprobEntry{}
	}
	mut out := []TopLogprobEntry{cap: src.len}
	for e in src {
		out << TopLogprobEntry{
			token_id: e.token_id
			logprob:  e.logprob
		}
	}
	return out
}

pub struct TopLogprobEntry {
pub:
	token_id u32
	logprob  f32
}

pub struct TokenLogprob {
pub:
	token_id   u32
	logprob    f32
	rank       int = 1
	top_tokens []TopLogprobEntry
}

@[heap]
pub struct JobCapture {
pub mut:
	candidate_logits    []f32
	logprobs            []TokenLogprob
	prompt_logprobs     []TokenLogprob
	timings             RequestTimings
	first_forced_at     int  = -1
	kv_prefix_preserved bool = true
	adaptive_tier       int
	adaptive_promotions int
	loop_detected       bool
	loop_cause          string
}

pub struct RequestForwardExtras {
pub:
	logit_bias             map[int]f32
	want_logprobs          bool
	top_logprobs           int
	prompt_logprobs_n      int
	candidate_token_ids    []u32
	min_tokens             int
	n_branches             int = 1
	best_of                int = 1
	decode_mode            string
	thinking_budget_tokens int
	reasoning_effort       string
	is_decision_only       bool
	is_extraction          bool
	extraction_fields      int
	prefilled_tpl_prefix   string
	grammar_src            string
	checkpoint_positions   []int
	image_spans            []model.ImageEmbedSpan
	weight_edits           []model.EphemeralUnitEdit
	override_prompt_ids    []u32
	has_loopcd_omega       bool
	loopcd_omega           f32
	has_loopcd_ref         bool
	loopcd_ref             int
	return_progress        bool
	return_timings         bool
	cancel_epoch           i64
	capture                &JobCapture = unsafe { nil }
pub mut:
	request_id        string
	is_disconnected   ?fn () bool
	on_keepalive      ?fn () bool
	on_progress       ?fn (int, int, int) bool
	guest_request     bool
	sys_stash_key     string
	sys_prompt_tokens int
}

// compute_step_rng_seed derives the per-step RNG seed. When an explicit seed >= 0
// is supplied, it is deterministic across different job_id values and depends only
// on (seed, rng_step). When unseeded (seed < 0), job_id mixes distinct streams.
fn compute_step_rng_seed(temperature f32, seed i64, job_id int, rng_step u64) u64 {
	if temperature <= 0.0 {
		return u64(0)
	}
	s := if seed >= 0 {
		u64(seed) ^ (rng_step * 0x9E3779B97F4A7C15)
	} else {
		u64(1) ^ (u64(job_id) * 0x9E3779B97F4A7C15) ^ rng_step
	}
	return if s == 0 { u64(1) } else { s }
}

// effective_logit_bias_with_min_tokens masks stop/EOS token IDs while fewer than
// min_tokens have been decoded, returning base unmodified once satisfied.
fn effective_logit_bias_with_min_tokens(base map[int]f32, min_tokens int, decoded_tokens int, stop_ids []u32) map[int]f32 {
	if min_tokens <= 0 || decoded_tokens >= min_tokens || stop_ids.len == 0 {
		return base
	}
	mut out := base.clone()
	for sid in stop_ids {
		out[int(sid)] = f32(-1e9)
	}
	return out
}

fn arch_uses_mrope(family model.ArchFamily) bool {
	return family in [.qwen4_exp, .hy4_flash, .glm53, .looped_attnres, .mimo_vl]
}

fn compute_mrope_pos_delta_for_arch(spans []model.ImageEmbedSpan, family model.ArchFamily) int {
	if !arch_uses_mrope(family) {
		return 0
	}
	return compute_mrope_pos_delta(spans)
}

fn compute_mrope_pos_delta_for_model(spans []model.ImageEmbedSpan, mdl &model.Qwen4ExpModel) int {
	if mdl == unsafe { nil } {
		return compute_mrope_pos_delta(spans)
	}
	if mdl.vision_enc != unsafe { nil } && mdl.vision_enc.vcfg.is_pixtral {
		return 0
	}
	return compute_mrope_pos_delta_for_arch(spans, mdl.active_arch.family)
}

fn compute_mrope_pos_delta(spans []model.ImageEmbedSpan) int {
	mut mdelta := 0
	for sp in spans {
		gt := if sp.grid_t > 0 { sp.grid_t } else { 1 }
		gh := if sp.grid_h > 0 { sp.grid_h } else { 1 }
		gw := if sp.grid_w > 0 { sp.grid_w } else { 1 }
		max_d := if gt >= gh && gt >= gw {
			gt
		} else if gh >= gw {
			gh
		} else {
			gw
		}
		mdelta += max_d - sp.num_tokens
	}
	return mdelta
}

pub struct JobForwardState {
pub mut:
	kv_synced_len           int
	params                  cognition.SamplerParams
	rng_step                u64 = 1
	has_tpl                 bool
	tpl_ctrl                cognition.DynamicTemplateController
	has_gbnf                bool
	gbnf_completed          bool
	gbnf_grammar            cognition.GbnfGrammar
	gbnf_state              cognition.GbnfState
	gbnf_grammar_sig        u64
	gbnf_utf8_buf           []u8
	gbnf_pending_toks       []u32
	has_trigger_fsm         bool
	trigger_init_done       bool
	trigger_fsm             cognition.TriggerGrammarFsm
	gbnf_state_history      []cognition.GbnfState
	has_think_ctrl          bool
	think_ctrl              cognition.ThinkingBudgetController
	loop_guard              cognition.OutputLoopGuard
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
	image_spans             []model.ImageEmbedSpan
	mrope_pos_delta         int
	mrope_delta_ready       bool
	logit_bias              map[int]f32
	want_logprobs           bool
	top_logprobs            int
	prompt_logprobs_n       int
	logprobs                []TokenLogprob
	prompt_logprobs         []TokenLogprob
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
	weight_edits            []model.EphemeralUnitEdit
	has_loopcd_ref          bool
	loopcd_ref              int
	cancel_epoch            i64
	request_id              string
	answer_now              &AnswerNowRegistry = unsafe { nil }
	first_forced_at         int                = -1
	prompt_len              int
	decoded_tokens          int
	keep_decoded_kv         bool        = true
	capture                 &JobCapture = unsafe { nil }
	has_tag_dispatcher      bool
	tag_dispatch_init_done  bool
	tag_dispatcher          cognition.TagDispatcher
	tag_gbnf_engaged        bool
	tag_close_tag           string
	tag_gbnf_grammars       map[string]cognition.GbnfGrammar
	is_disconnected         ?fn () bool
	on_keepalive            ?fn () bool
	on_progress             ?fn (int, int, int) bool
}

// is_gbnf_engaged returns true when GBNF bitmasking should be active for this step,
// respecting XGrammar TagDispatcher suppression (e.g. inside <think>...</think>) and
// tag-scoped GBNF engagement (e.g. inside <tool_call>...</tool_call>).
fn is_gbnf_engaged(st &JobForwardState, xgrammar_cache_enabled bool) bool {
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
	return cognition.should_keep_decoded_stream(first_forced_at, finish_reason)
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

// filter_draft_tokens_by_grammar walks the active GBNF grammar across `draft_tokens`
// and returns the longest grammar-conforming prefix so speculative decoding remains
// active during JSON schema and tool-call generation.
pub fn filter_draft_tokens_by_grammar(g &cognition.GbnfGrammar, st cognition.GbnfState, draft_tokens []u32, vocab_strs []string) []u32 {
	if draft_tokens.len == 0 || vocab_strs.len == 0 || st.stacks.len == 0 {
		return []u32{}
	}
	mut draft_ints := []int{cap: draft_tokens.len}
	for dt in draft_tokens {
		draft_ints << int(dt)
	}
	acc, _ := g.preview_draft_tokens(st, draft_ints, vocab_strs)
	if acc <= 0 {
		return []u32{}
	}
	return draft_tokens[..acc].clone()
}

// filter_draft_tokens_by_mask keeps the leading draft prefix whose first token is
// admitted by `mask_words` (32-bit packed vocabulary bitmask).
pub fn filter_draft_tokens_by_mask(draft_tokens []u32, mask_words []u32) []u32 {
	if draft_tokens.len == 0 || mask_words.len == 0 {
		return draft_tokens.clone()
	}
	first := int(draft_tokens[0])
	w_idx := first >> 5
	bit := u32(1) << u32(first & 31)
	if w_idx < 0 || w_idx >= mask_words.len || (mask_words[w_idx] & bit) == 0 {
		return []u32{}
	}
	return draft_tokens[..1].clone()
}

// advance_gbnf_utf8_buffered feeds raw bytes into a GBNF state while holding back
// incomplete multi-byte UTF-8 trailing sequences in `utf8_buf` across token boundaries.
pub fn advance_gbnf_utf8_buffered(g &cognition.GbnfGrammar, mut st cognition.GbnfState, mut utf8_buf []u8, raw_bytes []u8) bool {
	if raw_bytes.len > 0 {
		utf8_buf << raw_bytes
	}
	if utf8_buf.len == 0 {
		return true
	}
	complete_len := raw_utf8_complete_len(utf8_buf)
	if complete_len == 0 {
		return true
	}
	mut probe := st
	for i := 0; i < complete_len; i++ {
		nxt := g.advance_byte(probe, utf8_buf[i]) or {
			utf8_buf.clear()
			return false
		}
		probe = nxt
	}
	st = probe
	if complete_len < utf8_buf.len {
		utf8_buf = utf8_buf[complete_len..].clone()
	} else {
		utf8_buf.clear()
	}
	return true
}

// advance_gbnf_tokens_buffered decodes newly committed tokens with contextual
// multi-token buffering so split multi-byte UTF-8 sequences never emit U+FFFD into
// the GBNF parser state.
pub fn advance_gbnf_tokens_buffered(g &cognition.GbnfGrammar, mut st cognition.GbnfState, mut pending_toks []u32, mut utf8_buf []u8, step_toks []u32, tok_opt ?tokenizer.BpeTokenizer) bool {
	if step_toks.len == 0 {
		return true
	}
	tk := tok_opt or { return true }
	pending_toks << step_toks
	decoded := tk.decode(pending_toks)
	if decoded.ends_with('\uFFFD') && pending_toks.len < 4 {
		return true
	}
	pending_toks.clear()
	if decoded.len == 0 {
		return true
	}
	return advance_gbnf_utf8_buffered(g, mut st, mut utf8_buf, decoded.bytes())
}

// advance_trigger_grammar_with_spec advances TriggerGrammarFsm across a speculative
// verify step (draft_tokens, accepted, next_tok), calling trigger_fsm.rollback() on
// speculative rejection and only feeding bytes to `g` once the trigger is engaged.
// Returns false if the grammar rejected a committed byte.
pub fn advance_trigger_grammar_with_spec(mut trigger_fsm cognition.TriggerGrammarFsm, g &cognition.GbnfGrammar, mut g_state cognition.GbnfState, mut state_hist []cognition.GbnfState, mut pending_toks []u32, mut utf8_buf []u8, draft_tokens []u32, accepted int, next_tok u32, tok_opt ?tokenizer.BpeTokenizer) bool {
	// Speculatively advance across all proposed draft tokens so rollback across the
	// trigger boundary is exact when accepted < draft_tokens.len.
	if draft_tokens.len > 0 {
		for dt in draft_tokens {
			if trigger_fsm.accept_token(int(dt)) {
				state_hist << g_state
				if !advance_gbnf_tokens_buffered(g, mut g_state, mut pending_toks, mut utf8_buf,
					[dt], tok_opt) {
					// If speculative draft token would fail grammar, unwind it via rollback below.
				}
			}
		}
		rejected := draft_tokens.len - accepted
		if rejected > 0 {
			gr_rollbacks := trigger_fsm.rollback(rejected) or {
				eprintln('[server] warning: trigger_fsm.rollback(${rejected}) failed: ${err}')
				0
			}
			for _ in 0 .. gr_rollbacks {
				if state_hist.len > 0 {
					g_state = state_hist.pop()
				}
			}
			if gr_rollbacks > 0 {
				pending_toks.clear()
				utf8_buf.clear()
			}
		}
	}
	if trigger_fsm.accept_token(int(next_tok)) {
		state_hist << g_state
		if state_hist.len > 64 {
			state_hist.delete(0)
		}
		return advance_gbnf_tokens_buffered(g, mut g_state, mut pending_toks, mut utf8_buf,
			[next_tok], tok_opt)
	}
	return true
}

// gather_prompt_logprobs_from_logits computes exact log P(prompt_ids[start_pos+k+1] | prompt_ids[0..start_pos+k])
// and top_k highest-probability entries from per-position logits rows.
pub fn gather_prompt_logprobs_from_logits(prompt_ids []u32, start_pos int, row_logits [][]f32, top_k int) []TokenLogprob {
	mut out := []TokenLogprob{cap: row_logits.len + 1}
	if start_pos == 0 && prompt_ids.len > 0 {
		out << TokenLogprob{
			token_id: prompt_ids[0]
			logprob:  f32(0.0)
			rank:     1
		}
	}
	k_lim := if top_k > 0 { top_k } else { 1 }
	for k, logits in row_logits {
		target_pos := start_pos + k + 1
		if target_pos >= prompt_ids.len || logits.len == 0 {
			break
		}
		target_tok := prompt_ids[target_pos]
		mut max_v := logits[0]
		for v in logits {
			if v > max_v {
				max_v = v
			}
		}
		mut sum_exp := f64(0.0)
		for v in logits {
			sum_exp += math.exp(f64(v - max_v))
		}
		lse := f64(max_v) + math.log(if sum_exp > 0.0 { sum_exp } else { 1.0 })
		target_lp := if int(target_tok) >= 0 && int(target_tok) < logits.len {
			f32(f64(logits[int(target_tok)]) - lse)
		} else {
			f32(-100.0)
		}
		mut rank := 1
		if int(target_tok) >= 0 && int(target_tok) < logits.len {
			t_val := logits[int(target_tok)]
			for v in logits {
				if v > t_val {
					rank++
				}
			}
		}
		// Collect top_k entries descending by logit.
		mut tops := []TopLogprobEntry{cap: k_lim}
		mut used := map[int]bool{}
		eff_k := if k_lim < logits.len { k_lim } else { logits.len }
		for _ in 0 .. eff_k {
			mut best_i := -1
			mut best_v := f32(-1e30)
			for i, v in logits {
				if i !in used && v > best_v {
					best_v = v
					best_i = i
				}
			}
			if best_i < 0 {
				break
			}
			used[best_i] = true
			tops << TopLogprobEntry{
				token_id: u32(best_i)
				logprob:  f32(f64(best_v) - lse)
			}
		}
		out << TokenLogprob{
			token_id:   target_tok
			logprob:    target_lp
			rank:       rank
			top_tokens: tops
		}
	}
	return out
}

// finalize_tool_calls_with_repair repairs parsed tool calls against offered_tools and
// conversation tool history, and recovers truncated `<tool_call>` JSON when max_tokens
// (`finish_reason == 'length'`) cut off the tool call mid-emission.
pub fn finalize_tool_calls_with_repair(parsed []cognition.ParsedToolCall, raw_content string, finish_reason string, offered_tools []tokenizer.ChatTool, recent_history []string) ([]cognition.ParsedToolCall, string, bool) {
	mut out := []cognition.ParsedToolCall{cap: parsed.len + 1}
	mut any_repaired := false
	for tc in parsed {
		rep := cognition.repair_tool_call(tc, offered_tools, recent_history)
		if rep.repaired {
			any_repaired = true
		}
		raw_id := tc.id.trim_space()
		out_id := if rep.call_id.len > 0 && (raw_id.len == 0 || raw_id.starts_with('call_chatcmpl-')) {
			rep.call_id
		} else {
			tc.id
		}
		out << cognition.ParsedToolCall{
			id:   out_id
			name: rep.name
			args: rep.args
		}
	}
	mut clean_content := raw_content
	if (finish_reason == 'length' || raw_content.contains('<tool_call>')) && raw_content.len > 0 {
		rec_opt, tag_pos := cognition.recover_truncated_tool_call(raw_content, offered_tools,
			recent_history)
		if rec := rec_opt {
			out << rec
			any_repaired = true
			if tag_pos >= 0 && tag_pos <= clean_content.len {
				clean_content = clean_content[..tag_pos].trim_right(' \t\r\n')
			}
		}
	}
	return out, clean_content, any_repaired
}

// offer_reply_prefix_to_radix_multimodal registers a cleanly completed reply's full token prefix
// and KV pages back into the RadixTree prefix cache so multi-turn follow-ups hit warm KV.
pub fn offer_reply_prefix_to_radix_multimodal(mut sched scheduler.Scheduler, mut pt kv.PageTable, job_id int, full_tokens []u32, image_spans []model.ImageEmbedSpan, gdn_slot int, page_size int) int {
	ps := if page_size > 0 { page_size } else { 256 }
	radix_tokens := build_request_radix_tokens(full_tokens, image_spans)
	if radix_tokens.len < ps {
		return 0
	}
	page_ids := pt.seq_pages[job_id] or { return 0 }
	full_pages := radix_tokens.len / ps
	n_pages := if full_pages < page_ids.len { full_pages } else { page_ids.len }
	if n_pages <= 0 {
		return 0
	}
	if cap_fn := sched.on_capture_prefix_pages {
		if gdn_slot < 0 {
			return 0
		}
		cap_fn(gdn_slot, page_ids[..n_pages], ps) or {
			eprintln('[server] warn=radix_prefix_capture_failed slot=${gdn_slot} pages=${n_pages}')
			return 0
		}
	}
	_, newly_inserted := sched.radix_tree.insert_prefix_with_state_tracked(radix_tokens[..n_pages * ps],
		page_ids[..n_pages], ps, -1, 0)
	if newly_inserted.len > 0 {
		pt.pin_pages(newly_inserted)
	}
	return n_pages
}

// Compute live uncertainty signals (conf, chosen_nll) for AdaptiveThinkState from
// bounded-vocab candidate logits (with strict `in_cand` guard) or chosen logprob.
fn compute_live_signal_from_step(next_tok u32, cand_ids []u32, cand_logits []f32, step_logprob f32, has_logprob bool) (f32, bool, f32, bool) {
	if cand_ids.len > 0 && cand_logits.len == cand_ids.len {
		mut in_cand := false
		mut chosen_logit := f32(0.0)
		for ci, tid in cand_ids {
			if tid == next_tok {
				in_cand = true
				chosen_logit = cand_logits[ci]
				break
			}
		}
		nll, ok := cognition.compute_chosen_token_nll(chosen_logit, cand_logits, in_cand)
		if ok {
			conf := f32(math.exp(-f64(nll)))
			return conf, true, nll, true
		}
		return f32(0.0), false, f32(0.0), false
	}
	if has_logprob {
		lp := f64(step_logprob)
		if !math.is_nan(lp) && !math.is_inf(lp, 0) && lp <= 0.0 {
			nll := f32(-lp)
			conf := f32(math.exp(lp))
			return conf, true, nll, true
		}
	}
	return f32(0.0), false, f32(0.0), false
}

@[heap]
pub struct LiveForwardState {
pub mut:
	draft_windows        &DraftWindowRuntime = unsafe { nil }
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

pub struct RecentRequestEntry {
pub:
	timestamp_ms      i64
	prompt_tokens     int
	completion_tokens int
	ttft_ms           f64
	decode_tps        f64
	finish_reason     string
}
