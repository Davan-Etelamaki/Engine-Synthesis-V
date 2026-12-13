module server

import cognition
import config
import crypto.rand
import draft
import kv
import math
import model
import net
import os
import scheduler
import storage
import substrate
import sync
import time
import tokenizer

pub struct ServerOptions {
pub mut:
	host        string = '0.0.0.0'
	api_key     string
	cache_mode  string = 'NVFP4'
	dry_run     bool
	infer_fn    ?InferenceHook
	forward_fn  ?scheduler.ForwardFn
	model       &model.Qwen4ExpModel = unsafe { nil }
	scoped_auth substrate.ScopedApiKeyStore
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
pub struct ServerMetrics {
pub mut:
	mu                      sync.Mutex
	requests_total          u64
	active_jobs             int
	prompt_tokens_total     u64
	completion_tokens_total u64
	hook_accepted_draft     u64
	hook_proposed_draft     u64
	hook_gs_hits            u64
	hook_gs_lookups         u64
	hook_gdn_discards       u64
	ttft_ms_sum             f64
	ttft_samples            u64
	decode_ms_sum           f64
	disk_tier_bytes         u64
	last_prefill_tokens     int
	last_prefill_ms         f64
	last_prefill_tps        f64
	last_decode_tokens      int
	last_decode_ms          f64
	last_decode_tps         f64
	last_ttft_ms            f64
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
	alarm_logged                map[string]bool
}

pub struct ApiServer {
pub mut:
	cfg_store &config.ConfigStore
	pt        &kv.PageTable
	opts      ServerOptions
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
struct JobCapture {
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
	thinking_budget_tokens int
	reasoning_effort       string
	is_decision_only       bool
	is_extraction          bool
	extraction_fields      int
	prefilled_tpl_prefix   string
	grammar_src            string
	checkpoint_positions   []int
	image_spans            []model.ImageEmbedSpan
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
	is_disconnected        ?fn () bool
	on_keepalive           ?fn () bool
	on_progress            ?fn (int, int, int) bool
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

struct JobForwardState {
pub mut:
	kv_synced_len          int
	params                 cognition.SamplerParams
	rng_step               u64 = 1
	has_tpl                bool
	tpl_ctrl               cognition.DynamicTemplateController
	has_gbnf               bool
	gbnf_completed         bool
	gbnf_grammar           cognition.GbnfGrammar
	gbnf_state             cognition.GbnfState
	gbnf_grammar_sig       u64
	gbnf_utf8_buf          []u8
	gbnf_pending_toks      []u32
	has_trigger_fsm        bool
	trigger_init_done      bool
	trigger_fsm            cognition.TriggerGrammarFsm
	gbnf_state_history     []cognition.GbnfState
	has_think_ctrl         bool
	think_ctrl             cognition.ThinkingBudgetController
	loop_guard             cognition.OutputLoopGuard
	loop_text_buf          string
	loop_text_toks         int
	in_tool_call           bool
	in_think               bool
	loop_detected          bool
	loop_cause             string
	image_spans            []model.ImageEmbedSpan
	mrope_pos_delta        int
	mrope_delta_ready      bool
	logit_bias             map[int]f32
	want_logprobs          bool
	top_logprobs           int
	prompt_logprobs_n      int
	logprobs               []TokenLogprob
	prompt_logprobs        []TokenLogprob
	candidate_token_ids    []u32
	candidate_logits       []f32
	min_tokens             int
	n_branches             int = 1
	best_of                int = 1
	thinking_budget_tokens int
	reasoning_effort       string
	is_decision_only       bool
	is_extraction          bool
	extraction_fields      int
	prefilled_tpl_prefix   string
	has_loopcd_omega       bool
	loopcd_omega           f32
	has_loopcd_ref         bool
	loopcd_ref             int
	cancel_epoch           i64
	first_forced_at        int  = -1
	decoded_tokens         int
	keep_decoded_kv        bool = true
	capture                &JobCapture = unsafe { nil }
pub mut:
	is_disconnected        ?fn () bool
	on_keepalive           ?fn () bool
	on_progress            ?fn (int, int, int) bool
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
			gr_rollbacks := trigger_fsm.rollback(rejected) or { 0 }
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
		out << cognition.ParsedToolCall{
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

// offer_reply_prefix_to_radix registers a cleanly completed reply's full token prefix
// and KV pages back into the RadixTree prefix cache so multi-turn follow-ups hit warm KV.
pub fn offer_reply_prefix_to_radix(mut sched scheduler.Scheduler, mut pt kv.PageTable, job_id int, full_tokens []u32, gdn_slot int, page_size int) int {
	ps := if page_size > 0 { page_size } else { 256 }
	if full_tokens.len < ps {
		return 0
	}
	page_ids := pt.seq_pages[job_id] or { return 0 }
	full_pages := full_tokens.len / ps
	n_pages := if full_pages < page_ids.len { full_pages } else { page_ids.len }
	if n_pages <= 0 {
		return 0
	}
	_ = gdn_slot
	_, newly_inserted := sched.radix_tree.insert_prefix_with_state_tracked(full_tokens[..n_pages * ps],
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
struct LiveForwardState {
pub mut:
	jobs         map[int]JobForwardState
	ff_tok_cache map[string][]u32
	// R-3 §7.2 seam: once the owner loop is armed, forward_fn executes on
	// the owner thread (outside h.mu) while request threads register and
	// retire per-job rows, so the map needs its own lock. Lock order is
	// always h.mu -> fwd_state.mu; nothing takes them in reverse.
	mu sync.Mutex
}

fn apply_think_action(mut st JobForwardState, act cognition.ThinkingAction, tok_opt ?tokenizer.BpeTokenizer, mut extra []u32) bool {
	match act {
		.inject_soft_warn {
			record_forced_intervention(mut st, st.decoded_tokens)
			if tk := tok_opt { extra << tk.encode_readonly(st.think_ctrl.soft_warn_text()) }
		}
		.force_close_think {
			record_forced_intervention(mut st, st.decoded_tokens)
			if tk := tok_opt { extra << tk.encode_readonly(st.think_ctrl.force_close_text()) }
		}
		.loop_abort {
			record_forced_intervention(mut st, st.decoded_tokens)
			return true
		}
		.continue_gen {}
	}
	return false
}

pub fn observe_step_guards(mut st JobForwardState, draft_toks []u32, accepted int, next_tok u32, step_lp f32, has_step_lp bool, tok_opt ?tokenizer.BpeTokenizer, mut extra []u32) bool {
	lim := if accepted > 0 && accepted <= draft_toks.len { accepted } else { 0 }
	total := lim + 1
	for idx := 0; idx < total; idx++ {
		tok := if idx < lim { draft_toks[idx] } else { next_tok }
		is_bonus := idx == lim
		tok_s := if tk := tok_opt { tk.decode([tok]) } else { '' }
		if tok_s.len > 0 {
			st.loop_text_buf += tok_s
			if otc := st.loop_text_buf.last_index('<tool_call>') {
				st.in_tool_call = otc > (st.loop_text_buf.last_index('</tool_call>') or { -1 })
			} else if st.loop_text_buf.contains('</tool_call>') { st.in_tool_call = false }
			if oth := st.loop_text_buf.last_index('<think>') {
				st.in_think = oth > (st.loop_text_buf.last_index('</think>') or { -1 })
			} else if st.loop_text_buf.contains('</think>') { st.in_think = false }
		}
		if st.has_think_ctrl {
			mut sig_conf, mut has_sig_conf, mut sig_nll, mut sig_nll_ok := f32(0.0), false, f32(0.0), false
			if is_bonus {
				sig_conf, has_sig_conf, sig_nll, sig_nll_ok = compute_live_signal_from_step(next_tok,
					st.candidate_token_ids, st.candidate_logits, step_lp, has_step_lp)
			}
			think_act := st.think_ctrl.observe_token_with_signals(tok_s, !is_bonus || accepted > 0,
				sig_conf, has_sig_conf, sig_nll, sig_nll_ok)
			if apply_think_action(mut st, think_act, tok_opt, mut extra) { return true }
		}
		st.loop_text_toks++
		mut loop_hit := st.loop_guard.push_and_check(tok)
		if !loop_hit && st.loop_text_toks >= 32 {
			_ = st.loop_guard.push_text_and_check(st.loop_text_buf)
			st.loop_text_buf = ''
			st.loop_text_toks = 0
		}
		if loop_hit && !st.in_tool_call {
			if st.in_think || (st.has_think_ctrl && st.think_ctrl.in_thinking) {
				if tk := tok_opt { extra << tk.encode_readonly('</think>') }
				st.in_think = false
			}
			st.loop_detected = true
			st.loop_cause = if st.loop_guard.last_cause.len > 0 { st.loop_guard.last_cause } else { 'token_repeat' }
			if st.capture != unsafe { nil } {
				st.capture.loop_detected = true
				st.capture.loop_cause = st.loop_cause
			}
			record_forced_intervention(mut st, st.decoded_tokens + idx)
			return true
		}
	}
	return false
}

fn lookup_or_encode_ff_tokens(mut fs LiveForwardState, ff string, tok_opt ?tokenizer.BpeTokenizer) []u32 {
	fs.mu.@lock()
	cached := fs.ff_tok_cache[ff] or { []u32{} }
	fs.mu.unlock()
	if cached.len > 0 {
		return cached.clone()
	}
	enc := if tk := tok_opt { tk.encode_readonly(ff) } else { []u32{} }
	if enc.len > 0 {
		fs.mu.@lock()
		if fs.ff_tok_cache.len >= 1024 {
			fs.ff_tok_cache.clear()
		}
		fs.ff_tok_cache[ff] = enc.clone()
		fs.mu.unlock()
	}
	return enc
}

fn compute_batch_spec_draft_width(draft_lens []int, max_logit_rows int) int {
	bsz := draft_lens.len
	if bsz < 2 || bsz > 8 {
		return 0
	}
	mut min_d := 7
	for dl in draft_lens {
		if dl <= 0 {
			return 0
		}
		if dl < min_d {
			min_d = dl
		}
	}
	row_cap := if max_logit_rows > 0 && max_logit_rows < 64 { max_logit_rows } else { 64 }
	max_stride := row_cap / bsz
	if max_stride < 2 {
		return 0
	}
	return if min_d > max_stride - 1 { max_stride - 1 } else { min_d }
}

fn verify_batch_spec_lane(res_tokens []i32, lane_idx int, stride int, drafts []u32, min_draft int, stop_ids []u32) (int, u32, bool, i32) {
	base := lane_idx * stride
	mut accepted := 0
	mut stop_hit := false
	for k := 0; k < min_draft && k < drafts.len && base + k < res_tokens.len; k++ {
		if res_tokens[base + k] >= 0 && u32(res_tokens[base + k]) == drafts[k] {
			accepted++
			if drafts[k] in stop_ids {
				stop_hit = true
				break
			}
		} else {
			break
		}
	}
	next_tok := if base + accepted < res_tokens.len && res_tokens[base + accepted] >= 0 {
		u32(res_tokens[base + accepted])
	} else if base < res_tokens.len && res_tokens[base] >= 0 {
		u32(res_tokens[base])
	} else {
		u32(0)
	}
	if next_tok in stop_ids {
		stop_hit = true
	}
	return accepted, next_tok, stop_hit, i32(1 + accepted)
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

pub struct Handler {
pub mut:
	cfg_store &config.ConfigStore
	pt        &kv.PageTable
	sched     &scheduler.Scheduler
	store     &draft.MmapStore
	disk      &storage.DiskTier
	tok               ?tokenizer.BpeTokenizer
	vocab_strs        []string
	vocab_sig         u64
	vocab_trie        cognition.TokenizerPrefixTree
	stop_ids          []u32
	compaction_secret []u8
	opts              ServerOptions
	scoped_auth       substrate.ScopedApiKeyStore
	metrics           &ServerMetrics
	fwd_state         &LiveForwardState = &LiveForwardState{}
	s1_idem           &SystemOneIdemStore = new_system_one_idem_store()
	resp_store        &ResponseStateStore = new_response_state_store()
	tool_ctx          &ServerToolContext  = unsafe { nil }
	next_job          int = 1
	req_seq           i64 = 1
	mu                sync.Mutex
	owner      &scheduler.OwnerLoop = unsafe {
		nil
	}
	owner_mode     scheduler.SchedMode = .off
	eg2_mu         sync.Mutex
	eg2_engine     &model.EmbeddingGemma2Engine = unsafe { nil }
	eg2_model_path string
	conn_fds_mu    sync.Mutex
	conn_fds       map[u64]int
	nvml_probe      &substrate.NvmlProbe = unsafe { nil }
	ecu             &substrate.AdaptiveEcu = unsafe { nil }
	expert_heat     &substrate.ExpertHeatTracker = unsafe { nil }
	kernel_watchdog &substrate.KernelCoverageWatchdog = unsafe { nil }
	guest_guard     &kv.GuestModeGuard = unsafe { nil }
	namespace_hash  u64
	recent_reqs     []RecentRequestEntry
	slot_saves      map[int]string
	buf_pool        &ServerBufferPool = new_server_buffer_pool()
	cancel_pipe     &CancelPipe = new_cancel_pipe()
	tenant_quotas   MultiKeyQuotaRegistry = new_multi_key_quota_registry()
	lane_admission  &LaneAdmissionController = new_lane_admission_controller()
	loop_breaker    cognition.LoopBreakerTable = cognition.new_loop_breaker_table()
}

// sched_owner_mode_from_env — R-3 §7.2 toggle reader.
// unset | '' | '0' | 'off'  -> .off   (handler-driven path, today's semantics)
// '1' | 'on' | 'serial'      -> .serial (owner thread, one forward per active row)
// 'continuous'               -> .continuous (batched mixed-row forward, §I4,
//                                             gated behind the R-0 boot gate)
// Anything else is treated as off so a typo can never silently change engine
// behaviour on a prod boot.
fn sched_owner_mode_from_env() scheduler.SchedMode {
	env := os.getenv('ESV_SCHED_OWNER').trim_space().to_lower()
	match env {
		'0', 'off', 'false' {
			return .off
		}
		'1', 'on', 'true', 'serial' {
			return .serial
		}
		'', 'continuous' {
			return .continuous
		}
		else {
			return .continuous
		}
	}
}

fn resolve_stop_tokens_from_tok(tok_opt ?tokenizer.BpeTokenizer) []u32 {
	mut stops := []u32{}
	if tok := tok_opt {
		for name in ['<|endoftext|>', '<|im_end|>'] {
			if id := tok.added_tokens[name] {
				if id !in stops {
					stops << id
				}
			} else if id := tok.vocab[name] {
				if id !in stops {
					stops << id
				}
			}
		}
	}
	if stops.len == 0 {
		stops = [u32(151643), u32(151645)]
	}
	return stops
}

pub fn new_handler(mut cfg_store config.ConfigStore, mut pt kv.PageTable, opts ServerOptions) Handler {
	mut cfg := cfg_store.snapshot()
	if opts.model != unsafe { nil } && opts.model.cfg.max_batch_size > cfg.max_batch_size {
		keep_kv := if opts.model.cfg.total_kv_tokens > cfg.total_kv_tokens {
			opts.model.cfg.total_kv_tokens
		} else if cfg.total_kv_tokens > 0 {
			cfg.total_kv_tokens
		} else {
			i64(-1)
		}
		if next_cfg := cfg_store.reallocate_capacity(opts.model.cfg.max_batch_size, cfg.max_seq_len, keep_kv) {
			cfg = next_cfg
		}
	}
	mut tok_opt := ?tokenizer.BpeTokenizer(none)
	if cfg.model_dir.len > 0 {
		tok_path := os.join_path(cfg.model_dir, 'tokenizer.json')
		if os.is_file(tok_path) {
			if loaded := tokenizer.load_bpe_tokenizer(tok_path) {
				tok_opt = loaded
			}
		}
	}
	mut stop_ids := resolve_stop_tokens_from_tok(tok_opt)
	if cfg.model_dir.len > 0 {
		gen_cfg := tokenizer.load_generation_config(cfg.model_dir)
		for eid in gen_cfg.eos_token_ids {
			if eid !in stop_ids {
				stop_ids << eid
			}
		}
	}
	mut vocab_strs := []string{}
	if tok := tok_opt {
		mut max_id := u32(0)
		for id, _ in tok.id_to_token {
			if id > max_id {
				max_id = id
			}
		}
		if tok.id_to_token.len > 0 {
			mut target_vocab_len := int(max_id) + 1
			if opts.model != unsafe { nil } && opts.model.manifest.cfg.vocab_size > target_vocab_len {
				target_vocab_len = opts.model.manifest.cfg.vocab_size
			}
			vocab_strs = []string{len: target_vocab_len}
			for id, _ in tok.id_to_token {
				vocab_strs[int(id)] = tok.decode([id])
			}
		}
	}
	vocab_sig := cognition.compute_vocab_signature(vocab_strs)
	vocab_trie := cognition.new_tokenizer_prefix_tree(vocab_strs)
	model.set_cjk_head_block_vocab(vocab_strs)
	compaction_secret := rand.bytes(32) or {
		mut fb := []u8{len: 32}
		mut s := u64(time.sys_mono_now()) ^ u64(0x9E3779B97F4A7C15)
		for i := 0; i < 32; i++ {
			s ^= s << 13
			s ^= s >> 7
			s ^= s << 17
			fb[i] = u8(s & 0xff)
		}
		fb
	}
	mut metrics_ptr := &ServerMetrics{}
	mut fwd_state := &LiveForwardState{
		jobs: map[int]JobForwardState{}
	}
	mut store := if cfg.gs_mmap_path.len > 0 {
		draft.open_mmap_file(cfg.gs_mmap_path, 4096) or { draft.new_mmap_store('', 4096) }
	} else {
		draft.new_mmap_store('', 4096)
	}
	store_ptr := &store
	// Construct DiskTier BEFORE scheduler so 3-tier prefix cache + GDN milestones attach cleanly.
	disk_dir := if cfg.disk_tier_path.len > 0 {
		cfg.disk_tier_path
	} else {
		os.join_path(os.temp_dir(), 'es_disk_tier')
	}
	mut disk := storage.new_disk_tier(disk_dir, cfg.disk_cache_mb)
	resolved_model_dir := if cfg.model_dir.len > 0 && os.exists(cfg.model_dir) {
		os.real_path(cfg.model_dir)
	} else {
		cfg.model_dir
	}
	mut ns_str := '${resolved_model_dir}|${cfg.kv_codec}|${opts.cache_mode}|ps=${cfg.page_size}|mrope=v3|lp=${cfg.loop_passes}|lcd_w=${cfg.loopcd_omega}|lcd_r=${cfg.loopcd_ref}'
	if opts.model != unsafe { nil } {
		mc := opts.model.manifest.cfg
		ns_str += '|h=${mc.num_key_value_heads}|d=${mc.head_dim}|l=${mc.num_hidden_layers}'
	}
	mut ns_hash := u64(0xcbf29ce484222325)
	for b in ns_str.bytes() {
		ns_hash ^= u64(b)
		ns_hash *= u64(0x100000001b3)
	}
	disk.set_namespace_hash(ns_hash)
	disk_ptr := &disk
	pt.set_ram_budget_mb(cfg.sysmem_kv_mb)
	pt.attach_disk_tier(disk_ptr)
	pt.set_sealkv_tail_pages(cfg.sealkv_tail_pages)
	pt.set_cow_snapshots(cfg.cow_snapshots)

	mut nvml_probe := &substrate.NvmlProbe{}
	mut ecu := &substrate.AdaptiveEcu{
		mode: substrate.parse_power_mode(cfg.power_mode)
	}
	n_heat_layers := if opts.model != unsafe { nil } && opts.model.layers.len > 0 {
		opts.model.layers.len
	} else {
		48
	}
	n_heat_experts := if opts.model != unsafe { nil } && opts.model.manifest.cfg.num_experts > 0 {
		opts.model.manifest.cfg.num_experts
	} else {
		128
	}
	mut expert_heat_val := substrate.new_expert_heat_tracker(n_heat_layers, n_heat_experts)
	mut expert_heat := &expert_heat_val
	mut kernel_watchdog := &substrate.KernelCoverageWatchdog{}
	mut guest_guard_val := kv.new_guest_mode_guard(kv.guest_mode_max_spill_bytes)
	mut guest_guard := &guest_guard_val
	mut buf_pool := new_server_buffer_pool()
	mut cancel_pipe := new_cancel_pipe()
	mut tenant_quotas := new_multi_key_quota_registry()
	mut lane_admission := new_lane_admission_controller()
	lane_cap := u64(if cfg.max_batch_size > 0 { cfg.max_batch_size * 4 } else { 32 })
	lane_admission.configure_lane('inference', lane_cap, false)

	mut sched := scheduler.new_scheduler(cfg_store, store_ptr, pt)
	if vocab_strs.len > 0 {
		sched.set_digit_vocab_map(draft.build_digit_vocab_map_from_vocab_strs(vocab_strs))
	}
	sched.gdn_milestones.attach_disk_tier(disk_ptr)
	if opts.model != unsafe { nil } {
		// Registry 1.3b: clamp pure-prefill batch rows to the named streams
		// band capacity the model reports (0 = unset keeps legacy behavior).
		sched.set_streams_row_cap(opts.model.streams_row_capacity())
		if !opts.dry_run {
			mut mdl_ms := opts.model
			gdn_b, ple_b := mdl_ms.gdn_milestone_bytes()
			if gdn_b > 0 || ple_b > 0 {
				snap_fn := fn [mut mdl_ms] (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
					return mdl_ms.snapshot_slot_milestone(slot, gdn_dst, ple_dst)!
				}
				rest_fn := fn [mut mdl_ms, mut kernel_watchdog] (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) ! {
					kernel_watchdog.record_disk_restore()
					mdl_ms.restore_slot_milestone(slot, gdn_src, ple_src, hist, photon_len)!
				}
				per_slot_bytes := gdn_b + ple_b
				mut ms_slots := 16
				if cfg.sysmem_recurrent_mb > 0 && per_slot_bytes > 0 {
					budget_b := u64(cfg.sysmem_recurrent_mb) * 1024 * 1024
					calc := int(budget_b / per_slot_bytes)
					if calc > ms_slots {
						ms_slots = if calc > 512 { 512 } else { calc }
					}
				}
				sched.set_milestone_hooks(snap_fn, rest_fn, ms_slots, gdn_b, ple_b)
				sched.gdn_milestones.attach_disk_tier(disk_ptr)
			}
			mut mdl_io := opts.model
			exp_fn := fn [mut mdl_io] (pid int) ![]u8 {
				return mdl_io.export_kv_page_bytes(pid)!
			}
			imp_fn := fn [mut mdl_io, mut kernel_watchdog] (pid int, data []u8) ! {
				kernel_watchdog.record_disk_restore()
				mdl_io.import_kv_page_bytes(pid, data)!
			}
			sched.set_kv_page_io_hooks(exp_fn, imp_fn)
		}
	}
	mut sched_ptr := &sched
	if f := opts.forward_fn {
		sched.set_forward_fn(f)
	} else if opts.model != unsafe { nil } {
		mut mdl := opts.model
		mut pt_ref := pt
		is_dry := opts.dry_run
		// R-9: the forward path reads the LIVE config instead of the boot-time copy.
		// Capturing the store by reference (not the snapshot) keeps every knob change
		// made through ConfigStore.update_knobs -- zero restart -- visible to the next
		// forward boundary, while each invocation still runs against one coherent
		// snapshot taken at its own top (I2: knobs never tear mid-step).
		cs_ref := &cfg_store
		mut sched_ref_fwd := sched_ptr
		fwd := fn [mut mdl, mut pt_ref, mut sched_ref_fwd, mut fwd_state, mut metrics_ptr, mut kernel_watchdog, mut expert_heat, mut cancel_pipe, cs_ref, is_dry, stop_ids, tok_opt, vocab_strs, vocab_sig, vocab_trie] (inp scheduler.ForwardVerifyInput) !scheduler.ForwardVerifyOutput {
			// Seeded state is registered by the submitting handler thread;
			// under the armed owner loop this read runs on the owner thread,
			// so the map access is its own critical section (not h.mu).
			fwd_state.mu.@lock()
			mut st := fwd_state.jobs[inp.job_id] or { JobForwardState{} }
			fwd_state.mu.unlock()
			if st.cancel_epoch > 0 && cancel_pipe.is_cancelled(inp.job_id, st.cancel_epoch) {
				return scheduler.ForwardVerifyOutput{
					finished: true
				}
			}
			// Per-boundary knob snapshot: gdn_staged / dev_extents / graph_buckets /
			// mtp_draft_tokens below all reflect the config as of THIS forward pass.
			cfg := cs_ref.snapshot()
			mut seeded_prefix := false
			if st.kv_synced_len == 0 && inp.prefill_synced_len > 0 {
				st.kv_synced_len = inp.prefill_synced_len
				seeded_prefix = true
				if !is_dry {
					mdl.reset_mtp_kv(inp.gdn_slot)
					mdl.reset_dflash2_kv(inp.gdn_slot)
				}
			}
			if st.kv_synced_len > inp.prefix.len {
				st.kv_synced_len = 0
			}
			is_first_prefill := st.kv_synced_len == 0 && inp.prefix.len > 1
			if !st.mrope_delta_ready && st.image_spans.len > 0 {
				st.mrope_pos_delta = compute_mrope_pos_delta(st.image_spans)
				st.mrope_delta_ready = true
			}
			unsynced := if st.kv_synced_len < inp.prefix.len {
				inp.prefix[st.kv_synced_len..]
			} else {
				[]u32{}
			}
			if st.gbnf_completed {
				return scheduler.ForwardVerifyOutput{
					finished: true
				}
			}
			if st.has_gbnf && st.gbnf_grammar_sig == 0 {
				st.gbnf_grammar_sig = cognition.gbnf_grammar_signature(&st.gbnf_grammar)
			}
			if st.has_gbnf && !st.trigger_init_done {
				st.trigger_init_done = true
				if (st.has_think_ctrl && st.think_ctrl.in_thinking) || st.in_think {
					mut trig_seq := []int{}
					if tk := tok_opt { for tid in tk.encode_readonly('</think>') { trig_seq << int(tid) } }
					if trig_seq.len > 0 {
						if tfsm := cognition.new_trigger_grammar_fsm(trig_seq) { st.trigger_fsm, st.has_trigger_fsm = tfsm, true }
					}
				}
				if !st.has_trigger_fsm { st.trigger_fsm, st.has_trigger_fsm = cognition.new_trigger_grammar_always(), true }
			}
			gbnf_engaged := st.has_gbnf && (!st.has_trigger_fsm || st.trigger_fsm.is_engaged())
			gbnf_forced := if !inp.is_prefill && gbnf_engaged && vocab_trie.nodes.len > 0 {
				vocab_trie.forced_tokens_gbnf(&st.gbnf_grammar, st.gbnf_state, 32)
			} else { []int{} }
			active_mask := if !inp.is_prefill && gbnf_engaged && vocab_strs.len > 0 {
				if gbnf_forced.len >= 1 && gbnf_forced[0] >= 0 && gbnf_forced[0] < vocab_strs.len {
					cognition.single_token_bitmask_words(vocab_strs.len, gbnf_forced[0])
				} else if cfg.xgrammar_cache_enabled {
					cognition.compile_gbnf_mask_words_cached(&st.gbnf_grammar, st.gbnf_state,
						&vocab_trie, vocab_strs, st.gbnf_grammar_sig, vocab_sig)
				} else if vocab_trie.nodes.len > 0 {
					m, _ := vocab_trie.compile_gbnf_mask_trie(&st.gbnf_grammar, st.gbnf_state)
					m.words
				} else {
					st.gbnf_grammar.build_allowed_bitmask(st.gbnf_state, vocab_strs)
				}
			} else if !inp.is_prefill && st.has_tpl && vocab_strs.len > 0 {
				if cfg.xgrammar_cache_enabled {
					cognition.compile_active_mask_words_cached_sig(&st.tpl_ctrl, vocab_strs, vocab_sig)
				} else {
					cognition.compile_active_mask_words(&st.tpl_ctrl, vocab_strs)
				}
			} else { []u32{} }
			eff_draft_tokens := if gbnf_engaged && inp.draft_tokens.len > 0 {
				filter_draft_tokens_by_grammar(&st.gbnf_grammar, st.gbnf_state, inp.draft_tokens, vocab_strs)
			} else if active_mask.len > 0 && inp.draft_tokens.len > 0 {
				filter_draft_tokens_by_mask(inp.draft_tokens, active_mask)
			} else { inp.draft_tokens }
			mut batch_toks := []u32{cap: unsynced.len + eff_draft_tokens.len}
			batch_toks << unsynced
			batch_toks << eff_draft_tokens
			mut start_pos := st.kv_synced_len
			if inp.is_prefill {
				// Intermediate prefill chunks (prefill_has_more) forward all unsynced tokens
				// so milestone snapshots land on exact page boundaries. The final prefill chunk
				// leaves the last prompt token unsynced for the first decode step.
				if inp.prefill_has_more {
					if unsynced.len == 0 {
						if seeded_prefix {
							fwd_state.mu.@lock()
							fwd_state.jobs[inp.job_id] = st
							fwd_state.mu.unlock()
						}
						return scheduler.ForwardVerifyOutput{}
					}
				} else if unsynced.len <= 1 {
					if seeded_prefix {
						fwd_state.mu.@lock()
						fwd_state.jobs[inp.job_id] = st
						fwd_state.mu.unlock()
					}
					return scheduler.ForwardVerifyOutput{}
				}
				pre_toks := if inp.prefill_has_more {
					unsynced
				} else {
					unsynced[..unsynced.len - 1]
				}
				mut pre_positions := []i32{cap: pre_toks.len}
				for k := 0; k < pre_toks.len; k++ {
					pre_positions << i32(start_pos + k)
				}
				page_ids := pt_ref.seq_pages[inp.job_id] or { []int{} }
				mut block_table := []i32{cap: page_ids.len}
				for pid in page_ids {
					block_table << i32(pid)
				}
				seed_base := if st.params.seed >= 0 { u64(st.params.seed) } else { u64(1) }
				step_seed := if st.params.temperature <= 0.0 {
					u64(0)
				} else {
					seed_base ^ (u64(inp.job_id) * 0x9E3779B97F4A7C15) ^ st.rng_step
				}
				st.rng_step++
				prev_lcd_omega := mdl.cfg.loopcd_omega
				prev_lcd_ref := mdl.cfg.loopcd_ref
				if st.has_loopcd_omega {
					mdl.cfg.loopcd_omega = st.loopcd_omega
				}
				if st.has_loopcd_ref {
					mdl.cfg.loopcd_ref = st.loopcd_ref
				}
				if st.prompt_logprobs_n > 0 && pre_toks.len > 0 {
					// Prefill full pre_toks in a single transformer pass; forward_step chunks
					// only the LM head + sampling pass internally when sample_last_n > chunk_cap.
					mut unique_next_toks := []u32{}
					mut next_tok_seen := map[u32]bool{}
					for k := 0; k < pre_toks.len; k++ {
						t_pos := start_pos + k + 1
						if t_pos < inp.prefix.len {
							tt := inp.prefix[t_pos]
							if tt !in next_tok_seen {
								next_tok_seen[tt] = true
								unique_next_toks << tt
							}
						}
					}
					sub_res := mdl.forward_step(model.ForwardBatch{
						token_ids:           pre_toks
						positions:           pre_positions
						seq_lens:            [i32(start_pos)]
						block_table:         block_table
						slot_ids:            [i32(inp.gdn_slot)]
						extra_tokens:        pre_toks.len
						sample_last_n:       pre_toks.len
						is_prefill:          true
						staged_gdn:          cfg.gdn_staged
						loop_passes:         inp.loop_passes
						temperature:         f32(0.0)
						top_k:               0
						top_p:               f32(1.0)
						rep_penalty:         f32(1.0)
						freq_penalty:        f32(0.0)
						pres_penalty:        f32(0.0)
						want_logprobs:       true
						top_logprobs:        st.prompt_logprobs_n
						candidate_token_ids: unique_next_toks
						rng_seed:            u64(0)
						dry_run:             is_dry
						dev_extents:         false
						use_cuda_graph:      false
						dflash_active:       cfg.draft_mode == 'dflash'
						image_spans:         st.image_spans
					}) or {
						mdl.cfg.loopcd_omega = prev_lcd_omega
						mdl.cfg.loopcd_ref = prev_lcd_ref
						return err
					}
					if start_pos == 0 && st.prompt_logprobs.len == 0 && inp.prefix.len > 0 {
						st.prompt_logprobs << TokenLogprob{
							token_id: inp.prefix[0]
							logprob:  f32(0.0)
							rank:     1
						}
					}
					mut cand_pos_map := map[u32]int{}
					for ci, cid in unique_next_toks {
						cand_pos_map[cid] = ci
					}
					for k := 0; k < pre_toks.len; k++ {
						t_pos := start_pos + k + 1
						if t_pos >= inp.prefix.len {
							break
						}
						target_tok := inp.prefix[t_pos]
						top1_tok := if k < sub_res.next_tokens.len && sub_res.next_tokens[k] >= 0 {
							u32(sub_res.next_tokens[k])
						} else {
							target_tok
						}
						top1_lp := if k < sub_res.logprobs.len {
							sanitize_f32(sub_res.logprobs[k])
						} else {
							f32(0.0)
						}
						mut actual_lp := top1_lp
						mut actual_rank := 1
						mut tops := []TopLogprobEntry{}
						if k < sub_res.batch_candidate_logits.len
							&& sub_res.batch_candidate_logits[k].len == unique_next_toks.len {
							row_c := sub_res.batch_candidate_logits[k]
							if ci := cand_pos_map[target_tok] {
								mut mx := row_c[0]
								for v in row_c {
									if v > mx {
										mx = v
									}
								}
								mut se := f64(0.0)
								for v in row_c {
									se += math.exp(f64(v - mx))
								}
								lse := f64(mx) + math.log(if se > 0.0 { se } else { 1.0 })
								actual_lp = f32(f64(row_c[ci]) - lse)
								mut r_cnt := 1
								for v in row_c {
									if v > row_c[ci] {
										r_cnt++
									}
								}
								actual_rank = r_cnt
							}
						} else if top1_tok != target_tok {
							// Model's argmax differs from the actual next prompt token; bound
							// target logprob strictly below top-1 using remaining probability mass.
							p1 := math.exp(f64(if top1_lp > f32(0.0) { f32(0.0) } else { top1_lp }))
							rem := if 1.0 - p1 > 1e-7 { 1.0 - p1 } else { 1e-7 }
							rem_lp := f32(math.log(rem))
							actual_lp = if rem_lp < top1_lp { rem_lp } else { top1_lp - f32(1e-3) }
							actual_rank = 2
						}
						if st.prompt_logprobs_n > 0 {
							tops << TopLogprobEntry{
								token_id: top1_tok
								logprob:  top1_lp
							}
							if top1_tok != target_tok && st.prompt_logprobs_n > 1 {
								tops << TopLogprobEntry{
									token_id: target_tok
									logprob:  actual_lp
								}
							}
						}
						st.prompt_logprobs << TokenLogprob{
							token_id:   target_tok
							logprob:    actual_lp
							rank:       actual_rank
							top_tokens: tops
						}
					}
					if st.capture != unsafe { nil } {
						fwd_state.mu.@lock()
						st.capture.prompt_logprobs = st.prompt_logprobs.clone()
						fwd_state.mu.unlock()
					}
				} else {
					_ = mdl.forward_step(model.ForwardBatch{
						token_ids:      pre_toks
						positions:      pre_positions
						seq_lens:       [i32(start_pos)]
						block_table:    block_table
						slot_ids:       [i32(inp.gdn_slot)]
						extra_tokens:   pre_toks.len
						sample_last_n:  1
						is_prefill:     true
						staged_gdn:     cfg.gdn_staged
						loop_passes:    inp.loop_passes
						temperature:    st.params.temperature
						top_k:          st.params.top_k
						top_p:          st.params.top_p
						rep_penalty:    st.params.repetition_penalty
						freq_penalty:   st.params.frequency_penalty
						pres_penalty:   st.params.presence_penalty
						rng_seed:       step_seed
						dry_run:        is_dry
						dev_extents:    false
						use_cuda_graph: false
						dflash_active:  cfg.draft_mode == 'dflash'
						image_spans:    st.image_spans
					}) or {
						mdl.cfg.loopcd_omega = prev_lcd_omega
						mdl.cfg.loopcd_ref = prev_lcd_ref
						return err
					}
				}
				mdl.cfg.loopcd_omega = prev_lcd_omega
				mdl.cfg.loopcd_ref = prev_lcd_ref
				if cfg.mtp_draft_tokens > 0 && !is_dry {
					mdl.prefill_mtp_kv(inp.gdn_slot, pre_toks, pre_positions, block_table, start_pos,
						is_dry)!
				}
				st.kv_synced_len = start_pos + pre_toks.len
				fwd_state.mu.@lock()
				fwd_state.jobs[inp.job_id] = st
				fwd_state.mu.unlock()
				return scheduler.ForwardVerifyOutput{}
			}
			if batch_toks.len == 0 {
				if inp.prefix.len > 0 {
					batch_toks << inp.prefix[inp.prefix.len - 1]
					if start_pos >= inp.prefix.len {
						start_pos = inp.prefix.len - 1
					}
				} else {
					batch_toks << u32(0)
				}
			}
			mut positions := []i32{cap: batch_toks.len}
			for k := 0; k < batch_toks.len; k++ {
				positions << i32(start_pos + k)
			}
			mut rope_positions := []i32{}
			if !(is_first_prefill || inp.is_prefill) && st.mrope_pos_delta != 0 {
				rope_positions = []i32{cap: batch_toks.len}
				for k := 0; k < batch_toks.len; k++ {
					p_adj := start_pos + k + st.mrope_pos_delta
					rope_positions << i32(if p_adj >= 0 { p_adj } else { 0 })
				}
			}
			page_ids := pt_ref.seq_pages[inp.job_id] or { []int{} }
			mut block_table := []i32{cap: page_ids.len}
			for pid in page_ids {
				block_table << i32(pid)
			}
			sample_n := 1 + eff_draft_tokens.len
			seed_base := if st.params.seed >= 0 { u64(st.params.seed) } else { u64(1) }
			step_seed := if st.params.temperature <= 0.0 {
				u64(0)
			} else {
				seed_base ^ (u64(inp.job_id) * 0x9E3779B97F4A7C15) ^ st.rng_step
			}
			st.rng_step++
			hist_toks := if inp.prefix.len > 4096 {
				inp.prefix[inp.prefix.len - 4096..]
			} else {
				inp.prefix
			}
			eff_temp := if st.has_think_ctrl {
				st.think_ctrl.effective_temperature(st.params.temperature)
			} else {
				st.params.temperature
			}
			if model.should_dispatch_dflash_tree_verify(cfg.spec_tree_enabled, cfg.kv_codec, is_dry,
				is_first_prefill || inp.is_prefill, eff_draft_tokens.len, inp.draft_parents.len, inp.loop_passes,
				st.want_logprobs, st.logit_bias.len, gbnf_engaged, st.params.temperature, eff_temp,
				st.params.repetition_penalty, st.params.presence_penalty, st.params.frequency_penalty,
				st.has_think_ctrl, st.think_ctrl.in_thinking, st.think_ctrl.budget_tokens, st.think_ctrl.think_tokens, batch_toks.len) {
				raw_acc, raw_bonus, _ := mdl.verify_dflash_tree_step(inp.gdn_slot, batch_toks[0], eff_draft_tokens, inp.draft_parents, start_pos, block_table, is_dry)!
				acc_tree, bonus_tree, mut stop_tree := model.truncate_tree_accepted_on_stop(raw_acc, raw_bonus, stop_ids)
				st.kv_synced_len = inp.prefix.len + acc_tree.len
				mut extra_tree := []u32{}
				if !stop_tree && observe_step_guards(mut st, acc_tree, acc_tree.len, bonus_tree, f32(0.0), false, tok_opt, mut extra_tree) { stop_tree = true }
				if st.has_gbnf && !stop_tree && st.has_trigger_fsm {
					if !advance_trigger_grammar_with_spec(mut st.trigger_fsm, &st.gbnf_grammar, mut st.gbnf_state, mut st.gbnf_state_history, mut st.gbnf_pending_toks, mut st.gbnf_utf8_buf, acc_tree, acc_tree.len, bonus_tree, tok_opt) { stop_tree = true }
					if !stop_tree && st.trigger_fsm.is_engaged() && st.gbnf_grammar.is_complete(st.gbnf_state) { stop_tree = true }
				}
				st.decoded_tokens += acc_tree.len + 1
				mut tree_mtp_toks, mut tree_mtp_parents := []u32{}, []i32{}
				gbnf_engaged_tree := st.has_gbnf && (!st.has_trigger_fsm || st.trigger_fsm.is_engaged())
				if !stop_tree && !gbnf_engaged_tree && extra_tree.len == 0 && !inp.skip_mtp && cfg.draft_mode == 'dflash' && mdl.dflash_ready() {
					if tr := mdl.propose_dflash2_tree(i32(bonus_tree), i32(inp.gdn_slot), i32(st.kv_synced_len), i32(st.kv_synced_len), 15, 4) {
						if tr.tokens.len > 1 { tree_mtp_toks, tree_mtp_parents = tr.tokens[1..].clone(), tr.parents[1..].clone() }
					}
					metrics_ptr.sync_dflash_metrics(&mdl.dflash)
				}
				fwd_state.mu.@lock()
				fwd_state.jobs[inp.job_id] = st
				fwd_state.mu.unlock()
				return scheduler.ForwardVerifyOutput{ accepted_count: acc_tree.len, accepted_tokens: acc_tree, next_token: bonus_tree, extra_emitted_tokens: extra_tree, mtp_tokens: tree_mtp_toks, mtp_parents: tree_mtp_parents, finished: stop_tree }
			}
			is_spec_verify := !is_dry && batch_toks.len > 1 && !(is_first_prefill || inp.is_prefill)
				&& cfg.gdn_staged
			if is_spec_verify {
				mdl.snapshot_ple_slot(inp.gdn_slot)
			}
			mut verify_draft_i32 := []i32{}
			if eff_draft_tokens.len > 0 && eff_temp > 0.0 && !(is_first_prefill || inp.is_prefill) {
				verify_draft_i32 = []i32{cap: eff_draft_tokens.len}
				for dt in eff_draft_tokens {
					verify_draft_i32 << i32(dt)
				}
			}
			prev_dec_omega := mdl.cfg.loopcd_omega
			prev_dec_ref := mdl.cfg.loopcd_ref
			if st.has_loopcd_omega {
				mdl.cfg.loopcd_omega = st.loopcd_omega
			}
			if st.has_loopcd_ref {
				mdl.cfg.loopcd_ref = st.loopcd_ref
			}
			t_step_fwd0 := time.sys_mono_now()
			res := mdl.forward_step(model.ForwardBatch{
				token_ids:           batch_toks
				positions:           positions
				rope_positions:      rope_positions
				seq_lens:            [i32(start_pos)]
				block_table:         block_table
				slot_ids:            [i32(inp.gdn_slot)]
				extra_tokens:        batch_toks.len
				sample_last_n:       sample_n
				verify_draft_tokens: verify_draft_i32
				is_prefill:     is_first_prefill || inp.is_prefill
				staged_gdn:     cfg.gdn_staged && is_spec_verify
				loop_passes:    inp.loop_passes
				temperature:    eff_temp
				top_k:          st.params.top_k
				top_p:          st.params.top_p
				min_p:          st.params.min_p
				rep_penalty:    st.params.repetition_penalty
				freq_penalty:   st.params.frequency_penalty
				pres_penalty:   st.params.presence_penalty
				history_tokens: hist_toks
				logit_bias:          st.logit_bias
				want_logprobs:       st.want_logprobs
				top_logprobs:        st.top_logprobs
				candidate_token_ids: st.candidate_token_ids
				rng_seed:            step_seed
				token_bitmask:       active_mask
				dry_run:             is_dry
				// With dev_extents armed, single-stream draft-verify batches become graph candidates.
				dev_extents:         cfg.dev_extents
				use_cuda_graph:      cfg.graph_buckets.len > 0 && !is_first_prefill && !inp.is_prefill && st.candidate_token_ids.len == 0
				dflash_active:       cfg.draft_mode == 'dflash'
				image_spans:         if is_first_prefill || inp.is_prefill { st.image_spans } else { []model.ImageEmbedSpan{} }
			}) or {
				mdl.cfg.loopcd_omega = prev_dec_omega
				mdl.cfg.loopcd_ref = prev_dec_ref
				return err
			}
			mdl.cfg.loopcd_omega = prev_dec_omega
			mdl.cfg.loopcd_ref = prev_dec_ref
			t_step_fwd_us := f64(time.sys_mono_now() - t_step_fwd0) / 1000.0
			mut t_step_commit_us := f64(0.0)
			mut t_step_aux_us := f64(0.0)
			mut t_step_draft_us := f64(0.0)
			if res.graph_replayed {
				kernel_watchdog.record_graph_hit()
			} else if !is_dry && !(is_first_prefill || inp.is_prefill) {
				if cfg.graph_buckets.len > 0 && st.candidate_token_ids.len == 0 {
					kernel_watchdog.record_graph_miss()
				}
				kernel_watchdog.record_eager_fallback()
			}
			if res.moe_steps > 0 && mdl.last_routed_experts.len > 0 {
				expert_heat.record_route(0, mdl.last_routed_experts)
			}
			if res.candidate_logits.len > 0 {
				st.candidate_logits = res.candidate_logits.clone()
			}
			mut accepted := 0
			mut stop_hit := false
			mut next_tok := u32(0)
			if res.leviathan_used {
				max_acc := if res.leviathan_accepted < eff_draft_tokens.len {
					res.leviathan_accepted
				} else {
					eff_draft_tokens.len
				}
				for k := 0; k < max_acc; k++ {
					accepted++
					if eff_draft_tokens[k] in stop_ids {
						stop_hit = true
						break
					}
				}
				next_tok = if res.leviathan_bonus >= 0 {
					u32(res.leviathan_bonus)
				} else {
					u32(0)
				}
			} else {
				for k := 0; k < eff_draft_tokens.len && k < res.next_tokens.len; k++ {
					if res.next_tokens[k] >= 0 && u32(res.next_tokens[k]) == eff_draft_tokens[k] {
						accepted++
						if eff_draft_tokens[k] in stop_ids {
							stop_hit = true
							break
						}
					} else {
						break
					}
				}
				next_tok = if accepted < res.next_tokens.len && res.next_tokens[accepted] >= 0 {
					u32(res.next_tokens[accepted])
				} else if res.next_tokens.len > 0 && res.next_tokens[0] >= 0 {
					u32(res.next_tokens[0])
				} else {
					u32(0)
				}
			}
			// Speculative GDN + PLE state commit/replay for multi-row verify batches:
			// for batch_toks.len <= 8, commit directly from the per-step GDN+PLE verify ring
			// without replaying rejected prefixes; for larger batches, fall back to full commit
			// or PLE restore + accepted-prefix replay.
			mut replay_used := false
			mut replay_logprob := f32(0.0)
			mut has_replay_logprob := false
			if is_spec_verify {
				t_cm0 := time.sys_mono_now()
				keep_n := unsynced.len + accepted
				keep_end := if keep_n > 0 && keep_n <= batch_toks.len { keep_n } else { 1 }
				if mdl.gdn_bufs.proj_keep_active {
					mdl.commit_or_replay_proj_keep_slot(inp.gdn_slot, keep_end, accepted == eff_draft_tokens.len)!
					mdl.commit_ple_verify_slot(inp.gdn_slot, keep_end, keep_end - 1,
						batch_toks[..keep_end])!
				} else if batch_toks.len <= 8 || mdl.gdn_bufs.deltalog_verify_active {
					mdl.commit_verify_state_slot(inp.gdn_slot, keep_end, keep_end - 1,
						batch_toks[..keep_end])!
				} else if accepted == eff_draft_tokens.len {
					mdl.commit_gdn_stage(1, false)!
				} else {
					mdl.restore_ple_slot(inp.gdn_slot)
					replay_toks := batch_toks[..keep_end].clone()
					replay_pos := positions[..keep_end].clone()
					replay_seed := if st.params.temperature <= 0.0 {
						u64(0)
					} else {
						seed_base ^ (u64(inp.job_id) * 0x9E3779B97F4A7C15) ^ (st.rng_step
							+ 0xA5A5A5A5A5A5A5A5)
					}
					st.rng_step++
					mut replay_rope_pos := []i32{}
					if st.mrope_pos_delta != 0 {
						replay_rope_pos = []i32{cap: replay_pos.len}
						for rp in replay_pos {
							p_adj := int(rp) + st.mrope_pos_delta
							replay_rope_pos << i32(if p_adj >= 0 { p_adj } else { 0 })
						}
					}
					if rep := mdl.forward_step(model.ForwardBatch{
						token_ids:      replay_toks
						positions:      replay_pos
						rope_positions: replay_rope_pos
						seq_lens:       [i32(start_pos)]
						block_table:    block_table
						slot_ids:       [i32(inp.gdn_slot)]
						extra_tokens:   replay_toks.len
						sample_last_n:  1
						is_prefill:     false
						staged_gdn:     false
						loop_passes:    inp.loop_passes
						temperature:    st.params.temperature
						top_k:          st.params.top_k
						top_p:          st.params.top_p
						min_p:          st.params.min_p
						rep_penalty:    st.params.repetition_penalty
						freq_penalty:   st.params.frequency_penalty
						pres_penalty:   st.params.presence_penalty
						history_tokens: hist_toks
						logit_bias:     st.logit_bias
						want_logprobs:  st.want_logprobs
						top_logprobs:   st.top_logprobs
						rng_seed:       replay_seed
						token_bitmask:  active_mask
						dry_run:        false
						use_cuda_graph: cfg.graph_buckets.len > 0
						dflash_active:  cfg.draft_mode == 'dflash'
					}) {
						if rep.next_tokens.len > 0 && rep.next_tokens[0] >= 0 {
							next_tok = u32(rep.next_tokens[0])
							replay_used = true
							if rep.logprobs.len > 0 {
								replay_logprob = rep.logprobs[0]
								has_replay_logprob = true
							}
						}
					}
				}
				t_step_commit_us = f64(time.sys_mono_now() - t_cm0) / 1000.0
			}
			if st.want_logprobs && (res.logprobs.len > 0 || has_replay_logprob) {
				for k := 0; k < accepted && k < res.logprobs.len; k++ {
					st.logprobs << TokenLogprob{
						token_id: eff_draft_tokens[k]
						logprob:  res.logprobs[k]
					}
				}
				if !stop_hit {
					if replay_used && has_replay_logprob {
						st.logprobs << TokenLogprob{
							token_id: next_tok
							logprob:  replay_logprob
						}
					} else if accepted < res.logprobs.len {
						st.logprobs << TokenLogprob{
							token_id: next_tok
							logprob:  res.logprobs[accepted]
						}
					}
				}
			}
			if next_tok in stop_ids {
				stop_hit = true
			}
			if st.has_gbnf && !stop_hit {
				if st.has_trigger_fsm {
					if !advance_trigger_grammar_with_spec(mut st.trigger_fsm, &st.gbnf_grammar,
						mut st.gbnf_state, mut st.gbnf_state_history, mut st.gbnf_pending_toks,
						mut st.gbnf_utf8_buf, eff_draft_tokens, accepted, next_tok, tok_opt) {
						stop_hit = true
					}
					if !stop_hit && st.trigger_fsm.is_engaged()
						&& st.gbnf_grammar.is_complete(st.gbnf_state) {
						st.gbnf_completed = true
					}
				} else {
					mut gbnf_step_toks := []u32{cap: accepted + 1}
					for k := 0; k < accepted; k++ {
						gbnf_step_toks << eff_draft_tokens[k]
					}
					gbnf_step_toks << next_tok
					if !advance_gbnf_tokens_buffered(&st.gbnf_grammar, mut st.gbnf_state,
						mut st.gbnf_pending_toks, mut st.gbnf_utf8_buf, gbnf_step_toks, tok_opt) {
						stop_hit = true
					}
					if !stop_hit && st.gbnf_grammar.is_complete(st.gbnf_state) {
						st.gbnf_completed = true
					}
				}
			}
			mut extra_emitted := []u32{}
			if !stop_hit {
				mut step_lp := f32(0.0)
				mut has_step_lp := false
				if replay_used && has_replay_logprob {
					step_lp, has_step_lp = replay_logprob, true
				} else if accepted < res.logprobs.len {
					step_lp, has_step_lp = res.logprobs[accepted], true
				}
				if observe_step_guards(mut st, eff_draft_tokens, accepted, next_tok, step_lp,
					has_step_lp, tok_opt, mut extra_emitted) {
					stop_hit = true
				}
			}
			st.decoded_tokens += accepted + 1
			if stop_hit {
				if finalize_decoded_stream_kv_policy(mut st, 'stop') {
					mut reply_full := []u32{cap: inp.prefix.len + accepted + 1}
					reply_full << inp.prefix
					for k := 0; k < accepted; k++ {
						reply_full << eff_draft_tokens[k]
					}
					reply_full << next_tok
					_ = offer_reply_prefix_to_radix(mut sched_ref_fwd, mut pt_ref, inp.job_id,
						reply_full, inp.gdn_slot, cfg.page_size)
				}
			}
			st.kv_synced_len = inp.prefix.len + accepted
			keep_n_mtp := unsynced.len + accepted
			keep_end_mtp := if keep_n_mtp > 0 && keep_n_mtp <= batch_toks.len { keep_n_mtp } else { 1 }
			t_aux0 := time.sys_mono_now()
			if !is_dry && cfg.draft_mode == 'dflash' && mdl.dflash_ready() && is_spec_verify && !inp.is_prefill && !is_first_prefill {
				tap_cap := model.dflash_effective_tap_cap(mdl.dflash.tap_cap_rows)
				if batch_toks.len <= tap_cap {
					mdl.append_dflash2_context_kv([i32(inp.gdn_slot)], [i32(start_pos)], keep_end_mtp)!
				} else if keep_end_mtp == batch_toks.len {
					mdl.append_dflash2_context_kv([i32(inp.gdn_slot)], [i32(start_pos + keep_end_mtp - tap_cap)], tap_cap)!
				} else {
					mdl.reset_dflash2_kv(inp.gdn_slot)
				}
			}
			if cfg.draft_mode == 'mtp' && cfg.mtp_draft_tokens > 0 && !is_dry {
				mdl.resync_mtp_kv(inp.gdn_slot, accepted, batch_toks[..keep_end_mtp], start_pos,
					block_table, is_dry)!
			}
			t_step_aux_us = f64(time.sys_mono_now() - t_aux0) / 1000.0
			if !is_dry && mdl.dflash_ready() {
				metrics_ptr.sync_dflash_metrics(&mdl.dflash)
			}
			mut ff_toks := []u32{}
			mut ff_is_gbnf := false
			mut tpl_before_ff := st.tpl_ctrl
			if st.has_tpl && !st.has_gbnf && !stop_hit {
				mut step_toks := []u32{cap: accepted + 1}
				for k := 0; k < accepted; k++ { step_toks << eff_draft_tokens[k] }
				step_toks << next_tok
				step_txt := if tk := tok_opt { tk.decode(step_toks) } else { '' }
				if step_txt.len > 0 {
					if st.tpl_ctrl.active { st.tpl_ctrl.advance_after_model_token(step_txt) } else { _ = st.tpl_ctrl.on_text_emitted(step_txt) }
				}
				if st.tpl_ctrl.active {
					tpl_before_ff = st.tpl_ctrl
					ff := st.tpl_ctrl.next_fast_forward_chunk()
					if ff.len > 0 { ff_toks = lookup_or_encode_ff_tokens(mut fwd_state, ff, tok_opt) }
				}
			} else if st.has_gbnf && !stop_hit && !st.gbnf_completed && vocab_trie.nodes.len > 0 && (!st.has_trigger_fsm || st.trigger_fsm.is_engaged()) {
				f_run := vocab_trie.forced_tokens_gbnf(&st.gbnf_grammar, st.gbnf_state, 32)
				if f_run.len >= 2 {
					for ft in f_run {
						if ft >= 0 && ft < vocab_strs.len { ff_toks << u32(ft) } else { break }
					}
					if ff_toks.len >= 2 { ff_is_gbnf = true } else { ff_toks.clear() }
				}
			}
			if ff_toks.len > 0 {
				ff_start_pos := st.kv_synced_len
				mut ingest_toks := []u32{cap: ff_toks.len}
				ingest_toks << next_tok
				for k := 0; k < ff_toks.len - 1; k++ { ingest_toks << ff_toks[k] }
				ps := if cfg.page_size > 0 { cfg.page_size } else { 256 }
				need_ff_pages := (ff_start_pos + ingest_toks.len + ps - 1) / ps
				if !is_dry && need_ff_pages > block_table.len {
					if !ff_is_gbnf { st.tpl_ctrl = tpl_before_ff }
				} else {
					if ff_is_gbnf {
						_ = advance_gbnf_tokens_buffered(&st.gbnf_grammar, mut st.gbnf_state,
							mut st.gbnf_pending_toks, mut st.gbnf_utf8_buf, ff_toks, tok_opt)
						if st.gbnf_grammar.is_complete(st.gbnf_state) { st.gbnf_completed = true }
					}
					mut ff_positions := []i32{cap: ingest_toks.len}
					for k := 0; k < ingest_toks.len; k++ { ff_positions << i32(ff_start_pos + k) }
					mut ff_rope_positions := []i32{}
					if st.mrope_pos_delta != 0 {
						ff_rope_positions = []i32{cap: ingest_toks.len}
						for k := 0; k < ingest_toks.len; k++ {
							p_ff := ff_start_pos + k + st.mrope_pos_delta
							ff_rope_positions << i32(if p_ff >= 0 { p_ff } else { 0 })
						}
					}
					_ = mdl.forward_step(model.ForwardBatch{
						token_ids: ingest_toks, positions: ff_positions, rope_positions: ff_rope_positions,
						seq_lens: [i32(ff_start_pos)], block_table: block_table, slot_ids: [i32(inp.gdn_slot)],
						extra_tokens: ingest_toks.len, sample_last_n: 1, is_prefill: true, staged_gdn: false,
						loop_passes: inp.loop_passes, temperature: st.params.temperature, top_k: st.params.top_k,
						top_p: st.params.top_p, min_p: st.params.min_p, rep_penalty: st.params.repetition_penalty,
						freq_penalty: st.params.frequency_penalty, pres_penalty: st.params.presence_penalty,
						rng_seed: step_seed, dry_run: is_dry, dev_extents: false, use_cuda_graph: false,
						dflash_active: cfg.draft_mode == 'dflash'
					})!
					if cfg.mtp_draft_tokens > 0 && !is_dry {
						mdl.prefill_mtp_kv(inp.gdn_slot, ingest_toks, ff_positions, block_table, ff_start_pos, is_dry)!
					}
					st.kv_synced_len += ff_toks.len
					extra_emitted = ff_toks.clone()
					metrics_ptr.mu.@lock()
					metrics_ptr.tpl_ff_chunks++
					metrics_ptr.tpl_ff_tokens += u64(ff_toks.len)
					metrics_ptr.mu.unlock()
				}
			}
			fwd_state.mu.@lock()
			if st.capture != unsafe { nil } {
				if st.candidate_logits.len > 0 {
					st.capture.candidate_logits = st.candidate_logits.clone()
				}
				if st.logprobs.len > 0 {
					st.capture.logprobs = st.logprobs.clone()
				}
				st.capture.first_forced_at = st.first_forced_at
				st.capture.kv_prefix_preserved = st.keep_decoded_kv
				st.capture.adaptive_tier = st.think_ctrl.auto_tier
				st.capture.adaptive_promotions = st.think_ctrl.adaptive.promotions
			}
			fwd_state.jobs[inp.job_id] = st
			fwd_state.mu.unlock()
			mut mtp_toks, mut mtp_parents := []u32{}, []i32{}
			allow_draft_prop := cfg.draft_mode != 'off' && cfg.draft_mode != 'ngram'
				&& (cfg.draft_mode == 'dflash' || cfg.mtp_draft_tokens > 0 || cfg.draft_tokens > 0)
			if !stop_hit && extra_emitted.len == 0 && !inp.skip_mtp && allow_draft_prop && !is_dry {
				t_dr0 := time.sys_mono_now()
				if cfg.draft_mode == 'dflash' && mdl.dflash_ready() {
					max_df := if mdl.dflash.cfg.block_size > 1 { 2 * (mdl.dflash.cfg.block_size - 1) } else { 14 }
					df_cap := if cfg.draft_mode == 'dflash' || cfg.draft_tokens >= max_df || cfg.draft_tokens <= 0 { max_df } else { cfg.draft_tokens }
					gbnf_engaged_post := st.has_gbnf && (!st.has_trigger_fsm || st.trigger_fsm.is_engaged())
					if model.should_dispatch_dflash_tree_verify(cfg.spec_tree_enabled, cfg.kv_codec, is_dry, false,
						2, 2, 1, st.want_logprobs, st.logit_bias.len, gbnf_engaged_post, st.params.temperature, eff_temp,
						st.params.repetition_penalty, st.params.presence_penalty, st.params.frequency_penalty,
						st.has_think_ctrl, st.think_ctrl.in_thinking, st.think_ctrl.budget_tokens, st.think_ctrl.think_tokens, 1) {
						if tree_res := mdl.propose_dflash2_tree(i32(next_tok), i32(inp.gdn_slot), i32(st.kv_synced_len), i32(st.kv_synced_len), 15, 4) {
							if tree_res.tokens.len > 1 { mtp_toks, mtp_parents = tree_res.tokens[1..].clone(), tree_res.parents[1..].clone() }
						} else { eprintln('[engine-synthesis] dflash2 tree proposal failed: ${err}') }
					} else {
						if df_res := mdl.propose_dflash2_block([i32(next_tok)], [i32(inp.gdn_slot)],
							[i32(st.kv_synced_len)], [i32(st.kv_synced_len)]) {
							if df_res.tokens.len > 0 && df_res.tokens[0].len > 0 {
								kept_toks, _ := model.causal_confidence_trim(df_res.tokens[0],
									df_res.probs[0], df_res.sum_sq[0], mdl.dflash.confidence_thresh)
								if df_res.tokens[0].len > kept_toks.len {
									mdl.dflash.trimmed_tokens += u64(df_res.tokens[0].len - kept_toks.len)
								}
								limit := if df_cap > 0 && kept_toks.len > df_cap { df_cap } else { kept_toks.len }
								for ti := 0; ti < limit; ti++ {
									mtp_toks << kept_toks[ti]
								}
							}
						} else {
							eprintln('[engine-synthesis] dflash2 block proposal failed: ${err}')
						}
					}
					metrics_ptr.sync_dflash_metrics(&mdl.dflash)
				} else if mdl.mtp_head.active && mdl.act.hidden != unsafe { nil } {
					if mtp_res := mdl.forward_mtp_draft(mdl.act.hidden, [next_tok], cfg.mtp_draft_tokens, is_dry, st.kv_synced_len, inp.gdn_slot) {
						for dt in mtp_res.draft_tokens {
							if dt >= 0 { mtp_toks << u32(dt) }
						}
					}
				}
				t_step_draft_us = f64(time.sys_mono_now() - t_dr0) / 1000.0
			}
			if !is_dry && !(is_first_prefill || inp.is_prefill) {
				metrics_ptr.record_step_us_ema(t_step_fwd_us, t_step_commit_us, t_step_aux_us, t_step_draft_us)
			}
			return scheduler.ForwardVerifyOutput{
				accepted_count:       accepted
				next_token:           next_tok
				extra_emitted_tokens: extra_emitted
				mtp_tokens:           mtp_toks
				mtp_parents:          mtp_parents
				finished:             stop_hit
			}
		}
		sched.set_forward_fn(fwd)
		mut sched_ref_batch := sched_ptr
		fwd_batch := fn [mut mdl, mut pt_ref, mut sched_ref_batch, mut fwd_state, mut kernel_watchdog, mut expert_heat, mut metrics_ptr, cs_ref, is_dry, stop_ids, tok_opt, fwd] (inputs []scheduler.ForwardVerifyInput) ![]scheduler.ForwardVerifyOutput {
			if inputs.len == 0 {
				return []scheduler.ForwardVerifyOutput{}
			}
			cfg := cs_ref.snapshot()
			mut results := []scheduler.ForwardVerifyOutput{len: inputs.len}
			mut cand_idx := []int{cap: inputs.len}
			mut cand_states := []JobForwardState{cap: inputs.len}
			mut cand_synced := []int{cap: inputs.len}
			mut cand_pages := [][]int{cap: inputs.len}
			mut fallback_orig_idx := []int{cap: inputs.len}
			mut used_slots := map[int]bool{}
			graph_max_pages := mdl.graph_runner.max_seq_pages
			vocab_sz := if mdl.manifest.cfg.vocab_size > 0 { mdl.manifest.cfg.vocab_size } else { 151936 }
			max_batch_logit_rows := if vocab_sz > 0 { (32 * 1024 * 1024) / (vocab_sz * 4) } else { 64 }
			mut n_draft_cand := 0
			for i, inp in inputs {
				fwd_state.mu.@lock()
				st := fwd_state.jobs[inp.job_id] or { JobForwardState{} }
				fwd_state.mu.unlock()
				mut kv_synced := if st.kv_synced_len == 0 && inp.prefill_synced_len > 0 { inp.prefill_synced_len } else { st.kv_synced_len }
				if kv_synced > inp.prefix.len {
					kv_synced = 0
				}
				is_first_prefill := kv_synced == 0 && inp.prefix.len > 1
				unsynced_len := if kv_synced < inp.prefix.len { inp.prefix.len - kv_synced } else { 0 }
				page_ids := pt_ref.seq_pages[inp.job_id] or { []int{} }
				ok := !inp.is_prefill && !is_first_prefill && inp.loop_passes == 1 && !inp.use_partial_kv
					&& unsynced_len == 1 && !mdl.cfg.async_attn_enabled
					&& (!st.want_logprobs || (st.is_decision_only && st.candidate_token_ids.len > 0))
					&& st.logit_bias.len == 0 && !st.has_loopcd_omega && !st.has_loopcd_ref && st.prompt_logprobs_n <= 0
					&& inp.gdn_slot >= 0 && (mdl.cfg.max_batch_size <= 0 || inp.gdn_slot < mdl.cfg.max_batch_size)
					&& inp.gdn_slot !in used_slots && (graph_max_pages <= 0 || page_ids.len <= graph_max_pages)
				if ok {
					used_slots[inp.gdn_slot] = true
					cand_idx << i
					cand_states << st
					cand_synced << kv_synced
					cand_pages << page_ids
					if inp.draft_tokens.len > 0 {
						n_draft_cand++
					}
				} else {
					fallback_orig_idx << i
				}
			}
			use_draft_batch := n_draft_cand >= 2
			mut elig_orig_idx := []int{cap: cand_idx.len}
			mut elig_states := []JobForwardState{cap: cand_idx.len}
			mut elig_synced := []int{cap: cand_idx.len}
			mut elig_pages := [][]int{cap: cand_idx.len}
			mut elig_draft_lens := []int{cap: cand_idx.len}
			for ci, orig_i in cand_idx {
				has_d := inputs[orig_i].draft_tokens.len > 0
				take := if use_draft_batch {
					has_d && elig_orig_idx.len < 8
				} else {
					!has_d && (max_batch_logit_rows <= 0 || elig_orig_idx.len < max_batch_logit_rows)
				}
				if take {
					elig_orig_idx << orig_i
					elig_states << cand_states[ci]
					elig_synced << cand_synced[ci]
					elig_pages << cand_pages[ci]
					elig_draft_lens << inputs[orig_i].draft_tokens.len
				} else {
					fallback_orig_idx << orig_i
				}
			}
			mut hetero_samplers := false
			mut ref_temp := f32(0.0)
			mut ref_top_k := 0
			mut ref_top_p := f32(1.0)
			mut ref_min_p := f32(0.0)
			for b, st in elig_states {
				has_pen := (st.params.repetition_penalty > 0.0 && st.params.repetition_penalty != 1.0)
					|| st.params.frequency_penalty != 0.0 || st.params.presence_penalty != 0.0
				if has_pen || st.has_think_ctrl || (st.params.temperature > 0.0 && st.params.seed >= 0) {
					hetero_samplers = true
				}
				if b == 0 {
					ref_temp, ref_top_k, ref_top_p, ref_min_p = st.params.temperature, st.params.top_k, st.params.top_p, st.params.min_p
				} else if (ref_temp <= 0.0 && st.params.temperature > 0.0)
					|| (ref_temp > 0.0 && (st.params.temperature != ref_temp || st.params.top_k != ref_top_k
					|| st.params.top_p != ref_top_p || st.params.min_p != ref_min_p)) {
					hetero_samplers = true
				}
			}

			if elig_orig_idx.len < 2 {
				if inputs.len == 1 {
					results[0] = fwd(inputs[0])!
					return results
				}
				mut last_err := ''
				mut ok_cnt := 0
				for i, inp in inputs {
					if out := fwd(inp) {
						results[i] = out
						ok_cnt++
					} else {
						kernel_watchdog.record_faulted_job()
						last_err = err.msg()
						results[i] = scheduler.ForwardVerifyOutput{
							finished: true
						}
					}
				}
				if ok_cnt == 0 && last_err.len > 0 {
					return error(last_err)
				}
				return results
			}

			bsz := elig_orig_idx.len
			min_draft := if use_draft_batch { compute_batch_spec_draft_width(elig_draft_lens, max_batch_logit_rows) } else { 0 }
			stride := min_draft + 1
			mut eff_max_pages := graph_max_pages
			if eff_max_pages <= 0 {
				for pids in elig_pages {
					if pids.len > eff_max_pages { eff_max_pages = pids.len }
				}
				if eff_max_pages <= 0 { eff_max_pages = 1 }
			}
			mut batch_toks := []u32{cap: bsz * stride}
			mut batch_positions := []i32{cap: bsz * stride}
			mut batch_rope_positions := []i32{}
			mut any_mrope_delta := false
			for b := 0; b < bsz; b++ {
				if !elig_states[b].mrope_delta_ready && elig_states[b].image_spans.len > 0 {
					elig_states[b].mrope_pos_delta = compute_mrope_pos_delta(elig_states[b].image_spans)
					elig_states[b].mrope_delta_ready = true
				}
				if elig_states[b].mrope_pos_delta != 0 {
					any_mrope_delta = true
					break
				}
			}
			if any_mrope_delta {
				batch_rope_positions = []i32{cap: bsz * stride}
			}
			mut batch_seq_lens := []i32{cap: bsz}
			mut batch_slot_ids := []i32{cap: bsz}
			mut batch_bt := []i32{len: bsz * eff_max_pages, init: i32(-1)}
			for b := 0; b < bsz; b++ {
				orig_i := elig_orig_idx[b]
				inp := inputs[orig_i]
				kv_synced := elig_synced[b]
				if elig_states[b].kv_synced_len == 0 && inp.prefill_synced_len > 0 && !is_dry {
					mdl.reset_mtp_kv(inp.gdn_slot)
					mdl.reset_dflash2_kv(inp.gdn_slot)
				}
				batch_toks << inp.prefix[kv_synced]
				for k := 0; k < min_draft; k++ {
					batch_toks << inp.draft_tokens[k]
				}
				for k := 0; k < stride; k++ {
					batch_positions << i32(kv_synced + k)
					if any_mrope_delta {
						b_pos := kv_synced + k + elig_states[b].mrope_pos_delta
						batch_rope_positions << i32(if b_pos >= 0 { b_pos } else { 0 })
					}
				}
				batch_seq_lens << i32(kv_synced)
				batch_slot_ids << i32(inp.gdn_slot)
				row_base := b * eff_max_pages
				for p, pid in elig_pages[b] {
					if p < eff_max_pages { batch_bt[row_base + p] = i32(pid) }
				}
			}
			batch_seed := if ref_temp <= 0.0 { u64(0) } else { u64(1) ^ (u64(inputs[elig_orig_idx[0]].job_id) * 0x9E3779B97F4A7C15) ^ elig_states[0].rng_step }
			mut union_cands := []u32{}
			mut cand_idx_map := map[u32]int{}
			for b := 0; b < bsz; b++ {
				for tid in elig_states[b].candidate_token_ids {
					if tid !in cand_idx_map {
						cand_idx_map[tid] = union_cands.len
						union_cands << tid
					}
				}
			}
			mut row_samplers := []model.RowSamplerSpec{}
			if hetero_samplers {
				row_samplers = []model.RowSamplerSpec{cap: bsz * stride}
				for b := 0; b < bsz; b++ {
					st_b := elig_states[b]
					s_base := if st_b.params.seed >= 0 { u64(st_b.params.seed) } else { u64(1) }
					r_seed := if st_b.params.temperature <= 0.0 { u64(0) } else { s_base ^ (u64(inputs[elig_orig_idx[b]].job_id) * 0x9E3779B97F4A7C15) ^ st_b.rng_step }
					eff_temp_b := if st_b.has_think_ctrl { st_b.think_ctrl.effective_temperature(st_b.params.temperature) } else { st_b.params.temperature }
					for k := 0; k < stride; k++ {
						row_samplers << model.RowSamplerSpec{
							temperature: eff_temp_b, top_k: st_b.params.top_k, top_p: st_b.params.top_p, min_p: st_b.params.min_p
							rep_penalty: st_b.params.repetition_penalty, freq_penalty: st_b.params.frequency_penalty, pres_penalty: st_b.params.presence_penalty
							history_tokens: inputs[elig_orig_idx[b]].prefix, rng_seed: if r_seed == 0 { u64(0) } else { r_seed + u64(k) }
						}
					}
				}
			}
			t_step_fwd0 := time.sys_mono_now()
			res := mdl.forward_step(model.ForwardBatch{
				token_ids: batch_toks, positions: batch_positions, rope_positions: batch_rope_positions
				seq_lens: batch_seq_lens, block_table: batch_bt, slot_ids: batch_slot_ids
				extra_tokens: stride, sample_last_n: bsz * stride, is_prefill: false
				staged_gdn: min_draft > 0 && cfg.gdn_staged, loop_passes: 1
				temperature: ref_temp, top_k: ref_top_k, top_p: ref_top_p, min_p: ref_min_p
				rep_penalty: f32(1.0), freq_penalty: f32(0.0), pres_penalty: f32(0.0)
				candidate_token_ids: union_cands, rng_seed: batch_seed, row_samplers: row_samplers
				dry_run: is_dry, dev_extents: cfg.dev_extents
				use_cuda_graph: cfg.graph_buckets.len > 0 && union_cands.len == 0
				dflash_active: cfg.draft_mode == 'dflash'
			})!
			if res.graph_replayed {
				kernel_watchdog.record_graph_hit()
			} else if !is_dry {
				if cfg.graph_buckets.len > 0 && union_cands.len == 0 { kernel_watchdog.record_graph_miss() }
				kernel_watchdog.record_eager_fallback()
			}
			if res.moe_steps > 0 && mdl.last_routed_experts.len > 0 {
				expert_heat.record_route(0, mdl.last_routed_experts)
			}
			mut accepted_arr := []int{len: bsz}
			mut next_tok_arr := []u32{len: bsz}
			mut stop_hit_arr := []bool{len: bsz}
			mut keep_counts := []i32{len: bsz}
			for b := 0; b < bsz; b++ {
				acc_b, nt_b, sh_b, kc_b := verify_batch_spec_lane(res.next_tokens, b, stride,
					inputs[elig_orig_idx[b]].draft_tokens, min_draft, stop_ids)
				accepted_arr[b], next_tok_arr[b], stop_hit_arr[b], keep_counts[b] = acc_b, nt_b, sh_b, kc_b
			}
			if min_draft > 0 {
				mdl.replay_proj_keep_many_slots(batch_slot_ids, keep_counts, stride)!
				for b := 0; b < bsz; b++ {
					kc := int(keep_counts[b])
					mdl.commit_ple_verify_slot(int(batch_slot_ids[b]), kc, kc - 1,
						batch_toks[b * stride..b * stride + kc])!
				}
				if !is_dry && cfg.draft_mode == 'dflash' && mdl.dflash_ready() && cfg.gdn_staged {
					tap_cap := model.dflash_effective_tap_cap(mdl.dflash.tap_cap_rows)
					if bsz * stride > tap_cap {
						for sid in batch_slot_ids { mdl.reset_dflash2_kv(int(sid)) }
					} else {
						mdl.append_dflash2_context_kv(batch_slot_ids, batch_seq_lens, stride)!
					}
				}
			}
			hidden_dim := if mdl.manifest.cfg.hidden_size > 0 { mdl.manifest.cfg.hidden_size } else { 2048 }
			mut df_orig_idx := []int{}
			mut df_roots := []i32{}
			mut df_slots := []i32{}
			mut df_ctx := []i32{}
			for b := 0; b < bsz; b++ {
				orig_i := elig_orig_idx[b]
				inp := inputs[orig_i]
				mut st := elig_states[b]
				st.rng_step++
				accepted_b := accepted_arr[b]
				cand_row := b * stride + accepted_b
				if st.candidate_token_ids.len > 0 && cand_row < res.batch_candidate_logits.len {
					row_logits := res.batch_candidate_logits[cand_row]
					mut job_cands := []f32{len: st.candidate_token_ids.len, init: f32(-1e30)}
					for ci, tid in st.candidate_token_ids {
						if uidx := cand_idx_map[tid] {
							if uidx >= 0 && uidx < row_logits.len { job_cands[ci] = row_logits[uidx] }
						}
					}
					st.candidate_logits = job_cands
				}
				next_tok := next_tok_arr[b]
				mut stop_hit := stop_hit_arr[b]
				eff_drafts_b := if min_draft > 0 { inp.draft_tokens[..min_draft] } else { []u32{} }
				if st.has_gbnf && !stop_hit {
					if st.has_trigger_fsm {
						if !advance_trigger_grammar_with_spec(mut st.trigger_fsm, &st.gbnf_grammar,
							mut st.gbnf_state, mut st.gbnf_state_history, mut st.gbnf_pending_toks,
							mut st.gbnf_utf8_buf, eff_drafts_b, accepted_b, next_tok, tok_opt) {
							stop_hit = true
						}
						if !stop_hit && st.trigger_fsm.is_engaged() && st.gbnf_grammar.is_complete(st.gbnf_state) {
							stop_hit = true
						}
					} else {
						mut gbnf_toks := []u32{cap: accepted_b + 1}
						for k := 0; k < accepted_b; k++ { gbnf_toks << eff_drafts_b[k] }
						gbnf_toks << next_tok
						if !advance_gbnf_tokens_buffered(&st.gbnf_grammar, mut st.gbnf_state,
							mut st.gbnf_pending_toks, mut st.gbnf_utf8_buf, gbnf_toks, tok_opt) {
							stop_hit = true
						}
						if !stop_hit && st.gbnf_grammar.is_complete(st.gbnf_state) { stop_hit = true }
					}
				}
				mut extra_emitted_b := []u32{}
				if !stop_hit && observe_step_guards(mut st, eff_drafts_b, accepted_b, next_tok,
					f32(0.0), false, tok_opt, mut extra_emitted_b) {
					stop_hit = true
				}
				st.decoded_tokens += accepted_b + 1
				if stop_hit {
					if finalize_decoded_stream_kv_policy(mut st, 'stop') {
						mut reply_full_b := []u32{cap: inp.prefix.len + accepted_b + 1}
						reply_full_b << inp.prefix
						for k := 0; k < accepted_b; k++ { reply_full_b << eff_drafts_b[k] }
						reply_full_b << next_tok
						_ = offer_reply_prefix_to_radix(mut sched_ref_batch, mut pt_ref, inp.job_id,
							reply_full_b, inp.gdn_slot, cfg.page_size)
					}
				}
				st.kv_synced_len = inp.prefix.len + accepted_b
				if st.has_tpl && !st.has_gbnf && !stop_hit && extra_emitted_b.len == 0 {
					mut tpl_toks_b := []u32{cap: accepted_b + 1}
					for k := 0; k < accepted_b; k++ { tpl_toks_b << eff_drafts_b[k] }
					tpl_toks_b << next_tok
					step_txt_b := if tk := tok_opt { tk.decode(tpl_toks_b) } else { '' }
					if step_txt_b.len > 0 {
						if st.tpl_ctrl.active {
							st.tpl_ctrl.advance_after_model_token(step_txt_b)
						} else {
							_ = st.tpl_ctrl.on_text_emitted(step_txt_b)
						}
					}
					if st.tpl_ctrl.active {
						tpl_before_ff_b := st.tpl_ctrl
						ff_b := st.tpl_ctrl.next_fast_forward_chunk()
						if ff_b.len > 0 {
							ff_toks_b := lookup_or_encode_ff_tokens(mut fwd_state, ff_b, tok_opt)
							if ff_toks_b.len > 0 {
								ff_start_pos_b := st.kv_synced_len
								mut ingest_toks_b := []u32{cap: ff_toks_b.len}
								ingest_toks_b << next_tok
								for k := 0; k < ff_toks_b.len - 1; k++ {
									ingest_toks_b << ff_toks_b[k]
								}
								ps_b := if cfg.page_size > 0 { cfg.page_size } else { 256 }
								need_ff_pages_b := (ff_start_pos_b + ingest_toks_b.len + ps_b - 1) / ps_b
								pids_ff := elig_pages[b]
								if !is_dry && need_ff_pages_b > pids_ff.len {
									st.tpl_ctrl = tpl_before_ff_b
								} else {
									mut job_bt_ff := []i32{cap: pids_ff.len}
									for pid in pids_ff {
										job_bt_ff << i32(pid)
									}
									mut ff_positions_b := []i32{cap: ingest_toks_b.len}
									for k := 0; k < ingest_toks_b.len; k++ {
										ff_positions_b << i32(ff_start_pos_b + k)
									}
									mut ff_rope_positions_b := []i32{}
									if st.mrope_pos_delta != 0 {
										ff_rope_positions_b = []i32{cap: ingest_toks_b.len}
										for k := 0; k < ingest_toks_b.len; k++ {
											p_ff_b := ff_start_pos_b + k + st.mrope_pos_delta
											ff_rope_positions_b << i32(if p_ff_b >= 0 { p_ff_b } else { 0 })
										}
									}
									s_base_ff := if st.params.seed >= 0 { u64(st.params.seed) } else { u64(1) }
									step_seed_ff := if st.params.temperature <= 0.0 { u64(0) } else { s_base_ff ^ (u64(inp.job_id) * 0x9E3779B97F4A7C15) ^ st.rng_step }
									_ = mdl.forward_step(model.ForwardBatch{
										token_ids:      ingest_toks_b
										positions:      ff_positions_b
										rope_positions: ff_rope_positions_b
										seq_lens:       [i32(ff_start_pos_b)]
										block_table:    job_bt_ff
										slot_ids:       [i32(inp.gdn_slot)]
										extra_tokens:   ingest_toks_b.len
										sample_last_n:  1
										is_prefill:     true
										staged_gdn:     false
										loop_passes:    inp.loop_passes
										temperature:    st.params.temperature
										top_k:          st.params.top_k
										top_p:          st.params.top_p
										min_p:          st.params.min_p
										rep_penalty:    st.params.repetition_penalty
										freq_penalty:   st.params.frequency_penalty
										pres_penalty:   st.params.presence_penalty
										rng_seed:       step_seed_ff
										dry_run:        is_dry
										dev_extents:    false
										use_cuda_graph: false
										dflash_active:  cfg.draft_mode == 'dflash'
									})!
									if cfg.mtp_draft_tokens > 0 && !is_dry {
										if !inp.skip_mtp {
											mdl.prefill_mtp_kv(inp.gdn_slot, ingest_toks_b, ff_positions_b, job_bt_ff, ff_start_pos_b, is_dry)!
										} else {
											mdl.reset_mtp_kv(inp.gdn_slot)
										}
									}
									st.kv_synced_len += ff_toks_b.len
									extra_emitted_b = ff_toks_b.clone()
									metrics_ptr.mu.@lock()
									metrics_ptr.tpl_ff_chunks++
									metrics_ptr.tpl_ff_tokens += u64(ff_toks_b.len)
									metrics_ptr.mu.unlock()
								}
							}
						}
					}
				}
				fwd_state.mu.@lock()
				if st.capture != unsafe { nil } {
					if st.candidate_logits.len > 0 {
						st.capture.candidate_logits = st.candidate_logits.clone()
					}
					st.capture.first_forced_at = st.first_forced_at
					st.capture.kv_prefix_preserved = st.keep_decoded_kv
					st.capture.adaptive_tier = st.think_ctrl.auto_tier
					st.capture.adaptive_promotions = st.think_ctrl.adaptive.promotions
				}
				fwd_state.jobs[inp.job_id] = st
				fwd_state.mu.unlock()
				mut mtp_resync_ok := true
				if !inp.skip_mtp && cfg.draft_mode == 'mtp' && cfg.mtp_draft_tokens > 0 && !is_dry {
					pids := elig_pages[b]
					mut job_bt := []i32{cap: pids.len}
					for pid in pids {
						job_bt << i32(pid)
					}
					lane_base := b * stride
					kc_b := int(keep_counts[b])
					mdl.resync_mtp_kv(inp.gdn_slot, accepted_b, batch_toks[lane_base..lane_base + kc_b],
						int(batch_seq_lens[b]), job_bt, is_dry) or {
						mdl.reset_mtp_kv(inp.gdn_slot)
						mtp_resync_ok = false
					}
				} else if cfg.mtp_draft_tokens > 0 && !is_dry {
					mdl.reset_mtp_kv(inp.gdn_slot)
					mtp_resync_ok = false
				}
				mut mtp_toks, mut mtp_parents := []u32{}, []i32{}
				allow_draft_b := cfg.draft_mode != 'off' && cfg.draft_mode != 'ngram'
					&& (cfg.draft_mode == 'dflash' || cfg.mtp_draft_tokens > 0 || cfg.draft_tokens > 0)
				if !stop_hit && extra_emitted_b.len == 0 && !inp.skip_mtp && allow_draft_b
					&& !is_dry {
					if cfg.draft_mode == 'dflash' && mdl.dflash_ready() {
						if df_orig_idx.len < model.dflash_max_batch {
							df_orig_idx << orig_i
							df_roots << i32(next_tok)
							df_slots << i32(inp.gdn_slot)
							df_ctx << i32(st.kv_synced_len)
						}
					} else if mtp_resync_ok && mdl.mtp_head.active && mdl.act.hidden != unsafe { nil } {
						row_hidden := unsafe { voidptr(u64(mdl.act.hidden) + u64(cand_row) * u64(hidden_dim) * 2) }
						if mtp_res := mdl.forward_mtp_draft(row_hidden, [next_tok], cfg.mtp_draft_tokens,
							is_dry, st.kv_synced_len, inp.gdn_slot) {
							for dt in mtp_res.draft_tokens {
								if dt >= 0 { mtp_toks << u32(dt) }
							}
						}
					}
				}
				results[orig_i] = scheduler.ForwardVerifyOutput{
					accepted_count: accepted_b, next_token: next_tok
					extra_emitted_tokens: extra_emitted_b, mtp_tokens: mtp_toks, finished: stop_hit
				}
			}
			if df_orig_idx.len > 0 && cfg.draft_mode == 'dflash' && mdl.dflash_ready() {
				max_df_b := if mdl.dflash.cfg.block_size > 1 { mdl.dflash.cfg.block_size - 1 } else { 7 }
				df_cap_b := if cfg.draft_mode == 'dflash' || cfg.draft_tokens >= max_df_b || cfg.draft_tokens <= 0 { max_df_b } else { cfg.draft_tokens }
				if df_res := mdl.propose_dflash2_block(df_roots, df_slots, df_ctx, df_ctx) {
					for bi, oi in df_orig_idx {
						if bi < df_res.tokens.len && df_res.tokens[bi].len > 0 {
							kept_toks, _ := model.causal_confidence_trim(df_res.tokens[bi],
								df_res.probs[bi], df_res.sum_sq[bi], mdl.dflash.confidence_thresh)
							if df_res.tokens[bi].len > kept_toks.len {
								mdl.dflash.trimmed_tokens += u64(df_res.tokens[bi].len - kept_toks.len)
							}
							limit := if df_cap_b > 0 && kept_toks.len > df_cap_b { df_cap_b } else { kept_toks.len }
							mut lane_mtp := []u32{cap: limit}
							for ti := 0; ti < limit; ti++ { lane_mtp << kept_toks[ti] }
							results[oi] = scheduler.ForwardVerifyOutput{ ...results[oi], mtp_tokens: lane_mtp }
						}
					}
				} else {
					eprintln('[engine-synthesis] dflash2 batch proposal failed (bsz=${df_orig_idx.len}): ${err}')
				}
				metrics_ptr.sync_dflash_metrics(&mdl.dflash)
			}
			for orig_i in fallback_orig_idx {
				results[orig_i] = fwd(inputs[orig_i]) or {
					kernel_watchdog.record_faulted_job()
					scheduler.ForwardVerifyOutput{
						finished: true
					}
				}
			}
			return results
		}
		sched.set_forward_batch_fn(fwd_batch)
	}
	mut h_ret := Handler{
		cfg_store:         cfg_store
		pt:                pt
		sched:             sched_ptr
		store:             store_ptr
		disk:              disk_ptr
		tok:               tok_opt
		vocab_strs:        vocab_strs
		vocab_sig:         vocab_sig
		vocab_trie:        vocab_trie
		stop_ids:          stop_ids
		compaction_secret: compaction_secret
		opts:              opts
		scoped_auth:       opts.scoped_auth
		metrics:           metrics_ptr
		fwd_state:         fwd_state
		conn_fds:          map[u64]int{}
		nvml_probe:        nvml_probe
		ecu:               ecu
		expert_heat:       expert_heat
		kernel_watchdog:   kernel_watchdog
		guest_guard:       guest_guard
		namespace_hash:    ns_hash
		recent_reqs:       []RecentRequestEntry{}
		slot_saves:        map[int]string{}
		buf_pool:          buf_pool
		cancel_pipe:       cancel_pipe
		tenant_quotas:     tenant_quotas
		lane_admission:    lane_admission
	}
	// R-3 §7.2 seam — the single scheduler-owner thread is constructed and
	// started ONLY when ESV_SCHED_OWNER arms it. Unset (the spine default and
	// the flip-build default until the go packet signs it off) leaves this
	// handler-driven path byte-for-byte compatible with today's behaviour: no
	// thread is spawned, no scheduler mutation moves off the request thread.
	owner_mode := sched_owner_mode_from_env()
	if owner_mode != .off {
		mut lp := scheduler.new_owner_loop(sched_ptr, owner_mode)
		mut fs_retire := fwd_state
		lp.set_on_retire(fn [mut fs_retire] (retired_id int) {
			fs_retire.mu.@lock()
			fs_retire.jobs.delete(retired_id)
			fs_retire.mu.unlock()
		})
		lp.start()
		h_ret.owner = lp
		h_ret.owner_mode = owner_mode
		println('[engine-synthesis] R-3 scheduler owner loop armed (mode=${owner_mode.mode_str()})')
	}
	return h_ret
}

fn serve_tcp_conn_bounded(mut h Handler, mut conn net.TcpConn, sem chan bool) {
	defer {
		_ = <-sem
	}
	serve_tcp_conn(mut h, mut conn)
}

pub fn start_server_with_opts(mut cfg_store config.ConfigStore, mut pt kv.PageTable, opts ServerOptions) ! {
	cfg := cfg_store.snapshot()
	mut handler := new_handler(mut cfg_store, mut pt, opts)
	mut handler_ptr := &handler
	bind_addr := '${opts.host}:${cfg.port}'
	mut listener := if opts.host == '0.0.0.0' || opts.host == '::' || opts.host == '' {
		net.listen_tcp(.ip6, '[::]:${cfg.port}', dualstack: true) or {
			net.listen_tcp(.ip, '0.0.0.0:${cfg.port}')!
		}
	} else if opts.host.contains(':') {
		net.listen_tcp(.ip6, '[${opts.host}]:${cfg.port}', dualstack: true)!
	} else {
		net.listen_tcp(.ip, bind_addr)!
	}
	defer {
		listener.close() or {}
		if handler_ptr.eg2_engine != unsafe { nil } {
			handler_ptr.eg2_engine.free_gpu()
			handler_ptr.eg2_engine = unsafe { nil }
		}
	}
	listener.set_accept_timeout(net.infinite_timeout)
	conn_sem := chan bool{cap: 512}
	println('[engine-synthesis] HTTP server listening on ${bind_addr} (served=${cfg.served_name}, cache_mode=${opts.cache_mode}, auth=${opts.api_key.len > 0}, chunked_sse=true)')
	for {
		mut conn := listener.accept() or {
			if err.code() == net.err_timed_out_code {
				continue
			}
			eprintln('[engine-synthesis] accept() failed: ${err}')
			time.sleep(5 * time.millisecond)
			continue
		}
		mut admitted := false
		select {
			conn_sem <- true {
				admitted = true
			}
			else {
				admitted = false
			}
		}
		if !admitted {
			conn.write_string('HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: 43\r\nConnection: close\r\n\r\n{"error":"server connection limit reached"}') or {}
			conn.close() or {}
			continue
		}
		spawn serve_tcp_conn_bounded(mut handler_ptr, mut conn, conn_sem)
	}
}

pub fn start_server(mut cfg_store config.ConfigStore, mut pt kv.PageTable) ! {
	start_server_with_opts(mut cfg_store, mut pt, ServerOptions{})!
}
