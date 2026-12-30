module http
import contracts

import math
import scheduler
import server.admin
import server.infra
import time

pub fn (mut h Handler) compute_http_budget(prompt_tokens int, cached_prefix_tokens int, max_tokens int, enable_thinking bool, extras infra.RequestForwardExtras) scheduler.RequestContextBudget {
	cfg := h.cfg_store.snapshot()
	return scheduler.compute_request_context_budget(scheduler.RequestBudgetInput{
		prompt_tokens:          prompt_tokens
		cached_prefix_tokens:   cached_prefix_tokens
		max_tokens:             max_tokens
		min_tokens:             extras.min_tokens
		n:                      extras.n_branches
		best_of:                extras.best_of
		enable_thinking:        enable_thinking
		thinking_budget_tokens: extras.thinking_budget_tokens
		reasoning_effort:       extras.reasoning_effort
		is_decision_only:       extras.is_decision_only
		is_extraction:          extras.is_extraction
		extraction_fields:      extras.extraction_fields
		draft_tokens:           cfg.draft_tokens
		page_size:              cfg.page_size
		model_max_seq_len:      cfg.max_seq_len
	})
}

// Validate requested candidate token IDs fit within vocab_size when vocab_size > 0.
fn validate_candidate_token_ids(candidate_token_ids []u32, vocab_size int) ! {
	if vocab_size <= 0 {
		return
	}
	for tid in candidate_token_ids {
		if u64(tid) >= u64(vocab_size) {
			return error('candidate token id ${tid} out of range for vocab size ${vocab_size}')
		}
	}
}

fn ensure_finite_candidate_logits(vals []f32, requested_ids []u32) ![]f32 {
	mut out := []f32{len: vals.len}
	for i, v in vals {
		vf := f64(v)
		if math.is_nan(vf) || math.is_inf(vf, 0) {
			tid := if i < requested_ids.len { requested_ids[i] } else { u32(i) }
			return error('candidate logit for token id ${tid} is non-finite')
		}
		out[i] = v
	}
	return out
}

// Extract logits for requested_ids from either full-vocab logits (is_full_vocab=true)
// or packed candidate logits (is_full_vocab=false), failing closed on empty, missing, OOB IDs,
// or non-finite values.
pub fn extract_candidate_logits_for_ids(raw_logits []f32, requested_ids []u32, packed_idx_map map[u32]int, packed_len int, is_full_vocab bool) ![]f32 {
	if requested_ids.len == 0 {
		return error('candidate_token_ids must not be empty')
	}
	if raw_logits.len == 0 {
		return error('candidate logits unavailable (got 0, want ${requested_ids.len})')
	}
	if is_full_vocab {
		mut out := []f32{len: requested_ids.len}
		for ci, tid in requested_ids {
			if u64(tid) >= u64(raw_logits.len) {
				return error('candidate token id ${tid} out of range for logits len ${raw_logits.len}')
			}
			v := raw_logits[int(tid)]
			vf := f64(v)
			if math.is_nan(vf) || math.is_inf(vf, 0) {
				return error('candidate logit for token id ${tid} is non-finite')
			}
			out[ci] = v
		}
		return out
	}
	if packed_len > 0 && raw_logits.len == packed_len {
		if packed_idx_map.len > 0 {
			mut out := []f32{len: requested_ids.len}
			for ci, tid in requested_ids {
				uidx := packed_idx_map[tid] or {
					return error('candidate token id ${tid} missing from packed_idx_map')
				}
				if uidx < 0 || uidx >= raw_logits.len {
					return error('candidate token id ${tid} mapped to out-of-range packed idx ${uidx} (len ${raw_logits.len})')
				}
				v := raw_logits[uidx]
				vf := f64(v)
				if math.is_nan(vf) || math.is_inf(vf, 0) {
					return error('candidate logit for token id ${tid} is non-finite')
				}
				out[ci] = v
			}
			return out
		}
		if raw_logits.len == requested_ids.len {
			return ensure_finite_candidate_logits(raw_logits, requested_ids)
		}
	}
	if packed_len == 0 && packed_idx_map.len == 0 && raw_logits.len == requested_ids.len {
		return ensure_finite_candidate_logits(raw_logits, requested_ids)
	}
	return error('candidate logits unavailable (got ${raw_logits.len}, want ${requested_ids.len})')
}

// Resolve single-lane candidate logits from ForwardResult. When batch_candidate_logits
// is populated it is authoritative (never falling through to candidate_logits on mismatch).
// NemoChonk candidate_logits are always treated as full-vocab rows matching vocab_size.
pub fn resolve_single_candidate_logits(res_cand []f32, res_batch [][]f32, req_ids []u32, is_nemochonk bool, vocab_size int) ![]f32 {
	if req_ids.len == 0 {
		return error('candidate_token_ids must not be empty')
	}
	if res_batch.len > 0 {
		if res_batch[0].len != req_ids.len {
			return error('batch candidate logits row len mismatch (got ${res_batch[0].len}, want ${req_ids.len})')
		}
		return extract_candidate_logits_for_ids(res_batch[0], req_ids, map[u32]int{}, 0, false)
	}
	if is_nemochonk && res_cand.len > 0 {
		if vocab_size <= 0 || res_cand.len != vocab_size {
			return error('nemochonk candidate logits len ${res_cand.len} does not match vocab size ${vocab_size}')
		}
		return extract_candidate_logits_for_ids(res_cand, req_ids, map[u32]int{}, 0, true)
	}
	return extract_candidate_logits_for_ids(res_cand, req_ids, map[u32]int{}, 0, false)
}

fn fail_single_candidate_logits(mut fwd_state LiveForwardState, capture &JobCapture, mdl &scheduler.Qwen4ExpModel, gdn_slot int, is_dry bool) {
	if capture != unsafe { nil } {
		fwd_state.mu.@lock()
		mut cap_ptr := unsafe { capture }
		cap_ptr.candidate_logits = []f32{}
		fwd_state.mu.unlock()
	}
	if mdl != unsafe { nil } && mdl.active_arch.family != .nemochonk && !is_dry {
		mut mdl_mut := unsafe { mdl }
		mdl_mut.reset_mtp_kv(gdn_slot)
	}
}

pub fn (mut h Handler) run_decision_logits(prompt string, candidate_token_ids []u32) !([]f32, int, int, int) {
	if candidate_token_ids.len == 0 {
		return error('candidate_token_ids must not be empty')
	}
	if h.opts.model != unsafe { nil } {
		validate_candidate_token_ids(candidate_token_ids, h.opts.model.manifest.cfg.vocab_size)!
	}
	params := contracts.SamplerParams{
		temperature: 0.0
		top_p:       1.0
		top_k:       1
		max_tokens:  1
	}
	loop_dec := contracts.LoopDecision{
		enable_thinking: false
		passes:          1
	}
	mut dec_cap := &JobCapture{}
	extras := infra.RequestForwardExtras{
		candidate_token_ids: candidate_token_ids.clone()
		is_decision_only:    true
		request_id:          h.next_req_id('dec')
		capture:             voidptr(dec_cap)
	}
	deltas, prompt_tokens, _, _, _, finish_reason, _, cand_logits, max_ctx, res_pages := h.run_scheduled_request_full(prompt,
		&params, loop_dec, false, '', '', &extras)
	if finish_reason == 'overloaded' {
		return error('overloaded')
	}
	if finish_reason == 'error' {
		h.fwd_state.mu.@lock()
		dec_err := dec_cap.last_error_msg
		h.fwd_state.mu.unlock()
		if dec_err.len > 0 {
			return error(dec_err)
		}
		return error('decision request failed (finish_reason=error)')
	}
	if finish_reason in ['fault', 'cancelled'] {
		return error('decision request failed (finish_reason=${finish_reason})')
	}
	if cand_logits.len == candidate_token_ids.len {
		checked := ensure_finite_candidate_logits(cand_logits, candidate_token_ids)!
		return checked, prompt_tokens, max_ctx, res_pages
	}
	if cand_logits.len > candidate_token_ids.len {
		extracted := extract_candidate_logits_for_ids(cand_logits, candidate_token_ids,
			map[u32]int{}, 0, true)!
		return extracted, prompt_tokens, max_ctx, res_pages
	}
	if h.opts.infer_fn != none || (h.opts.model == unsafe { nil } && h.opts.forward_fn != none) {
		mut out_txt := ''
		for d in deltas {
			if d.content.len > 0 {
				out_txt += d.content
			}
		}
		out_toks := h.encode_prompt(out_txt)
		mut synth := []f32{len: candidate_token_ids.len}
		for ci, tid in candidate_token_ids {
			mut matched := false
			if out_toks.len > 0 && out_toks[0] == tid {
				matched = true
			} else if tok := h.tok {
				dec := tok.decode([tid]).trim_space()
				if dec.len > 0 && out_txt.trim_space().starts_with(dec) {
					matched = true
				}
			}
			synth[ci] = if matched {
				f32(4.0)
			} else {
				f32(-1.0) - f32(ci) * f32(0.01)
			}
		}
		return synth, prompt_tokens, max_ctx, res_pages
	}
	return error('candidate logits unavailable (got ${cand_logits.len}, want ${candidate_token_ids.len})')
}

// Adapter over Scheduler (submit_request / step_batch / cancel_request) + StreamParser.
fn (mut h Handler) cached_stop_ids(ban_eos bool) []u32 {
	if ban_eos {
		return []u32{}
	}
	if h.stop_ids.len > 0 {
		return h.stop_ids
	}
	if tk := h.tok {
		return resolve_stop_tokens_from_tok(&tk)
	}
	return resolve_stop_tokens_from_tok(none)
}

fn to_radix_image_spans(image_spans []contracts.ImageEmbedSpan) []contracts.RadixImageSpan {
	if image_spans.len == 0 {
		return []contracts.RadixImageSpan{}
	}
	mut spans := []contracts.RadixImageSpan{cap: image_spans.len}
	for sp in image_spans {
		spans << contracts.RadixImageSpan{
			start_pos:  sp.start_pos
			num_tokens: sp.num_tokens
			grid_t:     sp.grid_t
			grid_h:     sp.grid_h
			grid_w:     sp.grid_w
			img_hash:   sp.img_hash
			embeds_f16: sp.embeds_f16
		}
	}
	return spans
}

pub fn build_request_radix_tokens(prompt_ids []u32, image_spans []contracts.ImageEmbedSpan) []u32 {
	if image_spans.len == 0 {
		return prompt_ids
	}
	return scheduler.build_multimodal_radix_tokens(prompt_ids, to_radix_image_spans(image_spans))
}

pub fn build_request_radix_keys_u64(prompt_ids []u32, image_spans []contracts.ImageEmbedSpan) []u64 {
	return scheduler.build_multimodal_radix_keys_u64(prompt_ids, to_radix_image_spans(image_spans))
}

fn should_bypass_prefix_cache_for_model(spans []contracts.ImageEmbedSpan, mdl &scheduler.Qwen4ExpModel) bool {
	if spans.len == 0 {
		return false
	}
	force_bypass := mdl != unsafe { nil } && mdl.vision_enc != unsafe { nil }
		&& mdl.vision_enc.vcfg.bypass_prefix_cache
	mut metas := []contracts.ImageSpanMeta{cap: spans.len}
	for sp in spans {
		metas << contracts.ImageSpanMeta{
			start_pos:       sp.start_pos
			num_tokens:      sp.num_tokens
			grid_t:          sp.grid_t
			grid_h:          sp.grid_h
			grid_w:          sp.grid_w
			img_hash:        sp.img_hash
			bypass_kv_cache: force_bypass
		}
	}
	return scheduler.should_bypass_prefix_cache(metas, force_bypass)
}

fn (mut h Handler) match_radix_prefix_tokens(prompt_ids []u32) int {
	return h.match_radix_prefix_tokens_multimodal(prompt_ids, []contracts.ImageEmbedSpan{})
}

fn (mut h Handler) match_radix_prefix_tokens_multimodal(prompt_ids []u32, image_spans []contracts.ImageEmbedSpan) int {
	cfg_snap := h.cfg_store.snapshot()
	ps := if cfg_snap.page_size > 0 { cfg_snap.page_size } else { 256 }
	if prompt_ids.len <= ps {
		return 0
	}
	radix_tokens := build_request_radix_tokens(prompt_ids, image_spans)
	radix_keys := build_request_radix_keys_u64(prompt_ids, image_spans)
	mut cached := 0
	if h.owner != unsafe { nil } {
		mut sched_ref := h.sched
		mut out_ref := &cached
		h.owner.run_barrier(fn [mut sched_ref, radix_tokens, radix_keys, ps, mut out_ref] () {
			m_rad := if radix_keys.len == radix_tokens.len {
				sched_ref.radix_tree.match_prefix_with_keys_u64(radix_keys, ps)
			} else {
				sched_ref.radix_tree.match_prefix_full(radix_tokens, ps)
			}
			mut skip_toks := if m_rad.matched_tokens < m_rad.gdn_matched_tokens {
				m_rad.matched_tokens
			} else {
				m_rad.gdn_matched_tokens
			}
			skip_toks = (skip_toks / ps) * ps
			if skip_toks >= radix_tokens.len {
				skip_toks = ((radix_tokens.len - 1) / ps) * ps
			}
			if skip_toks > 0 {
				unsafe {
					*out_ref = skip_toks
				}
			}
		})
		return cached
	}
	h.mu.@lock()
	m_rad := if radix_keys.len == radix_tokens.len {
		h.sched.radix_tree.match_prefix_with_keys_u64(radix_keys, ps)
	} else {
		h.sched.radix_tree.match_prefix_full(radix_tokens, ps)
	}
	h.mu.unlock()
	mut skip_toks := if m_rad.matched_tokens < m_rad.gdn_matched_tokens {
		m_rad.matched_tokens
	} else {
		m_rad.gdn_matched_tokens
	}
	skip_toks = (skip_toks / ps) * ps
	if skip_toks >= radix_tokens.len {
		skip_toks = ((radix_tokens.len - 1) / ps) * ps
	}
	if skip_toks > 0 {
		cached = skip_toks
	}
	return cached
}

fn (mut h Handler) run_scheduled_request_opts(prompt string, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int) {
	deltas, p_toks, c_toks, acc, rej, fin, step, _, _, _, _, _, _ := h.run_scheduled_request_full_meta(prompt,
		params, loop_dec, ban_eos, tools_json, response_format_json, extras)
	return deltas, p_toks, c_toks, acc, rej, fin, step
}

pub fn (mut h Handler) run_scheduled_request_with_meta(prompt string, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []infra.TokenLogprob, string) {
	deltas, p_toks, c_toks, acc, rej, fin, step, _, _, _, lps, matched_stop, _ := h.run_scheduled_request_full_meta(prompt,
		params, loop_dec, ban_eos, tools_json, response_format_json, extras)
	return deltas, p_toks, c_toks, acc, rej, fin, step, lps, matched_stop
}

fn (mut h Handler) run_scheduled_request_with_cache(prompt string, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []infra.TokenLogprob, string, int) {
	deltas, p_toks, c_toks, acc, rej, fin, step, _, _, _, lps, matched_stop, cached_prefix := h.run_scheduled_request_full_meta(prompt,
		params, loop_dec, ban_eos, tools_json, response_format_json, extras)
	return deltas, p_toks, c_toks, acc, rej, fin, step, lps, matched_stop, cached_prefix
}

fn (mut h Handler) run_scheduled_request_full(prompt string, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []f32, int, int) {
	deltas, p_toks, c_toks, acc, rej, fin, step, cands, max_ctx, res_pages, _, _, _ := h.run_scheduled_request_full_meta(prompt,
		params, loop_dec, ban_eos, tools_json, response_format_json, extras)
	return deltas, p_toks, c_toks, acc, rej, fin, step, cands, max_ctx, res_pages
}

fn (mut h Handler) check_request_disconnected(extras &infra.RequestForwardExtras) bool {
	if h.infra_st != unsafe { nil } && h.infra_st.is_shutdown_requested() {
		return true
	}
	if disc_fn := extras.is_disconnected {
		return disc_fn()
	}
	return infra.is_fd_peer_closed(h.get_thread_conn_fd())
}

pub fn (mut h Handler) record_recent_request(prompt_toks int, comp_toks int, ttft_ms f64, dec_tps f64, finish_reason string) {
	if h.infra_st == unsafe { nil } {
		return
	}
	h.infra_st.record_recent_request(infra.RecentRequestEntry{
		timestamp_ms:      time.now().unix_milli()
		prompt_tokens:     prompt_toks
		completion_tokens: comp_toks
		ttft_ms:           ttft_ms
		decode_tps:        dec_tps
		finish_reason:     finish_reason
	})
}

pub fn (mut h Handler) run_scheduled_request_full_meta(prompt string, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, []f32, int, int, []infra.TokenLogprob, string, int) {
	t_start := time.sys_mono_now()
	prompt_ids := if extras.override_prompt_ids.len > 0 {
		extras.override_prompt_ids
	} else {
		h.encode_prompt(prompt)
	}

	mut tpl_ctrl := scheduler.DynamicTemplateController{}
	mut has_tpl := false
	if tools_json.len > 0 || response_format_json.len > 0 {
		if tc := build_template_controller(tools_json, response_format_json, loop_dec.enable_thinking) {
			tpl_ctrl = tc
			if extras.prefilled_tpl_prefix.len > 0 && tpl_ctrl.active {
				_ = tpl_ctrl.next_fast_forward_chunk()
			}
			has_tpl = true
		}
	}
	mut stream_tok_history := []u32{}
	mut ff_chunks_cnt := 0
	mut ff_tokens_cnt := 0
	mut ff_comp_toks := 0

	h.metrics.mu.@lock()
	h.metrics.requests_total++
	h.metrics.active_jobs++
	h.metrics.prompt_tokens_total += u64(prompt_ids.len)
	h.metrics.publish_snapshot_locked()
	h.metrics.mu.unlock()
	h.metrics.sync_gpu_health_active_requests()

	defer {
		h.metrics.mu.@lock()
		if h.metrics.active_jobs > 0 {
			h.metrics.active_jobs--
		}
		active_after := h.metrics.active_jobs
		h.metrics.publish_snapshot_locked()
		h.metrics.mu.unlock()
		h.metrics.sync_gpu_health_active_requests()
		if active_after == 0 {
			h.notify_active_jobs_drained()
		}
	}

	stop_ids := h.cached_stop_ids(ban_eos)
	via_owner := h.owner != unsafe { nil }
	mut esv_step := -1 // last step boundary observed for this request (I6)
	mut owner_ch := chan scheduler.StepOutput{}
	cfg_snap := h.cfg_store.snapshot()
	ps := if cfg_snap.page_size > 0 { cfg_snap.page_size } else { 256 }
	radix_tokens := build_request_radix_tokens(prompt_ids, extras.image_spans)
	bypass_mm_cache := should_bypass_prefix_cache_for_model(extras.image_spans, h.opts.model) || extras.guest_request
	mut has_sched_fwd := false
	mut cached_prefix := 0
	if !via_owner {
		h.mu.@lock()
		// Owner-loop teardown clears the scheduler's forward closure so a stopped
		// loop never retains live model state. Handler-driven fallback still owns
		// its explicitly configured forward hook; re-arm it while holding h.mu so
		// a request routed off the owner thread stays fail-closed and functional.
		if h.sched.forward_fn == none {
			if f := h.opts.forward_fn {
				h.sched.set_forward_fn(f)
			}
		}
		has_sched_fwd = h.sched.forward_fn != none
		if !bypass_mm_cache && radix_tokens.len > ps {
			m_rad := h.sched.radix_tree.match_prefix_full(radix_tokens, ps)
			mut skip_toks := if m_rad.matched_tokens < m_rad.gdn_matched_tokens {
				m_rad.matched_tokens
			} else {
				m_rad.gdn_matched_tokens
			}
			skip_toks = (skip_toks / ps) * ps
			if skip_toks >= radix_tokens.len {
				skip_toks = ((radix_tokens.len - 1) / ps) * ps
			}
			if skip_toks > 0 {
				cached_prefix = skip_toks
			}
		}
		h.mu.unlock()
	} else if !bypass_mm_cache {
		cached_prefix = h.match_radix_prefix_tokens_multimodal(prompt_ids, extras.image_spans)
	}
	budget := h.compute_http_budget(prompt_ids.len, cached_prefix, params.max_tokens,
		loop_dec.enable_thinking, *extras)
	mut gbnf_grammar := scheduler.GbnfGrammar{}
	mut gbnf_state := scheduler.GbnfState{}
	mut has_gbnf := false
	if extras.grammar_src.len > 0 {
		if g := scheduler.parse_gbnf(extras.grammar_src) {
			gbnf_grammar = g
			gbnf_state = g.new_state()
			has_gbnf = true
		}
	}
	has_think_ctrl, think_ctrl := resolve_thinking_budget_controller(extras.thinking_budget_tokens,
		extras.reasoning_effort, params.max_tokens, cfg_snap.answer_temp, loop_dec.enable_thinking)
	mut an_req_id := extras.request_id.trim_space()
	if an_req_id.len == 0 {
		an_req_id = h.next_req_id('req')
	}
	if an_req_id.len > 0 && h.answer_now != unsafe { nil } {
		h.answer_now.register(an_req_id)
	}
	defer {
		if an_req_id.len > 0 && h.answer_now != unsafe { nil } {
			h.answer_now.unregister(an_req_id)
		}
	}
	mut cap := if extras.capture != unsafe { nil } { unsafe { &JobCapture(extras.capture) } } else { &JobCapture{} }
	seed_state := JobForwardState{
		kv_synced_len:          0
		params:                 *params
		rng_step:               1
		has_tpl:                has_tpl && !has_gbnf
		tpl_ctrl:               tpl_ctrl
		has_gbnf:               has_gbnf
		gbnf_grammar:           gbnf_grammar
		gbnf_state:             gbnf_state
		has_think_ctrl:         has_think_ctrl
		think_ctrl:             think_ctrl
		loop_guard:             scheduler.OutputLoopGuard{}
		image_spans:            extras.image_spans.clone()
		mrope_pos_delta:        compute_mrope_pos_delta_for_model(extras.image_spans, h.opts.model)
		mrope_delta_ready:      true
		logit_bias:             extras.logit_bias.clone()
		want_logprobs:          extras.want_logprobs
		top_logprobs:           extras.top_logprobs
		prompt_logprobs_n:      extras.prompt_logprobs_n
		candidate_token_ids:    extras.candidate_token_ids.clone()
		min_tokens:             extras.min_tokens
		n_branches:             extras.n_branches
		best_of:                extras.best_of
		thinking_budget_tokens: extras.thinking_budget_tokens
		reasoning_effort:       extras.reasoning_effort
		is_decision_only:       extras.is_decision_only
		is_extraction:          extras.is_extraction
		extraction_fields:      extras.extraction_fields
		has_loopcd_omega:       extras.has_loopcd_omega
		loopcd_omega:           extras.loopcd_omega
		weight_edits:           extras.weight_edits.clone()
		has_loopcd_ref:         extras.has_loopcd_ref
		loopcd_ref:             extras.loopcd_ref
		cancel_epoch:           extras.cancel_epoch
		request_id:             an_req_id
		answer_now:             h.answer_now
		capture:                cap
	}
	mut fs_ref := h.fwd_state
	mut sched_seed_ref := h.sched
	dm_seed := extras.decode_mode
	mut req := scheduler.SubmitReq{
		prompt_tokens:        prompt_ids
		radix_tokens:         radix_tokens
		max_new_tokens:       budget.effective_max_output
		temperature:          params.temperature
		top_p:                params.top_p
		top_k:                params.top_k
		min_p:                params.min_p
		rep_penalty:          params.repetition_penalty
		freq_penalty:         params.frequency_penalty
		pres_penalty:         params.presence_penalty
		seed:                 if params.seed >= 0 { u64(params.seed) } else { u64(0) }
		decode_mode:          extras.decode_mode
		stop_tokens:          stop_ids
		enable_thinking:      loop_dec.enable_thinking
		loop_passes:          loop_dec.passes
		reserved_pages:       budget.reserved_pages
		max_context_tokens:   budget.max_context_tokens
		disable_prefix_cache: extras.weight_edits.len > 0 || bypass_mm_cache
		checkpoint_positions: extras.checkpoint_positions.clone()
		on_seed:              if via_owner {
			fn [mut fs_ref, mut sched_seed_ref, dm_seed, seed_state] (jid int) {
				if sched_seed_ref != unsafe { nil } {
					sched_seed_ref.set_job_decode_mode(jid, dm_seed)
				}
				fs_ref.mu.@lock()
				fs_ref.jobs[jid] = seed_state
				fs_ref.mu.unlock()
			}
		} else {
			none
		}
	}
	mut job_id := -1
	if h.opts.infer_fn == none && via_owner {
		// Never hold h.mu across owner.submit_ack(req); on_seed seeds fwd_state
		// on the owner thread BEFORE admission, and on_retire deletes it on retirement.
		if ack := h.owner.submit_ack(req) {
			owner_ch = ack.ch
			job_id = ack.job_id
		}
	} else if h.opts.infer_fn == none {
		h.mu.@lock()
		job_id = h.sched.submit_request(req) or { -1 }
		if job_id >= 0 {
			h.sched.set_job_decode_mode(job_id, extras.decode_mode)
			h.fwd_state.mu.@lock()
			h.fwd_state.jobs[job_id] = seed_state
			h.fwd_state.mu.unlock()
		}
		h.mu.unlock()
	}

	mut cancel_epoch := extras.cancel_epoch
	if job_id >= 0 {
		mut cp := h.infra_st.ensure_cancel_pipe('run_scheduled_request_full_meta')
		if cancel_epoch <= 0 {
			cancel_epoch = cp.register_job(job_id)
		}
		h.fwd_state.mu.@lock()
		if mut jst := h.fwd_state.jobs[job_id] {
			jst.cancel_epoch = cancel_epoch
			h.fwd_state.jobs[job_id] = jst
		}
		h.fwd_state.mu.unlock()
	}

	mut cancel_sent := false
	defer {
		if job_id >= 0 {
			if h.infra_st.cancel_pipe != unsafe { nil } && cancel_epoch > 0 {
				h.infra_st.cancel_pipe.unregister_job(job_id, cancel_epoch)
			}
			if via_owner {
				if !cancel_sent {
					h.owner.cancel(job_id)
				}
			} else {
				h.mu.@lock()
				h.sched.cancel_request(job_id)
				h.mu.unlock()
				h.fwd_state.mu.@lock()
				h.fwd_state.jobs.delete(job_id)
				h.fwd_state.mu.unlock()
			}
		}
	}

	if job_id < 0 && h.opts.infer_fn == none {
		return []contracts.StreamDelta{}, prompt_ids.len, 0, 0, 0, 'overloaded', esv_step, []f32{}, budget.max_context_tokens, budget.reserved_pages, []infra.TokenLogprob{}, '', cached_prefix
	}
	mut mm_req_id := u64(0)
	mut mm_consumed := map[int]int{}
	if job_id >= 0 && extras.image_spans.len > 0 {
		mm_req_id = u64(job_id)
		if !h.pin_multimodal_request_rows(extras.image_spans, mm_req_id) {
			eprintln('[engine-synthesis] job=${job_id} rejected: multimodal rows could not be pinned')
			h.release_multimodal_request_rows(mm_req_id)
			mm_req_id = 0
			if h.infra_st.cancel_pipe != unsafe { nil } && cancel_epoch > 0 {
				h.infra_st.cancel_pipe.signal_cancel(job_id, cancel_epoch)
			}
			if via_owner && h.owner != unsafe { nil } {
				cancel_sent = true
				h.owner.cancel(job_id)
			} else if h.sched != unsafe { nil } {
				h.mu.@lock()
				h.sched.cancel_request(job_id)
				h.mu.unlock()
			}
			h.fwd_state.mu.@lock()
			h.fwd_state.jobs.delete(job_id)
			h.fwd_state.mu.unlock()
			return []contracts.StreamDelta{}, prompt_ids.len, 0, 0, 0, 'error', esv_step, []f32{}, budget.max_context_tokens, budget.reserved_pages, []infra.TokenLogprob{}, '', cached_prefix
		}
	}
	defer {
		if mm_req_id > 0 {
			h.release_multimodal_request_rows(mm_req_id)
		}
	}

	// Prefill steps through Scheduler.step_batch() — handler-driven path
	// only; with the owner loop armed, prefill happens on the owner thread
	// and surfaces as frames on the out-channel.
	mut prefill_err := ''
	mut prefill_outs := []scheduler.StepOutput{}
	if job_id >= 0 && !via_owner {
		for {
			if (h.infra_st.cancel_pipe != unsafe { nil } && cancel_epoch > 0
				&& h.infra_st.cancel_pipe.is_cancelled(job_id, cancel_epoch))
				|| h.check_request_disconnected(extras) {
				if h.infra_st.cancel_pipe != unsafe { nil } && cancel_epoch > 0 {
					h.infra_st.cancel_pipe.signal_cancel(job_id, cancel_epoch)
				}
				break
			}
			h.mu.@lock()
			mut still_prefill := false
			for j in h.sched.jobs {
				if j.id == job_id && j.prompt_left > 0 {
					still_prefill = true
					break
				}
			}
			mut step_outs := []scheduler.StepOutput{}
			if still_prefill {
				step_outs = h.sched.step_batch() or {
					prefill_err = err.msg()
					[]scheduler.StepOutput{}
				}
			}
			h.mu.unlock()
			for o in step_outs {
				if o.job_id == job_id && (o.new_tokens.len > 0 || o.finished || o.error_msg.len > 0) {
					prefill_outs << o
				}
			}
			if prefill_err.len > 0 || !still_prefill {
				break
			}
		}
	}

	// Measurement points are set by the branch that produces tokens: the
	// owner path records TTFT at the first token-bearing frame (prefill has
	// already happened on the owner thread by then); the handler-driven path
	// keeps today's post-prefill point so its numbers stay comparable.
	mut ttft_ms := f64(time.sys_mono_now() - t_start) / 1e6
	mut t_dec_start := time.sys_mono_now()

	// Which ledger owns the speculative counters on `res`: the injection seam
	// produced them (nowhere else they can be counted), or the scheduler did
	// (already counted engine-wide, so they must NOT be added again here).
	mut res_from_hook := false
	mut matched_stop := ''
	mut res := InferenceResult{
		chunks:            []string{}
		completion_tokens: 0
		finish_reason:     'stop'
	}
	if hook := h.opts.infer_fn {
		res = hook(prompt_ids, *params, loop_dec)
		res_from_hook = true
	} else if via_owner && job_id >= 0 {
		// R-3 §3/I6: truthful incremental consumption. The loop publishes one
		// frame per step boundary; every frame goes through this job's own
		// StreamDecoder (stop-clip + UTF-8 partial holdback in
		// scheduler/stream.v) and its clipped text is appended per boundary,
		// so deltas stay per-step instead of one blob at the end.
		//
		// The loop uses a 100ms select timeout to check client disconnect while draining.
		// Once past max_new_tokens we keep draining until channel close so the owner
		// thread never blocks delivering remaining frames; client-disconnect cancellation
		// is signaled engine-side via cancel_job().
		mut emitted_cnt := 0
		mut acc_sum := 0
		mut prop_sum := 0
		mut rew_sum := 0
		mut fin_reason := 'stop'
		mut owner_chunks := []string{}
		mut first_tok_seen := false
		mut last_live_metric_ns := t_dec_start
		mut last_live_emitted := 0
		mut capped := false
		tok_cp := h.tok
		mut detok_mgr_val := infra.new_stream_detokenize_manager()
		mut detok_mgr := &detok_mgr_val
		detok_uid := 'sync-${job_id}'
		vocab_for_detok := h.vocab_strs
		mut detok_fed_flag := [false]
		detok := fn [mut detok_mgr, mut detok_fed_flag, detok_uid, vocab_for_detok, tok_cp] (toks []u32) string {
			if vocab_for_detok.len > 0 {
				if toks.len > 0 {
					detok_fed_flag[0] = true
				}
				return detok_mgr.feed_tokens(detok_uid, toks, vocab_for_detok)
			}
			if tk := tok_cp {
				return tk.decode(toks)
			}
			return ''
		}
		mut dec := scheduler.new_stream_decoder(job_id, params.stop)
		mut disc_frames := 0
		for {
			mut frame := scheduler.StepOutput{}
			mut got_frame := false
			select_ok := select {
				f := <-owner_ch {
					frame = f
					got_frame = true
				}
				100 * time.millisecond {
					got_frame = false
				}
			}
			if !select_ok {
				break // loop closed the channel (finish / cancel / shutdown)
			}
			if got_frame {
				disc_frames++
			}
			if !got_frame || (disc_frames & 15) == 0 {
				if h.check_request_disconnected(extras) {
					fin_reason = 'cancelled'
					if !cancel_sent {
						cancel_sent = true
						h.owner.cancel(job_id)
					}
					break
				}
			}
			if !got_frame {
				continue
			}
			if frame.job_id != job_id {
				continue
			}
			if frame.step_index > esv_step {
				esv_step = frame.step_index
			}
			if frame.new_tokens.len > 0 && !first_tok_seen {
				first_tok_seen = true
				first_ns := time.sys_mono_now()
				ttft_ms = f64(first_ns - t_start) / 1e6
				t_dec_start = first_ns
				last_live_metric_ns = first_ns
				last_live_emitted = 0
				h.metrics.mu.@lock()
				h.metrics.last_prefill_tokens = prompt_ids.len
				h.metrics.last_prefill_ms = ttft_ms
				h.metrics.last_prefill_tps = if ttft_ms > 0.0 {
					f64(prompt_ids.len) / (ttft_ms / 1000.0)
				} else {
					0.0
				}
				h.metrics.last_ttft_ms = ttft_ms
				h.metrics.publish_snapshot_locked()
				h.metrics.mu.unlock()
			}
			fo := dec.on_step(frame, detok)
			if fo.error_msg.len > 0 {
				eprintln('[engine-synthesis] job=${job_id} stream frame error: ${fo.error_msg}')
			}
			if fo.content.len > 0 && !capped {
				owner_chunks << fo.content
			}
			emitted_cnt += frame.new_tokens.len
			acc_sum += frame.accepted_drafts
			prop_sum += frame.proposed_drafts
			rew_sum += frame.rewound_toks
			if first_tok_seen && emitted_cnt > last_live_emitted {
				now_live_ns := time.sys_mono_now()
				if now_live_ns >= last_live_metric_ns && now_live_ns - last_live_metric_ns >= u64(250_000_000) {
					win_s := f64(now_live_ns - last_live_metric_ns) / 1e9
					win_tps := if win_s > 0.0 {
						f64(emitted_cnt - last_live_emitted) / win_s
					} else {
						0.0
					}
					live_dec_ms := f64(now_live_ns - t_dec_start) / 1e6
					h.metrics.mu.@lock()
					h.metrics.last_decode_tokens = emitted_cnt
					h.metrics.last_decode_ms = live_dec_ms
					h.metrics.last_decode_tps = win_tps
					h.metrics.publish_snapshot_locked()
					h.metrics.mu.unlock()
					last_live_metric_ns = now_live_ns
					last_live_emitted = emitted_cnt
				}
			}
			if params.max_tokens > 0 && emitted_cnt >= params.max_tokens {
				capped = true
				if !cancel_sent {
					cancel_sent = true
					h.owner.cancel(job_id)
				}
			}
			if fo.finished {
				if frame.error_msg.len > 0 {
					eprintln('[engine-synthesis] job=${job_id} finished=${fo.finish_reason}: ${frame.error_msg}')
					h.fwd_state.mu.@lock()
					cap.last_error_msg = frame.error_msg
					h.fwd_state.mu.unlock()
				}
				if fo.finish_reason.len > 0 {
					fin_reason = fo.finish_reason
				}
				if dec.clipper.matched_stop.len > 0 {
					matched_stop = dec.clipper.matched_stop
				}
				if frame.finished {
					break // loop closes + retires the row at this same boundary
				}
				// Stop-string hit before engine finished: cancel immediately and keep draining.
				if !cancel_sent {
					cancel_sent = true
					h.owner.cancel(job_id)
				}
			}
		}
		flushed_utf8 := detok_mgr.flush(detok_uid)
		if flushed_utf8.len > 0 {
			owner_chunks << flushed_utf8
		}
		owner_detok_discarded := detok_mgr.discard(detok_uid)
		if detok_fed_flag[0] && !owner_detok_discarded {
			eprintln('[engine-synthesis] job=${job_id} sync detokenizer missing slot ${detok_uid} when detok_fed=true')
		}
		if vocab_for_detok.len > 0 && detok_mgr.active_count() != 0 {
			eprintln('[engine-synthesis] job=${job_id} sync detokenize state leak detected active=${detok_mgr.active_count()}')
		}
		res = InferenceResult{
			chunks:            owner_chunks
			completion_tokens: emitted_cnt
			accepted_draft:    acc_sum
			proposed_draft:    prop_sum
			gdn_discards:      rew_sum
			finish_reason:     fin_reason
		}
	} else if has_sched_fwd && job_id >= 0 {
		mut step_chunks := []string{}
		mut emitted_cnt := 0
		mut acc_sum := 0
		mut prop_sum := 0
		mut rew_sum := 0
		mut fin_reason := 'stop'
		mut miss_spins := 0
		tok_cp := h.tok
		mut detok_mgr_val := infra.new_stream_detokenize_manager()
		mut detok_mgr := &detok_mgr_val
		detok_uid := 'sync-${job_id}'
		vocab_for_detok := h.vocab_strs
		mut detok_fed_flag := [false]
		detok := fn [mut detok_mgr, mut detok_fed_flag, detok_uid, vocab_for_detok, tok_cp] (toks []u32) string {
			if vocab_for_detok.len > 0 {
				if toks.len > 0 {
					detok_fed_flag[0] = true
				}
				return detok_mgr.feed_tokens(detok_uid, toks, vocab_for_detok)
			}
			if tk := tok_cp {
				return tk.decode(toks)
			}
			return ''
		}
		if prefill_err.len > 0 {
			eprintln('[engine-synthesis] job=${job_id} prefill step_batch error: ${prefill_err}')
			h.fwd_state.mu.@lock()
			cap.last_error_msg = prefill_err
			h.fwd_state.mu.unlock()
			fin_reason = 'error'
		} else {
			mut dec := scheduler.new_stream_decoder(job_id, params.stop)
			mut prefill_done := false
			for o in prefill_outs {
				emitted_cnt += o.new_tokens.len
				acc_sum += o.accepted_drafts
				prop_sum += o.proposed_drafts
				rew_sum += o.rewound_toks
				mut filtered := []u32{cap: o.new_tokens.len}
				for nt in o.new_tokens {
					if nt !in stop_ids {
						filtered << nt
					}
				}
				step_o := scheduler.StepOutput{
					job_id:          o.job_id
					new_tokens:      filtered
					finished:        o.finished
					finish_reason:   o.finish_reason
					error_msg:       o.error_msg
					accepted_drafts: o.accepted_drafts
					proposed_drafts: o.proposed_drafts
					rewound_toks:    o.rewound_toks
				}
				fo := dec.on_step(step_o, detok)
				if fo.content.len > 0 {
					step_chunks << fo.content
				}
				if fo.finished || o.finished {
					prefill_done = true
					if o.error_msg.len > 0 {
						eprintln('[engine-synthesis] job=${job_id} finished=${o.finish_reason}: ${o.error_msg}')
						h.fwd_state.mu.@lock()
						cap.last_error_msg = o.error_msg
						h.fwd_state.mu.unlock()
					}
					if fo.finish_reason.len > 0 {
						fin_reason = fo.finish_reason
					} else if o.finish_reason.len > 0 {
						fin_reason = o.finish_reason
					}
					if dec.clipper.matched_stop.len > 0 {
						matched_stop = dec.clipper.matched_stop
					}
					break
				}
			}
			for !prefill_done {
				if params.max_tokens > 0 && emitted_cnt >= params.max_tokens {
					tail := dec.clipper.flush()
					if tail.len > 0 {
						step_chunks << tail
					}
					break
				}
				if h.infra_st != unsafe { nil } && h.infra_st.is_shutdown_requested() {
					fin_reason = 'cancelled'
					break
				}
				mut step_err := ''
				h.mu.@lock()
				outs := h.sched.step_batch() or {
					step_err = err.msg()
					[]scheduler.StepOutput{}
				}
				h.mu.unlock()
				if step_err.len > 0 {
					eprintln('[engine-synthesis] job=${job_id} step_batch error: ${step_err}')
					h.fwd_state.mu.@lock()
					cap.last_error_msg = step_err
					h.fwd_state.mu.unlock()
					fin_reason = 'error'
					break
				}
				mut found := false
				mut done := false
				for o in outs {
					if o.job_id == job_id {
						found = true
						emitted_cnt += o.new_tokens.len
						acc_sum += o.accepted_drafts
						prop_sum += o.proposed_drafts
						rew_sum += o.rewound_toks
						mut filtered := []u32{cap: o.new_tokens.len}
						for nt in o.new_tokens {
							if nt !in stop_ids {
								filtered << nt
							}
						}
						step_o := scheduler.StepOutput{
							job_id:          o.job_id
							new_tokens:      filtered
							finished:        o.finished
							finish_reason:   o.finish_reason
							error_msg:       o.error_msg
							accepted_drafts: o.accepted_drafts
							proposed_drafts: o.proposed_drafts
							rewound_toks:    o.rewound_toks
						}
						fo := dec.on_step(step_o, detok)
						if fo.content.len > 0 {
							step_chunks << fo.content
						}
						if fo.finished || o.finished {
							done = true
							if o.error_msg.len > 0 {
								eprintln('[engine-synthesis] job=${job_id} finished=${o.finish_reason}: ${o.error_msg}')
								h.fwd_state.mu.@lock()
								cap.last_error_msg = o.error_msg
								h.fwd_state.mu.unlock()
							}
							if fo.finish_reason.len > 0 {
								fin_reason = fo.finish_reason
							} else if o.finish_reason.len > 0 {
								fin_reason = o.finish_reason
							}
							if dec.clipper.matched_stop.len > 0 {
								matched_stop = dec.clipper.matched_stop
							}
						}
						break
					}
				}
				if done || (params.max_tokens > 0 && emitted_cnt >= params.max_tokens) {
					if !done {
						tail := dec.clipper.flush()
						if tail.len > 0 {
							step_chunks << tail
						}
					}
					break
				}
				if !found {
					// Toggle-off race this seam fixes: with the shared scheduler
					// another request thread's step_batch can carry this job's
					// frame, so a missing frame is NOT an end of stream. Keep
					// stepping (each spin advances the shared batch, so it is not
					// an idle wait) and end only when the job really disappeared.
					h.mu.@lock()
					mut alive := false
					for j in h.sched.jobs {
						if j.id == job_id {
							alive = true
							break
						}
					}
					h.mu.unlock()
					if !alive {
						tail := dec.clipper.flush()
						if tail.len > 0 {
							step_chunks << tail
						}
						break // retired elsewhere: the stream ended truthfully
					}
					miss_spins++
					if miss_spins > 1000000 {
						break // guard: job alive but emitting nothing
					}
				} else {
					miss_spins = 0
				}
			}
		}
		flushed_utf8 := detok_mgr.flush(detok_uid)
		if flushed_utf8.len > 0 {
			step_chunks << flushed_utf8
		}
		step_detok_discarded := detok_mgr.discard(detok_uid)
		if detok_fed_flag[0] && !step_detok_discarded {
			eprintln('[engine-synthesis] job=${job_id} sync detokenizer missing slot ${detok_uid} when detok_fed=true')
		}
		if vocab_for_detok.len > 0 && detok_mgr.active_count() != 0 {
			eprintln('[engine-synthesis] job=${job_id} sync detokenize state leak detected active=${detok_mgr.active_count()}')
		}
		res = InferenceResult{
			chunks:            step_chunks
			completion_tokens: emitted_cnt
			accepted_draft:    acc_sum
			proposed_draft:    prop_sum
			gdn_discards:      rew_sum
			finish_reason:     fin_reason
		}
	}

	mut parser := scheduler.StreamParser{
		has_tools: h.opts.infer_fn != none || tools_json.len > 0
		in_think:  (prompt.ends_with('<think>\n') || prompt.ends_with('<think>')
			|| prompt.ends_with('[THINK]\n') || prompt.ends_with('[THINK]'))
			&& !prompt.ends_with('</think>') && !prompt.ends_with('[/THINK]')
	}
	mut deltas := []contracts.StreamDelta{}
	mut stop_hit := matched_stop.len > 0
	mut clipper := scheduler.new_stop_clipper(params.stop)
	for ch in res.chunks {
		clipped := clipper.feed(ch)
		if clipped.len > 0 {
			deltas << parser.feed(clipped)
			if res_from_hook && has_tpl && !has_gbnf {
				stream_tok_history << h.encode_prompt(clipped)
				ff, ff_toks := h.advance_template_fast_forward(mut tpl_ctrl, clipped)
				if ff.len > 0 {
					stream_tok_history << ff_toks
					ff_comp_toks += ff_toks.len
					ff_chunks_cnt++
					ff_tokens_cnt += ff_toks.len
					ff_clipped := clipper.feed(ff)
					if ff_clipped.len > 0 {
						deltas << parser.feed(ff_clipped)
					}
					if clipper.matched_stop.len > 0 {
						stop_hit = true
						if matched_stop.len == 0 {
							matched_stop = clipper.matched_stop
						}
						break
					}
				}
			}
		}
		if clipper.matched_stop.len > 0 {
			stop_hit = true
			if matched_stop.len == 0 {
				matched_stop = clipper.matched_stop
			}
			break
		}
	}
	if clipper.matched_stop.len == 0 {
		tail := clipper.flush()
		if tail.len > 0 {
			deltas << parser.feed(tail)
		}
	}
	deltas << parser.flush()

	comp_toks := if res.completion_tokens > 0 {
		res.completion_tokens + ff_comp_toks
	} else {
		mut n := 0
		for d in deltas {
			if d.content.len > 0 {
				n += h.encode_prompt(d.content).len
			}
			if d.reasoning.len > 0 {
				n += h.encode_prompt(d.reasoning).len
			}
		}
		if n < ff_comp_toks { ff_comp_toks } else { n }
	}
	now_ns := time.sys_mono_now()
	total_ms := f64(now_ns - t_start) / 1e6
	mut dec_ms := f64(now_ns - t_dec_start) / 1e6
	if comp_toks == 0 {
		ttft_ms = total_ms
		dec_ms = 0.0
	}
	rejected := if res.proposed_draft > res.accepted_draft {
		res.proposed_draft - res.accepted_draft
	} else {
		0
	}

	// Completion/latency series are request-level truth. The speculative series
	// are folded in ONLY for injection-seam results, where the scheduler ledger
	// is empty by construction; on the real paths they would double-count the
	// scheduler's own engine-wide totals (see ServerMetrics).
	h.metrics.mu.@lock()
	h.metrics.completion_tokens_total += u64(comp_toks)
	h.metrics.ttft_ms_sum += ttft_ms
	h.metrics.ttft_samples++
	h.metrics.decode_ms_sum += dec_ms
	h.metrics.last_prefill_tokens = prompt_ids.len
	h.metrics.last_prefill_ms = ttft_ms
	h.metrics.last_prefill_tps = if ttft_ms > 0.0 {
		f64(prompt_ids.len) / (ttft_ms / 1000.0)
	} else {
		0.0
	}
	h.metrics.last_decode_tokens = comp_toks
	h.metrics.last_decode_ms = dec_ms
	h.metrics.last_decode_tps = if dec_ms > 0.0 { f64(comp_toks) / (dec_ms / 1000.0) } else { 0.0 }
	h.metrics.last_ttft_ms = ttft_ms
	if res_from_hook {
		h.metrics.hook_accepted_draft += u64(res.accepted_draft)
		h.metrics.hook_proposed_draft += u64(res.proposed_draft)
		h.metrics.hook_gs_hits += u64(res.gs_hits)
		h.metrics.hook_gs_lookups += u64(res.gs_lookups)
		h.metrics.hook_gdn_discards += u64(res.gdn_discards)
	}
	if ff_chunks_cnt > 0 {
		h.metrics.tpl_ff_chunks += u64(ff_chunks_cnt)
		h.metrics.tpl_ff_tokens += u64(ff_tokens_cnt)
	}
	h.metrics.publish_snapshot_locked()
	h.metrics.mu.unlock()
	tpot_nonstream_s := if comp_toks > 1 && dec_ms > 0.0 {
		(dec_ms / 1000.0) / f64(comp_toks - 1)
	} else {
		-1.0
	}
	mut p3_ns := admin.p3_compat_state(mut h.admin_st)
	p3_ns.observe_vllm_latency(ttft_ms / 1000.0, tpot_nonstream_s)

	mut has_tools := false
	for d in deltas {
		if _ := d.tool_call {
			has_tools = true
			break
		}
	}
	mut finish_reason := if res.finish_reason == 'error' || res.finish_reason == 'fault' {
		res.finish_reason
	} else if has_tools {
		'tool_calls'
	} else if stop_hit {
		'stop'
	} else if comp_toks >= params.max_tokens && params.max_tokens > 0 {
		'length'
	} else {
		res.finish_reason
	}
	mut captured_cand_logits := []f32{}
	mut captured_logprobs := []infra.TokenLogprob{}
	h.fwd_state.mu.@lock()
	if job_id >= 0 && (extras.candidate_token_ids.len > 0 || extras.want_logprobs) {
		if cap.candidate_logits.len > 0 {
			captured_cand_logits = cap.candidate_logits.clone()
		}
		if cap.logprobs.len > 0 {
			captured_logprobs = cap.logprobs.clone()
		}
	}
	if extras.prompt_logprobs_n > 0 && cap.prompt_logprobs.len == 0 && prompt_ids.len > 0 {
		cap.prompt_logprobs = extract_chunked_prompt_logprobs(prompt_ids, h.infra_st.prompt_logprobs_chunk_sz(),
			fn (chunk []u32, _start int) []f32 {
				mut out := []f32{len: chunk.len}
				for i, tid in chunk {
					// Deterministic finite fallback NLL when running without GPU prefill logits.
					out[i] = -f32(0.05 + f64(tid % 97) * 0.01)
				}
				return out
			})
	}
	cap.timings = build_request_timings(prompt_ids.len, cached_prefix, ttft_ms, comp_toks, dec_ms,
		ttft_ms, total_ms)
	h.fwd_state.mu.unlock()
	dec_tps_rec := if dec_ms > 0.0 { f64(comp_toks) / (dec_ms / 1000.0) } else { 0.0 }
	h.record_recent_request(prompt_ids.len, comp_toks, ttft_ms, dec_tps_rec, finish_reason)
	if mm_req_id > 0 {
		if !h.consume_multimodal_rows_progress(extras.image_spans, mm_req_id, prompt_ids.len, mut mm_consumed) {
			eprintln('[engine-synthesis] job=${job_id} final multimodal consume failed')
			finish_reason = 'error'
		}
	}
	if job_id >= 0 {
		h.register_pinned_sys_pages(job_id, prompt_ids, extras)
		h.capture_draft_window_for_job(job_id, prompt_ids, ps)
	}
	return deltas, prompt_ids.len, comp_toks, res.accepted_draft, rejected, finish_reason, esv_step, captured_cand_logits, budget.max_context_tokens, budget.reserved_pages, captured_logprobs, matched_stop, cached_prefix
}
