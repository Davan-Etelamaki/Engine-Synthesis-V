module server

import cognition
import kv
import model
import os
import scheduler
import time

pub fn sse_keepalive_interval_ns() u64 {
	raw := os.getenv('ESV_SSE_KEEPALIVE_SEC').trim_space()
	mut sec := 15
	if raw.len > 0 {
		v := raw.int()
		if v >= 1 && v <= 120 {
			sec = v
		}
	}
	return u64(sec) * u64(1_000_000_000)
}

pub fn (mut h Handler) compute_http_budget(prompt_tokens int, cached_prefix_tokens int, max_tokens int, enable_thinking bool, extras RequestForwardExtras) scheduler.RequestContextBudget {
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

pub fn (mut h Handler) run_decision_logits(prompt string, candidate_token_ids []u32) !([]f32, int, int, int) {
	if candidate_token_ids.len == 0 {
		return error('candidate_token_ids must not be empty')
	}
	params := cognition.SamplerParams{
		temperature: 0.0
		top_p:       1.0
		top_k:       1
		max_tokens:  1
	}
	loop_dec := cognition.LoopDecision{
		enable_thinking: false
		passes:          1
	}
	extras := RequestForwardExtras{
		candidate_token_ids: candidate_token_ids.clone()
		is_decision_only:    true
	}
	deltas, prompt_tokens, _, _, _, finish_reason, _, cand_logits, max_ctx, res_pages := h.run_scheduled_request_full(prompt,
		params, loop_dec, false, '', '', extras)
	if finish_reason == 'overloaded' {
		return error('overloaded')
	}
	if cand_logits.len == candidate_token_ids.len {
		return cand_logits, prompt_tokens, max_ctx, res_pages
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
	return resolve_stop_tokens_from_tok(h.tok)
}

fn to_radix_image_spans(image_spans []model.ImageEmbedSpan) []kv.RadixImageSpan {
	if image_spans.len == 0 {
		return []kv.RadixImageSpan{}
	}
	mut spans := []kv.RadixImageSpan{cap: image_spans.len}
	for sp in image_spans {
		spans << kv.RadixImageSpan{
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

pub fn build_request_radix_tokens(prompt_ids []u32, image_spans []model.ImageEmbedSpan) []u32 {
	if image_spans.len == 0 {
		return prompt_ids
	}
	return kv.build_multimodal_radix_tokens(prompt_ids, to_radix_image_spans(image_spans))
}

pub fn build_request_radix_keys_u64(prompt_ids []u32, image_spans []model.ImageEmbedSpan) []u64 {
	return kv.build_multimodal_radix_keys_u64(prompt_ids, to_radix_image_spans(image_spans))
}

fn (mut h Handler) match_radix_prefix_tokens(prompt_ids []u32) int {
	return h.match_radix_prefix_tokens_multimodal(prompt_ids, []model.ImageEmbedSpan{})
}

fn (mut h Handler) match_radix_prefix_tokens_multimodal(prompt_ids []u32, image_spans []model.ImageEmbedSpan) int {
	cfg_snap := h.cfg_store.snapshot()
	ps := if cfg_snap.page_size > 0 { cfg_snap.page_size } else { 256 }
	if prompt_ids.len <= ps {
		return 0
	}
	radix_tokens := build_request_radix_tokens(prompt_ids, image_spans)
	mut cached := 0
	if h.owner != unsafe { nil } {
		mut sched_ref := h.sched
		mut out_ref := &cached
		h.owner.run_barrier(fn [mut sched_ref, radix_tokens, ps, mut out_ref] () {
			m_rad := sched_ref.radix_tree.match_prefix_full(radix_tokens, ps)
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
	m_rad := h.sched.radix_tree.match_prefix_full(radix_tokens, ps)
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

fn (mut h Handler) run_scheduled_request(prompt string, params cognition.SamplerParams, loop_dec cognition.LoopDecision) ([]cognition.StreamDelta, int, int, int, int, string, int) {
	return h.run_scheduled_request_opts(prompt, params, loop_dec, false, '', '', RequestForwardExtras{})
}

fn (mut h Handler) run_scheduled_request_opts(prompt string, params cognition.SamplerParams, loop_dec cognition.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras RequestForwardExtras) ([]cognition.StreamDelta, int, int, int, int, string, int) {
	deltas, p_toks, c_toks, acc, rej, fin, step, _, _, _, _, _, _ := h.run_scheduled_request_full_meta(prompt,
		params, loop_dec, ban_eos, tools_json, response_format_json, extras)
	return deltas, p_toks, c_toks, acc, rej, fin, step
}

fn (mut h Handler) run_scheduled_request_with_meta(prompt string, params cognition.SamplerParams, loop_dec cognition.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras RequestForwardExtras) ([]cognition.StreamDelta, int, int, int, int, string, int, []TokenLogprob, string) {
	deltas, p_toks, c_toks, acc, rej, fin, step, _, _, _, lps, matched_stop, _ := h.run_scheduled_request_full_meta(prompt,
		params, loop_dec, ban_eos, tools_json, response_format_json, extras)
	return deltas, p_toks, c_toks, acc, rej, fin, step, lps, matched_stop
}

fn (mut h Handler) run_scheduled_request_with_cache(prompt string, params cognition.SamplerParams, loop_dec cognition.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras RequestForwardExtras) ([]cognition.StreamDelta, int, int, int, int, string, int, []TokenLogprob, string, int) {
	deltas, p_toks, c_toks, acc, rej, fin, step, _, _, _, lps, matched_stop, cached_prefix := h.run_scheduled_request_full_meta(prompt,
		params, loop_dec, ban_eos, tools_json, response_format_json, extras)
	return deltas, p_toks, c_toks, acc, rej, fin, step, lps, matched_stop, cached_prefix
}

fn (mut h Handler) run_scheduled_request_full(prompt string, params cognition.SamplerParams, loop_dec cognition.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras RequestForwardExtras) ([]cognition.StreamDelta, int, int, int, int, string, int, []f32, int, int) {
	deltas, p_toks, c_toks, acc, rej, fin, step, cands, max_ctx, res_pages, _, _, _ := h.run_scheduled_request_full_meta(prompt,
		params, loop_dec, ban_eos, tools_json, response_format_json, extras)
	return deltas, p_toks, c_toks, acc, rej, fin, step, cands, max_ctx, res_pages
}

fn (mut h Handler) check_request_disconnected(extras RequestForwardExtras) bool {
	if disc_fn := extras.is_disconnected {
		return disc_fn()
	}
	return is_fd_peer_closed(h.get_thread_conn_fd())
}

fn (mut h Handler) record_recent_request(prompt_toks int, comp_toks int, ttft_ms f64, dec_tps f64, finish_reason string) {
	h.metrics.mu.@lock()
	if h.recent_reqs.len >= 32 {
		h.recent_reqs.delete(0)
	}
	h.recent_reqs << RecentRequestEntry{
		timestamp_ms:      time.now().unix_milli()
		prompt_tokens:     prompt_toks
		completion_tokens: comp_toks
		ttft_ms:           ttft_ms
		decode_tps:        dec_tps
		finish_reason:     finish_reason
	}
	h.metrics.mu.unlock()
}

fn (mut h Handler) run_scheduled_request_full_meta(prompt string, params cognition.SamplerParams, loop_dec cognition.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras RequestForwardExtras) ([]cognition.StreamDelta, int, int, int, int, string, int, []f32, int, int, []TokenLogprob, string, int) {
	t_start := time.sys_mono_now()
	prompt_ids := if extras.override_prompt_ids.len > 0 {
		extras.override_prompt_ids
	} else {
		h.encode_prompt(prompt)
	}

	mut tpl_ctrl := cognition.DynamicTemplateController{}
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
	h.metrics.mu.unlock()

	defer {
		h.metrics.mu.@lock()
		if h.metrics.active_jobs > 0 {
			h.metrics.active_jobs--
		}
		h.metrics.mu.unlock()
	}

	stop_ids := h.cached_stop_ids(ban_eos)
	via_owner := h.owner != unsafe { nil }
	mut esv_step := -1 // last step boundary observed for this request (I6)
	mut owner_ch := chan scheduler.StepOutput{}
	cfg_snap := h.cfg_store.snapshot()
	ps := if cfg_snap.page_size > 0 { cfg_snap.page_size } else { 256 }
	radix_tokens := build_request_radix_tokens(prompt_ids, extras.image_spans)
	mut has_sched_fwd := false
	mut cached_prefix := 0
	if !via_owner {
		h.mu.@lock()
		has_sched_fwd = h.sched.forward_fn != none
		if radix_tokens.len > ps {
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
	} else {
		cached_prefix = h.match_radix_prefix_tokens_multimodal(prompt_ids, extras.image_spans)
	}
	budget := scheduler.compute_request_context_budget(scheduler.RequestBudgetInput{
		prompt_tokens:          prompt_ids.len
		cached_prefix_tokens:   cached_prefix
		max_tokens:             params.max_tokens
		min_tokens:             extras.min_tokens
		n:                      extras.n_branches
		best_of:                extras.best_of
		enable_thinking:        loop_dec.enable_thinking
		thinking_budget_tokens: extras.thinking_budget_tokens
		reasoning_effort:       extras.reasoning_effort
		is_decision_only:       extras.is_decision_only
		is_extraction:          extras.is_extraction
		extraction_fields:      extras.extraction_fields
		draft_tokens:           cfg_snap.draft_tokens
		page_size:              cfg_snap.page_size
		model_max_seq_len:      cfg_snap.max_seq_len
	})
	mut gbnf_grammar := cognition.GbnfGrammar{}
	mut gbnf_state := cognition.GbnfState{}
	mut has_gbnf := false
	if extras.grammar_src.len > 0 {
		if g := cognition.parse_gbnf(extras.grammar_src) {
			gbnf_grammar = g
			gbnf_state = g.new_state()
			has_gbnf = true
		}
	}
	has_think_ctrl := extras.thinking_budget_tokens > 0 || extras.reasoning_effort.len > 0
		|| cfg_snap.answer_temp >= 0.0
	think_ctrl := if has_think_ctrl {
		cognition.new_thinking_budget_controller(extras.thinking_budget_tokens, extras.reasoning_effort,
			cfg_snap.answer_temp, loop_dec.enable_thinking)
	} else {
		cognition.ThinkingBudgetController{}
	}
	mut cap := if extras.capture != unsafe { nil } { extras.capture } else { &JobCapture{} }
	seed_state := JobForwardState{
		kv_synced_len:          0
		params:                 params
		rng_step:               1
		has_tpl:                has_tpl && !has_gbnf
		tpl_ctrl:               tpl_ctrl
		has_gbnf:               has_gbnf
		gbnf_grammar:           gbnf_grammar
		gbnf_state:             gbnf_state
		has_think_ctrl:         has_think_ctrl
		think_ctrl:             think_ctrl
		loop_guard:             cognition.OutputLoopGuard{}
		image_spans:            extras.image_spans.clone()
		mrope_pos_delta:        compute_mrope_pos_delta(extras.image_spans)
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
		has_loopcd_ref:         extras.has_loopcd_ref
		loopcd_ref:             extras.loopcd_ref
		cancel_epoch:           extras.cancel_epoch
		capture:                cap
	}
	mut fs_ref := h.fwd_state
	mut req := scheduler.SubmitReq{
		prompt_tokens:        prompt_ids
		max_new_tokens:       budget.effective_max_output
		temperature:          params.temperature
		top_p:                params.top_p
		rep_penalty:          params.repetition_penalty
		stop_tokens:          stop_ids
		enable_thinking:      loop_dec.enable_thinking
		loop_passes:          loop_dec.passes
		reserved_pages:       budget.reserved_pages
		max_context_tokens:   budget.max_context_tokens
		disable_prefix_cache: extras.image_spans.len > 0
		checkpoint_positions: extras.checkpoint_positions.clone()
		on_seed:              if via_owner {
			fn [mut fs_ref, seed_state] (jid int) {
				fs_ref.mu.@lock()
				fs_ref.jobs[jid] = seed_state
				fs_ref.mu.unlock()
			}
		} else {
			none
		}
	}
	mut job_id := -1
	if via_owner {
		// Never hold h.mu across owner.submit_ack(req); on_seed seeds fwd_state
		// on the owner thread BEFORE admission, and on_retire deletes it on retirement.
		if ack := h.owner.submit_ack(req) {
			owner_ch = ack.ch
			job_id = ack.job_id
		} else {
			job_id = -1
		}
	} else {
		h.mu.@lock()
		job_id = h.sched.submit_request(req) or { -1 }
		if job_id >= 0 {
			h.fwd_state.mu.@lock()
			h.fwd_state.jobs[job_id] = seed_state
			h.fwd_state.mu.unlock()
		}
		h.mu.unlock()
	}

	mut cancel_epoch := extras.cancel_epoch
	if job_id >= 0 && h.cancel_pipe != unsafe { nil } {
		if cancel_epoch <= 0 {
			cancel_epoch = h.cancel_pipe.register_job(job_id)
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
			if h.cancel_pipe != unsafe { nil } && cancel_epoch > 0 {
				h.cancel_pipe.unregister_job(job_id, cancel_epoch)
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
		return []cognition.StreamDelta{}, prompt_ids.len, 0, 0, 0, 'overloaded', esv_step, []f32{}, budget.max_context_tokens, budget.reserved_pages, []TokenLogprob{}, '', cached_prefix
	}

	// Prefill steps through Scheduler.step_batch() — handler-driven path
	// only; with the owner loop armed, prefill happens on the owner thread
	// and surfaces as frames on the out-channel.
	mut prefill_err := ''
	mut prefill_outs := []scheduler.StepOutput{}
	if job_id >= 0 && !via_owner {
		for {
			if (h.cancel_pipe != unsafe { nil } && cancel_epoch > 0
				&& h.cancel_pipe.is_cancelled(job_id, cancel_epoch))
				|| h.check_request_disconnected(extras) {
				if h.cancel_pipe != unsafe { nil } && cancel_epoch > 0 {
					h.cancel_pipe.signal_cancel(job_id, cancel_epoch)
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
		res = hook(prompt_ids, params, loop_dec)
		res_from_hook = true
	} else if via_owner && job_id >= 0 {
		// R-3 §3/I6: truthful incremental consumption. The loop publishes one
		// frame per step boundary; every frame goes through this job's own
		// StreamDecoder (stop-clip + UTF-8 partial holdback in
		// scheduler/stream.v) and its clipped text is appended per boundary,
		// so deltas stay per-step instead of one blob at the end.
		//
		// The channel is drained to close (or to the finished frame) and is
		// never abandoned mid-stream: the owner thread can block delivering
		// the next frame, and a wedged distribution stops the whole engine.
		// Length limits are therefore enforced engine-side (SubmitReq
		// .max_new_tokens); once we are past the cap we keep draining but
		// stop forwarding content to the client.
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
		detok := fn [tok_cp] (toks []u32) string {
			if tk := tok_cp {
				return tk.decode(toks)
			}
			return ''
		}
		mut dec := scheduler.new_stream_decoder(job_id, params.stop)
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
			if h.check_request_disconnected(extras) {
				fin_reason = 'cancelled'
				if !cancel_sent {
					cancel_sent = true
					h.owner.cancel(job_id)
				}
				break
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
				h.metrics.last_prefill_tps = if ttft_ms > 0.0 { f64(prompt_ids.len) / (ttft_ms / 1000.0) } else { 0.0 }
				h.metrics.last_ttft_ms = ttft_ms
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
					win_tps := if win_s > 0.0 { f64(emitted_cnt - last_live_emitted) / win_s } else { 0.0 }
					live_dec_ms := f64(now_live_ns - t_dec_start) / 1e6
					h.metrics.mu.@lock()
					h.metrics.last_decode_tokens = emitted_cnt
					h.metrics.last_decode_ms = live_dec_ms
					h.metrics.last_decode_tps = win_tps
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
		if prefill_err.len > 0 {
			eprintln('[engine-synthesis] job=${job_id} prefill step_batch error: ${prefill_err}')
			fin_reason = 'error'
		} else {
			tok_cp := h.tok
			detok := fn [tok_cp] (toks []u32) string {
				if tk := tok_cp {
					return tk.decode(toks)
				}
				return ''
			}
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
				mut step_err := ''
				h.mu.@lock()
				outs := h.sched.step_batch() or {
					step_err = err.msg()
					[]scheduler.StepOutput{}
				}
				h.mu.unlock()
				if step_err.len > 0 {
					eprintln('[engine-synthesis] job=${job_id} step_batch error: ${step_err}')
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
		res = InferenceResult{
			chunks:            step_chunks
			completion_tokens: emitted_cnt
			accepted_draft:    acc_sum
			proposed_draft:    prop_sum
			gdn_discards:      rew_sum
			finish_reason:     fin_reason
		}
	}

	mut parser := cognition.StreamParser{
		has_tools: h.opts.infer_fn != none || tools_json.len > 0
	}
	mut deltas := []cognition.StreamDelta{}
	mut stop_hit := matched_stop.len > 0
	mut clipper := scheduler.new_stop_clipper(params.stop)
	for ch in res.chunks {
		clipped := clipper.feed(ch)
		if clipped.len > 0 {
			deltas << parser.feed(clipped)
			if res_from_hook && has_tpl {
				stream_tok_history << h.encode_prompt(clipped)
				ff, ff_toks := h.advance_template_fast_forward(mut tpl_ctrl, clipped)
				if ff.len > 0 {
					stream_tok_history << ff_toks
					ff_comp_toks += ff_toks.len
					ff_chunks_cnt++
					ff_tokens_cnt += ff_toks.len
					deltas << parser.feed(ff)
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
	h.metrics.last_prefill_tps = if ttft_ms > 0.0 { f64(prompt_ids.len) / (ttft_ms / 1000.0) } else { 0.0 }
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
	h.metrics.mu.unlock()
	tpot_nonstream_s := if comp_toks > 1 && dec_ms > 0.0 {
		(dec_ms / 1000.0) / f64(comp_toks - 1)
	} else {
		-1.0
	}
	mut p3_ns := p3_compat_state()
	p3_ns.observe_vllm_latency(ttft_ms / 1000.0, tpot_nonstream_s)

	mut has_tools := false
	for d in deltas {
		if _ := d.tool_call {
			has_tools = true
			break
		}
	}
	finish_reason := if res.finish_reason == 'error' || res.finish_reason == 'fault' {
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
	mut captured_logprobs := []TokenLogprob{}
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
		cap.prompt_logprobs = extract_chunked_prompt_logprobs(prompt_ids, prompt_logprobs_chunk_size(),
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
	return deltas, prompt_ids.len, comp_toks, res.accepted_draft, rejected, finish_reason, esv_step, captured_cand_logits, budget.max_context_tokens, budget.reserved_pages, captured_logprobs, matched_stop, cached_prefix
}

// Incremental streaming variant of run_scheduled_request_opts.
// Calls on_start(prompt_tokens) once the request is admitted (before any token
// is generated) and invokes on_delta(d) immediately as each step frame arrives
// from the OwnerLoop out-channel (or step_batch in toggle-off mode).
fn (mut h Handler) stream_scheduled_request_opts(prompt string, params cognition.SamplerParams, loop_dec cognition.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras RequestForwardExtras, on_start fn (int) bool, on_delta fn (cognition.StreamDelta) bool) (int, int, int, int, string, int) {
	p, c, a, r, f, s, _, _ := h.stream_scheduled_request_with_cache(prompt, params, loop_dec, ban_eos,
		tools_json, response_format_json, extras, on_start, on_delta)
	return p, c, a, r, f, s
}

fn (mut h Handler) stream_scheduled_request_with_stop(prompt string, params cognition.SamplerParams, loop_dec cognition.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras RequestForwardExtras, on_start fn (int) bool, on_delta fn (cognition.StreamDelta) bool) (int, int, int, int, string, int, string) {
	p, c, a, r, f, s, ms, _ := h.stream_scheduled_request_with_cache(prompt, params, loop_dec, ban_eos,
		tools_json, response_format_json, extras, on_start, on_delta)
	return p, c, a, r, f, s, ms
}

fn (mut h Handler) stream_scheduled_request_with_cache(prompt string, params cognition.SamplerParams, loop_dec cognition.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras RequestForwardExtras, on_start fn (int) bool, on_delta fn (cognition.StreamDelta) bool) (int, int, int, int, string, int, string, int) {
	t_start := time.sys_mono_now()
	prompt_ids := if extras.override_prompt_ids.len > 0 {
		extras.override_prompt_ids
	} else {
		h.encode_prompt(prompt)
	}

	mut tpl_ctrl := cognition.DynamicTemplateController{}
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

	h.metrics.mu.@lock()
	h.metrics.requests_total++
	h.metrics.active_jobs++
	h.metrics.prompt_tokens_total += u64(prompt_ids.len)
	h.metrics.mu.unlock()

	defer {
		h.metrics.mu.@lock()
		if h.metrics.active_jobs > 0 {
			h.metrics.active_jobs--
		}
		h.metrics.mu.unlock()
	}

	stop_ids := h.cached_stop_ids(ban_eos)
	via_owner := h.owner != unsafe { nil }
	mut esv_step := -1
	mut owner_ch := chan scheduler.StepOutput{}
	cfg_snap := h.cfg_store.snapshot()
	ps := if cfg_snap.page_size > 0 { cfg_snap.page_size } else { 256 }
	radix_tokens := build_request_radix_tokens(prompt_ids, extras.image_spans)
	mut has_sched_fwd := false
	mut cached_prefix := 0
	if !via_owner {
		h.mu.@lock()
		has_sched_fwd = h.sched.forward_fn != none
		if radix_tokens.len > ps {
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
	} else {
		cached_prefix = h.match_radix_prefix_tokens_multimodal(prompt_ids, extras.image_spans)
	}
	budget := scheduler.compute_request_context_budget(scheduler.RequestBudgetInput{
		prompt_tokens:          prompt_ids.len
		cached_prefix_tokens:   cached_prefix
		max_tokens:             params.max_tokens
		min_tokens:             extras.min_tokens
		n:                      extras.n_branches
		best_of:                extras.best_of
		enable_thinking:        loop_dec.enable_thinking
		thinking_budget_tokens: extras.thinking_budget_tokens
		reasoning_effort:       extras.reasoning_effort
		is_decision_only:       extras.is_decision_only
		is_extraction:          extras.is_extraction
		extraction_fields:      extras.extraction_fields
		draft_tokens:           cfg_snap.draft_tokens
		page_size:              cfg_snap.page_size
		model_max_seq_len:      cfg_snap.max_seq_len
	})
	mut gbnf_grammar := cognition.GbnfGrammar{}
	mut gbnf_state := cognition.GbnfState{}
	mut has_gbnf := false
	if extras.grammar_src.len > 0 {
		if g := cognition.parse_gbnf(extras.grammar_src) {
			gbnf_grammar = g
			gbnf_state = g.new_state()
			has_gbnf = true
		}
	}
	has_think_ctrl := extras.thinking_budget_tokens > 0 || extras.reasoning_effort.len > 0
		|| cfg_snap.answer_temp >= 0.0
	think_ctrl := if has_think_ctrl {
		cognition.new_thinking_budget_controller(extras.thinking_budget_tokens, extras.reasoning_effort,
			cfg_snap.answer_temp, loop_dec.enable_thinking)
	} else {
		cognition.ThinkingBudgetController{}
	}
	mut cap := if extras.capture != unsafe { nil } { extras.capture } else { &JobCapture{} }
	seed_state := JobForwardState{
		kv_synced_len:          0
		params:                 params
		rng_step:               1
		has_tpl:                has_tpl && !has_gbnf
		tpl_ctrl:               tpl_ctrl
		has_gbnf:               has_gbnf
		gbnf_grammar:           gbnf_grammar
		gbnf_state:             gbnf_state
		has_think_ctrl:         has_think_ctrl
		think_ctrl:             think_ctrl
		loop_guard:             cognition.OutputLoopGuard{}
		image_spans:            extras.image_spans.clone()
		mrope_pos_delta:        compute_mrope_pos_delta(extras.image_spans)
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
		has_loopcd_ref:         extras.has_loopcd_ref
		loopcd_ref:             extras.loopcd_ref
		cancel_epoch:           extras.cancel_epoch
		capture:                cap
	}
	mut fs_ref := h.fwd_state
	req := scheduler.SubmitReq{
		prompt_tokens:        prompt_ids
		max_new_tokens:       budget.effective_max_output
		temperature:          params.temperature
		top_p:                params.top_p
		rep_penalty:          params.repetition_penalty
		stop_tokens:          stop_ids
		enable_thinking:      loop_dec.enable_thinking
		loop_passes:          loop_dec.passes
		reserved_pages:       budget.reserved_pages
		max_context_tokens:   budget.max_context_tokens
		disable_prefix_cache: extras.image_spans.len > 0
		checkpoint_positions: extras.checkpoint_positions.clone()
		on_seed:              if via_owner {
			fn [mut fs_ref, seed_state] (jid int) {
				fs_ref.mu.@lock()
				fs_ref.jobs[jid] = seed_state
				fs_ref.mu.unlock()
			}
		} else {
			none
		}
	}
	mut job_id := -1
	if via_owner {
		if ack := h.owner.submit_ack(req) {
			owner_ch = ack.ch
			job_id = ack.job_id
		} else {
			job_id = -1
		}
	} else {
		h.mu.@lock()
		job_id = h.sched.submit_request(req) or { -1 }
		if job_id >= 0 {
			h.fwd_state.mu.@lock()
			h.fwd_state.jobs[job_id] = seed_state
			h.fwd_state.mu.unlock()
		}
		h.mu.unlock()
	}

	mut cancel_epoch := extras.cancel_epoch
	if job_id >= 0 && h.cancel_pipe != unsafe { nil } {
		if cancel_epoch <= 0 {
			cancel_epoch = h.cancel_pipe.register_job(job_id)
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
			if h.cancel_pipe != unsafe { nil } && cancel_epoch > 0 {
				h.cancel_pipe.unregister_job(job_id, cancel_epoch)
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
		return prompt_ids.len, 0, 0, 0, 'overloaded', esv_step, '', cached_prefix
	}

	mut write_ok := on_start(prompt_ids.len)
	if !write_ok && via_owner && job_id >= 0 && !cancel_sent {
		cancel_sent = true
		if h.cancel_pipe != unsafe { nil } && cancel_epoch > 0 {
			h.cancel_pipe.signal_cancel(job_id, cancel_epoch)
		}
		h.owner.cancel(job_id)
	}
	if write_ok {
		if prog_cb := extras.on_progress {
			if !prog_cb(cached_prefix, prompt_ids.len, cached_prefix) {
				write_ok = false
			}
		}
	}

	keepalive_ns := sse_keepalive_interval_ns()
	mut prefill_last_ka_ns := time.sys_mono_now()
	mut prefill_err := ''
	mut prefill_outs := []scheduler.StepOutput{}
	if job_id >= 0 && !via_owner && write_ok {
		for {
			if (h.cancel_pipe != unsafe { nil } && cancel_epoch > 0
				&& h.cancel_pipe.is_cancelled(job_id, cancel_epoch))
				|| h.check_request_disconnected(extras) {
				write_ok = false
				if h.cancel_pipe != unsafe { nil } && cancel_epoch > 0 {
					h.cancel_pipe.signal_cancel(job_id, cancel_epoch)
				}
				break
			}
			h.mu.@lock()
			mut still_prefill := false
			mut rem_prompt := 0
			for j in h.sched.jobs {
				if j.id == job_id && j.prompt_left > 0 {
					still_prefill = true
					rem_prompt = j.prompt_left
					break
				}
			}
			mut step_outs := []scheduler.StepOutput{}
			if still_prefill {
				step_outs = h.sched.step_batch() or {
					prefill_err = err.msg()
					[]scheduler.StepOutput{}
				}
				rem_prompt = 0
				for j in h.sched.jobs {
					if j.id == job_id {
						rem_prompt = j.prompt_left
						break
					}
				}
			}
			h.mu.unlock()
			for o in step_outs {
				if o.job_id == job_id && (o.new_tokens.len > 0 || o.finished || o.error_msg.len > 0) {
					prefill_outs << o
				}
			}
			if still_prefill && prefill_err.len == 0 {
				processed := if prompt_ids.len > rem_prompt { prompt_ids.len - rem_prompt } else { 0 }
				if prog_cb := extras.on_progress {
					if !prog_cb(processed, prompt_ids.len, cached_prefix) {
						write_ok = false
						if h.cancel_pipe != unsafe { nil } && cancel_epoch > 0 {
							h.cancel_pipe.signal_cancel(job_id, cancel_epoch)
						}
						break
					}
				}
				now_ka := time.sys_mono_now()
				if now_ka - prefill_last_ka_ns >= keepalive_ns {
					prefill_last_ka_ns = now_ka
					if ka := extras.on_keepalive {
						if !ka() {
							write_ok = false
							if h.cancel_pipe != unsafe { nil } && cancel_epoch > 0 {
								h.cancel_pipe.signal_cancel(job_id, cancel_epoch)
							}
							break
						}
					}
				}
			}
			if prefill_err.len > 0 || !still_prefill {
				break
			}
		}
	}
	if write_ok {
		if prog_cb := extras.on_progress {
			if !prog_cb(prompt_ids.len, prompt_ids.len, cached_prefix) {
				write_ok = false
			}
		}
	}

	mut ttft_ms := f64(time.sys_mono_now() - t_start) / 1e6
	mut t_dec_start := time.sys_mono_now()
	mut parser := cognition.StreamParser{
		has_tools:          h.opts.infer_fn != none || tools_json.len > 0
		stream_tool_deltas: true
	}
	mut has_tools := false
	mut stop_hit := false
	mut matched_stop := ''
	mut emitted_cnt := 0
	mut acc_sum := 0
	mut prop_sum := 0
	mut hook_gs_hits := 0
	mut hook_gs_lookups := 0
	mut hook_gdn_discards := 0
	mut fin_reason := 'stop'
	mut res_from_hook := false
	mut fallback_tok_cnt := 0

	if hook := h.opts.infer_fn {
		if write_ok {
			res := hook(prompt_ids, params, loop_dec)
			res_from_hook = true
			emitted_cnt = res.completion_tokens
			acc_sum = res.accepted_draft
			prop_sum = res.proposed_draft
			hook_gs_hits = res.gs_hits
			hook_gs_lookups = res.gs_lookups
			hook_gdn_discards = res.gdn_discards
			fin_reason = res.finish_reason
			mut clipper := scheduler.new_stop_clipper(params.stop)
			for ch in res.chunks {
				if !write_ok {
					break
				}
				clipped := clipper.feed(ch)
				if clipped.len > 0 {
					step_deltas := parser.feed(clipped)
					for d in step_deltas {
						if _ := d.tool_call {
							has_tools = true
						}
						if emitted_cnt == 0 {
							if d.content.len > 0 {
								fallback_tok_cnt += h.encode_prompt(d.content).len
							}
							if d.reasoning.len > 0 {
								fallback_tok_cnt += h.encode_prompt(d.reasoning).len
							}
						}
						if !on_delta(d) {
							write_ok = false
							break
						}
					}
					if !write_ok {
						break
					}
					if has_tpl {
						stream_tok_history << h.encode_prompt(clipped)
						ff, ff_toks := h.advance_template_fast_forward(mut tpl_ctrl, clipped)
						if ff.len > 0 {
							stream_tok_history << ff_toks
							ff_chunks_cnt++
							ff_tokens_cnt += ff_toks.len
							if emitted_cnt > 0 {
								emitted_cnt += ff_toks.len
							} else {
								fallback_tok_cnt += ff_toks.len
							}
							ff_deltas := parser.feed(ff)
							for fd in ff_deltas {
								if _ := fd.tool_call {
									has_tools = true
								}
								if !on_delta(fd) {
									write_ok = false
									break
								}
							}
							if !write_ok {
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
			if write_ok && clipper.matched_stop.len == 0 {
				tail := clipper.flush()
				if tail.len > 0 {
					tail_deltas := parser.feed(tail)
					for d in tail_deltas {
						if _ := d.tool_call {
							has_tools = true
						}
						if emitted_cnt == 0 {
							if d.content.len > 0 {
								fallback_tok_cnt += h.encode_prompt(d.content).len
							}
							if d.reasoning.len > 0 {
								fallback_tok_cnt += h.encode_prompt(d.reasoning).len
							}
						}
						if !on_delta(d) {
							write_ok = false
							break
						}
					}
				}
			}
		}
	} else if via_owner && job_id >= 0 {
		mut first_tok_seen := false
		mut last_live_metric_ns := t_dec_start
		mut last_live_emitted := 0
		mut capped := false
		tok_cp := h.tok
		detok := fn [tok_cp] (toks []u32) string {
			if tk := tok_cp {
				return tk.decode(toks)
			}
			return ''
		}
		mut dec := scheduler.new_stream_decoder(job_id, params.stop)
		mut idle_ticks := 0
		mut last_emit_ns := time.sys_mono_now()
		for {
			if !write_ok {
				if !cancel_sent {
					cancel_sent = true
					h.owner.cancel(job_id)
				}
				break
			}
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
				break
			}
			if (h.cancel_pipe != unsafe { nil } && cancel_epoch > 0
				&& h.cancel_pipe.is_cancelled(job_id, cancel_epoch))
				|| h.check_request_disconnected(extras) {
				write_ok = false
				fin_reason = 'cancelled'
				if h.cancel_pipe != unsafe { nil } && cancel_epoch > 0 {
					h.cancel_pipe.signal_cancel(job_id, cancel_epoch)
				}
				if !cancel_sent {
					cancel_sent = true
					h.owner.cancel(job_id)
				}
				break
			}
			if !got_frame {
				idle_ticks++
				now_ka_ns := time.sys_mono_now()
				if now_ka_ns - last_emit_ns >= keepalive_ns {
					idle_ticks = 0
					if ka := extras.on_keepalive {
						last_emit_ns = now_ka_ns
						if !ka() {
							write_ok = false
							fin_reason = 'cancelled'
							if h.cancel_pipe != unsafe { nil } && cancel_epoch > 0 {
								h.cancel_pipe.signal_cancel(job_id, cancel_epoch)
							}
							if !cancel_sent {
								cancel_sent = true
								h.owner.cancel(job_id)
							}
							break
						}
					}
				}
				continue
			}
			idle_ticks = 0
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
				h.metrics.last_prefill_tps = if ttft_ms > 0.0 { f64(prompt_ids.len) / (ttft_ms / 1000.0) } else { 0.0 }
				h.metrics.last_ttft_ms = ttft_ms
				h.metrics.mu.unlock()
			}
			fo := dec.on_step(frame, detok)
			if fo.error_msg.len > 0 {
				eprintln('[engine-synthesis] job=${job_id} stream frame error: ${fo.error_msg}')
			}
			if fo.content.len > 0 && !capped && write_ok {
				step_deltas := parser.feed(fo.content)
				if step_deltas.len == 0 {
					now_ns := time.sys_mono_now()
					if now_ns - last_emit_ns >= u64(2_000_000_000) {
						last_emit_ns = now_ns
						if ka := extras.on_keepalive {
							if !ka() {
								write_ok = false
								fin_reason = 'cancelled'
								if !cancel_sent {
									cancel_sent = true
									h.owner.cancel(job_id)
								}
							}
						}
					}
				}
				for d in step_deltas {
					if _ := d.tool_call {
						has_tools = true
					}
					last_emit_ns = time.sys_mono_now()
					if !on_delta(d) {
						write_ok = false
						fin_reason = 'cancelled'
						if !cancel_sent {
							cancel_sent = true
							h.owner.cancel(job_id)
						}
						break
					}
				}
			}
			if !write_ok {
				break
			}
			emitted_cnt += frame.new_tokens.len
			acc_sum += frame.accepted_drafts
			prop_sum += frame.proposed_drafts
			if first_tok_seen && emitted_cnt > last_live_emitted {
				now_live_ns := time.sys_mono_now()
				if now_live_ns >= last_live_metric_ns && now_live_ns - last_live_metric_ns >= u64(250_000_000) {
					win_s := f64(now_live_ns - last_live_metric_ns) / 1e9
					win_tps := if win_s > 0.0 { f64(emitted_cnt - last_live_emitted) / win_s } else { 0.0 }
					live_dec_ms := f64(now_live_ns - t_dec_start) / 1e6
					h.metrics.mu.@lock()
					h.metrics.last_decode_tokens = emitted_cnt
					h.metrics.last_decode_ms = live_dec_ms
					h.metrics.last_decode_tps = win_tps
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
				}
				if fo.finish_reason.len > 0 {
					fin_reason = fo.finish_reason
				}
				if dec.clipper.matched_stop.len > 0 {
					stop_hit = true
					matched_stop = dec.clipper.matched_stop
				}
				if frame.finished {
					break
				}
				if !cancel_sent {
					cancel_sent = true
					h.owner.cancel(job_id)
				}
			}
		}
	} else if has_sched_fwd && job_id >= 0 && write_ok {
		if prefill_err.len > 0 {
			eprintln('[engine-synthesis] job=${job_id} prefill step_batch error: ${prefill_err}')
			fin_reason = 'error'
		} else {
			mut miss_spins := 0
			tok_cp := h.tok
			detok := fn [tok_cp] (toks []u32) string {
				if tk := tok_cp {
					return tk.decode(toks)
				}
				return ''
			}
			mut dec := scheduler.new_stream_decoder(job_id, params.stop)
			mut prefill_done := false
			for o in prefill_outs {
				emitted_cnt += o.new_tokens.len
				acc_sum += o.accepted_drafts
				prop_sum += o.proposed_drafts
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
				if fo.content.len > 0 && write_ok {
					step_deltas := parser.feed(fo.content)
					for d in step_deltas {
						if _ := d.tool_call {
							has_tools = true
						}
						if !on_delta(d) {
							write_ok = false
							break
						}
					}
				}
				if fo.finished || o.finished || !write_ok {
					prefill_done = true
					if o.error_msg.len > 0 {
						eprintln('[engine-synthesis] job=${job_id} finished=${o.finish_reason}: ${o.error_msg}')
					}
					if fo.finish_reason.len > 0 {
						fin_reason = fo.finish_reason
					} else if o.finish_reason.len > 0 {
						fin_reason = o.finish_reason
					}
					if dec.clipper.matched_stop.len > 0 {
						stop_hit = true
						matched_stop = dec.clipper.matched_stop
					}
					break
				}
			}
			for !prefill_done {
				if !write_ok || (params.max_tokens > 0 && emitted_cnt >= params.max_tokens) {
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
						if fo.content.len > 0 && write_ok {
							step_deltas := parser.feed(fo.content)
							for d in step_deltas {
								if _ := d.tool_call {
									has_tools = true
								}
								if !on_delta(d) {
									write_ok = false
									break
								}
							}
						}
						if fo.finished || o.finished {
							done = true
							if o.error_msg.len > 0 {
								eprintln('[engine-synthesis] job=${job_id} finished=${o.finish_reason}: ${o.error_msg}')
							}
							if fo.finish_reason.len > 0 {
								fin_reason = fo.finish_reason
							} else if o.finish_reason.len > 0 {
								fin_reason = o.finish_reason
							}
							if dec.clipper.matched_stop.len > 0 {
								stop_hit = true
								matched_stop = dec.clipper.matched_stop
							}
						}
						break
					}
				}
				if done || !write_ok || (params.max_tokens > 0 && emitted_cnt >= params.max_tokens) {
					break
				}
				if !found {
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
						break
					}
					miss_spins++
					if miss_spins > 1000000 {
						break
					}
				} else {
					miss_spins = 0
				}
			}
		}
	}

	flushed := parser.flush()
	for d in flushed {
		if _ := d.tool_call {
			has_tools = true
		}
		if emitted_cnt == 0 {
			if d.content.len > 0 {
				fallback_tok_cnt += h.encode_prompt(d.content).len
			}
			if d.reasoning.len > 0 {
				fallback_tok_cnt += h.encode_prompt(d.reasoning).len
			}
		}
		if write_ok && !on_delta(d) {
			write_ok = false
		}
	}

	comp_toks := if emitted_cnt > 0 { emitted_cnt } else { fallback_tok_cnt }
	now_ns := time.sys_mono_now()
	total_ms := f64(now_ns - t_start) / 1e6
	mut dec_ms := f64(now_ns - t_dec_start) / 1e6
	if comp_toks == 0 {
		ttft_ms = total_ms
		dec_ms = 0.0
	}
	rejected := if prop_sum > acc_sum { prop_sum - acc_sum } else { 0 }

	h.metrics.mu.@lock()
	h.metrics.completion_tokens_total += u64(comp_toks)
	h.metrics.ttft_ms_sum += ttft_ms
	h.metrics.ttft_samples++
	h.metrics.decode_ms_sum += dec_ms
	h.metrics.last_prefill_tokens = prompt_ids.len
	h.metrics.last_prefill_ms = ttft_ms
	h.metrics.last_prefill_tps = if ttft_ms > 0.0 { f64(prompt_ids.len) / (ttft_ms / 1000.0) } else { 0.0 }
	h.metrics.last_decode_tokens = comp_toks
	h.metrics.last_decode_ms = dec_ms
	h.metrics.last_decode_tps = if dec_ms > 0.0 { f64(comp_toks) / (dec_ms / 1000.0) } else { 0.0 }
	h.metrics.last_ttft_ms = ttft_ms
	if res_from_hook {
		h.metrics.hook_accepted_draft += u64(acc_sum)
		h.metrics.hook_proposed_draft += u64(prop_sum)
		h.metrics.hook_gs_hits += u64(hook_gs_hits)
		h.metrics.hook_gs_lookups += u64(hook_gs_lookups)
		h.metrics.hook_gdn_discards += u64(hook_gdn_discards)
	}
	if ff_chunks_cnt > 0 {
		h.metrics.tpl_ff_chunks += u64(ff_chunks_cnt)
		h.metrics.tpl_ff_tokens += u64(ff_tokens_cnt)
	}
	h.metrics.mu.unlock()
	tpot_stream_s := if comp_toks > 1 && dec_ms > 0.0 {
		(dec_ms / 1000.0) / f64(comp_toks - 1)
	} else {
		-1.0
	}
	mut p3_st := p3_compat_state()
	p3_st.observe_vllm_latency(ttft_ms / 1000.0, tpot_stream_s)

	finish_reason := if fin_reason == 'error' || fin_reason == 'fault' {
		fin_reason
	} else if !write_ok {
		'cancelled'
	} else if has_tools {
		'tool_calls'
	} else if stop_hit {
		'stop'
	} else if comp_toks >= params.max_tokens && params.max_tokens > 0 {
		'length'
	} else {
		fin_reason
	}
	h.fwd_state.mu.@lock()
	cap.timings = build_request_timings(prompt_ids.len, cached_prefix, ttft_ms, comp_toks, dec_ms,
		ttft_ms, total_ms)
	h.fwd_state.mu.unlock()
	dec_tps_rec := if dec_ms > 0.0 { f64(comp_toks) / (dec_ms / 1000.0) } else { 0.0 }
	h.record_recent_request(prompt_ids.len, comp_toks, ttft_ms, dec_tps_rec, finish_reason)
	return prompt_ids.len, comp_toks, acc_sum, rejected, finish_reason, esv_step, matched_stop, cached_prefix
}
