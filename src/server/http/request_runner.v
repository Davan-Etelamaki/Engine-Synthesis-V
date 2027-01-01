module http

import contracts
import scheduler
import server.admin
import server.infra
import server.protocols.anthropic
import server.web_tools
import time

pub fn resolve_thinking_budget_controller(explicit_budget int, reasoning_effort string, max_tokens int, answer_temp f32, enable_thinking bool) (bool, scheduler.ThinkingBudgetController) {
	has_cfg, cfg, eff_enable := anthropic.resolve_thinking_budget_config(explicit_budget,
		reasoning_effort, max_tokens, answer_temp, enable_thinking)
	if !has_cfg {
		return false, scheduler.ThinkingBudgetController{}
	}
	return true, scheduler.new_thinking_budget_controller_from_config(cfg, eff_enable)
}

// Incremental streaming variant of run_scheduled_request_opts.
// Calls on_start(prompt_tokens) once the request is admitted (before any token
// is generated) and invokes on_delta(d) immediately as each step frame arrives
// from the OwnerLoop out-channel (or step_batch in toggle-off mode).
fn (mut h Handler) stream_scheduled_request_opts(prompt string, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras &infra.RequestForwardExtras, on_start fn (int) bool, on_delta fn (contracts.StreamDelta) bool) (int, int, int, int, string, int) {
	p, c, a, r, f, s, _, _ := h.stream_scheduled_request_with_cache(prompt, params, loop_dec, ban_eos,
		tools_json, response_format_json, extras, on_start, on_delta)
	return p, c, a, r, f, s
}

pub fn (mut h Handler) stream_scheduled_request_with_cache(prompt string, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras &infra.RequestForwardExtras, on_start fn (int) bool, on_delta fn (contracts.StreamDelta) bool) (int, int, int, int, string, int, string, int) {
	t_start := time.sys_mono_now()
	prompt_ids := if extras.override_prompt_ids.len > 0 {
		extras.override_prompt_ids
	} else {
		h.encode_prompt(prompt)
	}

	mut tpl_ctrl := scheduler.DynamicTemplateController{}
	mut has_tpl := false
	if tools_json.len > 0 || response_format_json.len > 0 {
		if tc := admin.build_template_controller(tools_json, response_format_json, loop_dec.enable_thinking) {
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
	mut esv_step := -1
	mut owner_ch := chan scheduler.StepOutput{}
	cfg_snap := h.cfg_store.snapshot()
	ps := if cfg_snap.page_size > 0 { cfg_snap.page_size } else { 256 }
	radix_tokens := build_request_radix_tokens(prompt_ids, extras.image_spans)
	bypass_mm_cache := admin.should_bypass_prefix_cache_for_model(extras.image_spans, h.opts.model) || extras.guest_request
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
	mut cap := if extras.capture != unsafe { nil } {
		unsafe { &JobCapture(extras.capture) }
	} else {
		&JobCapture{}
	}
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
		prompt_has_cjk:         extras.prompt_has_cjk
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
	req_grammar_hash := if extras.grammar_src.len > 0 {
		web_tools.fnv1a_u64(extras.grammar_src)
	} else {
		u64(0)
	}
	req_model_fp_hash := h.namespace_hash
	mut req_stop_hash := u64(0xcbf29ce484222325)
	for sid in stop_ids {
		req_stop_hash = (req_stop_hash ^ u64(sid)) * 0x100000001b3
	}
	resp_cache_params := contracts.GreedyResponseParams{
		temperature:     params.temperature
		top_p:           params.top_p
		top_k:           params.top_k
		min_p:           params.min_p
		rep_penalty:     params.repetition_penalty
		freq_penalty:    params.frequency_penalty
		pres_penalty:    params.presence_penalty
		max_tokens:      budget.effective_max_output
		seed:            if params.seed >= 0 { i64(params.seed) } else { i64(0) }
		grammar_hash:    req_grammar_hash
		model_fp_hash:   req_model_fp_hash
		stop_words_hash: req_stop_hash
		enable_thinking: loop_dec.enable_thinking
		loop_passes:     loop_dec.passes
	}
	can_use_resp_cache := h.opts.infer_fn == none && h.pt != unsafe { nil }
		&& h.pt.response_cache.capacity > 0 && scheduler.is_deterministic_greedy(resp_cache_params)
		&& tools_json.len == 0 && response_format_json.len == 0 && extras.image_spans.len == 0
		&& !extras.want_logprobs && extras.prompt_logprobs_n == 0 && extras.logit_bias.len == 0
		&& extras.candidate_token_ids.len == 0 && extras.weight_edits.len == 0
		&& !extras.guest_request && extras.n_branches <= 1 && extras.best_of <= 1
		&& extras.min_tokens <= 0 && !extras.is_decision_only && !extras.is_extraction
		&& !bypass_mm_cache && prompt_ids.len > 0
	mut resp_cache_out_toks := []u32{}
	if can_use_resp_cache {
		mut rc_hit := false
		mut rc_entry := contracts.ResponseCacheEntry{}
		if via_owner {
			mut pt_rc := h.pt
			mut hit_flag_ptr := &rc_hit
			mut entry_ptr := &rc_entry
			h.owner.run_barrier(fn [mut pt_rc, prompt_ids, resp_cache_params, mut hit_flag_ptr, mut entry_ptr] () {
				if e := pt_rc.response_cache.get(prompt_ids, &resp_cache_params) {
					unsafe {
						*hit_flag_ptr = true
						*entry_ptr = e
					}
				}
			})
		} else {
			h.mu.@lock()
			if e := h.pt.response_cache.get(prompt_ids, &resp_cache_params) {
				rc_hit = true
				rc_entry = e
			}
			h.mu.unlock()
		}
		if rc_hit {
			if on_start(prompt_ids.len) {
				if rc_entry.output_tokens.len > 0 {
					decoded := if tk := h.tok { tk.decode(rc_entry.output_tokens) } else { '' }
					if decoded.len > 0 {
						_ = on_delta(contracts.StreamDelta{
							content: decoded
						})
					}
				}
			}
			total_ms_hit := f64(time.sys_mono_now() - t_start) / 1e6
			h.fwd_state.mu.@lock()
			cap.timings = build_request_timings(prompt_ids.len, prompt_ids.len, total_ms_hit,
				rc_entry.output_tokens.len, 0.0, total_ms_hit, total_ms_hit)
			h.fwd_state.mu.unlock()
			h.record_recent_request(prompt_ids.len, rc_entry.output_tokens.len, total_ms_hit, 0.0,
				rc_entry.finish_reason)
			return prompt_ids.len, rc_entry.output_tokens.len, 0, 0, rc_entry.finish_reason, esv_step, '', prompt_ids.len
		}
	}
	req := scheduler.SubmitReq{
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
		grammar_hash:         req_grammar_hash
		model_fp_hash:        req_model_fp_hash
		want_logprobs:        extras.want_logprobs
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
		mut cp := h.infra_st.ensure_cancel_pipe('stream_scheduled_request_with_cache')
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
		return prompt_ids.len, 0, 0, 0, 'overloaded', esv_step, '', cached_prefix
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
			return prompt_ids.len, 0, 0, 0, 'error', esv_step, '', cached_prefix
		}
	}
	defer {
		if mm_req_id > 0 {
			h.release_multimodal_request_rows(mm_req_id)
		}
	}

	mut write_ok := on_start(prompt_ids.len)
	if !write_ok && via_owner && job_id >= 0 && !cancel_sent {
		cancel_sent = true
		if h.infra_st.cancel_pipe != unsafe { nil } && cancel_epoch > 0 {
			h.infra_st.cancel_pipe.signal_cancel(job_id, cancel_epoch)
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

	keepalive_ns := h.infra_st.sse_keepalive_ns()
	mut prefill_last_ka_ns := time.sys_mono_now()
	mut prefill_err := ''
	mut prefill_outs := []scheduler.StepOutput{}
	if job_id >= 0 && !via_owner && write_ok {
		for {
			if (h.infra_st.cancel_pipe != unsafe { nil } && cancel_epoch > 0
				&& h.infra_st.cancel_pipe.is_cancelled(job_id, cancel_epoch))
				|| h.check_request_disconnected(extras) {
				write_ok = false
				if h.infra_st.cancel_pipe != unsafe { nil } && cancel_epoch > 0 {
					h.infra_st.cancel_pipe.signal_cancel(job_id, cancel_epoch)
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
				processed := if prompt_ids.len > rem_prompt {
					prompt_ids.len - rem_prompt
				} else {
					0
				}
				if mm_req_id > 0 {
					if !h.consume_multimodal_rows_progress(extras.image_spans, mm_req_id,
						processed, mut mm_consumed) {
						write_ok = false
						if h.infra_st.cancel_pipe != unsafe { nil } && cancel_epoch > 0 {
							h.infra_st.cancel_pipe.signal_cancel(job_id, cancel_epoch)
						}
						break
					}
				}
				if prog_cb := extras.on_progress {
					if !prog_cb(processed, prompt_ids.len, cached_prefix) {
						write_ok = false
						if h.infra_st.cancel_pipe != unsafe { nil } && cancel_epoch > 0 {
							h.infra_st.cancel_pipe.signal_cancel(job_id, cancel_epoch)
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
							if h.infra_st.cancel_pipe != unsafe { nil } && cancel_epoch > 0 {
								h.infra_st.cancel_pipe.signal_cancel(job_id, cancel_epoch)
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
	mut parser := if h.opts.infer_fn != none || tools_json.len > 0 {
		scheduler.new_streaming_tool_parser()
	} else {
		scheduler.StreamParser{ has_tools: false, stream_tool_deltas: true }
	}
	parser.in_think = (prompt.ends_with('<think>\n') || prompt.ends_with('<think>')
		|| prompt.ends_with('[THINK]\n') || prompt.ends_with('[THINK]'))
		&& !prompt.ends_with('</think>') && !prompt.ends_with('[/THINK]')
	mut stop_parser := infra.new_bounded_stream_holdback_parser(infra.StreamHoldbackConfig{
		think_start: ''
		think_end:   ''
		tool_start:  ''
		stop_strs:   params.stop
	})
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
			res := hook(prompt_ids, *params, loop_dec)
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
					if has_tpl && !has_gbnf {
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
							ff_clipped := clipper.feed(ff)
							if ff_clipped.len > 0 {
								ff_deltas := parser.feed(ff_clipped)
								for fd in ff_deltas {
									if _ := fd.tool_call {
										has_tools = true
									}
									if !on_delta(fd) {
										write_ok = false
										break
									}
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
		mut detok_mgr_val := infra.new_stream_detokenize_manager()
		mut detok_mgr := &detok_mgr_val
		detok_uid := 'stream-${job_id}'
		vocab_for_detok := h.vocab_strs
		detok := fn [mut detok_mgr, detok_uid, vocab_for_detok, tok_cp] (toks []u32) string {
			if vocab_for_detok.len > 0 {
				return detok_mgr.feed_tokens(detok_uid, toks, vocab_for_detok)
			}
			if tk := tok_cp {
				return tk.decode(toks)
			}
			return ''
		}
		mut dec := scheduler.new_stream_decoder(job_id, []string{})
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
			if (h.infra_st.cancel_pipe != unsafe { nil } && cancel_epoch > 0
				&& h.infra_st.cancel_pipe.is_cancelled(job_id, cancel_epoch))
				|| h.check_request_disconnected(extras) {
				write_ok = false
				fin_reason = 'cancelled'
				if h.infra_st.cancel_pipe != unsafe { nil } && cancel_epoch > 0 {
					h.infra_st.cancel_pipe.signal_cancel(job_id, cancel_epoch)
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
							if h.infra_st.cancel_pipe != unsafe { nil } && cancel_epoch > 0 {
								h.infra_st.cancel_pipe.signal_cancel(job_id, cancel_epoch)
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
				h.metrics.last_prefill_tps = if ttft_ms > 0.0 {
					f64(prompt_ids.len) / (ttft_ms / 1000.0)
				} else {
					0.0
				}
				h.metrics.last_ttft_ms = ttft_ms
				h.metrics.publish_snapshot_locked()
				h.metrics.mu.unlock()
				if mm_req_id > 0 {
					if !h.consume_multimodal_rows_progress(extras.image_spans, mm_req_id,
						prompt_ids.len, mut mm_consumed) {
						write_ok = false
						fin_reason = 'error'
						if !cancel_sent {
							cancel_sent = true
							h.owner.cancel(job_id)
						}
					}
				}
			}
			fo := dec.on_step(frame, detok)
			if fo.error_msg.len > 0 {
				eprintln('[engine-synthesis] job=${job_id} stream frame error: ${fo.error_msg}')
			}
			if fo.content.len > 0 && !capped && write_ok {
				mut feed_text := fo.content
				sbh := stop_parser.feed(fo.content)
				feed_text = sbh.content
				if sbh.stopped {
					stop_hit = true
					fin_reason = 'stop'
					if matched_stop.len == 0 {
						matched_stop = sbh.matched_stop
					}
					if !cancel_sent {
						cancel_sent = true
						if h.owner != unsafe { nil } {
							h.owner.cancel(job_id)
						} else if h.sched != unsafe { nil } {
							h.mu.@lock()
							h.sched.cancel_request(job_id)
							h.mu.unlock()
						}
					}
				}
				step_deltas := parser.feed(feed_text)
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
			if can_use_resp_cache && frame.new_tokens.len > 0 {
				for nt in frame.new_tokens {
					if nt !in stop_ids {
						resp_cache_out_toks << nt
					}
				}
			}
			acc_sum += frame.accepted_drafts
			prop_sum += frame.proposed_drafts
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
		flushed_utf8 := detok_mgr.flush(detok_uid)
		if flushed_utf8.len > 0 && write_ok && !capped && !stop_parser.stopped {
			sbh := stop_parser.feed(flushed_utf8)
			if sbh.stopped {
				stop_hit = true
				fin_reason = 'stop'
				if matched_stop.len == 0 {
					matched_stop = sbh.matched_stop
				}
				if !cancel_sent {
					cancel_sent = true
					if h.owner != unsafe { nil } {
						h.owner.cancel(job_id)
					} else if h.sched != unsafe { nil } {
						h.mu.@lock()
						h.sched.cancel_request(job_id)
						h.mu.unlock()
					}
				}
			}
			for d in parser.feed(sbh.content) {
				if _ := d.tool_call {
					has_tools = true
				}
				if !on_delta(d) {
					write_ok = false
					fin_reason = 'cancelled'
					break
				}
			}
		}
		detok_mgr.discard(detok_uid)
		if vocab_for_detok.len > 0 && detok_mgr.active_count() != 0 {
			eprintln('[engine-synthesis] job=${job_id} stream detokenize state leak detected active=${detok_mgr.active_count()}')
		}
	} else if has_sched_fwd && job_id >= 0 && write_ok {
		if prefill_err.len > 0 {
			eprintln('[engine-synthesis] job=${job_id} prefill step_batch error: ${prefill_err}')
			fin_reason = 'error'
		} else {
			mut miss_spins := 0
			tok_cp := h.tok
			mut detok_mgr_val := infra.new_stream_detokenize_manager()
			mut detok_mgr := &detok_mgr_val
			detok_uid := 'stream-${job_id}'
			vocab_for_detok := h.vocab_strs
			detok := fn [mut detok_mgr, detok_uid, vocab_for_detok, tok_cp] (toks []u32) string {
				if vocab_for_detok.len > 0 {
					return detok_mgr.feed_tokens(detok_uid, toks, vocab_for_detok)
				}
				if tk := tok_cp {
					return tk.decode(toks)
				}
				return ''
			}
			mut dec := scheduler.new_stream_decoder(job_id, []string{})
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
				if can_use_resp_cache && filtered.len > 0 {
					resp_cache_out_toks << filtered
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
					mut feed_text := fo.content
					sbh := stop_parser.feed(fo.content)
					feed_text = sbh.content
					if sbh.stopped {
						stop_hit = true
						fin_reason = 'stop'
						if matched_stop.len == 0 {
							matched_stop = sbh.matched_stop
						}
						if !cancel_sent {
							cancel_sent = true
							if h.owner != unsafe { nil } {
								h.owner.cancel(job_id)
							} else if h.sched != unsafe { nil } {
								h.mu.@lock()
								h.sched.cancel_request(job_id)
								h.mu.unlock()
							}
						}
					}
					step_deltas := parser.feed(feed_text)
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
				if fo.finished || o.finished || !write_ok || stop_parser.stopped {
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
				if (h.infra_st.cancel_pipe != unsafe { nil } && cancel_epoch > 0
					&& h.infra_st.cancel_pipe.is_cancelled(job_id, cancel_epoch))
					|| h.check_request_disconnected(extras) {
					write_ok = false
					fin_reason = 'cancelled'
					if h.infra_st.cancel_pipe != unsafe { nil } && cancel_epoch > 0 {
						h.infra_st.cancel_pipe.signal_cancel(job_id, cancel_epoch)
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
						mut filtered := []u32{cap: o.new_tokens.len}
						for nt in o.new_tokens {
							if nt !in stop_ids {
								filtered << nt
							}
						}
						if can_use_resp_cache && filtered.len > 0 {
							resp_cache_out_toks << filtered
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
							mut feed_text := fo.content
							sbh := stop_parser.feed(fo.content)
							feed_text = sbh.content
							if sbh.stopped {
								stop_hit = true
								fin_reason = 'stop'
								if matched_stop.len == 0 {
									matched_stop = sbh.matched_stop
								}
								if !cancel_sent {
									cancel_sent = true
									if h.owner != unsafe { nil } {
										h.owner.cancel(job_id)
									} else if h.sched != unsafe { nil } {
										h.mu.@lock()
										h.sched.cancel_request(job_id)
										h.mu.unlock()
									}
								}
							}
							step_deltas := parser.feed(feed_text)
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
						if fo.finished || o.finished || stop_parser.stopped {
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
			flushed_utf8 := detok_mgr.flush(detok_uid)
			if flushed_utf8.len > 0 && write_ok && !stop_parser.stopped {
				sbh := stop_parser.feed(flushed_utf8)
				if sbh.stopped {
					stop_hit = true
					fin_reason = 'stop'
					if matched_stop.len == 0 {
						matched_stop = sbh.matched_stop
					}
					if !cancel_sent {
						cancel_sent = true
						if h.owner != unsafe { nil } {
							h.owner.cancel(job_id)
						} else if h.sched != unsafe { nil } {
							h.mu.@lock()
							h.sched.cancel_request(job_id)
							h.mu.unlock()
						}
					}
				}
				for d in parser.feed(sbh.content) {
					if _ := d.tool_call {
						has_tools = true
					}
					if !on_delta(d) {
						write_ok = false
						break
					}
				}
			}
			detok_mgr.discard(detok_uid)
			if vocab_for_detok.len > 0 && detok_mgr.active_count() != 0 {
				eprintln('[engine-synthesis] job=${job_id} stream detokenize state leak detected active=${detok_mgr.active_count()}')
			}
		}
	}

	if !stop_parser.stopped {
		sbf := stop_parser.flush()
		if sbf.content.len > 0 {
			for d in parser.feed(sbf.content) {
				if _ := d.tool_call {
					has_tools = true
				}
				if write_ok && !on_delta(d) {
					write_ok = false
				}
			}
		}
	}
	if mm_req_id > 0 {
		if !h.consume_multimodal_rows_progress(extras.image_spans, mm_req_id, prompt_ids.len,
			mut mm_consumed) {
			eprintln('[engine-synthesis] job=${job_id} final multimodal consume failed')
			fin_reason = 'error'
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
	h.metrics.publish_snapshot_locked()
	h.metrics.mu.unlock()
	tpot_stream_s := if comp_toks > 1 && dec_ms > 0.0 {
		(dec_ms / 1000.0) / f64(comp_toks - 1)
	} else {
		-1.0
	}
	mut p3_st := admin.p3_compat_state(mut h.admin_st)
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
	if job_id >= 0 {
		h.register_pinned_sys_pages(job_id, prompt_ids, extras)
		h.capture_draft_window_for_job(job_id, prompt_ids, ps)
	}
	if can_use_resp_cache && write_ok && (finish_reason == 'stop' || finish_reason == 'length') {
		if resp_cache_out_toks.len > 0 {
			cached_out := resp_cache_out_toks.clone()
			if via_owner {
				mut pt_rc := h.pt
				h.owner.run_barrier(fn [mut pt_rc, prompt_ids, resp_cache_params, cached_out, finish_reason] () {
					_ = pt_rc.response_cache.put(prompt_ids, &resp_cache_params, cached_out,
						finish_reason)
				})
			} else {
				h.mu.@lock()
				_ = h.pt.response_cache.put(prompt_ids, &resp_cache_params, cached_out,
					finish_reason)
				h.mu.unlock()
			}
		}
	}
	return prompt_ids.len, comp_toks, acc_sum, rejected, finish_reason, esv_step, matched_stop, cached_prefix
}

// capture_draft_window_for_job snapshots the job's draft window while the scheduler
// still owns the slot (inside owner.run_barrier or under h.mu) so a concurrent request
// cannot be reassigned the same GDN slot and have its hidden states captured under this
// job's prompt_ids.
pub fn (mut h Handler) capture_draft_window_for_job(job_id int, prompt_ids []u32, ps int) {
	if job_id < 0 || h.draft_windows == unsafe { nil } || h.sched == unsafe { nil } {
		return
	}
	mut dw := h.draft_windows
	mut sched_ref := h.sched
	if h.owner != unsafe { nil } {
		h.owner.run_barrier(fn [sched_ref, mut dw, job_id, prompt_ids, ps] () {
			for j in sched_ref.jobs {
				if j.id == job_id {
					if j.gdn_slot >= 0 {
						if !dw.capture_for_slot(j.gdn_slot, prompt_ids, ps) {
							eprintln('[engine-synthesis] warning: draft window capture skipped slot=${j.gdn_slot} job=${job_id} page=${ps}')
						}
					}
					break
				}
			}
		})
	} else {
		h.mu.@lock()
		for j in sched_ref.jobs {
			if j.id == job_id {
				if j.gdn_slot >= 0 {
					if !dw.capture_for_slot(j.gdn_slot, prompt_ids, ps) {
						eprintln('[engine-synthesis] warning: draft window capture skipped slot=${j.gdn_slot} job=${job_id} page=${ps}')
					}
				}
				break
			}
		}
		h.mu.unlock()
	}
}
