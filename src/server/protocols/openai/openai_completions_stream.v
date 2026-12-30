module openai

import contracts
import json2
import net
import net.http
import server.infra
import server.protocols.shared
import server.security
import server.wire
import strings
import time
import tokenizer

fn parse_completions_prompts(req_map map[string]json2.Any) ![]string {
	p_any := req_map['prompt'] or {
		return error('Missing required parameter: prompt')
	}
	match p_any {
		string {
			return [p_any]
		}
		[]json2.Any {
			if p_any.len == 0 {
				return error('prompt array must be non-empty')
			}
			if p_any.len > 16 {
				return error('prompt array must contain at most 16 items')
			}
			mut out := []string{cap: p_any.len}
			for item in p_any {
				match item {
					string {
						out << item
					}
					else {
						return error('prompt array items must be strings')
					}
				}
			}
			return out
		}
		else {
			return error('prompt must be a string or an array of strings')
		}
	}
}

fn parse_completions_suffix(req_map map[string]json2.Any) !string {
	sf := req_map['suffix'] or { return '' }
	match sf {
		string { return sf }
		json2.Null { return '' }
		else { return error('suffix must be a string') }
	}
}

pub fn parse_completions_zero_max_tokens(req_map map[string]json2.Any) !bool {
	mt := req_map['max_tokens'] or {
		req_map['max_new_tokens'] or { return false }
	}
	if mt is json2.Null {
		return false
	}
	v := infra.parse_strict_int_any(mt) or { return error('max_tokens must be an integer') }
	if v < 0 {
		return error('max_tokens must be >= 0')
	}
	return v == 0
}

pub fn handle_completions(mut ctx OpenAiProtocolState, req http.Request) http.Response {
	if req.method != .post {
		return wire.err_resp(.method_not_allowed, 'Method not allowed', 'method_not_allowed')
	}
	cfg := ctx.cfg_store.snapshot()
	raw_req_map := wire.decode_json_object(req.data) or {
		return wire.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	mut req_map := infra.unpack_extra_body(raw_req_map)
	ctx.prepare_server_tools_and_guards(mut req_map, 'chat', '/v1/completions')

	prompts := parse_completions_prompts(req_map) or {
		return wire.err_resp(.bad_request, err.msg(), 'invalid_prompt')
	}
	suffix := parse_completions_suffix(req_map) or {
		return wire.err_resp(.bad_request, err.msg(), 'invalid_suffix')
	}
	zero_max_tokens := parse_completions_zero_max_tokens(req_map) or {
		return wire.err_resp(.bad_request, err.msg(), 'invalid_max_tokens')
	}
	echo := if ev := req_map['echo'] { !(ev is json2.Null) && ev.bool() } else { false }
	stream := if sv := req_map['stream'] { !(sv is json2.Null) && sv.bool() } else { false }
	req_loops := if lv := req_map['loop_passes'] {
		if lv is json2.Null { 0 } else { lv.int() }
	} else {
		0
	}
	mut req_cd := ?bool(none)
	if v := req_map['use_loop_cd'] {
		if !(v is json2.Null) {
			req_cd = v.bool()
		}
	}
	mut ban_eos := if bv := req_map['ban_eos_token'] {
		!(bv is json2.Null) && bv.bool()
	} else {
		false
	}
	logit_bias := ctx.parse_logit_bias_with_text(req_map)
	want_logprobs, top_logprobs := infra.parse_logprobs_opts(req_map)
	if logit_bias.len > 0 {
		stop_ids_check := ctx.cached_stop_ids(false)
		for sid in stop_ids_check {
			if bv := logit_bias[int(sid)] {
				if bv <= -100.0 {
					ban_eos = true
				}
			}
		}
	}
	_, _, _, _ := infra.parse_loopcd_overrides(req_map) or {
		return wire.err_resp(.bad_request, err.msg(), 'invalid_loopcd')
	}
	active_req_id := infra.resolve_request_id(ctx.req_id_state, req)
	req_cap := ctx.new_job_capture()
	parsed_extras := ctx.parse_request_budget_extras(req_map, logit_bias, want_logprobs, top_logprobs) or {
		return wire.err_resp(.bad_request, err.msg(), 'invalid_request_error')
	}
	fwd_extras := with_capture_and_media(&parsed_extras,
		req_cap.raw, []contracts.ImageEmbedSpan{}, []u32{})
	mut comp_extras := fwd_extras
	comp_extras.request_id = active_req_id
	n_choices := if fwd_extras.n_branches > 1 { fwd_extras.n_branches } else { 1 }
	if n_choices > 16 {
		return wire.err_resp(.bad_request, 'n must be in 1..16', 'invalid_n')
	}
	if prompts.len * n_choices > 16 {
		return wire.err_resp(.bad_request, 'prompt count * n must be <= 16', 'invalid_n')
	}
	if fwd_extras.best_of > 16 {
		return wire.err_resp(.bad_request, 'best_of must be in 1..16', 'invalid_best_of')
	}
	if fwd_extras.best_of > 1 && stream {
		return wire.err_resp(.bad_request, 'best_of > 1 is not supported with stream=true', 'invalid_request_error')
	}
	if fwd_extras.best_of > 1 && fwd_extras.best_of < n_choices {
		return wire.err_resp(.bad_request, 'best_of must be >= n', 'invalid_request_error')
	}
	best_of_n := if fwd_extras.best_of > n_choices { fwd_extras.best_of } else { n_choices }
	mut include_usage := true
	if so := req_map['stream_options'] {
		if so is map[string]json2.Any {
			if iu := so['include_usage'] {
				if !(iu is json2.Null) {
					include_usage = iu.bool()
				}
			}
		}
	}
	comp_prompt_toks := if prompts.len > 0 { ctx.encode_prompt(prompts[0]).len } else { 0 }
	ctx.apply_request_guest_and_sys_policy(mut comp_extras, req, comp_prompt_toks, 0, false)
	params := infra.parse_sampler_params(req_map)
	tools_json, response_format_json := infra.extract_template_json(req_map)
	if ctx.resolve_loop_decision_fn == unsafe { nil } {
		return wire.err_resp(.service_unavailable, 'resolve_loop_decision_fn callback is not wired', 'callback_unwired')
	}
	loop_dec := ctx.resolve_loop_decision_fn(cfg.loop_passes, cfg.loop_passes > 1, false, req_loops, req_cd)

	req_id := ctx.next_req_id('cmpl')
	created := time.now().unix()
	model_name := (req_map['model'] or { json2.Any(cfg.served_name) }).str()

	mut total_prompt_toks := 0
	mut total_comp_toks := 0
	mut total_acc_pred := 0
	mut total_rej_pred := 0
	mut last_step := -1

	if stream {
		cmpl_pfx := 'data: {"id":${wire.jstr(req_id)},"object":"text_completion","created":${created},"model":${wire.jstr(model_name)},"choices":['
		mut sb := strings.new_builder(512)
		total_slots := prompts.len * n_choices
		mut slot_idx := 0
		for prompt in prompts {
			for ni := 0; ni < n_choices; ni++ {
				ci := slot_idx
				slot_idx++
				mut c_params := params
				if ni > 0 && c_params.seed >= 0 {
					c_params.seed += i64(ni)
				}
				mut deltas := []contracts.StreamDelta{}
				mut p_toks := 0
				mut c_toks := 0
				mut acc := 0
				mut rej := 0
				mut fin := 'length'
				mut lps := []infra.TokenLogprob{}
				if zero_max_tokens {
					p_toks = ctx.encode_prompt(prompt).len
				} else {
					d_res, pt, ct, ap, rp, fr, step, lp_res, _ := ctx.run_scheduled_request_with_meta(prompt,
						&c_params, loop_dec, ban_eos, tools_json, response_format_json, &comp_extras)
					if fr == 'overloaded' {
						return wire.err_resp(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded')
					}
					deltas = d_res.clone()
					p_toks = pt
					c_toks = ct
					acc = ap
					rej = rp
					fin = fr
					last_step = step
					lps = lp_res.clone()
				}
				total_prompt_toks += p_toks
				total_comp_toks += c_toks
				total_acc_pred += acc
				total_rej_pred += rej
				if echo && prompt.len > 0 {
					sb.write_string('${cmpl_pfx}{"index":${ci},"text":${wire.jstr(prompt)},"finish_reason":null}]}\n\n')
				}
				mut last_txt_idx := -1
				for di, d in deltas {
					if d.reasoning.len + d.content.len > 0 {
						last_txt_idx = di
					}
				}
				mut lp_cursor := 0
				for di, d in deltas {
					if d.error_code.len > 0 {
						safe_code := sanitize_stream_error_code(d.error_code)
						eprintln('[openai] err=stream_delta_error path=/v1/completions code=${safe_code} req_id=${req_id}')
						return wire.err_resp(.bad_gateway, 'Stream parser error: ${safe_code}', safe_code)
					}
					chunk_txt := d.reasoning + d.content
					if chunk_txt.len > 0 {
						mut lp_part := ''
						if want_logprobs {
							step_lps, next_cur := slice_real_logprobs_for_chunk(mut ctx, lps, lp_cursor, chunk_txt, di == last_txt_idx)
							lp_cursor = next_cur
							if step_lps.len > 0 {
								lp_part = ',"logprobs":${format_completion_logprobs_json(mut ctx, step_lps, top_logprobs)}'
							}
						}
						sb.write_string('${cmpl_pfx}{"index":${ci},"text":${wire.jstr(chunk_txt)}${lp_part},"finish_reason":null}]}\n\n')
					}
				}
				if suffix.len > 0 {
					sb.write_string('${cmpl_pfx}{"index":${ci},"text":${wire.jstr(suffix)},"finish_reason":null}]}\n\n')
				}
				if slot_idx < total_slots || !include_usage {
					sb.write_string('${cmpl_pfx}{"index":${ci},"text":"","finish_reason":${wire.jstr(fin)}}]}\n\n')
				} else {
					total_toks := total_prompt_toks + total_comp_toks
					sb.write_string('${cmpl_pfx}{"index":${ci},"text":"","finish_reason":${wire.jstr(fin)}}],"usage":{"prompt_tokens":${total_prompt_toks},"completion_tokens":${total_comp_toks},"total_tokens":${total_toks},"accepted_prediction_tokens":${total_acc_pred},"rejected_prediction_tokens":${total_rej_pred}}}\n\n')
				}
			}
		}
		sb.write_string('data: [DONE]\n\n')
		budget := ctx.compute_budget_for_request(total_prompt_toks, &params, false, &fwd_extras)
		return with_openai_budget_headers(wire.with_step_header(infra.text_resp(.ok, 'text/event-stream', sb.str()), last_step), budget)
	}

	mut choices_json := []string{cap: prompts.len * n_choices}
	mut rank_extras := comp_extras
	if best_of_n > n_choices && !rank_extras.want_logprobs {
		rank_extras = infra.RequestForwardExtras{
			...comp_extras
			want_logprobs: true
		}
	}
	for pi, prompt in prompts {
		mut cand_texts := []string{cap: best_of_n}
		mut cand_fins := []string{cap: best_of_n}
		mut cand_lps := [][]infra.TokenLogprob{cap: best_of_n}
		mut cand_scores := []f64{cap: best_of_n}
		mut cand_order := []int{cap: best_of_n}
		for bi := 0; bi < best_of_n; bi++ {
			mut c_params := params
			if bi > 0 && c_params.seed >= 0 {
				c_params.seed += i64(bi)
			}
			mut deltas := []contracts.StreamDelta{}
			mut p_toks := 0
			mut c_toks := 0
			mut acc := 0
			mut rej := 0
			mut fin := 'length'
			mut lps := []infra.TokenLogprob{}
			if zero_max_tokens {
				p_toks = ctx.encode_prompt(prompt).len
			} else {
				d_res, pt, ct, ap, rp, fr, step, lp_res, _ := ctx.run_scheduled_request_with_meta(prompt,
					&c_params, loop_dec, ban_eos, tools_json, response_format_json, &rank_extras)
				if fr == 'overloaded' {
					return wire.err_resp(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded')
				}
				deltas = d_res.clone()
				p_toks = pt
				c_toks = ct
				acc = ap
				rej = rp
				fin = fr
				last_step = step
				lps = lp_res.clone()
			}
			total_prompt_toks += p_toks
			total_comp_toks += c_toks
			total_acc_pred += acc
			total_rej_pred += rej
			mut txt_sb := strings.new_builder(256)
			if echo {
				txt_sb.write_string(prompt)
			}
			for d in deltas {
				if d.error_code.len > 0 {
					safe_code := sanitize_stream_error_code(d.error_code)
					eprintln('[openai] err=stream_delta_error path=/v1/completions code=${safe_code} req_id=${req_id}')
					return wire.err_resp(.bad_gateway, 'Stream parser error: ${safe_code}', safe_code)
				}
				txt_sb.write_string(d.reasoning)
				txt_sb.write_string(d.content)
			}
			if suffix.len > 0 {
				txt_sb.write_string(suffix)
			}
			mut score := f64(0.0)
			for lp in lps {
				score += f64(infra.sanitize_f32(lp.logprob))
			}
			cand_order << bi
			cand_texts << txt_sb.str()
			cand_fins << fin
			cand_lps << lps
			cand_scores << score
		}
		if best_of_n > n_choices {
			for a := 0; a < cand_order.len; a++ {
				for b := a + 1; b < cand_order.len; b++ {
					if cand_scores[cand_order[b]] > cand_scores[cand_order[a]] {
						tmp := cand_order[a]
						cand_order[a] = cand_order[b]
						cand_order[b] = tmp
					}
				}
			}
		}
		for ni := 0; ni < n_choices; ni++ {
			pick := cand_order[ni]
			txt_str := cand_texts[pick]
			lps := cand_lps[pick]
			fin := cand_fins[pick]
			lp_field := if want_logprobs {
				',"logprobs":${format_completion_logprobs_json(mut ctx, lps, top_logprobs)}'
			} else {
				''
			}
			choice_idx := pi * n_choices + ni
			choices_json << '{"index":${choice_idx},"text":${wire.jstr(txt_str)}${lp_field},"finish_reason":${wire.jstr(fin)}}'
		}
	}
	total_toks := total_prompt_toks + total_comp_toks
	plp_field := if fwd_extras.prompt_logprobs_n > 0 {
		',"prompt_logprobs":${format_prompt_logprobs_json(mut ctx, req_cap.prompt_logprobs())}'
	} else {
		''
	}
	body := '{"id":${wire.jstr(req_id)},"object":"text_completion","created":${created},"model":${wire.jstr(model_name)},"choices":[${choices_json.join(',')}],"usage":{"prompt_tokens":${total_prompt_toks},"completion_tokens":${total_comp_toks},"total_tokens":${total_toks},"accepted_prediction_tokens":${total_acc_pred},"rejected_prediction_tokens":${total_rej_pred}},"timings":${req_cap.timings_json()}${plp_field}}'
	budget := ctx.compute_budget_for_request(total_prompt_toks, &params, false, &fwd_extras)
	return with_openai_budget_headers(wire.with_step_header(wire.json_resp(.ok, body), last_step), budget)
}

pub fn collect_stream_fallback_tool_calls_raw(mut ctx OpenAiProtocolState, raw_txt string, tools []tokenizer.ChatTool, finish_reason string, msgs []tokenizer.ChatMessage, req_map map[string]json2.Any, tool_choice_none bool, allow_parallel_tools bool, request_id string, path string) []contracts.ParsedToolCall {
	mut cap := infra.StreamFallbackCapture{}
	cap.append(raw_txt)
	return collect_stream_fallback_tool_calls(mut ctx, mut cap, tools, finish_reason, msgs,
		req_map, tool_choice_none, allow_parallel_tools, request_id, path)
}

pub fn collect_stream_fallback_tool_calls(mut ctx OpenAiProtocolState, mut capture infra.StreamFallbackCapture, tools []tokenizer.ChatTool, finish_reason string, msgs []tokenizer.ChatMessage, req_map map[string]json2.Any, tool_choice_none bool, allow_parallel_tools bool, request_id string, path string) []contracts.ParsedToolCall {
	if capture.truncated {
		_ = capture.take()
		if infra.structured_log_enabled_in(ctx.req_id_state, 'warn') {
			infra.log_structured_event_with_box(ctx.req_id_state, &infra.StructuredLogEvent{
				level:      'warn'
				event:      'stream_fallback_tool_call_truncated'
				request_id: request_id
				method:     'POST'
				path:       path
				status:     200
				stream:     true
				detail:     'fallback_capture_limit_exceeded'
			})
		}
		return []contracts.ParsedToolCall{}
	}
	if capture.len() == 0 {
		return []contracts.ParsedToolCall{}
	}
	raw_txt := capture.take()
	mut rec_tcs := []contracts.ParsedToolCall{}
	if tools.len > 0 {
		recent_tool_hist := shared.extract_recent_tool_history(msgs)
		rep_tcs, _, any_rep := infra.finalize_tool_calls_with_repair_with_hooks(ctx.tool_parser_hooks, rec_tcs, raw_txt, finish_reason, tools, recent_tool_hist)
		if any_rep {
			rec_tcs = rep_tcs.clone()
		}
	}
	if rec_tcs.len == 0 {
		_, _, wd_tcs := shared.apply_nonstream_wire_dialect(ctx.cognition_ops, req_map, raw_txt, '', true, tool_choice_none, allow_parallel_tools) or {
			eprintln('[openai] err=${err.msg()}')
			return []contracts.ParsedToolCall{}
		}
		if wd_tcs.len > 0 {
			rec_tcs = wd_tcs.clone()
		}
	}
	return rec_tcs
}

pub fn stream_chat_completions_map(mut ctx OpenAiProtocolState, raw_map map[string]json2.Any, mut conn net.TcpConn) {
	mut req_map := infra.unpack_extra_body(raw_map)
	ctx.prepare_server_tools_and_guards(mut req_map, 'chat', '/v1/chat/completions')
	cfg := ctx.cfg_store.snapshot()

	custom_tpl := default_chat_template(ctx, if cv := req_map['chat_template'] {
		if cv is json2.Null { '' } else { cv.str() }
	} else {
		''
	})
	req_loops := if lv := req_map['loop_passes'] {
		if lv is json2.Null { 0 } else { lv.int() }
	} else {
		0
	}
	mut req_cd := ?bool(none)
	if v := req_map['use_loop_cd'] {
		if !(v is json2.Null) {
			req_cd = v.bool()
		}
	}
	n_choices := if nv := req_map['n'] {
		if nv is json2.Null { 1 } else { nv.int() }
	} else {
		1
	}
	if n_choices < 1 || n_choices > 16 {
		infra.write_http_response_logged(mut conn, wire.err_resp(.bad_request, 'n must be in 1..16', 'invalid_n'), false, '/v1/chat/completions')
		return
	}
	mut ban_eos := if bv := req_map['ban_eos_token'] {
		!(bv is json2.Null) && bv.bool()
	} else {
		false
	}
	logit_bias := ctx.parse_logit_bias_with_text(req_map)
	want_logprobs, top_logprobs := infra.parse_logprobs_opts(req_map)
	if logit_bias.len > 0 {
		stop_ids_check := ctx.cached_stop_ids(false)
		for sid in stop_ids_check {
			if bv := logit_bias[int(sid)] {
				if bv <= -100.0 {
					ban_eos = true
				}
			}
		}
	}
	_, _, _, _ := infra.parse_loopcd_overrides(req_map) or {
		infra.write_http_response_logged(mut conn, wire.err_resp(.bad_request, err.msg(), 'invalid_loopcd'), false, '/v1/chat/completions')
		return
	}
	return_progress := wire.parse_return_progress_opt(req_map, '')
	mut fwd_extras := ctx.parse_request_budget_extras(req_map, logit_bias, want_logprobs, top_logprobs) or {
		infra.write_http_response_logged(mut conn, wire.err_resp(.bad_request, err.msg(), 'invalid_request_error'), false, '/v1/chat/completions')
		return
	}
	enable_think, preserve_think := shared.resolve_endpoint_thinking_flags(req_map,
		cfg.default_enable_thinking, fwd_extras.reasoning_effort)
	if fwd_extras.grammar_src.len > 0 {
		if ctx.cognition_ops.validate_gbnf_src == unsafe { nil } {
			infra.write_http_response_logged(mut conn, wire.err_resp(.service_unavailable, 'cognition_ops.validate_gbnf_src callback is not wired', 'callback_unwired'), false, '/v1/chat/completions')
			return
		}
		ctx.cognition_ops.validate_gbnf_src(fwd_extras.grammar_src) or {
			infra.write_http_response_logged(mut conn, wire.err_resp(.bad_request, 'Invalid GBNF grammar: ${err}', 'invalid_grammar'), false, '/v1/chat/completions')
			return
		}
	}
	mut include_usage := true
	if so_any := req_map['stream_options'] {
		if !(so_any is json2.Null) {
			som := so_any.as_map()
			if iu := som['include_usage'] {
				if !(iu is json2.Null) {
					include_usage = iu.bool()
				}
			}
		}
	}

	parallel_tool_calls := parse_parallel_tool_calls(req_map)
	mut msgs, media := infra.parse_messages_with_media_validated(req_map) or {
		code := if err.msg().starts_with('unsupported_feature:') {
			'unsupported_feature'
		} else {
			'invalid_multimodal_role'
		}
		infra.write_http_response(ctx.req_id_state, mut conn, wire.err_resp(.bad_request, err.msg(), code), false) or {
			eprintln('[server] stream_chat_completions error write failed: ${err}')
		}
		return
	}
	if ctx.canonicalize_chat_history_fn == unsafe { nil }
		|| ctx.canonicalize_tools_fn == unsafe { nil } {
		infra.write_http_response_logged(mut conn, wire.err_resp(.service_unavailable, 'canonicalization callbacks are not wired', 'callback_unwired'), false, '/v1/chat/completions')
		return
	}
	msgs, _ = ctx.canonicalize_chat_history_fn(msgs, '')
	mut tools := ctx.canonicalize_tools_fn(infra.parse_tools(req_map))
	apply_openai_tool_choice(req_map, mut tools, mut msgs) or {
		infra.write_http_response_logged(mut conn, wire.err_resp(.bad_request, err.msg(), 'invalid_tool_choice'), false, '/v1/chat/completions')
		return
	}
	if rf_any := req_map['response_format'] {
		if !(rf_any is json2.Null) {
			rfm := rf_any.as_map()
			rf_type := (rfm['type'] or { json2.Any('text') }).str()
			match rf_type {
				'text' {}
				'json_object' {
					msgs << tokenizer.ChatMessage{
						role:    'system'
						content: 'Respond with a valid JSON object only.'
					}
					if fwd_extras.grammar_src.len == 0 {
						gsrc, _ := validate_and_compile_response_format_grammar(ctx.cognition_ops, rf_type, rfm)
						if gsrc.len > 0 {
							fwd_extras = with_grammar_src(&fwd_extras, gsrc)
						}
					}
				}
				'json_schema' {
					gsrc, verr_opt := validate_and_compile_response_format_grammar(ctx.cognition_ops, rf_type, rfm)
					if verr := verr_opt {
						infra.write_http_response_logged(mut conn, verr, false, '/v1/chat/completions')
						return
					}
					if fwd_extras.grammar_src.len == 0 && gsrc.len > 0 {
						fwd_extras = with_grammar_src(&fwd_extras, gsrc)
					}
					schema_str := if js := rfm['json_schema'] { js.json_str() } else { '{}' }
					msgs << tokenizer.ChatMessage{
						role:    'system'
						content: 'Respond with valid JSON conforming to this schema: ${schema_str}'
					}
				}
				else {
					infra.write_http_response_logged(mut conn, wire.err_resp(.bad_request, 'Unsupported response_format type: ${rf_type}', 'unsupported_feature'), false, '/v1/chat/completions')
					return
				}
			}
		}
	}
	_ = infra.validate_max_tokens_fields(req_map) or {
		infra.write_http_response_logged(mut conn, wire.err_resp(.bad_request, err.msg(), 'invalid_max_tokens'), false, '/v1/chat/completions')
		return
	}
	params := infra.parse_sampler_params(req_map)
	mut tools_json, response_format_json := infra.extract_template_json(req_map)
	if tools.len == 0 {
		tools_json = ''
	} else {
		tools_json = shared.anthropic_tools_to_template_json(tools)
	}
	prompt := ctx.apply_auto_truncation_if_needed(req_map, cfg.max_seq_len, mut msgs, tools,
		enable_think, preserve_think, custom_tpl, tokenizer.render_chat_prompt_with_effort(msgs,
			tools, enable_think, preserve_think, custom_tpl, fwd_extras.reasoning_effort)) or {
		infra.write_http_response_logged(mut conn, wire.err_resp(.bad_request, err.msg(), 'invalid_request_error'), false, '/v1/chat/completions')
		return
	}
	ctx.set_cjk_head_block_prompt(prompt)
	mut init_seg_ids := []u32{}
	if media.len > 0 {
		mm_ids, mm_spans := ctx.prepare_multimodal_tokens(prompt, media) or {
			infra.write_http_response_logged(mut conn, wire.err_resp(.bad_request, 'Multimodal input error: ${err}', 'invalid_multimodal_input'), false, '/v1/chat/completions')
			return
		}
		fwd_extras = with_capture_and_media(&fwd_extras, unsafe { nil }, mm_spans, mm_ids)
	} else {
		init_seg_ids = encode_chat_prompt_ids(mut ctx, msgs, tools, enable_think, preserve_think,
			custom_tpl, fwd_extras.reasoning_effort)
	}
	if ctx.resolve_loop_decision_fn == unsafe { nil } {
		infra.write_http_response_logged(mut conn, wire.err_resp(.service_unavailable, 'resolve_loop_decision_fn callback is not wired', 'callback_unwired'), false, '/v1/chat/completions')
		return
	}
	loop_dec := ctx.resolve_loop_decision_fn(cfg.loop_passes, cfg.loop_passes > 1, enable_think, req_loops, req_cd)

	req_id := ctx.next_req_id('chatcmpl')
	conn_req_id, _ := infra.get_conn_request_context(ctx.req_id_state, conn.handle)
	fwd_extras.request_id = if conn_req_id.len > 0 { conn_req_id } else { req_id }
	created := time.now().unix()
	model_name := (req_map['model'] or { json2.Any(cfg.served_name) }).str()
	chunk_pfx := 'data: {"id":${wire.jstr(req_id)},"object":"chat.completion.chunk","created":${created},"model":${wire.jstr(model_name)},"choices":['
	mut emit := &infra.SseEmitState{}
	mut conn_ptr := &conn
	defer {
		infra.finalize_sse_stream(mut conn, mut emit)
	}
	req_id_state := ctx.req_id_state
	t_stream_start := time.sys_mono_now()
	fwd_extras.is_disconnected = fn [conn_ptr] () bool {
		return infra.is_tcp_peer_closed(conn_ptr)
	}
	fwd_extras.on_keepalive = fn [req_id_state, mut emit, mut conn_ptr] () bool {
		if !emit.headers_sent {
			infra.write_sse_headers(req_id_state, mut conn_ptr) or {
				emit.write_ok = false
				return false
			}
			emit.headers_sent = true
		}
		infra.write_sse_chunk(req_id_state, mut conn_ptr, ': keep-alive\n\n') or {
			emit.write_ok = false
			return false
		}
		return true
	}
	if return_progress {
		fwd_extras.on_progress = fn [req_id_state, mut emit, mut conn_ptr, chunk_pfx, t_stream_start] (processed int, total int, cached int) bool {
			if !emit.headers_sent {
				infra.write_sse_headers(req_id_state, mut conn_ptr) or {
					emit.write_ok = false
					return false
				}
				emit.headers_sent = true
			}
			elapsed_ms := f64(time.sys_mono_now() - t_stream_start) / 1e6
			prog_evt := '${chunk_pfx}],"prompt_progress":{"total":${total},"processed":${processed},"cache":${cached},"time_ms":${elapsed_ms:.3f}}}\n\n'
			infra.write_sse_chunk(req_id_state, mut conn_ptr, prog_evt) or {
				emit.write_ok = false
				return false
			}
			return true
		}
	}
	mut total_prompt_toks := 0
	mut total_cached_prefix := 0
	mut total_comp_toks := 0
	mut total_acc_pred := 0
	mut total_rej_pred := 0
	mut ctx_ptr := &ctx

	tool_choice_none := is_openai_tool_choice_none(req_map)
	wire_dialect_len := (req_map['wire_dialect'] or { json2.Any('') }).str().len
	capture_stream_content := !tool_choice_none && (tools.len > 0 || wire_dialect_len > 0)
	for ci := 0; ci < n_choices; ci++ {
		mut c_params := params
		if ci > 0 && c_params.seed >= 0 {
			c_params.seed += i64(ci)
		}
		emit.tool_idx = 0
		lp_cap := ctx.new_job_capture()
		mut lp_cursor := 0
		mut lp_cur_ptr := &lp_cursor
		c_extras := with_capture_and_media(&fwd_extras, lp_cap.raw, []contracts.ImageEmbedSpan{}, []u32{})
		c_extras_init := if media.len == 0 && init_seg_ids.len > 0 {
			with_capture_and_media(&c_extras, lp_cap.raw, []contracts.ImageEmbedSpan{}, init_seg_ids)
		} else {
			c_extras
		}
		choice_pfx := '${chunk_pfx}{"index":${ci},"delta":'
		on_start := fn [req_id_state, mut emit, mut conn_ptr, choice_pfx] (_prompt_toks int) bool {
			if !emit.headers_sent {
				infra.write_sse_headers(req_id_state, mut conn_ptr) or {
					emit.write_ok = false
					return false
				}
				emit.headers_sent = true
			}
			role_evt := '${choice_pfx}{"role":"assistant","content":""},"finish_reason":null}]}\n\n'
			infra.write_sse_chunk(req_id_state, mut conn_ptr, role_evt) or {
				emit.write_ok = false
				return false
			}
			return true
		}
		mut tc_st := &ChatStreamToolState{}
		mut tc_tag_strip := &ToolCallTagStripper{}
		mut stream_content := &infra.StreamFallbackCapture{}
		mut srv_buf := &infra.StreamServerToolBuf{}
		srv_tools_on := cfg.server_tools_enabled
		on_delta := fn [req_id_state, mut emit, mut conn_ptr, mut ctx_ptr, lp_cap, mut lp_cur_ptr, mut tc_st, mut tc_tag_strip, mut stream_content, mut srv_buf, srv_tools_on, req_id, ci, choice_pfx, want_logprobs, top_logprobs, parallel_tool_calls, tool_choice_none, tools, capture_stream_content] (d contracts.StreamDelta) bool {
			if d.error_code.len > 0 {
				safe_code := sanitize_stream_error_code(d.error_code)
				eprintln('[openai] err=stream_delta_error path=/v1/chat/completions code=${safe_code} req_id=${req_id}')
				if !emit.headers_sent {
					infra.write_http_response_logged(mut conn_ptr, wire.err_resp(.bad_gateway, 'Stream parser error: ${safe_code}', safe_code), false, '/v1/chat/completions')
					emit.headers_sent = true
				} else {
					err_evt := 'event: error\ndata: {"type":"error","error":{"message":"Stream parser failed","type":"server_error","code":${wire.jstr(safe_code)}}}\n\n'
					if !infra.write_sse_chunk_logged(mut conn_ptr, err_evt, '/v1/chat/completions') {
						emit.write_ok = false
					}
					infra.finalize_sse_stream(mut conn_ptr, mut emit)
				}
				emit.write_ok = false
				return false
			}
			if d.reasoning.len > 0 {
				emit.out_sb.go_back_to(0)
				emit.out_sb.write_string(choice_pfx)
				emit.out_sb.write_string('{"reasoning_content":')
				infra.write_json_escaped(mut emit.out_sb, d.reasoning)
				emit.out_sb.write_string('},"finish_reason":null}]}\n\n')
				infra.write_sse_chunk_sb(req_id_state, mut conn_ptr, mut emit.out_sb) or {
					emit.write_ok = false
					return false
				}
			}
			if d.content.len > 0 {
				if capture_stream_content {
					stream_content.append(d.content)
				}
				mut new_lps := []infra.TokenLogprob{}
				if want_logprobs {
					ctx_ptr.fwd_lock()
					got_lps, next_cur := lp_cap.logprobs_since(unsafe { *lp_cur_ptr })
					if got_lps.len > 0 {
						new_lps = got_lps.clone()
						unsafe { *lp_cur_ptr = next_cur }
					}
					ctx_ptr.fwd_unlock()
				}
				mut emit_content := d.content
				mut step_lps := new_lps
				if tool_choice_none {
					mut tok_lens := []int{cap: new_lps.len}
					for lp in new_lps {
						tok_lens << decode_logprob_token(mut ctx_ptr, lp.token_id).len
					}
					emit_content, step_lps = tc_tag_strip.feed_with_lps(d.content, new_lps, tok_lens)
				}
				if emit_content.len > 0 && !emit_chat_content_sse(req_id_state, mut emit, mut conn_ptr, mut ctx_ptr, choice_pfx, emit_content, step_lps, top_logprobs) {
					return false
				}
			}
			if td := d.tool_call_delta {
				if srv_tools_on && security.is_server_tool(td.name) { return true }
				evts, next_idx := process_chat_stream_tool_call_delta(ctx_ptr.tool_parser_hooks, mut tc_st, emit.tool_idx, &td, tools, req_id, ci, choice_pfx, parallel_tool_calls, tool_choice_none)
				emit.tool_idx = next_idx
				for evt in evts {
					infra.write_sse_chunk(req_id_state, mut conn_ptr, evt) or {
						emit.write_ok = false
						return false
					}
				}
			}
			if tc := d.tool_call {
				if srv_tools_on && security.is_server_tool(tc.name) {
					if srv_buf.tcs.len < 64 {
						srv_buf.tcs << tc
					}
					return true
				}
				evts, next_idx := process_chat_stream_tool_call(ctx_ptr.tool_parser_hooks, mut tc_st, emit.tool_idx, tc, tools, req_id, ci, choice_pfx, parallel_tool_calls, tool_choice_none)
				emit.tool_idx = next_idx
				for evt in evts {
					infra.write_sse_chunk(req_id_state, mut conn_ptr, evt) or {
						emit.write_ok = false
						return false
					}
				}
			}
			return true
		}

		mut prompt_toks, mut comp_toks, mut acc_pred, mut rej_pred, mut finish_reason, _, _, cached_prefix := ctx.stream_scheduled_request_with_cache(prompt,
			&c_params, loop_dec, ban_eos, tools_json, response_format_json, &c_extras_init, on_start, on_delta)
		if srv_buf.tcs.len > 0 && emit.tool_idx == 0 && emit.write_ok {
			finish_reason, prompt_toks, comp_toks, acc_pred, rej_pred = ctx.stream_chat_server_tool_followup(mut conn, mut emit, choice_pfx, msgs, tools, enable_think, preserve_think, custom_tpl, &c_params, loop_dec, ban_eos, tools_json, response_format_json, &c_extras, req_id, srv_buf.tcs, prompt_toks, comp_toks, acc_pred, rej_pred)
		}
		srv_buf.tcs.clear()
		if !emit.write_ok {
			return
		}
		if finish_reason == 'overloaded' {
			if !emit.headers_sent {
				infra.write_http_response_logged(mut conn, wire.err_resp(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded'), false, '/v1/chat/completions')
			} else {
				if !infra.write_sse_chunk_logged(mut conn, 'event: error\ndata: {"type":"error","error":{"message":"Scheduler queue/batch capacity exceeded","type":"overloaded_error","code":"overloaded"}}\n\n', '/v1/chat/completions') {
					emit.write_ok = false
				}
				infra.finalize_sse_stream(mut conn, mut emit)
			}
			return
		}
		if !emit.headers_sent {
			infra.write_sse_headers(req_id_state, mut conn) or {
				emit.write_ok = false
				return
			}
			emit.headers_sent = true
		}
		if ci == 0 {
			total_prompt_toks = prompt_toks
			total_cached_prefix = cached_prefix
		}
		total_comp_toks += comp_toks
		total_acc_pred += acc_pred
		total_rej_pred += rej_pred
		if tc_st.live {
			idx := emit.tool_idx
			schema := infra.find_tool_schema_json(tools, tc_st.name)
			close_frag := infra.closing_tool_args_fragment_with_hooks(ctx.tool_parser_hooks, &tc_st.arg_st, schema)
			tc_st.arg_st.reset()
			tc_st.live = false
			tc_st.name = ''
			tc_st.closed_by_delta = false
			tc_st.closed_name = ''
			emit.tool_idx++
			evt := '${choice_pfx}{"tool_calls":[{"index":${idx},"function":{"arguments":${wire.jstr(close_frag)}}}]},"finish_reason":null}]}\n\n'
			if !infra.write_sse_chunk_logged(mut conn, evt, '/v1/chat/completions') {
				emit.write_ok = false
				return
			}
		} else if capture_stream_content && emit.tool_idx == 0 && stream_content.len() > 0 {
			rec_tcs := collect_stream_fallback_tool_calls(mut ctx, mut stream_content, tools, finish_reason, msgs, req_map, tool_choice_none, parallel_tool_calls, req_id, '/v1/chat/completions')
			for tc in rec_tcs {
				if !parallel_tool_calls && emit.tool_idx >= 1 {
					break
				}
				idx := emit.tool_idx
				schema := infra.find_tool_schema_json(tools, tc.name)
				call_id := if ci == 0 {
					'call_${req_id}_${idx}'
				} else {
					'call_${req_id}_${ci}_${idx}'
				}
				tc_json := infra.encode_tool_call_json_with_schema_hooks(ctx.tool_parser_hooks, tc, idx, call_id, schema)
				emit.tool_idx++
				evt := '${choice_pfx}{"tool_calls":[${tc_json}]},"finish_reason":null}]}\n\n'
				if !infra.write_sse_chunk_logged(mut conn, evt, '/v1/chat/completions') {
					emit.write_ok = false
					return
				}
			}
		}
		if tool_choice_none {
			tail_txt, tail_lps := tc_tag_strip.flush_with_lps()
			if tail_txt.len > 0 && !emit_chat_content_sse(req_id_state, mut emit, mut conn_ptr, mut ctx_ptr, choice_pfx, tail_txt, tail_lps, top_logprobs) {
				return
			}
		}
		eff_finish := if emit.tool_idx > 0 && finish_reason != 'length' {
			'tool_calls'
		} else if finish_reason == 'tool_calls' && emit.tool_idx == 0 {
			'stop'
		} else {
			finish_reason
		}
		fin_evt := '${choice_pfx}{},"finish_reason":${wire.jstr(eff_finish)}}]}\n\n'
		if !infra.write_sse_chunk_logged(mut conn, fin_evt, '/v1/chat/completions') {
			emit.write_ok = false
			return
		}
		if ci == n_choices - 1 && include_usage {
			total_toks := total_prompt_toks + total_comp_toks
			usage_evt := '${chunk_pfx}],"usage":{"prompt_tokens":${total_prompt_toks},"prompt_tokens_details":{"cached_tokens":${total_cached_prefix}},"completion_tokens":${total_comp_toks},"total_tokens":${total_toks},"accepted_prediction_tokens":${total_acc_pred},"rejected_prediction_tokens":${total_rej_pred},"loop_passes":${loop_dec.passes}},"timings":${lp_cap.timings_json()}}\n\n'
			if !infra.write_sse_chunk_logged(mut conn, usage_evt, '/v1/chat/completions') {
				emit.write_ok = false
				return
			}
		}
	}
	if !emit.headers_sent {
		if !infra.write_sse_headers_logged(mut conn, '/v1/chat/completions') {
			emit.write_ok = false
			return
		}
		emit.headers_sent = true
	}
	if !infra.write_sse_chunk_logged(mut conn, 'data: [DONE]\n\n', '/v1/chat/completions') {
		emit.write_ok = false
		return
	}
	infra.finalize_sse_stream(mut conn, mut emit)
}

fn emit_chat_content_sse(req_id_state &infra.RequestIdStateBox, mut emit infra.SseEmitState, mut conn net.TcpConn, mut ctx OpenAiProtocolState, choice_pfx string, content string, step_lps []infra.TokenLogprob, top_logprobs int) bool {
	emit.out_sb.go_back_to(0)
	emit.out_sb.write_string(choice_pfx)
	emit.out_sb.write_string('{"content":')
	infra.write_json_escaped(mut emit.out_sb, content)
	emit.out_sb.write_u8(`}`)
	if step_lps.len > 0 {
		emit.out_sb.write_string(',"logprobs":${format_chat_logprobs_json(mut ctx, step_lps, top_logprobs)}')
	}
	emit.out_sb.write_string(',"finish_reason":null}]}\n\n')
	infra.write_sse_chunk_sb(req_id_state, mut conn, mut emit.out_sb) or {
		emit.write_ok = false
		return false
	}
	return true
}

const tool_call_open_tag = '<tool_call>'
const tool_call_close_tag = '</tool_call>'

struct ToolCallTagStripper {
mut:
	pending      string
	pending_lps  []infra.TokenLogprob
	pending_lens []int
}

fn eq_ascii_ci(s string, pos int, tag string, n int) bool {
	if n <= 0 || pos + n > s.len || n > tag.len {
		return false
	}
	for i := 0; i < n; i++ {
		mut c := s[pos + i]
		if c >= `A` && c <= `Z` {
			c += 32
		}
		if c != tag[i] {
			return false
		}
	}
	return true
}

fn (mut s ToolCallTagStripper) feed_with_lps(chunk string, new_lps []infra.TokenLogprob, new_lens []int) (string, []infra.TokenLogprob) {
	if chunk.len == 0 {
		return '', []infra.TokenLogprob{}
	}
	combined := if s.pending.len > 0 { s.pending + chunk } else { chunk }
	has_lps := s.pending_lps.len > 0 || new_lps.len > 0
	mut all_lps := s.pending_lps.clone()
	mut all_lens := s.pending_lens.clone()
	if has_lps {
		all_lps << new_lps
		all_lens << new_lens
	}
	s.pending = ''
	s.pending_lps.clear()
	s.pending_lens.clear()
	mut kept := if has_lps { []bool{len: combined.len} } else { []bool{} }
	mut out := strings.new_builder(combined.len)
	mut pend_start := combined.len
	mut i := 0
	for i < combined.len {
		if combined[i] == `<` {
			if eq_ascii_ci(combined, i, tool_call_open_tag, tool_call_open_tag.len) {
				i += tool_call_open_tag.len
				continue
			}
			if eq_ascii_ci(combined, i, tool_call_close_tag, tool_call_close_tag.len) {
				i += tool_call_close_tag.len
				continue
			}
			rem_len := combined.len - i
			if (rem_len < tool_call_open_tag.len && eq_ascii_ci(combined, i, tool_call_open_tag, rem_len))
				|| (rem_len < tool_call_close_tag.len && eq_ascii_ci(combined, i, tool_call_close_tag, rem_len)) {
				s.pending = combined[i..]
				pend_start = i
				break
			}
		}
		if has_lps {
			kept[i] = true
		}
		out.write_u8(combined[i])
		i++
	}
	emit_txt := out.str()
	if !has_lps {
		return emit_txt, []infra.TokenLogprob{}
	}
	mut total_len := 0
	for tl in all_lens {
		total_len += tl
	}
	if total_len != combined.len {
		if pend_start < combined.len {
			s.pending_lps = all_lps
			s.pending_lens = all_lens
			return emit_txt, []infra.TokenLogprob{}
		}
		return emit_txt, if emit_txt.len > 0 { all_lps } else { []infra.TokenLogprob{} }
	}
	mut emit_lps := []infra.TokenLogprob{cap: all_lps.len}
	mut pos := 0
	for idx, lp in all_lps {
		tl := all_lens[idx]
		end_pos := pos + tl
		if pend_start < combined.len && end_pos > pend_start {
			keep_len := end_pos - (if pos > pend_start { pos } else { pend_start })
			s.pending_lps << lp
			s.pending_lens << keep_len
			pos = end_pos
			continue
		}
		mut keep_tok := tl == 0
		for b := pos; b < end_pos && b < pend_start; b++ {
			if kept[b] {
				keep_tok = true
				break
			}
		}
		if keep_tok {
			emit_lps << lp
		}
		pos = end_pos
	}
	return emit_txt, emit_lps
}

fn (mut s ToolCallTagStripper) flush_with_lps() (string, []infra.TokenLogprob) {
	rem := s.pending
	lps := s.pending_lps.clone()
	s.pending = ''
	s.pending_lps.clear()
	s.pending_lens.clear()
	return rem, lps
}

pub struct ChatStreamToolState {
pub mut:
	live            bool
	name            string
	raw_name        string
	closed_by_delta bool
	closed_name     string
	closed_raw_name string
	arg_st          infra.StreamedToolArgState
}

pub fn process_chat_stream_tool_call_delta(hooks infra.ToolParserHooks, mut st ChatStreamToolState, tool_idx int, td &contracts.ToolCallDelta, tools []tokenizer.ChatTool, req_id string, ci int, choice_pfx string, parallel_tool_calls bool, tool_choice_none bool) ([]string, int) {
	mut evts := []string{}
	mut cur_idx := tool_idx
	if tool_choice_none || (!parallel_tool_calls && cur_idx >= 1) {
		return evts, cur_idx
	}
	if td.is_start {
		if st.live {
			prev_schema := infra.find_tool_schema_json(tools, st.name)
			prev_close := infra.closing_tool_args_fragment_with_hooks(hooks, &st.arg_st, prev_schema)
			evts << '${choice_pfx}{"tool_calls":[{"index":${cur_idx},"function":{"arguments":${wire.jstr(prev_close)}}}]},"finish_reason":null}]}\n\n'
			st.arg_st.reset()
			st.live = false
			st.name = ''
			st.raw_name = ''
			cur_idx++
			if !parallel_tool_calls && cur_idx >= 1 {
				return evts, cur_idx
			}
		}
		mut offered_names := []string{cap: tools.len}
		for t in tools {
			offered_names << t.function.name
		}
		emit_name, extracted_id := contracts.split_bled_call_id_suffix(td.name, offered_names)
		raw_td_id := td.id.trim_space()
		call_id := if extracted_id.len > 0
			&& (raw_td_id.len == 0 || raw_td_id.starts_with('call_chatcmpl-')) {
			extracted_id
		} else if raw_td_id.len > 0 {
			raw_td_id
		} else if ci == 0 {
			'call_${req_id}_${cur_idx}'
		} else {
			'call_${req_id}_${ci}_${cur_idx}'
		}
		st.arg_st.reset()
		st.live = true
		st.name = emit_name
		st.raw_name = td.name
		st.closed_by_delta = false
		st.closed_name = ''
		st.closed_raw_name = ''
		evts << '${choice_pfx}{"tool_calls":[{"index":${cur_idx},"id":${wire.jstr(call_id)},"type":"function","function":{"name":${wire.jstr(emit_name)},"arguments":"{"}}]},"finish_reason":null}]}\n\n'
	}
	if st.live && td.arg_key.len > 0 {
		schema := infra.find_tool_schema_json(tools, st.name)
		frag := infra.advance_streamed_tool_arg_with_hooks(hooks, mut st.arg_st, td, schema)
		if frag.len > 0 {
			evts << '${choice_pfx}{"tool_calls":[{"index":${cur_idx},"function":{"arguments":${wire.jstr(frag)}}}]},"finish_reason":null}]}\n\n'
		}
	}
	if td.is_end && st.live {
		schema := infra.find_tool_schema_json(tools, st.name)
		close_frag := infra.closing_tool_args_fragment_with_hooks(hooks, &st.arg_st, schema)
		closed_name := if st.name.len > 0 { st.name } else { td.name }
		closed_raw := if st.raw_name.len > 0 { st.raw_name } else { td.name }
		st.arg_st.reset()
		st.live = false
		st.name = ''
		st.raw_name = ''
		st.closed_by_delta = true
		st.closed_name = closed_name
		st.closed_raw_name = closed_raw
		evts << '${choice_pfx}{"tool_calls":[{"index":${cur_idx},"function":{"arguments":${wire.jstr(close_frag)}}}]},"finish_reason":null}]}\n\n'
		cur_idx++
	}
	return evts, cur_idx
}

pub fn process_chat_stream_tool_call(hooks infra.ToolParserHooks, mut st ChatStreamToolState, tool_idx int, tc contracts.ParsedToolCall, tools []tokenizer.ChatTool, req_id string, ci int, choice_pfx string, parallel_tool_calls bool, tool_choice_none bool) ([]string, int) {
	mut evts := []string{}
	mut cur_idx := tool_idx
	if tool_choice_none || (!parallel_tool_calls && cur_idx >= 1) {
		st.arg_st.reset()
		st.live = false
		st.name = ''
		st.raw_name = ''
		st.closed_by_delta = false
		st.closed_name = ''
		st.closed_raw_name = ''
		return evts, cur_idx
	}
	if st.live {
		schema := infra.find_tool_schema_json(tools, st.name)
		close_frag := infra.closing_tool_args_fragment_with_hooks(hooks, &st.arg_st, schema)
		st.arg_st.reset()
		st.live = false
		st.name = ''
		st.raw_name = ''
		st.closed_by_delta = false
		st.closed_name = ''
		st.closed_raw_name = ''
		evts << '${choice_pfx}{"tool_calls":[{"index":${cur_idx},"function":{"arguments":${wire.jstr(close_frag)}}}]},"finish_reason":null}]}\n\n'
		cur_idx++
	} else if st.closed_by_delta
		&& (st.closed_name.len == 0 || st.closed_name == tc.name || st.closed_raw_name == tc.name) {
		st.closed_by_delta = false
		st.closed_name = ''
		st.closed_raw_name = ''
		return evts, cur_idx
	} else {
		st.closed_by_delta = false
		st.closed_name = ''
		st.closed_raw_name = ''
		rep := hooks.repair_tool_call(tc, tools, []string{}) or {
			eprintln('[openai] warn=${err.msg()}')
			infra.ToolCallRepairResult{
				name:     tc.name
				args:     tc.args.clone()
				repaired: false
			}
		}
		rep_tc := contracts.ParsedToolCall{
			name: rep.name
			args: rep.args
		}
		schema := infra.find_tool_schema_json(tools, rep.name)
		raw_tc_id := tc.id.trim_space()
		call_id := if rep.call_id.len > 0
			&& (raw_tc_id.len == 0 || raw_tc_id.starts_with('call_chatcmpl-')) {
			rep.call_id
		} else if ci == 0 {
			'call_${req_id}_${cur_idx}'
		} else {
			'call_${req_id}_${ci}_${cur_idx}'
		}
		tc_json := infra.encode_tool_call_json_with_schema_hooks(hooks, rep_tc, cur_idx, call_id, schema)
		evts << '${choice_pfx}{"tool_calls":[${tc_json}]},"finish_reason":null}]}\n\n'
		cur_idx++
	}
	return evts, cur_idx
}

pub fn stream_completions_map(mut ctx OpenAiProtocolState, raw_map map[string]json2.Any, mut conn net.TcpConn) {
	req_map := infra.unpack_extra_body(raw_map)
	cfg := ctx.cfg_store.snapshot()

	prompts := parse_completions_prompts(req_map) or {
		infra.write_http_response_logged(mut conn, wire.err_resp(.bad_request, err.msg(), 'invalid_prompt'), false, '/v1/completions')
		return
	}
	suffix := parse_completions_suffix(req_map) or {
		infra.write_http_response_logged(mut conn, wire.err_resp(.bad_request, err.msg(), 'invalid_suffix'), false, '/v1/completions')
		return
	}
	zero_max_tokens := parse_completions_zero_max_tokens(req_map) or {
		infra.write_http_response_logged(mut conn, wire.err_resp(.bad_request, err.msg(), 'invalid_max_tokens'), false, '/v1/completions')
		return
	}
	echo := if ev := req_map['echo'] { !(ev is json2.Null) && ev.bool() } else { false }
	req_loops := if lv := req_map['loop_passes'] {
		if lv is json2.Null { 0 } else { lv.int() }
	} else {
		0
	}
	mut req_cd := ?bool(none)
	if v := req_map['use_loop_cd'] {
		if !(v is json2.Null) {
			req_cd = v.bool()
		}
	}
	mut ban_eos := if bv := req_map['ban_eos_token'] {
		!(bv is json2.Null) && bv.bool()
	} else {
		false
	}
	logit_bias := ctx.parse_logit_bias_with_text(req_map)
	want_logprobs, top_logprobs := infra.parse_logprobs_opts(req_map)
	if logit_bias.len > 0 {
		stop_ids_check := ctx.cached_stop_ids(false)
		for sid in stop_ids_check {
			if bv := logit_bias[int(sid)] {
				if bv <= -100.0 {
					ban_eos = true
				}
			}
		}
	}
	_, _, _, _ := infra.parse_loopcd_overrides(req_map) or {
		infra.write_http_response_logged(mut conn, wire.err_resp(.bad_request, err.msg(), 'invalid_loopcd'), false, '/v1/completions')
		return
	}
	return_progress := wire.parse_return_progress_opt(req_map, '')
	mut fwd_extras := ctx.parse_request_budget_extras(req_map, logit_bias, want_logprobs, top_logprobs) or {
		infra.write_http_response_logged(mut conn, wire.err_resp(.bad_request, err.msg(), 'invalid_request_error'), false, '/v1/completions')
		return
	}
	n_choices := if fwd_extras.n_branches > 1 { fwd_extras.n_branches } else { 1 }
	if n_choices > 16 || prompts.len * n_choices > 16 {
		infra.write_http_response(ctx.req_id_state, mut conn, wire.err_resp(.bad_request, 'prompt count * n must be in 1..16', 'invalid_n'), false) or {
			eprintln('[server] stream_completions invalid_n write failed: ${err}')
		}
		return
	}
	if fwd_extras.best_of > 1 {
		infra.write_http_response(ctx.req_id_state, mut conn, wire.err_resp(.bad_request, 'best_of > 1 is not supported with stream=true', 'invalid_request_error'), false) or {
			eprintln('[server] stream_completions best_of write failed: ${err}')
		}
		return
	}
	mut include_usage := true
	if so := req_map['stream_options'] {
		if so is map[string]json2.Any {
			if iu := so['include_usage'] {
				if !(iu is json2.Null) {
					include_usage = iu.bool()
				}
			}
		}
	}
	params := infra.parse_sampler_params(req_map)
	tools_json, response_format_json := infra.extract_template_json(req_map)
	if ctx.resolve_loop_decision_fn == unsafe { nil } {
		infra.write_http_response_logged(mut conn, wire.err_resp(.service_unavailable, 'resolve_loop_decision_fn callback is not wired', 'callback_unwired'), false, '/v1/completions')
		return
	}
	loop_dec := ctx.resolve_loop_decision_fn(cfg.loop_passes, cfg.loop_passes > 1, false, req_loops, req_cd)

	req_id := ctx.next_req_id('cmpl')
	conn_req_id, _ := infra.get_conn_request_context(ctx.req_id_state, conn.handle)
	fwd_extras.request_id = if conn_req_id.len > 0 { conn_req_id } else { req_id }
	created := time.now().unix()
	model_name := (req_map['model'] or { json2.Any(cfg.served_name) }).str()
	cmpl_pfx := 'data: {"id":${wire.jstr(req_id)},"object":"text_completion","created":${created},"model":${wire.jstr(model_name)},"choices":['
	mut emit := &infra.SseEmitState{}
	mut conn_ptr := &conn
	defer {
		infra.finalize_sse_stream(mut conn, mut emit)
	}
	req_id_state := ctx.req_id_state
	t_cmpl_start := time.sys_mono_now()
	fwd_extras.is_disconnected = fn [conn_ptr] () bool {
		return infra.is_tcp_peer_closed(conn_ptr)
	}
	fwd_extras.on_keepalive = fn [req_id_state, mut emit, mut conn_ptr] () bool {
		if !emit.headers_sent {
			infra.write_sse_headers(req_id_state, mut conn_ptr) or {
				emit.write_ok = false
				return false
			}
			emit.headers_sent = true
		}
		infra.write_sse_chunk(req_id_state, mut conn_ptr, ': keep-alive\n\n') or {
			emit.write_ok = false
			return false
		}
		return true
	}
	if return_progress {
		fwd_extras.on_progress = fn [req_id_state, mut emit, mut conn_ptr, cmpl_pfx, t_cmpl_start] (processed int, total int, cached int) bool {
			if !emit.headers_sent {
				infra.write_sse_headers(req_id_state, mut conn_ptr) or {
					emit.write_ok = false
					return false
				}
				emit.headers_sent = true
			}
			elapsed_ms := f64(time.sys_mono_now() - t_cmpl_start) / 1e6
			prog_evt := '${cmpl_pfx}],"prompt_progress":{"total":${total},"processed":${processed},"cache":${cached},"time_ms":${elapsed_ms:.3f}}}\n\n'
			infra.write_sse_chunk(req_id_state, mut conn_ptr, prog_evt) or {
				emit.write_ok = false
				return false
			}
			return true
		}
	}
	mut total_prompt_toks := 0
	mut total_comp_toks := 0
	mut total_acc_pred := 0
	mut total_rej_pred := 0

	total_slots := prompts.len * n_choices
	mut slot_idx := 0
	for prompt in prompts {
		for ni := 0; ni < n_choices; ni++ {
			ci := slot_idx
			slot_idx++
			mut c_params := params
			if ni > 0 && c_params.seed >= 0 {
				c_params.seed += i64(ni)
			}
			choice_pfx := '${cmpl_pfx}{"index":${ci},"text":'
			if zero_max_tokens {
				if !emit.headers_sent {
					infra.write_sse_headers(req_id_state, mut conn_ptr) or {
						emit.write_ok = false
						return
					}
					emit.headers_sent = true
				}
				total_prompt_toks += ctx.encode_prompt(prompt).len
				if echo && prompt.len > 0 {
					infra.write_sse_chunk(req_id_state, mut conn, '${choice_pfx}${wire.jstr(prompt)},"finish_reason":null}]}\n\n') or {
						emit.write_ok = false
						eprintln('[server] stream_completions zero_max_tokens echo write failed: ${err}')
						return
					}
				}
				if suffix.len > 0 {
					infra.write_sse_chunk(req_id_state, mut conn, '${choice_pfx}${wire.jstr(suffix)},"finish_reason":null}]}\n\n') or {
						emit.write_ok = false
						eprintln('[server] stream_completions zero_max_tokens suffix write failed: ${err}')
						return
					}
				}
				if slot_idx < total_slots || !include_usage {
					infra.write_sse_chunk(req_id_state, mut conn, '${choice_pfx}"","finish_reason":"length"}]}\n\n') or {
						emit.write_ok = false
						eprintln('[server] stream_completions zero_max_tokens finish write failed: ${err}')
						return
					}
				} else {
					total_toks := total_prompt_toks + total_comp_toks
					infra.write_sse_chunk(req_id_state, mut conn, '${choice_pfx}"","finish_reason":"length"}],"usage":{"prompt_tokens":${total_prompt_toks},"completion_tokens":${total_comp_toks},"total_tokens":${total_toks},"accepted_prediction_tokens":${total_acc_pred},"rejected_prediction_tokens":${total_rej_pred}}}\n\n') or {
						emit.write_ok = false
						eprintln('[server] stream_completions zero_max_tokens usage write failed: ${err}')
						return
					}
				}
				continue
			}

			lp_cap := ctx.new_job_capture()
			mut lp_cursor := 0
			mut lp_cur_ptr := &lp_cursor
			c_extras := with_capture_and_media(&fwd_extras, lp_cap.raw, []contracts.ImageEmbedSpan{}, []u32{})
			on_start := fn [req_id_state, mut emit, mut conn_ptr, choice_pfx, echo, prompt] (_prompt_toks int) bool {
				if !emit.headers_sent {
					infra.write_sse_headers(req_id_state, mut conn_ptr) or {
						emit.write_ok = false
						return false
					}
					emit.headers_sent = true
				}
				if echo && prompt.len > 0 {
					infra.write_sse_chunk(req_id_state, mut conn_ptr, '${choice_pfx}${wire.jstr(prompt)},"finish_reason":null}]}\n\n') or {
						emit.write_ok = false
						return false
					}
				}
				return true
			}
			mut ctx_ptr2 := &ctx
			on_delta := fn [req_id_state, mut emit, mut conn_ptr, mut ctx_ptr2, lp_cap, mut lp_cur_ptr, choice_pfx, want_logprobs, top_logprobs, req_id] (d contracts.StreamDelta) bool {
				if d.error_code.len > 0 {
					safe_code := sanitize_stream_error_code(d.error_code)
					eprintln('[openai] err=stream_delta_error path=/v1/completions code=${safe_code} req_id=${req_id}')
					if !emit.headers_sent {
						infra.write_http_response_logged(mut conn_ptr, wire.err_resp(.bad_gateway, 'Stream parser error: ${safe_code}', safe_code), false, '/v1/completions')
						emit.headers_sent = true
					} else {
						err_evt := 'event: error\ndata: {"type":"error","error":{"message":"Stream parser failed","type":"server_error","code":${wire.jstr(safe_code)}}}\n\n'
						if !infra.write_sse_chunk_logged(mut conn_ptr, err_evt, '/v1/completions') {
							emit.write_ok = false
						}
						infra.finalize_sse_stream(mut conn_ptr, mut emit)
					}
					emit.write_ok = false
					return false
				}
				chunk_txt := d.reasoning + d.content
				if chunk_txt.len > 0 {
					emit.out_sb.go_back_to(0)
					emit.out_sb.write_string(choice_pfx)
					infra.write_json_escaped(mut emit.out_sb, chunk_txt)
					if want_logprobs {
						mut step_lps := []infra.TokenLogprob{}
						ctx_ptr2.fwd_lock()
						cur := unsafe { *lp_cur_ptr }
						new_lps, next_cur := lp_cap.logprobs_since(cur)
						if new_lps.len > 0 {
							step_lps = new_lps.clone()
							unsafe {
								*lp_cur_ptr = next_cur
							}
						}
						ctx_ptr2.fwd_unlock()
						if step_lps.len > 0 {
							emit.out_sb.write_string(',"logprobs":')
							emit.out_sb.write_string(format_completion_logprobs_json(mut ctx_ptr2, step_lps, top_logprobs))
						}
					}
					emit.out_sb.write_string(',"finish_reason":null}]}\n\n')
					infra.write_sse_chunk_sb(req_id_state, mut conn_ptr, mut emit.out_sb) or {
						emit.write_ok = false
						return false
					}
				}
				return true
			}

			prompt_toks, comp_toks, acc_pred, rej_pred, finish_reason, _ := ctx.stream_scheduled_request_opts(prompt,
				&c_params, loop_dec, ban_eos, tools_json, response_format_json, &c_extras, on_start, on_delta)
			if !emit.write_ok {
				return
			}
			if finish_reason == 'overloaded' {
				if !emit.headers_sent {
					infra.write_http_response(req_id_state, mut conn, wire.err_resp(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded'), false) or {
						eprintln('[server] stream_completions overloaded response write failed: ${err}')
					}
				} else {
					infra.write_sse_chunk(req_id_state, mut conn, 'event: error\ndata: {"type":"error","error":{"message":"Scheduler queue/batch capacity exceeded","type":"overloaded_error","code":"overloaded"}}\n\n') or {
						emit.write_ok = false
						eprintln('[server] stream_completions overloaded sse write failed: ${err}')
					}
					infra.finalize_sse_stream(mut conn, mut emit)
				}
				return
			}
			if !emit.headers_sent {
				infra.write_sse_headers(req_id_state, mut conn) or {
					emit.write_ok = false
					return
				}
				emit.headers_sent = true
			}
			total_prompt_toks += prompt_toks
			total_comp_toks += comp_toks
			total_acc_pred += acc_pred
			total_rej_pred += rej_pred
			if suffix.len > 0 {
				infra.write_sse_chunk(req_id_state, mut conn, '${choice_pfx}${wire.jstr(suffix)},"finish_reason":null}]}\n\n') or {
					emit.write_ok = false
					eprintln('[server] stream_completions suffix sse write failed: ${err}')
					return
				}
			}
			if slot_idx < total_slots || !include_usage {
				infra.write_sse_chunk(req_id_state, mut conn, '${choice_pfx}"","finish_reason":${wire.jstr(finish_reason)}}]}\n\n') or {
					emit.write_ok = false
					eprintln('[server] stream_completions finish sse write failed: ${err}')
					return
				}
			} else {
				total_toks := total_prompt_toks + total_comp_toks
				fin_evt := '${choice_pfx}"","finish_reason":${wire.jstr(finish_reason)}}],"usage":{"prompt_tokens":${total_prompt_toks},"completion_tokens":${total_comp_toks},"total_tokens":${total_toks},"accepted_prediction_tokens":${total_acc_pred},"rejected_prediction_tokens":${total_rej_pred}}}\n\n'
				infra.write_sse_chunk(req_id_state, mut conn, fin_evt) or {
					emit.write_ok = false
					eprintln('[server] stream_completions usage sse write failed: ${err}')
					return
				}
			}
		}
	}
	if !emit.headers_sent {
		if !infra.write_sse_headers_logged(mut conn, '/v1/completions') {
			emit.write_ok = false
			return
		}
		emit.headers_sent = true
	}
	if !infra.write_sse_chunk_logged(mut conn, 'data: [DONE]\n\n', '/v1/completions') {
		emit.write_ok = false
		return
	}
	infra.finalize_sse_stream(mut conn, mut emit)
}
