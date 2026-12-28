module server

import cognition
import json2
import model
import net
import net.http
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

fn parse_completions_zero_max_tokens(req_map map[string]json2.Any) !bool {
	mt := req_map['max_tokens'] or {
		req_map['max_new_tokens'] or { return false }
	}
	if mt is json2.Null {
		return false
	}
	v := parse_strict_int_any(mt) or { return error('max_tokens must be an integer') }
	if v < 0 {
		return error('max_tokens must be >= 0')
	}
	return v == 0
}

fn (mut h Handler) handle_completions(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'Method not allowed', 'method_not_allowed')
	}
	cfg := h.cfg_store.snapshot()
	raw_req_map := decode_json_object(req.data) or {
		return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	mut req_map := unpack_extra_body(raw_req_map)
	h.prepare_server_tools_and_guards(mut req_map, 'chat', '/v1/completions')

	prompts := parse_completions_prompts(req_map) or {
		return err_resp(.bad_request, err.msg(), 'invalid_prompt')
	}
	suffix := parse_completions_suffix(req_map) or {
		return err_resp(.bad_request, err.msg(), 'invalid_suffix')
	}
	zero_max_tokens := parse_completions_zero_max_tokens(req_map) or {
		return err_resp(.bad_request, err.msg(), 'invalid_max_tokens')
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
	logit_bias := h.parse_logit_bias_with_text(req_map)
	want_logprobs, top_logprobs := parse_logprobs_opts(req_map)
	if logit_bias.len > 0 {
		stop_ids_check := h.cached_stop_ids(false)
		for sid in stop_ids_check {
			if bv := logit_bias[int(sid)] {
				if bv <= -100.0 {
					ban_eos = true
				}
			}
		}
	}
	_, _, _, _ := parse_loopcd_overrides(req_map) or {
		return err_resp(.bad_request, err.msg(), 'invalid_loopcd')
	}
	active_req_id := resolve_request_id(req)
	mut req_cap := &JobCapture{}
	parsed_extras := parse_request_budget_extras(req_map, logit_bias, want_logprobs, top_logprobs) or {
		return err_resp(.bad_request, err.msg(), 'invalid_request_error')
	}
	fwd_extras := with_capture_and_media(&parsed_extras,
		req_cap, []model.ImageEmbedSpan{}, []u32{})
	mut comp_extras := fwd_extras
	comp_extras.request_id = active_req_id
	n_choices := if fwd_extras.n_branches > 1 { fwd_extras.n_branches } else { 1 }
	if n_choices > 16 {
		return err_resp(.bad_request, 'n must be in 1..16', 'invalid_n')
	}
	if fwd_extras.best_of > 1 && stream {
		return err_resp(.bad_request, 'best_of > 1 is not supported with stream=true', 'invalid_request_error')
	}
	if fwd_extras.best_of > 1 && fwd_extras.best_of < n_choices {
		return err_resp(.bad_request, 'best_of must be >= n', 'invalid_request_error')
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
	comp_prompt_toks := if prompts.len > 0 { h.encode_prompt(prompts[0]).len } else { 0 }
	h.apply_request_guest_and_sys_policy(mut comp_extras, req, comp_prompt_toks, 0, false)
	params := parse_sampler_params(req_map)
	tools_json, response_format_json := extract_template_json(req_map)
	router := cognition.new_loop_router(cfg.loop_passes, cfg.loop_passes > 1)
	loop_dec := router.resolve(false, req_loops, req_cd)

	req_id := h.next_req_id('cmpl')
	created := time.now().unix()
	model_name := (req_map['model'] or { json2.Any(cfg.served_name) }).str()

	mut total_prompt_toks := 0
	mut total_comp_toks := 0
	mut total_acc_pred := 0
	mut total_rej_pred := 0
	mut last_step := -1

	if stream {
		cmpl_pfx := 'data: {"id":${jstr(req_id)},"object":"text_completion","created":${created},"model":${jstr(model_name)},"choices":['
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
				mut deltas := []cognition.StreamDelta{}
				mut p_toks := 0
				mut c_toks := 0
				mut acc := 0
				mut rej := 0
				mut fin := 'length'
				mut lps := []TokenLogprob{}
				if zero_max_tokens {
					p_toks = h.encode_prompt(prompt).len
				} else {
					d_res, pt, ct, ap, rp, fr, step, lp_res, _ := h.run_scheduled_request_with_meta(prompt,
						&c_params, loop_dec, ban_eos, tools_json, response_format_json, &comp_extras)
					if fr == 'overloaded' {
						return err_resp(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded')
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
					sb.write_string('${cmpl_pfx}{"index":${ci},"text":${jstr(prompt)},"finish_reason":null}]}\n\n')
				}
				mut last_txt_idx := -1
				for di, d in deltas {
					if d.reasoning.len + d.content.len > 0 {
						last_txt_idx = di
					}
				}
				mut lp_cursor := 0
				for di, d in deltas {
					chunk_txt := d.reasoning + d.content
					if chunk_txt.len > 0 {
						mut lp_part := ''
						if want_logprobs {
							mut step_lps, next_cur := h.slice_real_logprobs_for_chunk(lps, lp_cursor, chunk_txt, di == last_txt_idx)
							lp_cursor = next_cur
							if step_lps.len == 0 && lps.len == 0 && h.opts.infer_fn != none {
								step_lps = h.synthesize_logprobs_for_text(chunk_txt)
							}
							if step_lps.len > 0 {
								lp_part = ',"logprobs":${h.format_completion_logprobs_json(step_lps, top_logprobs)}'
							}
						}
						sb.write_string('${cmpl_pfx}{"index":${ci},"text":${jstr(chunk_txt)}${lp_part},"finish_reason":null}]}\n\n')
					}
				}
				if suffix.len > 0 {
					sb.write_string('${cmpl_pfx}{"index":${ci},"text":${jstr(suffix)},"finish_reason":null}]}\n\n')
				}
				if slot_idx < total_slots || !include_usage {
					sb.write_string('${cmpl_pfx}{"index":${ci},"text":"","finish_reason":${jstr(fin)}}]}\n\n')
				} else {
					total_toks := total_prompt_toks + total_comp_toks
					sb.write_string('${cmpl_pfx}{"index":${ci},"text":"","finish_reason":${jstr(fin)}}],"usage":{"prompt_tokens":${total_prompt_toks},"completion_tokens":${total_comp_toks},"total_tokens":${total_toks},"accepted_prediction_tokens":${total_acc_pred},"rejected_prediction_tokens":${total_rej_pred}}}\n\n')
				}
			}
		}
		sb.write_string('data: [DONE]\n\n')
		budget := h.compute_budget_for_request(total_prompt_toks, &params, false, &fwd_extras)
		return with_budget_headers(with_step_header(text_resp(.ok, 'text/event-stream', sb.str()), last_step), budget)
	}

	mut choices_json := []string{cap: prompts.len * n_choices}
	mut rank_extras := comp_extras
	if best_of_n > n_choices && !rank_extras.want_logprobs {
		rank_extras = RequestForwardExtras{
			...comp_extras
			want_logprobs: true
		}
	}
	for pi, prompt in prompts {
		mut cand_texts := []string{cap: best_of_n}
		mut cand_fins := []string{cap: best_of_n}
		mut cand_lps := [][]TokenLogprob{cap: best_of_n}
		mut cand_scores := []f64{cap: best_of_n}
		mut cand_order := []int{cap: best_of_n}
		for bi := 0; bi < best_of_n; bi++ {
			mut c_params := params
			if bi > 0 && c_params.seed >= 0 {
				c_params.seed += i64(bi)
			}
			mut deltas := []cognition.StreamDelta{}
			mut p_toks := 0
			mut c_toks := 0
			mut acc := 0
			mut rej := 0
			mut fin := 'length'
			mut lps := []TokenLogprob{}
			if zero_max_tokens {
				p_toks = h.encode_prompt(prompt).len
			} else {
				d_res, pt, ct, ap, rp, fr, step, lp_res, _ := h.run_scheduled_request_with_meta(prompt,
					&c_params, loop_dec, ban_eos, tools_json, response_format_json, &rank_extras)
				if fr == 'overloaded' {
					return err_resp(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded')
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
				txt_sb.write_string(d.reasoning)
				txt_sb.write_string(d.content)
			}
			if suffix.len > 0 {
				txt_sb.write_string(suffix)
			}
			mut score := f64(0.0)
			for lp in lps {
				score += f64(sanitize_f32(lp.logprob))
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
			eff_lps := if want_logprobs && lps.len == 0 && txt_str.len > 0 && h.opts.infer_fn != none {
				h.synthesize_logprobs_for_text(txt_str)
			} else {
				lps
			}
			lp_field := if want_logprobs {
				',"logprobs":${h.format_completion_logprobs_json(eff_lps, top_logprobs)}'
			} else {
				''
			}
			choice_idx := pi * n_choices + ni
			choices_json << '{"index":${choice_idx},"text":${jstr(txt_str)}${lp_field},"finish_reason":${jstr(fin)}}'
		}
	}
	total_toks := total_prompt_toks + total_comp_toks
	plp_field := if fwd_extras.prompt_logprobs_n > 0 {
		',"prompt_logprobs":${h.format_prompt_logprobs_json(req_cap.prompt_logprobs)}'
	} else {
		''
	}
	body := '{"id":${jstr(req_id)},"object":"text_completion","created":${created},"model":${jstr(model_name)},"choices":[${choices_json.join(',')}],"usage":{"prompt_tokens":${total_prompt_toks},"completion_tokens":${total_comp_toks},"total_tokens":${total_toks},"accepted_prediction_tokens":${total_acc_pred},"rejected_prediction_tokens":${total_rej_pred}},"timings":${req_cap.timings.to_json()}${plp_field}}'
	budget := h.compute_budget_for_request(total_prompt_toks, &params, false, &fwd_extras)
	return with_budget_headers(with_step_header(json_resp(.ok, body), last_step), budget)
}

fn collect_stream_fallback_tool_calls(mut capture StreamFallbackCapture, tools []tokenizer.ChatTool, finish_reason string, msgs []tokenizer.ChatMessage, req_map map[string]json2.Any, tool_choice_none bool, allow_parallel_tools bool, request_id string, path string) []cognition.ParsedToolCall {
	if capture.truncated {
		_ = capture.take()
		if structured_log_enabled('warn') {
			log_structured_event(&StructuredLogEvent{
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
		return []cognition.ParsedToolCall{}
	}
	if capture.len() == 0 {
		return []cognition.ParsedToolCall{}
	}
	raw_txt := capture.take()
	mut rec_tcs := []cognition.ParsedToolCall{}
	if tools.len > 0 {
		recent_tool_hist := extract_recent_tool_history(msgs)
		rep_tcs, _, any_rep := finalize_tool_calls_with_repair(rec_tcs, raw_txt, finish_reason, tools, recent_tool_hist)
		if any_rep {
			rec_tcs = rep_tcs.clone()
		}
	}
	if rec_tcs.len == 0 {
		_, _, wd_tcs := apply_nonstream_wire_dialect(req_map, raw_txt, '', true, tool_choice_none, allow_parallel_tools)
		if wd_tcs.len > 0 {
			rec_tcs = wd_tcs.clone()
		}
	}
	return rec_tcs
}

fn (mut h Handler) stream_chat_completions_map(raw_map map[string]json2.Any, mut conn net.TcpConn) {
	mut req_map := unpack_extra_body(raw_map)
	h.prepare_server_tools_and_guards(mut req_map, 'chat', '/v1/chat/completions')
	cfg := h.cfg_store.snapshot()

	custom_tpl := h.default_chat_template(if cv := req_map['chat_template'] {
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
		write_http_response_logged(mut conn, err_resp(.bad_request, 'n must be in 1..16', 'invalid_n'), false, '/v1/chat/completions')
		return
	}
	mut ban_eos := if bv := req_map['ban_eos_token'] {
		!(bv is json2.Null) && bv.bool()
	} else {
		false
	}
	logit_bias := h.parse_logit_bias_with_text(req_map)
	want_logprobs, top_logprobs := parse_logprobs_opts(req_map)
	if logit_bias.len > 0 {
		stop_ids_check := h.cached_stop_ids(false)
		for sid in stop_ids_check {
			if bv := logit_bias[int(sid)] {
				if bv <= -100.0 {
					ban_eos = true
				}
			}
		}
	}
	_, _, _, _ := parse_loopcd_overrides(req_map) or {
		write_http_response_logged(mut conn, err_resp(.bad_request, err.msg(), 'invalid_loopcd'), false, '/v1/chat/completions')
		return
	}
	return_progress := parse_return_progress_opt(req_map, '')
	mut fwd_extras := parse_request_budget_extras(req_map, logit_bias, want_logprobs, top_logprobs) or {
		write_http_response_logged(mut conn, err_resp(.bad_request, err.msg(), 'invalid_request_error'), false, '/v1/chat/completions')
		return
	}
	enable_think, preserve_think := resolve_endpoint_thinking_flags(req_map,
		cfg.default_enable_thinking, fwd_extras.reasoning_effort)
	if fwd_extras.grammar_src.len > 0 {
		_ = cognition.parse_gbnf(fwd_extras.grammar_src) or {
			write_http_response_logged(mut conn, err_resp(.bad_request, 'Invalid GBNF grammar: ${err}', 'invalid_grammar'), false, '/v1/chat/completions')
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
	mut msgs, media := parse_messages_with_media_validated(req_map) or {
		code := if err.msg().starts_with('unsupported_feature:') {
			'unsupported_feature'
		} else {
			'invalid_multimodal_role'
		}
		write_http_response(mut conn, err_resp(.bad_request, err.msg(), code), false) or {
			eprintln('[server] stream_chat_completions error write failed: ${err}')
		}
		return
	}
	msgs, _ = cognition.canonicalize_chat_history(msgs, '')
	mut tools := cognition.canonicalize_tools(parse_tools(req_map))
	apply_openai_tool_choice(req_map, mut tools, mut msgs) or {
		write_http_response_logged(mut conn, err_resp(.bad_request, err.msg(), 'invalid_tool_choice'), false, '/v1/chat/completions')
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
						gsrc, _ := validate_and_compile_response_format_grammar(rf_type, rfm)
						if gsrc.len > 0 {
							fwd_extras = with_grammar_src(&fwd_extras, gsrc)
						}
					}
				}
				'json_schema' {
					gsrc, verr_opt := validate_and_compile_response_format_grammar(rf_type, rfm)
					if verr := verr_opt {
						write_http_response_logged(mut conn, verr, false, '/v1/chat/completions')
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
					write_http_response_logged(mut conn, err_resp(.bad_request, 'Unsupported response_format type: ${rf_type}', 'unsupported_feature'), false, '/v1/chat/completions')
					return
				}
			}
		}
	}
	params := parse_sampler_params(req_map)
	mut tools_json, response_format_json := extract_template_json(req_map)
	if tools.len == 0 {
		tools_json = ''
	} else {
		tools_json = anthropic_tools_to_template_json(tools)
	}
	prompt := h.apply_auto_truncation_if_needed(req_map, cfg.max_seq_len, mut msgs, tools,
		enable_think, preserve_think, custom_tpl, tokenizer.render_chat_prompt_with_effort(msgs,
			tools, enable_think, preserve_think, custom_tpl, fwd_extras.reasoning_effort)) or {
		write_http_response_logged(mut conn, err_resp(.bad_request, err.msg(), 'invalid_request_error'), false, '/v1/chat/completions')
		return
	}
	model.set_cjk_head_block_prompt(prompt)
	mut init_seg_ids := []u32{}
	if media.len > 0 {
		mm_ids, mm_spans := h.prepare_multimodal_tokens(prompt, media) or {
			write_http_response_logged(mut conn, err_resp(.bad_request, 'Multimodal input error: ${err}', 'invalid_multimodal_input'), false, '/v1/chat/completions')
			return
		}
		fwd_extras = with_capture_and_media(&fwd_extras, unsafe { nil }, mm_spans, mm_ids)
	} else {
		init_seg_ids = h.encode_chat_prompt_ids(msgs, tools, enable_think, preserve_think,
			custom_tpl, fwd_extras.reasoning_effort)
	}
	router := cognition.new_loop_router(cfg.loop_passes, cfg.loop_passes > 1)
	loop_dec := router.resolve(enable_think, req_loops, req_cd)

	req_id := h.next_req_id('chatcmpl')
	conn_req_id, _ := get_conn_request_context(conn.handle)
	fwd_extras.request_id = if conn_req_id.len > 0 { conn_req_id } else { req_id }
	created := time.now().unix()
	model_name := (req_map['model'] or { json2.Any(cfg.served_name) }).str()
	chunk_pfx := 'data: {"id":${jstr(req_id)},"object":"chat.completion.chunk","created":${created},"model":${jstr(model_name)},"choices":['
	mut emit := &SseEmitState{}
	mut conn_ptr := &conn
	defer {
		finalize_sse_stream(mut conn, mut emit)
	}
	t_stream_start := time.sys_mono_now()
	fwd_extras.is_disconnected = fn [conn_ptr] () bool {
		return is_tcp_peer_closed(conn_ptr)
	}
	fwd_extras.on_keepalive = fn [mut emit, mut conn_ptr] () bool {
		if !emit.headers_sent {
			write_sse_headers(mut conn_ptr) or {
				emit.write_ok = false
				return false
			}
			emit.headers_sent = true
		}
		write_sse_chunk(mut conn_ptr, ': keep-alive\n\n') or {
			emit.write_ok = false
			return false
		}
		return true
	}
	if return_progress {
		fwd_extras.on_progress = fn [mut emit, mut conn_ptr, chunk_pfx, t_stream_start] (processed int, total int, cached int) bool {
			if !emit.headers_sent {
				write_sse_headers(mut conn_ptr) or {
					emit.write_ok = false
					return false
				}
				emit.headers_sent = true
			}
			elapsed_ms := f64(time.sys_mono_now() - t_stream_start) / 1e6
			prog_evt := '${chunk_pfx}],"prompt_progress":{"total":${total},"processed":${processed},"cache":${cached},"time_ms":${elapsed_ms:.3f}}}\n\n'
			write_sse_chunk(mut conn_ptr, prog_evt) or {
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
	mut h_ptr := &h

	tool_choice_none := is_openai_tool_choice_none(req_map)
	wire_dialect_len := (req_map['wire_dialect'] or { json2.Any('') }).str().len
	capture_stream_content := !tool_choice_none && (tools.len > 0 || wire_dialect_len > 0)
	for ci := 0; ci < n_choices; ci++ {
		mut c_params := params
		if ci > 0 && c_params.seed >= 0 {
			c_params.seed += i64(ci)
		}
		emit.tool_idx = 0
		mut lp_cap := &JobCapture{}
		mut lp_cursor := 0
		mut lp_cur_ptr := &lp_cursor
		c_extras := with_capture_and_media(&fwd_extras, lp_cap, []model.ImageEmbedSpan{}, []u32{})
		c_extras_init := if media.len == 0 && init_seg_ids.len > 0 {
			with_capture_and_media(&c_extras, lp_cap, []model.ImageEmbedSpan{}, init_seg_ids)
		} else {
			c_extras
		}
		choice_pfx := '${chunk_pfx}{"index":${ci},"delta":'
		on_start := fn [mut emit, mut conn_ptr, choice_pfx] (_prompt_toks int) bool {
			if !emit.headers_sent {
				write_sse_headers(mut conn_ptr) or {
					emit.write_ok = false
					return false
				}
				emit.headers_sent = true
			}
			role_evt := '${choice_pfx}{"role":"assistant","content":""},"finish_reason":null}]}\n\n'
			write_sse_chunk(mut conn_ptr, role_evt) or {
				emit.write_ok = false
				return false
			}
			return true
		}
		mut tc_st := &ChatStreamToolState{}
		mut stream_content := &StreamFallbackCapture{}
		mut srv_buf := &StreamServerToolBuf{}
		srv_tools_on := cfg.server_tools_enabled
		on_delta := fn [mut emit, mut conn_ptr, mut h_ptr, mut lp_cap, mut lp_cur_ptr, mut tc_st, mut stream_content, mut srv_buf, srv_tools_on, req_id, ci, choice_pfx, want_logprobs, top_logprobs, parallel_tool_calls, tool_choice_none, tools, capture_stream_content] (d cognition.StreamDelta) bool {
			if d.reasoning.len > 0 {
				emit.out_sb.go_back_to(0)
				emit.out_sb.write_string(choice_pfx)
				emit.out_sb.write_string('{"reasoning_content":')
				write_json_escaped(mut emit.out_sb, d.reasoning)
				emit.out_sb.write_string('},"finish_reason":null}]}\n\n')
				write_sse_chunk_sb(mut conn_ptr, mut emit.out_sb) or {
					emit.write_ok = false
					return false
				}
			}
			if d.content.len > 0 {
				if capture_stream_content {
					stream_content.append(d.content)
				}
				mut lp_part := ''
				if want_logprobs {
					mut step_lps := []TokenLogprob{}
					// Hold fwd_state.mu only to snapshot captured logprobs; never perform socket I/O under locks.
					h_ptr.fwd_state.mu.@lock()
					cur := unsafe { *lp_cur_ptr }
					if lp_cap.logprobs.len > cur {
						step_lps = lp_cap.logprobs[cur..].clone()
						unsafe {
							*lp_cur_ptr = lp_cap.logprobs.len
						}
					}
					h_ptr.fwd_state.mu.unlock()
					if step_lps.len == 0 {
						step_lps = h_ptr.synthesize_logprobs_for_text(d.content)
					}
					lp_part = ',"logprobs":${h_ptr.format_chat_logprobs_json(step_lps, top_logprobs)}'
				}
				emit.out_sb.go_back_to(0)
				emit.out_sb.write_string(choice_pfx)
				emit.out_sb.write_string('{"content":')
				write_json_escaped(mut emit.out_sb, d.content)
				emit.out_sb.write_u8(`}`)
				if lp_part.len > 0 {
					emit.out_sb.write_string(lp_part)
				}
				emit.out_sb.write_string(',"finish_reason":null}]}\n\n')
				write_sse_chunk_sb(mut conn_ptr, mut emit.out_sb) or {
					emit.write_ok = false
					return false
				}
			}
			if td := d.tool_call_delta {
				if srv_tools_on && is_server_tool(td.name) { return true }
				evts, next_idx := process_chat_stream_tool_call_delta(mut tc_st, emit.tool_idx, &td, tools, req_id, ci, choice_pfx, parallel_tool_calls, tool_choice_none)
				emit.tool_idx = next_idx
				for evt in evts {
					write_sse_chunk(mut conn_ptr, evt) or {
						emit.write_ok = false
						return false
					}
				}
			}
			if tc := d.tool_call {
				if srv_tools_on && is_server_tool(tc.name) {
					if srv_buf.tcs.len < 64 {
						srv_buf.tcs << tc
					}
					return true
				}
				evts, next_idx := process_chat_stream_tool_call(mut tc_st, emit.tool_idx, tc, tools, req_id, ci, choice_pfx, parallel_tool_calls, tool_choice_none)
				emit.tool_idx = next_idx
				for evt in evts {
					write_sse_chunk(mut conn_ptr, evt) or {
						emit.write_ok = false
						return false
					}
				}
			}
			return true
		}

		mut prompt_toks, mut comp_toks, mut acc_pred, mut rej_pred, mut finish_reason, _, _, cached_prefix := h.stream_scheduled_request_with_cache(prompt,
			&c_params, loop_dec, ban_eos, tools_json, response_format_json, &c_extras_init, on_start, on_delta)
		if srv_buf.tcs.len > 0 && emit.tool_idx == 0 && emit.write_ok {
			finish_reason, prompt_toks, comp_toks, acc_pred, rej_pred = h.stream_chat_server_tool_followup(mut conn, mut emit, choice_pfx, msgs, tools, enable_think, preserve_think, custom_tpl, &c_params, loop_dec, ban_eos, tools_json, response_format_json, &c_extras, req_id, srv_buf.tcs, prompt_toks, comp_toks, acc_pred, rej_pred)
		}
		srv_buf.tcs.clear()
		if finish_reason == 'overloaded' {
			if !emit.headers_sent {
				write_http_response_logged(mut conn, err_resp(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded'), false, '/v1/chat/completions')
			} else {
				if !write_sse_chunk_logged(mut conn, 'event: error\ndata: {"type":"error","error":{"message":"Scheduler queue/batch capacity exceeded","type":"overloaded_error","code":"overloaded"}}\n\n', '/v1/chat/completions') {
					emit.write_ok = false
				}
				finalize_sse_stream(mut conn, mut emit)
			}
			return
		}
		if !emit.write_ok {
			return
		}
		if !emit.headers_sent {
			write_sse_headers(mut conn) or {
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
			schema := find_tool_schema_json(tools, tc_st.name)
			close_frag := closing_tool_args_fragment(&tc_st.arg_st, schema)
			tc_st.arg_st.reset()
			tc_st.live = false
			tc_st.name = ''
			tc_st.closed_by_delta = false
			tc_st.closed_name = ''
			emit.tool_idx++
			evt := '${choice_pfx}{"tool_calls":[{"index":${idx},"function":{"arguments":${jstr(close_frag)}}}]},"finish_reason":null}]}\n\n'
			if !write_sse_chunk_logged(mut conn, evt, '/v1/chat/completions') {
				return
			}
		} else if capture_stream_content && emit.tool_idx == 0 && stream_content.len() > 0 {
			rec_tcs := collect_stream_fallback_tool_calls(mut stream_content, tools, finish_reason, msgs, req_map, tool_choice_none, parallel_tool_calls, req_id, '/v1/chat/completions')
			for tc in rec_tcs {
				if !parallel_tool_calls && emit.tool_idx >= 1 {
					break
				}
				idx := emit.tool_idx
				schema := find_tool_schema_json(tools, tc.name)
				call_id := if ci == 0 {
					'call_${req_id}_${idx}'
				} else {
					'call_${req_id}_${ci}_${idx}'
				}
				tc_json := encode_tool_call_json_with_schema(tc, idx, call_id, schema)
				emit.tool_idx++
				evt := '${choice_pfx}{"tool_calls":[${tc_json}]},"finish_reason":null}]}\n\n'
				if !write_sse_chunk_logged(mut conn, evt, '/v1/chat/completions') {
					return
				}
			}
		}
		eff_finish := if emit.tool_idx > 0 && finish_reason != 'length' {
			'tool_calls'
		} else if finish_reason == 'tool_calls' && emit.tool_idx == 0 {
			'stop'
		} else {
			finish_reason
		}
		fin_evt := '${choice_pfx}{},"finish_reason":${jstr(eff_finish)}}]}\n\n'
		if !write_sse_chunk_logged(mut conn, fin_evt, '/v1/chat/completions') {
			return
		}
		if ci == n_choices - 1 && include_usage {
			total_toks := total_prompt_toks + total_comp_toks
			usage_evt := '${chunk_pfx}],"usage":{"prompt_tokens":${total_prompt_toks},"prompt_tokens_details":{"cached_tokens":${total_cached_prefix}},"completion_tokens":${total_comp_toks},"total_tokens":${total_toks},"accepted_prediction_tokens":${total_acc_pred},"rejected_prediction_tokens":${total_rej_pred},"loop_passes":${loop_dec.passes}},"timings":${lp_cap.timings.to_json()}}\n\n'
			if !write_sse_chunk_logged(mut conn, usage_evt, '/v1/chat/completions') {
				return
			}
		}
	}
	if !emit.headers_sent {
		if !write_sse_headers_logged(mut conn, '/v1/chat/completions') {
			return
		}
		emit.headers_sent = true
	}
	if !write_sse_chunk_logged(mut conn, 'data: [DONE]\n\n', '/v1/chat/completions') {
		return
	}
	finalize_sse_stream(mut conn, mut emit)
}

struct ChatStreamToolState {
mut:
	live            bool
	name            string
	raw_name        string
	closed_by_delta bool
	closed_name     string
	closed_raw_name string
	arg_st          StreamedToolArgState
}

fn process_chat_stream_tool_call_delta(mut st ChatStreamToolState, tool_idx int, td &cognition.ToolCallDelta, tools []tokenizer.ChatTool, req_id string, ci int, choice_pfx string, parallel_tool_calls bool, tool_choice_none bool) ([]string, int) {
	mut evts := []string{}
	mut cur_idx := tool_idx
	if tool_choice_none || (!parallel_tool_calls && cur_idx >= 1) {
		return evts, cur_idx
	}
	if td.is_start {
		if st.live {
			prev_schema := find_tool_schema_json(tools, st.name)
			prev_close := closing_tool_args_fragment(&st.arg_st, prev_schema)
			evts << '${choice_pfx}{"tool_calls":[{"index":${cur_idx},"function":{"arguments":${jstr(prev_close)}}}]},"finish_reason":null}]}\n\n'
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
		emit_name, extracted_id := cognition.split_bled_call_id_suffix(td.name, offered_names)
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
		evts << '${choice_pfx}{"tool_calls":[{"index":${cur_idx},"id":${jstr(call_id)},"type":"function","function":{"name":${jstr(emit_name)},"arguments":"{"}}]},"finish_reason":null}]}\n\n'
	}
	if st.live && td.arg_key.len > 0 {
		schema := find_tool_schema_json(tools, st.name)
		frag := advance_streamed_tool_arg(mut st.arg_st, td, schema)
		if frag.len > 0 {
			evts << '${choice_pfx}{"tool_calls":[{"index":${cur_idx},"function":{"arguments":${jstr(frag)}}}]},"finish_reason":null}]}\n\n'
		}
	}
	if td.is_end && st.live {
		schema := find_tool_schema_json(tools, st.name)
		close_frag := closing_tool_args_fragment(&st.arg_st, schema)
		closed_name := if st.name.len > 0 { st.name } else { td.name }
		closed_raw := if st.raw_name.len > 0 { st.raw_name } else { td.name }
		st.arg_st.reset()
		st.live = false
		st.name = ''
		st.raw_name = ''
		st.closed_by_delta = true
		st.closed_name = closed_name
		st.closed_raw_name = closed_raw
		evts << '${choice_pfx}{"tool_calls":[{"index":${cur_idx},"function":{"arguments":${jstr(close_frag)}}}]},"finish_reason":null}]}\n\n'
		cur_idx++
	}
	return evts, cur_idx
}

fn process_chat_stream_tool_call(mut st ChatStreamToolState, tool_idx int, tc cognition.ParsedToolCall, tools []tokenizer.ChatTool, req_id string, ci int, choice_pfx string, parallel_tool_calls bool, tool_choice_none bool) ([]string, int) {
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
		schema := find_tool_schema_json(tools, st.name)
		close_frag := closing_tool_args_fragment(&st.arg_st, schema)
		st.arg_st.reset()
		st.live = false
		st.name = ''
		st.raw_name = ''
		st.closed_by_delta = false
		st.closed_name = ''
		st.closed_raw_name = ''
		evts << '${choice_pfx}{"tool_calls":[{"index":${cur_idx},"function":{"arguments":${jstr(close_frag)}}}]},"finish_reason":null}]}\n\n'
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
		rep := cognition.repair_tool_call(tc, tools, []string{})
		rep_tc := cognition.ParsedToolCall{
			name: rep.name
			args: rep.args
		}
		schema := find_tool_schema_json(tools, rep.name)
		raw_tc_id := tc.id.trim_space()
		call_id := if rep.call_id.len > 0
			&& (raw_tc_id.len == 0 || raw_tc_id.starts_with('call_chatcmpl-')) {
			rep.call_id
		} else if ci == 0 {
			'call_${req_id}_${cur_idx}'
		} else {
			'call_${req_id}_${ci}_${cur_idx}'
		}
		tc_json := encode_tool_call_json_with_schema(rep_tc, cur_idx, call_id, schema)
		evts << '${choice_pfx}{"tool_calls":[${tc_json}]},"finish_reason":null}]}\n\n'
		cur_idx++
	}
	return evts, cur_idx
}

fn (mut h Handler) stream_completions_map(raw_map map[string]json2.Any, mut conn net.TcpConn) {
	req_map := unpack_extra_body(raw_map)
	cfg := h.cfg_store.snapshot()

	prompts := parse_completions_prompts(req_map) or {
		write_http_response_logged(mut conn, err_resp(.bad_request, err.msg(), 'invalid_prompt'), false, '/v1/completions')
		return
	}
	suffix := parse_completions_suffix(req_map) or {
		write_http_response_logged(mut conn, err_resp(.bad_request, err.msg(), 'invalid_suffix'), false, '/v1/completions')
		return
	}
	zero_max_tokens := parse_completions_zero_max_tokens(req_map) or {
		write_http_response_logged(mut conn, err_resp(.bad_request, err.msg(), 'invalid_max_tokens'), false, '/v1/completions')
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
	logit_bias := h.parse_logit_bias_with_text(req_map)
	want_logprobs, top_logprobs := parse_logprobs_opts(req_map)
	if logit_bias.len > 0 {
		stop_ids_check := h.cached_stop_ids(false)
		for sid in stop_ids_check {
			if bv := logit_bias[int(sid)] {
				if bv <= -100.0 {
					ban_eos = true
				}
			}
		}
	}
	_, _, _, _ := parse_loopcd_overrides(req_map) or {
		write_http_response_logged(mut conn, err_resp(.bad_request, err.msg(), 'invalid_loopcd'), false, '/v1/completions')
		return
	}
	return_progress := parse_return_progress_opt(req_map, '')
	mut fwd_extras := parse_request_budget_extras(req_map, logit_bias, want_logprobs, top_logprobs) or {
		write_http_response_logged(mut conn, err_resp(.bad_request, err.msg(), 'invalid_request_error'), false, '/v1/completions')
		return
	}
	n_choices := if fwd_extras.n_branches > 1 { fwd_extras.n_branches } else { 1 }
	if n_choices > 16 {
		write_http_response(mut conn, err_resp(.bad_request, 'n must be in 1..16', 'invalid_n'), false) or {
			eprintln('[server] stream_completions invalid_n write failed: ${err}')
		}
		return
	}
	if fwd_extras.best_of > 1 {
		write_http_response(mut conn, err_resp(.bad_request, 'best_of > 1 is not supported with stream=true', 'invalid_request_error'), false) or {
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
	params := parse_sampler_params(req_map)
	tools_json, response_format_json := extract_template_json(req_map)
	router := cognition.new_loop_router(cfg.loop_passes, cfg.loop_passes > 1)
	loop_dec := router.resolve(false, req_loops, req_cd)

	req_id := h.next_req_id('cmpl')
	conn_req_id, _ := get_conn_request_context(conn.handle)
	fwd_extras.request_id = if conn_req_id.len > 0 { conn_req_id } else { req_id }
	created := time.now().unix()
	model_name := (req_map['model'] or { json2.Any(cfg.served_name) }).str()
	cmpl_pfx := 'data: {"id":${jstr(req_id)},"object":"text_completion","created":${created},"model":${jstr(model_name)},"choices":['
	mut emit := &SseEmitState{}
	mut conn_ptr := &conn
	defer {
		finalize_sse_stream(mut conn, mut emit)
	}
	t_cmpl_start := time.sys_mono_now()
	fwd_extras.is_disconnected = fn [conn_ptr] () bool {
		return is_tcp_peer_closed(conn_ptr)
	}
	fwd_extras.on_keepalive = fn [mut emit, mut conn_ptr] () bool {
		if !emit.headers_sent {
			write_sse_headers(mut conn_ptr) or {
				emit.write_ok = false
				return false
			}
			emit.headers_sent = true
		}
		write_sse_chunk(mut conn_ptr, ': keep-alive\n\n') or {
			emit.write_ok = false
			return false
		}
		return true
	}
	if return_progress {
		fwd_extras.on_progress = fn [mut emit, mut conn_ptr, cmpl_pfx, t_cmpl_start] (processed int, total int, cached int) bool {
			if !emit.headers_sent {
				write_sse_headers(mut conn_ptr) or {
					emit.write_ok = false
					return false
				}
				emit.headers_sent = true
			}
			elapsed_ms := f64(time.sys_mono_now() - t_cmpl_start) / 1e6
			prog_evt := '${cmpl_pfx}],"prompt_progress":{"total":${total},"processed":${processed},"cache":${cached},"time_ms":${elapsed_ms:.3f}}}\n\n'
			write_sse_chunk(mut conn_ptr, prog_evt) or {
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
					write_sse_headers(mut conn_ptr) or {
						emit.write_ok = false
						return
					}
					emit.headers_sent = true
				}
				total_prompt_toks += h.encode_prompt(prompt).len
				if echo && prompt.len > 0 {
					write_sse_chunk(mut conn, '${choice_pfx}${jstr(prompt)},"finish_reason":null}]}\n\n') or {
						emit.write_ok = false
						eprintln('[server] stream_completions zero_max_tokens echo write failed: ${err}')
						return
					}
				}
				if suffix.len > 0 {
					write_sse_chunk(mut conn, '${choice_pfx}${jstr(suffix)},"finish_reason":null}]}\n\n') or {
						emit.write_ok = false
						eprintln('[server] stream_completions zero_max_tokens suffix write failed: ${err}')
						return
					}
				}
				if slot_idx < total_slots || !include_usage {
					write_sse_chunk(mut conn, '${choice_pfx}"","finish_reason":"length"}]}\n\n') or {
						emit.write_ok = false
						eprintln('[server] stream_completions zero_max_tokens finish write failed: ${err}')
						return
					}
				} else {
					total_toks := total_prompt_toks + total_comp_toks
					write_sse_chunk(mut conn, '${choice_pfx}"","finish_reason":"length"}],"usage":{"prompt_tokens":${total_prompt_toks},"completion_tokens":${total_comp_toks},"total_tokens":${total_toks},"accepted_prediction_tokens":${total_acc_pred},"rejected_prediction_tokens":${total_rej_pred}}}\n\n') or {
						emit.write_ok = false
						eprintln('[server] stream_completions zero_max_tokens usage write failed: ${err}')
						return
					}
				}
				continue
			}

			mut lp_cap := &JobCapture{}
			mut lp_cursor := 0
			mut lp_cur_ptr := &lp_cursor
			c_extras := with_capture_and_media(&fwd_extras, lp_cap, []model.ImageEmbedSpan{}, []u32{})
			on_start := fn [mut emit, mut conn_ptr, choice_pfx, echo, prompt] (_prompt_toks int) bool {
				if !emit.headers_sent {
					write_sse_headers(mut conn_ptr) or {
						emit.write_ok = false
						return false
					}
					emit.headers_sent = true
				}
				if echo && prompt.len > 0 {
					write_sse_chunk(mut conn_ptr, '${choice_pfx}${jstr(prompt)},"finish_reason":null}]}\n\n') or {
						emit.write_ok = false
						return false
					}
				}
				return true
			}
			mut h_ptr2 := &h
			on_delta := fn [mut emit, mut conn_ptr, mut h_ptr2, mut lp_cap, mut lp_cur_ptr, choice_pfx, want_logprobs, top_logprobs] (d cognition.StreamDelta) bool {
				chunk_txt := d.reasoning + d.content
				if chunk_txt.len > 0 {
					emit.out_sb.go_back_to(0)
					emit.out_sb.write_string(choice_pfx)
					write_json_escaped(mut emit.out_sb, chunk_txt)
					if want_logprobs {
						mut step_lps := []TokenLogprob{}
						h_ptr2.fwd_state.mu.@lock()
						cur := unsafe { *lp_cur_ptr }
						if lp_cap.logprobs.len > cur {
							step_lps = lp_cap.logprobs[cur..].clone()
							unsafe {
								*lp_cur_ptr = lp_cap.logprobs.len
							}
						}
						h_ptr2.fwd_state.mu.unlock()
						if step_lps.len == 0 && h_ptr2.opts.infer_fn != none {
							step_lps = h_ptr2.synthesize_logprobs_for_text(chunk_txt)
						}
						if step_lps.len > 0 {
							emit.out_sb.write_string(',"logprobs":')
							emit.out_sb.write_string(h_ptr2.format_completion_logprobs_json(step_lps, top_logprobs))
						}
					}
					emit.out_sb.write_string(',"finish_reason":null}]}\n\n')
					write_sse_chunk_sb(mut conn_ptr, mut emit.out_sb) or {
						emit.write_ok = false
						return false
					}
				}
				return true
			}

			prompt_toks, comp_toks, acc_pred, rej_pred, finish_reason, _ := h.stream_scheduled_request_opts(prompt,
				&c_params, loop_dec, ban_eos, tools_json, response_format_json, &c_extras, on_start, on_delta)
			if finish_reason == 'overloaded' {
				if !emit.headers_sent {
					write_http_response(mut conn, err_resp(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded'), false) or {
						eprintln('[server] stream_completions overloaded response write failed: ${err}')
					}
				} else {
					write_sse_chunk(mut conn, 'event: error\ndata: {"type":"error","error":{"message":"Scheduler queue/batch capacity exceeded","type":"overloaded_error","code":"overloaded"}}\n\n') or {
						emit.write_ok = false
						eprintln('[server] stream_completions overloaded sse write failed: ${err}')
					}
					finalize_sse_stream(mut conn, mut emit)
				}
				return
			}
			if !emit.write_ok {
				return
			}
			if !emit.headers_sent {
				write_sse_headers(mut conn) or {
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
				write_sse_chunk(mut conn, '${choice_pfx}${jstr(suffix)},"finish_reason":null}]}\n\n') or {
					emit.write_ok = false
					eprintln('[server] stream_completions suffix sse write failed: ${err}')
					return
				}
			}
			if slot_idx < total_slots || !include_usage {
				write_sse_chunk(mut conn, '${choice_pfx}"","finish_reason":${jstr(finish_reason)}}]}\n\n') or {
					emit.write_ok = false
					eprintln('[server] stream_completions finish sse write failed: ${err}')
					return
				}
			} else {
				total_toks := total_prompt_toks + total_comp_toks
				fin_evt := '${choice_pfx}"","finish_reason":${jstr(finish_reason)}}],"usage":{"prompt_tokens":${total_prompt_toks},"completion_tokens":${total_comp_toks},"total_tokens":${total_toks},"accepted_prediction_tokens":${total_acc_pred},"rejected_prediction_tokens":${total_rej_pred}}}\n\n'
				write_sse_chunk(mut conn, fin_evt) or {
					emit.write_ok = false
					eprintln('[server] stream_completions usage sse write failed: ${err}')
					return
				}
			}
		}
	}
	if !emit.headers_sent {
		if !write_sse_headers_logged(mut conn, '/v1/completions') {
			return
		}
		emit.headers_sent = true
	}
	if !write_sse_chunk_logged(mut conn, 'data: [DONE]\n\n', '/v1/completions') {
		return
	}
	finalize_sse_stream(mut conn, mut emit)
}
