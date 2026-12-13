module server

import cognition
import json2
import model
import net
import net.http
import strings
import time
import tokenizer

fn encode_utf8_bytes_json(s string) string {
	bs := s.bytes()
	if bs.len == 0 {
		return '[]'
	}
	mut sb := strings.new_builder(bs.len * 4 + 2)
	sb.write_u8(`[`)
	for i, b in bs {
		if i > 0 {
			sb.write_u8(`,`)
		}
		sb.write_string(int(b).str())
	}
	sb.write_u8(`]`)
	return sb.str()
}

fn (mut h Handler) decode_logprob_token(tid u32) string {
	if tk := h.tok {
		return tk.decode([tid])
	}
	if tid > 0 && tid <= 256 {
		return [u8(tid - 1)].bytestr()
	}
	return ''
}

fn (mut h Handler) synthesize_logprobs_for_text(text string) []TokenLogprob {
	if text.len == 0 {
		return []TokenLogprob{}
	}
	ids := h.encode_prompt(text)
	mut out := []TokenLogprob{cap: ids.len}
	for id in ids {
		out << TokenLogprob{
			token_id: id
			logprob:  f32(0.0)
		}
	}
	return out
}

fn (mut h Handler) format_chat_logprobs_json(lps []TokenLogprob, top_n int) string {
	if lps.len == 0 {
		return 'null'
	}
	mut sb := strings.new_builder(lps.len * 96 + 32)
	sb.write_string('{"content":[')
	for i, lp in lps {
		if i > 0 {
			sb.write_u8(`,`)
		}
		tok_s := h.decode_logprob_token(lp.token_id)
		bytes_json := encode_utf8_bytes_json(tok_s)
		val := sanitize_f32(lp.logprob)
		top_json := if top_n > 0 {
			'[{"token":${jstr(tok_s)},"logprob":${val:.6f},"bytes":${bytes_json}}]'
		} else {
			'[]'
		}
		sb.write_string('{"token":${jstr(tok_s)},"logprob":${val:.6f},"bytes":${bytes_json},"top_logprobs":${top_json}}')
	}
	sb.write_string(']}')
	return sb.str()
}

fn (mut h Handler) format_completion_logprobs_json(lps []TokenLogprob, top_n int) string {
	if lps.len == 0 {
		return 'null'
	}
	mut toks_sb := strings.new_builder(lps.len * 16)
	mut vals_sb := strings.new_builder(lps.len * 12)
	mut tops_sb := strings.new_builder(lps.len * 24)
	for i, lp in lps {
		if i > 0 {
			toks_sb.write_u8(`,`)
			vals_sb.write_u8(`,`)
			tops_sb.write_u8(`,`)
		}
		tok_s := h.decode_logprob_token(lp.token_id)
		val := sanitize_f32(lp.logprob)
		toks_sb.write_string(jstr(tok_s))
		vals_sb.write_string('${val:.6f}')
		if top_n > 0 {
			tops_sb.write_string('{${jstr(tok_s)}:${val:.6f}}')
		} else {
			tops_sb.write_string('{}')
		}
	}
	return '{"tokens":[${toks_sb.str()}],"token_logprobs":[${vals_sb.str()}],"top_logprobs":[${tops_sb.str()}]}'
}

fn (mut h Handler) format_prompt_logprobs_json(lps []TokenLogprob) string {
	if lps.len == 0 {
		return '[]'
	}
	mut sb := strings.new_builder(lps.len * 96 + 8)
	sb.write_u8(`[`)
	for i, lp in lps {
		if i > 0 {
			sb.write_u8(`,`)
		}
		if i == 0 {
			sb.write_string('null')
			continue
		}
		tok_s := h.decode_logprob_token(lp.token_id)
		val := sanitize_f32(lp.logprob)
		rk := if lp.rank > 0 { lp.rank } else { 1 }
		sb.write_string('{"${lp.token_id}":{"logprob":${val:.6f},"rank":${rk},"decoded_token":${jstr(tok_s)}}')
		mut top_rk := 1
		for te in lp.top_tokens {
			if te.token_id == lp.token_id {
				top_rk++
				continue
			}
			te_s := h.decode_logprob_token(te.token_id)
			te_v := sanitize_f32(te.logprob)
			sb.write_string(',"${te.token_id}":{"logprob":${te_v:.6f},"rank":${top_rk},"decoded_token":${jstr(te_s)}}')
			top_rk++
		}
		sb.write_u8(`}`)
	}
	sb.write_u8(`]`)
	return sb.str()
}

fn with_grammar_src(base RequestForwardExtras, grammar_src string) RequestForwardExtras {
	return RequestForwardExtras{
		logit_bias:             base.logit_bias
		want_logprobs:          base.want_logprobs
		top_logprobs:           base.top_logprobs
		prompt_logprobs_n:      base.prompt_logprobs_n
		candidate_token_ids:    base.candidate_token_ids
		min_tokens:             base.min_tokens
		n_branches:             base.n_branches
		best_of:                base.best_of
		thinking_budget_tokens: base.thinking_budget_tokens
		reasoning_effort:       base.reasoning_effort
		is_decision_only:       base.is_decision_only
		is_extraction:          base.is_extraction
		extraction_fields:      base.extraction_fields
		prefilled_tpl_prefix:   base.prefilled_tpl_prefix
		grammar_src:            grammar_src
		checkpoint_positions:   base.checkpoint_positions
		image_spans:            base.image_spans
		override_prompt_ids:    base.override_prompt_ids
		has_loopcd_omega:       base.has_loopcd_omega
		loopcd_omega:           base.loopcd_omega
		has_loopcd_ref:         base.has_loopcd_ref
		loopcd_ref:             base.loopcd_ref
		return_progress:        base.return_progress
		return_timings:         base.return_timings
		cancel_epoch:           base.cancel_epoch
		capture:                base.capture
		is_disconnected:        base.is_disconnected
		on_keepalive:           base.on_keepalive
		on_progress:            base.on_progress
	}
}

fn extract_recent_tool_history(msgs []tokenizer.ChatMessage) []string {
	mut hist := []string{}
	for m in msgs {
		for tc in m.tool_calls {
			if tc.name.len > 0 {
				hist << tc.name
			}
		}
	}
	return hist
}

fn validate_and_compile_response_format_grammar(rf_type string, rfm map[string]json2.Any) (string, ?http.Response) {
	if rf_type == 'json_object' {
		return cognition.json_object_gbnf_src(), none
	}
	if rf_type != 'json_schema' {
		return '', none
	}
	mut actual_schema_str := '{}'
	if js := rfm['json_schema'] {
		if js is map[string]json2.Any {
			jsm := js as map[string]json2.Any
			if sc := jsm['schema'] {
				actual_schema_str = sc.json_str()
			} else {
				actual_schema_str = js.json_str()
			}
		} else {
			actual_schema_str = js.json_str()
		}
	} else if sc := rfm['schema'] {
		actual_schema_str = sc.json_str()
	}
	vres := cognition.validate_json_schema_grammar(actual_schema_str, cognition.GrammarLimits{})
	if !vres.ok {
		return '', json_resp(.bad_request, vres.err.format_error_envelope())
	}
	gbnf_src := cognition.compile_json_schema_to_gbnf_src(actual_schema_str) or {
		return '', err_resp(.bad_request, 'Invalid json_schema: ${err}', 'invalid_schema')
	}
	return gbnf_src, none
}

fn with_capture_and_media(base RequestForwardExtras, cap &JobCapture, mm_spans []model.ImageEmbedSpan, mm_ids []u32) RequestForwardExtras {
	return RequestForwardExtras{
		logit_bias:             base.logit_bias
		want_logprobs:          base.want_logprobs
		top_logprobs:           base.top_logprobs
		prompt_logprobs_n:      base.prompt_logprobs_n
		candidate_token_ids:    base.candidate_token_ids
		min_tokens:             base.min_tokens
		n_branches:             base.n_branches
		best_of:                base.best_of
		thinking_budget_tokens: base.thinking_budget_tokens
		reasoning_effort:       base.reasoning_effort
		is_decision_only:       base.is_decision_only
		is_extraction:          base.is_extraction
		extraction_fields:      base.extraction_fields
		prefilled_tpl_prefix:   base.prefilled_tpl_prefix
		grammar_src:            base.grammar_src
		checkpoint_positions:   base.checkpoint_positions
		image_spans:            if mm_spans.len > 0 { mm_spans } else { base.image_spans }
		override_prompt_ids:    if mm_ids.len > 0 { mm_ids } else { base.override_prompt_ids }
		has_loopcd_omega:       base.has_loopcd_omega
		loopcd_omega:           base.loopcd_omega
		has_loopcd_ref:         base.has_loopcd_ref
		loopcd_ref:             base.loopcd_ref
		return_progress:        base.return_progress
		return_timings:         base.return_timings
		cancel_epoch:           base.cancel_epoch
		capture:                if cap != unsafe { nil } { cap } else { base.capture }
		is_disconnected:        base.is_disconnected
		on_keepalive:           base.on_keepalive
		on_progress:            base.on_progress
	}
}

fn parse_parallel_tool_calls(req_map map[string]json2.Any) bool {
	if v := req_map['parallel_tool_calls'] {
		if !(v is json2.Null) {
			return v.bool()
		}
	}
	return true
}

fn is_openai_tool_choice_none(req_map map[string]json2.Any) bool {
	tc_any := req_map['tool_choice'] or { return false }
	if tc_any is string {
		return tc_any.trim_space().to_lower() == 'none'
	}
	return false
}

fn apply_openai_tool_choice(req_map map[string]json2.Any, mut tools []tokenizer.ChatTool, mut msgs []tokenizer.ChatMessage) ! {
	tc_any := req_map['tool_choice'] or { return }
	match tc_any {
		json2.Null {}
		string {
			mode := tc_any.trim_space().to_lower()
			match mode {
				'none' {
					tools = []tokenizer.ChatTool{}
				}
				'auto', '' {}
				'required', 'any' {
					if tools.len == 0 {
						return error('tool_choice `${mode}` requires at least one tool')
					}
					msgs << tokenizer.ChatMessage{
						role:    'system'
						content: 'You MUST call one of the provided tools.'
					}
				}
				else {
					return error('Unsupported tool_choice value: ${tc_any}')
				}
			}
		}
		else {
			tcm := tc_any.as_map()
			mut fn_name := ''
			if fn_any := tcm['function'] {
				fn_name = (fn_any.as_map()['name'] or { json2.Any('') }).str()
			} else if n_any := tcm['name'] {
				fn_name = n_any.str()
			}
			if fn_name.len > 0 {
				mut filtered := []tokenizer.ChatTool{}
				for t in tools {
					if t.function.name == fn_name {
						filtered << t
					}
				}
				if filtered.len == 0 {
					return error('tool_choice function `${fn_name}` not found in tools')
				}
				tools = filtered.clone()
				msgs << tokenizer.ChatMessage{
					role:    'system'
					content: 'You MUST call the tool `${fn_name}`.'
				}
			}
		}
	}
}

fn (mut h Handler) handle_chat_completions(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'Method not allowed', 'method_not_allowed')
	}
	cfg := h.cfg_store.snapshot()
	raw_req_map := decode_json_object(req.data) or {
		return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	mut req_map := unpack_extra_body(raw_req_map)
	h.prepare_server_tools_and_guards(mut req_map, 'chat', '/v1/chat/completions')

	stream := if sv := req_map['stream'] { !(sv is json2.Null) && sv.bool() } else { false }
	mut enable_think, enable_think_explicit, preserve_think := resolve_thinking_template_flags(req_map,
		true)
	custom_tpl := if cv := req_map['chat_template'] { if cv is json2.Null { '' } else { cv.str() } } else { '' }
	req_loops := if lv := req_map['loop_passes'] { if lv is json2.Null { 0 } else { lv.int() } } else { 0 }
	mut req_cd := ?bool(none)
	if v := req_map['use_loop_cd'] {
		if !(v is json2.Null) {
			req_cd = v.bool()
		}
	}
	n_choices := if nv := req_map['n'] { if nv is json2.Null { 1 } else { nv.int() } } else { 1 }
	if n_choices < 1 || n_choices > 16 {
		return err_resp(.bad_request, 'n must be in 1..16', 'invalid_n')
	}
	mut ban_eos := if bv := req_map['ban_eos_token'] { !(bv is json2.Null) && bv.bool() } else { false }
	logit_bias := parse_logit_bias(req_map)
	want_logprobs, top_logprobs := parse_logprobs_opts(req_map)
	// Accept banned_strings, banned_tokens, logit_bias (OpenAI-compatible extensions)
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
	prog_hdr := req.header.get_custom('X-ES-Include-Progress') or { '' }
	return_progress := parse_return_progress_opt(req_map, prog_hdr)
	mut req_cap := &JobCapture{}
	mut fwd_extras := with_capture_and_media(parse_request_budget_extras(req_map, logit_bias, want_logprobs, top_logprobs),
		req_cap, []model.ImageEmbedSpan{}, []u32{})
	if !enable_think_explicit && is_thinking_disabled_effort(fwd_extras.reasoning_effort) {
		enable_think = false
	} else if !enable_think_explicit
		&& (fwd_extras.reasoning_effort == 'auto' || fwd_extras.reasoning_effort == 'adaptive') {
		enable_think = true
	}
	if fwd_extras.grammar_src.len > 0 {
		_ = cognition.parse_gbnf(fwd_extras.grammar_src) or {
			return err_resp(.bad_request, 'Invalid GBNF grammar: ${err}', 'invalid_grammar')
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
		return err_resp(.bad_request, err.msg(), 'invalid_multimodal_role')
	}
	mut tools := cognition.canonicalize_tools(parse_tools(req_map))
	apply_openai_tool_choice(req_map, mut tools, mut msgs) or {
		return err_resp(.bad_request, err.msg(), 'invalid_tool_choice')
	}
	// Honor response_format: text | json_object | json_schema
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
							fwd_extras = with_grammar_src(fwd_extras, gsrc)
						}
					}
				}
				'json_schema' {
					gsrc, verr_opt := validate_and_compile_response_format_grammar(rf_type, rfm)
					if verr := verr_opt {
						return verr
					}
					if fwd_extras.grammar_src.len == 0 && gsrc.len > 0 {
						fwd_extras = with_grammar_src(fwd_extras, gsrc)
					}
					schema_str := if js := rfm['json_schema'] { js.json_str() } else { '{}' }
					msgs << tokenizer.ChatMessage{
						role:    'system'
						content: 'Respond with valid JSON conforming to this schema: ${schema_str}'
					}
				}
				else {
					return err_resp(.bad_request, 'Unsupported response_format type: ${rf_type}', 'unsupported_feature')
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
		enable_think, preserve_think, custom_tpl, tokenizer.render_chat_prompt(msgs, tools,
		enable_think, preserve_think, custom_tpl))
	if media.len > 0 {
		mm_ids, mm_spans := h.prepare_multimodal_tokens(prompt, media) or {
			return err_resp(.bad_request, 'Multimodal input error: ${err}', 'invalid_multimodal_input')
		}
		fwd_extras = with_capture_and_media(fwd_extras, req_cap, mm_spans, mm_ids)
	}

	lb := eval_request_loop_breaker(mut h, msgs)
	if lb.action == 'hardstop' {
		return build_loop_hardstop_chat_resp(h.next_req_id('chatcmpl'), (req_map['model'] or { json2.Any(cfg.served_name) }).str(), stream, lb)
	}
	router := cognition.new_loop_router(cfg.loop_passes, cfg.loop_passes > 1)
	loop_dec := router.resolve(enable_think, req_loops, req_cd)

	deltas, mut prompt_toks, mut comp_toks, acc_pred, rej_pred, raw_finish_reason, esv_step, lps, _, cached_prefix := h.run_scheduled_request_with_cache(prompt,
		params, loop_dec, ban_eos, tools_json, response_format_json, fwd_extras)
	mut finish_reason := raw_finish_reason
	if finish_reason == 'overloaded' {
		return err_resp(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded')
	}

	req_id := h.next_req_id('chatcmpl')
	created := time.now().unix()
	model_name := (req_map['model'] or { json2.Any(cfg.served_name) }).str()

	if stream {
		chunk_pfx := 'data: {"id":${jstr(req_id)},"object":"chat.completion.chunk","created":${created},"model":${jstr(model_name)},"choices":['
		mut sb := strings.new_builder(512)
		if return_progress {
			sb.write_string('${chunk_pfx}],"prompt_progress":{"total":${prompt_toks},"processed":${prompt_toks},"cache":${cached_prefix},"time_ms":${req_cap.timings.prompt_ms:.3f}}}\n\n')
		}
		sb.write_string('${chunk_pfx}{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}\n\n')
		mut tool_idx := 0
		mut lp_sent := false
		for d in deltas {
			if d.reasoning.len > 0 {
				sb.write_string('${chunk_pfx}{"index":0,"delta":{"reasoning_content":${jstr(d.reasoning)},"reasoning":${jstr(d.reasoning)}},"finish_reason":null}]}\n\n')
			}
			if d.content.len > 0 {
				mut lp_part := ''
				if want_logprobs {
					step_lps := if !lp_sent && lps.len > 0 {
						lp_sent = true
						lps
					} else {
						h.synthesize_logprobs_for_text(d.content)
					}
					lp_part = ',"logprobs":${h.format_chat_logprobs_json(step_lps, top_logprobs)}'
				}
				sb.write_string('${chunk_pfx}{"index":0,"delta":{"content":${jstr(d.content)}}${lp_part},"finish_reason":null}]}\n\n')
			}
			if tc := d.tool_call {
				if is_openai_tool_choice_none(req_map) {
					continue
				}
				if !parallel_tool_calls && tool_idx >= 1 {
					continue
				}
				call_id := 'call_${req_id}_${tool_idx}'
				tc_json := encode_tool_call_json(tc, tool_idx, call_id)
				sb.write_string('${chunk_pfx}{"index":0,"delta":{"tool_calls":[${tc_json}]},"finish_reason":null}]}\n\n')
				tool_idx++
			}
		}
		eff_finish := if finish_reason == 'tool_calls' && tool_idx == 0 { 'stop' } else { finish_reason }
		sb.write_string('${chunk_pfx}{"index":0,"delta":{},"finish_reason":${jstr(eff_finish)}}]}\n\n')
		if include_usage {
			total_toks := prompt_toks + comp_toks
			sb.write_string('${chunk_pfx}],"usage":{"prompt_tokens":${prompt_toks},"prompt_tokens_details":{"cached_tokens":${cached_prefix}},"completion_tokens":${comp_toks},"total_tokens":${total_toks},"accepted_prediction_tokens":${acc_pred},"rejected_prediction_tokens":${rej_pred},"loop_passes":${loop_dec.passes}},"timings":${req_cap.timings.to_json()}}\n\n')
		}
		sb.write_string('data: [DONE]\n\n')
		budget := h.compute_budget_for_request(prompt_toks, params, enable_think, fwd_extras)
		mut stream_resp := with_budget_headers(with_step_header(text_resp(.ok, 'text/event-stream',
			sb.str()), esv_step), budget)
		if fwd_extras.reasoning_effort == 'auto' || fwd_extras.reasoning_effort == 'adaptive' {
			stream_resp.header.add_custom('X-ESV-Adaptive-Think', 'true') or {}
		}
		kv_keep_s := should_keep_decoded_stream(req_cap.first_forced_at, finish_reason)
		stream_resp.header.add_custom('X-ESV-KV-Prefix-Preserved', if kv_keep_s { 'true' } else { 'false' }) or {}
		return stream_resp
	}

	tool_choice_none := is_openai_tool_choice_none(req_map)
	mut content_sb := strings.new_builder(256)
	mut reason_sb := strings.new_builder(256)
	mut tc_json_list := []string{}
	mut parsed_tcs := []cognition.ParsedToolCall{}
	for d in deltas {
		if d.content.len > 0 {
			content_sb.write_string(d.content)
		}
		if d.reasoning.len > 0 {
			reason_sb.write_string(d.reasoning)
		}
		if tc := d.tool_call {
			if tool_choice_none {
				continue
			}
			if !parallel_tool_calls && tc_json_list.len >= 1 {
				continue
			}
			idx := tc_json_list.len
			parsed_tcs << tc
			tc_json_list << encode_tool_call_json_with_schema(tc, idx, 'call_${req_id}_${idx}',
				find_tool_schema_json(tools, tc.name))
		}
	}
	mut content_str := content_sb.str()
	mut reason_str := reason_sb.str()
	if !tool_choice_none && tools.len > 0 {
		recent_tool_hist := extract_recent_tool_history(msgs)
		repaired_tcs, repaired_content, any_rep := finalize_tool_calls_with_repair(parsed_tcs,
			content_str, finish_reason, tools, recent_tool_hist)
		if any_rep {
			content_str = repaired_content
			parsed_tcs = repaired_tcs.clone()
			tc_json_list = []string{}
			for idx, tc in parsed_tcs {
				if !parallel_tool_calls && idx >= 1 {
					break
				}
				tc_json_list << encode_tool_call_json_with_schema(tc, idx, 'call_${req_id}_${idx}',
					find_tool_schema_json(tools, tc.name))
			}
		}
	}
	wire_dialect := cognition.parse_wire_dialect(if wd := req_map['wire_dialect'] { if wd is json2.Null { '' } else { wd.str() } } else { '' })
	wd_c, wd_r, wd_tcs := apply_nonstream_wire_dialect(req_map, content_str, reason_str,
		tc_json_list.len == 0, tool_choice_none, parallel_tool_calls)
	content_str = wd_c; reason_str = wd_r
	for tc in wd_tcs {
		idx := tc_json_list.len
		parsed_tcs << tc
		tc_json_list << encode_tool_call_json_with_schema(tc, idx, 'call_${req_id}_${idx}',
			find_tool_schema_json(tools, tc.name))
	}
	if tc_json_list.len > 0 && finish_reason != 'tool_calls' {
		finish_reason = 'tool_calls'
	}
	content_str, reason_str, finish_reason, prompt_toks, comp_toks = h.maybe_run_chat_server_tools(msgs, tools, enable_think, preserve_think, custom_tpl, params, loop_dec, ban_eos, tools_json, response_format_json, fwd_extras, req_id, content_str, reason_str, mut parsed_tcs, mut tc_json_list, finish_reason, prompt_toks, comp_toks)
	// D3-16: Opt-in Quorum-2 semantic consensus (via `quorum_consensus: true` or `-consensus` model alias).
	req_model_alias := if mv := req_map['model'] { if mv is json2.Null { '' } else { mv.str() } } else { '' }
	want_quorum := (if qv := req_map['quorum_consensus'] { !(qv is json2.Null) && qv.bool() } else { false })
		|| req_model_alias.ends_with('-consensus')
	mut quorum_reached := false
	if want_quorum {
		mut qsamples := []cognition.QuorumSample{cap: 3}
		qsamples << cognition.QuorumSample{
			index:         0
			text:          content_str
			tool_calls:    parsed_tcs
			finish_reason: finish_reason
			logprob_sum:   0.0
		}
		for qi := 1; qi < 3; qi++ {
			mut q_params := params
			if q_params.seed >= 0 {
				q_params.seed += i64(qi)
			}
			qd, _, qc, _, _, qfin, _, _, _ := h.run_scheduled_request_with_meta(prompt, q_params,
				loop_dec, ban_eos, tools_json, response_format_json, fwd_extras)
			if qfin != 'overloaded' {
				mut qcsb := strings.new_builder(128)
				mut qtcs := []cognition.ParsedToolCall{}
				for d in qd {
					if d.content.len > 0 {
						qcsb.write_string(d.content)
					}
					if tc := d.tool_call {
						qtcs << tc
					}
				}
				mut q_text := qcsb.str()
				if qtcs.len == 0 && q_text.len > 0 {
					q_det := if wire_dialect == .auto_detect {
						cognition.detect_wire_dialect(q_text)
					} else {
						wire_dialect
					}
					if q_det != .qwen && q_det != .auto_detect {
						q_tr_d, _ := cognition.parse_with_wire_dialect(q_text, q_det, !tool_choice_none)
						mut q_tr_c := strings.new_builder(q_text.len)
						for td in q_tr_d {
							if td.content.len > 0 {
								q_tr_c.write_string(td.content)
							}
							if tc := td.tool_call {
								if !tool_choice_none && (parallel_tool_calls || qtcs.len == 0) {
									qtcs << tc
								}
							}
						}
						q_text = q_tr_c.str()
					}
				}
				qsamples << cognition.QuorumSample{
					index:         qi
					text:          q_text
					tool_calls:    qtcs
					finish_reason: qfin
					logprob_sum:   -f64(qi) * 0.01
				}
				_ = qc
			}
		}
		qres := cognition.select_quorum2_consensus(qsamples)
		quorum_reached = qres.quorum_reached
		if qres.selected_index >= 0 {
			content_str = qres.selected_text
			parsed_tcs = qres.selected_tools
			tc_json_list = []string{}
			for idx, tc in parsed_tcs {
				tc_json_list << encode_tool_call_json(tc, idx, 'call_${req_id}_q_${idx}')
			}
		}
	}
	audit_res := cognition.audit_before_submit(content_str, parsed_tcs, false)
	mut msg_sb := strings.new_builder(256)
	msg_sb.write_string('{"role":"assistant","content":${jstr(content_str)}')
	if reason_str.len > 0 {
		msg_sb.write_string(',"reasoning_content":${jstr(reason_str)},"reasoning":${jstr(reason_str)}')
	}
	if tc_json_list.len > 0 {
		msg_sb.write_string(',"tool_calls":[${tc_json_list.join(',')}]')
	}
	msg_sb.write_string('}')
	mut choices_json := []string{cap: n_choices}
	mut total_comp_toks := comp_toks
	mut total_acc_pred := acc_pred
	mut total_rej_pred := rej_pred
	eff_lps0 := if want_logprobs && lps.len == 0 && content_str.len > 0 {
		h.synthesize_logprobs_for_text(content_str)
	} else {
		lps
	}
	lp0_field := if want_logprobs { ',"logprobs":${h.format_chat_logprobs_json(eff_lps0, top_logprobs)}' } else { '' }
	choices_json << '{"index":0,"message":${msg_sb.str()}${lp0_field},"finish_reason":${jstr(finish_reason)}}'
	for ci := 1; ci < n_choices; ci++ {
		mut c_params := params
		if c_params.seed >= 0 {
			c_params.seed += i64(ci)
		}
		c_deltas, _, c_comp, c_acc, c_rej, c_fin, _, c_lps, _ := h.run_scheduled_request_with_meta(prompt,
			c_params, loop_dec, ban_eos, tools_json, response_format_json, fwd_extras)
		if c_fin == 'overloaded' {
			return err_resp(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded')
		}
		total_comp_toks += c_comp
		total_acc_pred += c_acc
		total_rej_pred += c_rej
		mut c_content := strings.new_builder(256)
		mut c_reason := strings.new_builder(256)
		mut c_tcs := []string{}
		for d in c_deltas {
			if d.content.len > 0 {
				c_content.write_string(d.content)
			}
			if d.reasoning.len > 0 {
				c_reason.write_string(d.reasoning)
			}
			if tc := d.tool_call {
				if tool_choice_none {
					continue
				}
				if !parallel_tool_calls && c_tcs.len >= 1 {
					continue
				}
				idx := c_tcs.len
				c_tcs << encode_tool_call_json(tc, idx, 'call_${req_id}_${ci}_${idx}')
			}
		}
		c_content_str := c_content.str()
		c_reason_str := c_reason.str()
		mut c_msg := strings.new_builder(256)
		c_msg.write_string('{"role":"assistant","content":${jstr(c_content_str)}')
		if c_reason_str.len > 0 {
			c_msg.write_string(',"reasoning_content":${jstr(c_reason_str)},"reasoning":${jstr(c_reason_str)}')
		}
		if c_tcs.len > 0 {
			c_msg.write_string(',"tool_calls":[${c_tcs.join(',')}]')
		}
		c_msg.write_string('}')
		eff_lpsc := if want_logprobs && c_lps.len == 0 && c_content_str.len > 0 {
			h.synthesize_logprobs_for_text(c_content_str)
		} else {
			c_lps
		}
		lpc_field := if want_logprobs { ',"logprobs":${h.format_chat_logprobs_json(eff_lpsc, top_logprobs)}' } else { '' }
		choices_json << '{"index":${ci},"message":${c_msg.str()}${lpc_field},"finish_reason":${jstr(c_fin)}}'
	}
	total_toks := prompt_toks + total_comp_toks
	plp_field := if fwd_extras.prompt_logprobs_n > 0 {
		',"prompt_logprobs":${h.format_prompt_logprobs_json(req_cap.prompt_logprobs)}'
	} else {
		''
	}
	body := '{"id":${jstr(req_id)},"object":"chat.completion","created":${created},"model":${jstr(model_name)},"choices":[${choices_json.join(',')}],"usage":{"prompt_tokens":${prompt_toks},"prompt_tokens_details":{"cached_tokens":${cached_prefix}},"completion_tokens":${total_comp_toks},"total_tokens":${total_toks},"accepted_prediction_tokens":${total_acc_pred},"rejected_prediction_tokens":${total_rej_pred},"loop_passes":${loop_dec.passes}},"timings":${req_cap.timings.to_json()}${plp_field}}'
	budget := h.compute_budget_for_request(prompt_toks, params, enable_think, fwd_extras)
	mut final_resp := with_budget_headers(with_step_header(json_resp(.ok, body), esv_step), budget)
	final_resp.header.add_custom('X-ESV-Audit-Passed', if audit_res.passed { 'true' } else { 'false' }) or {}
	if fwd_extras.reasoning_effort == 'auto' || fwd_extras.reasoning_effort == 'adaptive' {
		final_resp.header.add_custom('X-ESV-Adaptive-Think', 'true') or {}
	}
	kv_keep := should_keep_decoded_stream(req_cap.first_forced_at, finish_reason)
	final_resp.header.add_custom('X-ESV-KV-Prefix-Preserved', if kv_keep { 'true' } else { 'false' }) or {}
	cache_why := compute_cache_why(cached_prefix, prompt_toks, if cached_prefix > 0 { 'vram' } else { 'miss' },
		false, false)
	final_resp.header.add_custom('X-ESV-Cache-Why', cache_why) or {}
	if want_quorum {
		final_resp.header.add_custom('X-ESV-Quorum-Reached', if quorum_reached { 'true' } else { 'false' }) or {}
	}
	return final_resp
}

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
	h.prepare_server_tools_and_guards(mut req_map, 'chat', '/v1/chat/completions')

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
	req_loops := if lv := req_map['loop_passes'] { if lv is json2.Null { 0 } else { lv.int() } } else { 0 }
	mut req_cd := ?bool(none)
	if v := req_map['use_loop_cd'] {
		if !(v is json2.Null) {
			req_cd = v.bool()
		}
	}
	mut ban_eos := if bv := req_map['ban_eos_token'] { !(bv is json2.Null) && bv.bool() } else { false }
	logit_bias := parse_logit_bias(req_map)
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
	mut req_cap := &JobCapture{}
	fwd_extras := with_capture_and_media(parse_request_budget_extras(req_map, logit_bias, want_logprobs, top_logprobs),
		req_cap, []model.ImageEmbedSpan{}, []u32{})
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
		for ci, prompt in prompts {
			mut deltas := []cognition.StreamDelta{}
			mut p_toks := 0
			mut c_toks := 0
			mut acc := 0
			mut rej := 0
			mut fin := 'length'
			if zero_max_tokens {
				p_toks = h.encode_prompt(prompt).len
			} else {
				d_res, pt, ct, ap, rp, fr, step, lp_res, _ := h.run_scheduled_request_with_meta(prompt,
					params, loop_dec, ban_eos, tools_json, response_format_json, fwd_extras)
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
				_ = lp_res
			}
			total_prompt_toks += p_toks
			total_comp_toks += c_toks
			total_acc_pred += acc
			total_rej_pred += rej
			if echo && prompt.len > 0 {
				sb.write_string('${cmpl_pfx}{"index":${ci},"text":${jstr(prompt)},"finish_reason":null}]}\n\n')
			}
			for d in deltas {
				chunk_txt := d.reasoning + d.content
				if chunk_txt.len > 0 {
					lp_part := if want_logprobs {
						',"logprobs":${h.format_completion_logprobs_json(h.synthesize_logprobs_for_text(chunk_txt), top_logprobs)}'
					} else {
						''
					}
					sb.write_string('${cmpl_pfx}{"index":${ci},"text":${jstr(chunk_txt)}${lp_part},"finish_reason":null}]}\n\n')
				}
			}
			if suffix.len > 0 {
				sb.write_string('${cmpl_pfx}{"index":${ci},"text":${jstr(suffix)},"finish_reason":null}]}\n\n')
			}
			if ci < prompts.len - 1 {
				sb.write_string('${cmpl_pfx}{"index":${ci},"text":"","finish_reason":${jstr(fin)}}]}\n\n')
			} else {
				total_toks := total_prompt_toks + total_comp_toks
				sb.write_string('${cmpl_pfx}{"index":${ci},"text":"","finish_reason":${jstr(fin)}}],"usage":{"prompt_tokens":${total_prompt_toks},"completion_tokens":${total_comp_toks},"total_tokens":${total_toks},"accepted_prediction_tokens":${total_acc_pred},"rejected_prediction_tokens":${total_rej_pred}}}\n\n')
			}
		}
		sb.write_string('data: [DONE]\n\n')
		budget := h.compute_budget_for_request(total_prompt_toks, params, false, fwd_extras)
		return with_budget_headers(with_step_header(text_resp(.ok, 'text/event-stream', sb.str()), last_step), budget)
	}

	mut choices_json := []string{cap: prompts.len}
	for ci, prompt in prompts {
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
				params, loop_dec, ban_eos, tools_json, response_format_json, fwd_extras)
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
		txt_str := txt_sb.str()
		eff_lps := if want_logprobs && lps.len == 0 && txt_str.len > 0 {
			h.synthesize_logprobs_for_text(txt_str)
		} else {
			lps
		}
		lp_field := if want_logprobs { ',"logprobs":${h.format_completion_logprobs_json(eff_lps, top_logprobs)}' } else { '' }
		choices_json << '{"index":${ci},"text":${jstr(txt_str)}${lp_field},"finish_reason":${jstr(fin)}}'
	}
	total_toks := total_prompt_toks + total_comp_toks
	plp_field := if fwd_extras.prompt_logprobs_n > 0 {
		',"prompt_logprobs":${h.format_prompt_logprobs_json(req_cap.prompt_logprobs)}'
	} else {
		''
	}
	body := '{"id":${jstr(req_id)},"object":"text_completion","created":${created},"model":${jstr(model_name)},"choices":[${choices_json.join(',')}],"usage":{"prompt_tokens":${total_prompt_toks},"completion_tokens":${total_comp_toks},"total_tokens":${total_toks},"accepted_prediction_tokens":${total_acc_pred},"rejected_prediction_tokens":${total_rej_pred}},"timings":${req_cap.timings.to_json()}${plp_field}}'
	budget := h.compute_budget_for_request(total_prompt_toks, params, false, fwd_extras)
	return with_budget_headers(with_step_header(json_resp(.ok, body), last_step), budget)
}

fn (mut h Handler) stream_chat_completions(req http.Request, mut conn net.TcpConn) {
	raw_req_map := decode_json_object(req.data) or {
		write_http_response(mut conn, err_resp(.bad_request, 'Invalid JSON body', 'invalid_json'), false) or {}
		return
	}
	h.stream_chat_completions_map(unpack_extra_body(raw_req_map), mut conn)
}

fn (mut h Handler) stream_chat_completions_map(raw_map map[string]json2.Any, mut conn net.TcpConn) {
	mut req_map := unpack_extra_body(raw_map)
	h.prepare_server_tools_and_guards(mut req_map, 'chat', '/v1/chat/completions')
	cfg := h.cfg_store.snapshot()

	mut enable_think, enable_think_explicit, preserve_think := resolve_thinking_template_flags(req_map,
		true)
	custom_tpl := if cv := req_map['chat_template'] { if cv is json2.Null { '' } else { cv.str() } } else { '' }
	req_loops := if lv := req_map['loop_passes'] { if lv is json2.Null { 0 } else { lv.int() } } else { 0 }
	mut req_cd := ?bool(none)
	if v := req_map['use_loop_cd'] {
		if !(v is json2.Null) {
			req_cd = v.bool()
		}
	}
	n_choices := if nv := req_map['n'] { if nv is json2.Null { 1 } else { nv.int() } } else { 1 }
	if n_choices < 1 || n_choices > 16 {
		write_http_response(mut conn, err_resp(.bad_request, 'n must be in 1..16', 'invalid_n'), false) or {}
		return
	}
	mut ban_eos := if bv := req_map['ban_eos_token'] { !(bv is json2.Null) && bv.bool() } else { false }
	logit_bias := parse_logit_bias(req_map)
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
		write_http_response(mut conn, err_resp(.bad_request, err.msg(), 'invalid_loopcd'), false) or {}
		return
	}
	return_progress := parse_return_progress_opt(req_map, '')
	mut fwd_extras := parse_request_budget_extras(req_map, logit_bias, want_logprobs, top_logprobs)
	if !enable_think_explicit && is_thinking_disabled_effort(fwd_extras.reasoning_effort) {
		enable_think = false
	} else if !enable_think_explicit
		&& (fwd_extras.reasoning_effort == 'auto' || fwd_extras.reasoning_effort == 'adaptive') {
		enable_think = true
	}
	if fwd_extras.grammar_src.len > 0 {
		_ = cognition.parse_gbnf(fwd_extras.grammar_src) or {
			write_http_response(mut conn, err_resp(.bad_request, 'Invalid GBNF grammar: ${err}', 'invalid_grammar'), false) or {}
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
		write_http_response(mut conn, err_resp(.bad_request, err.msg(), 'invalid_multimodal_role'), false) or {}
		return
	}
	mut tools := cognition.canonicalize_tools(parse_tools(req_map))
	apply_openai_tool_choice(req_map, mut tools, mut msgs) or {
		write_http_response(mut conn, err_resp(.bad_request, err.msg(), 'invalid_tool_choice'), false) or {}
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
							fwd_extras = with_grammar_src(fwd_extras, gsrc)
						}
					}
				}
				'json_schema' {
					gsrc, verr_opt := validate_and_compile_response_format_grammar(rf_type, rfm)
					if verr := verr_opt {
						write_http_response(mut conn, verr, false) or {}
						return
					}
					if fwd_extras.grammar_src.len == 0 && gsrc.len > 0 {
						fwd_extras = with_grammar_src(fwd_extras, gsrc)
					}
					schema_str := if js := rfm['json_schema'] { js.json_str() } else { '{}' }
					msgs << tokenizer.ChatMessage{
						role:    'system'
						content: 'Respond with valid JSON conforming to this schema: ${schema_str}'
					}
				}
				else {
					write_http_response(mut conn, err_resp(.bad_request, 'Unsupported response_format type: ${rf_type}', 'unsupported_feature'), false) or {}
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
		enable_think, preserve_think, custom_tpl, tokenizer.render_chat_prompt(msgs, tools,
		enable_think, preserve_think, custom_tpl))
	if media.len > 0 {
		mm_ids, mm_spans := h.prepare_multimodal_tokens(prompt, media) or {
			write_http_response(mut conn, err_resp(.bad_request, 'Multimodal input error: ${err}', 'invalid_multimodal_input'), false) or {}
			return
		}
		fwd_extras = with_capture_and_media(fwd_extras, unsafe { nil }, mm_spans, mm_ids)
	}
	router := cognition.new_loop_router(cfg.loop_passes, cfg.loop_passes > 1)
	loop_dec := router.resolve(enable_think, req_loops, req_cd)

	req_id := h.next_req_id('chatcmpl')
	created := time.now().unix()
	model_name := (req_map['model'] or { json2.Any(cfg.served_name) }).str()
	chunk_pfx := 'data: {"id":${jstr(req_id)},"object":"chat.completion.chunk","created":${created},"model":${jstr(model_name)},"choices":['
	mut emit := &SseEmitState{}
	mut conn_ptr := &conn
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
	for ci := 0; ci < n_choices; ci++ {
		mut c_params := params
		if ci > 0 && c_params.seed >= 0 {
			c_params.seed += i64(ci)
		}
		emit.tool_idx = 0
		mut lp_cap := &JobCapture{}
		mut lp_cursor := 0
		mut lp_cur_ptr := &lp_cursor
		c_extras := with_capture_and_media(fwd_extras, lp_cap, []model.ImageEmbedSpan{}, []u32{})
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
		mut tc_live := false
		mut tc_live_ptr := &tc_live
		mut tc_name := ''
		mut tc_name_ptr := &tc_name
		mut tc_cur_key := ''
		mut tc_cur_key_ptr := &tc_cur_key
		mut tc_cur_val := ''
		mut tc_cur_val_ptr := &tc_cur_val
		mut tc_emitted_keys := 0
		mut tc_emitted_keys_ptr := &tc_emitted_keys
		mut srv_buf := &StreamServerToolBuf{}
		srv_tools_on := cfg.server_tools_enabled
		on_delta := fn [mut emit, mut conn_ptr, mut h_ptr, mut lp_cap, mut lp_cur_ptr, mut tc_live_ptr, mut tc_name_ptr, mut tc_cur_key_ptr, mut tc_cur_val_ptr, mut tc_emitted_keys_ptr, mut srv_buf, srv_tools_on, req_id, ci, choice_pfx, want_logprobs, top_logprobs, parallel_tool_calls, tool_choice_none, tools] (d cognition.StreamDelta) bool {
			if d.reasoning.len > 0 {
				evt := '${choice_pfx}{"reasoning_content":${jstr(d.reasoning)},"reasoning":${jstr(d.reasoning)}},"finish_reason":null}]}\n\n'
				write_sse_chunk(mut conn_ptr, evt) or {
					emit.write_ok = false
					return false
				}
			}
			if d.content.len > 0 {
				mut lp_part := ''
				if want_logprobs {
					mut step_lps := []TokenLogprob{}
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
				evt := '${choice_pfx}{"content":${jstr(d.content)}}${lp_part},"finish_reason":null}]}\n\n'
				write_sse_chunk(mut conn_ptr, evt) or {
					emit.write_ok = false
					return false
				}
			}
			if td := d.tool_call_delta {
				if srv_tools_on && is_server_tool(td.name) { return true }
				if tool_choice_none || (!parallel_tool_calls && emit.tool_idx >= 1) {
					return true
				}
				if td.is_start && !unsafe { *tc_live_ptr } {
					idx := emit.tool_idx
					call_id := if ci == 0 { 'call_${req_id}_${idx}' } else { 'call_${req_id}_${ci}_${idx}' }
					unsafe {
						*tc_live_ptr = true
						*tc_name_ptr = td.name
						*tc_cur_key_ptr = ''
						*tc_cur_val_ptr = ''
						*tc_emitted_keys_ptr = 0
					}
					evt := '${choice_pfx}{"tool_calls":[{"index":${idx},"id":${jstr(call_id)},"type":"function","function":{"name":${jstr(td.name)},"arguments":"{"}}]},"finish_reason":null}]}\n\n'
					write_sse_chunk(mut conn_ptr, evt) or {
						emit.write_ok = false
						return false
					}
				}
				if unsafe { *tc_live_ptr } && td.arg_key.len > 0 && td.arg_delta.len > 0 {
					idx := emit.tool_idx
					cur_k := unsafe { *tc_cur_key_ptr }
					schema := find_tool_schema_json(tools, unsafe { *tc_name_ptr })
					if td.arg_key != cur_k {
						mut frag := ''
						mut em_cnt := unsafe { *tc_emitted_keys_ptr }
						if cur_k.len > 0 {
							cur_v := unsafe { *tc_cur_val_ptr }
							frag = if cur_v == '\x00STREAM' { '"' } else { format_streamed_tool_arg_pair(cur_k, cur_v, schema, em_cnt > 0) }
							em_cnt++
							unsafe { *tc_emitted_keys_ptr = em_cnt }
						}
						unsafe { *tc_cur_key_ptr = td.arg_key }
						if tool_param_needs_scalar_coercion(schema, td.arg_key) {
							unsafe { *tc_cur_val_ptr = td.arg_delta }
						} else {
							unsafe { *tc_cur_val_ptr = '\x00STREAM' }
							pfx := if em_cnt > 0 { ',' } else { '' }
							frag += '${pfx}${jstr(td.arg_key)}:"${json_escape_inner(td.arg_delta)}'
						}
						if frag.len > 0 {
							evt := '${choice_pfx}{"tool_calls":[{"index":${idx},"function":{"arguments":${jstr(frag)}}}]},"finish_reason":null}]}\n\n'
							write_sse_chunk(mut conn_ptr, evt) or { emit.write_ok = false; return false }
						}
					} else if unsafe { *tc_cur_val_ptr } == '\x00STREAM' {
						evt := '${choice_pfx}{"tool_calls":[{"index":${idx},"function":{"arguments":${jstr(json_escape_inner(td.arg_delta))}}}]},"finish_reason":null}]}\n\n'
						write_sse_chunk(mut conn_ptr, evt) or { emit.write_ok = false; return false }
					} else {
						unsafe { *tc_cur_val_ptr = *tc_cur_val_ptr + td.arg_delta }
					}
				}
			}
			if tc := d.tool_call {
				if srv_tools_on && is_server_tool(tc.name) { srv_buf.tcs << tc; return true }
				if tool_choice_none {
					unsafe {
						*tc_live_ptr = false
						*tc_cur_key_ptr = ''
						*tc_cur_val_ptr = ''
						*tc_emitted_keys_ptr = 0
					}
					return true
				}
				if !parallel_tool_calls && emit.tool_idx >= 1 {
					unsafe {
						*tc_live_ptr = false
						*tc_cur_key_ptr = ''
						*tc_cur_val_ptr = ''
						*tc_emitted_keys_ptr = 0
					}
					return true
				}
				idx := emit.tool_idx
				if unsafe { *tc_live_ptr } {
					cur_k := unsafe { *tc_cur_key_ptr }
					cur_v := unsafe { *tc_cur_val_ptr }
					em_cnt := unsafe { *tc_emitted_keys_ptr }
					schema := find_tool_schema_json(tools, unsafe { *tc_name_ptr })
					close_frag := if cur_k.len > 0 {
						if cur_v == '\x00STREAM' { '"}' } else { format_streamed_tool_arg_pair(cur_k, cur_v, schema, em_cnt > 0) + '}' }
					} else {
						'}'
					}
					unsafe {
						*tc_live_ptr = false
						*tc_name_ptr = ''
						*tc_cur_key_ptr = ''
						*tc_cur_val_ptr = ''
						*tc_emitted_keys_ptr = 0
					}
					emit.tool_idx++
					evt := '${choice_pfx}{"tool_calls":[{"index":${idx},"function":{"arguments":${jstr(close_frag)}}}]},"finish_reason":null}]}\n\n'
					write_sse_chunk(mut conn_ptr, evt) or {
						emit.write_ok = false
						return false
					}
				} else {
					rep := cognition.repair_tool_call(tc, tools, []string{})
					rep_tc := cognition.ParsedToolCall{
						name: rep.name
						args: rep.args
					}
					schema := find_tool_schema_json(tools, rep.name)
					call_id := if ci == 0 { 'call_${req_id}_${idx}' } else { 'call_${req_id}_${ci}_${idx}' }
					tc_json := encode_tool_call_json_with_schema(rep_tc, idx, call_id, schema)
					emit.tool_idx++
					evt := '${choice_pfx}{"tool_calls":[${tc_json}]},"finish_reason":null}]}\n\n'
					write_sse_chunk(mut conn_ptr, evt) or {
						emit.write_ok = false
						return false
					}
				}
			}
			return true
		}

		mut prompt_toks, mut comp_toks, mut acc_pred, mut rej_pred, mut finish_reason, _, _, cached_prefix := h.stream_scheduled_request_with_cache(prompt,
			c_params, loop_dec, ban_eos, tools_json, response_format_json, c_extras, on_start, on_delta)
		if srv_buf.tcs.len > 0 && emit.tool_idx == 0 && emit.write_ok {
			finish_reason, prompt_toks, comp_toks, acc_pred, rej_pred = h.stream_chat_server_tool_followup(mut conn, mut emit, choice_pfx, msgs, tools, enable_think, preserve_think, custom_tpl, c_params, loop_dec, ban_eos, tools_json, response_format_json, c_extras, req_id, srv_buf.tcs, prompt_toks, comp_toks, acc_pred, rej_pred)
		}
		if finish_reason == 'overloaded' {
			if !emit.headers_sent {
				write_http_response(mut conn, err_resp(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded'), false) or {}
			} else {
				write_sse_chunk(mut conn, 'event: error\ndata: {"error":{"message":"Scheduler queue/batch capacity exceeded","type":"overloaded_error","code":"overloaded"}}\n\n') or {}
				write_sse_end(mut conn) or {}
			}
			return
		}
		if !emit.write_ok {
			return
		}
		if ci == 0 {
			total_prompt_toks = prompt_toks
			total_cached_prefix = cached_prefix
		}
		total_comp_toks += comp_toks
		total_acc_pred += acc_pred
		total_rej_pred += rej_pred
		eff_finish := if finish_reason == 'tool_calls' && emit.tool_idx == 0 { 'stop' } else { finish_reason }
		fin_evt := '${choice_pfx}{},"finish_reason":${jstr(eff_finish)}}]}\n\n'
		write_sse_chunk(mut conn, fin_evt) or { return }
		if ci == n_choices - 1 && include_usage {
			total_toks := total_prompt_toks + total_comp_toks
			usage_evt := '${chunk_pfx}],"usage":{"prompt_tokens":${total_prompt_toks},"prompt_tokens_details":{"cached_tokens":${total_cached_prefix}},"completion_tokens":${total_comp_toks},"total_tokens":${total_toks},"accepted_prediction_tokens":${total_acc_pred},"rejected_prediction_tokens":${total_rej_pred},"loop_passes":${loop_dec.passes}},"timings":${lp_cap.timings.to_json()}}\n\n'
			write_sse_chunk(mut conn, usage_evt) or { return }
		}
	}
	write_sse_chunk(mut conn, 'data: [DONE]\n\n') or { return }
	write_sse_end(mut conn) or {}
}

fn (mut h Handler) stream_completions(req http.Request, mut conn net.TcpConn) {
	raw_req_map := decode_json_object(req.data) or {
		write_http_response(mut conn, err_resp(.bad_request, 'Invalid JSON body', 'invalid_json'), false) or {}
		return
	}
	h.stream_completions_map(unpack_extra_body(raw_req_map), mut conn)
}

fn (mut h Handler) stream_completions_map(raw_map map[string]json2.Any, mut conn net.TcpConn) {
	req_map := unpack_extra_body(raw_map)
	cfg := h.cfg_store.snapshot()

	prompts := parse_completions_prompts(req_map) or {
		write_http_response(mut conn, err_resp(.bad_request, err.msg(), 'invalid_prompt'), false) or {}
		return
	}
	suffix := parse_completions_suffix(req_map) or {
		write_http_response(mut conn, err_resp(.bad_request, err.msg(), 'invalid_suffix'), false) or {}
		return
	}
	zero_max_tokens := parse_completions_zero_max_tokens(req_map) or {
		write_http_response(mut conn, err_resp(.bad_request, err.msg(), 'invalid_max_tokens'), false) or {}
		return
	}
	echo := if ev := req_map['echo'] { !(ev is json2.Null) && ev.bool() } else { false }
	req_loops := if lv := req_map['loop_passes'] { if lv is json2.Null { 0 } else { lv.int() } } else { 0 }
	mut req_cd := ?bool(none)
	if v := req_map['use_loop_cd'] {
		if !(v is json2.Null) {
			req_cd = v.bool()
		}
	}
	mut ban_eos := if bv := req_map['ban_eos_token'] { !(bv is json2.Null) && bv.bool() } else { false }
	logit_bias := parse_logit_bias(req_map)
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
		write_http_response(mut conn, err_resp(.bad_request, err.msg(), 'invalid_loopcd'), false) or {}
		return
	}
	return_progress := parse_return_progress_opt(req_map, '')
	mut fwd_extras := parse_request_budget_extras(req_map, logit_bias, want_logprobs, top_logprobs)
	params := parse_sampler_params(req_map)
	tools_json, response_format_json := extract_template_json(req_map)
	router := cognition.new_loop_router(cfg.loop_passes, cfg.loop_passes > 1)
	loop_dec := router.resolve(false, req_loops, req_cd)

	req_id := h.next_req_id('cmpl')
	created := time.now().unix()
	model_name := (req_map['model'] or { json2.Any(cfg.served_name) }).str()
	cmpl_pfx := 'data: {"id":${jstr(req_id)},"object":"text_completion","created":${created},"model":${jstr(model_name)},"choices":['
	mut emit := &SseEmitState{}
	mut conn_ptr := &conn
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

	for ci, prompt in prompts {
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
				write_sse_chunk(mut conn, '${choice_pfx}${jstr(prompt)},"finish_reason":null}]}\n\n') or { return }
			}
			if suffix.len > 0 {
				write_sse_chunk(mut conn, '${choice_pfx}${jstr(suffix)},"finish_reason":null}]}\n\n') or { return }
			}
			if ci < prompts.len - 1 {
				write_sse_chunk(mut conn, '${choice_pfx}"","finish_reason":"length"}]}\n\n') or { return }
			} else {
				total_toks := total_prompt_toks + total_comp_toks
				write_sse_chunk(mut conn, '${choice_pfx}"","finish_reason":"length"}],"usage":{"prompt_tokens":${total_prompt_toks},"completion_tokens":${total_comp_toks},"total_tokens":${total_toks},"accepted_prediction_tokens":${total_acc_pred},"rejected_prediction_tokens":${total_rej_pred}}}\n\n') or { return }
			}
			continue
		}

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
		on_delta := fn [mut emit, mut conn_ptr, mut h_ptr2, choice_pfx, want_logprobs, top_logprobs] (d cognition.StreamDelta) bool {
			chunk_txt := d.reasoning + d.content
			if chunk_txt.len > 0 {
				lp_part := if want_logprobs {
					',"logprobs":${h_ptr2.format_completion_logprobs_json(h_ptr2.synthesize_logprobs_for_text(chunk_txt), top_logprobs)}'
				} else {
					''
				}
				evt := '${choice_pfx}${jstr(chunk_txt)}${lp_part},"finish_reason":null}]}\n\n'
				write_sse_chunk(mut conn_ptr, evt) or {
					emit.write_ok = false
					return false
				}
			}
			return true
		}

		prompt_toks, comp_toks, acc_pred, rej_pred, finish_reason, _ := h.stream_scheduled_request_opts(prompt,
			params, loop_dec, ban_eos, tools_json, response_format_json, fwd_extras, on_start, on_delta)
		if finish_reason == 'overloaded' {
			if !emit.headers_sent {
				write_http_response(mut conn, err_resp(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded'), false) or {}
			} else {
				write_sse_chunk(mut conn, 'event: error\ndata: {"error":{"message":"Scheduler queue/batch capacity exceeded","type":"overloaded_error","code":"overloaded"}}\n\n') or {}
				write_sse_end(mut conn) or {}
			}
			return
		}
		if !emit.write_ok {
			return
		}
		total_prompt_toks += prompt_toks
		total_comp_toks += comp_toks
		total_acc_pred += acc_pred
		total_rej_pred += rej_pred
		if suffix.len > 0 {
			write_sse_chunk(mut conn, '${choice_pfx}${jstr(suffix)},"finish_reason":null}]}\n\n') or { return }
		}
		if ci < prompts.len - 1 {
			write_sse_chunk(mut conn, '${choice_pfx}"","finish_reason":${jstr(finish_reason)}}]}\n\n') or { return }
		} else {
			total_toks := total_prompt_toks + total_comp_toks
			fin_evt := '${choice_pfx}"","finish_reason":${jstr(finish_reason)}}],"usage":{"prompt_tokens":${total_prompt_toks},"completion_tokens":${total_comp_toks},"total_tokens":${total_toks},"accepted_prediction_tokens":${total_acc_pred},"rejected_prediction_tokens":${total_rej_pred}}}\n\n'
			write_sse_chunk(mut conn, fin_evt) or { return }
		}
	}
	write_sse_chunk(mut conn, 'data: [DONE]\n\n') or { return }
	write_sse_end(mut conn) or {}
}
