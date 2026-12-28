module server

import cognition
import json2
import model
import net
import net.http
import strings
import tokenizer

fn validate_anthropic_structured_output(rf_json string, output_text string, vocab_strs []string) bool {
	req_schema, bad_rf := response_format_requires_json_schema(rf_json)
	if bad_rf {
		return false
	}
	if !req_schema {
		return true
	}
	mut cand := output_text
	if cand.trim_space().starts_with('{') {
		cand = cognition.repair_latex_json_escapes(cand)
	}
	return validate_structured_json_schema_response(rf_json, cand, vocab_strs)
}

const anthropic_supported_effort_levels = ['low', 'medium', 'high', 'xhigh', 'max']

fn anthropic_capabilities_fields_json() string {
	mut levels := []string{cap: anthropic_supported_effort_levels.len}
	for lv in anthropic_supported_effort_levels {
		levels << jstr(lv)
	}
	return '"supports_effort":true,"supported_effort_levels":[${levels.join(',')}],"supports_adaptive_thinking":true'
}

fn anthropic_thinking_signature_for_model(msg_id string, model_name string, thinking_text string) string {
	if model_name.trim_space().len == 0 {
		eprintln('[anthropic] WARN: thinking signature skipped due to empty model_name')
		return ''
	}
	secret := anthropic_sig_secret() or {
		eprintln('[anthropic] WARN: thinking signature secret unavailable: ${err}')
		return ''
	}
	return anthropic_thinking_signature_model(msg_id, model_name, thinking_text, secret) or {
		eprintln('[anthropic] WARN: thinking signature generation failed: ${err}')
		''
	}
}

fn merge_cache_control_ttl(prev string, next string) string {
	if prev == '1h' || next == '1h' {
		return '1h'
	}
	if prev == '5m' || next == '5m' {
		return '5m'
	}
	return ''
}

fn heal_orphan_tool_use_ids(mut msgs []tokenizer.ChatMessage, mut pending_tool_use_ids []string) {
	if pending_tool_use_ids.len == 0 {
		return
	}
	for uid in pending_tool_use_ids {
		msgs << tokenizer.ChatMessage{
			role:         'tool'
			content:      '[tool_error] missing tool_result for tool_use_id'
			tool_call_id: uid
		}
	}
	pending_tool_use_ids.clear()
}

fn anthropic_effective_cache_ttl(ckpt_ttls []string) string {
	mut eff := ''
	for ttl in ckpt_ttls {
		eff = merge_cache_control_ttl(eff, ttl)
	}
	return eff
}

fn anthropic_cache_creation_json(cache_create_toks int, ckpt_ttls []string) string {
	if cache_create_toks <= 0 {
		return ''
	}
	eff := anthropic_effective_cache_ttl(ckpt_ttls)
	t5m := if eff == '1h' { 0 } else { cache_create_toks }
	t1h := if eff == '1h' { cache_create_toks } else { 0 }
	return ',"cache_creation":{"ephemeral_5m_input_tokens":${t5m},"ephemeral_1h_input_tokens":${t1h}}'
}

fn (mut h Handler) handle_anthropic_messages(req http.Request) http.Response {
	if req.method != .post {
		return anthropic_err_resp(.method_not_allowed, 'invalid_request_error', 'POST required on /v1/messages')
	}
	cfg := h.cfg_store.snapshot()
	raw_req_map := decode_json_object(req.data) or {
		return anthropic_err_resp(.bad_request, 'invalid_request_error', 'Invalid JSON body')
	}
	mut req_map := unpack_extra_body(raw_req_map)
	h.prepare_server_tools_and_guards(mut req_map, 'anthropic', '/v1/messages')

	if !has_non_empty_anthropic_messages(req_map) {
		return anthropic_err_resp(.bad_request, 'invalid_request_error', 'messages must be a non-empty array')
	}
	mut msgs, media, ckpt_idxs, ckpt_ttls := parse_anthropic_messages_full_with_ttls(req_map) or {
		return anthropic_err_resp(.bad_request, 'invalid_request_error', err.msg())
	}
	mut tools := cognition.canonicalize_tools(parse_anthropic_tools(req_map))
	allow_parallel_tools := apply_anthropic_tool_choice(req_map, mut tools, mut msgs) or {
		return anthropic_err_resp(.bad_request, 'invalid_request_error', err.msg())
	}
	out_sys_inst, out_rf_json, out_gbnf_src := parse_anthropic_output_config(req_map) or {
		return anthropic_err_resp(.bad_request, 'invalid_request_error', err.msg())
	}
	if out_sys_inst.len > 0 {
		msgs << tokenizer.ChatMessage{
			role:    'system'
			content: out_sys_inst
		}
	}
	_, _, _, _ := parse_loopcd_overrides(req_map) or {
		return anthropic_err_resp(.bad_request, 'invalid_request_error', err.msg())
	}
	stream := (req_map['stream'] or { json2.Any(false) }).bool()
	model_name := (req_map['model'] or { json2.Any(cfg.served_name) }).str()

	mut params := parse_sampler_params(req_map)
	if ss := req_map['stop_sequences'] {
		match ss {
			[]json2.Any {
				for item in ss {
					st := item.str()
					if st.len > 0 {
						params.stop << st
					}
				}
			}
			string {
				if ss.len > 0 {
					params.stop << ss
				}
			}
			else {}
		}
		params = cognition.normalize_sampler_params(params)
	}

	active_req_id := resolve_request_id(req)
	mut fwd_extras := parse_request_budget_extras(req_map, map[int]f32{}, false, 0) or {
		return anthropic_err_resp(.bad_request, 'invalid_request_error', err.msg())
	}
	fwd_extras.request_id = active_req_id
	enable_think, preserve_think := resolve_endpoint_thinking_flags(req_map,
		cfg.default_enable_thinking, fwd_extras.reasoning_effort)
	tpl_effort := map_template_reasoning_effort(fwd_extras.reasoning_effort)
	prompt := tokenizer.render_chat_prompt_with_effort(msgs, tools, enable_think, preserve_think,
		h.default_chat_template(''), tpl_effort)
	_, ext_rf_json := extract_template_json(req_map)
	response_format_json := if out_rf_json.len > 0 { out_rf_json } else { ext_rf_json }
	_, early_bad_rf := response_format_requires_json_schema(response_format_json)
	if early_bad_rf {
		return anthropic_err_resp(.unprocessable_entity, 'invalid_request_error',
			'Invalid response_format json_schema')
	}
	tools_json := anthropic_tools_to_template_json(tools)
	lb := eval_request_loop_breaker(mut h, msgs)
	if lb.action == 'hardstop' {
		return build_loop_hardstop_anthropic_resp(h.next_req_id('msg'), (req_map['model'] or { json2.Any(cfg.served_name) }).str(), lb)
	}
	router := cognition.new_loop_router(cfg.loop_passes, cfg.loop_passes > 1)
	loop_dec := router.resolve(enable_think, 0, ?bool(none))

	if fwd_extras.grammar_src.len == 0 && out_gbnf_src.len > 0 {
		fwd_extras = with_grammar_src(&fwd_extras, out_gbnf_src)
	}
	if regex_any := req_map['regex'] {
		rx_str := regex_any.str()
		if rx_str.len > 0 {
			rx_res := cognition.validate_regex_grammar(rx_str, cognition.GrammarLimits{})
			if !rx_res.ok {
				return text_resp(.bad_request, 'application/json', rx_res.err.format_error_envelope())
			}
		}
	}
	if fwd_extras.grammar_src.len > 0 {
		_ = cognition.parse_gbnf(fwd_extras.grammar_src) or {
			return anthropic_err_resp(.bad_request, 'invalid_request_error', 'Invalid GBNF grammar: ${err}')
		}
	}
	mut mm_ids := []u32{}
	mut mm_spans := []model.ImageEmbedSpan{}
	if media.len > 0 {
		mm_ids, mm_spans = h.prepare_multimodal_tokens(prompt, media) or {
			return anthropic_err_resp(.bad_request, 'invalid_request_error', 'Multimodal input error: ${err}')
		}
	}
	ckpt_positions := h.compute_anthropic_checkpoints_expanded(msgs, tools, enable_think, tpl_effort, ckpt_idxs, media, mm_spans)
	if ckpt_positions.len > 0 || media.len > 0 {
		fwd_extras = RequestForwardExtras{
			logit_bias:             fwd_extras.logit_bias
			want_logprobs:          fwd_extras.want_logprobs
			top_logprobs:           fwd_extras.top_logprobs
			prompt_logprobs_n:      fwd_extras.prompt_logprobs_n
			candidate_token_ids:    fwd_extras.candidate_token_ids
			min_tokens:             fwd_extras.min_tokens
			n_branches:             fwd_extras.n_branches
			best_of:                fwd_extras.best_of
			thinking_budget_tokens: fwd_extras.thinking_budget_tokens
			reasoning_effort:       fwd_extras.reasoning_effort
			is_decision_only:       fwd_extras.is_decision_only
			is_extraction:          fwd_extras.is_extraction
			extraction_fields:      fwd_extras.extraction_fields
			prefilled_tpl_prefix:   fwd_extras.prefilled_tpl_prefix
			grammar_src:            fwd_extras.grammar_src
			checkpoint_positions:   ckpt_positions
			image_spans:            mm_spans
			override_prompt_ids:    mm_ids
			has_loopcd_omega:       fwd_extras.has_loopcd_omega
			loopcd_omega:           fwd_extras.loopcd_omega
			has_loopcd_ref:         fwd_extras.has_loopcd_ref
			loopcd_ref:             fwd_extras.loopcd_ref
			return_progress:        fwd_extras.return_progress
			return_timings:         fwd_extras.return_timings
			cancel_epoch:           fwd_extras.cancel_epoch
			request_id:             fwd_extras.request_id
			capture:                fwd_extras.capture
			weight_edits:           fwd_extras.weight_edits
			guest_request:          fwd_extras.guest_request
			sys_stash_key:          fwd_extras.sys_stash_key
			sys_prompt_tokens:      fwd_extras.sys_prompt_tokens
			is_disconnected:        fwd_extras.is_disconnected
			on_keepalive:           fwd_extras.on_keepalive
			on_progress:            fwd_extras.on_progress
		}
	}
	deltas, mut prompt_toks, mut comp_toks, _acc_pred, _rej_pred, finish_reason, esv_step, _, matched_stop, cached_prefix := h.run_scheduled_request_with_cache(prompt,
		&params, loop_dec, false, tools_json, response_format_json, &fwd_extras)
	if finish_reason == 'overloaded' {
		return anthropic_err_resp(.service_unavailable, 'overloaded_error', 'Scheduler queue/batch capacity exceeded')
	}

	msg_id := h.next_hex_id('msg') or {
		return anthropic_err_resp(.internal_server_error, 'api_error', 'ID generation failed')
	}
	cache_read_toks := cached_prefix
	cache_create_toks := if ckpt_positions.len > 0 && prompt_toks > cached_prefix {
		prompt_toks - cached_prefix
	} else {
		0
	}
	mut stop_reason := if matched_stop.len > 0 {
		'stop_sequence'
	} else {
		match finish_reason {
			'length' { 'max_tokens' }
			'tool_calls' { 'tool_use' }
			'stop_sequence' { 'stop_sequence' }
			else { 'end_turn' }
		}
	}
	stop_seq_json := if matched_stop.len > 0 { jstr(matched_stop) } else { 'null' }

	cache_create_ext := anthropic_cache_creation_json(cache_create_toks, ckpt_ttls)
	cache_ttl_hdr := anthropic_effective_cache_ttl(ckpt_ttls)
	if stream {
		mut sb := strings.new_builder(2048)
		sse_named_event(mut sb, 'message_start', '{"type":"message_start","message":{"id":${jstr(msg_id)},"type":"message","role":"assistant","content":[],"model":${jstr(model_name)},"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":${prompt_toks},"cache_read_input_tokens":${cache_read_toks},"cache_creation_input_tokens":${cache_create_toks}${cache_create_ext},"output_tokens":0}}}')
		mut blk_idx := 0
		mut blk_type := ''
		mut tool_idx := 0
		mut think_acc := strings.new_builder(128)
		mut stream_text_acc := strings.new_builder(256)
		for d in deltas {
			if d.reasoning.len > 0 {
				if blk_type != 'thinking' {
					if blk_type.len > 0 {
						sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${blk_idx}}')
						blk_idx++
					}
					sse_named_event(mut sb, 'content_block_start', '{"type":"content_block_start","index":${blk_idx},"content_block":{"type":"thinking","thinking":""}}')
					blk_type = 'thinking'
				}
				think_acc.write_string(d.reasoning)
				sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${blk_idx},"delta":{"type":"thinking_delta","thinking":${jstr(d.reasoning)}}}')
			}
			if d.content.len > 0 {
				if blk_type != 'text' {
					if blk_type.len > 0 {
						if blk_type == 'thinking' {
							sig_sec := anthropic_sig_secret() or {
								eprintln('[anthropic] WARN: thinking signature secret unavailable: ${err}')
								[]u8{}
							}
							sig := anthropic_thinking_signature_model(msg_id, model_name, think_acc.str(), sig_sec) or {
								eprintln('[anthropic] WARN: thinking signature generation failed: ${err}')
								''
							}
							think_acc.go_back_to(0)
							sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${blk_idx},"delta":{"type":"signature_delta","signature":${jstr(sig)}}}')
						}
						sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${blk_idx}}')
						blk_idx++
					}
					sse_named_event(mut sb, 'content_block_start', '{"type":"content_block_start","index":${blk_idx},"content_block":{"type":"text","text":""}}')
					blk_type = 'text'
				}
				stream_text_acc.write_string(d.content)
				sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${blk_idx},"delta":{"type":"text_delta","text":${jstr(d.content)}}}')
			}
			if tc := d.tool_call {
				if is_anthropic_tool_choice_none(req_map) {
					continue
				}
				if !allow_parallel_tools && tool_idx >= 1 {
					continue
				}
				if blk_type.len > 0 {
					if blk_type == 'thinking' {
						sig_sec := anthropic_sig_secret() or {
							eprintln('[anthropic] WARN: thinking signature secret unavailable: ${err}')
							[]u8{}
						}
						sig := anthropic_thinking_signature_model(msg_id, model_name, think_acc.str(), sig_sec) or {
							eprintln('[anthropic] WARN: thinking signature generation failed: ${err}')
							''
						}
						think_acc.go_back_to(0)
						sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${blk_idx},"delta":{"type":"signature_delta","signature":${jstr(sig)}}}')
					}
					sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${blk_idx}}')
					blk_idx++
					blk_type = ''
				}
				args_json := cognition.normalize_tool_args_json(tc.args, find_tool_schema_json(tools, tc.name))
				tu_id := 'toolu_${msg_id}_${tool_idx}'
				tool_idx++
				sse_named_event(mut sb, 'content_block_start', '{"type":"content_block_start","index":${blk_idx},"content_block":{"type":"tool_use","id":${jstr(tu_id)},"name":${jstr(tc.name)},"input":{}}}')
				sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${blk_idx},"delta":{"type":"input_json_delta","partial_json":${jstr(args_json)}}}')
				sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${blk_idx}}')
				blk_idx++
			}
		}
		if blk_type.len > 0 {
			if blk_type == 'thinking' {
				sig_sec := anthropic_sig_secret() or {
					eprintln('[anthropic] WARN: thinking signature secret unavailable: ${err}')
					[]u8{}
				}
				sig := anthropic_thinking_signature_model(msg_id, model_name, think_acc.str(), sig_sec) or {
					eprintln('[anthropic] WARN: thinking signature generation failed: ${err}')
					''
				}
				think_acc.go_back_to(0)
				sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${blk_idx},"delta":{"type":"signature_delta","signature":${jstr(sig)}}}')
			}
			sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${blk_idx}}')
		}
		if response_format_json.trim_space().len > 0
			&& !validate_anthropic_structured_output(response_format_json, stream_text_acc.str(), h.vocab_strs) {
			eprintln('[anthropic] warn=json_schema_validation_failed msg_id=${msg_id}')
			sse_named_event(mut sb, 'error', '{"type":"error","error":{"type":"invalid_request_error","message":"Structured output failed json_schema validation"}}')
			budget := h.compute_budget_for_request(prompt_toks, &params, enable_think, &fwd_extras)
			return apply_request_id_header(with_budget_headers(with_step_header(text_resp(.ok, 'text/event-stream', sb.str()), esv_step), budget), active_req_id)
		}
		stop_reason = finalize_anthropic_stop_reason(stop_reason, tool_idx)
		sse_named_event(mut sb, 'message_delta', '{"type":"message_delta","delta":{"stop_reason":${jstr(stop_reason)},"stop_sequence":${stop_seq_json}},"usage":{"output_tokens":${comp_toks}}}')
		sse_named_event(mut sb, 'message_stop', '{"type":"message_stop"}')
		budget := h.compute_budget_for_request(prompt_toks, &params, enable_think, &fwd_extras)
		return apply_request_id_header(with_budget_headers(with_step_header(text_resp(.ok, 'text/event-stream', sb.str()), esv_step), budget), active_req_id)
	}

	mut reason_sb := strings.new_builder(256)
	mut text_sb := strings.new_builder(256)
	mut content_blocks := []string{}
	mut anth_parsed_tcs := []cognition.ParsedToolCall{}
	for d in deltas {
		if d.reasoning.len > 0 {
			reason_sb.write_string(d.reasoning)
		}
		if d.content.len > 0 {
			text_sb.write_string(d.content)
		}
		if tc := d.tool_call {
			anth_parsed_tcs << tc
		}
	}
	mut anth_text := text_sb.str()
	mut anth_reason := reason_sb.str()
	if !is_anthropic_tool_choice_none(req_map) && tools.len > 0 {
		anth_hist := extract_recent_tool_history(msgs)
		rep_tcs, rep_txt, any_rep := finalize_tool_calls_with_repair(anth_parsed_tcs, anth_text,
			finish_reason, tools, anth_hist)
		if any_rep {
			anth_parsed_tcs = rep_tcs.clone()
			anth_text = rep_txt
		}
	}
	wd_anth_t, wd_anth_r, anth_wd_tcs := apply_nonstream_wire_dialect(req_map, anth_text,
		anth_reason, anth_parsed_tcs.len == 0, is_anthropic_tool_choice_none(req_map), allow_parallel_tools)
	anth_text = wd_anth_t
	anth_reason = wd_anth_r
	if anth_wd_tcs.len > 0 {
		anth_parsed_tcs << anth_wd_tcs
	}
	if !is_anthropic_tool_choice_none(req_map) && anth_parsed_tcs.len > 0
		&& stop_reason != 'tool_use' {
		stop_reason = 'tool_use'
	}
	anth_text, anth_reason, stop_reason, prompt_toks, comp_toks = h.maybe_run_anthropic_server_tools(msgs, tools, enable_think, &params, loop_dec, tools_json, response_format_json, &fwd_extras, msg_id, anth_text, anth_reason, mut anth_parsed_tcs, stop_reason, prompt_toks, comp_toks)
	guarded_anth_text, anth_guard := h.apply_output_security_guards(req_map, '/v1/messages',
		prompt, anth_text, anth_parsed_tcs, stop_reason)
	anth_text = guarded_anth_text
	guarded_anth_reason, anth_reason_guard := h.apply_output_security_guards(req_map, '/v1/messages',
		prompt, anth_reason, []cognition.ParsedToolCall{}, stop_reason)
	anth_reason = guarded_anth_reason
	if anth_reason.len > 0 {
		sig_sec := anthropic_sig_secret() or {
			eprintln('[anthropic] WARN: thinking signature secret unavailable: ${err}')
			[]u8{}
		}
		sig := anthropic_thinking_signature_model(msg_id, model_name, anth_reason, sig_sec) or {
			eprintln('[anthropic] WARN: thinking signature generation failed: ${err}')
			''
		}
		content_blocks << '{"type":"thinking","thinking":${jstr(anth_reason)},"signature":${jstr(sig)}}'
	}
	if response_format_json.len > 0 && anth_text.trim_space().starts_with('{') {
		anth_text = cognition.repair_latex_json_escapes(anth_text)
	}
	if response_format_json.trim_space().len > 0
		&& !validate_anthropic_structured_output(response_format_json, anth_text, h.vocab_strs) {
		eprintln('[anthropic] warn=json_schema_validation_failed msg_id=${msg_id}')
		return anthropic_err_resp(.unprocessable_entity, 'invalid_request_error',
			'Structured output failed json_schema validation')
	}
	if anth_text.len > 0 || content_blocks.len == 0 {
		content_blocks << '{"type":"text","text":${jstr(anth_text)}}'
	}
	anth_tc_none := is_anthropic_tool_choice_none(req_map)
	mut tool_idx := 0
	for tc in anth_parsed_tcs {
		if anth_tc_none {
			continue
		}
		if !allow_parallel_tools && tool_idx >= 1 {
			continue
		}
		args_json := cognition.normalize_tool_args_json(tc.args, find_tool_schema_json(tools, tc.name))
		content_blocks << '{"type":"tool_use","id":${jstr('toolu_${msg_id}_${tool_idx}')},"name":${jstr(tc.name)},"input":${args_json}}'
		tool_idx++
	}
	stop_reason = finalize_anthropic_stop_reason(stop_reason, tool_idx)
	anth_audit := cognition.audit_before_submit(anth_text, anth_parsed_tcs, false)
	anth_audit_ok := anth_audit.passed && anth_guard.audit_passed && anth_reason_guard.audit_passed
	body := '{"id":${jstr(msg_id)},"type":"message","role":"assistant","content":[${content_blocks.join(',')}],"model":${jstr(model_name)},"stop_reason":${jstr(stop_reason)},"stop_sequence":${stop_seq_json},"usage":{"input_tokens":${prompt_toks},"cache_read_input_tokens":${cache_read_toks},"cache_creation_input_tokens":${cache_create_toks}${cache_create_ext},"output_tokens":${comp_toks}}}'
	budget := h.compute_budget_for_request(prompt_toks, &params, enable_think, &fwd_extras)
	mut anth_resp := with_budget_headers(with_step_header(json_resp(.ok, body), esv_step), budget)
	if cache_ttl_hdr.len > 0 {
		header_add_custom_logged(mut anth_resp.header, 'X-ESV-Cache-TTL', cache_ttl_hdr)
	}
	header_add_custom_logged(mut anth_resp.header, 'X-ESV-Audit-Passed', if anth_audit_ok {
		'true'
	} else {
		'false'
	})
	return apply_request_id_header(anth_resp, active_req_id)
}

fn (mut h Handler) stream_anthropic_messages_map(raw_map map[string]json2.Any, mut conn net.TcpConn) {
	mut req_map := unpack_extra_body(raw_map)
	h.prepare_server_tools_and_guards(mut req_map, 'anthropic', '/v1/messages')
	cfg := h.cfg_store.snapshot()

	if !has_non_empty_anthropic_messages(req_map) {
		write_http_response_logged(mut conn, anthropic_err_resp(.bad_request, 'invalid_request_error', 'messages must be a non-empty array'), false, '/v1/messages')
		return
	}
	mut msgs, media, ckpt_idxs, ckpt_ttls := parse_anthropic_messages_full_with_ttls(req_map) or {
		write_http_response_logged(mut conn, anthropic_err_resp(.bad_request, 'invalid_request_error', err.msg()), false, '/v1/messages')
		return
	}
	mut tools := cognition.canonicalize_tools(parse_anthropic_tools(req_map))
	allow_parallel_tools := apply_anthropic_tool_choice(req_map, mut tools, mut msgs) or {
		write_http_response_logged(mut conn, anthropic_err_resp(.bad_request, 'invalid_request_error', err.msg()), false, '/v1/messages')
		return
	}
	out_sys_inst, out_rf_json, out_gbnf_src := parse_anthropic_output_config(req_map) or {
		write_http_response_logged(mut conn, anthropic_err_resp(.bad_request, 'invalid_request_error', err.msg()), false, '/v1/messages')
		return
	}
	if out_sys_inst.len > 0 {
		msgs << tokenizer.ChatMessage{
			role:    'system'
			content: out_sys_inst
		}
	}
	_, _, _, _ := parse_loopcd_overrides(req_map) or {
		write_http_response_logged(mut conn, anthropic_err_resp(.bad_request, 'invalid_request_error', err.msg()), false, '/v1/messages')
		return
	}
	model_name := (req_map['model'] or { json2.Any(cfg.served_name) }).str()
	mut params := parse_sampler_params(req_map)
	if ss := req_map['stop_sequences'] {
		match ss {
			[]json2.Any {
				for item in ss {
					st := item.str()
					if st.len > 0 {
						params.stop << st
					}
				}
			}
			string {
				if ss.len > 0 {
					params.stop << ss
				}
			}
			else {}
		}
		params = cognition.normalize_sampler_params(params)
	}
	mut fwd_extras := parse_request_budget_extras(req_map, map[int]f32{}, false, 0) or {
		write_http_response_logged(mut conn, anthropic_err_resp(.bad_request, 'invalid_request_error', err.msg()), false, '/v1/messages')
		return
	}
	enable_think, preserve_think := resolve_endpoint_thinking_flags(req_map,
		cfg.default_enable_thinking, fwd_extras.reasoning_effort)
	tpl_effort := map_template_reasoning_effort(fwd_extras.reasoning_effort)
	prompt := tokenizer.render_chat_prompt_with_effort(msgs, tools, enable_think, preserve_think,
		h.default_chat_template(''), tpl_effort)
	_, ext_rf_json := extract_template_json(req_map)
	response_format_json := if out_rf_json.len > 0 { out_rf_json } else { ext_rf_json }
	req_schema, early_bad_rf := response_format_requires_json_schema(response_format_json)
	if early_bad_rf {
		write_http_response_logged(mut conn, anthropic_err_resp(.unprocessable_entity, 'invalid_request_error',
			'Invalid response_format json_schema'), false, '/v1/messages')
		return
	}
	tools_json := anthropic_tools_to_template_json(tools)
	router := cognition.new_loop_router(cfg.loop_passes, cfg.loop_passes > 1)
	loop_dec := router.resolve(enable_think, 0, ?bool(none))

	msg_id := h.next_hex_id('msg') or {
		write_http_response_logged(mut conn, anthropic_err_resp(.internal_server_error, 'api_error', 'ID generation failed'), false, '/v1/messages')
		return
	}
	mut emit := &SseEmitState{}
	mut conn_ptr := &conn
	defer {
		finalize_sse_stream(mut conn, mut emit)
	}

	conn_req_id, _ := get_conn_request_context(conn.handle)
	fwd_extras.request_id = if conn_req_id.len > 0 { conn_req_id } else { msg_id }
	if fwd_extras.grammar_src.len == 0 && out_gbnf_src.len > 0 {
		fwd_extras = with_grammar_src(&fwd_extras, out_gbnf_src)
	}
	if fwd_extras.grammar_src.len > 0 {
		_ = cognition.parse_gbnf(fwd_extras.grammar_src) or {
			write_http_response_logged(mut conn, anthropic_err_resp(.bad_request, 'invalid_request_error', 'Invalid GBNF grammar: ${err}'), false, '/v1/messages')
			return
		}
	}
	mut mm_ids := []u32{}
	mut mm_spans := []model.ImageEmbedSpan{}
	if media.len > 0 {
		mm_ids, mm_spans = h.prepare_multimodal_tokens(prompt, media) or {
			write_http_response_logged(mut conn, anthropic_err_resp(.bad_request, 'invalid_request_error', 'Multimodal input error: ${err}'), false, '/v1/messages')
			return
		}
	}
	ckpt_positions := h.compute_anthropic_checkpoints_expanded(msgs, tools, enable_think, tpl_effort, ckpt_idxs, media, mm_spans)
	if ckpt_positions.len > 0 || media.len > 0 {
		fwd_extras = RequestForwardExtras{
			logit_bias:             fwd_extras.logit_bias
			want_logprobs:          fwd_extras.want_logprobs
			top_logprobs:           fwd_extras.top_logprobs
			prompt_logprobs_n:      fwd_extras.prompt_logprobs_n
			candidate_token_ids:    fwd_extras.candidate_token_ids
			min_tokens:             fwd_extras.min_tokens
			n_branches:             fwd_extras.n_branches
			best_of:                fwd_extras.best_of
			thinking_budget_tokens: fwd_extras.thinking_budget_tokens
			reasoning_effort:       fwd_extras.reasoning_effort
			is_decision_only:       fwd_extras.is_decision_only
			is_extraction:          fwd_extras.is_extraction
			extraction_fields:      fwd_extras.extraction_fields
			prefilled_tpl_prefix:   fwd_extras.prefilled_tpl_prefix
			grammar_src:            fwd_extras.grammar_src
			checkpoint_positions:   ckpt_positions
			image_spans:            mm_spans
			override_prompt_ids:    mm_ids
			has_loopcd_omega:       fwd_extras.has_loopcd_omega
			loopcd_omega:           fwd_extras.loopcd_omega
			has_loopcd_ref:         fwd_extras.has_loopcd_ref
			loopcd_ref:             fwd_extras.loopcd_ref
			return_progress:        fwd_extras.return_progress
			return_timings:         fwd_extras.return_timings
			cancel_epoch:           fwd_extras.cancel_epoch
			request_id:             fwd_extras.request_id
			capture:                fwd_extras.capture
			weight_edits:           fwd_extras.weight_edits
			guest_request:          fwd_extras.guest_request
			sys_stash_key:          fwd_extras.sys_stash_key
			sys_prompt_tokens:      fwd_extras.sys_prompt_tokens
			is_disconnected:        fwd_extras.is_disconnected
			on_keepalive:           fwd_extras.on_keepalive
			on_progress:            fwd_extras.on_progress
		}
	}
	pre_ids := if mm_ids.len > 0 { mm_ids } else { h.encode_prompt(prompt) }
	est_cached_prefix := h.match_radix_prefix_tokens_multimodal(pre_ids, mm_spans)
	has_ckpts := ckpt_positions.len > 0

	on_start := fn [mut emit, mut conn_ptr, msg_id, model_name, est_cached_prefix, has_ckpts, ckpt_ttls] (prompt_toks int) bool {
		if !emit.headers_sent {
			write_sse_headers(mut conn_ptr) or {
				emit.write_ok = false
				return false
			}
			emit.headers_sent = true
		}
		cache_create := if has_ckpts && prompt_toks > est_cached_prefix {
			prompt_toks - est_cached_prefix
		} else {
			0
		}
		cache_create_ext := anthropic_cache_creation_json(cache_create, ckpt_ttls)
		mut sb := strings.new_builder(512)
		sse_named_event(mut sb, 'message_start', '{"type":"message_start","message":{"id":${jstr(msg_id)},"type":"message","role":"assistant","content":[],"model":${jstr(model_name)},"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":${prompt_toks},"cache_read_input_tokens":${est_cached_prefix},"cache_creation_input_tokens":${cache_create}${cache_create_ext},"output_tokens":0}}}')
		write_sse_chunk(mut conn_ptr, sb.str()) or {
			emit.write_ok = false
			return false
		}
		return true
	}
	anth_tc_none := is_anthropic_tool_choice_none(req_map)
	wire_dialect_len := (req_map['wire_dialect'] or { json2.Any('') }).str().len
	capture_fallback_content := !anth_tc_none && (tools.len > 0 || wire_dialect_len > 0)
	mut srv_buf := &StreamServerToolBuf{}
	srv_tools_on := cfg.server_tools_enabled
	mut tc_st := &AnthropicToolStreamState{}
	mut stream_content := &StreamFallbackCapture{}
	mut schema_capture := &StreamFallbackCapture{}
	on_delta := fn [mut emit, mut conn_ptr, mut srv_buf, mut tc_st, mut stream_content, mut schema_capture, req_schema, srv_tools_on, msg_id, model_name, allow_parallel_tools, anth_tc_none, tools, capture_fallback_content] (d cognition.StreamDelta) bool {
		if req_schema && d.content.len > 0 {
			schema_capture.append(d.content)
		}
		return emit_anthropic_stream_delta(d, mut emit, mut conn_ptr, mut srv_buf, mut tc_st,
			mut stream_content, srv_tools_on, msg_id, model_name, allow_parallel_tools,
			anth_tc_none, tools, capture_fallback_content)
	}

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
		write_sse_chunk(mut conn_ptr, 'event: ping\ndata: {"type":"ping"}\n\n') or {
			emit.write_ok = false
			return false
		}
		return true
	}
	_, mut comp_toks, _, _, finish_reason, _, matched_stop, _ := h.stream_scheduled_request_with_cache(prompt, &params,
		loop_dec, false, tools_json, response_format_json, &fwd_extras, on_start, on_delta)
	if finish_reason == 'overloaded' {
		if !emit.headers_sent {
			write_http_response_logged(mut conn, anthropic_err_resp(.service_unavailable, 'overloaded_error', 'Scheduler queue/batch capacity exceeded'), false, '/v1/messages')
		} else {
			if !write_sse_chunk_logged(mut conn, 'event: error\ndata: {"type":"error","error":{"type":"overloaded_error","message":"Scheduler queue/batch capacity exceeded"}}\n\n', '/v1/messages') {
				emit.write_ok = false
			}
			finalize_sse_stream(mut conn, mut emit)
		}
		return
	}
	if finish_reason == 'fault' {
		if !emit.headers_sent {
			write_http_response_logged(mut conn, anthropic_err_resp(.internal_server_error, 'api_error', 'Inference engine fault'), false, '/v1/messages')
		} else {
			if !write_sse_chunk_logged(mut conn, 'event: error\ndata: {"type":"error","error":{"type":"api_error","message":"Inference engine fault"}}\n\n', '/v1/messages') {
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
	mut stop_reason := if matched_stop.len > 0 {
		'stop_sequence'
	} else {
		match finish_reason {
			'length' { 'max_tokens' }
			'tool_calls' { 'tool_use' }
			'stop_sequence' { 'stop_sequence' }
			else { 'end_turn' }
		}
	}
	if srv_buf.tcs.len > 0 && emit.tool_idx == 0 {
		stop_reason, comp_toks = h.stream_anthropic_server_tool_followup(mut conn, mut emit, msg_id, msgs, tools, enable_think, &params, loop_dec, tools_json, response_format_json, &fwd_extras, srv_buf.tcs, comp_toks)
	}
	stop_seq_json := if matched_stop.len > 0 { jstr(matched_stop) } else { 'null' }
	mut sb := strings.new_builder(512)
	if tc_st.tc_live {
		schema := find_tool_schema_json(tools, tc_st.tc_name)
		close_frag := closing_tool_args_fragment(&tc_st.tc_arg_st, schema)
		tc_st.tc_arg_st.reset()
		sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"input_json_delta","partial_json":${jstr(close_frag)}}}')
		sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
		emit.blk_idx++
		emit.blk_type = ''
		emit.tool_idx++
		tc_st.tc_live = false
	} else if capture_fallback_content && emit.tool_idx == 0 && stream_content.len() > 0 {
		rec_tcs := collect_stream_fallback_tool_calls(mut stream_content, tools, finish_reason, msgs, req_map, anth_tc_none, allow_parallel_tools, msg_id, '/v1/messages')
		for tc in rec_tcs {
			if !allow_parallel_tools && emit.tool_idx >= 1 {
				break
			}
			if emit.blk_type.len > 0 {
				if emit.blk_type == 'thinking' {
					sig := anthropic_thinking_signature_for_model(msg_id, model_name, emit.text_sb.str())
					emit.text_sb.go_back_to(0)
					sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"signature_delta","signature":${jstr(sig)}}}')
				}
				sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
				emit.blk_idx++
				emit.blk_type = ''
			}
			args_json := cognition.normalize_tool_args_json(tc.args, find_tool_schema_json(tools, tc.name))
			tu_id := 'toolu_${msg_id}_${emit.tool_idx}'
			emit.tool_idx++
			sse_named_event(mut sb, 'content_block_start', '{"type":"content_block_start","index":${emit.blk_idx},"content_block":{"type":"tool_use","id":${jstr(tu_id)},"name":${jstr(tc.name)},"input":{}}}')
			sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"input_json_delta","partial_json":${jstr(args_json)}}}')
			sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
			emit.blk_idx++
		}
	}
	stop_reason = finalize_anthropic_stop_reason(stop_reason, emit.tool_idx)
	if emit.blk_type.len > 0 {
		if emit.blk_type == 'thinking' {
			sig := anthropic_thinking_signature_for_model(msg_id, model_name, emit.text_sb.str())
			emit.text_sb.go_back_to(0)
			sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"signature_delta","signature":${jstr(sig)}}}')
		}
		sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
	}
	if req_schema
		&& !validate_anthropic_structured_output(response_format_json, schema_capture.take(), h.vocab_strs) {
		eprintln('[anthropic] warn=json_schema_validation_failed msg_id=${msg_id}')
		sse_named_event(mut sb, 'error', '{"type":"error","error":{"type":"invalid_request_error","message":"Structured output failed json_schema validation"}}')
		if !write_sse_chunk_logged(mut conn, sb.str(), '/v1/messages') {
			return
		}
		finalize_sse_stream(mut conn, mut emit)
		return
	}
	sse_named_event(mut sb, 'message_delta', '{"type":"message_delta","delta":{"stop_reason":${jstr(stop_reason)},"stop_sequence":${stop_seq_json}},"usage":{"output_tokens":${comp_toks}}}')
	sse_named_event(mut sb, 'message_stop', '{"type":"message_stop"}')
	if !write_sse_chunk_logged(mut conn, sb.str(), '/v1/messages') {
		return
	}
	finalize_sse_stream(mut conn, mut emit)
}

@[heap]
struct AnthropicToolStreamState {
mut:
	tc_live            bool
	tc_name            string
	tc_closed_by_delta bool
	tc_closed_name     string
	tc_arg_st          StreamedToolArgState
}

fn emit_anthropic_stream_delta(d cognition.StreamDelta, mut emit SseEmitState, mut conn net.TcpConn, mut srv_buf StreamServerToolBuf, mut st AnthropicToolStreamState, mut stream_content StreamFallbackCapture, srv_tools_on bool, msg_id string, model_name string, allow_parallel_tools bool, anth_tc_none bool, tools []tokenizer.ChatTool, capture_fallback_content bool) bool {
	emit.out_sb.go_back_to(0)
	if d.reasoning.len > 0 {
		if emit.blk_type != 'thinking' {
			if emit.blk_type.len > 0 {
				sse_named_event(mut emit.out_sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
				emit.blk_idx++
			}
			sse_named_event(mut emit.out_sb, 'content_block_start', '{"type":"content_block_start","index":${emit.blk_idx},"content_block":{"type":"thinking","thinking":""}}')
			emit.blk_type = 'thinking'
		}
		emit.text_sb.write_string(d.reasoning)
		emit.out_sb.write_string('event: content_block_delta\ndata: {"type":"content_block_delta","index":')
		emit.out_sb.write_string(emit.blk_idx.str())
		emit.out_sb.write_string(',"delta":{"type":"thinking_delta","thinking":')
		write_json_escaped(mut emit.out_sb, d.reasoning)
		emit.out_sb.write_string('}}\n\n')
	}
	if d.content.len > 0 {
		if capture_fallback_content {
			stream_content.append(d.content)
		}
		if emit.blk_type != 'text' {
			if emit.blk_type.len > 0 {
				if emit.blk_type == 'thinking' {
					sig := anthropic_thinking_signature_for_model(msg_id, model_name, emit.text_sb.str())
					emit.text_sb.go_back_to(0)
					sse_named_event(mut emit.out_sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"signature_delta","signature":${jstr(sig)}}}')
				}
				sse_named_event(mut emit.out_sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
				emit.blk_idx++
			}
			sse_named_event(mut emit.out_sb, 'content_block_start', '{"type":"content_block_start","index":${emit.blk_idx},"content_block":{"type":"text","text":""}}')
			emit.blk_type = 'text'
		}
		emit.out_sb.write_string('event: content_block_delta\ndata: {"type":"content_block_delta","index":')
		emit.out_sb.write_string(emit.blk_idx.str())
		emit.out_sb.write_string(',"delta":{"type":"text_delta","text":')
		write_json_escaped(mut emit.out_sb, d.content)
		emit.out_sb.write_string('}}\n\n')
	}
	if td := d.tool_call_delta {
		if !(srv_tools_on && is_server_tool(td.name)) && !anth_tc_none && (allow_parallel_tools || emit.tool_idx < 1) {
			if td.is_start {
				if st.tc_live {
					schema := find_tool_schema_json(tools, st.tc_name)
					close_frag := closing_tool_args_fragment(&st.tc_arg_st, schema)
					st.tc_arg_st.reset()
					sse_named_event(mut emit.out_sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"input_json_delta","partial_json":${jstr(close_frag)}}}')
					sse_named_event(mut emit.out_sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
					emit.blk_idx++
					emit.blk_type = ''
					emit.tool_idx++
					st.tc_live = false
					st.tc_name = ''
					st.tc_closed_by_delta = false
					st.tc_closed_name = ''
				}
				if allow_parallel_tools || emit.tool_idx < 1 {
					if emit.blk_type.len > 0 {
						if emit.blk_type == 'thinking' {
							sig := anthropic_thinking_signature_for_model(msg_id, model_name, emit.text_sb.str())
							emit.text_sb.go_back_to(0)
							sse_named_event(mut emit.out_sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"signature_delta","signature":${jstr(sig)}}}')
						}
						sse_named_event(mut emit.out_sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
						emit.blk_idx++
					}
					tu_id := 'toolu_${msg_id}_${emit.tool_idx}'
					emit.blk_type = 'tool_use'
					st.tc_arg_st.reset()
					st.tc_live = true
					st.tc_name = td.name
					st.tc_closed_by_delta = false
					st.tc_closed_name = ''
					sse_named_event(mut emit.out_sb, 'content_block_start', '{"type":"content_block_start","index":${emit.blk_idx},"content_block":{"type":"tool_use","id":${jstr(tu_id)},"name":${jstr(td.name)},"input":{}}}')
					sse_named_event(mut emit.out_sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"input_json_delta","partial_json":"{"}}')
				}
			}
			if st.tc_live && td.arg_key.len > 0 {
				schema := find_tool_schema_json(tools, st.tc_name)
				frag := advance_streamed_tool_arg(mut st.tc_arg_st, &td, schema)
				if frag.len > 0 {
					sse_named_event(mut emit.out_sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"input_json_delta","partial_json":${jstr(frag)}}}')
				}
			}
			if td.is_end && st.tc_live {
				schema := find_tool_schema_json(tools, st.tc_name)
				close_frag := closing_tool_args_fragment(&st.tc_arg_st, schema)
				st.tc_arg_st.reset()
				sse_named_event(mut emit.out_sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"input_json_delta","partial_json":${jstr(close_frag)}}}')
				sse_named_event(mut emit.out_sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
				emit.blk_idx++
				emit.blk_type = ''
				emit.tool_idx++
				closed_name := if td.name.len > 0 { td.name } else { st.tc_name }
				st.tc_live = false
				st.tc_name = ''
				st.tc_closed_by_delta = true
				st.tc_closed_name = closed_name
			}
		}
	}
	if tc := d.tool_call {
		if srv_tools_on && is_server_tool(tc.name) {
			srv_buf.tcs << tc
			if emit.out_sb.len > 0 {
				write_sse_chunk_sb(mut conn, mut emit.out_sb) or {
					emit.write_ok = false
					return false
				}
			}
			return true
		}
		if anth_tc_none || (!allow_parallel_tools && emit.tool_idx >= 1) {
			st.tc_arg_st.reset()
			st.tc_live = false
			st.tc_name = ''
			st.tc_closed_by_delta = false
			st.tc_closed_name = ''
			if emit.out_sb.len > 0 {
				write_sse_chunk_sb(mut conn, mut emit.out_sb) or {
					emit.write_ok = false
					return false
				}
			}
			return true
		}
		if st.tc_live {
			schema := find_tool_schema_json(tools, st.tc_name)
			close_frag := closing_tool_args_fragment(&st.tc_arg_st, schema)
			st.tc_arg_st.reset()
			sse_named_event(mut emit.out_sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"input_json_delta","partial_json":${jstr(close_frag)}}}')
			sse_named_event(mut emit.out_sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
			emit.blk_idx++
			emit.blk_type = ''
			emit.tool_idx++
			st.tc_live = false
			st.tc_name = ''
			st.tc_closed_by_delta = false
			st.tc_closed_name = ''
		} else if st.tc_closed_by_delta && (st.tc_closed_name.len == 0 || st.tc_closed_name == tc.name) {
			st.tc_closed_by_delta = false
			st.tc_closed_name = ''
		} else {
			st.tc_closed_by_delta = false
			st.tc_closed_name = ''
			if emit.blk_type.len > 0 {
				if emit.blk_type == 'thinking' {
					sig := anthropic_thinking_signature_for_model(msg_id, model_name, emit.text_sb.str())
					emit.text_sb.go_back_to(0)
					sse_named_event(mut emit.out_sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"signature_delta","signature":${jstr(sig)}}}')
				}
				sse_named_event(mut emit.out_sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
				emit.blk_idx++
				emit.blk_type = ''
			}
			rep := cognition.repair_tool_call(tc, tools, []string{})
			args_json := cognition.normalize_tool_args_json(rep.args, find_tool_schema_json(tools, rep.name))
			tu_id := 'toolu_${msg_id}_${emit.tool_idx}'
			emit.tool_idx++
			sse_named_event(mut emit.out_sb, 'content_block_start', '{"type":"content_block_start","index":${emit.blk_idx},"content_block":{"type":"tool_use","id":${jstr(tu_id)},"name":${jstr(rep.name)},"input":{}}}')
			sse_named_event(mut emit.out_sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"input_json_delta","partial_json":${jstr(args_json)}}}')
			sse_named_event(mut emit.out_sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
			emit.blk_idx++
		}
	}
	if emit.out_sb.len > 0 {
		write_sse_chunk_sb(mut conn, mut emit.out_sb) or {
			emit.write_ok = false
			return false
		}
	}
	return true
}
