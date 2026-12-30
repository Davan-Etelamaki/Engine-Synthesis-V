module anthropic

import contracts
import json2
import net
import net.http
import server.infra
import server.protocols.shared as pshared
import server.security
import server.wire
import strings
import tokenizer

pub fn validate_anthropic_structured_output(hooks contracts.CognitionProtocolHooks, schema_check_fn fn (string, string, []string) bool, rf_json string, output_text string, vocab_strs []string) bool {
	req_schema, bad_rf := pshared.response_format_requires_json_schema(rf_json)
	if bad_rf {
		return false
	}
	if !req_schema {
		return true
	}
	mut cand := output_text
	if cand.trim_space().starts_with('{') {
		cand = contracts.repair_latex_json_escapes(cand)
	}
	return pshared.validate_structured_json_schema_response_with_hooks(hooks, schema_check_fn, rf_json, cand, vocab_strs)
}

const anthropic_supported_effort_levels = ['low', 'medium', 'high', 'xhigh', 'max']

pub fn anthropic_capabilities_fields_json() string {
	mut levels := []string{cap: anthropic_supported_effort_levels.len}
	for lv in anthropic_supported_effort_levels {
		levels << wire.jstr(lv)
	}
	return '"supports_effort":true,"supported_effort_levels":[${levels.join(',')}],"supports_adaptive_thinking":true'
}

pub fn anthropic_thinking_signature_for_model_in(mut st security.AnthropicSigSecretState, cfg AnthropicSigConfig, msg_id string, model_name string, thinking_text string) string {
	if model_name.trim_space().len == 0 {
		eprintln('[anthropic] WARN: thinking signature skipped due to empty model_name')
		return ''
	}
	if &st == unsafe { nil } {
		eprintln('[anthropic] WARN: thinking signature skipped due to nil sig_state')
		return ''
	}
	secret := anthropic_sig_secret(mut st, cfg) or {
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

fn sanitize_anthropic_stream_error_code(code string) string {
	if code in [
		'tool_call_truncated',
		'tool_call_repetition_loop',
		'content_repetition_loop:repeated_block',
		'content_repetition_loop:repeated_tail',
		'thinking_repetition_loop:repeated_block',
		'thinking_repetition_loop:repeated_tail',
	] {
		return code
	}
	if code.starts_with('tool_call_truncated:') && code.len > 20 && code.len <= 64 {
		suffix := code[20..]
		mut all_digits := true
		for i := 0; i < suffix.len; i++ {
			if suffix[i] < `0` || suffix[i] > `9` {
				all_digits = false
				break
			}
		}
		if all_digits {
			return code
		}
	}
	return 'stream_parser_error'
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

pub fn anthropic_effective_cache_ttl(ckpt_ttls []string) string {
	mut eff := ''
	for ttl in ckpt_ttls {
		eff = merge_cache_control_ttl(eff, ttl)
	}
	return eff
}

pub fn anthropic_cache_creation_json(cache_create_toks int, ckpt_ttls []string) string {
	if cache_create_toks <= 0 {
		return ''
	}
	eff := anthropic_effective_cache_ttl(ckpt_ttls)
	t5m := if eff == '1h' { 0 } else { cache_create_toks }
	t1h := if eff == '1h' { cache_create_toks } else { 0 }
	return ',"cache_creation":{"ephemeral_5m_input_tokens":${t5m},"ephemeral_1h_input_tokens":${t1h}}'
}

pub fn handle_anthropic_messages(mut ctx AnthropicCtx, req http.Request) http.Response {
	if req.method != .post {
		return anthropic_err_resp(.method_not_allowed, 'invalid_request_error', 'POST required on /v1/messages')
	}
	cfg := ctx.cfg_store.snapshot()
	raw_req_map := wire.decode_json_object(req.data) or {
		return anthropic_err_resp(.bad_request, 'invalid_request_error', 'Invalid JSON body')
	}
	mut req_map := infra.unpack_extra_body(raw_req_map)
	if ctx.prepare_server_tools_and_guards_fn != unsafe { nil } {
		ctx.prepare_server_tools_and_guards_fn(mut req_map, 'anthropic', '/v1/messages')
	}

	if !has_non_empty_anthropic_messages(req_map) {
		return anthropic_err_resp(.bad_request, 'invalid_request_error', 'messages must be a non-empty array')
	}
	mut msgs, media, ckpt_idxs, ckpt_ttls := parse_anthropic_messages_full_with_ttls_in(mut ctx.sig_state, ctx.sig_cfg, req_map) or {
		return anthropic_err_resp(.bad_request, 'invalid_request_error', err.msg())
	}
	if ctx.canonicalize_tools_fn == unsafe { nil }
		|| ctx.resolve_loop_decision_fn == unsafe { nil } {
		return anthropic_err_resp(.service_unavailable, 'api_error', 'Protocol callbacks are not wired')
	}
	mut tools := ctx.canonicalize_tools_fn(parse_anthropic_tools(req_map))
	allow_parallel_tools := apply_anthropic_tool_choice(req_map, mut tools, mut msgs) or {
		return anthropic_err_resp(.bad_request, 'invalid_request_error', err.msg())
	}
	out_sys_inst, out_rf_json, out_gbnf_src := parse_anthropic_output_config(ctx.cognition_ops, req_map) or {
		return anthropic_err_resp(.bad_request, 'invalid_request_error', err.msg())
	}
	if out_sys_inst.len > 0 {
		msgs << tokenizer.ChatMessage{
			role:    'system'
			content: out_sys_inst
		}
	}
	_, _, _, _ := infra.parse_loopcd_overrides(req_map) or {
		return anthropic_err_resp(.bad_request, 'invalid_request_error', err.msg())
	}
	stream := (req_map['stream'] or { json2.Any(false) }).bool()
	model_name := (req_map['model'] or { json2.Any(cfg.served_name) }).str()

	_ = infra.validate_max_tokens_fields(req_map) or {
		return anthropic_err_resp(.bad_request, 'invalid_request_error', err.msg())
	}
	mut params := infra.parse_sampler_params(req_map)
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
		params = contracts.normalize_sampler_params(params)
	}

	active_req_id := infra.resolve_request_id(ctx.req_id_state, req)
	mut fwd_extras := ctx.parse_request_budget_extras(req_map, map[int]f32{}, false, 0) or {
		return anthropic_err_resp(.bad_request, 'invalid_request_error', err.msg())
	}
	fwd_extras.request_id = active_req_id
	enable_think, preserve_think := pshared.resolve_endpoint_thinking_flags(req_map,
		cfg.default_enable_thinking, fwd_extras.reasoning_effort)
	tpl_effort := pshared.map_template_reasoning_effort(fwd_extras.reasoning_effort)
	def_tpl1 := if ctx.default_chat_template_fn != unsafe { nil } {
		ctx.default_chat_template_fn('')
	} else {
		''
	}
	prompt := tokenizer.render_chat_prompt_with_effort(msgs, tools, enable_think, preserve_think,
		def_tpl1, tpl_effort)
	_, ext_rf_json := infra.extract_template_json_validated(req_map) or {
		return anthropic_err_resp(.bad_request, 'invalid_request_error', err.msg())
	}
	response_format_json := if out_rf_json.len > 0 { out_rf_json } else { ext_rf_json }
	_, early_bad_rf := pshared.response_format_requires_json_schema(response_format_json)
	if early_bad_rf {
		return anthropic_err_resp(.unprocessable_entity, 'invalid_request_error',
			'Invalid response_format json_schema')
	}
	tools_json := pshared.anthropic_tools_to_template_json(tools)
	lb := if ctx.eval_loop_breaker_fn != unsafe { nil } {
		ctx.eval_loop_breaker_fn(msgs)
	} else {
		contracts.LoopBreakerDecision{}
	}
	if lb.action == 'hardstop' {
		req_id_lb := if ctx.next_req_id_fn != unsafe { nil } {
			ctx.next_req_id_fn('msg')
		} else {
			'msg_lb'
		}
		return infra.build_loop_hardstop_anthropic_resp(req_id_lb, (req_map['model'] or { json2.Any(cfg.served_name) }).str(), lb)
	}
	loop_dec := ctx.resolve_loop_decision_fn(cfg.loop_passes, cfg.loop_passes > 1, enable_think, 0, ?bool(none))

	if fwd_extras.grammar_src.len == 0 && out_gbnf_src.len > 0 {
		fwd_extras = pshared.with_grammar_src(&fwd_extras, out_gbnf_src)
	}
	if regex_any := req_map['regex'] {
		rx_str := regex_any.str()
		if rx_str.len > 0 {
			if ctx.cognition_ops.validate_regex_grammar == unsafe { nil } {
				return anthropic_err_resp(.service_unavailable, 'api_error', 'Regex grammar callback is not wired')
			}
			rx_res := ctx.cognition_ops.validate_regex_grammar(rx_str, contracts.GrammarLimits{})
			if !rx_res.ok {
				return infra.text_resp(.bad_request, 'application/json', rx_res.err.format_error_envelope())
			}
		}
	}
	if fwd_extras.grammar_src.len > 0 {
		if ctx.cognition_ops.validate_gbnf_src == unsafe { nil } {
			return anthropic_err_resp(.service_unavailable, 'api_error', 'GBNF grammar callback is not wired')
		}
		ctx.cognition_ops.validate_gbnf_src(fwd_extras.grammar_src) or {
			return anthropic_err_resp(.bad_request, 'invalid_request_error', 'Invalid GBNF grammar: ${err}')
		}
	}
	mut mm_ids := []u32{}
	mut mm_spans := []contracts.ImageEmbedSpan{}
	if media.len > 0 {
		if ctx.prepare_multimodal_tokens_fn == unsafe { nil } {
			return anthropic_err_resp(.service_unavailable, 'api_error', 'Multimodal handler unavailable')
		}
		mm_ids, mm_spans = ctx.prepare_multimodal_tokens_fn(prompt, media) or {
			return anthropic_err_resp(.bad_request, 'invalid_request_error', 'Multimodal input error: ${err}')
		}
	}
	ckpt_positions := if ctx.compute_anthropic_checkpoints_expanded_fn != unsafe { nil } {
		ctx.compute_anthropic_checkpoints_expanded_fn(msgs, tools, enable_think, tpl_effort, ckpt_idxs, media, mm_spans)
	} else {
		[]int{}
	}
	if ckpt_positions.len > 0 || media.len > 0 {
		fwd_extras = infra.RequestForwardExtras{
			...fwd_extras
			checkpoint_positions: ckpt_positions
			image_spans:          mm_spans
			override_prompt_ids:  mm_ids
		}
	}
	if ctx.run_scheduled_request_with_cache_fn == unsafe { nil } {
		return anthropic_err_resp(.service_unavailable, 'overloaded_error', 'Inference runner unavailable')
	}
	deltas, mut prompt_toks, mut comp_toks, _acc_pred, _rej_pred, finish_reason, esv_step, matched_stop, cached_prefix := ctx.run_scheduled_request_with_cache_fn(prompt,
		&params, loop_dec, false, tools_json, response_format_json, &fwd_extras)
	if finish_reason == 'overloaded' {
		return anthropic_err_resp(.service_unavailable, 'overloaded_error', 'Scheduler queue/batch capacity exceeded')
	}
	if finish_reason in ['error', 'fault', 'cancelled'] {
		return anthropic_err_resp(.internal_server_error, 'api_error', 'Generation failed: ${finish_reason}')
	}

	if ctx.next_hex_id_fn == unsafe { nil } {
		return anthropic_err_resp(.internal_server_error, 'api_error', 'ID generator unavailable')
	}
	msg_id := ctx.next_hex_id_fn('msg') or {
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
	stop_seq_json := if matched_stop.len > 0 { wire.jstr(matched_stop) } else { 'null' }

	cache_create_ext := anthropic_cache_creation_json(cache_create_toks, ckpt_ttls)
	cache_ttl_hdr := anthropic_effective_cache_ttl(ckpt_ttls)
	if stream {
		mut sb := strings.new_builder(2048)
		msg_start_evt := '{"type":"message_start","message":{"id":${wire.jstr(msg_id)},"type":"message","role":"assistant","content":[],"model":${wire.jstr(model_name)},"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":${prompt_toks},"cache_read_input_tokens":${cache_read_toks},"cache_creation_input_tokens":${cache_create_toks}${cache_create_ext},"output_tokens":0}}}'
		mut msg_started := false
		mut blk_idx := 0
		mut blk_type := ''
		mut tool_idx := 0
		mut think_acc := strings.new_builder(128)
		mut stream_text_acc := strings.new_builder(256)
		anth_tc_none_s := is_anthropic_tool_choice_none(req_map)
		mut anth_tc_strip := &pshared.ToolCallTagStripper{}
		for d in deltas {
			if d.error_code.len > 0 {
				safe_code := sanitize_anthropic_stream_error_code(d.error_code)
				eprintln('[anthropic] err=stream_delta_error path=/v1/messages code=${safe_code} msg_id=${msg_id}')
				if !msg_started {
					return anthropic_err_resp(.bad_gateway, 'api_error', 'Stream parser error: ${safe_code}')
				}
				if blk_type.len > 0 {
					if blk_type == 'thinking' {
						sig := anthropic_thinking_signature_for_model_in(mut ctx.sig_state, ctx.sig_cfg, msg_id, model_name, think_acc.str())
						think_acc.go_back_to(0)
						infra.sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${blk_idx},"delta":{"type":"signature_delta","signature":${wire.jstr(sig)}}}')
					}
					infra.sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${blk_idx}}')
				}
				infra.sse_named_event(mut sb, 'error', '{"type":"error","error":{"type":"api_error","message":${wire.jstr('Stream parser error: ${safe_code}')}}}')
				budget := if ctx.compute_budget_for_request_fn != unsafe { nil } {
					ctx.compute_budget_for_request_fn(prompt_toks, &params, enable_think)
				} else {
					infra.InfraRequestBudget{}
				}
				return infra.apply_request_id_header(infra.with_budget_headers(wire.with_step_header(infra.text_resp(.ok, 'text/event-stream', sb.str()), esv_step), budget), active_req_id)
			}
			if d.reasoning.len > 0 {
				if blk_type != 'thinking' {
					if !msg_started {
						infra.sse_named_event(mut sb, 'message_start', msg_start_evt)
						msg_started = true
					}
					if blk_type.len > 0 {
						infra.sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${blk_idx}}')
						blk_idx++
					}
					infra.sse_named_event(mut sb, 'content_block_start', '{"type":"content_block_start","index":${blk_idx},"content_block":{"type":"thinking","thinking":""}}')
					blk_type = 'thinking'
				}
				think_acc.write_string(d.reasoning)
				infra.sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${blk_idx},"delta":{"type":"thinking_delta","thinking":${wire.jstr(d.reasoning)}}}')
			}
			if d.content.len > 0 {
				emit_txt := if anth_tc_none_s {
					anth_tc_strip.feed_text(d.content)
				} else {
					d.content
				}
				if emit_txt.len > 0 {
					if blk_type != 'text' {
						if !msg_started {
							infra.sse_named_event(mut sb, 'message_start', msg_start_evt)
							msg_started = true
						}
						if blk_type.len > 0 {
							if blk_type == 'thinking' {
								sig_sec := anthropic_sig_secret(mut ctx.sig_state, ctx.sig_cfg) or {
									eprintln('[anthropic] WARN: thinking signature secret unavailable: ${err}')
									[]u8{}
								}
								sig := anthropic_thinking_signature_model(msg_id, model_name, think_acc.str(), sig_sec) or {
									eprintln('[anthropic] WARN: thinking signature generation failed: ${err}')
									''
								}
								think_acc.go_back_to(0)
								infra.sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${blk_idx},"delta":{"type":"signature_delta","signature":${wire.jstr(sig)}}}')
							}
							infra.sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${blk_idx}}')
							blk_idx++
						}
						infra.sse_named_event(mut sb, 'content_block_start', '{"type":"content_block_start","index":${blk_idx},"content_block":{"type":"text","text":""}}')
						blk_type = 'text'
					}
					stream_text_acc.write_string(emit_txt)
					infra.sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${blk_idx},"delta":{"type":"text_delta","text":${wire.jstr(emit_txt)}}}')
				}
			}
			if tc := d.tool_call {
				if anth_tc_none_s {
					continue
				}
				if !allow_parallel_tools && tool_idx >= 1 {
					continue
				}
				if !msg_started {
					infra.sse_named_event(mut sb, 'message_start', msg_start_evt)
					msg_started = true
				}
				if blk_type.len > 0 {
					if blk_type == 'thinking' {
						sig_sec := anthropic_sig_secret(mut ctx.sig_state, ctx.sig_cfg) or {
							eprintln('[anthropic] WARN: thinking signature secret unavailable: ${err}')
							[]u8{}
						}
						sig := anthropic_thinking_signature_model(msg_id, model_name, think_acc.str(), sig_sec) or {
							eprintln('[anthropic] WARN: thinking signature generation failed: ${err}')
							''
						}
						think_acc.go_back_to(0)
						infra.sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${blk_idx},"delta":{"type":"signature_delta","signature":${wire.jstr(sig)}}}')
					}
					infra.sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${blk_idx}}')
					blk_idx++
					blk_type = ''
				}
				args_json := ctx.tool_parser_hooks.normalize_tool_args_json(tc.args, infra.find_tool_schema_json(tools, tc.name)) or {
					eprintln('[anthropic] warn=${err.msg()}')
					'{}'
				}
				tu_id := 'toolu_${msg_id}_${tool_idx}'
				tool_idx++
				infra.sse_named_event(mut sb, 'content_block_start', '{"type":"content_block_start","index":${blk_idx},"content_block":{"type":"tool_use","id":${wire.jstr(tu_id)},"name":${wire.jstr(tc.name)},"input":{}}}')
				infra.sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${blk_idx},"delta":{"type":"input_json_delta","partial_json":${wire.jstr(args_json)}}}')
				infra.sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${blk_idx}}')
				blk_idx++
			}
		}
		if anth_tc_none_s {
			tail_txt := anth_tc_strip.flush_text()
			if tail_txt.len > 0 {
				if blk_type != 'text' {
					if !msg_started {
						infra.sse_named_event(mut sb, 'message_start', msg_start_evt)
						msg_started = true
					}
					if blk_type.len > 0 {
						if blk_type == 'thinking' {
							sig_sec := anthropic_sig_secret(mut ctx.sig_state, ctx.sig_cfg) or {
								eprintln('[anthropic] WARN: thinking signature secret unavailable: ${err}')
								[]u8{}
							}
							sig := anthropic_thinking_signature_model(msg_id, model_name, think_acc.str(), sig_sec) or {
								eprintln('[anthropic] WARN: thinking signature generation failed: ${err}')
								''
							}
							think_acc.go_back_to(0)
							infra.sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${blk_idx},"delta":{"type":"signature_delta","signature":${wire.jstr(sig)}}}')
						}
						infra.sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${blk_idx}}')
						blk_idx++
					}
					infra.sse_named_event(mut sb, 'content_block_start', '{"type":"content_block_start","index":${blk_idx},"content_block":{"type":"text","text":""}}')
					blk_type = 'text'
				}
				stream_text_acc.write_string(tail_txt)
				infra.sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${blk_idx},"delta":{"type":"text_delta","text":${wire.jstr(tail_txt)}}}')
			}
		}
		if blk_type.len > 0 {
			if blk_type == 'thinking' {
				sig_sec := anthropic_sig_secret(mut ctx.sig_state, ctx.sig_cfg) or {
					eprintln('[anthropic] WARN: thinking signature secret unavailable: ${err}')
					[]u8{}
				}
				sig := anthropic_thinking_signature_model(msg_id, model_name, think_acc.str(), sig_sec) or {
					eprintln('[anthropic] WARN: thinking signature generation failed: ${err}')
					''
				}
				think_acc.go_back_to(0)
				infra.sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${blk_idx},"delta":{"type":"signature_delta","signature":${wire.jstr(sig)}}}')
			}
			infra.sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${blk_idx}}')
		}
		if !msg_started {
			infra.sse_named_event(mut sb, 'message_start', msg_start_evt)
		}
		if response_format_json.trim_space().len > 0
			&& !validate_anthropic_structured_output(ctx.cognition_ops, ctx.validate_json_schema_output_fn, response_format_json, stream_text_acc.str(), ctx.vocab_strs) {
			eprintln('[anthropic] warn=json_schema_validation_failed msg_id=${msg_id}')
			infra.sse_named_event(mut sb, 'error', '{"type":"error","error":{"type":"invalid_request_error","message":"Structured output failed json_schema validation"}}')
			budget := if ctx.compute_budget_for_request_fn != unsafe { nil } {
				ctx.compute_budget_for_request_fn(prompt_toks, &params, enable_think)
			} else {
				infra.InfraRequestBudget{}
			}
			return infra.apply_request_id_header(infra.with_budget_headers(wire.with_step_header(infra.text_resp(.ok, 'text/event-stream', sb.str()), esv_step), budget), active_req_id)
		}
		stop_reason = finalize_anthropic_stop_reason(stop_reason, tool_idx)
		infra.sse_named_event(mut sb, 'message_delta', '{"type":"message_delta","delta":{"stop_reason":${wire.jstr(stop_reason)},"stop_sequence":${stop_seq_json}},"usage":{"output_tokens":${comp_toks}}}')
		infra.sse_named_event(mut sb, 'message_stop', '{"type":"message_stop"}')
		budget := if ctx.compute_budget_for_request_fn != unsafe { nil } {
			ctx.compute_budget_for_request_fn(prompt_toks, &params, enable_think)
		} else {
			infra.InfraRequestBudget{}
		}
		return infra.apply_request_id_header(infra.with_budget_headers(wire.with_step_header(infra.text_resp(.ok, 'text/event-stream', sb.str()), esv_step), budget), active_req_id)
	}

	mut reason_sb := strings.new_builder(256)
	mut text_sb := strings.new_builder(256)
	mut content_blocks := []string{}
	mut anth_parsed_tcs := []contracts.ParsedToolCall{}
	for d in deltas {
		if d.error_code.len > 0 {
			safe_code := sanitize_anthropic_stream_error_code(d.error_code)
			eprintln('[anthropic] err=stream_delta_error path=/v1/messages code=${safe_code} msg_id=${msg_id}')
			return anthropic_err_resp(.bad_gateway, 'api_error', 'Stream parser error: ${safe_code}')
		}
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
		anth_hist := pshared.extract_recent_tool_history(msgs)
		rep_tcs, rep_txt, any_rep := infra.finalize_tool_calls_with_repair_with_hooks(ctx.tool_parser_hooks, anth_parsed_tcs, anth_text,
			finish_reason, tools, anth_hist)
		if any_rep {
			anth_parsed_tcs = rep_tcs.clone()
			anth_text = rep_txt
		}
	}
	wd_anth_t, wd_anth_r, anth_wd_tcs := pshared.apply_nonstream_wire_dialect(ctx.cognition_ops, req_map, anth_text,
		anth_reason, anth_parsed_tcs.len == 0, is_anthropic_tool_choice_none(req_map), allow_parallel_tools) or {
		return anthropic_err_resp(.service_unavailable, 'api_error', err.msg())
	}
	anth_text = wd_anth_t
	anth_reason = wd_anth_r
	if anth_wd_tcs.len > 0 {
		anth_parsed_tcs << anth_wd_tcs
	}
	if !is_anthropic_tool_choice_none(req_map) && anth_parsed_tcs.len > 0
		&& stop_reason != 'tool_use' {
		stop_reason = 'tool_use'
	}
	if ctx.maybe_run_anthropic_server_tools_fn != unsafe { nil } {
		anth_text, anth_reason, stop_reason, prompt_toks, comp_toks = ctx.maybe_run_anthropic_server_tools_fn(msgs, tools, enable_think, &params, loop_dec, tools_json, response_format_json, msg_id, anth_text, anth_reason, mut anth_parsed_tcs, stop_reason, prompt_toks, comp_toks)
	}
	if is_anthropic_tool_choice_none(req_map) {
		anth_text = pshared.strip_tool_call_delimiters(anth_text)
	}
	if ctx.apply_output_security_guards_fn == unsafe { nil } {
		return anthropic_err_resp(.service_unavailable, 'api_error', 'Output security guard callback is not wired')
	}
	guarded_anth_text, anth_guard_ok := ctx.apply_output_security_guards_fn(req_map, '/v1/messages', prompt, anth_text, anth_parsed_tcs, stop_reason)
	anth_text = guarded_anth_text
	guarded_anth_reason, anth_reason_guard_ok := ctx.apply_output_security_guards_fn(req_map, '/v1/messages', prompt, anth_reason, []contracts.ParsedToolCall{}, stop_reason)
	anth_reason = guarded_anth_reason
	if anth_reason.len > 0 {
		sig_sec := anthropic_sig_secret(mut ctx.sig_state, ctx.sig_cfg) or {
			eprintln('[anthropic] WARN: thinking signature secret unavailable: ${err}')
			[]u8{}
		}
		sig := anthropic_thinking_signature_model(msg_id, model_name, anth_reason, sig_sec) or {
			eprintln('[anthropic] WARN: thinking signature generation failed: ${err}')
			''
		}
		content_blocks << '{"type":"thinking","thinking":${wire.jstr(anth_reason)},"signature":${wire.jstr(sig)}}'
	}
	if response_format_json.len > 0 && anth_text.trim_space().starts_with('{') {
		anth_text = contracts.repair_latex_json_escapes(anth_text)
	}
	if response_format_json.trim_space().len > 0
		&& !validate_anthropic_structured_output(ctx.cognition_ops, ctx.validate_json_schema_output_fn, response_format_json, anth_text, ctx.vocab_strs) {
		eprintln('[anthropic] warn=json_schema_validation_failed msg_id=${msg_id}')
		return anthropic_err_resp(.unprocessable_entity, 'invalid_request_error',
			'Structured output failed json_schema validation')
	}
	if anth_text.len > 0 || content_blocks.len == 0 {
		content_blocks << '{"type":"text","text":${wire.jstr(anth_text)}}'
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
		args_json := ctx.tool_parser_hooks.normalize_tool_args_json(tc.args, infra.find_tool_schema_json(tools, tc.name)) or {
			eprintln('[anthropic] warn=${err.msg()}')
			'{}'
		}
		content_blocks << '{"type":"tool_use","id":${wire.jstr('toolu_${msg_id}_${tool_idx}')},"name":${wire.jstr(tc.name)},"input":${args_json}}'
		tool_idx++
	}
	stop_reason = finalize_anthropic_stop_reason(stop_reason, tool_idx)
	if ctx.cognition_ops.audit_before_submit == unsafe { nil } {
		return anthropic_err_resp(.service_unavailable, 'api_error', 'Audit callback is not wired')
	}
	anth_audit := ctx.cognition_ops.audit_before_submit(anth_text, anth_parsed_tcs, false)
	anth_audit_ok := anth_audit.passed && anth_guard_ok && anth_reason_guard_ok
	// Fail closed only on unwired guard/audit callbacks (above); heuristic
	// audit_before_submit and wired guard findings return sanitized HTTP 200
	// with X-ESV-Audit-Passed: false so truncated code fences / finish_reason=length
	// never hard-fail with HTTP 503.
	body := '{"id":${wire.jstr(msg_id)},"type":"message","role":"assistant","content":[${content_blocks.join(',')}],"model":${wire.jstr(model_name)},"stop_reason":${wire.jstr(stop_reason)},"stop_sequence":${stop_seq_json},"usage":{"input_tokens":${prompt_toks},"cache_read_input_tokens":${cache_read_toks},"cache_creation_input_tokens":${cache_create_toks}${cache_create_ext},"output_tokens":${comp_toks}}}'
	budget := if ctx.compute_budget_for_request_fn != unsafe { nil } {
		ctx.compute_budget_for_request_fn(prompt_toks, &params, enable_think)
	} else {
		infra.InfraRequestBudget{}
	}
	mut anth_resp := infra.with_budget_headers(wire.with_step_header(wire.json_resp(.ok, body), esv_step), budget)
	if cache_ttl_hdr.len > 0 {
		infra.header_add_custom_logged(mut anth_resp.header, 'X-ESV-Cache-TTL', cache_ttl_hdr)
	}
	infra.header_add_custom_logged(mut anth_resp.header, 'X-ESV-Audit-Passed', if anth_audit_ok {
		'true'
	} else {
		'false'
	})
	return infra.apply_request_id_header(anth_resp, active_req_id)
}

pub fn stream_anthropic_messages_map(mut ctx AnthropicCtx, raw_map map[string]json2.Any, mut conn net.TcpConn) {
	mut req_map := infra.unpack_extra_body(raw_map)
	if ctx.prepare_server_tools_and_guards_fn != unsafe { nil } {
		ctx.prepare_server_tools_and_guards_fn(mut req_map, 'anthropic', '/v1/messages')
	}
	cfg := ctx.cfg_store.snapshot()

	if !has_non_empty_anthropic_messages(req_map) {
		infra.write_http_response_logged(mut conn, anthropic_err_resp(.bad_request, 'invalid_request_error', 'messages must be a non-empty array'), false, '/v1/messages')
		return
	}
	mut msgs, media, ckpt_idxs, ckpt_ttls := parse_anthropic_messages_full_with_ttls_in(mut ctx.sig_state, ctx.sig_cfg, req_map) or {
		infra.write_http_response_logged(mut conn, anthropic_err_resp(.bad_request, 'invalid_request_error', err.msg()), false, '/v1/messages')
		return
	}
	if ctx.canonicalize_tools_fn == unsafe { nil }
		|| ctx.resolve_loop_decision_fn == unsafe { nil } {
		infra.write_http_response_logged(mut conn, anthropic_err_resp(.service_unavailable, 'api_error', 'Protocol callbacks are not wired'), false, '/v1/messages')
		return
	}
	mut tools := ctx.canonicalize_tools_fn(parse_anthropic_tools(req_map))
	allow_parallel_tools := apply_anthropic_tool_choice(req_map, mut tools, mut msgs) or {
		infra.write_http_response_logged(mut conn, anthropic_err_resp(.bad_request, 'invalid_request_error', err.msg()), false, '/v1/messages')
		return
	}
	out_sys_inst, out_rf_json, out_gbnf_src := parse_anthropic_output_config(ctx.cognition_ops, req_map) or {
		infra.write_http_response_logged(mut conn, anthropic_err_resp(.bad_request, 'invalid_request_error', err.msg()), false, '/v1/messages')
		return
	}
	if out_sys_inst.len > 0 {
		msgs << tokenizer.ChatMessage{
			role:    'system'
			content: out_sys_inst
		}
	}
	_, _, _, _ := infra.parse_loopcd_overrides(req_map) or {
		infra.write_http_response_logged(mut conn, anthropic_err_resp(.bad_request, 'invalid_request_error', err.msg()), false, '/v1/messages')
		return
	}
	model_name := (req_map['model'] or { json2.Any(cfg.served_name) }).str()
	_ = infra.validate_max_tokens_fields(req_map) or {
		infra.write_http_response_logged(mut conn, anthropic_err_resp(.bad_request, 'invalid_request_error', err.msg()), false, '/v1/messages')
		return
	}
	mut params := infra.parse_sampler_params(req_map)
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
		params = contracts.normalize_sampler_params(params)
	}
	mut fwd_extras := ctx.parse_request_budget_extras(req_map, map[int]f32{}, false, 0) or {
		infra.write_http_response_logged(mut conn, anthropic_err_resp(.bad_request, 'invalid_request_error', err.msg()), false, '/v1/messages')
		return
	}
	enable_think, preserve_think := pshared.resolve_endpoint_thinking_flags(req_map,
		cfg.default_enable_thinking, fwd_extras.reasoning_effort)
	tpl_effort := pshared.map_template_reasoning_effort(fwd_extras.reasoning_effort)
	def_tpl2 := if ctx.default_chat_template_fn != unsafe { nil } {
		ctx.default_chat_template_fn('')
	} else {
		''
	}
	prompt := tokenizer.render_chat_prompt_with_effort(msgs, tools, enable_think, preserve_think,
		def_tpl2, tpl_effort)
	_, ext_rf_json := infra.extract_template_json_validated(req_map) or {
		infra.write_http_response_logged(mut conn, anthropic_err_resp(.bad_request, 'invalid_request_error', err.msg()), false, '/v1/messages')
		return
	}
	response_format_json := if out_rf_json.len > 0 { out_rf_json } else { ext_rf_json }
	req_schema, early_bad_rf := pshared.response_format_requires_json_schema(response_format_json)
	if early_bad_rf {
		infra.write_http_response_logged(mut conn, anthropic_err_resp(.unprocessable_entity, 'invalid_request_error',
			'Invalid response_format json_schema'), false, '/v1/messages')
		return
	}
	tools_json := pshared.anthropic_tools_to_template_json(tools)
	loop_dec := ctx.resolve_loop_decision_fn(cfg.loop_passes, cfg.loop_passes > 1, enable_think, 0, ?bool(none))

	if ctx.next_hex_id_fn == unsafe { nil } {
		infra.write_http_response_logged(mut conn, anthropic_err_resp(.internal_server_error, 'api_error', 'ID generator unavailable'), false, '/v1/messages')
		return
	}
	msg_id := ctx.next_hex_id_fn('msg') or {
		infra.write_http_response_logged(mut conn, anthropic_err_resp(.internal_server_error, 'api_error', 'ID generation failed'), false, '/v1/messages')
		return
	}
	mut emit := &infra.SseEmitState{}
	mut conn_ptr := &conn
	defer {
		infra.finalize_sse_stream(mut conn, mut emit)
	}

	conn_req_id, _ := infra.get_conn_request_context(ctx.req_id_state, conn.handle)
	fwd_extras.request_id = if conn_req_id.len > 0 { conn_req_id } else { msg_id }
	if fwd_extras.grammar_src.len == 0 && out_gbnf_src.len > 0 {
		fwd_extras = pshared.with_grammar_src(&fwd_extras, out_gbnf_src)
	}
	if fwd_extras.grammar_src.len > 0 {
		if ctx.cognition_ops.validate_gbnf_src == unsafe { nil } {
			infra.write_http_response_logged(mut conn, anthropic_err_resp(.service_unavailable, 'api_error', 'GBNF grammar callback is not wired'), false, '/v1/messages')
			return
		}
		ctx.cognition_ops.validate_gbnf_src(fwd_extras.grammar_src) or {
			infra.write_http_response_logged(mut conn, anthropic_err_resp(.bad_request, 'invalid_request_error', 'Invalid GBNF grammar: ${err}'), false, '/v1/messages')
			return
		}
	}
	mut mm_ids := []u32{}
	mut mm_spans := []contracts.ImageEmbedSpan{}
	if media.len > 0 {
		if ctx.prepare_multimodal_tokens_fn == unsafe { nil } {
			infra.write_http_response_logged(mut conn, anthropic_err_resp(.service_unavailable, 'api_error', 'Multimodal handler unavailable'), false, '/v1/messages')
			return
		}
		mm_ids, mm_spans = ctx.prepare_multimodal_tokens_fn(prompt, media) or {
			infra.write_http_response_logged(mut conn, anthropic_err_resp(.bad_request, 'invalid_request_error', 'Multimodal input error: ${err}'), false, '/v1/messages')
			return
		}
	}
	ckpt_positions := if ctx.compute_anthropic_checkpoints_expanded_fn != unsafe { nil } {
		ctx.compute_anthropic_checkpoints_expanded_fn(msgs, tools, enable_think, tpl_effort, ckpt_idxs, media, mm_spans)
	} else {
		[]int{}
	}
	if ckpt_positions.len > 0 || media.len > 0 {
		fwd_extras = infra.RequestForwardExtras{
			...fwd_extras
			checkpoint_positions: ckpt_positions
			image_spans:          mm_spans
			override_prompt_ids:  mm_ids
		}
	}
	pre_ids := if mm_ids.len > 0 {
		mm_ids
	} else if ctx.encode_prompt_fn != unsafe { nil } {
		ctx.encode_prompt_fn(prompt)
	} else {
		[]u32{}
	}
	est_cached_prefix := if ctx.match_radix_prefix_tokens_multimodal_fn != unsafe { nil } {
		ctx.match_radix_prefix_tokens_multimodal_fn(pre_ids, mm_spans)
	} else {
		0
	}
	has_ckpts := ckpt_positions.len > 0

	req_id_state := ctx.req_id_state
	on_start := fn [req_id_state, mut emit, mut conn_ptr, msg_id, model_name, est_cached_prefix, has_ckpts, ckpt_ttls] (prompt_toks int) bool {
		if !emit.headers_sent {
			infra.write_sse_headers(req_id_state, mut conn_ptr) or {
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
		infra.sse_named_event(mut sb, 'message_start', '{"type":"message_start","message":{"id":${wire.jstr(msg_id)},"type":"message","role":"assistant","content":[],"model":${wire.jstr(model_name)},"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":${prompt_toks},"cache_read_input_tokens":${est_cached_prefix},"cache_creation_input_tokens":${cache_create}${cache_create_ext},"output_tokens":0}}}')
		infra.write_sse_chunk(req_id_state, mut conn_ptr, sb.str()) or {
			emit.write_ok = false
			return false
		}
		return true
	}
	anth_tc_none := is_anthropic_tool_choice_none(req_map)
	wire_dialect_len := (req_map['wire_dialect'] or { json2.Any('') }).str().len
	capture_fallback_content := !anth_tc_none && (tools.len > 0 || wire_dialect_len > 0)
	mut srv_buf := &infra.StreamServerToolBuf{}
	srv_tools_on := cfg.server_tools_enabled
	mut tc_st := &AnthropicToolStreamState{}
	mut stream_content := &infra.StreamFallbackCapture{}
	hooks := ctx.tool_parser_hooks
	mut schema_capture := &infra.StreamFallbackCapture{}
	mut sig_state_ptr := ctx.sig_state
	sig_cfg := ctx.sig_cfg
	on_delta := fn [req_id_state, hooks, mut emit, mut conn_ptr, mut srv_buf, mut tc_st, mut stream_content, mut schema_capture, mut sig_state_ptr, sig_cfg, req_schema, srv_tools_on, msg_id, model_name, allow_parallel_tools, anth_tc_none, tools, capture_fallback_content] (d contracts.StreamDelta) bool {
		if req_schema && !anth_tc_none && d.content.len > 0 {
			schema_capture.append(d.content)
		}
		ok := emit_anthropic_stream_delta_with_sig(hooks, d, mut emit, mut conn_ptr, mut srv_buf, mut tc_st,
			mut stream_content, srv_tools_on, msg_id, model_name, allow_parallel_tools,
			anth_tc_none, tools, capture_fallback_content, mut sig_state_ptr, sig_cfg, req_id_state)
		if req_schema && anth_tc_none && tc_st.last_emitted_text.len > 0 {
			schema_capture.append(tc_st.last_emitted_text)
		}
		return ok
	}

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
		infra.write_sse_chunk(req_id_state, mut conn_ptr, 'event: ping\ndata: {"type":"ping"}\n\n') or {
			emit.write_ok = false
			return false
		}
		return true
	}
	if ctx.stream_scheduled_request_with_cache_fn == unsafe { nil } {
		infra.write_http_response_logged(mut conn, anthropic_err_resp(.service_unavailable, 'overloaded_error', 'Inference runner unavailable'), false, '/v1/messages')
		return
	}
	_, mut comp_toks, _, _, finish_reason, _, matched_stop, _ := ctx.stream_scheduled_request_with_cache_fn(prompt, &params,
		loop_dec, false, tools_json, response_format_json, &fwd_extras, on_start, on_delta)
	if !emit.write_ok {
		return
	}
	if finish_reason == 'overloaded' {
		if !emit.headers_sent {
			infra.write_http_response_logged(mut conn, anthropic_err_resp(.service_unavailable, 'overloaded_error', 'Scheduler queue/batch capacity exceeded'), false, '/v1/messages')
		} else {
			if !infra.write_sse_chunk_logged(mut conn, 'event: error\ndata: {"type":"error","error":{"type":"overloaded_error","message":"Scheduler queue/batch capacity exceeded"}}\n\n', '/v1/messages') {
				emit.write_ok = false
			}
			infra.finalize_sse_stream(mut conn, mut emit)
		}
		return
	}
	if finish_reason in ['error', 'fault', 'cancelled'] {
		if !emit.headers_sent {
			infra.write_http_response_logged(mut conn, anthropic_err_resp(.internal_server_error, 'api_error', 'Generation failed: ${finish_reason}'), false, '/v1/messages')
		} else {
			if !infra.write_sse_chunk_logged(mut conn, 'event: error\ndata: {"type":"error","error":{"type":"api_error","message":${wire.jstr('Generation failed: ${finish_reason}')}}}\n\n', '/v1/messages') {
				emit.write_ok = false
			}
			infra.finalize_sse_stream(mut conn, mut emit)
		}
		return
	}
	if !emit.write_ok {
		return
	}
	if !emit.headers_sent {
		infra.write_sse_headers(ctx.req_id_state, mut conn) or {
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
	if srv_buf.tcs.len > 0 && emit.tool_idx == 0 && ctx.stream_anthropic_server_tool_followup_fn != unsafe { nil } {
		stop_reason, comp_toks = ctx.stream_anthropic_server_tool_followup_fn(mut conn, mut emit, msg_id, msgs, tools, enable_think, &params, loop_dec, tools_json, response_format_json, srv_buf.tcs, comp_toks)
	}
	stop_seq_json := if matched_stop.len > 0 { wire.jstr(matched_stop) } else { 'null' }
	mut sb := strings.new_builder(512)
	if tc_st.tc_live {
		schema := infra.find_tool_schema_json(tools, tc_st.tc_name)
		close_frag := infra.closing_tool_args_fragment_with_hooks(hooks, &tc_st.tc_arg_st, schema)
		tc_st.tc_arg_st.reset()
		infra.sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"input_json_delta","partial_json":${wire.jstr(close_frag)}}}')
		infra.sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
		emit.blk_idx++
		emit.blk_type = ''
		emit.tool_idx++
		tc_st.tc_live = false
	} else if capture_fallback_content && emit.tool_idx == 0 && stream_content.len() > 0 {
		mut rec_tcs := []contracts.ParsedToolCall{}
		if stream_content.truncated {
			_ = stream_content.take()
		} else if ctx.collect_stream_fallback_tool_calls_fn != unsafe { nil } {
			raw_fb := stream_content.take()
			rec_tcs = ctx.collect_stream_fallback_tool_calls_fn(raw_fb, tools, finish_reason, msgs, req_map, anth_tc_none, allow_parallel_tools, msg_id, '/v1/messages')
		}
		for tc in rec_tcs {
			if !allow_parallel_tools && emit.tool_idx >= 1 {
				break
			}
			if emit.blk_type.len > 0 {
				if emit.blk_type == 'thinking' {
					sig := anthropic_thinking_signature_for_model_in(mut ctx.sig_state, ctx.sig_cfg, msg_id, model_name, emit.text_sb.str())
					emit.text_sb.go_back_to(0)
					infra.sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"signature_delta","signature":${wire.jstr(sig)}}}')
				}
				infra.sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
				emit.blk_idx++
				emit.blk_type = ''
			}
			args_json := hooks.normalize_tool_args_json(tc.args, infra.find_tool_schema_json(tools, tc.name)) or {
				eprintln('[anthropic] warn=${err.msg()}')
				'{}'
			}
			tu_id := 'toolu_${msg_id}_${emit.tool_idx}'
			emit.tool_idx++
			infra.sse_named_event(mut sb, 'content_block_start', '{"type":"content_block_start","index":${emit.blk_idx},"content_block":{"type":"tool_use","id":${wire.jstr(tu_id)},"name":${wire.jstr(tc.name)},"input":{}}}')
			infra.sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"input_json_delta","partial_json":${wire.jstr(args_json)}}}')
			infra.sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
			emit.blk_idx++
		}
	}
	if anth_tc_none && tc_st.tc_strip != unsafe { nil } {
		tail_txt := tc_st.tc_strip.flush_text()
		if tail_txt.len > 0 {
			if emit.blk_type != 'text' {
				if emit.blk_type.len > 0 {
					if emit.blk_type == 'thinking' {
						sig := anthropic_thinking_signature_for_model_in(mut ctx.sig_state, ctx.sig_cfg, msg_id, model_name, emit.text_sb.str())
						emit.text_sb.go_back_to(0)
						infra.sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"signature_delta","signature":${wire.jstr(sig)}}}')
					}
					infra.sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
					emit.blk_idx++
				}
				infra.sse_named_event(mut sb, 'content_block_start', '{"type":"content_block_start","index":${emit.blk_idx},"content_block":{"type":"text","text":""}}')
				emit.blk_type = 'text'
			}
			if req_schema {
				schema_capture.append(tail_txt)
			}
			infra.sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"text_delta","text":${wire.jstr(tail_txt)}}}')
		}
	}
	stop_reason = finalize_anthropic_stop_reason(stop_reason, emit.tool_idx)
	if emit.blk_type.len > 0 {
		if emit.blk_type == 'thinking' {
			sig := anthropic_thinking_signature_for_model_in(mut ctx.sig_state, ctx.sig_cfg, msg_id, model_name, emit.text_sb.str())
			emit.text_sb.go_back_to(0)
			infra.sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"signature_delta","signature":${wire.jstr(sig)}}}')
		}
		infra.sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
	}
	if req_schema
		&& !validate_anthropic_structured_output(ctx.cognition_ops, ctx.validate_json_schema_output_fn, response_format_json, schema_capture.take(), ctx.vocab_strs) {
		eprintln('[anthropic] warn=json_schema_validation_failed msg_id=${msg_id}')
		infra.sse_named_event(mut sb, 'error', '{"type":"error","error":{"type":"invalid_request_error","message":"Structured output failed json_schema validation"}}')
		if !infra.write_sse_chunk_logged(mut conn, sb.str(), '/v1/messages') {
			emit.write_ok = false
			return
		}
		infra.finalize_sse_stream(mut conn, mut emit)
		return
	}
	infra.sse_named_event(mut sb, 'message_delta', '{"type":"message_delta","delta":{"stop_reason":${wire.jstr(stop_reason)},"stop_sequence":${stop_seq_json}},"usage":{"output_tokens":${comp_toks}}}')
	infra.sse_named_event(mut sb, 'message_stop', '{"type":"message_stop"}')
	if !infra.write_sse_chunk_logged(mut conn, sb.str(), '/v1/messages') {
		emit.write_ok = false
		return
	}
	infra.finalize_sse_stream(mut conn, mut emit)
}

@[heap]
pub struct AnthropicToolStreamState {
pub mut:
	tc_live            bool
	tc_name            string
	tc_closed_by_delta bool
	tc_closed_name     string
	tc_arg_st          infra.StreamedToolArgState
	tc_strip           &pshared.ToolCallTagStripper = unsafe { nil }
	last_emitted_text  string
}

pub fn emit_anthropic_stream_delta_with_sig(hooks infra.ToolParserHooks, d contracts.StreamDelta, mut emit infra.SseEmitState, mut conn net.TcpConn, mut srv_buf infra.StreamServerToolBuf, mut st AnthropicToolStreamState, mut stream_content infra.StreamFallbackCapture, srv_tools_on bool, msg_id string, model_name string, allow_parallel_tools bool, anth_tc_none bool, tools []tokenizer.ChatTool, capture_fallback_content bool, mut sig_state security.AnthropicSigSecretState, sig_cfg AnthropicSigConfig, req_id_state &infra.RequestIdStateBox) bool {
	st.last_emitted_text = ''
	if !emit.write_ok {
		return false
	}
	emit.out_sb.go_back_to(0)
	if d.error_code.len > 0 {
		safe_code := sanitize_anthropic_stream_error_code(d.error_code)
		eprintln('[anthropic] err=stream_delta_error path=/v1/messages code=${safe_code} msg_id=${msg_id}')
		if !emit.headers_sent {
			infra.write_http_response(req_id_state, mut conn, anthropic_err_resp(.bad_gateway, 'api_error', 'Stream parser error: ${safe_code}'), false) or {
				eprintln('[anthropic] warn=write_stream_error_resp_failed msg_id=${msg_id}')
			}
			emit.headers_sent = true
		} else {
			if emit.blk_type.len > 0 {
				if emit.blk_type == 'thinking' {
					sig := anthropic_thinking_signature_for_model_in(mut sig_state, sig_cfg, msg_id, model_name, emit.text_sb.str())
					emit.text_sb.go_back_to(0)
					infra.sse_named_event(mut emit.out_sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"signature_delta","signature":${wire.jstr(sig)}}}')
				}
				infra.sse_named_event(mut emit.out_sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
				emit.blk_type = ''
			}
			infra.sse_named_event(mut emit.out_sb, 'error', '{"type":"error","error":{"type":"api_error","message":${wire.jstr('Stream parser error: ${safe_code}')}}}')
			infra.write_sse_chunk_sb(req_id_state, mut conn, mut emit.out_sb) or {
				emit.write_ok = false
			}
			infra.finalize_sse_stream(mut conn, mut emit)
		}
		emit.write_ok = false
		return false
	}
	if d.reasoning.len > 0 {
		if emit.blk_type != 'thinking' {
			if emit.blk_type.len > 0 {
				infra.sse_named_event(mut emit.out_sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
				emit.blk_idx++
			}
			infra.sse_named_event(mut emit.out_sb, 'content_block_start', '{"type":"content_block_start","index":${emit.blk_idx},"content_block":{"type":"thinking","thinking":""}}')
			emit.blk_type = 'thinking'
		}
		emit.text_sb.write_string(d.reasoning)
		emit.out_sb.write_string('event: content_block_delta\ndata: {"type":"content_block_delta","index":')
		emit.out_sb.write_string(emit.blk_idx.str())
		emit.out_sb.write_string(',"delta":{"type":"thinking_delta","thinking":')
		infra.write_json_escaped(mut emit.out_sb, d.reasoning)
		emit.out_sb.write_string('}}\n\n')
	}
	if d.content.len > 0 {
		if capture_fallback_content && !anth_tc_none {
			stream_content.append(d.content)
		}
		mut emit_txt := d.content
		if anth_tc_none {
			if st.tc_strip == unsafe { nil } {
				st.tc_strip = &pshared.ToolCallTagStripper{}
			}
			emit_txt = st.tc_strip.feed_text(d.content)
		}
		if emit_txt.len > 0 {
			st.last_emitted_text = emit_txt
			if emit.blk_type != 'text' {
				if emit.blk_type.len > 0 {
					if emit.blk_type == 'thinking' {
						sig := anthropic_thinking_signature_for_model_in(mut sig_state, sig_cfg, msg_id, model_name, emit.text_sb.str())
						emit.text_sb.go_back_to(0)
						infra.sse_named_event(mut emit.out_sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"signature_delta","signature":${wire.jstr(sig)}}}')
					}
					infra.sse_named_event(mut emit.out_sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
					emit.blk_idx++
				}
				infra.sse_named_event(mut emit.out_sb, 'content_block_start', '{"type":"content_block_start","index":${emit.blk_idx},"content_block":{"type":"text","text":""}}')
				emit.blk_type = 'text'
			}
			emit.out_sb.write_string('event: content_block_delta\ndata: {"type":"content_block_delta","index":')
			emit.out_sb.write_string(emit.blk_idx.str())
			emit.out_sb.write_string(',"delta":{"type":"text_delta","text":')
			infra.write_json_escaped(mut emit.out_sb, emit_txt)
			emit.out_sb.write_string('}}\n\n')
		}
	}
	if td := d.tool_call_delta {
		if !(srv_tools_on && security.is_server_tool(td.name)) && !anth_tc_none && (allow_parallel_tools || emit.tool_idx < 1) {
			if td.is_start {
				if st.tc_live {
					schema := infra.find_tool_schema_json(tools, st.tc_name)
					close_frag := infra.closing_tool_args_fragment_with_hooks(hooks, &st.tc_arg_st, schema)
					st.tc_arg_st.reset()
					infra.sse_named_event(mut emit.out_sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"input_json_delta","partial_json":${wire.jstr(close_frag)}}}')
					infra.sse_named_event(mut emit.out_sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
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
							sig := anthropic_thinking_signature_for_model_in(mut sig_state, sig_cfg, msg_id, model_name, emit.text_sb.str())
							emit.text_sb.go_back_to(0)
							infra.sse_named_event(mut emit.out_sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"signature_delta","signature":${wire.jstr(sig)}}}')
						}
						infra.sse_named_event(mut emit.out_sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
						emit.blk_idx++
					}
					tu_id := 'toolu_${msg_id}_${emit.tool_idx}'
					emit.blk_type = 'tool_use'
					st.tc_arg_st.reset()
					st.tc_live = true
					st.tc_name = td.name
					st.tc_closed_by_delta = false
					st.tc_closed_name = ''
					infra.sse_named_event(mut emit.out_sb, 'content_block_start', '{"type":"content_block_start","index":${emit.blk_idx},"content_block":{"type":"tool_use","id":${wire.jstr(tu_id)},"name":${wire.jstr(td.name)},"input":{}}}')
					infra.sse_named_event(mut emit.out_sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"input_json_delta","partial_json":"{"}}')
				}
			}
			if st.tc_live && td.arg_key.len > 0 {
				is_new_key := td.arg_key != st.tc_arg_st.cur_key && td.arg_key !in st.tc_arg_st.seen_keys
				active_key := if st.tc_arg_st.cur_key.len > 0 && !st.tc_arg_st.ignore_cur && st.tc_arg_st.cur_key !in st.tc_arg_st.seen_keys {
					1
				} else {
					0
				}
				limit_hit := is_new_key && (st.tc_arg_st.seen_keys.len + active_key >= 512)
				if !limit_hit {
					schema := infra.find_tool_schema_json(tools, st.tc_name)
					frag := infra.advance_streamed_tool_arg_with_hooks(hooks, mut st.tc_arg_st, &td, schema)
					if frag.len > 0 {
						infra.sse_named_event(mut emit.out_sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"input_json_delta","partial_json":${wire.jstr(frag)}}}')
					}
				} else {
					infra.sse_named_event(mut emit.out_sb, 'error', '{"type":"error","error":{"type":"invalid_request_error","message":"Tool call argument key limit exceeded (max 512)"}}')
					infra.write_sse_chunk_sb(req_id_state, mut conn, mut emit.out_sb) or {
						eprintln('[anthropic] warn=write_tool_key_limit_error_failed msg_id=${msg_id}')
					}
					emit.write_ok = false
					return false
				}
			}
			if td.is_end && st.tc_live {
				schema := infra.find_tool_schema_json(tools, st.tc_name)
				close_frag := infra.closing_tool_args_fragment_with_hooks(hooks, &st.tc_arg_st, schema)
				st.tc_arg_st.reset()
				infra.sse_named_event(mut emit.out_sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"input_json_delta","partial_json":${wire.jstr(close_frag)}}}')
				infra.sse_named_event(mut emit.out_sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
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
		if srv_tools_on && security.is_server_tool(tc.name) {
			if srv_buf.tcs.len < 64 {
				srv_buf.tcs << tc
			}
			if emit.out_sb.len > 0 {
				infra.write_sse_chunk_sb(req_id_state, mut conn, mut emit.out_sb) or {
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
				infra.write_sse_chunk_sb(req_id_state, mut conn, mut emit.out_sb) or {
					emit.write_ok = false
					return false
				}
			}
			return true
		}
		if st.tc_live {
			schema := infra.find_tool_schema_json(tools, st.tc_name)
			close_frag := infra.closing_tool_args_fragment_with_hooks(hooks, &st.tc_arg_st, schema)
			st.tc_arg_st.reset()
			infra.sse_named_event(mut emit.out_sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"input_json_delta","partial_json":${wire.jstr(close_frag)}}}')
			infra.sse_named_event(mut emit.out_sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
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
					sig := anthropic_thinking_signature_for_model_in(mut sig_state, sig_cfg, msg_id, model_name, emit.text_sb.str())
					emit.text_sb.go_back_to(0)
					infra.sse_named_event(mut emit.out_sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"signature_delta","signature":${wire.jstr(sig)}}}')
				}
				infra.sse_named_event(mut emit.out_sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
				emit.blk_idx++
				emit.blk_type = ''
			}
			rep := hooks.repair_tool_call(tc, tools, []string{}) or {
				eprintln('[anthropic] warn=${err.msg()}')
				infra.ToolCallRepairResult{
					name:     tc.name
					args:     tc.args.clone()
					repaired: false
				}
			}
			args_json := hooks.normalize_tool_args_json(rep.args, infra.find_tool_schema_json(tools, rep.name)) or {
				eprintln('[anthropic] warn=${err.msg()}')
				'{}'
			}
			tu_id := 'toolu_${msg_id}_${emit.tool_idx}'
			emit.tool_idx++
			infra.sse_named_event(mut emit.out_sb, 'content_block_start', '{"type":"content_block_start","index":${emit.blk_idx},"content_block":{"type":"tool_use","id":${wire.jstr(tu_id)},"name":${wire.jstr(rep.name)},"input":{}}}')
			infra.sse_named_event(mut emit.out_sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"input_json_delta","partial_json":${wire.jstr(args_json)}}}')
			infra.sse_named_event(mut emit.out_sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
			emit.blk_idx++
		}
	}
	if emit.out_sb.len > 0 {
		infra.write_sse_chunk_sb(req_id_state, mut conn, mut emit.out_sb) or {
			emit.write_ok = false
			return false
		}
	}
	return true
}
