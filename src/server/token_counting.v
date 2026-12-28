module server

import cognition
import multimodal
import net.http
import strings
import time
import tokenizer

fn (h &Handler) estimate_media_tokens(media []MediaAttachment) int {
	if media.len == 0 {
		return 0
	}
	vcfg := if h.opts.model != unsafe { nil } && h.opts.model.vision_enc != unsafe { nil } {
		h.opts.model.vision_enc.vcfg
	} else {
		multimodal.VisionModelConfig{}
	}
	mut total := 0
	for att in media {
		if att.kind == 'video' && att.frame_urls.len > 0 {
			num_pairs := (att.frame_urls.len + 1) / 2
			first_est := multimodal.estimate_image_tokens_from_url(att.frame_urls[0], vcfg) or { 256 }
			total += num_pairs * (first_est + 6)
			continue
		}
		if att.url.len == 0 {
			continue
		}
		if est := multimodal.estimate_image_tokens_from_url(att.url, vcfg) {
			total += est + 2
		} else {
			total += 256
		}
	}
	return total
}

fn (mut h Handler) encode_prompt_tokens(prompt string) []u32 {
	return h.encode_prompt(prompt)
}

fn (mut h Handler) handle_responses_input_tokens(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /v1/responses/input_tokens', 'method_not_allowed')
	}
	m := decode_json_object(req.data) or {
		return responses_err(.bad_request, 'Invalid JSON body', 'invalid_request_error', '', 'invalid_json')
	}

	prep := h.prepare_responses_prompt_for_req(req, m, none, true) or {
		return responses_err_from('${err}', 'input')
	}
	toks := h.encode_prompt_tokens(prep.prompt)
	total_toks := toks.len + h.estimate_media_tokens(prep.media)
	budget := h.compute_budget_for_request(total_toks, &prep.params, prep.enable_think, &prep.fwd_extras)
	return with_budget_headers(json_resp(.ok, '{"object":"response.input_tokens","input_tokens":${total_toks}}'), budget)
}

fn (mut h Handler) handle_anthropic_count_tokens(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /v1/messages/count_tokens', 'method_not_allowed')
	}
	mut req_map := decode_json_object(req.data) or {
		return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	h.prepare_server_tools_and_guards(mut req_map, 'anthropic', '')

	cfg := h.cfg_store.snapshot()
	msgs, media, _ := parse_anthropic_messages_full_validated(req_map) or {
		return err_resp(.bad_request, err.msg(), 'invalid_multimodal_role')
	}
	if msgs.len == 0 {
		return err_resp(.bad_request, 'messages must be a non-empty array', 'invalid_request_error')
	}
	tools := cognition.canonicalize_tools(parse_anthropic_tools(req_map))
	fwd_extras := parse_request_budget_extras(req_map, map[int]f32{}, false, 0) or {
		return err_resp(.bad_request, err.msg(), 'invalid_request_error')
	}
	enable_think, preserve_think := resolve_endpoint_thinking_flags(req_map,
		cfg.default_enable_thinking, fwd_extras.reasoning_effort)
	tpl_effort := map_template_reasoning_effort(fwd_extras.reasoning_effort)
	prompt := tokenizer.render_chat_prompt_with_effort(msgs, tools, enable_think, preserve_think,
		h.default_chat_template(''), tpl_effort)
	toks := h.encode_prompt_tokens(prompt)
	total_toks := toks.len + h.estimate_media_tokens(media)
	params := parse_sampler_params(req_map)
	budget := h.compute_budget_for_request(total_toks, &params, enable_think, &fwd_extras)
	return with_budget_headers(json_resp(.ok, '{"input_tokens":${total_toks}}'), budget)
}

fn format_messages_for_compaction(msgs []tokenizer.ChatMessage) string {
	mut sb := strings.new_builder(512)
	for msg in msgs {
		sb.write_string('[')
		sb.write_string(msg.role)
		sb.write_string(']: ')
		if msg.content.len > 0 {
			sb.write_string(msg.content)
		}
		for tc in msg.tool_calls {
			if msg.content.len > 0 {
				sb.write_string(' ')
			}
			sb.write_string('(tool_call ${tc.name}(${tc.arguments}))')
		}
		sb.write_string('\n')
	}
	return sb.str().trim_space()
}

fn (mut h Handler) handle_responses_compact(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /v1/responses/compact', 'method_not_allowed')
	}
	m := decode_json_object(req.data) or {
		return responses_err(.bad_request, 'Invalid JSON body', 'invalid_request_error', '', 'invalid_json')
	}

	prep := h.prepare_responses_prompt_for_req(req, m, none, true) or {
		return responses_err_from('${err}', 'input')
	}
	transcript := format_messages_for_compaction(prep.msgs)
	compact_msgs := [
		tokenizer.ChatMessage{
			role:    'system'
			content: 'Summarize the following conversation concisely, preserving key facts, decisions, tool outputs, and user intent.'
		},
		tokenizer.ChatMessage{
			role:    'user'
			content: transcript
		},
	]
	compact_prompt := tokenizer.render_chat_prompt(compact_msgs, []tokenizer.ChatTool{}, false, false, h.default_chat_template(''))
	params := cognition.normalize_sampler_params(cognition.SamplerParams{
		temperature: 0.0
		top_p:       1.0
		max_tokens:  1024
	})
	loop_dec := cognition.LoopDecision{
		enable_thinking: false
		passes:          1
	}
	compact_req_id := resolve_request_id(req)
	deltas, prompt_toks, comp_toks, _, _, finish_reason, esv_step := h.run_scheduled_request_opts(compact_prompt,
		&params, loop_dec, false, '', '', &RequestForwardExtras{
			request_id: compact_req_id
		})
	if finish_reason == 'overloaded' {
		return err_resp(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded')
	}

	mut sum_sb := strings.new_builder(256)
	for d in deltas {
		if d.content.len > 0 {
			sum_sb.write_string(d.content)
		}
	}
	mut summary := sum_sb.str().trim_space()
	if summary.len == 0 {
		// Deterministic UTF-8 rune-safe fallback if model/hook produced empty content.
		if transcript.len > 1024 {
			runes := transcript.runes()
			mut out_sb := strings.new_builder(1024)
			for r in runes {
				rs := r.str()
				if out_sb.len + rs.len > 1024 {
					break
				}
				out_sb.write_string(rs)
			}
			summary = out_sb.str()
		} else {
			summary = transcript
		}
	}

	encrypted := sign_compaction_summary(effective_compaction_secret(h.compaction_secret), summary)
	resp_id := h.next_hex_id('resp') or {
		return responses_err(.internal_server_error, 'ID generation failed', 'server_error', '', 'id_generation_failed')
	}
	cmp_id := h.next_hex_id('cmp') or {
		return responses_err(.internal_server_error, 'ID generation failed', 'server_error', '', 'id_generation_failed')
	}
	created := time.now().unix()
	out_toks := if comp_toks > 0 { comp_toks } else { h.encode_prompt_tokens(summary).len }
	tot_toks := prompt_toks + out_toks
	cmp_item := '{"id":${jstr(cmp_id)},"type":"compaction","encrypted_content":${jstr(encrypted)}}'
	body := '{"id":${jstr(resp_id)},"object":"response.compaction","created_at":${created},"output":[${cmp_item}],"usage":{"input_tokens":${prompt_toks},"output_tokens":${out_toks},"total_tokens":${tot_toks}}}'
	budget := h.compute_budget_for_request(prompt_toks, &params, false, &RequestForwardExtras{
		request_id: compact_req_id
	})
	return with_budget_headers(with_step_header(json_resp(.ok, body), esv_step), budget)
}
