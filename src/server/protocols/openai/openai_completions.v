module openai

import contracts
import json2
import net.http
import server.infra
import server.protocols.shared
import server.security
import server.wire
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

pub fn default_chat_template(ctx &OpenAiProtocolState, req_tpl string) string {
	if req_tpl.len > 0 {
		return req_tpl
	}
	if tk := ctx.tok {
		if tk.is_tekken() {
			return 'mistral_v15'
		}
	}
	return ''
}

fn decode_logprob_token(mut ctx OpenAiProtocolState, tid u32) string {
	if tk := ctx.tok {
		return tk.decode([tid])
	}
	if tid > 0 && tid <= 256 {
		return [u8(tid - 1)].bytestr()
	}
	return ''
}

fn sanitize_stream_error_code(code string) string {
	limit := if code.len < 64 { code.len } else { 64 }
	mut sb := strings.new_builder(limit)
	for i := 0; i < code.len && sb.len < 64; i++ {
		ch := code[i]
		if (ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) || (ch >= `0` && ch <= `9`)
			|| ch == `_` || ch == `:` || ch == `-` {
			sb.write_u8(ch)
		}
	}
	s := sb.str()
	return if s.len > 0 { s } else { 'stream_parser_error' }
}

pub fn format_chat_logprobs_json(mut ctx OpenAiProtocolState, lps []infra.TokenLogprob, top_n int) string {
	if lps.len == 0 {
		return 'null'
	}
	mut sb := strings.new_builder(lps.len * 96 + 32)
	sb.write_string('{"content":[')
	for i, lp in lps {
		if i > 0 {
			sb.write_u8(`,`)
		}
		tok_s := decode_logprob_token(mut ctx, lp.token_id)
		bytes_json := encode_utf8_bytes_json(tok_s)
		val := infra.sanitize_f32(lp.logprob)
		mut top_json := '[]'
		if top_n > 0 {
			if lp.top_tokens.len > 0 {
				limit := if top_n < lp.top_tokens.len { top_n } else { lp.top_tokens.len }
				mut tsb := strings.new_builder(limit * 64 + 2)
				tsb.write_u8(`[`)
				for ti := 0; ti < limit; ti++ {
					if ti > 0 {
						tsb.write_u8(`,`)
					}
					te := lp.top_tokens[ti]
					te_s := decode_logprob_token(mut ctx, te.token_id)
					te_bytes := encode_utf8_bytes_json(te_s)
					te_val := infra.sanitize_f32(te.logprob)
					tsb.write_string('{"token":${wire.jstr(te_s)},"logprob":${te_val:.6f},"bytes":${te_bytes}}')
				}
				tsb.write_u8(`]`)
				top_json = tsb.str()
			} else {
				top_json = '[{"token":${wire.jstr(tok_s)},"logprob":${val:.6f},"bytes":${bytes_json}}]'
			}
		}
		sb.write_string('{"token":${wire.jstr(tok_s)},"logprob":${val:.6f},"bytes":${bytes_json},"top_logprobs":${top_json}}')
	}
	sb.write_string(']}')
	return sb.str()
}

fn format_responses_logprobs_array_json(mut ctx OpenAiProtocolState, lps []infra.TokenLogprob, top_n int) string {
	if lps.len == 0 {
		return '[]'
	}
	mut sb := strings.new_builder(lps.len * 96 + 4)
	sb.write_u8(`[`)
	for i, lp in lps {
		if i > 0 {
			sb.write_u8(`,`)
		}
		tok_s := decode_logprob_token(mut ctx, lp.token_id)
		bytes_json := encode_utf8_bytes_json(tok_s)
		val := infra.sanitize_f32(lp.logprob)
		mut top_json := '[]'
		if top_n > 0 {
			if lp.top_tokens.len > 0 {
				limit := if top_n < lp.top_tokens.len { top_n } else { lp.top_tokens.len }
				mut tsb := strings.new_builder(limit * 64 + 2)
				tsb.write_u8(`[`)
				for ti := 0; ti < limit; ti++ {
					if ti > 0 {
						tsb.write_u8(`,`)
					}
					te := lp.top_tokens[ti]
					te_s := decode_logprob_token(mut ctx, te.token_id)
					te_bytes := encode_utf8_bytes_json(te_s)
					te_val := infra.sanitize_f32(te.logprob)
					tsb.write_string('{"token":${wire.jstr(te_s)},"logprob":${te_val:.6f},"bytes":${te_bytes}}')
				}
				tsb.write_u8(`]`)
				top_json = tsb.str()
			} else {
				top_json = '[{"token":${wire.jstr(tok_s)},"logprob":${val:.6f},"bytes":${bytes_json}}]'
			}
		}
		sb.write_string('{"token":${wire.jstr(tok_s)},"logprob":${val:.6f},"bytes":${bytes_json},"top_logprobs":${top_json}}')
	}
	sb.write_u8(`]`)
	return sb.str()
}

pub fn slice_real_logprobs_for_chunk(mut ctx OpenAiProtocolState, lps []infra.TokenLogprob, cursor int, chunk_txt string, is_last bool) ([]infra.TokenLogprob, int) {
	if lps.len == 0 || cursor >= lps.len {
		return []infra.TokenLogprob{}, cursor
	}
	if is_last {
		return lps[cursor..].clone(), lps.len
	}
	mut take := ctx.encode_prompt(chunk_txt).len
	if take <= 0 {
		take = 1
	}
	end := if cursor + take < lps.len { cursor + take } else { lps.len }
	return lps[cursor..end].clone(), end
}

pub fn format_completion_logprobs_json(mut ctx OpenAiProtocolState, lps []infra.TokenLogprob, top_n int) string {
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
		tok_s := decode_logprob_token(mut ctx, lp.token_id)
		val := infra.sanitize_f32(lp.logprob)
		toks_sb.write_string(wire.jstr(tok_s))
		vals_sb.write_string('${val:.6f}')
		if top_n > 0 {
			if lp.top_tokens.len > 0 {
				limit := if top_n < lp.top_tokens.len { top_n } else { lp.top_tokens.len }
				tops_sb.write_u8(`{`)
				for ti := 0; ti < limit; ti++ {
					if ti > 0 {
						tops_sb.write_u8(`,`)
					}
					te := lp.top_tokens[ti]
					te_s := decode_logprob_token(mut ctx, te.token_id)
					te_val := infra.sanitize_f32(te.logprob)
					tops_sb.write_string('${wire.jstr(te_s)}:${te_val:.6f}')
				}
				tops_sb.write_u8(`}`)
			} else {
				tops_sb.write_string('{${wire.jstr(tok_s)}:${val:.6f}}')
			}
		} else {
			tops_sb.write_string('{}')
		}
	}
	return '{"tokens":[${toks_sb.str()}],"token_logprobs":[${vals_sb.str()}],"top_logprobs":[${tops_sb.str()}]}'
}

fn format_prompt_logprobs_json(mut ctx OpenAiProtocolState, lps []infra.TokenLogprob) string {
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
		tok_s := decode_logprob_token(mut ctx, lp.token_id)
		val := infra.sanitize_f32(lp.logprob)
		rk := if lp.rank > 0 { lp.rank } else { 1 }
		sb.write_string('{"${lp.token_id}":{"logprob":${val:.6f},"rank":${rk},"decoded_token":${wire.jstr(tok_s)}}')
		mut top_rk := 1
		for te in lp.top_tokens {
			if te.token_id == lp.token_id {
				top_rk++
				continue
			}
			te_s := decode_logprob_token(mut ctx, te.token_id)
			te_v := infra.sanitize_f32(te.logprob)
			sb.write_string(',"${te.token_id}":{"logprob":${te_v:.6f},"rank":${top_rk},"decoded_token":${wire.jstr(te_s)}}')
			top_rk++
		}
		sb.write_u8(`}`)
	}
	sb.write_u8(`]`)
	return sb.str()
}

pub fn with_grammar_src(base &infra.RequestForwardExtras, grammar_src string) infra.RequestForwardExtras {
	return shared.with_grammar_src(base, grammar_src)
}

pub fn extract_recent_tool_history(msgs []tokenizer.ChatMessage) []string {
	return shared.extract_recent_tool_history(msgs)
}

fn validate_and_compile_response_format_grammar(hooks contracts.CognitionProtocolHooks, rf_type string, rfm map[string]json2.Any) (string, ?http.Response) {
	if rf_type == 'json_object' {
		if hooks.json_object_gbnf_src == unsafe { nil } {
			return '', wire.err_resp(.service_unavailable, 'cognition_ops.json_object_gbnf_src callback is not wired', 'callback_unwired')
		}
		return hooks.json_object_gbnf_src(), none
	}
	if rf_type != 'json_schema' {
		return '', none
	}
	if hooks.validate_json_schema_grammar == unsafe { nil }
		|| hooks.compile_json_schema_to_gbnf_src == unsafe { nil } {
		return '', wire.err_resp(.service_unavailable, 'cognition_ops grammar callbacks are not wired', 'callback_unwired')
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
	vres := hooks.validate_json_schema_grammar(actual_schema_str, contracts.GrammarLimits{})
	if !vres.ok {
		return '', wire.json_resp(.bad_request, vres.err.format_error_envelope())
	}
	gbnf_src := hooks.compile_json_schema_to_gbnf_src(actual_schema_str) or {
		return '', wire.err_resp(.bad_request, 'Invalid json_schema: ${err}', 'invalid_schema')
	}
	return gbnf_src, none
}

pub fn encode_chat_prompt_ids(mut ctx OpenAiProtocolState, msgs []tokenizer.ChatMessage, tools []tokenizer.ChatTool, enable_think bool, preserve_think bool, custom_tpl string, reasoning_effort string) []u32 {
	tok := ctx.tok or { return []u32{} }
	segs := tokenizer.render_chat_segments_with_effort(msgs, tools, enable_think, preserve_think,
		custom_tpl, reasoning_effort)
	return tok.encode_segments(segs)
}

pub fn with_capture_and_media(base &infra.RequestForwardExtras, cap voidptr, mm_spans []contracts.ImageEmbedSpan, mm_ids []u32) infra.RequestForwardExtras {
	return infra.RequestForwardExtras{
		logit_bias:             base.logit_bias
		want_logprobs:          base.want_logprobs
		top_logprobs:           base.top_logprobs
		prompt_logprobs_n:      base.prompt_logprobs_n
		candidate_token_ids:    base.candidate_token_ids
		min_tokens:             base.min_tokens
		n_branches:             base.n_branches
		best_of:                base.best_of
		decode_mode:            base.decode_mode
		thinking_budget_tokens: base.thinking_budget_tokens
		reasoning_effort:       base.reasoning_effort
		is_decision_only:       base.is_decision_only
		is_extraction:          base.is_extraction
		extraction_fields:      base.extraction_fields
		prefilled_tpl_prefix:   base.prefilled_tpl_prefix
		grammar_src:            base.grammar_src
		checkpoint_positions:   base.checkpoint_positions
		image_spans:            if mm_spans.len > 0 { mm_spans } else { base.image_spans }
		weight_edits:           base.weight_edits
		override_prompt_ids:    if mm_ids.len > 0 { mm_ids } else { base.override_prompt_ids }
		has_loopcd_omega:       base.has_loopcd_omega
		loopcd_omega:           base.loopcd_omega
		has_loopcd_ref:         base.has_loopcd_ref
		loopcd_ref:             base.loopcd_ref
		return_progress:        base.return_progress
		return_timings:         base.return_timings
		cancel_epoch:           base.cancel_epoch
		request_id:             base.request_id
		capture:                if cap != unsafe { nil } { cap } else { base.capture }
		is_disconnected:        base.is_disconnected
		on_keepalive:           base.on_keepalive
		on_progress:            base.on_progress
		guest_request:          base.guest_request
		prompt_has_cjk:         base.prompt_has_cjk
		sys_stash_key:          base.sys_stash_key
		sys_prompt_tokens:      base.sys_prompt_tokens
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

pub struct NonstreamChatChoiceResult {
pub:
	content_str   string
	reason_str    string
	parsed_tcs    []contracts.ParsedToolCall
	tc_json_list  []string
	finish_reason string
}

// strip_tool_call_delimiters delegates to the canonical stripper in
// server.protocols.shared so OpenAI, Responses, and Anthropic share one rule.
fn strip_tool_call_delimiters(text string) string {
	return shared.strip_tool_call_delimiters(text)
}

fn concat_delta_content(ds []contracts.StreamDelta) string {
	mut sb := strings.new_builder(128)
	for d in ds {
		if d.content.len > 0 {
			sb.write_string(d.content)
		}
	}
	return sb.str()
}

fn strip_logprobs_for_tool_choice_none(mut ctx OpenAiProtocolState, raw_text string, lps []infra.TokenLogprob) []infra.TokenLogprob {
	if lps.len == 0 {
		return lps
	}
	if raw_text.len == 0 {
		return []infra.TokenLogprob{}
	}
	mut tok_lens := []int{cap: lps.len}
	for lp in lps {
		tok_lens << decode_logprob_token(mut ctx, lp.token_id).len
	}
	mut stripper := shared.ToolCallTagStripper{}
	_, kept_lps := stripper.feed_with_lps(raw_text, lps, tok_lens)
	_, tail_lps := stripper.flush_with_lps()
	if tail_lps.len == 0 {
		return kept_lps
	}
	mut out := kept_lps.clone()
	out << tail_lps
	return out
}

pub fn process_nonstream_chat_choice(hooks infra.ToolParserHooks, cognition_ops contracts.CognitionProtocolHooks, req_map map[string]json2.Any, msgs []tokenizer.ChatMessage, tools []tokenizer.ChatTool, deltas []contracts.StreamDelta, raw_finish string, req_id string, ci int, tool_choice_none bool, parallel_tool_calls bool) !NonstreamChatChoiceResult {
	mut content_sb := strings.new_builder(256)
	mut reason_sb := strings.new_builder(256)
	mut tc_json_list := []string{}
	mut parsed_tcs := []contracts.ParsedToolCall{}
	call_pfx := if ci == 0 { 'call_${req_id}_' } else { 'call_${req_id}_${ci}_' }
	for d in deltas {
		if d.error_code.len > 0 {
			safe_code := sanitize_stream_error_code(d.error_code)
			eprintln('[openai] err=stream_delta_error code=${safe_code} req_id=${req_id}')
			return error('stream_delta_error:${safe_code}')
		}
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
			tc_json_list << infra.encode_tool_call_json_with_schema_hooks(hooks, tc, idx, '${call_pfx}${idx}',
				infra.find_tool_schema_json(tools, tc.name))
		}
	}
	mut content_str := content_sb.str()
	mut reason_str := reason_sb.str()
	mut finish_reason := raw_finish
	if !tool_choice_none && tools.len > 0 {
		recent_tool_hist := extract_recent_tool_history(msgs)
		repaired_tcs, repaired_content, any_rep := infra.finalize_tool_calls_with_repair_with_hooks(hooks, parsed_tcs,
			content_str, finish_reason, tools, recent_tool_hist)
		if any_rep {
			content_str = repaired_content
			parsed_tcs = repaired_tcs.clone()
			tc_json_list = []string{}
			for idx, tc in parsed_tcs {
				if !parallel_tool_calls && idx >= 1 {
					break
				}
				tc_json_list << infra.encode_tool_call_json_with_schema_hooks(hooks, tc, idx, '${call_pfx}${idx}',
					infra.find_tool_schema_json(tools, tc.name))
			}
		}
	}
	wd_c, wd_r, wd_tcs := shared.apply_nonstream_wire_dialect(cognition_ops, req_map, content_str, reason_str,
		tc_json_list.len == 0, tool_choice_none, parallel_tool_calls)!
	content_str = if tool_choice_none {
		strip_tool_call_delimiters(wd_c)
	} else {
		wd_c
	}
	reason_str = wd_r
	for tc in wd_tcs {
		idx := tc_json_list.len
		parsed_tcs << tc
		tc_json_list << infra.encode_tool_call_json_with_schema_hooks(hooks, tc, idx, '${call_pfx}${idx}',
			infra.find_tool_schema_json(tools, tc.name))
	}
	if tc_json_list.len > 0 && finish_reason != 'tool_calls' {
		finish_reason = 'tool_calls'
	} else if tc_json_list.len == 0 && finish_reason == 'tool_calls' {
		finish_reason = 'stop'
	}
	return NonstreamChatChoiceResult{
		content_str:   content_str
		reason_str:    reason_str
		parsed_tcs:    parsed_tcs
		tc_json_list:  tc_json_list
		finish_reason: finish_reason
	}
}

fn parse_sampler_params_effective(req_map map[string]json2.Any) contracts.SamplerParams {
	return infra.parse_sampler_params(req_map)
}

pub fn handle_chat_completions(mut ctx OpenAiProtocolState, req http.Request) http.Response {
	if req.method != .post {
		return wire.err_resp(.method_not_allowed, 'Method not allowed', 'method_not_allowed')
	}
	cfg := ctx.cfg_store.snapshot()
	raw_req_map := wire.decode_json_object(req.data) or {
		return wire.err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	mut req_map := infra.unpack_extra_body(raw_req_map)
	ctx.prepare_server_tools_and_guards(mut req_map, 'chat', '/v1/chat/completions')

	stream := if sv := req_map['stream'] { !(sv is json2.Null) && sv.bool() } else { false }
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
		return wire.err_resp(.bad_request, 'n must be in 1..16', 'invalid_n')
	}
	mut ban_eos := if bv := req_map['ban_eos_token'] {
		!(bv is json2.Null) && bv.bool()
	} else {
		false
	}
	infra.validate_logit_bias_field(req_map) or {
		return wire.err_resp(.bad_request, err.msg(), 'invalid_logit_bias')
	}
	logit_bias := ctx.parse_logit_bias_with_text(req_map)
	want_logprobs, top_logprobs := infra.parse_logprobs_opts(req_map) or {
		return wire.err_resp(.bad_request, err.msg(), 'invalid_logprobs')
	}
	prompt_logprobs_n := infra.parse_prompt_logprobs_opt_validated(req_map) or {
		return wire.err_resp(.bad_request, err.msg(), 'invalid_prompt_logprobs')
	}
	if stream && prompt_logprobs_n > 0 {
		return wire.err_resp(.bad_request, 'prompt_logprobs is not supported when stream=true', 'invalid_prompt_logprobs')
	}
	// Accept banned_strings, banned_tokens, logit_bias (OpenAI-compatible extensions)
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
	_ = infra.validate_max_tokens_fields(req_map) or {
		return wire.err_resp(.bad_request, err.msg(), 'invalid_max_tokens')
	}
	prog_hdr := infra.header_get_custom_opt(req.header, 'X-ES-Include-Progress')
	return_progress := wire.parse_return_progress_opt(req_map, prog_hdr)
	active_req_id := infra.resolve_request_id(ctx.req_id_state, req)
	req_cap := ctx.new_job_capture()
	parsed_extras := ctx.parse_request_budget_extras(req_map, logit_bias, want_logprobs, top_logprobs) or {
		return wire.err_resp(.bad_request, err.msg(), 'invalid_request_error')
	}
	mut fwd_extras := with_capture_and_media(&parsed_extras,
		req_cap.raw, []contracts.ImageEmbedSpan{}, []u32{})
	fwd_extras.request_id = active_req_id
	enable_think, preserve_think := shared.resolve_endpoint_thinking_flags(req_map,
		cfg.default_enable_thinking, fwd_extras.reasoning_effort)
	if fwd_extras.grammar_src.len > 0 {
		if ctx.cognition_ops.validate_gbnf_src == unsafe { nil } {
			return wire.err_resp(.service_unavailable, 'cognition_ops.validate_gbnf_src callback is not wired', 'callback_unwired')
		}
		ctx.cognition_ops.validate_gbnf_src(fwd_extras.grammar_src) or {
			return wire.err_resp(.bad_request, 'Invalid GBNF grammar: ${err}', 'invalid_grammar')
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
		return wire.err_resp(.bad_request, err.msg(), code)
	}
	if ctx.canonicalize_chat_history_fn == unsafe { nil }
		|| ctx.canonicalize_tools_fn == unsafe { nil } {
		return wire.err_resp(.service_unavailable, 'canonicalization callbacks are not wired', 'callback_unwired')
	}
	msgs, _ = ctx.canonicalize_chat_history_fn(msgs, '')
	mut tools := ctx.canonicalize_tools_fn(infra.parse_tools(req_map))
	apply_openai_tool_choice(req_map, mut tools, mut msgs) or {
		return wire.err_resp(.bad_request, err.msg(), 'invalid_tool_choice')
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
						gsrc, _ := validate_and_compile_response_format_grammar(ctx.cognition_ops, rf_type, rfm)
						if gsrc.len > 0 {
							fwd_extras = with_grammar_src(&fwd_extras, gsrc)
						}
					}
				}
				'json_schema' {
					gsrc, verr_opt := validate_and_compile_response_format_grammar(ctx.cognition_ops, rf_type, rfm)
					if verr := verr_opt {
						return verr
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
					return wire.err_resp(.bad_request, 'Unsupported response_format type: ${rf_type}', 'unsupported_feature')
				}
			}
		}
	}
	params := parse_sampler_params_effective(req_map)
	mut tools_json, response_format_json := infra.extract_template_json_validated(req_map) or {
		return wire.err_resp(.bad_request, err.msg(), 'invalid_structured_outputs')
	}
	if tools.len == 0 {
		tools_json = ''
	} else {
		tools_json = shared.anthropic_tools_to_template_json(tools)
	}
	prompt := ctx.apply_auto_truncation_if_needed(req_map, cfg.max_seq_len, mut msgs, tools,
		enable_think, preserve_think, custom_tpl, tokenizer.render_chat_prompt_with_effort(msgs,
			tools, enable_think, preserve_think, custom_tpl, fwd_extras.reasoning_effort)) or {
		return wire.err_resp(.bad_request, err.msg(), 'invalid_request_error')
	}
	fwd_extras.prompt_has_cjk = contracts.text_contains_cjk(prompt)
	mut sys_prompt_toks := 0
	for m in msgs {
		if m.role == 'system' {
			sys_prompt_toks = ctx.encode_prompt(m.content).len
			break
		}
	}
	ctx.apply_request_guest_and_sys_policy(mut fwd_extras, req, ctx.encode_prompt(prompt).len,
		sys_prompt_toks, false)
	mut init_extras := fwd_extras
	if media.len > 0 {
		mm_ids, mm_spans := ctx.prepare_multimodal_tokens(prompt, media) or {
			return wire.err_resp(.bad_request, 'Multimodal input error: ${err}', 'invalid_multimodal_input')
		}
		fwd_extras = with_capture_and_media(&fwd_extras, req_cap.raw, mm_spans, mm_ids)
		init_extras = fwd_extras
	} else {
		seg_ids := encode_chat_prompt_ids(mut ctx, msgs, tools, enable_think, preserve_think, custom_tpl,
			fwd_extras.reasoning_effort)
		if seg_ids.len > 0 {
			init_extras = with_capture_and_media(&fwd_extras, req_cap.raw, []contracts.ImageEmbedSpan{}, seg_ids)
		}
	}

	lb := ctx.eval_request_loop_breaker(msgs)
	if lb.action == 'hardstop' {
		return infra.build_loop_hardstop_chat_resp(ctx.next_req_id('chatcmpl'), (req_map['model'] or { json2.Any(cfg.served_name) }).str(), stream, lb)
	}
	if ctx.resolve_loop_decision_fn == unsafe { nil } {
		return wire.err_resp(.service_unavailable, 'resolve_loop_decision_fn callback is not wired', 'callback_unwired')
	}
	loop_dec := ctx.resolve_loop_decision_fn(cfg.loop_passes, cfg.loop_passes > 1, enable_think, req_loops, req_cd)

	deltas, mut prompt_toks, mut comp_toks, acc_pred, rej_pred, raw_finish_reason, esv_step, lps, _, cached_prefix := ctx.run_scheduled_request_with_cache(prompt,
		&params, loop_dec, ban_eos, tools_json, response_format_json, &init_extras)
	mut finish_reason := raw_finish_reason
	if finish_reason == 'overloaded' {
		return wire.err_resp(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded')
	}

	req_id := ctx.next_req_id('chatcmpl')
	created := time.now().unix()
	model_name := (req_map['model'] or { json2.Any(cfg.served_name) }).str()

	if stream {
		chunk_pfx := 'data: {"id":${wire.jstr(req_id)},"object":"chat.completion.chunk","created":${created},"model":${wire.jstr(model_name)},"choices":['
		mut sb := strings.new_builder(512)
		if return_progress {
			sb.write_string('${chunk_pfx}],"prompt_progress":{"total":${prompt_toks},"processed":${prompt_toks},"cache":${cached_prefix},"time_ms":${req_cap.prompt_ms():.3f}}}\n\n')
		}
		tool_choice_none := is_openai_tool_choice_none(req_map)
		mut total_comp_s := comp_toks
		mut total_acc_s := acc_pred
		mut total_rej_s := rej_pred
		for ci := 0; ci < n_choices; ci++ {
			mut c_deltas := deltas.clone()
			mut c_lps := lps.clone()
			mut c_fin := finish_reason
			if ci > 0 {
				mut c_params := params
				if c_params.seed >= 0 {
					c_params.seed += i64(ci)
				}
				cd, _, cc, ca, cr, cf, _, clp, _ := ctx.run_scheduled_request_with_meta(prompt,
					&c_params, loop_dec, ban_eos, tools_json, response_format_json, &init_extras)
				if cf == 'overloaded' {
					return wire.err_resp(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded')
				}
				c_deltas = cd.clone()
				c_lps = clp.clone()
				c_fin = cf
				total_comp_s += cc
				total_acc_s += ca
				total_rej_s += cr
			}
			sb.write_string('${chunk_pfx}{"index":${ci},"delta":{"role":"assistant","content":""},"finish_reason":null}]}\n\n')
			mut stream_content_sb := strings.new_builder(256)
			mut stream_parsed_tcs := []contracts.ParsedToolCall{}
			mut last_content_delta_idx := -1
			for di, d in c_deltas {
				if d.error_code.len > 0 {
					safe_code := sanitize_stream_error_code(d.error_code)
					eprintln('[openai] err=stream_delta_error path=/v1/chat/completions code=${safe_code} req_id=${req_id}')
					return wire.err_resp(.bad_gateway, 'Stream parser error: ${safe_code}', safe_code)
				}
				if d.content.len > 0 {
					stream_content_sb.write_string(d.content)
					last_content_delta_idx = di
				}
				if tc := d.tool_call {
					if tool_choice_none {
						continue
					}
					if !parallel_tool_calls && stream_parsed_tcs.len >= 1 {
						continue
					}
					stream_parsed_tcs << tc
				}
			}
			mut stream_content_repaired := ''
			mut any_rep := false
			if !tool_choice_none && tools.len > 0 {
				recent_tool_hist := extract_recent_tool_history(msgs)
				repaired_tcs, repaired_content, rep := infra.finalize_tool_calls_with_repair_with_hooks(ctx.tool_parser_hooks, stream_parsed_tcs,
					stream_content_sb.str(), c_fin, tools, recent_tool_hist)
				if rep {
					any_rep = true
					stream_content_repaired = repaired_content
					stream_parsed_tcs = repaired_tcs.clone()
				}
			}
			mut raw_stream_text := if any_rep {
				stream_content_repaired
			} else {
				stream_content_sb.str()
			}
			if tool_choice_none {
				if want_logprobs && c_lps.len > 0 {
					c_lps = strip_logprobs_for_tool_choice_none(mut ctx, raw_stream_text, c_lps)
				}
				stripped_stream_text := strip_tool_call_delimiters(raw_stream_text)
				if stripped_stream_text != raw_stream_text {
					any_rep = true
					stream_content_repaired = stripped_stream_text
					raw_stream_text = stripped_stream_text
				}
			}
			guarded_stream_text, stream_guard := ctx.apply_output_security_guards(req_map,
				'/v1/chat/completions', prompt, raw_stream_text, stream_parsed_tcs, c_fin)
			if stream_guard.markdown_flagged {
				any_rep = true
				stream_content_repaired = guarded_stream_text
			}
			mut tool_idx := 0
			mut lp_cursor := 0
			for di, d in c_deltas {
				if d.reasoning.len > 0 {
					sb.write_string('${chunk_pfx}{"index":${ci},"delta":{"reasoning_content":${wire.jstr(d.reasoning)},"reasoning":${wire.jstr(d.reasoning)}},"finish_reason":null}]}\n\n')
				}
				if !any_rep && d.content.len > 0 {
					mut lp_part := ''
					if want_logprobs {
						step_lps, next_cur := slice_real_logprobs_for_chunk(mut ctx, c_lps, lp_cursor, d.content, di == last_content_delta_idx)
						lp_cursor = next_cur
						if step_lps.len > 0 {
							lp_part = ',"logprobs":${format_chat_logprobs_json(mut ctx, step_lps, top_logprobs)}'
						}
					}
					sb.write_string('${chunk_pfx}{"index":${ci},"delta":{"content":${wire.jstr(d.content)}}${lp_part},"finish_reason":null}]}\n\n')
				}
			}
			if any_rep && stream_content_repaired.len > 0 {
				mut lp_part := ''
				if want_logprobs {
					step_lps, next_cur := slice_real_logprobs_for_chunk(mut ctx, c_lps, lp_cursor, stream_content_repaired, true)
					lp_cursor = next_cur
					if step_lps.len > 0 {
						lp_part = ',"logprobs":${format_chat_logprobs_json(mut ctx, step_lps, top_logprobs)}'
					}
				}
				sb.write_string('${chunk_pfx}{"index":${ci},"delta":{"content":${wire.jstr(stream_content_repaired)}}${lp_part},"finish_reason":null}]}\n\n')
			}
			for tc in stream_parsed_tcs {
				if !parallel_tool_calls && tool_idx >= 1 {
					break
				}
				call_id := 'call_${req_id}_${ci}_${tool_idx}'
				tc_json := infra.encode_tool_call_json_with_schema_hooks(ctx.tool_parser_hooks, tc, tool_idx, call_id,
					infra.find_tool_schema_json(tools, tc.name))
				sb.write_string('${chunk_pfx}{"index":${ci},"delta":{"tool_calls":[${tc_json}]},"finish_reason":null}]}\n\n')
				tool_idx++
			}
			eff_finish := if tool_idx > 0 {
				'tool_calls'
			} else if c_fin == 'tool_calls' {
				'stop'
			} else {
				c_fin
			}
			sb.write_string('${chunk_pfx}{"index":${ci},"delta":{},"finish_reason":${wire.jstr(eff_finish)}}]}\n\n')
		}
		if include_usage {
			total_toks := prompt_toks + total_comp_s
			sb.write_string('${chunk_pfx}],"usage":{"prompt_tokens":${prompt_toks},"prompt_tokens_details":{"cached_tokens":${cached_prefix}},"completion_tokens":${total_comp_s},"total_tokens":${total_toks},"accepted_prediction_tokens":${total_acc_s},"rejected_prediction_tokens":${total_rej_s},"loop_passes":${loop_dec.passes}},"timings":${req_cap.timings_json()}}\n\n')
		}
		sb.write_string('data: [DONE]\n\n')
		budget := ctx.compute_budget_for_request(prompt_toks, &params, enable_think, &fwd_extras)
		mut stream_resp := with_openai_budget_headers(wire.with_step_header(infra.text_resp(.ok, 'text/event-stream',
			sb.str()), esv_step), budget)
		if fwd_extras.reasoning_effort == 'auto' || fwd_extras.reasoning_effort == 'adaptive' {
			infra.header_add_custom_logged(mut stream_resp.header, 'X-ESV-Adaptive-Think', 'true')
		}
		kv_keep_s := if ctx.should_keep_decoded_stream_fn != unsafe { nil } {
			ctx.should_keep_decoded_stream_fn(req_cap.first_forced_at(), finish_reason)
		} else {
			eprintln('[openai] warn=should_keep_decoded_stream_fn_unwired')
			false
		}
		infra.header_add_custom_logged(mut stream_resp.header, 'X-ESV-KV-Prefix-Preserved', if kv_keep_s {
			'true'
		} else {
			'false'
		})
		return infra.apply_request_id_header(stream_resp, active_req_id)
	}

	tool_choice_none := is_openai_tool_choice_none(req_map)
	if ctx.cognition_ops.parse_wire_dialect == unsafe { nil } {
		return wire.err_resp(.service_unavailable, 'cognition_ops.parse_wire_dialect callback is not wired', 'callback_unwired')
	}
	wire_dialect := ctx.cognition_ops.parse_wire_dialect(if wd := req_map['wire_dialect'] {
		if wd is json2.Null { '' } else { wd.str() }
	} else {
		''
	})
	c0 := process_nonstream_chat_choice(ctx.tool_parser_hooks, ctx.cognition_ops, req_map, msgs, tools, deltas, finish_reason, req_id, 0,
		tool_choice_none, parallel_tool_calls) or {
		if err.msg().starts_with('stream_delta_error:') {
			safe_code := sanitize_stream_error_code(err.msg().all_after('stream_delta_error:'))
			return wire.err_resp(.bad_gateway, 'Stream parser error: ${safe_code}', safe_code)
		}
		return wire.err_resp(.service_unavailable, err.msg(), 'callback_unwired')
	}
	mut content_str := c0.content_str
	mut reason_str := c0.reason_str
	mut parsed_tcs := c0.parsed_tcs.clone()
	mut tc_json_list := c0.tc_json_list.clone()
	finish_reason = c0.finish_reason
	content_str, reason_str, finish_reason, prompt_toks, comp_toks = ctx.maybe_run_chat_server_tools(msgs, tools, enable_think, preserve_think, custom_tpl, &params, loop_dec, ban_eos, tools_json, response_format_json, &fwd_extras, req_id, content_str, reason_str, mut parsed_tcs, mut tc_json_list, finish_reason, prompt_toks, comp_toks)
	// D3-16: Opt-in Quorum-2 semantic consensus (via `quorum_consensus: true` or `-consensus` model alias).
	req_model_alias := if mv := req_map['model'] {
		if mv is json2.Null { '' } else { mv.str() }
	} else {
		''
	}
	want_quorum := (if qv := req_map['quorum_consensus'] {
		!(qv is json2.Null) && qv.bool()
	} else {
		false
	})
		|| req_model_alias.ends_with('-consensus')
	mut quorum_reached := false
	if want_quorum {
		if ctx.cognition_ops.detect_wire_dialect == unsafe { nil }
			|| ctx.cognition_ops.parse_with_wire_dialect == unsafe { nil }
			|| ctx.cognition_ops.select_quorum2_consensus == unsafe { nil }
			|| ctx.cognition_ops.mbr_select_candidate == unsafe { nil } {
			return wire.err_resp(.service_unavailable, 'consensus callbacks are not wired', 'callback_unwired')
		}
		mut qsamples := []contracts.QuorumSample{cap: 3}
		mut saw_overloaded := finish_reason == 'overloaded'
		mut saw_gen_error := finish_reason in ['error', 'fault', 'cancelled']
		if !saw_gen_error && !saw_overloaded {
			qsamples << contracts.QuorumSample{
				index:         0
				text:          content_str
				tool_calls:    parsed_tcs
				finish_reason: finish_reason
				logprob_sum:   0.0
			}
		}
		for qi := 1; qi < 3; qi++ {
			if saw_gen_error {
				break
			}
			if disc_fn := init_extras.is_disconnected {
				if disc_fn() {
					saw_gen_error = true
					break
				}
			}
			mut q_params := params
			if q_params.seed >= 0 {
				q_params.seed += i64(qi)
			}
			qd, _, qc, _, _, qfin, _, _, _ := ctx.run_scheduled_request_with_meta(prompt, &q_params,
				loop_dec, ban_eos, tools_json, response_format_json, &init_extras)
			if qfin == 'overloaded' {
				saw_overloaded = true
				continue
			}
			comp_toks += qc
			if qfin in ['error', 'fault', 'cancelled'] {
				saw_gen_error = true
				break
			}
			mut qcsb := strings.new_builder(128)
			mut qtcs := []contracts.ParsedToolCall{}
			mut q_delta_err := false
			for d in qd {
				if d.error_code.len > 0 {
					safe_code := sanitize_stream_error_code(d.error_code)
					eprintln('[openai] err=stream_delta_error path=/v1/chat/completions code=${safe_code} req_id=${req_id}')
					q_delta_err = true
					break
				}
				if d.content.len > 0 {
					qcsb.write_string(d.content)
				}
				if tc := d.tool_call {
					if !tool_choice_none && (parallel_tool_calls || qtcs.len == 0) {
						qtcs << tc
					}
				}
			}
			// Match qfin error handling so valid earlier quorum samples still win (H8).
			if q_delta_err {
				saw_gen_error = true
				break
			}
			mut q_text := qcsb.str()
			if qtcs.len == 0 && q_text.len > 0 {
				q_det := if wire_dialect == .auto_detect {
					ctx.cognition_ops.detect_wire_dialect(q_text)
				} else {
					wire_dialect
				}
				if q_det != .qwen && q_det != .auto_detect {
					q_tr_d, _ := ctx.cognition_ops.parse_with_wire_dialect(q_text, q_det, !tool_choice_none)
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
			mut q_eff_fin := qfin
			if tool_choice_none {
				q_text = strip_tool_call_delimiters(q_text)
				if q_eff_fin == 'tool_calls' {
					q_eff_fin = 'stop'
				}
			}
			qsamples << contracts.QuorumSample{
				index:         qi
				text:          q_text
				tool_calls:    qtcs
				finish_reason: q_eff_fin
				logprob_sum:   -f64(qi) * 0.01
			}
		}
		if qsamples.len > 0 {
			qres := ctx.cognition_ops.select_quorum2_consensus(qsamples)
			quorum_reached = qres.quorum_reached
			mut chosen_idx := qres.selected_index
			if !qres.quorum_reached && qsamples.len >= 2 {
				mut mbr_cands := []string{cap: qsamples.len}
				for qs in qsamples {
					mbr_cands << qs.text
				}
				mbr_res := ctx.cognition_ops.mbr_select_candidate(mbr_cands, .f1)
				if mbr_res.selected_index >= 0 && mbr_res.selected_index < qsamples.len {
					chosen_idx = mbr_res.selected_index
				}
			}
			if chosen_idx >= 0 && chosen_idx < qsamples.len {
				winner := qsamples[chosen_idx]
				content_str = winner.text
				parsed_tcs = winner.tool_calls
				finish_reason = winner.finish_reason
				tc_json_list = []string{}
				for idx, tc in parsed_tcs {
					tc_json_list << infra.encode_tool_call_json_with_schema_hooks(ctx.tool_parser_hooks, tc, idx, 'call_${req_id}_q_${idx}',
						infra.find_tool_schema_json(tools, tc.name))
				}
			}
		} else {
			if saw_overloaded && !saw_gen_error {
				return wire.err_resp(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded')
			}
			return wire.err_resp(.internal_server_error, 'All quorum consensus samples failed', 'generation_failed')
		}
	}
	guarded_content, out_guard := ctx.apply_output_security_guards(req_map, '/v1/chat/completions',
		prompt, content_str, parsed_tcs, finish_reason)
	content_str = guarded_content
	guarded_reason, reason_guard := ctx.apply_output_security_guards(req_map, '/v1/chat/completions',
		prompt, reason_str, []contracts.ParsedToolCall{}, finish_reason)
	reason_str = guarded_reason
	if response_format_json.trim_space().len > 0 && parsed_tcs.len == 0 && finish_reason != 'length' {
		req_schema, bad_rf := response_format_requires_json_schema(response_format_json)
		if bad_rf || (req_schema
			&& !validate_structured_json_schema_response_with_hooks(ctx.cognition_ops, ctx.validate_json_schema_output_fn, response_format_json, content_str, ctx.vocab_strs)) {
			return wire.err_resp(.unprocessable_entity, 'Structured output failed json_schema validation',
				'schema_validation_failed')
		}
	}
	if ctx.cognition_ops.audit_before_submit == unsafe { nil } {
		return wire.err_resp(.service_unavailable, 'cognition_ops.audit_before_submit callback is not wired', 'callback_unwired')
	}
	audit_res := ctx.cognition_ops.audit_before_submit(content_str, parsed_tcs, false)
	mut audit_ok := audit_res.passed && out_guard.audit_passed && reason_guard.audit_passed
	mut inj_dominated := out_guard.injection_dominated || reason_guard.injection_dominated
	mut max_inj_score := if out_guard.injection_dominance >= reason_guard.injection_dominance {
		out_guard.injection_dominance
	} else {
		reason_guard.injection_dominance
	}
	// Fail closed only when a required output guard is unwired; heuristic
	// audit_before_submit and wired guard findings return sanitized HTTP 200
	// with X-ESV-Audit-Passed: false so truncated code fences / finish_reason=length
	// never hard-fail with HTTP 503.
	if 'output_guard_unwired' in out_guard.audit_reasons
		|| 'output_guard_unwired' in reason_guard.audit_reasons {
		return wire.err_resp(.service_unavailable, 'Output security guard unavailable',
			'output_guard_failed')
	}
	mut msg_sb := strings.new_builder(256)
	msg_sb.write_string('{"role":"assistant","content":${wire.jstr(content_str)}')
	if reason_str.len > 0 {
		msg_sb.write_string(',"reasoning_content":${wire.jstr(reason_str)},"reasoning":${wire.jstr(reason_str)}')
	}
	if tc_json_list.len > 0 {
		msg_sb.write_string(',"tool_calls":[${tc_json_list.join(',')}]')
	}
	msg_sb.write_string('}')
	mut choices_json := []string{cap: n_choices}
	mut total_comp_toks := comp_toks
	mut total_acc_pred := acc_pred
	mut total_rej_pred := rej_pred
	lp0_lps := if tool_choice_none && want_logprobs && lps.len > 0 {
		strip_logprobs_for_tool_choice_none(mut ctx, concat_delta_content(deltas), lps)
	} else {
		lps
	}
	lp0_field := if want_logprobs {
		',"logprobs":${format_chat_logprobs_json(mut ctx, lp0_lps, top_logprobs)}'
	} else {
		''
	}
	choices_json << '{"index":0,"message":${msg_sb.str()}${lp0_field},"finish_reason":${wire.jstr(finish_reason)}}'
	for ci := 1; ci < n_choices; ci++ {
		mut c_params := params
		if c_params.seed >= 0 {
			c_params.seed += i64(ci)
		}
		c_deltas, _, c_comp, c_acc, c_rej, c_fin, _, c_lps, _ := ctx.run_scheduled_request_with_meta(prompt,
			&c_params, loop_dec, ban_eos, tools_json, response_format_json, &init_extras)
		if c_fin == 'overloaded' {
			return wire.err_resp(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded')
		}
		total_comp_toks += c_comp
		total_acc_pred += c_acc
		total_rej_pred += c_rej
		cp := process_nonstream_chat_choice(ctx.tool_parser_hooks, ctx.cognition_ops, req_map, msgs, tools, c_deltas, c_fin, req_id, ci,
			tool_choice_none, parallel_tool_calls) or {
			if err.msg().starts_with('stream_delta_error:') {
				safe_code := sanitize_stream_error_code(err.msg().all_after('stream_delta_error:'))
				return wire.err_resp(.bad_gateway, 'Stream parser error: ${safe_code}', safe_code)
			}
			return wire.err_resp(.service_unavailable, err.msg(), 'callback_unwired')
		}
		c_content_str, c_content_guard := ctx.apply_output_security_guards(req_map, '/v1/chat/completions', prompt,
			cp.content_str, cp.parsed_tcs, cp.finish_reason)
		c_reason_str, c_reason_guard := ctx.apply_output_security_guards(req_map, '/v1/chat/completions', prompt,
			cp.reason_str, []contracts.ParsedToolCall{}, cp.finish_reason)
		if 'output_guard_unwired' in c_content_guard.audit_reasons
			|| 'output_guard_unwired' in c_reason_guard.audit_reasons {
			return wire.err_resp(.service_unavailable, 'Output security guard unavailable',
				'output_guard_failed')
		}
		if !c_content_guard.audit_passed || !c_reason_guard.audit_passed {
			audit_ok = false
		}
		if c_content_guard.injection_dominated || c_reason_guard.injection_dominated {
			inj_dominated = true
		}
		if c_content_guard.injection_dominance > max_inj_score {
			max_inj_score = c_content_guard.injection_dominance
		}
		if c_reason_guard.injection_dominance > max_inj_score {
			max_inj_score = c_reason_guard.injection_dominance
		}
		c_tcs := cp.tc_json_list
		c_eff_fin := cp.finish_reason
		mut c_msg := strings.new_builder(256)
		c_msg.write_string('{"role":"assistant","content":${wire.jstr(c_content_str)}')
		if c_reason_str.len > 0 {
			c_msg.write_string(',"reasoning_content":${wire.jstr(c_reason_str)},"reasoning":${wire.jstr(c_reason_str)}')
		}
		if c_tcs.len > 0 {
			c_msg.write_string(',"tool_calls":[${c_tcs.join(',')}]')
		}
		c_msg.write_string('}')
		c_lps_eff := if tool_choice_none && want_logprobs && c_lps.len > 0 {
			strip_logprobs_for_tool_choice_none(mut ctx, concat_delta_content(c_deltas), c_lps)
		} else {
			c_lps
		}
		lpc_field := if want_logprobs {
			',"logprobs":${format_chat_logprobs_json(mut ctx, c_lps_eff, top_logprobs)}'
		} else {
			''
		}
		choices_json << '{"index":${ci},"message":${c_msg.str()}${lpc_field},"finish_reason":${wire.jstr(c_eff_fin)}}'
	}
	total_toks := prompt_toks + total_comp_toks
	plp_field := if fwd_extras.prompt_logprobs_n > 0 {
		',"prompt_logprobs":${format_prompt_logprobs_json(mut ctx, req_cap.prompt_logprobs())}'
	} else {
		''
	}
	body := '{"id":${wire.jstr(req_id)},"object":"chat.completion","created":${created},"model":${wire.jstr(model_name)},"choices":[${choices_json.join(',')}],"usage":{"prompt_tokens":${prompt_toks},"prompt_tokens_details":{"cached_tokens":${cached_prefix}},"completion_tokens":${total_comp_toks},"total_tokens":${total_toks},"accepted_prediction_tokens":${total_acc_pred},"rejected_prediction_tokens":${total_rej_pred},"loop_passes":${loop_dec.passes}},"timings":${req_cap.timings_json()}${plp_field}}'
	budget := ctx.compute_budget_for_request(prompt_toks, &params, enable_think, &fwd_extras)
	mut final_resp := with_openai_budget_headers(wire.with_step_header(wire.json_resp(.ok, body), esv_step), budget)
	infra.header_add_custom_logged(mut final_resp.header, 'X-ESV-Audit-Passed', if audit_ok {
		'true'
	} else {
		'false'
	})
	if inj_dominated {
		infra.header_add_custom_logged(mut final_resp.header, 'X-ESV-Injection-Dominated', 'true')
		infra.header_add_custom_logged(mut final_resp.header, 'X-ESV-Injection-Score', '${max_inj_score:.3f}')
	}
	if fwd_extras.reasoning_effort == 'auto' || fwd_extras.reasoning_effort == 'adaptive' {
		infra.header_add_custom_logged(mut final_resp.header, 'X-ESV-Adaptive-Think', 'true')
	}
	kv_keep := if ctx.should_keep_decoded_stream_fn != unsafe { nil } {
		ctx.should_keep_decoded_stream_fn(req_cap.first_forced_at(), finish_reason)
	} else {
		eprintln('[openai] warn=should_keep_decoded_stream_fn_unwired')
		false
	}
	infra.header_add_custom_logged(mut final_resp.header, 'X-ESV-KV-Prefix-Preserved', if kv_keep {
		'true'
	} else {
		'false'
	})
	if enable_think && params.max_tokens > 0 {
		ans_limit := contracts.effective_answer_token_limit(params.max_tokens, 0)
		infra.header_add_custom_logged(mut final_resp.header, 'X-ESV-Answer-Token-Limit', ans_limit.str())
	}
	cache_why := security.compute_cache_why(cached_prefix, prompt_toks, if cached_prefix > 0 {
		'vram'
	} else {
		'miss'
	},
		false, false)
	infra.header_add_custom_logged(mut final_resp.header, 'X-ESV-Cache-Why', cache_why)
	if want_quorum {
		infra.header_add_custom_logged(mut final_resp.header, 'X-ESV-Quorum-Reached', if quorum_reached {
			'true'
		} else {
			'false'
		})
	}
	return infra.apply_request_id_header(final_resp, active_req_id)
}
