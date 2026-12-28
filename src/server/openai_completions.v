module server

import cognition
import json2
import model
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

fn (h &Handler) default_chat_template(req_tpl string) string {
	if req_tpl.len > 0 {
		return req_tpl
	}
	if tk := h.tok {
		if tk.is_tekken() {
			return 'mistral_v15'
		}
	}
	return ''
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
					te_s := h.decode_logprob_token(te.token_id)
					te_bytes := encode_utf8_bytes_json(te_s)
					te_val := sanitize_f32(te.logprob)
					tsb.write_string('{"token":${jstr(te_s)},"logprob":${te_val:.6f},"bytes":${te_bytes}}')
				}
				tsb.write_u8(`]`)
				top_json = tsb.str()
			} else {
				top_json = '[{"token":${jstr(tok_s)},"logprob":${val:.6f},"bytes":${bytes_json}}]'
			}
		}
		sb.write_string('{"token":${jstr(tok_s)},"logprob":${val:.6f},"bytes":${bytes_json},"top_logprobs":${top_json}}')
	}
	sb.write_string(']}')
	return sb.str()
}

fn (mut h Handler) format_responses_logprobs_array_json(lps []TokenLogprob, top_n int) string {
	if lps.len == 0 {
		return '[]'
	}
	mut sb := strings.new_builder(lps.len * 96 + 4)
	sb.write_u8(`[`)
	for i, lp in lps {
		if i > 0 {
			sb.write_u8(`,`)
		}
		tok_s := h.decode_logprob_token(lp.token_id)
		bytes_json := encode_utf8_bytes_json(tok_s)
		val := sanitize_f32(lp.logprob)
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
					te_s := h.decode_logprob_token(te.token_id)
					te_bytes := encode_utf8_bytes_json(te_s)
					te_val := sanitize_f32(te.logprob)
					tsb.write_string('{"token":${jstr(te_s)},"logprob":${te_val:.6f},"bytes":${te_bytes}}')
				}
				tsb.write_u8(`]`)
				top_json = tsb.str()
			} else {
				top_json = '[{"token":${jstr(tok_s)},"logprob":${val:.6f},"bytes":${bytes_json}}]'
			}
		}
		sb.write_string('{"token":${jstr(tok_s)},"logprob":${val:.6f},"bytes":${bytes_json},"top_logprobs":${top_json}}')
	}
	sb.write_u8(`]`)
	return sb.str()
}

fn (mut h Handler) slice_real_logprobs_for_chunk(lps []TokenLogprob, cursor int, chunk_txt string, is_last bool) ([]TokenLogprob, int) {
	if lps.len == 0 || cursor >= lps.len {
		return []TokenLogprob{}, cursor
	}
	if is_last {
		return lps[cursor..].clone(), lps.len
	}
	mut take := h.encode_prompt(chunk_txt).len
	if take <= 0 {
		take = 1
	}
	end := if cursor + take < lps.len { cursor + take } else { lps.len }
	return lps[cursor..end].clone(), end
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
			if lp.top_tokens.len > 0 {
				limit := if top_n < lp.top_tokens.len { top_n } else { lp.top_tokens.len }
				tops_sb.write_u8(`{`)
				for ti := 0; ti < limit; ti++ {
					if ti > 0 {
						tops_sb.write_u8(`,`)
					}
					te := lp.top_tokens[ti]
					te_s := h.decode_logprob_token(te.token_id)
					te_val := sanitize_f32(te.logprob)
					tops_sb.write_string('${jstr(te_s)}:${te_val:.6f}')
				}
				tops_sb.write_u8(`}`)
			} else {
				tops_sb.write_string('{${jstr(tok_s)}:${val:.6f}}')
			}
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

fn with_grammar_src(base &RequestForwardExtras, grammar_src string) RequestForwardExtras {
	return RequestForwardExtras{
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
		grammar_src:            grammar_src
		checkpoint_positions:   base.checkpoint_positions
		image_spans:            base.image_spans
		weight_edits:           base.weight_edits
		override_prompt_ids:    base.override_prompt_ids
		has_loopcd_omega:       base.has_loopcd_omega
		loopcd_omega:           base.loopcd_omega
		has_loopcd_ref:         base.has_loopcd_ref
		loopcd_ref:             base.loopcd_ref
		return_progress:        base.return_progress
		return_timings:         base.return_timings
		cancel_epoch:           base.cancel_epoch
		request_id:             base.request_id
		capture:                base.capture
		is_disconnected:        base.is_disconnected
		on_keepalive:           base.on_keepalive
		on_progress:            base.on_progress
		guest_request:          base.guest_request
		sys_stash_key:          base.sys_stash_key
		sys_prompt_tokens:      base.sys_prompt_tokens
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

fn (mut h Handler) encode_chat_prompt_ids(msgs []tokenizer.ChatMessage, tools []tokenizer.ChatTool, enable_think bool, preserve_think bool, custom_tpl string, reasoning_effort string) []u32 {
	tok := h.tok or { return []u32{} }
	segs := tokenizer.render_chat_segments_with_effort(msgs, tools, enable_think, preserve_think,
		custom_tpl, reasoning_effort)
	return tok.encode_segments(segs)
}

fn with_capture_and_media(base &RequestForwardExtras, cap &JobCapture, mm_spans []model.ImageEmbedSpan, mm_ids []u32) RequestForwardExtras {
	return RequestForwardExtras{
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

struct NonstreamChatChoiceResult {
	content_str   string
	reason_str    string
	parsed_tcs    []cognition.ParsedToolCall
	tc_json_list  []string
	finish_reason string
}

fn process_nonstream_chat_choice(req_map map[string]json2.Any, msgs []tokenizer.ChatMessage, tools []tokenizer.ChatTool, deltas []cognition.StreamDelta, raw_finish string, req_id string, ci int, tool_choice_none bool, parallel_tool_calls bool) NonstreamChatChoiceResult {
	mut content_sb := strings.new_builder(256)
	mut reason_sb := strings.new_builder(256)
	mut tc_json_list := []string{}
	mut parsed_tcs := []cognition.ParsedToolCall{}
	call_pfx := if ci == 0 { 'call_${req_id}_' } else { 'call_${req_id}_${ci}_' }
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
			tc_json_list << encode_tool_call_json_with_schema(tc, idx, '${call_pfx}${idx}',
				find_tool_schema_json(tools, tc.name))
		}
	}
	mut content_str := content_sb.str()
	mut reason_str := reason_sb.str()
	mut finish_reason := raw_finish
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
				tc_json_list << encode_tool_call_json_with_schema(tc, idx, '${call_pfx}${idx}',
					find_tool_schema_json(tools, tc.name))
			}
		}
	}
	wd_c, wd_r, wd_tcs := apply_nonstream_wire_dialect(req_map, content_str, reason_str,
		tc_json_list.len == 0, tool_choice_none, parallel_tool_calls)
	content_str = wd_c
	reason_str = wd_r
	for tc in wd_tcs {
		idx := tc_json_list.len
		parsed_tcs << tc
		tc_json_list << encode_tool_call_json_with_schema(tc, idx, '${call_pfx}${idx}',
			find_tool_schema_json(tools, tc.name))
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

fn parse_sampler_params_effective(req_map map[string]json2.Any) cognition.SamplerParams {
	mut p := cognition.SamplerParams{}
	mut has_temp := false
	mut has_top_p := false
	mut has_top_k := false
	mut has_min_p := false
	if v := req_map['temperature'] {
		if f := parse_finite_f32_any(v) {
			p.temperature = f
			has_temp = true
		}
	}
	if v := req_map['top_p'] {
		if f := parse_finite_f32_any(v) {
			p.top_p = f
			has_top_p = true
		}
	}
	if 'top_p' !in req_map {
		if v := req_map['typical_p'] {
			if f := parse_finite_f32_any(v) {
				p.top_p = f
				has_top_p = true
			}
		}
	}
	if v := req_map['top_k'] {
		if n := parse_strict_int_any(v) {
			p.top_k = n
			has_top_k = true
		}
	}
	if v := req_map['min_p'] {
		if f := parse_finite_f32_any(v) {
			p.min_p = f
			has_min_p = true
		}
	}
	if v := req_map['repetition_penalty'] {
		if f := parse_finite_f32_any(v) {
			p.repetition_penalty = f
		}
	}
	if v := req_map['presence_penalty'] {
		if f := parse_finite_f32_any(v) {
			p.presence_penalty = f
		}
	}
	if v := req_map['frequency_penalty'] {
		if f := parse_finite_f32_any(v) {
			p.frequency_penalty = f
		}
	}
	if v := req_map['seed'] {
		if s := parse_strict_i64_any(v) {
			p.seed = s
		}
	}
	mut has_max_toks := false
	for mk in ['max_tokens', 'max_completion_tokens', 'max_new_tokens'] {
		if !has_max_toks {
			if v := req_map[mk] {
				if n := parse_strict_int_any(v) {
					p.max_tokens = n
					has_max_toks = true
				}
			}
		}
	}
	if s := req_map['stop'] {
		match s {
			string {
				if s.len > 0 {
					p.stop = [s]
				}
			}
			[]json2.Any {
				for item in s {
					st := item.str()
					if st.len > 0 {
						p.stop << st
					}
				}
			}
			else {}
		}
	}
	if bs := req_map['banned_strings'] {
		match bs {
			string {
				if bs.len > 0 && bs !in p.stop {
					p.stop << bs
				}
			}
			[]json2.Any {
				for item in bs {
					st := item.str()
					if st.len > 0 && st !in p.stop {
						p.stop << st
					}
				}
			}
			else {}
		}
	}
	model_hint := if mv := req_map['model'] {
		if mv is json2.Null { '' } else { mv.str() }
	} else {
		''
	}
	return cognition.resolve_effective_sampling(p, has_temp, has_top_p, has_top_k, has_min_p,
		model_hint, false, cognition.SamplerParams{})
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
		return err_resp(.bad_request, 'n must be in 1..16', 'invalid_n')
	}
	mut ban_eos := if bv := req_map['ban_eos_token'] {
		!(bv is json2.Null) && bv.bool()
	} else {
		false
	}
	logit_bias := h.parse_logit_bias_with_text(req_map)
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
	prog_hdr := header_get_custom_opt(req.header, 'X-ES-Include-Progress')
	return_progress := parse_return_progress_opt(req_map, prog_hdr)
	active_req_id := resolve_request_id(req)
	mut req_cap := &JobCapture{}
	parsed_extras := parse_request_budget_extras(req_map, logit_bias, want_logprobs, top_logprobs) or {
		return err_resp(.bad_request, err.msg(), 'invalid_request_error')
	}
	mut fwd_extras := with_capture_and_media(&parsed_extras,
		req_cap, []model.ImageEmbedSpan{}, []u32{})
	fwd_extras.request_id = active_req_id
	enable_think, preserve_think := resolve_endpoint_thinking_flags(req_map,
		cfg.default_enable_thinking, fwd_extras.reasoning_effort)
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
		code := if err.msg().starts_with('unsupported_feature:') {
			'unsupported_feature'
		} else {
			'invalid_multimodal_role'
		}
		return err_resp(.bad_request, err.msg(), code)
	}
	msgs, _ = cognition.canonicalize_chat_history(msgs, '')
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
							fwd_extras = with_grammar_src(&fwd_extras, gsrc)
						}
					}
				}
				'json_schema' {
					gsrc, verr_opt := validate_and_compile_response_format_grammar(rf_type, rfm)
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
		enable_think, preserve_think, custom_tpl, tokenizer.render_chat_prompt_with_effort(msgs,
			tools, enable_think, preserve_think, custom_tpl, fwd_extras.reasoning_effort)) or {
		return err_resp(.bad_request, err.msg(), 'invalid_request_error')
	}
	model.set_cjk_head_block_prompt(prompt)
	mut sys_prompt_toks := 0
	for m in msgs {
		if m.role == 'system' {
			sys_prompt_toks = h.encode_prompt(m.content).len
			break
		}
	}
	h.apply_request_guest_and_sys_policy(mut fwd_extras, req, h.encode_prompt(prompt).len,
		sys_prompt_toks, false)
	mut init_extras := fwd_extras
	if media.len > 0 {
		mm_ids, mm_spans := h.prepare_multimodal_tokens(prompt, media) or {
			return err_resp(.bad_request, 'Multimodal input error: ${err}', 'invalid_multimodal_input')
		}
		fwd_extras = with_capture_and_media(&fwd_extras, req_cap, mm_spans, mm_ids)
		init_extras = fwd_extras
	} else {
		seg_ids := h.encode_chat_prompt_ids(msgs, tools, enable_think, preserve_think, custom_tpl,
			fwd_extras.reasoning_effort)
		if seg_ids.len > 0 {
			init_extras = with_capture_and_media(&fwd_extras, req_cap, []model.ImageEmbedSpan{}, seg_ids)
		}
	}

	lb := eval_request_loop_breaker(mut h, msgs)
	if lb.action == 'hardstop' {
		return build_loop_hardstop_chat_resp(h.next_req_id('chatcmpl'), (req_map['model'] or { json2.Any(cfg.served_name) }).str(), stream, lb)
	}
	router := cognition.new_loop_router(cfg.loop_passes, cfg.loop_passes > 1)
	loop_dec := router.resolve(enable_think, req_loops, req_cd)

	deltas, mut prompt_toks, mut comp_toks, acc_pred, rej_pred, raw_finish_reason, esv_step, lps, _, cached_prefix := h.run_scheduled_request_with_cache(prompt,
		&params, loop_dec, ban_eos, tools_json, response_format_json, &init_extras)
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
				cd, _, cc, ca, cr, cf, _, clp, _ := h.run_scheduled_request_with_meta(prompt,
					&c_params, loop_dec, ban_eos, tools_json, response_format_json, &init_extras)
				if cf == 'overloaded' {
					return err_resp(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded')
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
			mut stream_parsed_tcs := []cognition.ParsedToolCall{}
			mut last_content_delta_idx := -1
			for di, d in c_deltas {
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
				repaired_tcs, repaired_content, rep := finalize_tool_calls_with_repair(stream_parsed_tcs,
					stream_content_sb.str(), c_fin, tools, recent_tool_hist)
				if rep {
					any_rep = true
					stream_content_repaired = repaired_content
					stream_parsed_tcs = repaired_tcs.clone()
				}
			}
			raw_stream_text := if any_rep {
				stream_content_repaired
			} else {
				stream_content_sb.str()
			}
			guarded_stream_text, stream_guard := h.apply_output_security_guards(req_map,
				'/v1/chat/completions', prompt, raw_stream_text, stream_parsed_tcs, c_fin)
			if stream_guard.markdown_flagged {
				any_rep = true
				stream_content_repaired = guarded_stream_text
			}
			mut tool_idx := 0
			mut lp_cursor := 0
			for di, d in c_deltas {
				if d.reasoning.len > 0 {
					sb.write_string('${chunk_pfx}{"index":${ci},"delta":{"reasoning_content":${jstr(d.reasoning)},"reasoning":${jstr(d.reasoning)}},"finish_reason":null}]}\n\n')
				}
				if !any_rep && d.content.len > 0 {
					mut lp_part := ''
					if want_logprobs {
						mut step_lps, next_cur := h.slice_real_logprobs_for_chunk(c_lps, lp_cursor, d.content, di == last_content_delta_idx)
						lp_cursor = next_cur
						if step_lps.len == 0 && c_lps.len == 0 && h.opts.infer_fn != none {
							step_lps = h.synthesize_logprobs_for_text(d.content)
						}
						if step_lps.len > 0 {
							lp_part = ',"logprobs":${h.format_chat_logprobs_json(step_lps, top_logprobs)}'
						}
					}
					sb.write_string('${chunk_pfx}{"index":${ci},"delta":{"content":${jstr(d.content)}}${lp_part},"finish_reason":null}]}\n\n')
				}
			}
			if any_rep && stream_content_repaired.len > 0 {
				mut lp_part := ''
				if want_logprobs {
					mut step_lps, next_cur := h.slice_real_logprobs_for_chunk(c_lps, lp_cursor, stream_content_repaired, true)
					lp_cursor = next_cur
					if step_lps.len == 0 && c_lps.len == 0 && h.opts.infer_fn != none {
						step_lps = h.synthesize_logprobs_for_text(stream_content_repaired)
					}
					if step_lps.len > 0 {
						lp_part = ',"logprobs":${h.format_chat_logprobs_json(step_lps, top_logprobs)}'
					}
				}
				sb.write_string('${chunk_pfx}{"index":${ci},"delta":{"content":${jstr(stream_content_repaired)}}${lp_part},"finish_reason":null}]}\n\n')
			}
			for tc in stream_parsed_tcs {
				if !parallel_tool_calls && tool_idx >= 1 {
					break
				}
				call_id := 'call_${req_id}_${ci}_${tool_idx}'
				tc_json := encode_tool_call_json_with_schema(tc, tool_idx, call_id,
					find_tool_schema_json(tools, tc.name))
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
			sb.write_string('${chunk_pfx}{"index":${ci},"delta":{},"finish_reason":${jstr(eff_finish)}}]}\n\n')
		}
		if include_usage {
			total_toks := prompt_toks + total_comp_s
			sb.write_string('${chunk_pfx}],"usage":{"prompt_tokens":${prompt_toks},"prompt_tokens_details":{"cached_tokens":${cached_prefix}},"completion_tokens":${total_comp_s},"total_tokens":${total_toks},"accepted_prediction_tokens":${total_acc_s},"rejected_prediction_tokens":${total_rej_s},"loop_passes":${loop_dec.passes}},"timings":${req_cap.timings.to_json()}}\n\n')
		}
		sb.write_string('data: [DONE]\n\n')
		budget := h.compute_budget_for_request(prompt_toks, &params, enable_think, &fwd_extras)
		mut stream_resp := with_budget_headers(with_step_header(text_resp(.ok, 'text/event-stream',
			sb.str()), esv_step), budget)
		if fwd_extras.reasoning_effort == 'auto' || fwd_extras.reasoning_effort == 'adaptive' {
			header_add_custom_logged(mut stream_resp.header, 'X-ESV-Adaptive-Think', 'true')
		}
		kv_keep_s := should_keep_decoded_stream(req_cap.first_forced_at, finish_reason)
		header_add_custom_logged(mut stream_resp.header, 'X-ESV-KV-Prefix-Preserved', if kv_keep_s {
			'true'
		} else {
			'false'
		})
		return apply_request_id_header(stream_resp, active_req_id)
	}

	tool_choice_none := is_openai_tool_choice_none(req_map)
	wire_dialect := cognition.parse_wire_dialect(if wd := req_map['wire_dialect'] {
		if wd is json2.Null { '' } else { wd.str() }
	} else {
		''
	})
	c0 := process_nonstream_chat_choice(req_map, msgs, tools, deltas, finish_reason, req_id, 0,
		tool_choice_none, parallel_tool_calls)
	mut content_str := c0.content_str
	mut reason_str := c0.reason_str
	mut parsed_tcs := c0.parsed_tcs.clone()
	mut tc_json_list := c0.tc_json_list.clone()
	finish_reason = c0.finish_reason
	content_str, reason_str, finish_reason, prompt_toks, comp_toks = h.maybe_run_chat_server_tools(msgs, tools, enable_think, preserve_think, custom_tpl, &params, loop_dec, ban_eos, tools_json, response_format_json, &fwd_extras, req_id, content_str, reason_str, mut parsed_tcs, mut tc_json_list, finish_reason, prompt_toks, comp_toks)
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
			qd, _, qc, _, _, qfin, _, _, _ := h.run_scheduled_request_with_meta(prompt, &q_params,
				loop_dec, ban_eos, tools_json, response_format_json, &init_extras)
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
		mut chosen_idx := qres.selected_index
		if !qres.quorum_reached && qsamples.len >= 2 {
			mut mbr_cands := []string{cap: qsamples.len}
			for qs in qsamples {
				mbr_cands << qs.text
			}
			mbr_res := cognition.mbr_select_candidate(mbr_cands, .f1)
			if mbr_res.selected_index >= 0 && mbr_res.selected_index < qsamples.len {
				chosen_idx = mbr_res.selected_index
			}
		}
		if chosen_idx >= 0 && chosen_idx < qsamples.len {
			winner := qsamples[chosen_idx]
			content_str = winner.text
			parsed_tcs = winner.tool_calls
			tc_json_list = []string{}
			for idx, tc in parsed_tcs {
				tc_json_list << encode_tool_call_json(tc, idx, 'call_${req_id}_q_${idx}')
			}
		}
	}
	guarded_content, out_guard := h.apply_output_security_guards(req_map, '/v1/chat/completions',
		prompt, content_str, parsed_tcs, finish_reason)
	content_str = guarded_content
	guarded_reason, reason_guard := h.apply_output_security_guards(req_map, '/v1/chat/completions',
		prompt, reason_str, []cognition.ParsedToolCall{}, finish_reason)
	reason_str = guarded_reason
	if response_format_json.trim_space().len > 0 && parsed_tcs.len == 0 && finish_reason != 'length' {
		req_schema, bad_rf := response_format_requires_json_schema(response_format_json)
		if bad_rf || (req_schema
			&& !validate_structured_json_schema_response(response_format_json, content_str, h.vocab_strs)) {
			return err_resp(.unprocessable_entity, 'Structured output failed json_schema validation',
				'schema_validation_failed')
		}
	}
	audit_res := cognition.audit_before_submit(content_str, parsed_tcs, false)
	audit_ok := audit_res.passed && out_guard.audit_passed && reason_guard.audit_passed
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
	lp0_field := if want_logprobs {
		',"logprobs":${h.format_chat_logprobs_json(eff_lps0, top_logprobs)}'
	} else {
		''
	}
	choices_json << '{"index":0,"message":${msg_sb.str()}${lp0_field},"finish_reason":${jstr(finish_reason)}}'
	for ci := 1; ci < n_choices; ci++ {
		mut c_params := params
		if c_params.seed >= 0 {
			c_params.seed += i64(ci)
		}
		c_deltas, _, c_comp, c_acc, c_rej, c_fin, _, c_lps, _ := h.run_scheduled_request_with_meta(prompt,
			&c_params, loop_dec, ban_eos, tools_json, response_format_json, &init_extras)
		if c_fin == 'overloaded' {
			return err_resp(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded')
		}
		total_comp_toks += c_comp
		total_acc_pred += c_acc
		total_rej_pred += c_rej
		cp := process_nonstream_chat_choice(req_map, msgs, tools, c_deltas, c_fin, req_id, ci,
			tool_choice_none, parallel_tool_calls)
		c_content_str, _ := h.apply_output_security_guards(req_map, '/v1/chat/completions', prompt,
			cp.content_str, cp.parsed_tcs, cp.finish_reason)
		c_reason_str, _ := h.apply_output_security_guards(req_map, '/v1/chat/completions', prompt,
			cp.reason_str, []cognition.ParsedToolCall{}, cp.finish_reason)
		c_tcs := cp.tc_json_list
		c_eff_fin := cp.finish_reason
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
		lpc_field := if want_logprobs {
			',"logprobs":${h.format_chat_logprobs_json(eff_lpsc, top_logprobs)}'
		} else {
			''
		}
		choices_json << '{"index":${ci},"message":${c_msg.str()}${lpc_field},"finish_reason":${jstr(c_eff_fin)}}'
	}
	total_toks := prompt_toks + total_comp_toks
	plp_field := if fwd_extras.prompt_logprobs_n > 0 {
		',"prompt_logprobs":${h.format_prompt_logprobs_json(req_cap.prompt_logprobs)}'
	} else {
		''
	}
	body := '{"id":${jstr(req_id)},"object":"chat.completion","created":${created},"model":${jstr(model_name)},"choices":[${choices_json.join(',')}],"usage":{"prompt_tokens":${prompt_toks},"prompt_tokens_details":{"cached_tokens":${cached_prefix}},"completion_tokens":${total_comp_toks},"total_tokens":${total_toks},"accepted_prediction_tokens":${total_acc_pred},"rejected_prediction_tokens":${total_rej_pred},"loop_passes":${loop_dec.passes}},"timings":${req_cap.timings.to_json()}${plp_field}}'
	budget := h.compute_budget_for_request(prompt_toks, &params, enable_think, &fwd_extras)
	mut final_resp := with_budget_headers(with_step_header(json_resp(.ok, body), esv_step), budget)
	header_add_custom_logged(mut final_resp.header, 'X-ESV-Audit-Passed', if audit_ok {
		'true'
	} else {
		'false'
	})
	if fwd_extras.reasoning_effort == 'auto' || fwd_extras.reasoning_effort == 'adaptive' {
		header_add_custom_logged(mut final_resp.header, 'X-ESV-Adaptive-Think', 'true')
	}
	kv_keep := should_keep_decoded_stream(req_cap.first_forced_at, finish_reason)
	header_add_custom_logged(mut final_resp.header, 'X-ESV-KV-Prefix-Preserved', if kv_keep {
		'true'
	} else {
		'false'
	})
	if enable_think && params.max_tokens > 0 {
		ans_limit := cognition.effective_answer_token_limit(params.max_tokens, 0)
		header_add_custom_logged(mut final_resp.header, 'X-ESV-Answer-Token-Limit', ans_limit.str())
	}
	cache_why := compute_cache_why(cached_prefix, prompt_toks, if cached_prefix > 0 {
		'vram'
	} else {
		'miss'
	},
		false, false)
	header_add_custom_logged(mut final_resp.header, 'X-ESV-Cache-Why', cache_why)
	if want_quorum {
		header_add_custom_logged(mut final_resp.header, 'X-ESV-Quorum-Reached', if quorum_reached {
			'true'
		} else {
			'false'
		})
	}
	return apply_request_id_header(final_resp, active_req_id)
}
