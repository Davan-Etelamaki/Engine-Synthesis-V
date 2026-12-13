module server

import cognition
import crypto.sha256
import json2
import math
import model
import multimodal
import net
import net.http
import strconv
import strings
import tokenizer

// ===== Native Anthropic POST /v1/messages =====

fn anthropic_thinking_signature(msg_id string, thinking_text string) string {
	return sha256.hexhash('${msg_id}:${thinking_text}')
}

fn is_anthropic_tool_choice_none(req_map map[string]json2.Any) bool {
	tc_any := req_map['tool_choice'] or { return false }
	match tc_any {
		string {
			return tc_any.trim_space().to_lower() == 'none'
		}
		json2.Null {
			return false
		}
		else {
			tcm := tc_any.as_map()
			return (tcm['type'] or { json2.Any('') }).str().trim_space().to_lower() == 'none'
		}
	}
}

fn apply_anthropic_tool_choice(req_map map[string]json2.Any, mut tools []tokenizer.ChatTool, mut msgs []tokenizer.ChatMessage) !bool {
	mut allow_parallel := true
	if ptc := req_map['parallel_tool_calls'] {
		if !(ptc is json2.Null) && !ptc.bool() {
			allow_parallel = false
		}
	}
	tc_any := req_map['tool_choice'] or { return allow_parallel }
	match tc_any {
		json2.Null {}
		string {
			mode := tc_any.trim_space().to_lower()
			match mode {
				'none' {
					tools = []tokenizer.ChatTool{}
				}
				'auto', '' {}
				'any', 'required' {
					if tools.len == 0 {
						return error('tool_choice `${mode}` requires at least one tool')
					}
					msgs << tokenizer.ChatMessage{
						role:    'system'
						content: 'You MUST call one of the provided tools.'
					}
				}
				else {
					return error('Unsupported tool_choice: ${tc_any}')
				}
			}
		}
		else {
			tcm := tc_any.as_map()
			if dptu := tcm['disable_parallel_tool_use'] {
				if !(dptu is json2.Null) && dptu.bool() {
					allow_parallel = false
				}
			}
			ttype := (tcm['type'] or { json2.Any('auto') }).str().trim_space().to_lower()
			match ttype {
				'auto', '' {}
				'none' {
					tools = []tokenizer.ChatTool{}
				}
				'any', 'required' {
					if tools.len == 0 {
						return error('tool_choice `${ttype}` requires at least one tool')
					}
					msgs << tokenizer.ChatMessage{
						role:    'system'
						content: 'You MUST call one of the provided tools.'
					}
				}
				'tool', 'function' {
					mut fn_name := (tcm['name'] or { json2.Any('') }).str().trim_space()
					if fn_name.len == 0 {
						if fn_any := tcm['function'] {
							fn_name = (fn_any.as_map()['name'] or { json2.Any('') }).str().trim_space()
						}
					}
					if fn_name.len == 0 {
						return error('tool_choice of type `${ttype}` requires `name`')
					}
					mut filtered := []tokenizer.ChatTool{}
					for t in tools {
						if t.function.name == fn_name {
							filtered << t
						}
					}
					if filtered.len == 0 {
						return error('tool_choice tool `${fn_name}` not found in tools')
					}
					tools = filtered.clone()
					msgs << tokenizer.ChatMessage{
						role:    'system'
						content: 'You MUST call the tool `${fn_name}`.'
					}
				}
				else {
					return error('Unsupported tool_choice type: ${ttype}')
				}
			}
		}
	}
	return allow_parallel
}

fn anthropic_err_resp(status http.Status, err_type string, msg string) http.Response {
	mut retry_s := 0
	if status == .service_unavailable || err_type == 'overloaded_error' {
		retry_s = 1
	} else if status == .too_many_requests || err_type == 'rate_limit_error' {
		retry_s = 2
	}
	return ApiError{
		status:        status
		err_type:      err_type
		code:          err_type
		message:       msg
		retry_after_s: retry_s
	}.to_anthropic_response()
}

// ===== D1-10: Anthropic output_config.format / output_format JSON Schema Extraction =====

fn parse_anthropic_output_config(req_map map[string]json2.Any) !(string, string, string) {
	mut fmt_any := json2.Any(json2.Null{})
	mut has_fmt := false
	if oc := req_map['output_config'] {
		if !(oc is json2.Null) {
			ocm := match oc {
				map[string]json2.Any { oc }
				else { return error('output_config must be an object') }
			}
			if fv := ocm['format'] {
				if !(fv is json2.Null) {
					fmt_any = fv
					has_fmt = true
				}
			}
		}
	}
	if !has_fmt {
		if of := req_map['output_format'] {
			if !(of is json2.Null) {
				fmt_any = of
				has_fmt = true
			}
		}
	}
	if !has_fmt {
		return '', '', ''
	}
	fm := match fmt_any {
		map[string]json2.Any { fmt_any }
		else { return error('output_config.format must be an object') }
	}
	ftype := (fm['type'] or { json2.Any('text') }).str().trim_space().to_lower()
	match ftype {
		'text', '' {
			return '', '', ''
		}
		'json_object' {
			return 'Respond with a valid JSON object only.', '{"type":"json_object"}', cognition.json_object_gbnf_src()
		}
		'json_schema' {
			schema_any := fm['schema'] or {
				if js := fm['json_schema'] {
					jsm := js.as_map()
					jsm['schema'] or { js }
				} else {
					return error('output_config.format of type `json_schema` requires `schema`')
				}
			}
			if !(schema_any is map[string]json2.Any) {
				return error('output_config.format.schema must be a JSON object')
			}
			schema_str := schema_any.json_str()
			vres := cognition.validate_json_schema_grammar(schema_str, cognition.GrammarLimits{})
			if !vres.ok {
				return error(vres.err.message)
			}
			gbnf_src := cognition.compile_json_schema_to_gbnf_src(schema_str) or {
				return error('Invalid output_config.format.schema: ${err}')
			}
			norm_rf := '{"type":"json_schema","json_schema":{"name":"anthropic_output","schema":${schema_str}}}'
			return 'Respond with valid JSON conforming to this schema: ${schema_str}', norm_rf, gbnf_src
		}
		else {
			return error('Unsupported output_config.format.type: ${ftype}')
		}
	}
}

fn anthropic_tools_to_template_json(tools []tokenizer.ChatTool) string {
	if tools.len == 0 {
		return ''
	}
	mut items := []string{cap: tools.len}
	for t in tools {
		params := if t.function.parameters.trim_space().len > 0 {
			t.function.parameters
		} else {
			'{}'
		}
		items << '{"type":"function","function":{"name":${jstr(t.function.name)},"description":${jstr(t.function.description)},"parameters":${params}}}'
	}
	return '[${items.join(',')}]'
}

fn parse_anthropic_tool_result_blocks(v json2.Any, mut media []MediaAttachment) string {
	match v {
		string {
			return v
		}
		[]json2.Any {
			mut sb := strings.new_builder(128)
			for item in v {
				match item {
					string {
						sb.write_string(item)
					}
					else {
						bm := item.as_map()
						btype := (bm['type'] or { json2.Any('text') }).str()
						if btype == 'text' {
							sb.write_string((bm['text'] or { json2.Any('') }).str())
						} else if att := extract_media_attachment(bm) {
							midx := media.len
							media << att
							sb.write_string('<|esv_media_${midx}|>')
						}
					}
				}
			}
			return sb.str()
		}
		else {
			return v.str()
		}
	}
}

fn parse_anthropic_text_blocks(v json2.Any) string {
	match v {
		string {
			return v
		}
		[]json2.Any {
			mut sb := strings.new_builder(128)
			for item in v {
				match item {
					string {
						sb.write_string(item)
					}
					else {
						bm := item.as_map()
						btype := (bm['type'] or { json2.Any('text') }).str()
						if btype == 'text' {
							sb.write_string((bm['text'] or { json2.Any('') }).str())
						}
					}
				}
			}
			return sb.str()
		}
		else {
			return v.str()
		}
	}
}

fn parse_anthropic_tools(req_map map[string]json2.Any) []tokenizer.ChatTool {
	mut out := []tokenizer.ChatTool{}
	tools_any := req_map['tools'] or { return out }
	for item in tools_any.as_array() {
		tm := item.as_map()
		name := (tm['name'] or { json2.Any('') }).str()
		if name.len == 0 {
			continue
		}
		desc := (tm['description'] or { json2.Any('') }).str()
		params_str := if p := tm['input_schema'] { p.json_str() } else { '{}' }
		out << tokenizer.ChatTool{
			tool_type: 'function'
			function:  tokenizer.ChatToolFunction{
				name:        name
				description: desc
				parameters:  params_str
			}
		}
	}
	return out
}

fn has_ephemeral_cache_control(m map[string]json2.Any) bool {
	if cc := m['cache_control'] {
		ccm := cc.as_map()
		return (ccm['type'] or { json2.Any('') }).str().trim_space().to_lower() == 'ephemeral'
	}
	return false
}

fn parse_anthropic_messages_full(req_map map[string]json2.Any) ([]tokenizer.ChatMessage, []MediaAttachment, []int) {
	mut msgs := []tokenizer.ChatMessage{}
	mut media := []MediaAttachment{}
	mut ckpt_msg_idxs := []int{}
	if sys_any := req_map['system'] {
		mut sys_has_cc := false
		if sys_any is []json2.Any {
			for item in sys_any {
				if item is map[string]json2.Any {
					if has_ephemeral_cache_control(item) {
						sys_has_cc = true
					}
				}
			}
		}
		sys_txt := parse_anthropic_text_blocks(sys_any)
		if sys_txt.len > 0 {
			msgs << tokenizer.ChatMessage{
				role:    'system'
				content: sys_txt
			}
			if sys_has_cc {
				ckpt_msg_idxs << msgs.len
			}
		}
	}
	msgs_any := (req_map['messages'] or { json2.Any([]json2.Any{}) }).as_array()
	for item in msgs_any {
		mm := item.as_map()
		role := (mm['role'] or { json2.Any('user') }).str()
		mut msg_has_cc := has_ephemeral_cache_control(mm)
		c_any := mm['content'] or { json2.Any('') }
		match c_any {
			string {
				msgs << tokenizer.ChatMessage{
					role:    role
					content: c_any
				}
			}
			[]json2.Any {
				mut text_sb := strings.new_builder(128)
				mut reason_sb := strings.new_builder(64)
				mut tcalls := []tokenizer.ChatToolCall{}
				mut tool_results := []tokenizer.ChatMessage{}
				for block in c_any {
					match block {
						string {
							text_sb.write_string(block)
						}
						else {
							bm := block.as_map()
							if has_ephemeral_cache_control(bm) {
								msg_has_cc = true
							}
							btype := (bm['type'] or { json2.Any('text') }).str()
							match btype {
								'text' {
									text_sb.write_string((bm['text'] or { json2.Any('') }).str())
								}
								'thinking' {
									reason_sb.write_string((bm['thinking'] or { json2.Any('') }).str())
								}
								'redacted_thinking' {}
								'tool_use' {
									inp_val := bm['input'] or { json2.Any(map[string]json2.Any{}) }
									args_str := match inp_val {
										string { inp_val }
										else { inp_val.json_str() }
									}
									tcalls << tokenizer.ChatToolCall{
										id:        (bm['id'] or { json2.Any('') }).str()
										call_type: 'function'
										name:      (bm['name'] or { json2.Any('') }).str()
										arguments: args_str
									}
								}
								'tool_result' {
									tr_id := (bm['tool_use_id'] or { json2.Any('') }).str()
									tr_raw := if trc := bm['content'] {
										parse_anthropic_tool_result_blocks(trc, mut media)
									} else {
										''
									}
									is_err := if ie := bm['is_error'] { !(ie is json2.Null) && ie.bool() } else { false }
									tr_content := if is_err {
										if tr_raw.len > 0 { '[tool_error] ${tr_raw}' } else { '[tool_error]' }
									} else {
										tr_raw
									}
									tool_results << tokenizer.ChatMessage{
										role:         'tool'
										content:      tr_content
										tool_call_id: tr_id
									}
								}
								else {
									if att := extract_media_attachment(bm) {
										midx := media.len
										media << att
										text_sb.write_string('<|esv_media_${midx}|>')
									}
								}
							}
						}
					}
				}
				if text_sb.len > 0 || reason_sb.len > 0 || tcalls.len > 0 || tool_results.len == 0 {
					msgs << tokenizer.ChatMessage{
						role:              role
						content:           text_sb.str()
						reasoning_content: reason_sb.str()
						tool_calls:        tcalls
					}
				}
				for tr in tool_results {
					msgs << tr
				}
			}
			else {
				msgs << tokenizer.ChatMessage{
					role:    role
					content: c_any.str()
				}
			}
		}
		if msg_has_cc {
			ckpt_msg_idxs << msgs.len
		}
	}
	return msgs, media, ckpt_msg_idxs
}

fn (mut h Handler) compute_anthropic_checkpoints(msgs []tokenizer.ChatMessage, tools []tokenizer.ChatTool, enable_think bool, ckpt_msg_idxs []int) []int {
	if ckpt_msg_idxs.len == 0 {
		return []int{}
	}
	mut positions := []int{cap: ckpt_msg_idxs.len}
	for count in ckpt_msg_idxs {
		if count <= 0 || count > msgs.len {
			continue
		}
		sub_prompt := tokenizer.render_chat_prompt(msgs[..count], tools, enable_think, false, '')
		tok_pos := h.encode_prompt(sub_prompt).len
		if tok_pos > 0 && tok_pos !in positions {
			positions << tok_pos
		}
	}
	return positions
}

fn has_non_empty_anthropic_messages(req_map map[string]json2.Any) bool {
	if msgs_any := req_map['messages'] {
		if msgs_any is []json2.Any {
			return msgs_any.len > 0
		}
	}
	return false
}

fn resolve_anthropic_enable_thinking(req_map map[string]json2.Any, default_mode string) bool {
	mode := default_mode.trim_space().to_lower()
	mut enable_think := mode != 'false' && mode != 'off'
	if et := req_map['enable_thinking'] {
		if !(et is json2.Null) {
			enable_think = et.bool()
		}
	}
	if ctk := req_map['chat_template_kwargs'] {
		if ctk is map[string]json2.Any {
			if et := (ctk as map[string]json2.Any)['enable_thinking'] {
				if !(et is json2.Null) {
					enable_think = et.bool()
				}
			}
		}
	}
	if th := req_map['thinking'] {
		if !(th is json2.Null) {
			thm := th.as_map()
			th_type := (thm['type'] or { json2.Any('') }).str().trim_space().to_lower()
			if th_type == 'enabled' || th_type == 'adaptive' {
				enable_think = true
			} else if th_type == 'disabled' {
				enable_think = false
			}
		}
	}
	return enable_think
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
	mut msgs, media, ckpt_idxs := parse_anthropic_messages_full(req_map)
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

	enable_think := resolve_anthropic_enable_thinking(req_map, cfg.default_enable_thinking)
	_, _, preserve_think := resolve_thinking_template_flags(req_map, enable_think)
	prompt := tokenizer.render_chat_prompt(msgs, tools, enable_think, preserve_think, '')
	_, ext_rf_json := extract_template_json(req_map)
	response_format_json := if out_rf_json.len > 0 { out_rf_json } else { ext_rf_json }
	tools_json := anthropic_tools_to_template_json(tools)
	lb := eval_request_loop_breaker(mut h, msgs)
	if lb.action == 'hardstop' {
		return build_loop_hardstop_anthropic_resp(h.next_req_id('msg'), (req_map['model'] or { json2.Any(cfg.served_name) }).str(), lb)
	}
	router := cognition.new_loop_router(cfg.loop_passes, cfg.loop_passes > 1)
	loop_dec := router.resolve(enable_think, 0, ?bool(none))

	mut fwd_extras := parse_request_budget_extras(req_map, map[int]f32{}, false, 0)
	if fwd_extras.grammar_src.len == 0 && out_gbnf_src.len > 0 {
		fwd_extras = with_grammar_src(fwd_extras, out_gbnf_src)
	}
	if fwd_extras.grammar_src.len > 0 {
		_ = cognition.parse_gbnf(fwd_extras.grammar_src) or {
			return anthropic_err_resp(.bad_request, 'invalid_request_error', 'Invalid GBNF grammar: ${err}')
		}
	}
	ckpt_positions := h.compute_anthropic_checkpoints(msgs, tools, enable_think, ckpt_idxs)
	mut mm_ids := []u32{}
	mut mm_spans := []model.ImageEmbedSpan{}
	if media.len > 0 {
		mm_ids, mm_spans = h.prepare_multimodal_tokens(prompt, media) or {
			return anthropic_err_resp(.bad_request, 'invalid_request_error', 'Multimodal input error: ${err}')
		}
	}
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
			capture:                fwd_extras.capture
			is_disconnected:        fwd_extras.is_disconnected
			on_keepalive:           fwd_extras.on_keepalive
			on_progress:            fwd_extras.on_progress
		}
	}
	deltas, mut prompt_toks, mut comp_toks, _acc_pred, _rej_pred, finish_reason, esv_step, _, matched_stop, cached_prefix := h.run_scheduled_request_with_cache(prompt,
		params, loop_dec, false, tools_json, response_format_json, fwd_extras)
	if finish_reason == 'overloaded' {
		return anthropic_err_resp(.service_unavailable, 'overloaded_error', 'Scheduler queue/batch capacity exceeded')
	}

	msg_id := h.next_hex_id('msg')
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

	if stream {
		mut sb := strings.new_builder(2048)
		sse_named_event(mut sb, 'message_start', '{"type":"message_start","message":{"id":${jstr(msg_id)},"type":"message","role":"assistant","content":[],"model":${jstr(model_name)},"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":${prompt_toks},"cache_read_input_tokens":${cache_read_toks},"cache_creation_input_tokens":${cache_create_toks},"output_tokens":0}}}')
		mut blk_idx := 0
		mut blk_type := ''
		mut tool_idx := 0
		mut think_acc := strings.new_builder(128)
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
							sig := anthropic_thinking_signature(msg_id, think_acc.str())
							sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${blk_idx},"delta":{"type":"signature_delta","signature":${jstr(sig)}}}')
						}
						sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${blk_idx}}')
						blk_idx++
					}
					sse_named_event(mut sb, 'content_block_start', '{"type":"content_block_start","index":${blk_idx},"content_block":{"type":"text","text":""}}')
					blk_type = 'text'
				}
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
						sig := anthropic_thinking_signature(msg_id, think_acc.str())
						sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${blk_idx},"delta":{"type":"signature_delta","signature":${jstr(sig)}}}')
					}
					sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${blk_idx}}')
					blk_idx++
					blk_type = ''
				}
				mut arg_keys := tc.args.keys()
				arg_keys.sort()
				mut args_sb := strings.new_builder(128)
				args_sb.write_string('{')
				for i, k in arg_keys {
					if i > 0 {
						args_sb.write_string(',')
					}
					v := tc.args[k] or { '' }
					args_sb.write_string('${jstr(k)}:${encode_json_typed_value(v)}')
				}
				args_sb.write_string('}')
				tu_id := 'toolu_${msg_id}_${tool_idx}'
				tool_idx++
				sse_named_event(mut sb, 'content_block_start', '{"type":"content_block_start","index":${blk_idx},"content_block":{"type":"tool_use","id":${jstr(tu_id)},"name":${jstr(tc.name)},"input":{}}}')
				sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${blk_idx},"delta":{"type":"input_json_delta","partial_json":${jstr(args_sb.str())}}}')
				sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${blk_idx}}')
				blk_idx++
			}
		}
		if blk_type.len > 0 {
			if blk_type == 'thinking' {
				sig := anthropic_thinking_signature(msg_id, think_acc.str())
				sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${blk_idx},"delta":{"type":"signature_delta","signature":${jstr(sig)}}}')
			}
			sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${blk_idx}}')
		}
		sse_named_event(mut sb, 'message_delta', '{"type":"message_delta","delta":{"stop_reason":${jstr(stop_reason)},"stop_sequence":${stop_seq_json}},"usage":{"output_tokens":${comp_toks}}}')
		sse_named_event(mut sb, 'message_stop', '{"type":"message_stop"}')
		budget := h.compute_budget_for_request(prompt_toks, params, enable_think, fwd_extras)
		return with_budget_headers(with_step_header(text_resp(.ok, 'text/event-stream', sb.str()), esv_step), budget)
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
	anth_text, anth_reason, stop_reason, prompt_toks, comp_toks = h.maybe_run_anthropic_server_tools(msgs, tools, enable_think, params, loop_dec, tools_json, response_format_json, fwd_extras, msg_id, anth_text, anth_reason, mut anth_parsed_tcs, stop_reason, prompt_toks, comp_toks)
	if anth_reason.len > 0 {
		sig := anthropic_thinking_signature(msg_id, anth_reason)
		content_blocks << '{"type":"thinking","thinking":${jstr(anth_reason)},"signature":${jstr(sig)}}'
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
		mut arg_keys := tc.args.keys()
		arg_keys.sort()
		mut args_sb := strings.new_builder(128)
		args_sb.write_string('{')
		for i, k in arg_keys {
			if i > 0 {
				args_sb.write_string(',')
			}
			v := tc.args[k] or { '' }
			args_sb.write_string('${jstr(k)}:${encode_json_typed_value(v)}')
		}
		args_sb.write_string('}')
		content_blocks << '{"type":"tool_use","id":${jstr('toolu_${msg_id}_${tool_idx}')},"name":${jstr(tc.name)},"input":${args_sb.str()}}'
		tool_idx++
	}
	anth_audit := cognition.audit_before_submit(anth_text, anth_parsed_tcs, false)
	body := '{"id":${jstr(msg_id)},"type":"message","role":"assistant","content":[${content_blocks.join(',')}],"model":${jstr(model_name)},"stop_reason":${jstr(stop_reason)},"stop_sequence":${stop_seq_json},"usage":{"input_tokens":${prompt_toks},"cache_read_input_tokens":${cache_read_toks},"cache_creation_input_tokens":${cache_create_toks},"output_tokens":${comp_toks}}}'
	budget := h.compute_budget_for_request(prompt_toks, params, enable_think, fwd_extras)
	mut anth_resp := with_budget_headers(with_step_header(json_resp(.ok, body), esv_step), budget)
	anth_resp.header.add_custom('X-ESV-Audit-Passed', if anth_audit.passed { 'true' } else { 'false' }) or {}
	return anth_resp
}

fn (mut h Handler) stream_anthropic_messages(req http.Request, mut conn net.TcpConn) {
	raw_req_map := decode_json_object(req.data) or {
		write_http_response(mut conn, anthropic_err_resp(.bad_request, 'invalid_request_error', 'Invalid JSON body'), false) or {}
		return
	}
	h.stream_anthropic_messages_map(unpack_extra_body(raw_req_map), mut conn)
}

fn (mut h Handler) stream_anthropic_messages_map(raw_map map[string]json2.Any, mut conn net.TcpConn) {
	mut req_map := unpack_extra_body(raw_map)
	h.prepare_server_tools_and_guards(mut req_map, 'anthropic', '/v1/messages')
	cfg := h.cfg_store.snapshot()

	if !has_non_empty_anthropic_messages(req_map) {
		write_http_response(mut conn, anthropic_err_resp(.bad_request, 'invalid_request_error', 'messages must be a non-empty array'), false) or {}
		return
	}
	mut msgs, media, ckpt_idxs := parse_anthropic_messages_full(req_map)
	mut tools := cognition.canonicalize_tools(parse_anthropic_tools(req_map))
	allow_parallel_tools := apply_anthropic_tool_choice(req_map, mut tools, mut msgs) or {
		write_http_response(mut conn, anthropic_err_resp(.bad_request, 'invalid_request_error', err.msg()), false) or {}
		return
	}
	out_sys_inst, out_rf_json, out_gbnf_src := parse_anthropic_output_config(req_map) or {
		write_http_response(mut conn, anthropic_err_resp(.bad_request, 'invalid_request_error', err.msg()), false) or {}
		return
	}
	if out_sys_inst.len > 0 {
		msgs << tokenizer.ChatMessage{
			role:    'system'
			content: out_sys_inst
		}
	}
	_, _, _, _ := parse_loopcd_overrides(req_map) or {
		write_http_response(mut conn, anthropic_err_resp(.bad_request, 'invalid_request_error', err.msg()), false) or {}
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
	enable_think := resolve_anthropic_enable_thinking(req_map, cfg.default_enable_thinking)
	_, _, preserve_think := resolve_thinking_template_flags(req_map, enable_think)
	prompt := tokenizer.render_chat_prompt(msgs, tools, enable_think, preserve_think, '')
	_, ext_rf_json := extract_template_json(req_map)
	response_format_json := if out_rf_json.len > 0 { out_rf_json } else { ext_rf_json }
	tools_json := anthropic_tools_to_template_json(tools)
	router := cognition.new_loop_router(cfg.loop_passes, cfg.loop_passes > 1)
	loop_dec := router.resolve(enable_think, 0, ?bool(none))

	msg_id := h.next_hex_id('msg')
	mut emit := &SseEmitState{}
	mut conn_ptr := &conn

	mut fwd_extras := parse_request_budget_extras(req_map, map[int]f32{}, false, 0)
	if fwd_extras.grammar_src.len == 0 && out_gbnf_src.len > 0 {
		fwd_extras = with_grammar_src(fwd_extras, out_gbnf_src)
	}
	if fwd_extras.grammar_src.len > 0 {
		_ = cognition.parse_gbnf(fwd_extras.grammar_src) or {
			write_http_response(mut conn, anthropic_err_resp(.bad_request, 'invalid_request_error', 'Invalid GBNF grammar: ${err}'), false) or {}
			return
		}
	}
	ckpt_positions := h.compute_anthropic_checkpoints(msgs, tools, enable_think, ckpt_idxs)
	mut mm_ids := []u32{}
	mut mm_spans := []model.ImageEmbedSpan{}
	if media.len > 0 {
		mm_ids, mm_spans = h.prepare_multimodal_tokens(prompt, media) or {
			write_http_response(mut conn, anthropic_err_resp(.bad_request, 'invalid_request_error', 'Multimodal input error: ${err}'), false) or {}
			return
		}
	}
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
			capture:                fwd_extras.capture
			is_disconnected:        fwd_extras.is_disconnected
			on_keepalive:           fwd_extras.on_keepalive
			on_progress:            fwd_extras.on_progress
		}
	}
	pre_ids := if mm_ids.len > 0 { mm_ids } else { h.encode_prompt(prompt) }
	est_cached_prefix := h.match_radix_prefix_tokens(pre_ids)
	has_ckpts := ckpt_positions.len > 0

	on_start := fn [mut emit, mut conn_ptr, msg_id, model_name, est_cached_prefix, has_ckpts] (prompt_toks int) bool {
		write_sse_headers(mut conn_ptr) or {
			emit.write_ok = false
			return false
		}
		emit.headers_sent = true
		cache_create := if has_ckpts && prompt_toks > est_cached_prefix {
			prompt_toks - est_cached_prefix
		} else {
			0
		}
		mut sb := strings.new_builder(512)
		sse_named_event(mut sb, 'message_start', '{"type":"message_start","message":{"id":${jstr(msg_id)},"type":"message","role":"assistant","content":[],"model":${jstr(model_name)},"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":${prompt_toks},"cache_read_input_tokens":${est_cached_prefix},"cache_creation_input_tokens":${cache_create},"output_tokens":0}}}')
		write_sse_chunk(mut conn_ptr, sb.str()) or {
			emit.write_ok = false
			return false
		}
		return true
	}
	anth_tc_none := is_anthropic_tool_choice_none(req_map)
	mut srv_buf := &StreamServerToolBuf{}
	srv_tools_on := cfg.server_tools_enabled
	on_delta := fn [mut emit, mut conn_ptr, mut srv_buf, srv_tools_on, msg_id, allow_parallel_tools, anth_tc_none] (d cognition.StreamDelta) bool {
		mut sb := strings.new_builder(256)
		if d.reasoning.len > 0 {
			if emit.blk_type != 'thinking' {
				if emit.blk_type.len > 0 {
					sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
					emit.blk_idx++
				}
				sse_named_event(mut sb, 'content_block_start', '{"type":"content_block_start","index":${emit.blk_idx},"content_block":{"type":"thinking","thinking":""}}')
				emit.blk_type = 'thinking'
			}
			emit.text_sb.write_string(d.reasoning)
			sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"thinking_delta","thinking":${jstr(d.reasoning)}}}')
		}
		if d.content.len > 0 {
			if emit.blk_type != 'text' {
				if emit.blk_type.len > 0 {
					if emit.blk_type == 'thinking' {
						sig := anthropic_thinking_signature(msg_id, emit.text_sb.str())
						sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"signature_delta","signature":${jstr(sig)}}}')
					}
					sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
					emit.blk_idx++
				}
				sse_named_event(mut sb, 'content_block_start', '{"type":"content_block_start","index":${emit.blk_idx},"content_block":{"type":"text","text":""}}')
				emit.blk_type = 'text'
			}
			sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"text_delta","text":${jstr(d.content)}}}')
		}
		if tc := d.tool_call {
			if srv_tools_on && is_server_tool(tc.name) { srv_buf.tcs << tc; return true }
			if anth_tc_none {
				return true
			}
			if !allow_parallel_tools && emit.tool_idx >= 1 {
				return true
			}
			if emit.blk_type.len > 0 {
				if emit.blk_type == 'thinking' {
					sig := anthropic_thinking_signature(msg_id, emit.text_sb.str())
					sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"signature_delta","signature":${jstr(sig)}}}')
				}
				sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
				emit.blk_idx++
				emit.blk_type = ''
			}
			mut arg_keys := tc.args.keys()
			arg_keys.sort()
			mut args_sb := strings.new_builder(128)
			args_sb.write_string('{')
			for i, k in arg_keys {
				if i > 0 {
					args_sb.write_string(',')
				}
				v := tc.args[k] or { '' }
				args_sb.write_string('${jstr(k)}:${encode_json_typed_value(v)}')
			}
			args_sb.write_string('}')
			tu_id := 'toolu_${msg_id}_${emit.tool_idx}'
			emit.tool_idx++
			sse_named_event(mut sb, 'content_block_start', '{"type":"content_block_start","index":${emit.blk_idx},"content_block":{"type":"tool_use","id":${jstr(tu_id)},"name":${jstr(tc.name)},"input":{}}}')
			sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"input_json_delta","partial_json":${jstr(args_sb.str())}}}')
			sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
			emit.blk_idx++
		}
		if sb.len > 0 {
			write_sse_chunk(mut conn_ptr, sb.str()) or {
				emit.write_ok = false
				return false
			}
		}
		return true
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
	_, mut comp_toks, _, _, finish_reason, _, matched_stop, _ := h.stream_scheduled_request_with_cache(prompt, params,
		loop_dec, false, tools_json, response_format_json, fwd_extras, on_start, on_delta)
	if finish_reason == 'overloaded' {
		if !emit.headers_sent {
			write_http_response(mut conn, anthropic_err_resp(.service_unavailable, 'overloaded_error', 'Scheduler queue/batch capacity exceeded'), false) or {}
		} else {
			write_sse_chunk(mut conn, 'event: error\ndata: {"type":"error","error":{"type":"overloaded_error","message":"Scheduler queue/batch capacity exceeded"}}\n\n') or {}
			write_sse_end(mut conn) or {}
		}
		return
	}
	if !emit.write_ok {
		return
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
		stop_reason, comp_toks = h.stream_anthropic_server_tool_followup(mut conn, mut emit, msg_id, msgs, tools, enable_think, params, loop_dec, tools_json, response_format_json, fwd_extras, srv_buf.tcs, comp_toks)
	}
	stop_seq_json := if matched_stop.len > 0 { jstr(matched_stop) } else { 'null' }
	mut sb := strings.new_builder(512)
	if emit.blk_type.len > 0 {
		if emit.blk_type == 'thinking' {
			sig := anthropic_thinking_signature(msg_id, emit.text_sb.str())
			sse_named_event(mut sb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"signature_delta","signature":${jstr(sig)}}}')
		}
		sse_named_event(mut sb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
	}
	sse_named_event(mut sb, 'message_delta', '{"type":"message_delta","delta":{"stop_reason":${jstr(stop_reason)},"stop_sequence":${stop_seq_json}},"usage":{"output_tokens":${comp_toks}}}')
	sse_named_event(mut sb, 'message_stop', '{"type":"message_stop"}')
	write_sse_chunk(mut conn, sb.str()) or { return }
	write_sse_end(mut conn) or {}
}

// ===== Shared R8 Request Parsing, Thinking Budget, Multimodal Eviction & Tool Helpers =====

fn is_strict_float_str(s string) bool {
	if s.len == 0 { return false }
	mut i := if s[0] == `+` || s[0] == `-` { 1 } else { 0 }
	if i >= s.len { return false }
	mut digits := 0
	for i < s.len && s[i] >= `0` && s[i] <= `9` { digits++; i++ }
	if i < s.len && s[i] == `.` {
		i++
		for i < s.len && s[i] >= `0` && s[i] <= `9` { digits++; i++ }
	}
	if digits == 0 { return false }
	if i < s.len && (s[i] == `e` || s[i] == `E`) {
		i++
		if i < s.len && (s[i] == `+` || s[i] == `-`) { i++ }
		mut ed := 0
		for i < s.len && s[i] >= `0` && s[i] <= `9` { ed++; i++ }
		if ed == 0 { return false }
	}
	return i == s.len
}

// parse_finite_f32_any parses a numeric JSON value or numeric string into a finite f32,
// trimming whitespace and rejecting NaN, Inf, and non-numeric strings instead of zeroing.
pub fn parse_finite_f32_any(v json2.Any) ?f32 {
	match v {
		int { return f32(v) }
		i64 { return f32(v) }
		f32 { return if math.is_nan(f64(v)) || math.is_inf(f64(v), 0) { none } else { v } }
		f64 { return if math.is_nan(v) || math.is_inf(v, 0) { none } else { f32(v) } }
		string {
			s := v.trim_space()
			low := s.to_lower()
			if s.len == 0 || low in ['nan', '+nan', '-nan', 'inf', '+inf', '-inf', 'infinity', '+infinity', '-infinity'] || !is_strict_float_str(s) {
				return none
			}
			parsed := strconv.atof64(s) or { return none }
			return if math.is_nan(parsed) || math.is_inf(parsed, 0) { none } else { f32(parsed) }
		}
		else { return none }
	}
}

fn parse_strict_i64_any(v json2.Any) ?i64 {
	match v {
		int { return i64(v) }
		i64 { return v }
		f64 { return if math.is_nan(v) || math.is_inf(v, 0) || math.floor(v) != v { none } else { i64(v) } }
		f32 {
			vf := f64(v)
			return if math.is_nan(vf) || math.is_inf(vf, 0) || math.floor(vf) != vf { none } else { i64(vf) }
		}
		string {
			s := v.trim_space()
			if s.len == 0 { return none }
			mut i := if s[0] == `+` || s[0] == `-` { 1 } else { 0 }
			if i >= s.len { return none }
			for i < s.len {
				if s[i] < `0` || s[i] > `9` { return none }
				i++
			}
			return strconv.parse_int(s, 10, 64) or { return none }
		}
		else { return none }
	}
}

// parse_strict_int_any parses an exact integer JSON value or integer string into an int.
pub fn parse_strict_int_any(v json2.Any) ?int {
	n := parse_strict_i64_any(v) or { return none }
	return if n < -2147483648 || n > 2147483647 { none } else { int(n) }
}

// unpack_extra_body lifts missing keys from `extra_body` and merges `chat_template_kwargs`.
pub fn unpack_extra_body(raw map[string]json2.Any) map[string]json2.Any {
	eb_any := raw['extra_body'] or { return raw }
	if eb_any !is map[string]json2.Any { return raw }
	mut out := raw.clone()
	for k, v in eb_any as map[string]json2.Any {
		if k == 'chat_template_kwargs' && v is map[string]json2.Any {
			if existing := out['chat_template_kwargs'] {
				if existing is map[string]json2.Any {
					mut merged := (existing as map[string]json2.Any).clone()
					for ck, cv in v as map[string]json2.Any {
						if ck !in merged || merged[ck] or { json2.Any(json2.Null{}) } is json2.Null { merged[ck] = cv }
					}
					out['chat_template_kwargs'] = json2.Any(merged)
					continue
				}
			}
		}
		if k !in out || out[k] or { json2.Any(json2.Null{}) } is json2.Null { out[k] = v }
	}
	return out
}

fn resolve_thinking_template_flags(req_map map[string]json2.Any, default_enable bool) (bool, bool, bool) {
	mut enable_think := default_enable
	mut enable_explicit := false
	mut preserve_think := false
	if et := req_map['enable_thinking'] {
		if !(et is json2.Null) { enable_think = et.bool(); enable_explicit = true }
	}
	if pv := req_map['preserve_thinking'] {
		if !(pv is json2.Null) { preserve_think = pv.bool() }
	}
	if ctk := req_map['chat_template_kwargs'] {
		if ctk is map[string]json2.Any {
			ctk_map := ctk as map[string]json2.Any
			if et := ctk_map['enable_thinking'] {
				if !(et is json2.Null) { enable_think = et.bool(); enable_explicit = true }
			}
			if pv := ctk_map['preserve_thinking'] {
				if !(pv is json2.Null) { preserve_think = pv.bool() }
			}
		}
	}
	return enable_think, enable_explicit, preserve_think
}

fn is_thinking_disabled_effort(effort string) bool {
	return effort.trim_space().to_lower() in ['none', 'off', 'disabled']
}

fn clamp_thinking_budget_for_max_tokens(budget int, max_tokens int, explicit_reserve int) int {
	if budget <= 0 || max_tokens <= 0 { return budget }
	mut reserve := explicit_reserve
	if reserve <= 0 {
		q := max_tokens / 4
		reserve = if q < 256 { q } else { 256 }
		if reserve < 16 && max_tokens >= 32 { reserve = 16 }
	}
	avail := max_tokens - reserve
	return if avail <= 0 { 0 } else if budget > avail { avail } else { budget }
}

// resolve_thinking_budget_controller resolves fixed `reasoning_effort` levels to `budget_tokens`,
// handles `none`/`off`/`disabled`, and clamps the budget against `max_tokens`.
pub fn resolve_thinking_budget_controller(explicit_budget int, reasoning_effort string, max_tokens int, answer_temp f32, enable_thinking bool) (bool, cognition.ThinkingBudgetController) {
	eff := reasoning_effort.trim_space().to_lower()
	mut budget := explicit_budget
	mut eff_enable := enable_thinking
	if eff.len > 0 {
		eb, ok := cognition.effort_to_budget_tokens(eff)
		if ok {
			if eb == 0 { eff_enable = false; budget = 0 } else if budget <= 0 { budget = eb }
		}
	}
	if !eff_enable { budget = 0 } else if budget > 0 { budget = clamp_thinking_budget_for_max_tokens(budget, max_tokens, 0) }
	if budget <= 0 && eff.len == 0 && answer_temp < 0.0 {
		return false, cognition.ThinkingBudgetController{}
	}
	return true, cognition.new_thinking_budget_controller(budget, eff, answer_temp, eff_enable)
}

// format_streamed_tool_arg_pair applies schema coercion via normalize_tool_args_json
// to a single streamed tool parameter and returns `"key":<coerced_value>`.
pub fn format_streamed_tool_arg_pair(key string, val string, schema_json string, need_comma bool) string {
	coerced_obj := cognition.normalize_tool_args_json({ key: val }, schema_json)
	inner := if coerced_obj.len >= 2 && coerced_obj.starts_with('{') && coerced_obj.ends_with('}') {
		coerced_obj[1..coerced_obj.len - 1]
	} else {
		'${jstr(key)}:${jstr(val)}'
	}
	return if need_comma { ',${inner}' } else { inner }
}

fn tool_param_needs_scalar_coercion(schema_json string, key string) bool {
	if schema_json.len == 0 || key.len == 0 {
		return false
	}
	raw := json2.decode[json2.Any](schema_json) or { return false }
	if raw !is map[string]json2.Any {
		return false
	}
	props_any := (raw as map[string]json2.Any)['properties'] or { return false }
	if props_any !is map[string]json2.Any {
		return false
	}
	prop_any := (props_any as map[string]json2.Any)[key] or { return false }
	if prop_any !is map[string]json2.Any {
		return false
	}
	t := ((prop_any as map[string]json2.Any)['type'] or { return false }).str()
	return t in ['integer', 'number', 'boolean']
}

fn json_escape_inner(s string) string {
	q := jstr(s)
	return if q.len >= 2 { q[1..q.len - 1] } else { '' }
}

fn apply_nonstream_wire_dialect(req_map map[string]json2.Any, content string, reasoning string, no_existing_tcs bool, tool_choice_none bool, parallel_tool_calls bool) (string, string, []cognition.ParsedToolCall) {
	mut out_tcs := []cognition.ParsedToolCall{}
	if !no_existing_tcs || content.len == 0 { return content, reasoning, out_tcs }
	wd_str := if wd := req_map['wire_dialect'] { if wd is json2.Null { '' } else { wd.str() } } else { '' }
	wd := cognition.parse_wire_dialect(wd_str)
	det := if wd == .auto_detect { cognition.detect_wire_dialect(content) } else { wd }
	if det == .qwen || det == .auto_detect { return content, reasoning, out_tcs }
	tr_deltas, _ := cognition.parse_with_wire_dialect(content, det, !tool_choice_none)
	mut tr_c := strings.new_builder(content.len)
	mut tr_r := strings.new_builder(64)
	for td in tr_deltas {
		if td.content.len > 0 { tr_c.write_string(td.content) }
		if td.reasoning.len > 0 { tr_r.write_string(td.reasoning) }
		if tc := td.tool_call {
			if tool_choice_none || (!parallel_tool_calls && out_tcs.len >= 1) { continue }
			out_tcs << tc
		}
	}
	new_r := if tr_r.len > 0 { if reasoning.len > 0 { reasoning + tr_r.str() } else { tr_r.str() } } else { reasoning }
	return tr_c.str(), new_r, out_tcs
}

// apply_leave_out_image_eviction uses multimodal.plan_leave_out_oldest_images to drop
// oldest image spans when exceeding `max_images` or `max_seq_len`, shifting surviving spans.
pub fn apply_leave_out_image_eviction(token_ids []u32, spans []model.ImageEmbedSpan, max_images int, max_seq_len int) ([]u32, []model.ImageEmbedSpan) {
	if spans.len == 0 { return token_ids, spans }
	mut total_span_toks := 0
	mut entries := []multimodal.ImageEvictionEntry{cap: spans.len}
	for i, sp in spans {
		span_total := sp.num_tokens + 2
		total_span_toks += span_total
		entries << multimodal.ImageEvictionEntry{ index: i, img_hash: sp.img_hash, num_tokens: span_total }
	}
	mut max_img_toks := 0
	if max_seq_len > 0 && token_ids.len > max_seq_len {
		text_toks := token_ids.len - total_span_toks
		max_img_toks = if max_seq_len > text_toks { max_seq_len - text_toks } else { 0 }
	}
	if max_images <= 0 && max_img_toks <= 0 && (max_seq_len <= 0 || token_ids.len <= max_seq_len) { return token_ids, spans }
	plan := multimodal.plan_leave_out_oldest_images(entries, max_images, max_img_toks)
	if plan.evicted_indices.len == 0 { return token_ids, spans }
	mut evicted := map[int]bool{}
	for idx in plan.evicted_indices { evicted[idx] = true }
	mut new_ids := []u32{cap: token_ids.len}
	mut new_spans := []model.ImageEmbedSpan{cap: plan.kept_indices.len}
	mut pos := 0
	for i, sp in spans {
		span_lo := if sp.start_pos > 0 { sp.start_pos - 1 } else { 0 }
		span_hi := if sp.start_pos + sp.num_tokens + 1 <= token_ids.len { sp.start_pos + sp.num_tokens + 1 } else { token_ids.len }
		if span_lo > pos { new_ids << token_ids[pos..span_lo] }
		if !evicted[i] {
			new_start := new_ids.len + (sp.start_pos - span_lo)
			new_ids << token_ids[span_lo..span_hi]
			new_spans << model.ImageEmbedSpan{ ...sp, start_pos: new_start }
		}
		pos = span_hi
	}
	if pos < token_ids.len { new_ids << token_ids[pos..] }
	return new_ids, new_spans
}

fn utf8_floor_boundary(s string, idx int) int {
	if idx <= 0 { return 0 }
	if idx >= s.len { return s.len }
	mut i := idx
	for i > 0 && (s[i] & 0xC0) == 0x80 { i-- }
	return i
}

fn utf8_ceil_boundary(s string, idx int) int {
	if idx <= 0 { return 0 }
	if idx >= s.len { return s.len }
	mut i := idx
	for i < s.len && (s[i] & 0xC0) == 0x80 { i++ }
	return i
}

// prune_oversized_tool_outputs_for_budget implements `truncation: "auto"` head+tail
// pruning on oversized `tool` messages when the rendered prompt exceeds `max_seq_len`.
pub fn prune_oversized_tool_outputs_for_budget(msgs []tokenizer.ChatMessage, max_seq_len int, encode_fn fn (string) []u32) ([]tokenizer.ChatMessage, bool) {
	if max_seq_len <= 0 || msgs.len == 0 { return msgs, false }
	mut out := msgs.clone()
	mut changed := false
	for pass := 0; pass < 8; pass++ {
		mut total_toks := 0
		mut biggest_idx := -1
		mut biggest_len := 256
		for i, m in out {
			total_toks += encode_fn(m.content).len + 8
			if m.role == 'tool' && m.content.len > biggest_len { biggest_len = m.content.len; biggest_idx = i }
		}
		if total_toks <= max_seq_len || biggest_idx < 0 { break }
		orig := out[biggest_idx].content
		target := if orig.len / 2 < 256 { 256 } else { orig.len / 2 }
		head_end := utf8_floor_boundary(orig, target / 2)
		tail_start := utf8_ceil_boundary(orig, orig.len - target / 2)
		if head_end >= tail_start { break }
		out[biggest_idx] = tokenizer.ChatMessage{
			...out[biggest_idx]
			content: '${orig[..head_end]}\n...[truncated ${tail_start - head_end} bytes]...\n${orig[tail_start..]}'
		}
		changed = true
	}
	return out, changed
}

fn (mut h Handler) apply_auto_truncation_if_needed(req_map map[string]json2.Any, max_seq_len int, mut msgs []tokenizer.ChatMessage, tools []tokenizer.ChatTool, enable_think bool, preserve_think bool, custom_tpl string, prompt string) string {
	trunc_mode := if tv := req_map['truncation'] { if tv is json2.Null { '' } else { tv.str().trim_space().to_lower() } } else { '' }
	if trunc_mode == 'auto' && max_seq_len > 0 && h.encode_prompt(prompt).len > max_seq_len {
		pruned_msgs, pruned_ok := prune_oversized_tool_outputs_for_budget(msgs, max_seq_len, fn [mut h] (s string) []u32 {
			return h.encode_prompt(s)
		})
		if pruned_ok {
			msgs = pruned_msgs.clone()
			return tokenizer.render_chat_prompt(msgs, tools, enable_think, preserve_think, custom_tpl)
		}
	}
	return prompt
}

fn (mut st ResponsesStreamState) close_active_tool_item(send_event fn (string, string) bool, item_status string) bool {
	idx := st.output_index
	if st.tc_is_custom {
		raw_inp := st.tc_args_sb.str()
		if !st.emit(send_event, 'response.custom_tool_call_input.done', '"item_id":${jstr(st.tc_id)},"output_index":${idx},"input":${jstr(raw_inp)}') { return false }
		ctc_item := resp_custom_tool_call_item_json(st.tc_id, st.tc_call_id, st.tc_name, raw_inp, item_status)
		if !st.emit(send_event, 'response.output_item.done', '"item_id":${jstr(st.tc_id)},"output_index":${idx},"item":${ctc_item}') { return false }
		st.completed_items << ctc_item
	} else {
		close_frag := if st.tc_cur_key.len > 0 { '"}' } else { '}' }
		st.tc_args_sb.write_string(close_frag)
		final_args := st.tc_args_sb.str()
		if !st.emit(send_event, 'response.function_call_arguments.delta', '"item_id":${jstr(st.tc_id)},"output_index":${idx},"delta":${jstr(close_frag)}') { return false }
		if !st.emit(send_event, 'response.function_call_arguments.done', '"item_id":${jstr(st.tc_id)},"output_index":${idx},"arguments":${jstr(final_args)}') { return false }
		fc_item := resp_function_call_item_json(st.tc_id, st.tc_call_id, st.tc_name, final_args, item_status)
		if !st.emit(send_event, 'response.output_item.done', '"item_id":${jstr(st.tc_id)},"output_index":${idx},"item":${fc_item}') { return false }
		st.completed_items << fc_item
	}
	st.output_index++; st.tc_streaming = false; st.tc_id = ''; st.tc_call_id = ''; st.tc_name = ''
	st.tc_is_custom = false; st.tc_param_idx = 0; st.tc_cur_key = ''; st.tc_args_sb = strings.new_builder(128)
	return true
}
