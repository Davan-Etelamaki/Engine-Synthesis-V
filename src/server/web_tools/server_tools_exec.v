module web_tools
import contracts
import server.infra
import server.protocols.openai
import server.security

import json2
import net
import strings
import tokenizer

pub fn followup_round_extras(base &infra.RequestForwardExtras, fallback_req_id string) infra.RequestForwardExtras {
	return infra.RequestForwardExtras{
		...(*base)
		override_prompt_ids: []u32{}
		request_id:          if base.request_id.len > 0 { base.request_id } else { fallback_req_id }
	}
}

pub fn all_parsed_are_server_tools(tcs []contracts.ParsedToolCall) bool {
	if tcs.len == 0 {
		return false
	}
	for tc in tcs {
		if !security.is_server_tool(tc.name) {
			return false
		}
	}
	return true
}

fn parsed_tcs_to_server_items(hooks infra.ToolParserHooks, tcs []contracts.ParsedToolCall, tools []tokenizer.ChatTool, id_prefix string) []ServerToolCallItem {
	mut items := []ServerToolCallItem{cap: tcs.len}
	for idx, tc in tcs {
		schema := infra.find_tool_schema_json(tools, tc.name)
		args_json := hooks.normalize_tool_args_json(tc.args, schema) or {
			eprintln('[web_tools] warn=${err.msg()}')
			'{}'
		}
		items << ServerToolCallItem{
			id:        '${id_prefix}_${idx}'
			name:      tc.name
			args_json: args_json
		}
	}
	return items
}

pub fn appended_json_to_chat_msgs(base []tokenizer.ChatMessage, appended []map[string]json2.Any) []tokenizer.ChatMessage {
	mut out := base.clone()
	for m in appended {
		role := (m['role'] or { json2.Any('user') }).str()
		if role == 'assistant' {
			mut tcs := []tokenizer.ChatToolCall{}
			if tc_any := m['tool_calls'] {
				for item in tc_any.as_array() {
					im := item.as_map()
					fn_m := (im['function'] or { json2.Any(map[string]json2.Any{}) }).as_map()
					tcs << tokenizer.ChatToolCall{
						id:        (im['id'] or { json2.Any('') }).str()
						call_type: 'function'
						name:      (fn_m['name'] or { json2.Any('') }).str()
						arguments: (fn_m['arguments'] or { json2.Any('{}') }).str()
					}
				}
			}
			mut content_str := ''
			if c_any := m['content'] {
				if c_any is []json2.Any {
					mut text_parts := []string{}
					for blk in c_any as []json2.Any {
						bm := blk.as_map()
						btype := (bm['type'] or { json2.Any('') }).str()
						if btype == 'tool_use' {
							inp := bm['input'] or { json2.Any(map[string]json2.Any{}) }
							args_str := match inp {
								string { inp }
								else { inp.json_str() }
							}
							tcs << tokenizer.ChatToolCall{
								id:        (bm['id'] or { json2.Any('') }).str()
								call_type: 'function'
								name:      (bm['name'] or { json2.Any('') }).str()
								arguments: args_str
							}
						} else if btype == 'text' {
							txt := (bm['text'] or { json2.Any('') }).str()
							if txt.len > 0 {
								text_parts << txt
							}
						}
					}
					content_str = text_parts.join('\n')
				} else {
					content_str = c_any.str()
				}
			}
			out << tokenizer.ChatMessage{
				role:       'assistant'
				content:    content_str
				tool_calls: tcs
			}
		} else if role == 'tool' {
			out << tokenizer.ChatMessage{
				role:         'tool'
				name:         (m['name'] or { json2.Any('') }).str()
				tool_call_id: (m['tool_call_id'] or { json2.Any('') }).str()
				content:      (m['content'] or { json2.Any('') }).str()
			}
		} else if (m['type'] or { json2.Any('') }).str() == 'function_call' {
			out << tokenizer.ChatMessage{
				role:       'assistant'
				tool_calls: [
					tokenizer.ChatToolCall{
						id:        (m['call_id'] or { json2.Any('') }).str()
						call_type: 'function'
						name:      (m['name'] or { json2.Any('') }).str()
						arguments: (m['arguments'] or { json2.Any('{}') }).str()
					},
				]
			}
		} else if (m['type'] or { json2.Any('') }).str() == 'function_call_output' {
			out << tokenizer.ChatMessage{
				role:         'tool'
				tool_call_id: (m['call_id'] or { json2.Any('') }).str()
				content:      (m['output'] or { json2.Any('') }).str()
			}
		} else if role == 'user' && (m['content'] or { json2.Any('') }) is []json2.Any {
			mut user_parts := []string{}
			for blk in (m['content'] or { json2.Any([]json2.Any{}) }).as_array() {
				bm := blk.as_map()
				btype := (bm['type'] or { json2.Any('') }).str()
				if btype == 'tool_result' {
					tr_any := bm['content'] or { json2.Any('') }
					tr_content := match tr_any {
						string {
							tr_any
						}
						[]json2.Any {
							mut tr_parts := []string{}
							for sub in tr_any {
								sm := sub.as_map()
								st := (sm['text'] or { json2.Any('') }).str()
								if st.len > 0 {
									tr_parts << st
								}
							}
							tr_parts.join('\n')
						}
						else {
							tr_any.json_str()
						}
					}
					out << tokenizer.ChatMessage{
						role:         'tool'
						tool_call_id: (bm['tool_use_id'] or { json2.Any('') }).str()
						content:      tr_content
					}
				} else if btype == 'text' {
					txt := (bm['text'] or { json2.Any('') }).str()
					if txt.len > 0 {
						user_parts << txt
					}
				}
			}
			if user_parts.len > 0 {
				out << tokenizer.ChatMessage{
					role:    'user'
					content: user_parts.join('\n')
				}
			}
		} else {
			out << tokenizer.ChatMessage{
				role:    role
				content: (m['content'] or { json2.Any('') }).str()
			}
		}
	}
	return out
}

pub fn collect_round_deltas(deltas []contracts.StreamDelta) (string, string, []contracts.ParsedToolCall) {
	mut content := ''
	mut reasoning := ''
	mut tcs := []contracts.ParsedToolCall{}
	for d in deltas {
		if d.content.len > 0 {
			content += d.content
		}
		if d.reasoning.len > 0 {
			reasoning += d.reasoning
		}
		if tc := d.tool_call {
			tcs << tc
		}
	}
	return content, reasoning, tcs
}

@[heap]
struct ServerLoopCaptureState {
pub mut:
	last_reasoning string
	last_tcs       []contracts.ParsedToolCall
}

pub type StreamServerToolBuf = infra.StreamServerToolBuf

fn finalize_server_tool_loop_output(req_id string, protocol string, out &ServerToolLoopOutput) string {
	has_hard_stop := out.notices.any(it.contains('hard stop'))
	if out.executed_tools.len > 0 || out.notices.len > 0 {
		eprintln('[web_tools] tool_loop protocol=${protocol} req_id=${req_id} rounds=${out.rounds} executed=${out.executed_tools.len} tools=${out.executed_tools.join(',')} notices=${out.notices.len} loop_hard=${has_hard_stop}')
	}
	if out.text.trim_space().len == 0 && has_hard_stop {
		return '[tool-loop] stopped after repeated tool call'
	}
	return out.text
}

pub fn (mut wt_st WebToolsState) maybe_run_chat_server_tools(msgs []tokenizer.ChatMessage, tools []tokenizer.ChatTool, enable_think bool, preserve_think bool, custom_tpl string, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, fwd_extras &infra.RequestForwardExtras, req_id string, content_str string, reasoning_str string, mut parsed_tcs []contracts.ParsedToolCall, mut tc_json_list []string, finish_reason string, prompt_toks int, comp_toks int) (string, string, string, int, int) {
	cfg := wt_st.cfg_store.snapshot()
	if !cfg.server_tools_enabled || finish_reason != 'tool_calls'
		|| !all_parsed_are_server_tools(parsed_tcs) {
		return content_str, reasoning_str, finish_reason, prompt_toks, comp_toks
	}
	mut ctx := wt_st.get_tool_ctx()
	conv_id := derive_conversation_id_from_msgs(msgs)
	init_text := content_str
	init_finish := finish_reason
	init_items := parsed_tcs_to_server_items(wt_st.tool_parser_hooks, parsed_tcs, tools, 'call_${req_id}')
	init_pt := prompt_toks
	init_ct := comp_toks
	mut st := &ServerLoopCaptureState{
		last_reasoning: reasoning_str
		last_tcs:       parsed_tcs.clone()
	}

	out := run_chat_server_tool_loop(mut ctx, req_id, conv_id, false, fn [mut wt_st, msgs, tools, enable_think, preserve_think, custom_tpl, params, loop_dec, ban_eos, tools_json, response_format_json, fwd_extras, req_id, init_text, init_finish, init_items, init_pt, init_ct, mut st] (round int, appended []map[string]json2.Any) ServerToolRoundResult {
		if round == 0 {
			return ServerToolRoundResult{
				text:              init_text
				finish_reason:     init_finish
				tool_calls:        init_items
				prompt_tokens:     init_pt
				completion_tokens: init_ct
			}
		}
		round_msgs := appended_json_to_chat_msgs(msgs, appended)
		prompt := tokenizer.render_chat_prompt(round_msgs, tools, enable_think, preserve_think,
			custom_tpl)
		round_extras := followup_round_extras(fwd_extras, req_id)
		deltas, pt, ct, raw_fr := if wt_st.run_scheduled_request_with_cache_fn != unsafe { nil } {
			wt_st.run_scheduled_request_with_cache_fn(prompt, params, loop_dec, ban_eos,
				tools_json, response_format_json, round_extras.request_id)
		} else {
			[]contracts.StreamDelta{}, 0, 0, 'overloaded'
		}
		c_txt, r_txt, r_tcs := collect_round_deltas(deltas)
		st.last_reasoning = r_txt
		st.last_tcs = r_tcs.clone()
		fr := if r_tcs.len > 0 { 'tool_calls' } else { raw_fr }
		return ServerToolRoundResult{
			text:              c_txt
			finish_reason:     fr
			tool_calls:        parsed_tcs_to_server_items(wt_st.tool_parser_hooks, r_tcs, tools, 'call_${req_id}_r${round}')
			prompt_tokens:     pt
			completion_tokens: ct
		}
	})
	if out.rounds > 1 {
		parsed_tcs = st.last_tcs.clone()
		tc_json_list.clear()
		for idx, tc in parsed_tcs {
			tc_json_list << infra.encode_tool_call_json_with_schema_hooks(wt_st.tool_parser_hooks, tc, idx, 'call_${req_id}_f${idx}',
				infra.find_tool_schema_json(tools, tc.name))
		}
		return finalize_server_tool_loop_output(req_id, 'chat', &out), st.last_reasoning, out.finish_reason, out.prompt_tokens, out.completion_tokens
	}
	return content_str, reasoning_str, finish_reason, prompt_toks, comp_toks
}

pub fn (mut wt_st WebToolsState) maybe_run_responses_server_tools(prep &openai.PreparedResponsesRequest, resp_id string, text string, reasoning_txt string, mut parsed_tcs []contracts.ParsedToolCall, finish_reason string, prompt_toks int, comp_toks int) (string, string, string, int, int) {
	cfg := wt_st.cfg_store.snapshot()
	if !cfg.server_tools_enabled || !all_parsed_are_server_tools(parsed_tcs) {
		return text, reasoning_txt, finish_reason, prompt_toks, comp_toks
	}
	mut ctx := wt_st.get_tool_ctx()
	conv_id := derive_conversation_id_from_msgs(prep.msgs)
	init_text := text
	init_finish := finish_reason
	init_items := parsed_tcs_to_server_items(wt_st.tool_parser_hooks, parsed_tcs, prep.tools, 'fc_${resp_id}')
	init_pt := prompt_toks
	init_ct := comp_toks
	mut st := &ServerLoopCaptureState{
		last_reasoning: reasoning_txt
		last_tcs:       parsed_tcs.clone()
	}

	out := run_responses_server_tool_loop(mut ctx, resp_id, conv_id, false, fn [mut wt_st, prep, resp_id, init_text, init_finish, init_items, init_pt, init_ct, mut st] (round int, appended []map[string]json2.Any, _ int, _ int) ServerToolRoundResult {
		if round == 0 {
			return ServerToolRoundResult{
				text:              init_text
				finish_reason:     init_finish
				tool_calls:        init_items
				prompt_tokens:     init_pt
				completion_tokens: init_ct
			}
		}
		round_msgs := appended_json_to_chat_msgs(prep.msgs, appended)
		prompt := tokenizer.render_chat_prompt(round_msgs, prep.tools, prep.enable_think,
			prep.preserve_think, prep.custom_tpl)
		round_extras := followup_round_extras(&prep.fwd_extras, resp_id)
		deltas, pt, ct, raw_fr := if wt_st.run_scheduled_request_with_cache_fn != unsafe { nil } {
			wt_st.run_scheduled_request_with_cache_fn(prompt, &prep.params, prep.loop_dec, false,
				prep.tools_json, prep.response_format_json, round_extras.request_id)
		} else {
			[]contracts.StreamDelta{}, 0, 0, 'overloaded'
		}
		c_txt, r_txt, r_tcs := collect_round_deltas(deltas)
		st.last_reasoning = r_txt
		st.last_tcs = r_tcs.clone()
		return ServerToolRoundResult{
			text:              c_txt
			finish_reason:     raw_fr
			tool_calls:        parsed_tcs_to_server_items(wt_st.tool_parser_hooks, r_tcs, prep.tools, 'fc_${resp_id}_r${round}')
			prompt_tokens:     pt
			completion_tokens: ct
		}
	})
	if out.rounds > 1 {
		parsed_tcs = st.last_tcs.clone()
		return finalize_server_tool_loop_output(resp_id, 'responses', &out), st.last_reasoning, out.finish_reason, out.prompt_tokens, out.completion_tokens
	}
	return text, reasoning_txt, finish_reason, prompt_toks, comp_toks
}

pub fn (mut wt_st WebToolsState) maybe_run_anthropic_server_tools(msgs []tokenizer.ChatMessage, tools []tokenizer.ChatTool, enable_think bool, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, tools_json string, out_rf_json string, fwd_extras &infra.RequestForwardExtras, msg_id string, anth_text string, anth_reason string, mut anth_parsed_tcs []contracts.ParsedToolCall, stop_reason string, prompt_toks int, comp_toks int) (string, string, string, int, int) {
	cfg := wt_st.cfg_store.snapshot()
	if !cfg.server_tools_enabled || stop_reason != 'tool_use'
		|| !all_parsed_are_server_tools(anth_parsed_tcs) {
		return anth_text, anth_reason, stop_reason, prompt_toks, comp_toks
	}
	mut ctx := wt_st.get_tool_ctx()
	conv_id := derive_conversation_id_from_msgs(msgs)
	init_text := anth_text
	init_stop := stop_reason
	init_items := parsed_tcs_to_server_items(wt_st.tool_parser_hooks, anth_parsed_tcs, tools, 'toolu_${msg_id}')
	init_pt := prompt_toks
	init_ct := comp_toks
	mut st := &ServerLoopCaptureState{
		last_reasoning: anth_reason
		last_tcs:       anth_parsed_tcs.clone()
	}

	out := run_anthropic_server_tool_loop(mut ctx, msg_id, conv_id, false, fn [mut wt_st, msgs, tools, enable_think, params, loop_dec, tools_json, out_rf_json, fwd_extras, msg_id, init_text, init_stop, init_items, init_pt, init_ct, mut st] (round int, appended []map[string]json2.Any) ServerToolRoundResult {
		if round == 0 {
			return ServerToolRoundResult{
				text:              init_text
				finish_reason:     init_stop
				tool_calls:        init_items
				prompt_tokens:     init_pt
				completion_tokens: init_ct
			}
		}
		round_msgs := appended_json_to_chat_msgs(msgs, appended)
		prompt := tokenizer.render_chat_prompt(round_msgs, tools, enable_think, true, '')
		round_extras := followup_round_extras(fwd_extras, msg_id)
		deltas, pt, ct, raw_fr := if wt_st.run_scheduled_request_with_cache_fn != unsafe { nil } {
			wt_st.run_scheduled_request_with_cache_fn(prompt, params, loop_dec, false,
				tools_json, out_rf_json, round_extras.request_id)
		} else {
			[]contracts.StreamDelta{}, 0, 0, 'overloaded'
		}
		c_txt, r_txt, r_tcs := collect_round_deltas(deltas)
		st.last_reasoning = r_txt
		st.last_tcs = r_tcs.clone()
		sr := if r_tcs.len > 0 {
			'tool_use'
		} else if raw_fr == 'length' {
			'max_tokens'
		} else {
			'end_turn'
		}
		return ServerToolRoundResult{
			text:              c_txt
			finish_reason:     sr
			tool_calls:        parsed_tcs_to_server_items(wt_st.tool_parser_hooks, r_tcs, tools, 'toolu_${msg_id}_r${round}')
			prompt_tokens:     pt
			completion_tokens: ct
		}
	})
	if out.rounds > 1 {
		anth_parsed_tcs = st.last_tcs.clone()
		return finalize_server_tool_loop_output(msg_id, 'anthropic', &out), st.last_reasoning, out.finish_reason, out.prompt_tokens, out.completion_tokens
	}
	return anth_text, anth_reason, stop_reason, prompt_toks, comp_toks
}

pub fn (mut wt_st WebToolsState) stream_chat_server_tool_followup(mut conn net.TcpConn, mut emit infra.SseEmitState, choice_pfx string, msgs []tokenizer.ChatMessage, tools []tokenizer.ChatTool, enable_think bool, preserve_think bool, custom_tpl string, c_params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, c_extras &infra.RequestForwardExtras, req_id string, init_tcs []contracts.ParsedToolCall, init_pt int, init_ct int, init_acc int, init_rej int) (string, int, int, int, int) {
	mut ctx := wt_st.get_tool_ctx()
	conv_id := derive_conversation_id_from_msgs(msgs)
	mut cur_msgs := msgs.clone()
	mut cur_tcs := init_tcs.clone()
	mut pt_sum := init_pt
	mut ct_sum := init_ct
	mut acc_sum := init_acc
	mut rej_sum := init_rej
	mut final_fr := 'stop'
	mut conn_ptr := &conn
	req_id_state := if wt_st.infra_st != unsafe { nil } {
		wt_st.infra_st.req_id_state
	} else {
		&infra.RequestIdStateBox(unsafe { nil })
	}

	for round in 1 .. max_server_tool_depth {
		if cur_tcs.len == 0 || !all_parsed_are_server_tools(cur_tcs) {
			break
		}
		items := parsed_tcs_to_server_items(wt_st.tool_parser_hooks, cur_tcs, tools, 'call_${req_id}_r${round}')
		mut asst_calls := []tokenizer.ChatToolCall{}
		mut tool_msgs := []tokenizer.ChatMessage{}
		for tc in items {
			notice := '\n> 🔧 ${tc.name} …\n'
			infra.write_sse_chunk(req_id_state, mut conn_ptr, '${choice_pfx}{"content":${infra.jstr(notice)}},"finish_reason":null}]}\n\n') or {
				emit.write_ok = false
				return final_fr, pt_sum, ct_sum, acc_sum, rej_sum
			}
			res_str := execute_server_tool(mut ctx, req_id, conv_id, tc.name, tc.args_json)
			asst_calls << tokenizer.ChatToolCall{
				id:        tc.id
				call_type: 'function'
				name:      tc.name
				arguments: tc.args_json
			}
			tool_msgs << tokenizer.ChatMessage{
				role:         'tool'
				name:         tc.name
				tool_call_id: tc.id
				content:      res_str
			}
		}
		cur_msgs << tokenizer.ChatMessage{
			role:       'assistant'
			tool_calls: asst_calls
		}
		for tm in tool_msgs {
			cur_msgs << tm
		}
		prompt := tokenizer.render_chat_prompt(cur_msgs, tools, enable_think, preserve_think,
			custom_tpl)
		mut next_buf := &StreamServerToolBuf{}
		on_start := fn (_ int) bool {
			return true
		}
		hooks := wt_st.tool_parser_hooks
		on_delta := fn [req_id_state, hooks, mut emit, mut conn_ptr, mut next_buf, choice_pfx, tools, req_id, round] (d contracts.StreamDelta) bool {
			if d.reasoning.len > 0 {
				infra.write_sse_chunk(req_id_state, mut conn_ptr, '${choice_pfx}{"reasoning_content":${infra.jstr(d.reasoning)}},"finish_reason":null}]}\n\n') or {
					emit.write_ok = false
					return false
				}
			}
			if d.content.len > 0 {
				infra.write_sse_chunk(req_id_state, mut conn_ptr, '${choice_pfx}{"content":${infra.jstr(d.content)}},"finish_reason":null}]}\n\n') or {
					emit.write_ok = false
					return false
				}
			}
			if tc := d.tool_call {
				if security.is_server_tool(tc.name) && round < max_server_tool_depth - 1 {
					next_buf.tcs << tc
				} else {
					rep := hooks.repair_tool_call(tc, tools, []string{}) or {
						eprintln('[web_tools] warn=${err.msg()}')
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
					idx := emit.tool_idx
					call_id := 'call_${req_id}_r${round}_${idx}'
					tc_json := infra.encode_tool_call_json_with_schema_hooks(hooks, rep_tc, idx, call_id, schema)
					emit.tool_idx++
					next_buf.client_tool_emitted = true
					evt := '${choice_pfx}{"tool_calls":[${tc_json}]},"finish_reason":null}]}\n\n'
					infra.write_sse_chunk(req_id_state, mut conn_ptr, evt) or {
						emit.write_ok = false
						return false
					}
				}
			}
			return true
		}
		round_extras := followup_round_extras(c_extras, req_id)
		pt, ct, ap, rp, fr := if wt_st.stream_scheduled_request_with_cache_fn != unsafe { nil } {
			wt_st.stream_scheduled_request_with_cache_fn(prompt, c_params, loop_dec, ban_eos,
				tools_json, response_format_json, round_extras.request_id, on_start, on_delta)
		} else {
			0, 0, 0, 0, 'overloaded'
		}
		pt_sum += pt
		ct_sum += ct
		acc_sum += ap
		rej_sum += rp
		final_fr = if next_buf.client_tool_emitted { 'tool_calls' } else { fr }
		cur_tcs = next_buf.tcs.clone()
		if !emit.write_ok || next_buf.client_tool_emitted || cur_tcs.len == 0 {
			break
		}
	}
	return final_fr, pt_sum, ct_sum, acc_sum, rej_sum
}

pub fn (mut wt_st WebToolsState) stream_responses_server_tool_followup(prep &openai.PreparedResponsesRequest, resp_id string, send_ev fn (string, string) bool, mut st openai.ResponsesStreamState, init_tcs []contracts.ParsedToolCall, init_pt int, init_ct int) (string, int, int) {
	mut ctx := wt_st.get_tool_ctx()
	conv_id := derive_conversation_id_from_msgs(prep.msgs)
	mut cur_msgs := prep.msgs.clone()
	mut cur_tcs := init_tcs.clone()
	mut pt_sum := init_pt
	mut ct_sum := init_ct
	mut final_fr := 'stop'

	for round in 1 .. max_server_tool_depth {
		if cur_tcs.len == 0 || !all_parsed_are_server_tools(cur_tcs) {
			break
		}
		items := parsed_tcs_to_server_items(wt_st.tool_parser_hooks, cur_tcs, prep.tools, 'fc_${resp_id}_r${round}')
		mut asst_calls := []tokenizer.ChatToolCall{}
		mut tool_msgs := []tokenizer.ChatMessage{}
		for tc in items {
			preview := sanitize_tool_args_preview(tc.args_json)
			notice := '\n> 🔧 ${tc.name}(${preview})\n'
			if st.active_type != 'message' {
				if st.active_type.len > 0 {
					if !st.close_active_item(send_ev, 'completed') {
						return final_fr, pt_sum, ct_sum
					}
				}
				msg_id := if wt_st.next_hex_id_fn != unsafe { nil } {
					wt_st.next_hex_id_fn('msg') or { return final_fr, pt_sum, ct_sum }
				} else {
					return final_fr, pt_sum, ct_sum
				}
				idx := st.output_index
				if !st.emit(send_ev, 'response.output_item.added', '"output_index":${idx},"item":{"type":"message","id":${infra.jstr(msg_id)},"role":"assistant","status":"in_progress","content":[]}') {
					return final_fr, pt_sum, ct_sum
				}
				if !st.emit(send_ev, 'response.content_part.added', '"item_id":${infra.jstr(msg_id)},"output_index":${idx},"content_index":0,"part":{"type":"output_text","text":"","annotations":[]}') {
					return final_fr, pt_sum, ct_sum
				}
				st.active_type = 'message'
				st.active_id = msg_id
				st.active_sb = strings.new_builder(256)
				st.has_message_or_tool = true
			}
			st.active_sb.write_string(notice)
			st.text_sb.write_string(notice)
			if !st.emit_delta(send_ev, 'content', st.active_id, st.output_index, notice) {
				return final_fr, pt_sum, ct_sum
			}
			res_str := execute_server_tool(mut ctx, resp_id, conv_id, tc.name, tc.args_json)
			asst_calls << tokenizer.ChatToolCall{
				id:        tc.id
				call_type: 'function'
				name:      tc.name
				arguments: tc.args_json
			}
			tool_msgs << tokenizer.ChatMessage{
				role:         'tool'
				name:         tc.name
				tool_call_id: tc.id
				content:      res_str
			}
		}
		cur_msgs << tokenizer.ChatMessage{
			role:       'assistant'
			tool_calls: asst_calls
		}
		for tm in tool_msgs {
			cur_msgs << tm
		}
		prompt := tokenizer.render_chat_prompt(cur_msgs, prep.tools, prep.enable_think,
			prep.preserve_think, prep.custom_tpl)
		mut next_buf := &StreamServerToolBuf{}
		on_start := fn (_ int) bool {
			return true
		}
		on_delta := fn [send_ev, mut st, wt_st, mut next_buf, prep, round] (d contracts.StreamDelta) bool {
			if d.reasoning.len > 0 {
				if st.active_type != 'reasoning' {
					if st.active_type.len > 0 {
						if !st.close_active_item(send_ev, 'completed') {
							return false
						}
					}
					rs_id := if wt_st.next_hex_id_fn != unsafe { nil } {
						wt_st.next_hex_id_fn('rs') or {
							eprintln('[server] err=next_hex_id_failed prefix=rs')
							return false
						}
					} else {
						eprintln('[server] err=next_hex_id_unset prefix=rs')
						return false
					}
					idx := st.output_index
					if !st.emit(send_ev, 'response.output_item.added', '"output_index":${idx},"item":{"type":"reasoning","id":${infra.jstr(rs_id)},"status":"in_progress","summary":[],"content":[]}') {
						return false
					}
					if !st.emit(send_ev, 'response.reasoning_summary_part.added', '"item_id":${infra.jstr(rs_id)},"output_index":${idx},"summary_index":0,"part":{"type":"summary_text","text":""}') {
						return false
					}
					if !st.emit(send_ev, 'response.content_part.added', '"item_id":${infra.jstr(rs_id)},"output_index":${idx},"content_index":0,"part":{"type":"reasoning_text","text":""}') {
						return false
					}
					st.active_type = 'reasoning'
					st.active_id = rs_id
					st.active_sb = strings.new_builder(128)
				}
				st.active_sb.write_string(d.reasoning)
				st.reasoning_sb.write_string(d.reasoning)
				if !st.emit_delta(send_ev, 'reasoning', st.active_id, st.output_index, d.reasoning) {
					return false
				}
			}
			if d.content.len > 0 {
				if st.active_type != 'message' {
					if st.active_type.len > 0 {
						if !st.close_active_item(send_ev, 'completed') {
							return false
						}
					}
					msg_id := if wt_st.next_hex_id_fn != unsafe { nil } {
						wt_st.next_hex_id_fn('msg') or {
							eprintln('[server] err=next_hex_id_failed prefix=msg')
							return false
						}
					} else {
						eprintln('[server] err=next_hex_id_unset prefix=msg')
						return false
					}
					idx := st.output_index
					if !st.emit(send_ev, 'response.output_item.added', '"output_index":${idx},"item":{"type":"message","id":${infra.jstr(msg_id)},"role":"assistant","status":"in_progress","content":[]}') {
						return false
					}
					if !st.emit(send_ev, 'response.content_part.added', '"item_id":${infra.jstr(msg_id)},"output_index":${idx},"content_index":0,"part":{"type":"output_text","text":"","annotations":[]}') {
						return false
					}
					st.active_type = 'message'
					st.active_id = msg_id
					st.active_sb = strings.new_builder(256)
					st.has_message_or_tool = true
				}
				st.active_sb.write_string(d.content)
				st.text_sb.write_string(d.content)
				if !st.emit_delta(send_ev, 'content', st.active_id, st.output_index, d.content) {
					return false
				}
			}
			if tc := d.tool_call {
				if security.is_server_tool(tc.name) && round < max_server_tool_depth - 1 {
					next_buf.tcs << tc
				} else {
					if st.active_type.len > 0 {
						if !st.close_active_item(send_ev, 'completed') {
							return false
						}
					}
					rep := wt_st.tool_parser_hooks.repair_tool_call(tc, prep.tools, []string{}) or {
						eprintln('[web_tools] warn=${err.msg()}')
						infra.ToolCallRepairResult{
							name:     tc.name
							args:     tc.args.clone()
							repaired: false
						}
					}
					schema := infra.find_tool_schema_json(prep.tools, rep.name)
					args_json := wt_st.tool_parser_hooks.normalize_tool_args_json(rep.args, schema) or {
						eprintln('[web_tools] warn=${err.msg()}')
						'{}'
					}
					call_id := if wt_st.next_hex_id_fn != unsafe { nil } {
						wt_st.next_hex_id_fn('call') or {
							eprintln('[server] err=next_hex_id_failed prefix=call')
							return false
						}
					} else {
						eprintln('[server] err=next_hex_id_unset prefix=call')
						return false
					}
					fc_id := if wt_st.next_hex_id_fn != unsafe { nil } {
						wt_st.next_hex_id_fn('fc') or {
							eprintln('[server] err=next_hex_id_failed prefix=fc')
							return false
						}
					} else {
						eprintln('[server] err=next_hex_id_unset prefix=fc')
						return false
					}
					idx := st.output_index
					st.has_message_or_tool = true
					if st.tool_calls.len < openai.responses_max_tool_calls {
						st.tool_calls << tokenizer.ChatToolCall{
							id:        call_id
							call_type: 'function'
							name:      rep.name
							arguments: args_json
						}
					}
					if !st.emit(send_ev, 'response.output_item.added', '"output_index":${idx},"item":{"type":"function_call","id":${infra.jstr(fc_id)},"call_id":${infra.jstr(call_id)},"name":${infra.jstr(rep.name)},"arguments":"","status":"in_progress"}') {
						return false
					}
					if !st.emit(send_ev, 'response.function_call_arguments.delta', '"item_id":${infra.jstr(fc_id)},"output_index":${idx},"delta":${infra.jstr(args_json)}') {
						return false
					}
					if !st.emit(send_ev, 'response.function_call_arguments.done', '"item_id":${infra.jstr(fc_id)},"output_index":${idx},"arguments":${infra.jstr(args_json)}') {
						return false
					}
					fc_item := openai.resp_function_call_item_json(fc_id, call_id, rep.name, args_json,
						'completed')
					if !st.emit(send_ev, 'response.output_item.done', '"item_id":${infra.jstr(fc_id)},"output_index":${idx},"item":${fc_item}') {
						return false
					}
					st.completed_items << fc_item
					st.output_index++
					next_buf.client_tool_emitted = true
				}
			}
			return true
		}
		round_extras := followup_round_extras(&prep.fwd_extras, resp_id)
		pt, ct, _, _, fr := if wt_st.stream_scheduled_request_with_cache_fn != unsafe { nil } {
			wt_st.stream_scheduled_request_with_cache_fn(prompt, &prep.params, prep.loop_dec, false,
				prep.tools_json, prep.response_format_json, round_extras.request_id, on_start,
				on_delta)
		} else {
			0, 0, 0, 0, 'overloaded'
		}
		pt_sum += pt
		ct_sum += ct
		final_fr = if next_buf.client_tool_emitted { 'tool_calls' } else { fr }
		cur_tcs = next_buf.tcs.clone()
		if !st.write_ok || next_buf.client_tool_emitted || cur_tcs.len == 0 {
			break
		}
	}
	return final_fr, pt_sum, ct_sum
}

fn compute_injected_thinking_sig(cb fn (string, string, string) string, msg_id string, model_name string, thinking_text string) string {
	if model_name.trim_space().len == 0 {
		eprintln('[web_tools] WARN: thinking signature skipped due to empty model_name')
		return ''
	}
	if cb == unsafe { nil } {
		eprintln('[web_tools] WARN: thinking_sig_fn not wired; skipping thinking signature')
		return ''
	}
	return cb(msg_id, model_name, thinking_text)
}

pub fn (mut wt_st WebToolsState) stream_anthropic_server_tool_followup(mut conn net.TcpConn, mut emit infra.SseEmitState, msg_id string, msgs []tokenizer.ChatMessage, tools []tokenizer.ChatTool, enable_think bool, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, tools_json string, response_format_json string, fwd_extras &infra.RequestForwardExtras, init_tcs []contracts.ParsedToolCall, init_ct int) (string, int) {
	mut ctx := wt_st.get_tool_ctx()
	model_name := wt_st.cfg_store.snapshot().served_name
	conv_id := derive_conversation_id_from_msgs(msgs)
	mut cur_msgs := msgs.clone()
	mut cur_tcs := init_tcs.clone()
	mut ct_sum := init_ct
	mut stop_reason := 'end_turn'
	mut conn_ptr := &conn
	req_id_state := if wt_st.infra_st != unsafe { nil } {
		wt_st.infra_st.req_id_state
	} else {
		&infra.RequestIdStateBox(unsafe { nil })
	}

	for round in 1 .. max_server_tool_depth {
		if cur_tcs.len == 0 || !all_parsed_are_server_tools(cur_tcs) {
			break
		}
		items := parsed_tcs_to_server_items(wt_st.tool_parser_hooks, cur_tcs, tools, 'toolu_${msg_id}_r${round}')
		mut asst_calls := []tokenizer.ChatToolCall{}
		mut tool_msgs := []tokenizer.ChatMessage{}
		for tc in items {
			notice := '\n> 🔧 ${tc.name} …\n'
			mut nsb := strings.new_builder(128)
			if emit.blk_type != 'text' {
				if emit.blk_type.len > 0 {
					infra.sse_named_event(mut nsb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
					emit.blk_idx++
				}
				emit.blk_type = 'text'
				infra.sse_named_event(mut nsb, 'content_block_start', '{"type":"content_block_start","index":${emit.blk_idx},"content_block":{"type":"text","text":""}}')
			}
			infra.sse_named_event(mut nsb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"text_delta","text":${infra.jstr(notice)}}}')
			infra.write_sse_chunk(req_id_state, mut conn_ptr, nsb.str()) or {
				emit.write_ok = false
				return stop_reason, ct_sum
			}
			res_str := execute_server_tool(mut ctx, msg_id, conv_id, tc.name, tc.args_json)
			asst_calls << tokenizer.ChatToolCall{
				id:        tc.id
				call_type: 'function'
				name:      tc.name
				arguments: tc.args_json
			}
			tool_msgs << tokenizer.ChatMessage{
				role:         'tool'
				name:         tc.name
				tool_call_id: tc.id
				content:      res_str
			}
		}
		cur_msgs << tokenizer.ChatMessage{
			role:       'assistant'
			tool_calls: asst_calls
		}
		for tm in tool_msgs {
			cur_msgs << tm
		}
		prompt := tokenizer.render_chat_prompt(cur_msgs, tools, enable_think, true, '')
		mut next_buf := &StreamServerToolBuf{}
		on_start := fn (_ int) bool {
			return true
		}
		hooks := wt_st.tool_parser_hooks
		thinking_sig_fn := wt_st.thinking_sig_fn
		on_delta := fn [req_id_state, hooks, thinking_sig_fn, mut emit, mut conn_ptr, mut next_buf, msg_id, model_name, tools, round] (d contracts.StreamDelta) bool {
			mut dsb := strings.new_builder(128)
			if d.reasoning.len > 0 {
				if emit.blk_type != 'thinking' {
					if emit.blk_type.len > 0 {
						infra.sse_named_event(mut dsb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
						emit.blk_idx++
					}
					emit.blk_type = 'thinking'
					emit.text_sb = strings.new_builder(128)
					infra.sse_named_event(mut dsb, 'content_block_start', '{"type":"content_block_start","index":${emit.blk_idx},"content_block":{"type":"thinking","thinking":""}}')
				}
				emit.text_sb.write_string(d.reasoning)
				infra.sse_named_event(mut dsb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"thinking_delta","thinking":${infra.jstr(d.reasoning)}}}')
			}
			if d.content.len > 0 {
				if emit.blk_type != 'text' {
					if emit.blk_type.len > 0 {
						if emit.blk_type == 'thinking' {
							sig := compute_injected_thinking_sig(thinking_sig_fn, msg_id, model_name, emit.text_sb.str())
							infra.sse_named_event(mut dsb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"signature_delta","signature":${infra.jstr(sig)}}}')
						}
						infra.sse_named_event(mut dsb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
						emit.blk_idx++
					}
					emit.blk_type = 'text'
					infra.sse_named_event(mut dsb, 'content_block_start', '{"type":"content_block_start","index":${emit.blk_idx},"content_block":{"type":"text","text":""}}')
				}
				infra.sse_named_event(mut dsb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"text_delta","text":${infra.jstr(d.content)}}}')
			}
			if tc := d.tool_call {
				if security.is_server_tool(tc.name) && round < max_server_tool_depth - 1 {
					next_buf.tcs << tc
				} else {
					if emit.blk_type.len > 0 {
						if emit.blk_type == 'thinking' {
							sig := compute_injected_thinking_sig(thinking_sig_fn, msg_id, model_name, emit.text_sb.str())
							infra.sse_named_event(mut dsb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"signature_delta","signature":${infra.jstr(sig)}}}')
						}
						infra.sse_named_event(mut dsb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
						emit.blk_idx++
						emit.blk_type = ''
					}
					rep := hooks.repair_tool_call(tc, tools, []string{}) or {
						eprintln('[web_tools] warn=${err.msg()}')
						infra.ToolCallRepairResult{
							name:     tc.name
							args:     tc.args.clone()
							repaired: false
						}
					}
					schema := infra.find_tool_schema_json(tools, rep.name)
					args_json := hooks.normalize_tool_args_json(rep.args, schema) or {
						eprintln('[web_tools] warn=${err.msg()}')
						'{}'
					}
					tu_id := 'toolu_${msg_id}_r${round}_${emit.tool_idx}'
					emit.tool_idx++
					infra.sse_named_event(mut dsb, 'content_block_start', '{"type":"content_block_start","index":${emit.blk_idx},"content_block":{"type":"tool_use","id":${infra.jstr(tu_id)},"name":${infra.jstr(rep.name)},"input":{}}}')
					infra.sse_named_event(mut dsb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"input_json_delta","partial_json":${infra.jstr(args_json)}}}')
					infra.sse_named_event(mut dsb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
					emit.blk_idx++
					next_buf.client_tool_emitted = true
				}
			}
			if dsb.len > 0 {
				infra.write_sse_chunk(req_id_state, mut conn_ptr, dsb.str()) or {
					emit.write_ok = false
					return false
				}
			}
			return true
		}
		round_extras := followup_round_extras(fwd_extras, msg_id)
		_, ct, _, _, fr := if wt_st.stream_scheduled_request_with_cache_fn != unsafe { nil } {
			wt_st.stream_scheduled_request_with_cache_fn(prompt, params, loop_dec, false,
				tools_json, response_format_json, round_extras.request_id, on_start, on_delta)
		} else {
			0, 0, 0, 0, 'overloaded'
		}
		ct_sum += ct
		stop_reason = if next_buf.client_tool_emitted {
			'tool_use'
		} else if fr == 'length' {
			'max_tokens'
		} else {
			'end_turn'
		}
		cur_tcs = next_buf.tcs.clone()
		if !emit.write_ok || next_buf.client_tool_emitted || cur_tcs.len == 0 {
			break
		}
	}
	return stop_reason, ct_sum
}
