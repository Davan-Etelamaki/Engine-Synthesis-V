module openai

import contracts
import crypto.sha256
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

// ===== /v1/responses — Full OpenAI Responses API Parity + State Store =====

pub struct PreparedResponsesRequest {
pub:
	model_name                  string
	sys_instructions            string
	previous_response_id        string
	owner_key_hash              string
	store_flag                  bool
	stream                      bool
	msgs                        []tokenizer.ChatMessage
	media                       []infra.MediaAttachment
	tools                       []tokenizer.ChatTool
	custom_tool_names           map[string]bool
	tool_choice_none            bool
	parallel_tool_calls         bool = true
	include_encrypted_reasoning bool
	return_progress             bool
	params                      contracts.SamplerParams
	enable_think                bool
	preserve_think              bool
	custom_tpl                  string
	tools_json                  string
	response_format_json        string
	prompt                      string
	loop_dec                    contracts.LoopDecision
	metadata_json               string = '{}'
	truncation                  string = 'disabled'
	service_tier                string = 'default'
	safety_identifier           string
	prompt_cache_retention      string
pub mut:
	fwd_extras infra.RequestForwardExtras
}

pub fn responses_err(status http.Status, msg string, etype string, param string, code string) http.Response {
	return infra.responses_err(status, msg, etype, param, code)
}

pub fn responses_err_from(err_str string, fallback_param string) http.Response {
	return infra.responses_err_from(err_str, fallback_param)
}

pub fn resp_usage_json(prompt_toks int, comp_toks int, reasoning_toks int, cached_toks int) string {
	return resp_usage_json_with_cache_write(prompt_toks, comp_toks, reasoning_toks, cached_toks, 0)
}

pub fn resp_usage_json_with_cache_write(prompt_toks int, comp_toks int, reasoning_toks int, cached_toks int, cache_write_toks int) string {
	cw := if cache_write_toks > 0 { cache_write_toks } else { 0 }
	return '{"input_tokens":${prompt_toks},"input_tokens_details":{"cached_tokens":${cached_toks},"cache_write_tokens":${cw}},"prompt_tokens_details":{"cached_tokens":${cached_toks}},"output_tokens":${comp_toks},"output_tokens_details":{"reasoning_tokens":${reasoning_toks}},"total_tokens":${prompt_toks + comp_toks}}'
}

fn responses_turn_state_token(resp_id string) string {
	return 'ts_' + sha256.sum256('turn_state:${resp_id}'.bytes()).hex()[..16]
}

fn apply_responses_parity_headers(mut ctx OpenAiProtocolState, mut resp http.Response, resp_id string, reasoning_included bool) {
	infra.header_add_custom_logged(mut resp.header, 'x-esv-turn-state', responses_turn_state_token(resp_id))
	infra.header_add_custom_logged(mut resp.header, 'x-reasoning-included', if reasoning_included {
		'true'
	} else {
		'false'
	})
	active := ctx.metrics_snapshot().active_jobs
	cfg := ctx.cfg_store.snapshot()
	max_b := if cfg.max_batch_size > 0 { cfg.max_batch_size } else { 1 }
	mut pct := active * 100 / max_b
	if pct > 100 {
		pct = 100
	}
	infra.header_add_custom_logged(mut resp.header, 'x-esv-primary-used-percent', '${pct}')
	infra.header_add_custom_logged(mut resp.header, 'x-esv-primary-window-minutes', '1')
	infra.header_add_custom_logged(mut resp.header, 'x-esv-secondary-used-percent', '${pct}')
	infra.header_add_custom_logged(mut resp.header, 'x-esv-secondary-window-minutes', '60')
}

fn resp_reasoning_item_json_enc(rs_id string, status string, text string, enc_content string) string {
	enc_part := if enc_content.len > 0 {
		',"encrypted_content":${wire.jstr(enc_content)}'
	} else {
		''
	}
	sum_part := if text.len > 0 {
		'[{"type":"summary_text","text":${wire.jstr(text)}}]'
	} else {
		'[]'
	}
	return '{"type":"reasoning","id":${wire.jstr(rs_id)},"status":${wire.jstr(status)},"summary":${sum_part},"content":[{"type":"reasoning_text","text":${wire.jstr(text)}}]${enc_part}}'
}

fn resp_item_json(msg_id string, status string, text string) string {
	return resp_item_json_with_logprobs(msg_id, status, text, '')
}

pub fn response_format_requires_json_schema(rf_json string) (bool, bool) {
	return shared.response_format_requires_json_schema(rf_json)
}

pub fn validate_structured_json_schema_response_with_hooks(hooks contracts.CognitionProtocolHooks, schema_check_fn fn (string, string, []string) bool, rf_json string, output_text string, vocab_strs []string) bool {
	return shared.validate_structured_json_schema_response_with_hooks(hooks, schema_check_fn,
		rf_json, output_text, vocab_strs)
}

fn resp_item_json_with_logprobs(msg_id string, status string, text string, logprobs_json string) string {
	lp_part := if logprobs_json.len > 0 { ',"logprobs":${logprobs_json}' } else { '' }
	return '{"type":"message","id":${wire.jstr(msg_id)},"role":"assistant","status":${wire.jstr(status)},"content":[{"type":"output_text","text":${wire.jstr(text)},"annotations":[]${lp_part}}]}'
}

pub fn resp_function_call_item_json(fc_id string, call_id string, name string, args_json string, status string) string {
	return '{"type":"function_call","id":${wire.jstr(fc_id)},"call_id":${wire.jstr(call_id)},"name":${wire.jstr(name)},"arguments":${wire.jstr(args_json)},"status":${wire.jstr(status)}}'
}

fn resp_custom_tool_call_item_json(ctc_id string, call_id string, name string, raw_input string, status string) string {
	return '{"type":"custom_tool_call","id":${wire.jstr(ctc_id)},"call_id":${wire.jstr(call_id)},"name":${wire.jstr(name)},"input":${wire.jstr(raw_input)},"status":${wire.jstr(status)}}'
}

fn extract_custom_tool_input(tc contracts.ParsedToolCall, fallback_json string) string {
	if inp := tc.args['input'] {
		return inp
	}
	if tc.args.len == 1 {
		for _, v in tc.args {
			return v
		}
	}
	return fallback_json
}

fn resp_object_json(id string, created i64, srv_model string, status string, inc_reason string, err_msg string, output_json string, output_text string, usage_json string, prev_id string, store_flag bool) string {
	return resp_object_json_with_meta(id, created, srv_model, status, inc_reason, err_msg, output_json, output_text, usage_json, prev_id, store_flag, '{}')
}

fn resp_object_json_with_meta(id string, created i64, srv_model string, status string, inc_reason string, err_msg string, output_json string, output_text string, usage_json string, prev_id string, store_flag bool, metadata_json string) string {
	return resp_object_json_with_meta_code(id, created, srv_model, status, inc_reason, err_msg,
		if err_msg.len > 0 { 'internal_error' } else { '' }, output_json, output_text, usage_json,
		prev_id, store_flag, metadata_json)
}

fn resp_object_json_with_opts(id string, created i64, srv_model string, status string, inc_reason string, err_msg string, err_code string, output_json string, output_text string, usage_json string, prev_id string, store_flag bool, metadata_json string, truncation string, service_tier string, safety_identifier string, prompt_cache_retention string) string {
	base := resp_object_json_with_meta_code(id, created, srv_model, status, inc_reason, err_msg,
		err_code, output_json, output_text, usage_json, prev_id, store_flag, metadata_json)
	if !base.ends_with('}') {
		return base
	}
	mut extra := strings.new_builder(128)
	if truncation.len > 0 {
		extra.write_string(',"truncation":${wire.jstr(truncation)}')
	}
	if service_tier.len > 0 {
		extra.write_string(',"service_tier":${wire.jstr(service_tier)}')
	}
	if safety_identifier.len > 0 {
		extra.write_string(',"safety_identifier":${wire.jstr(safety_identifier)}')
	}
	if prompt_cache_retention.len > 0 {
		extra.write_string(',"prompt_cache_retention":${wire.jstr(prompt_cache_retention)}')
	}
	return '${base[..base.len - 1]}${extra.str()}}'
}

pub fn resp_object_json_with_meta_code(id string, created i64, srv_model string, status string, inc_reason string, err_msg string, err_code string, output_json string, output_text string, usage_json string, prev_id string, store_flag bool, metadata_json string) string {
	mut sb := strings.new_builder(512)
	prev_val := if prev_id.len > 0 { wire.jstr(prev_id) } else { 'null' }
	meta_val := if metadata_json.len > 0 { metadata_json } else { '{}' }
	sb.write_string('{"id":${wire.jstr(id)},"object":"response","created_at":${created},"created":${created},"model":${wire.jstr(srv_model)},"status":${wire.jstr(status)},"previous_response_id":${prev_val},"store":${store_flag},"metadata":${meta_val}')
	if inc_reason.len > 0 {
		sb.write_string(',"incomplete_details":{"reason":${wire.jstr(inc_reason)}}')
	}
	if err_msg.len > 0 {
		code_val := if err_code.len > 0 { err_code } else { 'internal_error' }
		sb.write_string(',"error":{"type":"error","code":${wire.jstr(code_val)},"message":${wire.jstr(err_msg)}}')
	}
	sb.write_string(',"output":[${output_json}],"output_text":${wire.jstr(output_text)}')
	if usage_json.len > 0 {
		sb.write_string(',"usage":${usage_json}')
	}
	sb.write_string('}')
	return sb.str()
}

fn run_responses_stream(mut ctx OpenAiProtocolState, prep &PreparedResponsesRequest, resp_id string, created i64, send_event fn (string, string) bool) (infra.StoredResponse, string, int, int, int, bool) {
	comp_secret := ctx.effective_compaction_secret_bytes()
	if prep.include_encrypted_reasoning && comp_secret.len < 32 {
		eprintln('[server] err=compaction_secret_unavailable resp_id=${resp_id}')
		return infra.StoredResponse{}, 'error', 0, 0, -1, false
	}
	mut st := &ResponsesStreamState{
		include_encrypted_reasoning: prep.include_encrypted_reasoning
		compaction_secret:           comp_secret
		tool_parser_hooks:           ctx.tool_parser_hooks
	}
	mut ctx_ptr := &ctx
	custom_names := prep.custom_tool_names.clone()
	mut run_extras := prep.fwd_extras
	if run_extras.request_id.len == 0 {
		run_extras.request_id = resp_id
	}
	if prep.return_progress {
		run_extras.on_progress = fn [mut st, send_event] (processed int, total int, cached int) bool {
			return st.emit(send_event, 'response.prefill.progress', '"processed_tokens":${processed},"total_tokens":${total},"cached_tokens":${cached}')
		}
	}

	on_start := fn [mut st, send_event, resp_id, created, prep] (_prompt_toks int) bool {
		st.started = true
		in_prog := resp_object_json_with_meta(resp_id, created, prep.model_name, 'in_progress', '', '', '', '', '', prep.previous_response_id, prep.store_flag, prep.metadata_json)
		if !st.emit(send_event, 'response.created', '"response":${in_prog}') { return false }
		return st.emit(send_event, 'response.in_progress', '"response":${in_prog}')
	}

	mut srv_buf := &infra.StreamServerToolBuf{}
	mut tc_tag_strip := &shared.ToolCallTagStripper{}
	emit_resp_content := fn [mut st, mut ctx_ptr, send_event] (chunk string) bool {
		if chunk.len == 0 || (st.active_type != 'message' && chunk.trim_space().len == 0) {
			return true
		}
		if st.active_type != 'message' {
			if st.active_type.len > 0 || st.tc_streaming {
				if !st.close_active_item(send_event, 'completed') {
					return false
				}
			}
			msg_id := next_hex_id(mut ctx_ptr, 'msg') or {
				eprintln('[server] err=next_hex_id_failed prefix=msg')
				return false
			}
			idx := st.output_index
			if !st.emit(send_event, 'response.output_item.added', '"output_index":${idx},"item":{"type":"message","id":${wire.jstr(msg_id)},"role":"assistant","status":"in_progress","content":[]}') {
				return false
			}
			if !st.emit(send_event, 'response.content_part.added', '"item_id":${wire.jstr(msg_id)},"output_index":${idx},"content_index":0,"part":{"type":"output_text","text":"","annotations":[]}') {
				return false
			}
			st.active_type = 'message'
			st.active_id = msg_id
			st.active_sb = strings.new_builder(256)
			st.has_message_or_tool = true
		}
		st.active_sb.write_string(chunk)
		st.text_sb.write_string(chunk)
		return st.emit_delta(send_event, 'content', st.active_id, st.output_index, chunk)
	}
	on_delta := fn [mut st, mut ctx_ptr, mut srv_buf, mut tc_tag_strip, emit_resp_content, send_event, custom_names, prep, resp_id, created] (d contracts.StreamDelta) bool {
		if d.error_code.len > 0 {
			safe_code := sanitize_stream_error_code(d.error_code)
			eprintln('[openai] err=stream_delta_error path=/v1/responses code=${safe_code} resp_id=${resp_id}')
			fail_resp := resp_object_json_with_meta_code(resp_id, created, prep.model_name, 'failed', '',
				'Stream parser failed', safe_code, '', '', '', prep.previous_response_id, false, prep.metadata_json)
			st.emit_checked(send_event, 'response.failed', '"error":{"type":"error","message":"Stream parser failed","code":${wire.jstr(safe_code)}},"response":${fail_resp}', resp_id)
			st.aborted_code = safe_code
			return false
		}
		if d.reasoning.len > 0 {
			if st.active_type != 'reasoning' {
				if st.active_type.len > 0 || st.tc_streaming {
					if !st.close_active_item(send_event, 'completed') {
						return false
					}
				}
				rs_id := next_hex_id(mut ctx_ptr, 'rs') or {
					eprintln('[server] err=next_hex_id_failed prefix=rs')
					return false
				}
				idx := st.output_index
				if !st.emit(send_event, 'response.output_item.added', '"output_index":${idx},"item":{"type":"reasoning","id":${wire.jstr(rs_id)},"status":"in_progress","summary":[],"content":[]}') {
					return false
				}
				if !st.emit(send_event, 'response.reasoning_summary_part.added', '"item_id":${wire.jstr(rs_id)},"output_index":${idx},"summary_index":0,"part":{"type":"summary_text","text":""}') {
					return false
				}
				st.active_type = 'reasoning'
				st.active_id = rs_id
				st.active_sb = strings.new_builder(128)
			}
			st.active_sb.write_string(d.reasoning)
			st.reasoning_sb.write_string(d.reasoning)
			if !st.emit_delta(send_event, 'reasoning', st.active_id, st.output_index, d.reasoning) {
				return false
			}
		}
		if d.content.len > 0 {
			content_chunk := if prep.tool_choice_none {
				stripped, _ := tc_tag_strip.feed_with_lps(d.content, []infra.TokenLogprob{}, []int{})
				stripped
			} else {
				d.content
			}
			if !emit_resp_content(content_chunk) {
				return false
			}
		}
		if td := d.tool_call_delta {
			if ctx_ptr.cfg_store.snapshot().server_tools_enabled && security.is_server_tool(td.name) {
				return true
			}
			if prep.tool_choice_none || (!prep.parallel_tool_calls && st.tool_calls.len >= 1) {
				return true
			}
			if td.is_start {
				if st.active_type.len > 0 || st.tc_streaming {
					if !st.close_active_item(send_event, 'completed') {
						return false
					}
				}
				call_id := next_hex_id(mut ctx_ptr, 'call') or {
					eprintln('[server] err=next_hex_id_failed prefix=call')
					return false
				}
				is_cust := custom_names[td.name]
				item_id := if is_cust {
					next_hex_id(mut ctx_ptr, 'ctc') or {
						eprintln('[server] err=next_hex_id_failed prefix=ctc')
						return false
					}
				} else {
					next_hex_id(mut ctx_ptr, 'fc') or {
						eprintln('[server] err=next_hex_id_failed prefix=fc')
						return false
					}
				}
				idx := st.output_index
				st.has_message_or_tool = true
				st.tc_streaming = true
				st.tc_closed_by_delta = false
				st.tc_closed_name = ''
				st.tc_id = item_id
				st.tc_call_id = call_id
				st.tc_name = td.name
				st.tc_is_custom = is_cust
				st.tc_arg_st.reset()
				st.tc_cur_schema = infra.find_tool_schema_json(prep.tools, td.name)
				st.tc_args_sb = strings.new_builder(128)
				if is_cust {
					if !st.emit(send_event, 'response.output_item.added', '"output_index":${idx},"item":{"type":"custom_tool_call","id":${wire.jstr(item_id)},"call_id":${wire.jstr(call_id)},"name":${wire.jstr(td.name)},"input":"","status":"in_progress"}') {
						return false
					}
				} else {
					st.tc_args_sb.write_u8(`{`)
					if !st.emit(send_event, 'response.output_item.added', '"output_index":${idx},"item":{"type":"function_call","id":${wire.jstr(item_id)},"call_id":${wire.jstr(call_id)},"name":${wire.jstr(td.name)},"arguments":"","status":"in_progress"}') {
						return false
					}
					if !st.emit_delta(send_event, 'fc_args', item_id, idx, '{') { return false }
				}
			}
			if st.tc_streaming && td.arg_key.len > 0 {
				idx := st.output_index
				if st.tc_is_custom {
					if td.arg_delta.len > 0 {
						st.tc_args_sb.write_string(td.arg_delta)
						if !st.emit_delta(send_event, 'ctc_input', st.tc_id, idx, td.arg_delta) {
							return false
						}
					}
				} else {
					is_new_key := td.arg_key != st.tc_arg_st.cur_key && td.arg_key !in st.tc_arg_st.seen_keys
					active_key := if st.tc_arg_st.cur_key.len > 0 && !st.tc_arg_st.ignore_cur && st.tc_arg_st.cur_key !in st.tc_arg_st.seen_keys {
						1
					} else {
						0
					}
					limit_hit := is_new_key && (st.tc_arg_st.seen_keys.len + active_key >= 512)
					if !limit_hit {
						frag := infra.advance_streamed_tool_arg_with_hooks(ctx_ptr.tool_parser_hooks, mut st.tc_arg_st, &td, st.tc_cur_schema)
						if frag.len > 0 {
							st.tc_args_sb.write_string(frag)
							if !st.emit_delta(send_event, 'fc_args', st.tc_id, idx, frag) {
								return false
							}
						}
					} else {
						fail_resp := resp_object_json_with_meta_code(resp_id, created, prep.model_name, 'failed', '',
							'Tool call argument key limit exceeded (max 512)', 'tool_args_key_limit_exceeded', '',
							st.text_sb.str(), '', prep.previous_response_id, false, prep.metadata_json)
						st.emit_checked(send_event, 'response.failed', '"error":{"type":"error","message":"Tool call argument key limit exceeded (max 512)","code":"tool_args_key_limit_exceeded"},"response":${fail_resp}', resp_id)
						st.aborted_code = 'tool_args_key_limit_exceeded'
						return false
					}
				}
			}
			if td.is_end && st.tc_streaming {
				closed_name := if td.name.len > 0 { td.name } else { st.tc_name }
				if !st.close_active_tool_item(send_event, 'completed') {
					return false
				}
				st.tc_closed_by_delta = true
				st.tc_closed_name = closed_name
			}
		}
		if tc := d.tool_call {
			if ctx_ptr.cfg_store.snapshot().server_tools_enabled && security.is_server_tool(tc.name) {
				if srv_buf.tcs.len < 64 {
					srv_buf.tcs << tc
				}
				return true
			}
			if prep.tool_choice_none || (!prep.parallel_tool_calls && st.tool_calls.len >= 1) {
				st.tc_streaming = false
				st.tc_closed_by_delta = false
				st.tc_closed_name = ''
				st.tc_arg_st.reset()
				return true
			}
			if !st.tc_streaming && st.tc_closed_by_delta && (st.tc_closed_name.len == 0 || st.tc_closed_name == tc.name) {
				st.tc_closed_by_delta = false
				st.tc_closed_name = ''
				return true
			}
			st.tc_closed_by_delta = false
			st.tc_closed_name = ''
			if !st.tc_streaming && st.active_type.len > 0 {
				if !st.close_active_item(send_event, 'completed') {
					return false
				}
			}
			rep := ctx_ptr.tool_parser_hooks.repair_tool_call(tc, prep.tools, []string{}) or {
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
			schema := infra.find_tool_schema_json(prep.tools, rep.name)
			args_json := ctx_ptr.tool_parser_hooks.normalize_tool_args_json(rep.args, schema) or {
				eprintln('[openai] warn=${err.msg()}')
				'{}'
			}
			was_streaming := st.tc_streaming
			call_id := if was_streaming {
				st.tc_call_id
			} else {
				next_hex_id(mut ctx_ptr, 'call') or {
					eprintln('[server] err=next_hex_id_failed prefix=call')
					return false
				}
			}
			idx := st.output_index
			st.has_message_or_tool = true
			if st.tool_calls.len < responses_max_tool_calls {
				st.tool_calls << tokenizer.ChatToolCall{
					id:        call_id
					call_type: 'function'
					name:      rep.name
					arguments: args_json
				}
			}
			is_cust := if was_streaming { st.tc_is_custom } else { custom_names[rep.name] }
			if is_cust {
				ctc_id := if was_streaming {
					st.tc_id
				} else {
					next_hex_id(mut ctx_ptr, 'ctc') or {
						eprintln('[server] err=next_hex_id_failed prefix=ctc')
						return false
					}
				}
				raw_inp := extract_custom_tool_input(rep_tc, args_json)
				if !was_streaming {
					if !st.emit(send_event, 'response.output_item.added', '"output_index":${idx},"item":{"type":"custom_tool_call","id":${wire.jstr(ctc_id)},"call_id":${wire.jstr(call_id)},"name":${wire.jstr(rep.name)},"input":"","status":"in_progress"}') {
						return false
					}
					if !st.emit(send_event, 'response.custom_tool_call_input.delta', '"item_id":${wire.jstr(ctc_id)},"output_index":${idx},"delta":${wire.jstr(raw_inp)}') {
						return false
					}
				}
				if !st.emit(send_event, 'response.custom_tool_call_input.done', '"item_id":${wire.jstr(ctc_id)},"output_index":${idx},"input":${wire.jstr(raw_inp)}') {
					return false
				}
				ctc_item := resp_custom_tool_call_item_json(ctc_id, call_id, rep.name, raw_inp, 'completed')
				if !st.emit(send_event, 'response.output_item.done', '"item_id":${wire.jstr(ctc_id)},"output_index":${idx},"item":${ctc_item}') {
					return false
				}
				st.completed_items << ctc_item
				st.output_index++
			} else {
				fc_id := if was_streaming {
					st.tc_id
				} else {
					next_hex_id(mut ctx_ptr, 'fc') or {
						eprintln('[server] err=next_hex_id_failed prefix=fc')
						return false
					}
				}
				if was_streaming {
					close_frag := infra.closing_tool_args_fragment_with_hooks(ctx_ptr.tool_parser_hooks, &st.tc_arg_st, st.tc_cur_schema)
					if !st.emit_delta(send_event, 'fc_args', fc_id, idx, close_frag) {
						return false
					}
				} else {
					if !st.emit(send_event, 'response.output_item.added', '"output_index":${idx},"item":{"type":"function_call","id":${wire.jstr(fc_id)},"call_id":${wire.jstr(call_id)},"name":${wire.jstr(rep.name)},"arguments":"","status":"in_progress"}') {
						return false
					}
					if !st.emit(send_event, 'response.function_call_arguments.delta', '"item_id":${wire.jstr(fc_id)},"output_index":${idx},"delta":${wire.jstr(args_json)}') {
						return false
					}
				}
				if !st.emit(send_event, 'response.function_call_arguments.done', '"item_id":${wire.jstr(fc_id)},"output_index":${idx},"arguments":${wire.jstr(args_json)}') {
					return false
				}
				fc_item := resp_function_call_item_json(fc_id, call_id, rep.name, args_json, 'completed')
				if !st.emit(send_event, 'response.output_item.done', '"item_id":${wire.jstr(fc_id)},"output_index":${idx},"item":${fc_item}') {
					return false
				}
				st.completed_items << fc_item
				st.output_index++
			}
			st.tc_streaming = false
			st.tc_id = ''
			st.tc_call_id = ''
			st.tc_name = ''
			st.tc_is_custom = false
			st.tc_arg_st.reset()
			st.tc_cur_schema = ''
			st.tc_args_sb = strings.new_builder(128)
		}
		return true
	}

	mut prompt_toks, mut comp_toks, _, _, mut finish_reason, esv_step, _, cached_prefix := ctx.stream_scheduled_request_with_cache(prep.prompt,
		&prep.params, prep.loop_dec, false, prep.tools_json, prep.response_format_json,
		&run_extras, on_start, on_delta)
	if prep.tool_choice_none && st.aborted_code.len == 0 && st.write_ok {
		tail_chunk, _ := tc_tag_strip.flush_with_lps()
		if tail_chunk.len > 0 {
			if !emit_resp_content(tail_chunk) {
				st.write_ok = false
			}
		}
	}
	if srv_buf.tcs.len > 0 && st.tool_calls.len == 0 && st.write_ok && st.aborted_code.len == 0 {
		finish_reason, prompt_toks, comp_toks = ctx.stream_responses_server_tool_followup(prep, resp_id, send_event, mut st, srv_buf.tcs, prompt_toks, comp_toks)
	}

	if st.aborted_code.len > 0 {
		eprintln('[engine-synthesis] /v1/responses abort stream=true resp_id=${resp_id} model=${prep.model_name} code=${st.aborted_code} prompt_toks=${prompt_toks} comp_toks=${comp_toks}')
		return infra.StoredResponse{}, 'error', prompt_toks, comp_toks, esv_step, false
	}
	if finish_reason == 'overloaded' && !st.started {
		eprintln('[engine-synthesis] /v1/responses overloaded stream=true resp_id=${resp_id} model=${prep.model_name} prompt_toks=${prompt_toks} comp_toks=${comp_toks}')
		return infra.StoredResponse{}, finish_reason, prompt_toks, comp_toks, esv_step, false
	}
	if !st.write_ok {
		eprintln('[engine-synthesis] /v1/responses sse_write_failed resp_id=${resp_id} model=${prep.model_name} prompt_toks=${prompt_toks} comp_toks=${comp_toks} finish_reason=${finish_reason}')
		return infra.StoredResponse{}, finish_reason, prompt_toks, comp_toks, esv_step, false
	}

	mut status := 'completed'
	mut inc_reason := ''
	mut err_msg := ''
	mut err_code := 'server_error'
	if finish_reason == 'length' {
		status = 'incomplete'
		inc_reason = 'max_output_tokens'
		eprintln('[engine-synthesis] /v1/responses incomplete stream=true resp_id=${resp_id} model=${prep.model_name} prompt_toks=${prompt_toks} comp_toks=${comp_toks} reason=max_output_tokens')
	} else if finish_reason in ['error', 'fault', 'cancelled', 'overloaded'] {
		eprintln('[engine-synthesis] /v1/responses abort stream=true resp_id=${resp_id} model=${prep.model_name} prompt_toks=${prompt_toks} comp_toks=${comp_toks} finish_reason=${finish_reason}')
		if finish_reason == 'cancelled' {
			status = 'incomplete'
			inc_reason = 'cancelled'
		} else {
			status = 'failed'
			if finish_reason == 'overloaded' {
				err_msg = 'Scheduler queue/batch capacity exceeded'
				err_code = 'overloaded'
			} else {
				err_msg = 'generation failed upstream'
			}
		}
	}

	reasoning_txt := st.reasoning_sb.str()
	reasoning_toks := if reasoning_txt.len > 0 { ctx.encode_prompt(reasoning_txt).len } else { 0 }
	cache_write_toks := if prep.prompt_cache_retention.len > 0 && prompt_toks > cached_prefix {
		prompt_toks - cached_prefix
	} else {
		0
	}
	usage_json := resp_usage_json_with_cache_write(prompt_toks, comp_toks, reasoning_toks, cached_prefix, cache_write_toks)

	if status == 'completed' && prep.response_format_json.trim_space().len > 0 {
		req_schema, bad_rf := response_format_requires_json_schema(prep.response_format_json)
		if bad_rf || (req_schema
			&& !validate_structured_json_schema_response_with_hooks(ctx.cognition_ops, ctx.validate_json_schema_output_fn, prep.response_format_json, st.text_sb.str(), ctx.vocab_strs)) {
			status = 'failed'
			err_code = 'schema_validation_failed'
			err_msg = 'Structured output failed json_schema validation'
		}
	}

	if status == 'failed' {
		if st.active_type.len > 0 || st.tc_streaming {
			st.close_active_item_checked(send_event, 'incomplete', resp_id)
		}
		fail_out_json := st.completed_items.join(',')
		st.completed_items.clear()
		fail_resp := resp_object_json_with_meta_code(resp_id, created, prep.model_name, status, '',
			err_msg, err_code, fail_out_json, st.text_sb.str(), usage_json,
			prep.previous_response_id, prep.store_flag, prep.metadata_json)
		st.emit_checked(send_event, 'response.failed', '"error":{"type":"error","message":${wire.jstr(err_msg)},"code":${wire.jstr(err_code)}},"response":${fail_resp}', resp_id)
		return infra.StoredResponse{
			id:                   resp_id
			created_at:           created
			model:                prep.model_name
			status:               status
			usage_json:           usage_json
			input_tokens:         prompt_toks
			output_tokens:        comp_toks
			instructions:         prep.sys_instructions
			previous_response_id: prep.previous_response_id
			owner_key_hash:       prep.owner_key_hash
			stored:               false
		}, finish_reason, prompt_toks, comp_toks, esv_step, true
	}

	item_status := if status == 'incomplete' { 'incomplete' } else { 'completed' }
	if st.active_type.len > 0 || st.tc_streaming {
		st.close_active_item_checked(send_event, item_status, resp_id)
	}
	if !prep.tool_choice_none && st.tool_calls.len == 0 && st.text_sb.len > 0 && prep.tools.len > 0 {
		raw_txt := st.text_sb.str()
		mut rec_tcs := []contracts.ParsedToolCall{}
		rep_tcs, _, any_rep := infra.finalize_tool_calls_with_repair_with_hooks(ctx.tool_parser_hooks, rec_tcs, raw_txt, finish_reason, prep.tools, []string{})
		if any_rep {
			rec_tcs = rep_tcs.clone()
		}
		if rec_tcs.len == 0 {
			_, _, wd_tcs := shared.apply_nonstream_wire_dialect(ctx.cognition_ops, map[string]json2.Any{}, raw_txt, '', true, prep.tool_choice_none, prep.parallel_tool_calls) or {
				eprintln('[engine-synthesis] /v1/responses err=${err.msg()} resp_id=${resp_id}')
				fail_resp := resp_object_json_with_meta_code(resp_id, created, prep.model_name, 'failed', '',
					'wire dialect callback failed', 'server_error', '', st.text_sb.str(), usage_json,
					prep.previous_response_id, false, prep.metadata_json)
				st.emit_checked(send_event, 'response.failed', '"error":{"type":"error","message":"wire dialect callback failed","code":"server_error"},"response":${fail_resp}', resp_id)
				return infra.StoredResponse{}, 'error', prompt_toks, comp_toks, esv_step, false
			}
			if wd_tcs.len > 0 {
				rec_tcs = wd_tcs.clone()
			}
		}
		for tc in rec_tcs {
			if !prep.parallel_tool_calls && st.tool_calls.len >= 1 {
				break
			}
			schema := infra.find_tool_schema_json(prep.tools, tc.name)
			args_json := ctx.tool_parser_hooks.normalize_tool_args_json(tc.args, schema) or {
				eprintln('[openai] warn=${err.msg()}')
				'{}'
			}
			call_id := next_hex_id(mut ctx, 'call') or {
				fail_resp := resp_object_json_with_meta_code(resp_id, created, prep.model_name, 'failed', '',
					'ID generation failed', 'server_error', '', st.text_sb.str(), usage_json,
					prep.previous_response_id, false, prep.metadata_json)
				st.emit_checked(send_event, 'response.failed', '"error":{"type":"error","message":"ID generation failed","code":"server_error"},"response":${fail_resp}', resp_id)
				return infra.StoredResponse{}, 'error', 0, 0, esv_step, false
			}
			idx := st.output_index
			st.has_message_or_tool = true
			if st.tool_calls.len < responses_max_tool_calls {
				st.tool_calls << tokenizer.ChatToolCall{
					id:        call_id
					call_type: 'function'
					name:      tc.name
					arguments: args_json
				}
			}
			if custom_names[tc.name] {
				ctc_id := next_hex_id(mut ctx, 'ctc') or {
					fail_resp := resp_object_json_with_meta_code(resp_id, created, prep.model_name, 'failed', '',
						'ID generation failed', 'server_error', '', st.text_sb.str(), usage_json,
						prep.previous_response_id, false, prep.metadata_json)
					st.emit_checked(send_event, 'response.failed', '"error":{"type":"error","message":"ID generation failed","code":"server_error"},"response":${fail_resp}', resp_id)
					return infra.StoredResponse{}, 'error', 0, 0, esv_step, false
				}
				raw_inp := extract_custom_tool_input(tc, args_json)
				st.emit_checked(send_event, 'response.output_item.added', '"output_index":${idx},"item":{"type":"custom_tool_call","id":${wire.jstr(ctc_id)},"call_id":${wire.jstr(call_id)},"name":${wire.jstr(tc.name)},"input":"","status":"in_progress"}', resp_id)
				st.emit_checked(send_event, 'response.custom_tool_call_input.delta', '"item_id":${wire.jstr(ctc_id)},"output_index":${idx},"delta":${wire.jstr(raw_inp)}', resp_id)
				st.emit_checked(send_event, 'response.custom_tool_call_input.done', '"item_id":${wire.jstr(ctc_id)},"output_index":${idx},"input":${wire.jstr(raw_inp)}', resp_id)
				ctc_item := resp_custom_tool_call_item_json(ctc_id, call_id, tc.name, raw_inp, item_status)
				st.emit_checked(send_event, 'response.output_item.done', '"item_id":${wire.jstr(ctc_id)},"output_index":${idx},"item":${ctc_item}', resp_id)
				st.completed_items << ctc_item
			} else {
				fc_id := next_hex_id(mut ctx, 'fc') or {
					fail_resp := resp_object_json_with_meta_code(resp_id, created, prep.model_name, 'failed', '',
						'ID generation failed', 'server_error', '', st.text_sb.str(), usage_json,
						prep.previous_response_id, false, prep.metadata_json)
					st.emit_checked(send_event, 'response.failed', '"error":{"type":"error","message":"ID generation failed","code":"server_error"},"response":${fail_resp}', resp_id)
					return infra.StoredResponse{}, 'error', 0, 0, esv_step, false
				}
				st.emit_checked(send_event, 'response.output_item.added', '"output_index":${idx},"item":{"type":"function_call","id":${wire.jstr(fc_id)},"call_id":${wire.jstr(call_id)},"name":${wire.jstr(tc.name)},"arguments":"","status":"in_progress"}', resp_id)
				st.emit_checked(send_event, 'response.function_call_arguments.delta', '"item_id":${wire.jstr(fc_id)},"output_index":${idx},"delta":${wire.jstr(args_json)}', resp_id)
				st.emit_checked(send_event, 'response.function_call_arguments.done', '"item_id":${wire.jstr(fc_id)},"output_index":${idx},"arguments":${wire.jstr(args_json)}', resp_id)
				fc_item := resp_function_call_item_json(fc_id, call_id, tc.name, args_json, item_status)
				st.emit_checked(send_event, 'response.output_item.done', '"item_id":${wire.jstr(fc_id)},"output_index":${idx},"item":${fc_item}', resp_id)
				st.completed_items << fc_item
			}
			st.output_index++
		}
	}
	raw_output_text := st.text_sb.str()
	output_text, out_guard := ctx.apply_output_security_guards(map[string]json2.Any{}, '/v1/responses',
		prep.prompt, raw_output_text, []contracts.ParsedToolCall{}, finish_reason)
	// Fail closed only when output guard is unwired; wired guard findings emit
	// sanitized output cleanly instead of aborting the stream with response.failed.
	if 'output_guard_unwired' in out_guard.audit_reasons {
		eprintln('[server] err=output_guard_rejected path=/v1/responses resp_id=${resp_id}')
		if st.started || st.output_index > 0 {
			fail_resp := resp_object_json_with_meta_code(resp_id, created, prep.model_name, 'failed', '',
				'Output security guard unavailable or rejected response', 'output_guard_failed', '', '', usage_json,
				prep.previous_response_id, false, prep.metadata_json)
			st.emit_checked(send_event, 'response.failed', '"error":{"type":"error","message":"Output security guard unavailable or rejected response","code":"output_guard_failed"},"response":${fail_resp}', resp_id)
		}
		return infra.StoredResponse{}, 'output_guard_unwired', 0, 0, esv_step, false
	}

	if !st.has_message_or_tool {
		msg_id := next_hex_id(mut ctx, 'msg') or {
			fail_resp := resp_object_json_with_meta_code(resp_id, created, prep.model_name, 'failed', '',
				'ID generation failed', 'server_error', '', output_text, usage_json,
				prep.previous_response_id, false, prep.metadata_json)
			st.emit_checked(send_event, 'response.failed', '"error":{"type":"error","message":"ID generation failed","code":"server_error"},"response":${fail_resp}', resp_id)
			return infra.StoredResponse{}, 'error', 0, 0, esv_step, false
		}
		idx := st.output_index
		st.emit_checked(send_event, 'response.output_item.added', '"output_index":${idx},"item":{"type":"message","id":${wire.jstr(msg_id)},"role":"assistant","status":"in_progress","content":[]}', resp_id)
		st.emit_checked(send_event, 'response.content_part.added', '"item_id":${wire.jstr(msg_id)},"output_index":${idx},"content_index":0,"part":{"type":"output_text","text":"","annotations":[]}', resp_id)
		st.active_type = 'message'
		st.active_id = msg_id
		st.active_sb = strings.new_builder(16)
		st.close_active_item_checked(send_event, item_status, resp_id)
	}

	output_json := st.completed_items.join(',')
	st.completed_items.clear()

	mut full_msgs := prep.msgs.clone()
	full_msgs << tokenizer.ChatMessage{
		role:              'assistant'
		content:           output_text
		reasoning_content: reasoning_txt
		tool_calls:        st.tool_calls.clone()
	}

	can_store := prep.store_flag && ctx.resp_store != unsafe { nil } && finish_reason != 'cancelled'
	rec := infra.StoredResponse{
		id:                   resp_id
		created_at:           created
		model:                prep.model_name
		status:               status
		incomplete_reason:    inc_reason
		messages:             full_msgs
		media:                prep.media.clone()
		output_json:          output_json
		output_text:          output_text
		usage_json:           usage_json
		input_tokens:         prompt_toks
		output_tokens:        comp_toks
		instructions:         prep.sys_instructions
		previous_response_id: prep.previous_response_id
		owner_key_hash:       prep.owner_key_hash
		stored:               can_store
	}
	if can_store {
		ctx.resp_store.put(&rec)
		if ctx.responses_meta != unsafe { nil } {
			responses_meta_put_in(mut ctx.responses_meta, resp_id, prep.metadata_json)
		}
	} else if prep.store_flag && ctx.resp_store == unsafe { nil } {
		eprintln('[server] err=resp_store_unwired resp_id=${resp_id}')
	}

	final_resp := resp_object_json_with_opts(resp_id, created, prep.model_name, status, inc_reason,
		'', '', output_json, output_text, usage_json, prep.previous_response_id,
		can_store, prep.metadata_json, prep.truncation, prep.service_tier,
		prep.safety_identifier, prep.prompt_cache_retention)
	if status == 'incomplete' {
		st.emit_checked(send_event, 'response.incomplete', '"response":${final_resp}', resp_id)
	} else {
		st.emit_checked(send_event, 'response.completed', '"response":${final_resp}', resp_id)
	}
	return rec, finish_reason, prompt_toks, comp_toks, esv_step, true
}

pub fn request_owner_principal_hash(mut ctx OpenAiProtocolState, req http.Request) string {
	k := wire.extract_presented_api_key(req)
	if k.len > 0 {
		return sha256.sum256(k.bytes()).hex()
	}
	cookie := wire.extract_session_cookie(req)
	if cookie.len > 0 && ctx.cookie_signer.verify_session(cookie, time.now().unix()) {
		return sha256.sum256('session:${cookie}'.bytes()).hex()
	}
	return ''
}

pub fn caller_can_access_response(mut ctx OpenAiProtocolState, req http.Request, owner_hash string) bool {
	if owner_hash.len == 0 {
		return false
	}
	presented := wire.extract_presented_api_key(req)
	if presented.len > 0 {
		caller_hash := sha256.sum256(presented.bytes()).hex()
		if security.constant_time_eq(caller_hash, owner_hash) {
			return true
		}
		master_key := ctx.active_api_key()
		if master_key.len > 0 && security.constant_time_eq(presented, master_key) {
			return true
		}
		return ctx.scoped_auth.is_configured() && ctx.scoped_auth.authorize(presented, .admin)
	}
	cookie := wire.extract_session_cookie(req)
	if cookie.len > 0 && ctx.cookie_signer.verify_session(cookie, time.now().unix()) {
		sess_hash := sha256.sum256('session:${cookie}'.bytes()).hex()
		return security.constant_time_eq(sess_hash, owner_hash)
	}
	return false
}

pub fn handle_get_response(mut ctx OpenAiProtocolState, req http.Request, id string) http.Response {
	if ctx.resp_store == unsafe { nil } {
		return responses_err(.service_unavailable, 'Response store unavailable.', 'server_error', '', 'store_unavailable')
	}
	rec := ctx.resp_store.get(id) or {
		return responses_err(.not_found, 'Response `${id}` not found.', 'invalid_request_error', '', 'resource_not_found')
	}
	if !caller_can_access_response(mut ctx, req, rec.owner_key_hash) {
		return responses_err(.not_found, 'Response `${id}` not found.', 'invalid_request_error', '', 'resource_not_found')
	}
	meta_json := if ctx.responses_meta != unsafe { nil } {
		responses_meta_get_in(mut ctx.responses_meta, rec.id)
	} else {
		'{}'
	}
	body := resp_object_json_with_meta(rec.id, rec.created_at, rec.model, rec.status, rec.incomplete_reason, '', rec.output_json, rec.output_text, rec.usage_json, rec.previous_response_id, rec.stored, meta_json)
	etag := '"${sha256.sum256(body.bytes()).hex()[..16]}"'
	req_id := infra.resolve_request_id(ctx.req_id_state, req)
	inm := infra.header_get_custom_opt(req.header, 'If-None-Match').trim_space()
	if inm.len > 0 && security.constant_time_eq(inm, etag) {
		mut hdr := http.new_header()
		hdr.add_custom('ETag', etag) or {
			eprintln('[server] warn=set_etag_failed err=${err}')
		}
		hdr.add_custom('X-Request-Id', req_id) or {
			eprintln('[server] warn=set_req_id_failed err=${err}')
		}
		return http.new_response(
			status: .not_modified
			header: hdr
			body:   ''
		)
	}
	mut resp := wire.json_resp(.ok, body)
	infra.header_add_custom_logged(mut resp.header, 'ETag', etag)
	infra.header_add_custom_logged(mut resp.header, 'X-Request-Id', req_id)
	apply_responses_parity_headers(mut ctx, mut resp, rec.id, rec.output_json.contains('"type":"reasoning"'))
	return resp
}

pub fn handle_delete_response(mut ctx OpenAiProtocolState, req http.Request, id string) http.Response {
	if ctx.resp_store == unsafe { nil } {
		return responses_err(.service_unavailable, 'Response store unavailable.', 'server_error', '', 'store_unavailable')
	}
	rec := ctx.resp_store.get(id) or {
		return responses_err(.not_found, 'Response `${id}` not found.', 'invalid_request_error', '', 'resource_not_found')
	}
	if !caller_can_access_response(mut ctx, req, rec.owner_key_hash) {
		return responses_err(.not_found, 'Response `${id}` not found.', 'invalid_request_error', '', 'resource_not_found')
	}
	if !ctx.resp_store.delete(id) {
		return responses_err(.not_found, 'Response `${id}` not found.', 'invalid_request_error', '', 'resource_not_found')
	}
	if ctx.responses_meta != unsafe { nil } {
		responses_meta_delete_in(mut ctx.responses_meta, id)
	}
	return wire.json_resp(.ok, '{"id":${wire.jstr(id)},"object":"response","deleted":true}')
}

pub fn handle_responses(mut ctx OpenAiProtocolState, req http.Request) http.Response {
	if req.method != .post {
		return wire.err_resp(.method_not_allowed, 'Method not allowed', 'method_not_allowed')
	}
	m := wire.decode_json_object(req.data) or {
		eprintln('[engine-synthesis] /v1/responses invalid_json: ${err}')
		return responses_err(.bad_request, 'Invalid JSON body', 'invalid_request_error', '', 'invalid_json')
	}

	mut prep := prepare_responses_prompt_for_req(mut ctx, req, m, none, false) or {
		eprintln('[engine-synthesis] /v1/responses prepare_failed: ${err}')
		return responses_err_from('${err}', 'input')
	}

	active_req_id := infra.resolve_request_id(ctx.req_id_state, req)
	prep.fwd_extras.request_id = active_req_id
	resp_id := next_hex_id(mut ctx, 'resp') or {
		return wire.err_resp(.internal_server_error, 'ID generation failed', 'server_error')
	}
	created := time.now().unix()

	if prep.stream {
		mut emit := &infra.SseEmitState{}
		send_ev := fn [mut emit] (ev_type string, payload string) bool {
			infra.sse_named_event(mut emit.text_sb, ev_type, payload)
			return true
		}
		_, finish_reason, prompt_toks, _, esv_step, ok := run_responses_stream(mut ctx, &prep, resp_id, created, send_ev)
		sse_body := emit.text_sb.str()
		if !ok {
			if finish_reason == 'overloaded' {
				return responses_err(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded_error', '', 'overloaded')
			}
			if sse_body.contains('event: response.failed\n') {
				budget := ctx.compute_budget_for_request(prompt_toks, &prep.params, prep.enable_think, &prep.fwd_extras)
				mut fresp := infra.apply_request_id_header(with_openai_budget_headers(wire.with_step_header(infra.text_resp(.ok, 'text/event-stream', sse_body), esv_step), budget), active_req_id)
				apply_responses_parity_headers(mut ctx, mut fresp, resp_id, sse_body.contains('response.reasoning_text.delta'))
				return fresp
			}
			if finish_reason == 'output_guard_unwired' {
				return responses_err(.service_unavailable, 'Output security guard unavailable', 'server_error', '', 'output_guard_unwired')
			}
			return responses_err(.internal_server_error, 'Response generation failed', 'server_error', '', 'server_error')
		}
		budget := ctx.compute_budget_for_request(prompt_toks, &prep.params, prep.enable_think, &prep.fwd_extras)
		mut sresp := infra.apply_request_id_header(with_openai_budget_headers(wire.with_step_header(infra.text_resp(.ok, 'text/event-stream', sse_body), esv_step), budget), active_req_id)
		apply_responses_parity_headers(mut ctx, mut sresp, resp_id, sse_body.contains('response.reasoning_text.delta'))
		return sresp
	}

	deltas, mut prompt_toks, mut comp_toks, _acc_pred, _rej_pred, mut finish_reason, esv_step, resp_lps, _, cached_prefix := ctx.run_scheduled_request_with_cache(prep.prompt,
		&prep.params, prep.loop_dec, false, prep.tools_json, prep.response_format_json, &prep.fwd_extras)
	if finish_reason == 'overloaded' {
		eprintln('[engine-synthesis] /v1/responses overloaded stream=false resp_id=${resp_id} model=${prep.model_name} prompt_toks=${prompt_toks} comp_toks=${comp_toks}')
		return responses_err(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded_error', '', 'overloaded')
	}

	mut reason_sb := strings.new_builder(128)
	mut text_sb := strings.new_builder(256)
	mut parsed_tcs := []contracts.ParsedToolCall{}
	for d in deltas {
		if d.error_code.len > 0 {
			safe_code := sanitize_stream_error_code(d.error_code)
			eprintln('[openai] err=stream_delta_error path=/v1/responses code=${safe_code} resp_id=${resp_id}')
			return responses_err(.bad_gateway, 'Stream parser failed', 'server_error', '', safe_code)
		}
		if d.reasoning.len > 0 {
			reason_sb.write_string(d.reasoning)
		}
		if d.content.len > 0 {
			text_sb.write_string(d.content)
		}
		if tc := d.tool_call {
			if prep.tool_choice_none || (!prep.parallel_tool_calls && parsed_tcs.len >= 1) {
				continue
			}
			parsed_tcs << tc
		}
	}
	mut reasoning_txt := reason_sb.str()
	raw_text_before_strip := text_sb.str()
	mut text := raw_text_before_strip
	if !prep.tool_choice_none && prep.tools.len > 0 {
		repaired_tcs, repaired_text, any_rep := infra.finalize_tool_calls_with_repair_with_hooks(ctx.tool_parser_hooks, parsed_tcs, text,
			finish_reason, prep.tools, []string{})
		if any_rep {
			parsed_tcs = repaired_tcs.clone()
			text = repaired_text
		}
	}
	wd_t, wd_r, resp_wd_tcs := shared.apply_nonstream_wire_dialect(ctx.cognition_ops, m, text, reasoning_txt,
		parsed_tcs.len == 0, prep.tool_choice_none, prep.parallel_tool_calls) or {
		return responses_err(.service_unavailable, err.msg(), 'server_error', '', 'callback_unwired')
	}
	text = if prep.tool_choice_none {
		strip_tool_call_delimiters(wd_t)
	} else {
		wd_t
	}
	reasoning_txt = wd_r
	if resp_wd_tcs.len > 0 {
		parsed_tcs << resp_wd_tcs
	}
	text, reasoning_txt, finish_reason, prompt_toks, comp_toks = ctx.maybe_run_responses_server_tools(&prep, resp_id, text, reasoning_txt, mut parsed_tcs, finish_reason, prompt_toks, comp_toks)
	guarded_resp_text, resp_guard := ctx.apply_output_security_guards(m, '/v1/responses',
		prep.prompt, text, parsed_tcs, finish_reason)
	text = guarded_resp_text
	guarded_resp_reason, resp_reason_guard := ctx.apply_output_security_guards(m, '/v1/responses',
		prep.prompt, reasoning_txt, []contracts.ParsedToolCall{}, finish_reason)
	reasoning_txt = guarded_resp_reason
	// Fail closed when output guard is unwired; keep sanitized-200 +
	// X-ESV-Audit-Passed: false for wired guard findings asserted by input_security_guards_test.v.
	if 'output_guard_unwired' in resp_guard.audit_reasons
		|| 'output_guard_unwired' in resp_reason_guard.audit_reasons {
		return responses_err(.service_unavailable, 'Output security guard unavailable', 'server_error', '', 'output_guard_unwired')
	}
	mut tcalls := []tokenizer.ChatToolCall{}
	mut fc_items := []string{}
	for tc in parsed_tcs {
		if prep.tool_choice_none || (!prep.parallel_tool_calls && tcalls.len >= 1) {
			break
		}
		schema := infra.find_tool_schema_json(prep.tools, tc.name)
		args_json := ctx.tool_parser_hooks.normalize_tool_args_json(tc.args, schema) or {
			eprintln('[openai] warn=${err.msg()}')
			'{}'
		}
		call_id := next_hex_id(mut ctx, 'call') or {
			return wire.err_resp(.internal_server_error, 'ID generation failed', 'server_error')
		}
		tcalls << tokenizer.ChatToolCall{
			id:        call_id
			call_type: 'function'
			name:      tc.name
			arguments: args_json
		}
		if prep.custom_tool_names[tc.name] {
			ctc_id := next_hex_id(mut ctx, 'ctc') or {
				return wire.err_resp(.internal_server_error, 'ID generation failed', 'server_error')
			}
			raw_inp := extract_custom_tool_input(tc, args_json)
			fc_items << resp_custom_tool_call_item_json(ctc_id, call_id, tc.name, raw_inp, 'completed')
		} else {
			fc_id := next_hex_id(mut ctx, 'fc') or {
				return wire.err_resp(.internal_server_error, 'ID generation failed', 'server_error')
			}
			fc_items << resp_function_call_item_json(fc_id, call_id, tc.name, args_json, 'completed')
		}
	}
	reasoning_toks := if reasoning_txt.len > 0 { ctx.encode_prompt(reasoning_txt).len } else { 0 }
	cache_write_toks := if prep.prompt_cache_retention.len > 0 && prompt_toks > cached_prefix {
		prompt_toks - cached_prefix
	} else {
		0
	}
	usage_json := resp_usage_json_with_cache_write(prompt_toks, comp_toks, reasoning_toks, cached_prefix, cache_write_toks)

	mut status := 'completed'
	mut inc_reason := ''
	mut err_msg := ''
	if finish_reason == 'length' {
		status = 'incomplete'
		inc_reason = 'max_output_tokens'
		eprintln('[engine-synthesis] /v1/responses incomplete stream=false resp_id=${resp_id} model=${prep.model_name} prompt_toks=${prompt_toks} comp_toks=${comp_toks} reason=max_output_tokens')
	} else if finish_reason in ['error', 'fault', 'cancelled'] {
		eprintln('[engine-synthesis] /v1/responses abort stream=false resp_id=${resp_id} model=${prep.model_name} prompt_toks=${prompt_toks} comp_toks=${comp_toks} finish_reason=${finish_reason}')
		if finish_reason == 'cancelled' {
			status = 'incomplete'
			inc_reason = 'cancelled'
		} else {
			status = 'failed'
			err_msg = 'generation failed upstream'
		}
	}

	budget := ctx.compute_budget_for_request(prompt_toks, &prep.params, prep.enable_think, &prep.fwd_extras)
	if status == 'failed' {
		body := resp_object_json_with_meta(resp_id, created, prep.model_name, status, '', err_msg, '', '', usage_json, prep.previous_response_id, prep.store_flag, prep.metadata_json)
		return with_openai_budget_headers(wire.with_step_header(wire.json_resp(.internal_server_error, body), esv_step), budget)
	}

	item_status := if status == 'incomplete' { 'incomplete' } else { 'completed' }
	mut out_items := []string{}
	if reasoning_txt.len > 0 {
		enc_c := if prep.include_encrypted_reasoning {
			c_secret := ctx.effective_compaction_secret_bytes()
			if c_secret.len < 32 {
				return responses_err(.service_unavailable, 'Compaction secret unavailable.', 'server_error', '', 'compaction_secret_unavailable')
			}
			sign_compaction_summary(c_secret, reasoning_txt)
		} else {
			''
		}
		rs_id := next_hex_id(mut ctx, 'rs') or {
			return wire.err_resp(.internal_server_error, 'ID generation failed', 'server_error')
		}
		out_items << resp_reasoning_item_json_enc(rs_id, item_status, reasoning_txt, enc_c)
	}
	if text.trim_space().len > 0 || fc_items.len == 0 {
		if prep.response_format_json.len > 0 && text.trim_space().starts_with('{') {
			text = contracts.repair_latex_json_escapes(text)
		}
		msg_id := next_hex_id(mut ctx, 'msg') or {
			return wire.err_resp(.internal_server_error, 'ID generation failed', 'server_error')
		}
		eff_resp_lps := if prep.tool_choice_none && prep.fwd_extras.want_logprobs && resp_lps.len > 0 {
			strip_logprobs_for_tool_choice_none(mut ctx, raw_text_before_strip, resp_lps)
		} else {
			resp_lps
		}
		lp_json := if prep.fwd_extras.want_logprobs {
			if eff_resp_lps.len > 0 {
				format_responses_logprobs_array_json(mut ctx, eff_resp_lps, prep.fwd_extras.top_logprobs)
			} else {
				'[]'
			}
		} else {
			''
		}
		req_schema, bad_rf := response_format_requires_json_schema(prep.response_format_json)
		if bad_rf || (req_schema
			&& !validate_structured_json_schema_response_with_hooks(ctx.cognition_ops, ctx.validate_json_schema_output_fn, prep.response_format_json, text, ctx.vocab_strs)) {
			eprintln('[engine-synthesis] warn=json_schema_pda_validation_failed resp_id=${resp_id}')
			return responses_err(.unprocessable_entity, 'Structured output failed json_schema validation',
				'invalid_response_error', '', 'schema_validation_failed')
		}
		out_items << resp_item_json_with_logprobs(msg_id, item_status, text, lp_json)
	}
	for fci in fc_items {
		out_items << fci
	}
	output_json := out_items.join(',')

	mut full_msgs := prep.msgs.clone()
	full_msgs << tokenizer.ChatMessage{
		role:              'assistant'
		content:           text
		reasoning_content: reasoning_txt
		tool_calls:        tcalls
	}
	can_store := prep.store_flag && ctx.resp_store != unsafe { nil } && finish_reason != 'cancelled'
	if can_store {
		ctx.resp_store.put(&infra.StoredResponse{
			id:                   resp_id
			created_at:           created
			model:                prep.model_name
			status:               status
			incomplete_reason:    inc_reason
			messages:             full_msgs
			media:                prep.media.clone()
			output_json:          output_json
			output_text:          text
			usage_json:           usage_json
			input_tokens:         prompt_toks
			output_tokens:        comp_toks
			instructions:         prep.sys_instructions
			previous_response_id: prep.previous_response_id
			owner_key_hash:       request_owner_principal_hash(mut ctx, req)
			stored:               true
		})
		if ctx.responses_meta != unsafe { nil } {
			responses_meta_put_in(mut ctx.responses_meta, resp_id, prep.metadata_json)
		}
	} else if prep.store_flag && ctx.resp_store == unsafe { nil } {
		eprintln('[server] err=resp_store_unwired resp_id=${resp_id}')
	}

	mut body := resp_object_json_with_opts(resp_id, created, prep.model_name, status, inc_reason, '', '',
		output_json, text, usage_json, prep.previous_response_id, can_store, prep.metadata_json,
		prep.truncation, prep.service_tier, prep.safety_identifier, prep.prompt_cache_retention)
	if prep.response_format_json.trim_space().len > 0 && text.trim_space().starts_with('{')
		&& body.ends_with('}') {
		if ctx.cognition_ops.extract_structured_logprob_spans == unsafe { nil } {
			return responses_err(.service_unavailable, 'cognition_ops.extract_structured_logprob_spans callback is not wired', 'server_error', '', 'callback_unwired')
		}
		spans := ctx.cognition_ops.extract_structured_logprob_spans(text)
		if spans.len > 0 {
			body = '${body[..body.len - 1]},"structured_field_spans":${spans.len}}'
		}
	}
	mut resp_out := with_openai_budget_headers(wire.with_step_header(wire.json_resp(.ok, body), esv_step), budget)
	infra.header_add_custom_logged(mut resp_out.header, 'X-ESV-Audit-Passed', if resp_guard.audit_passed && resp_reason_guard.audit_passed {
		'true'
	} else {
		'false'
	})
	apply_responses_parity_headers(mut ctx, mut resp_out, resp_id, reasoning_txt.len > 0)
	return infra.apply_request_id_header(resp_out, active_req_id)
}

pub fn stream_responses_map(mut ctx OpenAiProtocolState, m map[string]json2.Any, mut conn net.TcpConn) {
	conn_req_id, conn_req := infra.get_conn_request_context(ctx.req_id_state, conn.handle)
	mut prep := prepare_responses_prompt_for_req(mut ctx, conn_req, m, none, false) or {
		eprintln('[engine-synthesis] /v1/responses prepare_failed stream=true: ${err}')
		infra.write_http_response_logged(mut conn, responses_err_from('${err}', 'input'), false, '/v1/responses')
		return
	}

	resp_id := next_hex_id(mut ctx, 'resp') or {
		infra.write_http_response_logged(mut conn, wire.err_resp(.internal_server_error, 'ID generation failed', 'server_error'), false, '/v1/responses')
		return
	}
	prep.fwd_extras.request_id = if conn_req_id.len > 0 { conn_req_id } else { resp_id }
	created := time.now().unix()
	mut emit := &infra.SseEmitState{}
	mut conn_ptr := &conn
	defer {
		infra.finalize_sse_stream(mut conn, mut emit)
	}
	req_id_state := ctx.req_id_state
	prep.fwd_extras.is_disconnected = fn [conn_ptr] () bool {
		return infra.is_tcp_peer_closed(conn_ptr)
	}
	prep.fwd_extras.on_keepalive = fn [req_id_state, mut emit, mut conn_ptr] () bool {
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

	send_ev := fn [req_id_state, mut emit, mut conn_ptr] (ev_type string, payload string) bool {
		if !emit.headers_sent {
			infra.write_sse_headers(req_id_state, mut conn_ptr) or {
				emit.write_ok = false
				return false
			}
			emit.headers_sent = true
		}
		evt := 'event: ${ev_type}\ndata: ${payload}\n\n'
		infra.write_sse_chunk(req_id_state, mut conn_ptr, evt) or {
			emit.write_ok = false
			return false
		}
		return true
	}

	_, finish_reason, prompt_toks, comp_toks, _, ok := run_responses_stream(mut ctx, &prep, resp_id, created, send_ev)
	if !ok {
		if finish_reason == 'overloaded' {
			if !emit.headers_sent {
				mut ov := responses_err(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded_error', '', 'overloaded')
				infra.write_http_response_logged(mut conn, ov, false, '/v1/responses')
			} else {
				if !infra.write_sse_chunk_logged(mut conn, 'event: error\ndata: {"type":"error","error":{"type":"overloaded_error","message":"Scheduler queue/batch capacity exceeded","code":"overloaded"}}\n\n', '/v1/responses') {
					emit.write_ok = false
				}
				infra.finalize_sse_stream(mut conn, mut emit)
			}
			return
		}
		if !emit.headers_sent {
			mut fe := if finish_reason == 'output_guard_unwired' {
				responses_err(.service_unavailable, 'Output security guard unavailable', 'server_error', '', 'output_guard_unwired')
			} else {
				responses_err(.internal_server_error, 'Response generation failed', 'server_error', '', 'server_error')
			}
			infra.write_http_response_logged(mut conn, fe, false, '/v1/responses')
			return
		}
		if !emit.write_ok {
			return
		}
		infra.finalize_sse_stream(mut conn, mut emit)
		return
	}
	if !emit.write_ok {
		if ok {
			eprintln('[engine-synthesis] /v1/responses sse_write_failed resp_id=${resp_id} model=${prep.model_name} prompt_toks=${prompt_toks} comp_toks=${comp_toks} finish_reason=${finish_reason}')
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
	infra.finalize_sse_stream(mut conn, mut emit)
}
