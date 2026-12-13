module server

import cognition
import crypto.hmac
import crypto.rand
import crypto.sha256
import encoding.base64
import json2
import net
import net.http
import strings
import sync.stdatomic
import time
import tokenizer

// ===== /v1/responses — Full OpenAI Responses API Parity + State Store =====

struct PreparedResponsesRequest {
	model_name                  string
	sys_instructions            string
	previous_response_id        string
	store_flag                  bool
	stream                      bool
	msgs                        []tokenizer.ChatMessage
	media                       []MediaAttachment
	tools                       []tokenizer.ChatTool
	custom_tool_names           map[string]bool
	tool_choice_none            bool
	parallel_tool_calls         bool = true
	include_encrypted_reasoning bool
	return_progress             bool
	params                      cognition.SamplerParams
	enable_think                bool
	preserve_think              bool
	custom_tpl                  string
	tools_json                  string
	response_format_json        string
	prompt                      string
	loop_dec                    cognition.LoopDecision
mut:
	fwd_extras                  RequestForwardExtras
}

fn responses_err(status http.Status, msg string, etype string, param string, code string) http.Response {
	mut pb := 'null'
	if param.len > 0 {
		pb = jstr(param)
	}
	return json_resp(status, '{"error":{"message":${jstr(msg)},"type":${jstr(etype)},"param":${pb},"code":${jstr(code)}}}')
}

fn responses_err_from(err_str string, fallback_param string) http.Response {
	parts := err_str.split('|')
	if parts.len == 3 {
		st := if parts[1] == 'model_not_found' || parts[1] == 'resource_not_found' {
			http.Status.not_found
		} else {
			http.Status.bad_request
		}
		return responses_err(st, parts[2], 'invalid_request_error', parts[0], parts[1])
	}
	return responses_err(.bad_request, err_str, 'invalid_request_error', fallback_param, 'invalid_input')
}

fn sign_compaction_summary(secret []u8, summary string) string {
	b64 := base64.encode_str(summary)
	if secret.len == 0 {
		return b64
	}
	mac := hmac.new(secret, summary.bytes(), sha256.sum, sha256.block_size)
	return 'v1.${mac.hex()}.${b64}'
}

fn verify_compaction_summary(secret []u8, encrypted_content string) (string, bool) {
	enc := encrypted_content.trim_space()
	if enc.len == 0 {
		return '', false
	}
	if enc.starts_with('v1.') && secret.len > 0 {
		rest := enc[3..]
		dot_idx := rest.index('.') or { -1 }
		if dot_idx == 64 && dot_idx + 1 < rest.len {
			sig_hex := rest[..64]
			b64 := rest[65..]
			decoded := base64.decode_str(b64)
			expected := hmac.new(secret, decoded.bytes(), sha256.sum, sha256.block_size).hex()
			if constant_time_eq(sig_hex, expected) {
				return decoded, true
			}
			return decoded, false
		}
	}
	return base64.decode_str(enc), false
}

fn (mut h Handler) next_hex_id(prefix string) string {
	if raw := rand.bytes(12) {
		return '${prefix}_${raw.hex()}'
	}
	seq := u64(stdatomic.add_i64(&h.req_seq, 1))
	mut v := seq * u64(0x9E3779B97F4A7C15) ^ u64(time.now().unix_nano())
	hexd := '0123456789abcdef'
	mut out := '${prefix}_'
	for _ in 0 .. 24 {
		v ^= v << 13
		v ^= v >> 7
		v ^= v << 17
		ix := int(v & 15)
		out += hexd[ix..ix + 1]
	}
	return out
}

fn parse_responses_tools(m map[string]json2.Any) !([]tokenizer.ChatTool, string, map[string]bool) {
	mut custom_names := map[string]bool{}
	ta := m['tools'] or { return []tokenizer.ChatTool{}, '', custom_names }
	arr := match ta {
		[]json2.Any { ta }
		json2.Null { return []tokenizer.ChatTool{}, '', custom_names }
		else { return error('tools|invalid_input|`tools` must be an array.') }
	}
	if arr.len == 0 {
		return []tokenizer.ChatTool{}, '', custom_names
	}
	hosted_types := ['web_search', 'web_search_preview', 'web_search_preview_2025_03_11',
		'file_search', 'code_interpreter', 'computer_use_preview', 'image_generation', 'mcp']
	mut out := []tokenizer.ChatTool{cap: arr.len}
	mut norm_json := []string{cap: arr.len}
	for item in arr {
		tm := match item {
			map[string]json2.Any { item }
			else { return error('tools|invalid_input|Every item in `tools` must be an object.') }
		}
		ttype := (tm['type'] or { json2.Any('function') }).str().trim_space().to_lower()
		if hosted_types.contains(ttype) {
			continue
		}
		if ttype == 'namespace' {
			ns_name := (tm['name'] or { json2.Any('') }).str().trim_space()
			ns_desc := (tm['description'] or { json2.Any('') }).str()
			if sub_any := tm['tools'] {
				for sub in sub_any.as_array() {
					sm := match sub {
						map[string]json2.Any { sub }
						else { continue }
					}
					sub_type := (sm['type'] or { json2.Any('function') }).str().trim_space().to_lower()
					if hosted_types.contains(sub_type) {
						continue
					}
					mut cname := ''
					mut cdesc := ''
					mut cparams := '{}'
					if fn_any := sm['function'] {
						fn_map := fn_any.as_map()
						cname = (fn_map['name'] or { json2.Any('') }).str().trim_space()
						cdesc = (fn_map['description'] or { json2.Any('') }).str()
						if p := fn_map['parameters'] {
							cparams = p.json_str()
						}
					} else {
						cname = (sm['name'] or { json2.Any('') }).str().trim_space()
						cdesc = (sm['description'] or { json2.Any('') }).str()
						if p := sm['parameters'] {
							cparams = p.json_str()
						}
					}
					if cname.len == 0 {
						continue
					}
					flat_name := if ns_name.len > 0 { '${ns_name}__${cname}' } else { cname }
					full_desc := if ns_desc.len > 0 && cdesc.len > 0 {
						'[${ns_name}] ${cdesc}'
					} else if cdesc.len > 0 {
						cdesc
					} else {
						ns_desc
					}
					if sub_type == 'custom' {
						custom_names[flat_name] = true
						cparams = '{"type":"object","properties":{"input":{"type":"string","description":"Freeform tool input"}},"required":["input"]}'
					}
					out << tokenizer.ChatTool{
						tool_type: 'function'
						function:  tokenizer.ChatToolFunction{
							name:        flat_name
							description: full_desc
							parameters:  cparams
						}
					}
					norm_json << '{"type":"function","function":{"name":${jstr(flat_name)},"description":${jstr(full_desc)},"parameters":${cparams}}}'
				}
			}
			continue
		}
		if ttype == 'custom' {
			cname := (tm['name'] or { json2.Any('') }).str().trim_space()
			if cname.len == 0 {
				return error('tools|invalid_input|`custom` tool requires a non-empty `name`.')
			}
			mut cdesc := (tm['description'] or { json2.Any('') }).str()
			if fmt_any := tm['format'] {
				if fmt_any is map[string]json2.Any {
					ftype := (fmt_any['type'] or { json2.Any('text') }).str()
					syntax := (fmt_any['syntax'] or { json2.Any('') }).str()
					if ftype == 'grammar' && syntax.len > 0 {
						cdesc = if cdesc.len > 0 {
							'${cdesc} (format: ${syntax})'
						} else {
							'Freeform custom tool (format: ${syntax})'
						}
					}
				}
			}
			custom_names[cname] = true
			cparams := '{"type":"object","properties":{"input":{"type":"string","description":"Freeform tool input"}},"required":["input"]}'
			out << tokenizer.ChatTool{
				tool_type: 'function'
				function:  tokenizer.ChatToolFunction{
					name:        cname
					description: cdesc
					parameters:  cparams
				}
			}
			norm_json << '{"type":"function","function":{"name":${jstr(cname)},"description":${jstr(cdesc)},"parameters":${cparams}}}'
			continue
		}
		if ttype != 'function' {
			continue
		}
		mut name := ''
		mut desc := ''
		mut params_str := '{}'
		if fn_any := tm['function'] {
			fn_map := fn_any.as_map()
			name = (fn_map['name'] or { json2.Any('') }).str()
			desc = (fn_map['description'] or { json2.Any('') }).str()
			if p := fn_map['parameters'] {
				params_str = p.json_str()
			}
		} else {
			name = (tm['name'] or { json2.Any('') }).str()
			desc = (tm['description'] or { json2.Any('') }).str()
			if p := tm['parameters'] {
				params_str = p.json_str()
			}
		}
		if name.len == 0 {
			continue
		}
		out << tokenizer.ChatTool{
			tool_type: 'function'
			function:  tokenizer.ChatToolFunction{
				name:        name
				description: desc
				parameters:  params_str
			}
		}
		norm_json << '{"type":"function","function":{"name":${jstr(name)},"description":${jstr(desc)},"parameters":${params_str}}}'
	}
	tools_json := if norm_json.len > 0 { '[${norm_json.join(',')}]' } else { '' }
	return out, tools_json, custom_names
}

fn parse_responses_text_format(m map[string]json2.Any) !(string, string, string) {
	tx := m['text'] or { return '', '', '' }
	tm := match tx {
		map[string]json2.Any { tx }
		json2.Null { return '', '', '' }
		else { return error('text|invalid_input|`text` must be an object.') }
	}
	fv := tm['format'] or { return '', '', '' }
	fm := match fv {
		map[string]json2.Any { fv }
		json2.Null { return '', '', '' }
		else { return error('text.format|invalid_input|`text.format` must be an object.') }
	}
	ftype_any := fm['type'] or { json2.Any('auto') }
	ftype := match ftype_any {
		string { ftype_any }
		else { 'auto' }
	}
	match ftype {
		'auto', 'text' { return '', '', '' }
		'json_object' {
			gsrc, _ := validate_and_compile_response_format_grammar('json_object', fm)
			return 'Respond with a valid JSON object only.', fv.json_str(), gsrc
		}
		'json_schema' {
			gsrc, verr_opt := validate_and_compile_response_format_grammar('json_schema', fm)
			if verr := verr_opt { return error('text.format.schema|invalid_input|${verr.body}') }
			schema_str := if s := fm['schema'] { s.json_str() } else if js := fm['json_schema'] { js.json_str() } else { '{}' }
			return 'Respond with valid JSON conforming to this schema: ${schema_str}', fv.json_str(), gsrc
		}
		else { return error('text.format.type|unsupported_feature|`text.format.type` `${ftype}` is not supported.') }
	}
}

fn parse_responses_input_items_with_media(m map[string]json2.Any, allow_empty bool, compaction_secret []u8, media_offset int) !([]tokenizer.ChatMessage, []MediaAttachment) {
	mut msgs := []tokenizer.ChatMessage{}
	mut media := []MediaAttachment{}
	roles_ok := ['system', 'developer', 'user', 'assistant']
	inp := m['input'] or {
		if allow_empty {
			return msgs, media
		}
		return error('input|missing_required_parameter|Missing required parameter: `input`.')
	}
	match inp {
		string {
			if inp.len == 0 {
				if allow_empty {
					return msgs, media
				}
				return error('input|invalid_input|`input` must be a non-empty string or a non-empty array of message items.')
			}
			msgs << tokenizer.ChatMessage{
				role:    'user'
				content: inp
			}
		}
		[]json2.Any {
			if inp.len == 0 {
				if allow_empty {
					return msgs, media
				}
				return error('input|invalid_input|`input` must be a non-empty string or a non-empty array of message items.')
			}
			for item in inp {
				im := match item {
					map[string]json2.Any { item }
					else { return error('input|invalid_input|Every `input` item must be an object.') }
				}
				itype := (im['type'] or { json2.Any('') }).str()
				if itype == 'function_call' {
					call_id := (im['call_id'] or { im['id'] or { json2.Any('') } }).str()
					fn_name := (im['name'] or { json2.Any('') }).str()
					args_val := im['arguments'] or { json2.Any('{}') }
					args_str := match args_val {
						string { args_val }
						else { args_val.json_str() }
					}
					msgs << tokenizer.ChatMessage{
						role:       'assistant'
						content:    ''
						tool_calls: [
							tokenizer.ChatToolCall{
								id:        call_id
								call_type: 'function'
								name:      fn_name
								arguments: args_str
							},
						]
					}
					continue
				}
				if itype == 'function_call_output' {
					call_id := (im['call_id'] or { json2.Any('') }).str()
					out_val := im['output'] or { json2.Any('') }
					out_str := match out_val {
						string {
							out_val
						}
						[]json2.Any {
							mut osb := strings.new_builder(128)
							for op in out_val {
								match op {
									string {
										osb.write_string(op)
									}
									map[string]json2.Any {
										ot := (op['type'] or { json2.Any('') }).str()
										if ot in ['input_text', 'output_text', 'text'] {
											osb.write_string((op['text'] or { json2.Any('') }).str())
										} else if att := extract_media_attachment(op) {
											midx := media_offset + media.len
											media << att
											osb.write_string('<|esv_media_${midx}|>')
										} else {
											osb.write_string(op.json_str())
										}
									}
									else {
										osb.write_string(op.str())
									}
								}
							}
							osb.str()
						}
						else {
							out_val.json_str()
						}
					}
					msgs << tokenizer.ChatMessage{
						role:         'tool'
						content:      out_str
						tool_call_id: call_id
					}
					continue
				}
				if itype == 'compaction' {
					mut decoded := ''
					mut verified := false
					if enc_any := im['encrypted_content'] {
						enc_s := enc_any.str().trim_space()
						if enc_s.len > 0 {
							decoded, verified = verify_compaction_summary(compaction_secret, enc_s)
						}
					}
					if decoded.len == 0 {
						if sum_any := im['summary'] {
							decoded = sum_any.str()
							verified = false
						}
					}
					// Only server-signed compaction summaries may enter role: 'system';
					// unverified/client-supplied compaction text is downgraded to 'assistant'.
					msgs << tokenizer.ChatMessage{
						role:    if verified { 'system' } else { 'assistant' }
						content: 'Compacted conversation summary:\n${decoded}'
					}
					continue
				}
				if itype == 'custom_tool_call' {
					call_id := (im['call_id'] or { im['id'] or { json2.Any('') } }).str()
					cname := (im['name'] or { json2.Any('') }).str()
					raw_inp := (im['input'] or { json2.Any('') }).str()
					args_json := '{"input":${jstr(raw_inp)}}'
					msgs << tokenizer.ChatMessage{
						role:       'assistant'
						content:    ''
						tool_calls: [
							tokenizer.ChatToolCall{
								id:        call_id
								call_type: 'function'
								name:      cname
								arguments: args_json
							},
						]
					}
					continue
				}
				if itype == 'custom_tool_call_output' {
					call_id := (im['call_id'] or { json2.Any('') }).str()
					out_val := im['output'] or { json2.Any('') }
					out_str := match out_val {
						string { out_val }
						else { out_val.json_str() }
					}
					msgs << tokenizer.ChatMessage{
						role:         'tool'
						content:      out_str
						tool_call_id: call_id
					}
					continue
				}
				if itype == 'reasoning' {
					mut r_txt := ''
					if enc_any := im['encrypted_content'] {
						enc_s := enc_any.str().trim_space()
						if enc_s.len > 0 {
							decoded, verified := verify_compaction_summary(compaction_secret, enc_s)
							if verified && decoded.len > 0 {
								r_txt = decoded
							}
						}
					}
					if r_txt.len == 0 {
						if c_any := im['content'] {
							if c_any is []json2.Any {
								mut rsb := strings.new_builder(64)
								for part in c_any {
									if part is map[string]json2.Any {
										rsb.write_string((part['text'] or { json2.Any('') }).str())
									}
								}
								r_txt = rsb.str()
							}
						}
					}
					if r_txt.len > 0 {
						msgs << tokenizer.ChatMessage{
							role:              'assistant'
							content:           ''
							reasoning_content: r_txt
						}
					}
					continue
				}
				if itype in ['item_reference', 'web_search_call', 'file_search_call', 'mcp_list_tools', 'mcp_call'] {
					continue
				}
				role_any := im['role'] or {
					return error('input|invalid_input|Every `input` item must carry a string `role`.')
				}
				role := match role_any {
					string { role_any }
					else { return error('input|invalid_input|`role` must be a string.') }
				}
				if !roles_ok.contains(role) {
					return error('input|invalid_input|Unsupported role `${role}` in `input` item (allowed: system|developer|user|assistant).')
				}
				cont_any := im['content'] or {
					return error('input|invalid_input|Every `input` item must carry `content`.')
				}
				mut text := ''
				match cont_any {
					string {
						text = cont_any
					}
					[]json2.Any {
						for part in cont_any {
							pm := match part {
								map[string]json2.Any { part }
								else { return error('input|invalid_input|`content` parts must be objects of shape {type:"input_text",text}.') }
							}
							ptype_any := pm['type'] or { json2.Any('') }
							ptype := match ptype_any {
								string { ptype_any }
								else { '' }
							}
							if ptype == 'input_text' || ptype == 'output_text' || ptype == 'text' {
								ptext_any := pm['text'] or { json2.Any('') }
								ptext := match ptext_any {
									string { ptext_any }
									else { return error('input|invalid_input|`text` inside a content part must be a string.') }
								}
								text += ptext
							} else if ptype == 'refusal' {
								text += (pm['refusal'] or { pm['text'] or { json2.Any('') } }).str()
							} else {
								if att := extract_media_attachment(pm) {
									midx := media_offset + media.len
									media << att
									text += '<|esv_media_${midx}|>'
								} else {
									return error('input|unsupported_feature|Unsupported content part type `${ptype}`.')
								}
							}
						}
					}
					else {
						return error('input|invalid_input|`content` must be a string or an array of text parts.')
					}
				}
				msgs << tokenizer.ChatMessage{
					role:    role
					content: text
				}
			}
		}
		else {
			return error('input|invalid_input|`input` must be a string or an array of message items.')
		}
	}
	if msgs.len == 0 && !allow_empty {
		return error('input|invalid_input|`input` produced no messages.')
	}
	return msgs, media
}

fn (mut h Handler) prepare_responses_prompt(m_in map[string]json2.Any, local_store ?map[string]StoredResponse, allow_empty_input bool) !PreparedResponsesRequest {
	cfg := h.cfg_store.snapshot()
	mut m := m_in.clone()

	known_fields := ['model', 'input', 'instructions', 'stream', 'stream_options', 'temperature', 'top_p',
		'max_output_tokens', 'min_tokens', 'n', 'best_of', 'reasoning_effort', 'reasoning',
		'thinking', 'stop', 'store', 'previous_response_id', 'tools', 'background', 'text',
		'enable_thinking', 'preserve_thinking', 'chat_template', 'seed', 'top_k', 'min_p',
		'repetition_penalty', 'presence_penalty', 'frequency_penalty', 'response_format',
		'response_templates', 'generate', 'stream_id', 'type', 'tool_choice', 'metadata',
		'truncation', 'parallel_tool_calls', 'include', 'user', 'prompt_cache_key',
		'service_tier', 'max_tool_calls', 'safety_identifier', 'top_logprobs', 'logit_bias',
		'context_management', 'loopcd_omega', 'loopcd_ref', 'return_progress', 'timings_per_token']
	mut unk := []string{}
	for k, _ in m {
		if !known_fields.contains(k) {
			unk << k
		}
	}
	if unk.len > 0 {
		eprintln('[responses] ignoring unknown field(s): ${unk.join(",")}')
	}
	m = unpack_extra_body(m)
	h.prepare_server_tools_and_guards(mut m, 'responses', '/v1/responses')
	m.delete('max_tokens')
	m.delete('max_completion_tokens')
	m.delete('messages')

	mut model_name := cfg.served_name
	if mo := m['model'] {
		match mo {
			string {
				if mo.len > 0 && mo != cfg.served_name {
					return error('model|model_not_found|Model `${mo}` not found')
				}
				if mo.len > 0 {
					model_name = mo
				}
			}
			else {
				return error('model|invalid_input|`model` must be a string.')
			}
		}
	}

	mut sys_instructions := ''
	if ins := m['instructions'] {
		match ins {
			string { sys_instructions = ins }
			json2.Null {}
			else { return error('instructions|invalid_input|`instructions` must be a string.') }
		}
	}

	mut stream := false
	if st := m['stream'] {
		match st {
			bool { stream = st }
			json2.Null {}
			else { return error('stream|invalid_input|`stream` must be a boolean.') }
		}
	}

	if bg := m['background'] {
		match bg {
			bool {
				if bg {
					return error('background|unsupported_feature|`background` mode is not supported yet.')
				}
			}
			json2.Null {}
			else {
				return error('background|invalid_input|`background` must be a boolean.')
			}
		}
	}

	mut store_flag := true
	if sto := m['store'] {
		match sto {
			bool { store_flag = sto }
			json2.Null {}
			else { return error('store|invalid_input|`store` must be a boolean.') }
		}
	}

	mut prev_id := ''
	mut parent_rec := ?StoredResponse(none)
	if pid_any := m['previous_response_id'] {
		match pid_any {
			string {
				prev_id = pid_any.trim_space()
			}
			json2.Null {}
			else {
				return error('previous_response_id|invalid_input|`previous_response_id` must be a string.')
			}
		}
		if prev_id.len > 0 {
			if ls := local_store {
				if found := ls[prev_id] {
					parent_rec = found
				}
			}
			if parent_rec == none {
				if found := h.resp_store.get(prev_id) {
					parent_rec = found
				}
			}
			if parent_rec == none {
				return error('previous_response_id|previous_response_not_found|Previous response `${prev_id}` not found.')
			}
		}
	}

	mut tools, parsed_tools_json, custom_tool_names := parse_responses_tools(m)!
	tool_choice_none := is_openai_tool_choice_none(m)
	parallel_tool_calls := parse_parallel_tool_calls(m)
	fmt_sys_inst, fmt_rf_json, fmt_gbnf_src := parse_responses_text_format(m)!
	_, _, _, _ := parse_loopcd_overrides(m) or {
		return error('loopcd_omega|invalid_input|${err.msg()}')
	}
	mut include_encrypted_reasoning := false
	if inc_any := m['include'] {
		if inc_any is []json2.Any {
			for it in inc_any {
				if it.str().trim_space() == 'reasoning.encrypted_content' {
					include_encrypted_reasoning = true
					break
				}
			}
		}
	}
	return_progress := parse_return_progress_opt(m, '')

	if tp := m['temperature'] {
		if !(tp is json2.Null) {
			tv_f32 := parse_finite_f32_any(tp) or {
				return error('temperature|invalid_input|`temperature` must be a number.')
			}
			tv := f64(tv_f32)
			if tv < 0 || tv > 2 {
				return error('temperature|out_of_range|`temperature` must be between 0 and 2.')
			}
		} else {
			m.delete('temperature')
		}
	}
	if pp := m['top_p'] {
		if !(pp is json2.Null) {
			pv_f32 := parse_finite_f32_any(pp) or {
				return error('top_p|invalid_input|`top_p` must be a number.')
			}
			pv := f64(pv_f32)
			if pv <= 0 || pv > 1 {
				return error('top_p|out_of_range|`top_p` must be between 0 (exclusive) and 1.')
			}
		} else {
			m.delete('top_p')
		}
	}
	if sp := m['stop'] {
		match sp {
			string {}
			json2.Null { m.delete('stop') }
			[]json2.Any {
				for it in sp {
					match it {
						string {}
						else { return error('stop|invalid_input|`stop` must be a string or an array of strings.') }
					}
				}
			}
			else {
				return error('stop|invalid_input|`stop` must be a string or an array of strings.')
			}
		}
	}

	can_omit_input := allow_empty_input && (prev_id.len > 0 || sys_instructions.len > 0)
	mut all_media := []MediaAttachment{}
	mut msgs := []tokenizer.ChatMessage{}
	if parent := parent_rec {
		msgs << parent.messages
		all_media << parent.media
	}
	input_msgs, input_media := parse_responses_input_items_with_media(m, can_omit_input, h.compaction_secret, all_media.len)!
	all_media << input_media
	if sys_instructions.len > 0 {
		if msgs.len > 0 && msgs[0].role == 'system' {
			// Replace previous turn's system instructions instead of accumulating duplicates.
			msgs[0] = tokenizer.ChatMessage{
				role:    'system'
				content: sys_instructions
			}
		} else {
			msgs.insert(0, tokenizer.ChatMessage{
				role:    'system'
				content: sys_instructions
			})
		}
	}
	msgs << input_msgs
	apply_openai_tool_choice(m, mut tools, mut msgs) or {
		return error('tool_choice|invalid_input|${err.msg()}')
	}
	if fmt_sys_inst.len > 0 {
		mut has_fmt := false
		for em in msgs {
			if em.role == 'system' && em.content == fmt_sys_inst {
				has_fmt = true
				break
			}
		}
		if !has_fmt {
			msgs << tokenizer.ChatMessage{
				role:    'system'
				content: fmt_sys_inst
			}
		}
	}

	mut params := parse_sampler_params(m)
	if mt_opt := m['max_output_tokens'] {
		if !(mt_opt is json2.Null) {
			n := parse_strict_int_any(mt_opt) or {
				return error('max_output_tokens|invalid_input|`max_output_tokens` must be an integer.')
			}
			if n < 1 {
				return error('max_output_tokens|out_of_range|`max_output_tokens` must be a positive 32-bit integer.')
			}
			params.max_tokens = n
			params = cognition.normalize_sampler_params(params)
		}
	}

	mut fwd_extras := parse_request_budget_extras(m, map[int]f32{}, false, 0)
	if fwd_extras.grammar_src.len == 0 && fmt_gbnf_src.len > 0 {
		fwd_extras = with_grammar_src(fwd_extras, fmt_gbnf_src)
	}
	mut enable_think, enable_think_explicit, preserve_think := resolve_thinking_template_flags(m,
		true)
	if !enable_think_explicit && is_thinking_disabled_effort(fwd_extras.reasoning_effort) {
		enable_think = false
	}
	custom_tpl := if cv := m['chat_template'] { if cv is json2.Null { '' } else { cv.str() } } else { '' }
	ext_tools_json, ext_rf_json := extract_template_json(m)
	tools_json := if tool_choice_none {
		''
	} else if parsed_tools_json.len > 0 {
		parsed_tools_json
	} else {
		ext_tools_json
	}
	response_format_json := if fmt_rf_json.len > 0 { fmt_rf_json } else { ext_rf_json }
	canon_tools := cognition.canonicalize_tools(tools)
	prompt := h.apply_auto_truncation_if_needed(m, cfg.max_seq_len, mut msgs, canon_tools,
		enable_think, preserve_think, custom_tpl, tokenizer.render_chat_prompt(msgs, canon_tools,
		enable_think, preserve_think, custom_tpl))
	router := cognition.new_loop_router(cfg.loop_passes, cfg.loop_passes > 1)
	loop_dec := router.resolve(enable_think, 0, ?bool(none))
	if fwd_extras.grammar_src.len > 0 {
		_ = cognition.parse_gbnf(fwd_extras.grammar_src) or {
			return error('grammar|invalid_input|Invalid GBNF grammar: ${err}')
		}
	}
	if !allow_empty_input && all_media.len > 0 {
		mm_ids, mm_spans := h.prepare_multimodal_tokens(prompt, all_media) or {
			return error('input|invalid_input|Multimodal input error: ${err}')
		}
		fwd_extras = with_capture_and_media(fwd_extras, unsafe { nil }, mm_spans, mm_ids)
	}

	return PreparedResponsesRequest{
		model_name:                  model_name
		sys_instructions:            sys_instructions
		previous_response_id:        prev_id
		store_flag:                  store_flag
		stream:                      stream
		msgs:                        msgs
		media:                       all_media
		tools:                       canon_tools
		custom_tool_names:           custom_tool_names
		tool_choice_none:            tool_choice_none
		parallel_tool_calls:         parallel_tool_calls
		include_encrypted_reasoning: include_encrypted_reasoning
		return_progress:             return_progress
		params:                      params
		enable_think:                enable_think
		preserve_think:              preserve_think
		custom_tpl:                  custom_tpl
		tools_json:                  tools_json
		response_format_json:        response_format_json
		prompt:                      prompt
		loop_dec:                    loop_dec
		fwd_extras:                  fwd_extras
	}
}

fn resp_usage_json(prompt_toks int, comp_toks int, reasoning_toks int, cached_toks int) string {
	return '{"input_tokens":${prompt_toks},"input_tokens_details":{"cached_tokens":${cached_toks}},"prompt_tokens_details":{"cached_tokens":${cached_toks}},"output_tokens":${comp_toks},"output_tokens_details":{"reasoning_tokens":${reasoning_toks}},"total_tokens":${prompt_toks + comp_toks}}'
}

fn resp_reasoning_item_json_enc(rs_id string, status string, text string, enc_content string) string {
	enc_part := if enc_content.len > 0 { ',"encrypted_content":${jstr(enc_content)}' } else { '' }
	sum_part := if text.len > 0 { '[{"type":"summary_text","text":${jstr(text)}}]' } else { '[]' }
	return '{"type":"reasoning","id":${jstr(rs_id)},"status":${jstr(status)},"summary":${sum_part},"content":[{"type":"reasoning_text","text":${jstr(text)}}]${enc_part}}'
}

fn resp_item_json(msg_id string, status string, text string) string {
	return '{"type":"message","id":${jstr(msg_id)},"role":"assistant","status":${jstr(status)},"content":[{"type":"output_text","text":${jstr(text)},"annotations":[]}]}'
}

fn resp_function_call_item_json(fc_id string, call_id string, name string, args_json string, status string) string {
	return '{"type":"function_call","id":${jstr(fc_id)},"call_id":${jstr(call_id)},"name":${jstr(name)},"arguments":${jstr(args_json)},"status":${jstr(status)}}'
}

fn resp_custom_tool_call_item_json(ctc_id string, call_id string, name string, raw_input string, status string) string {
	return '{"type":"custom_tool_call","id":${jstr(ctc_id)},"call_id":${jstr(call_id)},"name":${jstr(name)},"input":${jstr(raw_input)},"status":${jstr(status)}}'
}

fn extract_custom_tool_input(tc cognition.ParsedToolCall, fallback_json string) string {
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
	mut sb := strings.new_builder(512)
	prev_val := if prev_id.len > 0 { jstr(prev_id) } else { 'null' }
	sb.write_string('{"id":${jstr(id)},"object":"response","created_at":${created},"created":${created},"model":${jstr(srv_model)},"status":${jstr(status)},"previous_response_id":${prev_val},"store":${store_flag}')
	if inc_reason.len > 0 {
		sb.write_string(',"incomplete_details":{"reason":${jstr(inc_reason)}}')
	}
	if err_msg.len > 0 {
		sb.write_string(',"error":{"type":"error","message":${jstr(err_msg)}}')
	}
	sb.write_string(',"output":[${output_json}],"output_text":${jstr(output_text)}')
	if usage_json.len > 0 {
		sb.write_string(',"usage":${usage_json}')
	}
	sb.write_string('}')
	return sb.str()
}

fn sse_named_event(mut sb strings.Builder, event string, data string) {
	sb.write_string('event: ${event}\ndata: ${data}\n\n')
}

@[heap]
struct ResponsesStreamState {
mut:
	seq_num             int
	output_index        int
	active_type         string
	active_id           string
	active_sb           strings.Builder = strings.new_builder(128)
	reasoning_sb        strings.Builder = strings.new_builder(128)
	text_sb             strings.Builder = strings.new_builder(256)
	tool_calls          []tokenizer.ChatToolCall
	completed_items     []string
	has_message_or_tool         bool
	started                     bool
	write_ok                    bool = true
	include_encrypted_reasoning bool
	compaction_secret           []u8
	tc_streaming                bool
	tc_id                       string
	tc_call_id                  string
	tc_name                     string
	tc_is_custom                bool
	tc_param_idx                int
	tc_cur_key                  string
	tc_args_sb                  strings.Builder = strings.new_builder(128)
	coal_phase_key              string
	coal_kind                   string
	coal_id                     string
	coal_idx                    int
	coal_sb                     strings.Builder = strings.new_builder(256)
	coal_last_ns                i64
	coal_phase_emits            int
}

fn (mut st ResponsesStreamState) emit(send_event fn (string, string) bool, ev_type string, body_fields string) bool {
	if !st.write_ok { return false }
	if st.coal_sb.len > 0 && !st.flush_delta(send_event) { return false }
	sn := st.seq_num
	st.seq_num++
	payload := '{"type":${jstr(ev_type)},"sequence_number":${sn},${body_fields}}'
	if !send_event(ev_type, payload) {
		st.write_ok = false
		return false
	}
	return true
}

fn (mut st ResponsesStreamState) flush_delta(send_event fn (string, string) bool) bool {
	if st.coal_sb.len == 0 { return true }
	kind, id, idx := st.coal_kind, st.coal_id, st.coal_idx
	chunk := st.coal_sb.str()
	st.coal_sb = strings.new_builder(256)
	st.coal_kind = ''
	st.coal_last_ns = time.now().unix_nano()
	return st.emit_delta_now(send_event, kind, id, idx, chunk)
}

fn (mut st ResponsesStreamState) emit_delta_now(send_event fn (string, string) bool, kind string, id string, idx int, chunk string) bool {
	return match kind {
		'reasoning' {
			st.emit(send_event, 'response.reasoning_summary_text.delta', '"item_id":${jstr(id)},"output_index":${idx},"summary_index":0,"delta":${jstr(chunk)}')
				&& st.emit(send_event, 'response.reasoning_text.delta', '"item_id":${jstr(id)},"output_index":${idx},"content_index":0,"delta":${jstr(chunk)}')
		}
		'content' { st.emit(send_event, 'response.output_text.delta', '"item_id":${jstr(id)},"output_index":${idx},"content_index":0,"delta":${jstr(chunk)}') }
		'fc_args' { st.emit(send_event, 'response.function_call_arguments.delta', '"item_id":${jstr(id)},"output_index":${idx},"delta":${jstr(chunk)}') }
		'ctc_input' { st.emit(send_event, 'response.custom_tool_call_input.delta', '"item_id":${jstr(id)},"output_index":${idx},"delta":${jstr(chunk)}') }
		else { true }
	}
}

fn (mut st ResponsesStreamState) emit_delta(send_event fn (string, string) bool, kind string, id string, idx int, text string) bool {
	if text.len == 0 { return true }
	phase_key := '${kind}:${id}'
	if phase_key != st.coal_phase_key {
		if !st.flush_delta(send_event) { return false }
		st.coal_phase_key = phase_key
		st.coal_phase_emits = 1
		st.coal_last_ns = time.now().unix_nano()
		return st.emit_delta_now(send_event, kind, id, idx, text)
	}
	if st.coal_phase_emits < 3 {
		st.coal_phase_emits++
		st.coal_last_ns = time.now().unix_nano()
		return st.emit_delta_now(send_event, kind, id, idx, text)
	}
	st.coal_kind, st.coal_id, st.coal_idx = kind, id, idx
	st.coal_sb.write_string(text)
	if st.coal_sb.len >= 256 || (time.now().unix_nano() - st.coal_last_ns) >= 33_000_000 {
		return st.flush_delta(send_event)
	}
	return true
}

fn (mut st ResponsesStreamState) close_active_item(send_event fn (string, string) bool, item_status string) bool {
	if st.active_type == 'reasoning' {
		txt, idx, aid := st.active_sb.str(), st.output_index, st.active_id
		if !st.emit(send_event, 'response.reasoning_summary_text.done', '"item_id":${jstr(aid)},"output_index":${idx},"summary_index":0,"text":${jstr(txt)}') { return false }
		if !st.emit(send_event, 'response.reasoning_summary_part.done', '"item_id":${jstr(aid)},"output_index":${idx},"summary_index":0,"part":{"type":"summary_text","text":${jstr(txt)}}') { return false }
		if !st.emit(send_event, 'response.reasoning_text.done', '"item_id":${jstr(aid)},"output_index":${idx},"content_index":0,"text":${jstr(txt)}') { return false }
		if !st.emit(send_event, 'response.content_part.done', '"item_id":${jstr(aid)},"output_index":${idx},"content_index":0,"part":{"type":"reasoning_text","text":${jstr(txt)}}') { return false }
		enc_c := if st.include_encrypted_reasoning && txt.len > 0 { sign_compaction_summary(st.compaction_secret, txt) } else { '' }
		item_json := resp_reasoning_item_json_enc(aid, item_status, txt, enc_c)
		if !st.emit(send_event, 'response.output_item.done', '"item_id":${jstr(aid)},"output_index":${idx},"item":${item_json}') { return false }
		st.completed_items << item_json
		st.output_index++
		st.active_type, st.active_id, st.active_sb = '', '', strings.new_builder(128)
		return true
	}
	if st.active_type == 'message' {
		txt, idx, aid := st.active_sb.str(), st.output_index, st.active_id
		if !st.emit(send_event, 'response.output_text.done', '"item_id":${jstr(aid)},"output_index":${idx},"content_index":0,"text":${jstr(txt)}') { return false }
		if !st.emit(send_event, 'response.content_part.done', '"item_id":${jstr(aid)},"output_index":${idx},"content_index":0,"part":{"type":"output_text","text":${jstr(txt)},"annotations":[]}') { return false }
		item_json := resp_item_json(aid, item_status, txt)
		if !st.emit(send_event, 'response.output_item.done', '"item_id":${jstr(aid)},"output_index":${idx},"item":${item_json}') { return false }
		st.completed_items << item_json
		st.output_index++
		st.active_type, st.active_id, st.active_sb = '', '', strings.new_builder(128)
		return true
	}
	if st.tc_streaming { return st.close_active_tool_item(send_event, item_status) }
	return true
}

fn (mut h Handler) run_responses_stream(prep PreparedResponsesRequest, resp_id string, created i64, send_event fn (string, string) bool) (StoredResponse, string, int, int, int, bool) {
	mut st := &ResponsesStreamState{
		include_encrypted_reasoning: prep.include_encrypted_reasoning
		compaction_secret:           h.compaction_secret.clone()
	}
	mut h_ptr := &h
	custom_names := prep.custom_tool_names.clone()
	mut run_extras := prep.fwd_extras
	if prep.return_progress {
		run_extras.on_progress = fn [mut st, send_event] (processed int, total int, cached int) bool {
			return st.emit(send_event, 'response.prefill.progress', '"processed_tokens":${processed},"total_tokens":${total},"cached_tokens":${cached}')
		}
	}

	on_start := fn [mut st, send_event, resp_id, created, prep] (_prompt_toks int) bool {
		st.started = true
		in_prog := resp_object_json(resp_id, created, prep.model_name, 'in_progress', '', '', '', '', '', prep.previous_response_id, prep.store_flag)
		if !st.emit(send_event, 'response.created', '"response":${in_prog}') { return false }
		return st.emit(send_event, 'response.in_progress', '"response":${in_prog}')
	}

	mut srv_buf := &StreamServerToolBuf{}
	on_delta := fn [mut st, mut h_ptr, mut srv_buf, send_event, custom_names, prep] (d cognition.StreamDelta) bool {
		if d.reasoning.len > 0 {
			if st.active_type != 'reasoning' {
				if st.active_type.len > 0 {
					if !st.close_active_item(send_event, 'completed') {
						return false
					}
				}
				rs_id := h_ptr.next_hex_id('rs')
				idx := st.output_index
				if !st.emit(send_event, 'response.output_item.added', '"output_index":${idx},"item":{"type":"reasoning","id":${jstr(rs_id)},"status":"in_progress","summary":[],"content":[]}') {
					return false
				}
				if !st.emit(send_event, 'response.reasoning_summary_part.added', '"item_id":${jstr(rs_id)},"output_index":${idx},"summary_index":0,"part":{"type":"summary_text","text":""}') {
					return false
				}
				if !st.emit(send_event, 'response.content_part.added', '"item_id":${jstr(rs_id)},"output_index":${idx},"content_index":0,"part":{"type":"reasoning_text","text":""}') {
					return false
				}
				st.active_type = 'reasoning'
				st.active_id = rs_id
				st.active_sb = strings.new_builder(128)
			}
			st.active_sb.write_string(d.reasoning)
			st.reasoning_sb.write_string(d.reasoning)
			if !st.emit_delta(send_event, 'reasoning', st.active_id, st.output_index, d.reasoning) { return false }
		}
		if d.content.len > 0 && !(st.active_type != 'message' && d.content.trim_space().len == 0) {
			if st.active_type != 'message' {
				if st.active_type.len > 0 {
					if !st.close_active_item(send_event, 'completed') {
						return false
					}
				}
				msg_id := h_ptr.next_hex_id('msg')
				idx := st.output_index
				if !st.emit(send_event, 'response.output_item.added', '"output_index":${idx},"item":{"type":"message","id":${jstr(msg_id)},"role":"assistant","status":"in_progress","content":[]}') {
					return false
				}
				if !st.emit(send_event, 'response.content_part.added', '"item_id":${jstr(msg_id)},"output_index":${idx},"content_index":0,"part":{"type":"output_text","text":"","annotations":[]}') {
					return false
				}
				st.active_type = 'message'
				st.active_id = msg_id
				st.active_sb = strings.new_builder(256)
				st.has_message_or_tool = true
			}
			st.active_sb.write_string(d.content)
			st.text_sb.write_string(d.content)
			if !st.emit_delta(send_event, 'content', st.active_id, st.output_index, d.content) { return false }
		}
		if td := d.tool_call_delta {
			if h_ptr.cfg_store.snapshot().server_tools_enabled && is_server_tool(td.name) { return true }
			if prep.tool_choice_none || (!prep.parallel_tool_calls && st.tool_calls.len >= 1) {
				return true
			}
			if td.is_start && !st.tc_streaming {
				if st.active_type.len > 0 {
					if !st.close_active_item(send_event, 'completed') {
						return false
					}
				}
				call_id := h_ptr.next_hex_id('call')
				is_cust := custom_names[td.name]
				item_id := if is_cust { h_ptr.next_hex_id('ctc') } else { h_ptr.next_hex_id('fc') }
				idx := st.output_index
				st.has_message_or_tool = true
				st.tc_streaming = true
				st.tc_id = item_id
				st.tc_call_id = call_id
				st.tc_name = td.name
				st.tc_is_custom = is_cust
				st.tc_param_idx = 0
				st.tc_cur_key = ''
				st.tc_args_sb = strings.new_builder(128)
				if is_cust {
					if !st.emit(send_event, 'response.output_item.added', '"output_index":${idx},"item":{"type":"custom_tool_call","id":${jstr(item_id)},"call_id":${jstr(call_id)},"name":${jstr(td.name)},"input":"","status":"in_progress"}') {
						return false
					}
				} else {
					st.tc_args_sb.write_u8(`{`)
					if !st.emit(send_event, 'response.output_item.added', '"output_index":${idx},"item":{"type":"function_call","id":${jstr(item_id)},"call_id":${jstr(call_id)},"name":${jstr(td.name)},"arguments":"","status":"in_progress"}') { return false }
					if !st.emit_delta(send_event, 'fc_args', item_id, idx, '{') { return false }
				}
			}
			if st.tc_streaming && td.arg_key.len > 0 && td.arg_delta.len > 0 {
				idx := st.output_index
				if st.tc_is_custom {
					st.tc_args_sb.write_string(td.arg_delta)
					if !st.emit_delta(send_event, 'ctc_input', st.tc_id, idx, td.arg_delta) { return false }
				} else {
					mut frag := ''
					if td.arg_key != st.tc_cur_key {
						if st.tc_cur_key.len > 0 {
							frag += '",'
						}
						frag += '${jstr(td.arg_key)}:"${jstr_inner(td.arg_delta)}'
						st.tc_cur_key = td.arg_key
						st.tc_param_idx++
					} else {
						frag = jstr_inner(td.arg_delta)
					}
					if frag.len > 0 {
						st.tc_args_sb.write_string(frag)
						if !st.emit_delta(send_event, 'fc_args', st.tc_id, idx, frag) { return false }
					}
				}
			}
		}
		if tc := d.tool_call {
			if h_ptr.cfg_store.snapshot().server_tools_enabled && is_server_tool(tc.name) { srv_buf.tcs << tc; return true }
			if prep.tool_choice_none || (!prep.parallel_tool_calls && st.tool_calls.len >= 1) {
				st.tc_streaming = false
				return true
			}
			if !st.tc_streaming && st.active_type.len > 0 {
				if !st.close_active_item(send_event, 'completed') {
					return false
				}
			}
			rep := cognition.repair_tool_call(tc, prep.tools, []string{})
			rep_tc := cognition.ParsedToolCall{
				name: rep.name
				args: rep.args
			}
			schema := find_tool_schema_json(prep.tools, rep.name)
			args_json := cognition.normalize_tool_args_json(rep.args, schema)
			was_streaming := st.tc_streaming
			call_id := if was_streaming { st.tc_call_id } else { h_ptr.next_hex_id('call') }
			idx := st.output_index
			st.has_message_or_tool = true
			st.tool_calls << tokenizer.ChatToolCall{
				id:        call_id
				call_type: 'function'
				name:      rep.name
				arguments: args_json
			}
			is_cust := if was_streaming { st.tc_is_custom } else { custom_names[rep.name] }
			if is_cust {
				ctc_id := if was_streaming { st.tc_id } else { h_ptr.next_hex_id('ctc') }
				raw_inp := extract_custom_tool_input(rep_tc, args_json)
				if !was_streaming {
					if !st.emit(send_event, 'response.output_item.added', '"output_index":${idx},"item":{"type":"custom_tool_call","id":${jstr(ctc_id)},"call_id":${jstr(call_id)},"name":${jstr(rep.name)},"input":"","status":"in_progress"}') {
						return false
					}
					if !st.emit(send_event, 'response.custom_tool_call_input.delta', '"item_id":${jstr(ctc_id)},"output_index":${idx},"delta":${jstr(raw_inp)}') {
						return false
					}
				}
				if !st.emit(send_event, 'response.custom_tool_call_input.done', '"item_id":${jstr(ctc_id)},"output_index":${idx},"input":${jstr(raw_inp)}') {
					return false
				}
				ctc_item := resp_custom_tool_call_item_json(ctc_id, call_id, rep.name, raw_inp, 'completed')
				if !st.emit(send_event, 'response.output_item.done', '"item_id":${jstr(ctc_id)},"output_index":${idx},"item":${ctc_item}') {
					return false
				}
				st.completed_items << ctc_item
				st.output_index++
			} else {
				fc_id := if was_streaming { st.tc_id } else { h_ptr.next_hex_id('fc') }
				if was_streaming {
					close_frag := if st.tc_cur_key.len > 0 { '"}' } else { '}' }
					if !st.emit_delta(send_event, 'fc_args', fc_id, idx, close_frag) { return false }
				} else {
					if !st.emit(send_event, 'response.output_item.added', '"output_index":${idx},"item":{"type":"function_call","id":${jstr(fc_id)},"call_id":${jstr(call_id)},"name":${jstr(rep.name)},"arguments":"","status":"in_progress"}') {
						return false
					}
					if !st.emit(send_event, 'response.function_call_arguments.delta', '"item_id":${jstr(fc_id)},"output_index":${idx},"delta":${jstr(args_json)}') {
						return false
					}
				}
				if !st.emit(send_event, 'response.function_call_arguments.done', '"item_id":${jstr(fc_id)},"output_index":${idx},"arguments":${jstr(args_json)}') {
					return false
				}
				fc_item := resp_function_call_item_json(fc_id, call_id, rep.name, args_json, 'completed')
				if !st.emit(send_event, 'response.output_item.done', '"item_id":${jstr(fc_id)},"output_index":${idx},"item":${fc_item}') {
					return false
				}
				st.completed_items << fc_item
				st.output_index++
			}
			st.tc_streaming = false; st.tc_id = ''; st.tc_call_id = ''; st.tc_name = ''
			st.tc_is_custom = false; st.tc_param_idx = 0; st.tc_cur_key = ''
		}
		return true
	}

	mut prompt_toks, mut comp_toks, _, _, mut finish_reason, esv_step, _, cached_prefix := h.stream_scheduled_request_with_cache(prep.prompt,
		prep.params, prep.loop_dec, false, prep.tools_json, prep.response_format_json,
		run_extras, on_start, on_delta)
	if srv_buf.tcs.len > 0 && st.tool_calls.len == 0 && st.write_ok { finish_reason, prompt_toks, comp_toks = h.stream_responses_server_tool_followup(prep, resp_id, send_event, mut st, srv_buf.tcs, prompt_toks, comp_toks) }

	if finish_reason == 'overloaded' && !st.started {
		eprintln('[engine-synthesis] /v1/responses overloaded stream=true resp_id=${resp_id} model=${prep.model_name} prompt_toks=${prompt_toks} comp_toks=${comp_toks}')
		return StoredResponse{}, finish_reason, prompt_toks, comp_toks, esv_step, false
	}
	if !st.write_ok {
		eprintln('[engine-synthesis] /v1/responses sse_write_failed resp_id=${resp_id} model=${prep.model_name} prompt_toks=${prompt_toks} comp_toks=${comp_toks} finish_reason=${finish_reason}')
		return StoredResponse{}, finish_reason, prompt_toks, comp_toks, esv_step, false
	}

	mut status := 'completed'
	mut inc_reason := ''
	mut err_msg := ''
	if finish_reason == 'length' {
		status = 'incomplete'
		inc_reason = 'max_output_tokens'
		eprintln('[engine-synthesis] /v1/responses incomplete stream=true resp_id=${resp_id} model=${prep.model_name} prompt_toks=${prompt_toks} comp_toks=${comp_toks} reason=max_output_tokens')
	} else if finish_reason in ['error', 'fault', 'cancelled'] {
		eprintln('[engine-synthesis] /v1/responses abort stream=true resp_id=${resp_id} model=${prep.model_name} prompt_toks=${prompt_toks} comp_toks=${comp_toks} finish_reason=${finish_reason}')
		if finish_reason != 'cancelled' {
			status = 'failed'
			err_msg = 'generation failed upstream'
		}
	}

	reasoning_txt := st.reasoning_sb.str()
	reasoning_toks := if reasoning_txt.len > 0 { h.encode_prompt(reasoning_txt).len } else { 0 }
	usage_json := resp_usage_json(prompt_toks, comp_toks, reasoning_toks, cached_prefix)

	if status == 'failed' {
		if st.active_type.len > 0 {
			_ = st.close_active_item(send_event, 'incomplete')
		}
		fail_out_json := st.completed_items.join(',')
		fail_resp := resp_object_json(resp_id, created, prep.model_name, status, '', err_msg, fail_out_json, st.text_sb.str(), usage_json, prep.previous_response_id, prep.store_flag)
		_ = st.emit(send_event, 'response.failed', '"error":{"type":"error","message":${jstr(err_msg)},"code":"server_error"},"response":${fail_resp}')
		return StoredResponse{
			id:                   resp_id
			created_at:           created
			model:                prep.model_name
			status:               status
			usage_json:           usage_json
			input_tokens:         prompt_toks
			output_tokens:        comp_toks
			instructions:         prep.sys_instructions
			previous_response_id: prep.previous_response_id
			stored:               false
		}, finish_reason, prompt_toks, comp_toks, esv_step, true
	}

	item_status := if status == 'incomplete' { 'incomplete' } else { 'completed' }
	if st.active_type.len > 0 || st.tc_streaming {
		_ = st.close_active_item(send_event, item_status)
	}
	if !st.has_message_or_tool {
		msg_id := h.next_hex_id('msg')
		idx := st.output_index
		_ = st.emit(send_event, 'response.output_item.added', '"output_index":${idx},"item":{"type":"message","id":${jstr(msg_id)},"role":"assistant","status":"in_progress","content":[]}')
		_ = st.emit(send_event, 'response.content_part.added', '"item_id":${jstr(msg_id)},"output_index":${idx},"content_index":0,"part":{"type":"output_text","text":"","annotations":[]}')
		st.active_type = 'message'
		st.active_id = msg_id
		st.active_sb = strings.new_builder(16)
		_ = st.close_active_item(send_event, item_status)
	}

	output_json := st.completed_items.join(',')
	output_text := st.text_sb.str()

	mut full_msgs := prep.msgs.clone()
	full_msgs << tokenizer.ChatMessage{
		role:              'assistant'
		content:           output_text
		reasoning_content: reasoning_txt
		tool_calls:        st.tool_calls.clone()
	}

	rec := StoredResponse{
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
		stored:               prep.store_flag
	}
	if prep.store_flag {
		h.resp_store.put(rec)
	}

	final_resp := resp_object_json(resp_id, created, prep.model_name, status, inc_reason, '', output_json, output_text, usage_json, prep.previous_response_id, prep.store_flag)
	if status == 'incomplete' {
		_ = st.emit(send_event, 'response.incomplete', '"response":${final_resp}')
	} else {
		_ = st.emit(send_event, 'response.completed', '"response":${final_resp}')
	}
	return rec, finish_reason, prompt_toks, comp_toks, esv_step, true
}

fn (mut h Handler) handle_get_response(id string) http.Response {
	rec := h.resp_store.get(id) or {
		return responses_err(.not_found, 'Response `${id}` not found.', 'invalid_request_error', '', 'resource_not_found')
	}
	body := resp_object_json(rec.id, rec.created_at, rec.model, rec.status, rec.incomplete_reason, '', rec.output_json, rec.output_text, rec.usage_json, rec.previous_response_id, rec.stored)
	return json_resp(.ok, body)
}

fn (mut h Handler) handle_delete_response(id string) http.Response {
	if !h.resp_store.delete(id) {
		return responses_err(.not_found, 'Response `${id}` not found.', 'invalid_request_error', '', 'resource_not_found')
	}
	return json_resp(.ok, '{"id":${jstr(id)},"object":"response","deleted":true}')
}

fn (mut h Handler) handle_responses(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'Method not allowed', 'method_not_allowed')
	}
	m := decode_json_object(req.data) or {
		eprintln('[engine-synthesis] /v1/responses invalid_json: ${err}')
		return responses_err(.bad_request, 'Invalid JSON body', 'invalid_request_error', '', 'invalid_json')
	}

	prep := h.prepare_responses_prompt(m, none, false) or {
		eprintln('[engine-synthesis] /v1/responses prepare_failed: ${err}')
		return responses_err_from('${err}', 'input')
	}

	resp_id := h.next_hex_id('resp')
	created := time.now().unix()

	if prep.stream {
		mut emit := &SseEmitState{}
		send_ev := fn [mut emit] (ev_type string, payload string) bool {
			sse_named_event(mut emit.text_sb, ev_type, payload)
			return true
		}
		_, finish_reason, prompt_toks, _, esv_step, ok := h.run_responses_stream(prep, resp_id, created, send_ev)
		if !ok && finish_reason == 'overloaded' {
			return err_resp(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded')
		}
		budget := h.compute_budget_for_request(prompt_toks, prep.params, prep.enable_think, prep.fwd_extras)
		return with_budget_headers(with_step_header(text_resp(.ok, 'text/event-stream', emit.text_sb.str()), esv_step), budget)
	}

	deltas, mut prompt_toks, mut comp_toks, _acc_pred, _rej_pred, mut finish_reason, esv_step, _, _, cached_prefix := h.run_scheduled_request_with_cache(prep.prompt,
		prep.params, prep.loop_dec, false, prep.tools_json, prep.response_format_json, prep.fwd_extras)
	if finish_reason == 'overloaded' {
		eprintln('[engine-synthesis] /v1/responses overloaded stream=false resp_id=${resp_id} model=${prep.model_name} prompt_toks=${prompt_toks} comp_toks=${comp_toks}')
		return err_resp(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded')
	}

	mut reason_sb := strings.new_builder(128)
	mut text_sb := strings.new_builder(256)
	mut parsed_tcs := []cognition.ParsedToolCall{}
	for d in deltas {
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
	mut text := text_sb.str()
	if !prep.tool_choice_none && prep.tools.len > 0 {
		repaired_tcs, repaired_text, any_rep := finalize_tool_calls_with_repair(parsed_tcs, text,
			finish_reason, prep.tools, []string{})
		if any_rep {
			parsed_tcs = repaired_tcs.clone()
			text = repaired_text
		}
	}
	wd_t, wd_r, resp_wd_tcs := apply_nonstream_wire_dialect(m, text, reasoning_txt,
		parsed_tcs.len == 0, prep.tool_choice_none, prep.parallel_tool_calls)
	text = wd_t; reasoning_txt = wd_r
	if resp_wd_tcs.len > 0 {
		parsed_tcs << resp_wd_tcs
	}
	text, reasoning_txt, finish_reason, prompt_toks, comp_toks = h.maybe_run_responses_server_tools(prep, resp_id, text, reasoning_txt, mut parsed_tcs, finish_reason, prompt_toks, comp_toks)
	mut tcalls := []tokenizer.ChatToolCall{}
	mut fc_items := []string{}
	for tc in parsed_tcs {
		if prep.tool_choice_none || (!prep.parallel_tool_calls && tcalls.len >= 1) {
			break
		}
		schema := find_tool_schema_json(prep.tools, tc.name)
		args_json := cognition.normalize_tool_args_json(tc.args, schema)
		call_id := h.next_hex_id('call')
		tcalls << tokenizer.ChatToolCall{
			id:        call_id
			call_type: 'function'
			name:      tc.name
			arguments: args_json
		}
		if prep.custom_tool_names[tc.name] {
			ctc_id := h.next_hex_id('ctc')
			raw_inp := extract_custom_tool_input(tc, args_json)
			fc_items << resp_custom_tool_call_item_json(ctc_id, call_id, tc.name, raw_inp, 'completed')
		} else {
			fc_id := h.next_hex_id('fc')
			fc_items << resp_function_call_item_json(fc_id, call_id, tc.name, args_json, 'completed')
		}
	}
	reasoning_toks := if reasoning_txt.len > 0 { h.encode_prompt(reasoning_txt).len } else { 0 }
	usage_json := resp_usage_json(prompt_toks, comp_toks, reasoning_toks, cached_prefix)

	mut status := 'completed'
	mut inc_reason := ''
	mut err_msg := ''
	if finish_reason == 'length' {
		status = 'incomplete'
		inc_reason = 'max_output_tokens'
		eprintln('[engine-synthesis] /v1/responses incomplete stream=false resp_id=${resp_id} model=${prep.model_name} prompt_toks=${prompt_toks} comp_toks=${comp_toks} reason=max_output_tokens')
	} else if finish_reason in ['error', 'fault', 'cancelled'] {
		eprintln('[engine-synthesis] /v1/responses abort stream=false resp_id=${resp_id} model=${prep.model_name} prompt_toks=${prompt_toks} comp_toks=${comp_toks} finish_reason=${finish_reason}')
		if finish_reason != 'cancelled' {
			status = 'failed'
			err_msg = 'generation failed upstream'
		}
	}

	budget := h.compute_budget_for_request(prompt_toks, prep.params, prep.enable_think, prep.fwd_extras)
	if status == 'failed' {
		body := resp_object_json(resp_id, created, prep.model_name, status, '', err_msg, '', '', usage_json, prep.previous_response_id, prep.store_flag)
		return with_budget_headers(with_step_header(json_resp(.internal_server_error, body), esv_step), budget)
	}

	item_status := if status == 'incomplete' { 'incomplete' } else { 'completed' }
	mut out_items := []string{}
	if reasoning_txt.len > 0 {
		enc_c := if prep.include_encrypted_reasoning {
			sign_compaction_summary(h.compaction_secret, reasoning_txt)
		} else {
			''
		}
		out_items << resp_reasoning_item_json_enc(h.next_hex_id('rs'), item_status, reasoning_txt, enc_c)
	}
	if text.trim_space().len > 0 || fc_items.len == 0 {
		out_items << resp_item_json(h.next_hex_id('msg'), item_status, text)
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
	if prep.store_flag {
		h.resp_store.put(StoredResponse{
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
			stored:               true
		})
	}

	body := resp_object_json(resp_id, created, prep.model_name, status, inc_reason, '', output_json, text, usage_json, prep.previous_response_id, prep.store_flag)
	return with_budget_headers(with_step_header(json_resp(.ok, body), esv_step), budget)
}

fn (mut h Handler) stream_responses(req http.Request, mut conn net.TcpConn) {
	m := decode_json_object(req.data) or {
		eprintln('[engine-synthesis] /v1/responses invalid_json stream=true: ${err}')
		write_http_response(mut conn, responses_err(.bad_request, 'Invalid JSON body', 'invalid_request_error', '', 'invalid_json'), false) or {}
		return
	}
	h.stream_responses_map(m, mut conn)
}

fn (mut h Handler) stream_responses_map(m map[string]json2.Any, mut conn net.TcpConn) {
	mut prep := h.prepare_responses_prompt(m, none, false) or {
		eprintln('[engine-synthesis] /v1/responses prepare_failed stream=true: ${err}')
		write_http_response(mut conn, responses_err_from('${err}', 'input'), false) or {}
		return
	}

	resp_id := h.next_hex_id('resp')
	created := time.now().unix()
	mut emit := &SseEmitState{}
	mut conn_ptr := &conn
	prep.fwd_extras.is_disconnected = fn [conn_ptr] () bool { return is_tcp_peer_closed(conn_ptr) }
	prep.fwd_extras.on_keepalive = fn [mut emit, mut conn_ptr] () bool {
		if !emit.headers_sent {
			write_sse_headers(mut conn_ptr) or { emit.write_ok = false; return false }
			emit.headers_sent = true
		}
		write_sse_chunk(mut conn_ptr, ': keep-alive\n\n') or { emit.write_ok = false; return false }
		return true
	}

	send_ev := fn [mut emit, mut conn_ptr] (ev_type string, payload string) bool {
		if !emit.headers_sent {
			write_sse_headers(mut conn_ptr) or { emit.write_ok = false; return false }
			emit.headers_sent = true
		}
		evt := 'event: ${ev_type}\ndata: ${payload}\n\n'
		write_sse_chunk(mut conn_ptr, evt) or { emit.write_ok = false; return false }
		return true
	}

	_, finish_reason, prompt_toks, comp_toks, _, ok := h.run_responses_stream(prep, resp_id, created, send_ev)
	if !ok && finish_reason == 'overloaded' {
		if !emit.headers_sent {
			write_http_response(mut conn, err_resp(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded'), false) or {}
		} else {
			write_sse_chunk(mut conn, 'event: error\ndata: {"type":"error","error":{"type":"overloaded_error","message":"Scheduler queue/batch capacity exceeded","code":"overloaded"}}\n\n') or {}
			write_sse_end(mut conn) or {}
		}
		return
	}
	if !emit.write_ok || !emit.headers_sent {
		if !emit.write_ok && ok {
			eprintln('[engine-synthesis] /v1/responses sse_write_failed resp_id=${resp_id} model=${prep.model_name} prompt_toks=${prompt_toks} comp_toks=${comp_toks} finish_reason=${finish_reason}')
		}
		return
	}
	write_sse_end(mut conn) or {}
}
