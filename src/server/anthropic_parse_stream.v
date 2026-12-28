module server

import cognition
import crypto.hmac
import crypto.rand
import crypto.sha256
import json2
import math
import model
import multimodal
import net.http
import os
import strconv
import strings
import sync
import tokenizer

// ===== Native Anthropic POST /v1/messages =====

@[heap]
struct AnthropicSigSecretState {
mut:
	mu     sync.Mutex
	secret []u8
}

const global_anthropic_sig_state = &AnthropicSigSecretState{}

const min_anthropic_sig_key_len = 32

fn anthropic_sig_secret() ![]u8 {
	env_key := os.getenv('ES_THINKING_SIG_KEY').trim_space()
	if env_key.len > 0 {
		if env_key.len < min_anthropic_sig_key_len {
			return error('ES_THINKING_SIG_KEY must be at least ${min_anthropic_sig_key_len} bytes')
		}
		return env_key.bytes()
	}
	mut st := unsafe { global_anthropic_sig_state }
	st.mu.@lock()
	defer {
		st.mu.unlock()
	}
	if st.secret.len == 32 {
		return st.secret.clone()
	}
	gen := rand.bytes(32)!
	st.secret = gen.clone()
	return gen
}

fn anthropic_thinking_signature_model(msg_id string, model_name string, thinking_text string, secret []u8) !string {
	if secret.len == 0 {
		return error('anthropic_thinking_signature_model requires non-empty HMAC secret')
	}
	if model_name.trim_space().len == 0 {
		return error('anthropic_thinking_signature_model requires non-empty model_name')
	}
	m := model_name.trim_space()
	payload := '${msg_id.len}:${msg_id}|${m.len}:${m}|${thinking_text.len}:${thinking_text}'.bytes()
	return hmac.new(secret, payload, sha256.sum, sha256.block_size).hex()
}

fn verify_anthropic_thinking_signature(msg_id string, model_name string, thinking_text string, sig_hex string, secret []u8) bool {
	if secret.len == 0 || model_name.trim_space().len == 0 || sig_hex.len == 0 {
		return false
	}
	expected := anthropic_thinking_signature_model(msg_id, model_name, thinking_text, secret) or {
		eprintln('[anthropic] WARN: thinking signature verification failed: ${err}')
		return false
	}
	return hmac.equal(expected.bytes(), sig_hex.bytes())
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

fn parse_anthropic_tool_result_blocks(v json2.Any, role string, mut media []MediaAttachment) !string {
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
						} else if is_audio_content_part_type(btype) {
							return error('unsupported_feature: audio input (${btype}) is not supported')
						} else if att := extract_media_attachment(bm) {
							multimodal.validate_media_role(role)!
							midx := media.len
							media << att
							sb.write_string('<|esv_media_${midx}|>')
						} else if is_media_content_part_type(btype) {
							multimodal.validate_media_role(role)!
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
		raw_name := (tm['name'] or { json2.Any('') }).str()
		name := sanitize_control_text_boundary(raw_name).sanitized.trim_space()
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

fn parse_cache_control_ttl(m map[string]json2.Any) !string {
	cc := m['cache_control'] or { return '' }
	if cc is json2.Null {
		return ''
	}
	if cc !is map[string]json2.Any {
		return error('cache_control must be a JSON object')
	}
	ccm := cc.as_map()
	cc_type := (ccm['type'] or { json2.Any('') }).str().trim_space().to_lower()
	if cc_type != 'ephemeral' {
		return ''
	}
	ttl := (ccm['ttl'] or { json2.Any('') }).str().trim_space().to_lower()
	if ttl.len == 0 {
		return '5m'
	}
	if ttl != '5m' && ttl != '1h' {
		return error('invalid cache_control.ttl "${ttl}" (expected "5m" or "1h")')
	}
	return ttl
}

fn has_ephemeral_cache_control(m map[string]json2.Any) bool {
	if cc := m['cache_control'] {
		if cc is map[string]json2.Any {
			ccm := cc.as_map()
			return (ccm['type'] or { json2.Any('') }).str().trim_space().to_lower() == 'ephemeral'
		}
	}
	return false
}

fn append_or_merge_anthropic_msg(mut msgs []tokenizer.ChatMessage, msg tokenizer.ChatMessage) {
	if msg.role == 'assistant' && msgs.len > 0 && msgs[msgs.len - 1].role == 'assistant' {
		prev := msgs[msgs.len - 1]
		merged_content := if prev.content.len > 0 && msg.content.len > 0 {
			prev.content + '\n' + msg.content
		} else if prev.content.len > 0 {
			prev.content
		} else {
			msg.content
		}
		merged_reason := if prev.reasoning_content.len > 0 && msg.reasoning_content.len > 0 {
			prev.reasoning_content + '\n' + msg.reasoning_content
		} else if prev.reasoning_content.len > 0 {
			prev.reasoning_content
		} else {
			msg.reasoning_content
		}
		mut merged_tcalls := prev.tool_calls.clone()
		for tc in msg.tool_calls {
			merged_tcalls << tc
		}
		msgs[msgs.len - 1] = tokenizer.ChatMessage{
			role:              'assistant'
			content:           merged_content
			reasoning_content: merged_reason
			tool_calls:        merged_tcalls
			tool_call_id:      prev.tool_call_id
			name:              prev.name
		}
		return
	}
	msgs << msg
}

// Rewrites `<|esv_media_K|>` markers in final emitted message order so indices are strictly
// sequential (0, 1, 2, ...) and match the returned media slice for forward-cursor expansion.
fn renumber_media_markers_in_message_order(mut msgs []tokenizer.ChatMessage, raw_media []MediaAttachment) []MediaAttachment {
	if raw_media.len == 0 {
		return raw_media
	}
	prefix := '<|esv_media_'
	suffix := '|>'
	mut ordered := []MediaAttachment{cap: raw_media.len}
	mut used := []bool{len: raw_media.len}
	for i := 0; i < msgs.len; i++ {
		c := msgs[i].content
		if !c.contains(prefix) {
			continue
		}
		mut sb := strings.new_builder(c.len)
		mut cur := 0
		for cur < c.len {
			pos := c.index_after(prefix, cur) or {
				sb.write_string(c[cur..])
				break
			}
			sb.write_string(c[cur..pos])
			num_start := pos + prefix.len
			end_pos := c.index_after(suffix, num_start) or {
				sb.write_string(c[pos..])
				break
			}
			num_str := c[num_start..end_pos]
			mut all_digits := num_str.len > 0
			for b in num_str.bytes() {
				if b < `0` || b > `9` {
					all_digits = false
					break
				}
			}
			if all_digits {
				orig_idx := num_str.int()
				if orig_idx >= 0 && orig_idx < raw_media.len {
					new_idx := ordered.len
					ordered << raw_media[orig_idx]
					used[orig_idx] = true
					sb.write_string('<|esv_media_${new_idx}|>')
					cur = end_pos + suffix.len
					continue
				}
			}
			sb.write_string(c[pos..end_pos + suffix.len])
			cur = end_pos + suffix.len
		}
		msgs[i] = tokenizer.ChatMessage{
			...msgs[i]
			content: sb.str()
		}
	}
	for idx, att in raw_media {
		if !used[idx] {
			ordered << att
		}
	}
	return ordered
}

pub fn parse_anthropic_messages_full_validated(req_map map[string]json2.Any) !([]tokenizer.ChatMessage, []MediaAttachment, []int) {
	msgs, ordered_media, ckpt_msg_idxs, _ := parse_anthropic_messages_full_with_ttls(req_map)!
	return msgs, ordered_media, ckpt_msg_idxs
}

fn parse_anthropic_messages_full_with_ttls(req_map map[string]json2.Any) !([]tokenizer.ChatMessage, []MediaAttachment, []int, []string) {
	mut msgs := []tokenizer.ChatMessage{}
	mut media := []MediaAttachment{}
	mut ckpt_msg_idxs := []int{}
	mut ckpt_ttls := []string{}
	mut pending_tool_use_ids := []string{}
	if sys_any := req_map['system'] {
		mut sys_has_cc := false
		mut sys_ttl := ''
		if sys_any is []json2.Any {
			for item in sys_any {
				if item is map[string]json2.Any {
					if has_ephemeral_cache_control(item) {
						ttl := parse_cache_control_ttl(item)!
						sys_ttl = merge_cache_control_ttl(sys_ttl, ttl)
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
				ckpt_ttls << if sys_ttl.len > 0 { sys_ttl } else { '5m' }
			}
		}
	}
	msgs_any := (req_map['messages'] or { json2.Any([]json2.Any{}) }).as_array()
	for item in msgs_any {
		mm := item.as_map()
		role := (mm['role'] or { json2.Any('user') }).str()
		mut msg_has_cc := has_ephemeral_cache_control(mm)
		mut msg_ttl := ''
		if msg_has_cc {
			msg_ttl = merge_cache_control_ttl(msg_ttl, parse_cache_control_ttl(mm)!)
		}
		c_any := mm['content'] or { json2.Any('') }
		match c_any {
			string {
				if role != 'assistant' {
					heal_orphan_tool_use_ids(mut msgs, mut pending_tool_use_ids)
				}
				append_or_merge_anthropic_msg(mut msgs, tokenizer.ChatMessage{
					role:    role
					content: c_any
				})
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
								ttl := parse_cache_control_ttl(bm)!
								msg_ttl = merge_cache_control_ttl(msg_ttl, ttl)
								msg_has_cc = true
							}
							btype := (bm['type'] or { json2.Any('text') }).str()
							match btype {
								'text' {
									txt := (bm['text'] or { json2.Any('') }).str()
									if txt.len > 0 {
										text_sb.write_string(txt)
									}
								}
								'thinking' {
									think_txt := (bm['thinking'] or { json2.Any('') }).str()
									sig_hex := (bm['signature'] or { json2.Any('') }).str().trim_space()
									if role == 'assistant' && sig_hex.len > 0 {
										mut msg_id_for_sig := (bm['message_id'] or { json2.Any('') }).str().trim_space()
										if msg_id_for_sig.len == 0 {
											msg_id_for_sig = (mm['id'] or { json2.Any('') }).str().trim_space()
										}
										if msg_id_for_sig.len > 0 {
											mut model_for_sig := (bm['model'] or { json2.Any('') }).str().trim_space()
											if model_for_sig.len == 0 {
												model_for_sig = (mm['model'] or { json2.Any('') }).str().trim_space()
											}
											if model_for_sig.len == 0 {
												model_for_sig = (req_map['model'] or { json2.Any('') }).str().trim_space()
											}
											sig_sec := anthropic_sig_secret() or {
												return error('thinking signature verification unavailable: ${err}')
											}
											if !verify_anthropic_thinking_signature(msg_id_for_sig,
												model_for_sig, think_txt, sig_hex, sig_sec) {
												return error('invalid thinking block signature')
											}
										}
									}
									reason_sb.write_string(think_txt)
								}
								'redacted_thinking' {
									rdata := (bm['data'] or { json2.Any('') }).str()
									if rdata.len == 0 {
										return error('redacted_thinking block requires non-empty data')
									}
									reason_sb.write_string('[redacted_thinking:${rdata.len}B]')
								}
								'tool_use' {
									tu_id := (bm['id'] or { json2.Any('') }).str().trim_space()
									tu_name := (bm['name'] or { json2.Any('') }).str().trim_space()
									if tu_id.len == 0 {
										return error('tool_use block requires non-empty id')
									}
									if tu_name.len == 0 || tu_name.len > 200 {
										return error('tool_use block name length must be 1..200')
									}
									inp_val := bm['input'] or { json2.Any(map[string]json2.Any{}) }
									args_str := match inp_val {
										string { inp_val }
										else { inp_val.json_str() }
									}
									tcalls << tokenizer.ChatToolCall{
										id:        tu_id
										call_type: 'function'
										name:      tu_name
										arguments: args_str
									}
								}
								'tool_result' {
									if role != 'user' {
										return error('tool_result block is only permitted in user messages')
									}
									tr_id := (bm['tool_use_id'] or { json2.Any('') }).str().trim_space()
									if tr_id.len == 0 {
										return error('tool_result block requires non-empty tool_use_id')
									}
									if pending_tool_use_ids.len > 0 {
										pending_tool_use_ids = pending_tool_use_ids.filter(it != tr_id)
									}
									tr_raw := if trc := bm['content'] {
										parse_anthropic_tool_result_blocks(trc, role, mut media)!
									} else {
										''
									}
									is_err := if ie := bm['is_error'] {
										!(ie is json2.Null) && ie.bool()
									} else {
										false
									}
									tr_content := if is_err {
										if tr_raw.len > 0 {
											'[tool_error] ${tr_raw}'
										} else {
											'[tool_error]'
										}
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
									if is_audio_content_part_type(btype) {
										return error('unsupported_feature: audio input (${btype}) is not supported')
									} else if att := extract_media_attachment(bm) {
										multimodal.validate_media_role(role)!
										midx := media.len
										media << att
										text_sb.write_string('<|esv_media_${midx}|>')
									} else if is_media_content_part_type(btype) {
										multimodal.validate_media_role(role)!
									}
								}
							}
						}
					}
				}
				if tool_results.len > 0 {
					for tr in tool_results {
						msgs << tr
					}
				}
				if role != 'assistant' {
					heal_orphan_tool_use_ids(mut msgs, mut pending_tool_use_ids)
				}
				if text_sb.len > 0 || reason_sb.len > 0 || tcalls.len > 0 || tool_results.len == 0 {
					append_or_merge_anthropic_msg(mut msgs, tokenizer.ChatMessage{
						role:              role
						content:           text_sb.str()
						reasoning_content: reason_sb.str()
						tool_calls:        tcalls
					})
				}
				if role == 'assistant' && tcalls.len > 0 {
					for tc in tcalls {
						if tc.id.len > 0 && tc.id !in pending_tool_use_ids {
							pending_tool_use_ids << tc.id
						}
					}
				}
			}
			else {
				if role != 'assistant' {
					heal_orphan_tool_use_ids(mut msgs, mut pending_tool_use_ids)
				}
				append_or_merge_anthropic_msg(mut msgs, tokenizer.ChatMessage{
					role:    role
					content: c_any.str()
				})
			}
		}
		if msg_has_cc {
			ckpt_msg_idxs << msgs.len
			ckpt_ttls << if msg_ttl.len > 0 { msg_ttl } else { '5m' }
		}
	}
	ordered_media := renumber_media_markers_in_message_order(mut msgs, media)
	return msgs, ordered_media, ckpt_msg_idxs, ckpt_ttls
}

fn map_template_reasoning_effort(effort string) string {
	match effort.trim_space().to_lower() {
		'low', 'minimal' { return 'low' }
		'medium' { return 'medium' }
		'high' { return 'high' }
		'max' { return 'max' }
		'xhigh' { return 'xhigh' }
		else { return '' }
	}
}

// Compute expanded token count per media attachment from aligned mm_spans (grouping
// contiguous Pixtral row spans that share an img_hash separated by one [IMG_BREAK] token).
fn compute_media_expanded_token_counts(mm_spans []model.ImageEmbedSpan, media_len int, has_start_token bool) []int {
	if media_len <= 0 {
		return []int{}
	}
	start_off := if has_start_token { 1 } else { 0 }
	mut counts := []int{cap: media_len}
	mut i := 0
	for i < mm_spans.len {
		first := mm_spans[i]
		mut last := first
		mut j := i + 1
		for j < mm_spans.len {
			next_sp := mm_spans[j]
			if next_sp.img_hash == last.img_hash && last.start_pos + last.num_tokens + 1 == next_sp.start_pos {
				last = next_sp
				j++
			} else {
				break
			}
		}
		group_lo := if first.start_pos >= start_off { first.start_pos - start_off } else { 0 }
		group_hi := last.start_pos + last.num_tokens + 1
		counts << group_hi - group_lo
		i = j
	}
	return counts
}

fn (mut h Handler) compute_anthropic_checkpoints_expanded(msgs []tokenizer.ChatMessage, tools []tokenizer.ChatTool, enable_think bool, reasoning_effort string, ckpt_msg_idxs []int, media []MediaAttachment, mm_spans []model.ImageEmbedSpan) []int {
	if ckpt_msg_idxs.len == 0 {
		return []int{}
	}
	has_start_token := if h.opts.model != unsafe { nil } {
		v_start, _, _ := h.opts.model.vision_token_ids()
		v_start != 0
	} else {
		true
	}
	expanded_counts := compute_media_expanded_token_counts(mm_spans, media.len, has_start_token)
	mut positions := []int{cap: ckpt_msg_idxs.len}
	for count in ckpt_msg_idxs {
		if count <= 0 || count > msgs.len {
			continue
		}
		sub_prompt := tokenizer.render_chat_prompt_with_effort(msgs[..count], tools, enable_think,
			true, h.default_chat_template(''), reasoning_effort)
		mut tok_pos := 0
		if media.len == 0 {
			tok_pos = h.encode_prompt(sub_prompt).len
		} else {
			mut cursor := 0
			for idx := 0; idx < media.len; idx++ {
				marker := '<|esv_media_${idx}|>'
				if pos := sub_prompt.index_after(marker, cursor) {
					if pos > cursor {
						tok_pos += h.encode_prompt(sub_prompt[cursor..pos]).len
					}
					if idx < expanded_counts.len {
						tok_pos += expanded_counts[idx]
					} else {
						tok_pos += h.estimate_media_tokens([media[idx]])
					}
					cursor = pos + marker.len
				} else {
					break
				}
			}
			if cursor < sub_prompt.len {
				tok_pos += h.encode_prompt(sub_prompt[cursor..]).len
			}
		}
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

fn resolve_default_enable_thinking(default_mode string) bool {
	mode := default_mode.trim_space().to_lower()
	return mode != 'false' && mode != 'off'
}

fn resolve_endpoint_thinking_flags(req_map map[string]json2.Any, default_mode string, reasoning_effort string) (bool, bool) {
	mut enable_think, mut enable_explicit, preserve_think := resolve_thinking_template_flags(req_map,
		resolve_default_enable_thinking(default_mode))
	if th := req_map['thinking'] {
		if !(th is json2.Null) {
			thm := th.as_map()
			th_type := (thm['type'] or { json2.Any('') }).str().trim_space().to_lower()
			if th_type == 'enabled' || th_type == 'adaptive' {
				enable_think = true
				enable_explicit = true
			} else if th_type == 'disabled' {
				enable_think = false
				enable_explicit = true
			}
		}
	}
	if !enable_explicit {
		eff := reasoning_effort.trim_space().to_lower()
		if is_thinking_disabled_effort(eff) {
			enable_think = false
		} else if eff == 'auto' || eff == 'adaptive' {
			enable_think = true
		}
	}
	return enable_think, preserve_think
}

// ===== Shared R8 Request Parsing, Thinking Budget, Multimodal Eviction & Tool Helpers =====

fn is_strict_float_str(s string) bool {
	if s.len == 0 { return false }
	mut i := if s[0] == `+` || s[0] == `-` { 1 } else { 0 }
	if i >= s.len { return false }
	mut digits := 0
	for i < s.len && s[i] >= `0` && s[i] <= `9` {
		digits++
		i++
	}
	if i < s.len && s[i] == `.` {
		i++
		for i < s.len && s[i] >= `0` && s[i] <= `9` {
			digits++
			i++
		}
	}
	if digits == 0 { return false }
	if i < s.len && (s[i] == `e` || s[i] == `E`) {
		i++
		if i < s.len && (s[i] == `+` || s[i] == `-`) { i++ }
		mut ed := 0
		for i < s.len && s[i] >= `0` && s[i] <= `9` {
			ed++
			i++
		}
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
			if s.len == 0 || low in ['nan', '+nan', '-nan', 'inf', '+inf', '-inf', 'infinity',
				'+infinity', '-infinity'] || !is_strict_float_str(s) {
				return none
			}
			parsed := strconv.atof64(s) or {
				eprintln('[server] err=strict_float_parse_failed len=${s.len}')
				return none
			}
			return if math.is_nan(parsed) || math.is_inf(parsed, 0) { none } else { f32(parsed) }
		}
		else { return none }
	}
}

fn parse_strict_i64_any(v json2.Any) ?i64 {
	match v {
		int { return i64(v) }
		i64 { return v }
		f64 {
			return if math.is_nan(v) || math.is_inf(v, 0) || math.floor(v) != v {
				none
			} else {
				i64(v)
			}
		}
		f32 {
			vf := f64(v)
			return if math.is_nan(vf) || math.is_inf(vf, 0) || math.floor(vf) != vf {
				none
			} else {
				i64(vf)
			}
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
			return strconv.parse_int(s, 10, 64) or {
				eprintln('[server] err=strict_int_parse_failed len=${s.len}')
				return none
			}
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
						if ck !in merged || merged[ck] or { json2.Any(json2.Null{}) } is json2.Null {
							merged[ck] = cv
						}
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
	mut preserve_think := true
	if et := req_map['enable_thinking'] {
		if !(et is json2.Null) {
			enable_think = et.bool()
			enable_explicit = true
		}
	}
	if pv := req_map['preserve_thinking'] {
		if !(pv is json2.Null) { preserve_think = pv.bool() }
	}
	if ctk := req_map['chat_template_kwargs'] {
		if ctk is map[string]json2.Any {
			ctk_map := ctk as map[string]json2.Any
			if et := ctk_map['enable_thinking'] {
				if !(et is json2.Null) {
					enable_think = et.bool()
					enable_explicit = true
				}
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
	return compute_effective_thinking_budget(budget, max_tokens, explicit_reserve,
		default_think_close_headroom)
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
			if eb == 0 {
				eff_enable = false
				budget = 0
			} else if budget <= 0 {
				budget = eb
			}
		}
	}
	if !eff_enable {
		budget = 0
	} else if budget > 0 {
		budget = clamp_thinking_budget_for_max_tokens(budget, max_tokens, 0)
	}
	if budget <= 0 && eff.len == 0 && answer_temp < 0.0 {
		return false, cognition.ThinkingBudgetController{}
	}
	return true, cognition.new_thinking_budget_controller_from_config(cognition.ThinkingBudgetConfig{
		enable_thinking:    eff_enable
		budget_tokens:      budget
		effort:             eff
		answer_temperature: answer_temp
	}, eff_enable)
}

// format_streamed_tool_arg_pair applies schema coercion via normalize_tool_args_json
// to a single streamed tool parameter and returns `"key":<coerced_value>`.
pub fn format_streamed_tool_arg_pair(key string, val string, schema_json string, need_comma bool) string {
	coerced_obj := cognition.normalize_tool_args_json({
		key: val
	}, schema_json)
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
	wd_str := if wd := req_map['wire_dialect'] {
		if wd is json2.Null { '' } else { wd.str() }
	} else {
		''
	}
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
	new_r := if tr_r.len > 0 {
		if reasoning.len > 0 { reasoning + tr_r.str() } else { tr_r.str() }
	} else {
		reasoning
	}
	return tr_c.str(), new_r, out_tcs
}

fn finalize_anthropic_stop_reason(raw_stop_reason string, emitted_tool_blocks int) string {
	if raw_stop_reason == 'refusal' || raw_stop_reason == 'pause_turn'
		|| raw_stop_reason == 'model_context_window_exceeded' {
		return raw_stop_reason
	}
	if emitted_tool_blocks > 0 {
		if raw_stop_reason == 'max_tokens' || raw_stop_reason == 'stop_sequence' {
			return raw_stop_reason
		}
		return 'tool_use'
	}
	if raw_stop_reason == 'tool_use' {
		return 'end_turn'
	}
	return raw_stop_reason
}

fn count_trailing_backslashes(s string) int {
	mut n := 0
	for i := s.len - 1; i >= 0 && s[i] == `\\`; i-- {
		n++
	}
	return n
}

struct StreamedToolArgState {
mut:
	cur_key      string
	cur_val      string
	cur_args     string
	cur_args_sb  strings.Builder = strings.new_builder(64)
	cur_is_raw   bool
	ignore_cur   bool
	emitted_keys int
	seen_keys    map[string]bool
}

fn (mut s StreamedToolArgState) reset() {
	s.cur_key = ''
	s.cur_val = ''
	s.cur_args = ''
	s.cur_args_sb = strings.new_builder(64)
	s.cur_is_raw = false
	s.ignore_cur = false
	s.emitted_keys = 0
	s.seen_keys = map[string]bool{}
}

fn (s &StreamedToolArgState) cur_args_str() string {
	sb_s := s.cur_args_sb.after(0)
	if sb_s.len > 0 {
		return sb_s
	}
	return s.cur_args
}

fn advance_streamed_tool_arg(mut s StreamedToolArgState, td &cognition.ToolCallDelta, schema string) string {
	if td.arg_key.len == 0 {
		return ''
	}
	mut sb := strings.new_builder(64)
	if td.arg_key != s.cur_key {
		if s.cur_key.len > 0 && !s.ignore_cur {
			cur_a := s.cur_args_str()
			if s.cur_is_raw {
				// Raw JSON literal was emitted unquoted; emit null if empty so JSON stays valid.
				if cur_a.trim_space().len == 0 {
					sb.write_string('null')
				}
			} else if s.cur_val == '\x00STREAM' {
				sb.write_string(if count_trailing_backslashes(cur_a) % 2 == 1 { '\\"' } else { '"' })
			} else {
				sb.write_string(format_streamed_tool_arg_pair(s.cur_key, s.cur_val, schema, s.emitted_keys > 0))
			}
			s.seen_keys[s.cur_key] = true
			s.emitted_keys++
		}
		s.cur_key = td.arg_key
		s.cur_args = ''
		s.cur_args_sb = strings.new_builder(64)
		// Drop duplicate keys already emitted for this tool call to avoid corrupting JSON objects.
		if td.arg_key in s.seen_keys {
			s.ignore_cur = true
			s.cur_is_raw = false
			s.cur_v_clear()
			return sb.str()
		}
		s.ignore_cur = false
		if td.is_raw_json {
			s.cur_is_raw = true
			s.cur_v_clear()
			s.cur_args_sb.write_string(td.arg_delta)
			s.cur_args = td.arg_delta
			if s.emitted_keys > 0 {
				sb.write_u8(`,`)
			}
			sb.write_string(jstr(td.arg_key))
			sb.write_u8(`:`)
			sb.write_string(td.arg_delta)
		} else if tool_param_needs_scalar_coercion(schema, td.arg_key) {
			s.cur_is_raw = false
			s.cur_val = td.arg_delta
		} else {
			s.cur_is_raw = false
			s.cur_val = '\x00STREAM'
			esc := json_escape_inner(td.arg_delta)
			s.cur_args_sb.write_string(esc)
			s.cur_args = esc
			if s.emitted_keys > 0 {
				sb.write_u8(`,`)
			}
			sb.write_string(jstr(td.arg_key))
			sb.write_string(':"')
			sb.write_string(esc)
		}
		return sb.str()
	}
	if s.ignore_cur || td.arg_delta.len == 0 {
		return ''
	}
	if s.cur_is_raw {
		if s.cur_args_sb.len == 0 && s.cur_args.len > 0 {
			s.cur_args_sb.write_string(s.cur_args)
		}
		s.cur_args_sb.write_string(td.arg_delta)
		s.cur_args = s.cur_args_sb.after(0)
		return td.arg_delta
	}
	if s.cur_val == '\x00STREAM' {
		esc := json_escape_inner(td.arg_delta)
		if s.cur_args_sb.len == 0 && s.cur_args.len > 0 {
			s.cur_args_sb.write_string(s.cur_args)
		}
		s.cur_args_sb.write_string(esc)
		s.cur_args = s.cur_args_sb.after(0)
		return esc
	}
	s.cur_val += td.arg_delta
	return ''
}

fn (mut s StreamedToolArgState) cur_v_clear() {
	s.cur_val = ''
}

fn closing_tool_args_fragment(s &StreamedToolArgState, schema string) string {
	if s.cur_key.len == 0 || s.ignore_cur {
		return '}'
	}
	cur_a := s.cur_args_str()
	if s.cur_is_raw {
		if cur_a.trim_space().len == 0 {
			return 'null}'
		}
		return '}'
	}
	if s.cur_val == '\x00STREAM' {
		return if count_trailing_backslashes(cur_a) % 2 == 1 { '\\"}' } else { '"}' }
	}
	return format_streamed_tool_arg_pair(s.cur_key, s.cur_val, schema, s.emitted_keys > 0) + '}'
}

// apply_leave_out_image_eviction_with_start drops oldest image groups when exceeding
// `max_images` or `max_seq_len`, shifting surviving spans. Set `has_start_token: false`
// for Pixtral models where `v_start == 0` is omitted, preventing preceding text deletion.
// Contiguous row spans sharing an `img_hash` separated by a single `[IMG_BREAK]` token
// are evicted/retained as one atomic image group.
pub fn apply_leave_out_image_eviction_with_start(token_ids []u32, spans []model.ImageEmbedSpan, max_images int, max_seq_len int, has_start_token bool) ([]u32, []model.ImageEmbedSpan) {
	if spans.len == 0 { return token_ids, spans }
	start_off := if has_start_token { 1 } else { 0 }
	mut grp_first := []int{cap: spans.len}
	mut grp_last := []int{cap: spans.len}
	mut grp_lo := []int{cap: spans.len}
	mut grp_hi := []int{cap: spans.len}
	mut total_span_toks := 0
	mut entries := []multimodal.ImageEvictionEntry{cap: spans.len}
	mut i := 0
	for i < spans.len {
		first := spans[i]
		mut last := first
		mut j := i + 1
		for j < spans.len {
			next_sp := spans[j]
			if next_sp.img_hash == last.img_hash && last.start_pos + last.num_tokens + 1 == next_sp.start_pos {
				last = next_sp
				j++
			} else {
				break
			}
		}
		lo := if first.start_pos >= start_off { first.start_pos - start_off } else { 0 }
		hi := if last.start_pos + last.num_tokens + 1 <= token_ids.len {
			last.start_pos + last.num_tokens + 1
		} else {
			token_ids.len
		}
		span_total := if hi > lo { hi - lo } else { 0 }
		total_span_toks += span_total
		entries << multimodal.ImageEvictionEntry{ index: grp_first.len, img_hash: first.img_hash, num_tokens: span_total }
		grp_first << i
		grp_last << j - 1
		grp_lo << lo
		grp_hi << hi
		i = j
	}
	mut max_img_toks := 0
	if max_seq_len > 0 && token_ids.len > max_seq_len {
		text_toks := token_ids.len - total_span_toks
		max_img_toks = if max_seq_len > text_toks { max_seq_len - text_toks } else { 0 }
	}
	if max_images <= 0 && max_img_toks <= 0 && (max_seq_len <= 0 || token_ids.len <= max_seq_len) {
		return token_ids, spans
	}
	plan := multimodal.plan_leave_out_oldest_images(entries, max_images, max_img_toks)
	if plan.evicted_indices.len == 0 { return token_ids, spans }
	mut evicted := map[int]bool{}
	for idx in plan.evicted_indices { evicted[idx] = true }
	mut new_ids := []u32{cap: token_ids.len}
	mut new_spans := []model.ImageEmbedSpan{cap: spans.len}
	mut pos := 0
	for g := 0; g < grp_first.len; g++ {
		lo := grp_lo[g]
		hi := grp_hi[g]
		if lo > pos { new_ids << token_ids[pos..lo] }
		if !evicted[g] {
			shift := new_ids.len - lo
			new_ids << token_ids[lo..hi]
			for si := grp_first[g]; si <= grp_last[g]; si++ {
				sp := spans[si]
				new_spans << model.ImageEmbedSpan{ ...sp, start_pos: sp.start_pos + shift }
			}
		}
		pos = hi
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
			if m.role == 'tool' && m.content.len > biggest_len {
				biggest_len = m.content.len
				biggest_idx = i
			}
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

fn (mut h Handler) apply_auto_truncation_if_needed(req_map map[string]json2.Any, max_seq_len int, mut msgs []tokenizer.ChatMessage, tools []tokenizer.ChatTool, enable_think bool, preserve_think bool, custom_tpl string, prompt string) !string {
	trunc_mode := if tv := req_map['truncation'] {
		if tv is json2.Null { '' } else { tv.str().trim_space().to_lower() }
	} else {
		''
	}
	if trunc_mode == 'auto' && max_seq_len > 0 && h.encode_prompt(prompt).len > max_seq_len {
		pruned_msgs, pruned_ok := prune_oversized_tool_outputs_for_budget(msgs, max_seq_len, fn [mut h] (s string) []u32 {
			return h.encode_prompt(s)
		})
		if pruned_ok {
			msgs = pruned_msgs.clone()
			parsed_extras := parse_request_budget_extras(req_map, map[int]f32{}, false, 0)!
			tpl_effort := map_template_reasoning_effort(parsed_extras.reasoning_effort)
			return tokenizer.render_chat_prompt_with_effort(msgs, tools, enable_think,
				preserve_think, custom_tpl, tpl_effort)
		}
	}
	return prompt
}

fn (mut st ResponsesStreamState) close_active_tool_item(send_event fn (string, string) bool, item_status string) bool {
	idx := st.output_index
	if st.tc_is_custom {
		raw_inp := st.tc_args_sb.str()
		if !st.emit(send_event, 'response.custom_tool_call_input.done', '"item_id":${jstr(st.tc_id)},"output_index":${idx},"input":${jstr(raw_inp)}') {
			return false
		}
		ctc_item := resp_custom_tool_call_item_json(st.tc_id, st.tc_call_id, st.tc_name, raw_inp, item_status)
		if !st.emit(send_event, 'response.output_item.done', '"item_id":${jstr(st.tc_id)},"output_index":${idx},"item":${ctc_item}') {
			return false
		}
		st.completed_items << ctc_item
	} else {
		mut cur_args := st.tc_args_sb.str()
		close_frag := closing_tool_args_fragment(&StreamedToolArgState{
			cur_key:      st.tc_cur_key
			cur_val:      st.tc_cur_val
			cur_args:     cur_args
			cur_is_raw:   st.tc_cur_is_raw
			emitted_keys: st.tc_param_idx
		}, st.tc_cur_schema)
		final_args := cur_args + close_frag
		if !st.emit(send_event, 'response.function_call_arguments.delta', '"item_id":${jstr(st.tc_id)},"output_index":${idx},"delta":${jstr(close_frag)}') {
			return false
		}
		if !st.emit(send_event, 'response.function_call_arguments.done', '"item_id":${jstr(st.tc_id)},"output_index":${idx},"arguments":${jstr(final_args)}') {
			return false
		}
		fc_item := resp_function_call_item_json(st.tc_id, st.tc_call_id, st.tc_name, final_args, item_status)
		if !st.emit(send_event, 'response.output_item.done', '"item_id":${jstr(st.tc_id)},"output_index":${idx},"item":${fc_item}') {
			return false
		}
		if st.tool_calls.len < responses_max_tool_calls {
			st.tool_calls << tokenizer.ChatToolCall{ id: st.tc_call_id, call_type: 'function', name: st.tc_name, arguments: final_args }
		}
		st.completed_items << fc_item
	}
	st.output_index++
	st.tc_streaming = false
	st.tc_id = ''
	st.tc_call_id = ''
	st.tc_name = ''
	st.tc_is_custom = false
	st.tc_param_idx = 0
	st.tc_cur_key = ''
	st.tc_cur_val = ''
	st.tc_cur_args = ''
	st.tc_cur_is_raw = false
	st.tc_cur_schema = ''
	st.tc_args_sb = strings.new_builder(128)
	return true
}
