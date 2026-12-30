module anthropic

import config
import contracts
import crypto.hmac
import crypto.rand
import crypto.sha256
import json2
import net
import net.http
import server.infra
import server.protocols.shared
import server.security
import server.wire
import strings
import tokenizer

// ===== Native Anthropic POST /v1/messages =====

pub struct AnthropicSigConfig {
pub:
	thinking_sig_key string
}

// AnthropicCtx carries narrow state injected from server.http into pure OHS+ACL handlers.
@[heap]
pub struct AnthropicCtx {
pub mut:
	sig_state                                  &security.AnthropicSigSecretState                                                                                                   = &security.AnthropicSigSecretState{}
	sig_cfg                                    AnthropicSigConfig
	cfg_store                                  &config.ConfigStore                                                                                                                 = unsafe { nil }
	req_id_state                               &infra.RequestIdStateBox                                                                                                            = unsafe { nil }
	vocab_strs                                 []string
	has_vision_start_token_fn                  fn () bool                                                                                                                          = unsafe { nil }
	default_chat_template_fn                   fn (string) string                                                                                                                  = unsafe { nil }
	encode_prompt_fn                           fn (string) []u32                                                                                                                   = unsafe { nil }
	estimate_media_tokens_fn                   fn ([]infra.MediaAttachment) int                                                                                                    = unsafe { nil }
	next_hex_id_fn                             fn (string) !string                                                                                                                 = unsafe { nil }
	next_req_id_fn                             fn (string) string                                                                                                                  = unsafe { nil }
	eval_loop_breaker_fn                       fn ([]tokenizer.ChatMessage) contracts.LoopBreakerDecision                                                                          = unsafe { nil }
	prepare_multimodal_tokens_fn               fn (string, []infra.MediaAttachment) !([]u32, []contracts.ImageEmbedSpan)                                                           = unsafe { nil }
	compute_anthropic_checkpoints_expanded_fn  fn ([]tokenizer.ChatMessage, []tokenizer.ChatTool, bool, string, []int, []infra.MediaAttachment, []contracts.ImageEmbedSpan) []int = unsafe { nil }
	match_radix_prefix_tokens_multimodal_fn    fn ([]u32, []contracts.ImageEmbedSpan) int                                                                                          = unsafe { nil }
	prepare_server_tools_and_guards_fn         fn (mut map[string]json2.Any, string, string)                                                                                       = unsafe { nil }
	apply_output_security_guards_fn            fn (map[string]json2.Any, string, string, string, []contracts.ParsedToolCall, string) (string, bool)                                = unsafe { nil }
	compute_budget_for_request_fn              fn (int, &contracts.SamplerParams, bool) infra.InfraRequestBudget                                                                    = unsafe { nil }
	run_scheduled_request_with_cache_fn        fn (string, &contracts.SamplerParams, contracts.LoopDecision, bool, string, string, &infra.RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int, string, int) = unsafe { nil }
	stream_scheduled_request_with_cache_fn     fn (string, &contracts.SamplerParams, contracts.LoopDecision, bool, string, string, &infra.RequestForwardExtras, fn (int) bool, fn (contracts.StreamDelta) bool) (int, int, int, int, string, int, string, int) = unsafe { nil }
	maybe_run_anthropic_server_tools_fn        fn ([]tokenizer.ChatMessage, []tokenizer.ChatTool, bool, &contracts.SamplerParams, contracts.LoopDecision, string, string, string, string, string, mut []contracts.ParsedToolCall, string, int, int) (string, string, string, int, int) = unsafe { nil }
	stream_anthropic_server_tool_followup_fn   fn (mut net.TcpConn, mut infra.SseEmitState, string, []tokenizer.ChatMessage, []tokenizer.ChatTool, bool, &contracts.SamplerParams, contracts.LoopDecision, string, string, []contracts.ParsedToolCall, int) (string, int) = unsafe { nil }
	collect_stream_fallback_tool_calls_fn      fn (string, []tokenizer.ChatTool, string, []tokenizer.ChatMessage, map[string]json2.Any, bool, bool, string, string) []contracts.ParsedToolCall = unsafe { nil }
	tool_parser_hooks                          infra.ToolParserHooks
	cognition_ops                              contracts.CognitionProtocolHooks
	canonicalize_tools_fn                      fn ([]tokenizer.ChatTool) []tokenizer.ChatTool                                                                                       = unsafe { nil }
	resolve_loop_decision_fn                   fn (int, bool, bool, int, ?bool) contracts.LoopDecision                                                                                = unsafe { nil }
	validate_json_schema_output_fn             fn (string, string, []string) bool                                                                                                     = unsafe { nil }
	parse_request_budget_extras_fn             fn (map[string]json2.Any, map[int]f32, bool, int) !infra.RequestForwardExtras                                                          = unsafe { nil }
}

fn (ctx &AnthropicCtx) parse_request_budget_extras(req_map map[string]json2.Any, logit_bias map[int]f32, want_logprobs bool, top_logprobs int) !infra.RequestForwardExtras {
	if ctx.parse_request_budget_extras_fn == unsafe { nil } {
		return error('parse_request_budget_extras callback is not wired')
	}
	return ctx.parse_request_budget_extras_fn(req_map, logit_bias, want_logprobs, top_logprobs)
}

const min_anthropic_sig_key_len = 32

pub fn anthropic_sig_secret(mut st security.AnthropicSigSecretState, cfg AnthropicSigConfig) ![]u8 {
	env_key := cfg.thinking_sig_key.trim_space()
	if env_key.len > 0 {
		if env_key.len < min_anthropic_sig_key_len {
			return error('thinking_sig_key must be at least ${min_anthropic_sig_key_len} bytes')
		}
		return env_key.bytes()
	}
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

pub fn anthropic_thinking_signature_model(msg_id string, model_name string, thinking_text string, secret []u8) !string {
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

pub fn verify_anthropic_thinking_signature(msg_id string, model_name string, thinking_text string, sig_hex string, secret []u8) bool {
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

pub fn anthropic_err_resp(status http.Status, err_type string, msg string) http.Response {
	mut retry_s := 0
	if status == .service_unavailable || err_type == 'overloaded_error' {
		retry_s = 1
	} else if status == .too_many_requests || err_type == 'rate_limit_error' {
		retry_s = 2
	}
	return wire.ApiError{
		status:        status
		err_type:      err_type
		code:          err_type
		message:       msg
		retry_after_s: retry_s
	}.to_anthropic_response()
}

// ===== D1-10: Anthropic output_config.format / output_format JSON Schema Extraction =====

pub fn parse_anthropic_output_config(hooks contracts.CognitionProtocolHooks, req_map map[string]json2.Any) !(string, string, string) {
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
			if hooks.json_object_gbnf_src == unsafe { nil } {
				return error('cognition_ops.json_object_gbnf_src callback is not wired')
			}
			return 'Respond with a valid JSON object only.', '{"type":"json_object"}', hooks.json_object_gbnf_src()
		}
		'json_schema' {
			if hooks.validate_json_schema_grammar == unsafe { nil }
				|| hooks.compile_json_schema_to_gbnf_src == unsafe { nil } {
				return error('cognition_ops grammar callbacks are not wired')
			}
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
			vres := hooks.validate_json_schema_grammar(schema_str, contracts.GrammarLimits{})
			if !vres.ok {
				return error(vres.err.message)
			}
			gbnf_src := hooks.compile_json_schema_to_gbnf_src(schema_str) or {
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

fn parse_anthropic_tool_result_blocks(v json2.Any, role string, mut media []infra.MediaAttachment) !string {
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
						} else if infra.is_audio_content_part_type(btype) {
							return error('unsupported_feature: audio input (${btype}) is not supported')
						} else if att := infra.extract_media_attachment(bm) {
							contracts.validate_media_role(role)!
							midx := media.len
							media << att
							sb.write_string('<|esv_media_${midx}|>')
						} else if infra.is_media_content_part_type(btype) {
							contracts.validate_media_role(role)!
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

pub fn parse_anthropic_text_blocks(v json2.Any) string {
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

pub fn parse_anthropic_tools(req_map map[string]json2.Any) []tokenizer.ChatTool {
	mut out := []tokenizer.ChatTool{}
	tools_any := req_map['tools'] or { return out }
	for item in tools_any.as_array() {
		tm := item.as_map()
		raw_name := (tm['name'] or { json2.Any('') }).str()
		name := security.sanitize_control_text_boundary(raw_name).sanitized.trim_space()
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

pub fn parse_cache_control_ttl(m map[string]json2.Any) !string {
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

pub fn has_ephemeral_cache_control(m map[string]json2.Any) bool {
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
fn renumber_media_markers_in_message_order(mut msgs []tokenizer.ChatMessage, raw_media []infra.MediaAttachment) []infra.MediaAttachment {
	if raw_media.len == 0 {
		return raw_media
	}
	prefix := '<|esv_media_'
	suffix := '|>'
	mut ordered := []infra.MediaAttachment{cap: raw_media.len}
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

pub fn parse_anthropic_messages_full_with_ttls_in(mut sig_state security.AnthropicSigSecretState, sig_cfg AnthropicSigConfig, req_map map[string]json2.Any) !([]tokenizer.ChatMessage, []infra.MediaAttachment, []int, []string) {
	mut msgs := []tokenizer.ChatMessage{}
	mut media := []infra.MediaAttachment{}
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
				if ckpt_msg_idxs.len >= 4 {
					return error('at most 4 cache_control breakpoints are allowed per request')
				}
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
											if &sig_state == unsafe { nil } {
												return error('thinking signature verification requires AnthropicSigSecretState; use parse_anthropic_messages_full_with_ttls_in')
											}
											sig_sec := anthropic_sig_secret(mut sig_state, sig_cfg) or {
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
									if infra.is_audio_content_part_type(btype) {
										return error('unsupported_feature: audio input (${btype}) is not supported')
									} else if att := infra.extract_media_attachment(bm) {
										contracts.validate_media_role(role)!
										midx := media.len
										media << att
										text_sb.write_string('<|esv_media_${midx}|>')
									} else if infra.is_media_content_part_type(btype) {
										contracts.validate_media_role(role)!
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
			if ckpt_msg_idxs.len >= 4 {
				return error('at most 4 cache_control breakpoints are allowed per request')
			}
			ckpt_msg_idxs << msgs.len
			ckpt_ttls << if msg_ttl.len > 0 { msg_ttl } else { '5m' }
		}
	}
	ordered_media := renumber_media_markers_in_message_order(mut msgs, media)
	return msgs, ordered_media, ckpt_msg_idxs, ckpt_ttls
}

// Compute expanded token count per media attachment from aligned mm_spans (grouping
// contiguous Pixtral row spans that share an img_hash separated by one [IMG_BREAK] token).
pub fn compute_media_expanded_token_counts(mm_spans []contracts.ImageEmbedSpan, media_len int, has_start_token bool) []int {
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

pub fn compute_anthropic_checkpoints_expanded(mut ctx AnthropicCtx, msgs []tokenizer.ChatMessage, tools []tokenizer.ChatTool, enable_think bool, reasoning_effort string, ckpt_msg_idxs []int, media []infra.MediaAttachment, mm_spans []contracts.ImageEmbedSpan) []int {
	if ckpt_msg_idxs.len == 0 {
		return []int{}
	}
	has_start_token := if ctx.has_vision_start_token_fn != unsafe { nil } {
		ctx.has_vision_start_token_fn()
	} else {
		true
	}
	expanded_counts := compute_media_expanded_token_counts(mm_spans, media.len, has_start_token)
	mut positions := []int{cap: ckpt_msg_idxs.len}
	for count in ckpt_msg_idxs {
		if count <= 0 || count > msgs.len {
			continue
		}
		def_tpl := if ctx.default_chat_template_fn != unsafe { nil } {
			ctx.default_chat_template_fn('')
		} else {
			''
		}
		sub_prompt := tokenizer.render_chat_prompt_with_effort(msgs[..count], tools, enable_think,
			true, def_tpl, reasoning_effort)
		mut tok_pos := 0
		if media.len == 0 {
			tok_pos = if ctx.encode_prompt_fn != unsafe { nil } {
				ctx.encode_prompt_fn(sub_prompt).len
			} else {
				0
			}
		} else {
			mut cursor := 0
			for idx := 0; idx < media.len; idx++ {
				marker := '<|esv_media_${idx}|>'
				if pos := sub_prompt.index_after(marker, cursor) {
					if pos > cursor {
						tok_pos += if ctx.encode_prompt_fn != unsafe { nil } {
							ctx.encode_prompt_fn(sub_prompt[cursor..pos]).len
						} else {
							0
						}
					}
					if idx < expanded_counts.len {
						tok_pos += expanded_counts[idx]
					} else {
						tok_pos += if ctx.estimate_media_tokens_fn != unsafe { nil } {
							ctx.estimate_media_tokens_fn([media[idx]])
						} else {
							0
						}
					}
					cursor = pos + marker.len
				} else {
					break
				}
			}
			if cursor < sub_prompt.len {
				tok_pos += if ctx.encode_prompt_fn != unsafe { nil } {
					ctx.encode_prompt_fn(sub_prompt[cursor..]).len
				} else {
					0
				}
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

pub fn clamp_thinking_budget_for_max_tokens(budget int, max_tokens int, explicit_reserve int) int {
	return infra.compute_effective_thinking_budget(budget, max_tokens, explicit_reserve,
		infra.default_think_close_headroom)
}

// resolve_thinking_budget_config resolves fixed `reasoning_effort` levels to `budget_tokens`,
// handles `none`/`off`/`disabled`, and clamps the budget against `max_tokens`.
pub fn resolve_thinking_budget_config(explicit_budget int, reasoning_effort string, max_tokens int, answer_temp f32, enable_thinking bool) (bool, contracts.ThinkingBudgetConfig, bool) {
	eff := reasoning_effort.trim_space().to_lower()
	mut budget := explicit_budget
	mut eff_enable := enable_thinking
	if eff.len > 0 {
		eb, ok := contracts.effort_to_budget_tokens(eff)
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
		return false, contracts.ThinkingBudgetConfig{}, false
	}
	return true, contracts.ThinkingBudgetConfig{
		enable_thinking:    eff_enable
		budget_tokens:      budget
		effort:             eff
		answer_temperature: answer_temp
	}, eff_enable
}

pub fn finalize_anthropic_stop_reason(raw_stop_reason string, emitted_tool_blocks int) string {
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

// apply_leave_out_image_eviction_with_start drops oldest image groups when exceeding
// `max_images` or `max_seq_len`, shifting surviving spans. Set `has_start_token: false`
// for Pixtral models where `v_start == 0` is omitted, preventing preceding text deletion.
// Contiguous row spans sharing an `img_hash` separated by a single `[IMG_BREAK]` token
// are evicted/retained as one atomic image group.
pub fn apply_leave_out_image_eviction_with_start(token_ids []u32, spans []contracts.ImageEmbedSpan, max_images int, max_seq_len int, has_start_token bool) ([]u32, []contracts.ImageEmbedSpan) {
	if spans.len == 0 { return token_ids, spans }
	start_off := if has_start_token { 1 } else { 0 }
	mut grp_first := []int{cap: spans.len}
	mut grp_last := []int{cap: spans.len}
	mut grp_lo := []int{cap: spans.len}
	mut grp_hi := []int{cap: spans.len}
	mut total_span_toks := 0
	mut entries := []contracts.ImageEvictionEntry{cap: spans.len}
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
		entries << contracts.ImageEvictionEntry{ index: grp_first.len, img_hash: first.img_hash, num_tokens: span_total }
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
	plan := contracts.plan_leave_out_oldest_images(entries, max_images, max_img_toks)
	if plan.evicted_indices.len == 0 { return token_ids, spans }
	mut evicted := map[int]bool{}
	for idx in plan.evicted_indices { evicted[idx] = true }
	mut new_ids := []u32{cap: token_ids.len}
	mut new_spans := []contracts.ImageEmbedSpan{cap: spans.len}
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
				new_spans << contracts.ImageEmbedSpan{ ...sp, start_pos: sp.start_pos + shift }
			}
		}
		pos = hi
	}
	if pos < token_ids.len { new_ids << token_ids[pos..] }
	return new_ids, new_spans
}

pub fn apply_auto_truncation_if_needed(mut ctx AnthropicCtx, req_map map[string]json2.Any, max_seq_len int, mut msgs []tokenizer.ChatMessage, tools []tokenizer.ChatTool, enable_think bool, preserve_think bool, custom_tpl string, prompt string) !string {
	return shared.apply_auto_truncation_if_needed(ctx.encode_prompt_fn, req_map, max_seq_len,
		mut msgs, tools, enable_think, preserve_think, custom_tpl, prompt)
}
