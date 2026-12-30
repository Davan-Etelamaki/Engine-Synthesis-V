module infra

import contracts
import crypto.hmac
import crypto.sha256
import encoding.base64
import json2
import net.http
import server.wire
import strings
import time
import tokenizer

// responses_err renders a canonical /v1/responses JSON error response with Retry-After hints.
pub fn responses_err(status http.Status, msg string, etype string, param string, code string) http.Response {
	mut pb := 'null'
	if param.len > 0 {
		pb = wire.jstr(param)
	}
	mut resp := wire.json_resp(status, '{"error":{"message":${wire.jstr(msg)},"type":${wire.jstr(etype)},"param":${pb},"code":${wire.jstr(code)}}}')
	if status == .too_many_requests {
		resp.header.set(.retry_after, '2')
	} else if status == .service_unavailable {
		resp.header.set(.retry_after, '1')
	}
	return resp
}

// responses_err_from translates `param|code|message` errors into /v1/responses HTTP responses.
pub fn responses_err_from(err_str string, fallback_param string) http.Response {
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

// sign_compaction_summary HMAC-SHA256 signs and base64-encodes a compaction summary payload.
pub fn sign_compaction_summary(secret []u8, summary string) string {
	if secret.len < 32 {
		return ''
	}
	b64 := base64.encode_str(summary)
	mac := hmac.new(secret, summary.bytes(), sha256.sum, sha256.block_size)
	return 'v1.${mac.hex()}.${b64}'
}

// map_template_reasoning_effort normalizes reasoning effort labels for chat templates.
pub fn map_template_reasoning_effort(effort string) string {
	match effort.trim_space().to_lower() {
		'low', 'minimal' { return 'low' }
		'medium' { return 'medium' }
		'high' { return 'high' }
		'max' { return 'max' }
		'xhigh' { return 'xhigh' }
		else { return '' }
	}
}

fn resolve_default_enable_thinking(default_mode string) bool {
	mode := default_mode.trim_space().to_lower()
	return mode != 'false' && mode != 'off'
}

fn is_thinking_disabled_effort(effort string) bool {
	return effort.trim_space().to_lower() in ['none', 'off', 'disabled']
}

// resolve_thinking_template_flags resolves enable_thinking/preserve_thinking from request JSON.
pub fn resolve_thinking_template_flags(req_map map[string]json2.Any, default_enable bool) (bool, bool, bool) {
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
		if !(pv is json2.Null) {
			preserve_think = pv.bool()
		}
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
				if !(pv is json2.Null) {
					preserve_think = pv.bool()
				}
			}
		}
	}
	return enable_think, enable_explicit, preserve_think
}

// resolve_endpoint_thinking_flags applies explicit thinking.type and effort overrides.
pub fn resolve_endpoint_thinking_flags(req_map map[string]json2.Any, default_mode string, reasoning_effort string) (bool, bool) {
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

// TopLogprobEntry carries one candidate token ID and its log-probability.
pub struct TopLogprobEntry {
pub:
	token_id u32
	logprob  f32
}

// TokenLogprob carries sampled token log-probability, rank, and optional top candidates.
pub struct TokenLogprob {
pub:
	token_id   u32
	logprob    f32
	rank       int = 1
	top_tokens []TopLogprobEntry
}

// ServerGuardResult carries post-generation safety/audit guard verdicts across protocols.
pub struct ServerGuardResult {
pub mut:
	spiral_suspect      bool
	audit_passed        bool
	audit_reasons       []string
	loop_action         string
	healed_shell_val    string
	shell_healed        bool
	image_ok            bool = true
	image_note          string
	sanitized_response  string
	markdown_flagged    bool
	injection_dominated bool
	injection_dominance f64
	receipts            []string
}

// ToolCallRepairResult carries the outcome of repairing a parsed tool call.
pub struct ToolCallRepairResult {
pub:
	name     string
	args     map[string]string
	call_id  string
	repaired bool
	reason   string
}

// ToolParserHooks injects cognition.parser callbacks from the composition root
// so server packages stay free of direct cognition imports.
pub struct ToolParserHooks {
pub:
	repair_tool_call_fn            fn (contracts.ParsedToolCall, []tokenizer.ChatTool, []string) ToolCallRepairResult = unsafe { nil }
	normalize_tool_args_json_fn    fn (map[string]string, string) string                                             = unsafe { nil }
	recover_truncated_tool_call_fn fn (string, []tokenizer.ChatTool, []string) ToolCallRecovery                      = unsafe { nil }
}

pub fn (h ToolParserHooks) repair_tool_call(tc contracts.ParsedToolCall, offered_tools []tokenizer.ChatTool, recent_history []string) !ToolCallRepairResult {
	if h.repair_tool_call_fn == unsafe { nil } {
		return error('tool_parser_hooks_unwired: repair_tool_call')
	}
	return h.repair_tool_call_fn(tc, offered_tools, recent_history)
}

pub fn (h ToolParserHooks) normalize_tool_args_json(args map[string]string, schema_json string) !string {
	if h.normalize_tool_args_json_fn == unsafe { nil } {
		return error('tool_parser_hooks_unwired: normalize_tool_args_json')
	}
	return h.normalize_tool_args_json_fn(args, schema_json)
}

// ToolCallRecovery carries the result of recovering a truncated `<tool_call>` block.
pub struct ToolCallRecovery {
pub:
	call    ?contracts.ParsedToolCall
	tag_pos int = -1
}

pub fn (h ToolParserHooks) recover_truncated_tool_call(raw_content string, offered_tools []tokenizer.ChatTool, recent_history []string) !ToolCallRecovery {
	if h.recover_truncated_tool_call_fn == unsafe { nil } {
		return error('tool_parser_hooks_unwired: recover_truncated_tool_call')
	}
	return h.recover_truncated_tool_call_fn(raw_content, offered_tools, recent_history)
}

// finalize_tool_calls_with_repair_with_hooks repairs parsed tool calls via injected
// ToolParserHooks (fail-closed if unwired) and recovers truncated `<tool_call>` JSON.
pub fn finalize_tool_calls_with_repair_with_hooks(hooks ToolParserHooks, parsed []contracts.ParsedToolCall, raw_content string, finish_reason string, offered_tools []tokenizer.ChatTool, recent_history []string) ([]contracts.ParsedToolCall, string, bool) {
	mut out := []contracts.ParsedToolCall{cap: parsed.len + 1}
	mut any_repaired := false
	for tc in parsed {
		rep := hooks.repair_tool_call(tc, offered_tools, recent_history) or {
			eprintln('[server] warn=${err.msg()}')
			ToolCallRepairResult{
				name:     tc.name
				args:     tc.args.clone()
				repaired: false
			}
		}
		if rep.repaired {
			any_repaired = true
		}
		raw_id := tc.id.trim_space()
		out_id := if rep.call_id.len > 0 && (raw_id.len == 0 || raw_id.starts_with('call_chatcmpl-')) {
			rep.call_id
		} else {
			tc.id
		}
		out << contracts.ParsedToolCall{
			id:   out_id
			name: rep.name
			args: rep.args
		}
	}
	mut clean_content := raw_content
	if (finish_reason == 'length' || raw_content.contains('<tool_call>')) && raw_content.len > 0 {
		recovery := hooks.recover_truncated_tool_call(raw_content, offered_tools,
			recent_history) or {
			eprintln('[server] warn=${err.msg()}')
			ToolCallRecovery{
				tag_pos: -1
			}
		}
		if rec := recovery.call {
			out << rec
			any_repaired = true
			if recovery.tag_pos >= 0 && recovery.tag_pos <= clean_content.len {
				clean_content = clean_content[..recovery.tag_pos].trim_right(' \t\r\n')
			}
		}
	}
	return out, clean_content, any_repaired
}

// encode_tool_call_json_with_schema_hooks serializes a tool call with schema-coerced arguments.
pub fn encode_tool_call_json_with_schema_hooks(hooks ToolParserHooks, tc contracts.ParsedToolCall, idx int, call_id string, schema_json string) string {
	args_json := hooks.normalize_tool_args_json(tc.args, schema_json) or {
		eprintln('[server] warn=${err.msg()}')
		'{}'
	}
	return '{"index":${idx},"id":${jstr(call_id)},"type":"function","function":{"name":${jstr(tc.name)},"arguments":${jstr(args_json)}}}'
}

// format_streamed_tool_arg_pair_with_hooks applies schema coercion via injected
// ToolParserHooks (fail-closed if unwired) and returns `"key":<coerced_value>`.
pub fn format_streamed_tool_arg_pair_with_hooks(hooks ToolParserHooks, key string, val string, schema_json string, need_comma bool) string {
	coerced_obj := hooks.normalize_tool_args_json({
		key: val
	}, schema_json) or {
		eprintln('[server] warn=${err.msg()}')
		''
	}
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

// find_tool_schema_json returns the JSON parameters schema string for the named tool, or ''.
pub fn find_tool_schema_json(offered_tools []tokenizer.ChatTool, name string) string {
	for t in offered_tools {
		if t.function.name == name {
			return t.function.parameters
		}
	}
	return ''
}

pub fn count_trailing_backslashes(s string) int {
	mut n := 0
	for i := s.len - 1; i >= 0 && s[i] == `\\`; i-- {
		n++
	}
	return n
}

// StreamedToolArgState tracks incremental JSON argument streaming for a single tool call.
pub struct StreamedToolArgState {
pub mut:
	cur_key          string
	cur_val          string
	cur_val_sb       strings.Builder = strings.new_builder(32)
	cur_args         string
	cur_args_sb      strings.Builder = strings.new_builder(64)
	cur_is_raw       bool
	cur_has_non_ws   bool
	cur_trail_bs_odd bool
	ignore_cur       bool
	emitted_keys     int
	seen_keys        map[string]bool
}

pub fn (mut s StreamedToolArgState) reset() {
	s.cur_key = ''
	s.cur_val = ''
	s.cur_val_sb = strings.new_builder(32)
	s.cur_args = ''
	s.cur_args_sb = strings.new_builder(64)
	s.cur_is_raw = false
	s.cur_has_non_ws = false
	s.cur_trail_bs_odd = false
	s.ignore_cur = false
	s.emitted_keys = 0
	s.seen_keys = map[string]bool{}
}

fn (s &StreamedToolArgState) cur_val_str() string {
	if s.cur_val_sb.len > 0 {
		return s.cur_val_sb.after(0)
	}
	return s.cur_val
}

fn (mut s StreamedToolArgState) cur_v_clear() {
	s.cur_val = ''
	s.cur_val_sb = strings.new_builder(32)
}

fn update_streamed_arg_tracking(mut s StreamedToolArgState, chunk string) {
	if chunk.len == 0 {
		return
	}
	if !s.cur_has_non_ws {
		for i := 0; i < chunk.len; i++ {
			b := chunk[i]
			if b != ` ` && b != `\t` && b != `\r` && b != `\n` {
				s.cur_has_non_ws = true
				break
			}
		}
	}
	bs := count_trailing_backslashes(chunk)
	if bs == chunk.len {
		if (bs & 1) == 1 {
			s.cur_trail_bs_odd = !s.cur_trail_bs_odd
		}
	} else {
		s.cur_trail_bs_odd = (bs & 1) == 1
	}
}

fn streamed_arg_is_blank(s &StreamedToolArgState) bool {
	if s.cur_args_sb.len > 0 {
		return !s.cur_has_non_ws
	}
	return s.cur_args.trim_space().len == 0
}

fn streamed_arg_has_odd_trailing_bs(s &StreamedToolArgState) bool {
	if s.cur_args_sb.len > 0 {
		return s.cur_trail_bs_odd
	}
	return count_trailing_backslashes(s.cur_args) % 2 == 1
}

pub fn advance_streamed_tool_arg_with_hooks(hooks ToolParserHooks, mut s StreamedToolArgState, td &contracts.ToolCallDelta, schema string) string {
	if td.arg_key.len == 0 {
		return ''
	}
	mut sb := strings.new_builder(64)
	if td.arg_key != s.cur_key {
		if s.cur_key.len > 0 && !s.ignore_cur {
			if s.cur_is_raw {
				// Raw JSON literal was emitted unquoted; emit null if empty so JSON stays valid.
				if streamed_arg_is_blank(s) {
					sb.write_string('null')
				}
			} else if s.cur_val == '\x00STREAM' {
				sb.write_string(if streamed_arg_has_odd_trailing_bs(s) { '\\"' } else { '"' })
			} else {
				sb.write_string(format_streamed_tool_arg_pair_with_hooks(hooks, s.cur_key, s.cur_val_str(), schema, s.emitted_keys > 0))
			}
			s.seen_keys[s.cur_key] = true
			s.emitted_keys++
		}
		s.cur_key = td.arg_key
		s.cur_args = ''
		s.cur_args_sb = strings.new_builder(64)
		s.cur_has_non_ws = false
		s.cur_trail_bs_odd = false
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
			update_streamed_arg_tracking(mut s, td.arg_delta)
			if s.emitted_keys > 0 {
				sb.write_u8(`,`)
			}
			sb.write_string(jstr(td.arg_key))
			sb.write_u8(`:`)
			sb.write_string(td.arg_delta)
		} else if tool_param_needs_scalar_coercion(schema, td.arg_key) {
			s.cur_is_raw = false
			s.cur_val = ''
			s.cur_val_sb = strings.new_builder(32)
			s.cur_val_sb.write_string(td.arg_delta)
		} else {
			s.cur_is_raw = false
			s.cur_val = '\x00STREAM'
			s.cur_val_sb = strings.new_builder(32)
			esc := json_escape_inner(td.arg_delta)
			s.cur_args_sb.write_string(esc)
			update_streamed_arg_tracking(mut s, esc)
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
			update_streamed_arg_tracking(mut s, s.cur_args)
			s.cur_args = ''
		}
		s.cur_args_sb.write_string(td.arg_delta)
		update_streamed_arg_tracking(mut s, td.arg_delta)
		return td.arg_delta
	}
	if s.cur_val == '\x00STREAM' {
		esc := json_escape_inner(td.arg_delta)
		if s.cur_args_sb.len == 0 && s.cur_args.len > 0 {
			s.cur_args_sb.write_string(s.cur_args)
			update_streamed_arg_tracking(mut s, s.cur_args)
			s.cur_args = ''
		}
		s.cur_args_sb.write_string(esc)
		update_streamed_arg_tracking(mut s, esc)
		return esc
	}
	if s.cur_val_sb.len == 0 && s.cur_val.len > 0 {
		s.cur_val_sb.write_string(s.cur_val)
		s.cur_val = ''
	}
	s.cur_val_sb.write_string(td.arg_delta)
	return ''
}

pub fn closing_tool_args_fragment_with_hooks(hooks ToolParserHooks, s &StreamedToolArgState, schema string) string {
	if s.cur_key.len == 0 || s.ignore_cur {
		return '}'
	}
	if s.cur_is_raw {
		if streamed_arg_is_blank(s) {
			return 'null}'
		}
		return '}'
	}
	if s.cur_val == '\x00STREAM' {
		return if streamed_arg_has_odd_trailing_bs(s) { '\\"}' } else { '"}' }
	}
	return format_streamed_tool_arg_pair_with_hooks(hooks, s.cur_key, s.cur_val_str(), schema, s.emitted_keys > 0) + '}'
}

// with_budget_headers attaches context-budget response headers when computed.
pub fn with_budget_headers(resp http.Response, budget InfraRequestBudget) http.Response {
	if budget.max_context_tokens <= 0 {
		return resp
	}
	mut r := resp
	header_set_custom_logged(mut r.header, 'X-ESV-Max-Context-Tokens', budget.max_context_tokens.str())
	header_set_custom_logged(mut r.header, 'X-ESV-Reserved-Pages', budget.reserved_pages.str())
	return r
}

pub fn (infra_st &ServerInfraState) estimate_media_tokens(media []MediaAttachment) !int {
	if media.len == 0 {
		return 0
	}
	if infra_st.cognition_ops.estimate_image_tokens_from_url == unsafe { nil } {
		eprintln('[server] warn=estimate_image_tokens_failed reason=callback_unwired')
		return error('cognition_ops.estimate_image_tokens_from_url callback is not wired')
	}
	est_fn := infra_st.cognition_ops.estimate_image_tokens_from_url
	vcfg := infra_st.vision_cfg
	mut total := 0
	for att in media {
		if att.kind == 'video' && att.frame_urls.len > 0 {
			num_pairs := (att.frame_urls.len + 1) / 2
			first_est := est_fn(att.frame_urls[0], vcfg) or {
				eprintln('[server] warn=estimate_image_tokens_failed kind=video fallback=256')
				256
			}
			total += num_pairs * (first_est + 6)
			continue
		}
		if att.url.len == 0 {
			continue
		}
		if est := est_fn(att.url, vcfg) {
			total += est + 2
		} else {
			eprintln('[server] warn=estimate_image_tokens_failed kind=image fallback=256')
			total += 256
		}
	}
	return total
}

fn (mut infra_st ServerInfraState) encode_prompt(prompt string) []u32 {
	if infra_st.encode_prompt_fn == unsafe { nil } {
		return []u32{}
	}
	return infra_st.encode_prompt_fn(prompt)
}

pub fn (mut infra_st ServerInfraState) prepare_responses_prompt_for_req(req http.Request, m map[string]json2.Any, local_store ?map[string]StoredResponse, allow_empty_input bool) !InfraPreparedResponsesRequest {
	_ = local_store
	if infra_st.prepare_responses_prompt_fn == unsafe { nil } {
		return error('input|callback_unwired|prepare_responses_prompt callback is not wired')
	}
	return infra_st.prepare_responses_prompt_fn(req, m, allow_empty_input)!
}

fn (mut infra_st ServerInfraState) compute_budget_for_request(prompt_toks int, params &contracts.SamplerParams, enable_thinking bool, extras &RequestForwardExtras) InfraRequestBudget {
	if infra_st.compute_budget_fn == unsafe { nil } {
		return InfraRequestBudget{}
	}
	return infra_st.compute_budget_fn(prompt_toks, params, enable_thinking, extras)
}

fn (mut infra_st ServerInfraState) prepare_server_tools_and_guards(mut req_map map[string]json2.Any, call_type string, path string) {
	if infra_st.prepare_server_tools_fn != unsafe { nil } {
		infra_st.prepare_server_tools_fn(mut req_map, call_type, path)
	}
}

fn (infra_st &ServerInfraState) default_chat_template(req_tpl string) string {
	if infra_st.default_chat_template_fn != unsafe { nil } {
		return infra_st.default_chat_template_fn(req_tpl)
	}
	if req_tpl.len > 0 {
		return req_tpl
	}
	if tk := infra_st.tok {
		if tk.is_tekken() {
			return 'mistral_v15'
		}
	}
	return ''
}

fn (mut infra_st ServerInfraState) run_scheduled_request_opts(prompt string, params &contracts.SamplerParams, loop_dec contracts.LoopDecision, ban_eos bool, tools_json string, response_format_json string, extras &RequestForwardExtras) ([]contracts.StreamDelta, int, int, int, int, string, int) {
	if infra_st.run_scheduled_request_fn == unsafe { nil } {
		return []contracts.StreamDelta{}, 0, 0, 0, 0, 'callback_unwired', -1
	}
	return infra_st.run_scheduled_request_fn(prompt, params, loop_dec, ban_eos, tools_json, response_format_json, extras)
}

fn (mut infra_st ServerInfraState) next_hex_id(prefix string) !string {
	if infra_st.next_hex_id_fn == unsafe { nil } {
		return error('next_hex_id callback is not wired')
	}
	return infra_st.next_hex_id_fn(prefix)!
}

pub fn (mut infra_st ServerInfraState) encode_prompt_tokens(prompt string) []u32 {
	return infra_st.encode_prompt(prompt)
}

pub fn (mut infra_st ServerInfraState) handle_responses_input_tokens(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /v1/responses/input_tokens', 'method_not_allowed')
	}
	if infra_st.encode_prompt_fn == unsafe { nil } || infra_st.compute_budget_fn == unsafe { nil }
		|| infra_st.prepare_responses_prompt_fn == unsafe { nil } {
		return responses_err(.service_unavailable, 'Token counting callbacks are not wired', 'server_error', '', 'callback_unwired')
	}
	m := decode_json_object(req.data) or {
		return responses_err(.bad_request, 'Invalid JSON body', 'invalid_request_error', '', 'invalid_json')
	}

	prep := infra_st.prepare_responses_prompt_for_req(req, m, none, true) or {
		return responses_err_from('${err}', 'input')
	}
	toks := infra_st.encode_prompt_tokens(prep.prompt)
	media_toks := infra_st.estimate_media_tokens(prep.media) or {
		return responses_err(.service_unavailable, err.msg(), 'server_error', '', 'callback_unwired')
	}
	total_toks := toks.len + media_toks
	budget := infra_st.compute_budget_for_request(total_toks, &prep.params, prep.enable_think, &prep.fwd_extras)
	return with_budget_headers(json_resp(.ok, '{"object":"response.input_tokens","input_tokens":${total_toks}}'), budget)
}

pub fn (mut infra_st ServerInfraState) handle_anthropic_count_tokens(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /v1/messages/count_tokens', 'method_not_allowed')
	}
	mut req_map := decode_json_object(req.data) or {
		return err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	if infra_st.cfg_store == unsafe { nil } || infra_st.encode_prompt_fn == unsafe { nil }
		|| infra_st.compute_budget_fn == unsafe { nil }
		|| infra_st.prepare_server_tools_fn == unsafe { nil }
		|| infra_st.canonicalize_tools_fn == unsafe { nil }
		|| infra_st.parse_anthropic_messages_fn == unsafe { nil }
		|| infra_st.parse_anthropic_tools_fn == unsafe { nil }
		|| infra_st.parse_request_budget_extras_fn == unsafe { nil } {
		return err_resp(.service_unavailable, 'Token counting callbacks are not wired', 'callback_unwired')
	}
	infra_st.prepare_server_tools_and_guards(mut req_map, 'anthropic', '')

	cfg := infra_st.cfg_store.snapshot()
	msgs, media, _ := infra_st.parse_anthropic_messages_fn(req_map) or {
		return err_resp(.bad_request, err.msg(), 'invalid_multimodal_role')
	}
	if msgs.len == 0 {
		return err_resp(.bad_request, 'messages must be a non-empty array', 'invalid_request_error')
	}
	tools := infra_st.canonicalize_tools_fn(infra_st.parse_anthropic_tools_fn(req_map))
	fwd_extras := infra_st.parse_request_budget_extras_fn(req_map, map[int]f32{}, false, 0) or {
		return err_resp(.bad_request, err.msg(), 'invalid_request_error')
	}
	enable_think, preserve_think := resolve_endpoint_thinking_flags(req_map,
		cfg.default_enable_thinking, fwd_extras.reasoning_effort)
	tpl_effort := map_template_reasoning_effort(fwd_extras.reasoning_effort)
	prompt := tokenizer.render_chat_prompt_with_effort(msgs, tools, enable_think, preserve_think,
		infra_st.default_chat_template(''), tpl_effort)
	toks := infra_st.encode_prompt_tokens(prompt)
	media_toks := infra_st.estimate_media_tokens(media) or {
		return err_resp(.service_unavailable, err.msg(), 'callback_unwired')
	}
	total_toks := toks.len + media_toks
	params := parse_sampler_params(req_map)
	budget := infra_st.compute_budget_for_request(total_toks, &params, enable_think, &fwd_extras)
	return with_budget_headers(json_resp(.ok, '{"input_tokens":${total_toks}}'), budget)
}

pub fn format_messages_for_compaction(msgs []tokenizer.ChatMessage) string {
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

pub fn (mut infra_st ServerInfraState) handle_responses_compact(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'POST required on /v1/responses/compact', 'method_not_allowed')
	}
	m := decode_json_object(req.data) or {
		return responses_err(.bad_request, 'Invalid JSON body', 'invalid_request_error', '', 'invalid_json')
	}

	if infra_st.prepare_responses_prompt_fn == unsafe { nil }
		|| infra_st.run_scheduled_request_fn == unsafe { nil }
		|| infra_st.encode_prompt_fn == unsafe { nil }
		|| infra_st.compute_budget_fn == unsafe { nil }
		|| infra_st.next_hex_id_fn == unsafe { nil } {
		return responses_err(.service_unavailable, 'Compaction callbacks are not wired', 'server_error', '', 'callback_unwired')
	}
	prep := infra_st.prepare_responses_prompt_for_req(req, m, none, true) or {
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
	compact_prompt := tokenizer.render_chat_prompt(compact_msgs, []tokenizer.ChatTool{}, false, false, infra_st.default_chat_template(''))
	params := contracts.normalize_sampler_params(contracts.SamplerParams{
		temperature: 0.0
		top_p:       1.0
		max_tokens:  1024
	})
	loop_dec := contracts.LoopDecision{
		enable_thinking: false
		passes:          1
	}
	compact_req_id := resolve_request_id(infra_st.req_id_state, req)
	deltas, prompt_toks, comp_toks, _, _, finish_reason, esv_step := infra_st.run_scheduled_request_opts(compact_prompt,
		&params, loop_dec, false, '', '', &RequestForwardExtras{
			request_id: compact_req_id
		})
	if finish_reason == 'callback_unwired' {
		return responses_err(.service_unavailable, 'Scheduler callback is not wired', 'server_error', '', 'callback_unwired')
	}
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

	if infra_st.effective_compaction_secret_fn == unsafe { nil } {
		return responses_err(.service_unavailable, 'Compaction secret callback is not wired', 'server_error', '', 'callback_unwired')
	}
	comp_secret := infra_st.effective_compaction_secret_fn()
	if comp_secret.len < 32 {
		return responses_err(.service_unavailable, 'Compaction secret unavailable', 'server_error', '', 'compaction_secret_unavailable')
	}
	encrypted := sign_compaction_summary(comp_secret, summary)
	resp_id := infra_st.next_hex_id('resp') or {
		return responses_err(.internal_server_error, 'ID generation failed', 'server_error', '', 'id_generation_failed')
	}
	cmp_id := infra_st.next_hex_id('cmp') or {
		return responses_err(.internal_server_error, 'ID generation failed', 'server_error', '', 'id_generation_failed')
	}
	created := time.now().unix()
	out_toks := if comp_toks > 0 { comp_toks } else { infra_st.encode_prompt_tokens(summary).len }
	tot_toks := prompt_toks + out_toks
	cmp_item := '{"id":${jstr(cmp_id)},"type":"compaction","encrypted_content":${jstr(encrypted)}}'
	body := '{"id":${jstr(resp_id)},"object":"response.compaction","created_at":${created},"output":[${cmp_item}],"usage":{"input_tokens":${prompt_toks},"output_tokens":${out_toks},"total_tokens":${tot_toks}}}'
	budget := infra_st.compute_budget_for_request(prompt_toks, &params, false, &RequestForwardExtras{
		request_id: compact_req_id
	})
	return with_budget_headers(wire.with_step_header(json_resp(.ok, body), esv_step), budget)
}
