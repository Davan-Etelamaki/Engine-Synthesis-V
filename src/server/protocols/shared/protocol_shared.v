// Shared pure protocol translation, validation, truncation, and thinking-flag
// helpers breaking mutual imports between server.protocols.openai and
// server.protocols.anthropic. Imports only lower layers (wire, infra, contracts).
module shared

import contracts
import json2
import server.infra
import server.wire
import strings
import tokenizer

// extract_recent_tool_history collects non-empty assistant tool-call names in order.
pub fn extract_recent_tool_history(msgs []tokenizer.ChatMessage) []string {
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

// response_format_requires_json_schema reports (requires_schema, malformed_json_format).
pub fn response_format_requires_json_schema(rf_json string) (bool, bool) {
	trimmed := rf_json.trim_space()
	if trimmed.len == 0 {
		return false, false
	}
	rf_map := wire.decode_json_object(trimmed) or {
		eprintln('[engine-synthesis] warn=response_format_decode_failed err=${err}')
		return true, true
	}
	rf_type := (rf_map['type'] or { json2.Any('') }).str().to_lower()
	if rf_type == 'json_schema' || 'json_schema' in rf_map || 'properties' in rf_map {
		return true, false
	}
	return false, false
}

// validate_structured_json_schema_response_with_hooks validates output_text against
// the JSON schema extracted from rf_json using the injected grammar check and regex hook.
pub fn validate_structured_json_schema_response_with_hooks(hooks contracts.CognitionProtocolHooks, schema_check_fn fn (string, string, []string) bool, rf_json string, output_text string, vocab_strs []string) bool {
	if schema_check_fn == unsafe { nil } {
		return false
	}
	rf_map := wire.decode_json_object(rf_json) or {
		eprintln('[engine-synthesis] warn=json_schema_rf_decode_failed err=${err}')
		return false
	}
	mut schema_json := ''
	if js_any := rf_map['json_schema'] {
		if js_any !is map[string]json2.Any {
			return false
		}
		js_map := js_any.as_map()
		s_any := js_map['schema'] or { return false }
		schema_json = s_any.json_str()
	} else if s_any := rf_map['schema'] {
		if s_any !is map[string]json2.Any {
			return false
		}
		schema_json = s_any.json_str()
	} else if 'properties' in rf_map {
		schema_json = rf_json
	}
	if schema_json.trim_space().len == 0 {
		return false
	}
	trimmed := output_text.trim_space()
	if !schema_check_fn(schema_json, trimmed, vocab_strs) {
		return false
	}
	if schema_map := wire.decode_json_object(schema_json) {
		if props_any := schema_map['properties'] {
			if props_any is map[string]json2.Any {
				if out_map := wire.decode_json_object(trimmed) {
					for pname, pspec_any in props_any.as_map() {
						if pspec_any !is map[string]json2.Any {
							continue
						}
						pmap := pspec_any.as_map()
						pat_any := pmap['pattern'] or { continue }
						pat_str := pat_any.str()
						if pat_str.len == 0 {
							continue
						}
						val_any := out_map[pname] or { continue }
						if val_any !is string {
							return false
						}
						if hooks.regex_matches_pattern == unsafe { nil } {
							eprintln('[engine-synthesis] warn=json_schema_pattern_hook_unwired reason=callback_unwired field=${pname}')
							return false
						}
						matched := hooks.regex_matches_pattern(pat_str, val_any.str()) or {
							eprintln('[engine-synthesis] warn=json_schema_pattern_compile_failed field=${pname} err=${err}')
							return false
						}
						if !matched {
							return false
						}
					}
				}
			}
		}
	}
	return true
}

// with_grammar_src clones RequestForwardExtras with grammar_src replaced.
pub fn with_grammar_src(base &infra.RequestForwardExtras, grammar_src string) infra.RequestForwardExtras {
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

// anthropic_tools_to_template_json serializes ChatTool definitions to OpenAI function JSON.
pub fn anthropic_tools_to_template_json(tools []tokenizer.ChatTool) string {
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
		items << '{"type":"function","function":{"name":${wire.jstr(t.function.name)},"description":${wire.jstr(t.function.description)},"parameters":${params}}}'
	}
	return '[${items.join(',')}]'
}

pub fn utf8_floor_boundary(s string, idx int) int {
	if idx <= 0 {
		return 0
	}
	if idx >= s.len {
		return s.len
	}
	mut i := idx
	for i > 0 && (s[i] & 0xC0) == 0x80 {
		i--
	}
	return i
}

pub fn utf8_ceil_boundary(s string, idx int) int {
	if idx <= 0 {
		return 0
	}
	if idx >= s.len {
		return s.len
	}
	mut i := idx
	for i < s.len && (s[i] & 0xC0) == 0x80 {
		i++
	}
	return i
}

// prune_oversized_tool_outputs_for_budget implements `truncation: "auto"` head+tail
// pruning on oversized `tool` messages when the rendered prompt exceeds `max_seq_len`.
pub fn prune_oversized_tool_outputs_for_budget(msgs []tokenizer.ChatMessage, max_seq_len int, encode_fn fn (string) []u32) ([]tokenizer.ChatMessage, bool) {
	if max_seq_len <= 0 || msgs.len == 0 {
		return msgs, false
	}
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
		if total_toks <= max_seq_len || biggest_idx < 0 {
			break
		}
		orig := out[biggest_idx].content
		target := if orig.len / 2 < 256 { 256 } else { orig.len / 2 }
		head_end := utf8_floor_boundary(orig, target / 2)
		tail_start := utf8_ceil_boundary(orig, orig.len - target / 2)
		if head_end >= tail_start {
			break
		}
		out[biggest_idx] = tokenizer.ChatMessage{
			...out[biggest_idx]
			content: '${orig[..head_end]}\n...[truncated ${tail_start - head_end} bytes]...\n${orig[tail_start..]}'
		}
		changed = true
	}
	return out, changed
}

// apply_auto_truncation_if_needed prunes oversized tool messages when truncation="auto".
pub fn apply_auto_truncation_if_needed(encode_fn fn (string) []u32, req_map map[string]json2.Any, max_seq_len int, mut msgs []tokenizer.ChatMessage, tools []tokenizer.ChatTool, enable_think bool, preserve_think bool, custom_tpl string, prompt string) !string {
	trunc_mode := if tv := req_map['truncation'] {
		if tv is json2.Null { '' } else { tv.str().trim_space().to_lower() }
	} else {
		''
	}
	if trunc_mode == 'auto' && max_seq_len > 0 && encode_fn != unsafe { nil }
		&& encode_fn(prompt).len > max_seq_len {
		pruned_msgs, pruned_ok := prune_oversized_tool_outputs_for_budget(msgs, max_seq_len, fn [encode_fn] (s string) []u32 {
			return encode_fn(s)
		})
		if pruned_ok {
			msgs = pruned_msgs.clone()
			effort := infra.parse_reasoning_effort_opt(req_map)
			tpl_effort := map_template_reasoning_effort(effort)
			return tokenizer.render_chat_prompt_with_effort(msgs, tools, enable_think,
				preserve_think, custom_tpl, tpl_effort)
		}
	}
	return prompt
}

fn tail_eq_ascii_ci(buf []u8, tag string) bool {
	if buf.len < tag.len {
		return false
	}
	base := buf.len - tag.len
	for i := 0; i < tag.len; i++ {
		mut c := buf[base + i]
		if c >= `A` && c <= `Z` {
			c += 32
		}
		if c != tag[i] {
			return false
		}
	}
	return true
}

// strip_tool_call_delimiters removes <tool_call> and </tool_call> delimiters
// (ASCII case-insensitive) in a single O(N) pass using an output byte stack,
// defeating arbitrary nesting without quadratic fixpoint rescanning.
pub fn strip_tool_call_delimiters(text string) string {
	if text.len == 0 || !text.contains('<') {
		return text
	}
	open_tag := '<tool_call>'
	close_tag := '</tool_call>'
	mut out := []u8{cap: text.len}
	for b in text.bytes() {
		out << b
		if b == `>` {
			if tail_eq_ascii_ci(out, open_tag) {
				out.trim(out.len - open_tag.len)
			} else if tail_eq_ascii_ci(out, close_tag) {
				out.trim(out.len - close_tag.len)
			}
		}
	}
	return out.bytestr()
}

// apply_nonstream_wire_dialect translates non-Qwen wire dialects into content, reasoning, and tool calls.
pub fn apply_nonstream_wire_dialect(hooks contracts.CognitionProtocolHooks, req_map map[string]json2.Any, content string, reasoning string, no_existing_tcs bool, tool_choice_none bool, parallel_tool_calls bool) !(string, string, []contracts.ParsedToolCall) {
	mut out_tcs := []contracts.ParsedToolCall{}
	if !no_existing_tcs || content.len == 0 {
		out_c := if tool_choice_none { strip_tool_call_delimiters(content) } else { content }
		return out_c, reasoning, out_tcs
	}
	if hooks.parse_wire_dialect == unsafe { nil }
		|| hooks.detect_wire_dialect == unsafe { nil }
		|| hooks.parse_with_wire_dialect == unsafe { nil } {
		return error('cognition_ops wire dialect callbacks are not wired')
	}
	wd_str := if wd := req_map['wire_dialect'] {
		if wd is json2.Null { '' } else { wd.str() }
	} else {
		''
	}
	wd := hooks.parse_wire_dialect(wd_str)
	det := if wd == .auto_detect { hooks.detect_wire_dialect(content) } else { wd }
	if det == .qwen || det == .auto_detect {
		out_c := if tool_choice_none { strip_tool_call_delimiters(content) } else { content }
		return out_c, reasoning, out_tcs
	}
	tr_deltas, _ := hooks.parse_with_wire_dialect(content, det, !tool_choice_none)
	mut tr_c := strings.new_builder(content.len)
	mut tr_r := strings.new_builder(64)
	for td in tr_deltas {
		if td.content.len > 0 {
			tr_c.write_string(td.content)
		}
		if td.reasoning.len > 0 {
			tr_r.write_string(td.reasoning)
		}
		if tc := td.tool_call {
			if tool_choice_none || (!parallel_tool_calls && out_tcs.len >= 1) {
				continue
			}
			out_tcs << tc
		}
	}
	new_r := if tr_r.len > 0 {
		if reasoning.len > 0 { reasoning + tr_r.str() } else { tr_r.str() }
	} else {
		reasoning
	}
	final_c := if tool_choice_none { strip_tool_call_delimiters(tr_c.str()) } else { tr_c.str() }
	return final_c, new_r, out_tcs
}

// map_template_reasoning_effort delegates to the canonical infra helper.
pub fn map_template_reasoning_effort(effort string) string {
	return infra.map_template_reasoning_effort(effort)
}

// resolve_endpoint_thinking_flags delegates to the canonical infra helper.
pub fn resolve_endpoint_thinking_flags(req_map map[string]json2.Any, default_mode string, reasoning_effort string) (bool, bool) {
	return infra.resolve_endpoint_thinking_flags(req_map, default_mode, reasoning_effort)
}
