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
		prompt_has_cjk:         base.prompt_has_cjk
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

struct ToolBlockSpec {
	open  string
	close string
}

const tool_block_specs = [
	ToolBlockSpec{'<tool_call>', '</tool_call>'},
	ToolBlockSpec{'<toolcall>', '</toolcall>'},
	ToolBlockSpec{'<tool_calls>', '</tool_calls>'},
	ToolBlockSpec{'<function_call>', '</function_call>'},
	ToolBlockSpec{'<function_calls>', '</function_calls>'},
	ToolBlockSpec{'<mimo_call>', '</mimo_call>'},
	ToolBlockSpec{'<|tool_call|>', '<|/tool_call|>'},
	ToolBlockSpec{'<|call|>', '<|/call|>'},
	ToolBlockSpec{'<|tool_call>', '<tool_call|>'},
	ToolBlockSpec{'<｜dsml｜function_calls>', '</｜dsml｜function_calls>'},
	ToolBlockSpec{'<｜dsml｜invoke ', '</｜dsml｜invoke>'},
	ToolBlockSpec{'<｜dsml｜invoke>', '</｜dsml｜invoke>'},
	ToolBlockSpec{'[available_tools]', '[/available_tools]'},
]

const special_pipe_tokens = [
	'<|im_start|>',
	'<|im_end|>',
	'<|endoftext|>',
	'<|end|>',
	'<|eot_id|>',
	'<|start_header_id|>',
	'<|end_header_id|>',
	'<|begin_of_text|>',
	'<|end_of_text|>',
	'<|channel|>',
	'<|message|>',
	'<|constrain|>',
	'<|return|>',
	'<|start|>',
	'<|thought|>',
	'<|/thought|>',
	'<|think|>',
	'<|/think|>',
	'<|python_tag|>',
	'<|image_pad|>',
	'<|audio_pad|>',
	'<|video_pad|>',
	'<|vision_start|>',
	'<|vision_end|>',
	'<|"|>',
]

const tool_call_marker = '[tool_calls]'
const tool_args_marker = '[args]'
const tool_call_id_marker = '[call_id]'
const max_tool_block_depth = 128
const max_tool_block_buf = 4096
const max_tc_header_bytes = 256
const max_pending_lps = 128

enum TcStripMode {
	none
	after_tool_calls
	after_tc_lbracket
	in_tc_name
	in_tc_name_lbracket
	in_tc_call_id
	after_args
	in_json
}

fn is_ascii_ws(b u8) bool {
	return b == ` ` || b == `\t` || b == `\r` || b == `\n`
}

fn is_tc_name_char(b u8) bool {
	return (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`)
		|| b == `_` || b == `.` || b == `-` || b == `/` || b == `:`
}

fn ascii_lower_byte(b u8) u8 {
	return if b >= `A` && b <= `Z` { b + 32 } else { b }
}

fn tail_eq_ascii_ci(buf []u8, tag string) bool {
	if buf.len < tag.len {
		return false
	}
	base := buf.len - tag.len
	for i := 0; i < tag.len; i++ {
		if ascii_lower_byte(buf[base + i]) != tag[i] {
			return false
		}
	}
	return true
}

fn buf_is_prefix_ci(buf []u8, tag string) bool {
	if buf.len == 0 || buf.len >= tag.len {
		return false
	}
	for i := 0; i < buf.len; i++ {
		if ascii_lower_byte(buf[i]) != tag[i] {
			return false
		}
	}
	return true
}

fn tail_eq_prefix_ci(buf []u8, prefix_len int, tag string) bool {
	if prefix_len <= 0 || prefix_len >= tag.len || buf.len < prefix_len {
		return false
	}
	base := buf.len - prefix_len
	for i := 0; i < prefix_len; i++ {
		if ascii_lower_byte(buf[base + i]) != tag[i] {
			return false
		}
	}
	return true
}

fn match_special_pipe_token_len(buf []u8) int {
	for tok in special_pipe_tokens {
		if tail_eq_ascii_ci(buf, tok) {
			return tok.len
		}
	}
	return 0
}

fn match_open_block_spec(buf []u8) ?ToolBlockSpec {
	for spec in tool_block_specs {
		if tail_eq_ascii_ci(buf, spec.open) {
			return spec
		}
	}
	return none
}

fn match_close_block_tag_len(buf []u8) int {
	for spec in tool_block_specs {
		if tail_eq_ascii_ci(buf, spec.close) {
			return spec.close.len
		}
	}
	return 0
}

fn match_strict_open_prefix_len(buf []u8, open_tag string) int {
	max_p := if open_tag.len - 1 < buf.len { open_tag.len - 1 } else { buf.len }
	for plen := max_p; plen >= 1; plen-- {
		if tail_eq_prefix_ci(buf, plen, open_tag) {
			return plen
		}
	}
	return 0
}

fn update_best_prefix(buf []u8, tag string, cur_best int) int {
	hi := if tag.len - 1 < buf.len { tag.len - 1 } else { buf.len }
	for plen := hi; plen >= 1; plen-- {
		if tail_eq_prefix_ci(buf, plen, tag) && buf.len - plen < cur_best {
			return buf.len - plen
		}
	}
	return cur_best
}

fn pending_tag_prefix_start(buf []u8) int {
	if buf.len == 0 {
		return 0
	}
	mut best := buf.len
	for {
		mut next_best := best
		prefix := buf[..best]
		for spec in tool_block_specs {
			next_best = update_best_prefix(prefix, spec.open, next_best)
			next_best = update_best_prefix(prefix, spec.close, next_best)
		}
		for tok in special_pipe_tokens {
			next_best = update_best_prefix(prefix, tok, next_best)
		}
		next_best = update_best_prefix(prefix, tool_call_marker, next_best)
		next_best = update_best_prefix(prefix, tool_args_marker, next_best)
		next_best = update_best_prefix(prefix, tool_call_id_marker, next_best)
		if next_best == best || buf.len - next_best >= max_tool_block_buf {
			if buf.len - next_best < max_tool_block_buf {
				best = next_best
			}
			break
		}
		best = next_best
	}
	return best
}

fn pop_out_tail(mut out []u8, mut out_pos []int, mut kept []bool, count int, has_lps bool) {
	if count <= 0 || count > out.len {
		return
	}
	new_len := out.len - count
	if has_lps {
		for j := new_len; j < out_pos.len; j++ {
			if out_pos[j] >= 0 && out_pos[j] < kept.len {
				kept[out_pos[j]] = false
			}
		}
		out_pos.trim(new_len)
	}
	out.trim(new_len)
}

fn emit_literal_bytes(mut out []u8, mut out_pos []int, bytes []u8) {
	for b in bytes {
		out << b
		out_pos << -1
	}
}

// ToolCallTagStripper removes full tool-call blocks (including interior JSON/XML
// payloads, DSML/pipe/call/Tekken v15 formats, and nested smuggled tags) plus
// allowlisted special tokens in O(N) time and bounded memory, keeping exact
// byte-level logprob alignment and failing closed on desync or depth overflow.
@[heap]
pub struct ToolCallTagStripper {
mut:
	pending        string
	pending_lps    []infra.TokenLogprob
	pending_lens   []int
	blocks         []string
	b_buf          []u8
	block_seen_nw  bool
	in_json        bool
	tc_mode        TcStripMode
	tc_hdr         []u8
	tc_br          []u8
	tc_ws_seen     bool
	tc_name_ws     bool
	tc_saw_call_id bool
	json_depth     int
	json_str       bool
	json_esc       bool
	depth_overflow bool
	ever_dropped   bool
	lp_desynced    bool
}

fn (mut s ToolCallTagStripper) reset_json_state() {
	s.block_seen_nw = false
	s.in_json = false
	s.json_depth = 0
	s.json_str = false
	s.json_esc = false
}

fn (mut s ToolCallTagStripper) reset_tc_state() {
	s.tc_mode = .none
	s.tc_hdr.clear()
	s.tc_br.clear()
	s.tc_ws_seen = false
	s.tc_name_ws = false
	s.tc_saw_call_id = false
}

fn (mut s ToolCallTagStripper) step_json_byte(b u8) bool {
	if s.json_str {
		if s.json_esc {
			s.json_esc = false
		} else if b == `\\` {
			s.json_esc = true
		} else if b == `"` {
			s.json_str = false
		}
		return false
	}
	if b == `"` {
		s.json_str = true
	} else if b == `{` || b == `[` {
		s.json_depth++
	} else if b == `}` || b == `]` {
		s.json_depth--
		if s.json_depth <= 0 {
			s.json_depth = 0
			return true
		}
	}
	return false
}

fn (mut s ToolCallTagStripper) enter_json_from_buf(buf []u8, mut out []u8, mut out_pos []int, has_lps bool) {
	s.reset_json_state()
	mut started := false
	mut idx := 0
	for idx < buf.len {
		b := buf[idx]
		if !started {
			if b == `{` || b == `[` {
				started = true
				s.json_depth = 1
			}
			idx++
			continue
		}
		if s.step_json_byte(b) {
			idx++
			break
		}
		idx++
	}
	if started && s.json_depth == 0 {
		s.reset_tc_state()
		if idx < buf.len {
			if has_lps {
				emit_literal_bytes(mut out, mut out_pos, buf[idx..])
				s.lp_desynced = true
			} else {
				out << buf[idx..]
			}
		}
		return
	}
	s.tc_mode = .in_json
	s.tc_hdr.clear()
	s.tc_br.clear()
}

pub fn (mut s ToolCallTagStripper) feed_text(chunk string) string {
	txt, _ := s.feed_with_lps(chunk, []infra.TokenLogprob{}, []int{})
	return txt
}

pub fn (mut s ToolCallTagStripper) flush_text() string {
	txt, _ := s.flush_with_lps()
	return txt
}

fn (mut s ToolCallTagStripper) push_tc_tail(b u8) {
	if s.tc_hdr.len >= max_tc_header_bytes {
		drop_n := s.tc_hdr.len - max_tc_header_bytes / 2
		s.tc_hdr = s.tc_hdr[drop_n..].clone()
	}
	s.tc_hdr << b
}

pub fn (mut s ToolCallTagStripper) feed_with_lps(chunk string, new_lps []infra.TokenLogprob, new_lens []int) (string, []infra.TokenLogprob) {
	if chunk.len == 0 {
		return '', []infra.TokenLogprob{}
	}
	if s.depth_overflow {
		s.ever_dropped = true
		s.lp_desynced = true
		s.pending = ''
		s.pending_lps.clear()
		s.pending_lens.clear()
		return '', []infra.TokenLogprob{}
	}
	combined := if s.pending.len > 0 { s.pending + chunk } else { chunk }
	has_lps := s.pending_lps.len > 0 || new_lps.len > 0
	mut all_lps := s.pending_lps.clone()
	mut all_lens := s.pending_lens.clone()
	if has_lps {
		all_lps << new_lps
		all_lens << new_lens
	}
	s.pending = ''
	s.pending_lps.clear()
	s.pending_lens.clear()
	mut kept := if has_lps { []bool{len: combined.len} } else { []bool{} }
	mut out := []u8{cap: combined.len}
	mut out_pos := if has_lps { []int{cap: combined.len} } else { []int{} }
	mut pend_start := combined.len
	mut chunk_dropped := false
	mut i := 0
	for i < combined.len {
		if s.depth_overflow {
			chunk_dropped = true
			s.ever_dropped = true
			s.lp_desynced = true
			out.clear()
			out_pos.clear()
			break
		}
		if s.tc_mode == .in_json {
			chunk_dropped = true
			s.ever_dropped = true
			if s.step_json_byte(combined[i]) {
				s.reset_tc_state()
				s.reset_json_state()
			}
			i++
			continue
		}
		if s.tc_mode == .after_tool_calls {
			chunk_dropped = true
			s.ever_dropped = true
			b := combined[i]
			if is_ascii_ws(b) {
				s.tc_ws_seen = true
				i++
				continue
			}
			if b == `{` {
				s.tc_mode = .in_json
				s.json_depth = 1
				s.json_str = false
				s.json_esc = false
				i++
				continue
			}
			if b == `[` {
				s.tc_mode = .after_tc_lbracket
				s.tc_hdr = [b]
				i++
				continue
			}
			if is_tc_name_char(b) {
				s.tc_mode = .in_tc_name
				s.tc_hdr = [b]
				s.tc_name_ws = false
				s.tc_saw_call_id = false
				i++
				continue
			}
			if s.tc_ws_seen {
				out << ` `
				if has_lps {
					out_pos << -1
					s.lp_desynced = true
				}
			}
			s.reset_tc_state()
			continue
		}
		if s.tc_mode == .after_tc_lbracket {
			chunk_dropped = true
			s.ever_dropped = true
			b := combined[i]
			s.tc_hdr << b
			if tail_eq_ascii_ci(s.tc_hdr, tool_call_id_marker) {
				s.tc_mode = .in_tc_call_id
				s.tc_hdr.clear()
				s.tc_saw_call_id = true
			} else if tail_eq_ascii_ci(s.tc_hdr, tool_args_marker) {
				s.tc_mode = .after_args
				s.tc_hdr.clear()
				s.tc_ws_seen = false
			} else if tail_eq_ascii_ci(s.tc_hdr, tool_call_marker) {
				s.tc_mode = .after_tool_calls
				s.tc_hdr.clear()
				s.tc_ws_seen = false
			} else if !buf_is_prefix_ci(s.tc_hdr, tool_call_id_marker)
				&& !buf_is_prefix_ci(s.tc_hdr, tool_args_marker)
				&& !buf_is_prefix_ci(s.tc_hdr, tool_call_marker) {
				s.enter_json_from_buf(s.tc_hdr.clone(), mut out, mut out_pos, has_lps)
			}
			i++
			continue
		}
		if s.tc_mode == .in_tc_name {
			chunk_dropped = true
			s.ever_dropped = true
			b := combined[i]
			if b == `{` {
				s.tc_mode = .in_json
				s.tc_hdr.clear()
				s.json_depth = 1
				s.json_str = false
				s.json_esc = false
				i++
				continue
			}
			if b == `[` {
				s.tc_mode = .in_tc_name_lbracket
				s.tc_br = [b]
				i++
				continue
			}
			if is_ascii_ws(b) {
				s.tc_name_ws = true
				i++
				continue
			}
			if s.tc_name_ws {
				if s.tc_ws_seen && !s.tc_saw_call_id {
					out << ` `
					if has_lps {
						out_pos << -1
						emit_literal_bytes(mut out, mut out_pos, s.tc_hdr)
						out << ` `
						out_pos << -1
						s.lp_desynced = true
					} else {
						out << s.tc_hdr
						out << ` `
					}
					s.reset_tc_state()
					continue
				}
				s.tc_mode = .in_tc_call_id
				s.tc_hdr.clear()
				continue
			}
			if is_tc_name_char(b) {
				if s.tc_hdr.len >= max_tc_header_bytes {
					s.tc_mode = .in_tc_call_id
					s.tc_hdr.clear()
				} else {
					s.tc_hdr << b
				}
				i++
				continue
			}
			if s.tc_ws_seen && !s.tc_saw_call_id {
				out << ` `
				if has_lps {
					out_pos << -1
					emit_literal_bytes(mut out, mut out_pos, s.tc_hdr)
					s.lp_desynced = true
				} else {
					out << s.tc_hdr
				}
				s.reset_tc_state()
				continue
			}
			s.tc_mode = .in_tc_call_id
			s.tc_hdr.clear()
			i++
			continue
		}
		if s.tc_mode == .in_tc_name_lbracket {
			chunk_dropped = true
			s.ever_dropped = true
			b := combined[i]
			s.tc_br << b
			if tail_eq_ascii_ci(s.tc_br, tool_call_id_marker) {
				s.tc_mode = .in_tc_call_id
				s.tc_hdr.clear()
				s.tc_br.clear()
				s.tc_saw_call_id = true
			} else if tail_eq_ascii_ci(s.tc_br, tool_args_marker) {
				s.tc_mode = .after_args
				s.tc_hdr.clear()
				s.tc_br.clear()
				s.tc_ws_seen = false
			} else if tail_eq_ascii_ci(s.tc_br, tool_call_marker) {
				s.tc_mode = .after_tool_calls
				s.tc_hdr.clear()
				s.tc_br.clear()
				s.tc_ws_seen = false
			} else if !buf_is_prefix_ci(s.tc_br, tool_call_id_marker)
				&& !buf_is_prefix_ci(s.tc_br, tool_args_marker)
				&& !buf_is_prefix_ci(s.tc_br, tool_call_marker) {
				s.enter_json_from_buf(s.tc_br.clone(), mut out, mut out_pos, has_lps)
			}
			i++
			continue
		}
		if s.tc_mode == .in_tc_call_id {
			chunk_dropped = true
			s.ever_dropped = true
			b := combined[i]
			if b == `{` {
				s.tc_mode = .in_json
				s.tc_hdr.clear()
				s.json_depth = 1
				s.json_str = false
				s.json_esc = false
				i++
				continue
			}
			s.push_tc_tail(b)
			if tail_eq_ascii_ci(s.tc_hdr, tool_args_marker) {
				s.tc_mode = .after_args
				s.tc_hdr.clear()
				s.tc_ws_seen = false
			} else if tail_eq_ascii_ci(s.tc_hdr, tool_call_marker) {
				s.tc_mode = .after_tool_calls
				s.tc_hdr.clear()
				s.tc_ws_seen = false
			}
			i++
			continue
		}
		if s.tc_mode == .after_args {
			chunk_dropped = true
			s.ever_dropped = true
			b := combined[i]
			if is_ascii_ws(b) {
				s.tc_ws_seen = true
				i++
				continue
			}
			if b == `{` || b == `[` {
				s.tc_mode = .in_json
				s.tc_hdr.clear()
				s.json_depth = 1
				s.json_str = false
				s.json_esc = false
				i++
				continue
			}
			if s.tc_ws_seen {
				out << ` `
				if has_lps {
					out_pos << -1
					s.lp_desynced = true
				}
			}
			s.reset_tc_state()
			continue
		}
		if s.blocks.len > 0 {
			chunk_dropped = true
			s.ever_dropped = true
			b := combined[i]
			if !s.block_seen_nw {
				if !is_ascii_ws(b) {
					s.block_seen_nw = true
					if b == `{` || b == `[` {
						s.in_json = true
						s.json_depth = 1
						s.json_str = false
						s.json_esc = false
					}
				}
			} else if s.in_json {
				if s.step_json_byte(b) {
					s.in_json = false
					s.block_seen_nw = false
				}
			}
			if s.b_buf.len >= max_tool_block_buf {
				drop_n := s.b_buf.len - max_tool_block_buf / 2
				s.b_buf = s.b_buf[drop_n..].clone()
			}
			s.b_buf << b
			if !(s.in_json && s.json_str) && (b == `>` || b == `]` || b == ` `) {
				expected_close := s.blocks[s.blocks.len - 1]
				if tail_eq_ascii_ci(s.b_buf, expected_close) {
					s.b_buf.trim(s.b_buf.len - expected_close.len)
					s.blocks.pop()
					if s.blocks.len == 0 {
						s.b_buf.clear()
						s.reset_json_state()
					}
				} else if open_spec := match_open_block_spec(s.b_buf) {
					s.b_buf.trim(s.b_buf.len - open_spec.open.len)
					if s.blocks.len >= max_tool_block_depth {
						s.depth_overflow = true
						s.b_buf.clear()
						s.reset_json_state()
					} else {
						s.blocks << open_spec.close
						s.reset_json_state()
					}
				}
			}
			i++
			continue
		}
		b := combined[i]
		out << b
		if has_lps {
			out_pos << i
			kept[i] = true
		}
		if b == `>` || b == `]` || b == ` ` {
			close_len := match_close_block_tag_len(out)
			if close_len > 0 {
				chunk_dropped = true
				s.ever_dropped = true
				pop_out_tail(mut out, mut out_pos, mut kept, close_len, has_lps)
			} else if open_spec := match_open_block_spec(out) {
				chunk_dropped = true
				s.ever_dropped = true
				pop_out_tail(mut out, mut out_pos, mut kept, open_spec.open.len, has_lps)
				s.blocks << open_spec.close
				s.b_buf.clear()
				s.reset_json_state()
				mut cut := out.len
				for cut > 0 {
					plen := match_strict_open_prefix_len(out[..cut], open_spec.open)
					if plen == 0 {
						break
					}
					cut -= plen
				}
				prefix_total := out.len - cut
				if prefix_total > 0 {
					if prefix_total > max_tool_block_buf {
						s.depth_overflow = true
						s.b_buf.clear()
						out.clear()
						out_pos.clear()
					} else {
						for k := cut; k < out.len; k++ {
							s.b_buf << out[k]
						}
						pop_out_tail(mut out, mut out_pos, mut kept, prefix_total, has_lps)
					}
				}
			} else if b == `>` {
				sp_len := match_special_pipe_token_len(out)
				if sp_len > 0 {
					chunk_dropped = true
					s.ever_dropped = true
					pop_out_tail(mut out, mut out_pos, mut kept, sp_len, has_lps)
				}
			} else if tail_eq_ascii_ci(out, tool_call_marker) {
				chunk_dropped = true
				s.ever_dropped = true
				pop_out_tail(mut out, mut out_pos, mut kept, tool_call_marker.len, has_lps)
				s.tc_mode = .after_tool_calls
				s.tc_hdr.clear()
				s.tc_ws_seen = false
			} else if tail_eq_ascii_ci(out, tool_args_marker) {
				chunk_dropped = true
				s.ever_dropped = true
				pop_out_tail(mut out, mut out_pos, mut kept, tool_args_marker.len, has_lps)
				s.tc_mode = .after_args
				s.tc_hdr.clear()
				s.tc_ws_seen = false
			} else if tail_eq_ascii_ci(out, tool_call_id_marker) {
				chunk_dropped = true
				s.ever_dropped = true
				pop_out_tail(mut out, mut out_pos, mut kept, tool_call_id_marker.len, has_lps)
			}
		}
		i++
	}
	if s.depth_overflow {
		return '', []infra.TokenLogprob{}
	}
	if s.blocks.len == 0 && s.tc_mode == .none && out.len > 0 {
		p_off := pending_tag_prefix_start(out)
		if p_off < out.len {
			s.pending = out[p_off..].bytestr()
			pend_start = if has_lps && out_pos[p_off] >= 0 {
				out_pos[p_off]
			} else {
				combined.len - (out.len - p_off)
			}
			pop_out_tail(mut out, mut out_pos, mut kept, out.len - p_off, has_lps)
		}
	}
	emit_txt := out.bytestr()
	if !has_lps {
		return emit_txt, []infra.TokenLogprob{}
	}
	if s.lp_desynced {
		return emit_txt, []infra.TokenLogprob{}
	}
	mut total_len := 0
	for tl in all_lens {
		total_len += tl
	}
	if total_len != combined.len {
		// Never accumulate unbounded pending_lps (O(N^2)) and never leak unstripped lps.
		if chunk_dropped || s.blocks.len > 0 || s.tc_mode != .none || s.ever_dropped {
			s.lp_desynced = true
			return emit_txt, []infra.TokenLogprob{}
		}
		if pend_start < combined.len {
			s.lp_desynced = true
			return emit_txt, []infra.TokenLogprob{}
		}
		return emit_txt, if emit_txt.len > 0 { all_lps } else { []infra.TokenLogprob{} }
	}
	mut emit_lps := []infra.TokenLogprob{cap: all_lps.len}
	mut pos := 0
	for idx, lp in all_lps {
		tl := all_lens[idx]
		end_pos := pos + tl
		if pend_start < combined.len && end_pos > pend_start {
			if s.pending_lps.len >= max_pending_lps {
				s.pending_lps.clear()
				s.pending_lens.clear()
				s.lp_desynced = true
				return emit_txt, []infra.TokenLogprob{}
			}
			keep_len := end_pos - (if pos > pend_start { pos } else { pend_start })
			s.pending_lps << lp
			s.pending_lens << keep_len
			pos = end_pos
			continue
		}
		mut keep_tok := tl == 0
		for b_idx := pos; b_idx < end_pos && b_idx < pend_start; b_idx++ {
			if kept[b_idx] {
				keep_tok = true
				break
			}
		}
		if keep_tok {
			emit_lps << lp
		}
		pos = end_pos
	}
	return emit_txt, emit_lps
}

pub fn (mut s ToolCallTagStripper) flush_with_lps() (string, []infra.TokenLogprob) {
	if s.depth_overflow {
		s.pending = ''
		s.pending_lps.clear()
		s.pending_lens.clear()
		s.blocks.clear()
		s.b_buf.clear()
		s.reset_tc_state()
		s.reset_json_state()
		return '', []infra.TokenLogprob{}
	}
	if s.tc_mode == .in_tc_name && s.tc_ws_seen && !s.tc_saw_call_id {
		prose := ' ' + s.tc_hdr.bytestr()
		s.pending = ''
		s.pending_lps.clear()
		s.pending_lens.clear()
		s.reset_tc_state()
		s.reset_json_state()
		return prose, []infra.TokenLogprob{}
	}
	// Fail closed: drop any buffered tail inside an unclosed tool-call block or Tekken payload.
	if s.blocks.len > 0 || s.tc_mode != .none {
		s.pending = ''
		s.pending_lps.clear()
		s.pending_lens.clear()
		s.blocks.clear()
		s.b_buf.clear()
		s.reset_tc_state()
		s.reset_json_state()
		return '', []infra.TokenLogprob{}
	}
	rem := s.pending
	lps := if s.lp_desynced { []infra.TokenLogprob{} } else { s.pending_lps.clone() }
	s.pending = ''
	s.pending_lps.clear()
	s.pending_lens.clear()
	return rem, lps
}

// strip_tool_call_delimiters removes full tool-call blocks (including interior
// JSON/XML payloads) and allowlisted special tokens in O(N) time via the
// canonical ToolCallTagStripper shared across Completions, Responses, and Anthropic.
pub fn strip_tool_call_delimiters(text string) string {
	if text.len == 0 || (!text.contains('<') && !text.contains('[')) {
		return text
	}
	mut s := ToolCallTagStripper{}
	head := s.feed_text(text)
	tail := s.flush_text()
	return head + tail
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
