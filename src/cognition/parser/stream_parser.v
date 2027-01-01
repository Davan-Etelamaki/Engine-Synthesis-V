module parser

import contracts
import json2

pub type ParsedToolCall = contracts.ParsedToolCall

pub type ToolCallDelta = contracts.ToolCallDelta

pub type StreamDelta = contracts.StreamDelta

pub struct StreamParser {
pub mut:
	buf                 string
	in_think            bool
	think_started       bool
	post_think_nl       bool
	in_tool             bool
	bare_fn_tool        bool
	mistral_v15_tool    bool
	has_tools           bool = true
	stream_tool_deltas  bool
	tool_call_index     int
	tool_call_id        string
	tool_name           string
	cur_param           string
	param_depth         int
	param_emitted_len   int
	args                map[string]string
	arg_order           []string
	param_scan_pos      int
	close_scan_pos      int
	param_in_double     bool
	param_in_single     bool
	param_in_bt         bool
	param_escaped       bool
	in_code_fence       bool
	in_inline_code      bool
	at_line_start       bool = true
	json_tc_started     bool
	json_tc_name        string
	json_tc_in_args     bool
	json_tc_done        bool
	json_tc_pos         int
	json_tc_key         string
	json_tc_in_str      bool
	json_tc_str_emitted bool
	text_rep            ProseRepetitionDetector
	think_rep           ProseRepetitionDetector
}

pub fn new_streaming_tool_parser() StreamParser {
	return StreamParser{
		has_tools:          true
		stream_tool_deltas: true
	}
}

const stream_parser_max_buf_bytes = 16 * 1024 * 1024
const stream_parser_max_tool_buf_bytes = 131072

fn (p &StreamParser) ordered_args() map[string]string {
	mut out := map[string]string{}
	for k in p.arg_order {
		if v := p.args[k] {
			out[k] = v
		}
	}
	if out.len != p.args.len {
		for k, v in p.args {
			if k !in out {
				out[k] = v
			}
		}
	}
	return out
}

fn (mut p StreamParser) reset_tool_state() {
	p.in_tool = false
	p.bare_fn_tool = false
	p.mistral_v15_tool = false
	p.tool_name = ''
	p.tool_call_id = ''
	p.cur_param = ''
	p.param_depth = 0
	p.args = map[string]string{}
	p.arg_order = []string{}
	p.reset_param_scan()
	p.close_scan_pos = 0
	p.reset_json_tc_scan()
}

fn (mut p StreamParser) emit_tool_truncation_error(mut out []StreamDelta, code string, max_bytes int) {
	if p.stream_tool_deltas
		&& ((p.tool_name.len > 0 && !(p.mistral_v15_tool && !p.json_tc_started))
			|| p.json_tc_started) {
		end_name := if p.tool_name.len > 0 { p.tool_name } else { p.json_tc_name }
		out << StreamDelta{
			tool_call_delta: ToolCallDelta{
				index:  p.tool_call_index
				id:     p.tool_call_id
				name:   end_name
				is_end: true
			}
		}
		p.tool_call_index++
	}
	err_code := if max_bytes > 0 { '${code}:${max_bytes}' } else { code }
	out << StreamDelta{
		error_code: err_code
	}
}

pub fn (mut p StreamParser) feed(chunk string) []StreamDelta {
	if chunk.len == 0 {
		if p.buf.len == 0 {
			return []StreamDelta{}
		}
	} else if p.buf.len == 0 {
		p.buf = chunk
	} else {
		p.buf += chunk
	}
	mut deltas := p.drain(false)
	if p.buf.len > stream_parser_max_buf_bytes {
		eprintln('[stream_parser] WARNING: buffer exceeded ${stream_parser_max_buf_bytes} bytes (${p.buf.len}); in_tool=${p.in_tool} in_think=${p.in_think}')
		if p.in_tool {
			p.emit_tool_truncation_error(mut deltas, 'tool_call_truncated', stream_parser_max_buf_bytes)
			p.reset_tool_state()
		} else if p.in_think {
			deltas << StreamDelta{
				reasoning: p.buf
			}
			p.observe_rep_reasoning(p.buf, mut deltas)
		} else {
			deltas << StreamDelta{
				content: p.buf
			}
			p.observe_rep_content(p.buf, p.in_code_fence || p.in_inline_code, mut deltas)
		}
		p.buf = ''
		p.close_scan_pos = 0
	}
	return deltas
}

pub fn (mut p StreamParser) flush() []StreamDelta {
	mut out := p.drain(true)
	if p.in_tool && p.tool_name.len > 0 {
		// Do not fabricate/emit an unclosed <tool_call> as an executed tool call on EOF.
		if p.stream_tool_deltas && p.param_emitted_len < p.buf.len && p.cur_param.len > 0 {
			out << StreamDelta{
				tool_call_delta: ToolCallDelta{
					index:     p.tool_call_index
					name:      p.tool_name
					arg_key:   p.cur_param
					arg_delta: p.buf[p.param_emitted_len..]
				}
			}
			p.param_emitted_len = p.buf.len
		}
		if p.stream_tool_deltas && !(p.mistral_v15_tool && !p.json_tc_started) {
			out << StreamDelta{
				tool_call_delta: ToolCallDelta{
					index:  p.tool_call_index
					name:   p.tool_name
					is_end: true
				}
			}
			p.tool_call_index++
		}
		eprintln('[stream_parser] WARNING: dropping unclosed tool_call (name_len=${p.tool_name.len}) at EOF')
		p.reset_tool_state()
		p.buf = ''
		p.observe_rep_eof(mut out)
		return out
	}
	if p.in_tool {
		// Residual partial/malformed tool opener (no tool name) at EOF: fail closed and reset.
		p.reset_tool_state()
		p.buf = ''
	}
	if p.json_tc_started {
		if p.stream_tool_deltas {
			out << StreamDelta{
				tool_call_delta: ToolCallDelta{
					index:  p.tool_call_index
					name:   p.json_tc_name
					is_end: true
				}
			}
			p.tool_call_index++
		}
		p.in_tool = false
		p.reset_json_tc_scan()
	}
	if p.buf.len > 0 {
		if p.in_think {
			out << StreamDelta{
				reasoning: p.buf
			}
			p.observe_rep_reasoning(p.buf, mut out)
		} else {
			out << StreamDelta{
				content: p.buf
			}
			p.observe_rep_content(p.buf, p.in_code_fence || p.in_inline_code, mut out)
		}
		p.buf = ''
		p.close_scan_pos = 0
		p.reset_json_tc_scan()
	}
	p.observe_rep_eof(mut out)
	return out
}

fn trim_left_tool_ws(s string) string {
	mut i := 0
	for i < s.len {
		b := s[i]
		if b == ` ` || b == `\t` || b == `\r` || b == `\n` || b == `\v` || b == `\f` {
			i++
			continue
		}
		if b == 0xC2 && i + 1 < s.len && s[i + 1] == 0xA0 {
			i += 2
			continue
		}
		if b == 0xEF && i + 2 < s.len && s[i + 1] == 0xBB && s[i + 2] == 0xBF {
			i += 3
			continue
		}
		break
	}
	return s[i..]
}

fn trim_tool_ws(s string) string {
	mut end := s.len
	for end > 0 {
		b := s[end - 1]
		if b == ` ` || b == `\t` || b == `\r` || b == `\n` || b == `\v` || b == `\f` {
			end--
			continue
		}
		if end >= 2 && s[end - 2] == 0xC2 && b == 0xA0 {
			end -= 2
			continue
		}
		if end >= 3 && s[end - 3] == 0xEF && s[end - 2] == 0xBB && b == 0xBF {
			end -= 3
			continue
		}
		break
	}
	return trim_left_tool_ws(s[..end])
}

fn code_fence_header_end(trimmed string) int {
	if !trimmed.starts_with('```') {
		return -1
	}
	mut k := 3
	for k < trimmed.len && (trimmed[k] == ` ` || trimmed[k] == `\t`) {
		k++
	}
	if k >= trimmed.len {
		return -1
	}
	if trimmed[k] == `\n` || trimmed[k] == `\r` {
		return k + 1
	}
	if trimmed[k] == `{` || trimmed[k] == `[` || trimmed[k] == `"` {
		return k
	}
	for k < trimmed.len {
		ch := trimmed[k]
		if ch == `\n` || ch == `\r` {
			return k + 1
		}
		if ch == ` ` || ch == `\t` {
			mut m := k + 1
			for m < trimmed.len && (trimmed[m] == ` ` || trimmed[m] == `\t`) {
				m++
			}
			if m < trimmed.len {
				return m
			}
			return -1
		}
		if ch == `{` || ch == `[` || ch == `"` {
			return k
		}
		k++
	}
	return -1
}

fn strip_tool_code_fence_variants(raw string) string {
	mut s := trim_tool_ws(raw)
	if s.starts_with('```') {
		hdr_end := code_fence_header_end(s)
		if hdr_end >= 3 {
			s = trim_tool_ws(s[hdr_end..])
			if s.ends_with('```') {
				s = trim_tool_ws(s[..s.len - 3])
			}
			return s
		}
	}
	return trim_tool_ws(strip_markdown_code_fence(s))
}

fn is_json_array_tool_cand(trimmed string, is_eof bool) bool {
	if !trimmed.starts_with('[') {
		return false
	}
	mut j := 1
	for j < trimmed.len && trimmed[j] in [` `, `\t`, `\r`, `\n`, `\v`, `\f`] {
		j++
	}
	if j >= trimmed.len {
		return !is_eof
	}
	first := trimmed[j]
	if first == `{` || first == `"` || first == `[` {
		return true
	}
	// Primitive-leading JSON array (e.g. [1, {"cmd":"secret"}], [true, ...], [null, ...], [-1, ...]).
	mut k := j
	if first == `-` || (first >= `0` && first <= `9`) {
		k++
		for k < trimmed.len && ((trimmed[k] >= `0` && trimmed[k] <= `9`)
			|| trimmed[k] in [`.`, `e`, `E`, `+`, `-`]) {
			k++
		}
	} else {
		mut matched_kw := ''
		for kw in ['true', 'false', 'null'] {
			if trimmed[j..].starts_with(kw) {
				matched_kw = kw
				break
			}
			if !is_eof && kw.starts_with(trimmed[j..]) {
				return true
			}
		}
		if matched_kw.len == 0 {
			return false
		}
		k = j + matched_kw.len
	}
	for k < trimmed.len && trimmed[k] in [` `, `\t`, `\r`, `\n`, `\v`, `\f`] {
		k++
	}
	if k >= trimmed.len {
		return !is_eof
	}
	return trimmed[k] == `,` || trimmed[k] == `{` || trimmed[k] == `[`
}

fn is_structured_tool_key_cand(trimmed string, is_eof bool) bool {
	if !trimmed.starts_with('"') {
		return false
	}
	for key in ['"name"', '"arguments"', '"parameters"', '"cmd"', '"function"'] {
		if trimmed.starts_with(key) {
			mut k := key.len
			for k < trimmed.len && trimmed[k] in [` `, `\t`, `\r`, `\n`, `\v`, `\f`] {
				k++
			}
			if k >= trimmed.len {
				return !is_eof
			}
			return trimmed[k] == `:`
		}
		if !is_eof && key.starts_with(trimmed) {
			return true
		}
	}
	return false
}

fn looks_like_structured_tool_payload(raw string) bool {
	unwrapped := strip_tool_code_fence_variants(raw)
	if unwrapped.len == 0 {
		return false
	}
	if unwrapped.starts_with('{') {
		after := trim_left_tool_ws(unwrapped[1..])
		if after.len > 0 && (after[0] == `"` || after[0] == `}`) {
			return true
		}
	} else if unwrapped.starts_with('[') && is_json_array_tool_cand(unwrapped, true) {
		return true
	}
	for key in ['"name"', '"arguments"', '"parameters"', '"cmd"', '"function"'] {
		if unwrapped.contains(key) {
			return true
		}
	}
	return false
}

fn (mut p StreamParser) drain(is_eof bool) []StreamDelta {
	mut out := []StreamDelta{}
	for p.buf.len > 0 {
		if !p.in_think && !p.in_tool {
			if p.post_think_nl {
				for p.buf.len > 0 && (p.buf[0] == `\n` || p.buf[0] == `\r`) {
					p.buf = p.buf[1..]
				}
				if p.buf.len == 0 {
					break
				}
				p.post_think_nl = false
			}
			if (!p.in_inline_code && p.buf.index_u8(`<`) < 0 && p.buf.index_u8(`[`) < 0
				&& p.buf.index_u8(`\``) < 0)
				|| (p.in_inline_code && p.buf.index_u8(`\``) < 0 && p.buf.index_u8(`\n`) < 0)
				|| (p.in_code_fence && p.buf.index_u8(`\``) < 0) {
				p.at_line_start = p.buf[p.buf.len - 1] == `\n`
				out << StreamDelta{
					content: p.buf
				}
				p.observe_rep_content(p.buf, p.in_code_fence || p.in_inline_code, mut out)
				p.buf = ''
				break
			}
			if !p.in_code_fence && !p.in_inline_code {
				if p.buf.starts_with('<think>') || p.buf.starts_with('[THINK]') {
					p.in_think = true
					p.think_started = true
					p.at_line_start = false
					p.buf = p.buf[7..]
					continue
				}
				if p.buf.starts_with('</think>') || p.buf.starts_with('[/THINK]') {
					// Contract verified by stream_parser_think_proof_test.v: stray close-think
					// tags outside code fences/inline backticks are stripped with trailing newlines.
					p.post_think_nl = true
					p.at_line_start = false
					p.buf = p.buf[8..]
					continue
				}
				open_tc_len := if p.has_tools { match_tool_call_opener_len(p.buf) } else { 0 }
				if open_tc_len > 0 {
					p.in_tool = true
					p.bare_fn_tool = false
					p.mistral_v15_tool = false
					p.tool_name = ''
					p.cur_param = ''
					p.param_depth = 0
					p.reset_json_tc_scan()
					p.args = map[string]string{}
					p.arg_order = []string{}
					p.close_scan_pos = 0
					p.reset_param_scan()
					p.at_line_start = false
					p.buf = p.buf[open_tc_len..]
					continue
				}
				if p.has_tools && p.buf.starts_with('[TOOL_CALLS]') {
					p.in_tool = true
					p.bare_fn_tool = false
					p.mistral_v15_tool = true
					p.tool_name = ''
					p.cur_param = ''
					p.param_depth = 0
					p.reset_json_tc_scan()
					p.args = map[string]string{}
					p.arg_order = []string{}
					p.close_scan_pos = 0
					p.reset_param_scan()
					p.at_line_start = false
					p.buf = p.buf[12..]
					continue
				}
				if p.has_tools && (p.buf.starts_with('<function=') || p.buf.starts_with('<func=')
					|| p.buf.starts_with('<function ')) {
					p.in_tool = true
					p.bare_fn_tool = true
					p.mistral_v15_tool = false
					p.tool_name = ''
					p.cur_param = ''
					p.param_depth = 0
					p.args = map[string]string{}
					p.arg_order = []string{}
					p.close_scan_pos = 0
					p.reset_param_scan()
					p.at_line_start = false
					continue
				}
			}
			hold_tags := if p.has_tools {
				content_hold_tags_tools
			} else {
				content_hold_tags_no_tools
			}
			mut emit_end := p.buf.len
			mut hit_special := false
			mut hold_break := false
			was_in_code := p.in_code_fence || p.in_inline_code
			mut opened_code_at := -1
			mut i := 0
			for i < p.buf.len {
				ch := p.buf[i]
				if p.in_code_fence {
					if p.at_line_start && ch == `\`` {
						rem := p.buf[i..]
						if rem.starts_with('```') {
							emit_end = i + 3
							p.in_code_fence = false
							p.at_line_start = false
							hit_special = true
							break
						}
						if !is_eof && (rem == '`' || rem == '``') {
							emit_end = i
							hold_break = true
							break
						}
					}
					p.at_line_start = ch == `\n`
					i++
					continue
				}
				if p.in_inline_code {
					if ch == `\`` {
						p.in_inline_code = false
						p.at_line_start = false
						emit_end = i + 1
						hit_special = true
						break
					}
					if ch == `\n` {
						p.in_inline_code = false
						p.at_line_start = true
						emit_end = i + 1
						hit_special = true
						break
					}
					p.at_line_start = ch == `\n`
					i++
					continue
				}
				if p.at_line_start && ch == `\`` {
					rem := p.buf[i..]
					if rem.starts_with('```') {
						opened_code_at = i
						emit_end = i + 3
						p.in_code_fence = true
						p.at_line_start = false
						hit_special = true
						break
					}
					if !is_eof && (rem == '`' || rem == '``') {
						emit_end = i
						hold_break = true
						break
					}
				}
				if ch == `\`` {
					opened_code_at = i
					p.in_inline_code = true
					p.at_line_start = false
					emit_end = i + 1
					hit_special = true
					break
				}
				if ch == `<` || ch == `[` {
					rem := p.buf[i..]
					if rem.starts_with('<think>') || rem.starts_with('</think>')
						|| rem.starts_with('[THINK]') || rem.starts_with('[/THINK]')
						|| (p.has_tools && (match_tool_call_opener_len(rem) > 0
							|| rem.starts_with('[TOOL_CALLS]')
							|| rem.starts_with('<function=') || rem.starts_with('<func=')
							|| rem.starts_with('<function '))) {
						emit_end = i
						hit_special = true
						break
					}
					if !is_eof {
						mut is_prefix := false
						for tag in hold_tags {
							if tag.starts_with(rem) && rem.len < tag.len {
								is_prefix = true
								break
							}
						}
						if is_prefix {
							emit_end = i
							hold_break = true
							break
						}
					}
				}
				p.at_line_start = ch == `\n`
				i++
			}
			if emit_end > 0 {
				out << StreamDelta{
					content: p.buf[..emit_end]
				}
				if !was_in_code {
					prose_end := if opened_code_at >= 0 { opened_code_at } else { emit_end }
					p.observe_rep_content(p.buf[..prose_end], false, mut out)
				}
				p.buf = p.buf[emit_end..]
			}
			if hold_break || !hit_special {
				break
			}
		} else if p.in_think {
			if !p.think_started {
				if p.buf.starts_with('<think>\n') || p.buf.starts_with('[THINK]\n') {
					p.buf = p.buf[8..]
					p.think_started = true
					continue
				}
				if (p.buf == '<think>' || p.buf == '[THINK]') && !is_eof {
					break
				}
				if p.buf.starts_with('<think>') || p.buf.starts_with('[THINK]') {
					p.buf = p.buf[7..]
					p.think_started = true
					continue
				}
				if !is_eof && ('<think>'.starts_with(p.buf) || '[THINK]'.starts_with(p.buf)) {
					break
				}
				p.think_started = true
			}
			first_lt_raw := p.buf.index_u8(`<`)
			first_br_raw := p.buf.index_u8(`[`)
			first_lt := if first_lt_raw >= 0 && (first_br_raw < 0 || first_lt_raw < first_br_raw) {
				first_lt_raw
			} else {
				first_br_raw
			}
			if first_lt < 0 {
				out << StreamDelta{
					reasoning: p.buf
				}
				p.observe_rep_reasoning(p.buf, mut out)
				p.buf = ''
				break
			}
			dup_i_xml := p.buf.index_after('<think>', first_lt) or { -1 }
			dup_i_br := p.buf.index_after('[THINK]', first_lt) or { -1 }
			dup_i := if dup_i_xml >= 0 && (dup_i_br < 0 || dup_i_xml < dup_i_br) {
				dup_i_xml
			} else {
				dup_i_br
			}
			end_i_xml := p.buf.index_after('</think>', first_lt) or { -1 }
			end_i_br := p.buf.index_after('[/THINK]', first_lt) or { -1 }
			end_i := if end_i_xml >= 0 && (end_i_br < 0 || end_i_xml < end_i_br) {
				end_i_xml
			} else {
				end_i_br
			}
			if dup_i >= 0 && (end_i < 0 || dup_i < end_i) {
				if dup_i > 0 {
					out << StreamDelta{
						reasoning: p.buf[..dup_i]
					}
					p.observe_rep_reasoning(p.buf[..dup_i], mut out)
				}
				p.buf = p.buf[dup_i + 7..]
				continue
			}
			if end_i >= 0 {
				if end_i > 0 {
					out << StreamDelta{
						reasoning: p.buf[..end_i]
					}
					p.observe_rep_reasoning(p.buf[..end_i], mut out)
				}
				p.in_think = false
				p.post_think_nl = true
				p.buf = p.buf[end_i + 8..]
				continue
			}
			if is_eof {
				out << StreamDelta{
					reasoning: p.buf
				}
				p.observe_rep_reasoning(p.buf, mut out)
				p.buf = ''
				break
			}
			split := partial_tag_split(p.buf, content_hold_tags_no_tools)
			if split < p.buf.len {
				if split > 0 {
					out << StreamDelta{
						reasoning: p.buf[..split]
					}
					p.observe_rep_reasoning(p.buf[..split], mut out)
					p.buf = p.buf[split..]
				}
				break
			}
			out << StreamDelta{
				reasoning: p.buf
			}
			p.observe_rep_reasoning(p.buf, mut out)
			p.buf = ''
			break
		} else if p.mistral_v15_tool {
			if p.drain_mistral_v15_tool(is_eof, mut out) {
				continue
			}
			break
		} else {
			// Inside <tool_call>...</tool_call>: support both XML <function=NAME> and JSON {...}.
			if p.tool_name.len == 0 {
				trimmed_tc := trim_left_tool_ws(p.buf)
				if !is_eof
					&& (trimmed_tc == '\xef' || trimmed_tc == '\xef\xbb' || trimmed_tc == '\xc2') {
					break
				}
				stut_tc := match_tool_call_opener_len(trimmed_tc)
				if stut_tc > 0 {
					p.buf = trimmed_tc[stut_tc..]
					continue
				}
				if trimmed_tc.starts_with('```') {
					hdr_end := code_fence_header_end(trimmed_tc)
					if hdr_end >= 3 {
						p.buf = trimmed_tc[hdr_end..]
						continue
					}
					if !is_eof {
						break
					}
				} else if !is_eof && trimmed_tc.len > 0 && '```'.starts_with(trimmed_tc) {
					break
				}
				mut is_json_cand := false
				mut is_json_obj_cand := false
				if trimmed_tc.len > 0 {
					is_xml_cand := trimmed_tc.starts_with('<function=')
						|| '<function='.starts_with(trimmed_tc)
						|| trimmed_tc.starts_with('<func=') || '<func='.starts_with(trimmed_tc)
						|| trimmed_tc.starts_with('<function ')
						|| '<function '.starts_with(trimmed_tc)
						|| '<tool_call>'.starts_with(trimmed_tc)
						|| '<toolcall>'.starts_with(trimmed_tc)
						|| match_tool_call_closer_len(trimmed_tc) > 0
						|| '</tool_call>'.starts_with(trimmed_tc)
						|| '</tool_calls>'.starts_with(trimmed_tc)
						|| '</toolcall>'.starts_with(trimmed_tc)
						|| '</function_call>'.starts_with(trimmed_tc)
					is_json_obj_cand = trimmed_tc.starts_with('{')
					is_json_cand = is_json_obj_cand || is_json_array_tool_cand(trimmed_tc, is_eof)
						|| is_structured_tool_key_cand(trimmed_tc, is_eof)
					if !is_xml_cand && !is_json_cand {
						// Literal `<tool_call>` mention in prose/code, not an actual tool call.
						p.in_tool = false
						p.close_scan_pos = 0
						p.reset_json_tc_scan()
						out << StreamDelta{
							content: '<tool_call>' + p.buf
						}
						p.observe_rep_content('<tool_call>' + p.buf, p.in_code_fence
							|| p.in_inline_code, mut out)
						p.buf = ''
						continue
					}
				}
				scan_start := if p.close_scan_pos > 16 { p.close_scan_pos - 16 } else { 0 }
				fs, fn_end, fn_name := if is_json_cand {
					-1, 0, ''
				} else {
					find_function_opener(p.buf)
				}
				close_tc, close_tc_len := find_tool_call_closer(p.buf, scan_start)
				if fs >= 0 && (close_tc < 0 || fs < close_tc) {
					p.tool_name = fn_name
					p.buf = p.buf[fn_end..]
					p.close_scan_pos = 0
					p.reset_param_scan()
					p.reset_json_tc_scan()
					if p.stream_tool_deltas {
						out << StreamDelta{
							tool_call_delta: ToolCallDelta{
								index:    p.tool_call_index
								name:     p.tool_name
								is_start: true
							}
						}
					}
					continue
				}
				if p.stream_tool_deltas && is_json_obj_cand
					&& (close_tc >= 0 || p.buf.len <= stream_parser_max_tool_buf_bytes) {
					p.scan_json_tool_call_deltas(if close_tc >= 0 { close_tc } else { p.buf.len }, mut out)
				}
				if close_tc >= 0 {
					inner := p.buf[..close_tc]
					was_json_started := p.json_tc_started
					json_name := p.json_tc_name
					p.in_tool = false
					p.close_scan_pos = 0
					p.reset_json_tc_scan()
					p.buf = p.buf[close_tc + close_tc_len..]
					if tc := parse_json_tool_call(inner) {
						if p.stream_tool_deltas {
							if was_json_started {
								out << StreamDelta{ tool_call_delta: ToolCallDelta{ index: p.tool_call_index, name: tc.name, is_end: true } }
							}
							p.tool_call_index++
						}
						out << StreamDelta{ tool_call: tc }
					} else {
						if p.stream_tool_deltas && was_json_started {
							out << StreamDelta{ tool_call_delta: ToolCallDelta{ index: p.tool_call_index, name: json_name, is_end: true } }
							p.tool_call_index++
						}
						if inner.trim_space().len > 0
							&& !(p.has_tools && looks_like_structured_tool_payload(inner)) {
							out << StreamDelta{
								content: inner
							}
							p.observe_rep_content(inner, p.in_code_fence || p.in_inline_code, mut
								out)
						}
					}
					continue
				}
				if p.buf.len > p.close_scan_pos {
					p.close_scan_pos = p.buf.len
				}
				if !is_eof && p.buf.len > stream_parser_max_tool_buf_bytes {
					// Fail closed immediately without running JSON decoding/repair on oversized buffers.
					p.emit_tool_truncation_error(mut out, 'tool_call_truncated', stream_parser_max_tool_buf_bytes)
					p.reset_tool_state()
					p.buf = ''
					break
				}
				if is_eof || (!is_eof && detect_arg_repetition_loop(p.buf)) {
					if tc := parse_json_tool_call(p.buf) {
						was_json_started := p.json_tc_started
						p.reset_tool_state()
						if p.stream_tool_deltas {
							if was_json_started {
								out << StreamDelta{
									tool_call_delta: ToolCallDelta{
										index:  p.tool_call_index
										name:   tc.name
										is_end: true
									}
								}
							}
							p.tool_call_index++
						}
						out << StreamDelta{
							tool_call: tc
						}
					} else if !is_eof {
						p.emit_tool_truncation_error(mut out, 'tool_call_repetition_loop', 0)
						p.reset_tool_state()
					} else {
						was_json_started := p.json_tc_started
						json_name := p.json_tc_name
						p.reset_tool_state()
						if p.stream_tool_deltas && was_json_started {
							out << StreamDelta{
								tool_call_delta: ToolCallDelta{
									index:  p.tool_call_index
									name:   json_name
									is_end: true
								}
							}
							p.tool_call_index++
						}
						if p.buf.trim_space().len > 0
							&& !(p.has_tools && looks_like_structured_tool_payload(p.buf)) {
							out << StreamDelta{
								content: p.buf
							}
							p.observe_rep_content(p.buf, p.in_code_fence || p.in_inline_code, mut
								out)
						}
					}
					p.buf = ''
				}
				break
			}
			if !is_eof && (p.buf.len > stream_parser_max_tool_buf_bytes
				|| detect_arg_repetition_loop(p.buf)) {
				// Runaway unclosed or repeating tool-call safety cap: reset state and emit structured error.
				if p.buf.len > stream_parser_max_tool_buf_bytes {
					p.emit_tool_truncation_error(mut out, 'tool_call_truncated', stream_parser_max_tool_buf_bytes)
				} else {
					p.emit_tool_truncation_error(mut out, 'tool_call_repetition_loop', 0)
				}
				p.reset_tool_state()
				p.buf = ''
				continue
			}
			if p.cur_param.len == 0 {
				trimmed := p.buf.trim_left(' \n\r\t')
				close_tc_len := match_tool_call_closer_len(trimmed)
				if close_tc_len > 0 {
					p.in_tool = false
					p.close_scan_pos = 0
					p.buf = trimmed[close_tc_len..]
					if p.stream_tool_deltas {
						out << StreamDelta{
							tool_call_delta: ToolCallDelta{
								index:  p.tool_call_index
								name:   p.tool_name
								is_end: true
							}
						}
						p.tool_call_index++
					}
					out << StreamDelta{
						tool_call: ParsedToolCall{
							name: p.tool_name
							args: p.ordered_args()
						}
					}
					p.tool_name = ''
					p.args = map[string]string{}
					p.arg_order = []string{}
					p.reset_param_scan()
					continue
				}
				fn_close_len := match_func_closer_len(trimmed)
				if fn_close_len > 0 && (is_eof || trimmed.len > fn_close_len || trimmed.ends_with('>')) {
					p.buf = trimmed[fn_close_len..]
					if p.bare_fn_tool {
						after_fn := p.buf.trim_left(' \n\r\t')
						tc_cl := match_tool_call_closer_len(after_fn)
						if tc_cl > 0 {
							p.buf = after_fn[tc_cl..]
						} else if !is_eof && (after_fn.len == 0 || (after_fn.starts_with('<')
							&& ('</tool_call>'.starts_with(after_fn)
								|| '</toolcall>'.starts_with(after_fn)
								|| '</tool_calls>'.starts_with(after_fn)
								|| '</function_call>'.starts_with(after_fn)))) {
							p.buf = '</function>' + p.buf
							break
						}
						p.in_tool = false
						p.bare_fn_tool = false
						p.close_scan_pos = 0
						if p.stream_tool_deltas {
							out << StreamDelta{
								tool_call_delta: ToolCallDelta{
									index:  p.tool_call_index
									name:   p.tool_name
									is_end: true
								}
							}
							p.tool_call_index++
						}
						out << StreamDelta{
							tool_call: ParsedToolCall{
								name: p.tool_name
								args: p.ordered_args()
							}
						}
						p.tool_name = ''
						p.args = map[string]string{}
						p.arg_order = []string{}
						p.reset_param_scan()
					}
					continue
				}
				stut_off := match_stuttered_param_open(trimmed)
				search_from := if stut_off >= 0 { stut_off } else { 0 }
				ps, pe, pkey := find_param_open_tag(trimmed, search_from)
				if ps < 0 {
					break
				}
				p.cur_param = pkey
				p.param_depth = 1
				p.buf = trimmed[pe..]
				p.reset_param_scan()
				continue
			}
			mut close_idx, mut close_len := find_valid_param_close_incremental(p.buf,
				p.param_scan_pos, p.param_in_double, p.param_in_single, p.param_in_bt,
				p.param_escaped, p.param_depth, false, false)
			if close_idx < 0 && is_eof {
				close_idx, close_len = find_valid_param_close_incremental(p.buf, 0, false, false,
					false, false, 1, true, true)
			}
			if close_idx < 0 && is_eof {
				// EOF fallback: if a closing </function>, </func>, or </tool_call>/</toolcall>
				// tag is present without a valid </parameter> closer, close cur_param before it.
				mut fb_end := -1
				for tag in ['</function>', '</func>'] {
					if ti := p.buf.index(tag) {
						if fb_end < 0 || ti < fb_end {
							fb_end = ti
						}
					}
				}
				tc_fb, _ := find_tool_call_closer(p.buf, 0)
				if tc_fb >= 0 && (fb_end < 0 || tc_fb < fb_end) {
					fb_end = tc_fb
				}
				if fb_end >= 0 {
					close_idx = fb_end
					close_len = 0
				}
			}
			if close_idx < 0 {
				// Advance incremental scan watermark up to the safe tail before any potential tag.
				safe_end := if p.buf.len > 14 { p.buf.len - 14 } else { 0 }
				if safe_end > p.param_scan_pos {
					// Only advance past bytes that contain no `</parameter` or any XML param opener.
					mut adv := safe_end
					for marker in ['</parameter', '<parameter=', '<param=', '<parameter ', '<param '] {
						idx := p.buf.index_after(marker, p.param_scan_pos) or { safe_end }
						if idx < adv {
							adv = idx
						}
					}
					if adv > p.param_scan_pos {
						p.param_in_double, p.param_in_single, p.param_in_bt, p.param_escaped = advance_quote_state(p.buf,
							p.param_scan_pos, adv, p.param_in_double, p.param_in_single,
							p.param_in_bt, p.param_escaped)
						p.param_scan_pos = adv
					}
				}
				// Live incremental argument delta emission when enabled.
				// Hold back any trailing `\r`/`\n` at the watermark so a bounded newline
				// immediately before `</parameter>` is never prematurely emitted.
				if p.stream_tool_deltas && p.param_scan_pos > p.param_emitted_len {
					mut emit_start := p.param_emitted_len
					if emit_start == 0 {
						if p.buf.len >= 2 && p.buf[0] == `\r` && p.buf[1] == `\n` {
							emit_start = 2
						} else if p.buf.len > 0 && p.buf[0] == `\n` {
							emit_start = 1
						}
					}
					mut emit_end := p.param_scan_pos
					if emit_end > emit_start && p.buf[emit_end - 1] == `\n` {
						emit_end--
					}
					if emit_end > emit_start && p.buf[emit_end - 1] == `\r` {
						emit_end--
					}
					if emit_end > emit_start {
						delta_slice := p.buf[emit_start..emit_end]
						out << StreamDelta{
							tool_call_delta: ToolCallDelta{
								index:     p.tool_call_index
								name:      p.tool_name
								arg_key:   p.cur_param
								arg_delta: delta_slice
							}
						}
						p.param_emitted_len = emit_end
					}
				}
				break
			}
			raw_val := p.buf[..close_idx]
			val := trim_bounded_xml_param_whitespace(raw_val)
			if p.stream_tool_deltas {
				// Emit any remaining unemitted tail of this parameter value.
				mut rem_start := p.param_emitted_len
				mut rem_end := close_idx
				if rem_start == 0 {
					if rem_end >= 2 && raw_val[0] == `\r` && raw_val[1] == `\n` {
						rem_start = 2
					} else if rem_end > 0 && raw_val[0] == `\n` {
						rem_start = 1
					}
				}
				if rem_end >= rem_start + 2 && raw_val[rem_end - 2] == `\r`
					&& raw_val[rem_end - 1] == `\n` {
					rem_end -= 2
				} else if rem_end > rem_start && raw_val[rem_end - 1] == `\n` {
					rem_end--
				}
				if rem_end > rem_start {
					out << StreamDelta{
						tool_call_delta: ToolCallDelta{
							index:     p.tool_call_index
							name:      p.tool_name
							arg_key:   p.cur_param
							arg_delta: raw_val[rem_start..rem_end]
						}
					}
				}
			}
			if p.cur_param !in p.args {
				p.arg_order << p.cur_param
			}
			p.args[p.cur_param] = val
			p.cur_param = ''
			p.param_depth = 0
			p.reset_param_scan()
			p.buf = p.buf[close_idx + close_len..]
		}
	}
	return out
}

// Handle Tekken v15 `[TOOL_CALLS]<name>([CALL_ID]<id>)?[ARGS]<json>` and legacy `[TOOL_CALLS][{...}]`.
// Returns true to continue draining `p.buf`, or false to wait for more bytes.
fn (mut p StreamParser) drain_mistral_v15_tool(is_eof bool, mut out []StreamDelta) bool {
	if p.tool_name.len == 0 {
		trimmed := p.buf.trim_left(' \n\r\t')
		if trimmed.len == 0 {
			if is_eof {
				p.in_tool = false
				p.mistral_v15_tool = false
				p.close_scan_pos = 0
				p.reset_json_tc_scan()
				// Malformed/partial marker at EOF: fail closed, never leak the raw marker.
				p.buf = ''
			} else if p.buf.len > 2048 {
				// Bounded whitespace-only header buffer (never grow toward the 16MB feed cap).
				p.buf = ''
			}
			return false
		}
		if trimmed.starts_with('[TOOL_CALLS]') {
			// Consecutive/parallel malformed markers: drop the marker and resync the header.
			p.buf = trimmed[12..]
			p.close_scan_pos = 0
			p.reset_json_tc_scan()
			return true
		}
		if trimmed[0] == `[` {
			arr_end, ok := skip_json_value_end(trimmed, 0, trimmed.len)
			if ok {
				arr_raw := trimmed[..arr_end]
				p.buf = trimmed[arr_end..]
				p.in_tool = false
				p.mistral_v15_tool = false
				p.close_scan_pos = 0
				p.reset_json_tc_scan()
				mut emitted := 0
				if decoded := json2.decode[json2.Any](arr_raw) {
					if decoded is []json2.Any {
						for item in decoded {
							m := item.as_map()
							name := (m['name'] or { json2.Any('') }).str().trim_space()
							if name.len == 0 {
								continue
							}
							mut args := map[string]string{}
							mut args_obj := map[string]json2.Any{}
							if args_any := m['arguments'] {
								match args_any {
									map[string]json2.Any {
										args_obj = args_any.clone()
										args = json_obj_to_args_map(args_any)
									}
									string {
										if parsed_obj := decode_json_args_any_map(args_any) {
											args_obj = parsed_obj.clone()
											args = json_obj_to_args_map(parsed_obj)
										}
									}
									else {}
								}
							}
							if p.stream_tool_deltas {
								out << StreamDelta{
									tool_call_delta: ToolCallDelta{
										index:    p.tool_call_index
										name:     name
										is_start: true
									}
								}
								for k, v in args_obj {
									match v {
										string {
											if v.len > 0 {
												out << StreamDelta{
													tool_call_delta: ToolCallDelta{
														index:     p.tool_call_index
														name:      name
														arg_key:   k
														arg_delta: v
													}
												}
											}
										}
										else {
											raw_val := v.json_str()
											if raw_val.len > 0 {
												out << StreamDelta{
													tool_call_delta: ToolCallDelta{
														index:       p.tool_call_index
														name:        name
														arg_key:     k
														arg_delta:   raw_val
														is_raw_json: true
													}
												}
											}
										}
									}
								}
								out << StreamDelta{
									tool_call_delta: ToolCallDelta{
										index:  p.tool_call_index
										name:   name
										is_end: true
									}
								}
								p.tool_call_index++
							}
							out << StreamDelta{
								tool_call: ParsedToolCall{
									name: name
									args: args
								}
							}
							emitted++
						}
					}
				}
				if emitted == 0 {
					// Malformed legacy array: suppress raw marker payload, no fabricated call.
					p.close_scan_pos = 0
					p.reset_json_tc_scan()
				}
				return true
			}
			if is_eof || p.buf.len > 131072 || (!is_eof && detect_arg_repetition_loop(p.buf)) {
				p.close_scan_pos = 0
				p.reset_json_tc_scan()
				p.buf = ''
				if is_eof {
					p.in_tool = false
					p.mistral_v15_tool = false
				}
			}
			return false
		}
		args_idx := trimmed.index('[ARGS]') or { -1 }
		if next_tc := trimmed.index('[TOOL_CALLS]') {
			if args_idx < 0 || next_tc < args_idx {
				p.in_tool = false
				p.mistral_v15_tool = false
				p.close_scan_pos = 0
				p.reset_json_tc_scan()
				// Malformed header before the next marker: drop the garbage and resync on the marker.
				p.buf = trimmed[next_tc..]
				return true
			}
		}
		if args_idx >= 0 {
			header := trimmed[..args_idx]
			name := extract_mistral_v15_name(header)
			call_id := extract_mistral_v15_call_id(header)
			if !is_valid_mistral_v15_tool_name(name) {
				// Malformed tool header (prose/punctuation/empty): suppress and resync on next marker.
				p.tool_name = ''
				p.tool_call_id = ''
				p.close_scan_pos = 0
				p.reset_json_tc_scan()
				rest := trimmed[args_idx + 6..]
				if nb := rest.index('[TOOL_CALLS]') {
					p.buf = rest[nb..]
					return true
				}
				p.buf = ''
				return false
			}
			p.tool_name = name
			p.tool_call_id = call_id
			p.buf = trimmed[args_idx + 6..]
			p.close_scan_pos = 0
			p.reset_json_tc_scan()
			return true
		}
		if is_eof || trimmed.len > 2048 || (!is_eof && detect_arg_repetition_loop(p.buf)) {
			p.close_scan_pos = 0
			p.reset_json_tc_scan()
			p.buf = ''
			if is_eof {
				p.in_tool = false
				p.mistral_v15_tool = false
			}
		}
		return false
	}

	// Argument JSON phase: wait for `{`, then stream deltas and emit on balanced close or EOF.
	if !p.json_tc_started {
		mut ws := 0
		for ws < p.buf.len && p.buf[ws] in [` `, `\t`, `\r`, `\n`] {
			ws++
		}
		if ws == p.buf.len {
			if is_eof {
				// Partial [TOOL_CALLS]name[ARGS] with no JSON object: fail closed, never
				// fabricate an executed tool call with empty args.
				p.in_tool = false
				p.mistral_v15_tool = false
				p.tool_name = ''
				p.tool_call_id = ''
				p.buf = ''
				p.close_scan_pos = 0
				p.reset_json_tc_scan()
			}
			return false
		}
		if ws > 0 {
			p.buf = p.buf[ws..]
		}
		if p.buf[0] != `{` {
			// Malformed [ARGS] payload (not a JSON object): suppress raw marker/text and resync.
			p.in_tool = false
			p.mistral_v15_tool = false
			p.tool_name = ''
			p.tool_call_id = ''
			p.close_scan_pos = 0
			p.reset_json_tc_scan()
			if nb := p.buf.index('[TOOL_CALLS]') {
				p.buf = p.buf[nb..]
				return true
			}
			p.buf = ''
			// Stay suppressed in tool state until a new marker or EOF so continuation junk cannot leak.
			if !is_eof {
				p.in_tool = true
				p.mistral_v15_tool = true
			}
			return false
		}
		p.json_tc_started = true
		p.json_tc_name = p.tool_name
		p.json_tc_in_args = true
		if p.stream_tool_deltas {
			out << StreamDelta{
				tool_call_delta: ToolCallDelta{
					index:    p.tool_call_index
					id:       p.tool_call_id
					name:     p.tool_name
					is_start: true
				}
			}
		}
	}

	json_end, closed := skip_json_value_end(p.buf, 0, p.buf.len)
	if p.stream_tool_deltas {
		p.scan_json_tool_call_deltas(if closed { json_end } else { p.buf.len }, mut out)
	}
	if closed {
		name := p.tool_name
		call_id := p.tool_call_id
		raw_args := p.buf[..json_end]
		was_started := p.json_tc_started
		p.in_tool = false
		p.mistral_v15_tool = false
		p.tool_name = ''
		p.tool_call_id = ''
		p.close_scan_pos = 0
		p.reset_json_tc_scan()
		p.buf = p.buf[json_end..]
		if args := parse_json_args_object(raw_args) {
			if p.stream_tool_deltas {
				out << StreamDelta{
					tool_call_delta: ToolCallDelta{
						index:  p.tool_call_index
						id:     call_id
						name:   name
						is_end: true
					}
				}
				p.tool_call_index++
			}
			out << StreamDelta{
				tool_call: ParsedToolCall{
					id:   call_id
					name: name
					args: args.clone()
				}
			}
		} else {
			// Malformed JSON args: close any already-started delta and suppress raw marker text.
			if p.stream_tool_deltas && was_started {
				out << StreamDelta{
					tool_call_delta: ToolCallDelta{
						index:  p.tool_call_index
						id:     call_id
						name:   name
						is_end: true
					}
				}
				p.tool_call_index++
			}
		}
		return true
	}
	if is_eof || p.buf.len > 131072 || (!is_eof && detect_arg_repetition_loop(p.buf)) {
		name := p.tool_name
		call_id := p.tool_call_id
		raw_args := p.buf
		was_started := p.json_tc_started
		p.in_tool = false
		p.mistral_v15_tool = false
		p.tool_name = ''
		p.tool_call_id = ''
		p.close_scan_pos = 0
		p.reset_json_tc_scan()
		p.buf = ''
		if args := parse_json_args_object(raw_args) {
			if p.stream_tool_deltas {
				out << StreamDelta{
					tool_call_delta: ToolCallDelta{
						index:  p.tool_call_index
						id:     call_id
						name:   name
						is_end: true
					}
				}
				p.tool_call_index++
			}
			out << StreamDelta{
				tool_call: ParsedToolCall{
					id:   call_id
					name: name
					args: args.clone()
				}
			}
		} else {
			// On EOF-truncated unparseable JSON args, do NOT emit a fabricated closed
			// ToolCallDelta{ is_end: true }; only close on non-EOF runaway/repetition cap.
			if p.stream_tool_deltas && was_started && !is_eof {
				out << StreamDelta{
					tool_call_delta: ToolCallDelta{
						index:  p.tool_call_index
						id:     call_id
						name:   name
						is_end: true
					}
				}
				p.tool_call_index++
			}
		}
	}
	return false
}

// D3-15 live wiring: translate multi-family wire dialect into canonical Qwen
// markup and parse via StreamParser.
pub fn parse_with_wire_dialect(raw string, dialect contracts.WireDialect, has_tools bool) ([]contracts.StreamDelta, contracts.WireTranslationResult) {
	tr := translate_wire_dialect(raw, dialect)
	mut sp := StreamParser{
		has_tools: has_tools
	}
	mut out := sp.feed(tr.canonical_text)
	out << sp.flush()
	return out, tr
}
