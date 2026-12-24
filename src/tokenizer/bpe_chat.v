module tokenizer

import json2
import strings

fn sanitize_chat_role(role string) string {
	return match role {
		'system', 'user', 'assistant', 'tool' { role }
		'developer' { 'system' }
		else { 'user' }
	}
}

pub fn format_tools_declaration(tools []ChatTool) string {
	if tools.len == 0 {
		return ''
	}
	mut sb := strings.new_builder(tools.len * 256 + 512)
	sb.write_string('# Tools\n\nYou have access to the following functions:\n\n<tools>\n')
	for tool in tools {
		params := if tool.function.parameters.trim_space().len > 0 {
			if decoded := json2.decode[json2.Any](tool.function.parameters) {
				decoded.json_str()
			} else {
				'{}'
			}
		} else {
			'{}'
		}
		desc_esc := json2.encode(tool.function.description)
		name_esc := json2.encode(tool.function.name)
		ttype_esc := json2.encode(if tool.tool_type.len > 0 { tool.tool_type } else { 'function' })
		sb.write_string('{"type": ')
		sb.write_string(ttype_esc)
		sb.write_string(', "function": {"name": ')
		sb.write_string(name_esc)
		sb.write_string(', "description": ')
		sb.write_string(desc_esc)
		sb.write_string(', "parameters": ')
		sb.write_string(params)
		sb.write_string('}}\n')
	}
	sb.write_string('</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>')
	return sb.str()
}

fn push_tool_call_xml_segments(mut segs []EncodeSegment, tc ChatToolCall) {
	push_segment(mut segs, '<tool_call>\n<function=', true)
	push_segment(mut segs, tc.name, false)
	push_segment(mut segs, '>\n', true)
	trimmed_args := tc.arguments.trim_space()
	if trimmed_args.len > 0 {
		if parsed := json2.decode[json2.Any](trimmed_args) {
			if parsed is map[string]json2.Any {
				arg_map := parsed as map[string]json2.Any
				if arg_map.len > 0 {
					for k, v in arg_map {
						val_str := match v {
							string { v }
							else { v.json_str() }
						}
						push_segment(mut segs, '<parameter=', true)
						push_segment(mut segs, k, false)
						push_segment(mut segs, '>\n', true)
						push_segment(mut segs, val_str, false)
						push_segment(mut segs, '\n</parameter>\n', true)
					}
				}
			} else {
				push_segment(mut segs, '<parameter=raw>\n', true)
				push_segment(mut segs, tc.arguments, false)
				push_segment(mut segs, '\n</parameter>\n', true)
			}
		} else {
			push_segment(mut segs, '<parameter=raw>\n', true)
			push_segment(mut segs, tc.arguments, false)
			push_segment(mut segs, '\n</parameter>\n', true)
		}
	}
	push_segment(mut segs, '</function>\n</tool_call>', true)
}

fn strip_think_block(s string) string {
	if start_idx := s.index('<think>') {
		if end_idx := s.index_after('</think>', start_idx + 7) {
			prefix := s[..start_idx]
			suffix := s[end_idx + 8..].trim_left(' \n\r\t')
			if prefix.len == 0 {
				return suffix
			}
			if suffix.len == 0 {
				return prefix.trim_right(' \n\r\t')
			}
			return prefix.trim_right(' \n\r\t') + '\n' + suffix
		}
	}
	return s
}

fn render_custom_template_single_pass(tpl string, sys_txt string, tools_block string, user_txt string, conv_txt string, enable_thinking bool) string {
	mut sb := strings.new_builder(tpl.len + conv_txt.len + 64)
	mut i := 0
	for i < tpl.len {
		if tpl[i] == `{` && i + 1 < tpl.len && tpl[i + 1] == `{` {
			if close := tpl.index_after('}}', i + 2) {
				tag := tpl[i + 2..close].trim_space()
				match tag {
					'system' {
						sb.write_string(sys_txt)
						i = close + 2
						continue
					}
					'tools' {
						sb.write_string(tools_block)
						i = close + 2
						continue
					}
					'user' {
						sb.write_string(user_txt)
						i = close + 2
						continue
					}
					'messages' {
						sb.write_string(conv_txt)
						i = close + 2
						continue
					}
					'enable_thinking' {
						sb.write_string(if enable_thinking { 'true' } else { 'false' })
						i = close + 2
						continue
					}
					else {}
				}
			}
		}
		sb.write_u8(tpl[i])
		i++
	}
	return sb.str()
}

struct ControlTagEscapePair {
	tag string
	esc string
}

const chat_control_tag_escapes = [
	ControlTagEscapePair{'<|endoftext|>', '<\\|endoftext\\|>'},
	ControlTagEscapePair{'<|im_start|>', '<\\|im_start\\|>'},
	ControlTagEscapePair{'<|im_end|>', '<\\|im_end\\|>'},
	ControlTagEscapePair{'<|image_pad|>', '<\\|image_pad\\|>'},
	ControlTagEscapePair{'<|video_pad|>', '<\\|video_pad\\|>'},
	ControlTagEscapePair{'<|vision_start|>', '<\\|vision_start\\|>'},
	ControlTagEscapePair{'<|vision_end|>', '<\\|vision_end\\|>'},
	ControlTagEscapePair{'<|audio_pad|>', '<\\|audio_pad\\|>'},
	ControlTagEscapePair{'<think>', '<\\think>'},
	ControlTagEscapePair{'</think>', '<\\/think>'},
	ControlTagEscapePair{'<tool_call>', '<\\tool_call>'},
	ControlTagEscapePair{'</tool_call>', '<\\/tool_call>'},
	ControlTagEscapePair{'<tool_response>', '<\\tool_response>'},
	ControlTagEscapePair{'</tool_response>', '<\\/tool_response>'},
]

fn escape_chat_control_tags(s string) string {
	sanitized := detect_glitch_or_smuggled_tokens(s).sanitized
	if sanitized.index_u8(`<`) < 0 {
		return sanitized
	}
	mut out := sanitized
	for pair in chat_control_tag_escapes {
		if out.contains(pair.tag) {
			out = out.replace(pair.tag, pair.esc)
		}
	}
	return out
}

fn push_segment(mut segs []EncodeSegment, text string, allow_special bool) {
	if text.len == 0 {
		return
	}
	if segs.len > 0 && segs[segs.len - 1].allow_special == allow_special {
		prev := segs[segs.len - 1].text
		segs[segs.len - 1] = EncodeSegment{
			text:          prev + text
			allow_special: allow_special
		}
		return
	}
	segs << EncodeSegment{
		text:          text
		allow_special: allow_special
	}
}

pub fn format_reasoning_instructions(enable_thinking bool, reasoning_effort string) string {
	if !enable_thinking {
		return ''
	}
	effort := reasoning_effort.trim_space().to_lower()
	if effort == 'low' {
		return 'Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.'
	}
	if effort == 'high' || effort == 'xhigh' {
		return 'Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.'
	}
	return ''
}

// Structured chat renderer returning EncodeSegment slices so untrusted user/tool/assistant
// text is encoded with `allow_special: false` and can NEVER inject `<|im_end|>`,
// `<|im_start|>`, `<tool_call>`, or `<|image_pad|>`.
pub fn render_chat_segments_with_effort(msgs []ChatMessage, tools []ChatTool, enable_thinking bool, preserve_thinking bool, custom_template string, reasoning_effort string) []EncodeSegment {
	if custom_template == 'mistral_v15' {
		return render_mistral_v15_chat_segments(msgs, tools, enable_thinking, preserve_thinking,
			reasoning_effort, true)
	}
	mut segs := []EncodeSegment{cap: msgs.len * 4 + 8}
	tools_block := format_tools_declaration(tools)
	if custom_template.len > 0 && !custom_template.contains('{%') {
		mut sys_txt := ''
		mut user_txt := ''
		for m in msgs {
			if (m.role == 'system' || m.role == 'developer') && sys_txt.len == 0 {
				sys_txt = m.content
			}
			if m.role == 'user' {
				user_txt = m.content
			}
		}
		mut i := 0
		mut lit_start := 0
		for i < custom_template.len {
			if custom_template[i] == `{` && i + 1 < custom_template.len && custom_template[i + 1] == `{` {
				if close := custom_template.index_after('}}', i + 2) {
					tag := custom_template[i + 2..close].trim_space()
					if tag in ['system', 'tools', 'user', 'messages', 'enable_thinking'] {
						if i > lit_start {
							push_segment(mut segs, custom_template[lit_start..i], true)
						}
						match tag {
							'system' {
								push_segment(mut segs, sys_txt, false)
							}
							'tools' {
								push_segment(mut segs, tools_block, false)
							}
							'user' {
								push_segment(mut segs, user_txt, false)
							}
							'messages' {
								for m in msgs {
									safe_role := sanitize_chat_role(m.role)
									push_segment(mut segs, '<|im_start|>', true)
									push_segment(mut segs, safe_role, false)
									push_segment(mut segs, '\n', true)
									push_segment(mut segs, m.content, false)
									push_segment(mut segs, '<|im_end|>\n', true)
								}
							}
							'enable_thinking' {
								push_segment(mut segs, if enable_thinking { 'true' } else { 'false' }, true)
							}
							else {}
						}
						i = close + 2
						lit_start = i
						continue
					}
				}
			}
			i++
		}
		if lit_start < custom_template.len {
			push_segment(mut segs, custom_template[lit_start..], true)
		}
		return segs
	}

	mut last_query_idx := -1
	for i := msgs.len - 1; i >= 0; i-- {
		if msgs[i].role == 'user' {
			c_trim := msgs[i].content.trim_space()
			if !(c_trim.starts_with('<tool_response>') && c_trim.ends_with('</tool_response>')) {
				last_query_idx = i
				break
			}
		}
	}

	reasoning_instructions := format_reasoning_instructions(enable_thinking, reasoning_effort)
	mut sys_parts := []string{}
	for m in msgs {
		if m.role == 'system' || m.role == 'developer' {
			trimmed_sys := m.content.trim_space()
			if trimmed_sys.len > 0 {
				sys_parts << trimmed_sys
			}
		}
	}
	sys_content := sys_parts.join('\n\n')
	if reasoning_instructions.len > 0 || tools_block.len > 0 || sys_content.len > 0 {
		push_segment(mut segs, '<|im_start|>system\n', true)
		mut wrote_sys_part := false
		if reasoning_instructions.len > 0 {
			push_segment(mut segs, reasoning_instructions, true)
			wrote_sys_part = true
		}
		if tools_block.len > 0 {
			if wrote_sys_part {
				push_segment(mut segs, '\n\n', true)
			}
			push_segment(mut segs, tools_block, false)
			wrote_sys_part = true
		}
		if sys_content.len > 0 {
			if wrote_sys_part {
				push_segment(mut segs, '\n\n', true)
			}
			push_segment(mut segs, sys_content, false)
		}
		push_segment(mut segs, '<|im_end|>\n', true)
	}

	mut i := 0
	for i < msgs.len {
		m := msgs[i]
		if m.role == 'system' || m.role == 'developer' {
			i++
			continue
		}
		if m.role == 'tool' {
			push_segment(mut segs, '<|im_start|>user', true)
			for i < msgs.len && msgs[i].role == 'tool' {
				push_segment(mut segs, '\n<tool_response>\n', true)
				push_segment(mut segs, msgs[i].content.trim_space(), false)
				push_segment(mut segs, '\n</tool_response>', true)
				i++
			}
			push_segment(mut segs, '<|im_end|>\n', true)
			continue
		}
		if m.role == 'assistant' {
			push_segment(mut segs, '<|im_start|>assistant\n', true)
			keep_think := preserve_thinking || i > last_query_idx
			mut content := m.content.trim_space()
			mut reasoning := m.reasoning_content.trim_space()
			if !keep_think {
				content = strip_think_block(content).trim_space()
				reasoning = ''
			} else if reasoning.len == 0 {
				if start_t := content.index('<think>') {
					if end_t := content.index_after('</think>', start_t + 7) {
						reasoning = content[start_t + 7..end_t].trim_space()
						prefix := content[..start_t]
						suffix := content[end_t + 8..].trim_left('\n')
						if prefix.len == 0 {
							content = suffix.trim_space()
						} else if suffix.len == 0 {
							content = prefix.trim_space()
						} else {
							content = (prefix.trim_right('\n') + '\n' + suffix).trim_space()
						}
					}
				}
			}
			if keep_think {
				push_segment(mut segs, '<think>\n', true)
				if reasoning.len > 0 {
					push_segment(mut segs, reasoning, false)
				}
				push_segment(mut segs, '\n</think>\n\n', true)
			}
			if content.len > 0 {
				push_segment(mut segs, content, false)
			}
			if m.tool_calls.len > 0 {
				for idx, tc in m.tool_calls {
					if idx == 0 {
						if content.len > 0 {
							push_segment(mut segs, '\n\n', true)
						}
					} else {
						push_segment(mut segs, '\n', true)
					}
					push_tool_call_xml_segments(mut segs, tc)
				}
			}
			push_segment(mut segs, '<|im_end|>\n', true)
			i++
			continue
		}
		eff_role := sanitize_chat_role(m.role)
		push_segment(mut segs, '<|im_start|>', true)
		push_segment(mut segs, eff_role, false)
		push_segment(mut segs, '\n', true)
		push_segment(mut segs, m.content.trim_space(), false)
		push_segment(mut segs, '<|im_end|>\n', true)
		i++
	}

	push_segment(mut segs, '<|im_start|>assistant\n', true)
	push_segment(mut segs, if enable_thinking { '<think>\n' } else { '<think>\n\n</think>\n\n' }, true)
	return segs
}

// Qwen4 Jinja-equivalent chat prompt renderer supporting tools, thinking controls,
// historical thinking stripping (`preserve_thinking`), tool_calls, and tool responses.
// Escapes literal `<|im_start|>`/`<|im_end|>` in untrusted user/tool content.
pub fn render_chat_prompt(messages []ChatMessage, tools []ChatTool, enable_thinking bool, preserve_thinking bool, custom_template string) string {
	return render_chat_prompt_with_effort(messages, tools, enable_thinking, preserve_thinking, custom_template, 'xhigh')
}

pub fn render_chat_prompt_with_effort(messages []ChatMessage, tools []ChatTool, enable_thinking bool, preserve_thinking bool, custom_template string, reasoning_effort string) string {
	if custom_template == 'mistral_v15' {
		return render_mistral_v15_chat_prompt_full(messages, tools, enable_thinking,
			preserve_thinking, reasoning_effort, true)
	}
	tools_block := escape_chat_control_tags(format_tools_declaration(tools))
	// Custom placeholder template: single-pass substitution; Jinja control tags (`{%`)
	// fall through cleanly to the built-in Qwen4 template renderer.
	if custom_template.len > 0 && !custom_template.contains('{%') {
		mut sys_txt := ''
		mut user_txt := ''
		mut conv_sb := strings.new_builder(512)
		for m in messages {
			safe_role := sanitize_chat_role(m.role)
			safe_content := escape_chat_control_tags(m.content)
			if (m.role == 'system' || m.role == 'developer') && sys_txt.len == 0 {
				sys_txt = safe_content
			}
			if m.role == 'user' {
				user_txt = safe_content
			}
			conv_sb.write_string('<|im_start|>')
			conv_sb.write_string(safe_role)
			conv_sb.write_string('\n')
			conv_sb.write_string(safe_content)
			conv_sb.write_string('<|im_end|>\n')
		}
		return render_custom_template_single_pass(custom_template, sys_txt, tools_block, user_txt, conv_sb.str(), enable_thinking)
	}

	segs := render_chat_segments_with_effort(messages, tools, enable_thinking, preserve_thinking, custom_template, reasoning_effort)
	mut total_len := 0
	for seg in segs {
		total_len += seg.text.len
	}
	mut sb := strings.new_builder(total_len + 64)
	for seg in segs {
		if seg.allow_special {
			sb.write_string(seg.text)
		} else {
			sb.write_string(escape_chat_control_tags(seg.text))
		}
	}
	return sb.str()
}
