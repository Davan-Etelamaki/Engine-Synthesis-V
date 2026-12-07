module cognition

pub struct LoopDecision {
pub:
	passes          int
	use_loop_cd     bool
	enable_thinking bool
}

pub struct ParsedToolCall {
pub:
	name string
	args map[string]string
}

pub struct StreamDelta {
pub:
	content   string
	reasoning string
	tool_call ?ParsedToolCall
}

pub struct StreamParser {
pub mut:
	buf         string
	in_think    bool
	in_tool     bool
	tool_name   string
	cur_param   string
	param_depth int
	args        map[string]string
}

pub fn route_loop_passes(enable_thinking bool, default_passes int) LoopDecision {
	if !enable_thinking {
		return LoopDecision{
			passes: 1
			use_loop_cd: false
			enable_thinking: false
		}
	}
	passes := if default_passes > 1 { default_passes } else { 2 }
	return LoopDecision{
		passes: passes
		use_loop_cd: passes >= 2
		enable_thinking: true
	}
}

pub fn is_valid_tool_boundary(tail string) bool {
	trimmed := tail.trim_space()
	return trimmed.len == 0 || trimmed.starts_with('<parameter=') || trimmed.starts_with('</function>') || trimmed.starts_with('</tool_call>')
}

pub fn (mut p StreamParser) feed(chunk string) []StreamDelta {
	p.buf += chunk
	mut out := []StreamDelta{}
	for p.buf.len > 0 {
		if !p.in_think && !p.in_tool {
			if p.buf.starts_with('<think>') {
				p.in_think = true
				p.buf = p.buf[7..]
				continue
			}
			if p.buf.starts_with('<tool_call>') {
				p.in_tool = true
				p.tool_name = ''
				p.cur_param = ''
				p.param_depth = 0
				p.args = map[string]string{}
				p.buf = p.buf[11..]
				continue
			}
			ti := p.buf.index('<think>') or { p.buf.len }
			ci := p.buf.index('<tool_call>') or { p.buf.len }
			cut := if ti < ci { ti } else { ci }
			if cut == p.buf.len {
				// Hold back possible partial tag prefix
				if p.buf.ends_with('<') || p.buf.contains('<t') {
					last_lt := p.buf.last_index('<') or { p.buf.len }
					if last_lt > 0 {
						out << StreamDelta{
							content: p.buf[..last_lt]
						}
						p.buf = p.buf[last_lt..]
					}
					break
				}
				out << StreamDelta{
					content: p.buf
				}
				p.buf = ''
				break
			}
			if cut > 0 {
				out << StreamDelta{
					content: p.buf[..cut]
				}
				p.buf = p.buf[cut..]
			}
		} else if p.in_think {
			end_i := p.buf.index('</think>') or {
				out << StreamDelta{
					reasoning: p.buf
				}
				p.buf = ''
				break
			}
			if end_i > 0 {
				out << StreamDelta{
					reasoning: p.buf[..end_i]
				}
			}
			p.in_think = false
			p.buf = p.buf[end_i + 8..]
		} else {
			// Inside <tool_call>...</tool_call>: parse <function=NAME> and <parameter=KEY>...</parameter>
			if p.tool_name.len == 0 {
				fs := p.buf.index('<function=') or { break }
				gt := p.buf.index_after('>', fs) or { break }
				p.tool_name = p.buf[fs + 10..gt].trim_space()
				p.buf = p.buf[gt + 1..]
				continue
			}
			if p.cur_param.len == 0 {
				trimmed := p.buf.trim_left(' \n\r\t')
				if trimmed.starts_with('</tool_call>') {
					p.in_tool = false
					p.buf = trimmed[12..]
					out << StreamDelta{
						tool_call: ParsedToolCall{
							name: p.tool_name
							args: p.args.clone()
						}
					}
					continue
				}
				if trimmed.starts_with('</function>') {
					p.buf = trimmed[11..]
					continue
				}
				ps := trimmed.index('<parameter=') or { break }
				gt := trimmed.index_after('>', ps) or { break }
				p.cur_param = trimmed[ps + 11..gt].trim_space()
				p.param_depth = 1
				p.buf = trimmed[gt + 1..]
				continue
			}
			// Schema-aware boundary scan for </parameter> (supports nested quoted XML)
			close_idx := find_valid_param_close(p.buf)
			if close_idx < 0 {
				break
			}
			mut val := p.buf[..close_idx]
			if val.starts_with('\n') {
				val = val[1..]
			}
			if val.ends_with('\n') {
				val = val[..val.len - 1]
			}
			p.args[p.cur_param] = val
			p.cur_param = ''
			p.param_depth = 0
			p.buf = p.buf[close_idx + 12..]
		}
	}
	return out
}

fn find_valid_param_close(s string) int {
	mut pos := 0
	mut depth := 1
	for pos < s.len {
		next_open := s.index_after('<parameter=', pos) or { s.len }
		next_close := s.index_after('</parameter>', pos) or { return -1 }
		if next_open < next_close {
			depth++
			pos = next_open + 11
			continue
		}
		if depth > 1 {
			depth--
			pos = next_close + 12
			continue
		}
		tail := s[next_close + 12..]
		if tail.trim_space().len == 0 && !s.contains('</tool_call>') && !s.contains('</function>') {
			return -1
		}
		if is_valid_tool_boundary(tail) {
			return next_close
		}
		pos = next_close + 12
	}
	return -1
}
