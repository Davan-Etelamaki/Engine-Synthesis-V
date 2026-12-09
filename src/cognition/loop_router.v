module cognition

pub struct LoopDecision {
pub:
	passes          int
	use_loop_cd     bool
	enable_thinking bool
}

// Server-default sampling = incumbent flashnext_safe profile (parity-matrix
// SG-1, 2026-12-09): temp 0.8 / top_k 40 / min_p 0.05. top_p and repetition
// left at engine values — incumbent built-ins uncaptured; definitive values
// read at flip hour (matrix §C). These are struct defaults; parse_sampler_params
// (src/server/http.v) overrides only keys present in the request.
pub struct SamplerParams {
pub mut:
	temperature        f32 = 0.8
	top_p              f32 = 0.8
	top_k              int = 40
	min_p              f32 = 0.05
	repetition_penalty f32 = 1.05
	presence_penalty   f32
	frequency_penalty  f32
	seed               i64 = -1
	max_tokens         int = 4096
	stop               []string
}

pub fn normalize_sampler_params(p SamplerParams) SamplerParams {
	mut out := p
	if out.temperature < 0.0 {
		out.temperature = 0.0
	}
	if out.top_p <= 0.0 || out.top_p > 1.0 {
		out.top_p = 1.0
	}
	if out.top_k < 0 {
		out.top_k = 0
	}
	if out.min_p < 0.0 {
		out.min_p = 0.0
	}
	if out.min_p > 1.0 {
		out.min_p = 1.0
	}
	if out.repetition_penalty <= 0.0 {
		out.repetition_penalty = 1.0
	}
	if out.max_tokens <= 0 {
		out.max_tokens = 1
	}
	return out
}

pub struct LoopCDState {
pub:
	max_passes   int = 1
	min_passes   int = 1
	delta_thresh f32 = 0.02
	conf_thresh  f32 = 0.92
pub mut:
	credits      f32
	passes_run   int
	early_exited bool
}

pub fn new_loop_cd_state(max_passes int, min_passes int, delta_thresh f32, conf_thresh f32) LoopCDState {
	mp := if max_passes > 0 { max_passes } else { 1 }
	minp := if min_passes > 0 && min_passes <= mp { min_passes } else { 1 }
	return LoopCDState{
		max_passes:   mp
		min_passes:   minp
		delta_thresh: delta_thresh
		conf_thresh:  conf_thresh
		credits:      f32(mp - 1)
	}
}

// Credit-based early-exit decision after executing `pass_idx` (0-based).
// Returns true if another recurrent loop pass should run.
pub fn (mut s LoopCDState) should_continue(pass_idx int, delta_norm f32, top_prob f32) bool {
	s.passes_run = pass_idx + 1
	if s.passes_run < s.min_passes {
		return true
	}
	if s.passes_run >= s.max_passes {
		return false
	}
	// Converged hidden state and high confidence -> exit early without spending more passes.
	if delta_norm <= s.delta_thresh && top_prob >= s.conf_thresh {
		s.early_exited = true
		return false
	}
	// Uncertain tokens keep a fraction of credit; confident/low-delta tokens burn credit faster.
	cost := if top_prob >= s.conf_thresh {
		f32(1.0)
	} else {
		f32(0.5) + (1.0 - top_prob) * f32(0.5)
	}
	s.credits -= cost
	if s.credits < 0.0 {
		s.early_exited = true
		return false
	}
	return true
}

pub struct LoopRouter {
pub:
	global_passes        int = 1
	looped_enabled       bool
	default_delta_thresh f32 = 0.02
	default_conf_thresh  f32 = 0.92
}

pub fn new_loop_router(global_passes int, looped_enabled bool) LoopRouter {
	return LoopRouter{
		global_passes:  if global_passes > 0 { global_passes } else { 1 }
		looped_enabled: looped_enabled
	}
}

// Resolve per-request loop passes (T=1/T=2+), honoring explicit request overrides over global config.
pub fn (r &LoopRouter) resolve(enable_thinking bool, req_loop_passes int, req_use_loop_cd ?bool) LoopDecision {
	if req_loop_passes > 0 {
		use_cd := req_use_loop_cd or { req_loop_passes >= 2 }
		return LoopDecision{
			passes:          req_loop_passes
			use_loop_cd:     use_cd
			enable_thinking: enable_thinking
		}
	}
	if !r.looped_enabled {
		// Non-looped checkpoints have no recurrent seam: a default enable_thinking
		// must never bump passes to 2 (tabby-style thinking-control only toggles
		// reasoning parsing, not loop iterations). Clamp to a single pass here;
		// explicit req_loop_passes>0 already returned above and stays honored.
		return LoopDecision{
			passes:          1
			use_loop_cd:     false
			enable_thinking: enable_thinking
		}
	}
	base_passes := if r.looped_enabled && r.global_passes < 2 { 2 } else { r.global_passes }
	mut dec := route_loop_passes(enable_thinking, base_passes)
	if override_cd := req_use_loop_cd {
		dec = LoopDecision{
			passes:          dec.passes
			use_loop_cd:     override_cd
			enable_thinking: dec.enable_thinking
		}
	}
	return dec
}

pub fn (r &LoopRouter) new_cd_state(dec LoopDecision) LoopCDState {
	min_p := if dec.use_loop_cd { 1 } else { dec.passes }
	return new_loop_cd_state(dec.passes, min_p, r.default_delta_thresh, r.default_conf_thresh)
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
			passes:          1
			use_loop_cd:     false
			enable_thinking: false
		}
	}
	passes := if default_passes > 1 { default_passes } else { 2 }
	return LoopDecision{
		passes:          passes
		use_loop_cd:     passes >= 2
		enable_thinking: true
	}
}

pub fn is_valid_tool_boundary(tail string) bool {
	trimmed := tail.trim_left(' \n\r\t')
	return trimmed.len == 0 || trimmed.starts_with('<parameter=')
		|| trimmed.starts_with('</function>') || trimmed.starts_with('</tool_call>')
}

@[inline]
fn is_ascii_alnum(b u8) bool {
	return (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`) || b == `_`
}

// Compute quote-nesting state at byte offset `limit` in `s`, distinguishing prose apostrophes from string quotes.
fn quote_state_at(s string, limit int) (bool, bool, bool) {
	mut in_double := false
	mut in_single := false
	mut in_backtick := false
	mut escaped := false
	for i := 0; i < limit && i < s.len; i++ {
		ch := s[i]
		if escaped {
			escaped = false
			continue
		}
		if (in_double || in_single || in_backtick) && ch == `\\` {
			escaped = true
			continue
		}
		if ch == `"` && !in_single && !in_backtick {
			in_double = !in_double
		} else if ch == `\`` && !in_double && !in_single {
			in_backtick = !in_backtick
		} else if ch == `'` && !in_double && !in_backtick {
			if in_single {
				in_single = false
			} else if i == 0 || !is_ascii_alnum(s[i - 1]) {
				// Only treat `'` as a quote delimiter when not preceded by alphanumeric (prose apostrophe).
				in_single = true
			}
		}
	}
	return in_double, in_single, in_backtick
}

// Scan for the real closing `</parameter>` tag, ignoring tags inside quoted strings,
// nested `<parameter=...>...</parameter>` blocks, or non-boundary prose.
pub fn find_valid_param_close(s string, allow_unclosed_quote bool) int {
	mut pos := 0
	mut depth := 1
	for pos < s.len {
		next_open := s.index_after('<parameter=', pos) or { s.len }
		next_close := s.index_after('</parameter>', pos) or { return -1 }
		if next_open < next_close {
			if !allow_unclosed_quote {
				in_d, in_s, in_bt := quote_state_at(s, next_open)
				if in_d || in_s || in_bt {
					pos = next_open + 11
					continue
				}
			}
			depth++
			pos = next_open + 11
			continue
		}
		if !allow_unclosed_quote {
			in_d, in_s, in_bt := quote_state_at(s, next_close)
			if in_d || in_s || in_bt {
				pos = next_close + 12
				continue
			}
		}
		if depth > 1 {
			depth--
			pos = next_close + 12
			continue
		}
		tail := s[next_close + 12..]
		trimmed_tail := tail.trim_left(' \n\r\t')
		if trimmed_tail.len == 0 && !allow_unclosed_quote {
			return -1
		}
		// If tail starts with a partial closing tag prefix like `</f` or `</t` or `<para`, hold back while streaming.
		if !allow_unclosed_quote && trimmed_tail.starts_with('<')
			&& ('</function>'.starts_with(trimmed_tail) || '</tool_call>'.starts_with(trimmed_tail)
				|| '<parameter='.starts_with(trimmed_tail)) && trimmed_tail !in [
			'</function>',
			'</tool_call>',
		]
			&& !trimmed_tail.starts_with('<parameter=') && !trimmed_tail.starts_with('</function>')
			&& !trimmed_tail.starts_with('</tool_call>') {
			return -1
		}
		if is_valid_tool_boundary(tail) {
			return next_close
		}
		pos = next_close + 12
	}
	return -1
}

// Trailing partial-tag holdback: returns split index before any `<...` prefix of `tags`, or `s.len`.
fn partial_tag_split(s string, tags []string) int {
	last_lt := s.last_index('<') or { return s.len }
	suffix := s[last_lt..]
	for tag in tags {
		if tag.starts_with(suffix) && suffix.len < tag.len {
			return last_lt
		}
	}
	return s.len
}

pub fn (mut p StreamParser) feed(chunk string) []StreamDelta {
	p.buf += chunk
	return p.drain(false)
}

pub fn (mut p StreamParser) flush() []StreamDelta {
	mut out := p.drain(true)
	if p.buf.len > 0 {
		if p.in_think {
			out << StreamDelta{
				reasoning: p.buf
			}
		} else {
			out << StreamDelta{
				content: p.buf
			}
		}
		p.buf = ''
	}
	return out
}

fn (mut p StreamParser) drain(is_eof bool) []StreamDelta {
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
				if is_eof {
					out << StreamDelta{
						content: p.buf
					}
					p.buf = ''
					break
				}
				split := partial_tag_split(p.buf, ['<think>', '<tool_call>'])
				if split < p.buf.len {
					if split > 0 {
						out << StreamDelta{
							content: p.buf[..split]
						}
						p.buf = p.buf[split..]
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
			if end_i := p.buf.index('</think>') {
				if end_i > 0 {
					out << StreamDelta{
						reasoning: p.buf[..end_i]
					}
				}
				p.in_think = false
				p.buf = p.buf[end_i + 8..]
				continue
			}
			if is_eof {
				out << StreamDelta{
					reasoning: p.buf
				}
				p.buf = ''
				break
			}
			split := partial_tag_split(p.buf, ['</think>'])
			if split < p.buf.len {
				if split > 0 {
					out << StreamDelta{
						reasoning: p.buf[..split]
					}
					p.buf = p.buf[split..]
				}
				break
			}
			out << StreamDelta{
				reasoning: p.buf
			}
			p.buf = ''
			break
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
					p.tool_name = ''
					p.args = map[string]string{}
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
			mut close_idx := find_valid_param_close(p.buf, false)
			if close_idx < 0 && is_eof {
				close_idx = find_valid_param_close(p.buf, true)
			}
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
