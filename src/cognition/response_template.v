module cognition

import json2
import strings

pub enum TemplateSyntax {
	json
	qwen_xml
}

pub struct TemplateField {
pub:
	name        string
	field_type  string = 'string'
	const_value string
	required    bool
	nullable    bool
	enum_values []string
}

pub fn (f &TemplateField) is_const() bool {
	return f.field_type == 'const' || f.const_value.len > 0
}

pub struct ResponseTemplate {
pub:
	name           string
	prefix_literal string
	suffix_literal string
	fields         []TemplateField
	syntax         TemplateSyntax = .json
}

pub struct DynamicTemplateController {
pub mut:
	templates             map[string]ResponseTemplate
	active                bool
	active_name           string
	active_syntax         TemplateSyntax
	active_prefix         string
	active_suffix         string
	active_fields         []TemplateField
	emitted_fields        map[string]bool
	field_idx             int
	prefix_emitted        bool
	awaiting_value        bool
	awaiting_optional_key bool
	optional_key_buf      string
	value_in_string       bool
	value_escaped         bool
	value_depth           int
	value_started         bool
	value_buf             string
	value_fsm             JsonGrammarFsm
	comma_emitted         bool
	suffix_consumed       int
	xml_need_leading_nl   bool
	complete              bool
	watch_buf             string
	in_think              bool
	think_explicit        bool
	think_seen_content    bool
	think_closed          bool
	in_tool_call          bool
	auto_activate_name    string
	pre_emitted_buf       string
	emitted_ff_bytes      int
	emitted_ff_chunks     int
	factorspec            FactorSpecDrafter
}

pub fn new_dynamic_template_controller(templates map[string]ResponseTemplate) DynamicTemplateController {
	return DynamicTemplateController{
		templates:      templates.clone()
		emitted_fields: map[string]bool{}
	}
}

pub fn (mut c DynamicTemplateController) register(tpl ResponseTemplate) {
	if tpl.name.len == 0 {
		return
	}
	c.templates[tpl.name] = tpl
}

pub fn (mut c DynamicTemplateController) register_from_json(tools_json string) int {
	parsed := parse_tools_to_templates(tools_json)
	mut added := 0
	for k, v in parsed {
		c.templates[k] = v
		added++
	}
	return added
}

pub fn (c &DynamicTemplateController) current_field() ?TemplateField {
	if !c.active || c.field_idx < 0 || c.field_idx >= c.active_fields.len {
		return none
	}
	return c.active_fields[c.field_idx]
}

// has_more_fields reports whether another REQUIRED field must still follow the current field.
pub fn (c &DynamicTemplateController) has_more_fields() bool {
	if !c.active {
		return false
	}
	for i := c.field_idx + 1; i < c.active_fields.len; i++ {
		if c.active_fields[i].required || c.active_fields[i].is_const() {
			return true
		}
	}
	return false
}

// has_remaining_optional_fields reports whether any unemitted optional fields remain.
pub fn (c &DynamicTemplateController) has_remaining_optional_fields() bool {
	if !c.active {
		return false
	}
	for i := 0; i < c.active_fields.len; i++ {
		f := c.active_fields[i]
		if !f.required && !f.is_const() && f.name !in c.emitted_fields
			&& !(c.awaiting_value && i == c.field_idx) {
			return true
		}
	}
	return false
}

pub fn (c &DynamicTemplateController) remaining_optional_fields() []TemplateField {
	mut out := []TemplateField{}
	if !c.active {
		return out
	}
	for i := 0; i < c.active_fields.len; i++ {
		f := c.active_fields[i]
		if !f.required && !f.is_const() && f.name !in c.emitted_fields {
			out << f
		}
	}
	return out
}

// Preserve all schema properties (required/const ordered first, optional preserved after).
fn select_emitted_fields(fields []TemplateField) []TemplateField {
	mut out := []TemplateField{cap: fields.len}
	for f in fields {
		if f.required || f.is_const() {
			out << f
		}
	}
	for f in fields {
		if !f.required && !f.is_const() {
			out << f
		}
	}
	return out
}

fn (mut c DynamicTemplateController) reset_activation_state() {
	c.field_idx = 0
	c.emitted_fields = map[string]bool{}
	c.prefix_emitted = false
	c.awaiting_value = false
	c.awaiting_optional_key = false
	c.optional_key_buf = ''
	c.value_in_string = false
	c.value_escaped = false
	c.value_depth = 0
	c.value_started = false
	c.value_buf = ''
	c.value_fsm = new_json_grammar_fsm()
	c.comma_emitted = false
	c.suffix_consumed = 0
	c.xml_need_leading_nl = false
	c.complete = false
	c.pre_emitted_buf = ''
	c.factorspec.clear_recorded()
}

// activate latches a registered template immediately (e.g. for response_format.json_schema).
pub fn (mut c DynamicTemplateController) activate(name string) bool {
	tpl := c.templates[name] or { return false }
	c.reset_activation_state()
	c.active = true
	c.active_name = tpl.name
	c.active_syntax = tpl.syntax
	c.active_fields = select_emitted_fields(tpl.fields)
	if tpl.syntax == .qwen_xml {
		c.active_prefix = tpl.prefix_literal
		c.active_suffix = if tpl.suffix_literal.len > 0 {
			tpl.suffix_literal
		} else {
			'</function>\n</tool_call>'
		}
	} else {
		c.active_prefix = if tpl.prefix_literal.len > 0 { tpl.prefix_literal } else { '{' }
		c.active_suffix = if tpl.suffix_literal.len > 0 { tpl.suffix_literal } else { '}' }
	}
	return true
}

pub fn (mut c DynamicTemplateController) set_thinking_enabled(enabled bool) {
	c.in_think = enabled
	c.think_explicit = false
	c.think_seen_content = false
	if enabled {
		c.think_closed = false
	}
}

pub fn (mut c DynamicTemplateController) set_auto_activate(name string) {
	c.auto_activate_name = name
}

// attach_relational_constraints configures FactorSpec (arXiv:2611.02297)
// deterministic cross-field and schema-level speculative drafting rules.
fn (mut c DynamicTemplateController) attach_relational_constraints(rules []RelationalConstraint) {
	c.factorspec.set_constraints(rules)
}

fn has_unclosed_tool_call_tag(s string) bool {
	last_open := s.last_index('<tool_call>') or { return false }
	last_close := s.last_index('</tool_call>') or { return true }
	return last_open > last_close
}

fn has_json_tool_envelope(head string) bool {
	trimmed := head.trim_right(' \t\r\n')
	if trimmed.len == 0 {
		return false
	}
	last := trimmed[trimmed.len - 1]
	if last != `{` && last != `,` {
		return false
	}
	mut depth := 0
	mut in_str := false
	mut esc := false
	for i := 0; i < trimmed.len; i++ {
		ch := trimmed[i]
		if in_str {
			if esc {
				esc = false
			} else if ch == `\\` {
				esc = true
			} else if ch == `"` {
				in_str = false
			}
			continue
		}
		if ch == `"` {
			in_str = true
		} else if ch == `{` {
			depth++
		} else if ch == `}` && depth > 0 {
			depth--
		}
	}
	return depth > 0
}

fn find_json_name_trigger(buf string, templates map[string]ResponseTemplate) (string, int, int) {
	mut pos := 0
	for pos < buf.len {
		idx := buf.index_after('"name"', pos) or { break }
		mut p := idx + 6
		for p < buf.len && is_json_ws(buf[p]) {
			p++
		}
		if p >= buf.len || buf[p] != `:` {
			pos = idx + 6
			continue
		}
		p++
		for p < buf.len && is_json_ws(buf[p]) {
			p++
		}
		if p >= buf.len || buf[p] != `"` {
			pos = p
			continue
		}
		val_start := p + 1
		mut val_end := val_start
		mut esc := false
		mut closed := false
		for val_end < buf.len {
			ch := buf[val_end]
			if esc {
				esc = false
				val_end++
				continue
			}
			if ch == `\\` {
				esc = true
				val_end++
				continue
			}
			if ch == `"` {
				closed = true
				break
			}
			val_end++
		}
		if !closed {
			break
		}
		candidate := buf[val_start..val_end]
		if candidate in templates {
			return candidate, idx, val_end + 1
		}
		pos = val_end + 1
	}
	return '', -1, -1
}

fn find_tag_trigger(buf string, open_tag string, templates map[string]ResponseTemplate) (string, int, int) {
	mut pos := 0
	for pos < buf.len {
		idx := buf.index_after(open_tag, pos) or { break }
		gt := buf.index_after('>', idx + open_tag.len) or { break }
		candidate := buf[idx + open_tag.len..gt].trim_space()
		if candidate in templates {
			return candidate, idx, gt + 1
		}
		pos = gt + 1
	}
	return '', -1, -1
}

// Trim watch_buf safely outside JSON string literals and on UTF-8 codepoint boundaries.
fn safe_trim_watch_buf(buf string, max_len int, keep_len int) string {
	if buf.len <= max_len {
		return buf
	}
	target := buf.len - keep_len
	mut in_str := false
	mut esc := false
	mut cut := -1
	for i := 0; i < buf.len; i++ {
		ch := buf[i]
		if in_str {
			if esc {
				esc = false
			} else if ch == `\\` {
				esc = true
			} else if ch == `"` {
				in_str = false
			}
			continue
		}
		if ch == `"` {
			in_str = true
			continue
		}
		if i >= target && (ch & 0xC0) != 0x80 {
			if ch == `\n` || ch == ` ` || ch == `{` || ch == `}` || ch == `<` {
				cut = i
				break
			}
			if cut < 0 {
				cut = i
			}
		}
	}
	if cut > 0 && cut < buf.len {
		return buf[cut..]
	}
	// Fallback: advance target to next UTF-8 leading byte.
	mut safe := target
	for safe < buf.len && (buf[safe] & 0xC0) == 0x80 {
		safe++
	}
	return if safe < buf.len { buf[safe..] } else { '' }
}

// on_text_emitted watches the model's generated text stream and latches a registered
// ResponseTemplate when the model selects one mid-stream via:
// - JSON: `"name": "<tpl_name>"` / `"name":"<tpl_name>"`
// - Explicit tag: `<template:<tpl_name>>`
// - Qwen4 XML tool call: `<function=<tpl_name>>`
// Returns the newly latched template name, or '' if no template was latched.
pub fn (mut c DynamicTemplateController) on_text_emitted(delta string) string {
	if delta.len == 0 {
		return ''
	}
	if c.active {
		c.advance_after_model_token(delta)
		return ''
	}
	c.watch_buf += delta

	// Track <think> / </think> across chunks and suppress all latching inside <think>.
	// If thinking was enabled implicitly (before `<think>` is seen) and the model
	// directly emits `<tool_call>` or `{`, exit `in_think` immediately so latching never deadlocks.
	for {
		if c.in_think {
			if !c.think_explicit && !c.think_seen_content {
				trimmed := c.watch_buf.trim_left(' \t\r\n')
				if trimmed.len > 0 {
					if trimmed.starts_with('<think>') {
						c.think_explicit = true
						open_i := c.watch_buf.index('<think>') or { 0 }
						c.watch_buf = c.watch_buf[open_i + 7..]
						continue
					}
					if '<think>'.starts_with(trimmed) || '<tool_call>'.starts_with(trimmed) {
						if trimmed != '<tool_call>' {
							return ''
						}
					}
					if trimmed.starts_with('<tool_call>') || trimmed.starts_with('{') {
						c.in_think = false
						c.think_closed = true
						if trimmed.starts_with('{') && c.auto_activate_name.len > 0 && !c.active {
							if c.activate(c.auto_activate_name) {
								c.pre_emitted_buf += trimmed
								c.watch_buf = ''
								return c.active_name
							}
						}
						break
					}
					c.think_seen_content = true
				}
			}
			if close_idx := c.watch_buf.index('</think>') {
				c.in_think = false
				c.think_explicit = false
				c.think_seen_content = false
				c.think_closed = true
				c.in_tool_call = false
				rem := c.watch_buf[close_idx + 8..]
				c.watch_buf = rem
				if c.auto_activate_name.len > 0 && !c.active {
					if c.activate(c.auto_activate_name) {
						tail := rem.trim_left(' \t\r\n')
						if tail.len > 0 {
							c.pre_emitted_buf += tail
						}
						c.watch_buf = ''
						return c.active_name
					}
				}
				continue
			}
			if c.watch_buf.len > 7 {
				c.watch_buf = c.watch_buf[c.watch_buf.len - 7..]
			}
			return ''
		}
		if open_idx := c.watch_buf.index('<think>') {
			c.in_think = true
			c.think_explicit = true
			c.think_seen_content = true
			c.watch_buf = c.watch_buf[open_idx + 7..]
			continue
		}
		break
	}

	c.watch_buf = safe_trim_watch_buf(c.watch_buf, 4096, 2048)

	// Process <tool_call> / </tool_call> segments in order so triggers never cross tag boundaries.
	for {
		open_tc := c.watch_buf.index('<tool_call>') or { -1 }
		close_tc := c.watch_buf.index('</tool_call>') or { -1 }
		if open_tc >= 0 && (close_tc < 0 || open_tc < close_tc) {
			c.in_tool_call = true
			c.watch_buf = c.watch_buf[open_tc + 11..]
			continue
		}

		scan_buf := if close_tc >= 0 { c.watch_buf[..close_tc] } else { c.watch_buf }

		// 1. Qwen4 native XML tool-call syntax: <function=tool_name> (only inside <tool_call>)
		if !c.in_think && c.in_tool_call {
			xml_name, _, xml_end := find_tag_trigger(scan_buf, '<function=', c.templates)
			if xml_name.len > 0 {
				tpl := c.templates[xml_name] or { return '' }
				tail := scan_buf[xml_end..]
				c.reset_activation_state()
				c.active = true
				c.active_name = tpl.name
				c.active_syntax = .qwen_xml
				c.active_fields = select_emitted_fields(tpl.fields)
				c.active_prefix = ''
				c.active_suffix = if tpl.syntax == .qwen_xml && tpl.suffix_literal.len > 0 {
					tpl.suffix_literal
				} else {
					'</function>\n</tool_call>'
				}
				c.xml_need_leading_nl = tail.len == 0
				post_nl := if tail.starts_with('\n') { tail[1..] } else { tail }
				if post_nl.len > 0 {
					c.pre_emitted_buf += post_nl
				}
				c.watch_buf = ''
				return tpl.name
			}
		}

		// 2. Explicit template selector: <template:tpl_name>
		if !c.in_think {
			tpl_tag_name, _, tpl_end := find_tag_trigger(scan_buf, '<template:', c.templates)
			if tpl_tag_name.len > 0 {
				tail := scan_buf[tpl_end..].trim_left(' \t\r\n')
				c.watch_buf = ''
				if c.activate(tpl_tag_name) {
					if tail.len > 0 {
						c.pre_emitted_buf += tail
					}
					return tpl_tag_name
				}
				return ''
			}
		}

		// 3. JSON mid-stream tool/template selection: "name": "<tpl_name>"
		if !c.in_think {
			json_name, match_start, match_end := find_json_name_trigger(scan_buf, c.templates)
			if json_name.len > 0 {
				head := scan_buf[..match_start]
				if c.in_tool_call || has_json_tool_envelope(head) {
					tpl := c.templates[json_name] or { return '' }
					tail := scan_buf[match_end..]
					c.reset_activation_state()
					c.active = true
					c.active_name = tpl.name
					c.active_syntax = .json
					c.active_fields = select_emitted_fields(tpl.fields)
					mut pfx := if tpl.prefix_literal.len > 0 {
						tpl.prefix_literal
					} else {
						',"arguments":{'
					}
					trimmed_tail := tail.trim_left(' \t\r\n')
					if trimmed_tail.starts_with(',') && pfx.starts_with(',') {
						pfx = pfx[1..]
						rest_tail := trimmed_tail[1..].trim_left(' \t\r\n')
						if rest_tail.len > 0 {
							c.pre_emitted_buf += rest_tail
						}
					} else if trimmed_tail.len > 0 {
						c.pre_emitted_buf += trimmed_tail
					}
					mut sfx := if tpl.suffix_literal.len > 0 { tpl.suffix_literal } else { '}}' }
					if (c.in_tool_call || has_unclosed_tool_call_tag(head))
						&& !sfx.ends_with('</tool_call>') {
						sfx += '</tool_call>'
					}
					c.active_prefix = pfx
					c.active_suffix = sfx
					c.watch_buf = ''
					return tpl.name
				}
			}
		}

		if close_tc >= 0 {
			c.in_tool_call = false
			c.watch_buf = c.watch_buf[close_tc + 12..]
			continue
		}
		break
	}

	return ''
}

fn is_json_string_literal(s string) bool {
	if s.len < 2 || s[0] != `"` || s[s.len - 1] != `"` {
		return false
	}
	if _ := json2.decode[string](s) {
		return true
	}
	return false
}

fn is_valid_json_literal(s string) bool {
	t := s.trim_space()
	if t.len == 0 {
		return false
	}
	if t == 'true' || t == 'false' || t == 'null' {
		return true
	}
	if is_valid_json_number_literal(t) {
		return true
	}
	if is_json_string_literal(t) {
		return true
	}
	if (t.starts_with('{') && t.ends_with('}')) || (t.starts_with('[') && t.ends_with(']')) {
		if _ := json2.decode[json2.Any](t) {
			return true
		}
	}
	return false
}

// Shared JSON/XML literal formatters (deduplicated across response_template.v and factorspec_draft.v).
fn format_value_for_json(raw_val string, field_type string) string {
	trimmed := raw_val.trim_space()
	if field_type == 'string' {
		if is_json_string_literal(trimmed) {
			return trimmed
		}
		return json2.encode(raw_val)
	}
	if is_valid_json_literal(trimmed) {
		return trimmed
	}
	return json2.encode(raw_val)
}

fn format_value_for_xml(raw_val string) string {
	trimmed := raw_val.trim_space()
	if is_json_string_literal(trimmed) {
		if decoded := json2.decode[string](trimmed) {
			return decoded
		}
	}
	return raw_val
}

fn format_const_for_json(f TemplateField) string {
	return format_value_for_json(f.const_value, f.field_type)
}

fn format_const_for_xml(f TemplateField) string {
	return format_value_for_xml(f.const_value)
}

fn (c &DynamicTemplateController) count_emitted_fields() int {
	return c.emitted_fields.len
}

// next_fast_forward_chunk returns the exact deterministic string chunk that can be
// injected immediately without running a GPU forward pass: opening prefix + keys,
// static const fields, inter-field transitions, and closing suffixes.
pub fn (mut c DynamicTemplateController) next_fast_forward_chunk() string {
	if !c.active || c.complete || c.awaiting_value || c.awaiting_optional_key {
		return ''
	}
	chunk := if c.active_syntax == .qwen_xml {
		c.next_fast_forward_xml(false)
	} else {
		c.next_fast_forward_json(false)
	}
	if chunk.len > 0 {
		c.emitted_ff_bytes += chunk.len
		c.emitted_ff_chunks++
	}
	return chunk
}

// next_speculative_draft returns deterministic FactorSpec relational/const/singleton-enum
// value drafts plus structural transitions (and mid-field date separators while awaiting
// a date value).
fn (mut c DynamicTemplateController) next_speculative_draft() string {
	if !c.active || c.complete || c.awaiting_optional_key {
		return ''
	}
	if c.awaiting_value {
		if f := c.current_field() {
			mid := c.factorspec.draft_mid_field(f.name, c.value_buf)
			if mid.len > 0 {
				c.value_buf += mid
				c.emitted_ff_bytes += mid.len
				c.emitted_ff_chunks++
				c.factorspec.drafted_bytes += mid.len
				c.factorspec.drafted_chunks++
				return mid
			}
		}
		return ''
	}
	chunk := if c.active_syntax == .qwen_xml {
		c.next_fast_forward_xml(true)
	} else {
		c.next_fast_forward_json(true)
	}
	if chunk.len > 0 {
		c.emitted_ff_bytes += chunk.len
		c.emitted_ff_chunks++
	}
	return chunk
}

fn (mut c DynamicTemplateController) enter_dynamic_field_json(mut out strings.Builder, f TemplateField) {
	c.awaiting_value = true
	c.awaiting_optional_key = false
	c.optional_key_buf = ''
	c.value_escaped = false
	c.value_depth = 0
	c.value_started = false
	c.value_buf = ''
	c.value_fsm = new_json_grammar_fsm()
	c.comma_emitted = false
	// Only pre-emit opening `"` for non-nullable plain string fields without multi-value enums.
	if f.field_type == 'string' && !f.nullable && f.enum_values.len == 0 {
		out.write_u8(`"`)
		c.value_in_string = true
	} else {
		c.value_in_string = false
	}
}

fn (mut c DynamicTemplateController) next_fast_forward_json(use_factorspec bool) string {
	mut out := strings.new_builder(64)
	if !c.prefix_emitted {
		c.prefix_emitted = true
		mut pfx := c.active_prefix
		if pfx.ends_with('"') {
			pfx = pfx[..pfx.len - 1]
		}
		out.write_string(pfx)
	}

	// Fast-forward only deterministic required/const fields; stop before optional fields
	// so the model can choose optional properties or close the object.
	for c.field_idx < c.active_fields.len {
		f := c.active_fields[c.field_idx]
		if !f.required && !f.is_const() {
			break
		}
		if c.count_emitted_fields() > 0 {
			if c.comma_emitted {
				c.comma_emitted = false
			} else {
				out.write_u8(`,`)
			}
		}
		key := escape_json_key(f.name)
		out.write_string('"${key}":')
		if f.is_const() {
			cval := format_const_for_json(f)
			out.write_string(cval)
			if c.factorspec.constraints.len > 0 {
				c.factorspec.record_value(f.name, unquote_if_json_string(cval))
			}
			c.emitted_fields[f.name] = true
			c.field_idx++
			continue
		}
		if use_factorspec && c.factorspec.constraints.len > 0 {
			draft := c.factorspec.draft_for_field(f.name, f.field_type)
			if draft.len > 0 {
				out.write_string(draft)
				c.factorspec.record_value(f.name, unquote_if_json_string(draft))
				c.factorspec.drafted_bytes += draft.len
				c.factorspec.drafted_chunks++
				c.emitted_fields[f.name] = true
				c.field_idx++
				continue
			}
		}
		c.enter_dynamic_field_json(mut out, f)
		break
	}

	if !c.awaiting_value {
		if c.has_remaining_optional_fields() && c.suffix_consumed == 0 {
			c.awaiting_optional_key = true
			c.optional_key_buf = ''
		} else {
			if c.suffix_consumed < c.active_suffix.len {
				out.write_string(c.active_suffix[c.suffix_consumed..])
			}
			if c.active_suffix.contains('</tool_call>') {
				c.in_tool_call = false
			}
			c.complete = true
			c.active = false
		}
	}

	full := out.str()
	if c.pre_emitted_buf.len == 0 {
		return full
	}
	pre := c.pre_emitted_buf.trim_left(' \t\r\n')
	c.pre_emitted_buf = ''
	if pre.len == 0 {
		return full
	}
	// Consume any already-emitted prefix of `full`, allowing JSON whitespace
	// between structural tokens and properly tracking `\"` escapes inside strings.
	mut fi := 0
	mut pi := 0
	mut in_str := false
	mut esc := false
	for pi < pre.len {
		pch := pre[pi]
		if !in_str && is_json_ws(pch) {
			pi++
			continue
		}
		if fi >= full.len {
			rest := pre[pi..]
			if (c.awaiting_value || c.awaiting_optional_key) && rest.len > 0 {
				c.advance_after_model_token(rest)
			}
			return ''
		}
		if pch != full[fi] {
			c.active = false
			c.awaiting_value = false
			c.awaiting_optional_key = false
			return ''
		}
		if in_str {
			if esc {
				esc = false
			} else if pch == `\\` {
				esc = true
			} else if pch == `"` {
				in_str = false
			}
		} else if pch == `"` {
			in_str = true
		}
		fi++
		pi++
	}
	return full[fi..]
}

fn (mut c DynamicTemplateController) next_fast_forward_xml(use_factorspec bool) string {
	mut out := strings.new_builder(64)
	if !c.prefix_emitted {
		c.prefix_emitted = true
		if c.active_prefix.len > 0 {
			out.write_string(c.active_prefix)
		}
		if c.xml_need_leading_nl {
			out.write_u8(`\n`)
			c.xml_need_leading_nl = false
		}
	} else if c.xml_need_leading_nl {
		out.write_u8(`\n`)
		c.xml_need_leading_nl = false
	}

	for c.field_idx < c.active_fields.len {
		f := c.active_fields[c.field_idx]
		if !f.required && !f.is_const() {
			// Yield to the model so it may emit any optional <parameter=...> tags and close </function></tool_call>.
			c.active = false
			c.awaiting_value = false
			return out.str()
		}
		out.write_string('<parameter=${f.name}>\n')
		if f.is_const() {
			cval := format_const_for_xml(f)
			out.write_string(cval)
			out.write_string('\n</parameter>\n')
			if c.factorspec.constraints.len > 0 {
				c.factorspec.record_value(f.name, cval)
			}
			c.emitted_fields[f.name] = true
			c.field_idx++
			continue
		}
		if use_factorspec && c.factorspec.constraints.len > 0 {
			draft := c.factorspec.draft_for_field(f.name, f.field_type)
			if draft.len > 0 {
				xml_val := format_value_for_xml(draft)
				out.write_string(xml_val)
				out.write_string('\n</parameter>\n')
				c.factorspec.record_value(f.name, xml_val)
				c.factorspec.drafted_bytes += xml_val.len
				c.factorspec.drafted_chunks++
				c.emitted_fields[f.name] = true
				c.field_idx++
				continue
			}
		}
		c.awaiting_value = true
		c.value_buf = ''
		break
	}

	if !c.awaiting_value && c.field_idx >= c.active_fields.len {
		if c.has_remaining_optional_fields() {
			// Yield to the model so it may emit any optional <parameter=...> tags and close </function></tool_call>.
			c.active = false
			return out.str()
		}
		if c.suffix_consumed < c.active_suffix.len {
			out.write_string(c.active_suffix[c.suffix_consumed..])
		}
		if c.active_suffix.contains('</tool_call>') {
			c.in_tool_call = false
		}
		c.complete = true
		c.active = false
	}

	full := out.str()
	if c.pre_emitted_buf.len == 0 {
		return full
	}
	pre := c.pre_emitted_buf
	c.pre_emitted_buf = ''
	pre_trim := pre.trim_left(' \t\r\n')
	if pre_trim.len == 0 {
		return if pre.len > 0 { full.trim_left('\n') } else { full }
	}
	full_trim := full.trim_left(' \t\r\n')
	if full_trim.starts_with(pre_trim) {
		return full_trim[pre_trim.len..]
	}
	if pre_trim.starts_with(full_trim) {
		rest := pre_trim[full_trim.len..]
		if c.awaiting_value && rest.len > 0 {
			c.advance_after_model_token(rest)
		}
		return ''
	}
	// Pre-emitted XML diverged from the expected deterministic tag (e.g. model chose
	// a different parameter name/order or closed </function>): disarm instead of
	// injecting a colliding <parameter=...> tag.
	c.active = false
	c.awaiting_value = false
	c.awaiting_optional_key = false
	return ''
}

// close_current_xml_parameter closes the active Qwen4 XML parameter by emitting
// `\n</parameter>\n` followed by any immediately deterministic next-parameter / closing chunk.
pub fn (mut c DynamicTemplateController) close_current_xml_parameter() string {
	if !c.active || c.active_syntax != .qwen_xml || !c.awaiting_value {
		return ''
	}
	c.xml_need_leading_nl = false
	c.finish_dynamic_field('')
	mut chunk := '\n</parameter>\n'
	next_ff := c.next_fast_forward_chunk()
	chunk += next_ff
	c.emitted_ff_bytes += '\n</parameter>\n'.len
	return chunk
}

fn (mut c DynamicTemplateController) consume_trailing_json_delims(tail string) {
	has_next_req := c.field_idx >= 0 && c.field_idx < c.active_fields.len
		&& (c.active_fields[c.field_idx].required || c.active_fields[c.field_idx].is_const())
	has_opt := c.has_remaining_optional_fields()
	for i := 0; i < tail.len; i++ {
		ch := tail[i]
		if is_json_ws(ch) {
			continue
		}
		if ch == `,` && (has_next_req || has_opt) && !c.comma_emitted {
			c.comma_emitted = true
			continue
		}
		if has_next_req {
			c.pre_emitted_buf += tail[i..]
			return
		}
		if c.suffix_consumed < c.active_suffix.len && ch == c.active_suffix[c.suffix_consumed] {
			c.suffix_consumed++
			continue
		}
		if has_opt {
			c.awaiting_optional_key = true
			c.advance_optional_key_token(tail[i..])
			return
		}
	}
	if !has_next_req && c.suffix_consumed >= c.active_suffix.len && c.active_suffix.len > 0 {
		if c.active_suffix.contains('</tool_call>') {
			c.in_tool_call = false
		}
		c.complete = true
		c.active = false
	}
}

fn (mut c DynamicTemplateController) finish_dynamic_field(tail string) {
	if c.field_idx >= 0 && c.field_idx < c.active_fields.len {
		f := c.active_fields[c.field_idx]
		c.emitted_fields[f.name] = true
		if c.factorspec.constraints.len > 0 {
			mut recorded := c.value_buf
			if c.active_syntax == .json && f.field_type == 'string' && !f.nullable
				&& f.enum_values.len == 0 {
				if decoded := json2.decode[string]('"' + c.value_buf + '"') {
					recorded = decoded
				}
			} else if c.active_syntax == .json && is_json_string_literal(c.value_buf.trim_space()) {
				if decoded := json2.decode[string](c.value_buf.trim_space()) {
					recorded = decoded
				}
			}
			c.factorspec.record_value(f.name, recorded)
		}
	}
	c.awaiting_value = false
	c.value_in_string = false
	c.value_escaped = false
	c.value_depth = 0
	c.value_started = false
	c.value_buf = ''
	c.value_fsm = new_json_grammar_fsm()
	// Advance field_idx to the next unemitted required/const field (or past required fields).
	mut next_idx := c.active_fields.len
	for i := 0; i < c.active_fields.len; i++ {
		f := c.active_fields[i]
		if (f.required || f.is_const()) && f.name !in c.emitted_fields {
			next_idx = i
			break
		}
	}
	c.field_idx = next_idx
	if c.active_syntax == .json && tail.len > 0 {
		c.consume_trailing_json_delims(tail)
	}
}

fn (mut c DynamicTemplateController) advance_optional_key_token(tok_text string) {
	c.optional_key_buf += tok_text
	trimmed := c.optional_key_buf.trim_left(' \t\r\n')
	if trimmed.len == 0 {
		return
	}
	// Case 1: Model closes the JSON object (e.g. `}` or `}}`).
	if c.suffix_consumed < c.active_suffix.len && trimmed[0] == c.active_suffix[c.suffix_consumed] {
		mut i := 0
		for i < trimmed.len && c.suffix_consumed < c.active_suffix.len {
			if is_json_ws(trimmed[i]) {
				i++
				continue
			}
			if trimmed[i] == c.active_suffix[c.suffix_consumed] {
				c.suffix_consumed++
				i++
			} else {
				break
			}
		}
		c.awaiting_optional_key = false
		c.optional_key_buf = ''
		if c.suffix_consumed >= c.active_suffix.len {
			if c.active_suffix.contains('</tool_call>') {
				c.in_tool_call = false
			}
			c.complete = true
			c.active = false
		}
		return
	}
	// Case 2: Model starts an optional key: optional `,` + `"key":`
	mut p := 0
	if trimmed[p] == `,` {
		c.comma_emitted = true
		p++
		for p < trimmed.len && is_json_ws(trimmed[p]) {
			p++
		}
	}
	if p >= trimmed.len || trimmed[p] != `"` {
		return
	}
	key_start := p + 1
	mut q := key_start
	mut esc := false
	mut key_end := -1
	for q < trimmed.len {
		ch := trimmed[q]
		if esc {
			esc = false
		} else if ch == `\\` {
			esc = true
		} else if ch == `"` {
			key_end = q
			break
		}
		q++
	}
	if key_end < 0 {
		return
	}
	mut after_key := key_end + 1
	for after_key < trimmed.len && is_json_ws(trimmed[after_key]) {
		after_key++
	}
	if after_key >= trimmed.len || trimmed[after_key] != `:` {
		return
	}
	key_name := trimmed[key_start..key_end]
	rest := trimmed[after_key + 1..]
	// Match against an unemitted optional field.
	for idx, f in c.active_fields {
		if f.name == key_name && f.name !in c.emitted_fields {
			c.field_idx = idx
			c.awaiting_optional_key = false
			c.optional_key_buf = ''
			c.awaiting_value = true
			c.value_in_string = false
			c.value_escaped = false
			c.value_depth = 0
			c.value_started = false
			c.value_buf = ''
			c.value_fsm = new_json_grammar_fsm()
			c.comma_emitted = false
			if rest.len > 0 {
				c.advance_after_model_token(rest)
			}
			return
		}
	}
}

// advance_after_model_token tracks quotes, brackets, commas, scalar delimiters, and
// XML closing tags so the controller knows immediately when the model finishes a
// dynamic field's value and can emit the next deterministic fast-forward chunk.
pub fn (mut c DynamicTemplateController) advance_after_model_token(tok_text string) {
	if !c.active || tok_text.len == 0 {
		return
	}
	if c.awaiting_optional_key {
		c.advance_optional_key_token(tok_text)
		return
	}
	if !c.awaiting_value {
		if !c.complete {
			c.pre_emitted_buf += tok_text
		}
		return
	}
	if c.field_idx < 0 || c.field_idx >= c.active_fields.len {
		return
	}
	if c.active_syntax == .qwen_xml {
		c.advance_xml_token(tok_text)
		return
	}
	f := c.active_fields[c.field_idx]
	if f.enum_values.len > 0 {
		c.advance_json_enum_token(tok_text, f.enum_values)
		return
	}
	if f.field_type == 'null' {
		c.advance_json_null_token(tok_text)
		return
	}
	if f.nullable {
		c.advance_json_nullable_token(tok_text, f.field_type)
		return
	}
	match f.field_type {
		'string' {
			c.advance_json_string_token(tok_text)
		}
		'boolean' {
			c.advance_json_boolean_token(tok_text)
		}
		'integer', 'number' {
			c.advance_json_number_token(tok_text)
		}
		'array', 'object' {
			c.advance_json_container_token(tok_text)
		}
		else {
			c.advance_json_string_token(tok_text)
		}
	}
}

fn (mut c DynamicTemplateController) advance_xml_token(tok_text string) {
	c.value_buf += tok_text
	idx, close_len := find_valid_param_close_with_len(c.value_buf, true, false)
	if idx < 0 || close_len <= 0 || idx + close_len > c.value_buf.len {
		return
	}
	tail := c.value_buf[idx + close_len..]
	c.xml_need_leading_nl = tail.len == 0
	post_nl := if tail.starts_with('\n') { tail[1..] } else { tail }
	c.value_buf = c.value_buf[..idx].trim_space()
	c.finish_dynamic_field('')
	if post_nl.len > 0 {
		c.pre_emitted_buf += post_nl
	}
}

fn (mut c DynamicTemplateController) advance_json_string_token(tok_text string) {
	for i := 0; i < tok_text.len; i++ {
		ch := tok_text[i]
		if !c.value_in_string {
			if is_json_ws(ch) {
				continue
			}
			if ch == `"` {
				c.value_in_string = true
				c.value_started = true
				continue
			}
			continue
		}
		if c.value_escaped {
			c.value_buf += ch.ascii_str()
			c.value_escaped = false
			continue
		}
		if ch == `\\` {
			c.value_buf += ch.ascii_str()
			c.value_escaped = true
			continue
		}
		if ch == `"` {
			c.value_in_string = false
			tail := if i + 1 < tok_text.len { tok_text[i + 1..] } else { '' }
			c.finish_dynamic_field(tail)
			return
		}
		c.value_buf += ch.ascii_str()
	}
}

fn (mut c DynamicTemplateController) advance_json_null_token(tok_text string) {
	for i := 0; i < tok_text.len; i++ {
		ch := tok_text[i]
		if !c.value_started && is_json_ws(ch) {
			continue
		}
		c.value_started = true
		if ch >= `a` && ch <= `z` {
			c.value_buf += ch.ascii_str()
			if c.value_buf == 'null' {
				tail := if i + 1 < tok_text.len { tok_text[i + 1..] } else { '' }
				c.finish_dynamic_field(tail)
				return
			}
		} else if c.value_buf == 'null' {
			c.finish_dynamic_field(tok_text[i..])
			return
		}
	}
}

fn (mut c DynamicTemplateController) advance_json_nullable_token(tok_text string, base_type string) {
	if !c.value_started && !c.value_in_string {
		mut i := 0
		for i < tok_text.len && is_json_ws(tok_text[i]) {
			i++
		}
		if i >= tok_text.len {
			return
		}
		rem := tok_text[i..]
		if rem[0] == `n` {
			c.advance_json_null_token(rem)
			return
		}
		if base_type == 'string' && rem[0] == `"` {
			c.value_started = true
			c.value_in_string = true
			if rem.len > 1 {
				c.advance_json_string_token(rem[1..])
			}
			return
		}
	}
	if c.value_buf.starts_with('n') && !c.value_in_string {
		c.advance_json_null_token(tok_text)
		return
	}
	match base_type {
		'string' { c.advance_json_string_token(tok_text) }
		'boolean' { c.advance_json_boolean_token(tok_text) }
		'integer', 'number' { c.advance_json_number_token(tok_text) }
		'array', 'object' { c.advance_json_container_token(tok_text) }
		else { c.advance_json_string_token(tok_text) }
	}
}

fn (mut c DynamicTemplateController) advance_json_enum_token(tok_text string, enum_vals []string) {
	for i := 0; i < tok_text.len; i++ {
		ch := tok_text[i]
		if !c.value_started && is_json_ws(ch) {
			continue
		}
		// Check if current value_buf is already a complete enum value and ch is a delimiter.
		if c.value_started && (ch == `,` || ch == `}` || ch == `]` || is_json_ws(ch)) {
			for ev in enum_vals {
				if c.value_buf == ev {
					c.finish_dynamic_field(tok_text[i..])
					return
				}
			}
		}
		c.value_started = true
		c.value_buf += ch.ascii_str()
		// If value_buf matches an enum value and NO other enum value has it as a strict prefix, finish immediately.
		mut exact := false
		mut has_longer := false
		for ev in enum_vals {
			if ev == c.value_buf {
				exact = true
			} else if ev.starts_with(c.value_buf) {
				has_longer = true
			}
		}
		if exact && !has_longer {
			tail := if i + 1 < tok_text.len { tok_text[i + 1..] } else { '' }
			c.finish_dynamic_field(tail)
			return
		}
	}
}

fn (mut c DynamicTemplateController) advance_json_boolean_token(tok_text string) {
	for i := 0; i < tok_text.len; i++ {
		ch := tok_text[i]
		if !c.value_started && is_json_ws(ch) {
			continue
		}
		c.value_started = true
		if (ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) {
			c.value_buf += ch.ascii_str()
			if c.value_buf == 'true' || c.value_buf == 'false' {
				tail := if i + 1 < tok_text.len { tok_text[i + 1..] } else { '' }
				c.finish_dynamic_field(tail)
				return
			}
		} else if c.value_buf == 'true' || c.value_buf == 'false' {
			c.finish_dynamic_field(tok_text[i..])
			return
		}
	}
}

fn is_number_body_byte(ch u8) bool {
	return (ch >= `0` && ch <= `9`) || ch == `-` || ch == `+` || ch == `.` || ch == `e`
		|| ch == `E`
}

fn (mut c DynamicTemplateController) advance_json_number_token(tok_text string) {
	for i := 0; i < tok_text.len; i++ {
		ch := tok_text[i]
		if !c.value_started && is_json_ws(ch) {
			continue
		}
		if is_number_body_byte(ch) {
			c.value_started = true
			c.value_buf += ch.ascii_str()
			continue
		}
		if c.value_started && (ch == `,` || ch == `}` || ch == `]` || is_json_ws(ch)) {
			c.finish_dynamic_field(tok_text[i..])
			return
		}
	}
}

fn (mut c DynamicTemplateController) advance_json_container_token(tok_text string) {
	for i := 0; i < tok_text.len; i++ {
		ch := tok_text[i]
		if !c.value_fsm.started && is_json_ws(ch) {
			continue
		}
		if !c.value_fsm.feed_byte(ch) {
			return
		}
		c.value_buf += ch.ascii_str()
		c.value_depth = c.value_fsm.depth
		c.value_in_string = c.value_fsm.in_string
		c.value_escaped = c.value_fsm.escaped
		c.value_started = c.value_fsm.started
		if c.value_fsm.complete() {
			tail := if i + 1 < tok_text.len { tok_text[i + 1..] } else { '' }
			c.finish_dynamic_field(tail)
			return
		}
	}
}

fn json_any_to_literal(val json2.Any) string {
	return match val {
		string {
			json2.encode(val)
		}
		bool {
			if val {
				'true'
			} else {
				'false'
			}
		}
		json2.Null {
			'null'
		}
		i8, i16, int, i64, u8, u16, u32, u64 {
			val.str()
		}
		f32, f64 {
			s := val.str()
			if s.ends_with('.0') {
				s[..s.len - 2]
			} else {
				s
			}
		}
		[]json2.Any, map[string]json2.Any {
			val.json_str()
		}
		else {
			json2.encode(val.str())
		}
	}
}

fn parse_schema_field(name string, prop_map map[string]json2.Any, is_required bool) TemplateField {
	if const_val := prop_map['const'] {
		return TemplateField{
			name:        name
			field_type:  'const'
			const_value: json_any_to_literal(const_val)
			required:    is_required
		}
	}
	mut enum_vals := []string{}
	if enum_any := prop_map['enum'] {
		enum_arr := enum_any.as_array()
		if enum_arr.len == 1 {
			return TemplateField{
				name:        name
				field_type:  'const'
				const_value: json_any_to_literal(enum_arr[0])
				required:    is_required
			}
		}
		if enum_arr.len > 1 {
			for item in enum_arr {
				enum_vals << json_any_to_literal(item)
			}
		}
	}
	mut ftype := 'string'
	mut nullable := false
	if type_any := prop_map['type'] {
		match type_any {
			string {
				if type_any == 'null' {
					ftype = 'null'
					nullable = true
				} else if type_any.len > 0 {
					ftype = type_any
				}
			}
			[]json2.Any {
				mut picked := false
				for item in type_any {
					ts := item.str()
					if ts == 'null' {
						nullable = true
					} else if ts.len > 0 && !picked {
						ftype = ts
						picked = true
					}
				}
				if !picked && nullable {
					ftype = 'null'
				}
			}
			else {}
		}
	}
	return TemplateField{
		name:        name
		field_type:  ftype
		required:    is_required
		nullable:    nullable
		enum_values: enum_vals
	}
}

fn extract_fields_from_schema(schema_map map[string]json2.Any) []TemplateField {
	props_map := (schema_map['properties'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	req_arr := (schema_map['required'] or { json2.Any([]json2.Any{}) }).as_array()
	mut fields := []TemplateField{cap: props_map.len}
	mut seen := map[string]bool{}

	for req_any in req_arr {
		k := req_any.str()
		if k.len == 0 || k in seen {
			continue
		}
		if prop_any := props_map[k] {
			fields << parse_schema_field(k, prop_any.as_map(), true)
			seen[k] = true
		}
	}
	for k, prop_any in props_map {
		if k in seen {
			continue
		}
		fields << parse_schema_field(k, prop_any.as_map(), false)
		seen[k] = true
	}
	return fields
}

fn parse_custom_template_map(tm map[string]json2.Any) ?ResponseTemplate {
	name := (tm['name'] or { json2.Any('') }).str()
	if name.len == 0 {
		return none
	}
	fields_any := tm['fields'] or { return none }
	fields_arr := fields_any.as_array()
	mut fields := []TemplateField{cap: fields_arr.len}
	for fa in fields_arr {
		fm := fa.as_map()
		fname := (fm['name'] or { json2.Any('') }).str()
		if fname.len == 0 {
			continue
		}
		ftype := (fm['field_type'] or { json2.Any('string') }).str()
		mut cval := ''
		if cv := fm['const_value'] {
			cval = match cv {
				string { cv }
				else { json_any_to_literal(cv) }
			}
		}
		req := (fm['required'] or { json2.Any(false) }).bool()
		nullable := (fm['nullable'] or { json2.Any(false) }).bool()
		fields << TemplateField{
			name:        fname
			field_type:  ftype
			const_value: cval
			required:    req
			nullable:    nullable
		}
	}
	syntax_str := (tm['syntax'] or { json2.Any('json') }).str()
	syntax := if syntax_str == 'qwen_xml' || syntax_str == 'xml' {
		TemplateSyntax.qwen_xml
	} else {
		TemplateSyntax.json
	}
	return ResponseTemplate{
		name:           name
		prefix_literal: (tm['prefix_literal'] or { json2.Any('{') }).str()
		suffix_literal: (tm['suffix_literal'] or { json2.Any('}') }).str()
		fields:         fields
		syntax:         syntax
	}
}

fn parse_tool_entry(tm map[string]json2.Any) ?ResponseTemplate {
	if custom := parse_custom_template_map(tm) {
		return custom
	}
	fn_map := if f := tm['function'] { f.as_map() } else { tm }
	name := (fn_map['name'] or { json2.Any('') }).str()
	if name.len == 0 {
		return none
	}
	params_map := (fn_map['parameters'] or {
		fn_map['input_schema'] or { json2.Any(map[string]json2.Any{}) }
	}).as_map()
	return ResponseTemplate{
		name:           name
		prefix_literal: ',"arguments":{'
		suffix_literal: '}}'
		fields:         extract_fields_from_schema(params_map)
		syntax:         .json
	}
}

fn parse_response_format_map(rf_map map[string]json2.Any) ?ResponseTemplate {
	if js_any := rf_map['json_schema'] {
		js := js_any.as_map()
		name := (js['name'] or { json2.Any('response') }).str()
		schema_map := (js['schema'] or { json2.Any(map[string]json2.Any{}) }).as_map()
		return ResponseTemplate{
			name:           if name.len > 0 { name } else { 'response' }
			prefix_literal: '{'
			suffix_literal: '}'
			fields:         extract_fields_from_schema(schema_map)
			syntax:         .json
		}
	}
	if schema_any := rf_map['schema'] {
		name := (rf_map['name'] or { rf_map['title'] or { json2.Any('response') } }).str()
		schema_map := schema_any.as_map()
		return ResponseTemplate{
			name:           if name.len > 0 { name } else { 'response' }
			prefix_literal: '{'
			suffix_literal: '}'
			fields:         extract_fields_from_schema(schema_map)
			syntax:         .json
		}
	}
	if 'properties' in rf_map {
		name := (rf_map['name'] or { rf_map['title'] or { json2.Any('response') } }).str()
		return ResponseTemplate{
			name:           if name.len > 0 { name } else { 'response' }
			prefix_literal: '{'
			suffix_literal: '}'
			fields:         extract_fields_from_schema(rf_map)
			syntax:         .json
		}
	}
	return none
}

// parse_tools_to_templates extracts ResponseTemplates from OpenAI `tools` arrays,
// `response_format` (`json_schema`), or custom `response_templates` JSON payloads.
pub fn parse_tools_to_templates(tools_json string) map[string]ResponseTemplate {
	mut out := map[string]ResponseTemplate{}
	trimmed := tools_json.trim_space()
	if trimmed.len == 0 {
		return out
	}
	root := json2.decode[json2.Any](trimmed) or { return out }
	match root {
		[]json2.Any {
			for item in root {
				if tpl := parse_tool_entry(item.as_map()) {
					out[tpl.name] = tpl
				}
			}
		}
		map[string]json2.Any {
			if tools_any := root['tools'] {
				for item in tools_any.as_array() {
					if tpl := parse_tool_entry(item.as_map()) {
						out[tpl.name] = tpl
					}
				}
			}
			if rts_any := root['response_templates'] {
				for item in rts_any.as_array() {
					if tpl := parse_custom_template_map(item.as_map()) {
						out[tpl.name] = tpl
					}
				}
			}
			if rf_any := root['response_format'] {
				if tpl := parse_response_format_map(rf_any.as_map()) {
					out[tpl.name] = tpl
				}
			}
			if tpl := parse_response_format_map(root) {
				out[tpl.name] = tpl
			} else {
				rtype := (root['type'] or { json2.Any('') }).str()
				if rtype != 'json_schema' && rtype != 'json_object' {
					if tpl := parse_tool_entry(root) {
						out[tpl.name] = tpl
					}
				}
			}
		}
		else {}
	}
	return out
}
