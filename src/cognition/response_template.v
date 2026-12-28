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
	min_length  int
	max_length  int = -1
	pattern     string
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

const max_dynamic_templates = 1024

pub fn (mut c DynamicTemplateController) register(tpl ResponseTemplate) {
	if tpl.name.len == 0 {
		return
	}
	if tpl.name !in c.templates && c.templates.len >= max_dynamic_templates {
		mut evict_k := ''
		for k, _ in c.templates {
			if k != c.active_name {
				evict_k = k
				break
			}
		}
		if evict_k.len > 0 {
			c.templates.delete(evict_k)
		}
	}
	c.templates[tpl.name] = tpl
}

pub fn (mut c DynamicTemplateController) register_from_json(tools_json string) int {
	parsed := parse_tools_to_templates(tools_json)
	mut added := 0
	for _, v in parsed {
		c.register(v)
		added++
	}
	trimmed := tools_json.trim_space()
	if trimmed.starts_with('{') {
		rules := compile_factorspec_from_schema(trimmed)
		if rules.len > 0 {
			c.attach_relational_constraints(rules)
		}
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
pub fn (mut c DynamicTemplateController) attach_relational_constraints(rules []RelationalConstraint) {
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

	// Track <think>/</think> and [THINK]/[/THINK] across chunks and suppress all latching inside thinking.
	// If thinking was enabled implicitly (before an opener is seen) and the model
	// directly emits `<tool_call>` or `{`, exit `in_think` immediately so latching never deadlocks.
	for {
		if c.in_think {
			if !c.think_explicit && !c.think_seen_content {
				trimmed := c.watch_buf.trim_left(' \t\r\n')
				if trimmed.len > 0 {
					if trimmed.starts_with('<think>') || trimmed.starts_with('[THINK]') {
						c.think_explicit = true
						open_xml := c.watch_buf.index('<think>') or { -1 }
						open_br := c.watch_buf.index('[THINK]') or { -1 }
						open_i := if open_xml >= 0 && (open_br < 0 || open_xml < open_br) {
							open_xml
						} else if open_br >= 0 {
							open_br
						} else {
							0
						}
						c.watch_buf = c.watch_buf[open_i + 7..]
						continue
					}
					if '<think>'.starts_with(trimmed) || '[THINK]'.starts_with(trimmed)
						|| '<tool_call>'.starts_with(trimmed) {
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
			close_xml := c.watch_buf.index('</think>') or { -1 }
			close_br := c.watch_buf.index('[/THINK]') or { -1 }
			close_idx := if close_xml >= 0 && (close_br < 0 || close_xml < close_br) {
				close_xml
			} else {
				close_br
			}
			if close_idx >= 0 {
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
		open_xml := c.watch_buf.index('<think>') or { -1 }
		open_br := c.watch_buf.index('[THINK]') or { -1 }
		open_idx := if open_xml >= 0 && (open_br < 0 || open_xml < open_br) {
			open_xml
		} else {
			open_br
		}
		if open_idx >= 0 {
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

fn format_const_for_json(f &TemplateField) string {
	return format_value_for_json(f.const_value, f.field_type)
}

fn format_const_for_xml(f &TemplateField) string {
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
pub fn (mut c DynamicTemplateController) next_speculative_draft() string {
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

fn (mut c DynamicTemplateController) enter_dynamic_field_json(mut out strings.Builder, f &TemplateField) {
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
			cval := format_const_for_json(&f)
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
		c.enter_dynamic_field_json(mut out, &f)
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
			cval := format_const_for_xml(&f)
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
