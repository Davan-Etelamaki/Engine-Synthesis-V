module grammar

import cognition.dfa
import cognition.parser
import json2

fn (mut c DynamicTemplateController) consume_trailing_json_delims(tail string) {
	has_next_req := c.field_idx >= 0 && c.field_idx < c.active_fields.len
		&& (c.active_fields[c.field_idx].required || c.active_fields[c.field_idx].is_const())
	has_opt := c.has_remaining_optional_fields()
	for i := 0; i < tail.len; i++ {
		ch := tail[i]
		if dfa.is_json_ws(ch) {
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
	c.value_fsm = dfa.new_json_grammar_fsm()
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
			if dfa.is_json_ws(trimmed[i]) {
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
		for p < trimmed.len && dfa.is_json_ws(trimmed[p]) {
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
	for after_key < trimmed.len && dfa.is_json_ws(trimmed[after_key]) {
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
			c.value_fsm = dfa.new_json_grammar_fsm()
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
	idx, close_len := parser.find_valid_param_close_with_len(c.value_buf, true, false)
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
			if dfa.is_json_ws(ch) {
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
		if !c.value_started && dfa.is_json_ws(ch) {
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
		for i < tok_text.len && dfa.is_json_ws(tok_text[i]) {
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
		if !c.value_started && dfa.is_json_ws(ch) {
			continue
		}
		// Check if current value_buf is already a complete enum value and ch is a delimiter.
		if c.value_started && (ch == `,` || ch == `}` || ch == `]` || dfa.is_json_ws(ch)) {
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
		if !c.value_started && dfa.is_json_ws(ch) {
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
		if !c.value_started && dfa.is_json_ws(ch) {
			continue
		}
		if is_number_body_byte(ch) {
			c.value_started = true
			c.value_buf += ch.ascii_str()
			continue
		}
		if c.value_started && (ch == `,` || ch == `}` || ch == `]` || dfa.is_json_ws(ch)) {
			c.finish_dynamic_field(tok_text[i..])
			return
		}
	}
}

fn (mut c DynamicTemplateController) advance_json_container_token(tok_text string) {
	for i := 0; i < tok_text.len; i++ {
		ch := tok_text[i]
		if !c.value_fsm.started && dfa.is_json_ws(ch) {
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
	min_len := if mv := prop_map['minLength'] { mv.int() } else { 0 }
	max_len := if mv := prop_map['maxLength'] { mv.int() } else { -1 }
	pat := if pv := prop_map['pattern'] { pv.str() } else { '' }
	return TemplateField{
		name:        name
		field_type:  ftype
		required:    is_required
		nullable:    nullable
		enum_values: enum_vals
		min_length:  min_len
		max_length:  max_len
		pattern:     pat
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
