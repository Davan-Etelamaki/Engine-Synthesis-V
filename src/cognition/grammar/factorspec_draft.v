module grammar

import json2

// RelationalRuleKind classifies deterministic speculative drafting constraints
// from FactorSpec (arXiv:2611.02297).
pub enum RelationalRuleKind {
	const_val
	singleton_enum
	equals_field
	prefix_of
	date_sep
}

// RelationalConstraint binds a target schema field to a deterministic literal,
// singleton enum, date separator pattern, or previously emitted source field.
pub struct RelationalConstraint {
pub:
	target_field string
	source_field string
	kind         RelationalRuleKind
	literal      string
}

// FactorSpecDrafter compiles schema constants, singleton enums, ISO date
// separators, and cross-field relational constraints into deterministic
// multi-token speculative drafts.
pub struct FactorSpecDrafter {
pub mut:
	constraints     []RelationalConstraint
	recorded_values map[string]string
	drafted_bytes   int
	drafted_chunks  int
}

pub fn new_factorspec_drafter(rules []RelationalConstraint) FactorSpecDrafter {
	return FactorSpecDrafter{
		constraints:     rules.clone()
		recorded_values: map[string]string{}
	}
}

pub const max_factorspec_constraints = 256
const max_factorspec_drafted_bytes = 64 * 1024

pub fn (mut d FactorSpecDrafter) add_constraint(rule RelationalConstraint) {
	if rule.target_field.len == 0 {
		return
	}
	if d.constraints.len >= max_factorspec_constraints {
		d.constraints.delete(0)
	}
	d.constraints << rule
}

pub fn (mut d FactorSpecDrafter) set_constraints(rules []RelationalConstraint) {
	d.constraints = rules.clone()
}

pub fn (mut d FactorSpecDrafter) clear_recorded() {
	d.recorded_values = map[string]string{}
}

// record_value stores a completed field's emitted value so downstream
// cross-field relational constraints (equals_field, prefix_of) can draft from it.
pub fn (mut d FactorSpecDrafter) record_value(field_name string, raw_value string) {
	if field_name.len == 0 {
		return
	}
	d.recorded_values[field_name] = raw_value
}

fn is_all_ascii_digits(s string) bool {
	if s.len == 0 {
		return false
	}
	for i := 0; i < s.len; i++ {
		if s[i] < `0` || s[i] > `9` {
			return false
		}
	}
	return true
}

fn unquote_if_json_string(s string) string {
	trimmed := s.trim_space()
	if is_json_string_literal(trimmed) {
		if decoded := json2.decode[string](trimmed) {
			return decoded
		}
	}
	return s
}

// draft_for_field returns the exact deterministic JSON value literal for
// `field_name` when determined by a const_val, singleton_enum, equals_field,
// or source-backed prefix_of constraint, or '' if the field requires model sampling.
pub fn (d &FactorSpecDrafter) draft_for_field(field_name string, field_type string) string {
	if field_name.len == 0 || d.constraints.len == 0
		|| d.drafted_bytes >= max_factorspec_drafted_bytes {
		return ''
	}
	for rule in d.constraints {
		if rule.target_field != field_name {
			continue
		}
		match rule.kind {
			.const_val, .singleton_enum {
				if rule.literal.len > 0 || field_type == 'string' {
					return format_value_for_json(rule.literal, field_type)
				}
			}
			.equals_field {
				if rule.source_field.len == 0 {
					continue
				}
				if src_val := d.recorded_values[rule.source_field] {
					return format_value_for_json(src_val, field_type)
				}
			}
			.prefix_of {
				if rule.source_field.len == 0 {
					continue
				}
				if src_val := d.recorded_values[rule.source_field] {
					plain := unquote_if_json_string(src_val)
					mut prefix := plain
					if rule.literal.len > 0 {
						if is_all_ascii_digits(rule.literal) {
							n := rule.literal.int()
							runes := plain.runes()
							if n >= 0 && n < runes.len {
								prefix = runes[..n].string()
							}
						} else if idx := plain.index(rule.literal) {
							prefix = plain[..idx]
						}
					}
					return format_value_for_json(prefix, field_type)
				}
			}
			.date_sep {
				// Date separators are emitted mid-field via draft_mid_field.
			}
		}
	}
	return ''
}

// draft_mid_field returns deterministic mid-field structural tokens while a
// dynamic string value is in progress (e.g. '-' separators in ISO YYYY-MM-DD dates).
pub fn (d &FactorSpecDrafter) draft_mid_field(field_name string, current_buf string) string {
	if field_name.len == 0 || d.constraints.len == 0
		|| d.drafted_bytes >= max_factorspec_drafted_bytes {
		return ''
	}
	for rule in d.constraints {
		if rule.target_field != field_name || rule.kind != .date_sep {
			continue
		}
		sep := if rule.literal.len > 0 { rule.literal } else { '-' }
		// YYYY -> YYYY-
		if current_buf.len == 4 && is_all_ascii_digits(current_buf) {
			return sep
		}
		// YYYY-MM -> YYYY-MM-
		if current_buf.len == 4 + sep.len + 2 && current_buf[4..4 + sep.len] == sep
			&& is_all_ascii_digits(current_buf[..4])
			&& is_all_ascii_digits(current_buf[4 + sep.len..]) {
			return sep
		}
	}
	return ''
}

fn extract_factorspec_from_schema_map(schema_map map[string]json2.Any) []RelationalConstraint {
	props_map := (schema_map['properties'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	mut rules := []RelationalConstraint{}
	for name, prop_any in props_map {
		pm := prop_any.as_map()
		if const_val := pm['const'] {
			rules << RelationalConstraint{
				target_field: name
				kind:         .const_val
				literal:      json_any_to_literal(const_val)
			}
			continue
		}
		if enum_any := pm['enum'] {
			arr := enum_any.as_array()
			if arr.len == 1 {
				rules << RelationalConstraint{
					target_field: name
					kind:         .singleton_enum
					literal:      json_any_to_literal(arr[0])
				}
				continue
			}
		}
		if fmt_any := pm['format'] {
			if fmt_any.str() == 'date' {
				rules << RelationalConstraint{
					target_field: name
					kind:         .date_sep
					literal:      '-'
				}
			}
		}
		if eq_any := pm['x-equals-field'] {
			src := eq_any.str()
			if src.len > 0 {
				rules << RelationalConstraint{
					target_field: name
					source_field: src
					kind:         .equals_field
				}
			}
		}
		if pfx_any := pm['x-prefix-of'] {
			src := pfx_any.str()
			if src.len > 0 {
				lit := (pm['x-prefix-length'] or { json2.Any('') }).str()
				rules << RelationalConstraint{
					target_field: name
					source_field: src
					kind:         .prefix_of
					literal:      lit
				}
			}
		}
	}
	return rules
}

// compile_factorspec_from_schema extracts FactorSpec RelationalConstraints from
// a JSON Schema, OpenAI response_format, or tool parameters payload.
pub fn compile_factorspec_from_schema(schema_json string) []RelationalConstraint {
	trimmed := schema_json.trim_space()
	if trimmed.len == 0 {
		return []RelationalConstraint{}
	}
	root := json2.decode[json2.Any](trimmed) or { return []RelationalConstraint{} }
	rm := root.as_map()
	if rf_any := rm['response_format'] {
		rf := rf_any.as_map()
		if js_any := rf['json_schema'] {
			js := js_any.as_map()
			if s_any := js['schema'] {
				return extract_factorspec_from_schema_map(s_any.as_map())
			}
		}
	}
	if js_any := rm['json_schema'] {
		js := js_any.as_map()
		if s_any := js['schema'] {
			return extract_factorspec_from_schema_map(s_any.as_map())
		}
	}
	if 'properties' in rm {
		return extract_factorspec_from_schema_map(rm)
	}
	return []RelationalConstraint{}
}
