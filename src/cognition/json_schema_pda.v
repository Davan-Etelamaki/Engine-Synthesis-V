module cognition

import json2
import math
import strings

const json_schema_max_object_properties = 256
const json_schema_max_min_items = 64

// NumBounds encodes numeric JSON Schema constraints for PDA/runtime validation.
pub struct NumBounds {
pub:
	has_min      bool
	minimum      f64
	has_max      bool
	maximum      f64
	has_excl_min bool
	excl_minimum f64
	has_excl_max bool
	excl_maximum f64
	has_mult     bool
	multiple_of  f64
	is_integer   bool
}

pub fn validate_num_bounds(val f64, b NumBounds) bool {
	if math.is_nan(val) || math.is_inf(val, 0) {
		return false
	}
	if b.is_integer && math.floor(val) != val {
		return false
	}
	if b.has_min && val < b.minimum {
		return false
	}
	if b.has_max && val > b.maximum {
		return false
	}
	if b.has_excl_min && val <= b.excl_minimum {
		return false
	}
	if b.has_excl_max && val >= b.excl_maximum {
		return false
	}
	if b.has_mult && b.multiple_of > 0.0 {
		q := math.round(val / b.multiple_of)
		eps := 1e-9 * math.min(1.0, math.abs(b.multiple_of))
		if math.abs(val - q * b.multiple_of) > eps {
			return false
		}
	}
	return true
}

fn json_any_to_f64(a json2.Any) ?f64 {
	return match a {
		i8 { f64(a) }
		i16 { f64(a) }
		int { f64(a) }
		i64 { f64(a) }
		u8 { f64(a) }
		u16 { f64(a) }
		u32 { f64(a) }
		u64 { f64(a) }
		f32 { f64(a) }
		f64 { a }
		else { none }
	}
}

fn json_any_to_int(a json2.Any) ?int {
	return match a {
		int { a }
		i64 { int(a) }
		f64 { int(a) }
		else { none }
	}
}

fn parse_finite_schema_bound(node map[string]json2.Any, key string) !(bool, f64) {
	v := node[key] or { return false, 0.0 }
	f := json_any_exact_numeric_f64(v) or {
		return error('json_schema_pda: numeric bound `${key}` must be a number')
	}
	if math.is_nan(f) || math.is_inf(f, 0) {
		return error('json_schema_pda: numeric bound `${key}` must be finite')
	}
	return true, f
}

fn extract_num_bounds(node map[string]json2.Any, is_int bool) !NumBounds {
	has_min, min_v := parse_finite_schema_bound(node, 'minimum')!
	has_max, max_v := parse_finite_schema_bound(node, 'maximum')!
	has_emin, emin_v := parse_finite_schema_bound(node, 'exclusiveMinimum')!
	has_emax, emax_v := parse_finite_schema_bound(node, 'exclusiveMaximum')!
	has_mult, mult_v := parse_finite_schema_bound(node, 'multipleOf')!
	if has_mult && mult_v <= 0.0 {
		return error('json_schema_pda: multipleOf must be > 0, got ${mult_v}')
	}
	return NumBounds{
		has_min:      has_min
		minimum:      min_v
		has_max:      has_max
		maximum:      max_v
		has_excl_min: has_emin
		excl_minimum: emin_v
		has_excl_max: has_emax
		excl_maximum: emax_v
		has_mult:     has_mult
		multiple_of:  mult_v
		is_integer:   is_int
	}
}

fn gbnf_escape_literal(s string) string {
	mut sb := strings.new_builder(s.len + 4)
	sb.write_u8(`"`)
	for i := 0; i < s.len; i++ {
		ch := s[i]
		match ch {
			`"` {
				sb.write_string('\\"')
			}
			`\\` {
				sb.write_string('\\\\')
			}
			`\n` {
				sb.write_string('\\n')
			}
			`\r` {
				sb.write_string('\\r')
			}
			`\t` {
				sb.write_string('\\t')
			}
			else {
				if ch < 0x20 || ch == 0x7f {
					sb.write_string('\\x${ch:02x}')
				} else {
					sb.write_u8(ch)
				}
			}
		}
	}
	sb.write_u8(`"`)
	return sb.str()
}

struct JsonSchemaGbnfCompiler {
	root map[string]json2.Any
mut:
	rules       []string
	ref_names   map[string]string
	bounds_map  map[string]NumBounds
	seq         int
	union_depth int
}

fn (mut c JsonSchemaGbnfCompiler) next_rule_name(prefix string) string {
	c.seq++
	return '${prefix}_${c.seq}'
}

fn (mut c JsonSchemaGbnfCompiler) emit_base_rules() {
	c.rules << 'ws ::= [ \\t\\n\\r]*'
	c.rules << 'json_str ::= "\\"" ([^"\\\\\\x00-\\x1f] | "\\\\" (["\\\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]))* "\\""'
	c.rules << 'json_int ::= "-"? ("0" | [1-9] [0-9]*)'
	c.rules << 'json_int_nonneg ::= "0" | [1-9] [0-9]*'
	c.rules << 'json_num ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?'
	c.rules << 'json_num_nonneg ::= ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?'
	c.rules << 'json_bool ::= "true" | "false"'
	c.rules << 'json_null ::= "null"'
	c.rules << 'json_val ::= json_str | json_num | json_bool | json_null | json_obj | json_arr'
	c.rules << 'json_kv ::= json_str ws ":" ws json_val'
	c.rules << 'json_obj ::= "{" ws (json_kv (ws "," ws json_kv)*)? ws "}"'
	c.rules << 'json_arr ::= "[" ws (json_val (ws "," ws json_val)*)? ws "]"'
}

fn merge_schema_fields_into(mut merged map[string]json2.Any, mut merged_props map[string]json2.Any, mut merged_req []json2.Any, mut seen_req map[string]bool, node map[string]json2.Any) {
	for k, v in node {
		if k == r'$ref' || k == 'allOf' {
			continue
		}
		if k == 'properties' && v is map[string]json2.Any {
			for pk, pv in v as map[string]json2.Any {
				merged_props[pk] = pv
			}
		} else if k == 'required' && v is []json2.Any {
			for r in v as []json2.Any {
				rs := r.str()
				if !seen_req[rs] {
					seen_req[rs] = true
					merged_req << r
				}
			}
		} else {
			merged[k] = v
		}
	}
}

fn (mut c JsonSchemaGbnfCompiler) merge_all_of(branches []json2.Any, depth int, mut active_refs map[string]bool) !map[string]json2.Any {
	if depth > 32 {
		return error('json_schema_pda: allOf nesting depth exceeded (max 32)')
	}
	mut merged := map[string]json2.Any{}
	mut merged_props := map[string]json2.Any{}
	mut merged_req := []json2.Any{}
	mut seen_req := map[string]bool{}
	for br in branches {
		if br !is map[string]json2.Any {
			return error('json_schema_pda: allOf branch must be a JSON object')
		}
		raw_branch := br as map[string]json2.Any
		mut ref_key := ''
		if ref_any := raw_branch[r'$ref'] {
			if ref_any !is string {
				return error('json_schema_pda: $$ref must be a string')
			}
			ref_key = ref_any.str().trim_space()
			if active_refs[ref_key] {
				return error('json_schema_pda: cyclic $$ref `${ref_key}` in allOf')
			}
			resolved := resolve_schema_ref_checked(c.root, ref_key)!
			active_refs[ref_key] = true
			if sub_all := resolved['allOf'] {
				if sub_all !is []json2.Any {
					active_refs.delete(ref_key)
					return error('json_schema_pda: allOf must be an array')
				}
				sub_merged := c.merge_all_of(sub_all as []json2.Any, depth + 1, mut active_refs) or {
					active_refs.delete(ref_key)
					return err
				}
				merge_schema_fields_into(mut merged, mut merged_props, mut merged_req, mut
					seen_req, sub_merged)
			}
			merge_schema_fields_into(mut merged, mut merged_props, mut merged_req, mut seen_req,
				resolved)
			active_refs.delete(ref_key)
		}
		if sub_any := raw_branch['allOf'] {
			if sub_any !is []json2.Any {
				return error('json_schema_pda: allOf must be an array')
			}
			sub_merged := c.merge_all_of(sub_any as []json2.Any, depth + 1, mut active_refs)!
			merge_schema_fields_into(mut merged, mut merged_props, mut merged_req, mut seen_req,
				sub_merged)
		}
		merge_schema_fields_into(mut merged, mut merged_props, mut merged_req, mut seen_req,
			raw_branch)
	}
	if merged_props.len > 0 {
		merged['type'] = json2.Any('object')
		merged['properties'] = json2.Any(merged_props)
	}
	if merged_req.len > 0 {
		merged['required'] = json2.Any(merged_req)
	}
	return merged
}

fn (mut c JsonSchemaGbnfCompiler) compile_node(node map[string]json2.Any, path string, depth int) !string {
	if depth > 32 {
		return error('json_schema_pda: nesting depth exceeded (max 32)')
	}
	// Validate numeric bound keywords fail-closed once per node and reuse for integer/number.
	node_nb := extract_num_bounds(node, false)!
	// 1. $ref with cycle-safe named rule memoization
	if ref_any := node[r'$ref'] {
		if ref_any !is string {
			return error('json_schema_pda: $$ref must be a string')
		}
		ref_s := ref_any.str().trim_space()
		if existing := c.ref_names[ref_s] {
			return existing
		}
		resolved := resolve_schema_ref_checked(c.root, ref_s)!
		rname := c.next_rule_name('ref')
		c.ref_names[ref_s] = rname
		target := c.compile_node(resolved, path, depth + 1)!
		c.rules << '${rname} ::= ${target}'
		return rname
	}
	// 2. allOf (preserving sibling properties/required on the outer node)
	if all_any := node['allOf'] {
		if all_any !is []json2.Any {
			return error('json_schema_pda: allOf must be an array')
		}
		mut branches := (all_any as []json2.Any).clone()
		mut siblings := map[string]json2.Any{}
		for k, v in node {
			if k != 'allOf' {
				siblings[k] = v
			}
		}
		if siblings.len > 0 {
			branches << json2.Any(siblings)
		}
		mut active_refs := map[string]bool{}
		merged := c.merge_all_of(branches, depth + 1, mut active_refs)!
		return c.compile_node(merged, path, depth + 1)
	}
	// 3. oneOf / anyOf (union branches never overwrite shared bounds_map[path])
	for union_k in ['oneOf', 'anyOf'] {
		if u_any := node[union_k] {
			if u_any is []json2.Any {
				branches := u_any as []json2.Any
				if branches.len > 0 {
					mut alts := []string{cap: branches.len}
					c.union_depth++
					for bi, br in branches {
						if br is map[string]json2.Any {
							alt_rule := c.compile_node(br as map[string]json2.Any, '${path}[${bi}]',
								depth + 1) or {
								c.union_depth--
								return err
							}
							alts << alt_rule
						}
					}
					c.union_depth--
					if alts.len > 0 {
						rname := c.next_rule_name('union')
						c.rules << '${rname} ::= ' + alts.join(' | ')
						return rname
					}
				}
			}
		}
	}
	// 4. const
	if cv := node['const'] {
		rname := c.next_rule_name('const')
		lit := match cv {
			string { json_quote_str(cv) }
			else { cv.json_str() }
		}
		c.rules << '${rname} ::= ${gbnf_escape_literal(lit)}'
		return rname
	}
	// 5. enum
	if ev_any := node['enum'] {
		if ev_any is []json2.Any {
			evs := ev_any as []json2.Any
			if evs.len > 0 {
				mut alts := []string{cap: evs.len}
				for ev in evs {
					lit := match ev {
						string { json_quote_str(ev) }
						else { ev.json_str() }
					}
					alts << gbnf_escape_literal(lit)
				}
				rname := c.next_rule_name('enum')
				c.rules << '${rname} ::= ' + alts.join(' | ')
				return rname
			}
		}
	}
	// 6. type array (e.g. ["string", "null"])
	mut type_str := ''
	if t_any := node['type'] {
		match t_any {
			string {
				type_str = t_any.trim_space().to_lower()
			}
			[]json2.Any {
				if t_any.len > 1 {
					mut alts := []string{cap: t_any.len}
					c.union_depth++
					for item in t_any {
						mut sub := node.clone()
						sub['type'] = item
						alt_rule := c.compile_node(sub, path, depth + 1) or {
							c.union_depth--
							return err
						}
						alts << alt_rule
					}
					c.union_depth--
					rname := c.next_rule_name('types')
					c.rules << '${rname} ::= ' + alts.join(' | ')
					return rname
				} else if t_any.len == 1 {
					type_str = t_any[0].str().trim_space().to_lower()
				}
			}
			else {}
		}
	}
	if type_str.len == 0 {
		if 'properties' in node {
			type_str = 'object'
		} else if 'items' in node {
			type_str = 'array'
		}
	}

	match type_str {
		'string' {
			return 'json_str'
		}
		'boolean' {
			return 'json_bool'
		}
		'null' {
			return 'json_null'
		}
		'integer' {
			nb := NumBounds{
				...node_nb
				is_integer: true
			}
			if c.union_depth == 0
				&& (nb.has_min || nb.has_max || nb.has_excl_min || nb.has_excl_max || nb.has_mult) {
				c.bounds_map[path] = nb
			}
			if (nb.has_min && nb.minimum >= 0.0) || (nb.has_excl_min && nb.excl_minimum >= 0.0) {
				return 'json_int_nonneg'
			}
			return 'json_int'
		}
		'number' {
			nb := node_nb
			if c.union_depth == 0
				&& (nb.has_min || nb.has_max || nb.has_excl_min || nb.has_excl_max || nb.has_mult) {
				c.bounds_map[path] = nb
			}
			if (nb.has_min && nb.minimum >= 0.0) || (nb.has_excl_min && nb.excl_minimum >= 0.0) {
				return 'json_num_nonneg'
			}
			return 'json_num'
		}
		'array' {
			mut item_rule := 'json_val'
			if items_any := node['items'] {
				if items_any is map[string]json2.Any {
					item_rule = c.compile_node(items_any as map[string]json2.Any, '${path}[]',
						depth + 1)!
				}
			}
			mut min_items := 0
			if mi := node['minItems'] {
				min_items = json_any_exact_nonneg_int(mi)!
				if min_items > json_schema_max_min_items {
					return error('json_schema_pda: minItems ${min_items} exceeds max ${json_schema_max_min_items}')
				}
			}
			mut max_items := -1
			if ma := node['maxItems'] {
				max_items = json_any_exact_nonneg_int(ma)!
			}
			if max_items >= 0 && min_items > max_items {
				return error('json_schema_pda: minItems ${min_items} exceeds maxItems ${max_items}')
			}
			rname := c.next_rule_name('arr')
			if min_items == 0 && max_items < 0 {
				c.rules << '${rname} ::= "[" ws (${item_rule} (ws "," ws ${item_rule})*)? ws "]"'
			} else if max_items >= 0 && max_items <= 16 {
				mut alts := []string{}
				for cnt := min_items; cnt <= max_items; cnt++ {
					if cnt == 0 {
						alts << '"[" ws "]"'
					} else {
						mut seq := []string{cap: cnt}
						for _ in 0 .. cnt {
							seq << item_rule
						}
						alts << '"[" ws ' + seq.join(' ws "," ws ') + ' ws "]"'
					}
				}
				if alts.len == 0 {
					alts << '"[" ws "]"'
				}
				c.rules << '${rname} ::= ' + alts.join(' | ')
			} else {
				// GBNF emits min_items prefix + unbounded tail; exact maxItems > 16 is
				// enforced fail-closed inside validate_schema_node_recursive.
				if min_items == 0 {
					c.rules << '${rname} ::= "[" ws (${item_rule} (ws "," ws ${item_rule})*)? ws "]"'
				} else {
					mut req_seq := []string{cap: min_items}
					for _ in 0 .. min_items {
						req_seq << item_rule
					}
					c.rules << '${rname} ::= "[" ws ' + req_seq.join(' ws "," ws ') +
						' (ws "," ws ${item_rule})* ws "]"'
				}
			}
			return rname
		}
		'object' {
			mut req_set := map[string]bool{}
			mut req_extra := []string{}
			if req_any := node['required'] {
				if req_any is []json2.Any {
					for r in req_any as []json2.Any {
						req_set[r.str()] = true
					}
				}
			}
			mut props := map[string]json2.Any{}
			if props_any := node['properties'] {
				if props_any !is map[string]json2.Any {
					return error('json_schema_pda: properties must be a JSON object')
				}
				props = props_any as map[string]json2.Any
			} else if req_set.len == 0 {
				return 'json_obj'
			}
			for rk, _ in req_set {
				if rk !in props {
					req_extra << rk
				}
			}
			// Canonical key ordering: required keys sorted lexicographically, then
			// optional keys sorted lexicographically, so compiled GBNF is deterministic.
			mut keys := props.keys()
			keys << req_extra
			keys.sort()
			mut req_keys := []string{}
			mut opt_keys := []string{}
			for k in keys {
				if req_set[k] {
					req_keys << k
				} else {
					opt_keys << k
				}
			}
			mut ordered := []string{cap: keys.len}
			ordered << req_keys
			ordered << opt_keys
			if ordered.len > json_schema_max_object_properties {
				return error('json_schema_pda: object has ${ordered.len} properties (max ${json_schema_max_object_properties})')
			}

			mut prop_rules := map[string]string{}
			for k in ordered {
				mut v_rule := 'json_val'
				if pv := props[k] {
					if pv is map[string]json2.Any {
						p_path := if path.len > 0 { '${path}.${k}' } else { k }
						v_rule = c.compile_node(pv as map[string]json2.Any, p_path, depth + 1)!
					}
				}
				kv_rname := c.next_rule_name('kv')
				c.rules << '${kv_rname} ::= ${gbnf_escape_literal(json_quote_str(k))} ws ":" ws ${v_rule}'
				prop_rules[k] = kv_rname
			}
			// Check additionalProperties
			mut allow_addl := true
			mut addl_val_rule := 'json_val'
			if ap := node['additionalProperties'] {
				match ap {
					bool {
						allow_addl = ap
					}
					map[string]json2.Any {
						allow_addl = true
						addl_val_rule = c.compile_node(ap as map[string]json2.Any, '${path}.*',
							depth + 1)!
					}
					else {}
				}
			}
			// JSON Schema defaults additionalProperties to true when omitted.
			mut addl_kv_rule := ''
			if allow_addl {
				addl_kv_rule = c.next_rule_name('addl_kv')
				c.rules << '${addl_kv_rule} ::= json_str ws ":" ws ${addl_val_rule}'
			}

			rname := c.next_rule_name('obj')
			if ordered.len == 0 {
				if addl_kv_rule.len > 0 {
					c.rules << '${rname} ::= "{" ws (${addl_kv_rule} (ws "," ws ${addl_kv_rule})*)? ws "}"'
				} else {
					c.rules << '${rname} ::= "{" ws "}"'
				}
				return rname
			}
			// Build deterministic required prefix + optional suffix chain.
			mut parts := []string{}
			for i, k in req_keys {
				if i > 0 {
					parts << 'ws "," ws'
				}
				parts << prop_rules[k]
			}
			if req_keys.len > 0 {
				for k in opt_keys {
					parts << '(ws "," ws ${prop_rules[k]})?'
				}
				if addl_kv_rule.len > 0 {
					parts << '(ws "," ws ${addl_kv_rule})*'
				}
				c.rules << '${rname} ::= "{" ws ' + parts.join(' ') + ' ws "}"'
			} else {
				// All properties optional: build O(N) right-recursive suffix rules so
				// schemas with many optional properties never blow up exponentially.
				mut tail_rule := ''
				for i := opt_keys.len - 1; i >= 0; i-- {
					kr := prop_rules[opt_keys[i]]
					tr := c.next_rule_name('opt')
					if tail_rule.len == 0 {
						c.rules << '${tr} ::= ${kr}'
					} else {
						c.rules << '${tr} ::= ${kr} (ws "," ws ${tail_rule})? | ${tail_rule}'
					}
					tail_rule = tr
				}
				if addl_kv_rule.len > 0 {
					c.rules << '${rname} ::= "{" ws (${tail_rule} (ws "," ws ${addl_kv_rule})* | ${addl_kv_rule} (ws "," ws ${addl_kv_rule})*)? ws "}"'
				} else {
					c.rules << '${rname} ::= "{" ws (${tail_rule})? ws "}"'
				}
			}
			return rname
		}
		else {
			return 'json_val'
		}
	}
}

// Compile a full JSON Schema into a GBNF source string + numeric-bounds table.
pub fn compile_json_schema_to_gbnf_src_with_bounds(schema_json string) !(string, map[string]NumBounds) {
	decoded := json2.decode[json2.Any](schema_json.trim_space()) or {
		return error('json_schema_pda: invalid schema JSON: ${err}')
	}
	if decoded !is map[string]json2.Any {
		return error('json_schema_pda: schema root must be a JSON object')
	}
	root := decoded as map[string]json2.Any
	mut compiler := JsonSchemaGbnfCompiler{
		root:       root
		rules:      []string{}
		ref_names:  map[string]string{}
		bounds_map: map[string]NumBounds{}
	}
	compiler.emit_base_rules()
	root_rule := compiler.compile_node(root, '', 0)!
	compiler.rules << 'root ::= ws ${root_rule} ws'
	gbnf_src := compiler.rules.join('\n')
	_ = parse_gbnf(gbnf_src)!
	return gbnf_src, compiler.bounds_map
}

// Compile a JSON Schema into a validated GBNF source string suitable for RequestForwardExtras.grammar_src.
pub fn compile_json_schema_to_gbnf_src(schema_json string) !string {
	src, _ := compile_json_schema_to_gbnf_src_with_bounds(schema_json)!
	return src
}

// Return a canonical GBNF grammar constraining output to a valid RFC 8259 JSON object.
pub fn json_object_gbnf_src() string {
	return compile_json_schema_to_gbnf_src('{"type":"object"}') or {
		'ws ::= [ \\t\\n\\r]*\nroot ::= ws "{" ws "}" ws'
	}
}

// Compile a full JSON Schema (supporting `$ref`, `$defs`/`definitions`, `oneOf`, `anyOf`,
// `allOf`, `NumBounds`, `additionalProperties`, `minItems`/`maxItems`, `enum`, `const`)
// into a certified GBNF grammar + numeric-bounds table.
pub fn compile_json_schema_to_gbnf_with_bounds(schema_json string) !(GbnfGrammar, map[string]NumBounds) {
	gbnf_src, bounds := compile_json_schema_to_gbnf_src_with_bounds(schema_json)!
	grammar := parse_gbnf(gbnf_src)!
	return grammar, bounds
}

pub fn compile_json_schema_to_gbnf(schema_json string) !GbnfGrammar {
	g, _ := compile_json_schema_to_gbnf_with_bounds(schema_json)!
	return g
}

// ===== AfterThinkGrammarGate & JsonSchemaPda (D3-08 + D3-09) =====

pub struct JsonSchemaPda {
pub:
	grammar     GbnfGrammar
	bounds_map  map[string]NumBounds
	schema_json string
	after_think bool
pub mut:
	state            GbnfState
	grammar_active   bool
	think_buf        string
	in_think         bool
	accumulated_json string
	starvation_guard GrammarStarvationGuard
}

pub fn new_json_schema_pda(schema_json string, after_think bool) !JsonSchemaPda {
	g, bounds := compile_json_schema_to_gbnf_with_bounds(schema_json)!
	return JsonSchemaPda{
		grammar:          g
		bounds_map:       bounds
		schema_json:      schema_json
		after_think:      after_think
		state:            g.new_state()
		grammar_active:   !after_think
		starvation_guard: new_grammar_starvation_guard(16)
	}
}

// Feed generated text through the `after_think` gate and into the JSON Schema PDA.
// While `after_think` is true and `</think>` has not closed, bytes pass through
// unconstrained; the instant `</think>` completes (or non-think JSON begins),
// the grammar activates and enforces all bytes thereafter.
pub fn (mut p JsonSchemaPda) feed_text(chunk string) bool {
	if p.grammar_active {
		mut probe := p.state
		for i := 0; i < chunk.len; i++ {
			nxt := p.grammar.advance_byte(probe, chunk[i]) or {
				p.starvation_guard.observe_step(false)
				return false
			}
			probe = nxt
		}
		p.state = probe
		p.accumulated_json += chunk
		p.starvation_guard.observe_step(true)
		return true
	}
	// Waiting for </think> or [/THINK] or direct JSON start.
	p.think_buf += chunk
	if !p.in_think {
		trimmed := p.think_buf.trim_left(' \t\r\n')
		if trimmed.len == 0 {
			return true
		}
		if trimmed.starts_with('<think>') || trimmed.starts_with('[THINK]') {
			p.in_think = true
		} else if '<think>'.starts_with(trimmed) || '[THINK]'.starts_with(trimmed) {
			return true
		} else {
			// Model skipped <think>/[THINK] and started emitting answer directly -> activate immediately.
			p.grammar_active = true
			rem := p.think_buf
			p.think_buf = ''
			return p.feed_text(rem)
		}
	}
	end_xml := p.think_buf.index('</think>') or { -1 }
	end_br := p.think_buf.index('[/THINK]') or { -1 }
	end_idx := if end_xml >= 0 && (end_br < 0 || end_xml < end_br) {
		end_xml
	} else {
		end_br
	}
	if end_idx >= 0 {
		p.in_think = false
		p.grammar_active = true
		tail := p.think_buf[end_idx + 8..]
		p.think_buf = ''
		if tail.len > 0 {
			return p.feed_text(tail)
		}
	}
	return true
}

pub fn (mut p JsonSchemaPda) build_allowed_bitmask(vocab_strs []string) []u32 {
	if !p.grammar_active {
		mut all := new_vocab_bitmask(vocab_strs.len)
		all.allow_all()
		return all.words
	}
	words := p.grammar.build_allowed_bitmask(p.state, vocab_strs)
	p.starvation_guard.observe_mask_words(words)
	return words
}

pub fn (p &JsonSchemaPda) forced_bytes(max_bytes int) []u8 {
	if !p.grammar_active {
		return []u8{}
	}
	return p.grammar.forced_bytes(p.state, max_bytes)
}

pub fn (p &JsonSchemaPda) forced_tokens(vocab_strs []string, max_tokens int) []int {
	if !p.grammar_active {
		return []int{}
	}
	return p.grammar.forced_tokens(p.state, vocab_strs, max_tokens)
}

pub fn (p &JsonSchemaPda) is_complete() bool {
	return p.grammar_active && p.grammar.is_complete(p.state)
}

// JsonSchemaLookahead (D3-09): combines deterministic `gr_forced` token lookahead with
// forked speculative draft preview for lossless grammar-constrained speculative decoding.
pub struct JsonSchemaLookahead {
pub mut:
	pda JsonSchemaPda
}

pub fn new_json_schema_lookahead(schema_json string, after_think bool) !JsonSchemaLookahead {
	pda := new_json_schema_pda(schema_json, after_think)!
	return JsonSchemaLookahead{
		pda: pda
	}
}

pub fn (l &JsonSchemaLookahead) next_forced_tokens(vocab_strs []string, max_tokens int) []int {
	return l.pda.forced_tokens(vocab_strs, max_tokens)
}

pub fn (l &JsonSchemaLookahead) preview_draft(draft_ids []int, vocab_strs []string) int {
	if !l.pda.grammar_active {
		return draft_ids.len
	}
	acc, _ := l.pda.grammar.preview_draft_tokens(l.pda.state, draft_ids, vocab_strs)
	return acc
}

// ===== LaTeX escape repair & structured logprob_span (D3-08) =====

fn is_ascii_letter(ch u8) bool {
	return (ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`)
}

fn looks_like_latex_cmd(s string, slash_idx int) bool {
	if slash_idx + 1 >= s.len {
		return false
	}
	ch := s[slash_idx + 1]
	// Valid JSON escapes that could collide with LaTeX commands (\frac, \text, \theta, \times, \beta, \begin, \right, \neq):
	if ch == `f` || ch == `t` || ch == `b` || ch == `r` || ch == `n` {
		// Only treat as LaTeX when followed by a well-known LaTeX command prefix.
		rest := s[slash_idx + 1..]
		for cmd in ['frac', 'forall', 'text', 'times', 'theta', 'tau', 'to', 'triangle', 'beta',
			'begin', 'bar', 'binom', 'boxed', 'big', 'right', 'rightarrow', 'Rightarrow', 'rho',
			'neq', 'nabla', 'nu', 'not', 'natural'] {
			if rest.starts_with(cmd) {
				after := slash_idx + 1 + cmd.len
				if after >= s.len || !is_ascii_letter(s[after]) {
					return true
				}
			}
		}
		return false
	}
	// Standard JSON escapes that are never invalid JSON: \", \\, \/, \uXXXX
	if ch == `"` || ch == `\\` || ch == `/` {
		return false
	}
	if ch == `u` {
		if slash_idx + 5 < s.len && is_json_hex_digit(s[slash_idx + 2])
			&& is_json_hex_digit(s[slash_idx + 3]) && is_json_hex_digit(s[slash_idx + 4])
			&& is_json_hex_digit(s[slash_idx + 5]) {
			return false
		}
		return true
	}
	// Any other backslash escape inside JSON string (\alpha, \sqrt, \sum, \{, \}, \(, \), \[, \], \cdot, etc.) is invalid JSON!
	return true
}

// Repair unescaped LaTeX backslashes inside JSON string literals so structured math
// responses (e.g. `{"expr": "\frac{1}{2} + \alpha"}`) parse cleanly as valid RFC 8259 JSON.
pub fn repair_latex_json_escapes(raw string) string {
	mut sb := strings.new_builder(raw.len + 16)
	mut in_str := false
	mut i := 0
	for i < raw.len {
		ch := raw[i]
		if !in_str {
			sb.write_u8(ch)
			if ch == `"` {
				in_str = true
			}
			i++
			continue
		}
		if ch == `"` {
			in_str = false
			sb.write_u8(ch)
			i++
			continue
		}
		if ch == `\\` {
			if i + 1 < raw.len && raw[i + 1] == `\\` {
				// Already escaped backslash; copy both bytes verbatim.
				sb.write_string('\\\\')
				i += 2
				continue
			}
			if looks_like_latex_cmd(raw, i) {
				sb.write_string('\\\\')
				i++
				continue
			}
			// Valid JSON escape: copy backslash + next char verbatim.
			sb.write_u8(`\\`)
			if i + 1 < raw.len {
				sb.write_u8(raw[i + 1])
				i += 2
			} else {
				i++
			}
			continue
		}
		sb.write_u8(ch)
		i++
	}
	return sb.str()
}

pub struct LogprobSpan {
pub:
	field_path string
	start_byte int
	end_byte   int
	raw_value  string
}

// Extract byte-aligned value spans for every top-level field of a JSON object
// so server logprobs can be attributed to structured schema fields.
pub fn extract_structured_logprob_spans(json_str string) []LogprobSpan {
	mut spans := []LogprobSpan{}
	mut i := skip_ws_idx(json_str, 0)
	if i >= json_str.len || json_str[i] != `{` {
		return spans
	}
	i = skip_ws_idx(json_str, i + 1)
	if i < json_str.len && json_str[i] == `}` {
		return spans
	}
	mut scratch := strings.new_builder(64)
	for i < json_str.len {
		key_end := scan_json_string_end(json_str, i)
		if key_end < 0 {
			break
		}
		key := json2.decode[string](json_str[i..key_end]) or { break }
		i = skip_ws_idx(json_str, key_end)
		if i >= json_str.len || json_str[i] != `:` {
			break
		}
		val_start := skip_ws_idx(json_str, i + 1)
		val_end, ok := write_ordered_json_value(json_str, val_start, mut scratch)
		if !ok {
			break
		}
		spans << LogprobSpan{
			field_path: key
			start_byte: val_start
			end_byte:   val_end
			raw_value:  json_str[val_start..val_end]
		}
		i = skip_ws_idx(json_str, val_end)
		if i >= json_str.len || json_str[i] != `,` {
			break
		}
		i = skip_ws_idx(json_str, i + 1)
	}
	return spans
}
