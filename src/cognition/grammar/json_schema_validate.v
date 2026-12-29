module grammar

import cognition.parser
import json2
import math

fn resolve_schema_ref_checked(root map[string]json2.Any, ref_s string) !map[string]json2.Any {
	trimmed := ref_s.trim_space()
	if !trimmed.starts_with('#/') {
		return error('json_schema_pda: unsupported $$ref `${trimmed}` (must start with #/)')
	}
	return parser.resolve_schema_ref(root, trimmed) or {
		return error('json_schema_pda: unresolved $$ref `${trimmed}`')
	}
}

fn json_any_is_int_variant(a json2.Any) bool {
	return match a {
		i8, i16, int, i64, u8, u16, u32, u64 { true }
		else { false }
	}
}

fn json_any_exact_int_parts(a json2.Any) ?(bool, u64) {
	return match a {
		i8 {
			v := i64(a)
			if v < 0 { true, u64(-(v + 1)) + 1 } else { false, u64(v) }
		}
		i16 {
			v := i64(a)
			if v < 0 { true, u64(-(v + 1)) + 1 } else { false, u64(v) }
		}
		int {
			v := i64(a)
			if v < 0 { true, u64(-(v + 1)) + 1 } else { false, u64(v) }
		}
		i64 {
			if a < 0 { true, u64(-(a + 1)) + 1 } else { false, u64(a) }
		}
		u8 {
			false, u64(a)
		}
		u16 {
			false, u64(a)
		}
		u32 {
			false, u64(a)
		}
		u64 {
			false, a
		}
		else {
			none
		}
	}
}

fn json_any_exact_numeric_f64(a json2.Any) ?f64 {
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

fn json_int_matches_f64(neg bool, mag u64, f f64) bool {
	if math.is_nan(f) || math.is_inf(f, 0) || math.floor(f) != f {
		return false
	}
	if f == 0.0 {
		return mag == 0
	}
	if neg {
		if f >= 0.0 || f < -9223372036854775808.0 {
			return false
		}
		return u64(-(i64(f) + 1)) + 1 == mag
	}
	if f < 0.0 || f >= 18446744073709551616.0 {
		return false
	}
	return u64(f) == mag
}

fn json_any_values_equal(a json2.Any, b json2.Any) bool {
	if a is json2.Null {
		return b is json2.Null
	}
	if a is bool {
		return if b is bool { a == b } else { false }
	}
	if a is string {
		return if b is string { a == b } else { false }
	}
	if an, am := json_any_exact_int_parts(a) {
		if bn, bm := json_any_exact_int_parts(b) {
			return an == bn && am == bm
		}
		if fb := json_any_exact_numeric_f64(b) {
			return json_int_matches_f64(an, am, fb)
		}
		return false
	}
	if bn, bm := json_any_exact_int_parts(b) {
		if fa := json_any_exact_numeric_f64(a) {
			return json_int_matches_f64(bn, bm, fa)
		}
		return false
	}
	if fa := json_any_exact_numeric_f64(a) {
		if fb := json_any_exact_numeric_f64(b) {
			if math.is_nan(fa) || math.is_nan(fb) || math.is_inf(fa, 0) || math.is_inf(fb, 0) {
				return false
			}
			return fa == fb
		}
		return false
	}
	if a is []json2.Any {
		if b !is []json2.Any {
			return false
		}
		aa := a as []json2.Any
		ba := b as []json2.Any
		if aa.len != ba.len {
			return false
		}
		for i, av in aa {
			if !json_any_values_equal(av, ba[i]) {
				return false
			}
		}
		return true
	}
	if a is map[string]json2.Any {
		if b !is map[string]json2.Any {
			return false
		}
		am := a as map[string]json2.Any
		bm := b as map[string]json2.Any
		if am.len != bm.len {
			return false
		}
		for k, av in am {
			bv := bm[k] or { return false }
			if !json_any_values_equal(av, bv) {
				return false
			}
		}
		return true
	}
	return false
}

fn json_val_matches_type(val json2.Any, typ string) bool {
	return match typ {
		'object' {
			val is map[string]json2.Any
		}
		'array' {
			val is []json2.Any
		}
		'string' {
			val is string
		}
		'boolean' {
			val is bool
		}
		'null' {
			val is json2.Null
		}
		'number' {
			if f := json_any_exact_numeric_f64(val) {
				!math.is_nan(f) && !math.is_inf(f, 0)
			} else {
				false
			}
		}
		'integer' {
			if json_any_is_int_variant(val) {
				true
			} else if f := json_any_exact_numeric_f64(val) {
				!math.is_nan(f) && !math.is_inf(f, 0) && math.floor(f) == f
			} else {
				false
			}
		}
		else {
			false
		}
	}
}

fn json_any_exact_nonneg_int(a json2.Any) !int {
	neg, mag := json_any_exact_int_parts(a) or {
		f := json_any_exact_numeric_f64(a) or {
			return error('json_schema_pda: expected non-negative integer')
		}
		if math.is_nan(f) || math.is_inf(f, 0) || f < 0.0 || math.floor(f) != f
			|| f > f64(0x7fffffff) {
			return error('json_schema_pda: invalid non-negative integer ${f}')
		}
		return int(f)
	}
	if neg || mag > u64(0x7fffffff) {
		return error('json_schema_pda: non-negative integer out of bounds')
	}
	return int(mag)
}

fn validate_bounds_recursive(val json2.Any, path string, bounds_map map[string]NumBounds) bool {
	if b := bounds_map[path] {
		if f := json_any_exact_numeric_f64(val) {
			if !validate_num_bounds(f, b) {
				return false
			}
		}
	}
	match val {
		map[string]json2.Any {
			for k, v in val {
				next_p := if path.len > 0 { '${path}.${k}' } else { k }
				if !validate_bounds_recursive(v, next_p, bounds_map) {
					return false
				}
			}
		}
		[]json2.Any {
			for el in val {
				if !validate_bounds_recursive(el, '${path}[]', bounds_map) {
					return false
				}
			}
		}
		else {}
	}
	return true
}

fn validate_schema_node_recursive(val json2.Any, node map[string]json2.Any, root map[string]json2.Any, depth int, mut active_self_refs map[string]bool) !bool {
	if depth > 64 {
		return false
	}
	// Reject malformed numeric bound keywords even when val is non-numeric.
	nb := extract_num_bounds(node, false)!
	if ref_any := node[r'$ref'] {
		if ref_any !is string {
			return false
		}
		ref_s := ref_any.str().trim_space()
		if active_self_refs[ref_s] {
			return false
		}
		target := resolve_schema_ref_checked(root, ref_s)!
		active_self_refs[ref_s] = true
		ok_ref := validate_schema_node_recursive(val, target, root, depth + 1, mut active_self_refs) or {
			active_self_refs.delete(ref_s)
			return err
		}
		active_self_refs.delete(ref_s)
		if !ok_ref {
			return false
		}
	}
	if c_val := node['const'] {
		if !json_any_values_equal(val, c_val) {
			return false
		}
	}
	if e_any := node['enum'] {
		if e_any !is []json2.Any {
			return false
		}
		mut found := false
		for ev in e_any as []json2.Any {
			if json_any_values_equal(val, ev) {
				found = true
				break
			}
		}
		if !found {
			return false
		}
	}
	if t_any := node['type'] {
		match t_any {
			string {
				if !json_val_matches_type(val, t_any) {
					return false
				}
			}
			[]json2.Any {
				mut ok_t := false
				for tv in t_any as []json2.Any {
					if tv is string && json_val_matches_type(val, tv) {
						ok_t = true
						break
					}
				}
				if !ok_t {
					return false
				}
			}
			else {
				return false
			}
		}
	}
	if all_any := node['allOf'] {
		if all_any !is []json2.Any {
			return false
		}
		for sub_any in all_any as []json2.Any {
			if sub_any !is map[string]json2.Any {
				return false
			}
			if !validate_schema_node_recursive(val, sub_any as map[string]json2.Any, root,
				depth + 1, mut active_self_refs)! {
				return false
			}
		}
	}
	if any_any := node['anyOf'] {
		if any_any !is []json2.Any {
			return false
		}
		mut ok_any := false
		for sub_any in any_any as []json2.Any {
			if sub_any !is map[string]json2.Any {
				return false
			}
			if validate_schema_node_recursive(val, sub_any as map[string]json2.Any, root,
				depth + 1, mut active_self_refs)! {
				ok_any = true
				break
			}
		}
		if !ok_any {
			return false
		}
	}
	if one_any := node['oneOf'] {
		if one_any !is []json2.Any {
			return false
		}
		mut match_cnt := 0
		for sub_any in one_any as []json2.Any {
			if sub_any !is map[string]json2.Any {
				return false
			}
			if validate_schema_node_recursive(val, sub_any as map[string]json2.Any, root,
				depth + 1, mut active_self_refs)! {
				match_cnt++
			}
		}
		if match_cnt != 1 {
			return false
		}
	}
	if f := json_any_exact_numeric_f64(val) {
		if nb.has_min || nb.has_max || nb.has_excl_min || nb.has_excl_max || nb.has_mult {
			if !validate_num_bounds(f, nb) {
				return false
			}
		}
	}
	if val is string {
		rlen := val.runes().len
		if ml_any := node['minLength'] {
			ml := json_any_exact_nonneg_int(ml_any)!
			if rlen < ml {
				return false
			}
		}
		if xl_any := node['maxLength'] {
			xl := json_any_exact_nonneg_int(xl_any)!
			if rlen > xl {
				return false
			}
		}
		if pat_any := node['pattern'] {
			if pat_any !is string {
				return false
			}
			ok_pat := regex_matches_pattern(pat_any, val)!
			if !ok_pat {
				return false
			}
		}
	}
	if val is map[string]json2.Any {
		obj := val as map[string]json2.Any
		if req_any := node['required'] {
			if req_any !is []json2.Any {
				return false
			}
			for r in req_any as []json2.Any {
				if r !is string || r !in obj {
					return false
				}
			}
		}
		mut has_props := false
		mut props := map[string]json2.Any{}
		if p_any := node['properties'] {
			if p_any !is map[string]json2.Any {
				return false
			}
			has_props = true
			props = p_any as map[string]json2.Any
			for k, pv in props {
				if k in obj {
					if pv !is map[string]json2.Any {
						return false
					}
					mut child_refs := map[string]bool{}
					if !validate_schema_node_recursive(obj[k] or { return false }, pv as map[string]json2.Any,
						root, depth + 1, mut child_refs)! {
						return false
					}
				}
			}
		}
		if ap_any := node['additionalProperties'] {
			match ap_any {
				bool {
					if !ap_any {
						for k, _ in obj {
							if !has_props || k !in props {
								return false
							}
						}
					}
				}
				map[string]json2.Any {
					ap_schema := ap_any as map[string]json2.Any
					for k, v in obj {
						if !has_props || k !in props {
							mut child_refs := map[string]bool{}
							if !validate_schema_node_recursive(v, ap_schema, root, depth + 1, mut
								child_refs)! {
								return false
							}
						}
					}
				}
				else {
					return false
				}
			}
		}
	}
	if val is []json2.Any {
		arr := val as []json2.Any
		mut min_i := -1
		mut max_i := -1
		if mi_any := node['minItems'] {
			min_i = json_any_exact_nonneg_int(mi_any)!
			if arr.len < min_i {
				return false
			}
		}
		if xi_any := node['maxItems'] {
			max_i = json_any_exact_nonneg_int(xi_any)!
			if arr.len > max_i {
				return false
			}
		}
		if min_i >= 0 && max_i >= 0 && min_i > max_i {
			return false
		}
		if it_any := node['items'] {
			if it_any !is map[string]json2.Any {
				return false
			}
			it_schema := it_any as map[string]json2.Any
			for el in arr {
				mut child_refs := map[string]bool{}
				if !validate_schema_node_recursive(el, it_schema, root, depth + 1, mut child_refs)! {
					return false
				}
			}
		}
	}
	return true
}

// Validate that the completed JSON satisfies the GBNF PDA, the full recursive
// JSON Schema constraints (including declared property types under default
// `additionalProperties: true` and recursive `pattern` constraints), and all
// `NumBounds` constraints.
pub fn (p &JsonSchemaPda) validate_complete_json() bool {
	if !p.is_complete() {
		return false
	}
	if p.schema_json.len == 0 && p.bounds_map.len == 0 {
		return true
	}
	decoded := json2.decode[json2.Any](p.accumulated_json.trim_space()) or { return false }
	if p.schema_json.len > 0 {
		schema_any := json2.decode[json2.Any](p.schema_json.trim_space()) or { return false }
		if schema_any !is map[string]json2.Any {
			return false
		}
		root := schema_any as map[string]json2.Any
		mut active_self_refs := map[string]bool{}
		ok_node := validate_schema_node_recursive(decoded, root, root, 0, mut active_self_refs) or {
			eprintln('[cognition] WARN: validate_complete_json schema error: ${err}')
			return false
		}
		if !ok_node {
			return false
		}
	}
	if p.bounds_map.len > 0 {
		return validate_bounds_recursive(decoded, '', p.bounds_map)
	}
	return true
}
