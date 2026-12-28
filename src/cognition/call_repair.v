module cognition

import json2
import strings
import tokenizer

// CallRepairResult reports the outcome of repairing a model-emitted tool call
// against the offered tool schemas and recent conversation tool history.
pub struct CallRepairResult {
pub:
	name     string
	args     map[string]string
	call_id  string
	repaired bool
	reason   string
}

// SchemaPropSpec captures resolved JSON Schema metadata for coercion (`$ref`, `anyOf`, `oneOf`).
struct SchemaPropSpec {
	primary_type string
	branch_types []string
	nullable     bool
}

fn resolve_schema_ref(root map[string]json2.Any, ref_str string) ?map[string]json2.Any {
	if !ref_str.starts_with('#/') {
		return none
	}
	parts := ref_str[2..].split('/')
	mut cur := json2.Any(root)
	for raw_part in parts {
		part := raw_part.replace('~1', '/').replace('~0', '~')
		if cur is map[string]json2.Any {
			m := cur as map[string]json2.Any
			cur = m[part] or { return none }
		} else {
			return none
		}
	}
	if cur is map[string]json2.Any {
		return cur as map[string]json2.Any
	}
	return none
}

fn collect_schema_prop_spec(root map[string]json2.Any, node map[string]json2.Any, depth int) SchemaPropSpec {
	if depth > 12 {
		return SchemaPropSpec{}
	}
	if ref_any := node[r'$ref'] {
		ref_s := ref_any.str().trim_space()
		if resolved := resolve_schema_ref(root, ref_s) {
			return collect_schema_prop_spec(root, resolved, depth + 1)
		}
	}
	mut types := []string{}
	mut nullable := false
	if t_any := node['type'] {
		match t_any {
			string {
				t := t_any.trim_space().to_lower()
				if t == 'null' {
					nullable = true
				} else if t.len > 0 {
					types << t
				}
			}
			[]json2.Any {
				for item in t_any {
					t := item.str().trim_space().to_lower()
					if t == 'null' {
						nullable = true
					} else if t.len > 0 && t !in types {
						types << t
					}
				}
			}
			else {}
		}
	}
	for union_key in ['anyOf', 'oneOf'] {
		if u_any := node[union_key] {
			if u_any is []json2.Any {
				for br in u_any as []json2.Any {
					if br is map[string]json2.Any {
						sub := collect_schema_prop_spec(root, br as map[string]json2.Any,
							depth + 1)
						if sub.nullable {
							nullable = true
						}
						for bt in sub.branch_types {
							if bt !in types {
								types << bt
							}
						}
					}
				}
			}
		}
	}
	if types.len == 0 {
		if 'properties' in node {
			types << 'object'
		} else if 'items' in node {
			types << 'array'
		}
	}
	primary := if types.len > 0 { types[0] } else { '' }
	return SchemaPropSpec{
		primary_type: primary
		branch_types: types
		nullable:     nullable
	}
}

fn extract_schema_prop_specs(schema_json string) map[string]SchemaPropSpec {
	mut out := map[string]SchemaPropSpec{}
	trimmed := schema_json.trim_space()
	if trimmed.len == 0 {
		return out
	}
	decoded := json2.decode[json2.Any](trimmed) or { return out }
	if decoded !is map[string]json2.Any {
		return out
	}
	mut root := decoded as map[string]json2.Any
	if params := root['parameters'] {
		if params is map[string]json2.Any {
			root = params as map[string]json2.Any
		}
	}
	if props_any := root['properties'] {
		if props_any is map[string]json2.Any {
			props := props_any as map[string]json2.Any
			for k, v in props {
				if v is map[string]json2.Any {
					out[k] = collect_schema_prop_spec(root, v as map[string]json2.Any, 0)
				}
			}
		}
	}
	return out
}

// Strip markdown code fences (```json ... ``` or ``` ... ```) around a JSON value.
pub fn strip_markdown_code_fence(s string) string {
	trimmed := s.trim_space()
	if !trimmed.starts_with('```') {
		return trimmed
	}
	mut start := 3
	// Skip optional language tag on opening fence line (e.g. ```json\n)
	for start < trimmed.len && trimmed[start] != `\n` && trimmed[start] != `\r` {
		start++
	}
	for start < trimmed.len && (trimmed[start] == `\n` || trimmed[start] == `\r`) {
		start++
	}
	mut end := trimmed.len
	if trimmed.ends_with('```') && end - 3 >= start {
		end -= 3
	}
	return trimmed[start..end].trim_space()
}

// Strip balanced outer quotes (`"..."` or `'...'`) when a scalar was mistakenly quoted.
fn strip_outer_quotes(s string) string {
	t := s.trim_space()
	if t.len >= 2 {
		if (t[0] == `"` && t[t.len - 1] == `"`) || (t[0] == `'` && t[t.len - 1] == `'`) {
			return t[1..t.len - 1].trim_space()
		}
	}
	return t
}

// Unwrap double-encoded JSON string (e.g. `"{\"a\":1}"` -> `{"a":1}` or `"[1,2]"` -> `[1,2]`).
fn unwrap_double_encoded_json(s string) string {
	mut cur := strip_markdown_code_fence(s)
	for _ in 0 .. 2 {
		if cur.len >= 2 && cur[0] == `"` && cur[cur.len - 1] == `"` {
			if decoded := json2.decode[string](cur) {
				inner := strip_markdown_code_fence(decoded)
				if inner.len > 0 && (inner[0] == `{` || inner[0] == `[`) {
					cur = inner
					continue
				}
			}
		}
		break
	}
	return cur
}

// Coerce a single raw argument string according to a single JSON Schema type.
// Returns (json_literal, matched_cleanly).
fn coerce_value_for_type(raw_v string, expected string) (string, bool) {
	cleaned := strip_markdown_code_fence(raw_v)
	unquoted := strip_outer_quotes(cleaned)
	match expected {
		'integer' {
			if is_valid_json_int_lit(cleaned) {
				return cleaned, true
			}
			if is_valid_json_int_lit(unquoted) {
				return unquoted, true
			}
			// Handle float-formatted integer like "42.0"
			if is_valid_json_num_lit(unquoted) && unquoted.ends_with('.0') {
				int_part := unquoted[..unquoted.len - 2]
				if is_valid_json_int_lit(int_part) {
					return int_part, true
				}
			}
			return json_quote_str(raw_v), false
		}
		'number' {
			if is_valid_json_num_lit(cleaned) {
				return cleaned, true
			}
			if is_valid_json_num_lit(unquoted) {
				return unquoted, true
			}
			return json_quote_str(raw_v), false
		}
		'boolean' {
			low := unquoted.to_lower()
			if low == 'true' || low == 'yes' || low == '1' || low == 'on' {
				return 'true', true
			}
			if low == 'false' || low == 'no' || low == '0' || low == 'off' {
				return 'false', true
			}
			return json_quote_str(raw_v), false
		}
		'null' {
			if unquoted.to_lower() == 'null' || unquoted.len == 0 {
				return 'null', true
			}
			return json_quote_str(raw_v), false
		}
		'object' {
			unwrapped := unwrap_double_encoded_json(cleaned)
			if repaired := repair_json_container(unwrapped, 'object') {
				return repaired, true
			}
			return json_quote_str(raw_v), false
		}
		'array' {
			unwrapped := unwrap_double_encoded_json(cleaned)
			if repaired := repair_json_container(unwrapped, 'array') {
				return repaired, true
			}
			// Coerce a single non-empty scalar into a 1-element array.
			if cleaned.len > 0 {
				return '[' + encode_json_untyped_fallback(cleaned) + ']', true
			}
			return '[]', true
		}
		'string' {
			return json_quote_str(raw_v), true
		}
		else {
			return encode_json_untyped_fallback(raw_v), true
		}
	}
}

// Coerce raw tool arguments against a full JSON Schema supporting `$ref`, `anyOf`,
// `oneOf`, nullable types, code-fence stripping, double-encoded JSON unwrapping,
// quoted scalar unquoting, and scalar-to-array coercion.
// If `key_order` is non-empty, keys in `key_order` are emitted in that exact order
// (preserving live emission order for KV prefix-cache stability), followed by any
// remaining keys sorted lexicographically.
pub fn coerce_tool_args_json_ordered(args map[string]string, key_order []string, schema_json string) string {
	specs := extract_schema_prop_specs(schema_json)
	mut keys := []string{cap: args.len}
	mut seen := map[string]bool{}
	for k in key_order {
		if k in args && !seen[k] {
			seen[k] = true
			keys << k
		}
	}
	mut rest := []string{}
	for k, _ in args {
		if !seen[k] {
			rest << k
		}
	}
	rest.sort()
	for k in rest {
		keys << k
	}

	mut sb := strings.new_builder(128)
	sb.write_u8(`{`)
	for i, k in keys {
		if i > 0 {
			sb.write_u8(`,`)
		}
		raw_v := args[k] or { '' }
		sb.write_string(json_quote_str(k))
		sb.write_u8(`:`)
		if spec := specs[k] {
			trimmed := raw_v.trim_space()
			if spec.nullable && (trimmed.to_lower() == 'null' || trimmed.len == 0)
				&& spec.primary_type != 'string' {
				sb.write_string('null')
				continue
			}
			if spec.branch_types.len == 1 {
				lit, _ := coerce_value_for_type(raw_v, spec.branch_types[0])
				sb.write_string(lit)
				continue
			}
			if spec.branch_types.len > 1 {
				// Try non-string branches first so "42" / "true" / "[1,2]" coerce cleanly
				// in `anyOf`/`oneOf` unions, falling back to string.
				mut chosen := ''
				mut matched := false
				for bt in spec.branch_types {
					if bt == 'string' {
						continue
					}
					lit, ok := coerce_value_for_type(raw_v, bt)
					if ok {
						chosen = lit
						matched = true
						break
					}
				}
				if !matched {
					if 'string' in spec.branch_types {
						chosen = json_quote_str(raw_v)
					} else {
						chosen, _ = coerce_value_for_type(raw_v, spec.primary_type)
					}
				}
				sb.write_string(chosen)
				continue
			}
		}
		sb.write_string(encode_json_untyped_fallback(raw_v))
	}
	sb.write_u8(`}`)
	return sb.str()
}

pub fn coerce_tool_args_json(args map[string]string, schema_json string) string {
	return coerce_tool_args_json_ordered(args, []string{}, schema_json)
}

fn normalize_tool_ident(name string) string {
	mut sb := strings.new_builder(name.len)
	for i := 0; i < name.len; i++ {
		ch := name[i]
		if (ch >= `a` && ch <= `z`) || (ch >= `0` && ch <= `9`) {
			sb.write_u8(ch)
		} else if ch >= `A` && ch <= `Z` {
			sb.write_u8(ch + 32)
		}
	}
	return sb.str()
}

fn levenshtein_distance(a string, b string) int {
	if a.len == 0 {
		return b.len
	}
	if b.len == 0 {
		return a.len
	}
	if a == b {
		return 0
	}
	mut prev := []int{len: b.len + 1}
	mut curr := []int{len: b.len + 1}
	for j := 0; j <= b.len; j++ {
		prev[j] = j
	}
	for i := 1; i <= a.len; i++ {
		curr[0] = i
		for j := 1; j <= b.len; j++ {
			cost := if a[i - 1] == b[j - 1] { 0 } else { 1 }
			del := prev[j] + 1
			ins := curr[j - 1] + 1
			sub := prev[j - 1] + cost
			mut best := del
			if ins < best {
				best = ins
			}
			if sub < best {
				best = sub
			}
			curr[j] = best
		}
		for j := 0; j <= b.len; j++ {
			prev[j] = curr[j]
		}
	}
	return prev[b.len]
}

fn tool_synonym_groups() [][]string {
	return [
		['bash', 'shell', 'exec', 'execute', 'run_command', 'run_shell', 'terminal', 'cmd', 'sh'],
		['read', 'read_file', 'view_file', 'cat', 'open_file', 'get_file'],
		['write', 'write_file', 'create_file', 'save_file', 'put_file'],
		['edit', 'edit_file', 'replace', 'replace_in_file', 'patch', 'apply_patch', 'str_replace'],
		['grep', 'search', 'ripgrep', 'rg', 'find_in_files', 'grep_search', 'search_files'],
		['glob', 'find_files', 'list_files', 'list_dir', 'ls', 'find_by_name'],
		['web_search', 'search_web', 'google_search', 'internet_search'],
		['fetch', 'web_fetch', 'fetch_url', 'http_get', 'read_url'],
	]
}

fn param_synonym_groups() [][]string {
	return [
		['path', 'file_path', 'filepath', 'filename', 'file', 'target_file'],
		['command', 'cmd', 'shell_command', 'script'],
		['content', 'contents', 'text', 'body', 'data'],
		['query', 'pattern', 'regex', 'search_term', 'q'],
		['old_string', 'old_str', 'old_text', 'target', 'search'],
		['new_string', 'new_str', 'new_text', 'replacement', 'replace'],
		['directory', 'dir', 'folder', 'cwd', 'working_directory', 'root'],
	]
}

fn repair_param_keys(args map[string]string, schema_json string) (map[string]string, bool) {
	specs := extract_schema_prop_specs(schema_json)
	if specs.len == 0 || args.len == 0 {
		return args.clone(), false
	}
	mut out := map[string]string{}
	mut changed := false
	syn_groups := param_synonym_groups()
	for k, v in args {
		if k in specs {
			out[k] = v
			continue
		}
		// 1. Normalized case/separator match
		nk := normalize_tool_ident(k)
		mut mapped := ''
		for sk, _ in specs {
			if normalize_tool_ident(sk) == nk {
				mapped = sk
				break
			}
		}
		// 2. Synonym group match
		if mapped.len == 0 {
			for grp in syn_groups {
				mut k_in_grp := false
				for g in grp {
					if normalize_tool_ident(g) == nk {
						k_in_grp = true
						break
					}
				}
				if k_in_grp {
					for sk, _ in specs {
						nsk := normalize_tool_ident(sk)
						for g in grp {
							if normalize_tool_ident(g) == nsk && sk !in args {
								mapped = sk
								break
							}
						}
						if mapped.len > 0 {
							break
						}
					}
				}
				if mapped.len > 0 {
					break
				}
			}
		}
		// 3. Edit distance <= 1 for typos
		if mapped.len == 0 && nk.len >= 3 {
			for sk, _ in specs {
				if sk !in args && levenshtein_distance(nk, normalize_tool_ident(sk)) <= 1 {
					mapped = sk
					break
				}
			}
		}
		if mapped.len > 0 {
			out[mapped] = v
			changed = true
		} else {
			out[k] = v
		}
	}
	return out, changed
}

// Infer a missing or unoffered tool name from its argument keys and recent tool history.
pub fn infer_tool_name_from_history(args map[string]string, offered_tools []tokenizer.ChatTool, recent_history []string) string {
	if offered_tools.len == 0 {
		return ''
	}
	if offered_tools.len == 1 && args.len == 0 {
		return offered_tools[0].function.name
	}
	mut best_name := ''
	mut best_score := 0
	mut best_hist_idx := -1
	for t in offered_tools {
		specs := extract_schema_prop_specs(t.function.parameters)
		mut score := 0
		for k, _ in args {
			if k in specs {
				score += 4
			} else {
				nk := normalize_tool_ident(k)
				for sk, _ in specs {
					if normalize_tool_ident(sk) == nk {
						score += 3
						break
					}
				}
			}
		}
		mut hist_idx := -1
		if score > 0 {
			// Tie-break in favor of most recently invoked tool in conversation history.
			for hi := recent_history.len - 1; hi >= 0; hi-- {
				if recent_history[hi] == t.function.name {
					hist_idx = hi
					score += 1
					break
				}
			}
		}
		if score > best_score || (score > 0 && score == best_score && hist_idx > best_hist_idx) {
			best_score = score
			best_hist_idx = hist_idx
			best_name = t.function.name
		}
	}
	if best_score > 0 {
		return best_name
	}
	return ''
}

fn is_ascii_digit_cr(b u8) bool {
	return b >= `0` && b <= `9`
}

fn is_ascii_lower_cr(b u8) bool {
	return b >= `a` && b <= `z`
}

fn is_valid_call_id_tail(tail string, min_digits int) bool {
	if tail.len == 0 {
		return false
	}
	mut digits := 0
	for i := 0; i < tail.len; i++ {
		ch := tail[i]
		if is_ascii_digit_cr(ch) {
			digits++
		} else if !((ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) || ch == `_` || ch == `-`) {
			return false
		}
	}
	return digits >= min_digits
}

fn find_bled_call_id_marker(name string) int {
	// 1. OpenAI/server-style `call_chatcmpl-<digits>...` suffix.
	if idx := name.index('call_chatcmpl-') {
		if is_valid_call_id_tail(name[idx + 14..], 1) {
			return idx
		}
	}
	// 2. Compact 9-char remapped ID `c<6+ digits>` (e.g. `c00000019`, optionally followed by `_<digits>`).
	for i := 0; i + 7 <= name.len; i++ {
		if name[i] != `c` {
			continue
		}
		mut j := i + 1
		for j < name.len && is_ascii_digit_cr(name[j]) {
			j++
		}
		if j - (i + 1) >= 6 {
			if j == name.len {
				return i
			}
			if name[j] == `_` && j + 1 < name.len {
				mut k := j + 1
				for k < name.len && is_ascii_digit_cr(name[k]) {
					k++
				}
				if k == name.len {
					return i
				}
			}
		}
	}
	// 3. Generic `call_<id>` suffix with >= 3 trailing chars and >= 1 digit.
	if idx := name.index('call_') {
		tail := name[idx + 5..]
		if tail.len >= 3 && is_valid_call_id_tail(tail, 1) {
			return idx
		}
	}
	return -1
}

fn is_valid_generic_call_id_token(tok string, has_sep bool) bool {
	if tok.len < 4 || tok.len > 24 {
		return false
	}
	mut digits := 0
	mut first_digit := -1
	for i := 0; i < tok.len; i++ {
		ch := tok[i]
		if is_ascii_digit_cr(ch) {
			if first_digit < 0 {
				first_digit = i
			}
			digits++
		} else if !((ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) || ch == `_` || ch == `-`) {
			return false
		}
	}
	if digits < 1 {
		return false
	}
	// Without an explicit separator, cap leading non-digit letters (e.g. `orec00000019`,
	// `yu00000013`, `c00000019`) so long alphabetic glue like `longgluec00000019` fails closed.
	if !has_sep && first_digit > 4 {
		return false
	}
	return true
}

// Split a canonical tool name and generated call-ID suffix when a model drops `[CALL_ID]`
// and appends a call ID (or short 1-token glue + call ID) onto a declared tool name
// (e.g. `inspect_resultorec00000019` -> `('inspect_result', 'c00000019')`,
// `run_diffusion_edit_yu00000011` -> `('run_diffusion_edit', 'yu00000011')`).
// Fails closed (returns `(raw_name.trim_space(), '')`) for unknown tool prefixes,
// pure alphabetic suffixes with zero digits, or suffixes outside 4..24 ID characters.
pub fn split_bled_call_id_suffix(raw_name string, known_names []string) (string, string) {
	name := raw_name.trim_space()
	if name.len == 0 || known_names.len == 0 {
		return name, ''
	}
	for known in known_names {
		if known == name {
			return name, ''
		}
	}
	// Path A: explicit call-ID markers (`call_chatcmpl-...`, `c<6+ digits>`, `call_<id>`).
	marker_idx := find_bled_call_id_marker(name)
	if marker_idx > 0 {
		prefix := name[..marker_idx]
		mut best := ''
		for known in known_names {
			if known.len == 0 || !prefix.starts_with(known) || known.len <= best.len {
				continue
			}
			glue := prefix[known.len..]
			if glue.len == 0 {
				best = known
				continue
			}
			if glue.len <= 12 && glue[0] in [`_`, `-`, `.`, ` `] {
				best = known
				continue
			}
			if glue.len <= 4 {
				mut all_lower := true
				for gi := 0; gi < glue.len; gi++ {
					if !is_ascii_lower_cr(glue[gi]) {
						all_lower = false
						break
					}
				}
				if all_lower {
					best = known
				}
			}
		}
		if best.len > 0 {
			return best, name[marker_idx..]
		}
	}
	// Path B: longest declared tool prefix + optional separator (`_`, `-`, `:`, `/`) +
	// 4..24 char `[A-Za-z0-9_-]` generated ID token containing >= 1 ASCII digit.
	mut best_tool := ''
	for known in known_names {
		if known.len == 0 || !name.starts_with(known) || known.len <= best_tool.len {
			continue
		}
		rem := name[known.len..]
		if rem.len == 0 {
			continue
		}
		has_sep := rem[0] in [`_`, `-`, `:`, `/`]
		tok := if has_sep { rem[1..] } else { rem }
		if is_valid_generic_call_id_token(tok, has_sep) {
			best_tool = known
		}
	}
	if best_tool.len > 0 {
		rem := name[best_tool.len..]
		tok := if rem[0] in [`_`, `-`, `:`, `/`] { rem[1..] } else { rem }
		return best_tool, tok
	}
	return name, ''
}

// Repair an emitted tool call against `offered_tools` and `recent_history`:
// 1. Exact match -> repair parameter keys only if needed
// 1b. Bled call-ID suffix stripping against offered tool names
// 2. Normalized case/separator match (e.g. `readFile` -> `read_file`)
// 3. Built-in synonym group mapping (e.g. `bash` -> `run_command`)
// 4. Edit-distance <= 2 misspelling recovery (e.g. `raed_file` -> `read_file`)
// 5. History + argument-schema inference when name is empty or unoffered
pub fn repair_tool_call(tc ParsedToolCall, offered_tools []tokenizer.ChatTool, recent_history []string) CallRepairResult {
	if offered_tools.len == 0 {
		return CallRepairResult{
			name:     tc.name
			args:     tc.args.clone()
			repaired: false
		}
	}
	// 1. Exact match
	for t in offered_tools {
		if t.function.name == tc.name {
			new_args, args_changed := repair_param_keys(tc.args, t.function.parameters)
			return CallRepairResult{
				name:     t.function.name
				args:     new_args
				repaired: args_changed
				reason:   if args_changed { 'param_key_repaired' } else { '' }
			}
		}
	}
	// 1b. Bled call-ID suffix recovery (e.g. `inspect_resultorec00000019` -> `inspect_result`)
	mut offered_names := []string{cap: offered_tools.len}
	for t in offered_tools {
		offered_names << t.function.name
	}
	stripped, extracted_id := split_bled_call_id_suffix(tc.name, offered_names)
	if stripped != tc.name {
		for t in offered_tools {
			if t.function.name == stripped {
				new_args, _ := repair_param_keys(tc.args, t.function.parameters)
				return CallRepairResult{
					name:     t.function.name
					args:     new_args
					call_id:  extracted_id
					repaired: true
					reason:   'bled_call_id_stripped'
				}
			}
		}
	}
	norm_in := normalize_tool_ident(tc.name)
	// 2. Case/separator-normalized match
	if norm_in.len > 0 {
		for t in offered_tools {
			if normalize_tool_ident(t.function.name) == norm_in {
				new_args, _ := repair_param_keys(tc.args, t.function.parameters)
				return CallRepairResult{
					name:     t.function.name
					args:     new_args
					repaired: true
					reason:   'normalized_name_match'
				}
			}
		}
	}
	// 3. Synonym group mapping
	if norm_in.len > 0 {
		for grp in tool_synonym_groups() {
			mut in_grp := false
			for g in grp {
				if normalize_tool_ident(g) == norm_in {
					in_grp = true
					break
				}
			}
			if !in_grp {
				continue
			}
			for t in offered_tools {
				nt := normalize_tool_ident(t.function.name)
				for g in grp {
					if normalize_tool_ident(g) == nt {
						new_args, _ := repair_param_keys(tc.args, t.function.parameters)
						return CallRepairResult{
							name:     t.function.name
							args:     new_args
							repaired: true
							reason:   'synonym_match'
						}
					}
				}
			}
		}
	}
	// 4. Edit-distance <= 2 misspelling recovery
	if norm_in.len >= 3 {
		mut best_dist := 3
		mut best_tool := tokenizer.ChatTool{}
		mut found := false
		for t in offered_tools {
			nt := normalize_tool_ident(t.function.name)
			d := levenshtein_distance(norm_in, nt)
			if d < best_dist {
				best_dist = d
				best_tool = t
				found = true
			}
		}
		if found {
			new_args, _ := repair_param_keys(tc.args, best_tool.function.parameters)
			return CallRepairResult{
				name:     best_tool.function.name
				args:     new_args
				repaired: true
				reason:   'fuzzy_name_match'
			}
		}
	}
	// 5. History + argument-schema inference
	inferred := infer_tool_name_from_history(tc.args, offered_tools, recent_history)
	if inferred.len > 0 {
		mut schema := ''
		for t in offered_tools {
			if t.function.name == inferred {
				schema = t.function.parameters
				break
			}
		}
		new_args, _ := repair_param_keys(tc.args, schema)
		return CallRepairResult{
			name:     inferred
			args:     new_args
			repaired: true
			reason:   'history_schema_inferred'
		}
	}
	return CallRepairResult{
		name:     tc.name
		args:     tc.args.clone()
		repaired: false
	}
}

// mask_markdown_code_spans replaces bytes inside fenced code blocks (line-start ```)
// and inline backtick spans with spaces of identical byte length so byte offsets outside
// code spans remain exact.
fn mask_markdown_code_spans(raw string) string {
	if !raw.contains('`') {
		return raw
	}
	mut buf := raw.bytes()
	mut i := 0
	mut in_fence := false
	mut in_inline := false
	mut at_line_start := true
	for i < buf.len {
		ch := buf[i]
		if in_fence {
			if at_line_start && i + 2 < buf.len && buf[i] == `\`` && buf[i + 1] == `\``
				&& buf[i + 2] == `\`` {
				buf[i] = ` `
				buf[i + 1] = ` `
				buf[i + 2] = ` `
				in_fence = false
				at_line_start = false
				i += 3
				continue
			}
			at_line_start = ch == `\n`
			if ch != `\n` {
				buf[i] = ` `
			}
			i++
			continue
		}
		if in_inline {
			if ch == `\`` {
				buf[i] = ` `
				in_inline = false
				at_line_start = false
				i++
				continue
			}
			if at_line_start && ch == `\n` {
				in_inline = false
				at_line_start = true
				i++
				continue
			}
			at_line_start = ch == `\n`
			if ch != `\n` {
				buf[i] = ` `
			}
			i++
			continue
		}
		if at_line_start && i + 2 < buf.len && buf[i] == `\`` && buf[i + 1] == `\``
			&& buf[i + 2] == `\`` {
			buf[i] = ` `
			buf[i + 1] = ` `
			buf[i + 2] = ` `
			in_fence = true
			at_line_start = false
			i += 3
			continue
		}
		if ch == `\`` {
			buf[i] = ` `
			in_inline = true
			at_line_start = false
			i++
			continue
		}
		at_line_start = ch == `\n`
		i++
	}
	return buf.bytestr()
}

// is_json_structurally_balanced returns true iff `raw` contains at least one
// JSON container (`{...}` or `[...]`) with all string quotes and container
// delimiters strictly balanced and no dangling escape at EOF.
pub fn is_json_structurally_balanced(raw string) bool {
	trimmed := raw.trim_space()
	if trimmed.len < 2 {
		return false
	}
	mut stack := []u8{}
	mut in_str := false
	mut escaped := false
	mut saw_container := false
	for i := 0; i < trimmed.len; i++ {
		ch := trimmed[i]
		if in_str {
			if escaped {
				escaped = false
				continue
			}
			if ch == `\\` {
				escaped = true
				continue
			}
			if ch == `"` {
				in_str = false
			}
			continue
		}
		if ch == `"` {
			in_str = true
		} else if ch == `{` {
			saw_container = true
			stack << `}`
		} else if ch == `[` {
			saw_container = true
			stack << `]`
		} else if ch == `}` || ch == `]` {
			if stack.len == 0 || stack[stack.len - 1] != ch {
				return false
			}
			_ = stack.pop()
		}
	}
	return saw_container && !in_str && !escaped && stack.len == 0
}

fn recover_xml_function_call(payload string, offered_tools []tokenizer.ChatTool, recent_history []string) ?ParsedToolCall {
	fn_start := payload.index('<function=') or { return none }
	fn_end := payload.index_after('>', fn_start + 10) or { return none }
	name := payload[fn_start + 10..fn_end].trim_space().trim('"\'')
	if name.len == 0 {
		return none
	}
	mut body := payload[fn_end + 1..]
	if fn_close := body.index('</function>') {
		body = body[..fn_close]
	}
	mut args := map[string]string{}
	mut pos := 0
	for pos < body.len {
		p_start := body.index_after('<parameter=', pos) or { break }
		p_name_end := body.index_after('>', p_start + 11) or { break }
		p_key := body[p_start + 11..p_name_end].trim_space().trim('"\'')
		p_close := body.index_after('</parameter>', p_name_end + 1) or { break }
		if p_key.len > 0 {
			args[p_key] = body[p_name_end + 1..p_close].trim_space()
		}
		pos = p_close + 12
	}
	raw_tc := ParsedToolCall{
		name: name
		args: args
	}
	rep := repair_tool_call(raw_tc, offered_tools, recent_history)
	if rep.name.len == 0 {
		return none
	}
	return ParsedToolCall{
		name: rep.name
		args: rep.args
	}
}

fn recover_json_tool_call(payload string, offered_tools []tokenizer.ChatTool, recent_history []string) ?ParsedToolCall {
	brace_idx := payload.index('{') or { return none }
	json_slice := repair_relaxed_json(payload[brace_idx..].trim_space())
	if !is_json_structurally_balanced(json_slice) {
		return none
	}
	repaired_json := strip_trailing_json_commas(json_slice)
	if repaired_json.len == 0 {
		return none
	}
	decoded := json2.decode[json2.Any](repaired_json) or { return none }
	if decoded !is map[string]json2.Any {
		return none
	}
	obj := decoded as map[string]json2.Any
	mut name := ''
	if n_any := obj['name'] {
		if n_any is string {
			name = n_any.trim_space()
		}
	}
	if name.len == 0 {
		if fn_any := obj['function'] {
			if fn_any is map[string]json2.Any {
				if fn_n := (fn_any as map[string]json2.Any)['name'] {
					if fn_n is string {
						name = fn_n.trim_space()
					}
				}
			}
		}
	}
	mut args := map[string]string{}
	mut args_any := json2.Any(json2.Null{})
	if a := obj['arguments'] {
		args_any = a
	} else if a := obj['args'] {
		args_any = a
	} else if a := obj['parameters'] {
		args_any = a
	} else if fn_any := obj['function'] {
		if fn_any is map[string]json2.Any {
			if a := (fn_any as map[string]json2.Any)['arguments'] {
				args_any = a
			}
		}
	}
	match args_any {
		map[string]json2.Any {
			for k, v in args_any {
				args[k] = match v {
					string { v }
					else { v.json_str() }
				}
			}
		}
		string {
			mut norm_args := repair_relaxed_json(args_any)
			if has_unterminated_string(norm_args) && !norm_args.ends_with('\\') {
				closed := norm_args + '"'
				if is_json_structurally_balanced(closed) {
					norm_args = closed
				}
			}
			if is_json_structurally_balanced(norm_args) {
				if sub := json2.decode[json2.Any](strip_trailing_json_commas(norm_args)) {
					if sub is map[string]json2.Any {
						for k, v in sub as map[string]json2.Any {
							args[k] = match v {
								string { v }
								else { v.json_str() }
							}
						}
					}
				}
			}
		}
		else {}
	}
	if name.len == 0 && args.len == 0 {
		return none
	}
	raw_tc := ParsedToolCall{
		name: name
		args: args
	}
	rep := repair_tool_call(raw_tc, offered_tools, recent_history)
	if rep.name.len == 0 {
		return none
	}
	return ParsedToolCall{
		name: rep.name
		args: rep.args
	}
}

// recover_truncated_tool_call extracts and repairs an unclosed `<tool_call>` JSON or
// XML `<function=...>` block. JSON payloads are accepted only when structurally balanced.
// Returns the repaired ParsedToolCall and the byte offset of the `<tool_call>` tag so
// callers can strip the raw fragment.
pub fn recover_truncated_tool_call(raw_content string, offered_tools []tokenizer.ChatTool, recent_history []string) (?ParsedToolCall, int) {
	masked := mask_markdown_code_spans(raw_content)
	open_idx := masked.last_index('<tool_call>') or { return none, -1 }
	if close_idx := masked.index_after('</tool_call>', open_idx + 11) {
		if close_idx > open_idx {
			return none, -1
		}
	}
	payload := strip_markdown_code_fence(raw_content[open_idx + 11..])
	if tc := recover_json_tool_call(payload, offered_tools, recent_history) {
		return tc, open_idx
	}
	if tc := recover_xml_function_call(payload, offered_tools, recent_history) {
		return tc, open_idx
	}
	return none, -1
}

fn is_ident_key_char(b u8) bool {
	return (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`)
		|| b == `_` || b == `-`
}

// Repairs balanced single-quoted strings and unquoted object keys in JSON-like payloads
// (e.g. `{'a': 1}` or `{a: 'b'}` -> `{"a": 1}` / `{"a": "b"}`).
pub fn repair_relaxed_json(raw string) string {
	s := raw.trim_space()
	if s.len < 2 {
		return s
	}
	mut sb := strings.new_builder(s.len + 16)
	mut i := 0
	mut in_dq := false
	mut escaped := false
	mut expect_key := false
	for i < s.len {
		ch := s[i]
		if in_dq {
			if escaped {
				sb.write_u8(ch)
				escaped = false
			} else if ch == `\\` {
				sb.write_u8(ch)
				escaped = true
			} else if ch == `"` {
				mut peek := i + 1
				for peek < s.len && (s[peek] == ` ` || s[peek] == `\t` || s[peek] == `\n`
					|| s[peek] == `\r`) {
					peek++
				}
				if peek < s.len && s[peek] != `,` && s[peek] != `}` && s[peek] != `]`
					&& s[peek] != `:` {
					sb.write_string('\\"')
				} else {
					sb.write_u8(ch)
					in_dq = false
				}
			} else if ch == `\n` {
				sb.write_string('\\n')
			} else if ch == `\r` {
				sb.write_string('\\r')
			} else if ch == `\t` {
				sb.write_string('\\t')
			} else {
				sb.write_u8(ch)
			}
			i++
			continue
		}
		if ch == `"` {
			in_dq = true
			expect_key = false
			sb.write_u8(ch)
			i++
			continue
		}
		if ch == `'` {
			expect_key = false
			sb.write_u8(`"`)
			i++
			mut sq_esc := false
			for i < s.len {
				c := s[i]
				if sq_esc {
					if c == `'` {
						sb.write_u8(`'`)
					} else {
						sb.write_u8(`\\`)
						sb.write_u8(c)
					}
					sq_esc = false
					i++
					continue
				}
				if c == `\\` {
					sq_esc = true
					i++
					continue
				}
				if c == `'` {
					sb.write_u8(`"`)
					i++
					break
				}
				if c == `"` {
					sb.write_string('\\"')
				} else {
					sb.write_u8(c)
				}
				i++
			}
			continue
		}
		if expect_key && is_ident_key_char(ch) {
			mut j := i
			for j < s.len && is_ident_key_char(s[j]) {
				j++
			}
			mut k := j
			for k < s.len && (s[k] == ` ` || s[k] == `\t` || s[k] == `\n` || s[k] == `\r`) {
				k++
			}
			if k < s.len && s[k] == `:` {
				sb.write_u8(`"`)
				sb.write_string(s[i..j])
				sb.write_u8(`"`)
				expect_key = false
				i = j
				continue
			}
		}
		if ch == `{` || ch == `,` {
			expect_key = true
		} else if ch != ` ` && ch != `\t` && ch != `\n` && ch != `\r` {
			expect_key = false
		}
		sb.write_u8(ch)
		i++
	}
	return sb.str()
}

// Detects unbalanced `()` / `[]` / quotes in shell/regex tool arguments and auto-closes
// them when `repeated == true`.
pub fn heal_shell_regex_imbalance(arg_key string, val string, repeated bool) (string, bool) {
	key := arg_key.trim_space().to_lower()
	if key !in ['command', 'cmd', 'pattern', 'regex', 'script'] {
		return val, false
	}
	mut in_sq := false
	mut in_dq := false
	mut escaped := false
	mut stack := []u8{}
	for b in val.bytes() {
		if escaped {
			escaped = false
			continue
		}
		if b == `\\` && !in_sq {
			escaped = true
			continue
		}
		if b == `'` && !in_dq {
			in_sq = !in_sq
			continue
		}
		if b == `"` && !in_sq {
			in_dq = !in_dq
			continue
		}
		if !in_sq && !in_dq {
			if b == `(` {
				stack << `)`
			} else if b == `[` {
				stack << `]`
			} else if b == `)` || b == `]` {
				if stack.len > 0 && stack[stack.len - 1] == b {
					_ = stack.pop()
				}
			}
		}
	}
	if !in_sq && !in_dq && stack.len == 0 {
		return val, false
	}
	if !repeated {
		return val, false
	}
	mut sb := strings.new_builder(val.len + stack.len + 2)
	sb.write_string(val)
	if in_sq {
		sb.write_u8(`'`)
	}
	if in_dq {
		sb.write_u8(`"`)
	}
	for stack.len > 0 {
		sb.write_u8(stack.pop())
	}
	return sb.str(), true
}
