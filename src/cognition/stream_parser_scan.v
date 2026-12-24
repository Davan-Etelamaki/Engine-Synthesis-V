module cognition

import json2
import strconv
import strings

// Detect runaway argument repetition loops: returns true if the tail of `s` ends
// with any repeating substring of length 16..128 repeated >= 4 consecutive times.
// Uses Mailund's O(W) Z-array on the reversed tail window (W = min(s.len, 512)):
// for any period p in 16..128 with 4*p <= W, z[p] >= 3*p iff the last 4*p bytes
// are 4 consecutive identical copies of a p-byte pattern.
pub fn detect_arg_repetition_loop(s string) bool {
	n := s.len
	if n < 64 {
		return false
	}
	w := if n < 512 { n } else { 512 }
	max_p := if w / 4 < 128 { w / 4 } else { 128 }
	mut z := [512]int{}
	mut l := 0
	mut r := 0
	for i := 1; i <= max_p; i++ {
		mut zi := 0
		if i <= r {
			rem := r - i + 1
			zi = if z[i - l] < rem { z[i - l] } else { rem }
		}
		for i + zi < w && s[n - 1 - zi] == s[n - 1 - (i + zi)] {
			zi++
		}
		z[i] = zi
		if i + zi - 1 > r {
			l = i
			r = i + zi - 1
		}
		if i >= 16 && zi >= 3 * i {
			return true
		}
	}
	return false
}

fn json_quote_str(s string) string {
	mut sb := strings.new_builder(s.len + 2)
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
			0x08 {
				sb.write_string('\\b')
			}
			0x0c {
				sb.write_string('\\f')
			}
			else {
				if ch < 0x20 {
					sb.write_string('\\u00')
					hex := '0123456789abcdef'
					sb.write_u8(hex[(ch >> 4) & 0x0f])
					sb.write_u8(hex[ch & 0x0f])
				} else {
					sb.write_u8(ch)
				}
			}
		}
	}
	sb.write_u8(`"`)
	return sb.str()
}

fn is_valid_json_int_lit(t string) bool {
	if t.len == 0 {
		return false
	}
	mut i := 0
	if t[i] == `-` {
		i++
		if i >= t.len {
			return false
		}
	}
	if t[i] == `0` {
		return i + 1 == t.len
	}
	if t[i] < `1` || t[i] > `9` {
		return false
	}
	i++
	for i < t.len {
		if t[i] < `0` || t[i] > `9` {
			return false
		}
		i++
	}
	return true
}

fn is_valid_json_num_lit(t string) bool {
	if t.len == 0 {
		return false
	}
	mut i := 0
	if t[i] == `-` {
		i++
		if i >= t.len {
			return false
		}
	}
	if t[i] == `0` {
		i++
	} else if t[i] >= `1` && t[i] <= `9` {
		i++
		for i < t.len && t[i] >= `0` && t[i] <= `9` {
			i++
		}
	} else {
		return false
	}
	if i < t.len && t[i] == `.` {
		i++
		if i >= t.len || t[i] < `0` || t[i] > `9` {
			return false
		}
		for i < t.len && t[i] >= `0` && t[i] <= `9` {
			i++
		}
	}
	if i < t.len && (t[i] == `e` || t[i] == `E`) {
		i++
		if i < t.len && (t[i] == `+` || t[i] == `-`) {
			i++
		}
		if i >= t.len || t[i] < `0` || t[i] > `9` {
			return false
		}
		for i < t.len && t[i] >= `0` && t[i] <= `9` {
			i++
		}
	}
	return i == t.len
}

fn strip_trailing_json_commas(s string) string {
	mut sb := strings.new_builder(s.len)
	mut in_str := false
	mut escaped := false
	for i := 0; i < s.len; i++ {
		ch := s[i]
		if in_str {
			sb.write_u8(ch)
			if escaped {
				escaped = false
			} else if ch == `\\` {
				escaped = true
			} else if ch == `"` {
				in_str = false
			}
			continue
		}
		if ch == `"` {
			in_str = true
			sb.write_u8(ch)
			continue
		}
		if ch == `,` {
			mut j := i + 1
			for j < s.len && (s[j] == ` ` || s[j] == `\t` || s[j] == `\n` || s[j] == `\r`) {
				j++
			}
			if j < s.len && (s[j] == `}` || s[j] == `]`) {
				continue
			}
		}
		sb.write_u8(ch)
	}
	return sb.str()
}

fn repair_json_container(trimmed string, expected_type string) ?string {
	want_obj := expected_type == 'object'
	want_arr := expected_type == 'array'
	if !want_obj && !want_arr {
		return none
	}
	open_ch := if want_obj { u8(`{`) } else { u8(`[`) }
	close_str := if want_obj { '}' } else { ']' }
	if trimmed.len == 0 || trimmed[0] != open_ch {
		return none
	}
	mut candidates := []string{cap: 2}
	cleaned := strip_trailing_json_commas(trimmed)
	candidates << cleaned
	if !cleaned.ends_with(close_str) {
		candidates << strip_trailing_json_commas(trimmed + close_str)
	}
	for cand in candidates {
		if decoded := json2.decode[json2.Any](cand) {
			if want_obj && decoded is map[string]json2.Any {
				return cand
			}
			if want_arr && decoded is []json2.Any {
				return cand
			}
		}
	}
	return none
}

fn encode_json_untyped_fallback(v string) string {
	t := v.trim_space()
	if t == 'true' || t == 'false' || t == 'null' {
		return t
	}
	if t.len > 0 && (t[0] == `{` || t[0] == `[`) {
		if _ := json2.decode[json2.Any](t) {
			return t
		}
	}
	if is_valid_json_num_lit(t) {
		return t
	}
	return json_quote_str(v)
}

// ToolCallOutputContract: normalize parsed tool arguments into valid JSON adhering to
// top-level `"properties"` types from `schema_json` (falling back safely when empty),
// including `$ref`/`anyOf`/`oneOf`, code-fence stripping, double-encoded unwrapping,
// quoted scalar unquoting, and scalar-to-array coercion.
pub fn normalize_tool_args_json(args map[string]string, schema_json string) string {
	return coerce_tool_args_json(args, schema_json)
}

// match_stuttered_param_open returns the byte offset of `<parameter=` at the start
// of `trimmed`, tolerating up to two stuttered `<parameter` prefixes (with optional
// horizontal whitespace) immediately preceding `<parameter=`, or -1 if no match.
fn match_stuttered_param_open(trimmed string) int {
	if trimmed.starts_with('<parameter=') || trimmed.starts_with('<parameter ')
		|| trimmed.starts_with('<param=') || trimmed.starts_with('<param ') {
		return 0
	}
	mut pos := 0
	for _ in 0 .. 2 {
		if pos + 10 <= trimmed.len && trimmed[pos..pos + 10] == '<parameter' {
			mut next := pos + 10
			if next < trimmed.len && (trimmed[next] == `=` || trimmed[next] == ` `) {
				return pos
			}
			for next < trimmed.len && (trimmed[next] == ` ` || trimmed[next] == `\t`) {
				next++
			}
			if next < trimmed.len && (trimmed[next..].starts_with('<parameter=')
				|| trimmed[next..].starts_with('<parameter ')) {
				return next
			}
			if next < trimmed.len && trimmed[next..].starts_with('<parameter') {
				pos = next
				continue
			}
		}
		break
	}
	return -1
}

const content_hold_tags_tools = ['<think>', '</think>', '[THINK]', '[/THINK]', '<tool_call>',
	'<tool_calls>', '<toolcall>', '<function_call>', '<function=', '<func=', '<function ',
	'[TOOL_CALLS]']
const content_hold_tags_no_tools = ['<think>', '</think>', '[THINK]', '[/THINK]']
const tool_call_openers = ['<tool_call>', '<tool_calls>', '<toolcall>', '<function_call>']
const tool_call_closer_stems = ['</tool_call', '</tool_calls', '</toolcall', '</function_call']
const func_closer_stems = ['</function', '</func']

// Parse `<parameter=KEY>`, `<param=KEY>`, `<parameter name="KEY">`, or `<param name="KEY">`.
fn find_param_open_tag(s string, pos int) (int, int, string) {
	first_p := s.index_after('<param', pos) or { return -1, 0, '' }
	mut best_s := -1
	mut best_end := 0
	mut best_key := ''
	for prefix in ['<parameter=', '<param='] {
		if idx := s.index_after(prefix, first_p) {
			if gt := s.index_after('>', idx + prefix.len) {
				if best_s < 0 || idx < best_s {
					best_s = idx
					best_end = gt + 1
					best_key = s[idx + prefix.len..gt].trim_space().trim('"\'')
				}
			}
		}
	}
	for prefix in ['<parameter ', '<param '] {
		if idx := s.index_after(prefix, first_p) {
			if gt := s.index_after('>', idx + prefix.len) {
				inside := s[idx + prefix.len..gt].trim_space()
				if inside.starts_with('name=') {
					if best_s < 0 || idx < best_s {
						best_s = idx
						best_end = gt + 1
						best_key = inside[5..].trim_space().trim('"\'')
					}
				}
			}
		}
	}
	return best_s, best_end, best_key
}

// is_partial_param_open_prefix reports whether `trimmed` is a streaming partial prefix
// of `<parameter=` or a stuttered `<parameter<parameter=` opener that should be held back.
fn is_partial_param_open_prefix(trimmed string) bool {
	if '<parameter='.starts_with(trimmed) || '<parameter '.starts_with(trimmed)
		|| '<param='.starts_with(trimmed) {
		return true
	}
	if trimmed.starts_with('<parameter') {
		rem := trimmed[10..].trim_left(' \t')
		if rem.len > 0 && ('<parameter='.starts_with(rem) || '<parameter '.starts_with(rem)) {
			return true
		}
	}
	return false
}

pub fn is_valid_tool_boundary(tail string) bool {
	trimmed := tail.trim_left(' \n\r\t')
	return trimmed.len == 0 || match_stuttered_param_open(trimmed) >= 0
		|| match_func_closer_len(trimmed) > 0
		|| match_tool_call_closer_len(trimmed) > 0
}

@[inline]
fn is_confirmed_tool_boundary(trimmed_tail string) bool {
	return match_stuttered_param_open(trimmed_tail) >= 0
		|| match_func_closer_len(trimmed_tail) > 0
		|| match_tool_call_closer_len(trimmed_tail) > 0
}

// Strong structural boundary required for mid-stream unpaired-quote recovery so
// 1-byte streaming of quoted literals like `s = "</parameter></tool_call>"` or
// `s = "</parameter></function>"` never closes before the closing quote arrives.
fn is_strong_unpaired_quote_boundary(trimmed_tail string) bool {
	if trimmed_tail.starts_with('</function>') {
		after_fn := trimmed_tail[11..].trim_left(' \n\r\t')
		return match_tool_call_closer_len(after_fn) > 0
	}
	if trimmed_tail.starts_with('</func>') {
		after_fn := trimmed_tail[7..].trim_left(' \n\r\t')
		return match_tool_call_closer_len(after_fn) > 0
	}
	param_off := match_stuttered_param_open(trimmed_tail)
	if param_off >= 0 {
		if gt := trimmed_tail.index_after('>', param_off + 7) {
			ci, _ := find_next_param_close_tag(trimmed_tail, gt + 1, false)
			if ci >= 0 {
				return true
			}
		}
	}
	return false
}

// Find the next `</parameter>` closing tag starting at `pos`, also tolerating a
// single-character bracket typo (e.g. `</parameter?`) or missing `>` (`</parameter`)
// when immediately followed by a confirmed structural XML tool boundary.
fn find_next_param_close_tag(s string, pos int, allow_eof bool) (int, int) {
	mut scan := pos
	for scan < s.len {
		idx := s.index_after('</parameter', scan) or { return -1, 0 }
		after_stem := idx + 11
		if after_stem >= s.len {
			if allow_eof {
				return idx, 11
			}
			return -1, 0
		}
		ch := s[after_stem]
		if ch == `>` {
			return idx, 12
		}
		// Missing `>`: `</parameter` directly followed by structural boundary (e.g. `</function>`)
		trimmed_no_gt := s[after_stem..].trim_left(' \n\r\t')
		if is_confirmed_tool_boundary(trimmed_no_gt) || (allow_eof && trimmed_no_gt.len == 0) {
			return idx, 11
		}
		// Single non-alnum typo char (e.g. `</parameter?` or `</parameter/`) followed by boundary or EOF
		if !is_ascii_alnum(ch) {
			if after_stem + 1 >= s.len {
				if allow_eof {
					return idx, 12
				}
			} else {
				trimmed_typo := s[after_stem + 1..].trim_left(' \n\r\t')
				if is_confirmed_tool_boundary(trimmed_typo) || (allow_eof && trimmed_typo.len == 0) {
					return idx, 12
				}
			}
		}
		scan = after_stem
	}
	return -1, 0
}

@[inline]
fn is_ascii_alnum(b u8) bool {
	return (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`) || b == `_`
}

// Advance incremental quote-nesting state over `s[start..limit]`.
fn advance_quote_state(s string, start int, limit int, in_d bool, in_s bool, in_bt bool, esc bool) (bool, bool, bool, bool) {
	mut d := in_d
	mut sg := in_s
	mut bt := in_bt
	mut e := esc
	end := if limit < s.len { limit } else { s.len }
	for i := start; i < end; i++ {
		ch := s[i]
		if e {
			e = false
			continue
		}
		if (d || sg || bt) && ch == `\\` {
			e = true
			continue
		}
		if ch == `"` && !sg && !bt {
			d = !d
		} else if ch == `\`` && !d && !sg {
			bt = !bt
		} else if ch == `'` && !d && !bt {
			if sg {
				sg = false
			} else if i == 0 || !is_ascii_alnum(s[i - 1]) {
				sg = true
			}
		}
	}
	return d, sg, bt, e
}

// O(N) single-pass scan for the real closing `</parameter>` tag, ignoring tags inside
// quoted strings, nested `<parameter=...>...</parameter>` blocks, or non-boundary prose,
// while recovering cleanly from unpaired quotes (e.g. `5"`, `'em`) when followed by a
// confirmed structural XML tag boundary.
pub fn find_valid_param_close(s string, allow_unclosed_quote bool) int {
	idx, _ := find_valid_param_close_incremental(s, 0, false, false, false, false, 1,
		allow_unclosed_quote, false)
	return idx
}

pub fn find_valid_param_close_with_len(s string, allow_unclosed_quote bool, allow_eof bool) (int, int) {
	return find_valid_param_close_incremental(s, 0, false, false, false, false, 1,
		allow_unclosed_quote, allow_eof)
}

fn find_valid_param_close_incremental(s string, start_pos int, init_d bool, init_s bool, init_bt bool, init_esc bool, init_depth int, allow_unclosed_quote bool, allow_eof bool) (int, int) {
	mut pos := start_pos
	mut q_pos := start_pos
	mut in_d := init_d
	mut in_s := init_s
	mut in_bt := init_bt
	mut esc := init_esc
	mut depth := init_depth
	mut fallback_close := -1
	mut fallback_len := 12

	for pos < s.len {
		no_s, no_end, _ := find_param_open_tag(s, pos)
		next_open := if no_s >= 0 { no_s } else { s.len }
		next_close, close_len := find_next_param_close_tag(s, pos, allow_eof)
		if next_close < 0 && next_open >= s.len {
			break
		}
		if next_open < next_close || (next_close < 0 && next_open < s.len) {
			in_d, in_s, in_bt, esc = advance_quote_state(s, q_pos, next_open, in_d, in_s,
				in_bt, esc)
			q_pos = next_open
			if !allow_unclosed_quote && (in_d || in_s || in_bt) {
				pos = no_end
				continue
			}
			// Missing `</parameter>` recovery: if a new `<parameter=...>` appears outside quotes
			// at depth == 1 and has a single closing `</parameter>` followed by another boundary
			// (no nested second `</parameter>`), implicitly close the current parameter at next_open.
			if depth == 1 && next_close > no_end {
				after_nc, _ := find_next_param_close_tag(s, next_close + close_len, allow_eof)
				tail_after_nc := s[next_close + close_len..].trim_left(' \n\r\t')
				if after_nc < 0 && (allow_eof || is_confirmed_tool_boundary(tail_after_nc)) {
					return next_open, 0
				}
			}
			if depth == 1 && next_close < 0 && allow_unclosed_quote {
				return next_open, 0
			}
			depth++
			pos = no_end
			continue
		}
		if next_close < 0 {
			break
		}
		in_d, in_s, in_bt, esc = advance_quote_state(s, q_pos, next_close, in_d, in_s, in_bt,
			esc)
		q_pos = next_close
		tail := s[next_close + close_len..]
		trimmed_tail := tail.trim_left(' \n\r\t')
		if !allow_unclosed_quote && (in_d || in_s || in_bt) {
			quote_reclosed := (in_d && tail.contains('"')) || (in_s && tail.contains("'"))
				|| (in_bt && tail.contains('`'))
			if !quote_reclosed && depth == 1 && fallback_close < 0
				&& is_strong_unpaired_quote_boundary(trimmed_tail) {
				fallback_close = next_close
				fallback_len = close_len
			}
			pos = next_close + close_len
			continue
		}
		if depth > 1 {
			depth--
			pos = next_close + close_len
			continue
		}
		if trimmed_tail.len == 0 && !allow_unclosed_quote {
			return -1, 0
		}
		if !allow_unclosed_quote && trimmed_tail.starts_with('<')
			&& ('</function>'.starts_with(trimmed_tail) || '</func>'.starts_with(trimmed_tail)
				|| '</tool_call>'.starts_with(trimmed_tail)
				|| '</toolcall>'.starts_with(trimmed_tail)
				|| '</tool_calls>'.starts_with(trimmed_tail)
				|| '</function_call>'.starts_with(trimmed_tail)
				|| is_partial_param_open_prefix(trimmed_tail)) && trimmed_tail !in [
			'</function>',
			'</func>',
			'</tool_call>',
			'</toolcall>',
			'</tool_calls>',
			'</function_call>',
		] && !is_confirmed_tool_boundary(trimmed_tail) {
			return -1, 0
		}
		if is_valid_tool_boundary(tail) {
			return next_close, close_len
		}
		pos = next_close + close_len
	}
	if fallback_close >= 0 {
		return fallback_close, fallback_len
	}
	return -1, 0
}

fn json_obj_to_args_map(obj map[string]json2.Any) map[string]string {
	mut args := map[string]string{}
	for k, v in obj {
		args[k] = match v {
			string { v }
			else { v.json_str() }
		}
	}
	return args
}

fn decode_json_args_any_map(raw string) ?map[string]json2.Any {
	trimmed := raw.trim_space()
	if trimmed.len == 0 || trimmed[0] != `{` {
		return none
	}
	if d := json2.decode[json2.Any](trimmed) {
		if d is map[string]json2.Any {
			return d
		}
		return none
	}
	cleaned := strip_trailing_json_commas(trimmed)
	if d := json2.decode[json2.Any](cleaned) {
		if d is map[string]json2.Any {
			return d
		}
		return none
	}
	if rep := repair_json_container(trimmed, 'object') {
		if d := json2.decode[json2.Any](rep) {
			if d is map[string]json2.Any {
				return d
			}
		}
	}
	repaired := strip_trailing_json_commas(repair_relaxed_json(cleaned))
	if d := json2.decode[json2.Any](repaired) {
		if d is map[string]json2.Any {
			return d
		}
	}
	return none
}

fn parse_json_args_object(raw string) ?map[string]string {
	obj := decode_json_args_any_map(raw) or { return none }
	return json_obj_to_args_map(obj)
}

fn extract_mistral_v15_name(header string) string {
	base := if cid := header.index('[CALL_ID]') {
		header[..cid]
	} else {
		header
	}
	return base.trim_space()
}

// Extract Mistral v15 `[CALL_ID]<id>` when present and a valid 9-char ASCII alphanumeric ID.
fn extract_mistral_v15_call_id(header string) string {
	cid := header.index('[CALL_ID]') or { return '' }
	raw_id := header[cid + 9..].trim_space()
	if raw_id.len != 9 {
		return ''
	}
	for ch in raw_id {
		if !((ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) || (ch >= `0` && ch <= `9`)) {
			return ''
		}
	}
	return raw_id
}

// Mistral v15 tool names are single identifiers (e.g. `get_weather`, `functions.bash`).
// Prose, whitespace, or punctuation in the header means the model emitted a malformed
// `[TOOL_CALLS]` marker and must not be parsed as a real call or leaked as content.
fn is_valid_mistral_v15_tool_name(name string) bool {
	if name.len == 0 || name.len > 128 {
		return false
	}
	for ch in name {
		if (ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) || (ch >= `0` && ch <= `9`)
			|| ch == `_` || ch == `-` || ch == `.` || ch == `:` {
			continue
		}
		return false
	}
	return true
}

// Parse JSON-format tool call inside `<tool_call>{...}</tool_call>`.
fn parse_json_tool_call(raw string) ?ParsedToolCall {
	trimmed := raw.trim_space()
	mut decoded := json2.Any(json2.Null{})
	if trimmed.starts_with('{') {
		if d := json2.decode[json2.Any](trimmed) {
			decoded = d
		}
	}
	if decoded !is map[string]json2.Any {
		unwrapped := strip_markdown_code_fence(trimmed)
		if !unwrapped.starts_with('{') || !is_json_structurally_balanced(unwrapped) {
			return none
		}
		cleaned := strip_trailing_json_commas(unwrapped)
		if d := json2.decode[json2.Any](cleaned) {
			decoded = d
		} else {
			repaired := strip_trailing_json_commas(repair_relaxed_json(cleaned))
			decoded = json2.decode[json2.Any](repaired) or { return none }
		}
	}
	if decoded !is map[string]json2.Any {
		return none
	}
	obj := decoded as map[string]json2.Any
	name := (obj['name'] or { return none }).str().trim_space()
	if name.len == 0 {
		return none
	}
	mut args := map[string]string{}
	args_any := obj['arguments'] or { obj['parameters'] or { json2.Any(json2.Null{}) } }
	match args_any {
		map[string]json2.Any {
			args = json_obj_to_args_map(args_any)
		}
		string {
			if inner := json2.decode[json2.Any](args_any) {
				if inner is map[string]json2.Any {
					args = json_obj_to_args_map(inner as map[string]json2.Any)
				}
			}
		}
		else {}
	}
	return ParsedToolCall{
		name: name
		args: args
	}
}

// Trailing partial-tag holdback: returns split index before any `<...` prefix of `tags`, or `s.len`.
fn partial_tag_split(s string, tags []string) int {
	last_lt := s.last_index('<') or { -1 }
	last_br := s.last_index('[') or { -1 }
	idx := if last_lt > last_br { last_lt } else { last_br }
	if idx < 0 {
		return s.len
	}
	suffix := s[idx..]
	for tag in tags {
		if tag.starts_with(suffix) && suffix.len < tag.len {
			return idx
		}
	}
	return s.len
}

fn match_tool_call_opener_len(s string) int {
	for tag in tool_call_openers {
		if s.starts_with(tag) {
			return tag.len
		}
	}
	return 0
}

fn match_func_closer_len(s string) int {
	for stem in func_closer_stems {
		if s.starts_with(stem) {
			if s.len > stem.len && s[stem.len] == `>` {
				return stem.len + 1
			}
			if s.len == stem.len {
				return stem.len
			}
			ch := s[stem.len]
			if !is_ascii_alnum(ch) {
				if s.len == stem.len + 1 {
					return stem.len + 1
				}
				rem := s[stem.len + 1..].trim_left(' \n\r\t')
				if rem.len == 0 || match_tool_call_closer_len(rem) > 0 {
					return stem.len + 1
				}
			}
		}
	}
	return 0
}

fn find_tool_call_closer(s string, scan_start int) (int, int) {
	first_close := s.index_after('</', scan_start) or { return -1, 0 }
	mut best := -1
	mut clen := 0
	for stem in tool_call_closer_stems {
		if idx := s.index_after(stem, first_close) {
			after := idx + stem.len
			mut l := 0
			if after < s.len && s[after] == `>` {
				l = stem.len + 1
			} else if after < s.len && !is_ascii_alnum(s[after]) {
				l = stem.len + 1
			}
			if l > 0 && (best < 0 || idx < best) {
				best = idx
				clen = l
			}
		}
	}
	return best, clen
}

fn match_tool_call_closer_len(s string) int {
	for stem in tool_call_closer_stems {
		if s.starts_with(stem) {
			if s.len > stem.len && s[stem.len] == `>` {
				return stem.len + 1
			}
			if s.len > stem.len && !is_ascii_alnum(s[stem.len]) {
				return stem.len + 1
			}
		}
	}
	return 0
}

// Parse `<function=NAME>`, `<func=NAME>`, or `<function name="NAME">`.
fn find_function_opener(s string) (int, int, string) {
	first_f := s.index('<func') or { return -1, 0, '' }
	for prefix in ['<function=', '<func='] {
		if fs := s.index_after(prefix, first_f) {
			if gt := s.index_after('>', fs + prefix.len) {
				name := s[fs + prefix.len..gt].trim_space().trim('"\'')
				return fs, gt + 1, name
			}
		}
	}
	if fs := s.index_after('<function ', first_f) {
		if gt := s.index_after('>', fs + 10) {
			inside := s[fs + 10..gt].trim_space()
			if inside.starts_with('name=') {
				name := inside[5..].trim_space().trim('"\'')
				return fs, gt + 1, name
			}
		}
	}
	return -1, 0, ''
}

fn trim_bounded_xml_param_whitespace(raw string) string {
	mut val := raw
	if val.starts_with('\r\n') {
		val = val[2..]
	} else if val.starts_with('\n') {
		val = val[1..]
	}
	if val.ends_with('\r\n') {
		val = val[..val.len - 2]
	} else if val.ends_with('\n') {
		val = val[..val.len - 1]
	}
	// Empty-XML whitespace handling: if the entire body was only spaces/tabs/newlines, return ''.
	if val.len > 0 && val.trim(' \t\r\n').len == 0 && raw.trim(' \t\r\n').len == 0 {
		return ''
	}
	return val
}

fn (mut p StreamParser) reset_param_scan() {
	p.param_scan_pos, p.param_emitted_len = 0, 0
	p.param_in_double, p.param_in_single, p.param_in_bt, p.param_escaped = false, false, false, false
}

fn (mut p StreamParser) reset_json_tc_scan() {
	p.json_tc_started, p.json_tc_in_args, p.json_tc_done, p.json_tc_in_str, p.json_tc_str_emitted = false, false, false, false, false
	p.json_tc_name, p.json_tc_key, p.json_tc_pos = '', '', 0
}

// Decode a JSON string escape at `s[i] == '\\'`; returns bytes consumed or 0 if incomplete before `limit`.
fn decode_json_escape(s string, i int, limit int, mut sb strings.Builder) int {
	if i + 1 >= limit { return 0 }
	esc := s[i + 1]
	if esc == `u` {
		if i + 5 >= limit { return 0 }
		cp := strconv.parse_uint(s[i + 2..i + 6], 16, 32) or { sb.write_u8(`u`); return 2 }
		if cp >= 0xd800 && cp <= 0xdbff {
			if i + 6 >= limit { return 0 }
			if s[i + 6] == `\\` && (i + 11 >= limit) { return 0 }
			if s[i + 6] == `\\` && s[i + 7] == `u` {
				lo := strconv.parse_uint(s[i + 8..i + 12], 16, 32) or { u64(0) }
				if lo >= 0xdc00 && lo <= 0xdfff { sb.write_string(rune(0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00)).str()); return 12 }
			}
			sb.write_string(rune(0xfffd).str()); return 6
		}
		if cp >= 0xdc00 && cp <= 0xdfff {
			sb.write_string(rune(0xfffd).str()); return 6
		}
		sb.write_string(rune(cp).str()); return 6
	}
	sb.write_u8(match esc { `"` { `"` } `\\` { `\\` } `/` { `/` } `n` { `\n` } `r` { `\r` } `t` { `\t` } `b` { u8(0x08) } `f` { u8(0x0c) } else { esc } })
	return 2
}

// Scan JSON string body starting at `start` (past opening `"`). Returns (decoded, next_pos, closed).
fn scan_json_str_chunk(s string, start int, limit int) (string, int, bool) {
	mut i := start
	for i < limit {
		ch := s[i]
		if ch == `"` {
			return s[start..i], i + 1, true
		}
		if ch == `\\` {
			break
		}
		i++
	}
	if i >= limit {
		return s[start..limit], limit, false
	}
	mut sb := strings.new_builder(limit - start)
	if i > start {
		sb.write_string(s[start..i])
	}
	for i < limit {
		if s[i] == `"` {
			return sb.str(), i + 1, true
		}
		if s[i] == `\\` {
			n := decode_json_escape(s, i, limit, mut sb)
			if n == 0 {
				break
			}
			i += n
		} else {
			sb.write_u8(s[i])
			i++
		}
	}
	return sb.str(), i, false
}

fn skip_json_value_end(s string, start int, limit int) (int, bool) {
	if start >= limit { return 0, false }
	if s[start] == `"` {
		mut esc := false
		for i := start + 1; i < limit; i++ {
			ch := s[i]
			if esc {
				esc = false
			} else if ch == `\\` {
				esc = true
			} else if ch == `"` {
				return i + 1, true
			}
		}
		return 0, false
	}
	if s[start] == `{` || s[start] == `[` {
		mut depth, mut in_s, mut esc := 0, false, false
		for i := start; i < limit; i++ {
			ch := s[i]
			if in_s {
				if esc { esc = false } else if ch == `\\` { esc = true } else if ch == `"` { in_s = false }
			} else if ch == `"` { in_s = true } else if ch == `{` || ch == `[` { depth++ } else if ch == `}` || ch == `]` {
				depth--; if depth == 0 { return i + 1, true }
			}
		}
		return 0, false
	}
	for i := start; i < limit; i++ { if s[i] in [`,`, `}`, `]`, ` `, `\t`, `\r`, `\n`] { return i, true } }
	return 0, false
}

fn (mut p StreamParser) scan_json_tool_call_deltas(limit int, mut out []StreamDelta) {
	if p.json_tc_done || limit <= p.json_tc_pos { return }
	s := p.buf
	if p.json_tc_pos == 0 {
		mut i := 0
		for i < limit && s[i] in [` `, `\t`, `\r`, `\n`] { i++ }
		if i >= limit { return }
		if s[i] != `{` { p.json_tc_done = true; return }
		p.json_tc_pos = i + 1
	}
	for p.json_tc_pos < limit && !p.json_tc_done {
		if p.json_tc_in_str {
			chunk, next_i, closed := scan_json_str_chunk(s, p.json_tc_pos, limit)
			if chunk.len > 0 {
				p.json_tc_str_emitted = true
				out << StreamDelta{ tool_call_delta: ToolCallDelta{ index: p.tool_call_index, id: p.tool_call_id, name: p.json_tc_name, arg_key: p.json_tc_key, arg_delta: chunk } }
			}
			p.json_tc_pos = next_i
			if closed {
				if !p.json_tc_str_emitted && chunk.len == 0 {
					out << StreamDelta{ tool_call_delta: ToolCallDelta{ index: p.tool_call_index, id: p.tool_call_id, name: p.json_tc_name, arg_key: p.json_tc_key, arg_delta: '""', is_raw_json: true } }
				}
				p.json_tc_in_str, p.json_tc_str_emitted, p.json_tc_key = false, false, ''
				continue
			}
			return
		}
		mut pos := p.json_tc_pos
		for pos < limit && s[pos] in [` `, `\t`, `\r`, `\n`, `,`] { pos++ }
		if pos >= limit { p.json_tc_pos = pos; return }
		if s[pos] == `}` { p.json_tc_pos, p.json_tc_in_args, p.json_tc_done = pos + 1, false, true; return }
		if s[pos] != `"` { p.json_tc_done = true; return }
		key, mut np, kok := scan_json_str_chunk(s, pos + 1, limit)
		if !kok { p.json_tc_pos = pos; return }
		for np < limit && s[np] in [` `, `\t`, `\r`, `\n`] { np++ }
		if np >= limit { p.json_tc_pos = pos; return }
		if s[np] != `:` { p.json_tc_done = true; return }
		mut vp := np + 1
		for vp < limit && s[vp] in [` `, `\t`, `\r`, `\n`] { vp++ }
		if vp >= limit { p.json_tc_pos = pos; return }
		if !p.json_tc_in_args && key == 'name' && s[vp] == `"` {
			fn_name, ep, vok := scan_json_str_chunk(s, vp + 1, limit)
			if !vok { p.json_tc_pos = pos; return }
			p.json_tc_pos = ep
			if !p.json_tc_started && fn_name.len > 0 {
				p.json_tc_name = fn_name
			}
		} else if !p.json_tc_in_args && (key == 'arguments' || key == 'parameters') && p.json_tc_name.len > 0 && s[vp] == `{` {
			p.json_tc_started, p.json_tc_in_args, p.json_tc_pos = true, true, vp + 1
			out << StreamDelta{ tool_call_delta: ToolCallDelta{ index: p.tool_call_index, id: p.tool_call_id, name: p.json_tc_name, is_start: true } }
		} else if p.json_tc_in_args && s[vp] == `"` {
			p.json_tc_key, p.json_tc_in_str, p.json_tc_str_emitted, p.json_tc_pos = key, true, false, vp + 1
		} else if p.json_tc_in_args {
			ep, vok := skip_json_value_end(s, vp, limit)
			if !vok { p.json_tc_pos = pos; return }
			raw_val := s[vp..ep].trim_space()
			if raw_val.len > 0 {
				out << StreamDelta{
					tool_call_delta: ToolCallDelta{
						index:       p.tool_call_index
						id:          p.tool_call_id
						name:        p.json_tc_name
						arg_key:     key
						arg_delta:   raw_val
						is_raw_json: true
					}
				}
			}
			p.json_tc_pos = ep
		} else {
			ep, vok := skip_json_value_end(s, vp, limit)
			if !vok { p.json_tc_pos = pos; return }
			p.json_tc_pos = ep
		}
	}
}
