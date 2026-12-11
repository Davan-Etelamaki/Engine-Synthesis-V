module cognition

import json2
import strings
import tokenizer

fn write_canonical_json_any(mut sb strings.Builder, val json2.Any) {
	match val {
		map[string]json2.Any {
			mut keys := []string{cap: val.len}
			for k, _ in val {
				if k == 'uniqueItems' {
					continue
				}
				keys << k
			}
			keys.sort()
			sb.write_u8(`{`)
			for i, k in keys {
				if i > 0 {
					sb.write_u8(`,`)
				}
				sb.write_string(json2.encode(k))
				sb.write_u8(`:`)
				write_canonical_json_any(mut sb, val[k] or { json2.null })
			}
			sb.write_u8(`}`)
		}
		[]json2.Any {
			sb.write_u8(`[`)
			for i, elem in val {
				if i > 0 {
					sb.write_u8(`,`)
				}
				write_canonical_json_any(mut sb, elem)
			}
			sb.write_u8(`]`)
		}
		string {
			sb.write_string(json2.encode(val))
		}
		bool {
			if val {
				sb.write_string('true')
			} else {
				sb.write_string('false')
			}
		}
		json2.Null {
			sb.write_string('null')
		}
		else {
			sb.write_string(val.json_str())
		}
	}
}

// Strips unsupported `uniqueItems` keywords recursively and emits deterministic
// key-sorted JSON so json_fsm never rejects valid OpenAI/vLLM tool schemas.
pub fn strip_unique_items_schema(schema_json string) string {
	trimmed := schema_json.trim_space()
	if trimmed.len == 0 {
		return schema_json
	}
	parsed := json2.decode[json2.Any](trimmed) or { return schema_json }
	mut sb := strings.new_builder(trimmed.len)
	write_canonical_json_any(mut sb, parsed)
	return sb.str()
}

// Deterministically sorts tools by function.name and canonicalizes each tool's
// parameter schema JSON (sorting keys and stripping unsupported uniqueItems).
pub fn canonicalize_tools(tools []tokenizer.ChatTool) []tokenizer.ChatTool {
	mut out := []tokenizer.ChatTool{cap: tools.len}
	for t in tools {
		out << tokenizer.ChatTool{
			tool_type: t.tool_type
			function:  tokenizer.ChatToolFunction{
				name:        t.function.name
				description: t.function.description
				parameters:  strip_unique_items_schema(t.function.parameters)
			}
		}
	}
	out.sort_with_compare(fn (a &tokenizer.ChatTool, b &tokenizer.ChatTool) int {
		if a.function.name < b.function.name {
			return -1
		}
		if a.function.name > b.function.name {
			return 1
		}
		if a.tool_type < b.tool_type {
			return -1
		}
		if a.tool_type > b.tool_type {
			return 1
		}
		if a.function.description < b.function.description {
			return -1
		}
		if a.function.description > b.function.description {
			return 1
		}
		if a.function.parameters < b.function.parameters {
			return -1
		}
		if a.function.parameters > b.function.parameters {
			return 1
		}
		return 0
	})
	return out
}

// ===== D3-06: Prefix-cache stability for tool/history rendering =====

fn skip_ws_idx(s string, start int) int {
	mut i := start
	for i < s.len && (s[i] == ` ` || s[i] == `\t` || s[i] == `\n` || s[i] == `\r`) {
		i++
	}
	return i
}

fn scan_json_string_end(s string, start int) int {
	if start >= s.len || s[start] != `"` {
		return -1
	}
	mut i := start + 1
	for i < s.len {
		ch := s[i]
		if ch == `\\` {
			i += 2
			continue
		}
		if ch == `"` {
			return i + 1
		}
		i++
	}
	return -1
}

// Recursively rewrite valid JSON into compact canonical form while strictly preserving
// the original object key insertion order (so historical tool_calls match live emission).
fn write_ordered_json_value(s string, start int, mut sb strings.Builder) (int, bool) {
	mut i := skip_ws_idx(s, start)
	if i >= s.len {
		return i, false
	}
	ch := s[i]
	if ch == `{` {
		sb.write_u8(`{`)
		i = skip_ws_idx(s, i + 1)
		if i < s.len && s[i] == `}` {
			sb.write_u8(`}`)
			return i + 1, true
		}
		mut first := true
		for i < s.len {
			if !first {
				if s[i] != `,` {
					return i, false
				}
				sb.write_u8(`,`)
				i = skip_ws_idx(s, i + 1)
			}
			first = false
			key_end := scan_json_string_end(s, i)
			if key_end < 0 {
				return i, false
			}
			sb.write_string(s[i..key_end])
			i = skip_ws_idx(s, key_end)
			if i >= s.len || s[i] != `:` {
				return i, false
			}
			sb.write_u8(`:`)
			next_i, ok := write_ordered_json_value(s, i + 1, mut sb)
			if !ok {
				return next_i, false
			}
			i = skip_ws_idx(s, next_i)
			if i < s.len && s[i] == `}` {
				sb.write_u8(`}`)
				return i + 1, true
			}
		}
		return i, false
	}
	if ch == `[` {
		sb.write_u8(`[`)
		i = skip_ws_idx(s, i + 1)
		if i < s.len && s[i] == `]` {
			sb.write_u8(`]`)
			return i + 1, true
		}
		mut first := true
		for i < s.len {
			if !first {
				if s[i] != `,` {
					return i, false
				}
				sb.write_u8(`,`)
				i = skip_ws_idx(s, i + 1)
			}
			first = false
			next_i, ok := write_ordered_json_value(s, i, mut sb)
			if !ok {
				return next_i, false
			}
			i = skip_ws_idx(s, next_i)
			if i < s.len && s[i] == `]` {
				sb.write_u8(`]`)
				return i + 1, true
			}
		}
		return i, false
	}
	if ch == `"` {
		end := scan_json_string_end(s, i)
		if end < 0 {
			return i, false
		}
		sb.write_string(s[i..end])
		return end, true
	}
	// Primitive (number, true, false, null)
	prim_start := i
	for i < s.len && s[i] != `,` && s[i] != `}` && s[i] != `]` && s[i] != ` ` && s[i] != `\t`
		&& s[i] != `\n` && s[i] != `\r` {
		i++
	}
	if i == prim_start {
		return i, false
	}
	lit := s[prim_start..i]
	if lit != 'true' && lit != 'false' && lit != 'null' && !is_valid_json_number_literal(lit) {
		return i, false
	}
	sb.write_string(lit)
	return i, true
}

// Extract top-level JSON object keys in their exact insertion order.
pub fn extract_json_keys_in_order(raw string) []string {
	mut keys := []string{}
	mut i := skip_ws_idx(raw, 0)
	if i >= raw.len || raw[i] != `{` {
		return keys
	}
	i = skip_ws_idx(raw, i + 1)
	if i < raw.len && raw[i] == `}` {
		return keys
	}
	mut scratch := strings.new_builder(64)
	for i < raw.len {
		key_end := scan_json_string_end(raw, i)
		if key_end < 0 {
			break
		}
		if decoded_k := json2.decode[string](raw[i..key_end]) {
			keys << decoded_k
		}
		i = skip_ws_idx(raw, key_end)
		if i >= raw.len || raw[i] != `:` {
			break
		}
		next_i, ok := write_ordered_json_value(raw, i + 1, mut scratch)
		if !ok {
			break
		}
		i = skip_ws_idx(raw, next_i)
		if i >= raw.len || raw[i] != `,` {
			break
		}
		i = skip_ws_idx(raw, i + 1)
	}
	return keys
}

// Compact-canonicalize a JSON document while preserving exact object key order.
// Also unwraps double-encoded JSON strings (e.g. `"{\"b\":1,\"a\":2}"` -> `{"b":1,"a":2}`).
pub fn canonicalize_json_preserve_order(raw string) string {
	trimmed := raw.trim_space()
	if trimmed.len == 0 {
		return '{}'
	}
	mut target := trimmed
	if target.len >= 2 && target[0] == `"` && target[target.len - 1] == `"` {
		if decoded := json2.decode[string](target) {
			inner := decoded.trim_space()
			if inner.len > 0 && (inner[0] == `{` || inner[0] == `[`) {
				target = inner
			}
		}
	}
	mut sb := strings.new_builder(target.len)
	end_i, ok := write_ordered_json_value(target, 0, mut sb)
	if ok && skip_ws_idx(target, end_i) == target.len {
		return sb.str()
	}
	return trimmed
}

// Canonicalize every historical assistant `tool_calls[].arguments` payload in-place
// (compact JSON preserving original key order) so multi-turn prompt prefixes stay
// byte-identical for KV prefix cache hits.
pub fn canonicalize_history_tool_calls(msgs []tokenizer.ChatMessage) []tokenizer.ChatMessage {
	mut out := []tokenizer.ChatMessage{cap: msgs.len}
	for m in msgs {
		if m.tool_calls.len == 0 {
			out << m
			continue
		}
		mut canon_tcs := []tokenizer.ChatToolCall{cap: m.tool_calls.len}
		for tc in m.tool_calls {
			canon_tcs << tokenizer.ChatToolCall{
				id:        tc.id
				call_type: tc.call_type
				name:      tc.name
				arguments: canonicalize_json_preserve_order(tc.arguments)
			}
		}
		out << tokenizer.ChatMessage{
			role:              m.role
			content:           m.content
			reasoning_content: m.reasoning_content
			tool_calls:        canon_tcs
			tool_call_id:      m.tool_call_id
			name:              m.name
			images:            m.images
		}
	}
	return out
}

// Reorder each contiguous run of `role == 'tool'` messages immediately following an
// assistant message with `tool_calls` so the tool results appear in the exact order
// of the assistant's `tool_calls[].id` list (stabilizing parallel tool-call prefixes).
pub fn reorder_tool_results(msgs []tokenizer.ChatMessage) []tokenizer.ChatMessage {
	mut out := []tokenizer.ChatMessage{cap: msgs.len}
	mut i := 0
	for i < msgs.len {
		m := msgs[i]
		out << m
		i++
		if m.role == 'assistant' && m.tool_calls.len > 1 {
			mut run_end := i
			for run_end < msgs.len && msgs[run_end].role == 'tool' {
				run_end++
			}
			run_len := run_end - i
			if run_len > 1 {
				mut used := []bool{len: run_len}
				for tc in m.tool_calls {
					if tc.id.len == 0 {
						continue
					}
					for k := 0; k < run_len; k++ {
						if !used[k] && msgs[i + k].tool_call_id == tc.id {
							out << msgs[i + k]
							used[k] = true
							break
						}
					}
				}
				// Append any unmatched tool messages in their original relative order.
				for k := 0; k < run_len; k++ {
					if !used[k] {
						out << msgs[i + k]
					}
				}
				i = run_end
			}
		}
	}
	return out
}

fn is_billing_stamp_line(line string) bool {
	low := line.trim_space().to_lower()
	return low.starts_with('x-anthropic-billing-header:')
		|| low.starts_with('billing-header:')
		|| (low.contains('cc_version=') && low.contains('cch='))
}

// Pin volatile per-request Anthropic billing-stamp lines in system/developer messages
// to `pinned_stamp` (capturing the first seen stamp when `pinned_stamp` is empty) so
// changing `cch=` hashes do not invalidate the KV prefix cache across turns.
pub fn pin_billing_stamps(msgs []tokenizer.ChatMessage, pinned_stamp string) ([]tokenizer.ChatMessage, string) {
	mut active_stamp := pinned_stamp
	mut out := []tokenizer.ChatMessage{cap: msgs.len}
	for m in msgs {
		if (m.role != 'system' && m.role != 'developer') || m.content.len == 0 {
			out << m
			continue
		}
		lines := m.content.split('\n')
		mut changed := false
		mut new_lines := []string{cap: lines.len}
		for line in lines {
			if is_billing_stamp_line(line) {
				if active_stamp.len == 0 {
					active_stamp = line
					new_lines << line
				} else {
					if line != active_stamp {
						changed = true
					}
					new_lines << active_stamp
				}
			} else {
				new_lines << line
			}
		}
		if changed {
			out << tokenizer.ChatMessage{
				role:              m.role
				content:           new_lines.join('\n')
				reasoning_content: m.reasoning_content
				tool_calls:        m.tool_calls
				tool_call_id:      m.tool_call_id
				name:              m.name
				images:            m.images
			}
		} else {
			out << m
		}
	}
	return out, active_stamp
}

// Full D3-06 prefix-stability pipeline: pin billing stamps, canonicalize historical
// tool_calls preserving key order, and reorder parallel tool results by tool_call_id.
pub fn canonicalize_chat_history(msgs []tokenizer.ChatMessage, pinned_billing_stamp string) ([]tokenizer.ChatMessage, string) {
	pinned_msgs, stamp := pin_billing_stamps(msgs, pinned_billing_stamp)
	canon_msgs := canonicalize_history_tool_calls(pinned_msgs)
	reordered := reorder_tool_results(canon_msgs)
	return reordered, stamp
}
