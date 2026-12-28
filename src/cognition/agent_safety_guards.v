// Cognition safety & tool-boundary guards:
//   - Sorted-key JSON tool-loop detector (soft=3 / hard=5)
//   - Code-fence suppression state (inCodeBlock)
//   - Zero-raw-text stall enum
//   - ErrorContextBudget (256 B head / 512 B tail, UTF-8 safe)
//   - 6 tool exposure tiers + reserved names + banned broad prefixes
//   - Escape-aware has_unterminated_string
//   - Shell telemetry lexer
//   - Outgoing-only PII redaction guard
//   - PostToolUse is_error non-masking normalizer
module cognition

import crypto.sha256
import json2
import strings

const loop_soft_threshold = 3
const loop_hard_threshold = 5
const err_ctx_head_bytes = 256
const err_ctx_tail_bytes = 512

pub enum StallKind {
	none
	loop_soft
	loop_hard
	empty_output
	repeated_error
	budget_exhausted
}

pub enum ToolExposureTier {
	core
	workspace
	network
	privileged
	admin
	internal
}

const tool_loop_max_keys = 1024

pub struct ToolLoopDetector {
mut:
	counts map[string]int
	order  []string
}

fn canonicalize_json_any(v json2.Any) string {
	if v is map[string]json2.Any {
		m := v.as_map()
		mut keys := m.keys()
		keys.sort()
		mut parts := []string{cap: keys.len}
		for k in keys {
			val := m[k] or { json2.Any(json2.Null{}) }
			parts << '${json2.encode(k)}:${canonicalize_json_any(val)}'
		}
		return '{${parts.join(',')}}'
	}
	if v is []json2.Any {
		arr := v.as_array()
		mut parts := []string{cap: arr.len}
		for item in arr {
			parts << canonicalize_json_any(item)
		}
		return '[${parts.join(',')}]'
	}
	return v.json_str()
}

pub fn canonical_tool_call_key(tool_name string, args_json string) string {
	trimmed := args_json.trim_space()
	canon_args := if trimmed.len == 0 {
		'{}'
	} else {
		dec := json2.decode[json2.Any](trimmed) or {
			return '${tool_name.trim_space()}:raw:${sha256.hexhash(trimmed)}'
		}
		canonicalize_json_any(dec)
	}
	return '${tool_name.trim_space()}:${canon_args}'
}

// observe records one tool call using sorted-key canonical JSON and returns
// StallKind.loop_soft at 3 repeats or StallKind.loop_hard at 5 repeats.
pub fn (mut d ToolLoopDetector) observe(tool_name string, args_json string) StallKind {
	key := canonical_tool_call_key(tool_name, args_json)
	if key in d.counts {
		idx := d.order.index(key)
		if idx >= 0 {
			d.order.delete(idx)
			d.order << key
		}
	} else {
		for d.counts.len >= tool_loop_max_keys && d.order.len > 0 {
			evict := d.order[0]
			d.order.delete(0)
			d.counts.delete(evict)
		}
		d.order << key
	}
	next := (d.counts[key] or { 0 }) + 1
	d.counts[key] = next
	if next >= loop_hard_threshold {
		return .loop_hard
	}
	if next >= loop_soft_threshold {
		return .loop_soft
	}
	return .none
}

pub struct CodeFenceTracker {
pub mut:
	in_code_block bool
}

// step updates in_code_block across streaming text lines so directive/tag
// parsers stay suppressed inside triple-backtick fenced blocks.
pub fn (mut f CodeFenceTracker) step(text string) bool {
	mut pos := 0
	for {
		idx := text.index_after('```', pos) or { break }
		f.in_code_block = !f.in_code_block
		pos = idx + 3
	}
	return f.in_code_block
}

fn utf8_safe_prefix(s string, max_bytes int) string {
	if s.len <= max_bytes {
		return s
	}
	mut end := max_bytes
	for end > 0 && (s[end] & 0xC0) == 0x80 {
		end--
	}
	return s[..end]
}

fn utf8_safe_suffix(s string, max_bytes int) string {
	if s.len <= max_bytes {
		return s
	}
	mut start := s.len - max_bytes
	for start < s.len && (s[start] & 0xC0) == 0x80 {
		start++
	}
	return s[start..]
}

// format_error_context_budget enforces a 256-byte head + 512-byte tail UTF-8
// safe window for error diagnostics.
pub fn format_error_context_budget(raw string) string {
	if raw.len <= err_ctx_head_bytes + err_ctx_tail_bytes {
		return raw
	}
	head := utf8_safe_prefix(raw, err_ctx_head_bytes)
	tail := utf8_safe_suffix(raw, err_ctx_tail_bytes)
	omitted := raw.len - head.len - tail.len
	return '${head}\n...[truncated ${omitted} bytes]...\n${tail}'
}

pub fn validate_tool_exposure_name(name string, tier ToolExposureTier) ! {
	trimmed := name.trim_space().to_lower()
	if trimmed.len == 0 {
		return error('tool_name_empty')
	}
	if tier != .internal && (trimmed == 'system' || trimmed == 'admin' || trimmed == 'root'
		|| trimmed == 'internal' || trimmed == '__proto__') {
		return error('tool_name_reserved')
	}
	for prefix in ['all_', 'any_', 'wildcard_', '*'] {
		if trimmed.starts_with(prefix) {
			return error('tool_name_banned_prefix')
		}
	}
}

// has_unterminated_string reports whether s ends inside an unclosed double-quoted
// string literal, properly tracking backslash escapes.
pub fn has_unterminated_string(s string) bool {
	mut in_str := false
	mut escaped := false
	for ch in s.bytes() {
		if escaped {
			escaped = false
			continue
		}
		if in_str {
			if ch == `\\` {
				escaped = true
			} else if ch == `"` {
				in_str = false
			}
		} else if ch == `"` {
			in_str = true
		}
	}
	return in_str
}

pub struct ShellSegment {
pub:
	argv []string
	op   string // '', '|', '&&', '||', ';'
}

// lex_shell_command splits a command string into quote-aware segments for
// safe telemetry classification without executing a shell.
pub fn lex_shell_command(cmd string) []ShellSegment {
	mut segments := []ShellSegment{}
	mut argv := []string{}
	mut cur := strings.new_builder(32)
	mut has_tok := false
	mut in_single := false
	mut in_double := false
	mut escaped := false
	mut i := 0
	for i < cmd.len {
		ch := cmd[i]
		if escaped {
			cur.write_u8(ch)
			has_tok = true
			escaped = false
			i++
			continue
		}
		if in_single {
			if ch == `'` {
				in_single = false
			} else {
				cur.write_u8(ch)
				has_tok = true
			}
			i++
			continue
		}
		if in_double {
			if ch == `\\` {
				escaped = true
			} else if ch == `"` {
				in_double = false
			} else {
				cur.write_u8(ch)
				has_tok = true
			}
			i++
			continue
		}
		if ch == `\\` {
			escaped = true
			i++
			continue
		}
		if ch == `'` {
			in_single = true
			has_tok = true
			i++
			continue
		}
		if ch == `"` {
			in_double = true
			has_tok = true
			i++
			continue
		}
		if ch == ` ` || ch == `\t` || ch == `\n` || ch == `\r` {
			if has_tok {
				argv << cur.str()
				cur = strings.new_builder(32)
				has_tok = false
			}
			i++
			continue
		}
		if ch == `;` || ch == `|` || ch == `&` {
			if has_tok {
				argv << cur.str()
				cur = strings.new_builder(32)
				has_tok = false
			}
			mut op := ch.ascii_str()
			if (ch == `|` || ch == `&`) && i + 1 < cmd.len && cmd[i + 1] == ch {
				op = if ch == `|` { '||' } else { '&&' }
				i++
			}
			if argv.len > 0 {
				segments << ShellSegment{
					argv: argv.clone()
					op:   op
				}
				argv.clear()
			}
			i++
			continue
		}
		cur.write_u8(ch)
		has_tok = true
		i++
	}
	if has_tok {
		argv << cur.str()
	}
	if argv.len > 0 {
		segments << ShellSegment{
			argv: argv.clone()
			op:   ''
		}
	}
	return segments
}

fn is_token_char_pii(b u8) bool {
	return (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`) || b == `-`
		|| b == `_` || b == `.`
}

// redact_outgoing_pii masks bearer tokens and API-key-shaped secrets from
// outgoing telemetry/diagnostic text without mutating internal runtime state.
pub fn redact_outgoing_pii(text string) string {
	mut out := text
	for prefix in ['Bearer ', 'bearer ', 'sk-', 'pk-'] {
		mut pos := 0
		for {
			idx := out.index_after(prefix, pos) or { break }
			mut end := idx + prefix.len
			for end < out.len && is_token_char_pii(out[end]) {
				end++
			}
			if end > idx + prefix.len + 4 {
				out = out[..idx + prefix.len] + '[REDACTED]' + out[end..]
				pos = idx + prefix.len + 10
			} else {
				pos = end
			}
		}
	}
	return out
}

pub struct PostToolUseOutcome {
pub:
	is_error bool
	payload  string
}

// normalize_post_tool_use_result ensures hook/post-processing never masks
// is_error=true back to false when a tool failed.
pub fn normalize_post_tool_use_result(original_is_error bool, hook_is_error bool, hook_payload string) PostToolUseOutcome {
	eff_err := original_is_error || hook_is_error
	eff_payload := if eff_err {
		format_error_context_budget(redact_outgoing_pii(hook_payload))
	} else {
		hook_payload
	}
	return PostToolUseOutcome{
		is_error: eff_err
		payload:  eff_payload
	}
}
