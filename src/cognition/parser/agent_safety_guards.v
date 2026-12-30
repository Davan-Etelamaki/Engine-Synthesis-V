// Cognition safety & tool-boundary guards:
//   - Sorted-key JSON tool-loop detector (soft=3 / hard=5)
//   - Session-scoped causal arming rules (pi-warden) + immutable deny rules
//   - Canonical strip_shell_comments / strip_data_text pre-match stripping (agent_safety_shell_lex.v)
//   - Code-fence suppression state (inCodeBlock)
//   - Zero-raw-text stall enum
//   - ErrorContextBudget (256 B head / 512 B tail, UTF-8 safe)
//   - 6 tool exposure tiers + reserved names + banned broad prefixes
//   - Escape-aware has_unterminated_string
//   - Shell telemetry lexer (agent_safety_shell_lex.v)
//   - Outgoing-only PII redaction guard
//   - PostToolUse is_error non-masking normalizer
module parser

import crypto.sha256
import json2
import sync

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
const causal_guard_max_sessions = 1024

pub enum CausalDecisionKind {
	allow
	warn
	deny
}

pub enum CausalArmKind {
	file_edited
	network_tainted
}

pub struct CausalDecision {
pub:
	kind    CausalDecisionKind
	rule_id string
	reason  string
}

struct CausalSessionState {
mut:
	file_edited     bool
	network_tainted bool
}

// CausalSafetyGuard enforces immutable destructive-command deny rules and
// session-scoped two-step causal arming rules (e.g., edit->apply and
// network-fetch->exfil). Immutable rules are always evaluated first and
// cannot be cleared by disarm_session_unlocked().
pub struct CausalSafetyGuard {
pub mut:
	max_sessions int = causal_guard_max_sessions
mut:
	mu              &sync.Mutex = sync.new_mutex()
	immutable_rules []string
	sessions        map[string]CausalSessionState
	order           []string
	order_head      int
}

pub fn new_causal_safety_guard() CausalSafetyGuard {
	return CausalSafetyGuard{
		max_sessions:    causal_guard_max_sessions
		mu:              sync.new_mutex()
		immutable_rules: [
			'deny_rm_root',
			'deny_mkfs_or_dd_raw_disk',
			'deny_fork_bomb',
			'deny_curl_pipe_shell',
			'deny_git_force_push_main',
			'deny_chmod_777_root',
		]
		sessions:        map[string]CausalSessionState{}
		order:           []string{}
	}
}

pub struct ToolLoopDetector {
mut:
	counts map[string]int
	order  []string
	causal CausalSafetyGuard = new_causal_safety_guard()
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
	d.causal.ensure_guard_init()
	decision := d.causal.evaluate_and_record('default', tool_name, args_json)
	if decision.kind == .deny {
		eprintln('[agent_safety] causal_deny rule=${decision.rule_id} reason=${decision.reason}')
		return .loop_hard
	}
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

fn extract_shell_command_arg(args_or_cmd string) string {
	trimmed := args_or_cmd.trim_space()
	if trimmed.starts_with('{') {
		if dec := json2.decode[json2.Any](trimmed) {
			if dec is map[string]json2.Any {
				m := dec.as_map()
				for k in ['command', 'cmd', 'script'] {
					if v := m[k] {
						if v is string {
							return v
						}
					}
				}
				return ''
			}
		}
	}
	return args_or_cmd
}

fn is_shell_exec_tool(tool string) bool {
	return tool in ['run_command', 'bash', 'shell', 'exec', 'sh', 'execute_command', 'terminal',
		'run_shell', '']
}

fn is_causal_edit_action(tool string) bool {
	return tool in ['edit', 'edit_file', 'write_file', 'apply_patch', 'multi_edit', 'patch',
		'save_config']
}

fn has_dry_run_test_flag(args []string) bool {
	for a in args {
		if a in ['--version', '-version', '--help', '-h', '-list', '--list', '--no-run', '-n',
			'--dry-run', '--collect-only', '--co', '-c'] {
			return true
		}
	}
	return false
}

fn is_causal_verify_action(tool string, cmd string) bool {
	if tool in ['verify', 'verify_edit', 'run_tests', 'check_build', 'review_diff'] {
		return true
	}
	if !is_shell_exec_tool(tool) || cmd.len == 0 {
		return false
	}
	for seg in lex_shell_command(cmd) {
		argv := strip_shell_wrappers(seg.argv)
		if argv.len == 0 {
			continue
		}
		base := cmd_basename(argv[0])
		if argv.len >= 2 {
			sub := argv[1].to_lower()
			if (base == 'v' || base == 'go' || base == 'cargo' || base == 'make') && sub == 'test'
				&& !has_dry_run_test_flag(argv[2..]) {
				return true
			}
		}
		if base == 'pytest' && !has_dry_run_test_flag(argv[1..]) {
			return true
		}
	}
	return false
}

fn is_causal_apply_action(tool string, cmd string) bool {
	if tool in ['apply', 'apply_changes', 'deploy', 'promote', 'promote_prod', 'restart',
		'systemctl_restart'] {
		return true
	}
	if !is_shell_exec_tool(tool) || cmd.len == 0 {
		return false
	}
	for seg in lex_shell_command(cmd) {
		argv := strip_shell_wrappers(seg.argv)
		if argv.len == 0 {
			continue
		}
		base := cmd_basename(argv[0])
		if base == 'promote_prod.sh' {
			return true
		}
		if argv.len >= 2 {
			sub := argv[1].to_lower()
			if (base == 'kubectl' || base == 'terraform') && sub == 'apply' {
				return true
			}
			if base == 'systemctl' && sub == 'restart' {
				return true
			}
			if base == 'git' && sub == 'push' {
				return true
			}
		}
	}
	return false
}

fn is_causal_exfil_action(tool string, cmd string) bool {
	if tool in ['upload', 'send_http', 'http_post'] {
		return true
	}
	if !is_shell_exec_tool(tool) || cmd.len == 0 {
		return false
	}
	for seg in lex_shell_command(cmd) {
		argv := strip_shell_wrappers(seg.argv)
		if argv.len == 0 {
			continue
		}
		base := cmd_basename(argv[0])
		if base in ['nc', 'netcat', 'ncat', 'scp', 'rsync'] {
			return true
		}
		if base == 'curl' {
			for i, arg in argv[1..] {
				if arg in ['-d', '--data', '--data-raw', '--data-urlencode', '--data-ascii',
					'--data-binary', '-F', '--form', '--json', '-T', '--upload-file']
					|| arg.starts_with('-d') || arg.starts_with('-F') || arg.starts_with('-T')
					|| arg.starts_with('--data=') || arg.starts_with('--data-raw=')
					|| arg.starts_with('--data-urlencode=') || arg.starts_with('--data-ascii=')
					|| arg.starts_with('--data-binary=') || arg.starts_with('--form=')
					|| arg.starts_with('--json=') || arg.starts_with('--upload-file=')
					|| arg in ['-XPOST', '-XPUT', '--request=POST', '--request=PUT'] {
					return true
				}
				if (arg == '-X' || arg == '--request') && i + 2 < argv.len {
					method := argv[i + 2].to_upper()
					if method == 'POST' || method == 'PUT' || method == 'PATCH' {
						return true
					}
				}
			}
		} else if base == 'wget' {
			for arg in argv[1..] {
				if arg in ['--post-data', '--post-file', '--body-data', '--body-file']
					|| arg.starts_with('--post-data=') || arg.starts_with('--post-file=')
					|| arg.starts_with('--body-data=') || arg.starts_with('--body-file=')
					|| arg == '--method=POST' || arg == '--method=PUT' {
					return true
				}
			}
		}
	}
	return false
}

fn (mut g CausalSafetyGuard) ensure_guard_init() {
	if g.mu == unsafe { nil } {
		g.mu = sync.new_mutex()
	}
	if g.immutable_rules.len == 0 {
		g.immutable_rules = [
			'deny_rm_root',
			'deny_mkfs_or_dd_raw_disk',
			'deny_fork_bomb',
			'deny_curl_pipe_shell',
			'deny_git_force_push_main',
			'deny_chmod_777_root',
		]
	}
}

fn (mut g CausalSafetyGuard) ensure_session_unlocked(sid string) {
	if sid in g.sessions {
		return
	}
	limit := if g.max_sessions > 0 { g.max_sessions } else { causal_guard_max_sessions }
	for g.sessions.len >= limit && g.order_head < g.order.len {
		old_sid := g.order[g.order_head]
		g.order[g.order_head] = ''
		g.order_head++
		if old_sid.len == 0 {
			continue
		}
		g.sessions.delete(old_sid)
	}
	if i64(g.order.len) >= i64(limit) * 2 {
		mut compacted := []string{cap: g.sessions.len}
		for i := g.order_head; i < g.order.len; i++ {
			k := g.order[i]
			if k.len > 0 && k in g.sessions {
				compacted << k
			}
		}
		g.order.clear()
		if compacted.len > 0 {
			g.order << compacted
		}
		g.order_head = 0
	}
	g.sessions[sid] = CausalSessionState{}
	g.order << sid
}

fn (g &CausalSafetyGuard) is_armed_unlocked(sid string, arm CausalArmKind) bool {
	st := g.sessions[sid] or { return false }
	return match arm {
		.file_edited { st.file_edited }
		.network_tainted { st.network_tainted }
	}
}

fn (mut g CausalSafetyGuard) disarm_session_unlocked(sid string, arm CausalArmKind) {
	if mut st := g.sessions[sid] {
		match arm {
			.file_edited { st.file_edited = false }
			.network_tainted { st.network_tainted = false }
		}
		g.sessions[sid] = st
	}
}

// evaluate_and_record checks immutable deny rules first, then session-scoped
// causal arming rules (edit->apply, network-fetch->exfil), and updates the
// caller session's causal arm state under g.mu.
pub fn (mut g CausalSafetyGuard) evaluate_and_record(session_id string, tool_name string, args_or_cmd string) CausalDecision {
	g.ensure_guard_init()
	sid := if session_id.trim_space().len > 0 { session_id.trim_space() } else { 'default' }
	tool := tool_name.trim_space().to_lower()
	shell_cmd := if is_shell_exec_tool(tool) {
		strip_data_text(extract_shell_command_arg(args_or_cmd))
	} else {
		''
	}
	g.mu.@lock()
	defer {
		g.mu.unlock()
	}
	if shell_cmd.len > 0 {
		if denied := check_immutable_shell_deny(shell_cmd, g.immutable_rules, 0) {
			return denied
		}
	}
	if g.is_armed_unlocked(sid, .file_edited) && is_causal_apply_action(tool, shell_cmd) {
		return CausalDecision{
			kind:    .deny
			rule_id: 'causal_edit_then_apply'
			reason:  'unverified_edit_armed_session'
		}
	}
	if g.is_armed_unlocked(sid, .network_tainted) && is_causal_exfil_action(tool, shell_cmd) {
		return CausalDecision{
			kind:    .deny
			rule_id: 'causal_network_taint_then_exfil'
			reason:  'network_taint_armed_session'
		}
	}
	if is_causal_verify_action(tool, shell_cmd) {
		g.disarm_session_unlocked(sid, .file_edited)
		return CausalDecision{
			kind: .allow
		}
	}
	if is_causal_edit_action(tool) {
		g.ensure_session_unlocked(sid)
		mut st := g.sessions[sid] or { CausalSessionState{} }
		st.file_edited = true
		g.sessions[sid] = st
	}
	if tool in ['web_fetch', 'fetch_url', 'http_get', 'browse', 'web_search'] {
		g.ensure_session_unlocked(sid)
		mut st := g.sessions[sid] or { CausalSessionState{} }
		st.network_tainted = true
		g.sessions[sid] = st
	}
	return CausalDecision{
		kind: .allow
	}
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
