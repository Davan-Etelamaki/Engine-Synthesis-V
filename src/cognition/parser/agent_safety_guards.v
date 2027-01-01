// Cognition safety & tool-boundary guards:
//   - Sorted-key JSON tool-loop detector (soft=3 / hard=5)
//   - Bounded linear-time Thompson-NFA regex matcher for immutable deny rules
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

pub const thompson_max_pattern_len = 256
pub const thompson_max_nfa_states = 512
const thompson_max_depth = 32

enum NfaStateKind {
	match_state
	literal
	any
	char_class
	split
	anchor_start
	anchor_end
}

struct NfaState {
mut:
	kind     NfaStateKind
	byte_val u8
	bits     [32]u8
	out      int = -1
	out1     int = -1
}

struct NfaPatch {
	state_idx int
	is_out1   bool
}

struct NfaFrag {
	start int
	outs  []NfaPatch
}

pub struct ThompsonMatchResult {
pub:
	matched bool
	steps   int
}

pub struct ThompsonNfa {
	pattern string
	start   int
	states  []NfaState
}

struct NfaCompiler {
	pattern    string
	max_states int
mut:
	pos    int
	depth  int
	states []NfaState
}

fn bitset_set(mut bits [32]u8, b u8) {
	bits[b >> 3] |= u8(1) << (b & 7)
}

fn bitset_get(bits [32]u8, b u8) bool {
	return (bits[b >> 3] & (u8(1) << (b & 7))) != 0
}

fn bitset_set_range(mut bits [32]u8, lo u8, hi u8) {
	for c := int(lo); c <= int(hi); c++ {
		bitset_set(mut bits, u8(c))
	}
}

fn bitset_invert(mut bits [32]u8) {
	for i := 0; i < 32; i++ {
		bits[i] = ~bits[i]
	}
}

fn set_shorthand_class(mut bits [32]u8, ch u8) bool {
	match ch {
		`d` {
			bitset_set_range(mut bits, `0`, `9`)
			return true
		}
		`D` {
			mut tmp := [32]u8{}
			bitset_set_range(mut tmp, `0`, `9`)
			bitset_invert(mut tmp)
			for i := 0; i < 32; i++ {
				bits[i] |= tmp[i]
			}
			return true
		}
		`w` {
			bitset_set_range(mut bits, `0`, `9`)
			bitset_set_range(mut bits, `a`, `z`)
			bitset_set_range(mut bits, `A`, `Z`)
			bitset_set(mut bits, `_`)
			return true
		}
		`W` {
			mut tmp := [32]u8{}
			bitset_set_range(mut tmp, `0`, `9`)
			bitset_set_range(mut tmp, `a`, `z`)
			bitset_set_range(mut tmp, `A`, `Z`)
			bitset_set(mut tmp, `_`)
			bitset_invert(mut tmp)
			for i := 0; i < 32; i++ {
				bits[i] |= tmp[i]
			}
			return true
		}
		`s` {
			for b in [u8(` `), `\t`, `\n`, `\r`, 0x0b, 0x0c] {
				bitset_set(mut bits, b)
			}
			return true
		}
		`S` {
			mut tmp := [32]u8{}
			for b in [u8(` `), `\t`, `\n`, `\r`, 0x0b, 0x0c] {
				bitset_set(mut tmp, b)
			}
			bitset_invert(mut tmp)
			for i := 0; i < 32; i++ {
				bits[i] |= tmp[i]
			}
			return true
		}
		else {
			return false
		}
	}
}

fn decode_escape_byte(ch u8) u8 {
	return match ch {
		`n` { u8(`\n`) }
		`r` { u8(`\r`) }
		`t` { u8(`\t`) }
		else { ch }
	}
}

fn (mut c NfaCompiler) emit(st NfaState) !int {
	if c.states.len >= c.max_states {
		return error('thompson_nfa_state_limit_exceeded')
	}
	idx := c.states.len
	c.states << st
	return idx
}

fn (mut c NfaCompiler) patch(outs []NfaPatch, target int) {
	for p in outs {
		if p.is_out1 {
			c.states[p.state_idx].out1 = target
		} else {
			c.states[p.state_idx].out = target
		}
	}
}

fn (mut c NfaCompiler) parse_class() !NfaFrag {
	if c.pos >= c.pattern.len {
		return error('thompson_nfa_unclosed_class')
	}
	mut negated := false
	if c.pattern[c.pos] == `^` {
		negated = true
		c.pos++
	}
	mut bits := [32]u8{}
	mut first := true
	for c.pos < c.pattern.len {
		ch := c.pattern[c.pos]
		if ch == `]` && !first {
			c.pos++
			if negated {
				bitset_invert(mut bits)
			}
			idx := c.emit(NfaState{
				kind: .char_class
				bits: bits
			})!
			return NfaFrag{
				start: idx
				outs:  [NfaPatch{
					state_idx: idx
					is_out1:   false
				}]
			}
		}
		first = false
		mut lo := u8(0)
		mut lo_is_single := true
		if ch == `\\` {
			c.pos++
			if c.pos >= c.pattern.len {
				return error('thompson_nfa_dangling_escape')
			}
			esc := c.pattern[c.pos]
			c.pos++
			if set_shorthand_class(mut bits, esc) {
				lo_is_single = false
			} else {
				lo = decode_escape_byte(esc)
			}
		} else {
			lo = ch
			c.pos++
		}
		if lo_is_single && c.pos + 1 < c.pattern.len && c.pattern[c.pos] == `-`
			&& c.pattern[c.pos + 1] != `]` {
			c.pos++
			mut hi := c.pattern[c.pos]
			if hi == `\\` {
				c.pos++
				if c.pos >= c.pattern.len {
					return error('thompson_nfa_dangling_escape')
				}
				esc_hi := c.pattern[c.pos]
				if esc_hi in [`d`, `D`, `w`, `W`, `s`, `S`] {
					return error('thompson_nfa_invalid_range')
				}
				hi = decode_escape_byte(esc_hi)
				c.pos++
			} else {
				c.pos++
			}
			if hi < lo {
				return error('thompson_nfa_reversed_range')
			}
			bitset_set_range(mut bits, lo, hi)
		} else if lo_is_single {
			bitset_set(mut bits, lo)
		}
	}
	return error('thompson_nfa_unclosed_class')
}

fn (mut c NfaCompiler) parse_atom() !(NfaFrag, bool) {
	ch := c.pattern[c.pos]
	match ch {
		`^` {
			c.pos++
			idx := c.emit(NfaState{
				kind: .anchor_start
			})!
			return NfaFrag{
				start: idx
				outs:  [NfaPatch{
					state_idx: idx
					is_out1:   false
				}]
			}, true
		}
		`$` {
			c.pos++
			idx := c.emit(NfaState{
				kind: .anchor_end
			})!
			return NfaFrag{
				start: idx
				outs:  [NfaPatch{
					state_idx: idx
					is_out1:   false
				}]
			}, true
		}
		`(` {
			c.depth++
			if c.depth > thompson_max_depth {
				return error('thompson_nfa_nesting_limit_exceeded')
			}
			c.pos++
			inner := c.parse_alt()!
			if c.pos >= c.pattern.len || c.pattern[c.pos] != `)` {
				return error('thompson_nfa_unclosed_group')
			}
			c.pos++
			c.depth--
			return inner, false
		}
		`[` {
			c.pos++
			frag := c.parse_class()!
			return frag, false
		}
		`.` {
			c.pos++
			idx := c.emit(NfaState{
				kind: .any
			})!
			return NfaFrag{
				start: idx
				outs:  [NfaPatch{
					state_idx: idx
					is_out1:   false
				}]
			}, false
		}
		`\\` {
			c.pos++
			if c.pos >= c.pattern.len {
				return error('thompson_nfa_dangling_escape')
			}
			esc := c.pattern[c.pos]
			c.pos++
			mut bits := [32]u8{}
			if set_shorthand_class(mut bits, esc) {
				idx := c.emit(NfaState{
					kind: .char_class
					bits: bits
				})!
				return NfaFrag{
					start: idx
					outs:  [NfaPatch{
						state_idx: idx
						is_out1:   false
					}]
				}, false
			}
			idx := c.emit(NfaState{
				kind:     .literal
				byte_val: decode_escape_byte(esc)
			})!
			return NfaFrag{
				start: idx
				outs:  [NfaPatch{
					state_idx: idx
					is_out1:   false
				}]
			}, false
		}
		`*`, `+`, `?` {
			return error('thompson_nfa_unexpected_quantifier')
		}
		`)` {
			return error('thompson_nfa_unmatched_paren')
		}
		else {
			c.pos++
			idx := c.emit(NfaState{
				kind:     .literal
				byte_val: ch
			})!
			return NfaFrag{
				start: idx
				outs:  [NfaPatch{
					state_idx: idx
					is_out1:   false
				}]
			}, false
		}
	}
}

fn (mut c NfaCompiler) parse_quantified() !NfaFrag {
	frag, is_anchor := c.parse_atom()!
	if c.pos >= c.pattern.len {
		return frag
	}
	q := c.pattern[c.pos]
	if q != `*` && q != `+` && q != `?` {
		return frag
	}
	if is_anchor {
		return error('thompson_nfa_quantified_anchor')
	}
	c.pos++
	if c.pos < c.pattern.len && c.pattern[c.pos] in [`*`, `+`, `?`] {
		return error('thompson_nfa_stacked_quantifier')
	}
	match q {
		`?` {
			s := c.emit(NfaState{
				kind: .split
				out:  frag.start
			})!
			mut outs := frag.outs.clone()
			outs << NfaPatch{
				state_idx: s
				is_out1:   true
			}
			return NfaFrag{
				start: s
				outs:  outs
			}
		}
		`*` {
			s := c.emit(NfaState{
				kind: .split
				out:  frag.start
			})!
			c.patch(frag.outs, s)
			return NfaFrag{
				start: s
				outs:  [NfaPatch{
					state_idx: s
					is_out1:   true
				}]
			}
		}
		else {
			s := c.emit(NfaState{
				kind: .split
				out:  frag.start
			})!
			c.patch(frag.outs, s)
			return NfaFrag{
				start: frag.start
				outs:  [NfaPatch{
					state_idx: s
					is_out1:   true
				}]
			}
		}
	}
}

fn (mut c NfaCompiler) parse_concat() !NfaFrag {
	if c.pos >= c.pattern.len || c.pattern[c.pos] == `|` || c.pattern[c.pos] == `)` {
		idx := c.emit(NfaState{
			kind: .split
		})!
		return NfaFrag{
			start: idx
			outs:  [NfaPatch{
				state_idx: idx
				is_out1:   false
			}]
		}
	}
	mut cur := c.parse_quantified()!
	for c.pos < c.pattern.len && c.pattern[c.pos] != `|` && c.pattern[c.pos] != `)` {
		rhs := c.parse_quantified()!
		c.patch(cur.outs, rhs.start)
		cur = NfaFrag{
			start: cur.start
			outs:  rhs.outs
		}
	}
	return cur
}

fn (mut c NfaCompiler) parse_alt() !NfaFrag {
	mut lhs := c.parse_concat()!
	for c.pos < c.pattern.len && c.pattern[c.pos] == `|` {
		c.pos++
		rhs := c.parse_concat()!
		s := c.emit(NfaState{
			kind: .split
			out:  lhs.start
			out1: rhs.start
		})!
		mut outs := lhs.outs.clone()
		outs << rhs.outs
		lhs = NfaFrag{
			start: s
			outs:  outs
		}
	}
	return lhs
}

// compile_thompson_nfa compiles pattern into a bounded, non-backtracking
// Thompson NFA under thompson_max_pattern_len and thompson_max_nfa_states.
pub fn compile_thompson_nfa(pattern string) !ThompsonNfa {
	if pattern.len > thompson_max_pattern_len {
		return error('thompson_nfa_pattern_too_long')
	}
	mut comp := NfaCompiler{
		pattern:    pattern
		max_states: thompson_max_nfa_states - 1
		states:     []NfaState{cap: pattern.len + 4}
	}
	if pattern.len == 0 {
		m := comp.emit(NfaState{
			kind: .match_state
		})!
		return ThompsonNfa{
			pattern: pattern
			start:   m
			states:  comp.states
		}
	}
	frag := comp.parse_alt()!
	if comp.pos != pattern.len {
		return error('thompson_nfa_trailing_token')
	}
	match_idx := comp.states.len
	comp.states << NfaState{
		kind: .match_state
	}
	comp.patch(frag.outs, match_idx)
	return ThompsonNfa{
		pattern: pattern
		start:   frag.start
		states:  comp.states
	}
}

fn (nfa &ThompsonNfa) add_state_eps(entry int, pos int, text_len int, gen u64, mut visited []u64, mut list []int, mut eps_stack []int, cur_steps int) (bool, int) {
	mut steps := cur_steps
	if entry < 0 || entry >= nfa.states.len || visited[entry] == gen {
		return false, steps
	}
	eps_stack.clear()
	eps_stack << entry
	for eps_stack.len > 0 {
		sid := eps_stack.pop()
		if sid < 0 || sid >= nfa.states.len || visited[sid] == gen {
			continue
		}
		visited[sid] = gen
		if steps < 2_000_000_000 {
			steps++
		}
		st := nfa.states[sid]
		match st.kind {
			.match_state {
				return true, steps
			}
			.split {
				if st.out1 >= 0 && visited[st.out1] != gen {
					eps_stack << st.out1
				}
				if st.out >= 0 && visited[st.out] != gen {
					eps_stack << st.out
				}
			}
			.anchor_start {
				if pos == 0 && st.out >= 0 && visited[st.out] != gen {
					eps_stack << st.out
				}
			}
			.anchor_end {
				if pos == text_len && st.out >= 0 && visited[st.out] != gen {
					eps_stack << st.out
				}
			}
			.literal, .any, .char_class {
				list << sid
			}
		}
	}
	return false, steps
}

// search runs an unanchored O(|text| * |states|) Thompson-NFA simulation with
// generation-stamped active state lists (zero backtracking, zero per-byte allocs).
pub fn (nfa &ThompsonNfa) search(text string) ThompsonMatchResult {
	if nfa.states.len == 0 {
		return ThompsonMatchResult{
			matched: false
			steps:   0
		}
	}
	mut buf_a := []int{cap: nfa.states.len}
	mut buf_b := []int{cap: nfa.states.len}
	mut a_is_cur := true
	mut visited := []u64{len: nfa.states.len}
	mut eps_stack := []int{cap: nfa.states.len}
	mut gen := u64(1)
	mut steps := 0
	mut found := false
	found, steps = nfa.add_state_eps(nfa.start, 0, text.len, gen, mut visited, mut buf_a, mut eps_stack, steps)
	if found {
		return ThompsonMatchResult{
			matched: true
			steps:   steps
		}
	}
	for pos := 0; pos < text.len; pos++ {
		ch := text[pos]
		if a_is_cur {
			buf_b.clear()
		} else {
			buf_a.clear()
		}
		gen++
		cur_len := if a_is_cur { buf_a.len } else { buf_b.len }
		for ci := 0; ci < cur_len; ci++ {
			sid := if a_is_cur { buf_a[ci] } else { buf_b[ci] }
			if steps < 2_000_000_000 {
				steps++
			}
			st := nfa.states[sid]
			hit := match st.kind {
				.literal { ch == st.byte_val }
				.any { ch != `\n` }
				.char_class { bitset_get(st.bits, ch) }
				else { false }
			}
			if hit {
				if a_is_cur {
					found, steps = nfa.add_state_eps(st.out, pos + 1, text.len, gen, mut visited, mut buf_b, mut eps_stack, steps)
				} else {
					found, steps = nfa.add_state_eps(st.out, pos + 1, text.len, gen, mut visited, mut buf_a, mut eps_stack, steps)
				}
				if found {
					return ThompsonMatchResult{
						matched: true
						steps:   steps
					}
				}
			}
		}
		if a_is_cur {
			found, steps = nfa.add_state_eps(nfa.start, pos + 1, text.len, gen, mut visited, mut buf_b, mut eps_stack, steps)
		} else {
			found, steps = nfa.add_state_eps(nfa.start, pos + 1, text.len, gen, mut visited, mut buf_a, mut eps_stack, steps)
		}
		if found {
			return ThompsonMatchResult{
				matched: true
				steps:   steps
			}
		}
		a_is_cur = !a_is_cur
	}
	return ThompsonMatchResult{
		matched: false
		steps:   steps
	}
}

struct CausalNfaRule {
	rule_id string
	reason  string
	nfa     ThompsonNfa
}

fn compile_default_immutable_nfa_rules() []CausalNfaRule {
	specs := [
		['deny_rm_root', 'immutable_deny_rm_root',
			'^rm\\s+(.*\\s+)?(-[a-zA-Z]*[rR][a-zA-Z]*|--recursive)(\\s+-[a-zA-Z0-9=-]+)*(\\s+--)?\\s+((/+\\**)|/etc/\\.\\.|(\\$HOME|\\$\\{HOME\\}|~)(/\\.?|/\\*+|/+)?)$'],
		['deny_mkfs_or_dd_raw_disk', 'immutable_deny_raw_disk_write',
			'^(mkfs(\\.[a-z0-9_+-]+)?\\s+(.*\\s+)?/dev/[a-zA-Z0-9_/-]+|dd\\s+(.*\\s+)?of=/dev/(sd|hd|vd|nvme|mmcblk|xvd|disk|loop|dm-|md|mapper/)[a-zA-Z0-9_/-]*)(\\s|$)'],
		['deny_fork_bomb', 'immutable_deny_fork_bomb', ':\\(\\)\\{:\\|:&\\};:'],
		['deny_curl_pipe_shell', 'immutable_deny_remote_pipe_shell',
			'^(curl|wget)\\|(sh|bash|dash|zsh|ash|ksh)$'],
		['deny_git_force_push_main', 'immutable_deny_git_force_push_main',
			'^git push\\s+(.*\\s+)?(--force(-with-lease|-if-includes)?|-[a-zA-Z]*f)\\s+(.*\\s+)?([^:\\s]+:)?(refs/heads/)?(main|master)(\\s|$)'],
		['deny_git_force_push_main', 'immutable_deny_git_force_push_main',
			'^git push\\s+(.*\\s+)?([^:\\s]+:)?(refs/heads/)?(main|master)\\s+(.*\\s+)?(--force(-with-lease|-if-includes)?|-[a-zA-Z]*f)(\\s|$)'],
		['deny_git_force_push_main', 'immutable_deny_git_force_push_main',
			'^git push\\s+(.*\\s+)?\\+([^:\\s]+:)?(refs/heads/)?(main|master)(\\s|$)'],
		['deny_chmod_777_root', 'immutable_deny_chmod_777_root',
			'^chmod\\s+(.*\\s+)?(-[a-zA-Z]*[rR][a-zA-Z]*|--recursive)\\s+(.*\\s+)?(0?[1246]?777|a\\+rwx|a=rwx|ugo=rwx|u=rwx,g=rwx,o=rwx)\\s+((/+\\**)|/etc/\\.\\.|(\\$HOME|\\$\\{HOME\\}|~)(/\\.?|/\\*+|/+)?)$'],
		['deny_chmod_777_root', 'immutable_deny_chmod_777_root',
			'^chmod\\s+(.*\\s+)?(0?[1246]?777|a\\+rwx|a=rwx|ugo=rwx|u=rwx,g=rwx,o=rwx)\\s+(.*\\s+)?(-[a-zA-Z]*[rR][a-zA-Z]*|--recursive)\\s+((/+\\**)|/etc/\\.\\.|(\\$HOME|\\$\\{HOME\\}|~)(/\\.?|/\\*+|/+)?)$'],
	]
	mut rules := []CausalNfaRule{cap: specs.len}
	for sp in specs {
		compiled := compile_thompson_nfa(sp[2]) or {
			panic('compile_default_immutable_nfa_rules failed for ${sp[0]}: ${err}')
		}
		rules << CausalNfaRule{
			rule_id: sp[0]
			reason:  sp[1]
			nfa:     compiled
		}
	}
	return rules
}

fn evaluate_immutable_nfa_rules(shell_cmd string, enabled_rules []string, rules []CausalNfaRule) ?CausalDecision {
	compact_cmd := strip_shell_comments(shell_cmd).replace(' ', '').replace('\t', '').replace('\n', '').replace('\r', '')
	for rule in rules {
		if rule.rule_id != 'deny_fork_bomb' {
			continue
		}
		if enabled_rules.len > 0 && rule.rule_id !in enabled_rules {
			continue
		}
		if compact_cmd.len > 0 && rule.nfa.search(compact_cmd).matched {
			return CausalDecision{
				kind:    .deny
				rule_id: rule.rule_id
				reason:  rule.reason
			}
		}
	}
	segs := lex_shell_command(shell_cmd)
	for si, seg in segs {
		raw_argv := strip_shell_wrappers(seg.argv)
		if raw_argv.len == 0 {
			continue
		}
		base := cmd_basename(raw_argv[0]).to_lower()
		norm_seg := if base == 'git' {
			gi := consume_wrapper_flags(raw_argv, 1, ['-C', '-c', '--git-dir', '--work-tree',
				'--exec-path', '--namespace'], false)
			if gi < raw_argv.len {
				'git ' + raw_argv[gi..].join(' ')
			} else {
				'git'
			}
		} else if raw_argv.len > 1 {
			'${base} ' + raw_argv[1..].join(' ')
		} else {
			base
		}
		pipe_pair := if seg.op == '|' && si + 1 < segs.len {
			next_argv := strip_shell_wrappers(segs[si + 1].argv)
			if next_argv.len > 0 {
				'${base}|${cmd_basename(next_argv[0]).to_lower()}'
			} else {
				''
			}
		} else {
			''
		}
		for rule in rules {
			if rule.rule_id == 'deny_fork_bomb' {
				continue
			}
			if enabled_rules.len > 0 && rule.rule_id !in enabled_rules {
				continue
			}
			subject := if rule.rule_id == 'deny_curl_pipe_shell' {
				pipe_pair
			} else {
				norm_seg
			}
			if subject.len == 0 {
				continue
			}
			if rule.nfa.search(subject).matched {
				return CausalDecision{
					kind:    .deny
					rule_id: rule.rule_id
					reason:  rule.reason
				}
			}
		}
	}
	return none
}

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
	mu                  &sync.Mutex = sync.new_mutex()
	immutable_rules     []string
	immutable_nfa_rules []CausalNfaRule
	sessions            map[string]CausalSessionState
	order               []string
	order_head          int
}

pub fn new_causal_safety_guard() CausalSafetyGuard {
	return CausalSafetyGuard{
		max_sessions:        causal_guard_max_sessions
		mu:                  sync.new_mutex()
		immutable_rules:     [
			'deny_rm_root',
			'deny_mkfs_or_dd_raw_disk',
			'deny_fork_bomb',
			'deny_curl_pipe_shell',
			'deny_git_force_push_main',
			'deny_chmod_777_root',
		]
		immutable_nfa_rules: compile_default_immutable_nfa_rules()
		sessions:            map[string]CausalSessionState{}
		order:               []string{}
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

fn (mut g CausalSafetyGuard) ensure_guard_init_unlocked() {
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
	if g.immutable_nfa_rules.len == 0 {
		g.immutable_nfa_rules = compile_default_immutable_nfa_rules()
	}
}

// Concurrent callers must construct CausalSafetyGuard via new_causal_safety_guard()
// so g.mu is non-nil prior to sharing across threads.
fn (mut g CausalSafetyGuard) ensure_guard_init() {
	if g.mu == unsafe { nil } {
		panic('CausalSafetyGuard.mu is nil; construct via new_causal_safety_guard()')
	}
	g.mu.@lock()
	g.ensure_guard_init_unlocked()
	g.mu.unlock()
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
	if g.mu == unsafe { nil } {
		panic('CausalSafetyGuard.mu is nil; construct via new_causal_safety_guard()')
	}
	sid := if session_id.trim_space().len > 0 { session_id.trim_space() } else { 'default' }
	tool := tool_name.trim_space().to_lower()
	raw_shell_cmd := if is_shell_exec_tool(tool) {
		extract_shell_command_arg(args_or_cmd)
	} else {
		''
	}
	if raw_shell_cmd.len > causal_max_shell_input_bytes {
		return CausalDecision{
			kind:    .deny
			rule_id: 'deny_shell_budget_exceeded'
			reason:  'immutable_deny_work_budget_exceeded'
		}
	}
	shell_cmd := if raw_shell_cmd.len > 0 {
		strip_data_text(raw_shell_cmd)
	} else {
		''
	}
	g.mu.@lock()
	defer {
		g.mu.unlock()
	}
	g.ensure_guard_init_unlocked()
	if shell_cmd.len > 0 {
		if denied := evaluate_immutable_nfa_rules(shell_cmd, g.immutable_rules, g.immutable_nfa_rules) {
			return denied
		}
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
