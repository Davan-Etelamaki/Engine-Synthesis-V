module cognition

import crypto.sha256
import json2
import strings

// ============================================================================
// D3-16: Opt-in Multi-Sample Quorum-2 Semantic Consensus, Bash Canonicalization,
//        Anti-Loop Stuck Escape, Pre-Submit Audit Gate & Sandboxed run_python
// ============================================================================

pub struct QuorumSample {
pub:
	index         int
	text          string
	tool_calls    []ParsedToolCall
	finish_reason string = 'stop'
	logprob_sum   f64
}

pub struct QuorumConsensusResult {
pub:
	selected_index        int
	selected_text         string
	selected_tools        []ParsedToolCall
	quorum_reached        bool
	agreement_count       int
	total_samples         int
	canonical_fingerprint string
}

// Canonicalizes shell commands so semantically equivalent invocations hash identically.
pub fn canonicalize_bash_command(cmd string) string {
	mut s := cmd.trim_space()
	for s.ends_with(';') {
		s = s[..s.len - 1].trim_space()
	}
	// Strip redundant leading `cd . && `
	for s.starts_with('cd . &&') {
		s = s[7..].trim_space()
	}
	// Collapse whitespace outside quotes
	mut tokens := []string{}
	mut cur := strings.new_builder(32)
	mut in_sq := false
	mut in_dq := false
	for ch in s {
		if ch == `'` && !in_dq {
			in_sq = !in_sq
			cur.write_u8(ch)
			continue
		}
		if ch == `"` && !in_sq {
			in_dq = !in_dq
			cur.write_u8(ch)
			continue
		}
		if !in_sq && !in_dq && (ch == ` ` || ch == `\t` || ch == `\n` || ch == `\r`) {
			if cur.len > 0 {
				tokens << cur.str()
				cur = strings.new_builder(32)
			}
			continue
		}
		cur.write_u8(ch)
	}
	if cur.len > 0 {
		tokens << cur.str()
	}
	if tokens.len == 0 {
		return ''
	}
	// Merge adjacent single-letter short flags (e.g. `-l -a` -> `-al`)
	mut out := []string{cap: tokens.len}
	mut i := 0
	for i < tokens.len {
		tok := tokens[i]
		if tok.len >= 2 && tok[0] == `-` && tok[1] != `-` && i > 0 {
			mut flags := []u8{}
			mut j := i
			for j < tokens.len && tokens[j].len >= 2 && tokens[j][0] == `-` && tokens[j][1] != `-` {
				mut all_alpha := true
				for b in tokens[j][1..] {
					if !((b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`)) {
						all_alpha = false
						break
					}
				}
				if !all_alpha {
					break
				}
				for b in tokens[j][1..] {
					if b !in flags {
						flags << b
					}
				}
				j++
			}
			if flags.len > 0 && j > i {
				flags.sort()
				out << '-' + flags.bytestr()
				i = j
				continue
			}
		}
		out << tok
		i++
	}
	return out.join(' ')
}

pub fn canonicalize_semantic_answer(text string, tools []ParsedToolCall) string {
	mut sb := strings.new_builder(text.len + 64)
	norm_txt := text.split_any(' \t\r\n').filter(it.len > 0).join(' ').to_lower()
	sb.write_string(norm_txt)
	if tools.len > 0 {
		sb.write_string('|tools:')
		for tc in tools {
			sb.write_string(tc.name.trim_space().to_lower())
			sb.write_u8(`(`)
			if tc.name.to_lower() in ['bash', 'shell', 'run_command', 'exec'] {
				cmd_str := tc.args['command'] or { tc.args['cmd'] or { '' } }
				sb.write_string(canonicalize_bash_command(cmd_str))
			} else {
				mut ks := tc.args.keys()
				ks.sort()
				for ki, k in ks {
					if ki > 0 {
						sb.write_u8(`,`)
					}
					sb.write_string('${k}=${tc.args[k].trim_space()}')
				}
			}
			sb.write_string(');')
		}
	}
	return sha256.hexhash(sb.str())[..16]
}

// Quorum-2 semantic consensus over N candidate samples.
pub fn select_quorum2_consensus(samples []QuorumSample) QuorumConsensusResult {
	if samples.len == 0 {
		return QuorumConsensusResult{
			selected_index: -1
		}
	}
	mut fps := []string{len: samples.len}
	mut counts := map[string]int{}
	mut lp_sums := map[string]f64{}
	mut best_idx_for_fp := map[string]int{}
	for i, s in samples {
		fp := canonicalize_semantic_answer(s.text, s.tool_calls)
		fps[i] = fp
		counts[fp] = (counts[fp] or { 0 }) + 1
		lp_sums[fp] = (lp_sums[fp] or { 0.0 }) + s.logprob_sum
		if prev := best_idx_for_fp[fp] {
			if s.logprob_sum > samples[prev].logprob_sum {
				best_idx_for_fp[fp] = i
			}
		} else {
			best_idx_for_fp[fp] = i
		}
	}
	mut best_fp := ''
	mut best_cnt := 0
	mut best_mean_lp := -1e30
	for fp, cnt in counts {
		mean_lp := lp_sums[fp] / f64(cnt)
		if cnt > best_cnt || (cnt == best_cnt && mean_lp > best_mean_lp) {
			best_cnt = cnt
			best_mean_lp = mean_lp
			best_fp = fp
		}
	}
	if best_cnt >= 2 {
		winner_i := best_idx_for_fp[best_fp]
		w := samples[winner_i]
		return QuorumConsensusResult{
			selected_index:        w.index
			selected_text:         w.text
			selected_tools:        w.tool_calls
			quorum_reached:        true
			agreement_count:       best_cnt
			total_samples:         samples.len
			canonical_fingerprint: best_fp
		}
	}
	// No quorum >= 2: pick highest-logprob non-hollow sample.
	mut fallback_i := 0
	mut fallback_lp := -1e30
	for i, s in samples {
		non_hollow := s.text.trim_space().len > 0 || s.tool_calls.len > 0
		score := if non_hollow { s.logprob_sum } else { s.logprob_sum - 1000.0 }
		if score > fallback_lp {
			fallback_lp = score
			fallback_i = i
		}
	}
	fw := samples[fallback_i]
	return QuorumConsensusResult{
		selected_index:        fw.index
		selected_text:         fw.text
		selected_tools:        fw.tool_calls
		quorum_reached:        false
		agreement_count:       1
		total_samples:         samples.len
		canonical_fingerprint: fps[fallback_i]
	}
}

// ---- Anti-Loop Stuck Escape ----

pub enum StuckEscapeAction {
	continue_ok
	inject_escape_nudge
	force_abort_loop
}

pub struct StuckEscapeState {
pub mut:
	recent_sigs      []string
	max_window       int = 12
	nudge_threshold  int = 3
	abort_threshold  int = 5
	escape_count     int
}

pub struct StuckEscapeVerdict {
pub:
	action       StuckEscapeAction
	repeat_count int
	nudge_prompt string
}

pub fn check_stuck_escape(mut st StuckEscapeState, action_sig string) StuckEscapeVerdict {
	sig := action_sig.trim_space()
	if sig.len == 0 {
		return StuckEscapeVerdict{
			action: .continue_ok
		}
	}
	st.recent_sigs << sig
	if st.max_window > 0 && st.recent_sigs.len > st.max_window {
		st.recent_sigs = st.recent_sigs[st.recent_sigs.len - st.max_window..].clone()
	}
	mut reps := 0
	for s in st.recent_sigs {
		if s == sig {
			reps++
		}
	}
	if reps >= st.abort_threshold {
		st.escape_count++
		return StuckEscapeVerdict{
			action:       .force_abort_loop
			repeat_count: reps
			nudge_prompt: 'Loop abort: repeated identical action ${reps} times; summarize current findings and stop.'
		}
	}
	if reps >= st.nudge_threshold {
		st.escape_count++
		return StuckEscapeVerdict{
			action:       .inject_escape_nudge
			repeat_count: reps
			nudge_prompt: 'You have repeated the same action ${reps} times. Change strategy or inspect a different target.'
		}
	}
	return StuckEscapeVerdict{
		action:       .continue_ok
		repeat_count: reps
	}
}

// ---- Pre-Submit Audit Gate ----

pub struct PreSubmitAuditResult {
pub:
	passed   bool
	failures []string
}

pub fn audit_before_submit(response_text string, tools []ParsedToolCall, require_non_empty bool) PreSubmitAuditResult {
	mut fails := []string{}
	tr := response_text.trim_space()
	if require_non_empty && tr.len == 0 && tools.len == 0 {
		fails << 'hollow_completion'
	}
	if response_text.count('<think>') > response_text.count('</think>') {
		fails << 'unclosed_think_tag'
	}
	if response_text.count('<tool_call>') > response_text.count('</tool_call>') {
		fails << 'unclosed_tool_call_tag'
	}
	if response_text.count('```') % 2 != 0 {
		fails << 'unclosed_code_fence'
	}
	secret_pats := ['-----BEGIN PRIVATE KEY-----', '-----BEGIN RSA PRIVATE KEY-----', 'ghp_', 'sk-live-']
	for sp in secret_pats {
		if response_text.contains(sp) {
			fails << 'potential_secret_leak:${sp}'
		}
	}
	for i, tc in tools {
		if tc.name.trim_space().len == 0 {
			fails << 'empty_tool_name_${i}'
		}
		for ak, av in tc.args {
			if ak.trim_space().len == 0 {
				fails << 'empty_tool_arg_key_${i}'
			}
			tval := av.trim_space()
			if (tval.starts_with('{') || tval.starts_with('[')) && tval.len > 0 {
				if _ := json2.decode[json2.Any](tval) {
				} else {
					fails << 'malformed_tool_json_${i}_${ak}'
				}
			}
		}
	}
	return PreSubmitAuditResult{
		passed:   fails.len == 0
		failures: fails
	}
}

// ---- Sandboxed run_python Verification Policy (Pure V, zero .py files) ----

pub struct PythonSandboxVerdict {
pub:
	allowed         bool
	blocked_reasons []string
	sandbox_flags   []string
	max_timeout_ms  int = 5000
	max_mem_mb      int = 256
}

pub fn verify_python_sandbox_policy(code string) PythonSandboxVerdict {
	mut reasons := []string{}
	if code.trim_space().len == 0 {
		reasons << 'empty_code'
	}
	if code.len > 65536 {
		reasons << 'code_exceeds_64kb_limit'
	}
	low := code.to_lower()
	forbidden := [
		'import os',
		'from os ',
		'import subprocess',
		'from subprocess ',
		'import socket',
		'from socket ',
		'import ctypes',
		'from ctypes ',
		'import pty',
		'import shutil',
		'import urllib',
		'import requests',
		'import http.client',
		'__import__(',
		'eval(',
		'exec(',
		'open(',
		'os.system(',
		'os.popen(',
		'__subclasses__',
	]
	for pat in forbidden {
		if low.contains(pat) {
			reasons << 'forbidden_symbol:${pat}'
		}
	}
	// Check balanced parentheses / brackets / braces outside string literals.
	mut paren := 0
	mut brack := 0
	mut brace := 0
	mut in_sq := false
	mut in_dq := false
	mut prev := u8(0)
	for ch in code {
		if ch == `'` && !in_dq && prev != `\\` {
			in_sq = !in_sq
		} else if ch == `"` && !in_sq && prev != `\\` {
			in_dq = !in_dq
		} else if !in_sq && !in_dq {
			match ch {
				`(` { paren++ }
				`)` { paren-- }
				`[` { brack++ }
				`]` { brack-- }
				`{` { brace++ }
				`}` { brace-- }
				else {}
			}
		}
		prev = ch
	}
	if paren != 0 || brack != 0 || brace != 0 {
		reasons << 'unbalanced_delimiters'
	}
	return PythonSandboxVerdict{
		allowed:         reasons.len == 0
		blocked_reasons: reasons
		sandbox_flags:   ['-I', '-S', '-B']
		max_timeout_ms:  5000
		max_mem_mb:      256
	}
}
