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
	return audit_before_submit_with_reason(response_text, tools, require_non_empty, '')
}

pub fn is_truncation_artifact_only(text string, finish_reason string) bool {
	if finish_reason != 'length' || !text.ends_with('\xef\xbf\xbd') {
		return false
	}
	trimmed := text.trim_right('\xef\xbf\xbd')
	return !trimmed.contains('\xef\xbf\xbd')
}

pub fn audit_before_submit_with_reason(response_text string, tools []ParsedToolCall, require_non_empty bool, finish_reason string) PreSubmitAuditResult {
	mut fails := []string{}
	tr := response_text.trim_space()
	if require_non_empty && tr.len == 0 && tools.len == 0 {
		fails << 'hollow_completion'
	}
	if (response_text.count('<think>') + response_text.count('[THINK]')) > (response_text.count('</think>') + response_text.count('[/THINK]')) {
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
	mut ic := new_stream_integrity_checker()
	for f in ic.feed_with_reason(response_text, finish_reason) {
		fails << f
	}
	deg := score_degradation_axes(response_text)
	if deg.degraded {
		fails << 'holtzman_degradation'
	}
	return PreSubmitAuditResult{
		passed:   fails.len == 0
		failures: fails
	}
}

// ---- Stream Integrity Checker (64-byte cross-chunk tail window) ----

pub const stream_integrity_tail_bytes = 64

pub struct StreamIntegrityChecker {
mut:
	tail     string
	reported map[string]bool
	in_fence bool
}

pub fn new_stream_integrity_checker() StreamIntegrityChecker {
	return StreamIntegrityChecker{
		tail:     ''
		reported: map[string]bool{}
		in_fence: false
	}
}

fn is_disallowed_c0(b u8) bool {
	if b >= 0x20 {
		return false
	}
	// Allow \t (0x09), \n (0x0A), \x0c (0x0C), \r (0x0D), \x1b (0x1B).
	return b != 0x09 && b != 0x0A && b != 0x0C && b != 0x0D && b != 0x1B
}

fn mask_fenced_code_blocks(s string, start_in_fence bool) (string, bool) {
	if !start_in_fence && !s.contains('```') {
		return s, false
	}
	mut buf := s.bytes()
	mut in_fence := start_in_fence
	mut i := 0
	for i < buf.len {
		if i + 2 < buf.len && buf[i] == `\`` && buf[i + 1] == `\`` && buf[i + 2] == `\`` {
			buf[i] = ` `
			buf[i + 1] = ` `
			buf[i + 2] = ` `
			in_fence = !in_fence
			i += 3
			continue
		}
		if in_fence && buf[i] != `\n` {
			buf[i] = ` `
		}
		i++
	}
	return buf.bytestr(), in_fence
}

// Feeds a streaming chunk and returns any newly detected integrity violations
// across the chunk and the 64-byte cross-chunk tail window.
pub fn (mut c StreamIntegrityChecker) feed(chunk string) []string {
	return c.feed_with_reason(chunk, '')
}

pub fn (mut c StreamIntegrityChecker) feed_with_reason(chunk string, finish_reason string) []string {
	if chunk.len == 0 {
		return []string{}
	}
	if c.reported.len >= 64 {
		c.reported.clear()
	}
	mut found := []string{}
	// 1. Disallowed C0 control bytes in the new chunk.
	if 'c0_control_byte' !in c.reported {
		for b in chunk.bytes() {
			if is_disallowed_c0(b) {
				c.reported['c0_control_byte'] = true
				found << 'c0_control_byte'
				break
			}
		}
	}
	combined := c.tail + chunk
	// 2. Mid-stream UTF-8 replacement character U+FFFD (EF BF BD), with trailing-only
	// truncation_artifact exemption when finish_reason == 'length'.
	if 'utf8_replacement_char' !in c.reported && combined.contains('\xef\xbf\xbd') {
		if !is_truncation_artifact_only(combined, finish_reason) {
			c.reported['utf8_replacement_char'] = true
			found << 'utf8_replacement_char'
		}
	}
	// 3. Leaked ESV internal scaffold markers (ignoring fenced markdown code blocks).
	masked_combined, next_in_fence := mask_fenced_code_blocks(combined, c.in_fence)
	c.in_fence = next_in_fence
	scaffold_markers := ['[Thinking budget', '[collapsed ', 'Loop abort:', '[Agent Loop Hardstop]']
	for m in scaffold_markers {
		key := 'esv_scaffold_marker:${m}'
		if key !in c.reported && masked_combined.contains(m) {
			c.reported[key] = true
			found << key
		}
	}
	if combined.len > stream_integrity_tail_bytes {
		c.tail = combined[combined.len - stream_integrity_tail_bytes..]
	} else {
		c.tail = combined
	}
	return found
}

// ---- Holtzman Degradation Axes & Fullwidth ASCII Folding ----

pub struct DegradationAxesScore {
pub:
	alphabet_run_len         int
	word_period2_ratio       f64
	unique_trigram_diversity f64
	seq_rep_4                f64
	degraded                 bool
}

// Folds Unicode fullwidth ASCII (U+FF01..U+FF5E -> 0x21..0x7E) and
// ideographic space (U+3000 -> ' ') to canonical ASCII.
pub fn fold_fullwidth_ascii(text string) string {
	b := text.bytes()
	mut sb := strings.new_builder(b.len)
	mut i := 0
	for i < b.len {
		if i + 2 < b.len {
			b0 := b[i]
			b1 := b[i + 1]
			b2 := b[i + 2]
			// U+3000 (ideographic space): E3 80 80
			if b0 == 0xE3 && b1 == 0x80 && b2 == 0x80 {
				sb.write_u8(` `)
				i += 3
				continue
			}
			// U+FF01..U+FF3F: EF BC 81..BF -> 0x21..0x5F
			if b0 == 0xEF && b1 == 0xBC && b2 >= 0x81 && b2 <= 0xBF {
				sb.write_u8(u8(b2 - 0x60))
				i += 3
				continue
			}
			// U+FF40..U+FF5E: EF BD 80..9E -> 0x60..0x7E
			if b0 == 0xEF && b1 == 0xBD && b2 >= 0x80 && b2 <= 0x9E {
				sb.write_u8(u8(b2 - 0x20))
				i += 3
				continue
			}
		}
		sb.write_u8(b[i])
		i++
	}
	return sb.str()
}

pub fn score_degradation_axes(text string) DegradationAxesScore {
	folded := fold_fullwidth_ascii(text)
	// 1. Alphabet run (longest contiguous ascending or descending ASCII letter run).
	mut max_alpha_run := 0
	mut asc_run := 0
	mut desc_run := 0
	mut prev_alpha := u8(0)
	for ch in folded.bytes() {
		mut lo := ch
		if lo >= `A` && lo <= `Z` {
			lo = u8(lo + 32)
		}
		if lo >= `a` && lo <= `z` {
			if prev_alpha != 0 && lo == u8(prev_alpha + 1) {
				asc_run++
			} else {
				asc_run = 1
			}
			if prev_alpha != 0 && prev_alpha == u8(lo + 1) {
				desc_run++
			} else {
				desc_run = 1
			}
			if asc_run > max_alpha_run {
				max_alpha_run = asc_run
			}
			if desc_run > max_alpha_run {
				max_alpha_run = desc_run
			}
			prev_alpha = lo
		} else {
			asc_run = 0
			desc_run = 0
			prev_alpha = 0
		}
	}

	// Tokenize folded text into lowercase whitespace words.
	words := folded.to_lower().split_any(' \t\r\n').filter(it.len > 0)

	// 2. Word period-2 attractor: fraction of positions i >= 2 where w[i] == w[i-2] && w[i] != w[i-1].
	mut p2_hits := 0
	if words.len >= 4 {
		for i := 2; i < words.len; i++ {
			if words[i] == words[i - 2] && words[i] != words[i - 1] {
				p2_hits++
			}
		}
	}
	p2_ratio := if words.len >= 4 { f64(p2_hits) / f64(words.len - 2) } else { 0.0 }

	// 3. Unique-trigram diversity (unique 3-word grams / total 3-word grams).
	mut trigram_div := 1.0
	if words.len >= 3 {
		total_3 := words.len - 2
		mut seen3 := map[string]bool{}
		for i := 0; i < total_3; i++ {
			seen3['${words[i]}\x1f${words[i + 1]}\x1f${words[i + 2]}'] = true
		}
		trigram_div = f64(seen3.len) / f64(total_3)
	}

	// 4. Holtzman 4-gram seq-rep (1 - unique 4-word grams / total 4-word grams).
	mut seq_rep4 := 0.0
	if words.len >= 4 {
		total_4 := words.len - 3
		mut seen4 := map[string]bool{}
		for i := 0; i < total_4; i++ {
			seen4['${words[i]}\x1f${words[i + 1]}\x1f${words[i + 2]}\x1f${words[i + 3]}'] = true
		}
		seq_rep4 = 1.0 - f64(seen4.len) / f64(total_4)
	}

	degraded := max_alpha_run >= 10 || (words.len >= 12 && p2_ratio >= 0.60)
		|| (words.len >= 12 && trigram_div <= 0.35) || (words.len >= 16 && seq_rep4 >= 0.50)

	return DegradationAxesScore{
		alphabet_run_len:         max_alpha_run
		word_period2_ratio:       p2_ratio
		unique_trigram_diversity: trigram_div
		seq_rep_4:                seq_rep4
		degraded:                 degraded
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

// ---- Session Prompt-Growth Spiral Tracker (512-session LRU) ----

struct SessionGrowthEntry {
mut:
	turn_count     int
	warmup_t1      int
	baseline       f64
	last_access    u64
	spiral_suspect bool
}

pub struct SessionGrowthTracker {
pub mut:
	max_sessions int = 512
	budget_gate  int = 8000
	growth_ratio f64 = 3.0
	min_turns    int = 4
mut:
	seq      u64
	sessions map[string]SessionGrowthEntry
}

pub fn new_session_growth_tracker() &SessionGrowthTracker {
	return &SessionGrowthTracker{
		max_sessions: 512
		budget_gate:  8000
		growth_ratio: 3.0
		min_turns:    4
		sessions:     map[string]SessionGrowthEntry{}
	}
}

pub fn (mut t SessionGrowthTracker) record_turn(session_id string, prompt_tokens int) bool {
	if session_id.len == 0 || prompt_tokens < 0 {
		return false
	}
	t.seq++
	if session_id !in t.sessions && t.sessions.len >= t.max_sessions {
		mut oldest_k := ''
		mut oldest_seq := u64(0)
		mut first := true
		for k, e in t.sessions {
			if first || e.last_access < oldest_seq {
				oldest_k = k
				oldest_seq = e.last_access
				first = false
			}
		}
		if oldest_k.len > 0 {
			t.sessions.delete(oldest_k)
		}
	}
	mut entry := t.sessions[session_id] or { SessionGrowthEntry{} }
	entry.turn_count++
	entry.last_access = t.seq
	if entry.turn_count == 1 {
		entry.warmup_t1 = prompt_tokens
		entry.baseline = f64(prompt_tokens)
	} else if entry.turn_count == 2 {
		entry.baseline = f64(entry.warmup_t1 + prompt_tokens) / 2.0
	}
	suspect := entry.turn_count >= t.min_turns && prompt_tokens >= t.budget_gate
		&& entry.baseline > 0.0 && f64(prompt_tokens) >= entry.baseline * t.growth_ratio
	entry.spiral_suspect = suspect
	t.sessions[session_id] = entry
	return suspect
}

// ---- Structured Guard Receipt JSONL Formatter ----

pub struct GuardReceipt {
pub:
	ts_ms      i64
	guard      string
	action     string
	session_id string
	reason     string
	detail     string
}

fn guard_json_quote(s string) string {
	mut sb := strings.new_builder(s.len + 2)
	sb.write_u8(`"`)
	for b in s.bytes() {
		match b {
			`"` { sb.write_string('\\"') }
			`\\` { sb.write_string('\\\\') }
			`\n` { sb.write_string('\\n') }
			`\r` { sb.write_string('\\r') }
			`\t` { sb.write_string('\\t') }
			else {
				if b < 0x20 {
					sb.write_string('\\u00${b:02x}')
				} else {
					sb.write_u8(b)
				}
			}
		}
	}
	sb.write_u8(`"`)
	return sb.str()
}

pub fn format_guard_receipt_jsonl(r GuardReceipt) string {
	mut sb := strings.new_builder(160)
	sb.write_string('{"ts_ms":${r.ts_ms},"guard":${guard_json_quote(r.guard)},"action":${guard_json_quote(r.action)},"session_id":${guard_json_quote(r.session_id)},"reason":${guard_json_quote(r.reason)}')
	if r.detail.len > 0 {
		sb.write_string(',"detail":${guard_json_quote(r.detail)}')
	}
	sb.write_u8(`}`)
	return sb.str()
}
