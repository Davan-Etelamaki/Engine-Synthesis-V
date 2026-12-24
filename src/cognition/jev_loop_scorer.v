module cognition

import json2
import math
import strings
import sync
import time

// ============================================================================
// JEV 10-feature calibrated logistic loop scorer, 6-filter asymmetric cascade,
// and multi-turn request-entry tool-call loop circuit breaker.
// ============================================================================

pub const jev_block_at = f64(0.8)
pub const jev_pass_at = f64(0.5)
pub const loop_lookback_window = 10
pub const loop_repeat_threshold = 3
pub const loop_breaker_max_entries = 4096
pub const loop_breaker_ttl_secs = i64(1800)
pub const loop_breaker_hardstop_nudges = 3

// Fitted standardized logistic parameters (from jev-loop-model.json).
const jev_intercept = f64(0.2612582461661355)

// Feature order:
// 0: reps, 1: distinct, 2: first_pos, 3: err, 4: leaked,
// 5: log1p_arg_len, 6: n_sig, 7: dom_err_frac, 8: tool_arg_variants, 9: others_unique
const jev_coef = [
	f64(0.8284543796330295),
	f64(-0.8635324477064108),
	f64(-0.6391620836448157),
	f64(0.7675072668850015),
	f64(0.31770767516880555),
	f64(0.07084595593154479),
	f64(-0.6469071640612265),
	f64(0.7675072668850015),
	f64(0.0),
	f64(-0.669756019584701),
]!

const jev_mean = [
	f64(4.465),
	f64(3.905),
	f64(7.295),
	f64(0.47),
	f64(0.06),
	f64(3.6569050779404937),
	f64(7.37),
	f64(0.47),
	f64(1.0),
	f64(0.86),
]!

const jev_std = [
	f64(0.7062400441776138),
	f64(2.1461535359801243),
	f64(1.875626561978688),
	f64(0.4990991885387117),
	f64(0.23748684174075887),
	f64(1.1354188900716093),
	f64(1.9603826157156143),
	f64(0.4990991885387117),
	f64(1.0),
	f64(0.34698703145794985),
]!

pub struct LoopToolCall {
pub:
	name      string
	arguments string
}

pub struct LoopTurnMsg {
pub:
	role       string
	content    string
	tool_calls []LoopToolCall
}

pub struct JevFeatures {
pub:
	reps              int
	distinct          int
	first_pos         int
	err               int
	arg_len           int
	n_sig             int
	leaked            int
	dom_err_frac      f64
	tool_arg_variants int
	others_unique     int
}

pub struct JevFilterLeans {
pub:
	model         string
	error_pairing string
	progress      string
	arg_mutation  string
	trajectory    string
	silent_spin   string
}

pub struct JevDepthScore {
pub:
	depth int
	valid bool
	prob  f64
}

pub struct JevStackedResult {
pub:
	verdict string // 'block' | 'defer' | 'pass'
	score   f64
	filters JevFilterLeans
	depths  []JevDepthScore
}

pub struct LoopBreakerDecision {
pub:
	action      string // 'pass' | 'defer' | 'hardstop'
	sig         string
	reason      string
	nudge_count int
	jev_verdict string
	jev_score   f64
}

struct LoopBreakerEntry {
mut:
	nudge_count int
	last_seen   i64
}

pub struct LoopBreakerTable {
mut:
	mu           sync.Mutex
	entries      map[string]LoopBreakerEntry
	max_entries  int = loop_breaker_max_entries
	ttl_secs     i64 = loop_breaker_ttl_secs
	hardstop_at  int = loop_breaker_hardstop_nudges
	now_fn       fn () i64 = fn () i64 {
		return time.now().unix()
	}
}

pub fn new_loop_breaker_table() LoopBreakerTable {
	return LoopBreakerTable{
		entries:     map[string]LoopBreakerEntry{}
		max_entries: loop_breaker_max_entries
		ttl_secs:    loop_breaker_ttl_secs
		hardstop_at: loop_breaker_hardstop_nudges
		now_fn:      fn () i64 {
			return time.now().unix()
		}
	}
}

// Unified leaked-tag matcher covering tool-call and thinking tag leaks.
pub fn has_leaked_tool_or_think_tag(content string) bool {
	if content.len == 0 {
		return false
	}
	if content.contains('<tool_call>') || content.contains('<|tool_call>')
		|| content.contains('<function=') || content.contains('<thinking>') {
		return true
	}
	if content.contains('<|begin|thought') || content.contains('<begin|thought')
		|| content.contains('<|beginthought') || content.contains('<beginthought') {
		return true
	}
	return false
}

fn is_tool_error_text(text string) bool {
	if text.len == 0 {
		return false
	}
	low := text.to_lower()
	markers := [
		'error',
		'failed',
		'failure',
		'exception',
		'traceback',
		'denied',
		'not found',
		'no such',
		'timeout',
		'timed out',
		'refused',
	]
	for m in markers {
		if low.contains(m) {
			return true
		}
	}
	for prefix in ['exit code ', 'rc='] {
		mut pos := 0
		for {
			idx := low.index_after(prefix, pos) or { break }
			dig_idx := idx + prefix.len
			if dig_idx < low.len && low[dig_idx] >= `1` && low[dig_idx] <= `9` {
				return true
			}
			pos = idx + prefix.len
		}
	}
	return false
}

fn is_path_like_key(key string) bool {
	k := key.trim_space().to_lower()
	if k in ['path', 'file', 'filepath', 'file_path', 'filename', 'dir', 'directory', 'target',
		'source', 'src', 'dst', 'dest', 'cwd', 'root', 'workspace'] {
		return true
	}
	return k.ends_with('_path') || k.ends_with('_file') || k.ends_with('_dir')
}

fn canonicalize_path_value(val string) string {
	mut s := val.trim_space()
	for {
		if s.starts_with('./') {
			s = s[2..]
		} else if s.starts_with('.\\') {
			s = s[2..]
		} else if s.starts_with('~/') {
			s = s[2..]
		} else if s.starts_with(r'$HOME/') {
			s = s[6..]
		} else {
			break
		}
	}
	for s.contains('//') {
		s = s.replace('//', '/')
	}
	return s
}

fn canonicalize_cli_value(val string) string {
	base := canonicalize_bash_command(val)
	if base.len == 0 {
		return ''
	}
	// Split preserving quoted tokens, then sort standalone CLI flags after the command word.
	mut tokens := []string{}
	mut cur := strings.new_builder(32)
	mut in_sq := false
	mut in_dq := false
	for ch in base {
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
		if !in_sq && !in_dq && (ch == ` ` || ch == `\t`) {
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
	if tokens.len <= 2 {
		return tokens.join(' ')
	}
	mut flags := []string{}
	mut positional := []string{}
	positional << tokens[0]
	for i := 1; i < tokens.len; i++ {
		tok := tokens[i]
		if tok.starts_with('-') && tok.len > 1 {
			flags << tok
		} else {
			positional << tok
		}
	}
	flags.sort()
	mut out := []string{cap: tokens.len}
	out << positional[0]
	for fl in flags {
		out << fl
	}
	for i := 1; i < positional.len; i++ {
		out << positional[i]
	}
	return out.join(' ')
}

fn canonical_json_any(val json2.Any, parent_key string) string {
	match val {
		map[string]json2.Any {
			mut ks := val.keys()
			ks.sort()
			mut sb := strings.new_builder(64)
			sb.write_u8(`{`)
			for i, k in ks {
				if i > 0 {
					sb.write_u8(`,`)
				}
				sb.write_string(json2.encode(k))
				sb.write_u8(`:`)
				v := val[k] or { json2.Any(json2.Null{}) }
				sb.write_string(canonical_json_any(v, k))
			}
			sb.write_u8(`}`)
			return sb.str()
		}
		[]json2.Any {
			mut sb := strings.new_builder(32)
			sb.write_u8(`[`)
			for i, item in val {
				if i > 0 {
					sb.write_u8(`,`)
				}
				sb.write_string(canonical_json_any(item, parent_key))
			}
			sb.write_u8(`]`)
			return sb.str()
		}
		string {
			mut s := val
			pk := parent_key.trim_space().to_lower()
			if is_path_like_key(pk) {
				s = canonicalize_path_value(s)
			} else if pk in ['command', 'cmd', 'args'] {
				s = canonicalize_cli_value(s)
			}
			return json2.encode(s)
		}
		bool {
			return if val { 'true' } else { 'false' }
		}
		i64 {
			return '${val}'
		}
		int {
			return '${val}'
		}
		u64 {
			return '${val}'
		}
		f64 {
			return '${val}'
		}
		f32 {
			return '${val}'
		}
		json2.Null {
			return 'null'
		}
		else {
			return json2.encode(val.str())
		}
	}
}

// Semantic argument canonicalization: key-sorted JSON, path normalization on
// path-like keys, and CLI flag sorting on command/cmd/args.
pub fn canonicalize_tool_args(args_json string) string {
	tr := args_json.trim_space()
	if tr.len == 0 {
		return ''
	}
	if decoded := json2.decode[json2.Any](tr) {
		return canonical_json_any(decoded, '')
	}
	return tr
}

// Computes the canonical sorted multi-call signature for an assistant turn,
// or a LEAKED signature if no tool_calls are present and a leaked tag is found.
pub fn loop_message_signature(msg LoopTurnMsg) ?[]string {
	if msg.tool_calls.len > 0 {
		mut parts := []string{cap: msg.tool_calls.len}
		for tc in msg.tool_calls {
			name := if tc.name.trim_space().len > 0 { tc.name.trim_space() } else { '?' }
			canon_args := canonicalize_tool_args(tc.arguments)
			parts << '${name}:${canon_args}'
		}
		parts.sort()
		return parts
	}
	if has_leaked_tool_or_think_tag(msg.content) {
		return ['LEAKED:${msg.content.trim_space()}']
	}
	return none
}

fn sig_to_key(sig []string) string {
	return sig.join('\x1f')
}

fn arg_canon_flat(args_json string) string {
	tr := args_json.trim_space()
	if decoded := json2.decode[json2.Any](tr) {
		if decoded is map[string]json2.Any {
			mut ks := decoded.keys()
			ks.sort()
			mut vals := []string{cap: ks.len}
			for k in ks {
				v := decoded[k] or { json2.Any('') }
				vals << v.str()
			}
			return vals.join(' ')
		}
		return decoded.str()
	}
	return tr
}

fn arg_related(a string, b string) bool {
	mut anchor := 20
	if a.len < anchor {
		anchor = a.len
	}
	if b.len < anchor {
		anchor = b.len
	}
	if anchor == 0 {
		return a == b
	}
	return a[..anchor] == b[..anchor]
}

fn truncate_to_depth(messages []LoopTurnMsg, depth int) []LoopTurnMsg {
	mut idx := []int{}
	for i, m in messages {
		if m.role == 'assistant' {
			if _ := loop_message_signature(m) {
				idx << i
			}
		}
	}
	if idx.len <= depth {
		return messages
	}
	start := idx[idx.len - depth]
	return messages[start..]
}

fn split_part_name_args(part string) (string, string) {
	if colon := part.index(':') {
		return part[..colon], part[colon + 1..]
	}
	return part, ''
}

pub fn jev_extract_features(messages []LoopTurnMsg, window int) ?JevFeatures {
	eff_win := if window > 0 { window } else { loop_lookback_window }
	win_msgs := truncate_to_depth(messages, eff_win)
	mut sigs := [][]string{}
	mut sig_keys := []string{}
	mut tool_texts := []string{}
	for msg in win_msgs {
		if msg.role == 'assistant' {
			if s := loop_message_signature(msg) {
				sigs << s
				sig_keys << sig_to_key(s)
			}
		} else if msg.role == 'tool' {
			tool_texts << msg.content
		}
	}
	if sigs.len == 0 {
		return none
	}
	mut counts := map[string]int{}
	mut key_to_sig := map[string][]string{}
	for i, k in sig_keys {
		counts[k] = (counts[k] or { 0 }) + 1
		if k !in key_to_sig {
			key_to_sig[k] = sigs[i]
		}
	}
	mut maxc := 0
	for _, c in counts {
		if c > maxc {
			maxc = c
		}
	}
	// Deterministic tie-break: lexicographically smallest signature key among max counts.
	mut dom_key := ''
	mut first_cand := true
	for k, c in counts {
		if c == maxc {
			if first_cand || k < dom_key {
				dom_key = k
				first_cand = false
			}
		}
	}
	dom := key_to_sig[dom_key]
	reps := counts[dom_key]

	mut first_idx := 0
	for i, k in sig_keys {
		if k == dom_key {
			first_idx = i
			break
		}
	}
	first_pos := sigs.len - first_idx
	mut err_flag := 0
	for t in tool_texts {
		if is_tool_error_text(t) {
			err_flag = 1
			break
		}
	}
	mut arg_len := 0
	for part in dom {
		if !part.starts_with('LEAKED:') {
			_, a := split_part_name_args(part)
			arg_len += a.len
		}
	}
	leaked := if dom.len == 1 && dom[0].starts_with('LEAKED:') { 1 } else { 0 }

	mut dom_err := 0
	mut dom_tot := 0
	mut arg_sets := map[string]bool{}
	dom_tool, dom_args := if leaked == 0 && dom.len > 0 {
		split_part_name_args(dom[0])
	} else {
		'', ''
	}
	dom_canon := arg_canon_flat(dom_args)

	mut has_prev := false
	mut prev_key := ''
	for msg in win_msgs {
		if msg.role == 'assistant' {
			if ps := loop_message_signature(msg) {
				has_prev = true
				prev_key = sig_to_key(ps)
				if leaked == 0 {
					for part in ps {
						name, args := split_part_name_args(part)
						if name == dom_tool {
							canon := arg_canon_flat(args)
							if arg_related(canon, dom_canon) {
								arg_sets[canon] = true
							}
						}
					}
				}
			} else {
				has_prev = false
				prev_key = ''
			}
		} else if msg.role == 'tool' && has_prev {
			if prev_key == dom_key {
				dom_tot++
				if is_tool_error_text(msg.content) {
					dom_err++
				}
			}
		}
	}

	mut has_others := false
	mut all_others_one := true
	for k, c in counts {
		if k != dom_key {
			has_others = true
			if c != 1 {
				all_others_one = false
			}
		}
	}
	others_unique := if has_others && all_others_one { 1 } else { 0 }
	dom_err_frac := if dom_tot > 0 { f64(dom_err) / f64(dom_tot) } else { 0.0 }
	tav := if arg_sets.len > 0 { arg_sets.len } else { 1 }

	return JevFeatures{
		reps:              reps
		distinct:          counts.len
		first_pos:         first_pos
		err:               err_flag
		arg_len:           arg_len
		n_sig:             sigs.len
		leaked:            leaked
		dom_err_frac:      dom_err_frac
		tool_arg_variants: tav
		others_unique:     others_unique
	}
}

pub fn jev_score(feats &JevFeatures) f64 {
	raw := [
		f64(feats.reps),
		f64(feats.distinct),
		f64(feats.first_pos),
		f64(feats.err),
		f64(feats.leaked),
		math.log1p(f64(feats.arg_len)),
		f64(feats.n_sig),
		feats.dom_err_frac,
		f64(feats.tool_arg_variants),
		f64(feats.others_unique),
	]!
	mut z := jev_intercept
	for i := 0; i < 10; i++ {
		z += jev_coef[i] * ((raw[i] - jev_mean[i]) / jev_std[i])
	}
	if z < -60.0 {
		return 0.0
	}
	if z > 60.0 {
		return 1.0
	}
	return 1.0 / (1.0 + math.exp(-z))
}

pub fn jev_verdict(feats &JevFeatures) string {
	p := jev_score(feats)
	if p >= jev_block_at {
		return 'block'
	}
	if p <= jev_pass_at {
		return 'pass'
	}
	return 'defer'
}

pub fn jev_depth_scores(messages []LoopTurnMsg) []JevDepthScore {
	depths := [4, 7, 10]
	mut out := []JevDepthScore{cap: depths.len}
	for d in depths {
		sub := truncate_to_depth(messages, d)
		if feats := jev_extract_features(sub, d) {
			out << JevDepthScore{
				depth: d
				valid: true
				prob:  jev_score(&feats)
			}
		} else {
			out << JevDepthScore{
				depth: d
				valid: false
				prob:  0.0
			}
		}
	}
	return out
}

pub fn jev_filters(feats &JevFeatures, depths []JevDepthScore) JevFilterLeans {
	m_lean := jev_verdict(feats)
	frac := feats.dom_err_frac
	err_lean := if frac >= 0.75 {
		'block'
	} else if frac == 0.0 && feats.others_unique != 0 {
		'pass'
	} else {
		'defer'
	}
	prog_lean := if feats.others_unique != 0 && feats.distinct >= 5 {
		'pass'
	} else if feats.distinct <= 2 && feats.reps >= 4 {
		'block'
	} else {
		'defer'
	}
	arg_lean := if feats.tool_arg_variants >= 2 {
		'pass'
	} else if feats.reps >= 5 && feats.others_unique == 0 {
		'block'
	} else {
		'defer'
	}

	mut traj_lean := 'defer'
	mut valid_ds := []JevDepthScore{}
	for ds in depths {
		if ds.valid {
			valid_ds << ds
		}
	}
	if valid_ds.len >= 2 {
		mut min_p := valid_ds[0].prob
		mut max_p := valid_ds[0].prob
		mut min_d := valid_ds[0].depth
		mut max_d := valid_ds[0].depth
		mut p_at_min_d := valid_ds[0].prob
		mut p_at_max_d := valid_ds[0].prob
		for ds in valid_ds {
			if ds.prob < min_p {
				min_p = ds.prob
			}
			if ds.prob > max_p {
				max_p = ds.prob
			}
			if ds.depth < min_d {
				min_d = ds.depth
				p_at_min_d = ds.prob
			}
			if ds.depth > max_d {
				max_d = ds.depth
				p_at_max_d = ds.prob
			}
		}
		slope := max_p - min_p
		trend := p_at_max_d - p_at_min_d
		if trend >= 0.15 && feats.others_unique == 0 {
			traj_lean = 'block'
		} else if trend <= -0.05 && slope < 0.2 && feats.others_unique != 0 {
			traj_lean = 'pass'
		}
	}

	silent_lean := if feats.reps >= 5 && feats.distinct <= 3 && feats.others_unique == 0 {
		'block'
	} else {
		'defer'
	}
	return JevFilterLeans{
		model:         m_lean
		error_pairing: err_lean
		progress:      prog_lean
		arg_mutation:  arg_lean
		trajectory:    traj_lean
		silent_spin:   silent_lean
	}
}

pub fn jev_aggregate(f JevFilterLeans) string {
	vetoed := f.error_pairing == 'pass' || f.trajectory == 'pass' || f.progress == 'pass'
	hard_block := (f.model == 'block' && !vetoed) || (f.silent_spin == 'block' && !vetoed)
	clean_pass := f.model == 'pass' && f.trajectory != 'block' && f.arg_mutation != 'block'
		&& f.progress != 'block' && f.silent_spin != 'block'
	if hard_block {
		return 'block'
	}
	if clean_pass {
		return 'pass'
	}
	return 'defer'
}

pub fn jev_stacked_verdict(messages []LoopTurnMsg) JevStackedResult {
	feats := jev_extract_features(messages, loop_lookback_window) or {
		return JevStackedResult{
			verdict: 'block'
			score:   1.0
		}
	}
	p := jev_score(&feats)
	ds := jev_depth_scores(messages)
	f := jev_filters(&feats, ds)
	return JevStackedResult{
		verdict: jev_aggregate(f)
		score:   p
		filters: f
		depths:  ds
	}
}

fn (mut t LoopBreakerTable) prune_locked(now i64) {
	mut expired := []string{}
	for k, e in t.entries {
		if now - e.last_seen > t.ttl_secs {
			expired << k
		}
	}
	for k in expired {
		t.entries.delete(k)
	}
	for t.entries.len >= t.max_entries {
		mut oldest_k := ''
		mut oldest_ts := i64(0)
		mut first := true
		for k, e in t.entries {
			if first || e.last_seen < oldest_ts {
				oldest_k = k
				oldest_ts = e.last_seen
				first = false
			}
		}
		if oldest_k.len == 0 {
			break
		}
		t.entries.delete(oldest_k)
	}
}

// Multi-turn request-entry tool-call loop circuit breaker.
// Coordinator wiring entry point for openai_completions.v / anthropic_messages.v / openai_responses.v.
pub fn (mut t LoopBreakerTable) evaluate_request(msgs []LoopTurnMsg) LoopBreakerDecision {
	return t.check_with_session('', msgs)
}

// Session-scoped variant of evaluate_request to prevent cross-session key collisions.
pub fn (mut t LoopBreakerTable) check_with_session(session_hash string, msgs []LoopTurnMsg) LoopBreakerDecision {
	// Collect up to loop_lookback_window most recent signatured assistant turns (newest first).
	mut sigs_newest := []string{cap: loop_lookback_window}
	for i := msgs.len - 1; i >= 0 && sigs_newest.len < loop_lookback_window; i-- {
		if msgs[i].role == 'assistant' {
			if s := loop_message_signature(msgs[i]) {
				sigs_newest << sig_to_key(s)
			}
		}
	}
	if sigs_newest.len < loop_repeat_threshold {
		return LoopBreakerDecision{
			action: 'pass'
			reason: 'insufficient_history'
		}
	}
	mut counts := map[string]int{}
	for sk in sigs_newest {
		counts[sk] = (counts[sk] or { 0 }) + 1
	}
	mut dom_sig := ''
	mut dom_count := 0
	for sk, c in counts {
		if c > dom_count || (c == dom_count && (dom_sig.len == 0 || sk < dom_sig)) {
			dom_sig = sk
			dom_count = c
		}
	}
	if dom_count < loop_repeat_threshold {
		return LoopBreakerDecision{
			action: 'pass'
			sig:    dom_sig
			reason: 'below_repeat_threshold'
		}
	}
	entry_key := if session_hash.len > 0 { '${session_hash}:${dom_sig}' } else { dom_sig }
	// Live-tail gate: the latest signatured assistant turn must be the dominant signature.
	if sigs_newest[0] != dom_sig {
		t.mu.@lock()
		if mut existing := t.entries[entry_key] {
			existing.nudge_count = 0
			t.entries[entry_key] = existing
		}
		t.mu.unlock()
		return LoopBreakerDecision{
			action: 'pass'
			sig:    dom_sig
			reason: 'live_tail_mismatch'
		}
	}

	jev := jev_stacked_verdict(msgs)
	if jev.verdict == 'pass' {
		return LoopBreakerDecision{
			action:      'pass'
			sig:         dom_sig
			reason:      'jev_pass'
			jev_verdict: jev.verdict
			jev_score:   jev.score
		}
	}

	now := t.now_fn()
	t.mu.@lock()
	defer {
		t.mu.unlock()
	}
	if entry_key !in t.entries {
		t.prune_locked(now)
	}
	mut entry := t.entries[entry_key] or {
		LoopBreakerEntry{
			nudge_count: 0
			last_seen:   now
		}
	}
	if now - entry.last_seen > t.ttl_secs {
		entry.nudge_count = 0
	}
	entry.nudge_count++
	entry.last_seen = now
	cur_nudges := entry.nudge_count

	if cur_nudges >= t.hardstop_at && jev.verdict != 'defer' {
		// Reset counter on hard-stop so a subsequent fresh turn does not stay wedged.
		entry.nudge_count = 0
		t.entries[entry_key] = entry
		return LoopBreakerDecision{
			action:      'hardstop'
			sig:         dom_sig
			reason:      'nudge_limit_hardstop'
			nudge_count: cur_nudges
			jev_verdict: jev.verdict
			jev_score:   jev.score
		}
	}
	t.entries[entry_key] = entry
	reason := if jev.verdict == 'defer' { 'jev_defer_nudge' } else { 'nudge_escalate' }
	return LoopBreakerDecision{
		action:      'defer'
		sig:         dom_sig
		reason:      reason
		nudge_count: cur_nudges
		jev_verdict: jev.verdict
		jev_score:   jev.score
	}
}
