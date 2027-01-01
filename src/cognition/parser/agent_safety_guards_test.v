// Scope: White-box unit and adversarial tests for cognition agent safety guards and markdown code-span masking.
// Targets: ToolLoopDetector, tool_loop_max_keys, CodeFenceTracker, format_error_context_budget, validate_tool_exposure_name, has_unterminated_string, lex_shell_command, redact_outgoing_pii, normalize_post_tool_use_result, mask_markdown_code_spans, compile_thompson_nfa, ThompsonNfa.search.
// Invariants: sorted-key loop detection soft=3/hard=5, bounded eviction at tool_loop_max_keys, code-fence suppression, 256/512 UTF-8 safe error truncation, reserved/banned tool rejection, quote-aware shell lexing, outgoing PII masking, is_error never masked, dangling backslash escapes fail closed, start anchor enforces pos==0.
module parser

fn test_tool_loop_detector_sorted_keys_and_thresholds() {
	mut det := ToolLoopDetector{}
	r1 := det.observe('edit', '{"b":2,"a":1}')
	assert r1 == .none
	r2 := det.observe('edit', '{"a":1,"b":2}')
	assert r2 == .none
	r3 := det.observe('edit', '{"a":1, "b":2}')
	assert r3 == .loop_soft
	r4 := det.observe('edit', '{"b":2,"a":1}')
	assert r4 == .loop_soft
	r5 := det.observe('edit', '{"a":1,"b":2}')
	assert r5 == .loop_hard
	// Different arg value resets to separate canonical key.
	r6 := det.observe('edit', '{"a":1,"b":3}')
	assert r6 == .none
	// Same-length distinct malformed JSON strings must not collide; empty/whitespace args normalize to {}.
	assert canonical_tool_call_key('edit', '') == 'edit:{}'
	assert canonical_tool_call_key('edit', '   \t\n  ') == 'edit:{}'
	assert canonical_tool_call_key('edit', '{bad_1') != canonical_tool_call_key('edit', '{bad_2')
	b1 := det.observe('edit', '{bad_1')
	assert b1 == .none
	b2 := det.observe('edit', '{bad_2')
	assert b2 == .none
	b3 := det.observe('edit', '{bad_1')
	assert b3 == .none

	// Bound check: exceeding tool_loop_max_keys evicts oldest entries instead of growing unbounded.
	mut bounded := ToolLoopDetector{}
	for i in 0 .. tool_loop_max_keys + 76 {
		_ = bounded.observe('read', '{"i":${i}}')
	}
	assert bounded.counts.len == tool_loop_max_keys
	assert bounded.order.len == tool_loop_max_keys
	assert canonical_tool_call_key('read', '{"i":0}') !in bounded.counts
	assert canonical_tool_call_key('read', '{"i":${tool_loop_max_keys + 75}}') in bounded.counts
}

fn test_code_fence_error_budget_and_unterminated_string() {
	mut cf := CodeFenceTracker{}
	assert !cf.in_code_block
	s1 := cf.step('hello ```python\ncode')
	assert s1
	s2 := cf.step('more code')
	assert s2
	s3 := cf.step('end ``` done')
	assert !s3

	// Error budget keeps 256 B head + 512 B tail and truncates middle.
	big := 'H'.repeat(256) + 'M'.repeat(400) + 'T'.repeat(512)
	formatted := format_error_context_budget(big)
	assert formatted.contains('[truncated 400 bytes]')
	assert formatted.starts_with('H'.repeat(256))
	assert formatted.ends_with('T'.repeat(512))
	// Exact-length suffix starting with UTF-8 continuation byte 0x80 must return verbatim.
	exact_cont := [u8(0x80), u8(`a`), u8(`b`)].bytestr()
	assert utf8_safe_suffix(exact_cont, 3) == exact_cont

	// Zero-value CausalSafetyGuard initializes immutable_rules lazily via ensure_guard_init.
	mut zero_guard := CausalSafetyGuard{}
	assert zero_guard.immutable_rules.len == 0
	assert zero_guard.evaluate_and_record('s0', 'read', '{}').kind == .allow
	assert zero_guard.immutable_rules.len == 6
	assert 'deny_rm_root' in zero_guard.immutable_rules
	assert zero_guard.evaluate_and_record('s0', 'run_command', 'rm -rf /').kind == .deny

	// Escape-aware unterminated string detection.
	assert !has_unterminated_string('{"k":"v"}')
	assert !has_unterminated_string('{"k":"escaped \\" quote"}')
	assert has_unterminated_string('{"k":"unclosed')
	assert has_unterminated_string('{"k":"trailing \\"')
}

fn test_tool_exposure_tiers_shell_lexer_pii_and_post_tool_use() {
	validate_tool_exposure_name('read_file', .workspace) or { panic(err) }
	mut rejected := false
	validate_tool_exposure_name('admin', .core) or { rejected = true }
	assert rejected
	rejected = false
	validate_tool_exposure_name('all_tools', .workspace) or { rejected = true }
	assert rejected

	segs := lex_shell_command('echo "a b|c" | grep \'x y\' && true; ls')
	assert segs.len == 4
	assert segs[0].argv == ['echo', 'a b|c'] && segs[0].op == '|'
	assert segs[1].argv == ['grep', 'x y'] && segs[1].op == '&&'
	assert segs[2].argv == ['true'] && segs[2].op == ';'
	assert segs[3].argv == ['ls'] && segs[3].op == ''

	redacted := redact_outgoing_pii('Authorization: Bearer secret_token_12345 key=sk-abcdef123456')
	assert !redacted.contains('secret_token_12345')
	assert !redacted.contains('sk-abcdef123456')
	assert redacted.contains('[REDACTED]')

	// PostToolUse hook can never mask original is_error=true back to false.
	out := normalize_post_tool_use_result(true, false, 'failed with Bearer my_secret_token_99')
	assert out.is_error
	assert !out.payload.contains('my_secret_token_99')
}

fn test_mask_markdown_code_spans_fence_vs_double_backtick() {
	// Triple-backtick fence opens a fenced block and masks interior content until closing fence.
	fenced := 'before\n```\ninside_secret\n```\nafter'
	masked_fence := mask_markdown_code_spans(fenced)
	assert masked_fence.contains('before')
	assert !masked_fence.contains('inside_secret')
	assert masked_fence.contains('after')

	// Double backticks followed by text must NOT open a fenced block (kills == -> != on fence opening).
	double_bt := '``x\nkeep_me'
	masked_double := mask_markdown_code_spans(double_bt)
	assert masked_double.contains('keep_me')
	assert masked_double.contains('x')

	// Single-backtick inline span masks only its interior without opening a multiline fence.
	inline_bt := '`tok`\nkeep_inline'
	masked_inline := mask_markdown_code_spans(inline_bt)
	assert !masked_inline.contains('tok')
	assert masked_inline.contains('keep_inline')
}

fn test_thompson_nfa_dangling_escape_and_start_anchor() {
	// Trailing lone backslash sets c.pos == c.pattern.len and must fail closed with dangling-escape error.
	mut esc_err := ''
	if _ := compile_thompson_nfa('abc\\') {
		assert false, 'expected trailing backslash to fail closed'
	} else {
		esc_err = err.msg()
	}
	assert esc_err == 'thompson_nfa_dangling_escape', 'unexpected error: ${esc_err}'

	mut solo_err := ''
	if _ := compile_thompson_nfa('\\') {
		assert false, 'expected lone backslash to fail closed'
	} else {
		solo_err = err.msg()
	}
	assert solo_err == 'thompson_nfa_dangling_escape', 'unexpected error: ${solo_err}'

	// Escaped backslash immediately before end of pattern succeeds and matches literal '\'.
	lit_bs := compile_thompson_nfa('a\\\\') or { panic(err) }
	assert lit_bs.search('a\\').matched
	assert !lit_bs.search('ab').matched

	// Start anchor must traverse from pos==0 and reject matches starting at pos>0.
	anchored := compile_thompson_nfa('^foo$') or { panic(err) }
	assert anchored.search('foo').matched
	assert !anchored.search('xfoo').matched
	assert !anchored.search('foox').matched

	// Anchored pattern with empty-match branch traverses anchor_start even when repeated at pos==0.
	anc_opt := compile_thompson_nfa('^a?b') or { panic(err) }
	assert anc_opt.search('b').matched
	assert anc_opt.search('ab').matched
	assert !anc_opt.search('xb').matched

	// State index 0 is valid (sentinel is -1), so anchor_start -> state 0 must transition at pos==0.
	idx0_nfa := ThompsonNfa{
		pattern: '^'
		start:   1
		states:  [
			NfaState{
				kind: .match_state
			},
			NfaState{
				kind: .anchor_start
				out:  0
			},
		]
	}
	assert idx0_nfa.search('').matched
}

fn test_nfa_git_flag_only_and_curl_dangling_x_boundaries() {
	// Boundary for agent_safety_guards.v:737 (gi < raw_argv.len): when git flags consume
	// all argv entries (gi == raw_argv.len), norm_seg must be 'git' (no trailing space).
	git_exact_nfa := compile_thompson_nfa('^git$') or { panic(err) }
	git_rule := CausalNfaRule{
		rule_id: 'test_git_exact'
		reason:  'git_exact'
		nfa:     git_exact_nfa
	}
	dec_git := evaluate_immutable_nfa_rules('git -C /tmp', ['test_git_exact'], [git_rule]) or {
		panic('expected exact git match when flags consume all argv entries')
	}
	assert dec_git.rule_id == 'test_git_exact'

	// Boundary for agent_safety_guards.v:1138 (i + 2 < argv.len): trailing 'curl -X'
	// (i + 2 == argv.len) must not index past argv.len.
	mut g := new_causal_safety_guard()
	assert g.evaluate_and_record('s-mut', 'web_fetch', 'https://example.com').kind == .allow
	assert g.evaluate_and_record('s-mut', 'run_command', 'curl -X').kind == .allow
	assert g.evaluate_and_record('s-mut', 'run_command', 'curl -X POST').rule_id == 'causal_network_taint_then_exfil'
}

fn test_causal_safety_guard_concurrent_evaluate() {
	mut g := new_causal_safety_guard()
	mut g_ptr := &g
	n_threads := 8
	per_thread := 64
	mut threads := []thread bool{cap: n_threads}
	for tid in 0 .. n_threads {
		threads << spawn fn [mut g_ptr, tid, per_thread] () bool {
			sid := 'conc-${tid}'
			for i := 0; i < per_thread; i++ {
				if i == 0 {
					if g_ptr.evaluate_and_record(sid, 'edit_file', '{"p":"x"}').kind != .allow {
						return false
					}
				} else {
					d := g_ptr.evaluate_and_record(sid, 'apply', '')
					if d.kind != .deny || d.rule_id != 'causal_edit_then_apply' {
						return false
					}
				}
			}
			return true
		}()
	}
	for t in threads {
		assert t.wait()
	}
	g.mu.@lock()
	session_count := g.sessions.len
	g.mu.unlock()
	assert session_count == n_threads
}
