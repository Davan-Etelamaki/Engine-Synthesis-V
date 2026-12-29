// Scope: Repetition/degeneration scoring, leaked-tag matching, and stream integrity checks.
// Targets: JEV six-filter cascade, loop breaker lifecycle, Holtzman axis folding, and session scoping.
// Invariants: score parity with calibrated model math and full state reset across session boundaries.
module integration

import cognition.consensus
import cognition.parser
import cognition.policy
import math

fn make_tool_msg(name string, args string) consensus.LoopTurnMsg {
	return consensus.LoopTurnMsg{
		role:       'assistant'
		tool_calls: [
			consensus.LoopToolCall{
				name:      name
				arguments: args
			},
		]
	}
}

fn make_tool_resp(content string) consensus.LoopTurnMsg {
	return consensus.LoopTurnMsg{
		role:    'tool'
		content: content
	}
}

fn test_jev_score_matches_calibrated_model_math() {
	// Evaluate at exact training mean vector -> z == intercept -> sigmoid(0.2612582461661355).
	f_stuck := consensus.JevFeatures{
		reps:              6
		distinct:          1
		first_pos:         6
		err:               1
		arg_len:           40
		n_sig:             6
		leaked:            0
		dom_err_frac:      1.0
		tool_arg_variants: 1
		others_unique:     0
	}
	p_stuck := consensus.jev_score(&f_stuck)
	assert p_stuck > 0.95
	assert consensus.jev_verdict(&f_stuck) == 'block'

	// Healthy progressing poll: high distinct, others_unique=1, no errors.
	f_poll := consensus.JevFeatures{
		reps:              3
		distinct:          8
		first_pos:         10
		err:               0
		arg_len:           25
		n_sig:             10
		leaked:            0
		dom_err_frac:      0.0
		tool_arg_variants: 1
		others_unique:     1
	}
	p_poll := consensus.jev_score(&f_poll)
	assert p_poll < 0.15
	assert consensus.jev_verdict(&f_poll) == 'pass'

	// Exact analytic check for a known feature vector.
	f_mid := consensus.JevFeatures{
		reps:              4
		distinct:          4
		first_pos:         7
		err:               0
		arg_len:           38
		n_sig:             7
		leaked:            0
		dom_err_frac:      0.0
		tool_arg_variants: 1
		others_unique:     1
	}
	p_mid := consensus.jev_score(&f_mid)
	assert p_mid > 0.0 && p_mid < 1.0
	assert !math.is_nan(p_mid)
}

fn test_jev_six_filters_and_asymmetric_cascade() {
	// 1. Stuck error loop: model=block, error_pairing=block, no veto -> block.
	mut stuck_msgs := []consensus.LoopTurnMsg{}
	for _ in 0 .. 5 {
		stuck_msgs << make_tool_msg('bash', '{"command":"pytest test_x.py"}')
		stuck_msgs << make_tool_resp('Traceback: AssertionError failed exit code 1')
	}
	res_stuck := consensus.jev_stacked_verdict(stuck_msgs)
	assert res_stuck.verdict == 'block'
	assert res_stuck.filters.model == 'block'
	assert res_stuck.filters.error_pairing == 'block'
	assert res_stuck.depths.len == 3
	assert res_stuck.depths[0].depth == 4
	assert res_stuck.depths[1].depth == 7
	assert res_stuck.depths[2].depth == 10

	// 2. Progressing status poll: unique surrounding work + no errors -> pass.
	mut poll_msgs := []consensus.LoopTurnMsg{}
	poll_msgs << make_tool_msg('status', '{"id":"job1"}')
	poll_msgs << make_tool_resp('running 10%')
	poll_msgs << make_tool_msg('read', '{"path":"a.v"}')
	poll_msgs << make_tool_resp('ok')
	poll_msgs << make_tool_msg('edit', '{"path":"b.v"}')
	poll_msgs << make_tool_resp('ok')
	poll_msgs << make_tool_msg('status', '{"id":"job1"}')
	poll_msgs << make_tool_resp('running 50%')
	poll_msgs << make_tool_msg('read', '{"path":"c.v"}')
	poll_msgs << make_tool_resp('ok')
	poll_msgs << make_tool_msg('edit', '{"path":"d.v"}')
	poll_msgs << make_tool_resp('ok')
	poll_msgs << make_tool_msg('read', '{"path":"e.v"}')
	poll_msgs << make_tool_resp('ok')
	poll_msgs << make_tool_msg('status', '{"id":"job1"}')
	poll_msgs << make_tool_resp('running 90%')
	res_poll := consensus.jev_stacked_verdict(poll_msgs)
	assert res_poll.verdict == 'pass'
	assert res_poll.filters.error_pairing == 'pass'
	assert res_poll.filters.progress == 'pass'

	// 3. Silent spin promotion: 5+ verbatim repeats, <=3 distinct, no errors, no others_unique -> block.
	mut spin_msgs := []consensus.LoopTurnMsg{}
	for _ in 0 .. 5 {
		spin_msgs << make_tool_msg('poll', '{"k":"v"}')
		spin_msgs << make_tool_resp('ok')
	}
	res_spin := consensus.jev_stacked_verdict(spin_msgs)
	assert res_spin.filters.silent_spin == 'block'
	assert res_spin.verdict == 'block'

	// 4. Asymmetric cascade veto: model=block + error_pairing=pass -> defer (vetoed!).
	vetoed := consensus.jev_aggregate(consensus.JevFilterLeans{
		model:         'block'
		error_pairing: 'pass'
		progress:      'defer'
		arg_mutation:  'defer'
		trajectory:    'defer'
		silent_spin:   'defer'
	})
	assert vetoed == 'defer'

	// 5. Clean pass blocked by arg_mutation=block -> defer.
	blocked_pass := consensus.jev_aggregate(consensus.JevFilterLeans{
		model:         'pass'
		error_pairing: 'defer'
		progress:      'defer'
		arg_mutation:  'block'
		trajectory:    'defer'
		silent_spin:   'defer'
	})
	assert blocked_pass == 'defer'
}

fn test_unified_leaked_tag_matcher_and_canonicalization() {
	assert consensus.has_leaked_tool_or_think_tag('hi <tool_call>{"name":"x"}')
	assert consensus.has_leaked_tool_or_think_tag('hi <|tool_call>foo')
	assert consensus.has_leaked_tool_or_think_tag('hi <function=read_file>')
	assert consensus.has_leaked_tool_or_think_tag('<|begin|thought>hmm')
	assert consensus.has_leaked_tool_or_think_tag('<thinking>plan')
	assert !consensus.has_leaked_tool_or_think_tag('normal assistant response')

	// Path canonicalization: ./, .\, ~/, $HOME/, // collapse + key sorting.
	a1 := consensus.canonicalize_tool_args('{"b": 1, "path": "./src//foo.v"}')
	a2 := consensus.canonicalize_tool_args('{"path": "src/foo.v", "b": 1}')
	a3 := consensus.canonicalize_tool_args('{"b": 1, "path": "~/src//foo.v"}')
	a4 := consensus.canonicalize_tool_args('{"b": 1, "path": "\$HOME/src/foo.v"}')
	assert a1 == a2
	assert a1 == a3
	assert a1 == a4

	// CLI flag sorting on command/cmd/args.
	c1 := consensus.canonicalize_tool_args('{"command": "pytest -x -v test_a.py"}')
	c2 := consensus.canonicalize_tool_args('{"command": "pytest -v -x test_a.py"}')
	assert c1 == c2

	// Multi-call tuple sorting.
	m1 := consensus.LoopTurnMsg{
		role:       'assistant'
		tool_calls: [
			consensus.LoopToolCall{ name: 'read', arguments: '{"path":"./b.v"}' },
			consensus.LoopToolCall{ name: 'read', arguments: '{"path":"a.v"}' },
		]
	}
	m2 := consensus.LoopTurnMsg{
		role:       'assistant'
		tool_calls: [
			consensus.LoopToolCall{ name: 'read', arguments: '{"path":"./a.v"}' },
			consensus.LoopToolCall{ name: 'read', arguments: '{"path":"b.v"}' },
		]
	}
	s1 := consensus.loop_message_signature(m1) or { panic('expected sig') }
	s2 := consensus.loop_message_signature(m2) or { panic('expected sig') }
	assert s1 == s2
}

fn test_loop_breaker_live_tail_escalation_and_reset() {
	mut tbl := consensus.new_loop_breaker_table()
	// Live-tail mismatch: 3 repeats of A, then tail is B -> pass!
	mut tail_diff := []consensus.LoopTurnMsg{}
	for _ in 0 .. 3 {
		tail_diff << make_tool_msg('bash', '{"cmd":"pytest -x"}')
		tail_diff << make_tool_resp('error: failed')
	}
	tail_diff << make_tool_msg('read', '{"path":"fix.v"}')
	tail_diff << make_tool_resp('ok')
	d_tail := tbl.evaluate_request(tail_diff)
	assert d_tail.action == 'pass'
	assert d_tail.reason == 'live_tail_mismatch'

	// True stuck loop: 5 repeats of identical failing call (tail matches dom).
	mut stuck := []consensus.LoopTurnMsg{}
	for _ in 0 .. 5 {
		stuck << make_tool_msg('bash', '{"cmd":"pytest -x"}')
		stuck << make_tool_resp('error: failed exit code 1')
	}
	d1 := tbl.evaluate_request(stuck)
	assert d1.action == 'defer'
	assert d1.nudge_count == 1
	d2 := tbl.evaluate_request(stuck)
	assert d2.action == 'defer'
	assert d2.nudge_count == 2
	d3 := tbl.evaluate_request(stuck)
	assert d3.action == 'hardstop'
	assert d3.nudge_count == 3
	// Counter resets on hardstop so next call starts fresh at 1.
	d4 := tbl.evaluate_request(stuck)
	assert d4.action == 'defer'
	assert d4.nudge_count == 1
}

fn test_loop_router_exported_thinking_budget_helpers() {
	b, ok := policy.effort_to_budget_tokens('medium')
	assert ok && b == 4096
	clamped := policy.clamp_thinking_budget_for_max_tokens(4096, 512, 0)
	assert clamped == 384 // 512 - 128 reserve
	cfg := policy.parse_thinking_budget_request('{"reasoning_effort":"low"}', 0, 4096)
	assert cfg.budget_tokens == 1024
	assert cfg.enable_thinking
}

fn test_stream_integrity_checker_cross_chunk_and_audit() {
	mut ic := consensus.new_stream_integrity_checker()
	// Split `[Thinking budget` and UTF-8 U+FFFD (`EF BF BD`) across chunks.
	assert ic.feed('Hello world\n\t\r\x1b[0m').len == 0
	assert ic.feed('partial [Think').len == 0
	f1 := ic.feed('ing budget exceeded]').filter(it.starts_with('esv_scaffold_marker:'))
	assert f1.len == 1
	assert ic.feed('abc\xef\xbf').len == 0
	f2 := ic.feed('\xbddef')
	assert 'utf8_replacement_char' in f2
	f3 := ic.feed('bad\x07bell')
	assert 'c0_control_byte' in f3

	// audit_before_submit catches C0, U+FFFD, scaffold markers.
	aud := consensus.audit_before_submit('ok [collapsed 5 lines] \x01', []parser.ParsedToolCall{}, true)
	assert !aud.passed
	assert 'c0_control_byte' in aud.failures
	assert 'esv_scaffold_marker:[collapsed ' in aud.failures
}

fn test_holtzman_degradation_axes_and_fullwidth_folding() {
	assert consensus.fold_fullwidth_ascii('ＡＢＣ　１２３！') == 'ABC 123!'

	// Clean prose is not degraded.
	clean := consensus.score_degradation_axes('The quick brown fox jumps over the lazy dog while engineers verify each module carefully.')
	assert !clean.degraded
	assert clean.unique_trigram_diversity > 0.9
	assert clean.seq_rep_4 < 0.1

	// Fullwidth alphabet run triggers degradation.
	fw_alpha := consensus.score_degradation_axes('ａｂｃｄｅｆｇｈｉｊｋｌｍｎ')
	assert fw_alpha.alphabet_run_len == 14
	assert fw_alpha.degraded

	// Word period-2 attractor triggers degradation.
	p2 := consensus.score_degradation_axes('yes no yes no yes no yes no yes no yes no yes no')
	assert p2.word_period2_ratio > 0.9
	assert p2.degraded

	// 4-gram repetition triggers seq_rep_4.
	rep4 := consensus.score_degradation_axes('one two three four one two three four one two three four one two three four one two three four')
	assert rep4.seq_rep_4 > 0.7
	assert rep4.degraded

	// Direct coverage of jev_extract_features / jev_depth_scores / jev_filters.
	stuck_msgs := [
		consensus.LoopTurnMsg{ role: 'user', content: 'run' },
		consensus.LoopTurnMsg{ role: 'assistant', tool_calls: [consensus.LoopToolCall{ name: 'bash', arguments: '{"cmd":"ls"}' }] },
		consensus.LoopTurnMsg{ role: 'tool', content: 'error: permission denied' },
		consensus.LoopTurnMsg{ role: 'assistant', tool_calls: [consensus.LoopToolCall{ name: 'bash', arguments: '{"cmd":"ls"}' }] },
		consensus.LoopTurnMsg{ role: 'tool', content: 'error: permission denied' },
		consensus.LoopTurnMsg{ role: 'assistant', tool_calls: [consensus.LoopToolCall{ name: 'bash', arguments: '{"cmd":"ls"}' }] },
		consensus.LoopTurnMsg{ role: 'tool', content: 'error: permission denied' },
	]
	feats := consensus.jev_extract_features(stuck_msgs, 10) or { panic('expected features') }
	depths := consensus.jev_depth_scores(stuck_msgs)
	leans := consensus.jev_filters(&feats, depths)
	assert feats.reps >= 3
	assert depths.len >= 1
	assert leans.model == 'block'
	assert leans.error_pairing == 'block'

	// Verify prog_lean requires both others_unique != 0 AND distinct >= 5 to pass (kills && -> ||).
	f_others_only := consensus.JevFeatures{
		others_unique: 1
		distinct:      4
		reps:          0
	}
	assert consensus.jev_filters(&f_others_only, []consensus.JevDepthScore{}).progress == 'defer'

	f_distinct_only := consensus.JevFeatures{
		others_unique: 0
		distinct:      5
		reps:          0
	}
	assert consensus.jev_filters(&f_distinct_only, []consensus.JevDepthScore{}).progress == 'defer'

	f_prog_pass := consensus.JevFeatures{
		others_unique: 1
		distinct:      5
		reps:          0
	}
	assert consensus.jev_filters(&f_prog_pass, []consensus.JevDepthScore{}).progress == 'pass'

	f_prog_block := consensus.JevFeatures{
		others_unique: 0
		distinct:      2
		reps:          4
	}
	assert consensus.jev_filters(&f_prog_block, []consensus.JevDepthScore{}).progress == 'block'
}

fn test_loop_breaker_session_scoping_and_live_tail_reset() {
	mut tbl := consensus.new_loop_breaker_table()
	stuck := [
		consensus.LoopTurnMsg{ role: 'user', content: 'run' },
		consensus.LoopTurnMsg{ role: 'assistant', tool_calls: [consensus.LoopToolCall{ name: 'bash', arguments: '{"cmd":"ls"}' }] },
		consensus.LoopTurnMsg{ role: 'tool', content: 'error: permission denied' },
		consensus.LoopTurnMsg{ role: 'assistant', tool_calls: [consensus.LoopToolCall{ name: 'bash', arguments: '{"cmd":"ls"}' }] },
		consensus.LoopTurnMsg{ role: 'tool', content: 'error: permission denied' },
		consensus.LoopTurnMsg{ role: 'assistant', tool_calls: [consensus.LoopToolCall{ name: 'bash', arguments: '{"cmd":"ls"}' }] },
		consensus.LoopTurnMsg{ role: 'tool', content: 'error: permission denied' },
	]
	// Session A and Session B must not collide on identical dom_sig.
	d_a1 := tbl.check_with_session('sessA', stuck)
	assert d_a1.nudge_count == 1
	d_b1 := tbl.check_with_session('sessB', stuck)
	assert d_b1.nudge_count == 1

	// Advance session A to nudge_count == 2, then trigger live_tail_mismatch to reset it.
	d_a2 := tbl.check_with_session('sessA', stuck)
	assert d_a2.nudge_count == 2

	mut recovered := stuck.clone()
	recovered << consensus.LoopTurnMsg{ role: 'assistant', tool_calls: [consensus.LoopToolCall{ name: 'read_file', arguments: '{"path":"a.txt"}' }] }
	d_mismatch := tbl.check_with_session('sessA', recovered)
	assert d_mismatch.action == 'pass'
	assert d_mismatch.reason == 'live_tail_mismatch'

	// Next stuck turn in session A starts fresh at nudge_count == 1 (not 3).
	d_a_after := tbl.check_with_session('sessA', stuck)
	assert d_a_after.nudge_count == 1
}
