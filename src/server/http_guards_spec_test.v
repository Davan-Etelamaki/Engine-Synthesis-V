module server

import cognition
import tokenizer

fn make_guard_test_tokenizer() tokenizer.BpeTokenizer {
	mut id2t := map[u32]string{}
	mut t2id := map[string]u32{}
	toks := [
		'a',
		'b',
		'c',
		'<think>',
		'</think>',
		'<tool_call>',
		'</tool_call>',
		'{"k":"v"}',
		'{"',
		'ok',
		'":',
		'1',
		'}',
	]
	mut added := map[string]u32{}
	mut added_first := map[u8][]string{}
	mut added_specs := []tokenizer.AddedTokenSpec{}
	for i, s in toks {
		id := u32(i + 1)
		id2t[id] = s
		t2id[s] = id
		if s.starts_with('<') {
			added[s] = id
			added_first[s[0]] << s
			added_specs << tokenizer.AddedTokenSpec{
				content: s
				id:      id
			}
		}
	}
	return tokenizer.BpeTokenizer{
		vocab:          t2id
		id_to_token:    id2t
		added_tokens:   added
		added_by_first: added_first
		added_specs:    added_specs
	}
}

fn test_observe_step_guards_speculative_blindspot_and_tool_call_and_think_close() {
	tok := make_guard_test_tokenizer()
	tok_opt := ?tokenizer.BpeTokenizer(tok)

	// 1. Accepted speculative draft tokens must feed loop_guard and trigger loop abort + JobCapture metadata
	mut cap := &JobCapture{}
	mut st := JobForwardState{
		capture: cap
	}
	// Repeat pattern [1, 2] across accepted drafts so loop_guard catches it inside accepted drafts
	mut aborted := false
	mut extra := []u32{}
	for _ in 0 .. 12 {
		if observe_step_guards(mut st, [u32(1), 2, 1, 2], 4, u32(1), f32(0.0), false, tok_opt,
			mut extra) {
			aborted = true
			break
		}
	}
	assert aborted
	assert st.loop_detected && cap.loop_detected
	assert cap.loop_cause.len > 0
	assert cap.first_forced_at >= 0

	// 2. Refuse loop-abort mid-<tool_call>
	mut cap_tc := &JobCapture{}
	mut st_tc := JobForwardState{
		capture: cap_tc
	}
	mut extra_tc := []u32{}
	_ = observe_step_guards(mut st_tc, []u32{}, 0, u32(6), f32(0.0), false, tok_opt, mut extra_tc) // <tool_call>
	assert st_tc.in_tool_call
	mut aborted_tc := false
	for _ in 0 .. 12 {
		if observe_step_guards(mut st_tc, [u32(1), 2, 1, 2], 4, u32(1), f32(0.0), false, tok_opt,
			mut extra_tc) {
			aborted_tc = true
			break
		}
	}
	assert !aborted_tc && !cap_tc.loop_detected

	// 3. Auto-close unbalanced <think> on loop abort
	mut cap_th := &JobCapture{}
	mut st_th := JobForwardState{
		capture: cap_th
	}
	mut extra_th := []u32{}
	_ = observe_step_guards(mut st_th, []u32{}, 0, u32(4), f32(0.0), false, tok_opt, mut extra_th) // <think>
	assert st_th.in_think
	mut aborted_th := false
	for _ in 0 .. 12 {
		if observe_step_guards(mut st_th, [u32(1), 2, 1, 2], 4, u32(1), f32(0.0), false, tok_opt,
			mut extra_th) {
			aborted_th = true
			break
		}
	}
	assert aborted_th && !st_th.in_think && extra_th.len > 0
	assert tok.decode(extra_th).contains('</think>')

	// 4. Accepted speculative draft tokens must feed ThinkingBudgetController (not just bonus token)
	mut st_tb := JobForwardState{
		has_think_ctrl: true
		think_ctrl:     cognition.new_thinking_budget_controller(100, 'low', f32(0.0), true)
	}
	mut extra_tb := []u32{}
	_ = observe_step_guards(mut st_tb, [u32(1), 2, 3], 3, u32(1), f32(0.0), false, tok_opt,
		mut extra_tb)
	assert st_tb.think_ctrl.think_tokens == 4
}

fn test_grammar_speculation_filter_and_forced_run_32() {
	vocab := ['{', '"ok"', ':', '1', '}', 'bad']
	g := cognition.parse_gbnf('root ::= "{" "\\"ok\\"" ":" "1" "}"') or {
		assert false, 'parse_gbnf failed: ${err}'
		return
	}
	st0 := g.new_state()
	trie := cognition.new_tokenizer_prefix_tree(vocab)
	forced := trie.forced_tokens_gbnf(&g, st0, 32)
	assert forced.len == 5 && forced == [0, 1, 2, 3, 4]

	kept := filter_draft_tokens_by_grammar(&g, st0, [u32(0), 1, 2, 5, 4], vocab)
	assert kept == [u32(0), 1, 2]
}
