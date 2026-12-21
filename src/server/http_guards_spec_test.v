// Scope: Streaming HTTP guard behavior under speculative decoding and grammar trigger boundaries.
// Targets: observe_step_guards blindspot checks, forced-run 32 filter, and tree-verify trigger straddling.
// Invariants: tool_call and think-close markers remain enforced across speculative token boundaries.
module server

import cognition
import model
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
		added_ac:       tokenizer.new_added_token_automaton(added)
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
	for _ in 0 .. 25 {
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
	for _ in 0 .. 25 {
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
	for _ in 0 .. 25 {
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

fn test_trigger_grammar_fsm_spec_straddle_and_tree_verify_lift() {
	tok := make_guard_test_tokenizer()
	tok_opt := ?tokenizer.BpeTokenizer(tok)
	close_think_id := tok.added_tokens['</think>']
	g := cognition.parse_gbnf('root ::= "{" "\\"ok\\"" ":" "1" "}"') or {
		assert false, 'parse_gbnf failed: ${err}'
		return
	}
	mut tfsm := cognition.new_trigger_grammar_fsm([int(close_think_id)]) or {
		assert false, 'new_trigger_grammar_fsm failed: ${err}'
		return
	}
	mut g_state := g.new_state()
	mut state_hist := []cognition.GbnfState{}
	mut pending := []u32{}
	mut utf8_buf := []u8{}

	// Before </think>, trigger grammar is not engaged so tree verify is NOT hard-disabled.
	assert !tfsm.is_engaged()
	assert model.should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 4, 4, 1, false,
		0, tfsm.is_engaged(), f32(0.0), f32(0.0), f32(1.0), f32(0.0), f32(0.0), true, true, 128,
		10, 5)

	// Speculative draft proposes [a, </think>, {"], only 1 accepted ('a'), bonus is 'b':
	// rollback must unwind </think> and {" so grammar remains unengaged with 0 grammar tokens fed.
	ok1 := advance_trigger_grammar_with_spec(mut tfsm, &g, mut g_state, mut state_hist, mut pending,
		mut utf8_buf, [u32(1), close_think_id, u32(9)], 1, u32(2), tok_opt)
	assert ok1
	assert !tfsm.is_engaged()
	assert tfsm.grammar_tokens_fed == 0

	// Now accept </think> + '{"' + 'ok' + '":' + '1' with bonus '}': grammar engages and completes.
	ok2 := advance_trigger_grammar_with_spec(mut tfsm, &g, mut g_state, mut state_hist, mut pending,
		mut utf8_buf, [close_think_id, u32(9), u32(10), u32(11), u32(12)], 5, u32(13), tok_opt)
	assert ok2
	assert tfsm.is_engaged()
	assert tfsm.grammar_tokens_fed == 5
	assert g.is_complete(g_state)

	// Once engaged, tree verify sees gbnf_engaged = true and defers to grammar-filtered decode.
	assert !model.should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 4, 4, 1, false,
		0, tfsm.is_engaged(), f32(0.0), f32(0.0), f32(1.0), f32(0.0), f32(0.0), true, false, 128,
		10, 5)
}
