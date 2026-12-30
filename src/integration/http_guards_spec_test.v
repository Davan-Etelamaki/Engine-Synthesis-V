// Scope: Streaming HTTP guard behavior under speculative decoding and grammar trigger boundaries.
// Targets: observe_step_guards blindspot checks, forced-run 32 filter, and tree-verify trigger straddling.
// Invariants: tool_call and think-close markers remain enforced across speculative token boundaries.
module integration

import model.dflash
import tokenizer
import cognition.dfa
import cognition.grammar
import cognition.policy
import server.http as srv_http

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
	tok_ptr := &tok

	// 1. Accepted speculative draft tokens must feed loop_guard and trigger loop abort + JobCapture metadata
	mut cap := &srv_http.JobCapture{}
	mut st := srv_http.JobForwardState{
		capture: cap
	}
	// Repeat pattern [1, 2] across accepted drafts so loop_guard catches it inside accepted drafts
	mut aborted := false
	mut extra := []u32{}
	for _ in 0 .. 25 {
		if srv_http.observe_step_guards(mut st, [u32(1), 2, 1, 2], 4, u32(1), f32(0.0), false, tok_ptr,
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
	mut cap_tc := &srv_http.JobCapture{}
	mut st_tc := srv_http.JobForwardState{
		capture: cap_tc
	}
	mut extra_tc := []u32{}
	_ = srv_http.observe_step_guards(mut st_tc, []u32{}, 0, u32(6), f32(0.0), false, tok_ptr, mut extra_tc) // <tool_call>
	assert st_tc.in_tool_call
	mut aborted_tc := false
	for _ in 0 .. 25 {
		if srv_http.observe_step_guards(mut st_tc, [u32(1), 2, 1, 2], 4, u32(1), f32(0.0), false, tok_ptr,
			mut extra_tc) {
			aborted_tc = true
			break
		}
	}
	assert !aborted_tc && !cap_tc.loop_detected

	// 3. Auto-close unbalanced <think> on loop abort
	mut cap_th := &srv_http.JobCapture{}
	mut st_th := srv_http.JobForwardState{
		capture: cap_th
	}
	mut extra_th := []u32{}
	_ = srv_http.observe_step_guards(mut st_th, []u32{}, 0, u32(4), f32(0.0), false, tok_ptr, mut extra_th) // <think>
	assert st_th.in_think
	mut aborted_th := false
	for _ in 0 .. 25 {
		if srv_http.observe_step_guards(mut st_th, [u32(1), 2, 1, 2], 4, u32(1), f32(0.0), false, tok_ptr,
			mut extra_th) {
			aborted_th = true
			break
		}
	}
	assert aborted_th && !st_th.in_think && extra_th.len > 0
	assert tok.decode(extra_th).contains('</think>')

	// 4. Accepted speculative draft tokens must feed ThinkingBudgetController (not just bonus token)
	mut st_tb := srv_http.JobForwardState{
		has_think_ctrl: true
		think_ctrl:     policy.new_thinking_budget_controller(100, 'low', f32(0.0), true)
	}
	mut extra_tb := []u32{}
	_ = srv_http.observe_step_guards(mut st_tb, [u32(1), 2, 3], 3, u32(1), f32(0.0), false, tok_ptr,
		mut extra_tb)
	assert st_tb.think_ctrl.think_tokens == 4
}

fn test_grammar_speculation_filter_and_forced_run_32() {
	vocab := ['{', '"ok"', ':', '1', '}', 'bad']
	g := grammar.parse_gbnf('root ::= "{" "\\"ok\\"" ":" "1" "}"') or {
		assert false, 'parse_gbnf failed: ${err}'
		return
	}
	st0 := g.new_state()
	trie := grammar.new_tokenizer_prefix_tree(vocab)
	forced := trie.forced_tokens_gbnf(&g, st0, 32)
	assert forced.len == 5 && forced == [0, 1, 2, 3, 4]

	kept := srv_http.filter_draft_tokens_by_grammar(&g, st0, [u32(0), 1, 2, 5, 4], vocab)
	assert kept == [u32(0), 1, 2]
}

fn test_trigger_grammar_fsm_spec_straddle_and_tree_verify_lift() {
	tok := make_guard_test_tokenizer()
	tok_opt := ?tokenizer.BpeTokenizer(tok)
	close_think_id := tok.added_tokens['</think>']
	g := grammar.parse_gbnf('root ::= "{" "\\"ok\\"" ":" "1" "}"') or {
		assert false, 'parse_gbnf failed: ${err}'
		return
	}
	mut tfsm := dfa.new_trigger_grammar_fsm([int(close_think_id)]) or {
		assert false, 'new_trigger_grammar_fsm failed: ${err}'
		return
	}
	mut g_state := g.new_state()
	mut state_hist := []grammar.GbnfState{}
	mut pending := []u32{}
	mut utf8_buf := []u8{}

	// Before </think>, trigger grammar is not engaged so tree verify is NOT hard-disabled.
	assert !tfsm.is_engaged()
	assert dflash.should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 4, 4, 1, false,
		0, tfsm.is_engaged(), f32(0.0), f32(0.0), f32(1.0), f32(0.0), f32(0.0), true, true, 128,
		10, 5)

	// Speculative draft proposes [a, </think>, {"], only 1 accepted ('a'), bonus is 'b':
	// rollback must unwind </think> and {" so grammar remains unengaged with 0 grammar tokens fed.
	ok1 := srv_http.advance_trigger_grammar_with_spec(mut tfsm, &g, mut g_state, mut state_hist, mut pending,
		mut utf8_buf, [u32(1), close_think_id, u32(9)], 1, u32(2), tok_opt)
	assert ok1
	assert !tfsm.is_engaged()
	assert tfsm.grammar_tokens_fed == 0

	// Now accept </think> + '{"' + 'ok' + '":' + '1' with bonus '}': grammar engages and completes.
	ok2 := srv_http.advance_trigger_grammar_with_spec(mut tfsm, &g, mut g_state, mut state_hist, mut pending,
		mut utf8_buf, [close_think_id, u32(9), u32(10), u32(11), u32(12)], 5, u32(13), tok_opt)
	assert ok2
	assert tfsm.is_engaged()
	assert tfsm.grammar_tokens_fed == 5
	assert g.is_complete(g_state)

	// Once engaged, tree verify sees gbnf_engaged = true and defers to grammar-filtered decode.
	assert !dflash.should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 4, 4, 1, false,
		0, tfsm.is_engaged(), f32(0.0), f32(0.0), f32(1.0), f32(0.0), f32(0.0), true, false, 128,
		10, 5)

	// Regression: unengaged .triggered FSM crossing </think> with accepted>0 must advance
	// exactly once via advance_trigger_grammar_with_spec (never pre-calling accept_batch).
	mut tfsm_single := dfa.new_trigger_grammar_fsm([int(close_think_id)]) or {
		assert false, 'new_trigger_grammar_fsm failed: ${err}'
		return
	}
	mut g_state_s := g.new_state()
	mut state_hist_s := []grammar.GbnfState{}
	mut pending_s := []u32{}
	mut utf8_buf_s := []u8{}
	assert tfsm_single.current_match_len() == 0 && !tfsm_single.is_engaged()
	ok_s := srv_http.advance_trigger_grammar_with_spec(mut tfsm_single, &g, mut g_state_s, mut state_hist_s,
		mut pending_s, mut utf8_buf_s, [close_think_id, u32(9)], 2, u32(10), tok_opt)
	assert ok_s
	assert tfsm_single.is_engaged()
	assert tfsm_single.accepted_tokens == 3
	assert tfsm_single.grammar_tokens_fed == 2
	// Sabotage contrast: pre-calling accept_batch on the same drafts leaves grammar un-fed and double-advances.
	mut tfsm_dup := dfa.new_trigger_grammar_fsm([int(close_think_id)]) or {
		assert false, 'new_trigger_grammar_fsm failed: ${err}'
		return
	}
	mut g_state_d := g.new_state()
	mut state_hist_d := []grammar.GbnfState{}
	mut pending_d := []u32{}
	mut utf8_buf_d := []u8{}
	assert tfsm_dup.accept_batch([int(close_think_id), 9]) == 1
	assert !srv_http.advance_trigger_grammar_with_spec(mut tfsm_dup, &g, mut g_state_d, mut state_hist_d,
		mut pending_d, mut utf8_buf_d, [close_think_id, u32(9)], 2, u32(10), tok_opt)

	// (a) first_fail_idx < accepted with rejected > 0: rolls back rejected drafts before returning false.
	mut tfsm_cf := dfa.new_trigger_grammar_fsm([int(close_think_id)]) or {
		assert false, 'new_trigger_grammar_fsm failed: ${err}'
		return
	}
	mut g_state_cf := g.new_state()
	mut state_hist_cf := []grammar.GbnfState{}
	mut pending_cf := []u32{}
	mut utf8_buf_cf := []u8{}
	assert !srv_http.advance_trigger_grammar_with_spec(mut tfsm_cf, &g, mut g_state_cf, mut state_hist_cf,
		mut pending_cf, mut utf8_buf_cf, [close_think_id, u32(1), u32(10)], 2, u32(11), tok_opt)
	assert tfsm_cf.accepted_tokens == 2
	assert tfsm_cf.grammar_tokens_fed == 1

	// (b) first_fail_idx >= accepted: rejected draft failure must NOT trip committed_failed.
	mut tfsm_rf := dfa.new_trigger_grammar_fsm([int(close_think_id)]) or {
		assert false, 'new_trigger_grammar_fsm failed: ${err}'
		return
	}
	mut g_state_rf := g.new_state()
	mut state_hist_rf := []grammar.GbnfState{}
	mut pending_rf := []u32{}
	mut utf8_buf_rf := []u8{}
	assert srv_http.advance_trigger_grammar_with_spec(mut tfsm_rf, &g, mut g_state_rf, mut state_hist_rf,
		mut pending_rf, mut utf8_buf_rf, [close_think_id, u32(9), u32(1)], 2, u32(10), tok_opt)
	assert tfsm_rf.is_engaged()
	assert tfsm_rf.accepted_tokens == 3
	assert tfsm_rf.grammar_tokens_fed == 2
}

fn make_bracket_think_test_tokenizer() tokenizer.BpeTokenizer {
	mut id2t := map[u32]string{}
	mut t2id := map[string]u32{}
	toks := ['a', 'b', '[THINK]', '[/THINK]', '<tool_call>', '</tool_call>']
	mut added := map[string]u32{}
	mut added_first := map[u8][]string{}
	mut added_specs := []tokenizer.AddedTokenSpec{}
	for i, s in toks {
		id := u32(i + 1)
		id2t[id] = s
		t2id[s] = id
		if s.starts_with('[') || s.starts_with('<') {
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

fn make_multi_tok_think_test_tokenizer() tokenizer.BpeTokenizer {
	mut id2t := map[u32]string{}
	mut t2id := map[string]u32{}
	toks := ['[', 'T', 'H', 'I', 'N', 'K', ']', '/', '<', 't', 'h', 'i', 'n', 'k', '>', 'a', 'b']
	for i, s in toks {
		id := u32(i + 1)
		id2t[id] = s
		t2id[s] = id
	}
	return tokenizer.BpeTokenizer{
		vocab:       t2id
		id_to_token: id2t
	}
}

fn test_init_guard_tokens_bracket_think_and_abort_text_index_zero() {
	// 1. Bracket [THINK]/[/THINK] fallback when <think>/</think> are not single tokens (http.v:61).
	btok := make_bracket_think_test_tokenizer()
	mut st_br := srv_http.JobForwardState{}
	srv_http.resolve_guard_special_tokens(mut st_br, &btok)
	assert st_br.has_tok_open_think
	assert st_br.tok_open_think == u32(3)
	assert st_br.has_tok_close_think
	assert st_br.tok_close_think == u32(4)

	// 2. When abort_text starts with "[THINK]" at byte offset 0 (br_pos == 0, xml_pos == -1),
	// loop-abort must NOT fall back to loop_guard.text_tail containing "<think>" (http.v:250).
	mtok := make_multi_tok_think_test_tokenizer()
	mtok_ptr := &mtok
	assert mtok.encode_readonly('[/THINK]').len > 1
	assert mtok.encode_readonly('</think>').len > 1
	mut st := srv_http.JobForwardState{
		guard_toks_resolved: true
		in_think:            true
	}
	// Pre-seed loop_guard with repeating 'a' (id 16) until saturated, then place "[THINK]"
	// at offset 0 of loop_pending_toks with loop_guard.text_tail holding "<think>stale".
	a_id := u32(16)
	for _ in 0 .. 120 {
		if st.loop_guard.push_and_check(a_id) {
			break
		}
	}
	st.loop_guard.text_tail = '<think>stale'
	st.loop_pending_toks = [u32(1), 2, 3, 4, 5, 6, 7] // "[THINK]" at offset 0 of abort_text
	st.loop_text_toks = 7
	mut extra := []u32{}
	mut aborted := false
	for _ in 0 .. 4 {
		if srv_http.observe_step_guards(mut st, [a_id, a_id, a_id, a_id], 4, a_id, f32(0.0), false, mtok_ptr,
			mut extra) {
			aborted = true
			break
		}
	}
	assert aborted
	assert !st.in_think
	assert mtok.decode(extra) == '[/THINK]'
}
