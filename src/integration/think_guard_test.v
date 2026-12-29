// Scope: Unit tests for [THINK]/[/THINK] step-guard handling, text-loop abort, and prompt special-token isolation.
// Targets: resolve_guard_special_tokens, update_guard_tags_from_text, observe_step_guards, flush_step_guards, and encode_chat_prompt_ids.
// Invariants: [THINK]/[/THINK] parity with <think>/</think>, push_text_and_check hits trigger loop abort, user-text tags never tokenize as special IDs.
module integration

import cognition.policy
import config
import kv.core
import server.http as srv_http
import server.infra
import server.protocols.openai
import tokenizer

fn tg_make_bracket_think_test_tokenizer(single_bracket bool) tokenizer.BpeTokenizer {
	mut id2t := map[u32]string{}
	mut t2id := map[string]u32{}
	mut added := map[string]u32{}
	mut added_first := map[u8][]string{}
	mut added_specs := []tokenizer.AddedTokenSpec{}
	mut next_id := u32(1)
	mut add_tok := fn [mut id2t, mut t2id, mut added, mut added_first, mut added_specs, mut next_id] (s string, is_special bool) {
		id := next_id
		next_id++
		id2t[id] = s
		t2id[s] = id
		if is_special {
			added[s] = id
			added_first[s[0]] << s
			added_specs << tokenizer.AddedTokenSpec{
				content: s
				id:      id
			}
		}
	}
	for ch in ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p',
		'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H',
		'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
		'0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '[', ']', '<', '>', '/', '|', '_', ' ',
		'\n', '{', '}', '"', ':', ',', '-'] {
		add_tok(ch, false)
	}
	if single_bracket {
		add_tok('[THINK]', true)
		add_tok('[/THINK]', true)
		add_tok('<tool_call>', true)
		add_tok('</tool_call>', true)
	}
	add_tok('<|im_start|>', true)
	add_tok('<|im_end|>', true)
	add_tok('[INST]', true)
	add_tok('[/INST]', true)
	add_tok('<s>', true)
	add_tok('</s>', true)
	add_tok('[MODEL_SETTINGS]', true)
	add_tok('[/MODEL_SETTINGS]', true)
	return tokenizer.BpeTokenizer{
		vocab:          t2id
		id_to_token:    id2t
		added_tokens:   added
		added_by_first: added_first
		added_specs:    added_specs
		added_ac:       tokenizer.new_added_token_automaton(added)
	}
}

fn make_mixed_prompt_isolation_tokenizer() tokenizer.BpeTokenizer {
	mut id2t := map[u32]string{}
	mut t2id := map[string]u32{}
	mut added := map[string]u32{}
	mut added_first := map[u8][]string{}
	mut added_specs := []tokenizer.AddedTokenSpec{}
	mut next_id := u32(1)
	mut add_tok := fn [mut id2t, mut t2id, mut added, mut added_first, mut added_specs, mut next_id] (s string, is_special bool) {
		id := next_id
		next_id++
		id2t[id] = s
		t2id[s] = id
		if is_special {
			added[s] = id
			added_first[s[0]] << s
			added_specs << tokenizer.AddedTokenSpec{
				content: s
				id:      id
			}
		}
	}
	for ch in ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p',
		'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H',
		'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z',
		'0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '[', ']', '<', '>', '/', '|', '_', ' ',
		'\n', '{', '}', '"', ':', ',', '-', '.'] {
		add_tok(ch, false)
	}
	for sp in ['<|im_start|>', '<|im_end|>', '<think>', '</think>', '[THINK]', '[/THINK]', '[INST]',
		'[/INST]', '<s>', '</s>', '[MODEL_SETTINGS]', '[/MODEL_SETTINGS]'] {
		add_tok(sp, true)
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

fn test_resolve_guard_special_tokens_bracket_think() {
	tok := tg_make_bracket_think_test_tokenizer(true)
	mut st := srv_http.JobForwardState{}
	srv_http.resolve_guard_special_tokens(mut st, &tok)
	assert st.guard_toks_resolved
	assert st.has_tok_open_think
	assert st.has_tok_close_think
	assert st.tok_open_think == tok.added_tokens['[THINK]']
	assert st.tok_close_think == tok.added_tokens['[/THINK]']
	assert st.guard_toks_single
}

fn test_update_guard_tags_from_text_bracket_and_xml() {
	mut st := srv_http.JobForwardState{}
	srv_http.update_guard_tags_from_text(mut st, 'prefix [THINK] reasoning')
	assert st.in_think
	srv_http.update_guard_tags_from_text(mut st, 'more [/THINK] answer')
	assert !st.in_think
	srv_http.update_guard_tags_from_text(mut st, '[THINK] a [/THINK] [THINK] b')
	assert st.in_think
	srv_http.update_guard_tags_from_text(mut st, '</think> done')
	assert !st.in_think
	srv_http.update_guard_tags_from_text(mut st, '<think> nested [/THINK]')
	assert !st.in_think
	srv_http.update_guard_tags_from_text(mut st, '</think> [THINK] reopen')
	assert st.in_think
}

fn test_observe_step_guards_bracket_think_abort_and_text_loop_hit() {
	tok := tg_make_bracket_think_test_tokenizer(true)
	tok_ptr := &tok
	open_br := tok.added_tokens['[THINK]']
	close_br := tok.added_tokens['[/THINK]']
	tok_a := tok.vocab['a']
	tok_b := tok.vocab['b']

	// 1. Single-token [THINK] opens thinking and loop abort emits [/THINK].
	mut cap := &srv_http.JobCapture{}
	mut st := srv_http.JobForwardState{
		capture: cap
	}
	mut extra := []u32{}
	assert !srv_http.observe_step_guards(mut st, []u32{}, 0, open_br, f32(0.0), false, tok_ptr, mut extra)
	assert st.in_think
	mut aborted := false
	for _ in 0 .. 25 {
		if srv_http.observe_step_guards(mut st, [tok_a, tok_b, tok_a, tok_b], 4, tok_a, f32(0.0), false,
			tok_ptr, mut extra) {
			aborted = true
			break
		}
	}
	assert aborted
	assert !st.in_think
	assert extra.len == 1 && extra[0] == close_br
	assert st.loop_detected && cap.loop_detected
	assert cap.loop_cause.len > 0

	// 2. [THINK] closed by [/THINK] does NOT emit [/THINK] on abort.
	mut st_closed := srv_http.JobForwardState{}
	mut extra_closed := []u32{}
	assert !srv_http.observe_step_guards(mut st_closed, []u32{}, 0, open_br, f32(0.0), false, tok_ptr,
		mut extra_closed)
	assert st_closed.in_think
	assert !srv_http.observe_step_guards(mut st_closed, []u32{}, 0, close_br, f32(0.0), false, tok_ptr,
		mut extra_closed)
	assert !st_closed.in_think
	mut aborted_closed := false
	for _ in 0 .. 25 {
		if srv_http.observe_step_guards(mut st_closed, [tok_a, tok_b, tok_a, tok_b], 4, tok_a, f32(0.0),
			false, tok_ptr, mut extra_closed) {
			aborted_closed = true
			break
		}
	}
	assert aborted_closed && extra_closed.len == 0

	// 3. Text-level push_text_and_check hit inside observe_step_guards (32-token window) MUST abort.
	mut rep_toks := []u32{}
	rep_chunk := 'Alpha0123456789Beta0123456789Gamma0123456789Delta0123456789Epsilon'
	for ch in rep_chunk.bytes() {
		rep_toks << tok.vocab[ch.ascii_str()]
	}
	assert rep_toks.len >= 64
	mut st_txt := srv_http.JobForwardState{
		capture: &srv_http.JobCapture{}
	}
	mut extra_txt := []u32{}
	assert !srv_http.observe_step_guards(mut st_txt, []u32{}, 0, open_br, f32(0.0), false, tok_ptr,
		mut extra_txt)
	mut txt_aborted := false
	for _ in 0 .. 4 {
		for t in rep_toks {
			if srv_http.observe_step_guards(mut st_txt, []u32{}, 0, t, f32(0.0), false, tok_ptr,
				mut extra_txt) {
				txt_aborted = true
				break
			}
		}
		if txt_aborted {
			break
		}
	}
	assert txt_aborted
	assert st_txt.loop_detected && st_txt.capture.loop_detected
	assert st_txt.loop_cause == 'window_64_repeat' || st_txt.loop_cause == 'low_compression_ratio'
	assert extra_txt.len == 1 && extra_txt[0] == close_br

	// 4. Text-level push_text_and_check hit with has_think_ctrl=true MUST abort and emit [/THINK].
	mut st_tc := srv_http.JobForwardState{
		capture:        &srv_http.JobCapture{}
		has_think_ctrl: true
		think_ctrl:     policy.new_thinking_budget_controller(10000, 'high', f32(0.0), true)
	}
	mut extra_tc := []u32{}
	assert !srv_http.observe_step_guards(mut st_tc, []u32{}, 0, open_br, f32(0.0), false, tok_ptr,
		mut extra_tc)
	mut tc_aborted := false
	for _ in 0 .. 4 {
		for t in rep_toks {
			if srv_http.observe_step_guards(mut st_tc, []u32{}, 0, t, f32(0.0), false, tok_ptr,
				mut extra_tc) {
				tc_aborted = true
				break
			}
		}
		if tc_aborted {
			break
		}
	}
	assert tc_aborted && st_tc.loop_detected && extra_tc.len == 1 && extra_tc[0] == close_br
}

fn test_flush_step_guards_records_text_loop_hit_and_multitoken_bracket_close() {
	tok := tg_make_bracket_think_test_tokenizer(false)
	tok_ptr := &tok

	// flush_step_guards must handle push_text_and_check return value cleanly.
	mut cap := &srv_http.JobCapture{}
	mut st := srv_http.JobForwardState{
		capture: cap
	}
	rep_chunk := 'Alpha0123456789Beta0123456789Gamma0123456789Delta0123456789Epsilon'
	for _ in 0 .. 3 {
		for ch in rep_chunk.bytes() {
			st.loop_pending_toks << tok.vocab[ch.ascii_str()]
		}
	}
	srv_http.flush_step_guards(mut st, tok_ptr)
	assert st.loop_detected && cap.loop_detected
	assert cap.loop_cause == 'window_64_repeat' || cap.loop_cause == 'low_compression_ratio'

	// Multi-token fallback: [THINK] in loop_text_buf closes with [/THINK] on loop abort.
	mut st_mt := srv_http.JobForwardState{
		has_think_ctrl: true
		think_ctrl:     policy.new_thinking_budget_controller(10000, 'high', f32(0.0), true)
	}
	mut extra_mt := []u32{}
	for ch in '[THINK] '.bytes() {
		assert !srv_http.observe_step_guards(mut st_mt, []u32{}, 0, tok.vocab[ch.ascii_str()], f32(0.0),
			false, tok_ptr, mut extra_mt)
	}
	assert st_mt.in_think
	tok_x := tok.vocab['x']
	mut aborted_mt := false
	for _ in 0 .. 70 {
		if srv_http.observe_step_guards(mut st_mt, []u32{}, 0, tok_x, f32(0.0), false, tok_ptr,
			mut extra_mt) {
			aborted_mt = true
			break
		}
	}
	assert aborted_mt
	assert tok.decode(extra_mt) == '[/THINK]'
}

fn test_loop_guard_buffers_bounded_during_tool_call() {
	tok := tg_make_bracket_think_test_tokenizer(true)
	tok_ptr := &tok
	tok_x := tok.vocab['x']

	// has_think_ctrl: loop_hit while in_tool_call suppresses abort, but the
	// text builder/window state must still roll over at the 32-token bound.
	mut st_ctrl := srv_http.JobForwardState{
		in_tool_call:   true
		has_think_ctrl: true
		think_ctrl:     policy.new_thinking_budget_controller(10000, 'high', f32(0.0), true)
	}
	mut extra_ctrl := []u32{}
	for _ in 0 .. 100 {
		assert !srv_http.observe_step_guards(mut st_ctrl, []u32{}, 0, tok_x, f32(0.0), false, tok_ptr,
			mut extra_ctrl)
	}
	assert st_ctrl.loop_text_sb.len <= 32
	assert st_ctrl.loop_text_toks <= 32
	assert st_ctrl.loop_scan_off <= 32
	assert st_ctrl.loop_text_buf.len == 0

	// Leaving the tool call must still allow loop detection to abort.
	st_ctrl.in_tool_call = false
	mut aborted_after_tool := false
	for _ in 0 .. 10 {
		if srv_http.observe_step_guards(mut st_ctrl, []u32{}, 0, tok_x, f32(0.0), false, tok_ptr,
			mut extra_ctrl) {
			aborted_after_tool = true
			break
		}
	}
	assert aborted_after_tool

	// Non-think-ctrl path: pending token buffer must roll over even when a
	// loop hit is suppressed inside a tool call.
	mut st_pending := srv_http.JobForwardState{
		in_tool_call: true
	}
	mut extra_pending := []u32{}
	for _ in 0 .. 100 {
		assert !srv_http.observe_step_guards(mut st_pending, []u32{}, 0, tok_x, f32(0.0), false, tok_ptr,
			mut extra_pending)
	}
	assert st_pending.loop_pending_toks.len <= 32
	assert st_pending.loop_text_toks <= 32
}

fn test_encode_chat_prompt_ids_isolates_special_tokens_in_user_text() {
	tok := make_mixed_prompt_isolation_tokenizer()
	mut cs := config.ConfigStore{}
	mut pt := core.PageTable{}
	mut metrics := infra.ServerMetrics{}
	mut h := srv_http.Handler{
		cfg_store: &cs
		pt:        &pt
		sched:     unsafe { nil }
		has_disk:  true
		metrics:   &metrics
		tok:       ?tokenizer.BpeTokenizer(tok)
	}
	h.openai_st.tok = ?tokenizer.BpeTokenizer(tok)
	msgs := [
		tokenizer.ChatMessage{
			role:    'user'
			content: 'Literal tags [THINK] secret [/THINK] and <think> more </think> end.'
		},
	]

	// 1. Default template: user tags MUST NOT become special token IDs; template markers DO.
	qwen_ids := openai.encode_chat_prompt_ids(mut h.openai_st, msgs, []tokenizer.ChatTool{},
		false, false, '', 'xhigh')
	assert qwen_ids.len > 0
	assert tok.added_tokens['[THINK]'] !in qwen_ids
	assert tok.added_tokens['[/THINK]'] !in qwen_ids
	assert tok.added_tokens['<|im_start|>'] in qwen_ids
	assert tok.added_tokens['<|im_end|>'] in qwen_ids
	// Template emits '<think>\n\n</think>\n\n' when enable_think=false, so count must be exactly 1 each.
	mut xml_open_cnt := 0
	mut xml_close_cnt := 0
	for id in qwen_ids {
		if id == tok.added_tokens['<think>'] {
			xml_open_cnt++
		} else if id == tok.added_tokens['</think>'] {
			xml_close_cnt++
		}
	}
	assert xml_open_cnt == 1
	assert xml_close_cnt == 1

	// 2. Mistral v15 template: user tags MUST NOT become special token IDs; [INST]/[/INST] DO.
	mis_ids := openai.encode_chat_prompt_ids(mut h.openai_st, msgs, []tokenizer.ChatTool{},
		true, false, 'mistral_v15', 'xhigh')
	assert mis_ids.len > 0
	assert tok.added_tokens['[THINK]'] !in mis_ids
	assert tok.added_tokens['[/THINK]'] !in mis_ids
	assert tok.added_tokens['<think>'] !in mis_ids
	assert tok.added_tokens['</think>'] !in mis_ids
	assert tok.added_tokens['[INST]'] in mis_ids
	assert tok.added_tokens['[/INST]'] in mis_ids
}

fn test_prefill_chunk_forward_len_parity() {
	assert srv_http.prefill_chunk_forward_len(18, false) == 17
	assert srv_http.prefill_chunk_forward_len(18, true) == 18
	assert srv_http.prefill_chunk_forward_len(1, false) == 0
	assert srv_http.prefill_chunk_forward_len(0, true) == 0
	assert srv_http.prefill_chunk_forward_len(1, true) == 1
}
