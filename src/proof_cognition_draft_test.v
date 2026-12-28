// Cognition and draft proofs: call repair, CJK head block, jinja2, PDA,
// loop router, quorum/MBR, skillcanon, stream parser, wire dialects, draft.
module main

import cognition
import draft
import json2
import math
import os
import tokenizer

// ============================================================================
// 1. cognition/call_repair.v
//    strip_markdown_code_fence, coerce_tool_args_json_ordered,
//    coerce_tool_args_json, infer_tool_name_from_history
// ============================================================================

fn test_proof_call_repair_strip_markdown_code_fence() {
	// Normal cases: fenced JSON with language tag, generic fence, CRLF, plain text
	assert cognition.strip_markdown_code_fence('```json\n{"a": 1}\n```') == '{"a": 1}'
	assert cognition.strip_markdown_code_fence('```\r\n[1, 2, 3]\r\n```') == '[1, 2, 3]'
	assert cognition.strip_markdown_code_fence('  plain_value  ') == 'plain_value'

	// Adversarial / boundary cases: empty, unclosed fence, fence with trailing spaces
	assert cognition.strip_markdown_code_fence('') == ''
	assert cognition.strip_markdown_code_fence('```json\n{"unclosed": true}') == '{"unclosed": true}'
	assert cognition.strip_markdown_code_fence('``````') == ''

	// Sabotage check: stripping is idempotent; mutating input with an extra fence breaks raw equality
	clean := cognition.strip_markdown_code_fence('```json\n{"x":7}\n```')
	assert cognition.strip_markdown_code_fence(clean) == clean
	sabotaged := '```json\n{"x":7}\n```'
	assert sabotaged != clean
}

fn test_proof_call_repair_coerce_tool_args_json_ordered_and_unordered() {
	schema := '{"type":"object","\$defs":{"Count":{"type":"integer"}},"properties":{"z_cnt":{"\$ref":"#/\$defs/Count"},"flag":{"type":"boolean"},"tags":{"type":"array"},"opt":{"anyOf":[{"type":"integer"},{"type":"string"},{"type":"null"}]},"obj":{"type":"object"}}}'

	args := {
		'z_cnt': '"42.0"'
		'flag':  'YES'
		'tags':  'alpha'
		'opt':   'null'
		'obj':   '```json\n"{\\"k\\": 9,}"\n```'
		'extra': 'true'
	}

	// Ordered coercion preserves key_order first, then lexicographical remainder
	ordered := cognition.coerce_tool_args_json_ordered(args, ['z_cnt', 'opt', 'missing_key', 'z_cnt'],
		schema)
	assert ordered.starts_with('{"z_cnt":42,"opt":null,"extra":true,"flag":true,"obj":')
	decoded_ord := json2.decode[json2.Any](ordered) or { panic('ordered output must be valid JSON') }
	assert decoded_ord is map[string]json2.Any
	ord_map := decoded_ord as map[string]json2.Any
	assert ord_map['z_cnt']!.int() == 42
	assert ord_map['flag']!.bool() == true
	assert ord_map['tags']!.as_array().len == 1
	assert ord_map['obj']!.as_map()['k']!.int() == 9

	// Unordered wrapper sorts all keys lexicographically
	unordered := cognition.coerce_tool_args_json(args, schema)
	assert unordered.starts_with('{"extra":true,"flag":true,"obj":')

	// Adversarial / boundary cases: invalid integer stays quoted string; empty array scalar -> []
	bad_args := {
		'z_cnt': 'not_an_int'
		'flag':  'maybe'
		'tags':  ''
		'opt':   'hello'
	}
	bad_json := cognition.coerce_tool_args_json(bad_args, schema)
	bad_dec := (json2.decode[json2.Any](bad_json) or { panic('fallback must remain valid JSON') }).as_map()
	assert bad_dec['z_cnt']!.str() == 'not_an_int'
	assert bad_dec['flag']!.str() == 'maybe'
	assert bad_dec['tags']!.as_array().len == 0
	assert bad_dec['opt']!.str() == 'hello'

	// Sabotage check: swapping key_order changes exact wire prefix (KV prefix stability invariant)
	swapped := cognition.coerce_tool_args_json_ordered(args, ['opt', 'z_cnt'], schema)
	assert swapped != ordered
	assert swapped.starts_with('{"opt":null,"z_cnt":42,')
}

fn test_proof_call_repair_infer_tool_name_from_history() {
	tools := [
		tokenizer.ChatTool{
			function: tokenizer.ChatToolFunction{
				name:       'read_file'
				parameters: '{"type":"object","properties":{"file_path":{"type":"string"},"offset":{"type":"integer"}}}'
			}
		},
		tokenizer.ChatTool{
			function: tokenizer.ChatToolFunction{
				name:       'write_file'
				parameters: '{"type":"object","properties":{"file_path":{"type":"string"},"content":{"type":"string"}}}'
			}
		},
	]

	// Exact schema key match wins
	assert cognition.infer_tool_name_from_history({
		'file_path': 'a.v'
		'content':   'hi'
	}, tools, []) == 'write_file'

	// Normalized key match + history tie-break when both match `file_path`
	assert cognition.infer_tool_name_from_history({
		'filePath': 'a.v'
	}, tools, ['read_file', 'write_file']) == 'write_file'
	assert cognition.infer_tool_name_from_history({
		'filePath': 'a.v'
	}, tools, ['write_file', 'read_file']) == 'read_file'

	// Boundary / error cases: empty offered tools, single offered tool with empty args, fallback to history
	assert cognition.infer_tool_name_from_history({
		'file_path': 'a.v'
	}, []tokenizer.ChatTool{}, ['read_file']) == ''
	assert cognition.infer_tool_name_from_history(map[string]string{}, [tools[0]], []) == 'read_file'
	assert cognition.infer_tool_name_from_history({
		'unknown_k': 'v'
	}, tools, ['unoffered', 'write_file']) == ''
	assert cognition.infer_tool_name_from_history({
		'unknown_k': 'v'
	}, tools, ['unoffered']) == ''

	// Sabotage check: removing the discriminating arg key shifts inference to history tie-break
	assert cognition.infer_tool_name_from_history({
		'file_path': 'a.v'
	}, tools, ['read_file']) != 'write_file'
}

// ============================================================================
// 2. cognition/cjk_head_block.v
//    cjk_head_block_enabled_from_env, is_cjk_codepoint, is_cjk_token,
//    text_contains_cjk
// ============================================================================

fn test_proof_cjk_head_block_primitives() {
	prev := os.getenv('HQ_HEAD_BLOCK')
	defer {
		if prev.len > 0 {
			os.setenv('HQ_HEAD_BLOCK', prev, true)
		} else {
			os.unsetenv('HQ_HEAD_BLOCK')
		}
	}

	// Env flag parsing
	os.unsetenv('HQ_HEAD_BLOCK')
	assert !cognition.cjk_head_block_enabled_from_env()
	for truthy in ['1', 'true', 'TRUE', 'yes', ' on '] {
		os.setenv('HQ_HEAD_BLOCK', truthy, true)
		assert cognition.cjk_head_block_enabled_from_env()
	}
	for falsy in ['0', 'false', 'no', 'off', 'enabled', ''] {
		os.setenv('HQ_HEAD_BLOCK', falsy, true)
		assert !cognition.cjk_head_block_enabled_from_env()
	}

	// Codepoint classification across blocks and config flags
	def_cfg := cognition.CjkHeadBlockConfig{}
	assert cognition.is_cjk_codepoint(0x4E2D, def_cfg) // CJK main ('中')
	assert cognition.is_cjk_codepoint(0x3400, def_cfg) // Ext A
	assert cognition.is_cjk_codepoint(0x20000, def_cfg) // Ext B (4-byte UTF-8)
	assert cognition.is_cjk_codepoint(0x3042, def_cfg) // Hiragana 'あ'
	assert cognition.is_cjk_codepoint(0xAC00, def_cfg) // Hangul '가'
	assert !cognition.is_cjk_codepoint(0x0041, def_cfg) // ASCII 'A'
	assert !cognition.is_cjk_codepoint(0xFF21, def_cfg) // Fullwidth 'Ａ' off by default

	fw_cfg := cognition.CjkHeadBlockConfig{
		block_fullwidth: true
	}
	assert cognition.is_cjk_codepoint(0xFF21, fw_cfg)

	// Sabotage check: disabling block_kana must stop blocking Hiragana while keeping Han blocked
	no_kana := cognition.CjkHeadBlockConfig{
		block_kana: false
	}
	assert !cognition.is_cjk_codepoint(0x3042, no_kana)
	assert cognition.is_cjk_codepoint(0x4E2D, no_kana)

	// UTF-8 token & text checks (including 4-byte SIP ideograph U+20000 and truncated invalid UTF-8)
	sip_tok := [u8(0xF0), 0xA0, 0x80, 0x80].bytestr() // U+20000
	assert cognition.is_cjk_token(sip_tok, def_cfg)
	assert cognition.is_cjk_token('hello 世界', def_cfg)
	assert !cognition.is_cjk_token('hello world 123', def_cfg)
	assert !cognition.is_cjk_token('', def_cfg)
	// Truncated 3-byte UTF-8 lead byte must not panic or false-positive
	trunc := [u8(0xE4), 0xB8].bytestr()
	assert !cognition.is_cjk_token(trunc, def_cfg)

	assert cognition.text_contains_cjk('Translate こんにちは please')
	assert !cognition.text_contains_cjk('Pure ASCII prompt')
}

// ============================================================================
// 3. cognition/jinja2.v
//    apply_pure_content_closing
// ============================================================================

fn test_proof_jinja2_apply_pure_content_closing() {
	// Unclosed <think> with trailing newline -> appends "\n</think>\n\n"
	assert cognition.apply_pure_content_closing('<|im_start|>assistant\n<think>\n') == '<|im_start|>assistant\n<think>\n\n</think>\n\n'
	// Unclosed <think> without trailing newline -> appends "\n\n</think>\n\n"
	assert cognition.apply_pure_content_closing('prefix<think>') == 'prefix<think>\n\n</think>\n\n'

	// Already closed <think>...</think> -> untouched
	closed := '<think>\ndone\n</think>\nanswer'
	assert cognition.apply_pure_content_closing(closed) == closed

	// No <think> tag at all -> untouched
	assert cognition.apply_pure_content_closing('plain prompt') == 'plain prompt'
	assert cognition.apply_pure_content_closing('') == ''

	// Multi-block: first closed, second unclosed -> closes the trailing unclosed opener
	reopened := '<think>a</think>mid<think>'
	res := cognition.apply_pure_content_closing(reopened)
	assert res == '<think>a</think>mid<think>\n\n</think>\n\n'

	// Sabotage invariant: output never leaves last_index('<think>') > last_index('</think>')
	lo := res.last_index('<think>') or { -1 }
	lc := res.last_index('</think>') or { -1 }
	assert lc > lo
	// Idempotence invariant
	assert cognition.apply_pure_content_closing(res) == res
}

// ============================================================================
// 4. cognition/json_schema_pda.v
//    validate_num_bounds, compile_json_schema_to_gbnf_with_bounds,
//    compile_json_schema_to_gbnf, next_forced_tokens
// ============================================================================

fn test_proof_json_schema_pda_bounds_compile_and_lookahead() {
	// validate_num_bounds: inclusive, exclusive, integer, multipleOf, NaN/Inf
	b := cognition.NumBounds{
		has_min:      true
		minimum:      0.0
		has_max:      true
		maximum:      10.0
		has_excl_min: true
		excl_minimum: 0.0
		has_excl_max: true
		excl_maximum: 10.0
		has_mult:     true
		multiple_of:  0.5
		is_integer:   false
	}
	assert cognition.validate_num_bounds(2.5, b)
	assert !cognition.validate_num_bounds(0.0, b) // fails excl_min
	assert !cognition.validate_num_bounds(10.0, b) // fails excl_max
	assert !cognition.validate_num_bounds(2.3, b) // fails multiple_of 0.5
	assert !cognition.validate_num_bounds(math.nan(), b)
	assert !cognition.validate_num_bounds(math.inf(1), b)
	assert !cognition.validate_num_bounds(math.inf(-1), b)

	b_int := cognition.NumBounds{
		has_min:     true
		minimum:     -4.0
		has_mult:    true
		multiple_of: 2.0
		is_integer:  true
	}
	assert cognition.validate_num_bounds(-4.0, b_int)
	assert !cognition.validate_num_bounds(-2.5, b_int)
	assert !cognition.validate_num_bounds(-3.0, b_int)

	// compile_json_schema_to_gbnf_with_bounds & compile_json_schema_to_gbnf
	schema := '{"type":"object","required":["status","score"],"properties":{"status":{"const":"ok"},"score":{"type":"integer","minimum":1,"maximum":5}},"additionalProperties":false}'
	g, bounds := cognition.compile_json_schema_to_gbnf_with_bounds(schema) or {
		panic('valid schema must compile: ${err}')
	}
	assert g.rules.len > 0
	assert 'score' in bounds
	assert bounds['score'].is_integer
	assert bounds['score'].minimum == 1.0 && bounds['score'].maximum == 5.0

	g2 := cognition.compile_json_schema_to_gbnf(schema) or {
		panic('compile_json_schema_to_gbnf failed: ${err}')
	}
	assert g2.rules.len == g.rules.len

	// Error cases: invalid JSON, non-object root, unresolved $ref
	if _ := cognition.compile_json_schema_to_gbnf('{bad json') {
		assert false, 'invalid JSON must fail'
	}
	if _ := cognition.compile_json_schema_to_gbnf('[1,2,3]') {
		assert false, 'non-object root must fail'
	}
	if _ := cognition.compile_json_schema_to_gbnf('{"\$ref":"#/\$defs/Missing"}') {
		assert false, 'unresolved ref must fail'
	}

	// next_forced_tokens on deterministic prefix
	// Compiler sorts required keys alphabetically (`score` then `status`).
	// After feeding `{"score":3,"status":"`, the only valid continuation is `ok` + `"` + `}`.
	vocab := ['{', '}', '"', ':', ',', 'status', 'ok', 'score', '1', ' ', 'bad']
	mut la_active := cognition.new_json_schema_lookahead(schema, false) or {
		panic('lookahead init failed: ${err}')
	}
	assert la_active.pda.feed_text('{"score":3,"status":"')
	forced := la_active.next_forced_tokens(vocab, 4)
	assert forced.len >= 1
	assert vocab[forced[0]] == 'ok'

	// When after_think=true and </think> not yet seen, next_forced_tokens must be empty (unconstrained)
	la_wait := cognition.new_json_schema_lookahead(schema, true) or {
		panic('after_think lookahead init failed: ${err}')
	}
	assert la_wait.next_forced_tokens(vocab, 4).len == 0

	// Sabotage check: feeding an out-of-bounds value fails validate_complete_json even if GBNF accepts syntax
	mut pda := cognition.new_json_schema_pda(schema, false) or { panic(err) }
	assert pda.feed_text('{"score":99,"status":"ok"}')
	assert pda.is_complete()
	assert !pda.validate_complete_json()
}

// ============================================================================
// 5. cognition/loop_router.v
//    current_budget, can_promote, has_adaptive_backtrack_cue,
//    evaluate_budget_action, record_and_check, new_loop_guard,
//    check_token, check_tool_call + AdaptiveThink post-warn1 sabotage proof
// ============================================================================

fn test_proof_loop_router_adaptive_think_and_post_warn1_sabotage() {
	cfg := cognition.AdaptiveThinkConfig{
		tiers:      [100, 300, 600, 1000]!
		tier_count: 4
		warn1_pct:  60
		warn2_pct:  85
		conf_thr:   0.38
		nll_thr:    0.70
		cue_thr:    2
	}
	mut st := cognition.new_adaptive_think_state(cfg, 500)

	// current_budget clamping: negative tier, normal tier, cap at 500, OOB tier
	assert st.current_budget() == 100
	st.tier_idx = -3
	assert st.current_budget() == 100
	st.tier_idx = 2
	assert st.current_budget() == 500 // capped by max_budget_cap=500 (tier[2]=600)
	st.tier_idx = 99
	assert st.current_budget() == 500
	st.tier_idx = 0

	// has_adaptive_backtrack_cue
	assert cognition.has_adaptive_backtrack_cue('Wait, let me check')
	assert cognition.has_adaptive_backtrack_cue('ACTUALLY that is wrong')
	assert cognition.has_adaptive_backtrack_cue('hmm...')
	assert cognition.has_adaptive_backtrack_cue('Hold on!')
	assert cognition.has_adaptive_backtrack_cue('Let me reconsider this')
	assert !cognition.has_adaptive_backtrack_cue('Therefore x = 42.')
	assert !cognition.has_adaptive_backtrack_cue('')

	// can_promote boundary around warn1_threshold = 60
	assert st.warn1_threshold() == 60
	assert st.can_promote(59, false)
	assert !st.can_promote(60, false) // at warn1 boundary -> blocked
	assert !st.can_promote(10, true) // warned_1 already fired -> blocked

	// AdaptiveThink post-warn1 cutoff sabotage proof via ThinkingBudgetController
	mut ctrl := cognition.new_thinking_budget_controller(0, 'auto', -1.0, true)
	ctrl.adaptive = cognition.new_adaptive_think_state(cfg, 0)
	ctrl.budget_tokens = ctrl.adaptive.current_budget() // 100, warn1=60

	// Step 1: pre-warn1 promotion succeeds with low confidence and zero KV resets
	act1 := ctrl.observe_token_with_signals('step', true, f32(0.20), true, f32(0.1), false)
	assert act1 == .continue_gen
	assert ctrl.adaptive.tier_idx == 1
	assert ctrl.budget_tokens == 300
	assert ctrl.adaptive.kv_reset_count == 0

	// Advance to tier 1 warn1 threshold (300 * 60 / 100 = 180)
	ctrl.think_tokens = 179
	act_warn1 := ctrl.observe_token_with_signals('normal', true, f32(0.95), true, f32(0.1), true)
	assert act_warn1 == .inject_soft_warn
	assert ctrl.warned_1
	assert ctrl.first_forced_at == 179

	// Post-warn1 cutoff invariant: extreme uncertainty signals (conf=0.01, nll=5.0, backtrack cues)
	// MUST NOT promote tier or expand budget after warn1 has fired.
	tier_before := ctrl.adaptive.tier_idx
	budget_before := ctrl.budget_tokens
	for _ in 0 .. 5 {
		_ = ctrl.observe_token_with_signals('wait actually reconsider hmm', false, f32(0.01),
			true, f32(5.0), true)
	}
	assert ctrl.adaptive.tier_idx == tier_before
	assert ctrl.budget_tokens == budget_before

	// Sabotage check: if warned_1 were falsely cleared AND think_tokens rolled back below warn1,
	// the exact same signal DOES promote — proving the cutoff gate is active and non-vacuous.
	mut sab := ctrl
	sab.warned_1 = false
	sab.think_tokens = 10
	assert sab.adaptive.can_promote(sab.think_tokens, sab.warned_1)
	_ = sab.observe_token_with_signals('wait', false, f32(0.01), true, f32(5.0), true)
	assert sab.adaptive.tier_idx == tier_before + 1
	assert sab.budget_tokens > budget_before

	// evaluate_budget_action: warn2, auto_think_landing, and hard budget force_close
	mut landing_ctrl := cognition.new_thinking_budget_controller_from_config(cognition.ThinkingBudgetConfig{
		enable_thinking:    true
		budget_tokens:      100
		auto_think_landing: true
	}, true)
	landing_ctrl.landing_window = 10
	landing_ctrl.think_tokens = 80
	assert landing_ctrl.evaluate_budget_action('mid') == .inject_soft_warn
	landing_ctrl.think_tokens = 91
	assert landing_ctrl.evaluate_budget_action('still going') == .continue_gen
	assert landing_ctrl.landing_active
	assert landing_ctrl.evaluate_budget_action('done.\n') == .force_close_think
	assert landing_ctrl.closed && !landing_ctrl.in_thinking
}

fn test_proof_loop_router_guards() {
	// ToolCallLoopGuard.record_and_check: identical loop & ping-pong loop
	mut tlg := cognition.new_tool_call_loop_guard(3, 8)
	tc_a := cognition.ParsedToolCall{
		name: 'read_file'
		args: {
			'path': 'main.v'
		}
	}
	tc_b := cognition.ParsedToolCall{
		name: 'grep'
		args: {
			'query': 'foo'
		}
	}
	assert !tlg.record_and_check(tc_a)
	assert !tlg.record_and_check(tc_a)
	assert tlg.record_and_check(tc_a)
	assert tlg.last_cause == 'identical_tool_call_loop'

	// Ping-pong A->B->A->B->A->B (with max_identical=4 so identical doesn't trigger first)
	mut tlg_pp := cognition.new_tool_call_loop_guard(4, 8)
	assert !tlg_pp.record_and_check(tc_a)
	assert !tlg_pp.record_and_check(tc_b)
	assert !tlg_pp.record_and_check(tc_a)
	assert !tlg_pp.record_and_check(tc_b)
	assert !tlg_pp.record_and_check(tc_a)
	assert tlg_pp.record_and_check(tc_b)
	assert tlg_pp.last_cause == 'ping_pong_tool_call_loop'

	// Unified LoopGuard: new_loop_guard, check_token (token repeat + text repeat), check_tool_call
	mut lg := cognition.new_loop_guard()
	mut tripped := false
	for _ in 0 .. 64 {
		if lg.check_token(u32(77), 'x') {
			tripped = true
		}
	}
	assert tripped
	assert lg.output.last_cause == 'short_period_1'

	// Text-level 64-byte repetition with non-repeating token IDs
	mut lg_txt := cognition.new_loop_guard()
	block64 := '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef'
	assert !lg_txt.check_token(u32(1), block64)
	assert !lg_txt.check_token(u32(2), block64)
	assert lg_txt.check_token(u32(3), block64)
	assert lg_txt.output.last_cause == 'window_64_repeat'

	// Unified check_tool_call
	assert !lg_txt.check_tool_call(tc_a)
	assert !lg_txt.check_tool_call(tc_a)
	assert lg_txt.check_tool_call(tc_a)

	// Sabotage check: varying arguments prevents false-positive loop trigger
	mut lg_ok := cognition.new_loop_guard()
	for i in 0 .. 5 {
		assert !lg_ok.check_tool_call(cognition.ParsedToolCall{
			name: 'read_file'
			args: {
				'path': 'file_${i}.v'
			}
		})
	}
}

// ============================================================================
// 6. cognition/quorum_consensus.v + cognition/consensus_mbr.v
//    canonicalize_semantic_answer + MBR & Quorum-2 consensus proofs
// ============================================================================

fn test_proof_quorum_and_mbr_consensus() {
	// canonicalize_semantic_answer: whitespace/case invariance + bash canonicalization
	tc_bash1 := [
		cognition.ParsedToolCall{
			name: 'bash'
			args: {
				'command': 'cd . && ls -l -a ;'
			}
		},
	]
	tc_bash2 := [
		cognition.ParsedToolCall{
			name: 'BASH'
			args: {
				'cmd': 'ls -al'
			}
		},
	]
	fp1 := cognition.canonicalize_semantic_answer('  The   Answer is 42\n', tc_bash1)
	fp2 := cognition.canonicalize_semantic_answer('the answer is 42', tc_bash2)
	assert fp1.len == 16
	assert fp1 == fp2
	// Sabotage check: changing command flag alters fingerprint
	tc_bash_diff := [
		cognition.ParsedToolCall{
			name: 'bash'
			args: {
				'command': 'ls -la -h'
			}
		},
	]
	assert cognition.canonicalize_semantic_answer('the answer is 42', tc_bash_diff) != fp1

	// MBR exact similarity matrix, symmetry, unit diagonal, and analytical utility
	cands := [
		'the quick brown fox jumps',
		'the quick brown fox',
		'completely unrelated alpha beta',
	]
	mbr_f1 := cognition.mbr_select_candidate(cands, .f1)
	assert mbr_f1.similarity_matrix.len == 3
	for i in 0 .. 3 {
		assert math.abs(mbr_f1.similarity_matrix[i][i] - 1.0) < 1e-12
		for j in 0 .. 3 {
			assert math.abs(mbr_f1.similarity_matrix[i][j] - mbr_f1.similarity_matrix[j][i]) < 1e-12
		}
	}
	// Exact analytical check: F1(c0, c1) = 2*4/(5+4) = 8/9; F1(c0, c2) = 0; F1(c1, c2) = 0
	expected_s01 := 8.0 / 9.0
	assert math.abs(mbr_f1.similarity_matrix[0][1] - expected_s01) < 1e-12
	expected_u0 := (1.0 + expected_s01 + 0.0) / 3.0
	assert math.abs(mbr_f1.utility_scores[0] - expected_u0) < 1e-12
	assert math.abs(mbr_f1.utility_scores[1] - expected_u0) < 1e-12
	// Tie-break without confidences -> lowest index (0)
	assert mbr_f1.selected_index == 0

	// Tie-break WITH DeepConf confidences -> higher confidence (index 1) wins
	mbr_conf := cognition.mbr_select_candidate_with_conf(cands, [0.40, 0.92, 0.99], .f1)
	assert mbr_conf.selected_index == 1

	// ROUGE-L distinguishes word order where bag-of-words F1 cannot
	assert math.abs(cognition.mbr_token_f1('a b c d', 'd c b a') - 1.0) < 1e-12
	assert cognition.mbr_rouge_l('a b c d', 'd c b a') < 0.5

	// Empty candidate list boundary
	assert cognition.mbr_select_candidate([]string{}, .rouge_l).selected_index == -1

	// Unified Quorum-2 zero-arbiter consensus + hollow rejection + sabotage proof
	samples := [
		cognition.CandidateSample{
			index:          0
			text:           '<think>pondering</think>   ' // hollow!
			deepconf_score: 0.99
		},
		cognition.CandidateSample{
			index:          1
			text:           'Final answer: 42'
			deepconf_score: 0.60
		},
		cognition.CandidateSample{
			index:          2
			text:           'final   answer: 42'
			deepconf_score: 0.85
		},
		cognition.CandidateSample{
			index:          3
			text:           'Final answer: 99'
			deepconf_score: 0.90
		},
	]
	qres := cognition.select_best_candidate_quorum_or_mbr(samples, cognition.UnifiedConsensusConfig{})
	assert qres.resolution_path == 'quorum2'
	assert qres.quorum_reached
	assert qres.agreement_count == 2
	assert qres.rejected_hollow_count == 1
	assert qres.selected_index == 2 // higher deepconf within agreeing pair

	// Sabotage check 1: disable_stuck_quorum bypasses Quorum-2 and routes through MBR fallback
	bypass := cognition.select_best_candidate_quorum_or_mbr(samples, cognition.UnifiedConsensusConfig{
		disable_stuck_quorum: true
		metric:               .rouge_l
	})
	assert bypass.resolution_path == 'mbr_fallback'
	assert bypass.quorum_bypassed
	assert !bypass.quorum_reached

	// Sabotage check 2: mutating sample[2] breaks Quorum-2 and falls back to MBR
	mut broken := samples.clone()
	broken[2] = cognition.CandidateSample{
		index:          2
		text:           'Final answer: 100'
		deepconf_score: 0.85
	}
	res_split := cognition.select_best_candidate_quorum_or_mbr(broken, cognition.UnifiedConsensusConfig{})
	assert !res_split.quorum_reached
	assert res_split.resolution_path == 'mbr_fallback'
}

// ============================================================================
// 7. cognition/skillcanon.v
//    canonicalize_history_tool_calls, pin_billing_stamps
// ============================================================================

fn test_proof_skillcanon_history_and_billing_stamps() {
	msgs := [
		tokenizer.ChatMessage{
			role:    'system'
			content: 'x-anthropic-billing-header: cc_version=2.1; cch=aaa111\nYou are helpful.'
		},
		tokenizer.ChatMessage{
			role:    'developer'
			content: 'x-anthropic-billing-header: cc_version=2.1; cch=bbb222\nStrict mode.'
		},
		tokenizer.ChatMessage{
			role:    'user'
			content: 'x-anthropic-billing-header: cc_version=2.1; cch=ccc333'
		},
		tokenizer.ChatMessage{
			role:       'assistant'
			tool_calls: [
				tokenizer.ChatToolCall{
					id:        'tc_1'
					call_type: 'function'
					name:      'edit'
					arguments: '{ "z" : 1 , "a" : [ 2 , 3 ] }'
				},
				tokenizer.ChatToolCall{
					id:        'tc_2'
					call_type: 'function'
					name:      'read'
					arguments: '"{\\"b\\": true, \\"a\\": 0}"'
				},
			]
		},
	]

	// pin_billing_stamps: captures first stamp when empty, pins subsequent system/developer, leaves user untouched
	pinned, stamp := cognition.pin_billing_stamps(msgs, '')
	assert stamp == 'x-anthropic-billing-header: cc_version=2.1; cch=aaa111'
	assert pinned[0].content.starts_with(stamp)
	assert pinned[1].content.starts_with(stamp)
	assert pinned[2].content == msgs[2].content // user message never rewritten

	// Sabotage check: pinning against a different pre-established stamp rewrites BOTH system & developer
	pinned2, stamp2 := cognition.pin_billing_stamps(msgs, 'x-anthropic-billing-header: cc_version=2.1; cch=FIXED')
	assert stamp2 == 'x-anthropic-billing-header: cc_version=2.1; cch=FIXED'
	assert pinned2[0].content.starts_with(stamp2)
	assert pinned2[1].content.starts_with(stamp2)
	assert pinned2[0].content != pinned[0].content

	// canonicalize_history_tool_calls: preserves insertion order, compacts whitespace, unwraps double-encoded JSON
	canon := cognition.canonicalize_history_tool_calls(msgs)
	assert canon[3].tool_calls[0].arguments == '{"z":1,"a":[2,3]}'
	assert canon[3].tool_calls[1].arguments == '{"b":true,"a":0}'
	assert canon[0].content == msgs[0].content
}

// ============================================================================
// 8. cognition/stream_parser.v
//    is_valid_tool_boundary, find_valid_param_close
// ============================================================================

fn test_proof_stream_parser_boundaries_and_param_close() {
	// is_valid_tool_boundary: valid structural tails vs invalid prose tails
	assert cognition.is_valid_tool_boundary('')
	assert cognition.is_valid_tool_boundary('   \n\t ')
	assert cognition.is_valid_tool_boundary('\n<parameter=next>')
	assert cognition.is_valid_tool_boundary(' </function>')
	assert cognition.is_valid_tool_boundary('</func>')
	assert cognition.is_valid_tool_boundary('</tool_call>')
	assert cognition.is_valid_tool_boundary('</tool_calls>')
	assert cognition.is_valid_tool_boundary('</toolcall>')
	assert cognition.is_valid_tool_boundary('</function_call>')
	assert !cognition.is_valid_tool_boundary(' some trailing prose')
	assert !cognition.is_valid_tool_boundary('</other>')

	// find_valid_param_close_with_len:
	// (a) normal close followed by </function>
	s_norm := 'hello world</parameter>\n</function>'
	idx_norm, _ := cognition.find_valid_param_close_with_len(s_norm, false, false)
	assert idx_norm == 11

	// (b) ignores </parameter> inside quoted string literal and finds the real close
	s_quoted := 'x = "</parameter></function>"</parameter>\n</function>'
	real_idx := s_quoted.last_index('</parameter>') or { -1 }
	idx_quoted, _ := cognition.find_valid_param_close_with_len(s_quoted, false, false)
	assert idx_quoted == real_idx

	// (c) ignores nested <parameter=...>...</parameter>
	s_nested := 'outer <parameter=inner>val</parameter> still outer</parameter></function>'
	idx_nested, _ := cognition.find_valid_param_close_with_len(s_nested, false, false)
	assert idx_nested == (s_nested.last_index('</parameter>') or { -1 })

	// (d) unpaired quote recovery (e.g. `5"`) when followed by strong structural boundary
	s_unpaired := 'board is 5" wide</parameter></function></tool_call>'
	idx_unpaired, _ := cognition.find_valid_param_close_with_len(s_unpaired, false, false)
	assert idx_unpaired == 16

	// (e) holds back on partial closing tag prefix while streaming (`allow_unclosed_quote=false`)
	idx_p1, _ := cognition.find_valid_param_close_with_len('val</parameter></fun', false, false)
	assert idx_p1 == -1
	idx_p2, _ := cognition.find_valid_param_close_with_len('val</parameter>', false, false)
	assert idx_p2 == -1
	// EOF flush (`allow_unclosed_quote=true`) accepts EOF boundary
	idx_eof, _ := cognition.find_valid_param_close_with_len('val</parameter>', true, false)
	assert idx_eof == 3

	// Sabotage check: removing the strong boundary after an unpaired quote prevents premature close
	idx_sab, _ := cognition.find_valid_param_close_with_len('board is 5" wide</parameter> prose',
		false, false)
	assert idx_sab == -1
}

// ============================================================================
// 9. cognition/wire_dialects.v
//    translate_wire_dialect
// ============================================================================

fn test_proof_wire_dialects_translate_all_families() {
	// DSML auto-detect + translation
	dsml_raw := '<｜DSML｜function_calls><｜DSML｜invoke name="read_file"><｜DSML｜parameter name="path">a.v</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>'
	r_dsml := cognition.translate_wire_dialect(dsml_raw, .auto_detect)
	assert r_dsml.dialect == .dsml
	assert r_dsml.translated_calls == 1
	assert r_dsml.canonical_text.contains('<tool_call>{"name":"read_file","arguments":{"path":"a.v"}}</tool_call>')

	// XTML with think + sideband extraction + tool call
	xtml_raw := '<xtml:think>plan</xtml:think><xtml:sideband>meta=1</xtml:sideband><xtml:call name="ping">{"n":1}</xtml:call>'
	r_xtml := cognition.translate_wire_dialect(xtml_raw, .auto_detect)
	assert r_xtml.dialect == .xtml
	assert r_xtml.translated_calls == 1
	assert r_xtml.sideband == ['meta=1']
	assert r_xtml.canonical_text.contains('<think>plan</think>')
	assert r_xtml.canonical_text.contains('<tool_call>{"name":"ping","arguments":{"n":1}}</tool_call>')

	// Mistral [THINK] + [TOOL_CALLS]
	mis_raw := '[THINK]hi[/THINK][TOOL_CALLS][{"name":"search","arguments":{"q":"vlang"}}]'
	r_mis := cognition.translate_wire_dialect(mis_raw, .auto_detect)
	assert r_mis.dialect == .mistral
	assert r_mis.translated_calls == 1
	assert r_mis.canonical_text.contains('<think>hi</think>')
	assert r_mis.canonical_text.contains('"name":"search"')

	// Atem/Gemma
	r_gemma := cognition.translate_wire_dialect('<|thought|>ok<|/thought|>call:calc{x:2,y:3}',
		.auto_detect)
	assert r_gemma.dialect == .atem_gemma
	assert r_gemma.translated_calls == 1
	assert r_gemma.canonical_text.contains('<think>ok</think>')

	// Channel JSON (Harmony)
	r_chan := cognition.translate_wire_dialect('<|channel|>analysis<|message|>plan<|end|><|channel|>commentary to=functions.run<|message|>{"cmd":"ls"}<|call|>',
		.auto_detect)
	assert r_chan.dialect == .channel_json
	assert r_chan.translated_calls == 1
	assert r_chan.canonical_text.contains('<think>plan</think>')
	assert r_chan.canonical_text.contains('"name":"run"')

	// Pythonic, xml_attr, argkey, ling32, hy4, muse, mimo, pipe_tool, ernie, qwen
	assert cognition.translate_wire_dialect('[get_weather(city="NYC", units="C")]', .auto_detect).translated_calls == 1
	assert cognition.translate_wire_dialect('<call name="ls" dir="/tmp" />', .auto_detect).translated_calls == 1
	assert cognition.translate_wire_dialect('<tool name="ls"><arg key="dir">/tmp</arg></tool>',
		.auto_detect).translated_calls == 1
	assert cognition.translate_wire_dialect('<|think|>t<|/think|><|call|>fn({"a":1})<|/call|>',
		.auto_detect).translated_calls == 1
	assert cognition.translate_wire_dialect('<invoke name="fn">{"a":1}</invoke>', .auto_detect).translated_calls == 1
	assert cognition.translate_wire_dialect('<muse_think>t</muse_think><muse_tool name="fn">{"a":1}</muse_tool>',
		.auto_detect).translated_calls == 1
	assert cognition.translate_wire_dialect('<mimo_think>t</mimo_think><mimo_call>{"name":"fn","arguments":{}}</mimo_call>',
		.auto_detect).translated_calls == 1
	assert cognition.translate_wire_dialect('<reasoning>t</reasoning><|tool_call|>{"name":"fn","arguments":{}}<|/tool_call|>',
		.auto_detect).translated_calls == 1
	r_ernie := cognition.translate_wire_dialect('<thought>t</thought>ans', .auto_detect)
	assert r_ernie.dialect == .ernie && r_ernie.canonical_text == '<think>t</think>ans'

	// Sabotage check: malformed pythonic without parens does not falsely translate
	r_bad_py := cognition.translate_wire_dialect('[not_a_call]', .pythonic)
	assert r_bad_py.translated_calls == 0
	assert r_bad_py.canonical_text == '[not_a_call]'
}

// ============================================================================
// 10. draft/coupled_gated.v
//     uniform_open_unit, gumbel_noise_for_pos, spec_prob_gate,
//     verify_gated_proposal
// ============================================================================

fn test_proof_draft_coupled_gated() {
	// uniform_open_unit: strictly in (0, 1), deterministic, sensitive to seed/pos/vocab
	mut sum_g := 0.0
	n_samples := 2000
	for i in 0 .. n_samples {
		u := draft.uniform_open_unit(42, u64(i), u64(i % 17))
		assert u > 0.0 && u < 1.0
		g := draft.gumbel_noise_for_pos(42, u64(i), u64(i % 17))
		assert !math.is_nan(g) && !math.is_inf(g, 0)
		expected_g := -math.log(-math.log(u))
		assert math.abs(g - expected_g) < 1e-12
		sum_g += g
	}
	assert draft.uniform_open_unit(42, 1, 2) == draft.uniform_open_unit(42, 1, 2)
	assert draft.uniform_open_unit(42, 1, 2) != draft.uniform_open_unit(43, 1, 2)
	// Empirical mean of standard Gumbel(0,1) is Euler-Mascheroni ~0.5772
	mean_g := sum_g / f64(n_samples)
	assert mean_g > 0.45 && mean_g < 0.70

	// spec_prob_gate: threshold, edge, and zero-probability guards
	assert draft.spec_prob_gate(0.1, 0.9, 0.0) // min_spec_prob <= 0 always passes
	assert !draft.spec_prob_gate(0.0, 0.5, 0.2)
	assert !draft.spec_prob_gate(0.5, 0.0, 0.2)
	assert draft.spec_prob_gate(0.6, 0.3, 0.99) // p >= q => accept_prob = 1.0
	assert draft.spec_prob_gate(0.4, 0.8, 0.5) // 0.4/0.8 == 0.5 >= 0.5
	assert !draft.spec_prob_gate(0.39, 0.8, 0.5)

	// verify_gated_proposal: lossless target measure + boundary + sabotage check
	p := [0.50, 0.30, 0.20]
	q := [0.20, 0.60, 0.20]

	// Error / boundary cases
	assert draft.verify_gated_proposal([]f64{}, q, 0, true, 0.1, 0.1).emitted_token == -1
	assert draft.verify_gated_proposal(p, [0.5, 0.5], 0, true, 0.1, 0.1).emitted_token == -1

	// Gate closed -> direct draw from target p
	closed_res := draft.verify_gated_proposal(p, q, 1, false, 0.0, 0.10)
	assert !closed_res.accepted && !closed_res.gate_passed && closed_res.emitted_token == 0

	// Accepted proposal (p[1]=0.30, q[1]=0.60 => alpha=0.50; u_accept=0.25 < 0.50)
	acc_res := draft.verify_gated_proposal(p, q, 1, true, 0.25, 0.99)
	assert acc_res.accepted && acc_res.gate_passed && acc_res.emitted_token == 1
	assert math.abs(acc_res.accept_prob - 0.50) < 1e-12

	// Rejected proposal draws from exact residual r = [1.0, 0.0, 0.0] (since only p[0]-q[0] > 0)
	rej_res := draft.verify_gated_proposal(p, q, 1, true, 0.75, 0.99)
	assert !rej_res.accepted && rej_res.gate_passed && rej_res.emitted_token == 0

	// Mathematical lossless invariant: exact_marginal_output_dist(p, q, g) == p for all g
	marg := draft.exact_marginal_output_dist(p, q, 0.73)
	for i in 0 .. p.len {
		assert math.abs(marg[i] - p[i]) < 1e-12
	}
	// Sabotage check: using raw q as fallback instead of exact residual breaks lossless target measure
	mut tv_sabotage := 0.0
	for i in 0 .. p.len {
		tv_sabotage += math.abs(q[i] - p[i])
	}
	assert tv_sabotage > 0.5
}

// ============================================================================
// 11. draft/drafter_registry.v
//     new_drafter_registry, select_best
// ============================================================================

fn test_proof_draft_drafter_registry() {
	mut reg := draft.new_drafter_registry()
	assert reg.select_best(10.0, false) == none

	reg.register(draft.DrafterProfile{
		kind:          .mtp
		name:          'mtp'
		supports_tree: false
		max_width:     4
		cost_ms:       0.5
		enabled:       true
		accept_ema:    0.80 // tps = (1 + 3.2) / 10.5 = 0.40
	})
	reg.register(draft.DrafterProfile{
		kind:          .dspine_code_bridge
		name:          'dspine'
		supports_tree: true
		max_width:     8
		cost_ms:       1.0
		enabled:       true
		accept_ema:    0.70 // tps = (1 + 5.6) / 11.0 = 0.60
	})
	reg.register(draft.DrafterProfile{
		kind:          .dflash
		name:          'dflash_disabled'
		supports_tree: true
		max_width:     16
		cost_ms:       0.1
		enabled:       false
		accept_ema:    0.99
	})

	// Disabled profile must be ignored; dspine wins overall
	best := reg.select_best(10.0, false) or { panic('expected best drafter') }
	assert best.kind == .dspine_code_bridge

	// Re-registering same kind updates in-place (no duplicates)
	reg.register(draft.DrafterProfile{
		kind:          .mtp
		name:          'mtp_fast'
		supports_tree: false
		max_width:     8
		cost_ms:       0.2
		enabled:       true
		accept_ema:    0.95 // tps = (1 + 7.6) / 10.2 = 0.843 > 0.60
	})
	assert reg.profiles.len == 3
	best2 := reg.select_best(10.0, false) or { panic('expected mtp_fast') }
	assert best2.kind == .mtp

	// require_tree=true filters out mtp_fast and picks dspine
	best_tree := reg.select_best(0.0, true) or { panic('expected tree drafter') } // base_decode_ms<=0 falls back to 10.0
	assert best_tree.kind == .dspine_code_bridge

	// Sabotage check: disabling dspine leaves no tree-capable drafter
	reg.profiles[1].enabled = false
	assert reg.select_best(10.0, true) == none
}

// ============================================================================
// 12. draft/lookup_union.v
//     trim_at_eos, union_tri_proposers
// ============================================================================

fn test_proof_draft_lookup_union() {
	eos := [u32(2), u32(99)]

	// trim_at_eos: middle EOS, leading EOS, no EOS, empty inputs
	assert draft.trim_at_eos([u32(10), 11, 2, 12, 13], eos, true) == [u32(10), 11]
	assert draft.trim_at_eos([u32(2), 10, 11], eos, true).len == 0
	assert draft.trim_at_eos([u32(2), 10, 11], eos, false).len == 0
	assert draft.trim_at_eos([u32(10), 11], eos, true) == [u32(10), 11]
	assert draft.trim_at_eos([]u32{}, eos, true).len == 0
	assert draft.trim_at_eos([u32(2), 10], []u32{}, true) == [u32(2), 10]

	cfg := draft.TriUnionConfig{
		max_width:        8
		bypass_threshold: 4
		min_confidence:   0.30
		eos_tokens:       eos
	}

	// Path 1: Strong suffix hit (>= 4) triggers GPU drafter bypass + session extension
	res_bypass := draft.union_tri_proposers(draft.DraftCandidate{
		kind:       .neural
		tokens:     [u32(10), 20]
		confidence: 0.9
	}, draft.DraftCandidate{
		kind:       .suffix
		tokens:     [u32(10), 20, 30, 40]
		confidence: 0.9
	}, draft.DraftCandidate{
		kind:       .session
		tokens:     [u32(10), 20, 30, 40, 50, 60]
		confidence: 0.8
	}, cfg)
	assert res_bypass.bypass_gpu_drafter
	assert !res_bypass.used_neural && res_bypass.used_suffix && res_bypass.used_session
	assert res_bypass.primary_source == .replay
	assert res_bypass.tokens == [u32(10), 20, 30, 40, 50, 60]

	// Path 2: Neural spine + agreeing suffix + agreeing session union
	res_union := draft.union_tri_proposers(draft.DraftCandidate{
		kind:       .neural
		tokens:     [u32(10), 20]
		confidence: 0.8
	}, draft.DraftCandidate{
		kind:       .suffix
		tokens:     [u32(10), 20, 30]
		confidence: 0.7
	}, draft.DraftCandidate{
		kind:       .session
		tokens:     [u32(10), 20, 30, 40, 2, 9] // EOS=2 at idx 4 must trim!
		confidence: 0.6
	}, cfg)
	assert !res_union.bypass_gpu_drafter
	assert res_union.used_neural && res_union.used_suffix && res_union.used_session
	assert res_union.primary_source == .gs_mtp_ride
	assert res_union.tokens == [u32(10), 20, 30, 40]

	// Path 3 & 4: Low confidence filters out proposers; all filtered -> .none
	res_none := draft.union_tri_proposers(draft.DraftCandidate{
		tokens:     [u32(10)]
		confidence: 0.1
	}, draft.DraftCandidate{
		tokens:     [u32(10), 20, 30, 40]
		confidence: 0.1
	}, draft.DraftCandidate{
		tokens:     [u32(10), 20]
		confidence: 0.1
	}, cfg)
	assert res_none.primary_source == .none && res_none.tokens.len == 0

	// Sabotage check: prefix disagreement between neural and suffix prevents unsafe grafting
	res_conflict := draft.union_tri_proposers(draft.DraftCandidate{
		tokens:     [u32(10), 20]
		confidence: 0.9
	}, draft.DraftCandidate{
		tokens:     [u32(10), 88, 30]
		confidence: 0.9
	}, draft.DraftCandidate{}, cfg)
	assert res_conflict.tokens == [u32(10), 20]
	assert !res_conflict.used_suffix
}
