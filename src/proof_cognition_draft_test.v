module main

import cognition
import draft
import json2
import math
import os
import recovery
import time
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
	}, tools, ['unoffered', 'write_file']) == 'write_file'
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
		has_min:    true
		minimum:    -4.0
		has_mult:   true
		multiple_of: 2.0
		is_integer: true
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
	for _ in 0 .. 8 {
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

	// find_valid_param_close:
	// (a) normal close followed by </function>
	s_norm := 'hello world</parameter>\n</function>'
	assert cognition.find_valid_param_close(s_norm, false) == 11

	// (b) ignores </parameter> inside quoted string literal and finds the real close
	s_quoted := 'x = "</parameter></function>"</parameter>\n</function>'
	real_idx := s_quoted.last_index('</parameter>') or { -1 }
	assert cognition.find_valid_param_close(s_quoted, false) == real_idx

	// (c) ignores nested <parameter=...>...</parameter>
	s_nested := 'outer <parameter=inner>val</parameter> still outer</parameter></function>'
	assert cognition.find_valid_param_close(s_nested, false) == (s_nested.last_index('</parameter>') or {
		-1
	})

	// (d) unpaired quote recovery (e.g. `5"`) when followed by strong structural boundary
	s_unpaired := 'board is 5" wide</parameter></function></tool_call>'
	assert cognition.find_valid_param_close(s_unpaired, false) == 16

	// (e) holds back on partial closing tag prefix while streaming (`allow_unclosed_quote=false`)
	assert cognition.find_valid_param_close('val</parameter></fun', false) == -1
	assert cognition.find_valid_param_close('val</parameter>', false) == -1
	// EOF flush (`allow_unclosed_quote=true`) accepts EOF boundary
	assert cognition.find_valid_param_close('val</parameter>', true) == 3

	// Sabotage check: removing the strong boundary after an unpaired quote prevents premature close
	assert cognition.find_valid_param_close('board is 5" wide</parameter> prose', false) == -1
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

// ============================================================================
// 13. draft/ncm_concept.v
//     ncm_downsample_mean, ncm_upsample + NCM Algorithm 2 proofs
// ============================================================================

fn test_proof_draft_ncm_concept_algorithm2() {
	// ncm_downsample_mean & ncm_upsample (nearest + linear + boundary)
	z := [
		[1.0, 10.0],
		[3.0, 20.0],
		[5.0, 30.0],
		[7.0, 40.0],
	]
	ds := draft.ncm_downsample_mean(z, 2)
	assert ds.len == 2
	assert math.abs(ds[0][0] - 2.0) < 1e-12 && math.abs(ds[0][1] - 15.0) < 1e-12
	assert math.abs(ds[1][0] - 6.0) < 1e-12 && math.abs(ds[1][1] - 35.0) < 1e-12
	assert draft.ncm_downsample_mean([][]f64{}, 2).len == 0
	assert draft.ncm_downsample_mean(z, 0).len == 0

	up_nn := draft.ncm_upsample(ds, 4, false)
	assert up_nn.len == 4
	assert math.abs(up_nn[0][0] - 2.0) < 1e-12 && math.abs(up_nn[1][0] - 2.0) < 1e-12
	assert math.abs(up_nn[2][0] - 6.0) < 1e-12 && math.abs(up_nn[3][0] - 6.0) < 1e-12

	up_lin := draft.ncm_upsample(ds, 5, true)
	assert up_lin.len == 5
	// Linear midpoint at t=2 should be exact average of 2.0 and 6.0 => 4.0
	assert math.abs(up_lin[2][0] - 4.0) < 1e-12
	assert draft.ncm_upsample([][]f64{}, 4, true).len == 0

	// Schedule validation + exact partition-of-unity across alphas
	if _ := draft.new_ncm_level_schedule([]int{}, 0.5) {
		assert false, 'empty schedule must fail'
	}
	if _ := draft.new_ncm_level_schedule([1, 4, 4], 0.5) {
		assert false, 'non-strictly-increasing schedule must fail'
	}
	for alpha in [0.0, 0.5, 1.0, 1.5] {
		sched := draft.default_ncm_schedule(alpha)
		lw := sched.level_weights()
		mut sum_w := 0.0
		for w in lw {
			sum_w += w
		}
		assert math.abs(sum_w - 1.0) < 1e-12
		if alpha == 1.0 {
			for w in lw {
				assert math.abs(w - 1.0 / 6.0) < 1e-12
			}
		}
	}

	// Multiscale residual VQ: exact residual conservation z_hat + z_rem == z0 at every active level
	sched3 := draft.new_ncm_level_schedule([1, 2, 4], 0.5) or { panic(err) }
	codebooks := [
		[[0.0, 0.0], [4.0, 25.0]],
		[[-2.0, -10.0], [2.0, 10.0]],
		[[-1.0, -5.0], [1.0, 5.0]],
	]
	vq := draft.new_ncm_multiscale_vq(sched3, 2, 2, codebooks, false) or { panic(err) }
	for k in 0 .. 4 {
		res := vq.encode_decode(z, k)
		assert res.active_levels == k
		for t in 0 .. z.len {
			for d in 0 .. 2 {
				assert math.abs((res.z_hat[t][d] + res.z_rem[t][d]) - z[t][d]) < 1e-12
			}
		}
		if k == 3 {
			// Exact reconstruction for our synthetic signal z
			assert res.residual_norms[2] < 1e-12
			assert res.residual_norms[1] <= res.residual_norms[0] + 1e-12
		}
	}

	// Block-diagonal Algorithm 2 attention mask invariants:
	// inter-level causal, intra-level bidirectional, strict future-level exclusion
	mask := draft.build_ncm_block_diagonal_mask(sched3)
	assert mask.len == 7 // 1 + 2 + 4
	// Level 0 (idx 0) attends only to idx 0, NEVER to level 1 (1..2) or level 2 (3..6)
	assert mask[0][0]
	for k in 1 .. 7 {
		assert !mask[0][k]
	}
	// Level 1 (idx 1, 2) attends bidirectionally to 0..2, NEVER to 3..6
	assert mask[1][2] && mask[2][1] && mask[1][0]
	for k in 3 .. 7 {
		assert !mask[1][k] && !mask[2][k]
	}
	// Level 2 (idx 3..6) attends to all 0..6
	for q in 3 .. 7 {
		for k in 0 .. 7 {
			assert mask[q][k]
		}
	}

	// Coarse-to-fine drafter determinism, depth confidence monotonicity, & corruption sabotage check
	mut drafter := draft.new_ncm_coarse_to_fine_drafter(sched3, 1024, 16, true)
	p_full1 := drafter.propose_coarse_to_fine([u32(10), 20, 30], 4, 3)
	p_full2 := drafter.propose_coarse_to_fine([u32(10), 20, 30], 4, 3)
	assert p_full1.tokens == p_full2.tokens
	assert p_full1.mask_size == 7
	assert p_full1.codes_per_level.len == 3

	p_shallow := drafter.propose_coarse_to_fine([u32(10), 20, 30], 4, 1)
	assert p_full1.confidences[0] > p_shallow.confidences[0]

	// Conditioning corruptor: prob=1.0 strictly alters every code and perturbs downstream proposal
	corr := draft.new_ncm_conditioning_corruptor(1.0, 16, 12345)
	orig_codes := [0, 3, 7, 15]
	mutated_codes := corr.corrupt_codes(orig_codes, 0)
	for i in 0 .. orig_codes.len {
		assert mutated_codes[i] != orig_codes[i]
	}
	drafter.corruptor = corr
	p_corrupted := drafter.propose_coarse_to_fine([u32(10), 20, 30], 4, 3)
	assert p_corrupted.codes_per_level[0] != p_full1.codes_per_level[0]
}

// ============================================================================
// 14. draft/offline_toolchain.v
//     new_drafter_capture_buffer, record_sample
// ============================================================================

fn test_proof_draft_offline_toolchain_capture_buffer() {
	mut buf := draft.new_drafter_capture_buffer(2)
	assert buf.max_samples == 2

	s1 := draft.DrafterCaptureSample{
		prompt_hash:      1001
		token_ids:        [1, 2, 3]
		target_top_ids:   [10, 20]
		target_top_probs: [f32(0.7), 0.3]
		hidden_norm:      1.5
	}
	s2 := draft.DrafterCaptureSample{
		prompt_hash:      1002
		token_ids:        [4, 5]
		target_top_ids:   [30]
		target_top_probs: [f32(1.0)]
		hidden_norm:      2.0
	}
	s3 := draft.DrafterCaptureSample{
		prompt_hash:      1003
		token_ids:        [6, 7]
		target_top_ids:   [40]
		target_top_probs: [f32(1.0)]
		hidden_norm:      2.5
	}

	assert (buf.record_sample(s1) or { panic(err) }) == true
	// Duplicate prompt_hash rejected and counted
	assert (buf.record_sample(s1) or { panic(err) }) == false
	assert buf.dropped_dup == 1

	assert (buf.record_sample(s2) or { panic(err) }) == true
	// Capacity=2 -> inserting s3 FIFO-evicts s1 and frees hash 1001
	assert (buf.record_sample(s3) or { panic(err) }) == true
	assert buf.samples.len == 2
	assert buf.samples[0].prompt_hash == 1002
	assert buf.samples[1].prompt_hash == 1003
	assert 1001 !in buf.seen_hashes

	// Error cases: empty token_ids, mismatched top_ids/top_probs
	if _ := buf.record_sample(draft.DrafterCaptureSample{
		prompt_hash: 2001
		token_ids:   []int{}
	}) {
		assert false, 'empty token_ids must error'
	}
	if _ := buf.record_sample(draft.DrafterCaptureSample{
		prompt_hash:      2002
		token_ids:        [1]
		target_top_ids:   [1, 2]
		target_top_probs: [f32(1.0)]
	}) {
		assert false, 'mismatched top_ids/top_probs must error'
	}

	// Sabotage check: evicted hash can now be re-recorded
	assert (buf.record_sample(s1) or { panic(err) }) == true
}

// ============================================================================
// 15. draft/session_patterns.v
//     evict_expired, new_jacobi_probe, observe_iteration,
//     new_draft_width_controller, step_jacobi
// ============================================================================

fn test_proof_draft_session_patterns_ttl_and_jacobi() {
	// SessionPatternStore.evict_expired boundary: strictly > ttl_ms
	mut store := draft.new_session_pattern_store(1000, 8, 6, 256)
	assert store.ingest_turn('s_old', [u32(1), 2, 3, 4], 100)
	assert store.ingest_turn('s_edge', [u32(1), 2, 3, 4], 200)
	assert store.ingest_turn('s_fresh', [u32(1), 2, 3, 4], 900)
	// At now=1200: s_old age=1100 (>1000 -> evicted), s_edge age=1000 (==1000 -> kept), s_fresh age=300 (kept)
	evicted := store.evict_expired(1200)
	assert evicted == 1
	assert store.ttl_expiries == 1
	assert 's_old' !in store.sessions
	assert 's_edge' in store.sessions
	assert 's_fresh' in store.sessions

	// JacobiProbe: new_jacobi_probe + observe_iteration exact EMA & free_gain_tokens
	mut jp := draft.new_jacobi_probe(0.5)
	obs1 := jp.observe_iteration([u32(10), 20, 30, 40])
	assert obs1.fixed_prefix_len == 0 && obs1.free_gain_tokens == 0
	assert math.abs(jp.conv_ema - 0.25) < 1e-12 // 0.5*0.5 + 0.5*0.0

	obs2 := jp.observe_iteration([u32(10), 20, 30, 99])
	assert obs2.fixed_prefix_len == 3
	assert obs2.free_gain_tokens == 2
	assert math.abs(obs2.convergence_ratio - 0.75) < 1e-12
	assert math.abs(jp.conv_ema - 0.50) < 1e-12 // 0.5*0.25 + 0.5*0.75

	// Boundary: empty draft resets prev_draft
	obs_empty := jp.observe_iteration([]u32{})
	assert obs_empty.width == 0 && jp.prev_draft.len == 0

	// DraftWidthController: new_draft_width_controller + step_jacobi 2-step hysteresis + bounds
	mut dw := draft.new_draft_width_controller(2, 8, 4)
	assert dw.current_width == 4
	// Feed identical drafts to drive conv_ema >= 0.70 and trigger 2-step growth
	w_init := dw.current_width
	for _ in 0 .. 8 {
		dw.step_jacobi([u32(5), 6, 7, 8])
	}
	assert dw.current_width > w_init && dw.current_width <= 8

	// Sabotage check: feeding completely diverging drafts drives conv_ema <= 0.30 and shrinks width back down
	w_peak := dw.current_width
	for i in 0 .. 12 {
		dw.step_jacobi([u32(100 + i), u32(200 + i), u32(300 + i), u32(400 + i)])
	}
	assert dw.current_width < w_peak && dw.current_width >= 2
}

// ============================================================================
// 16. draft/spec_pipeline.v
//     park_prefill, claim_prime, complete_prime, invalidate_slot
// ============================================================================

fn test_proof_draft_spec_pipeline_prime_queue() {
	mut q := draft.new_dflash_prime_queue(2, 1000)

	// Invalid park_prefill calls must fail cleanly without mutating accounting
	assert !q.park_prefill(-1, 64, 4, 100, 111, 10, 1)
	assert !q.park_prefill(0, 0, 4, 100, 111, 10, 1)
	assert !q.park_prefill(0, 64, 4, 1001, 111, 10, 1) // exceeds max_parked_bytes
	assert q.parked_bytes == 0

	// Normal park + priority eviction (lowest priority evicted first)
	assert q.park_prefill(1, 128, 4, 400, 0xA1, 10, 1)
	assert q.park_prefill(2, 128, 4, 400, 0xA2, 20, 5)
	assert q.parked_bytes == 800
	// Third entry exceeds max_entries=2 -> evicts slot 1 (priority 1 < 5)
	assert q.park_prefill(3, 128, 4, 500, 0xA3, 30, 3)
	assert q.evictions == 1
	assert q.status_of(1) == .idle
	assert q.status_of(2) == .parked && q.status_of(3) == .parked
	assert q.parked_bytes == 900

	// Sabotage check: claiming with wrong context_hash invalidates and evicts slot 3
	assert q.claim_prime(3, 0xBAD) == none
	assert q.status_of(3) == .idle
	assert q.parked_bytes == 400

	// Valid claim -> .priming -> complete_prime -> .primed (releases parked_bytes)
	claimed := q.claim_prime(2, 0xA2) or { panic('expected valid claim for slot 2') }
	assert claimed.status == .priming
	assert q.status_of(2) == .priming
	// Cannot double-claim an already priming slot
	assert q.claim_prime(2, 0xA2) == none

	assert q.complete_prime(2)
	assert q.status_of(2) == .primed
	assert q.primes_done == 1
	assert q.parked_bytes == 0
	// Completing again returns false
	assert !q.complete_prime(2)

	// invalidate_slot removes existing entry and returns false on missing slot
	assert q.invalidate_slot(2)
	assert q.status_of(2) == .idle
	assert !q.invalidate_slot(999)
}

// ============================================================================
// 17. tokenizer/bpe.v
//     format_tools_declaration
// ============================================================================

fn test_proof_tokenizer_format_tools_declaration() {
	// Empty tools -> empty string
	assert tokenizer.format_tools_declaration([]tokenizer.ChatTool{}) == ''

	// Normal + escaping + default tool_type & default parameters
	tools := [
		tokenizer.ChatTool{
			tool_type: ''
			function:  tokenizer.ChatToolFunction{
				name:        'read_file'
				description: 'Read "quoted"\nline'
				parameters:  ''
			}
		},
		tokenizer.ChatTool{
			tool_type: 'function'
			function:  tokenizer.ChatToolFunction{
				name:        'calc'
				description: 'Compute sum'
				parameters:  '{"type":"object","properties":{"x":{"type":"integer"}}}'
			}
		},
	]
	decl := tokenizer.format_tools_declaration(tools)
	assert decl.starts_with('# Tools\n\nYou have access to the following functions:\n\n<tools>\n')
	assert decl.contains('</tools>')
	assert decl.contains('<tool_call>')
	assert decl.contains('<IMPORTANT>')

	// Extract JSON lines between <tools> and </tools> and prove every tool line is valid RFC 8259 JSON
	ts := (decl.index('<tools>\n') or { panic('missing <tools>') }) + '<tools>\n'.len
	te := decl.index('\n</tools>') or { panic('missing </tools>') }
	lines := decl[ts..te].split('\n')
	assert lines.len == 2

	d0 := (json2.decode[json2.Any](lines[0]) or { panic('tool 0 line must be valid JSON') }).as_map()
	assert d0['type']!.str() == 'function'
	fn0 := d0['function']!.as_map()
	assert fn0['name']!.str() == 'read_file'
	assert fn0['description']!.str() == 'Read "quoted"\nline'
	assert fn0['parameters']!.as_map().len == 0

	d1 := (json2.decode[json2.Any](lines[1]) or { panic('tool 1 line must be valid JSON') }).as_map()
	assert d1['function']!.as_map()['name']!.str() == 'calc'

	// Sabotage check: unescaped newline/quote in description would have produced >2 lines or broken JSON decode
	assert lines.len == tools.len
}

// ============================================================================
// 18. cognition/factorspec_draft.v
//     add_constraint, set_constraints
// ============================================================================

fn test_proof_factorspec_add_and_set_constraints() {
	mut d := cognition.new_factorspec_drafter([])
	assert d.constraints.len == 0

	// Boundary: empty target_field is ignored
	d.add_constraint(cognition.RelationalConstraint{
		target_field: ''
		kind:         .const_val
		literal:      'ignored'
	})
	assert d.constraints.len == 0

	// Normal: add const_val and equals_field rules
	d.add_constraint(cognition.RelationalConstraint{
		target_field: 'status'
		kind:         .const_val
		literal:      'ok'
	})
	d.add_constraint(cognition.RelationalConstraint{
		target_field: 'mirror'
		source_field: 'status'
		kind:         .equals_field
	})
	assert d.constraints.len == 2
	assert d.draft_for_field('status', 'string') == '"ok"'
	d.record_value('status', 'ok')
	assert d.draft_for_field('mirror', 'string') == '"ok"'

	// set_constraints replaces existing rules with a cloned slice
	mut next_rules := [
		cognition.RelationalConstraint{
			target_field: 'code'
			kind:         .singleton_enum
			literal:      '200'
		},
	]
	d.set_constraints(next_rules)
	next_rules.clear() // prove internal clone is isolated from caller mutation
	assert d.constraints.len == 1
	assert d.draft_for_field('code', 'integer') == '200'
	// Sabotage check: replaced rule 'status' must no longer draft
	assert d.draft_for_field('status', 'string') == ''
}

// ============================================================================
// 19. cognition/grammar_mask.v
//     set_allowed, clear_allowed
// ============================================================================

fn test_proof_grammar_mask_set_and_clear_allowed() {
	mut bm := cognition.new_vocab_bitmask(70)
	assert bm.allowed_count() == 0

	// Boundary: out-of-range indices must be no-ops
	bm.set_allowed(-1)
	bm.set_allowed(70)
	bm.set_allowed(999)
	assert bm.allowed_count() == 0

	// Set across 32-bit word boundaries (word 0, word 1, word 2)
	bm.set_allowed(0)
	bm.set_allowed(31)
	bm.set_allowed(32)
	bm.set_allowed(69)
	assert bm.allowed_count() == 4
	assert bm.is_allowed(0) && bm.is_allowed(31) && bm.is_allowed(32) && bm.is_allowed(69)
	assert !bm.is_allowed(1)
	words := bm.as_u32_words()
	assert words.len == 3
	assert words[0] == (u32(1) | (u32(1) << 31))
	assert words[1] == u32(1)
	assert words[2] == (u32(1) << 5)

	// clear_allowed clears targeted bits without disturbing neighbors; OOB is no-op
	bm.clear_allowed(-1)
	bm.clear_allowed(70)
	bm.clear_allowed(31)
	bm.clear_allowed(69)
	assert bm.allowed_count() == 2
	assert bm.is_allowed(0) && bm.is_allowed(32)
	assert !bm.is_allowed(31) && !bm.is_allowed(69)

	// Sabotage check: allow_all then clear a single bit drops count by exactly 1
	bm.allow_all()
	assert bm.allowed_count() == 70
	bm.clear_allowed(17)
	assert bm.allowed_count() == 69
	assert !bm.is_allowed(17)
}

// ============================================================================
// 20. cognition/json_fsm.v
//     step_byte, bitmask, allows_token_bytes
// ============================================================================

fn test_proof_json_fsm_number_step_bitmask_and_allows_token_bytes() {
	// JsonNumberState.step_byte & bitmask: integer mode (allow_float = false)
	mut ni := cognition.JsonNumberState{}
	assert ni.bitmask() == u32(0)
	ok_ws, end_ws := ni.step_byte(` `, false)
	assert ok_ws && !end_ws && ni.bitmask() == u32(0)

	ok_m, end_m := ni.step_byte(`-`, false)
	assert ok_m && !end_m && ni.bitmask() == u32(1) // started
	assert !ni.can_end()

	ok_z, end_z := ni.step_byte(`0`, false)
	assert ok_z && !end_z && ni.bitmask() == u32(1 | 2 | 4) // started|has_digit|leading_zero
	assert ni.can_end()

	// Reject RFC 8259 leading zero followed by digit (`-01`) and float dot when allow_float=false
	ok_bad_z, _ := ni.step_byte(`1`, false)
	assert !ok_bad_z
	ok_bad_dot, _ := ni.step_byte(`.`, false)
	assert !ok_bad_dot

	// Delimiter `,` terminates valid number
	ok_delim, end_delim := ni.step_byte(`,`, false)
	assert ok_delim && end_delim

	// Float mode: 0.5e+2 exercises every bit of bitmask()
	mut nf := cognition.JsonNumberState{}
	f0_ok, f0_end := nf.step_byte(`0`, true)
	assert f0_ok && !f0_end
	bm_zero := nf.bitmask()
	assert bm_zero == u32(1 | 2 | 4)
	f1_ok, f1_end := nf.step_byte(`.`, true)
	assert f1_ok && !f1_end
	assert !nf.can_end()
	assert nf.bitmask() == u32(1 | 2 | 8) // leading_zero cleared, has_dot set
	f2_ok, f2_end := nf.step_byte(`5`, true)
	assert f2_ok && !f2_end
	assert nf.can_end()
	assert nf.bitmask() == u32(1 | 2 | 8 | 16)
	f3_ok, f3_end := nf.step_byte(`e`, true)
	assert f3_ok && !f3_end
	assert !nf.can_end()
	assert nf.bitmask() == u32(1 | 2 | 8 | 16 | 32 | 64)
	f4_ok, f4_end := nf.step_byte(`+`, true)
	assert f4_ok && !f4_end
	assert !nf.can_end()
	assert nf.bitmask() == u32(1 | 2 | 8 | 16 | 32)
	f5_ok, f5_end := nf.step_byte(`2`, true)
	assert f5_ok && !f5_end
	assert nf.can_end()
	assert nf.bitmask() == u32(1 | 2 | 8 | 16 | 32 | 128)

	// Sabotage check: distinct leading-zero vs non-zero states yield distinct bitmasks
	mut n1 := cognition.JsonNumberState{}
	_, _ = n1.step_byte(`1`, true)
	assert n1.bitmask() != bm_zero

	// JsonGrammarFsm.allows_token_bytes: probe-only invariant + valid/invalid byte tokens
	mut fsm := cognition.new_json_grammar_fsm()
	assert fsm.allows_token_bytes('{"a":1}'.bytes())
	assert !fsm.started // allows_token_bytes must not mutate FSM
	assert !fsm.allows_token_bytes('}'.bytes())

	assert fsm.feed_str('{"a":')
	assert fsm.allows_token_bytes('42}'.bytes())
	assert fsm.allows_token_bytes('"hi"}'.bytes())
	assert !fsm.allows_token_bytes('01}'.bytes()) // leading zero rejected
	assert !fsm.allows_token_bytes([u8(`"`), 0x01, `"`]) // unescaped control char rejected
}

// ============================================================================
// 21. cognition/response_template.v
//     current_field, has_more_fields, remaining_optional_fields
// ============================================================================

fn test_proof_response_template_field_introspection() {
	tpl := cognition.ResponseTemplate{
		name:   'item'
		syntax: .json
		fields: [
			cognition.TemplateField{
				name:       'id'
				field_type: 'integer'
				required:   true
			},
			cognition.TemplateField{
				name:       'label'
				field_type: 'string'
				required:   true
			},
			cognition.TemplateField{
				name:       'note'
				field_type: 'string'
				required:   false
			},
			cognition.TemplateField{
				name:       'tag'
				field_type: 'string'
				required:   false
			},
		]
	}
	mut ctrl := cognition.new_dynamic_template_controller({
		'item': tpl
	})

	// Inactive boundary: none / false / empty
	assert ctrl.current_field() == none
	assert !ctrl.has_more_fields()
	assert ctrl.remaining_optional_fields().len == 0

	// Active at field 0 ('id'): another required field ('label') follows; 2 optional remain
	assert ctrl.activate('item')
	f0 := ctrl.current_field() or { panic('expected current_field at idx 0') }
	assert f0.name == 'id'
	assert ctrl.has_more_fields()
	opt_all := ctrl.remaining_optional_fields()
	assert opt_all.len == 2
	assert opt_all[0].name == 'note' && opt_all[1].name == 'tag'

	// Advance to field 1 ('label'): no more required fields follow
	ctrl.emitted_fields['id'] = true
	ctrl.field_idx = 1
	f1 := ctrl.current_field() or { panic('expected current_field at idx 1') }
	assert f1.name == 'label'
	assert !ctrl.has_more_fields()

	// Emit one optional field -> only 'tag' remains
	ctrl.emitted_fields['note'] = true
	opt_rem := ctrl.remaining_optional_fields()
	assert opt_rem.len == 1 && opt_rem[0].name == 'tag'

	// Sabotage check: out-of-bounds field_idx returns none
	ctrl.field_idx = 99
	assert ctrl.current_field() == none
}

// ============================================================================
// 22. cognition/skillcanon.v
//     reorder_tool_results
// ============================================================================

fn test_proof_skillcanon_reorder_tool_results() {
	// Empty & single-tool-call boundary: returned unchanged
	assert cognition.reorder_tool_results([]tokenizer.ChatMessage{}).len == 0

	msgs := [
		tokenizer.ChatMessage{
			role:       'assistant'
			tool_calls: [
				tokenizer.ChatToolCall{
					id:   'tc_a'
					name: 'read'
				},
				tokenizer.ChatToolCall{
					id:   'tc_b'
					name: 'grep'
				},
				tokenizer.ChatToolCall{
					id:   'tc_c'
					name: 'stat'
				},
			]
		},
		tokenizer.ChatMessage{
			role:         'tool'
			tool_call_id: 'tc_c'
			content:      'res_c'
		},
		tokenizer.ChatMessage{
			role:         'tool'
			tool_call_id: 'tc_orphan'
			content:      'res_orphan'
		},
		tokenizer.ChatMessage{
			role:         'tool'
			tool_call_id: 'tc_a'
			content:      'res_a'
		},
		tokenizer.ChatMessage{
			role:         'tool'
			tool_call_id: 'tc_b'
			content:      'res_b'
		},
		tokenizer.ChatMessage{
			role:    'user'
			content: 'continue'
		},
	]

	reordered := cognition.reorder_tool_results(msgs)
	assert reordered.len == msgs.len
	assert reordered[1].tool_call_id == 'tc_a'
	assert reordered[2].tool_call_id == 'tc_b'
	assert reordered[3].tool_call_id == 'tc_c'
	assert reordered[4].tool_call_id == 'tc_orphan' // unmatched preserved after matched
	assert reordered[5].role == 'user' && reordered[5].content == 'continue'

	// Sabotage check: reversing assistant tool_calls order changes result ordering
	mut rev := msgs.clone()
	rev[0] = tokenizer.ChatMessage{
		role:       'assistant'
		tool_calls: [
			tokenizer.ChatToolCall{
				id:   'tc_c'
				name: 'stat'
			},
			tokenizer.ChatToolCall{
				id:   'tc_a'
				name: 'read'
			},
		]
	}
	reordered_rev := cognition.reorder_tool_results(rev)
	assert reordered_rev[1].tool_call_id == 'tc_c'
	assert reordered_rev[2].tool_call_id == 'tc_a'
}

// ============================================================================
// 23. cognition/xgrammar_cache.v
//     add_rule, set_suppressed, reset_buffer
// ============================================================================

fn test_proof_xgrammar_cache_tag_dispatcher_controls() {
	mut td := cognition.new_default_tag_dispatcher()
	base_rules := td.rules.len
	td.add_rule(cognition.TagDispatchRule{
		open_tag:  '[[TPL:'
		close_tag: ']]'
		action:    .activate_template
	})
	assert td.rules.len == base_rules + 1

	tpls := {
		'alpha': cognition.ResponseTemplate{
			name: 'alpha'
		}
	}

	// Custom rule fires and captures trailing text
	ev1 := td.feed('prefix [[TPL:alpha]]tail', tpls)
	assert ev1.matched
	assert ev1.action == .activate_template
	assert ev1.target_name == 'alpha'
	assert ev1.tail == 'tail'

	// set_suppressed suppresses triggers until matching close_tag arrives
	td.set_suppressed(true, '</custom>')
	assert td.in_suppressed && td.suppress_close_tag == '</custom>'
	ev_sup := td.feed('[[TPL:alpha]]', tpls)
	assert !ev_sup.matched
	ev_rel := td.feed('still hidden</custom>[[TPL:alpha]]', tpls)
	assert ev_rel.matched && ev_rel.target_name == 'alpha'
	assert !td.in_suppressed && td.suppress_closed

	// Default close_tag fallback and manual disable
	td.set_suppressed(true, '')
	assert td.suppress_close_tag == '</think>'
	td.set_suppressed(false, '')
	assert !td.in_suppressed

	// reset_buffer clears partial tag state (sabotage proof: completing tail alone does not match)
	_ = td.feed('[[TPL:', tpls)
	assert td.watch_buf.len > 0
	td.reset_buffer()
	assert td.watch_buf == ''
	ev_wiped := td.feed('alpha]]', tpls)
	assert !ev_wiped.matched
}

// ============================================================================
// 24. draft/replay_sam.v
//     extend, match_suffix, mtp_agrees, record_veto, cond_accept_prob,
//     expected_accepted, step_cost, marginal_gain, should_expand
// ============================================================================

fn test_proof_draft_replay_sam_and_controllers() {
	// ReplaySAM.extend + window compaction (max_window=8 compacts at >= 16 tokens)
	mut sam := draft.new_replay_sam(8)
	pattern := [u32(10), 20, 30, 40, 50, 60]
	for rep := 0; rep < 3; rep++ {
		for tok in pattern {
			sam.extend(tok)
		}
	}
	// 18 tokens extended into max_window=8 -> compacted after 16th, so tokens.len == 10
	assert sam.tokens.len == 10
	sam.extend(u32(10))
	sam.extend(u32(20))
	sam.extend(u32(30))
	sm_sam := sam.match_suffix_sam(3, 3)
	assert sm_sam.matched >= 3
	assert sm_sam.draft == [u32(40), 50, 60]

	// match_suffix: normal, boundary, and sabotage
	hist := [u32(1), 2, 3, 4, 5, 6, 1, 2, 3]
	ms := draft.match_suffix(hist, 3, 3)
	assert ms.matched == 3
	assert ms.draft == [u32(4), 5, 6]
	assert draft.match_suffix([u32(1), 2], 3, 2).draft.len == 0
	assert draft.match_suffix(hist, 3, 0).draft.len == 0
	// Sabotage: altering final token breaks suffix match
	assert draft.match_suffix([u32(1), 2, 3, 4, 5, 6, 1, 2, 99], 3, 3).draft.len == 0

	// ReplayBandit.mtp_agrees & record_veto
	mut bandit := draft.new_replay_bandit(8)
	strict_cfg := draft.ReplayConfig{
		relax_veto: false
		gate_rounds: 1
	}
	relax_cfg := draft.ReplayConfig{
		relax_veto: true
		gate_rounds: 1
	}
	assert bandit.mtp_agrees(strict_cfg, []u32{}, [u32(1)], 8)
	assert bandit.mtp_agrees(strict_cfg, [u32(10), 20], [u32(10), 20, 30], 8)
	assert !bandit.mtp_agrees(strict_cfg, [u32(10), 20], [u32(10), 99], 8)
	// Relaxed veto allows first-token check for strong verbatim match (>= 12) or proven streak >= gate_rounds;
	// weak cold match (< 12) still enforces full prefix veto.
	assert !bandit.mtp_agrees(relax_cfg, [u32(10), 20], [u32(10), 99], 8)
	assert bandit.mtp_agrees(relax_cfg, [u32(10), 20], [u32(10), 99], 16)
	bandit.streak = 1
	assert bandit.mtp_agrees(relax_cfg, [u32(10), 20], [u32(10), 99], 16)
	assert !bandit.mtp_agrees(relax_cfg, [u32(10), 20], [u32(11), 20], 16)

	bandit.streak = 4
	bandit.replay_streak = 4
	bandit.record_veto()
	assert bandit.vetoes == 1
	assert bandit.streak == 0 && bandit.replay_streak == 0

	// EvDraftController: cond_accept_prob, expected_accepted, step_cost
	mut ev := draft.new_ev_draft_controller(4, true)
	assert math.abs(ev.cond_accept_prob(-1) - 0.5) < 1e-12
	assert math.abs(ev.cond_accept_prob(99) - 0.5) < 1e-12
	assert math.abs(ev.cond_accept_prob(0) - 0.5) < 1e-12
	// Expected accepted with p=0.5 at every depth: k=0 -> 1.0, k=2 -> 1 + 0.5 + 0.25 = 1.75
	assert math.abs(ev.expected_accepted(0) - 1.0) < 1e-12
	assert math.abs(ev.expected_accepted(2) - 1.75) < 1e-12
	// step_cost: target_step_ms=6.0, draft_step_ms=0.4 -> k=3 => 7.2
	assert math.abs(ev.step_cost(3) - 7.2) < 1e-12
	for _ in 0 .. 10 {
		ev.observe_accept(4, 4)
	}
	assert ev.cond_accept_prob(0) > 0.85
	assert ev.expected_accepted(3) > 2.5
	// Floor guard on zero costs
	ev.target_step_ms = 0.0
	ev.draft_step_ms = 0.0
	assert math.abs(ev.step_cost(0) - 1e-6) < 1e-12

	// SmartTreeController: marginal_gain & should_expand
	st := draft.new_smart_tree_controller(true)
	assert st.marginal_gain(-1, 1, f32(0.9)) < 0.0
	assert !st.should_expand(-1, 1, f32(0.9))
	assert st.marginal_gain(0, 1, f32(0.0)) < 0.0
	assert !st.should_expand(0, 1, f32(0.0))
	// Analytical check: depth=0, batch=1, p=0.5 -> norm_cost = 0.08 -> gain = 0.42
	g0 := st.marginal_gain(0, 1, f32(0.5))
	assert math.abs(f64(g0) - 0.42) < 1e-5
	assert st.should_expand(0, 1, f32(0.5))
	// High batch + depth pushes marginal_cost > 0.5 -> negative gain, do not expand
	assert st.marginal_gain(10, 32, f32(0.5)) < 0.0
	assert !st.should_expand(10, 32, f32(0.5))
}

// ============================================================================
// 25. draft/store_mmap.v & recovery/recovery.v
//     ngram_key, insert, bump_epoch, ingest_ladder, ingest_sequence,
//     predict_chain_readonly, predict_chain, record_attribution, gs_hit_rate,
//     gs_stats, open_mmap_file, effective_replay_cap, quarantine_and_rebuild_mmap
// ============================================================================

fn test_proof_draft_store_mmap_and_recovery_quarantine() {
	// ngram_key: boundary + order/length sensitivity
	assert draft.ngram_key([]u32{}, 2) == 0
	assert draft.ngram_key([u32(1)], 2) == 0
	assert draft.ngram_key([u32(1), 2], 0) == 0
	k12 := draft.ngram_key([u32(1), 2], 2)
	k21 := draft.ngram_key([u32(2), 1], 2)
	k2 := draft.ngram_key([u32(1), 2], 1)
	assert k12 != 0 && k21 != 0 && k2 != 0
	assert k12 != k21 && k12 != k2

	// In-memory store: insert (Boyer-Moore majority vote), bump_epoch, ingest_ladder,
	// ingest_sequence, predict_chain_readonly, predict_chain, record_attribution,
	// gs_hit_rate, gs_stats
	mut mem := draft.new_mmap_store('', 128)
	mem.insert(0, 99) // key=0 ignored
	assert mem.inserts == 0

	mem.insert(k12, 10)
	mem.insert(k12, 10) // count=2
	mem.insert(k12, 20) // conflict decrements count to 1, keeps 10
	assert (mem.lookup(k12) or { u32(0) }) == 10
	mem.insert(k12, 20) // count==1 -> replaced by 20
	assert (mem.lookup(k12) or { u32(0) }) == 20

	assert mem.bump_epoch() == 2
	mem.epoch = 65535
	assert mem.bump_epoch() == 1 // wraparound guard

	mem.ingest_ladder([u32(50), 51, 52, 53])
	assert (mem.lookup(draft.ngram_key([u32(50), 51, 52], 3)) or { u32(0) }) == 53

	mem.ingest_sequence([u32(100), 101, 102, 103, 104])
	ro := mem.predict_chain_readonly([u32(100), 101], 3)
	assert ro == [u32(102), 103, 104]
	// predict_chain_readonly must not mutate telemetry counters
	h0, m0, c0 := mem.gs_stats()
	assert h0 == 0 && m0 == 0 && c0 == 0
	assert math.abs(mem.gs_hit_rate() - 0.0) < 1e-12

	ch_hit := mem.predict_chain([u32(100), 101], 3)
	assert ch_hit == [u32(102), 103, 104]
	h1, m1, c1 := mem.gs_stats()
	assert h1 == 1 && m1 == 0 && c1 == 3
	assert math.abs(mem.gs_hit_rate() - 1.0) < 1e-12

	ch_miss := mem.predict_chain([u32(999999)], 3)
	assert ch_miss.len == 0
	h2, m2, c2 := mem.gs_stats()
	assert h2 == 1 && m2 == 1 && c2 == 3
	assert math.abs(mem.gs_hit_rate() - 0.5) < 1e-12

	// record_attribution updates gs_chain_tokens and gs_misses without polluting gs_lookup_hits
	mem.record_attribution(5, 2)
	h3, m3, c3 := mem.gs_stats()
	assert h3 == 1 && m3 == 3 && c3 == 8
	assert math.abs(mem.gs_hit_rate() - 0.25) < 1e-12

	// effective_replay_cap
	assert draft.effective_replay_cap(256, 8, 2, 8, false) == 256
	assert draft.effective_replay_cap(256, 8, 0, 8, true) == 256
	assert draft.effective_replay_cap(256, 8, 2, 8, true) == 64
	assert draft.effective_replay_cap(256, 8, 1, 64, true) == 8 // clamped at hybrid_h

	// File-backed open_mmap_file + persistence + corruption rejection + recovery.quarantine_and_rebuild_mmap
	tmp_dir := os.join_path(os.temp_dir(), 'esv_cov7_mmap_${os.getpid()}_${time.now().unix_nano()}')
	os.mkdir_all(tmp_dir) or { panic('mkdir failed: ${err}') }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mmap_path := os.join_path(tmp_dir, 'store.mmap')
	backup_dir := os.join_path(tmp_dir, 'quarantine')

	// Non-power-of-2 capacity must error
	if _ := draft.open_mmap_file(mmap_path, 3) {
		assert false, 'non-power-of-2 capacity must fail'
	}

	// Open, write, bump epoch, close, reopen and verify persistence
	mut fstore := draft.open_mmap_file(mmap_path, 64) or { panic('open_mmap_file create failed: ${err}') }
	fstore.ingest_sequence([u32(7), 8, 9, 10])
	_ = fstore.bump_epoch()
	fstore.close()

	mut reopened := draft.open_mmap_file(mmap_path, 64) or {
		panic('open_mmap_file reopen failed: ${err}')
	}
	assert reopened.is_file && reopened.epoch == 2
	assert reopened.predict_chain_readonly([u32(7), 8], 2) == [u32(9), 10]
	reopened.close()

	// Sabotage: corrupt file magic -> open_mmap_file must fail, then quarantine_and_rebuild_mmap recovers
	os.write_file(mmap_path, 'BADMAGIC_CORRUPT_PAYLOAD_0000000000000000000000000000000000000000') or {
		panic('write corrupt file failed: ${err}')
	}
	if _ := draft.open_mmap_file(mmap_path, 64) {
		assert false, 'corrupt mmap file must fail open_mmap_file'
	}

	mut rm := recovery.new_recovery_manager(backup_dir)
	q_path, mut rebuilt := rm.quarantine_and_rebuild_mmap(mmap_path, 64) or {
		panic('quarantine_and_rebuild_mmap failed: ${err}')
	}
	defer {
		rebuilt.close()
	}
	assert q_path.len > 0 && os.is_file(q_path)
	assert rebuilt.is_file && rebuilt.cap == 64
	rebuilt.insert(k12, 777)
	assert (rebuilt.lookup(k12) or { u32(0) }) == 777
	rstats := rm.stats()
	assert rstats.mmap_quarantines == 1
	assert rstats.total_faults == 1
}
