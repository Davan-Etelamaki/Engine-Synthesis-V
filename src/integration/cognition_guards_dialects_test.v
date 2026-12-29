// Cognition guards and wire dialect tests: multimodal/tool loop guards,
// CJK head block, narrow grammar sampler, DRY penalty, dialects, quorum.
module integration

import cognition.consensus
import cognition.grammar
import cognition.parser
import cognition.policy
import contracts
import math
import model.dflash
import tokenizer

fn cgd_approx_eq(a f32, b f32, eps f32) bool {
	return math.abs(f64(a) - f64(b)) <= f64(eps)
}

// D3-11: Multi-modal loop guard (short 1..7, long 33..96, 64-char window, compression ratio,
// history loop collapse) + semantic tool-call loop guard (identical & ping-pong).
fn test_d3_11_multimodal_and_tool_call_loop_guards() {
	// 1. Short period 3 repeated 24 times triggers
	mut g_short := policy.OutputLoopGuard{}
	mut hit_short := false
	for rep in 0 .. 24 {
		for k in 0 .. 3 {
			if g_short.push_and_check(u32(10 + k)) {
				hit_short = true
				assert rep == 23 && k == 2
			}
		}
	}
	assert hit_short && g_short.last_cause == 'short_period_2_7'

	// 2. Long period 40 repeated 6 times triggers in ext_window while keeping window.len <= 128
	mut g_long := policy.OutputLoopGuard{}
	mut hit_long := false
	for rep in 0 .. 6 {
		for k in 0 .. 40 {
			if g_long.push_and_check(u32(1000 + k)) {
				hit_long = true
				assert rep == 5 && k == 39
			}
		}
	}
	assert hit_long && g_long.last_cause == 'long_period_33_96'
	assert g_long.window.len <= 128

	// 3. Text 64-char window repeat & compression ratio guard (with negative control on diverse prose)
	mut g_txt := policy.OutputLoopGuard{}
	diverse := 'The quick brown fox jumps over the lazy dog while exploring unique scientific hypotheses across astronomy, biology, chemistry, geology, physics, and computer architecture without repeating phrases.'
	assert !g_txt.push_text_and_check(diverse)
	rep_block := 'This exact sixty-four-character sentence is stuck in a loop now! '
	assert !g_txt.push_text_and_check(rep_block)
	assert !g_txt.push_text_and_check(rep_block)
	assert g_txt.push_text_and_check(rep_block)

	// Compression ratio catches slightly mutated/numbered loops
	mut numbered := ''
	for i in 0 .. 12 {
		numbered += 'Step ${i}: retrying the same broken operation again and again without making any progress.\n'
	}
	assert policy.estimate_compression_ratio(numbered) < f32(0.22)
	assert policy.estimate_compression_ratio(diverse) > f32(0.5)

	// 4. Tool-call loop guard: identical args (even with whitespace variation) & ping-pong A->B->A->B->A->B
	mut tg := policy.new_tool_call_loop_guard(3, 8)
	assert !tg.record_raw_and_check('read_file', '{"path": "a.v"}')
	assert !tg.record_raw_and_check('read_file', '{ "path":"a.v" }')
	assert tg.record_raw_and_check('read_file', '{"path":"a.v"}')
	assert tg.last_cause == 'identical_tool_call_loop'

	// Negative control: varying arguments never trigger identical tool-call loop
	tg.reset()
	for i in 0 .. 6 {
		assert !tg.record_raw_and_check('read_file', '{"path":"file_${i}.v"}')
	}

	// Ping-pong loop A->B->A->B->A->B
	mut tg_pp := policy.new_tool_call_loop_guard(4, 8)
	for round in 0 .. 3 {
		assert !tg_pp.record_raw_and_check('grep', '{"q":"x"}')
		res_b := tg_pp.record_raw_and_check('read_file', '{"path":"y"}')
		if round == 2 {
			assert res_b && tg_pp.last_cause == 'ping_pong_tool_call_loop'
		} else {
			assert !res_b
		}
	}

	// 5. History loop collapse
	collapsed := policy.collapse_history_loops([
		tokenizer.ChatMessage{ role: 'user', content: 'hi' },
		tokenizer.ChatMessage{ role: 'assistant', content: 'stuck' },
		tokenizer.ChatMessage{ role: 'assistant', content: 'stuck' },
		tokenizer.ChatMessage{ role: 'assistant', content: 'stuck' },
	])
	assert collapsed.len == 2
	assert collapsed[1].content.contains('[collapsed 3 identical assistant turns]')
}

// D3-12: CJK HQ_HEAD_BLOCK repetition/head-block guard.
fn test_d3_12_cjk_head_block_guard() {
	vocab := [
		'hello', // 0: ASCII
		'world', // 1: ASCII
		'café', // 2: Latin-1 accent (must NOT be blocked)
		'你好', // 3: CJK Unified Ideographs
		'テスト', // 4: Katakana
		'こんにちは', // 5: Hiragana
		'안녕하세요', // 6: Hangul
		'a中b', // 7: mixed ASCII + CJK (must be blocked)
		'42', // 8: ASCII digit
	]
	hb := contracts.build_cjk_head_block(vocab, contracts.CjkHeadBlockConfig{
		enabled:                 true
		allow_if_prompt_has_cjk: true
	})
	assert hb.blocked_count == 5
	assert hb.blocked_ids == [3, 4, 5, 6, 7]

	// Prompt-aware bypass: English prompt applies head-block; CJK prompt bypasses it.
	assert hb.should_apply('Explain CUDA warp divergence in English.')
	assert !hb.should_apply('请用中文解释这个问题')

	// Apply to logits via live dflash cache: blocked IDs become <= -1e20, non-CJK untouched.
	cand_ids := []u32{len: vocab.len, init: u32(index)}
	defer {
		dflash.set_cjk_head_block_prompt('')
		dflash.set_cjk_head_block_vocab_cfg([]string{}, false)
	}
	dflash.set_cjk_head_block_vocab_cfg(vocab, true)
	dflash.set_cjk_head_block_prompt('Explain CUDA warp divergence in English.')
	mut logits := []f32{len: vocab.len, init: f32(1.5)}
	assert dflash.apply_cached_cjk_head_block_candidates(mut logits, cand_ids)
	assert logits[0] == f32(1.5) && logits[2] == f32(1.5)
	assert logits[3] < f32(-1e20) && logits[4] < f32(-1e20) && logits[5] < f32(-1e20)
	assert logits[6] < f32(-1e20) && logits[7] < f32(-1e20)

	dflash.set_cjk_head_block_prompt('请用中文解释这个问题')
	mut cjk_logits := []f32{len: vocab.len, init: f32(1.5)}
	assert !dflash.apply_cached_cjk_head_block_candidates(mut cjk_logits, cand_ids)
	assert cjk_logits[3] == f32(1.5) && cjk_logits[7] == f32(1.5)

	// Negative control: disabled config blocks 0 tokens.
	hb_off := contracts.build_cjk_head_block(vocab, contracts.CjkHeadBlockConfig{
		enabled: false
	})
	assert hb_off.blocked_count == 0 && !hb_off.should_apply('hello')
	dflash.set_cjk_head_block_vocab_cfg(vocab, false)
	dflash.set_cjk_head_block_prompt('Explain CUDA warp divergence in English.')
	mut off_logits := []f32{len: vocab.len, init: f32(1.5)}
	assert !dflash.apply_cached_cjk_head_block_candidates(mut off_logits, cand_ids)
	assert off_logits[3] == f32(1.5)
}

// D3-13: Grammar-guided narrow-state sampler fast path (allowed_ids <= 4096 logit gather
// instead of full-vocab bitmask) with FP64 parity proof vs full-vocab masking & sabotage arm.
fn test_d3_13_narrow_grammar_sampler_fast_path() {
	// 1. Bitmask extraction boundary test: exactly 4096 allowed -> narrow; 4097 -> full-vocab fallback.
	vocab_n := 8192
	n_words := (vocab_n + 31) / 32
	mut mask_4096 := []u32{len: n_words}
	for tid := 0; tid < 4096; tid++ {
		mask_4096[tid >> 5] |= u32(1) << u32(tid & 31)
	}
	ns_4096 := grammar.extract_narrow_allowed_ids(mask_4096, vocab_n)
	assert ns_4096.use_narrow
	assert ns_4096.allowed_ids.len == 4096
	assert ns_4096.allowed_ids[0] == 0 && ns_4096.allowed_ids[4095] == 4095

	mut mask_4097 := mask_4096.clone()
	mask_4097[4096 >> 5] |= u32(1) << u32(4096 & 31)
	ns_4097 := grammar.extract_narrow_allowed_ids(mask_4097, vocab_n)
	assert !ns_4097.use_narrow
	assert ns_4097.allowed_ids.len == 0

	// Adversarial edge case: empty mask -> use_narrow false, argmax returns -1.
	empty_mask := []u32{len: n_words}
	ns_empty := grammar.extract_narrow_allowed_ids(empty_mask, vocab_n)
	assert !ns_empty.use_narrow
	empty_id, _ := grammar.narrow_sample_argmax([]f32{len: vocab_n}, ns_empty)
	assert empty_id == -1

	// 2. Direct GBNF narrow_allowed_ids + gather + FP64 softmax parity vs full-vocab bitmask.
	g := grammar.parse_gbnf('root ::= "true" | "false" | "null"') or { panic(err) }
	st0 := g.new_state()
	vocab := ['true', 'false', 'null', 'tru', 'fal', 'foo', 'bar', '<eos>', 't', 'f', 'n', '123']
	ns_gbnf := g.narrow_allowed_ids(st0, vocab, 7)
	assert ns_gbnf.use_narrow
	// Admissible at root: "true"(0), "false"(1), "null"(2), "tru"(3), "fal"(4), "t"(8), "f"(9), "n"(10)
	assert ns_gbnf.allowed_ids == [0, 1, 2, 3, 4, 8, 9, 10]

	// Build logits where a DISALLOWED token ("foo"=5) has a huge logit (+100.0) to prove
	// narrow gather never leaks disallowed tokens.
	logits := [f32(2.1), 1.4, -0.3, 0.9, 0.2, 100.0, 99.0, 50.0, -1.5, 0.5, -2.0, 88.0]
	gathered := grammar.narrow_gather_logits(logits, ns_gbnf.allowed_ids)
	assert gathered.len == ns_gbnf.allowed_ids.len
	assert gathered[0] == f32(2.1) && gathered[1] == f32(1.4)

	// Argmax parity + lowest-ID tie-break proof
	best_id, best_l := grammar.narrow_sample_argmax(logits, ns_gbnf)
	assert best_id == 0 && cgd_approx_eq(best_l, f32(2.1), f32(1e-6))
	tied_logits := [f32(1.0), 3.5, 3.5, 0.0, 0.0, 99.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
	tie_id, _ := grammar.narrow_sample_argmax(tied_logits, ns_gbnf)
	assert tie_id == 1

	// FP64 softmax + top_k + min_p + top_p parity against full-vocab bitmask reference
	temp := f32(0.75)
	top_p := f32(0.90)
	top_k := 5
	min_p := f32(0.05)
	// Reference full-vocab FP64 softmax over allowed set
	mut ref_ids := ns_gbnf.allowed_ids.clone()
	ref_ids.sort_with_compare(fn [logits] (a &int, b &int) int {
		if logits[*a] > logits[*b] {
			return -1
		}
		if logits[*a] < logits[*b] {
			return 1
		}
		return if *a < *b { -1 } else { 1 }
	})
	ref_ids = ref_ids[..top_k].clone()
	mut ref_max := f64(logits[ref_ids[0]]) / f64(temp)
	mut ref_exps := []f64{len: ref_ids.len}
	mut ref_sum := 0.0
	for i, tid in ref_ids {
		e := math.exp(f64(logits[tid]) / f64(temp) - ref_max)
		ref_exps[i] = e
		ref_sum += e
	}
	mut ref_probs := []f64{len: ref_ids.len}
	for i := 0; i < ref_ids.len; i++ {
		ref_probs[i] = ref_exps[i] / ref_sum
	}
	// Apply min_p then top_p to reference
	mut keep := 1
	for keep < ref_probs.len && ref_probs[keep] >= f64(min_p) * ref_probs[0] {
		keep++
	}
	ref_ids = ref_ids[..keep].clone()
	ref_probs = ref_probs[..keep].clone()
	mut cum := 0.0
	mut keep_p := 0
	for i := 0; i < ref_probs.len; i++ {
		cum += ref_probs[i]
		keep_p = i + 1
		if cum >= f64(top_p) {
			break
		}
	}
	ref_ids = ref_ids[..keep_p].clone()
	ref_probs = ref_probs[..keep_p].clone()
	mut renorm := 0.0
	for p in ref_probs {
		renorm += p
	}
	// Check exact parity across 20 quantile draws u01 in (0, 1)
	for step := 0; step < 20; step++ {
		u := (f64(step) + 0.5) / 20.0
		got_id, got_p := grammar.narrow_sample_softmax(logits, ns_gbnf, temp, top_p, top_k, min_p, u)
		mut acc := 0.0
		mut want_id := ref_ids[ref_ids.len - 1]
		mut want_p := ref_probs[ref_probs.len - 1] / renorm
		for i := 0; i < ref_ids.len; i++ {
			acc += ref_probs[i]
			if acc >= u * renorm {
				want_id = ref_ids[i]
				want_p = ref_probs[i] / renorm
				break
			}
		}
		assert got_id == want_id
		assert math.abs(got_p - want_p) < 1e-12
	}

	// Sabotage proof: corrupting a logit in the allowed set MUST change the narrow output.
	mut sabotaged := logits.clone()
	sabotaged[2] = 50.0 // boost "null"
	sab_id, _ := grammar.narrow_sample_argmax(sabotaged, ns_gbnf)
	assert sab_id == 2 && sab_id != best_id
}

// D3-14: DRY repetition sampler, penalty_last_n, text-keyed logit_bias,
// --force-sampling, model-card default sampling profiles, & 3-tier resilient EOS.
fn test_d3_14_dry_penalty_logit_bias_profiles_eos() {
	// 1. DRY repetition sampler mathematical formula proof:
	// History: [1, 2, 3, 4, 9, 1, 2, 3] -> suffix [1, 2, 3] (len 3) followed by 4.
	// With multiplier=0.8, base=1.75, allowed_length=2 -> penalty = 0.8 * 1.75^(3-2) = 1.4.
	mut logits := []f32{len: 16, init: f32(5.0)}
	hist := [1, 2, 3, 4, 9, 1, 2, 3]
	n_pen := policy.apply_dry_penalty(mut logits, hist, policy.DrySamplerConfig{
		multiplier:        0.8
		base:              1.75
		allowed_length:    2
		penalty_last_n:    64
		sequence_breakers: [9]
	})
	assert n_pen == 1
	expected_pen := f32(0.8 * 1.75)
	assert cgd_approx_eq(logits[4], f32(5.0) - expected_pen, f32(1e-5))
	assert cgd_approx_eq(logits[1], f32(5.0), f32(1e-6))

	// Adversarial edge case: sequence breaker blocks cross-boundary DRY match.
	mut logits_brk := []f32{len: 16, init: f32(5.0)}
	hist_brk := [1, 9, 3, 4, 7, 1, 9, 3] // breaker 9 splits suffix -> match_len = 1 < allowed_length(2)
	assert policy.apply_dry_penalty(mut logits_brk, hist_brk, policy.DrySamplerConfig{
		multiplier:        0.8
		base:              1.75
		allowed_length:    2
		penalty_last_n:    64
		sequence_breakers: [9]
	}) == 0
	assert cgd_approx_eq(logits_brk[4], f32(5.0), f32(1e-6))

	// Sabotage / negative control: multiplier == 0 is a no-op.
	mut logits_off := []f32{len: 16, init: f32(5.0)}
	assert policy.apply_dry_penalty(mut logits_off, hist, policy.DrySamplerConfig{
		multiplier:     0.0
		base:           1.75
		allowed_length: 2
		penalty_last_n: 64
	}) == 0
	assert cgd_approx_eq(logits_off[4], f32(5.0), f32(1e-6))

	// 2. penalty_last_n windowing proof: token 1 outside last-3 window MUST NOT be penalized.
	mut w_logits := [f32(2.0), 2.0, -2.0, 2.0, 2.0]
	w_hist := [1, 1, 1, 2, 3, 3]
	touched := policy.apply_windowed_penalties(mut w_logits, w_hist, 3, f32(2.0), f32(0.5), f32(0.25))
	assert touched == 2 // only tokens 2 and 3 are in last 3 tokens
	assert cgd_approx_eq(w_logits[1], f32(2.0), f32(1e-6)) // outside window -> untouched
	// token 2: negative logit -2.0 * 2.0 - 0.5*1 - 0.25 = -4.75
	assert cgd_approx_eq(w_logits[2], f32(-4.75), f32(1e-5))
	// token 3: positive logit 2.0 / 2.0 - 0.5*2 - 0.25 = -0.25
	assert cgd_approx_eq(w_logits[3], f32(-0.25), f32(1e-5))

	// 3. Text-keyed & integer-keyed logit_bias resolution + clamping.
	vocab := ['hello', 'world', '<|im_end|>', 'Sorry', '!', '<|endoftext|>']
	raw_bias := {
		'1':          f32(12.5)
		'<|im_end|>': f32(-250.0) // clamped to -100
		'Sorry':      f32(-4.5)
		'hello!':     f32(-1.25) // multi-token decomposition -> tokens 0 and 4
	}
	resolved := policy.resolve_text_logit_bias(raw_bias, vocab, f32(100.0))
	assert resolved.len == 5
	mut b_logits := []f32{len: vocab.len, init: f32(0.0)}
	policy.apply_resolved_logit_bias(mut b_logits, resolved)
	assert cgd_approx_eq(b_logits[0], f32(-1.25), f32(1e-6))
	assert cgd_approx_eq(b_logits[1], f32(12.5), f32(1e-6))
	assert cgd_approx_eq(b_logits[2], f32(-100.0), f32(1e-6))
	assert cgd_approx_eq(b_logits[3], f32(-4.5), f32(1e-6))
	assert cgd_approx_eq(b_logits[4], f32(-1.25), f32(1e-6))

	// 4. Model-card default sampling profiles & --force-sampling override.
	qwen_prof := contracts.model_card_default_sampling('Qwen4-35B-A3B-Instruct')
	assert qwen_prof.family == 'qwen'
	assert cgd_approx_eq(qwen_prof.params.temperature, f32(0.6), f32(1e-5))
	assert qwen_prof.params.top_k == 20
	gemma_prof := contracts.model_card_default_sampling('gemma-4-27b-it')
	assert gemma_prof.family == 'gemma' && gemma_prof.params.top_k == 64

	// Request overrides only temperature; top_k/top_p inherit from model card.
	eff_normal := contracts.resolve_effective_sampling(policy.SamplerParams{
		temperature: 0.2
		top_p:       0.5
		top_k:       99
	}, true, false, false, false, 'Qwen4-35B', false, policy.SamplerParams{})
	assert cgd_approx_eq(eff_normal.temperature, f32(0.2), f32(1e-5))
	assert eff_normal.top_k == 20
	assert cgd_approx_eq(eff_normal.top_p, f32(0.95), f32(1e-5))

	// --force-sampling overrides client temperature & top_k unconditionally.
	eff_forced := contracts.resolve_effective_sampling(policy.SamplerParams{
		temperature: 1.9
		top_k:       200
	}, true, true, true, true, 'Qwen4-35B', true, policy.SamplerParams{
		temperature: 0.0
		top_p:       1.0
		top_k:       1
		min_p:       0.0
	})
	assert cgd_approx_eq(eff_forced.temperature, f32(0.0), f32(1e-6))
	assert eff_forced.top_k == 1

	// 5. 3-tier resilient EOS resolution.
	eos_t1 := contracts.resolve_eos_tokens_3tier([2, 2, -1, 999], [5], vocab, vocab.len)
	assert eos_t1.tier == 1 && eos_t1.source == 'generation_config' && eos_t1.eos_ids == [2]

	eos_t2 := contracts.resolve_eos_tokens_3tier([-1, 999], [5, 2], vocab, vocab.len)
	assert eos_t2.tier == 2 && eos_t2.source == 'config' && eos_t2.eos_ids == [5, 2]

	eos_t3 := contracts.resolve_eos_tokens_3tier([], [], vocab, vocab.len)
	assert eos_t3.tier == 3 && eos_t3.source == 'vocab_sentinel_probe' && eos_t3.eos_ids == [
		2,
		5,
	]

	// Adversarial edge case: no EOS anywhere -> tier 0, empty list.
	eos_none := contracts.resolve_eos_tokens_3tier([], [], ['a', 'b'], 2)
	assert eos_none.tier == 0 && eos_none.eos_ids.len == 0
}

fn test_d3_15_multi_family_wire_dialect_translators() {
	// Verify all 15 wire dialects translate into canonical Qwen markup and parse cleanly via StreamParser.
	cases := [
		['qwen',
			'<think>plan</think><tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>',
			'get_weather', 'Paris'],
		['dsml',
			'<｜DSML｜function_calls><｜DSML｜invoke name="get_weather"><｜DSML｜parameter name="city">Tokyo</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>',
			'get_weather', 'Tokyo'],
		['ernie',
			'<thought>ernie step</thought><tool_call>{"name":"search","arguments":{"q":"rust"}}</tool_call>',
			'search', 'rust'],
		['hy4', '<tool_calls><invoke name="calc">{"expr":"2+2"}</invoke></tool_calls>', 'calc',
			'2+2'],
		['atem_gemma', '<|thought|>gemma plan<|/thought|>call:lookup{id:"42"}', 'lookup', '42'],
		['pipe_tool',
			'<reasoning>step</reasoning><|tool_call|>{"name":"ping","arguments":{"host":"example"}}<|/tool_call|>',
			'ping', 'example'],
		['ling32', '<|think|>ling<|/think|><|call|>fetch({"url":"https://example.com"})<|/call|>',
			'fetch', 'https://example.com'],
		['xtml',
			'<xtml:think>xt</xtml:think><xtml:sideband>meta:1</xtml:sideband><xtml:call name="run">{"cmd":"ls"}</xtml:call>',
			'run', 'ls'],
		['muse', '<muse_think>mt</muse_think><muse_tool name="edit">{"file":"a.v"}</muse_tool>',
			'edit', 'a.v'],
		['mimo',
			'<mimo_think>mm</mimo_think><mimo_call>{"name":"stat","arguments":{"path":"tmp"}}</mimo_call>',
			'stat', 'tmp'],
		['mistral', '[THINK]mis[/THINK][TOOL_CALLS][{"name":"weather","arguments":{"city":"Oslo"}}]',
			'weather', 'Oslo'],
		['xml_attr', '<call name="grep" pattern="TODO" />', 'grep', 'TODO'],
		['argkey', '<tool name="read"><arg key="file">README.md</arg></tool>', 'read', 'README.md'],
		['channel_json',
			'<|channel|>analysis<|message|>plan<|end|><|channel|>commentary to=functions.deploy<|message|>{"env":"staging"}<|call|>',
			'deploy', 'staging'],
		['pythonic', '[sum_nums(a="10", b="20")]', 'sum_nums', '10'],
	]
	for c in cases {
		d_name := c[0]
		raw := c[1]
		want_fn := c[2]
		want_val := c[3]
		d := parser.parse_wire_dialect(d_name)
		// Auto-detect must agree for all non-qwen distinct wire formats
		if d_name != 'qwen' {
			assert parser.detect_wire_dialect(raw) == d, 'auto-detect mismatch for ${d_name}'
		}
		deltas, tr := parser.parse_with_wire_dialect(raw, .auto_detect, true)
		assert tr.translated_calls >= 1, 'expected translated call for ${d_name}'
		if d_name == 'xtml' {
			assert tr.sideband == ['meta:1']
		}
		mut found := false
		for dl in deltas {
			if tc := dl.tool_call {
				if tc.name == want_fn {
					for _, v in tc.args {
						if v == want_val {
							found = true
						}
					}
				}
			}
		}
		assert found, 'failed to extract tool ${want_fn} (${want_val}) for dialect ${d_name}'
	}

	// Adversarial / sabotage proof: malformed unclosed dialect tags must NOT panic or fabricate tool calls.
	bad_deltas, bad_tr := parser.parse_with_wire_dialect('<｜DSML｜invoke name="broken"><｜DSML｜parameter name="x">unclosed',
		.dsml, true)
	assert bad_tr.translated_calls == 0
	for dl in bad_deltas {
		assert dl.tool_call == none
	}

	// Mistral Tekken v15: single, [CALL_ID], parallel calls, nested/string braces, legacy + trailing text, and unclosed sabotage.
	v15_single := '[THINK]check weather[/THINK][TOOL_CALLS]get_weather[ARGS]{"location": "Tokyo"}'
	v15_deltas, v15_tr := parser.parse_with_wire_dialect(v15_single, .auto_detect, true)
	assert v15_tr.dialect == .mistral
	assert v15_tr.translated_calls == 1
	mut v15_r := ''
	mut v15_c := ''
	mut v15_calls := []parser.ParsedToolCall{}
	for dl in v15_deltas {
		v15_r += dl.reasoning
		v15_c += dl.content
		if tc := dl.tool_call {
			v15_calls << tc
		}
	}
	assert v15_r == 'check weather'
	assert v15_c == ''
	assert v15_calls.len == 1
	assert v15_calls[0].name == 'get_weather'
	assert v15_calls[0].args['location'] == 'Tokyo'

	v15_par := '[THINK]both[/THINK][TOOL_CALLS]get_weather[CALL_ID]id_1[ARGS]{"location":"Tokyo","note":"} [TOOL_CALLS]"}[TOOL_CALLS]get_time[CALL_ID]id_2[ARGS]{"tz":"Asia/Tokyo"} done'
	par_deltas, par_tr := parser.parse_with_wire_dialect(v15_par, .mistral, true)
	assert par_tr.translated_calls == 2
	mut par_c := ''
	mut par_calls := []parser.ParsedToolCall{}
	for dl in par_deltas {
		par_c += dl.content
		if tc := dl.tool_call {
			par_calls << tc
		}
	}
	assert par_c == ' done'
	assert par_calls.len == 2
	assert par_calls[0].name == 'get_weather'
	assert par_calls[0].args['location'] == 'Tokyo'
	assert par_calls[0].args['note'] == '} [TOOL_CALLS]'
	assert par_calls[1].name == 'get_time'
	assert par_calls[1].args['tz'] == 'Asia/Tokyo'

	leg_tail := '[TOOL_CALLS][{"name":"ping","arguments":{"host":"local"}}] tail'
	leg_deltas, leg_tr := parser.parse_with_wire_dialect(leg_tail, .mistral, true)
	assert leg_tr.translated_calls == 1
	mut leg_c := ''
	mut leg_calls := []parser.ParsedToolCall{}
	for dl in leg_deltas {
		leg_c += dl.content
		if tc := dl.tool_call {
			leg_calls << tc
		}
	}
	assert leg_c == ' tail'
	assert leg_calls.len == 1 && leg_calls[0].name == 'ping' && leg_calls[0].args['host'] == 'local'

	v15_bad, v15_bad_tr := parser.parse_with_wire_dialect('[TOOL_CALLS]broken[ARGS]{"location":"unclosed',
		.mistral, true)
	assert v15_bad_tr.translated_calls == 0
	for dl in v15_bad {
		assert dl.tool_call == none
	}
}

fn test_d3_16_quorum2_consensus_bash_canon_escape_audit_sandbox() {
	// 1. Bash canonicalization invariant: equivalent shell forms canonicalize identically.
	c1 := consensus.canonicalize_bash_command('cd . && ls   -l  -a  /tmp ;')
	c2 := consensus.canonicalize_bash_command('ls -al /tmp')
	assert c1 == c2, 'expected `${c1}` == `${c2}`'
	c3 := consensus.canonicalize_bash_command('echo "a b|c" | grep -i -n foo')
	assert c3 == "echo 'a b|c' | grep -in foo", 'got `${c3}`'

	// 2. Quorum-2 semantic consensus proof: 2 semantically identical samples beat 1 higher-logprob outlier.
	samples := [
		consensus.QuorumSample{
			index:       0
			text:        ''
			tool_calls:  [parser.ParsedToolCall{
				name: 'bash'
				args: {
					'command': 'cd . && ls -l -a /tmp;'
				}
			}]
			logprob_sum: -5.0
		},
		consensus.QuorumSample{
			index:       1
			text:        'outlier answer'
			logprob_sum: -0.5 // higher logprob, but singleton!
		},
		consensus.QuorumSample{
			index:       2
			text:        ''
			tool_calls:  [parser.ParsedToolCall{
				name: 'bash'
				args: {
					'command': 'ls -al /tmp'
				}
			}]
			logprob_sum: -3.0
		},
	]
	qres := consensus.select_quorum2_consensus(samples)
	assert qres.quorum_reached && qres.agreement_count == 2 && qres.selected_index == 2

	// Disagreement fallback proof: picks highest-logprob non-hollow sample with quorum_reached=false.
	disagree := [
		consensus.QuorumSample{ index: 0, text: '', logprob_sum: -0.1 }, // hollow penalized
		consensus.QuorumSample{ index: 1, text: 'alpha', logprob_sum: -2.0 },
		consensus.QuorumSample{ index: 2, text: 'beta', logprob_sum: -1.0 },
	]
	qfall := consensus.select_quorum2_consensus(disagree)
	assert !qfall.quorum_reached && qfall.selected_index == 2 && qfall.selected_text == 'beta'

	// 3. Anti-loop stuck escape state machine proof.
	mut esc := consensus.StuckEscapeState{}
	assert consensus.check_stuck_escape(mut esc, 'grep:foo').action == .continue_ok
	assert consensus.check_stuck_escape(mut esc, 'grep:foo').action == .continue_ok
	v3 := consensus.check_stuck_escape(mut esc, 'grep:foo')
	assert v3.action == .inject_escape_nudge && v3.repeat_count == 3 && v3.nudge_prompt.len > 0
	assert consensus.check_stuck_escape(mut esc, 'grep:foo').action == .inject_escape_nudge
	v5 := consensus.check_stuck_escape(mut esc, 'grep:foo')
	assert v5.action == .force_abort_loop && v5.repeat_count == 5

	// 4. Pre-submit audit gate sabotage proof.
	ok_aud := consensus.audit_before_submit('Clean answer.', [parser.ParsedToolCall{
		name: 'read'
		args: {
			'path': 'a.v'
		}
	}], true)
	assert ok_aud.passed && ok_aud.failures.len == 0

	bad_aud := consensus.audit_before_submit('<think>unclosed ```code ghp_secret123', [
		parser.ParsedToolCall{
			name: ''
			args: {
				'cfg': '{bad_json'
			}
		},
	], true)
	assert !bad_aud.passed
	assert 'unclosed_think_tag' in bad_aud.failures
	assert 'unclosed_code_fence' in bad_aud.failures
	assert 'empty_tool_name_0' in bad_aud.failures
	assert 'malformed_tool_json_0_cfg' in bad_aud.failures

	hollow_aud := consensus.audit_before_submit('   ', [], true)
	assert !hollow_aud.passed && 'hollow_completion' in hollow_aud.failures
}

// =========================================================================
// AdaptiveThink Elastic Tier Ladder & Clean Auto KV
// Prefix Preservation, Chosen-Token NLL w/ in_cand Guard, Auto-Answer-Max,
// Rejected-Optimization Guardrails)
// =========================================================================

fn test_w5_01_adaptive_think_tier_ladder_and_warn1_cutoff() {
	// 1. Default 4-tier ladder & thresholds
	def_cfg := policy.AdaptiveThinkConfig{}
	assert def_cfg.tier_count == 4
	assert def_cfg.tiers == [2048, 4096, 12288, 32768]!
	assert def_cfg.warn1_pct == 60 && def_cfg.warn1_max == 32768 && def_cfg.warn2_pct == 85
	assert cgd_approx_eq(def_cfg.conf_thr, f32(0.38), f32(1e-6))
	assert cgd_approx_eq(def_cfg.nll_thr, f32(0.70), f32(1e-6))
	assert def_cfg.cue_thr == 2

	// 2. Starts at tiers[0] (2048) and promotes mid-stream strictly before warn1
	//    on each of the three uncertainty signals without resetting KV cache.
	mut ctrl := policy.new_thinking_budget_controller(0, 'auto', f32(-1.0), true)
	assert ctrl.adaptive_enabled
	assert ctrl.auto_tier == 0 && ctrl.budget_tokens == 2048
	assert ctrl.adaptive.warn1_threshold() == 1228 // 60% of 2048
	assert ctrl.adaptive.warn2_threshold() == 1740 // 85% of 2048

	// Signal A: low confidence (conf < 0.38) promotes tier 0 -> 1 (4096)
	act1 := ctrl.observe_token_with_signals('normal', true, f32(0.25), true, f32(0.2), true)
	assert act1 == .continue_gen
	assert ctrl.auto_tier == 1 && ctrl.budget_tokens == 4096
	assert ctrl.adaptive.promotions == 1 && ctrl.adaptive.kv_reset_count == 0

	// Signal B: high chosen-token NLL (chosen_nll > 0.70) promotes tier 1 -> 2 (12288)
	act2 := ctrl.observe_token_with_signals('normal', true, f32(0.85), true, f32(1.15), true)
	assert act2 == .continue_gen
	assert ctrl.auto_tier == 2 && ctrl.budget_tokens == 12288
	assert ctrl.adaptive.promotions == 2 && ctrl.adaptive.kv_reset_count == 0

	// Signal C: backtrack cues require cue_thr (2) cues before promoting tier 2 -> 3 (32768)
	act3a := ctrl.observe_token_with_signals('hmm, interesting', true, f32(0.90), true, f32(0.10), true)
	assert act3a == .continue_gen
	assert ctrl.auto_tier == 2 && ctrl.adaptive.cue_count == 1 // 1 cue < cue_thr=2: no promotion yet
	act3b := ctrl.observe_token_with_signals('let me reconsider this', true, f32(0.90), true, f32(0.10), true)
	assert act3b == .continue_gen
	assert ctrl.auto_tier == 3 && ctrl.budget_tokens == 32768
	assert ctrl.adaptive.promotions == 3 && ctrl.adaptive.kv_reset_count == 0

	// 3. Sabotage proof: promotion MUST stop once think_tokens >= warn1 (or warned_1 == true).
	mut st_cut := policy.new_thinking_budget_controller(0, 'auto', f32(-1.0), true)
	// Advance cleanly with high confidence / low NLL up to warn1 (1228 tokens)
	mut warn1_fired_at := -1
	for i in 1 .. 1229 {
		a := st_cut.observe_token_with_signals('step', true, f32(0.95), true, f32(0.05), true)
		if a == .inject_soft_warn {
			warn1_fired_at = i
		}
	}
	assert warn1_fired_at == 1228
	assert st_cut.warned_1 && st_cut.auto_tier == 0 && st_cut.budget_tokens == 2048
	assert st_cut.first_forced_at == 1227 // 0-based index of warn1

	// Adversarial post-warn1 bombardment: extreme low conf, extreme high NLL, and repeated cues
	// MUST NOT promote tier after warn1 has been reached.
	_ = st_cut.observe_token_with_signals('wait actually hmm let me reconsider', false, f32(0.01), true, f32(5.0), true)
	_ = st_cut.observe_token_with_signals('wait actually hmm let me reconsider', false, f32(0.01), true, f32(5.0), true)
	assert st_cut.auto_tier == 0 && st_cut.budget_tokens == 2048 && st_cut.adaptive.promotions == 0

	// 4. warn1_max cap verification when tier budget exceeds warn1_max
	mut capped_st := policy.new_adaptive_think_state(policy.AdaptiveThinkConfig{
		tiers:      [100000, 100000, 100000, 100000]!
		tier_count: 4
		warn1_pct:  60
		warn1_max:  32768
		warn2_pct:  85
	}, 0)
	assert capped_st.warn1_threshold() == 32768 // capped by warn1_max instead of 60000
}

fn test_w5_02_chosen_token_nll_in_cand_guard_and_auto_answer_max() {
	// 1. Exact numerically stable log-sum-exp chosen-token NLL math
	// Uniform 4 candidates -> NLL = ln(4) ≈ 1.386294
	nll_unif, ok_unif := policy.compute_chosen_token_nll(f32(0.0), [f32(0.0), 0.0, 0.0, 0.0], true)
	assert ok_unif && cgd_approx_eq(nll_unif, f32(math.log(4.0)), f32(1e-5))

	// Extreme large logits [1000.0, 999.0] -> must not overflow exp(), NLL = ln(1 + e^-1) ≈ 0.3132617
	nll_big, ok_big := policy.compute_chosen_token_nll(f32(1000.0), [f32(1000.0), 999.0], true)
	assert ok_big && cgd_approx_eq(nll_big, f32(math.log(1.0 + math.exp(-1.0))), f32(1e-5))

	// 2. Sabotage proofs: out-of-shortlist (`in_cand == false`), NaN, Inf, and empty shortlist
	//    MUST return (0.0, false) and NEVER emit Inf/NaN or falsely promote AdaptiveThinkState.
	nll_out, ok_out := policy.compute_chosen_token_nll(f32(-999.0), [f32(10.0), 9.0], false)
	assert !ok_out && nll_out == f32(0.0) && !math.is_nan(f64(nll_out)) && !math.is_inf(f64(nll_out), 0)

	nan_f32 := f32(math.nan())
	inf_f32 := f32(math.inf(1))
	nll_nan, ok_nan := policy.compute_chosen_token_nll(nan_f32, [f32(1.0), 2.0], true)
	assert !ok_nan && nll_nan == f32(0.0)
	nll_inf_cand, ok_inf_cand := policy.compute_chosen_token_nll(f32(1.0), [f32(1.0), inf_f32], true)
	assert !ok_inf_cand && nll_inf_cand == f32(0.0)
	nll_empty, ok_empty := policy.compute_chosen_token_nll(f32(1.0), []f32{}, true)
	assert !ok_empty && nll_empty == f32(0.0)

	// Feed invalid (out-of-cand) NLL into AdaptiveThinkState -> must NOT trigger false promotion
	mut adapt := policy.new_adaptive_think_state(policy.AdaptiveThinkConfig{}, 0)
	assert !adapt.observe_signals(10, false, 'plain', f32(0.95), true, f32(99.0), false)
	assert adapt.tier_idx == 0 && !adapt.last_nll_valid

	// 3. Clean Auto KV prefix preservation gate `should_keep_decoded_stream`
	assert policy.should_keep_decoded_stream(-1, 'stop')
	assert policy.should_keep_decoded_stream(-1, 'tool_calls')
	assert !policy.should_keep_decoded_stream(0, 'stop') // forced at token 0 blocks KV overwrite
	assert !policy.should_keep_decoded_stream(42, 'stop') // forced mid-stream blocks KV overwrite
	assert !policy.should_keep_decoded_stream(-1, 'length') // length truncation blocks KV overwrite
	assert !policy.should_keep_decoded_stream(10, 'length') // both forced and length

	// 4. Soft-wrap prompt includes general tool-call wrap ("or the next tool call")
	mut wctrl := policy.new_thinking_budget_controller(0, 'auto', f32(-1.0), true)
	wctrl.warned_1 = true
	assert wctrl.soft_warn_text().contains('or the next tool call')
	assert wctrl.soft_warn_text().contains('60%')
	wctrl.warned_2 = true
	assert wctrl.soft_warn_text().contains('or the next tool call')
	assert wctrl.soft_warn_text().contains('85%')

	// 5. Patch 0078 (fix-auto-answer-max) sabotage proof:
	//    thinking_budget = max_tokens - answer_reserve, while an early-ending think phase
	//    retains the FULL remaining `max_tokens - think_tokens_used` (NEVER clamped to answer_reserve).
	think_b := policy.compute_auto_thinking_budget(4096, 512)
	assert think_b == 3584
	early_answer_limit := contracts.effective_answer_token_limit(4096, 120)
	assert early_answer_limit == 3976 // NOT clamped to 512!
	assert early_answer_limit > 512

	// 6. Rejected-optimization guardrails:
	//    answer_temp uniform/unset (-1.0 or 1.0) and DRAFT_CONFIDENCE unset.
	def_tb := policy.ThinkingBudgetConfig{}
	assert def_tb.answer_temperature == f32(-1.0)
	mut uniform_ctrl := policy.new_thinking_budget_controller_from_config(def_tb, false)
	assert cgd_approx_eq(uniform_ctrl.effective_temperature(f32(1.0)), f32(1.0), f32(1e-6))
	assert contracts.verify_rejected_optimizations_off(def_tb.answer_temperature, '')
	assert contracts.verify_rejected_optimizations_off(f32(1.0), '')
	// Sabotage: lowered answer_temp or non-empty DRAFT_CONFIDENCE must trip guardrail.
	assert !contracts.verify_rejected_optimizations_off(f32(0.2), '')
	assert !contracts.verify_rejected_optimizations_off(f32(-1.0), '0.85')
}

fn test_quorum_consensus_litellm_guard_gaps() {
	// 1. truncation_artifact exemption: trailing-only U+FFFD with finish_reason == 'length'.
	assert consensus.is_truncation_artifact_only('hello world\xef\xbf\xbd', 'length')
	assert !consensus.is_truncation_artifact_only('hello world\xef\xbf\xbd', 'stop')
	assert !consensus.is_truncation_artifact_only('he\xef\xbf\xbdllo\xef\xbf\xbd', 'length')

	res_len := consensus.audit_before_submit_with_reason('hello world\xef\xbf\xbd', [], true, 'length')
	assert res_len.passed
	res_stop := consensus.audit_before_submit_with_reason('hello world\xef\xbf\xbd', [], true, 'stop')
	assert !res_stop.passed
	assert 'utf8_replacement_char' in res_stop.failures

	// 2. Fenced code blocks mask scaffold canary markers; outside fences [Agent Loop Hardstop] is caught.
	mut ic_fence := consensus.new_stream_integrity_checker()
	assert ic_fence.feed('Here is an example:\n```\n[Agent Loop Hardstop]\n[Thinking budget]\n```\nDone.').len == 0
	mut ic_leak := consensus.new_stream_integrity_checker()
	leaks := ic_leak.feed_with_reason('Oops [Agent Loop Hardstop] leaked\xef\xbf\xbd', 'length')
	assert 'esv_scaffold_marker:[Agent Loop Hardstop]' in leaks
	assert 'utf8_replacement_char' !in leaks

	// 3. SessionGrowthTracker: 512-session LRU, 2-turn warmup median, 8000-token gate, 3.0x over 4 turns.
	mut tracker := consensus.new_session_growth_tracker()
	assert !tracker.record_turn('sess-a', 2000)
	assert !tracker.record_turn('sess-a', 4000) // warmup median = 3000
	assert !tracker.record_turn('sess-a', 9500) // only turn 3 (< 4)
	assert tracker.record_turn('sess-a', 9500) // turn 4, >= 8000, >= 3.0 * 3000 = 9000
	// Below 8000 gate does not fire even if >3x.
	assert !tracker.record_turn('sess-b', 1000)
	assert !tracker.record_turn('sess-b', 1000)
	assert !tracker.record_turn('sess-b', 5000)
	assert !tracker.record_turn('sess-b', 5000)
	// LRU cap at 512 sessions.
	for i := 0; i < 520; i++ {
		_ = tracker.record_turn('lru-${i}', 1000)
	}
	assert tracker.sessions.len <= 512

	// 4. GuardReceipt JSONL formatting.
	line := consensus.format_guard_receipt_jsonl(consensus.GuardReceipt{
		ts_ms:      1700000000000
		guard:      'session_growth'
		action:     'warn'
		session_id: 'sess-a'
		reason:     'spiral_suspect'
		detail:     'tokens=9500 "quoted"'
	})
	assert line.starts_with('{"ts_ms":1700000000000,')
	assert line.contains('"guard":"session_growth"')
	assert line.contains('"detail":"tokens=9500 \\"quoted\\""')
	assert line.ends_with('}')
}

fn test_fix_wave_d_translate_mistral_safety_and_json_args() {
	// #26a: [THINK]/[/THINK] is replaced ONLY outside [ARGS]{...} JSON.
	raw := '[THINK]plan[/THINK][TOOL_CALLS]echo[ARGS]{"msg":"keep [THINK]literal[/THINK]"} after [THINK]more[/THINK]'
	tr := parser.translate_wire_dialect(raw, .mistral)
	assert tr.translated_calls == 1
	assert tr.canonical_text.starts_with('<think>plan</think><tool_call>')
	assert tr.canonical_text.contains('"msg":"keep [THINK]literal[/THINK]"')
	assert tr.canonical_text.ends_with(' after <think>more</think>')

	// #26b: Legacy [TOOL_CALLS][{...}] uses json_str() for object arguments (valid JSON) and preserves [THINK] inside args.
	leg := '[THINK]leg[/THINK][TOOL_CALLS][{"name":"cfg","arguments":{"n":3,"note":"[THINK]x[/THINK]","ok":true}}]'
	leg_tr := parser.translate_wire_dialect(leg, .mistral)
	assert leg_tr.translated_calls == 1
	assert leg_tr.canonical_text.starts_with('<think>leg</think>')
	assert leg_tr.canonical_text.contains('"arguments":{"n":3,"note":"[THINK]x[/THINK]","ok":true}')
	leg_deltas, _ := parser.parse_with_wire_dialect(leg, .mistral, true)
	mut leg_calls := []parser.ParsedToolCall{}
	for dl in leg_deltas {
		if tc := dl.tool_call {
			leg_calls << tc
		}
	}
	assert leg_calls.len == 1
	assert leg_calls[0].args['n'] == '3'
	assert leg_calls[0].args['note'] == '[THINK]x[/THINK]'
	assert leg_calls[0].args['ok'] == 'true'

	// #26c: Truncated [ARGS]{...} at EOF does NOT rewrite [THINK] or extract inner [TOOL_CALLS].
	trunc := '[TOOL_CALLS]outer[ARGS]{"note":"[THINK]raw[/THINK]","inner":"[TOOL_CALLS]evil[ARGS]{\\"a\\":1}"'
	trunc_tr := parser.translate_wire_dialect(trunc, .mistral)
	assert trunc_tr.translated_calls == 0
	assert trunc_tr.canonical_text == trunc
}

fn strip_bled_for_test(raw_name string, known_names []string) string {
	clean, _ := parser.split_bled_call_id_suffix(raw_name, known_names)
	return clean
}

fn test_strip_bled_call_id_suffix_and_repair_tool_call() {
	known := ['inspect_result', 'analyze_image_region', 'run_diffusion_edit']
	// Live-prod Tekken v15 dropped-[CALL_ID] + 1-token glue + compact/chatcmpl IDs.
	assert strip_bled_for_test('inspect_resultorec00000019', known) == 'inspect_result'
	assert strip_bled_for_test('analyze_image_regionorec00000020', known) == 'analyze_image_region'
	assert strip_bled_for_test('run_diffusion_editorec00000023', known) == 'run_diffusion_edit'
	assert strip_bled_for_test('inspect_resultc00000019', known) == 'inspect_result'
	assert strip_bled_for_test('inspect_result_edcall_chatcmpl-26_0', known) == 'inspect_result'
	assert strip_bled_for_test('run_diffusion_edit-yetcall_chatcmpl-21_0', known) == 'run_diffusion_edit'
	assert strip_bled_for_test('inspect_result_call_12345', known) == 'inspect_result'

	// Negative controls MUST fail closed (unchanged).
	assert strip_bled_for_test('delete_database', known) == 'delete_database'
	assert strip_bled_for_test('delete_databaseorec00000019', known) == 'delete_databaseorec00000019'
	assert strip_bled_for_test('shell_exec_call_chatcmpl-1_0', known) == 'shell_exec_call_chatcmpl-1_0'
	assert strip_bled_for_test('inspect_resultore', known) == 'inspect_resultore'
	assert strip_bled_for_test('inspect_result_c12', known) == 'inspect_result_c12'
	assert strip_bled_for_test('inspect_resultlonggluec00000019', known) == 'inspect_resultlonggluec00000019'
	assert strip_bled_for_test('inspect_result_too_long_glue_suffix_call_chatcmpl-1_0',
		known) == 'inspect_result_too_long_glue_suffix_call_chatcmpl-1_0'

	// repair_tool_call recovers empty-arg bled calls without needing schema-key inference.
	offered := [
		tokenizer.ChatTool{
			function: tokenizer.ChatToolFunction{
				name:       'inspect_result'
				parameters: '{"type":"object","properties":{}}'
			}
		},
		tokenizer.ChatTool{
			function: tokenizer.ChatToolFunction{
				name:       'run_diffusion_edit'
				parameters: '{"type":"object","properties":{"prompt":{"type":"string"}}}'
			}
		},
	]
	rep := parser.repair_tool_call(parser.ParsedToolCall{
		name: 'inspect_resultorec00000019'
		args: map[string]string{}
	}, offered, []string{})
	assert rep.repaired && rep.name == 'inspect_result' && rep.reason == 'bled_call_id_stripped'

	rej := parser.repair_tool_call(parser.ParsedToolCall{
		name: 'delete_databaseorec00000019'
		args: map[string]string{}
	}, offered, []string{})
	assert !rej.repaired && rej.name == 'delete_databaseorec00000019'

	// Live-prod `_yu00000011` / `_yu00000013` generic separator + alnum-digit ID suffix recovery.
	yu1_name, yu1_id := parser.split_bled_call_id_suffix('run_diffusion_edit_yu00000011', known)
	assert yu1_name == 'run_diffusion_edit' && yu1_id == 'yu00000011'
	yu2_name, yu2_id := parser.split_bled_call_id_suffix('inspect_result_yu00000013', known)
	assert yu2_name == 'inspect_result' && yu2_id == 'yu00000013'
	assert strip_bled_for_test('run_diffusion_edit_yu00000011', known) == 'run_diffusion_edit'
	assert strip_bled_for_test('inspect_result_yu00000013', known) == 'inspect_result'
	// Without separator, short prefix (<=4 letters) + digits still splits cleanly.
	yu3_name, yu3_id := parser.split_bled_call_id_suffix('inspect_resultyu00000013', known)
	assert yu3_name == 'inspect_result' && yu3_id == 'yu00000013'
	// Existing `orec00000019` forms also return extracted call ID.
	or1_name, or1_id := parser.split_bled_call_id_suffix('inspect_resultorec00000019', known)
	assert or1_name == 'inspect_result' && or1_id == 'c00000019'
	or2_name, or2_id := parser.split_bled_call_id_suffix('analyze_image_regionorec00000020', known)
	assert or2_name == 'analyze_image_region' && or2_id == 'c00000020'
	or3_name, or3_id := parser.split_bled_call_id_suffix('run_diffusion_editorec00000023', known)
	assert or3_name == 'run_diffusion_edit' && or3_id == 'c00000023'

	// Longest-prefix disambiguation (`foo` vs `foo_bar` on `foo_bar_yu00000011`).
	lp_name, lp_id := parser.split_bled_call_id_suffix('foo_bar_yu00000011', ['foo', 'foo_bar'])
	assert lp_name == 'foo_bar' && lp_id == 'yu00000011'

	// Fail-closed negative controls: unknown prefix or pure-alpha suffix with zero digits.
	uf_name, uf_id := parser.split_bled_call_id_suffix('unknown_foo_yu00000011', known)
	assert uf_name == 'unknown_foo_yu00000011' && uf_id == ''
	ex_name, ex_id := parser.split_bled_call_id_suffix('run_diffusion_edit_extra', known)
	assert ex_name == 'run_diffusion_edit_extra' && ex_id == ''
	mg_name, mg_id := parser.split_bled_call_id_suffix('run_diffusion_edit_magic', known)
	assert mg_name == 'run_diffusion_edit_magic' && mg_id == ''

	rep_yu := parser.repair_tool_call(parser.ParsedToolCall{
		name: 'run_diffusion_edit_yu00000011'
		args: {
			'prompt': 'fix'
		}
	}, offered, []string{})
	assert rep_yu.repaired && rep_yu.name == 'run_diffusion_edit'
	assert rep_yu.call_id == 'yu00000011' && rep_yu.reason == 'bled_call_id_stripped'
}
