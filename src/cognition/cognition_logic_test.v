// Cognition logic tests: xgrammar cache, factorspec, loop router/CD,
// sampler params, thinking budget, output loop guard, GBNF, call repair.
module cognition

import json2
import math
import tokenizer

fn cl_approx_eq(a f32, b f32, eps f32) bool {
	return math.abs(f64(a) - f64(b)) <= f64(eps)
}

// ===== xgrammar_cache.v =====

fn test_xgrammar_cache_put_get_lru_and_clear() {
	// Non-positive capacity defaults to 512
	def_cache := new_cross_grammar_mask_cache(0)
	assert def_cache.max_entries == 512

	mut c := new_cross_grammar_mask_cache(3)

	// Empty key put is ignored
	c.put('', [u32(1)])
	assert c.entries.len == 0

	// Initial miss increments miss counter
	assert c.get('k1') == none
	h0, m0 := c.stats()
	assert h0 == 0 && m0 == 1

	// Put 3 entries at capacity
	c.put('k1', [u32(0b0001)])
	c.put('k2', [u32(0b0010)])
	c.put('k3', [u32(0b0100)])
	assert c.entries.len == 3

	// Hit on k1 promotes k1 to MRU (LRU order is now k2, k3, k1)
	got1 := c.get('k1') or { panic('expected k1 hit') }
	assert got1 == [u32(0b0001)]
	h1, m1 := c.stats()
	assert h1 == 1 && m1 == 1

	// Inserting k4 at capacity=3 evicts LRU entry k2
	c.put('k4', [u32(0b1000)])
	assert c.entries.len == 3
	assert c.get('k2') == none
	assert (c.get('k1') or { panic('expected k1') }) == [u32(0b0001)]
	assert (c.get('k3') or { panic('expected k3') }) == [u32(0b0100)]
	assert (c.get('k4') or { panic('expected k4') }) == [u32(0b1000)]

	// Updating existing key refreshes its value and MRU position
	c.put('k1', [u32(0b1111)])
	assert (c.get('k1') or { panic('expected updated k1') }) == [u32(0b1111)]
	// Now order is k3, k4, k1 -> inserting k5 evicts k3
	c.put('k5', [u32(0b1010)])
	assert c.get('k3') == none
	assert c.get('k1') != none
	assert c.get('k4') != none
	assert c.get('k5') != none

	// Clear resets entries, order, and stats
	c.clear()
	assert c.entries.len == 0
	assert c.order.len == 0
	hc, mc := c.stats()
	assert hc == 0 && mc == 0
}

fn test_xgrammar_cache_cross_schema_reuse_and_tag_dispatcher() {
	vocab := ['"a"', '"b"', '123', 'true', '}']
	sig1 := compute_vocab_signature(vocab)
	assert sig1 == compute_vocab_signature(vocab)
	assert sig1 != compute_vocab_signature(['"b"', '"a"', '123', 'true', '}'])

	// Two distinct schemas with an identical active integer sub-grammar share one cache entry
	tpl_a := ResponseTemplate{
		name:           'schema_a'
		prefix_literal: '{'
		suffix_literal: '}'
		fields:         [
			TemplateField{
				name:       'count'
				field_type: 'integer'
				required:   true
			},
		]
	}
	tpl_b := ResponseTemplate{
		name:           'schema_b'
		prefix_literal: '{'
		suffix_literal: '}'
		fields:         [
			TemplateField{
				name:       'total'
				field_type: 'integer'
				required:   true
			},
		]
	}
	mut ctrl_a := new_dynamic_template_controller({
		'schema_a': tpl_a
	})
	assert ctrl_a.activate('schema_a')
	_ = ctrl_a.next_fast_forward_chunk()

	mut ctrl_b := new_dynamic_template_controller({
		'schema_b': tpl_b
	})
	assert ctrl_b.activate('schema_b')
	_ = ctrl_b.next_fast_forward_chunk()

	mut cache := new_cross_grammar_mask_cache(16)
	vsig := compute_vocab_signature(vocab)
	m_a := cache.compile_active_mask_words_cached_sig(&ctrl_a, vocab, vsig)
	m_b := cache.compile_active_mask_words_cached_sig(&ctrl_b, vocab, vsig)
	assert m_a == m_b
	hits, misses := cache.stats()
	assert hits == 1 && misses == 1

	// TagDispatcher: <think> suppression across chunks + <tool_call><function=...>
	mut disp := new_default_tag_dispatcher()
	tpls := {
		'lookup': tpl_a
	}
	// Trigger inside <think> is suppressed
	ev1 := disp.feed('<think>maybe <template:lookup>', tpls)
	assert !ev1.matched
	assert disp.in_suppressed

	// Close </think> across chunk boundary, then trigger <template:lookup>
	ev2 := disp.feed('</think><template:lookup>tail', tpls)
	assert ev2.matched
	assert ev2.action == .activate_template
	assert ev2.target_name == 'lookup'
	assert ev2.tail == 'tail'

	// XML tool requires <tool_call> scope
	ev3 := disp.feed('<function=lookup>', tpls)
	assert !ev3.matched
	ev4 := disp.feed('<tool_call><function=lookup>arg', tpls)
	assert ev4.matched
	assert ev4.action == .activate_xml_tool
	assert ev4.target_name == 'lookup'
	assert ev4.in_tool_call
}

// ===== factorspec_draft.v =====

fn test_factorspec_drafter_constraints_and_mid_field() {
	mut d := new_factorspec_drafter([
		RelationalConstraint{
			target_field: 'version'
			kind:         .const_val
			literal:      'v2'
		},
		RelationalConstraint{
			target_field: 'status'
			kind:         .singleton_enum
			literal:      'ok'
		},
		RelationalConstraint{
			target_field: 'retry_count'
			kind:         .const_val
			literal:      '3'
		},
		RelationalConstraint{
			target_field: 'confirm_email'
			source_field: 'email'
			kind:         .equals_field
		},
		RelationalConstraint{
			target_field: 'user_part'
			source_field: 'email'
			kind:         .prefix_of
			literal:      '@'
		},
		RelationalConstraint{
			target_field: 'country_code'
			source_field: 'locale'
			kind:         .prefix_of
			literal:      '2'
		},
		RelationalConstraint{
			target_field: 'created_date'
			kind:         .date_sep
			literal:      '-'
		},
	])

	// Constant & singleton enum drafting
	assert d.draft_for_field('version', 'string') == '"v2"'
	assert d.draft_for_field('status', 'string') == '"ok"'
	assert d.draft_for_field('retry_count', 'integer') == '3'
	assert d.draft_for_field('unconstrained', 'string') == ''

	// Cross-field rules return empty before source value is recorded
	assert d.draft_for_field('confirm_email', 'string') == ''
	assert d.draft_for_field('user_part', 'string') == ''
	assert d.draft_for_field('country_code', 'string') == ''

	// Record source values (including JSON-quoted strings)
	d.record_value('email', '"alice@example.com"')
	d.record_value('locale', '"en_US"')
	assert d.draft_for_field('confirm_email', 'string') == '"alice@example.com"'
	assert d.draft_for_field('user_part', 'string') == '"alice"'
	assert d.draft_for_field('country_code', 'string') == '"en"'

	// Clearing recorded values disables cross-field drafts again
	d.clear_recorded()
	assert d.draft_for_field('confirm_email', 'string') == ''

	// Mid-field ISO date separator drafting
	assert d.draft_mid_field('created_date', '2026') == '-'
	assert d.draft_mid_field('created_date', '2026-12') == '-'
	assert d.draft_mid_field('created_date', '202') == ''
	assert d.draft_mid_field('created_date', 'abcd') == ''
	assert d.draft_mid_field('created_date', '2026-12-10') == ''
	assert d.draft_mid_field('other_field', '2026') == ''
}

fn test_factorspec_compile_from_schema() {
	assert compile_factorspec_from_schema('').len == 0
	assert compile_factorspec_from_schema('{bad json').len == 0

	schema := '{
		"response_format": {
			"type": "json_schema",
			"json_schema": {
				"name": "order",
				"schema": {
					"type": "object",
					"properties": {
						"kind": { "type": "string", "const": "invoice" },
						"currency": { "type": "string", "enum": ["USD"] },
						"tier": { "type": "string", "enum": ["free", "pro"] },
						"issued_on": { "type": "string", "format": "date" },
						"bill_to": { "type": "string", "x-equals-field": "customer" },
						"short_id": { "type": "string", "x-prefix-of": "full_id", "x-prefix-length": "4" }
					}
				}
			}
		}
	}'
	rules := compile_factorspec_from_schema(schema)
	// Multi-value enum `tier` must NOT produce a deterministic rule -> 5 rules total
	assert rules.len == 5

	mut d := new_factorspec_drafter(rules)
	assert d.draft_for_field('kind', 'string') == '"invoice"'
	assert d.draft_for_field('currency', 'string') == '"USD"'
	assert d.draft_for_field('tier', 'string') == ''
	assert d.draft_mid_field('issued_on', '2026') == '-'
	d.record_value('customer', '"acme"')
	d.record_value('full_id', '"ORD-98765"')
	assert d.draft_for_field('bill_to', 'string') == '"acme"'
	assert d.draft_for_field('short_id', 'string') == '"ORD-"'
}

// ===== loop_router.v =====

fn test_loop_router_decisions_and_clamping() {
	// LoopLatentConfig base KV reuse
	loop_on := LoopLatentConfig{
		share_base_kv: true
	}
	assert !loop_on.should_reuse_base_kv(0)
	assert loop_on.should_reuse_base_kv(1)
	loop_off := LoopLatentConfig{
		share_base_kv: false
	}
	assert !loop_off.should_reuse_base_kv(1)

	// route_loop_passes boundaries
	d_off := route_loop_passes(false, 4)
	assert d_off.passes == 1 && !d_off.use_loop_cd && !d_off.enable_thinking

	d_min := route_loop_passes(true, 1)
	assert d_min.passes == 2 && d_min.use_loop_cd && d_min.enable_thinking

	d_clamp := route_loop_passes(true, 99)
	assert d_clamp.passes == max_req_loop_passes && d_clamp.use_loop_cd

	// Non-looped router ignores enable_thinking for pass count unless explicitly overridden
	r_non := new_loop_router(3, false)
	dec_non := r_non.resolve(true, 0, none)
	assert dec_non.passes == 1 && !dec_non.use_loop_cd && dec_non.enable_thinking

	// Explicit req_loop_passes overrides non-looped router and clamps to max_req_loop_passes
	dec_ovr := r_non.resolve(false, 10, none)
	assert dec_ovr.passes == max_req_loop_passes && dec_ovr.use_loop_cd

	// Explicit req_use_loop_cd override works for both true and false
	dec_nocd := r_non.resolve(true, 3, false)
	assert dec_nocd.passes == 3 && !dec_nocd.use_loop_cd

	// Looped router with global_passes=1 promotes thinking requests to 2 passes
	r_loop := new_loop_router(1, true)
	dec_think := r_loop.resolve(true, 0, none)
	assert dec_think.passes == 2 && dec_think.use_loop_cd
	dec_nothink := r_loop.resolve(false, 0, none)
	assert dec_nothink.passes == 1 && !dec_nothink.use_loop_cd
	dec_cd_off := r_loop.resolve(true, 0, false)
	assert dec_cd_off.passes == 2 && !dec_cd_off.use_loop_cd
}

fn test_loop_cd_state_thresholds_and_credit_budget() {
	// Exact convergence threshold boundary: delta <= delta_thresh AND top_prob >= conf_thresh -> early exit
	mut s1 := new_loop_cd_state(4, 1, 0.02, 0.92)
	assert !s1.should_continue(0, 0.02, 0.92)
	assert s1.early_exited
	assert s1.passes_run == 1

	// Just outside delta_thresh -> continues; just below conf_thresh -> continues
	mut s2 := new_loop_cd_state(4, 1, 0.02, 0.92)
	assert s2.should_continue(0, 0.021, 0.99)
	assert !s2.early_exited
	assert s2.should_continue(1, 0.01, 0.91)
	assert !s2.early_exited
	assert s2.should_continue(2, 0.5, 0.5)
	// Reaching max_passes=4 stops without setting early_exited
	assert !s2.should_continue(3, 0.5, 0.5)
	assert !s2.early_exited
	assert s2.passes_run == 4

	// min_passes forces continuation even when converged and confident
	mut s3 := new_loop_cd_state(4, 2, 0.02, 0.92)
	assert s3.should_continue(0, 0.0, 1.0)
	assert !s3.early_exited
	assert !s3.should_continue(1, 0.0, 1.0)
	assert s3.early_exited

	// Uncertain tokens burn less credit than confident tokens (0.5 + 0.5*p vs 1.0)
	mut s_uncertain := new_loop_cd_state(3, 1, 0.02, 0.92)
	assert s_uncertain.should_continue(0, 0.5, 0.0) // cost = 0.5, credits = 1.5
	assert cl_approx_eq(s_uncertain.credits, f32(1.5), f32(1e-5))

	mut s_conf := new_loop_cd_state(3, 1, 0.02, 0.92)
	assert s_conf.should_continue(0, 0.5, 0.95) // cost = 1.0, credits = 1.0
	assert cl_approx_eq(s_conf.credits, f32(1.0), f32(1e-5))
	assert s_uncertain.credits > s_conf.credits

	// new_cd_state sets min_passes = dec.passes when use_loop_cd is false
	r := new_loop_router(3, true)
	cd_fixed := r.new_cd_state(LoopDecision{
		passes:          3
		use_loop_cd:     false
		enable_thinking: true
	})
	assert cd_fixed.min_passes == 3 && cd_fixed.max_passes == 3
}

// ===== sampler_params.v =====

fn test_sampler_params_defaults_clamping_and_feature_mix() {
	// Default profile invariants
	def := SamplerParams{}
	assert cl_approx_eq(def.temperature, f32(0.8), f32(1e-6))
	assert cl_approx_eq(def.top_p, f32(0.8), f32(1e-6))
	assert def.top_k == 40
	assert cl_approx_eq(def.min_p, f32(0.05), f32(1e-6))
	assert cl_approx_eq(def.repetition_penalty, f32(1.0), f32(1e-6))
	assert def.presence_penalty == 0.0
	assert def.frequency_penalty == 0.0
	assert def.seed == -1
	assert def.max_tokens == 32768
	assert def.stop.len == 0

	// Negative / out-of-bounds clamping
	clamped := normalize_sampler_params(SamplerParams{
		temperature:        -0.5
		top_p:              0.0
		top_k:              -10
		min_p:              -0.2
		repetition_penalty: -2.0
		presence_penalty:   0.5
		frequency_penalty:  -0.25
		seed:               42
		max_tokens:         0
		stop:               ['END']
	})
	assert clamped.temperature == 0.0 // greedy
	assert clamped.top_p == 1.0
	assert clamped.top_k == 0
	assert clamped.min_p == 0.0
	assert clamped.repetition_penalty == 1.0
	assert cl_approx_eq(clamped.presence_penalty, f32(0.5), f32(1e-6))
	assert cl_approx_eq(clamped.frequency_penalty, f32(-0.25), f32(1e-6))
	assert clamped.seed == 42
	assert clamped.max_tokens == 1
	assert clamped.stop == ['END']

	// Upper-bound clamping on top_p > 1.0 and min_p > 1.0
	upper := normalize_sampler_params(SamplerParams{
		temperature:        0.0
		top_p:              1.5
		top_k:              0
		min_p:              1.8
		repetition_penalty: 0.0
		max_tokens:         -5
	})
	assert upper.temperature == 0.0
	assert upper.top_p == 1.0
	assert upper.top_k == 0
	assert upper.min_p == 1.0
	assert upper.repetition_penalty == 1.0
	assert upper.max_tokens == 1

	// Valid non-default profile preserved unchanged
	valid := normalize_sampler_params(SamplerParams{
		temperature:        1.2
		top_p:              0.95
		top_k:              64
		min_p:              0.1
		repetition_penalty: 1.15
		max_tokens:         512
	})
	assert cl_approx_eq(valid.temperature, f32(1.2), f32(1e-6))
	assert cl_approx_eq(valid.top_p, f32(0.95), f32(1e-6))
	assert valid.top_k == 64
	assert cl_approx_eq(valid.min_p, f32(0.1), f32(1e-6))
	assert cl_approx_eq(valid.repetition_penalty, f32(1.15), f32(1e-6))
	assert valid.max_tokens == 512

	// Eagle3FeatureMix weighted fusion and min-length truncation
	mix := new_eagle3_feature_mix(2, 12, 24)
	assert mix.fuse_hidden_f32([]f32{}, [f32(1.0)], [f32(1.0)]).len == 0
	fused := mix.fuse_hidden_f32([f32(10.0), 20.0, 30.0], [f32(10.0), 0.0], [f32(2.0), 4.0, 6.0])
	assert fused.len == 2
	// 0.2*10 + 0.3*10 + 0.5*2 = 2 + 3 + 1 = 6.0
	assert cl_approx_eq(fused[0], f32(6.0), f32(1e-5))
	// 0.2*20 + 0.3*0 + 0.5*4 = 4 + 0 + 2 = 6.0
	assert cl_approx_eq(fused[1], f32(6.0), f32(1e-5))
}

// ===== ThinkingBudgetController & OutputLoopGuard (loop_router.v) =====

fn test_thinking_budget_controller_fixed_budget_and_answer_temp() {
	mut ctrl := new_thinking_budget_controller(100, 'medium', f32(0.0), true)
	assert ctrl.in_thinking
	assert ctrl.budget_tokens == 100
	assert cl_approx_eq(ctrl.effective_temperature(f32(0.7)), f32(0.7), f32(1e-6))

	mut soft_warns := 0
	mut force_closed := false
	for i in 1 .. 101 {
		act := ctrl.observe_token('tok', true)
		if i == 80 {
			assert act == .inject_soft_warn
			assert ctrl.warned_1 && !ctrl.warned_2
			soft_warns++
		} else if i == 95 {
			assert act == .inject_soft_warn
			assert ctrl.warned_1 && ctrl.warned_2
			soft_warns++
		} else if i == 100 {
			assert act == .force_close_think
			assert ctrl.closed && !ctrl.in_thinking
			force_closed = true
		} else {
			assert act == .continue_gen
		}
	}
	assert soft_warns == 2
	assert force_closed
	assert ctrl.think_tokens == 100
	// Two-phase temperature switch: after thinking closes, effective_temperature returns answer_temp (0.0).
	assert cl_approx_eq(ctrl.effective_temperature(f32(0.7)), f32(0.0), f32(1e-6))

	// Tag transitions (<think> / </think>) and negative answer_temp keeps base_temp.
	mut c2 := new_thinking_budget_controller(50, 'low', f32(-1.0), false)
	assert !c2.in_thinking
	assert c2.observe_token('hello', true) == .continue_gen
	assert c2.think_tokens == 0
	assert c2.observe_token('<think>', true) == .continue_gen
	assert c2.in_thinking
	assert c2.observe_token('step 1', true) == .continue_gen
	assert c2.think_tokens == 1
	assert c2.observe_token('</think>', true) == .continue_gen
	assert !c2.in_thinking && c2.closed
	assert cl_approx_eq(c2.effective_temperature(f32(0.6)), f32(0.6), f32(1e-6))
}

fn test_thinking_budget_controller_auto_tier_promotion() {
	// Auto effort with budget_tokens <= 0 starts at tier 0 (2048).
	mut c := new_thinking_budget_controller(0, 'auto', f32(0.0), true)
	assert c.auto_tier == 0
	assert c.budget_tokens == 2048

	// Backtracking cues promote tiers: 2048 -> 4096 -> 12288 -> 32768 (capped at tier 3).
	assert c.observe_token('Wait, let me recheck', true) == .continue_gen
	assert c.auto_tier == 1 && c.budget_tokens == 4096

	assert c.observe_token('Actually that is wrong', true) == .continue_gen
	assert c.auto_tier == 2 && c.budget_tokens == 12288

	assert c.observe_token('Hold on a second', true) == .continue_gen
	assert c.auto_tier == 3 && c.budget_tokens == 32768

	// Additional backtracking cue stays capped at tier 3.
	assert c.observe_token('Wait again', true) == .continue_gen
	assert c.auto_tier == 3 && c.budget_tokens == 32768

	// Low draft acceptance (accept_ema < 0.35) also promotes auto_tier.
	mut c_ema := new_thinking_budget_controller(0, 'auto', f32(0.0), true)
	assert c_ema.auto_tier == 0 && c_ema.budget_tokens == 2048
	for _ in 0 .. 8 {
		_ = c_ema.observe_token('ordinary', false)
		if c_ema.auto_tier > 0 {
			break
		}
	}
	assert c_ema.auto_tier == 1
	assert c_ema.budget_tokens == 4096
}

fn test_output_loop_guard_cycle_detection_and_negative_control() {
	// Positive control 1: period 8 repeated 8 consecutive times -> fires on 64th token.
	mut g1 := OutputLoopGuard{}
	mut hit1 := false
	for rep in 0 .. 8 {
		for i in 0 .. 8 {
			res := g1.push_and_check(u32(100 + i))
			if rep == 7 && i == 7 {
				assert res
				hit1 = true
			} else {
				assert !res
			}
		}
	}
	assert hit1

	// Positive control 2: period 16 repeated 8 consecutive times after 50 prefix tokens
	// (exercises 128-token sliding window eviction).
	mut g2 := OutputLoopGuard{}
	for k in 0 .. 50 {
		assert !g2.push_and_check(u32(5000 + k))
	}
	mut hit2 := false
	for rep in 0 .. 8 {
		for i in 0 .. 16 {
			res := g2.push_and_check(u32(200 + i))
			if rep == 7 && i == 15 {
				assert res
				hit2 = true
			} else {
				assert !res
			}
		}
	}
	assert hit2
	assert g2.window.len == 128

	// Negative control 1: 200 distinct normal tokens never trigger and window stays capped at 128.
	mut g_norm := OutputLoopGuard{}
	for k in 0 .. 200 {
		assert !g_norm.push_and_check(u32(k + 1))
	}
	assert g_norm.window.len == 128

	// Negative control 2: period 7 (< 8) repeated 3 times does not trigger.
	mut g_short := OutputLoopGuard{}
	for _ in 0 .. 3 {
		for i in 0 .. 7 {
			assert !g_short.push_and_check(u32(700 + i))
		}
	}

	// Negative control 3: period 10 repeated only 2 times (< 3) does not trigger.
	mut g_two := OutputLoopGuard{}
	for _ in 0 .. 2 {
		for i in 0 .. 10 {
			assert !g_two.push_and_check(u32(900 + i))
		}
	}
}

fn test_gbnf_exponential_alternation_dos_bounded_by_gr_max_work() {
	// Adversarial GBNF grammar 1: exponential duplicate alternation (a0 ::= a1 | a1, ...).
	mut g1_src := 'root ::= a0\n'
	for i := 0; i < 24; i++ {
		g1_src += 'a${i} ::= a${i + 1} | a${i + 1}\n'
	}
	g1_src += 'a24 ::= "x" | "x"\n'
	g1 := parse_gbnf(g1_src) or {
		assert false, 'parse_gbnf failed on exponential alt grammar: ${err}'
		return
	}
	st1 := g1.new_state()
	assert st1.stacks.len > 0
	assert g1.can_accept_token(st1, 'x'.bytes())

	// Adversarial GBNF grammar 2: non-tail exponential distinct-stack blowup (2^20 distinct stacks).
	mut g2_src := 'root ::= b0\n'
	for i := 0; i < 20; i++ {
		g2_src += 'b${i} ::= b${i + 1} "a" | b${i + 1} "b"\n'
	}
	g2_src += 'b20 ::= "z"\n'
	g2 := parse_gbnf(g2_src) or {
		assert false, 'parse_gbnf failed on non-tail exponential grammar: ${err}'
		return
	}
	st2 := g2.new_state()
	// Must terminate cleanly bounded by gr_max_work without hang/OOM.
	assert st2.stacks.len <= gbnf_max_stacks
}

fn test_thinking_budget_controller_loop_abort_and_text_helpers() {
	mut ctrl := new_thinking_budget_controller(100, 'medium', f32(0.0), true)
	for i in 1 .. 101 {
		act := ctrl.observe_token('tok_${i}', true)
		if i == 80 {
			assert act == .inject_soft_warn
			assert ctrl.soft_warn_text().contains('80%')
		} else if i == 95 {
			assert act == .inject_soft_warn
			assert ctrl.soft_warn_text().contains('95%')
		} else if i == 100 {
			assert act == .force_close_think
			assert ctrl.force_close_text().contains('</think>')
		}
	}

	// observe_token_with_signals + loop_guard.push_and_check detects 8x period-8 cycle.
	mut c_loop := new_thinking_budget_controller(1000, 'high', f32(0.0), true)
	mut aborted := false
	for rep in 0 .. 8 {
		for k in 0 .. 8 {
			act := if c_loop.loop_guard.push_and_check(u32(400 + k)) {
				c_loop.loop_aborted = true
				c_loop.in_thinking = false
				c_loop.closed = true
				ThinkingAction.loop_abort
			} else {
				c_loop.observe_token_with_signals('piece', true, f32(0.0), false, f32(0.0),
					false)
			}
			if rep == 7 && k == 7 {
				assert act == .loop_abort
				assert c_loop.loop_aborted && c_loop.closed && !c_loop.in_thinking
				aborted = true
			} else {
				assert act == .continue_gen
			}
		}
	}
	assert aborted
}

// =========================================================================
// Cognition Logic Tests & Proofs
// =========================================================================

// D3-05: Live incremental tool-call argument deltas + schema coercion + callrepair +
// misspelt opener & history-inferred recovery + empty-XML whitespace handling.
fn test_d3_05_incremental_tool_deltas_and_empty_xml() {
	mut p := new_streaming_tool_parser()
	chunks := [
		'<tool_call><function=write_file>',
		'<parameter=path>\n/tmp/a.txt\n</parameter>',
		'<parameter=body>\nhello incremental world ',
		'from streaming delta engine!',
		'\n</parameter>',
		'<parameter=empty_ws>\n   \t  \n</parameter>',
		'</function></tool_call>',
	]
	mut started := false
	mut ended := false
	mut streamed_body := ''
	mut final_calls := []ParsedToolCall{}
	mut body_delta_chunks := 0
	for ch in chunks {
		deltas := p.feed(ch)
		for d in deltas {
			if td := d.tool_call_delta {
				if td.is_start {
					started = true
					assert td.name == 'write_file'
				}
				if td.arg_key == 'body' && td.arg_delta.len > 0 {
					streamed_body += td.arg_delta
					body_delta_chunks++
				}
				if td.is_end {
					ended = true
				}
			}
			if tc := d.tool_call {
				final_calls << tc
			}
		}
	}
	assert started && ended
	assert body_delta_chunks >= 2 // live incremental emission BEFORE </tool_call>
	assert final_calls.len == 1
	assert final_calls[0].name == 'write_file'
	assert final_calls[0].args['path'] == '/tmp/a.txt'
	assert streamed_body == final_calls[0].args['body']
	assert final_calls[0].args['body'] == 'hello incremental world from streaming delta engine!'
	// Bounded empty-XML whitespace handling: whitespace-only parameter collapses to ''.
	assert final_calls[0].args['empty_ws'] == ''

	// Adversarial: misspelt openers (<tool_calls>, <func=NAME>, <function name="NAME">).
	mut pm := StreamParser{}
	dm := pm.feed('<tool_calls><func=read_file><parameter=path>\nfoo.v\n</parameter></func></tool_calls>')
	mut mcalls := []ParsedToolCall{}
	for d in dm {
		if tc := d.tool_call {
			mcalls << tc
		}
	}
	assert mcalls.len == 1
	assert mcalls[0].name == 'read_file'
	assert mcalls[0].args['path'] == 'foo.v'
}

fn test_d3_05_schema_coercion_and_callrepair() {
	schema := r'{
		"$defs": {"Port": {"type": "integer"}},
		"type": "object",
		"properties": {
			"port": {"$ref": "#/$defs/Port"},
			"flag": {"type": "boolean"},
			"tags": {"type": "array"},
			"cfg": {"type": "object"},
			"mixed": {"anyOf": [{"type": "integer"}, {"type": "string"}]}
		}
	}'
	raw_args := {
		'port':  '"8080"'
		'flag':  '"yes"'
		'tags':  'alpha'
		'cfg':   '```json\n"{\\"k\\": 1,}"\n```'
		'mixed': '"42"'
	}
	coerced := normalize_tool_args_json(raw_args, schema)
	decoded := json2.decode[json2.Any](coerced) or {
		assert false, 'coerced JSON must decode: ${err}'
		return
	}
	obj := decoded as map[string]json2.Any
	assert obj['port'] or { json2.null }.int() == 8080
	assert obj['flag'] or { json2.null }.bool() == true
	assert (obj['tags'] or { json2.null } as []json2.Any).len == 1
	assert (obj['cfg'] or { json2.null } as map[string]json2.Any)['k'] or { json2.null }.int() == 1
	assert obj['mixed'] or { json2.null }.int() == 42

	// Negative control / sabotage proof: non-numeric string for integer must remain quoted string,
	// never corrupting JSON validity.
	bad_coerced := normalize_tool_args_json({
		'port': 'not_a_number'
	}, schema)
	assert bad_coerced == '{"port":"not_a_number"}'

	// callrepair: synonym mapping, fuzzy typo recovery, param key synonym repair, and history inference.
	offered := [
		tokenizer.ChatTool{
			function: tokenizer.ChatToolFunction{
				name:       'run_command'
				parameters: '{"type":"object","properties":{"command":{"type":"string"}}}'
			}
		},
		tokenizer.ChatTool{
			function: tokenizer.ChatToolFunction{
				name:       'read_file'
				parameters: '{"type":"object","properties":{"path":{"type":"string"}}}'
			}
		},
	]
	// Synonym + param key repair: bash(cmd=...) -> run_command(command=...)
	r_syn := repair_tool_call(ParsedToolCall{
		name: 'bash'
		args: {
			'cmd': 'ls -la'
		}
	}, offered, [])
	assert r_syn.repaired && r_syn.name == 'run_command' && r_syn.args['command'] == 'ls -la'

	// Fuzzy misspelling: raed_file -> read_file
	r_typo := repair_tool_call(ParsedToolCall{
		name: 'raed_file'
		args: {
			'file_path': '/etc/hosts'
		}
	}, offered, [])
	assert r_typo.repaired && r_typo.name == 'read_file' && r_typo.args['path'] == '/etc/hosts'

	// History + argument-schema inference when tool name is unknown/omitted
	r_hist := repair_tool_call(ParsedToolCall{
		name: 'unknown_tool_xyz'
		args: {
			'path': 'main.v'
		}
	}, offered, ['read_file'])
	assert r_hist.repaired && r_hist.name == 'read_file' && r_hist.reason == 'history_schema_inferred'
}

// D3-06: Historical tool_calls canonicalization + JSON key-order preservation +
// reorder_tool_results + Anthropic billing-stamp pinning.
fn test_d3_06_prefix_cache_stability_and_invariants() {
	// Key-order preservation invariant: {"z": 1, "a": 2, "m": {"y": 3, "b": 4}} must NOT sort keys.
	raw := '{\n  "z": 1,\n  "a": 2,\n  "m": { "y": 3, "b": 4 }\n}'
	canon := canonicalize_json_preserve_order(raw)
	assert canon == '{"z":1,"a":2,"m":{"y":3,"b":4}}'
	// Double-encoded historical arguments unwrap cleanly preserving order.
	assert canonicalize_json_preserve_order(r'"{\"b\":2,\"a\":1}"') == '{"b":2,"a":1}'

	// Full history pipeline: billing-stamp pinning + tool_calls canon + reorder_tool_results.
	turn1 := [
		tokenizer.ChatMessage{
			role:    'system'
			content: 'x-anthropic-billing-header: cc_version=2.1; cch=aaaa1111;\nYou are helpful.'
		},
		tokenizer.ChatMessage{
			role:       'assistant'
			tool_calls: [
				tokenizer.ChatToolCall{
					id:        'call_1'
					name:      'read_file'
					arguments: '{ "z": 1, "a": 2 }'
				},
				tokenizer.ChatToolCall{
					id:        'call_2'
					name:      'grep'
					arguments: '{ "pattern": "foo", "path": "." }'
				},
			]
		},
		// Out-of-order parallel tool results (call_2 arrived before call_1)
		tokenizer.ChatMessage{
			role:         'tool'
			tool_call_id: 'call_2'
			content:      'grep_res'
		},
		tokenizer.ChatMessage{
			role:         'tool'
			tool_call_id: 'call_1'
			content:      'file_res'
		},
	]
	c1, stamp1 := canonicalize_chat_history(turn1, '')
	assert stamp1 == 'x-anthropic-billing-header: cc_version=2.1; cch=aaaa1111;'
	assert c1[1].tool_calls[0].arguments == '{"z":1,"a":2}'
	assert c1[1].tool_calls[1].arguments == '{"pattern":"foo","path":"."}'
	// Tool results must be reordered to match call_1 then call_2.
	assert c1[2].tool_call_id == 'call_1'
	assert c1[3].tool_call_id == 'call_2'

	// Turn 2 with mutated volatile cch= hash must pin back to stamp1 for byte-identical prefix!
	mut turn2 := turn1.clone()
	turn2[0] = tokenizer.ChatMessage{
		role:    'system'
		content: 'x-anthropic-billing-header: cc_version=2.1; cch=ffff9999;\nYou are helpful.'
	}
	c2, stamp2 := canonicalize_chat_history(turn2, stamp1)
	assert stamp2 == stamp1
	assert c2[0].content == c1[0].content
}

// D3-07: Full Jinja2 chat-template runtime + {% generation %} spans + pure_content mode.
fn test_d3_07_jinja2_runtime_and_pure_content() {
	tpl := '{%- macro fmt_msg(role, body) -%}<|im_start|>{{ role }}\n{{ body | trim }}<|im_end|>\n{% endmacro -%}' +
		'{%- set ns = namespace(count=0) -%}' +
		'{%- for m in messages -%}' +
		'{%- set ns.count = ns.count + 1 -%}' +
		'{%- if m.role == "assistant" -%}{% generation %}{{ fmt_msg(m.role, m.content) }}{% endgeneration %}{%- else -%}{{ fmt_msg(m.role, m.content) }}{%- endif -%}' +
		'{%- endfor -%}' +
		'{%- if add_generation_prompt -%}<|im_start|>assistant\n{% if enable_thinking %}<think>\n{% endif %}{%- endif -%}' +
		'{# comment ignored #}'

	msgs := [
		tokenizer.ChatMessage{
			role:    'user'
			content: '  hello  '
		},
		tokenizer.ChatMessage{
			role:    'assistant'
			content: 'hi there'
		},
	]
	res := render_chat_template_with_spans(tpl, msgs, JinjaChatRenderOptions{
		add_generation_prompt: true
		enable_thinking:       true
	}) or {
		assert false, 'render_chat_template failed: ${err}'
		return
	}
	assert res.text == '<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\nhi there<|im_end|>\n<|im_start|>assistant\n<think>\n'
	assert res.generation_spans.len == 1
	span := res.generation_spans[0]
	assert res.text[span[0]..span[1]] == '<|im_start|>assistant\nhi there<|im_end|>\n'

	// pure_content mode closes any open <think> block immediately.
	open_think_tpl := '{{ messages[0].content }}<|im_start|>assistant\n<think>\n'
	pure_res := render_chat_template_with_spans(open_think_tpl, msgs, JinjaChatRenderOptions{
		pure_content: true
	}) or {
		assert false, 'pure_content render failed: ${err}'
		return
	}
	assert pure_res.text.ends_with('<think>\n\n</think>\n\n')

	// Adversarial / negative control: unclosed tag and raise_exception must return errors.
	if _ := render_chat_template_with_spans('{% if true %}unclosed', msgs, JinjaChatRenderOptions{}) {
		assert false, 'unclosed {% if %} must fail'
	}
	if _ := render_chat_template_with_spans('{{ raise_exception("bad role") }}', msgs, JinjaChatRenderOptions{}) {
		assert false, 'raise_exception must fail'
	}
}

// D3-10: Unified thinking budget parser (12 fields, 7 efforts) + short-max_tokens reserve +
// autoThinkLanding + per-request think_temperature / answer_temperature.
fn test_d3_10_unified_thinking_budget_and_landing() {
	// 1. All 7 effort levels resolve accurately
	for pair in [['none', '0'], ['minimal', '256'], ['low', '1024'], ['medium', '4096'],
		['high', '12288'], ['xhigh', '32768'], ['auto', '2048']] {
		b, ok := effort_to_budget_tokens(pair[0])
		assert ok && b == pair[1].int()
	}

	// 2. Short-max_tokens answer-reserve clamping invariant: thinking budget never starves answer.
	cfg_short := parse_thinking_budget_request('{"thinking":{"type":"enabled","budget_tokens":4000},"think_temperature":0.95,"answer_temperature":0.15,"auto_think_landing":true}',
		0, 512)
	assert cfg_short.enable_thinking
	assert cfg_short.budget_tokens == 512 - 128 // 25% reserve = 128 -> clamped to 384
	assert cl_approx_eq(cfg_short.think_temperature, f32(0.95), f32(1e-4))
	assert cl_approx_eq(cfg_short.answer_temperature, f32(0.15), f32(1e-4))
	assert cfg_short.auto_think_landing

	// 3. Per-request think_temperature vs answer_temperature switching
	mut ctrl := new_thinking_budget_controller_from_config(cfg_short, true)
	assert cl_approx_eq(ctrl.effective_temperature(f32(0.7)), f32(0.95), f32(1e-4))

	// 4. autoThinkLanding: closes cleanly on first natural sentence boundary inside landing window!
	mut land_ctrl := new_thinking_budget_controller_from_config(ThinkingBudgetConfig{
		enable_thinking:    true
		budget_tokens:      100
		think_temperature:  f32(0.85)
		answer_temperature: f32(0.1)
		auto_think_landing: true
	}, true)
	land_ctrl.landing_window = 20
	mut landed_at := 0
	for i in 1 .. 101 {
		tok := if i == 85 { 'done.\n' } else { 'word ' }
		act := land_ctrl.observe_token(tok, true)
		if act == .force_close_think {
			landed_at = i
			break
		}
	}
	assert landed_at == 85 // landed softly at natural sentence break before hard 100!
	assert land_ctrl.landing_active && land_ctrl.closed && !land_ctrl.in_thinking
	assert cl_approx_eq(land_ctrl.effective_temperature(f32(0.7)), f32(0.1), f32(1e-4))

	// Negative control: disabled thinking yields budget 0
	cfg_off := parse_thinking_budget_request('{"chat_template_kwargs":{"enable_thinking":false},"budget_tokens":2048}',
		0, 4096)
	assert !cfg_off.enable_thinking && cfg_off.budget_tokens == 0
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

fn test_jval_cmp_int_float_ordering_and_equality() {
	i1 := JVal{
		kind: .j_int
		i:    1
	}
	f1 := JVal{
		kind: .j_float
		f:    1.0
	}
	f1_5 := JVal{
		kind: .j_float
		f:    1.5
	}
	f2 := JVal{
		kind: .j_float
		f:    2.0
	}
	// Equal numeric values must return 0 (kills < -> <= and > -> >=).
	assert jval_cmp(&i1, &f1) == 0
	assert jval_cmp(&f1, &i1) == 0
	assert jval_cmp(&f1, &f1) == 0
	// Strict ordering across int/float and float/float pairs.
	assert jval_cmp(&i1, &f2) == -1
	assert jval_cmp(&f2, &i1) == 1
	assert jval_cmp(&f1_5, &f2) == -1
	assert jval_cmp(&f2, &f1_5) == 1
}
