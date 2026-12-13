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

	// Clear resets entries, order, stats, and vocab signature cache
	c.clear()
	assert c.entries.len == 0
	assert c.order.len == 0
	hc, mc := c.stats()
	assert hc == 0 && mc == 0
	assert c.last_vocab_sig == 0
}

fn test_xgrammar_cache_cross_schema_reuse_and_tag_dispatcher() {
	vocab := ['"a"', '"b"', '123', 'true', '}']
	sig1 := compute_vocab_signature(vocab)
	sig2 := vocab_signature(vocab)
	assert sig1 == sig2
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
	m_a := cache.compile_active_mask_words_cached(&ctrl_a, vocab)
	m_b := cache.compile_active_mask_words_cached(&ctrl_b, vocab)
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
	assert def.max_tokens == 4096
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
	// Auto effort with budget_tokens <= 0 starts at tier 0 (1024).
	mut c := new_thinking_budget_controller(0, 'auto', f32(0.0), true)
	assert c.auto_tier == 0
	assert c.budget_tokens == 1024

	// Backtracking cues promote tiers: 1024 -> 4096 -> 12288 -> 32768 (capped at tier 3).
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
	assert c_ema.auto_tier == 0 && c_ema.budget_tokens == 1024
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
	// Positive control 1: period 8 repeated 3 consecutive times -> fires on 24th token.
	mut g1 := OutputLoopGuard{}
	mut hit1 := false
	for rep in 0 .. 3 {
		for i in 0 .. 8 {
			res := g1.push_and_check(u32(100 + i))
			if rep == 2 && i == 7 {
				assert res
				hit1 = true
			} else {
				assert !res
			}
		}
	}
	assert hit1

	// Positive control 2: period 32 repeated 3 consecutive times after 50 prefix tokens
	// (exercises 128-token sliding window eviction).
	mut g2 := OutputLoopGuard{}
	for k in 0 .. 50 {
		assert !g2.push_and_check(u32(5000 + k))
	}
	mut hit2 := false
	for rep in 0 .. 3 {
		for i in 0 .. 32 {
			res := g2.push_and_check(u32(200 + i))
			if rep == 2 && i == 31 {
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

	// observe_token_with_id returns .loop_abort when OutputLoopGuard detects 3x period-8 cycle.
	mut c_loop := new_thinking_budget_controller(1000, 'high', f32(0.0), true)
	mut aborted := false
	for rep in 0 .. 3 {
		for k in 0 .. 8 {
			act := c_loop.observe_token_with_id(u32(400 + k), 'piece', true)
			if rep == 2 && k == 7 {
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
	assert extract_json_keys_in_order(raw) == ['z', 'a', 'm']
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
	pure_out := render_chat_template(open_think_tpl, msgs, JinjaChatRenderOptions{
		pure_content: true
	}) or {
		assert false, 'pure_content render failed: ${err}'
		return
	}
	assert pure_out.ends_with('<think>\n\n</think>\n\n')

	// Adversarial / negative control: unclosed tag and raise_exception must return errors.
	if _ := render_chat_template('{% if true %}unclosed', msgs, JinjaChatRenderOptions{}) {
		assert false, 'unclosed {% if %} must fail'
	}
	if _ := render_chat_template('{{ raise_exception("bad role") }}', msgs, JinjaChatRenderOptions{}) {
		assert false, 'raise_exception must fail'
	}
}

// D3-10: Unified thinking budget parser (12 fields, 7 efforts) + short-max_tokens reserve +
// autoThinkLanding + per-request think_temperature / answer_temperature.
fn test_d3_10_unified_thinking_budget_and_landing() {
	// 1. All 7 effort levels resolve accurately
	for pair in [['none', '0'], ['minimal', '256'], ['low', '1024'], ['medium', '4096'],
		['high', '12288'], ['xhigh', '32768'], ['auto', '1024']] {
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

// D3-11: Multi-modal loop guard (short 1..7, long 33..96, 64-char window, compression ratio,
// history loop collapse) + semantic tool-call loop guard (identical & ping-pong).
fn test_d3_11_multimodal_and_tool_call_loop_guards() {
	// 1. Short period 3 repeated 6 times triggers
	mut g_short := OutputLoopGuard{}
	mut hit_short := false
	for rep in 0 .. 6 {
		for k in 0 .. 3 {
			if g_short.push_and_check(u32(10 + k)) {
				hit_short = true
				assert rep == 5 && k == 2
			}
		}
	}
	assert hit_short && g_short.last_cause == 'short_period_2_7'

	// 2. Long period 40 repeated 2 times triggers in ext_window while keeping window.len <= 128
	mut g_long := OutputLoopGuard{}
	mut hit_long := false
	for rep in 0 .. 2 {
		for k in 0 .. 40 {
			if g_long.push_and_check(u32(1000 + k)) {
				hit_long = true
				assert rep == 1 && k == 39
			}
		}
	}
	assert hit_long && g_long.last_cause == 'long_period_33_96'
	assert g_long.window.len <= 128

	// 3. Text 64-char window repeat & compression ratio guard (with negative control on diverse prose)
	mut g_txt := OutputLoopGuard{}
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
	assert estimate_compression_ratio(numbered) < f32(0.22)
	assert estimate_compression_ratio(diverse) > f32(0.5)

	// 4. Tool-call loop guard: identical args (even with whitespace variation) & ping-pong A->B->A->B->A->B
	mut tg := new_tool_call_loop_guard(3, 8)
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
	mut tg_pp := new_tool_call_loop_guard(4, 8)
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
	collapsed := collapse_history_loops([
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
		'hello',       // 0: ASCII
		'world',       // 1: ASCII
		'café',        // 2: Latin-1 accent (must NOT be blocked)
		'你好',        // 3: CJK Unified Ideographs
		'テスト',      // 4: Katakana
		'こんにちは',  // 5: Hiragana
		'안녕하세요',  // 6: Hangul
		'a中b',        // 7: mixed ASCII + CJK (must be blocked)
		'42',          // 8: ASCII digit
	]
	hb := build_cjk_head_block(vocab, CjkHeadBlockConfig{
		enabled:                 true
		allow_if_prompt_has_cjk: true
	})
	assert hb.blocked_count == 5
	assert hb.blocked_ids == [3, 4, 5, 6, 7]
	assert hb.active_row_indices() == [0, 1, 2, 8]

	// Prompt-aware bypass: English prompt applies head-block; CJK prompt bypasses it.
	assert hb.should_apply('Explain CUDA warp divergence in English.')
	assert !hb.should_apply('请用中文解释这个问题')

	// Apply to bitmask & logits: blocked IDs become disallowed / -1e30, non-CJK untouched.
	mut mask := new_vocab_bitmask(vocab.len)
	mask.allow_all()
	hb.apply_to_bitmask(mut mask)
	assert mask.is_allowed(0) && mask.is_allowed(1) && mask.is_allowed(2) && mask.is_allowed(8)
	assert !mask.is_allowed(3) && !mask.is_allowed(4) && !mask.is_allowed(5)
		&& !mask.is_allowed(6) && !mask.is_allowed(7)

	mut logits := []f32{len: vocab.len, init: f32(1.5)}
	hb.apply_to_logits(mut logits)
	assert logits[0] == f32(1.5) && logits[2] == f32(1.5)
	assert logits[3] < f32(-1e20) && logits[7] < f32(-1e20)

	// Negative control: disabled config blocks 0 tokens.
	hb_off := build_cjk_head_block(vocab, CjkHeadBlockConfig{
		enabled: false
	})
	assert hb_off.blocked_count == 0 && !hb_off.should_apply('hello')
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
	ns_4096 := extract_narrow_allowed_ids(mask_4096, vocab_n)
	assert ns_4096.use_narrow
	assert ns_4096.allowed_ids.len == 4096
	assert ns_4096.allowed_ids[0] == 0 && ns_4096.allowed_ids[4095] == 4095

	mut mask_4097 := mask_4096.clone()
	mask_4097[4096 >> 5] |= u32(1) << u32(4096 & 31)
	ns_4097 := extract_narrow_allowed_ids(mask_4097, vocab_n)
	assert !ns_4097.use_narrow
	assert ns_4097.allowed_ids.len == 0

	// Adversarial edge case: empty mask -> use_narrow false, argmax returns -1.
	empty_mask := []u32{len: n_words}
	ns_empty := extract_narrow_allowed_ids(empty_mask, vocab_n)
	assert !ns_empty.use_narrow
	empty_id, _ := narrow_sample_argmax([]f32{len: vocab_n}, ns_empty)
	assert empty_id == -1

	// 2. Direct GBNF narrow_allowed_ids + gather + FP64 softmax parity vs full-vocab bitmask.
	g := parse_gbnf('root ::= "true" | "false" | "null"') or { panic(err) }
	st0 := g.new_state()
	vocab := ['true', 'false', 'null', 'tru', 'fal', 'foo', 'bar', '<eos>', 't', 'f', 'n', '123']
	ns_gbnf := g.narrow_allowed_ids(st0, vocab, 7)
	assert ns_gbnf.use_narrow
	// Admissible at root: "true"(0), "false"(1), "null"(2), "tru"(3), "fal"(4), "t"(8), "f"(9), "n"(10)
	assert ns_gbnf.allowed_ids == [0, 1, 2, 3, 4, 8, 9, 10]

	// Build logits where a DISALLOWED token ("foo"=5) has a huge logit (+100.0) to prove
	// narrow gather never leaks disallowed tokens.
	logits := [f32(2.1), 1.4, -0.3, 0.9, 0.2, 100.0, 99.0, 50.0, -1.5, 0.5, -2.0, 88.0]
	gathered := narrow_gather_logits(logits, ns_gbnf.allowed_ids)
	assert gathered.len == ns_gbnf.allowed_ids.len
	assert gathered[0] == f32(2.1) && gathered[1] == f32(1.4)

	// Argmax parity + lowest-ID tie-break proof
	best_id, best_l := narrow_sample_argmax(logits, ns_gbnf)
	assert best_id == 0 && cl_approx_eq(best_l, f32(2.1), f32(1e-6))
	tied_logits := [f32(1.0), 3.5, 3.5, 0.0, 0.0, 99.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
	tie_id, _ := narrow_sample_argmax(tied_logits, ns_gbnf)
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
		got_id, got_p := narrow_sample_softmax(logits, ns_gbnf, temp, top_p, top_k, min_p, u)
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
	sab_id, _ := narrow_sample_argmax(sabotaged, ns_gbnf)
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
	n_pen := apply_dry_penalty(mut logits, hist, DrySamplerConfig{
		multiplier:        0.8
		base:              1.75
		allowed_length:    2
		penalty_last_n:    64
		sequence_breakers: [9]
	})
	assert n_pen == 1
	expected_pen := f32(0.8 * 1.75)
	assert cl_approx_eq(logits[4], f32(5.0) - expected_pen, f32(1e-5))
	assert cl_approx_eq(logits[1], f32(5.0), f32(1e-6))

	// Adversarial edge case: sequence breaker blocks cross-boundary DRY match.
	mut logits_brk := []f32{len: 16, init: f32(5.0)}
	hist_brk := [1, 9, 3, 4, 7, 1, 9, 3] // breaker 9 splits suffix -> match_len = 1 < allowed_length(2)
	assert apply_dry_penalty(mut logits_brk, hist_brk, DrySamplerConfig{
		multiplier:        0.8
		base:              1.75
		allowed_length:    2
		penalty_last_n:    64
		sequence_breakers: [9]
	}) == 0
	assert cl_approx_eq(logits_brk[4], f32(5.0), f32(1e-6))

	// Sabotage / negative control: multiplier == 0 is a no-op.
	mut logits_off := []f32{len: 16, init: f32(5.0)}
	assert apply_dry_penalty(mut logits_off, hist, DrySamplerConfig{
		multiplier:     0.0
		base:           1.75
		allowed_length: 2
		penalty_last_n: 64
	}) == 0
	assert cl_approx_eq(logits_off[4], f32(5.0), f32(1e-6))

	// 2. penalty_last_n windowing proof: token 1 outside last-3 window MUST NOT be penalized.
	mut w_logits := [f32(2.0), 2.0, -2.0, 2.0, 2.0]
	w_hist := [1, 1, 1, 2, 3, 3]
	touched := apply_windowed_penalties(mut w_logits, w_hist, 3, f32(2.0), f32(0.5), f32(0.25))
	assert touched == 2 // only tokens 2 and 3 are in last 3 tokens
	assert cl_approx_eq(w_logits[1], f32(2.0), f32(1e-6)) // outside window -> untouched
	// token 2: negative logit -2.0 * 2.0 - 0.5*1 - 0.25 = -4.75
	assert cl_approx_eq(w_logits[2], f32(-4.75), f32(1e-5))
	// token 3: positive logit 2.0 / 2.0 - 0.5*2 - 0.25 = -0.25
	assert cl_approx_eq(w_logits[3], f32(-0.25), f32(1e-5))

	// 3. Text-keyed & integer-keyed logit_bias resolution + clamping.
	vocab := ['hello', 'world', '<|im_end|>', 'Sorry', '!', '<|endoftext|>']
	raw_bias := {
		'1':          f32(12.5)
		'<|im_end|>': f32(-250.0) // clamped to -100
		'Sorry':      f32(-4.5)
		'hello!':     f32(-1.25)  // multi-token decomposition -> tokens 0 and 4
	}
	resolved := resolve_text_logit_bias(raw_bias, vocab, f32(100.0))
	assert resolved.len == 5
	mut b_logits := []f32{len: vocab.len, init: f32(0.0)}
	apply_resolved_logit_bias(mut b_logits, resolved)
	assert cl_approx_eq(b_logits[0], f32(-1.25), f32(1e-6))
	assert cl_approx_eq(b_logits[1], f32(12.5), f32(1e-6))
	assert cl_approx_eq(b_logits[2], f32(-100.0), f32(1e-6))
	assert cl_approx_eq(b_logits[3], f32(-4.5), f32(1e-6))
	assert cl_approx_eq(b_logits[4], f32(-1.25), f32(1e-6))

	// 4. Model-card default sampling profiles & --force-sampling override.
	qwen_prof := model_card_default_sampling('Qwen4-35B-A3B-Instruct')
	assert qwen_prof.family == 'qwen'
	assert cl_approx_eq(qwen_prof.params.temperature, f32(0.6), f32(1e-5))
	assert qwen_prof.params.top_k == 20
	gemma_prof := model_card_default_sampling('gemma-4-27b-it')
	assert gemma_prof.family == 'gemma' && gemma_prof.params.top_k == 64

	// Request overrides only temperature; top_k/top_p inherit from model card.
	eff_normal := resolve_effective_sampling(SamplerParams{
		temperature: 0.2
		top_p:       0.5
		top_k:       99
	}, true, false, false, false, 'Qwen4-35B', false, SamplerParams{})
	assert cl_approx_eq(eff_normal.temperature, f32(0.2), f32(1e-5))
	assert eff_normal.top_k == 20
	assert cl_approx_eq(eff_normal.top_p, f32(0.95), f32(1e-5))

	// --force-sampling overrides client temperature & top_k unconditionally.
	eff_forced := resolve_effective_sampling(SamplerParams{
		temperature: 1.9
		top_k:       200
	}, true, true, true, true, 'Qwen4-35B', true, SamplerParams{
		temperature: 0.0
		top_p:       1.0
		top_k:       1
		min_p:       0.0
	})
	assert cl_approx_eq(eff_forced.temperature, f32(0.0), f32(1e-6))
	assert eff_forced.top_k == 1

	// 5. 3-tier resilient EOS resolution.
	eos_t1 := resolve_eos_tokens_3tier([2, 2, -1, 999], [5], vocab, vocab.len)
	assert eos_t1.tier == 1 && eos_t1.source == 'generation_config' && eos_t1.eos_ids == [2]

	eos_t2 := resolve_eos_tokens_3tier([-1, 999], [5, 2], vocab, vocab.len)
	assert eos_t2.tier == 2 && eos_t2.source == 'config' && eos_t2.eos_ids == [5, 2]

	eos_t3 := resolve_eos_tokens_3tier([], [], vocab, vocab.len)
	assert eos_t3.tier == 3 && eos_t3.source == 'vocab_sentinel_probe' && eos_t3.eos_ids == [2, 5]

	// Adversarial edge case: no EOS anywhere -> tier 0, empty list.
	eos_none := resolve_eos_tokens_3tier([], [], ['a', 'b'], 2)
	assert eos_none.tier == 0 && eos_none.eos_ids.len == 0
}

fn test_d3_15_multi_family_wire_dialect_translators() {
	// Verify all 15 wire dialects translate into canonical Qwen markup and parse cleanly via StreamParser.
	cases := [
		['qwen', '<think>plan</think><tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>', 'get_weather', 'Paris'],
		['dsml', '<｜DSML｜function_calls><｜DSML｜invoke name="get_weather"><｜DSML｜parameter name="city">Tokyo</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>', 'get_weather', 'Tokyo'],
		['ernie', '<thought>ernie step</thought><tool_call>{"name":"search","arguments":{"q":"rust"}}</tool_call>', 'search', 'rust'],
		['hy4', '<tool_calls><invoke name="calc">{"expr":"2+2"}</invoke></tool_calls>', 'calc', '2+2'],
		['atem_gemma', '<|thought|>gemma plan<|/thought|>call:lookup{id:"42"}', 'lookup', '42'],
		['pipe_tool', '<reasoning>step</reasoning><|tool_call|>{"name":"ping","arguments":{"host":"example"}}<|/tool_call|>', 'ping', 'example'],
		['ling32', '<|think|>ling<|/think|><|call|>fetch({"url":"https://example.com"})<|/call|>', 'fetch', 'https://example.com'],
		['xtml', '<xtml:think>xt</xtml:think><xtml:sideband>meta:1</xtml:sideband><xtml:call name="run">{"cmd":"ls"}</xtml:call>', 'run', 'ls'],
		['muse', '<muse_think>mt</muse_think><muse_tool name="edit">{"file":"a.v"}</muse_tool>', 'edit', 'a.v'],
		['mimo', '<mimo_think>mm</mimo_think><mimo_call>{"name":"stat","arguments":{"path":"tmp"}}</mimo_call>', 'stat', 'tmp'],
		['mistral', '[THINK]mis[/THINK][TOOL_CALLS][{"name":"weather","arguments":{"city":"Oslo"}}]', 'weather', 'Oslo'],
		['xml_attr', '<call name="grep" pattern="TODO" />', 'grep', 'TODO'],
		['argkey', '<tool name="read"><arg key="file">README.md</arg></tool>', 'read', 'README.md'],
		['channel_json', '<|channel|>analysis<|message|>plan<|end|><|channel|>commentary to=functions.deploy<|message|>{"env":"staging"}<|call|>', 'deploy', 'staging'],
		['pythonic', '[sum_nums(a="10", b="20")]', 'sum_nums', '10'],
	]
	for c in cases {
		d_name := c[0]
		raw := c[1]
		want_fn := c[2]
		want_val := c[3]
		d := parse_wire_dialect(d_name)
		// Auto-detect must agree for all non-qwen distinct wire formats
		if d_name != 'qwen' {
			assert detect_wire_dialect(raw) == d, 'auto-detect mismatch for ${d_name}'
		}
		deltas, tr := parse_with_wire_dialect(raw, .auto_detect, true)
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
	bad_deltas, bad_tr := parse_with_wire_dialect('<｜DSML｜invoke name="broken"><｜DSML｜parameter name="x">unclosed',
		.dsml, true)
	assert bad_tr.translated_calls == 0
	for dl in bad_deltas {
		assert dl.tool_call == none
	}
}

fn test_d3_16_quorum2_consensus_bash_canon_escape_audit_sandbox() {
	// 1. Bash canonicalization invariant: equivalent shell forms canonicalize identically.
	c1 := canonicalize_bash_command('cd . && ls   -l  -a  /tmp ;')
	c2 := canonicalize_bash_command('ls -al /tmp')
	assert c1 == c2, 'expected `${c1}` == `${c2}`'

	// 2. Quorum-2 semantic consensus proof: 2 semantically identical samples beat 1 higher-logprob outlier.
	samples := [
		QuorumSample{
			index:       0
			text:        ''
			tool_calls:  [ParsedToolCall{ name: 'bash', args: { 'command': 'cd . && ls -l -a /tmp;' } }]
			logprob_sum: -5.0
		},
		QuorumSample{
			index:       1
			text:        'outlier answer'
			logprob_sum: -0.5 // higher logprob, but singleton!
		},
		QuorumSample{
			index:       2
			text:        ''
			tool_calls:  [ParsedToolCall{ name: 'bash', args: { 'command': 'ls -al /tmp' } }]
			logprob_sum: -3.0
		},
	]
	qres := select_quorum2_consensus(samples)
	assert qres.quorum_reached && qres.agreement_count == 2 && qres.selected_index == 2

	// Disagreement fallback proof: picks highest-logprob non-hollow sample with quorum_reached=false.
	disagree := [
		QuorumSample{ index: 0, text: '', logprob_sum: -0.1 }, // hollow penalized
		QuorumSample{ index: 1, text: 'alpha', logprob_sum: -2.0 },
		QuorumSample{ index: 2, text: 'beta', logprob_sum: -1.0 },
	]
	qfall := select_quorum2_consensus(disagree)
	assert !qfall.quorum_reached && qfall.selected_index == 2 && qfall.selected_text == 'beta'

	// 3. Anti-loop stuck escape state machine proof.
	mut esc := StuckEscapeState{}
	assert check_stuck_escape(mut esc, 'grep:foo').action == .continue_ok
	assert check_stuck_escape(mut esc, 'grep:foo').action == .continue_ok
	v3 := check_stuck_escape(mut esc, 'grep:foo')
	assert v3.action == .inject_escape_nudge && v3.repeat_count == 3 && v3.nudge_prompt.len > 0
	assert check_stuck_escape(mut esc, 'grep:foo').action == .inject_escape_nudge
	v5 := check_stuck_escape(mut esc, 'grep:foo')
	assert v5.action == .force_abort_loop && v5.repeat_count == 5

	// 4. Pre-submit audit gate sabotage proof.
	ok_aud := audit_before_submit('Clean answer.', [ParsedToolCall{ name: 'read', args: { 'path': 'a.v' } }], true)
	assert ok_aud.passed && ok_aud.failures.len == 0

	bad_aud := audit_before_submit('<think>unclosed ```code ghp_secret123', [
		ParsedToolCall{ name: '', args: { 'cfg': '{bad_json' } },
	], true)
	assert !bad_aud.passed
	assert 'unclosed_think_tag' in bad_aud.failures
	assert 'unclosed_code_fence' in bad_aud.failures
	assert 'empty_tool_name_0' in bad_aud.failures
	assert 'malformed_tool_json_0_cfg' in bad_aud.failures

	hollow_aud := audit_before_submit('   ', [], true)
	assert !hollow_aud.passed && 'hollow_completion' in hollow_aud.failures

	// 5. Sandboxed run_python verification policy proof (pure V, zero .py files).
	py_ok := verify_python_sandbox_policy('x = sum([1, 2, 3])\nprint(x)')
	assert py_ok.allowed && py_ok.sandbox_flags == ['-I', '-S', '-B']

	py_bad := verify_python_sandbox_policy('import subprocess\neval("1+1")\nopen("/etc/passwd")')
	assert !py_bad.allowed && py_bad.blocked_reasons.len >= 3

	py_unbal := verify_python_sandbox_policy('x = (1 + 2')
	assert !py_unbal.allowed && 'unbalanced_delimiters' in py_unbal.blocked_reasons
}

// =========================================================================
// AdaptiveThink Elastic Tier Ladder & Clean Auto KV
// Prefix Preservation, Chosen-Token NLL w/ in_cand Guard, Auto-Answer-Max,
// Rejected-Optimization Guardrails)
// =========================================================================

fn test_w5_01_adaptive_think_tier_ladder_and_warn1_cutoff() {
	// 1. Default 4-tier ladder & thresholds
	def_cfg := AdaptiveThinkConfig{}
	assert def_cfg.tier_count == 4
	assert def_cfg.tiers == [1024, 4096, 12288, 32768]!
	assert def_cfg.warn1_pct == 60 && def_cfg.warn1_max == 32768 && def_cfg.warn2_pct == 85
	assert cl_approx_eq(def_cfg.conf_thr, f32(0.38), f32(1e-6))
	assert cl_approx_eq(def_cfg.nll_thr, f32(0.70), f32(1e-6))
	assert def_cfg.cue_thr == 2

	// 2. Starts at tiers[0] (1024) and promotes mid-stream strictly before warn1
	//    on each of the three uncertainty signals without resetting KV cache.
	mut ctrl := new_thinking_budget_controller(0, 'auto', f32(-1.0), true)
	assert ctrl.adaptive_enabled
	assert ctrl.auto_tier == 0 && ctrl.budget_tokens == 1024
	assert ctrl.adaptive.warn1_threshold() == 614 // 60% of 1024
	assert ctrl.adaptive.warn2_threshold() == 870 // 85% of 1024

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
	mut st_cut := new_thinking_budget_controller(0, 'auto', f32(-1.0), true)
	// Advance cleanly with high confidence / low NLL up to warn1 (614 tokens)
	mut warn1_fired_at := -1
	for i in 1 .. 615 {
		a := st_cut.observe_token_with_signals('step', true, f32(0.95), true, f32(0.05), true)
		if a == .inject_soft_warn {
			warn1_fired_at = i
		}
	}
	assert warn1_fired_at == 614
	assert st_cut.warned_1 && st_cut.auto_tier == 0 && st_cut.budget_tokens == 1024
	assert st_cut.first_forced_at == 613 // 0-based index of warn1

	// Adversarial post-warn1 bombardment: extreme low conf, extreme high NLL, and repeated cues
	// MUST NOT promote tier after warn1 has been reached.
	_ = st_cut.observe_token_with_signals('wait actually hmm let me reconsider', false, f32(0.01), true, f32(5.0), true)
	_ = st_cut.observe_token_with_signals('wait actually hmm let me reconsider', false, f32(0.01), true, f32(5.0), true)
	assert st_cut.auto_tier == 0 && st_cut.budget_tokens == 1024 && st_cut.adaptive.promotions == 0

	// 4. warn1_max cap verification when tier budget exceeds warn1_max
	mut capped_st := new_adaptive_think_state(AdaptiveThinkConfig{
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
	nll_unif, ok_unif := compute_chosen_token_nll(f32(0.0), [f32(0.0), 0.0, 0.0, 0.0], true)
	assert ok_unif && cl_approx_eq(nll_unif, f32(math.log(4.0)), f32(1e-5))

	// Extreme large logits [1000.0, 999.0] -> must not overflow exp(), NLL = ln(1 + e^-1) ≈ 0.3132617
	nll_big, ok_big := compute_chosen_token_nll(f32(1000.0), [f32(1000.0), 999.0], true)
	assert ok_big && cl_approx_eq(nll_big, f32(math.log(1.0 + math.exp(-1.0))), f32(1e-5))

	// 2. Sabotage proofs: out-of-shortlist (`in_cand == false`), NaN, Inf, and empty shortlist
	//    MUST return (0.0, false) and NEVER emit Inf/NaN or falsely promote AdaptiveThinkState.
	nll_out, ok_out := compute_chosen_token_nll(f32(-999.0), [f32(10.0), 9.0], false)
	assert !ok_out && nll_out == f32(0.0) && !math.is_nan(f64(nll_out)) && !math.is_inf(f64(nll_out), 0)

	nan_f32 := f32(math.nan())
	inf_f32 := f32(math.inf(1))
	nll_nan, ok_nan := compute_chosen_token_nll(nan_f32, [f32(1.0), 2.0], true)
	assert !ok_nan && nll_nan == f32(0.0)
	nll_inf_cand, ok_inf_cand := compute_chosen_token_nll(f32(1.0), [f32(1.0), inf_f32], true)
	assert !ok_inf_cand && nll_inf_cand == f32(0.0)
	nll_empty, ok_empty := compute_chosen_token_nll(f32(1.0), []f32{}, true)
	assert !ok_empty && nll_empty == f32(0.0)

	// Feed invalid (out-of-cand) NLL into AdaptiveThinkState -> must NOT trigger false promotion
	mut adapt := new_adaptive_think_state(AdaptiveThinkConfig{}, 0)
	assert !adapt.observe_signals(10, false, 'plain', f32(0.95), true, f32(99.0), false)
	assert adapt.tier_idx == 0 && !adapt.last_nll_valid

	// 3. Clean Auto KV prefix preservation gate `should_keep_decoded_stream`
	assert should_keep_decoded_stream(-1, 'stop')
	assert should_keep_decoded_stream(-1, 'tool_calls')
	assert !should_keep_decoded_stream(0, 'stop')      // forced at token 0 blocks KV overwrite
	assert !should_keep_decoded_stream(42, 'stop')     // forced mid-stream blocks KV overwrite
	assert !should_keep_decoded_stream(-1, 'length')   // length truncation blocks KV overwrite
	assert !should_keep_decoded_stream(10, 'length')   // both forced and length

	// 4. Soft-wrap prompt includes general tool-call wrap ("or the next tool call")
	mut wctrl := new_thinking_budget_controller(0, 'auto', f32(-1.0), true)
	wctrl.warned_1 = true
	assert wctrl.soft_warn_text().contains('or the next tool call')
	assert wctrl.soft_warn_text().contains('60%')
	wctrl.warned_2 = true
	assert wctrl.soft_warn_text().contains('or the next tool call')
	assert wctrl.soft_warn_text().contains('85%')

	// 5. Patch 0078 (fix-auto-answer-max) sabotage proof:
	//    thinking_budget = max_tokens - answer_reserve, while an early-ending think phase
	//    retains the FULL remaining `max_tokens - think_tokens_used` (NEVER clamped to answer_reserve).
	think_b := compute_auto_thinking_budget(4096, 512)
	assert think_b == 3584
	early_answer_limit := effective_answer_token_limit(4096, 120)
	assert early_answer_limit == 3976 // NOT clamped to 512!
	assert early_answer_limit > 512

	// 6. Rejected-optimization guardrails:
	//    answer_temp uniform/unset (-1.0 or 1.0) and DRAFT_CONFIDENCE unset.
	def_tb := ThinkingBudgetConfig{}
	assert def_tb.answer_temperature == f32(-1.0)
	mut uniform_ctrl := new_thinking_budget_controller_from_config(def_tb, false)
	assert cl_approx_eq(uniform_ctrl.effective_temperature(f32(1.0)), f32(1.0), f32(1e-6))
	assert verify_rejected_optimizations_off(def_tb.answer_temperature, '')
	assert verify_rejected_optimizations_off(f32(1.0), '')
	// Sabotage: lowered answer_temp or non-empty DRAFT_CONFIDENCE must trip guardrail.
	assert !verify_rejected_optimizations_off(f32(0.2), '')
	assert !verify_rejected_optimizations_off(f32(-1.0), '0.85')
}


fn test_quorum_consensus_litellm_guard_gaps() {
	// 1. truncation_artifact exemption: trailing-only U+FFFD with finish_reason == 'length'.
	assert is_truncation_artifact_only('hello world\xef\xbf\xbd', 'length')
	assert !is_truncation_artifact_only('hello world\xef\xbf\xbd', 'stop')
	assert !is_truncation_artifact_only('he\xef\xbf\xbdllo\xef\xbf\xbd', 'length')

	res_len := audit_before_submit_with_reason('hello world\xef\xbf\xbd', [], true, 'length')
	assert res_len.passed
	res_stop := audit_before_submit_with_reason('hello world\xef\xbf\xbd', [], true, 'stop')
	assert !res_stop.passed
	assert 'utf8_replacement_char' in res_stop.failures

	// 2. Fenced code blocks mask scaffold canary markers; outside fences [Agent Loop Hardstop] is caught.
	mut ic_fence := new_stream_integrity_checker()
	assert ic_fence.feed('Here is an example:\n```\n[Agent Loop Hardstop]\n[Thinking budget]\n```\nDone.').len == 0
	mut ic_leak := new_stream_integrity_checker()
	leaks := ic_leak.feed_with_reason('Oops [Agent Loop Hardstop] leaked\xef\xbf\xbd', 'length')
	assert 'esv_scaffold_marker:[Agent Loop Hardstop]' in leaks
	assert 'utf8_replacement_char' !in leaks

	// 3. SessionGrowthTracker: 512-session LRU, 2-turn warmup median, 8000-token gate, 3.0x over 4 turns.
	mut tracker := new_session_growth_tracker()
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
	line := format_guard_receipt_jsonl(GuardReceipt{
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
