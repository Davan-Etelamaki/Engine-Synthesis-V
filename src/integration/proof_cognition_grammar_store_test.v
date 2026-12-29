// Grammar, template, and draft store proofs: NCM, offline toolchain, TTL,
// spec pipeline, factorspec, grammar mask, JSON FSM, xgrammar, replay/store.
module integration

import cognition.dfa
import cognition.grammar
import cognition.parser
import draft.control
import draft.methods
import draft.replay
import draft.store as draft_store
import draft.template
import json2
import math
import os
import recovery
import time
import tokenizer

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
	ds := methods.ncm_downsample_mean(z, 2)
	assert ds.len == 2
	assert math.abs(ds[0][0] - 2.0) < 1e-12 && math.abs(ds[0][1] - 15.0) < 1e-12
	assert math.abs(ds[1][0] - 6.0) < 1e-12 && math.abs(ds[1][1] - 35.0) < 1e-12
	assert methods.ncm_downsample_mean([][]f64{}, 2).len == 0
	assert methods.ncm_downsample_mean(z, 0).len == 0

	up_nn := methods.ncm_upsample(ds, 4, false)
	assert up_nn.len == 4
	assert math.abs(up_nn[0][0] - 2.0) < 1e-12 && math.abs(up_nn[1][0] - 2.0) < 1e-12
	assert math.abs(up_nn[2][0] - 6.0) < 1e-12 && math.abs(up_nn[3][0] - 6.0) < 1e-12

	up_lin := methods.ncm_upsample(ds, 5, true)
	assert up_lin.len == 5
	// Linear midpoint at t=2 should be exact average of 2.0 and 6.0 => 4.0
	assert math.abs(up_lin[2][0] - 4.0) < 1e-12
	assert methods.ncm_upsample([][]f64{}, 4, true).len == 0

	// Schedule validation + exact partition-of-unity across alphas
	if _ := methods.new_ncm_level_schedule([]int{}, 0.5) {
		assert false, 'empty schedule must fail'
	}
	if _ := methods.new_ncm_level_schedule([1, 4, 4], 0.5) {
		assert false, 'non-strictly-increasing schedule must fail'
	}
	for alpha in [0.0, 0.5, 1.0, 1.5] {
		sched := methods.default_ncm_schedule(alpha)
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
	sched3 := methods.new_ncm_level_schedule([1, 2, 4], 0.5) or { panic(err) }
	codebooks := [
		[[0.0, 0.0], [4.0, 25.0]],
		[[-2.0, -10.0], [2.0, 10.0]],
		[[-1.0, -5.0], [1.0, 5.0]],
	]
	vq := methods.new_ncm_multiscale_vq(sched3, 2, 2, codebooks, false) or { panic(err) }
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
	mask := methods.build_ncm_block_diagonal_mask(sched3)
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
	mut drafter := methods.new_ncm_coarse_to_fine_drafter(sched3, 1024, 16, true)
	p_full1 := drafter.propose_coarse_to_fine([u32(10), 20, 30], 4, 3)
	p_full2 := drafter.propose_coarse_to_fine([u32(10), 20, 30], 4, 3)
	assert p_full1.tokens == p_full2.tokens
	assert p_full1.mask_size == 7
	assert p_full1.codes_per_level.len == 3

	p_shallow := drafter.propose_coarse_to_fine([u32(10), 20, 30], 4, 1)
	assert p_full1.confidences[0] > p_shallow.confidences[0]

	// Conditioning corruptor: prob=1.0 strictly alters every code and perturbs downstream proposal
	corr := methods.new_ncm_conditioning_corruptor(1.0, 16, 12345)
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
	mut buf := control.new_drafter_capture_buffer(2)
	assert buf.max_samples == 2

	s1 := control.DrafterCaptureSample{
		prompt_hash:      1001
		token_ids:        [1, 2, 3]
		target_top_ids:   [10, 20]
		target_top_probs: [f32(0.7), 0.3]
		hidden_norm:      1.5
	}
	s2 := control.DrafterCaptureSample{
		prompt_hash:      1002
		token_ids:        [4, 5]
		target_top_ids:   [30]
		target_top_probs: [f32(1.0)]
		hidden_norm:      2.0
	}
	s3 := control.DrafterCaptureSample{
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
	if _ := buf.record_sample(control.DrafterCaptureSample{
		prompt_hash: 2001
		token_ids:   []int{}
	}) {
		assert false, 'empty token_ids must error'
	}
	if _ := buf.record_sample(control.DrafterCaptureSample{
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
	mut store := template.new_session_pattern_store(1000, 8, 6, 256)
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

	// JacobiProbe + DraftWidthController constructors
	jp := template.new_jacobi_probe(0.5)
	assert math.abs(jp.alpha - 0.5) < 1e-12

	// DraftWidthController: new_draft_width_controller bounds
	dw := template.new_draft_width_controller(2, 8, 4)
	assert dw.current_width == 4
}

// ============================================================================
// 16. draft/spec_pipeline.v
//     park_prefill, claim_prime, complete_prime, invalidate_slot
// ============================================================================

fn test_proof_draft_spec_pipeline_prime_queue() {
	mut q := control.new_dflash_prime_queue(2, 1000)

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
	mut d := grammar.new_factorspec_drafter([])
	assert d.constraints.len == 0

	// Boundary: empty target_field is ignored
	d.add_constraint(grammar.RelationalConstraint{
		target_field: ''
		kind:         .const_val
		literal:      'ignored'
	})
	assert d.constraints.len == 0

	// Normal: add const_val and equals_field rules
	d.add_constraint(grammar.RelationalConstraint{
		target_field: 'status'
		kind:         .const_val
		literal:      'ok'
	})
	d.add_constraint(grammar.RelationalConstraint{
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
		grammar.RelationalConstraint{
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
	mut bm := grammar.new_vocab_bitmask(70)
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
	mut ni := dfa.JsonNumberState{}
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
	mut nf := dfa.JsonNumberState{}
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
	mut n1 := dfa.JsonNumberState{}
	_, _ = n1.step_byte(`1`, true)
	assert n1.bitmask() != bm_zero

	// JsonGrammarFsm.allows_token_str: probe-only invariant + valid/invalid byte tokens
	mut fsm := dfa.new_json_grammar_fsm()
	assert fsm.allows_token_str('{"a":1}')
	assert !fsm.started // allows_token_str must not mutate FSM
	assert !fsm.allows_token_str('}')

	assert fsm.feed_str('{"a":')
	assert fsm.allows_token_str('42}')
	assert fsm.allows_token_str('"hi"}')
	assert !fsm.allows_token_str('01}') // leading zero rejected
	assert !fsm.allows_token_str([u8(`"`), 0x01, `"`].bytestr()) // unescaped control char rejected
}

// ============================================================================
// 21. cognition/response_template.v
//     current_field, has_more_fields, remaining_optional_fields
// ============================================================================

fn test_proof_response_template_field_introspection() {
	tpl := grammar.ResponseTemplate{
		name:   'item'
		syntax: .json
		fields: [
			grammar.TemplateField{
				name:       'id'
				field_type: 'integer'
				required:   true
			},
			grammar.TemplateField{
				name:       'label'
				field_type: 'string'
				required:   true
			},
			grammar.TemplateField{
				name:       'note'
				field_type: 'string'
				required:   false
			},
			grammar.TemplateField{
				name:       'tag'
				field_type: 'string'
				required:   false
			},
		]
	}
	mut ctrl := grammar.new_dynamic_template_controller({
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
	assert parser.reorder_tool_results([]tokenizer.ChatMessage{}).len == 0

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

	reordered := parser.reorder_tool_results(msgs)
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
	reordered_rev := parser.reorder_tool_results(rev)
	assert reordered_rev[1].tool_call_id == 'tc_c'
	assert reordered_rev[2].tool_call_id == 'tc_a'
}

// ============================================================================
// 23. cognition/xgrammar_cache.v
//     add_rule, set_suppressed, reset_buffer
// ============================================================================

fn test_proof_xgrammar_cache_tag_dispatcher_controls() {
	mut td := grammar.new_default_tag_dispatcher()
	base_rules := td.rules.len
	td.add_rule(grammar.TagDispatchRule{
		open_tag:  '[[TPL:'
		close_tag: ']]'
		action:    .activate_template
	})
	assert td.rules.len == base_rules + 1

	tpls := {
		'alpha': grammar.ResponseTemplate{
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
	mut sam := replay.new_replay_sam(8)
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
	sm_sam, _ := sam.match_suffix_sam_with_pos(3, 3, false)
	assert sm_sam.matched >= 3
	assert sm_sam.draft == [u32(40), 50, 60]

	// match_suffix: normal, boundary, and sabotage
	hist := [u32(1), 2, 3, 4, 5, 6, 1, 2, 3]
	ms := replay.match_suffix(hist, 3, 3)
	assert ms.matched == 3
	assert ms.draft == [u32(4), 5, 6]
	assert replay.match_suffix([u32(1), 2], 3, 2).draft.len == 0
	assert replay.match_suffix(hist, 3, 0).draft.len == 0
	// Sabotage: altering final token breaks suffix match
	assert replay.match_suffix([u32(1), 2, 3, 4, 5, 6, 1, 2, 99], 3, 3).draft.len == 0

	// ReplayBandit.mtp_agrees & record_veto
	mut bandit := replay.new_replay_bandit(8)
	strict_cfg := replay.ReplayConfig{
		relax_veto:  false
		gate_rounds: 1
	}
	relax_cfg := replay.ReplayConfig{
		relax_veto:  true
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
	assert !bandit.mtp_agrees(relax_cfg, [u32(10), 20], [u32(11), 20], 12)

	bandit.streak = 4
	bandit.replay_streak = 4
	bandit.record_veto()
	assert bandit.vetoes == 1
	assert bandit.streak == 0 && bandit.replay_streak == 0

	// EvDraftController: cond_accept_prob, expected_accepted, step_cost
	mut ev := replay.new_ev_draft_controller(4, true)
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
	st := replay.new_smart_tree_controller(true)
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
	assert draft_store.ngram_key([]u32{}, 2) == 0
	assert draft_store.ngram_key([u32(1)], 2) == 0
	assert draft_store.ngram_key([u32(1), 2], 0) == 0
	k12 := draft_store.ngram_key([u32(1), 2], 2)
	k21 := draft_store.ngram_key([u32(2), 1], 2)
	k2 := draft_store.ngram_key([u32(1), 2], 1)
	assert k12 != 0 && k21 != 0 && k2 != 0
	assert k12 != k21 && k12 != k2

	// In-memory store: insert (Boyer-Moore majority vote), bump_epoch, ingest_ladder,
	// ingest_sequence, predict_chain_readonly, predict_chain, record_attribution,
	// gs_hit_rate, gs_stats
	mut mem := draft_store.new_mmap_store('', 128)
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
	assert (mem.lookup(draft_store.ngram_key([u32(50), 51, 52], 3)) or { u32(0) }) == 53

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
	assert draft_store.effective_replay_cap(256, 8, 2, 8, false) == 256
	assert draft_store.effective_replay_cap(256, 8, 0, 8, true) == 256
	assert draft_store.effective_replay_cap(256, 8, 2, 8, true) == 64
	assert draft_store.effective_replay_cap(256, 8, 1, 64, true) == 8 // clamped at hybrid_h

	// File-backed open_mmap_file + persistence + corruption rejection + recovery.quarantine_and_rebuild_mmap
	tmp_dir := os.join_path(os.temp_dir(), 'esv_cov7_mmap_${os.getpid()}_${time.now().unix_nano()}')
	os.mkdir_all(tmp_dir) or { panic('mkdir failed: ${err}') }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mmap_path := os.join_path(tmp_dir, 'store.mmap')
	backup_dir := os.join_path(tmp_dir, 'quarantine')

	// Non-power-of-2 capacity must error
	if _ := draft_store.open_mmap_file(mmap_path, 3) {
		assert false, 'non-power-of-2 capacity must fail'
	}

	// Open, write, bump epoch, close, reopen and verify persistence
	mut fstore := draft_store.open_mmap_file(mmap_path, 64) or { panic('open_mmap_file create failed: ${err}') }
	fstore.ingest_sequence([u32(7), 8, 9, 10])
	_ = fstore.bump_epoch()
	fstore.close()

	mut reopened := draft_store.open_mmap_file(mmap_path, 64) or {
		panic('open_mmap_file reopen failed: ${err}')
	}
	assert reopened.is_file && reopened.epoch == 2
	assert reopened.predict_chain_readonly([u32(7), 8], 2) == [u32(9), 10]
	reopened.close()

	// Sabotage: corrupt file magic -> open_mmap_file must fail, then quarantine_and_rebuild_mmap recovers
	os.write_file(mmap_path, 'BADMAGIC_CORRUPT_PAYLOAD_0000000000000000000000000000000000000000') or {
		panic('write corrupt file failed: ${err}')
	}
	if _ := draft_store.open_mmap_file(mmap_path, 64) {
		assert false, 'corrupt mmap file must fail open_mmap_file'
	}

	mut rebuilt := draft_store.MmapStore{}
	mut rebuilt_ptr := &rebuilt
	mut rm := recovery.new_recovery_manager(backup_dir)
	q_path := rm.quarantine_and_rebuild_mmap(mmap_path, 64, fn [mut rebuilt_ptr] (p string, c int) ! {
		opened := draft_store.open_mmap_file(p, c)!
		unsafe {
			*rebuilt_ptr = opened
		}
	}) or {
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
