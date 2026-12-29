// Scope: Native-RoPE long-context recall suite, strict <= 1.0% PPL regression gate, and deterministic JSON output.
// Targets: build_native_rope_probe_suite, score_long_context_probes, evaluate_long_context_suite, encode_long_context_report_json, verify_long_context_recall_conformance.
// Invariants: all 5 categories required, zero excluded tasks, native-RoPE-only semantic pass, fail-closed +1.38% PPL rejection and >1.0% ceiling ban, NaN/Inf/tamper rejection.
module truth

import json2
import math

fn make_all_five_passing_categories() []LongContextCategoryResult {
	probes := build_native_rope_probe_suite(2026, 256)
	mut scored_in := []LongContextProbeRecord{cap: probes.len}
	for p in probes {
		scored_in << LongContextProbeRecord{
			category: p.category
			prompt:   p.prompt
			expected: p.expected
			observed: p.expected
		}
	}
	mut cats := score_long_context_probes(scored_in) or { panic('unexpected probe error: ${err}') }
	cats << LongContextCategoryResult{
		category:     'ppl_regression_gate'
		sample_count: 1
		passed_count: 1
		pass_rate:    1.0
		passed:       true
	}
	return cats
}

fn test_build_probes_deterministic_and_unanswered() {
	a := build_native_rope_probe_suite(777, 128)
	b := build_native_rope_probe_suite(777, 128)
	assert a.len == 4
	for i := 0; i < a.len; i++ {
		assert a[i].category == b[i].category
		assert a[i].prompt == b[i].prompt
		assert a[i].expected == b[i].expected
		assert a[i].observed.len == 0
		assert !a[i].exact_match
	}
	// Pre-set exact_match must never bypass real observed == expected grading.
	mut spoofed := []LongContextProbeRecord{cap: a.len}
	for p in a {
		spoofed << LongContextProbeRecord{
			category:    p.category
			prompt:      p.prompt
			expected:    p.expected
			observed:    'wrong-value'
			exact_match: true
		}
	}
	res := score_long_context_probes(spoofed) or { panic(err) }
	for c in res {
		assert !c.passed
		assert c.passed_count == 0
		assert c.reason.starts_with('category_mismatch:')
	}
	// Trailing-space boundary prompt must distinguish "ledger_id" from "ledger_id ".
	mut saw_boundary := false
	for p in a {
		if p.category == 'boundary_split_recall' {
			saw_boundary = p.prompt.contains('"ledger_id "') && p.prompt.contains('"ledger_id"')
		}
	}
	assert saw_boundary
}

fn test_evaluate_long_context_positive_and_deterministic_json() {
	cats := make_all_five_passing_categories()
	inp := LongContextEvalInput{
		model_tag:               'test-native-rope'
		context_len:             65536
		is_native_rope:          true
		excluded_tasks:          0
		base_ppl:                5.40
		cand_ppl:                5.427 // +0.50%
		peak_kv_bytes:           67108864
		peak_vram_bytes:         134217728
		full_scan_prefill_tok_s: 2450.5
		decode_tok_s:            72.25
		categories:              cats
	}
	rep := evaluate_long_context_suite(inp, LongContextRecallConfig{}) or { panic(err) }
	assert rep.passed
	assert rep.failure_reasons.len == 0
	assert rep.sample_count == 5
	assert math.abs(rep.delta_ppl_pct - 0.5) <= 1e-9
	assert rep.peak_kv_bytes == 67108864
	assert rep.peak_vram_bytes == 134217728

	// Reverse category order must produce byte-identical JSON.
	rev_inp := LongContextEvalInput{
		...inp
		categories: cats.reverse()
	}
	rep_rev := evaluate_long_context_suite(rev_inp, LongContextRecallConfig{}) or { panic(err) }
	j1 := encode_long_context_report_json(rep)
	j2 := encode_long_context_report_json(rep_rev)
	assert j1 == j2
	decoded := json2.decode[json2.Any](j1) or { panic('invalid JSON emitted: ${err}') }
	obj := decoded.as_map()
	assert (obj['passed'] or { json2.Any(false) }).bool()
	assert (obj['sample_count'] or { json2.Any(0) }).int() == 5
	assert (obj['is_native_rope'] or { json2.Any(false) }).bool()
	assert (obj['excluded_tasks'] or { json2.Any(1) }).int() == 0
	assert (obj['categories'] or { json2.Any([]json2.Any{}) }).as_array().len == 5
}

fn test_evaluate_long_context_ppl_regression_and_sabotage_controls() {
	cats := make_all_five_passing_categories()
	base_inp := LongContextEvalInput{
		model_tag:               'test-regression'
		context_len:             65536
		is_native_rope:          true
		excluded_tasks:          0
		base_ppl:                5.40
		cand_ppl:                5.4745 // +1.3796%
		peak_kv_bytes:           1024
		peak_vram_bytes:         2048
		full_scan_prefill_tok_s: 1500.0
		decode_tok_s:            48.0
		categories:              cats
	}
	// Real negative fixture: +1.38% exceeds <= 1.0% ceiling.
	neg := evaluate_long_context_suite(base_inp, LongContextRecallConfig{}) or { panic(err) }
	assert !neg.passed
	assert neg.failure_reasons.any(it.contains('ppl_budget_exceeded'))
	mut ppl_cat_failed := false
	for c in neg.categories {
		if c.category == 'ppl_regression_gate' {
			ppl_cat_failed = !c.passed && c.reason.contains('ppl_budget_exceeded')
		}
	}
	assert ppl_cat_failed

	// Sabotage 1: drop multi_doc_bridge_qa category -> passed = false.
	mut dropped := []LongContextCategoryResult{}
	for c in cats {
		if c.category != 'multi_doc_bridge_qa' {
			dropped << c
		}
	}
	miss_rep := evaluate_long_context_suite(LongContextEvalInput{
		...base_inp
		cand_ppl:   5.41
		categories: dropped
	}, LongContextRecallConfig{}) or { panic(err) }
	assert !miss_rep.passed
	assert miss_rep.failure_reasons.any(it == 'missing_category:multi_doc_bridge_qa')

	// Sabotage 2: excluded_tasks > 0 -> passed = false.
	excl_rep := evaluate_long_context_suite(LongContextEvalInput{
		...base_inp
		cand_ppl:       5.41
		excluded_tasks: 1
	}, LongContextRecallConfig{}) or { panic(err) }
	assert !excl_rep.passed
	assert excl_rep.failure_reasons.any(it.starts_with('excluded_tasks_nonzero:'))

	// Sabotage 3: non-native RoPE claim -> passed = false.
	rope_rep := evaluate_long_context_suite(LongContextEvalInput{
		...base_inp
		cand_ppl:       5.41
		is_native_rope: false
	}, LongContextRecallConfig{}) or { panic(err) }
	assert !rope_rep.passed
	assert rope_rep.failure_reasons.any(it == 'non_native_rope_extension')

	// Sabotage 4: raising max_ppl_delta_pct above 1.0% MUST error fail-closed.
	if _ := evaluate_long_context_suite(LongContextEvalInput{
		...base_inp
		cand_ppl: 5.45
	}, LongContextRecallConfig{
		max_ppl_delta_pct: 2.0
	}) {
		assert false, 'expected error when max_ppl_delta_pct > 1.0'
	}

	// Sabotage 5: NaN/Inf/non-positive PPL and tampered pass_rate MUST error fail-closed.
	for bad_ppl in [0.0, -1.0, math.nan(), math.inf(1)] {
		if _ := evaluate_long_context_suite(LongContextEvalInput{
			...base_inp
			base_ppl: bad_ppl
		}, LongContextRecallConfig{}) {
			assert false, 'expected error for invalid base_ppl=${bad_ppl}'
		}
		if _ := evaluate_long_context_suite(LongContextEvalInput{
			...base_inp
			cand_ppl: bad_ppl
		}, LongContextRecallConfig{}) {
			assert false, 'expected error for invalid cand_ppl=${bad_ppl}'
		}
	}
	mut tampered := cats.clone()
	tampered[0] = LongContextCategoryResult{
		...tampered[0]
		sample_count: 2
		passed_count: 1
		pass_rate:    1.0
		passed:       true
	}
	if _ := evaluate_long_context_suite(LongContextEvalInput{
		...base_inp
		cand_ppl:   5.41
		categories: tampered
	}, LongContextRecallConfig{}) {
		assert false, 'expected error on tampered pass_rate mismatch'
	}

	// Conformance hook wired into truth.run_all_conformance passes.
	conf := verify_long_context_recall_conformance()
	assert conf.passed
	assert conf.max_abs_err <= 1e-9
}
