module truth

import json2
import math
import strings

// Native-RoPE long-context recall and strict perplexity-regression evaluation suite.
// Enforces all 5 canonical categories with zero excluded prefill tasks, native-RoPE-only
// semantic qualification, and a fail-closed <= 1.0% perplexity regression ceiling.

pub const max_allowed_ppl_delta_pct = 1.0
pub const required_long_context_categories = [
	'uuid_kv_recall',
	'overwrite_tracking',
	'boundary_split_recall',
	'multi_doc_bridge_qa',
	'ppl_regression_gate',
]

pub struct LongContextRecallConfig {
pub:
	max_ppl_delta_pct      f64 = max_allowed_ppl_delta_pct
	min_sample_count       int = 1
	min_category_pass_rate f64 = 1.0
}

pub struct LongContextCategoryResult {
pub:
	category     string
	sample_count int
	passed_count int
	pass_rate    f64
	passed       bool
	reason       string
}

pub struct LongContextProbeRecord {
pub:
	category    string
	prompt      string
	expected    string
	observed    string
	exact_match bool
}

pub struct LongContextEvalInput {
pub:
	model_tag               string
	context_len             int
	is_native_rope          bool
	excluded_tasks          int
	base_ppl                f64
	cand_ppl                f64
	peak_kv_bytes           u64
	peak_vram_bytes         u64
	full_scan_prefill_tok_s f64
	decode_tok_s            f64
	categories              []LongContextCategoryResult
}

pub struct LongContextEvalReport {
pub:
	model_tag               string
	context_len             int
	is_native_rope          bool
	excluded_tasks          int
	sample_count            int
	base_ppl                f64
	cand_ppl                f64
	delta_ppl_pct           f64
	max_ppl_delta_pct       f64
	peak_kv_bytes           u64
	peak_vram_bytes         u64
	full_scan_prefill_tok_s f64
	decode_tok_s            f64
	categories              []LongContextCategoryResult
	passed                  bool
	failure_reasons         []string
}

fn format_deterministic_uuid(mut rng SplitMix64) string {
	a := rng.next()
	b := rng.next()
	p1 := u32(a >> 32)
	p2 := u16((a >> 16) & 0xffff)
	p3 := u16((a & 0x0fff) | 0x4000)
	p4 := u16(((b >> 48) & 0x3fff) | 0x8000)
	p5 := b & u64(0x0000ffffffffffff)
	return '${p1:08x}-${p2:04x}-${p3:04x}-${p4:04x}-${p5:012x}'
}

// build_native_rope_probe_suite constructs deterministic probes for the 4 generative
// recall categories (UUID key/value recall, 3x overwrite tracking, trailing-space
// tokenizer boundary-split key recall, and low-lexical-overlap multi-doc bridge QA).
// Observed responses are intentionally left empty until executed by a live model runner.
pub fn build_native_rope_probe_suite(seed u64, decoy_span_hint int) []LongContextProbeRecord {
	mut rng := SplitMix64{
		state: if seed == 0 { u64(0x51e7a9c3d4b28f11) } else { seed }
	}
	span := if decoy_span_hint > 0 { decoy_span_hint } else { 64 }
	k1 := format_deterministic_uuid(mut rng)
	v1 := format_deterministic_uuid(mut rng)
	k2 := format_deterministic_uuid(mut rng)
	v2 := format_deterministic_uuid(mut rng)
	ow_v1 := format_deterministic_uuid(mut rng)
	ow_v2 := format_deterministic_uuid(mut rng)
	ow_v3 := format_deterministic_uuid(mut rng)
	bs_val := format_deterministic_uuid(mut rng)
	bs_decoy := format_deterministic_uuid(mut rng)
	bridge_city := 'Oulu'
	return [
		LongContextProbeRecord{
			category: 'uuid_kv_recall'
			prompt:   'Record ${k1} => ${v1}\nRecord ${k2} => ${v2}\n(span_hint=${span})\nReturn the exact value stored under key ${k2}.'
			expected: v2
		},
		LongContextProbeRecord{
			category: 'overwrite_tracking'
			prompt:   'slot_state = ${ow_v1}\nslot_state = ${ow_v2}\nslot_state = ${ow_v3}\n(span_hint=${span})\nReturn the final assigned value of slot_state.'
			expected: ow_v3
		},
		LongContextProbeRecord{
			category: 'boundary_split_recall'
			prompt:   'Key "ledger_id" => ${bs_decoy}\nKey "ledger_id " => ${bs_val}\n(span_hint=${span})\nReturn the exact value mapped to the key with the trailing space "ledger_id ".'
			expected: bs_val
		},
		LongContextProbeRecord{
			category: 'multi_doc_bridge_qa'
			prompt:   'Document A: The northern telemetry relay station is maintained by Project Boreal.\nDocument B: Project Boreal moved its primary hardware bay to ${bridge_city}.\n(span_hint=${span})\nWhich municipality now houses the primary hardware bay of the group overseeing the northern telemetry relay station?'
			expected: bridge_city
		},
	]
}

// score_long_context_probes aggregates generative probe outputs into canonical sorted
// category results using strict exact-match grading (never trusting pre-set booleans).
pub fn score_long_context_probes(probes []LongContextProbeRecord) ![]LongContextCategoryResult {
	if probes.len == 0 {
		return error('score_long_context_probes requires at least one probe record')
	}
	mut totals := map[string]int{}
	mut passes := map[string]int{}
	for idx, p in probes {
		cat := p.category.trim_space()
		if cat.len == 0 {
			return error('score_long_context_probes empty category at index ${idx}')
		}
		exp := p.expected.trim_space()
		if exp.len == 0 {
			return error('score_long_context_probes empty expected answer for category "${cat}" at index ${idx}')
		}
		obs := p.observed.trim_space()
		totals[cat] = (totals[cat] or { 0 }) + 1
		if obs.len > 0 && obs == exp {
			passes[cat] = (passes[cat] or { 0 }) + 1
		}
	}
	mut cats := totals.keys()
	cats.sort()
	mut out := []LongContextCategoryResult{cap: cats.len}
	for cat in cats {
		sc := totals[cat]
		pc := passes[cat] or { 0 }
		rate := f64(pc) / f64(sc)
		ok := pc == sc
		out << LongContextCategoryResult{
			category:     cat
			sample_count: sc
			passed_count: pc
			pass_rate:    rate
			passed:       ok
			reason:       if ok { '' } else { 'category_mismatch:${pc}/${sc}' }
		}
	}
	return out
}

// evaluate_long_context_suite validates config invariants, all 5 required evaluation
// categories, native-RoPE-only qualification, zero excluded prefill tasks, throughput
// completeness, and the strict <= 1.0% perplexity regression ceiling (fail-closed).
pub fn evaluate_long_context_suite(inp LongContextEvalInput, cfg LongContextRecallConfig) !LongContextEvalReport {
	if !is_finite_f64(cfg.max_ppl_delta_pct) || cfg.max_ppl_delta_pct <= 0.0
		|| cfg.max_ppl_delta_pct > max_allowed_ppl_delta_pct {
		return error('long_context_eval: max_ppl_delta_pct ${cfg.max_ppl_delta_pct} outside (0, ${max_allowed_ppl_delta_pct}]')
	}
	if cfg.min_sample_count < 1 {
		return error('long_context_eval: min_sample_count must be >= 1')
	}
	if !is_finite_f64(cfg.min_category_pass_rate) || cfg.min_category_pass_rate <= 0.0
		|| cfg.min_category_pass_rate > 1.0 {
		return error('long_context_eval: min_category_pass_rate must be finite in (0, 1]')
	}
	if inp.context_len <= 0 {
		return error('long_context_eval: context_len must be > 0')
	}
	if inp.excluded_tasks < 0 {
		return error('long_context_eval: excluded_tasks must be >= 0')
	}
	if !is_finite_f64(inp.base_ppl) || inp.base_ppl <= 0.0 {
		return error('long_context_eval: base_ppl must be finite and > 0')
	}
	if !is_finite_f64(inp.cand_ppl) || inp.cand_ppl <= 0.0 {
		return error('long_context_eval: cand_ppl must be finite and > 0')
	}
	if !is_finite_f64(inp.full_scan_prefill_tok_s) || inp.full_scan_prefill_tok_s < 0.0 {
		return error('long_context_eval: full_scan_prefill_tok_s must be finite and >= 0')
	}
	if !is_finite_f64(inp.decode_tok_s) || inp.decode_tok_s < 0.0 {
		return error('long_context_eval: decode_tok_s must be finite and >= 0')
	}
	delta_ppl_pct := (inp.cand_ppl - inp.base_ppl) / inp.base_ppl * 100.0
	if !is_finite_f64(delta_ppl_pct) {
		return error('long_context_eval: delta_ppl_pct is non-finite')
	}

	mut reasons := []string{}
	if !inp.is_native_rope {
		reasons << 'non_native_rope_extension'
	}
	if inp.excluded_tasks > 0 {
		reasons << 'excluded_tasks_nonzero:${inp.excluded_tasks}'
	}
	if inp.full_scan_prefill_tok_s <= 0.0 {
		reasons << 'prefill_throughput_missing'
	}
	if inp.decode_tok_s <= 0.0 {
		reasons << 'decode_throughput_missing'
	}
	if delta_ppl_pct > cfg.max_ppl_delta_pct {
		reasons << 'ppl_budget_exceeded:${delta_ppl_pct:.4f}>${cfg.max_ppl_delta_pct:.4f}'
	}

	mut seen := map[string]bool{}
	mut sorted_cats := []LongContextCategoryResult{cap: inp.categories.len}
	for c in inp.categories {
		cat := c.category.trim_space()
		if cat.len == 0 {
			return error('long_context_eval: empty category name')
		}
		if cat in seen {
			return error('long_context_eval: duplicate category "${cat}"')
		}
		seen[cat] = true
		if c.sample_count < 0 || c.passed_count < 0 || c.passed_count > c.sample_count {
			return error('long_context_eval: invalid counts for category "${cat}": ${c.passed_count}/${c.sample_count}')
		}
		if !is_finite_f64(c.pass_rate) || c.pass_rate < 0.0 || c.pass_rate > 1.0 {
			return error('long_context_eval: non-finite or out-of-range pass_rate for category "${cat}"')
		}
		computed_rate := if c.sample_count > 0 { f64(c.passed_count) / f64(c.sample_count) } else { 0.0 }
		if c.sample_count > 0 && math.abs(c.pass_rate - computed_rate) > 1e-9 {
			return error('long_context_eval: pass_rate mismatch for category "${cat}" (got=${c.pass_rate}, computed=${computed_rate})')
		}
		mut cat_ok := c.sample_count >= cfg.min_sample_count && computed_rate >= cfg.min_category_pass_rate
		mut cat_reason := c.reason
		if c.sample_count < cfg.min_sample_count {
			cat_ok = false
			cat_reason = 'insufficient_samples:${c.sample_count}<${cfg.min_sample_count}'
			reasons << 'insufficient_samples:${cat}'
		} else if computed_rate < cfg.min_category_pass_rate {
			cat_ok = false
			if cat_reason.len == 0 {
				cat_reason = 'pass_rate_below_threshold:${computed_rate:.4f}<${cfg.min_category_pass_rate:.4f}'
			}
			reasons << 'category_failed:${cat}'
		}
		if cat == 'ppl_regression_gate' && delta_ppl_pct > cfg.max_ppl_delta_pct {
			cat_ok = false
			cat_reason = 'ppl_budget_exceeded:${delta_ppl_pct:.4f}>${cfg.max_ppl_delta_pct:.4f}'
		}
		sorted_cats << LongContextCategoryResult{
			category:     cat
			sample_count: c.sample_count
			passed_count: c.passed_count
			pass_rate:    computed_rate
			passed:       cat_ok
			reason:       cat_reason
		}
	}
	sorted_cats.sort_with_compare(fn (a &LongContextCategoryResult, b &LongContextCategoryResult) int {
		if a.category < b.category {
			return -1
		}
		if a.category > b.category {
			return 1
		}
		return 0
	})

	for req in required_long_context_categories {
		if req !in seen {
			reasons << 'missing_category:${req}'
		}
	}

	mut total_samples := 0
	for c in sorted_cats {
		total_samples += c.sample_count
	}
	if total_samples < cfg.min_sample_count {
		reasons << 'total_samples_insufficient:${total_samples}<${cfg.min_sample_count}'
	}

	return LongContextEvalReport{
		model_tag:               inp.model_tag
		context_len:             inp.context_len
		is_native_rope:          inp.is_native_rope
		excluded_tasks:          inp.excluded_tasks
		sample_count:            total_samples
		base_ppl:                inp.base_ppl
		cand_ppl:                inp.cand_ppl
		delta_ppl_pct:           delta_ppl_pct
		max_ppl_delta_pct:       cfg.max_ppl_delta_pct
		peak_kv_bytes:           inp.peak_kv_bytes
		peak_vram_bytes:         inp.peak_vram_bytes
		full_scan_prefill_tok_s: inp.full_scan_prefill_tok_s
		decode_tok_s:            inp.decode_tok_s
		categories:              sorted_cats
		passed:                  reasons.len == 0
		failure_reasons:         reasons
	}
}

// encode_long_context_report_json serializes a report into deterministic key-ordered JSON.
pub fn encode_long_context_report_json(rep LongContextEvalReport) string {
	mut sb := strings.new_builder(512)
	sb.write_string('{"model_tag":')
	sb.write_string(json2.Any(rep.model_tag).json_str())
	sb.write_string(',"context_len":${rep.context_len}')
	sb.write_string(',"is_native_rope":${rep.is_native_rope}')
	sb.write_string(',"excluded_tasks":${rep.excluded_tasks}')
	sb.write_string(',"sample_count":${rep.sample_count}')
	sb.write_string(',"base_ppl":${rep.base_ppl:.6f}')
	sb.write_string(',"cand_ppl":${rep.cand_ppl:.6f}')
	sb.write_string(',"delta_ppl_pct":${rep.delta_ppl_pct:.6f}')
	sb.write_string(',"max_ppl_delta_pct":${rep.max_ppl_delta_pct:.6f}')
	sb.write_string(',"peak_kv_bytes":${rep.peak_kv_bytes}')
	sb.write_string(',"peak_vram_bytes":${rep.peak_vram_bytes}')
	sb.write_string(',"full_scan_prefill_tok_s":${rep.full_scan_prefill_tok_s:.4f}')
	sb.write_string(',"decode_tok_s":${rep.decode_tok_s:.4f}')
	sb.write_string(',"passed":${rep.passed}')
	sb.write_string(',"failure_reasons":[')
	for i, r in rep.failure_reasons {
		if i > 0 {
			sb.write_u8(`,`)
		}
		sb.write_string(json2.Any(r).json_str())
	}
	sb.write_string('],"categories":[')
	for i, c in rep.categories {
		if i > 0 {
			sb.write_u8(`,`)
		}
		sb.write_string('{"category":')
		sb.write_string(json2.Any(c.category).json_str())
		sb.write_string(',"sample_count":${c.sample_count}')
		sb.write_string(',"passed_count":${c.passed_count}')
		sb.write_string(',"pass_rate":${c.pass_rate:.6f}')
		sb.write_string(',"passed":${c.passed}')
		sb.write_string(',"reason":')
		sb.write_string(json2.Any(c.reason).json_str())
		sb.write_u8(`}`)
	}
	sb.write_string(']}')
	return sb.str()
}

// verify_long_context_recall_conformance executes positive and negative self-checks
// covering probe generation, exact-match grading, <= 1.0% PPL gating, and JSON encoding.
pub fn verify_long_context_recall_conformance() ConformanceResult {
	base_probes := build_native_rope_probe_suite(42, 128)
	if base_probes.len != 4 {
		return ConformanceResult{
			vector_name: 'long_context_recall_eval'
			passed:      false
			max_abs_err: 1.0
			detail:      'expected 4 generative probes, got ${base_probes.len}'
		}
	}
	mut answered := []LongContextProbeRecord{cap: base_probes.len}
	for p in base_probes {
		answered << LongContextProbeRecord{
			category: p.category
			prompt:   p.prompt
			expected: p.expected
			observed: p.expected
		}
	}
	mut cats := score_long_context_probes(answered) or {
		return ConformanceResult{
			vector_name: 'long_context_recall_eval'
			passed:      false
			max_abs_err: 1.0
			detail:      'score_long_context_probes failed: ${err}'
		}
	}
	cats << LongContextCategoryResult{
		category:     'ppl_regression_gate'
		sample_count: 1
		passed_count: 1
		pass_rate:    1.0
		passed:       true
	}
	pos_inp := LongContextEvalInput{
		model_tag:               'conformance-native-rope'
		context_len:             32768
		is_native_rope:          true
		excluded_tasks:          0
		base_ppl:                5.40
		cand_ppl:                5.427
		peak_kv_bytes:           1048576
		peak_vram_bytes:         2097152
		full_scan_prefill_tok_s: 1200.0
		decode_tok_s:            64.0
		categories:              cats
	}
	pos_rep := evaluate_long_context_suite(pos_inp, LongContextRecallConfig{}) or {
		return ConformanceResult{
			vector_name: 'long_context_recall_eval'
			passed:      false
			max_abs_err: 1.0
			detail:      'positive suite failed: ${err}'
		}
	}
	pos_json := encode_long_context_report_json(pos_rep)
	_ := json2.decode[json2.Any](pos_json) or {
		return ConformanceResult{
			vector_name: 'long_context_recall_eval'
			passed:      false
			max_abs_err: 1.0
			detail:      'invalid JSON emitted: ${err}'
		}
	}
	neg_inp := LongContextEvalInput{
		model_tag:               'conformance-ppl-regression'
		context_len:             32768
		is_native_rope:          true
		excluded_tasks:          0
		base_ppl:                5.40
		cand_ppl:                5.4745
		peak_kv_bytes:           1048576
		peak_vram_bytes:         2097152
		full_scan_prefill_tok_s: 1200.0
		decode_tok_s:            64.0
		categories:              cats
	}
	neg_rep := evaluate_long_context_suite(neg_inp, LongContextRecallConfig{}) or {
		return ConformanceResult{
			vector_name: 'long_context_recall_eval'
			passed:      false
			max_abs_err: 1.0
			detail:      'negative ppl suite errored unexpectedly: ${err}'
		}
	}
	mut saw_ppl_err := false
	for r in neg_rep.failure_reasons {
		if r.contains('ppl_budget_exceeded') {
			saw_ppl_err = true
		}
	}
	mut ceiling_rejected := false
	if _ := evaluate_long_context_suite(pos_inp, LongContextRecallConfig{
		max_ppl_delta_pct: 2.0
	}) {
		ceiling_rejected = false
	} else {
		ceiling_rejected = true
	}
	delta_err := math.abs(pos_rep.delta_ppl_pct - 0.5)
	ok := pos_rep.passed && !neg_rep.passed && saw_ppl_err && ceiling_rejected && delta_err <= 1e-9
	return ConformanceResult{
		vector_name: 'long_context_recall_eval'
		passed:      ok
		max_abs_err: delta_err
		detail:      'pos=${pos_rep.passed} ppl_neg=${!neg_rep.passed && saw_ppl_err} ceil_rej=${ceiling_rejected}'
	}
}
