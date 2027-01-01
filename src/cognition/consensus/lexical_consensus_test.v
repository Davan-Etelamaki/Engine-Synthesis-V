// Scope: Normalized lexical consensus uncertainty engine unit and performance proofs.
// Targets: normalize_consensus_text, fnv1a_64_hash, insert_consensus_sample, evaluate_lexical_consensus.
// Invariants: exact analytical entropy/dominance/risk bounds, collision safety, fail-closed validation, <50ms/1000 evals.
module consensus

import cognition.parser
import math
import time

fn approx_eq_consensus(a f64, b f64, tol f64) bool {
	return math.abs(a - b) <= tol
}

fn test_normalize_consensus_text_canonicalization() {
	assert normalize_consensus_text('  Hello   WORLD!  ') == 'hello world'
	assert normalize_consensus_text('"Paris."') == 'paris'
	assert normalize_consensus_text("'Paris.'") == 'paris'
	assert normalize_consensus_text('`Paris?`') == 'paris'
	assert normalize_consensus_text('```  "42,"  ```') == '42'
	assert normalize_consensus_text('foo\t\n  bar\r\n baz;:.,!?') == 'foo bar baz'
	assert normalize_consensus_text('   ') == ''
	assert normalize_consensus_text('""') == ''
	// Unmatched single quote is preserved rather than truncated.
	assert normalize_consensus_text('"') == '"'
	// Asymmetric quotes are not stripped.
	assert normalize_consensus_text('"hello\'') == '"hello\''
}

fn test_lexical_consensus_unanimous() {
	samples := [
		'Paris',
		'  paris. ',
		'"PARIS!"',
		'`Paris?`',
		"'  paris, '",
	]
	res := evaluate_lexical_consensus(samples, default_consensus_alpha, 0.25) or {
		panic('unexpected error: ${err}')
	}
	assert res.sample_count == 5
	assert res.cluster_count == 1
	assert res.winning_text == 'Paris'
	assert res.winning_count == 5
	assert approx_eq_consensus(res.modal_dominance, 1.0, 1e-12)
	assert approx_eq_consensus(res.normalized_entropy, 0.0, 1e-12)
	assert approx_eq_consensus(res.risk_score, 0.0, 1e-12)
	assert !res.uncertain
	assert res.clusters.len == 1
	assert res.clusters[0].normalized == 'paris'
	assert res.clusters[0].count == 5
	assert approx_eq_consensus(res.clusters[0].weight, 1.0, 1e-12)
}

fn test_lexical_consensus_maximum_divergence() {
	samples := ['Alpha', 'Beta', 'Gamma', 'Delta']
	res := evaluate_lexical_consensus(samples, 0.5, 0.5) or {
		panic('unexpected error: ${err}')
	}
	assert res.sample_count == 4
	assert res.cluster_count == 4
	assert res.winning_text == 'Alpha'
	assert res.winning_count == 1
	assert approx_eq_consensus(res.modal_dominance, 0.25, 1e-12)
	assert approx_eq_consensus(res.normalized_entropy, 1.0, 1e-12)
	assert approx_eq_consensus(res.risk_score, 0.875, 1e-12)
	assert res.uncertain
}

fn test_lexical_consensus_split_majority_exact_analytical() {
	samples := ['Yes.', '  yes  ', '"YES!"', 'No']
	alpha := 0.5
	res := evaluate_lexical_consensus(samples, alpha, 0.5) or {
		panic('unexpected error: ${err}')
	}
	expected_h := -(0.75 * math.log(0.75) + 0.25 * math.log(0.25)) / math.log(4.0)
	expected_w_max := 0.75
	expected_risk := alpha * expected_h + (1.0 - alpha) * (1.0 - expected_w_max)

	assert res.sample_count == 4
	assert res.cluster_count == 2
	assert res.winning_text == 'Yes.'
	assert res.winning_count == 3
	assert approx_eq_consensus(res.modal_dominance, expected_w_max, 1e-9)
	assert approx_eq_consensus(res.normalized_entropy, expected_h, 1e-9)
	assert approx_eq_consensus(res.risk_score, expected_risk, 1e-9)
	assert !res.uncertain
	assert res.clusters[0].count == 3
	assert res.clusters[1].count == 1
	assert res.clusters[1].normalized == 'no'
}

fn test_lexical_consensus_single_sample_and_alpha_extremes() {
	single := evaluate_lexical_consensus(['only answer'], 0.5, 0.0) or {
		panic('unexpected error: ${err}')
	}
	assert single.sample_count == 1
	assert single.cluster_count == 1
	assert approx_eq_consensus(single.normalized_entropy, 0.0, 1e-12)
	assert approx_eq_consensus(single.modal_dominance, 1.0, 1e-12)
	assert approx_eq_consensus(single.risk_score, 0.0, 1e-12)
	assert !single.uncertain

	// alpha = 0.0 uses pure modal disagreement (1 - w_max).
	samples := ['A', 'A', 'A', 'B']
	pure_modal := evaluate_lexical_consensus(samples, 0.0, 0.25) or {
		panic('unexpected error: ${err}')
	}
	assert approx_eq_consensus(pure_modal.risk_score, 0.25, 1e-12)
	// Exact equality with threshold is not uncertain (strict >).
	assert !pure_modal.uncertain

	// alpha = 1.0 uses pure normalized entropy.
	pure_entropy := evaluate_lexical_consensus(samples, 1.0, 0.4) or {
		panic('unexpected error: ${err}')
	}
	expected_h := -(0.75 * math.log(0.75) + 0.25 * math.log(0.25)) / math.log(4.0)
	assert approx_eq_consensus(pure_entropy.risk_score, expected_h, 1e-9)
	assert pure_entropy.uncertain
}

fn test_lexical_consensus_hash_collision_guard() {
	mut clusters := []MutableConsensusCluster{}
	mut buckets := map[u64][]int{}
	forced_hash := u64(0x123456789abcdef0)
	insert_consensus_sample(mut clusters, mut buckets, 'First', 'first', forced_hash, 0)
	insert_consensus_sample(mut clusters, mut buckets, 'Second', 'second', forced_hash, 1)
	insert_consensus_sample(mut clusters, mut buckets, 'FIRST.', 'first', forced_hash, 2)

	assert clusters.len == 2
	assert buckets[forced_hash].len == 2
	assert clusters[0].normalized == 'first'
	assert clusters[0].count == 2
	assert clusters[1].normalized == 'second'
	assert clusters[1].count == 1
}

fn test_lexical_consensus_fail_closed_validation() {
	mut failed := false
	_ := evaluate_lexical_consensus([]string{}, 0.5, 0.5) or {
		failed = true
		LexicalConsensusResult{}
	}
	assert failed

	invalid_alphas := [math.nan(), math.inf(1), math.inf(-1), -0.001, 1.001]
	for a in invalid_alphas {
		mut alpha_failed := false
		_ := evaluate_lexical_consensus(['ok'], a, 0.5) or {
			alpha_failed = true
			LexicalConsensusResult{}
		}
		assert alpha_failed
	}

	invalid_thresholds := [math.nan(), math.inf(1), math.inf(-1), -0.001, 1.001]
	for t in invalid_thresholds {
		mut thresh_failed := false
		_ := evaluate_lexical_consensus(['ok'], 0.5, t) or {
			thresh_failed = true
			LexicalConsensusResult{}
		}
		assert thresh_failed
	}
}

fn test_lexical_consensus_microbenchmark_1000_evals_under_50ms() {
	samples := [
		'  The answer is 42. ',
		'"the   answer is 42!"',
		'`The answer is 42`',
		'The answer is 42?',
		'The answer is 41.',
		'  the answer is 41 ',
		'The answer is 43.',
		'The answer is 42;',
	]
	sw := time.new_stopwatch()
	mut checksum := 0.0
	for _ in 0 .. 1000 {
		res := evaluate_lexical_consensus(samples, 0.5, 0.5) or {
			panic('unexpected benchmark error: ${err}')
		}
		checksum += res.risk_score
	}
	elapsed_ms := f64(sw.elapsed().microseconds()) / 1000.0
	assert checksum > 0.0
	assert elapsed_ms < 50.0, 'expected 1000 evaluations of K=8 in <50ms, took ${elapsed_ms:.3f}ms'
}

fn test_lexical_consensus_pdf_cjk_unicode_and_ascii_fast_path() {
	// Zero-alloc ASCII fast path returns identical canonical string.
	clean := 'already normalized 42'
	assert normalize_consensus_text(clean) == clean

	// PDF ligatures, soft-hyphen line wraps, and fullwidth ASCII collapse into one cluster.
	pdf_samples := ['o\uFB03ce', 'Office!', '  office  ', 'o\uFB03ce.']
	pdf_res := evaluate_lexical_consensus(pdf_samples, default_consensus_alpha, 0.25) or {
		panic('unexpected error: ${err}')
	}
	assert pdf_res.cluster_count == 1
	assert pdf_res.winning_count == 4
	assert approx_eq_consensus(pdf_res.risk_score, 0.0, 1e-12)
	assert pdf_res.clusters[0].normalized == 'office'

	wrap_samples := ['inter\u00AD\nnational', 'International.', '  INTERNATIONAL ']
	wrap_res := evaluate_lexical_consensus(wrap_samples, default_consensus_alpha, 0.25) or {
		panic('unexpected error: ${err}')
	}
	assert wrap_res.cluster_count == 1
	assert wrap_res.clusters[0].normalized == 'international'

	fw_samples := ['Ｈｅｌｌｏ\u3000Ｗｏｒｌｄ', 'hello world', '  Hello World! ']
	fw_res := evaluate_lexical_consensus(fw_samples, default_consensus_alpha, 0.25) or {
		panic('unexpected error: ${err}')
	}
	assert fw_res.cluster_count == 1
	assert fw_res.clusters[0].normalized == 'hello world'

	cjk_samples := ['東京タワー', '  東京タワー  ', '東京タワー.']
	cjk_res := evaluate_lexical_consensus(cjk_samples, default_consensus_alpha, 0.25) or {
		panic('unexpected error: ${err}')
	}
	assert cjk_res.cluster_count == 1
	assert cjk_res.clusters[0].normalized == '東京 京タ タワ ワー'
}

fn test_session_growth_tracker_concurrent_record_turn() {
	mut tracker := new_session_growth_tracker()
	n_threads := 8
	per_thread := 64
	mut threads := []thread bool{cap: n_threads}
	for tid in 0 .. n_threads {
		threads << spawn fn [mut tracker, tid, per_thread] () bool {
			sid := 'sess-${tid}'
			for _ in 0 .. per_thread {
				if tracker.record_turn(sid, 100) {
					return false
				}
			}
			return true
		}()
	}
	for t in threads {
		assert t.wait()
	}
	tracker.mu.@lock()
	seq := tracker.seq
	sess_len := tracker.sessions.len
	tracker.mu.unlock()
	assert seq == u64(n_threads * per_thread)
	assert sess_len == n_threads
	for tid in 0 .. n_threads {
		sid := 'sess-${tid}'
		tracker.mu.@lock()
		tc := (tracker.sessions[sid] or { SessionGrowthEntry{} }).turn_count
		tracker.mu.unlock()
		assert tc == per_thread
	}
}

fn test_quorum_audit_json_and_fullwidth_boundaries() {
	// Line 300: each branch of (tval.starts_with('{') || tval.starts_with('[')) triggers JSON validation.
	res_obj := audit_before_submit_with_reason('ok', [
		parser.ParsedToolCall{
			name: 'run'
			args: {
				'obj': '{bad'
			}
		},
	], false, 'stop')
	assert !res_obj.passed
	assert 'malformed_tool_json_0_obj' in res_obj.failures

	res_arr := audit_before_submit_with_reason('ok', [
		parser.ParsedToolCall{
			name: 'run'
			args: {
				'arr': '[bad'
			}
		},
	], false, 'stop')
	assert !res_arr.passed
	assert 'malformed_tool_json_0_arr' in res_arr.failures

	res_plain := audit_before_submit_with_reason('ok', [
		parser.ParsedToolCall{
			name: 'run'
			args: {
				'plain': 'hello'
			}
		},
	], false, 'stop')
	assert res_plain.passed

	// Line 465: exact upper boundary b2 == 0x9E (U+FF5E -> '~'), lower 0x80 -> '`', out-of-range 0x9F unchanged.
	assert fold_fullwidth_ascii('\xef\xbd\x9e') == '~'
	assert fold_fullwidth_ascii('\xef\xbd\x80') == '`'
	assert fold_fullwidth_ascii('\xef\xbd\x9f') == '\xef\xbd\x9f'
}
