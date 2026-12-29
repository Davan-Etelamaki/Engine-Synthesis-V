// Scope: Retrieval sketch gate, lexical normalizer, Space-Saving sketch, recall confidence, RRF+MMR, and consensus cue proofs.
// Targets: normalize_lexical_query, HeavyHittersSketch, assess_recall_confidence, rank_dual_channel_rrf_mmr, filter_consensus_with_invariants, apply_soft_residual_cue.
// Invariants: zero-alloc ASCII fast path, Space-Saving frequency bounds, <0.1ms recall confidence, hubness-corrected RRF+MMR diversity, RMS-scaled cue parity.
module integration

import cognition.consensus
import cognition.policy
import math
import time

fn approx_eq_rsg(a f64, b f64, tol f64) bool {
	return math.abs(a - b) <= tol
}

fn test_normalize_lexical_query_ascii_fast_path_and_unicode() {
	// Zero-alloc ASCII fast path returns identical backing string pointer.
	clean := 'paged attention kv_cache-v2 42'
	norm_clean := consensus.normalize_lexical_query(clean)
	assert norm_clean == clean
	assert norm_clean.str == clean.str

	// PDF ligatures: ff, fi, fl, ffi, ffl, st.
	lig := '\uFB00 \uFB01le \uFB02ow o\uFB03ce ba\uFB04e \uFB05ep \uFB06op'
	assert consensus.normalize_lexical_query(lig) == 'ff file flow office baffle step stop'

	// Soft hyphen line-wrap rejoining (\u00AD + optional newline + indent).
	wrapped := 'inter\u00AD\n  national co\u00AD\r\n\toperative sub\u00ADword'
	assert consensus.normalize_lexical_query(wrapped) == 'international cooperative subword'

	// Fullwidth ASCII (U+FF01..U+FF5E) and ideographic space (U+3000).
	fullwidth := '\uFF28\uFF45\uFF4C\uFF4C\uFF4F\u3000\uFF37\uFF4F\uFF52\uFF4C\uFF44\uFF11\uFF12\uFF13'
	assert consensus.normalize_lexical_query(fullwidth) == 'hello world123'

	// CJK character bigrams (overlapping pairs) + single-char CJK + mixed ASCII.
	assert consensus.normalize_lexical_query('東京タワー') == '東京 京タ タワ ワー'
	assert consensus.normalize_lexical_query('PDF\uFB01le 東京駅') == 'pdffile 東京 京駅'
	assert consensus.normalize_lexical_query('駅') == '駅'
	assert consensus.normalize_lexical_query('   ') == ''
}

fn test_heavy_hitters_space_saving_invariants() {
	_ := consensus.new_heavy_hitters_sketch(0) or {
		assert err.msg().contains('capacity')
		consensus.HeavyHittersSketch{}
	}

	mut sketch := consensus.new_heavy_hitters_sketch(4) or { panic('unexpected error: ${err}') }
	// Stream 100 heavy occurrences of 'alpha', 40 of 'beta', plus 20 distinct tail terms.
	for _ in 0 .. 100 {
		sketch.observe('alpha')
	}
	for _ in 0 .. 40 {
		sketch.observe('beta')
	}
	for i := 0; i < 20; i++ {
		sketch.observe('tail_${i}')
	}
	assert sketch.total_observations() == 160
	assert sketch.entries.len <= 4

	top := sketch.top_k(2)
	assert top.len == 2
	assert top[0].term == 'alpha'
	assert top[0].count == 100
	assert top[0].err == 0
	assert top[1].term == 'beta'
	assert top[1].count == 40
	assert top[1].err == 0

	// Space-Saving conservation: sum(count) == total_observations.
	mut sum_counts := u64(0)
	for e in sketch.top_k(10) {
		sum_counts += e.count
	}
	assert sum_counts == sketch.total_observations()

	// Unmonitored term estimate returns (0, min_monitored_count).
	est_c, est_err := sketch.estimate('never_seen')
	assert est_c == 0
	assert est_err > 0

	// Document streaming normalizes ligatures and CJK bigrams before counting.
	mut doc_sketch := consensus.new_heavy_hitters_sketch(8) or { panic('unexpected error: ${err}') }
	doc_sketch.observe_document('o\uFB03ce o\uFB03ce 東京駅')
	office_c, office_e := doc_sketch.estimate('office')
	assert office_c == 2 && office_e == 0
	cjk_c, _ := doc_sketch.estimate('東京')
	assert cjk_c == 1
}

fn test_assess_recall_confidence_and_latency_budget() {
	df := {
		'paged':     5
		'attention': 12
		'radix':     2
		'common':    800
	}
	high_conf := consensus.assess_recall_confidence(consensus.RecallConfidenceInput{
		query:            'paged radix'
		doc_freq:         df
		corpus_size:      1000
		top_dense_scores: [0.92, 0.42]
		hubness_z:        -0.5
	})
	assert high_conf.token_count == 2
	assert approx_eq_rsg(high_conf.oov_ratio, 0.0, 1e-12)
	assert high_conf.rare_anchor_hits == 2
	assert approx_eq_rsg(high_conf.score_margin, 0.50, 1e-12)
	assert approx_eq_rsg(high_conf.hubness_penalty, 0.0, 1e-12)
	assert high_conf.confidence > 0.80
	assert !high_conf.needs_rerank

	low_conf := consensus.assess_recall_confidence(consensus.RecallConfidenceInput{
		query:            'unknownterm1 unknownterm2 common'
		doc_freq:         df
		corpus_size:      1000
		top_dense_scores: [0.51, 0.50]
		hubness_z:        3.2
	})
	assert approx_eq_rsg(low_conf.oov_ratio, 2.0 / 3.0, 1e-9)
	assert low_conf.rare_anchor_hits == 0
	assert low_conf.hubness_penalty > 0.75
	assert low_conf.needs_rerank

	// Empty query fails closed to needs_rerank = true.
	empty_res := consensus.assess_recall_confidence(consensus.RecallConfidenceInput{ query: '   ' })
	assert empty_res.token_count == 0
	assert empty_res.needs_rerank

	// Sub-0.1ms latency budget: 1000 calls must finish well under 100ms (< 0.1 ms/call).
	sw := time.new_stopwatch()
	mut acc := 0.0
	for _ in 0 .. 1000 {
		r := consensus.assess_recall_confidence(consensus.RecallConfidenceInput{
			query:            'paged attention radix'
			doc_freq:         df
			corpus_size:      1000
			top_dense_scores: [0.88, 0.61]
			hubness_z:        0.4
		})
		acc += r.confidence
	}
	elapsed_ms := f64(sw.elapsed().microseconds()) / 1000.0
	assert acc > 0.0
	assert elapsed_ms < 100.0
}

fn test_dual_channel_rrf_mmr_hubness_and_diversity() {
	// Candidate 'hub_doc' has highest raw dense_score (0.95) but extreme hubness (0.90),
	// so hubness-corrected dense = 0.95 - 0.45 = 0.50, dropping below 'rel_a' (0.85 - 0.10 = 0.75).
	// 'rel_dup' is near-identical to 'rel_a' in embedding space, so MMR with lambda=0.5
	// must promote diverse 'rel_div' ahead of 'rel_dup' at rank 2.
	cands := [
		consensus.RetrievalCandidate{
			doc_id:        'hub_doc'
			dense_score:   0.95
			dense_hubness: 0.90
			bm25_score:    1.0
			embedding:     [0.0, 0.0, 1.0]
		},
		consensus.RetrievalCandidate{
			doc_id:        'rel_a'
			dense_score:   0.85
			dense_hubness: 0.20
			bm25_score:    10.0
			embedding:     [1.0, 0.0, 0.0]
		},
		consensus.RetrievalCandidate{
			doc_id:        'rel_dup'
			dense_score:   0.84
			dense_hubness: 0.20
			bm25_score:    9.5
			embedding:     [0.999, 0.044, 0.0]
		},
		consensus.RetrievalCandidate{
			doc_id:        'rel_div'
			dense_score:   0.80
			dense_hubness: 0.20
			bm25_score:    8.0
			embedding:     [0.0, 1.0, 0.0]
		},
	]
	ranked := consensus.rank_dual_channel_rrf_mmr(cands, 3, 0.5, consensus.default_rrf_k) or {
		panic('unexpected error: ${err}')
	}
	assert ranked.len == 3
	assert ranked[0].doc_id == 'rel_a'
	assert ranked[0].dense_rank == 1
	assert ranked[0].bm25_rank == 1
	assert approx_eq_rsg(ranked[0].rrf_score, 2.0 / 25.0, 1e-12)
	// Diverse orthogonal doc beats near-duplicate at position 1.
	assert ranked[1].doc_id == 'rel_div'
	assert ranked[2].doc_id == 'hub_doc' || ranked[2].doc_id == 'rel_dup'

	// Fail-closed validation on NaN / invalid params.
	mut got_err := false
	_ := consensus.rank_dual_channel_rrf_mmr(cands, 2, 1.5, consensus.default_rrf_k) or {
		got_err = true
		[]consensus.RankedCandidate{}
	}
	assert got_err
}

fn test_guarded_consensus_and_soft_residual_cue_wiring() {
	// Accepted consensus + exact analytical soft residual cue:
	// states = [3.0, 4.0] -> rms = sqrt((9+16)/2) = sqrt(12.5)
	// dir = [0.0, 2.0] -> unit(dir) = [0.0, 1.0]
	// cue_gain = 0.2 -> delta = [0.0, 0.2 * sqrt(12.5)]
	states := [f32(3.0), f32(4.0)]
	dir := [f32(0.0), f32(2.0)]
	expected_rms := math.sqrt(12.5)
	cfg := consensus.ConsensusInvariantConfig{
		max_risk:            0.35
		min_modal_dominance: 0.70
		min_sample_count:    3
		require_non_empty:   true
	}
	outcome, steered := consensus.evaluate_guarded_lexical_consensus(['Paris', 'paris.', '"PARIS!"', 'Lyon'],
		consensus.default_consensus_alpha, cfg, states, dir, 0.2) or {
		panic('unexpected error: ${err}')
	}
	assert outcome.accepted
	assert outcome.violation_reason == ''
	assert outcome.consensus.winning_text == 'Paris'
	assert math.abs(f64(steered[0]) - 3.0) <= 1e-5
	assert math.abs(f64(steered[1]) - (4.0 + 0.2 * expected_rms)) <= 1e-5

	// Rejected consensus (low modal dominance) leaves states unsteered.
	rej, unsteered := consensus.evaluate_guarded_lexical_consensus(['A', 'B', 'C', 'D'],
		consensus.default_consensus_alpha, cfg, states, dir, 0.2) or {
		panic('unexpected error: ${err}')
	}
	assert !rej.accepted
	assert rej.violation_reason == 'low_modal_dominance'
	assert unsteered == states

	// Zero-direction cue is a clean no-op without NaN.
	noop := consensus.apply_soft_residual_cue(states, [f32(0.0), f32(0.0)], 0.5) or {
		panic('unexpected error: ${err}')
	}
	assert noop == states

	// Wiring through cognition_policy_guard end-to-end.
	guard := policy.cognition_policy_guard(policy.CognitionPolicyGuardConfig{
		retrieval_sketch_enabled: true
		sketch_capacity:          4
		sketch_documents:         ['o\uFB03ce o\uFB03ce 東京駅']
		sketch_probe_term:        'o\uFB03ce'
		sketch_top_k:             2
		recall_input:             consensus.RecallConfidenceInput{
			query:            'office'
			doc_freq:         {
				'office': 3
			}
			corpus_size:      500
			top_dense_scores: [0.9, 0.3]
			hubness_z:        0.0
		}
		rrf_candidates:           [
			consensus.RetrievalCandidate{
				doc_id:        'd1'
				dense_score:   0.8
				dense_hubness: 0.1
				bm25_score:    5.0
				embedding:     [1.0, 0.0]
			},
		]
		rrf_top_k:                1
		consensus_samples:        ['Paris', 'paris.', 'PARIS']
		consensus_cfg:            cfg
		cue_states:               states
		cue_dir:                  dir
		cue_gain:                 0.2
	}) or { panic('cognition_policy_guard failed: ${err}') }
	assert guard.sketch_probe_count == 3
	assert guard.sketch_total_observations == 5
	assert guard.sketch_top_hitters.len == 2
	assert !guard.recall_assessment.needs_rerank
	assert guard.rrf_ranked_candidates.len == 1
	assert guard.guarded_consensus.accepted
	assert math.abs(f64(guard.steered_states[1]) - (4.0 + 0.2 * expected_rms)) <= 1e-5
}

fn test_filter_consensus_with_invariants_direct() {
	// Invalid configuration parameters fail closed.
	mut err_min_samples := false
	_ := consensus.filter_consensus_with_invariants(['Paris'], consensus.default_consensus_alpha, consensus.ConsensusInvariantConfig{
		min_sample_count: 0
	}) or {
		err_min_samples = err.msg().contains('min_sample_count')
		consensus.GuardedConsensusOutcome{}
	}
	assert err_min_samples

	mut err_max_risk := false
	_ := consensus.filter_consensus_with_invariants(['Paris'], consensus.default_consensus_alpha, consensus.ConsensusInvariantConfig{
		max_risk: 1.5
	}) or {
		err_max_risk = err.msg().contains('max_risk')
		consensus.GuardedConsensusOutcome{}
	}
	assert err_max_risk

	mut err_min_dom := false
	_ := consensus.filter_consensus_with_invariants(['Paris'], consensus.default_consensus_alpha, consensus.ConsensusInvariantConfig{
		min_modal_dominance: -0.1
	}) or {
		err_min_dom = err.msg().contains('min_modal_dominance')
		consensus.GuardedConsensusOutcome{}
	}
	assert err_min_dom

	// Insufficient samples rejection.
	insuff := consensus.filter_consensus_with_invariants(['Paris', 'Paris'], consensus.default_consensus_alpha, consensus.ConsensusInvariantConfig{
		min_sample_count:    3
		min_modal_dominance: 0.5
		max_risk:            0.5
		require_non_empty:   true
	}) or { panic('unexpected error: ${err}') }
	assert !insuff.accepted
	assert insuff.violation_reason == 'insufficient_samples'

	// Empty normalized winning text rejection when require_non_empty is true.
	empty_win := consensus.filter_consensus_with_invariants(['   ', '!!!', '   '], consensus.default_consensus_alpha, consensus.ConsensusInvariantConfig{
		min_sample_count:    2
		min_modal_dominance: 0.5
		max_risk:            0.9
		require_non_empty:   true
	}) or { panic('unexpected error: ${err}') }
	assert !empty_win.accepted
	assert empty_win.violation_reason == 'empty_winning_text'

	// Low modal dominance rejection.
	low_dom := consensus.filter_consensus_with_invariants(['Alpha', 'Beta', 'Gamma', 'Delta'],
		consensus.default_consensus_alpha, consensus.ConsensusInvariantConfig{
		min_sample_count:    2
		min_modal_dominance: 0.5
		max_risk:            0.9
		require_non_empty:   true
	}) or { panic('unexpected error: ${err}') }
	assert !low_dom.accepted
	assert low_dom.violation_reason == 'low_modal_dominance'

	// High consensus risk rejection (passes dominance check, fails max_risk).
	high_risk := consensus.filter_consensus_with_invariants(['Paris', 'Paris', 'Lyon', 'Nice'],
		consensus.default_consensus_alpha, consensus.ConsensusInvariantConfig{
		min_sample_count:    2
		min_modal_dominance: 0.4
		max_risk:            0.05
		require_non_empty:   true
	}) or { panic('unexpected error: ${err}') }
	assert !high_risk.accepted
	assert high_risk.violation_reason == 'high_consensus_risk'

	// Accepted consensus satisfies all invariants.
	accepted := consensus.filter_consensus_with_invariants(['Paris', 'paris.', '"PARIS!"', 'Lyon'],
		consensus.default_consensus_alpha, consensus.ConsensusInvariantConfig{
		min_sample_count:    3
		min_modal_dominance: 0.70
		max_risk:            0.35
		require_non_empty:   true
	}) or { panic('unexpected error: ${err}') }
	assert accepted.accepted
	assert accepted.violation_reason == ''
	assert accepted.consensus.winning_text == 'Paris'
	assert accepted.consensus.sample_count == 4
}
