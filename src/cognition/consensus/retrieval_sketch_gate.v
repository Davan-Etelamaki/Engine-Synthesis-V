module consensus

import math
import strings

// Retrieval sketch gate, lexical query normalizer, Space-Saving heavy-hitters
// sketch, recall confidence estimator, dual-channel hubness-removed RRF +
// incremental MMR ranker, invariant-guarded consensus filter, and soft
// unembedding-direction residual cue helper.

pub const default_rrf_k = 24.0

// Returns true when `text` is already normalized lowercase ASCII with single
// spaces and no leading/trailing whitespace, enabling a zero-alloc fast path.
@[inline]
fn is_normalized_ascii_fast(text string) bool {
	if text.len == 0 {
		return true
	}
	if text[0] == ` ` || text[text.len - 1] == ` ` {
		return false
	}
	mut prev_space := false
	for i := 0; i < text.len; i++ {
		b := text[i]
		if b >= 0x80 {
			return false
		}
		if b == ` ` {
			if prev_space {
				return false
			}
			prev_space = true
			continue
		}
		prev_space = false
		is_norm_char := (b >= `a` && b <= `z`) || (b >= `0` && b <= `9`) || b == `_` || b == `-`
		if !is_norm_char {
			return false
		}
	}
	return true
}

@[inline]
fn is_cjk_bigram_rune(r rune) bool {
	cp := u32(r)
	return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF)
		|| (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x3040 && cp <= 0x309F)
		|| (cp >= 0x30A0 && cp <= 0x30FF) || (cp >= 0xAC00 && cp <= 0xD7AF)
}

@[inline]
fn is_ascii_ws_byte(b u8) bool {
	return b == ` ` || b == `\t` || b == `\n` || b == `\r` || b == `\v` || b == `\f`
}

struct LexNormBuf {
mut:
	sb         strings.Builder
	cjk_run    []rune
	need_space bool
}

@[inline]
fn (mut nb LexNormBuf) write_space_if_needed() {
	if nb.need_space && nb.sb.len > 0 {
		nb.sb.write_u8(` `)
	}
	nb.need_space = false
}

fn (mut nb LexNormBuf) flush_cjk_run() {
	if nb.cjk_run.len == 0 {
		return
	}
	if nb.cjk_run.len == 1 {
		nb.write_space_if_needed()
		nb.sb.write_string(nb.cjk_run[0].str())
		nb.need_space = true
		nb.cjk_run.clear()
		return
	}
	for i := 0; i + 1 < nb.cjk_run.len; i++ {
		nb.write_space_if_needed()
		nb.sb.write_string(nb.cjk_run[i].str())
		nb.sb.write_string(nb.cjk_run[i + 1].str())
		nb.need_space = true
	}
	nb.cjk_run.clear()
}

// Normalizes a lexical query with a zero-alloc ASCII fast path.
// Handles PDF ligatures (ff/fi/fl/ffi/ffl/st), rejoins soft-hyphen (\u00AD)
// line wraps, folds fullwidth ASCII (U+FF01..U+FF5E) and ideographic spaces
// (U+3000), lowercases ASCII, and emits overlapping CJK character bigrams.
pub fn normalize_lexical_query(text string) string {
	if is_normalized_ascii_fast(text) {
		return text
	}
	runes := text.runes()
	mut nb := LexNormBuf{
		sb:      strings.new_builder(text.len + 16)
		cjk_run: []rune{cap: 16}
	}
	mut i := 0
	for i < runes.len {
		r := runes[i]
		cp := u32(r)
		// Soft hyphen U+00AD: elide and rejoin any following line-wrap whitespace.
		if cp == 0x00AD {
			i++
			mut saw_newline := false
			for i < runes.len {
				nxt := u32(runes[i])
				if nxt == `\r` || nxt == `\n` {
					saw_newline = true
					i++
					continue
				}
				if saw_newline && (nxt == ` ` || nxt == `\t`) {
					i++
					continue
				}
				break
			}
			continue
		}
		// PDF alphabetic presentation ligatures U+FB00..U+FB06.
		if cp >= 0xFB00 && cp <= 0xFB06 {
			nb.flush_cjk_run()
			nb.write_space_if_needed()
			match cp {
				0xFB00 { nb.sb.write_string('ff') }
				0xFB01 { nb.sb.write_string('fi') }
				0xFB02 { nb.sb.write_string('fl') }
				0xFB03 { nb.sb.write_string('ffi') }
				0xFB04 { nb.sb.write_string('ffl') }
				0xFB05, 0xFB06 { nb.sb.write_string('st') }
				else {}
			}
			i++
			continue
		}
		// Ideographic fullwidth space U+3000.
		if cp == 0x3000 {
			nb.flush_cjk_run()
			nb.need_space = true
			i++
			continue
		}
		// Fullwidth ASCII U+FF01..U+FF5E -> ASCII 0x21..0x7E.
		mut mapped_ascii := u8(0)
		mut has_ascii := false
		if cp >= 0xFF01 && cp <= 0xFF5E {
			mapped_ascii = u8(cp - 0xFEE0)
			has_ascii = true
		} else if cp < 0x80 {
			mapped_ascii = u8(cp)
			has_ascii = true
		}
		if has_ascii {
			nb.flush_cjk_run()
			if is_ascii_ws_byte(mapped_ascii) {
				nb.need_space = true
			} else if mapped_ascii >= `A` && mapped_ascii <= `Z` {
				nb.write_space_if_needed()
				nb.sb.write_u8(mapped_ascii + 32)
			} else if (mapped_ascii >= `a` && mapped_ascii <= `z`)
				|| (mapped_ascii >= `0` && mapped_ascii <= `9`) || mapped_ascii == `_`
				|| mapped_ascii == `-` {
				nb.write_space_if_needed()
				nb.sb.write_u8(mapped_ascii)
			} else {
				// Punctuation separates tokens cleanly.
				nb.need_space = true
			}
			i++
			continue
		}
		if is_cjk_bigram_rune(r) {
			if nb.sb.len > 0 && nb.cjk_run.len == 0 {
				nb.need_space = true
			}
			nb.cjk_run << r
			i++
			continue
		}
		// Other non-ASCII runes: flush pending CJK run and preserve rune.
		nb.flush_cjk_run()
		nb.write_space_if_needed()
		nb.sb.write_string(r.str())
		i++
	}
	nb.flush_cjk_run()
	return nb.sb.str()
}

fn split_normalized_terms(norm string) []string {
	if norm.len == 0 {
		return []string{}
	}
	mut out := []string{}
	mut start := 0
	for i := 0; i < norm.len; i++ {
		if norm[i] == ` ` {
			if i > start {
				out << norm[start..i]
			}
			start = i + 1
		}
	}
	if start < norm.len {
		out << norm[start..]
	}
	return out
}

// ============================================================================
// Fixed O(K) Space-Saving Heavy-Hitters Frequency Sketch
// ============================================================================

pub struct HeavyHitterEntry {
pub:
	term  string
	count u64
	err   u64
}

struct HeavyHitterSlot {
mut:
	term  string
	count u64
	err   u64
}

pub struct HeavyHittersSketch {
pub:
	capacity int
pub mut:
	entries []HeavyHitterSlot
mut:
	index      map[string]int
	total_seen u64
}

// Creates a fixed O(K) Space-Saving heavy-hitters sketch with capacity > 0.
pub fn new_heavy_hitters_sketch(capacity int) !HeavyHittersSketch {
	if capacity <= 0 {
		return error('heavy hitters sketch capacity must be > 0')
	}
	return HeavyHittersSketch{
		capacity: capacity
		entries:  []HeavyHitterSlot{cap: capacity}
		index:    map[string]int{}
	}
}

// Records a single term observation into the Space-Saving sketch.
pub fn (mut s HeavyHittersSketch) observe(term string) {
	if term.len == 0 {
		return
	}
	s.total_seen++
	if idx := s.index[term] {
		s.entries[idx].count++
		return
	}
	if s.entries.len < s.capacity {
		new_idx := s.entries.len
		s.entries << HeavyHitterSlot{
			term:  term
			count: 1
			err:   0
		}
		s.index[term] = new_idx
		return
	}
	// Replace the minimum-count slot (tie-break by smallest err, then lowest index).
	mut min_idx := 0
	mut min_count := s.entries[0].count
	mut min_err := s.entries[0].err
	for i := 1; i < s.entries.len; i++ {
		c := s.entries[i].count
		e := s.entries[i].err
		if c < min_count || (c == min_count && e < min_err) {
			min_idx = i
			min_count = c
			min_err = e
		}
	}
	evicted := s.entries[min_idx].term
	s.index.delete(evicted)
	s.entries[min_idx] = HeavyHitterSlot{
		term:  term
		count: min_count + 1
		err:   min_count
	}
	s.index[term] = min_idx
}

// Normalizes a document and streams all resulting terms into the sketch.
pub fn (mut s HeavyHittersSketch) observe_document(text string) {
	norm := normalize_lexical_query(text)
	for tok in split_normalized_terms(norm) {
		s.observe(tok)
	}
}

// Returns up to k monitored heavy hitters sorted descending by estimated count.
pub fn (s &HeavyHittersSketch) top_k(k int) []HeavyHitterEntry {
	if k <= 0 || s.entries.len == 0 {
		return []HeavyHitterEntry{}
	}
	mut out := []HeavyHitterEntry{cap: s.entries.len}
	for slot in s.entries {
		out << HeavyHitterEntry{
			term:  slot.term
			count: slot.count
			err:   slot.err
		}
	}
	out.sort_with_compare(fn (a &HeavyHitterEntry, b &HeavyHitterEntry) int {
		if a.count != b.count {
			return if a.count > b.count { -1 } else { 1 }
		}
		if a.err != b.err {
			return if a.err < b.err { -1 } else { 1 }
		}
		if a.term < b.term {
			return -1
		}
		if a.term > b.term {
			return 1
		}
		return 0
	})
	limit := if k < out.len { k } else { out.len }
	return out[..limit]
}

// Returns (estimated_count, max_overestimate_err) for `term`.
// Unmonitored terms return (0, min_monitored_count) when full, or (0, 0) otherwise.
pub fn (s &HeavyHittersSketch) estimate(term string) (u64, u64) {
	if idx := s.index[term] {
		return s.entries[idx].count, s.entries[idx].err
	}
	if s.entries.len < s.capacity || s.entries.len == 0 {
		return u64(0), u64(0)
	}
	mut min_c := s.entries[0].count
	for i := 1; i < s.entries.len; i++ {
		if s.entries[i].count < min_c {
			min_c = s.entries[i].count
		}
	}
	return u64(0), min_c
}

pub fn (s &HeavyHittersSketch) total_observations() u64 {
	return s.total_seen
}

// ============================================================================
// Recall Confidence Assessment + Dual-Channel Hubness-Removed RRF + MMR
// ============================================================================

pub struct RecallConfidenceInput {
pub:
	query            string
	doc_freq         map[string]int
	corpus_size      int
	top_dense_scores []f64
	hubness_z        f64
}

pub struct RecallConfidenceAssessment {
pub:
	normalized_query string
	token_count      int
	oov_ratio        f64
	rare_anchor_hits int
	score_margin     f64
	hubness_penalty  f64
	confidence       f64
	needs_rerank     bool
}

// Evaluates OOV ratio, rare-anchor coverage, dense score margin, and hubness
// z-score in sub-millisecond time to decide whether reranking is needed.
pub fn assess_recall_confidence(input RecallConfidenceInput) RecallConfidenceAssessment {
	norm := normalize_lexical_query(input.query)
	terms := split_normalized_terms(norm)
	if terms.len == 0 {
		return RecallConfidenceAssessment{
			normalized_query: norm
			token_count:      0
			oov_ratio:        1.0
			rare_anchor_hits: 0
			score_margin:     0.0
			hubness_penalty:  1.0
			confidence:       0.0
			needs_rerank:     true
		}
	}
	rare_limit := if input.corpus_size > 20 { input.corpus_size / 20 } else { 1 }
	mut oov_count := 0
	mut rare_hits := 0
	for tok in terms {
		df := input.doc_freq[tok] or { 0 }
		if df <= 0 {
			oov_count++
		} else if df <= rare_limit {
			rare_hits++
		}
	}
	oov_ratio := f64(oov_count) / f64(terms.len)
	rare_ratio := f64(rare_hits) / f64(terms.len)

	mut margin := 0.0
	if input.top_dense_scores.len >= 2 {
		s0 := input.top_dense_scores[0]
		s1 := input.top_dense_scores[1]
		if !math.is_nan(s0) && !math.is_inf(s0, 0) && !math.is_nan(s1) && !math.is_inf(s1, 0) {
			margin = clamp_unit(s0 - s1)
		}
	} else if input.top_dense_scores.len == 1 {
		s0 := input.top_dense_scores[0]
		if !math.is_nan(s0) && !math.is_inf(s0, 0) {
			margin = clamp_unit(s0)
		}
	}

	hub_penalty := if math.is_nan(input.hubness_z) || math.is_inf(input.hubness_z, 0) {
		1.0
	} else if input.hubness_z <= 0.0 {
		0.0
	} else {
		clamp_unit(input.hubness_z / 4.0)
	}

	conf := clamp_unit(0.40 * (1.0 - oov_ratio) + 0.25 * margin + 0.20 * rare_ratio +
		0.15 * (1.0 - hub_penalty))
	needs_rerank := conf < 0.55 || oov_ratio > 0.35 || hub_penalty > 0.50

	return RecallConfidenceAssessment{
		normalized_query: norm
		token_count:      terms.len
		oov_ratio:        oov_ratio
		rare_anchor_hits: rare_hits
		score_margin:     margin
		hubness_penalty:  hub_penalty
		confidence:       conf
		needs_rerank:     needs_rerank
	}
}

pub struct RetrievalCandidate {
pub:
	doc_id        string
	dense_score   f64
	dense_hubness f64
	bm25_score    f64
	embedding     []f64
}

pub struct RankedCandidate {
pub:
	doc_id            string
	hubness_corrected f64
	dense_rank        int
	bm25_rank         int
	rrf_score         f64
	mmr_score         f64
}

fn cosine_sim_f64(a []f64, b []f64) f64 {
	if a.len == 0 || a.len != b.len {
		return 0.0
	}
	mut dot := 0.0
	mut na := 0.0
	mut nb := 0.0
	for i := 0; i < a.len; i++ {
		va := a[i]
		vb := b[i]
		dot += va * vb
		na += va * va
		nb += vb * vb
	}
	denom := math.sqrt(na * nb)
	if denom <= 1e-12 || math.is_nan(denom) || math.is_inf(denom, 0) {
		return 0.0
	}
	return dot / denom
}

// Dual-channel hubness-removed dense + BM25 Reciprocal Rank Fusion (default k=24)
// followed by O(K*N*d) incremental Maximal Marginal Relevance diversification.
pub fn rank_dual_channel_rrf_mmr(candidates []RetrievalCandidate, top_k int, mmr_lambda f64, rrf_k f64) ![]RankedCandidate {
	if top_k < 0 {
		return error('rank_dual_channel_rrf_mmr top_k must be >= 0')
	}
	if math.is_nan(mmr_lambda) || math.is_inf(mmr_lambda, 0) || mmr_lambda < 0.0 || mmr_lambda > 1.0 {
		return error('rank_dual_channel_rrf_mmr mmr_lambda must be finite in [0.0, 1.0]')
	}
	if math.is_nan(rrf_k) || math.is_inf(rrf_k, 0) || rrf_k <= 0.0 {
		return error('rank_dual_channel_rrf_mmr rrf_k must be finite and > 0.0')
	}
	if candidates.len == 0 || top_k == 0 {
		return []RankedCandidate{}
	}

	n := candidates.len
	mut hub_corr := []f64{len: n}
	for i, c in candidates {
		if math.is_nan(c.dense_score) || math.is_inf(c.dense_score, 0)
			|| math.is_nan(c.dense_hubness) || math.is_inf(c.dense_hubness, 0)
			|| math.is_nan(c.bm25_score) || math.is_inf(c.bm25_score, 0) {
			return error('rank_dual_channel_rrf_mmr candidate ${i} contains non-finite score')
		}
		hub_corr[i] = c.dense_score - 0.5 * c.dense_hubness
	}

	// Dense rank (1-based) by hubness-corrected dense score.
	mut dense_order := []int{len: n, init: index}
	dense_order.sort_with_compare(fn [hub_corr, candidates] (a &int, b &int) int {
		va := hub_corr[*a]
		vb := hub_corr[*b]
		if va != vb {
			return if va > vb { -1 } else { 1 }
		}
		if candidates[*a].doc_id < candidates[*b].doc_id {
			return -1
		}
		if candidates[*a].doc_id > candidates[*b].doc_id {
			return 1
		}
		return 0
	})
	mut dense_rank := []int{len: n}
	for rank_0, idx in dense_order {
		dense_rank[idx] = rank_0 + 1
	}

	// BM25 rank (1-based).
	mut bm25_order := []int{len: n, init: index}
	bm25_order.sort_with_compare(fn [candidates] (a &int, b &int) int {
		va := candidates[*a].bm25_score
		vb := candidates[*b].bm25_score
		if va != vb {
			return if va > vb { -1 } else { 1 }
		}
		if candidates[*a].doc_id < candidates[*b].doc_id {
			return -1
		}
		if candidates[*a].doc_id > candidates[*b].doc_id {
			return 1
		}
		return 0
	})
	mut bm25_rank := []int{len: n}
	for rank_0, idx in bm25_order {
		bm25_rank[idx] = rank_0 + 1
	}

	mut rrf_scores := []f64{len: n}
	mut max_rrf := 0.0
	for i := 0; i < n; i++ {
		s := 1.0 / (rrf_k + f64(dense_rank[i])) + 1.0 / (rrf_k + f64(bm25_rank[i]))
		rrf_scores[i] = s
		if s > max_rrf {
			max_rrf = s
		}
	}

	// Incremental MMR selection: maintain max_sim_to_selected[i] incrementally.
	limit := if top_k < n { top_k } else { n }
	mut selected := []bool{len: n}
	mut max_sim := []f64{len: n}
	mut ranked := []RankedCandidate{cap: limit}

	for step := 0; step < limit; step++ {
		mut best_idx := -1
		mut best_mmr := -math.inf(1)
		for i := 0; i < n; i++ {
			if selected[i] {
				continue
			}
			rel := rrf_scores[i] / max_rrf
			mmr := if step == 0 {
				mmr_lambda * rel
			} else {
				mmr_lambda * rel - (1.0 - mmr_lambda) * max_sim[i]
			}
			if best_idx < 0 || mmr > best_mmr
				|| (mmr == best_mmr && candidates[i].doc_id < candidates[best_idx].doc_id) {
				best_idx = i
				best_mmr = mmr
			}
		}
		selected[best_idx] = true
		ranked << RankedCandidate{
			doc_id:            candidates[best_idx].doc_id
			hubness_corrected: hub_corr[best_idx]
			dense_rank:        dense_rank[best_idx]
			bm25_rank:         bm25_rank[best_idx]
			rrf_score:         rrf_scores[best_idx]
			mmr_score:         best_mmr
		}
		// Incrementally update max similarity to selected set for remaining candidates.
		sel_emb := candidates[best_idx].embedding
		if sel_emb.len > 0 {
			for j := 0; j < n; j++ {
				if selected[j] || candidates[j].embedding.len != sel_emb.len {
					continue
				}
				sim := cosine_sim_f64(candidates[j].embedding, sel_emb)
				if sim > max_sim[j] {
					max_sim[j] = sim
				}
			}
		}
	}
	return ranked
}

// ============================================================================
// Invariant-Guarded Consensus Filter + Soft Residual Cue Steering
// ============================================================================

pub struct ConsensusInvariantConfig {
pub:
	max_risk            f64  = 0.5
	min_modal_dominance f64  = 0.5
	min_sample_count    int  = 1
	require_non_empty   bool = true
}

pub struct GuardedConsensusOutcome {
pub:
	consensus        LexicalConsensusResult
	accepted         bool
	violation_reason string
}

// Evaluates lexical consensus (via lexical_consensus.v) and enforces explicit
// sample count, non-empty winner, modal dominance, and risk invariants.
pub fn filter_consensus_with_invariants(samples []string, alpha f64, cfg ConsensusInvariantConfig) !GuardedConsensusOutcome {
	if cfg.min_sample_count < 1 {
		return error('consensus invariant min_sample_count must be >= 1')
	}
	if math.is_nan(cfg.max_risk) || math.is_inf(cfg.max_risk, 0) || cfg.max_risk < 0.0
		|| cfg.max_risk > 1.0 {
		return error('consensus invariant max_risk must be finite in [0.0, 1.0]')
	}
	if math.is_nan(cfg.min_modal_dominance) || math.is_inf(cfg.min_modal_dominance, 0)
		|| cfg.min_modal_dominance < 0.0 || cfg.min_modal_dominance > 1.0 {
		return error('consensus invariant min_modal_dominance must be finite in [0.0, 1.0]')
	}

	res := evaluate_lexical_consensus(samples, alpha, cfg.max_risk)!
	if res.sample_count < cfg.min_sample_count {
		return GuardedConsensusOutcome{
			consensus:        res
			accepted:         false
			violation_reason: 'insufficient_samples'
		}
	}
	if cfg.require_non_empty && normalize_lexical_query(res.winning_text).len == 0 {
		return GuardedConsensusOutcome{
			consensus:        res
			accepted:         false
			violation_reason: 'empty_winning_text'
		}
	}
	if res.modal_dominance < cfg.min_modal_dominance {
		return GuardedConsensusOutcome{
			consensus:        res
			accepted:         false
			violation_reason: 'low_modal_dominance'
		}
	}
	if res.risk_score > cfg.max_risk {
		return GuardedConsensusOutcome{
			consensus:        res
			accepted:         false
			violation_reason: 'high_consensus_risk'
		}
	}
	return GuardedConsensusOutcome{
		consensus:        res
		accepted:         true
		violation_reason: ''
	}
}

// Applies soft unembedding-direction residual steering:
//   out = states + cue_gain * rms(states) * unit(dir)
// where unit(dir) = dir / ||dir||_2 (returning states unchanged when ||dir||_2 <= 1e-12).
pub fn apply_soft_residual_cue(states []f32, dir []f32, cue_gain f64) ![]f32 {
	if states.len == 0 {
		return error('apply_soft_residual_cue requires non-empty states')
	}
	if states.len != dir.len {
		return error('apply_soft_residual_cue dimension mismatch: states=${states.len} dir=${dir.len}')
	}
	if math.is_nan(cue_gain) || math.is_inf(cue_gain, 0) {
		return error('apply_soft_residual_cue cue_gain must be finite')
	}
	mut sum_sq := 0.0
	mut dir_sq := 0.0
	for i := 0; i < states.len; i++ {
		sv := f64(states[i])
		dv := f64(dir[i])
		if math.is_nan(sv) || math.is_inf(sv, 0) || math.is_nan(dv) || math.is_inf(dv, 0) {
			return error('apply_soft_residual_cue encountered non-finite element at index ${i}')
		}
		sum_sq += sv * sv
		dir_sq += dv * dv
	}
	dir_norm := math.sqrt(dir_sq)
	if dir_norm <= 1e-12 || cue_gain == 0.0 {
		return states.clone()
	}
	rms := math.sqrt(sum_sq / f64(states.len))
	scale := cue_gain * rms / dir_norm
	mut out := []f32{len: states.len}
	for i := 0; i < states.len; i++ {
		out[i] = f32(f64(states[i]) + scale * f64(dir[i]))
	}
	return out
}
