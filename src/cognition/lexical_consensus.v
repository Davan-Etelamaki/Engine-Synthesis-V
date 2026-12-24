module cognition

import math
import strings

// Normalized lexical consensus uncertainty engine.
// Groups sampled text responses into canonical equivalence classes using
// deterministic text normalization and 64-bit FNV-1a hashing with exact
// normalized-string collision checks, then computes normalized Shannon
// entropy, modal dominance, and a bounded consensus risk score.

const fnv1a_64_offset_basis = u64(0xcbf29ce484222325)
const fnv1a_64_prime = u64(0x100000001b3)
pub const default_consensus_alpha = 0.5

pub struct ConsensusCluster {
pub:
	hash           u64
	normalized     string
	representative string
	count          int
	weight         f64
}

pub struct LexicalConsensusResult {
pub:
	sample_count       int
	cluster_count      int
	winning_text       string
	winning_count      int
	modal_dominance    f64
	normalized_entropy f64
	risk_score         f64
	uncertain          bool
	bandit_arm         int
	bandit_score       i32
	clusters           []ConsensusCluster
}

struct MutableConsensusCluster {
	hash           u64
	normalized     string
	representative string
	first_index    int
mut:
	count int
}

@[inline]
fn is_ascii_space(b u8) bool {
	return b == ` ` || b == `\t` || b == `\n` || b == `\r` || b == `\v` || b == `\f`
}

@[inline]
fn is_trailing_sentence_punct(b u8) bool {
	return b == `.` || b == `,` || b == `;` || b == `:` || b == `!` || b == `?`
}

@[inline]
fn is_outer_quote_delim(b u8) bool {
	return b == `"` || b == `'` || b == `\``
}

// Canonicalizes a response so semantically identical short or structured
// answers map to the same equivalence class. Uses the zero-alloc ASCII fast
// path from normalize_lexical_query for already-normalized inputs and delegates
// non-ASCII text (PDF ligatures, soft hyphens, fullwidth ASCII, CJK bigrams)
// to normalize_lexical_query for stronger multilingual/PDF consensus.
fn normalize_consensus_text(s string) string {
	if s.len == 0 {
		return ''
	}
	if is_normalized_ascii_fast(s) {
		return normalize_lexical_query(s)
	}
	mut start := 0
	mut end := s.len
	for {
		prev_start := start
		prev_end := end
		for start < end && is_ascii_space(s[start]) {
			start++
		}
		for end > start && is_ascii_space(s[end - 1]) {
			end--
		}
		if end - start >= 2 && s[start] == s[end - 1] && is_outer_quote_delim(s[start]) {
			start++
			end--
			continue
		}
		for end > start && is_trailing_sentence_punct(s[end - 1]) {
			end--
		}
		if start == prev_start && end == prev_end {
			break
		}
	}
	if start >= end {
		return ''
	}
	trimmed := s[start..end]
	for i := 0; i < trimmed.len; i++ {
		if trimmed[i] >= 0x80 {
			return normalize_lexical_query(trimmed)
		}
	}
	if is_normalized_ascii_fast(trimmed) {
		return normalize_lexical_query(trimmed)
	}
	mut sb := strings.new_builder(trimmed.len)
	mut prev_space := false
	for i := 0; i < trimmed.len; i++ {
		b := trimmed[i]
		if is_ascii_space(b) {
			if !prev_space {
				sb.write_u8(` `)
				prev_space = true
			}
			continue
		}
		prev_space = false
		if b >= `A` && b <= `Z` {
			sb.write_u8(b + 32)
		} else {
			sb.write_u8(b)
		}
	}
	return sb.str()
}

// Computes the 64-bit FNV-1a hash of a byte string.
@[inline]
fn fnv1a_64_hash(s string) u64 {
	mut h := fnv1a_64_offset_basis
	for i := 0; i < s.len; i++ {
		h ^= u64(s[i])
		h *= fnv1a_64_prime
	}
	return h
}

@[inline]
fn clamp_unit(v f64) f64 {
	if v <= 0.0 {
		return 0.0
	}
	if v >= 1.0 {
		return 1.0
	}
	return v
}

fn insert_consensus_sample(mut clusters []MutableConsensusCluster, mut buckets map[u64][]int, raw string, norm string, hash u64, sample_idx int) {
	if idxs := buckets[hash] {
		for idx in idxs {
			if clusters[idx].normalized == norm {
				clusters[idx].count++
				return
			}
		}
	}
	new_idx := clusters.len
	clusters << MutableConsensusCluster{
		hash:           hash
		normalized:     norm
		representative: raw.trim_space()
		first_index:    sample_idx
		count:          1
	}
	buckets[hash] << new_idx
}

// Evaluates lexical consensus across K sampled responses and returns
// normalized Shannon entropy, modal dominance, and a bounded risk score.
pub fn evaluate_lexical_consensus(samples []string, alpha f64, threshold f64) !LexicalConsensusResult {
	mut bandit := new_int4_contextual_bandit()
	return evaluate_lexical_consensus_with_bandit(samples, alpha, threshold, mut bandit, none)
}

// Evaluates lexical consensus using a live stateful 832-byte int4 contextual
// bandit for policy arm selection and optional online integer reward update.
fn evaluate_lexical_consensus_with_bandit(samples []string, alpha f64, threshold f64, mut bandit Int4ContextualBandit, reward_q7 ?i32) !LexicalConsensusResult {
	if samples.len == 0 {
		return error('lexical consensus requires at least one sample')
	}
	if math.is_nan(alpha) || math.is_inf(alpha, 0) || alpha < 0.0 || alpha > 1.0 {
		return error('lexical consensus alpha must be finite and in [0.0, 1.0]')
	}
	if math.is_nan(threshold) || math.is_inf(threshold, 0) || threshold < 0.0 || threshold > 1.0 {
		return error('lexical consensus threshold must be finite and in [0.0, 1.0]')
	}

	k := samples.len
	mut mut_clusters := []MutableConsensusCluster{cap: k}
	mut buckets := map[u64][]int{}

	for idx, raw in samples {
		norm := normalize_consensus_text(raw)
		h := fnv1a_64_hash(norm)
		insert_consensus_sample(mut mut_clusters, mut buckets, raw, norm, h, idx)
	}

	mut_clusters.sort_with_compare(fn (a &MutableConsensusCluster, b &MutableConsensusCluster) int {
		if a.count != b.count {
			return if a.count > b.count { -1 } else { 1 }
		}
		if a.first_index < b.first_index {
			return -1
		}
		if a.first_index > b.first_index {
			return 1
		}
		return 0
	})

	k_f := f64(k)
	mut clusters := []ConsensusCluster{cap: mut_clusters.len}
	mut shannon := 0.0
	for c in mut_clusters {
		w := f64(c.count) / k_f
		if w > 0.0 {
			shannon -= w * math.log(w)
		}
		clusters << ConsensusCluster{
			hash:           c.hash
			normalized:     c.normalized
			representative: c.representative
			count:          c.count
			weight:         w
		}
	}

	norm_entropy := if clusters.len <= 1 || k <= 1 {
		0.0
	} else {
		clamp_unit(shannon / math.log(k_f))
	}
	winner := clusters[0]
	modal_dominance := clamp_unit(f64(winner.count) / k_f)
	risk_score := clamp_unit(alpha * norm_entropy + (1.0 - alpha) * (1.0 - modal_dominance))
	uncertain := risk_score > threshold

	feats := encode_consensus_bandit_features(k, clusters.len, winner.count,
		int(risk_score * 1000.0 + 0.5), int(norm_entropy * 1000.0 + 0.5),
		int(modal_dominance * 1000.0 + 0.5), uncertain)
	dec := bandit.select_arm(feats)
	if r := reward_q7 {
		bandit.update_reward(feats, dec.arm, r)!
	}

	return LexicalConsensusResult{
		sample_count:       k
		cluster_count:      clusters.len
		winning_text:       winner.representative
		winning_count:      winner.count
		modal_dominance:    modal_dominance
		normalized_entropy: norm_entropy
		risk_score:         risk_score
		uncertain:          uncertain
		bandit_arm:         dec.arm
		bandit_score:       dec.score
		clusters:           clusters
	}
}

// Evaluates lexical consensus with explicit invariant guards and optional
// soft residual cue steering when consensus is accepted.
pub fn evaluate_guarded_lexical_consensus(samples []string, alpha f64, cfg ConsensusInvariantConfig, states []f32, cue_dir []f32, cue_gain f64) !(GuardedConsensusOutcome, []f32) {
	outcome := filter_consensus_with_invariants(samples, alpha, cfg)!
	if !outcome.accepted || states.len == 0 || cue_dir.len != states.len {
		return outcome, states.clone()
	}
	steered := apply_soft_residual_cue(states, cue_dir, cue_gain)!
	return outcome, steered
}
