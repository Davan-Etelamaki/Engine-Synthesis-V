module cognition

import math
import strings

// ============================================================================
// Minimum Bayes Risk (MBR) Test-Time Scaling +
// Unified Quorum-2 Semantic Consensus Integration
// ============================================================================

pub enum MbrMetric {
	f1
	rouge_l
}

pub struct MbrSelectionResult {
pub:
	selected_index    int
	selected_text     string
	metric            MbrMetric
	similarity_matrix [][]f64
	utility_scores    []f64
	best_utility      f64
	runner_up_utility f64
	consensus_gap     f64
}

fn tokenize_mbr_words(text string) []string {
	trimmed := text.trim_space()
	if trimmed.len == 0 {
		return []string{}
	}
	mut toks := []string{}
	mut cur := strings.new_builder(24)
	for b in trimmed.to_lower() {
		is_word := (b >= `a` && b <= `z`) || (b >= `0` && b <= `9`) || b == `_` || b >= 0x80
		if is_word {
			cur.write_u8(b)
		} else if cur.len > 0 {
			toks << cur.str()
			cur = strings.new_builder(24)
		}
	}
	if cur.len > 0 {
		toks << cur.str()
	}
	if toks.len == 0 {
		return trimmed.split_any(' \t\r\n').filter(it.len > 0)
	}
	return toks
}

// Symmetric bag-of-words token F1 similarity in [0.0, 1.0].
pub fn mbr_token_f1(a string, b string) f64 {
	if a.trim_space() == b.trim_space() {
		return 1.0
	}
	ta := tokenize_mbr_words(a)
	tb := tokenize_mbr_words(b)
	if ta.len == 0 && tb.len == 0 {
		return 1.0
	}
	if ta.len == 0 || tb.len == 0 {
		return 0.0
	}
	mut ca := map[string]int{}
	for tok in ta {
		ca[tok] = (ca[tok] or { 0 }) + 1
	}
	mut cb := map[string]int{}
	for tok in tb {
		cb[tok] = (cb[tok] or { 0 }) + 1
	}
	mut overlap := 0
	for tok, cnt_a in ca {
		cnt_b := cb[tok] or { 0 }
		if cnt_b > 0 {
			overlap += if cnt_a < cnt_b { cnt_a } else { cnt_b }
		}
	}
	return (2.0 * f64(overlap)) / f64(ta.len + tb.len)
}

// Symmetric ROUGE-L (LCS F1) similarity in [0.0, 1.0].
pub fn mbr_rouge_l(a string, b string) f64 {
	if a.trim_space() == b.trim_space() {
		return 1.0
	}
	mut ta := tokenize_mbr_words(a)
	mut tb := tokenize_mbr_words(b)
	if ta.len == 0 && tb.len == 0 {
		return 1.0
	}
	if ta.len == 0 || tb.len == 0 {
		return 0.0
	}
	// Cap sequence length for deterministic O(min(M,N)) space bounded-latency DP.
	max_seq := 512
	if ta.len > max_seq {
		ta = ta[..max_seq].clone()
	}
	if tb.len > max_seq {
		tb = tb[..max_seq].clone()
	}
	// Always iterate outer loop over longer slice, DP row over shorter slice for symmetry & low RAM.
	long_t := if ta.len >= tb.len { ta } else { tb }
	short_t := if ta.len >= tb.len { tb } else { ta }
	m := short_t.len
	mut prev := []int{len: m + 1}
	mut curr := []int{len: m + 1}
	for tok_l in long_t {
		for j := 0; j < m; j++ {
			if tok_l == short_t[j] {
				curr[j + 1] = prev[j] + 1
			} else {
				up := prev[j + 1]
				left := curr[j]
				curr[j + 1] = if up >= left { up } else { left }
			}
		}
		for j := 0; j <= m; j++ {
			prev[j] = curr[j]
			curr[j] = 0
		}
	}
	lcs := prev[m]
	return (2.0 * f64(lcs)) / f64(ta.len + tb.len)
}

fn mbr_pairwise_sim(a string, b string, metric MbrMetric) f64 {
	return match metric {
		.f1 { mbr_token_f1(a, b) }
		.rouge_l { mbr_rouge_l(a, b) }
	}
}

// NCM §4.5 Minimum Bayes Risk (MBR) decoder: selects argmax_i (1/K) sum_j S[i,j]
// with deterministic tie-breaking by lowest index.
pub fn mbr_select_candidate(candidates []string, metric MbrMetric) MbrSelectionResult {
	return mbr_select_candidate_with_conf(candidates, []f64{}, metric)
}

// NCM §4.5 MBR decoder with optional DeepConf confidence tie-breaker (falls back to lowest index).
pub fn mbr_select_candidate_with_conf(candidates []string, confidences []f64, metric MbrMetric) MbrSelectionResult {
	k := candidates.len
	if k == 0 {
		return MbrSelectionResult{
			selected_index: -1
			metric:         metric
		}
	}
	mut sim := [][]f64{len: k, init: []f64{len: k}}
	for i := 0; i < k; i++ {
		sim[i][i] = 1.0
		for j := i + 1; j < k; j++ {
			s := mbr_pairwise_sim(candidates[i], candidates[j], metric)
			sim[i][j] = s
			sim[j][i] = s
		}
	}
	mut utilities := []f64{len: k}
	for i := 0; i < k; i++ {
		mut sum := 0.0
		for j := 0; j < k; j++ {
			sum += sim[i][j]
		}
		utilities[i] = sum / f64(k)
	}
	has_conf := confidences.len == k
	eps := 1e-12
	mut best_i := 0
	for i := 1; i < k; i++ {
		if utilities[i] > utilities[best_i] + eps {
			best_i = i
		} else if math.abs(utilities[i] - utilities[best_i]) <= eps {
			if has_conf && confidences[i] > confidences[best_i] + eps {
				best_i = i
			}
			// Otherwise keep lowest index (best_i < i).
		}
	}
	mut runner_up := 0.0
	if k > 1 {
		mut set_ru := false
		for i := 0; i < k; i++ {
			if i == best_i {
				continue
			}
			if !set_ru || utilities[i] > runner_up {
				runner_up = utilities[i]
				set_ru = true
			}
		}
	}
	best_u := utilities[best_i]
	gap := if k > 1 { best_u - runner_up } else { 0.0 }
	return MbrSelectionResult{
		selected_index:    best_i
		selected_text:     candidates[best_i]
		metric:            metric
		similarity_matrix: sim
		utility_scores:    utilities
		best_utility:      best_u
		runner_up_utility: runner_up
		consensus_gap:     gap
	}
}

// ---- Unified Quorum-2 + MBR Selector ----

pub struct CandidateSample {
pub:
	index          int
	text           string
	reasoning      string
	tool_calls     []ParsedToolCall
	finish_reason  string = 'stop'
	logprob_sum    f64
	deepconf_score f64
}

pub struct UnifiedConsensusConfig {
pub:
	metric               MbrMetric = .f1
	disable_stuck_quorum bool
	reject_hollow        bool = true
	min_quorum_agreement int  = 2
}

pub struct UnifiedConsensusResult {
pub:
	selected_index        int
	selected_text         string
	selected_tools        []ParsedToolCall
	resolution_path       string
	quorum_reached        bool
	quorum_bypassed       bool
	agreement_count       int
	rejected_hollow_count int
	mbr_utility           f64
	mbr_consensus_gap     f64
	canonical_fingerprint string
}

fn strip_think_for_consensus(content string) string {
	mut sb := strings.new_builder(content.len)
	mut pos := 0
	for pos < content.len {
		open_xml := content.index_after('<think>', pos) or { -1 }
		open_br := content.index_after('[THINK]', pos) or { -1 }
		open_idx := if open_xml >= 0 && (open_br < 0 || open_xml < open_br) {
			open_xml
		} else {
			open_br
		}
		if open_idx < 0 {
			sb.write_string(content[pos..])
			break
		}
		sb.write_string(content[pos..open_idx])
		close_xml := content.index_after('</think>', open_idx + 7) or { -1 }
		close_br := content.index_after('[/THINK]', open_idx + 7) or { -1 }
		close_idx := if close_xml >= 0 && (close_br < 0 || close_xml < close_br) {
			close_xml
		} else {
			close_br
		}
		if close_idx < 0 {
			break
		}
		pos = close_idx + 8
	}
	return sb.str()
}

fn is_candidate_hollow(s CandidateSample) bool {
	if s.tool_calls.len > 0 {
		return false
	}
	vis := strip_think_for_consensus(s.text).trim_space()
	if vis.len == 0 {
		return true
	}
	for b in vis {
		if (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`) || b >= 0x80 {
			return false
		}
	}
	return true
}

fn candidate_mbr_surface(s CandidateSample) string {
	mut sb := strings.new_builder(s.text.len + 64)
	vis := strip_think_for_consensus(s.text).trim_space()
	if vis.len > 0 {
		sb.write_string(vis)
	}
	if s.tool_calls.len > 0 {
		if sb.len > 0 {
			sb.write_u8(` `)
		}
		for tc in s.tool_calls {
			sb.write_string(tc.name.trim_space().to_lower())
			sb.write_u8(` `)
			if tc.name.to_lower() in ['bash', 'shell', 'run_command', 'exec'] {
				cmd_str := tc.args['command'] or { tc.args['cmd'] or { '' } }
				sb.write_string(canonicalize_bash_command(cmd_str))
			} else {
				mut ks := tc.args.keys()
				ks.sort()
				for k in ks {
					sb.write_string('${k} ${tc.args[k].trim_space()} ')
				}
			}
		}
	}
	return sb.str().trim_space()
}

fn effective_candidate_conf(s CandidateSample) f64 {
	if s.deepconf_score > 0.0 {
		return s.deepconf_score
	}
	if s.logprob_sum < 0.0 {
		return math.exp(s.logprob_sum)
	}
	return 0.0
}

// Unified Quorum-2 + MBR selector:
// 1. Rejects hollow completions when enabled.
// 2. Runs zero-arbiter Quorum-2 semantic agreement first (unless disable_stuck_quorum is set).
// 3. Falls back deterministically to NCM §4.5 MBR + DeepConf confidence on 3-way splits or stuck-quorum bypass.
pub fn select_best_candidate_quorum_or_mbr(samples []CandidateSample, cfg UnifiedConsensusConfig) UnifiedConsensusResult {
	if samples.len == 0 {
		return UnifiedConsensusResult{
			selected_index:  -1
			resolution_path: 'empty'
		}
	}
	mut valid := []CandidateSample{cap: samples.len}
	mut rejected_hollow := 0
	for s in samples {
		if cfg.reject_hollow && is_candidate_hollow(s) {
			rejected_hollow++
			continue
		}
		valid << s
	}
	if valid.len == 0 {
		// All candidates were hollow: pick highest DeepConf / logprob fallback.
		mut best_i := 0
		mut best_c := effective_candidate_conf(samples[0])
		for i := 1; i < samples.len; i++ {
			c := effective_candidate_conf(samples[i])
			if c > best_c {
				best_c = c
				best_i = i
			}
		}
		w := samples[best_i]
		return UnifiedConsensusResult{
			selected_index:        w.index
			selected_text:         w.text
			selected_tools:        w.tool_calls
			resolution_path:       'all_hollow_fallback'
			rejected_hollow_count: rejected_hollow
			canonical_fingerprint: canonicalize_semantic_answer(w.text, w.tool_calls)
		}
	}
	if valid.len == 1 {
		w := valid[0]
		return UnifiedConsensusResult{
			selected_index:        w.index
			selected_text:         w.text
			selected_tools:        w.tool_calls
			resolution_path:       'single_valid'
			agreement_count:       1
			rejected_hollow_count: rejected_hollow
			mbr_utility:           1.0
			canonical_fingerprint: canonicalize_semantic_answer(w.text, w.tool_calls)
		}
	}

	min_req := if cfg.min_quorum_agreement >= 2 { cfg.min_quorum_agreement } else { 2 }
	if !cfg.disable_stuck_quorum {
		mut qsamples := []QuorumSample{cap: valid.len}
		for s in valid {
			qsamples << QuorumSample{
				index:         s.index
				text:          s.text
				tool_calls:    s.tool_calls
				finish_reason: s.finish_reason
				logprob_sum:   if s.deepconf_score > 0.0 {
					math.log(s.deepconf_score)
				} else {
					s.logprob_sum
				}
			}
		}
		qres := select_quorum2_consensus(qsamples)
		if qres.quorum_reached && qres.agreement_count >= min_req {
			return UnifiedConsensusResult{
				selected_index:        qres.selected_index
				selected_text:         qres.selected_text
				selected_tools:        qres.selected_tools
				resolution_path:       'quorum2'
				quorum_reached:        true
				agreement_count:       qres.agreement_count
				rejected_hollow_count: rejected_hollow
				mbr_utility:           f64(qres.agreement_count) / f64(valid.len)
				canonical_fingerprint: qres.canonical_fingerprint
			}
		}
	}

	// Deterministic 0.00s fallback: NCM §4.5 MBR + DeepConf tie-break.
	mut surfaces := []string{cap: valid.len}
	mut confs := []f64{cap: valid.len}
	for s in valid {
		surfaces << candidate_mbr_surface(s)
		confs << effective_candidate_conf(s)
	}
	mbr := mbr_select_candidate_with_conf(surfaces, confs, cfg.metric)
	w := valid[mbr.selected_index]
	return UnifiedConsensusResult{
		selected_index:        w.index
		selected_text:         w.text
		selected_tools:        w.tool_calls
		resolution_path:       'mbr_fallback'
		quorum_reached:        false
		quorum_bypassed:       cfg.disable_stuck_quorum
		agreement_count:       1
		rejected_hollow_count: rejected_hollow
		mbr_utility:           mbr.best_utility
		mbr_consensus_gap:     mbr.consensus_gap
		canonical_fingerprint: canonicalize_semantic_answer(w.text, w.tool_calls)
	}
}
