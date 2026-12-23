module cognition

import math
import tokenizer

// ===== D3-11: Multi-modal repetition/loop guard + semantic tool-call loop guard =====

pub struct OutputLoopGuard {
pub mut:
	window            []u32
	ext_window        []u32
	text_tail         string
	last_cause        string
	consec_same_count int
	last_tok          u32
}

fn check_token_period_repeat(buf []u32, min_p int, max_p int, min_reps int) bool {
	n := buf.len
	if n < min_p * min_reps {
		return false
	}
	hi := if n / min_reps < max_p { n / min_reps } else { max_p }
	last_tok := buf[n - 1]
	for p := min_p; p <= hi; p++ {
		if last_tok != buf[n - 1 - p]
			|| (min_reps >= 3 && last_tok != buf[n - 1 - 2 * p]) {
			continue
		}
		base := n - p
		mut matched := true
		for rep := 1; rep < min_reps; rep++ {
			off := base - rep * p
			for i := 0; i < p; i++ {
				if buf[off + i] != buf[base + i] {
					matched = false
					break
				}
			}
			if !matched {
				break
			}
		}
		if matched {
			return true
		}
	}
	return false
}

// Multi-modal token loop guard:
// - Period 1 repeated >= 64 consecutive times
// - Short periods 2..7 repeated >= 24 consecutive times (max span 168 <= ext_window 576)
// - Medium periods 8..32 repeated >= 8 consecutive times (max span 256 <= ext_window 576)
// - Long periods 33..96 repeated >= 6 consecutive times (max span 576 <= ext_window 576)
// Preserves `window.len <= 128` invariant for callers inspecting `g.window`.
pub fn (mut g OutputLoopGuard) push_and_check(tok u32) bool {
	if g.consec_same_count > 0 && tok == g.last_tok {
		g.consec_same_count++
	} else {
		g.last_tok = tok
		g.consec_same_count = 1
	}
	if g.window.len >= 128 {
		g.window.delete(0)
	}
	g.window << tok
	if g.ext_window.len >= 576 {
		g.ext_window.delete(0)
	}
	g.ext_window << tok

	if g.consec_same_count >= 64 {
		g.last_cause = 'short_period_1'
		return true
	}
	if check_token_period_repeat(g.ext_window, 2, 7, 24) {
		g.last_cause = 'short_period_2_7'
		return true
	}
	if check_token_period_repeat(g.ext_window, 8, 32, 8) {
		g.last_cause = 'medium_period_8_32'
		return true
	}
	if check_token_period_repeat(g.ext_window, 33, 96, 6) {
		g.last_cause = 'long_period_33_96'
		return true
	}
	return false
}

// Pure-V LZ77-style compressibility ratio estimator on `s` (proxy for zlib ratio).
// Returns compressed_bytes / raw_bytes in (0.0, 1.0]. Highly repetitive text scores < 0.25.
pub fn estimate_compression_ratio(s string) f32 {
	n := s.len
	if n == 0 {
		return f32(1.0)
	}
	mut compressed := 0
	mut i := 0
	for i < n {
		mut best_len := 0
		win_start := if i > 256 { i - 256 } else { 0 }
		for j := win_start; j < i; j++ {
			mut k := 0
			for i + k < n && k < 64 && s[j + k] == s[i + k] {
				k++
			}
			if k > best_len {
				best_len = k
			}
		}
		if best_len >= 4 {
			compressed += 2 // (dist, len) backreference token
			i += best_len
		} else {
			compressed++
			i++
		}
	}
	return f32(compressed) / f32(n)
}

// Text-level multi-modal loop guard:
// 1. 64-char sliding window: fires if the trailing 64-byte slice appears >= 3 times in the recent 2048-byte tail.
// 2. Compression ratio: fires if the trailing 512 bytes compress to ratio < 0.22 (catches slightly mutated/numbered loops).
pub fn (mut g OutputLoopGuard) push_text_and_check(chunk string) bool {
	if chunk.len == 0 {
		return false
	}
	g.text_tail += chunk
	if g.text_tail.len > 2048 {
		g.text_tail = g.text_tail[g.text_tail.len - 2048..]
	}
	if g.text_tail.len >= 192 {
		needle := g.text_tail[g.text_tail.len - 64..]
		mut count := 0
		mut pos := 0
		for pos + 64 <= g.text_tail.len {
			if idx := g.text_tail.index_after(needle, pos) {
				count++
				if count >= 3 {
					g.last_cause = 'window_64_repeat'
					return true
				}
				pos = idx + 1
			} else {
				break
			}
		}
	}
	// Runaway malformed tool-call marker storm: consecutive [TOOL_CALLS] headers that
	// never reach [ARGS] before the next marker. Only fully-delimited segments count so
	// a valid in-flight marker (whose [ARGS] has not streamed yet) is never flagged.
	if g.text_tail.len >= 64 && g.text_tail.contains('[TOOL_CALLS]') {
		mut malformed := 0
		mut pos := 0
		for {
			mi := g.text_tail.index_after('[TOOL_CALLS]', pos) or { break }
			seg_start := mi + '[TOOL_CALLS]'.len
			next_m := g.text_tail.index_after('[TOOL_CALLS]', seg_start) or { -1 }
			if next_m < 0 {
				break
			}
			seg := g.text_tail[seg_start..next_m]
			if !seg.contains('[ARGS]') {
				// Legacy `[TOOL_CALLS][{...}]` arrays legitimately have no [ARGS].
				mut valid_legacy := false
				seg_trim := seg.trim_space()
				if seg_trim.starts_with('[') {
					_, ok := skip_json_value_end(seg_trim, 0, seg_trim.len)
					valid_legacy = ok
				}
				if !valid_legacy {
					malformed++
				}
			}
			pos = next_m
		}
		if malformed >= 4 {
			g.last_cause = 'malformed_tool_call_marker_storm'
			return true
		}
	}
	if g.text_tail.len >= 256 {
		sample := if g.text_tail.len > 512 {
			g.text_tail[g.text_tail.len - 512..]
		} else {
			g.text_tail
		}
		if estimate_compression_ratio(sample) < f32(0.22) {
			g.last_cause = 'low_compression_ratio'
			return true
		}
	}
	return false
}

// Multi-turn semantic tool-call loop guard (D3-11): detects repeated identical
// tool invocations `(name, canonical_args)` and alternating ping-pong loops (`A->B->A->B->A->B`).
pub struct ToolCallLoopGuard {
pub:
	max_identical int = 3
	window_size   int = 8
pub mut:
	recent_sigs []string
	last_cause  string
}

pub fn new_tool_call_loop_guard(max_identical int, window_size int) ToolCallLoopGuard {
	return ToolCallLoopGuard{
		max_identical: if max_identical > 1 { max_identical } else { 3 }
		window_size:   if window_size > 2 { window_size } else { 8 }
	}
}

pub fn (mut g ToolCallLoopGuard) reset() {
	g.recent_sigs = []string{}
	g.last_cause = ''
}

pub fn (mut g ToolCallLoopGuard) record_raw_and_check(name string, args_json string) bool {
	canon_args := canonicalize_json_preserve_order(args_json)
	sig := '${name.trim_space().to_lower()}:${canon_args}'
	if g.recent_sigs.len >= g.window_size {
		g.recent_sigs.delete(0)
	}
	g.recent_sigs << sig
	mut count := 0
	for s in g.recent_sigs {
		if s == sig {
			count++
		}
	}
	if count >= g.max_identical {
		g.last_cause = 'identical_tool_call_loop'
		return true
	}
	// Alternating ping-pong loop: A, B, A, B, A, B
	n := g.recent_sigs.len
	if n >= 6 {
		a := g.recent_sigs[n - 2]
		b := g.recent_sigs[n - 1]
		if a != b && g.recent_sigs[n - 4] == a && g.recent_sigs[n - 3] == b
			&& g.recent_sigs[n - 6] == a && g.recent_sigs[n - 5] == b {
			g.last_cause = 'ping_pong_tool_call_loop'
			return true
		}
	}
	return false
}

pub fn (mut g ToolCallLoopGuard) record_and_check(tc ParsedToolCall) bool {
	args_json := normalize_tool_args_json(tc.args, '')
	return g.record_raw_and_check(tc.name, args_json)
}

// Unified LoopGuard combining token/text multi-modal output repetition detection
// and semantic tool-call loop detection.
pub struct LoopGuard {
pub mut:
	output OutputLoopGuard
	tools  ToolCallLoopGuard = new_tool_call_loop_guard(3, 8)
}

pub fn new_loop_guard() LoopGuard {
	return LoopGuard{
		output: OutputLoopGuard{}
		tools:  new_tool_call_loop_guard(3, 8)
	}
}

pub fn (mut g LoopGuard) check_token(tok u32, text_chunk string) bool {
	if g.output.push_and_check(tok) {
		return true
	}
	return g.output.push_text_and_check(text_chunk)
}

pub fn (mut g LoopGuard) check_tool_call(tc ParsedToolCall) bool {
	return g.tools.record_and_check(tc)
}

// History loop-collapse (D3-11): collapses consecutive identical assistant messages in
// conversation history into a single message with a `[repeated N times]` marker.
pub fn collapse_history_loops(msgs []tokenizer.ChatMessage) []tokenizer.ChatMessage {
	mut out := []tokenizer.ChatMessage{cap: msgs.len}
	mut i := 0
	for i < msgs.len {
		m := msgs[i]
		if m.role == 'assistant' && m.tool_calls.len == 0 && m.content.trim_space().len > 0 {
			mut j := i + 1
			for j < msgs.len && msgs[j].role == 'assistant' && msgs[j].tool_calls.len == 0
				&& msgs[j].content == m.content {
				j++
			}
			reps := j - i
			if reps > 1 {
				out << tokenizer.ChatMessage{
					role:              m.role
					content:           '${m.content}\n[collapsed ${reps} identical assistant turns]'
					reasoning_content: m.reasoning_content
					tool_calls:        m.tool_calls
					tool_call_id:      m.tool_call_id
					name:              m.name
					images:            m.images
				}
				i = j
				continue
			}
		}
		out << m
		i++
	}
	return out
}

// ============================================================================
// D3-14: DRY repetition sampler, penalty_last_n, text-keyed logit_bias,
// --force-sampling, model-card default sampling profiles, & 3-tier EOS
// ============================================================================

pub struct DrySamplerConfig {
pub mut:
	multiplier        f32
	base              f32 = 1.75
	allowed_length    int = 2
	penalty_last_n    int = 256
	sequence_breakers []int
}

fn is_dry_breaker(tok int, breakers []int) bool {
	for b in breakers {
		if b == tok {
			return true
		}
	}
	return false
}

// Apply DRY (Don't Repeat Yourself) repetition penalty to `logits` in-place.
// Scans the last `cfg.penalty_last_n` tokens (`-1` = full history, `0` = off),
// finds every occurrence of the current suffix not crossing a sequence breaker,
// and penalizes each candidate continuation token `t` by:
//   multiplier * base^(max_match_len - allowed_length)
// when `max_match_len >= allowed_length`.
// Returns the number of distinct tokens penalized.
pub fn apply_dry_penalty(mut logits []f32, history []int, cfg DrySamplerConfig) int {
	if cfg.multiplier <= 0.0 || cfg.penalty_last_n == 0 || history.len < 2 || logits.len == 0 {
		return 0
	}
	allowed := if cfg.allowed_length > 0 { cfg.allowed_length } else { 1 }
	base := if cfg.base >= 1.0 { f64(cfg.base) } else { 1.0 }
	win_start := if cfg.penalty_last_n < 0 || cfg.penalty_last_n >= history.len {
		0
	} else {
		history.len - cfg.penalty_last_n
	}
	last_idx := history.len - 1
	last_tok := history[last_idx]
	if is_dry_breaker(last_tok, cfg.sequence_breakers) {
		return 0
	}
	// Map candidate next token -> maximum matched suffix length.
	mut max_match := map[int]int{}
	for pos := last_idx - 1; pos >= win_start; pos-- {
		if history[pos] != last_tok {
			continue
		}
		next_tok := history[pos + 1]
		if next_tok < 0 || next_tok >= logits.len || is_dry_breaker(next_tok, cfg.sequence_breakers) {
			continue
		}
		// Extend match backwards while tokens agree and neither is a sequence breaker.
		mut match_len := 1
		for {
			p_prev := pos - match_len
			e_prev := last_idx - match_len
			if p_prev < win_start || e_prev < win_start {
				break
			}
			if history[p_prev] != history[e_prev] {
				break
			}
			if is_dry_breaker(history[p_prev], cfg.sequence_breakers) {
				break
			}
			match_len++
		}
		if match_len >= allowed {
			prev_best := max_match[next_tok] or { 0 }
			if match_len > prev_best {
				max_match[next_tok] = match_len
			}
		}
	}
	mut penalized := 0
	max_dry_penalty := f64(1e6)
	for tid, mlen in max_match {
		exponent := f64(mlen - allowed)
		raw_pow := if exponent > 64.0 { max_dry_penalty } else { math.pow(base, exponent) }
		mut pen := f64(cfg.multiplier) * raw_pow
		if math.is_nan(pen) {
			continue
		}
		if math.is_inf(pen, 0) || pen > max_dry_penalty {
			pen = max_dry_penalty
		} else if pen < -max_dry_penalty {
			pen = -max_dry_penalty
		}
		logits[tid] = f32(f64(logits[tid]) - pen)
		penalized++
	}
	return penalized
}

// Apply repetition, frequency, and presence penalties strictly over the last
// `penalty_last_n` tokens (`0` = disabled, `-1` = full history).
// Returns the number of distinct tokens penalized.
pub fn apply_windowed_penalties(mut logits []f32, history []int, penalty_last_n int, rep_penalty f32, freq_penalty f32, pres_penalty f32) int {
	if penalty_last_n == 0 || history.len == 0 || logits.len == 0 {
		return 0
	}
	has_rep := rep_penalty > 0.0 && rep_penalty != 1.0
	has_freq := freq_penalty != 0.0
	has_pres := pres_penalty != 0.0
	if !has_rep && !has_freq && !has_pres {
		return 0
	}
	win_start := if penalty_last_n < 0 || penalty_last_n >= history.len {
		0
	} else {
		history.len - penalty_last_n
	}
	mut counts := map[int]int{}
	for i := win_start; i < history.len; i++ {
		tid := history[i]
		if tid >= 0 && tid < logits.len {
			counts[tid] = (counts[tid] or { 0 }) + 1
		}
	}
	mut touched := 0
	for tid, cnt in counts {
		mut v := logits[tid]
		if has_rep {
			if v > 0.0 {
				v /= rep_penalty
			} else {
				v *= rep_penalty
			}
		}
		if has_freq {
			v -= freq_penalty * f32(cnt)
		}
		if has_pres && cnt > 0 {
			v -= pres_penalty
		}
		logits[tid] = v
		touched++
	}
	return touched
}

pub struct ResolvedLogitBias {
pub:
	token_id int
	bias     f32
}

// Resolve `logit_bias` entries keyed either by integer token ID ("151645") or
// by literal token text ("<|im_end|>", "Sorry") against `vocab_strs`.
// Clamps biases to `[-max_abs_bias, +max_abs_bias]` and merges duplicate IDs.
pub fn resolve_text_logit_bias(raw_bias map[string]f32, vocab_strs []string, max_abs_bias f32) []ResolvedLogitBias {
	cap_bias := if max_abs_bias > 0.0 { max_abs_bias } else { f32(100.0) }
	mut merged := map[int]f32{}
	mut text_to_id := map[string]int{}
	for tid, s in vocab_strs {
		if s !in text_to_id {
			text_to_id[s] = tid
		}
	}
	for k, raw_v in raw_bias {
		mut v := raw_v
		if math.is_nan(f64(v)) {
			continue
		}
		if v > cap_bias {
			v = cap_bias
		} else if v < -cap_bias {
			v = -cap_bias
		}
		// Try integer token ID first when the entire key is ASCII digits.
		mut is_uint := k.len > 0
		for i := 0; i < k.len; i++ {
			if k[i] < `0` || k[i] > `9` {
				is_uint = false
				break
			}
		}
		if is_uint {
			tid := k.int()
			if tid >= 0 && tid < vocab_strs.len {
				merged[tid] = v
				continue
			}
		}
		// Exact text match in vocabulary.
		if tid := text_to_id[k] {
			merged[tid] = v
			continue
		}
		// Greedy longest-token decomposition for multi-token text bias strings.
		mut pos := 0
		for pos < k.len {
			rem := k[pos..]
			mut best_id := -1
			mut best_len := 0
			for tid, tok in vocab_strs {
				if tok.len > best_len && tok.len <= rem.len && rem.starts_with(tok) {
					best_len = tok.len
					best_id = tid
				}
			}
			if best_id < 0 {
				break
			}
			merged[best_id] = v
			pos += best_len
		}
	}
	mut ids := merged.keys()
	ids.sort()
	mut out := []ResolvedLogitBias{cap: ids.len}
	for tid in ids {
		out << ResolvedLogitBias{
			token_id: tid
			bias:     merged[tid]
		}
	}
	return out
}

pub fn apply_resolved_logit_bias(mut logits []f32, biases []ResolvedLogitBias) {
	for b in biases {
		if b.token_id >= 0 && b.token_id < logits.len {
			logits[b.token_id] += b.bias
		}
	}
}

pub struct ModelCardSamplingProfile {
pub:
	family         string
	params         SamplerParams
	dry            DrySamplerConfig
	penalty_last_n int = 64
}

// Model-card default sampling profiles keyed by checkpoint family name.
// Matches published vendor model-card recommendations (Qwen, DeepSeek, Gemma,
// Mistral); callers override individual fields via explicit request parameters
// or unconditionally via `--force-sampling`.
pub fn model_card_default_sampling(model_name string) ModelCardSamplingProfile {
	low := model_name.to_lower()
	if low.contains('qwen4') || low.contains('qwen3') || low.contains('qwen') {
		return ModelCardSamplingProfile{
			family:         'qwen'
			params:         SamplerParams{
				temperature:        0.6
				top_p:              0.95
				top_k:              20
				min_p:              0.0
				repetition_penalty: 1.0
				presence_penalty:   0.0
				frequency_penalty:  0.0
				max_tokens:         4096
			}
			dry:            DrySamplerConfig{
				multiplier:     0.0
				base:           1.75
				allowed_length: 2
				penalty_last_n: 256
			}
			penalty_last_n: 64
		}
	}
	if low.contains('deepseek') || low.contains('dsv4') {
		return ModelCardSamplingProfile{
			family:         'deepseek'
			params:         SamplerParams{
				temperature:        0.6
				top_p:              0.95
				top_k:              0
				min_p:              0.0
				repetition_penalty: 1.0
				max_tokens:         4096
			}
			dry:            DrySamplerConfig{
				multiplier:     0.0
				base:           1.75
				allowed_length: 2
				penalty_last_n: 256
			}
			penalty_last_n: 64
		}
	}
	if low.contains('gemma') {
		return ModelCardSamplingProfile{
			family:         'gemma'
			params:         SamplerParams{
				temperature:        1.0
				top_p:              0.95
				top_k:              64
				min_p:              0.0
				repetition_penalty: 1.0
				max_tokens:         4096
			}
			dry:            DrySamplerConfig{
				multiplier:     0.0
				base:           1.75
				allowed_length: 2
				penalty_last_n: 256
			}
			penalty_last_n: 64
		}
	}
	if low.contains('mistral') {
		return ModelCardSamplingProfile{
			family:         'mistral'
			params:         SamplerParams{
				temperature:        0.7
				top_p:              0.9
				top_k:              0
				min_p:              0.05
				repetition_penalty: 1.0
				max_tokens:         4096
			}
			dry:            DrySamplerConfig{
				multiplier:     0.0
				base:           1.75
				allowed_length: 2
				penalty_last_n: 256
			}
			penalty_last_n: 64
		}
	}
	return ModelCardSamplingProfile{
		family:         'default'
		params:         SamplerParams{}
		dry:            DrySamplerConfig{
			multiplier:     0.0
			base:           1.75
			allowed_length: 2
			penalty_last_n: 256
		}
		penalty_last_n: 64
	}
}

// Resolve effective sampling parameters:
//   - If `--force-sampling` (`force_sampling == true`), server-forced parameters
//     unconditionally override client request values.
//   - Otherwise, starts from the model-card default profile and overrides only
//     fields explicitly supplied in the request.
pub fn resolve_effective_sampling(req SamplerParams, req_has_temp bool, req_has_top_p bool, req_has_top_k bool, req_has_min_p bool, model_name string, force_sampling bool, forced SamplerParams) SamplerParams {
	if force_sampling {
		return normalize_sampler_params(forced)
	}
	prof := model_card_default_sampling(model_name)
	mut out := prof.params
	if req_has_temp {
		out.temperature = req.temperature
	}
	if req_has_top_p {
		out.top_p = req.top_p
	}
	if req_has_top_k {
		out.top_k = req.top_k
	}
	if req_has_min_p {
		out.min_p = req.min_p
	}
	out.repetition_penalty = req.repetition_penalty
	out.presence_penalty = req.presence_penalty
	out.frequency_penalty = req.frequency_penalty
	out.seed = req.seed
	if req.max_tokens > 0 {
		out.max_tokens = req.max_tokens
	}
	out.stop = req.stop.clone()
	return normalize_sampler_params(out)
}

pub struct EosResolutionResult {
pub:
	eos_ids []int
	tier    int
	source  string
}

fn dedup_valid_eos(raw []int, vocab_size int) []int {
	mut seen := map[int]bool{}
	mut out := []int{}
	for id in raw {
		if id >= 0 && (vocab_size <= 0 || id < vocab_size) && id !in seen {
			seen[id] = true
			out << id
		}
	}
	return out
}

// 3-tier resilient EOS resolution:
//   Tier 1: `generation_config.json` `eos_token_id`
//   Tier 2: `config.json` `eos_token_id`
//   Tier 3: Vocabulary probe for canonical end-of-turn / EOS sentinel strings
pub fn resolve_eos_tokens_3tier(gen_config_eos []int, config_eos []int, vocab_strs []string, vocab_size int) EosResolutionResult {
	eff_v := if vocab_size > 0 { vocab_size } else { vocab_strs.len }
	t1 := dedup_valid_eos(gen_config_eos, eff_v)
	if t1.len > 0 {
		return EosResolutionResult{
			eos_ids: t1
			tier:    1
			source:  'generation_config'
		}
	}
	t2 := dedup_valid_eos(config_eos, eff_v)
	if t2.len > 0 {
		return EosResolutionResult{
			eos_ids: t2
			tier:    2
			source:  'config'
		}
	}
	sentinels := [
		'<|im_end|>',
		'<|endoftext|>',
		'</s>',
		'<|eot_id|>',
		'<end_of_turn>',
		'<eos>',
		'<|end|>',
	]
	mut found := []int{}
	mut seen := map[int]bool{}
	for s in sentinels {
		for tid, tok in vocab_strs {
			if tok == s && tid !in seen {
				seen[tid] = true
				found << tid
			}
		}
	}
	if found.len > 0 {
		return EosResolutionResult{
			eos_ids: found
			tier:    3
			source:  'vocab_sentinel_probe'
		}
	}
	return EosResolutionResult{
		eos_ids: []int{}
		tier:    0
		source:  'none'
	}
}

// ============================================================================
// Head-packed parallel-KV multi-pass decode planner
// ============================================================================

// HeadPackedLoopPlan packs P recurrent passes across virtual head groups
// [1, L_max, P * H_kv, head_dim] so all P passes execute in a single parallel
// attention wave and read model weights once per decode step.
pub struct HeadPackedLoopPlan {
pub:
	num_passes           int
	num_q_heads          int
	num_kv_heads         int
	head_dim             int
	max_seq_len          int
	packed_q_heads       int
	packed_kv_heads      int
	pass_head_stride     int
	kv_head_elem_stride  int
	kv_token_elem_stride int
	kv_pass_elem_offset  []int
	weight_read_factor   f64
	kv_wave_count        int
}

pub fn plan_head_packed_loop_decode(num_passes int, num_q_heads int, num_kv_heads int, head_dim int, max_seq_len int) !HeadPackedLoopPlan {
	if num_passes < 1 {
		return error('plan_head_packed_loop_decode requires num_passes >= 1, got ${num_passes}')
	}
	if num_kv_heads < 1 || num_q_heads < num_kv_heads || num_q_heads % num_kv_heads != 0 {
		return error('invalid head geometry: num_q_heads=${num_q_heads} num_kv_heads=${num_kv_heads}')
	}
	if head_dim <= 0 || max_seq_len <= 0 {
		return error('head_dim (${head_dim}) and max_seq_len (${max_seq_len}) must be positive')
	}
	packed_kv := num_passes * num_kv_heads
	packed_q := num_passes * num_q_heads
	pass_elem_stride := num_kv_heads * head_dim
	mut pass_offsets := []int{cap: num_passes}
	for p := 0; p < num_passes; p++ {
		pass_offsets << p * pass_elem_stride
	}
	return HeadPackedLoopPlan{
		num_passes:           num_passes
		num_q_heads:          num_q_heads
		num_kv_heads:         num_kv_heads
		head_dim:             head_dim
		max_seq_len:          max_seq_len
		packed_q_heads:       packed_q
		packed_kv_heads:      packed_kv
		pass_head_stride:     num_kv_heads
		kv_head_elem_stride:  head_dim
		kv_token_elem_stride: packed_kv * head_dim
		kv_pass_elem_offset:  pass_offsets
		weight_read_factor:   f64(num_passes)
		kv_wave_count:        1
	}
}

pub fn (p &HeadPackedLoopPlan) packed_kv_head_index(pass_idx int, kv_head_idx int) !int {
	if pass_idx < 0 || pass_idx >= p.num_passes {
		return error('pass_idx ${pass_idx} out of range [0, ${p.num_passes})')
	}
	if kv_head_idx < 0 || kv_head_idx >= p.num_kv_heads {
		return error('kv_head_idx ${kv_head_idx} out of range [0, ${p.num_kv_heads})')
	}
	return pass_idx * p.pass_head_stride + kv_head_idx
}

pub fn (p &HeadPackedLoopPlan) packed_kv_element_offset(seq_pos int, pass_idx int, kv_head_idx int) !int {
	if seq_pos < 0 || seq_pos >= p.max_seq_len {
		return error('seq_pos ${seq_pos} out of range [0, ${p.max_seq_len})')
	}
	if pass_idx < 0 || pass_idx >= p.num_passes {
		return error('pass_idx ${pass_idx} out of range [0, ${p.num_passes})')
	}
	if kv_head_idx < 0 || kv_head_idx >= p.num_kv_heads {
		return error('kv_head_idx ${kv_head_idx} out of range [0, ${p.num_kv_heads})')
	}
	if pass_idx >= p.kv_pass_elem_offset.len {
		return error('kv_pass_elem_offset missing entry for pass ${pass_idx}')
	}
	return seq_pos * p.kv_token_elem_stride + p.kv_pass_elem_offset[pass_idx] + kv_head_idx * p.kv_head_elem_stride
}

// validate_head_packed_plan verifies injectivity/non-overlap across all (pass, head)
// pairs and confirms single-wave packing and exact bandwidth reduction invariants.
pub fn (p &HeadPackedLoopPlan) validate_head_packed_plan() ! {
	if p.num_passes < 1 || p.num_kv_heads < 1 || p.head_dim <= 0 || p.max_seq_len <= 0 {
		return error('invalid HeadPackedLoopPlan dimensions')
	}
	if p.packed_kv_heads != p.num_passes * p.num_kv_heads {
		return error('packed_kv_heads mismatch: ${p.packed_kv_heads} != ${p.num_passes * p.num_kv_heads}')
	}
	if p.kv_pass_elem_offset.len != p.num_passes {
		return error('kv_pass_elem_offset len ${p.kv_pass_elem_offset.len} != num_passes ${p.num_passes}')
	}
	if p.kv_wave_count != 1 {
		return error('expected single parallel attention wave, got ${p.kv_wave_count}')
	}
	if p.kv_token_elem_stride < p.packed_kv_heads * p.head_dim {
		return error('kv_token_elem_stride ${p.kv_token_elem_stride} smaller than packed token footprint')
	}
	// Check head-index injectivity and non-overlapping element intervals at seq_pos=0.
	mut seen_heads := map[int]bool{}
	mut intervals := [][]int{cap: p.num_passes * p.num_kv_heads}
	for pass_i := 0; pass_i < p.num_passes; pass_i++ {
		for h := 0; h < p.num_kv_heads; h++ {
			vhead := p.packed_kv_head_index(pass_i, h)!
			if vhead < 0 || vhead >= p.packed_kv_heads {
				return error('virtual head ${vhead} out of range [0, ${p.packed_kv_heads})')
			}
			if vhead in seen_heads {
				return error('virtual head collision at head ${vhead} for (pass=${pass_i}, kv_head=${h})')
			}
			seen_heads[vhead] = true
			start := p.packed_kv_element_offset(0, pass_i, h)!
			end := start + p.head_dim
			if start < 0 || end > p.kv_token_elem_stride {
				return error('element slice [${start}, ${end}) out of token stride [0, ${p.kv_token_elem_stride})')
			}
			for prev in intervals {
				if start < prev[1] && prev[0] < end {
					return error('overlapping KV element slices [${start}, ${end}) and [${prev[0]}, ${prev[1]})')
				}
			}
			intervals << [start, end]
		}
	}
}

// bandwidth_savings_summary computes (sequential_bytes, packed_bytes, reduction_factor)
// for a single decode step across num_passes.
pub fn (p &HeadPackedLoopPlan) bandwidth_savings_summary(model_weight_bytes u64) (u64, u64, f64) {
	if model_weight_bytes == 0 || p.num_passes <= 0 {
		return u64(0), u64(0), f64(0.0)
	}
	seq_bytes := model_weight_bytes * u64(p.num_passes)
	packed_bytes := model_weight_bytes
	factor := f64(seq_bytes) / f64(packed_bytes)
	return seq_bytes, packed_bytes, factor
}
