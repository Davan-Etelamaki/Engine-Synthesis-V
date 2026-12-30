module codecs

import contracts
import math
import strings
import sync
import time

// ---- D1-11: Watermark-Quantized KV-Preserving Compaction & /compact Continuation ----

pub type WatermarkCompactionConfig = contracts.WatermarkCompactionConfig

pub type CompactionTurn = contracts.CompactionTurn

pub type CompactionPlan = contracts.CompactionPlan

pub fn quantize_watermark_tokens(raw_tokens int, step int, page_size int) int {
	if raw_tokens <= 0 {
		return 0
	}
	mut quantum := if step > 0 { step } else { 2048 }
	ps := if page_size > 0 { page_size } else { 256 }
	if quantum < ps {
		quantum = ps
	}
	// Align quantum up to page_size so watermark boundaries always land on exact KV page boundaries.
	if quantum % ps != 0 {
		quantum = ((quantum + ps - 1) / ps) * ps
	}
	return (raw_tokens / quantum) * quantum
}

pub fn plan_watermark_compaction(turns []CompactionTurn, model_max_seq_len int, page_size int, cfg WatermarkCompactionConfig) CompactionPlan {
	mode := cfg.mode.trim_space().to_lower()
	if mode == 'off' || mode == 'disabled' || turns.len == 0 || model_max_seq_len <= 0 {
		return CompactionPlan{
			should_compact: false
			reason:         'compaction_disabled_or_empty'
		}
	}
	ps := if page_size > 0 { page_size } else { 256 }
	mut total_tokens := 0
	for t in turns {
		total_tokens += if t.tokens > 0 { t.tokens } else { 0 }
	}
	trigger_ratio := if cfg.trigger_ratio > 0.0 && cfg.trigger_ratio <= 1.0 {
		cfg.trigger_ratio
	} else {
		0.80
	}
	target_ratio := if cfg.target_ratio > 0.0 && cfg.target_ratio < trigger_ratio {
		cfg.target_ratio
	} else {
		trigger_ratio * 0.625
	}
	trigger_tokens := int(f64(model_max_seq_len) * trigger_ratio)
	min_compact := if cfg.min_tokens_to_compact > 0 { cfg.min_tokens_to_compact } else { ps }
	if mode == 'auto' && (total_tokens < trigger_tokens || total_tokens < min_compact) {
		return CompactionPlan{
			should_compact:            false
			kept_prefix_tokens:        total_tokens
			kv_preserved_prefix_pages: total_tokens / ps
			reason:                    'below_watermark_trigger'
		}
	}

	// Preserve leading system / pinned turns (KV prefix anchor).
	mut prefix_end := 0
	mut prefix_tokens := 0
	if cfg.keep_system_prefix {
		for prefix_end < turns.len {
			t := turns[prefix_end]
			if t.role == 'system' || t.pinned {
				prefix_tokens += if t.tokens > 0 { t.tokens } else { 0 }
				prefix_end++
			} else {
				break
			}
		}
	}

	keep_tail := if cfg.keep_recent_turns > 0 { cfg.keep_recent_turns } else { 2 }
	mut tail_start := turns.len - keep_tail
	if tail_start < prefix_end {
		tail_start = prefix_end
	}
	if tail_start <= prefix_end {
		return CompactionPlan{
			should_compact:            false
			kept_prefix_tokens:        prefix_tokens
			kept_tail_tokens:          total_tokens - prefix_tokens
			kv_preserved_prefix_pages: prefix_tokens / ps
			reason:                    'no_compactable_middle_turns'
		}
	}

	// Quantize the compacted drop-end boundary to a watermark quantum so the kept prefix
	// up to the watermark remains KV-cache stable across turns.
	target_tokens := int(f64(model_max_seq_len) * target_ratio)
	need_drop := if total_tokens > target_tokens { total_tokens - target_tokens } else { 0 }
	quantized_need := quantize_watermark_tokens(need_drop, cfg.watermark_step_tokens, ps)
	eff_drop_goal := if quantized_need > 0 { quantized_need } else { need_drop }

	mut drop_end := prefix_end
	mut dropped := 0
	for drop_end < tail_start {
		t := turns[drop_end]
		if t.pinned {
			break
		}
		tok_c := if t.tokens > 0 { t.tokens } else { 0 }
		dropped += tok_c
		drop_end++
		if eff_drop_goal > 0 && dropped >= eff_drop_goal {
			break
		}
	}
	if drop_end <= prefix_end || dropped == 0 {
		return CompactionPlan{
			should_compact:            false
			kept_prefix_tokens:        prefix_tokens
			kept_tail_tokens:          total_tokens - prefix_tokens
			kv_preserved_prefix_pages: prefix_tokens / ps
			reason:                    'pinned_turns_blocked_compaction'
		}
	}

	mut tail_tokens := 0
	for i := drop_end; i < turns.len; i++ {
		tail_tokens += if turns[i].tokens > 0 { turns[i].tokens } else { 0 }
	}
	watermark := quantize_watermark_tokens(prefix_tokens + dropped, cfg.watermark_step_tokens, ps)
	return CompactionPlan{
		should_compact:            true
		watermark_tokens:          watermark
		drop_start_idx:            prefix_end
		drop_end_idx:              drop_end
		kept_prefix_tokens:        prefix_tokens
		kept_tail_tokens:          tail_tokens
		compacted_tokens:          dropped
		kv_preserved_prefix_pages: prefix_tokens / ps
		reason:                    'watermark_compaction_planned'
	}
}

pub fn apply_watermark_compaction(turns []CompactionTurn, plan CompactionPlan, summary string, summary_tokens int) []CompactionTurn {
	if !plan.should_compact || plan.drop_start_idx < 0 || plan.drop_end_idx > turns.len
		|| plan.drop_start_idx >= plan.drop_end_idx {
		return turns.clone()
	}
	mut out := []CompactionTurn{cap: plan.drop_start_idx + 1 + (turns.len - plan.drop_end_idx)}
	for i := 0; i < plan.drop_start_idx; i++ {
		out << turns[i]
	}
	sum_text := if summary.trim_space().len > 0 {
		summary.trim_space()
	} else {
		'[compacted ${plan.compacted_tokens} tokens at watermark ${plan.watermark_tokens}]'
	}
	sum_toks := if summary_tokens > 0 { summary_tokens } else { (sum_text.len + 3) / 4 }
	out << CompactionTurn{
		role:    'system'
		content: '[Context Compaction Summary]\n${sum_text}'
		tokens:  sum_toks
		pinned:  false
	}
	for i := plan.drop_end_idx; i < turns.len; i++ {
		out << turns[i]
	}
	return out
}

pub fn offload_compacted_turns_to_sgf(mut ctrl SgfOrbitalController, conv_id string, dropped_turns []CompactionTurn, base_pos int) int {
	if dropped_turns.len == 0 {
		return 0
	}
	cid := if conv_id.len > 0 { conv_id } else { 'default' }
	mut written := 0
	for i, t in dropped_turns {
		txt := t.content.trim_space()
		if txt.len == 0 {
			continue
		}
		preceding := if i > 0 { dropped_turns[i - 1].content } else { '' }
		keys := ctrl.write_turn(cid, base_pos + i, txt, preceding, i64(base_pos + i), []f64{},
			'')
		written += keys.len
	}
	return written
}

pub fn summarize_turns_fallback(turns []CompactionTurn, start_idx int, end_idx int, max_chars int) string {
	cap_chars := if max_chars > 64 { max_chars } else { 512 }
	mut sb := strings.new_builder(cap_chars)
	s := if start_idx < 0 { 0 } else { start_idx }
	e := if end_idx > turns.len { turns.len } else { end_idx }
	for i := s; i < e; i++ {
		line := '[${turns[i].role}] ${turns[i].content.trim_space()}\n'
		if sb.len + line.len > cap_chars {
			rem := cap_chars - sb.len
			if rem > 4 {
				sb.write_string(line[..rem - 3])
				sb.write_string('...')
			}
			break
		}
		sb.write_string(line)
	}
	return sb.str().trim_space()
}

pub type PreparedCompactSummary = contracts.PreparedCompactSummary

pub const idle_compact_default_max_entries = 512
pub const idle_compact_default_max_bytes = u64(4) * 1024 * 1024
pub const idle_compact_default_ttl_ns = i64(10) * 60 * 1_000_000_000

@[heap]
pub struct IdleCompactContinuation {
pub mut:
	mu          sync.Mutex
	summaries   map[string]PreparedCompactSummary
	total_bytes u64
	max_entries int = idle_compact_default_max_entries
	max_bytes   u64 = idle_compact_default_max_bytes
	ttl_ns      i64 = idle_compact_default_ttl_ns
	hits        u64
	misses      u64
}

pub fn new_idle_compact_continuation() IdleCompactContinuation {
	return IdleCompactContinuation{
		summaries:   map[string]PreparedCompactSummary{}
		max_entries: idle_compact_default_max_entries
		max_bytes:   idle_compact_default_max_bytes
		ttl_ns:      idle_compact_default_ttl_ns
	}
}

@[inline]
fn idle_compact_entry_bytes(s &PreparedCompactSummary) u64 {
	return u64(s.session_id.len) + u64(s.summary.len)
}

fn (mut c IdleCompactContinuation) sweep_expired_locked(now_ns i64) {
	if c.summaries.len == 0 {
		c.total_bytes = 0
		return
	}
	ttl := if c.ttl_ns > 0 { c.ttl_ns } else { idle_compact_default_ttl_ns }
	mut expired := []string{}
	for k, s in c.summaries {
		if now_ns > s.prepared_at_ns && now_ns - s.prepared_at_ns >= ttl {
			expired << k
		}
	}
	for k in expired {
		if old := c.summaries[k] {
			ob := idle_compact_entry_bytes(&old)
			c.total_bytes = if c.total_bytes >= ob { c.total_bytes - ob } else { 0 }
		}
		c.summaries.delete(k)
	}
	if c.summaries.len == 0 {
		c.summaries = map[string]PreparedCompactSummary{}
		c.total_bytes = 0
	}
}

pub fn (mut c IdleCompactContinuation) prepare_idle_summary(session_id string, watermark_tokens int, summary string, summary_tokens int) {
	trimmed := summary.trim_space()
	if session_id.len == 0 || trimmed.len == 0 {
		return
	}
	now_ns := i64(time.sys_mono_now())
	new_b := u64(session_id.len) + u64(trimmed.len)
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	max_e := if c.max_entries > 0 { c.max_entries } else { idle_compact_default_max_entries }
	max_b := if c.max_bytes > 0 { c.max_bytes } else { idle_compact_default_max_bytes }
	if new_b > max_b {
		return
	}
	c.sweep_expired_locked(now_ns)
	if old := c.summaries[session_id] {
		ob := idle_compact_entry_bytes(&old)
		c.total_bytes = if c.total_bytes >= ob { c.total_bytes - ob } else { 0 }
		c.summaries.delete(session_id)
	}
	for c.summaries.len > 0 && (c.summaries.len >= max_e || c.total_bytes > max_b - new_b) {
		mut oldest_k := ''
		mut oldest_ts := i64(0x7fffffffffffffff)
		for k, s in c.summaries {
			if oldest_k.len == 0 || s.prepared_at_ns < oldest_ts
				|| (s.prepared_at_ns == oldest_ts && k < oldest_k) {
				oldest_ts = s.prepared_at_ns
				oldest_k = k
			}
		}
		if oldest_k.len == 0 {
			break
		}
		if old := c.summaries[oldest_k] {
			ob := idle_compact_entry_bytes(&old)
			c.total_bytes = if c.total_bytes >= ob { c.total_bytes - ob } else { 0 }
		}
		c.summaries.delete(oldest_k)
	}
	c.summaries[session_id] = PreparedCompactSummary{
		session_id:       session_id
		watermark_tokens: watermark_tokens
		summary:          trimmed
		summary_tokens:   if summary_tokens > 0 { summary_tokens } else { (trimmed.len + 3) / 4 }
		prepared_at_ns:   now_ns
		consumed:         false
	}
	c.total_bytes += new_b
}

pub fn (mut c IdleCompactContinuation) has_prepared(session_id string) bool {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	c.sweep_expired_locked(i64(time.sys_mono_now()))
	if s := c.summaries[session_id] {
		return !s.consumed && s.summary.len > 0
	}
	return false
}

pub fn (mut c IdleCompactContinuation) consume_for_continuation(session_id string) ?PreparedCompactSummary {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	c.sweep_expired_locked(i64(time.sys_mono_now()))
	s := c.summaries[session_id] or {
		c.misses++
		return none
	}
	sb := idle_compact_entry_bytes(&s)
	c.total_bytes = if c.total_bytes >= sb { c.total_bytes - sb } else { 0 }
	c.summaries.delete(session_id)
	if c.summaries.len == 0 {
		c.summaries = map[string]PreparedCompactSummary{}
		c.total_bytes = 0
	}
	c.hits++
	return PreparedCompactSummary{
		session_id:       s.session_id
		watermark_tokens: s.watermark_tokens
		summary:          s.summary
		summary_tokens:   s.summary_tokens
		prepared_at_ns:   s.prepared_at_ns
		consumed:         true
	}
}

pub fn (mut c IdleCompactContinuation) invalidate(session_id string) {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	if old := c.summaries[session_id] {
		ob := idle_compact_entry_bytes(&old)
		c.total_bytes = if c.total_bytes >= ob { c.total_bytes - ob } else { 0 }
	}
	c.summaries.delete(session_id)
	if c.summaries.len == 0 {
		c.summaries = map[string]PreparedCompactSummary{}
		c.total_bytes = 0
	}
}

// invalidate_all drops every prepared idle summary (server cache-clear path) and
// returns the number of distinct sessions invalidated.
pub fn (mut c IdleCompactContinuation) invalidate_all() int {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	cnt := c.summaries.len
	c.summaries = map[string]PreparedCompactSummary{}
	c.total_bytes = 0
	return cnt
}

// ---- D1-12: HTTP 400 Reply-Token Clamp-Before-Compact Guard ----

pub type OverflowRecoveryAction = contracts.OverflowRecoveryAction

pub type OverflowRecoveryPlan = contracts.OverflowRecoveryPlan

pub fn plan_overflow_recovery(prompt_tokens int, requested_max_tokens int, model_max_seq_len int, min_reply_tokens int, auto_compact bool) OverflowRecoveryPlan {
	limit := if model_max_seq_len > 0 { model_max_seq_len } else { 393216 }
	pt := if prompt_tokens > 0 { prompt_tokens } else { 0 }
	req_out := if requested_max_tokens > 0 { requested_max_tokens } else { 0 }
	min_reply := if min_reply_tokens > 0 { min_reply_tokens } else { 1 }

	if pt >= limit {
		anth := 'prompt is too long: ${pt} tokens > ${limit} maximum'
		llama := 'exceed_context_size_error: n_prompt_tokens (${pt}) >= n_ctx (${limit})'
		if auto_compact {
			return OverflowRecoveryPlan{
				action:               .needs_compaction
				effective_max_tokens: 0
				clamped_from:         req_out
				remaining_room:       0
				error_code:           'context_length_exceeded'
				error_message:        'This model maximum context length is ${limit} tokens, however your prompt has ${pt} tokens.'
				anthropic_hint:       anth
				llama_hint:           llama
			}
		}
		return OverflowRecoveryPlan{
			action:               .context_length_exceeded
			effective_max_tokens: 0
			clamped_from:         req_out
			remaining_room:       0
			error_code:           'context_length_exceeded'
			error_message:        'This model maximum context length is ${limit} tokens, however your prompt has ${pt} tokens.'
			anthropic_hint:       anth
			llama_hint:           llama
		}
	}

	remaining := limit - pt
	if req_out > 0 && pt + req_out > limit {
		// Clamp-before-compact: if enough room remains for a reply, clamp max_tokens instead of returning 400 or compacting.
		if remaining >= min_reply {
			return OverflowRecoveryPlan{
				action:               .clamped_max_tokens
				effective_max_tokens: remaining
				clamped_from:         req_out
				remaining_room:       remaining
			}
		}
		anth := 'prompt is too long: ${pt} prompt + ${min_reply} min_reply > ${limit} maximum'
		llama := 'exceed_context_size_error: remaining ${remaining} < min_reply ${min_reply} (n_ctx=${limit})'
		if auto_compact {
			return OverflowRecoveryPlan{
				action:               .needs_compaction
				effective_max_tokens: 0
				clamped_from:         req_out
				remaining_room:       remaining
				error_code:           'context_length_exceeded'
				error_message:        'Insufficient remaining context (${remaining} tokens) for minimum reply (${min_reply} tokens) within ${limit} limit.'
				anthropic_hint:       anth
				llama_hint:           llama
			}
		}
		return OverflowRecoveryPlan{
			action:               .context_length_exceeded
			effective_max_tokens: 0
			clamped_from:         req_out
			remaining_room:       remaining
			error_code:           'context_length_exceeded'
			error_message:        'Insufficient remaining context (${remaining} tokens) for minimum reply (${min_reply} tokens) within ${limit} limit.'
			anthropic_hint:       anth
			llama_hint:           llama
		}
	}

	eff := if req_out > 0 { req_out } else { remaining }
	return OverflowRecoveryPlan{
		action:               .ok
		effective_max_tokens: eff
		clamped_from:         0
		remaining_room:       remaining
	}
}

// ---- 210K Live-Calibrated Watermark-Quantized Stale-Reasoning Compaction,
//             DeepConf Confidence Extraction & Hollow / Unclosed-Tool-Call Guards ----

pub struct TokenCalibrationEntry {
pub:
	chars_per_token    f64 = 3.5
	samples            int
	last_prompt_chars  int
	last_prompt_tokens int
}

@[heap]
pub struct BoundedTokenCalibrationTracker {
pub mut:
	mu          sync.Mutex
	capacity    int = 256
	alpha       f64 = 0.25
	default_cpt f64 = 3.5
	entries     map[string]TokenCalibrationEntry
	lru_order   []string
}

pub fn new_bounded_token_calibration_tracker(capacity int) BoundedTokenCalibrationTracker {
	cap_val := if capacity > 0 { capacity } else { 256 }
	return BoundedTokenCalibrationTracker{
		capacity:    cap_val
		alpha:       0.25
		default_cpt: 3.5
		entries:     map[string]TokenCalibrationEntry{}
		lru_order:   []string{cap: cap_val}
	}
}

fn clamp_cpt(v f64) f64 {
	if v < 1.5 {
		return 1.5
	}
	if v > 6.0 {
		return 6.0
	}
	return v
}

fn touch_lru_key(mut order []string, key string) {
	for i, k in order {
		if k == key {
			if i + 1 < order.len {
				order.delete(i)
				order << key
			}
			return
		}
	}
	order << key
}

pub fn (mut t BoundedTokenCalibrationTracker) observe(conv_id string, prompt_chars int, prompt_tokens int) f64 {
	t.mu.@lock()
	defer {
		t.mu.unlock()
	}
	def_cpt := if t.default_cpt >= 1.5 && t.default_cpt <= 6.0 { t.default_cpt } else { 3.5 }
	if conv_id.len == 0 || prompt_chars <= 0 || prompt_tokens <= 0 {
		if existing := t.entries[conv_id] {
			return existing.chars_per_token
		}
		return def_cpt
	}
	raw_cpt := clamp_cpt(f64(prompt_chars) / f64(prompt_tokens))
	alpha := if t.alpha > 0.0 && t.alpha <= 1.0 { t.alpha } else { 0.25 }
	mut next_cpt := raw_cpt
	mut samples := 1
	if prev := t.entries[conv_id] {
		next_cpt = clamp_cpt((1.0 - alpha) * prev.chars_per_token + alpha * raw_cpt)
		samples = prev.samples + 1
	}
	t.entries[conv_id] = TokenCalibrationEntry{
		chars_per_token:    next_cpt
		samples:            samples
		last_prompt_chars:  prompt_chars
		last_prompt_tokens: prompt_tokens
	}
	touch_lru_key(mut t.lru_order, conv_id)
	cap_val := if t.capacity > 0 { t.capacity } else { 256 }
	for t.lru_order.len > cap_val {
		evict_key := t.lru_order[0]
		t.lru_order.delete(0)
		t.entries.delete(evict_key)
	}
	return next_cpt
}

pub fn (mut t BoundedTokenCalibrationTracker) get_chars_per_token(conv_id string) f64 {
	t.mu.@lock()
	defer {
		t.mu.unlock()
	}
	def_cpt := if t.default_cpt >= 1.5 && t.default_cpt <= 6.0 { t.default_cpt } else { 3.5 }
	if e := t.entries[conv_id] {
		touch_lru_key(mut t.lru_order, conv_id)
		return e.chars_per_token
	}
	return def_cpt
}

pub fn (mut t BoundedTokenCalibrationTracker) estimate_tokens(conv_id string, text_chars int) int {
	if text_chars <= 0 {
		return 0
	}
	cpt := t.get_chars_per_token(conv_id)
	return int(math.ceil(f64(text_chars) / cpt))
}

pub fn (mut t BoundedTokenCalibrationTracker) len() int {
	t.mu.@lock()
	defer {
		t.mu.unlock()
	}
	return t.entries.len
}

pub fn (mut t BoundedTokenCalibrationTracker) contains(conv_id string) bool {
	t.mu.@lock()
	defer {
		t.mu.unlock()
	}
	return conv_id in t.entries
}

@[heap]
pub struct BoundedWatermarkTracker {
pub mut:
	mu         sync.Mutex
	capacity   int = 256
	watermarks map[string]int
	lru_order  []string
}

pub fn new_bounded_watermark_tracker(capacity int) BoundedWatermarkTracker {
	cap_val := if capacity > 0 { capacity } else { 256 }
	return BoundedWatermarkTracker{
		capacity:   cap_val
		watermarks: map[string]int{}
		lru_order:  []string{cap: cap_val}
	}
}

pub fn (mut t BoundedWatermarkTracker) get(conv_id string) int {
	t.mu.@lock()
	defer {
		t.mu.unlock()
	}
	if wm := t.watermarks[conv_id] {
		touch_lru_key(mut t.lru_order, conv_id)
		return wm
	}
	return 0
}

pub fn (mut t BoundedWatermarkTracker) advance(conv_id string, wm int) int {
	t.mu.@lock()
	defer {
		t.mu.unlock()
	}
	if conv_id.len == 0 {
		return 0
	}
	prev := t.watermarks[conv_id] or { 0 }
	next := if wm > prev { wm } else { prev }
	t.watermarks[conv_id] = next
	touch_lru_key(mut t.lru_order, conv_id)
	cap_val := if t.capacity > 0 { t.capacity } else { 256 }
	for t.lru_order.len > cap_val {
		evict_key := t.lru_order[0]
		t.lru_order.delete(0)
		t.watermarks.delete(evict_key)
	}
	return next
}

pub fn (mut t BoundedWatermarkTracker) len() int {
	t.mu.@lock()
	defer {
		t.mu.unlock()
	}
	return t.watermarks.len
}

pub fn (mut t BoundedWatermarkTracker) contains(conv_id string) bool {
	t.mu.@lock()
	defer {
		t.mu.unlock()
	}
	return conv_id in t.watermarks
}

// Emits monotonically increasing quantized message watermarks in [min_wm, max_eligible]
// aligned to `step` (default 8) for 210K long-horizon KV-preserving compaction.
pub fn quantized_message_watermarks(min_wm int, max_eligible int, step int) []int {
	eff_step := if step > 0 { step } else { 8 }
	if max_eligible <= 0 || max_eligible < min_wm {
		return []int{}
	}
	lo := if min_wm > 0 { min_wm } else { eff_step }
	mut start := ((lo + eff_step - 1) / eff_step) * eff_step
	if start < eff_step {
		start = eff_step
	}
	if start > max_eligible {
		return []int{}
	}
	mut out := []int{cap: (max_eligible - start) / eff_step + 1}
	for w := start; w <= max_eligible; w += eff_step {
		out << w
	}
	return out
}

pub type CompactionMessage210k = contracts.CompactionMessage210k

pub type Compaction210kConfig = contracts.Compaction210kConfig

pub type Compaction210kResult = contracts.Compaction210kResult

fn compact_inline_think_blocks(content string) (string, bool) {
	open_tag := '<think>'
	close_tag := '</think>'
	marker := '[reasoning compacted]'
	if !content.contains(open_tag) || !content.contains(close_tag) {
		return content, false
	}
	mut sb := strings.new_builder(content.len)
	mut pos := 0
	mut changed := false
	for pos < content.len {
		open_idx := content.index_after(open_tag, pos) or { -1 }
		if open_idx < 0 {
			sb.write_string(content[pos..])
			break
		}
		inner_start := open_idx + open_tag.len
		close_idx := content.index_after(close_tag, inner_start) or { -1 }
		if close_idx < 0 {
			sb.write_string(content[pos..])
			break
		}
		sb.write_string(content[pos..open_idx])
		inner := content[inner_start..close_idx]
		if inner.len > marker.len && inner != marker {
			sb.write_string(open_tag)
			sb.write_string(marker)
			sb.write_string(close_tag)
			changed = true
		} else {
			sb.write_string(content[open_idx..close_idx + close_tag.len])
		}
		pos = close_idx + close_tag.len
	}
	if !changed {
		return content, false
	}
	return sb.str(), true
}

fn truncate_oversized_tool_output(content string, max_chars int, head_chars int, tail_chars int) (string, bool) {
	lim := if max_chars > 0 { max_chars } else { 3000 }
	if content.len <= lim {
		return content, false
	}
	head := if head_chars > 0 && head_chars < lim { head_chars } else { 1000 }
	tail := if tail_chars > 0 && head + tail_chars < content.len { tail_chars } else { 800 }
	if head + tail >= content.len {
		return content, false
	}
	omitted := content.len - head - tail
	marker := '\n...[compacted ${omitted} chars]...\n'
	if head + tail + marker.len >= content.len {
		return content, false
	}
	return content[..head] + marker + content[content.len - tail..], true
}

fn estimate_msg_tokens(m CompactionMessage210k, cpt f64) int {
	if m.tokens > 0 {
		return m.tokens
	}
	total_chars := m.content.len + m.reasoning_content.len
	if total_chars == 0 {
		return 0
	}
	return int(math.ceil(f64(total_chars) / cpt))
}

fn apply_stale_compaction_up_to(msgs []CompactionMessage210k, wm int, first_user_idx int, cfg &Compaction210kConfig, cpt f64) ([]CompactionMessage210k, int, int, int, int) {
	mut out := msgs.clone()
	mut reasoning_cnt := 0
	mut tool_cnt := 0
	mut saved_chars := 0
	mut total_toks := 0
	marker := '[reasoning compacted]'
	limit := if wm < msgs.len { wm } else { msgs.len }
	for i := 0; i < msgs.len; i++ {
		mut m := out[i]
		// Strictly preserve msgs[0] (system) AND msgs[first_user_idx] (task prompt) byte-identical.
		if i < limit && i != 0 && i != first_user_idx && !m.pinned {
			mut new_content := m.content
			mut new_reasoning := m.reasoning_content
			mut modified := false
			role_low := m.role.trim_space().to_lower()
			if role_low == 'assistant' {
				if new_reasoning.len > marker.len && new_reasoning != marker {
					saved_chars += new_reasoning.len - marker.len
					new_reasoning = marker
					reasoning_cnt++
					modified = true
				}
				comp_c, did_think := compact_inline_think_blocks(new_content)
				if did_think {
					saved_chars += new_content.len - comp_c.len
					new_content = comp_c
					reasoning_cnt++
					modified = true
				}
			} else if role_low == 'tool' || role_low == 'tool_result' {
				trunc_c, did_trunc := truncate_oversized_tool_output(new_content, cfg.tool_output_max_chars,
					cfg.tool_output_head_chars, cfg.tool_output_tail_chars)
				if did_trunc {
					saved_chars += new_content.len - trunc_c.len
					new_content = trunc_c
					tool_cnt++
					modified = true
				}
			}
			if modified {
				old_chars := m.content.len + m.reasoning_content.len
				new_chars := new_content.len + new_reasoning.len
				new_toks := if m.tokens > 0 && old_chars > 0 {
					saved_toks := int(f64(old_chars - new_chars) / cpt)
					rem := m.tokens - saved_toks
					if rem > 1 { rem } else { 1 }
				} else {
					int(math.ceil(f64(new_chars) / cpt))
				}
				out[i] = CompactionMessage210k{
					role:              m.role
					content:           new_content
					reasoning_content: new_reasoning
					tool_calls:        m.tool_calls
					tokens:            new_toks
					pinned:            m.pinned
				}
				total_toks += new_toks
				continue
			}
		}
		total_toks += estimate_msg_tokens(m, cpt)
	}
	return out, reasoning_cnt, tool_cnt, saved_chars, total_toks
}

pub fn compact_stale_reasoning_210k(msgs []CompactionMessage210k, cfg Compaction210kConfig) Compaction210kResult {
	cpt := clamp_cpt(if cfg.chars_per_token > 0.0 { cfg.chars_per_token } else { 3.5 })
	mut first_user_idx := -1
	mut est_before := 0
	for i, m in msgs {
		if first_user_idx < 0 && m.role.trim_space().to_lower() == 'user' {
			first_user_idx = i
		}
		est_before += estimate_msg_tokens(m, cpt)
	}
	if msgs.len == 0 {
		return Compaction210kResult{
			compacted:               false
			first_user_idx:          -1
			kv_prefix_retention_pct: 100.0
			messages:                []CompactionMessage210k{}
			reason:                  'empty_messages'
		}
	}
	if cfg.trigger_tokens > 0 && est_before < cfg.trigger_tokens {
		return Compaction210kResult{
			compacted:               false
			applied_watermark:       cfg.prior_watermark
			first_user_idx:          first_user_idx
			preserved_prefix_msgs:   msgs.len
			estimated_tokens_before: est_before
			estimated_tokens_after:  est_before
			kv_prefix_retention_pct: 100.0
			messages:                msgs.clone()
			reason:                  'below_210k_trigger'
		}
	}
	keep_recent := if cfg.keep_recent_msgs > 0 { cfg.keep_recent_msgs } else { 4 }
	max_eligible := msgs.len - keep_recent
	step := if cfg.watermark_step_msgs > 0 { cfg.watermark_step_msgs } else { 8 }
	min_wm := if cfg.prior_watermark > step { cfg.prior_watermark } else { step }
	wms := quantized_message_watermarks(min_wm, max_eligible, step)
	if wms.len == 0 {
		return Compaction210kResult{
			compacted:               false
			applied_watermark:       cfg.prior_watermark
			first_user_idx:          first_user_idx
			preserved_prefix_msgs:   msgs.len
			estimated_tokens_before: est_before
			estimated_tokens_after:  est_before
			kv_prefix_retention_pct: 100.0
			messages:                msgs.clone()
			reason:                  'no_quantized_watermark_eligible'
		}
	}

	mut chosen_wm := wms[wms.len - 1]
	mut best_msgs := msgs.clone()
	mut best_r_cnt := 0
	mut best_t_cnt := 0
	mut best_saved := 0
	mut best_after := est_before
	for wm in wms {
		cand_msgs, r_cnt, t_cnt, saved, after_toks := apply_stale_compaction_up_to(msgs, wm,
			first_user_idx, &cfg, cpt)
		chosen_wm = wm
		best_msgs = unsafe { cand_msgs }
		best_r_cnt = r_cnt
		best_t_cnt = t_cnt
		best_saved = saved
		best_after = after_toks
		if cfg.target_tokens > 0 && after_toks <= cfg.target_tokens {
			break
		}
	}
	did_compact := best_saved > 0
	mut preserved_prefix := 0
	mut prefix_toks := 0
	for i := 0; i < msgs.len; i++ {
		if best_msgs[i].content == msgs[i].content
			&& best_msgs[i].reasoning_content == msgs[i].reasoning_content {
			preserved_prefix++
			prefix_toks += estimate_msg_tokens(msgs[i], cpt)
		} else {
			break
		}
	}
	// Compute KV prefix retention percentage relative to the anchor prefix (msgs[0..=first_user_idx])
	// and overall untouched leading tokens.
	anchor_end := if first_user_idx >= 0 { first_user_idx + 1 } else { 1 }
	mut anchor_toks := 0
	mut anchor_preserved := 0
	for i := 0; i < anchor_end && i < msgs.len; i++ {
		t := estimate_msg_tokens(msgs[i], cpt)
		anchor_toks += t
		if best_msgs[i].content == msgs[i].content
			&& best_msgs[i].reasoning_content == msgs[i].reasoning_content {
			anchor_preserved += t
		}
	}
	ret_pct := if anchor_toks > 0 {
		(f64(anchor_preserved) / f64(anchor_toks)) * 100.0
	} else if est_before > 0 {
		(f64(prefix_toks) / f64(est_before)) * 100.0
	} else {
		100.0
	}
	return Compaction210kResult{
		compacted:               did_compact
		applied_watermark:       if did_compact { chosen_wm } else { cfg.prior_watermark }
		first_user_idx:          first_user_idx
		preserved_prefix_msgs:   preserved_prefix
		compacted_reasoning_cnt: best_r_cnt
		truncated_tool_cnt:      best_t_cnt
		saved_chars:             best_saved
		estimated_tokens_before: est_before
		estimated_tokens_after:  best_after
		kv_prefix_retention_pct: ret_pct
		messages:                best_msgs
		reason:                  if did_compact {
			'stale_reasoning_210k_compacted'
		} else {
			'no_stale_reasoning_or_oversized_tools'
		}
	}
}

fn strip_think_blocks_for_hollow(content string) string {
	open_tag := '<think>'
	close_tag := '</think>'
	mut sb := strings.new_builder(content.len)
	mut pos := 0
	for pos < content.len {
		open_idx := content.index_after(open_tag, pos) or { -1 }
		if open_idx < 0 {
			sb.write_string(content[pos..])
			break
		}
		sb.write_string(content[pos..open_idx])
		close_idx := content.index_after(close_tag, open_idx + open_tag.len) or { -1 }
		if close_idx < 0 {
			// Unclosed <think> block hides the remainder from visible output.
			break
		}
		pos = close_idx + close_tag.len
	}
	return sb.str()
}

pub fn is_hollow_completion(content string, reasoning string, tool_calls int) (bool, string) {
	if tool_calls > 0 {
		return false, ''
	}
	visible := strip_think_blocks_for_hollow(content).trim_space()
	if visible.len == 0 {
		if reasoning.trim_space().len > 0 || content.contains('<think>') {
			return true, 'reasoning_only_no_visible_answer'
		}
		return true, 'empty_completion'
	}
	mut has_alnum := false
	for b in visible {
		if (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`) || b >= 0x80 {
			has_alnum = true
			break
		}
	}
	if !has_alnum {
		return true, 'non_alphanumeric_stub'
	}
	return false, ''
}

pub type DeepConfStats = contracts.DeepConfStats

pub fn extract_deepconf_stats(token_logprobs []f32, think_end_idx int, window int) DeepConfStats {
	eff_win := if window > 0 { window } else { 16 }
	end_idx := if think_end_idx >= 0 && think_end_idx <= token_logprobs.len {
		think_end_idx
	} else {
		token_logprobs.len
	}
	if end_idx == 0 {
		return DeepConfStats{
			window_size: eff_win
		}
	}
	mut prefix := []f64{len: end_idx + 1}
	for i := 0; i < end_idx; i++ {
		mut lp := f64(token_logprobs[i])
		if lp > 0.0 {
			lp = 0.0
		}
		prefix[i + 1] = prefix[i] + lp
	}
	mean_lp := prefix[end_idx] / f64(end_idx)
	win := if eff_win < end_idx { eff_win } else { end_idx }
	win_count := end_idx - win + 1
	mut win_means := []f64{cap: win_count}
	for start := 0; start < win_count; start++ {
		w_sum := prefix[start + win] - prefix[start]
		win_means << w_sum / f64(win)
	}
	win_means.sort()
	mut bot_k := int(math.ceil(f64(win_means.len) * 0.10))
	if bot_k < 1 {
		bot_k = 1
	}
	if bot_k > win_means.len {
		bot_k = win_means.len
	}
	mut bot_sum := 0.0
	for i := 0; i < bot_k; i++ {
		bot_sum += win_means[i]
	}
	bot_lp := bot_sum / f64(bot_k)
	return DeepConfStats{
		pre_think_count:     end_idx
		pre_think_mean_lp:   mean_lp
		pre_think_mean_conf: math.exp(mean_lp)
		bottom10_window_lp:  bot_lp
		bottom10_conf:       math.exp(bot_lp)
		window_size:         win
		window_count:        win_count
	}
}

// Counts unclosed <tool_call> tags outside triple-backtick fenced code blocks.
// Returns (unclosed_count, total_open_count_outside_code).
pub fn count_unclosed_tool_calls_outside_code(text string) (int, int) {
	open_tag := '<tool_call>'
	close_tag := '</tool_call>'
	fence := '```'
	mut in_fence := false
	mut depth := 0
	mut total_open := 0
	mut i := 0
	for i < text.len {
		if i + fence.len <= text.len && text[i..i + fence.len] == fence {
			in_fence = !in_fence
			i += fence.len
			// Skip optional language identifier on the opening fence line.
			if in_fence {
				for i < text.len && text[i] != `\n` {
					i++
				}
			}
			continue
		}
		if !in_fence {
			if i + open_tag.len <= text.len && text[i..i + open_tag.len] == open_tag {
				depth++
				total_open++
				i += open_tag.len
				continue
			}
			if i + close_tag.len <= text.len && text[i..i + close_tag.len] == close_tag {
				if depth > 0 {
					depth--
				}
				i += close_tag.len
				continue
			}
		}
		i++
	}
	return depth, total_open
}

pub struct ThinkTombstoneSummary {
pub:
	live_erased_tokens    i64
	spilled_erased_tokens i64
	spilled_spans_moved   int
	closed_spans          int
	unclosed_depth        int
	surviving_tokens      int
}

// compact_think_spans_with_tombstones applies </think> erasure tombstones across
// live and spilled spans when enabled and returns hole-free Survival-Time RoPE
// positions for every surviving token (identity map when disabled).
pub fn compact_think_spans_with_tombstones(token_ids []u32, think_start_id u32, think_end_id u32, spill_cutoff_pos int, enabled bool) !(ThinkTombstoneSummary, []int) {
	if !enabled {
		mut id_pos := []int{len: token_ids.len}
		for i := 0; i < token_ids.len; i++ {
			id_pos[i] = i
		}
		return ThinkTombstoneSummary{
			surviving_tokens: token_ids.len
		}, id_pos
	}
	if think_start_id == think_end_id {
		return error('compact_think_spans_with_tombstones: think_start_id and think_end_id must differ')
	}
	mut ledger := new_think_tombstone_ledger()
	mut closed_spans := 0
	for i, tok in token_ids {
		if tok == think_start_id {
			ledger.mark_think_open(i)!
		} else if tok == think_end_id {
			closed := ledger.mark_think_close(i + 1, .live)!
			if closed {
				closed_spans++
			}
		}
	}
	moved := if spill_cutoff_pos > 0 { ledger.spill_live_tombstones(spill_cutoff_pos) } else { 0 }
	mut rope_pos := []int{cap: token_ids.len}
	for i := 0; i < token_ids.len; i++ {
		if ledger.is_tombstoned(i) {
			continue
		}
		rope_pos << ledger.survival_rope_position(i)!
	}
	return ThinkTombstoneSummary{
		live_erased_tokens:    ledger.live_erased_tokens
		spilled_erased_tokens: ledger.spilled_erased_tokens
		spilled_spans_moved:   moved
		closed_spans:          closed_spans
		unclosed_depth:        ledger.open_depth
		surviving_tokens:      rope_pos.len
	}, rope_pos
}
