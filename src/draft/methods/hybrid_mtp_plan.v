module methods

import math

// Hybrid drafter KV head packing and adaptive Native MTP control:
// - Virtual head-packed HybridDrafterKvPlan (packs drafter KV heads onto
//   existing target full-attention layers without duplicating physical pages).
// - Adaptive-tau top-8 peak_prob Native MTP controller (tau=0.65, max_steps=6)
//   + stochastic suffix graft guard.

pub const mtp_default_tau = f64(0.65)
pub const mtp_default_max_steps = 6
pub const mtp_d1_t1_min_conf = f64(0.45)
pub const mtp_top_k_window = 8
pub const suffix_graft_min_count = 2
pub const suffix_graft_min_match_len = 8

// ============================================================================
// Virtual Head-Packed HybridDrafterKvPlan
// ============================================================================

pub struct DrafterHeadSegment {
pub:
	virtual_cache_idx int
	target_layer_idx  int
	draft_head_start  int
	draft_head_count  int
	slot_offset_heads int
}

pub struct HybridDrafterKvPlan {
pub:
	target_attn_layers         []int
	target_kv_heads            int
	target_head_size           int
	draft_kv_heads             int
	draft_head_dim             int
	heads_per_cache            int
	segments                   []DrafterHeadSegment
	duplicated_physical_pages  u64
	naive_padded_bytes_per_tok u64
	packed_bytes_per_tok       u64
}

// build_hybrid_drafter_kv_plan maps draft_kv_heads sequentially across the target's
// full-attention layers in contiguous head-run segments, fitting
// heads_per_cache = (target_kv_heads * target_head_size) / draft_head_dim
// into each virtual cache without duplicating physical pages or padding GDN blocks.
pub fn build_hybrid_drafter_kv_plan(target_attn_layers []int, target_kv_heads int, target_head_size int, draft_kv_heads int, draft_head_dim int, elem_bytes int) !HybridDrafterKvPlan {
	if target_attn_layers.len == 0 {
		return error('target_attn_layers must be non-empty')
	}
	if target_kv_heads <= 0 || target_head_size <= 0 {
		return error('target_kv_heads and target_head_size must be positive')
	}
	if draft_kv_heads <= 0 || draft_head_dim <= 0 {
		return error('draft_kv_heads and draft_head_dim must be positive')
	}
	if elem_bytes <= 0 {
		return error('elem_bytes must be positive')
	}
	target_row_elems := target_kv_heads * target_head_size
	heads_per_cache := target_row_elems / draft_head_dim
	if heads_per_cache <= 0 {
		return error('draft_head_dim=${draft_head_dim} exceeds target KV row width=${target_row_elems}')
	}
	total_virtual_capacity := heads_per_cache * target_attn_layers.len
	if total_virtual_capacity < draft_kv_heads {
		return error('insufficient virtual head capacity: ${total_virtual_capacity} < draft_kv_heads=${draft_kv_heads}')
	}
	mut segments := []DrafterHeadSegment{}
	mut assigned := 0
	for cache_idx, layer_idx in target_attn_layers {
		if assigned >= draft_kv_heads {
			break
		}
		rem := draft_kv_heads - assigned
		take := if rem < heads_per_cache { rem } else { heads_per_cache }
		segments << DrafterHeadSegment{
			virtual_cache_idx: cache_idx
			target_layer_idx:  layer_idx
			draft_head_start:  assigned
			draft_head_count:  take
			slot_offset_heads: 0
		}
		assigned += take
	}
	// Compare naive uniform-page padding (padding every target layer up to max(target, draft)
	// row size) against virtual head-packing (storing K+V in exact virtual slots).
	draft_row_elems := draft_kv_heads * draft_head_dim
	naive_layer_elems := if draft_row_elems > target_row_elems {
		draft_row_elems
	} else {
		target_row_elems
	}
	naive_padded_bytes := u64(2) * u64(target_attn_layers.len) * u64(naive_layer_elems) * u64(elem_bytes)
	packed_bytes := u64(2) * u64(draft_row_elems) * u64(elem_bytes)
	return HybridDrafterKvPlan{
		target_attn_layers:         target_attn_layers.clone()
		target_kv_heads:            target_kv_heads
		target_head_size:           target_head_size
		draft_kv_heads:             draft_kv_heads
		draft_head_dim:             draft_head_dim
		heads_per_cache:            heads_per_cache
		segments:                   segments
		duplicated_physical_pages:  0
		naive_padded_bytes_per_tok: naive_padded_bytes
		packed_bytes_per_tok:       packed_bytes
	}
}

pub fn (p &HybridDrafterKvPlan) locate_draft_head(draft_head_idx int) !(int, int) {
	if draft_head_idx < 0 || draft_head_idx >= p.draft_kv_heads {
		return error('draft_head_idx=${draft_head_idx} out of range [0..${p.draft_kv_heads - 1}]')
	}
	for seg in p.segments {
		if draft_head_idx >= seg.draft_head_start
			&& draft_head_idx < seg.draft_head_start + seg.draft_head_count {
			return seg.target_layer_idx, seg.slot_offset_heads + (draft_head_idx - seg.draft_head_start)
		}
	}
	return error('draft_head_idx=${draft_head_idx} not mapped in any virtual segment')
}

pub fn validate_hybrid_drafter_kv_plan(p &HybridDrafterKvPlan) ! {
	if p.duplicated_physical_pages != 0 {
		return error('hybrid drafter KV plan duplicated ${p.duplicated_physical_pages} physical pages')
	}
	if p.heads_per_cache <= 0 || p.draft_kv_heads <= 0 {
		return error('invalid heads_per_cache=${p.heads_per_cache} or draft_kv_heads=${p.draft_kv_heads}')
	}
	mut covered := []bool{len: p.draft_kv_heads, init: false}
	mut expected_start := 0
	for seg in p.segments {
		if seg.draft_head_count <= 0 || seg.draft_head_count > p.heads_per_cache {
			return error('segment draft_head_count=${seg.draft_head_count} exceeds heads_per_cache=${p.heads_per_cache}')
		}
		if seg.draft_head_start != expected_start {
			return error('non-contiguous segment start=${seg.draft_head_start}, expected=${expected_start}')
		}
		if seg.virtual_cache_idx < 0 || seg.virtual_cache_idx >= p.target_attn_layers.len {
			return error('virtual_cache_idx=${seg.virtual_cache_idx} out of bounds')
		}
		if p.target_attn_layers[seg.virtual_cache_idx] != seg.target_layer_idx {
			return error('segment target_layer_idx=${seg.target_layer_idx} mismatches target_attn_layers')
		}
		for h := seg.draft_head_start; h < seg.draft_head_start + seg.draft_head_count; h++ {
			if h < 0 || h >= p.draft_kv_heads {
				return error('segment head=${h} out of draft_kv_heads=${p.draft_kv_heads}')
			}
			if covered[h] {
				return error('duplicate coverage of draft head=${h}')
			}
			covered[h] = true
		}
		expected_start += seg.draft_head_count
	}
	for h, ok in covered {
		if !ok {
			return error('uncovered draft head=${h}')
		}
	}
}

// ============================================================================
// Adaptive-Tau Top-8 peak_prob Native MTP + Stochastic Suffix Graft Guard
// ============================================================================

// compute_top8_peak_prob extracts the top-8 logits (z_0 >= z_1 >= ... >= z_{k-1})
// and returns 1 / (1 + sum_{i=1..k-1} exp(z_i - z_0)) without full-vocab softmax.
pub fn compute_top8_peak_prob(logits []f64) !f64 {
	if logits.len == 0 {
		return error('logits must be non-empty')
	}
	k := if logits.len < mtp_top_k_window { logits.len } else { mtp_top_k_window }
	mut top := []f64{len: k, init: -math.max_f64}
	for val in logits {
		if math.is_nan(val) || math.is_inf(val, 0) {
			return error('non-finite logit encountered')
		}
		if val > top[k - 1] {
			mut pos := k - 1
			for pos > 0 && val > top[pos - 1] {
				top[pos] = top[pos - 1]
				pos--
			}
			top[pos] = val
		}
	}
	z0 := top[0]
	mut sum_exp := f64(0.0)
	for i := 1; i < k; i++ {
		sum_exp += math.exp(top[i] - z0)
	}
	return 1.0 / (1.0 + sum_exp)
}

pub struct AdaptiveMtpController {
pub:
	tau            f64
	max_steps      int
	d1_t1_min_conf f64
pub mut:
	steps_taken    int
	stopped        bool
	last_peak_prob f64
}

pub struct MtpStepDecision {
pub:
	continue_draft bool
	peak_prob      f64
	step_idx       int
	reason         string
}

pub fn new_adaptive_mtp_controller(tau f64, max_steps int, d1_t1_min_conf f64) !AdaptiveMtpController {
	if tau <= 0.0 || tau > 1.0 {
		return error('tau must be in (0, 1], got ${tau}')
	}
	if max_steps <= 0 {
		return error('max_steps must be positive, got ${max_steps}')
	}
	if d1_t1_min_conf < 0.0 || d1_t1_min_conf > 1.0 {
		return error('d1_t1_min_conf must be in [0, 1], got ${d1_t1_min_conf}')
	}
	return AdaptiveMtpController{
		tau:            tau
		max_steps:      max_steps
		d1_t1_min_conf: d1_t1_min_conf
	}
}

pub fn (mut c AdaptiveMtpController) evaluate_step(logits []f64, is_stochastic bool) !MtpStepDecision {
	if c.stopped || c.steps_taken >= c.max_steps {
		c.stopped = true
		return MtpStepDecision{
			continue_draft: false
			peak_prob:      c.last_peak_prob
			step_idx:       c.steps_taken
			reason:         'max_steps_reached'
		}
	}
	peak := compute_top8_peak_prob(logits)!
	c.last_peak_prob = peak
	cur_step := c.steps_taken
	if is_stochastic && cur_step == 0 && peak < c.d1_t1_min_conf {
		c.stopped = true
		return MtpStepDecision{
			continue_draft: false
			peak_prob:      peak
			step_idx:       cur_step
			reason:         'below_d1_t1_min_conf'
		}
	}
	if peak < c.tau {
		c.stopped = true
		return MtpStepDecision{
			continue_draft: false
			peak_prob:      peak
			step_idx:       cur_step
			reason:         'below_tau'
		}
	}
	c.steps_taken++
	reached_cap := c.steps_taken >= c.max_steps
	if reached_cap {
		c.stopped = true
	}
	return MtpStepDecision{
		continue_draft: !reached_cap
		peak_prob:      peak
		step_idx:       cur_step
		reason:         if reached_cap { 'accepted_final_step' } else { 'continue_draft' }
	}
}

pub fn (mut c AdaptiveMtpController) reset() {
	c.steps_taken = 0
	c.stopped = false
	c.last_peak_prob = 0.0
}

pub struct SuffixGraftVerdict {
pub:
	allow_graft bool
	reason      string
}

// evaluate_stochastic_suffix_graft prevents grafting unverified suffix tokens
// when temp > 0 without a distribution check AND strong suffix match
// (count >= 2 && match_len >= 8).
pub fn evaluate_stochastic_suffix_graft(temp f64, match_count int, match_len int, dist_verified bool) SuffixGraftVerdict {
	if match_count <= 0 || match_len <= 0 {
		return SuffixGraftVerdict{
			allow_graft: false
			reason:      'empty_suffix_match'
		}
	}
	if temp > 0.0 {
		if !dist_verified {
			return SuffixGraftVerdict{
				allow_graft: false
				reason:      'stochastic_unverified_distribution'
			}
		}
		if match_count < suffix_graft_min_count || match_len < suffix_graft_min_match_len {
			return SuffixGraftVerdict{
				allow_graft: false
				reason:      'stochastic_weak_suffix_match'
			}
		}
		return SuffixGraftVerdict{
			allow_graft: true
			reason:      'stochastic_strong_verified_graft'
		}
	}
	return SuffixGraftVerdict{
		allow_graft: true
		reason:      'greedy_graft_allowed'
	}
}
