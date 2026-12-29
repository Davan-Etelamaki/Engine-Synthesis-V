module codecs

import math

// Portfolio prefix eviction, request-shape gating, quadratic prefill-vs-H2D
// cost model, exponential-ladder message-boundary tap planning, layerwise KV
// precision policy, measured host spill threshold, and hybrid full-attention
// pool budgeting.

const kv_fnv1a_offset = u64(14695981039346656037)
const kv_fnv1a_prime = u64(1099511628211)

@[inline]
fn kv_fnv1a_mix_u32(h u64, v u32) u64 {
	mut acc := h
	acc = (acc ^ u64(v & 0xff)) * kv_fnv1a_prime
	acc = (acc ^ u64((v >> 8) & 0xff)) * kv_fnv1a_prime
	acc = (acc ^ u64((v >> 16) & 0xff)) * kv_fnv1a_prime
	acc = (acc ^ u64((v >> 24) & 0xff)) * kv_fnv1a_prime
	return acc
}

// compute_request_shape_hash hashes the system prompt and tool schema token
// spans with 64-bit FNV-1a and explicit domain separation so short auxiliary
// requests (e.g., title generation or summarization) can be distinguished from
// primary multi-turn conversation shapes. Returns 0 when both spans are empty.
pub fn compute_request_shape_hash(system_tokens []u32, tool_schema_tokens []u32) u64 {
	if system_tokens.len == 0 && tool_schema_tokens.len == 0 {
		return 0
	}
	mut h := kv_fnv1a_offset
	h = kv_fnv1a_mix_u32(h, u32(0x53595331)) // 'SYS1' domain tag
	h = kv_fnv1a_mix_u32(h, u32(system_tokens.len))
	for tok in system_tokens {
		h = kv_fnv1a_mix_u32(h, tok)
	}
	h = kv_fnv1a_mix_u32(h, u32(0x544f4f4c)) // 'TOOL' domain tag
	h = kv_fnv1a_mix_u32(h, u32(tool_schema_tokens.len))
	for tok in tool_schema_tokens {
		h = kv_fnv1a_mix_u32(h, tok)
	}
	return if h == 0 { u64(1) } else { h }
}

// should_gate_auxiliary_eviction returns true when a short auxiliary request
// would otherwise evict a primary multi-turn conversation snapshot.
pub fn should_gate_auxiliary_eviction(incoming_shape_hash u64, incoming_prompt_tokens int, victim_shape_hash u64, victim_turn_count int, aux_max_tokens int) bool {
	if victim_shape_hash == 0 || victim_turn_count < 2 {
		return false
	}
	if incoming_shape_hash == victim_shape_hash {
		return false
	}
	cap_toks := if aux_max_tokens > 0 { aux_max_tokens } else { 256 }
	return incoming_shape_hash == 0 || incoming_prompt_tokens <= cap_toks
}

// PrefillCostModel compares quadratic prefill recomputation cost
//   chunks * chunk_overhead_us + tokens * token_linear_us + pairs * pair_quad_us
// against host-to-device restore cost
//   h2d_batch_overhead_us + bytes / h2d_bw_bytes_per_us.
pub struct PrefillCostModel {
pub:
	chunk_overhead_us     f64 = 120.0
	token_linear_us       f64 = 18.0
	pair_quad_us          f64 = 0.004
	chunk_size            int = 512
	h2d_batch_overhead_us f64 = 65.0
	h2d_bw_bytes_per_us   f64 = 24000.0
}

pub fn (m &PrefillCostModel) prefill_cost_us(prefix_tokens int, total_tokens int) f64 {
	if prefix_tokens <= 0 {
		return 0.0
	}
	cs := if m.chunk_size > 0 { m.chunk_size } else { 512 }
	chunks := f64((prefix_tokens + cs - 1) / cs)
	toks := f64(prefix_tokens)
	eff_total := if total_tokens > prefix_tokens { f64(total_tokens) } else { toks }
	// Causal attention pairs across prefix tokens within sequence context.
	pairs := 0.5 * toks * (toks + 1.0) + toks * (eff_total - toks) * 0.25
	cost := chunks * m.chunk_overhead_us + toks * m.token_linear_us + pairs * m.pair_quad_us
	if math.is_nan(cost) || math.is_inf(cost, 0) || cost < 0.0 {
		return 0.0
	}
	return cost
}

pub fn (m &PrefillCostModel) h2d_restore_cost_us(bytes u64) f64 {
	if bytes == 0 {
		return 0.0
	}
	bw := if m.h2d_bw_bytes_per_us > 1e-9 { m.h2d_bw_bytes_per_us } else { 24000.0 }
	cost := m.h2d_batch_overhead_us + f64(bytes) / bw
	if math.is_nan(cost) || math.is_inf(cost, 0) || cost < 0.0 {
		return 0.0
	}
	return cost
}

pub fn (m &PrefillCostModel) net_restore_savings_us(prefix_tokens int, kv_bytes u64) f64 {
	return m.prefill_cost_us(prefix_tokens, prefix_tokens) - m.h2d_restore_cost_us(kv_bytes)
}

@[inline]
pub fn popcount_u64(x u64) int {
	mut v := x
	mut c := 0
	for v != 0 {
		v &= v - 1
		c++
	}
	return c
}

pub struct PortfolioEntry {
pub mut:
	id            int
	prefix_tokens int
	kv_bytes      u64
	shape_hash    u64
	turn_count    int
	demand_mask   u64
	pinned        bool
	last_access   u64
}

// KvPortfolioEvaluator ranks cached prefix entries using a rolling 64-request
// demand bitmask combined with quadratic prefill-vs-H2D net restore savings.
pub struct KvPortfolioEvaluator {
pub mut:
	cost_model    PrefillCostModel
	entries       []PortfolioEntry
	next_req_slot u32
	tick          u64
}

pub fn new_kv_portfolio_evaluator(model PrefillCostModel) KvPortfolioEvaluator {
	return KvPortfolioEvaluator{
		cost_model: model
		entries:    []PortfolioEntry{}
	}
}

// record_request_demand allocates the next slot bit in the 64-request rolling
// window, clears stale demand for that slot across all entries, and sets it on
// every entry matched by the current request.
pub fn (mut e KvPortfolioEvaluator) record_request_demand(matched_entry_ids []int) u64 {
	bit := u64(1) << (e.next_req_slot & 63)
	e.next_req_slot++
	e.tick++
	mut matched := map[int]bool{}
	for id in matched_entry_ids {
		matched[id] = true
	}
	for i := 0; i < e.entries.len; i++ {
		e.entries[i].demand_mask &= ~bit
		if matched[e.entries[i].id] {
			e.entries[i].demand_mask |= bit
			e.entries[i].last_access = e.tick
		}
	}
	return bit
}

pub fn (e &KvPortfolioEvaluator) entry_value_per_byte(entry &PortfolioEntry) f64 {
	if entry.kv_bytes == 0 {
		return 0.0
	}
	demand := popcount_u64(entry.demand_mask)
	if demand <= 0 {
		return 0.0
	}
	savings := e.cost_model.net_restore_savings_us(entry.prefix_tokens, entry.kv_bytes)
	if savings <= 0.0 {
		return 0.0
	}
	return (f64(demand) * savings) / f64(entry.kv_bytes)
}

// select_eviction_victim chooses the lowest value-per-byte unpinned entry.
// Pass 0 protects primary multi-turn snapshots from short auxiliary requests;
// pass 1 falls back if all unpinned entries were protected.
pub fn (e &KvPortfolioEvaluator) select_eviction_victim(incoming_shape_hash u64, incoming_prompt_tokens int) int {
	for pass := 0; pass < 2; pass++ {
		mut best_id := -1
		mut best_vpb := f64(1e300)
		mut best_tick := u64(0xffffffffffffffff)
		for entry in e.entries {
			if entry.pinned {
				continue
			}
			if pass == 0
				&& should_gate_auxiliary_eviction(incoming_shape_hash, incoming_prompt_tokens, entry.shape_hash, entry.turn_count, 256) {
				continue
			}
			vpb := e.entry_value_per_byte(&entry)
			if vpb < best_vpb || (vpb == best_vpb && entry.last_access < best_tick)
				|| (vpb == best_vpb && entry.last_access == best_tick && entry.id < best_id) {
				best_vpb = vpb
				best_tick = entry.last_access
				best_id = entry.id
			}
		}
		if best_id >= 0 {
			return best_id
		}
	}
	return -1
}

// is_left_covered implements asymmetric left-coverage deduplication:
// a tap at other covers pos iff other <= pos && pos - other < min_sep.
// Taps to the right of pos (other > pos) never cover pos.
pub fn is_left_covered(selected []int, pos int, min_sep int) bool {
	sep := if min_sep > 0 { min_sep } else { 1 }
	for other in selected {
		if other <= pos && pos - other < sep {
			return true
		}
	}
	return false
}

// plan_message_boundary_taps selects prefix-cache tap points on an exponential
// spacing ladder with asymmetric left-coverage deduplication.
pub fn plan_message_boundary_taps(msg_boundaries []int, base_sep int, max_taps int) []int {
	if msg_boundaries.len == 0 {
		return []int{}
	}
	base := if base_sep > 0 { base_sep } else { 64 }
	mut sorted := []int{cap: msg_boundaries.len}
	for b in msg_boundaries {
		if b > 0 {
			sorted << b
		}
	}
	if sorted.len == 0 {
		return []int{}
	}
	sorted.sort()
	mut selected := []int{}
	for pos in sorted {
		// Exponential ladder step: doubles separation as prefix length grows.
		mut min_sep := base
		for min_sep * 4 <= pos {
			min_sep *= 2
		}
		if is_left_covered(selected, pos, min_sep) {
			continue
		}
		selected << pos
	}
	if max_taps > 0 && selected.len > max_taps {
		// Retain the newest max_taps ladder anchors.
		return selected[selected.len - max_taps..].clone()
	}
	return selected
}

// select_layerwise_kv_precision assigns Anchor-FP16 to first/last and critical
// retrieval layers, and Mid-Q8 (k8v8) or aggressive Mid-Q4 (k4v4) to interior
// non-critical layers.
pub fn select_layerwise_kv_precision(layer_idx int, num_layers int, is_critical bool, aggressive_mid_q4 bool) KvCodec {
	if num_layers <= 2 || layer_idx <= 0 || layer_idx >= num_layers - 1 || is_critical {
		return .fp16
	}
	if aggressive_mid_q4 {
		return .k4v4
	}
	return .k8v8
}

// host_spill_threshold computes the measured host RAM->SSD spill ratio threshold:
//   1.0 + (1.0 - ssd_bw / ram_bw) / 3.0
// Clamps bandwidth ratio into [0, 1] for numerical safety.
pub fn host_spill_threshold(ssd_bw_gbps f64, ram_bw_gbps f64) f64 {
	if math.is_nan(ssd_bw_gbps) || math.is_nan(ram_bw_gbps) || math.is_inf(ssd_bw_gbps, 0)
		|| math.is_inf(ram_bw_gbps, 0) || ram_bw_gbps <= 0.0 {
		return 1.0 + 1.0 / 3.0
	}
	mut ratio := ssd_bw_gbps / ram_bw_gbps
	if ratio < 0.0 {
		ratio = 0.0
	} else if ratio > 1.0 {
		ratio = 1.0
	}
	return 1.0 + (1.0 - ratio) / 3.0
}

// pad_head_dim_pow2 rounds head_dim up to the next power of two for aligned
// per-token KV slot layouts across mixed head_dim layers.
pub fn pad_head_dim_pow2(head_dim int) int {
	if head_dim <= 0 {
		return 0
	}
	mut p := 1
	for p < head_dim && p < (1 << 29) {
		p <<= 1
	}
	return p
}

pub struct HybridKvPoolBudget {
pub:
	full_attn_layers     int
	recurrent_layers     int
	padded_head_dim      int
	bytes_per_token      u64
	max_tokens_in_budget u64
}

// compute_hybrid_kv_pool_budget budgets paged KV pool capacity strictly for
// full-attention layers (recurrent/linear layers consume 0 paged KV slots) with
// pow2 per-token slot padding for mixed head_dim architectures.
pub fn compute_hybrid_kv_pool_budget(layer_is_full_attn []bool, num_kv_heads int, layer_head_dims []int, codec KvCodec, pool_bytes u64) HybridKvPoolBudget {
	heads := if num_kv_heads > 0 { num_kv_heads } else { 1 }
	mut full_n := 0
	mut rec_n := 0
	mut max_padded := 0
	mut total_elems_per_tok := f64(0.0)
	for i, is_full in layer_is_full_attn {
		if !is_full {
			rec_n++
			continue
		}
		full_n++
		raw_dim := if i < layer_head_dims.len && layer_head_dims[i] > 0 {
			layer_head_dims[i]
		} else {
			128
		}
		padded := pad_head_dim_pow2(raw_dim)
		if padded > max_padded {
			max_padded = padded
		}
		total_elems_per_tok += f64(heads) * f64(padded)
	}
	bpt_f := math.ceil(total_elems_per_tok * kv_codec_bytes_per_pair(codec))
	bpt := if bpt_f > 0.0 && !math.is_nan(bpt_f) && !math.is_inf(bpt_f, 0) {
		u64(bpt_f)
	} else {
		u64(0)
	}
	max_toks := if bpt > 0 { pool_bytes / bpt } else { u64(0) }
	return HybridKvPoolBudget{
		full_attn_layers:     full_n
		recurrent_layers:     rec_n
		padded_head_dim:      max_padded
		bytes_per_token:      bpt
		max_tokens_in_budget: max_toks
	}
}
