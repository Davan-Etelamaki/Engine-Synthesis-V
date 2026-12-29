// Scope: CPU unit and integration proofs for KV portfolio eviction and precision policies.
// Targets: compute_request_shape_hash, KvPortfolioEvaluator, PrefillCostModel,
// plan_message_boundary_taps, select_layerwise_kv_precision, host_spill_threshold,
// compute_hybrid_kv_pool_budget, and byte-exact PageTable+GdnSlotState rollback rewind.
module core

import kv.alloc
import kv.codecs
import kv.gdn
import math

fn test_request_shape_fnv1a_and_auxiliary_eviction_gating() {
	// Empty system and tools -> 0 (unshaped auxiliary request).
	assert codecs.compute_request_shape_hash([]u32{}, []u32{}) == 0

	sys_a := [u32(10), 20, 30]
	tools_a := [u32(40), 50]
	h_a := codecs.compute_request_shape_hash(sys_a, tools_a)
	assert h_a != 0
	assert h_a == codecs.compute_request_shape_hash(sys_a, tools_a)

	// Domain separation prevents boundary ambiguity between system and tools spans.
	h_shifted := codecs.compute_request_shape_hash([u32(10), 20], [u32(30), 40, 50])
	assert h_a != h_shifted

	// Auxiliary request (shape=0 or short prompt with different shape) must NOT
	// evict a primary multi-turn conversation snapshot (turn_count >= 2).
	assert codecs.should_gate_auxiliary_eviction(0, 64, h_a, 3, 256)
	assert codecs.should_gate_auxiliary_eviction(h_shifted, 128, h_a, 2, 256)
	// Same conversation shape is allowed to compete/evict normally.
	assert !codecs.should_gate_auxiliary_eviction(h_a, 64, h_a, 5, 256)
	// Single-turn snapshot is not protected as multi-turn primary.
	assert !codecs.should_gate_auxiliary_eviction(0, 64, h_a, 1, 256)
	// Long non-auxiliary request with distinct shape is not gated.
	assert !codecs.should_gate_auxiliary_eviction(h_shifted, 2048, h_a, 4, 256)
}

fn test_quadratic_prefill_vs_h2d_cost_model_and_64_req_portfolio_evaluator() {
	model := codecs.PrefillCostModel{
		chunk_overhead_us:     120.0
		token_linear_us:       18.0
		pair_quad_us:          0.004
		chunk_size:            512
		h2d_batch_overhead_us: 65.0
		h2d_bw_bytes_per_us:   24000.0
	}
	// Exact quadratic prefill formula for 1024 tokens (2 chunks):
	// pairs = 0.5 * 1024 * 1025 = 524800
	// cost = 2*120 + 1024*18 + 524800*0.004 = 240 + 18432 + 2099.2 = 20771.2 us
	p_cost := model.prefill_cost_us(1024, 1024)
	assert math.abs(p_cost - 20771.2) < 1e-6

	// Exact H2D restore cost for 24 MB (24_000_000 B): 65 + 1000 = 1065 us.
	h_cost := model.h2d_restore_cost_us(u64(24_000_000))
	assert math.abs(h_cost - 1065.0) < 1e-6
	assert model.net_restore_savings_us(1024, u64(24_000_000)) > 19000.0

	// Tiny prefix with huge bytes -> recomputing beats H2D restore (negative savings).
	assert model.net_restore_savings_us(1, u64(24_000_000)) < 0.0

	// 64-request demand bitmask portfolio evaluator.
	primary_shape := codecs.compute_request_shape_hash([u32(1), 2, 3], [u32(9)])
	mut eval := codecs.new_kv_portfolio_evaluator(model)
	eval.entries = [
		codecs.PortfolioEntry{
			id:            1
			prefix_tokens: 2048
			kv_bytes:      u64(4 * 1024 * 1024)
			shape_hash:    primary_shape
			turn_count:    4
			last_access:   1
		},
		codecs.PortfolioEntry{
			id:            2
			prefix_tokens: 1024
			kv_bytes:      u64(4 * 1024 * 1024)
			shape_hash:    0
			turn_count:    1
			last_access:   2
		},
		codecs.PortfolioEntry{
			id:            3
			prefix_tokens: 1024
			kv_bytes:      u64(4 * 1024 * 1024)
			shape_hash:    0
			turn_count:    1
			last_access:   3
		},
	]
	// Record 4 requests hitting entry 2 and 1 request hitting entry 3; entry 1 has 0 demand
	// but is a primary multi-turn conversation snapshot.
	for _ in 0 .. 4 {
		_ = eval.record_request_demand([2])
	}
	_ = eval.record_request_demand([3])

	assert eval.entry_value_per_byte(&eval.entries[1]) > eval.entry_value_per_byte(&eval.entries[2])

	// Incoming short auxiliary request (shape=0, 48 tokens) must NOT evict primary entry 1;
	// it must evict entry 3 (lower demand than entry 2).
	victim_aux := eval.select_eviction_victim(0, 48)
	assert victim_aux == 3

	// Rolling 64-request window wrap-around: after 64 more requests hitting only entry 3,
	// entry 2's old bits are cleared to 0 so entry 2 becomes the lowest-value victim.
	for _ in 0 .. 64 {
		_ = eval.record_request_demand([3])
	}
	assert eval.entries[1].demand_mask == 0
	assert codecs.popcount_u64(eval.entries[2].demand_mask) == 64
	assert eval.select_eviction_victim(0, 48) == 2

	// RadixTree production integration: tag shape + match demand + portfolio evict.
	mut rt := new_radix_tree()
	assert rt.portfolio_evict_enabled
	toks_a := []u32{len: 16, init: u32(index + 1)}
	toks_b := []u32{len: 16, init: u32(index + 100)}
	rt.insert_prefix(toks_a, [0], 16)
	rt.insert_prefix(toks_b, [1], 16)
	m_a := rt.match_prefix_full(toks_a, 16)
	assert m_a.node_indices.len == 1
	_ = rt.tag_node_request_shape(m_a.node_indices[0], [u32(1), 2], [u32(3)], 3, [64, 96, 256, 600])
	assert rt.planned_taps.len > 0
	assert rt.has_planned_tap_in_range(0, 64)
	assert !rt.has_planned_tap_in_range(64, 96)
	ev_pages, _ := rt.evict_lru_with_checkpoints(1)
	// Primary multi-turn node (page 0) is spared by default-ON portfolio eviction; unshaped leaf (page 1) is evicted.
	assert ev_pages == [1]

	// Empty demand history falls back safely to standard LRU without regressions.
	mut rt_lru := new_radix_tree()
	assert rt_lru.portfolio_evict_enabled
	rt_lru.insert_prefix(toks_a, [10], 16)
	rt_lru.insert_prefix(toks_b, [11], 16)
	lru_ev, _ := rt_lru.evict_lru_with_checkpoints(1)
	assert lru_ev == [10]
}

fn test_exponential_ladder_tap_planner_and_asymmetric_left_coverage() {
	// Asymmetric left-coverage: other <= pos && pos - other < min_sep.
	// A tap at 200 covers 240 with min_sep=64, but a tap at 300 does NOT cover 280.
	assert codecs.is_left_covered([200], 240, 64)
	assert !codecs.is_left_covered([200], 264, 64)
	assert !codecs.is_left_covered([300], 280, 64)

	// Exponential ladder spacing deduplicates dense clusters while preserving
	// logarithmically spaced taps across longer conversations.
	boundaries := [64, 80, 120, 160, 300, 340, 700, 750, 1600, 3500]
	taps := codecs.plan_message_boundary_taps(boundaries, 64, 16)
	assert taps == [64, 160, 300, 700, 1600, 3500]

	// max_taps caps returned anchors to the newest max_taps positions.
	capped := codecs.plan_message_boundary_taps(boundaries, 64, 3)
	assert capped == [700, 1600, 3500]
}

fn test_layerwise_kv_precision_host_spill_threshold_and_hybrid_pool_budget() {
	// Anchor-FP16 on first, last, and critical layers; Mid-Q8 or Mid-Q4 elsewhere.
	assert codecs.select_layerwise_kv_precision(0, 32, false, false) == .fp16
	assert codecs.select_layerwise_kv_precision(31, 32, false, false) == .fp16
	assert codecs.select_layerwise_kv_precision(15, 32, true, true) == .fp16
	assert codecs.select_layerwise_kv_precision(15, 32, false, false) == .k8v8
	assert codecs.select_layerwise_kv_precision(15, 32, false, true) == .k4v4

	// Measured host spill threshold: 1.0 + (1.0 - ssd_bw/ram_bw) / 3.0.
	// ssd=7 GB/s, ram=70 GB/s -> 1.0 + 0.9 / 3.0 = 1.30.
	assert math.abs(codecs.host_spill_threshold(7.0, 70.0) - 1.3) < 1e-9
	assert math.abs(codecs.host_spill_threshold(64.0, 64.0) - 1.0) < 1e-9
	assert math.abs(codecs.host_spill_threshold(0.0, 64.0) - (1.0 + 1.0 / 3.0)) < 1e-9

	// Pow2 head_dim slot padding for mixed head_dim layers.
	assert codecs.pad_head_dim_pow2(0) == 0
	assert codecs.pad_head_dim_pow2(64) == 64
	assert codecs.pad_head_dim_pow2(80) == 128
	assert codecs.pad_head_dim_pow2(192) == 256

	// Hybrid model: 2 full-attention layers (mixed dims 80 -> 128 and 192 -> 256)
	// + 6 recurrent/GDN layers (consume 0 paged KV slots).
	flags := [false, false, false, true, false, false, false, true]
	dims := [128, 128, 128, 80, 128, 128, 128, 192]
	// Total padded elems per token = 4 * (128 + 256) = 1536; FP16 = 4.0 B/pair -> 6144 B/tok.
	budget := codecs.compute_hybrid_kv_pool_budget(flags, 4, dims, .fp16, u64(6144 * 1000))
	assert budget.full_attn_layers == 2
	assert budget.recurrent_layers == 6
	assert budget.padded_head_dim == 256
	assert budget.bytes_per_token == u64(6144)
	assert budget.max_tokens_in_budget == u64(1000)

	// HostKvStreamPool initializes measured spill_threshold in production constructor
	// and consumes it in should_spill_to_disk.
	mut hpool := alloc.new_host_kv_stream_pool(4, 16)
	defer {
		hpool.free_all()
	}
	assert hpool.spill_threshold > 1.0 && hpool.spill_threshold < 1.34
	// At 80% of 16 MiB: slow SSD (threshold ~1.30) does NOT spill, fast SSD (threshold 1.0) DOES spill.
	eighty_pct := u64(16 * 1024 * 1024 * 80 / 100)
	assert !hpool.should_spill_to_disk(eighty_pct)
	hpool.spill_threshold = codecs.host_spill_threshold(64.0, 64.0) // 1.0 -> spills at 75%
	assert hpool.should_spill_to_disk(eighty_pct)

	// PageTable.layer_kv_precision_for keeps anchor layers FP16/BF16 and steps middle
	// layers down to k4v4 under high VRAM pressure (>= 85% resident).
	mut pt := new_page_table(10, 64, false, false)
	defer {
		pt.close_pools()
	}
	assert pt.layer_kv_precision_for(0) == .full_kv_bf16
	assert pt.layer_kv_precision_for(47) == .full_kv_bf16
	assert pt.layer_kv_precision_for(12) == pt.mixed_prec_policy.default_codec
	normal_bytes := pt.mixed_precision_page_bytes()
	assert normal_bytes > 0
	for _ in 0 .. 9 {
		_ = pt.alloc_page(false) or { panic(err.msg()) }
	}
	assert pt.layer_kv_precision_for(0) == .full_kv_bf16
	assert pt.layer_kv_precision_for(47) == .full_kv_bf16
	assert pt.layer_kv_precision_for(12) == .k4v4
}

fn append_u32_le_test(mut out []u8, v u32) {
	out << u8(v & 0xff)
	out << u8((v >> 8) & 0xff)
	out << u8((v >> 16) & 0xff)
	out << u8((v >> 24) & 0xff)
}

fn append_u64_le_test(mut out []u8, v u64) {
	append_u32_le_test(mut out, u32(v & 0xffffffff))
	append_u32_le_test(mut out, u32(v >> 32))
}

fn serialize_rollback_metadata(pt &PageTable, gdn_slot &gdn.GdnSlotState) []u8 {
	mut out := []u8{cap: 512}
	append_u32_le_test(mut out, u32(pt.pages.len))
	append_u32_le_test(mut out, u32(pt.free_list.len))
	for p in pt.pages {
		append_u32_le_test(mut out, u32(p.page_id))
		out << u8(p.state)
		out << u8(p.tier)
		append_u32_le_test(mut out, u32(p.ref_count))
		append_u32_le_test(mut out, u32(p.owner_count))
		append_u64_le_test(mut out, p.phash)
		append_u32_le_test(mut out, u32(p.seq_id))
		append_u32_le_test(mut out, u32(p.tok_count))
	}
	append_u32_le_test(mut out, u32(gdn_slot.slot_id))
	out << if gdn_slot.allocated { u8(1) } else { u8(0) }
	out << if gdn_slot.staged_active { u8(1) } else { u8(0) }
	append_u32_le_test(mut out, u32(gdn_slot.base_seq_pos))
	append_u32_le_test(mut out, u32(gdn_slot.stage_tok_count))
	append_u32_le_test(mut out, u32(gdn_slot.conv_state.len))
	for v in gdn_slot.conv_state {
		append_u32_le_test(mut out, math.f32_bits(v))
	}
	append_u32_le_test(mut out, u32(gdn_slot.ssm_state.len))
	for v in gdn_slot.ssm_state {
		append_u32_le_test(mut out, math.f32_bits(v))
	}
	return out
}

fn test_byte_exact_rollback_rewind_draft_reject_and_failed_restore() {
	// Setup live PageTable + GdnSlotState with committed prefix state.
	mut pt := new_page_table(16, 64, false, false)
	defer {
		pt.close_pools()
	}
	mut gdn_slot := gdn.new_gdn_slot_state(0, unsafe { nil }, unsafe { nil })
	committed_pid := pt.alloc_page(false) or { panic(err.msg()) }
	pt.pages[committed_pid].tok_count = 64
	gdn_slot.advance_tokens([u32(11), 22, 33, 44])
	gdn_slot.stash_checkpoint(1)

	// Scenario A: Draft/reject speculative cycle must rewind byte-exact.
	snap_before_draft := serialize_rollback_metadata(&pt, &gdn_slot)
	gdn_slot.stage_begin()
	spec_pid1 := pt.alloc_page(false) or { panic(err.msg()) }
	spec_pid2 := pt.alloc_page(false) or { panic(err.msg()) }
	pt.pages[spec_pid1].tok_count = 16
	pt.pages[spec_pid2].tok_count = 8
	gdn_slot.advance_tokens([u32(99), 100, 101])
	// Verify state actually mutated during speculative draft.
	snap_during_draft := serialize_rollback_metadata(&pt, &gdn_slot)
	assert snap_during_draft != snap_before_draft

	// Reject draft: discard staged GDN state and free speculative pages in LIFO order.
	gdn_slot.stage_discard()
	pt.free_page(spec_pid2)
	pt.free_page(spec_pid1)
	snap_after_reject := serialize_rollback_metadata(&pt, &gdn_slot)
	assert snap_after_reject == snap_before_draft

	// Scenario B: Failed prefix restore rollback must rewind byte-exact.
	snap_before_restore := serialize_rollback_metadata(&pt, &gdn_slot)
	mut partial_restored := []int{}
	p_ok := pt.alloc_page(false) or { panic(err.msg()) }
	partial_restored << p_ok
	pt.pages[p_ok].tok_count = 64
	gdn_slot.advance_tokens([u32(55), 66])
	assert serialize_rollback_metadata(&pt, &gdn_slot) != snap_before_restore

	// Simulate mid-restore failure: unwind partial pages and restore GDN checkpoint.
	for i := partial_restored.len - 1; i >= 0; i-- {
		pt.free_page(partial_restored[i])
	}
	gdn_slot.restore_checkpoint(1) or { panic(err.msg()) }
	snap_after_restore_fail := serialize_rollback_metadata(&pt, &gdn_slot)
	assert snap_after_restore_fail == snap_before_restore
}
