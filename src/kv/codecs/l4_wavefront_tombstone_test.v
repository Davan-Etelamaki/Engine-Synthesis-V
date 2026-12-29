// Scope: Unit tests for L4.2c coherence wavefront expansion, entropy-adaptive Top-P KV budget,
//        damped RPA far-field bias, leaf-cluster exclusion bitmask, and </think> tombstones with birth_id RoPE.
// Targets: compute_entropy_adaptive_kv_budget, damped_rpa_far_field_bias, compute_far_field_attn_score,
//          ClusterExclusionMask, expand_coherence_wavefront, ThinkTombstoneLedger.
// Invariants: Exact 0.65 coherence cutoff; multi-word (>64) cluster exclusion; hole-free monotonic
//             survival_rope_position across live and spilled tombstones; fail-closed invalid inputs.
module codecs

import math

fn test_entropy_adaptive_kv_budget_and_rpa_far_field() {
	// H=0 => ceil(2.2 * 1.0) = 3 -> clamped up to min 40 when kb_cap >= 40.
	assert (compute_entropy_adaptive_kv_budget(0.0, 256) or { panic(err.msg()) }) == 40
	// H=3.5 => 2.2 * exp(3.5) ~= 72.85 -> ceil = 73.
	b35 := compute_entropy_adaptive_kv_budget(3.5, 256) or { panic(err.msg()) }
	assert b35 == int(math.ceil(2.2 * math.exp(3.5)))
	// Saturation / huge entropy clamps cleanly to kb_cap without overflow.
	assert (compute_entropy_adaptive_kv_budget(1000.0, 128) or { panic(err.msg()) }) == 128
	// When kb_cap < 40, never exceeds kb_cap.
	assert (compute_entropy_adaptive_kv_budget(0.0, 20) or { panic(err.msg()) }) == 20
	if _ := compute_entropy_adaptive_kv_budget(-0.1, 128) {
		assert false, 'negative entropy must fail'
	}
	if _ := compute_entropy_adaptive_kv_budget(math.nan(), 128) {
		assert false, 'NaN entropy must fail'
	}

	assert math.abs((damped_rpa_far_field_bias(1) or { panic(err.msg()) }) - 0.0) < 1e-12
	rpa16 := damped_rpa_far_field_bias(16) or { panic(err.msg()) }
	assert math.abs(rpa16 - 0.25 * math.log(16.0)) < 1e-12
	scored := compute_far_field_attn_score(1.25, 16) or { panic(err.msg()) }
	assert math.abs(scored - (1.25 + 0.25 * math.log(16.0))) < 1e-12
	if _ := damped_rpa_far_field_bias(0) {
		assert false, 'cnt_tok=0 must fail'
	}
	if _ := compute_far_field_attn_score(math.inf(1), 4) {
		assert false, 'Inf dot_score must fail'
	}
}

fn test_coherence_wavefront_065_and_leaf_cluster_exclusion() {
	// Construct 6 contiguous blocks:
	// [0,1,2] share topic A (cos(0,1) = 1.0, cos(1,2) = 0.85 >= 0.65);
	// [2,3] cross topic boundary (cos(2,3) ~= 0.5268 < 0.65 -> stops!);
	// [4,5] share topic B, with block 5 in excluded leaf cluster 73 (>64 test).
	keys := [
		[f32(1.0), 0.0],
		[f32(1.0), 0.0],
		[f32(0.85), f32(math.sqrt(1.0 - 0.85 * 0.85))],
		[f32(0.0), 1.0],
		[f32(0.0), 1.0],
		[f32(0.0), 1.0],
	]
	mut excl := new_cluster_exclusion_mask(128) or { panic(err.msg()) }
	excl.exclude(73) or { panic(err.msg()) }
	assert excl.is_excluded(73)
	assert !excl.is_excluded(9)
	excl.include(73) or { panic(err.msg()) }
	assert !excl.is_excluded(73)
	excl.exclude(73) or { panic(err.msg()) }

	clusters := [1, 1, 1, 2, 2, 73]
	res := expand_coherence_wavefront(keys, [1, 4], 10, wavefront_default_coherence_tau,
		&excl, clusters) or { panic(err.msg()) }
	// Seeds 1 and 4 expand:
	// - seed 1 left -> 0 (cos 1.0 >= 0.65)
	// - seed 1 right -> 2 (cos 0.85 >= 0.65)
	// - seed 4 left -> 3 (cos 1.0 >= 0.65)
	// - seed 4 right -> 5 blocked by excluded cluster 73
	// No block is selected twice and cluster 73 is never included.
	assert res.selected_blocks == [1, 4, 0, 2, 3]
	assert res.excluded_skips >= 1
	assert 5 !in res.selected_blocks

	// Single seed 0 stops strictly at boundary 2 -> 3 (cos(2,3) ~= 0.5268 < 0.65).
	r_bound := expand_coherence_wavefront(keys, [0], 10, wavefront_default_coherence_tau,
		&excl, clusters) or { panic(err.msg()) }
	assert r_bound.selected_blocks == [0, 1, 2]
	assert r_bound.boundary_stops == 1
	// Build exact 0.64 vs 0.66 cosine pair to verify the 0.65 cutoff precisely.
	pair_pass := [[f32(1.0), 0.0], [f32(0.66), f32(math.sqrt(1.0 - 0.66 * 0.66))]]
	pair_stop := [[f32(1.0), 0.0], [f32(0.64), f32(math.sqrt(1.0 - 0.64 * 0.64))]]
	rp := expand_coherence_wavefront(pair_pass, [0], 4, wavefront_default_coherence_tau,
		unsafe { nil }, []int{}) or { panic(err.msg()) }
	assert rp.selected_blocks == [0, 1]
	assert rp.boundary_stops == 0
	rs := expand_coherence_wavefront(pair_stop, [0], 4, wavefront_default_coherence_tau,
		unsafe { nil }, []int{}) or { panic(err.msg()) }
	assert rs.selected_blocks == [0]
	assert rs.boundary_stops == 1

	if _ := excl.exclude(128) {
		assert false, 'OOB cluster_id must fail'
	}
}

fn test_think_tombstones_live_spilled_and_birth_id_rope() {
	mut ledger := new_think_tombstone_ledger()
	// Spilled reasoning block [2, 5) (3 tokens) from an earlier cold-tier turn.
	ledger.record_tombstone_span(2, 5, .spilled) or { panic(err.msg()) }
	// Nested live <think> block [8, 12) (4 tokens).
	ledger.mark_think_open(8) or { panic(err.msg()) }
	ledger.mark_think_open(9) or { panic(err.msg()) }
	assert !(ledger.mark_think_close(10, .live) or { panic(err.msg()) })
	assert ledger.mark_think_close(12, .live) or { panic(err.msg()) }
	// Unclosed <think> starting at 15 must NOT erase positions >= 15.
	ledger.mark_think_open(15) or { panic(err.msg()) }
	assert ledger.spilled_erased_tokens == 3
	assert ledger.live_erased_tokens == 4
	assert ledger.is_tombstoned(3)
	assert ledger.is_tombstoned(10)
	assert !ledger.is_tombstoned(5)
	assert !ledger.is_tombstoned(-1)

	// Surviving birth_ids map strictly monotonically with zero holes:
	// [0,1] -> [0,1]; [5,6,7] -> [2,3,4]; [12,13,14,15,16] -> [5,6,7,8,9].
	assert (ledger.survival_rope_position(0) or { panic(err.msg()) }) == 0
	assert (ledger.survival_rope_position(1) or { panic(err.msg()) }) == 1
	assert (ledger.survival_rope_position(5) or { panic(err.msg()) }) == 2
	assert (ledger.survival_rope_position(7) or { panic(err.msg()) }) == 4
	assert (ledger.survival_rope_position(12) or { panic(err.msg()) }) == 5
	assert (ledger.survival_rope_position(16) or { panic(err.msg()) }) == 9

	// Tombstoned birth_ids and overlapping spans must fail closed.
	if _ := ledger.survival_rope_position(3) {
		assert false, 'spilled tombstoned birth_id must fail'
	}
	if _ := ledger.survival_rope_position(10) {
		assert false, 'live tombstoned birth_id must fail'
	}
	if _ := ledger.record_tombstone_span(11, 14, .live) {
		assert false, 'overlapping tombstone span must fail'
	}

	// Spill live tombstone [8, 12) -> total erased positions stay identical.
	assert ledger.spill_live_tombstones(12) == 1
	assert ledger.live_erased_tokens == 0
	assert ledger.spilled_erased_tokens == 7
	assert (ledger.survival_rope_position(16) or { panic(err.msg()) }) == 9

	// Compaction helper integration: disabled returns identity; enabled compacts closed spans and reports live/spilled counts.
	toks := [u32(10), 100, 11, 12, 101, 20, 100, 21, 101, 30]
	id_sum, id_pos := compact_think_spans_with_tombstones(toks, u32(100), u32(101), 5, false) or {
		panic(err.msg())
	}
	assert id_sum.surviving_tokens == toks.len
	assert id_pos == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
	c_sum, c_pos := compact_think_spans_with_tombstones(toks, u32(100), u32(101), 5, true) or {
		panic(err.msg())
	}
	assert c_sum.spilled_spans_moved == 1
	assert c_sum.closed_spans == 2
	assert c_sum.spilled_erased_tokens == 4
	assert c_sum.live_erased_tokens == 3
	assert c_sum.surviving_tokens == 3
	assert c_pos == [0, 1, 2]
	if _, _ := compact_think_spans_with_tombstones(toks, u32(100), u32(100), 0, true) {
		assert false, 'equal think open/close token IDs must fail closed'
	}
}
