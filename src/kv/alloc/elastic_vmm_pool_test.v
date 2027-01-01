// Scope: Package-local host unit tests for InterLayerPrefetchController overlap and stall-budget control.
// Targets: InterLayerPrefetchController.complete_mlp_overlap_sample, total_hidden_dma_ms, total_stall_ms.
// Invariants: 25% cumulative stall budget boundary is exact (<= increases, > holds); NaN/Inf inputs hold depth without poisoning totals or EWMA.
module alloc

import math

fn test_prefetch_controller_stall_budget_boundary_and_excess() {
	mut ctrl := new_inter_layer_prefetch_controller(InterLayerPrefetchConfig{
		low_overlap_threshold:  0.80
		high_overlap_threshold: 0.90
		min_prefetch_depth:     1
		max_prefetch_depth:     4
		initial_prefetch_depth: 1
	})
	// Seed stall=1.0, hidden=2.0 (overlap=1.5 > 0.90 throttles/clamps at min depth 1).
	r0 := ctrl.complete_mlp_overlap_sample(2.0, 3.0)
	assert math.abs(r0 - 1.5) < 1e-12
	assert math.abs(ctrl.total_hidden_dma_ms - 2.0) < 1e-12
	assert math.abs(ctrl.total_stall_ms - 1.0) < 1e-12
	assert ctrl.recommended_prefetch_depth() == 1
	assert ctrl.depth_throttles == 1

	// Exact boundary hidden=3.0, stall=1.0 -> 1.0 == 0.25*(3.0+1.0) must still increase depth 1->2
	// (kills `> -> >=`, `+ -> -`, `* -> /`).
	r1 := ctrl.complete_mlp_overlap_sample(10.0, 1.0)
	assert math.abs(r1 - 0.1) < 1e-12
	assert math.abs(ctrl.total_hidden_dma_ms - 3.0) < 1e-12
	assert math.abs(ctrl.total_stall_ms - 1.0) < 1e-12
	assert math.abs(ctrl.ewma_overlap_ratio - 1.08) < 1e-12
	assert ctrl.recommended_prefetch_depth() == 2
	assert ctrl.depth_increases == 1
	assert ctrl.depth_holds == 0

	// Push cumulative stall above 25% of total DMA: hidden=4.0, stall=3.0 (overlap=3.0 -> depth 2->1).
	r2 := ctrl.complete_mlp_overlap_sample(1.0, 3.0)
	assert math.abs(r2 - 3.0) < 1e-12
	assert ctrl.recommended_prefetch_depth() == 1
	assert ctrl.depth_throttles == 2

	// Excess stall hidden=5.0, stall=3.0 -> 3.0 > 0.25*(5.0+3.0)=2.0 must hold depth 1 despite overlap=0.1
	// (kills `> -> <`, `> -> ==`).
	r3 := ctrl.complete_mlp_overlap_sample(10.0, 1.0)
	assert math.abs(r3 - 0.1) < 1e-12
	assert math.abs(ctrl.total_hidden_dma_ms - 5.0) < 1e-12
	assert math.abs(ctrl.total_stall_ms - 3.0) < 1e-12
	assert ctrl.recommended_prefetch_depth() == 1
	assert ctrl.depth_increases == 1
	assert ctrl.depth_holds == 1
	assert ctrl.mlp_samples == 4
	assert ctrl.stall_samples == 2
}

fn test_prefetch_controller_non_finite_samples_hold_without_poisoning() {
	mut nf := new_inter_layer_prefetch_controller(InterLayerPrefetchConfig{
		low_overlap_threshold:  0.80
		high_overlap_threshold: 0.90
		min_prefetch_depth:     1
		max_prefetch_depth:     4
		initial_prefetch_depth: 2
	})
	r0 := nf.complete_mlp_overlap_sample(10.0, 5.0)
	assert math.abs(r0 - 0.5) < 1e-12
	assert nf.recommended_prefetch_depth() == 3
	assert nf.depth_increases == 1
	assert nf.depth_holds == 0
	assert nf.stall_samples == 0
	assert nf.mlp_samples == 1

	// Asymmetric non-finite inputs kill `|| -> &&` on every clause of the non-finite guard.
	bad_pairs := [
		[math.nan(), 1.0],
		[math.inf(1), 1.0],
		[10.0, math.nan()],
		[10.0, math.inf(1)],
		[10.0, math.inf(-1)],
	]
	for bp in bad_pairs {
		ret := nf.complete_mlp_overlap_sample(bp[0], bp[1])
		assert math.abs(ret - 0.5) < 1e-12
		assert math.abs(nf.total_hidden_dma_ms - 5.0) < 1e-12
		assert math.abs(nf.total_stall_ms) < 1e-12
		assert math.abs(nf.ewma_overlap_ratio - 0.5) < 1e-12
		assert nf.recommended_prefetch_depth() == 3
		assert nf.mlp_samples == 1
	}
	assert nf.stall_samples == 5
	assert nf.depth_holds == 5
	assert nf.depth_increases == 1

	// Subsequent valid sample still advances depth cleanly (proves totals were never poisoned with Inf/NaN).
	r_after := nf.complete_mlp_overlap_sample(10.0, 5.0)
	assert math.abs(r_after - 0.5) < 1e-12
	assert math.abs(nf.total_hidden_dma_ms - 10.0) < 1e-12
	assert math.abs(nf.total_stall_ms) < 1e-12
	assert nf.recommended_prefetch_depth() == 4
	assert nf.depth_increases == 2
	assert nf.mlp_samples == 2
}
