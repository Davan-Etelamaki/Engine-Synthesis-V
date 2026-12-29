// DFlash draft-limit quantization, presence-penalty graph invalidation, and
// EV/row-cost speculative trimming tests.
//
// Invariants covered:
//   - `http.quantize_dflash_draft_limit` maps raw limits -1..16 onto bucket
//     sizes while avoiding the >8-row cliff at limits 8..9.
//   - `dflash.dflash_should_apply_presence_penalty` matches logical AND truth
//     table and `invalidate_pres_pen_graphs` clears only mismatched graphs.
//   - `dflash.ev_rowcost_trim` and `dflash.causal_confidence_trim` handle short
//     inputs, decaying/flat probabilities, no early threshold cutoff, exact
//     tie-breaking in favor of longer drafts, and default row cost 0.055.
module integration

import model.dflash
import server.http as srv_http

fn test_dflash_quantize_draft_limit_table() {
	expected := [
		0,  // raw_limit = 0  -> 0
		1,  // raw_limit = 1  -> 1  (cur_rows = 2)
		3,  // raw_limit = 2  -> 3  (cur_rows = 4)
		3,  // raw_limit = 3  -> 3  (cur_rows = 4)
		5,  // raw_limit = 4  -> 5  (cur_rows = 6)
		5,  // raw_limit = 5  -> 5  (cur_rows = 6)
		7,  // raw_limit = 6  -> 7  (cur_rows = 8)
		7,  // raw_limit = 7  -> 7  (cur_rows = 8)
		7,  // raw_limit = 8  -> 7  (cur_rows = 8, avoids >8 cliff)
		7,  // raw_limit = 9  -> 7  (cur_rows = 8, avoids >8 cliff)
		11, // raw_limit = 10 -> 11 (cur_rows = 12)
		11, // raw_limit = 11 -> 11 (cur_rows = 12)
		14, // raw_limit = 12 -> 14 (cur_rows = 15)
		14, // raw_limit = 13 -> 14 (cur_rows = 15)
		14, // raw_limit = 14 -> 14 (cur_rows = 15)
		14, // raw_limit = 15 -> 14 (cur_rows = 15)
		14, // raw_limit = 16 -> 14 (cur_rows = 15)
	]
	for raw_limit, want in expected {
		got := srv_http.quantize_dflash_draft_limit(raw_limit)
		assert got == want, 'raw_limit=${raw_limit}: got ${got}, want ${want}'
	}
	assert srv_http.quantize_dflash_draft_limit(-1) == 0
}

fn test_dflash_presence_penalty_gate_truth_table() {
	assert !dflash.dflash_should_apply_presence_penalty(false, false)
	assert !dflash.dflash_should_apply_presence_penalty(false, true)
	assert !dflash.dflash_should_apply_presence_penalty(true, false)
	assert dflash.dflash_should_apply_presence_penalty(true, true)
}

fn test_dflash_invalidate_pres_pen_graphs_transitions() {
	mut d := dflash.DFlashDrafter{}
	assert d.pres_penalty_cleared

	// Populate chain, fused-chain, and tree graph slots as captured with pres_pen=false.
	for bi in 0 .. 2 {
		d.graph_chain_ready[0][bi] = true
		d.graph_chain_warmed[0][bi] = true
		d.graph_chain_pres_pen[0][bi] = false
		d.graph_fused_chain_ok[0][bi] = true
		d.graph_fused_chain_warmed[0][bi] = true
		d.graph_fused_chain_pres_pen[0][bi] = false
		d.graph_fused_chain_prewarmed[bi] = true
		d.graph_tree_ready[bi] = true
		d.graph_tree_warmed[bi] = true
		d.graph_tree_pres_pen[bi] = false
	}

	// Matching state (pres_pen_active=false) must preserve all captured graphs.
	d.invalidate_pres_pen_graphs(false)
	for bi in 0 .. 2 {
		assert d.graph_chain_ready[0][bi]
		assert d.graph_chain_warmed[0][bi]
		assert d.graph_fused_chain_ok[0][bi]
		assert d.graph_fused_chain_warmed[0][bi]
		assert d.graph_fused_chain_prewarmed[bi]
		assert d.graph_tree_ready[bi]
		assert d.graph_tree_warmed[bi]
	}

	// Transitioning to pres_pen_active=true must invalidate mismatched graphs.
	d.invalidate_pres_pen_graphs(true)
	for bi in 0 .. 2 {
		assert !d.graph_chain_ready[0][bi]
		assert !d.graph_chain_warmed[0][bi]
		assert !d.graph_fused_chain_ok[0][bi]
		assert !d.graph_fused_chain_warmed[0][bi]
		assert !d.graph_fused_chain_prewarmed[bi]
		assert !d.graph_tree_ready[bi]
		assert !d.graph_tree_warmed[bi]
	}

	// Re-populate as captured with pres_pen=true; matching state preserves, false invalidates.
	for bi in 0 .. 2 {
		d.graph_chain_ready[0][bi] = true
		d.graph_chain_pres_pen[0][bi] = true
		d.graph_fused_chain_ok[0][bi] = true
		d.graph_fused_chain_pres_pen[0][bi] = true
		d.graph_fused_chain_prewarmed[bi] = true
		d.graph_tree_ready[bi] = true
		d.graph_tree_pres_pen[bi] = true
	}
	d.invalidate_pres_pen_graphs(true)
	for bi in 0 .. 2 {
		assert d.graph_chain_ready[0][bi]
		assert d.graph_fused_chain_ok[0][bi]
		assert d.graph_fused_chain_prewarmed[bi]
		assert d.graph_tree_ready[bi]
	}
	d.invalidate_pres_pen_graphs(false)
	for bi in 0 .. 2 {
		assert !d.graph_chain_ready[0][bi]
		assert !d.graph_fused_chain_ok[0][bi]
		assert !d.graph_fused_chain_prewarmed[bi]
		assert !d.graph_tree_ready[bi]
	}
}

fn test_ev_rowcost_trim_short_inputs() {
	// Empty draft_tokens -> empty result.
	empty_t, empty_p := dflash.ev_rowcost_trim([]u32{}, []f32{}, f32(0.055), f32(0.0))
	assert empty_t.len == 0
	assert empty_p.len == 0

	// n == 1 -> keeps single token.
	t1, p1 := dflash.ev_rowcost_trim([u32(42)], [f32(0.8)], f32(0.055), f32(0.0))
	assert t1 == [u32(42)]
	assert p1.len == 1 && p1[0] == f32(0.8)

	// Empty probs with non-empty tokens -> fallback to first token with prob 1.0.
	tf, pf := dflash.ev_rowcost_trim([u32(7), u32(8)], []f32{}, f32(0.055), f32(0.0))
	assert tf == [u32(7)]
	assert pf.len == 1 && pf[0] == f32(1.0)
}

fn test_ev_rowcost_trim_flat_high_probs() {
	toks := [u32(1), 2, 3, 4, 5, 6, 7, 8]
	probs := [f32(1.0), 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
	kept_t, kept_p := dflash.ev_rowcost_trim(toks, probs, f32(0.055), f32(0.0))
	assert kept_t.len == 8
	assert kept_p.len == 8
}

fn test_ev_rowcost_trim_decaying_probs() {
	toks := [u32(10), 20, 30, 40, 50, 60]
	probs := [f32(0.9), 0.8, 0.5, 0.05, 0.05, 0.05]
	// k=2: ev=2.62, score=2.62/1.11=2.3604
	// k=3: ev=2.98, score=2.98/1.165=2.5579 (peak)
	// k=4: ev=2.998, score=2.998/1.22=2.4574
	kept_t, kept_p := dflash.ev_rowcost_trim(toks, probs, f32(0.055), f32(0.0))
	assert kept_t == [u32(10), 20, 30]
	assert kept_p.len == 3
}

fn test_ev_rowcost_trim_no_early_thresh_cutoff() {
	// cum_prod at i=2 is 0.6*0.6*0.9 = 0.324 < thresh(0.5),
	// yet EV/cost continues to improve through k=4.
	toks := [u32(1), 2, 3, 4]
	probs := [f32(0.6), 0.6, 0.9, 0.9]
	kept_t, kept_p := dflash.ev_rowcost_trim(toks, probs, f32(0.055), f32(0.5))
	assert kept_t.len == 4
	assert kept_p.len == 4
}

fn test_ev_rowcost_trim_tie_break_ge() {
	// With rc=0.5 (exact in binary float):
	// k=2: ev=3.0, denom=2.0 -> score=1.5
	// k=3: ev=3.75, denom=2.5 -> score=1.5 (exact tie -> >= prefers longer k=3)
	toks := [u32(1), 2, 3]
	probs := [f32(1.0), 1.0, 0.75]
	kept_t, kept_p := dflash.ev_rowcost_trim(toks, probs, f32(0.5), f32(0.0))
	assert kept_t.len == 3
	assert kept_p.len == 3
}

fn test_ev_rowcost_trim_default_row_cost_0055() {
	// At rc=0.055: k=2 score=3.0/1.11=2.7027, k=3 score=3.14/1.165=2.6953 -> trims to 2.
	// At rc=0.035: k=2 score=3.0/1.07=2.8037, k=3 score=3.14/1.105=2.8416 -> keeps 3.
	toks := [u32(1), 2, 3]
	probs := [f32(1.0), 1.0, 0.14]

	kept_def, _ := dflash.ev_rowcost_trim(toks, probs, f32(0.0), f32(0.0))
	assert kept_def.len == 2

	kept_causal, _ := dflash.causal_confidence_trim(toks, probs, []f32{}, f32(0.0))
	assert kept_causal.len == 2

	kept_lower, _ := dflash.ev_rowcost_trim(toks, probs, f32(0.035), f32(0.0))
	assert kept_lower.len == 3
}
