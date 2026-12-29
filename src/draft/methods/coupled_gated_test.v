// Scope: Coupled gated speculative tree verification under greedy and stochastic sampling.
// Targets: supports_coupled_tree_verify and verify_tree_coupled_non_greedy.
// Invariants: exact greedy fallback behavior and lossless empirical marginal TVD against target distribution.
module methods

import math

fn test_supports_coupled_tree_verify() {
	assert supports_coupled_tree_verify(0.0, 0.0)
	assert supports_coupled_tree_verify(0.6, 0.6)
	assert supports_coupled_tree_verify(0.0, 0.3)
	assert !supports_coupled_tree_verify(-0.1, 0.0)
	assert !supports_coupled_tree_verify(0.6, -0.2)
}

fn test_verify_tree_coupled_non_greedy_fallback_greedy() {
	// Tree: root(0)->child1(tok=1, idx=1)->grandchild(tok=2, idx=3), root(0)->child2(tok=2, idx=2)
	tree_toks := [u32(0), 1, 2, 2]
	parent_idx := [i32(-1), 0, 0, 1]
	target_probs := [
		[0.1, 0.8, 0.1, 0.0], // root prefers tok 1 -> accepts idx 1
		[0.0, 0.1, 0.9, 0.0], // idx 1 prefers tok 2 -> accepts idx 3
		[0.9, 0.1, 0.0, 0.0],
		[0.0, 0.0, 0.1, 0.9], // idx 3 leaf -> bonus tok 3
	]
	res := verify_tree_coupled_non_greedy(tree_toks, parent_idx, target_probs, [][]f64{}, f32(0.0), 42, 0)
	assert !res.non_greedy
	assert res.path == [i32(0), 1, 3]
	assert res.accepted == [u32(1), 2]
	assert res.bonus == u32(3)
}

fn test_verify_tree_coupled_non_greedy_lossless_tvd() {
	// 1-step tree with 1 drafted child drawn from q; verify empirical marginal matches p (lossless).
	p := [0.15, 0.50, 0.25, 0.10]
	q := [0.40, 0.25, 0.25, 0.10]
	n_trials := 20000
	mut counts := [0, 0, 0, 0]
	for t := 0; t < n_trials; t++ {
		u_draft := uniform_open_unit(u64(0x123456789abcdef0), u64(t), 0)
		d_tok := sample_categorical(q, u_draft)
		tree_toks := [u32(0), u32(d_tok)]
		parent_idx := [i32(-1), 0]
		target_probs := [p, p]
		draft_probs := [q, q]
		res := verify_tree_coupled_non_greedy(tree_toks, parent_idx, target_probs, draft_probs, f32(0.7),
			u64(0xfeedfacecafebeef), u64(t))
		assert res.non_greedy
		emitted := if res.accepted.len > 0 { int(res.accepted[0]) } else { int(res.bonus) }
		counts[emitted]++
	}
	mut tvd := 0.0
	for i := 0; i < p.len; i++ {
		emp := f64(counts[i]) / f64(n_trials)
		tvd += math.abs(emp - p[i])
	}
	tvd *= 0.5
	assert tvd < 0.02, 'empirical TVD ${tvd} exceeded 0.02 under verify_tree_coupled_non_greedy'
}

fn test_sample_coupled_gumbel_empty_inputs() {
	idx, val := sample_coupled_gumbel([]f64{}, u64(42), u64(0))
	assert idx == -1 && val == -1e300
	idx_f, val_f := sample_coupled_gumbel_f32([]f32{}, f32(0.7), u64(42), u64(0))
	assert idx_f == -1 && val_f == -1e300
	idx_fg, val_fg := sample_coupled_gumbel_f32([]f32{}, f32(0.0), u64(42), u64(0))
	assert idx_fg == -1 && val_fg == -1e300
	idx_p, _ := sample_coupled_gumbel([-1.0, 0.0], u64(42), u64(0))
	assert idx_p >= 0 && idx_p < 2
}
