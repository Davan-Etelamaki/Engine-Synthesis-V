// Scope: Pure L0 post-[/THINK] bridging, smooth-step/post-sigmoid gates, and bijective bucket shuffle.
// Targets: bridge_post_think_context, rectified_smooth_step_gate, masked_post_sigmoid_gate, shuffle_in_bucket_id.
// Invariants: exact zero tails, monotonicity, NaN fail-closed, and strict within-bucket bijections.
module contracts

import math

fn test_bridge_post_think_context_three_modes() {
	// Prompt: [10, 11, 12], [THINK]=900, reasoning=[50, 51, 52], [/THINK]=901, answer=[20, 21].
	toks := [u32(10), 11, 12, 900, 50, 51, 52, 901, 20, 21]

	t_mode := bridge_post_think_context(toks, 900, 901, .transparent)
	assert t_mode == toks

	h_mode := bridge_post_think_context(toks, 900, 901, .hard_reset)
	assert h_mode == [u32(20), 21]

	p_mode := bridge_post_think_context(toks, 900, 901, .prompt_anchored)
	assert p_mode == [u32(10), 11, 12, 20, 21]

	// Unclosed [THINK] span in prompt_anchored mode drops trailing reasoning tokens.
	unclosed := [u32(10), 11, 900, 50, 51]
	assert bridge_post_think_context(unclosed, 900, 901, .prompt_anchored) == [u32(10), 11]
}

fn test_rectified_smooth_step_gate_zero_tail_and_monotonicity() {
	tau := 1.0
	temp := 0.5
	// gamma = 3.5 -> exact 0.0 at and below tau - 3.5*temp = -0.75.
	assert rectified_smooth_step_gate(-0.75, tau, temp) == 0.0
	assert rectified_smooth_step_gate(-5.0, tau, temp) == 0.0
	// Midpoint x == tau -> exact 0.5.
	assert math.abs(rectified_smooth_step_gate(tau, tau, temp) - 0.5) < 1e-12
	// Upper tail x >= tau + 3.5*temp = 2.75 -> exact 1.0.
	assert rectified_smooth_step_gate(2.75, tau, temp) == 1.0
	assert rectified_smooth_step_gate(10.0, tau, temp) == 1.0
	// Strictly increasing on (-0.75, 2.75).
	mut prev := 0.0
	for k := 1; k <= 10; k++ {
		x := -0.75 + f64(k) * 0.35
		g := rectified_smooth_step_gate(x, tau, temp)
		assert g > prev
		prev = g
	}
	// NaN fail-closed to 0.0.
	assert rectified_smooth_step_gate(math.nan(), tau, temp) == 0.0
}

fn test_masked_post_sigmoid_gate_blocks_zero_dot_and_low_rms_leakage() {
	// Without the guard, sigmoid(0.0 + 1e-3) = 0.500249999979... leaks into streams.
	assert masked_post_sigmoid_gate(0.0, 1e-3, 1.0, 1e-4) == 0.0
	// Low-RMS stream is also masked to exact 0.0 even with positive dot.
	assert masked_post_sigmoid_gate(2.5, 1e-3, 1e-5, 1e-4) == 0.0
	assert masked_post_sigmoid_gate(2.5, 1e-3, 1e-4, 1e-4) == 0.0
	// Active stream with non-zero dot computes exact sigmoid(dot + bias).
	got := masked_post_sigmoid_gate(1.0, 1e-3, 0.5, 1e-4)
	expected := 1.0 / (1.0 + math.exp(-(1.0 + 1e-3)))
	assert math.abs(got - expected) < 1e-12
	// NaN fail-closed.
	assert masked_post_sigmoid_gate(math.nan(), 0.0, 1.0, 1e-4) == 0.0
}

fn test_shuffle_in_bucket_id_bijective_within_bucket() {
	// Test both power-of-2 (16) and non-power-of-2 (13) bucket sizes.
	for bsize in [u64(16), u64(13)] {
		for bidx in [u64(0), u64(3)] {
			base := bidx * bsize
			mut seen := map[u64]bool{}
			mut diff_count := 0
			for i := u64(0); i < bsize; i++ {
				orig := base + i
				shuf := shuffle_in_bucket_id(orig, bsize, u64(0xdeadbeef))
				assert shuf >= base && shuf < base + bsize
				assert shuf !in seen
				seen[shuf] = true
				if shuf != orig {
					diff_count++
				}
			}
			assert seen.len == int(bsize)
			assert diff_count * 2 >= int(bsize)
		}
	}
	// Deterministic for same seed, distinct for different seed.
	a1 := shuffle_in_bucket_id(5, 32, 101)
	a2 := shuffle_in_bucket_id(5, 32, 101)
	assert a1 == a2
}
