// Scope: Homogeneous batch sampler detection, fast-path guards, chunked history packing, and tree GDN commit selection.
// Targets: row_samplers_are_homogeneous, pack_row_sampler_histories, pack_history_with_draft_prefix, fast-path guards, select_tree_gdn_commit_mode.
// Invariants: row_samplers bypass fast paths, chunked history matches unchunked per-row draft prefixes, tree GDN never silently no-ops.
module model

fn test_row_samplers_are_homogeneous_invariants() {
	assert !row_samplers_are_homogeneous([]RowSamplerSpec{})
	base := RowSamplerSpec{
		temperature: 1.0
		top_k: 20
		top_p: 0.95
		min_p: 0.0
		rep_penalty: 1.0
		freq_penalty: 0.0
		pres_penalty: 1.5
		history_tokens: [u32(10), 20]
		rng_seed: 101
	}
	same_diff_hist := RowSamplerSpec{
		temperature: 1.0
		top_k: 20
		top_p: 0.95
		min_p: 0.0
		rep_penalty: 1.0
		freq_penalty: 0.0
		pres_penalty: 1.5
		history_tokens: [u32(30), 40, 50]
		rng_seed: 101
	}
	assert row_samplers_are_homogeneous([base, same_diff_hist])
	assert !can_use_batch_homog_sampler([base, same_diff_hist])

	diff_seed := RowSamplerSpec{
		temperature: 1.0
		top_k: 20
		top_p: 0.95
		min_p: 0.0
		rep_penalty: 1.0
		freq_penalty: 0.0
		pres_penalty: 1.5
		history_tokens: [u32(30), 40, 50]
		rng_seed: 202
	}
	assert !row_samplers_are_homogeneous([base, diff_seed])
	assert !can_use_batch_homog_sampler([base, diff_seed])

	unseeded_a := RowSamplerSpec{
		temperature: 1.0
		top_k: 20
		top_p: 0.95
		rng_seed: 0
	}
	unseeded_b := RowSamplerSpec{
		temperature: 1.0
		top_k: 20
		top_p: 0.95
		rng_seed: 0
	}
	assert !can_use_batch_homog_sampler([unseeded_a, unseeded_b])

	greedy_a := RowSamplerSpec{
		temperature: 0.0
		rng_seed: 101
	}
	greedy_b := RowSamplerSpec{
		temperature: 0.0
		rng_seed: 101
	}
	assert can_use_batch_homog_sampler([greedy_a, greedy_b])

	diff_temp := RowSamplerSpec{
		temperature: 0.7
		top_k: 20
		top_p: 0.95
		pres_penalty: 1.5
	}
	assert !row_samplers_are_homogeneous([base, diff_temp])

	diff_pres := RowSamplerSpec{
		temperature: 1.0
		top_k: 20
		top_p: 0.95
		pres_penalty: 0.5
	}
	assert !row_samplers_are_homogeneous([base, diff_pres])
}

fn test_pack_row_sampler_histories_layout_and_zero_alloc_reuse() {
	mut h_buf := []i32{}
	mut l_buf := []i32{}
	rows := [
		RowSamplerSpec{
			history_tokens: [u32(11), 22]
			gen_history_tokens: [u32(99)]
		},
		RowSamplerSpec{
			history_tokens: [u32(33), 44, 55, 66]
			gen_history_tokens: [u32(88), 77]
		},
		RowSamplerSpec{
			history_tokens: []u32{}
			gen_history_tokens: []u32{}
		},
	]
	stride := pack_row_sampler_histories(rows, false, mut h_buf, mut l_buf)
	assert stride == 4
	assert l_buf[0] == 2
	assert l_buf[1] == 4
	assert l_buf[2] == 0
	assert h_buf[0] == 11 && h_buf[1] == 22
	assert h_buf[4] == 33 && h_buf[5] == 44 && h_buf[6] == 55 && h_buf[7] == 66

	// Reuse same backing buffer without reallocating when packing smaller gen histories
	ptr_before := h_buf.data
	gen_stride := pack_row_sampler_histories(rows, true, mut h_buf, mut l_buf)
	assert gen_stride == 2
	assert h_buf.data == ptr_before
	assert l_buf[0] == 1 && h_buf[0] == 99
	assert l_buf[1] == 2 && h_buf[2] == 88 && h_buf[3] == 77
	assert l_buf[2] == 0
}

fn test_fastpath_guards_reject_row_samplers() {
	assert can_use_screen_greedy_fastpath(false, 2, 2, 0.0, false, 0, 0, false, 0, 0, 0, true,
		true, 6, true)
	assert !can_use_screen_greedy_fastpath(false, 2, 2, 0.0, false, 0, 0, false, 2, 0, 0, true,
		true, 6, true)

	assert can_use_raw_f16_sample_fastpath(false, 1, 1, 1, 0.7, 16, 0.0, false, 0, 0, false, 0,
		0, 0, true)
	assert !can_use_raw_f16_sample_fastpath(false, 1, 1, 1, 0.7, 16, 0.0, false, 0, 0, false, 1,
		0, 0, true)
}

fn test_pack_history_chunked_vs_unchunked_parity() {
	hist := [u32(10), 20, 30]
	draft := [i32(100), 101, 102, 103]
	sample_rows := draft.len + 1
	mut h_full := []i32{}
	mut l_full := []i32{}
	s_full := pack_history_with_draft_prefix(hist, draft, true, 0, sample_rows, mut h_full, mut l_full)
	assert s_full == 7

	mut h_c0 := []i32{}
	mut l_c0 := []i32{}
	s_c0 := pack_history_with_draft_prefix(hist, draft, true, 0, 2, mut h_c0, mut l_c0)
	assert s_c0 == 4

	mut h_c1 := []i32{}
	mut l_c1 := []i32{}
	s_c1 := pack_history_with_draft_prefix(hist, draft, true, 2, 3, mut h_c1, mut l_c1)
	assert s_c1 == 7

	for r := 0; r < 2; r++ {
		assert l_c0[r] == l_full[r]
		for k := 0; k < int(l_full[r]); k++ {
			assert h_c0[r * s_c0 + k] == h_full[r * s_full + k]
		}
	}
	for r := 0; r < 3; r++ {
		gr := r + 2
		assert l_c1[r] == l_full[gr]
		for k := 0; k < int(l_full[gr]); k++ {
			assert h_c1[r * s_c1 + k] == h_full[gr * s_full + k]
		}
	}
}

fn test_tree_gdn_commit_mode_fail_closed() {
	assert select_tree_gdn_commit_mode(0, 3, false, false, false, [i32(0), 1, 2]) == .none
	assert select_tree_gdn_commit_mode(4, 0, false, false, false, []i32{}) == .none
	assert select_tree_gdn_commit_mode(4, 3, true, false, false, [i32(0), 2, 4]) == .proj_keep
	assert select_tree_gdn_commit_mode(4, 3, false, true, false, [i32(0), 1, 2]) == .deltalog
	assert select_tree_gdn_commit_mode(4, 3, false, false, true, [i32(0), 1, 2]) == .verify_ckpt_linear
	assert select_tree_gdn_commit_mode(4, 3, false, false, true, [i32(0), 2, 3]) == .unsupported_fail
	assert select_tree_gdn_commit_mode(4, 3, false, false, false, [i32(0), 1, 2]) == .unsupported_fail
	assert select_tree_gdn_commit_mode(4, gdn_max_verify_steps + 1, false, false, true, [
		i32(0),
		1,
		2,
		3,
		4,
		5,
		6,
		7,
		8,
		9,
		10,
		11,
		12,
		13,
		14,
		15,
		16,
	]) == .unsupported_fail
}
