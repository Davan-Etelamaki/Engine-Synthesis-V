// Scope: Homogeneous batch sampler detection and zero-allocation history packing.
// Targets: row_samplers_are_homogeneous and pack_row_sampler_histories.
// Invariants: exact layout packing across rows and backing buffer reuse when shrinking generation histories.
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
		rng_seed: 202
	}
	assert row_samplers_are_homogeneous([base, same_diff_hist])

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
