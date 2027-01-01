module runtime

// Scope: SGF batch/row segment planning and state keying without GPU kernels.
// Targets: sgf_plan_segments, sgf_rerope_key, clear_sgf_slot_state host state.
// Invariants: multi-row prefill and bsz>=2 batches map every K row to its own
// slot's delta; inconsistent or ambiguous layouts fail closed (never silently
// rotate the wrong rows).

fn test_sgf_plan_segments_single_slot_multi_row() {
	segs := sgf_plan_segments(4, 6, 6, []i32{}, []i32{}, 12)!
	assert segs.len == 1
	assert segs[0].slot == 4
	assert segs[0].row_start == 0
	assert segs[0].row_count == 6
	assert segs[0].start_pos == 12
	// Explicit one-slot batch owns every row and uses positions[0].
	segs1 := sgf_plan_segments(4, 6, 6, [i32(9)], [i32(3)], 12)!
	assert segs1.len == 1
	assert segs1[0].slot == 9
	assert segs1[0].row_count == 6
	assert segs1[0].start_pos == 3
}

fn test_sgf_plan_segments_batch_slots() {
	// Coalesced batched prefill / decode batches: rows are batch-major, each
	// slot gets its own contiguous row window and its own start position.
	segs := sgf_plan_segments(0, 4, 2, [i32(3), i32(7)], [i32(10), 11, 20, 21], 10)!
	assert segs.len == 2
	assert segs[0].slot == 3 && segs[0].row_start == 0 && segs[0].row_count == 2 && segs[0].start_pos == 10
	assert segs[1].slot == 7 && segs[1].row_start == 2 && segs[1].row_count == 2 && segs[1].start_pos == 20
	// One-token-per-slot decode batch with per-slot positions.
	segs_dec := sgf_plan_segments(0, 3, 1, [i32(1), i32(2), i32(3)], [i32(5), 6, 7], 5)!
	assert segs_dec.len == 3
	for b in 0..3 {
		assert segs_dec[b].slot == b + 1
		assert segs_dec[b].row_start == b
		assert segs_dec[b].row_count == 1
		assert segs_dec[b].start_pos == 5 + b
	}
}

fn sgf_plan_fails(rows int, extra_tokens int, slots []i32) bool {
	_ := sgf_plan_segments(0, rows, extra_tokens, slots, []i32{}, 0) or { return true }
	return false
}

fn test_sgf_plan_segments_rejects_bad_layouts() {
	assert sgf_plan_fails(3, 2, [i32(1), i32(2)]), 'rows incompatible with bsz*extra_tokens must fail closed'
	assert sgf_plan_fails(2, 1, [i32(5), i32(5)]), 'duplicate slot ids in one batch must fail closed'
	empty := sgf_plan_segments(0, 0, 1, [i32(1)], []i32{}, 0)!
	assert empty.len == 0
}

fn test_sgf_clear_slot_state_matches_key_slot() {
	mut wl := Qwen4WeightLoader{
		arenas: &Qwen4Arenas{}
	}
	wl.aqua_state.sgf_last_pos[sgf_rerope_key(0, 2)] = 5
	wl.aqua_state.sgf_last_pos[sgf_rerope_key(3, 2)] = 9
	wl.aqua_state.sgf_last_pos[sgf_rerope_key(0, 11)] = 4
	wl.clear_sgf_slot_state(2)
	assert sgf_rerope_key(0, 2) !in wl.aqua_state.sgf_last_pos
	assert sgf_rerope_key(3, 2) !in wl.aqua_state.sgf_last_pos
	assert wl.aqua_state.sgf_last_pos[sgf_rerope_key(0, 11)] == 4
	wl.clear_sgf_slot_state(-1)
	assert wl.aqua_state.sgf_last_pos.len == 1
}

fn test_aqua_scratch_allocated() {
	assert !aqua_scratch_allocated(&AquaKvRuntimeState{
		scratch_allocs: 0
	})
	assert aqua_scratch_allocated(&AquaKvRuntimeState{
		scratch_allocs: 9
	})
}
