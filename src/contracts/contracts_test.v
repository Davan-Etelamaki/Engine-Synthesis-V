module contracts

fn test_next_replay_ladder_width_full_range() {
	for cur in 0 .. 1024 {
		w := next_replay_ladder_width(cur, 1023)
		expected := if cur < 15 {
			15
		} else if cur < 31 {
			31
		} else if cur < 63 {
			63
		} else if cur < 127 {
			127
		} else if cur < 255 {
			255
		} else if cur < 511 {
			511
		} else {
			1023
		}
		assert w == expected
		assert w >= 1 && w <= 1023
	}
	// Clamping to max_tokens below ladder rung and above 1023.
	assert next_replay_ladder_width(0, 1) == 1
	assert next_replay_ladder_width(0, 8) == 8
	assert next_replay_ladder_width(15, 20) == 20
	assert next_replay_ladder_width(63, 100) == 100
	assert next_replay_ladder_width(200, 4096) == 255
	assert next_replay_ladder_width(255, 4096) == 511
	assert next_replay_ladder_width(511, 4096) == 1023
}

fn test_snap_replay_width_to_bucket() {
	// Exact bucket draft widths.
	for b in [7, 15, 31, 47, 63, 127, 255] {
		assert snap_replay_width_to_bucket(b, 256) == b
	}
	// Midpoint boundaries.
	assert snap_replay_width_to_bucket(1, 256) == 7
	assert snap_replay_width_to_bucket(11, 256) == 7
	assert snap_replay_width_to_bucket(12, 256) == 15
	assert snap_replay_width_to_bucket(23, 256) == 15
	assert snap_replay_width_to_bucket(24, 256) == 31
	assert snap_replay_width_to_bucket(39, 256) == 31
	assert snap_replay_width_to_bucket(40, 256) == 47
	assert snap_replay_width_to_bucket(55, 256) == 47
	assert snap_replay_width_to_bucket(56, 256) == 63
	assert snap_replay_width_to_bucket(95, 256) == 63
	assert snap_replay_width_to_bucket(96, 256) == 127
	assert snap_replay_width_to_bucket(191, 256) == 127
	assert snap_replay_width_to_bucket(192, 256) == 255
	assert snap_replay_width_to_bucket(383, 512) == 255
	assert snap_replay_width_to_bucket(384, 512) == 511
	assert snap_replay_width_to_bucket(512, 4096) == 511
	assert snap_replay_width_to_bucket(767, 1024) == 511
	assert snap_replay_width_to_bucket(768, 1024) == 1023
	assert snap_replay_width_to_bucket(1024, 4096) == 1023
	// Respects max_tokens cap.
	assert snap_replay_width_to_bucket(200, 100) == 63
	assert snap_replay_width_to_bucket(20, 20) == 15
	assert snap_replay_width_to_bucket(4, 4) == 4
	assert snap_replay_width_to_bucket(10, 5) == 5
	assert snap_replay_width_to_bucket(1, 1) == 1
}

fn test_dflash2_ring_slot_index() {
	// Standard offset: pos0=5040, eff_ctx=40, ring_cap=2048 -> start=5000, 5000 % 2048 = 904.
	assert dflash2_ring_slot_index(5040, 40, 0, 2048) == 904
	assert dflash2_ring_slot_index(5040, 40, 39, 2048) == 943
	// Wraparound across ring boundary: pos0=2060, eff_ctx=32, ring_cap=2048 -> start=2028.
	assert dflash2_ring_slot_index(2060, 32, 0, 2048) == 2028
	assert dflash2_ring_slot_index(2060, 32, 19, 2048) == 2047
	assert dflash2_ring_slot_index(2060, 32, 20, 2048) == 0
	assert dflash2_ring_slot_index(2060, 32, 31, 2048) == 11
	// Minimal ring capacity and zero start.
	assert dflash2_ring_slot_index(1, 1, 0, 1) == 0
	assert dflash2_ring_slot_index(16, 16, 5, 2048) == 5
}

fn test_clamp_dflash2_eff_ctx() {
	assert clamp_dflash2_eff_ctx(100, 200, 2048) == 100
	assert clamp_dflash2_eff_ctx(300, 200, 2048) == 200
	assert clamp_dflash2_eff_ctx(5000, 4096, 2048) == 2048
	assert clamp_dflash2_eff_ctx(0, 500, 2048) == 0
	assert clamp_dflash2_eff_ctx(500, 0, 2048) == 0
	assert clamp_dflash2_eff_ctx(500, 500, 1) == 1
}

fn test_effective_replay_cap_bound() {
	// Batch cap disabled or single row -> returns base_r.
	assert effective_replay_cap_bound(256, 8, 1, 4, false) == 256
	assert effective_replay_cap_bound(256, 8, 1, 1, true) == 256
	assert effective_replay_cap_bound(256, 8, 0, 4, true) == 256
	assert effective_replay_cap_bound(256, 8, 4, 4, true) == 256
	assert effective_replay_cap_bound(256, 8, 6, 4, true) == 256
	// Scaled down under active batch cap.
	assert effective_replay_cap_bound(256, 8, 1, 4, true) == 64
	assert effective_replay_cap_bound(256, 8, 3, 4, true) == 192
	// Floored at hybrid_h.
	assert effective_replay_cap_bound(32, 16, 1, 8, true) == 16
	assert effective_replay_cap_bound(16, 16, 1, 8, true) == 16
}

fn test_kv_page_index_bound() {
	assert kv_page_index_bound(0, 256) == 0
	assert kv_page_index_bound(255, 256) == 0
	assert kv_page_index_bound(256, 256) == 1
	assert kv_page_index_bound(511, 256) == 1
	assert kv_page_index_bound(512, 256) == 2
	assert kv_page_index_bound(42, 1) == 42
	assert kv_page_index_bound(100000000, 4096) == 24414
}

fn test_lm_head_chunk_rows() {
	assert lm_head_chunk_rows(256, 177) == 177
	assert lm_head_chunk_rows(79, 177) == 79
	assert lm_head_chunk_rows(177, 177) == 177
	assert lm_head_chunk_rows(1, 65536) == 1
	assert lm_head_chunk_rows(65536, 1) == 1
	assert lm_head_chunk_rows(65536, 65536) == 65536
}

fn test_template_extrap_contracts() {
	assert clamp_template_extrap_width(0, 255) == 0
	assert clamp_template_extrap_width(64, 255) == 64
	assert clamp_template_extrap_width(1024, 511) == 511
	assert clamp_template_extrap_width(1024, 1023) == 1023
	assert clamp_template_extrap_width(1024, 4096) == 1023
	assert clamp_template_extrap_width(128, 31) == 31
	assert template_digit_buf_bound(1, 0) == 1
	assert template_digit_buf_bound(2, 4) == 4
	assert template_digit_buf_bound(10, 2) == 10
	assert template_digit_buf_bound(20, 24) == 24
}
