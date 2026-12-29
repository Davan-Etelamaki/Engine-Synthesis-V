// Scope: Shared numerical and capacity boundary contracts across engine packages.
// Targets: replay ladder, DFlash2 ctx, KV pages, LM-head chunks, templates, Braid, SGF, Aqua, and NemoChonk bounds.
// Invariants: monotonic snapping, tier conservation, acyclic chains, non-negative offsets, and strict min/max bounds.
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

fn test_aqua_braid_sgf_contracts() {
	assert aqua_2bit_packed_bytes(0) == 0
	assert aqua_2bit_packed_bytes(1) == 1
	assert aqua_2bit_packed_bytes(4) == 1
	assert aqua_2bit_packed_bytes(5) == 2
	assert aqua_2bit_packed_bytes(128) == 32
	assert aqua_2bit_packed_bytes(65536) == 16384

	assert aqua_hybrid_chain_acyclic(0, 0, 1) == 0
	assert aqua_hybrid_chain_acyclic(7, 3, 64) == 4
	assert aqua_hybrid_chain_acyclic(1023, 0, 1024) == 1023

	assert braid_tier_split_conservation(0, 0, 0) == 0
	assert braid_tier_split_conservation(100, 30, 25) == 45
	assert braid_tier_split_conservation(65536, 32768, 32768) == 0

	assert braid_closed_form_split_valid(0, 0, 0) == 0
	assert braid_closed_form_split_valid(128, 64, 32) == 32
	assert braid_closed_form_split_valid(65536, 10000, 20000) == 35536

	assert sgf_frame_slot_bound(10, 50, 0) == 10
	assert sgf_frame_slot_bound(10, 50, 10) == 10
	assert sgf_frame_slot_bound(10, 50, 32) == 32
	assert sgf_frame_slot_bound(10, 50, 50) == 50
	assert sgf_frame_slot_bound(10, 50, 999) == 50

	assert sgf_layer_budget_bounds(0, 32, 1024) == 512
	assert sgf_layer_budget_bounds(7, 32, 1024) == 512
	assert sgf_layer_budget_bounds(8, 32, 1024) == 1024
	assert sgf_layer_budget_bounds(0, 32, 4) == 4
	assert sgf_layer_budget_bounds(0, 32, 6) == 4
	assert sgf_layer_budget_bounds(31, 32, 4096) == 4096
}

fn test_nemochonk_contracts() {
	assert nc_meta_cap_bound(1, 64) == 64
	assert nc_meta_cap_bound(6, 64) == 64
	assert nc_meta_cap_bound(64, 64) == 64
	assert nc_meta_cap_bound(128, 64) == 128
	assert nc_meta_cap_bound(65536, 1024) == 65536

	assert nc_verify_slot_offset_bound(0, 0, 1) == 0
	assert nc_verify_slot_offset_bound(0, 7, 1) == 7
	assert nc_verify_slot_offset_bound(3, 5, 6) == 29
	assert nc_verify_slot_offset_bound(4095, 7, 4096) == 32767

	assert nc_gdp_conv_s_bound(0) == 3
	assert nc_gdp_conv_s_bound(1) == 3
	assert nc_gdp_conv_s_bound(2) == 1
	assert nc_gdp_conv_s_bound(4) == 3
	assert nc_gdp_conv_s_bound(64) == 63
}

fn test_cidr_dto_and_eagle3_feature_mix_contracts() {
	// Empty and delimiter-only CSV inputs produce zero rules.
	empty := parse_cidr_list_dto('') or { panic('expected empty list: ${err}') }
	assert empty.len == 0
	blank := parse_cidr_list_dto('  ,  ') or { panic('expected empty list: ${err}') }
	assert blank.len == 0

	// IPv4 / IPv6 / mapped-IPv6 / bracketed / zone / bare / /0 CIDR parsing and host-bit masking.
	rules := parse_cidr_list_dto('10.1.2.3/8,192.0.2.5/0,127.0.0.1,2001:db8:abcd::1/35,::ffff:192.0.2.1/128,[::1]/128,fe80::1%eth0') or {
		panic('expected valid CIDR list: ${err}')
	}
	assert rules.len == 7
	assert !rules[0].is_v6 && rules[0].prefix == 8
	assert rules[0].mask == u32(0xff000000) && rules[0].network == u32(0x0a000000)
	assert !rules[1].is_v6 && rules[1].prefix == 0
	assert rules[1].mask == u32(0) && rules[1].network == u32(0)
	assert !rules[2].is_v6 && rules[2].prefix == 32
	assert rules[2].mask == u32(0xffffffff) && rules[2].network == u32(0x7f000001)
	assert rules[3].is_v6 && rules[3].prefix == 35
	assert rules[3].v6_bytes == [u8(0x20), 0x01, 0x0d, 0xb8, 0xa0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
		0, 0]!
	assert rules[4].is_v6 && rules[4].prefix == 128
	assert rules[4].v6_bytes == [u8(0), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 0xc0, 0x00,
		0x02, 0x01]!
	assert rules[5].is_v6 && rules[5].prefix == 128
	assert rules[5].v6_bytes == [u8(0), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]!
	assert rules[6].is_v6 && rules[6].prefix == 128
	assert rules[6].v6_bytes == [u8(0xfe), 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]!

	validate_cidr_list_csv('127.0.0.1/32, ::1/128') or { panic('expected valid CSV: ${err}') }
	for bad in ['not-a-cidr/99', '256.0.0.1/24', '2001:::1/64', '10.0.0.1/33', '10.0.0.1/abc',
		'1:2:3::4:5:6:7:8'] {
		mut rejected := false
		validate_cidr_list_csv(bad) or { rejected = true }
		assert rejected, 'expected invalid CIDR rejection for ${bad}'
	}

	// Eagle3FeatureMix layer-ID preservation, exact weighted fusion, and min-length truncation.
	mix := new_eagle3_feature_mix(2, 12, 24)
	assert mix.low_layer == 2 && mix.mid_layer == 12 && mix.high_layer == 24
	assert mix.fuse_hidden_f32([]f32{}, [f32(1.0)], [f32(1.0)]).len == 0
	fused := mix.fuse_hidden_f32([f32(10.0), 20.0, 30.0], [f32(10.0), 0.0], [f32(2.0), 4.0, 6.0])
	assert fused.len == 2
	d0 := fused[0] - f32(6.0)
	d1 := fused[1] - f32(6.0)
	assert (if d0 < 0 { -d0 } else { d0 }) < f32(1e-5)
	assert (if d1 < 0 { -d1 } else { d1 }) < f32(1e-5)
}

fn test_config_kv_recovery_port_helpers() {
	kp := KvPolicyConfig{
		sealkv_tail_pages: 4
	}
	assert kp.kv_policy_config().sealkv_tail_pages == 4
	assert (parse_ipv4_groups('192.0.2.1') or { panic(err) }) == [u8(192), 0, 2, 1]!
	v6 := parse_ipv6_bytes('2001:db8::1') or { panic(err) }
	assert v6[0] == 0x20 && v6[15] == 1
	cidr := parse_cidr_dto('192.0.2.0/24') or { panic(err) }
	assert cidr.prefix == 24
}
