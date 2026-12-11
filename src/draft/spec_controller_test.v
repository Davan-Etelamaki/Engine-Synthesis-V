module draft

fn test_spec_controller_high_accept_stays_armed() {
	mut sc := new_spec_controller(8, true, true)
	assert sc.spec_armed

	// Establish plain decode baseline D ~ 10 ms.
	for _ in 0 .. 10 {
		sc.observe(.plain, 0, 0, 10.0)
	}
	// High acceptance on DFlash keeps speculation armed and selects wide draft.
	for _ in 0 .. 20 {
		sc.observe(.dflash, 6, 6, 13.5)
	}
	assert sc.spec_armed
	dec := sc.recommend(1, false, 0)
	assert dec.policy == .dflash
	assert dec.draft_width >= 4 && dec.draft_width <= 8
	assert dec.expected_tok_per_ms > (1.0 / sc.base_decode_ms)

	// MTP-only controller selects .mtp when armed.
	mut sc_mtp := new_spec_controller(6, false, true)
	for _ in 0 .. 15 {
		sc_mtp.observe(.mtp, 4, 4, 12.5)
	}
	dec_mtp := sc_mtp.recommend(1, false, 0)
	assert dec_mtp.policy == .mtp
	assert dec_mtp.draft_width >= 2 && dec_mtp.draft_width <= 6
}

fn test_spec_controller_low_accept_schmitt_trigger_and_probe_budget() {
	mut sc := new_spec_controller(8, false, true)
	for _ in 0 .. 5 {
		sc.observe(.plain, 0, 0, 10.0)
	}
	// Repeated zero-accept steps drop E_acc below 0.90 * e* -> Schmitt trigger disarms.
	for _ in 0 .. 25 {
		sc.observe(.mtp, 4, 0, 14.0)
	}
	assert !sc.spec_armed

	// Over 500 disarmed recommend calls, probe budget must stay <= 0.4% (<= 2 probes).
	mut probes := 0
	mut plains := 0
	for _ in 0 .. 500 {
		dec := sc.recommend(1, false, 0)
		if dec.policy == .plain {
			assert dec.draft_width == 0
			plains++
		} else {
			assert dec.policy == .mtp
			assert dec.draft_width == 1
			probes++
		}
	}
	assert probes == 2, 'expected exactly 2 probes in 500 steps (0.4%), got ${probes}'
	assert plains == 498

	// Recovery: observing high acceptance pushes E_acc >= 1.10 * e* -> re-arms.
	for _ in 0 .. 25 {
		sc.observe(.mtp, 4, 4, 12.0)
	}
	assert sc.spec_armed
	dec_rec := sc.recommend(1, false, 0)
	assert dec_rec.policy == .mtp
	assert dec_rec.draft_width >= 2
}

fn test_spec_controller_lookup_burst_and_plain_only() {
	mut sc := new_spec_controller(8, false, true)
	// Even when neural speculation is disarmed, a lookup match selects .lookup.
	for _ in 0 .. 25 {
		sc.observe(.mtp, 4, 0, 14.0)
	}
	assert !sc.spec_armed
	dec_l := sc.recommend(1, true, 24)
	assert dec_l.policy == .lookup
	assert dec_l.draft_width == 24
	assert dec_l.expected_tok_per_ms > (1.0 / sc.base_decode_ms)

	// No drafters and no lookup match -> .plain.
	mut sc_none := new_spec_controller(8, false, false)
	dec_p := sc_none.recommend(1, false, 0)
	assert dec_p.policy == .plain
	assert dec_p.draft_width == 0
}

fn test_replay_sam_sticky_follow_relock_and_burst() {
	mut sam := new_replay_sam(4096)
	mut corpus := []u32{cap: 320}
	for i in 0 .. 320 {
		corpus << u32(1000 + i)
	}
	sam.ingest(corpus)

	// 1. Cold hit with 4-token anchor corpus[16..20] -> proposes 24 tokens (corpus[20..44]).
	m1 := sam.match_sticky_follow(corpus[16..20], 64)
	assert m1.matched == 4
	assert m1.draft.len == 24
	assert m1.draft[0] == u32(1020)
	assert m1.draft[23] == u32(1043)
	assert sam.follow_streak == 1
	assert sam.follow_pos == 44

	// 2. Sticky continuation: tail is corpus[40..44] -> follow_streak == 2, still 24-token burst (44..68).
	m2 := sam.match_sticky_follow(corpus[40..44], 64)
	assert m2.draft.len == 24
	assert m2.draft[0] == u32(1044)
	assert m2.draft[23] == u32(1067)
	assert sam.follow_streak == 2
	assert sam.follow_pos == 68

	// 3. Sticky continuation #3: follow_streak == 3 -> ramps to 63-token copy-row burst (68..131).
	m3 := sam.match_sticky_follow(corpus[64..68], 64)
	assert m3.draft.len == 63
	assert m3.draft[0] == u32(1068)
	assert m3.draft[62] == u32(1130)
	assert sam.follow_streak == 3
	assert sam.follow_pos == 131

	// 4. Forward edit re-lock within +48: jump +20 tokens ahead to 151 (anchor 147..151).
	m4 := sam.match_sticky_follow(corpus[147..151], 64)
	assert m4.draft.len == 63
	assert m4.draft[0] == u32(1151)
	assert sam.follow_streak == 4
	assert sam.follow_pos == 214

	// 5. Backward edit re-lock within -48: jump -30 tokens back to 184 (anchor 180..184).
	m5 := sam.match_sticky_follow(corpus[180..184], 64)
	assert m5.draft.len == 63
	assert m5.draft[0] == u32(1184)
	assert sam.follow_streak == 5
	assert sam.follow_pos == 247

	// 6. Miss on unseen tokens resets follow_pos and follow_streak.
	miss := sam.match_sticky_follow([u32(99991), 99992, 99993, 99994], 64)
	assert miss.draft.len == 0
	assert sam.follow_pos == -1
	assert sam.follow_streak == 0
}

fn test_replay_sam_sticky_follow_appended_stream() {
	mut sam := new_replay_sam(4096)
	mut seq := []u32{cap: 160}
	for i in 0 .. 120 {
		seq << u32(2000 + i)
	}
	// Append a 6-token suffix matching offset 10..16 -> SAM hits at 16.
	for i in 10 .. 16 {
		seq << u32(2000 + i)
	}
	sam.ingest(seq)
	m1 := sam.match_sticky_follow(seq[seq.len - 6..], 32)
	assert m1.matched >= 6
	assert m1.draft.len == 24
	assert m1.draft[0] == u32(2016)
	assert sam.follow_streak == 1
	assert sam.follow_pos == 40
}
