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
	mut corpus := []u32{cap: 640}
	for i in 0 .. 640 {
		corpus << u32(1000 + i)
	}
	sam.ingest(corpus)

	// 1. Cold hit with 4-token anchor corpus[16..20] -> proposes up to 63 tokens (corpus[20..83]).
	m1 := sam.match_sticky_follow(corpus[16..20], 255)
	assert m1.matched == 4
	assert m1.draft.len == 63
	assert m1.draft[0] == u32(1020)
	assert m1.draft[62] == u32(1082)
	assert sam.follow_streak == 1
	assert sam.follow_pos == 83

	// 2. Sticky continuation #2: follow_streak == 2 -> 63-token burst (83..146).
	m2 := sam.match_sticky_follow(corpus[79..83], 255)
	assert m2.draft.len == 63
	assert m2.draft[0] == u32(1083)
	assert m2.draft[62] == u32(1145)
	assert sam.follow_streak == 2
	assert sam.follow_pos == 146

	// 3. Sticky continuation #3: follow_streak == 3 -> ramps to 127-token copy-row burst (146..273).
	m3 := sam.match_sticky_follow(corpus[142..146], 255)
	assert m3.draft.len == 127
	assert m3.draft[0] == u32(1146)
	assert m3.draft[126] == u32(1272)
	assert sam.follow_streak == 3
	assert sam.follow_pos == 273

	// 4. Sticky continuation #4: follow_streak == 4 -> ramps to 255-token copy-row burst (273..528).
	m4 := sam.match_sticky_follow(corpus[269..273], 255)
	assert m4.draft.len == 255
	assert m4.draft[0] == u32(1273)
	assert m4.draft[254] == u32(1527)
	assert sam.follow_streak == 4
	assert sam.follow_pos == 528

	// 5. Forward edit re-lock within +96: jump +60 tokens ahead to 588 (anchor 584..588).
	m5 := sam.match_sticky_follow(corpus[584..588], 64)
	assert m5.draft.len == 52
	assert m5.draft[0] == u32(1588)
	assert sam.follow_streak == 5
	assert sam.follow_pos == 640

	// 6. Backward edit re-lock within -96: jump -80 tokens back to 560 (anchor 556..560).
	m6 := sam.match_sticky_follow(corpus[556..560], 64)
	assert m6.draft.len == 64
	assert m6.draft[0] == u32(1560)
	assert sam.follow_streak == 6
	assert sam.follow_pos == 624

	// 7. Miss on unseen tokens resets follow_pos and follow_streak.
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
	assert m1.draft.len == 32
	assert m1.draft[0] == u32(2016)
	assert sam.follow_streak == 1
	assert sam.follow_pos == 48
}
