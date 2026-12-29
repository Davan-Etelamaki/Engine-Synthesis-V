// Draft replay bandit and sticky-follow tests: ladder/reset, 16-way dual
// suffix table, 5-bucket policy, 255-chunk ladder, DFlash2 resume, warm hit.
module integration

import config
import draft.control
import draft.replay
import draft.store as draft_store
import draft.template
import kv.core as kv_core
import scheduler.core as sched_core
import scheduler.policy

fn test_replay_bandit_ladder_no_teleport_and_match_len_cap() {
	cfg := replay.ReplayConfig{
		hybrid_tokens: 7
		max_tokens:    127
		gate_rounds:   1
		relax_veto:    true
		skip_mtp:      true
		batch_cap:     true
		ramp_cap:      true
		hyst:          true
		anchor_chunk:  true
	}
	mut b := replay.new_replay_bandit(cfg.hybrid_tokens)
	assert b.full_copy_streak == 0
	// Before any full accept: short match (<12) stays at hybrid_tokens (7), strong match (>=12) fast-starts at <=31 (never 127/255).
	assert b.target_width(cfg, 8, 1, 1) == 7
	assert b.target_width(cfg, 64, 1, 1) == 31

	// Even with gate_rounds == 0 (unarmed cold hit), initial width must stay <= 31 (never 127/255).
	cold_cfg := replay.ReplayConfig{
		hybrid_tokens: 7
		max_tokens:    127
		gate_rounds:   0
		anchor_chunk:  true
	}
	assert b.target_width(cold_cfg, 64, 1, 1) <= 31

	// First full accept (7/7): NO 7 -> 255 teleport; widens strictly to 15 with full_copy_streak == 1.
	b.observe(cfg, 7, 7)
	assert b.full_copy_streak == 1
	assert b.cap == 15 && b.width == 15
	assert b.target_width(cfg, 64, 1, 1) == 15

	// Subsequent confirmed full accepts widen strictly along {15, 31, 63, 127}.
	b.observe(cfg, 15, 15)
	assert b.full_copy_streak == 2 && b.cap == 31
	assert b.target_width(cfg, 64, 1, 1) == 31

	b.observe(cfg, 31, 31)
	assert b.full_copy_streak == 3 && b.cap == 63
	assert b.target_width(cfg, 64, 1, 1) == 63

	b.observe(cfg, 63, 63)
	assert b.full_copy_streak == 4 && b.cap == 127
	assert b.target_width(cfg, 64, 1, 1) == 127

	// Enforce width <= 4 * match_len snapped to exact graph buckets even when b.cap == 127.
	assert b.target_width(cfg, 7, 1, 1) == 31
	assert b.target_width(cfg, 10, 1, 1) == 47
	assert b.target_width(cfg, 16, 1, 1) == 63

	// Partial accept resets full_copy_streak to 0 and prevents widening above 31 on next check.
	b.observe(cfg, 63, 20)
	assert b.full_copy_streak == 0
	assert b.target_width(cfg, 64, 1, 1) <= 31
}

fn test_replay_bandit_zero_accept_and_non_replay_reset() {
	cfg := replay.ReplayConfig{
		hybrid_tokens: 7
		max_tokens:    127
		gate_rounds:   1
		hyst:          true
		anchor_chunk:  true
	}
	mut b := replay.new_replay_bandit(cfg.hybrid_tokens)
	b.observe(cfg, 7, 7)
	b.observe(cfg, 15, 15)
	b.observe(cfg, 31, 31)
	assert b.cap == 63 && b.full_copy_streak == 3

	// 0-accept immediately increments reject_streak, cuts cap to hybrid_tokens, and resets full_copy_streak.
	b.observe(cfg, 63, 0)
	assert b.reject_streak == 1
	assert b.cap == cfg.hybrid_tokens
	assert b.width == cfg.hybrid_tokens
	assert b.full_copy_streak == 0
	assert b.target_width(cfg, 64, 1, 1) == cfg.hybrid_tokens

	// Non-replay reset clears zombie cap and full_copy_streak immediately.
	mut b2 := replay.new_replay_bandit(cfg.hybrid_tokens)
	b2.observe(cfg, 7, 7)
	b2.observe(cfg, 15, 15)
	assert b2.cap == 31 && b2.full_copy_streak == 2
	b2.reset_non_replay(cfg.hybrid_tokens)
	assert b2.cap == cfg.hybrid_tokens
	assert b2.width == cfg.hybrid_tokens
	assert b2.replay_cap == cfg.hybrid_tokens
	assert b2.streak == 0
	assert b2.full_copy_streak == 0
	assert b2.replay_streak == 0

	// Zombie cap must NOT bypass MTP veto in merge_drafts.
	mut b_zombie := replay.new_replay_bandit(7)
	b_zombie.cap = 63
	b_zombie.streak = 0
	b_zombie.full_copy_streak = 0
	sam := [u32(10), 11, 12, 13, 14, 15, 16, 17]
	mtp_conflict := [u32(99), 98, 97]
	res := replay.merge_drafts(mtp_conflict, []u32{}, sam, replay.RowDraftState{
		cfg:                  cfg
		bandit:               b_zombie
		matched:              12
		replay_skip_mtp:      true
		suffix_policy_active: true
	})
	assert res.source == .mtp && !res.used_replay
}

fn test_suffix_index_dual_table_16way_longest_span_up_to_128() {
	mut si := replay.new_suffix_index(8)

	// Build a corpus where the same 8-token tail appears 10 times:
	// occurrence #0 has a full 128-token prefix match followed by continuation [9000..9007];
	// occurrences #1..#9 only share the last 8 tokens followed by decoys [8000+k..].
	mut base_span := []u32{cap: 128}
	for i in 0 .. 128 {
		base_span << u32(1000 + i)
	}
	mut toks := []u32{cap: 600}
	// Occurrence #0: full 128-token span + real continuation 9000..9007.
	toks << base_span
	for i in 0 .. 8 {
		toks << u32(9000 + i)
	}
	// Occurrences #1..#9: 9 more recent occurrences sharing only the last 8 tokens + decoys.
	for rep in 0 .. 9 {
		toks << u32(50000 + rep) // break backward match before the 8-token tail
		for i in 120 .. 128 {
			toks << base_span[i]
		}
		for i in 0 .. 8 {
			toks << u32(8000 + rep * 10 + i)
		}
	}
	// Current query tail: full 128-token span -> 16-way ring must pick occurrence #0 (matched == 128).
	toks << base_span
	m := si.match_fast(toks, 8)
	assert m.matched == 128, 'expected longest 128-token match across 16-way ring, got ${m.matched}'
	assert m.draft.len == 8
	for i in 0 .. 8 {
		assert m.draft[i] == u32(9000 + i)
	}

	// Short 3-gram table catches 6-token matches (>= min_match=6) below 8-gram length.
	mut si_short := replay.new_suffix_index(8)
	mut s_toks := []u32{cap: 40}
	for i in 0 .. 20 {
		s_toks << u32(200 + i)
	}
	// Repeat 6 tokens (indices 4..9) -> continuation is 210..213.
	for i in 4 .. 10 {
		s_toks << u32(200 + i)
	}
	m6 := si_short.match_fast(s_toks, 4)
	assert m6.matched == 6
	assert m6.draft == [u32(210), 211, 212, 213]

	// 5-token repeat (< min_match=6) must return empty match.
	mut si_miss := replay.new_suffix_index(8)
	mut s5 := []u32{cap: 30}
	for i in 0 .. 20 {
		s5 << u32(300 + i)
	}
	for i in 4 .. 9 {
		s5 << u32(300 + i)
	}
	m5 := si_miss.match_fast(s5, 4)
	assert m5.matched == 0 && m5.draft.len == 0
}

fn test_suffix_policy_5bucket_survival_and_margin() {
	assert replay.suffix_policy_bucket(0) == 0
	assert replay.suffix_policy_bucket(5) == 0
	assert replay.suffix_policy_bucket(6) == 1
	assert replay.suffix_policy_bucket(11) == 1
	assert replay.suffix_policy_bucket(12) == 2
	assert replay.suffix_policy_bucket(23) == 2
	assert replay.suffix_policy_bucket(24) == 3
	assert replay.suffix_policy_bucket(47) == 3
	assert replay.suffix_policy_bucket(48) == 4
	assert replay.suffix_policy_bucket(128) == 4

	mut sp := replay.new_suffix_policy()
	// Train bucket 4 (>=48) with high survival and bucket 1 (6..11) with repeated rejections.
	for _ in 0 .. 10 {
		sp.observe(64, 15, 15)
		sp.observe(8, 7, 0)
	}
	assert sp.survival_prob(64) > 0.90
	assert sp.survival_prob(8) < 0.30

	// Exact +3% margin check: suffix selected iff suffix_tps >= neural_tps * 1.03.
	rc := 0.05
	tps_64 := sp.expected_throughput(64, 15, rc)
	assert sp.should_select_suffix(64, 15, tps_64 / 1.04, rc)
	assert !sp.should_select_suffix(64, 15, tps_64 / 1.02, rc)

	// Wired through SpeculationController: poor suffix bucket loses to armed neural drafter,
	// strong suffix bucket wins.
	mut sc := control.new_spec_controller(8, true, true)
	for _ in 0 .. 15 {
		sc.observe_suffix(64, 15, 15)
		sc.observe_suffix(8, 7, 0)
	}
	assert sc.should_select_suffix(64, 15, 1)
	assert !sc.should_select_suffix(8, 7, 1)
}

fn test_sticky_follow_advances_strictly_by_accepted_length() {
	mut sam := replay.new_replay_sam(4096)
	mut corpus := []u32{cap: 160}
	for i in 0 .. 120 {
		corpus << u32(4000 + i)
	}
	// Append 8-token suffix matching offset 10..18 -> continuation starts at 18.
	for i in 10 .. 18 {
		corpus << u32(4000 + i)
	}
	sam.ingest(corpus)

	// Seed follow_pos via match_suffix_sam_tiled_seeded (unreachable before fix).
	sm := sam.match_suffix_sam_tiled_seeded(8, 24)
	assert sm.matched >= 8 && sm.draft.len == 24
	assert sam.follow_pos == 18 && sam.follow_base_pos == 18

	// Propose 24 tokens starting at 18, but only 5 are accepted -> cursor must advance to 23 (NOT 42).
	sam.commit_follow(5)
	assert sam.follow_pos == 23 && sam.follow_base_pos == 23

	// Next sticky follow from anchor ending at 23 (corpus[19..23]) hits directly at 23.
	m2 := sam.match_sticky_follow(corpus[19..23], 24)
	assert m2.draft.len == 24
	assert m2.draft[0] == u32(4023)
	assert sam.follow_base_pos == 23

	// Partial accept of 3 tokens advances follow_pos strictly to 26 (never overshoots to 47).
	sam.commit_follow(3)
	assert sam.follow_pos == 26

	// Zero accept resets sticky cursor cleanly.
	sam.commit_follow(0)
	assert sam.follow_pos == -1 && sam.follow_streak == 0
}

fn test_runtime_config_wide_verify_graph_bucket_and_replay_cap() {
	cfg := config.RuntimeConfig{}
	assert cfg.replay_max_tokens == 1023
	assert 256 in cfg.graph_buckets
	assert cfg.graph_buckets == [1, 2, 4, 6, 8, 16, 32, 48, 64, 128, 256]
	config.validate_config(cfg) or { assert false, 'default config failed validation: ${err}' }
}

fn test_replay_full_chunk_255_ladder_bucket_snap_veto_and_skip_mtp() {
	cfg := replay.ReplayConfig{
		hybrid_tokens: 7
		max_tokens:    255
		gate_rounds:   1
		relax_veto:    true
		skip_mtp:      true
		batch_cap:     true
		ramp_cap:      true
		hyst:          true
		anchor_chunk:  true
	}
	mut b := replay.new_replay_bandit(cfg.hybrid_tokens)
	// Cold hit with matched >= 16 starts directly at 31 (capped by eff_r).
	assert b.target_width(cfg, 16, 1, 1) == 31
	// Full-chunk 255 replay ladder: 15 -> 31 -> 63 -> 127 -> 255.
	b.observe(cfg, 7, 7)
	assert b.cap == 15 && b.target_width(cfg, 64, 1, 1) == 15
	b.observe(cfg, 15, 15)
	assert b.cap == 31 && b.target_width(cfg, 64, 1, 1) == 31
	b.observe(cfg, 31, 31)
	assert b.cap == 63 && b.target_width(cfg, 64, 1, 1) == 63
	b.observe(cfg, 63, 63)
	assert b.cap == 127 && b.target_width(cfg, 64, 1, 1) == 127
	b.observe(cfg, 127, 127)
	assert b.cap == 255 && b.target_width(cfg, 64, 1, 1) == 255

	// Bucket-snapping across {7, 15, 31, 47, 63, 127, 255}.
	assert b.target_width(cfg, 7, 1, 1) == 31
	assert b.target_width(cfg, 10, 1, 1) == 47
	assert b.target_width(cfg, 16, 1, 1) == 63
	assert b.target_width(cfg, 32, 1, 1) == 127
	assert b.target_width(cfg, 64, 1, 1) == 255

	// DFlash2 8-token non-veto at matched >= 24 (reject_streak == 0), token-0 at matched >= 12, and prefix-3 at matched < 12.
	mut b_veto := replay.new_replay_bandit(7)
	mtp8 := [u32(10), 11, 12, 99, 98, 97, 96, 95]
	replay8 := [u32(10), 11, 12, 13, 14, 15, 16, 17]
	replay_diff := [u32(50), 51, 52, 53, 54, 55, 56, 57]
	assert b_veto.mtp_agrees(cfg, mtp8, replay_diff, 24)
	assert !b_veto.mtp_agrees(cfg, mtp8, replay_diff, 16)
	assert b_veto.mtp_agrees(cfg, mtp8, replay8, 8)
	assert !b_veto.mtp_agrees(cfg, [u32(10), 11, 99, 13, 14, 15, 16, 17], replay8, 8)
	assert b_veto.mtp_agrees(cfg, [u32(10), 99, 98, 97], replay8, 12)
	assert !b_veto.mtp_agrees(cfg, [u32(99), 11, 12, 13], replay8, 12)
	b_veto.reject_streak = 1
	assert !b_veto.mtp_agrees(cfg, mtp8, replay_diff, 24)

	// Scheduler sets skip_mtp=true on ForwardVerifyInput during active verbatim replay (matched >= 16).
	scfg := config.RuntimeConfig{
		page_size:             16
		max_batch_size:        8
		max_seq_len:           512
		chunk_size:            128
		draft_mode:            'dflash'
		draft_tokens:          8
		mtp_draft_tokens:      7
		hybrid_tokens:         7
		replay_max_tokens:     255
		suffix_replay_enabled: true
		replay_skip_mtp:       true
		graph_buckets:         [1, 2, 4, 8, 16, 32, 48, 64, 128, 256]
	}
	mut cs := config.new_config_store(scfg)
	mut store := draft_store.new_mmap_store('', 1024)
	mut pt := kv_core.new_page_table(16, 128, true, true)
	mut sched := sched_core.new_scheduler(cs, &store, &pt)
	mut prompt := []u32{cap: 64}
	for i in 0 .. 24 {
		prompt << u32(1000 + i)
	}
	for i in 0 .. 16 {
		prompt << u32(2000 + i)
	}
	for i in 0 .. 18 {
		prompt << u32(1000 + i)
	}
	_ := sched.submit_request_at_with_cfg(sched_core.SubmitReq{
		prompt_tokens:  prompt
		max_new_tokens: 32
	}, -1, true, scfg) or { panic(err) }
	_ = sched.step_batch_with_cfg(&scfg) or { panic(err) }

	mut saw_skip_mtp := false
	mut saw_draft_len := 0
	skip_ptr := &saw_skip_mtp
	dlen_ptr := &saw_draft_len
	sched.set_forward_fn(fn [skip_ptr, dlen_ptr] (inp sched_core.ForwardVerifyInput) !sched_core.ForwardVerifyOutput {
		unsafe {
			*skip_ptr = inp.skip_mtp
			*dlen_ptr = inp.draft_tokens.len
		}
		return sched_core.ForwardVerifyOutput{
			accepted_count: inp.draft_tokens.len
			next_token:     u32(1024)
			finished:       false
		}
	})
	_ = sched.step_batch_with_cfg(&scfg) or { panic(err) }
	assert saw_draft_len > 0
	assert saw_skip_mtp
	sched.clear_forward_fn()

	// Batched c=2..8 speculative verify: 2 non-replay lanes with last_mtp_tokens batch together (capped to 7).
	mut cs2 := config.new_config_store(scfg)
	mut store2 := draft_store.new_mmap_store('', 1024)
	mut pt2 := kv_core.new_page_table(16, 128, true, true)
	mut sched2 := sched_core.new_scheduler(cs2, &store2, &pt2)
	for lane in 0 .. 2 {
		base := u32(3000 + lane * 100)
		_ := sched2.submit_request_at_with_cfg(sched_core.SubmitReq{
			prompt_tokens:  [base, base + 1, base + 2, base + 3]
			max_new_tokens: 32
		}, -1, true, scfg) or { panic(err) }
	}
	for _ in 0 .. 4 {
		_ = sched2.step_batch_with_cfg(&scfg) or { panic(err) }
		if sched2.jobs[0].is_generating && sched2.jobs[1].is_generating {
			break
		}
	}
	sched2.jobs[0].last_mtp_tokens = [u32(1), 2, 3, 4, 5, 6, 7, 8, 9]
	sched2.jobs[1].last_mtp_tokens = [u32(11), 12, 13, 14]
	mut b_len := 0
	mut b_d0 := 0
	mut b_d1 := 0
	blen_p := &b_len
	bd0_p := &b_d0
	bd1_p := &b_d1
	sched2.set_forward_batch_fn(fn [blen_p, bd0_p, bd1_p] (inps []sched_core.ForwardVerifyInput) ![]sched_core.ForwardVerifyOutput {
		unsafe {
			*blen_p = inps.len
			if inps.len >= 2 {
				*bd0_p = inps[0].draft_tokens.len
				*bd1_p = inps[1].draft_tokens.len
			}
		}
		mut out := []sched_core.ForwardVerifyOutput{cap: inps.len}
		for _ in inps {
			out << sched_core.ForwardVerifyOutput{
				accepted_count: 0
				next_token:     u32(42)
				finished:       false
			}
		}
		return out
	})
	_ = sched2.step_batch_with_cfg(&scfg) or { panic(err) }
	assert b_len == 2
	assert b_d0 == 0
	assert b_d1 == 0
	sched2.clear_forward_batch_fn()
}

fn test_dflash2_resumes_immediately_after_replay_burst_ends() {
	scfg := config.RuntimeConfig{
		page_size:             256
		max_batch_size:        4
		max_seq_len:           1024
		chunk_size:            256
		draft_mode:            'dflash'
		draft_tokens:          8
		mtp_draft_tokens:      7
		hybrid_tokens:         7
		replay_max_tokens:     255
		suffix_replay_enabled: true
		replay_skip_mtp:       true
		graph_buckets:         [1, 2, 4, 8, 16, 32, 64, 128, 256]
	}
	mut cs := config.new_config_store(scfg)
	mut store := draft_store.new_mmap_store('', 1024)
	mut pt := kv_core.new_page_table(16, 256, true, true)
	mut sched := sched_core.new_scheduler(cs, &store, &pt)

	mut prompt := []u32{cap: 80}
	for i in 0 .. 32 {
		prompt << u32(1000 + i)
	}
	for i in 0 .. 16 {
		prompt << u32(2000 + i)
	}
	for i in 0 .. 20 {
		prompt << u32(1000 + i)
	}
	_ := sched.submit_request_at_with_cfg(sched_core.SubmitReq{
		prompt_tokens:  prompt
		max_new_tokens: 64
	}, -1, true, scfg) or { panic(err) }
	_ = sched.step_batch_with_cfg(&scfg) or { panic(err) }

	// Step 1: replay hits and accepts -> skip_mtp == true, returns empty mtp_tokens.
	mut step_no := 0
	mut skip_hist := []bool{}
	mut draft_hist := []int{}
	step_p := &step_no
	skip_p := &skip_hist
	draft_p := &draft_hist
	sched.set_forward_fn(fn [step_p, skip_p, draft_p] (inp sched_core.ForwardVerifyInput) !sched_core.ForwardVerifyOutput {
		s := unsafe { *step_p }
		unsafe {
			*step_p = s + 1
			(*skip_p) << inp.skip_mtp
			(*draft_p) << inp.draft_tokens.len
		}
		if s == 0 {
			// Replay burst accepts fully and advances into novel tokens.
			return sched_core.ForwardVerifyOutput{
				accepted_count: inp.draft_tokens.len
				next_token:     u32(9001)
				mtp_tokens:     []u32{}
				finished:       false
			}
		}
		// Subsequent non-replay steps: DFlash2 MUST NOT be skipped and must produce fresh drafts!
		return sched_core.ForwardVerifyOutput{
			accepted_count: inp.draft_tokens.len
			next_token:     u32(9002 + s)
			mtp_tokens:     [u32(9100 + s), u32(9101 + s), u32(9102 + s), u32(9103 + s)]
			finished:       false
		}
	})
	_ = sched.step_batch_with_cfg(&scfg) or { panic(err) }
	_ = sched.step_batch_with_cfg(&scfg) or { panic(err) }
	_ = sched.step_batch_with_cfg(&scfg) or { panic(err) }
	sched.clear_forward_fn()

	assert skip_hist.len == 3
	assert skip_hist[0] == true // Step 0 used replay -> skipped DFlash2
	assert skip_hist[1] == false // Step 1 missed replay -> MUST NOT skip DFlash2!
	assert skip_hist[2] == false // Step 2 runs DFlash2 drafts
	assert draft_hist[2] == 4 // DFlash2 resumed with 4 draft tokens!
}

fn test_sticky_relock_survives_merge_with_mtp_guard() {
	cfg := replay.ReplayConfig{
		hybrid_tokens: 7
		max_tokens:    255
		gate_rounds:   1
		skip_mtp:      true
		anchor_chunk:  true
		hyst:          true
	}
	mut b := replay.new_replay_bandit(7)
	b.observe(cfg, 31, 31) // arm bandit
	sam_cand := []u32{len: 63, init: u32(500 + index)}
	mtp_agree := [u32(500), 501, 502, 503]
	mtp_disagree := [u32(999), 998, 997, 996]

	st_ok := replay.RowDraftState{
		bandit:               b
		cfg:                  cfg
		matched:              4 // 4-token sticky +/-96 edit re-lock (< hybrid_tokens=7)
		n_replay_rows:        1
		total_rows:           1
		suffix_policy_active: true
		sticky_relock_active: true
	}
	m_ok := replay.merge_drafts(mtp_agree, []u32{}, sam_cand, st_ok)
	assert m_ok.used_replay
	assert m_ok.tokens.len >= 7

	// When MTP disagrees on a short 4-token sticky re-lock, replay is vetoed cleanly.
	m_veto := replay.merge_drafts(mtp_disagree, []u32{}, sam_cand, st_ok)
	assert !m_veto.used_replay
}

fn test_warm_prefix_hit_reserved_pages_preserves_drafting() {
	scfg := config.RuntimeConfig{
		page_size:             256
		max_batch_size:        4
		max_seq_len:           8192
		chunk_size:            256
		draft_mode:            'dflash'
		draft_tokens:          8
		mtp_draft_tokens:      7
		hybrid_tokens:         7
		replay_max_tokens:     255
		suffix_replay_enabled: true
		replay_skip_mtp:       true
		graph_buckets:         [1, 2, 4, 8, 16, 32, 64, 128, 256]
	}
	budget := policy.compute_request_context_budget(policy.RequestBudgetInput{
		prompt_tokens:        2953
		cached_prefix_tokens: 2816
		max_tokens:           1200
		draft_tokens:         8
		page_size:            256
		model_max_seq_len:    8192
	})
	// Budget reserves only uncached tail + output pages (7 pages = 1792 < 2953).
	assert budget.reserved_pages * 256 < 2953

	mut cs := config.new_config_store(scfg)
	mut store := draft_store.new_mmap_store('', 1024)
	mut pt := kv_core.new_page_table(64, 256, true, true)
	mut sched := sched_core.new_scheduler(cs, &store, &pt)
	mut prompt := []u32{cap: 64}
	for i in 0 .. 64 {
		prompt << u32(4000 + i)
	}
	_ := sched.submit_request_at_with_cfg(sched_core.SubmitReq{
		prompt_tokens:      prompt
		max_new_tokens:     1200
		reserved_pages:     budget.reserved_pages
		max_context_tokens: budget.max_context_tokens
	}, -1, true, scfg) or { panic(err) }
	// Simulate warm Radix prefix-cache hit: prefix_synced_len=2816, seq_len=2953, ready to generate.
	sched.jobs[0].prompt_left = 0
	sched.jobs[0].is_generating = true
	sched.jobs[0].prefix_synced_len = 2816
	sched.jobs[0].seq_len = 2953
	sched.jobs[0].last_mtp_tokens = [u32(7001), 7002, 7003, 7004, 7005, 7006, 7007]

	mut seen_draft := 0
	seen_p := &seen_draft
	sched.set_forward_fn(fn [seen_p] (inp sched_core.ForwardVerifyInput) !sched_core.ForwardVerifyOutput {
		unsafe {
			*seen_p = inp.draft_tokens.len
		}
		return sched_core.ForwardVerifyOutput{
			accepted_count: inp.draft_tokens.len
			next_token:     u32(7008)
			finished:       false
		}
	})
	_ = sched.step_batch_with_cfg(&scfg) or { panic(err) }
	sched.clear_forward_fn()
	assert seen_draft == 7
}

fn test_scheduler_template_extrapolator_live_dispatch() {
	scfg := config.RuntimeConfig{
		page_size:             256
		max_batch_size:        4
		max_seq_len:           4096
		chunk_size:            256
		draft_mode:            'dflash'
		draft_tokens:          8
		mtp_draft_tokens:      7
		hybrid_tokens:         7
		replay_max_tokens:     511
		suffix_replay_enabled: true
	}
	mut store := draft_store.new_mmap_store('', 1024)
	mut pt := kv_core.new_page_table(64, 256, true, true)
	mut cs := config.new_config_store(scfg)
	mut sched := sched_core.new_scheduler(cs, &store, &pt)
	mut vstrs := []string{len: 64, init: ''}
	for d in 0 .. 10 {
		vstrs[15 + d] = ('0'[0] + u8(d)).ascii_str()
	}
	vstrs[10] = '\n'
	vstrs[11] = '-'
	vstrs[12] = '#'
	vstrs[30] = '  <rect x="'
	vstrs[31] = '" y="'
	vstrs[32] = '" width="'
	vstrs[33] = '" height="'
	vstrs[34] = '"/>'
	dmap := template.build_digit_vocab_map_from_vocab_strs(vstrs)
	assert dmap.ready
	sched.set_digit_vocab_map(dmap)

	// 3 repeating <rect> lines with x=10, 20, 30 -> predicts x=40, 50, ...
	mut prompt := []u32{}
	for x_tens in [1, 2, 3] {
		prompt << [u32(30), u32(15 + x_tens), u32(15), u32(31), u32(16), u32(15), u32(32), u32(19),
			u32(15), u32(33), u32(17), u32(15), u32(34), u32(10)]
	}
	_ := sched.submit_request_at_with_cfg(sched_core.SubmitReq{
		prompt_tokens:  prompt
		max_new_tokens: 256
	}, -1, true, scfg) or { panic(err) }
	sched.jobs[0].prompt_left = 0
	sched.jobs[0].is_generating = true
	sched.jobs[0].seq_len = prompt.len
	// DFlash agrees on opening skeleton tokens [30, 19] ('  <rect x="4')
	sched.jobs[0].last_mtp_tokens = [u32(30), u32(19), u32(15), u32(31), u32(16), u32(15), u32(32)]

	mut seen_draft := 0
	seen_p := &seen_draft
	sched.set_forward_fn(fn [seen_p] (inp sched_core.ForwardVerifyInput) !sched_core.ForwardVerifyOutput {
		unsafe {
			*seen_p = inp.draft_tokens.len
		}
		return sched_core.ForwardVerifyOutput{
			accepted_count: inp.draft_tokens.len
			next_token:     u32(30)
			finished:       false
		}
	})
	_ = sched.step_batch_with_cfg(&scfg) or { panic(err) }
	sched.clear_forward_fn()
	assert seen_draft >= 14
	assert sched.template_hits == 1
	assert sched.jobs[0].tpl_extrap.streak == 1
}
