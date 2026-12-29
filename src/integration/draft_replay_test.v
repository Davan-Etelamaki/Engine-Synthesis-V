// Draft replay core tests: EV draft width, replay SAM, suffix match,
// priority/veto merge, adaptive K, PLE cache, MTP split, tree verify, offline.
module integration

import draft.control
import draft.methods
import draft.replay
import loader.ple
import math
import scheduler.core

fn test_ev_draft_controller_optimal_width_floor() {
	mut ev := replay.new_ev_draft_controller(16, true)
	assert ev.optimal_width(0) == 0
	assert ev.optimal_width(-4) == 0
	w_default := ev.optimal_width(16)
	assert w_default >= 1 && w_default <= 16

	// Even under 0% acceptance and expensive draft steps, floor stays >= 1.
	ev.observe_latency(2.0, 5.0)
	for _ in 0 .. 25 {
		ev.observe_accept(8, 0)
	}
	assert ev.optimal_width(8) == 1
	assert ev.optimal_width(1) == 1

	// High acceptance + cheap draft expands width, still clamped by depth_trials.len.
	mut ev_hi := replay.new_ev_draft_controller(16, true)
	ev_hi.observe_latency(12.0, 0.1)
	for _ in 0 .. 25 {
		ev_hi.observe_accept(16, 16)
	}
	w_hi := ev_hi.optimal_width(64)
	assert w_hi > 1 && w_hi <= 16
}

fn test_replay_sam_exact_suffix_and_bounded_width() {
	mut sam := replay.new_replay_sam(4096)
	mut seq := []u32{cap: 128}
	for i in 0 .. 96 {
		seq << u32(100 + i)
	}
	// Repeat a 16-token suffix from offset 20..35; continuation must be 36..51.
	for i in 20 .. 36 {
		seq << u32(100 + i)
	}
	sam.ingest(seq)
	sm, _ := sam.match_suffix_sam_with_pos(8, 16, false)
	assert sm.matched >= 16
	assert sm.draft.len == 16
	for i in 0 .. 16 {
		assert sm.draft[i] == u32(136 + i)
	}

	// Rewind truncates history cleanly and preserves exact suffix replay.
	sam.rewind_to(seq[..108])
	sm_rw, _ := sam.match_suffix_sam_with_pos(8, 8, false)
	assert sm_rw.matched >= 12
	assert sm_rw.draft.len == 8
	assert sm_rw.draft[0] == u32(132)

	// Simulate a 128-token replay ramp with ReplayBandit: width & total proposals stay bounded.
	cfg := replay.ReplayConfig{
		hybrid_tokens: 8
		max_tokens:    256
		gate_rounds:   1
		ramp_cap:      true
		batch_cap:     true
	}
	mut b := replay.new_replay_bandit(cfg.hybrid_tokens)
	mut accepted_total := 0
	mut proposed_total := 0
	for accepted_total < 128 {
		w := b.target_width(cfg, 16, 1, 1)
		assert w >= cfg.hybrid_tokens && w <= cfg.max_tokens
		rem := 128 - accepted_total
		step_acc := if w < rem { w } else { rem }
		proposed_total += w
		accepted_total += step_acc
		b.observe(cfg, w, step_acc)
	}
	assert proposed_total <= 512, '128-token replay proposals exploded: ${proposed_total}'

	// Batch-cap scales width down when only a subset of rows are replaying.
	w_batch := b.target_width(cfg, 16, 1, 8)
	assert w_batch <= cfg.max_tokens / 8 && w_batch >= cfg.hybrid_tokens

	// Partial accept resets streak and backs off width.
	b.observe(cfg, 64, 4)
	assert b.streak == 0
	assert b.width == 32
	assert b.cap == 32
}

fn test_replay_sam_periodic_tiling() {
	mut sam := replay.new_replay_sam(4096)
	mut period := []u32{cap: 12}
	for i in 0 .. 12 {
		period << u32(700 + i)
	}
	mut seq := []u32{cap: 24}
	seq << period
	seq << period
	sam.ingest(seq)

	sm, _ := sam.match_suffix_sam_with_pos(8, 48, true)
	assert sm.matched >= 12, 'expected matched >= 12, got ${sm.matched}'
	assert sm.draft.len == 48, 'expected 48 periodically tiled tokens, got ${sm.draft.len}'
	for i in 0 .. 48 {
		assert sm.draft[i] == period[i % 12], 'mismatch at tiled index ${i}: got ${sm.draft[i]}, want ${period[i % 12]}'
	}
}

fn test_suffix_index_match_fast() {
	mut si := replay.new_suffix_index(8)
	mut toks := []u32{cap: 40}
	for i in 0 .. 24 {
		toks << u32(500 + i)
	}
	// Repeat tokens 4..11 at the end -> continuation is 12..17.
	for i in 4 .. 12 {
		toks << u32(500 + i)
	}
	m := si.match_fast(toks, 6)
	assert m.matched >= 8
	assert m.draft.len == 6
	for i in 0 .. 6 {
		assert m.draft[i] == u32(512 + i)
	}

	// Unseen suffix returns empty match.
	mut unique := []u32{cap: 20}
	for i in 0 .. 20 {
		unique << u32(9000 + i)
	}
	mut si2 := replay.new_suffix_index(8)
	miss := si2.match_fast(unique, 6)
	assert miss.matched == 0
	assert miss.draft.len == 0
}

fn test_merge_drafts_priority_and_veto() {
	cfg := replay.ReplayConfig{
		hybrid_tokens: 8
		max_tokens:    64
		gate_rounds:   1
		relax_veto:    true
		skip_mtp:      true
	}
	sam := [u32(10), 11, 12, 13, 14, 15, 16, 17, 18, 19]
	mtp_agree := [u32(10), 11, 12]
	mtp_conflict := [u32(99), 98, 97]
	gs_ride := [u32(99), 98, 97, 96, 95]

	// 1a. Veto restored: matched == 12 with full_copy_streak == 0 and conflicting MTP -> replay vetoed.
	r1_veto := replay.merge_drafts(mtp_conflict, gs_ride, sam, replay.RowDraftState{
		cfg:     cfg
		bandit:  replay.new_replay_bandit(8)
		matched: 12
	})
	assert r1_veto.source == .gs_mtp_ride && !r1_veto.used_replay

	// 1b. Replay SAM skips MTP only when empirical SuffixPolicy is active with full_copy_streak >= 1.
	mut b_confirmed := replay.new_replay_bandit(8)
	b_confirmed.observe(cfg, 8, 8)
	assert b_confirmed.full_copy_streak == 1
	r1 := replay.merge_drafts(mtp_conflict, gs_ride, sam, replay.RowDraftState{
		cfg:                  cfg
		bandit:               b_confirmed
		matched:              16
		replay_skip_mtp:      true
		suffix_policy_active: true
	})
	assert r1.source == .replay && r1.used_replay && r1.tokens.len == sam.len

	// 2. Veto: matched == 8 (< 16), streak == 0, MTP disagrees -> replay vetoed, falls to GS-MTP-ride.
	r2 := replay.merge_drafts(mtp_conflict, gs_ride, sam, replay.RowDraftState{
		cfg:             cfg
		bandit:          replay.new_replay_bandit(8)
		matched:         8
		gs_mtp_ride:     true
		replay_skip_mtp: true
	})
	assert r2.source == .gs_mtp_ride && !r2.used_replay && r2.used_gs_ride
	assert r2.tokens == gs_ride

	// 3. Relaxed veto: matched == 8, streak >= 1, skip_mtp == false -> first-token agreement suffices.
	mut b_streak := replay.new_replay_bandit(8)
	b_streak.streak = 1
	r3 := replay.merge_drafts([u32(10), 77, 88], []u32{}, sam, replay.RowDraftState{
		cfg:             cfg
		bandit:          b_streak
		matched:         8
		replay_skip_mtp: false
	})
	assert r3.source == .replay && r3.used_replay

	// 4. MTP standalone when no replay and GS does not match MTP head.
	r4 := replay.merge_drafts(mtp_agree, gs_ride, []u32{}, replay.RowDraftState{
		cfg:         cfg
		gs_mtp_ride: true
		gs_union:    false
	})
	assert r4.source == .mtp && r4.used_mtp && r4.tokens == mtp_agree

	// 5. N-gram fallback when MTP and SAM are empty.
	r5 := replay.merge_drafts([]u32{}, gs_ride, []u32{}, replay.RowDraftState{
		cfg: cfg
	})
	assert r5.source == .ngram && r5.used_ngram && r5.tokens == gs_ride

	// 6. All empty -> .none.
	r6 := replay.merge_drafts([]u32{}, []u32{}, []u32{}, replay.RowDraftState{
		cfg: cfg
	})
	assert r6.source == .none && r6.tokens.len == 0 && !r6.mtp_agreed
}

fn test_adaptive_draft_k_low_and_high_acceptance() {
	// Low-acceptance stream (~20%): accepts 1 token every 5th step, 0 otherwise -> ramps down to K=1..2.
	mut j_low := core.Job{
		id: 1
	}
	assert j_low.recommend_adapt_k(0) == 0
	for step := 0; step < 30; step++ {
		k := j_low.recommend_adapt_k(8)
		assert k >= 1 && k <= 8
		acc := if step % 5 == 0 { 1 } else { 0 }
		j_low.observe_adapt_k(k, acc, 8)
	}
	k_low := j_low.recommend_adapt_k(8)
	assert k_low >= 1 && k_low <= 2, 'low-acceptance stream should ramp down to K=1..2, got ${k_low}'
	assert j_low.adapt_k_target == k_low

	// High-acceptance stream (~90%+): accepts full draft on 9/10 steps -> probes and ramps up to K=6..8.
	mut j_hi := core.Job{
		id: 2
	}
	for step := 0; step < 60; step++ {
		k := j_hi.recommend_adapt_k(8)
		assert k >= 1 && k <= 8
		acc := if step % 15 == 14 && k > 1 { k - 1 } else { k }
		j_hi.observe_adapt_k(k, acc, 8)
	}
	k_hi := j_hi.recommend_adapt_k(8)
	assert k_hi >= 6 && k_hi <= 8, 'high-acceptance stream should ramp up to K=6..8, got ${k_hi}'
	assert j_hi.adapt_k_target == k_hi

	// Probe trigger: after 3 consecutive full accepts at a lower K, recommends min(max_k, best_k + 1).
	mut j_probe := core.Job{
		id: 3
	}
	base_k := j_probe.recommend_adapt_k(8)
	j_probe.adapt_full_streak = 3
	probed_k := j_probe.recommend_adapt_k(8)
	expected_probe := if base_k < 8 { base_k + 1 } else { 8 }
	assert probed_k == expected_probe
}

fn test_ple_4way_bf16_hot_cache_conflict_elimination() {
	// Construct an in-memory raw_bf16 PleTable with 2 sets x 4 ways (cap=8) backed by a
	// synthetic mmap buffer, and verify 4 distinct rows mapping to the SAME set all hit
	// without evicting one another.
	head_dim := 4
	copy_bytes := head_dim * 2
	num_rows := 64
	mut backing := []u8{len: num_rows * copy_bytes}
	for r := 0; r < num_rows; r++ {
		for d := 0; d < head_dim; d++ {
			val := u16(r * 10 + d + 1)
			off := r * copy_bytes + d * 2
			backing[off] = u8(val & 0xFF)
			backing[off + 1] = u8((val >> 8) & 0xFF)
		}
	}
	mut pt := ple.PleTable{
		metadata_loaded: true
		raw_bf16:        true
		num_heads:       4
		head_dim:        head_dim
		row_words:       head_dim
		row_bytes:       copy_bytes
		rows_per_shard:  i64(num_rows)
		total_rows:      i64(num_rows)
		shards:          [
			ple.PleShardLoc{
				name:      'shard_0'
				offset:    0
				length:    u64(backing.len)
				num_rows:  i64(num_rows)
				row_words: head_dim
			},
		]
		mmap_ptr:        backing.data
		mmap_len:        u64(backing.len)
		bf16_hot_cap:    8
		bf16_hot_sets:   2
		bf16_hot_shift:  63
		bf16_hot_tags:   []i64{len: 8, init: i64(-1)}
		bf16_hot_data:   []u8{len: 8 * copy_bytes}
		bf16_hot_next:   []u8{len: 2}
	}
	// Find 4 row IDs that hash to the exact same set (set 0).
	mut same_set := []i64{cap: 4}
	for r := i64(0); r < i64(num_rows) && same_set.len < 4; r++ {
		if int((u64(r) * u64(0x9e3779b97f4a7c15)) >> u64(63)) == 0 {
			same_set << r
		}
	}
	assert same_set.len == 4
	mut dst := []u16{len: 4 * head_dim}
	// Cold pass: all 4 miss and populate the 4 ways of set 0.
	pt.ple_stage_raw_bf16_range(same_set, unsafe { &u16(dst.data) }) or {
		assert false, 'cold stage failed: ${err}'
	}
	assert pt.hot_hits == 0
	for i, r in same_set {
		for d := 0; d < head_dim; d++ {
			assert dst[i * head_dim + d] == u16(int(r) * 10 + d + 1)
		}
	}
	// Warm pass: all 4 rows in the same set MUST hit (impossible on 1-way direct-mapped).
	dst = []u16{len: 4 * head_dim}
	pt.ple_stage_raw_bf16_range(same_set, unsafe { &u16(dst.data) }) or {
		assert false, 'warm stage failed: ${err}'
	}
	assert pt.hot_hits == 4, 'expected 4 hot hits on 4-way set, got ${pt.hot_hits}'
	for i, r in same_set {
		for d := 0; d < head_dim; d++ {
			assert dst[i * head_dim + d] == u16(int(r) * 10 + d + 1)
		}
	}
}

fn test_d6_03_mtp_verify_split_and_deferred_dflash_priming() {
	mut sc := control.new_spec_controller(8, true, true)

	// 1. MTP KV-only prefill + bridge-only single-row finish invariants across all accepted_len 0..draft_len.
	for acc in 0 .. 9 {
		plan := control.plan_mtp_verify_split(128, 8, acc, sc.mtp_draft_cost_ms)
		assert !plan.is_noop
		assert plan.kv_only_rows == acc
		assert plan.bridge_rows == 1
		assert plan.kv_only_rows + plan.bridge_rows == acc + 1
		assert plan.bridge_pos == 128 + acc
		assert plan.skip_lm_head_kv == (acc > 0)
		assert plan.run_lm_head_bridge
		assert plan.saved_lm_head_rows == acc
		assert math.abs(plan.saved_ms - f64(acc) * sc.mtp_draft_cost_ms) < 1e-12
	}

	// Adversarial boundary clamping: draft_len=0 -> noop; negative base_pos -> 0; acc > draft_len -> draft_len.
	noop := control.plan_mtp_verify_split(10, 0, 3, sc.mtp_draft_cost_ms)
	assert noop.is_noop && noop.kv_only_rows == 0 && noop.bridge_rows == 0
	clamped := control.plan_mtp_verify_split(-5, 4, 99, sc.mtp_draft_cost_ms)
	assert clamped.base_pos == 0 && clamped.accepted_len == 4 && clamped.bridge_pos == 4

	// 2. Deferred host-parked DFlash prefill priming queue wired into SpeculationController.
	sc.dflash_prime_queue = control.new_dflash_prime_queue(4, 1024)
	assert sc.park_dflash_prefill(1, 512, 4, 400, 0xaaaa, 10, 1)
	assert sc.park_dflash_prefill(2, 512, 4, 400, 0xbbbb, 20, 5)
	assert sc.dflash_prime_queue.parked_bytes == 800

	// Parking a 3rd entry of 400 bytes exceeds 1024 -> evicts lowest priority (slot 1, prio=1).
	assert sc.park_dflash_prefill(3, 512, 4, 400, 0xcccc, 30, 3)
	assert sc.dflash_prime_queue.evictions == 1
	assert sc.dflash_prime_queue.status_of(1) == .idle
	assert sc.dflash_prime_queue.status_of(2) == .parked
	assert sc.dflash_prime_queue.status_of(3) == .parked
	assert sc.dflash_prime_queue.parked_bytes == 800

	// Sabotage: oversized single entry rejected.
	assert !sc.park_dflash_prefill(4, 512, 4, 2048, 0xdddd, 40, 10)

	// Sabotage: mismatched context hash invalidates and evicts entry 3.
	if _ := sc.claim_dflash_prime(3, 0xdeadbeef) {
		assert false, 'mismatched context_hash must not claim prime'
	}
	assert sc.dflash_prime_queue.status_of(3) == .idle
	assert sc.dflash_prime_queue.parked_bytes == 400

	// Valid armed claim + complete transitions parked -> priming -> primed and releases host bytes.
	claimed := sc.claim_dflash_prime(2, 0xbbbb) or {
		assert false, 'expected valid claim for slot 2'
		return
	}
	assert claimed.slot_id == 2 && claimed.status == .priming
	assert sc.complete_dflash_prime(2)
	assert sc.dflash_prime_queue.status_of(2) == .primed
	assert sc.dflash_prime_queue.parked_bytes == 0
	assert sc.dflash_prime_queue.primes_done == 1

	// Disarmed controller refuses to claim deferred DFlash primes.
	sc.spec_armed = false
	assert sc.park_dflash_prefill(5, 256, 4, 200, 0x5555, 50, 2)
	if _ := sc.claim_dflash_prime(5, 0x5555) {
		assert false, 'disarmed controller must not claim DFlash prime'
	}
}

fn test_d6_04_lookup_edit_splice_pld_graft_and_tri_union() {
	eos := [u32(2)]
	mut corpus := []u32{cap: 120}
	mut route_hints := []u16{cap: 120}
	for i in 0 .. 100 {
		corpus << u32(1000 + i)
		route_hints << u16((i % 8) + 1)
	}

	// 1. Intra-step drafter-edit splicing: exact, +6 forward edit, -5 backward edit, out-of-window miss.
	exact := replay.splice_edit_lookup(corpus, corpus[16..20], 20, 4, 16, 8, 4, eos)
	assert !exact.spliced && exact.edit_delta == 0 && exact.bypass_gpu_drafter
	assert exact.tokens == corpus[20..28]

	fwd := replay.splice_edit_lookup(corpus, corpus[22..26], 20, 4, 16, 8, 4, eos)
	assert fwd.spliced && fwd.edit_delta == 6 && fwd.spliced_from_pos == 26 && fwd.bypass_gpu_drafter
	assert fwd.tokens == corpus[26..34]

	bwd := replay.splice_edit_lookup(corpus, corpus[11..15], 20, 4, 16, 8, 4, eos)
	assert bwd.spliced && bwd.edit_delta == -5 && bwd.spliced_from_pos == 15 && bwd.bypass_gpu_drafter
	assert bwd.tokens == corpus[15..23]

	miss := replay.splice_edit_lookup(corpus, corpus[60..64], 20, 4, 16, 8, 4, eos)
	assert miss.tokens.len == 0 && !miss.bypass_gpu_drafter

	// 2. PLD suffix leaf-grafting onto neural draft spine + MoE route-replay hints.
	mut sam := replay.new_replay_sam(4096)
	sam.ingest(corpus)
	// Context ends at corpus[36..38], neural spine proposes corpus[38..40] -> graft extends with corpus[40..44].
	grafted := replay.graft_pld_leaves(corpus[36..38], corpus[38..40], mut sam, route_hints, 6, eos)
	assert grafted.grafted
	assert grafted.neural_len == 2 && grafted.grafted_len == 4
	assert grafted.tokens == corpus[38..44]
	assert grafted.moe_route_hints.len == grafted.tokens.len
	// Verify exact MoE route hints carried from corpus indices 40..44.
	for i in 0 .. 4 {
		assert grafted.moe_route_hints[2 + i] == route_hints[40 + i]
	}

	// 3. Pluggable tri-proposer union wired into SpeculationController.recommend_with_union.
	mut sc := control.new_spec_controller(8, true, true)
	cfg := replay.TriUnionConfig{
		max_width:        8
		bypass_threshold: 4
		min_confidence:   0.3
		eos_tokens:       eos
	}
	// Strong suffix hit (>= 4) bypasses neural GPU drafter -> policy == .lookup.
	dec_byp, u_byp := sc.recommend_with_union(1, replay.DraftCandidate{
		kind:       .neural
		tokens:     [u32(10), 11]
		confidence: 0.9
	}, replay.DraftCandidate{
		kind:       .suffix
		tokens:     [u32(50), 51, 52, 53, 54]
		confidence: 0.9
	}, replay.DraftCandidate{}, cfg)
	assert u_byp.bypass_gpu_drafter && u_byp.used_suffix && !u_byp.used_neural
	assert dec_byp.policy == .lookup && dec_byp.draft_width == 5

	// Complementary union: short suffix agrees on neural spine and extends + session extends further.
	_, u_uni := sc.recommend_with_union(1, replay.DraftCandidate{
		kind:       .neural
		tokens:     [u32(10), 11]
		confidence: 0.9
	}, replay.DraftCandidate{
		kind:       .suffix
		tokens:     [u32(10), 11, 12]
		confidence: 0.8
	}, replay.DraftCandidate{
		kind:       .session
		tokens:     [u32(10), 11, 12, 13, 14]
		confidence: 0.8
	}, cfg)
	assert !u_uni.bypass_gpu_drafter && u_uni.used_neural && u_uni.used_suffix && u_uni.used_session
	assert u_uni.tokens == [u32(10), 11, 12, 13, 14]

	// Sabotage: low-confidence suffix (< min_confidence) must be ignored.
	_, u_low := sc.recommend_with_union(1, replay.DraftCandidate{
		kind:       .neural
		tokens:     [u32(70), 71]
		confidence: 0.9
	}, replay.DraftCandidate{
		kind:       .suffix
		tokens:     [u32(99), 98, 97, 96, 95]
		confidence: 0.1
	}, replay.DraftCandidate{}, cfg)
	assert !u_low.bypass_gpu_drafter && u_low.tokens == [u32(70), 71]
}

fn test_d6_05_gdn_replay_ring_shortlist_and_radix_topk_proof() {
	// 1. Single-block GDN speculative replay ring: exact conv-window rollback & prefix-cache migration.
	mut ring := replay.new_gdn_replay_ring(32)
	for p in 0 .. 6 {
		assert ring.push_spec_step(p, u32(100 + p), f32(p + 1) * 0.5)
	}
	assert ring.commit_up_to(2)
	win_at_2 := ring.slots[2].conv_window

	// Rollback to pos 2: conv_state must match pos 2 bit-for-bit, and speculative slots 3..5 invalidated.
	assert ring.rollback_to(2)
	assert ring.head_pos == 2
	assert ring.conv_state == win_at_2
	assert !ring.slots[3].valid && !ring.slots[4].valid && !ring.slots[5].valid

	// Prefix-cache migration: shift prefix from old=2 to new=10 under epoch=2.
	migrated := ring.migrate_prefix_cache(2, 10, 2)
	assert migrated == 3 // positions 0,1,2 -> 8,9,10
	assert ring.epoch == 2 && ring.head_pos == 10 && ring.committed_pos == 10
	assert ring.slots[10].valid && ring.slots[10].migrated && ring.slots[10].conv_window == win_at_2
	// Sabotage: migration with non-increasing epoch must be rejected.
	assert ring.migrate_prefix_cache(10, 12, 2) == 0

	// 2. Embedded static + dynamic context draft shortlist bijection & no-static-eviction invariant.
	mut base := []u32{cap: 64}
	for i in 0 .. 64 {
		base << u32(i)
	}
	mut sl := replay.new_dynamic_draft_shortlist(base, 64, 32)
	assert sl.len() == 64
	// Ingest 80 unseen dynamic tokens (triggers 48 dynamic evictions, 0 static evictions).
	mut dyn := []u32{cap: 80}
	for i in 0 .. 80 {
		dyn << u32(5000 + i)
	}
	sl.ingest_context_tokens(dyn)
	assert sl.len() == 96 // 64 static + 32 dynamic cap
	assert sl.evictions == 48
	// Invariant: EVERY static ID remains present with exact bijection.
	for i in 0 .. 64 {
		sid := sl.to_short_id(u32(i))
		assert sid == i
		fid := sl.to_full_id(sid) or {
			assert false, 'missing static id'
			return
		}
		assert fid == u32(i)
	}

	// 3. 4-stage multi-CTA radix Top-K 1024 exact equivalence proof vs brute-force sort.
	n := 2048
	mut scores := []f32{len: n}
	mut ids := []u32{len: n}
	mut state := u64(0x123456789abcdef0)
	for i in 0 .. n {
		state = state * 6364136223846793005 + 1442695040888963407
		ids[i] = u32(i)
		if i == 17 || i == 999 {
			scores[i] = f32(math.nan())
		} else if i == 42 || i == 43 {
			scores[i] = f32(3.5) // exact tie test
		} else if i == 100 {
			scores[i] = f32(-0.0)
		} else if i == 101 {
			scores[i] = f32(0.0)
		} else {
			// Span negative and positive scores in [-50.0, +50.0].
			raw_i := i32(state >> 32)
			scores[i] = f32(raw_i) / f32(42949672.0)
		}
	}
	// Brute-force oracle sort.
	mut oracle := []replay.ScoredToken{len: n}
	for i in 0 .. n {
		oracle[i] = replay.ScoredToken{
			id:    ids[i]
			score: scores[i]
		}
	}
	oracle.sort_with_compare(fn (a &replay.ScoredToken, b &replay.ScoredToken) int {
		ka := replay.f32_to_sortable_u32(a.score)
		kb := replay.f32_to_sortable_u32(b.score)
		if ka > kb {
			return -1
		}
		if ka < kb {
			return 1
		}
		if a.id < b.id {
			return -1
		}
		if a.id > b.id {
			return 1
		}
		return 0
	})

	for ctas in [1, 4, 8, 16] {
		got := replay.radix_topk_1024_4stage(scores, ids, 1024, ctas)
		assert got.len == 1024
		for j in 0 .. 1024 {
			assert got[j].id == oracle[j].id, 'radix Top-K mismatch at cta=${ctas} idx=${j}: got id=${got[j].id}, want id=${oracle[j].id}'
			assert replay.f32_to_sortable_u32(got[j].score) == replay.f32_to_sortable_u32(oracle[j].score)
		}
		// Sabotage check: NaNs (ids 17 and 999) must never appear in top-1024.
		for item in got {
			assert item.id != 17 && item.id != 999
		}
	}
}

fn test_d6_06_coupled_gumbel_penalty_ring_and_lossless_gated_verify() {
	// 1. Coupled Gumbel-max sampling: identical distributions couple 100%, mismatched couple >= sum min(p,q).
	p := [0.40, 0.30, 0.20, 0.08, 0.02]
	q := [0.25, 0.35, 0.15, 0.20, 0.05]
	mut log_p := []f64{len: p.len}
	mut log_q := []f64{len: q.len}
	mut overlap := 0.0
	for i in 0 .. p.len {
		log_p[i] = math.log(p[i])
		log_q[i] = math.log(q[i])
		overlap += if p[i] < q[i] { p[i] } else { q[i] }
	}
	mut same_eq := 0
	mut same_pq := 0
	trials := 2000
	for pos in 0 .. trials {
		tp, _ := methods.sample_coupled_gumbel(log_p, 0xabcdef, u64(pos))
		tp2, _ := methods.sample_coupled_gumbel(log_p, 0xabcdef, u64(pos))
		tq, _ := methods.sample_coupled_gumbel(log_q, 0xabcdef, u64(pos))
		if tp == tp2 {
			same_eq++
		}
		if tp == tq {
			same_pq++
		}
	}
	assert same_eq == trials
	empirical_couple := f64(same_pq) / f64(trials)
	assert empirical_couple >= overlap - 0.04, 'Gumbel coupling rate ${empirical_couple} below overlap ${overlap}'

	// 2. Mirrored 4096 penalty ring: exact mirror + rollback isolation + capacity wraparound.
	mut mpr := methods.new_mirrored_penalty_ring(4)
	mpr.commit_push(1)
	mpr.commit_push(2)
	mpr.spec_push(1)
	mpr.spec_push(3)
	assert mpr.effective_count(1) == 2 && mpr.effective_count(3) == 1
	pen := mpr.apply_penalties([2.0, 2.0, 2.0, 2.0], 1.5, 0.1, 0.2)
	assert pen[1] < pen[2] // token 1 has count 2 > token 2 count 1

	// Rollback restores committed counts with zero pollution.
	mpr.spec_rollback()
	assert mpr.effective_count(1) == 1 && mpr.effective_count(3) == 0

	// Commit + wraparound (cap=4): pushing 3 more tokens evicts oldest token 1.
	mpr.spec_push(4)
	mpr.spec_push(5)
	mpr.spec_push(6)
	mpr.spec_commit(3)
	assert mpr.effective_count(1) == 0 && mpr.effective_count(6) == 1

	// 3. Mathematical Losslessness Proof for Gated Speculative Verification:
	//    For EVERY gate probability g in [0, 1] and EVERY token v, |P_out(v) - p(v)| < 1e-12.
	for g in [0.0, 0.35, 0.70, 1.0] {
		out_dist := methods.exact_marginal_output_dist(p, q, g)
		for v in 0 .. p.len {
			err := math.abs(out_dist[v] - p[v])
			assert err < 1e-12, 'lossless target measure violated at g=${g} v=${v}: err=${err}'
		}
	}

	// Sabotage proof: if residual naively falls back to q instead of max(0, p-q)/Z, TV distance is large (> 0.05).
	_, z := methods.exact_residual_probs(p, q)
	mut sabotaged_tv := 0.0
	for v in 0 .. p.len {
		acc_mass := if p[v] < q[v] { p[v] } else { q[v] }
		bad_out := acc_mass + z * q[v]
		sabotaged_tv += 0.5 * math.abs(bad_out - p[v])
	}
	assert sabotaged_tv > 0.05, 'sabotage control failed to show bias: tv=${sabotaged_tv}'

	// Wire check through SpeculationController.verify_gated_step & spec_prob gate.
	sc := control.new_spec_controller(8, true, true)
	vr_ok := sc.verify_gated_step(p, q, 0, 0.5, 0.01, 0.5)
	assert vr_ok.gate_passed && vr_ok.accepted && vr_ok.emitted_token == 0
	// Token 4 has p/q = 0.02/0.05 = 0.4 < 0.8 -> gate closes and falls back to exact target p.
	vr_gated := sc.verify_gated_step(p, q, 4, 0.8, 0.01, 0.05)
	assert !vr_gated.gate_passed && !vr_gated.accepted && vr_gated.emitted_token == 0

	// 4. Prefix-only rescue: salvages contiguous passing prefix [0..2) when position 2 fails.
	rescued := methods.prefix_only_rescue([u32(10), 20, 30, 40], [0.9, 0.8, 0.2, 0.95], 0.5)
	assert rescued.rescued_tokens == [u32(10), 20]
	assert rescued.rescued_len == 2 && rescued.dropped_len == 2 && !rescued.full_pass
	assert rescued.rescued_len + rescued.dropped_len == 4
}

fn test_d6_07_drafter_registry_and_best_first_tree_verify() {
	// 1. DrafterRegistry wired into SpeculationController.
	mut sc := control.new_spec_controller(8, false, true)
	sc.drafter_registry.register(control.DrafterProfile{
		kind:          .dfly2_cross_qsa
		name:          'dfly2'
		kv_bytes:      0
		static_graph:  true
		supports_tree: false
		max_width:     8
		cost_ms:       0.12
		enabled:       true
		accept_ema:    0.85
	})
	sc.drafter_registry.register(control.DrafterProfile{
		kind:          .dspine_code_bridge
		name:          'dspine_tree'
		kv_bytes:      0
		static_graph:  false
		supports_tree: true
		max_width:     8
		cost_ms:       0.30
		enabled:       true
		accept_ema:    0.78
	})
	best_any := sc.recommend_from_registry(false) or {
		assert false, 'expected registry selection'
		return
	}
	assert best_any.kind == .dfly2_cross_qsa
	best_tree := sc.recommend_from_registry(true) or {
		assert false, 'expected tree-capable drafter'
		return
	}
	assert best_tree.kind == .dspine_code_bridge && best_tree.supports_tree

	// 2. DFly2 zero-KV Cross-QSA static-graph drafter invariant.
	df2_cfg := control.Dfly2CrossQsaConfig{
		tap_layers: [4, 12, 20, 28]
	}
	plan := control.dfly2_plan_step(df2_cfg, 5, 2)
	assert plan.valid && plan.bucket_width == 8 && plan.kv_bytes == 0 && plan.tap_count == 4
	// Sabotage: zero_kv=false rejected.
	bad_plan := control.dfly2_plan_step(control.Dfly2CrossQsaConfig{ zero_kv: false }, 4, 1)
	assert !bad_plan.valid

	// 3. DSpark chained Markov RNN drafter confidence decay & halt.
	mut ds := control.new_dspark_markov_state(6, 0.30)
	ds.set_transition(1, 2, 0.8) // cum = 0.80 >= 0.30
	ds.set_transition(2, 3, 0.5) // cum = 0.40 >= 0.30
	ds.set_transition(3, 4, 0.5) // cum = 0.20 < 0.30 -> halt!
	ds_toks, ds_confs := ds.chain_step(1, 6)
	assert ds_toks == [u32(2), 3]
	assert ds_confs.len == 2 && math.abs(f64(ds_confs[1]) - 0.40) < 1e-5

	// 4. DSpine code-bridge + Best-First TreeGenerator wired into SmartTreeController + tree verification.
	stc := replay.new_smart_tree_controller(true)
	edges := [
		replay.TreeCandidateEdge{ parent_idx: 0, token_id: 100, cond_prob: 0.55, is_code_bridge: false },
		replay.TreeCandidateEdge{ parent_idx: 0, token_id: 200, cond_prob: 0.40, is_code_bridge: true }, // boosted above 0.55!
		replay.TreeCandidateEdge{ parent_idx: 1, token_id: 201, cond_prob: 0.90, is_code_bridge: false },
		replay.TreeCandidateEdge{ parent_idx: 2, token_id: 101, cond_prob: 0.90, is_code_bridge: false },
	]
	tree := stc.expand_best_first(1, edges, 1, 5, 3, 0.25)
	assert tree.nodes.len == 5
	// Code-bridge token 200 was expanded first (node idx 1), normal token 100 second (node idx 2).
	assert tree.nodes[1].token_id == 200 && tree.nodes[1].is_code_bridge
	assert tree.nodes[2].token_id == 100

	// Target chooses branch 200 -> 201 -> bonus 999 (tree verify accepts 2 tokens + bonus).
	mut preds := [u32(200), 201, 101, 888, 888]
	for ni, nd in tree.nodes {
		if nd.token_id == 201 {
			preds[ni] = 999
		}
	}
	tv := control.verify_draft_tree(tree, preds)
	assert tv.accepted_tokens == [u32(200), 201]
	assert tv.accepted_len == 2 && tv.bonus_token == 999

	// 5. LiLiCorr online calibrator learns positive logit-margin correlation.
	mut lc := control.new_lilicorr_calibrator(0.15)
	for _ in 0 .. 40 {
		lc.observe(2.0, true)
		lc.observe(-2.0, false)
	}
	assert lc.predict_accept_prob(2.0) > 0.80
	assert lc.predict_accept_prob(-2.0) < 0.20

	// 6. EAGLE3 d2t vocab mapper round-trip & bounds guard.
	e3 := control.new_eagle3_d2t_mapper(1000, [10, 50, 998, -5])
	t0 := e3.draft_to_target(0) or {
		assert false, 'expected valid mapping for draft 0'
		return
	}
	assert t0 == 10 && e3.target_to_draft(10) == 0
	t1 := e3.draft_to_target(1) or {
		assert false, 'expected valid mapping for draft 1'
		return
	}
	assert t1 == 51 && e3.target_to_draft(51) == 1
	// Out-of-bounds mappings (2 + 998 == 1000 >= vocab, 3 - 5 < 0) return none.
	if _ := e3.draft_to_target(2) {
		assert false, 'out-of-bounds upper d2t must return none'
	}
	if _ := e3.draft_to_target(3) {
		assert false, 'out-of-bounds negative d2t must return none'
	}

	// 7. External draft model / FlashCascade tier selector.
	cascade := control.ExternalCascadeConfig{
		tiers: [
			control.ExternalCascadeTier{ name: 'tiny', draft_width: 4, cost_ms: 0.4, min_accept: 0.40 },
			control.ExternalCascadeTier{ name: 'med', draft_width: 8, cost_ms: 1.5, min_accept: 0.75 },
		]
	}
	assert control.cascade_select_tier(cascade, 0.85, 10.0, 15.0) == 1
	assert control.cascade_select_tier(cascade, 0.85, 10.0, 10.8) == 0 // med exceeds 10.8ms budget
	assert control.cascade_select_tier(cascade, 0.20, 10.0, 15.0) == -1 // below all min_accept floors
}

// D6-09: Offline drafter training, capture, TP-aware Hessian W4 GPTQ calibration,
// & MTP 64K vocab-pruning toolchain.
fn test_d6_09_offline_drafter_capture_tp_hessian_gptq_and_mtp_vocab_prune() {
	// 1. Drafter capture buffer dedup + wired SpeculationController hook.
	mut ctrl := control.new_spec_controller(8, true, true)
	ok1 := ctrl.record_offline_capture(control.DrafterCaptureSample{
		prompt_hash:      u64(0xabc1)
		token_ids:        [10, 20, 30]
		target_top_ids:   [20, 21]
		target_top_probs: [f32(0.8), 0.2]
		hidden_norm:      4.5
	}) or { panic('${err}') }
	assert ok1
	ok_dup := ctrl.record_offline_capture(control.DrafterCaptureSample{
		prompt_hash:      u64(0xabc1)
		token_ids:        [10, 20, 30]
		target_top_ids:   [20, 21]
		target_top_probs: [f32(0.8), 0.2]
		hidden_norm:      4.5
	}) or { panic('${err}') }
	assert !ok_dup && ctrl.capture_buf.dropped_dup == 1

	// 2. KL divergence Gibbs' inequality: D_KL(P || P) == 0, D_KL(P || Q) > 0 for P != Q.
	p := [f32(0.5), 0.3, 0.2]
	q := [f32(0.25), 0.5, 0.25]
	kl_zero := control.compute_kl_divergence(p, p) or { panic('${err}') }
	kl_pos := control.compute_kl_divergence(p, q) or { panic('${err}') }
	assert math.abs(kl_zero) < 1e-12
	assert kl_pos > 0.0
	// Sabotage: unnormalized or zero-support q must fail.
	if _ := control.compute_kl_divergence([f32(0.5), 0.1], [f32(0.5), 0.5]) {
		assert false, 'unnormalized distribution must fail KL'
	}
	if _ := control.compute_kl_divergence([f32(0.5), 0.5], [f32(1.0), 0.0]) {
		assert false, 'zero-support q[i]==0 with p[i]>0 must fail KL'
	}

	// 3. TP-aware Hessian W4 GPTQ calibration: TP-merged Hessian == single-rank Hessian on union.
	a_r0 := [
		[f32(1.0), 0.5, -0.5, 2.0],
		[f32(0.5), -1.0, 1.5, 0.25],
	]
	a_r1 := [
		[f32(-0.5), 2.0, 0.5, -1.0],
		[f32(1.5), 0.25, -1.0, 0.5],
	]
	mut cal_tp := control.new_tp_hessian_calibrator(4, 2, 0.01) or { panic('${err}') }
	cal_tp.accumulate_rank_activations(0, a_r0) or { panic('${err}') }
	cal_tp.accumulate_rank_activations(1, a_r1) or { panic('${err}') }
	h_tp := cal_tp.finalize_damped_hessian() or { panic('${err}') }

	mut cal_single := control.new_tp_hessian_calibrator(4, 1, 0.01) or { panic('${err}') }
	cal_single.accumulate_rank_activations(0, a_r0) or { panic('${err}') }
	cal_single.accumulate_rank_activations(0, a_r1) or { panic('${err}') }
	h_single := cal_single.finalize_damped_hessian() or { panic('${err}') }

	mut h_diag := []f64{len: 4}
	for i := 0; i < 4; i++ {
		assert h_tp[i][i] > 0.0
		h_diag[i] = h_tp[i][i]
		for j := 0; j < 4; j++ {
			assert math.abs(h_tp[i][j] - h_tp[j][i]) < 1e-12
			assert math.abs(h_tp[i][j] - h_single[i][j]) < 1e-12
		}
	}
	// Sabotage: invalid TP rank must fail.
	if _ := cal_tp.accumulate_rank_activations(2, a_r0) {
		assert false, 'out-of-range TP rank must fail'
	}

	// W4 GPTQ quantization: signed 4-bit range invariant [-8, 7] & bounded reconstruction error.
	w := [f32(0.35), -0.7, 0.12, 0.55]
	res := control.gptq_w4_quantize_row(w, h_diag, 4) or { panic('${err}') }
	assert res.q_weights.len == 4 && res.scales.len == 1
	for qv in res.q_weights {
		assert qv >= -8 && qv <= 7
	}
	assert res.weighted_sq >= 0.0 && res.weighted_sq < 0.05

	// 4. MTP 64K vocab-pruning toolchain: exact bijection, pinned specials, & coverage monotonicity.
	mut freqs := []u64{len: 200}
	for i := 0; i < 200; i++ {
		freqs[i] = u64((i * 37) % 1000 + 1)
	}
	// Pin low-frequency special tokens 0, 1, 199.
	freqs[0] = 0
	freqs[1] = 0
	freqs[199] = 0
	pm_small := control.build_mtp_vocab_prune_map(freqs, control.MtpVocabPruneConfig{
		full_vocab_size:    200
		target_vocab_size:  32
		pinned_special_ids: [0, 1, 199]
	}) or { panic('${err}') }
	pm_large := control.build_mtp_vocab_prune_map(freqs, control.MtpVocabPruneConfig{
		full_vocab_size:    200
		target_vocab_size:  64
		pinned_special_ids: [0, 1, 199]
	}) or { panic('${err}') }
	assert pm_small.short_to_full.len == 32 && pm_small.pruned_count == 168
	assert 0 in pm_small.full_to_short && 1 in pm_small.full_to_short && 199 in pm_small.full_to_short
	// Exact bijection invariant: full_to_short[short_to_full[i]] == i.
	for i, fid in pm_small.short_to_full {
		assert pm_small.full_to_short[fid] == i
	}
	// Coverage monotonicity invariant.
	assert pm_small.coverage_mass > 0.0 && pm_small.coverage_mass <= pm_large.coverage_mass
	assert pm_large.coverage_mass <= 1.0
	ctrl.mtp_vocab_map = pm_small
	assert ctrl.map_full_to_short_token(199) == 2

	// Sabotage: target_vocab_size > full_vocab_size must fail.
	if _ := control.build_mtp_vocab_prune_map(freqs, control.MtpVocabPruneConfig{
		full_vocab_size:   200
		target_vocab_size: 201
	}) {
		assert false, 'target_vocab_size > full_vocab_size must fail'
	}
}
