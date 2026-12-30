// Scheduler policy and distributed tests: checkpoints, rolling acceptance,
// overlap/time-share/priority lanes, governor, TP/PP/EP/DP/1P1D, stop clipper.
module integration

import config
import crypto.sha256
import draft.store
import kv.core as kv_core
import os
import scheduler.core
import scheduler.infra
import scheduler.policy
import storage
import sys
import sys.telemetry
import es_cli

fn helper_sched_default_forward(inp core.ForwardVerifyInput) !core.ForwardVerifyOutput {
	if inp.is_prefill {
		return core.ForwardVerifyOutput{}
	}
	return core.ForwardVerifyOutput{
		accepted_count: 0
		next_token:     u32(7)
		finished:       false
	}
}

fn make_distinct_prompt(seed u32, length int) []u32 {
	mut p := []u32{cap: length}
	for i in 0 .. length {
		p << seed * u32(1000) + u32(i + 1)
	}
	return p
}

struct CpSnapLog {
mut:
	snaps int
}

fn test_checkpoint_positions_milestone_snapshots() {
	page_size := 16
	pool_pages := 32
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size:                   4
		page_size:                        page_size
		chunk_size:                       64
		recurrent_checkpoint_interval_pp: 10000
		draft_tokens:                     0
		mtp_draft_tokens:                 0
	})
	mut pt := kv_core.new_page_table(pool_pages, page_size, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut sa := core.new_scheduler(cs, unsafe { &st }, &pt)
	sa.set_forward_fn(helper_sched_default_forward)

	mut slog := &CpSnapLog{}
	sa.set_milestone_hooks(
		fn [mut slog] (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
			_ = slot
			_ = gdn_dst
			_ = ple_dst
			slog.snaps++
			return [i64(slog.snaps)], 0
		},
		fn (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) ! {
			_ = slot
			_ = gdn_src
			_ = ple_src
			_ = hist
			_ = photon_len
		},
		8,
		64,
		32,
	)

	prompt := make_distinct_prompt(77, 80)
	_ = sa.submit_request(core.SubmitReq{
		prompt_tokens:        prompt
		max_new_tokens:       2
		checkpoint_positions: [32]
	}) or { panic('cp submit failed: ${err}') }

	// Step 1: chunk clamps to checkpoint_positions[0]=32 and takes milestone snapshot at 32.
	out1 := sa.step_batch() or { panic('cp step 1 failed: ${err}') }
	assert out1.len == 1
	assert out1[0].prefill_toks == 32
	assert slog.snaps == 1

	// Step 2: chunk advances 32..64 (aligned_toks=64, near-tail prompt_left=16 <= chunk_size=64) and snapshots at 64.
	out2 := sa.step_batch() or { panic('cp step 2 failed: ${err}') }
	assert out2.len == 1
	assert out2[0].prefill_toks == 32
	assert slog.snaps == 2

	// Both 32-token turn boundary and 64-token aligned tail have GDN checkpoints in the radix tree.
	m32 := sa.radix_tree.match_prefix_full(prompt[..32], page_size)
	assert m32.gdn_checkpoint_id >= 0
	assert m32.gdn_matched_tokens == 32

	m64 := sa.radix_tree.match_prefix_full(prompt[..64], page_size)
	assert m64.gdn_checkpoint_id >= 0
	assert m64.gdn_matched_tokens == 64

	sa.reset_radix_cache()
}

struct BypassProbe {
mut:
	decode_steps   int
	accept_now     bool
	saw_skip_mtp   []bool
	saw_draft_lens []int
	last_drafts    []u32
}

fn test_rolling_acceptance_bypass_probe_and_forced_draft() {
	page_size := 16
	pool_pages := 32
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size:   4
		page_size:        page_size
		chunk_size:       64
		draft_tokens:     4
		mtp_draft_tokens: 4
		gs_mmap_enabled:  false
	})
	mut pt := kv_core.new_page_table(pool_pages, page_size, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut sa := core.new_scheduler(cs, unsafe { &st }, &pt)
	sa.set_forward_fn(helper_sched_default_forward)

	mut bp := &BypassProbe{}
	sa.set_forward_fn(fn [mut bp] (inp core.ForwardVerifyInput) !core.ForwardVerifyOutput {
		if inp.is_prefill {
			return core.ForwardVerifyOutput{
				next_token: u32(100)
				mtp_tokens: [u32(101), 102, 103, 104]
			}
		}
		bp.decode_steps++
		bp.saw_skip_mtp << inp.skip_mtp
		bp.saw_draft_lens << inp.draft_tokens.len
		bp.last_drafts = inp.draft_tokens.clone()
		acc := if bp.accept_now && inp.draft_tokens.len > 0 { 1 } else { 0 }
		base := u32(1000 + bp.decode_steps * 10)
		return core.ForwardVerifyOutput{
			accepted_count: acc
			next_token:     base
			mtp_tokens:     [base + 1, base + 2, base + 3, base + 4]
		}
	})

	jid := sa.submit_request(core.SubmitReq{
		prompt_tokens:  make_distinct_prompt(88, 16)
		max_new_tokens: 60
	}) or { panic('bypass submit failed: ${err}') }

	// Prefill step.
	_ = sa.step_batch() or { panic('bypass prefill failed: ${err}') }
	// Prime last_mtp_tokens on first decode step (proposed=0 since prefill doesn't populate last_mtp_tokens).
	_ = sa.step_batch() or { panic('bypass decode prime failed: ${err}') }

	// 12 consecutive speculative steps with 0 accepted drafts -> triggers 8-step bypass.
	for _ in 0 .. 12 {
		_ = sa.step_batch() or { panic('bypass 0-acc step failed: ${err}') }
	}
	assert sa.jobs.len == 1
	assert sa.jobs[0].accept_hist_count == 12
	assert sa.jobs[0].accept_hist_mask == 0
	assert sa.jobs[0].adapt_bypass_steps == 8

	// Next 8 steps must bypass MTP drafting (skip_mtp=true, draft_tokens.len==0).
	bypass_start := bp.decode_steps
	for _ in 0 .. 8 {
		_ = sa.step_batch() or { panic('bypass active step failed: ${err}') }
	}
	for k := bypass_start; k < bypass_start + 8; k++ {
		assert bp.saw_skip_mtp[k], 'expected skip_mtp=true during bypass step ${k}'
		assert bp.saw_draft_lens[k] == 0, 'expected 0 draft tokens during bypass step ${k}'
	}
	assert sa.jobs[0].adapt_bypass_steps == 0

	// Probe step: MTP drafting resumes (skip_mtp=false, draft_tokens.len > 0).
	bp.accept_now = true
	probe_idx := bp.decode_steps
	_ = sa.step_batch() or { panic('bypass probe step failed: ${err}') }
	assert !bp.saw_skip_mtp[probe_idx], 'expected skip_mtp=false on probe step'
	assert bp.saw_draft_lens[probe_idx] > 0, 'expected non-empty drafts on probe step'
	assert (sa.jobs[0].accept_hist_mask & u16(1)) == 1

	// Test forced_draft_tokens injection and auto-clear after use.
	sa.jobs[0].forced_draft_tokens = [u32(777), 778, 779]
	_ = sa.step_batch() or { panic('forced draft step failed: ${err}') }
	assert bp.last_drafts == [u32(777), 778, 779]
	assert sa.jobs[0].forced_draft_tokens.len == 0
}

fn test_temperature_positive_speculates_and_deferred_disk_persist() {
	page_size := 16
	pool_pages := 32
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size:                   4
		page_size:                        page_size
		chunk_size:                       64
		max_seq_len:                      512
		draft_tokens:                     4
		mtp_draft_tokens:                 4
		hybrid_tokens:                    4
		recurrent_checkpoint_interval_pp: 16
		gs_mmap_enabled:                  false
		ev_draft_enabled:                 false
	})
	mut st := store.new_mmap_store('', 1024)
	mut pt := kv_core.new_page_table(pool_pages, page_size, false, false)
	tmp_dir := os.join_path(os.temp_dir(), 'esv_deferred_disk_test_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut dt := storage.new_disk_tier(tmp_dir, 16)
	defer {
		dt.close_all()
	}
	pt.attach_disk_tier(&dt)
	mut sa := core.new_scheduler(cs, unsafe { &st }, &pt)
	sa.set_forward_fn(helper_sched_default_forward)
	mut export_calls := 0
	mut ec_ref := &export_calls
	sa.set_kv_page_io_hooks(fn [mut ec_ref] (pid int) ![]u8 {
		unsafe {
			(*ec_ref)++
		}
		return []u8{len: 64, init: u8(pid & 0xff)}
	}, fn (pid int, data []u8) ! {
		if data.len == 0 || pid < 0 {
			return error('invalid page')
		}
	})
	sa.set_milestone_hooks(fn (slot int, gdn_ptr voidptr, ple_ptr voidptr) !([]i64, int) {
		return [i64(slot)], 0
	}, fn (slot int, gdn_ptr voidptr, ple_ptr voidptr, hist []i64, plen int) ! {
		if slot < 0 || hist.len < 0 || plen < 0 {
			return error('invalid milestone')
		}
	}, 4, u64(64), u64(32))
	sa.gdn_milestones.attach_disk_tier(&dt)
	mut saw_drafts := []int{}
	mut sd_ref := &saw_drafts
	sa.set_forward_fn(fn [mut sd_ref] (inp core.ForwardVerifyInput) !core.ForwardVerifyOutput {
		if !inp.is_prefill {
			unsafe {
				(*sd_ref) << inp.draft_tokens.len
			}
		}
		return core.ForwardVerifyOutput{
			accepted_count: if inp.draft_tokens.len > 0 { 1 } else { 0 }
			next_token:     u32(42)
			mtp_tokens:     [u32(43), 44, 45, 46]
		}
	})
	mut prompt := []u32{cap: 32}
	for i in 0 .. 32 {
		prompt << u32(100 + i)
	}
	_ = sa.submit_request(core.SubmitReq{
		prompt_tokens:  prompt
		max_new_tokens: 8
		temperature:    f32(0.7)
	}) or { panic('submit_request failed: ${err}') }
	// 1st cold request: stays in VRAM + RAM with zero NVMe writes.
	_ = sa.step_batch() or { panic('prefill step 1 failed: ${err}') }
	assert export_calls == 0, 'expected 0 synchronous disk exports during cold prefill, got ${export_calls}'
	assert sa.pending_disk_persists.len == 0, 'expected 0 pending disk persists on 1-shot request, got ${sa.pending_disk_persists.len}'
	assert sa.flush_pending_disk_persistence(0) == 0, 'expected 0 flushed items on 1-shot request'
	// Prefill step 2 (tail tokens 16..32) + decode steps with temperature=0.7: must propose speculative drafts.
	_ = sa.step_batch() or { panic('prefill step 2 failed: ${err}') }
	for _ in 0 .. 20 {
		if sa.jobs.len == 0 {
			break
		}
		_ = sa.step_batch() or { panic('decode step failed: ${err}') }
	}
	assert sa.jobs.len == 0
	mut proposed_any := false
	for d in saw_drafts {
		if d > 0 {
			proposed_any = true
		}
	}
	assert proposed_any, 'expected speculative drafts proposed for temperature=0.7 (Leviathan stochastic verify), got ${saw_drafts}'
	assert sa.pending_disk_persists.len == 0
	assert export_calls == 0
	assert sa.flush_pending_disk_persistence(0) == 0

	// 2nd request reusing the same prefix (1st Radix hit, reuse_hits == 1): stays in VRAM/RAM.
	mut prompt2 := prompt[..16].clone()
	for i in 0 .. 16 {
		prompt2 << u32(200 + i)
	}
	_ = sa.submit_request(core.SubmitReq{
		prompt_tokens:  prompt2
		max_new_tokens: 2
		temperature:    f32(0.0)
	}) or { panic('submit_request 2 failed: ${err}') }
	assert sa.radix_prefix_hits == 1, 'expected 1 radix prefix hit, got ${sa.radix_prefix_hits}'
	assert sa.pending_disk_persists.len == 0, 'expected 0 pending disk persists at reuse_hits=1, got ${sa.pending_disk_persists.len}'
	assert export_calls == 0, 'expected 0 exports at reuse_hits=1, got ${export_calls}'
	assert sa.flush_pending_disk_persistence(0) == 0
	for _ in 0 .. 20 {
		if sa.jobs.len == 0 {
			break
		}
		_ = sa.step_batch() or { panic('request 2 step failed: ${err}') }
	}
	assert sa.jobs.len == 0

	// 3rd request reusing the same prefix (2nd Radix hit, reuse_hits == 2): queued for deferred persistence with zero sync NVMe writes.
	mut prompt3 := prompt[..16].clone()
	for i in 0 .. 16 {
		prompt3 << u32(300 + i)
	}
	_ = sa.submit_request(core.SubmitReq{
		prompt_tokens:  prompt3
		max_new_tokens: 2
		temperature:    f32(0.0)
	}) or { panic('submit_request 3 failed: ${err}') }
	assert sa.radix_prefix_hits == 2, 'expected 2 radix prefix hits, got ${sa.radix_prefix_hits}'
	assert sa.pending_disk_persists.len == 1, 'expected 1 deferred disk persist queued at reuse_hits=2, got ${sa.pending_disk_persists.len}'
	assert export_calls == 0, 'expected 0 sync live exports at reuse_hits=2, got ${export_calls}'
	for _ in 0 .. 20 {
		if sa.jobs.len == 0 {
			break
		}
		_ = sa.step_batch() or { panic('request 3 step failed: ${err}') }
	}
	assert sa.jobs.len == 0

	// 4th request reusing the same prefix (3rd Radix hit, reuse_hits == 3): deduplicated, still 1 deferred item and 0 sync exports.
	mut prompt4 := prompt[..16].clone()
	for i in 0 .. 16 {
		prompt4 << u32(400 + i)
	}
	_ = sa.submit_request(core.SubmitReq{
		prompt_tokens:  prompt4
		max_new_tokens: 2
		temperature:    f32(0.0)
	}) or { panic('submit_request 4 failed: ${err}') }
	assert sa.radix_prefix_hits == 3, 'expected 3 radix prefix hits, got ${sa.radix_prefix_hits}'
	assert sa.pending_disk_persists.len == 1, 'expected 1 deduplicated deferred disk persist at reuse_hits=3, got ${sa.pending_disk_persists.len}'
	assert export_calls == 0, 'expected 0 sync live exports at reuse_hits=3, got ${export_calls}'
	for _ in 0 .. 20 {
		if sa.jobs.len == 0 {
			break
		}
		_ = sa.step_batch() or { panic('request 4 step failed: ${err}') }
	}
	assert sa.jobs.len == 0

	// Graceful shutdown persists proven reused prefixes (reuse_hits >= 2) once.
	flushed := sa.persist_long_lived_on_shutdown(2)
	assert flushed == 1, 'expected 1 flushed item on shutdown persist, got ${flushed}'
	assert sa.pending_disk_persists.len == 0
	assert export_calls == 1, 'expected 1 aligned KV page exported on shutdown persist, got ${export_calls}'
	// Second shutdown persist call must be a no-op with zero duplicate writes.
	assert sa.persist_long_lived_on_shutdown(2) == 0, 'expected 0 flushed items on duplicate shutdown persist'
	assert export_calls == 1, 'expected no duplicate exports on second shutdown persist, got ${export_calls}'
}

struct ReplayProbe {
mut:
	pos          int
	max_proposed int
}

fn test_replay_not_truncated_by_ev_draft_or_smart_tree() {
	page_size := 256
	pool_pages := 32
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size:    4
		page_size:         page_size
		chunk_size:        1024
		max_seq_len:       2048
		draft_tokens:      4
		mtp_draft_tokens:  4
		hybrid_tokens:     4
		replay_max_tokens: 256
		replay_ramp_cap:   true
		gs_mmap_enabled:   false
		ev_draft_enabled:  true
	})
	mut pt := kv_core.new_page_table(pool_pages, page_size, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut sa := core.new_scheduler(cs, unsafe { &st }, &pt)
	sa.set_forward_fn(helper_sched_default_forward)
	sa.set_ev_draft_enabled(true)
	sa.set_smart_tree_enabled(true)

	mut pat := []u32{cap: 200}
	for i in 0 .. 200 {
		pat << u32(500 + i)
	}
	mut prompt := []u32{cap: 412}
	prompt << pat
	prompt << pat
	prompt << pat[..12]

	mut rp := &ReplayProbe{
		pos: 12
	}
	sa.set_forward_fn(fn [mut rp, pat] (inp core.ForwardVerifyInput) !core.ForwardVerifyOutput {
		if inp.is_prefill {
			return core.ForwardVerifyOutput{}
		}
		if inp.draft_tokens.len > rp.max_proposed {
			rp.max_proposed = inp.draft_tokens.len
		}
		acc := inp.draft_tokens.len
		rp.pos = (rp.pos + acc) % pat.len
		next_tok := pat[rp.pos]
		rp.pos = (rp.pos + 1) % pat.len
		return core.ForwardVerifyOutput{
			accepted_count: acc
			next_token:     next_tok
		}
	})

	_ = sa.submit_request(core.SubmitReq{
		prompt_tokens:  prompt
		max_new_tokens: 768
	}) or { panic('replay submit failed: ${err}') }

	// Prefill step + 8 decode steps.
	_ = sa.step_batch() or { panic('replay prefill failed: ${err}') }
	for step := 0; step < 8; step++ {
		if sa.jobs.len == 0 {
			break
		}
		_ = sa.step_batch() or { panic('replay decode step ${step} failed: ${err}') }
	}
	assert rp.max_proposed >= 63, 'expected replay max_proposed >= 63 with ev_draft+smart_tree enabled, got ${rp.max_proposed}'
	assert sa.replay_hits >= 3, 'expected replay_hits >= 3, got ${sa.replay_hits}'
}

// ===========================================================================
// Scheduler Extended Proofs
// ===========================================================================

fn test_d8_01_overlap_scheduler_and_round_runner_invariants() {
	mut ov := infra.new_overlap_scheduler()
	assert ov.active == .slot_a
	assert ov.active.flip() == .slot_b
	assert ov.active.flip().flip() == .slot_a

	// Verify all 4 RoundLaneMode selections including adaptive plain fallback.
	assert infra.select_round_lane(0, 3, 4, true, 0.72) == .mtp_pack
	assert infra.select_round_lane(0, 3, 4, true, 0.20) == .lane_plain // low accept rate fallback
	assert infra.select_round_lane(1, 2, 0, false, 0.0) == .pipe_tail_split
	assert infra.select_round_lane(0, 2, 0, false, 0.0) == .rowcopy
	assert infra.select_round_lane(0, 1, 0, false, 0.0) == .lane_plain

	// Double-buffer 12 consecutive rounds across A <-> B with zero bubbles after round 0.
	for step := 0; step < 12; step++ {
		if step == 0 {
			s0 := ov.prepare_next(step, [1], [2], 0, false, 0.5)
			assert s0.slot == .slot_a
		}
		if step + 1 < 12 {
			sn := ov.prepare_next(step + 1, [], [2, 3], 4, true, 0.8)
			expected_next := ov.active.flip()
			assert sn.slot == expected_next, 'next batch must stage in inactive partner slot'
		}
		cur := ov.commit_and_swap()
		assert cur.committed
	}
	st := ov.stats()
	assert st.total_rounds == 12
	assert st.bubbles_avoided == 11
	assert st.tail_split_cnt == 1
	assert st.mtp_pack_cnt == 11

	// Tail-split mathematical invariant: head + tail == total_prefill, total_rows <= cap.
	plan := infra.plan_round_tail_split(1500, 128, 1024)
	assert plan.head_prefill_toks + plan.tail_prefill_toks == 1500
	assert plan.total_rows == 1024
	assert plan.head_prefill_toks == 896
	assert plan.tail_prefill_toks == 604
	assert plan.split_active

	// Adversarial edge case: decode_rows exceeds chunk_cap (no underflow).
	adv := infra.plan_round_tail_split(500, 200, 128)
	assert adv.head_prefill_toks == 0
	assert adv.tail_prefill_toks == 500
	assert adv.decode_rows == 200

	// Live OwnerLoop integration: every step commits an overlap round.
	mut cs := config.new_config_store(config.RuntimeConfig{ max_batch_size: 4 })
	mut pt := kv_core.new_page_table(64, 64, false, false)
	mut ms := store.new_mmap_store('', 1024)
	mut sched := core.new_scheduler(cs, unsafe { &ms }, &pt)
	sched.set_forward_fn(helper_sched_default_forward)
	sched.set_dry_run_accept_cap(0)
	mut lp := core.new_owner_loop(&sched, .serial)
	lp.start()
	ack := lp.submit_ack(core.SubmitReq{
		prompt_tokens:  [u32(10), 11, 12, 13]
		max_new_tokens: 4
	}) or { panic('submit failed: ${err}') }
	ch := ack.ch
	for _ in 0 .. 100 {
		_ = <-ch or { break }
	}
	lp.stop()
	assert lp.overlap_stats().total_rounds >= 4
}

fn test_d8_02_time_share_decode_debt_window_cap_and_coalescing() {
	mut ts := policy.new_time_share_policy()
	assert ts.window_cap == 1024
	assert !ts.should_yield_prefill(2) // zero debt initially

	// Mathematical invariant: delta = pf * 0.70 - dc * 0.30.
	ts.record_step(10_000_000, 0) // 10 ms prefill, 0 ms decode => +7 ms debt
	assert ts.decode_debt_ns == 7_000_000
	assert ts.should_yield_prefill(1)
	assert ts.yield_count == 1

	// holds_chain prevents yielding while accumulating preemption_debt.
	ts.holds_chain = true
	assert !ts.should_yield_prefill(1)
	ts.record_step(5_000_000, 0)
	assert ts.preemption_debt == 5_000_000
	ts.holds_chain = false
	assert ts.should_yield_prefill(1)

	// Decode steps pay down debt and clamp to [-min(max_debt_ns, 20ms), +max_debt_ns].
	ts.record_step(0, 1_000_000_000)
	expected_neg_floor := if ts.max_debt_ns < i64(20_000_000) {
		-ts.max_debt_ns
	} else {
		i64(-20_000_000)
	}
	assert ts.decode_debt_ns == expected_neg_floor
	assert ts.preemption_debt == 0
	assert !ts.should_yield_prefill(2)

	// WINDOW_CAP invariant: caps chunk only when active_decodes > 0.
	assert ts.apply_window_cap(4096, 2) == 1024
	assert ts.apply_window_cap(4096, 0) == 4096
	assert ts.apply_window_cap(512, 2) == 512

	// Short-prompt interval coalescing (--prefill-schedule-interval).
	ts.prefill_schedule_interval_steps = 3
	ts.short_prompt_threshold = 256
	assert ts.should_coalesce_short_prefill(2, 128, 1) // step 1: hold
	assert ts.should_coalesce_short_prefill(2, 128, 1) // step 2: hold
	assert !ts.should_coalesce_short_prefill(2, 128, 1) // step 3: flush!
	assert ts.coalesce_flushes == 1
	// Long prompt (>256) flushes immediately without waiting.
	assert !ts.should_coalesce_short_prefill(1, 512, 1)
	assert ts.coalesce_flushes == 2

	// Live Scheduler wiring: positive decode debt yields prefill while decode is active.
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 4
		page_size:      16
		chunk_size:     64
		max_seq_len:    512
	})
	mut pt := kv_core.new_page_table(64, 16, false, false)
	mut ms := store.new_mmap_store('', 1024)
	mut sa := core.new_scheduler(cs, unsafe { &ms }, &pt)
	sa.set_forward_fn(helper_sched_default_forward)
	_ = sa.submit_request(core.SubmitReq{ prompt_tokens: [u32(1), 2, 3, 4], max_new_tokens: 10 }) or {
		panic(err)
	}
	_ = sa.step_batch() or { panic(err) } // job 1 enters decode
	_ = sa.submit_request(core.SubmitReq{ prompt_tokens: [u32(5), 6, 7, 8], max_new_tokens: 10 }) or {
		panic(err)
	}
	sa.time_share.decode_debt_ns = 50_000_000
	pre_ids, _ := sa.next_prefill_batch()
	assert pre_ids.len == 0, 'positive decode debt must yield prefill when decode is active'
	assert sa.time_share.yield_count >= 1
}

fn test_d8_03_side_lane_borrow_preemption_and_sabotage() {
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 4
		page_size:      16
		chunk_size:     64
		max_seq_len:    512
	})
	mut pt := kv_core.new_page_table(64, 16, false, false)
	mut ms := store.new_mmap_store('', 1024)
	mut sa := core.new_scheduler(cs, unsafe { &ms }, &pt)
	sa.set_forward_fn(helper_sched_default_forward)
	sa.set_dry_run_accept_cap(0)

	owner_id := sa.submit_request(core.SubmitReq{
		prompt_tokens:  [u32(10), 20, 30, 40, 50, 60]
		max_new_tokens: 16
	}) or { panic(err) }
	_ = sa.step_batch() or { panic(err) } // prefill done, owner now generating
	orig_slot := sa.jobs[0].gdn_slot
	orig_seq := sa.jobs[0].seq_len
	orig_pages := sa.jobs[0].page_ids.clone()
	assert orig_slot >= 0

	// Sabotage 1: oversized utility request MUST be rejected.
	mut oversized_rejected := false
	_ = sa.borrow_side_lane_slot(9001, 1024, 16) or {
		oversized_rejected = true
		core.BorrowedSlotLease{}
	}
	assert oversized_rejected
	assert sa.side_lane.rejects_total == 1

	// Valid borrow: snapshots owner state and parks owner slot.
	lease := sa.borrow_side_lane_slot(9002, 128, 32) or { panic('borrow failed: ${err}') }
	assert lease.active
	assert lease.owner_job_id == owner_id
	assert lease.borrowed_slot == orig_slot
	assert sa.jobs[0].gdn_slot == -1

	// Sabotage 2: second concurrent borrow MUST fail while lease is active.
	mut double_rejected := false
	_ = sa.borrow_side_lane_slot(9003, 64, 16) or {
		double_rejected = true
		core.BorrowedSlotLease{}
	}
	assert double_rejected

	// While borrowed, step_batch must NOT advance or mutate the borrowed owner job.
	outs_paused := sa.step_batch() or { panic(err) }
	assert outs_paused.len == 0
	assert sa.jobs[0].seq_len == orig_seq

	// Sabotage 3: restore against wrong job ID fails and preserves active lease.
	mut wrong_job := core.Job{ id: 77777 }
	mut wrong_restore_rejected := false
	_ = sa.side_lane.restore_slot(mut wrong_job) or {
		wrong_restore_rejected = true
		core.BorrowedSlotLease{}
	}
	assert wrong_restore_rejected
	assert sa.side_lane.active_lease.active

	// Lossless restore: owner state restored bit-for-bit and resumes decoding.
	restored := sa.restore_side_lane_slot() or { panic('restore failed: ${err}') }
	assert restored.owner_job_id == owner_id
	assert sa.jobs[0].gdn_slot == orig_slot
	assert sa.jobs[0].seq_len == orig_seq
	assert sa.jobs[0].page_ids == orig_pages
	assert sa.side_lane.borrows_total == 1
	assert sa.side_lane.restores_total == 1

	outs_resumed := sa.step_batch() or { panic(err) }
	assert outs_resumed.len == 1 && outs_resumed[0].job_id == owner_id
}

fn test_d8_04_priority_lanes_cancel_pruning_affinity_and_inline_control_jobs() {
	// 1. Priority ordering: interactive > normal > background, prefix-affinity tie-break, FIFO within lane.
	waiting := [
		infra.WaitingJob{ job_id: 1, submit_seq: 1, priority: .background, reserved_pages: 2 },
		infra.WaitingJob{ job_id: 2, submit_seq: 2, priority: .normal, prefix_hash: u64(0x1111), reserved_pages: 2 },
		infra.WaitingJob{ job_id: 3, submit_seq: 3, priority: .normal, prefix_hash: u64(0xAAAA), reserved_pages: 2 },
		infra.WaitingJob{ job_id: 4, submit_seq: 4, priority: .interactive, reserved_pages: 2 },
		infra.WaitingJob{ job_id: 5, submit_seq: 5, priority: .interactive, reserved_pages: 2 },
	]
	warm := {
		u64(0xAAAA): true
	}
	ordered := infra.order_waiting_by_priority(waiting, warm)
	assert ordered.map(it.job_id) == [4, 5, 3, 2, 1]

	// 2. Admission respects priority under tight slot cap, and I5 still prevents background starvation.
	mut adm := infra.new_admission_accounting()
	r0 := adm.admit(infra.StepCtxMirror{
		waiting_fifo:  waiting
		running_set:   map[int]bool{}
		warm_prefixes: warm
		page_budget:   4
		max_batch:     2
		page_size:     256
		sched_mode:    'continuous'
		step_index:    0
	})
	assert r0.admitted == [4, 5]

	// 3. Pre-admission cancel pruning removes cancelled waiting IDs cleanly.
	pruned := infra.prune_cancelled_waiting([10, 11, 12, 13], {
		11: true
		13: true
	})
	assert pruned == [10, 12]

	// 4. Prefix-affinity cold-LRU slot ranking: never evicts active/pinned; prefers prefix match, else coldest.
	slots := [
		infra.SlotAffinityEntry{ slot_id: 0, prefix_hash: u64(0xBEEF), last_used_step: 5, active: true },
		infra.SlotAffinityEntry{ slot_id: 1, prefix_hash: u64(0xCAFE), last_used_step: 2, pinned: true },
		infra.SlotAffinityEntry{ slot_id: 2, prefix_hash: u64(0x1234), last_used_step: 10 },
		infra.SlotAffinityEntry{ slot_id: 3, prefix_hash: u64(0x5678), last_used_step: 3 },
	]
	assert infra.rank_eviction_slot(slots, u64(0x1234)) == 2 // warm prefix match wins
	assert infra.rank_eviction_slot(slots, u64(0x9999)) == 3 // coldest unpinned inactive wins
	all_locked := [
		infra.SlotAffinityEntry{ slot_id: 0, active: true },
		infra.SlotAffinityEntry{ slot_id: 1, pinned: true },
	]
	assert infra.rank_eviction_slot(all_locked, u64(0x1234)) == -1

	// 5. Live OwnerLoop inline non-draining control jobs (PrefillPrefix + Hibernate).
	mut cs := config.new_config_store(config.RuntimeConfig{ max_batch_size: 4 })
	mut pt := kv_core.new_page_table(64, 64, false, false)
	mut ms := store.new_mmap_store('', 1024)
	mut sched := core.new_scheduler(cs, unsafe { &ms }, &pt)
	sched.set_forward_fn(helper_sched_default_forward)
	sched.set_dry_run_accept_cap(0)
	mut lp := core.new_owner_loop(&sched, .serial)
	lp.start()

	ack := lp.submit_ack(core.SubmitReq{
		prompt_tokens:  [u32(1), 2, 3, 4]
		max_new_tokens: 16
		priority:       .interactive
	}) or { panic(err) }
	ch := ack.ch

	r_pf := lp.submit_control_job(core.ControlJob{
		kind:          .prefill_prefix
		prefix_tokens: [u32(90), 91, 92, 93]
		prefix_hash:   u64(0xABCD)
	}) or { panic('PrefillPrefix control job failed: ${err}') }
	assert r_pf.ok && r_pf.prefilled_toks == 4

	r_hib := lp.submit_control_job(core.ControlJob{
		kind: .hibernate
	}) or { panic('Hibernate control job failed: ${err}') }
	assert r_hib.ok

	// Active job must still complete all 16 tokens without being drained.
	mut got_toks := 0
	for _ in 0 .. 200 {
		fr := <-ch or { break }
		got_toks += fr.new_tokens.len
	}
	assert got_toks == 16
	assert lp.control_jobs_executed() == 2
	lp.stop()
}

fn test_d8_05_pf_auto_kv_lease_bound_seat_budget_and_dispatch_guard() {
	// 1. pf_auto monotonicity, bounds, and page alignment.
	c_idle := policy.pf_auto(4096, 0, 128, 256, 64, 2048)
	c_dec1 := policy.pf_auto(4096, 1, 128, 256, 64, 2048)
	c_dec4 := policy.pf_auto(4096, 4, 128, 256, 64, 2048)
	assert c_idle == 2048
	assert c_dec1 <= c_idle
	assert c_dec4 <= c_dec1
	assert c_dec4 >= 64
	assert c_dec1 % 256 == 0
	// Tight free KV pages clamps chunk to half of free token capacity.
	c_tight := policy.pf_auto(4096, 0, 4, 256, 64, 2048)
	assert c_tight == 512

	// 2. apply_kv_lease_bound: respects safety reserve & fair-share ceiling.
	assert policy.apply_kv_lease_bound(100, 20, 100, 0, 10) == 70 // 100 - 20 - 10 = 70
	assert policy.apply_kv_lease_bound(100, 20, 100, 3, 10) == 18 // ceil(70 / 4) = 18
	assert policy.apply_kv_lease_bound(10, 95, 100, 1, 10) == 0 // below safety reserve -> 0

	// 3. estimate_hybrid_seat_budget: exact formula + zero-headroom edge case.
	est := policy.estimate_hybrid_seat_budget(policy.SeatBudgetInput{
		free_vram_bytes:           u64(32) * 1024 * 1024 * 1024
		kv_bytes_per_token:        u64(64) * 1024
		gdn_state_bytes_per_seat:  u64(64) * 1024 * 1024
		activation_overhead_bytes: u64(2) * 1024 * 1024 * 1024
		avg_context_tokens:        4096
		safety_fraction:           0.90
		hard_max_seats:            64
	})
	// usable = 0.9*32GiB - 2GiB = 26.8GiB; per_seat = 256MiB + 64MiB = 320MiB => 85 -> clamped to 64
	assert est.max_seats == 64
	assert est.kv_bytes_per_seat == u64(256) * 1024 * 1024
	assert est.bytes_per_seat == u64(320) * 1024 * 1024

	est_zero := policy.estimate_hybrid_seat_budget(policy.SeatBudgetInput{
		free_vram_bytes:           u64(1) * 1024 * 1024 * 1024
		kv_bytes_per_token:        u64(64) * 1024
		gdn_state_bytes_per_seat:  u64(64) * 1024 * 1024
		activation_overhead_bytes: u64(2) * 1024 * 1024 * 1024
		avg_context_tokens:        4096
	})
	assert est_zero.max_seats == 0

	// 4. Per-GPU-class DispatchGuard classification, clamping, and VRAM floor block.
	assert policy.classify_gpu_class('12.0', 95.6, false) == .blackwell_sm120
	assert policy.classify_gpu_class('8.9', 24.0, false) == .ada_sm89
	assert policy.classify_gpu_class('8.6', 24.0, false) == .ampere_sm86
	assert policy.classify_gpu_class('12.0', 32.0, true) == .uma_shared

	mut g_uma := policy.new_dispatch_guard(.uma_shared)
	v_clamp := g_uma.check_dispatch(256, 4096, 4096)
	assert v_clamp.allowed
	assert v_clamp.clamped_rows == 64
	assert v_clamp.clamped_prefill == 1024
	assert v_clamp.reason == 'clamped'

	// Sabotage / VRAM floor breach: must block dispatch and increment blocks_total.
	v_block := g_uma.check_dispatch(8, 512, 256)
	assert !v_block.allowed
	assert v_block.reason == 'vram_below_floor'
	assert g_uma.blocks_total == 1
}

fn test_d10_02_per_kernel_coverage_nvtx_and_stage_profiler() {
	mut cov := telemetry.KernelCoverageWatchdog{
		sm_count:   128
		per_kernel: map[string]telemetry.KernelLaunchStat{}
	}
	cov.record_graph_hit()
	cov.record_kernel_launch('gemv_nvfp4_decode', 128, 42.5)
	assert cov.status() == 'ok' && cov.sm_starved_total == 0
	// Sabotage: >50% SM-starved launches must flip status to warn.
	cov.record_kernel_launch('tiny_starved', 8, 10.0)
	cov.record_kernel_launch('tiny_starved', 4, 12.0)
	assert cov.sm_starved_total == 2 && cov.status() == 'warn'
	assert cov.to_detailed_json().contains('"sm_starved_total":2')
	cov.reset()
	assert cov.per_kernel.len == 0 && cov.status() == 'ok'

	mut nvtx := sys.new_nvtx_tracer_with_config(true, sys.ProfilerConfig{ enable_nvtx: true })
	nvtx.push_range('prefill_attn')
	assert nvtx.active_depth == 1
	nvtx.pop_range()
	nvtx.pop_range() // underflow sabotage guard
	assert nvtx.active_depth == 0 && nvtx.underflows == 1
	nvtx.close()

	mut cs := config.new_config_store(config.RuntimeConfig{ max_batch_size: 4, page_size: 64, chunk_size: 64, max_seq_len: 512 })
	mut pt := kv_core.new_page_table(64, 64, false, false)
	mut ms := store.new_mmap_store('', 1024)
	mut sa := core.new_scheduler(cs, unsafe { &ms }, &pt)
	sa.set_forward_fn(helper_sched_default_forward)
	sa.set_dry_run_accept_cap(0)
	_ = sa.submit_request(core.SubmitReq{ prompt_tokens: [u32(1), 2, 3, 4], max_new_tokens: 3 }) or { panic(err) }
	for _ in 0 .. 10 {
		if sa.jobs.len == 0 {
			break
		}
		_ = sa.step_batch() or { panic(err) }
	}
	sa.stage_prof.record_longctx_sample(32768, 4500.0, 28.5)
	sa.stage_prof.record_tokenize_sample(1024, 256, 120.0)
	sj := sa.stage_prof.summary_json()
	assert sj.contains('"prefill_step"') && sj.contains('"decode_step"') && sj.contains('"tokenize"')
	assert sa.kernel_cov.per_kernel['prefill_batch'].launches >= 1
	assert sa.kernel_cov.per_kernel['decode_verify'].launches >= 1
	prom := sa.export_prometheus()
	assert prom.contains('es_overlap_rounds_total') && prom.contains('es_time_share_yields_total')
}

fn test_d12_05_spec_dist_gate_split_failure_and_stalled_client() {
	// 1. Statistical speculative-sampling distribution equivalence gate + Dirac sabotage proof.
	p := [0.35, 0.25, 0.18, 0.12, 0.06, 0.04]
	q := [0.15, 0.40, 0.10, 0.20, 0.10, 0.05]
	direct := es_cli.simulate_direct_sample(p, u64(0x12345678), 20000)
	spec_ok := es_cli.simulate_leviathan_sample(p, q, u64(0x87654321), 20000, false)
	v_ok := es_cli.evaluate_spec_dist_gate(direct, spec_ok, 0.025, 3.5)
	assert v_ok.passed && v_ok.tvd < 0.025 && v_ok.jsd < 0.002 && v_ok.chi2_per_dof < 3.5

	spec_bad := es_cli.simulate_leviathan_sample(p, q, u64(0x87654321), 20000, true)
	v_bad := es_cli.evaluate_spec_dist_gate(direct, spec_bad, 0.025, 3.5)
	assert !v_bad.passed && v_bad.tvd > 0.05

	// 2. Snapshot split-failure zero-leak reclaim proof.
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size:                   4
		page_size:                        16
		chunk_size:                       16
		max_seq_len:                      512
		recurrent_checkpoint_interval_pp: 16
		gs_mmap_enabled:                  false
		ev_draft_enabled:                 false
	})
	mut pt := kv_core.new_page_table(32, 16, false, false)
	mut ms := store.new_mmap_store('', 1024)
	mut sa := core.new_scheduler(cs, unsafe { &ms }, &pt)
	sa.set_forward_fn(helper_sched_default_forward)
	sa.set_dry_run_accept_cap(0)
	mut snap_calls := 0
	snap_p := &snap_calls
	sa.set_milestone_hooks(fn [snap_p] (slot int, gdn_ptr voidptr, ple_ptr voidptr) !([]i64, int) {
		unsafe {
			(*snap_p)++
			if *snap_p == 2 {
				return error('injected split-failure')
			}
		}
		return [i64(slot)], 0
	}, fn (slot int, gdn_ptr voidptr, ple_ptr voidptr, hist []i64, plen int) ! {}, 4, u64(64), u64(32))
	mut prompt := []u32{cap: 48}
	for i in 0 .. 48 {
		prompt << u32(500 + i)
	}
	_ = sa.submit_request(core.SubmitReq{ prompt_tokens: prompt, max_new_tokens: 4 }) or { panic(err) }
	for _ in 0 .. 20 {
		if sa.jobs.len == 0 {
			break
		}
		_ = sa.step_batch() or { panic(err) }
	}
	assert sa.jobs.len == 0 && snap_calls >= 2 && sa.gdn_milestones.count() <= 1

	// 3. Stalled-client backpressure proof on live OwnerLoop.
	mut cs2 := config.new_config_store(config.RuntimeConfig{ max_batch_size: 4, page_size: 64, chunk_size: 64, max_seq_len: 512 })
	mut pt2 := kv_core.new_page_table(128, 64, false, false)
	mut ms2 := store.new_mmap_store('', 1024)
	mut sa2 := core.new_scheduler(cs2, unsafe { &ms2 }, &pt2)
	sa2.set_forward_fn(helper_sched_default_forward)
	sa2.set_dry_run_accept_cap(0)
	mut lp := core.new_owner_loop(&sa2, .serial)
	lp.start()
	_ = lp.submit_ack(core.SubmitReq{ prompt_tokens: [u32(1), 2, 3], max_new_tokens: 320 }) or { panic(err) }
	ack_ok := lp.submit_ack(core.SubmitReq{ prompt_tokens: [u32(10), 20, 30], max_new_tokens: 12 }) or { panic(err) }
	ch_ok := ack_ok.ch
	mut got := 0
	for _ in 0 .. 500 {
		fr := <-ch_ok or { break }
		got += fr.new_tokens.len
	}
	assert got == 12
	lp.stop()
}

// ===========================================================================
// Per-Item Logic, Adversarial & Sabotage Proofs for
// D8-06, D8-07, D9-01, D9-02, D9-03, D9-04, D9-05, D9-06.
// ===========================================================================

// Moved into src/server/admin/ by Stage-2B-1.
const admin_assets_v_path = 'src/server/admin/admin_assets.v'

fn read_admin_html_aggregate() string {
	mut parts := []string{}
	parts << os.read_file('web/admin.html') or { panic(err) }
	mut partials := os.walk_ext('web/admin/partials', '.html')
	partials.sort()
	if partials.len == 0 {
		panic('no admin html partials found under web/admin/partials')
	}
	for p in partials {
		parts << os.read_file(p) or { panic(err) }
	}
	return parts.join('\n')
}

fn read_admin_js_aggregate() string {
	mut files := os.walk_ext('web/admin/js', '.js')
	files.sort()
	if files.len == 0 {
		panic('no admin js modules found under web/admin/js')
	}
	mut parts := []string{cap: files.len}
	for f in files {
		parts << os.read_file(f) or { panic(err) }
	}
	return parts.join('\n')
}

fn validate_default_hosts_clean(src string) bool {
	idx := src.index('const DEFAULT_HOSTS') or { return false }
	sub := src[idx..]
	end_idx := sub.index('];') or { return false }
	decl := sub[..end_idx + 2]
	if !decl.contains("'this engine', ''") && !decl.contains('"this engine", ""') {
		return false
	}
	if decl.contains('http://') || decl.contains('https://') || decl.contains('ws://')
		|| decl.contains('wss://') || decl.contains("'//") || decl.contains('"//') {
		return false
	}
	return true
}

fn test_d8_06_ecu_governor_psi_oomd_commit_and_affinity() {
	// 1. PowerClockGovernor states + thermal emergency clamp + hysteresis recovery.
	mut gov := policy.new_power_clock_governor()
	idle := gov.evaluate(policy.PowerClockTelemetry{ temp_c: 45.0, power_w: 35.0, tdp_w: 450.0, sm_util_pct: 2.0 })
	assert idle.state == .idle_boost_save && idle.target_sm_mhz == gov.idle_sm_mhz

	nom := gov.evaluate(policy.PowerClockTelemetry{ temp_c: 62.0, power_w: 310.0, tdp_w: 450.0, sm_util_pct: 88.0, active_decodes: 2 })
	assert nom.state == .nominal && nom.target_sm_mhz == gov.max_sm_mhz

	pcap := gov.evaluate(policy.PowerClockTelemetry{ temp_c: 76.0, power_w: 445.0, tdp_w: 450.0, sm_util_pct: 95.0, active_decodes: 4 })
	assert pcap.state == .power_capped && pcap.chunk_scale < 1.0

	emerg := gov.evaluate(policy.PowerClockTelemetry{ temp_c: 55.0, power_w: 200.0, thermal_hw_slow: true, active_decodes: 1 })
	assert emerg.state == .emergency_clamp && emerg.target_sm_mhz == gov.min_sm_mhz && emerg.chunk_scale == f32(0.25)

	// Gradual hysteresis recovery: single nominal step must not jump > 150 MHz.
	recov := gov.evaluate(policy.PowerClockTelemetry{ temp_c: 60.0, power_w: 250.0, tdp_w: 450.0, sm_util_pct: 80.0, active_decodes: 1 })
	assert recov.state == .nominal && recov.target_sm_mhz == gov.min_sm_mhz + 150

	// 2. Linux PSI parser + cgroup v2 + OomdPacer + CommitLimitGuard.
	psi_raw := 'some avg10=12.50 avg60=8.10 avg300=4.00 total=123456\nfull avg10=24.20 avg60=5.00 avg300=1.00 total=7890\n'
	psi := sys.parse_psi_memory(psi_raw)
	assert psi.valid && psi.some_avg10 > 12.0 && psi.full_avg10 > 24.0 && psi.full_total == 7890

	// Adversarial: malformed PSI string must yield valid=false.
	bad_psi := sys.parse_psi_memory('garbage line without psi fields')
	assert !bad_psi.valid

	cg := policy.CgroupMemStats{
		current_bytes: policy.parse_cgroup_mem_value('9500000000')
		max_bytes:     policy.parse_cgroup_mem_value('10000000000')
		valid:         true
	}
	assert cg.utilization_ratio() > 0.94

	mut pacer := policy.OomdPacer{}
	pv := pacer.evaluate(&psi, cg, 40.0)
	assert pv.pause_admissions && pv.reason == 'psi_full_avg10'

	guard := policy.CommitLimitGuard{ min_headroom_bytes: u64(2) * 1024 * 1024 * 1024, max_commit_ratio: 0.90 }
	cv_bad := guard.check(u64(30) * 1024 * 1024 * 1024, u64(32) * 1024 * 1024 * 1024, u64(1) * 1024 * 1024 * 1024)
	assert !cv_bad.allow_alloc && cv_bad.reason == 'commit_headroom_low'
	cv_ok := guard.check(u64(16) * 1024 * 1024 * 1024, u64(64) * 1024 * 1024 * 1024, u64(1) * 1024 * 1024 * 1024)
	assert cv_ok.allow_alloc && cv_ok.chunk_scale == f32(1.0)

	// 3. P-core / L3 CPU thread affinity planner (strict disjointness).
	cores := [
		policy.CpuCoreInfo{ cpu_id: 0, physical_id: 0, l3_domain: 0, numa_node: 0, is_p_core: true, is_smt: false },
		policy.CpuCoreInfo{ cpu_id: 1, physical_id: 0, l3_domain: 0, numa_node: 0, is_p_core: true, is_smt: true },
		policy.CpuCoreInfo{ cpu_id: 2, physical_id: 1, l3_domain: 0, numa_node: 0, is_p_core: true, is_smt: false },
		policy.CpuCoreInfo{ cpu_id: 3, physical_id: 2, l3_domain: 0, numa_node: 0, is_p_core: true, is_smt: false },
		policy.CpuCoreInfo{ cpu_id: 8, physical_id: 8, l3_domain: 1, numa_node: 0, is_p_core: false, is_smt: false },
		policy.CpuCoreInfo{ cpu_id: 9, physical_id: 9, l3_domain: 1, numa_node: 0, is_p_core: false, is_smt: false },
	]
	plan := policy.plan_cpu_affinity(cores, 0, 1, 2, 2)
	assert plan.disjoint
	assert plan.owner_cpus == [0]
	assert plan.http_cpus == [2, 3]
	assert plan.background_cpus == [8, 9]
	assert policy.format_cpu_list(plan.background_cpus) == '8,9'

	// 4. Live Scheduler wiring + sabotage proof (disabled vs enabled ECU supervisor).
	mut cs := config.new_config_store(config.RuntimeConfig{ max_batch_size: 8, page_size: 64, chunk_size: 256, max_seq_len: 1024 })
	mut pt := kv_core.new_page_table(64, 64, false, false)
	mut ms := store.new_mmap_store('', 1024)
	mut s := core.new_scheduler(cs, unsafe { &ms }, &pt)
	s.set_forward_fn(helper_sched_default_forward)
	// Sabotage arm: disabled ECU supervisor does not mutate ecu_chunk_scale.
	s.ecu_sup.enabled = false
	_ = s.apply_ecu_supervision(&policy.EcuInputSnapshot{
		gpu:            policy.PowerClockTelemetry{ temp_c: 95.0, thermal_hw_slow: true }
		psi:            psi
		cgroup:         cg
		base_max_batch: 8
	})
	assert s.ecu_chunk_scale == f32(1.0)
	// Live arm: enabled ECU supervisor throttles Scheduler live state.
	s.ecu_sup.enabled = true
	ev := s.apply_ecu_supervision(&policy.EcuInputSnapshot{
		gpu:            policy.PowerClockTelemetry{ temp_c: 95.0, thermal_hw_slow: true }
		psi:            psi
		cgroup:         cg
		base_max_batch: 8
	})
	assert ev.pressure == .red && ev.pause_admissions
	assert s.ecu_chunk_scale == f32(0.25) && s.ecu_max_batch == 1
}

fn test_d8_07_physics_cost_model_and_cp_placement_solver() {
	hw := policy.HardwarePhysics{
		gpu_count:       1
		vram_per_gpu_mb: 32768
		fp16_tflops:     104.8
		fp4_tflops:      419.0
		hbm_bw_gbps:     1792.0
		pcie_bw_gbps:    64.0
	}
	model := policy.ModelPhysics{
		num_layers:             64
		weight_mb_per_layer:    280.0
		active_mb_per_layer:    64.0
		flops_per_token_layer:  1.2e8
		kv_bytes_per_tok_layer: 1024
		scratch_mb:             1536.0
	}
	cm := policy.new_physics_cost_model(&hw, model)

	// Roofline invariants: offload layers add PCIe latency; larger batch increases decode ms.
	dec_gpu := cm.estimate_decode_step(1, 4096, 64, 0)
	dec_off := cm.estimate_decode_step(1, 4096, 48, 16)
	assert dec_off.offload_ms > 0.0 && dec_off.total_ms > dec_gpu.total_ms
	dec_b8 := cm.estimate_decode_step(8, 4096, 64, 0)
	assert dec_b8.total_ms > dec_gpu.total_ms

	pf_small := cm.estimate_prefill(128, 1, 64, 0)
	pf_big := cm.estimate_prefill(2048, 1, 64, 0)
	assert pf_big.arithmetic_intensity > pf_small.arithmetic_intensity

	// CP-SAT placement solver: feasible schedule wired into Scheduler.
	mut cs := config.new_config_store(config.RuntimeConfig{ max_batch_size: 16, page_size: 64, chunk_size: 2048, max_seq_len: 8192 })
	mut pt := kv_core.new_page_table(128, 64, false, false)
	mut ms := store.new_mmap_store('', 1024)
	mut s := core.new_scheduler(cs, unsafe { &ms }, &pt)
	s.set_forward_fn(helper_sched_default_forward)
	s.placement_solver = policy.new_placement_solver(true, &hw, model)
	sol := s.solve_placement_budget(policy.SolverConstraints{
		max_batch_upper:   8
		min_chunk:         64
		max_chunk:         1024
		avg_seq_len:       4096
		target_itl_ms:     35.0
		vram_reserve_mb:   1024.0
		allow_cpu_offload: false
	})
	assert sol.feasible && sol.gpu_layers == 64 && sol.cpu_layers == 0
	assert sol.optimal_batch >= 1 && sol.optimal_batch <= 8
	assert sol.optimal_chunk >= 64 && sol.optimal_chunk <= 1024
	assert sol.est_decode_ms <= 35.0
	assert s.ecu_max_batch == sol.optimal_batch

	// Adversarial / sabotage proofs:
	// (a) Impossible ITL target must return infeasible with explicit reason.
	unsat_itl := s.placement_solver.solve(policy.SolverConstraints{
		max_batch_upper: 4
		target_itl_ms:   0.01
	})
	assert !unsat_itl.feasible && unsat_itl.infeasible_reason == 'target_itl_ms_infeasible'

	// (b) Reserve + scratch exceeding VRAM must return infeasible.
	unsat_mem := s.placement_solver.solve(policy.SolverConstraints{
		vram_reserve_mb: 32000.0
	})
	assert !unsat_mem.feasible && unsat_mem.infeasible_reason == 'vram_reserve_and_scratch_exceed_total'

	// (c) Default HardwarePhysics matches RTX PRO 6000 WS 96 GiB; presets cover sm_120a, sm_89, sm_87.
	def_hw := policy.HardwarePhysics{}
	assert def_hw.vram_per_gpu_mb == 98304 && def_hw.fp16_tflops == 503.8
	assert def_hw.fp4_tflops == 2015.2 && def_hw.hbm_bw_gbps == 1800.0
	assert def_hw.l2_cache_mb == 128.0 && def_hw.pcie_bw_gbps == 64.0
	p_pro := policy.hardware_physics_for_sku('rtx_pro_6000_ws')
	assert p_pro.vram_per_gpu_mb == def_hw.vram_per_gpu_mb && p_pro.l2_cache_mb == 128.0
	p_5090 := policy.hardware_physics_for_sku('rtx_5090')
	assert p_5090.vram_per_gpu_mb == 32768 && p_5090.fp4_tflops == 1676.0 && p_5090.l2_cache_mb == 96.0
	p_4090 := policy.hardware_physics_for_sku('sm_89')
	assert p_4090.vram_per_gpu_mb == 24576 && p_4090.fp4_tflops == 0.0 && p_4090.l2_cache_mb == 72.0
	p_agx := policy.hardware_physics_for_sku('agx_orin_64g')
	assert p_agx.vram_per_gpu_mb == 65536 && p_agx.fp4_tflops == 0.0 && p_agx.l2_cache_mb == 4.0 && p_agx.hbm_bw_gbps == 204.8
	p_nano := policy.hardware_physics_for_sku('orin_nano_super_8g')
	assert p_nano.vram_per_gpu_mb == 7546 && p_nano.fp4_tflops == 0.0 && p_nano.l2_cache_mb == 2.0 && p_nano.hbm_bw_gbps == 98.11
	cm_agx := policy.new_physics_cost_model(&p_agx, model)
	assert cm_agx.estimate_prefill(128, 1, 64, 0).compute_ms > 0.0
	// Unknown SKU falls back cleanly to RTX PRO 6000 WS default.
	p_unk := policy.hardware_physics_for_sku('unknown_gpu')
	assert p_unk.vram_per_gpu_mb == def_hw.vram_per_gpu_mb && p_unk.fp16_tflops == def_hw.fp16_tflops
}

fn test_d9_01_tp_collectives_link_probe_and_admin_ui() {
	probes_nvlink := [
		policy.LinkProbe{ src_gpu: 0, dst_gpu: 1, bw_gbps: 150.0, lat_us: 2.5, p2p_ok: true, is_nvlink: true },
	]
	p_nccl := policy.plan_tp_topology([0, 1], probes_nvlink, 248320, 16384, false)
	assert p_nccl.valid && p_nccl.backend == .nccl_nonblocking && p_nccl.lm_head_vocab_shard == 124160

	p_zero := policy.plan_tp_topology([0, 1], probes_nvlink, 248320, 16384, true)
	assert p_zero.valid && p_zero.backend == .cuda_p2p_zero_nccl

	// Broken P2P link must fall back to host_staged.
	probes_broken := [
		policy.LinkProbe{ src_gpu: 0, dst_gpu: 1, bw_gbps: 16.0, lat_us: 22.0, p2p_ok: false, is_nvlink: false },
	]
	p_host := policy.plan_tp_topology([0, 1], probes_broken, 248320, 16384, true)
	assert p_host.valid && p_host.backend == .host_staged && p_host.allreduce_us > p_nccl.allreduce_us

	// Adversarial: duplicate GPU ID & empty GPU list rejected.
	assert !policy.plan_tp_topology([]int{}, probes_nvlink, 248320, 16384, true).valid
	assert !policy.plan_tp_topology([0, 0], probes_nvlink, 248320, 16384, true).valid

	// Admin UI DOM/JS hook proof.
	html := read_admin_html_aggregate()
	js := read_admin_js_aggregate()
	assert html.contains('id="d9_tp_panel"') && html.contains('id="d9_tp_backend"') && html.contains('id="d9_tp_probe_btn"')
	assert js.contains('renderD9TpPlan') && js.contains('cuda_p2p_zero_nccl') && js.contains('nccl_nonblocking')
}

fn test_d9_02_pp_sharding_tcp_stage_sync_and_admin_ui() {
	// 16-GPU sharding with exact contiguous layer coverage [0..64).
	mut devs16 := []int{cap: 16}
	for i in 0 .. 16 {
		devs16 << i
	}
	plan16 := policy.plan_pp_shards(devs16, []f64{}, 64)
	assert plan16.valid && plan16.shards.len == 16
	assert plan16.shards[0].layer_lo == 0 && plan16.shards[15].layer_hi == 64
	for i in 1 .. 16 {
		assert plan16.shards[i].layer_lo == plan16.shards[i - 1].layer_hi
	}

	// Adversarial: 17 GPUs must fail.
	mut devs17 := devs16.clone()
	devs17 << 16
	assert !policy.plan_pp_shards(devs17, []f64{}, 64).valid

	// 2-node authenticated TCP --stage LO:HI dual-stage cache sync.
	mut link := policy.TcpStageLink{ lo_layer: 0, hi_layer: 32, stage_epoch: 7, hmac_secret: 'stage-secret-key' }
	mac1 := link.sign_stage_frame(10, 'abc123')
	assert link.verify_and_sync_peer(10, 'abc123', mac1)
	assert link.authenticated && link.cache_seq_ver == 10
	// Sabotage: tampered MAC rejected; regressive seq_ver rejected.
	assert !link.verify_and_sync_peer(11, 'abc123', 'deadbeef')
	mac_old := link.sign_stage_frame(9, 'abc123')
	assert !link.verify_and_sync_peer(9, 'abc123', mac_old)

	// Admin UI DOM/JS hook proof.
	html := read_admin_html_aggregate()
	js := read_admin_js_aggregate()
	assert html.contains('id="d9_pp_panel"') && html.contains('id="d9_pp_devices"') && html.contains('id="d9_pp_stage_range"')
	assert js.contains('renderD9PpPlan') && js.contains('dual_stage_cache_sync')
}

fn test_d9_03_uniep_q8_dispatch_xolp2p_p2pdma_and_admin_ui() {
	counts := [10, 10, 10, 10, 10, 10, 10, 10]
	ep := policy.plan_uniep_q8_dispatch(2, 8, counts, 4096)
	assert ep.valid && ep.experts_per_gpu == [4, 4]
	assert ep.q8_dispatch_bytes < ep.fp16_bytes
	assert ep.imbalance_ratio >= 0.99 && ep.imbalance_ratio <= 1.01

	// xolp2p NVMe->VRAM direct P2PDMA vs fallback arms.
	ok_cfg := policy.NvmeP2pDmaConfig{
		xolp2p_present:   true
		bar1_free_bytes:  u64(256) * 1024 * 1024
		iommu_blocks_p2p: false
		alignment_bytes:  4096
		nvme_bw_gbps:     12.0
	}
	v_ok := policy.evaluate_nvme_p2pdma(ok_cfg, 8192, u64(16) * 1024 * 1024)
	assert v_ok.use_direct_p2pdma && v_ok.path == 'xolp2p_direct'

	// Adversarial/sabotage arms: missing driver, IOMMU block, unaligned offset, BAR1 overflow.
	v_nodrv := policy.evaluate_nvme_p2pdma(policy.NvmeP2pDmaConfig{ ...ok_cfg, xolp2p_present: false }, 8192, 4096)
	assert !v_nodrv.use_direct_p2pdma && v_nodrv.reason == 'xolp2p_driver_absent'
	v_iommu := policy.evaluate_nvme_p2pdma(policy.NvmeP2pDmaConfig{ ...ok_cfg, iommu_blocks_p2p: true }, 8192, 4096)
	assert !v_iommu.use_direct_p2pdma && v_iommu.reason == 'iommu_acs_blocks_p2p'
	v_unalign := policy.evaluate_nvme_p2pdma(ok_cfg, 123, 4096)
	assert !v_unalign.use_direct_p2pdma && v_unalign.reason == 'unaligned_bar1_offset_or_size'
	v_bar1 := policy.evaluate_nvme_p2pdma(ok_cfg, 4096, u64(512) * 1024 * 1024)
	assert !v_bar1.use_direct_p2pdma && v_bar1.reason == 'bar1_aperture_exhausted'

	// Admin UI DOM/JS hook proof.
	html := read_admin_html_aggregate()
	js := read_admin_js_aggregate()
	assert html.contains('id="d9_ep_panel"') && html.contains('id="d9_ep_p2pdma"')
	assert js.contains('renderD9EpPlan') && js.contains('xolp2p_direct')
}

fn test_d9_04_dp_replicas_prefix_affinity_failover_and_admin_ui() {
	mut re := policy.new_replica_engine([0, 1], 4)
	// Disjoint CPU affinity invariant across replicas.
	assert re.replicas[0].cpu_affinity == [0, 1, 2, 3]
	assert re.replicas[1].cpu_affinity == [4, 5, 6, 7]

	// Prefix-affinity routing: first miss warms replica, second hits same replica.
	r1 := re.route_request(u64(0xCAFEBABE))
	assert !r1.used_prefix_hit && !r1.used_failover && r1.replica_id == 0
	r2 := re.route_request(u64(0xCAFEBABE))
	assert r2.used_prefix_hit && r2.replica_id == 0

	// Auto-heal succeeds within max_restarts, then exhausts -> dual-backend failover.
	re.max_restarts = 1
	assert re.mark_fault_and_auto_heal(0)
	assert !re.mark_fault_and_auto_heal(0) // second fault exceeds max_restarts -> stays unhealthy
	assert re.mark_fault_and_auto_heal(1)
	assert !re.mark_fault_and_auto_heal(1)
	rf := re.route_request(u64(0xCAFEBABE))
	assert rf.used_failover && rf.replica_id == -1 && rf.backend_label == 'standby-secondary'

	// Admin UI DOM/JS hook proof.
	html := read_admin_html_aggregate()
	js := read_admin_js_aggregate()
	assert html.contains('id="d9_dp_panel"') && html.contains('id="d9_dp_failover_btn"')
	assert js.contains('renderD9DpRoute') && js.contains('/dev/shm/esv_expert_arena')
}

fn test_d9_05_1p1d_disaggregation_rdma_hmac_and_admin_ui() {
	be_shm := policy.evaluate_1p1d_break_even(8192, 65536, .shm_split_engine, 6.5)
	be_rdma := policy.evaluate_1p1d_break_even(8192, 65536, .rdma_rocev2_qwen4, 6.5)
	be_tcp := policy.evaluate_1p1d_break_even(8192, 65536, .tcp_fallback, 6.5)
	assert be_shm.should_disaggregate && be_rdma.should_disaggregate
	assert be_shm.kv_transfer_ms < be_rdma.kv_transfer_ms && be_rdma.kv_transfer_ms < be_tcp.kv_transfer_ms
	assert !be_tcp.should_disaggregate // TCP transfer slower than interference savings

	// HMAC local cluster control plane: valid, replay-rejected, skew-rejected, tampered-rejected.
	mut auth := policy.ClusterControlAuth{ secret: 'cluster-hmac-secret', max_skew_sec: 30 }
	mac := auth.sign_command('kv_handoff:slot0', 'nonce-1', 1000)
	assert auth.verify_command('kv_handoff:slot0', 'nonce-1', 1000, 1005, mac)
	assert !auth.verify_command('kv_handoff:slot0', 'nonce-1', 1000, 1006, mac) // replay blocked
	mac_skew := auth.sign_command('kv_handoff:slot0', 'nonce-2', 1000)
	assert !auth.verify_command('kv_handoff:slot0', 'nonce-2', 1000, 1099, mac_skew) // skew blocked
	assert !auth.verify_command('kv_handoff:slot0', 'nonce-3', 1000, 1005, '0000') // tampered blocked

	// Admin UI DOM/JS hook proof.
	html := read_admin_html_aggregate()
	js := read_admin_js_aggregate()
	assert html.contains('id="d9_1p1d_panel"') && html.contains('id="d9_1p1d_transport"')
	assert js.contains('renderD91p1d') && js.contains('rdma_rocev2_qwen4')
}

fn test_d9_06_residency_hot_swap_vram_conductor_and_default_hosts_hygiene() {
	// 1. ModelAssessor verdicts.
	fit_vram := policy.assess_model_fit(20000, 2048, 1536, 32768, 1024, 65536)
	assert fit_vram.verdict == .fits_full_vram && fit_vram.headroom_mb > 0
	fit_off := policy.assess_model_fit(36000, 2048, 1536, 32768, 1024, 65536)
	assert fit_off.verdict == .fits_with_offload && fit_off.offload_mb > 0
	fit_oom := policy.assess_model_fit(120000, 2048, 1536, 32768, 1024, 16384)
	assert fit_oom.verdict == .oom_rejected

	// 2. ResidencyController: hot swap, non-draining live VRAM resize, idle eviction, Conductor roles.
	mut rc := policy.new_residency_controller(32768, 1024)
	rc.register_model(policy.ResidentModelSlot{ model_id: 'model-a', worker_pid: 101, role: .laya, vram_mb: 14000, last_used_sec: 100, active_reqs: 1, loaded: true })
	rc.register_model(policy.ResidentModelSlot{ model_id: 'model-b', worker_pid: 102, role: .narrator, vram_mb: 8000, last_used_sec: 100, active_reqs: 0, loaded: true })
	rc.register_model(policy.ResidentModelSlot{ model_id: 'model-shadow', worker_pid: 103, role: .shadow, vram_mb: 4000, last_used_sec: 900, active_reqs: 0, loaded: true })
	assert rc.active_model_id == 'model-a'
	assert rc.shadow_targets() == ['model-shadow']

	// Non-draining live VRAM resize succeeds while active_reqs > 0, rejects collision.
	assert rc.resize_vram_reserve_live(4096) && rc.vram_reserve_mb == 4096
	assert !rc.resize_vram_reserve_live(12000) // 26000 resident + 12000 > 32768

	// Hot swap switches active model atomically; unknown model rejected.
	assert rc.hot_swap('model-b', 1000) && rc.active_model_id == 'model-b' && rc.swap_count == 1
	assert !rc.hot_swap('missing-model', 1000)

	// Idle auto-unload spares active model ('model-b') and busy model ('model-a'), unloads idle >600s only.
	rc.slots[0].active_reqs = 0
	unloaded := rc.evict_idle_models(1000)
	assert unloaded == ['model-a'] && rc.slots[1].loaded && rc.slots[2].loaded

	// 3. Admin UI DOM/JS/embedded asset proof + DEFAULT_HOSTS zero-hardcoded-URL invariant + sabotage proof.
	raw_html := os.read_file('web/admin.html') or { panic(err) }
	raw_js_shim := os.read_file('web/admin.js') or { panic(err) }
	partial_main := os.read_file('web/admin/partials/tab-image-main.html') or { panic(err) }
	partial_modals := os.read_file('web/admin/partials/tab-image-modals.html') or { panic(err) }
	api_sse_js := os.read_file('web/admin/js/core/api-sse.js') or { panic(err) }
	html := read_admin_html_aggregate()
	js := read_admin_js_aggregate()
	assets := os.read_file(admin_assets_v_path) or { panic(err) }
	assert html.contains('id="tab-cluster"') && html.contains('id="d9_residency_panel"') && html.contains('id="d9_res_vram_btn"')
	assert js.contains('renderD9Residency') && js.contains('/v1/vram') && js.contains('wireClusterControlPlane')
	html_sha := sha256.hexhash(raw_html)
	js_sha := sha256.hexhash(raw_js_shim)
	p_main_sha := sha256.hexhash(partial_main)
	p_modals_sha := sha256.hexhash(partial_modals)
	assert !assets.contains('admin_html_b64') && !assets.contains('admin_js_b64')
	assert assets.contains("const admin_html_embed = \$embed_file('../../../web/admin.html')")
	assert assets.contains("const admin_js_embed = \$embed_file('../../../web/admin.js')")
	assert assets.contains("const admin_partial_tab_image_main_embed = \$embed_file('../../../web/admin/partials/tab-image-main.html')")
	assert assets.contains("const admin_partial_tab_image_modals_embed = \$embed_file('../../../web/admin/partials/tab-image-modals.html')")
	assert assets.contains('// sha256(web/admin.html): ${html_sha}')
	assert assets.contains('// sha256(web/admin.js): ${js_sha}')
	assert assets.contains('// sha256(web/admin/partials/tab-image-main.html): ${p_main_sha}')
	assert assets.contains('// sha256(web/admin/partials/tab-image-modals.html): ${p_modals_sha}')
	assert assets.contains("pub fn admin_html() string {\n\treturn admin_html_embed.to_string().replace('<!-- __PARTIAL:tab-image-main.html__ -->', admin_partial_tab_image_main_embed.to_string()).replace('<!-- __PARTIAL:tab-image-modals.html__ -->', admin_partial_tab_image_modals_embed.to_string())\n}")
	assert assets.contains('pub fn admin_js() string {\n\treturn admin_js_embed.to_string()\n}')
	assert validate_default_hosts_clean(api_sse_js)
	// Sabotage proof: validator MUST reject a hardcoded URL in DEFAULT_HOSTS.
	sabotaged := "const DEFAULT_HOSTS = [['this engine', ''], ['bad', 'http://example.invalid:8888']];"
	assert !validate_default_hosts_clean(sabotaged)
}

fn test_stop_clipper_flush_complete_utf8_on_length() {
	// 4-byte emoji U+1F600 = F0 9F 98 80; feed ASCII + first 2 bytes of emoji, then length-finish.
	mut c := core.new_stop_clipper(['END'])
	partial := [u8(`h`), `i`, 0xF0, 0x9F].bytestr()
	emitted := c.feed(partial)
	assert emitted == 'hi'
	assert c.flush_complete_utf8() == ''

	// StreamDecoder.on_step drops incomplete UTF-8 tail when finish_reason == "length".
	mut dec := core.new_stream_decoder(1, []string{})
	fr := dec.on_step(core.StepOutput{
		job_id:        1
		step_index:    1
		new_tokens:    [u32(1)]
		finished:      true
		finish_reason: 'length'
	}, fn (_ []u32) string {
		return [u8(`o`), `k`, 0xE2, 0x82].bytestr()
	})
	assert fr.finished
	assert fr.finish_reason == 'length'
	assert fr.content == 'ok'
}

fn test_context_budget_reasoning_effort_sync() {
	b_dis := policy.compute_request_context_budget(policy.RequestBudgetInput{ prompt_tokens: 100, reasoning_effort: 'disabled' })
	assert b_dis.effective_max_output == 2048
	b_min := policy.compute_request_context_budget(policy.RequestBudgetInput{ prompt_tokens: 100, reasoning_effort: 'minimal' })
	assert b_min.effective_max_output == 512
	b_high := policy.compute_request_context_budget(policy.RequestBudgetInput{ prompt_tokens: 100, reasoning_effort: 'high' })
	assert b_high.effective_max_output == 8192
	b_max := policy.compute_request_context_budget(policy.RequestBudgetInput{ prompt_tokens: 100, reasoning_effort: 'max' })
	assert b_max.effective_max_output == 32768
}
