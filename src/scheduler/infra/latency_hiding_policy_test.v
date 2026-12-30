// Scope: CPU unit and integration proofs for latency-hiding scheduler policies and coprime watchdog jitter.
// Targets: LateCommitPacer, BatchPrefixHoldback, should_admit_refill, OverlapScheduler, AdmissionAccounting, select_coprime_prime_periods, optimal_phase_offsets, new_coprime_watchdog_schedule, is_task_due, due_tasks, new_resilience_watchdog, step.
// Verifies lead-time estimation with 0.9 overrun shrink, 32-token 1-round prefix holdback,
// batch-aware refill gating (max_running / 8 for max_running >= 128), and 0/10,000 triple-beat
// collisions under coprime-prime + optimal phase jitter vs harmonic baseline.
module infra

import math
import scheduler.policy

fn test_late_commit_pacer_formula_and_overrun_shrink() {
	mut p := policy.new_late_commit_pacer()
	// Exact formula: lead_factor * host_launch + lead_margin + lead_share * step_dur
	// Default: 1.0 * 1_000_000 + 250_000 + 0.15 * 10_000_000 = 2_750_000 ns
	lead0 := p.estimate_lead_ns(1_000_000, 10_000_000)
	assert lead0 == 2_750_000

	// On-time completion keeps lead_factor at 1.0 and increments on_time_count.
	assert p.can_late_commit(3_000_000, 1_000_000, 10_000_000)
	assert !p.can_late_commit(2_000_000, 1_000_000, 10_000_000)
	assert !p.can_late_commit(0, 1_000_000, 10_000_000)

	// Overrun shrinks lead_factor by 0.9:
	// 0.9 * 1_000_000 + 250_000 + 0.15 * 10_000_000 = 2_650_000 ns
	lead1 := p.observe_step(1_000_000, 10_000_000, true)
	assert math.abs(p.lead_factor - 0.9) < 1e-9
	assert lead1 == 2_650_000
	assert p.overrun_count == 1

	// Second overrun shrinks lead_factor to 0.81:
	// 0.81 * 1_000_000 + 250_000 + 0.15 * 10_000_000 = 2_560_000 ns
	lead2 := p.observe_step(1_000_000, 10_000_000, true)
	assert math.abs(p.lead_factor - 0.81) < 1e-9
	assert lead2 == 2_560_000
	assert p.overrun_count == 2

	// Prompt arriving with 2_600_000 ns remaining now slips in behind step N.
	assert p.can_late_commit(2_600_000, 1_000_000, 10_000_000)

	// Repeated overruns clamp at min_lead_factor (0.25).
	for _ in 0 .. 40 {
		_ = p.observe_step(1_000_000, 10_000_000, true)
	}
	assert math.abs(p.lead_factor - p.min_lead_factor) < 1e-9

	// On-time step gently recovers lead_factor toward 1.0.
	prev_f := p.lead_factor
	_ = p.observe_step(1_000_000, 10_000_000, false)
	assert p.lead_factor > prev_f
	assert p.on_time_count == 1
}

fn test_overlap_scheduler_pacer_wiring() {
	mut ov := new_overlap_scheduler()
	assert ov.stats().last_lead_ns == 0
	assert ov.stats().pacer_overruns == 0

	lead := ov.observe_step_timing(500_000, 8_000_000, true)
	// 0.9 * 500_000 + 250_000 + 0.15 * 8_000_000 = 1_900_000
	assert lead == 1_900_000
	st := ov.stats()
	assert st.last_lead_ns == 1_900_000
	assert st.pacer_overruns == 1
	assert ov.can_late_commit_prompt(2_000_000, 500_000, 8_000_000)
	assert !ov.can_late_commit_prompt(1_500_000, 500_000, 8_000_000)
}

fn test_batch_prefix_holdback_32_token_chained_hashes_and_1_round_release() {
	mut shared_a := []u32{len: 64}
	mut shared_b := []u32{len: 64}
	mut diff_32 := []u32{len: 64}
	for i in 0 .. 64 {
		shared_a[i] = u32(100 + i)
		shared_b[i] = u32(100 + i)
		diff_32[i] = u32(100 + i)
	}
	// Diverge only after token 32 for shared_b; diverge inside first 32 for diff_32.
	shared_b[40] = 9999
	diff_32[31] = 8888

	ha_blocks := policy.chained_block_hashes_32(shared_a)
	hb_blocks := policy.chained_block_hashes_32(shared_b)
	assert ha_blocks.len == 2
	assert hb_blocks.len == 2
	assert ha_blocks[0] == hb_blocks[0]
	assert ha_blocks[1] != hb_blocks[1]

	// Fewer than 32 uncached tokens -> 0 (not eligible for holdback).
	short_toks := []u32{len: 31, init: u32(index + 1)}
	assert policy.uncached_leading_block_hash(short_toks, 0) == 0
	assert policy.uncached_leading_block_hash(shared_a, 33) == 0

	// Identical leading 32 uncached tokens match; differing 32nd token does not.
	h_a := policy.uncached_leading_block_hash(shared_a, 0)
	h_b := policy.uncached_leading_block_hash(shared_b, 0)
	h_diff := policy.uncached_leading_block_hash(diff_32, 0)
	assert h_a != 0
	assert h_a == h_b
	assert h_a != h_diff

	// Cached prefix offset chains context into the uncached 32-token block.
	h_a_off := policy.uncached_leading_block_hash(shared_a, 16)
	h_b_off := policy.uncached_leading_block_hash(shared_b, 16)
	assert h_a_off != 0
	assert h_a_off != h_b_off // token 40 falls inside [16..48)

	// Direct unit check on BatchPrefixHoldback: 1-round holdback + expiry + retire.
	mut hb := policy.new_batch_prefix_holdback()
	admitted_set := {
		h_a: true
	}
	assert hb.should_hold_back(20, h_b, admitted_set, 5)
	assert hb.should_hold_back(20, h_b, admitted_set, 5) // same step remains held
	assert !hb.should_hold_back(20, h_b, admitted_set, 6) // next step releases
	assert !hb.should_hold_back(21, 0, admitted_set, 6) // zero hash never holds
	hb.retire(20)

	// 1-round holdback behavior via AdmissionAccounting.admit:
	mut adm := new_admission_accounting()
	ctx1 := StepCtxMirror{
		waiting_fifo: [
			WaitingJob{
				job_id:               1
				prompt_left:          64
				max_new:              32
				submit_seq:           1
				uncached_prefix_hash: h_a
			},
			WaitingJob{
				job_id:               2
				prompt_left:          64
				max_new:              32
				submit_seq:           2
				uncached_prefix_hash: h_b
			},
			WaitingJob{
				job_id:               3
				prompt_left:          64
				max_new:              32
				submit_seq:           3
				uncached_prefix_hash: h_diff
			},
		]
		running_set:  map[int]bool{}
		page_budget:  100
		max_batch:    8
		page_size:    256
		draft_width:  0
		sched_mode:   'continuous'
		step_index:   1
	}
	res1 := adm.admit(ctx1)
	// Job 1 admits, job 2 is held back 1 round (shares >=32 uncached prefix), job 3 admits.
	assert res1.admitted == [1, 3]
	assert adm.prefix_holdback.held_count == 1

	// On step 2, even if a higher-priority request (job 4) with the same prefix
	// hash admits ahead of job 2, job 2's 1-round holdback has expired so job 2
	// must be released and admitted in the same round.
	ctx2 := StepCtxMirror{
		waiting_fifo: [
			WaitingJob{
				job_id:               4
				prompt_left:          64
				max_new:              32
				submit_seq:           1
				priority:             .interactive
				uncached_prefix_hash: h_a
			},
			WaitingJob{
				job_id:               2
				prompt_left:          64
				max_new:              32
				submit_seq:           2
				uncached_prefix_hash: h_b
			},
		]
		running_set:  {
			1: true
			3: true
		}
		page_budget:  100
		max_batch:    8
		page_size:    256
		draft_width:  0
		sched_mode:   'continuous'
		step_index:   2
	}
	res2 := adm.admit(ctx2)
	assert 4 in res2.admitted
	assert 2 in res2.admitted

	adm.retire(2)
	assert 2 !in adm.prefix_holdback.held_at_step
}

fn test_should_admit_refill_batch_gating() {
	// Small max_running (< 128) admits immediately as soon as any slot is free.
	assert policy.should_admit_refill(63, 64, 1, false)
	assert !policy.should_admit_refill(64, 64, 1, false)
	assert !policy.should_admit_refill(10, 64, 0, false)

	// Large max_running (>= 128) requires max_running / 8 free slots unless idle or starving.
	// max_running = 128 -> threshold = 16 free slots.
	assert !policy.should_admit_refill(127, 128, 4, false) // 1 free < 16
	assert !policy.should_admit_refill(113, 128, 4, false) // 15 free < 16
	assert policy.should_admit_refill(112, 128, 4, false) // 16 free >= 16
	assert policy.should_admit_refill(127, 128, 1, true) // starving overrides gate
	assert policy.should_admit_refill(0, 128, 1, false) // idle engine always admits

	// max_running = 256 -> threshold = 32 free slots.
	assert !policy.should_admit_refill(225, 256, 2, false) // 31 free < 32
	assert policy.should_admit_refill(224, 256, 2, false) // 32 free >= 32

	// End-to-end through AdmissionAccounting.admit with max_batch = 128.
	mut adm := new_admission_accounting()
	mut running_120 := map[int]bool{}
	for i in 1000 .. 1120 {
		running_120[i] = true
	}
	res_deferred := adm.admit(StepCtxMirror{
		waiting_fifo: [
			WaitingJob{
				job_id:      1
				prompt_left: 32
				max_new:     32
				submit_seq:  1
			},
		]
		running_set:  running_120
		page_budget:  1000
		max_batch:    128
		page_size:    256
		sched_mode:   'continuous'
		step_index:   10
	})
	// 8 free slots < 128/8=16 -> deferred to avoid 1-by-1 mode switch.
	assert res_deferred.admitted.len == 0

	mut running_112 := map[int]bool{}
	for i in 1000 .. 1112 {
		running_112[i] = true
	}
	res_batched := adm.admit(StepCtxMirror{
		waiting_fifo: [
			WaitingJob{
				job_id:      1
				prompt_left: 32
				max_new:     32
				submit_seq:  1
			},
		]
		running_set:  running_112
		page_budget:  1000
		max_batch:    128
		page_size:    256
		sched_mode:   'continuous'
		step_index:   11
	})
	// 16 free slots >= 128/8=16 -> admitted.
	assert res_batched.admitted == [1]
}

fn test_coprime_watchdog_jitter_zero_triple_collisions_over_10k_ticks() {
	ticks := 10_000
	harmonic := [16, 32, 64]
	mut harmonic_collisions := 0
	for t := 0; t < ticks; t++ {
		if t % harmonic[0] == 0 && t % harmonic[1] == 0 && t % harmonic[2] == 0 {
			harmonic_collisions++
		}
	}
	assert harmonic_collisions >= 50, 'expected harmonic baseline >= 50 collisions, got ${harmonic_collisions}'

	// Default ResilienceWatchdog uses coprime primes >= [16, 32, 64] -> [17, 37, 67].
	mut wd := new_resilience_watchdog([]int{})!
	assert wd.schedule.periods == [17, 37, 67]
	assert wd.schedule.super_period == u64(17 * 37 * 67)
	assert wd.schedule.phases.len == 3
	for t := 0; t < ticks; t++ {
		due := wd.step()
		assert due.len < 3, 'unexpected triple-beat collision at tick ${t}: ${due}'
		// Verify is_task_due agrees with due_tasks for all valid indices and fails closed on OOB.
		for idx in 0 .. wd.schedule.periods.len {
			assert wd.schedule.is_task_due(idx, u64(t)) == (idx in wd.schedule.due_tasks(u64(t)))
		}
		assert !wd.schedule.is_task_due(-1, u64(t))
		assert !wd.schedule.is_task_due(3, u64(t))
	}
	assert wd.triple_collisions == 0
	assert wd.identity_checks > 500
	assert wd.stats_publishes > 250
	assert wd.rtt_audits > 140

	// Verify invalid negative/OOB phase or non-positive period fails closed in is_task_due.
	bad_sched := CoprimeWatchdogSchedule{
		periods: [0, 7, 11]
		phases:  [0, -1, 11]
	}
	assert !bad_sched.is_task_due(0, 0)
	assert !bad_sched.is_task_due(1, 0)
	assert !bad_sched.is_task_due(2, 0)

	// Direct check on compact coprime triple [23, 29, 31] (L = 20,677 > 2 * 10,000):
	// assert phase bounds and that simultaneous CRT alignment falls in [L/2, L).
	compact_periods := [23, 29, 31]
	compact_super := 23 * 29 * 31
	compact_phases := optimal_phase_offsets(compact_periods)!
	for i in 0 .. compact_periods.len {
		assert compact_phases[i] >= 0 && compact_phases[i] < compact_periods[i]
	}
	mut compact_hits := 0
	mut first_align := -1
	for t := 0; t < compact_super; t++ {
		if t % 23 == compact_phases[0] && t % 29 == compact_phases[1]
			&& t % 31 == compact_phases[2] {
			if first_align < 0 {
				first_align = t
			}
			if t < ticks {
				compact_hits++
			}
		}
	}
	assert compact_hits == 0
	assert first_align >= compact_super / 2 && first_align < compact_super

	// Large-product overflow witness checks (including exact max_i64 = 9_223_372_036_854_775_807).
	large_periods := [1_000_003, 1_000_033, 1_000_037]
	large_phases := optimal_phase_offsets(large_periods)!
	assert large_phases.len == 3
	for i in 0 .. large_periods.len {
		assert large_phases[i] >= 0 && large_phases[i] < large_periods[i]
	}
	max_i64_periods := [49, 73, 127, 337, 92737, 649657]
	max_i64_phases := optimal_phase_offsets(max_i64_periods)!
	assert max_i64_phases.len == max_i64_periods.len
	for i in 0 .. max_i64_periods.len {
		assert max_i64_phases[i] >= 0 && max_i64_phases[i] < max_i64_periods[i]
	}

	// CowStatsChannel preserves caller-supplied keys verbatim and publishes typed watchdog fields.
	mut ch := CowStatsChannel{}
	ch.publish({
		'watchdog_due_count':         i64(777)
		'watchdog_triple_collisions': i64(999)
	})
	mut snap := ch.read()
	assert snap.payload['watchdog_due_count'] == 777
	assert snap.payload['watchdog_triple_collisions'] == 999
	assert snap.watchdog_triple_collisions == 0
	mut seen_due := false
	for _ in 0 .. 100 {
		ch.publish({
			'watchdog_due_count': i64(777)
		})
		snap = ch.read()
		assert snap.payload['watchdog_due_count'] == 777
		assert snap.watchdog_triple_collisions == 0
		assert snap.watchdog_due.len < 3
		if snap.watchdog_due.len > 0 {
			seen_due = true
		}
	}
	assert seen_due
	// Returned watchdog_due slice must be an independent clone (distinct backing buffer).
	mut snap_with_due := ch.read()
	for _ in 0 .. 100 {
		if snap_with_due.watchdog_due.len > 0 {
			break
		}
		ch.publish({
			'watchdog_due_count': i64(777)
		})
		snap_with_due = ch.read()
	}
	assert snap_with_due.watchdog_due.len > 0
	wd_due, wd_coll := ch.read_watchdog_state()
	assert wd_due == snap_with_due.watchdog_due
	assert wd_coll == 0
	assert voidptr(wd_due.data) != voidptr(ch.cur.watchdog_due.data)
	orig_due := snap_with_due.watchdog_due.clone()
	assert voidptr(snap_with_due.watchdog_due.data) != voidptr(ch.cur.watchdog_due.data)
	ch.publish({
		'watchdog_due_count': i64(777)
	})
	assert snap_with_due.watchdog_due == orig_due

	// Check distinct prime selection handles duplicate bases and small inputs cleanly.
	assert select_coprime_prime_periods([1, 2, 2, 4])! == [2, 3, 5, 7]
	assert optimal_phase_offsets([17])! == [0]
	custom_sched := new_coprime_watchdog_schedule([20, 40, 80])!
	assert custom_sched.periods == [23, 41, 83]
	for t := 0; t < ticks; t++ {
		assert custom_sched.due_tasks(u64(t)).len < 3
	}

	// Fail-closed guards on invalid/non-coprime/overflowing specs.
	if _ := select_coprime_prime_periods([]int{}) {
		assert false, 'empty base_periods must fail closed'
	}
	if _ := select_coprime_prime_periods([0, 10]) {
		assert false, 'zero base period must fail closed'
	}
	if _ := select_coprime_prime_periods([-5, 10]) {
		assert false, 'negative base period must fail closed'
	}
	if _ := select_coprime_prime_periods([1_000_001]) {
		assert false, 'base period > max_coprime_base_period must fail closed'
	}
	if _ := optimal_phase_offsets([4, 6]) {
		assert false, 'non-coprime periods must fail closed'
	}
	if _ := optimal_phase_offsets([1, 3]) {
		assert false, 'period < 2 must fail closed'
	}
	if _ := optimal_phase_offsets([1_000_003, 1_000_033, 1_000_037, 1_000_039]) {
		assert false, 'super_period overflow must fail closed'
	}
}
