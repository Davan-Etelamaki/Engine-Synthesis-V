// Scope: Unit tests for scheduler resilience helpers (PID identity, WAL interrupted recovery, flush-before-cancel, lock-free stats, HWM 5%, priority divisor, RFC 6298 RTT clamp).
// Targets: parse_proc_stat_start_ticks, read_proc_identity, proc_identity_matches, recover_interrupted_wal_jobs, LockFreeCounter, CowStatsChannel, GaugeGuard, HighWaterMarkTracker, effective_priority_cost, Rfc6298RttEstimator.
// Invariants: malformed /proc lines fail closed, running WAL entries become interrupted, GaugeGuard never underflows, HWM ignores <5% jitter, RFC 6298 clamps RTO and rejects NaN/Inf/negative samples.
module core

import config
import draft.store
import kv.core as kv_core
import math
import os
import scheduler.infra

fn test_proc_identity_parsing_and_matching() {
	// Handles comm containing spaces and parentheses.
	sample := '1234 (worker (gpu) 0) R 1 1234 1234 0 -1 4194304 100 0 0 0 10 5 0 0 20 0 4 0 987654321 4096 100'
	ticks, ok := infra.parse_proc_stat_start_ticks(sample)
	assert ok
	assert ticks == 987654321

	_, bad_short := infra.parse_proc_stat_start_ticks('1234 (short) R 1 2 3')
	assert !bad_short
	_, bad_num := infra.parse_proc_stat_start_ticks('1234 (bad) R 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 notanumber')
	assert !bad_num

	self_id := infra.read_proc_identity(os.getpid())
	assert self_id.valid
	assert self_id.boot_id.len > 0
	assert self_id.start_ticks > 0
	assert infra.proc_identity_matches(self_id, self_id)
	assert !infra.proc_identity_matches(self_id, infra.ProcIdentity{
		boot_id:     self_id.boot_id
		start_ticks: self_id.start_ticks + 1
		valid:       true
	})
	assert !infra.proc_identity_matches(infra.ProcIdentity{}, infra.ProcIdentity{})
	assert !infra.read_proc_identity(0).valid
}

fn test_wal_run_queue_interrupted_recovery() {
	entries := [
		infra.WalRunQueueEntry{ job_id: 1, state: .queued },
		infra.WalRunQueueEntry{ job_id: 2, state: .running },
		infra.WalRunQueueEntry{ job_id: 3, state: .completed },
		infra.WalRunQueueEntry{ job_id: 4, state: .running },
		infra.WalRunQueueEntry{ job_id: 5, state: .cancelled },
	]
	recovered, interrupted := infra.recover_interrupted_wal_jobs(entries)
	assert interrupted == [2, 4]
	assert recovered[0].state == .queued
	assert recovered[1].state == .interrupted
	assert recovered[2].state == .completed
	assert recovered[3].state == .interrupted
	assert recovered[4].state == .cancelled
}

fn test_lock_free_counter_cow_channel_gauge_hwm_priority_and_rfc6298() {
	mut cnt := infra.LockFreeCounter{}
	assert cnt.add(3) == 3
	assert cnt.add(4) == 7
	assert cnt.load() == 7

	mut ch := infra.CowStatsChannel{}
	mut src_map := { 'a': i64(10) }
	v1 := ch.publish(src_map)
	assert v1 == 1
	// Mutating caller map after publish must not corrupt published snapshot.
	src_map['a'] = 999
	s1 := ch.read()
	assert s1.version == 1 && s1.payload['a'] == 10

	mut g := infra.GaugeGuard{}
	assert g.enter() == 1
	assert g.enter() == 2
	assert g.exit() == 1
	assert g.exit() == 0
	assert g.exit() == 0 // never underflows
	assert g.current() == 0

	mut hwm := infra.HighWaterMarkTracker{}
	assert !hwm.observe(0)
	assert hwm.observe(100)
	assert !hwm.observe(104) // +4% < 5%
	assert hwm.observe(105) // +5% updates
	assert hwm.mark == 105
	assert !hwm.observe(50)

	// Near-max_u64 boundary must never overflow u64 multiplication.
	max_u64 := ~u64(0)
	mut hwm_hi := infra.HighWaterMarkTracker{
		mark: max_u64 - u64(100)
	}
	assert !hwm_hi.observe(max_u64 - u64(50))
	assert hwm_hi.mark == max_u64 - u64(100)
	// Exact 5% threshold above a large u64 value updates cleanly without overflow.
	base_hi := u64(1) << 62
	mut hwm_big := infra.HighWaterMarkTracker{
		mark: base_hi
	}
	five_pct_hi := base_hi / 20 + if base_hi % 20 != 0 { u64(1) } else { u64(0) }
	assert !hwm_big.observe(base_hi + five_pct_hi - 1)
	assert hwm_big.observe(base_hi + five_pct_hi)
	assert hwm_big.mark == base_hi + five_pct_hi

	assert infra.high_priority_divisor == 2
	assert infra.effective_priority_cost(10, true) == 5
	assert infra.effective_priority_cost(11, true) == 6
	assert infra.effective_priority_cost(10, false) == 10

	mut rtt := infra.Rfc6298RttEstimator{}
	r1 := rtt.observe(100.0) or { panic(err) }
	assert r1 == 300.0 // 100 + 4 * 50
	r2 := rtt.observe(100.0) or { panic(err) }
	assert r2 < r1
	r_hi := rtt.observe(50_000.0) or { panic(err) }
	assert r_hi == rtt.max_rto_ms
	mut bad_err := false
	_ = rtt.observe(math.nan()) or {
		bad_err = true
		0.0
	}
	assert bad_err
	bad_err = false
	_ = rtt.observe(-1.0) or {
		bad_err = true
		0.0
	}
	assert bad_err
}

fn test_scheduler_recover_interrupted_run_queue_and_owner_resilience_snapshot() {
	mut pt := kv_core.new_page_table(16, 256, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 4
		max_seq_len:    32768
		page_size:      256
		chunk_size:     4096
	})
	mut s := new_scheduler(cfg_store, unsafe { &st }, &pt)
	s.jobs = [
		Job{ id: 1, finished: true },
		Job{ id: 2, is_generating: true },
		Job{ id: 3, prompt_left: 4 },
		Job{ id: 4, cancelled: true },
		Job{ id: 5 },
	]
	interrupted := s.recover_interrupted_run_queue()
	assert interrupted == [2, 3]
	assert !s.jobs[0].faulted
	assert s.jobs[1].faulted && s.jobs[1].finish_reason == 'interrupted_during_recovery'
	assert s.jobs[2].faulted && s.jobs[2].finish_reason == 'interrupted_during_recovery'
	assert !s.jobs[3].faulted
	assert !s.jobs[4].faulted

	mut ol := new_owner_loop(&s, .serial)
	pid := ol.process_identity()
	assert pid.valid
	ol.verify_resilience_identity()
	ol.record_resilience_admit()
	ol.budget.begin_iteration()
	ol.budget.consume_us(420)
	ol.budget.record_blocked(150)
	ol.publish_resilience_stats(420_000, 7)
	snap := ol.resilience_stats_snapshot()
	assert snap.version == 1
	assert snap.payload['active_jobs'] == 1
	assert snap.payload['admitted_total'] == 1
	assert snap.payload['kv_hwm_pages'] == 7
	assert snap.payload['last_step_us'] == 420
	assert snap.payload['blocked_ticks'] == 1
	assert snap.payload['blocked_total_us'] == 150
	ol.record_resilience_retire()
	assert ol.active_jobs_gauge.current() == 0

	// Interactive lane uses effective_priority_cost to halve starvation wait window
	// without shrinking actual KV page reservation.
	mut adm := infra.new_admission_accounting()
	w := infra.starvation_window(4)
	half_w := int(infra.effective_priority_cost(i64(w), true))
	adm.last_eligible_step[10] = 0
	adm.last_eligible_step[11] = 0
	res := adm.admit(infra.StepCtxMirror{
		waiting_fifo: [
			infra.WaitingJob{ job_id: 10, prompt_left: 100, max_new: 10, reserved_pages: 8, priority: .interactive },
			infra.WaitingJob{ job_id: 11, prompt_left: 100, max_new: 10, reserved_pages: 8, priority: .normal },
		]
		page_budget:  4
		max_batch:    4
		page_size:    256
		sched_mode:   'continuous'
		step_index:   u64(half_w)
	})
	assert res.forced == [10]
	assert res.admitted == [10]
}
