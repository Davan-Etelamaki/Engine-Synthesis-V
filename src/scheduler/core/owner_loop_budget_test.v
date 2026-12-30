// Scope: Monotonic deadline anchoring, intrusive splay timeout tree, and integer rlimit budget state for OwnerLoop.
// Targets: MonotonicClockAnchor, OwnerTimeoutTree, OwnerBudgetState, OwnerLoop.expire_due_jobs.
// Invariants: deterministic (deadline_ns, seq) expiry order, zero node-pool growth across reuse cycles, monotonic deadline isolation, tail-step reserve enforcement, TTL-cached config snapshot.
module core

import config
import draft.store
import kv.core as kv_core
import sync.stdatomic
import sys
import time

fn test_monotonic_clock_anchor_and_deadline_resolution() {
	mut anchor := new_monotonic_clock_anchor_at(1_700_000_000_000, 5_000_000_000)
	// Explicit monotonic deadline always overrides legacy wall-clock deadline_ms.
	dl_mono := anchor.resolve_deadline_ns(5_050_000_000, 1_600_000_000_000, 5_000_000_000)
	assert dl_mono == 5_050_000_000
	// Legacy deadline_ms maps cleanly via the cached anchor without re-reading wall clock.
	dl_mapped := anchor.resolve_deadline_ns(0, 1_700_000_000_250, 5_010_000_000)
	assert dl_mapped == 5_250_000_000
	assert anchor.resolve_deadline_ns(0, 0, 5_010_000_000) == 0

	now_mono := time.sys_mono_now()
	assert !is_cmd_expired_at(&OwnerCmd{ kind: .submit, deadline_ns: now_mono + 60_000_000_000 }, mut
		anchor, now_mono)
	assert is_cmd_expired_at(&OwnerCmd{ kind: .submit, deadline_ns: now_mono - 1 }, mut anchor,
		now_mono)
}

fn test_owner_timeout_tree_order_tie_break_cancel_and_reuse() {
	// Non-positive initial_cap defaults cleanly to 64 pre-allocated nodes.
	def_zero := new_owner_timeout_tree(0)
	assert def_zero.nodes.len == 64 && def_zero.free_nodes.len == 64
	def_neg := new_owner_timeout_tree(-1)
	assert def_neg.nodes.len == 64 && def_neg.free_nodes.len == 64

	mut tree := new_owner_timeout_tree(8)
	// Identical deadlines must pop in deterministic FIFO insertion order (seq).
	tree.insert(10, 1000)
	tree.insert(20, 500)
	tree.insert(30, 1000)
	tree.insert(40, 200)
	tree.insert(50, 1000)
	assert tree.active == 5

	// Re-inserting an existing job updates its deadline cleanly without leaking a node.
	tree.insert(10, 300)
	assert tree.active == 5

	// Cancelling removes the node cleanly and returns false on duplicate cancel.
	assert tree.cancel(20)
	assert !tree.cancel(20)
	assert tree.active == 4

	mut expired := []int{}
	n1 := tree.pop_expired(350, mut expired)
	assert n1 == 2
	assert expired == [40, 10]
	assert tree.active == 2

	n2 := tree.pop_expired(1000, mut expired)
	assert n2 == 2
	assert expired == [30, 50]
	assert tree.active == 0
	assert tree.root == -1

	// 200 insert/expire cycles must reuse the initial free-list without growing nodes.
	initial_len := tree.nodes.len
	for i in 0 .. 200 {
		jid := 1000 + i
		tree.insert(jid, i64(i + 1) * 10)
		got := tree.pop_expired(i64(i + 1) * 10, mut expired)
		assert got == 1
		assert expired[0] == jid
	}
	assert tree.nodes.len == initial_len
	assert tree.active == 0

	// Node-cap enforcement: inserting past owner_timeout_tree_max_nodes refuses cleanly.
	mut capped := new_owner_timeout_tree(owner_timeout_tree_max_nodes + 64)
	assert capped.nodes.len == owner_timeout_tree_max_nodes
	for i in 0 .. owner_timeout_tree_max_nodes {
		capped.insert(i, i64(i + 1) * 10)
	}
	assert capped.active == owner_timeout_tree_max_nodes
	capped.insert(owner_timeout_tree_max_nodes + 1, 999_999)
	assert capped.active == owner_timeout_tree_max_nodes
	assert capped.nodes.len == owner_timeout_tree_max_nodes
	assert (owner_timeout_tree_max_nodes + 1) !in capped.job_to_node
	assert capped.cancel(0)
	capped.insert(owner_timeout_tree_max_nodes + 1, 999_999)
	assert capped.active == owner_timeout_tree_max_nodes
	assert (owner_timeout_tree_max_nodes + 1) in capped.job_to_node

	// 4-node zig-zag (left-of-right) splay rotation check:
	// gg(50) -> right g(100) -> right p(300) -> left x(200), g.left == -1.
	// Distinguishes zig-zag (rotate_right(p); rotate_left(g) => x.left == gg)
	// from wrong zig-zig (rotate_right(g) no-op; rotate_right(p) => x.left == g).
	mut zig := new_owner_timeout_tree(8)
	gg := zig.alloc_node(1, 50)
	g := zig.alloc_node(2, 100)
	p := zig.alloc_node(4, 300)
	x := zig.alloc_node(3, 200)
	zig.root = gg
	zig.nodes[gg].right = g
	zig.nodes[g].parent = gg
	zig.nodes[g].right = p
	zig.nodes[p].parent = g
	zig.nodes[p].left = x
	zig.nodes[x].parent = p
	zig.job_to_node[1] = gg
	zig.job_to_node[2] = g
	zig.job_to_node[4] = p
	zig.job_to_node[3] = x
	zig.active = 4
	zig.splay(x)
	assert zig.root == x
	assert zig.nodes[x].left == gg
	assert zig.nodes[gg].right == g
	assert zig.nodes[x].right == p
	assert zig.nodes[gg].parent == x
	assert zig.nodes[g].parent == gg
	assert zig.nodes[p].parent == x
	assert zig.pop_expired(350, mut expired) == 4
	assert expired == [1, 2, 3, 4]
}

fn test_owner_budget_state_accounting_tail_fairness_and_cfg_cache() {
	mut cfg_store := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 4
		max_seq_len:    32768
		page_size:      256
		chunk_size:     4096
	})
	mut b := new_owner_budget_state(OwnerBudgetConfig{
		step_budget_us:  10_000
		tail_reserve_us: 3_000
		max_tail_steps:  2
		config_ttl_ns:   50_000_000
	})
	b.begin_iteration()
	assert b.budget_us == 10_000
	assert b.spare_us == 10_000
	assert b.can_run_tail_step(0)

	b.consume_us(4_000)
	assert b.spare_us == 6_000
	assert b.last_step_us == 4_000
	assert b.can_run_tail_step(1)
	assert !b.can_run_tail_step(2) // max_tail_steps hit

	b.consume_us(3_500)
	assert b.spare_us == 2_500
	assert !b.can_run_tail_step(0) // below tail_reserve_us

	b.consume_us(5_000)
	assert b.spare_us == 0

	b.record_blocked(120)
	b.record_blocked(80)
	assert b.blocked_ticks == 2
	assert b.blocked_total_us == 200

	// TTL-cached snapshot returns cached value inside TTL and refreshes on invalidate/TTL expiry.
	s1 := b.snapshot_cfg_cached(mut cfg_store, 1_000_000_000, false)
	assert s1.max_batch_size == 4
	_ = cfg_store.reallocate_capacity(8, 32768, 32768) or { panic(err) }
	s2 := b.snapshot_cfg_cached(mut cfg_store, 1_010_000_000, false)
	assert s2.max_batch_size == 4
	s3 := b.snapshot_cfg_cached(mut cfg_store, 1_060_000_000, false)
	assert s3.max_batch_size == 8

	_ = cfg_store.reallocate_capacity(6, 32768, 32768) or { panic(err) }
	b.invalidate_cfg_cache()
	s4 := b.snapshot_cfg_cached(mut cfg_store, 1_065_000_000, false)
	assert s4.max_batch_size == 6
}

fn test_owner_loop_monotonic_timeout_tree_expires_pending_job() {
	mut pt := kv_core.new_page_table(16, 256, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 4
		max_seq_len:    32768
		page_size:      256
		chunk_size:     4096
	})
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
	mut ol := new_owner_loop(&sched, .serial)

	now_mono := time.sys_mono_now()
	dl_ns := now_mono + 500_000_000
	ack := chan int{cap: 1}
	slot := chan chan StepOutput{cap: 1}
	ol.handle_cmd(&OwnerCmd{
		kind:        .submit
		req:         SubmitReq{ prompt_tokens: [u32(1), 2, 3], max_new_tokens: 4 }
		ack:         ack
		out_slot:    slot
		deadline_ns: dl_ns
	})
	ch := <-slot or { panic('expected out channel') }
	jid := <-ack
	assert jid >= 0
	assert ol.timeout_tree.active == 1

	// Before deadline: job remains pending.
	ol.expire_due_jobs(dl_ns - 1)
	assert ol.timeout_tree.active == 1
	assert jid in ol.pending

	// At/after deadline: job is expired, removed from tree, and retired with finish_reason='expired'.
	ol.expire_due_jobs(dl_ns)
	assert ol.timeout_tree.active == 0
	assert jid !in ol.pending
	assert stdatomic.load_i64(&ol.expired_jobs_total) == 1
	fr := <-ch
	assert fr.job_id == jid
	assert fr.finished
	assert fr.finish_reason == 'expired'
}

struct TurnOrderLog {
mut:
	events []string
	fired  int
}

fn test_owner_loop_live_deadline_and_turn_suspension_fencing() {
	mut pt := kv_core.new_page_table(16, 256, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 4
		max_seq_len:    32768
		page_size:      256
		chunk_size:     4096
	})
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
	mut ol := new_owner_loop(&sched, .serial)

	// 1. next_deadline_ns returns 0 when empty and earliest active deadline otherwise.
	assert ol.timeout_tree.next_deadline_ns() == 0
	ol.timeout_tree.insert(2, 900)
	ol.timeout_tree.insert(1, 300)
	ol.timeout_tree.insert(3, 600)
	assert ol.timeout_tree.next_deadline_ns() == 300
	assert ol.timeout_tree.cancel(1)
	assert ol.timeout_tree.next_deadline_ns() == 600
	ol.timeout_tree.clear()
	assert ol.timeout_tree.next_deadline_ns() == 0

	// 2. Live OwnerLoop.submit_ack_with_deadline schedules and expires a job on the running loop.
	sched.set_forward_fn(fn (inp ForwardVerifyInput) !ForwardVerifyOutput {
		if inp.is_prefill {
			return ForwardVerifyOutput{}
		}
		return ForwardVerifyOutput{
			next_token: 1
			finished:   false
		}
	})
	ol.start()
	defer {
		ol.stop()
	}
	sub := ol.submit_ack_with_deadline(SubmitReq{
		prompt_tokens:  [u32(1), 2, 3]
		max_new_tokens: 100_000
	}, time.sys_mono_now() + 20_000_000) or { panic(err) }
	mut got_expired := false
	for {
		fr := <-sub.ch or { break }
		if fr.finished {
			assert fr.job_id == sub.job_id
			assert fr.finish_reason == 'expired'
			got_expired = true
			break
		}
	}
	assert got_expired
	assert ol.active_timeouts() == 0

	// 3. Flush-before-cancel turn_suspension, PendingSpawn cleanup, and turn_id retry fencing.
	mut ol2 := new_owner_loop(&sched, .serial)
	mut log := &TurnOrderLog{}
	ack := chan int{cap: 1}
	slot := chan chan StepOutput{cap: 1}
	ol2.handle_cmd(&OwnerCmd{
		kind:     .submit
		req:      SubmitReq{ prompt_tokens: [u32(4), 5], max_new_tokens: 2 }
		ack:      ack
		out_slot: slot
	})
	_ = <-slot
	jid := <-ack
	t1 := ol2.turn_ctrl.current_turn(jid)
	assert t1 == 1

	ol2.turn_ctrl.register_pending_spawn(10, jid, t1, fn [mut log] () {
		log.events << 'spawn_abort'
	})
	other_jid := jid + 100
	other_turn := ol2.turn_ctrl.advance_turn(other_jid)
	ol2.turn_ctrl.register_pending_spawn(11, other_jid, other_turn, fn [mut log] () {
		log.events << 'other_spawn_abort'
	})
	now := time.sys_mono_now()
	assert ol2.turn_ctrl.schedule_retry(1, jid, t1, now - 1, fn [mut log] () {
		log.events << 'stale_retry'
		log.fired++
	})
	// Unrelated job's due retry must NOT fire during suspend_turn(jid).
	assert ol2.turn_ctrl.schedule_retry(4, other_jid, other_turn, now - 1, fn [mut log] () {
		log.events << 'other_due_retry'
		log.fired++
	})
	// Wrong turn_id rejected immediately.
	assert !ol2.turn_ctrl.schedule_retry(2, jid, t1 + 5, now, fn [mut log] () {
		log.events << 'future_bad_turn'
		log.fired++
	})
	assert ol2.turn_ctrl.dropped_stale_retries_count == 1

	// suspend_turn must invoke flush strictly BEFORE aborting PendingSpawn, drop retry t1,
	// leave other_jid's due retry queued, and cancel jid.
	assert ol2.suspend_turn(jid, fn [mut log] () {
		log.events << 'flush'
	})
	assert log.events == ['flush', 'spawn_abort']
	assert log.fired == 0
	assert ol2.turn_ctrl.flushed_count == 1
	assert ol2.turn_ctrl.cancelled_spawns_count == 1
	assert ol2.turn_ctrl.dropped_stale_retries_count == 2
	assert ol2.turn_ctrl.pending_spawns.len == 1
	assert ol2.turn_ctrl.pending_retries.len == 1
	assert ol2.turn_ctrl.pending_retries[0].job_id == other_jid
	assert jid !in ol2.pending

	// Valid live retry on a new turn executes when due (alongside other_jid's due retry).
	t_next := ol2.turn_ctrl.advance_turn(jid)
	assert t_next > t1
	assert ol2.turn_ctrl.schedule_retry(3, jid, t_next, now + 100, fn [mut log] () {
		log.events << 'live_retry'
		log.fired++
	})
	assert ol2.turn_ctrl.drain_due_retries(now + 99) == 1
	assert log.events == ['flush', 'spawn_abort', 'other_due_retry']
	assert log.fired == 1
	assert ol2.turn_ctrl.drain_due_retries(now + 100) == 1
	assert log.fired == 2
	assert log.events == ['flush', 'spawn_abort', 'other_due_retry', 'live_retry']

	// Teardown clear_all aborts remaining PendingSpawn for other jobs.
	ol2.turn_ctrl.clear_all()
	assert ol2.turn_ctrl.pending_spawns.len == 0
	assert log.events == ['flush', 'spawn_abort', 'other_due_retry', 'live_retry', 'other_spawn_abort']

	// Direct TurnSuspensionState isolation checks (new_turn_suspension_state, cleanup_pending_spawns, drop_stale_retries_for_job).
	mut ts := new_turn_suspension_state()
	tj1 := ts.advance_turn(1)
	tj2 := ts.advance_turn(2)
	mut iso_log := &TurnOrderLog{}
	ts.register_pending_spawn(1, 1, tj1, fn [mut iso_log] () {
		iso_log.events << 'j1'
	})
	ts.register_pending_spawn(2, 2, tj2, fn [mut iso_log] () {
		iso_log.events << 'j2'
	})
	assert ts.cleanup_pending_spawns(1) == 1
	assert iso_log.events == ['j1']
	assert ts.pending_spawns.len == 1 && ts.pending_spawns[0].job_id == 2
	assert ts.schedule_retry(10, 1, tj1, now, fn [mut iso_log] () {
		iso_log.fired++
	})
	assert ts.schedule_retry(11, 2, tj2, now, fn [mut iso_log] () {
		iso_log.fired++
	})
	_ = ts.advance_turn(1) // makes retry 10 stale while retry 11 stays live
	assert ts.drop_stale_retries_for_job(1) == 1
	assert ts.pending_retries.len == 1 && ts.pending_retries[0].job_id == 2
	assert iso_log.fired == 0

	// Resilience stats snapshot publishes active_timeouts gauge from OwnerLoop.active_timeouts().
	ol2.timeout_tree.insert(500, now + 10_000_000)
	ol2.publish_resilience_stats(1_000_000, 2)
	snap := ol2.resilience_stats_snapshot()
	assert (snap.payload['active_timeouts'] or { i64(-1) }) == 1
	ol2.timeout_tree.clear()

	// .cancel command routes through suspend_turn (flush-before-cancel + turn bump),
	// stays idempotent on duplicate cancel, and does not pollute retired_jobs for unknown ids.
	ack2 := chan int{cap: 1}
	slot2 := chan chan StepOutput{cap: 1}
	ol2.handle_cmd(&OwnerCmd{
		kind:     .submit
		req:      SubmitReq{ prompt_tokens: [u32(7), 8], max_new_tokens: 2 }
		ack:      ack2
		out_slot: slot2
	})
	_ = <-slot2
	cjid := <-ack2
	ct1 := ol2.turn_ctrl.current_turn(cjid)
	flushed_before := ol2.turn_ctrl.flushed_count
	ol2.handle_cmd(&OwnerCmd{
		kind:   .cancel
		job_id: cjid
	})
	assert ol2.turn_ctrl.flushed_count == flushed_before + 1
	assert ol2.turn_ctrl.current_turn(cjid) == ct1 + 1
	assert ol2.turn_ctrl.suspended_jobs[cjid]
	assert cjid !in ol2.pending
	assert cjid !in ol2.waiting
	assert cjid in ol2.retired_jobs
	// Duplicate .cancel on already-retired job is a strict no-op.
	ol2.handle_cmd(&OwnerCmd{
		kind:   .cancel
		job_id: cjid
	})
	assert ol2.turn_ctrl.flushed_count == flushed_before + 1
	// Unknown job_id .cancel does not insert into retired_jobs or mutate turn/flush state.
	unknown_jid := cjid + 9999
	ol2.handle_cmd(&OwnerCmd{
		kind:   .cancel
		job_id: unknown_jid
	})
	assert unknown_jid !in ol2.retired_jobs
	assert ol2.turn_ctrl.flushed_count == flushed_before + 1
	assert ol2.turn_ctrl.current_turn(unknown_jid) == 0
	assert unknown_jid !in ol2.turn_ctrl.job_turns
	assert unknown_jid !in ol2.turn_ctrl.suspended_jobs

	// System-level nvml_sampler spawn (job_id=0) survives per-job cleanup and fires on clear_all().
	mut ol3 := new_owner_loop(&sched, .serial)
	ol3.register_nvml_sampler_spawn()
	assert ol3.turn_ctrl.pending_spawns.len == 1
	assert ol3.turn_ctrl.pending_spawns[0].job_id == 0
	assert ol3.turn_ctrl.cleanup_pending_spawns(1) == 0
	assert ol3.turn_ctrl.pending_spawns.len == 1
	mut stop_early := false
	select {
		_ := <-ol3.nvml_sampler_stop {
			stop_early = true
		}
		else {
		}
	}
	assert !stop_early
	ol3.turn_ctrl.clear_all()
	assert ol3.turn_ctrl.pending_spawns.len == 0
	assert ol3.turn_ctrl.cancelled_spawns_count == 1
	mut stop_signalled := false
	select {
		v := <-ol3.nvml_sampler_stop {
			stop_signalled = v
		}
		else {
		}
	}
	assert stop_signalled

	// Bounded disk-flush retry on system turn (job_id=0): deduplicates, executes via
	// drain_due_retries, resets attempts on success, and enforces max_disk_flush_retries=3.
	base_ns := time.sys_mono_now()
	assert ol3.schedule_disk_flush_retry(base_ns)
	assert ol3.turn_ctrl.disk_flush_retry_pending
	assert ol3.turn_ctrl.disk_flush_retry_attempts == 1
	assert ol3.turn_ctrl.pending_retries.len == 1
	assert !ol3.schedule_disk_flush_retry(base_ns + 1)
	assert ol3.turn_ctrl.pending_retries.len == 1
	assert ol3.turn_ctrl.disk_flush_retry_attempts == 1
	assert ol3.turn_ctrl.drain_due_retries(base_ns + disk_flush_retry_backoff_ns - 1) == 0
	assert ol3.turn_ctrl.drain_due_retries(base_ns + disk_flush_retry_backoff_ns) == 1
	assert !ol3.turn_ctrl.disk_flush_retry_pending
	assert ol3.turn_ctrl.disk_flush_retry_attempts == 0
	for expected_attempt in 1 .. max_disk_flush_retries + 1 {
		assert ol3.schedule_disk_flush_retry(base_ns + i64(expected_attempt) * disk_flush_retry_backoff_ns)
		assert ol3.turn_ctrl.disk_flush_retry_attempts == expected_attempt
		ol3.turn_ctrl.disk_flush_retry_pending = false
		ol3.turn_ctrl.pending_retries.clear()
	}
	assert !ol3.schedule_disk_flush_retry(base_ns + 10 * disk_flush_retry_backoff_ns)
	assert ol3.turn_ctrl.disk_flush_retries_exhausted == 1

	// Capacity bound on pending_spawns invokes abort_fn immediately on overflow without growing past max_pending_spawns.
	mut cap_ts := new_turn_suspension_state()
	for i := 0; i < max_pending_spawns; i++ {
		cap_ts.register_pending_spawn(u64(i + 1), 1, 1, none)
	}
	assert cap_ts.pending_spawns.len == max_pending_spawns
	mut overflow_log := &TurnOrderLog{}
	cap_ts.register_pending_spawn(u64(max_pending_spawns + 1), 1, 1, fn [mut overflow_log] () {
		overflow_log.events << 'overflow_aborted'
	})
	assert cap_ts.pending_spawns.len == max_pending_spawns
	assert overflow_log.events == ['overflow_aborted']
	assert cap_ts.cancelled_spawns_count == 1
	assert cap_ts.cleanup_pending_spawns(1) == max_pending_spawns
	assert cap_ts.pending_spawns.len == 0
}

struct CoalesceProbe {
mut:
	prev_blocked     i64
	fired            int
	fired_when_b_ran int
}

fn test_owner_loop_idle_submit_coalesce_and_barrier_bypass() {
	mut pt := kv_core.new_page_table(16, 16, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 4
		page_size:      16
		chunk_size:     32
	})
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
	mut ol := new_owner_loop(&sched, .serial)
	mut probe := &CoalesceProbe{
		fired_when_b_ran: -1
	}
	ol.start()
	// Deterministic kill for `cmd.kind == .submit`: retry barrier probes until
	// OwnerLoop receives one via its idle select (blocked_ticks advances), then
	// schedule an already-due retry and enqueue .barrier B + .shutdown. If
	// .barrier A wrongly enters coalesce_idle_submit_burst, .barrier B runs
	// before drain_due_retries executes on the next loop iteration.
	done_b := chan bool{cap: 1}
	mut entered_idle := false
	for _ in 0 .. 1000 {
		done_a := chan bool{cap: 1}
		hit_ch := chan bool{cap: 1}
		ol.inbox <- OwnerCmd{
			kind: .barrier
			work: fn [mut ol, mut probe, done_b, hit_ch] () {
				if ol.budget.blocked_ticks > probe.prev_blocked {
					probe.prev_blocked = ol.budget.blocked_ticks
					assert ol.turn_ctrl.schedule_retry(77, 0, ol.turn_ctrl.current_turn(0),
						time.sys_mono_now() - 1, fn [mut probe] () {
							probe.fired++
						})
					ol.inbox <- OwnerCmd{
						kind: .barrier
						work: fn [mut probe] () {
							probe.fired_when_b_ran = probe.fired
						}
						done: done_b
					}
					ol.inbox <- OwnerCmd{
						kind: .shutdown
					}
					hit_ch <- true
					return
				}
				probe.prev_blocked = ol.budget.blocked_ticks
				hit_ch <- false
			}
			done: done_a
		}
		ok_a := <-done_a
		assert ok_a
		hit := <-hit_ch
		if hit {
			entered_idle = true
			break
		}
		sys.sched_yield()
	}
	assert entered_idle
	ok_b := <-done_b
	assert ok_b
	ol.stop()
	assert probe.fired == 1
	assert probe.fired_when_b_ran == 1

	// Pure deterministic checks for idle_coalesce_window_ns boundary behavior.
	assert idle_coalesce_window_ns(0) == 150_000
	assert idle_coalesce_window_ns(-1) == 150_000
	assert idle_coalesce_window_ns(1) == 1
	assert idle_coalesce_window_ns(200_000) == 150_000

	// Adaptive backoff avoids <100 us sleeps while bounding max sleep to 1 ms.
	assert adaptive_backoff_sleep_ns(-2147483648) == 0
	assert adaptive_backoff_sleep_ns(-1) == 0
	assert adaptive_backoff_sleep_ns(0) == 0
	assert adaptive_backoff_sleep_ns(7) == 0
	assert adaptive_backoff_sleep_ns(8) == 100_000
	assert adaptive_backoff_sleep_ns(9) == 200_000
	assert adaptive_backoff_sleep_ns(10) == 400_000
	assert adaptive_backoff_sleep_ns(11) == 800_000
	assert adaptive_backoff_sleep_ns(12) == 1_000_000
	assert adaptive_backoff_sleep_ns(1000) == 1_000_000
}
