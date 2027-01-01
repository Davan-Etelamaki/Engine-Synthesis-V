// Scope: Scheduler owner-loop NVML sampling, tree-draft routing, command expiry, and idempotent lifecycle.
// Targets: cached non-blocking NVML read, winning branch emission, expired command rejection, and cancel/retire.
// Invariants: no blocking GPU poll on owner loop and repeated cancel/preempt/retire calls remain safe.
module core

import config
import draft.store
import kv.core as kv_core
import os
import scheduler.infra
import scheduler.policy
import storage
import sync.stdatomic
import sys.telemetry
import time

struct TreeVerifyProbe {
mut:
	step_n       int
	seen_parents [][]i32
}

fn test_owner_loop_read_nvml_sample_cached_nonblocking() {
	mut pt := kv_core.new_page_table(16, 16, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{ max_batch_size: 4 })
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
	mut ol := new_owner_loop(&sched, .serial)

	// Mark refresh inflight so read_nvml_sample_cached returns cached sample immediately without spawning
	ol.nvml_cache_mu.@lock()
	ol.nvml_refresh_inflight = true
	ol.nvml_cached_sample = telemetry.NvmlSample{
		available: true
		temp_c:    68
		power_w:   310.0
	}
	ol.nvml_cache_mu.unlock()

	t0 := time.sys_mono_now()
	s := ol.read_nvml_sample_cached()
	dt_us := f64(time.sys_mono_now() - t0) / 1000.0
	assert s.available
	assert s.temp_c == 68
	assert dt_us < 1000.0 // < 1 ms (typically < 1 us)
	ol.nvml_cache_mu.@lock()
	ol.nvml_refresh_inflight = false
	ol.nvml_cache_mu.unlock()
}

fn test_scheduler_forwards_tree_draft_parents_and_emits_winning_branch() {
	mut pt := kv_core.new_page_table(64, 16, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{
		max_batch_size:        4
		draft_mode:            'dflash'
		draft_tokens:          4
		spec_tree_enabled:     true
		kv_codec:              'tree_verify'
		gs_mmap_enabled:       false
		suffix_replay_enabled: false
	})
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)

	mut probe := &TreeVerifyProbe{}
	sched.set_forward_fn(fn [mut probe] (inp ForwardVerifyInput) !ForwardVerifyOutput {
		if inp.is_prefill {
			return ForwardVerifyOutput{}
		}
		cur := probe.step_n
		probe.step_n++
		probe.seen_parents << inp.draft_parents.clone()
		if cur == 0 {
			// Step 0: emit root token 100 and propose a 4-node tree (2 depth-1 forks + 2 depth-2 children)
			return ForwardVerifyOutput{
				accepted_count: 0
				next_token:     u32(100)
				mtp_tokens:     [u32(200), 201, 300, 301]
				mtp_parents:    [i32(0), 0, 1, 2]
				finished:       false
			}
		}
		// Step 1: verify tree, winning branch is node 2 (201) -> node 4 (301) + bonus 400
		return ForwardVerifyOutput{
			accepted_count:  2
			accepted_tokens: [u32(201), 301]
			next_token:      u32(400)
			mtp_tokens:      [u32(500), 501]
			mtp_parents:     [i32(0), 0]
			finished:        false
		}
	})

	jid := sched.submit_request(SubmitReq{
		prompt_tokens:  [u32(1), 2, 3, 4]
		max_new_tokens: 8
		temperature:    0.0
	}) or {
		assert false, 'submit failed: ${err}'
		return
	}

	// Prefill step
	_ = sched.step_batch() or {
		assert false, 'prefill step_batch failed: ${err}'
		return
	}
	// Decode step 0 (emits 100, stores mtp_tokens + mtp_parents)
	out0 := sched.step_batch() or {
		assert false, 'step 0 failed: ${err}'
		return
	}
	assert out0.len == 1 && out0[0].job_id == jid
	assert out0[0].new_tokens == [u32(100)]

	// Decode step 1 (must receive real draft_parents [0, 0, 1, 2] and emit winning branch [201, 301, 400])
	out1 := sched.step_batch() or {
		assert false, 'step 1 failed: ${err}'
		return
	}
	assert out1.len == 1 && out1[0].job_id == jid
	assert probe.seen_parents.len == 2
	assert probe.seen_parents[0].len == 0
	assert probe.seen_parents[1] == [i32(0), 0, 1, 2]
	assert out1[0].new_tokens == [u32(201), 301, 400]
}

fn test_owner_loop_message_expiration_rejects_expired_cmds() {
	mut pt := kv_core.new_page_table(16, 16, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{ max_batch_size: 4 })
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
	mut ol := new_owner_loop(&sched, .serial)

	now_ms := time.now().unix_milli()
	now_mono := time.sys_mono_now()
	assert !ol.is_cmd_expired_mono(&OwnerCmd{ kind: .submit, deadline_ms: 0 }, now_mono)
	assert !ol.is_cmd_expired_mono(&OwnerCmd{ kind: .submit, deadline_ms: now_ms + 60_000 },
		now_mono)
	assert ol.is_cmd_expired_mono(&OwnerCmd{ kind: .submit, deadline_ms: now_ms - 1 }, now_mono)

	// Expired .submit must reject before KV reservation or admission
	ack := chan int{cap: 1}
	slot := chan chan StepOutput{cap: 1}
	ol.handle_cmd(&OwnerCmd{
		kind:        .submit
		req:         SubmitReq{ prompt_tokens: [u32(1), 2], max_new_tokens: 4 }
		ack:         ack
		out_slot:    slot
		deadline_ms: now_ms - 10
	})
	mut got_slot := false
	if _ := <-slot {
		got_slot = true
	}
	assert !got_slot
	ack_val := <-ack
	assert ack_val == -1
	assert ol.pending.len == 0
	assert ol.waiting.len == 0
	assert ol.outs.len == 0
	assert sched.jobs.len == 0

	// Expired .barrier must not run work and must signal done=false
	mut ran := false
	done := chan bool{cap: 1}
	ol.handle_cmd(&OwnerCmd{
		kind:        .barrier
		work:        fn [mut ran] () {
			ran = true
		}
		done:        done
		deadline_ms: now_ms - 10
	})
	assert !ran
	done_val := <-done
	assert !done_val

	// Expired .control_job must return ok=false without executing
	res_ch := chan ControlJobResult{cap: 1}
	ol.handle_cmd(&OwnerCmd{
		kind:        .control_job
		ctrl_job:    ControlJob{ kind: .hibernate }
		ctrl_result: res_ch
		deadline_ms: now_ms - 10
	})
	res := <-res_ch
	assert !res.ok
	assert res.detail == 'expired'
	assert ol.control_jobs_executed() == 0
}

struct RetireProbe {
mut:
	calls int
}

fn test_owner_loop_idempotent_cancel_preempt_retire() {
	mut pt := kv_core.new_page_table(16, 16, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{ max_batch_size: 4 })
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
	mut ol := new_owner_loop(&sched, .serial)

	mut probe := &RetireProbe{}
	ol.set_on_retire(fn [mut probe] (jid int) {
		_ = jid
		probe.calls++
	})

	ack := chan int{cap: 1}
	slot := chan chan StepOutput{cap: 1}
	ol.handle_cmd(&OwnerCmd{
		kind:     .submit
		req:      SubmitReq{ prompt_tokens: [u32(1), 2, 3], max_new_tokens: 4 }
		ack:      ack
		out_slot: slot
	})
	_ = <-slot
	jid := <-ack
	assert jid >= 0
	assert jid in ol.pending
	assert jid in ol.outs

	// Duplicate cancel + duplicate retire + preempt after cancel must be strictly idempotent
	ol.handle_cmd(&OwnerCmd{ kind: .cancel, job_id: jid })
	ol.handle_cmd(&OwnerCmd{ kind: .cancel, job_id: jid })
	ol.retire_job_channel(jid)
	ol.handle_cmd(&OwnerCmd{ kind: .preempt, job_id: jid })

	assert probe.calls == 1
	assert jid !in ol.pending
	assert jid !in ol.outs
	assert jid !in ol.waiting
	assert ol.retired_jobs[jid]
	assert sched.jobs.len == 0
}

fn test_owner_loop_close_nvml_bounded_skips_when_refresh_inflight() {
	mut pt := kv_core.new_page_table(16, 16, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{ max_batch_size: 4 })
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
	mut ol := new_owner_loop(&sched, .serial)

	ol.nvml_cache_mu.@lock()
	ol.nvml_refresh_inflight = true
	ol.nvml_cache_mu.unlock()

	t0 := time.sys_mono_now()
	closed_now := ol.close_nvml_bounded(20 * i64(time.millisecond))
	elapsed_ms := f64(time.sys_mono_now() - t0) / 1e6
	assert !closed_now
	assert elapsed_ms >= 15.0 && elapsed_ms < 500.0

	ol.nvml_cache_mu.@lock()
	ol.nvml_refresh_inflight = false
	ol.nvml_cache_mu.unlock()
	assert ol.close_nvml_bounded(20 * i64(time.millisecond))
}

fn test_owner_loop_retire_eviction_shutdown_and_coalesce_bounds() {
	mut pt := kv_core.new_page_table(16, 16, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{ max_batch_size: 4 })
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
	mut ol := new_owner_loop(&sched, .serial)

	// 1. Below max_retired_jobs, retiring a second job must NOT evict the first.
	ol.retire_job_channel(101)
	ol.retire_job_channel(102)
	assert 101 in ol.retired_jobs
	assert 102 in ol.retired_jobs
	assert ol.retired_jobs.len == 2
	assert ol.retired_order.len == 2

	// 2. coalesce_idle_submit_burst must handle non-shutdown commands while staying
	//    alive, and exit with alive=false on .shutdown.
	ol.alive = true
	mut burst_probe := &RetireProbe{}
	burst_done := chan bool{cap: 1}
	ol.inbox <- OwnerCmd{
		kind: .barrier
		work: fn [mut burst_probe] () {
			burst_probe.calls++
		}
		done: burst_done
	}
	ol.coalesce_idle_submit_burst(2 * i64(time.millisecond))
	assert burst_probe.calls == 1
	assert ol.alive
	burst_ok := <-burst_done
	assert burst_ok

	ol.inbox <- OwnerCmd{
		kind: .shutdown
	}
	ol.coalesce_idle_submit_burst(5 * i64(time.millisecond))
	assert !ol.alive

	// 3. run() must exit immediately on shutdown_requested even while stop_sent == 0,
	//    rejecting buffered submits during teardown without executing any step.
	mut ol2 := new_owner_loop(&sched, .serial)
	ol2.alive = true
	stdatomic.store_i64(&ol2.shutdown_requested, 1)
	stdatomic.store_i64(&ol2.stop_sent, 0)
	sub_ack := chan int{cap: 1}
	sub_slot := chan chan StepOutput{cap: 1}
	ol2.inbox <- OwnerCmd{
		kind:     .submit
		req:      SubmitReq{ prompt_tokens: [u32(1), 2], max_new_tokens: 2 }
		ack:      sub_ack
		out_slot: sub_slot
	}
	ol2.inbox <- OwnerCmd{
		kind: .shutdown
	}
	ol2.run()
	assert !ol2.alive
	assert ol2.step_index() == 0
	sub_ack_val := <-sub_ack
	assert sub_ack_val == -1
}

fn test_commit_limit_guard_u64_overflow_rejected() {
	g := policy.CommitLimitGuard{}
	max_u64_val := u64(0xffffffffffffffff)
	// Before fix: 100 + (max_u64 - 50) wrapped to 49 < 1000 and falsely allowed alloc.
	v1 := g.check(100, 1000, max_u64_val - 50)
	assert !v1.allow_alloc && v1.reason == 'commit_limit_exceeded'

	// Overflow near max_u64 limit must also fail closed.
	v2 := g.check(max_u64_val - 10, max_u64_val, 20)
	assert !v2.allow_alloc && v2.reason == 'commit_limit_exceeded'
}

fn test_admission_preserves_starvation_age_and_owner_loop_priority_order() {
	// 1. AdmissionAccounting.admit must NOT delete last_eligible_step before submit succeeds.
	mut adm := infra.new_admission_accounting()
	res := adm.admit(infra.StepCtxMirror{
		step_index:   5
		max_batch:    4
		page_budget:  16
		page_size:    16
		sched_mode:   'continuous'
		waiting_fifo: [
			infra.WaitingJob{
				job_id:      77
				prompt_left: 16
				max_new:     4
				priority:    .normal
				submit_seq:  1
			},
		]
	})
	assert res.admitted == [77]
	assert 77 in adm.last_eligible_step && adm.last_eligible_step[77] == 5

	// 2. OwnerLoop must iterate `admitted` in priority order so an interactive job submitted
	//    after a background job is admitted first when KV pool only fits one job, and the
	//    deferred job retains its last_eligible_step after KvOutOfPagesError.
	mut pt := kv_core.new_page_table(2, 16, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 4
		page_size:      16
		chunk_size:     32
	})
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
	sched.set_forward_batch_fn(fn (reqs []ForwardVerifyInput) ![]ForwardVerifyOutput {
		mut out := []ForwardVerifyOutput{cap: reqs.len}
		for _ in reqs {
			out << ForwardVerifyOutput{
				next_token: 1
			}
		}
		return out
	})
	mut ol := new_owner_loop(&sched, .continuous)
	ol.start()
	defer {
		ol.stop()
	}
	// Submit background job first (needs 2 pages), then interactive job (needs 2 pages).
	// Total pool has 2 pages, so only 1 can fit: interactive must win!
	bg_ack := ol.submit_ack(SubmitReq{
		prompt_tokens:  [u32(1), 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
		max_new_tokens: 1
		priority:       .background
	}) or { panic(err) }
	bg_ch := bg_ack.ch
	inter_ack := ol.submit_ack(SubmitReq{
		prompt_tokens:  [u32(21), 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37]
		max_new_tokens: 1
		priority:       .interactive
	}) or { panic(err) }
	inter_ch := inter_ack.ch
	// Wait for both jobs to complete without deadlock or admit-time error.
	mut inter_done := false
	for !inter_done {
		fr := <-inter_ch or { break }
		if fr.finished {
			assert fr.finish_reason != 'error'
			inter_done = true
		}
	}
	mut bg_done := false
	for !bg_done {
		fr := <-bg_ch or { break }
		if fr.finished {
			assert fr.finish_reason != 'error'
			bg_done = true
		}
	}
	assert inter_done && bg_done
}

fn test_owner_loop_nil_store_prefill_and_nil_pt_step() {
	// 1. Line 359 guard: prefill_prefix with non-empty prefix_tokens and nil store must not deref nil.
	mut pt := kv_core.new_page_table(4, 16, false, false)
	mut cfg_nil_store := config.new_config_store(config.RuntimeConfig{ max_batch_size: 4 })
	mut sched_no_store := new_scheduler(cfg_nil_store, unsafe { nil }, &pt)
	mut ol_no_store := new_owner_loop(&sched_no_store, .serial)
	ctrl_res := ol_no_store.exec_control_job_inline(ControlJob{
		kind:          .prefill_prefix
		prefix_tokens: [u32(1), 2, 3]
	})
	assert ctrl_res.ok
	assert ctrl_res.prefilled_toks == 3
	assert ctrl_res.detail == 'prefill_prefix_inline_non_draining'
	assert ol_no_store.control_jobs_executed() == 1

	// 2. Line 1125 guard: OwnerLoop.run() with sched.pt == nil must survive step error recovery
	//    without dereferencing pt_res when computing used_pages for resilience stats.
	mut st := store.new_mmap_store('', 1024)
	mut cfg_err := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 4
		page_size:      16
		chunk_size:     -1
	})
	mut sched_nil_pt := new_scheduler(cfg_err, unsafe { &st }, &pt)
	sched_nil_pt.pt = unsafe { nil }
	mut ol_nil_pt := new_owner_loop(&sched_nil_pt, .serial)
	barrier_done := chan bool{cap: 1}
	ol_nil_pt.inbox <- OwnerCmd{
		kind: .barrier
		done: barrier_done
	}
	ol_nil_pt.alive = true
	ol_nil_pt.admit_fn = fn [mut ol_nil_pt] (ctx &StepCtx) []int {
		_ = ctx
		ol_nil_pt.inbox <- OwnerCmd{
			kind: .shutdown
		}
		return []int{}
	}
	ol_nil_pt.run()
	barrier_ok := <-barrier_done
	assert barrier_ok
	assert !ol_nil_pt.alive
	assert ol_nil_pt.step_index() == 1
	assert ol_nil_pt.kv_hwm.mark == 0
}

fn test_coalesce_idle_submit_burst_asymmetric_stop_flags() {
	// Asymmetric checks kill the `|| -> &&` mutant on coalesce_idle_submit_burst.
	for case_idx in [0, 1] {
		mut pt := kv_core.new_page_table(4, 16, false, false)
		mut st := store.new_mmap_store('', 1024)
		mut cfg_store := config.new_config_store(config.RuntimeConfig{ max_batch_size: 4 })
		mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
		mut ol := new_owner_loop(&sched, .serial)
		ol.alive = true
		if case_idx == 0 {
			stdatomic.store_i64(&ol.shutdown_requested, 1)
			stdatomic.store_i64(&ol.stop_sent, 0)
		} else {
			stdatomic.store_i64(&ol.shutdown_requested, 0)
			stdatomic.store_i64(&ol.stop_sent, 1)
		}
		ol.coalesce_idle_submit_burst(5 * i64(time.millisecond))
		assert !ol.alive, 'case ${case_idx} must exit burst and clear alive'
	}
}

fn test_build_step_ctx_dynamic_waiting_zero_page_size_fallback() {
	// Guards owner_loop.v:1448 against `cfg.page_size > 0` -> `>= 0` (divide-by-zero).
	mut pt := kv_core.new_page_table(16, 256, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut cfg := config.RuntimeConfig{
		max_batch_size:              1
		page_size:                   0
		swarm_dynamic_batch_enabled: true
	}
	mut cs := config.new_config_store(cfg)
	mut sched := new_scheduler(cs, unsafe { &st }, &pt)
	sched.gdn_mgr.max_slots = 4
	sched.dynamic_slots.cfg.enabled = false
	mut ol := new_owner_loop(&sched, .serial)
	ol.waiting << 1
	ol.pending[1] = SubmitReq{
		prompt_tokens:  []u32{len: 256, init: u32(1)}
		max_new_tokens: 16
	}
	ol.waiting << 2
	ol.pending[2] = SubmitReq{
		prompt_tokens:  []u32{len: 256, init: u32(2)}
		max_new_tokens: 16
	}
	ctx := ol.build_step_ctx_with_cfg(&cfg, true)
	assert ctx.max_batch == 2
}

fn test_owner_loop_ecu_transition_run_admit_and_forced_deficit() {
	mut pt := kv_core.new_page_table(16, 16, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{ max_batch_size: 4 })
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
	mut ol := new_owner_loop(&sched, .continuous)

	// ECU throttle transition detection reads previous ecu_last_action.throttle_level.
	assert !ol.apply_ecu_action(telemetry.EcuAction{
		throttle_level:   0
		target_max_batch: 4
		chunk_size_scale: 1.0
	})
	assert ol.apply_ecu_action(telemetry.EcuAction{
		throttle_level:   2
		target_max_batch: 4
		chunk_size_scale: 0.5
	})
	assert sched.ecu_max_batch == 4
	assert sched.ecu_chunk_scale == f32(0.5)
	assert !ol.apply_ecu_action(telemetry.EcuAction{
		throttle_level:   2
		target_max_batch: 4
		chunk_size_scale: 0.5
	})
	assert ol.apply_ecu_action(telemetry.EcuAction{
		throttle_level:   0
		target_max_batch: 8
		chunk_size_scale: 1.0
	})
	assert sched.ecu_max_batch == 0
	assert sched.ecu_chunk_scale == f32(1.0)

	// run_admit falls back to default_admit when admit_fn is nil, else invokes custom admit_fn.
	ol.admit_fn = unsafe { nil }
	base_ctx := StepCtx{
		sched_mode:   .continuous
		max_batch:    4
		page_budget:  4
		waiting_fifo: [7]
	}
	assert ol.run_admit(&base_ctx) == [7]
	ol.admit_fn = fn (c &StepCtx) []int {
		_ = c
		return [42]
	}
	assert ol.run_admit(&base_ctx) == [42]

	// effective_forced_deficit prefers AdmissionResult.forced_deficit when > 0, else recomputes.
	assert effective_forced_deficit(&StepCtx{ page_budget: 2, forced_deficit: 9 }, 5) == 9
	assert effective_forced_deficit(&StepCtx{ page_budget: 2, forced_deficit: 0 }, 5) == 3

	// my_admission forwards res.forced_deficit (4 = 5 - (3 - 2)) rather than naive 5 - 3 = 2.
	mut adm := infra.new_admission_accounting()
	adm.last_eligible_step[2] = 0
	ol.pending[1] = SubmitReq{
		prompt_tokens:  [u32(1)]
		max_new_tokens: 1
		reserved_pages: 2
	}
	ol.pending[2] = SubmitReq{
		prompt_tokens:  [u32(2)]
		max_new_tokens: 1
		reserved_pages: 5
	}
	mut got_deficit := 0
	deficit_ptr := &got_deficit
	f_ctx := StepCtx{
		step_index:   20
		sched_mode:   .continuous
		max_batch:    4
		page_budget:  3
		waiting_fifo: [1, 2]
		adm:          &adm
		sched:        &sched
		loop_ref:     &ol
		forced_sink:  fn [deficit_ptr] (forced []int, c &StepCtx) {
			assert forced == [2]
			unsafe {
				*deficit_ptr = c.forced_deficit
			}
		}
	}
	admitted := my_admission(&f_ctx)
	assert admitted == [1, 2]
	assert got_deficit == 4
}

fn test_owner_loop_tail_persist_breaks_on_deferred_busy() {
	tmp_dir := os.join_path(os.temp_dir(), 'esv_ol_tail_busy_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut dt := storage.new_disk_tier(tmp_dir, 4)
	defer {
		dt.close_all()
	}
	mut pt := kv_core.new_page_table(16, 16, false, false)
	pt.attach_disk_tier(&dt)
	pt.dual_stream_dma = true
	mut st := store.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 4
		page_size:      16
		chunk_size:     32
	})
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
	sched.set_milestone_hooks(
		fn (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
			return [i64(slot)], 0
		},
		fn (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) ! {},
		2,
		16,
		8,
	)
	sched.gdn_milestones.attach_disk_tier(&dt)
	_ := sched.gdn_milestones.alloc_slot(301, 8, []i64{}, 0) or { panic('alloc_slot failed') }
	sched.on_export_kv_page = fn (_ int) ![]u8 {
		return [u8(1), 2, 3, 4]
	}

	// Case 1: transient busy breaks out of the tail loop after 1 attempt (not 4).
	_ := sched.submit_request(SubmitReq{
		prompt_tokens:  [u32(10), 11]
		max_new_tokens: 2
	}) or { panic(err) }
	sched.pending_disk_persists << PendingDiskPersist{
		nch:      0x901
		ckpt_id:  301
		page_ids: [1]
		chashes:  [u64(0xd1)]
		retries:  0
	}
	dt.demand_reads_active = 1
	mut ol := new_owner_loop(&sched, .serial)
	ol.alive = true
	sd_ptr := &ol.shutdown_requested
	sched.set_forward_fn(fn [sd_ptr] (_ ForwardVerifyInput) !ForwardVerifyOutput {
		stdatomic.store_i64(sd_ptr, 1)
		return ForwardVerifyOutput{
			next_token: 12
		}
	})
	ol.run()
	assert ol.budget.tail_steps_run == 1
	assert sched.pending_disk_persists.len == 1
	assert sched.pending_disk_persists[0].retries == 2 // 1 from tail step + 1 from shutdown flush_before_cancel

	// Case 2: successful flushes (flushed == 1) continue draining multiple items in one tick.
	dt.demand_reads_active = 0
	sched.pending_disk_persists.clear()
	_ := sched.submit_request(SubmitReq{
		prompt_tokens:  [u32(10), 11]
		max_new_tokens: 2
	}) or { panic(err) }
	sched.pending_disk_persists << PendingDiskPersist{
		nch:      0x902
		ckpt_id:  301
		page_ids: [1]
		chashes:  [u64(0xd2)]
	}
	sched.pending_disk_persists << PendingDiskPersist{
		nch:      0x903
		ckpt_id:  301
		page_ids: [2]
		chashes:  [u64(0xd3)]
	}
	mut ol2 := new_owner_loop(&sched, .serial)
	ol2.alive = true
	sd2_ptr := &ol2.shutdown_requested
	sched.set_forward_fn(fn [sd2_ptr] (_ ForwardVerifyInput) !ForwardVerifyOutput {
		stdatomic.store_i64(sd2_ptr, 1)
		return ForwardVerifyOutput{
			next_token: 13
		}
	})
	ol2.run()
	assert ol2.budget.tail_steps_run == 2
	assert sched.pending_disk_persists.len == 0
	assert pt.has_disk_page(u64(0xd2)) && pt.has_disk_page(u64(0xd3))
}
