// Scope: Scheduler owner-loop NVML sampling, tree-draft routing, command expiry, and idempotent lifecycle.
// Targets: cached non-blocking NVML read, winning branch emission, expired command rejection, and cancel/retire.
// Invariants: no blocking GPU poll on owner loop and repeated cancel/preempt/retire calls remain safe.
module scheduler

import config
import draft
import kv
import substrate
import sync.stdatomic
import time

struct TreeVerifyProbe {
mut:
	step_n       int
	seen_parents [][]i32
}

fn test_owner_loop_read_nvml_sample_cached_nonblocking() {
	mut pt := kv.new_page_table(16, 16, false, false)
	mut st := draft.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{ max_batch_size: 4 })
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
	mut ol := new_owner_loop(&sched, .serial)

	// Mark refresh inflight so read_nvml_sample_cached returns cached sample immediately without spawning
	ol.nvml_cache_mu.@lock()
	ol.nvml_refresh_inflight = true
	ol.nvml_cached_sample = substrate.NvmlSample{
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
	mut pt := kv.new_page_table(64, 16, false, false)
	mut st := draft.new_mmap_store('', 1024)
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
	mut pt := kv.new_page_table(16, 16, false, false)
	mut st := draft.new_mmap_store('', 1024)
	mut cfg_store := config.new_config_store(config.RuntimeConfig{ max_batch_size: 4 })
	mut sched := new_scheduler(cfg_store, unsafe { &st }, &pt)
	mut ol := new_owner_loop(&sched, .serial)

	now_ms := time.now().unix_milli()
	assert !is_cmd_expired(&OwnerCmd{ kind: .submit, deadline_ms: 0 })
	assert !is_cmd_expired(&OwnerCmd{ kind: .submit, deadline_ms: now_ms + 60_000 })
	assert is_cmd_expired(&OwnerCmd{ kind: .submit, deadline_ms: now_ms - 1 })

	// Expired .submit must reject before KV reservation or admission
	ack := chan int{cap: 1}
	slot := chan chan StepOutput{cap: 1}
	ol.handle_cmd(OwnerCmd{
		kind:        .submit
		req:         SubmitReq{ prompt_tokens: [u32(1), 2], max_new_tokens: 4 }
		ack:         ack
		out_slot:    slot
		deadline_ms: now_ms - 10
	})
	mut got_slot := true
	_ = <-slot or { got_slot = false }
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
	ol.handle_cmd(OwnerCmd{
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
	ol.handle_cmd(OwnerCmd{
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
	mut pt := kv.new_page_table(16, 16, false, false)
	mut st := draft.new_mmap_store('', 1024)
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
	ol.handle_cmd(OwnerCmd{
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
	ol.handle_cmd(OwnerCmd{ kind: .cancel, job_id: jid })
	ol.handle_cmd(OwnerCmd{ kind: .cancel, job_id: jid })
	ol.retire_job_channel(jid)
	ol.handle_cmd(OwnerCmd{ kind: .preempt, job_id: jid })

	assert probe.calls == 1
	assert jid !in ol.pending
	assert jid !in ol.outs
	assert jid !in ol.waiting
	assert ol.retired_jobs[jid]
	assert sched.jobs.len == 0
}

fn test_owner_loop_close_nvml_bounded_skips_when_refresh_inflight() {
	mut pt := kv.new_page_table(16, 16, false, false)
	mut st := draft.new_mmap_store('', 1024)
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
	mut pt := kv.new_page_table(16, 16, false, false)
	mut st := draft.new_mmap_store('', 1024)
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
