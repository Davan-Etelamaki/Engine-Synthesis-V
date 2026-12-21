// Scheduler owner-loop idle burst coalescing and live forward-batch scratch
// reuse tests.
//
// Invariants covered:
//   - Concurrent submits arriving together on an idle continuous owner loop
//     coalesce into a single first batch (>= 2 requests) while solo wakeup
//     latency stays below 50 ms.
//   - `LiveForwardState.reset_batch_scratch()` resets slice lengths to 0
//     without reallocating backing storage or changing capacities.
module main

import config
import draft
import kv
import scheduler
import server
import sync
import sync.stdatomic
import time

fn test_owner_loop_idle_burst_coalesce() {
	mut cfg := config.RuntimeConfig{
		max_batch_size: 8
		max_seq_len:    4096
		page_size:      16
		chunk_size:     256
		draft_tokens:   0
	}
	mut cs := config.new_config_store(cfg)
	mut ms := draft.new_mmap_store('', 4096)
	mut pt := kv.new_page_table(64, 16, true, true)
	mut sched := scheduler.new_scheduler(cs, &ms, &pt)
	sched.set_dry_run_accept_cap(0)
	mut lp := scheduler.new_owner_loop(&sched, .continuous)

	mut first_batch := i64(0)
	first_ptr := &first_batch
	lp.set_admission_fn(fn [first_ptr] (c &scheduler.StepCtx) []int {
		if stdatomic.load_i64(first_ptr) == 0 && c.waiting_fifo.len > 0 {
			stdatomic.store_i64(first_ptr, i64(c.waiting_fifo.len))
		}
		return scheduler.default_admit(c)
	})

	lp.start()
	defer {
		lp.stop()
	}

	// Barrier-release 4 concurrent submitters so they hit the idle loop together.
	start_gate := chan bool{cap: 4}
	mut ready_cnt := i64(0)
	ready_ptr := &ready_cnt
	mut wg := sync.new_waitgroup()
	wg.add(4)
	for i := 0; i < 4; i++ {
		spawn fn [mut lp, start_gate, ready_ptr, mut wg, i] () {
			defer {
				wg.done()
			}
			stdatomic.add_i64(ready_ptr, 1)
			_ := <-start_gate
			ack := lp.submit_ack(scheduler.SubmitReq{
				prompt_tokens:  [u32(10 + i), u32(20 + i), u32(30 + i)]
				max_new_tokens: 2
			}) or { panic('submit_ack ${i} failed: ${err}') }
			mut frames := 0
			for {
				_ := <-ack.ch or { break }
				frames++
			}
			assert frames >= 1
		}()
	}
	for stdatomic.load_i64(ready_ptr) < 4 {
		// Spin-yield until all 4 submitter threads are parked on start_gate.
	}
	for _ in 0 .. 4 {
		start_gate <- true
	}
	wg.wait()

	got_first := stdatomic.load_i64(first_ptr)
	assert got_first >= 2, 'expected idle burst coalesce to batch >=2 concurrent submits in Pass 1, got ${got_first}'

	// Single-request wake should complete quickly (< 50 ms even under load; window is 150 us).
	t0 := time.sys_mono_now()
	ack_solo := lp.submit_ack(scheduler.SubmitReq{
		prompt_tokens:  [u32(1), 2, 3]
		max_new_tokens: 1
	}) or { panic('solo submit_ack failed: ${err}') }
	for {
		_ := <-ack_solo.ch or { break }
	}
	elapsed_ms := f64(time.sys_mono_now() - t0) / 1e6
	assert elapsed_ms < 50.0, 'solo request after idle wakeup took ${elapsed_ms} ms'
}

fn test_fwd_batch_scratch_reuse_zero_realloc() {
	mut st := server.LiveForwardState{}

	// Step 1: populate scratch buffers for bsz=8, stride=4.
	st.reset_batch_scratch()
	for i := 0; i < 32; i++ {
		st.batch_toks_scratch << u32(i + 1)
		st.batch_pos_scratch << i32(i)
		st.batch_rope_pos_scratch << i32(i + 2)
	}
	for b := 0; b < 8; b++ {
		st.batch_seq_lens_scratch << i32(100 + b)
		st.batch_slot_ids_scratch << i32(b)
		st.batch_accepted_scratch << 2
		st.batch_next_tok_scratch << u32(500 + b)
		st.batch_stop_hit_scratch << false
		st.batch_keep_cnt_scratch << i32(3)
		st.batch_df_orig_scratch << b
		st.batch_df_roots_scratch << i32(500 + b)
		st.batch_df_slots_scratch << i32(b)
		st.batch_df_ctx_scratch << i32(103 + b)
	}

	toks_data := st.batch_toks_scratch.data
	pos_data := st.batch_pos_scratch.data
	rope_data := st.batch_rope_pos_scratch.data
	seq_data := st.batch_seq_lens_scratch.data
	slot_data := st.batch_slot_ids_scratch.data
	acc_data := st.batch_accepted_scratch.data
	nt_data := st.batch_next_tok_scratch.data
	sh_data := st.batch_stop_hit_scratch.data
	kc_data := st.batch_keep_cnt_scratch.data
	dfo_data := st.batch_df_orig_scratch.data
	dfr_data := st.batch_df_roots_scratch.data
	dfs_data := st.batch_df_slots_scratch.data
	dfc_data := st.batch_df_ctx_scratch.data

	toks_cap := st.batch_toks_scratch.cap
	acc_cap := st.batch_accepted_scratch.cap
	dfo_cap := st.batch_df_orig_scratch.cap

	// Step 2: reset and repopulate with smaller batch (bsz=4, stride=4) -> zero realloc.
	st.reset_batch_scratch()
	assert st.batch_toks_scratch.len == 0
	assert st.batch_accepted_scratch.len == 0
	assert st.batch_df_orig_scratch.len == 0

	for i := 0; i < 16; i++ {
		st.batch_toks_scratch << u32(i + 100)
		st.batch_pos_scratch << i32(i + 10)
		st.batch_rope_pos_scratch << i32(i + 12)
	}
	for b := 0; b < 4; b++ {
		st.batch_seq_lens_scratch << i32(200 + b)
		st.batch_slot_ids_scratch << i32(b)
		st.batch_accepted_scratch << 1
		st.batch_next_tok_scratch << u32(600 + b)
		st.batch_stop_hit_scratch << (b == 3)
		st.batch_keep_cnt_scratch << i32(2)
		st.batch_df_orig_scratch << b
		st.batch_df_roots_scratch << i32(600 + b)
		st.batch_df_slots_scratch << i32(b)
		st.batch_df_ctx_scratch << i32(202 + b)
	}

	assert st.batch_toks_scratch.len == 16
	assert st.batch_accepted_scratch.len == 4
	assert st.batch_df_orig_scratch.len == 4
	assert st.batch_toks_scratch.cap == toks_cap
	assert st.batch_accepted_scratch.cap == acc_cap
	assert st.batch_df_orig_scratch.cap == dfo_cap
	assert st.batch_toks_scratch.data == toks_data
	assert st.batch_pos_scratch.data == pos_data
	assert st.batch_rope_pos_scratch.data == rope_data
	assert st.batch_seq_lens_scratch.data == seq_data
	assert st.batch_slot_ids_scratch.data == slot_data
	assert st.batch_accepted_scratch.data == acc_data
	assert st.batch_next_tok_scratch.data == nt_data
	assert st.batch_stop_hit_scratch.data == sh_data
	assert st.batch_keep_cnt_scratch.data == kc_data
	assert st.batch_df_orig_scratch.data == dfo_data
	assert st.batch_df_roots_scratch.data == dfr_data
	assert st.batch_df_slots_scratch.data == dfs_data
	assert st.batch_df_ctx_scratch.data == dfc_data
}
