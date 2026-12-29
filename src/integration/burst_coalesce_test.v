// Scheduler owner-loop idle burst coalescing and live forward-batch scratch
// reuse tests.
//
// Invariants covered:
//   - Concurrent submits arriving together on an idle continuous owner loop
//     coalesce into a single first batch (>= 2 requests), while delayed
//     submits do not coalesce (Pass 1 == 1) and default solo wakeup
//     latency stays below 50 ms.
//   - `LiveForwardState.reset_batch_scratch()` resets slice lengths to 0
//     without reallocating backing storage or changing capacities.
module integration

import config
import draft.store
import kv.core as kv_core
import scheduler.core as sched_core
import sync
import sync.stdatomic
import time
import server.http as srv_http

#include <sched.h>

fn C.sched_yield() int

fn test_owner_loop_idle_burst_coalesce() {
	mut cfg := config.RuntimeConfig{
		max_batch_size: 8
		max_seq_len:    4096
		page_size:      16
		chunk_size:     256
		draft_tokens:   0
	}
	mut cs := config.new_config_store(cfg)
	mut ms := store.new_mmap_store('', 4096)
	mut pt := kv_core.new_page_table(64, 16, true, true)
	mut sched := sched_core.new_scheduler(cs, &ms, &pt)
	sched.set_dry_run_accept_cap(0)
	mut lp := sched_core.new_owner_loop(&sched, .continuous)

	mut first_batch := i64(0)
	first_ptr := &first_batch
	lp.set_admission_fn(fn [first_ptr] (c &sched_core.StepCtx) []int {
		if stdatomic.load_i64(first_ptr) == 0 && c.waiting_fifo.len > 0 {
			stdatomic.store_i64(first_ptr, i64(c.waiting_fifo.len))
		}
		return sched_core.default_admit(c)
	})

	lp.start()
	defer {
		lp.stop()
	}

	// Synchronize 8 submitter threads on a yielding atomic ready/go barrier so
	// they enter submit_ack together without sequential channel wakeup skew.
	// Allow bounded idle-burst retries so transient OS preemption under `-P 32`
	// CPU contention cannot cause a false flake against the real 150 us window.
	burst_threads := 8
	max_burst_attempts := 16
	mut best_first := i64(0)
	for attempt := 0; attempt < max_burst_attempts && best_first < 2; attempt++ {
		stdatomic.store_i64(first_ptr, 0)
		mut ready_cnt := i64(0)
		ready_ptr := &ready_cnt
		mut go_flag := i64(0)
		go_ptr := &go_flag
		mut wg := sync.new_waitgroup()
		wg.add(burst_threads)
		for i := 0; i < burst_threads; i++ {
			spawn fn [mut lp, ready_ptr, go_ptr, mut wg, i] () {
				defer {
					wg.done()
				}
				stdatomic.add_i64(ready_ptr, 1)
				for stdatomic.load_i64(go_ptr) == 0 {
					C.sched_yield()
				}
				ack := lp.submit_ack(sched_core.SubmitReq{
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
		for stdatomic.load_i64(ready_ptr) < burst_threads {
			C.sched_yield()
		}
		stdatomic.store_i64(go_ptr, 1)
		wg.wait()

		got := stdatomic.load_i64(first_ptr)
		if got > best_first {
			best_first = got
		}
	}

	assert best_first >= 2, 'expected idle burst coalesce to batch >=2 concurrent submits in Pass 1, got ${best_first}'

	// Negative control: delayed submits arriving after Pass 1 admission do not
	// coalesce into Pass 1 (Pass 1 admits solo request == 1).
	mut pt_delayed := kv_core.new_page_table(64, 16, true, true)
	mut sched_delayed := sched_core.new_scheduler(cs, &ms, &pt_delayed)
	sched_delayed.set_dry_run_accept_cap(0)
	mut lp_delayed := sched_core.new_owner_loop(&sched_delayed, .continuous)
	mut first_batch_delayed := i64(0)
	first_delayed_ptr := &first_batch_delayed
	pass1_done := chan bool{cap: 1}
	lp_delayed.set_admission_fn(fn [first_delayed_ptr, pass1_done] (c &sched_core.StepCtx) []int {
		if stdatomic.load_i64(first_delayed_ptr) == 0 && c.waiting_fifo.len > 0 {
			stdatomic.store_i64(first_delayed_ptr, i64(c.waiting_fifo.len))
			select {
				pass1_done <- true {}
				else {}
			}
		}
		return sched_core.default_admit(c)
	})
	lp_delayed.start()
	defer {
		lp_delayed.stop()
	}
	ack_d1 := lp_delayed.submit_ack(sched_core.SubmitReq{
		prompt_tokens:  [u32(40), 41, 42]
		max_new_tokens: 1
	}) or { panic('delayed submit_ack 1 failed: ${err}') }
	_ := <-pass1_done
	ack_d2 := lp_delayed.submit_ack(sched_core.SubmitReq{
		prompt_tokens:  [u32(50), 51, 52]
		max_new_tokens: 1
	}) or { panic('delayed submit_ack 2 failed: ${err}') }
	for {
		_ := <-ack_d1.ch or { break }
	}
	for {
		_ := <-ack_d2.ch or { break }
	}
	got_first_delayed := stdatomic.load_i64(first_delayed_ptr)
	assert got_first_delayed == 1, 'expected delayed submit not to coalesce in Pass 1, got ${got_first_delayed}'

	// Single-request wake should complete quickly (< 50 ms even under load; window is 150 us).
	t0 := time.sys_mono_now()
	ack_solo := lp.submit_ack(sched_core.SubmitReq{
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
	mut st := srv_http.LiveForwardState{}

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
