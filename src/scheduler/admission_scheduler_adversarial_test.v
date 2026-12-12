module scheduler

import config
import draft
import encoding.base64
import kv
import os
import storage
import substrate
import sync.stdatomic
import time

// Adversarial Suite 4: KV Pool Exhaustion & Backpressure, Mid-Prefill/Decode/Verify
// Cancellation, Radix Prefix Eviction Under Active Pinned Pages, and Branching /
// admission_bridge.v / stream.v Edge Cases.

struct AdvWatchdogFlag {
mut:
	done i64
}

struct BarrierSnap {
mut:
	free_pages int = -1
	active     int = -1
	gdn_free   int = -1
}

struct ForcedCapture {
mut:
	ids []int
}

struct VerifyProbe {
mut:
	calls          int
	saw_draft      bool
	step_n         int
}

fn adv_watchdog(budget_ms i64, desc string, f &AdvWatchdogFlag) {
	t0 := time.ticks()
	for {
		if stdatomic.load_i64(&f.done) != 0 {
			return
		}
		if time.ticks() - t0 > budget_ms {
			panic('ADVERSARIAL WATCHDOG TIMEOUT (${budget_ms}ms): ${desc}')
		}
		time.sleep(10 * time.millisecond)
	}
}

struct AdvLaneResult {
mut:
	lane         int
	job_id       int
	ok           bool
	finished     bool
	closed_clean bool
	tokens       int
	frames       int
	err_frames   int
	note         string
}

fn adv_run_lane(lane int, prompt []u32, max_new int, reserved_pages int, loop &OwnerLoop, out chan AdvLaneResult) {
	ack := loop.submit_ack(SubmitReq{
		prompt_tokens:  prompt.clone()
		max_new_tokens: max_new
		reserved_pages: reserved_pages
	}) or {
		out <- AdvLaneResult{
			lane: lane
			note: 'submit rejected: ${err.msg()}'
		}
		return
	}
	mut res := AdvLaneResult{
		lane:   lane
		job_id: ack.job_id
	}
	mut prev_step := -1
	mut guard := 0
	for {
		guard++
		if guard > 50000 {
			res.note = 'frame guard exceeded'
			break
		}
		fr := <-ack.ch or {
			res.closed_clean = true
			break
		}
		res.frames++
		if fr.error_msg.len > 0 {
			res.err_frames++
			res.note = 'error frame: ${fr.error_msg}'
		}
		if fr.step_index < prev_step {
			res.note = 'step_index regressed: ${prev_step} -> ${fr.step_index}'
		}
		prev_step = fr.step_index
		res.tokens += fr.new_tokens.len
		if fr.finished {
			res.finished = true
		}
	}
	res.ok = res.finished && res.closed_clean && res.err_frames == 0 && res.tokens == max_new
		&& res.note.len == 0
	out <- res
}

fn make_distinct_prompt(seed u32, length int) []u32 {
	mut p := []u32{cap: length}
	for i in 0 .. length {
		p << seed * u32(1000) + u32(i + 1)
	}
	return p
}

// ============================================================================
// 1. KV Pool Exhaustion & Backpressure
// ============================================================================
// Submit 20 concurrent requests into a tiny 16-page KV pool -> assert ALL 20
// eventually admit & complete with 0 deadlocks, 0 negative free pages, and
// 100% pages returned (free_pages == 16) after drain.
fn run_kv_pool_exhaustion_mode(mode SchedMode) {
	pool_pages := 16
	page_size := 16
	num_reqs := 20
	max_new := 6

	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size:   4
		page_size:        page_size
		chunk_size:       64
		draft_tokens:     0
		mtp_draft_tokens: 0
	})
	mut pt := kv.new_page_table(pool_pages, page_size, false, false)
	mut st := draft.new_mmap_store('', 1024)
	mut sa := new_scheduler(cs, unsafe { &st }, &pt)
	sa.set_dry_run_accept_cap(0)
	initial_gdn_slots := sa.gdn_mgr.free_ids.len

	mut o := new_owner_loop(&sa, mode)
	o.start()

	wf := &AdvWatchdogFlag{}
	go adv_watchdog(15000, 'kv_pool_exhaustion (${mode})', wf)

	results := chan AdvLaneResult{cap: num_reqs}
	for i in 0 .. num_reqs {
		// Distinct 20-token prompts (> page_size=16) so every prefill allocates
		// 2 pages and inserts 1 page into the radix cache, creating real pool
		// exhaustion & eviction pressure in the 16-page pool.
		prompt := make_distinct_prompt(u32(i + 1), 20)
		go adv_run_lane(i, prompt, max_new, 3, o, results)
	}

	mut ok_count := 0
	mut min_free_seen := pool_pages
	for _ in 0 .. num_reqs {
		r := <-results
		if !r.ok {
			stdatomic.store_i64(&wf.done, 1)
			o.stop()
			panic('kv_pool_exhaustion(${mode}) lane ${r.lane} (job ${r.job_id}) failed: finished=${r.finished} closed=${r.closed_clean} tokens=${r.tokens}/${max_new} errs=${r.err_frames} note=${r.note}')
		}
		ok_count++
		// Sample free_list through owner barrier to verify no negative free pages.
		mut snap := &BarrierSnap{}
		o.run_barrier(fn [mut o, mut snap] () {
			unsafe {
				snap.free_pages = o.sched.pt.free_list.len
			}
		})
		assert snap.free_pages >= 0
		if snap.free_pages < min_free_seen {
			min_free_seen = snap.free_pages
		}
	}

	assert ok_count == num_reqs
	assert min_free_seen >= 0

	// Drain radix cache via barrier and verify 100% KV pages + GDN slots returned.
	mut final_snap := &BarrierSnap{}
	o.run_barrier(fn [mut o, mut final_snap] () {
		unsafe {
			o.sched.reset_radix_cache()
			final_snap.free_pages = o.sched.pt.free_list.len
			final_snap.active = o.sched.jobs.len
			final_snap.gdn_free = o.sched.gdn_mgr.free_ids.len
		}
	})

	stdatomic.store_i64(&wf.done, 1)
	o.stop()

	assert final_snap.active == 0, 'expected 0 active jobs after drain, got ${final_snap.active}'
	assert final_snap.free_pages == pool_pages, 'expected free_pages == ${pool_pages}, got ${final_snap.free_pages}'
	assert final_snap.gdn_free == initial_gdn_slots, 'GDN slot leak: got ${final_snap.gdn_free}/${initial_gdn_slots}'
}

fn test_adversarial_kv_pool_exhaustion_20_concurrent_requests() {
	run_kv_pool_exhaustion_mode(.serial)
	run_kv_pool_exhaustion_mode(.continuous)
}

// ============================================================================
// 2. Mid-Prefill, Mid-Decode & Mid-Verify Cancellation
// ============================================================================
fn test_adversarial_mid_prefill_decode_verify_cancellation() {
	pool_pages := 16
	page_size := 16

	// 2a. Mid-chunked-prefill cancellation (direct Scheduler + OwnerLoop)
	{
		mut cs := config.new_config_store(config.RuntimeConfig{
			max_batch_size:   4
			page_size:        page_size
			chunk_size:       16 // forces 4 prefill chunks for a 64-token prompt
			draft_tokens:     0
			mtp_draft_tokens: 0
		})
		mut pt := kv.new_page_table(pool_pages, page_size, false, false)
		mut st := draft.new_mmap_store('', 1024)
		mut sa := new_scheduler(cs, unsafe { &st }, &pt)
		initial_slots := sa.gdn_mgr.free_ids.len

		jid := sa.submit_request(SubmitReq{
			prompt_tokens:  make_distinct_prompt(10, 64)
			max_new_tokens: 16
		}) or { panic('2a submit failed: ${err}') }

		// Step 1: ingests first 16 tokens (1 page allocated, 48 tokens still left).
		outs1 := sa.step_batch() or { panic('2a step 1 failed: ${err}') }
		assert outs1.len == 1
		assert outs1[0].prefill_toks == 16
		assert !outs1[0].finished
		assert sa.jobs.len == 1
		assert sa.jobs[0].prompt_left == 48
		assert pt.free_list.len < pool_pages

		// Cancel mid-chunked-prefill!
		assert sa.cancel_request(jid)
		sa.reset_radix_cache()
		assert sa.metrics().active_jobs == 0
		assert pt.free_list.len == pool_pages, 'mid-prefill cancel leaked KV pages: ${pt.free_list.len}/${pool_pages}'
		assert sa.gdn_mgr.free_ids.len == initial_slots, 'mid-prefill cancel leaked GDN slots'
	}

	// 2a-loop. Mid-chunked-prefill cancellation through OwnerLoop (verify out-channel closes cleanly)
	{
		mut cs := config.new_config_store(config.RuntimeConfig{
			max_batch_size:   4
			page_size:        page_size
			chunk_size:       16
			draft_tokens:     0
			mtp_draft_tokens: 0
		})
		mut pt := kv.new_page_table(pool_pages, page_size, false, false)
		mut st := draft.new_mmap_store('', 1024)
		mut sa := new_scheduler(cs, unsafe { &st }, &pt)
		initial_slots := sa.gdn_mgr.free_ids.len
		mut o := new_owner_loop(&sa, .serial)
		o.start()
		wf := &AdvWatchdogFlag{}
		go adv_watchdog(10000, 'mid-prefill owner cancel', wf)

		ack := o.submit_ack(SubmitReq{
			prompt_tokens:  make_distinct_prompt(11, 128) // 8 prefill chunks
			max_new_tokens: 16
		}) or { panic('2a-loop submit failed: ${err}') }

		// Wait for first prefill chunk frame, then cancel immediately.
		fr1 := <-ack.ch or { panic('2a-loop channel closed before first chunk') }
		assert fr1.prefill_toks == 16
		assert !fr1.finished
		o.cancel(ack.job_id)

		// Drain until clean channel close.
		mut closed := false
		for _ in 0 .. 1000 {
			_ := <-ack.ch or {
				closed = true
				break
			}
		}
		assert closed, 'mid-prefill cancel did not close out-channel'

		mut snap2a := &BarrierSnap{}
		o.run_barrier(fn [mut o, mut snap2a] () {
			unsafe {
				o.sched.reset_radix_cache()
				snap2a.free_pages = o.sched.pt.free_list.len
				snap2a.active = o.sched.metrics().active_jobs
				snap2a.gdn_free = o.sched.gdn_mgr.free_ids.len
			}
		})
		stdatomic.store_i64(&wf.done, 1)
		o.stop()

		assert snap2a.active == 0
		assert snap2a.free_pages == pool_pages, '2a-loop leaked KV pages: ${snap2a.free_pages}/${pool_pages}'
		assert snap2a.gdn_free == initial_slots, '2a-loop leaked GDN slots'
	}

	// 2b. Mid-decode cancellation through OwnerLoop
	{
		mut cs := config.new_config_store(config.RuntimeConfig{
			max_batch_size:   4
			page_size:        page_size
			chunk_size:       64
			draft_tokens:     0
			mtp_draft_tokens: 0
		})
		mut pt := kv.new_page_table(pool_pages, page_size, false, false)
		mut st := draft.new_mmap_store('', 1024)
		mut sa := new_scheduler(cs, unsafe { &st }, &pt)
		sa.set_dry_run_accept_cap(0)
		initial_slots := sa.gdn_mgr.free_ids.len
		mut o := new_owner_loop(&sa, .serial)
		o.start()
		wf := &AdvWatchdogFlag{}
		go adv_watchdog(10000, 'mid-decode owner cancel', wf)

		ack := o.submit_ack(SubmitReq{
			prompt_tokens:  make_distinct_prompt(12, 20)
			max_new_tokens: 40
		}) or { panic('2b submit failed: ${err}') }

		mut decode_frames := 0
		mut cancelled := false
		mut closed := false
		for _ in 0 .. 1000 {
			fr := <-ack.ch or {
				closed = true
				break
			}
			if fr.new_tokens.len > 0 {
				decode_frames++
				if decode_frames == 3 && !cancelled {
					o.cancel(ack.job_id)
					cancelled = true
				}
			}
		}
		assert cancelled
		assert closed, 'mid-decode cancel did not close out-channel'
		assert decode_frames < 40

		mut snap2b := &BarrierSnap{}
		o.run_barrier(fn [mut o, mut snap2b] () {
			unsafe {
				o.sched.reset_radix_cache()
				snap2b.free_pages = o.sched.pt.free_list.len
				snap2b.active = o.sched.metrics().active_jobs
				snap2b.gdn_free = o.sched.gdn_mgr.free_ids.len
			}
		})
		stdatomic.store_i64(&wf.done, 1)
		o.stop()

		assert snap2b.active == 0
		assert snap2b.free_pages == pool_pages, 'mid-decode cancel leaked KV pages: ${snap2b.free_pages}/${pool_pages}'
		assert snap2b.gdn_free == initial_slots, 'mid-decode cancel leaked GDN slots'
	}

	// 2c. Mid-speculative-verify cancellation & verify-time fault
	{
		mut cs := config.new_config_store(config.RuntimeConfig{
			max_batch_size:   4
			page_size:        page_size
			chunk_size:       64
			draft_tokens:     4
			mtp_draft_tokens: 4
		})
		mut pt := kv.new_page_table(pool_pages, page_size, false, false)
		mut st := draft.new_mmap_store('', 1024)
		mut sa := new_scheduler(cs, unsafe { &st }, &pt)
		initial_slots := sa.gdn_mgr.free_ids.len
		mut o := new_owner_loop(&sa, .serial)

		// Wire forward_fn that emits MTP tokens on decode step 1 so step 2 runs
		// speculative KV append + verify; on step 2, fire o.cancel(job_id) right
		// INSIDE speculative verify!
		mut vprobe := &VerifyProbe{}
		sa.set_forward_fn(fn [mut vprobe, mut o] (inp ForwardVerifyInput) !ForwardVerifyOutput {
			if inp.is_prefill {
				return ForwardVerifyOutput{
					next_token: u32(500)
					mtp_tokens: [u32(501), u32(502), u32(503), u32(504)]
				}
			}
			vprobe.calls++
			if inp.draft_tokens.len > 0 {
				vprobe.saw_draft = true
				o.cancel(inp.job_id)
			}
			return ForwardVerifyOutput{
				accepted_count: if inp.draft_tokens.len >= 2 { 2 } else { 0 }
				next_token:     u32(500 + vprobe.calls)
				mtp_tokens:     [u32(601), u32(602), u32(603), u32(604)]
			}
		})

		o.start()
		wf := &AdvWatchdogFlag{}
		go adv_watchdog(10000, 'mid-speculative-verify cancel', wf)

		ack := o.submit_ack(SubmitReq{
			prompt_tokens:  make_distinct_prompt(13, 20)
			max_new_tokens: 40
		}) or { panic('2c submit failed: ${err}') }

		mut closed := false
		for _ in 0 .. 1000 {
			_ := <-ack.ch or {
				closed = true
				break
			}
		}
		assert closed, 'mid-verify cancel did not close out-channel'
		assert vprobe.saw_draft, 'expected speculative verify path with draft_tokens.len > 0'

		mut snap2c := &BarrierSnap{}
		o.run_barrier(fn [mut o, mut snap2c] () {
			unsafe {
				o.sched.reset_radix_cache()
				snap2c.free_pages = o.sched.pt.free_list.len
				snap2c.active = o.sched.metrics().active_jobs
				snap2c.gdn_free = o.sched.gdn_mgr.free_ids.len
			}
		})
		stdatomic.store_i64(&wf.done, 1)
		o.stop()

		assert snap2c.active == 0
		assert snap2c.free_pages == pool_pages, 'mid-verify cancel leaked KV pages: ${snap2c.free_pages}/${pool_pages}'
		assert snap2c.gdn_free == initial_slots, 'mid-verify cancel leaked GDN slots'
	}

	// 2d. Speculative verify fault (error thrown AFTER speculative KV pages appended)
	{
		mut cs := config.new_config_store(config.RuntimeConfig{
			max_batch_size:   4
			page_size:        page_size
			chunk_size:       64
			draft_tokens:     4
			mtp_draft_tokens: 4
		})
		mut pt := kv.new_page_table(pool_pages, page_size, false, false)
		mut st := draft.new_mmap_store('', 1024)
		mut sa := new_scheduler(cs, unsafe { &st }, &pt)
		initial_slots := sa.gdn_mgr.free_ids.len

		mut vprobe2d := &VerifyProbe{}
		sa.set_forward_fn(fn [mut vprobe2d] (inp ForwardVerifyInput) !ForwardVerifyOutput {
			if inp.is_prefill {
				return ForwardVerifyOutput{
					next_token: u32(700)
					mtp_tokens: [u32(701), u32(702), u32(703), u32(704)]
				}
			}
			vprobe2d.step_n++
			if vprobe2d.step_n == 1 {
				return ForwardVerifyOutput{
					accepted_count: 0
					next_token:     u32(710)
					mtp_tokens:     [u32(711), u32(712), u32(713), u32(714)]
				}
			}
			assert inp.draft_tokens.len > 0
			return error('injected mid-speculative-verify fault')
		})

		_ := sa.submit_request(SubmitReq{
			prompt_tokens:  make_distinct_prompt(14, 16)
			max_new_tokens: 20
		}) or { panic('2d submit failed: ${err}') }

		_ = sa.step_batch() or { panic('2d prefill failed: ${err}') }
		_ = sa.step_batch() or { panic('2d decode 1 failed: ${err}') }
		outs3 := sa.step_batch() or { panic('2d decode 2 failed: ${err}') }
		assert outs3.len == 1
		assert outs3[0].finished
		assert outs3[0].finish_reason == 'fault'

		sa.reset_radix_cache()
		assert sa.metrics().active_jobs == 0
		assert pt.free_list.len == pool_pages, 'mid-verify fault leaked KV pages: ${pt.free_list.len}/${pool_pages}'
		assert sa.gdn_mgr.free_ids.len == initial_slots, 'mid-verify fault leaked GDN slots'
	}
}

// ============================================================================
// 3. Radix Prefix Eviction Under Active Pinned Pages
// ============================================================================
fn test_adversarial_radix_prefix_eviction_under_active_pinned_pages() {
	pool_pages := 12
	page_size := 16

	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size:        8
		page_size:             page_size
		chunk_size:            64
		draft_tokens:          0
		mtp_draft_tokens:      0
		uniprefill_keep_ratio: 1.0
	})
	mut pt := kv.new_page_table(pool_pages, page_size, false, false)
	mut st := draft.new_mmap_store('', 1024)
	mut sa := new_scheduler(cs, unsafe { &st }, &pt)
	sa.set_dry_run_accept_cap(0)
	initial_slots := sa.gdn_mgr.free_ids.len

	// Wire milestone hooks so radix prefix cache stores & restores GDN checkpoints
	// and attaches shared prefix pages via attach_prefix_pages.
	sa.set_milestone_hooks(
		fn (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
			return [i64(slot)], 1
		},
		fn (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) ! {},
		8,
		0,
		0,
	)

	// Shared 48-token prefix (3 full KV pages).
	shared_prefix := make_distinct_prompt(77, 48)

	// Step 1: Job 0 populates the radix prefix cache with the 3 shared pages.
	mut prompt0 := shared_prefix.clone()
	prompt0 << [u32(9001), u32(9002), u32(9003), u32(9004)]
	_ := sa.submit_request(SubmitReq{
		prompt_tokens:  prompt0
		max_new_tokens: 2
	}) or { panic('radix seed submit failed: ${err}') }

	for _ in 0 .. 20 {
		_ = sa.step_batch() or { panic('radix seed step failed: ${err}') }
		if sa.jobs.len == 0 {
			break
		}
	}
	assert sa.jobs.len == 0
	assert sa.radix_tree.cached_pages() == 3, 'expected 3 cached radix pages, got ${sa.radix_tree.cached_pages()}'

	// Step 2: Start Job A sharing those 3 prefix pages.
	mut prompt_a := shared_prefix.clone()
	prompt_a << [u32(9101), u32(9102), u32(9103), u32(9104)]
	job_a := sa.submit_request(SubmitReq{
		prompt_tokens:  prompt_a
		max_new_tokens: 20
	}) or { panic('Job A submit failed: ${err}') }

	assert sa.radix_prefix_hits == 1, 'Job A should hit radix prefix cache'
	assert sa.jobs.len == 1
	assert sa.jobs[0].id == job_a
	shared_pids := sa.jobs[0].page_ids.clone()
	assert shared_pids.len == 3

	// Snapshot Job A's shared prefix page invariants before heavy eviction pressure.
	mut expected_phashes := []u64{cap: shared_pids.len}
	mut expected_tok_counts := []int{cap: shared_pids.len}
	for pid in shared_pids {
		assert pt.pages[pid].state != .free_page
		assert pt.pages[pid].ref_count >= 2 // owned by Job A + pinned in radix tree
		expected_phashes << pt.pages[pid].phash
		expected_tok_counts << pt.pages[pid].tok_count
	}

	// Advance Job A through its 4-token tail prefill so it is actively decoding.
	_ = sa.step_batch() or { panic('Job A tail prefill failed: ${err}') }

	// Step 3: Submit Jobs B..F sequentially/overlapping with distinct 48-token prompts
	// to exhaust the 12-page pool and force heavy radix eviction while Job A runs!
	for idx in 0 .. 5 {
		prompt_other := make_distinct_prompt(u32(200 + idx), 52) // 4 pages each
		_ := sa.submit_request(SubmitReq{
			prompt_tokens:  prompt_other
			max_new_tokens: 2
		}) or { panic('Job B..F (${idx}) submit failed: ${err}') }

		// Step until this pressure job completes while Job A is still active.
		for _ in 0 .. 6 {
			_ = sa.step_batch() or { panic('pressure step failed: ${err}') }
			// Verify Job A is still active and NONE of its shared prefix pages
			// were freed, put in free_list, or corrupted during eviction!
			mut a_alive := false
			for j in sa.jobs {
				if j.id == job_a {
					a_alive = true
					break
				}
			}
			if a_alive {
				for k, pid in shared_pids {
					assert pt.pages[pid].state != .free_page, 'Job A active page ${pid} was FREED under eviction!'
					assert pt.pages[pid].ref_count >= 1, 'Job A active page ${pid} ref_count dropped to ${pt.pages[pid].ref_count}!'
					assert pid !in pt.free_list, 'Job A active page ${pid} appeared in free_list!'
					assert pt.pages[pid].phash == expected_phashes[k], 'Job A active page ${pid} phash corrupted!'
					assert pt.pages[pid].tok_count == expected_tok_counts[k], 'Job A active page ${pid} tok_count corrupted!'
				}
			}
			// Stop stepping once only Job A (or nothing) remains so we can submit next pressure job.
			if sa.jobs.len <= 1 {
				break
			}
		}
	}

	// Step 4: Drain Job A and any remaining jobs to completion.
	for _ in 0 .. 40 {
		if sa.jobs.len == 0 {
			break
		}
		_ = sa.step_batch() or { panic('final drain step failed: ${err}') }
	}
	assert sa.jobs.len == 0

	// Clear radix cache and verify 100% of KV pages and GDN slots returned.
	sa.reset_radix_cache()
	assert pt.free_list.len == pool_pages, 'radix eviction leaked KV pages: ${pt.free_list.len}/${pool_pages}'
	assert sa.gdn_mgr.free_ids.len == initial_slots, 'radix eviction leaked GDN slots'
}

// ============================================================================
// 4. Branching (n > 1, best_of > 1) & admission_bridge.v / stream.v Edge Cases
// ============================================================================
fn test_adversarial_branching_bridge_and_stream_edge_cases() {
	// 4a. Branching (n > 1, best_of > 1) context budget & admission integration
	{
		b_n := compute_request_context_budget(RequestBudgetInput{
			prompt_tokens:     128
			max_tokens:        64
			n:                 4
			best_of:           1
			draft_tokens:      4
			page_size:         64
			model_max_seq_len: 4096
		})
		assert b_n.branch_factor == 4
		// new_kv = 128 + 4*(64+4) = 400 -> ceil(400/64)+1 = 7+1 = 8
		assert b_n.new_kv_tokens == 400
		assert b_n.reserved_pages == 8
		assert !b_n.exceeds_model_limit

		b_bo := compute_request_context_budget(RequestBudgetInput{
			prompt_tokens:        128
			cached_prefix_tokens: 9999 // > prompt_tokens: must clamp to prompt_tokens
			max_tokens:           64
			n:                    2
			best_of:              8
			draft_tokens:         4
			page_size:            64
			model_max_seq_len:    4096
		})
		assert b_bo.branch_factor == 8
		// new_prompt = 0, new_kv = 8*(64+4) = 544 -> ceil(544/64)+1 = 9+1 = 10
		assert b_bo.new_kv_tokens == 544
		assert b_bo.reserved_pages == 10
	}

	// 4b. admission_bridge.v: fail-open on nil adm/sched, projection, forced_sink, retire
	{
		// Nil adm/sched must fail open to default_admit (max_batch capped FIFO).
		ctx_nil := StepCtx{
			step_index:   0
			sched_mode:   .continuous
			max_batch:    2
			page_budget:  0
			waiting_fifo: [10, 20, 30]
			running_set:  []int{}
		}
		assert my_admission(&ctx_nil) == [10, 20]

		// Wired adm + sched: respects page_budget, triggers forced_sink on I5 expiry,
		// and retire() clears starvation age for job-id reuse.
		mut cs := config.new_config_store(config.RuntimeConfig{
			max_batch_size:   2
			page_size:        16
			mtp_draft_tokens: 4
			hybrid_tokens:    6
		})
		mut pt := kv.new_page_table(16, 16, false, false)
		mut st := draft.new_mmap_store('', 1024)
		mut sa := new_scheduler(cs, unsafe { &st }, &pt)
		mut adm := new_admission_accounting()

		// Verify draft_width_ceiling picks max(mtp_draft_tokens, hybrid_tokens) = 6
		// both with has_cfg=false (cfg_store fallback) and has_cfg=true.
		ctx_nocfg := StepCtx{ has_cfg: false }
		assert draft_width_ceiling(&ctx_nocfg, &sa) == 6
		ctx_cfg := StepCtx{
			has_cfg: true
			cfg:     config.RuntimeConfig{ mtp_draft_tokens: 8, hybrid_tokens: 3 }
		}
		assert draft_width_ceiling(&ctx_cfg, &sa) == 8

		// Create an OwnerLoop to populate lp.pending for bridge projection.
		mut o := new_owner_loop(&sa, .continuous)
		o.pending[101] = SubmitReq{
			prompt_tokens:  make_distinct_prompt(1, 32)
			max_new_tokens: 32
			reserved_pages: 10
		}
		o.pending[102] = SubmitReq{
			prompt_tokens:  make_distinct_prompt(2, 16)
			max_new_tokens: 8
			reserved_pages: 3
		}

		// Step 0, budget=4: job 101 needs 10 (waits), job 102 needs 3 (backfills!).
		mut forced_cap := &ForcedCapture{}
		ctx0 := StepCtx{
			step_index:   0
			sched_mode:   .continuous
			max_batch:    2
			page_budget:  4
			waiting_fifo: [101, 102]
			running_set:  []int{}
			has_cfg:      true
			cfg:          cs.snapshot()
			adm:          &adm
			sched:        &sa
			loop_ref:     o
			forced_sink:  fn [mut forced_cap] (forced []int, _ &StepCtx) {
				forced_cap.ids << forced
			}
		}
		admitted0 := my_admission(&ctx0)
		assert admitted0 == [102]
		assert forced_cap.ids.len == 0

		// At step_index == W = 2*max_batch = 4, job 101 must force-admit & invoke forced_sink.
		ctx4 := StepCtx{
			...ctx0
			step_index:   4
			waiting_fifo: [101]
		}
		admitted4 := my_admission(&ctx4)
		assert admitted4 == [101]
		assert forced_cap.ids == [101]
		assert adm.forced_count[101] == 1

		// retire() clears both last_eligible_step and forced_count.
		adm.retire(101)
		assert 101 !in adm.last_eligible_step
		assert 101 !in adm.forced_count
	}

	// 4c. Oversize prompt exceeding total KV pool -> immediate clean rejection (NOT deadlock!)
	//     AND oversize max_new_tokens with reserved_pages==0 in serial mode -> NOT deadlock!
	{
		pool_pages := 8
		page_size := 16
		mut cs := config.new_config_store(config.RuntimeConfig{
			max_batch_size:   4
			page_size:        page_size
			chunk_size:       64
			draft_tokens:     0
			mtp_draft_tokens: 0
		})
		mut pt := kv.new_page_table(pool_pages, page_size, false, false)
		mut st := draft.new_mmap_store('', 1024)
		mut sa := new_scheduler(cs, unsafe { &st }, &pt)
		sa.set_dry_run_accept_cap(0)
		mut o := new_owner_loop(&sa, .serial)
		o.start()
		wf := &AdvWatchdogFlag{}
		go adv_watchdog(10000, 'oversize prompt & reserved_pages=0', wf)

		// Oversize prompt: 9 pages (144 tokens) > 8-page pool -> immediate rejection!
		mut rejected := false
		_ = o.submit(SubmitReq{
			prompt_tokens:  make_distinct_prompt(30, 144)
			max_new_tokens: 4
		}) or {
			rejected = true
			chan StepOutput{}
		}
		assert rejected, 'oversize prompt exceeding total KV pool must be rejected immediately'

		// Also verify submit_ack rejects immediately.
		mut rejected_ack := false
		_ = o.submit_ack(SubmitReq{
			prompt_tokens:  make_distinct_prompt(31, 200)
			max_new_tokens: 4
		}) or {
			rejected_ack = true
			OwnerSubmitAck{}
		}
		assert rejected_ack, 'submit_ack must reject oversize prompt immediately'

		// Adversarial: prompt fits (2 pages = 32 tokens), reserved_pages=0 (omitted),
		// max_new_tokens=200 (so worst_case_pages(32, 200, 0, 16) = 16 > pool_pages=8)!
		// In serial mode this must NOT deadlock — it must admit and stop cleanly at pool capacity.
		ch_big := o.submit(SubmitReq{
			prompt_tokens:  make_distinct_prompt(32, 32)
			max_new_tokens: 200
			reserved_pages: 0
		}) or { panic('valid prompt with large max_new_tokens was unexpectedly rejected: ${err}') }

		mut big_finished := false
		mut big_closed := false
		for _ in 0 .. 2000 {
			fr := <-ch_big or {
				big_closed = true
				break
			}
			if fr.finished {
				big_finished = true
			}
		}
		assert big_finished && big_closed, 'large max_new_tokens with reserved_pages=0 failed to finish cleanly'

		// Verify loop is still alive and returns 100% of KV pages.
		ch_ok := o.submit(SubmitReq{
			prompt_tokens:  make_distinct_prompt(33, 16)
			max_new_tokens: 4
		}) or { panic('post-oversize normal submit failed: ${err}') }
		mut ok_toks := 0
		for {
			fr := <-ch_ok or { break }
			ok_toks += fr.new_tokens.len
		}
		assert ok_toks == 4

		mut snap4c := &BarrierSnap{}
		o.run_barrier(fn [mut o, mut snap4c] () {
			unsafe {
				o.sched.reset_radix_cache()
				snap4c.free_pages = o.sched.pt.free_list.len
			}
		})
		stdatomic.store_i64(&wf.done, 1)
		o.stop()
		assert snap4c.free_pages == pool_pages
	}

	// 4d. stream.v: StopClipper & StreamDecoder edge cases
	{
		// Split stop string across 4 steps + trailing text after stop must be clipped.
		mut clip := new_stop_clipper(['END_TURN', 'STOP'])
		assert clip.feed('hello EN') == 'hello '
		assert clip.feed('D_TU') == ''
		assert clip.feed('R') == ''
		assert clip.feed('N trailing') == ''
		assert clip.stop_hit
		assert clip.matched_stop == 'END_TURN'
		// Terminal idempotence: subsequent feeds emit nothing.
		assert clip.feed('more text') == ''

		// False alarm prefix holdback must be flushed cleanly at end of stream.
		mut clip2 := new_stop_clipper(['STOP'])
		assert clip2.feed('almost STO') == 'almost '
		assert !clip2.stop_hit
		assert clip2.flush() == 'STO'
		assert clip2.flush() == ''

		// Earliest match across overlapping stop strings.
		mut clip3 := new_stop_clipper(['BC', 'AB'])
		assert clip3.feed('xxABCyy') == 'xx'
		assert clip3.stop_hit
		assert clip3.matched_stop == 'AB'

		// Multi-byte UTF-8 (4-byte emoji U+1F600 = F0 9F 98 80) split across steps.
		mut clip_utf := new_stop_clipper(['<end>'])
		e_bytes := [u8(0xF0), 0x9F, 0x98, 0x80]
		p1 := 'hi ' + e_bytes[0..2].bytestr()
		p2 := e_bytes[2..4].bytestr() + ' ok'
		out1 := clip_utf.feed(p1)
		assert out1 == 'hi '
		out2 := clip_utf.feed(p2)
		assert out2 == e_bytes.bytestr() + ' ok'

		// StreamDecoder: stop_hit overrides finish_reason='length' -> 'stop', and sse_frame formats cleanly.
		mut dec := new_stream_decoder(42, ['<|end|>'])
		detok := fn (toks []u32) string {
			mut s := ''
			for t in toks {
				if t == 1 {
					s += 'alpha <|'
				} else if t == 2 {
					s += 'end|> omega'
				}
			}
			return s
		}
		f1 := dec.on_step(StepOutput{ job_id: 42, step_index: 7, new_tokens: [u32(1)] }, detok)
		assert f1.step_index == 7
		assert f1.content == 'alpha '
		assert !f1.finished
		f2 := dec.on_step(StepOutput{
			job_id:        42
			step_index:    8
			new_tokens:    [u32(2)]
			finished:      true
			finish_reason: 'length'
		}, detok)
		assert f2.step_index == 8
		assert f2.content == ''
		assert f2.finished
		assert f2.finish_reason == 'stop'
		sse := f2.sse_frame('req-1', 'test-model', 123456)
		assert sse.starts_with(': esv-step 8\n')
		assert sse.contains('"finish_reason":"stop"')
	}

	// 4e. OwnerLoop channel backpressure / stalled consumer close semantics
	{
		pool_pages := 16
		page_size := 16
		mut cs := config.new_config_store(config.RuntimeConfig{
			max_batch_size:   4
			page_size:        page_size
			chunk_size:       64
			draft_tokens:     0
			mtp_draft_tokens: 0
		})
		mut pt := kv.new_page_table(pool_pages, page_size, false, false)
		mut st := draft.new_mmap_store('', 1024)
		mut sa := new_scheduler(cs, unsafe { &st }, &pt)
		sa.set_dry_run_accept_cap(0)
		initial_slots := sa.gdn_mgr.free_ids.len
		mut o := new_owner_loop(&sa, .continuous)
		o.start()
		wf := &AdvWatchdogFlag{}
		go adv_watchdog(10000, 'stalled consumer backpressure', wf)

		// Submit a stalled consumer job (300 tokens > channel cap 256) and NEVER read from ch_stalled.
		ch_stalled := o.submit(SubmitReq{
			prompt_tokens:  make_distinct_prompt(40, 16)
			max_new_tokens: 300
			reserved_pages: 4
		}) or { panic('stalled submit failed: ${err}') }

		// Concurrently submit a healthy job that drains normally — owner loop must NOT wedge!
		ch_healthy := o.submit(SubmitReq{
			prompt_tokens:  make_distinct_prompt(41, 16)
			max_new_tokens: 10
			reserved_pages: 2
		}) or { panic('healthy submit failed: ${err}') }

		mut healthy_toks := 0
		mut healthy_fin := false
		for {
			fr := <-ch_healthy or { break }
			healthy_toks += fr.new_tokens.len
			if fr.finished {
				healthy_fin = true
			}
		}
		assert healthy_fin && healthy_toks == 10

		// Drain ch_stalled AFTER the owner loop cancelled it on overflow — it must reach EOF cleanly!
		mut drained_stalled := 0
		mut stalled_closed := false
		for _ in 0 .. 1000 {
			_ := <-ch_stalled or {
				stalled_closed = true
				break
			}
			drained_stalled++
		}
		assert stalled_closed, 'stalled consumer channel did not close on backpressure overflow'
		assert drained_stalled <= 256

		mut snap4e := &BarrierSnap{}
		o.run_barrier(fn [mut o, mut snap4e] () {
			unsafe {
				o.sched.reset_radix_cache()
				snap4e.free_pages = o.sched.pt.free_list.len
				snap4e.active = o.sched.metrics().active_jobs
				snap4e.gdn_free = o.sched.gdn_mgr.free_ids.len
			}
		})
		stdatomic.store_i64(&wf.done, 1)
		o.stop()

		assert snap4e.active == 0
		assert snap4e.free_pages == pool_pages, 'stalled consumer leaked KV pages: ${snap4e.free_pages}/${pool_pages}'
		assert snap4e.gdn_free == initial_slots, 'stalled consumer leaked GDN slots'
	}
}

@[heap]
struct ThreeTierMockIO {
mut:
	pages           map[int][]u8
	restored_gdn    []u8
	restored_ple    []u8
	restored_hist   []i64
	restored_photon int
	restore_calls   int
	export_calls    int
	import_calls    int
}

fn test_three_tier_prefix_offload_restore_and_restart_warm_nvme() {
	tmp_dir := os.join_path(os.temp_dir(), 'esv_3tier_restart_test_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	pool_pages := 4
	page_size := 16
	page_bytes := page_size * 4 // 64 bytes per full page in PageTable.data
	gdn_sz := u64(32)
	ple_sz := u64(16)

	mut expected_gdn := []u8{len: int(gdn_sz)}
	for i := 0; i < int(gdn_sz); i++ {
		expected_gdn[i] = u8(0xa0 + i)
	}
	mut expected_ple := []u8{len: int(ple_sz)}
	for i := 0; i < int(ple_sz); i++ {
		expected_ple[i] = u8(0xb0 + i)
	}
	expected_hist := [i64(42), i64(99)]
	expected_photon := 7

	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size:                   2
		page_size:                        page_size
		chunk_size:                       64
		draft_tokens:                     0
		mtp_draft_tokens:                 0
		uniprefill_keep_ratio:            1.0
		recurrent_checkpoint_interval_pp: 32
	})

	mut disk := storage.new_disk_tier(tmp_dir, 16)
	mut pt := kv.new_page_table(pool_pages, page_size, false, false)
	pt.attach_disk_tier(&disk)
	pt.max_ram_bytes = u64(page_bytes) // 1 page RAM budget -> 2nd offloaded page spills to DiskTier

	mut st := draft.new_mmap_store('', 1024)
	mut sa := new_scheduler(cs, unsafe { &st }, &pt)
	sa.set_dry_run_accept_cap(0)
	sa.gdn_milestones.attach_disk_tier(&disk)

	mut mock := &ThreeTierMockIO{
		pages: map[int][]u8{}
	}
	mut pt_ptr := &pt
	sa.set_kv_page_io_hooks(
		fn [mut mock, mut pt_ptr] (pid int) ![]u8 {
			mock.export_calls++
			if data := mock.pages[pid] {
				if data.len > 0 {
					return data.clone()
				}
			}
			if pid >= 0 && pid < pt_ptr.pages.len && pt_ptr.pages[pid].data.len > 0 {
				return pt_ptr.pages[pid].data.clone()
			}
			return error('missing page ${pid}')
		},
		fn [mut mock, mut pt_ptr] (pid int, data []u8) ! {
			mock.import_calls++
			mock.pages[pid] = data.clone()
			if pid >= 0 && pid < pt_ptr.pages.len {
				pt_ptr.pages[pid].data = data.clone()
			}
		},
	)
	sa.set_milestone_hooks(
		fn [expected_gdn, expected_ple, expected_hist, expected_photon] (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
			_ = slot
			if gdn_dst != unsafe { nil } {
				unsafe { C.memcpy(gdn_dst, expected_gdn.data, expected_gdn.len) }
			}
			if ple_dst != unsafe { nil } {
				unsafe { C.memcpy(ple_dst, expected_ple.data, expected_ple.len) }
			}
			return expected_hist.clone(), expected_photon
		},
		fn [mut mock, gdn_sz, ple_sz] (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) ! {
			_ = slot
			mock.restore_calls++
			mut gb := []u8{len: int(gdn_sz)}
			if gdn_src != unsafe { nil } {
				unsafe { C.memcpy(gb.data, gdn_src, int(gdn_sz)) }
			}
			mut pb := []u8{len: int(ple_sz)}
			if ple_src != unsafe { nil } {
				unsafe { C.memcpy(pb.data, ple_src, int(ple_sz)) }
			}
			mock.restored_gdn = gb
			mock.restored_ple = pb
			mock.restored_hist = hist.clone()
			mock.restored_photon = photon_len
		},
		4,
		gdn_sz,
		ple_sz,
	)

	// Step 2: Prefill Prompt A (2 full pages = 32 tokens + 4 tail tokens) -> cached in VRAM.
	prefix_a := make_distinct_prompt(101, 32)
	mut prompt_a := prefix_a.clone()
	prompt_a << [u32(8001), u32(8002), u32(8003), u32(8004)]

	_ := sa.submit_request(SubmitReq{
		prompt_tokens:  prompt_a
		max_new_tokens: 2
	}) or { panic('Prompt A submit failed: ${err}') }

	for _ in 0 .. 20 {
		_ = sa.step_batch() or { panic('Prompt A step failed: ${err}') }
		if sa.jobs.len == 0 {
			break
		}
	}
	assert sa.jobs.len == 0
	assert sa.radix_tree.cached_pages() == 2

	// Capture expected exact bytes for Prompt A's 2 prefix pages.
	m_vram := sa.radix_tree.match_prefix_full(prefix_a, page_size)
	assert m_vram.page_ids.len == 2
	expected_a0 := pt.pages[m_vram.page_ids[0]].data.clone()
	expected_a1 := pt.pages[m_vram.page_ids[1]].data.clone()
	assert expected_a0.len == page_bytes
	assert expected_a1.len == page_bytes
	assert expected_a0 != expected_a1

	// Step 3: Submit Prompt B (40 tokens = 3 pages + 1 headroom = 4) -> forces VRAM eviction
	// of Prompt A's 2 pages: 1 spills to RAM, 1 spills to DiskTier!
	prompt_b := make_distinct_prompt(202, 40)
	_ := sa.submit_request(SubmitReq{
		prompt_tokens:  prompt_b
		max_new_tokens: 2
	}) or { panic('Prompt B submit failed: ${err}') }

	for _ in 0 .. 20 {
		_ = sa.step_batch() or { panic('Prompt B step failed: ${err}') }
		if sa.jobs.len == 0 {
			break
		}
	}
	assert sa.jobs.len == 0
	assert mock.export_calls >= 2
	assert pt.ram_prefix_pages_count() >= 1, 'expected >= 1 offloaded page in RAM, got ${pt.ram_prefix_pages_count()}'
	assert pt.disk_prefix_pages_count() >= 1, 'expected >= 1 offloaded page in DiskTier, got ${pt.disk_prefix_pages_count()}'

	// Step 4: Re-submit Prompt A -> transparently restores from RAM + parallel DiskTier prefetch
	// back into VRAM with exact byte match AND GDN milestone intact.
	mut prompt_a2 := prefix_a.clone()
	prompt_a2 << [u32(9001), u32(9002), u32(9003), u32(9004)]
	mock.restore_calls = 0

	jid_a2 := sa.submit_request(SubmitReq{
		prompt_tokens:  prompt_a2
		max_new_tokens: 2
	}) or { panic('Prompt A2 submit failed: ${err}') }

	assert sa.radix_prefix_hits >= 1, 'expected radix_prefix_hits >= 1, got ${sa.radix_prefix_hits}'
	assert pt.prefix_ram_hits >= 1, 'expected prefix_ram_hits >= 1, got ${pt.prefix_ram_hits}'
	assert pt.prefix_disk_hits >= 1, 'expected prefix_disk_hits >= 1, got ${pt.prefix_disk_hits}'
	assert mock.restore_calls == 1
	assert mock.restored_gdn == expected_gdn
	assert mock.restored_ple == expected_ple
	assert mock.restored_hist == expected_hist
	assert mock.restored_photon == expected_photon

	a2_pids := pt.seq_pages[jid_a2] or { panic('missing seq_pages for jid_a2') }
	assert a2_pids.len == 2
	assert mock.pages[a2_pids[0]] == expected_a0
	assert mock.pages[a2_pids[1]] == expected_a1

	for _ in 0 .. 20 {
		_ = sa.step_batch() or { panic('Prompt A2 step failed: ${err}') }
		if sa.jobs.len == 0 {
			break
		}
	}
	assert sa.jobs.len == 0

	// Second reuse of Prompt A (reuse_hits == 2): stays in VRAM/RAM with zero live NVMe writes.
	mut prompt_a3 := prefix_a.clone()
	prompt_a3 << [u32(9101), u32(9102), u32(9103), u32(9104)]
	_ := sa.submit_request(SubmitReq{
		prompt_tokens:  prompt_a3
		max_new_tokens: 2
	}) or { panic('Prompt A3 submit failed: ${err}') }
	assert sa.radix_prefix_hits >= 2
	assert sa.pending_disk_persists.len == 0
	for _ in 0 .. 20 {
		_ = sa.step_batch() or { panic('Prompt A3 step failed: ${err}') }
		if sa.jobs.len == 0 {
			break
		}
	}
	assert sa.jobs.len == 0

	// Step 5: Simulate engine restart -> persist long-lived prefixes on shutdown, then fresh DiskTier, PageTable, Scheduler, empty RadixTree & GdnMilestoneCache.
	assert sa.persist_long_lived_on_shutdown(2) == 1
	sa.flush_pending_disk_persistence(0)
	pt.flush_ram_to_disk()
	disk.flush_on_unload()
	disk.close_all()

	mut disk2 := storage.new_disk_tier(tmp_dir, 16)
	defer {
		disk2.close_all()
	}
	mut pt2 := kv.new_page_table(pool_pages, page_size, false, false)
	pt2.attach_disk_tier(&disk2)
	pt2.max_ram_bytes = u64(page_bytes)

	mut st2 := draft.new_mmap_store('', 1024)
	mut sa2 := new_scheduler(cs, unsafe { &st2 }, &pt2)
	sa2.set_dry_run_accept_cap(0)
	sa2.gdn_milestones.attach_disk_tier(&disk2)

	mut mock2 := &ThreeTierMockIO{
		pages: map[int][]u8{}
	}
	mut pt2_ptr := &pt2
	sa2.set_kv_page_io_hooks(
		fn [mut mock2, mut pt2_ptr] (pid int) ![]u8 {
			mock2.export_calls++
			if data := mock2.pages[pid] {
				if data.len > 0 {
					return data.clone()
				}
			}
			if pid >= 0 && pid < pt2_ptr.pages.len && pt2_ptr.pages[pid].data.len > 0 {
				return pt2_ptr.pages[pid].data.clone()
			}
			return error('missing page ${pid}')
		},
		fn [mut mock2, mut pt2_ptr] (pid int, data []u8) ! {
			mock2.import_calls++
			mock2.pages[pid] = data.clone()
			if pid >= 0 && pid < pt2_ptr.pages.len {
				pt2_ptr.pages[pid].data = data.clone()
			}
		},
	)
	sa2.set_milestone_hooks(
		fn [expected_gdn, expected_ple, expected_hist, expected_photon] (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
			_ = slot
			if gdn_dst != unsafe { nil } {
				unsafe { C.memcpy(gdn_dst, expected_gdn.data, expected_gdn.len) }
			}
			if ple_dst != unsafe { nil } {
				unsafe { C.memcpy(ple_dst, expected_ple.data, expected_ple.len) }
			}
			return expected_hist.clone(), expected_photon
		},
		fn [mut mock2, gdn_sz, ple_sz] (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) ! {
			_ = slot
			mock2.restore_calls++
			mut gb := []u8{len: int(gdn_sz)}
			if gdn_src != unsafe { nil } {
				unsafe { C.memcpy(gb.data, gdn_src, int(gdn_sz)) }
			}
			mut pb := []u8{len: int(ple_sz)}
			if ple_src != unsafe { nil } {
				unsafe { C.memcpy(pb.data, ple_src, int(ple_sz)) }
			}
			mock2.restored_gdn = gb
			mock2.restored_ple = pb
			mock2.restored_hist = hist.clone()
			mock2.restored_photon = photon_len
		},
		4,
		gdn_sz,
		ple_sz,
	)

	assert sa2.radix_tree.cached_pages() == 0
	jid_warm := sa2.submit_request(SubmitReq{
		prompt_tokens:  prompt_a2
		max_new_tokens: 2
	}) or { panic('restart-warm Prompt A submit failed: ${err}') }

	assert sa2.radix_prefix_hits == 1, 'expected restart-warm radix_prefix_hits == 1, got ${sa2.radix_prefix_hits}'
	assert pt2.prefix_disk_hits >= 2, 'expected restart-warm prefix_disk_hits >= 2, got ${pt2.prefix_disk_hits}'
	assert mock2.import_calls == 2
	assert mock2.restore_calls == 1
	assert mock2.restored_gdn == expected_gdn
	assert mock2.restored_ple == expected_ple
	assert mock2.restored_hist == expected_hist
	assert mock2.restored_photon == expected_photon

	warm_pids := pt2.seq_pages[jid_warm] or { panic('missing seq_pages for jid_warm') }
	assert warm_pids.len == 2
	assert mock2.pages[warm_pids[0]] == expected_a0
	assert mock2.pages[warm_pids[1]] == expected_a1

	for _ in 0 .. 20 {
		_ = sa2.step_batch() or { panic('restart-warm step failed: ${err}') }
		if sa2.jobs.len == 0 {
			break
		}
	}
	assert sa2.jobs.len == 0
	sa2.reset_radix_cache()
	assert pt2.free_list.len == pool_pages, 'restart-warm leaked KV pages: ${pt2.free_list.len}/${pool_pages}'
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
	mut pt := kv.new_page_table(pool_pages, page_size, false, false)
	mut st := draft.new_mmap_store('', 1024)
	mut sa := new_scheduler(cs, unsafe { &st }, &pt)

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
	_ = sa.submit_request(SubmitReq{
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
	mut pt := kv.new_page_table(pool_pages, page_size, false, false)
	mut st := draft.new_mmap_store('', 1024)
	mut sa := new_scheduler(cs, unsafe { &st }, &pt)

	mut bp := &BypassProbe{}
	sa.set_forward_fn(fn [mut bp] (inp ForwardVerifyInput) !ForwardVerifyOutput {
		if inp.is_prefill {
			return ForwardVerifyOutput{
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
		return ForwardVerifyOutput{
			accepted_count: acc
			next_token:     base
			mtp_tokens:     [base + 1, base + 2, base + 3, base + 4]
		}
	})

	jid := sa.submit_request(SubmitReq{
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
	sa.set_job_forced_draft(jid, [u32(777), 778, 779])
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
	mut st := draft.new_mmap_store('', 1024)
	mut pt := kv.new_page_table(pool_pages, page_size, false, false)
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
	mut sa := new_scheduler(cs, unsafe { &st }, &pt)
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
	sa.set_forward_fn(fn [mut sd_ref] (inp ForwardVerifyInput) !ForwardVerifyOutput {
		if !inp.is_prefill {
			unsafe {
				(*sd_ref) << inp.draft_tokens.len
			}
		}
		return ForwardVerifyOutput{
			accepted_count: if inp.draft_tokens.len > 0 { 1 } else { 0 }
			next_token:     u32(42)
			mtp_tokens:     [u32(43), 44, 45, 46]
		}
	})
	mut prompt := []u32{cap: 32}
	for i in 0 .. 32 {
		prompt << u32(100 + i)
	}
	_ = sa.submit_request(SubmitReq{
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
	_ = sa.submit_request(SubmitReq{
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

	// 3rd request reusing the same prefix (2nd Radix hit, reuse_hits == 2): still zero live NVMe writes while VRAM/RAM have space.
	mut prompt3 := prompt[..16].clone()
	for i in 0 .. 16 {
		prompt3 << u32(300 + i)
	}
	_ = sa.submit_request(SubmitReq{
		prompt_tokens:  prompt3
		max_new_tokens: 2
		temperature:    f32(0.0)
	}) or { panic('submit_request 3 failed: ${err}') }
	assert sa.radix_prefix_hits == 2, 'expected 2 radix prefix hits, got ${sa.radix_prefix_hits}'
	assert sa.pending_disk_persists.len == 0, 'expected 0 pending disk persists during live serving at reuse_hits=2, got ${sa.pending_disk_persists.len}'
	assert export_calls == 0, 'expected 0 live exports at reuse_hits=2, got ${export_calls}'
	assert sa.flush_pending_disk_persistence(0) == 0, 'expected 0 flushed items during live serving at reuse_hits=2'
	for _ in 0 .. 20 {
		if sa.jobs.len == 0 {
			break
		}
		_ = sa.step_batch() or { panic('request 3 step failed: ${err}') }
	}
	assert sa.jobs.len == 0

	// 4th request reusing the same prefix (3rd Radix hit, reuse_hits == 3): still zero live NVMe writes.
	mut prompt4 := prompt[..16].clone()
	for i in 0 .. 16 {
		prompt4 << u32(400 + i)
	}
	_ = sa.submit_request(SubmitReq{
		prompt_tokens:  prompt4
		max_new_tokens: 2
		temperature:    f32(0.0)
	}) or { panic('submit_request 4 failed: ${err}') }
	assert sa.radix_prefix_hits == 3, 'expected 3 radix prefix hits, got ${sa.radix_prefix_hits}'
	assert sa.pending_disk_persists.len == 0, 'expected 0 pending disk persists during live serving at reuse_hits=3, got ${sa.pending_disk_persists.len}'
	assert export_calls == 0, 'expected 0 live exports at reuse_hits=3, got ${export_calls}'
	assert sa.flush_pending_disk_persistence(0) == 0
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
	mut pt := kv.new_page_table(pool_pages, page_size, false, false)
	mut st := draft.new_mmap_store('', 1024)
	mut sa := new_scheduler(cs, unsafe { &st }, &pt)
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
	sa.set_forward_fn(fn [mut rp, pat] (inp ForwardVerifyInput) !ForwardVerifyOutput {
		if inp.is_prefill {
			return ForwardVerifyOutput{}
		}
		if inp.draft_tokens.len > rp.max_proposed {
			rp.max_proposed = inp.draft_tokens.len
		}
		acc := inp.draft_tokens.len
		rp.pos = (rp.pos + acc) % pat.len
		next_tok := pat[rp.pos]
		rp.pos = (rp.pos + 1) % pat.len
		return ForwardVerifyOutput{
			accepted_count: acc
			next_token:     next_tok
		}
	})

	_ = sa.submit_request(SubmitReq{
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
	mut ov := new_overlap_scheduler()
	assert ov.active == .slot_a
	assert ov.active.flip() == .slot_b
	assert ov.active.flip().flip() == .slot_a

	// Verify all 4 RoundLaneMode selections including adaptive plain fallback.
	assert select_round_lane(0, 3, 4, true, 0.72) == .mtp_pack
	assert select_round_lane(0, 3, 4, true, 0.20) == .lane_plain // low accept rate fallback
	assert select_round_lane(1, 2, 0, false, 0.0) == .pipe_tail_split
	assert select_round_lane(0, 2, 0, false, 0.0) == .rowcopy
	assert select_round_lane(0, 1, 0, false, 0.0) == .lane_plain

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
	plan := plan_round_tail_split(1500, 128, 1024)
	assert plan.head_prefill_toks + plan.tail_prefill_toks == 1500
	assert plan.total_rows == 1024
	assert plan.head_prefill_toks == 896
	assert plan.tail_prefill_toks == 604
	assert plan.split_active

	// Adversarial edge case: decode_rows exceeds chunk_cap (no underflow).
	adv := plan_round_tail_split(500, 200, 128)
	assert adv.head_prefill_toks == 0
	assert adv.tail_prefill_toks == 500
	assert adv.decode_rows == 200

	// Live OwnerLoop integration: every step commits an overlap round.
	mut cs := config.new_config_store(config.RuntimeConfig{ max_batch_size: 4 })
	mut pt := kv.new_page_table(64, 64, false, false)
	mut ms := draft.new_mmap_store('', 1024)
	mut sched := new_scheduler(cs, unsafe { &ms }, &pt)
	sched.set_dry_run_accept_cap(0)
	mut lp := new_owner_loop(&sched, .serial)
	lp.start()
	ch := lp.submit(SubmitReq{
		prompt_tokens:  [u32(10), 11, 12, 13]
		max_new_tokens: 4
	}) or { panic('submit failed: ${err}') }
	for _ in 0 .. 100 {
		_ = <-ch or { break }
	}
	lp.stop()
	assert lp.overlap_stats().total_rounds >= 4
}

fn test_d8_02_time_share_decode_debt_window_cap_and_coalescing() {
	mut ts := new_time_share_policy()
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

	// Decode steps pay down debt and clamp symmetrically to [-max_debt_ns, +max_debt_ns].
	ts.record_step(0, 1_000_000_000)
	assert ts.decode_debt_ns == -ts.max_debt_ns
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
	mut pt := kv.new_page_table(64, 16, false, false)
	mut ms := draft.new_mmap_store('', 1024)
	mut sa := new_scheduler(cs, unsafe { &ms }, &pt)
	_ = sa.submit_request(SubmitReq{ prompt_tokens: [u32(1), 2, 3, 4], max_new_tokens: 10 }) or {
		panic(err)
	}
	_ = sa.step_batch() or { panic(err) } // job 1 enters decode
	_ = sa.submit_request(SubmitReq{ prompt_tokens: [u32(5), 6, 7, 8], max_new_tokens: 10 }) or {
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
	mut pt := kv.new_page_table(64, 16, false, false)
	mut ms := draft.new_mmap_store('', 1024)
	mut sa := new_scheduler(cs, unsafe { &ms }, &pt)
	sa.set_dry_run_accept_cap(0)

	owner_id := sa.submit_request(SubmitReq{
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
		BorrowedSlotLease{}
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
		BorrowedSlotLease{}
	}
	assert double_rejected

	// While borrowed, step_batch must NOT advance or mutate the borrowed owner job.
	outs_paused := sa.step_batch() or { panic(err) }
	assert outs_paused.len == 0
	assert sa.jobs[0].seq_len == orig_seq

	// Sabotage 3: restore against wrong job ID fails and preserves active lease.
	mut wrong_job := Job{ id: 77777 }
	mut wrong_restore_rejected := false
	_ = sa.side_lane.restore_slot(mut wrong_job) or {
		wrong_restore_rejected = true
		BorrowedSlotLease{}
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
		WaitingJob{ job_id: 1, submit_seq: 1, priority: .background, reserved_pages: 2 },
		WaitingJob{ job_id: 2, submit_seq: 2, priority: .normal, prefix_hash: u64(0x1111), reserved_pages: 2 },
		WaitingJob{ job_id: 3, submit_seq: 3, priority: .normal, prefix_hash: u64(0xAAAA), reserved_pages: 2 },
		WaitingJob{ job_id: 4, submit_seq: 4, priority: .interactive, reserved_pages: 2 },
		WaitingJob{ job_id: 5, submit_seq: 5, priority: .interactive, reserved_pages: 2 },
	]
	warm := {
		u64(0xAAAA): true
	}
	ordered := order_waiting_by_priority(waiting, warm)
	assert ordered.map(it.job_id) == [4, 5, 3, 2, 1]

	// 2. Admission respects priority under tight slot cap, and I5 still prevents background starvation.
	mut adm := new_admission_accounting()
	r0 := adm.admit(StepCtxMirror{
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
	pruned := prune_cancelled_waiting([10, 11, 12, 13], {
		11: true
		13: true
	})
	assert pruned == [10, 12]

	// 4. Prefix-affinity cold-LRU slot ranking: never evicts active/pinned; prefers prefix match, else coldest.
	slots := [
		SlotAffinityEntry{ slot_id: 0, prefix_hash: u64(0xBEEF), last_used_step: 5, active: true },
		SlotAffinityEntry{ slot_id: 1, prefix_hash: u64(0xCAFE), last_used_step: 2, pinned: true },
		SlotAffinityEntry{ slot_id: 2, prefix_hash: u64(0x1234), last_used_step: 10 },
		SlotAffinityEntry{ slot_id: 3, prefix_hash: u64(0x5678), last_used_step: 3 },
	]
	assert rank_eviction_slot(slots, u64(0x1234)) == 2 // warm prefix match wins
	assert rank_eviction_slot(slots, u64(0x9999)) == 3 // coldest unpinned inactive wins
	all_locked := [
		SlotAffinityEntry{ slot_id: 0, active: true },
		SlotAffinityEntry{ slot_id: 1, pinned: true },
	]
	assert rank_eviction_slot(all_locked, u64(0x1234)) == -1

	// 5. Live OwnerLoop inline non-draining control jobs (PrefillPrefix + Hibernate).
	mut cs := config.new_config_store(config.RuntimeConfig{ max_batch_size: 4 })
	mut pt := kv.new_page_table(64, 64, false, false)
	mut ms := draft.new_mmap_store('', 1024)
	mut sched := new_scheduler(cs, unsafe { &ms }, &pt)
	sched.set_dry_run_accept_cap(0)
	mut lp := new_owner_loop(&sched, .serial)
	lp.start()

	ch := lp.submit(SubmitReq{
		prompt_tokens:  [u32(1), 2, 3, 4]
		max_new_tokens: 16
		priority:       .interactive
	}) or { panic(err) }

	r_pf := lp.submit_control_job(ControlJob{
		kind:          .prefill_prefix
		prefix_tokens: [u32(90), 91, 92, 93]
		prefix_hash:   u64(0xABCD)
	}) or { panic('PrefillPrefix control job failed: ${err}') }
	assert r_pf.ok && r_pf.prefilled_toks == 4

	r_hib := lp.submit_control_job(ControlJob{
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
	c_idle := pf_auto(4096, 0, 128, 256, 64, 2048)
	c_dec1 := pf_auto(4096, 1, 128, 256, 64, 2048)
	c_dec4 := pf_auto(4096, 4, 128, 256, 64, 2048)
	assert c_idle == 2048
	assert c_dec1 <= c_idle
	assert c_dec4 <= c_dec1
	assert c_dec4 >= 64
	assert c_dec1 % 256 == 0
	// Tight free KV pages clamps chunk to half of free token capacity.
	c_tight := pf_auto(4096, 0, 4, 256, 64, 2048)
	assert c_tight == 512

	// 2. apply_kv_lease_bound: respects safety reserve & fair-share ceiling.
	assert apply_kv_lease_bound(100, 20, 100, 0, 10) == 70 // 100 - 20 - 10 = 70
	assert apply_kv_lease_bound(100, 20, 100, 3, 10) == 18 // ceil(70 / 4) = 18
	assert apply_kv_lease_bound(10, 95, 100, 1, 10) == 0 // below safety reserve -> 0

	// 3. estimate_hybrid_seat_budget: exact formula + zero-headroom edge case.
	est := estimate_hybrid_seat_budget(SeatBudgetInput{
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

	est_zero := estimate_hybrid_seat_budget(SeatBudgetInput{
		free_vram_bytes:           u64(1) * 1024 * 1024 * 1024
		kv_bytes_per_token:        u64(64) * 1024
		gdn_state_bytes_per_seat:  u64(64) * 1024 * 1024
		activation_overhead_bytes: u64(2) * 1024 * 1024 * 1024
		avg_context_tokens:        4096
	})
	assert est_zero.max_seats == 0

	// 4. Per-GPU-class DispatchGuard classification, clamping, and VRAM floor block.
	assert classify_gpu_class('12.0', 95.6, false) == .blackwell_sm120
	assert classify_gpu_class('8.9', 24.0, false) == .ada_sm89
	assert classify_gpu_class('8.6', 24.0, false) == .ampere_sm86
	assert classify_gpu_class('12.0', 32.0, true) == .uma_shared

	mut g_uma := new_dispatch_guard(.uma_shared)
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
	mut cov := substrate.KernelCoverageWatchdog{
		sm_count:   128
		per_kernel: map[string]substrate.KernelLaunchStat{}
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

	mut nvtx := substrate.new_nvtx_tracer(true)
	nvtx.push_range('prefill_attn')
	assert nvtx.active_depth == 1
	nvtx.pop_range()
	nvtx.pop_range() // underflow sabotage guard
	assert nvtx.active_depth == 0 && nvtx.underflows == 1
	nvtx.close()

	mut cs := config.new_config_store(config.RuntimeConfig{ max_batch_size: 4, page_size: 64, chunk_size: 64, max_seq_len: 512 })
	mut pt := kv.new_page_table(64, 64, false, false)
	mut ms := draft.new_mmap_store('', 1024)
	mut sa := new_scheduler(cs, unsafe { &ms }, &pt)
	sa.set_dry_run_accept_cap(0)
	_ = sa.submit_request(SubmitReq{ prompt_tokens: [u32(1), 2, 3, 4], max_new_tokens: 3 }) or { panic(err) }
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
	direct := substrate.simulate_direct_sample(p, u64(0x12345678), 20000)
	spec_ok := substrate.simulate_leviathan_sample(p, q, u64(0x87654321), 20000, false)
	v_ok := substrate.evaluate_spec_dist_gate(direct, spec_ok, 0.025, 3.5)
	assert v_ok.passed && v_ok.tvd < 0.025 && v_ok.jsd < 0.002 && v_ok.chi2_per_dof < 3.5

	spec_bad := substrate.simulate_leviathan_sample(p, q, u64(0x87654321), 20000, true)
	v_bad := substrate.evaluate_spec_dist_gate(direct, spec_bad, 0.025, 3.5)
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
	mut pt := kv.new_page_table(32, 16, false, false)
	mut ms := draft.new_mmap_store('', 1024)
	mut sa := new_scheduler(cs, unsafe { &ms }, &pt)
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
	_ = sa.submit_request(SubmitReq{ prompt_tokens: prompt, max_new_tokens: 4 }) or { panic(err) }
	for _ in 0 .. 20 {
		if sa.jobs.len == 0 {
			break
		}
		_ = sa.step_batch() or { panic(err) }
	}
	assert sa.jobs.len == 0 && snap_calls >= 2 && sa.gdn_milestones.count() <= 1

	// 3. Stalled-client backpressure proof on live OwnerLoop.
	mut cs2 := config.new_config_store(config.RuntimeConfig{ max_batch_size: 4, page_size: 64, chunk_size: 64, max_seq_len: 512 })
	mut pt2 := kv.new_page_table(128, 64, false, false)
	mut ms2 := draft.new_mmap_store('', 1024)
	mut sa2 := new_scheduler(cs2, unsafe { &ms2 }, &pt2)
	sa2.set_dry_run_accept_cap(0)
	mut lp := new_owner_loop(&sa2, .serial)
	lp.start()
	_ = lp.submit(SubmitReq{ prompt_tokens: [u32(1), 2, 3], max_new_tokens: 320 }) or { panic(err) }
	ch_ok := lp.submit(SubmitReq{ prompt_tokens: [u32(10), 20, 30], max_new_tokens: 12 }) or { panic(err) }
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

fn validate_default_hosts_clean(src string) bool {
	idx := src.index('const DEFAULT_HOSTS') or { return false }
	sub := src[idx..]
	end_idx := sub.index('];') or { return false }
	decl := sub[..end_idx + 2]
	if !decl.contains("'this engine', ''") && !decl.contains('"this engine", ""') {
		return false
	}
	if decl.contains('http://') || decl.contains('https://') || decl.contains('ws://') {
		return false
	}
	return true
}

fn test_d8_06_ecu_governor_psi_oomd_commit_and_affinity() {
	// 1. PowerClockGovernor states + thermal emergency clamp + hysteresis recovery.
	mut gov := new_power_clock_governor()
	idle := gov.evaluate(PowerClockTelemetry{ temp_c: 45.0, power_w: 35.0, tdp_w: 450.0, sm_util_pct: 2.0 })
	assert idle.state == .idle_boost_save && idle.target_sm_mhz == gov.idle_sm_mhz

	nom := gov.evaluate(PowerClockTelemetry{ temp_c: 62.0, power_w: 310.0, tdp_w: 450.0, sm_util_pct: 88.0, active_decodes: 2 })
	assert nom.state == .nominal && nom.target_sm_mhz == gov.max_sm_mhz

	pcap := gov.evaluate(PowerClockTelemetry{ temp_c: 76.0, power_w: 445.0, tdp_w: 450.0, sm_util_pct: 95.0, active_decodes: 4 })
	assert pcap.state == .power_capped && pcap.chunk_scale < 1.0

	emerg := gov.evaluate(PowerClockTelemetry{ temp_c: 55.0, power_w: 200.0, thermal_hw_slow: true, active_decodes: 1 })
	assert emerg.state == .emergency_clamp && emerg.target_sm_mhz == gov.min_sm_mhz && emerg.chunk_scale == f32(0.25)

	// Gradual hysteresis recovery: single nominal step must not jump > 150 MHz.
	recov := gov.evaluate(PowerClockTelemetry{ temp_c: 60.0, power_w: 250.0, tdp_w: 450.0, sm_util_pct: 80.0, active_decodes: 1 })
	assert recov.state == .nominal && recov.target_sm_mhz == gov.min_sm_mhz + 150

	// 2. Linux PSI parser + cgroup v2 + OomdPacer + CommitLimitGuard.
	psi_raw := 'some avg10=12.50 avg60=8.10 avg300=4.00 total=123456\nfull avg10=24.20 avg60=5.00 avg300=1.00 total=7890\n'
	psi := parse_psi_memory(psi_raw)
	assert psi.valid && psi.some_avg10 > 12.0 && psi.full_avg10 > 24.0 && psi.full_total == 7890

	// Adversarial: malformed PSI string must yield valid=false.
	bad_psi := parse_psi_memory('garbage line without psi fields')
	assert !bad_psi.valid

	cg := CgroupMemStats{
		current_bytes: parse_cgroup_mem_value('9500000000')
		max_bytes:     parse_cgroup_mem_value('10000000000')
		valid:         true
	}
	assert cg.utilization_ratio() > 0.94

	mut pacer := OomdPacer{}
	pv := pacer.evaluate(psi, cg, 40.0)
	assert pv.pause_admissions && pv.reason == 'psi_full_avg10'

	guard := CommitLimitGuard{ min_headroom_bytes: u64(2) * 1024 * 1024 * 1024, max_commit_ratio: 0.90 }
	cv_bad := guard.check(u64(30) * 1024 * 1024 * 1024, u64(32) * 1024 * 1024 * 1024, u64(1) * 1024 * 1024 * 1024)
	assert !cv_bad.allow_alloc && cv_bad.reason == 'commit_headroom_low'
	cv_ok := guard.check(u64(16) * 1024 * 1024 * 1024, u64(64) * 1024 * 1024 * 1024, u64(1) * 1024 * 1024 * 1024)
	assert cv_ok.allow_alloc && cv_ok.chunk_scale == f32(1.0)

	// 3. P-core / L3 CPU thread affinity planner (strict disjointness).
	cores := [
		CpuCoreInfo{ cpu_id: 0, physical_id: 0, l3_domain: 0, numa_node: 0, is_p_core: true, is_smt: false },
		CpuCoreInfo{ cpu_id: 1, physical_id: 0, l3_domain: 0, numa_node: 0, is_p_core: true, is_smt: true },
		CpuCoreInfo{ cpu_id: 2, physical_id: 1, l3_domain: 0, numa_node: 0, is_p_core: true, is_smt: false },
		CpuCoreInfo{ cpu_id: 3, physical_id: 2, l3_domain: 0, numa_node: 0, is_p_core: true, is_smt: false },
		CpuCoreInfo{ cpu_id: 8, physical_id: 8, l3_domain: 1, numa_node: 0, is_p_core: false, is_smt: false },
		CpuCoreInfo{ cpu_id: 9, physical_id: 9, l3_domain: 1, numa_node: 0, is_p_core: false, is_smt: false },
	]
	plan := plan_cpu_affinity(cores, 0, 1, 2, 2)
	assert plan.disjoint
	assert plan.owner_cpus == [0]
	assert plan.http_cpus == [2, 3]
	assert plan.background_cpus == [8, 9]
	assert format_cpu_list(plan.background_cpus) == '8,9'

	// 4. Live Scheduler wiring + sabotage proof (disabled vs enabled ECU supervisor).
	mut cs := config.new_config_store(config.RuntimeConfig{ max_batch_size: 8, page_size: 64, chunk_size: 256, max_seq_len: 1024 })
	mut pt := kv.new_page_table(64, 64, false, false)
	mut ms := draft.new_mmap_store('', 1024)
	mut s := new_scheduler(cs, unsafe { &ms }, &pt)
	// Sabotage arm: disabled ECU supervisor does not mutate ecu_chunk_scale.
	s.ecu_sup.enabled = false
	_ = s.apply_ecu_supervision(EcuInputSnapshot{
		gpu:            PowerClockTelemetry{ temp_c: 95.0, thermal_hw_slow: true }
		psi:            psi
		cgroup:         cg
		base_max_batch: 8
	})
	assert s.ecu_chunk_scale == f32(1.0)
	// Live arm: enabled ECU supervisor throttles Scheduler live state.
	s.ecu_sup.enabled = true
	ev := s.apply_ecu_supervision(EcuInputSnapshot{
		gpu:            PowerClockTelemetry{ temp_c: 95.0, thermal_hw_slow: true }
		psi:            psi
		cgroup:         cg
		base_max_batch: 8
	})
	assert ev.pressure == .red && ev.pause_admissions
	assert s.ecu_chunk_scale == f32(0.25) && s.ecu_max_batch == 1
}

fn test_d8_07_physics_cost_model_and_cp_placement_solver() {
	hw := HardwarePhysics{
		gpu_count:       1
		vram_per_gpu_mb: 32768
		fp16_tflops:     104.8
		fp4_tflops:      419.0
		hbm_bw_gbps:     1792.0
		pcie_bw_gbps:    64.0
	}
	model := ModelPhysics{
		num_layers:             64
		weight_mb_per_layer:    280.0
		active_mb_per_layer:    64.0
		flops_per_token_layer:  1.2e8
		kv_bytes_per_tok_layer: 1024
		scratch_mb:             1536.0
	}
	cm := new_physics_cost_model(hw, model)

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
	mut pt := kv.new_page_table(128, 64, false, false)
	mut ms := draft.new_mmap_store('', 1024)
	mut s := new_scheduler(cs, unsafe { &ms }, &pt)
	s.placement_solver = new_placement_solver(true, hw, model)
	sol := s.solve_placement_budget(SolverConstraints{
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
	unsat_itl := s.placement_solver.solve(SolverConstraints{
		max_batch_upper: 4
		target_itl_ms:   0.01
	})
	assert !unsat_itl.feasible && unsat_itl.infeasible_reason == 'target_itl_ms_infeasible'

	// (b) Reserve + scratch exceeding VRAM must return infeasible.
	unsat_mem := s.placement_solver.solve(SolverConstraints{
		vram_reserve_mb: 32000.0
	})
	assert !unsat_mem.feasible && unsat_mem.infeasible_reason == 'vram_reserve_and_scratch_exceed_total'
}

fn test_d9_01_tp_collectives_link_probe_and_admin_ui() {
	probes_nvlink := [
		LinkProbe{ src_gpu: 0, dst_gpu: 1, bw_gbps: 150.0, lat_us: 2.5, p2p_ok: true, is_nvlink: true },
	]
	p_nccl := plan_tp_topology([0, 1], probes_nvlink, 248320, 16384, false)
	assert p_nccl.valid && p_nccl.backend == .nccl_nonblocking && p_nccl.lm_head_vocab_shard == 124160

	p_zero := plan_tp_topology([0, 1], probes_nvlink, 248320, 16384, true)
	assert p_zero.valid && p_zero.backend == .cuda_p2p_zero_nccl

	// Broken P2P link must fall back to host_staged.
	probes_broken := [
		LinkProbe{ src_gpu: 0, dst_gpu: 1, bw_gbps: 16.0, lat_us: 22.0, p2p_ok: false, is_nvlink: false },
	]
	p_host := plan_tp_topology([0, 1], probes_broken, 248320, 16384, true)
	assert p_host.valid && p_host.backend == .host_staged && p_host.allreduce_us > p_nccl.allreduce_us

	// Adversarial: duplicate GPU ID & empty GPU list rejected.
	assert !plan_tp_topology([]int{}, probes_nvlink, 248320, 16384, true).valid
	assert !plan_tp_topology([0, 0], probes_nvlink, 248320, 16384, true).valid

	// Admin UI DOM/JS hook proof.
	html := os.read_file('web/admin.html') or { panic(err) }
	js := os.read_file('web/admin.js') or { panic(err) }
	assert html.contains('id="d9_tp_panel"') && html.contains('id="d9_tp_backend"') && html.contains('id="d9_tp_probe_btn"')
	assert js.contains('renderD9TpPlan') && js.contains('cuda_p2p_zero_nccl') && js.contains('nccl_nonblocking')
}

fn test_d9_02_pp_sharding_tcp_stage_sync_and_admin_ui() {
	// 16-GPU sharding with exact contiguous layer coverage [0..64).
	mut devs16 := []int{cap: 16}
	for i in 0 .. 16 {
		devs16 << i
	}
	plan16 := plan_pp_shards(devs16, []f64{}, 64)
	assert plan16.valid && plan16.shards.len == 16
	assert plan16.shards[0].layer_lo == 0 && plan16.shards[15].layer_hi == 64
	for i in 1 .. 16 {
		assert plan16.shards[i].layer_lo == plan16.shards[i - 1].layer_hi
	}

	// Adversarial: 17 GPUs must fail.
	mut devs17 := devs16.clone()
	devs17 << 16
	assert !plan_pp_shards(devs17, []f64{}, 64).valid

	// 2-node authenticated TCP --stage LO:HI dual-stage cache sync.
	mut link := TcpStageLink{ lo_layer: 0, hi_layer: 32, stage_epoch: 7, hmac_secret: 'stage-secret-key' }
	mac1 := link.sign_stage_frame(10, 'abc123')
	assert link.verify_and_sync_peer(10, 'abc123', mac1)
	assert link.authenticated && link.cache_seq_ver == 10
	// Sabotage: tampered MAC rejected; regressive seq_ver rejected.
	assert !link.verify_and_sync_peer(11, 'abc123', 'deadbeef')
	mac_old := link.sign_stage_frame(9, 'abc123')
	assert !link.verify_and_sync_peer(9, 'abc123', mac_old)

	// Admin UI DOM/JS hook proof.
	html := os.read_file('web/admin.html') or { panic(err) }
	js := os.read_file('web/admin.js') or { panic(err) }
	assert html.contains('id="d9_pp_panel"') && html.contains('id="d9_pp_devices"') && html.contains('id="d9_pp_stage_range"')
	assert js.contains('renderD9PpPlan') && js.contains('dual_stage_cache_sync')
}

fn test_d9_03_uniep_q8_dispatch_xolp2p_p2pdma_and_admin_ui() {
	counts := [10, 10, 10, 10, 10, 10, 10, 10]
	ep := plan_uniep_q8_dispatch(2, 8, counts, 4096)
	assert ep.valid && ep.experts_per_gpu == [4, 4]
	assert ep.q8_dispatch_bytes < ep.fp16_bytes
	assert ep.imbalance_ratio >= 0.99 && ep.imbalance_ratio <= 1.01

	// xolp2p NVMe->VRAM direct P2PDMA vs fallback arms.
	ok_cfg := NvmeP2pDmaConfig{
		xolp2p_present:   true
		bar1_free_bytes:  u64(256) * 1024 * 1024
		iommu_blocks_p2p: false
		alignment_bytes:  4096
		nvme_bw_gbps:     12.0
	}
	v_ok := evaluate_nvme_p2pdma(ok_cfg, 8192, u64(16) * 1024 * 1024)
	assert v_ok.use_direct_p2pdma && v_ok.path == 'xolp2p_direct'

	// Adversarial/sabotage arms: missing driver, IOMMU block, unaligned offset, BAR1 overflow.
	v_nodrv := evaluate_nvme_p2pdma(NvmeP2pDmaConfig{ ...ok_cfg, xolp2p_present: false }, 8192, 4096)
	assert !v_nodrv.use_direct_p2pdma && v_nodrv.reason == 'xolp2p_driver_absent'
	v_iommu := evaluate_nvme_p2pdma(NvmeP2pDmaConfig{ ...ok_cfg, iommu_blocks_p2p: true }, 8192, 4096)
	assert !v_iommu.use_direct_p2pdma && v_iommu.reason == 'iommu_acs_blocks_p2p'
	v_unalign := evaluate_nvme_p2pdma(ok_cfg, 123, 4096)
	assert !v_unalign.use_direct_p2pdma && v_unalign.reason == 'unaligned_bar1_offset_or_size'
	v_bar1 := evaluate_nvme_p2pdma(ok_cfg, 4096, u64(512) * 1024 * 1024)
	assert !v_bar1.use_direct_p2pdma && v_bar1.reason == 'bar1_aperture_exhausted'

	// Admin UI DOM/JS hook proof.
	html := os.read_file('web/admin.html') or { panic(err) }
	js := os.read_file('web/admin.js') or { panic(err) }
	assert html.contains('id="d9_ep_panel"') && html.contains('id="d9_ep_p2pdma"')
	assert js.contains('renderD9EpPlan') && js.contains('xolp2p_direct')
}

fn test_d9_04_dp_replicas_prefix_affinity_failover_and_admin_ui() {
	mut re := new_replica_engine([0, 1], 4)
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
	html := os.read_file('web/admin.html') or { panic(err) }
	js := os.read_file('web/admin.js') or { panic(err) }
	assert html.contains('id="d9_dp_panel"') && html.contains('id="d9_dp_failover_btn"')
	assert js.contains('renderD9DpRoute') && js.contains('/dev/shm/esv_expert_arena')
}

fn test_d9_05_1p1d_disaggregation_rdma_hmac_and_admin_ui() {
	be_shm := evaluate_1p1d_break_even(8192, 65536, .shm_split_engine, 6.5)
	be_rdma := evaluate_1p1d_break_even(8192, 65536, .rdma_rocev2_qwen4, 6.5)
	be_tcp := evaluate_1p1d_break_even(8192, 65536, .tcp_fallback, 6.5)
	assert be_shm.should_disaggregate && be_rdma.should_disaggregate
	assert be_shm.kv_transfer_ms < be_rdma.kv_transfer_ms && be_rdma.kv_transfer_ms < be_tcp.kv_transfer_ms
	assert !be_tcp.should_disaggregate // TCP transfer slower than interference savings

	// HMAC local cluster control plane: valid, replay-rejected, skew-rejected, tampered-rejected.
	mut auth := ClusterControlAuth{ secret: 'cluster-hmac-secret', max_skew_sec: 30 }
	mac := auth.sign_command('kv_handoff:slot0', 'nonce-1', 1000)
	assert auth.verify_command('kv_handoff:slot0', 'nonce-1', 1000, 1005, mac)
	assert !auth.verify_command('kv_handoff:slot0', 'nonce-1', 1000, 1006, mac) // replay blocked
	mac_skew := auth.sign_command('kv_handoff:slot0', 'nonce-2', 1000)
	assert !auth.verify_command('kv_handoff:slot0', 'nonce-2', 1000, 1099, mac_skew) // skew blocked
	assert !auth.verify_command('kv_handoff:slot0', 'nonce-3', 1000, 1005, '0000') // tampered blocked

	// Admin UI DOM/JS hook proof.
	html := os.read_file('web/admin.html') or { panic(err) }
	js := os.read_file('web/admin.js') or { panic(err) }
	assert html.contains('id="d9_1p1d_panel"') && html.contains('id="d9_1p1d_transport"')
	assert js.contains('renderD91p1d') && js.contains('rdma_rocev2_qwen4')
}

fn test_d9_06_residency_hot_swap_vram_conductor_and_default_hosts_hygiene() {
	// 1. ModelAssessor verdicts.
	fit_vram := assess_model_fit(20000, 2048, 1536, 32768, 1024, 65536)
	assert fit_vram.verdict == .fits_full_vram && fit_vram.headroom_mb > 0
	fit_off := assess_model_fit(36000, 2048, 1536, 32768, 1024, 65536)
	assert fit_off.verdict == .fits_with_offload && fit_off.offload_mb > 0
	fit_oom := assess_model_fit(120000, 2048, 1536, 32768, 1024, 16384)
	assert fit_oom.verdict == .oom_rejected

	// 2. ResidencyController: hot swap, non-draining live VRAM resize, idle eviction, Conductor roles.
	mut rc := new_residency_controller(32768, 1024)
	rc.register_model(ResidentModelSlot{ model_id: 'model-a', worker_pid: 101, role: .laya, vram_mb: 14000, last_used_sec: 100, active_reqs: 1, loaded: true })
	rc.register_model(ResidentModelSlot{ model_id: 'model-b', worker_pid: 102, role: .narrator, vram_mb: 8000, last_used_sec: 100, active_reqs: 0, loaded: true })
	rc.register_model(ResidentModelSlot{ model_id: 'model-shadow', worker_pid: 103, role: .shadow, vram_mb: 4000, last_used_sec: 900, active_reqs: 0, loaded: true })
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
	ts_src := os.read_file('tools/admin-ui/admin.ts') or { panic(err) }
	html := os.read_file('web/admin.html') or { panic(err) }
	js := os.read_file('web/admin.js') or { panic(err) }
	assets := os.read_file('src/server/admin_assets.v') or { panic(err) }
	assert html.contains('id="tab-cluster"') && html.contains('id="d9_residency_panel"') && html.contains('id="d9_res_vram_btn"')
	assert js.contains('renderD9Residency') && js.contains('/v1/vram') && js.contains('wireClusterControlPlane')
	assert assets.contains(base64.encode_str(html)) && assets.contains(base64.encode_str(js))
	assert validate_default_hosts_clean(ts_src)
	assert validate_default_hosts_clean(js)
	// Sabotage proof: validator MUST reject a hardcoded URL in DEFAULT_HOSTS.
	sabotaged := "const DEFAULT_HOSTS = [['this engine', ''], ['bad', 'http://example.invalid:8888']];"
	assert !validate_default_hosts_clean(sabotaged)
}

fn test_stop_clipper_flush_complete_utf8_on_length() {
	// 4-byte emoji U+1F600 = F0 9F 98 80; feed ASCII + first 2 bytes of emoji, then length-finish.
	mut c := new_stop_clipper(['END'])
	partial := [u8(`h`), `i`, 0xF0, 0x9F].bytestr()
	emitted := c.feed(partial)
	assert emitted == 'hi'
	assert c.flush_complete_utf8() == ''

	// StreamDecoder.on_step drops incomplete UTF-8 tail when finish_reason == "length".
	mut dec := new_stream_decoder(1, []string{})
	fr := dec.on_step(StepOutput{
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
	b_dis := compute_request_context_budget(RequestBudgetInput{ prompt_tokens: 100, reasoning_effort: 'disabled' })
	assert b_dis.effective_max_output == 2048
	b_min := compute_request_context_budget(RequestBudgetInput{ prompt_tokens: 100, reasoning_effort: 'minimal' })
	assert b_min.effective_max_output == 512
	b_high := compute_request_context_budget(RequestBudgetInput{ prompt_tokens: 100, reasoning_effort: 'high' })
	assert b_high.effective_max_output == 8192
	b_max := compute_request_context_budget(RequestBudgetInput{ prompt_tokens: 100, reasoning_effort: 'max' })
	assert b_max.effective_max_output == 32768
}
