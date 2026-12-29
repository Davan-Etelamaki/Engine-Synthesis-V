// Adversarial scheduler tests: KV exhaustion, mid-prefill/decode cancel,
// pinned radix eviction, branching/bridge streams, three-tier prefix offload.
module integration

import config
import draft.store
import kv.core as kv_core
import os
import scheduler.core
import scheduler.infra
import scheduler.policy
import storage
import sync.stdatomic
import time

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
	calls     int
	saw_draft bool
	step_n    int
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

fn adv_run_lane(lane int, prompt []u32, max_new int, reserved_pages int, loop &core.OwnerLoop, out chan AdvLaneResult) {
	ack := loop.submit_ack(core.SubmitReq{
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
fn run_kv_pool_exhaustion_mode(mode core.SchedMode) int {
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
	mut pt := kv_core.new_page_table(pool_pages, page_size, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut sa := core.new_scheduler(cs, unsafe { &st }, &pt)
	sa.set_forward_fn(helper_sched_default_forward)
	sa.set_dry_run_accept_cap(0)
	initial_gdn_slots := sa.gdn_mgr.free_ids.len

	mut o := core.new_owner_loop(&sa, mode)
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
	return ok_count
}

fn test_adversarial_kv_pool_exhaustion_20_concurrent_requests() {
	assert run_kv_pool_exhaustion_mode(.serial) == 20
	assert run_kv_pool_exhaustion_mode(.continuous) == 20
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
		mut pt := kv_core.new_page_table(pool_pages, page_size, false, false)
		mut st := store.new_mmap_store('', 1024)
		mut sa := core.new_scheduler(cs, unsafe { &st }, &pt)
		sa.set_forward_fn(helper_sched_default_forward)
		initial_slots := sa.gdn_mgr.free_ids.len

		jid := sa.submit_request(core.SubmitReq{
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
		mut pt := kv_core.new_page_table(pool_pages, page_size, false, false)
		mut st := store.new_mmap_store('', 1024)
		mut sa := core.new_scheduler(cs, unsafe { &st }, &pt)
		sa.set_forward_fn(helper_sched_default_forward)
		initial_slots := sa.gdn_mgr.free_ids.len
		mut o := core.new_owner_loop(&sa, .serial)
		o.start()
		wf := &AdvWatchdogFlag{}
		go adv_watchdog(10000, 'mid-prefill owner cancel', wf)

		ack := o.submit_ack(core.SubmitReq{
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
		mut pt := kv_core.new_page_table(pool_pages, page_size, false, false)
		mut st := store.new_mmap_store('', 1024)
		mut sa := core.new_scheduler(cs, unsafe { &st }, &pt)
		sa.set_forward_fn(helper_sched_default_forward)
		sa.set_dry_run_accept_cap(0)
		initial_slots := sa.gdn_mgr.free_ids.len
		mut o := core.new_owner_loop(&sa, .serial)
		o.start()
		wf := &AdvWatchdogFlag{}
		go adv_watchdog(10000, 'mid-decode owner cancel', wf)

		ack := o.submit_ack(core.SubmitReq{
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
		mut pt := kv_core.new_page_table(pool_pages, page_size, false, false)
		mut st := store.new_mmap_store('', 1024)
		mut sa := core.new_scheduler(cs, unsafe { &st }, &pt)
		sa.set_forward_fn(helper_sched_default_forward)
		initial_slots := sa.gdn_mgr.free_ids.len
		mut o := core.new_owner_loop(&sa, .serial)

		// Wire forward_fn that emits MTP tokens on decode step 1 so step 2 runs
		// speculative KV append + verify; on step 2, fire o.cancel(job_id) right
		// INSIDE speculative verify!
		mut vprobe := &VerifyProbe{}
		sa.set_forward_fn(fn [mut vprobe, mut o] (inp core.ForwardVerifyInput) !core.ForwardVerifyOutput {
			if inp.is_prefill {
				return core.ForwardVerifyOutput{
					next_token: u32(500)
					mtp_tokens: [u32(501), u32(502), u32(503), u32(504)]
				}
			}
			vprobe.calls++
			if inp.draft_tokens.len > 0 {
				vprobe.saw_draft = true
				o.cancel(inp.job_id)
			}
			return core.ForwardVerifyOutput{
				accepted_count: if inp.draft_tokens.len >= 2 { 2 } else { 0 }
				next_token:     u32(500 + vprobe.calls)
				mtp_tokens:     [u32(601), u32(602), u32(603), u32(604)]
			}
		})

		o.start()
		wf := &AdvWatchdogFlag{}
		go adv_watchdog(10000, 'mid-speculative-verify cancel', wf)

		ack := o.submit_ack(core.SubmitReq{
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
		mut pt := kv_core.new_page_table(pool_pages, page_size, false, false)
		mut st := store.new_mmap_store('', 1024)
		mut sa := core.new_scheduler(cs, unsafe { &st }, &pt)
		sa.set_forward_fn(helper_sched_default_forward)
		initial_slots := sa.gdn_mgr.free_ids.len

		mut vprobe2d := &VerifyProbe{}
		sa.set_forward_fn(fn [mut vprobe2d] (inp core.ForwardVerifyInput) !core.ForwardVerifyOutput {
			if inp.is_prefill {
				return core.ForwardVerifyOutput{
					next_token: u32(700)
					mtp_tokens: [u32(701), u32(702), u32(703), u32(704)]
				}
			}
			vprobe2d.step_n++
			if vprobe2d.step_n == 1 {
				return core.ForwardVerifyOutput{
					accepted_count: 0
					next_token:     u32(710)
					mtp_tokens:     [u32(711), u32(712), u32(713), u32(714)]
				}
			}
			assert inp.draft_tokens.len > 0
			return error('injected mid-speculative-verify fault')
		})

		_ := sa.submit_request(core.SubmitReq{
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
	mut pt := kv_core.new_page_table(pool_pages, page_size, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut sa := core.new_scheduler(cs, unsafe { &st }, &pt)
	sa.set_forward_fn(helper_sched_default_forward)
	sa.set_dry_run_accept_cap(0)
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
	initial_slots := sa.gdn_mgr.free_ids.len

	// Shared 48-token prefix (3 full KV pages).
	shared_prefix := make_distinct_prompt(77, 48)

	// Step 1: Job 0 populates the radix prefix cache with the 3 shared pages.
	mut prompt0 := shared_prefix.clone()
	prompt0 << [u32(9001), u32(9002), u32(9003), u32(9004)]
	_ := sa.submit_request(core.SubmitReq{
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
	job_a := sa.submit_request(core.SubmitReq{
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
		_ := sa.submit_request(core.SubmitReq{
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
		b_n := policy.compute_request_context_budget(policy.RequestBudgetInput{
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

		b_bo := policy.compute_request_context_budget(policy.RequestBudgetInput{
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
		ctx_nil := core.StepCtx{
			step_index:   0
			sched_mode:   .continuous
			max_batch:    2
			page_budget:  0
			waiting_fifo: [10, 20, 30]
			running_set:  []int{}
		}
		assert core.my_admission(&ctx_nil) == [10, 20]

		// Wired adm + sched: respects page_budget, triggers forced_sink on I5 expiry,
		// and retire() clears starvation age for job-id reuse.
		mut cs := config.new_config_store(config.RuntimeConfig{
			max_batch_size:   2
			page_size:        16
			mtp_draft_tokens: 4
			hybrid_tokens:    6
		})
		mut pt := kv_core.new_page_table(16, 16, false, false)
		mut st := store.new_mmap_store('', 1024)
		mut sa := core.new_scheduler(cs, unsafe { &st }, &pt)
		sa.set_forward_fn(helper_sched_default_forward)
		mut adm := infra.new_admission_accounting()

		// Verify draft_width_ceiling picks max(mtp_draft_tokens, hybrid_tokens) = 6
		// both with has_cfg=false (cfg_store fallback) and has_cfg=true.
		ctx_nocfg := core.StepCtx{ has_cfg: false }
		assert core.draft_width_ceiling(&ctx_nocfg, &sa) == 6
		ctx_cfg := core.StepCtx{
			has_cfg: true
			cfg:     config.RuntimeConfig{ mtp_draft_tokens: 8, hybrid_tokens: 3 }
		}
		assert core.draft_width_ceiling(&ctx_cfg, &sa) == 8

		// Create an OwnerLoop to populate lp.pending for bridge projection.
		mut o := core.new_owner_loop(&sa, .continuous)
		o.pending[101] = core.SubmitReq{
			prompt_tokens:  make_distinct_prompt(1, 32)
			max_new_tokens: 32
			reserved_pages: 10
		}
		o.pending[102] = core.SubmitReq{
			prompt_tokens:  make_distinct_prompt(2, 16)
			max_new_tokens: 8
			reserved_pages: 3
		}

		// Step 0, budget=4: job 101 needs 10 (waits), job 102 needs 3 (backfills!).
		mut forced_cap := &ForcedCapture{}
		ctx0 := core.StepCtx{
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
			forced_sink:  fn [mut forced_cap] (forced []int, _ &core.StepCtx) {
				forced_cap.ids << forced
			}
		}
		admitted0 := core.my_admission(&ctx0)
		assert admitted0 == [102]
		assert forced_cap.ids.len == 0

		// At step_index == W = 2*max_batch = 4, job 101 must force-admit & invoke forced_sink.
		ctx4 := core.StepCtx{
			...ctx0
			step_index:   4
			waiting_fifo: [101]
		}
		admitted4 := core.my_admission(&ctx4)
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
		mut pt := kv_core.new_page_table(pool_pages, page_size, false, false)
		mut st := store.new_mmap_store('', 1024)
		mut sa := core.new_scheduler(cs, unsafe { &st }, &pt)
		sa.set_forward_fn(helper_sched_default_forward)
		sa.set_dry_run_accept_cap(0)
		mut o := core.new_owner_loop(&sa, .serial)
		o.start()
		wf := &AdvWatchdogFlag{}
		go adv_watchdog(10000, 'oversize prompt & reserved_pages=0', wf)

		// Oversize prompt: 9 pages (144 tokens) > 8-page pool -> immediate rejection!
		mut rejected := false
		_ = o.submit_ack(core.SubmitReq{
			prompt_tokens:  make_distinct_prompt(30, 144)
			max_new_tokens: 4
		}) or {
			rejected = true
			core.OwnerSubmitAck{}
		}
		assert rejected, 'oversize prompt exceeding total KV pool must be rejected immediately'

		// Also verify submit_ack rejects immediately.
		mut rejected_ack := false
		_ = o.submit_ack(core.SubmitReq{
			prompt_tokens:  make_distinct_prompt(31, 200)
			max_new_tokens: 4
		}) or {
			rejected_ack = true
			core.OwnerSubmitAck{}
		}
		assert rejected_ack, 'submit_ack must reject oversize prompt immediately'

		// Adversarial: prompt fits (2 pages = 32 tokens), reserved_pages=0 (omitted),
		// max_new_tokens=200 (so worst_case_pages(32, 200, 0, 16) = 16 > pool_pages=8)!
		// In serial mode this must NOT deadlock — it must admit and stop cleanly at pool capacity.
		ack_big := o.submit_ack(core.SubmitReq{
			prompt_tokens:  make_distinct_prompt(32, 32)
			max_new_tokens: 200
			reserved_pages: 0
		}) or { panic('valid prompt with large max_new_tokens was unexpectedly rejected: ${err}') }
		ch_big := ack_big.ch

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
		ack_ok := o.submit_ack(core.SubmitReq{
			prompt_tokens:  make_distinct_prompt(33, 16)
			max_new_tokens: 4
		}) or { panic('post-oversize normal submit failed: ${err}') }
		ch_ok := ack_ok.ch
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
		mut clip := core.new_stop_clipper(['END_TURN', 'STOP'])
		assert clip.feed('hello EN') == 'hello '
		assert clip.feed('D_TU') == ''
		assert clip.feed('R') == ''
		assert clip.feed('N trailing') == ''
		assert clip.stop_hit
		assert clip.matched_stop == 'END_TURN'
		// Terminal idempotence: subsequent feeds emit nothing.
		assert clip.feed('more text') == ''

		// False alarm prefix holdback must be flushed cleanly at end of stream.
		mut clip2 := core.new_stop_clipper(['STOP'])
		assert clip2.feed('almost STO') == 'almost '
		assert !clip2.stop_hit
		assert clip2.flush() == 'STO'
		assert clip2.flush() == ''

		// Earliest match across overlapping stop strings.
		mut clip3 := core.new_stop_clipper(['BC', 'AB'])
		assert clip3.feed('xxABCyy') == 'xx'
		assert clip3.stop_hit
		assert clip3.matched_stop == 'AB'

		// Multi-byte UTF-8 (4-byte emoji U+1F600 = F0 9F 98 80) split across steps.
		mut clip_utf := core.new_stop_clipper(['<end>'])
		e_bytes := [u8(0xF0), 0x9F, 0x98, 0x80]
		p1 := 'hi ' + e_bytes[0..2].bytestr()
		p2 := e_bytes[2..4].bytestr() + ' ok'
		out1 := clip_utf.feed(p1)
		assert out1 == 'hi '
		out2 := clip_utf.feed(p2)
		assert out2 == e_bytes.bytestr() + ' ok'

		// StreamDecoder: stop_hit overrides finish_reason='length' -> 'stop', and sse_frame formats cleanly.
		mut dec := core.new_stream_decoder(42, ['<|end|>'])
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
		f1 := dec.on_step(core.StepOutput{ job_id: 42, step_index: 7, new_tokens: [u32(1)] }, detok)
		assert f1.step_index == 7
		assert f1.content == 'alpha '
		assert !f1.finished
		f2 := dec.on_step(core.StepOutput{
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
		mut pt := kv_core.new_page_table(pool_pages, page_size, false, false)
		mut st := store.new_mmap_store('', 1024)
		mut sa := core.new_scheduler(cs, unsafe { &st }, &pt)
		sa.set_forward_fn(helper_sched_default_forward)
		sa.set_dry_run_accept_cap(0)
		initial_slots := sa.gdn_mgr.free_ids.len
		mut o := core.new_owner_loop(&sa, .continuous)
		o.start()
		wf := &AdvWatchdogFlag{}
		go adv_watchdog(10000, 'stalled consumer backpressure', wf)

		// Submit a stalled consumer job (300 tokens > channel cap 256) and NEVER read from ch_stalled.
		ack_stalled := o.submit_ack(core.SubmitReq{
			prompt_tokens:  make_distinct_prompt(40, 16)
			max_new_tokens: 300
			reserved_pages: 4
		}) or { panic('stalled submit failed: ${err}') }
		ch_stalled := ack_stalled.ch

		// Concurrently submit a healthy job that drains normally — owner loop must NOT wedge!
		ack_healthy := o.submit_ack(core.SubmitReq{
			prompt_tokens:  make_distinct_prompt(41, 16)
			max_new_tokens: 10
			reserved_pages: 2
		}) or { panic('healthy submit failed: ${err}') }
		ch_healthy := ack_healthy.ch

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
	mut pt := kv_core.new_page_table(pool_pages, page_size, false, false)
	pt.attach_disk_tier(&disk)
	pt.max_ram_bytes = u64(page_bytes) // 1 page RAM budget -> 2nd offloaded page spills to DiskTier

	mut st := store.new_mmap_store('', 1024)
	mut sa := core.new_scheduler(cs, unsafe { &st }, &pt)
	sa.set_forward_fn(helper_sched_default_forward)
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
				unsafe { vmemcpy(gdn_dst, expected_gdn.data, expected_gdn.len) }
			}
			if ple_dst != unsafe { nil } {
				unsafe { vmemcpy(ple_dst, expected_ple.data, expected_ple.len) }
			}
			return expected_hist.clone(), expected_photon
		},
		fn [mut mock, gdn_sz, ple_sz] (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) ! {
			_ = slot
			mock.restore_calls++
			mut gb := []u8{len: int(gdn_sz)}
			if gdn_src != unsafe { nil } {
				unsafe { vmemcpy(gb.data, gdn_src, int(gdn_sz)) }
			}
			mut pb := []u8{len: int(ple_sz)}
			if ple_src != unsafe { nil } {
				unsafe { vmemcpy(pb.data, ple_src, int(ple_sz)) }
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

	_ := sa.submit_request(core.SubmitReq{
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
	_ := sa.submit_request(core.SubmitReq{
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

	jid_a2 := sa.submit_request(core.SubmitReq{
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

	// Second reuse of Prompt A (reuse_hits == 2): queued for deferred idle/shutdown persistence (zero sync NVMe writes).
	mut prompt_a3 := prefix_a.clone()
	prompt_a3 << [u32(9101), u32(9102), u32(9103), u32(9104)]
	_ := sa.submit_request(core.SubmitReq{
		prompt_tokens:  prompt_a3
		max_new_tokens: 2
	}) or { panic('Prompt A3 submit failed: ${err}') }
	assert sa.radix_prefix_hits >= 2
	assert sa.pending_disk_persists.len == 1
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
	mut pt2 := kv_core.new_page_table(pool_pages, page_size, false, false)
	pt2.attach_disk_tier(&disk2)
	pt2.max_ram_bytes = u64(page_bytes)

	mut st2 := store.new_mmap_store('', 1024)
	mut sa2 := core.new_scheduler(cs, unsafe { &st2 }, &pt2)
	sa2.set_forward_fn(helper_sched_default_forward)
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
				unsafe { vmemcpy(gdn_dst, expected_gdn.data, expected_gdn.len) }
			}
			if ple_dst != unsafe { nil } {
				unsafe { vmemcpy(ple_dst, expected_ple.data, expected_ple.len) }
			}
			return expected_hist.clone(), expected_photon
		},
		fn [mut mock2, gdn_sz, ple_sz] (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) ! {
			_ = slot
			mock2.restore_calls++
			mut gb := []u8{len: int(gdn_sz)}
			if gdn_src != unsafe { nil } {
				unsafe { vmemcpy(gb.data, gdn_src, int(gdn_sz)) }
			}
			mut pb := []u8{len: int(ple_sz)}
			if ple_src != unsafe { nil } {
				unsafe { vmemcpy(pb.data, ple_src, int(ple_sz)) }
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
	jid_warm := sa2.submit_request(core.SubmitReq{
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
