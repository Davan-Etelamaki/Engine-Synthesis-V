module integration


// ---------------------------------------------------------------------------
// sched_torture_ta_test.v — R-3 torture gate T-A′ (contract §8 concurrency
// arm, QA protocol v2 tiers 8→16→32→64). Lane: Junior Engineer D,
// task:e7ab00bb-aa1a-4550-a282-f6813a89b404 / thread:33c0ae29.
//
// Grades the owner-loop spine (src/scheduler/owner_loop.v) at ENGINE level,
// pure CPU (dry-run accept-cap 0, in-memory store) — no GPU, no sockets:
//   1. TIERS 8/16/32/64 concurrent lanes vs max_batch=6: every lane submits
//      through the inbox, queues behind the FIFO (§2 deferred admit — the
//      saturated transport-layer reject is the concurrent-drop class R-3
//      kills), drains its out-channel to close, and its emitted stream must
//      be IDENTICAL to the serial-mode reference arm (greedy, deterministic
//      dry-run). step_index monotone per lane; zero error frames.
//   2. CANCEL STORM: interleaved mid-stream cancels (drain-to-close per
//      seam ruling (b)) + bogus-id cancels; survivors keep parity, loop
//      stays responsive afterwards (probe job).
//   3. SHUTDOWN UNDER LOAD: stop() with live lanes — every open out-channel
//      must close (owner-side sweep), no handler wedges.
//   4. §2 debt ledger: preemption_debt() == 0 under ample budgets; loop
//      responsive after each tier.
// NO IDLE WAITS (workspace rule) and NO select: this V build (e59da74)
// misflags any `timeout:` branch, and select with a busy `else` neither
// blocks on pending values nor reliably wakes for them (empirical: queued
// reports starved while the poll branch ran; blocking recv takes both —
// verified on sm89-host). Fairness pattern here: BLOCKING `<-ch or {}` for every
// real edge, plus per-phase WATCHDOG goroutines (shared done-flag poll +
// ticks() budget in ms) that abort the run on stall — never trust an
// absence-of-reports as absence-of-hangs.
//
// Run: sm89-host-side from the repo root (imports need the src/ module graph,
// same rule as src/truth/truth_conformance_test.v): `$HOME/.local/opt/v/v -prod test
// src/integration/sched_torture_ta_test.v`. Green = test passes. Failure panics carry
// the class: rc2 tier-arm · rc3 storm · rc4 shutdown · rc5 wedge/watchdog ·
// rc6 reference-arm · rc7 early close.
// ---------------------------------------------------------------------------

import config
import draft.store
import kv.core as kv_core
import scheduler.core as sched_core
import scheduler.infra
import scheduler.policy
import time

fn sta_helper_sched_default_forward(inp sched_core.ForwardVerifyInput) !sched_core.ForwardVerifyOutput {
	if inp.is_prefill {
		return sched_core.ForwardVerifyOutput{}
	}
	return sched_core.ForwardVerifyOutput{
		accepted_count: 0
		next_token:     u32(7)
		finished:       false
	}
}

const ta_tiers = [8, 16, 32, 64]
const ta_max_batch = 6
const ta_new_tokens = 12
const ta_prompt = [u32(11), u32(22), u32(33), u32(44), u32(55)]
const ta_storm = 32
const ta_live = 16

struct TaReport {
mut:
	lane         int
	ok           bool
	frames       int
	closed_clean bool // owner-side close observed (I3)
	hung         bool // unused now: stall detection is the watchdog's job
	err_frames   int
	note         string
}

fn ta_fail(rc int, msg string) {
	panic('T-A′ FAIL rc${rc}: ${msg}')
}

// watchdog — phase insurance: abort the run if the phase does not raise its
// done flag within budget_ms. Shared-flag poll + sleep loop only: this V
// build has no reliable non-blocking recv (try_recv absent, select broken),
// time.ticks() = ms. Single-writer/single-reader bool through a heap pointer.
struct WFlag {
mut:
	done bool
}

fn watchdog(budget_ms i64, desc string, f &WFlag) {
	mut t0 := time.ticks()
	for {
		if unsafe { f.done } {
			return // phase completed
		}
		if time.ticks() - t0 > budget_ms {
			ta_fail(5, '${desc}: watchdog — no completion within ${budget_ms} ms')
		}
		time.sleep(10 * time.millisecond)
	}
}

// drain_arm — per-lane drain to owner-side close via BLOCKING receives
// (`or {}` = close edge). Checks step_index monotonicity, optional mid-stream
// self-cancel (fired once, then drain-to-close), and greedy parity vs the
// serial reference (prefix parity for cancel-abandoned lanes). Zero-value
// frame (job_id == 0; real ids reserve from 1) is a defensive close marker
// too. Posts one TaReport; a genuine hang is caught by the phase watchdog.
fn drain_arm(i int, ch chan sched_core.StepOutput, ref []u32, cancel_at int, jid int,
	loop &sched_core.OwnerLoop, out chan TaReport) {
	mut rep := TaReport{ lane: i }
	mut got := []u32{}
	mut prev_step := -1
	mut guard := 0
	mut done := false
	mut fin := false
	mut fired := false
	for !done {
		guard++
		if guard > 10000 {
			rep.note = 'frame ceiling breached'
			break
		}
		fr := <-ch or {
			done = true
			rep.closed_clean = true
			break
		}
		rep.frames++ // real reads only
		if fr.job_id == 0 && fr.new_tokens.len == 0 && !fr.finished {
			done = true
			rep.closed_clean = true
			break
		}
		if fr.error_msg.len > 0 {
			rep.err_frames++
		}
		if fr.step_index < prev_step {
			rep.note = 'step_index regressed at frame ${rep.frames}'
			done = true
		}
		prev_step = fr.step_index
		got << fr.new_tokens
		if cancel_at > 0 && !fired && rep.frames >= cancel_at && !fr.finished && jid >= 0 {
			loop.cancel(jid) // mut-receiver method straight through &ptr
			fired = true
		}
		if fr.finished {
			fin = true // drain-to-close invariant: keep reading until close
		}
	}
	// parity: full stream for finished lanes, PREFIX for cancel-abandoned ones
	if ref.len > 0 {
		if got.len > ref.len {
			rep.note = 'token stream longer than serial reference'
		} else {
			for k in 0..got.len {
				if got[k] != ref[k] {
					rep.note = 'token stream diverged from serial reference at ${k}'
					break
				}
			}
		}
		if !fin && !fired && got.len >= ref.len {
			rep.note = 'stream reached full length without a finished frame'
		}
	}
	rep.ok = !rep.hung && rep.closed_clean && rep.err_frames == 0 && rep.note.len == 0
	out <- rep
}

// lane_arm — goroutine body for tier + storm arms: submit_ack (surfaces the
// reserved job id, per C's seam) then drain with parity checks. Spawn-safe:
// no mutable non-reference args, owns all its state.
fn lane_arm(i int, ref []u32, cancel_at int, loop &sched_core.OwnerLoop, out chan TaReport) {
	ack := loop.submit_ack(sched_core.SubmitReq{
		prompt_tokens:  ta_prompt.clone()
		max_new_tokens: ta_new_tokens
	}) or {
		out <- TaReport{ lane: i, note: 'submit rejected: ${err.msg()}' }
		return
	}
	drain_arm(i, ack.ch, ref, cancel_at, ack.job_id, loop, out)
}

// reference_stream — handler-driven serial arm: plain submit_request +
// step_batch loop, exactly the toggle-off intake path. Greedy deterministic.
fn reference_stream() []u32 {
	mut cs := config.new_config_store(config.RuntimeConfig{ max_batch_size: ta_max_batch })
	mut pt := kv_core.new_page_table(1024, 256, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut sa := sched_core.new_scheduler(cs, unsafe { &st }, &pt)
	sa.set_forward_fn(sta_helper_sched_default_forward)
	sa.set_dry_run_accept_cap(0)
	req := sched_core.SubmitReq{
		prompt_tokens:  ta_prompt.clone()
		max_new_tokens: ta_new_tokens
	}
	jid := unsafe { sa.submit_request(req) } or { panic('reference submit: ${err.msg()}') }
	mut got := []u32{}
	mut guard := 0
	mut done := false
	for !done {
		guard++
		if guard > 5000 {
			ta_fail(6, 'reference arm spun past ceiling')
		}
		outs := unsafe { sa.step_batch() } or { panic('reference step: ${err.msg()}') }
		for o in outs {
			if o.job_id == jid {
				got << o.new_tokens
				if o.error_msg.len > 0 {
					ta_fail(6, 'reference error frame: ${o.error_msg}')
				}
				done = o.finished
			}
		}
	}
	if got.len != ta_new_tokens {
		ta_fail(6, 'reference produced ${got.len} tokens, expected ${ta_new_tokens}')
	}
	return got
}

// probe_responsive — post-phase liveness: one more job through the loop,
// drained on the main thread (blocking, bounded by dg ceiling; the phase
// watchdog is the hang insurance). Drain-to-close is asserted: the close
// must arrive after the finished frame.
fn probe_responsive(lp &sched_core.OwnerLoop) bool {
	ack_p := lp.submit_ack(sched_core.SubmitReq{ prompt_tokens: ta_prompt.clone(), max_new_tokens: 2 }) or {
		return false
	}
	ch := ack_p.ch
	mut ok := false
	mut dg := 0
	for {
		dg++
		if dg > 500 {
			return false
		}
		fr := <-ch or {
			return ok // finished frame seen AND owner-side close arrived
		}
		if fr.finished {
			ok = true
		}
	}
}

fn collect_reports(reports chan TaReport, n int, desc string) []TaReport {
	mut got := []TaReport{}
	for _ in 0..n {
		r := <-reports or {
			ta_fail(7, '${desc}: reports channel closed early (${got.len}/${n} seen)')
			return got // unreachable: ta_fail panics
		}
		got << r
	}
	return got
}

fn run_tier(tier int, ref []u32, reports chan TaReport) {
	mut cs := config.new_config_store(config.RuntimeConfig{ max_batch_size: ta_max_batch })
	mut pt := kv_core.new_page_table(1024, 256, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut sa := sched_core.new_scheduler(cs, unsafe { &st }, &pt)
	sa.set_forward_fn(sta_helper_sched_default_forward)
	sa.set_dry_run_accept_cap(0)
	mut o := sched_core.new_owner_loop(&sa, .serial)
	o.start()
	wf := &WFlag{}
	go watchdog(60000, 'tier ${tier}', wf)
	// concurrent submit from N goroutines (inbox race arm), then drain
	for i in 0..tier {
		go lane_arm(i, ref.clone(), 0, o, reports)
	}
	all := collect_reports(reports, tier, 'tier ${tier}')
	mut ok_n := 0
	mut fail_n := 0
	for r in all {
		if r.ok {
			ok_n++
		} else {
			fail_n++
			println('  lane ${r.lane}: frames=${r.frames} closed=${r.closed_clean} hung=${r.hung} errs=${r.err_frames} note=${r.note}')
		}
	}
	if fail_n > 0 {
		ta_fail(2, 'tier ${tier}: ${fail_n}/${tier} lanes failed (details above)')
	}
	if o.preemption_debt() != 0 {
		ta_fail(2, 'tier ${tier}: §2 forced-admit debt ${o.preemption_debt()} under ample budget')
	}
	if !probe_responsive(o) {
		ta_fail(2, 'tier ${tier}: loop unresponsive after drain')
	}
	println('  tier ${tier}: ${ok_n}/${tier} lanes parity-clean, debt=0, responsive ✓')
	unsafe { wf.done = true }
	o.stop()
}

fn run_cancel_storm(ref []u32, reports chan TaReport) {
	mut cs := config.new_config_store(config.RuntimeConfig{ max_batch_size: ta_max_batch })
	mut pt := kv_core.new_page_table(1024, 256, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut sa := sched_core.new_scheduler(cs, unsafe { &st }, &pt)
	sa.set_forward_fn(sta_helper_sched_default_forward)
	sa.set_dry_run_accept_cap(0)
	mut o := sched_core.new_owner_loop(&sa, .serial)
	o.start()
	wf := &WFlag{}
	go watchdog(60000, 'storm', wf)
	// bogus cancels up front: unknown ids must be inert no-ops
	o.cancel(999997)
	o.cancel(999998)
	for i in 0..ta_storm {
		// odd lanes abandon after 4..8 frames (deterministic spread),
		// then drain to close — seam ruling (b) client shape
		ca := if i % 2 == 1 { 4 + i % 5 } else { 0 }
		go lane_arm(i, ref.clone(), ca, o, reports)
	}
	all := collect_reports(reports, ta_storm, 'storm')
	mut survivors := 0
	mut abandoned := 0
	mut fail_n := 0
	for r in all {
		mut good := !r.hung && r.closed_clean && r.err_frames == 0
		if r.note.len > 0 {
			good = false
			println('  storm lane ${r.lane}: ${r.note} (frames=${r.frames})')
		}
		// survivors must be full-parity; abandoned lanes prefix-parity-checked
		// inside drain_arm (divergence lands in note)
		if good {
			if r.frames >= ta_new_tokens {
				survivors++
			} else {
				abandoned++
			}
		} else {
			fail_n++
		}
	}
	if fail_n > 0 || survivors < ta_storm / 2 {
		ta_fail(3, 'storm: ${fail_n} failed, ${survivors} survived, ${abandoned} abandoned (expect ${ta_storm},${ta_storm / 2}+)')
	}
	if !probe_responsive(o) {
		ta_fail(3, 'storm: loop unresponsive after ${abandoned} cancels')
	}
	println('  storm: ${survivors} survived, ${abandoned} cancelled clean, bogus ids inert, responsive ✓')
	unsafe { wf.done = true }
	o.stop()
}

// run_shutdown_under_load — submit ta_live lanes on the MAIN thread, spawn
// pure drains, then stop() immediately: the stop-sweep must owner-side
// close every open out-channel (I3) with nobody having pre-drained.
fn run_shutdown_under_load(reports chan TaReport) {
	mut cs := config.new_config_store(config.RuntimeConfig{ max_batch_size: ta_max_batch })
	mut pt := kv_core.new_page_table(1024, 256, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut sa := sched_core.new_scheduler(cs, unsafe { &st }, &pt)
	sa.set_forward_fn(sta_helper_sched_default_forward)
	sa.set_dry_run_accept_cap(0)
	mut o := sched_core.new_owner_loop(&sa, .serial)
	o.start()
	wf := &WFlag{}
	go watchdog(60000, 'shutdown-under-load', wf)
	// Handler-realistic shape: each consumer attaches at its own submit
	// (cold backlog with no consumer attached can legitimately park the
	// owner — bounded-plane policy, see owner_loop.v data-plane note).
	for i in 0..ta_live {
		ack := o.submit_ack(sched_core.SubmitReq{
			prompt_tokens:  ta_prompt.clone()
			max_new_tokens: ta_new_tokens
		}) or {
			panic('T-A′ FAIL rc4: shutdown-arm submit ${i} rejected: ${err.msg()}')
		}
		// ref empty, cancel_at 0: shutdown lanes only assert clean close
		go drain_arm(i, ack.ch, []u32{}, 0, -1, o, reports)
	}
	o.stop() // immediately: sweep must unblock every lane
	all := collect_reports(reports, ta_live, 'shutdown')
	mut closed := 0
	mut fail_n := 0
	for r in all {
		if r.closed_clean && !r.hung {
			closed++
		} else {
			fail_n++
			println('  shutdown lane ${r.lane}: closed=${r.closed_clean} hung=${r.hung} note=${r.note}')
		}
	}
	if fail_n > 0 || closed != ta_live {
		ta_fail(4, 'shutdown sweep: ${closed}/${ta_live} channels closed cleanly, ${fail_n} failed')
	}
	println('  shutdown-under-load: all ${ta_live} channels owner-side closed ✓')
	unsafe { wf.done = true }
}

fn test_torture_ta_prime() {
	println('=== T-A′ torture (owner-loop spine, tiers ${ta_tiers}, max_batch=${ta_max_batch}) ===')
	ref := reference_stream()
	assert ref.len > 0, 'reference_stream must produce non-empty tokens'
	println('reference arm: ${ref.len} tokens (serial handler path)')
	reports := chan TaReport{}
	for t in ta_tiers {
		run_tier(t, ref, reports)
	}
	run_cancel_storm(ref, reports)
	run_shutdown_under_load(reports)
	println('T-A′ PRIME OK — tiers green, storm green, shutdown green, §2 debt clean')
}

fn test_request_context_budget_parameters() {
	// 1. Explicit max_tokens + draft_tokens + cached_prefix_tokens
	b1 := policy.compute_request_context_budget(policy.RequestBudgetInput{
		prompt_tokens:        1000
		cached_prefix_tokens: 768
		max_tokens:           200
		draft_tokens:         8
		page_size:            256
		model_max_seq_len:    393216
	})
	assert !b1.exceeds_model_limit
	assert b1.effective_max_output == 200
	assert b1.max_context_tokens == 1200
	assert b1.branch_factor == 1
	// new_prompt = 232, output+draft = 208 => new_kv = 440 => ceil(440/256)+1 = 2+1 = 3
	assert b1.new_kv_tokens == 440
	assert b1.reserved_pages == 3

	// 2. min_tokens raises effective_max_output above max_tokens
	b2 := policy.compute_request_context_budget(policy.RequestBudgetInput{
		prompt_tokens: 100
		max_tokens:    64
		min_tokens:    512
		page_size:     256
	})
	assert b2.effective_max_output == 512
	assert b2.max_context_tokens == 612

	// 3. n and best_of branch_factor scales output KV
	b3 := policy.compute_request_context_budget(policy.RequestBudgetInput{
		prompt_tokens: 256
		max_tokens:    128
		n:             2
		best_of:       4
		draft_tokens:  4
		page_size:     256
	})
	assert b3.branch_factor == 4
	// new_kv = 256 + 4*(128+4) = 784 => ceil(784/256)+1 = 4+1 = 5
	assert b3.new_kv_tokens == 784
	assert b3.reserved_pages == 5

	// 4. thinking_budget_tokens (+1024)
	b4 := policy.compute_request_context_budget(policy.RequestBudgetInput{
		prompt_tokens:          500
		thinking_budget_tokens: 2048
	})
	assert b4.effective_max_output == 3072

	// 5. reasoning_effort ('low', 'medium', 'high') and enable_thinking=false
	b_low := policy.compute_request_context_budget(policy.RequestBudgetInput{
		prompt_tokens:    100
		reasoning_effort: 'low'
	})
	assert b_low.effective_max_output == 1024

	b_med := policy.compute_request_context_budget(policy.RequestBudgetInput{
		prompt_tokens:    100
		reasoning_effort: 'medium'
	})
	assert b_med.effective_max_output == 4096

	b_high := policy.compute_request_context_budget(policy.RequestBudgetInput{
		prompt_tokens:    100
		reasoning_effort: 'high'
	})
	assert b_high.effective_max_output == 8192

	b_nothink := policy.compute_request_context_budget(policy.RequestBudgetInput{
		prompt_tokens:   100
		enable_thinking: false
	})
	assert b_nothink.effective_max_output == 2048

	// 6. is_decision_only -> 1-token output, 0 draft slack, 0 slack page
	b_dec := policy.compute_request_context_budget(policy.RequestBudgetInput{
		prompt_tokens:        512
		cached_prefix_tokens: 256
		max_tokens:           1024
		draft_tokens:         8
		is_decision_only:     true
		page_size:            256
	})
	assert b_dec.effective_max_output == 1
	assert b_dec.new_kv_tokens == 257
	assert b_dec.reserved_pages == 2 // ceil(257/256) + 0 slack

	// 7. is_extraction -> clamp(fields*64 + 128, 128, 4096)
	b_ext_lo := policy.compute_request_context_budget(policy.RequestBudgetInput{
		prompt_tokens:     100
		is_extraction:     true
		extraction_fields: 0
	})
	assert b_ext_lo.effective_max_output == 128

	b_ext_mid := policy.compute_request_context_budget(policy.RequestBudgetInput{
		prompt_tokens:     100
		is_extraction:     true
		extraction_fields: 10
	})
	assert b_ext_mid.effective_max_output == 768

	b_ext_hi := policy.compute_request_context_budget(policy.RequestBudgetInput{
		prompt_tokens:     100
		is_extraction:     true
		extraction_fields: 100
	})
	assert b_ext_hi.effective_max_output == 4096

	// 8. exceeds_model_limit
	b_over := policy.compute_request_context_budget(policy.RequestBudgetInput{
		prompt_tokens:     393216
		max_tokens:        128
		model_max_seq_len: 393216
		page_size:         256
	})
	assert b_over.exceeds_model_limit
	assert b_over.effective_max_output == 0
	assert b_over.max_context_tokens == 393216
	assert b_over.reserved_pages == 1536
}

fn test_admission_dynamic_backfill_and_starvation() {
	mut adm := infra.new_admission_accounting()
	max_batch := 64
	w := infra.starvation_window(max_batch)

	// Build waiting FIFO: 1 giant 1000-page job at head, followed by 48 tiny 2-page jobs.
	mut fifo := []infra.WaitingJob{}
	fifo << infra.WaitingJob{
		job_id:         1
		prompt_left:    100000
		max_new:        4096
		submit_seq:     1
		reserved_pages: 1000
	}
	for i in 2 .. 50 {
		fifo << infra.WaitingJob{
			job_id:         i
			prompt_left:    200
			max_new:        1
			submit_seq:     i
			reserved_pages: 2
		}
	}

	// Step 0: budget=200 (< 1000 for job 1, >= 96 for 48 * 2-page jobs).
	// All 48 small jobs must backfill immediately while job 1 waits and ages.
	r0 := adm.admit(infra.StepCtxMirror{
		waiting_fifo: fifo
		running_set:  map[int]bool{}
		page_budget:  200
		max_batch:    max_batch
		page_size:    256
		draft_width:  4
		sched_mode:   'continuous'
		step_index:   0
	})
	assert r0.admitted.len == 48
	assert 1 !in r0.admitted
	assert r0.forced.len == 0
	assert r0.starvation_ages[1] == 0
	for i in 2 .. 50 {
		assert i in r0.admitted
	}

	// Job 1 remains waiting while budget stays below 1000; it must age and
	// trigger I5 forced admission at step_index == w without starving.
	only_big := [fifo[0]]
	r_before := adm.admit(infra.StepCtxMirror{
		waiting_fifo: only_big
		running_set:  map[int]bool{}
		page_budget:  100
		max_batch:    max_batch
		page_size:    256
		draft_width:  4
		sched_mode:   'continuous'
		step_index:   u64(w - 1)
	})
	assert r_before.admitted.len == 0
	assert r_before.forced.len == 0
	assert r_before.starvation_ages[1] == w - 1

	r_force := adm.admit(infra.StepCtxMirror{
		waiting_fifo: only_big
		running_set:  map[int]bool{}
		page_budget:  100
		max_batch:    max_batch
		page_size:    256
		draft_width:  4
		sched_mode:   'continuous'
		step_index:   u64(w)
	})
	assert r_force.admitted == [1]
	assert r_force.forced == [1]
	assert adm.forced_count[1] == 1
}

// ===========================================================================
// Scheduler Torture & Sabotage Proofs
// ===========================================================================

fn test_d12_05_snapshot_split_failure_reclaim_and_stalled_client_backpressure() {
	// Part 1: Snapshot split-failure & zero-leak page/milestone reclaim proof.
	page_size := 16
	pool_pages := 32
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size:                   4
		page_size:                        page_size
		chunk_size:                       16
		max_seq_len:                      512
		recurrent_checkpoint_interval_pp: 16
		gs_mmap_enabled:                  false
		ev_draft_enabled:                 false
	})
	mut st := store.new_mmap_store('', 1024)
	mut pt := kv_core.new_page_table(pool_pages, page_size, false, false)
	mut sched := sched_core.new_scheduler(cs, unsafe { &st }, &pt)
	sched.set_forward_fn(sta_helper_sched_default_forward)
	sched.set_dry_run_accept_cap(0)

	// Sabotaged milestone hook: succeeds on 1st checkpoint, FAILS on 2nd checkpoint (split failure).
	mut snap_calls := 0
	snap_calls_p := &snap_calls
	sched.set_milestone_hooks(fn [snap_calls_p] (slot int, gdn_ptr voidptr, ple_ptr voidptr) !([]i64, int) {
		unsafe {
			(*snap_calls_p)++
			if *snap_calls_p == 2 {
				return error('injected split-failure on milestone 2')
			}
		}
		return [i64(slot)], 0
	}, fn (slot int, gdn_ptr voidptr, ple_ptr voidptr, hist []i64, plen int) ! {
		if slot < 0 || hist.len < 0 || plen < 0 {
			return error('invalid restore')
		}
	}, 4, u64(64), u64(32))

	mut prompt := []u32{cap: 48}
	for i in 0 .. 48 {
		prompt << u32(500 + i)
	}
	jid := sched.submit_request(sched_core.SubmitReq{
		prompt_tokens:  prompt
		max_new_tokens: 4
	}) or { panic('submit failed: ${err}') }

	// Step through 3 prefill chunks (checkpoint 1 succeeds, checkpoint 2 fails cleanly, chunk 3 finishes) + decode.
	for _ in 0 .. 20 {
		if sched.jobs.len == 0 {
			break
		}
		_ = sched.step_batch() or { panic('step_batch failed under split-failure: ${err}') }
	}
	assert sched.jobs.len == 0
	assert snap_calls >= 2
	// Zero-leak invariant: failed milestone slot was evicted, and evicting radix pages reclaims full pool.
	assert sched.gdn_milestones.count() <= 1
	assert pt.pages.len == pool_pages
	_ = jid

	// Part 2: Stalled-client backpressure torture on live OwnerLoop.
	// Submit 1 stalled consumer (never reads its channel, filling cap=256) alongside
	// 3 healthy concurrent lanes; stalled consumer must be cancelled & retired cleanly
	// without wedging the owner loop or starving healthy lanes.
	mut cs2 := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 4
		page_size:      64
		chunk_size:     64
		max_seq_len:    512
	})
	mut pt2 := kv_core.new_page_table(128, 64, false, false)
	mut st2 := store.new_mmap_store('', 1024)
	mut sched2 := sched_core.new_scheduler(cs2, unsafe { &st2 }, &pt2)
	sched2.set_forward_fn(sta_helper_sched_default_forward)
	sched2.set_dry_run_accept_cap(0)
	mut lp := sched_core.new_owner_loop(&sched2, .serial)
	lp.start()

	// Stalled lane requests 320 tokens (> channel cap 256) and never drains.
	_ = lp.submit_ack(sched_core.SubmitReq{
		prompt_tokens:  [u32(1), 2, 3, 4]
		max_new_tokens: 320
	}) or { panic('stalled submit failed: ${err}') }

	// 3 healthy concurrent lanes must complete 100% of their tokens to clean channel close.
	mut healthy := []chan sched_core.StepOutput{cap: 3}
	for i in 0 .. 3 {
		ack_h := lp.submit_ack(sched_core.SubmitReq{
			prompt_tokens:  [u32(10 + i), u32(20 + i), u32(30 + i)]
			max_new_tokens: 16
		}) or { panic('healthy submit ${i} failed: ${err}') }
		healthy << ack_h.ch
	}
	for i, ch in healthy {
		mut got := 0
		mut closed := false
		for _ in 0 .. 500 {
			fr := <-ch or {
				closed = true
				break
			}
			got += fr.new_tokens.len
		}
		assert closed, 'healthy lane ${i} did not close cleanly alongside stalled client'
		assert got == 16, 'healthy lane ${i} expected 16 tokens, got ${got}'
	}
	// Verify loop remains responsive and stalled lane was cancelled cleanly.
	ack_probe := lp.submit_ack(sched_core.SubmitReq{
		prompt_tokens:  [u32(7), 8, 9]
		max_new_tokens: 2
	}) or { panic('post-stall probe failed: ${err}') }
	mut probe_ch := ack_probe.ch
	mut probe_toks := 0
	for _ in 0 .. 100 {
		fr := <-probe_ch or { break }
		probe_toks += fr.new_tokens.len
	}
	assert probe_toks == 2
	lp.stop()
}

fn test_d8_04_owner_loop_priority_and_inline_control_under_load() {
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 2
		page_size:      64
		chunk_size:     64
		max_seq_len:    512
	})
	mut pt := kv_core.new_page_table(128, 64, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut sched := sched_core.new_scheduler(cs, unsafe { &st }, &pt)
	sched.set_forward_fn(sta_helper_sched_default_forward)
	sched.set_dry_run_accept_cap(0)
	mut lp := sched_core.new_owner_loop(&sched, .serial)
	lp.start()

	// Submit background + interactive lanes + pre-admission cancel + inline control jobs.
	ack_cancel := lp.submit_ack(sched_core.SubmitReq{
		prompt_tokens:  [u32(1), 2, 3]
		max_new_tokens: 32
		priority:       .background
	}) or { panic(err) }
	lp.cancel(ack_cancel.job_id)

	ack_int := lp.submit_ack(sched_core.SubmitReq{
		prompt_tokens:  [u32(4), 5, 6]
		max_new_tokens: 12
		priority:       .interactive
		prefix_hash:    u64(0x5555)
	}) or { panic(err) }
	ch_int := ack_int.ch

	ctrl1 := lp.submit_control_job(sched_core.ControlJob{
		kind:          .prefill_prefix
		prefix_tokens: [u32(4), 5, 6, 7]
		prefix_hash:   u64(0x5555)
	}) or { panic(err) }
	assert ctrl1.ok && ctrl1.prefilled_toks == 4

	ctrl2 := lp.submit_control_job(sched_core.ControlJob{
		kind: .hibernate
	}) or { panic(err) }
	assert ctrl2.ok

	mut toks := 0
	for _ in 0 .. 200 {
		fr := <-ch_int or { break }
		toks += fr.new_tokens.len
	}
	assert toks == 12
	assert lp.control_jobs_executed() == 2
	lp.stop()
}
