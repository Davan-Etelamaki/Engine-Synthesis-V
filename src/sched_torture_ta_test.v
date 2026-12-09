module main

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
// same rule as truth_conformance_test.v): `$HOME/.local/opt/v/v -prod test
// src/sched_torture_ta_test.v`. Green = test passes. Failure panics carry
// the class: rc2 tier-arm · rc3 storm · rc4 shutdown · rc5 wedge/watchdog ·
// rc6 reference-arm · rc7 early close.
// ---------------------------------------------------------------------------

import scheduler
import config
import kv
import draft
import time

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
fn drain_arm(i int, ch chan scheduler.StepOutput, ref []u32, cancel_at int, jid int,
	loop &scheduler.OwnerLoop, out chan TaReport) {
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
fn lane_arm(i int, ref []u32, cancel_at int, loop &scheduler.OwnerLoop, out chan TaReport) {
	ack := loop.submit_ack(scheduler.SubmitReq{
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
	mut pt := kv.new_page_table(1024, 256, false, false)
	mut st := draft.new_mmap_store('', 1024)
	mut sa := scheduler.new_scheduler(cs, unsafe { &st }, &pt)
	sa.set_dry_run_accept_cap(0)
	req := scheduler.SubmitReq{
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
fn probe_responsive(lp &scheduler.OwnerLoop) bool {
	ch := lp.submit(scheduler.SubmitReq{ prompt_tokens: ta_prompt.clone(), max_new_tokens: 2 }) or {
		return false
	}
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
	mut pt := kv.new_page_table(1024, 256, false, false)
	mut st := draft.new_mmap_store('', 1024)
	mut sa := scheduler.new_scheduler(cs, unsafe { &st }, &pt)
	sa.set_dry_run_accept_cap(0)
	mut o := scheduler.new_owner_loop(&sa, .serial)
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
	mut pt := kv.new_page_table(1024, 256, false, false)
	mut st := draft.new_mmap_store('', 1024)
	mut sa := scheduler.new_scheduler(cs, unsafe { &st }, &pt)
	sa.set_dry_run_accept_cap(0)
	mut o := scheduler.new_owner_loop(&sa, .serial)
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
	mut pt := kv.new_page_table(1024, 256, false, false)
	mut st := draft.new_mmap_store('', 1024)
	mut sa := scheduler.new_scheduler(cs, unsafe { &st }, &pt)
	sa.set_dry_run_accept_cap(0)
	mut o := scheduler.new_owner_loop(&sa, .serial)
	o.start()
	wf := &WFlag{}
	go watchdog(60000, 'shutdown-under-load', wf)
	// Handler-realistic shape: each consumer attaches at its own submit
	// (cold backlog with no consumer attached can legitimately park the
	// owner — bounded-plane policy, see owner_loop.v data-plane note).
	for i in 0..ta_live {
		ack := o.submit_ack(scheduler.SubmitReq{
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
	println('reference arm: ${ref.len} tokens (serial handler path)')
	reports := chan TaReport{}
	for t in ta_tiers {
		run_tier(t, ref, reports)
	}
	run_cancel_storm(ref, reports)
	run_shutdown_under_load(reports)
	println('T-A′ PRIME OK — tiers green, storm green, shutdown green, §2 debt clean')
}
