module main

// ---------------------------------------------------------------------------
// sched_torture_tf_test.v — R-3 torture gate T-F (starvation / I5 + §2
// page-budget admission). Lane: Junior Engineer C,
// task:e7ab00bb-aa1a-4550-a282-f6813a89b404 / thread:33c0ae29.
//
// Two arms, pure CPU (dry-run accept-cap 0, in-memory store) — no GPU, no
// sockets, nothing loaded from weights:
//   UNIT (U1–U7): deterministic drive of scheduler.AdmissionAccounting.admit
//     over StepCtxMirror literals — starvation window formula, worst-case
//     page-spot math, aging→forced at exactly W, NO queue-jumping (a small
//     job behind a blocked head never overtakes), FIFO within slot cap under
//     ample budget, serial-arm neutrality (never ages, never forces, at most
//     the strict head), retire() resets the age base.
//   ENGINE: saturated OwnerLoop (bridge-wired my_admission + forced sink,
//     live by default in new_owner_loop) — 6 lanes vs max_batch=4 in BOTH
//     .serial and .continuous (I8 neutrality), ample pages (strict: clean
//     close, zero error frames, debt==0, responsive) and a tight page table
//     (§2 pressure organic: head blocked by budget → ages → forced at W →
//     sink preempts; asserted: drain-to-close, monotone step_index, loop
//     responsive after; reported honestly: error frames and preemption debt).
// NO IDLE WAITS and NO select (workspace rule + e59da74 build defects):
// every real edge is a BLOCKING `<-ch or {}`; per-phase WATCHDOG goroutines
// (shared done-flag poll + ticks() ms budget) abort on stall — absence of
// reports is never taken as absence of hangs.
//
// Run: sm89-host-side from the repo root (same rule as truth_conformance_test.v):
// `$HOME/.local/opt/v/v -prod test src/sched_torture_tf_test.v`. Green = test
// passes. Failure classes: rc1 unit arms · rc2 engine arms · rc5 wedge /
// watchdog · rc7 reports channel closed early.
// ---------------------------------------------------------------------------

import scheduler
import config
import kv
import draft
import time

const tf_lanes = 6
const tf_max_batch = 4
const tf_new_tokens = 8
const tf_prompt = [u32(11), u32(22), u32(33), u32(44), u32(55)]

fn tf_fail(rc int, msg string) {
	panic('T-F FAIL rc${rc}: ${msg}')
}

struct TfWFlag {
mut:
	done bool
}

fn tf_watchdog(budget_ms i64, desc string, f &TfWFlag) {
	mut t0 := time.ticks()
	for {
		if unsafe { f.done } {
			return
		}
		if time.ticks() - t0 > budget_ms {
			tf_fail(5, '${desc}: watchdog — no completion within ${budget_ms} ms')
		}
		time.sleep(10 * time.millisecond)
	}
}

struct TfReport {
pub mut:
	lane         int
	jid          int
	frames       int
	err_frames   int
	finished     bool
	closed_clean bool // owner-side close observed (I3)
	bad_step     bool // step_index regressed within a lane
	note         string
}

// tf_drain_lane — submit through the inbox via submit_ack (slot-first
// handshake), attach the drain AT SUBMIT TIME (submit-all-then-drain parks
// the owner mid-push), then drain to close exactly like T-A′ drain_arm:
// `or {}` is the close edge; the zero-value frame (real ids reserve from 1)
// is the defensive close marker. Guard ceilings keep a livelock visible as
// a report note; a genuine hang is caught by the phase watchdog.
fn tf_drain_lane(lane int, loop &scheduler.OwnerLoop, out chan TfReport) {
	ack := loop.submit_ack(scheduler.SubmitReq{
		prompt_tokens:  tf_prompt.clone()
		max_new_tokens: tf_new_tokens
	}) or {
		out <- TfReport{ lane: lane, jid: -1, note: 'submit rejected: ${err.msg()}' }
		return
	}
	mut rep := TfReport{ lane: lane, jid: ack.job_id }
	mut prev_step := i64(-1)
	mut guard := 0
	mut done := false
	for !done {
		guard++
		if guard > 5000 {
			rep.note = 'frame ceiling breached'
			break
		}
		fr := <-ack.ch or {
			done = true
			rep.closed_clean = true
			break
		}
		if fr.job_id == 0 && fr.new_tokens.len == 0 && !fr.finished {
			done = true
			rep.closed_clean = true
			break
		}
		rep.frames++ // real reads only
		if fr.error_msg.len > 0 {
			rep.err_frames++
		}
		if i64(fr.step_index) < prev_step {
			rep.bad_step = true
			rep.note = 'step_index regressed at frame ${rep.frames}'
			done = true
		}
		prev_step = i64(fr.step_index)
		if fr.finished {
			rep.finished = true
		}
	}
	out <- rep
}

fn tf_collect(reports chan TfReport, n int, desc string) []TfReport {
	mut got := []TfReport{}
	for _ in 0..n {
		r := <-reports or {
			tf_fail(7, '${desc}: reports channel closed early (${got.len}/${n} seen)')
			return got // unreachable: tf_fail panics
		}
		got << r
	}
	return got
}

fn tf_probe_responsive(lp &scheduler.OwnerLoop) bool {
	ch := lp.submit(scheduler.SubmitReq{ prompt_tokens: tf_prompt.clone(), max_new_tokens: 2 }) or {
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

// tf_run_engine — one fixture, one phase. ample=true → strict policy (all
// lanes finish, zero error frames, zero debt); ample=false → honest-report
// policy under §2 page pressure (structural asserts only, metrics printed).
fn tf_run_engine(desc string, mode scheduler.SchedMode, pages int, ample bool) {
	mut cs := config.new_config_store(config.RuntimeConfig{ max_batch_size: tf_max_batch })
	mut pt := kv.new_page_table(pages, 256, false, false)
	mut st := draft.new_mmap_store('', 1024)
	mut sa := scheduler.new_scheduler(cs, unsafe { &st }, &pt)
	sa.set_dry_run_accept_cap(0)
	mut o := scheduler.new_owner_loop(&sa, mode)
	o.start()
	wf := &TfWFlag{}
	mut budget_ms := i64(60000)
	if !ample {
		budget_ms = 120000
	}
	go tf_watchdog(budget_ms, desc, wf)
	reports := chan TfReport{}
	for i in 0..tf_lanes {
		go tf_drain_lane(i, o, reports)
	}
	all := tf_collect(reports, tf_lanes, desc)
	mut frames_n := 0
	mut err_n := 0
	mut fin_n := 0
	mut bad_n := 0
	for r in all {
		frames_n += r.frames
		err_n += r.err_frames
		if r.finished {
			fin_n++
		}
		mut lane_bad := r.bad_step || !r.closed_clean || r.note.len > 0
		if lane_bad {
			bad_n++
		}
		println('  ${desc} lane ${r.lane}: jid=${r.jid} frames=${r.frames} closed=${r.closed_clean} fin=${r.finished} errs=${r.err_frames} note=${r.note}')
		if ample {
			if lane_bad || !r.finished || r.err_frames != 0 || r.frames == 0 {
				tf_fail(2, '${desc}: lane ${r.lane} not parity-clean (see row above)')
			}
		}
	}
	if bad_n > 0 {
		tf_fail(2, '${desc}: ${bad_n}/${tf_lanes} lanes structurally bad (see rows above)')
	}
	debt := o.preemption_debt()
	mut debt_note := ''
	if ample {
		debt_note = ' (must be 0)'
	}
	println('  ${desc}: ${fin_n}/${tf_lanes} finished · frames=${frames_n} · err_frames=${err_n} · §2 debt=${debt}${debt_note}')
	if ample && debt != 0 {
		tf_fail(2, '${desc}: §2 forced-admit debt ${debt} under ample budget')
	}
	if !tf_probe_responsive(o) {
		tf_fail(2, '${desc}: loop unresponsive after drain (I5 flow broken)')
	}
	unsafe { wf.done = true }
	o.stop()
}

// tf_unit — deterministic unit drives U1–U7 against the module surface.
fn tf_unit() {
	mut fails := []string{}

	// U1 starvation window: W = 2 * max(1, max_batch)
	tf_chk(mut fails, 'u1_w0', scheduler.starvation_window(0) == 2)
	tf_chk(mut fails, 'u1_w3', scheduler.starvation_window(3) == 6)
	tf_chk(mut fails, 'u1_w_neg', scheduler.starvation_window(-7) == 2)

	// U2 worst-case page spots (incl. degenerate inputs and page_size<=0)
	tf_chk(mut fails, 'u2_zero', scheduler.worst_case_pages(0, 0, 0, 256) == 1)
	tf_chk(mut fails, 'u2_neg', scheduler.worst_case_pages(-9, -9, 0, 256) == 1)
	tf_chk(mut fails, 'u2_exact', scheduler.worst_case_pages(256, 0, 0, 256) == 2)
	tf_chk(mut fails, 'u2_over', scheduler.worst_case_pages(257, 0, 0, 256) == 3)
	tf_chk(mut fails, 'u2_ps1', scheduler.worst_case_pages(100, 0, 0, 1) == 101)
	tf_chk(mut fails, 'u2_ps0', scheduler.worst_case_pages(100, 0, 0, 0) == 2)
	tf_chk(mut fails, 'u2_mix', scheduler.worst_case_pages(300, 100, 4, 256) == 3)

	// U3 aging → forced at exactly W (=6 at max_batch 3); need 3 > budget 0
	mut aa3 := scheduler.new_admission_accounting()
	mut saw3 := false
	for step in 0..13 {
		ctx3 := scheduler.StepCtxMirror{
			waiting_fifo: [scheduler.WaitingJob{ job_id: 7, prompt_left: 256, max_new: 128, submit_seq: 1 }]
			running_set:  map[int]bool{}
			page_budget:  0
			max_batch:    3
			page_size:    256
			draft_width:  0
			sched_mode:   'continuous'
			step_index:   u64(step)
		}
		res := aa3.admit(ctx3)
		if step < 6 {
			tf_chk(mut fails, 'u3_blocked_${step}', res.admitted.len == 0 && res.forced.len == 0 && aa3.forced_count.len == 0)
			tf_chk(mut fails, 'u3_age_${step}', res.starvation_ages[7] == step)
		} else if step == 6 {
			tf_chk(mut fails, 'u3_forced', res.admitted == [7] && res.forced == [7] && aa3.forced_count[7] == 1)
			saw3 = true
		}
	}
	tf_chk(mut fails, 'u3_fired', saw3)

	// U4 no queue-jumping: small job (need 1 ≤ budget 2) behind a huge head
	// (need 6 > budget 2) is NEVER visited while the head blocks; head is
	// forced alone at W (=8 at max_batch 4).
	mut aa4 := scheduler.new_admission_accounting()
	mut saw4 := false
	for step in 0..9 {
		ctx4 := scheduler.StepCtxMirror{
			waiting_fifo: [
				scheduler.WaitingJob{ job_id: 20, prompt_left: 1000, max_new: 100, submit_seq: 1 },
				scheduler.WaitingJob{ job_id: 21, prompt_left: 0, max_new: 0, submit_seq: 2 },
			]
			running_set: map[int]bool{}
			page_budget: 2
			max_batch:   4
			page_size:   256
			draft_width: 0
			sched_mode:  'continuous'
			step_index:  u64(step)
		}
		res4 := aa4.admit(ctx4)
		if step < 8 {
			tf_chk(mut fails, 'u4_nojump_${step}', res4.admitted.len == 0 && !(21 in res4.starvation_ages))
		} else {
			tf_chk(mut fails, 'u4_forced', res4.admitted == [20] && res4.forced == [20] && res4.admitted.len == 1)
			saw4 = true
		}
	}
	tf_chk(mut fails, 'u4_fired', saw4)

	// U5 ample budget: continuous arm admits strict FIFO head-first up to
	// the slot cap (4), then breaks — never beyond cap, no forced.
	mut fifo5 := []scheduler.WaitingJob{}
	for id in 1..7 {
		fifo5 << scheduler.WaitingJob{ job_id: id, prompt_left: 8, max_new: 8, submit_seq: id }
	}
	ctx5 := scheduler.StepCtxMirror{
		waiting_fifo: fifo5
		running_set:  map[int]bool{}
		page_budget:  1000
		max_batch:    4
		page_size:    256
		draft_width:  0
		sched_mode:   'continuous'
		step_index:   u64(0)
	}
	mut aa5 := scheduler.new_admission_accounting()
	res5 := aa5.admit(ctx5)
	tf_chk(mut fails, 'u5_fifo_cap', res5.admitted == [1, 2, 3, 4] && res5.forced.len == 0 && aa5.forced_count.len == 0)

	// U6 serial arm: budget 0 for 12 boundaries → never admitted, NEVER
	// forced (no aging in serial), no ages recorded at all.
	mut aa6 := scheduler.new_admission_accounting()
	for step in 0..12 {
		ctx6 := scheduler.StepCtxMirror{
			waiting_fifo: [scheduler.WaitingJob{ job_id: 30, prompt_left: 256, max_new: 128, submit_seq: 1 }]
			running_set:  map[int]bool{}
			page_budget:  0
			max_batch:    3
			page_size:    256
			draft_width:  0
			sched_mode:   'serial'
			step_index:   u64(step)
		}
		res6 := aa6.admit(ctx6)
		tf_chk(mut fails, 'u6_quiet_${step}', res6.admitted.len == 0 && res6.forced.len == 0 && res6.starvation_ages.len == 0 && aa6.forced_count.len == 0)
	}
	// serial ample: at most the strict FIFO head, one slot
	ctx6b := scheduler.StepCtxMirror{
		waiting_fifo: [
			scheduler.WaitingJob{ job_id: 41, prompt_left: 8, max_new: 8, submit_seq: 1 },
			scheduler.WaitingJob{ job_id: 42, prompt_left: 8, max_new: 8, submit_seq: 2 },
		]
		running_set: map[int]bool{}
		page_budget: 1000
		max_batch:   3
		page_size:   256
		draft_width: 0
		sched_mode:  'serial'
		step_index:  u64(0)
	}
	mut aa6b := scheduler.new_admission_accounting()
	res6b := aa6b.admit(ctx6b)
	tf_chk(mut fails, 'u6_serial_head', res6b.admitted == [41] && res6b.forced.len == 0)

	// U7 retire() resets the age base: age to step 4 (base 0), retire, then
	// re-present at step 5 → base reseeds 5 → forced at step 11 (age 6),
	// one forced event total (forced_count reset rode the retire).
	mut aa7 := scheduler.new_admission_accounting()
	for step in 0..5 {
		ctx7 := scheduler.StepCtxMirror{
			waiting_fifo: [scheduler.WaitingJob{ job_id: 9, prompt_left: 256, max_new: 128, submit_seq: 1 }]
			running_set:  map[int]bool{}
			page_budget:  0
			max_batch:    3
			page_size:    256
			draft_width:  0
			sched_mode:   'continuous'
			step_index:   u64(step)
		}
		aa7.admit(ctx7)
	}
	tf_chk(mut fails, 'u7_seeded', aa7.last_eligible_step[9] == 0)
	aa7.retire(9)
	tf_chk(mut fails, 'u7_retired', !(9 in aa7.last_eligible_step) && !(9 in aa7.forced_count))
	mut saw7 := false
	for step in 5..12 {
		ctx7b := scheduler.StepCtxMirror{
			waiting_fifo: [scheduler.WaitingJob{ job_id: 9, prompt_left: 256, max_new: 128, submit_seq: 1 }]
			running_set:  map[int]bool{}
			page_budget:  0
			max_batch:    3
			page_size:    256
			draft_width:  0
			sched_mode:   'continuous'
			step_index:   u64(step)
		}
		res7 := aa7.admit(ctx7b)
		if step < 11 {
			tf_chk(mut fails, 'u7_reseed_${step}', res7.admitted.len == 0 && res7.starvation_ages[9] == step - 5)
		} else {
			tf_chk(mut fails, 'u7_forced_again', res7.admitted == [9] && res7.forced == [9] && aa7.forced_count[9] == 1)
			saw7 = true
		}
	}
	tf_chk(mut fails, 'u7_fired', saw7)

	if fails.len > 0 {
		tf_fail(1, 'unit arms: ${fails.len} checks failed: ${fails.join(", ")}')
	}
	println('  unit arms: U1–U7 green (window math, page spots, aging→forced at W, no queue-jump, FIFO-within-cap, serial neutrality, retire reset)')
}

fn tf_chk(mut fails []string, name string, cond bool) {
	if !cond {
		fails << name
		println('  UNIT FAIL: ${name}')
	}
}

fn test_torture_tf() {
	println('=== T-F torture (starvation / I5 + §2 page-budget admission) ===')
	tf_unit()
	tf_run_engine('E1 ample .serial', scheduler.SchedMode.serial, 1024, true)
	tf_run_engine('E2 ample .continuous', scheduler.SchedMode.continuous, 1024, true)
	tf_run_engine('E3 tight .continuous (8 pages)', scheduler.SchedMode.continuous, 8, false)
	println('T-F OK — unit green, engine arms drain-to-close both modes (I8), §2 pressure reported, loop responsive')
}
