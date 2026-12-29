module core

import config
import cuda
import scheduler.infra
import sync
import sync.stdatomic
import sys
import time

const idle_burst_coalesce_ns = i64(150_000)

// ---------------------------------------------------------------------------
// owner_loop.v — R-3 scheduler contract §1 / §7.2: single scheduler-owner
// thread + submit/channel split. Lane: Junior Engineer D (claim
// 8f6fdbc7-095d-481c-82ee-2752d872853e, task:e7ab00bb).
//
// Design notes (see .scratch/la/SCHEDULER_CONTRACT.md):
//  * I1: exactly one thread drives every scheduler mutation (submit, cancel,
//    step). HTTP handlers never call step_batch/submit/cancel directly; they
//    post OwnerCmd to the loop's inbox and await frames on a per-job
//    out-channel.
//  * I2: knobs are snapshotted once per step boundary (StepCtx carries the
//    snapshot-derived fields). Handlers never mutate knobs mid-step.
//  * I3: per-job out-channels are created by the loop at submit-ack and
//    closed by the loop at job retirement (owner-side close only).
//  * I8: sched_mode serial|continuous gate lives here; serial = drive one
//    step per boundary over the existing per-job forward_fn path (today's
//    semantics), continuous = full batched mixed-row forward (§I4, lands
//    behind the R-0 boot gate — placeholder hook only).
//
// Toggle-off discipline: the http.v seam is wired behind ESV_SCHED_OWNER
// (default unset = off), so the spine is now live code but inert until the
// env var is set. Default mode is .off; constructing OwnerLoop does not
// spawn the thread (call start()), and start() is only ever invoked behind
// ESV_SCHED_OWNER=1 at the seam (§7.2). With the toggle unset the tree is
// behavior-compatible with today's handler-driven path.
//
// Ownership: OwnerLoop is `@[heap]` and handled through `&OwnerLoop`.
// V 0.5.3 rejects `go` on a `mut` value receiver (spawn needs a reference
// or immutable receiver) and a struct holding `chan` fields cannot be
// copied into a spawn; the heap marker is the supported shape.
//
// V toolchain notes (0.5.3 e59da74, probed before writing):
//  * `select` uses brace-style branches (`case_expr { body }`).
//  * `chan` values cannot be passed `mut` to functions — channels are
//    reference-semantic handles passed by value; `mut x := chan T{}` is
//    rejected, declare without `mut`.
//  * A `&T` param of a non-`@[heap]` struct cannot be stored into a struct
//    field outside `unsafe` (stack-escape guard) — the owner pointer is
//    stored `unsafe` and documented at the field.
//  * `ConfigStore.snapshot()` has a `mut` receiver (RwMutex), so calls
//    through the stored `&Scheduler` pointer are `unsafe` — the owner loop
//    thread is the sole mutator while engaged (I1).
// ---------------------------------------------------------------------------

pub enum SchedMode {
	off        // spine not engaged — today's handler-driven path stays in charge
	serial     // owner thread drives steps, one forward per active row (today's forward semantics)
	continuous // owner thread drives full batched mixed-row forward (§I4, behind R-0 gate)
}

pub struct StepCtx {
pub:
	step_index   int       // monotone step counter, loop-owned (feeds x-esv-step-index, seam ruling 1/5)
	sched_mode   SchedMode // I8 gate, snapshot-in-step (I2)
	max_batch    int       // snapshot of cfg.max_batch_size at this boundary
	page_budget  int       // snapshot of free pages at this boundary (admission input, §2)
	waiting_fifo []int     // job ids awaiting admission, FIFO order (§2)
	running_set  []int     // job ids currently admitted/running (§2)
	cfg          config.RuntimeConfig
	has_cfg      bool
	// Admission-handoff carriers (C's bridge, seam ruling 2): AdmissionFn
	// has no user-data parameter and the build does not enable globals, so
	// the loop hands its own per-boundary state through the snapshot it
	// already passes. Owner-thread-only reads (I1). Nil => callee fails
	// open to default_admit.
	adm         &infra.AdmissionAccounting = unsafe { nil }
	sched       &Scheduler           = unsafe { nil }
	forced_sink ForcedSink           = unsafe { nil }
	// loop_ref lets the forced-sink reach loop-side victim bookkeeping
	// (`checkpointed`) — ForcedSink is a plain fn with no receiver. The
	// sink executes synchronously on the owner thread inside the
	// admit_fn call below, so this is still I1-safe. Nil for hand-built
	// contexts (unit probes).
	loop_ref &OwnerLoop = unsafe { nil }
}

// AdmissionFn — seam ruling 2: pure snapshot -> admitted job ids. Called once
// per step boundary by the loop before row-building. Fail-open semantics
// (admit what fits, never starve past W) live in the callee (Junior
// Engineer C's module). Default below is a max_batch-capped FIFO so the
// spine is behavior-neutral before C's page-budget preflight integrates.
pub type AdmissionFn = fn (ctx &StepCtx) []int

// ForcedSink — the loop's §2 preemption hook. `adm.admit` may return ids
// forced past the page budget by the I5 starvation bound; the loop hands
// them here at the same boundary (contract §2: the loop executes eviction,
// admission only flags the debt). Default sink is a no-op; the http.v
// integration wires it to preempt_job against the newest non-checkpointed
// victim.
pub type ForcedSink = fn (forced []int, ctx &StepCtx)

pub enum CmdKind {
	submit
	cancel
	preempt
	barrier
	control_job
	shutdown
}

pub enum ControlJobKind {
	prefill_prefix
	hibernate
}

pub struct ControlJob {
pub:
	kind          ControlJobKind
	prefix_tokens []u32
	prefix_hash   u64
}

pub struct ControlJobResult {
pub:
	ok             bool
	kind           ControlJobKind
	active_jobs    int
	flushed_items  int
	prefilled_toks int
	detail         string
}

// mode_str — StepCtx.sched_mode as the string C's admission module reads
// ('serial' | 'continuous'; 'off' never reaches an admit call).
pub fn (m SchedMode) mode_str() string {
	return match m {
		.off { 'off' }
		.serial { 'serial' }
		.continuous { 'continuous' }
	}
}

// OwnerCmd — the only way into scheduler state for non-owner threads.
pub struct OwnerCmd {
pub:
	kind        CmdKind
	req         SubmitReq            // .submit payload
	job_id      int                  // .cancel / .preempt target
	ack         chan int             // reply: job id (negative = rejected)
	out_slot    chan chan StepOutput // loop sends the created out-channel here (handler awaits it before receiving frames)
	work        ?fn ()               // .barrier synchronous callback executed on owner thread
	done        chan bool            // .barrier completion signal
	ctrl_job    ControlJob           // .control_job inline non-draining job
	ctrl_result chan ControlJobResult
	deadline_ms i64 // legacy unix ms deadline; anchored to monotonic clock; 0 = no deadline
	deadline_ns i64 // monotonic deadline (time.sys_mono_now() domain); 0 = unset
}

@[heap]
pub struct OwnerLoop {
mut:
	inbox              chan OwnerCmd
	stopped            chan bool
	alive              bool
	started            bool
	stop_sent          i64 // atomic: 1 once stop() has enqueued .shutdown
	shutdown_requested i64 // atomic: 1 once stop() requests shutdown (independent of inbox capacity)
	closed_flag        i64 // atomic: 1 once shutdown begins or inbox is closed
	mode               SchedMode
	step_no            i64 // atomic counter
	admit_fn           AdmissionFn = unsafe { nil } // always set by new_owner_loop; nil default satisfies the fn-field notice
	// §2 preemption hook, handed to the admission callee per boundary
	// (C's bridge calls it when admit() flags forced admits past the page
	// budget). nil => the debt is recorded loop-side only; http.v wires
	// preempt_job here.
	forced_sink ForcedSink = unsafe { nil }
	on_retire   ?fn (int)
	// job_id -> out-channel. Owner-thread-only access (I1); no lock needed.
	outs map[int]chan StepOutput
	// waiting FIFO (§2): ids submitted but not yet admitted.
	waiting []int
	// Queueing spine (§2 deferred admit): the loop reserves a job id at
	// submit time and holds the request HERE until the row's admission
	// boundary executes it (submit_request_at). Saturated lanes therefore
	// queue — they are never rejected by the transport-layer batch cap
	// (concurrent-drop regression class). Owner-thread-only (I1); every
	// exit path (admit-time failure, cancel, shutdown sweep) deletes.
pub mut:
	pending map[int]SubmitReq
mut:
	// §2 preemption discipline: a job may be preempted once before it is
	// checkpointed; the sink tracks victims here so "newest NON-YET-
	// checkpointed victim" never double-steals one row. Owner-thread-only
	// (I1), cleared when a victim finishes or is cancelled (retire points).
	checkpointed map[int]bool
	// unresolved §2 debt: forced admits with no eligible victim left at
	// their boundary (all running rows already checkpointed). Telemetry
	// for the T-F starvation torture; expected 0 under sane budgets.
	forced_debt i64 // atomic counter
	// admission accounting (I5 starvation ages) — loop-owned, one instance
	// per loop (C's seam: retire() is called wherever an out-channel is
	// closed+deleted so ages never leak across job-id reuse). Admission-
	// v types live in this same module (scheduler), so unqualified.
	adm                      &infra.AdmissionAccounting = unsafe { nil }
	ecu                      sys.AdaptiveEcu
	nvml                     sys.NvmlProbe
	nvml_cache_mu            sync.Mutex
	nvml_cached_sample       sys.NvmlSample
	nvml_cached_ram_avail    u64
	nvml_cached_ram_total    u64
	nvml_refresh_inflight    bool
	nvml_sampler_started     bool
	nvml_sampler_stop        chan bool
	nvml_sampler_done        chan bool
	nvml_sampler_interval_ms i64 = 2000
	ecu_last_action          sys.EcuAction
	// Double-buffered overlap scheduler (D8-01) and pre-admission cancel set (D8-04).
	overlap             infra.OverlapScheduler
	last_host_launch_ns i64
	last_step_dur_ns    i64
	last_lead_ns        i64
	cancelled_wait      map[int]bool
	// Idempotent Receiver (Vernon 2015, Ch. 9, p. 383): tracks bounded retired job ids
	// so duplicate cancel/preempt/retire signals are strict no-ops without unbounded growth.
	retired_jobs       map[int]bool
	retired_order      []int
	inbox_mu           sync.Mutex
	dropped_full_total i64 // atomic counter
	ctrl_jobs_total    i64 // atomic counter
	// Reusable per-tick scratch buffers to avoid heap allocations on the hot path.
	running_buf        []int
	stage_pre_buf      []int
	stage_dec_buf      []int
	expired_buf        []int
	clock_anchor       MonotonicClockAnchor
	timeout_tree       OwnerTimeoutTree
	budget             OwnerBudgetState
	turn_ctrl          TurnSuspensionState
	active_jobs_gauge  infra.GaugeGuard
	admitted_total     infra.LockFreeCounter
	kv_hwm             infra.HighWaterMarkTracker
	step_rtt           infra.Rfc6298RttEstimator
	stats_ch           infra.CowStatsChannel
	proc_id            infra.ProcIdentity
	expired_jobs_total i64 // atomic counter
	// unsafe: `sched` points at the Scheduler owned by the server thread
	// (http.v keeps it alive for the loop's whole lifetime — the loop is
	// stopped before teardown). V 0.5.3's stack-escape guard rejects storing
	// a `&Scheduler` param without `@[heap]` on Scheduler; marking Scheduler
	// `@[heap]` changes codegen for every local Scheduler binding
	// (http.v:136, truth.v:433/492) and is LA's ABI seam (§I4 core-file
	// discipline), so the escape is localized here instead.
pub mut:
	sched &Scheduler = unsafe { &Scheduler(0) }
}

// Default admission: FIFO up to max_batch. Mirrors today's intake closely
// enough to be behavior-neutral before C's page-budget preflight lands.
pub fn default_admit(ctx &StepCtx) []int {
	mut out := []int{}
	for id in ctx.waiting_fifo {
		if out.len >= ctx.max_batch {
			break
		}
		out << id
	}
	return out
}

pub fn new_owner_loop(sched &Scheduler, mode SchedMode) &OwnerLoop {
	// V 0.5.3 codegen note: `&T(expr_returning_T)` emits an invalid C cast
	// (works only with a struct literal); bind heap values via literal
	// locals and assign fields after construction.
	mut aa := &infra.AdmissionAccounting{}
	aa.last_eligible_step = infra.new_admission_accounting().last_eligible_step
	aa.forced_count = infra.new_admission_accounting().forced_count
	mut o := &OwnerLoop{}
	o.adm = aa
	// Command plane is bounded-buffered (T-A′ storm finding, 2026-12-09):
	// with a rendezvous inbox, a lane issuing cancel() between frames
	// deadlocked against the owner's step-5 frame push into that lane's
	// out-channel (lane parks on inbox send, owner parks on frame send —
	// cross-cycle, permanent). Capacity is the overload bound: deeper
	// bursts apply honest backpressure (sender waits), never drop.
	o.inbox = chan OwnerCmd{cap: 1024}
	o.stopped = chan bool{cap: 1}
	o.nvml_sampler_stop = chan bool{cap: 1}
	o.nvml_sampler_done = chan bool{cap: 1}
	o.nvml_sampler_interval_ms = 2000
	o.outs = map[int]chan StepOutput{}
	o.waiting = []int{}
	o.pending = map[int]SubmitReq{}
	o.checkpointed = map[int]bool{}
	o.cancelled_wait = map[int]bool{}
	o.retired_jobs = map[int]bool{}
	o.retired_order = []int{}
	o.expired_buf = []int{}
	o.clock_anchor = new_monotonic_clock_anchor_at(time.now().unix_milli(), time.sys_mono_now())
	o.timeout_tree = new_owner_timeout_tree(64)
	o.budget = new_owner_budget_state(OwnerBudgetConfig{})
	o.turn_ctrl = new_turn_suspension_state()
	o.init_resilience()
	o.overlap = infra.new_overlap_scheduler()
	o.mode = mode
	// R-3 integration (launch cut §2/1.4(c)): the spine admits through C's
	// page-budget preflight bridge. my_admission fails open to default_admit
	// when unwired, and the whole OwnerLoop is only constructed behind
	// ESV_SCHED_OWNER=1 at the http.v seam (§7.2), so toggle-off default is
	// untouched. Sink enforces the §2 victim law (newest non-checkpointed).
	o.set_admission_fn(my_admission)
	o.forced_sink = default_forced_sink
	o.sched = unsafe { sched }
	return o
}

// default_forced_sink — §2 preemption-debt executor. Each id in `forced`
// was admitted only because the I5 starvation bound expired, possibly past
// the page budget; the debt is paid by preempting the NEWEST NOT-YET-
// CHECKPOINTED running victims (contract §2 / preempt_job law), one steal
// per victim (OwnerLoop.checkpointed). Any residue — no eligible victim
// left — is recorded as forced_debt telemetry for the T-F torture rather
// than silently dropped. Runs synchronously on the owner thread inside the
// admit call, so unchecked mutation of loop state is I1-safe.
fn default_forced_sink(forced []int, ctx &StepCtx) {
	mut lp := unsafe { ctx.loop_ref }
	sched := unsafe { ctx.sched }
	if lp == unsafe { nil } || sched == unsafe { nil } {
		return
	}
	// Compute total page deficit for forced admits so we preempt enough victims
	// to cover need - budget pages.
	mut page_size := 256
	if unsafe { sched.pt != nil } {
		page_size = unsafe { sched.pt.page_size }
	}
	dw := draft_width_ceiling(ctx, sched)
	mut total_need := 0
	for fid in forced {
		if req := lp.pending[fid] {
			if req.reserved_pages > 0 {
				total_need += req.reserved_pages
			} else {
				total_need += infra.worst_case_pages(req.prompt_tokens.len, req.max_new_tokens, dw,
					page_size)
			}
		} else {
			total_need += 1
		}
	}
	mut deficit_pages := total_need - ctx.page_budget
	if deficit_pages < forced.len {
		deficit_pages = forced.len
	}
	mut freed_pages := 0
	for i := ctx.running_set.len - 1; i >= 0 && freed_pages < deficit_pages; i-- {
		victim := ctx.running_set[i]
		if victim in forced || lp.checkpointed[victim] {
			continue
		}
		mut victim_pages := 1
		for j in unsafe { sched.jobs } {
			if j.id == victim {
				if j.page_ids.len > victim_pages {
					victim_pages = j.page_ids.len
				}
				break
			}
		}
		unsafe { sched.preempt_job(victim) } or { continue }
		lp.checkpointed[victim] = true
		freed_pages += victim_pages
		// Preempted victim is removed from sched.jobs; emit explicit frame and retire channel cleanly.
		if ch := lp.outs[victim] {
			lp.send_frame_nonblocking(ch, &StepOutput{
				job_id:        victim
				finished:      true
				finish_reason: 'preempted'
				error_msg:     'job preempted by forced admission'
			})
		}
		lp.retire_job_channel(victim)
	}
	if freed_pages < deficit_pages {
		stdatomic.add_i64(&lp.forced_debt, deficit_pages - freed_pages)
	}
}

// preemption_debt exposes unresolved §2 page debt (T-F assertion hook).
pub fn (o &OwnerLoop) preemption_debt() int {
	return int(stdatomic.load_i64(&o.forced_debt))
}

pub fn (mut o OwnerLoop) set_admission_fn(f AdmissionFn) {
	o.admit_fn = f
}

pub fn (mut o OwnerLoop) set_on_retire(cb fn (int)) {
	o.on_retire = cb
}

pub fn (o &OwnerLoop) sched_mode() SchedMode {
	return o.mode
}

pub fn (o &OwnerLoop) step_index() int {
	return int(stdatomic.load_i64(&o.step_no))
}

pub fn (o &OwnerLoop) overlap_stats() infra.OverlapStats {
	return o.overlap.stats()
}

pub fn (o &OwnerLoop) control_jobs_executed() int {
	return int(stdatomic.load_i64(&o.ctrl_jobs_total))
}

// submit_control_job executes an inline non-draining control job
// (PrefillPrefix or Hibernate) at the next owner-loop boundary without
// draining or cancelling active decode lanes.
pub fn (mut o OwnerLoop) submit_control_job(job ControlJob) !ControlJobResult {
	if !o.started || o.is_closed() {
		return o.exec_control_job_inline(job)
	}
	res_ch := chan ControlJobResult{cap: 1}
	if !o.send_cmd_if_open(&OwnerCmd{
		kind:        .control_job
		ctrl_job:    job
		ctrl_result: res_ch
	}) {
		return o.exec_control_job_inline(job)
	}
	res := <-res_ch or { return error('owner loop closed before control job completed') }
	return res
}

fn (mut o OwnerLoop) exec_control_job_inline(job ControlJob) ControlJobResult {
	active := unsafe { o.sched.jobs.len }
	mut flushed := 0
	mut prefilled := 0
	mut detail := ''
	match job.kind {
		.prefill_prefix {
			prefilled = job.prefix_tokens.len
			if prefilled > 0 && unsafe { o.sched.store != nil } {
				unsafe { o.sched.store.ingest_sequence(job.prefix_tokens) }
			}
			detail = 'prefill_prefix_inline_non_draining'
		}
		.hibernate {
			flushed = unsafe { o.sched.flush_pending_disk_persistence(0) }
			unsafe {
				o.sched.check_runtime_subsystems(0) or {
					eprintln('[owner_loop] WARN: runtime subsystem check failed: ${err.msg()}')
				}
			}
			detail = 'hibernate_inline_non_draining'
		}
	}
	stdatomic.add_i64(&o.ctrl_jobs_total, 1)
	return ControlJobResult{
		ok:             true
		kind:           job.kind
		active_jobs:    active
		flushed_items:  flushed
		prefilled_toks: prefilled
		detail:         detail
	}
}

fn (o &OwnerLoop) is_closed() bool {
	return stdatomic.load_i64(&o.closed_flag) != 0
}

// send_cmd_if_open guards the is_closed() check and inbox send under inbox_mu
// to prevent send-after-close panics without holding inbox_mu while blocked on
// a full inbox channel (avoiding deadlock with shutdown).
fn (mut o OwnerLoop) send_cmd_if_open(cmd &OwnerCmd) bool {
	for {
		o.inbox_mu.@lock()
		if o.is_closed() {
			o.inbox_mu.unlock()
			return false
		}
		select {
			o.inbox <- *cmd {
				o.inbox_mu.unlock()
				return true
			}
			else {
			}
		}
		o.inbox_mu.unlock()
		sys.sched_yield()
	}
	return false
}

// run_barrier executes `work` synchronously on the owner thread at a step
// boundary, eliminating data races for admin/metrics/snapshot/kv endpoints.
pub fn (mut o OwnerLoop) run_barrier(work fn ()) {
	if !o.started || o.is_closed() {
		work()
		return
	}
	done := chan bool{cap: 1}
	cmd := OwnerCmd{
		kind: .barrier
		work: work
		done: done
	}
	if !o.send_cmd_if_open(&cmd) {
		work()
		return
	}
	_ = <-done
}

fn (mut o OwnerLoop) stop_nvml_sampler(max_wait_ns i64) {
	o.nvml_cache_mu.@lock()
	was_started := o.nvml_sampler_started
	o.nvml_cache_mu.unlock()
	if !was_started {
		return
	}
	select {
		o.nvml_sampler_stop <- true {
		}
		else {
		}
	}
	wait_ns := if max_wait_ns > 0 { max_wait_ns } else { 250 * i64(time.millisecond) }
	select {
		_ := <-o.nvml_sampler_done {
		}
		wait_ns {
		}
	}
}

fn (mut o OwnerLoop) close_nvml_bounded(max_wait_ns i64) bool {
	o.stop_nvml_sampler(max_wait_ns)
	deadline := time.sys_mono_now() + max_wait_ns
	for {
		o.nvml_cache_mu.@lock()
		inflight := o.nvml_refresh_inflight
		o.nvml_cache_mu.unlock()
		if !inflight {
			o.nvml.close()
			return true
		}
		if time.sys_mono_now() >= deadline {
			eprintln('[owner_loop] WARN: skipping blocking nvml.close() on shutdown; async refresh still inflight')
			return false
		}
		time.sleep(2 * time.millisecond)
	}
	return false
}

// nvml_sampler_loop is the single persistent background telemetry sampler
// started once by OwnerLoop.start() and stopped cleanly on shutdown. It samples
// NVML + host RAM at >= 2000 ms intervals, eliminating per-step pthread churn.
fn (mut o OwnerLoop) nvml_sampler_loop() {
	defer {
		o.nvml_cache_mu.@lock()
		o.nvml_refresh_inflight = false
		o.nvml_sampler_started = false
		o.nvml_cache_mu.unlock()
		o.nvml_sampler_done.close()
	}
	for !o.is_closed() && stdatomic.load_i64(&o.shutdown_requested) == 0 {
		o.nvml_cache_mu.@lock()
		o.nvml_refresh_inflight = true
		o.nvml_cache_mu.unlock()

		fresh := o.nvml.sample()
		hw := cuda.probe_hardware_resources('/')

		o.nvml_cache_mu.@lock()
		o.nvml_cached_sample = fresh
		if hw.meminfo_ok {
			o.nvml_cached_ram_avail = hw.host_ram_available_bytes
			o.nvml_cached_ram_total = hw.host_ram_total_bytes
		}
		o.nvml_refresh_inflight = false
		interval_ms := if o.nvml_sampler_interval_ms >= 2000 {
			o.nvml_sampler_interval_ms
		} else {
			2000
		}
		o.nvml_cache_mu.unlock()

		wait_ns := interval_ms * i64(time.millisecond)
		select {
			_ := <-o.nvml_sampler_stop {
				break
			}
			wait_ns {
			}
		}
	}
}

fn (mut o OwnerLoop) start_nvml_sampler() {
	o.nvml_cache_mu.@lock()
	if o.nvml_sampler_started || o.is_closed() {
		o.nvml_cache_mu.unlock()
		return
	}
	o.nvml_sampler_started = true
	o.nvml_cache_mu.unlock()
	go o.nvml_sampler_loop()
}

// read_nvml_sample_cached returns the latest cached NVML sample without
// blocking or spawning OS threads on the owner-loop hot path.
pub fn (mut o OwnerLoop) read_nvml_sample_cached() sys.NvmlSample {
	o.nvml_cache_mu.@lock()
	samp := o.nvml_cached_sample
	o.nvml_cache_mu.unlock()
	return samp
}

fn (mut o OwnerLoop) read_host_ram_cached() (u64, u64) {
	o.nvml_cache_mu.@lock()
	avail := o.nvml_cached_ram_avail
	total := o.nvml_cached_ram_total
	o.nvml_cache_mu.unlock()
	return avail, total
}

// start spawns the owner thread. Call exactly once, behind the
// ESV_SCHED_OWNER toggle at the http.v seam. The loop thread is the sole
// mutator of `sched` from this point on (I1).
pub fn (mut o OwnerLoop) start() {
	if o.started {
		return
	}
	stdatomic.store_i64(&o.stop_sent, 0)
	stdatomic.store_i64(&o.shutdown_requested, 0)
	stdatomic.store_i64(&o.closed_flag, 0)
	o.started = true
	o.alive = true
	o.verify_resilience_identity()
	o.register_nvml_sampler_spawn()
	o.start_nvml_sampler()
	go o.run()
}

// stop asks the loop to retire (finishes the in-flight step, closes every
// live out-channel so handlers unblock) and waits for the owner goroutine
// to finish teardown before returning.
pub fn (mut o OwnerLoop) stop() {
	if !o.started {
		return
	}
	stdatomic.store_i64(&o.shutdown_requested, 1)
	first := stdatomic.add_i64(&o.stop_sent, 1) == 1
	deadline := time.sys_mono_now() + 10 * i64(time.second)
	mut stopped := false
	for !stopped {
		if first && !o.is_closed() {
			o.inbox_mu.@lock()
			if !o.is_closed() {
				select {
					o.inbox <- OwnerCmd{
						kind: .shutdown
					} {
					}
					else {
					}
				}
			}
			o.inbox_mu.unlock()
		}
		select {
			_ := <-o.stopped {
				stopped = true
			}
			2 * time.millisecond {
				if time.sys_mono_now() >= deadline {
					eprintln('[owner_loop] WARN: stop() timed out waiting for owner loop teardown')
					break
				}
			}
		}
	}
	if !stopped {
		return
	}
	if res := o.submit_control_job(ControlJob{ kind: .hibernate }) {
		if !res.ok {
			eprintln('[owner_loop] WARN: hibernate control job failed on stop: ${res.detail}')
		}
	} else {
		eprintln('[owner_loop] WARN: submit_control_job failed on stop: ${err.msg()}')
	}
}

// OwnerSubmitAck — submit_ack()'s out-channel plus the loop-assigned job id.
pub struct OwnerSubmitAck {
pub:
	ch     chan StepOutput
	job_id int
}

// submit_ack posts a request and returns both the created per-job out-channel
// and the loop-assigned job id (slot-first receive order; reject path drains the ack).
// Handler-side half of the §7.2 split: no scheduler mutation happens here.
// submit_ack_with_deadline posts a request carrying a monotonic deadline_ns
// (0 = no deadline) so OwnerTimeoutTree schedules and enforces expiry live.
pub fn (mut o OwnerLoop) submit_ack_with_deadline(req SubmitReq, deadline_ns i64) !OwnerSubmitAck {
	if o.is_closed() {
		return error('owner loop is closed')
	}
	ack := chan int{}
	slot := chan chan StepOutput{}
	if !o.send_cmd_if_open(&OwnerCmd{
		kind:        .submit
		req:         req
		ack:         ack
		out_slot:    slot
		deadline_ns: deadline_ns
	}) {
		return error('owner loop is closed')
	}
	ch := <-slot or {
		_ = <-ack
		return error('scheduler rejected submit (unknown/cap/fault)')
	}
	jid := <-ack or {
		return error('owner loop closed before acking submit')
	}
	return OwnerSubmitAck{ ch: ch, job_id: jid }
}

pub fn (mut o OwnerLoop) submit_ack(req SubmitReq) !OwnerSubmitAck {
	return o.submit_ack_with_deadline(req, 0)
}

pub fn (o &OwnerLoop) active_timeouts() int {
	return o.timeout_tree.active
}

pub fn (mut o OwnerLoop) cancel(job_id int) {
	if !o.send_cmd_if_open(&OwnerCmd{ kind: .cancel, job_id: job_id }) {
		return
	}
}

pub fn (mut o OwnerLoop) preempt(job_id int) {
	if !o.send_cmd_if_open(&OwnerCmd{ kind: .preempt, job_id: job_id }) {
		return
	}
}

// is_cmd_expired_at compares a command deadline against now_mono_ns in the
// monotonic domain using the provided clock anchor for legacy deadline_ms.
fn is_cmd_expired_at(cmd &OwnerCmd, mut anchor MonotonicClockAnchor, now_mono_ns i64) bool {
	dl_ns := anchor.resolve_deadline_ns(cmd.deadline_ns, cmd.deadline_ms, now_mono_ns)
	return dl_ns > 0 && now_mono_ns > dl_ns
}

fn (mut o OwnerLoop) is_cmd_expired_mono(cmd &OwnerCmd, now_mono_ns i64) bool {
	return is_cmd_expired_at(cmd, mut o.clock_anchor, now_mono_ns)
}

fn (mut o OwnerLoop) expire_due_jobs(now_mono_ns i64) {
	if o.timeout_tree.active == 0 {
		return
	}
	n := o.timeout_tree.pop_expired(now_mono_ns, mut o.expired_buf)
	for i := 0; i < n; i++ {
		jid := o.expired_buf[i]
		if jid in o.retired_jobs {
			continue
		}
		stdatomic.add_i64(&o.expired_jobs_total, 1)
		if jid in o.pending {
			o.cancelled_wait[jid] = true
			o.pending.delete(jid)
			o.waiting = infra.prune_cancelled_waiting(o.waiting, o.cancelled_wait)
			o.cancelled_wait.delete(jid)
		} else if !unsafe { o.sched.cancel_request(jid) } {
			eprintln('[scheduler] cancel_request missed jid=${jid}')
		}
		if ch := o.outs[jid] {
			fr := StepOutput{
				job_id:        jid
				finished:      true
				finish_reason: 'expired'
				error_msg:     'monotonic deadline expired'
			}
			if !o.send_frame_nonblocking(ch, &fr) {
				eprintln('[scheduler] send_frame_nonblocking dropped jid=${jid}')
			}
		}
		o.retire_job_channel(jid)
	}
}

// retire_job_channel is strictly idempotent (Idempotent Receiver, Vernon 2015,
// Ch. 9, p. 383): duplicate retire signals for the same jid are no-ops and
// never double-close channels, double-retire admission state, or double-fire
// on_retire callbacks.
const max_retired_jobs = 8192

fn (mut o OwnerLoop) retire_job_channel(jid int) {
	if jid in o.retired_jobs {
		return
	}
	if o.retired_jobs.len >= max_retired_jobs && o.retired_order.len > 0 {
		oldest := o.retired_order[0]
		o.retired_order.delete(0)
		o.retired_jobs.delete(oldest)
		o.turn_ctrl.job_turns.delete(oldest)
		o.turn_ctrl.suspended_jobs.delete(oldest)
	}
	o.retired_jobs[jid] = true
	o.retired_order << jid
	tc := o.timeout_tree.cancel(jid)
	cs := o.turn_ctrl.cleanup_pending_spawns(jid)
	if cs > 0 {
		eprintln('[scheduler] retire jid=${jid} timer=${tc} spawns=${cs}')
	}
	was_pending := jid in o.pending
	mut had_state := false
	mut had_outs := false
	if ch := o.outs[jid] {
		ch.close()
		o.outs.delete(jid)
		had_state = true
		had_outs = true
	}
	if had_outs && !was_pending {
		o.record_resilience_retire()
	}
	if jid in o.pending {
		o.pending.delete(jid)
		had_state = true
	}
	if jid in o.checkpointed {
		o.checkpointed.delete(jid)
		had_state = true
	}
	mut aa := unsafe { o.adm }
	if aa != unsafe { nil } {
		aa.retire(jid)
	}
	if had_state {
		if cb := o.on_retire {
			cb(jid)
		}
	}
}

// send_frame_nonblocking delivers a frame without ever wedging the owner loop.
// If the consumer channel is full (stalled consumer), the job is cancelled and
// retired cleanly.
fn (mut o OwnerLoop) send_frame_nonblocking(ch chan StepOutput, fr &StepOutput) bool {
	mut sent := false
	select {
		ch <- *fr {
			sent = true
		}
		else {
			sent = false
		}
	}
	if !sent {
		stdatomic.add_i64(&o.dropped_full_total, 1)
		eprintln('[owner_loop] WARN: consumer channel full for job=${fr.job_id}; cancelling and retiring')
		unsafe { o.sched.cancel_request(fr.job_id) }
		o.retire_job_channel(fr.job_id)
	}
	return sent
}

// run — the owner loop. ONE thread executes every scheduler mutation.
fn (mut o OwnerLoop) run() {
	defer {
		unsafe {
			o.sched.clear_forward_fn()
			o.sched.clear_forward_batch_fn()
		}
		o.stopped.close()
	}
	mut actually_admitted := []int{}
	for o.alive {
		if stdatomic.load_i64(&o.shutdown_requested) > 0 || stdatomic.load_i64(&o.stop_sent) > 0 {
			o.alive = false
			break
		}
		iter_start_ns := time.sys_mono_now()
		o.budget.begin_iteration()
		o.expire_due_jobs(iter_start_ns)
		if o.turn_ctrl.drain_due_retries(iter_start_ns) < 0 {
			eprintln('[scheduler] drain_due_retries fault')
		}
		// 1. Drain inbox: apply every pending handler command before the
		//    next step boundary.
		drained := o.drain_inbox()
		if !o.alive {
			break
		}
		if !drained && o.pending.len == 0 && unsafe { o.sched.jobs.len == 0 } {
			if unsafe { o.sched.pending_disk_persists.len > 0 } {
				unsafe { o.sched.flush_pending_disk_persistence(1) }
				continue
			}
			if stdatomic.load_i64(&o.shutdown_requested) > 0
				|| stdatomic.load_i64(&o.stop_sent) > 0 {
				o.alive = false
				break
			}
			// Idle: block on inbox receive, waking early for the nearest timeout_tree deadline.
			wait_start_ns := time.sys_mono_now()
			next_dl := o.timeout_tree.next_deadline_ns()
			mut cmd := OwnerCmd{}
			mut got_cmd := false
			if next_dl > 0 {
				wait_ns := if next_dl > wait_start_ns { next_dl - wait_start_ns } else { i64(1) }
				select {
					c := <-o.inbox {
						cmd = c
						got_cmd = true
					}
					wait_ns {
						o.expire_due_jobs(time.sys_mono_now())
						continue
					}
				}
			} else {
				cmd = <-o.inbox or {
					o.alive = false
					break
				}
				got_cmd = true
			}
			if !got_cmd {
				continue
			}
			o.budget.record_blocked((time.sys_mono_now() - wait_start_ns) / 1_000)
			if cmd.kind == .shutdown {
				o.alive = false
				break
			}
			o.handle_cmd(&cmd)
			if cmd.kind == .submit && o.alive {
				mut coalesce_ns := idle_burst_coalesce_ns
				if o.last_lead_ns > 0 && o.last_lead_ns < coalesce_ns {
					coalesce_ns = o.last_lead_ns
				}
				o.coalesce_idle_submit_burst(coalesce_ns)
			}
			continue
		}
		// 2. Snapshot knobs ONCE per step boundary (I2, TTL-cached) + periodic AdaptiveEcu thermal/power evaluation (every 16 steps).
		mut snap_cfg := config.RuntimeConfig{}
		mut has_snap_cfg := false
		mut cs := unsafe { o.sched.cfg_store }
		if cs != unsafe { nil } {
			snap_cfg = o.budget.snapshot_cfg_cached(mut cs, iter_start_ns, false)
			has_snap_cfg = true
		}
		cur_step_pre := stdatomic.load_i64(&o.step_no)
		if cur_step_pre > 0 && (cur_step_pre % 16) == 0 && has_snap_cfg {
			o.ecu.mode = sys.parse_power_mode(snap_cfg.power_mode)
			samp := o.read_nvml_sample_cached()
			if samp.available && samp.temp_c > 0 {
				mut has_pre := false
				for j in unsafe { o.sched.jobs } {
					if j.prompt_left > 0 {
						has_pre = true
						break
					}
				}
				act := o.ecu.evaluate(samp.temp_c, snap_cfg.max_batch_size, has_pre)
				o.ecu_last_action = act
				unsafe {
					o.sched.ecu_chunk_scale = act.chunk_size_scale
					o.sched.ecu_max_batch = if act.throttle_level > 0 {
						act.target_max_batch
					} else {
						0
					}
				}
			}
		}
		// 2b. Pre-admission cancel pruning (D8-04) and late-commit overlap pacing
		// before building StepCtx.
		if o.last_step_dur_ns > 0 && o.waiting.len == 0 && unsafe { o.sched.jobs.len > 0 } {
			rem_ns := o.last_step_dur_ns - o.last_lead_ns
			if o.overlap.can_late_commit_prompt(rem_ns, o.last_host_launch_ns, o.last_step_dur_ns) {
				if o.drain_inbox() && !o.alive {
					break
				}
				if !o.alive {
					break
				}
			}
		}
		if o.cancelled_wait.len > 0 {
			o.waiting = infra.prune_cancelled_waiting(o.waiting, o.cancelled_wait)
			for cid, _ in o.cancelled_wait {
				o.pending.delete(cid)
			}
			o.cancelled_wait.clear()
		}
		ctx := o.build_step_ctx_with_cfg(&snap_cfg, has_snap_cfg)
		// 3. Admission at the step boundary (§2 seam).
		admitted := o.admit_fn(&ctx)
		if admitted.len > 0 {
			actually_admitted.clear()
			mut adm_ptr := unsafe { o.adm }
			for pid in admitted {
				if pid !in o.pending {
					continue
				}
				if unsafe { o.sched.recovery.is_job_quarantined(pid) } {
					unsafe { o.sched.recovery.clear_job_fault(pid) }
				}
				unsafe { o.sched.submit_request_at_with_cfg(o.pending[pid], pid, false, ctx.cfg) } or {
					// Transient KV page OOM at boundary: re-queue instead of permanently killing the job.
					if err is KvOutOfPagesError {
						break
					}
					if ch := o.outs[pid] {
						fr := StepOutput{
							job_id:        pid
							finished:      true
							finish_reason: 'error'
							error_msg:     'admit-time submit failed: ${err.msg()}'
						}
						if o.send_frame_nonblocking(ch, &fr) {
							o.retire_job_channel(pid)
						}
					} else {
						o.retire_job_channel(pid)
					}
					o.pending.delete(pid)
					actually_admitted << pid
					continue
				}
				if adm_ptr != unsafe { nil } {
					adm_ptr.last_eligible_step.delete(pid)
				}
				o.pending.delete(pid)
				o.record_resilience_admit()
				actually_admitted << pid
			}
			if actually_admitted.len > 0 {
				o.waiting = o.waiting.filter(it !in actually_admitted)
			}
		}
		// 3b. Double-buffered OverlapScheduler stage (D8-01) into inactive BufferSlot A/B.
		t_stage_start := time.sys_mono_now()
		o.stage_pre_buf.clear()
		o.stage_dec_buf.clear()
		for j in unsafe { o.sched.jobs } {
			if j.cancelled || j.faulted || j.finished {
				continue
			}
			if j.prompt_left > 0 {
				o.stage_pre_buf << j.id
			} else if j.is_generating {
				o.stage_dec_buf << j.id
			}
		}
		acc_rate := if unsafe { o.sched.acc_w > 0 } {
			f64(unsafe { o.sched.acc_a }) / f64(unsafe { o.sched.acc_w })
		} else {
			0.5
		}
		if o.overlap.prepare_next(ctx.step_index, o.stage_pre_buf, o.stage_dec_buf,
			draft_width_ceiling(&ctx, unsafe { o.sched }), ctx.cfg.mtp_draft_tokens > 0, acc_rate).step_index < 0 {
			eprintln('[scheduler] overlap prepare_next invalid step=${ctx.step_index}')
		}
		t_step_start := time.sys_mono_now()
		// 4. Drive exactly one step using the boundary's single config snapshot.
		outs := unsafe { o.sched.step_batch_with_cfg(&ctx.cfg) } or {
			step_err := err.msg()
			eprintln('[owner_loop] FATAL: step_batch_with_cfg failed at step=${o.step_index()}: ${step_err}')
			mut fault_outs := []StepOutput{}
			mut live_jids := []int{}
			for j in unsafe { o.sched.jobs } {
				if !j.finished && !j.cancelled && !j.faulted {
					live_jids << j.id
				}
			}
			for jid in live_jids {
				idx := unsafe { o.sched.find_job_idx(jid) }
				if idx >= 0 {
					fault_outs << unsafe { o.sched.fault_job(idx, 'step_batch_error', step_err, 0) }
				}
			}
			fault_outs
		}
		t_step_end := time.sys_mono_now()
		host_launch_ns := t_step_start - t_stage_start
		step_dur_ns := t_step_end - t_step_start
		overrun := !o.overlap.can_late_commit_prompt(step_dur_ns, host_launch_ns, step_dur_ns)
		o.last_host_launch_ns = host_launch_ns
		o.last_step_dur_ns = step_dur_ns
		o.last_lead_ns = o.overlap.observe_step_timing(host_launch_ns, step_dur_ns, overrun)
		if o.overlap.commit_and_swap().step_index < 0 {
			eprintln('[scheduler] overlap commit_and_swap invalid')
		}
		unsafe {
			o.sched.overlap = o.overlap
		}
		// 5. Distribute frames non-blockingly to per-job out-channels; retire
		//    finished jobs (owner-side close, I3).
		cur_step := o.step_index()
		for out in outs {
			mut fr := out
			fr.step_index = cur_step
			if ch := o.outs[fr.job_id] {
				if o.send_frame_nonblocking(ch, &fr) && out.finished {
					o.retire_job_channel(out.job_id)
				}
			}
		}
		stdatomic.add_i64(&o.step_no, 1)
		o.budget.consume_us((t_step_end - iter_start_ns) / 1_000)
		pt_res := unsafe { o.sched.pt }
		free_n := o.page_budget_snapshot()
		used_pages := if pt_res != unsafe { nil } && pt_res.pages.len > free_n {
			u64(pt_res.pages.len - free_n)
		} else {
			u64(0)
		}
		o.publish_resilience_stats(step_dur_ns, used_pages)
		// Tail-step fairness: run bounded maintenance work only while spare_us
		// stays above tail_reserve_us.
		mut tail_done := 0
		for unsafe { o.sched.pending_disk_persists.len > 0 } && o.budget.can_run_tail_step(tail_done) {
			t_tail := time.sys_mono_now()
			unsafe { o.sched.flush_pending_disk_persistence(1) }
			tail_done++
			o.budget.tail_steps_run++
			o.budget.consume_us((time.sys_mono_now() - t_tail) / 1_000)
		}
	}
	// Shutdown sequence: mark closed atomically under inbox_mu so no new
	// senders can enqueue while draining remaining buffered inbox commands.
	o.inbox_mu.@lock()
	stdatomic.store_i64(&o.closed_flag, 1)
	o.inbox_mu.unlock()
	mut drain_done := false
	for !drain_done {
		select {
			cmd := <-o.inbox {
				match cmd.kind {
					.submit {
						cmd.out_slot.close()
						cmd.ack <- -1
					}
					.barrier {
						if w := cmd.work {
							w()
						}
						cmd.done <- true
					}
					.control_job {
						cmd.ctrl_result <- o.exec_control_job_inline(cmd.ctrl_job)
					}
					else {}
				}
			}
			else {
				drain_done = true
			}
		}
	}
	// Cancel & release all active jobs in sched.jobs
	mut active_ids := []int{}
	for j in unsafe { o.sched.jobs } {
		active_ids << j.id
	}
	for aid in active_ids {
		unsafe { o.sched.cancel_request(aid) }
	}
	// Retire all live out-channels
	mut out_ids := []int{cap: o.outs.len}
	for jid, _ in o.outs {
		out_ids << jid
	}
	for jid in out_ids {
		o.retire_job_channel(jid)
	}
	o.outs.clear()
	o.pending.clear()
	o.waiting.clear()
	o.checkpointed.clear()
	o.retired_jobs.clear()
	o.retired_order.clear()
	o.timeout_tree.clear()
	o.turn_ctrl.clear_all()
	o.inbox_mu.@lock()
	stdatomic.store_i64(&o.closed_flag, 1)
	o.inbox.close()
	o.inbox_mu.unlock()
	if !o.close_nvml_bounded(250 * i64(time.millisecond)) {
		eprintln('[scheduler] close_nvml_bounded timed out')
	}
}

// drain_inbox consumes inbox until empty (non-blocking select), handling
// each command inline on the owner thread.
fn (mut o OwnerLoop) coalesce_idle_submit_burst(window_ns i64) {
	if window_ns <= 0 {
		return
	}
	deadline := time.sys_mono_now() + window_ns
	for o.alive && time.sys_mono_now() < deadline {
		if stdatomic.load_i64(&o.shutdown_requested) > 0 || stdatomic.load_i64(&o.stop_sent) > 0 {
			o.alive = false
			return
		}
		mut got_cmd := false
		select {
			next_cmd := <-o.inbox {
				got_cmd = true
				if next_cmd.kind == .shutdown {
					o.alive = false
					return
				}
				o.handle_cmd(&next_cmd)
			}
			else {
			}
		}
		if !got_cmd {
			sys.sched_yield()
		}
	}
}

fn (mut o OwnerLoop) drain_inbox() bool {
	mut drained := false
	mut keep_going := true
	for keep_going {
		if stdatomic.load_i64(&o.shutdown_requested) > 0 || stdatomic.load_i64(&o.stop_sent) > 0 {
			o.alive = false
			break
		}
		select {
			cmd := <-o.inbox {
				drained = true
				if cmd.kind == .shutdown {
					o.alive = false
					keep_going = false
				} else {
					o.handle_cmd(&cmd)
				}
			}
			else {
				keep_going = false
			}
		}
	}
	return drained
}

fn (mut o OwnerLoop) handle_cmd(cmd &OwnerCmd) {
	// Message Expiration (Vernon 2015, Ch. 6, p. 219): discard/fail expired
	// commands immediately before KV page reservation or admission.
	now_mono := time.sys_mono_now()
	if cmd.kind != .shutdown && o.is_cmd_expired_mono(cmd, now_mono) {
		match cmd.kind {
			.submit {
				cmd.out_slot.close()
				cmd.ack <- -1
			}
			.barrier {
				cmd.done <- false
			}
			.control_job {
				cmd.ctrl_result <- ControlJobResult{
					ok:     false
					kind:   cmd.ctrl_job.kind
					detail: 'expired'
				}
			}
			else {}
		}
		return
	}
	match cmd.kind {
		.submit {
			// Reject requests whose prompt alone exceeds total KV pool capacity upfront
			// to prevent permanent serial-mode deadlock; clamp over-large default reservations
			// to total pool pages so requests without explicit max_tokens still fit smaller pools.
			pt := unsafe { o.sched.pt }
			mut req_eff := cmd.req
			if pt != unsafe { nil } && pt.pages.len > 0 {
				ps_eff := if pt.page_size > 0 { pt.page_size } else { 256 }
				prompt_pages := (req_eff.prompt_tokens.len + ps_eff - 1) / ps_eff
				if prompt_pages > pt.pages.len {
					cmd.out_slot.close()
					cmd.ack <- -1
					return
				}
				mut clamp_to_pool := req_eff.reserved_pages > pt.pages.len
				if !clamp_to_pool && req_eff.reserved_pages == 0 {
					dw := draft_width_ceiling(&StepCtx{}, unsafe { o.sched })
					est_need := infra.worst_case_pages(req_eff.prompt_tokens.len, req_eff.max_new_tokens,
						dw, ps_eff)
					if est_need > pt.pages.len {
						clamp_to_pool = true
					}
				}
				if clamp_to_pool {
					pool_toks := pt.pages.len * ps_eff
					eff_max_ctx := if req_eff.max_context_tokens == 0
						|| req_eff.max_context_tokens > pool_toks {
						pool_toks
					} else {
						req_eff.max_context_tokens
					}
					req_eff = SubmitReq{
						...req_eff
						reserved_pages:     pt.pages.len
						max_context_tokens: eff_max_ctx
					}
				}
			}
			job_id := unsafe { o.sched.reserve_job_id() }
			o.retired_jobs.delete(job_id)
			if o.turn_ctrl.advance_turn(job_id) == 0 {
				eprintln('[scheduler] advance_turn=0 job=${job_id}')
			}
			if seed_cb := req_eff.on_seed {
				seed_cb(job_id)
			}
			ch := chan StepOutput{cap: 256}
			cmd.out_slot <- ch
			o.outs[job_id] = ch
			o.pending[job_id] = req_eff
			o.waiting << job_id
			dl_ns := o.clock_anchor.resolve_deadline_ns(cmd.deadline_ns, cmd.deadline_ms, now_mono)
			if dl_ns > 0 {
				o.timeout_tree.insert(job_id, dl_ns)
			}
			cmd.ack <- job_id
		}
		.cancel {
			// Idempotent Receiver (Vernon 2015, Ch. 9, p. 383): ignore duplicate
			// cancel for an already-retired job or unknown job_id so sched.jobs,
			// turn maps, and disk flushes are never touched spuriously.
			if cmd.job_id in o.retired_jobs {
				return
			}
			mut known := cmd.job_id in o.pending || cmd.job_id in o.outs
				|| o.turn_ctrl.current_turn(cmd.job_id) > 0
			if !known && unsafe { o.sched != nil } {
				for j in unsafe { o.sched.jobs } {
					if j.id == cmd.job_id {
						known = true
						break
					}
				}
			}
			if !known {
				return
			}
			had_out := cmd.job_id in o.outs
			if !o.suspend_turn(cmd.job_id, none) && had_out {
				eprintln('[scheduler] cancel cmd retired dangling out-channel job=${cmd.job_id}')
			}
		}
		.preempt {
			// Idempotent Receiver (Vernon 2015, Ch. 9, p. 383): ignore duplicate
			// preempt for an already-retired or already-checkpointed job.
			if cmd.job_id in o.retired_jobs || o.checkpointed[cmd.job_id] {
				return
			}
			mut preempted := true
			unsafe { o.sched.preempt_job(cmd.job_id) } or { preempted = false }
			if preempted {
				if ch := o.outs[cmd.job_id] {
					o.send_frame_nonblocking(ch, &StepOutput{
						job_id:        cmd.job_id
						finished:      true
						finish_reason: 'preempted'
						error_msg:     'job preempted'
					})
				}
				o.retire_job_channel(cmd.job_id)
			}
		}
		.barrier {
			o.budget.invalidate_cfg_cache()
			if w := cmd.work {
				w()
			}
			cmd.done <- true
		}
		.control_job {
			o.budget.invalidate_cfg_cache()
			cmd.ctrl_result <- o.exec_control_job_inline(cmd.ctrl_job)
		}
		.shutdown {
			// handled in drain_inbox
		}
	}
}

fn (mut o OwnerLoop) build_step_ctx_with_cfg(cfg &config.RuntimeConfig, has_cfg bool) StepCtx {
	mut max_b := if has_cfg { cfg.max_batch_size } else { 6 }
	o.running_buf.clear()
	for j in unsafe { o.sched.jobs } {
		if !j.finished && !j.cancelled && !j.faulted {
			o.running_buf << j.id
		}
	}
	page_budget := if o.waiting.len > 0 || unsafe { o.sched.dynamic_slots.cfg.enabled } {
		o.page_budget_snapshot()
	} else {
		0
	}
	if has_cfg && cfg.swarm_dynamic_batch_enabled && unsafe { o.sched.dynamic_slots.cfg.enabled } {
		nvml_samp := o.read_nvml_sample_cached()
		ram_avail, ram_total := o.read_host_ram_cached()
		dec := unsafe {
			o.sched.evaluate_dynamic_slots(o.waiting.len, page_budget, nvml_samp, ram_avail,
				ram_total)
		}
		if dec.new_capacity > 0 {
			max_b = dec.new_capacity
		}
	} else if has_cfg && cfg.swarm_dynamic_batch_enabled && o.waiting.len > 0 && page_budget > 0 {
		gdn_cap := unsafe { o.sched.gdn_mgr.max_slots }
		phys_cap := if gdn_cap > max_b { gdn_cap } else { max_b }
		ps := if cfg.page_size > 0 { cfg.page_size } else { 256 }
		mut rem_pages := page_budget
		mut fit_waiting := 0
		for wid in o.waiting {
			mut need := 1
			if req := o.pending[wid] {
				tot := req.prompt_tokens.len + req.max_new_tokens
				need = if tot > 0 { (tot + ps - 1) / ps + 1 } else { 1 }
			}
			if need <= rem_pages {
				rem_pages -= need
				fit_waiting++
			}
		}
		dyn_cap := o.running_buf.len + fit_waiting
		if dyn_cap > max_b {
			max_b = if dyn_cap < phys_cap { dyn_cap } else { phys_cap }
		}
	}
	ecu_cap := unsafe { o.sched.ecu_max_batch }
	if ecu_cap > 0 && ecu_cap < max_b {
		max_b = ecu_cap
	}
	waiting_fifo := if o.waiting.len > 0 { o.waiting.clone() } else { []int{} }
	return StepCtx{
		step_index:   o.step_index()
		sched_mode:   o.sched_mode()
		max_batch:    max_b
		page_budget:  page_budget
		waiting_fifo: waiting_fifo
		running_set:  o.running_buf
		cfg:          *cfg
		has_cfg:      has_cfg
		adm:          o.adm
		sched:        o.sched
		forced_sink:  o.forced_sink
		loop_ref:     unsafe { &o } // default_forced_sink victim bookkeeping
	}
}

fn (mut o OwnerLoop) page_budget_snapshot() int {
	pt := unsafe { o.sched.pt }
	if pt != unsafe { nil } {
		return free_pages_at_boundary_for_sched_with_radix(pt, unsafe { &o.sched.radix_tree },
			unsafe { o.sched.jobs })
	}
	return 0
}
