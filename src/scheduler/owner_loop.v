module scheduler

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
	// Admission-handoff carriers (C's bridge, seam ruling 2): AdmissionFn
	// has no user-data parameter and the build does not enable globals, so
	// the loop hands its own per-boundary state through the snapshot it
	// already passes. Owner-thread-only reads (I1). Nil => callee fails
	// open to default_admit.
	adm         &AdmissionAccounting = unsafe { nil }
	sched       &Scheduler = unsafe { nil }
	forced_sink ForcedSink = unsafe { nil }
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
	shutdown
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
	kind     CmdKind
	req      SubmitReq            // .submit payload
	job_id   int                  // .cancel / .preempt target
	ack      chan int             // reply: job id (negative = rejected)
	out_slot chan chan StepOutput // loop sends the created out-channel here (handler awaits it before receiving frames)
}

@[heap]
pub struct OwnerLoop {
mut:
	inbox    chan OwnerCmd
	alive    bool
	started  bool
	mode     SchedMode
	step_no  int
	admit_fn AdmissionFn = unsafe { nil } // always set by new_owner_loop; nil default satisfies the fn-field notice
	// §2 preemption hook, handed to the admission callee per boundary
	// (C's bridge calls it when admit() flags forced admits past the page
	// budget). nil => the debt is recorded loop-side only; http.v wires
	// preempt_job here.
	forced_sink ForcedSink = unsafe { nil }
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
	pending map[int]SubmitReq
	// §2 preemption discipline: a job may be preempted once before it is
	// checkpointed; the sink tracks victims here so "newest NON-YET-
	// checkpointed victim" never double-steals one row. Owner-thread-only
	// (I1), cleared when a victim finishes or is cancelled (retire points).
	checkpointed map[int]bool
	// unresolved §2 debt: forced admits with no eligible victim left at
	// their boundary (all running rows already checkpointed). Telemetry
	// for the T-F starvation torture; expected 0 under sane budgets.
	forced_debt int
	// admission accounting (I5 starvation ages) — loop-owned, one instance
	// per loop (C's seam: retire() is called wherever an out-channel is
	// closed+deleted so ages never leak across job-id reuse). Admission-
	// v types live in this same module (scheduler), so unqualified.
	adm &AdmissionAccounting = unsafe { nil }
	// unsafe: `sched` points at the Scheduler owned by the server thread
	// (http.v keeps it alive for the loop's whole lifetime — the loop is
	// stopped before teardown). V 0.5.3's stack-escape guard rejects storing
	// a `&Scheduler` param without `@[heap]` on Scheduler; marking Scheduler
	// `@[heap]` changes codegen for every local Scheduler binding
	// (http.v:136, truth.v:433/492) and is LA's ABI seam (§I4 core-file
	// discipline), so the escape is localized here instead.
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
	mut aa := &AdmissionAccounting{}
	aa.last_eligible_step = new_admission_accounting().last_eligible_step
	aa.forced_count = new_admission_accounting().forced_count
	mut o := &OwnerLoop{}
	o.adm = aa
	// Command plane is bounded-buffered (T-A′ storm finding, 2026-12-09):
	// with a rendezvous inbox, a lane issuing cancel() between frames
	// deadlocked against the owner's step-5 frame push into that lane's
	// out-channel (lane parks on inbox send, owner parks on frame send —
	// cross-cycle, permanent). Capacity is the overload bound: deeper
	// bursts apply honest backpressure (sender waits), never drop.
	o.inbox = chan OwnerCmd{cap: 1024}
	o.outs = map[int]chan StepOutput{}
	o.waiting = []int{}
	o.pending = map[int]SubmitReq{}
	o.checkpointed = map[int]bool{}
	o.mode = mode
	// R-3 integration (launch cut §2/1.4(c)): the spine admits through C's
	// page-budget preflight bridge. my_admission fails open to default_admit
	// when unwired, and the whole OwnerLoop is only constructed behind
	// ESV_SCHED_OWNER=1 at the http.v seam (§7.2), so toggle-off default is
	// untouched. Sink enforces the §2 victim law (newest non-checkpointed).
	o.admit_fn = my_admission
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
	mut debt := forced.len
	for i := ctx.running_set.len - 1; i >= 0 && debt > 0; i-- {
		victim := ctx.running_set[i]
		if victim in forced || lp.checkpointed[victim] {
			continue
		}
		unsafe { sched.preempt_job(victim) } or { continue }
		lp.checkpointed[victim] = true
		debt -= 1
	}
	lp.forced_debt += debt
}

// preemption_debt exposes unresolved §2 page debt (T-F assertion hook).
pub fn (o &OwnerLoop) preemption_debt() int {
	return o.forced_debt
}

pub fn (mut o OwnerLoop) set_admission_fn(f AdmissionFn) {
	o.admit_fn = f
}

pub fn (o &OwnerLoop) sched_mode() SchedMode {
	return o.mode
}

pub fn (o &OwnerLoop) step_index() int {
	return o.step_no
}

// start spawns the owner thread. Call exactly once, behind the
// ESV_SCHED_OWNER toggle at the http.v seam. The loop thread is the sole
// mutator of `sched` from this point on (I1).
pub fn (mut o OwnerLoop) start() {
	if o.started {
		return
	}
	o.started = true
	o.alive = true
	go o.run()
}

// stop asks the loop to retire (finishes the in-flight step, closes every
// live out-channel so handlers unblock).
pub fn (mut o OwnerLoop) stop() {
	o.inbox <- OwnerCmd{ kind: .shutdown }
}

// submit posts a request and returns the created per-job out-channel.
// Handler-side half of the §7.2 split: no scheduler mutation happens here.
// Since the deferred-admit queue landed, an armed loop always accepts (the
// request waits in the loop's FIFO until its admission boundary); an error
// only means the loop itself is down (closed inbox/slot).
pub fn (mut o OwnerLoop) submit(req SubmitReq) !chan StepOutput {
	ack := chan int{}
	slot := chan chan StepOutput{}
	o.inbox <- OwnerCmd{
		kind:     .submit
		req:      req
		ack:      ack
		out_slot: slot
	}
	// Receive in the loop's SEND order (out_slot first, then ack). Both
	// channels are unbuffered on this build: reading ack first deadlocks
	// the handler and the owner thread against each other (handle_cmd
	// parks on `cmd.out_slot <- ch` while the handler parks on `<-ack`).
	ch := <-slot or {
		_ = <-ack // drain the reject ack so the owner thread never stalls
		return error('scheduler rejected submit (unknown/cap/fault)')
	}
	_ = <-ack // job id; identical to ch's first frame StepOutput.job_id
	return ch
}

// OwnerSubmitAck — submit()'s out-channel plus the loop-assigned job id.
// The http.v seam needs the id before the first frame arrives: per-job
// forward state (sampler params, kv_synced_len) lives server-side keyed by
// job id and must be seeded before the owner thread's NEXT boundary can run
// the row — submit()'s channel alone leaves that window unattributable.
pub struct OwnerSubmitAck {
pub:
	ch     chan StepOutput
	job_id int
}

// submit_ack — identical handshake to submit() (slot-first receive order,
// reject path drains the ack) but surfaces the job id from the ack instead
// of discarding it. Additive: submit()'s ABI is unchanged.
pub fn (mut o OwnerLoop) submit_ack(req SubmitReq) !OwnerSubmitAck {
	ack := chan int{}
	slot := chan chan StepOutput{}
	o.inbox <- OwnerCmd{
		kind:     .submit
		req:      req
		ack:      ack
		out_slot: slot
	}
	ch := <-slot or {
		_ = <-ack // drain the reject ack so the owner thread never stalls
		return error('scheduler rejected submit (unknown/cap/fault)')
	}
	jid := <-ack or {
		return error('owner loop closed before acking submit')
	}
	return OwnerSubmitAck{ ch: ch, job_id: jid }
}

pub fn (mut o OwnerLoop) cancel(job_id int) {	o.inbox <- OwnerCmd{ kind: .cancel, job_id: job_id }
}

pub fn (mut o OwnerLoop) preempt(job_id int) {
	o.inbox <- OwnerCmd{ kind: .preempt, job_id: job_id }
}

// run — the owner loop. ONE thread executes every scheduler mutation.
fn (mut o OwnerLoop) run() {
	for o.alive {
		// 1. Drain inbox: apply every pending handler command before the
		//    next step boundary (submit/cancel/preempt are the only
		//    mutations that happen outside a step; they land at the
		//    boundary, never mid-step).
		o.drain_inbox()
		if !o.alive {
			break
		}
		// 2. Snapshot knobs once for this boundary (I2) and build StepCtx.
		ctx := o.build_step_ctx()
		// 3. Admission at the step boundary (§2 seam; default = FIFO cap).
		//    Admitted ids leave the waiting FIFO and are SUBMITTED to the
		//    scheduler at this same boundary (3b) — deferred admit, so
		//    saturation is absorbed as queueing, never as rejection.
		admitted := o.admit_fn(&ctx)
		if admitted.len > 0 {
			// 3b. Execute admits in FIFO order: pinned-id submit of the
			//     held request. Failure (pages/GDN exhausted at the
			//     boundary despite preflight) is TRUTHFUL: a finished
			//     error frame on the job's channel, then retire — never
			//     a silent drop.
			for pid in o.waiting {
				if pid !in admitted || pid !in o.pending {
					continue
				}
				unsafe { o.sched.submit_request_at(o.pending[pid], pid, false) } or {
					if ch := o.outs[pid] {
						ch <- StepOutput{
							job_id:        pid
							finished:      true
							finish_reason: 'error'
							error_msg:     'admit-time submit failed: ${err.msg()}'
						}
						ch.close()
						o.outs.delete(pid)
						mut aa3 := unsafe { o.adm }
						aa3.retire(pid)
						o.checkpointed.delete(pid)
					}
					o.pending.delete(pid)
					continue
				}
				o.pending.delete(pid)
			}
			o.waiting = o.waiting.filter(it !in admitted)
		}
		// 4. Drive exactly one step over the existing per-job forward_fn
		//    path (serial mode = today's semantics; continuous §I4 hook
		//    lands behind the R-0 boot gate).
		outs := unsafe { o.sched.step_batch() } or { []StepOutput{} }
		// 5. Distribute frames to per-job out-channels; retire finished
		//    jobs (owner-side close, I3). step_index is stamped loop-side
		//    (the loop owns the boundary counter; seam ruling 1/5).
		for out in outs {
			mut fr := out
			fr.step_index = o.step_no
			if ch := o.outs[fr.job_id] {
				ch <- fr
				if out.finished {
					ch.close()
					o.outs.delete(out.job_id)
					// Retire discipline (C's seam): admission ages and the
					// checkpointed-victim mark die with the job id, so ids
					// never leak across reuse.
					mut aa := unsafe { o.adm }
					aa.retire(out.job_id)
					o.checkpointed.delete(out.job_id)
				}
			}
		}
		o.step_no++
	}
	// Retire: close every live out-channel so handlers unblock, and drop
	// per-id admission/checkpoint state with them (I3, owner-side only).
	for jid, ch in o.outs {
		ch.close()
		mut aa := unsafe { o.adm }
		aa.retire(jid)
		o.checkpointed.delete(jid)
	}
	o.outs.clear()
	o.pending.clear()
	o.inbox.close()
}

// drain_inbox consumes inbox until empty (non-blocking select), handling
// each command inline on the owner thread.
fn (mut o OwnerLoop) drain_inbox() {
	mut keep_going := true
	for keep_going {
		select {
			cmd := <-o.inbox {
				o.handle_cmd(cmd)
				if cmd.kind == .shutdown {
					o.alive = false
					keep_going = false
				}
			}
			else {
				keep_going = false
			}
		}
	}
}

fn (mut o OwnerLoop) handle_cmd(cmd OwnerCmd) {
	match cmd.kind {
		.submit {
			// §2 queueing submit: reserve the id on the owner thread and
			// enqueue; the scheduler-side submit is deferred to the row's
			// admission boundary (run() step 3b). Saturation queues — it
			// never rejects (concurrent-drop class eliminated at the spine).
			job_id := unsafe { o.sched.reserve_job_id() }
			// Data plane gets bounded burst tolerance (pairs with the
			// buffered command plane): the owner must never sit blocked
			// in a frame push while a consumer is mid-command, or the
			// cross-cycle deadlock recurs. 64 frames per lane exceeds any
			// contract-legitimate per-job emission (tokens + terminal
			// frame ≪ 64), so steady-state owners never park; a deeper
			// backlog means a pathological slow consumer, where parking
			// the owner is the intended backpressure (documented: lanes
			// attach their drains at submit time, as http handlers do).
			// Ordering/completeness untouched — buffered chans preserve
			// FIFO and drain fully before the close edge.
			ch := chan StepOutput{cap: 64}
			cmd.out_slot <- ch
			o.outs[job_id] = ch
			o.pending[job_id] = cmd.req
			o.waiting << job_id
			cmd.ack <- job_id
		}
		.cancel {
			if cmd.job_id in o.pending {
				// Queued row never admitted: drop the held request and
				// close owner-side (I3). No scheduler-side cancel needed —
				// the job does not exist yet.
				o.pending.delete(cmd.job_id)
				o.waiting = o.waiting.filter(it != cmd.job_id)
				if ch := o.outs[cmd.job_id] {
					ch.close()
					o.outs.delete(cmd.job_id)
					mut aa2 := unsafe { o.adm }
					aa2.retire(cmd.job_id)
					o.checkpointed.delete(cmd.job_id)
				}
			} else if unsafe { o.sched.cancel_request(cmd.job_id) } {
				if ch := o.outs[cmd.job_id] {
					ch.close()
					o.outs.delete(cmd.job_id)
					mut aa := unsafe { o.adm }
					aa.retire(cmd.job_id)
					o.checkpointed.delete(cmd.job_id)
				}
				if cmd.job_id in o.waiting {
					o.waiting = o.waiting.filter(it != cmd.job_id)
				}
			}
		}
		.preempt {
			unsafe { o.sched.preempt_job(cmd.job_id) } or {}
		}
		.shutdown {
			// handled in drain_inbox
		}
	}
}

fn (mut o OwnerLoop) build_step_ctx() StepCtx {
	mut running := []int{}
	for j in unsafe { o.sched.jobs } {
		if !j.finished && !j.cancelled && !j.faulted {
			running << j.id
		}
	}
	return StepCtx{
		step_index:   o.step_no
		sched_mode:   o.mode
		max_batch:    o.max_batch_snapshot()
		page_budget:  o.page_budget_snapshot()
		waiting_fifo: o.waiting.clone()
		running_set:  running
		adm:          o.adm
		sched:        o.sched
		forced_sink:  o.forced_sink
		loop_ref:     unsafe { &o } // default_forced_sink victim bookkeeping
	}
}

fn (mut o OwnerLoop) max_batch_snapshot() int {
	cs := unsafe { o.sched.cfg_store }
	if cs != unsafe { nil } {
		return unsafe { cs.snapshot() }.max_batch_size
	}
	return 6
}

fn (mut o OwnerLoop) page_budget_snapshot() int {
	pt := unsafe { o.sched.pt }
	if pt != unsafe { nil } {
		// C's designated preflight reader (admission.v): simulates the
		// reclaim ladder without mutating job state, so the boundary
		// number equals what a mid-step ensure would find.
		return free_pages_at_boundary(pt)
	}
	return 0
}
