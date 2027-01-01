module core

import kv.core as kv_core
import scheduler.infra
import scheduler.policy

// R-3 lane (Junior Engineer C): the spine-side bridge that turns the loop's
// StepCtx into my AdmissionAccounting call and back, per seam ruling 2
// (message:4d41bb0b): "the spine's StepCtx uses the same field shapes and
// converts at the call site." This file IS that call-site conversion,
// authored in my lane so D's owner_loop.v stays free of admission logic.
//
// Wiring (one line in owner_loop.v's new_owner_loop, D's call):
//   o.admit_fn = my_admission   // replaces default_admit once integrated
//   o.forced_sink = <preempt hook>  // optional; §2 eviction, loop-side exec
//
// Handoff state travels in StepCtx (its `adm`/`sched`/`forced_sink` fields,
// filled by build_step_ctx from OwnerLoop) because AdmissionFn takes no
// user data and this build does not enable globals. All three are
// owner-thread-only reads (I1).
//
// Toggle-off by construction: until that assignment lands, default_admit
// governs and nothing here executes.

// my_admission is the AdmissionFn that drives AdmissionAccounting.admit.
// The accounting instance is loop-owned (one per loop, on OwnerLoop.adm);
// fail-open: no wiring yet => defer to the spine default.
pub fn my_admission(ctx &StepCtx) []int {
	adm := ctx.adm
	sched := ctx.sched
	if adm == unsafe { nil } || sched == unsafe { nil } {
		return default_admit(ctx)
	}
	res := unsafe { adm.admit(build_ctx_mirror(ctx, sched)) }
	// §2 preemption debt: forced admits are executed by the loop's sink,
	// never here (admission only flags the debt).
	if res.forced.len > 0 && ctx.forced_sink != unsafe { nil } {
		fctx := StepCtx{
			...(*ctx)
			forced_deficit: res.forced_deficit
		}
		ctx.forced_sink(res.forced, &fctx)
	}
	return res.admitted
}

fn effective_forced_deficit(ctx &StepCtx, total_need int) int {
	return if ctx.forced_deficit > 0 { ctx.forced_deficit } else { total_need - ctx.page_budget }
}

// build_ctx_mirror projects the spine's StepCtx (+ the loop's scheduler
// pointer, owner-thread-only read) into the mirror shape admit() consumes.
// Integration notes adopted (message:a9f2d618): per-job fields projected
// from sched.jobs in FIFO order; page_size from pt.page_size; draft_width
// upper-bounded by max(mtp_draft_tokens, hybrid_tokens) from the I2
// snapshot the loop already takes per boundary.
fn build_ctx_mirror(ctx &StepCtx, sched &Scheduler) infra.StepCtxMirror {
	mut jobs := []infra.WaitingJob{}
	lp := unsafe { ctx.loop_ref }
	for id in ctx.waiting_fifo {
		mut prompt_left := 0
		mut max_new := 128
		mut reserved_pages := 0
		mut max_context_tokens := 0
		mut priority := infra.PriorityLane.normal
		mut prefix_hash := u64(0)
		mut uncached_prefix_hash := u64(0)
		mut found := false
		if lp != unsafe { nil } {
			if req := lp.pending[id] {
				prompt_left = req.prompt_tokens.len
				max_new = req.max_new_tokens
				reserved_pages = req.reserved_pages
				max_context_tokens = req.max_context_tokens
				priority = req.priority
				prefix_hash = req.prefix_hash
				uncached_prefix_hash = policy.uncached_leading_block_hash(req.prompt_tokens, 0)
				found = true
			}
		}
		if !found {
			for j in unsafe { sched.jobs } {
				if j.id == id {
					prompt_left = j.prompt_left
					max_new = j.max_new_tokens
					reserved_pages = j.reserved_pages
					max_context_tokens = j.max_context_tokens
					priority = j.priority
					prefix_hash = j.prefix_hash
					break
				}
			}
		}
		jobs << infra.WaitingJob{
			job_id:               id
			prompt_left:          prompt_left
			max_new:              max_new
			submit_seq:           id // next_job_id is monotone: id order == submit order
			reserved_pages:       reserved_pages
			max_context_tokens:   max_context_tokens
			priority:             priority
			prefix_hash:          prefix_hash
			uncached_prefix_hash: uncached_prefix_hash
		}
	}
	mut running := map[int]bool{}
	for id in ctx.running_set {
		running[id] = true
	}
	mut warm_prefixes := map[u64]bool{}
	for j in unsafe { sched.jobs } {
		if !j.finished && !j.cancelled && !j.faulted && j.prefix_hash != 0 {
			warm_prefixes[j.prefix_hash] = true
		}
	}
	mut page_size := 256
	pt := unsafe { sched.pt }
	if pt != unsafe { nil } {
		page_size = pt.page_size
	}
	return infra.StepCtxMirror{
		waiting_fifo:  jobs
		running_set:   running
		warm_prefixes: warm_prefixes
		page_budget:   ctx.page_budget
		max_batch:     ctx.max_batch
		page_size:     page_size
		draft_width:   draft_width_ceiling(ctx, sched)
		sched_mode:    ctx.sched_mode.mode_str()
		step_index:    u64(ctx.step_index)
	}
}

// draft_width_ceiling upper-bounds the speculative row budget a newly
// admitted job can face this step, from the same knob snapshot the loop
// takes per boundary (I2). max(mtp_draft_tokens, hybrid_tokens) covers
// either source winning the merge.
pub fn draft_width_ceiling(ctx &StepCtx, sched &Scheduler) int {
	if ctx.has_cfg {
		mut dw := ctx.cfg.mtp_draft_tokens
		if ctx.cfg.hybrid_tokens > dw {
			dw = ctx.cfg.hybrid_tokens
		}
		return if dw < 0 { 0 } else { dw }
	}
	cs := unsafe { sched.cfg_store }
	if cs == unsafe { nil } {
		return 8
	}
	snap := unsafe { cs.snapshot() }
	mut dw := snap.mtp_draft_tokens
	if snap.hybrid_tokens > dw {
		dw = snap.hybrid_tokens
	}
	if dw < 0 {
		dw = 0
	}
	return dw
}

// free_pages_at_boundary_for_sched deducts running jobs' unconsumed reserved_pages
// (sum(max(0, j.reserved_pages - j.page_ids.len))) from the raw free page count so
// admission never over-commits VRAM across concurrent jobs.
pub fn free_pages_at_boundary_for_sched(pt &kv_core.PageTable, jobs []Job) int {
	return free_pages_at_boundary_for_sched_with_radix(pt, unsafe { nil }, jobs)
}

// free_pages_at_boundary_for_sched_with_radix includes evictable radix-cached pages
// alongside free_list/disk-synced pages before deducting running jobs' unconsumed
// reservations, preventing admission deadlock or spurious forced-preemption when
// completed prefixes fill the radix cache.
pub fn free_pages_at_boundary_for_sched_with_radix(pt &kv_core.PageTable, rt &kv_core.RadixTree, jobs []Job) int {
	mut avail := infra.free_pages_at_boundary(pt) + infra.evictable_radix_pages(pt, rt)
	mut reserved_unconsumed := 0
	for j in jobs {
		if j.finished || j.cancelled || j.faulted {
			continue
		}
		if j.reserved_pages > j.page_ids.len {
			reserved_unconsumed += j.reserved_pages - j.page_ids.len
		}
	}
	avail -= reserved_unconsumed
	if avail < 0 {
		return 0
	}
	return avail
}
