module scheduler

// R-3 lane (Junior Engineer C): page-budget preflight admission per
// SCHEDULER_CONTRACT.md §2 / §1.4(c) + I5 starvation bound.
//
// Seam per claim adjudication (message:4d41bb0b, @Junior Engineer D):
//   - admit(StepCtx) -> []int is a PURE function over the loop-provided
//     snapshot; the owner loop calls it exactly once per step boundary (I2)
//     and owns the resulting batch rows. This module never mutates Scheduler.
//   - StepCtx is defined in the spine (owner_loop.v). This module defines
//     only its own accounting types and the pure admission fn.
//   - Fail-open to waiting: a candidate that does not fit stays (or returns)
//     in the waiting FIFO — never a mid-step ensure_free_pages surprise.
//   - Starvation bound I5: every waiting job admits within W = 2*max_batch
//     steps of head-of-line eligibility; the bound is lifted only by a
//     forced admission, which may exceed the page budget by the victim-free
//     amount the loop resolves at preemption (§2 preemption stands — the
//     loop executes eviction, this fn only flags the debt).
//
// Toggle-off by construction: nothing imports this until the spine wires the
// hook (loop-side default is pass-through admit until integration).

import kv

// AdmissionAccounting is this module's side-state across step boundaries:
// head-of-line eligibility ages for the I5 starvation bound. Owned by the
// owner thread (I1: only the scheduler-owner thread touches it), so no
// locking is required by contract.
pub struct AdmissionAccounting {
pub mut:
	// last_eligible_step[job_id] = step_index at which the job first became
	// head-of-line eligible (front of a non-empty waiting prefix that fits
	// the slot budget). Age = current step_index - value.
	last_eligible_step map[int]int
	// forced_count[job_id] = how many times admission was forced for this
	// job (telemetry; QA starvation gate reads it).
	forced_count map[int]int
	// prefix_holdback defers same-round duplicate uncached 32-token prefixes
	// by 1 round so duplicate prefills convert into prefix-cache hits.
	prefix_holdback BatchPrefixHoldback = new_batch_prefix_holdback()
}

pub fn new_admission_accounting() AdmissionAccounting {
	return AdmissionAccounting{
		last_eligible_step: map[int]int{}
		forced_count:       map[int]int{}
		prefix_holdback:    new_batch_prefix_holdback()
	}
}

// StarvationWindow is the I5 bound: W = 2 * max_batch steps of head-of-line
// eligibility. Expressed as a fn (not a constant) so the loop can log it
// against the StepCtx it hands to admit.
pub fn starvation_window(max_batch int) int {
	mb := if max_batch > 0 { max_batch } else { 1 }
	return 2 * mb
}

// worst_case_pages is the §2(b) preflight formula:
// ceil((prompt_left + max_new + draft_width) / page_size).
// One slack page matches the existing per-step +1 convention in
// step_batch's own ensure calls (scheduler.v append paths), so the
// preflight never under-reserves against the mid-step allocator.
pub fn worst_case_pages(prompt_left int, max_new int, draft_width int, page_size int) int {
	ps := if page_size > 0 { page_size } else { 256 }
	need := prompt_left + max_new + draft_width
	if need <= 0 {
		return 1
	}
	return (need + ps - 1) / ps + 1
}

// admit is the pure admission hook the owner loop calls once per step
// boundary (I2). It returns the job ids to move waiting -> running for
// this step, in admission order (FIFO by submit seq, decode-priority
// already reflected in ctx.running_set membership).
//
// ctx fields (defined by the spine in owner_loop.v):
//   waiting_fifo  []WaitingJob — {job_id, prompt_left, max_new, submit_seq}
//   running_set   map[int]bool — currently running job ids
//   page_budget   int          — free pages available at boundary (pt.free_list.len
//                                after the loop's own reclaim pass; preflight-only
//                                count, no reservation is taken here)
//   max_batch     int          — cfg.max_batch_size
//   page_size     int          — cfg.page_size
//   draft_width   int          — this step's merged draft width (row budget)
//   sched_mode    string       — 'serial' | 'continuous' (I8); serial admits
//                                exactly one job per step, strict FIFO
//   step_index    u64          — monotonic boundary counter (I5 aging + I6)
//
// The signature is expressed against a local WaitingJob mirror so this
// module compiles independently of the spine; the spine's StepCtx uses the
// same field shapes (adjudicated seam) and converts at the call site.
pub enum PriorityLane {
	interactive
	normal
	background
}

pub fn (p PriorityLane) rank() int {
	return match p {
		.interactive { 0 }
		.normal { 1 }
		.background { 2 }
	}
}

pub struct WaitingJob {
pub:
	job_id               int
	prompt_left          int
	max_new              int
	submit_seq           int
	reserved_pages       int
	max_context_tokens   int
	priority             PriorityLane = .normal
	prefix_hash          u64
	uncached_prefix_hash u64
}

pub struct SlotAffinityEntry {
pub:
	slot_id        int
	job_id         int
	prefix_hash    u64
	last_used_step u64
	pinned         bool
	active         bool
}

// rank_eviction_slot picks the best inactive, unpinned slot for reuse/eviction:
// 1) exact prefix_hash match (warm prefix-affinity reuse), else
// 2) coldest LRU (smallest last_used_step). Returns -1 if no slot is eligible.
fn rank_eviction_slot(entries []SlotAffinityEntry, incoming_prefix_hash u64) int {
	mut best_match_slot := -1
	mut best_match_step := u64(0)
	mut coldest_slot := -1
	mut coldest_step := u64(0)
	for e in entries {
		if e.active || e.pinned {
			continue
		}
		if incoming_prefix_hash != 0 && e.prefix_hash == incoming_prefix_hash {
			if best_match_slot < 0 || e.last_used_step > best_match_step {
				best_match_slot = e.slot_id
				best_match_step = e.last_used_step
			}
		}
		if coldest_slot < 0 || e.last_used_step < coldest_step {
			coldest_slot = e.slot_id
			coldest_step = e.last_used_step
		}
	}
	if best_match_slot >= 0 {
		return best_match_slot
	}
	return coldest_slot
}

// prune_cancelled_waiting removes cancelled job IDs before admission preflight.
pub fn prune_cancelled_waiting(waiting []int, cancelled map[int]bool) []int {
	if cancelled.len == 0 || waiting.len == 0 {
		return waiting.clone()
	}
	mut out := []int{cap: waiting.len}
	for id in waiting {
		if !cancelled[id] {
			out << id
		}
	}
	return out
}

// order_waiting_by_priority orders waiting jobs by priority lane
// (interactive < normal < background), then warm prefix-affinity match, then
// FIFO submit_seq. Pure function; I5 starvation aging still bounds wait time.
pub fn order_waiting_by_priority(waiting []WaitingJob, warm_prefixes map[u64]bool) []WaitingJob {
	if waiting.len <= 1 {
		return waiting.clone()
	}
	mut ordered := waiting.clone()
	ordered.sort_with_compare(fn [warm_prefixes] (a &WaitingJob, b &WaitingJob) int {
		ra := a.priority.rank()
		rb := b.priority.rank()
		if ra != rb {
			return if ra < rb { -1 } else { 1 }
		}
		ha := a.prefix_hash != 0 && warm_prefixes[a.prefix_hash]
		hb := b.prefix_hash != 0 && warm_prefixes[b.prefix_hash]
		if ha != hb {
			return if ha { -1 } else { 1 }
		}
		if a.submit_seq != b.submit_seq {
			return if a.submit_seq < b.submit_seq { -1 } else { 1 }
		}
		return 0
	})
	return ordered
}

pub fn effective_need(wj WaitingJob, draft_width int, page_size int) int {
	if wj.reserved_pages > 0 {
		return wj.reserved_pages
	}
	return worst_case_pages(wj.prompt_left, wj.max_new, draft_width, page_size)
}

pub struct StepCtxMirror {
pub:
	waiting_fifo  []WaitingJob
	running_set   map[int]bool
	warm_prefixes map[u64]bool
	page_budget   int
	max_batch     int
	page_size     int
	draft_width   int
	sched_mode    string
	step_index    u64
}

pub struct AdmissionResult {
pub mut:
	admitted []int
	// forced flags ids admitted only because the I5 bound expired; the loop
	// must resolve the page debt via §2 preemption (newest non-checkpointed
	// victim) before or at this boundary.
	forced []int
	// forced_deficit is the number of pages needed to cover forced admits
	// beyond ctx.page_budget so the loop preempts enough victims.
	forced_deficit int
	// starvation_ages exposes per-id age at decision time (telemetry for
	// T-D starvation gate; empty when no waiting jobs).
	starvation_ages map[int]int
}

// admit computes the step-boundary admission set. Pure over ctx + the
// accounting map (mutated only for I5 aging, owner-thread-only by I1).
pub fn (mut a AdmissionAccounting) admit(ctx StepCtxMirror) AdmissionResult {
	mut res := AdmissionResult{
		admitted:        []int{}
		forced:          []int{}
		starvation_ages: map[int]int{}
	}
	mut running := ctx.running_set.len
	slot_cap := if ctx.max_batch > 0 { ctx.max_batch } else { 1 }
	w := starvation_window(ctx.max_batch)
	mut budget := ctx.page_budget

	// I8 serial mode: one admitted job per step, strict FIFO head.
	if ctx.sched_mode == 'serial' {
		if running < slot_cap && ctx.waiting_fifo.len > 0 {
			head := ctx.waiting_fifo[0]
			need := effective_need(head, ctx.draft_width, ctx.page_size)
			if need <= budget {
				res.admitted << head.job_id
			}
		}
		return res
	}

	// Continuous mode: walk the priority-ordered queue (interactive > normal >
	// background, with prefix-affinity tie-break and FIFO submit_seq within lane).
	// Decode rows already running hold their own worst-case reservation in the
	// loop's accounting; this preflight covers NEW admissions only.
	ordered_waiting := order_waiting_by_priority(ctx.waiting_fifo, ctx.warm_prefixes)
	// Batch-aware refill gating: when max_batch >= 128 and slots are mostly
	// occupied, defer refill until max_batch/8 slots free up or a job starves.
	mut has_starving := false
	for wj in ordered_waiting {
		if wj.job_id in a.last_eligible_step {
			base := a.last_eligible_step[wj.job_id]
			if int(ctx.step_index - u64(base)) >= w {
				has_starving = true
				break
			}
		}
	}
	if !should_admit_refill(running, slot_cap, ordered_waiting.len, has_starving) {
		for wj in ordered_waiting {
			if wj.job_id !in a.last_eligible_step {
				a.last_eligible_step[wj.job_id] = int(ctx.step_index)
			}
			res.starvation_ages[wj.job_id] = int(ctx.step_index - u64(a.last_eligible_step[wj.job_id]))
		}
		return res
	}
	mut admitted_prefix_blocks := map[u64]bool{}
	for wj in ordered_waiting {
		if running >= slot_cap {
			break // slot exhaustion — queue only at exhaustion (§1.4c)
		}
		need := effective_need(wj, ctx.draft_width, ctx.page_size)
		mut age := 0
		if wj.job_id in a.last_eligible_step {
			base := a.last_eligible_step[wj.job_id]
			age = int(ctx.step_index - u64(base))
		} else {
			// first boundary this job is seen waiting: start its age
			a.last_eligible_step[wj.job_id] = int(ctx.step_index)
		}
		res.starvation_ages[wj.job_id] = age
		if age < w && wj.uncached_prefix_hash != 0
			&& a.prefix_holdback.should_hold_back(wj.job_id, wj.uncached_prefix_hash, admitted_prefix_blocks, ctx.step_index) {
			continue
		}
		if need > budget {
			// fail-open: stays in waiting; only the I5 bound can override.
			// Interactive jobs age out twice as fast via effective_priority_cost
			// without reducing actual KV page reservations.
			eff_w := int(effective_priority_cost(i64(w), wj.priority == .interactive))
			if age >= eff_w {
				res.admitted << wj.job_id
				res.forced << wj.job_id
				if wj.uncached_prefix_hash != 0 {
					admitted_prefix_blocks[wj.uncached_prefix_hash] = true
				}
				running++
				budget -= need // may go negative — loop settles via preemption
				if budget < 0 {
					res.forced_deficit = -budget
				}
				a.forced_count[wj.job_id] += 1
				break
			}
			// Non-blocking backfill: keep aging wj and continue scanning so
			// smaller jobs behind it that fit in budget and slot_cap admit
			// immediately without head-of-line blocking.
			continue
		}
		res.admitted << wj.job_id
		if wj.uncached_prefix_hash != 0 {
			admitted_prefix_blocks[wj.uncached_prefix_hash] = true
		}
		running++
		budget -= need
	}
	return res
}

// retire drops accounting for a job leaving the system (finish/cancel).
// The loop calls it at job retirement, same point it closes out-channels.
pub fn (mut a AdmissionAccounting) retire(job_id int) {
	a.last_eligible_step.delete(job_id)
	a.forced_count.delete(job_id)
	a.prefix_holdback.retire(job_id)
}

// free_pages_at_boundary is the page_budget reader the spine uses when it
// builds StepCtx: same reclaim cascade as ensure_free_pages (disk-synced
// reclaim, then LRU-to-RAM) but WITHOUT mutating job state, so the
// preflight number equals what a mid-step ensure would have found.
// (Kept here so the budget formula and the preflight live together; the
// spine calls it once per boundary.)
pub fn free_pages_at_boundary(pt &kv.PageTable) int {
	mut avail := pt.free_list.len
	for avail < 1 {
		if _ := pt.reclaim_disk_synced() {
			avail = pt.free_list.len
			continue
		}
		break
	}
	return avail
}

// evictable_radix_pages counts radix-cached pages that are not held by any
// active sequence or snapshot (ref_count == 1, non-free) and can therefore be
// reclaimed on demand by ensure_free_pages().
pub fn evictable_radix_pages(pt &kv.PageTable, rt &kv.RadixTree) int {
	if pt == unsafe { nil } || rt == unsafe { nil } || rt.total_pages <= 0 {
		return 0
	}
	mut evictable := 0
	for i := 1; i < rt.nodes.len; i++ {
		n := rt.nodes[i]
		if !n.alive || n.page_id < 0 || n.page_id >= pt.pages.len || n.ref_count > 0 {
			continue
		}
		p := pt.pages[n.page_id]
		if p.state != .free_page && p.ref_count == 1 {
			evictable++
		}
	}
	return evictable
}

// free_pages_at_boundary_for_sched deducts running jobs' unconsumed reserved_pages
// (sum(max(0, j.reserved_pages - j.page_ids.len))) from the raw free page count so
// admission never over-commits VRAM across concurrent jobs.
pub fn free_pages_at_boundary_for_sched(pt &kv.PageTable, jobs []Job) int {
	return free_pages_at_boundary_for_sched_with_radix(pt, unsafe { nil }, jobs)
}

// free_pages_at_boundary_for_sched_with_radix includes evictable radix-cached pages
// alongside free_list/disk-synced pages before deducting running jobs' unconsumed
// reservations, preventing admission deadlock or spurious forced-preemption when
// completed prefixes fill the radix cache.
pub fn free_pages_at_boundary_for_sched_with_radix(pt &kv.PageTable, rt &kv.RadixTree, jobs []Job) int {
	mut avail := free_pages_at_boundary(pt) + evictable_radix_pages(pt, rt)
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
