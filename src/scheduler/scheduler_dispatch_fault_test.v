// Regression tests for scheduler_dispatch fault paths: preempt_job, free_slot,
// attach_prefix_pages, and restore_side_lane_slot baseline invariants.
// Verifies exact KV free_list.len, GDN slot counts, and gdn_milestones counts
// return to baseline across preemption and failed-restore paths.
module scheduler

import config
import draft
import kv

@[heap]
struct FaultHookState {
mut:
	fail_snap bool
}

fn fault_test_prompt(seed u32, length int) []u32 {
	mut p := []u32{cap: length}
	for i in 0 .. length {
		p << seed * u32(1000) + u32(i + 1)
	}
	return p
}

fn count_active_gdn_slabs(c &kv.GdnMilestoneCache) int {
	mut n := 0
	for s in c.slabs {
		if s.in_use {
			n++
		}
	}
	assert n == c.slab_id_to_idx.len, 'gdn_milestones slab map mismatch: in_use=${n} map=${c.slab_id_to_idx.len}'
	return n
}

fn new_fault_test_scheduler(pool_pages int, page_size int, max_batch int) (Scheduler, kv.PageTable, draft.MmapStore) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size:   max_batch
		page_size:        page_size
		chunk_size:       64
		draft_tokens:     0
		mtp_draft_tokens: 0
	})
	pt := kv.new_page_table(pool_pages, page_size, false, false)
	st := draft.new_mmap_store('', 1024)
	mut sa := new_scheduler(cs, unsafe { &st }, &pt)
	sa.set_dry_run_accept_cap(0)
	return sa, pt, st
}

fn test_preempt_job_snapshot_failure_and_pinned_slabs_preserve_baseline() {
	pool_pages := 12
	page_size := 16
	mut sa, mut pt, mut st := new_fault_test_scheduler(pool_pages, page_size, 4)
	sa.pt = &pt
	sa.radix_tree.tier_pt = &pt
	sa.store = unsafe { &st }
	base_pages := pt.free_list.len

	mut hook := &FaultHookState{
		fail_snap: true
	}
	sa.set_milestone_hooks(
		fn [mut hook] (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
			if hook.fail_snap {
				return error('injected snapshot fault')
			}
			return [i64(slot)], 1
		},
		fn (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) ! {},
		2,
		16,
		8,
	)
	base_slots := sa.gdn_mgr.free_ids.len
	base_slabs := count_active_gdn_slabs(&sa.gdn_milestones)
	assert base_slabs == 0

	jid := sa.submit_request(SubmitReq{
		prompt_tokens:  fault_test_prompt(1, 32)
		max_new_tokens: 8
	}) or { panic('submit failed: ${err}') }
	_ = sa.step_batch() or { panic('step failed: ${err}') }

	mut failed := false
	sa.preempt_job(jid) or { failed = true }
	assert failed, 'preempt_job must fail loudly when on_snapshot_milestone fails'
	assert sa.jobs.len == 1, 'victim job must remain active after snapshot failure'
	assert sa.preemptions == 0
	assert count_active_gdn_slabs(&sa.gdn_milestones) == base_slabs, 'failed preempt_job leaked milestone slab'

	// Fill and pin all milestone slabs so alloc_slot returns none.
	hook.fail_snap = false
	_ := sa.gdn_milestones.alloc_slot(901, 16, []i64{}, 0) or { panic('slab 901 alloc failed') }
	_ := sa.gdn_milestones.alloc_slot(902, 16, []i64{}, 0) or { panic('slab 902 alloc failed') }
	sa.gdn_milestones.pin_slot(901)
	sa.gdn_milestones.pin_slot(902)

	mut pin_failed := false
	sa.preempt_job(jid) or { pin_failed = true }
	assert pin_failed, 'preempt_job must fail when all milestone slabs are pinned'
	assert sa.jobs.len == 1
	assert sa.preemptions == 0

	sa.gdn_milestones.unpin_slot(901)
	sa.gdn_milestones.unpin_slot(902)
	sa.gdn_milestones.evict_slot(901)
	sa.gdn_milestones.evict_slot(902)

	// Now preemption must succeed and return every resource to exact baseline.
	sa.preempt_job(jid) or { panic('preempt_job should succeed: ${err}') }
	sa.reset_radix_cache()
	assert sa.jobs.len == 0
	assert sa.preemptions == 1
	assert pt.free_list.len == base_pages, 'preempt_job leaked KV pages: ${pt.free_list.len}/${base_pages}'
	assert sa.gdn_mgr.free_ids.len == base_slots, 'preempt_job leaked GDN slots: ${sa.gdn_mgr.free_ids.len}/${base_slots}'
	assert count_active_gdn_slabs(&sa.gdn_milestones) == base_slabs, 'preempt_job leaked milestone slabs'
}

fn test_preempt_job_host_gdn_state_and_side_lane_return_to_baseline() {
	pool_pages := 12
	page_size := 16
	mut sa, mut pt, mut st := new_fault_test_scheduler(pool_pages, page_size, 4)
	sa.pt = &pt
	sa.store = unsafe { &st }
	base_pages := pt.free_list.len
	base_slots := sa.gdn_mgr.free_ids.len
	base_ring := sa.gdn_milestones.id_to_slot.len

	// Path A: host gdn_state without on_snapshot_milestone (uses ring checkpoint save + evict).
	jid_host := sa.submit_request(SubmitReq{
		prompt_tokens:  fault_test_prompt(10, 20)
		max_new_tokens: 8
	}) or { panic('host submit failed: ${err}') }
	_ = sa.step_batch() or { panic('host step failed: ${err}') }
	sa.jobs[0].gdn_state.conv_state = [f32(1.0), 2.0, 3.0]
	sa.jobs[0].gdn_state.ssm_state = [f32(4.0), 5.0]
	sa.preempt_job(jid_host) or { panic('host preempt failed: ${err}') }
	sa.reset_radix_cache()
	assert pt.free_list.len == base_pages, 'host preempt leaked KV pages: ${pt.free_list.len}/${base_pages}'
	assert sa.gdn_mgr.free_ids.len == base_slots, 'host preempt leaked GDN slots: ${sa.gdn_mgr.free_ids.len}/${base_slots}'
	assert sa.gdn_milestones.id_to_slot.len == base_ring, 'host preempt leaked GDN ring milestone: ${sa.gdn_milestones.id_to_slot.len}/${base_ring}'

	// Path B: side-lane borrower preempted -> restores owner's slot cleanly.
	owner_id := sa.submit_request(SubmitReq{
		prompt_tokens:  fault_test_prompt(20, 20)
		max_new_tokens: 16
	}) or { panic('owner submit failed: ${err}') }
	_ = sa.step_batch() or { panic('owner step failed: ${err}') }
	orig_owner_slot := sa.jobs[0].gdn_slot
	assert orig_owner_slot >= 0
	_ := sa.borrow_side_lane_slot(999, 16, 8) or { panic('borrow failed: ${err}') }
	assert sa.side_lane.active_lease.active
	assert sa.jobs[0].gdn_slot == -1
	sa.jobs << Job{
		id:          999
		gdn_slot:    orig_owner_slot
		prompt_left: 0
		seq_len:     16
	}
	sa.preempt_job(999) or { panic('borrower preempt failed: ${err}') }
	assert !sa.side_lane.active_lease.active, 'borrower preempt did not clear side-lane lease'
	assert sa.jobs.len == 1 && sa.jobs[0].id == owner_id
	assert sa.jobs[0].gdn_slot == orig_owner_slot, 'borrower preempt failed to restore owner gdn_slot'
	sa.preempt_job(owner_id) or { panic('owner preempt failed: ${err}') }
	sa.reset_radix_cache()
	assert pt.free_list.len == base_pages, 'side-lane borrower preempt leaked KV pages'
	assert sa.gdn_mgr.free_ids.len == base_slots, 'side-lane borrower preempt leaked GDN slots'

	// Path C: side-lane owner preempted while lease is active -> releases lease and frees slot.
	owner2 := sa.submit_request(SubmitReq{
		prompt_tokens:  fault_test_prompt(30, 20)
		max_new_tokens: 16
	}) or { panic('owner2 submit failed: ${err}') }
	_ = sa.step_batch() or { panic('owner2 step failed: ${err}') }
	_ := sa.borrow_side_lane_slot(1000, 16, 8) or { panic('borrow2 failed: ${err}') }
	assert sa.side_lane.active_lease.active
	sa.preempt_job(owner2) or { panic('owner2 preempt failed: ${err}') }
	sa.reset_radix_cache()
	assert !sa.side_lane.active_lease.active, 'owner preempt did not release active side-lane lease'
	assert pt.free_list.len == base_pages, 'side-lane owner preempt leaked KV pages'
	assert sa.gdn_mgr.free_ids.len == base_slots, 'side-lane owner preempt leaked GDN slots'
}

fn test_attach_prefix_pages_free_slot_and_restore_side_lane_fault_invariants() {
	pool_pages := 8
	page_size := 16
	mut sa, mut pt, mut st := new_fault_test_scheduler(pool_pages, page_size, 4)
	sa.pt = &pt
	sa.store = unsafe { &st }
	base_pages := pt.free_list.len
	base_slots := sa.gdn_mgr.free_ids.len

	// attach_prefix_pages rejects negative seq_len, out-of-bounds pid, and free pid.
	mut neg_err := false
	pt.attach_prefix_pages(10, [], -1) or { neg_err = true }
	assert neg_err
	mut oob_err := false
	pt.attach_prefix_pages(10, [pool_pages + 5], 16) or { oob_err = true }
	assert oob_err
	mut free_err := false
	pt.attach_prefix_pages(10, [0], 16) or { free_err = true }
	assert free_err
	assert pt.free_list.len == base_pages
	assert 10 !in pt.seq_pages

	// Shared prefix attach + free_sequence returns exact ref_count and free_list.len.
	p0 := pt.alloc_page(true) or { panic('alloc p0 failed') }
	p1 := pt.alloc_page(false) or { panic('alloc p1 failed') }
	pt.attach_prefix_pages(11, [p0, p1], 32) or { panic('attach seq 11 failed: ${err}') }
	pt.attach_prefix_pages(12, [p0, p1], 32) or { panic('attach seq 12 failed: ${err}') }
	assert pt.pages[p0].ref_count == 3
	assert pt.pages[p1].ref_count == 3
	pt.free_page(p0)
	pt.free_page(p1)
	assert pt.pages[p0].ref_count == 2
	pt.free_sequence(11)
	assert pt.pages[p0].ref_count == 1
	pt.free_sequence(12)
	assert pt.free_list.len == base_pages, 'shared attach_prefix_pages leaked pages: ${pt.free_list.len}/${base_pages}'

	// gdn_mgr.free_slot double-free is idempotent (does not inflate free_ids.len),
	// and invalid/out-of-range slots return an error without mutating free_ids.len.
	s0 := sa.gdn_mgr.alloc_slot() or { panic('alloc gdn slot failed') }
	assert sa.gdn_mgr.free_ids.len == base_slots - 1
	sa.gdn_mgr.free_slot(s0) or { panic('first free_slot failed: ${err}') }
	assert sa.gdn_mgr.free_ids.len == base_slots
	sa.gdn_mgr.free_slot(s0) or { panic('idempotent double free_slot errored: ${err}') }
	assert sa.gdn_mgr.free_ids.len == base_slots, 'double free_slot inflated free_ids.len'
	mut bad_neg := false
	sa.gdn_mgr.free_slot(-1) or { bad_neg = true }
	assert bad_neg, 'negative free_slot must fail'
	mut bad_oob := false
	sa.gdn_mgr.free_slot(9999) or { bad_oob = true }
	assert bad_oob, 'out-of-bounds free_slot must fail'
	assert sa.gdn_mgr.free_ids.len == base_slots

	// restore_side_lane_slot with no active lease fails cleanly.
	mut no_lease_err := false
	_ = sa.restore_side_lane_slot() or {
		no_lease_err = true
		BorrowedSlotLease{}
	}
	assert no_lease_err
	assert sa.gdn_mgr.free_ids.len == base_slots

	// restore_side_lane_slot when owner job vanished frees saved_gdn_slot and clears lease.
	owner := sa.submit_request(SubmitReq{
		prompt_tokens:  fault_test_prompt(40, 16)
		max_new_tokens: 8
	}) or { panic('vanished owner submit failed: ${err}') }
	_ := sa.borrow_side_lane_slot(1001, 16, 4) or { panic('vanished owner borrow failed: ${err}') }
	assert sa.side_lane.active_lease.active
	sa.jobs.clear()
	pt.free_sequence(owner)
	mut vanished_err := false
	_ = sa.restore_side_lane_slot() or {
		vanished_err = true
		BorrowedSlotLease{}
	}
	assert vanished_err, 'restore_side_lane_slot must error when owner job is missing'
	assert !sa.side_lane.active_lease.active
	assert pt.free_list.len == base_pages, 'vanished owner restore leaked KV pages'
	assert sa.gdn_mgr.free_ids.len == base_slots, 'vanished owner restore leaked GDN slot: ${sa.gdn_mgr.free_ids.len}/${base_slots}'

	// submit_request with missing snapshot_id must fail and return pages + GDN slot to baseline.
	mut snap_err := false
	_ = sa.submit_request(SubmitReq{
		prompt_tokens:  fault_test_prompt(50, 16)
		max_new_tokens: 4
		snapshot_id:    99999
	}) or {
		snap_err = true
		-1
	}
	assert snap_err
	assert pt.free_list.len == base_pages, 'failed snapshot restore leaked KV pages'
	assert sa.gdn_mgr.free_ids.len == base_slots, 'failed snapshot restore leaked GDN slot'
}

fn test_parse_braid_job_id_strict_positive() {
	assert (parse_braid_job_id('job_1') or { -1 }) == 1
	assert (parse_braid_job_id('job_42') or { -1 }) == 42
	assert (parse_braid_job_id('job_2147483647') or { -1 }) == 2147483647
	assert parse_braid_job_id('job_abc') == none
	assert parse_braid_job_id('job_0') == none
	assert parse_braid_job_id('job_-1') == none
	assert parse_braid_job_id('job_12x') == none
	assert parse_braid_job_id('job_2147483648') == none
	assert parse_braid_job_id('job_') == none
	assert parse_braid_job_id('req_1') == none
	assert parse_braid_job_id('') == none
}

fn test_side_lane_owner_exit_defers_free_while_borrower_live() {
	mut sa, mut pt, mut st := new_fault_test_scheduler(16, 16, 4)
	sa.pt = &pt
	sa.store = unsafe { &st }
	base_pages := pt.free_list.len
	base_slots := sa.gdn_mgr.free_ids.len

	owner := sa.submit_request(SubmitReq{
		prompt_tokens:  fault_test_prompt(60, 20)
		max_new_tokens: 16
	}) or { panic('owner submit failed: ${err}') }
	_ = sa.step_batch() or { panic('owner step failed: ${err}') }
	shared_slot := sa.jobs[0].gdn_slot
	assert shared_slot >= 0
	assert sa.gdn_mgr.free_ids.len == base_slots - 1

	// Register live borrower holding shared_slot.
	lease := sa.borrow_side_lane_slot(2001, 16, 8) or { panic('borrow failed: ${err}') }
	assert lease.borrowed_slot == shared_slot
	sa.jobs << Job{
		id:          2001
		gdn_slot:    shared_slot
		prompt_left: 0
		seq_len:     16
	}

	// Owner preempted while borrower 2001 is live: lease clears, slot stays owned by 2001.
	sa.preempt_job(owner) or { panic('owner preempt failed: ${err}') }
	assert !sa.side_lane.active_lease.active
	assert sa.gdn_mgr.free_ids.len == base_slots - 1, 'owner exit freed slot still held by live borrower'

	// Once borrower 2001 exits, the slot is returned cleanly.
	sa.preempt_job(2001) or { panic('borrower preempt failed: ${err}') }
	sa.reset_radix_cache()
	assert sa.gdn_mgr.free_ids.len == base_slots, 'borrower exit leaked GDN slot'
	assert pt.free_list.len == base_pages, 'owner/borrower exit leaked KV pages'
}
