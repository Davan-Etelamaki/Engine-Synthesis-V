// Regression tests for scheduler_dispatch fault paths: preempt_job, free_slot,
// attach_prefix_pages, and restore_side_lane_slot baseline invariants.
// Verifies exact KV free_list.len, GDN slot counts, and gdn_milestones counts
// return to baseline across preemption and failed-restore paths.
module core

import config
import draft.control
import draft.store
import kv.core as kv_core
import kv.gdn
import os
import storage

@[heap]
struct FaultHookState {
mut:
	fail_snap     bool
	snap_calls    int
	rest_calls    int
	restored_hist []i64
	restored_plen int
}

fn fault_test_prompt(seed u32, length int) []u32 {
	mut p := []u32{cap: length}
	for i in 0 .. length {
		p << seed * u32(1000) + u32(i + 1)
	}
	return p
}

fn count_active_gdn_slabs(c &gdn.GdnMilestoneCache) int {
	mut n := 0
	for s in c.slabs {
		if s.in_use {
			n++
		}
	}
	assert n == c.slab_id_to_idx.len, 'gdn_milestones slab map mismatch: in_use=${n} map=${c.slab_id_to_idx.len}'
	return n
}

fn new_fault_test_scheduler(pool_pages int, page_size int, max_batch int) (Scheduler, kv_core.PageTable, store.MmapStore) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size:   max_batch
		page_size:        page_size
		chunk_size:       64
		draft_tokens:     0
		mtp_draft_tokens: 0
	})
	pt := kv_core.new_page_table(pool_pages, page_size, false, false)
	st := store.new_mmap_store('', 1024)
	mut sa := new_scheduler(cs, unsafe { &st }, &pt)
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

fn test_submit_request_snapshot_restores_gdn_milestone_id() {
	mut sa, mut pt, mut st := new_fault_test_scheduler(16, 16, 4)
	sa.pt = &pt
	sa.store = unsafe { &st }
	base_pages := pt.free_list.len
	base_slots := sa.gdn_mgr.free_ids.len

	p0 := pt.alloc_page(true) or { panic('alloc p0 failed') }
	// Snapshot with default gdn_milestone_id (-1) must fail closed and leak nothing.
	snap_no_ms := pt.create_snapshot([p0], 16, 0)
	assert pt.snapshots[snap_no_ms].gdn_milestone_id == -1
	sa.gdn_milestones.save_with_id(snap_no_ms, [f32(9.0), 9.0], [f32(8.0), 8.0], 16,
		unsafe { nil }, false)
	mut no_ms_err := false
	_ = sa.submit_request(SubmitReq{
		prompt_tokens:  fault_test_prompt(70, 16)
		max_new_tokens: 4
		snapshot_id:    snap_no_ms
	}) or {
		no_ms_err = true
		-1
	}
	assert no_ms_err, 'submit_request must fail closed when snap.gdn_milestone_id < 0'
	assert pt.free_list.len == base_pages - 1, 'missing gdn_milestone_id leaked KV pages'
	assert sa.gdn_mgr.free_ids.len == base_slots, 'missing gdn_milestone_id leaked GDN slot'

	// Snapshot with distinct gdn_milestone_id != snapshot_id restores the exact milestone,
	// not the decoy milestone stored under snap_id.
	ms_id := snap_no_ms + 77
	sa.gdn_milestones.save_with_id(ms_id, [f32(1.25), 2.5], [f32(3.75), 4.0], 16, unsafe { nil },
		false)
	snap_with_ms := pt.create_snapshot_with_milestone([p0], 16, 0, ms_id)
	assert snap_with_ms != ms_id
	sa.gdn_milestones.save_with_id(snap_with_ms, [f32(99.0), 99.0], [f32(88.0), 88.0], 16,
		unsafe { nil }, false)
	jid := sa.submit_request(SubmitReq{
		prompt_tokens:  fault_test_prompt(71, 16)
		max_new_tokens: 4
		snapshot_id:    snap_with_ms
	}) or { panic('submit_request with valid gdn_milestone_id failed: ${err}') }
	assert sa.jobs.len == 1 && sa.jobs[0].id == jid
	assert sa.jobs[0].gdn_state.conv_state == [f32(1.25), 2.5]
	assert sa.jobs[0].gdn_state.ssm_state == [f32(3.75), 4.0]
	assert sa.jobs[0].gdn_state.base_seq_pos == 16
	sa.preempt_job(jid) or { panic('preempt failed: ${err}') }
	pt.release_snapshot(snap_no_ms)
	pt.release_snapshot(snap_with_ms)
	pt.free_page(p0)
	sa.reset_radix_cache()
	assert pt.free_list.len == base_pages
	assert sa.gdn_mgr.free_ids.len == base_slots
}

fn test_side_lane_borrow_restore_preserves_gdn_state_contents() {
	mut sa, mut pt, mut st := new_fault_test_scheduler(16, 16, 4)
	sa.pt = &pt
	sa.store = unsafe { &st }
	base_pages := pt.free_list.len
	base_slots := sa.gdn_mgr.free_ids.len

	// Path A: host GDN state content equality across borrow -> borrower mutate -> restore.
	owner_id := sa.submit_request(SubmitReq{
		prompt_tokens:  fault_test_prompt(80, 16)
		max_new_tokens: 16
	}) or { panic('owner submit failed: ${err}') }
	orig_conv := [f32(1.5), -2.25, 3.75, 4.0]
	orig_ssm := [f32(0.125), 9.5, -7.25, 11.0]
	orig_base_pos := 16
	sa.jobs[0].gdn_state.conv_state = orig_conv.clone()
	sa.jobs[0].gdn_state.ssm_state = orig_ssm.clone()
	sa.jobs[0].gdn_state.base_seq_pos = orig_base_pos
	sa.jobs[0].seq_len = 16

	lease := sa.borrow_side_lane_slot(3001, 16, 8) or { panic('host borrow failed: ${err}') }
	assert lease.active && lease.owner_job_id == owner_id
	assert lease.saved_gdn_conv == orig_conv
	assert lease.saved_gdn_ssm == orig_ssm
	assert lease.saved_gdn_base_pos == orig_base_pos

	// Simulate borrower overwriting the owner's GDN state while parked.
	sa.jobs[0].gdn_state.conv_state = [f32(99.0), 88.0]
	sa.jobs[0].gdn_state.ssm_state = [f32(-55.0), -44.0]
	sa.jobs[0].gdn_state.base_seq_pos = 999

	restored := sa.restore_side_lane_slot() or { panic('host restore failed: ${err}') }
	assert restored.owner_job_id == owner_id
	assert sa.jobs[0].gdn_state.conv_state == orig_conv, 'host conv_state corrupted across side-lane borrow/restore'
	assert sa.jobs[0].gdn_state.ssm_state == orig_ssm, 'host ssm_state corrupted across side-lane borrow/restore'
	assert sa.jobs[0].gdn_state.base_seq_pos == orig_base_pos, 'host base_seq_pos corrupted across side-lane borrow/restore'

	// Path B: fail closed when a live recurrent slot has neither snapshot hook nor host GDN state.
	sa.jobs[0].gdn_state.conv_state = []f32{}
	sa.jobs[0].gdn_state.ssm_state = []f32{}
	mut no_state_err := false
	_ = sa.borrow_side_lane_slot(3002, 16, 8) or {
		no_state_err = true
		BorrowedSlotLease{}
	}
	assert no_state_err, 'borrow_side_lane_slot must fail closed when no GDN snapshot hook or host state exists'
	assert !sa.side_lane.active_lease.active
	assert sa.jobs[0].gdn_slot >= 0
	sa.preempt_job(owner_id) or { panic('owner preempt failed: ${err}') }
	sa.reset_radix_cache()
	assert pt.free_list.len == base_pages
	assert sa.gdn_mgr.free_ids.len == base_slots

	// Path C: device milestone hook snapshots on borrow and restores exact contents on restore.
	mut hook := &FaultHookState{}
	sa.set_milestone_hooks(
		fn [mut hook] (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
			hook.snap_calls++
			return [i64(slot + 10), i64(42)], 7
		},
		fn [mut hook] (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) ! {
			hook.rest_calls++
			hook.restored_hist = hist.clone()
			hook.restored_plen = photon_len
		},
		2,
		16,
		8,
	)
	base_slots_hook := sa.gdn_mgr.free_ids.len
	base_slabs := count_active_gdn_slabs(&sa.gdn_milestones)
	owner2 := sa.submit_request(SubmitReq{
		prompt_tokens:  fault_test_prompt(81, 16)
		max_new_tokens: 16
	}) or { panic('owner2 submit failed: ${err}') }
	sa.jobs[0].seq_len = 16
	lease2 := sa.borrow_side_lane_slot(3003, 16, 8) or { panic('hook borrow failed: ${err}') }
	assert hook.snap_calls == 1
	assert lease2.saved_gdn_ckpt_id >= 0
	assert count_active_gdn_slabs(&sa.gdn_milestones) == base_slabs + 1
	_ = sa.restore_side_lane_slot() or { panic('hook restore failed: ${err}') }
	assert hook.rest_calls == 1
	assert hook.restored_hist == [i64(lease2.borrowed_slot + 10), i64(42)]
	assert hook.restored_plen == 7
	assert count_active_gdn_slabs(&sa.gdn_milestones) == base_slabs, 'hook restore leaked milestone slab'

	sa.preempt_job(owner2) or { panic('owner2 preempt failed: ${err}') }
	sa.reset_radix_cache()
	assert pt.free_list.len == base_pages
	assert sa.gdn_mgr.free_ids.len == base_slots_hook
}

fn test_restore_side_lane_slot_failure_unwedges_frees_and_faults_owner() {
	mut pt := kv_core.new_page_table(32, 16, false, false)
	mut st := store.new_mmap_store('', 2048)
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 4
		page_size:      16
		chunk_size:     32
	})
	mut sa := new_scheduler(cs, unsafe { &st }, &pt)
	sa.set_milestone_hooks(
		fn (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
			return [i64(slot)], 4
		},
		fn (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) ! {
			return error('simulated device restore failure')
		},
		2,
		16,
		8,
	)
	base_slots := sa.gdn_mgr.free_ids.len
	base_slabs := count_active_gdn_slabs(&sa.gdn_milestones)

	owner_id := sa.submit_request(SubmitReq{
		prompt_tokens:  fault_test_prompt(91, 16)
		max_new_tokens: 16
	}) or { panic('owner submit failed: ${err}') }
	sa.jobs[0].seq_len = 16
	lease := sa.borrow_side_lane_slot(4001, 16, 8) or { panic('borrow failed: ${err}') }
	assert lease.active && lease.saved_gdn_ckpt_id >= 0

	mut failed := false
	_ = sa.restore_side_lane_slot() or {
		failed = true
		BorrowedSlotLease{}
	}
	assert failed, 'restore_side_lane_slot must return error on hook failure'
	assert !sa.side_lane.active_lease.active, 'side_lane lease must be cleared after failed restore'
	assert count_active_gdn_slabs(&sa.gdn_milestones) == base_slabs, 'failed restore leaked pinned milestone slab'
	assert sa.gdn_mgr.free_ids.len == base_slots, 'failed restore leaked unowned GDN slot'
	assert sa.jobs[0].id == owner_id && sa.jobs[0].faulted && sa.jobs[0].finished
		&& sa.jobs[0].finish_reason == 'fault', 'owner job must be cleanly faulted on restore failure'
}

fn test_ensure_free_pages_protecting_stops_without_demoting_protected_pages() {
	mut pt := kv_core.new_page_table(4, 16, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 4
		page_size:      16
		chunk_size:     32
	})
	mut sa := new_scheduler(cs, unsafe { &st }, &pt)
	jid1 := sa.submit_request(SubmitReq{
		prompt_tokens:  fault_test_prompt(101, 32)
		max_new_tokens: 4
	}) or { panic('jid1 submit failed: ${err}') }
	// Single active job (s.jobs.len == 1 so Braid preemption is skipped) plus an
	// unprotected sequence in pt so all 4 pages are active (ref_count == 1).
	unprotected_seq := 999
	pt.append_tokens_kv(jid1, fault_test_prompt(101, 32)) or { panic(err) }
	pt.append_tokens_kv(unprotected_seq, fault_test_prompt(201, 32)) or { panic(err) }
	assert pt.free_list.len == 0

	// Active pages have ref_count == 1, so demote_to_ram does not reclaim free_list pages.
	// ensure_free_pages_protecting must NOT demote protected jid1 and must stop after 1 non-reclaiming step.
	ok := sa.ensure_free_pages_protecting(1, [jid1])
	assert !ok
	for pid in pt.seq_pages[jid1] {
		assert pt.pages[pid].tier == .vram, 'protected job page ${pid} was demoted'
	}
	mut unprot_vram := 0
	for pid in pt.seq_pages[unprotected_seq] {
		if pt.pages[pid].tier == .vram {
			unprot_vram++
		}
	}
	assert unprot_vram >= 1, 'ensure_free_pages_protecting demoted all pages without freeing free_list'
}

struct PlainSpecProbe {
mut:
	draft_lens []int
}

fn test_scheduler_step_plain_spec_policy_proposes_zero_draft_tokens() {
	mut pt := kv_core.new_page_table(16, 16, false, false)
	mut st := store.new_mmap_store('', 2048)
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 4
		page_size:      16
		chunk_size:     32
		draft_tokens:   4
	})
	mut sa := new_scheduler(cs, unsafe { &st }, &pt)
	// Force spec_ctrl to return .plain with draft_width == 0 via disabled econ_gate.
	sa.spec_ctrl = control.new_spec_controller(4, true, false)
	sa.spec_ctrl.spec_armed = true
	sa.spec_ctrl.econ_gate.state = .disabled

	mut probe := &PlainSpecProbe{}
	sa.set_forward_fn(fn [mut probe] (r ForwardVerifyInput) !ForwardVerifyOutput {
		if !r.is_prefill {
			probe.draft_lens << r.draft_tokens.len
		}
		return ForwardVerifyOutput{
			next_token: 14
			mtp_tokens: [u32(15), 16, 17]
		}
	})
	_ := sa.submit_request(SubmitReq{
		prompt_tokens:  [u32(10), 11, 12, 13]
		max_new_tokens: 4
	}) or { panic(err) }
	// Step 1: prefill (emits mtp_tokens [15, 16, 17] for next decode step).
	// Step 2: decode with .plain policy -> must propose 0 draft tokens, not 1.
	_ = sa.step_batch() or { panic(err) }
	_ = sa.step_batch() or { panic(err) }
	assert probe.draft_lens.len >= 1
	assert probe.draft_lens[0] == 0, 'expected 0 draft tokens under .plain policy, got ${probe.draft_lens[0]}'
}

fn test_reset_radix_cache_clears_pending_disk_persists_and_preserves_hooks() {
	mut pt := kv_core.new_page_table(8, 16, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 4
		page_size:      16
		chunk_size:     32
	})
	mut sa := new_scheduler(cs, unsafe { &st }, &pt)
	sa.pending_disk_persists << PendingDiskPersist{
		nch:      0x1234
		ckpt_id:  -1
		page_ids: [1]
		chashes:  [u64(0x1234)]
	}
	mut cb_called := 0
	cb := fn [mut cb_called] (ckpt_id int) {
		cb_called += ckpt_id
	}
	sa.radix_tree.on_evict_gdn_ckpt = cb
	orig_seal := sa.radix_tree.seal_slot

	sa.reset_radix_cache()
	assert sa.pending_disk_persists.len == 0, 'reset_radix_cache must clear pending_disk_persists'
	assert voidptr(sa.radix_tree.seal_slot) == voidptr(orig_seal), 'reset_radix_cache must preserve seal_slot'
	assert sa.radix_tree.on_evict_gdn_ckpt != unsafe { nil }, 'reset_radix_cache must preserve on_evict_gdn_ckpt'
}

fn test_submit_request_evicts_gdn_slot_zero_when_pool_full() {
	mut pt := kv_core.new_page_table(16, 16, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 4
		page_size:      16
		chunk_size:     32
	})
	mut sa := new_scheduler(cs, unsafe { &st }, &pt)
	// Single-slot GDN pool forces slot 0 to be the sole eviction candidate.
	sa.gdn_mgr = gdn.new_gdn_state_manager(1, 16, false)

	jid1 := sa.submit_request(SubmitReq{
		prompt_tokens:  [u32(10), 11, 12, 13]
		max_new_tokens: 4
	}) or { panic('jid1 submit failed: ${err}') }
	idx1 := sa.find_job_idx(jid1)
	assert idx1 >= 0
	assert sa.jobs[idx1].gdn_slot == 0
	assert sa.jobs[idx1].seq_len == 0

	// Must include slot 0 (j.gdn_slot >= 0) during eviction ranking and reassign it to jid2.
	// enforce_cap=false bypasses the batch-size cap (1) so submit reaches GDN slot eviction.
	jid2 := sa.submit_request_at(SubmitReq{
		prompt_tokens:  [u32(20), 21, 22, 23]
		max_new_tokens: 4
	}, -1, false) or { panic('jid2 submit failed to evict gdn_slot 0: ${err}') }
	idx1_after := sa.find_job_idx(jid1)
	idx2 := sa.find_job_idx(jid2)
	assert idx1_after >= 0 && sa.jobs[idx1_after].gdn_slot == -1
	assert idx2 >= 0 && sa.jobs[idx2].gdn_slot == 0
}

fn test_compute_prefix_fill_key_from_accepts_seed_len_equal_page_size() {
	ps := 4
	tokens := [u32(1), 2, 3, 4, 5, 6, 7, 8, 9]
	salt_hash := u64(0x1111)
	seed_hash := u64(0x2222)
	// Independent expected hash: page 1 ([5, 6, 7, 8]) chained directly onto seed_hash.
	mut bh1 := u64(0xcbf29ce484222325)
	for i := ps; i < 2 * ps; i++ {
		bh1 ^= u64(tokens[i])
		bh1 *= u64(0x100000001b3)
	}
	mut exp_seeded := kv_core.chain_page_hash(seed_hash, bh1)
	if exp_seeded == 0 {
		exp_seeded = 1
	}
	h_seeded, tlen_seeded := compute_prefix_fill_key_from(tokens, ps, salt_hash, seed_hash, ps)
	h_unseeded, tlen_unseeded := compute_prefix_fill_key_from(tokens, ps, salt_hash, 0, 0)
	assert tlen_seeded == 8 && tlen_unseeded == 8
	assert h_seeded == exp_seeded
	assert h_seeded != h_unseeded
}

fn test_sync_runtime_knobs_spec_armed_asymmetric_arms() {
	mut sa, mut pt, mut st := new_fault_test_scheduler(8, 16, 4)
	sa.pt = &pt
	sa.store = unsafe { &st }

	// Arm 1: true || false (has_dflash=true via draft_model_dir, has_mtp=false via draft_mode='off').
	sa.spec_ctrl = control.new_spec_controller(15, true, false)
	sa.spec_ctrl.spec_armed = false
	sa.sync_runtime_knobs(config.RuntimeConfig{
		draft_mode:       'off'
		draft_model_dir:  'dflash_dir'
		draft_tokens:     0
		mtp_draft_tokens: 0
	})
	assert sa.spec_ctrl.spec_armed, 'true || false must arm spec_ctrl'

	// Arm 2: false || true (has_dflash=false, has_mtp=true via draft_mode='mtp').
	sa.spec_ctrl = control.new_spec_controller(8, false, true)
	sa.spec_ctrl.spec_armed = false
	sa.sync_runtime_knobs(config.RuntimeConfig{
		draft_mode:       'mtp'
		draft_model_dir:  ''
		draft_tokens:     0
		mtp_draft_tokens: 0
	})
	assert sa.spec_ctrl.spec_armed, 'false || true must arm spec_ctrl'

	// Arm 3: false || false (both disabled) must clear spec_armed.
	sa.spec_ctrl = control.new_spec_controller(8, false, false)
	sa.spec_ctrl.spec_armed = true
	sa.sync_runtime_knobs(config.RuntimeConfig{
		draft_mode:       'off'
		draft_model_dir:  ''
		draft_tokens:     0
		mtp_draft_tokens: 0
	})
	assert !sa.spec_ctrl.spec_armed, 'false || false must disarm spec_ctrl'
}

fn test_submit_request_partial_offloaded_prefix_drops_only_missing_node() {
	ps := 4
	mut sa, mut pt, mut st := new_fault_test_scheduler(16, ps, 4)
	sa.pt = &pt
	pt.max_ram_bytes = 4096
	sa.radix_tree.tier_pt = &pt
	sa.store = unsafe { &st }
	sa.set_milestone_hooks(
		fn (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
			return [i64(slot)], 0
		},
		fn (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) ! {},
		2,
		16,
		8,
	)
	sa.on_import_kv_page = fn (pid int, payload []u8) ! {}

	ckpt_id := 501
	_ := sa.gdn_milestones.alloc_slot(ckpt_id, 8, []i64{}, 0) or { panic('alloc_slot failed') }
	p0 := pt.alloc_page(true) or { panic('alloc p0 failed') }
	p1 := pt.alloc_page(false) or { panic('alloc p1 failed') }
	pref := [u32(10), 11, 12, 13, 20, 21, 22, 23]
	leaf_idx, _ := sa.radix_tree.insert_prefix_with_state_tracked(pref, [p0, p1], ps, ckpt_id, 0)
	ev := sa.radix_tree.evict_vram_lru_to_offload(2, fn (idx int, bh u64) u64 {
		return u64(idx) * 1000 + (bh & 0xff) + 1
	})
	assert ev.len == 2 && ev[0].node_idx == leaf_idx
	parent_idx := ev[1].node_idx

	m_off := sa.radix_tree.match_prefix_full([u32(10), 11, 12, 13, 20, 21, 22, 23, 99], ps)
	assert m_off.offloaded_hashes.len == 2
	ph0 := m_off.offloaded_hashes[0]
	assert ph0 != 0 && m_off.offloaded_hashes[1] != 0
	// Store ONLY page 0 so payloads[0].len > 0 (keep) and payloads[1].len == 0 (drop).
	pt.store_offloaded_prefix_page(ph0, [u8(0xab), 0xcd, 0xef, 0x01]) or {
		panic('store ph0 failed: ${err}')
	}

	jid := sa.submit_request(SubmitReq{
		prompt_tokens:  [u32(10), 11, 12, 13, 20, 21, 22, 23, 99]
		max_new_tokens: 4
	}) or { panic('submit failed: ${err}') }
	assert jid > 0
	assert sa.radix_tree.nodes[parent_idx].alive, 'present offloaded page 0 must stay alive'
	assert !sa.radix_tree.nodes[leaf_idx].alive, 'missing offloaded page 1 must be dropped'
}

struct SuffixDraftProbe {
mut:
	draft_lens []int
	reject_all bool
	reply_tok  u32 = 20
}

fn test_flush_pending_disk_persistence_retry_and_drop() {
	tmp_dir := os.join_path(os.temp_dir(), 'esv_sched_persist_retry_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut dt := storage.new_disk_tier(tmp_dir, 1)
	defer {
		dt.close_all()
	}
	mut sa, mut pt, mut st := new_fault_test_scheduler(16, 16, 4)
	pt.attach_disk_tier(&dt)
	pt.dual_stream_dma = true
	sa.pt = &pt
	sa.radix_tree.tier_pt = &pt
	sa.store = unsafe { &st }
	sa.set_milestone_hooks(
		fn (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
			return [i64(slot)], 0
		},
		fn (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) ! {},
		6,
		16,
		8,
	)
	sa.gdn_milestones.attach_disk_tier(&dt)
	for cid in [101, 102, 103, 104, 105] {
		_ := sa.gdn_milestones.alloc_slot(cid, 8, []i64{}, 0) or { panic('alloc_slot ${cid} failed') }
	}
	sa.on_export_kv_page = fn (pid int) ![]u8 {
		if pid == 99 {
			return []u8{len: 1024 * 1024 + 1}
		}
		return [u8(1), 2, 3, 4]
	}

	// (a) Transient busy re-queues with retries++, breaks out of current pass, then succeeds.
	sa.pending_disk_persists << PendingDiskPersist{
		nch:      0x1111
		ckpt_id:  101
		page_ids: [1]
		chashes:  [u64(0xa1)]
	}
	sa.pending_disk_persists << PendingDiskPersist{
		nch:      0x2222
		ckpt_id:  102
		page_ids: [2]
		chashes:  [u64(0xa2)]
	}
	dt.demand_reads_active = 1
	assert sa.flush_pending_disk_persistence(2) == 0
	assert sa.pending_disk_persists.len == 2
	assert sa.pending_disk_persists[0].nch == 0x2222
	assert sa.pending_disk_persists[1].nch == 0x1111
	assert sa.pending_disk_persists[1].retries == 1
	dt.demand_reads_active = 0
	assert sa.flush_pending_disk_persistence(2) == 2
	assert sa.pending_disk_persists.len == 0
	assert pt.has_disk_page(u64(0xa1)) && pt.has_disk_page(u64(0xa2))

	// (b) Exact retry boundary: retries == 2 re-queues to 3; retries == 3 drops.
	sa.pending_disk_persists << PendingDiskPersist{
		nch:      0x3333
		ckpt_id:  103
		page_ids: [3]
		chashes:  [u64(0xa3)]
		retries:  2
	}
	dt.demand_reads_active = 1
	assert sa.flush_pending_disk_persistence(1) == 0
	assert sa.pending_disk_persists.len == 1
	assert sa.pending_disk_persists[0].retries == 3
	assert sa.flush_pending_disk_persistence(1) == 0
	assert sa.pending_disk_persists.len == 0

	// (c) Permanent failure (missing milestone slot) drops even while demand_reads_active == 1.
	sa.pending_disk_persists << PendingDiskPersist{
		nch:      0x4444
		ckpt_id:  99999
		page_ids: [4]
		chashes:  [u64(0xa4)]
	}
	assert sa.flush_pending_disk_persistence(1) == 0
	assert sa.pending_disk_persists.len == 0

	// (c2) Hard I/O error from put_disk_page_background (>1 MiB limit) drops without re-queue.
	dt.demand_reads_active = 0
	sa.pending_disk_persists << PendingDiskPersist{
		nch:      0x5555
		ckpt_id:  105
		page_ids: [99]
		chashes:  [u64(0xa5)]
	}
	assert sa.flush_pending_disk_persistence(1) == 0
	assert sa.pending_disk_persists.len == 0

	// (c3) Missing on_export_kv_page drops when chashes.len > 0, succeeds when chashes.len == 0.
	sa.on_export_kv_page = none
	sa.pending_disk_persists << PendingDiskPersist{
		nch:      0x6666
		ckpt_id:  104
		page_ids: [5]
		chashes:  [u64(0xa6)]
	}
	assert sa.flush_pending_disk_persistence(1) == 0
	assert sa.pending_disk_persists.len == 0
	sa.pending_disk_persists << PendingDiskPersist{
		nch:     0x7777
		ckpt_id: 104
	}
	assert sa.flush_pending_disk_persistence(1) == 1
	assert sa.pending_disk_persists.len == 0

	// (d) Mismatched lengths, ch==0 skip, empty export skip, and radix disk_persisted state.
	mut exp_calls := [0]
	sa.on_export_kv_page = fn [mut exp_calls] (pid int) ![]u8 {
		exp_calls[0]++
		if pid == 88 {
			return []u8{}
		}
		return [u8(9), 8, 7, 6]
	}
	sa.pending_disk_persists << PendingDiskPersist{
		nch:      0x8881
		ckpt_id:  104
		page_ids: [10]
		chashes:  [u64(0xb1), u64(0xb2)]
	}
	assert sa.flush_pending_disk_persistence(1) == 1
	assert exp_calls[0] == 1
	assert pt.has_disk_page(u64(0xb1)) && !pt.has_disk_page(u64(0xb2))

	exp_calls[0] = 0
	sa.pending_disk_persists << PendingDiskPersist{
		nch:      0x8882
		ckpt_id:  104
		page_ids: [77]
		chashes:  [u64(0)]
	}
	assert sa.flush_pending_disk_persistence(1) == 1
	assert exp_calls[0] == 0

	exp_calls[0] = 0
	sa.pending_disk_persists << PendingDiskPersist{
		nch:      0x8883
		ckpt_id:  104
		page_ids: [88]
		chashes:  [u64(0xb4)]
	}
	assert sa.flush_pending_disk_persistence(1) == 1
	assert exp_calls[0] == 1 && !pt.has_disk_page(u64(0xb4))

	p0 := pt.alloc_page(true) or { panic('alloc p0 failed') }
	mut rtoks := []u32{len: 16}
	for i in 0 .. 16 {
		rtoks[i] = u32(71 + i)
	}
	r_idx, _ := sa.radix_tree.insert_prefix_with_state_tracked(rtoks, [p0], 16, 104, 0)
	assert r_idx >= 1
	rnch := sa.radix_tree.node_chained_hash(r_idx)
	assert !sa.radix_tree.nodes[r_idx].disk_persisted
	// Run perm_fail before rnch slab is persisted to DiskTier.
	dt.demand_reads_active = 0
	sa.pending_disk_persists << PendingDiskPersist{
		nch:      rnch
		ckpt_id:  99999
		page_ids: [11]
		chashes:  [u64(0xb6)]
	}
	assert sa.flush_pending_disk_persistence(1) == 0
	assert !sa.radix_tree.nodes[r_idx].disk_persisted
	dt.demand_reads_active = 1
	sa.pending_disk_persists << PendingDiskPersist{
		nch:      rnch
		ckpt_id:  104
		page_ids: [11]
		chashes:  [u64(0xb5)]
		retries:  3
	}
	assert sa.flush_pending_disk_persistence(1) == 0
	assert !sa.radix_tree.nodes[r_idx].disk_persisted
	sa.pending_disk_persists << PendingDiskPersist{
		nch:      rnch
		ckpt_id:  104
		page_ids: [11]
		chashes:  [u64(0xb5)]
	}
	assert sa.flush_pending_disk_persistence(1) == 0
	assert !sa.radix_tree.nodes[r_idx].disk_persisted
	dt.demand_reads_active = 0
	assert sa.flush_pending_disk_persistence(1) == 1
	assert sa.radix_tree.nodes[r_idx].disk_persisted
}

fn test_suffix_drafter_failed_pair_suppression() {
	mut pt := kv_core.new_page_table(16, 16, false, false)
	mut st := store.new_mmap_store('', 2048)
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size:        4
		page_size:             16
		chunk_size:            64
		draft_tokens:          4
		hybrid_tokens:         4
		mtp_draft_tokens:      0
		gs_mmap_enabled:       false
		suffix_replay_enabled: false
	})
	mut sa := new_scheduler(cs, unsafe { &st }, &pt)
	for _ in 0 .. 5 {
		sa.suffix_drafter.ingest([u32(10), 20, 30, 40, 50])
		sa.suffix_drafter.ingest([u32(11), 21, 31, 41, 51])
	}
	mut probe := &SuffixDraftProbe{
		reject_all: true
		reply_tok:  20
	}
	sa.set_forward_fn(fn [mut probe] (r ForwardVerifyInput) !ForwardVerifyOutput {
		if !r.is_prefill {
			probe.draft_lens << r.draft_tokens.len
		}
		return ForwardVerifyOutput{
			accepted_count: if probe.reject_all { 0 } else { r.draft_tokens.len }
			next_token:     probe.reply_tok
		}
	})

	// Step A: accepted == 0 && proposed > 0 records trailing bigram (10, 20).
	j1 := sa.submit_request(SubmitReq{
		prompt_tokens:  [u32(10), 20, 10]
		max_new_tokens: 4
		temperature:    0.7
	}) or { panic(err) }
	_ = sa.step_batch() or { panic(err) }
	_ = sa.step_batch() or { panic(err) }
	assert probe.draft_lens.len == 1 && probe.draft_lens[0] > 0
	assert sa.failed_pairs.is_failed_pair(10, 20)
	assert !sa.failed_pairs.is_failed_pair(11, 21)
	sa.preempt_job(j1) or { panic(err) }

	// Step B: exact j.tokens.len == 2 boundary suppresses (10, 20).
	probe.draft_lens.clear()
	probe.reply_tok = 20
	j2 := sa.submit_request(SubmitReq{
		prompt_tokens:  [u32(10), 20]
		max_new_tokens: 4
		temperature:    0.7
	}) or { panic(err) }
	_ = sa.step_batch() or { panic(err) }
	j2_idx := sa.find_job_idx(j2)
	assert j2_idx >= 0 && sa.jobs[j2_idx].tokens.len == 2
	_ = sa.step_batch() or { panic(err) }
	assert probe.draft_lens.len == 1 && probe.draft_lens[0] == 0
	sa.preempt_job(j2) or { panic(err) }

	// Step C: different bigram (11, 21) at j.tokens.len == 2 is NOT suppressed.
	probe.draft_lens.clear()
	probe.reply_tok = 21
	j3 := sa.submit_request(SubmitReq{
		prompt_tokens:  [u32(11), 21]
		max_new_tokens: 4
		temperature:    0.7
	}) or { panic(err) }
	_ = sa.step_batch() or { panic(err) }
	_ = sa.step_batch() or { panic(err) }
	assert probe.draft_lens.len == 1 && probe.draft_lens[0] > 0
	sa.preempt_job(j3) or { panic(err) }

	// Step D: reset_radix_cache clears failed_pairs and restores (10, 20) proposal.
	sa.reset_radix_cache()
	assert !sa.failed_pairs.is_failed_pair(10, 20)
	probe.draft_lens.clear()
	probe.reply_tok = 20
	_ := sa.submit_request(SubmitReq{
		prompt_tokens:  [u32(10), 20]
		max_new_tokens: 4
		temperature:    0.7
	}) or { panic(err) }
	_ = sa.step_batch() or { panic(err) }
	_ = sa.step_batch() or { panic(err) }
	assert probe.draft_lens.len == 1 && probe.draft_lens[0] > 0
}
