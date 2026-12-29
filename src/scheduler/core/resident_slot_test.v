// Scope: Behavioral tests for Scheduler.ensure_resident_gdn_slot allocation, bounds, and swap-eviction.
// Targets: Scheduler.ensure_resident_gdn_slot.
// Invariants: invalid job_idx errors; resident slot reused; non-protected oldest victim evicted with milestone snapshot/restore; protected or active unsnapshotted victim refused.
// Roofline: O(active_jobs) victim scan on slot exhaustion.
module core

import config
import draft.store
import kv.core as kv_core
import kv.gdn

@[heap]
struct SlotHookProbe {
mut:
	snapped  int
	restored int
}

fn test_ensure_resident_gdn_slot_bounds_and_reuse() {
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 4
		max_seq_len:    4096
		gdn_staged:     true
	})
	mut st := store.new_mmap_store('', 1024)
	mut pt := kv_core.new_page_table(32, 256, true, true)
	mut s := new_scheduler(cs, unsafe { &st }, &pt)

	// Invalid job indices must fail loudly.
	if _ := s.ensure_resident_gdn_slot(-1, []int{}) {
		assert false, 'expected error for negative job_idx'
	}
	if _ := s.ensure_resident_gdn_slot(0, []int{}) {
		assert false, 'expected error for out-of-range job_idx'
	}

	j0 := s.submit_request(SubmitReq{
		prompt_tokens:  [u32(1), 2, 3]
		max_new_tokens: 4
	}) or { panic(err) }
	mut idx0 := -1
	for i, j in s.jobs {
		if j.id == j0 {
			idx0 = i
			break
		}
	}
	assert idx0 >= 0
	s.jobs[idx0].gdn_slot = -1
	s.step_counter = 7
	sid0 := s.ensure_resident_gdn_slot(idx0, []int{}) or { panic(err) }
	assert sid0 >= 0
	assert s.jobs[idx0].gdn_slot == sid0
	assert s.jobs[idx0].last_active_step == 7

	// Second call reuses the same slot and advances last_active_step.
	s.step_counter = 11
	sid0_again := s.ensure_resident_gdn_slot(idx0, []int{}) or { panic(err) }
	assert sid0_again == sid0
	assert s.jobs[idx0].last_active_step == 11
}

fn test_ensure_resident_gdn_slot_eviction_and_milestone_restore() {
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 2
		max_seq_len:    4096
		gdn_staged:     true
	})
	mut st := store.new_mmap_store('', 1024)
	mut pt := kv_core.new_page_table(32, 256, true, true)
	mut s := new_scheduler(cs, unsafe { &st }, &pt)
	mut probe := &SlotHookProbe{}
	_ = s.submit_request(SubmitReq{ prompt_tokens: [u32(10), 11], max_new_tokens: 4 }) or { panic(err) }
	_ = s.submit_request(SubmitReq{ prompt_tokens: [u32(12), 13], max_new_tokens: 4 }) or { panic(err) }
	assert s.jobs.len == 2

	s.set_milestone_hooks(fn [mut probe] (slot int, gdn_ptr voidptr, ple_ptr voidptr) !([]i64, int) {
		probe.snapped++
		return [i64(slot), i64(probe.snapped)], 3
	}, fn [mut probe] (slot int, gdn_ptr voidptr, ple_ptr voidptr, hist []i64, plen int) ! {
		assert slot >= 0
		assert plen == 3
		assert hist.len == 2
		probe.restored++
	}, 4, 64, 64)

	// Reset GDN pool so bounded_resident reserves slot 0 and leaves slot 1 as the sole swappable slot.
	s.gdn_mgr = gdn.new_gdn_state_manager(2, 16, true)
	s.gdn_mgr.enable_bounded_resident_pool(2)
	s.jobs[0].gdn_slot = -1
	s.jobs[0].seq_len = 5
	s.jobs[0].last_active_step = 1
	s.jobs[1].gdn_slot = -1
	s.jobs[1].seq_len = 5
	s.jobs[1].last_active_step = 2

	slot_a := s.ensure_resident_gdn_slot(0, []int{}) or { panic(err) }
	assert slot_a == 1

	// If job 0 is protected, job 1 cannot find any swappable victim.
	if _ := s.ensure_resident_gdn_slot(1, [s.jobs[0].id]) {
		assert false, 'expected error when only victim is protected'
	}

	// Unprotected eviction snapshots job 0 and assigns slot 1 to job 1.
	slot_b := s.ensure_resident_gdn_slot(1, []int{}) or { panic(err) }
	assert slot_b == 1
	assert probe.snapped == 1
	assert s.jobs[0].gdn_slot == -1
	assert s.jobs[0].swap_ckpt_id >= 0

	// Bringing job 0 back snapshots job 1 and restores job 0's milestone.
	slot_a2 := s.ensure_resident_gdn_slot(0, []int{}) or { panic(err) }
	assert slot_a2 == 1
	assert probe.snapped == 2
	assert probe.restored == 1
	assert s.jobs[0].swap_ckpt_id == -1
}

fn test_ensure_resident_gdn_slot_refuses_unsnapshotted_eviction() {
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 2
		max_seq_len:    4096
		gdn_staged:     true
	})
	mut st := store.new_mmap_store('', 1024)
	mut pt := kv_core.new_page_table(32, 256, true, true)
	mut s := new_scheduler(cs, unsafe { &st }, &pt)
	_ = s.submit_request(SubmitReq{ prompt_tokens: [u32(1)], max_new_tokens: 2 }) or { panic(err) }
	_ = s.submit_request(SubmitReq{ prompt_tokens: [u32(2)], max_new_tokens: 2 }) or { panic(err) }
	s.gdn_mgr = gdn.new_gdn_state_manager(2, 16, true)
	s.gdn_mgr.enable_bounded_resident_pool(2)
	s.jobs[0].gdn_slot = -1
	s.jobs[0].seq_len = 4
	s.jobs[1].gdn_slot = -1
	s.jobs[1].seq_len = 4
	_ = s.ensure_resident_gdn_slot(0, []int{}) or { panic(err) }
	if _ := s.ensure_resident_gdn_slot(1, []int{}) {
		assert false, 'expected error when evicting seq_len>0 job without on_snapshot_milestone'
	}
}

fn test_side_lane_preemptor_is_slot_borrowed_and_release_owner_exit() {
	mut p := new_side_lane_preemptor()
	assert !p.is_slot_borrowed(-1)
	assert !p.is_slot_borrowed(3)
	assert p.release_owner_exit(42) == none

	mut owner := Job{
		id:          42
		gdn_slot:    3
		seq_len:     12
		prompt_left: 0
		page_ids:    [1, 2]
	}
	lease := p.borrow_slot(mut owner, 99, 16, 8) or { panic(err) }
	assert lease.borrowed_slot == 3
	assert p.is_slot_borrowed(3)
	assert !p.is_slot_borrowed(4)
	assert !p.is_slot_borrowed(-1)

	// Releasing a non-owner must leave the active lease untouched.
	assert p.release_owner_exit(999) == none
	assert p.is_slot_borrowed(3)

	// Releasing the actual owner clears the lease and returns it.
	released := p.release_owner_exit(42) or {
		assert false, 'expected released lease for owner 42'
		return
	}
	assert released.owner_job_id == 42
	assert released.borrower_job_id == 99
	assert released.borrowed_slot == 3
	assert !p.is_slot_borrowed(3)
	assert !p.active_lease.active
}
