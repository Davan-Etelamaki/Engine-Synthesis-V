module core

// Borrow-based mid-generation side-lane preemption: serves short utility calls
// by borrowing an active decode job's slot state between chunks/blocks and
// restoring it losslessly once the utility call finishes.

pub struct BorrowedSlotLease {
pub mut:
	borrower_job_id    int
	owner_job_id       int
	borrowed_slot      int = -1
	saved_seq_len      int
	saved_prompt_left  int
	saved_gdn_slot     int = -1
	saved_gdn_ckpt_id  int = -1
	saved_gdn_conv     []f32
	saved_gdn_ssm      []f32
	saved_gdn_base_pos int
	saved_page_ids     []int
	max_utility_tokens int
	active             bool
}

pub struct SideLanePreemptor {
pub mut:
	max_utility_prompt int = 512
	max_utility_output int = 64
	active_lease       BorrowedSlotLease
	borrows_total      u64
	restores_total     u64
	rejects_total      u64
}

pub fn new_side_lane_preemptor() SideLanePreemptor {
	return SideLanePreemptor{}
}

pub fn (p &SideLanePreemptor) is_eligible_utility(prompt_len int, max_new int) bool {
	return prompt_len > 0 && prompt_len <= p.max_utility_prompt && max_new > 0
		&& max_new <= p.max_utility_output
}

pub fn (p &SideLanePreemptor) is_owner_borrowed(owner_job_id int) bool {
	return p.active_lease.active && p.active_lease.owner_job_id == owner_job_id
}

pub fn (p &SideLanePreemptor) is_slot_borrowed(slot_id int) bool {
	return slot_id >= 0 && p.active_lease.active && p.active_lease.borrowed_slot == slot_id
}

// release_owner_exit clears an active borrow lease when the owner job exits
// (cancel/preempt/fault/finish) so the side-lane lease never wedges permanently.
// Callers MUST check whether borrower_job_id still holds saved_gdn_slot before freeing it.
pub fn (mut p SideLanePreemptor) release_owner_exit(owner_job_id int) ?BorrowedSlotLease {
	if !p.active_lease.active || p.active_lease.owner_job_id != owner_job_id {
		return none
	}
	released := p.active_lease
	p.active_lease = BorrowedSlotLease{}
	return released
}

pub fn (mut p SideLanePreemptor) borrow_slot(mut owner_job Job, borrower_job_id int, utility_prompt int, utility_max_new int) !BorrowedSlotLease {
	if p.active_lease.active {
		p.rejects_total++
		return error('side-lane slot already borrowed by job ${p.active_lease.borrower_job_id}')
	}
	if !p.is_eligible_utility(utility_prompt, utility_max_new) {
		p.rejects_total++
		return error('utility request (${utility_prompt} prompt, ${utility_max_new} out) exceeds side-lane caps')
	}
	if owner_job.finished || owner_job.cancelled || owner_job.faulted {
		p.rejects_total++
		return error('owner job ${owner_job.id} is not active')
	}
	if owner_job.gdn_slot < 0 {
		p.rejects_total++
		return error('owner job ${owner_job.id} has no borrowable slot')
	}
	lease := BorrowedSlotLease{
		borrower_job_id:    borrower_job_id
		owner_job_id:       owner_job.id
		borrowed_slot:      owner_job.gdn_slot
		saved_seq_len:      owner_job.seq_len
		saved_prompt_left:  owner_job.prompt_left
		saved_gdn_slot:     owner_job.gdn_slot
		saved_gdn_ckpt_id:  -1
		saved_gdn_conv:     owner_job.gdn_state.conv_state.clone()
		saved_gdn_ssm:      owner_job.gdn_state.ssm_state.clone()
		saved_gdn_base_pos: owner_job.gdn_state.base_seq_pos
		saved_page_ids:     owner_job.page_ids.clone()
		max_utility_tokens: utility_max_new
		active:             true
	}
	// Park owner's live slot reference while borrowed so no step touches it.
	owner_job.gdn_slot = -1
	p.active_lease = lease
	p.borrows_total++
	return lease
}

pub fn (mut p SideLanePreemptor) restore_slot(mut owner_job Job) !BorrowedSlotLease {
	if !p.active_lease.active {
		return error('no active side-lane borrow lease')
	}
	if owner_job.id != p.active_lease.owner_job_id {
		return error('restore mismatch: expected owner ${p.active_lease.owner_job_id}, got ${owner_job.id}')
	}
	restored := p.active_lease
	owner_job.gdn_slot = restored.saved_gdn_slot
	owner_job.seq_len = restored.saved_seq_len
	owner_job.prompt_left = restored.saved_prompt_left
	owner_job.gdn_state.conv_state = restored.saved_gdn_conv.clone()
	owner_job.gdn_state.ssm_state = restored.saved_gdn_ssm.clone()
	owner_job.gdn_state.base_seq_pos = restored.saved_gdn_base_pos
	owner_job.page_ids = restored.saved_page_ids.clone()
	p.active_lease = BorrowedSlotLease{}
	p.restores_total++
	return restored
}

pub fn (mut s Scheduler) ensure_resident_gdn_slot(job_idx int, protected_ids []int) !int {
	if job_idx < 0 || job_idx >= s.jobs.len {
		return error('invalid job index ${job_idx}')
	}
	if s.jobs[job_idx].gdn_slot >= 0
		&& (!s.gdn_mgr.bounded_resident
			|| (s.jobs[job_idx].gdn_slot > 0
				&& (s.gdn_mgr.resident_cap <= 0 || s.jobs[job_idx].gdn_slot < s.gdn_mgr.resident_cap))) {
		s.jobs[job_idx].last_active_step = s.step_counter
		return s.jobs[job_idx].gdn_slot
	}
	sid := s.gdn_mgr.alloc_slot_bounded() or {
		mut victim_idx := -1
		mut oldest_step := u64(0)
		for i := 0; i < s.jobs.len; i++ {
			if i == job_idx {
				continue
			}
			v := s.jobs[i]
			if v.finished || v.cancelled || v.faulted {
				continue
			}
			if v.gdn_slot < 0 || (s.gdn_mgr.bounded_resident && v.gdn_slot == 0) {
				continue
			}
			if v.id in protected_ids || s.side_lane.is_owner_borrowed(v.id) {
				continue
			}
			if s.on_restore_prefix_pages != none && (v.seq_len > 0 || v.prefix_synced_len > 0) {
				continue
			}
			if victim_idx < 0 || v.last_active_step < oldest_step {
				victim_idx = i
				oldest_step = v.last_active_step
			}
		}
		if victim_idx < 0 {
			if s.on_restore_prefix_pages != none {
				return error('no swappable resident gdn slot available (per-slot KV jobs pinned)')
			}
			return error('no swappable resident gdn slot available')
		}
		if snap_fn := s.on_snapshot_milestone {
			ckpt_id := s.next_ckpt_id
			s.next_ckpt_id++
			mut slab := s.gdn_milestones.alloc_slot(ckpt_id, s.jobs[victim_idx].seq_len, []i64{}, 0) or {
				s.drain_evicted_milestone_ckpts()
				return error('ensure_resident_gdn_slot: gdn_milestones.alloc_slot denied ckpt_id=${ckpt_id}')
			}
			s.drain_evicted_milestone_ckpts()
			hist, plen := snap_fn(s.jobs[victim_idx].gdn_slot, slab.gdn_ptr, slab.ple_ptr) or {
				s.evict_gdn_milestone_and_ring(ckpt_id)
				return err
			}
			slab.slot_id_hist = hist
			slab.photon_coarse_len = plen
			if s.jobs[victim_idx].swap_ckpt_id >= 0 {
				s.evict_gdn_milestone_and_ring(s.jobs[victim_idx].swap_ckpt_id)
			}
			s.jobs[victim_idx].swap_ckpt_id = ckpt_id
		} else if s.jobs[victim_idx].seq_len > 0 {
			return error('cannot evict resident gdn_slot=${s.jobs[victim_idx].gdn_slot} of active job=${s.jobs[victim_idx].id} (seq_len=${s.jobs[victim_idx].seq_len}) without on_snapshot_milestone')
		}
		s.gdn_mgr.free_slot(s.jobs[victim_idx].gdn_slot) or {
			eprintln('[scheduler] ERROR: free_slot failed victim=${s.jobs[victim_idx].id} slot=${s.jobs[victim_idx].gdn_slot} ctx=ensure_resident_evict: ${err.msg()}')
			return error('ensure_resident_gdn_slot: free_slot(${s.jobs[victim_idx].gdn_slot}) failed for victim job=${s.jobs[victim_idx].id}: ${err.msg()}')
		}
		s.jobs[victim_idx].gdn_slot = -1
		s.gdn_mgr.alloc_slot_bounded()!
	}
	if s.jobs[job_idx].swap_ckpt_id >= 0 {
		ckpt_id := s.jobs[job_idx].swap_ckpt_id
		if rest_fn := s.on_restore_milestone {
			if slab := s.gdn_milestones.get_slot_pinned(ckpt_id) {
				defer {
					s.gdn_milestones.unpin_slot(ckpt_id)
				}
				rest_fn(sid, slab.gdn_ptr, slab.ple_ptr, slab.slot_id_hist, slab.photon_coarse_len) or {
					mut free_err := ''
					s.gdn_mgr.free_slot(sid) or {
						free_err = '; free_slot(${sid}) failed: ${err.msg()}'
						eprintln('[scheduler] ERROR: free_slot failed sid=${sid} job=${s.jobs[job_idx].id} ctx=restore_milestone: ${err.msg()}')
					}
					return error('${err.msg()}${free_err}')
				}
			} else {
				mut free_err := ''
				s.gdn_mgr.free_slot(sid) or {
					free_err = '; free_slot(${sid}) failed: ${err.msg()}'
					eprintln('[scheduler] ERROR: free_slot failed sid=${sid} job=${s.jobs[job_idx].id} ctx=missing_milestone: ${err.msg()}')
				}
				return error('ensure_resident_gdn_slot: missing milestone ckpt_id=${ckpt_id} for job=${s.jobs[job_idx].id}${free_err}')
			}
		} else {
			mut free_err := ''
			s.gdn_mgr.free_slot(sid) or {
				free_err = '; free_slot(${sid}) failed: ${err.msg()}'
				eprintln('[scheduler] ERROR: free_slot failed sid=${sid} job=${s.jobs[job_idx].id} ctx=no_restore_cb: ${err.msg()}')
			}
			return error('ensure_resident_gdn_slot: cannot restore swap_ckpt_id=${ckpt_id} for job=${s.jobs[job_idx].id} without on_restore_milestone${free_err}')
		}
		s.evict_gdn_milestone_and_ring(ckpt_id)
		s.jobs[job_idx].swap_ckpt_id = -1
	}
	s.jobs[job_idx].gdn_slot = sid
	s.jobs[job_idx].last_active_step = s.step_counter
	return sid
}

pub fn (mut s Scheduler) borrow_side_lane_slot(borrower_job_id int, utility_prompt int, utility_max_new int) !BorrowedSlotLease {
	if s.side_lane.active_lease.active {
		s.side_lane.rejects_total++
		return error('side-lane slot already borrowed by job ${s.side_lane.active_lease.borrower_job_id}')
	}
	if !s.side_lane.is_eligible_utility(utility_prompt, utility_max_new) {
		s.side_lane.rejects_total++
		return error('utility request (${utility_prompt} prompt, ${utility_max_new} out) exceeds side-lane caps')
	}
	for i := 0; i < s.jobs.len; i++ {
		if !s.jobs[i].finished && !s.jobs[i].cancelled && !s.jobs[i].faulted
			&& s.jobs[i].gdn_slot >= 0 {
			slot_id := s.jobs[i].gdn_slot
			mut ckpt_id := -1
			if snap_fn := s.on_snapshot_milestone {
				if s.on_restore_milestone == none {
					s.side_lane.rejects_total++
					return error('cannot borrow live gdn_slot=${slot_id} of job ${s.jobs[i].id} without on_restore_milestone')
				}
				ckpt_id = s.next_ckpt_id
				s.next_ckpt_id++
				mut slab := s.gdn_milestones.alloc_slot(ckpt_id, s.jobs[i].seq_len, []i64{}, 0) or {
					s.drain_evicted_milestone_ckpts()
					s.side_lane.rejects_total++
					return error('failed to allocate GDN milestone slab for borrowed slot ${slot_id} (job ${s.jobs[i].id})')
				}
				s.drain_evicted_milestone_ckpts()
				hist, plen := snap_fn(slot_id, slab.gdn_ptr, slab.ple_ptr) or {
					s.evict_gdn_milestone_and_ring(ckpt_id)
					s.side_lane.rejects_total++
					return err
				}
				slab.slot_id_hist = hist
				slab.photon_coarse_len = plen
				s.gdn_milestones.pin_slot(ckpt_id)
			} else if s.jobs[i].seq_len > 0 && s.jobs[i].gdn_state.conv_state.len == 0
				&& s.jobs[i].gdn_state.ssm_state.len == 0 {
				s.side_lane.rejects_total++
				return error('cannot borrow live gdn_slot=${slot_id} of job ${s.jobs[i].id} without on_snapshot_milestone or host GDN state')
			}
			_ = s.side_lane.borrow_slot(mut s.jobs[i], borrower_job_id, utility_prompt,
				utility_max_new) or {
				if ckpt_id >= 0 {
					s.gdn_milestones.unpin_slot(ckpt_id)
					s.evict_gdn_milestone_and_ring(ckpt_id)
				}
				return err
			}
			s.side_lane.active_lease.saved_gdn_ckpt_id = ckpt_id
			return s.side_lane.active_lease
		}
	}
	s.side_lane.rejects_total++
	return error('no active job available for side-lane slot borrow')
}

fn (s &Scheduler) is_slot_held_by_live_job(job_id int, slot_id int) bool {
	if slot_id < 0 {
		return false
	}
	for j in s.jobs {
		if j.id == job_id && !j.finished && !j.cancelled && !j.faulted && j.gdn_slot == slot_id {
			return true
		}
	}
	return false
}

fn (mut s Scheduler) release_exiting_owner_lease(owner_id int, ctx string) {
	if released := s.side_lane.release_owner_exit(owner_id) {
		if released.saved_gdn_ckpt_id >= 0 {
			s.gdn_milestones.unpin_slot(released.saved_gdn_ckpt_id)
			s.evict_gdn_milestone_and_ring(released.saved_gdn_ckpt_id)
		}
		if released.saved_gdn_slot >= 0 {
			if s.is_slot_held_by_live_job(released.borrower_job_id, released.saved_gdn_slot) {
				eprintln('[scheduler] WARN: owner job ${owner_id} exited while borrower job ${released.borrower_job_id} still holds gdn_slot=${released.saved_gdn_slot} ctx=${ctx}; deferring slot free to borrower')
			} else {
				s.gdn_mgr.free_slot(released.saved_gdn_slot) or {
					eprintln('[scheduler] ERROR: free_slot failed job=${owner_id} slot=${released.saved_gdn_slot} ctx=${ctx}: ${err.msg()}')
				}
			}
		}
	}
}

fn (mut s Scheduler) release_submit_gdn_slot(borrowed_side_lane bool, gdn_slot int, job_id int, ctx string) {
	if borrowed_side_lane {
		_ = s.restore_side_lane_slot() or {
			eprintln('[scheduler] WARN: restore_side_lane_slot failed job=${job_id} ctx=${ctx}: ${err.msg()}')
			BorrowedSlotLease{}
		}
	} else {
		s.gdn_mgr.free_slot(gdn_slot) or {
			eprintln('[scheduler] WARN: free_slot failed job=${job_id} slot=${gdn_slot} ctx=${ctx}: ${err.msg()}')
		}
	}
}

fn (mut s Scheduler) abort_failed_side_lane_restore(owner_idx int, err_msg string) {
	lease := s.side_lane.active_lease
	s.side_lane.active_lease = BorrowedSlotLease{}
	if lease.saved_gdn_ckpt_id >= 0 {
		s.gdn_milestones.unpin_slot(lease.saved_gdn_ckpt_id)
		s.evict_gdn_milestone_and_ring(lease.saved_gdn_ckpt_id)
	}
	if lease.saved_gdn_slot >= 0 {
		if !s.is_slot_held_by_live_job(lease.borrower_job_id, lease.saved_gdn_slot) {
			s.gdn_mgr.free_slot(lease.saved_gdn_slot) or {
				eprintln('[scheduler] WARN: free_slot failed owner=${lease.owner_job_id} slot=${lease.saved_gdn_slot} ctx=restore_abort: ${err.msg()}')
			}
		}
	}
	if owner_idx >= 0 && owner_idx < s.jobs.len && !s.jobs[owner_idx].finished
		&& !s.jobs[owner_idx].cancelled && !s.jobs[owner_idx].faulted {
		fault_out := s.fault_job(owner_idx, 'side_lane_restore', err_msg, 0)
		eprintln('[scheduler] ERROR: side_lane_restore faulted owner=${lease.owner_job_id} job_id=${fault_out.job_id} reason=${fault_out.finish_reason}')
	}
}

pub fn (mut s Scheduler) restore_side_lane_slot() !BorrowedSlotLease {
	if !s.side_lane.active_lease.active {
		return error('no active side-lane borrow lease')
	}
	owner_id := s.side_lane.active_lease.owner_job_id
	for i := 0; i < s.jobs.len; i++ {
		if s.jobs[i].id == owner_id {
			ckpt_id := s.side_lane.active_lease.saved_gdn_ckpt_id
			slot_id := s.side_lane.active_lease.saved_gdn_slot
			if ckpt_id >= 0 {
				rest_fn := s.on_restore_milestone or {
					msg := 'cannot restore borrowed gdn_slot=${slot_id} milestone=${ckpt_id} for owner job ${owner_id} without on_restore_milestone'
					s.abort_failed_side_lane_restore(i, msg)
					return error(msg)
				}
				slab := s.gdn_milestones.get_slot(ckpt_id) or {
					msg := 'borrowed gdn milestone ${ckpt_id} missing for owner job ${owner_id}'
					s.abort_failed_side_lane_restore(i, msg)
					return error(msg)
				}
				rest_fn(slot_id, slab.gdn_ptr, slab.ple_ptr, slab.slot_id_hist, slab.photon_coarse_len) or {
					msg := 'failed to restore borrowed gdn_slot=${slot_id} milestone=${ckpt_id} for owner job ${owner_id}: ${err.msg()}'
					s.abort_failed_side_lane_restore(i, msg)
					return error(msg)
				}
				s.gdn_milestones.unpin_slot(ckpt_id)
				s.evict_gdn_milestone_and_ring(ckpt_id)
			}
			return s.side_lane.restore_slot(mut s.jobs[i])
		}
	}
	if released := s.side_lane.release_owner_exit(owner_id) {
		if released.saved_gdn_ckpt_id >= 0 {
			s.gdn_milestones.unpin_slot(released.saved_gdn_ckpt_id)
			s.evict_gdn_milestone_and_ring(released.saved_gdn_ckpt_id)
		}
		if released.saved_gdn_slot >= 0 {
			if s.is_slot_held_by_live_job(released.borrower_job_id, released.saved_gdn_slot) {
				eprintln('[scheduler] WARN: owner job ${owner_id} vanished while borrower job ${released.borrower_job_id} still holds gdn_slot=${released.saved_gdn_slot}; deferring slot free to borrower')
			} else {
				s.gdn_mgr.free_slot(released.saved_gdn_slot) or {
					eprintln('[scheduler] ERROR: free_slot failed owner=${owner_id} slot=${released.saved_gdn_slot} ctx=restore_owner_vanished: ${err.msg()}')
					return error('borrowed owner job ${owner_id} no longer present; free_slot(${released.saved_gdn_slot}) failed: ${err.msg()}')
				}
			}
		}
	}
	return error('borrowed owner job ${owner_id} no longer present')
}
