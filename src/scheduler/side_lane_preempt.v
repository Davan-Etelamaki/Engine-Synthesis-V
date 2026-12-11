module scheduler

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
	owner_job.page_ids = restored.saved_page_ids.clone()
	p.active_lease = BorrowedSlotLease{}
	p.restores_total++
	return restored
}
