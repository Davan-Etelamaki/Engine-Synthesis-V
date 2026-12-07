module kv

pub struct GdnSlotState {
pub:
	slot_id int
pub mut:
	staged_active   bool
	base_seq_pos    int
	stage_tok_count int
	base_ptr        voidptr
	stage_ptr       voidptr
}

pub fn new_gdn_slot_state(slot_id int, base_ptr voidptr, stage_ptr voidptr) GdnSlotState {
	return GdnSlotState{
		slot_id: slot_id
		base_ptr: base_ptr
		stage_ptr: stage_ptr
	}
}

pub fn (mut s GdnSlotState) stage_begin() {
	s.staged_active = true
	s.stage_tok_count = 0
}

pub fn (mut s GdnSlotState) stage_commit(n_accepted int) {
	if s.staged_active {
		s.base_seq_pos += n_accepted
		s.stage_tok_count = 0
		s.staged_active = false
	}
}

pub fn (mut s GdnSlotState) stage_discard() {
	// O(1) drop of speculative scratchpad; committed Base remains untouched.
	s.stage_tok_count = 0
	s.staged_active = false
}
