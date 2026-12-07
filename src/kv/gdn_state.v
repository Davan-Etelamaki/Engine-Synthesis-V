module kv

pub struct GdnCheckpoint {
pub:
	seq_pos   int
	conv_data []f32
	ssm_data  []f32
}

pub struct GdnSlotState {
pub:
	slot_id     int
	state_elems int = 16
pub mut:
	allocated        bool
	staged_mode      bool = true
	staged_active    bool
	base_seq_pos     int
	stage_tok_count  int
	base_ptr         voidptr = unsafe { nil }
	stage_ptr        voidptr = unsafe { nil }
	conv_state       []f32
	ssm_state        []f32
	stage_conv_state []f32
	stage_ssm_state  []f32
	checkpoints      map[int]GdnCheckpoint
	history          []GdnCheckpoint
}

pub struct GdnStateManager {
pub:
	max_slots   int
	state_elems int = 16
	staged_mode bool = true
pub mut:
	slots     []GdnSlotState
	free_ids  []int
}

pub fn new_gdn_slot_state(slot_id int, base_ptr voidptr, stage_ptr voidptr) GdnSlotState {
	return GdnSlotState{
		slot_id: slot_id
		allocated: true
		staged_mode: true
		base_ptr: base_ptr
		stage_ptr: stage_ptr
		conv_state: []f32{len: 16}
		ssm_state: []f32{len: 16}
		stage_conv_state: []f32{len: 16}
		stage_ssm_state: []f32{len: 16}
		checkpoints: map[int]GdnCheckpoint{}
		history: []GdnCheckpoint{}
	}
}

pub fn (mut s GdnSlotState) stage_begin() {
	if s.staged_mode {
		s.staged_active = true
		s.stage_tok_count = 0
		for i := 0; i < s.conv_state.len && i < s.stage_conv_state.len; i++ {
			s.stage_conv_state[i] = s.conv_state[i]
		}
		for i := 0; i < s.ssm_state.len && i < s.stage_ssm_state.len; i++ {
			s.stage_ssm_state[i] = s.ssm_state[i]
		}
	} else {
		// Non-staged fallback saves a rewind point before speculative tokens mutate Base
		s.history << GdnCheckpoint{
			seq_pos: s.base_seq_pos
			conv_data: s.conv_state.clone()
			ssm_data: s.ssm_state.clone()
		}
		s.staged_active = false
		s.stage_tok_count = 0
	}
}

pub fn (mut s GdnSlotState) advance_tokens(tokens []u32) {
	if tokens.len == 0 {
		return
	}
	if s.staged_mode && s.staged_active {
		for tok in tokens {
			idx := int(tok % u32(s.stage_conv_state.len))
			s.stage_conv_state[idx] += f32(0.01)
			s.stage_ssm_state[idx] = s.stage_ssm_state[idx] * f32(0.95) + f32(tok % 100) * f32(0.001)
			s.stage_tok_count++
		}
		return
	}
	for tok in tokens {
		s.history << GdnCheckpoint{
			seq_pos: s.base_seq_pos
			conv_data: s.conv_state.clone()
			ssm_data: s.ssm_state.clone()
		}
		if s.history.len > 64 {
			s.history.delete(0)
		}
		idx := int(tok % u32(s.conv_state.len))
		s.conv_state[idx] += f32(0.01)
		s.ssm_state[idx] = s.ssm_state[idx] * f32(0.95) + f32(tok % 100) * f32(0.001)
		s.base_seq_pos++
	}
}

pub fn (mut s GdnSlotState) stage_commit(n_accepted int) {
	if s.staged_active {
		if n_accepted > 0 {
			for i := 0; i < s.conv_state.len && i < s.stage_conv_state.len; i++ {
				s.conv_state[i] = s.stage_conv_state[i]
			}
			for i := 0; i < s.ssm_state.len && i < s.stage_ssm_state.len; i++ {
				s.ssm_state[i] = s.stage_ssm_state[i]
			}
			s.base_seq_pos += n_accepted
		}
		s.stage_tok_count = 0
		s.staged_active = false
	}
}

pub fn (mut s GdnSlotState) stage_discard() {
	// O(1) drop of speculative scratchpad; committed Base remains untouched.
	s.stage_tok_count = 0
	s.staged_active = false
}

pub fn (mut s GdnSlotState) rewind(num_tokens int) !int {
	if num_tokens < 0 {
		return error('gdn rewind num_tokens must be >= 0, got ${num_tokens}')
	}
	if num_tokens == 0 {
		return s.base_seq_pos
	}
	// Staged mode: discarding an active speculative stage is O(1)
	if s.staged_mode && s.staged_active && num_tokens <= s.stage_tok_count {
		s.stage_discard()
		return s.base_seq_pos
	}
	if s.staged_active {
		s.stage_discard()
	}
	if num_tokens > s.base_seq_pos {
		return error('cannot rewind ${num_tokens} tokens past base_seq_pos ${s.base_seq_pos}')
	}
	target_pos := s.base_seq_pos - num_tokens
	// Restore closest non-staged checkpoint <= target_pos if present
	mut restored := false
	for i := s.history.len - 1; i >= 0; i-- {
		if s.history[i].seq_pos <= target_pos {
			s.conv_state = s.history[i].conv_data.clone()
			s.ssm_state = s.history[i].ssm_data.clone()
			s.history = s.history[..i + 1].clone()
			restored = true
			break
		}
	}
	if !restored && target_pos == 0 {
		for i := 0; i < s.conv_state.len; i++ {
			s.conv_state[i] = 0
		}
		for i := 0; i < s.ssm_state.len; i++ {
			s.ssm_state[i] = 0
		}
		s.history.clear()
	}
	s.base_seq_pos = target_pos
	return s.base_seq_pos
}

pub fn (mut s GdnSlotState) stash_checkpoint(ckpt_id int) {
	s.checkpoints[ckpt_id] = GdnCheckpoint{
		seq_pos: s.base_seq_pos
		conv_data: s.conv_state.clone()
		ssm_data: s.ssm_state.clone()
	}
}

pub fn (mut s GdnSlotState) restore_checkpoint(ckpt_id int) ! {
	ck := s.checkpoints[ckpt_id] or { return error('unknown GDN checkpoint ${ckpt_id}') }
	s.stage_discard()
	s.base_seq_pos = ck.seq_pos
	s.conv_state = ck.conv_data.clone()
	s.ssm_state = ck.ssm_data.clone()
}

pub fn new_gdn_state_manager(max_slots int, state_elems int, staged_mode bool) GdnStateManager {
	elems := if state_elems > 0 { state_elems } else { 16 }
	mut slots := []GdnSlotState{cap: max_slots}
	mut free_ids := []int{cap: max_slots}
	for i := 0; i < max_slots; i++ {
		slots << GdnSlotState{
			slot_id: i
			state_elems: elems
			allocated: false
			staged_mode: staged_mode
			conv_state: []f32{len: elems}
			ssm_state: []f32{len: elems}
			stage_conv_state: []f32{len: elems}
			stage_ssm_state: []f32{len: elems}
			checkpoints: map[int]GdnCheckpoint{}
			history: []GdnCheckpoint{}
		}
		free_ids << (max_slots - 1 - i)
	}
	return GdnStateManager{
		max_slots: max_slots
		state_elems: elems
		staged_mode: staged_mode
		slots: slots
		free_ids: free_ids
	}
}

pub fn (mut m GdnStateManager) alloc_slot() !int {
	if m.free_ids.len == 0 {
		return error('no free GDN state slots')
	}
	sid := m.free_ids.pop()
	m.slots[sid].allocated = true
	m.slots[sid].staged_mode = m.staged_mode
	m.slots[sid].staged_active = false
	m.slots[sid].base_seq_pos = 0
	m.slots[sid].stage_tok_count = 0
	m.slots[sid].checkpoints = map[int]GdnCheckpoint{}
	m.slots[sid].history.clear()
	for i := 0; i < m.slots[sid].conv_state.len; i++ {
		m.slots[sid].conv_state[i] = 0
		m.slots[sid].stage_conv_state[i] = 0
	}
	for i := 0; i < m.slots[sid].ssm_state.len; i++ {
		m.slots[sid].ssm_state[i] = 0
		m.slots[sid].stage_ssm_state[i] = 0
	}
	return sid
}

pub fn (mut m GdnStateManager) free_slot(slot_id int) ! {
	if slot_id < 0 || slot_id >= m.slots.len {
		return error('invalid GDN slot ${slot_id}')
	}
	if !m.slots[slot_id].allocated {
		return
	}
	m.slots[slot_id].allocated = false
	m.slots[slot_id].staged_active = false
	m.slots[slot_id].stage_tok_count = 0
	m.free_ids << slot_id
}

pub fn (mut m GdnStateManager) stage_begin(slot_id int) ! {
	if slot_id < 0 || slot_id >= m.slots.len || !m.slots[slot_id].allocated {
		return error('GDN slot ${slot_id} not allocated')
	}
	m.slots[slot_id].stage_begin()
}

pub fn (mut m GdnStateManager) stage_commit(slot_id int, n_accepted int) ! {
	if slot_id < 0 || slot_id >= m.slots.len || !m.slots[slot_id].allocated {
		return error('GDN slot ${slot_id} not allocated')
	}
	m.slots[slot_id].stage_commit(n_accepted)
}

pub fn (mut m GdnStateManager) stage_discard(slot_id int) ! {
	if slot_id < 0 || slot_id >= m.slots.len || !m.slots[slot_id].allocated {
		return error('GDN slot ${slot_id} not allocated')
	}
	m.slots[slot_id].stage_discard()
}

pub fn (mut m GdnStateManager) rewind(slot_id int, num_tokens int) !int {
	if slot_id < 0 || slot_id >= m.slots.len || !m.slots[slot_id].allocated {
		return error('GDN slot ${slot_id} not allocated')
	}
	return m.slots[slot_id].rewind(num_tokens)
}

pub fn (mut m GdnStateManager) stash_checkpoint(slot_id int, ckpt_id int) ! {
	if slot_id < 0 || slot_id >= m.slots.len || !m.slots[slot_id].allocated {
		return error('GDN slot ${slot_id} not allocated')
	}
	m.slots[slot_id].stash_checkpoint(ckpt_id)
}

pub fn (mut m GdnStateManager) restore_checkpoint(slot_id int, ckpt_id int) ! {
	if slot_id < 0 || slot_id >= m.slots.len || !m.slots[slot_id].allocated {
		return error('GDN slot ${slot_id} not allocated')
	}
	m.slots[slot_id].restore_checkpoint(ckpt_id)!
}

pub fn (m &GdnStateManager) active_slots() int {
	return m.max_slots - m.free_ids.len
}
