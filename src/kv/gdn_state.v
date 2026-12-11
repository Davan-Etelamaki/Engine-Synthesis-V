module kv

import storage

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
pub mut:
	max_slots      int
	state_elems    int = 16
	staged_mode    bool = true
	slots          []GdnSlotState
	free_ids       []int
	loop_pass_pool LoopPassStatePool
}

pub fn (mut m GdnStateManager) enable_loop_pass_pool(max_passes int, gdn_bytes_per_pass u64, qsa_pages_per_pass int) ! {
	slots_n := if m.max_slots > 0 { m.max_slots } else { 1 }
	m.loop_pass_pool = new_loop_pass_state_pool(slots_n, max_passes, gdn_bytes_per_pass, qsa_pages_per_pass)!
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
		if s.history.len > 64 {
			s.history.delete(0)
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
		if s.stage_conv_state.len == 0 || s.stage_ssm_state.len == 0 {
			return
		}
		n_elems := if s.stage_conv_state.len < s.stage_ssm_state.len {
			s.stage_conv_state.len
		} else {
			s.stage_ssm_state.len
		}
		for tok in tokens {
			idx := int(tok % u32(n_elems))
			s.stage_conv_state[idx] += f32(0.01)
			s.stage_ssm_state[idx] = s.stage_ssm_state[idx] * f32(0.95) + f32(tok % 100) * f32(0.001)
			s.stage_tok_count++
		}
		return
	}
	if s.conv_state.len == 0 || s.ssm_state.len == 0 {
		return
	}
	n_elems := if s.conv_state.len < s.ssm_state.len {
		s.conv_state.len
	} else {
		s.ssm_state.len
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
		idx := int(tok % u32(n_elems))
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
	// Staged mode: discarding or partially committing an active speculative stage is O(1)
	if s.staged_mode && s.staged_active && num_tokens <= s.stage_tok_count {
		kept := s.stage_tok_count - num_tokens
		if kept > 0 {
			s.stage_commit(kept)
		} else {
			s.stage_discard()
		}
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
	if !restored {
		if target_pos == 0 {
			for i := 0; i < s.conv_state.len; i++ {
				s.conv_state[i] = 0
			}
			for i := 0; i < s.ssm_state.len; i++ {
				s.ssm_state[i] = 0
			}
			s.history.clear()
		} else {
			return error('cannot rewind to seq_pos ${target_pos}: history window exhausted')
		}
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
	n_slots := if max_slots > 0 { max_slots } else { 0 }
	elems := if state_elems > 0 { state_elems } else { 16 }
	mut slots := []GdnSlotState{cap: n_slots}
	mut free_ids := []int{cap: n_slots}
	for i := 0; i < n_slots; i++ {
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
		free_ids << (n_slots - 1 - i)
	}
	return GdnStateManager{
		max_slots: n_slots
		state_elems: elems
		staged_mode: staged_mode
		slots: slots
		free_ids: free_ids
	}
}

pub fn (mut m GdnStateManager) alloc_slot() !int {
	if m.free_ids.len == 0 {
		// Dynamically grow GDN slot pool so 200+ concurrent small-context requests never exhaust slots.
		sid := m.slots.len
		elems := if m.state_elems > 0 { m.state_elems } else { 16 }
		m.slots << GdnSlotState{
			slot_id: sid
			state_elems: elems
			allocated: true
			staged_mode: m.staged_mode
			conv_state: []f32{len: elems}
			ssm_state: []f32{len: elems}
			stage_conv_state: []f32{len: elems}
			stage_ssm_state: []f32{len: elems}
			checkpoints: map[int]GdnCheckpoint{}
			history: []GdnCheckpoint{}
		}
		m.max_slots = m.slots.len
		return sid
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

pub struct TailReplayConfig {
pub mut:
	enabled    bool = true
	suffix_len int  = 64
}

pub fn plan_tail_replay(prefix_tokens []u32, cfg TailReplayConfig) []u32 {
	if !cfg.enabled || prefix_tokens.len == 0 || cfg.suffix_len <= 0 {
		return []u32{}
	}
	if prefix_tokens.len <= cfg.suffix_len {
		return prefix_tokens.clone()
	}
	return prefix_tokens[prefix_tokens.len - cfg.suffix_len..].clone()
}

pub struct StateTierCache {
pub mut:
	ram_states    map[u64][]u16
	max_ram_slots int = 64
}

pub fn new_state_tier_cache(max_ram_slots int) StateTierCache {
	cap := if max_ram_slots > 0 { max_ram_slots } else { 64 }
	return StateTierCache{
		ram_states: map[u64][]u16{}
		max_ram_slots: cap
	}
}

pub fn (mut c StateTierCache) evict_to_ram(hash u64, bf16_state []u16) {
	if c.max_ram_slots > 0 && c.ram_states.len >= c.max_ram_slots && hash !in c.ram_states {
		for k, _ in c.ram_states {
			c.ram_states.delete(k)
			break
		}
	}
	c.ram_states[hash] = bf16_state.clone()
}

pub fn (mut c StateTierCache) restore_from_ram(hash u64) ?[]u16 {
	if state := c.ram_states[hash] {
		out := state.clone()
		c.ram_states.delete(hash)
		return out
	}
	return none
}

pub fn (c &StateTierCache) resident_count() int {
	return c.ram_states.len
}

pub struct GdnMilestone {
pub mut:
	checkpoint_id int = -1
	seq_pos       int
	conv_state    []f32
	ssm_state     []f32
	device_ptr    voidptr = unsafe { nil }
	host_pinned   bool
	access_tick   u64
	valid         bool
}

@[heap]
pub struct GdnMilestoneSlab {
pub mut:
	id                int = -1
	seq_len           int
	gdn_ptr           voidptr = unsafe { nil }
	gdn_bytes         u64
	ple_ptr           voidptr = unsafe { nil }
	ple_bytes         u64
	slot_id_hist      []i64
	photon_coarse_len int
	in_use            bool
	access_tick       u64
}

pub struct GdnMilestoneCache {
pub:
	capacity int = 64
pub mut:
	ring           []GdnMilestone
	id_to_slot     map[int]int
	next_write     int
	next_ckpt_id   int = 1
	access_tick    u64
	resident       int
	slab_max_slots int = 16
	slab_gdn_bytes u64
	slab_ple_bytes u64
	slabs               []&GdnMilestoneSlab
	slab_id_to_idx      map[int]int
	last_evicted_ckpt   int = -1
	disk_tier           &storage.DiskTier = unsafe { nil }
	disk_ckpts          map[int]bool
}

pub fn new_gdn_milestone_cache(capacity int) GdnMilestoneCache {
	cap := if capacity > 0 { capacity } else { 64 }
	return GdnMilestoneCache{
		capacity:       cap
		ring:           []GdnMilestone{len: cap}
		id_to_slot:     map[int]int{}
		next_write:     0
		next_ckpt_id:   1
		slab_max_slots: 16
		slabs:          []&GdnMilestoneSlab{}
		slab_id_to_idx: map[int]int{}
		disk_ckpts:     map[int]bool{}
	}
}

pub fn (mut c GdnMilestoneCache) attach_disk_tier(dt &storage.DiskTier) {
	c.disk_tier = dt
}

fn gdn_ckpt_disk_key(ckpt_id int) u64 {
	return u64(0x47444E0000000000) ^ splitmix64(u64(ckpt_id) + 1)
}

pub fn gdn_hash_disk_key(chained_hash u64) u64 {
	return u64(0x6d696c65_00000000) ^ chained_hash
}

@[inline]
fn write_u32_le(mut buf []u8, off int, v u32) {
	buf[off] = u8(v & 0xff)
	buf[off + 1] = u8((v >> 8) & 0xff)
	buf[off + 2] = u8((v >> 16) & 0xff)
	buf[off + 3] = u8((v >> 24) & 0xff)
}

@[inline]
fn write_u64_le(mut buf []u8, off int, v u64) {
	buf[off] = u8(v & 0xff)
	buf[off + 1] = u8((v >> 8) & 0xff)
	buf[off + 2] = u8((v >> 16) & 0xff)
	buf[off + 3] = u8((v >> 24) & 0xff)
	buf[off + 4] = u8((v >> 32) & 0xff)
	buf[off + 5] = u8((v >> 40) & 0xff)
	buf[off + 6] = u8((v >> 48) & 0xff)
	buf[off + 7] = u8((v >> 56) & 0xff)
}

@[inline]
fn read_u32_le(buf []u8, off int) u32 {
	return u32(buf[off]) | (u32(buf[off + 1]) << 8) | (u32(buf[off + 2]) << 16) | (u32(buf[off + 3]) << 24)
}

@[inline]
fn read_u64_le(buf []u8, off int) u64 {
	return u64(buf[off]) | (u64(buf[off + 1]) << 8) | (u64(buf[off + 2]) << 16) | (u64(buf[off + 3]) << 24) | (u64(buf[off + 4]) << 32) | (u64(buf[off + 5]) << 40) | (u64(buf[off + 6]) << 48) | (u64(buf[off + 7]) << 56)
}

fn serialize_gdn_slab(s &GdnMilestoneSlab) []u8 {
	gdn_sz := if s.gdn_ptr != unsafe { nil } { s.gdn_bytes } else { u64(0) }
	ple_sz := if s.ple_ptr != unsafe { nil } { s.ple_bytes } else { u64(0) }
	hist_len := s.slot_id_hist.len
	total_bytes := u64(28) + u64(hist_len) * 8 + gdn_sz + ple_sz
	mut buf := []u8{len: int(total_bytes)}
	write_u32_le(mut buf, 0, u32(i32(s.seq_len)))
	write_u32_le(mut buf, 4, u32(i32(s.photon_coarse_len)))
	write_u32_le(mut buf, 8, u32(i32(hist_len)))
	write_u64_le(mut buf, 12, gdn_sz)
	write_u64_le(mut buf, 20, ple_sz)
	mut off := 28
	for h in s.slot_id_hist {
		write_u64_le(mut buf, off, u64(h))
		off += 8
	}
	if gdn_sz > 0 {
		unsafe { C.memcpy(&buf[off], s.gdn_ptr, gdn_sz) }
		off += int(gdn_sz)
	}
	if ple_sz > 0 {
		unsafe { C.memcpy(&buf[off], s.ple_ptr, ple_sz) }
	}
	return buf
}

fn (mut c GdnMilestoneCache) deserialize_slab_buf(ckpt_id int, buf []u8) ?&GdnMilestoneSlab {
	if buf.len < 28 {
		return none
	}
	seq_len := int(i32(read_u32_le(buf, 0)))
	photon_coarse_len := int(i32(read_u32_le(buf, 4)))
	hist_len := int(i32(read_u32_le(buf, 8)))
	gdn_bytes := read_u64_le(buf, 12)
	ple_bytes := read_u64_le(buf, 20)
	if seq_len < 0 || photon_coarse_len < 0 || hist_len < 0 {
		return none
	}
	max_hist := u64(buf.len - 28) / 8
	if u64(hist_len) > max_hist || gdn_bytes > u64(buf.len) || ple_bytes > u64(buf.len) {
		return none
	}
	need_len := u64(28) + u64(hist_len) * 8 + gdn_bytes + ple_bytes
	if need_len > u64(buf.len) {
		return none
	}
	mut hist := []i64{len: hist_len}
	mut off := 28
	for i := 0; i < hist_len; i++ {
		hist[i] = i64(read_u64_le(buf, off))
		off += 8
	}
	mut slab := c.alloc_slot(ckpt_id, seq_len, hist, photon_coarse_len) or { return none }
	if gdn_bytes > 0 && slab.gdn_ptr != unsafe { nil } {
		copy_gdn := if gdn_bytes <= slab.gdn_bytes { gdn_bytes } else { slab.gdn_bytes }
		if copy_gdn > 0 {
			unsafe { C.memcpy(slab.gdn_ptr, &buf[off], copy_gdn) }
		}
	}
	off += int(gdn_bytes)
	if ple_bytes > 0 && slab.ple_ptr != unsafe { nil } {
		copy_ple := if ple_bytes <= slab.ple_bytes { ple_bytes } else { slab.ple_bytes }
		if copy_ple > 0 {
			unsafe { C.memcpy(slab.ple_ptr, &buf[off], copy_ple) }
		}
	}
	return slab
}

fn (mut c GdnMilestoneCache) spill_slab_to_disk(s &GdnMilestoneSlab) {
	if c.disk_tier == unsafe { nil } || !s.in_use || s.id < 0 {
		return
	}
	buf := serialize_gdn_slab(s)
	mut dt := unsafe { c.disk_tier }
	dt.put_page(gdn_ckpt_disk_key(s.id), buf) or { return }
	c.disk_ckpts[s.id] = true
}

pub fn (mut c GdnMilestoneCache) persist_slab_by_hash(chained_hash u64, slab &GdnMilestoneSlab) bool {
	if c.disk_tier == unsafe { nil } || chained_hash == 0 || !slab.in_use {
		return false
	}
	buf := serialize_gdn_slab(slab)
	mut dt := unsafe { c.disk_tier }
	dt.put_page(gdn_hash_disk_key(chained_hash), buf) or { return false }
	return true
}

pub fn (mut c GdnMilestoneCache) restore_slab_by_hash(chained_hash u64, ckpt_id int) ?&GdnMilestoneSlab {
	if c.disk_tier == unsafe { nil } || chained_hash == 0 || ckpt_id < 0 {
		return none
	}
	mut dt := unsafe { c.disk_tier }
	buf := dt.get_page(gdn_hash_disk_key(chained_hash)) or { return none }
	return c.deserialize_slab_buf(ckpt_id, buf)
}

pub fn (c &GdnMilestoneCache) has_disk_hash(chained_hash u64) bool {
	if chained_hash == 0 || c.disk_tier == unsafe { nil } {
		return false
	}
	return c.disk_tier.has_page(gdn_hash_disk_key(chained_hash))
}

pub fn (mut c GdnMilestoneCache) free_slabs() {
	for mut s in c.slabs {
		if s.gdn_ptr != unsafe { nil } {
			unsafe { C.free(s.gdn_ptr) }
			s.gdn_ptr = unsafe { nil }
		}
		if s.ple_ptr != unsafe { nil } {
			unsafe { C.free(s.ple_ptr) }
			s.ple_ptr = unsafe { nil }
		}
		s.in_use = false
		s.id = -1
	}
	c.slabs = []&GdnMilestoneSlab{}
	c.slab_id_to_idx = map[int]int{}
}

pub fn (mut c GdnMilestoneCache) configure_slabs(max_slots int, gdn_bytes u64, ple_bytes u64) {
	c.free_slabs()
	n := if max_slots > 0 { max_slots } else { 16 }
	mut slabs := []&GdnMilestoneSlab{cap: n}
	for i := 0; i < n; i++ {
		mut gp := unsafe { nil }
		mut pp := unsafe { nil }
		if gdn_bytes > 0 {
			gp = unsafe { C.malloc(gdn_bytes) }
			if gp != unsafe { nil } {
				unsafe { C.memset(gp, 0, gdn_bytes) }
			}
		}
		if ple_bytes > 0 {
			pp = unsafe { C.malloc(ple_bytes) }
			if pp != unsafe { nil } {
				unsafe { C.memset(pp, 0, ple_bytes) }
			}
		}
		slabs << &GdnMilestoneSlab{
			id:        -1
			gdn_ptr:   gp
			gdn_bytes: if gp != unsafe { nil } { gdn_bytes } else { 0 }
			ple_ptr:   pp
			ple_bytes: if pp != unsafe { nil } { ple_bytes } else { 0 }
			in_use:    false
		}
	}
	c.slab_max_slots = n
	c.slab_gdn_bytes = gdn_bytes
	c.slab_ple_bytes = ple_bytes
	c.slabs = slabs
	c.slab_id_to_idx = map[int]int{}
}

pub fn (mut c GdnMilestoneCache) alloc_slot(ckpt_id int, seq_len int, hist []i64, photon_len int) ?&GdnMilestoneSlab {
	if ckpt_id < 0 {
		return none
	}
	if c.slabs.len == 0 {
		slots := if c.slab_max_slots > 0 { c.slab_max_slots } else { 16 }
		c.configure_slabs(slots, c.slab_gdn_bytes, c.slab_ple_bytes)
	}
	if c.slabs.len == 0 {
		return none
	}
	c.access_tick++
	mut target_idx := -1
	if existing := c.slab_id_to_idx[ckpt_id] {
		if existing >= 0 && existing < c.slabs.len {
			target_idx = existing
		}
	}
	if target_idx < 0 {
		for i, s in c.slabs {
			if !s.in_use {
				target_idx = i
				break
			}
		}
	}
	c.last_evicted_ckpt = -1
	if target_idx < 0 {
		// Evict least-recently-used slab
		mut lru_idx := 0
		mut min_tick := c.slabs[0].access_tick
		for i := 1; i < c.slabs.len; i++ {
			if c.slabs[i].access_tick < min_tick {
				min_tick = c.slabs[i].access_tick
				lru_idx = i
			}
		}
		if c.slabs[lru_idx].id >= 0 {
			c.spill_slab_to_disk(c.slabs[lru_idx])
			evicted_id := c.slabs[lru_idx].id
			c.last_evicted_ckpt = evicted_id
			c.slab_id_to_idx.delete(evicted_id)
		}
		target_idx = lru_idx
	}
	mut slab := c.slabs[target_idx]
	slab.id = ckpt_id
	slab.seq_len = seq_len
	slab.slot_id_hist = hist.clone()
	slab.photon_coarse_len = photon_len
	slab.in_use = true
	slab.access_tick = c.access_tick
	c.slab_id_to_idx[ckpt_id] = target_idx
	if ckpt_id >= c.next_ckpt_id {
		c.next_ckpt_id = ckpt_id + 1
	}
	return slab
}

pub fn (mut c GdnMilestoneCache) get_slot(ckpt_id int) ?&GdnMilestoneSlab {
	if idx := c.slab_id_to_idx[ckpt_id] {
		if idx >= 0 && idx < c.slabs.len {
			mut slab := c.slabs[idx]
			if slab.in_use && slab.id == ckpt_id {
				c.access_tick++
				slab.access_tick = c.access_tick
				return slab
			}
		}
	}
	if ckpt_id in c.disk_ckpts && c.disk_tier != unsafe { nil } {
		mut dt := unsafe { c.disk_tier }
		buf := dt.get_page(gdn_ckpt_disk_key(ckpt_id)) or { return none }
		return c.deserialize_slab_buf(ckpt_id, buf)
	}
	return none
}

pub fn (mut c GdnMilestoneCache) evict_slot(ckpt_id int) {
	c.disk_ckpts.delete(ckpt_id)
	idx := c.slab_id_to_idx[ckpt_id] or { return }
	c.slab_id_to_idx.delete(ckpt_id)
	if idx >= 0 && idx < c.slabs.len && c.slabs[idx].id == ckpt_id {
		mut slab := c.slabs[idx]
		slab.in_use = false
		slab.id = -1
		slab.seq_len = 0
		slab.slot_id_hist = []i64{}
		slab.photon_coarse_len = 0
	}
}

pub fn (mut c GdnMilestoneCache) save_with_id(ckpt_id int, conv_state []f32, ssm_state []f32, seq_pos int, device_ptr voidptr, host_pinned bool) int {
	if ckpt_id < 0 {
		return -1
	}
	if c.ring.len == 0 {
		cap := if c.capacity > 0 { c.capacity } else { 64 }
		c.ring = []GdnMilestone{len: cap}
	}
	c.access_tick++
	mut slot := -1
	if existing := c.id_to_slot[ckpt_id] {
		slot = existing
	} else {
		slot = c.next_write % c.ring.len
		c.next_write = (slot + 1) % c.ring.len
		if c.ring[slot].valid && c.ring[slot].checkpoint_id >= 0 {
			c.id_to_slot.delete(c.ring[slot].checkpoint_id)
		}
	}
	c.ring[slot] = GdnMilestone{
		checkpoint_id: ckpt_id
		seq_pos: seq_pos
		conv_state: conv_state.clone()
		ssm_state: ssm_state.clone()
		device_ptr: device_ptr
		host_pinned: host_pinned
		access_tick: c.access_tick
		valid: true
	}
	c.id_to_slot[ckpt_id] = slot
	c.resident = c.id_to_slot.len
	if ckpt_id >= c.next_ckpt_id {
		c.next_ckpt_id = ckpt_id + 1
	}
	return ckpt_id
}

pub fn (mut c GdnMilestoneCache) save(conv_state []f32, ssm_state []f32, seq_pos int) int {
	ckpt_id := if c.next_ckpt_id > 0 { c.next_ckpt_id } else { 1 }
	c.next_ckpt_id = ckpt_id + 1
	return c.save_with_id(ckpt_id, conv_state, ssm_state, seq_pos, unsafe { nil }, false)
}

pub fn (mut c GdnMilestoneCache) save_slot(slot &GdnSlotState) int {
	return c.save(slot.conv_state, slot.ssm_state, slot.base_seq_pos)
}

pub fn (mut c GdnMilestoneCache) restore(ckpt_id int) ?GdnMilestone {
	slot := c.id_to_slot[ckpt_id] or { return none }
	if slot < 0 || slot >= c.ring.len {
		return none
	}
	if !c.ring[slot].valid || c.ring[slot].checkpoint_id != ckpt_id {
		return none
	}
	c.access_tick++
	c.ring[slot].access_tick = c.access_tick
	ms := c.ring[slot]
	return GdnMilestone{
		checkpoint_id: ms.checkpoint_id
		seq_pos: ms.seq_pos
		conv_state: ms.conv_state.clone()
		ssm_state: ms.ssm_state.clone()
		device_ptr: ms.device_ptr
		host_pinned: ms.host_pinned
		access_tick: ms.access_tick
		valid: true
	}
}

pub fn (mut c GdnMilestoneCache) restore_into_slot(ckpt_id int, mut slot GdnSlotState) !int {
	ms := c.restore(ckpt_id) or { return error('GDN milestone ${ckpt_id} not resident') }
	slot.stage_discard()
	slot.base_seq_pos = ms.seq_pos
	slot.conv_state = ms.conv_state.clone()
	slot.ssm_state = ms.ssm_state.clone()
	slot.history.clear()
	return ms.seq_pos
}

pub fn (mut c GdnMilestoneCache) evict(ckpt_id int) bool {
	slot := c.id_to_slot[ckpt_id] or { return false }
	c.id_to_slot.delete(ckpt_id)
	if slot >= 0 && slot < c.ring.len && c.ring[slot].checkpoint_id == ckpt_id {
		c.ring[slot].valid = false
		c.ring[slot].checkpoint_id = -1
		c.ring[slot].conv_state = []f32{}
		c.ring[slot].ssm_state = []f32{}
		c.ring[slot].device_ptr = unsafe { nil }
	}
	c.resident = c.id_to_slot.len
	return true
}

pub fn (c &GdnMilestoneCache) contains(ckpt_id int) bool {
	if idx := c.slab_id_to_idx[ckpt_id] {
		if idx >= 0 && idx < c.slabs.len && c.slabs[idx].in_use && c.slabs[idx].id == ckpt_id {
			return true
		}
	}
	if ckpt_id in c.disk_ckpts && c.disk_tier != unsafe { nil } {
		return true
	}
	slot := c.id_to_slot[ckpt_id] or { return false }
	return slot >= 0 && slot < c.ring.len && c.ring[slot].valid
		&& c.ring[slot].checkpoint_id == ckpt_id
}

pub fn (c &GdnMilestoneCache) count() int {
	return c.slab_id_to_idx.len
}

// ---- D7-12: Multi-Checkpoint GDN Prefill, SWA Replay Boundaries, Typed KV Domains & Unified Recurrent Tape ----

// Periodic multi-checkpoint GDN prefill export: advances the slot through `tokens` and
// exports a GdnCheckpoint every `checkpoint_interval` tokens (plus the final position).
pub fn (mut s GdnSlotState) export_prefill_checkpoints(tokens []u32, checkpoint_interval int) []GdnCheckpoint {
	if tokens.len == 0 {
		return []GdnCheckpoint{}
	}
	interval := if checkpoint_interval > 0 { checkpoint_interval } else { 256 }
	mut exported := []GdnCheckpoint{}
	mut pos := 0
	for pos < tokens.len {
		step := if pos + interval <= tokens.len { interval } else { tokens.len - pos }
		s.advance_tokens(tokens[pos..pos + step])
		pos += step
		ckpt := GdnCheckpoint{
			seq_pos:   s.base_seq_pos
			conv_data: s.conv_state.clone()
			ssm_data:  s.ssm_state.clone()
		}
		s.checkpoints[s.base_seq_pos] = ckpt
		exported << ckpt
	}
	return exported
}

pub struct SwaReplayBoundary {
pub:
	anchor_pos   int
	window_start int
	window_end   int
}

// Compute exact SWA (Sliding-Window Attention) replay-boundary retention anchors so a restored
// recurrent checkpoint always has the last `window_size` tokens of KV available without re-prefill.
pub fn compute_swa_replay_boundaries(checkpoint_positions []int, window_size int) []SwaReplayBoundary {
	if checkpoint_positions.len == 0 || window_size <= 0 {
		return []SwaReplayBoundary{}
	}
	mut out := []SwaReplayBoundary{cap: checkpoint_positions.len}
	for pos in checkpoint_positions {
		if pos <= 0 {
			continue
		}
		w_start := if pos > window_size { pos - window_size } else { 0 }
		out << SwaReplayBoundary{
			anchor_pos:   pos
			window_start: w_start
			window_end:   pos
		}
	}
	return out
}

pub enum KvDomainKind {
	token
	window
	block
	shared
}

pub struct KvDomainEntry {
pub:
	domain     KvDomainKind
	key        u64
	start_pos  int
	end_pos    int
	page_ids   []int
	pinned     bool
}

// Typed multi-domain KV history separating Token, Window (SWA), Block (paged), and Shared (system) domains.
pub struct TypedKvHistory {
pub mut:
	entries map[u64]KvDomainEntry
	counts  map[int]int
}

pub fn new_typed_kv_history() TypedKvHistory {
	return TypedKvHistory{
		entries: map[u64]KvDomainEntry{}
		counts:  map[int]int{}
	}
}

pub fn (mut h TypedKvHistory) put(entry KvDomainEntry) {
	if prev := h.entries[entry.key] {
		pk := int(prev.domain)
		if h.counts[pk] > 0 {
			h.counts[pk] = h.counts[pk] - 1
		}
	}
	h.entries[entry.key] = entry
	k := int(entry.domain)
	h.counts[k] = (h.counts[k] or { 0 }) + 1
}

pub fn (h &TypedKvHistory) get_by_domain(domain KvDomainKind) []KvDomainEntry {
	mut out := []KvDomainEntry{}
	for _, e in h.entries {
		if e.domain == domain {
			out << e
		}
	}
	return out
}

pub fn (mut h TypedKvHistory) evict_domain_unpinned(domain KvDomainKind) int {
	mut to_del := []u64{}
	for k, e in h.entries {
		if e.domain == domain && !e.pinned {
			to_del << k
		}
	}
	for k in to_del {
		h.entries.delete(k)
	}
	dk := int(domain)
	cur := h.counts[dk] or { 0 }
	h.counts[dk] = if cur > to_del.len { cur - to_del.len } else { 0 }
	return to_del.len
}

pub enum RecurrentTapeKind {
	conv_window
	delta_tape
	ssm_tape
}

pub struct RecurrentTapeFrame {
pub:
	kind    RecurrentTapeKind
	seq_pos int
	state   []f32
}

// Unified recurrent tape recording ConvWindow, DeltaTape, and SsmTape frames with exact rewind.
pub struct UnifiedRecurrentTape {
pub:
	max_frames int = 128
pub mut:
	frames []RecurrentTapeFrame
}

pub fn new_unified_recurrent_tape(max_frames int) UnifiedRecurrentTape {
	return UnifiedRecurrentTape{
		max_frames: if max_frames > 0 { max_frames } else { 128 }
		frames:     []RecurrentTapeFrame{}
	}
}

pub fn (mut t UnifiedRecurrentTape) record(kind RecurrentTapeKind, seq_pos int, state []f32) {
	t.frames << RecurrentTapeFrame{
		kind:    kind
		seq_pos: seq_pos
		state:   state.clone()
	}
	if t.frames.len > t.max_frames {
		t.frames.delete(0)
	}
}

pub fn (mut t UnifiedRecurrentTape) rewind_to(target_pos int) int {
	mut kept := []RecurrentTapeFrame{cap: t.frames.len}
	mut dropped := 0
	for f in t.frames {
		if f.seq_pos <= target_pos {
			kept << f
		} else {
			dropped++
		}
	}
	t.frames = kept
	return dropped
}

pub fn (t &UnifiedRecurrentTape) latest_for(kind RecurrentTapeKind) ?RecurrentTapeFrame {
	for i := t.frames.len - 1; i >= 0; i-- {
		if t.frames[i].kind == kind {
			return t.frames[i]
		}
	}
	return none
}
