module gdn

import contracts
import kv.codecs
import math
import storage
import sys

const gdn_evict_unpinned_only = 0

pub struct GdnCheckpoint {
pub:
	seq_pos   int
	conv_data []f32
	ssm_data  []f32
}

// GdnSlotState is a host-side metadata/shadow tracker for CPU scheduling,
// staging, checkpointing, and rollback verification. It does NOT hold live
// GPU recurrent state (which resides in device base_ssm_state/base_conv_state
// buffers and is snapshotted via on_snapshot_milestone into GdnMilestoneSlab).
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
	stage_history    []GdnCheckpoint
	checkpoints      map[int]GdnCheckpoint
	history          []GdnCheckpoint
}

pub struct GdnStateManager {
pub mut:
	max_slots        int
	state_elems      int  = 16
	staged_mode      bool = true
	bounded_resident bool
	resident_cap     int
	slots            []GdnSlotState
	free_ids         []int
	loop_pass_pool   LoopPassStatePool
	state_tier_cache StateTierCache
}

pub fn (mut m GdnStateManager) enable_loop_pass_pool(max_passes int, gdn_bytes_per_pass u64, qsa_pages_per_pass int) ! {
	slots_n := if m.max_slots > 0 { m.max_slots } else { 1 }
	m.loop_pass_pool = new_loop_pass_state_pool(slots_n, max_passes, gdn_bytes_per_pass, qsa_pages_per_pass)!
}

// resize_loop_pass_pool resizes m.loop_pass_pool to target_slots while
// preserving existing per-(slot_id, pass_idx) state for surviving slots.
pub fn (mut m GdnStateManager) resize_loop_pass_pool(target_slots int) ! {
	if target_slots <= 0 {
		return error('resize_loop_pass_pool requires target_slots > 0, got ${target_slots}')
	}
	if m.loop_pass_pool.max_passes <= 0 {
		elems := if m.state_elems > 0 { m.state_elems } else { 16 }
		m.loop_pass_pool = new_loop_pass_state_pool(target_slots, 1, u64(elems) * 4, 4)!
		return
	}
	if target_slots == m.loop_pass_pool.max_slots {
		return
	}
	mp := m.loop_pass_pool.max_passes
	mut next_pool := new_loop_pass_state_pool(target_slots, mp, m.loop_pass_pool.gdn_bytes_per_p,
		m.loop_pass_pool.qsa_pages_per_p)!
	copy_slots := if m.loop_pass_pool.max_slots < target_slots {
		m.loop_pass_pool.max_slots
	} else {
		target_slots
	}
	for s := 0; s < copy_slots; s++ {
		for p := 0; p < mp; p++ {
			old_idx := s * mp + p
			if old_idx < m.loop_pass_pool.slots.len && old_idx < next_pool.slots.len {
				next_pool.slots[old_idx] = m.loop_pass_pool.slots[old_idx]
			}
		}
	}
	next_pool.active_pass = m.loop_pass_pool.active_pass
	next_pool.rollbacks = m.loop_pass_pool.rollbacks
	m.loop_pass_pool = next_pool
}

pub fn gdn_slot_state_checksum(s &GdnSlotState) u64 {
	mut h := u64(14695981039346656037)
	h = (h ^ u64(u32(s.base_seq_pos))) * u64(1099511628211)
	for v in s.conv_state {
		h = (h ^ u64(math.f32_bits(v))) * u64(1099511628211)
	}
	for v in s.ssm_state {
		h = (h ^ u64(math.f32_bits(v))) * u64(1099511628211)
	}
	return h
}

pub fn new_gdn_slot_state(slot_id int, base_ptr voidptr, stage_ptr voidptr) GdnSlotState {
	if base_ptr != unsafe { nil } || stage_ptr != unsafe { nil } {
		panic('GdnSlotState is host-only shadow metadata and cannot manage live GPU pointers (slot_id=${slot_id}); use device base_ssm_state with on_snapshot_milestone')
	}
	return GdnSlotState{
		slot_id:          slot_id
		allocated:        true
		staged_mode:      true
		base_ptr:         unsafe { nil }
		stage_ptr:        unsafe { nil }
		conv_state:       []f32{len: 16}
		ssm_state:        []f32{len: 16}
		stage_conv_state: []f32{len: 16}
		stage_ssm_state:  []f32{len: 16}
		stage_history:    []GdnCheckpoint{}
		checkpoints:      map[int]GdnCheckpoint{}
		history:          []GdnCheckpoint{}
	}
}

pub fn (mut s GdnSlotState) stage_begin() {
	if s.staged_mode {
		s.staged_active = true
		s.stage_tok_count = 0
		s.stage_history.clear()
		for i := 0; i < s.conv_state.len && i < s.stage_conv_state.len; i++ {
			s.stage_conv_state[i] = s.conv_state[i]
		}
		for i := 0; i < s.ssm_state.len && i < s.stage_ssm_state.len; i++ {
			s.stage_ssm_state[i] = s.ssm_state[i]
		}
	} else {
		// Non-staged fallback saves a rewind point before speculative tokens mutate Base
		s.history << GdnCheckpoint{
			seq_pos:   s.base_seq_pos
			conv_data: s.conv_state.clone()
			ssm_data:  s.ssm_state.clone()
		}
		if s.history.len > 64 {
			s.history.delete(0)
		}
		s.staged_active = false
		s.stage_tok_count = 0
	}
}

// Deterministic host-side shadow digest mutation (NOT real GPU/neural GDN recurrence).
// Used solely so CPU scheduling, partial-accept, checkpoint, and rewind tests can
// detect state divergence or rollback bugs between staged and sequential execution.
@[inline]
fn shadow_advance_token(mut conv []f32, mut ssm []f32, tok u32, n_elems int) {
	idx := int(tok % u32(n_elems))
	conv[idx] += f32(0.01)
	ssm[idx] = ssm[idx] * f32(0.95) + f32(tok % 100) * f32(0.001)
}

pub fn (mut s GdnSlotState) advance_tokens(tokens []u32) {
	if s.base_ptr != unsafe { nil } || s.stage_ptr != unsafe { nil } {
		panic('GdnSlotState.advance_tokens is host-only shadow metadata and cannot advance live GPU pointers (slot_id=${s.slot_id}); use device GDN kernels on base_ssm_state')
	}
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
			shadow_advance_token(mut s.stage_conv_state, mut s.stage_ssm_state, tok, n_elems)
			s.stage_tok_count++
			s.stage_history << GdnCheckpoint{
				seq_pos:   s.base_seq_pos + s.stage_tok_count
				conv_data: s.stage_conv_state.clone()
				ssm_data:  s.stage_ssm_state.clone()
			}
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
			seq_pos:   s.base_seq_pos
			conv_data: s.conv_state.clone()
			ssm_data:  s.ssm_state.clone()
		}
		if s.history.len > 64 {
			s.history.delete(0)
		}
		shadow_advance_token(mut s.conv_state, mut s.ssm_state, tok, n_elems)
		s.base_seq_pos++
	}
}

pub fn (mut s GdnSlotState) stage_commit(n_accepted int) {
	if s.staged_active {
		if n_accepted <= 0 {
			s.stage_discard()
			return
		}
		if n_accepted > s.stage_tok_count {
			panic('gdn stage_commit invariant violated: n_accepted=${n_accepted} > stage_tok_count=${s.stage_tok_count}')
		}
		if n_accepted == s.stage_tok_count {
			for i := 0; i < s.conv_state.len && i < s.stage_conv_state.len; i++ {
				s.conv_state[i] = s.stage_conv_state[i]
			}
			for i := 0; i < s.ssm_state.len && i < s.stage_ssm_state.len; i++ {
				s.ssm_state[i] = s.stage_ssm_state[i]
			}
		} else {
			if n_accepted > s.stage_history.len {
				panic('gdn stage_commit partial accept missing snapshot: n_accepted=${n_accepted} > stage_history.len=${s.stage_history.len}')
			}
			snap := s.stage_history[n_accepted - 1]
			for i := 0; i < s.conv_state.len && i < snap.conv_data.len; i++ {
				s.conv_state[i] = snap.conv_data[i]
			}
			for i := 0; i < s.ssm_state.len && i < snap.ssm_data.len; i++ {
				s.ssm_state[i] = snap.ssm_data[i]
			}
		}
		s.base_seq_pos += n_accepted
		s.stage_tok_count = 0
		s.stage_history.clear()
		s.staged_active = false
	}
}

pub fn (mut s GdnSlotState) stage_discard() {
	// O(1) drop of speculative scratchpad; committed Base remains untouched.
	s.stage_tok_count = 0
	s.stage_history.clear()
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

pub const gdn_slot_max_checkpoints = 16

pub fn (mut s GdnSlotState) stash_checkpoint(ckpt_id int) {
	if ckpt_id !in s.checkpoints && s.checkpoints.len >= gdn_slot_max_checkpoints {
		mut oldest_id := 0
		mut have_oldest := false
		for k, _ in s.checkpoints {
			if !have_oldest || k < oldest_id {
				oldest_id = k
				have_oldest = true
			}
		}
		if have_oldest {
			s.checkpoints.delete(oldest_id)
		}
	}
	s.checkpoints[ckpt_id] = GdnCheckpoint{
		seq_pos:   s.base_seq_pos
		conv_data: s.conv_state.clone()
		ssm_data:  s.ssm_state.clone()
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
			slot_id:          i
			state_elems:      elems
			allocated:        false
			staged_mode:      staged_mode
			conv_state:       []f32{len: elems}
			ssm_state:        []f32{len: elems}
			stage_conv_state: []f32{len: elems}
			stage_ssm_state:  []f32{len: elems}
			checkpoints:      map[int]GdnCheckpoint{}
			history:          []GdnCheckpoint{}
		}
		free_ids << (n_slots - 1 - i)
	}
	mut mgr := GdnStateManager{
		max_slots:        n_slots
		state_elems:      elems
		staged_mode:      staged_mode
		slots:            slots
		free_ids:         free_ids
		state_tier_cache: StateTierCache{
			ram_states:    map[u64][]u16{}
			max_ram_slots: if n_slots > 0 { n_slots * 2 } else { 64 }
		}
	}
	mgr.enable_loop_pass_pool(1, u64(elems) * 4, 4) or {
		panic('gdn loop pass pool init failed: ${err}')
	}
	return mgr
}

pub fn (mut m GdnStateManager) alloc_slot() !int {
	if m.free_ids.len == 0 {
		return error('GDN slot pool exhausted (max_slots=${m.max_slots})')
	}
	// Ascending slot allocation: always pick the lowest free slot id so higher
	// slots stay idle and dynamic shrink can safely reclaim trailing capacity.
	mut min_idx := 0
	for i := 1; i < m.free_ids.len; i++ {
		if m.free_ids[i] < m.free_ids[min_idx] {
			min_idx = i
		}
	}
	sid := m.free_ids[min_idx]
	m.free_ids.delete(min_idx)
	m.slots[sid].allocated = true
	m.slots[sid].staged_mode = m.staged_mode
	m.slots[sid].staged_active = false
	m.slots[sid].base_seq_pos = 0
	m.slots[sid].stage_tok_count = 0
	m.slots[sid].stage_history.clear()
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
	if m.loop_pass_pool.max_slots > sid {
		cleared := m.loop_pass_pool.rollback_slot(sid, 0)!
		if cleared < 1 || m.loop_pass_pool.pass_qsa_page_base(sid, 0) < 0 {
			return error('GDN loop pass pool reset failed for slot ${sid}')
		}
	}
	return sid
}

pub fn (mut m GdnStateManager) enable_bounded_resident_pool(cap int) {
	if cap < 2 {
		m.bounded_resident = false
		m.resident_cap = cap
		return
	}
	m.bounded_resident = true
	m.resident_cap = cap
	if m.slots.len == 0 && m.slots.len < m.resident_cap {
		elems := if m.state_elems > 0 { m.state_elems } else { 16 }
		m.slots << GdnSlotState{
			slot_id:          0
			state_elems:      elems
			allocated:        true
			staged_mode:      m.staged_mode
			conv_state:       []f32{len: elems}
			ssm_state:        []f32{len: elems}
			stage_conv_state: []f32{len: elems}
			stage_ssm_state:  []f32{len: elems}
			checkpoints:      map[int]GdnCheckpoint{}
			history:          []GdnCheckpoint{}
		}
		m.max_slots = m.slots.len
	} else {
		m.slots[0].allocated = true
	}
	mut filtered := []int{cap: m.free_ids.len}
	for id in m.free_ids {
		if id > 0 && (m.resident_cap <= 0 || id < m.resident_cap) {
			filtered << id
		}
	}
	m.free_ids = filtered
}

pub fn (mut m GdnStateManager) alloc_slot_bounded() !int {
	for m.free_ids.len > 0 {
		// Ascending slot allocation within bounded resident pool.
		mut min_idx := -1
		for i := 0; i < m.free_ids.len; i++ {
			id := m.free_ids[i]
			if m.bounded_resident && id <= 0 {
				continue
			}
			if m.bounded_resident && m.resident_cap > 0 && id >= m.resident_cap {
				continue
			}
			if min_idx < 0 || id < m.free_ids[min_idx] {
				min_idx = i
			}
		}
		if min_idx < 0 {
			break
		}
		sid := m.free_ids[min_idx]
		m.free_ids.delete(min_idx)
		m.slots[sid].allocated = true
		m.slots[sid].staged_mode = m.staged_mode
		m.slots[sid].staged_active = false
		m.slots[sid].base_seq_pos = 0
		m.slots[sid].stage_tok_count = 0
		m.slots[sid].checkpoints = map[int]GdnCheckpoint{}
		m.slots[sid].history = []GdnCheckpoint{}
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
	if m.bounded_resident && m.resident_cap > 0 && m.slots.len >= m.resident_cap {
		return error('resident gdn slots full')
	}
	return m.alloc_slot()
}

pub fn (mut m GdnStateManager) free_slot(slot_id int) ! {
	if m.bounded_resident && slot_id <= 0 {
		return
	}
	if slot_id < 0 || slot_id >= m.slots.len {
		return error('invalid GDN slot ${slot_id}')
	}
	if !m.slots[slot_id].allocated {
		return
	}
	if m.loop_pass_pool.max_slots > slot_id {
		cleared := m.loop_pass_pool.rollback_slot(slot_id, 0)!
		if cleared < 1 {
			return error('GDN free_slot cleared 0 loop passes for slot ${slot_id}')
		}
	}
	m.slots[slot_id].allocated = false
	m.slots[slot_id].staged_active = false
	m.slots[slot_id].stage_tok_count = 0
	m.free_ids << slot_id
}

pub fn (mut m GdnStateManager) stage_commit(slot_id int, n_accepted int) ! {
	if slot_id < 0 || slot_id >= m.slots.len || !m.slots[slot_id].allocated {
		return error('GDN slot ${slot_id} not allocated')
	}
	m.slots[slot_id].stage_commit(n_accepted)
	if m.loop_pass_pool.max_slots > slot_id {
		checksum := gdn_slot_state_checksum(m.slots[slot_id])
		pass := m.loop_pass_pool.touch_pass(slot_id, 0, n_accepted, checksum)!
		back := m.loop_pass_pool.get_pass(slot_id, 0)!
		if pass.checksum != checksum || back.qsa_tokens < 0 {
			return error('GDN stage_commit loop pass state mismatch for slot ${slot_id}')
		}
	}
}

pub fn (mut m GdnStateManager) stage_discard(slot_id int) ! {
	if slot_id < 0 || slot_id >= m.slots.len || !m.slots[slot_id].allocated {
		return error('GDN slot ${slot_id} not allocated')
	}
	m.slots[slot_id].stage_discard()
}

pub struct TailReplayConfig {
pub mut:
	enabled    bool = true
	suffix_len int  = 64
}

pub struct StateTierCache {
pub mut:
	ram_states    map[u64][]u16
	max_ram_slots int = 64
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

pub const gdn_slab_mmap_threshold_bytes = u64(1) << 20

@[heap]
pub struct GdnMilestoneSlab {
pub mut:
	id                int = -1
	seq_len           int
	gdn_ptr           voidptr = unsafe { nil }
	gdn_bytes         u64
	gdn_is_mmap       bool
	ple_ptr           voidptr = unsafe { nil }
	ple_bytes         u64
	ple_is_mmap       bool
	slot_id_hist      []i64
	photon_coarse_len int
	in_use            bool
	pin_count         int
	access_tick       u64
	chained_hash      u64
}

fn alloc_slab_buf(bytes u64) (voidptr, bool) {
	if bytes >= gdn_slab_mmap_threshold_bytes {
		p := sys.mmap(unsafe { nil }, bytes, sys.prot_read | sys.prot_write,
			sys.map_private | sys.map_anonymous, -1, 0)
		if p == unsafe { nil } || p == sys.map_failed {
			return unsafe { nil }, false
		}
		return p, true
	}
	p := unsafe { sys.c_malloc(bytes) }
	if p != unsafe { nil } {
		unsafe { sys.c_memset(p, 0, bytes) }
	}
	return p, false
}

fn free_slab_buf(ptr voidptr, bytes u64, is_mmap bool) {
	if ptr == unsafe { nil } {
		return
	}
	if is_mmap {
		_ = sys.munmap(ptr, bytes)
	} else {
		unsafe { sys.c_free(ptr) }
	}
}

pub struct GdnMilestoneCache {
pub:
	capacity int = 64
pub mut:
	ring              []GdnMilestone
	id_to_slot        map[int]int
	next_write        int
	next_ckpt_id      int = 1
	access_tick       u64
	resident          int
	slab_max_slots    int = 16
	slab_gdn_bytes    u64
	slab_ple_bytes    u64
	slabs              []&GdnMilestoneSlab
	slab_id_to_idx     map[int]int
	last_evicted_ckpts []int
	ram_deny_warns     u64
	disk_tier         &storage.DiskTier = unsafe { nil }
	disk_ckpts        map[int]bool
	disk_ckpt_hashes  map[int]u64
}

pub fn new_gdn_milestone_cache(capacity int) GdnMilestoneCache {
	cap := if capacity > 0 { capacity } else { 64 }
	return GdnMilestoneCache{
		capacity:         cap
		ring:             []GdnMilestone{len: cap}
		id_to_slot:       map[int]int{}
		next_write:       0
		next_ckpt_id:     1
		slab_max_slots:   16
		slabs:            []&GdnMilestoneSlab{}
		slab_id_to_idx:   map[int]int{}
		disk_ckpts:       map[int]bool{}
		disk_ckpt_hashes: map[int]u64{}
	}
}

pub fn (mut c GdnMilestoneCache) attach_disk_tier(dt &storage.DiskTier) {
	c.disk_tier = dt
}

pub fn gdn_ckpt_disk_key(ckpt_id int) u64 {
	return u64(0x47444E0000000000) ^ codecs.splitmix64(u64(ckpt_id) + 1)
}

pub fn gdn_hash_disk_key(chained_hash u64) u64 {
	return u64(0x6d696c65_00000000) ^ codecs.splitmix64(chained_hash ^ u64(0x9e3779b97f4a7c15))
}

@[inline]
fn write_u32_le(mut buf []u8, off int, v u32) {
	buf[off] = u8(v & 0xff)
	buf[off + 1] = u8((v >> 8) & 0xff)
	buf[off + 2] = u8((v >> 16) & 0xff)
	buf[off + 3] = u8((v >> 24) & 0xff)
}

@[inline]
pub fn write_u64_le(mut buf []u8, off int, v u64) {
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

pub fn serialize_gdn_slab(s &GdnMilestoneSlab) []u8 {
	gdn_sz := if s.gdn_ptr != unsafe { nil } { s.gdn_bytes } else { u64(0) }
	ple_sz := if s.ple_ptr != unsafe { nil } { s.ple_bytes } else { u64(0) }
	hist_len := s.slot_id_hist.len
	if hist_len < 0 || u64(hist_len) > (max_u64 - u64(28)) / 8 {
		return []u8{}
	}
	header_bytes := u64(28) + u64(hist_len) * 8
	if gdn_sz > max_u64 - header_bytes || ple_sz > max_u64 - (header_bytes + gdn_sz) {
		return []u8{}
	}
	total_bytes := header_bytes + gdn_sz + ple_sz
	if total_bytes > u64(max_int) {
		return []u8{}
	}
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
		unsafe { sys.c_memcpy(&buf[off], s.gdn_ptr, gdn_sz) }
		off += int(gdn_sz)
	}
	if ple_sz > 0 {
		unsafe { sys.c_memcpy(&buf[off], s.ple_ptr, ple_sz) }
	}
	return buf
}

pub fn (mut c GdnMilestoneCache) deserialize_slab_buf(ckpt_id int, buf []u8) ?&GdnMilestoneSlab {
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
	if u64(hist_len) > max_hist || gdn_bytes > u64(buf.len) || ple_bytes > u64(buf.len)
		|| gdn_bytes > u64(max_int) || ple_bytes > u64(max_int) {
		return none
	}
	need_len := u64(28) + u64(hist_len) * 8 + gdn_bytes + ple_bytes
	if need_len != u64(buf.len) {
		return none
	}
	mut hist := []i64{len: hist_len}
	mut off := 28
	for i := 0; i < hist_len; i++ {
		hist[i] = i64(read_u64_le(buf, off))
		off += 8
	}
	mut slab := c.alloc_slot(ckpt_id, seq_len, hist, photon_coarse_len) or { return none }
	if gdn_bytes > 0 {
		if slab.gdn_ptr == unsafe { nil } || gdn_bytes != slab.gdn_bytes {
			c.evict_slot(ckpt_id)
			return none
		}
		unsafe { sys.c_memcpy(slab.gdn_ptr, &buf[off], gdn_bytes) }
	}
	off += int(gdn_bytes)
	if ple_bytes > 0 {
		if slab.ple_ptr == unsafe { nil } || ple_bytes != slab.ple_bytes {
			c.evict_slot(ckpt_id)
			return none
		}
		unsafe { sys.c_memcpy(slab.ple_ptr, &buf[off], ple_bytes) }
	}
	return slab
}

pub fn (mut c GdnMilestoneCache) spill_slab_to_disk(s &GdnMilestoneSlab) ! {
	if c.disk_tier == unsafe { nil } || !s.in_use || s.id < 0 {
		return
	}
	buf := serialize_gdn_slab(s)
	mut dt := unsafe { c.disk_tier }
	dt.put_page(gdn_ckpt_disk_key(s.id), buf)!
	c.disk_ckpts[s.id] = true
	if s.chained_hash != 0 {
		hkey := gdn_hash_disk_key(s.chained_hash)
		if !dt.has_page(hkey) {
			dt.put_page(hkey, buf)!
		}
		c.disk_ckpt_hashes[s.id] = s.chained_hash
	}
}

pub fn (mut c GdnMilestoneCache) persist_slab_by_hash(chained_hash u64, slab &GdnMilestoneSlab) bool {
	if c.disk_tier == unsafe { nil } || chained_hash == 0 || !slab.in_use {
		return false
	}
	buf := serialize_gdn_slab(slab)
	mut dt := unsafe { c.disk_tier }
	dt.put_page(gdn_hash_disk_key(chained_hash), buf) or {
		eprintln('[gdn_state] WARN: persist_slab_by_hash put_page failed hash=0x${chained_hash:016x}: ${err}')
		return false
	}
	return true
}

pub fn (mut c GdnMilestoneCache) restore_slab_by_hash(chained_hash u64, ckpt_id int) ?&GdnMilestoneSlab {
	if c.disk_tier == unsafe { nil } || chained_hash == 0 || ckpt_id < 0 {
		return none
	}
	mut dt := unsafe { c.disk_tier }
	buf := dt.get_page(gdn_hash_disk_key(chained_hash)) or {
		eprintln('[gdn_state] WARN: restore_slab_by_hash get_page failed hash=0x${chained_hash:016x}: ${err}')
		return none
	}
	mut slab := c.deserialize_slab_buf(ckpt_id, buf) or { return none }
	slab.chained_hash = chained_hash
	return slab
}

pub fn (c &GdnMilestoneCache) has_disk_hash(chained_hash u64) bool {
	if chained_hash == 0 || c.disk_tier == unsafe { nil } {
		return false
	}
	return c.disk_tier.has_page(gdn_hash_disk_key(chained_hash))
}

pub fn (mut c GdnMilestoneCache) free_slabs() {
	for mut s in c.slabs {
		free_slab_buf(s.gdn_ptr, s.gdn_bytes, s.gdn_is_mmap)
		free_slab_buf(s.ple_ptr, s.ple_bytes, s.ple_is_mmap)
		s.gdn_ptr, s.gdn_is_mmap, s.ple_ptr, s.ple_is_mmap = unsafe { nil }, false, unsafe { nil }, false
		s.in_use, s.pin_count, s.id, s.chained_hash = false, 0, -1, 0
	}
	c.slabs, c.slab_id_to_idx, c.last_evicted_ckpts = []&GdnMilestoneSlab{}, map[int]int{}, []int{}
}

// Returns 0 on success, 1 when denied by host RAM guard, -1 on mismatch/overflow/malloc failure.
fn ensure_slab_backing_status(mut s GdnMilestoneSlab, gdn_bytes u64, ple_bytes u64, log_ram_deny bool) int {
	if s.gdn_ptr != unsafe { nil } && s.gdn_bytes != gdn_bytes {
		eprintln('[gdn_state] WARN: ensure_slab_backing gdn_bytes mismatch on live slab id=${s.id}: have=${s.gdn_bytes} want=${gdn_bytes}')
		return -1
	}
	if s.ple_ptr != unsafe { nil } && s.ple_bytes != ple_bytes {
		eprintln('[gdn_state] WARN: ensure_slab_backing ple_bytes mismatch on live slab id=${s.id}: have=${s.ple_bytes} want=${ple_bytes}')
		return -1
	}
	need_gdn := gdn_bytes > 0 && s.gdn_ptr == unsafe { nil }
	need_ple := ple_bytes > 0 && s.ple_ptr == unsafe { nil }
	mut alloc_need := if need_gdn { gdn_bytes } else { u64(0) }
	if need_ple {
		if ple_bytes > max_u64 - alloc_need {
			eprintln('[gdn_state] WARN: ensure_slab_backing size overflow gdn=${gdn_bytes} ple=${ple_bytes}')
			return -1
		}
		alloc_need += ple_bytes
	}
	if alloc_need == 0 {
		return 0
	}
	sys.guard_host_ram_alloc(alloc_need, 'gdn.alloc_slot') or {
		if log_ram_deny {
			eprintln('[gdn_state] WARN: ensure_slab_backing denied bytes=${alloc_need}: ${err}')
		}
		return 1
	}
	mut gp, mut gp_mmap, mut allocated_gp := s.gdn_ptr, s.gdn_is_mmap, false
	if need_gdn {
		gp, gp_mmap = alloc_slab_buf(gdn_bytes)
		if gp == unsafe { nil } {
			eprintln('[gdn_state] WARN: slab alloc failed for gdn_bytes=${gdn_bytes}')
			return -1
		}
		allocated_gp = true
	}
	mut pp, mut pp_mmap := s.ple_ptr, s.ple_is_mmap
	if need_ple {
		pp, pp_mmap = alloc_slab_buf(ple_bytes)
		if pp == unsafe { nil } {
			eprintln('[gdn_state] WARN: slab alloc failed for ple_bytes=${ple_bytes}')
			if allocated_gp {
				free_slab_buf(gp, gdn_bytes, gp_mmap)
			}
			return -1
		}
	}
	s.gdn_ptr, s.gdn_bytes, s.gdn_is_mmap = gp, gdn_bytes, gp_mmap
	s.ple_ptr, s.ple_bytes, s.ple_is_mmap = pp, ple_bytes, pp_mmap
	return 0
}

fn (mut c GdnMilestoneCache) reclaim_one_idle_slab_backing(exclude_idx int) bool {
	mut victim_idx := -1
	mut victim_tick := max_u64
	for i, s in c.slabs {
		// Active in_use slabs and pinned slabs are strictly non-reclaimable.
		if i == exclude_idx || s.pin_count > 0 || s.in_use
			|| (s.gdn_ptr == unsafe { nil } && s.ple_ptr == unsafe { nil }) {
			continue
		}
		if victim_idx < 0 || s.access_tick < victim_tick {
			victim_idx = i
			victim_tick = s.access_tick
		}
	}
	if victim_idx < 0 {
		return false
	}
	mut vs := c.slabs[victim_idx]
	free_slab_buf(vs.gdn_ptr, vs.gdn_bytes, vs.gdn_is_mmap)
	free_slab_buf(vs.ple_ptr, vs.ple_bytes, vs.ple_is_mmap)
	vs.gdn_ptr, vs.gdn_is_mmap, vs.ple_ptr, vs.ple_is_mmap = unsafe { nil }, false, unsafe { nil }, false
	if vs.id >= 0 {
		c.slab_id_to_idx.delete(vs.id)
		c.last_evicted_ckpts << vs.id
	}
	vs.in_use = false
	vs.id = -1
	vs.seq_len = 0
	vs.slot_id_hist = []i64{}
	vs.photon_coarse_len = 0
	vs.chained_hash = 0
	return true
}

pub fn (mut c GdnMilestoneCache) configure_slabs(max_slots int, gdn_bytes u64, ple_bytes u64) {
	n := if max_slots > 0 { max_slots } else { 0 }
	if gdn_bytes > max_u64 - ple_bytes {
		eprintln('[gdn_state] WARN: configure_slabs size overflow gdn_bytes=${gdn_bytes} ple_bytes=${ple_bytes}; keeping existing slabs')
		return
	}
	per_slot_bytes := gdn_bytes + ple_bytes
	if n > 0 && per_slot_bytes > 0 {
		sys.guard_host_ram_alloc(per_slot_bytes, 'gdn.configure_slabs') or {
			eprintln('[gdn_state] WARN: configure_slabs rejected per_slot_bytes=${per_slot_bytes}: ${err}; keeping existing slabs')
			return
		}
	}
	mut slabs := []&GdnMilestoneSlab{cap: n}
	for _ in 0 .. n {
		slabs << &GdnMilestoneSlab{
			id:        -1
			gdn_ptr:   unsafe { nil }
			gdn_bytes: gdn_bytes
			ple_ptr:   unsafe { nil }
			ple_bytes: ple_bytes
			in_use:    false
		}
	}
	c.free_slabs()
	c.slab_max_slots = n
	c.slab_gdn_bytes = gdn_bytes
	c.slab_ple_bytes = ple_bytes
	c.slabs = slabs
	c.slab_id_to_idx = map[int]int{}
}

// evict_unpinned_slabs_for_pressure frees heap backing for idle (non-in_use) unpinned
// slabs, records any evicted IDs in last_evicted_ckpts, and returns (freed_slots, freed_bytes, evicted_ids).
pub fn (mut c GdnMilestoneCache) evict_unpinned_slabs_for_pressure() (int, u64, []int) {
	mut freed_slots := 0
	mut freed_bytes := u64(0)
	mut evicted_ids := []int{}
	for mut s in c.slabs {
		if s.pin_count > 0 || s.in_use {
			continue
		}
		had_backing := s.gdn_ptr != unsafe { nil } || s.ple_ptr != unsafe { nil }
		if !had_backing && s.id < 0 {
			continue
		}
		if s.id >= 0 {
			evicted_ids << s.id
			c.last_evicted_ckpts << s.id
			c.slab_id_to_idx.delete(s.id)
		}
		mut slot_freed := u64(0)
		if s.gdn_ptr != unsafe { nil } {
			free_slab_buf(s.gdn_ptr, s.gdn_bytes, s.gdn_is_mmap)
			s.gdn_ptr, s.gdn_is_mmap = unsafe { nil }, false
			slot_freed += s.gdn_bytes
		}
		if s.ple_ptr != unsafe { nil } {
			free_slab_buf(s.ple_ptr, s.ple_bytes, s.ple_is_mmap)
			s.ple_ptr, s.ple_is_mmap = unsafe { nil }, false
			slot_freed += s.ple_bytes
		}
		s.id = -1
		s.seq_len = 0
		s.slot_id_hist = []i64{}
		s.photon_coarse_len = 0
		s.chained_hash = 0
		freed_slots++
		freed_bytes += slot_freed
	}
	return freed_slots, freed_bytes, evicted_ids
}

pub fn (mut c GdnMilestoneCache) alloc_slot(ckpt_id int, seq_len int, hist []i64, photon_len int) ?&GdnMilestoneSlab {
	if ckpt_id < 0 || c.slab_max_slots <= 0 {
		return none
	}
	if c.slabs.len == 0 {
		c.configure_slabs(c.slab_max_slots, c.slab_gdn_bytes, c.slab_ple_bytes)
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
			if !s.in_use && s.pin_count == 0 {
				target_idx = i
				break
			}
		}
	}
	active_floor := if c.slabs.len > 1 { 1 } else { 0 }
	mut evicted_victim_idx := -1
	if target_idx < 0 {
		// Evict least-recently-used unpinned slab via canonical 3-pool evict-then-pin planner
		// so pinned live pointers (and active floor when >1 slab exists) are never clobbered.
		mut pinned_ids := []int{}
		mut unpinned_ids := []int{}
		for i := 0; i < c.slabs.len; i++ {
			if c.slabs[i].pin_count > 0 {
				pinned_ids << i
			} else {
				unpinned_ids << i
			}
		}
		if unpinned_ids.len == 0 {
			eprintln('[gdn_state] WARN: all ${c.slabs.len} milestone slabs are pinned; refusing eviction for ckpt_id=${ckpt_id}')
			return none
		}
		// Order unpinned slabs MRU -> LRU so the planner's evict tail selects the LRU victim.
		unpinned_ids.sort_with_compare(fn [c] (a &int, b &int) int {
			ta := c.slabs[*a].access_tick
			tb := c.slabs[*b].access_tick
			if ta > tb {
				return -1
			}
			if ta < tb {
				return 1
			}
			return 0
		})
		mut cands := []int{cap: pinned_ids.len + unpinned_ids.len}
		for pid in pinned_ids {
			cands << pid
		}
		for uid in unpinned_ids {
			cands << uid
		}
		slab_bytes := if c.slab_gdn_bytes + c.slab_ple_bytes > 0 {
			c.slab_gdn_bytes + c.slab_ple_bytes
		} else {
			u64(1)
		}
		pool_plan := plan_3pool_evict_then_pin(active_floor, pinned_ids.len, cands, slab_bytes) or {
			eprintln('[gdn_state] WARN: plan_3pool_evict_then_pin failed: ${err.msg()}')
			return none
		}
		if pool_plan.evict_slots.len == 0 {
			eprintln('[gdn_state] WARN: all ${c.slabs.len} milestone slabs are pinned; refusing eviction for ckpt_id=${ckpt_id}')
			return none
		}
		lru_idx := pool_plan.evict_slots[pool_plan.evict_slots.len - 1]
		target_idx = lru_idx
		evicted_victim_idx = lru_idx
	}
	mut slab := c.slabs[target_idx]
	if slab.pin_count > 0 {
		eprintln('[gdn_state] WARN: alloc_slot refused overwriting pinned slab idx=${target_idx} id=${slab.id} pin_count=${slab.pin_count}')
		return none
	}
	mut rc_back := ensure_slab_backing_status(mut slab, c.slab_gdn_bytes, c.slab_ple_bytes, false)
	for rc_back == 1 && c.reclaim_one_idle_slab_backing(target_idx) {
		rc_back = ensure_slab_backing_status(mut slab, c.slab_gdn_bytes, c.slab_ple_bytes, false)
	}
	if rc_back != 0 {
		if rc_back == 1 {
			c.ram_deny_warns++
			w := c.ram_deny_warns
			if w <= 5 || (w & (w - 1)) == 0 {
				eprintln('[gdn_state] WARN: alloc_slot denied by host RAM guard ckpt_id=${ckpt_id} bytes=${c.slab_gdn_bytes + c.slab_ple_bytes} count=${w}')
			}
		}
		return none
	}
	if evicted_victim_idx >= 0 && slab.id >= 0 {
		evicted_id := slab.id
		c.spill_slab_to_disk(slab) or {
			eprintln('[gdn_state] WARN: spill_slab_to_disk failed for ckpt_id=${evicted_id}: ${err.msg()}')
		}
		c.last_evicted_ckpts << evicted_id
		c.slab_id_to_idx.delete(evicted_id)
	}
	slab.id = ckpt_id
	slab.seq_len = seq_len
	slab.slot_id_hist = hist.clone()
	slab.photon_coarse_len = photon_len
	slab.in_use = true
	slab.pin_count = 0
	slab.access_tick = c.access_tick
	slab.chained_hash = 0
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
		buf := dt.get_page(gdn_ckpt_disk_key(ckpt_id)) or {
			eprintln('[gdn_state] WARN: get_slot disk get_page failed ckpt_id=${ckpt_id}: ${err}')
			return none
		}
		return c.deserialize_slab_buf(ckpt_id, buf)
	}
	return none
}

pub fn (mut c GdnMilestoneCache) pin_slot(ckpt_id int) {
	if idx := c.slab_id_to_idx[ckpt_id] {
		if idx >= 0 && idx < c.slabs.len && c.slabs[idx].in_use && c.slabs[idx].id == ckpt_id {
			c.slabs[idx].pin_count++
		}
	}
}

pub fn (mut c GdnMilestoneCache) unpin_slot(ckpt_id int) {
	if idx := c.slab_id_to_idx[ckpt_id] {
		if idx >= 0 && idx < c.slabs.len && c.slabs[idx].id == ckpt_id && c.slabs[idx].pin_count > 0 {
			c.slabs[idx].pin_count--
		}
	}
}

pub fn (mut c GdnMilestoneCache) get_slot_pinned(ckpt_id int) ?&GdnMilestoneSlab {
	mut slab := c.get_slot(ckpt_id) or { return none }
	slab.pin_count++
	return slab
}

// drain_evicted_ckpts returns and clears all checkpoint IDs evicted since the previous
// drain (matching GdnMilestoneCache's caller-synchronized locking convention).
pub fn (mut c GdnMilestoneCache) drain_evicted_ckpts() []int {
	if c.last_evicted_ckpts.len == 0 {
		return []int{}
	}
	drained := c.last_evicted_ckpts.clone()
	c.last_evicted_ckpts = []int{}
	return drained
}

pub fn (mut c GdnMilestoneCache) evict_slot_if_unpinned(ckpt_id int, caller_holds_pin bool) bool {
	return c.evict_slot_core(ckpt_id, if caller_holds_pin { 1 } else { gdn_evict_unpinned_only })
}

pub fn (mut c GdnMilestoneCache) evict_slot(ckpt_id int) {
	if !c.evict_slot_core(ckpt_id, gdn_evict_unpinned_only) {
		eprintln('[gdn_state] WARN: evict_slot left pinned ckpt_id=${ckpt_id} resident')
	}
}

fn (mut c GdnMilestoneCache) evict_slot_core(ckpt_id int, max_pin int) bool {
	if idx := c.slab_id_to_idx[ckpt_id] {
		if idx >= 0 && idx < c.slabs.len && c.slabs[idx].id == ckpt_id && c.slabs[idx].pin_count > max_pin {
			eprintln('[gdn_state] WARN: evict_slot refused clearing pinned slab ckpt_id=${ckpt_id} pin_count=${c.slabs[idx].pin_count}')
			return false
		}
	}
	mut chained_hash := c.disk_ckpt_hashes[ckpt_id] or { u64(0) }
	c.disk_ckpt_hashes.delete(ckpt_id)
	c.disk_ckpts.delete(ckpt_id)
	_ = c.evict(ckpt_id)
	if idx := c.slab_id_to_idx[ckpt_id] {
		c.slab_id_to_idx.delete(ckpt_id)
		if idx >= 0 && idx < c.slabs.len && c.slabs[idx].id == ckpt_id {
			mut slab := c.slabs[idx]
			if slab.chained_hash != 0 {
				chained_hash = slab.chained_hash
			}
			slab.in_use = false
			slab.pin_count = 0
			slab.id = -1
			slab.seq_len = 0
			slab.slot_id_hist = []i64{}
			slab.photon_coarse_len = 0
			slab.chained_hash = 0
		}
	}
	if c.disk_tier != unsafe { nil } {
		mut dt := unsafe { c.disk_tier }
		_ = dt.delete_page(gdn_ckpt_disk_key(ckpt_id))
		if chained_hash != 0 {
			_ = dt.delete_page(gdn_hash_disk_key(chained_hash))
		}
	}
	return true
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
		seq_pos:       seq_pos
		conv_state:    conv_state.clone()
		ssm_state:     ssm_state.clone()
		device_ptr:    device_ptr
		host_pinned:   host_pinned
		access_tick:   c.access_tick
		valid:         true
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
		seq_pos:       ms.seq_pos
		conv_state:    ms.conv_state.clone()
		ssm_state:     ms.ssm_state.clone()
		device_ptr:    ms.device_ptr
		host_pinned:   ms.host_pinned
		access_tick:   ms.access_tick
		valid:         true
	}
}

pub fn (mut c GdnMilestoneCache) restore_into_slot(ckpt_id int, mut slot GdnSlotState) !int {
	ms := c.restore(ckpt_id) or { return error('GDN milestone ${ckpt_id} not resident') }
	slot.stage_discard()
	slot.base_seq_pos = ms.seq_pos
	slot.conv_state = ms.conv_state.clone()
	slot.ssm_state = ms.ssm_state.clone()
	slot.history = []GdnCheckpoint{}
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
		if c.disk_tier.has_page(gdn_ckpt_disk_key(ckpt_id)) {
			return true
		}
	}
	slot := c.id_to_slot[ckpt_id] or { return false }
	return slot >= 0 && slot < c.ring.len && c.ring[slot].valid
		&& c.ring[slot].checkpoint_id == ckpt_id
}

pub fn (c &GdnMilestoneCache) count() int {
	mut total := c.slab_id_to_idx.len
	for ckpt_id, _ in c.id_to_slot {
		if ckpt_id !in c.slab_id_to_idx {
			total++
		}
	}
	return total
}

// ---- D7-12: Multi-Checkpoint GDN Prefill, SWA Replay Boundaries, Typed KV Domains & Unified Recurrent Tape ----

pub struct SwaReplayBoundary {
pub:
	anchor_pos   int
	window_start int
	window_end   int
}

pub enum KvDomainKind {
	token
	window
	block
	shared
}

pub struct KvDomainEntry {
pub:
	domain    KvDomainKind
	key       u64
	start_pos int
	end_pos   int
	page_ids  []int
	pinned    bool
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

pub fn (mut h TypedKvHistory) remove(key u64) bool {
	prev := h.entries[key] or { return false }
	pk := int(prev.domain)
	if h.counts[pk] > 1 {
		h.counts[pk] = h.counts[pk] - 1
	} else {
		h.counts.delete(pk)
	}
	h.entries.delete(key)
	return true
}

pub type RecurrentTapeKind = contracts.RecurrentTapeKind

pub type RecurrentTapeFrame = contracts.RecurrentTapeFrame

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

pub struct GdnHybridPoolPlan {
pub:
	active_col_floor int
	evict_slots      []int
	pin_slots        []int
	dma_bytes        u64
	int4_vec_count   u64
}

// plan_3pool_evict_then_pin computes a same-step evict-then-pin 3-pool GDN virtualization
// plan enforcing active_col_floor and batched int4 (16 B) DMA alignment accounting (A1-#59).
pub fn plan_3pool_evict_then_pin(active_col_floor int, max_pinned int, candidate_slots []int, bytes_per_slot u64) !GdnHybridPoolPlan {
	if active_col_floor < 0 || max_pinned < 0 || bytes_per_slot == 0 {
		return error('plan_3pool_evict_then_pin: invalid args')
	}
	mut evict := []int{}
	mut pin := []int{}
	for idx, slot in candidate_slots {
		if idx < max_pinned || pin.len < active_col_floor {
			pin << slot
		} else {
			evict << slot
		}
	}
	total_slots := u64(evict.len)
	if total_slots > 0 && bytes_per_slot > u64(0xFFFFFFFFFFFFFFFF) / total_slots {
		return error('plan_3pool_evict_then_pin: DMA bytes overflow')
	}
	dma_bytes := total_slots * bytes_per_slot
	return GdnHybridPoolPlan{
		active_col_floor: active_col_floor
		evict_slots:      evict
		pin_slots:        pin
		dma_bytes:        dma_bytes
		int4_vec_count:   (dma_bytes + u64(15)) / u64(16)
	}
}
