module draft

pub const gs_mmap_magic = 'GSMMAP01'
pub const gs_mmap_header_bytes = 64
pub const gs_mmap_slot_bytes = 16
pub const gs_mmap_max_probe = 32

pub struct StoreSlot {
pub mut:
	key      u64
	next_tok u32
	count    u16
	age      u16
}

pub struct ReplayJobState {
pub mut:
	streak    int
	cap       int = 8
	last_matched int
}

pub struct MmapStore {
pub:
	path string
	cap  int
pub mut:
	slots []StoreSlot
	epoch u16 = 1
}

pub fn new_mmap_store(path string, cap int) MmapStore {
	return MmapStore{
		path: path
		cap: cap
		slots: []StoreSlot{len: cap}
	}
}

fn hash_ngram(key u64) u64 {
	mut z := key ^ 0x9e3779b97f4a7c15
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

pub fn (mut s MmapStore) insert(key u64, next_tok u32) {
	if s.cap <= 0 || key == 0 {
		return
	}
	mask := u64(s.cap - 1)
	base := hash_ngram(key) & mask
	mut victim := int(base)
	mut best_score := u32(0xffffffff)
	for p := 0; p < gs_mmap_max_probe; p++ {
		idx := int((base + u64(p)) & mask)
		if s.slots[idx].key == 0 || s.slots[idx].key == key {
			s.slots[idx].key = key
			s.slots[idx].next_tok = next_tok
			if s.slots[idx].count < 65535 {
				s.slots[idx].count++
			}
			s.slots[idx].age = s.epoch
			return
		}
		score := u32(s.slots[idx].count) + u32(s.slots[idx].age)
		if score < best_score {
			best_score = score
			victim = idx
		}
	}
	s.slots[victim] = StoreSlot{
		key: key
		next_tok: next_tok
		count: 1
		age: s.epoch
	}
}

pub fn (s &MmapStore) lookup(key u64) ?u32 {
	if s.cap <= 0 || key == 0 {
		return none
	}
	mask := u64(s.cap - 1)
	base := hash_ngram(key) & mask
	for p := 0; p < gs_mmap_max_probe; p++ {
		idx := int((base + u64(p)) & mask)
		if s.slots[idx].key == 0 {
			return none
		}
		if s.slots[idx].key == key {
			return s.slots[idx].next_tok
		}
	}
	return none
}

pub fn effective_replay_cap(base_r int, hybrid_h int, n_replay_rows int, total_rows int, batch_cap_on bool) int {
	if !batch_cap_on || total_rows <= 0 || n_replay_rows <= 0 {
		return base_r
	}
	scaled := (base_r * n_replay_rows) / total_rows
	return if scaled > hybrid_h { scaled } else { hybrid_h }
}

pub fn ramp_initial_cap(base_r int, matched int, ramp_on bool) int {
	if !ramp_on {
		return base_r
	}
	candidate := if matched * 4 > 32 { matched * 4 } else { 32 }
	return if candidate < base_r { candidate } else { base_r }
}
