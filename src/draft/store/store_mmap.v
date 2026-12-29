module store

import contracts
import encoding.binary
import os
import sync
import sys

pub const gs_mmap_magic = 'GSMMAP01'
pub const gs_mmap_header_bytes = 64
pub const gs_mmap_slot_bytes = 16
pub const gs_mmap_max_probe = 32
pub const gs_ladder = [1, 2, 3, 4, 6, 8, 12, 16]

pub struct StoreSlot {
pub mut:
	key      u64
	next_tok u32
	count    u16
	age      u16
}

pub struct ReplayJobState {
pub mut:
	streak       int
	cap          int = 8
	last_matched int
}

@[heap]
pub struct MmapStore {
pub:
	path    string
	cap     int
	is_file bool
pub mut:
	slots           []StoreSlot
	epoch           u16 = 1
	map_ptr         &u8 = unsafe { nil }
	map_len         u64
	fd              int         = -1
	mu              &sync.Mutex = sync.new_mutex()
	inserts         u64
	gs_hits         u64 // retired by I-5 rider: mixed chain-token/lookup units; no longer written
	gs_misses       u64 // per-lookup misses (unit unchanged)
	gs_lookup_hits  u64 // per-lookup hits: hits/(hits+misses) is a true probability [0,1]
	gs_chain_tokens u64 // chain token mass (the attribution-relevant counter)
}

pub fn next_pow2_cap(cap int) int {
	if cap <= 0 {
		return 1024
	}
	if (cap & (cap - 1)) == 0 {
		return cap
	}
	mut p := 1
	for p < cap && p < (1 << 30) {
		p <<= 1
	}
	return p
}

pub fn new_mmap_store(path string, cap int) MmapStore {
	valid_cap := next_pow2_cap(cap)
	return MmapStore{
		path:    path
		cap:     valid_cap
		is_file: false
		slots:   []StoreSlot{len: valid_cap}
	}
}

fn header_checksum(cap u64, epoch u64) u64 {
	return hash_ngram(cap ^ (epoch << 32) ^ 0x47534d4d41503031)
}

fn write_header(buf &u8, cap int, epoch u16, inserts u64) {
	unsafe {
		for i := 0; i < gs_mmap_header_bytes; i++ {
			buf[i] = 0
		}
		for i := 0; i < 8; i++ {
			buf[i] = gs_mmap_magic[i]
		}
	}
	mut tmp := []u8{len: 8}
	binary.little_endian_put_u64(mut tmp, u64(cap))
	unsafe {
		for i := 0; i < 8; i++ {
			buf[8 + i] = tmp[i]
		}
	}
	binary.little_endian_put_u64(mut tmp, u64(epoch))
	unsafe {
		for i := 0; i < 8; i++ {
			buf[16 + i] = tmp[i]
		}
	}
	binary.little_endian_put_u64(mut tmp, inserts)
	unsafe {
		for i := 0; i < 8; i++ {
			buf[24 + i] = tmp[i]
		}
	}
	crc := header_checksum(u64(cap), u64(epoch))
	binary.little_endian_put_u64(mut tmp, crc)
	unsafe {
		for i := 0; i < 8; i++ {
			buf[32 + i] = tmp[i]
		}
	}
}

pub fn open_mmap_file(path string, cap int) !MmapStore {
	return open_mmap_file_inner(path, cap, unsafe { nil })
}

pub fn open_mmap_file_with_mutex(path string, cap int, mu &sync.Mutex) !MmapStore {
	return open_mmap_file_inner(path, cap, mu)
}

fn open_mmap_file_inner(path string, cap int, mu &sync.Mutex) !MmapStore {
	if cap <= 0 || (cap & (cap - 1)) != 0 {
		return error('mmap store capacity must be power-of-2, got ${cap}')
	}
	total_bytes := u64(gs_mmap_header_bytes) + u64(cap) * u64(gs_mmap_slot_bytes)
	existing_size := if os.is_file(path) { os.file_size(path) } else { u64(0) }
	mut f := os.open_file(path, 'r+') or { os.open_file(path, 'w+')! }
	fd := f.fd
	if existing_size == 0 {
		if total_bytes > u64(0x7fffffffffffffff) || sys.ftruncate(fd, i64(total_bytes)) != 0 {
			f.close()
			return error('ftruncate failed on ${path}')
		}
	} else if existing_size < total_bytes {
		f.close()
		return error('corrupt GSMMAP01 mmap file ${path}: size ${existing_size} < expected ${total_bytes}')
	}
	ptr := sys.mmap(unsafe { nil }, total_bytes, sys.prot_read | sys.prot_write, sys.map_shared,
		fd, 0)
	if ptr == sys.map_failed || ptr == unsafe { nil } {
		f.close()
		return error('mmap failed on ${path}')
	}
	mut buf := unsafe { &u8(ptr) }
	mut magic_ok := true
	mut all_zero := true
	for i := 0; i < 8; i++ {
		b := unsafe { buf[i] }
		if b != 0 {
			all_zero = false
		}
		if b != gs_mmap_magic[i] {
			magic_ok = false
		}
	}
	mut epoch := u16(1)
	mut inserts := u64(0)
	if existing_size == 0 || all_zero {
		write_header(buf, cap, epoch, inserts)
		sys.msync(buf, u64(gs_mmap_header_bytes), sys.ms_async)
	} else if !magic_ok {
		sys.munmap(buf, total_bytes)
		f.close()
		return error('corrupt GSMMAP01 magic in ${path}')
	} else {
		mut tmp := []u8{len: 8}
		unsafe {
			for i := 0; i < 8; i++ {
				tmp[i] = buf[8 + i]
			}
		}
		stored_cap := binary.little_endian_u64(tmp)
		if stored_cap != u64(cap) {
			sys.munmap(buf, total_bytes)
			f.close()
			return error('corrupt GSMMAP01 capacity in ${path}: got ${stored_cap}, want ${cap}')
		}
		unsafe {
			for i := 0; i < 8; i++ {
				tmp[i] = buf[16 + i]
			}
		}
		stored_ep := binary.little_endian_u64(tmp)
		unsafe {
			for i := 0; i < 8; i++ {
				tmp[i] = buf[24 + i]
			}
		}
		inserts = binary.little_endian_u64(tmp)
		unsafe {
			for i := 0; i < 8; i++ {
				tmp[i] = buf[32 + i]
			}
		}
		stored_crc := binary.little_endian_u64(tmp)
		if stored_crc != 0 && stored_crc != header_checksum(stored_cap, stored_ep) {
			sys.munmap(buf, total_bytes)
			f.close()
			return error('corrupt GSMMAP01 header checksum in ${path}')
		}
		if stored_ep > 0 {
			epoch = u16(stored_ep)
		}
	}
	store_mu := if mu != unsafe { nil } { mu } else { sync.new_mutex() }
	return MmapStore{
		path:    path
		cap:     cap
		is_file: true
		slots:   []StoreSlot{}
		epoch:   epoch
		map_ptr: buf
		map_len: total_bytes
		fd:      fd
		mu:      store_mu
		inserts: inserts
	}
}

fn (mut s MmapStore) sync_unlocked() {
	if s.is_file && s.map_ptr != unsafe { nil } {
		write_header(s.map_ptr, s.cap, s.epoch, s.inserts)
		sys.msync(s.map_ptr, s.map_len, sys.ms_async)
	}
}

pub fn (mut s MmapStore) sync() {
	if s.mu != unsafe { nil } {
		s.mu.lock()
		defer {
			s.mu.unlock()
		}
	}
	s.sync_unlocked()
}

pub fn (mut s MmapStore) close() {
	if s.mu != unsafe { nil } {
		s.mu.lock()
		defer {
			s.mu.unlock()
		}
	}
	if s.is_file && s.map_ptr != unsafe { nil } {
		s.sync_unlocked()
		sys.munmap(s.map_ptr, s.map_len)
	}
	s.map_ptr = unsafe { nil }
	s.map_len = 0
	if s.fd >= 0 {
		sys.close(s.fd)
		s.fd = -1
	}
}

pub fn (mut s MmapStore) close_discard_unlocked() {
	if s.is_file && s.map_ptr != unsafe { nil } {
		sys.munmap(s.map_ptr, s.map_len)
	}
	s.map_ptr = unsafe { nil }
	s.map_len = 0
	if s.fd >= 0 {
		sys.close(s.fd)
		s.fd = -1
	}
}

pub fn (mut s MmapStore) close_discard() {
	if s.mu != unsafe { nil } {
		s.mu.lock()
		defer {
			s.mu.unlock()
		}
	}
	s.close_discard_unlocked()
}

fn (s &MmapStore) read_slot(idx int) StoreSlot {
	if !s.is_file {
		return s.slots[idx]
	}
	off := u64(gs_mmap_header_bytes) + u64(idx) * u64(gs_mmap_slot_bytes)
	if s.map_ptr == unsafe { nil } || off + u64(gs_mmap_slot_bytes) > s.map_len {
		return StoreSlot{}
	}
	unsafe {
		p := s.map_ptr + off
		key := u64(p[0]) | (u64(p[1]) << 8) | (u64(p[2]) << 16) | (u64(p[3]) << 24) |
			(u64(p[4]) << 32) | (u64(p[5]) << 40) | (u64(p[6]) << 48) | (u64(p[7]) << 56)
		next_tok := u32(p[8]) | (u32(p[9]) << 8) | (u32(p[10]) << 16) | (u32(p[11]) << 24)
		count := u16(p[12]) | (u16(p[13]) << 8)
		age := u16(p[14]) | (u16(p[15]) << 8)
		return StoreSlot{
			key:      key
			next_tok: next_tok
			count:    count
			age:      age
		}
	}
}

fn (mut s MmapStore) write_slot(idx int, slot StoreSlot) {
	if !s.is_file {
		s.slots[idx] = slot
		return
	}
	off := u64(gs_mmap_header_bytes) + u64(idx) * u64(gs_mmap_slot_bytes)
	unsafe {
		mut p := s.map_ptr + off
		p[0] = u8(slot.key & 0xff)
		p[1] = u8((slot.key >> 8) & 0xff)
		p[2] = u8((slot.key >> 16) & 0xff)
		p[3] = u8((slot.key >> 24) & 0xff)
		p[4] = u8((slot.key >> 32) & 0xff)
		p[5] = u8((slot.key >> 40) & 0xff)
		p[6] = u8((slot.key >> 48) & 0xff)
		p[7] = u8((slot.key >> 56) & 0xff)
		p[8] = u8(slot.next_tok & 0xff)
		p[9] = u8((slot.next_tok >> 8) & 0xff)
		p[10] = u8((slot.next_tok >> 16) & 0xff)
		p[11] = u8((slot.next_tok >> 24) & 0xff)
		p[12] = u8(slot.count & 0xff)
		p[13] = u8((slot.count >> 8) & 0xff)
		p[14] = u8(slot.age & 0xff)
		p[15] = u8((slot.age >> 8) & 0xff)
	}
}

fn hash_ngram(key u64) u64 {
	mut z := key ^ 0x9e3779b97f4a7c15
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return z ^ (z >> 31)
}

pub fn ngram_key(tokens []u32, k int) u64 {
	if k <= 0 || tokens.len < k {
		return 0
	}
	mut h := u64(0xcbf29ce484222325) ^ (u64(k) * 0x9e3779b97f4a7c15)
	start := tokens.len - k
	for i := start; i < tokens.len; i++ {
		h ^= u64(tokens[i]) + 0x517cc1b727220a95
		h = hash_ngram(h)
	}
	if h == 0 {
		return 1
	}
	return h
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
		cur := s.read_slot(idx)
		if cur.key == 0 {
			s.write_slot(idx, StoreSlot{
				key:      key
				next_tok: next_tok
				count:    1
				age:      s.epoch
			})
			s.inserts++
			return
		}
		if cur.key == key {
			if cur.next_tok == next_tok {
				cnt := if cur.count < 65535 { u16(cur.count + 1) } else { cur.count }
				s.write_slot(idx, StoreSlot{
					key:      key
					next_tok: next_tok
					count:    cnt
					age:      s.epoch
				})
			} else if cur.count > 1 {
				// Boyer-Moore majority vote: decrement count on conflict without immediately overwriting.
				s.write_slot(idx, StoreSlot{
					key:      key
					next_tok: cur.next_tok
					count:    u16(cur.count - 1)
					age:      cur.age
				})
			} else {
				s.write_slot(idx, StoreSlot{
					key:      key
					next_tok: next_tok
					count:    1
					age:      s.epoch
				})
			}
			s.inserts++
			return
		}
		score := u32(cur.count) + u32(cur.age)
		if score < best_score {
			best_score = score
			victim = idx
		}
	}
	s.write_slot(victim, StoreSlot{
		key:      key
		next_tok: next_tok
		count:    1
		age:      s.epoch
	})
	s.inserts++
}

pub fn (s &MmapStore) lookup(key u64) ?u32 {
	if s.cap <= 0 || key == 0 {
		return none
	}
	mask := u64(s.cap - 1)
	base := hash_ngram(key) & mask
	for p := 0; p < gs_mmap_max_probe; p++ {
		idx := int((base + u64(p)) & mask)
		cur := s.read_slot(idx)
		if cur.key == 0 {
			return none
		}
		if cur.key == key {
			return cur.next_tok
		}
	}
	return none
}

pub fn (mut s MmapStore) ingest_ladder(tokens []u32) {
	if tokens.len < 2 {
		return
	}
	prefix := tokens[..tokens.len - 1]
	target := tokens[tokens.len - 1]
	for k in gs_ladder {
		if prefix.len >= k {
			key := ngram_key(prefix, k)
			s.insert(key, target)
		}
	}
}

pub fn (mut s MmapStore) ingest_sequence(tokens []u32) {
	if tokens.len < 2 {
		return
	}
	for end := 2; end <= tokens.len; end++ {
		s.ingest_ladder(tokens[..end])
	}
}

pub fn (s &MmapStore) predict_chain_readonly(prefix []u32, max_len int) []u32 {
	if prefix.len == 0 || max_len <= 0 || s.cap <= 0 {
		return []u32{}
	}
	tail_len := if prefix.len < 16 { prefix.len } else { 16 }
	start := prefix.len - tail_len
	mut work := []u32{cap: tail_len + max_len}
	for i := start; i < prefix.len; i++ {
		work << prefix[i]
	}
	mut out := []u32{cap: max_len}
	for _ in 0 .. max_len {
		mut found := false
		mut next_tok := u32(0)
		// Probe longest n-gram down to 1-gram
		for i := gs_ladder.len - 1; i >= 0; i-- {
			k := gs_ladder[i]
			if work.len < k {
				continue
			}
			key := ngram_key(work, k)
			if tok := s.lookup(key) {
				next_tok = tok
				found = true
				break
			}
		}
		if !found {
			break
		}
		out << next_tok
		work << next_tok
	}
	return out
}

pub fn (mut s MmapStore) predict_chain(prefix []u32, max_len int) []u32 {
	chain := s.predict_chain_readonly(prefix, max_len)
	// I-5 rider split (research/I5-TELEMETRY-ATTRIBUTION.md §4bis): lookup outcomes and
	// chain token mass go to separate counters — the old gs_hits mixed the two units.
	if chain.len > 0 {
		s.gs_lookup_hits++
		s.gs_chain_tokens += u64(chain.len)
	} else if max_len > 0 {
		s.gs_misses++
	}
	return chain
}

pub fn (mut s MmapStore) record_attribution(hits u64, misses u64) {
	// Token-shaped args -> gs_chain_tokens; routing them into a lookup-hit counter
	// is the unit-mix migration this split forbids (§4bis retarget).
	s.gs_chain_tokens += hits
	s.gs_misses += misses
}

pub fn (s &MmapStore) gs_hit_rate() f64 {
	total := s.gs_lookup_hits + s.gs_misses
	if total == 0 {
		return 0.0
	}
	return f64(s.gs_lookup_hits) / f64(total)
}

pub fn (s &MmapStore) gs_stats() (u64, u64, u64) {
	return s.gs_lookup_hits, s.gs_misses, s.gs_chain_tokens
}

pub fn (mut s MmapStore) bump_epoch() u16 {
	if s.epoch == 65535 {
		s.epoch = 1
	} else {
		s.epoch++
	}
	return s.epoch
}

pub fn effective_replay_cap(base_r int, hybrid_h int, n_replay_rows int, total_rows int, batch_cap_on bool) int {
	if !batch_cap_on || base_r < 1 || total_rows <= 0 || n_replay_rows <= 0 {
		return base_r
	}
	if hybrid_h >= base_r {
		return base_r
	}
	clamped_r := if base_r > 4096 { 4096 } else { base_r }
	clamped_h := if hybrid_h < 1 {
		1
	} else if hybrid_h > clamped_r {
		clamped_r
	} else {
		hybrid_h
	}
	clamped_tot := if total_rows > 1024 { 1024 } else { total_rows }
	return contracts.effective_replay_cap_bound(clamped_r, clamped_h, n_replay_rows, clamped_tot, batch_cap_on)
}

pub fn ramp_initial_cap(base_r int, matched int, ramp_on bool) int {
	if !ramp_on {
		return base_r
	}
	candidate := if matched * 4 > 32 { matched * 4 } else { 32 }
	return if candidate < base_r { candidate } else { base_r }
}
