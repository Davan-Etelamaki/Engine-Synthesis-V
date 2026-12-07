module draft

import encoding.binary
import os

#include <sys/mman.h>

fn C.msync(addr voidptr, len uint, flags i32) i32

pub const gs_mmap_magic = 'GSMMAP01'
pub const gs_mmap_header_bytes = 64
pub const gs_mmap_slot_bytes = 16
pub const gs_mmap_max_probe = 32

const prot_read = 1
const prot_write = 2
const map_shared = 1
const ms_async = 1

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
	path       string
	cap        int
	is_file    bool
pub mut:
	slots      []StoreSlot
	epoch      u16 = 1
	map_ptr    &u8 = unsafe { nil }
	map_len    u64
	fd         int = -1
}

pub fn new_mmap_store(path string, cap int) MmapStore {
	return MmapStore{
		path: path
		cap: cap
		is_file: false
		slots: []StoreSlot{len: cap}
	}
}

pub fn open_mmap_file(path string, cap int) !MmapStore {
	if cap <= 0 || (cap & (cap - 1)) != 0 {
		return error('mmap store capacity must be power-of-2, got ${cap}')
	}
	total_bytes := u64(gs_mmap_header_bytes + cap * gs_mmap_slot_bytes)
	mut f := os.open_file(path, 'r+') or { os.open_file(path, 'w+')! }
	fd := f.fd
	if C.ftruncate(fd, total_bytes) != 0 {
		f.close()
		return error('ftruncate failed on ${path}')
	}
	ptr := unsafe { C.mmap(unsafe { nil }, uint(total_bytes), prot_read | prot_write, map_shared, fd, 0) }
	if ptr == voidptr(-1) || ptr == unsafe { nil } {
		f.close()
		return error('mmap failed on ${path}')
	}
	mut buf := unsafe { &u8(ptr) }
	// Stamp magic + capacity if fresh/blank header
	mut magic_ok := true
	for i := 0; i < 8; i++ {
		if unsafe { buf[i] } != gs_mmap_magic[i] {
			magic_ok = false
			break
		}
	}
	if !magic_ok {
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
	}
	return MmapStore{
		path: path
		cap: cap
		is_file: true
		slots: []StoreSlot{}
		map_ptr: buf
		map_len: total_bytes
		fd: fd
	}
}

pub fn (mut s MmapStore) close() {
	if s.is_file && s.map_ptr != unsafe { nil } {
		C.msync(s.map_ptr, uint(s.map_len), ms_async)
		unsafe { C.munmap(s.map_ptr, uint(s.map_len)) }
		s.map_ptr = unsafe { nil }
	}
	if s.fd >= 0 {
		C.close(s.fd)
		s.fd = -1
	}
}

fn (s &MmapStore) read_slot(idx int) StoreSlot {
	if !s.is_file {
		return s.slots[idx]
	}
	off := gs_mmap_header_bytes + idx * gs_mmap_slot_bytes
	mut b := []u8{len: gs_mmap_slot_bytes}
	unsafe {
		for i := 0; i < gs_mmap_slot_bytes; i++ {
			b[i] = s.map_ptr[off + i]
		}
	}
	return StoreSlot{
		key: binary.little_endian_u64(b[0..8])
		next_tok: binary.little_endian_u32(b[8..12])
		count: binary.little_endian_u16(b[12..14])
		age: binary.little_endian_u16(b[14..16])
	}
}

fn (mut s MmapStore) write_slot(idx int, slot StoreSlot) {
	if !s.is_file {
		s.slots[idx] = slot
		return
	}
	off := gs_mmap_header_bytes + idx * gs_mmap_slot_bytes
	mut b := []u8{len: gs_mmap_slot_bytes}
	binary.little_endian_put_u64(mut b[0..8], slot.key)
	binary.little_endian_put_u32(mut b[8..12], slot.next_tok)
	binary.little_endian_put_u16(mut b[12..14], slot.count)
	binary.little_endian_put_u16(mut b[14..16], slot.age)
	unsafe {
		for i := 0; i < gs_mmap_slot_bytes; i++ {
			s.map_ptr[off + i] = b[i]
		}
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
		cur := s.read_slot(idx)
		if cur.key == 0 || cur.key == key {
			cnt := if cur.key == key && cur.count < 65535 {
				u16(cur.count + 1)
			} else if cur.key == key {
				cur.count
			} else {
				u16(1)
			}
			s.write_slot(idx, StoreSlot{
				key: key
				next_tok: next_tok
				count: cnt
				age: s.epoch
			})
			return
		}
		score := u32(cur.count) + u32(cur.age)
		if score < best_score {
			best_score = score
			victim = idx
		}
	}
	s.write_slot(victim, StoreSlot{
		key: key
		next_tok: next_tok
		count: 1
		age: s.epoch
	})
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
