module storage

import sync

#flag linux -Desv_uring_syscall=syscall
#flag -I @VMODROOT/src/storage
#include <uring_atomic_helper.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

fn C.esv_atomic_load_acquire_u32(p &u32) u32
fn C.esv_atomic_store_release_u32(p &u32, v u32)

// ---- Direct-Syscall Linux io_uring Async Batch Read Path (with pread_all fallback) ----

const uring_nr_setup = i64(425)
const uring_nr_enter = i64(426)
const uring_op_read = u8(22)
const uring_enter_getevents = u32(1)
const uring_feat_single_mmap = u32(1)
const uring_setup_coop_taskrun = u32(1 << 8)
const uring_off_sq_ring = i64(0x0)
const uring_off_cq_ring = i64(0x8000000)
const uring_off_sqes = i64(0x10000000)

struct IoUringSqOffsets {
mut:
	head         u32
	tail         u32
	ring_mask    u32
	ring_entries u32
	flags        u32
	dropped      u32
	array        u32
	resv1        u32
	user_addr    u64
}

struct IoUringCqOffsets {
mut:
	head         u32
	tail         u32
	ring_mask    u32
	ring_entries u32
	overflow     u32
	cqes         u32
	flags        u32
	resv1        u32
	user_addr    u64
}

struct IoUringParams {
mut:
	sq_entries     u32
	cq_entries     u32
	flags          u32
	sq_thread_cpu  u32
	sq_thread_idle u32
	features       u32
	wq_fd          u32
	resv           [3]u32
	sq_off         IoUringSqOffsets
	cq_off         IoUringCqOffsets
}

struct IoUringSqe {
mut:
	opcode    u8
	flags     u8
	ioprio    u16
	fd        i32
	off       u64
	addr      u64
	len       u32
	rw_flags  u32
	user_data u64
	pad       [24]u8
}

struct IoUringCqe {
mut:
	user_data u64
	res       i32
	flags     u32
}

pub struct IoUringReadReq {
pub:
	fd     int = -1
	path   string
	offset u64
	length int
	dst    voidptr
}

pub struct IoUringReadResult {
pub:
	bytes_read      []int
	used_io_uring   bool
	fallback_reason string
}

fn next_pow2_u32(v int) u32 {
	mut n := u32(1)
	target := if v < 4 { u32(4) } else { u32(v) }
	for n < target && n < u32(256) {
		n <<= 1
	}
	return n
}

fn fallback_pread_batch(reqs []IoUringReadReq, reason string) IoUringReadResult {
	mut out := []int{len: reqs.len, init: 0}
	for i, req in reqs {
		if req.length <= 0 || req.dst == unsafe { nil } {
			continue
		}
		mut fd := req.fd
		mut opened_tmp := false
		if fd < 0 {
			fd = C.open(&char(req.path.str), C.O_RDONLY, u32(0))
			if fd < 0 {
				continue
			}
			opened_tmp = true
		}
		out[i] = pread_all(fd, req.dst, req.length, req.offset)
		if opened_tmp {
			C.close(fd)
		}
	}
	return IoUringReadResult{
		bytes_read:      out
		used_io_uring:   false
		fallback_reason: reason
	}
}

struct PersistentIoUring {
mut:
	mu          &sync.Mutex = sync.new_mutex()
	fd          int         = -1
	sq_ptr      voidptr
	cq_ptr      voidptr
	sqes_ptr    voidptr
	sq_map_sz   u64
	cq_ring_sz  u64
	sqes_sz     u64
	single_mmap bool
	params      IoUringParams
	flags_used  u32
}

fn (mut r PersistentIoUring) close_locked() {
	if r.sqes_ptr != unsafe { nil } {
		C.munmap(r.sqes_ptr, r.sqes_sz)
		r.sqes_ptr = unsafe { nil }
	}
	if !r.single_mmap && r.cq_ptr != unsafe { nil } {
		C.munmap(r.cq_ptr, r.cq_ring_sz)
	}
	r.cq_ptr = unsafe { nil }
	if r.sq_ptr != unsafe { nil } {
		C.munmap(r.sq_ptr, r.sq_map_sz)
		r.sq_ptr = unsafe { nil }
	}
	if r.fd >= 0 {
		C.close(r.fd)
		r.fd = -1
	}
	r.flags_used = 0
}

fn (mut r PersistentIoUring) close() {
	r.mu.@lock()
	defer { r.mu.unlock() }
	r.close_locked()
}

fn (mut r PersistentIoUring) ensure_open_locked(entries u32, allow_opt_flags bool) string {
	if r.fd >= 0 { return '' }
	mut params := IoUringParams{}
	mut ring_fd := -1
	if allow_opt_flags {
		params.flags = uring_setup_coop_taskrun
		ring_fd = int(C.esv_uring_syscall(uring_nr_setup, u64(entries), u64(voidptr(&params)), 0, 0, 0, 0))
	}
	if ring_fd < 0 {
		params = IoUringParams{}
		ring_fd = int(C.esv_uring_syscall(uring_nr_setup, u64(entries), u64(voidptr(&params)), 0, 0, 0, 0))
		if ring_fd < 0 { return 'io_uring_setup_errno_${C.errno}' }
	}
	sq_ring_sz := u64(params.sq_off.array) + u64(params.sq_entries) * u64(4)
	cq_ring_sz := u64(params.cq_off.cqes) + u64(params.cq_entries) * u64(sizeof(IoUringCqe))
	single_mmap := (params.features & uring_feat_single_mmap) != 0
	sq_map_sz := if single_mmap && cq_ring_sz > sq_ring_sz { cq_ring_sz } else { sq_ring_sz }
	mut sq_ptr := C.mmap(unsafe { nil }, sq_map_sz, C.PROT_READ | C.PROT_WRITE, C.MAP_SHARED | C.MAP_POPULATE, ring_fd, uring_off_sq_ring)
	if sq_ptr == voidptr(-1) || sq_ptr == unsafe { nil } {
		C.close(ring_fd)
		return 'mmap_sq_ring_failed'
	}
	mut cq_ptr := sq_ptr
	if !single_mmap {
		cq_ptr = C.mmap(unsafe { nil }, cq_ring_sz, C.PROT_READ | C.PROT_WRITE, C.MAP_SHARED | C.MAP_POPULATE, ring_fd, uring_off_cq_ring)
		if cq_ptr == voidptr(-1) || cq_ptr == unsafe { nil } {
			C.munmap(sq_ptr, sq_map_sz)
			C.close(ring_fd)
			return 'mmap_cq_ring_failed'
		}
	}
	sqes_sz := u64(params.sq_entries) * u64(sizeof(IoUringSqe))
	sqes_ptr := C.mmap(unsafe { nil }, sqes_sz, C.PROT_READ | C.PROT_WRITE, C.MAP_SHARED | C.MAP_POPULATE, ring_fd, uring_off_sqes)
	if sqes_ptr == voidptr(-1) || sqes_ptr == unsafe { nil } {
		if !single_mmap { C.munmap(cq_ptr, cq_ring_sz) }
		C.munmap(sq_ptr, sq_map_sz)
		C.close(ring_fd)
		return 'mmap_sqes_failed'
	}
	r.fd, r.sq_ptr, r.cq_ptr, r.sqes_ptr = ring_fd, sq_ptr, cq_ptr, sqes_ptr
	r.sq_map_sz, r.cq_ring_sz, r.sqes_sz = sq_map_sz, cq_ring_sz, sqes_sz
	r.single_mmap, r.params, r.flags_used = single_mmap, params, params.flags
	return ''
}

fn (mut r PersistentIoUring) read_batch(reqs []IoUringReadReq, entries u32) IoUringReadResult {
	if reqs.len == 0 { return IoUringReadResult{ bytes_read: []int{}, used_io_uring: false } }
	$if !linux { return fallback_pread_batch(reqs, 'non_linux') }
	r.mu.@lock()
	defer { r.mu.unlock() }
	for attempt := 0; attempt < 2; attempt++ {
		err := r.ensure_open_locked(entries, attempt == 0)
		if err.len > 0 { return fallback_pread_batch(reqs, err) }
		mut fds := []int{len: reqs.len, init: -1}
		mut opened_tmp := []bool{len: reqs.len, init: false}
		sq_tail_ptr := unsafe { &u32(u64(r.sq_ptr) + u64(r.params.sq_off.tail)) }
		sq_mask := unsafe { *(&u32(u64(r.sq_ptr) + u64(r.params.sq_off.ring_mask))) }
		sq_array := unsafe { &u32(u64(r.sq_ptr) + u64(r.params.sq_off.array)) }
		sqes := unsafe { &IoUringSqe(r.sqes_ptr) }
		cq_head_ptr := unsafe { &u32(u64(r.cq_ptr) + u64(r.params.cq_off.head)) }
		cq_tail_ptr := unsafe { &u32(u64(r.cq_ptr) + u64(r.params.cq_off.tail)) }
		cq_mask := unsafe { *(&u32(u64(r.cq_ptr) + u64(r.params.cq_off.ring_mask))) }
		cqes := unsafe { &IoUringCqe(u64(r.cq_ptr) + u64(r.params.cq_off.cqes)) }
		mut out := []int{len: reqs.len, init: 0}
		max_batch := int(r.params.sq_entries)
		mut cursor := 0
		mut retry_no_flags := false
		mut enter_err := ''
		for cursor < reqs.len && !retry_no_flags && enter_err.len == 0 {
			mut batch_submitted := 0
			mut tail := unsafe { C.esv_atomic_load_acquire_u32(sq_tail_ptr) }
			for cursor < reqs.len && batch_submitted < max_batch {
				idx := cursor
				cursor++
				req := reqs[idx]
				if req.length <= 0 || req.dst == unsafe { nil } { continue }
				mut fd := req.fd
				if fd < 0 {
					fd = C.open(&char(req.path.str), C.O_RDONLY, u32(0))
					if fd < 0 { continue }
					opened_tmp[idx] = true
				}
				fds[idx] = fd
				slot := tail & sq_mask
				unsafe {
					mut sqe := &sqes[slot]
					C.memset(sqe, 0, u64(sizeof(IoUringSqe)))
					sqe.opcode, sqe.fd, sqe.off = uring_op_read, i32(fd), req.offset
					sqe.addr, sqe.len, sqe.user_data = u64(req.dst), u32(req.length), u64(idx)
					sq_array[slot] = slot
				}
				tail++
				batch_submitted++
			}
			if batch_submitted == 0 { continue }
			unsafe { C.esv_atomic_store_release_u32(sq_tail_ptr, tail) }
			mut reaped := 0
			mut to_submit := u32(batch_submitted)
			for reaped < batch_submitted {
				need := u32(batch_submitted - reaped)
				erc := C.esv_uring_syscall(uring_nr_enter, u64(r.fd), u64(to_submit), u64(need), u64(uring_enter_getevents), 0, 0)
				to_submit = 0
				if erc < 0 {
					if C.errno == C.EINTR { continue }
					if C.errno == C.EEXIST && r.flags_used != 0 && attempt == 0 {
						r.close_locked()
						retry_no_flags = true
						break
					}
					r.close_locked()
					enter_err = 'io_uring_enter_errno_${C.errno}'
					break
				}
				mut head := unsafe { C.esv_atomic_load_acquire_u32(cq_head_ptr) }
				cq_tail := unsafe { C.esv_atomic_load_acquire_u32(cq_tail_ptr) }
				for head != cq_tail {
					cqe := unsafe { cqes[head & cq_mask] }
					req_idx := int(cqe.user_data)
					if req_idx >= 0 && req_idx < reqs.len {
						if cqe.res > 0 {
							got := int(cqe.res)
							if got < reqs[req_idx].length && fds[req_idx] >= 0 {
								rem := pread_all(fds[req_idx], unsafe { voidptr(u64(reqs[req_idx].dst) + u64(got)) }, reqs[req_idx].length - got, reqs[req_idx].offset + u64(got))
								out[req_idx] = got + rem
							} else { out[req_idx] = got }
						} else { out[req_idx] = 0 }
					}
					head++
					reaped++
				}
				unsafe { C.esv_atomic_store_release_u32(cq_head_ptr, head) }
			}
		}
		for i := 0; i < fds.len; i++ { if opened_tmp[i] && fds[i] >= 0 { C.close(fds[i]) } }
		if retry_no_flags { continue }
		if enter_err.len > 0 { return fallback_pread_batch(reqs, enter_err) }
		return IoUringReadResult{ bytes_read: out, used_io_uring: true }
	}
	return fallback_pread_batch(reqs, 'io_uring_retry_exhausted')
}

pub fn io_uring_read_batch(reqs []IoUringReadReq) IoUringReadResult {
	mut ring := PersistentIoUring{}
	defer { ring.close() }
	return ring.read_batch(reqs, next_pow2_u32(reqs.len))
}

// read_pages_batch_uring reads a batch of persisted pages via direct io_uring
// (falling back to pread_all if unavailable), verifying CRC32C and SHA-256.
pub fn (mut dt DiskTier) read_pages_batch_uring(hashes []u64) ([][]u8, bool) {
	mut out := [][]u8{len: hashes.len}
	if hashes.len == 0 { return out, false }
	dt.begin_demand_read()
	defer { dt.end_demand_read() }
	mut reqs := []IoUringReadReq{cap: hashes.len}
	mut req_orig_idx := []int{cap: hashes.len}
	mut req_locs := []PageLoc{cap: hashes.len}
	mut req_abufs := []voidptr{cap: hashes.len}
	mut req_acaps := []int{cap: hashes.len}
	mut pinned_segs := []int{cap: hashes.len}
	dt.mu.@lock()
	verify_sha := dt.verify_sha256
	for i, h in hashes {
		if loc := dt.page_index[h] {
			dt.access_tick++
			dt.page_index[h] = PageLoc{ seg_id: loc.seg_id, offset: loc.offset, length: loc.length, last_access: dt.access_tick, crc32: loc.crc32, has_crc: loc.has_crc, sha256_sum: loc.sha256_sum, token_ids: loc.token_ids }
			dt.lru_touch_locked(h)
			if loc.length <= 0 {
				out[i] = []u8{}
				dt.hits++
				continue
			}
			fd := dt.seg_fds[loc.seg_id] or { -1 }
			dt.acquire_seg_ref_locked(loc.seg_id)
			pinned_segs << loc.seg_id
			out[i] = []u8{len: loc.length}
			if dt.use_o_direct {
				aligned_len := int(align4k(u64(loc.length)))
				abuf, acap := dt.acquire_aligned_buf(aligned_len)
				if abuf != unsafe { nil } {
					reqs << IoUringReadReq{ fd: fd, path: dt.segment_path(loc.seg_id), offset: loc.offset, length: aligned_len, dst: abuf }
					req_abufs << abuf
					req_acaps << acap
				} else {
					reqs << IoUringReadReq{ fd: fd, path: dt.segment_path(loc.seg_id), offset: loc.offset, length: loc.length, dst: out[i].data }
					req_abufs << unsafe { voidptr(nil) }
					req_acaps << 0
				}
			} else {
				reqs << IoUringReadReq{ fd: fd, path: dt.segment_path(loc.seg_id), offset: loc.offset, length: loc.length, dst: out[i].data }
				req_abufs << unsafe { voidptr(nil) }
				req_acaps << 0
			}
			req_orig_idx << i
			req_locs << loc
		} else { dt.misses++ }
	}
	dt.mu.unlock()
	defer {
		if pinned_segs.len > 0 {
			dt.mu.@lock()
			for seg_id in pinned_segs { dt.release_seg_ref_locked(seg_id) }
			dt.mu.unlock()
		}
	}
	if reqs.len == 0 { return out, false }
	res := if reqs.len <= 256 { dt.uring.read_batch(reqs, u32(256)) } else { io_uring_read_batch(reqs) }
	mut hits_add := u64(0)
	mut misses_add := u64(0)
	for j, orig_i in req_orig_idx {
		loc := req_locs[j]
		mut got := if j < res.bytes_read.len { res.bytes_read[j] } else { 0 }
		if req_abufs[j] != unsafe { nil } {
			if got >= loc.length {
				unsafe { C.memcpy(out[orig_i].data, req_abufs[j], u64(loc.length)) }
			}
			dt.release_aligned_buf(req_abufs[j], req_acaps[j])
		}
		if dt.use_o_direct && got < loc.length {
			bfd := C.open(&char(reqs[j].path.str), C.O_RDONLY, u32(0))
			if bfd >= 0 {
				got = pread_all(bfd, out[orig_i].data, loc.length, loc.offset)
				C.close(bfd)
			}
		}
		bad_crc := (loc.has_crc || loc.crc32 != 0) && crc32c(out[orig_i]) != loc.crc32
		bad_sha := verify_sha && loc.length > 0 && (!sha256_is_nonzero(loc.sha256_sum) || !sha256_equal(sha256_bytes32(out[orig_i]), loc.sha256_sum))
		if got < loc.length || bad_crc || bad_sha {
			out[orig_i] = []u8{}
			misses_add++
			continue
		}
		hits_add++
	}
	dt.mu.@lock()
	dt.hits += hits_add
	dt.misses += misses_add
	if res.used_io_uring { dt.io_uring_reads += u64(reqs.len) } else { dt.io_uring_fallbacks += u64(reqs.len) }
	dt.mu.unlock()
	return out, res.used_io_uring
}
