module storage

import sync
import sys

// ---- Direct-Syscall Linux io_uring Async Batch Read Path (with pread_all fallback) ----

const uring_nr_setup = i64(425)
const uring_nr_enter = i64(426)
const uring_op_read = u8(22)
const uring_enter_getevents = u32(1)
const uring_feat_single_mmap = u32(1)
const uring_setup_coop_taskrun = u32(1 << 8)
const uring_setup_single_issuer = u32(1 << 12)
const uring_o_noatime = linux_o_noatime()
const uring_off_sq_ring = i64(0x0)
const uring_off_cq_ring = i64(0x8000000)
const uring_off_sqes = i64(0x10000000)
const uring_max_quarantined_bufs = 256
const uring_max_quarantined_rings = 4

fn linux_o_noatime() int {
	$if linux {
		// Linux asm-generic/fcntl.h: O_NOATIME == 01000000 (1 << 18).
		return 1 << 18
	}
	return 0
}

fn uring_setup_flag_candidates(allow_opt_flags bool, allow_single_issuer bool) []u32 {
	if !allow_opt_flags {
		return [u32(0)]
	}
	if allow_single_issuer {
		return [
			uring_setup_coop_taskrun | uring_setup_single_issuer,
			uring_setup_coop_taskrun,
			u32(0),
		]
	}
	return [
		uring_setup_coop_taskrun,
		u32(0),
	]
}

fn uring_setup_with_fallback(entries u32, allow_opt_flags bool, allow_single_issuer bool, setup_fn fn (u32, &IoUringParams) (int, int)) (int, IoUringParams, int) {
	candidates := uring_setup_flag_candidates(allow_opt_flags, allow_single_issuer)
	mut last_err := 0
	for i, flags in candidates {
		mut params := IoUringParams{
			flags: flags
		}
		fd, err_no := setup_fn(entries, &params)
		if fd >= 0 {
			return fd, params, 0
		}
		last_err = err_no
		if i + 1 < candidates.len && err_no != sys.einval {
			return -1, IoUringParams{}, last_err
		}
	}
	return -1, IoUringParams{}, last_err
}

fn open_readonly_noatime_with_fallback(path string, base_flags int, open_fn fn (string, int) (int, int)) (int, int, bool) {
	if uring_o_noatime != 0 {
		fd, err_no := open_fn(path, base_flags | uring_o_noatime)
		if fd >= 0 {
			return fd, 0, true
		}
		if err_no != sys.eperm {
			return -1, err_no, false
		}
	}
	fd, err_no := open_fn(path, base_flags)
	if fd >= 0 {
		return fd, 0, false
	}
	return -1, err_no, false
}

fn open_shard_readonly(path string) int {
	base_flags := sys.o_rdonly | disk_open_safe_flags
	fd, err_no, _ := open_readonly_noatime_with_fallback(path, base_flags, fn (p string, flags int) (int, int) {
		res := sys.open(p, flags)
		return res, if res < 0 { sys.last_errno() } else { 0 }
	})
	if fd < 0 && err_no != 0 && err_no != sys.enoent {
		eprintln('[disk_tier_uring] WARN: open failed for ${path} (errno=${err_no})')
	}
	return fd
}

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

struct QuarantinedIoUring {
	fd          int = -1
	sq_ptr      voidptr
	cq_ptr      voidptr
	sqes_ptr    voidptr
	sq_map_sz   u64
	cq_ring_sz  u64
	sqes_sz     u64
	single_mmap bool
}

pub struct IoUringReadResult {
pub:
	bytes_read      []int
	used_io_uring   bool
	fallback_reason string
	dma_unsafe      bool
	unreaped        []bool
	q_ring          QuarantinedIoUring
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
			fd = open_shard_readonly(req.path)
			if fd < 0 {
				continue
			}
			opened_tmp = true
		}
		out[i] = pread_all(fd, req.dst, req.length, req.offset)
		if opened_tmp {
			sys.close(fd)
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
	mu                 &sync.Mutex = sync.new_mutex()
	q_mu               &sync.Mutex = sync.new_mutex()
	fd                 int         = -1
	sq_ptr             voidptr
	cq_ptr             voidptr
	sqes_ptr           voidptr
	sq_map_sz          u64
	cq_ring_sz         u64
	sqes_sz            u64
	single_mmap        bool
	params             IoUringParams
	flags_used         u32
	single_issuer      bool
	quarantined        bool
	reserved_q         int
	quarantined_abufs  []voidptr
	quarantined_slices [][]u8
	quarantined_rings  []QuarantinedIoUring
}

fn (mut r PersistentIoUring) close_locked() {
	if r.quarantined {
		eprintln('[disk_tier_uring] WARN: ring quarantined with un-reaped async I/O; keeping ring fd=${r.fd} mapped to prevent DMA UAF')
		return
	}
	if r.sqes_ptr != unsafe { nil } {
		sys.munmap(r.sqes_ptr, r.sqes_sz)
		r.sqes_ptr = unsafe { nil }
	}
	if !r.single_mmap && r.cq_ptr != unsafe { nil } {
		sys.munmap(r.cq_ptr, r.cq_ring_sz)
	}
	r.cq_ptr = unsafe { nil }
	if r.sq_ptr != unsafe { nil } {
		sys.munmap(r.sq_ptr, r.sq_map_sz)
		r.sq_ptr = unsafe { nil }
	}
	if r.fd >= 0 {
		sys.close(r.fd)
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
	r.q_mu.@lock()
	is_q := r.quarantined
	r.q_mu.unlock()
	if is_q {
		return 'io_uring_quarantined'
	}
	if r.fd >= 0 {
		return ''
	}
	ring_fd, params, setup_err := uring_setup_with_fallback(entries, allow_opt_flags,
		r.single_issuer, fn (ent u32, p &IoUringParams) (int, int) {
			fd := int(sys.uring_syscall(uring_nr_setup, u64(ent), u64(voidptr(p)), 0, 0, 0, 0))
			if fd < 0 {
				return -1, sys.last_errno()
			}
			return fd, 0
		})
	if ring_fd < 0 {
		return 'io_uring_setup_errno_${setup_err}'
	}
	sq_ring_sz := u64(params.sq_off.array) + u64(params.sq_entries) * u64(4)
	cq_ring_sz := u64(params.cq_off.cqes) + u64(params.cq_entries) * u64(sizeof(IoUringCqe))
	single_mmap := (params.features & uring_feat_single_mmap) != 0
	sq_map_sz := if single_mmap && cq_ring_sz > sq_ring_sz { cq_ring_sz } else { sq_ring_sz }
	mut sq_ptr := sys.mmap(unsafe { nil }, sq_map_sz, sys.prot_read | sys.prot_write, sys.map_shared | sys.map_populate, ring_fd, uring_off_sq_ring)
	if sq_ptr == sys.map_failed || sq_ptr == unsafe { nil } {
		sys.close(ring_fd)
		return 'mmap_sq_ring_failed'
	}
	mut cq_ptr := sq_ptr
	if !single_mmap {
		cq_ptr = sys.mmap(unsafe { nil }, cq_ring_sz, sys.prot_read | sys.prot_write, sys.map_shared | sys.map_populate, ring_fd, uring_off_cq_ring)
		if cq_ptr == sys.map_failed || cq_ptr == unsafe { nil } {
			sys.munmap(sq_ptr, sq_map_sz)
			sys.close(ring_fd)
			return 'mmap_cq_ring_failed'
		}
	}
	sqes_sz := u64(params.sq_entries) * u64(sizeof(IoUringSqe))
	sqes_ptr := sys.mmap(unsafe { nil }, sqes_sz, sys.prot_read | sys.prot_write, sys.map_shared | sys.map_populate, ring_fd, uring_off_sqes)
	if sqes_ptr == sys.map_failed || sqes_ptr == unsafe { nil } {
		if !single_mmap { sys.munmap(cq_ptr, cq_ring_sz) }
		sys.munmap(sq_ptr, sq_map_sz)
		sys.close(ring_fd)
		return 'mmap_sqes_failed'
	}
	r.fd, r.sq_ptr, r.cq_ptr, r.sqes_ptr = ring_fd, sq_ptr, cq_ptr, sqes_ptr
	r.sq_map_sz, r.cq_ring_sz, r.sqes_sz = sq_map_sz, cq_ring_sz, sqes_sz
	r.single_mmap, r.params, r.flags_used = single_mmap, params, params.flags
	return ''
}

fn reap_ready_cqes(reqs []IoUringReadReq, fds []int, cq_head_ptr &u32, cq_tail_ptr &u32, cq_mask u32, cqes &IoUringCqe, mut out []int, mut unreaped []bool) int {
	mut reaped := 0
	mut head := unsafe { sys.atomic_load_acquire_u32(cq_head_ptr) }
	cq_tail := unsafe { sys.atomic_load_acquire_u32(cq_tail_ptr) }
	for head != cq_tail {
		cqe := unsafe { cqes[head & cq_mask] }
		req_idx := int(cqe.user_data)
		if req_idx >= 0 && req_idx < reqs.len {
			unreaped[req_idx] = false
			if cqe.res > 0 {
				got := int(cqe.res)
				if got < reqs[req_idx].length && fds[req_idx] >= 0 {
					rem := pread_all(fds[req_idx], unsafe { voidptr(u64(reqs[req_idx].dst) + u64(got)) }, reqs[req_idx].length - got, reqs[req_idx].offset + u64(got))
					out[req_idx] = got + rem
				} else {
					out[req_idx] = got
				}
			} else {
				out[req_idx] = 0
			}
		}
		head++
		reaped++
	}
	if reaped > 0 {
		unsafe { sys.atomic_store_release_u32(cq_head_ptr, head) }
	}
	return reaped
}

// read_batch_locked executes io_uring submission/reap while caller holds r.mu.
// Returns non-empty fallback reason when caller should invoke fallback_pread_batch after unlocking r.mu.
fn (mut r PersistentIoUring) read_batch_locked(reqs []IoUringReadReq, entries u32) (IoUringReadResult, string) {
	if reqs.len == 0 { return IoUringReadResult{ bytes_read: []int{}, used_io_uring: false }, '' }
	$if !linux {
		return IoUringReadResult{}, 'non_linux'
	}
	mut retry_allow_opt := true
	for attempt := 0; attempt < 2; attempt++ {
		err := r.ensure_open_locked(entries, retry_allow_opt)
		if err.len > 0 {
			return IoUringReadResult{}, err
		}
		mut fds := []int{len: reqs.len, init: -1}
		mut opened_tmp := []bool{len: reqs.len, init: false}
		mut unreaped := []bool{len: reqs.len, init: false}
		sq_head_ptr := unsafe { &u32(u64(r.sq_ptr) + u64(r.params.sq_off.head)) }
		sq_tail_ptr := unsafe { &u32(u64(r.sq_ptr) + u64(r.params.sq_off.tail)) }
		sq_mask := unsafe { *(&u32(u64(r.sq_ptr) + u64(r.params.sq_off.ring_mask))) }
		sq_array := unsafe { &u32(u64(r.sq_ptr) + u64(r.params.sq_off.array)) }
		sqes := unsafe { &IoUringSqe(r.sqes_ptr) }
		cq_head_ptr := unsafe { &u32(u64(r.cq_ptr) + u64(r.params.cq_off.head)) }
		cq_tail_ptr := unsafe { &u32(u64(r.cq_ptr) + u64(r.params.cq_off.tail)) }
		cq_mask := unsafe { *(&u32(u64(r.cq_ptr) + u64(r.params.cq_off.ring_mask))) }
		cqes := unsafe { &IoUringCqe(u64(r.cq_ptr) + u64(r.params.cq_off.cqes)) }
		mut out := []int{len: reqs.len, init: 0}
		mut max_batch := int(r.params.sq_entries)
		if max_batch > uring_max_quarantined_bufs {
			max_batch = uring_max_quarantined_bufs
		}
		mut cursor := 0
		mut retry_no_flags := false
		mut enter_err := ''
		mut dma_unsafe := false
		for cursor < reqs.len && !retry_no_flags && enter_err.len == 0 {
			mut batch_submitted := 0
			sq_head_start := unsafe { sys.atomic_load_acquire_u32(sq_head_ptr) }
			mut tail := unsafe { sys.atomic_load_acquire_u32(sq_tail_ptr) }
			for cursor < reqs.len && batch_submitted < max_batch {
				idx := cursor
				cursor++
				req := reqs[idx]
				if req.length <= 0 || req.dst == unsafe { nil } { continue }
				mut fd := req.fd
				if fd < 0 {
					fd = open_shard_readonly(req.path)
					if fd < 0 { continue }
					opened_tmp[idx] = true
				}
				fds[idx] = fd
				unreaped[idx] = true
				slot := tail & sq_mask
				unsafe {
					mut sqe := &sqes[slot]
					sys.c_memset(voidptr(sqe), 0, u64(sizeof(IoUringSqe)))
					sqe.opcode, sqe.fd, sqe.off = uring_op_read, i32(fd), req.offset
					sqe.addr, sqe.len, sqe.user_data = u64(req.dst), u32(req.length), u64(idx)
					sq_array[slot] = slot
				}
				tail++
				batch_submitted++
			}
			if batch_submitted == 0 { continue }
			unsafe { sys.atomic_store_release_u32(sq_tail_ptr, tail) }
			mut reaped := 0
			for reaped < batch_submitted {
				consumed_u := unsafe { sys.atomic_load_acquire_u32(sq_head_ptr) } - sq_head_start
				to_submit := if consumed_u < u32(batch_submitted) {
					u32(batch_submitted) - consumed_u
				} else {
					u32(0)
				}
				need := u32(batch_submitted - reaped)
				erc := sys.uring_syscall(uring_nr_enter, u64(r.fd), u64(to_submit), u64(need), u64(uring_enter_getevents), 0, 0)
				err_no := if erc < 0 { sys.last_errno() } else { 0 }
				reaped += reap_ready_cqes(reqs, fds, cq_head_ptr, cq_tail_ptr, cq_mask, cqes, mut out, mut unreaped)
				if erc < 0 {
					if err_no == sys.eintr { continue }
					// Kernel may already have accepted SQEs targeting req.dst; drain remaining CQEs before closing.
					mut consumed := int(unsafe { sys.atomic_load_acquire_u32(sq_head_ptr) } - sq_head_start)
					for drain_try := 0; drain_try < 64 && reaped < consumed; drain_try++ {
						rem_need := u32(consumed - reaped)
						drc := sys.uring_syscall(uring_nr_enter, u64(r.fd), 0, u64(rem_need), u64(uring_enter_getevents), 0, 0)
						d_err := if drc < 0 { sys.last_errno() } else { 0 }
						reaped += reap_ready_cqes(reqs, fds, cq_head_ptr, cq_tail_ptr, cq_mask, cqes, mut out, mut unreaped)
						consumed = int(unsafe { sys.atomic_load_acquire_u32(sq_head_ptr) } - sq_head_start)
						if drc < 0 && d_err != sys.eintr {
							break
						}
					}
					if reaped < consumed {
						r.q_mu.@lock()
						r.quarantined = true
						r.q_mu.unlock()
						dma_unsafe = true
						enter_err = 'io_uring_enter_errno_${err_no}_unreaped_${consumed - reaped}'
						eprintln('[disk_tier_uring] ERROR: quarantining ring fd=${r.fd} after ${enter_err}')
						break
					}
					if err_no == sys.eexist && r.flags_used != 0 && attempt == 0 && consumed == 0 {
						had_single := (r.flags_used & uring_setup_single_issuer) != 0
						r.close_locked()
						if had_single {
							// Drop SINGLE_ISSUER for multi-thread access while retaining COOP_TASKRUN.
							r.single_issuer = false
							retry_allow_opt = true
						} else {
							retry_allow_opt = false
						}
						retry_no_flags = true
						break
					}
					r.close_locked()
					enter_err = 'io_uring_enter_errno_${err_no}'
					break
				}
			}
		}
		for i := 0; i < fds.len; i++ { if opened_tmp[i] && fds[i] >= 0 { sys.close(fds[i]) } }
		if retry_no_flags { continue }
		if dma_unsafe {
			return IoUringReadResult{
				bytes_read:      out
				used_io_uring:   false
				fallback_reason: enter_err
				dma_unsafe:      true
				unreaped:        unreaped
			}, ''
		}
		if enter_err.len > 0 {
			return IoUringReadResult{}, enter_err
		}
		return IoUringReadResult{ bytes_read: out, used_io_uring: true }, ''
	}
	return IoUringReadResult{}, 'io_uring_retry_exhausted'
}

fn (mut r PersistentIoUring) read_batch(reqs []IoUringReadReq, entries u32) IoUringReadResult {
	if reqs.len == 0 { return IoUringReadResult{ bytes_read: []int{}, used_io_uring: false } }
	$if !linux {
		return fallback_pread_batch(reqs, 'non_linux')
	}
	r.mu.@lock()
	res, fb_reason := r.read_batch_locked(reqs, entries)
	r.mu.unlock()
	if fb_reason.len > 0 {
		return fallback_pread_batch(reqs, fb_reason)
	}
	return res
}

pub fn io_uring_read_batch(reqs []IoUringReadReq) IoUringReadResult {
	mut ring := PersistentIoUring{
		single_issuer: true
	}
	res := ring.read_batch(reqs, next_pow2_u32(reqs.len))
	if !ring.quarantined {
		ring.close()
		return res
	}
	eprintln('[disk_tier_uring] ERROR: standalone ring fd=${ring.fd} quarantined (${res.fallback_reason})')
	return IoUringReadResult{
		...res
		q_ring: QuarantinedIoUring{
			fd:          ring.fd
			sq_ptr:      ring.sq_ptr
			cq_ptr:      ring.cq_ptr
			sqes_ptr:    ring.sqes_ptr
			sq_map_sz:   ring.sq_map_sz
			cq_ring_sz:  ring.cq_ring_sz
			sqes_sz:     ring.sqes_sz
			single_mmap: ring.single_mmap
		}
	}
}

// read_pages_batch_uring reads a batch of persisted pages via direct io_uring
// (falling back to pread_all if unavailable), verifying CRC32C and SHA-256.
// Optional max_lens[i] > 0 caps per-slot allocation/read length against TOCTOU growth.
pub fn (mut dt DiskTier) read_pages_batch_uring(hashes []u64, max_lens []u64) ([][]u8, bool) {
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
			if max_lens.len > i && max_lens[i] > 0 && (loc.length <= 0 || u64(loc.length) > max_lens[i]) {
				out[i] = []u8{}
				dt.misses++
				continue
			}
			if loc.length <= 0 {
				dt.access_tick++
				dt.page_index[h] = PageLoc{
					...loc
					last_access: dt.access_tick
				}
				dt.lru_touch_locked(h)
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
		} else {
			dt.misses++
		}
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
	batch_peak := if reqs.len < uring_max_quarantined_bufs {
		reqs.len
	} else {
		uring_max_quarantined_bufs
	}
	dt.uring.q_mu.@lock()
	used_q := dt.uring.quarantined_abufs.len + dt.uring.quarantined_slices.len
	can_submit := !dt.uring.quarantined && dt.uring.quarantined_rings.len < uring_max_quarantined_rings && used_q + dt.uring.reserved_q + batch_peak <= uring_max_quarantined_bufs
	if can_submit {
		dt.uring.reserved_q += batch_peak
	}
	dt.uring.q_mu.unlock()
	res := if !can_submit {
		fallback_pread_batch(reqs, 'io_uring_quarantined')
	} else if dt.uring.mu.try_lock() {
		if dt.uring.fd < 0 && reqs.len > uring_max_quarantined_bufs {
			dt.uring.mu.unlock()
			// Uninitialized persistent ring with oversized batch: run single-shot ring and track any quarantine on dt.uring.
			shot_res := io_uring_read_batch(reqs)
			if shot_res.q_ring.fd >= 0 {
				dt.uring.q_mu.@lock()
				dt.uring.quarantined_rings << shot_res.q_ring
				dt.uring.q_mu.unlock()
			}
			shot_res
		} else {
			r_out, fb_reason := dt.uring.read_batch_locked(reqs, u32(uring_max_quarantined_bufs))
			dt.uring.mu.unlock()
			if fb_reason.len > 0 {
				fallback_pread_batch(reqs, fb_reason)
			} else {
				r_out
			}
		}
	} else {
		fallback_pread_batch(reqs, 'io_uring_busy')
	}
	mut hits_add := u64(0)
	mut misses_add := u64(0)
	mut ok_req_idx := []int{cap: req_orig_idx.len}
	for j, orig_i in req_orig_idx {
		loc := req_locs[j]
		if res.dma_unsafe && j < res.unreaped.len && res.unreaped[j] {
			dt.uring.q_mu.@lock()
			if req_abufs[j] != unsafe { nil } {
				dt.uring.quarantined_abufs << req_abufs[j]
			} else {
				dt.uring.quarantined_slices << out[orig_i]
			}
			dt.uring.q_mu.unlock()
			out[orig_i] = []u8{}
			misses_add++
			continue
		}
		mut got := if j < res.bytes_read.len { res.bytes_read[j] } else { 0 }
		if req_abufs[j] != unsafe { nil } {
			if got >= loc.length {
				unsafe { sys.c_memcpy(out[orig_i].data, req_abufs[j], u64(loc.length)) }
			}
			dt.release_aligned_buf(req_abufs[j], req_acaps[j])
		}
		if (dt.use_o_direct || res.dma_unsafe) && got < loc.length {
			bfd := open_shard_readonly(reqs[j].path)
			if bfd >= 0 {
				got = pread_all(bfd, out[orig_i].data, loc.length, loc.offset)
				sys.close(bfd)
			}
		}
		bad_crc := (loc.has_crc || loc.crc32 != 0) && crc32c(out[orig_i]) != loc.crc32
		bad_sha := verify_sha && loc.length > 0 && (!sha256_is_nonzero(loc.sha256_sum) || !sha256_equal(sha256_bytes32(out[orig_i]), loc.sha256_sum))
		if got < loc.length || bad_crc || bad_sha {
			out[orig_i] = []u8{}
			misses_add++
			continue
		}
		ok_req_idx << j
		hits_add++
	}
	if can_submit {
		dt.uring.q_mu.@lock()
		dt.uring.reserved_q -= batch_peak
		if dt.uring.reserved_q < 0 {
			dt.uring.reserved_q = 0
		}
		dt.uring.q_mu.unlock()
	}
	dt.mu.@lock()
	for j in ok_req_idx {
		h := hashes[req_orig_idx[j]]
		loc := req_locs[j]
		if cur_loc := dt.page_index[h] {
			if cur_loc.seg_id == loc.seg_id && cur_loc.offset == loc.offset && cur_loc.length == loc.length {
				dt.access_tick++
				dt.page_index[h] = PageLoc{
					...cur_loc
					last_access: dt.access_tick
				}
				dt.lru_touch_locked(h)
			}
		}
	}
	dt.hits += hits_add
	dt.misses += misses_add
	if res.used_io_uring {
		dt.io_uring_reads += u64(reqs.len)
	} else {
		dt.io_uring_fallbacks += u64(reqs.len)
	}
	dt.mu.unlock()
	return out, res.used_io_uring
}
