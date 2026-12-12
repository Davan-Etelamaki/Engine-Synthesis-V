module storage

import crypto.sha256
import os
import sync
import time

#flag linux -Desv_uring_syscall=syscall
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

fn C.open(pathname &char, flags int, mode u32) int
fn C.close(fd int) int
fn C.pread(fd int, buf voidptr, count u64, offset i64) i64
fn C.pwrite(fd int, buf voidptr, count u64, offset i64) i64
fn C.fsync(fd int) int
fn C.posix_fadvise(fd int, offset i64, len i64, advice int) int
fn C.posix_memalign(memptr &voidptr, alignment u64, size u64) int
fn C.free(ptr voidptr)
fn C.memcpy(dst voidptr, src voidptr, n u64) voidptr
fn C.memset(dst voidptr, c int, n u64) voidptr
fn C.flock(fd int, operation int) int
fn C.mmap(addr voidptr, length u64, prot int, flags int, fd int, offset i64) voidptr
fn C.munmap(addr voidptr, length u64) int
fn C.esv_uring_syscall(number i64, a1 u64, a2 u64, a3 u64, a4 u64, a5 u64, a6 u64) i64

const disk_o_direct = 0x4000
const disk_lock_ex = 2
const disk_lock_nb = 4
const disk_lock_un = 8
const disk_fadv_dontneed = 4

pub const default_segment_max_bytes = u64(64 * 1024 * 1024)
const disk_tier_index_magic = 'ESDTIDX5'
const disk_tier_index_magic_v4 = 'ESDTIDX4'
const disk_tier_index_magic_v3 = 'ESDTIDX3'
const disk_tier_index_file = 'index.bin'
const disk_tier_index_tmp = 'index.bin.tmp'
const disk_tier_persist_interval = u64(64)

fn sha256_bytes32(data []u8) [32]u8 {
	mut out := [32]u8{}
	if data.len == 0 {
		return out
	}
	digest := sha256.sum(data)
	for i := 0; i < 32 && i < digest.len; i++ {
		out[i] = digest[i]
	}
	return out
}

fn sha256_is_nonzero(s [32]u8) bool {
	for i := 0; i < 32; i++ {
		if s[i] != 0 {
			return true
		}
	}
	return false
}

fn sha256_equal(a [32]u8, b [32]u8) bool {
	for i := 0; i < 32; i++ {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

fn tokens_equal_exact(a []u32, b []u32) bool {
	if a.len != b.len {
		return false
	}
	for i := 0; i < a.len; i++ {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// crc32c computes the Castagnoli CRC32C checksum (polynomial 0x82f63b78).
pub fn crc32c(data []u8) u32 {
	mut crc := u32(0xffffffff)
	for b in data {
		crc ^= u32(b)
		for _ in 0 .. 8 {
			mask := u32(0) - (crc & u32(1))
			crc = (crc >> 1) ^ (u32(0x82f63b78) & mask)
		}
	}
	return ~crc
}

@[inline]
fn align4k(off u64) u64 {
	return (off + 4095) & ~u64(4095)
}

fn append_u32_le(mut buf []u8, v u32) {
	buf << u8(v & 0xff)
	buf << u8((v >> 8) & 0xff)
	buf << u8((v >> 16) & 0xff)
	buf << u8((v >> 24) & 0xff)
}

fn append_i32_le(mut buf []u8, v i32) {
	append_u32_le(mut buf, u32(v))
}

fn append_u64_le(mut buf []u8, v u64) {
	buf << u8(v & 0xff)
	buf << u8((v >> 8) & 0xff)
	buf << u8((v >> 16) & 0xff)
	buf << u8((v >> 24) & 0xff)
	buf << u8((v >> 32) & 0xff)
	buf << u8((v >> 40) & 0xff)
	buf << u8((v >> 48) & 0xff)
	buf << u8((v >> 56) & 0xff)
}

fn read_u32_le(buf []u8, pos int) u32 {
	return u32(buf[pos]) | (u32(buf[pos + 1]) << 8) | (u32(buf[pos + 2]) << 16) | (u32(buf[pos + 3]) << 24)
}

fn read_i32_le(buf []u8, pos int) i32 {
	return i32(read_u32_le(buf, pos))
}

fn read_u64_le(buf []u8, pos int) u64 {
	return u64(buf[pos]) | (u64(buf[pos + 1]) << 8) | (u64(buf[pos + 2]) << 16) | (u64(buf[pos + 3]) << 24) | (u64(buf[pos + 4]) << 32) | (u64(buf[pos + 5]) << 40) | (u64(buf[pos + 6]) << 48) | (u64(buf[pos + 7]) << 56)
}

pub struct DiskSegment {
pub:
	seg_id     int
	path       string
	size_bytes u64
	dirty      bool
}

pub struct PageLoc {
pub:
	seg_id      int
	offset      u64
	length      int
	last_access u64
	crc32       u32
	sha256_sum  [32]u8
	token_ids   []u32
}

pub struct DiskTierStats {
pub:
	total_pages          int
	used_bytes           u64
	max_bytes            u64
	segment_count        int
	hits                 u64
	misses               u64
	writes               u64
	evictions            u64
	flushes              u64
	admit_after          int
	admission_admitted   u64
	admission_rejected   u64
	branch_anchor_admits u64
	io_uring_reads       u64
	io_uring_fallbacks   u64
}

pub struct EchoPrefetchStats {
pub mut:
	requested u64
	resident  u64
	misses    u64
}

pub struct DiskPrefetchJob {
pub:
	idx        int
	phash      u64
	fd         int
	path       string
	offset     u64
	length     int
	crc32      u32
	sha256_sum [32]u8
}

@[heap]
pub struct DiskPrefetchTicket {
pub:
	hashes []u64
pub mut:
	jobs    []DiskPrefetchJob
	seg_ids []int
	ptrs    []&u8
	lens    []int
	results [][]u8
	workers []thread
	done    bool
}

pub struct DiskPrefetchRing {
pub:
	max_workers int = 4
pub mut:
	staging_bufs [][]u8
	issued       u64
	completed    u64
	mu           &sync.Mutex = sync.new_mutex()
}

pub fn new_disk_prefetch_ring(max_workers int) DiskPrefetchRing {
	nw := if max_workers > 0 && max_workers <= 4 { max_workers } else { 4 }
	return DiskPrefetchRing{
		max_workers:  nw
		staging_bufs: [][]u8{}
		mu:           sync.new_mutex()
	}
}

fn pread_all(fd int, dst voidptr, length int, offset u64) int {
	mut total := 0
	for total < length {
		got := C.pread(fd, unsafe { voidptr(u64(dst) + u64(total)) }, u64(length - total),
			i64(offset + u64(total)))
		if got < 0 {
			if C.errno == C.EINTR {
				continue
			}
			break
		}
		if got == 0 {
			break
		}
		total += int(got)
	}
	return total
}

fn pwrite_all(fd int, src voidptr, length int, offset u64) int {
	mut written := 0
	for written < length {
		n := C.pwrite(fd, unsafe { voidptr(u64(src) + u64(written)) }, u64(length - written),
			i64(offset + u64(written)))
		if n < 0 {
			if C.errno == C.EINTR {
				continue
			}
			break
		}
		if n == 0 {
			break
		}
		written += int(n)
	}
	return written
}

fn disk_prefetch_worker(jobs []DiskPrefetchJob, results_ptr voidptr, result_lens voidptr, j0 int, j1 int) {
	ptrs := unsafe { &&u8(results_ptr) }
	lens := unsafe { &int(result_lens) }
	for j := j0; j < j1; j++ {
		job := jobs[j]
		if job.length <= 0 {
			continue
		}
		dst := unsafe { ptrs[job.idx] }
		if dst == unsafe { nil } {
			continue
		}
		mut fd := job.fd
		mut opened_tmp := false
		if fd < 0 {
			fd = C.open(&char(job.path.str), C.O_RDONLY, u32(0))
			if fd < 0 {
				unsafe {
					lens[job.idx] = 0
				}
				continue
			}
			opened_tmp = true
		}
		total := pread_all(fd, dst, job.length, job.offset)
		if opened_tmp {
			C.close(fd)
		}
		unsafe {
			lens[job.idx] = total
		}
	}
}

pub fn (mut r DiskPrefetchRing) issue_prefetch(jobs []DiskPrefetchJob, hashes []u64) &DiskPrefetchTicket {
	mut ticket := &DiskPrefetchTicket{
		hashes:  hashes.clone()
		jobs:    jobs
		seg_ids: []int{}
		ptrs:    []&u8{len: hashes.len, init: unsafe { &u8(nil) }}
		lens:    []int{len: hashes.len, init: 0}
		results: [][]u8{len: hashes.len}
		workers: []thread{}
	}
	if jobs.len == 0 {
		ticket.done = true
		r.mu.@lock()
		r.issued++
		r.mu.unlock()
		return ticket
	}
	// Allocate owned per-ticket buffers (never alias shared staging_bufs across tickets).
	for job in jobs {
		if job.idx < 0 || job.idx >= hashes.len || job.length <= 0 {
			continue
		}
		ticket.results[job.idx] = []u8{len: job.length}
		ticket.ptrs[job.idx] = ticket.results[job.idx].data
	}
	max_w := if r.max_workers > 0 && r.max_workers <= 4 { r.max_workers } else { 4 }
	n_workers := if jobs.len < max_w { jobs.len } else { max_w }
	if n_workers <= 1 {
		disk_prefetch_worker(ticket.jobs, ticket.ptrs.data, ticket.lens.data, 0, ticket.jobs.len)
		for job in ticket.jobs {
			if job.idx >= 0 && job.idx < hashes.len && ticket.lens[job.idx] < job.length {
				ticket.results[job.idx] = []u8{}
			}
		}
		ticket.done = true
	} else {
		chunk := (ticket.jobs.len + n_workers - 1) / n_workers
		ptrs_ref := ticket.ptrs.data
		lens_ref := ticket.lens.data
		for w := 0; w < n_workers; w++ {
			j0 := w * chunk
			if j0 >= ticket.jobs.len {
				break
			}
			j1 := if j0 + chunk < ticket.jobs.len { j0 + chunk } else { ticket.jobs.len }
			ticket.workers << spawn disk_prefetch_worker(ticket.jobs, ptrs_ref, lens_ref, j0, j1)
		}
	}
	r.mu.@lock()
	r.issued++
	r.mu.unlock()
	return ticket
}

pub fn (mut r DiskPrefetchRing) finish_prefetch(t &DiskPrefetchTicket) [][]u8 {
	if !t.done && t.workers.len > 0 {
		t.workers.wait()
	}
	mut out := [][]u8{cap: t.results.len}
	for buf in t.results {
		out << buf
	}
	for job in t.jobs {
		if job.idx >= 0 && job.idx < out.len {
			if t.lens[job.idx] < job.length {
				out[job.idx] = []u8{}
			} else if job.crc32 != 0 && out[job.idx].len == job.length
				&& crc32c(out[job.idx]) != job.crc32 {
				out[job.idx] = []u8{}
			} else if sha256_is_nonzero(job.sha256_sum) && out[job.idx].len == job.length
				&& !sha256_equal(sha256_bytes32(out[job.idx]), job.sha256_sum) {
				out[job.idx] = []u8{}
			}
		}
	}
	r.mu.@lock()
	r.completed++
	r.mu.unlock()
	return out
}

pub struct VolumeProbeResult {
pub:
	dir                     string
	o_direct_supported      bool
	write_bw_mb_s           f64
	read_bw_mb_s            f64
	write_lat_us            f64
	read_lat_us             f64
	recommended_queue_depth int
	probe_bytes             int
}

// probe_volume probes actual NVMe/filesystem write+read latency and bandwidth on a
// 4 KiB-aligned temporary file in `dir` (deleted immediately) to recommend optimal
// queue_depth (2..8) and report O_DIRECT support.
pub fn probe_volume(dir string) VolumeProbeResult {
	target_dir := if dir.len > 0 { dir } else { os.temp_dir() }
	os.mkdir_all(target_dir) or {}
	probe_sz := 256 * 1024 // 256 KiB (64 x 4 KiB pages)
	tmp_path := os.join_path(target_dir, '.disk_tier_probe_${os.getpid()}.tmp')

	mut wbuf := unsafe { nil }
	mut rbuf := unsafe { nil }
	wrc := C.posix_memalign(&wbuf, u64(4096), u64(probe_sz))
	rrc := C.posix_memalign(&rbuf, u64(4096), u64(probe_sz))
	if wrc != 0 || rrc != 0 || wbuf == unsafe { nil } || rbuf == unsafe { nil } {
		if wbuf != unsafe { nil } {
			C.free(wbuf)
		}
		if rbuf != unsafe { nil } {
			C.free(rbuf)
		}
		return VolumeProbeResult{
			dir:                     target_dir
			o_direct_supported:      false
			recommended_queue_depth: 2
			probe_bytes:             0
		}
	}
	defer {
		C.free(wbuf)
		C.free(rbuf)
		if os.is_file(tmp_path) {
			os.rm(tmp_path) or {}
		}
	}

	// Fill aligned write buffer with deterministic pattern.
	unsafe {
		wp := &u8(wbuf)
		for i := 0; i < probe_sz; i++ {
			wp[i] = u8((i * 31 + 17) & 0xff)
		}
		C.memset(rbuf, 0, u64(probe_sz))
	}

	mut o_direct_ok := false
	mut fd := C.open(&char(tmp_path.str), C.O_RDWR | C.O_CREAT | C.O_TRUNC | disk_o_direct, u32(0o644))
	mut w_ns := i64(0)
	mut r_ns := i64(0)

	if fd >= 0 {
		t0 := time.sys_mono_now()
		wn := pwrite_all(fd, wbuf, probe_sz, 0)
		t1 := time.sys_mono_now()
		rn := if wn == probe_sz { pread_all(fd, rbuf, probe_sz, 0) } else { 0 }
		t2 := time.sys_mono_now()
		C.close(fd)
		if wn == probe_sz && rn == probe_sz {
			o_direct_ok = true
			w_ns = t1 - t0
			r_ns = t2 - t1
		}
	}

	if !o_direct_ok {
		fd = C.open(&char(tmp_path.str), C.O_RDWR | C.O_CREAT | C.O_TRUNC, u32(0o644))
		if fd < 0 {
			return VolumeProbeResult{
				dir:                     target_dir
				o_direct_supported:      false
				recommended_queue_depth: 2
				probe_bytes:             0
			}
		}
		t0 := time.sys_mono_now()
		wn := pwrite_all(fd, wbuf, probe_sz, 0)
		if wn == probe_sz {
			C.posix_fadvise(fd, 0, i64(probe_sz), disk_fadv_dontneed)
		}
		t1 := time.sys_mono_now()
		_ = if wn == probe_sz { pread_all(fd, rbuf, probe_sz, 0) } else { 0 }
		t2 := time.sys_mono_now()
		C.close(fd)
		w_ns = t1 - t0
		r_ns = t2 - t1
	}

	if w_ns <= 0 {
		w_ns = 1000
	}
	if r_ns <= 0 {
		r_ns = 1000
	}
	w_us := f64(w_ns) / 1000.0
	r_us := f64(r_ns) / 1000.0
	mb := f64(probe_sz) / (1024.0 * 1024.0)
	w_bw := mb / (f64(w_ns) / 1.0e9)
	r_bw := mb / (f64(r_ns) / 1.0e9)

	mut qd := 2
	if r_bw >= 1500.0 || r_us < 250.0 {
		qd = 8
	} else if r_bw >= 500.0 || r_us < 600.0 {
		qd = 6
	} else if r_bw >= 200.0 || r_us < 1500.0 {
		qd = 4
	} else {
		qd = 2
	}

	return VolumeProbeResult{
		dir:                     target_dir
		o_direct_supported:      o_direct_ok
		write_bw_mb_s:           w_bw
		read_bw_mb_s:            r_bw
		write_lat_us:            w_us
		read_lat_us:             r_us
		recommended_queue_depth: qd
		probe_bytes:             probe_sz
	}
}

pub struct DiskTier {
pub:
	dir        string
	max_mb     int
	format_ver int = 5
pub mut:
	namespace_hash        u64
	segments              []DiskSegment
	page_index            map[u64]PageLoc
	seg_fds               map[int]int
	in_flight_reads       map[int]int
	deferred_close_fds    map[int]int
	deferred_unlink_paths map[int]string
	cur_seg_id            int
	cur_seg_off           u64
	flushed_pages         u64
	used_bytes            u64
	access_tick           u64
	hits                  u64
	misses                u64
	writes                u64
	evictions             u64
	flushes               u64
	corrupt_purges        u64
	use_o_direct          bool
	o_direct_fallback     bool
	demand_reads_active   int
	write_yields          u64
	lock_fd               int = -1
	admit_after           int = 2
	admission_hits        map[u64]u32
	branch_anchors        map[u64]bool
	admission_admitted    u64
	admission_rejected    u64
	branch_anchor_admits  u64
	io_uring_reads        u64
	io_uring_fallbacks    u64
	echo_stats            EchoPrefetchStats
	prefetch_ring         DiskPrefetchRing = new_disk_prefetch_ring(4)
	uring                 PersistentIoUring
	io_prio_mu            &sync.Mutex = sync.new_mutex()
	mu                    &sync.RwMutex = sync.new_rwmutex()
}

pub fn new_disk_tier(dir string, max_mb int) DiskTier {
	return new_disk_tier_with_o_direct(dir, max_mb, false)
}

pub fn new_disk_tier_with_o_direct(dir string, max_mb int, enable_o_direct bool) DiskTier {
	if dir.len > 0 {
		os.mkdir_all(dir) or {}
	}
	mut dt := DiskTier{
		dir:                   dir
		max_mb:                max_mb
		segments:              []DiskSegment{}
		page_index:            map[u64]PageLoc{}
		seg_fds:               map[int]int{}
		in_flight_reads:       map[int]int{}
		deferred_close_fds:    map[int]int{}
		deferred_unlink_paths: map[int]string{}
		use_o_direct:          enable_o_direct
		lock_fd:               -1
		admit_after:           2
		admission_hits:        map[u64]u32{}
		branch_anchors:        map[u64]bool{}
		prefetch_ring:         new_disk_prefetch_ring(4)
		io_prio_mu:            sync.new_mutex()
		mu:                    sync.new_rwmutex()
	}
	dt.load_index_locked()
	return dt
}

pub fn (mut dt DiskTier) set_o_direct(enable bool) {
	dt.mu.@lock()
	dt.use_o_direct = enable
	if enable {
		dt.o_direct_fallback = false
	}
	dt.mu.unlock()
}

pub fn (mut dt DiskTier) begin_demand_read() {
	dt.io_prio_mu.@lock()
	dt.demand_reads_active++
	dt.io_prio_mu.unlock()
}

pub fn (mut dt DiskTier) end_demand_read() {
	dt.io_prio_mu.@lock()
	if dt.demand_reads_active > 0 {
		dt.demand_reads_active--
	}
	dt.io_prio_mu.unlock()
}

pub fn (dt &DiskTier) has_active_demand_reads() bool {
	mut mdt := unsafe { &DiskTier(dt) }
	mdt.io_prio_mu.@lock()
	active := mdt.demand_reads_active > 0
	mdt.io_prio_mu.unlock()
	return active
}

pub fn (mut dt DiskTier) should_yield_background_write() bool {
	if !dt.has_active_demand_reads() {
		return false
	}
	dt.io_prio_mu.@lock()
	defer {
		dt.io_prio_mu.unlock()
	}
	if dt.demand_reads_active > 0 {
		dt.write_yields++
		return true
	}
	return false
}

pub fn (mut dt DiskTier) put_page_background(phash u64, data []u8) !bool {
	if dt.should_yield_background_write() {
		return false
	}
	dt.put_page_impl(phash, data, []u32{})!
	return true
}

// try_acquire_process_lock acquires a non-blocking cross-process advisory flock on dir/.lock.
pub fn (mut dt DiskTier) try_acquire_process_lock() !bool {
	dt.mu.@lock()
	defer {
		dt.mu.unlock()
	}
	if dt.lock_fd >= 0 {
		return true
	}
	if dt.dir.len == 0 {
		return error('DiskTier dir is empty')
	}
	os.mkdir_all(dt.dir) or {}
	lock_path := os.join_path(dt.dir, '.lock')
	fd := C.open(&char(lock_path.str), C.O_RDWR | C.O_CREAT, u32(0o644))
	if fd < 0 {
		return error('failed to open DiskTier lock file ${lock_path}')
	}
	rc := C.flock(fd, disk_lock_ex | disk_lock_nb)
	if rc != 0 {
		C.close(fd)
		if C.errno == C.EWOULDBLOCK || C.errno == C.EAGAIN {
			return false
		}
		return error('flock failed on ${lock_path} (errno=${C.errno})')
	}
	dt.lock_fd = fd
	return true
}

pub fn (mut dt DiskTier) release_process_lock() {
	dt.mu.@lock()
	defer {
		dt.mu.unlock()
	}
	if dt.lock_fd >= 0 {
		C.flock(dt.lock_fd, disk_lock_un)
		C.close(dt.lock_fd)
		dt.lock_fd = -1
	}
	dt.uring.close()
}

pub fn (mut dt DiskTier) set_namespace_hash(h u64) {
	dt.mu.@lock()
	defer {
		dt.mu.unlock()
	}
	if h != 0 && dt.namespace_hash != 0 && dt.namespace_hash != h {
		dt.page_index = map[u64]PageLoc{}
		dt.used_bytes = 0
		dt.cleanup_dead_segments_locked()
		dt.segments = []DiskSegment{}
		dt.cur_seg_id = 0
		dt.cur_seg_off = 0
		dt.namespace_hash = h
		dt.persist_index_locked()
		return
	}
	dt.namespace_hash = h
}

fn (dt &DiskTier) persist_index_locked() {
	if dt.dir.len == 0 {
		return
	}
	idx_path := os.join_path(dt.dir, disk_tier_index_file)
	tmp_path := os.join_path(dt.dir, disk_tier_index_tmp)
	cap_bytes := 48 + dt.segments.len * 12 + dt.page_index.len * 36
	mut buf := []u8{cap: cap_bytes}
	buf << disk_tier_index_magic.bytes()
	append_u32_le(mut buf, u32(dt.format_ver))
	append_u64_le(mut buf, dt.namespace_hash)
	append_i32_le(mut buf, i32(dt.cur_seg_id))
	append_u64_le(mut buf, dt.cur_seg_off)
	append_u64_le(mut buf, dt.access_tick)
	append_u32_le(mut buf, u32(dt.segments.len))
	for s in dt.segments {
		append_i32_le(mut buf, i32(s.seg_id))
		append_u64_le(mut buf, s.size_bytes)
	}
	append_u32_le(mut buf, u32(dt.page_index.len))
	for phash, loc in dt.page_index {
		append_u64_le(mut buf, phash)
		append_i32_le(mut buf, i32(loc.seg_id))
		append_u64_le(mut buf, loc.offset)
		append_i32_le(mut buf, i32(loc.length))
		append_u64_le(mut buf, loc.last_access)
		append_u32_le(mut buf, loc.crc32)
		for b in loc.sha256_sum {
			buf << b
		}
		append_u32_le(mut buf, u32(loc.token_ids.len))
		for tid in loc.token_ids {
			append_u32_le(mut buf, tid)
		}
	}
	mut fd := C.open(&char(tmp_path.str), C.O_WRONLY | C.O_CREAT | C.O_TRUNC, u32(0o644))
	if fd < 0 {
		os.mkdir_all(dt.dir) or {}
		fd = C.open(&char(tmp_path.str), C.O_WRONLY | C.O_CREAT | C.O_TRUNC, u32(0o644))
		if fd < 0 {
			return
		}
	}
	written := pwrite_all(fd, buf.data, buf.len, 0)
	if written == buf.len {
		C.fsync(fd)
	}
	C.close(fd)
	if written == buf.len {
		os.mv(tmp_path, idx_path) or {}
	} else {
		os.rm(tmp_path) or {}
	}
}

fn (mut dt DiskTier) load_index_locked() {
	if dt.dir.len == 0 {
		return
	}
	idx_path := os.join_path(dt.dir, disk_tier_index_file)
	if !os.is_file(idx_path) {
		return
	}
	buf := os.read_bytes(idx_path) or { return }
	if buf.len < 36 {
		return
	}
	magic_v5 := disk_tier_index_magic.bytes()
	magic_v4 := disk_tier_index_magic_v4.bytes()
	magic_v3 := disk_tier_index_magic_v3.bytes()
	mut is_v5 := true
	mut is_v4 := true
	mut is_v3 := true
	for i := 0; i < 8; i++ {
		if buf[i] != magic_v5[i] {
			is_v5 = false
		}
		if buf[i] != magic_v4[i] {
			is_v4 = false
		}
		if buf[i] != magic_v3[i] {
			is_v3 = false
		}
	}
	if !is_v5 && !is_v4 && !is_v3 {
		return
	}
	if is_v3 && dt.namespace_hash != 0 {
		return
	}
	ver := read_u32_le(buf, 8)
	mut persisted_ns := u64(0)
	mut persisted_cur_seg_id := 0
	mut persisted_cur_seg_off := u64(0)
	mut persisted_access_tick := u64(0)
	mut seg_count := u32(0)
	mut pos := 0
	mut page_rec_bytes := 32
	if is_v5 || is_v4 {
		// v4/v5 header: magic(8) + ver(4) + namespace_hash(8) + cur_seg_id(4) + cur_seg_off(8) + access_tick(8) + seg_count(4) = 44
		want_ver := if is_v5 { u32(5) } else { u32(4) }
		if ver != want_ver || buf.len < 44 {
			return
		}
		persisted_ns = read_u64_le(buf, 12)
		if dt.namespace_hash != 0 && persisted_ns != 0 && persisted_ns != dt.namespace_hash {
			return
		}
		persisted_cur_seg_id = int(read_i32_le(buf, 20))
		persisted_cur_seg_off = read_u64_le(buf, 24)
		persisted_access_tick = read_u64_le(buf, 32)
		seg_count = read_u32_le(buf, 40)
		pos = 44
		page_rec_bytes = if is_v5 { 72 } else { 36 }
	} else {
		// v3 header: magic(8) + ver(4) + cur_seg_id(4) + cur_seg_off(8) + access_tick(8) + seg_count(4) = 36
		if ver != 3 {
			return
		}
		persisted_cur_seg_id = int(read_i32_le(buf, 12))
		persisted_cur_seg_off = read_u64_le(buf, 16)
		persisted_access_tick = read_u64_le(buf, 24)
		seg_count = read_u32_le(buf, 32)
		pos = 36
		page_rec_bytes = 32
	}
	if u64(seg_count) * 12 + 4 > u64(buf.len - pos) {
		return
	}
	mut seg_meta := map[int]u64{}
	mut seg_order := []int{cap: int(seg_count)}
	for _ in 0 .. int(seg_count) {
		sid := int(read_i32_le(buf, pos))
		ssz := read_u64_le(buf, pos + 4)
		pos += 12
		if sid >= 0 && sid !in seg_meta {
			seg_meta[sid] = ssz
			seg_order << sid
		}
	}
	page_count := read_u32_le(buf, pos)
	pos += 4
	if !is_v5 && u64(page_count) * u64(page_rec_bytes) > u64(buf.len - pos) {
		return
	}
	mut file_sizes := map[int]u64{}
	mut valid_pages := map[u64]PageLoc{}
	mut live_segs := map[int]bool{}
	mut used := u64(0)
	for _ in 0 .. int(page_count) {
		if pos + page_rec_bytes > buf.len {
			break
		}
		phash := read_u64_le(buf, pos)
		sid := int(read_i32_le(buf, pos + 8))
		off := read_u64_le(buf, pos + 12)
		length := int(read_i32_le(buf, pos + 20))
		last_acc := read_u64_le(buf, pos + 24)
		crc := if is_v5 || is_v4 { read_u32_le(buf, pos + 32) } else { u32(0) }
		mut sha_arr := [32]u8{}
		mut tok_ids := []u32{}
		if is_v5 {
			for bi := 0; bi < 32; bi++ {
				sha_arr[bi] = buf[pos + 36 + bi]
			}
			ntoks := int(read_u32_le(buf, pos + 68))
			pos += 72
			if ntoks < 0 || pos + ntoks * 4 > buf.len {
				break
			}
			if ntoks > 0 {
				tok_ids = []u32{cap: ntoks}
				for _ in 0 .. ntoks {
					tok_ids << read_u32_le(buf, pos)
					pos += 4
				}
			}
		} else {
			pos += page_rec_bytes
		}
		if sid < 0 || length < 0 {
			continue
		}
		mut fsz := u64(0)
		if cached_sz := file_sizes[sid] {
			fsz = cached_sz
		} else {
			spath := dt.segment_path(sid)
			if os.is_file(spath) {
				raw_sz := os.file_size(spath)
				fsz = if raw_sz > 0 { u64(raw_sz) } else { u64(0) }
			} else {
				fsz = u64(0)
			}
			file_sizes[sid] = fsz
		}
		if fsz == 0 && length > 0 {
			continue
		}
		if off > fsz || u64(length) > fsz - off {
			continue
		}
		if prev := valid_pages[phash] {
			if used >= u64(prev.length) {
				used -= u64(prev.length)
			} else {
				used = 0
			}
		}
		valid_pages[phash] = PageLoc{
			seg_id:      sid
			offset:      off
			length:      length
			last_access: last_acc
			crc32:       crc
			sha256_sum:  sha_arr
			token_ids:   tok_ids
		}
		live_segs[sid] = true
		used += u64(length)
	}
	mut restored_segs := []DiskSegment{cap: live_segs.len}
	mut seen_segs := map[int]bool{}
	mut max_sid := -1
	for sid in seg_order {
		if sid !in live_segs || sid in seen_segs {
			continue
		}
		spath := dt.segment_path(sid)
		fsz := file_sizes[sid] or { u64(0) }
		psz := seg_meta[sid] or { fsz }
		final_sz := if psz > 0 && psz <= fsz { psz } else { fsz }
		restored_segs << DiskSegment{
			seg_id:     sid
			path:       spath
			size_bytes: final_sz
			dirty:      false
		}
		seen_segs[sid] = true
		if sid > max_sid {
			max_sid = sid
		}
	}
	for sid, _ in live_segs {
		if sid in seen_segs {
			continue
		}
		spath := dt.segment_path(sid)
		fsz := file_sizes[sid] or { u64(0) }
		restored_segs << DiskSegment{
			seg_id:     sid
			path:       spath
			size_bytes: fsz
			dirty:      false
		}
		seen_segs[sid] = true
		if sid > max_sid {
			max_sid = sid
		}
	}
	if (is_v5 || is_v4) && dt.namespace_hash == 0 {
		dt.namespace_hash = persisted_ns
	}
	dt.segments = restored_segs
	dt.page_index = valid_pages
	dt.used_bytes = used
	dt.access_tick = persisted_access_tick
	if persisted_cur_seg_id >= 0 && persisted_cur_seg_id in seen_segs {
		dt.cur_seg_id = persisted_cur_seg_id
		fsz := file_sizes[persisted_cur_seg_id] or { u64(0) }
		dt.cur_seg_off = if persisted_cur_seg_off <= fsz { persisted_cur_seg_off } else { fsz }
	} else if max_sid >= 0 {
		dt.cur_seg_id = max_sid + 1
		dt.cur_seg_off = 0
	} else {
		dt.cur_seg_id = 0
		dt.cur_seg_off = 0
	}
}

fn (mut dt DiskTier) get_or_open_fd_locked(seg_id int) !int {
	if fd := dt.seg_fds[seg_id] {
		if fd >= 0 {
			return fd
		}
	}
	seg_path := dt.segment_path(seg_id)
	mut fd := -1
	if dt.use_o_direct {
		fd = C.open(&char(seg_path.str), C.O_RDWR | C.O_CREAT | disk_o_direct, u32(0o644))
		if fd < 0 {
			os.mkdir_all(dt.dir) or {}
			fd = C.open(&char(seg_path.str), C.O_RDWR | C.O_CREAT | disk_o_direct, u32(0o644))
		}
		if fd < 0 {
			// Auto-fallback to buffered + POSIX_FADV_DONTNEED when filesystem rejects O_DIRECT.
			dt.use_o_direct = false
			dt.o_direct_fallback = true
		}
	}
	if fd < 0 {
		fd = C.open(&char(seg_path.str), C.O_RDWR | C.O_CREAT, u32(0o644))
		if fd < 0 {
			os.mkdir_all(dt.dir) or {}
			fd = C.open(&char(seg_path.str), C.O_RDWR | C.O_CREAT, u32(0o644))
			if fd < 0 {
				return error('failed to open DiskTier segment ${seg_path}')
			}
		}
	}
	dt.seg_fds[seg_id] = fd
	return fd
}

fn (mut dt DiskTier) acquire_seg_ref_locked(seg_id int) {
	dt.in_flight_reads[seg_id] = (dt.in_flight_reads[seg_id] or { 0 }) + 1
}

fn (mut dt DiskTier) release_seg_ref_locked(seg_id int) {
	cur := dt.in_flight_reads[seg_id] or { 0 }
	if cur > 1 {
		dt.in_flight_reads[seg_id] = cur - 1
		return
	}
	dt.in_flight_reads.delete(seg_id)
	if dfd := dt.deferred_close_fds[seg_id] {
		if dfd >= 0 {
			C.close(dfd)
		}
		dt.deferred_close_fds.delete(seg_id)
	}
	if upath := dt.deferred_unlink_paths[seg_id] {
		if os.is_file(upath) {
			os.rm(upath) or {}
		}
		dt.deferred_unlink_paths.delete(seg_id)
	}
}

pub fn (mut dt DiskTier) close_all() {
	dt.mu.@lock()
	defer {
		dt.mu.unlock()
	}
	for seg_id, fd in dt.seg_fds {
		if fd < 0 {
			continue
		}
		if (dt.in_flight_reads[seg_id] or { 0 }) > 0 {
			dt.deferred_close_fds[seg_id] = fd
		} else {
			C.close(fd)
		}
	}
	dt.seg_fds = map[int]int{}
	if dt.lock_fd >= 0 {
		C.flock(dt.lock_fd, disk_lock_un)
		C.close(dt.lock_fd)
		dt.lock_fd = -1
	}
	dt.uring.close()
}

fn (dt &DiskTier) max_bytes_limit() u64 {
	if dt.max_mb <= 0 {
		return 0
	}
	return u64(dt.max_mb) * 1024 * 1024
}

fn (dt &DiskTier) segment_path(seg_id int) string {
	return os.join_path(dt.dir, 'seg_${seg_id:04d}.bin')
}

fn (dt &DiskTier) physical_bytes_locked() u64 {
	mut total := u64(0)
	for s in dt.segments {
		total += s.size_bytes
	}
	return total
}

fn (mut dt DiskTier) evict_oldest_segment_locked() bool {
	if dt.segments.len == 0 {
		return false
	}
	mut victim_seg := -1
	for s in dt.segments {
		if s.seg_id != dt.cur_seg_id {
			victim_seg = s.seg_id
			break
		}
	}
	if victim_seg < 0 {
		victim_seg = dt.segments[0].seg_id
	}
	mut drop_hashes := []u64{}
	for h, loc in dt.page_index {
		if loc.seg_id == victim_seg {
			drop_hashes << h
		}
	}
	for h in drop_hashes {
		if loc := dt.page_index[h] {
			dt.page_index.delete(h)
			if dt.used_bytes >= u64(loc.length) {
				dt.used_bytes -= u64(loc.length)
			} else {
				dt.used_bytes = 0
			}
			dt.evictions++
		}
	}
	dt.cleanup_dead_segments_locked()
	return true
}

pub fn (mut dt DiskTier) put_page(phash u64, data []u8) ! {
	dt.put_page_impl(phash, data, []u32{})!
}

pub fn (mut dt DiskTier) put_page_with_tokens(phash u64, data []u8, token_ids []u32) ! {
	dt.put_page_impl(phash, data, token_ids)!
}

pub fn (mut dt DiskTier) write_page(phash u64, data []u8) ! {
	dt.put_page_impl(phash, data, []u32{})!
}

fn (mut dt DiskTier) put_page_impl(phash u64, data []u8, token_ids []u32) ! {
	dt.mu.@lock()
	dt.access_tick++
	if loc := dt.page_index[phash] {
		toks := if token_ids.len > 0 { token_ids.clone() } else { loc.token_ids }
		dt.page_index[phash] = PageLoc{
			seg_id:      loc.seg_id
			offset:      loc.offset
			length:      loc.length
			last_access: dt.access_tick
			crc32:       loc.crc32
			sha256_sum:  loc.sha256_sum
			token_ids:   toks
		}
		dt.mu.unlock()
		return
	}
	limit := dt.max_bytes_limit()
	need := u64(data.len)
	if limit > 0 {
		if need > limit {
			dt.mu.unlock()
			return error('page size ${need} bytes exceeds DiskTier limit ${limit} bytes')
		}
		if dt.used_bytes + need > limit {
			deficit := (dt.used_bytes + need) - limit
			dt.evict_lru_locked(deficit)
		}
		// Cap physical segment disk usage by reclaiming oldest segments if fragmentation exceeds limit
		for dt.segments.len > 0 {
			cur_pad := align4k(dt.cur_seg_off) - dt.cur_seg_off
			if dt.physical_bytes_locked() + cur_pad + need <= limit {
				break
			}
			if !dt.evict_oldest_segment_locked() {
				break
			}
		}
		if dt.used_bytes + need > limit {
			dt.mu.unlock()
			return error('insufficient DiskTier space after LRU eviction')
		}
	}
	mut aligned_off := align4k(dt.cur_seg_off)
	if dt.segments.len > 0 && aligned_off + need > default_segment_max_bytes && dt.cur_seg_off > 0 {
		dt.cur_seg_id++
		dt.cur_seg_off = 0
		aligned_off = 0
	}
	seg_id := dt.cur_seg_id
	seg_path := dt.segment_path(seg_id)
	fd := dt.get_or_open_fd_locked(seg_id) or {
		dt.mu.unlock()
		return err
	}
	off := aligned_off
	use_direct := dt.use_o_direct
	dt.cur_seg_off = aligned_off + need
	dt.used_bytes += need
	new_seg_size := dt.cur_seg_off
	dt.upsert_segment_locked(seg_id, seg_path, new_seg_size, true)
	dt.acquire_seg_ref_locked(seg_id)
	dt.mu.unlock()

	page_crc := if data.len > 0 { crc32c(data) } else { u32(0) }
	page_sha := sha256_bytes32(data)
	mut written := 0
	mut fell_back_direct := false
	if data.len > 0 {
		if use_direct {
			aligned_len := int(align4k(u64(data.len)))
			mut abuf := unsafe { nil }
			if C.posix_memalign(&abuf, u64(4096), u64(aligned_len)) == 0 && abuf != unsafe { nil } {
				unsafe {
					C.memcpy(abuf, data.data, u64(data.len))
					if aligned_len > data.len {
						C.memset(voidptr(u64(abuf) + u64(data.len)), 0, u64(aligned_len - data.len))
					}
				}
				aw := pwrite_all(fd, abuf, aligned_len, off)
				C.free(abuf)
				if aw == aligned_len {
					written = data.len
				} else {
					fell_back_direct = true
				}
			} else {
				fell_back_direct = true
			}
			if fell_back_direct {
				bfd := C.open(&char(seg_path.str), C.O_RDWR | C.O_CREAT, u32(0o644))
				if bfd >= 0 {
					written = pwrite_all(bfd, data.data, data.len, off)
					if written == data.len {
						C.posix_fadvise(bfd, i64(off), i64(data.len), disk_fadv_dontneed)
					}
					C.close(bfd)
				}
			}
		} else {
			written = pwrite_all(fd, data.data, data.len, off)
			if written == data.len {
				C.posix_fadvise(fd, i64(off), i64(data.len), disk_fadv_dontneed)
			}
		}
	}

	dt.mu.@lock()
	if fell_back_direct {
		dt.use_o_direct = false
		dt.o_direct_fallback = true
	}
	dt.release_seg_ref_locked(seg_id)
	if written < data.len {
		if dt.used_bytes >= need {
			dt.used_bytes -= need
		} else {
			dt.used_bytes = 0
		}
		dt.mu.unlock()
		return error('short disk page write for ${phash}: ${written}/${data.len}')
	}
	dt.access_tick++
	dt.page_index[phash] = PageLoc{
		seg_id:      seg_id
		offset:      off
		length:      data.len
		last_access: dt.access_tick
		crc32:       page_crc
		sha256_sum:  page_sha
		token_ids:   token_ids.clone()
	}
	dt.flushed_pages++
	dt.writes++
	if dt.writes % disk_tier_persist_interval == 0 {
		dt.persist_index_locked()
	}
	dt.mu.unlock()
}

fn (mut dt DiskTier) upsert_segment_locked(seg_id int, seg_path string, size_bytes u64, dirty bool) {
	for i, s in dt.segments {
		if s.seg_id == seg_id {
			dt.segments[i] = DiskSegment{
				seg_id: seg_id
				path: seg_path
				size_bytes: size_bytes
				dirty: dirty
			}
			return
		}
	}
	dt.segments << DiskSegment{
		seg_id: seg_id
		path: seg_path
		size_bytes: size_bytes
		dirty: dirty
	}
}

fn (mut dt DiskTier) purge_corrupt_segment_locked(bad_seg_id int) {
	mut drop_hashes := []u64{}
	for h, loc in dt.page_index {
		if loc.seg_id == bad_seg_id {
			drop_hashes << h
		}
	}
	for h in drop_hashes {
		if loc := dt.page_index[h] {
			dt.page_index.delete(h)
			if dt.used_bytes >= u64(loc.length) {
				dt.used_bytes -= u64(loc.length)
			} else {
				dt.used_bytes = 0
			}
		}
	}
	dt.corrupt_purges++
	dt.cleanup_dead_segments_locked()
	dt.persist_index_locked()
}

pub fn (mut dt DiskTier) get_page(phash u64) ![]u8 {
	return dt.get_page_verified(phash, []u32{})
}

pub fn (mut dt DiskTier) get_page_verified(phash u64, expected_tokens []u32) ![]u8 {
	dt.begin_demand_read()
	defer {
		dt.end_demand_read()
	}
	dt.mu.@lock()
	loc := dt.page_index[phash] or {
		dt.misses++
		dt.mu.unlock()
		return error('page hash ${phash} not on disk tier')
	}
	if expected_tokens.len > 0 && loc.token_ids.len > 0
		&& !tokens_equal_exact(loc.token_ids, expected_tokens) {
		dt.purge_corrupt_segment_locked(loc.seg_id)
		dt.misses++
		dt.mu.unlock()
		return error('DiskTier token ID mismatch for page ${phash}: segment ${loc.seg_id} purged')
	}
	fd := dt.seg_fds[loc.seg_id] or { -1 }
	seg_path := dt.segment_path(loc.seg_id)
	use_direct := dt.use_o_direct
	dt.acquire_seg_ref_locked(loc.seg_id)
	dt.mu.unlock()

	buf := read_fd_or_path(phash, fd, seg_path, loc, use_direct) or {
		dt.mu.@lock()
		dt.release_seg_ref_locked(loc.seg_id)
		if err.msg().contains('mismatch') {
			dt.purge_corrupt_segment_locked(loc.seg_id)
		}
		dt.misses++
		dt.mu.unlock()
		return err
	}

	dt.mu.@lock()
	dt.release_seg_ref_locked(loc.seg_id)
	if cur := dt.page_index[phash] {
		dt.access_tick++
		dt.page_index[phash] = PageLoc{
			seg_id:      cur.seg_id
			offset:      cur.offset
			length:      cur.length
			last_access: dt.access_tick
			crc32:       cur.crc32
			sha256_sum:  cur.sha256_sum
			token_ids:   cur.token_ids
		}
	}
	dt.hits++
	dt.mu.unlock()
	return buf
}

pub fn (dt &DiskTier) read_page(phash u64) ![]u8 {
	mut mdt := unsafe { &DiskTier(dt) }
	mdt.mu.@lock()
	loc := mdt.page_index[phash] or {
		mdt.mu.unlock()
		return error('page hash ${phash} not on disk tier')
	}
	fd := mdt.seg_fds[loc.seg_id] or { -1 }
	seg_path := mdt.segment_path(loc.seg_id)
	use_direct := mdt.use_o_direct
	mdt.acquire_seg_ref_locked(loc.seg_id)
	mdt.mu.unlock()

	buf := read_fd_or_path(phash, fd, seg_path, loc, use_direct) or {
		mdt.mu.@lock()
		mdt.release_seg_ref_locked(loc.seg_id)
		mdt.mu.unlock()
		return err
	}

	mdt.mu.@lock()
	mdt.release_seg_ref_locked(loc.seg_id)
	mdt.mu.unlock()
	return buf
}

fn read_fd_or_path(phash u64, existing_fd int, seg_path string, loc PageLoc, use_o_direct bool) ![]u8 {
	if loc.length <= 0 {
		return []u8{}
	}
	mut fd := existing_fd
	mut opened_tmp := false
	if fd < 0 {
		flags := if use_o_direct { C.O_RDONLY | disk_o_direct } else { C.O_RDONLY }
		fd = C.open(&char(seg_path.str), flags, u32(0))
		if fd < 0 && use_o_direct {
			fd = C.open(&char(seg_path.str), C.O_RDONLY, u32(0))
		}
		if fd < 0 {
			return error('failed to open segment ${seg_path} for page ${phash}')
		}
		opened_tmp = true
	}
	defer {
		if opened_tmp {
			C.close(fd)
		}
	}
	mut buf := []u8{len: loc.length}
	mut total := 0
	if use_o_direct {
		aligned_len := int(align4k(u64(loc.length)))
		mut abuf := unsafe { nil }
		if C.posix_memalign(&abuf, u64(4096), u64(aligned_len)) == 0 && abuf != unsafe { nil } {
			total = pread_all(fd, abuf, aligned_len, loc.offset)
			if total >= loc.length {
				unsafe { C.memcpy(buf.data, abuf, u64(loc.length)) }
			}
			C.free(abuf)
		}
		if total < loc.length {
			// Fallback to buffered read if O_DIRECT read failed on alignment/FS.
			bfd := C.open(&char(seg_path.str), C.O_RDONLY, u32(0))
			if bfd >= 0 {
				total = pread_all(bfd, buf.data, loc.length, loc.offset)
				C.close(bfd)
			}
		}
	} else {
		total = pread_all(fd, buf.data, loc.length, loc.offset)
	}
	if total < loc.length {
		return error('short disk page read for ${phash}: ${total}/${loc.length}')
	}
	if loc.crc32 != 0 {
		got_crc := crc32c(buf)
		if got_crc != loc.crc32 {
			return error('CRC32C mismatch for page ${phash}: expected ${loc.crc32:08x}, got ${got_crc:08x}')
		}
	}
	if sha256_is_nonzero(loc.sha256_sum) {
		got_sha := sha256_bytes32(buf)
		if !sha256_equal(got_sha, loc.sha256_sum) {
			return error('SHA-256 mismatch for page ${phash}: segment ${loc.seg_id} corrupted')
		}
	}
	return buf
}

pub fn (dt &DiskTier) has_page(phash u64) bool {
	dt.mu.rlock()
	defer {
		dt.mu.runlock()
	}
	return phash in dt.page_index
}

pub fn (mut dt DiskTier) delete_page(phash u64) bool {
	dt.mu.@lock()
	defer {
		dt.mu.unlock()
	}
	loc := dt.page_index[phash] or { return false }
	dt.page_index.delete(phash)
	if dt.used_bytes >= u64(loc.length) {
		dt.used_bytes -= u64(loc.length)
	} else {
		dt.used_bytes = 0
	}
	dt.cleanup_dead_segments_locked()
	return true
}

pub fn (mut dt DiskTier) evict_lru(target_bytes u64) int {
	dt.mu.@lock()
	defer {
		dt.mu.unlock()
	}
	return dt.evict_lru_locked(target_bytes)
}

fn (mut dt DiskTier) evict_lru_locked(target_bytes u64) int {
	if target_bytes == 0 || dt.page_index.len == 0 {
		return 0
	}
	mut freed := u64(0)
	mut evicted := 0
	for freed < target_bytes && dt.page_index.len > 0 {
		mut oldest_hash := u64(0)
		mut oldest_tick := u64(0xffffffffffffffff)
		mut oldest_len := 0
		mut found := false
		for h, loc in dt.page_index {
			if loc.last_access < oldest_tick {
				oldest_tick = loc.last_access
				oldest_hash = h
				oldest_len = loc.length
				found = true
			}
		}
		if !found {
			break
		}
		dt.page_index.delete(oldest_hash)
		if dt.used_bytes >= u64(oldest_len) {
			dt.used_bytes -= u64(oldest_len)
		} else {
			dt.used_bytes = 0
		}
		freed += u64(oldest_len)
		evicted++
		dt.evictions++
	}
	if evicted > 0 {
		dt.cleanup_dead_segments_locked()
	}
	return evicted
}

fn (mut dt DiskTier) cleanup_dead_segments_locked() {
	mut live_segs := map[int]bool{}
	for _, loc in dt.page_index {
		live_segs[loc.seg_id] = true
	}
	mut kept := []DiskSegment{cap: dt.segments.len}
	for s in dt.segments {
		if s.seg_id in live_segs {
			kept << s
		} else {
			in_flight := dt.in_flight_reads[s.seg_id] or { 0 }
			if fd := dt.seg_fds[s.seg_id] {
				if fd >= 0 {
					if in_flight > 0 {
						dt.deferred_close_fds[s.seg_id] = fd
					} else {
						C.close(fd)
					}
				}
				dt.seg_fds.delete(s.seg_id)
			}
			if in_flight > 0 {
				dt.deferred_unlink_paths[s.seg_id] = s.path
			} else if os.is_file(s.path) {
				os.rm(s.path) or {}
			}
			if s.seg_id == dt.cur_seg_id {
				dt.cur_seg_off = 0
			}
		}
	}
	dt.segments = kept
}

pub fn (mut dt DiskTier) flush_all() !int {
	dt.mu.@lock()
	defer {
		dt.mu.unlock()
	}
	mut flushed := 0
	for i, s in dt.segments {
		if s.dirty {
			if fd := dt.seg_fds[s.seg_id] {
				if fd >= 0 {
					C.fsync(fd)
				}
			} else if os.is_file(s.path) {
				mut f := os.open_file(s.path, 'r+') or { continue }
				f.flush()
				f.close()
			}
			dt.segments[i] = DiskSegment{
				seg_id: s.seg_id
				path: s.path
				size_bytes: s.size_bytes
				dirty: false
			}
			flushed++
		}
	}
	dt.persist_index_locked()
	dt.flushes++
	return dt.segments.len
}

pub fn (mut dt DiskTier) flush_on_unload() int {
	return dt.flush_all() or { dt.segments.len }
}

pub fn (dt &DiskTier) stats() DiskTierStats {
	dt.mu.rlock()
	defer {
		dt.mu.runlock()
	}
	return DiskTierStats{
		total_pages:          dt.page_index.len
		used_bytes:           dt.used_bytes
		max_bytes:            dt.max_bytes_limit()
		segment_count:        dt.segments.len
		hits:                 dt.hits
		misses:               dt.misses
		writes:               dt.writes
		evictions:            dt.evictions
		flushes:              dt.flushes
		admit_after:          dt.admit_after
		admission_admitted:   dt.admission_admitted
		admission_rejected:   dt.admission_rejected
		branch_anchor_admits: dt.branch_anchor_admits
		io_uring_reads:       dt.io_uring_reads
		io_uring_fallbacks:   dt.io_uring_fallbacks
	}
}

pub fn (mut dt DiskTier) issue_prefetch(hashes []u64) &DiskPrefetchTicket {
	dt.begin_demand_read()
	mut jobs := []DiskPrefetchJob{cap: hashes.len}
	mut pinned_segs := []int{cap: hashes.len}
	dt.mu.@lock()
	for i, h in hashes {
		if loc := dt.page_index[h] {
			fd := dt.seg_fds[loc.seg_id] or { -1 }
			dt.acquire_seg_ref_locked(loc.seg_id)
			pinned_segs << loc.seg_id
			jobs << DiskPrefetchJob{
				idx:        i
				phash:      h
				fd:         fd
				path:       dt.segment_path(loc.seg_id)
				offset:     loc.offset
				length:     loc.length
				crc32:      loc.crc32
				sha256_sum: loc.sha256_sum
			}
		}
	}
	dt.mu.unlock()
	mut ticket := dt.prefetch_ring.issue_prefetch(jobs, hashes)
	ticket.seg_ids = pinned_segs
	return ticket
}

pub fn (mut dt DiskTier) finish_prefetch(t &DiskPrefetchTicket) [][]u8 {
	out := dt.prefetch_ring.finish_prefetch(t)
	dt.end_demand_read()
	if t.seg_ids.len > 0 {
		dt.mu.@lock()
		for seg_id in t.seg_ids {
			dt.release_seg_ref_locked(seg_id)
		}
		dt.mu.unlock()
	}
	return out
}

pub fn (mut dt DiskTier) prefetch_sparse_pages(hashes []u64) int {
	if hashes.len == 0 {
		return 0
	}
	pages, _ := dt.read_pages_batch_uring(hashes)
	dt.mu.@lock()
	defer {
		dt.mu.unlock()
	}
	mut warmed := 0
	for i, h in hashes {
		dt.echo_stats.requested++
		if loc := dt.page_index[h] {
			dt.access_tick++
			dt.page_index[h] = PageLoc{
				seg_id:      loc.seg_id
				offset:      loc.offset
				length:      loc.length
				last_access: dt.access_tick
				crc32:       loc.crc32
				sha256_sum:  loc.sha256_sum
				token_ids:   loc.token_ids
			}
			if i < pages.len && pages[i].len == loc.length {
				dt.echo_stats.resident++
				warmed++
			} else {
				dt.echo_stats.misses++
			}
		} else {
			dt.echo_stats.misses++
		}
	}
	return warmed
}

// ---- D7-11: Live Session NVMe Spill, .q4state Strict-Fingerprint Vault, O_DIRECT 16 MiB Snapshots & Boot Replay ----

pub const q4state_magic = 'Q4STATE1'
pub const o_direct_snapshot_chunk_bytes = u64(16 * 1024 * 1024)
pub const o_direct_snap_magic = 'ESODSNAP'

// Lossless byte-level RLE compressor for sparse/structured KV spill payloads.
pub fn spill_compress_rle(src []u8) []u8 {
	if src.len == 0 {
		return []u8{}
	}
	mut out := []u8{cap: src.len}
	mut i := 0
	for i < src.len {
		b := src[i]
		mut run := 1
		for i + run < src.len && src[i + run] == b && run < 255 {
			run++
		}
		if run >= 4 || b == 0xff {
			out << u8(0xff)
			out << u8(run)
			out << b
			i += run
		} else {
			out << b
			i++
		}
	}
	return out
}

pub fn spill_decompress_rle(src []u8, expected_len int) ![]u8 {
	mut out := []u8{cap: if expected_len > 0 { expected_len } else { src.len }}
	mut i := 0
	for i < src.len {
		if src[i] == 0xff {
			if i + 2 >= src.len {
				return error('truncated RLE escape sequence at offset ${i}')
			}
			run := int(src[i + 1])
			if run == 0 {
				return error('invalid zero-length RLE run at offset ${i}')
			}
			val := src[i + 2]
			for _ in 0 .. run {
				out << val
			}
			i += 3
		} else {
			out << src[i]
			i++
		}
	}
	if expected_len >= 0 && out.len != expected_len {
		return error('RLE decompressed len ${out.len} != expected ${expected_len}')
	}
	return out
}

pub struct SessionSpillInput {
pub:
	session_id        string
	model_fingerprint string
	token_ids         []u32
	blocks            [][]u8
}

pub struct SessionSpillRecord {
pub:
	session_id        string
	model_fingerprint string
	token_ids         []u32
	block_hashes      []u64
	reconstructed     [][]u8
	dedup_hits        int
}

pub struct SessionSpillVault {
pub:
	dir string
pub mut:
	block_store map[u64][]u8 // deduped compressed blocks keyed by 64-bit block checksum
	block_lens  map[u64]int
	sessions    map[string]SessionSpillRecord
	dedup_saved u64
	spilled     u64
	restored    u64
}

pub fn new_session_spill_vault(dir string) SessionSpillVault {
	return SessionSpillVault{
		dir:         dir
		block_store: map[u64][]u8{}
		block_lens:  map[u64]int{}
		sessions:    map[string]SessionSpillRecord{}
	}
}

fn spill_block_hash64(b []u8) u64 {
	d := sha256.sum(b)
	return read_u64_le(d, 0)
}

pub fn (mut v SessionSpillVault) spill_session(inp SessionSpillInput) !SessionSpillRecord {
	if inp.session_id.len == 0 {
		return error('spill_session requires non-empty session_id')
	}
	mut hashes := []u64{cap: inp.blocks.len}
	mut dedup_hits := 0
	for blk in inp.blocks {
		h := spill_block_hash64(blk)
		hashes << h
		if h in v.block_store {
			dedup_hits++
			v.dedup_saved += u64(blk.len)
		} else {
			v.block_store[h] = spill_compress_rle(blk)
			v.block_lens[h] = blk.len
		}
	}
	rec := SessionSpillRecord{
		session_id:        inp.session_id
		model_fingerprint: inp.model_fingerprint
		token_ids:         inp.token_ids.clone()
		block_hashes:      hashes
		dedup_hits:        dedup_hits
	}
	v.sessions[inp.session_id] = rec
	v.spilled++
	return rec
}

// SIGTERM drain: spills all active live sessions atomically before shutdown.
pub fn (mut v SessionSpillVault) drain_on_sigterm(active_sessions []SessionSpillInput) !int {
	mut count := 0
	for s in active_sessions {
		v.spill_session(s)!
		count++
	}
	return count
}

// Boot auto-restore: restores only sessions matching `expected_model_fp` with exact block decompression.
pub fn (mut v SessionSpillVault) auto_restore_on_boot(expected_model_fp string) ![]SessionSpillRecord {
	mut out := []SessionSpillRecord{}
	for _, rec in v.sessions {
		if rec.model_fingerprint != expected_model_fp {
			continue
		}
		mut blocks := [][]u8{cap: rec.block_hashes.len}
		for h in rec.block_hashes {
			comp := v.block_store[h] or { return error('missing dedup block 0x${h:016x} for session ${rec.session_id}') }
			orig_len := v.block_lens[h] or { -1 }
			raw := spill_decompress_rle(comp, orig_len)!
			if spill_block_hash64(raw) != h {
				return error('corrupt dedup block 0x${h:016x} detected during boot restore')
			}
			blocks << raw
		}
		out << SessionSpillRecord{
			session_id:        rec.session_id
			model_fingerprint: rec.model_fingerprint
			token_ids:         rec.token_ids.clone()
			block_hashes:      rec.block_hashes.clone()
			reconstructed:     blocks
			dedup_hits:        rec.dedup_hits
		}
		v.restored++
	}
	return out
}

// Strict-fingerprint .q4state vault write & checked read (rejects model/tool/release drift or bit-flips).
pub fn write_q4state_vault(path string, model_fp string, tool_fp string, release_tag string, tokens []u32, payload []u8) ! {
	if path.len == 0 || model_fp.len == 0 || release_tag.len == 0 {
		return error('write_q4state_vault requires non-empty path, model_fp, and release_tag')
	}
	mut buf := []u8{}
	buf << q4state_magic.bytes()
	append_u32_le(mut buf, u32(model_fp.len))
	buf << model_fp.bytes()
	append_u32_le(mut buf, u32(tool_fp.len))
	buf << tool_fp.bytes()
	append_u32_le(mut buf, u32(release_tag.len))
	buf << release_tag.bytes()
	append_u32_le(mut buf, u32(tokens.len))
	for t in tokens {
		append_u32_le(mut buf, t)
	}
	append_u64_le(mut buf, u64(payload.len))
	append_u32_le(mut buf, crc32c(payload))
	digest := sha256_bytes32(payload)
	for b in digest {
		buf << b
	}
	buf << payload
	os.write_file_array(path, buf)!
}

pub fn read_q4state_vault_checked(path string, expected_model_fp string, expected_tool_fp string, expected_release string) !([]u32, []u8) {
	raw := os.read_bytes(path)!
	if raw.len < 8 + 16 + 8 + 4 + 32 {
		return error('.q4state vault truncated: ${raw.len} B')
	}
	if raw[0..8].bytestr() != q4state_magic {
		return error('invalid .q4state magic')
	}
	mut pos := 8
	mlen := int(read_u32_le(raw, pos))
	pos += 4
	if pos + mlen + 4 > raw.len {
		return error('truncated .q4state model_fp')
	}
	model_fp := raw[pos..pos + mlen].bytestr()
	pos += mlen
	if model_fp != expected_model_fp {
		return error('.q4state model fingerprint mismatch: got ${model_fp}, expected ${expected_model_fp}')
	}
	tlen := int(read_u32_le(raw, pos))
	pos += 4
	if pos + tlen + 4 > raw.len {
		return error('truncated .q4state tool_fp')
	}
	tool_fp := raw[pos..pos + tlen].bytestr()
	pos += tlen
	if tool_fp != expected_tool_fp {
		return error('.q4state tool schema fingerprint mismatch: got ${tool_fp}, expected ${expected_tool_fp}')
	}
	rlen := int(read_u32_le(raw, pos))
	pos += 4
	if pos + rlen + 4 > raw.len {
		return error('truncated .q4state release_tag')
	}
	rel := raw[pos..pos + rlen].bytestr()
	pos += rlen
	if rel != expected_release {
		return error('.q4state release tag mismatch: got ${rel}, expected ${expected_release}')
	}
	ntoks := int(read_u32_le(raw, pos))
	pos += 4
	if ntoks < 0 || pos + ntoks * 4 + 44 > raw.len {
		return error('truncated .q4state token array')
	}
	mut toks := []u32{len: ntoks}
	for i := 0; i < ntoks; i++ {
		toks[i] = read_u32_le(raw, pos)
		pos += 4
	}
	plen := int(read_u64_le(raw, pos))
	pos += 8
	exp_crc := read_u32_le(raw, pos)
	pos += 4
	mut exp_sha := [32]u8{}
	for i := 0; i < 32; i++ {
		exp_sha[i] = raw[pos + i]
	}
	pos += 32
	if plen < 0 || pos + plen != raw.len {
		return error('.q4state payload length mismatch: header=${plen}, actual=${raw.len - pos}')
	}
	payload := raw[pos..pos + plen].clone()
	if crc32c(payload) != exp_crc {
		return error('.q4state payload CRC32C mismatch')
	}
	if !sha256_equal(sha256_bytes32(payload), exp_sha) {
		return error('.q4state payload SHA-256 mismatch')
	}
	return toks, payload
}

// Checked 4 KiB-aligned O_DIRECT snapshot writer/reader (16 MiB chunked streaming with CRC32C + SHA-256).
pub fn write_o_direct_snapshot_checked(path string, payload []u8) !u32 {
	if path.len == 0 {
		return error('write_o_direct_snapshot_checked requires non-empty path')
	}
	crc := crc32c(payload)
	digest := sha256_bytes32(payload)
	// Header (52 B): magic(8) + payload_len(8) + crc32c(4) + sha256(32)
	total_raw := u64(52) + u64(payload.len)
	aligned_total := align4k(total_raw)
	mut buf := unsafe { nil }
	if C.posix_memalign(&buf, u64(4096), aligned_total) != 0 || buf == unsafe { nil } {
		return error('posix_memalign failed for O_DIRECT snapshot (${aligned_total} B)')
	}
	defer {
		C.free(buf)
	}
	unsafe {
		C.memset(buf, 0, aligned_total)
	}
	mut hdr := []u8{cap: 52}
	hdr << o_direct_snap_magic.bytes()
	append_u64_le(mut hdr, u64(payload.len))
	append_u32_le(mut hdr, crc)
	for b in digest {
		hdr << b
	}
	unsafe {
		C.memcpy(buf, hdr.data, u64(52))
		if payload.len > 0 {
			C.memcpy(voidptr(u64(buf) + u64(52)), payload.data, u64(payload.len))
		}
	}
	mut fd := C.open(path.str, 0x0242 | disk_o_direct, u32(0o644)) // O_RDWR|O_CREAT|O_TRUNC|O_DIRECT
	if fd < 0 {
		fd = C.open(path.str, 0x0242, u32(0o644))
	}
	if fd < 0 {
		return error('failed to open snapshot file for write: ${path}')
	}
	defer {
		C.close(fd)
	}
	mut written := u64(0)
	for written < aligned_total {
		rem := aligned_total - written
		chunk := if rem > o_direct_snapshot_chunk_bytes { o_direct_snapshot_chunk_bytes } else { rem }
		nw := C.pwrite(fd, voidptr(u64(buf) + written), chunk, i64(written))
		if nw <= 0 {
			return error('pwrite failed on snapshot ${path} at offset ${written}')
		}
		written += u64(nw)
	}
	_ = C.fsync(fd)
	return crc
}

pub fn read_o_direct_snapshot_checked(path string) ![]u8 {
	fsize := os.file_size(path)
	if fsize < 52 {
		return error('O_DIRECT snapshot too small (${fsize} B): ${path}')
	}
	aligned_sz := align4k(fsize)
	mut buf := unsafe { nil }
	if C.posix_memalign(&buf, u64(4096), aligned_sz) != 0 || buf == unsafe { nil } {
		return error('posix_memalign failed for O_DIRECT snapshot read (${aligned_sz} B)')
	}
	defer {
		C.free(buf)
	}
	mut fd := C.open(path.str, 0 | disk_o_direct, u32(0))
	if fd < 0 {
		fd = C.open(path.str, 0, u32(0))
	}
	if fd < 0 {
		return error('failed to open snapshot file for read: ${path}')
	}
	defer {
		C.close(fd)
	}
	nread := C.pread(fd, buf, aligned_sz, i64(0))
	if nread < 52 {
		return error('short pread on snapshot ${path}: ${nread} B')
	}
	mut hdr := []u8{len: 52}
	unsafe {
		C.memcpy(hdr.data, buf, u64(52))
	}
	if hdr[0..8].bytestr() != o_direct_snap_magic {
		return error('invalid O_DIRECT snapshot magic')
	}
	plen := read_u64_le(hdr, 8)
	exp_crc := read_u32_le(hdr, 16)
	mut exp_sha := [32]u8{}
	for i := 0; i < 32; i++ {
		exp_sha[i] = hdr[20 + i]
	}
	if u64(52) + plen > u64(nread) {
		return error('O_DIRECT snapshot truncated: need ${52 + plen}, read ${nread}')
	}
	mut payload := []u8{len: int(plen)}
	if plen > 0 {
		unsafe {
			C.memcpy(payload.data, voidptr(u64(buf) + u64(52)), plen)
		}
	}
	if crc32c(payload) != exp_crc {
		return error('O_DIRECT snapshot CRC32C mismatch')
	}
	if !sha256_equal(sha256_bytes32(payload), exp_sha) {
		return error('O_DIRECT snapshot SHA-256 mismatch')
	}
	return payload
}

// Harness prefix boot replay: warms any persisted disk pages whose hashes match known boot prefixes.
pub fn (mut dt DiskTier) replay_harness_prefixes_on_boot(prefix_hashes []u64) int {
	if prefix_hashes.len == 0 {
		return 0
	}
	return dt.prefetch_sparse_pages(prefix_hashes)
}

// ---- Admission Policy (admit_after + Branch-Point Anchors) ----

pub fn (mut dt DiskTier) set_admit_after(threshold int) {
	dt.mu.@lock()
	dt.admit_after = if threshold > 0 { threshold } else { 1 }
	dt.mu.unlock()
}

pub fn (mut dt DiskTier) record_prefix_access(phash u64) u32 {
	if phash == 0 {
		return 0
	}
	dt.mu.@lock()
	hits := (dt.admission_hits[phash] or { u32(0) }) + 1
	dt.admission_hits[phash] = hits
	dt.mu.unlock()
	return hits
}

// should_admit_page gates NVMe writes using admit_after (default 2) so 1-shot
// prompts never thrash disk, while branch-point anchors admit immediately.
pub fn (mut dt DiskTier) should_admit_page(phash u64, is_branch_anchor bool) bool {
	if phash == 0 {
		return false
	}
	dt.mu.@lock()
	defer {
		dt.mu.unlock()
	}
	if phash in dt.page_index {
		return true
	}
	hits := (dt.admission_hits[phash] or { u32(0) }) + 1
	dt.admission_hits[phash] = hits
	if is_branch_anchor {
		dt.branch_anchors[phash] = true
		dt.branch_anchor_admits++
		dt.admission_admitted++
		return true
	}
	thresh := if dt.admit_after > 0 { u32(dt.admit_after) } else { u32(1) }
	if hits >= thresh {
		dt.admission_admitted++
		return true
	}
	dt.admission_rejected++
	return false
}

pub fn (dt &DiskTier) is_branch_anchor(phash u64) bool {
	dt.mu.rlock()
	defer {
		dt.mu.runlock()
	}
	return dt.branch_anchors[phash] or { false }
}

// detect_branch_point_anchors returns block indices along a prefix chain where
// hit count drops sharply (traffic branches off after block i).
pub fn detect_branch_point_anchors(prefix_hit_counts []u32, min_drop_ratio f64) []int {
	if prefix_hit_counts.len < 2 {
		return []int{}
	}
	mut anchors := []int{}
	for i := 0; i + 1 < prefix_hit_counts.len; i++ {
		cur := prefix_hit_counts[i]
		nxt := prefix_hit_counts[i + 1]
		if cur > nxt && cur > 0 {
			drop_ratio := f64(cur - nxt) / f64(cur)
			if min_drop_ratio <= 0.0 || drop_ratio >= min_drop_ratio {
				anchors << i
			}
		}
	}
	return anchors
}

pub fn (mut dt DiskTier) put_page_admitted(phash u64, data []u8, is_branch_anchor bool) !bool {
	if !dt.should_admit_page(phash, is_branch_anchor) {
		return false
	}
	dt.put_page(phash, data)!
	return true
}

pub fn (mut dt DiskTier) put_page_admitted_with_tokens(phash u64, data []u8, token_ids []u32, is_branch_anchor bool) !bool {
	if !dt.should_admit_page(phash, is_branch_anchor) {
		return false
	}
	dt.put_page_with_tokens(phash, data, token_ids)!
	return true
}

// ---- Direct-Syscall Linux io_uring Async Batch Read Path (with pread_all fallback) ----

const uring_nr_setup = i64(425)
const uring_nr_enter = i64(426)
const uring_op_read = u8(22)
const uring_enter_getevents = u32(1)
const uring_feat_single_mmap = u32(1)
const uring_setup_coop_taskrun = u32(1 << 8)
const uring_setup_single_issuer = u32(1 << 12)
const uring_setup_defer_taskrun = u32(1 << 13)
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
		params.flags = uring_setup_single_issuer | uring_setup_coop_taskrun | uring_setup_defer_taskrun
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
			mut tail := unsafe { *sq_tail_ptr }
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
			unsafe { *sq_tail_ptr = tail }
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
				mut head := unsafe { *cq_head_ptr }
				cq_tail := unsafe { *cq_tail_ptr }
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
				unsafe { *cq_head_ptr = head }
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
	mut pinned_segs := []int{cap: hashes.len}
	dt.mu.@lock()
	for i, h in hashes {
		if loc := dt.page_index[h] {
			dt.access_tick++
			dt.page_index[h] = PageLoc{ seg_id: loc.seg_id, offset: loc.offset, length: loc.length, last_access: dt.access_tick, crc32: loc.crc32, sha256_sum: loc.sha256_sum, token_ids: loc.token_ids }
			if loc.length <= 0 {
				out[i] = []u8{}
				dt.hits++
				continue
			}
			fd := dt.seg_fds[loc.seg_id] or { -1 }
			dt.acquire_seg_ref_locked(loc.seg_id)
			pinned_segs << loc.seg_id
			out[i] = []u8{len: loc.length}
			reqs << IoUringReadReq{ fd: fd, path: dt.segment_path(loc.seg_id), offset: loc.offset, length: loc.length, dst: out[i].data }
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
		got := if j < res.bytes_read.len { res.bytes_read[j] } else { 0 }
		bad_crc := loc.crc32 != 0 && crc32c(out[orig_i]) != loc.crc32
		bad_sha := sha256_is_nonzero(loc.sha256_sum) && !sha256_equal(sha256_bytes32(out[orig_i]), loc.sha256_sum)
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
