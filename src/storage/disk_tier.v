module storage

import crypto.sha256
import os
import sync

#flag linux -Desv_uring_syscall=syscall
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#flag -I @VMODROOT/src/storage
#include <crc32c_hw_helper.h>

fn C.esv_crc32c_hw(data &u8, len u64) u32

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
const disk_tier_index_magic = 'ESDTIDX6'
const disk_tier_index_magic_v5 = 'ESDTIDX5'
const disk_tier_index_magic_v4 = 'ESDTIDX4'
const disk_tier_index_magic_v3 = 'ESDTIDX3'
const disk_tier_index_trailer_bytes = 36 // crc32c(4) + sha256(32)
const disk_tier_index_file = 'index.bin'
const disk_tier_index_tmp = 'index.bin.tmp'
const disk_tier_persist_interval = u64(512)

fn fsync_parent_dir(dir string) ! {
	target := if dir.len > 0 { dir } else { '.' }
	dfd := C.open(&char(target.str), C.O_RDONLY | C.O_DIRECTORY, u32(0))
	if dfd < 0 {
		return error('failed to open dir for fsync: ${target} (errno=${C.errno})')
	}
	rc := C.fsync(dfd)
	crc := C.close(dfd)
	if rc != 0 {
		return error('fsync dir failed: ${target} (errno=${C.errno})')
	}
	if crc != 0 {
		return error('close dir failed after fsync: ${target} (errno=${C.errno})')
	}
}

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

fn init_crc32c_table() [256]u32 {
	mut tbl := [256]u32{}
	for i := u32(0); i < 256; i++ {
		mut c := i
		for _ in 0 .. 8 {
			mask := u32(0) - (c & u32(1))
			c = (c >> 1) ^ (u32(0x82f63b78) & mask)
		}
		tbl[i] = c
	}
	return tbl
}

fn init_crc32c_slicing8() [8][256]u32 {
	mut tbl := [8][256]u32{}
	base := init_crc32c_table()
	for i := 0; i < 256; i++ {
		tbl[0][i] = base[i]
	}
	for s := 1; s < 8; s++ {
		for i := 0; i < 256; i++ {
			prev := tbl[s - 1][i]
			tbl[s][i] = (prev >> 8) ^ base[prev & u32(0xff)]
		}
	}
	return tbl
}

const crc32c_table = init_crc32c_table()
const crc32c_slicing8 = init_crc32c_slicing8()

fn crc32c_slicing8_ptr(ptr &u8, length int) u32 {
	mut crc := u32(0xffffffff)
	mut i := 0
	for i + 8 <= length {
		unsafe {
			lo := u32(ptr[i]) | (u32(ptr[i + 1]) << 8) | (u32(ptr[i + 2]) << 16) | (u32(ptr[i + 3]) << 24)
			hi := u32(ptr[i + 4]) | (u32(ptr[i + 5]) << 8) | (u32(ptr[i + 6]) << 16) | (u32(ptr[i + 7]) << 24)
			c := crc ^ lo
			crc = crc32c_slicing8[7][c & 0xff] ^ crc32c_slicing8[6][(c >> 8) & 0xff] ^ crc32c_slicing8[5][(c >> 16) & 0xff] ^ crc32c_slicing8[4][(c >> 24) & 0xff] ^ crc32c_slicing8[3][hi & 0xff] ^ crc32c_slicing8[2][(hi >> 8) & 0xff] ^ crc32c_slicing8[1][(hi >> 16) & 0xff] ^ crc32c_slicing8[0][(hi >> 24) & 0xff]
		}
		i += 8
	}
	for i < length {
		b := unsafe { ptr[i] }
		crc = crc32c_table[(crc ^ u32(b)) & u32(0xff)] ^ (crc >> 8)
		i++
	}
	return ~crc
}

// crc32c computes the Castagnoli CRC32C checksum (polynomial 0x82f63b78),
// using compile-time gated HW instructions (SSE4.2 / ARM CRC32) with slicing-by-8 fallback.
pub fn crc32c(data []u8) u32 {
	if data.len == 0 {
		return 0
	}
	return crc32c_ptr(data.data, data.len)
}

fn crc32c_ptr(ptr &u8, length int) u32 {
	if length <= 0 || ptr == unsafe { nil } {
		return 0
	}
	$if (amd64 && sse42_crc32c ? ) || arm64_crc32c ? {
		return C.esv_crc32c_hw(ptr, u64(length))
	}
	return crc32c_slicing8_ptr(ptr, length)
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
	has_crc     bool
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

pub struct DiskTier {
pub:
	dir        string
	max_mb     int
	format_ver int = 6
pub mut:
	namespace_hash        u64
	segments              []DiskSegment
	seg_idx               map[int]int
	live_page_count       map[int]int
	page_index            map[u64]PageLoc
	lru_prev              map[u64]u64
	lru_next              map[u64]u64
	lru_head              u64
	lru_tail              u64
	lru_len               int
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
	verify_sha256         bool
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
	aligned_pool_mu       &sync.Mutex = sync.new_mutex()
	aligned_ring          AlignedRingAllocator
	aligned_pool          []AlignedBounceBuf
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
		seg_idx:               map[int]int{}
		live_page_count:       map[int]int{}
		page_index:            map[u64]PageLoc{}
		lru_prev:              map[u64]u64{}
		lru_next:              map[u64]u64{}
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
		aligned_pool_mu:       sync.new_mutex()
		aligned_pool:          []AlignedBounceBuf{}
		io_prio_mu:            sync.new_mutex()
		mu:                    sync.new_rwmutex()
	}
	if enable_o_direct {
		dt.aligned_pool_mu.@lock()
		dt.aligned_ring.ensure_init()
		dt.aligned_pool_mu.unlock()
	}
	dt.load_index_locked()
	return dt
}

fn (mut dt DiskTier) lru_clear_locked() {
	dt.lru_prev = map[u64]u64{}
	dt.lru_next = map[u64]u64{}
	dt.lru_head = 0
	dt.lru_tail = 0
	dt.lru_len = 0
}

fn (mut dt DiskTier) lru_remove_locked(h u64) {
	if dt.lru_len == 0 {
		return
	}
	has_prev := h in dt.lru_prev
	has_next := h in dt.lru_next
	if !has_prev && !has_next {
		if dt.lru_len == 1 && dt.lru_head == h && dt.lru_tail == h {
			dt.lru_head = 0
			dt.lru_tail = 0
			dt.lru_len = 0
		}
		return
	}
	if has_prev {
		p := dt.lru_prev[h]
		if has_next {
			n := dt.lru_next[h]
			dt.lru_next[p] = n
			dt.lru_prev[n] = p
		} else {
			dt.lru_next.delete(p)
			dt.lru_tail = p
		}
		dt.lru_prev.delete(h)
	} else if has_next {
		n := dt.lru_next[h]
		dt.lru_prev.delete(n)
		dt.lru_head = n
	}
	dt.lru_next.delete(h)
	if dt.lru_len > 0 {
		dt.lru_len--
	}
}

fn (mut dt DiskTier) lru_touch_locked(h u64) {
	if dt.lru_len > 0 && dt.lru_tail == h {
		return
	}
	dt.lru_remove_locked(h)
	if dt.lru_len == 0 {
		dt.lru_head = h
		dt.lru_tail = h
		dt.lru_len = 1
		return
	}
	old_tail := dt.lru_tail
	dt.lru_next[old_tail] = h
	dt.lru_prev[h] = old_tail
	dt.lru_tail = h
	dt.lru_len++
}

fn (mut dt DiskTier) lru_pop_head_locked() u64 {
	if dt.lru_len == 0 {
		return 0
	}
	h := dt.lru_head
	dt.lru_remove_locked(h)
	return h
}

fn (mut dt DiskTier) acquire_aligned_buf(need int) (voidptr, int) {
	aligned_need := int(align4k(u64(need)))
	dt.aligned_pool_mu.@lock()
	ring_ptr, ring_cap := dt.aligned_ring.acquire(aligned_need)
	if ring_ptr != unsafe { nil } {
		dt.aligned_pool_mu.unlock()
		return ring_ptr, ring_cap
	}
	for i := 0; i < dt.aligned_pool.len; i++ {
		if dt.aligned_pool[i].cap >= aligned_need {
			b := dt.aligned_pool[i]
			last := dt.aligned_pool.len - 1
			if i != last {
				dt.aligned_pool[i] = dt.aligned_pool[last]
			}
			dt.aligned_pool.delete_last()
			dt.aligned_pool_mu.unlock()
			return b.ptr, b.cap
		}
	}
	dt.aligned_pool_mu.unlock()
	mut abuf := unsafe { nil }
	if C.posix_memalign(&abuf, u64(4096), u64(aligned_need)) == 0 && abuf != unsafe { nil } {
		return abuf, aligned_need
	}
	return unsafe { nil }, 0
}

fn (mut dt DiskTier) release_aligned_buf(ptr voidptr, cap int) {
	if ptr == unsafe { nil } || cap <= 0 {
		return
	}
	dt.aligned_pool_mu.@lock()
	if dt.aligned_ring.release(ptr) {
		dt.aligned_pool_mu.unlock()
		return
	}
	if dt.aligned_pool.len < 8 {
		dt.aligned_pool << AlignedBounceBuf{
			ptr: ptr
			cap: cap
		}
		dt.aligned_pool_mu.unlock()
		return
	}
	dt.aligned_pool_mu.unlock()
	C.free(ptr)
}

fn (mut dt DiskTier) clear_aligned_pool() {
	dt.aligned_pool_mu.@lock()
	dt.aligned_ring.clear()
	for b in dt.aligned_pool {
		if b.ptr != unsafe { nil } {
			C.free(b.ptr)
		}
	}
	dt.aligned_pool.clear()
	dt.aligned_pool_mu.unlock()
}

pub fn (mut dt DiskTier) set_o_direct(enable bool) {
	dt.mu.@lock()
	dt.use_o_direct = enable
	if enable {
		dt.aligned_pool_mu.@lock()
		dt.aligned_ring.ensure_init()
		dt.aligned_pool_mu.unlock()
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
	if dt.is_branch_anchor(phash) {
		return dt.put_page_admitted(phash, data, true)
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
	dt.prefetch_ring.close()
	dt.clear_aligned_pool()
}

pub fn (mut dt DiskTier) set_namespace_hash(h u64) {
	dt.mu.@lock()
	defer {
		dt.mu.unlock()
	}
	if h != 0 && dt.namespace_hash != 0 && dt.namespace_hash != h {
		dt.page_index = map[u64]PageLoc{}
		dt.live_page_count = map[int]int{}
		dt.lru_clear_locked()
		dt.used_bytes = 0
		dt.cleanup_dead_segments_locked()
		dt.segments = []DiskSegment{}
		dt.seg_idx = map[int]int{}
		dt.cur_seg_id++
		dt.cur_seg_off = 0
		dt.namespace_hash = h
		dt.persist_index_locked() or {
			eprintln('[disk_tier] set_namespace_hash persist_index failed: ${err}')
		}
		return
	}
	dt.namespace_hash = h
}

fn (dt &DiskTier) snapshot_index_bytes_locked() []u8 {
	cap_bytes := 48 + dt.segments.len * 12 + dt.page_index.len * 72 + disk_tier_index_trailer_bytes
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
	trailer_crc := crc32c(buf)
	trailer_sha := sha256_bytes32(buf)
	append_u32_le(mut buf, trailer_crc)
	for b in trailer_sha {
		buf << b
	}
	return buf
}

fn write_index_bytes_unlocked(path string, data []u8) ! {
	if path.len == 0 || data.len == 0 {
		return
	}
	idx_path := os.join_path(path, disk_tier_index_file)
	tmp_path := os.join_path(path, disk_tier_index_tmp)
	mut fd := C.open(&char(tmp_path.str), C.O_WRONLY | C.O_CREAT | C.O_TRUNC, u32(0o644))
	if fd < 0 {
		os.mkdir_all(path)!
		fd = C.open(&char(tmp_path.str), C.O_WRONLY | C.O_CREAT | C.O_TRUNC, u32(0o644))
		if fd < 0 {
			return error('failed to open DiskTier index tmp ${tmp_path} (errno=${C.errno})')
		}
	}
	written := pwrite_all(fd, data.data, data.len, 0)
	if written != data.len {
		_ = C.close(fd)
		os.rm(tmp_path) or {}
		return error('short write on DiskTier index tmp ${tmp_path}: ${written}/${data.len}')
	}
	fsync_rc := C.fsync(fd)
	close_rc := C.close(fd)
	if fsync_rc != 0 {
		os.rm(tmp_path) or {}
		return error('fsync failed on DiskTier index tmp ${tmp_path} (errno=${C.errno})')
	}
	if close_rc != 0 {
		os.rm(tmp_path) or {}
		return error('close failed on DiskTier index tmp ${tmp_path} (errno=${C.errno})')
	}
	os.mv(tmp_path, idx_path)!
	fsync_parent_dir(path)!
}

fn (dt &DiskTier) persist_index_locked() ! {
	if dt.dir.len == 0 {
		return
	}
	buf := dt.snapshot_index_bytes_locked()
	write_index_bytes_unlocked(dt.dir, buf)!
}

fn (mut dt DiskTier) load_index_locked() {
	if dt.dir.len == 0 {
		return
	}
	idx_path := os.join_path(dt.dir, disk_tier_index_file)
	if !os.is_file(idx_path) {
		return
	}
	buf := os.read_bytes(idx_path) or {
		eprintln('[disk_tier] WARN: failed to read index ${idx_path}: ${err}')
		return
	}
	if buf.len < 36 {
		return
	}
	magic_v6 := disk_tier_index_magic.bytes()
	magic_v5 := disk_tier_index_magic_v5.bytes()
	magic_v4 := disk_tier_index_magic_v4.bytes()
	magic_v3 := disk_tier_index_magic_v3.bytes()
	mut is_v6 := true
	mut is_v5 := true
	mut is_v4 := true
	mut is_v3 := true
	for i := 0; i < 8; i++ {
		if buf[i] != magic_v6[i] {
			is_v6 = false
		}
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
	if !is_v6 && !is_v5 && !is_v4 && !is_v3 {
		return
	}
	if is_v3 && dt.namespace_hash != 0 {
		return
	}
	mut body_len := buf.len
	if is_v6 {
		if buf.len < 44 + disk_tier_index_trailer_bytes {
			return
		}
		body_len = buf.len - disk_tier_index_trailer_bytes
		body := buf[..body_len]
		exp_crc := read_u32_le(buf, body_len)
		if crc32c(body) != exp_crc {
			eprintln('[disk_tier] index.bin CRC32C mismatch in ${idx_path}; ignoring corrupt index')
			return
		}
		mut exp_sha := [32]u8{}
		for bi := 0; bi < 32; bi++ {
			exp_sha[bi] = buf[body_len + 4 + bi]
		}
		if !sha256_equal(sha256_bytes32(body), exp_sha) {
			eprintln('[disk_tier] index.bin SHA-256 mismatch in ${idx_path}; ignoring corrupt index')
			return
		}
	}
	ver := read_u32_le(buf, 8)
	mut persisted_ns := u64(0)
	mut persisted_cur_seg_id := 0
	mut persisted_cur_seg_off := u64(0)
	mut persisted_access_tick := u64(0)
	mut seg_count := u32(0)
	mut pos := 0
	mut page_rec_bytes := 32
	if is_v6 || is_v5 || is_v4 {
		// v4/v5/v6 header: magic(8) + ver(4) + namespace_hash(8) + cur_seg_id(4) + cur_seg_off(8) + access_tick(8) + seg_count(4) = 44
		want_ver := if is_v6 {
			u32(6)
		} else if is_v5 {
			u32(5)
		} else {
			u32(4)
		}
		if ver != want_ver || body_len < 44 {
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
		page_rec_bytes = if is_v6 || is_v5 { 72 } else { 36 }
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
	if u64(seg_count) * 12 + 4 > u64(body_len - pos) {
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
	if !is_v6 && !is_v5 && u64(page_count) * u64(page_rec_bytes) > u64(body_len - pos) {
		return
	}
	mut file_sizes := map[int]u64{}
	mut valid_pages := map[u64]PageLoc{}
	mut live_segs := map[int]bool{}
	mut used := u64(0)
	for _ in 0 .. int(page_count) {
		if pos + page_rec_bytes > body_len {
			break
		}
		phash := read_u64_le(buf, pos)
		sid := int(read_i32_le(buf, pos + 8))
		off := read_u64_le(buf, pos + 12)
		length := int(read_i32_le(buf, pos + 20))
		last_acc := read_u64_le(buf, pos + 24)
		crc := if is_v6 || is_v5 || is_v4 { read_u32_le(buf, pos + 32) } else { u32(0) }
		mut sha_arr := [32]u8{}
		mut tok_ids := []u32{}
		if is_v6 || is_v5 {
			for bi := 0; bi < 32; bi++ {
				sha_arr[bi] = buf[pos + 36 + bi]
			}
			ntoks_u64 := u64(read_u32_le(buf, pos + 68))
			pos += 72
			if ntoks_u64 > u64(body_len - pos) / 4 {
				break
			}
			ntoks := int(ntoks_u64)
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
			has_crc:     (is_v6 || is_v5) && length > 0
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
	if (is_v6 || is_v5 || is_v4) && dt.namespace_hash == 0 {
		dt.namespace_hash = persisted_ns
	}
	dt.segments = restored_segs
	dt.seg_idx = map[int]int{}
	for idx, s in restored_segs {
		dt.seg_idx[s.seg_id] = idx
	}
	dt.live_page_count = map[int]int{}
	for _, loc in valid_pages {
		dt.live_page_count[loc.seg_id] = (dt.live_page_count[loc.seg_id] or { 0 }) + 1
	}
	dt.page_index = valid_pages
	dt.lru_clear_locked()
	mut lru_items := []LruSeedItem{cap: valid_pages.len}
	for ph, loc in valid_pages {
		lru_items << LruSeedItem{
			phash:       ph
			last_access: loc.last_access
		}
	}
	lru_items.sort(a.last_access < b.last_access)
	for item in lru_items {
		dt.lru_touch_locked(item.phash)
	}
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
	dt.prefetch_ring.close()
	dt.clear_aligned_pool()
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
			dt.dec_live_page_locked(loc.seg_id)
			dt.lru_remove_locked(h)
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

