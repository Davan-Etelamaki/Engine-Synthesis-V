module storage

import crypto.sha256
import encoding.hex
import os
import sync
import sys

const disk_o_direct = sys.o_direct
const disk_lock_ex = sys.lock_ex
const disk_lock_nb = sys.lock_nb
const disk_lock_un = sys.lock_un
const disk_fadv_dontneed = sys.posix_fadv_dontneed
const disk_open_safe_flags = sys.o_nofollow | sys.o_nonblock | sys.o_cloexec

pub const default_segment_max_bytes = u64(64 * 1024 * 1024)
const disk_tier_index_magic = 'ESDTIDX6'
const disk_tier_index_magic_v5 = 'ESDTIDX5'
const disk_tier_index_magic_v4 = 'ESDTIDX4'
const disk_tier_index_magic_v3 = 'ESDTIDX3'
const disk_tier_index_trailer_bytes = 36 // crc32c(4) + sha256(32)
const disk_tier_index_file = 'index.bin'
const disk_tier_persist_interval = u64(512)

fn unique_temp_path(target_path string) string {
	return '${target_path}.${os.getpid()}.${random_hex_12()}.tmp'
}

fn remove_tmp_checked(path string, label string) {
	os.rm(path) or {
		eprintln('[storage] WARN: cleanup remove failed for ${label} (${path}): ${err}')
	}
}

fn checked_mkdir_all(dir string, label string) {
	os.mkdir_all(dir) or {
		eprintln('[storage] WARN: mkdir_all failed for ${label} (${dir}): ${err}')
	}
}

fn advise_dontneed(fd int, offset i64, len i64, label string) {
	if fd < 0 || len <= 0 {
		return
	}
	rc := sys.posix_fadvise(fd, offset, len, disk_fadv_dontneed)
	if rc != 0 && rc != sys.einval && rc != sys.espipe {
		eprintln('[storage] WARN: posix_fadvise(DONTNEED) failed for ${label}: rc=${rc}')
	}
}

fn fsync_parent_dir(dir string) ! {
	target := if dir.len > 0 { dir } else { '.' }
	dfd := sys.open(target, sys.o_rdonly | sys.o_directory | sys.o_nofollow | sys.o_cloexec)
	if dfd < 0 {
		return error('failed to open dir for fsync: ${target} (errno=${sys.last_errno()})')
	}
	rc := sys.fsync(dfd)
	fs_err := if rc != 0 { sys.last_errno() } else { 0 }
	crc := sys.close(dfd)
	cl_err := if crc != 0 { sys.last_errno() } else { 0 }
	if rc != 0 {
		return error('fsync dir failed: ${target} (errno=${fs_err})')
	}
	if crc != 0 {
		return error('close dir failed after fsync: ${target} (errno=${cl_err})')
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

fn sha256_raw_ptr(ptr voidptr, length u64) ![32]u8 {
	mut h := sha256.new()
	if length > 0 && ptr != unsafe { nil } {
		chunk_cap := u64(256 * 1024)
		mut hbuf := []u8{len: int(if length < chunk_cap { length } else { chunk_cap })}
		mut off := u64(0)
		for off < length {
			rem := length - off
			chunk := if rem < chunk_cap { rem } else { chunk_cap }
			unsafe {
				sys.c_memcpy(hbuf.data, voidptr(u64(ptr) + off), chunk)
			}
			h.write(hbuf[..int(chunk)])!
			off += chunk
		}
	}
	mut digest := []u8{len: 32}
	h.checksum_into(mut digest)
	mut out := [32]u8{}
	for i := 0; i < 32; i++ {
		out[i] = digest[i]
	}
	return out
}

// verify_cold_readback_sha256 fsyncs fd, drops clean page-cache pages via
// POSIX_FADV_DONTNEED, reads the full written span back through fd, and fails
// closed on short read or SHA-256 mismatch before any atomic rename.
fn verify_cold_readback_sha256(fd int, expected_len u64, expected_sha [32]u8, use_o_direct bool, label string) ! {
	if fd < 0 {
		return error('verify_cold_readback_sha256(${label}): invalid fd')
	}
	if sys.fsync(fd) != 0 {
		return error('verify_cold_readback_sha256(${label}): fsync failed (errno=${sys.last_errno()})')
	}
	if expected_len == 0 {
		return
	}
	if use_o_direct && (expected_len % u64(4096)) != 0 {
		return error('verify_cold_readback_sha256(${label}): O_DIRECT length ${expected_len} is not 4 KiB aligned')
	}
	advise_dontneed(fd, 0, i64(expected_len), label)
	chunk_cap := u64(4 * 1024 * 1024)
	alloc_sz := if expected_len < chunk_cap { expected_len } else { chunk_cap }
	mut h := sha256.new()
	mut hbuf := []u8{len: int(alloc_sz)}
	mut rbuf := voidptr(unsafe { nil })
	if use_o_direct {
		pm_rc, pm_ptr := sys.posix_memalign(u64(4096), alloc_sz)
		if pm_rc != 0 || pm_ptr == unsafe { nil } {
			return error('verify_cold_readback_sha256(${label}): posix_memalign failed (${alloc_sz} B)')
		}
		rbuf = pm_ptr
	}
	defer {
		if rbuf != unsafe { nil } {
			sys.c_free(rbuf)
		}
	}
	mut off := u64(0)
	for off < expected_len {
		rem := expected_len - off
		chunk := if rem < alloc_sz { rem } else { alloc_sz }
		if use_o_direct {
			nr := pread_all(fd, rbuf, int(chunk), off)
			if nr != int(chunk) {
				return error('verify_cold_readback_sha256(${label}): short O_DIRECT readback at ${off} (${nr}/${chunk})')
			}
			unsafe {
				sys.c_memcpy(hbuf.data, rbuf, chunk)
			}
		} else {
			nr := pread_all(fd, hbuf.data, int(chunk), off)
			if nr != int(chunk) {
				return error('verify_cold_readback_sha256(${label}): short readback at ${off} (${nr}/${chunk})')
			}
		}
		h.write(hbuf[..int(chunk)]) or {
			return error('verify_cold_readback_sha256(${label}): sha256 update failed at ${off}: ${err}')
		}
		off += chunk
	}
	mut digest := []u8{len: 32}
	h.checksum_into(mut digest)
	mut got_sha := [32]u8{}
	for i := 0; i < 32; i++ {
		got_sha[i] = digest[i]
	}
	if !sha256_equal(got_sha, expected_sha) {
		return error('verify_cold_readback_sha256(${label}): cold readback SHA-256 mismatch')
	}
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

// crc32c computes the Castagnoli CRC32C checksum (polynomial 0x82f63b78),
// using compile-time gated HW instructions (SSE4.2 / ARM CRC32) with canonical
// pure-V slicing-by-8 fallback in sys.crc32c_ptr.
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
		return sys.crc32c_hw(ptr, u64(length))
	}
	return sys.crc32c_ptr(ptr, length)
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
	range_cache_hits          u64
	range_cache_bytes         u64
	range_cache_invalidations u64
	range_cache_displacements u64
	anchor_spills_drained     u64
	aead_enabled              bool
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
	fd_pool               BoundedSegFdPool = new_bounded_seg_fd_pool(default_seg_fd_pool_cap)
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
	gen_pin               SessionGenerationPin
	admit_after           int = 2
	admission_hits        map[u64]u32
	branch_anchors        map[u64]bool
	admission_admitted    u64
	admission_rejected    u64
	branch_anchor_admits  u64
	io_uring_reads        u64
	io_uring_fallbacks    u64
	echo_stats            EchoPrefetchStats
	range_cache_active        bool
	range_cache               RangeReadCache = new_range_read_cache(RangeCacheConfig{})
	range_cache_invalidations u64
	range_cache_displacements u64
	anchor_spills_drained     u64
	prefetch_ring         DiskPrefetchRing = new_disk_prefetch_ring(4)
	uring                 PersistentIoUring
	aead                  ColdTierAeadContext
	aead_load_blocked     bool
	aligned_pool_mu       &sync.Mutex = sync.new_mutex()
	aligned_ring          AlignedRingAllocator
	aligned_pool          []AlignedBounceBuf
	io_prio_mu            &sync.Mutex = sync.new_mutex()
	index_persist_mu      &sync.Mutex = sync.new_mutex()
	mu                    &sync.RwMutex = sync.new_rwmutex()
}

pub struct DiskTierConfig {
pub:
	dir             string
	max_mb          int
	enable_o_direct bool
	key_hex         string
}

struct DiskTierEnvState {
mut:
	mu      sync.Mutex
	key_hex string
}

const disk_tier_env_state = &DiskTierEnvState{}

fn disk_tier_env_state_ref() &DiskTierEnvState {
	return unsafe { disk_tier_env_state }
}

fn decode_cold_tier_key_hex(key_hex string) ![]u8 {
	mut raw := hex.decode(key_hex) or { return error('invalid cold-tier key_hex encoding') }
	if raw.len != cold_aead_key_len {
		shred_bytes(mut raw)
		return error('invalid cold-tier key_hex length')
	}
	return raw
}

// set_cold_tier_key_hex validates and sets the startup-only cold-tier AEAD key
// before DiskTier instances are constructed; empty clears it.
pub fn set_cold_tier_key_hex(key_hex string) {
	trimmed := key_hex.trim_space()
	if trimmed.len > 0 {
		mut decoded := decode_cold_tier_key_hex(trimmed) or { panic('DiskTier: ${err.msg()}') }
		shred_bytes(mut decoded)
	}
	mut st := disk_tier_env_state_ref()
	st.mu.@lock()
	st.key_hex = trimmed
	st.mu.unlock()
}

fn current_cold_tier_key_hex() string {
	st := disk_tier_env_state_ref()
	st.mu.@lock()
	k := st.key_hex
	st.mu.unlock()
	return k
}

pub fn new_disk_tier(dir string, max_mb int) DiskTier {
	return new_disk_tier_with_o_direct(dir, max_mb, false)
}

pub fn new_disk_tier_with_o_direct(dir string, max_mb int, enable_o_direct bool) DiskTier {
	return new_disk_tier_with_config(DiskTierConfig{
		dir:             dir
		max_mb:          max_mb
		enable_o_direct: enable_o_direct
		key_hex:         current_cold_tier_key_hex()
	})
}

pub fn new_disk_tier_with_config(cfg DiskTierConfig) DiskTier {
	dir := cfg.dir
	max_mb := cfg.max_mb
	enable_o_direct := cfg.enable_o_direct
	if dir.len > 0 {
		checked_mkdir_all(dir, 'disk_tier_init')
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
		fd_pool:               new_bounded_seg_fd_pool(default_seg_fd_pool_cap)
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
	key_hex := cfg.key_hex.trim_space()
	if key_hex.len > 0 {
		mut key_bytes := decode_cold_tier_key_hex(key_hex) or { panic('DiskTier: ${err.msg()}') }
		mut gen_state := read_index_gen_sidecar(dir) or {
			eprintln('[disk_tier] ERROR: invalid index.gen sidecar in ${dir}: ${err}; blocking AEAD')
			dt.aead_load_blocked = true
			DiskTierGenSidecar{}
		}
		mut next_gen := u64(1)
		if !dt.aead_load_blocked {
			if gen_state.boot_gen == ~u64(0) {
				eprintln('[disk_tier] ERROR: index.gen exhausted in ${dir}; key rotation required')
				dt.aead_load_blocked = true
			} else {
				next_gen = gen_state.boot_gen + 1
				write_index_gen_sidecar(dir, next_gen, gen_state.committed_gen) or {
					eprintln('[disk_tier] ERROR: failed to persist bumped index.gen in ${dir}: ${err}; blocking AEAD')
					dt.aead_load_blocked = true
				}
			}
		}
		dt.aead = new_cold_tier_aead_context(key_bytes, dt.namespace_hash, next_gen) or {
			shred_bytes(mut key_bytes)
			panic('DiskTier: invalid cold-tier key_hex length')
		}
		shred_bytes(mut key_bytes)
		if gen_state.committed_gen > 0 {
			dt.aead.read_generation = gen_state.committed_gen
		}
		persisted_epoch := read_index_epoch_sidecar(dir) or {
			eprintln('[disk_tier] ERROR: invalid index.epoch sidecar in ${dir}: ${err}; blocking AEAD index load')
			dt.aead_load_blocked = true
			u64(0)
		}
		dt.aead.aead_load_blocked = dt.aead_load_blocked
		dt.aead.min_valid_epoch = persisted_epoch
		dt.aead.write_epoch = persisted_epoch
	}
	if max_mb > 0 {
		max_b := u64(max_mb) * 1024 * 1024
		rc_cap := if max_b / 4 < u64(4 * 1024 * 1024) {
			if max_b / 4 > 0 { max_b / 4 } else { u64(64 * 1024) }
		} else {
			u64(4 * 1024 * 1024)
		}
		dt.range_cache = new_range_read_cache(RangeCacheConfig{
			max_total_bytes:            rc_cap
			max_spans_per_key:          256
			max_staleness_displacement: 1024
		})
		dt.range_cache_active = !enable_o_direct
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
	pm_rc, abuf := sys.posix_memalign(u64(4096), u64(aligned_need))
	if pm_rc == 0 && abuf != unsafe { nil } {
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
	sys.c_free(ptr)
}

fn (mut dt DiskTier) clear_aligned_pool() {
	dt.uring.q_mu.@lock()
	has_q_abufs := dt.uring.quarantined_abufs.len > 0 || dt.uring.reserved_q > 0
	dt.uring.q_mu.unlock()
	dt.aligned_pool_mu.@lock()
	if has_q_abufs {
		eprintln('[disk_tier] WARN: keeping aligned ring mapped due to quarantined or in-flight reserved DMA buffers')
	} else {
		dt.aligned_ring.clear()
	}
	for b in dt.aligned_pool {
		if b.ptr != unsafe { nil } {
			sys.c_free(b.ptr)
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
	checked_mkdir_all(dt.dir, 'disk_tier_lock')
	lock_path := os.join_path(dt.dir, '.lock')
	fd := sys.open_mode(lock_path, sys.o_rdwr | sys.o_creat | disk_open_safe_flags, u32(0o600))
	if fd < 0 {
		return error('failed to open DiskTier lock file ${lock_path} (errno=${sys.last_errno()})')
	}
	rc := sys.flock(fd, disk_lock_ex | disk_lock_nb)
	if rc != 0 {
		flock_err := sys.last_errno()
		if sys.close(fd) != 0 {
			eprintln('[disk_tier] WARN: close failed on lock fd ${lock_path} (errno=${sys.last_errno()})')
		}
		if flock_err == sys.ewouldblock || flock_err == sys.eagain {
			return false
		}
		return error('flock failed on ${lock_path} (errno=${flock_err})')
	}
	dt.lock_fd = fd
	if dt.namespace_hash != 0 {
		active_gen := 'gen_${dt.namespace_hash:016x}'
		dt.update_generation_pin_locked(active_gen)
		_ = gc_stale_generations(dt.dir, active_gen) or {
			eprintln('[disk_tier] WARN: stale gen GC failed in ${dt.dir}: ${err}')
			0
		}
	}
	return true
}

fn (mut dt DiskTier) update_generation_pin_locked(gen_name string) {
	if dt.dir.len == 0 || !os.is_dir(dt.dir) || !is_safe_generation_name(gen_name) {
		return
	}
	if !dt.gen_pin.released && dt.gen_pin.gen_name == gen_name && dt.gen_pin.pin_path.len > 0 {
		return
	}
	new_pin := acquire_session_generation_pin(dt.dir, gen_name) or {
		eprintln('[disk_tier] WARN: failed to acquire session generation pin ${gen_name} in ${dt.dir}: ${err}')
		return
	}
	mut old_pin := dt.gen_pin
	dt.gen_pin = new_pin
	if !old_pin.released && old_pin.pin_path.len > 0 {
		old_pin.release() or {
			eprintln('[disk_tier] WARN: failed to release previous session generation pin ${old_pin.gen_name}: ${err}')
		}
	}
}

pub fn (mut dt DiskTier) release_process_lock() {
	dt.mu.@lock()
	defer {
		dt.mu.unlock()
	}
	if !dt.gen_pin.released && dt.gen_pin.pin_path.len > 0 {
		dt.gen_pin.release() or {
			eprintln('[disk_tier] WARN: failed to release session generation pin ${dt.gen_pin.gen_name}: ${err}')
		}
	}
	if dt.lock_fd >= 0 {
		sys.flock(dt.lock_fd, disk_lock_un)
		sys.close(dt.lock_fd)
		dt.lock_fd = -1
	}
	dt.uring.close()
	dt.prefetch_ring.close()
	dt.clear_aligned_pool()
	dt.aead.close()
	if dt.range_cache_active {
		dt.range_cache = new_range_read_cache(RangeCacheConfig{
			max_total_bytes:            dt.range_cache.max_total_bytes
			max_spans_per_key:          dt.range_cache.max_spans_per_key
			max_staleness_displacement: dt.range_cache.max_staleness_displacement
		})
	}
}

pub fn (mut dt DiskTier) set_namespace_hash(h u64) {
	dt.mu.@lock()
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
		active_gen := 'gen_${h:016x}'
		dt.update_generation_pin_locked(active_gen)
		dir_copy := dt.dir
		dt.mu.unlock()
		dt.persist_index_serialized() or {
			eprintln('[disk_tier] set_namespace_hash persist_index failed: ${err}')
		}
		_ = gc_stale_generations(dir_copy, active_gen) or {
			eprintln('[disk_tier] WARN: stale gen GC failed in ${dir_copy}: ${err}')
			0
		}
		return
	}
	dt.namespace_hash = h
	if h != 0 && dt.dir.len > 0 && os.is_dir(dt.dir) {
		dt.update_generation_pin_locked('gen_${h:016x}')
	}
	dt.mu.unlock()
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
	tmp_path := unique_temp_path(idx_path)
	mut fd := sys.open_mode(tmp_path, sys.o_wronly | sys.o_creat | sys.o_excl | disk_open_safe_flags,
		u32(0o600))
	if fd < 0 {
		os.mkdir_all(path)!
		fd = sys.open_mode(tmp_path, sys.o_wronly | sys.o_creat | sys.o_excl | disk_open_safe_flags,
			u32(0o600))
		if fd < 0 {
			return error('failed to open DiskTier index tmp ${tmp_path} (errno=${sys.last_errno()})')
		}
	}
	written := pwrite_all(fd, data.data, data.len, 0)
	if written != data.len {
		if sys.close(fd) != 0 {
			eprintln('[disk_tier] WARN: close failed on index tmp ${tmp_path} (errno=${sys.last_errno()})')
		}
		remove_tmp_checked(tmp_path, 'disk_tier_index_tmp')
		return error('short write on DiskTier index tmp ${tmp_path}: ${written}/${data.len}')
	}
	advise_dontneed(fd, 0, i64(data.len), 'disk_tier_index_tmp')
	fsync_rc := sys.fsync(fd)
	fsync_err := if fsync_rc != 0 { sys.last_errno() } else { 0 }
	close_rc := sys.close(fd)
	close_err := if close_rc != 0 { sys.last_errno() } else { 0 }
	if fsync_rc != 0 {
		remove_tmp_checked(tmp_path, 'disk_tier_index_tmp')
		return error('fsync failed on DiskTier index tmp ${tmp_path} (errno=${fsync_err})')
	}
	if close_rc != 0 {
		remove_tmp_checked(tmp_path, 'disk_tier_index_tmp')
		return error('close failed on DiskTier index tmp ${tmp_path} (errno=${close_err})')
	}
	os.mv(tmp_path, idx_path) or {
		remove_tmp_checked(tmp_path, 'disk_tier_index_tmp')
		return error('rename failed on DiskTier index ${tmp_path} -> ${idx_path}: ${err}')
	}
	fsync_parent_dir(path)!
}

fn (mut dt DiskTier) persist_index_locked() ! {
	if dt.dir.len == 0 {
		return
	}
	mut buf := dt.snapshot_index_bytes_locked()
	if dt.aead.enabled {
		if dt.aead_load_blocked || dt.aead.aead_load_blocked {
			return error('DiskTier AEAD persist refused: aead_load_blocked is set')
		}
		defer {
			shred_bytes(mut buf)
		}
		if buf.len + cold_obj_envelope_overhead > idx_page_max_payload {
			return error('DiskTier AEAD index snapshot ${buf.len} B exceeds single idx_page limit ${idx_page_max_payload - cold_obj_envelope_overhead} B; refusing plaintext fallback')
		}
		page := encode_idx_page(mut dt.aead, 'disk_tier', 0, buf)!
		write_index_bytes_unlocked(dt.dir, page)!
		write_index_epoch_sidecar(dt.dir, dt.aead.write_epoch)!
		write_index_gen_sidecar(dt.dir, dt.aead.generation, dt.aead.generation)!
		dt.aead.read_generation = dt.aead.generation
		dt.aead.min_valid_epoch = dt.aead.write_epoch
		return
	}
	write_index_bytes_unlocked(dt.dir, buf)!
}

fn (mut dt DiskTier) load_index_locked() {
	if dt.dir.len == 0 {
		return
	}
	if dt.aead_load_blocked {
		eprintln('[disk_tier] ERROR: refusing to load index in ${dt.dir} because index.epoch sidecar is invalid')
		return
	}
	idx_path := os.join_path(dt.dir, disk_tier_index_file)
	if !os.exists(idx_path) {
		return
	}
	raw_buf := read_bytes_safe_nofollow(idx_path) or {
		eprintln('[disk_tier] WARN: failed to safely read index ${idx_path}: ${err}')
		return
	}
	mut buf := raw_buf.clone()
	mut shred_buf_on_exit := false
	defer {
		if shred_buf_on_exit {
			shred_bytes(mut buf)
		}
	}
	if dt.aead.enabled {
		if buf.len != idx_page_bytes || buf[0..8].bytestr() != idx_page_magic {
			eprintln('[disk_tier] ERROR: refusing plaintext/unframed index ${idx_path} while AEAD is enabled')
			return
		}
		epoch, decoded := decode_idx_page(&dt.aead, 'disk_tier', 0, buf) or {
			eprintln('[disk_tier] ERROR: failed to decode encrypted idx_page ${idx_path}: ${err}')
			return
		}
		if epoch > dt.aead.min_valid_epoch {
			dt.aead.min_valid_epoch = epoch
		}
		if epoch > dt.aead.write_epoch {
			dt.aead.write_epoch = epoch
		}
		buf = decoded.clone()
		shred_buf_on_exit = true
	} else if buf.len == idx_page_bytes && buf[0..8].bytestr() == idx_page_magic {
		epoch, decoded := decode_idx_page(&dt.aead, 'disk_tier', 0, buf) or {
			eprintln('[disk_tier] WARN: failed to decode idx_page ${idx_path}: ${err}')
			return
		}
		dt.aead.min_valid_epoch = epoch
		dt.aead.write_epoch = epoch
		buf = decoded.clone()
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
		body := buf[..body_len].clone()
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
	seg_path := dt.segment_path(seg_id)
	if valid_fd := dt.fd_pool.get_validated(seg_id, seg_path) {
		dt.seg_fds[seg_id] = valid_fd
		return valid_fd
	}
	dt.seg_fds.delete(seg_id)
	mut fd := -1
	mut open_err := 0
	if dt.use_o_direct {
		fd = sys.open_mode(seg_path, sys.o_rdwr | sys.o_creat | disk_open_safe_flags | disk_o_direct,
			u32(0o600))
		if fd < 0 {
			open_err = sys.last_errno()
		}
		if fd < 0 && (open_err == sys.emfile || open_err == sys.enfile) {
			ev_sid := dt.fd_pool.evict_lru_one(dt.in_flight_reads)
			if ev_sid >= 0 {
				dt.seg_fds.delete(ev_sid)
			}
			fd = sys.open_mode(seg_path,
				sys.o_rdwr | sys.o_creat | disk_open_safe_flags | disk_o_direct, u32(0o600))
			open_err = if fd < 0 { sys.last_errno() } else { 0 }
		}
		if fd < 0 && open_err == sys.enoent {
			checked_mkdir_all(dt.dir, 'disk_tier_segment')
			fd = sys.open_mode(seg_path,
				sys.o_rdwr | sys.o_creat | disk_open_safe_flags | disk_o_direct, u32(0o600))
			open_err = if fd < 0 { sys.last_errno() } else { 0 }
		}
		if fd < 0 && (open_err == sys.einval || open_err == sys.eopnotsupp) {
			// Auto-fallback to buffered + POSIX_FADV_DONTNEED when filesystem rejects O_DIRECT.
			dt.use_o_direct = false
			dt.o_direct_fallback = true
		} else if fd < 0 {
			return error('failed to open DiskTier segment ${seg_path} (errno=${open_err})')
		}
	}
	if fd < 0 {
		fd = sys.open_mode(seg_path, sys.o_rdwr | sys.o_creat | disk_open_safe_flags, u32(0o600))
		open_err = if fd < 0 { sys.last_errno() } else { 0 }
		if fd < 0 && (open_err == sys.emfile || open_err == sys.enfile) {
			ev_sid := dt.fd_pool.evict_lru_one(dt.in_flight_reads)
			if ev_sid >= 0 {
				dt.seg_fds.delete(ev_sid)
			}
			fd = sys.open_mode(seg_path, sys.o_rdwr | sys.o_creat | disk_open_safe_flags,
				u32(0o600))
			open_err = if fd < 0 { sys.last_errno() } else { 0 }
		}
		if fd < 0 && open_err == sys.enoent {
			checked_mkdir_all(dt.dir, 'disk_tier_segment')
			fd = sys.open_mode(seg_path, sys.o_rdwr | sys.o_creat | disk_open_safe_flags,
				u32(0o600))
			open_err = if fd < 0 { sys.last_errno() } else { 0 }
		}
		if fd < 0 {
			return error('failed to open DiskTier segment ${seg_path} (errno=${open_err})')
		}
	}
	dev, ino := stat_fd_identity(fd) or {
		if sys.close(fd) != 0 {
			eprintln('[disk_tier] WARN: close failed after stat_fd_identity error on ${seg_path} (errno=${sys.last_errno()})')
		}
		return err
	}
	evicted := dt.fd_pool.insert(seg_id, fd, dev, ino, dt.in_flight_reads)
	for esid in evicted {
		dt.seg_fds.delete(esid)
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
		dt.fd_pool.remove_without_close(seg_id)
		if dfd >= 0 {
			if sys.close(dfd) != 0 {
				eprintln('[disk_tier] WARN: deferred close failed for seg ${seg_id} (errno=${sys.last_errno()})')
			}
		}
		dt.deferred_close_fds.delete(seg_id)
	}
	if upath := dt.deferred_unlink_paths[seg_id] {
		if os.is_file(upath) {
			remove_tmp_checked(upath, 'deferred_segment_unlink')
		}
		dt.deferred_unlink_paths.delete(seg_id)
	}
}

pub fn (mut dt DiskTier) close_all() {
	dt.index_persist_mu.@lock()
	defer {
		dt.index_persist_mu.unlock()
	}
	dt.mu.@lock()
	defer {
		dt.mu.unlock()
	}
	if dt.dir.len > 0 && dt.page_index.len > 0 && os.is_dir(dt.dir) {
		dt.persist_index_locked() or {
			eprintln('[disk_tier] WARN: close_all persist_index_locked failed: ${err}')
		}
	}
	for seg_id, fd in dt.seg_fds {
		if fd < 0 {
			continue
		}
		if (dt.in_flight_reads[seg_id] or { 0 }) > 0 {
			dt.deferred_close_fds[seg_id] = fd
		} else {
			sys.close(fd)
		}
	}
	dt.seg_fds = map[int]int{}
	dt.fd_pool.clear_unlocked()
	if !dt.gen_pin.released && dt.gen_pin.pin_path.len > 0 {
		dt.gen_pin.release() or {
			eprintln('[disk_tier] WARN: failed to release session generation pin ${dt.gen_pin.gen_name}: ${err}')
		}
	}
	if dt.lock_fd >= 0 {
		sys.flock(dt.lock_fd, disk_lock_un)
		sys.close(dt.lock_fd)
		dt.lock_fd = -1
	}
	dt.uring.close()
	dt.prefetch_ring.close()
	dt.clear_aligned_pool()
	dt.aead.close()
	if dt.range_cache_active {
		dt.range_cache = new_range_read_cache(RangeCacheConfig{
			max_total_bytes:            dt.range_cache.max_total_bytes
			max_spans_per_key:          dt.range_cache.max_spans_per_key
			max_staleness_displacement: dt.range_cache.max_staleness_displacement
		})
	}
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

