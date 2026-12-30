module infra

import os
import sync.stdatomic
import sys

pub const scratch_pool_buckets = 32
pub const scratch_pool_max_bucket = 28 // <= 256 MiB, prevents bucket-31 int(2^31) overflow
pub const scratch_pool_max_per_bucket = 8
pub const scratch_pool_large_bucket_cap = 2
pub const scratch_pool_max_retained_bytes = u64(512) * 1024 * 1024
pub const counter_slot_bytes = 64
pub const counter_label_max_len = 48

// ============================================================================
// 1. Cross-Process PCI-Bus-ID-Keyed GPU Budget Ledger with OFD Lease Locking
// ============================================================================

// GrantKey uniquely identifies an in-flight allocation grant by filesystem
// device and inode so pending reservations stay separate from resident charges.
pub struct GrantKey {
pub:
	dev u64
	ino u64
}

pub fn (k GrantKey) str() string {
	return '${k.dev}:${k.ino}'
}

// PoolBudgetEntry tracks resident (charged) and in-flight (pending) VRAM bytes
// for one tenant pool slot in the shared GPU budget ledger.
pub struct PoolBudgetEntry {
pub mut:
	pool_id       int
	charged_bytes u64
	pending_bytes u64
	active        bool
}

// GpuBudgetLedger coordinates cross-process physical VRAM budgets keyed by
// physical PCI bus ID (immune to device-index remapping) using kernel-backed
// byte-range OFD locks that auto-release on process crash.
pub struct GpuBudgetLedger {
pub:
	pci_bus_id         string
	sanitized_pci      string
	lock_path          string
	total_budget_bytes u64
pub mut:
	pools            []PoolBudgetEntry
	pending_grants   map[string]u64
	lock_fd          int
	calibration_held bool
}

// sanitize_pci_bus_id normalizes a PCI bus identifier (e.g. "0000:01:00.0")
// into a filesystem-safe lowercase token for cross-process lock paths.
pub fn sanitize_pci_bus_id(pci_bus_id string) string {
	trimmed := pci_bus_id.trim_space().to_lower()
	mut out := []u8{cap: trimmed.len}
	for i in 0 .. trimmed.len {
		ch := trimmed[i]
		is_alnum := (ch >= `0` && ch <= `9`) || (ch >= `a` && ch <= `z`)
		if is_alnum {
			out << ch
		} else {
			out << `_`
		}
	}
	if out.len == 0 {
		return 'unknown_pci'
	}
	return out.bytestr()
}

// gpu_budget_lock_path builds the canonical cross-process lock file path
// keyed by physical PCI bus ID.
pub fn gpu_budget_lock_path(base_dir string, pci_bus_id string) string {
	clean_dir := base_dir.trim_right('/')
	return '${clean_dir}/gpu-physical-budget-${sanitize_pci_bus_id(pci_bus_id)}.lock'
}

fn open_lock_fd(path string) !int {
	fd := sys.open_mode(path, sys.o_rdwr | sys.o_creat, u32(0o660))
	if fd < 0 {
		return error('failed to open GPU budget lock file: ${path}')
	}
	return fd
}

fn ofd_try_lock_byte(fd int, byte_offset i64) !bool {
	if sys.f_ofd_setlk != 0 {
		rc := sys.fcntl_set_lock(fd, sys.f_ofd_setlk, sys.f_wrlck, sys.seek_set, byte_offset, 1, 0)
		if rc == 0 {
			return true
		}
		err_no := sys.last_errno()
		if err_no == sys.eagain || err_no == sys.eacces {
			return false
		}
		// Fallback for kernels/filesystems without F_OFD_SETLK support.
		if err_no != sys.einval {
			return error('OFD byte lock failed at offset ${byte_offset} (errno=${err_no})')
		}
	}
	frc := sys.fcntl_set_lock(fd, sys.f_setlk, sys.f_wrlck, sys.seek_set, byte_offset, 1, 0)
	if frc == 0 {
		return true
	}
	ferr := sys.last_errno()
	if ferr == sys.eagain || ferr == sys.eacces {
		return false
	}
	return error('OFD byte lock failed at offset ${byte_offset} (errno=${ferr})')
}

fn ofd_unlock_byte(fd int, byte_offset i64) ! {
	if sys.f_ofd_setlk != 0 {
		rc := sys.fcntl_set_lock(fd, sys.f_ofd_setlk, sys.f_unlck, sys.seek_set, byte_offset, 1, 0)
		if rc == 0 {
			return
		}
		err_no := sys.last_errno()
		if err_no != sys.einval {
			return error('OFD byte unlock failed at offset ${byte_offset} (errno=${err_no})')
		}
	}
	if sys.fcntl_set_lock(fd, sys.f_setlk, sys.f_unlck, sys.seek_set, byte_offset, 1, 0) == 0 {
		return
	}
	return error('OFD byte unlock failed at offset ${byte_offset} (errno=${sys.last_errno()})')
}

// resolve_gpu_pci_bus_id_from_link resolves a DRM device link to the physical
// PCI bus id (BDF leaf) of its backing PCI device, failing closed on missing
// links, non-BDF leaves, and non-PCI device paths.
fn resolve_gpu_pci_bus_id_from_link(link string) !string {
	if link.trim_space().len == 0 || !os.exists(link) {
		return error('no DRM card0 device in sysfs: ${link}')
	}
	resolved := os.real_path(link)
	parts := resolved.trim_right('/').split('/')
	if parts.len == 0 || parts[parts.len - 1].len < 7 {
		return error('invalid PCI device path: ${resolved}')
	}
	bus_id := parts[parts.len - 1]
	if !bus_id.contains(':') {
		return error('non-PCI DRM device path: ${bus_id}')
	}
	return bus_id
}

// discover_gpu_pci_bus_id resolves the physical PCI bus id of the primary
// DRM card from the Linux sysfs device link.
pub fn discover_gpu_pci_bus_id() !string {
	return resolve_gpu_pci_bus_id_from_link('/sys/class/drm/card0/device')!
}

// new_gpu_budget_ledger initializes a PCI-bus-keyed GPU budget ledger backed
// by a POSIX OFD lock file in base_dir.
pub fn new_gpu_budget_ledger(base_dir string, pci_bus_id string, total_budget_bytes u64, max_pools int) !GpuBudgetLedger {
	if pci_bus_id.trim_space().len == 0 {
		return error('pci_bus_id must be non-empty')
	}
	if total_budget_bytes == 0 {
		return error('total_budget_bytes must be > 0')
	}
	if max_pools <= 0 || max_pools > 256 {
		return error('max_pools must be in [1, 256]')
	}
	if !os.is_dir(base_dir) {
		os.mkdir_all(base_dir)!
	}
	sanitized := sanitize_pci_bus_id(pci_bus_id)
	lock_path := gpu_budget_lock_path(base_dir, pci_bus_id)
	fd := open_lock_fd(lock_path)!
	mut pools := []PoolBudgetEntry{len: max_pools}
	for i in 0 .. max_pools {
		pools[i] = PoolBudgetEntry{
			pool_id: i
		}
	}
	return GpuBudgetLedger{
		pci_bus_id:         pci_bus_id
		sanitized_pci:      sanitized
		lock_path:          lock_path
		total_budget_bytes: total_budget_bytes
		pools:              pools
		pending_grants:     map[string]u64{}
		lock_fd:            fd
		calibration_held:   false
	}
}

// close releases the calibration lock (if held) and closes the ledger fd.
pub fn (mut l GpuBudgetLedger) close() {
	if l.lock_fd >= 0 {
		if l.calibration_held {
			ofd_unlock_byte(l.lock_fd, 0) or {
				eprintln('[gpu_budget_ledger] WARN: close() ofd_unlock_byte failed: ${err}')
			}
			l.calibration_held = false
		}
		sys.close(l.lock_fd)
		l.lock_fd = -1
	}
}

// try_acquire_calibration_lease attempts a non-blocking OFD write lock on byte 0
// to serialize cross-process budget calibration.
pub fn (mut l GpuBudgetLedger) try_acquire_calibration_lease() !bool {
	if l.lock_fd < 0 {
		return error('ledger is closed')
	}
	if l.calibration_held {
		return true
	}
	acquired := ofd_try_lock_byte(l.lock_fd, 0)!
	if acquired {
		l.calibration_held = true
	}
	return acquired
}

// release_calibration_lease unlocks byte 0 of the shared budget lock file.
pub fn (mut l GpuBudgetLedger) release_calibration_lease() ! {
	if l.lock_fd < 0 {
		return error('ledger is closed')
	}
	if !l.calibration_held {
		return
	}
	ofd_unlock_byte(l.lock_fd, 0)!
	l.calibration_held = false
}

// try_acquire_pool_lease opens a dedicated open file description and locks
// byte (1 + pool_id). Returning the fd allows the caller (or a child process)
// to hold a crash-releasing lease; closing the fd or SIGKILL releases it.
pub fn (mut l GpuBudgetLedger) try_acquire_pool_lease(pool_id int) !int {
	if pool_id < 0 || pool_id >= l.pools.len {
		return error('pool_id ${pool_id} out of range [0, ${l.pools.len})')
	}
	lease_fd := open_lock_fd(l.lock_path)!
	acquired := ofd_try_lock_byte(lease_fd, i64(1 + pool_id)) or {
		sys.close(lease_fd)
		return err
	}
	if !acquired {
		sys.close(lease_fd)
		return error('pool lease ${pool_id} is already held')
	}
	l.pools[pool_id].active = true
	return lease_fd
}

// release_pool_lease_fd closes a pool lease descriptor, immediately releasing
// its kernel OFD lock.
pub fn release_pool_lease_fd(lease_fd int) {
	if lease_fd >= 0 {
		sys.close(lease_fd)
	}
}

// is_pool_lease_alive probes byte (1 + pool_id) on a fresh OFD. If the probe
// fails with EAGAIN/EACCES, another open file description holds the lease.
pub fn (l &GpuBudgetLedger) is_pool_lease_alive(pool_id int) bool {
	if pool_id < 0 || pool_id >= l.pools.len {
		return false
	}
	probe_fd := open_lock_fd(l.lock_path) or {
		eprintln('[gpu_budget_ledger] WARN: is_pool_lease_alive(${pool_id}) open_lock_fd failed: ${err}')
		return false
	}
	defer {
		sys.close(probe_fd)
	}
	acquired := ofd_try_lock_byte(probe_fd, i64(1 + pool_id)) or {
		eprintln('[gpu_budget_ledger] WARN: is_pool_lease_alive(${pool_id}) ofd_try_lock_byte failed: ${err}')
		return false
	}
	if acquired {
		ofd_unlock_byte(probe_fd, i64(1 + pool_id)) or {
			eprintln('[gpu_budget_ledger] WARN: is_pool_lease_alive(${pool_id}) ofd_unlock_byte failed: ${err}')
		}
		return false
	}
	return true
}

// used_bytes returns total resident (charged) plus in-flight (pending) bytes.
pub fn (l &GpuBudgetLedger) used_bytes() u64 {
	mut total := u64(0)
	for p in l.pools {
		total += p.charged_bytes + p.pending_bytes
	}
	return total
}

// available_bytes returns remaining unallocated budget capacity.
pub fn (l &GpuBudgetLedger) available_bytes() u64 {
	used := l.used_bytes()
	if used >= l.total_budget_bytes {
		return 0
	}
	return l.total_budget_bytes - used
}

fn grant_map_key(pool_id int, grant_key GrantKey) string {
	return '${pool_id}:${grant_key.dev}:${grant_key.ino}'
}

// begin_pending_grant reserves bytes in the pending ledger before executing
// out-of-lock GPU allocations so the cross-process lock is never held during
// driver calls.
pub fn (mut l GpuBudgetLedger) begin_pending_grant(pool_id int, grant_key GrantKey, bytes u64) ! {
	if pool_id < 0 || pool_id >= l.pools.len {
		return error('pool_id ${pool_id} out of range')
	}
	if !l.pools[pool_id].active {
		return error('pool ${pool_id} is not active')
	}
	if bytes == 0 {
		return error('grant bytes must be > 0')
	}
	gkey := grant_map_key(pool_id, grant_key)
	if gkey in l.pending_grants {
		return error('duplicate pending grant ${gkey}')
	}
	if bytes > l.available_bytes() {
		return error('insufficient GPU budget: requested ${bytes}, available ${l.available_bytes()}')
	}
	l.pending_grants[gkey] = bytes
	l.pools[pool_id].pending_bytes += bytes
}

// commit_pending_grant promotes an in-flight grant into resident charged_bytes.
pub fn (mut l GpuBudgetLedger) commit_pending_grant(pool_id int, grant_key GrantKey) ! {
	if pool_id < 0 || pool_id >= l.pools.len {
		return error('pool_id ${pool_id} out of range')
	}
	gkey := grant_map_key(pool_id, grant_key)
	if gkey !in l.pending_grants {
		return error('pending grant not found: ${gkey}')
	}
	bytes := l.pending_grants[gkey]
	l.pending_grants.delete(gkey)
	if l.pools[pool_id].pending_bytes >= bytes {
		l.pools[pool_id].pending_bytes -= bytes
	} else {
		l.pools[pool_id].pending_bytes = 0
	}
	l.pools[pool_id].charged_bytes += bytes
}

// abort_pending_grant cancels an in-flight grant without charging resident bytes.
pub fn (mut l GpuBudgetLedger) abort_pending_grant(pool_id int, grant_key GrantKey) ! {
	if pool_id < 0 || pool_id >= l.pools.len {
		return error('pool_id ${pool_id} out of range')
	}
	gkey := grant_map_key(pool_id, grant_key)
	if gkey !in l.pending_grants {
		return error('pending grant not found: ${gkey}')
	}
	bytes := l.pending_grants[gkey]
	l.pending_grants.delete(gkey)
	if l.pools[pool_id].pending_bytes >= bytes {
		l.pools[pool_id].pending_bytes -= bytes
	} else {
		l.pools[pool_id].pending_bytes = 0
	}
}

// release_charged decrements resident charged bytes for a pool.
pub fn (mut l GpuBudgetLedger) release_charged(pool_id int, bytes u64) ! {
	if pool_id < 0 || pool_id >= l.pools.len {
		return error('pool_id ${pool_id} out of range')
	}
	if bytes > l.pools[pool_id].charged_bytes {
		return error('cannot release ${bytes} > charged ${l.pools[pool_id].charged_bytes}')
	}
	l.pools[pool_id].charged_bytes -= bytes
}

// recalibrate_reclaim_orphans acquires the calibration lease, probes every
// active pool's OFD lease, and immediately reclaims charged + pending bytes
// belonging to crashed/exited pools.
pub fn (mut l GpuBudgetLedger) recalibrate_reclaim_orphans() !u64 {
	acquired := l.try_acquire_calibration_lease()!
	if !acquired {
		return error('calibration lease held by another process')
	}
	defer {
		l.release_calibration_lease() or {
			eprintln('[gpu_budget_ledger] WARN: recalibrate_reclaim_orphans release_calibration_lease failed: ${err}')
		}
	}
	mut reclaimed := u64(0)
	for i in 0 .. l.pools.len {
		if !l.pools[i].active {
			continue
		}
		if !l.is_pool_lease_alive(i) {
			reclaimed += l.pools[i].charged_bytes + l.pools[i].pending_bytes
			l.pools[i].charged_bytes = 0
			l.pools[i].pending_bytes = 0
			l.pools[i].active = false
			prefix := '${i}:'
			mut to_del := []string{}
			for k, _ in l.pending_grants {
				if k.starts_with(prefix) {
					to_del << k
				}
			}
			for k in to_del {
				l.pending_grants.delete(k)
			}
		}
	}
	return reclaimed
}

// ============================================================================
// 2. Sparse-Attention Block-Ranking Bypass Gate & 32-Bucket Scratch Pool
// ============================================================================

// SparseBlockGateDecision captures whether sparse block top-K ranking is
// required or can be bypassed in favor of dense attention over all blocks.
pub struct SparseBlockGateDecision {
pub:
	requires_block_ranking   bool
	total_blocks             int
	block_budget             int
	query_heads              int
	allocate_ranking_scratch bool
	update_k_cache           bool
}

// evaluate_sparse_block_gate evaluates (prefix + suffix) / C <= block_budget.
// When false (short/medium context), top-K ranking and query scratch are
// bypassed while K-block cache updates stay enabled for future context growth.
pub fn evaluate_sparse_block_gate(prefix_tokens int, suffix_tokens int, compression_ratio int, token_budget int, num_query_heads int) !SparseBlockGateDecision {
	if compression_ratio <= 0 {
		return error('compression_ratio must be > 0')
	}
	if prefix_tokens < 0 || suffix_tokens < 0 || token_budget < 0 || num_query_heads < 0 {
		return error('gate parameters must be non-negative')
	}
	block_budget := token_budget / compression_ratio
	total_blocks := (prefix_tokens + suffix_tokens) / compression_ratio
	requires_ranking := total_blocks > block_budget
	if !requires_ranking {
		return SparseBlockGateDecision{
			requires_block_ranking:   false
			total_blocks:             total_blocks
			block_budget:             block_budget
			query_heads:              0
			allocate_ranking_scratch: false
			update_k_cache:           true
		}
	}
	return SparseBlockGateDecision{
		requires_block_ranking:   true
		total_blocks:             total_blocks
		block_budget:             block_budget
		query_heads:              num_query_heads
		allocate_ranking_scratch: true
		update_k_cache:           true
	}
}

// scratch_pool_bucket_index computes bit_width(size - 1) in [0, 31] so that
// 2^bucket >= size is the smallest power-of-two size class holding size bytes.
pub fn scratch_pool_bucket_index(size u32) int {
	if size <= 1 {
		return 0
	}
	mut v := size - 1
	mut width := 0
	for v > 0 {
		v >>= 1
		width++
	}
	if width > scratch_pool_max_bucket {
		return scratch_pool_max_bucket
	}
	return width
}

// scratch_pool_bucket_capacity returns 2^bucket bytes for bucket in [0, scratch_pool_max_bucket].
pub fn scratch_pool_bucket_capacity(bucket int) u64 {
	if bucket < 0 || bucket > scratch_pool_max_bucket {
		return 0
	}
	return u64(1) << u64(bucket)
}

// ScratchBufferHandle is a borrowed power-of-two scratch buffer leased from
// PowerOfTwoScratchPool.
pub struct ScratchBufferHandle {
pub:
	bucket   int
	capacity u64
pub mut:
	data   []u8
	active bool
}

// PowerOfTwoScratchPool maintains segregated power-of-two free lists (capped at
// bucket 28 / 256 MiB and a global retained-byte budget) for O(1) reuse.
pub struct PowerOfTwoScratchPool {
pub mut:
	free_lists         [32][][]u8
	retained_bytes     u64
	max_retained_bytes u64 = scratch_pool_max_retained_bytes
	alloc_hits         u64
	alloc_misses       u64
	returns            u64
}

// new_power_of_two_scratch_pool creates an empty 32-bucket scratch pool.
pub fn new_power_of_two_scratch_pool() PowerOfTwoScratchPool {
	return PowerOfTwoScratchPool{}
}

// acquire pops an existing buffer from bucket bit_width(min_bytes - 1) in O(1)
// or allocates a fresh power-of-two buffer on miss. Requests exceeding 2^28 bytes
// bypass pooling to prevent signed-int overflow and unbounded retention.
pub fn (mut p PowerOfTwoScratchPool) acquire(min_bytes u32) ScratchBufferHandle {
	max_pooled := scratch_pool_bucket_capacity(scratch_pool_max_bucket)
	if u64(min_bytes) > max_pooled {
		p.alloc_misses++
		if u64(min_bytes) > u64(max_i32) {
			return ScratchBufferHandle{
				bucket:   -1
				capacity: 0
				active:   false
			}
		}
		exact := u64(min_bytes)
		return ScratchBufferHandle{
			bucket:   -1
			capacity: exact
			data:     []u8{len: int(exact)}
			active:   true
		}
	}
	b := scratch_pool_bucket_index(min_bytes)
	cap_bytes := scratch_pool_bucket_capacity(b)
	if p.free_lists[b].len > 0 {
		buf := p.free_lists[b].pop()
		p.retained_bytes = if p.retained_bytes >= cap_bytes {
			p.retained_bytes - cap_bytes
		} else {
			u64(0)
		}
		p.alloc_hits++
		return ScratchBufferHandle{
			bucket:   b
			capacity: cap_bytes
			data:     buf
			active:   true
		}
	}
	p.alloc_misses++
	return ScratchBufferHandle{
		bucket:   b
		capacity: cap_bytes
		data:     []u8{len: int(cap_bytes)}
		active:   true
	}
}

// release returns a leased buffer handle to its size-class bucket in O(1),
// dropping buffers beyond the per-bucket cap or global retained-byte budget.
// Double-release is a safe no-op.
pub fn (mut p PowerOfTwoScratchPool) release(mut h ScratchBufferHandle) {
	if !h.active {
		return
	}
	if h.bucket >= 0 && h.bucket <= scratch_pool_max_bucket && u64(h.data.len) == h.capacity {
		limit := if h.capacity >= u64(1 << 20) {
			scratch_pool_large_bucket_cap
		} else {
			scratch_pool_max_per_bucket
		}
		eff_budget := if p.max_retained_bytes > 0 {
			p.max_retained_bytes
		} else {
			scratch_pool_max_retained_bytes
		}
		if p.free_lists[h.bucket].len < limit && p.retained_bytes <= eff_budget
			&& h.capacity <= eff_budget - p.retained_bytes {
			p.free_lists[h.bucket] << h.data
			p.retained_bytes += h.capacity
		} else {
			h.data = []u8{}
		}
		p.returns++
	} else {
		h.data = []u8{}
	}
	h.active = false
}

// evict_for_pressure releases all cached free-list buffers across all buckets.
pub fn (mut p PowerOfTwoScratchPool) evict_for_pressure() int {
	mut evicted := 0
	for b := scratch_pool_buckets - 1; b >= 0; b-- {
		if p.free_lists[b].len > 0 {
			evicted += p.free_lists[b].len
			p.free_lists[b] = [][]u8{}
		}
	}
	p.retained_bytes = 0
	return evicted
}

// free_count returns the number of cached buffers available in bucket.
pub fn (p &PowerOfTwoScratchPool) free_count(bucket int) int {
	if bucket < 0 || bucket >= scratch_pool_buckets {
		return 0
	}
	return p.free_lists[bucket].len
}

// ============================================================================
// 3. Zero-Copy Archived Accessor Contract & Lock-Free Relaxed CountersTable
// ============================================================================

// ZeroCopySliceView validates alignment and bounds in-place over an underlying
// byte buffer and provides zero-copy, zero-allocation typed reads.
pub struct ZeroCopySliceView {
pub:
	base      &u8 = unsafe { nil }
	offset    u64
	len       u64
	alignment u64
}

// new_zero_copy_slice_view validates power-of-two alignment, slice bounds, and
// pointer alignment before returning a borrowed view into buf.
pub fn new_zero_copy_slice_view(buf []u8, offset u64, len u64, alignment u64) !ZeroCopySliceView {
	if alignment == 0 || (alignment & (alignment - 1)) != 0 {
		return error('alignment must be a positive power of two')
	}
	if offset > u64(buf.len) || len > u64(buf.len) - offset {
		return error('slice [${offset}..${offset + len}) exceeds buffer length ${buf.len}')
	}
	if offset % alignment != 0 {
		return error('offset ${offset} is not aligned to ${alignment}')
	}
	if len > 0 {
		addr := u64(buf.data) + offset
		if addr % alignment != 0 {
			return error('base pointer + offset is not aligned to ${alignment}')
		}
	}
	return ZeroCopySliceView{
		base:      unsafe { &u8(buf.data) }
		offset:    offset
		len:       len
		alignment: alignment
	}
}

// read_byte reads one byte at rel_offset directly from the underlying buffer.
pub fn (v &ZeroCopySliceView) read_byte(rel_offset u64) !u8 {
	if rel_offset >= v.len {
		return error('read_byte out of bounds: ${rel_offset} >= ${v.len}')
	}
	return unsafe { v.base[v.offset + rel_offset] }
}

// read_u32_le reads a little-endian u32 at rel_offset with zero copies.
pub fn (v &ZeroCopySliceView) read_u32_le(rel_offset u64) !u32 {
	if rel_offset > v.len || v.len - rel_offset < 4 {
		return error('read_u32_le out of bounds at ${rel_offset}')
	}
	p := v.offset + rel_offset
	return unsafe {
		u32(v.base[p]) | (u32(v.base[p + 1]) << 8) | (u32(v.base[p + 2]) << 16) | (u32(v.base[p + 3]) << 24)
	}
}

// read_u64_le reads a little-endian u64 at rel_offset with zero copies.
pub fn (v &ZeroCopySliceView) read_u64_le(rel_offset u64) !u64 {
	if rel_offset > v.len || v.len - rel_offset < 8 {
		return error('read_u64_le out of bounds at ${rel_offset}')
	}
	p := v.offset + rel_offset
	mut out := u64(0)
	for i in 0 .. 8 {
		b := unsafe { v.base[p + u64(i)] }
		out |= u64(b) << u64(i * 8)
	}
	return out
}

// CounterSlot is a 64-byte cache-line-padded lock-free telemetry counter slot.
pub struct CounterSlot {
pub:
	id    u32
	flags u32
	label [48]u8
pub mut:
	value i64
}

// CountersTable holds a fixed array of 64-byte padded counter slots supporting
// optional lock-free relaxed-atomic updates and external lock-free reads.
pub struct CountersTable {
pub:
	capacity int
pub mut:
	slots    []CounterSlot
	attached bool
}

// new_counters_table allocates a table of capacity 64-byte counter slots.
pub fn new_counters_table(capacity int) !CountersTable {
	if capacity <= 0 || capacity > 4096 {
		return error('capacity must be in [1, 4096]')
	}
	return CountersTable{
		capacity: capacity
		slots:    []CounterSlot{len: capacity}
		attached: true
	}
}

// register_counter initializes metadata for a counter slot.
pub fn (mut t CountersTable) register_counter(slot_idx int, id u32, flags u32, label string) ! {
	if slot_idx < 0 || slot_idx >= t.capacity {
		return error('slot_idx ${slot_idx} out of range [0, ${t.capacity})')
	}
	mut fixed_label := [48]u8{}
	copy_len := if label.len < counter_label_max_len { label.len } else { counter_label_max_len }
	for i in 0 .. copy_len {
		fixed_label[i] = label[i]
	}
	t.slots[slot_idx] = CounterSlot{
		id:    id
		flags: flags
		label: fixed_label
		value: 0
	}
}

// add_relaxed performs a lock-free atomic increment when the table is attached.
pub fn (mut t CountersTable) add_relaxed(slot_idx int, delta u64) u64 {
	if !t.attached || slot_idx < 0 || slot_idx >= t.capacity {
		return 0
	}
	mut rem := delta
	mut cur := u64(stdatomic.load_i64(&t.slots[slot_idx].value))
	for rem > 0 {
		step := if rem > u64(max_i32) { u64(max_i32) } else { rem }
		cur = u64(stdatomic.add_i64(&t.slots[slot_idx].value, int(step)))
		rem -= step
	}
	return cur
}

// load_relaxed performs a lock-free atomic read of the counter slot.
pub fn (t &CountersTable) load_relaxed(slot_idx int) u64 {
	if slot_idx < 0 || slot_idx >= t.capacity {
		return 0
	}
	return u64(stdatomic.load_i64(&t.slots[slot_idx].value))
}

// label_of returns the UTF-8 label stored in a counter slot.
pub fn (t &CountersTable) label_of(slot_idx int) string {
	if slot_idx < 0 || slot_idx >= t.capacity {
		return ''
	}
	mut n := 0
	for n < counter_label_max_len && t.slots[slot_idx].label[n] != 0 {
		n++
	}
	return t.slots[slot_idx].label[..n].bytestr()
}

// ============================================================================
// 4. Deterministic Simulation Testing (DST) Broadcast Message Oracle
// ============================================================================

// BroadcastViolationKind enumerates the full 6-class delivery violation taxonomy.
pub enum BroadcastViolationKind {
	ordering
	duplicate
	gap
	corruption
	liveness
	isolation
}

// BroadcastOracleMessage records an expected published event in the oracle.
pub struct BroadcastOracleMessage {
pub:
	channel_id   u32
	sequence     u64
	payload_hash u64
	payload_len  int
	timestamp_ns u64
}

// BroadcastViolation reports a deterministic violation tuple for replay.
pub struct BroadcastViolation {
pub:
	kind          BroadcastViolationKind
	consumer_id   int
	sequence      u64
	expected_seq  u64
	expected_hash u64
	got_hash      u64
	expected_len  int
	got_len       int
	detail        string
}

// dst_fnv1a_64 computes the 64-bit FNV-1a digest of a byte slice.
pub fn dst_fnv1a_64(data []u8) u64 {
	mut hash := u64(0xcbf29ce484222325)
	for b in data {
		hash ^= u64(b)
		hash *= u64(0x00000100000001b3)
	}
	return hash
}

// dst_generate_payload deterministically synthesizes payload bytes from
// (sequence, size, seed) for reproducible simulation runs.
pub fn dst_generate_payload(seq u64, size int, seed u64) []u8 {
	if size <= 0 {
		return []u8{}
	}
	mut out := []u8{len: size}
	for idx in 0 .. size {
		out[idx] = u8((seq + u64(idx) * 31 + seed * 17) & 0xff)
	}
	return out
}

// BroadcastMessageOracle verifies multi-consumer broadcast streams against
// published ground truth across all 6 violation classes.
pub struct BroadcastMessageOracle {
pub:
	num_consumers int
	channel_id    u32
pub mut:
	expected_by_seq  map[u64]BroadcastOracleMessage
	expected_order   []u64
	consumer_cursor  []int
	consumer_seen    []map[u64]bool
	consumer_last_ok []i64
	violations       []BroadcastViolation
}

// new_broadcast_message_oracle creates a DST oracle for num_consumers on channel_id.
pub fn new_broadcast_message_oracle(num_consumers int, channel_id u32) !BroadcastMessageOracle {
	if num_consumers <= 0 {
		return error('num_consumers must be > 0')
	}
	seen := []map[u64]bool{len: num_consumers}
	last_ok := []i64{len: num_consumers, init: -1}
	return BroadcastMessageOracle{
		num_consumers:    num_consumers
		channel_id:       channel_id
		expected_by_seq:  map[u64]BroadcastOracleMessage{}
		expected_order:   []u64{}
		consumer_cursor:  []int{len: num_consumers}
		consumer_seen:    seen
		consumer_last_ok: last_ok
		violations:       []BroadcastViolation{}
	}
}

// record_publish registers an authoritative published broadcast event.
pub fn (mut o BroadcastMessageOracle) record_publish(sequence u64, payload []u8, timestamp_ns u64) {
	msg := BroadcastOracleMessage{
		channel_id:   o.channel_id
		sequence:     sequence
		payload_hash: dst_fnv1a_64(payload)
		payload_len:  payload.len
		timestamp_ns: timestamp_ns
	}
	if o.expected_order.len >= 65536 {
		oldest_seq := o.expected_order[0]
		o.expected_order.delete(0)
		o.expected_by_seq.delete(oldest_seq)
	}
	o.expected_by_seq[sequence] = msg
	o.expected_order << sequence
}

// record_observe records a message observed by consumer_id and classifies any
// isolation, duplicate, ordering, gap, or corruption violation immediately.
pub fn (mut o BroadcastMessageOracle) record_observe(consumer_id int, channel_id u32, sequence u64, payload []u8) {
	got_hash := dst_fnv1a_64(payload)
	if consumer_id < 0 || consumer_id >= o.num_consumers || channel_id != o.channel_id {
		if o.violations.len >= 4096 {
			o.violations.delete(0)
		}
		o.violations << BroadcastViolation{
			kind:        .isolation
			consumer_id: consumer_id
			sequence:    sequence
			got_hash:    got_hash
			got_len:     payload.len
			detail:      'cross-channel or invalid-consumer delivery (channel=${channel_id}, expected=${o.channel_id})'
		}
		return
	}
	if sequence !in o.expected_by_seq {
		o.violations << BroadcastViolation{
			kind:        .duplicate
			consumer_id: consumer_id
			sequence:    sequence
			got_hash:    got_hash
			got_len:     payload.len
			detail:      'unexpected extra message sequence=${sequence}'
		}
		return
	}
	if sequence in o.consumer_seen[consumer_id] {
		o.violations << BroadcastViolation{
			kind:         .duplicate
			consumer_id:  consumer_id
			sequence:     sequence
			expected_seq: sequence
			got_hash:     got_hash
			got_len:      payload.len
			detail:       'duplicate delivery of sequence=${sequence}'
		}
		return
	}
	exp := o.expected_by_seq[sequence]
	// Check payload corruption (length or FNV-1a digest mismatch).
	if payload.len != exp.payload_len || got_hash != exp.payload_hash {
		o.violations << BroadcastViolation{
			kind:          .corruption
			consumer_id:   consumer_id
			sequence:      sequence
			expected_seq:  sequence
			expected_hash: exp.payload_hash
			got_hash:      got_hash
			expected_len:  exp.payload_len
			got_len:       payload.len
			detail:        'payload integrity mismatch on sequence=${sequence}'
		}
	}
	// Check ordering and gap invariants against expected publish sequence.
	cursor := o.consumer_cursor[consumer_id]
	if o.consumer_last_ok[consumer_id] >= 0 && i64(sequence) < o.consumer_last_ok[consumer_id] {
		o.violations << BroadcastViolation{
			kind:         .ordering
			consumer_id:  consumer_id
			sequence:     sequence
			expected_seq: u64(o.consumer_last_ok[consumer_id])
			got_hash:     got_hash
			got_len:      payload.len
			detail:       'out-of-order sequence=${sequence} after ${o.consumer_last_ok[consumer_id]}'
		}
	} else if cursor < o.expected_order.len {
		expected_next := o.expected_order[cursor]
		if sequence > expected_next {
			o.violations << BroadcastViolation{
				kind:         .gap
				consumer_id:  consumer_id
				sequence:     sequence
				expected_seq: expected_next
				got_hash:     got_hash
				got_len:      payload.len
				detail:       'sequence gap: expected ${expected_next}, got ${sequence}'
			}
			// Advance cursor past skipped sequence(s) to current sequence position.
			mut next_cur := cursor
			for next_cur < o.expected_order.len && o.expected_order[next_cur] <= sequence {
				next_cur++
			}
			o.consumer_cursor[consumer_id] = next_cur
		} else if sequence == expected_next {
			o.consumer_cursor[consumer_id] = cursor + 1
		}
	}
	o.consumer_seen[consumer_id][sequence] = true
	if i64(sequence) > o.consumer_last_ok[consumer_id] {
		o.consumer_last_ok[consumer_id] = i64(sequence)
	}
}

// verify_complete returns all recorded violations plus liveness violations for
// any published messages never observed by a consumer.
pub fn (o &BroadcastMessageOracle) verify_complete() []BroadcastViolation {
	mut out := o.violations.clone()
	for cid in 0 .. o.num_consumers {
		for seq in o.expected_order {
			if seq !in o.consumer_seen[cid] {
				exp := o.expected_by_seq[seq]
				out << BroadcastViolation{
					kind:          .liveness
					consumer_id:   cid
					sequence:      seq
					expected_seq:  seq
					expected_hash: exp.payload_hash
					expected_len:  exp.payload_len
					detail:        'missing expected message sequence=${seq} on consumer=${cid}'
				}
			}
		}
	}
	return out
}

// execute_grant_lifecycle exercises pool lease acquisition, optional pending
// grant reservation (when bytes > 0), commit/abort + charged release, and
// orphan reclamation. Passing bytes == 0 performs lease-guarded orphan
// reclamation without reserving or blocking any cross-process budget.
pub fn (mut l GpuBudgetLedger) execute_grant_lifecycle(pool_id int, grant_key GrantKey, bytes u64, commit bool) !u64 {
	lease_fd := l.try_acquire_pool_lease(pool_id)!
	defer {
		release_pool_lease_fd(lease_fd)
	}
	if bytes > 0 {
		l.begin_pending_grant(pool_id, grant_key, bytes)!
		if commit {
			l.commit_pending_grant(pool_id, grant_key)!
			l.release_charged(pool_id, bytes)!
		} else {
			l.abort_pending_grant(pool_id, grant_key)!
		}
	}
	return l.recalibrate_reclaim_orphans()!
}

// verify_broadcast_roundtrip synthesizes a deterministic payload, verifies
// zero-copy typed reads, transports the payload across real per-consumer
// V channels, and checks multi-consumer delivery against the oracle.
pub fn verify_broadcast_roundtrip(num_consumers int, channel_id u32, payload_size int, seed u64) ![]BroadcastViolation {
	payload := dst_generate_payload(1, payload_size, seed)
	if payload.len >= 8 {
		view := new_zero_copy_slice_view(payload, 0, u64(payload.len), 1)!
		b0 := view.read_byte(0)!
		w0 := view.read_u32_le(0)!
		q0 := view.read_u64_le(0)!
		if u8(w0 & 0xff) != b0 || u32(q0 & 0xffffffff) != w0 {
			return error('zero-copy slice view integrity mismatch')
		}
	}
	mut oracle := new_broadcast_message_oracle(num_consumers, channel_id)!
	mut chans := []chan []u8{cap: num_consumers}
	for _ in 0 .. num_consumers {
		chans << chan []u8{cap: 1}
	}
	oracle.record_publish(1, payload, seed)
	for c in 0 .. num_consumers {
		chans[c] <- payload.clone()
	}
	for c in 0 .. num_consumers {
		recv := <-chans[c]
		oracle.record_observe(c, channel_id, 1, recv)
	}
	return oracle.verify_complete()
}
