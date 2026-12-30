// H342 + H409: 64-byte cache-line-padded lock-free atomic fetch_max LRU stamp
// tracker backed by sys.hw_rdtscp_raw() (rdtscp on x86_64 non-tinyc, monotonic
// clock fallback otherwise).
// Scope (Theorem XLVI): intended strictly for hot, disjoint, low-cardinality
// shards (<= hot_lru_max_shards), never for cold multi-million-entry arrays.
// Ownership: returned as heap ref &PaddedLruShardTracker with 64-byte-aligned
// backing memory so owning allocations are never copied by value; call close().
module alloc

import sync.stdatomic
import sys

pub const hot_lru_cache_line_bytes = 64
pub const hot_lru_default_shards = 64
pub const hot_lru_max_shards = 4096
const hot_lru_max_cas_spins = 1024

// PaddedLruStampSlot occupies exactly one 64-byte cache line so adjacent hot
// shard timestamps never share a coherence line across cores or CCDs.
pub struct PaddedLruStampSlot {
pub mut:
	stamp u64
	pad   [56]u8
}

// PaddedLruShardTracker tracks monotonic u64 access timestamps across a bounded
// power-of-two array of 64-byte-aligned, 64-byte-padded hot shards.
pub struct PaddedLruShardTracker {
pub:
	shard_count int
	mask        u64
mut:
	slots_ptr &PaddedLruStampSlot = unsafe { nil }
	closed    bool
}

fn normalize_hot_shard_count(requested int) int {
	if requested <= 0 {
		return 1
	}
	clamped := if requested > hot_lru_max_shards { hot_lru_max_shards } else { requested }
	mut p := 1
	for p < clamped && p < hot_lru_max_shards {
		p <<= 1
	}
	return p
}

@[inline]
fn alloc_succeeded(rc int, ptr voidptr) bool {
	return rc == 0 && ptr != unsafe { nil }
}

pub fn new_padded_lru_shard_tracker(shard_count int) &PaddedLruShardTracker {
	n := normalize_hot_shard_count(shard_count)
	total_bytes := u64(n) * u64(sizeof(PaddedLruStampSlot))
	rc, raw_ptr := sys.posix_memalign(u64(hot_lru_cache_line_bytes), total_bytes)
	if !alloc_succeeded(rc, raw_ptr) {
		eprintln('[hot_lru_stamps] WARN: posix_memalign failed (rc=${rc}, bytes=${total_bytes})')
		return &PaddedLruShardTracker{
			shard_count: 0
			mask:        0
			slots_ptr:   unsafe { nil }
			closed:      true
		}
	}
	unsafe {
		vmemset(raw_ptr, 0, int(total_bytes))
	}
	return &PaddedLruShardTracker{
		shard_count: n
		mask:        u64(n - 1)
		slots_ptr:   unsafe { &PaddedLruStampSlot(raw_ptr) }
		closed:      false
	}
}

// close releases the 64-byte-aligned shard array idempotently.
pub fn (mut t PaddedLruShardTracker) close() {
	if t.slots_ptr != unsafe { nil } {
		sys.c_free(voidptr(t.slots_ptr))
		t.slots_ptr = unsafe { nil }
	}
	t.closed = true
}

// read_monotonic_lru_ts returns a non-zero monotonic timestamp via sys.hw_rdtscp_raw().
// Value 0 is reserved strictly for "untouched".
@[inline]
pub fn read_monotonic_lru_ts() u64 {
	ts := sys.hw_rdtscp_raw()
	return if ts == 0 { u64(1) } else { ts }
}

@[inline]
fn valid_shard_idx(shard_idx int, shard_count int) bool {
	return shard_idx >= 0 && shard_idx < shard_count
}

// fetch_max_stamp atomically raises slot shard_idx to max(current, candidate).
// Value 0 is rejected before any atomic load so untouched slots stay distinguishable
// and timestamps never regress or wrap past max_u64. Returns (resulting_stamp, did_update).
pub fn (mut t PaddedLruShardTracker) fetch_max_stamp(shard_idx int, candidate u64) (u64, bool) {
	if candidate == 0 || t.closed || t.slots_ptr == unsafe { nil }
		|| !valid_shard_idx(shard_idx, t.shard_count) {
		return u64(0), false
	}
	ptr := unsafe { &t.slots_ptr[shard_idx].stamp }
	mut cur := t.shard_stamp(shard_idx)
	for _ in 0 .. hot_lru_max_cas_spins {
		if cur >= candidate {
			return cur, false
		}
		if stdatomic.compare_and_swap_u64(ptr, cur, candidate) {
			return candidate, true
		}
		sys.cpu_relax_pause()
		cur = t.shard_stamp(shard_idx)
	}
	return cur, false
}

// touch_shard stamps shard_idx with read_monotonic_lru_ts() using lock-free fetch_max.
pub fn (mut t PaddedLruShardTracker) touch_shard(shard_idx int) u64 {
	ts := read_monotonic_lru_ts()
	res, _ := t.fetch_max_stamp(shard_idx, ts)
	return res
}

// touch_key_shard hashes page_key onto one hot low-cardinality shard and stamps it.
@[inline]
pub fn (mut t PaddedLruShardTracker) touch_key_shard(page_key u64) u64 {
	if t.closed || t.shard_count == 0 || t.slots_ptr == unsafe { nil } {
		return u64(0)
	}
	mixed := page_key ^ (page_key >> 16) ^ (page_key >> 32)
	idx := int(mixed & t.mask)
	return t.touch_shard(idx)
}

// shard_stamp atomically reads the current monotonic stamp for shard_idx (0 if untouched/oob/closed).
@[inline]
pub fn (t &PaddedLruShardTracker) shard_stamp(shard_idx int) u64 {
	if t.closed || t.slots_ptr == unsafe { nil } || !valid_shard_idx(shard_idx, t.shard_count) {
		return u64(0)
	}
	return stdatomic.load_u64(unsafe { &t.slots_ptr[shard_idx].stamp })
}

// max_stamp returns the highest monotonic timestamp observed across all hot shards.
pub fn (t &PaddedLruShardTracker) max_stamp() u64 {
	if t.closed || t.slots_ptr == unsafe { nil } || t.shard_count <= 0 {
		return u64(0)
	}
	mut best := u64(0)
	for i := 0; i < t.shard_count; i++ {
		s := t.shard_stamp(i)
		if s > best {
			best = s
		}
	}
	return best
}
