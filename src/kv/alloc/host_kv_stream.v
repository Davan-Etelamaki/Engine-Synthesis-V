module alloc

import contracts
import cuda
import kv.codecs
import math
import os
import sync
import sys

pub const host_kv_slab_bytes = u64(2 * 1024 * 1024)
pub const host_kv_default_max_bytes = u64(256 * 1024 * 1024)
pub const elastic_vmm_slab_bytes = u64(2 * 1024 * 1024)
const elastic_vmm_synthetic_zero_handle = u64(0x7a65726f50616765)
const host_kv_max_quarantined_pinned = 64

struct QuarantinedPinnedBuf {
	ptr    voidptr
	bytes  u64
	stream cuda.Stream
}

@[inline]
pub fn host_kv_page_key(seq_id u64, page_idx int) u64 {
	// Full-avalanche mix of (seq_id, page_idx) so (seq_id, 0) never returns
	// raw seq_id or collides with (seq_id', page_idx > 0) (e.g. (1, 0) vs 1).
	p := u64(u32(page_idx))
	h := codecs.splitmix64(seq_id ^ u64(0x243f6a8885a308d3))
	return codecs.splitmix64(h ^ ((p + 1) * u64(0x9e3779b97f4a7c15)) ^ (p << 32))
}

struct HotSlotLruNode {
mut:
	key  u64
	prev int = -1
	next int = -1
	used bool
}

// HotSlotTracker tracks VRAM-resident KV pages within the --kv-resident budget.
// Read-only configuration is isolated from hot mutable counters by a 64-byte
// cache-line pad, and LRU eviction uses a fixed-capacity intrusive doubly-linked
// node pool for O(1) touch, eviction, and removal without hot-path allocations.
pub struct HotSlotTracker {
pub:
	resident_budget_pages int
	pad_cfg_hot           [64]u8
pub mut:
	tick         u64
	hits         u64
	misses       u64
	evictions    u64
	resident_map map[u64]int
mut:
	hot_shards &PaddedLruShardTracker = unsafe { nil }
	nodes      []HotSlotLruNode
	free_head  int = -1
	lru_head   int = -1
	lru_tail   int = -1
	count      int
}

pub fn new_hot_slot_tracker(resident_budget_pages int) HotSlotTracker {
	budget := if resident_budget_pages > 0 { resident_budget_pages } else { 0 }
	mut nodes := []HotSlotLruNode{len: budget}
	for i in 0 .. budget {
		nodes[i] = HotSlotLruNode{
			prev: -1
			next: if i + 1 < budget { i + 1 } else { -1 }
		}
	}
	// Allocate hot_shards lazily on first touch() so budget-0 pools and reset cycles
	// never allocate unused 4 KiB C-heap buffers.
	return HotSlotTracker{
		resident_budget_pages: budget
		resident_map:          map[u64]int{}
		hot_shards:            unsafe { nil }
		nodes:                 nodes
		free_head:             if budget > 0 { 0 } else { -1 }
		lru_head:              -1
		lru_tail:              -1
	}
}

@[inline]
fn (mut t HotSlotTracker) unlink(idx int) {
	prev_idx := t.nodes[idx].prev
	next_idx := t.nodes[idx].next
	if prev_idx >= 0 {
		t.nodes[prev_idx].next = next_idx
	} else {
		t.lru_head = next_idx
	}
	if next_idx >= 0 {
		t.nodes[next_idx].prev = prev_idx
	} else {
		t.lru_tail = prev_idx
	}
	t.nodes[idx].prev = -1
	t.nodes[idx].next = -1
}

@[inline]
fn (mut t HotSlotTracker) push_front(idx int) {
	t.nodes[idx].prev = -1
	t.nodes[idx].next = t.lru_head
	if t.lru_head >= 0 {
		t.nodes[t.lru_head].prev = idx
	} else {
		t.lru_tail = idx
	}
	t.lru_head = idx
}

@[inline]
fn (mut t HotSlotTracker) move_to_front(idx int) {
	if idx == t.lru_head {
		return
	}
	t.unlink(idx)
	t.push_front(idx)
}

pub fn (mut t HotSlotTracker) touch(page_key u64) (bool, ?u64) {
	t.tick++
	if t.hot_shards == unsafe { nil } {
		t.hot_shards = new_padded_lru_shard_tracker(hot_lru_default_shards)
	}
	_ = t.hot_shards.touch_key_shard(page_key)
	if page_key in t.resident_map {
		idx := t.resident_map[page_key]
		t.move_to_front(idx)
		t.hits++
		return true, none
	}
	t.misses++
	if t.resident_budget_pages <= 0 {
		return false, none
	}
	mut evicted := ?u64(none)
	mut slot_idx := -1
	if t.count >= t.resident_budget_pages || t.free_head < 0 {
		tail_idx := t.lru_tail
		if tail_idx >= 0 {
			oldest_key := t.nodes[tail_idx].key
			t.unlink(tail_idx)
			t.resident_map.delete(oldest_key)
			t.count--
			t.evictions++
			evicted = oldest_key
			slot_idx = tail_idx
		}
	} else {
		slot_idx = t.free_head
		t.free_head = t.nodes[slot_idx].next
	}
	if slot_idx >= 0 {
		t.nodes[slot_idx].key = page_key
		t.nodes[slot_idx].used = true
		t.push_front(slot_idx)
		t.resident_map[page_key] = slot_idx
		t.count++
	}
	return false, evicted
}

pub fn (t &HotSlotTracker) is_resident(page_key u64) bool {
	return page_key in t.resident_map
}

pub fn (mut t HotSlotTracker) remove(page_key u64) bool {
	if page_key in t.resident_map {
		idx := t.resident_map[page_key]
		t.unlink(idx)
		t.resident_map.delete(page_key)
		t.nodes[idx].used = false
		t.nodes[idx].key = 0
		t.nodes[idx].prev = -1
		t.nodes[idx].next = t.free_head
		t.free_head = idx
		t.count--
		if t.count == 0 {
			t.release_hot_shards()
		}
		return true
	}
	return false
}

pub fn (t &HotSlotTracker) resident_count() int {
	return t.count
}

fn (mut t HotSlotTracker) release_hot_shards() {
	if t.hot_shards != unsafe { nil } {
		t.hot_shards.close()
		t.hot_shards = unsafe { nil }
	}
}

pub struct HostSlab {
pub mut:
	base             voidptr
	dev_ptr          voidptr
	size             u64
	used             u64
	hugepage_advised bool
	cuda_mapped      bool
}

pub struct HostPageEntry {
pub:
	seq_id     u64
	page_idx   int
	slab_idx   int
	offset     u64
	length     int
	compressed bool
	raw_length int
pub mut:
	phash        u64
	last_access  u64
	access_count u32 = 1
	gdsf_base_l  f64
}

pub struct HostKvSlabEntry {
pub:
	slab_idx int
	offset   u64
	size     int
}

pub type HostKvPoolStats = contracts.HostKvPoolStats

// HostKvStreamPool manages active-sequence KV pages beyond --kv-resident VRAM budget
// inside 2 MiB HugePage-advised host slabs, with hot-slot VRAM tracking and
// selected-row prefill staging (hisparse-prefill-rows).
// Swap compression (`swap_compression_enabled`) is opt-in and defaults to false
// so existing raw zero-copy H2D callers keep unchanged DMA semantics.
pub struct HostKvStreamPool {
pub:
	resident_budget_pages int
	max_host_bytes        u64
	slab_bytes            u64 = host_kv_slab_bytes
pub mut:
	slabs                    []HostSlab
	pages                    map[u64]HostPageEntry
	free_slots               []HostKvSlabEntry
	extent_alloc             ExtentAllocator = new_extent_allocator()
	hot_tracker              HotSlotTracker
	staged_prefill           map[u64][]int
	used_host_bytes          u64
	alloc_slabs_count        int
	hugepage_advisable       int
	puts                     u64
	hits                     u64
	misses                   u64
	restores                 u64
	h2d_bytes_copied         u64
	access_tick              u64
	gdsf_clock               f64
	gdsf_evictions           u64
	spill_threshold          f64 = codecs.host_spill_threshold(7.0, 64.0)
	swap_compression_enabled bool
	swap_codec               &codecs.ZstdSwapCodec = unsafe { nil }
	swap_compressed_puts     u64
	swap_bypass_puts         u64
	swap_stored_bytes        u64
mut:
	mu                    &sync.Mutex = sync.new_mutex()
	quarantined_pinned    []QuarantinedPinnedBuf
	quarantined_in_flight int
}

pub fn new_host_kv_stream_pool(resident_budget_pages int, max_host_mb int) HostKvStreamPool {
	max_bytes := if max_host_mb > 0 { u64(max_host_mb) * 1024 * 1024 } else { u64(0) }
	return HostKvStreamPool{
		resident_budget_pages:    resident_budget_pages
		max_host_bytes:           max_bytes
		slab_bytes:               host_kv_slab_bytes
		slabs:                    []HostSlab{}
		pages:                    map[u64]HostPageEntry{}
		free_slots:               []HostKvSlabEntry{}
		extent_alloc:             new_extent_allocator()
		hot_tracker:              new_hot_slot_tracker(resident_budget_pages)
		staged_prefill:           map[u64][]int{}
		spill_threshold:          codecs.host_spill_threshold(7.0, 64.0)
		swap_compression_enabled: os.getenv('ES_HOST_KV_SWAP_COMPRESS') == '1'
		mu:                       sync.new_mutex()
	}
}

pub fn (p &HostKvStreamPool) effective_max_host_bytes() u64 {
	return if p.max_host_bytes > 0 { p.max_host_bytes } else { host_kv_default_max_bytes }
}

fn (p &HostKvStreamPool) slab_alloc_size(min_size u64) !u64 {
	slab_sz := if p.slab_bytes > 0 { p.slab_bytes } else { host_kv_slab_bytes }
	if min_size > ~u64(0) - (slab_sz - 1) {
		return error('HostKvStreamPool requested size ${min_size} overflows slab alignment')
	}
	return if min_size > slab_sz {
		((min_size + slab_sz - 1) / slab_sz) * slab_sz
	} else {
		slab_sz
	}
}

fn (p &HostKvStreamPool) can_ever_fit_locked(size u64) bool {
	if size == 0 {
		return false
	}
	eff_max := p.effective_max_host_bytes()
	if size > eff_max {
		return false
	}
	for s in p.slabs {
		if s.size >= size {
			return true
		}
	}
	alloc_sz := p.slab_alloc_size(size) or {
		eprintln('[host_kv_stream] WARN: can_ever_fit size=${size}: ${err}')
		return false
	}
	return alloc_sz <= eff_max
}

// can_ever_fit reports whether an entry of `size` bytes can fit in this pool
// after evicting existing entries, matching alloc_slab's slab_bytes rounding.
pub fn (p &HostKvStreamPool) can_ever_fit(size u64) bool {
	mut mp := unsafe { &HostKvStreamPool(p) }
	mp.mu.@lock()
	defer {
		mp.mu.unlock()
	}
	return mp.can_ever_fit_locked(size)
}

fn (mut p HostKvStreamPool) alloc_slab(min_size u64) !int {
	alloc_sz := p.slab_alloc_size(min_size)!
	eff_max_bytes := p.effective_max_host_bytes()
	mut current_reserved := u64(0)
	for s in p.slabs {
		current_reserved += u64(s.size)
	}
	if current_reserved + u64(alloc_sz) > eff_max_bytes {
		return error('HostKvStreamPool host RAM budget exceeded (${current_reserved + u64(alloc_sz)} > ${eff_max_bytes})')
	}
	mut ptr := unsafe { nil }
	mut dev_ptr := unsafe { nil }
	mut cuda_mapped := false
	mut advised := false
	if cuda.is_cuda_enabled() {
		if cuda.host_alloc_mapped(&ptr, &dev_ptr, alloc_sz) == 0 && ptr != unsafe { nil } {
			cuda_mapped = true
		} else {
			ptr = unsafe { nil }
			dev_ptr = unsafe { nil }
		}
	}
	if !cuda_mapped {
		reserved := cuda.reserve_host_ram(alloc_sz, 'kv.host_kv_stream.alloc_slab')!
		defer {
			cuda.release_host_ram_reservation(reserved)
		}
		rc, alloc_ptr := sys.posix_memalign(host_kv_slab_bytes, alloc_sz)
		if rc != 0 || alloc_ptr == unsafe { nil } {
			return error('posix_memalign failed for 2 MiB host KV slab (rc=${rc})')
		}
		ptr = alloc_ptr
		mad_rc := if sys.madv_hugepage != 0 {
			sys.madvise(ptr, alloc_sz, sys.madv_hugepage)
		} else {
			-1
		}
		advised = mad_rc == 0
		if advised {
			p.hugepage_advisable++
		}
	}
	p.slabs << HostSlab{
		base:             ptr
		dev_ptr:          dev_ptr
		size:             alloc_sz
		used:             0
		hugepage_advised: advised
		cuda_mapped:      cuda_mapped
	}
	p.alloc_slabs_count++
	return p.slabs.len - 1
}

pub fn (mut p HostKvStreamPool) set_page_phash(seq_id u64, page_idx int, phash u64) {
	p.mu.@lock()
	defer {
		p.mu.unlock()
	}
	key := host_kv_page_key(seq_id, page_idx)
	if key in p.pages {
		p.pages[key].phash = phash
	}
}

pub fn (p &HostKvStreamPool) page_phash(seq_id u64, page_idx int) u64 {
	mut mp := unsafe { &HostKvStreamPool(p) }
	mp.mu.@lock()
	defer {
		mp.mu.unlock()
	}
	key := host_kv_page_key(seq_id, page_idx)
	entry := mp.pages[key] or { return 0 }
	return entry.phash
}

fn (mut p HostKvStreamPool) sync_free_slots_from_extent_alloc() {
	spans := p.extent_alloc.list_free_extents_by_offset()
	mut slots := []HostKvSlabEntry{cap: spans.len}
	for s in spans {
		slots << HostKvSlabEntry{
			slab_idx: s.slab_idx
			offset:   s.offset
			size:     int(s.size)
		}
	}
	p.free_slots = slots
}

fn (mut p HostKvStreamPool) record_swap_put(stored_len u64, is_compressed bool, is_bypass bool) {
	if !is_compressed && !is_bypass {
		return
	}
	if is_bypass {
		p.swap_bypass_puts++
	} else {
		p.swap_compressed_puts++
		p.swap_stored_bytes += stored_len
	}
}

fn (mut p HostKvStreamPool) enqueue_quarantined_pinned_locked(ptr voidptr, bytes u64, stream cuda.Stream, reserved bool) bool {
	if ptr == unsafe { nil } {
		return false
	}
	for existing in p.quarantined_pinned {
		if existing.ptr == ptr {
			return false
		}
	}
	if !reserved && p.quarantined_pinned.len + p.quarantined_in_flight >= host_kv_max_quarantined_pinned {
		eprintln('[host_kv_stream] ERROR: pinned quarantine full (${host_kv_max_quarantined_pinned}); retaining untracked buffer (${bytes}B) without free to prevent DMA UAF')
		return false
	}
	p.quarantined_pinned << QuarantinedPinnedBuf{
		ptr:    ptr
		bytes:  bytes
		stream: stream
	}
	return true
}

fn (mut p HostKvStreamPool) drain_quarantined_pinned_with_sync(sync_fn fn (cuda.Stream) int, free_fn fn (voidptr)) int {
	p.mu.@lock()
	if p.quarantined_pinned.len == 0 {
		p.mu.unlock()
		return 0
	}
	pending := p.quarantined_pinned
	p.quarantined_pinned = []QuarantinedPinnedBuf{}
	p.quarantined_in_flight += pending.len
	p.mu.unlock()
	mut freed := 0
	mut still_pending := []QuarantinedPinnedBuf{}
	mut stream_rc_cache := map[u64]int{}
	for q in pending {
		if q.ptr == unsafe { nil } {
			continue
		}
		skey := u64(q.stream)
		mut rc := 0
		if cached := stream_rc_cache[skey] {
			rc = cached
		} else {
			rc = sync_fn(q.stream)
			stream_rc_cache[skey] = rc
		}
		if rc == 0 {
			free_fn(q.ptr)
			freed++
		} else {
			still_pending << q
		}
	}
	p.mu.@lock()
	p.quarantined_in_flight -= pending.len
	if p.quarantined_in_flight < 0 {
		p.quarantined_in_flight = 0
	}
	for q in still_pending {
		if !p.enqueue_quarantined_pinned_locked(q.ptr, q.bytes, q.stream, true) {
			eprintln('[host_kv_stream] WARN: failed to re-enqueue quarantined pinned buffer (${q.bytes}B)')
		}
	}
	p.mu.unlock()
	return freed
}

fn (mut p HostKvStreamPool) drain_quarantined_pinned() int {
	return p.drain_quarantined_pinned_with_sync(cuda.stream_synchronize, cuda.free_host_pinned)
}

fn (mut p HostKvStreamPool) retire_replaced_extent(old_slab int, old_off u64, old_len int, old_compressed bool) {
	if old_len < 0 {
		eprintln('host_kv_stream: ERROR: negative length=${old_len} retiring slab=${old_slab} off=${old_off}; latching write error')
		p.extent_alloc.latch_write_error()
		return
	}
	_ = p.extent_alloc.free_extent(old_slab, old_off, u64(old_len)) or {
		eprintln('host_kv_stream: WARN: free_extent failed retiring slab=${old_slab} off=${old_off} len=${old_len}: ${err}')
		p.extent_alloc.latch_write_error()
		ExtentSpan{}
	}
	p.sync_free_slots_from_extent_alloc()
	if p.used_host_bytes >= u64(old_len) {
		p.used_host_bytes -= u64(old_len)
	} else {
		p.used_host_bytes = 0
	}
	if old_compressed {
		if p.swap_stored_bytes >= u64(old_len) {
			p.swap_stored_bytes -= u64(old_len)
		} else {
			p.swap_stored_bytes = 0
		}
	}
}

pub fn (mut p HostKvStreamPool) put_page(seq_id u64, page_idx int, data []u8) ! {
	if data.len <= 0 {
		return error('cannot store empty host KV page')
	}
	p.mu.@lock()
	defer {
		p.mu.unlock()
	}
	key := host_kv_page_key(seq_id, page_idx)
	mut compressed_buf := []u8{}
	mut is_compressed := false
	mut is_bypass := false
	mut codec_charged := false
	mut codec_frame_len := u64(0)
	defer {
		if codec_charged && p.swap_codec != unsafe { nil } {
			p.swap_codec.rollback_stats(u64(data.len), codec_frame_len, is_compressed)
		}
	}
	if p.swap_compression_enabled {
		if p.swap_codec == unsafe { nil } {
			p.swap_codec = codecs.new_zstd_swap_codec(codecs.zstd_swap_default_level)!
		}
		compressed_buf = p.swap_codec.compress_page(data)!
		codec_charged = true
		codec_frame_len = u64(compressed_buf.len)
		if compressed_buf.len > 4 && compressed_buf[4] == codecs.zstd_swap_flag_raw {
			// Incompressible bypass: store unframed raw data with zero header overhead.
			compressed_buf = []u8{}
			is_bypass = true
		} else {
			is_compressed = true
		}
	}
	stored_len := if is_compressed { compressed_buf.len } else { data.len }
	stored_ptr := if is_compressed { voidptr(compressed_buf.data) } else { voidptr(data.data) }
	need := u64(stored_len)
	if !p.can_ever_fit_locked(need) {
		return error('HostKvStreamPool host RAM budget exceeded for size ${need} (effective_max=${p.effective_max_host_bytes()})')
	}
	p.access_tick++
	mut has_existing := false
	mut old_slab := -1
	mut old_off := u64(0)
	mut old_len := 0
	mut old_compressed := false
	mut prev_freq := u32(0)
	if existing := p.pages[key] {
		if existing.length == stored_len {
			dst := unsafe { voidptr(u64(p.slabs[existing.slab_idx].base) + u64(existing.offset)) }
			unsafe { sys.c_memcpy(dst, stored_ptr, need) }
			if existing.compressed {
				if p.swap_stored_bytes >= u64(existing.length) {
					p.swap_stored_bytes -= u64(existing.length)
				} else {
					p.swap_stored_bytes = 0
				}
			}
			if existing.compressed != is_compressed || existing.raw_length != data.len {
				p.pages[key] = HostPageEntry{
					seq_id:       seq_id
					page_idx:     page_idx
					slab_idx:     existing.slab_idx
					offset:       existing.offset
					length:       stored_len
					compressed:   is_compressed
					raw_length:   data.len
					phash:        existing.phash
					last_access:  p.access_tick
					access_count: existing.access_count + 1
					gdsf_base_l:  p.gdsf_clock
				}
			} else {
				p.pages[key].last_access = p.access_tick
				p.pages[key].access_count++
				p.pages[key].gdsf_base_l = p.gdsf_clock
			}
			p.puts++
			p.record_swap_put(need, is_compressed, is_bypass)
			codec_charged = false
			return
		}
		// Transactional overwrite: retain existing entry intact until new storage commits.
		has_existing = true
		old_slab = existing.slab_idx
		old_off = existing.offset
		old_len = existing.length
		old_compressed = existing.compressed
		prev_freq = existing.access_count
	}
	ext_st := p.extent_alloc.stats()
	if ext_st.free_extents > 0 && ext_st.free_bytes >= need {
		if mut res := p.extent_alloc.reserve_best_fit(need) {
			span := res.span
			if span.slab_idx >= 0 && span.slab_idx < p.slabs.len
				&& p.slabs[span.slab_idx].base != unsafe { nil } {
				dst := unsafe { voidptr(u64(p.slabs[span.slab_idx].base) + u64(span.offset)) }
				unsafe { sys.c_memcpy(dst, stored_ptr, need) }
				p.extent_alloc.commit_reservation(mut res) or {
					p.extent_alloc.latch_write_error()
					return err
				}
				p.sync_free_slots_from_extent_alloc()
				if has_existing {
					p.retire_replaced_extent(old_slab, old_off, old_len, old_compressed)
				}
				p.used_host_bytes += need
				p.puts++
				p.record_swap_put(need, is_compressed, is_bypass)
				codec_charged = false
				p.pages[key] = HostPageEntry{
					seq_id:       seq_id
					page_idx:     page_idx
					slab_idx:     span.slab_idx
					offset:       span.offset
					length:       stored_len
					compressed:   is_compressed
					raw_length:   data.len
					last_access:  p.access_tick
					access_count: prev_freq + 1
					gdsf_base_l:  p.gdsf_clock
				}
				return
			}
			_ = p.extent_alloc.abort_reservation(mut res) or { ExtentSpan{} }
			p.extent_alloc.latch_write_error()
			p.sync_free_slots_from_extent_alloc()
		}
	}
	mut target_slab := -1
	for i := p.slabs.len - 1; i >= 0; i-- {
		if p.slabs[i].size - p.slabs[i].used >= need {
			target_slab = i
			break
		}
	}
	if target_slab < 0 {
		target_slab = p.alloc_slab(need)!
	}
	off := p.slabs[target_slab].used
	dst := unsafe { voidptr(u64(p.slabs[target_slab].base) + u64(off)) }
	unsafe { sys.c_memcpy(dst, stored_ptr, need) }
	p.slabs[target_slab].used += need
	if has_existing {
		p.retire_replaced_extent(old_slab, old_off, old_len, old_compressed)
	}
	p.used_host_bytes += need
	p.puts++
	p.record_swap_put(need, is_compressed, is_bypass)
	codec_charged = false
	p.pages[key] = HostPageEntry{
		seq_id:       seq_id
		page_idx:     page_idx
		slab_idx:     target_slab
		offset:       off
		length:       stored_len
		compressed:   is_compressed
		raw_length:   data.len
		last_access:  p.access_tick
		access_count: prev_freq + 1
		gdsf_base_l:  p.gdsf_clock
	}
}

fn (p &HostKvStreamPool) get_page_locked(seq_id u64, page_idx int) ![]u8 {
	key := host_kv_page_key(seq_id, page_idx)
	entry := p.pages[key] or {
		return error('host KV page not found for seq=${seq_id} page=${page_idx}')
	}
	mut out := []u8{len: entry.length}
	src := unsafe { voidptr(u64(p.slabs[entry.slab_idx].base) + u64(entry.offset)) }
	unsafe { sys.c_memcpy(out.data, src, u64(entry.length)) }
	if entry.compressed {
		if p.swap_codec == unsafe { nil } {
			return error('host KV page seq=${seq_id} page=${page_idx} is compressed but swap_codec is nil')
		}
		mut dec := p.swap_codec
		decoded := dec.decompress_page(out)!
		if entry.raw_length > 0 && decoded.len != entry.raw_length {
			return error('host KV page seq=${seq_id} page=${page_idx} decoded length mismatch: ${decoded.len} != ${entry.raw_length}')
		}
		return decoded
	}
	return out
}

pub fn (p &HostKvStreamPool) get_page(seq_id u64, page_idx int) ![]u8 {
	mut mp := unsafe { &HostKvStreamPool(p) }
	mp.mu.@lock()
	defer {
		mp.mu.unlock()
	}
	return mp.get_page_locked(seq_id, page_idx)
}

fn (p &HostKvStreamPool) gdsf_priority_locked(seq_id u64, page_idx int) ?f64 {
	entry := p.pages[host_kv_page_key(seq_id, page_idx)] or { return none }
	freq := if entry.access_count > 0 { entry.access_count } else { u32(1) }
	size_p := if entry.length > 0 { entry.length } else { 1 }
	return codecs.compute_gdsf_priority(entry.gdsf_base_l, freq, 1.0, size_p)
}

fn (mut p HostKvStreamPool) promote_page_gdsf_locked(seq_id u64, page_idx int) f64 {
	key := host_kv_page_key(seq_id, page_idx)
	if key !in p.pages {
		return 0.0
	}
	p.access_tick++
	p.pages[key].last_access = p.access_tick
	p.pages[key].access_count++
	p.pages[key].gdsf_base_l = p.gdsf_clock
	entry := p.pages[key]
	size_p := if entry.length > 0 { entry.length } else { 1 }
	return codecs.compute_gdsf_priority(entry.gdsf_base_l, entry.access_count, 1.0, size_p)
}

fn (p &HostKvStreamPool) peek_lowest_gdsf_locked() ?(u64, int) {
	if p.pages.len == 0 {
		return none
	}
	mut best_seq := u64(0)
	mut best_pi := 0
	mut best_h := f64(1e300)
	mut best_tick := u64(0xffffffffffffffff)
	mut found := false
	for _, entry in p.pages {
		h_p := p.gdsf_priority_locked(entry.seq_id, entry.page_idx) or { continue }
		if !found || h_p < best_h || (h_p == best_h && entry.last_access < best_tick) {
			best_h = h_p
			best_tick = entry.last_access
			best_seq = entry.seq_id
			best_pi = entry.page_idx
			found = true
		}
	}
	if !found {
		return none
	}
	return best_seq, best_pi
}

// peek_lowest_gdsf returns the (seq_id, page_idx) of the host-resident page
// with the lowest GDSF priority without removing it so callers can spill it to
// DiskTier before eviction.
pub fn (p &HostKvStreamPool) peek_lowest_gdsf() ?(u64, int) {
	mut mp := unsafe { &HostKvStreamPool(p) }
	mp.mu.@lock()
	defer {
		mp.mu.unlock()
	}
	return mp.peek_lowest_gdsf_locked()
}

fn (mut p HostKvStreamPool) evict_lowest_gdsf_locked() ?(u64, int) {
	if best_seq, best_pi := p.peek_lowest_gdsf_locked() {
		if h_p := p.gdsf_priority_locked(best_seq, best_pi) {
			if h_p > p.gdsf_clock {
				p.gdsf_clock = h_p
			}
		}
		if p.remove_page_locked(best_seq, best_pi) {
			p.gdsf_evictions++
			return best_seq, best_pi
		}
	}
	return none
}

// evict_lowest_gdsf evicts the host-resident page with the lowest GDSF priority
// (tie-breaking on oldest last_access), advances gdsf_clock, and returns its key tuple.
pub fn (mut p HostKvStreamPool) evict_lowest_gdsf() ?(u64, int) {
	p.mu.@lock()
	defer {
		p.mu.unlock()
	}
	return p.evict_lowest_gdsf_locked()
}

pub fn (mut p HostKvStreamPool) get_page_tracked(seq_id u64, page_idx int) ![]u8 {
	p.mu.@lock()
	defer {
		p.mu.unlock()
	}
	bytes := p.get_page_locked(seq_id, page_idx) or {
		p.misses++
		return err
	}
	p.hits++
	p.restores++
	_ = p.promote_page_gdsf_locked(seq_id, page_idx)
	return bytes
}

// get_page_h2d_async_sync_info looks up the page once under p.mu and returns
// (nbytes, did_sync). did_sync is true iff this call already synchronized
// `stream` (compressed CUDA H2D path before releasing pinned staging memory).
pub fn (mut p HostKvStreamPool) get_page_h2d_async_sync_info(seq_id u64, page_idx int, dst_dev voidptr, stream cuda.Stream) !(int, bool) {
	_ = p.drain_quarantined_pinned()
	key := host_kv_page_key(seq_id, page_idx)
	p.mu.@lock()
	entry := p.pages[key] or {
		p.misses++
		p.mu.unlock()
		return error('host KV page not found for seq=${seq_id} page=${page_idx}')
	}
	mut out_len := 0
	mut did_sync := false
	if entry.compressed {
		if p.swap_codec == unsafe { nil } {
			p.misses++
			p.mu.unlock()
			return error('host KV page seq=${seq_id} page=${page_idx} is compressed but swap_codec is nil')
		}
		if cuda.is_cuda_enabled() && cuda.stream_is_capturing(stream) {
			p.misses++
			p.mu.unlock()
			return error('compressed get_page_h2d_async_sync_info unsupported during CUDA-graph capture')
		}
		mut frame := []u8{len: entry.length}
		src_raw := unsafe { voidptr(u64(p.slabs[entry.slab_idx].base) + u64(entry.offset)) }
		unsafe { sys.c_memcpy(frame.data, src_raw, u64(entry.length)) }
		decoded := p.swap_codec.decompress_page(frame) or {
			p.misses++
			p.mu.unlock()
			return err
		}
		if entry.raw_length > 0 && decoded.len != entry.raw_length {
			p.misses++
			p.mu.unlock()
			return error('compressed host KV page seq=${seq_id} page=${page_idx} decoded length mismatch: ${decoded.len} != ${entry.raw_length}')
		}
		if cuda.is_cuda_enabled() && dst_dev != unsafe { nil } {
			// Stage through pinned host memory and sync before releasing so DMA never
			// touches pageable or freed memory.
			pinned := cuda.malloc_host_pinned(u64(decoded.len)) or {
				p.misses++
				p.mu.unlock()
				return err
			}
			unsafe { sys.c_memcpy(pinned, decoded.data, u64(decoded.len)) }
			mut dma_in_flight := false
			defer {
				if !dma_in_flight {
					cuda.free_host_pinned(pinned)
				}
			}
			rc := cuda.memcpy_async(dst_dev, pinned, u64(decoded.len), 1, stream)
			if rc != 0 {
				p.misses++
				p.mu.unlock()
				return error('cudaMemcpyAsync H2D failed for compressed seq=${seq_id} page=${page_idx} (rc=${rc})')
			}
			dma_in_flight = true
			// Release p.mu across blocking GPU sync so unrelated pool ops are not stalled.
			p.mu.unlock()
			sync_rc := cuda.stream_synchronize(stream)
			p.mu.@lock()
			if sync_rc != 0 {
				// Quarantine pinned staging buffer on sync failure to prevent DMA UAF,
				// retrying stream_synchronize + free on subsequent pool operations.
				queued := p.enqueue_quarantined_pinned_locked(pinned, u64(decoded.len), stream, false)
				if queued {
					eprintln('[host_kv_stream] ERROR: stream_synchronize failed after compressed H2D seq=${seq_id} page=${page_idx} (rc=${sync_rc}); quarantined pinned staging buffer (count=${p.quarantined_pinned.len})')
				} else {
					eprintln('[host_kv_stream] ERROR: stream_synchronize failed after compressed H2D seq=${seq_id} page=${page_idx} (rc=${sync_rc}); quarantine full; retaining untracked pinned staging buffer (${decoded.len}B) without free')
				}
				p.misses++
				p.mu.unlock()
				return error('stream_synchronize failed after compressed H2D seq=${seq_id} page=${page_idx} (rc=${sync_rc})')
			}
			dma_in_flight = false
			p.h2d_bytes_copied += u64(decoded.len)
			did_sync = true
		}
		out_len = decoded.len
	} else {
		src := unsafe { voidptr(u64(p.slabs[entry.slab_idx].base) + u64(entry.offset)) }
		if cuda.is_cuda_enabled() && dst_dev != unsafe { nil } {
			// kind=1 is cudaMemcpyHostToDevice
			rc := cuda.memcpy_async(dst_dev, src, u64(entry.length), 1, stream)
			if rc != 0 {
				p.mu.unlock()
				return error('cudaMemcpyAsync H2D failed for seq=${seq_id} page=${page_idx} (rc=${rc})')
			}
			p.h2d_bytes_copied += u64(entry.length)
		}
		out_len = entry.length
	}
	p.hits++
	p.restores++
	_ = p.promote_page_gdsf_locked(seq_id, page_idx)
	p.mu.unlock()
	return out_len, did_sync
}

fn (mut p HostKvStreamPool) remove_page_locked(seq_id u64, page_idx int) bool {
	key := host_kv_page_key(seq_id, page_idx)
	if entry := p.pages[key] {
		if entry.length < 0 {
			eprintln('host_kv_stream: ERROR: negative length=${entry.length} removing seq=${seq_id} page=${page_idx} slab=${entry.slab_idx}; latching write error')
			p.extent_alloc.latch_write_error()
		} else {
			_ = p.extent_alloc.free_extent(entry.slab_idx, entry.offset, u64(entry.length)) or {
				eprintln('host_kv_stream: WARN: free_extent failed removing slab=${entry.slab_idx} off=${entry.offset} len=${entry.length}: ${err}')
				p.extent_alloc.latch_write_error()
				ExtentSpan{}
			}
			p.sync_free_slots_from_extent_alloc()
			if p.used_host_bytes >= u64(entry.length) {
				p.used_host_bytes -= u64(entry.length)
			} else {
				p.used_host_bytes = 0
			}
			if entry.compressed {
				if p.swap_stored_bytes >= u64(entry.length) {
					p.swap_stored_bytes -= u64(entry.length)
				} else {
					p.swap_stored_bytes = 0
				}
			}
		}
		p.pages.delete(key)
		if p.hot_tracker.is_resident(key) {
			_ = p.hot_tracker.remove(key)
		}
		return true
	}
	return false
}

pub fn (mut p HostKvStreamPool) remove_page(seq_id u64, page_idx int) bool {
	p.mu.@lock()
	defer {
		p.mu.unlock()
	}
	return p.remove_page_locked(seq_id, page_idx)
}

pub fn (p &HostKvStreamPool) stats() HostKvPoolStats {
	mut mp := unsafe { &HostKvStreamPool(p) }
	mp.mu.@lock()
	defer {
		mp.mu.unlock()
	}
	return HostKvPoolStats{
		resident_pages:   mp.hot_tracker.resident_count()
		stored_pages:     mp.pages.len
		used_host_bytes:  mp.used_host_bytes
		max_host_bytes:   mp.max_host_bytes
		puts:             mp.puts
		hits:             mp.hits
		misses:           mp.misses
		restores:         mp.restores
		h2d_bytes_copied: mp.h2d_bytes_copied
		gdsf_evictions:   mp.gdsf_evictions
	}
}

pub fn (p &HostKvStreamPool) has_page(seq_id u64, page_idx int) bool {
	mut mp := unsafe { &HostKvStreamPool(p) }
	mp.mu.@lock()
	defer {
		mp.mu.unlock()
	}
	return host_kv_page_key(seq_id, page_idx) in mp.pages
}

// should_spill_to_disk reports whether host RAM usage plus extra_bytes crosses
// the bandwidth-calibrated spill threshold (1.0 + (1 - ssd_bw/ram_bw) / 3.0).
// Faster SSDs (threshold near 1.0) trigger proactive spilling earlier (75% of
// budget), while slow SSDs (threshold near 4/3) wait until 100% of budget.
pub fn (p &HostKvStreamPool) should_spill_to_disk(extra_bytes u64) bool {
	mut mp := unsafe { &HostKvStreamPool(p) }
	mp.mu.@lock()
	defer {
		mp.mu.unlock()
	}
	eff_max_bytes := mp.effective_max_host_bytes()
	if eff_max_bytes == 0 {
		return false
	}
	max_thresh := 1.0 + 1.0 / 3.0
	mut thresh := mp.spill_threshold
	if math.is_nan(thresh) || math.is_inf(thresh, 0) || thresh < 1.0 {
		thresh = 1.0
	} else if thresh > max_thresh {
		thresh = max_thresh
	}
	trigger_bytes := u64(f64(eff_max_bytes) * (thresh / max_thresh))
	effective_bytes := mp.used_host_bytes + extra_bytes
	return effective_bytes > 0 && effective_bytes >= trigger_bytes
}

pub fn (mut p HostKvStreamPool) touch_hot_slot(seq_id u64, page_idx int) (bool, ?u64) {
	p.mu.@lock()
	defer {
		p.mu.unlock()
	}
	return p.hot_tracker.touch(host_kv_page_key(seq_id, page_idx))
}

// reclaim_empty_slabs unmaps/frees fully unused slabs back to the OS, remaps
// surviving page and free-extent slab indices, and returns (freed_slabs, freed_bytes).
pub fn (mut p HostKvStreamPool) reclaim_empty_slabs() (int, u64) {
	p.mu.@lock()
	defer {
		p.mu.unlock()
	}
	return p.reclaim_empty_slabs_locked()
}

fn (mut p HostKvStreamPool) reclaim_empty_slabs_locked() (int, u64) {
	if p.slabs.len == 0 || p.extent_alloc.stats().active_reserves > 0 {
		return 0, 0
	}
	mut occupied := []bool{len: p.slabs.len}
	for k, entry in p.pages {
		if entry.slab_idx < 0 || entry.slab_idx >= occupied.len {
			eprintln('host_kv_stream: aborting reclaim_empty_slabs due to out-of-range slab_idx=${entry.slab_idx} on key=${k} (slabs=${occupied.len})')
			return 0, 0
		}
		occupied[entry.slab_idx] = true
	}
	// Pre-validate every live page entry maps to an occupied slab before freeing any slab.
	mut has_empty := false
	for occ in occupied {
		if !occ {
			has_empty = true
			break
		}
	}
	if !has_empty {
		return 0, 0
	}
	mut old_to_new := []int{len: p.slabs.len, init: -1}
	mut kept_slabs := []HostSlab{cap: p.slabs.len}
	mut freed_slabs := 0
	mut freed_bytes := u64(0)
	for i, mut s in p.slabs {
		if occupied[i] {
			old_to_new[i] = kept_slabs.len
			kept_slabs << s
			continue
		}
		if s.base != unsafe { nil } {
			if s.cuda_mapped {
				rc := cuda.host_free_mapped(s.base)
				if rc != 0 {
					eprintln('host_kv_stream: host_free_mapped failed during reclaim (keeping slab ${i}): rc=${rc}')
					old_to_new[i] = kept_slabs.len
					kept_slabs << s
					continue
				}
			} else {
				sys.c_free(s.base)
			}
			s.base = unsafe { nil }
			s.dev_ptr = unsafe { nil }
			freed_bytes += s.size
		}
		freed_slabs++
	}
	if freed_slabs == 0 {
		return 0, 0
	}
	mut remapped_pages := map[u64]HostPageEntry{}
	for k, entry in p.pages {
		new_idx := old_to_new[entry.slab_idx]
		remapped_pages[k] = HostPageEntry{
			seq_id:       entry.seq_id
			page_idx:     entry.page_idx
			slab_idx:     new_idx
			offset:       entry.offset
			length:       entry.length
			compressed:   entry.compressed
			raw_length:   entry.raw_length
			phash:        entry.phash
			last_access:  entry.last_access
			access_count: entry.access_count
			gdsf_base_l:  entry.gdsf_base_l
		}
	}
	old_spans := p.extent_alloc.list_free_extents_by_offset()
	prev_may_write := p.extent_alloc.may_write
	mut corrupt_extent := false
	p.extent_alloc.reset()
	for sp in old_spans {
		if sp.slab_idx < 0 || sp.slab_idx >= old_to_new.len {
			eprintln('host_kv_stream: skipping out-of-range free extent slab_idx=${sp.slab_idx} (slabs=${old_to_new.len})')
			corrupt_extent = true
			continue
		}
		new_idx := old_to_new[sp.slab_idx]
		slab_sz := p.slabs[sp.slab_idx].size
		if new_idx < 0 {
			if !occupied[sp.slab_idx] && p.slabs[sp.slab_idx].base == unsafe { nil } {
				if sp.offset > slab_sz || sp.size > slab_sz - sp.offset {
					eprintln('host_kv_stream: corrupt free extent bounds on reclaimed slab_idx=${sp.slab_idx} off=${sp.offset} sz=${sp.size} slab_sz=${slab_sz}')
					corrupt_extent = true
				}
				continue
			}
			eprintln('host_kv_stream: unexpected free extent on non-reclaimed slab_idx=${sp.slab_idx}')
			corrupt_extent = true
			continue
		}
		if sp.offset > slab_sz || sp.size > slab_sz - sp.offset {
			eprintln('host_kv_stream: corrupt free extent bounds on surviving slab_idx=${sp.slab_idx} off=${sp.offset} sz=${sp.size} slab_sz=${slab_sz}')
			corrupt_extent = true
			continue
		}
		_ = p.extent_alloc.free_extent(new_idx, sp.offset, sp.size) or {
			eprintln('host_kv_stream: extent remap failed slab=${new_idx} off=${sp.offset} sz=${sp.size}: ${err}')
			corrupt_extent = true
			ExtentSpan{}
		}
	}
	if !prev_may_write || corrupt_extent {
		p.extent_alloc.latch_write_error()
	}
	p.slabs = kept_slabs
	p.pages = remapped_pages
	p.sync_free_slots_from_extent_alloc()
	return freed_slabs, freed_bytes
}

// evict_for_pressure_with_hook evicts lowest-GDSF unpinned pages until
// target_free_bytes of page payload have been reclaimed or the pool is empty,
// invoking on_evict(seq_id, page_idx) for each evicted page, then reclaims any
// fully empty slabs back to the OS. Returns (evicted_pages, reclaimed_bytes)
// without double-counting evicted page bytes against freed slab bytes.
pub fn (mut p HostKvStreamPool) evict_for_pressure_with_hook(target_free_bytes u64, on_evict fn (u64, int)) (int, u64) {
	mut evicted_seqs := []u64{}
	mut evicted_pis := []int{}
	mut evicted_pages := 0
	mut reclaimed_page_bytes := u64(0)
	mut max_hot_ts := u64(0)
	p.mu.@lock()
	for reclaimed_page_bytes < target_free_bytes && p.pages.len > 0 {
		seq_id, page_idx := p.peek_lowest_gdsf_locked() or { break }
		entry := p.pages[host_kv_page_key(seq_id, page_idx)] or { break }
		if ev_seq, ev_pi := p.evict_lowest_gdsf_locked() {
			evicted_seqs << ev_seq
			evicted_pis << ev_pi
			evicted_pages++
			if entry.length > 0 {
				reclaimed_page_bytes += u64(entry.length)
			}
		} else {
			break
		}
	}
	_, reclaimed_slab_bytes := p.reclaim_empty_slabs_locked()
	if evicted_pages > 0 && p.hot_tracker.hot_shards != unsafe { nil } {
		max_hot_ts = p.hot_tracker.hot_shards.max_stamp()
	}
	p.mu.unlock()
	_ = p.drain_quarantined_pinned()
	reclaimed_bytes := if reclaimed_slab_bytes > reclaimed_page_bytes {
		reclaimed_slab_bytes
	} else {
		reclaimed_page_bytes
	}
	if evicted_pages > 0 && max_hot_ts > 0 {
		eprintln('[host_kv_stream] pressure evicted=${evicted_pages} reclaimed_bytes=${reclaimed_bytes} max_hot_shard_ts=${max_hot_ts}')
	}
	if voidptr(on_evict) != unsafe { nil } {
		for i in 0 .. evicted_seqs.len {
			on_evict(evicted_seqs[i], evicted_pis[i])
		}
	}
	return evicted_pages, reclaimed_bytes
}

pub fn (mut p HostKvStreamPool) free_all() {
	_ = p.drain_quarantined_pinned()
	p.mu.@lock()
	defer {
		p.mu.unlock()
	}
	if p.quarantined_pinned.len > 0 || p.quarantined_in_flight > 0 {
		eprintln('[host_kv_stream] WARN: free_all leaving quarantined=${p.quarantined_pinned.len} in_flight=${p.quarantined_in_flight} pinned buffer(s) unreleased to prevent DMA UAF')
	}
	for mut s in p.slabs {
		if s.base != unsafe { nil } {
			if s.cuda_mapped {
				rc := cuda.host_free_mapped(s.base)
				if rc != 0 {
					eprintln('host_kv_stream: host_free_mapped failed: rc=${rc}')
				}
			} else {
				sys.c_free(s.base)
			}
			s.base = unsafe { nil }
			s.dev_ptr = unsafe { nil }
		}
	}
	p.slabs = []HostSlab{}
	p.pages = map[u64]HostPageEntry{}
	p.free_slots = []HostKvSlabEntry{}
	p.extent_alloc.reset()
	p.hot_tracker.release_hot_shards()
	p.hot_tracker = new_hot_slot_tracker(p.resident_budget_pages)
	p.staged_prefill = map[u64][]int{}
	p.used_host_bytes = 0
	if p.swap_codec != unsafe { nil } {
		p.swap_codec.close()
		p.swap_codec = unsafe { nil }
	}
	p.swap_compressed_puts = 0
	p.swap_bypass_puts = 0
	p.swap_stored_bytes = 0
}

// HostChatsPool stores per-chat (gdn_state_bytes, indexer_bytes) keyed by chat_id
// with an LRU byte budget for sub-second multi-chat switching.
pub struct ChatStateSnapshot {
pub:
	chat_id         string
	gdn_state_bytes []u8
	indexer_bytes   []u8
	last_access     u64
	total_bytes     u64
}

pub struct HostChatsPool {
pub:
	max_mb    int
	max_bytes u64
pub mut:
	used_bytes u64
	tick       u64
	hits       u64
	misses     u64
	evictions  u64
	chats      map[string]ChatStateSnapshot
}

pub fn new_host_chats_pool(max_mb int) HostChatsPool {
	mb := if max_mb > 0 { max_mb } else { 0 }
	return new_host_chats_pool_bytes(u64(mb) * 1024 * 1024)
}

pub fn new_host_chats_pool_bytes(max_bytes u64) HostChatsPool {
	return HostChatsPool{
		max_mb:    int(max_bytes / (1024 * 1024))
		max_bytes: max_bytes
		chats:     map[string]ChatStateSnapshot{}
	}
}

pub const host_chats_default_max_bytes = u64(256 * 1024 * 1024)

fn (p &HostChatsPool) effective_max_bytes() u64 {
	return if p.max_bytes > 0 { p.max_bytes } else { host_chats_default_max_bytes }
}

pub fn (mut p HostChatsPool) put_chat(chat_id string, gdn_state_bytes []u8, indexer_bytes []u8) ! {
	if chat_id.len == 0 {
		return error('chat_id cannot be empty')
	}
	need := u64(gdn_state_bytes.len) + u64(indexer_bytes.len)
	eff_max_bytes := p.effective_max_bytes()
	if eff_max_bytes == 0 {
		return error('HostChatsPool budget must be positive')
	}
	if need > eff_max_bytes {
		return error('chat snapshot size ${need} exceeds HostChatsPool budget ${eff_max_bytes}')
	}
	if chat_id in p.chats {
		_ = p.remove_chat(chat_id)
	}
	for p.used_bytes + need > eff_max_bytes && p.chats.len > 0 {
		mut oldest_id := ''
		mut oldest_tick := u64(0xffffffffffffffff)
		mut oldest_bytes := u64(0)
		mut found := false
		for cid, snap in p.chats {
			if snap.last_access < oldest_tick {
				oldest_tick = snap.last_access
				oldest_id = cid
				oldest_bytes = snap.total_bytes
				found = true
			}
		}
		if !found {
			break
		}
		p.chats.delete(oldest_id)
		if p.used_bytes >= oldest_bytes {
			p.used_bytes -= oldest_bytes
		} else {
			p.used_bytes = 0
		}
		p.evictions++
	}
	p.tick++
	p.chats[chat_id] = ChatStateSnapshot{
		chat_id:         chat_id
		gdn_state_bytes: gdn_state_bytes.clone()
		indexer_bytes:   indexer_bytes.clone()
		last_access:     p.tick
		total_bytes:     need
	}
	p.used_bytes += need
}

pub fn (mut p HostChatsPool) remove_chat(chat_id string) bool {
	snap := p.chats[chat_id] or { return false }
	p.chats.delete(chat_id)
	if p.used_bytes >= snap.total_bytes {
		p.used_bytes -= snap.total_bytes
	} else {
		p.used_bytes = 0
	}
	return true
}

pub fn (mut p HostChatsPool) clear_for_pressure() (int, u64) {
	cleared := p.chats.len
	freed_bytes := p.used_bytes
	p.chats = map[string]ChatStateSnapshot{}
	p.used_bytes = 0
	if cleared > 0 {
		p.evictions += u64(cleared)
	}
	return cleared, freed_bytes
}

pub fn (p &HostChatsPool) len() int {
	return p.chats.len
}

// merge_split_kv_partials combines two (output, logsumexp) attention partials
// (e.g., host-RAM decode attention + GPU Split-KV partial).
pub fn merge_split_kv_partials(out_a []f32, lse_a f32, out_b []f32, lse_b f32) ([]f32, f32) {
	dim := if out_a.len < out_b.len { out_a.len } else { out_b.len }
	mut merged := []f32{len: dim}
	if dim == 0 {
		return merged, f32(-1e30)
	}
	ma := f64(lse_a)
	mb := f64(lse_b)
	m_max := if ma > mb { ma } else { mb }
	wa := math.exp(ma - m_max)
	wb := math.exp(mb - m_max)
	denom := wa + wb
	if denom <= 0.0 {
		return merged, f32(-1e30)
	}
	inv_d := 1.0 / denom
	for d := 0; d < dim; d++ {
		merged[d] = f32((f64(out_a[d]) * wa + f64(out_b[d]) * wb) * inv_d)
	}
	lse_merged := f32(m_max + math.log(denom))
	return merged, lse_merged
}
