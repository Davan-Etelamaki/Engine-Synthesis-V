module kv

import crypto.sha256
import cuda
import encoding.binary
import math

#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

fn C.posix_memalign(memptr &voidptr, alignment u64, size u64) int
fn C.madvise(addr voidptr, length u64, advice int) int
fn C.free(ptr voidptr)
fn C.memcpy(dst voidptr, src voidptr, n u64) voidptr

pub const host_kv_slab_bytes = u64(2 * 1024 * 1024)
pub const elastic_vmm_slab_bytes = u64(2 * 1024 * 1024)
const host_kv_madv_hugepage = 14
const elastic_vmm_synthetic_zero_handle = u64(0x7a65726f50616765)

@[inline]
pub fn host_kv_page_key(seq_id u64, page_idx int) u64 {
	// Full-avalanche mix of (seq_id, page_idx) so (seq_id, 0) never returns
	// raw seq_id or collides with (seq_id', page_idx > 0) (e.g. (1, 0) vs 1).
	p := u64(u32(page_idx))
	h := splitmix64(seq_id ^ u64(0x243f6a8885a308d3))
	return splitmix64(h ^ ((p + 1) * u64(0x9e3779b97f4a7c15)) ^ (p << 32))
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
	nodes     []HotSlotLruNode
	free_head int = -1
	lru_head  int = -1
	lru_tail  int = -1
	count     int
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
	return HotSlotTracker{
		resident_budget_pages: budget
		resident_map:          map[u64]int{}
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
		return true
	}
	return false
}

pub fn (t &HotSlotTracker) resident_count() int {
	return t.count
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
	seq_id   u64
	page_idx int
	slab_idx int
	offset   u64
	length   int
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

pub struct HostKvPoolStats {
pub:
	resident_pages   int
	stored_pages     int
	used_host_bytes  u64
	max_host_bytes   u64
	puts             u64
	hits             u64
	misses           u64
	restores         u64
	h2d_bytes_copied u64
	gdsf_evictions   u64
}

// HostKvStreamPool manages active-sequence KV pages beyond --kv-resident VRAM budget
// inside 2 MiB HugePage-advised host slabs, with hot-slot VRAM tracking and
// selected-row prefill staging (hisparse-prefill-rows).
pub struct HostKvStreamPool {
pub:
	resident_budget_pages int
	max_host_bytes        u64
	slab_bytes            u64 = host_kv_slab_bytes
pub mut:
	slabs              []HostSlab
	pages              map[u64]HostPageEntry
	free_slots         []HostKvSlabEntry
	extent_alloc       ExtentAllocator = new_extent_allocator()
	hot_tracker        HotSlotTracker
	staged_prefill     map[u64][]int
	used_host_bytes    u64
	alloc_slabs_count  int
	hugepage_advisable int
	puts               u64
	hits               u64
	misses             u64
	restores           u64
	h2d_bytes_copied   u64
	access_tick        u64
	gdsf_clock         f64
	gdsf_evictions     u64
	spill_threshold    f64 = host_spill_threshold(7.0, 64.0)
}

pub fn new_host_kv_stream_pool(resident_budget_pages int, max_host_mb int) HostKvStreamPool {
	max_bytes := if max_host_mb > 0 { u64(max_host_mb) * 1024 * 1024 } else { u64(0) }
	return HostKvStreamPool{
		resident_budget_pages: resident_budget_pages
		max_host_bytes:        max_bytes
		slab_bytes:            host_kv_slab_bytes
		slabs:                 []HostSlab{}
		pages:                 map[u64]HostPageEntry{}
		free_slots:            []HostKvSlabEntry{}
		extent_alloc:          new_extent_allocator()
		hot_tracker:           new_hot_slot_tracker(resident_budget_pages)
		staged_prefill:        map[u64][]int{}
		spill_threshold:       host_spill_threshold(7.0, 64.0)
	}
}

fn (mut p HostKvStreamPool) alloc_slab(min_size u64) !int {
	alloc_sz := if min_size > p.slab_bytes {
		((min_size + p.slab_bytes - 1) / p.slab_bytes) * p.slab_bytes
	} else {
		p.slab_bytes
	}
	if p.max_host_bytes > 0 {
		mut current_reserved := u64(0)
		for s in p.slabs {
			current_reserved += u64(s.size)
		}
		if current_reserved + u64(alloc_sz) > p.max_host_bytes {
			return error('HostKvStreamPool host RAM budget exceeded (${current_reserved + u64(alloc_sz)} > ${p.max_host_bytes})')
		}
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
		rc := C.posix_memalign(&ptr, host_kv_slab_bytes, alloc_sz)
		if rc != 0 || ptr == unsafe { nil } {
			return error('posix_memalign failed for 2 MiB host KV slab (rc=${rc})')
		}
		mad_rc := C.madvise(ptr, alloc_sz, host_kv_madv_hugepage)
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
	key := host_kv_page_key(seq_id, page_idx)
	if key in p.pages {
		p.pages[key].phash = phash
	}
}

pub fn (p &HostKvStreamPool) page_phash(seq_id u64, page_idx int) u64 {
	key := host_kv_page_key(seq_id, page_idx)
	entry := p.pages[key] or { return 0 }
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

pub fn (mut p HostKvStreamPool) put_page(seq_id u64, page_idx int, data []u8) ! {
	if data.len <= 0 {
		return error('cannot store empty host KV page')
	}
	key := host_kv_page_key(seq_id, page_idx)
	need := u64(data.len)
	p.access_tick++
	mut prev_freq := u32(0)
	if existing := p.pages[key] {
		if existing.length == data.len {
			dst := unsafe { voidptr(u64(p.slabs[existing.slab_idx].base) + u64(existing.offset)) }
			unsafe { C.memcpy(dst, data.data, need) }
			p.pages[key].last_access = p.access_tick
			p.pages[key].access_count++
			p.pages[key].gdsf_base_l = p.gdsf_clock
			p.puts++
			return
		}
		prev_freq = existing.access_count
		_ = p.extent_alloc.free_extent(existing.slab_idx, existing.offset, u64(existing.length)) or {
			ExtentSpan{}
		}
		p.sync_free_slots_from_extent_alloc()
		if p.used_host_bytes >= u64(existing.length) {
			p.used_host_bytes -= u64(existing.length)
		} else {
			p.used_host_bytes = 0
		}
		p.pages.delete(key)
	}
	ext_st := p.extent_alloc.stats()
	if ext_st.free_extents > 0 && ext_st.free_bytes >= need {
		if mut res := p.extent_alloc.reserve_best_fit(need) {
			span := res.span
			if span.slab_idx >= 0 && span.slab_idx < p.slabs.len
				&& p.slabs[span.slab_idx].base != unsafe { nil } {
				dst := unsafe { voidptr(u64(p.slabs[span.slab_idx].base) + u64(span.offset)) }
				unsafe { C.memcpy(dst, data.data, need) }
				p.extent_alloc.commit_reservation(mut res) or {
					p.extent_alloc.latch_write_error()
					return err
				}
				p.sync_free_slots_from_extent_alloc()
				p.used_host_bytes += need
				p.puts++
				p.pages[key] = HostPageEntry{
					seq_id:       seq_id
					page_idx:     page_idx
					slab_idx:     span.slab_idx
					offset:       span.offset
					length:       data.len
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
	unsafe { C.memcpy(dst, data.data, need) }
	p.slabs[target_slab].used += need
	p.used_host_bytes += u64(need)
	p.puts++
	p.pages[key] = HostPageEntry{
		seq_id:       seq_id
		page_idx:     page_idx
		slab_idx:     target_slab
		offset:       off
		length:       data.len
		last_access:  p.access_tick
		access_count: prev_freq + 1
		gdsf_base_l:  p.gdsf_clock
	}
}

pub fn (p &HostKvStreamPool) get_page(seq_id u64, page_idx int) ![]u8 {
	key := host_kv_page_key(seq_id, page_idx)
	entry := p.pages[key] or {
		return error('host KV page not found for seq=${seq_id} page=${page_idx}')
	}
	mut out := []u8{len: entry.length}
	src := unsafe { voidptr(u64(p.slabs[entry.slab_idx].base) + u64(entry.offset)) }
	unsafe { C.memcpy(out.data, src, u64(entry.length)) }
	return out
}

// gdsf_priority returns H_p = L + (freq * cost) / size for a host-resident page.
pub fn (p &HostKvStreamPool) gdsf_priority(seq_id u64, page_idx int) ?f64 {
	entry := p.pages[host_kv_page_key(seq_id, page_idx)] or { return none }
	freq := if entry.access_count > 0 { entry.access_count } else { u32(1) }
	size_p := if entry.length > 0 { entry.length } else { 1 }
	return compute_gdsf_priority(entry.gdsf_base_l, freq, 1.0, size_p)
}

// promote_page_gdsf increments access frequency and refreshes the GDSF base clock
// for a host-resident page upon hit or restore.
pub fn (mut p HostKvStreamPool) promote_page_gdsf(seq_id u64, page_idx int) f64 {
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
	return compute_gdsf_priority(entry.gdsf_base_l, entry.access_count, 1.0, size_p)
}

// peek_lowest_gdsf returns the (seq_id, page_idx) of the host-resident page
// with the lowest GDSF priority without removing it so callers can spill it to
// DiskTier before eviction.
pub fn (p &HostKvStreamPool) peek_lowest_gdsf() ?(u64, int) {
	if p.pages.len == 0 {
		return none
	}
	mut best_seq := u64(0)
	mut best_pi := 0
	mut best_h := f64(1e300)
	mut best_tick := u64(0xffffffffffffffff)
	mut found := false
	for _, entry in p.pages {
		h_p := p.gdsf_priority(entry.seq_id, entry.page_idx) or { continue }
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

// evict_lowest_gdsf evicts the host-resident page with the lowest GDSF priority
// (tie-breaking on oldest last_access), advances gdsf_clock, and returns its key tuple.
pub fn (mut p HostKvStreamPool) evict_lowest_gdsf() ?(u64, int) {
	if best_seq, best_pi := p.peek_lowest_gdsf() {
		if h_p := p.gdsf_priority(best_seq, best_pi) {
			if h_p > p.gdsf_clock {
				p.gdsf_clock = h_p
			}
		}
		if p.remove_page(best_seq, best_pi) {
			p.gdsf_evictions++
			return best_seq, best_pi
		}
	}
	return none
}

pub fn (mut p HostKvStreamPool) get_page_tracked(seq_id u64, page_idx int) ![]u8 {
	bytes := p.get_page(seq_id, page_idx) or {
		p.misses++
		return err
	}
	_ = p.promote_page_gdsf(seq_id, page_idx)
	p.hits++
	p.restores++
	return bytes
}

pub fn (mut p HostKvStreamPool) get_page_h2d_async(seq_id u64, page_idx int, dst_dev voidptr, stream cuda.Stream) !int {
	key := host_kv_page_key(seq_id, page_idx)
	entry := p.pages[key] or {
		p.misses++
		return error('host KV page not found for seq=${seq_id} page=${page_idx}')
	}
	src := unsafe { voidptr(u64(p.slabs[entry.slab_idx].base) + u64(entry.offset)) }
	if cuda.is_cuda_enabled() && dst_dev != unsafe { nil } {
		// kind=1 is cudaMemcpyHostToDevice
		rc := cuda.memcpy_async(dst_dev, src, u64(entry.length), 1, stream)
		if rc != 0 {
			return error('cudaMemcpyAsync H2D failed for seq=${seq_id} page=${page_idx} (rc=${rc})')
		}
		p.h2d_bytes_copied += u64(entry.length)
	}
	_ = p.promote_page_gdsf(seq_id, page_idx)
	p.hits++
	p.restores++
	return entry.length
}

pub fn (mut p HostKvStreamPool) remove_page(seq_id u64, page_idx int) bool {
	key := host_kv_page_key(seq_id, page_idx)
	if entry := p.pages[key] {
		_ = p.extent_alloc.free_extent(entry.slab_idx, entry.offset, u64(entry.length)) or {
			ExtentSpan{}
		}
		p.sync_free_slots_from_extent_alloc()
		if p.used_host_bytes >= u64(entry.length) {
			p.used_host_bytes -= u64(entry.length)
		} else {
			p.used_host_bytes = 0
		}
		p.pages.delete(key)
		if p.hot_tracker.is_resident(key) {
			_ = p.hot_tracker.remove(key)
		}
		return true
	}
	return false
}

pub fn (p &HostKvStreamPool) stats() HostKvPoolStats {
	return HostKvPoolStats{
		resident_pages:   p.hot_tracker.resident_count()
		stored_pages:     p.pages.len
		used_host_bytes:  p.used_host_bytes
		max_host_bytes:   p.max_host_bytes
		puts:             p.puts
		hits:             p.hits
		misses:           p.misses
		restores:         p.restores
		h2d_bytes_copied: p.h2d_bytes_copied
		gdsf_evictions:   p.gdsf_evictions
	}
}

pub fn (p &HostKvStreamPool) has_page(seq_id u64, page_idx int) bool {
	return host_kv_page_key(seq_id, page_idx) in p.pages
}

// should_spill_to_disk reports whether host RAM usage plus extra_bytes crosses
// the bandwidth-calibrated spill threshold (1.0 + (1 - ssd_bw/ram_bw) / 3.0).
// Faster SSDs (threshold near 1.0) trigger proactive spilling earlier (75% of
// budget), while slow SSDs (threshold near 4/3) wait until 100% of budget.
pub fn (p &HostKvStreamPool) should_spill_to_disk(extra_bytes u64) bool {
	if p.max_host_bytes == 0 {
		return false
	}
	max_thresh := 1.0 + 1.0 / 3.0
	mut thresh := p.spill_threshold
	if math.is_nan(thresh) || math.is_inf(thresh, 0) || thresh < 1.0 {
		thresh = 1.0
	} else if thresh > max_thresh {
		thresh = max_thresh
	}
	trigger_bytes := u64(f64(p.max_host_bytes) * (thresh / max_thresh))
	effective_bytes := p.used_host_bytes + extra_bytes
	return effective_bytes > 0 && effective_bytes >= trigger_bytes
}

pub fn (mut p HostKvStreamPool) touch_hot_slot(seq_id u64, page_idx int) (bool, ?u64) {
	return p.hot_tracker.touch(host_kv_page_key(seq_id, page_idx))
}

pub fn (mut p HostKvStreamPool) free_all() {
	for mut s in p.slabs {
		if s.base != unsafe { nil } {
			if s.cuda_mapped {
				rc := cuda.host_free_mapped(s.base)
				if rc != 0 {
					eprintln('host_kv_stream: host_free_mapped failed: rc=${rc}')
				}
			} else {
				C.free(s.base)
			}
			s.base = unsafe { nil }
			s.dev_ptr = unsafe { nil }
		}
	}
	p.slabs = []HostSlab{}
	p.pages = map[u64]HostPageEntry{}
	p.free_slots = []HostKvSlabEntry{}
	p.extent_alloc.reset()
	p.hot_tracker = new_hot_slot_tracker(p.resident_budget_pages)
	p.staged_prefill = map[u64][]int{}
	p.used_host_bytes = 0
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

pub fn (p &HostChatsPool) len() int {
	return p.chats.len
}

pub struct ColdPrefixFramePayload {
pub:
	header          RadixFrameHeader
	kv_bytes        []u8
	index_bytes     []u8
	recurrent_bytes []u8
}

fn compute_cold_frame_payload_sha256(kv_bytes []u8, index_bytes []u8, recurrent_bytes []u8) [32]u8 {
	mut h := sha256.new()
	h.write('esv-cold-frame-v1\x00'.bytes()) or { panic('cold frame sha256 domain failed: ${err}') }
	mut lens := []u8{len: 24}
	binary.little_endian_put_u64(mut lens[0..8], u64(kv_bytes.len))
	binary.little_endian_put_u64(mut lens[8..16], u64(index_bytes.len))
	binary.little_endian_put_u64(mut lens[16..24], u64(recurrent_bytes.len))
	h.write(lens) or { panic('cold frame sha256 len write failed: ${err}') }
	if kv_bytes.len > 0 {
		h.write(kv_bytes) or { panic('cold frame sha256 kv write failed: ${err}') }
	}
	if index_bytes.len > 0 {
		h.write(index_bytes) or { panic('cold frame sha256 idx write failed: ${err}') }
	}
	if recurrent_bytes.len > 0 {
		h.write(recurrent_bytes) or { panic('cold frame sha256 rec write failed: ${err}') }
	}
	digest := h.sum([]u8{})
	mut out := [32]u8{}
	for i := 0; i < 32 && i < digest.len; i++ {
		out[i] = digest[i]
	}
	return out
}

// put_radix_cold_frame serializes a 160-byte SHA-256-bound cold-node frame header
// together with its KV, index, and recurrent payloads into HostChatsPool.
pub fn (mut p HostChatsPool) put_radix_cold_frame(chat_id string, rt &RadixTree, node_idx int, page_tokens u32, kv_bytes []u8, index_bytes []u8, recurrent_bytes []u8) ! {
	payload_sha := compute_cold_frame_payload_sha256(kv_bytes, index_bytes, recurrent_bytes)
	hdr := rt.export_node_frame_header(node_idx, page_tokens, u64(kv_bytes.len),
		u64(index_bytes.len), u64(recurrent_bytes.len), payload_sha)!
	mut packed_state := []u8{len: radix_frame_header_bytes + kv_bytes.len + recurrent_bytes.len}
	for i := 0; i < radix_frame_header_bytes; i++ {
		packed_state[i] = hdr[i]
	}
	if kv_bytes.len > 0 {
		unsafe {
			C.memcpy(voidptr(u64(packed_state.data) + u64(radix_frame_header_bytes)),
				kv_bytes.data, kv_bytes.len)
		}
	}
	if recurrent_bytes.len > 0 {
		rec_off := u64(radix_frame_header_bytes + kv_bytes.len)
		unsafe {
			C.memcpy(voidptr(u64(packed_state.data) + rec_off), recurrent_bytes.data,
				recurrent_bytes.len)
		}
	}
	p.put_chat(chat_id, packed_state, index_bytes)!
}

// get_radix_cold_frame restores and verifies a 160-byte cold-node frame against
// rt's live node key chain and payload SHA-256 digest (fail-closed on any tampering).
pub fn (mut p HostChatsPool) get_radix_cold_frame(chat_id string, rt &RadixTree, node_idx int) !ColdPrefixFramePayload {
	snap := p.chats[chat_id] or {
		p.misses++
		return error('get_radix_cold_frame: missing chat_id ${chat_id}')
	}
	if snap.gdn_state_bytes.len < radix_frame_header_bytes {
		return error('get_radix_cold_frame: short cold frame (${snap.gdn_state_bytes.len} < ${radix_frame_header_bytes})')
	}
	hdr := rt.validate_node_frame_header(node_idx, snap.gdn_state_bytes[..radix_frame_header_bytes])!
	state_body := snap.gdn_state_bytes.len - radix_frame_header_bytes
	if hdr.kv_bytes > u64(state_body) || hdr.recurrent_bytes != u64(state_body) - hdr.kv_bytes {
		return error('get_radix_cold_frame: state payload length mismatch for chat_id ${chat_id}')
	}
	if hdr.index_bytes != u64(snap.indexer_bytes.len) {
		return error('get_radix_cold_frame: index payload length mismatch for chat_id ${chat_id}')
	}
	kv_end := radix_frame_header_bytes + int(hdr.kv_bytes)
	kv_out := snap.gdn_state_bytes[radix_frame_header_bytes..kv_end].clone()
	rec_out := snap.gdn_state_bytes[kv_end..].clone()
	idx_out := snap.indexer_bytes.clone()
	got_sha := compute_cold_frame_payload_sha256(kv_out, idx_out, rec_out)
	if got_sha != hdr.payload_sha256 {
		return error('get_radix_cold_frame: payload SHA-256 mismatch for chat_id ${chat_id}')
	}
	p.tick++
	p.hits++
	p.chats[chat_id] = ChatStateSnapshot{
		...snap
		last_access: p.tick
	}
	return ColdPrefixFramePayload{
		header:          hdr
		kv_bytes:        kv_out
		index_bytes:     idx_out
		recurrent_bytes: rec_out
	}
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
