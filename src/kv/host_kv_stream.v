module kv

import cuda
import math
import os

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
	return (seq_id << 24) ^ u64(u32(page_idx))
}

// HotSlotTracker tracks VRAM-resident KV pages within the --kv-resident budget.
pub struct HotSlotTracker {
pub:
	resident_budget_pages int
pub mut:
	resident_map map[u64]u64
	tick         u64
	hits         u64
	misses       u64
	evictions    u64
}

pub fn new_hot_slot_tracker(resident_budget_pages int) HotSlotTracker {
	budget := if resident_budget_pages > 0 { resident_budget_pages } else { 0 }
	return HotSlotTracker{
		resident_budget_pages: budget
		resident_map:          map[u64]u64{}
	}
}

pub fn (mut t HotSlotTracker) touch(page_key u64) (bool, ?u64) {
	t.tick++
	if page_key in t.resident_map {
		t.resident_map[page_key] = t.tick
		t.hits++
		return true, none
	}
	t.misses++
	if t.resident_budget_pages <= 0 {
		return false, none
	}
	mut evicted := ?u64(none)
	if t.resident_map.len >= t.resident_budget_pages {
		mut oldest_key := u64(0)
		mut oldest_tick := u64(0xffffffffffffffff)
		mut found := false
		for k, ts in t.resident_map {
			if ts < oldest_tick {
				oldest_tick = ts
				oldest_key = k
				found = true
			}
		}
		if found {
			t.resident_map.delete(oldest_key)
			t.evictions++
			evicted = oldest_key
		}
	}
	t.resident_map[page_key] = t.tick
	return false, evicted
}

pub fn (t &HotSlotTracker) is_resident(page_key u64) bool {
	return page_key in t.resident_map
}

pub fn (mut t HotSlotTracker) remove(page_key u64) bool {
	if page_key in t.resident_map {
		t.resident_map.delete(page_key)
		return true
	}
	return false
}

pub fn (t &HotSlotTracker) resident_count() int {
	return t.resident_map.len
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
}

pub fn new_host_kv_stream_pool(resident_budget_pages int, max_host_mb int) HostKvStreamPool {
	max_bytes := if max_host_mb > 0 { u64(max_host_mb) * 1024 * 1024 } else { u64(0) }
	return HostKvStreamPool{
		resident_budget_pages: resident_budget_pages
		max_host_bytes:        max_bytes
		slab_bytes:            host_kv_slab_bytes
		slabs:                 []HostSlab{}
		pages:                 map[u64]HostPageEntry{}
		hot_tracker:           new_hot_slot_tracker(resident_budget_pages)
		staged_prefill:        map[u64][]int{}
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

pub fn (mut p HostKvStreamPool) put_page(seq_id u64, page_idx int, data []u8) ! {
	if data.len <= 0 {
		return error('cannot store empty host KV page')
	}
	key := host_kv_page_key(seq_id, page_idx)
	need := u64(data.len)
	if existing := p.pages[key] {
		if existing.length == data.len {
			dst := unsafe { voidptr(u64(p.slabs[existing.slab_idx].base) + u64(existing.offset)) }
			unsafe { C.memcpy(dst, data.data, need) }
			p.puts++
			return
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
		seq_id:   seq_id
		page_idx: page_idx
		slab_idx: target_slab
		offset:   off
		length:   data.len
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

pub fn (mut p HostKvStreamPool) get_page_tracked(seq_id u64, page_idx int) ![]u8 {
	bytes := p.get_page(seq_id, page_idx) or {
		p.misses++
		return err
	}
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
	p.hits++
	p.restores++
	return entry.length
}

pub fn (mut p HostKvStreamPool) remove_page(seq_id u64, page_idx int) bool {
	key := host_kv_page_key(seq_id, page_idx)
	if key in p.pages {
		p.pages.delete(key)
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
	}
}

pub fn (p &HostKvStreamPool) has_page(seq_id u64, page_idx int) bool {
	return host_kv_page_key(seq_id, page_idx) in p.pages
}

pub fn (mut p HostKvStreamPool) touch_hot_slot(seq_id u64, page_idx int) (bool, ?u64) {
	return p.hot_tracker.touch(host_kv_page_key(seq_id, page_idx))
}

pub fn (mut p HostKvStreamPool) stage_prefill_rows(seq_id u64, row_indices []int) {
	mut sorted := row_indices.clone()
	sorted.sort()
	mut dedup := []int{cap: sorted.len}
	for r in sorted {
		if r < 0 {
			continue
		}
		if dedup.len == 0 || dedup[dedup.len - 1] != r {
			dedup << r
		}
	}
	p.staged_prefill[seq_id] = dedup
}

pub fn (p &HostKvStreamPool) get_staged_prefill_rows(seq_id u64) []int {
	if rows := p.staged_prefill[seq_id] {
		return rows.clone()
	}
	return []int{}
}

pub fn (mut p HostKvStreamPool) clear_staged_prefill_rows(seq_id u64) {
	p.staged_prefill.delete(seq_id)
}

pub fn (mut p HostKvStreamPool) free_all() {
	for mut s in p.slabs {
		if s.base != unsafe { nil } {
			if s.cuda_mapped {
				_ = cuda.host_free_mapped(s.base)
			} else {
				C.free(s.base)
			}
			s.base = unsafe { nil }
			s.dev_ptr = unsafe { nil }
		}
	}
	p.slabs = []HostSlab{}
	p.pages = map[u64]HostPageEntry{}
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
	return HostChatsPool{
		max_mb:    mb
		max_bytes: u64(mb) * 1024 * 1024
		chats:     map[string]ChatStateSnapshot{}
	}
}

pub fn new_host_chats_pool_bytes(max_bytes u64) HostChatsPool {
	return HostChatsPool{
		max_mb:    int(max_bytes / (1024 * 1024))
		max_bytes: max_bytes
		chats:     map[string]ChatStateSnapshot{}
	}
}

pub fn (mut p HostChatsPool) put_chat(chat_id string, gdn_state_bytes []u8, indexer_bytes []u8) ! {
	if chat_id.len == 0 {
		return error('chat_id cannot be empty')
	}
	need := u64(gdn_state_bytes.len) + u64(indexer_bytes.len)
	if p.max_bytes > 0 && need > p.max_bytes {
		return error('chat snapshot size ${need} exceeds HostChatsPool budget ${p.max_bytes}')
	}
	if existing := p.chats[chat_id] {
		if p.used_bytes >= existing.total_bytes {
			p.used_bytes -= existing.total_bytes
		} else {
			p.used_bytes = 0
		}
		p.chats.delete(chat_id)
	}
	if p.max_bytes > 0 {
		for p.used_bytes + need > p.max_bytes && p.chats.len > 0 {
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

pub fn (mut p HostChatsPool) get_chat(chat_id string) ?ChatStateSnapshot {
	snap := p.chats[chat_id] or {
		p.misses++
		return none
	}
	p.tick++
	p.hits++
	updated := ChatStateSnapshot{
		chat_id:         snap.chat_id
		gdn_state_bytes: snap.gdn_state_bytes
		indexer_bytes:   snap.indexer_bytes
		last_access:     p.tick
		total_bytes:     snap.total_bytes
	}
	p.chats[chat_id] = updated
	return updated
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

// host_decode_attn_f32 computes exact online-softmax attention over host-RAM KV pages
// and returns (output_vec, logsumexp) so it merges cleanly with GPU Split-KV partials.
pub fn host_decode_attn_f32(q []f32, k_pages [][]f32, v_pages [][]f32, head_dim int, scale f32) ([]f32, f32) {
	if head_dim <= 0 || q.len < head_dim || k_pages.len == 0 || v_pages.len == 0 {
		return []f32{len: if head_dim > 0 { head_dim } else { 0 }}, f32(-1e30)
	}
	n_pages := if k_pages.len < v_pages.len { k_pages.len } else { v_pages.len }
	mut acc := []f64{len: head_dim}
	mut m := -1.0e300
	mut l := 0.0
	scale_f64 := f64(scale)

	for p := 0; p < n_pages; p++ {
		kp := k_pages[p]
		vp := v_pages[p]
		n_k := kp.len / head_dim
		n_v := vp.len / head_dim
		n_tok := if n_k < n_v { n_k } else { n_v }
		for t := 0; t < n_tok; t++ {
			base := t * head_dim
			mut dot := 0.0
			for d := 0; d < head_dim; d++ {
				dot += f64(q[d]) * f64(kp[base + d])
			}
			score := dot * scale_f64
			if score > m {
				alpha := if l > 0.0 { math.exp(m - score) } else { 0.0 }
				for d := 0; d < head_dim; d++ {
					acc[d] = acc[d] * alpha + f64(vp[base + d])
				}
				l = l * alpha + 1.0
				m = score
			} else {
				w := math.exp(score - m)
				for d := 0; d < head_dim; d++ {
					acc[d] += w * f64(vp[base + d])
				}
				l += w
			}
		}
	}

	mut out := []f32{len: head_dim}
	if l <= 0.0 {
		return out, f32(-1e30)
	}
	inv_l := 1.0 / l
	for d := 0; d < head_dim; d++ {
		out[d] = f32(acc[d] * inv_l)
	}
	lse := f32(m + math.log(l))
	return out, lse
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

// ElasticVmmPool tracks 2 MiB granularity retained virtual/physical slabs using
// a sparse slab_id -> physical handle table and a single shared physical zero page
// mapped across all unallocated virtual slabs (CUDA Graph / speculative read safe),
// backed by CUDA Driver VMM with clean fallback when !cuda.vmm_available().
pub struct ElasticVmmPool {
pub:
	slab_bytes u64 = elastic_vmm_slab_bytes
	max_slabs  int
pub mut:
	reserved_slabs        int
	active_slabs          int
	free_retained_slabs   int
	peak_slabs            int
	total_allocs          u64
	total_releases        u64
	total_reclaims        u64
	vmm_backed            bool
	va_base               u64
	va_reserved_bytes     u64
	zero_page_handle      u64
	mapped_phys           map[int]u64
	active_slab_ids       map[int]bool
	retained_free_ids     []int
	next_synthetic_handle u64 = 1
}

pub fn new_elastic_vmm_pool(max_bytes u64) ElasticVmmPool {
	mut slab_sz := elastic_vmm_slab_bytes
	if cuda.vmm_available() {
		if gran := cuda.vmm_alloc_granularity(0) {
			if gran > slab_sz {
				slab_sz = gran
			} else if gran > 0 && slab_sz % gran != 0 {
				slab_sz = ((slab_sz + gran - 1) / gran) * gran
			}
		}
	}
	max_s := int(max_bytes / slab_sz)
	eff_max := if max_s > 0 { max_s } else { 0 }
	mut pool := ElasticVmmPool{
		slab_bytes:            slab_sz
		max_slabs:             eff_max
		mapped_phys:           map[int]u64{}
		active_slab_ids:       map[int]bool{}
		retained_free_ids:     []int{}
		next_synthetic_handle: 1
	}
	if eff_max > 0 {
		pool.zero_page_handle = elastic_vmm_synthetic_zero_handle
	}
	if eff_max > 0 && cuda.vmm_available() {
		va_sz := u64(eff_max) * slab_sz
		if va := cuda.vmm_reserve_va(va_sz, slab_sz) {
			if zero_h := cuda.vmm_create_physical(slab_sz, 0) {
				mut mapped_zero := 0
				mut zero_ok := true
				for i := 0; i < eff_max; i++ {
					chunk_va := va + u64(i) * slab_sz
					if cuda.vmm_map_chunk(chunk_va, slab_sz, zero_h, 0) != 0 {
						zero_ok = false
						break
					}
					mapped_zero++
				}
				if zero_ok {
					if cuda.is_cuda_enabled() {
						_ = cuda.memset_async(unsafe { voidptr(va) }, 0, slab_sz, cuda.Stream(unsafe { nil }))
					}
					pool.va_base = va
					pool.va_reserved_bytes = va_sz
					pool.zero_page_handle = zero_h
					pool.vmm_backed = true
				} else {
					for i := 0; i < mapped_zero; i++ {
						_ = cuda.vmm_unmap_chunk(va + u64(i) * slab_sz, slab_sz)
					}
					_ = cuda.vmm_release_physical(zero_h)
					_ = cuda.vmm_free_va(va, va_sz)
				}
			} else {
				_ = cuda.vmm_free_va(va, va_sz)
			}
		}
	}
	return pool
}

fn (mut v ElasticVmmPool) remove_retained_free_id(slab_id int) bool {
	for i := 0; i < v.retained_free_ids.len; i++ {
		if v.retained_free_ids[i] == slab_id {
			v.retained_free_ids.delete(i)
			return true
		}
	}
	return false
}

fn (v &ElasticVmmPool) find_unmapped_slab_id() int {
	if v.max_slabs <= 0 {
		return -1
	}
	for sid := 0; sid < v.max_slabs; sid++ {
		if sid !in v.mapped_phys {
			return sid
		}
	}
	return -1
}

// map_slab maps a specific virtual slab index to a real physical allocation (or
// reclaims it from the retained free list) without disturbing any other slab.
pub fn (mut v ElasticVmmPool) map_slab(slab_id int) !u64 {
	if slab_id < 0 || (v.max_slabs > 0 && slab_id >= v.max_slabs) {
		return error('ElasticVmmPool slab_id ${slab_id} out of range [0, ${v.max_slabs})')
	}
	if slab_id in v.active_slab_ids {
		return error('ElasticVmmPool slab_id ${slab_id} is already active')
	}
	if existing_h := v.mapped_phys[slab_id] {
		if v.remove_retained_free_id(slab_id) {
			v.free_retained_slabs--
		}
		v.active_slab_ids[slab_id] = true
		v.active_slabs++
		v.total_allocs++
		if v.active_slabs > v.peak_slabs {
			v.peak_slabs = v.active_slabs
		}
		return existing_h
	}
	if v.max_slabs > 0 && v.reserved_slabs + 1 > v.max_slabs {
		return error('ElasticVmmPool budget exceeded: reserved=${v.reserved_slabs} + new=1 > max=${v.max_slabs}')
	}
	mut handle := u64(0)
	if v.vmm_backed {
		chunk_va := v.va_base + u64(slab_id) * v.slab_bytes
		handle = cuda.vmm_create_physical(v.slab_bytes, 0)!
		_ = cuda.vmm_unmap_chunk(chunk_va, v.slab_bytes)
		if cuda.vmm_map_chunk(chunk_va, v.slab_bytes, handle, 0) != 0 {
			_ = cuda.vmm_unmap_chunk(chunk_va, v.slab_bytes)
			if v.zero_page_handle != 0 {
				_ = cuda.vmm_map_chunk(chunk_va, v.slab_bytes, v.zero_page_handle, 0)
			}
			_ = cuda.vmm_release_physical(handle)
			return error('cuda.vmm_map_chunk failed for slab ${slab_id}')
		}
	} else {
		handle = v.next_synthetic_handle
		v.next_synthetic_handle++
	}
	v.mapped_phys[slab_id] = handle
	v.active_slab_ids[slab_id] = true
	v.reserved_slabs++
	v.active_slabs++
	v.total_allocs++
	if v.active_slabs > v.peak_slabs {
		v.peak_slabs = v.active_slabs
	}
	return handle
}

// release_slab marks a specific live slab as retained-free so it can be reused
// immediately or selectively reclaimed by reclaim_to_budget without touching live slabs.
pub fn (mut v ElasticVmmPool) release_slab(slab_id int) bool {
	if slab_id !in v.active_slab_ids {
		return false
	}
	v.active_slab_ids.delete(slab_id)
	v.retained_free_ids << slab_id
	v.active_slabs--
	v.free_retained_slabs++
	v.total_releases++
	return true
}

// unmap_slab immediately unmaps a specific virtual slab, restores the shared
// physical zero page at its VA range, and releases its physical handle.
pub fn (mut v ElasticVmmPool) unmap_slab(slab_id int) bool {
	handle := v.mapped_phys[slab_id] or { return false }
	if slab_id in v.active_slab_ids {
		v.active_slab_ids.delete(slab_id)
		v.active_slabs--
		v.total_releases++
	} else if v.remove_retained_free_id(slab_id) {
		v.free_retained_slabs--
	}
	v.mapped_phys.delete(slab_id)
	if v.vmm_backed {
		chunk_va := v.va_base + u64(slab_id) * v.slab_bytes
		_ = cuda.vmm_unmap_chunk(chunk_va, v.slab_bytes)
		if v.zero_page_handle != 0 {
			_ = cuda.vmm_map_chunk(chunk_va, v.slab_bytes, v.zero_page_handle, 0)
		}
		_ = cuda.vmm_release_physical(handle)
	}
	v.reserved_slabs--
	v.total_reclaims++
	return true
}

// resolve_slab_handle returns the physical allocation handle backing virtual
// slab_id: its dedicated handle if mapped, or zero_page_handle if unallocated.
pub fn (v &ElasticVmmPool) resolve_slab_handle(slab_id int) u64 {
	if slab_id < 0 || (v.max_slabs > 0 && slab_id >= v.max_slabs) {
		return 0
	}
	if h := v.mapped_phys[slab_id] {
		return h
	}
	return v.zero_page_handle
}

// is_slab_zero_backed reports whether an in-bounds virtual slab currently maps
// to the shared physical zero page.
pub fn (v &ElasticVmmPool) is_slab_zero_backed(slab_id int) bool {
	if slab_id < 0 || (v.max_slabs > 0 && slab_id >= v.max_slabs) {
		return false
	}
	return slab_id !in v.mapped_phys && v.zero_page_handle != 0
}

// live_physical_slab_count returns the number of dedicated physical slabs
// currently mapped in mapped_phys (excluding the shared zero page).
pub fn (v &ElasticVmmPool) live_physical_slab_count() int {
	return v.mapped_phys.len
}

// total_physical_alloc_count returns live_physical_slab_count + 1 for the
// shared physical zero page when present.
pub fn (v &ElasticVmmPool) total_physical_alloc_count() int {
	return v.mapped_phys.len + if v.zero_page_handle != 0 { 1 } else { 0 }
}

pub fn (mut v ElasticVmmPool) reserve_slabs(count int) !int {
	if count <= 0 {
		return v.active_slabs
	}
	reuse := if count < v.free_retained_slabs { count } else { v.free_retained_slabs }
	need_new := count - reuse
	if v.max_slabs > 0 && v.reserved_slabs + need_new > v.max_slabs {
		return error('ElasticVmmPool budget exceeded: reserved=${v.reserved_slabs} + new=${need_new} > max=${v.max_slabs}')
	}
	mut newly_mapped := []int{cap: need_new}
	for _ in 0 .. need_new {
		sid := v.find_unmapped_slab_id()
		if sid < 0 {
			for rb_sid in newly_mapped {
				if rb_h := v.mapped_phys[rb_sid] {
					v.mapped_phys.delete(rb_sid)
					if v.vmm_backed {
						rb_va := v.va_base + u64(rb_sid) * v.slab_bytes
						_ = cuda.vmm_unmap_chunk(rb_va, v.slab_bytes)
						if v.zero_page_handle != 0 {
							_ = cuda.vmm_map_chunk(rb_va, v.slab_bytes, v.zero_page_handle, 0)
						}
						_ = cuda.vmm_release_physical(rb_h)
					}
				}
			}
			return error('ElasticVmmPool has no unmapped virtual slab slots available')
		}
		mut handle := u64(0)
		if v.vmm_backed {
			chunk_va := v.va_base + u64(sid) * v.slab_bytes
			handle = cuda.vmm_create_physical(v.slab_bytes, 0) or {
				for rb_sid in newly_mapped {
					if rb_h := v.mapped_phys[rb_sid] {
						v.mapped_phys.delete(rb_sid)
						rb_va := v.va_base + u64(rb_sid) * v.slab_bytes
						_ = cuda.vmm_unmap_chunk(rb_va, v.slab_bytes)
						if v.zero_page_handle != 0 {
							_ = cuda.vmm_map_chunk(rb_va, v.slab_bytes, v.zero_page_handle, 0)
						}
						_ = cuda.vmm_release_physical(rb_h)
					}
				}
				return err
			}
			_ = cuda.vmm_unmap_chunk(chunk_va, v.slab_bytes)
			if cuda.vmm_map_chunk(chunk_va, v.slab_bytes, handle, 0) != 0 {
				_ = cuda.vmm_unmap_chunk(chunk_va, v.slab_bytes)
				if v.zero_page_handle != 0 {
					_ = cuda.vmm_map_chunk(chunk_va, v.slab_bytes, v.zero_page_handle, 0)
				}
				_ = cuda.vmm_release_physical(handle)
				for rb_sid in newly_mapped {
					if rb_h := v.mapped_phys[rb_sid] {
						v.mapped_phys.delete(rb_sid)
						rb_va := v.va_base + u64(rb_sid) * v.slab_bytes
						_ = cuda.vmm_unmap_chunk(rb_va, v.slab_bytes)
						if v.zero_page_handle != 0 {
							_ = cuda.vmm_map_chunk(rb_va, v.slab_bytes, v.zero_page_handle, 0)
						}
						_ = cuda.vmm_release_physical(rb_h)
					}
				}
				return error('cuda.vmm_map_chunk failed for slab ${sid}')
			}
		} else {
			handle = v.next_synthetic_handle
			v.next_synthetic_handle++
		}
		v.mapped_phys[sid] = handle
		newly_mapped << sid
	}
	for _ in 0 .. reuse {
		if v.retained_free_ids.len == 0 {
			break
		}
		sid := v.retained_free_ids.pop()
		v.active_slab_ids[sid] = true
	}
	for sid in newly_mapped {
		v.active_slab_ids[sid] = true
	}
	v.free_retained_slabs -= reuse
	v.reserved_slabs += need_new
	v.active_slabs += count
	v.total_allocs += u64(count)
	if v.active_slabs > v.peak_slabs {
		v.peak_slabs = v.active_slabs
	}
	return v.active_slabs
}

pub fn (mut v ElasticVmmPool) release_slabs(count int) int {
	if count <= 0 || v.active_slabs <= 0 {
		return 0
	}
	rel := if count < v.active_slabs { count } else { v.active_slabs }
	mut ids := []int{cap: v.active_slab_ids.len}
	for sid, _ in v.active_slab_ids {
		ids << sid
	}
	ids.sort()
	mut released := 0
	for i := ids.len - 1; i >= 0 && released < rel; i-- {
		if v.release_slab(ids[i]) {
			released++
		}
	}
	return released
}

pub fn (mut v ElasticVmmPool) reclaim_to_budget(budget_slabs int) int {
	target := if budget_slabs > 0 { budget_slabs } else { 0 }
	if v.reserved_slabs <= target || v.free_retained_slabs <= 0 {
		return 0
	}
	excess := v.reserved_slabs - target
	reclaim := if excess < v.free_retained_slabs { excess } else { v.free_retained_slabs }
	mut reclaimed := 0
	for _ in 0 .. reclaim {
		if v.retained_free_ids.len == 0 {
			break
		}
		sid := v.retained_free_ids.pop()
		handle := v.mapped_phys[sid] or { continue }
		v.mapped_phys.delete(sid)
		if v.vmm_backed {
			chunk_va := v.va_base + u64(sid) * v.slab_bytes
			_ = cuda.vmm_unmap_chunk(chunk_va, v.slab_bytes)
			if v.zero_page_handle != 0 {
				_ = cuda.vmm_map_chunk(chunk_va, v.slab_bytes, v.zero_page_handle, 0)
			}
			_ = cuda.vmm_release_physical(handle)
		}
		v.free_retained_slabs--
		v.reserved_slabs--
		v.total_reclaims++
		reclaimed++
	}
	return reclaimed
}

pub fn (mut v ElasticVmmPool) close() {
	if v.vmm_backed {
		for sid := 0; sid < v.max_slabs; sid++ {
			chunk_va := v.va_base + u64(sid) * v.slab_bytes
			_ = cuda.vmm_unmap_chunk(chunk_va, v.slab_bytes)
		}
		for _, handle in v.mapped_phys {
			_ = cuda.vmm_release_physical(handle)
		}
		if v.zero_page_handle != 0 {
			_ = cuda.vmm_release_physical(v.zero_page_handle)
		}
		if v.va_base != 0 {
			_ = cuda.vmm_free_va(v.va_base, v.va_reserved_bytes)
			v.va_base = 0
		}
		v.vmm_backed = false
	}
	v.mapped_phys = map[int]u64{}
	v.active_slab_ids = map[int]bool{}
	v.retained_free_ids.clear()
	v.zero_page_handle = 0
	v.reserved_slabs = 0
	v.active_slabs = 0
	v.free_retained_slabs = 0
}

pub fn (v &ElasticVmmPool) reserved_bytes() u64 {
	return u64(v.reserved_slabs) * v.slab_bytes
}

pub fn (v &ElasticVmmPool) active_bytes() u64 {
	return u64(v.active_slabs) * v.slab_bytes
}

// parse_proc_meminfo_available_bytes extracts MemAvailable from Linux /proc/meminfo
// text and converts KiB to bytes.
pub fn parse_proc_meminfo_available_bytes(meminfo_content string) ?u64 {
	for raw_line in meminfo_content.split_into_lines() {
		line := raw_line.trim_space()
		if line.starts_with('MemAvailable:') {
			rest := line.all_after('MemAvailable:').trim_space()
			fields := rest.fields()
			if fields.len == 0 {
				return none
			}
			kb := fields[0].u64()
			if kb == 0 && fields[0] != '0' {
				return none
			}
			return kb * u64(1024)
		}
	}
	return none
}

// read_proc_meminfo_available_bytes reads /proc/meminfo and returns MemAvailable in bytes.
pub fn read_proc_meminfo_available_bytes() ?u64 {
	content := os.read_file('/proc/meminfo') or { return none }
	return parse_proc_meminfo_available_bytes(content)
}

// effective_vmm_free_bytes_with_memavail computes effective free device memory
// bytes, substituting min(mem_available, total_bytes) on unified-memory integrated
// GPUs where cudaMemGetInfo excludes reclaimable OS page cache.
pub fn effective_vmm_free_bytes_with_memavail(cuda_free u64, total_bytes u64, mem_available u64, is_integrated bool) u64 {
	if is_integrated {
		return if mem_available < total_bytes { mem_available } else { total_bytes }
	}
	return cuda_free
}

// effective_vmm_free_bytes computes effective free device memory bytes using
// Linux /proc/meminfo MemAvailable on integrated/unified-memory GPUs.
pub fn effective_vmm_free_bytes(cuda_free u64, total_bytes u64, is_integrated bool) u64 {
	if is_integrated {
		mem_avail := read_proc_meminfo_available_bytes() or { return cuda_free }
		return effective_vmm_free_bytes_with_memavail(cuda_free, total_bytes, mem_avail, true)
	}
	return cuda_free
}

// usable_vmm_bytes applies the utilization headroom cap (default 0.95) to
// effective free memory: max(0, effective_free - floor((1 - u_max) * total_bytes)).
pub fn usable_vmm_bytes(effective_free u64, total_bytes u64, max_utilization f64) u64 {
	u_max := if max_utilization > 0.0 && max_utilization <= 1.0 {
		max_utilization
	} else {
		0.95
	}
	reserve := u64(math.floor((1.0 - u_max) * f64(total_bytes)))
	if effective_free <= reserve {
		return 0
	}
	return effective_free - reserve
}

// ---- D7-05: Post-Decode KV Snapshotting + shouldKeepDecoded Hygiene Gate + Post-[DONE] Copy ----

pub struct DecodeHygieneInput {
pub:
	finish_reason       string
	forced_intervention bool
	truncated           bool
	loop_detected       bool
	error_occurred      bool
	zero_data_retention bool
	decoded_tokens      int
	min_keep_tokens     int = 16
}

pub struct DecodeHygieneVerdict {
pub:
	keep   bool
	reason string
}

// should_keep_decoded gates post-decode KV/recurrent snapshotting so poisoned,
// truncated, loop-aborted, forced-intervention, or ZDR completions never pollute
// the shared prefix/session cache.
pub fn should_keep_decoded(inp DecodeHygieneInput) DecodeHygieneVerdict {
	if inp.zero_data_retention {
		return DecodeHygieneVerdict{
			keep:   false
			reason: 'zdr_no_store'
		}
	}
	if inp.error_occurred {
		return DecodeHygieneVerdict{
			keep:   false
			reason: 'decode_error'
		}
	}
	if inp.forced_intervention {
		return DecodeHygieneVerdict{
			keep:   false
			reason: 'forced_intervention'
		}
	}
	if inp.loop_detected {
		return DecodeHygieneVerdict{
			keep:   false
			reason: 'loop_detected'
		}
	}
	fr := inp.finish_reason.trim_space().to_lower()
	if inp.truncated || fr == 'length' || fr == 'abort' || fr == 'cancelled' || fr == 'error' {
		return DecodeHygieneVerdict{
			keep:   false
			reason: 'truncated_or_aborted'
		}
	}
	min_toks := if inp.min_keep_tokens > 0 { inp.min_keep_tokens } else { 1 }
	if inp.decoded_tokens < min_toks {
		return DecodeHygieneVerdict{
			keep:   false
			reason: 'below_min_keep_tokens'
		}
	}
	return DecodeHygieneVerdict{
		keep:   true
		reason: 'hygiene_passed'
	}
}

pub struct PostDecodeSnapshot {
pub:
	chat_id         string
	full_tokens     []u32
	page_ids        []int
	gdn_state_bytes []u8
	indexer_bytes   []u8
	hygiene         DecodeHygieneInput
}

pub struct DeferredDoneCopyQueue {
pub mut:
	pending          []PostDecodeSnapshot
	enqueued_count   u64
	committed_count  u64
	rejected_hygiene u64
	bytes_copied     u64
}

pub fn new_deferred_done_copy_queue() DeferredDoneCopyQueue {
	return DeferredDoneCopyQueue{
		pending: []PostDecodeSnapshot{}
	}
}

pub fn (mut q DeferredDoneCopyQueue) enqueue_post_done_copy(snap PostDecodeSnapshot) DecodeHygieneVerdict {
	verdict := should_keep_decoded(snap.hygiene)
	if !verdict.keep {
		q.rejected_hygiene++
		return verdict
	}
	if snap.chat_id.len == 0 {
		q.rejected_hygiene++
		return DecodeHygieneVerdict{
			keep:   false
			reason: 'empty_chat_id'
		}
	}
	q.pending << PostDecodeSnapshot{
		chat_id:         snap.chat_id
		full_tokens:     snap.full_tokens.clone()
		page_ids:        snap.page_ids.clone()
		gdn_state_bytes: snap.gdn_state_bytes.clone()
		indexer_bytes:   snap.indexer_bytes.clone()
		hygiene:         snap.hygiene
	}
	q.enqueued_count++
	return verdict
}

// drain_post_done_copies executes deferred host checkpoint copies AFTER [DONE]
// has been flushed to the client, populating both HostChatsPool and RadixTree.
pub fn (mut q DeferredDoneCopyQueue) drain_post_done_copies(mut pool HostChatsPool, mut rt RadixTree, page_size int) int {
	if q.pending.len == 0 {
		return 0
	}
	mut committed := 0
	for item in q.pending {
		if item.gdn_state_bytes.len > 0 || item.indexer_bytes.len > 0 {
			pool.put_chat(item.chat_id, item.gdn_state_bytes, item.indexer_bytes) or { continue }
			q.bytes_copied += u64(item.gdn_state_bytes.len) + u64(item.indexer_bytes.len)
		}
		if page_size > 0 && item.full_tokens.len >= page_size && item.page_ids.len > 0 {
			rt.insert_prefix(item.full_tokens, item.page_ids, page_size)
		}
		q.committed_count++
		committed++
	}
	q.pending.clear()
	return committed
}

// ---- Predictor-Free Inter-Layer Async KV Prefetch Controller (o_proj -> mlp) ----
// Schedules layer L+1 KV DMA prefetch immediately after layer L's o_proj to overlap
// with layer L's MLP compute, regulated by an overlap-ratio hysteresis band [0.80, 0.90].

pub struct InterLayerPrefetchConfig {
pub:
	low_overlap_threshold  f64 = 0.80
	high_overlap_threshold f64 = 0.90
	min_prefetch_depth     int = 1
	max_prefetch_depth     int = 8
	initial_prefetch_depth int = 2
}

pub struct InterLayerPrefetchPlan {
pub:
	src_layer           int
	target_layer        int
	should_prefetch     bool
	skip_reason         string
	prefetch_depth      int
	block_overlap_ratio f64
	blocks_to_fetch     []int
}

pub struct InterLayerPrefetchController {
pub:
	cfg InterLayerPrefetchConfig
pub mut:
	current_depth                 int
	total_oproj_hooks             u64
	prefetches_launched           u64
	prefetches_skipped_hysteresis u64
	mlp_samples                   u64
	zero_stall_samples            u64
	stall_samples                 u64
	depth_increases               u64
	depth_holds                   u64
	depth_throttles               u64
	last_overlap_ratio            f64
	ewma_overlap_ratio            f64
	total_hidden_dma_ms           f64
	total_stall_ms                f64
}

pub fn new_inter_layer_prefetch_controller(cfg InterLayerPrefetchConfig) InterLayerPrefetchController {
	lo := if cfg.low_overlap_threshold > 0.0 && cfg.low_overlap_threshold < 1.0 {
		cfg.low_overlap_threshold
	} else {
		0.80
	}
	hi := if cfg.high_overlap_threshold > lo && cfg.high_overlap_threshold <= 1.0 {
		cfg.high_overlap_threshold
	} else {
		0.90
	}
	min_d := if cfg.min_prefetch_depth > 0 { cfg.min_prefetch_depth } else { 1 }
	max_d := if cfg.max_prefetch_depth >= min_d { cfg.max_prefetch_depth } else { min_d }
	mut init_d := if cfg.initial_prefetch_depth > 0 { cfg.initial_prefetch_depth } else { min_d }
	if init_d < min_d {
		init_d = min_d
	} else if init_d > max_d {
		init_d = max_d
	}
	return InterLayerPrefetchController{
		cfg: InterLayerPrefetchConfig{
			low_overlap_threshold:  lo
			high_overlap_threshold: hi
			min_prefetch_depth:     min_d
			max_prefetch_depth:     max_d
			initial_prefetch_depth: init_d
		}
		current_depth: init_d
	}
}

// compute_block_overlap_ratio computes |next_blocks ∩ resident_blocks| / |next_blocks|.
pub fn compute_block_overlap_ratio(next_blocks []int, resident_blocks []int) f64 {
	if next_blocks.len == 0 {
		return 1.0
	}
	mut res_set := map[int]bool{}
	for b in resident_blocks {
		res_set[b] = true
	}
	mut hits := 0
	for b in next_blocks {
		if res_set[b] {
			hits++
		}
	}
	return f64(hits) / f64(next_blocks.len)
}

// begin_oproj_prefetch is invoked between layer_idx's o_proj and mlp to schedule
// predictor-free async KV prefetch for layer_idx + 1. If the resident block overlap
// already meets or exceeds high_overlap_threshold, the swap is skipped to avoid
// PCIe thrashing.
pub fn (mut c InterLayerPrefetchController) begin_oproj_prefetch(layer_idx int, num_layers int, next_blocks []int, resident_next_blocks []int) InterLayerPrefetchPlan {
	c.total_oproj_hooks++
	target := layer_idx + 1
	if layer_idx < 0 || target >= num_layers || next_blocks.len == 0 {
		return InterLayerPrefetchPlan{
			src_layer:           layer_idx
			target_layer:        target
			should_prefetch:     false
			skip_reason:         'terminal_or_empty'
			prefetch_depth:      c.current_depth
			block_overlap_ratio: 1.0
			blocks_to_fetch:     []int{}
		}
	}
	overlap := compute_block_overlap_ratio(next_blocks, resident_next_blocks)
	if overlap >= c.cfg.high_overlap_threshold {
		c.prefetches_skipped_hysteresis++
		return InterLayerPrefetchPlan{
			src_layer:           layer_idx
			target_layer:        target
			should_prefetch:     false
			skip_reason:         'high_resident_overlap'
			prefetch_depth:      c.current_depth
			block_overlap_ratio: overlap
			blocks_to_fetch:     []int{}
		}
	}
	mut res_set := map[int]bool{}
	for b in resident_next_blocks {
		res_set[b] = true
	}
	mut missing := []int{}
	for b in next_blocks {
		if !res_set[b] {
			missing << b
			if missing.len >= c.current_depth {
				break
			}
		}
	}
	if missing.len == 0 {
		c.prefetches_skipped_hysteresis++
		return InterLayerPrefetchPlan{
			src_layer:           layer_idx
			target_layer:        target
			should_prefetch:     false
			skip_reason:         'all_resident'
			prefetch_depth:      c.current_depth
			block_overlap_ratio: overlap
			blocks_to_fetch:     []int{}
		}
	}
	c.prefetches_launched++
	return InterLayerPrefetchPlan{
		src_layer:           layer_idx
		target_layer:        target
		should_prefetch:     true
		skip_reason:         ''
		prefetch_depth:      c.current_depth
		block_overlap_ratio: overlap
		blocks_to_fetch:     missing
	}
}

// complete_mlp_overlap_sample records the observed (mlp_compute_ms, dma_transfer_ms)
// for a completed layer's MLP window, updates zero-stall/stall telemetry, and adjusts
// current_depth using the [low_overlap_threshold, high_overlap_threshold] hysteresis band:
//   - overlap < low (0.80): increase depth (headroom available)
//   - low <= overlap <= high ([0.80, 0.90]): hold steady (hysteresis deadband)
//   - overlap > high (0.90): throttle depth (approaching/causing stalls)
pub fn (mut c InterLayerPrefetchController) complete_mlp_overlap_sample(mlp_compute_ms f64, dma_transfer_ms f64) f64 {
	c.mlp_samples++
	dma := if dma_transfer_ms > 0.0 { dma_transfer_ms } else { 0.0 }
	mlp := if mlp_compute_ms > 0.0 { mlp_compute_ms } else { 0.0 }
	overlap := if dma == 0.0 {
		0.0
	} else if mlp <= 0.0 {
		2.0
	} else {
		dma / mlp
	}
	if dma <= mlp {
		c.zero_stall_samples++
		c.total_hidden_dma_ms += dma
	} else {
		c.stall_samples++
		c.total_hidden_dma_ms += mlp
		c.total_stall_ms += dma - mlp
	}
	c.last_overlap_ratio = overlap
	if c.mlp_samples == 1 {
		c.ewma_overlap_ratio = overlap
	} else {
		c.ewma_overlap_ratio = 0.7 * c.ewma_overlap_ratio + 0.3 * overlap
	}
	if overlap < c.cfg.low_overlap_threshold {
		if c.current_depth < c.cfg.max_prefetch_depth {
			c.current_depth++
		}
		c.depth_increases++
	} else if overlap > c.cfg.high_overlap_threshold {
		if c.current_depth > c.cfg.min_prefetch_depth {
			c.current_depth--
		}
		c.depth_throttles++
	} else {
		c.depth_holds++
	}
	return overlap
}

pub fn (c &InterLayerPrefetchController) recommended_prefetch_depth() int {
	return c.current_depth
}
