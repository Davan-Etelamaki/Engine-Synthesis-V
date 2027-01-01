module alloc

import cuda
import math
import os

// ElasticVmmPool tracks 2 MiB granularity retained virtual/physical slabs using
// a sparse slab_id -> physical handle table and a single shared physical zero page
// mapped across all unallocated virtual slabs (CUDA Graph / speculative read safe),
// backed by CUDA Driver VMM with clean fallback when !cuda.vmm_available().
pub struct ElasticVmmPool {
pub:
	slab_bytes u64 = elastic_vmm_slab_bytes
	max_slabs  int
	// cap_clamped records that a positive max_bytes requested a smaller cap
	// than one physical slab; max_slabs is then clamped to one instead of
	// silently becoming 0 (which would disable the cap).
	cap_clamped bool
	requested_max_bytes u64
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
	// Bound the requested pool capacity by the usable device memory reported by
	// the live CUDA runtime. Integrated/unified-memory GPUs under-report free
	// memory through cudaMemGetInfo (OS page cache is reclaimable), so
	// effective_vmm_free_bytes substitutes MemAvailable and usable_vmm_bytes
	// applies the utilization headroom cap before sizing the VA reservation.
	mut effective_max_bytes := max_bytes
	if effective_max_bytes > 0 && cuda.is_cuda_enabled() {
		dev_free, dev_total := cuda.mem_info_bytes() or { u64(0), u64(0) }
		if dev_total > 0 {
			is_integrated := cuda.eg2_is_unified_memory()
			eff_free := effective_vmm_free_bytes(dev_free, dev_total, is_integrated)
			usable := usable_vmm_bytes(eff_free, dev_total, 0.95)
			if usable > 0 && usable < effective_max_bytes {
				effective_max_bytes = usable
			}
		}
	}
	max_s := int(effective_max_bytes / slab_sz)
	eff_max := if max_s > 0 { max_s } else if max_bytes > 0 { 1 } else { 0 }
	clamped := max_bytes > 0 && max_s == 0
	if clamped {
		eprintln('[vmm] WARN: requested max_bytes=${max_bytes} is below one slab (${slab_sz}); clamping max_slabs to 1')
	}
	mut pool := ElasticVmmPool{
		slab_bytes:            slab_sz
		max_slabs:             eff_max
		cap_clamped:           clamped
		requested_max_bytes:   max_bytes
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
						rc := cuda.memset_async(unsafe { voidptr(va) }, 0, slab_sz, cuda.Stream(unsafe { nil }))
						if rc != 0 {
							eprintln('host_kv_stream: memset_async failed: rc=${rc}')
						}
					}
					pool.va_base = va
					pool.va_reserved_bytes = va_sz
					pool.zero_page_handle = zero_h
					pool.vmm_backed = true
					// Validate the shared zero-page mapping through the canonical
					// handle-accounting helpers before committing VMM-backed state.
					if pool.total_physical_alloc_count() != 1 {
						zero_ok = false
					} else {
						for i := 0; i < eff_max; i++ {
							if !pool.is_slab_zero_backed(i)
								|| pool.resolve_slab_handle(i) != zero_h {
								zero_ok = false
								break
							}
						}
					}
					if !zero_ok {
						pool.va_base = 0
						pool.va_reserved_bytes = 0
						pool.zero_page_handle = 0
						pool.vmm_backed = false
					}
				}
				if !zero_ok {
					for i := 0; i < mapped_zero; i++ {
						unmap_rc := cuda.vmm_unmap_chunk(va + u64(i) * slab_sz, slab_sz)
						if unmap_rc != 0 {
							eprintln('host_kv_stream: vmm_unmap_chunk failed: rc=${unmap_rc}')
						}
					}
					rel_rc := cuda.vmm_release_physical(zero_h)
					if rel_rc != 0 {
						eprintln('host_kv_stream: vmm_release_physical failed: rc=${rel_rc}')
					}
					free_rc := cuda.vmm_free_va(va, va_sz)
					if free_rc != 0 {
						eprintln('host_kv_stream: vmm_free_va failed: rc=${free_rc}')
					}
				}
			} else {
				free_rc := cuda.vmm_free_va(va, va_sz)
				if free_rc != 0 {
					eprintln('host_kv_stream: vmm_free_va failed: rc=${free_rc}')
				}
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
		resolved_h := v.resolve_slab_handle(slab_id)
		if resolved_h != existing_h {
			return error('ElasticVmmPool slab ${slab_id} retained handle resolution mismatch')
		}
		if v.remove_retained_free_id(slab_id) {
			v.free_retained_slabs--
		}
		v.active_slab_ids[slab_id] = true
		v.active_slabs++
		v.total_allocs++
		if v.active_slabs > v.peak_slabs {
			v.peak_slabs = v.active_slabs
		}
		return resolved_h
	}
	if v.max_slabs > 0 && v.total_physical_alloc_count() > v.max_slabs {
		return error('ElasticVmmPool budget exceeded: reserved=${v.reserved_slabs} + new=1 > max=${v.max_slabs}')
	}
	mut handle := u64(0)
	if v.vmm_backed {
		chunk_va := v.va_base + u64(slab_id) * v.slab_bytes
		handle = cuda.vmm_create_physical(v.slab_bytes, 0)!
		unmap_rc := cuda.vmm_unmap_chunk(chunk_va, v.slab_bytes)
		if unmap_rc != 0 {
			rel_rc := cuda.vmm_release_physical(handle)
			if rel_rc != 0 {
				eprintln('host_kv_stream: vmm_release_physical failed: rc=${rel_rc}')
			}
			return error('host_kv_stream: vmm_unmap_chunk failed: rc=${unmap_rc}')
		}
		map_rc := cuda.vmm_map_chunk(chunk_va, v.slab_bytes, handle, 0)
		if map_rc != 0 {
			rb_unmap_rc := cuda.vmm_unmap_chunk(chunk_va, v.slab_bytes)
			if rb_unmap_rc != 0 {
				eprintln('host_kv_stream: vmm_unmap_chunk failed: rc=${rb_unmap_rc}')
			}
			if v.zero_page_handle != 0 {
				rb_map_rc := cuda.vmm_map_chunk(chunk_va, v.slab_bytes, v.zero_page_handle, 0)
				if rb_map_rc != 0 {
					eprintln('host_kv_stream: vmm_map_chunk failed: rc=${rb_map_rc}')
				}
			}
			rel_rc := cuda.vmm_release_physical(handle)
			if rel_rc != 0 {
				eprintln('host_kv_stream: vmm_release_physical failed: rc=${rel_rc}')
			}
			return error('host_kv_stream: vmm_map_chunk failed for slab ${slab_id}: rc=${map_rc}')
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
	return v.resolve_slab_handle(slab_id)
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
		unmap_rc := cuda.vmm_unmap_chunk(chunk_va, v.slab_bytes)
		if unmap_rc != 0 {
			eprintln('host_kv_stream: vmm_unmap_chunk failed: rc=${unmap_rc}')
		}
		if v.zero_page_handle != 0 {
			map_rc := cuda.vmm_map_chunk(chunk_va, v.slab_bytes, v.zero_page_handle, 0)
			if map_rc != 0 {
				eprintln('host_kv_stream: vmm_map_chunk failed: rc=${map_rc}')
			}
		}
		rel_rc := cuda.vmm_release_physical(handle)
		if rel_rc != 0 {
			eprintln('host_kv_stream: vmm_release_physical failed: rc=${rel_rc}')
		}
	}
	mut zero_restored := true
	if v.zero_page_handle != 0 {
		zero_restored = v.is_slab_zero_backed(slab_id)
			&& v.resolve_slab_handle(slab_id) == v.zero_page_handle
		if !zero_restored {
			eprintln('host_kv_stream: slab ${slab_id} zero-page restore verification failed')
		}
	}
	v.reserved_slabs--
	v.total_reclaims++
	return zero_restored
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
	return v.live_physical_slab_count() + if v.zero_page_handle != 0 { 1 } else { 0 }
}

// reserve_slabs_exact reserves exactly `count` slabs and returns the exact slab
// IDs activated by this transaction so callers can undo only their own slabs.
// Any partial failure rolls back only the IDs reserved by this call.
pub fn (mut v ElasticVmmPool) reserve_slabs_exact(count int) ![]int {
	if count <= 0 {
		return []int{}
	}
	if v.slab_bytes == 0 {
		return error('ElasticVmmPool slab_bytes must be > 0')
	}
	mut got := []int{cap: count}
	for _ in 0 .. count {
		sid := if v.retained_free_ids.len > 0 {
			v.retained_free_ids[v.retained_free_ids.len - 1]
		} else {
			v.find_unmapped_slab_id()
		}
		if sid < 0 {
			for rid in got {
				if !v.release_slab(rid) {
					eprintln('[vmm] WARN reserve_slabs_exact rollback release_slab failed sid=${rid}')
				}
			}
			return error('ElasticVmmPool has no available slab slots for count=${count}')
		}
		if v.active_slab_ids[sid] {
			for rid in got {
				if !v.release_slab(rid) {
					eprintln('[vmm] WARN reserve_slabs_exact rollback release_slab failed sid=${rid}')
				}
			}
			return error('ElasticVmmPool selected already-active slab ${sid}')
		}
		v.map_slab(sid) or {
			for rid in got {
				if !v.release_slab(rid) {
					eprintln('[vmm] WARN reserve_slabs_exact rollback release_slab failed sid=${rid}')
				}
			}
			return error('ElasticVmmPool map_slab ${sid} failed: ${err}')
		}
		got << sid
	}
	got.sort()
	return got
}

pub fn (mut v ElasticVmmPool) reserve_slabs(count int) !int {
	if count <= 0 {
		return v.active_slabs
	}
	reuse := if count < v.free_retained_slabs { count } else { v.free_retained_slabs }
	need_new := count - reuse
	if v.max_slabs > 0 {
		max_cap_bytes := u64(v.max_slabs) * v.slab_bytes
		need_bytes := u64(need_new) * v.slab_bytes
		if v.reserved_bytes() > max_cap_bytes || need_bytes > max_cap_bytes - v.reserved_bytes() {
			return error('ElasticVmmPool budget exceeded: reserved=${v.reserved_slabs} + new=${need_new} > max=${v.max_slabs}')
		}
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
						rb_unmap_rc := cuda.vmm_unmap_chunk(rb_va, v.slab_bytes)
						if rb_unmap_rc != 0 {
							eprintln('host_kv_stream: vmm_unmap_chunk failed: rc=${rb_unmap_rc}')
						}
						if v.zero_page_handle != 0 {
							rb_map_rc := cuda.vmm_map_chunk(rb_va, v.slab_bytes, v.zero_page_handle, 0)
							if rb_map_rc != 0 {
								eprintln('host_kv_stream: vmm_map_chunk failed: rc=${rb_map_rc}')
							}
						}
						rb_rel_rc := cuda.vmm_release_physical(rb_h)
						if rb_rel_rc != 0 {
							eprintln('host_kv_stream: vmm_release_physical failed: rc=${rb_rel_rc}')
						}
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
						rb_unmap_rc := cuda.vmm_unmap_chunk(rb_va, v.slab_bytes)
						if rb_unmap_rc != 0 {
							eprintln('host_kv_stream: vmm_unmap_chunk failed: rc=${rb_unmap_rc}')
						}
						if v.zero_page_handle != 0 {
							rb_map_rc := cuda.vmm_map_chunk(rb_va, v.slab_bytes, v.zero_page_handle, 0)
							if rb_map_rc != 0 {
								eprintln('host_kv_stream: vmm_map_chunk failed: rc=${rb_map_rc}')
							}
						}
						rb_rel_rc := cuda.vmm_release_physical(rb_h)
						if rb_rel_rc != 0 {
							eprintln('host_kv_stream: vmm_release_physical failed: rc=${rb_rel_rc}')
						}
					}
				}
				return err
			}
			unmap_rc := cuda.vmm_unmap_chunk(chunk_va, v.slab_bytes)
			if unmap_rc != 0 {
				rel_rc := cuda.vmm_release_physical(handle)
				if rel_rc != 0 {
					eprintln('host_kv_stream: vmm_release_physical failed: rc=${rel_rc}')
				}
				for rb_sid in newly_mapped {
					if rb_h := v.mapped_phys[rb_sid] {
						v.mapped_phys.delete(rb_sid)
						rb_va := v.va_base + u64(rb_sid) * v.slab_bytes
						rb_unmap_rc := cuda.vmm_unmap_chunk(rb_va, v.slab_bytes)
						if rb_unmap_rc != 0 {
							eprintln('host_kv_stream: vmm_unmap_chunk failed: rc=${rb_unmap_rc}')
						}
						if v.zero_page_handle != 0 {
							rb_map_rc := cuda.vmm_map_chunk(rb_va, v.slab_bytes, v.zero_page_handle, 0)
							if rb_map_rc != 0 {
								eprintln('host_kv_stream: vmm_map_chunk failed: rc=${rb_map_rc}')
							}
						}
						rb_rel_rc := cuda.vmm_release_physical(rb_h)
						if rb_rel_rc != 0 {
							eprintln('host_kv_stream: vmm_release_physical failed: rc=${rb_rel_rc}')
						}
					}
				}
				return error('host_kv_stream: vmm_unmap_chunk failed: rc=${unmap_rc}')
			}
			map_rc := cuda.vmm_map_chunk(chunk_va, v.slab_bytes, handle, 0)
			if map_rc != 0 {
				rb_cur_unmap_rc := cuda.vmm_unmap_chunk(chunk_va, v.slab_bytes)
				if rb_cur_unmap_rc != 0 {
					eprintln('host_kv_stream: vmm_unmap_chunk failed: rc=${rb_cur_unmap_rc}')
				}
				if v.zero_page_handle != 0 {
					rb_cur_map_rc := cuda.vmm_map_chunk(chunk_va, v.slab_bytes, v.zero_page_handle, 0)
					if rb_cur_map_rc != 0 {
						eprintln('host_kv_stream: vmm_map_chunk failed: rc=${rb_cur_map_rc}')
					}
				}
				rel_rc := cuda.vmm_release_physical(handle)
				if rel_rc != 0 {
					eprintln('host_kv_stream: vmm_release_physical failed: rc=${rel_rc}')
				}
				for rb_sid in newly_mapped {
					if rb_h := v.mapped_phys[rb_sid] {
						v.mapped_phys.delete(rb_sid)
						rb_va := v.va_base + u64(rb_sid) * v.slab_bytes
						rb_unmap_rc := cuda.vmm_unmap_chunk(rb_va, v.slab_bytes)
						if rb_unmap_rc != 0 {
							eprintln('host_kv_stream: vmm_unmap_chunk failed: rc=${rb_unmap_rc}')
						}
						if v.zero_page_handle != 0 {
							rb_map_rc := cuda.vmm_map_chunk(rb_va, v.slab_bytes, v.zero_page_handle, 0)
							if rb_map_rc != 0 {
								eprintln('host_kv_stream: vmm_map_chunk failed: rc=${rb_map_rc}')
							}
						}
						rb_rel_rc := cuda.vmm_release_physical(rb_h)
						if rb_rel_rc != 0 {
							eprintln('host_kv_stream: vmm_release_physical failed: rc=${rb_rel_rc}')
						}
					}
				}
				return error('host_kv_stream: vmm_map_chunk failed for slab ${sid}: rc=${map_rc}')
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
		sid := v.retained_free_ids[v.retained_free_ids.len - 1]
		v.map_slab(sid) or {
			for rb_sid in newly_mapped {
				if !v.release_slab(rb_sid) {
					eprintln('[vmm] WARN reserve_slabs rollback release_slab failed sid=${rb_sid}')
				}
			}
			return error('ElasticVmmPool retained slab ${sid} remap failed: ${err}')
		}
	}
	for sid in newly_mapped {
		v.active_slab_ids[sid] = true
	}
	v.reserved_slabs += need_new
	v.active_slabs += need_new
	v.total_allocs += u64(need_new)
	if v.active_slabs > v.peak_slabs {
		v.peak_slabs = v.active_slabs
	}
	return v.active_slabs
}

pub fn (mut v ElasticVmmPool) release_slabs(count int) int {
	if count <= 0 {
		return 0
	}
	active_bytes_now := v.active_bytes()
	if active_bytes_now < v.slab_bytes {
		return 0
	}
	active_n := int(active_bytes_now / v.slab_bytes)
	rel := if count < active_n { count } else { active_n }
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
		sid := v.retained_free_ids[v.retained_free_ids.len - 1]
		if v.unmap_slab(sid) {
			reclaimed++
		}
	}
	return reclaimed
}

pub fn (mut v ElasticVmmPool) close() {
	if v.vmm_backed {
		for sid := 0; sid < v.max_slabs; sid++ {
			chunk_va := v.va_base + u64(sid) * v.slab_bytes
			unmap_rc := cuda.vmm_unmap_chunk(chunk_va, v.slab_bytes)
			if unmap_rc != 0 {
				eprintln('host_kv_stream: vmm_unmap_chunk failed: rc=${unmap_rc}')
			}
		}
		for _, handle in v.mapped_phys {
			rel_rc := cuda.vmm_release_physical(handle)
			if rel_rc != 0 {
				eprintln('host_kv_stream: vmm_release_physical failed: rc=${rel_rc}')
			}
		}
		if v.zero_page_handle != 0 {
			zero_rel_rc := cuda.vmm_release_physical(v.zero_page_handle)
			if zero_rel_rc != 0 {
				eprintln('host_kv_stream: vmm_release_physical failed: rc=${zero_rel_rc}')
			}
		}
		if v.va_base != 0 {
			free_rc := cuda.vmm_free_va(v.va_base, v.va_reserved_bytes)
			if free_rc != 0 {
				eprintln('host_kv_stream: vmm_free_va failed: rc=${free_rc}')
			}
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
	content := os.read_file('/proc/meminfo') or {
		eprintln('[elastic_vmm_pool] WARN: read /proc/meminfo failed: ${err}')
		return none
	}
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

pub const deferred_done_copy_max_pending_entries = 64
pub const deferred_done_copy_max_pending_bytes = u64(64) * 1024 * 1024

pub struct DeferredDoneCopyQueue {
pub mut:
	pending               []PostDecodeSnapshot
	pending_bytes         u64
	max_pending_entries   int = deferred_done_copy_max_pending_entries
	max_pending_bytes     u64 = deferred_done_copy_max_pending_bytes
	enqueued_count        u64
	committed_count       u64
	rejected_hygiene      u64
	dropped_count         u64
	dropped_cap_evictions u64
	dropped_oversized     u64
	last_drop_delta       int
	bytes_copied          u64
}

pub fn new_deferred_done_copy_queue() DeferredDoneCopyQueue {
	return DeferredDoneCopyQueue{
		pending:             []PostDecodeSnapshot{}
		max_pending_entries: deferred_done_copy_max_pending_entries
		max_pending_bytes:   deferred_done_copy_max_pending_bytes
	}
}

@[inline]
fn deferred_done_snapshot_bytes(snap &PostDecodeSnapshot) u64 {
	return u64(snap.chat_id.len) + u64(snap.full_tokens.len) * 4 + u64(snap.page_ids.len) * 4 +
		u64(snap.gdn_state_bytes.len) + u64(snap.indexer_bytes.len)
}

fn (q &DeferredDoneCopyQueue) recompute_pending_bytes() u64 {
	mut total := u64(0)
	for item in q.pending {
		total += deferred_done_snapshot_bytes(&item)
	}
	return total
}

pub fn (mut q DeferredDoneCopyQueue) drain_pending() []PostDecodeSnapshot {
	items := q.pending
	q.pending = []PostDecodeSnapshot{}
	q.pending_bytes = 0
	q.last_drop_delta = 0
	return items
}

// enqueue_post_done_copy validates hygiene and caps before appending snap.
// External callers (e.g. scheduler_step_helpers.v) should inspect the returned
// DecodeHygieneVerdict and q.last_drop_delta for cap/oversized drops.
pub fn (mut q DeferredDoneCopyQueue) enqueue_post_done_copy(snap PostDecodeSnapshot) DecodeHygieneVerdict {
	q.last_drop_delta = 0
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
	max_entries := if q.max_pending_entries > 0 {
		q.max_pending_entries
	} else {
		deferred_done_copy_max_pending_entries
	}
	max_bytes := if q.max_pending_bytes > 0 {
		q.max_pending_bytes
	} else {
		deferred_done_copy_max_pending_bytes
	}
	snap_bytes := deferred_done_snapshot_bytes(&snap)
	if snap_bytes > max_bytes {
		q.dropped_count++
		q.dropped_oversized++
		q.last_drop_delta = 1
		eprintln('[deferred_done_copy] WARN: dropped oversized snapshot bytes=${snap_bytes} max_bytes=${max_bytes} drop_delta=1')
		return DecodeHygieneVerdict{
			keep:   false
			reason: 'exceeds_pending_bytes_cap'
		}
	}
	// Always reconcile pending_bytes against live queue contents so direct drains never drift.
	mut cur_bytes := q.recompute_pending_bytes()
	mut drop_n := 0
	for drop_n < q.pending.len && (q.pending.len - drop_n >= max_entries || cur_bytes > max_bytes - snap_bytes) {
		db := deferred_done_snapshot_bytes(&q.pending[drop_n])
		cur_bytes = if cur_bytes >= db { cur_bytes - db } else { 0 }
		drop_n++
	}
	if drop_n > 0 {
		q.dropped_count += u64(drop_n)
		q.dropped_cap_evictions += u64(drop_n)
		q.last_drop_delta = drop_n
		eprintln('[deferred_done_copy] WARN: evicted oldest snapshots drop_delta=${drop_n} pending_bytes=${cur_bytes} max_entries=${max_entries} max_bytes=${max_bytes}')
		if drop_n >= q.pending.len {
			q.pending = []PostDecodeSnapshot{}
			cur_bytes = 0
		} else {
			q.pending = q.pending[drop_n..].clone()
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
	q.pending_bytes = cur_bytes + snap_bytes
	q.enqueued_count++
	if drop_n > 0 {
		return DecodeHygieneVerdict{
			keep:   true
			reason: 'hygiene_passed_evicted_${drop_n}'
		}
	}
	return verdict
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
//   - overlap < low (0.80): increase depth when cumulative stall <= 25% of total DMA, else hold
//   - low <= overlap <= high ([0.80, 0.90]): hold steady (hysteresis deadband)
//   - overlap > high (0.90): throttle depth (approaching/causing stalls)
//   - non-finite inputs (NaN/Inf): increment stall_samples and depth_holds without mutating state
pub fn (mut c InterLayerPrefetchController) complete_mlp_overlap_sample(mlp_compute_ms f64, dma_transfer_ms f64) f64 {
	if math.is_nan(mlp_compute_ms) || math.is_inf(mlp_compute_ms, 0)
		|| math.is_nan(dma_transfer_ms) || math.is_inf(dma_transfer_ms, 0) {
		c.stall_samples++
		c.depth_holds++
		return c.ewma_overlap_ratio
	}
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
	if c.mlp_samples == 1 {
		c.ewma_overlap_ratio = overlap
	} else {
		c.ewma_overlap_ratio = 0.7 * c.ewma_overlap_ratio + 0.3 * overlap
	}
	if overlap < c.cfg.low_overlap_threshold {
		if c.total_stall_ms > 0.25 * (c.total_hidden_dma_ms + c.total_stall_ms) {
			c.depth_holds++
		} else {
			if c.current_depth < c.cfg.max_prefetch_depth {
				c.current_depth++
			}
			c.depth_increases++
		}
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
