module loader

import cuda
import substrate

const ple_fp32_hot_cache_max_bytes = u64(64) * u64(1024) * u64(1024)

// Initialize the default-ON direct-mapped FP32 hot-row cache for live mmap/disk
// PLE tables, strictly bounded to <= 64 MiB and respecting HostRamGuard headroom.
fn (mut p PleTable) init_fp32_hot_cache() {
	p.fp32_hot_mu.lock()
	if p.fp32_hot_cache != unsafe { nil } {
		p.fp32_hot_cache.free()
		p.fp32_hot_cache = unsafe { nil }
	}
	p.fp32_hot_mu.unlock()
	if p.fitq_backed || (p.mmap_ptr == unsafe { nil } && !p.file_open) {
		return
	}
	if p.head_dim <= 0 || p.hot_rows_cap <= 0 {
		return
	}
	per_slot_bytes := u64(p.head_dim) * u64(4) + u64(8)
	if per_slot_bytes == 0 || per_slot_bytes > ple_fp32_hot_cache_max_bytes {
		return
	}
	max_slots := ple_fp32_hot_cache_max_bytes / per_slot_bytes
	mut target := u64(p.hot_rows_cap)
	if target > max_slots {
		target = max_slots
	}
	if target == 0 {
		return
	}
	// Round down to power of 2 so new_ple_hot_row_cache never exceeds 64 MiB.
	mut slots := u64(1)
	for (slots << 1) <= target {
		slots <<= 1
	}
	alloc_bytes := slots * per_slot_bytes
	cuda.guard_host_ram_alloc(alloc_bytes, 'loader.ple_table.fp32_hot_cache') or {
		eprintln('[ple_table] fp32_hot_cache skipped: ${err}')
		return
	}
	hw := cuda.probe_hardware_resources('/')
	if !hw.meminfo_ok
		|| !ple_resident_admit(alloc_bytes, hw.effective_available_bytes, ple_min_headroom_bytes) {
		eprintln('[ple_table] fp32_hot_cache skipped: host RAM admission denied (req=${alloc_bytes}, avail=${hw.effective_available_bytes}, meminfo_ok=${hw.meminfo_ok})')
		return
	}
	cache := substrate.new_ple_hot_row_cache(int(slots), p.head_dim) or {
		eprintln('[ple_table] fp32_hot_cache alloc failed: ${err}')
		return
	}
	p.fp32_hot_mu.lock()
	p.fp32_hot_cache = cache
	p.fp32_hot_mu.unlock()
}

@[inline]
fn ple_fp32_cache_key(global_row i64, head_idx int) ?u64 {
	if global_row < 0 || head_idx < 0 || global_row >= (i64(1) << 48) || head_idx >= 65536 {
		return none
	}
	key := (u64(global_row) << 16) | u64(head_idx)
	if key == substrate.ple_hot_row_empty_key {
		return none
	}
	return key
}

fn (p &PleTable) fp32_hot_cache_lookup(global_row i64, head_idx int, mut out []f32) bool {
	if p.fp32_hot_cache == unsafe { nil } || p.head_dim <= 0 || out.len < p.head_dim {
		return false
	}
	key := ple_fp32_cache_key(global_row, head_idx) or { return false }
	mut mp := unsafe { &PleTable(p) }
	mp.fp32_hot_mu.lock()
	defer {
		mp.fp32_hot_mu.unlock()
	}
	if mp.fp32_hot_cache == unsafe { nil } {
		return false
	}
	return mp.fp32_hot_cache.lookup(key, mut out)
}

fn (p &PleTable) fp32_hot_cache_insert(global_row i64, head_idx int, row []f32) {
	if p.fp32_hot_cache == unsafe { nil } || p.head_dim <= 0 || row.len != p.head_dim {
		return
	}
	if key := ple_fp32_cache_key(global_row, head_idx) {
		mut mp := unsafe { &PleTable(p) }
		mp.fp32_hot_mu.lock()
		defer {
			mp.fp32_hot_mu.unlock()
		}
		if mp.fp32_hot_cache == unsafe { nil } {
			return
		}
		_ = mp.fp32_hot_cache.insert(key, row)
	}
}

fn (p &PleTable) fp32_hot_cache_try_hit(global_row i64, head_idx int, dst_f16 &u16, dst_f32 &f32, mut scratch []f32) bool {
	if !p.fp32_hot_cache_lookup(global_row, head_idx, mut scratch) {
		return false
	}
	dim := p.head_dim
	unsafe {
		if dst_f32 != nil {
			C.memcpy(dst_f32, scratch.data, u64(dim) * u64(4))
		}
		if dst_f16 != nil {
			for i := 0; i < dim; i++ {
				dst_f16[i] = ple_f32_to_f16_u16(scratch[i])
			}
		}
	}
	return true
}

fn (p &PleTable) fp32_hot_cache_store(global_row i64, head_idx int, dst_f32 &f32, mut scratch []f32) {
	if dst_f32 != unsafe { nil } {
		unsafe { C.memcpy(scratch.data, dst_f32, u64(p.head_dim) * u64(4)) }
	}
	p.fp32_hot_cache_insert(global_row, head_idx, scratch)
}

fn (mut p PleTable) clear_host_row_caches() {
	p.hot_cache.clear()
	p.hot_tick.clear()
	p.hot_freq.clear()
	p.hot_ring.clear()
	p.shard_hot_cache.clear()
	p.shard_hot_tick.clear()
	p.shard_hot_freq.clear()
	p.shard_hot_ring.clear()
}

pub fn (mut p PleTable) close() {
	p.fp32_hot_mu.lock()
	if p.fp32_hot_cache != unsafe { nil } {
		p.fp32_hot_cache.free()
		p.fp32_hot_cache = unsafe { nil }
	}
	p.fp32_hot_mu.unlock()
	p.vram_hot_mu.lock()
	p.vram_hot_ptrs.clear()
	p.vram_hot_order.clear()
	p.vram_hot_mu.unlock()
	p.clear_host_row_caches()
	if p.fitq_backed {
		p.fitq_rows = []u8{}
		p.fitq_shard_offsets = []u64{}
		return
	}
	if p.mmap_ptr != unsafe { nil } && p.mmap_len > 0 {
		trimmed := p.trim_mmap_rss()
		if trimmed <= 0 {
			eprintln('[ple_table] WARNING: trim_mmap_rss on ${p.file_path} returned ${trimmed}')
		}
		C.munmap(p.mmap_ptr, p.mmap_len)
		p.mmap_ptr = unsafe { nil }
		p.mmap_len = 0
	}
	if p.file_open {
		p.fd.close()
		p.file_open = false
	}
}
