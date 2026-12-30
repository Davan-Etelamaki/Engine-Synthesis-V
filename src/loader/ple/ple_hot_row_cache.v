module ple

import sync
import sync.stdatomic
import sys

pub const ple_hot_row_empty_key = ~u64(0)
const ple_knuth_mul_u32 = u64(2654435761)
const ple_page_size = u64(4096)
const ple_page_mask = ~u64(4095)
const ple_max_cache_slots = 1 << 24

// Direct-mapped Knuth-hashed FP32 hot-row cache backed by off-GC sys.c_malloc memory.
// Per-slot atomic seqlock guarantees lock-free readers never observe torn rows,
// while write_mu serializes concurrent writers cleanly.
// Handle-owning struct: always allocated and passed by reference (&PleHotRowCache).
pub struct PleHotRowCache {
pub:
	num_slots int
	row_dim   int
	shift     u32
mut:
	keys     &u64 = unsafe { nil }
	values   &f32 = unsafe { nil }
	seqs     &i64 = unsafe { nil }
	write_mu sync.Mutex
	hits     i64
	misses   i64
}

fn next_pow2_slots(n int) int {
	if n <= 1 {
		return 1
	}
	mut p := 1
	for p < n && p < ple_max_cache_slots {
		p <<= 1
	}
	return p
}

fn log2_pow2(p int) u32 {
	mut bits := u32(0)
	mut v := p
	for v > 1 {
		v >>= 1
		bits++
	}
	return bits
}

// Allocate a direct-mapped Knuth-hashed FP32 hot-row cache backed by off-GC sys.c_malloc.
pub fn new_ple_hot_row_cache(min_slots int, row_dim int) !&PleHotRowCache {
	if min_slots <= 0 || min_slots > ple_max_cache_slots {
		return error('ple_hot_row_cache: min_slots ${min_slots} out of range [1, ${ple_max_cache_slots}]')
	}
	if row_dim <= 0 {
		return error('ple_hot_row_cache: row_dim must be positive, got ${row_dim}')
	}
	slots := next_pow2_slots(min_slots)
	slot_bits := log2_pow2(slots)
	shift := u32(32) - slot_bits
	slots_u64 := u64(slots)
	dim_u64 := u64(row_dim)
	if slots_u64 > (~u64(0)) / u64(8) {
		return error('ple_hot_row_cache: keys allocation overflow')
	}
	keys_bytes := slots_u64 * u64(8)
	if dim_u64 > (~u64(0)) / u64(4) || slots_u64 > (~u64(0)) / (dim_u64 * u64(4)) {
		return error('ple_hot_row_cache: values allocation overflow')
	}
	val_bytes := slots_u64 * dim_u64 * u64(4)
	keys_raw := sys.c_malloc(keys_bytes)
	if keys_raw == unsafe { nil } {
		return error('ple_hot_row_cache: sys.c_malloc failed for keys (${keys_bytes} B)')
	}
	vals_raw := sys.c_malloc(val_bytes)
	if vals_raw == unsafe { nil } {
		sys.c_free(keys_raw)
		return error('ple_hot_row_cache: sys.c_malloc failed for values (${val_bytes} B)')
	}
	seqs_raw := sys.c_malloc(keys_bytes)
	if seqs_raw == unsafe { nil } {
		sys.c_free(vals_raw)
		sys.c_free(keys_raw)
		return error('ple_hot_row_cache: sys.c_malloc failed for seqs (${keys_bytes} B)')
	}
	keys_ptr := unsafe { &u64(keys_raw) }
	seqs_ptr := unsafe { &i64(seqs_raw) }
	for i := 0; i < slots; i++ {
		unsafe {
			keys_ptr[i] = ple_hot_row_empty_key
			seqs_ptr[i] = 0
		}
	}
	return &PleHotRowCache{
		num_slots: slots
		row_dim:   row_dim
		shift:     shift
		keys:      keys_ptr
		values:    unsafe { &f32(vals_raw) }
		seqs:      seqs_ptr
	}
}

@[inline]
pub fn (c &PleHotRowCache) slot_index(row_id u64) int {
	if c.num_slots <= 1 {
		return 0
	}
	hashed := (row_id * ple_knuth_mul_u32) & u64(0xFFFFFFFF)
	return int(hashed >> c.shift)
}

// Lock-free seqlock-protected direct-mapped lookup into caller-supplied FP32 buffer.
// Retries if a concurrent writer modifies the slot so readers never observe torn rows.
pub fn (mut c PleHotRowCache) lookup(row_id u64, mut out []f32) bool {
	if c.keys == unsafe { nil } || c.values == unsafe { nil } || c.seqs == unsafe { nil }
		|| row_id == ple_hot_row_empty_key || out.len < c.row_dim || c.num_slots <= 0 {
		stdatomic.add_i64(&c.misses, 1)
		return false
	}
	slot := c.slot_index(row_id)
	elem_off := u64(slot) * u64(c.row_dim)
	row_bytes := u64(c.row_dim) * u64(4)
	for _ in 0 .. 16 {
		s1 := stdatomic.load_i64(unsafe { &c.seqs[slot] })
		if (s1 & 1) != 0 {
			continue
		}
		k := unsafe { c.keys[slot] }
		if k != row_id {
			s2 := stdatomic.load_i64(unsafe { &c.seqs[slot] })
			if s1 == s2 {
				stdatomic.add_i64(&c.misses, 1)
				return false
			}
			continue
		}
		unsafe {
			sys.c_memcpy(out.data, voidptr(&c.values[elem_off]), row_bytes)
		}
		s2 := stdatomic.load_i64(unsafe { &c.seqs[slot] })
		if s1 == s2 {
			stdatomic.add_i64(&c.hits, 1)
			return true
		}
	}
	stdatomic.add_i64(&c.misses, 1)
	return false
}

// Insert or overwrite a row in the direct-mapped FP32 hot-row cache under
// write_mu with per-slot atomic seqlock bracketing (odd during write, even on commit).
pub fn (mut c PleHotRowCache) insert(row_id u64, row []f32) bool {
	if c.keys == unsafe { nil } || c.values == unsafe { nil } || c.seqs == unsafe { nil }
		|| row_id == ple_hot_row_empty_key || row.len != c.row_dim || c.num_slots <= 0 {
		return false
	}
	slot := c.slot_index(row_id)
	elem_off := u64(slot) * u64(c.row_dim)
	row_bytes := u64(c.row_dim) * u64(4)
	c.write_mu.@lock()
	defer {
		c.write_mu.unlock()
	}
	if c.keys == unsafe { nil } || c.values == unsafe { nil } || c.seqs == unsafe { nil } {
		return false
	}
	seq := stdatomic.load_i64(unsafe { &c.seqs[slot] })
	stdatomic.store_i64(unsafe { &c.seqs[slot] }, seq + 1)
	unsafe {
		sys.c_memcpy(voidptr(&c.values[elem_off]), row.data, row_bytes)
		c.keys[slot] = row_id
	}
	stdatomic.store_i64(unsafe { &c.seqs[slot] }, seq + 2)
	return true
}

pub fn (c &PleHotRowCache) stats() (u64, u64) {
	return u64(stdatomic.load_i64(&c.hits)), u64(stdatomic.load_i64(&c.misses))
}

// free releases all off-GC cache buffers. Callers must ensure all lock-free
// concurrent lookup() readers have quiesced before invoking free().
pub fn (mut c PleHotRowCache) free() {
	hits, misses := c.stats()
	if hits + misses > 0 {
		eprintln('[ple_hot_row_cache] info: closing hits=${hits} misses=${misses}')
	}
	c.write_mu.@lock()
	defer {
		c.write_mu.unlock()
	}
	if c.keys != unsafe { nil } {
		sys.c_free(voidptr(c.keys))
		c.keys = unsafe { nil }
	}
	if c.values != unsafe { nil } {
		sys.c_free(voidptr(c.values))
		c.values = unsafe { nil }
	}
	if c.seqs != unsafe { nil } {
		sys.c_free(voidptr(c.seqs))
		c.seqs = unsafe { nil }
	}
}

struct PageSpan {
	start u64
	end   u64
}

// Deduplicated 4 KiB page-aligned MADV_WILLNEED batch prefetch helper.
// Sorts, coalesces overlapping/adjacent page ranges, and returns the count of
// unique 4 KiB pages advised.
pub fn prefetch_mmap_pages_dedup(base voidptr, map_len u64, offsets []u64, item_bytes u64) int {
	if base == unsafe { nil } || map_len == 0 || offsets.len == 0 || item_bytes == 0 {
		return 0
	}
	mut spans := []PageSpan{cap: offsets.len}
	for off in offsets {
		if off >= map_len {
			continue
		}
		end_unclamped := if item_bytes > map_len - off { map_len } else { off + item_bytes }
		p_start := off & ple_page_mask
		mut p_end := end_unclamped
		rem := p_end & u64(4095)
		if rem != 0 {
			pad := ple_page_size - rem
			avail := map_len - p_end
			p_end += if avail < pad { avail } else { pad }
		}
		// Invariant: item_bytes > 0 && off < map_len => p_end >= off + 1 > p_start.
		spans << PageSpan{
			start: p_start
			end:   p_end
		}
	}
	if spans.len == 0 {
		return 0
	}
	spans.sort_with_compare(fn (a &PageSpan, b &PageSpan) int {
		if a.start < b.start {
			return -1
		}
		if a.start > b.start {
			return 1
		}
		if a.end < b.end {
			return -1
		}
		if a.end > b.end {
			return 1
		}
		return 0
	})
	mut cur_start := spans[0].start
	mut cur_end := spans[0].end
	mut unique_pages := 0
	for i := 1; i < spans.len; i++ {
		if spans[i].start <= cur_end {
			if spans[i].end > cur_end {
				cur_end = spans[i].end
			}
		} else {
			span_len := cur_end - cur_start
			_ = ple_checked_madvise(unsafe { voidptr(u64(base) + cur_start) }, span_len,
				sys.madv_willneed, 'prefetch_mmap_pages_dedup')
			unique_pages += int((span_len + u64(4095)) / ple_page_size)
			cur_start = spans[i].start
			cur_end = spans[i].end
		}
	}
	tail_len := cur_end - cur_start
	_ = ple_checked_madvise(unsafe { voidptr(u64(base) + cur_start) }, tail_len,
		sys.madv_willneed, 'prefetch_mmap_pages_dedup_tail')
	unique_pages += int((tail_len + u64(4095)) / ple_page_size)
	return unique_pages
}

// EINTR-retrying POSIX pread loop that reads exactly nbytes from offset.
pub fn pread_all_eintr(fd int, buf voidptr, nbytes u64, offset u64) !u64 {
	if fd < 0 {
		return error('pread_all_eintr: invalid fd ${fd}')
	}
	if nbytes == 0 {
		return u64(0)
	}
	if buf == unsafe { nil } {
		return error('pread_all_eintr: nil buffer for ${nbytes} bytes')
	}
	if offset > (~u64(0)) - nbytes {
		return error('pread_all_eintr: offset overflow (${offset} + ${nbytes})')
	}
	mut total := u64(0)
	for total < nbytes {
		rem := nbytes - total
		rc := sys.pread(fd, unsafe { voidptr(u64(buf) + total) }, rem, i64(offset + total))
		if rc < 0 {
			err_no := sys.last_errno()
			if err_no == sys.eintr {
				continue
			}
			return error('pread_all_eintr: pread failed at offset ${offset + total} (errno=${err_no})')
		}
		if rc == 0 {
			return error('pread_all_eintr: unexpected EOF at offset ${offset + total} (${total}/${nbytes})')
		}
		total += u64(rc)
	}
	return total
}
