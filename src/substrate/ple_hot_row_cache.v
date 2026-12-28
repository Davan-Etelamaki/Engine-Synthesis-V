module substrate

import math
import sync
import sync.stdatomic

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

fn C.madvise(addr voidptr, length u64, advice int) int
fn C.pread(fd int, buf voidptr, count u64, offset i64) i64

pub const ple_hot_row_empty_key = ~u64(0)
const ple_knuth_mul_u32 = u64(2654435761)
const ple_page_size = u64(4096)
const ple_page_mask = ~u64(4095)
const ple_max_cache_slots = 1 << 24
const ple_smooth_step_gamma = f64(3.5)

// Direct-mapped Knuth-hashed FP32 hot-row cache backed by off-GC C.malloc memory.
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

// Allocate a direct-mapped Knuth-hashed FP32 hot-row cache backed by off-GC C.malloc.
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
	keys_raw := unsafe { C.malloc(keys_bytes) }
	if keys_raw == unsafe { nil } {
		return error('ple_hot_row_cache: C.malloc failed for keys (${keys_bytes} B)')
	}
	vals_raw := unsafe { C.malloc(val_bytes) }
	if vals_raw == unsafe { nil } {
		unsafe { C.free(keys_raw) }
		return error('ple_hot_row_cache: C.malloc failed for values (${val_bytes} B)')
	}
	seqs_raw := unsafe { C.malloc(keys_bytes) }
	if seqs_raw == unsafe { nil } {
		unsafe {
			C.free(vals_raw)
			C.free(keys_raw)
		}
		return error('ple_hot_row_cache: C.malloc failed for seqs (${keys_bytes} B)')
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
			C.memcpy(out.data, &c.values[elem_off], row_bytes)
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
		C.memcpy(&c.values[elem_off], row.data, row_bytes)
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
	c.write_mu.@lock()
	defer {
		c.write_mu.unlock()
	}
	if c.keys != unsafe { nil } {
		unsafe { C.free(c.keys) }
		c.keys = unsafe { nil }
	}
	if c.values != unsafe { nil } {
		unsafe { C.free(c.values) }
		c.values = unsafe { nil }
	}
	if c.seqs != unsafe { nil } {
		unsafe { C.free(c.seqs) }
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
		if (p_end & u64(4095)) != 0 {
			if p_end > (~u64(0)) - u64(4095) {
				p_end = map_len
			} else {
				p_end = (p_end + u64(4095)) & ple_page_mask
			}
		}
		if p_end > map_len {
			p_end = map_len
		}
		if p_end > p_start {
			spans << PageSpan{
				start: p_start
				end:   p_end
			}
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
			_ = unsafe { C.madvise(voidptr(u64(base) + cur_start), span_len, C.MADV_WILLNEED) }
			unique_pages += int((span_len + u64(4095)) / ple_page_size)
			cur_start = spans[i].start
			cur_end = spans[i].end
		}
	}
	tail_len := cur_end - cur_start
	_ = unsafe { C.madvise(voidptr(u64(base) + cur_start), tail_len, C.MADV_WILLNEED) }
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
		rc := C.pread(fd, unsafe { voidptr(u64(buf) + total) }, rem, i64(offset + total))
		if rc < 0 {
			if C.errno == C.EINTR {
				continue
			}
			return error('pread_all_eintr: pread failed at offset ${offset + total} (errno=${C.errno})')
		}
		if rc == 0 {
			return error('pread_all_eintr: unexpected EOF at offset ${offset + total} (${total}/${nbytes})')
		}
		total += u64(rc)
	}
	return total
}

pub enum PostThinkBridgeMode {
	hard_reset
	transparent
	prompt_anchored
}

// Post-[/THINK] token bridge supporting hard reset, transparent passthrough,
// and prompt-anchored jump over [THINK]...[/THINK] reasoning spans.
pub fn bridge_post_think_context(tokens []u32, think_start_id u32, think_end_id u32, mode PostThinkBridgeMode) []u32 {
	match mode {
		.transparent {
			return tokens.clone()
		}
		.hard_reset {
			mut last_end := -1
			for i := 0; i < tokens.len; i++ {
				if tokens[i] == think_end_id {
					last_end = i
				}
			}
			if last_end < 0 {
				return tokens.clone()
			}
			if last_end + 1 >= tokens.len {
				return []u32{}
			}
			return tokens[last_end + 1..].clone()
		}
		.prompt_anchored {
			mut out := []u32{cap: tokens.len}
			mut in_think := false
			for t in tokens {
				if !in_think {
					if t == think_start_id {
						in_think = true
						continue
					}
					out << t
				} else if t == think_end_id {
					in_think = false
				}
			}
			return out
		}
	}
}

// Zero-tail rectified smooth-step gate with gamma = 3.5:
// returns exact 0.0 for x <= tau - 3.5*temp, smooth cubic Hermite transition
// over [tau - 3.5*temp, tau + 3.5*temp], and exact 1.0 for x >= tau + 3.5*temp.
pub fn rectified_smooth_step_gate(x f64, tau f64, temp f64) f64 {
	if math.is_nan(x) || math.is_nan(tau) || math.is_nan(temp) || math.is_inf(tau, 0)
		|| math.is_inf(temp, 0) {
		return 0.0
	}
	if temp <= 0.0 {
		return if x >= tau { 1.0 } else { 0.0 }
	}
	half_width := ple_smooth_step_gamma * temp
	lo := tau - half_width
	if x <= lo {
		return 0.0
	}
	hi := tau + half_width
	if x >= hi {
		return 1.0
	}
	u := (x - lo) / (hi - lo)
	return u * u * (3.0 - 2.0 * u)
}

// Post-sigmoid stream masking guard: explicitly masks out silent/zero-dot and
// low-RMS streams so dot == 0 with non-zero bias (e.g. 1e-3 -> sigmoid = 0.50025)
// cannot leak energy into low-RMS residual streams.
pub fn masked_post_sigmoid_gate(dot f64, bias f64, stream_rms f64, min_rms_threshold f64) f64 {
	if math.is_nan(dot) || math.is_nan(bias) || math.is_nan(stream_rms)
		|| math.is_nan(min_rms_threshold) || min_rms_threshold < 0.0 {
		return 0.0
	}
	if dot == 0.0 || stream_rms <= min_rms_threshold {
		return 0.0
	}
	z := dot + bias
	if z >= 0.0 {
		return 1.0 / (1.0 + math.exp(-z))
	}
	ez := math.exp(z)
	return ez / (1.0 + ez)
}

@[inline]
fn splitmix64_mix(x u64) u64 {
	mut z := x + u64(0x9e3779b97f4a7c15)
	z = (z ^ (z >> 30)) * u64(0xbf58476d1ce4e5b9)
	z = (z ^ (z >> 27)) * u64(0x94d049bb133111eb)
	return z ^ (z >> 31)
}

// SplitMix64 within-bucket bijective ID permutation for causal negative controls.
// Maps every row_id strictly within its own [bucket_idx * bucket_size, (bucket_idx+1) * bucket_size)
// bucket via a 4-round cycle-walking Feistel network.
pub fn shuffle_in_bucket_id(row_id u64, bucket_size u64, seed u64) u64 {
	if bucket_size <= 1 {
		return row_id
	}
	bucket_idx := row_id / bucket_size
	offset := row_id % bucket_size
	mut bits := u32(2)
	for bits < 64 && (u64(1) << bits) < bucket_size {
		bits += 2
	}
	half := bits >> 1
	mask := (u64(1) << half) - u64(1)
	bucket_key := seed ^ (bucket_idx * u64(0x9e3779b97f4a7c15))
	mut x := offset
	for {
		mut l := x >> half
		mut r := x & mask
		for round := u64(0); round < 4; round++ {
			f := splitmix64_mix(r ^ bucket_key ^ (round * u64(0xbf58476d1ce4e5b9))) & mask
			nl := r
			nr := l ^ f
			l = nl
			r = nr
		}
		x = (l << half) | r
		if x < bucket_size {
			break
		}
	}
	return bucket_idx * bucket_size + x
}
