module model

import cuda
import math

#include <stdlib.h>

const gdn_uva_align_bytes = u64(2 * 1024 * 1024)
const gdn_int4_group_size = 16
const gdn_max_u64 = u64(0xffffffffffffffff)
const gdn_zero_chunk_bytes = u64(64 * 1024 * 1024)

fn align_up_2m(bytes u64) !u64 {
	align := gdn_uva_align_bytes
	if bytes == 0 {
		return align
	}
	if bytes > gdn_max_u64 - (align - 1) {
		return error('align_up_2m: u64 overflow for bytes=${bytes}')
	}
	return ((bytes + align - 1) / align) * align
}

fn zero_host_region_chunked(ptr voidptr, bytes u64) {
	mut off := u64(0)
	for off < bytes {
		rem := bytes - off
		chunk := if rem < gdn_zero_chunk_bytes { rem } else { gdn_zero_chunk_bytes }
		unsafe {
			vmemset(voidptr(u64(ptr) + off), 0, int(chunk))
		}
		off += chunk
	}
}

fn int4_packed_and_group_counts(elem_count u64) !(u64, u64) {
	if elem_count > gdn_max_u64 - u64(gdn_int4_group_size) {
		return error('int4_packed_and_group_counts: elem_count overflow for elem_count=${elem_count}')
	}
	packed_b := (elem_count + u64(1)) / u64(2)
	scale_groups := (elem_count + u64(gdn_int4_group_size) - u64(1)) / u64(gdn_int4_group_size)
	if scale_groups > gdn_max_u64 / u64(4) {
		return error('int4_packed_and_group_counts: scale bytes overflow for elem_count=${elem_count}')
	}
	return packed_b, scale_groups
}

// quantize_f32_to_int4_packed symmetrically quantizes FP32 values into packed int4 pairs
// with one FP32 scale per 16-element group (NaN/Inf rejected fail-closed).
pub fn quantize_f32_to_int4_packed(src []f32) !([]u8, []f32) {
	if src.len == 0 {
		return []u8{}, []f32{}
	}
	packed_u, groups_u := int4_packed_and_group_counts(u64(src.len))!
	n_groups := int(groups_u)
	packed_len := int(packed_u)
	mut packed := []u8{len: packed_len}
	mut scales := []f32{len: n_groups}
	for g := 0; g < n_groups; g++ {
		start := g * gdn_int4_group_size
		rem := src.len - start
		end := if rem < gdn_int4_group_size { src.len } else { start + gdn_int4_group_size }
		mut amax := f32(0.0)
		for i := start; i < end; i++ {
			v := src[i]
			if math.is_nan(f64(v)) || math.is_inf(f64(v), 0) {
				return error('quantize_f32_to_int4_packed: non-finite input at index ${i}')
			}
			av := f32(math.abs(f64(v)))
			if av > amax {
				amax = av
			}
		}
		scale := if amax > 0.0 { amax / f32(7.0) } else { f32(1.0) }
		inv_scale := f32(1.0) / scale
		scales[g] = scale
		for i := start; i < end; i++ {
			mut q := int(math.round(f64(src[i] * inv_scale)))
			if q < -7 {
				q = -7
			} else if q > 7 {
				q = 7
			}
			nib := u8(q + 8) & u8(0x0f)
			byte_idx := i >> 1
			if (i & 1) == 0 {
				packed[byte_idx] = (packed[byte_idx] & u8(0xf0)) | nib
			} else {
				packed[byte_idx] = (packed[byte_idx] & u8(0x0f)) | (nib << 4)
			}
		}
	}
	return packed, scales
}

// dequantize_int4_packed_to_f32 restores FP32 values from quantize_f32_to_int4_packed output.
pub fn dequantize_int4_packed_to_f32(packed []u8, scales []f32, count int) ![]f32 {
	if count < 0 {
		return error('dequantize_int4_packed_to_f32: negative count ${count}')
	}
	if count == 0 {
		return []f32{}
	}
	need_packed_u, need_groups_u := int4_packed_and_group_counts(u64(count))!
	if u64(packed.len) < need_packed_u || u64(scales.len) < need_groups_u {
		return error('dequantize_int4_packed_to_f32: buffer too small for count=${count}')
	}
	mut out := []f32{len: count}
	for i := 0; i < count; i++ {
		byte_val := packed[i >> 1]
		nib := if (i & 1) == 0 { int(byte_val & u8(0x0f)) } else { int((byte_val >> 4) & u8(0x0f)) }
		q := nib - 8
		out[i] = f32(q) * scales[i / gdn_int4_group_size]
	}
	return out
}

// GdnMilestoneUvaCache holds int4-quantized GDN recurrent milestones in a 2 MiB-aligned
// host slab registered via cuda.host_register_chunked (gated by cuda.host_query_mem_available).
pub struct GdnMilestoneUvaCache {
pub:
	max_slots     int
	elem_count    int
	slot_bytes    u64
	aligned_bytes u64
mut:
	host_buf   voidptr
	registered bool
	chunks     u64
	valid      []bool
	positions  []int
}

pub fn new_gdn_milestone_uva_cache(max_slots int, elem_count int, reserve_bytes u64) !GdnMilestoneUvaCache {
	if max_slots <= 0 || elem_count <= 0 {
		return error('new_gdn_milestone_uva_cache: max_slots and elem_count must be > 0')
	}
	packed_b, scale_groups := int4_packed_and_group_counts(u64(elem_count))!
	scale_b := scale_groups * u64(4)
	if packed_b > gdn_max_u64 - scale_b {
		return error('new_gdn_milestone_uva_cache: slot_bytes overflow elem_count=${elem_count}')
	}
	slot_bytes := packed_b + scale_b
	if u64(max_slots) > gdn_max_u64 / slot_bytes {
		return error('new_gdn_milestone_uva_cache: total_bytes overflow max_slots=${max_slots} slot_bytes=${slot_bytes}')
	}
	total_bytes := u64(max_slots) * slot_bytes
	aligned_bytes := align_up_2m(total_bytes)!

	mut avail := u64(0)
	if cuda.is_cuda_enabled() && cuda.host_query_mem_available(&avail) == 0 && avail > 0 {
		if aligned_bytes > gdn_max_u64 - reserve_bytes {
			return error('new_gdn_milestone_uva_cache: need overflow aligned=${aligned_bytes} reserve=${reserve_bytes}')
		}
		need := aligned_bytes + reserve_bytes
		if need > avail {
			return error('new_gdn_milestone_uva_cache: insufficient host RAM need=${need} avail=${avail}')
		}
	}

	mut ptr := voidptr(unsafe { nil })
	if C.posix_memalign(&ptr, gdn_uva_align_bytes, aligned_bytes) != 0 || ptr == unsafe { nil } {
		return error('new_gdn_milestone_uva_cache: 2 MiB posix_memalign(${aligned_bytes}) failed')
	}
	zero_host_region_chunked(ptr, aligned_bytes)
	mut registered := false
	mut chunks := u64(0)
	if cuda.is_cuda_enabled() {
		rc := cuda.host_register_chunked(ptr, aligned_bytes, u32(0), &chunks)
		if rc != 0 {
			C.free(ptr)
			return error('new_gdn_milestone_uva_cache: host_register_chunked failed rc=${rc}')
		}
		registered = true
	}
	return GdnMilestoneUvaCache{
		max_slots:     max_slots
		elem_count:    elem_count
		slot_bytes:    slot_bytes
		aligned_bytes: aligned_bytes
		host_buf:      ptr
		registered:    registered
		chunks:        chunks
		valid:         []bool{len: max_slots}
		positions:     []int{len: max_slots, init: -1}
	}
}

pub fn (mut c GdnMilestoneUvaCache) store_milestone(slot int, token_pos int, state []f32) ! {
	if c.host_buf == unsafe { nil } {
		return error('GdnMilestoneUvaCache: cache is closed')
	}
	if slot < 0 || slot >= c.max_slots {
		return error('GdnMilestoneUvaCache: slot ${slot} out of range [0, ${c.max_slots})')
	}
	if state.len != c.elem_count {
		return error('GdnMilestoneUvaCache: state len ${state.len} != ${c.elem_count}')
	}
	packed, scales := quantize_f32_to_int4_packed(state)!
	base := unsafe { u64(c.host_buf) + u64(slot) * c.slot_bytes }
	if packed.len > 0 {
		unsafe { vmemcpy(voidptr(base), packed.data, packed.len) }
	}
	if scales.len > 0 {
		unsafe { vmemcpy(voidptr(base + u64(packed.len)), scales.data, scales.len * 4) }
	}
	c.valid[slot] = true
	c.positions[slot] = token_pos
}

pub fn (c &GdnMilestoneUvaCache) load_milestone(slot int) !(int, []f32) {
	if c.host_buf == unsafe { nil } {
		return error('GdnMilestoneUvaCache: cache is closed')
	}
	if slot < 0 || slot >= c.max_slots || !c.valid[slot] {
		return error('GdnMilestoneUvaCache: invalid or empty slot ${slot}')
	}
	packed_u, scales_u := int4_packed_and_group_counts(u64(c.elem_count))!
	packed_len := int(packed_u)
	scales_len := int(scales_u)
	base := unsafe { u64(c.host_buf) + u64(slot) * c.slot_bytes }
	mut packed := []u8{len: packed_len}
	mut scales := []f32{len: scales_len}
	if packed_len > 0 {
		unsafe { vmemcpy(packed.data, voidptr(base), packed_len) }
	}
	if scales_len > 0 {
		unsafe { vmemcpy(scales.data, voidptr(base + packed_u), int(scales_u * u64(4))) }
	}
	restored := dequantize_int4_packed_to_f32(packed, scales, c.elem_count)!
	return c.positions[slot], restored
}

pub fn (mut c GdnMilestoneUvaCache) close() ! {
	if c.host_buf == unsafe { nil } {
		return
	}
	if c.registered {
		rc := cuda.host_unregister_chunked(c.host_buf)
		if rc != 0 {
			return error('GdnMilestoneUvaCache.close: host_unregister_chunked failed rc=${rc}; retaining pinned host buffer')
		}
		c.registered = false
	}
	C.free(c.host_buf)
	c.host_buf = unsafe { nil }
	c.chunks = 0
}

// HostEmbedUvaBinding owns a 2 MiB-aligned host embedding table registered for UVA access.
pub struct HostEmbedUvaBinding {
pub:
	aligned_bytes u64
mut:
	host_buf   voidptr
	dev_ptr    voidptr
	registered bool
}

// register_host_embed_uva_region allocates a 2 MiB-aligned host buffer after verifying
// /proc/meminfo MemAvailable headroom and maps it for zero-copy UVA access.
pub fn register_host_embed_uva_region(bytes u64, reserve_bytes u64) !HostEmbedUvaBinding {
	if bytes == 0 {
		return error('register_host_embed_uva_region: bytes must be > 0')
	}
	aligned_bytes := align_up_2m(bytes)!
	mut avail := u64(0)
	if cuda.is_cuda_enabled() && cuda.host_query_mem_available(&avail) == 0 && avail > 0 {
		if aligned_bytes > gdn_max_u64 - reserve_bytes {
			return error('register_host_embed_uva_region: need overflow aligned=${aligned_bytes} reserve=${reserve_bytes}')
		}
		need := aligned_bytes + reserve_bytes
		if need > avail {
			return error('register_host_embed_uva_region: insufficient host RAM need=${need} avail=${avail}')
		}
	}
	mut ptr := voidptr(unsafe { nil })
	if C.posix_memalign(&ptr, gdn_uva_align_bytes, aligned_bytes) != 0 || ptr == unsafe { nil } {
		return error('register_host_embed_uva_region: 2 MiB posix_memalign(${aligned_bytes}) failed')
	}
	mut dev_ptr := voidptr(unsafe { nil })
	mut registered := false
	if cuda.is_cuda_enabled() {
		rc := cuda.host_register_embed_uva(ptr, aligned_bytes, &dev_ptr)
		if rc != 0 {
			C.free(ptr)
			return error('register_host_embed_uva_region: host_register_embed_uva failed rc=${rc}')
		}
		registered = true
	}
	return HostEmbedUvaBinding{
		aligned_bytes: aligned_bytes
		host_buf:      ptr
		dev_ptr:       dev_ptr
		registered:    registered
	}
}

pub fn (mut b HostEmbedUvaBinding) close() ! {
	if b.host_buf == unsafe { nil } {
		return
	}
	if b.registered {
		rc := cuda.host_unregister_chunked(b.host_buf)
		if rc != 0 {
			return error('HostEmbedUvaBinding.close: host_unregister_chunked failed rc=${rc}; retaining pinned host buffer')
		}
		b.registered = false
	}
	C.free(b.host_buf)
	b.host_buf = unsafe { nil }
	b.dev_ptr = unsafe { nil }
}
