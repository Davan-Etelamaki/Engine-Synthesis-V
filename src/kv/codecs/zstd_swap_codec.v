// H412: Real zstd level-1 swap codec with reusable CCtx/DCtx contexts (zero
// per-page context allocation), internal mutex synchronization, and
// incompressible-skip bypass framing, delegating all C FFI to src/sys/zstd_ffi.c.v.
// Build gate: real libzstd linking is enabled with `-d zstd` on Linux so builds
// without libzstd-dev fail closed explicitly at runtime (no stub compression).
// Ownership: returned as heap ref &ZstdSwapCodec; call close() to release handles.
module codecs

import encoding.binary
import sync
import sys

pub const zstd_swap_header_bytes = 24
pub const zstd_swap_magic = 'ESZ1'
pub const zstd_swap_flag_raw = u8(0)
pub const zstd_swap_flag_zstd = u8(1)
pub const zstd_swap_default_level = 1
pub const zstd_swap_default_min_bytes = 64
pub const zstd_swap_default_max_decompressed = u64(256 * 1024 * 1024)
const zstd_swap_max_retained_scratch = 4 * 1024 * 1024

// ZstdSwapCodec wraps a reusable mutex-guarded libzstd CCtx/DCtx pair plus
// reusable compression workspace for KV/page swap framing.
pub struct ZstdSwapCodec {
pub:
	level                  int = zstd_swap_default_level
	min_compress_bytes     int = zstd_swap_default_min_bytes
	max_decompressed_bytes u64 = zstd_swap_default_max_decompressed
pub mut:
	pages_compressed u64
	pages_bypassed   u64
	bytes_in         u64
	bytes_out        u64
	ctx_allocs       u64
mut:
	mu      sync.Mutex
	cctx    voidptr
	dctx    voidptr
	scratch []u8
}

// write_zstd_swap_header serializes the canonical 24-byte ESZ1 header into dst[0..24].
fn write_zstd_swap_header(mut dst []u8, flag u8, raw_len u64, payload_len u64) {
	dst[0] = zstd_swap_magic[0]
	dst[1] = zstd_swap_magic[1]
	dst[2] = zstd_swap_magic[2]
	dst[3] = zstd_swap_magic[3]
	dst[4] = flag
	dst[5] = 0
	dst[6] = 0
	dst[7] = 0
	binary.little_endian_put_u64(mut dst[8..16], raw_len)
	binary.little_endian_put_u64(mut dst[16..24], payload_len)
}

fn build_zstd_swap_raw_frame(raw []u8) []u8 {
	mut out := []u8{len: zstd_swap_header_bytes + raw.len}
	write_zstd_swap_header(mut out, zstd_swap_flag_raw, u64(raw.len), u64(raw.len))
	if raw.len != 0 {
		unsafe {
			dst_ptr := voidptr(u64(out.data) + u64(zstd_swap_header_bytes))
			vmemcpy(dst_ptr, raw.data, raw.len)
		}
	}
	return out
}

fn validate_zstd_swap_header(frame []u8) !(u8, u64, u64) {
	if frame.len < zstd_swap_header_bytes {
		return error('ZstdSwapCodec truncated header: ${frame.len} < ${zstd_swap_header_bytes}')
	}
	if frame[0] != zstd_swap_magic[0] || frame[1] != zstd_swap_magic[1]
		|| frame[2] != zstd_swap_magic[2] || frame[3] != zstd_swap_magic[3] {
		return error('ZstdSwapCodec invalid frame magic')
	}
	if (frame[5] | frame[6] | frame[7]) != 0 {
		return error('ZstdSwapCodec non-zero reserved header bytes')
	}
	raw_len := binary.little_endian_u64(frame[8..16])
	payload_len := binary.little_endian_u64(frame[16..24])
	return frame[4], raw_len, payload_len
}

// new_zstd_swap_codec allocates a reusable CCtx/DCtx pair once when built on
// Linux with -d zstd. Level defaults to 1 (zstd_1) and is clamped to [1, 22].
pub fn new_zstd_swap_codec(level int) !&ZstdSwapCodec {
	if !sys.zstd_available() {
		return error('zstd_1 swap codec requires Linux build with -d zstd and libzstd-dev')
	}
	lvl := if level <= 0 {
		zstd_swap_default_level
	} else if level > 22 {
		22
	} else {
		level
	}
	cctx := sys.zstd_create_cctx()
	if cctx == unsafe { nil } {
		return error('ZSTD_createCCtx failed')
	}
	dctx := sys.zstd_create_dctx()
	if dctx == unsafe { nil } {
		free_rc := sys.zstd_free_cctx(cctx)
		if sys.zstd_is_error(free_rc) {
			eprintln('[zstd_swap_codec] WARN: ZSTD_freeCCtx failed: ${sys.zstd_error_name(free_rc)}')
		}
		return error('ZSTD_createDCtx failed')
	}
	return &ZstdSwapCodec{
		level:                  lvl
		min_compress_bytes:     zstd_swap_default_min_bytes
		max_decompressed_bytes: zstd_swap_default_max_decompressed
		ctx_allocs:             1
		cctx:                   cctx
		dctx:                   dctx
		scratch:                []u8{}
	}
}

// close releases the reusable CCtx/DCtx handles and scratch buffer idempotently.
pub fn (mut c ZstdSwapCodec) close() {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	if c.cctx != unsafe { nil } {
		free_rc := sys.zstd_free_cctx(c.cctx)
		if sys.zstd_is_error(free_rc) {
			eprintln('[zstd_swap_codec] WARN: ZSTD_freeCCtx failed: ${sys.zstd_error_name(free_rc)}')
		}
		c.cctx = unsafe { nil }
	}
	if c.dctx != unsafe { nil } {
		free_rc := sys.zstd_free_dctx(c.dctx)
		if sys.zstd_is_error(free_rc) {
			eprintln('[zstd_swap_codec] WARN: ZSTD_freeDCtx failed: ${sys.zstd_error_name(free_rc)}')
		}
		c.dctx = unsafe { nil }
	}
	c.scratch = []u8{}
}

// rollback_stats subtracts exact counter deltas under c.mu when a caller fails
// to commit a compressed or bypassed page after compress_page succeeded.
pub fn (mut c ZstdSwapCodec) rollback_stats(raw_len u64, frame_len u64, was_compressed bool) {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	c.bytes_in = if c.bytes_in >= raw_len { c.bytes_in - raw_len } else { 0 }
	c.bytes_out = if c.bytes_out >= frame_len { c.bytes_out - frame_len } else { 0 }
	if was_compressed {
		if c.pages_compressed > 0 {
			c.pages_compressed--
		}
	} else {
		if c.pages_bypassed > 0 {
			c.pages_bypassed--
		}
	}
}

fn is_valid_scratch_bound(bound u64) bool {
	return bound > 0 && bound <= u64(max_i32)
}

fn should_bypass_compress_bound(bound u64) bool {
	return sys.zstd_is_error(bound) || !is_valid_scratch_bound(bound)
}

fn (mut c ZstdSwapCodec) ensure_scratch(bound u64) {
	if !is_valid_scratch_bound(bound) {
		return
	}
	if u64(c.scratch.len) < bound {
		c.scratch = []u8{len: int(bound)}
	}
}

// compress_page compresses raw using the mutex-guarded reusable CCtx.
// Payloads shorter than min_compress_bytes, or where compression yields >= raw.len
// bytes (incompressible-skip bypass), emit a verbatim zstd_swap_flag_raw frame.
pub fn (mut c ZstdSwapCodec) compress_page(raw []u8) ![]u8 {
	if !sys.zstd_available() {
		return error('zstd_1 swap codec requires Linux build with -d zstd and libzstd-dev')
	}
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	if c.cctx == unsafe { nil } {
		return error('ZstdSwapCodec is closed')
	}
	raw_len := u64(raw.len)
	if raw_len > c.max_decompressed_bytes {
		return error('ZstdSwapCodec input size ${raw_len} exceeds max_decompressed_bytes ${c.max_decompressed_bytes}')
	}
	c.bytes_in += raw_len
	if raw.len < c.min_compress_bytes || raw.len == 0 {
		frame := build_zstd_swap_raw_frame(raw)
		c.pages_bypassed++
		c.bytes_out += u64(frame.len)
		return frame
	}
	bound := sys.zstd_compress_bound(raw_len)
	if should_bypass_compress_bound(bound) {
		frame := build_zstd_swap_raw_frame(raw)
		c.pages_bypassed++
		c.bytes_out += u64(frame.len)
		return frame
	}
	c.ensure_scratch(bound)
	defer {
		if c.scratch.len > zstd_swap_max_retained_scratch {
			c.scratch = []u8{}
		}
	}
	comp_rc := sys.zstd_compress_cctx(c.cctx, c.scratch.data, u64(c.scratch.len), raw.data,
		raw_len, c.level)
	if sys.zstd_is_error(comp_rc) || comp_rc >= raw_len {
		frame := build_zstd_swap_raw_frame(raw)
		c.pages_bypassed++
		c.bytes_out += u64(frame.len)
		return frame
	}
	comp_len := int(comp_rc)
	mut out := []u8{len: zstd_swap_header_bytes + comp_len}
	write_zstd_swap_header(mut out, zstd_swap_flag_zstd, raw_len, comp_rc)
	unsafe {
		dst_ptr := voidptr(u64(out.data) + u64(zstd_swap_header_bytes))
		vmemcpy(dst_ptr, c.scratch.data, comp_len)
	}
	c.pages_compressed++
	c.bytes_out += u64(out.len)
	return out
}

// decompress_page validates header bounds, bomb cap, and zstd frame content size
// strictly before allocating the output buffer, then decodes via the mutex-guarded DCtx.
pub fn (mut c ZstdSwapCodec) decompress_page(frame []u8) ![]u8 {
	if !sys.zstd_available() {
		return error('zstd_1 swap codec requires Linux build with -d zstd and libzstd-dev')
	}
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	if c.dctx == unsafe { nil } {
		return error('ZstdSwapCodec is closed')
	}
	flag, raw_len, payload_len := validate_zstd_swap_header(frame)!
	if raw_len > c.max_decompressed_bytes || raw_len > u64(max_i32) {
		return error('ZstdSwapCodec raw_len ${raw_len} exceeds bomb cap ${c.max_decompressed_bytes}')
	}
	if payload_len > max_u64 - u64(zstd_swap_header_bytes)
		|| u64(zstd_swap_header_bytes) + payload_len != u64(frame.len) {
		return error('ZstdSwapCodec frame length mismatch: hdr+payload != ${frame.len}')
	}
	if flag == zstd_swap_flag_raw {
		if payload_len != raw_len {
			return error('ZstdSwapCodec raw bypass length mismatch: ${payload_len} != ${raw_len}')
		}
		if raw_len == 0 {
			return []u8{}
		}
		mut out := []u8{len: int(raw_len)}
		unsafe {
			src_ptr := voidptr(u64(frame.data) + u64(zstd_swap_header_bytes))
			vmemcpy(out.data, src_ptr, int(raw_len))
		}
		return out
	}
	if flag != zstd_swap_flag_zstd {
		return error('ZstdSwapCodec unsupported flag: ${flag}')
	}
	if raw_len == 0 || payload_len == 0 {
		return error('ZstdSwapCodec invalid empty compressed frame')
	}
	src_ptr := unsafe { voidptr(u64(frame.data) + u64(zstd_swap_header_bytes)) }
	content_size := sys.zstd_frame_content_size(src_ptr, payload_len)
	if content_size == sys.zstd_contentsize_unknown || content_size == sys.zstd_contentsize_error
		|| content_size != raw_len {
		return error('ZstdSwapCodec frame content size mismatch or unknown (content=${content_size}, header=${raw_len})')
	}
	mut out := []u8{len: int(raw_len)}
	dec_rc := sys.zstd_decompress_dctx(c.dctx, out.data, raw_len, src_ptr, payload_len)
	if sys.zstd_is_error(dec_rc) {
		return error('ZstdSwapCodec decompression failed: ${sys.zstd_error_name(dec_rc)}')
	}
	if dec_rc != raw_len {
		return error('ZstdSwapCodec decompressed size mismatch: ${dec_rc} != ${raw_len}')
	}
	return out
}
