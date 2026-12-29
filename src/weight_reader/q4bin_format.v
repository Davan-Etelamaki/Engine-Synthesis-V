module weight_reader

import crypto.sha256
import encoding.binary
import sys

// Pure-V .q4bin flat binary weight image format extracted from loader/flat_image.v
// (DEBT-EDGE-006). Delegates POSIX safe open/atomic write/O_DIRECT pread and
// canonical Castagnoli CRC32C to L1 sys so weight_reader stays free of C/FFI.

pub const q4bin_magic = 'Q4BIN001'
pub const q4bin_version = u32(1)
pub const q4bin_align = u64(4096)

pub struct Q4BinTensorInput {
pub:
	name  string
	dtype string
	shape []i64
	data  []u8
}

pub struct Q4BinTensorEntry {
pub:
	name        string
	dtype       string
	shape       []i64
	data_offset u64 // 4 KiB-aligned absolute offset in file
	length      u64
	crc32c      u32
}

pub struct Q4BinManifest {
pub:
	path            string
	version         u32
	alignment       u64
	data_offset     u64
	total_bytes     u64
	fingerprint_hex string
	entries         map[string]Q4BinTensorEntry
	entry_order     []string
}

// Castagnoli CRC32C (polynomial 0x82f63b78) for flat image payload integrity.
pub fn q4bin_crc32c(data []u8) u32 {
	return sys.crc32c(data)
}

fn q4bin_align_up(val u64, align u64) !u64 {
	if align == 0 {
		return error('q4bin_align_up: zero alignment')
	}
	rem := val % align
	if rem == 0 {
		return val
	}
	pad := align - rem
	if val > (~u64(0)) - pad {
		return error('q4bin_align_up: overflow for ${val} (align=${align})')
	}
	return val + pad
}

fn q4bin_put_u32(mut out []u8, v u32) {
	out << u8(v & 0xff)
	out << u8((v >> 8) & 0xff)
	out << u8((v >> 16) & 0xff)
	out << u8((v >> 24) & 0xff)
}

fn q4bin_put_u64(mut out []u8, v u64) {
	out << u8(v & 0xff)
	out << u8((v >> 8) & 0xff)
	out << u8((v >> 16) & 0xff)
	out << u8((v >> 24) & 0xff)
	out << u8((v >> 32) & 0xff)
	out << u8((v >> 40) & 0xff)
	out << u8((v >> 48) & 0xff)
	out << u8((v >> 56) & 0xff)
}

// write_q4bin_image packs pre-fused tensors into a 4 KiB-aligned .q4bin flat binary image
// with per-tensor CRC32C and SHA-256 manifest fingerprint.
pub fn write_q4bin_image(path string, inputs []Q4BinTensorInput) !Q4BinManifest {
	if path.len == 0 {
		return error('write_q4bin_image requires non-empty path')
	}
	if inputs.len == 0 {
		return error('write_q4bin_image requires at least one tensor')
	}
	// Pass 1: validate directory metadata and compute exact header + directory size.
	mut dir_bytes := []u8{}
	mut seen := map[string]bool{}
	for inp in inputs {
		if inp.name.len == 0 {
			return error('tensor name cannot be empty')
		}
		if inp.name.len > 65535 {
			return error('tensor name length exceeds u16 max (65535): ${inp.name.len}')
		}
		if inp.dtype.len > 65535 {
			return error('tensor dtype length exceeds u16 max (65535): ${inp.dtype.len}')
		}
		if inp.name in seen {
			return error('duplicate tensor name in .q4bin image: ${inp.name}')
		}
		seen[inp.name] = true
		if inp.shape.len > 8 {
			return error('tensor rank > 8 unsupported: ${inp.name}')
		}
	}

	// Reserve fixed 64-byte header + variable directory; compute offsets after measuring dir size.
	mut dir_size := u64(0)
	for inp in inputs {
		dir_size += 2 + u64(inp.name.len) + 2 + u64(inp.dtype.len) + 4 + u64(inp.shape.len) * 8 + 8 + 8 + 4
	}
	header_and_dir := u64(64) + dir_size
	data_start := q4bin_align_up(header_and_dir, q4bin_align)!

	mut cur_off := data_start
	mut entries := map[string]Q4BinTensorEntry{}
	mut order := []string{cap: inputs.len}
	mut fp_buf := []u8{}
	for inp in inputs {
		off := q4bin_align_up(cur_off, q4bin_align)!
		crc := q4bin_crc32c(inp.data)
		entry := Q4BinTensorEntry{
			name:        inp.name
			dtype:       inp.dtype
			shape:       inp.shape.clone()
			data_offset: off
			length:      u64(inp.data.len)
			crc32c:      crc
		}
		entries[inp.name] = entry
		order << inp.name

		dir_bytes << u8(inp.name.len & 0xff)
		dir_bytes << u8((inp.name.len >> 8) & 0xff)
		dir_bytes << inp.name.bytes()
		dir_bytes << u8(inp.dtype.len & 0xff)
		dir_bytes << u8((inp.dtype.len >> 8) & 0xff)
		dir_bytes << inp.dtype.bytes()
		q4bin_put_u32(mut dir_bytes, u32(inp.shape.len))
		for d in inp.shape {
			q4bin_put_u64(mut dir_bytes, u64(d))
		}
		q4bin_put_u64(mut dir_bytes, off)
		q4bin_put_u64(mut dir_bytes, u64(inp.data.len))
		q4bin_put_u32(mut dir_bytes, crc)

		fp_buf << inp.name.bytes()
		q4bin_put_u32(mut fp_buf, u32(inp.dtype.len))
		fp_buf << inp.dtype.bytes()
		q4bin_put_u32(mut fp_buf, u32(inp.shape.len))
		for d in inp.shape {
			q4bin_put_u64(mut fp_buf, u64(d))
		}
		q4bin_put_u64(mut fp_buf, off)
		q4bin_put_u64(mut fp_buf, u64(inp.data.len))
		q4bin_put_u32(mut fp_buf, crc)

		if off > (~u64(0)) - u64(inp.data.len) {
			return error('q4bin offset overflow for tensor ${inp.name}')
		}
		cur_off = q4bin_align_up(off + u64(inp.data.len), q4bin_align)!
	}
	total_bytes := cur_off
	if total_bytes > u64(0x7fffffff) {
		return error('q4bin image exceeds 2 GiB - 1 limit: ${total_bytes}')
	}
	fp_digest := sha256.sum(fp_buf)
	fp_hex := fp_digest.hex()

	mut file_buf := []u8{len: int(total_bytes)}
	// Header [0..64):
	// [0..8] magic, [8..12] version, [12..16] tensor_count, [16..24] data_offset,
	// [24..32] total_bytes, [32..64] sha256 fingerprint (32 raw bytes)
	for i := 0; i < 8; i++ {
		file_buf[i] = q4bin_magic[i]
	}
	binary.little_endian_put_u32(mut file_buf[8..12], q4bin_version)
	binary.little_endian_put_u32(mut file_buf[12..16], u32(inputs.len))
	binary.little_endian_put_u64(mut file_buf[16..24], data_start)
	binary.little_endian_put_u64(mut file_buf[24..32], total_bytes)
	for i := 0; i < 32 && i < fp_digest.len; i++ {
		file_buf[32 + i] = fp_digest[i]
	}
	for i := 0; i < dir_bytes.len; i++ {
		file_buf[64 + i] = dir_bytes[i]
	}
	for inp in inputs {
		e := entries[inp.name]
		off := int(e.data_offset)
		for i := 0; i < inp.data.len; i++ {
			file_buf[off + i] = inp.data[i]
		}
	}
	sys.write_atomic_exclusive(path, file_buf, 'flat_image')!
	return Q4BinManifest{
		path:            path
		version:         q4bin_version
		alignment:       q4bin_align
		data_offset:     data_start
		total_bytes:     total_bytes
		fingerprint_hex: fp_hex
		entries:         entries
		entry_order:     order
	}
}

pub fn open_q4bin_image(path string) !Q4BinManifest {
	raw := sys.read_all_regular_safe(path, 'flat_image')!
	if raw.len < 64 {
		return error('q4bin image too small (${raw.len} B): ${path}')
	}
	magic := raw[0..8].bytestr()
	if magic != q4bin_magic {
		return error('invalid q4bin magic: ${magic}')
	}
	ver := binary.little_endian_u32(raw[8..12])
	if ver != q4bin_version {
		return error('unsupported q4bin version: ${ver}')
	}
	t_count_u32 := binary.little_endian_u32(raw[12..16])
	data_start := binary.little_endian_u64(raw[16..24])
	total_bytes := binary.little_endian_u64(raw[24..32])
	if u64(raw.len) < total_bytes || data_start < 64 || data_start > total_bytes {
		return error('truncated q4bin image: file=${raw.len}, data_start=${data_start}, header_total=${total_bytes}')
	}
	max_entries := (data_start - 64) / 28
	if u64(t_count_u32) > max_entries {
		return error('invalid q4bin tensor count ${t_count_u32} exceeds directory capacity ${max_entries} (data_start=${data_start})')
	}
	t_count := int(t_count_u32)
	fp_hex := raw[32..64].hex()

	mut pos := 64
	mut entries := map[string]Q4BinTensorEntry{}
	mut order := []string{cap: t_count}
	mut fp_buf := []u8{}
	for _ in 0 .. t_count {
		if pos + 2 > int(data_start) {
			return error('truncated q4bin directory at pos=${pos}')
		}
		nlen := int(binary.little_endian_u16(raw[pos..pos + 2]))
		pos += 2
		if pos + nlen + 2 > int(data_start) {
			return error('truncated q4bin tensor name')
		}
		name := raw[pos..pos + nlen].bytestr()
		pos += nlen
		dlen := int(binary.little_endian_u16(raw[pos..pos + 2]))
		pos += 2
		if pos + dlen + 4 > int(data_start) {
			return error('truncated q4bin dtype')
		}
		dtype := raw[pos..pos + dlen].bytestr()
		pos += dlen
		rank := int(binary.little_endian_u32(raw[pos..pos + 4]))
		pos += 4
		if rank < 0 || rank > 8 || pos + rank * 8 + 20 > int(data_start) {
			return error('invalid q4bin tensor rank ${rank} for ${name}')
		}
		mut shape := []i64{len: rank}
		for r := 0; r < rank; r++ {
			shape[r] = i64(binary.little_endian_u64(raw[pos..pos + 8]))
			pos += 8
		}
		off := binary.little_endian_u64(raw[pos..pos + 8])
		pos += 8
		length := binary.little_endian_u64(raw[pos..pos + 8])
		pos += 8
		crc := binary.little_endian_u32(raw[pos..pos + 4])
		pos += 4
		if off % q4bin_align != 0 || off < data_start || off > total_bytes
			|| length > total_bytes - off {
			return error('q4bin tensor ${name} misaligned or out-of-bounds (off=${off}, len=${length})')
		}
		if name in entries {
			return error('duplicate tensor name in .q4bin image: ${name}')
		}
		entries[name] = Q4BinTensorEntry{
			name:        name
			dtype:       dtype
			shape:       shape
			data_offset: off
			length:      length
			crc32c:      crc
		}
		order << name
		fp_buf << name.bytes()
		q4bin_put_u32(mut fp_buf, u32(dtype.len))
		fp_buf << dtype.bytes()
		q4bin_put_u32(mut fp_buf, u32(shape.len))
		for d in shape {
			q4bin_put_u64(mut fp_buf, u64(d))
		}
		q4bin_put_u64(mut fp_buf, off)
		q4bin_put_u64(mut fp_buf, length)
		q4bin_put_u32(mut fp_buf, crc)
	}
	computed_fp := sha256.sum(fp_buf).hex()
	if computed_fp != fp_hex {
		return error('q4bin manifest SHA-256 mismatch: header=${fp_hex}, computed=${computed_fp}')
	}
	return Q4BinManifest{
		path:            path
		version:         ver
		alignment:       q4bin_align
		data_offset:     data_start
		total_bytes:     total_bytes
		fingerprint_hex: fp_hex
		entries:         entries
		entry_order:     order
	}
}

// read_q4bin_tensor_o_direct reads a tensor using 4 KiB-aligned O_DIRECT pread
// (falling back to buffered pread on filesystems like tmpfs that reject O_DIRECT)
// and verifies its CRC32C checksum before returning.
pub fn read_q4bin_tensor_o_direct(manifest Q4BinManifest, name string) ![]u8 {
	e := manifest.entries[name] or { return error('tensor ${name} not found in ${manifest.path}') }
	if e.length == 0 {
		return []u8{}
	}
	out := sys.pread_o_direct_aligned(manifest.path, e.data_offset, e.length, q4bin_align, 'flat_image')!
	actual_crc := q4bin_crc32c(out)
	if actual_crc != e.crc32c {
		return error('q4bin CRC32C mismatch for ${name}: expected 0x${e.crc32c:08x}, got 0x${actual_crc:08x}')
	}
	return out
}
