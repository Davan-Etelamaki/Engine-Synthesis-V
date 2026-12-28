module loader

import crypto.rand
import crypto.sha256
import encoding.binary
import encoding.hex
import os

#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

fn C.close(fd int) int
fn C.pread(fd int, buf voidptr, count u64, offset i64) i64
fn C.pwrite(fd int, buf voidptr, count u64, offset i64) i64
fn C.fsync(fd int) int
fn C.fstat(fd int, buf &C.stat) int
fn C.posix_memalign(memptr &voidptr, alignment u64, size u64) int
fn C.free(ptr voidptr)
fn C.memcpy(dst voidptr, src voidptr, n u64) voidptr
fn C.socketpair(domain int, typ int, protocol int, sv &int) int
fn C.sendmsg(sockfd int, msg voidptr, flags int) i64
fn C.recvmsg(sockfd int, msg voidptr, flags int) i64

pub const q4bin_magic = 'Q4BIN001'
pub const q4bin_version = u32(1)
pub const q4bin_align = u64(4096)
const q4bin_o_direct = 0x4000
const q4bin_o_rdonly = 0
const q4bin_safe_flags = C.O_NOFOLLOW | C.O_NONBLOCK | C.O_CLOEXEC
const q4bin_dir_safe_flags = C.O_RDONLY | C.O_DIRECTORY | C.O_NOFOLLOW | C.O_CLOEXEC
const q4bin_s_ifmt = u32(0o170000)
const q4bin_s_ifreg = u32(0o100000)

fn q4bin_unique_temp_path(target_path string) !string {
	nonce := rand.bytes(6)!
	return '${target_path}.${os.getpid()}.${hex.encode(nonce)}.tmp'
}

fn q4bin_remove_tmp_checked(path string, label string) {
	os.rm(path) or {
		eprintln('[flat_image] WARN: cleanup remove failed for ${label} (${path}): ${err}')
	}
}

fn q4bin_read_all_safe(path string) ![]u8 {
	fd := C.open(&char(path.str), q4bin_o_rdonly | q4bin_safe_flags, u32(0))
	if fd < 0 {
		return error('flat_image: safe open failed for ${path} (errno=${C.errno})')
	}
	defer {
		if C.close(fd) != 0 {
			eprintln('[flat_image] WARN: close failed on ${path} (errno=${C.errno})')
		}
	}
	mut st := C.stat{}
	if C.fstat(fd, &st) != 0 {
		return error('flat_image: fstat failed for ${path} (errno=${C.errno})')
	}
	if (u32(st.st_mode) & q4bin_s_ifmt) != q4bin_s_ifreg || st.st_size < 0 {
		return error('flat_image: target is not a valid regular file: ${path}')
	}
	if u64(st.st_size) > u64(0x7fffffff) {
		return error('flat_image: file exceeds 2 GiB - 1 limit: ${st.st_size}')
	}
	fsize := u64(st.st_size)
	mut out := []u8{len: int(fsize)}
	mut done := u64(0)
	for done < fsize {
		n := C.pread(fd, unsafe { voidptr(u64(out.data) + done) }, fsize - done, i64(done))
		if n < 0 {
			if C.errno == C.EINTR {
				continue
			}
			return error('flat_image: pread failed for ${path} at off=${done} (errno=${C.errno})')
		}
		if n == 0 {
			return error('flat_image: short pread EOF for ${path} (${done}/${fsize})')
		}
		done += u64(n)
	}
	return out
}

pub const weight_keeper_magic = 'Q4WK0001'

pub struct Q4BinTensorInput {
pub:
	name   string
	dtype  string
	shape  []i64
	data   []u8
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
	mut crc := u32(0xffffffff)
	for b in data {
		crc ^= u32(b)
		for _ in 0 .. 8 {
			mask := u32(0) - (crc & u32(1))
			crc = (crc >> 1) ^ (u32(0x82f63b78) & mask)
		}
	}
	return ~crc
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
	// Pass 1: build directory body to compute exact header + directory size.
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
	data_start := align_up(header_and_dir, q4bin_align)

	mut cur_off := data_start
	mut entries := map[string]Q4BinTensorEntry{}
	mut order := []string{cap: inputs.len}
	mut fp_buf := []u8{}
	for inp in inputs {
		off := align_up(cur_off, q4bin_align)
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

		cur_off = align_up(off + u64(inp.data.len), q4bin_align)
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
	tmp_path := q4bin_unique_temp_path(path)!
	fd := C.open(&char(tmp_path.str), C.O_WRONLY | C.O_CREAT | C.O_EXCL | q4bin_safe_flags,
		u32(0o600))
	if fd < 0 {
		return error('failed to open q4bin tmp file for exclusive write: ${tmp_path} (errno=${C.errno})')
	}
	mut written := 0
	for written < file_buf.len {
		nw := C.pwrite(fd, unsafe { voidptr(u64(file_buf.data) + u64(written)) },
			u64(file_buf.len - written), i64(written))
		if nw < 0 {
			if C.errno == C.EINTR {
				continue
			}
			err_no := C.errno
			if C.close(fd) != 0 {
				eprintln('[flat_image] WARN: close failed on ${tmp_path} (errno=${C.errno})')
			}
			q4bin_remove_tmp_checked(tmp_path, 'q4bin_tmp')
			return error('pwrite failed on q4bin tmp file ${tmp_path} (errno=${err_no})')
		}
		if nw == 0 {
			if C.close(fd) != 0 {
				eprintln('[flat_image] WARN: close failed on ${tmp_path} (errno=${C.errno})')
			}
			q4bin_remove_tmp_checked(tmp_path, 'q4bin_tmp')
			return error('short write on q4bin tmp file ${tmp_path}: ${written}/${file_buf.len}')
		}
		written += int(nw)
	}
	fs_rc := C.fsync(fd)
	cl_rc := C.close(fd)
	if fs_rc != 0 {
		q4bin_remove_tmp_checked(tmp_path, 'q4bin_tmp')
		return error('fsync failed on q4bin tmp file ${tmp_path} (errno=${C.errno})')
	}
	if cl_rc != 0 {
		q4bin_remove_tmp_checked(tmp_path, 'q4bin_tmp')
		return error('close failed on q4bin tmp file ${tmp_path} (errno=${C.errno})')
	}
	os.mv(tmp_path, path) or {
		q4bin_remove_tmp_checked(tmp_path, 'q4bin_tmp')
		return error('rename failed on q4bin ${tmp_path} -> ${path}: ${err}')
	}
	dir := os.dir(path)
	target_dir := if dir.len > 0 { dir } else { '.' }
	dfd := C.open(&char(target_dir.str), q4bin_dir_safe_flags, u32(0))
	if dfd < 0 {
		return error('open parent dir failed for q4bin fsync: ${target_dir} (errno=${C.errno})')
	}
	dir_fs_rc := C.fsync(dfd)
	dir_cl_rc := C.close(dfd)
	if dir_fs_rc != 0 {
		return error('fsync parent dir failed for q4bin: ${target_dir} (errno=${C.errno})')
	}
	if dir_cl_rc != 0 {
		return error('close parent dir failed for q4bin: ${target_dir} (errno=${C.errno})')
	}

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
	raw := q4bin_read_all_safe(path)!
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
	aligned_len := align_up(e.length, q4bin_align)
	mut raw_buf := unsafe { nil }
	if C.posix_memalign(&raw_buf, q4bin_align, aligned_len) != 0 || raw_buf == unsafe { nil } {
		return error('posix_memalign failed for ${aligned_len} B')
	}
	defer {
		C.free(raw_buf)
	}
	mut fd := C.open(manifest.path.str, q4bin_o_rdonly | q4bin_safe_flags | q4bin_o_direct, u32(0))
	if fd < 0 && (C.errno == C.EINVAL || C.errno == C.EOPNOTSUPP) {
		fd = C.open(manifest.path.str, q4bin_o_rdonly | q4bin_safe_flags, u32(0))
	}
	if fd < 0 {
		return error('failed to open q4bin image ${manifest.path} (errno=${C.errno})')
	}
	defer {
		if C.close(fd) != 0 {
			eprintln('[flat_image] WARN: close failed on ${manifest.path} (errno=${C.errno})')
		}
	}
	max_chunk := u64(0x7ffff000)
	mut total_read := u64(0)
	for total_read < e.length {
		mut rem := aligned_len - total_read
		if rem > max_chunk {
			rem = max_chunk
		}
		dst := unsafe { voidptr(u64(raw_buf) + total_read) }
		n := C.pread(fd, dst, rem, i64(e.data_offset + total_read))
		if n < 0 {
			if C.errno == C.EINTR {
				continue
			}
			return error('pread failed for ${name} at offset ${e.data_offset + total_read}: errno=${C.errno}')
		}
		if n == 0 {
			break
		}
		total_read += u64(n)
	}
	if total_read < e.length {
		return error('short pread for ${name}: got ${total_read} B, need ${e.length} B')
	}
	mut out := []u8{len: int(e.length)}
	unsafe {
		C.memcpy(out.data, raw_buf, e.length)
	}
	actual_crc := q4bin_crc32c(out)
	if actual_crc != e.crc32c {
		return error('q4bin CRC32C mismatch for ${name}: expected 0x${e.crc32c:08x}, got 0x${actual_crc:08x}')
	}
	return out
}

// ---- VMM POSIX FD Weight-Keeper Daemon Protocol (SCM_RIGHTS warm restart) ----

pub struct WeightKeeperHandle {
pub:
	model_fingerprint string
	vmm_fd            int = -1
	total_bytes       u64
	num_tensors       int
	generation        u64
}

pub struct WeightKeeperRegistry {
pub mut:
	handles map[string]WeightKeeperHandle
	hits    u64
	misses  u64
}

pub fn new_weight_keeper_registry() WeightKeeperRegistry {
	return WeightKeeperRegistry{
		handles: map[string]WeightKeeperHandle{}
	}
}

pub fn (mut r WeightKeeperRegistry) register_handle(h WeightKeeperHandle) ! {
	if h.model_fingerprint.len != 64 {
		return error('WeightKeeperHandle requires 64-hex SHA-256 fingerprint, got len=${h.model_fingerprint.len}')
	}
	if h.vmm_fd < 0 {
		return error('WeightKeeperHandle requires valid POSIX fd >= 0, got ${h.vmm_fd}')
	}
	r.handles[h.model_fingerprint] = h
}

pub fn (mut r WeightKeeperRegistry) acquire_warm(fingerprint string) ?WeightKeeperHandle {
	if h := r.handles[fingerprint] {
		r.hits++
		return h
	}
	r.misses++
	return none
}

pub fn (mut r WeightKeeperRegistry) release_handle(fingerprint string) bool {
	if fingerprint in r.handles {
		r.handles.delete(fingerprint)
		return true
	}
	return false
}

pub fn encode_scm_rights_header(h WeightKeeperHandle) []u8 {
	mut out := []u8{cap: 96}
	out << weight_keeper_magic.bytes()
	out << h.model_fingerprint.bytes()
	q4bin_put_u64(mut out, h.total_bytes)
	q4bin_put_u32(mut out, u32(h.num_tensors))
	q4bin_put_u64(mut out, h.generation)
	return out
}

pub fn decode_scm_rights_header(buf []u8, passed_fd int) !WeightKeeperHandle {
	if buf.len < 92 {
		return error('weight-keeper header too small: ${buf.len} B')
	}
	magic := buf[0..8].bytestr()
	if magic != weight_keeper_magic {
		return error('invalid weight-keeper magic: ${magic}')
	}
	if passed_fd < 0 {
		return error('missing SCM_RIGHTS fd (${passed_fd})')
	}
	fp := buf[8..72].bytestr()
	total := binary.little_endian_u64(buf[72..80])
	nt := int(binary.little_endian_u32(buf[80..84]))
	gen := binary.little_endian_u64(buf[84..92])
	return WeightKeeperHandle{
		model_fingerprint: fp
		vmm_fd:            passed_fd
		total_bytes:       total
		num_tensors:       nt
		generation:        gen
	}
}
