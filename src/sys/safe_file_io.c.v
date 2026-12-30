module sys

import crypto.rand
import encoding.hex
import os

// Safe POSIX file I/O primitives (O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, fstat
// regular-file checks, exclusive temp + fsync + rename + parent-dir fsync, and
// aligned O_DIRECT pread with tmpfs/EINVAL fallback) shared by L1/L2 packages
// so pure-V format modules never introduce raw C/FFI declarations.

#flag linux -D_GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

fn C.close(fd int) int
@[nonnull: 'buf']
@[noescape: 'buf']
fn C.pread(fd int, buf voidptr, count u64, offset i64) i64
@[nonnull: 'buf']
@[noescape: 'buf']
fn C.pwrite(fd int, buf voidptr, count u64, offset i64) i64
fn C.fsync(fd int) int
@[nonnull: 'buf']
@[noescape: 'buf']
fn C.fstat(fd int, buf &C.stat) int
@[nonnull: 'oldpath, newpath']
@[noescape: 'oldpath, newpath']
fn C.rename(oldpath &char, newpath &char) int
@[nonnull: 'memptr']
@[noescape: 'memptr']
fn C.posix_memalign(memptr &voidptr, alignment u64, size u64) int
fn C.free(ptr voidptr)
@[nonnull: 'dst, src']
@[noescape: 'dst, src']
fn C.memcpy(dst voidptr, src voidptr, n u64) voidptr

const safe_io_o_rdonly = 0
const safe_io_flags = C.O_NOFOLLOW | C.O_NONBLOCK | C.O_CLOEXEC
const safe_io_dir_flags = C.O_RDONLY | C.O_DIRECTORY | C.O_NOFOLLOW | C.O_CLOEXEC
const safe_io_s_ifmt = u32(0o170000)
const safe_io_s_ifreg = u32(0o100000)

fn safe_io_o_direct_flag() int {
	$if linux {
		return C.O_DIRECT
	}
	return 0
}

fn safe_io_unique_temp_path(target_path string) !string {
	nonce := rand.bytes(6)!
	return '${target_path}.${os.getpid()}.${hex.encode(nonce)}.tmp'
}

fn safe_io_remove_tmp_checked(path string, label string) {
	os.rm(path) or {
		eprintln('[${label}] WARN: cleanup remove failed (${path}): ${err}')
	}
}

fn safe_io_align_up(val u64, align u64) !u64 {
	if align == 0 {
		return error('safe_file_io: zero alignment')
	}
	rem := val % align
	if rem == 0 {
		return val
	}
	pad := align - rem
	if val > (~u64(0)) - pad {
		return error('safe_file_io: alignment overflow for ${val} (align=${align})')
	}
	return val + pad
}

fn read_fd_regular_bounded(fd int, max_bytes u64, label string, path_desc string) ![]u8 {
	mut st := C.stat{}
	if C.fstat(fd, &st) != 0 {
		return error('${label}: fstat failed for ${path_desc} (errno=${C.errno})')
	}
	if (u32(st.st_mode) & safe_io_s_ifmt) != safe_io_s_ifreg || st.st_size < 0 {
		return error('${label}: target is not a valid regular file: ${path_desc}')
	}
	fsize := u64(st.st_size)
	if fsize > max_bytes || fsize > u64(0x7fffffff) {
		return error('${label}: file exceeds limit (${fsize} > ${max_bytes}): ${path_desc}')
	}
	mut out := []u8{len: int(fsize)}
	mut done := u64(0)
	for done < fsize {
		n := C.pread(fd, unsafe { voidptr(u64(out.data) + done) }, fsize - done, i64(done))
		if n < 0 {
			if C.errno == C.EINTR {
				continue
			}
			return error('${label}: pread failed for ${path_desc} at off=${done} (errno=${C.errno})')
		}
		if n == 0 {
			return error('${label}: short pread EOF for ${path_desc} (${done}/${fsize})')
		}
		done += u64(n)
	}
	// Detect concurrent growth past the fstat snapshot size.
	mut probe := [1]u8{}
	for {
		extra := C.pread(fd, unsafe { voidptr(&probe[0]) }, u64(1), i64(fsize))
		if extra < 0 {
			if C.errno == C.EINTR {
				continue
			}
			return error('${label}: trailing pread failed for ${path_desc} (errno=${C.errno})')
		}
		if extra > 0 {
			return error('${label}: file grew concurrently during read: ${path_desc}')
		}
		break
	}
	return out
}

// read_regular_bounded_nofollow opens `path` with O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC,
// rejects trailing slashes, verifies S_ISREG and size <= max_bytes, and reads via
// EINTR-safe pread with a trailing concurrent-growth check.
pub fn read_regular_bounded_nofollow(path string, max_bytes u64, label string) ![]u8 {
	if path.len == 0 || path.contains('\x00') {
		return error('${label}: invalid empty or NUL path')
	}
	if path.len > 1 && path.ends_with('/') {
		return error('${label}: path must not end with trailing slash: ${path}')
	}
	if max_bytes > u64(0x7fffffff) {
		return error('${label}: max_bytes exceeds 2 GiB - 1 limit: ${max_bytes}')
	}
	fd := C.open(&char(path.str), safe_io_o_rdonly | safe_io_flags, u32(0))
	if fd < 0 {
		return error('${label}: safe open failed for ${path} (errno=${C.errno})')
	}
	defer {
		if C.close(fd) != 0 {
			eprintln('[${label}] WARN: close failed on ${path} (errno=${C.errno})')
		}
	}
	return read_fd_regular_bounded(fd, max_bytes, label, path)
}

// read_regular_relative_nofollow walks `base_dir` and every component of `rel_path`
// using openat(O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC), rejecting trailing-slash base_dir
// bypasses, traversal segments, symlinks, non-regular files, and concurrent growth.
pub fn read_regular_relative_nofollow(base_dir string, rel_path string, max_bytes u64, label string) ![]u8 {
	if base_dir.len == 0 || base_dir.contains('\x00') {
		return error('${label}: invalid base_dir')
	}
	if base_dir.len > 1 && base_dir.ends_with('/') {
		return error('${label}: base_dir must not end with trailing slash: ${base_dir}')
	}
	if rel_path.len == 0 || rel_path.contains('\x00') || rel_path.starts_with('/')
		|| rel_path.ends_with('/') || rel_path.contains('\\') {
		return error('${label}: invalid relative path: ${rel_path}')
	}
	if max_bytes > u64(0x7fffffff) {
		return error('${label}: max_bytes exceeds 2 GiB - 1 limit: ${max_bytes}')
	}
	parts := rel_path.split('/')
	for seg in parts {
		if seg.len == 0 || seg == '.' || seg == '..' {
			return error('${label}: forbidden relative path segment in ${rel_path}')
		}
	}
	mut cur_dfd := C.open(&char(base_dir.str), safe_io_dir_flags, u32(0))
	if cur_dfd < 0 {
		return error('${label}: safe base_dir open failed for ${base_dir} (errno=${C.errno})')
	}
	for i := 0; i < parts.len - 1; i++ {
		seg := parts[i]
		next_dfd := C.openat(cur_dfd, &char(seg.str), safe_io_dir_flags, u32(0))
		if next_dfd < 0 {
			open_err := C.errno
			if C.close(cur_dfd) != 0 {
				eprintln('[${label}] WARN: close failed on dir fd for ${base_dir} (errno=${C.errno})')
			}
			return error('${label}: safe openat dir failed for ${seg} in ${rel_path} (errno=${open_err})')
		}
		if C.close(cur_dfd) != 0 {
			eprintln('[${label}] WARN: close failed on dir fd for ${base_dir} (errno=${C.errno})')
		}
		cur_dfd = next_dfd
	}
	leaf := parts[parts.len - 1]
	fd := C.openat(cur_dfd, &char(leaf.str), safe_io_o_rdonly | safe_io_flags, u32(0))
	open_err := if fd < 0 { C.errno } else { 0 }
	if C.close(cur_dfd) != 0 {
		eprintln('[${label}] WARN: close failed on parent dir fd for ${rel_path} (errno=${C.errno})')
	}
	if fd < 0 {
		return error('${label}: safe openat file failed for ${rel_path} (errno=${open_err})')
	}
	defer {
		if C.close(fd) != 0 {
			eprintln('[${label}] WARN: close failed on ${rel_path} (errno=${C.errno})')
		}
	}
	return read_fd_regular_bounded(fd, max_bytes, label, rel_path)
}

// read_all_regular_safe opens `path` with O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC,
// verifies it is a regular file <= 2 GiB - 1, and reads all bytes via EINTR-safe pread.
pub fn read_all_regular_safe(path string, label string) ![]u8 {
	return read_regular_bounded_nofollow(path, u64(0x7fffffff), label)
}

// write_atomic_exclusive writes `data` to a unique sibling temp file with O_CREAT|O_EXCL|O_NOFOLLOW,
// fsyncs the temp file, atomically renames it onto `path`, and fsyncs the parent directory.
pub fn write_atomic_exclusive(path string, data []u8, label string) ! {
	tmp_path := safe_io_unique_temp_path(path)!
	fd := C.open(&char(tmp_path.str), C.O_WRONLY | C.O_CREAT | C.O_EXCL | safe_io_flags,
		u32(0o600))
	if fd < 0 {
		return error('${label}: failed to open tmp file for exclusive write: ${tmp_path} (errno=${C.errno})')
	}
	mut written := 0
	for written < data.len {
		nw := C.pwrite(fd, unsafe { voidptr(u64(data.data) + u64(written)) },
			u64(data.len - written), i64(written))
		if nw < 0 {
			if C.errno == C.EINTR {
				continue
			}
			err_no := C.errno
			if C.close(fd) != 0 {
				eprintln('[${label}] WARN: close failed on ${tmp_path} (errno=${C.errno})')
			}
			safe_io_remove_tmp_checked(tmp_path, label)
			return error('${label}: pwrite failed on tmp file ${tmp_path} (errno=${err_no})')
		}
		if nw == 0 {
			if C.close(fd) != 0 {
				eprintln('[${label}] WARN: close failed on ${tmp_path} (errno=${C.errno})')
			}
			safe_io_remove_tmp_checked(tmp_path, label)
			return error('${label}: short write on tmp file ${tmp_path}: ${written}/${data.len}')
		}
		written += int(nw)
	}
	fs_rc := C.fsync(fd)
	cl_rc := C.close(fd)
	if fs_rc != 0 {
		safe_io_remove_tmp_checked(tmp_path, label)
		return error('${label}: fsync failed on tmp file ${tmp_path} (errno=${C.errno})')
	}
	if cl_rc != 0 {
		safe_io_remove_tmp_checked(tmp_path, label)
		return error('${label}: close failed on tmp file ${tmp_path} (errno=${C.errno})')
	}
	if C.rename(&char(tmp_path.str), &char(path.str)) != 0 {
		err_no := C.errno
		safe_io_remove_tmp_checked(tmp_path, label)
		return error('${label}: atomic rename failed ${tmp_path} -> ${path} (errno=${err_no})')
	}
	dir := os.dir(path)
	target_dir := if dir.len > 0 { dir } else { '.' }
	dfd := C.open(&char(target_dir.str), safe_io_dir_flags, u32(0))
	if dfd < 0 {
		return error('${label}: open parent dir failed for fsync: ${target_dir} (errno=${C.errno})')
	}
	dir_fs_rc := C.fsync(dfd)
	dir_cl_rc := C.close(dfd)
	if dir_fs_rc != 0 {
		return error('${label}: fsync parent dir failed: ${target_dir} (errno=${C.errno})')
	}
	if dir_cl_rc != 0 {
		return error('${label}: close parent dir failed: ${target_dir} (errno=${C.errno})')
	}
}

// pread_o_direct_aligned reads `length` bytes from `offset` using an `alignment`-aligned
// buffer and O_DIRECT (falling back to buffered pread on unaligned offset or when the
// filesystem rejects O_DIRECT with EINVAL/EOPNOTSUPP on open or pread).
pub fn pread_o_direct_aligned(path string, offset u64, length u64, alignment u64, label string) ![]u8 {
	if length == 0 {
		return []u8{}
	}
	if alignment == 0 || (alignment & (alignment - 1)) != 0 || alignment < u64(sizeof(voidptr)) {
		return error('${label}: invalid alignment ${alignment} (must be power of two >= ${sizeof(voidptr)})')
	}
	if length > u64(0x7fffffff) {
		return error('${label}: read length exceeds 2 GiB - 1 limit: ${length}')
	}
	if offset > u64(0x7fffffffffffffff) || length > u64(0x7fffffffffffffff) - offset {
		return error('${label}: read range overflows i64 offset (offset=${offset}, len=${length})')
	}
	aligned_len := safe_io_align_up(length, alignment)!
	mut raw_buf := unsafe { nil }
	if C.posix_memalign(&raw_buf, alignment, aligned_len) != 0 || raw_buf == unsafe { nil } {
		return error('${label}: posix_memalign failed for ${aligned_len} B')
	}
	defer {
		C.free(raw_buf)
	}
	direct_flag := safe_io_o_direct_flag()
	mut use_direct := direct_flag != 0 && (offset % alignment) == 0
	open_flags := if use_direct {
		safe_io_o_rdonly | safe_io_flags | direct_flag
	} else {
		safe_io_o_rdonly | safe_io_flags
	}
	mut fd := C.open(&char(path.str), open_flags, u32(0))
	if use_direct && fd < 0 && (C.errno == C.EINVAL || C.errno == C.EOPNOTSUPP) {
		use_direct = false
		fd = C.open(&char(path.str), safe_io_o_rdonly | safe_io_flags, u32(0))
	}
	if fd < 0 {
		return error('${label}: failed to open ${path} (errno=${C.errno})')
	}
	defer {
		if fd >= 0 && C.close(fd) != 0 {
			eprintln('[${label}] WARN: close failed on ${path} (errno=${C.errno})')
		}
	}
	mut st := C.stat{}
	if C.fstat(fd, &st) != 0 {
		return error('${label}: fstat failed for ${path} (errno=${C.errno})')
	}
	if (u32(st.st_mode) & safe_io_s_ifmt) != safe_io_s_ifreg || st.st_size < 0 {
		return error('${label}: target is not a valid regular file: ${path}')
	}
	max_chunk := u64(0x7ffff000)
	mut total_read := u64(0)
	for total_read < length {
		if offset > (~u64(0)) - total_read || offset + total_read > u64(0x7fffffffffffffff) {
			return error('${label}: pread offset overflow (offset=${offset}, total_read=${total_read})')
		}
		mut rem := aligned_len - total_read
		if rem > max_chunk {
			rem = max_chunk
		}
		dst := unsafe { voidptr(u64(raw_buf) + total_read) }
		n := C.pread(fd, dst, rem, i64(offset + total_read))
		if n < 0 {
			if C.errno == C.EINTR {
				continue
			}
			if use_direct && (C.errno == C.EINVAL || C.errno == C.EOPNOTSUPP) {
				if C.close(fd) != 0 {
					eprintln('[${label}] WARN: close failed before buffered fallback on ${path} (errno=${C.errno})')
				}
				fd = C.open(&char(path.str), safe_io_o_rdonly | safe_io_flags, u32(0))
				if fd < 0 {
					return error('${label}: buffered fallback open failed for ${path} (errno=${C.errno})')
				}
				mut st_fb := C.stat{}
				if C.fstat(fd, &st_fb) != 0 {
					return error('${label}: buffered fallback fstat failed for ${path} (errno=${C.errno})')
				}
				if (u32(st_fb.st_mode) & safe_io_s_ifmt) != safe_io_s_ifreg || st_fb.st_size < 0 {
					return error('${label}: buffered fallback target is not a valid regular file: ${path}')
				}
				use_direct = false
				continue
			}
			return error('${label}: pread failed at offset ${offset + total_read}: errno=${C.errno}')
		}
		if n == 0 {
			break
		}
		total_read += u64(n)
	}
	if total_read < length {
		return error('${label}: short pread: got ${total_read} B, need ${length} B')
	}
	mut out := []u8{len: int(length)}
	unsafe {
		C.memcpy(out.data, raw_buf, length)
	}
	return out
}
