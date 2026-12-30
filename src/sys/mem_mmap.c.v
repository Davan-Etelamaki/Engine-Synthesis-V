// Pure-V-typed C heap, memory-mapping, madvise, mlock, prefetch, page-size,
// and volatile zeroization boundary so non-.c.v modules never reference C.*.
module sys

import os

#include <errno.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

// Single module owner of volatile_zero.h. Its body is guarded by
// `!defined(V3CACHE_NATIVE_INTERFACE) || defined(V3CACHE_NATIVE_OWNER)`:
// do NOT set `#flag -DV3CACHE_NATIVE_OWNER` globally; pass
// -DV3CACHE_NATIVE_OWNER only when compiling the owning `module sys` TU.
#insert "@VMODROOT/src/storage/volatile_zero.h"

fn C.__builtin_prefetch(addr voidptr, rw int, locality int)
fn C.mmap(addr voidptr, length u64, prot int, flags int, fd int, offset i64) voidptr
fn C.madvise(addr voidptr, length u64, advice int) int
fn C.mlock(addr voidptr, len u64) int
fn C.munlock(addr voidptr, len u64) int
fn C.esv_volatile_zero(ptr voidptr, len u64)

fn os_madv_hugepage() int {
	$if linux {
		return int(C.MADV_HUGEPAGE)
	}
	return 0
}

fn os_madv_dontdump() int {
	$if linux {
		return int(C.MADV_DONTDUMP)
	}
	return 0
}

fn os_map_hugetlb() int {
	$if linux {
		return int(C.MAP_HUGETLB)
	}
	return 0
}

fn os_map_huge_shift() int {
	$if linux {
		return int(C.MAP_HUGE_SHIFT)
	}
	return 0
}

fn os_map_huge_mask() int {
	$if linux {
		return int(C.MAP_HUGE_MASK)
	}
	return 0
}

fn os_map_huge_size(log2_bytes u32) int {
	$if linux {
		return int(log2_bytes << u32(C.MAP_HUGE_SHIFT))
	}
	return 0
}

fn parse_hugepagesize_bytes(meminfo string) u64 {
	for raw_line in meminfo.split_into_lines() {
		line := raw_line.trim_space()
		if !line.starts_with('Hugepagesize:') {
			continue
		}
		fields := line.all_after('Hugepagesize:').trim_space().fields()
		if fields.len != 2 || fields[1] != 'kB' {
			return 0
		}
		num_str := fields[0]
		if num_str.len == 0 {
			return 0
		}
		max_kb := (~u64(0)) / u64(1024)
		mut kb := u64(0)
		for b in num_str.bytes() {
			if b < `0` || b > `9` {
				return 0
			}
			d := u64(b - `0`)
			if kb > (max_kb - d) / u64(10) {
				return 0
			}
			kb = kb * u64(10) + d
		}
		if kb == 0 {
			return 0
		}
		bytes := kb * u64(1024)
		if (bytes & (bytes - 1)) != 0 {
			return 0
		}
		return bytes
	}
	return 0
}

// Intentionally uncached (no Gate 17/23 un-keyed mutable global/static state);
// only hit on cold-path anonymous MAP_HUGETLB allocations with shift == 0.
fn default_hugepage_size_bytes() u64 {
	$if linux {
		if raw := os.read_file('/proc/meminfo') {
			parsed := parse_hugepagesize_bytes(raw)
			if parsed >= 4096 {
				return parsed
			}
		} else {
			eprintln('[sys.mmap] WARN: failed to read /proc/meminfo for Hugepagesize: ${err}; defaulting to 2 MiB')
		}
	}
	return u64(2) * 1024 * 1024
}

fn hugepage_size_for_flags(flags int, default_hp u64) u64 {
	if map_hugetlb == 0 || (flags & map_hugetlb) == 0 {
		return 0
	}
	shift := int((u32(flags) >> u32(map_huge_shift)) & u32(map_huge_mask))
	if shift == 0 {
		return if default_hp >= 4096 { default_hp } else { u64(2) * 1024 * 1024 }
	}
	if shift < 12 || shift >= 63 {
		return 0
	}
	return u64(1) << u64(shift)
}

fn sanitize_mmap_flags_with_default(length u64, flags int, fd int, default_hp u64) (int, bool, u64) {
	if map_hugetlb == 0 || (flags & map_hugetlb) == 0 {
		return flags, false, 0
	}
	// Never silently downgrade file-backed or non-anonymous MAP_HUGETLB mappings;
	// let the kernel validate and fail closed with EINVAL/MAP_FAILED if invalid.
	if (flags & map_anonymous) == 0 || fd >= 0 {
		return flags, false, 0
	}
	hp_size := hugepage_size_for_flags(flags, default_hp)
	if hp_size == 0 || length == 0 {
		return flags, false, hp_size
	}
	if (length % hp_size) != 0 {
		huge_bits := map_hugetlb | int(u32(map_huge_mask) << u32(map_huge_shift))
		return flags & ~huge_bits, true, hp_size
	}
	return flags, false, hp_size
}

pub const map_hugetlb = os_map_hugetlb()
const map_huge_shift = os_map_huge_shift()
const map_huge_mask = os_map_huge_mask()
pub const map_huge_2mb = os_map_huge_size(21)
pub const map_huge_1gb = os_map_huge_size(30)

pub const prot_read = int(C.PROT_READ)
pub const prot_write = int(C.PROT_WRITE)
pub const map_shared = int(C.MAP_SHARED)
pub const map_private = int(C.MAP_PRIVATE)
pub const map_anonymous = int(C.MAP_ANONYMOUS)
pub const map_populate = int(C.MAP_POPULATE)
pub const map_failed = unsafe { voidptr(-1) }
pub const madv_random = int(C.MADV_RANDOM)
pub const madv_willneed = int(C.MADV_WILLNEED)
pub const madv_dontneed = int(C.MADV_DONTNEED)
pub const madv_hugepage = os_madv_hugepage()
pub const madv_dontdump = os_madv_dontdump()
pub const ms_async = int(C.MS_ASYNC)
pub const ms_sync = int(C.MS_SYNC)

pub fn c_malloc(size u64) voidptr {
	return unsafe { C.malloc(uint(size)) }
}

pub fn c_free(ptr voidptr) {
	C.free(ptr)
}

pub fn c_memcpy(dst voidptr, src voidptr, n u64) voidptr {
	return C.memcpy(dst, src, n)
}

pub fn c_memset(dst voidptr, val int, n u64) voidptr {
	return unsafe { C.memset(dst, i32(val), uint(n)) }
}

pub fn prefetch_read(addr voidptr, locality int) {
	match locality {
		0 { C.__builtin_prefetch(addr, 0, 0) }
		1 { C.__builtin_prefetch(addr, 0, 1) }
		2 { C.__builtin_prefetch(addr, 0, 2) }
		else { C.__builtin_prefetch(addr, 0, 3) }
	}
}

pub fn posix_memalign(alignment u64, size u64) (int, voidptr) {
	mut ptr := unsafe { nil }
	rc := C.posix_memalign(&ptr, alignment, size)
	return rc, ptr
}

pub fn mmap(addr voidptr, length u64, prot int, flags int, fd int, offset i64) voidptr {
	mut eff_flags := flags
	if map_hugetlb != 0 && (flags & map_hugetlb) != 0 && (flags & map_anonymous) != 0 && fd < 0 {
		shift := int((u32(flags) >> u32(map_huge_shift)) & u32(map_huge_mask))
		default_hp := if shift == 0 { default_hugepage_size_bytes() } else { u64(0) }
		next_flags, fell_back, hp_size := sanitize_mmap_flags_with_default(length, flags, fd,
			default_hp)
		if fell_back {
			eprintln('[sys.mmap] WARN: length=${length} not aligned to hugepage size ${hp_size}; falling back to regular pages')
			eff_flags = next_flags
		}
	}
	return unsafe { C.mmap(addr, length, prot, eff_flags, fd, offset) }
}

pub fn munmap(addr voidptr, length u64) int {
	rc := unsafe { int(C.munmap(addr, uint(length))) }
	if rc < 0 {
		err_no := last_errno()
		eprintln('[sys.munmap] ERROR: munmap(addr=${addr}, length=${length}) failed (rc=${rc}, errno=${err_no})')
		unsafe {
			C.errno = i32(err_no)
		}
	}
	return rc
}

pub fn msync(addr voidptr, length u64, flags int) int {
	return int(C.msync(addr, uint(length), i32(flags)))
}

pub fn madvise(addr voidptr, length u64, advice int) int {
	return C.madvise(addr, length, advice)
}

pub fn mlock(addr voidptr, length u64) int {
	return C.mlock(addr, length)
}

pub fn munlock(addr voidptr, length u64) int {
	return C.munlock(addr, length)
}

pub fn page_size() i64 {
	return unsafe { C.sysconf(i32(C._SC_PAGESIZE)) }
}

pub fn volatile_zero(ptr voidptr, length u64) {
	C.esv_volatile_zero(ptr, length)
}
