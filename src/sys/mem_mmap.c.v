// Pure-V-typed C heap, memory-mapping, madvise, mlock, prefetch, page-size,
// and volatile zeroization boundary so non-.c.v modules never reference C.*.
module sys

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
	return unsafe { C.mmap(addr, length, prot, flags, fd, offset) }
}

pub fn munmap(addr voidptr, length u64) int {
	return unsafe { int(C.munmap(addr, uint(length))) }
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
