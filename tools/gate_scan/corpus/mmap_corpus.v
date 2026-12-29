module corpus

import os
import runtime

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <dirent.h>
#include <string.h>

struct C.stat {
	st_size i64
	st_mode u32
}

struct C.dirent {
	d_type u8
	d_name [256]char
}

fn C.open(pathname &char, flags int) int
fn C.close(fd int) int
fn C.fstat(fd int, buf &C.stat) int
fn C.lstat(pathname &char, buf &C.stat) int
fn C.mmap(addr voidptr, length u64, prot int, flags int, fd int, offset i64) voidptr
fn C.munmap(addr voidptr, length u64) int
fn C.madvise(addr voidptr, length u64, advice int) int
fn C.memchr(s voidptr, c int, n u64) voidptr
fn C.opendir(name &char) voidptr
fn C.readdir(dirp voidptr) &C.dirent
fn C.closedir(dirp voidptr) int

const dt_unknown = u8(0)
const dt_dir = u8(4)
const dt_reg = u8(8)
const dt_lnk = u8(10)
const s_ifmt = u32(0o170000)
const s_ifreg = u32(0o100000)
const s_ifdir = u32(0o040000)

pub struct MappedFile {
pub mut:
	ptr    &u8 = unsafe { nil }
	len    int
	mapped bool
}

pub fn open_mapped_file(path string) !MappedFile {
	fd := C.open(&char(path.str), C.O_RDONLY | C.O_NOFOLLOW | C.O_NONBLOCK | C.O_CLOEXEC)
	if fd < 0 {
		return error('open failed (missing, unreadable, or symlink rejected): ${path}')
	}
	mut st := C.stat{}
	if C.fstat(fd, &st) != 0 {
		C.close(fd)
		return error('fstat failed: ${path}')
	}
	if (st.st_mode & s_ifmt) != s_ifreg {
		C.close(fd)
		return error('non-regular file rejected: ${path}')
	}
	if st.st_size <= 0 {
		C.close(fd)
		return MappedFile{}
	}
	sz := u64(st.st_size)
	raw := C.mmap(unsafe { nil }, sz, C.PROT_READ, C.MAP_PRIVATE, fd, 0)
	C.close(fd)
	if raw == unsafe { voidptr(i64(-1)) } {
		return error('mmap failed: ${path}')
	}
	C.madvise(raw, sz, C.MADV_SEQUENTIAL)
	return MappedFile{
		ptr:    unsafe { &u8(raw) }
		len:    int(st.st_size)
		mapped: true
	}
}

pub fn (m &MappedFile) bytes() []u8 {
	if !m.mapped || m.len <= 0 || m.ptr == unsafe { nil } {
		return []u8{}
	}
	return unsafe { m.ptr.vbytes(m.len) }
}

pub fn (mut m MappedFile) close() {
	if m.mapped && m.ptr != unsafe { nil } && m.len > 0 {
		C.munmap(voidptr(m.ptr), u64(m.len))
	}
	m.ptr = unsafe { nil }
	m.len = 0
	m.mapped = false
}

pub fn is_binary_buffer(data []u8) bool {
	if data.len == 0 {
		return false
	}
	check_len := if data.len < 8192 { data.len } else { 8192 }
	found := C.memchr(voidptr(data.data), 0, u64(check_len))
	return found != unsafe { nil }
}

pub fn count_newlines_fast(data []u8) int {
	n := data.len
	if n == 0 {
		return 0
	}
	mut count := 0
	mut i := 0
	ones := u64(0x0101010101010101)
	highs := u64(0x8080808080808080)
	nl_mask := u64(0x0a0a0a0a0a0a0a0a)
	// Batched SWAR newline count: accumulate up to 255 8-byte words per lane
	// before horizontal sum to prevent per-byte overflow.
	for i + 8 <= n {
		mut acc := u64(0)
		mut rounds := 0
		for i + 8 <= n && rounds < 255 {
			w := unsafe { *(&u64(&data[i])) }
			x := w ^ nl_mask
			eq := ((x - ones) & (~x)) & highs
			acc += eq >> 7
			i += 8
			rounds++
		}
		count += int(acc & 0xff) + int((acc >> 8) & 0xff) + int((acc >> 16) & 0xff)
			+ int((acc >> 24) & 0xff) + int((acc >> 32) & 0xff) + int((acc >> 40) & 0xff)
			+ int((acc >> 48) & 0xff) + int((acc >> 56) & 0xff)
	}
	for i < n {
		if data[i] == `\n` {
			count++
		}
		i++
	}
	if data[n - 1] != `\n` {
		count++
	}
	return count
}

pub fn default_skip_dirs() []string {
	return ['.git', 'build', 'bin', '.v3cache', '.reviews', 'node_modules']
}

fn walk_corpus_rec(dir string, skip_map map[string]bool, mut out []string) {
	dp := C.opendir(&char(dir.str))
	if dp == unsafe { nil } {
		return
	}
	defer {
		C.closedir(dp)
	}
	for {
		ent := C.readdir(dp)
		if ent == unsafe { nil } {
			break
		}
		name := unsafe { cstring_to_vstring(&ent.d_name[0]) }
		if name == '.' || name == '..' {
			continue
		}
		dtype := ent.d_type
		if dtype == dt_lnk {
			continue
		}
		full := '${dir}/${name}'
		if dtype == dt_dir {
			if name in skip_map {
				continue
			}
			walk_corpus_rec(full, skip_map, mut out)
		} else if dtype == dt_reg {
			out << full
		} else if dtype == dt_unknown {
			mut st := C.stat{}
			if C.lstat(&char(full.str), &st) != 0 {
				continue
			}
			mode := st.st_mode & s_ifmt
			if mode == s_ifdir {
				if name in skip_map {
					continue
				}
				walk_corpus_rec(full, skip_map, mut out)
			} else if mode == s_ifreg {
				out << full
			}
		}
	}
}

pub fn walk_corpus(root string, skip_dirs []string) []string {
	mut skip_map := map[string]bool{}
	for d in skip_dirs {
		skip_map[d] = true
	}
	mut out := []string{cap: 1024}
	clean_root := root.trim_right('/')
	if !os.is_dir(clean_root) {
		return out
	}
	walk_corpus_rec(clean_root, skip_map, mut out)
	return out
}

pub fn worker_count(n_items int) int {
	if n_items <= 1 {
		return 1
	}
	mut nr := runtime.nr_cpus()
	if nr < 1 {
		nr = 1
	}
	hard_cap := if nr > 2 { (nr - 1) / 2 } else { 1 }
	mut cpus := 4
	if cpus > hard_cap {
		cpus = hard_cap
	}
	env_raw := os.getenv('ESV_MAX_TOTAL_JOBS').trim_space()
	if env_raw.len > 0 {
		env_j := env_raw.int()
		if env_j > 0 && env_j.str() == env_raw {
			cpus = if env_j < hard_cap { env_j } else { hard_cap }
		}
	}
	if cpus < 1 {
		cpus = 1
	}
	if cpus > n_items {
		return n_items
	}
	return cpus
}

pub fn parallel_map[T](items []string, worker_fn fn ([]string) T) []T {
	n := items.len
	if n == 0 {
		return []T{}
	}
	nw := worker_count(n)
	if nw <= 1 {
		return [worker_fn(items)]
	}
	chunk := (n + nw - 1) / nw
	mut threads := []thread T{cap: nw - 1}
	mut start := 0
	mut chunks := [][]string{cap: nw}
	for start < n {
		mut end := start + chunk
		if end > n {
			end = n
		}
		chunks << items[start..end]
		start = end
	}
	for i := 1; i < chunks.len; i++ {
		c := chunks[i]
		threads << spawn worker_fn(c)
	}
	mut results := []T{cap: chunks.len}
	results << worker_fn(chunks[0])
	for t in threads {
		results << t.wait()
	}
	return results
}

@[inline]
pub fn is_ident_char(c u8) bool {
	return (c >= `a` && c <= `z`) || (c >= `A` && c <= `Z`) || (c >= `0` && c <= `9`) || c == `_`
}

@[inline]
pub fn is_digit(c u8) bool {
	return c >= `0` && c <= `9`
}
