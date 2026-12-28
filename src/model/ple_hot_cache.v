module model

#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

fn C.open(pathname &char, flags int, mode u32) int
fn C.fstat(fd int, buf &C.stat) int
fn C.pread(fd int, buf voidptr, count u64, offset i64) i64
fn C.close(fd int) int

const ple_o_rdonly = int(C.O_RDONLY)
const ple_o_nofollow = int(C.O_NOFOLLOW)
const ple_o_nonblock = int(C.O_NONBLOCK)
const ple_o_cloexec = int(C.O_CLOEXEC)
const ple_eintr = int(C.EINTR)
const ple_cache_ways = 4
const ple_s_ifmt = u32(0o170000)
const ple_s_ifreg = u32(0o100000)
const ple_max_i64 = u64(0x7fffffffffffffff)

// open_ple_pread_file opens a regular non-symlink file for persistent pread access
// using O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC and verifies S_ISREG via fstat.
pub fn open_ple_pread_file(path string) !int {
	if path.len == 0 {
		return error('open_ple_pread_file: empty path')
	}
	fd := C.open(path.str, ple_o_rdonly | ple_o_nofollow | ple_o_nonblock | ple_o_cloexec, u32(0))
	if fd < 0 {
		return error('open_ple_pread_file: failed to open ${path}: errno=${C.errno}')
	}
	mut st := C.stat{}
	if C.fstat(fd, &st) != 0 {
		err_no := C.errno
		_ = C.close(fd)
		return error('open_ple_pread_file: fstat failed on ${path}: errno=${err_no}')
	}
	if (u32(st.st_mode) & ple_s_ifmt) != ple_s_ifreg {
		_ = C.close(fd)
		return error('open_ple_pread_file: ${path} is not a regular file (mode=0o${u32(st.st_mode):o})')
	}
	return fd
}

// ple_pread_exact reads exactly count bytes from fd at offset with EINTR retry.
pub fn ple_pread_exact(fd int, buf voidptr, count u64, offset i64) ! {
	if fd < 0 {
		return error('ple_pread_exact: invalid fd ${fd}')
	}
	if offset < 0 {
		return error('ple_pread_exact: negative offset ${offset}')
	}
	if count > 0 && buf == unsafe { nil } {
		return error('ple_pread_exact: nil buffer for count=${count}')
	}
	if count > ple_max_i64 - u64(offset) {
		return error('ple_pread_exact: offset+count overflows i64 offset=${offset} count=${count}')
	}
	mut done := u64(0)
	for done < count {
		dst := unsafe { voidptr(u64(buf) + done) }
		cur_off := offset + i64(done)
		n := C.pread(fd, dst, count - done, cur_off)
		if n < 0 {
			if C.errno == ple_eintr {
				continue
			}
			return error('ple_pread_exact: pread failed at offset=${cur_off} errno=${C.errno}')
		}
		if n == 0 {
			return error('ple_pread_exact: unexpected EOF after ${done}/${count} bytes at offset=${offset}')
		}
		done += u64(n)
	}
}

// close_ple_pread_file closes fd and surfaces any close(2) error.
pub fn close_ple_pread_file(fd int) ! {
	if fd < 0 {
		return
	}
	if C.close(fd) != 0 {
		return error('close_ple_pread_file: close(${fd}) failed errno=${C.errno}')
	}
}

// PleFourWayClockCache is a 4-way set-associative host-RAM row cache using clock
// replacement and a persistent O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC pread descriptor.
pub struct PleFourWayClockCache {
pub:
	num_sets  int
	row_bytes int
	base_off  i64
mut:
	fd         int = -1
	tags       []u64
	valid      []bool
	ref_bits   []bool
	clock_hand []int
	data       []u8
pub mut:
	hits      u64
	misses    u64
	evictions u64
}

pub fn new_ple_four_way_clock_cache(path string, base_off i64, num_sets int, row_bytes int) !PleFourWayClockCache {
	if num_sets <= 0 || row_bytes <= 0 {
		return error('new_ple_four_way_clock_cache: num_sets and row_bytes must be > 0')
	}
	if base_off < 0 {
		return error('new_ple_four_way_clock_cache: negative base_off ${base_off}')
	}
	if num_sets > max_int / ple_cache_ways {
		return error('new_ple_four_way_clock_cache: num_sets=${num_sets} overflows total_slots')
	}
	total_slots := num_sets * ple_cache_ways
	if u64(total_slots) > u64(max_int) / u64(row_bytes) {
		return error('new_ple_four_way_clock_cache: cache size overflow slots=${total_slots} row_bytes=${row_bytes}')
	}
	fd := open_ple_pread_file(path)!
	return PleFourWayClockCache{
		num_sets:   num_sets
		row_bytes:  row_bytes
		base_off:   base_off
		fd:         fd
		tags:       []u64{len: total_slots}
		valid:      []bool{len: total_slots}
		ref_bits:   []bool{len: total_slots}
		clock_hand: []int{len: num_sets}
		data:       []u8{len: total_slots * row_bytes}
	}
}

// get_or_load_row copies row_id into dst. Returns true on cache hit, false on miss (loaded via pread).
pub fn (mut c PleFourWayClockCache) get_or_load_row(row_id u64, mut dst []u8) !bool {
	if c.fd < 0 {
		return error('PleFourWayClockCache: cache is closed')
	}
	if dst.len < c.row_bytes {
		return error('PleFourWayClockCache: dst len ${dst.len} < row_bytes ${c.row_bytes}')
	}
	set_idx := int(row_id % u64(c.num_sets))
	base_slot := set_idx * ple_cache_ways
	rb := u64(c.row_bytes)
	for w := 0; w < ple_cache_ways; w++ {
		slot := base_slot + w
		if c.valid[slot] && c.tags[slot] == row_id {
			c.ref_bits[slot] = true
			c.hits++
			src_off := u64(slot) * rb
			unsafe {
				vmemcpy(dst.data, voidptr(u64(c.data.data) + src_off), c.row_bytes)
			}
			return true
		}
	}
	// Cache miss: never increment hits on cold faults.
	c.misses++
	mut hand := c.clock_hand[set_idx]
	mut victim_w := -1
	for {
		slot := base_slot + hand
		if !c.valid[slot] {
			victim_w = hand
			hand = (hand + 1) % ple_cache_ways
			break
		}
		if !c.ref_bits[slot] {
			victim_w = hand
			hand = (hand + 1) % ple_cache_ways
			c.evictions++
			break
		}
		c.ref_bits[slot] = false
		hand = (hand + 1) % ple_cache_ways
	}
	c.clock_hand[set_idx] = hand
	vslot := base_slot + victim_w
	if rb > ple_max_i64 || row_id > ple_max_i64 / rb {
		return error('PleFourWayClockCache: row offset overflow row_id=${row_id} row_bytes=${c.row_bytes}')
	}
	rel_off := row_id * rb
	if u64(c.base_off) > ple_max_i64 - rel_off || u64(c.base_off) + rel_off > ple_max_i64 - rb {
		return error('PleFourWayClockCache: file offset+len overflow base_off=${c.base_off} rel_off=${rel_off} row_bytes=${c.row_bytes}')
	}
	file_off := c.base_off + i64(rel_off)
	dst_off := u64(vslot) * rb
	dst_slot := unsafe { voidptr(u64(c.data.data) + dst_off) }
	ple_pread_exact(c.fd, dst_slot, rb, file_off)!
	c.tags[vslot] = row_id
	c.valid[vslot] = true
	c.ref_bits[vslot] = true
	unsafe {
		vmemcpy(dst.data, dst_slot, c.row_bytes)
	}
	return false
}

pub fn (mut c PleFourWayClockCache) close() ! {
	fd := c.fd
	c.fd = -1
	close_ple_pread_file(fd)!
}
