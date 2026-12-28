module server

import encoding.utf8
import io
import sync
import time

#include <sys/uio.h>
#include <errno.h>

struct C.iovec {
mut:
	iov_base voidptr
	iov_len  u64
}

fn C.writev(fd int, iov &C.iovec, iovcnt int) i64

const http_pool_tier_sizes = [2048, 8192, 32768, 131072]!
const http_pool_tier_max_free = [64, 32, 16, 4]!

// 4-tier bounded byte buffer pool (2 KiB / 8 KiB / 32 KiB / 128 KiB).
@[heap]
struct HttpBytesPool {
mut:
	mu    sync.Mutex
	tiers [4][][]u8
}

const global_http_bytes_pool = &HttpBytesPool{}

fn http_pool_tier_for_size(size int) int {
	for i, cap_b in http_pool_tier_sizes {
		if size <= cap_b {
			return i
		}
	}
	return -1
}

fn (mut p HttpBytesPool) acquire(min_size int) []u8 {
	want := if min_size > 0 { min_size } else { http_pool_tier_sizes[0] }
	tier := http_pool_tier_for_size(want)
	if tier < 0 {
		return []u8{len: want}
	}
	tier_cap := http_pool_tier_sizes[tier]
	p.mu.@lock()
	if p.tiers[tier].len > 0 {
		mut buf := p.tiers[tier].pop()
		p.mu.unlock()
		unsafe { buf.flags.set(.noslices) }
		buf.clear()
		if buf.cap < tier_cap {
			return []u8{cap: tier_cap}
		}
		return buf
	}
	p.mu.unlock()
	return []u8{cap: tier_cap}
}

fn (mut p HttpBytesPool) release(mut buf []u8) {
	tier := http_pool_tier_for_size(buf.cap)
	if tier < 0 || buf.cap != http_pool_tier_sizes[tier] {
		return
	}
	buf.clear()
	p.mu.@lock()
	if p.tiers[tier].len < http_pool_tier_max_free[tier] {
		p.tiers[tier] << buf
	}
	p.mu.unlock()
}

// MultiBuffer stores non-contiguous byte chunks with tracked aggregate length.
struct MultiBuffer {
mut:
	chunks    [][]u8
	total_len int
}

fn (mut mb MultiBuffer) push_chunk(chunk []u8) {
	if chunk.len == 0 {
		return
	}
	mb.chunks << chunk
	mb.total_len += chunk.len
}

fn (mut mb MultiBuffer) release_all(mut pool HttpBytesPool) {
	for i := 0; i < mb.chunks.len; i++ {
		pool.release(mut mb.chunks[i])
	}
	mb.chunks.clear()
	mb.total_len = 0
}

const default_dynbuf_max_bytes = 4 * 1024 * 1024

// BoundedDynBuf enforces a strict upper byte bound with explicit `dynbuf_toobig` rejection.
struct BoundedDynBuf {
mut:
	data      []u8
	max_bytes int
}

fn (mut b BoundedDynBuf) append_bytes(chunk []u8) ! {
	limit := if b.max_bytes > 0 { b.max_bytes } else { default_dynbuf_max_bytes }
	if i64(b.data.len) + i64(chunk.len) > i64(limit) {
		return error('dynbuf_toobig: buffer exceeded ${limit} byte cap')
	}
	b.data << chunk
}

// writev_all_fd performs scatter-gather writev with EINTR retry and partial-write advancement.
fn writev_all_fd(fd int, chunks [][]u8) !int {
	if fd < 0 {
		return error('writev_invalid_fd: negative file descriptor')
	}
	mut total_written := 0
	mut idx := 0
	mut off := 0
	for idx < chunks.len {
		if chunks[idx].len == 0 || off >= chunks[idx].len {
			idx++
			off = 0
			continue
		}
		mut iovs := []C.iovec{cap: chunks.len - idx}
		mut first := true
		for i := idx; i < chunks.len && iovs.len < 64; i++ {
			c := chunks[i]
			start := if first { off } else { 0 }
			first = false
			if start >= c.len {
				continue
			}
			iovs << C.iovec{
				iov_base: unsafe { &u8(c.data) + start }
				iov_len:  u64(c.len - start)
			}
		}
		if iovs.len == 0 {
			break
		}
		n := C.writev(fd, iovs.data, iovs.len)
		if n < 0 {
			if C.errno == C.EINTR {
				continue
			}
			return error('writev_io_error: errno=${C.errno}')
		}
		if n == 0 {
			return error('writev_zero_write: peer closed descriptor')
		}
		mut rem := int(n)
		total_written += rem
		for rem > 0 && idx < chunks.len {
			avail := chunks[idx].len - off
			if rem < avail {
				off += rem
				rem = 0
			} else {
				rem -= avail
				idx++
				off = 0
			}
		}
	}
	return total_written
}

struct BufferedHeaderReader {
mut:
	buf []u8
	pos int
	tmp []u8
}

fn new_buffered_header_reader(mut pool HttpBytesPool) BufferedHeaderReader {
	mut b := pool.acquire(http_pool_tier_sizes[0])
	mut t := pool.acquire(http_pool_tier_sizes[0])
	return BufferedHeaderReader{
		buf: b
		pos: 0
		tmp: t
	}
}

fn (mut br BufferedHeaderReader) leftover_bytes() []u8 {
	if br.pos >= br.buf.len {
		return []u8{}
	}
	return br.buf[br.pos..].clone()
}

fn (mut br BufferedHeaderReader) release(mut pool HttpBytesPool) {
	pool.release(mut br.buf)
	pool.release(mut br.tmp)
}

fn (mut b BoundedDynBuf) reset() {
	b.data.clear()
}

fn (mut br BufferedHeaderReader) read_line(mut r io.Reader, max_line_bytes int, deadline_ns i64) !string {
	limit := if max_line_bytes > 0 { max_line_bytes } else { http_max_header_line_bytes }
	mut line := BoundedDynBuf{
		data:      []u8{cap: 128}
		max_bytes: limit
	}
	defer {
		line.reset()
	}
	for {
		if br.pos < br.buf.len {
			mut nl := -1
			for i := br.pos; i < br.buf.len; i++ {
				if br.buf[i] == `\n` {
					nl = i
					break
				}
			}
			if nl >= 0 {
				line.append_bytes(br.buf[br.pos..nl]) or {
					return error('header_line_too_long: header line exceeded ${limit} byte cap')
				}
				br.pos = nl + 1
				break
			}
			line.append_bytes(br.buf[br.pos..]) or {
				return error('header_line_too_long: header line exceeded ${limit} byte cap')
			}
			br.buf.clear()
			br.pos = 0
		}
		if deadline_ns > 0 && time.sys_mono_now() >= deadline_ns {
			return error('header_read_timeout: request header read deadline exceeded')
		}
		unsafe {
			br.tmp.len = http_pool_tier_sizes[0]
		}
		n := r.read(mut br.tmp) or {
			unsafe {
				br.tmp.len = 0
			}
			if err is io.Eof {
				if line.data.len == 0 {
					return error('header_read_eof: unexpected EOF before header line')
				}
				break
			}
			emsg := err.msg().to_lower()
			if emsg.contains('eof') || emsg.contains('closed') {
				if line.data.len == 0 {
					return error('header_read_eof: connection closed before header line')
				}
				break
			}
			return error('header_read_io: ${err.msg()}')
		}
		unsafe {
			br.tmp.len = if n > 0 { n } else { 0 }
		}
		if n <= 0 {
			if line.data.len == 0 {
				return error('header_read_eof: zero bytes before header line')
			}
			break
		}
		br.buf << br.tmp
		br.tmp.clear()
	}
	return validate_header_line_bytes(line.data)
}

fn validate_header_line_bytes(raw []u8) !string {
	mut line := raw.clone()
	if line.len > 0 && line[line.len - 1] == `\r` {
		line.delete_last()
	}
	for b in line {
		if b == `\r` || b == 0 || (b < 0x20 && b != `\t`) || b == 0x7f {
			return error('header_invalid_ctl: disallowed control byte in HTTP header line')
		}
	}
	if !utf8.validate(line.data, line.len) {
		return error('header_invalid_utf8: non-UTF-8 bytes in HTTP header line')
	}
	return line.bytestr()
}
