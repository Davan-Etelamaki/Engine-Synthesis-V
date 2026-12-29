module infra

import encoding.utf8
import io
import server.wire
import strings
import sync
import sys
import time

pub const http_pool_tier_sizes = [2048, 8192, 32768, 131072]!
pub const http_pool_tier_max_free = [64, 32, 16, 4]!

// 4-tier bounded byte buffer pool (2 KiB / 8 KiB / 32 KiB / 128 KiB).
@[heap]
pub struct HttpBytesPool {
pub mut:
	tiers [4][][]u8
mut:
	mu sync.Mutex
}

pub fn new_http_bytes_pool() &HttpBytesPool {
	return &HttpBytesPool{}
}

fn http_pool_tier_for_size(size int) int {
	for i, cap_b in http_pool_tier_sizes {
		if size <= cap_b {
			return i
		}
	}
	return -1
}

pub fn (mut p HttpBytesPool) acquire(min_size int) []u8 {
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

pub fn (mut p HttpBytesPool) release(mut buf []u8) {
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
pub struct MultiBuffer {
pub mut:
	chunks    [][]u8
	total_len int
}

pub fn (mut mb MultiBuffer) push_chunk(chunk []u8) {
	if chunk.len == 0 {
		return
	}
	mb.chunks << chunk
	mb.total_len += chunk.len
}

pub fn (mut mb MultiBuffer) release_all(mut pool HttpBytesPool) {
	for i := 0; i < mb.chunks.len; i++ {
		pool.release(mut mb.chunks[i])
	}
	mb.chunks.clear()
	mb.total_len = 0
}

const default_dynbuf_max_bytes = 4 * 1024 * 1024

// BoundedDynBuf enforces a strict upper byte bound with explicit `dynbuf_toobig` rejection.
pub struct BoundedDynBuf {
pub mut:
	data      []u8
	max_bytes int
}

pub fn (mut b BoundedDynBuf) append_bytes(chunk []u8) ! {
	limit := if b.max_bytes > 0 { b.max_bytes } else { default_dynbuf_max_bytes }
	if i64(b.data.len) + i64(chunk.len) > i64(limit) {
		return error('dynbuf_toobig: buffer exceeded ${limit} byte cap')
	}
	b.data << chunk
}

// writev_all_fd performs scatter-gather writev with EINTR retry and partial-write advancement.
pub fn writev_all_fd(fd int, chunks [][]u8) !int {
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
		mut iovs := []sys.SysIoVec{cap: chunks.len - idx}
		mut first := true
		for i := idx; i < chunks.len && iovs.len < 64; i++ {
			c := chunks[i]
			start := if first { off } else { 0 }
			first = false
			if start >= c.len {
				continue
			}
			iovs << sys.SysIoVec{
				base: unsafe { &u8(c.data) + start }
				len:  u64(c.len - start)
			}
		}
		if iovs.len == 0 {
			break
		}
		n := sys.writev(fd, iovs)
		if n < 0 {
			err_no := sys.last_errno()
			if err_no == sys.eintr {
				continue
			}
			return error('writev_io_error: errno=${err_no}')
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

pub struct BufferedHeaderReader {
mut:
	buf []u8
	pos int
	tmp []u8
}

pub fn new_buffered_header_reader(mut pool HttpBytesPool) BufferedHeaderReader {
	mut b := pool.acquire(http_pool_tier_sizes[0])
	mut t := pool.acquire(http_pool_tier_sizes[0])
	return BufferedHeaderReader{
		buf: b
		pos: 0
		tmp: t
	}
}

pub fn (mut br BufferedHeaderReader) leftover_bytes() []u8 {
	if br.pos >= br.buf.len {
		return []u8{}
	}
	return br.buf[br.pos..].clone()
}

pub fn (mut br BufferedHeaderReader) release(mut pool HttpBytesPool) {
	pool.release(mut br.buf)
	pool.release(mut br.tmp)
}

fn (mut b BoundedDynBuf) reset() {
	b.data.clear()
}

pub fn (mut br BufferedHeaderReader) read_line(mut r io.Reader, max_line_bytes int, deadline_ns i64) !string {
	limit := if max_line_bytes > 0 { max_line_bytes } else { wire.http_max_header_line_bytes }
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

pub const stream_fallback_capture_max_bytes = 4 * 1024 * 1024

// StreamFallbackCapture is a bounded prefix capture for the non-streaming
// fallback tool-call parser; SSE wire deltas emit directly from StreamDelta so
// capping this secondary buffer cannot truncate client output.
pub struct StreamFallbackCapture {
pub mut:
	sb        strings.Builder = strings.new_builder(256)
	truncated bool
}

pub fn (mut c StreamFallbackCapture) append(chunk string) {
	if chunk.len == 0 {
		return
	}
	if c.sb.len >= stream_fallback_capture_max_bytes {
		c.truncated = true
		return
	}
	remain := stream_fallback_capture_max_bytes - c.sb.len
	if chunk.len <= remain {
		c.sb.write_string(chunk)
	} else {
		c.sb.write_string(chunk[..remain])
		c.truncated = true
	}
}

pub fn (mut c StreamFallbackCapture) take() string {
	return c.sb.str()
}

pub fn (c &StreamFallbackCapture) len() int {
	return c.sb.len
}

pub fn read_http_header_block_with_leftover_and_pool(mut pool HttpBytesPool, mut r io.Reader, max_line_bytes int, max_total_bytes int, max_headers int, deadline_ns i64) !([]string, []u8) {
	total_cap := if max_total_bytes > 0 { max_total_bytes } else { wire.http_max_header_block_bytes }
	count_cap := if max_headers > 0 { max_headers } else { wire.http_max_header_count }
	mut br := new_buffered_header_reader(mut pool)
	defer {
		br.release(mut pool)
	}
	mut lines := []string{cap: 16}
	mut total_bytes := 0
	for {
		line := br.read_line(mut r, max_line_bytes, deadline_ns)!
		total_bytes += line.len + 2
		if total_bytes > total_cap {
			return error('header_block_too_large: HTTP header block exceeded ${total_cap} byte cap')
		}
		if line.len == 0 {
			break
		}
		if lines.len > count_cap {
			return error('header_count_exceeded: HTTP header count exceeded ${count_cap}')
		}
		lines << line
	}
	return lines, br.leftover_bytes()
}

pub fn read_all_capped_ex(mut r io.Reader, max_bytes int, deadline_ns i64) !([]u8, bool) {
	return read_all_capped_with_initial(mut r, []u8{}, max_bytes, deadline_ns)
}

pub fn read_all_capped_with_initial(mut r io.Reader, initial []u8, max_bytes int, deadline_ns i64) !([]u8, bool) {
	mut out := []u8{cap: if initial.len > 4096 { initial.len } else { 4096 }}
	mut truncated := false
	if initial.len > 0 {
		if initial.len > max_bytes {
			out << initial[..max_bytes]
			return out, true
		}
		out << initial
	}
	mut buf := [8192]u8{}
	for {
		if time.sys_mono_now() >= deadline_ns {
			return error('response read deadline exceeded')
		}
		rem := max_bytes - out.len
		want := if rem <= 0 { 1 } else if rem < buf.len { rem } else { buf.len }
		n := r.read(mut buf[..want]) or {
			if err is io.Eof {
				break
			}
			emsg := err.msg().to_lower()
			if emsg.contains('eof') || emsg.contains('closed') {
				break
			}
			return err
		}
		if n <= 0 {
			break
		}
		if rem <= 0 {
			truncated = true
			break
		}
		out << buf[..n]
	}
	return out, truncated
}
