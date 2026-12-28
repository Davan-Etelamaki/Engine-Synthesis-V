module server

import io
import json2
import net
import net.http
import os
import strings
import substrate
import sync
import sync.stdatomic
import time

#include <poll.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <errno.h>
#include <pthread.h>
#include <unistd.h>
#include <fcntl.h>

struct C.pollfd {
	fd      int
	events  i16
	revents i16
}

fn C.poll(fds &C.pollfd, nfds u64, timeout int) int
fn C.recv(sockfd i32, buf voidptr, len uint, flags i32) i32
fn C.setsockopt(sockfd int, level int, optname int, optval voidptr, optlen u32) int
fn C.shutdown(sockfd int, how int) int
fn C.pthread_self() uint
fn C.pipe(fds &i32) i32
fn C.fcntl(fd i32, cmd i32, arg i32) i32
fn C.write(fd i32, buf voidptr, count u64) i64
fn C.read(fd i32, buf voidptr, count u64) i64
fn C.close(fd i32) i32

// ===== D1-15: Out-of-band Non-blocking Cancel Pipe + ABA-safe cancel_epoch =====

@[heap]
pub struct CancelPipe {
pub mut:
	read_fd    int = -1
	write_fd   int = -1
	epoch      i64 = 1
	mu         sync.Mutex
	job_epochs map[int]i64
	signals    u64
}

pub fn new_cancel_pipe() &CancelPipe {
	mut fds := [2]i32{}
	mut rfd := -1
	mut wfd := -1
	if C.pipe(&fds[0]) == 0 {
		rfd = int(fds[0])
		wfd = int(fds[1])
		for fd in [rfd, wfd] {
			flags := C.fcntl(i32(fd), i32(C.F_GETFL), i32(0))
			if flags >= 0 {
				C.fcntl(i32(fd), i32(C.F_SETFL), flags | i32(C.O_NONBLOCK))
			}
			fdflags := C.fcntl(i32(fd), i32(C.F_GETFD), i32(0))
			if fdflags >= 0 {
				C.fcntl(i32(fd), i32(C.F_SETFD), fdflags | i32(C.FD_CLOEXEC))
			}
		}
	}
	return &CancelPipe{
		read_fd:    rfd
		write_fd:   wfd
		epoch:      1
		job_epochs: map[int]i64{}
	}
}

pub fn (mut cp CancelPipe) register_job(job_id int) i64 {
	ep := stdatomic.add_i64(&cp.epoch, 1)
	cp.mu.@lock()
	cp.job_epochs[job_id] = ep
	cp.mu.unlock()
	return ep
}

pub fn (mut cp CancelPipe) signal_cancel(job_id int, expected_epoch i64) bool {
	if expected_epoch <= 0 {
		return false
	}
	cp.mu.@lock()
	cur := cp.job_epochs[job_id] or { i64(0) }
	if cur != expected_epoch {
		cp.mu.unlock()
		return false
	}
	cp.job_epochs.delete(job_id)
	cp.signals++
	wfd := cp.write_fd
	cp.mu.unlock()
	stdatomic.add_i64(&cp.epoch, 1)
	if wfd >= 0 {
		b := u8(1)
		_ = C.write(i32(wfd), &b, u64(1))
	}
	return true
}

pub fn (mut cp CancelPipe) is_cancelled(job_id int, expected_epoch i64) bool {
	if expected_epoch <= 0 {
		return false
	}
	cp.mu.@lock()
	cur := cp.job_epochs[job_id] or { i64(0) }
	cp.mu.unlock()
	return cur != expected_epoch
}

pub fn (mut cp CancelPipe) unregister_job(job_id int, expected_epoch i64) {
	if expected_epoch <= 0 {
		return
	}
	cp.mu.@lock()
	if cur := cp.job_epochs[job_id] {
		if cur == expected_epoch {
			cp.job_epochs.delete(job_id)
		}
	}
	empty := cp.job_epochs.len == 0
	cp.mu.unlock()
	if empty {
		_ = cp.drain_pipe()
	}
}

fn (mut cp CancelPipe) drain_pipe() int {
	rfd := cp.read_fd
	if rfd < 0 {
		return 0
	}
	mut total := 0
	mut buf := [64]u8{}
	for {
		n := C.read(i32(rfd), &buf[0], u64(64))
		if n <= 0 {
			break
		}
		total += int(n)
	}
	return total
}

pub fn (mut cp CancelPipe) close() {
	cp.mu.@lock()
	rfd := cp.read_fd
	wfd := cp.write_fd
	cp.read_fd = -1
	cp.write_fd = -1
	cp.job_epochs.clear()
	cp.mu.unlock()
	if rfd >= 0 {
		C.close(i32(rfd))
	}
	if wfd >= 0 {
		C.close(i32(wfd))
	}
}

// ===== D1-14: RFC 9112 §9.6 drain_before_close =====

pub fn drain_before_close_fd(fd int, max_bytes int) int {
	if fd < 0 {
		return 0
	}
	cap_bytes := if max_bytes > 0 { max_bytes } else { 65536 }
	_ = C.shutdown(fd, C.SHUT_WR)
	mut drained := 0
	mut buf := [4096]u8{}
	for drained < cap_bytes {
		mut pfd := C.pollfd{
			fd:      fd
			events:  i16(C.POLLIN)
			revents: 0
		}
		rc := C.poll(&pfd, 1, 10)
		if rc <= 0 || (pfd.revents & i16(C.POLLIN)) == 0 {
			break
		}
		mut want := cap_bytes - drained
		if want > 4096 {
			want = 4096
		}
		n := C.recv(fd, &buf[0], uint(want), C.MSG_DONTWAIT)
		if n <= 0 {
			break
		}
		drained += int(n)
	}
	return drained
}

fn drain_before_close(mut conn net.TcpConn, max_bytes int) int {
	return drain_before_close_fd(conn.handle, max_bytes)
}

fn enable_tcp_nodelay(conn &net.TcpConn) {
	if conn.handle < 0 {
		return
	}
	one := int(1)
	C.setsockopt(conn.handle, C.IPPROTO_TCP, C.TCP_NODELAY, &one, u32(sizeof(int)))
}

pub fn is_fd_peer_closed(fd int) bool {
	if fd < 0 {
		return false
	}
	mut pfd := C.pollfd{
		fd:      fd
		events:  i16(C.POLLIN | C.POLLERR | C.POLLHUP | C.POLLRDHUP)
		revents: 0
	}
	rc := C.poll(&pfd, 1, 0)
	if rc <= 0 {
		return false
	}
	if (pfd.revents & i16(C.POLLERR | C.POLLHUP | C.POLLRDHUP | C.POLLNVAL)) != 0 {
		return true
	}
	if (pfd.revents & i16(C.POLLIN)) != 0 {
		mut b := u8(0)
		n := C.recv(fd, &b, 1, C.MSG_PEEK | C.MSG_DONTWAIT)
		if n == 0 {
			return true
		}
		if n < 0 {
			err_no := C.errno
			if err_no != C.EAGAIN && err_no != C.EWOULDBLOCK && err_no != C.EINTR {
				return true
			}
		}
	}
	return false
}

pub fn is_tcp_peer_closed(conn &net.TcpConn) bool {
	return is_fd_peer_closed(conn.handle)
}

fn (mut h Handler) set_thread_conn_fd(fd int) {
	tid := u64(C.pthread_self())
	h.conn_fds_mu.@lock()
	h.conn_fds[tid] = fd
	h.conn_fds_mu.unlock()
}

fn (mut h Handler) clear_thread_conn_fd() {
	tid := u64(C.pthread_self())
	h.conn_fds_mu.@lock()
	h.conn_fds.delete(tid)
	h.conn_fds_mu.unlock()
}

fn (mut h Handler) get_thread_conn_fd() int {
	tid := u64(C.pthread_self())
	h.conn_fds_mu.@lock()
	fd := h.conn_fds[tid] or { -1 }
	h.conn_fds_mu.unlock()
	return fd
}

// is_shutdown_requested reports whether graceful server shutdown has been initiated.
pub fn (h &Handler) is_shutdown_requested() bool {
	return stdatomic.load_i64(&h.shutdown_flag) != 0
}

// shutdown_active_conns marks shutdown requested and calls shutdown(SHUT_RDWR) on
// all tracked client sockets so blocked reads and idle keep-alive loops exit promptly.
pub fn (mut h Handler) shutdown_active_conns() int {
	stdatomic.store_i64(&h.shutdown_flag, 1)
	h.conn_fds_mu.@lock()
	mut fds := []int{cap: h.conn_fds.len}
	for _, fd in h.conn_fds {
		if fd >= 0 {
			fds << fd
		}
	}
	h.conn_fds_mu.unlock()
	mut signaled := 0
	for fd in fds {
		rc := C.shutdown(fd, C.SHUT_RDWR)
		if rc == 0 {
			signaled++
		} else {
			err_no := C.errno
			if err_no != C.ENOTCONN && err_no != C.EBADF {
				eprintln('[engine-synthesis] warning: shutdown(fd=${fd}) failed errno=${err_no}')
			}
		}
	}
	return signaled
}

fn (mut h Handler) run_serialized(work fn ()) {
	if h.owner != unsafe { nil } {
		h.owner.run_barrier(work)
	} else {
		h.mu.@lock()
		work()
		h.mu.unlock()
	}
}

@[heap]
struct SseEmitState {
pub mut:
	headers_sent bool
	ended        bool
	write_ok     bool = true
	tool_idx     int
	seq_num      int
	blk_idx      int
	blk_type     string
	text_sb      strings.Builder = strings.new_builder(256)
	out_sb       strings.Builder = strings.new_builder(512)
}

fn sse_headers_string_for_req(req http.Request) string {
	raw_path := req.url.all_before('?')
	path := if raw_path.len > 1 { raw_path.trim_right('/') } else { raw_path }
	cors_hdr := if path.len > 0 && is_sensitive_cors_path(path) {
		''
	} else {
		orig := resolve_cors_origin(req)
		if orig.len > 0 && orig != '*' {
			'Access-Control-Allow-Origin: ${orig}\r\nVary: Origin\r\n'
		} else {
			''
		}
	}
	return 'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache, no-transform\r\nX-Accel-Buffering: no\r\nConnection: close\r\nTransfer-Encoding: chunked\r\n${cors_hdr}\r\n'
}

fn sse_headers_string() string {
	return sse_headers_string_for_req(http.Request{})
}

fn write_sse_headers(mut conn net.TcpConn) ! {
	req_id, req := get_conn_request_context(conn.handle)
	hdr := sse_headers_string_for_req_with_id(req, req_id)
	conn.write_string(hdr) or {
		set_conn_sse_outcome(conn.handle, 499, 'sse_header_write_failed')
		return err
	}
	set_conn_sse_outcome_if_unset(conn.handle, 200, '')
}

fn write_sse_chunk(mut conn net.TcpConn, data string) ! {
	if data.len == 0 {
		return
	}
	conn.write_string('${data.len:x}\r\n${data}\r\n') or {
		set_conn_sse_outcome(conn.handle, 499, 'sse_write_failed')
		return err
	}
}

fn encode_sse_chunk_frame(payload []u8) ![]u8 {
	if payload.len <= 0 {
		return error('invalid sse chunk payload length')
	}
	header_len := 18
	if payload.len > max_int - header_len - 2 {
		return error('sse chunk payload length overflow')
	}
	hex := '0123456789abcdef'
	mut hdr := [20]u8{}
	mut pos := 18
	hdr[18] = `\r`
	hdr[19] = `\n`
	mut v := u64(payload.len)
	for v > 0 {
		pos--
		hdr[pos] = hex[int(v & 0x0f)]
		v >>= 4
	}
	frame_len := (20 - pos) + payload.len + 2
	mut frame := []u8{cap: frame_len}
	frame << hdr[pos..20]
	frame << payload
	frame << `\r`
	frame << `\n`
	return frame
}

fn write_sse_chunk_sb(mut conn net.TcpConn, mut sb strings.Builder) ! {
	if sb.len == 0 {
		return
	}
	defer {
		sb.go_back_to(0)
	}
	frame := encode_sse_chunk_frame(sb)!
	conn.write(frame) or {
		set_conn_sse_outcome(conn.handle, 499, 'sse_write_failed')
		return err
	}
}

fn write_sse_end(mut conn net.TcpConn) ! {
	conn.write_string('0\r\n\r\n') or {
		set_conn_sse_outcome(conn.handle, 499, 'sse_end_write_failed')
		return err
	}
	set_conn_sse_outcome_if_unset(conn.handle, 200, '')
}

fn finalize_sse_stream(mut conn net.TcpConn, mut emit SseEmitState) {
	if !emit.headers_sent || emit.ended {
		return
	}
	emit.ended = true
	write_sse_end_logged(mut conn, 'sse_finalize')
}

fn write_http_response_pooled_logged(mut conn net.TcpConn, mut pool ServerBufferPool, orig http.Response, keep_alive bool, ctx string) {
	write_http_response_pooled(mut conn, mut pool, orig, keep_alive) or {
		eprintln('[server] warning: ${ctx} write_http_response_pooled failed: ${err}')
	}
}

fn write_http_response_pooled_ex_logged(mut conn net.TcpConn, mut pool ServerBufferPool, orig http.Response, keep_alive bool, omit_body bool, ctx string) bool {
	write_http_response_pooled_ex(mut conn, mut pool, orig, keep_alive, omit_body) or {
		eprintln('[server] warning: ${ctx} write_http_response_pooled_ex failed: ${err}')
		return false
	}
	return true
}

fn write_http_response_pooled_ex(mut conn net.TcpConn, mut pool ServerBufferPool, orig http.Response, keep_alive bool, omit_body bool) ! {
	mut resp := orig
	match resp.http_version {
		'1.0', '1.1', '2.0' {}
		else {
			resp.set_version(.v1_1)
		}
	}
	if resp.status_code >= 100 && resp.status_code <= 599 {
		if resp.status_msg == '' {
			resp.status_msg = http.status_from_int(resp.status_code).str()
		}
	} else if resp.status_code == 0 {
		resp.set_status(.ok)
	} else {
		resp.set_status(.internal_server_error)
	}
	if !resp.header.contains(.content_length) {
		resp.header.set(.content_length, '${resp.body.len}')
	}
	if !resp.header.contains(.connection) {
		if keep_alive {
			resp.header.set(.connection, 'keep-alive')
		} else {
			resp.header.set(.connection, 'close')
		}
	}
	if resp.status_code >= 400 {
		set_conn_sse_outcome(conn.handle, resp.status_code, 'http_error')
	} else {
		set_conn_sse_outcome_if_unset(conn.handle, resp.status_code, '')
	}
	// Serialize status line, headers, and optional body directly into the pooled buffer to avoid double copy.
	hdr_str := resp.header.render(version: resp.version())
	head_prefix := 'HTTP/${resp.http_version} ${resp.status_code} ${resp.status_msg}\r\n'
	body_len := if omit_body { 0 } else { resp.body.len }
	total_len := head_prefix.len + hdr_str.len + 2 + body_len
	if pool != unsafe { nil } {
		mut buf := pool.acquire(total_len)
		defer {
			pool.release(mut buf)
		}
		buf << head_prefix.bytes()
		buf << hdr_str.bytes()
		buf << `\r`
		buf << `\n`
		if !omit_body {
			buf << resp.body.bytes()
		}
		conn.write(buf) or { return err }
		return
	}
	mut sb := strings.new_builder(total_len)
	sb.write_string(head_prefix)
	sb.write_string(hdr_str)
	sb.write_string('\r\n')
	if !omit_body {
		sb.write_string(resp.body)
	}
	conn.write_string(sb.str())!
}

fn write_http_response_pooled(mut conn net.TcpConn, mut pool ServerBufferPool, orig http.Response, keep_alive bool) ! {
	write_http_response_pooled_ex(mut conn, mut pool, orig, keep_alive, false)!
}

fn write_http_response(mut conn net.TcpConn, orig http.Response, keep_alive bool) ! {
	mut nil_pool := &ServerBufferPool(unsafe { nil })
	write_http_response_pooled(mut conn, mut nil_pool, orig, keep_alive)!
}

fn parse_chunk_size_strict(size_hex string, max_val u64) !u64 {
	if size_hex.len == 0 || size_hex.len > 16 {
		return error('invalid chunk size')
	}
	mut val := u64(0)
	for b in size_hex.bytes() {
		d := hex_digit_val(b)
		if d < 0 {
			return error('invalid hex digit in chunk size')
		}
		if val > (max_val >> 4) {
			return error('request body too large')
		}
		val = (val << 4) | u64(d)
		if val > max_val {
			return error('request body too large')
		}
	}
	return val
}

fn parse_content_length_strict(s string) !u64 {
	t := s.trim_space()
	if t.len == 0 || t.len > 20 {
		return error('invalid content-length')
	}
	mut val := u64(0)
	max_u64 := u64(0x7fffffffffffffff)
	for b in t.bytes() {
		if b < `0` || b > `9` {
			return error('invalid content-length')
		}
		d := u64(b - `0`)
		if val > (max_u64 - d) / 10 {
			return error('content-length overflow')
		}
		val = val * 10 + d
	}
	return val
}

fn read_exact_bytes(mut reader io.BufferedReader, mut buf []u8, mut conn net.TcpConn, deadline_ns u64) ! {
	mut got := 0
	for got < buf.len {
		now := time.sys_mono_now()
		if now >= deadline_ns {
			return error('request read deadline exceeded')
		}
		rem := deadline_ns - now
		conn.set_read_timeout(time.Duration(i64(rem)))
		n := reader.read(mut buf[got..])!
		if n <= 0 {
			return error('unexpected EOF in request body')
		}
		got += n
	}
}

fn read_chunked_request_body(mut reader io.BufferedReader, mut conn net.TcpConn, max_body_size int, deadline_ns u64) !string {
	mut out := []u8{}
	max_u := u64(max_body_size)
	for {
		now := time.sys_mono_now()
		if now >= deadline_ns {
			return error('request read deadline exceeded')
		}
		conn.set_read_timeout(time.Duration(i64(deadline_ns - now)))
		line := reader.read_line(max_len: 8192)!
		size_hex := line.all_before(';').trim_space()
		chunk_len_u := parse_chunk_size_strict(size_hex, max_u)!
		if chunk_len_u == 0 {
			mut trailers := 0
			for {
				tnow := time.sys_mono_now()
				if tnow >= deadline_ns {
					return error('request read deadline exceeded')
				}
				conn.set_read_timeout(time.Duration(i64(deadline_ns - tnow)))
				trailer := reader.read_line(max_len: 8192)!
				if trailer.len == 0 {
					break
				}
				trailers++
				if trailers > 64 {
					return error('too many chunked trailers')
				}
			}
			break
		}
		chunk_len := int(chunk_len_u)
		if max_body_size > 0 && u64(out.len) + chunk_len_u > max_u {
			return error('request body too large')
		}
		mut buf := []u8{len: chunk_len}
		read_exact_bytes(mut reader, mut buf, mut conn, deadline_ns)!
		mut crlf := []u8{len: 2}
		read_exact_bytes(mut reader, mut crlf, mut conn, deadline_ns)!
		if crlf[0] != `\r` || crlf[1] != `\n` {
			return error('missing CRLF after chunk data')
		}
		out << buf
	}
	return out.bytestr()
}

fn http_read_deadline_ns() u64 {
	raw := os.getenv('ESV_READ_DEADLINE_SEC').trim_space()
	mut sec := 30
	if raw.len > 0 {
		v := raw.int()
		if v > 0 && v <= 300 {
			sec = v
		}
	}
	return u64(sec) * u64(1_000_000_000)
}

fn http_write_timeout() time.Duration {
	raw := os.getenv('ESV_WRITE_TIMEOUT_SEC').trim_space()
	mut sec := 30
	if raw.len > 0 {
		v := raw.int()
		if v > 0 && v <= 600 {
			sec = v
		}
	}
	return time.Duration(sec) * time.second
}

fn read_http1_request_checked(mut h Handler, mut reader io.BufferedReader, mut conn net.TcpConn, peer_ip string) (http.Request, ?http.Response, bool) {
	max_body_size := 64 * 1024 * 1024
	read_budget_ns := http_read_deadline_ns()
	deadline_ns := time.sys_mono_now() + read_budget_ns
	conn.set_read_timeout(time.Duration(i64(read_budget_ns)))
	mut req := http.parse_request_head_with_timeout(mut reader, mut conn, time.Duration(i64(read_budget_ns))) or {
		if err is http.RequestHeaderLimitError {
			return http.Request{}, err_resp(.request_header_fields_too_large,
				'Request header block exceeds 64 KiB limit', 'headers_too_large'), true
		}
		if time.sys_mono_now() >= deadline_ns {
			return http.Request{}, err_resp(.request_timeout, 'Request read deadline exceeded', 'request_timeout'), true
		}
		if err is io.Eof {
			return http.Request{}, none, false
		}
		emsg := err.msg().to_lower()
		if emsg.contains('timed out') || emsg.contains('timeout') {
			return http.Request{}, err_resp(.request_timeout, 'Request read deadline exceeded', 'request_timeout'), true
		}
		if emsg.contains('eof') || emsg.contains('reset by peer') || emsg.contains('broken pipe')
			|| emsg.contains('closed') {
			return http.Request{}, none, false
		}
		return http.Request{}, err_resp(.bad_request, 'Malformed HTTP request: ${err.msg()}', 'invalid_http_request'), true
	}
	if time.sys_mono_now() >= deadline_ns {
		return req, err_resp(.request_timeout, 'Request read deadline exceeded', 'request_timeout'), true
	}
	path := req.url.all_before('?')
	validate_request_path(path) or {
		return req, err_resp(.bad_request, err.msg(), 'invalid_request_path'), true
	}
	te_vals := req.header.values(.transfer_encoding)
	cl_vals := req.header.values(.content_length)
	has_te := te_vals.len > 0
	has_cl := cl_vals.len > 0
	if has_te && has_cl {
		return req, err_resp(.bad_request, 'Conflicting Transfer-Encoding and Content-Length headers', 'invalid_framing'), true
	}
	if cl_vals.len > 1 {
		return req, err_resp(.bad_request, 'Duplicate Content-Length headers', 'duplicate_content_length'), true
	}
	mut expected_cl := u64(0)
	if has_cl {
		expected_cl = parse_content_length_strict(cl_vals[0]) or {
			return req, err_resp(.bad_request, 'Invalid Content-Length header', 'invalid_content_length'), true
		}
		if expected_cl > u64(max_body_size) {
			return req, err_resp(.request_entity_too_large, 'Request body exceeds 64 MiB limit', 'payload_too_large'), true
		}
	}
	// Short-circuit OPTIONS preflight BEFORE 100-continue or body allocation (H6).
	if req.method == .options {
		if expected_cl > 0 || has_te {
			return req, err_resp(.bad_request, 'OPTIONS request must not carry a body', 'options_body_forbidden'), true
		}
		return req, none, true
	}
	// Single canonical pre-body admission pipeline: DNS-rebinding -> auth -> rate-limit (H1).
	if !h.check_loopback_dns_rebinding(req, path) {
		return req, strip_cors_if_sensitive(err_resp(.forbidden, 'Forbidden: non-loopback Host/Origin on loopback-bound endpoint', 'dns_rebinding_blocked'),
			path), true
	}
	auth_ok, auth_status, auth_code := h.check_scoped_auth(req, path)
	if !auth_ok {
		auth_msg := if auth_status == .forbidden {
			'Forbidden: insufficient API key scope'
		} else {
			'Unauthorized'
		}
		return req, strip_cors_if_sensitive(err_resp(auth_status, auth_msg, auth_code),
			path), true
	}
	if path != '/health' && !rate_limit_allow_client(request_client_key_trusted(req, peer_ip, h.trusted_proxies)) {
		return req, strip_cors_if_sensitive(err_resp(.too_many_requests, 'Rate limit exceeded', 'rate_limit_exceeded'),
			path), true
	}
	if exp := req.header.get(.expect) {
		if exp.trim_space().to_lower() == '100-continue' {
			conn.write_string('HTTP/1.1 100 Continue\r\n\r\n') or {
				return req, none, false
			}
		}
	}
	if has_te {
		if te_vals.len != 1 || te_vals[0].trim_space().to_lower() != 'chunked' {
			return req, err_resp(.bad_request, 'Unsupported Transfer-Encoding', 'unsupported_transfer_encoding'), true
		}
		body := read_chunked_request_body(mut reader, mut conn, max_body_size, deadline_ns) or {
			msg := err.msg()
			if msg.contains('too large') {
				return req, err_resp(.request_entity_too_large, msg, 'payload_too_large'), true
			}
			return req, err_resp(.bad_request, msg, 'invalid_chunked_body'), true
		}
		req.data = body
		return req, none, true
	}
	if expected_cl > 0 {
		mut body := []u8{len: int(expected_cl)}
		read_exact_bytes(mut reader, mut body, mut conn, deadline_ns) or {
			if err.msg().contains('deadline exceeded') {
				return req, err_resp(.request_timeout, 'Request read deadline exceeded', 'request_timeout'), true
			}
			return req, err_resp(.bad_request, 'Truncated request body: ${err}', 'truncated_body'), true
		}
		req.data = body.bytestr()
	}
	return req, none, true
}

fn is_json_ws_byte(b u8) bool {
	return b == ` ` || b == `\t` || b == `\r` || b == `\n`
}

// Fast pre-check for top-level `"stream": true` so non-streaming payloads
// carrying `"stream": false` skip a full JSON decode in SSE routing.
fn json_has_stream_true_candidate(data string) bool {
	needle := '"stream"'
	mut search_from := 0
	for search_from < data.len {
		rel := data[search_from..].index(needle) or { return false }
		mut idx := search_from + rel + needle.len
		for idx < data.len && is_json_ws_byte(data[idx]) {
			idx++
		}
		if idx < data.len && data[idx] == `:` {
			idx++
			for idx < data.len && is_json_ws_byte(data[idx]) {
				idx++
			}
			if idx + 4 <= data.len && data[idx] == `t` && data[idx + 1] == `r`
				&& data[idx + 2] == `u` && data[idx + 3] == `e` {
				return true
			}
		}
		search_from = search_from + rel + needle.len
	}
	return false
}

fn detect_streaming_sse_request(req http.Request, path string) (bool, map[string]json2.Any) {
	if req.method != .post {
		return false, map[string]json2.Any{}
	}
	norm_path := if path.len > 1 { path.trim_right('/') } else { path }
	if norm_path == '/v1/image/agent/edit' {
		if m := decode_json_object(req.data) {
			return true, m
		}
		return true, {
			'__es_invalid_json': json2.Any(true)
		}
	}
	if norm_path !in ['/v1/chat/completions', '/v1/completions', '/v1/responses', '/v1/messages',
		'/v1/v1/messages'] {
		return false, map[string]json2.Any{}
	}
	if !json_has_stream_true_candidate(req.data) {
		return false, map[string]json2.Any{}
	}
	if m := decode_json_object(req.data) {
		if sv := m['stream'] {
			match sv {
				bool {
					if sv {
						return true, m
					}
				}
				else {}
			}
		}
	}
	return false, map[string]json2.Any{}
}

struct TcpConnDeadlineReader {
mut:
	conn &net.TcpConn
}

fn (mut r TcpConnDeadlineReader) read(mut buf []u8) !int {
	return r.conn.read(mut buf)
}

pub fn serve_tcp_conn(mut h Handler, mut conn net.TcpConn) {
	defer {
		conn.close() or {}
	}
	enable_tcp_nodelay(&conn)
	h.set_thread_conn_fd(conn.handle)
	defer {
		h.clear_thread_conn_fd()
	}
	conn.set_read_timeout(time.Duration(i64(http_read_deadline_ns())))
	conn.set_write_timeout(http_write_timeout())
	peer_ip := conn.peer_ip() or { 'local' }
	cidr_rules := h.live_cidr_rules()
	if cidr_rules.len > 0 && !substrate.cidr_allows_ip(cidr_rules, peer_ip) {
		write_http_response_pooled_logged(mut conn, mut h.buf_pool, err_resp(.forbidden, 'Forbidden: client IP not allowed', 'ip_not_allowed'), false, 'cidr_reject')
		return
	}

	mut conn_reader := TcpConnDeadlineReader{
		conn: conn
	}
	mut reader := io.new_buffered_reader(reader: conn_reader)
	defer {
		unsafe {
			reader.free()
		}
	}

	mut req_count := 0
	for {
		if h.is_shutdown_requested() {
			return
		}
		req, err_opt, ok := read_http1_request_checked(mut h, mut reader, mut conn, peer_ip)
		if !ok {
			return
		}
		if err_r := err_opt {
			if write_http_response_pooled_ex_logged(mut conn, mut h.buf_pool, err_r, false, req.method == .head, 'parse_err') {
				drain_before_close(mut conn, 65536)
			}
			return
		}
		req_count++
		raw_path := req.url.all_before('?')
		path := if raw_path.len > 1 { raw_path.trim_right('/') } else { raw_path }

		if is_websocket_upgrade(req, path) {
			if !h.check_loopback_dns_rebinding(req, path) {
				write_http_response_logged(mut conn, err_resp(.forbidden, 'Forbidden: non-loopback Host/Origin on loopback-bound endpoint', 'dns_rebinding_blocked'), false, 'ws_dns_rebinding')
				return
			}
			ws_auth_ok, ws_auth_status, ws_auth_code := h.check_scoped_auth(req, path)
			if !ws_auth_ok {
				ws_auth_msg := if ws_auth_status == .forbidden {
					'Forbidden: insufficient API key scope'
				} else {
					'Unauthorized'
				}
				write_http_response_logged(mut conn, err_resp(ws_auth_status, ws_auth_msg, ws_auth_code),
					false, 'ws_auth')
				return
			}
			mut ws_tenant_key := ''
			defer {
				if ws_tenant_key.len > 0 {
					h.tenant_quotas.release_slot(ws_tenant_key)
				}
			}
			if h.tenant_quotas.tenants.len > 0 {
				presented := extract_presented_api_key(req)
				if presented.len == 0 {
					write_http_response_logged(mut conn, err_resp(.unauthorized, 'Tenant API key required', 'missing_api_key'), false, 'ws_tenant_missing')
					return
				}
				dec := h.tenant_quotas.authenticate_and_acquire_at(presented, '', i64(time.sys_mono_now()))
				if !dec.allowed {
					write_http_response_logged(mut conn, err_resp(dec.status, 'Tenant quota or authentication rejected', dec.error_code), false, 'ws_tenant_denied')
					return
				}
				ws_tenant_key = presented
			}
			mut ws_lane := LaneAdmissionReservation{
				released: true
			}
			defer {
				if h.lane_admission != unsafe { nil } && !ws_lane.released {
					h.lane_admission.release(mut ws_lane)
				}
			}
			if h.lane_admission != unsafe { nil } {
				if res := h.lane_admission.admit('inference', 1) {
					ws_lane = res
					if ws_lane.outcome == .shed_enforced {
						write_http_response_logged(mut conn, err_resp(.too_many_requests, 'Inference lane overloaded', 'lane_admission_shed'), false, 'ws_lane_shed')
						return
					}
				}
			}
			mut ws_p3 := p3_compat_state()
			if sup_resp := ws_p3.check_supervisor_inference_gate(path) {
				write_http_response_logged(mut conn, sup_resp, false, 'ws_supervisor_gate')
				return
			}
			if path == '/v1/ws/prefill' {
				h.serve_prefill_websocket(req, mut reader, mut conn)
			} else {
				h.serve_responses_websocket(req, mut reader, mut conn)
			}
			return
		}

		is_sse, mut sse_map := detect_streaming_sse_request(req, path)
		if is_sse {
			if !h.check_loopback_dns_rebinding(req, path) {
				write_http_response_pooled_logged(mut conn, mut h.buf_pool, err_resp(.forbidden, 'Forbidden: non-loopback Host/Origin on loopback-bound endpoint', 'dns_rebinding_blocked'), false, 'sse_dns_rebinding')
				drain_before_close(mut conn, 65536)
				return
			}
			sse_auth_ok, sse_auth_status, sse_auth_code := h.check_scoped_auth(req, path)
			if !sse_auth_ok {
				sse_auth_msg := if sse_auth_status == .forbidden {
					'Forbidden: insufficient API key scope'
				} else {
					'Unauthorized'
				}
				write_http_response_pooled_logged(mut conn, mut h.buf_pool, err_resp(sse_auth_status, sse_auth_msg, sse_auth_code),
					false, 'sse_auth')
				drain_before_close(mut conn, 65536)
				return
			}
			if path == '/v1/image/agent/edit' {
				if _ := sse_map['__es_invalid_json'] {
					write_http_response_pooled_logged(mut conn, mut h.buf_pool, err_resp(.bad_request, 'Invalid JSON body', 'invalid_json'), false, 'sse_invalid_json')
					drain_before_close(mut conn, 65536)
					return
				}
			}
			mut sse_tenant_key := ''
			if h.tenant_quotas.tenants.len > 0 {
				presented := extract_presented_api_key(req)
				if presented.len == 0 {
					write_http_response_pooled_logged(mut conn, mut h.buf_pool, err_resp(.unauthorized, 'Tenant API key required', 'missing_api_key'), false, 'sse_tenant_missing')
					drain_before_close(mut conn, 65536)
					return
				}
				dec := h.tenant_quotas.authenticate_and_acquire_at(presented, '', i64(time.sys_mono_now()))
				if !dec.allowed {
					write_http_response_pooled_logged(mut conn, mut h.buf_pool, err_resp(dec.status, 'Tenant quota or authentication rejected', dec.error_code), false, 'sse_tenant_denied')
					drain_before_close(mut conn, 65536)
					return
				}
				sse_tenant_key = presented
			}
			mut sse_lane := LaneAdmissionReservation{
				released: true
			}
			if h.lane_admission != unsafe { nil }
				&& path in ['/v1/chat/completions', '/v1/completions', '/v1/responses', '/v1/messages',
					'/v1/v1/messages'] {
				if res := h.lane_admission.admit('inference', 1) {
					sse_lane = res
					if sse_lane.outcome == .shed_enforced {
						if sse_tenant_key.len > 0 {
							h.tenant_quotas.release_slot(sse_tenant_key)
						}
						write_http_response_pooled_logged(mut conn, mut h.buf_pool, err_resp(.too_many_requests, 'Inference lane overloaded', 'lane_admission_shed'), false, 'sse_lane_shed')
						drain_before_close(mut conn, 65536)
						return
					}
				}
			}
			mut sse_p3 := p3_compat_state()
			if sup_resp := sse_p3.check_supervisor_inference_gate(path) {
				if h.lane_admission != unsafe { nil } && !sse_lane.released {
					h.lane_admission.release(mut sse_lane)
				}
				if sse_tenant_key.len > 0 {
					h.tenant_quotas.release_slot(sse_tenant_key)
				}
				write_http_response_pooled_logged(mut conn, mut h.buf_pool, sup_resp, false, 'sse_supervisor_gate')
				drain_before_close(mut conn, 65536)
				return
			}
			if prog_hdr := req.header.get_custom('X-ES-Include-Progress') {
				hv := prog_hdr.trim_space().to_lower()
				if hv == '1' || hv == 'true' || hv == 'yes' {
					sse_map['return_progress'] = json2.Any(true)
				}
			}
			h.dispatch_sse_with_req_id(req, path, sse_map, mut conn)
			if h.lane_admission != unsafe { nil } && !sse_lane.released {
				h.lane_admission.release(mut sse_lane)
			}
			if sse_tenant_key.len > 0 {
				h.tenant_quotas.release_slot(sse_tenant_key)
			}
			return
		}

		resp := h.handle_with_peer_admitted(req, peer_ip, true)
		req_conn := header_get_opt(req.header, .connection)
		resp_conn := header_get_opt(resp.header, .connection)
		keep_alive := if req_count >= 100 {
			false
		} else if has_header_token(resp_conn, 'close') {
			false
		} else if has_header_token(req_conn, 'close') {
			false
		} else if has_header_token(req_conn, 'keep-alive') {
			true
		} else {
			req.version == .v1_1
		}
		if !write_http_response_pooled_ex_logged(mut conn, mut h.buf_pool, resp, keep_alive, req.method == .head, 'http_resp') {
			return
		}
		if !keep_alive || h.is_shutdown_requested() {
			return
		}
	}
}
