module infra

import encoding.base64
import io
import json2
import net
import net.http
import strings
import server.security
import server.wire
import sync
import sync.stdatomic
import sys
import time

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
	mut rfd := -1
	mut wfd := -1
	pipe_rc, prfd, pwfd := sys.pipe()
	if pipe_rc == 0 {
		rfd = prfd
		wfd = pwfd
		for fd in [rfd, wfd] {
			flags := sys.fcntl_getfl(fd)
			if flags >= 0 {
				if sys.fcntl_setfl(fd, flags | sys.o_nonblock) < 0 {
					eprintln('[cancel_pipe] warn=fcntl_setfl_failed fd=${fd} errno=${sys.last_errno()}')
				}
			}
			fdflags := sys.fcntl_getfd(fd)
			if fdflags >= 0 {
				if sys.fcntl_setfd(fd, fdflags | sys.fd_cloexec) < 0 {
					eprintln('[cancel_pipe] warn=fcntl_setfd_failed fd=${fd} errno=${sys.last_errno()}')
				}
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
		n := sys.write(wfd, voidptr(&b), u64(1))
		if n < 0 {
			err_no := sys.last_errno()
			if err_no != sys.eagain && err_no != sys.ewouldblock {
				eprintln('[cancel_pipe] warn=write_failed fd=${wfd} errno=${err_no}')
			}
		}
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
		if cp.drain_pipe() < 0 {
			eprintln('[cancel_pipe] warn=drain_failed')
		}
	}
}

pub fn (mut cp CancelPipe) drain_pipe() int {
	rfd := cp.read_fd
	if rfd < 0 {
		return 0
	}
	mut total := 0
	mut buf := [64]u8{}
	for {
		n := sys.read(rfd, voidptr(&buf[0]), u64(64))
		if n < 0 {
			err_no := sys.last_errno()
			if err_no == sys.eintr {
				continue
			}
			if err_no != sys.eagain && err_no != sys.ewouldblock {
				eprintln('[cancel_pipe] warn=read_failed fd=${rfd} errno=${err_no}')
				if total == 0 {
					return -1
				}
			}
			break
		}
		if n == 0 {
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
		if sys.close(rfd) < 0 {
			eprintln('[cancel_pipe] warn=close_read_failed fd=${rfd} errno=${sys.last_errno()}')
		}
	}
	if wfd >= 0 {
		if sys.close(wfd) < 0 {
			eprintln('[cancel_pipe] warn=close_write_failed fd=${wfd} errno=${sys.last_errno()}')
		}
	}
}

// ===== D1-14: RFC 9112 §9.6 drain_before_close =====

const drain_before_close_max_ns = u64(75_000_000)

fn drain_before_close_fd_until(fd int, max_bytes int, infra_st &ServerInfraState) int {
	if fd < 0 {
		return 0
	}
	if infra_st != unsafe { nil } && infra_st.is_shutdown_requested() {
		return 0
	}
	cap_bytes := if max_bytes > 0 { max_bytes } else { 65536 }
	if sys.shutdown_fd(fd, sys.shut_wr) < 0 {
		err_no := sys.last_errno()
		if err_no != sys.enotconn && err_no != sys.ebadf {
			eprintln('[transport] warn=shutdown_wr_failed fd=${fd} errno=${err_no}')
		}
	}
	deadline_ns := time.sys_mono_now() + drain_before_close_max_ns
	mut drained := 0
	mut buf := [4096]u8{}
	for drained < cap_bytes {
		if infra_st != unsafe { nil } && infra_st.is_shutdown_requested() {
			break
		}
		rem_ns := i64(deadline_ns) - i64(time.sys_mono_now())
		if rem_ns <= 0 {
			break
		}
		mut poll_ms := int(rem_ns / 1_000_000)
		if poll_ms <= 0 {
			poll_ms = 1
		} else if poll_ms > 10 {
			poll_ms = 10
		}
		rc, revents := sys.poll_single(fd, sys.pollin, poll_ms)
		if rc <= 0 || (revents & sys.pollin) == 0 {
			break
		}
		mut want := cap_bytes - drained
		if want > 4096 {
			want = 4096
		}
		n := sys.recv(fd, voidptr(&buf[0]), u64(want), sys.msg_dontwait)
		if n <= 0 {
			break
		}
		drained += int(n)
	}
	return drained
}

pub fn drain_before_close_fd(fd int, max_bytes int) int {
	return drain_before_close_fd_until(fd, max_bytes, unsafe { nil })
}

pub fn drain_before_close(mut conn net.TcpConn, max_bytes int) int {
	return drain_before_close_fd(conn.handle, max_bytes)
}

fn drain_before_close_checked(infra_st &ServerInfraState, mut conn net.TcpConn, max_bytes int) int {
	if infra_st != unsafe { nil } && infra_st.is_shutdown_requested() {
		return 0
	}
	return drain_before_close(mut conn, max_bytes)
}

pub fn enable_tcp_nodelay(conn &net.TcpConn) {
	if conn == unsafe { nil } || conn.handle < 0 {
		return
	}
	if sys.setsockopt_int(conn.handle, sys.ipproto_tcp, sys.tcp_nodelay, 1) < 0 {
		eprintln('[transport] warn=tcp_nodelay_failed fd=${conn.handle} errno=${sys.last_errno()}')
	}
}

pub fn is_fd_peer_closed(fd int) bool {
	if fd < 0 {
		return false
	}
	rc, revents := sys.poll_single(fd, sys.pollin | sys.pollerr | sys.pollhup | sys.pollrdhup, 0)
	if rc <= 0 {
		return false
	}
	if (revents & (sys.pollerr | sys.pollhup | sys.pollrdhup | sys.pollnval)) != 0 {
		return true
	}
	if (revents & sys.pollin) != 0 {
		mut b := u8(0)
		n := sys.recv(fd, voidptr(&b), u64(1), sys.msg_peek | sys.msg_dontwait)
		if n == 0 {
			return true
		}
		if n < 0 {
			err_no := sys.last_errno()
			if err_no != sys.eagain && err_no != sys.ewouldblock && err_no != sys.eintr {
				return true
			}
		}
	}
	return false
}

pub fn is_tcp_peer_closed(conn &net.TcpConn) bool {
	return is_fd_peer_closed(conn.handle)
}

pub fn (mut infra_st ServerInfraState) get_thread_conn_fd() int {
	tid := sys.current_thread_id()
	infra_st.conn_fds_mu.@lock()
	fd := infra_st.conn_fds[tid] or { -1 }
	infra_st.conn_fds_mu.unlock()
	return fd
}

// is_shutdown_requested reports whether graceful server shutdown has been initiated.
pub fn (infra_st &ServerInfraState) is_shutdown_requested() bool {
	return stdatomic.load_i64(&infra_st.shutdown_flag) != 0
}

// shutdown_active_conns marks shutdown requested and calls shutdown(SHUT_RDWR) on
// all tracked client sockets so blocked reads and idle keep-alive loops exit promptly.
pub fn (mut infra_st ServerInfraState) shutdown_active_conns() int {
	stdatomic.store_i64(&infra_st.shutdown_flag, 1)
	infra_st.conn_fds_mu.@lock()
	mut fds := []int{cap: infra_st.conn_fds.len}
	for _, fd in infra_st.conn_fds {
		if fd >= 0 {
			fds << fd
		}
	}
	infra_st.conn_fds_mu.unlock()
	mut signaled := 0
	for fd in fds {
		rc := sys.shutdown_fd(fd, sys.shut_rdwr)
		if rc == 0 {
			signaled++
		} else {
			err_no := sys.last_errno()
			if err_no != sys.enotconn && err_no != sys.ebadf {
				eprintln('[engine-synthesis] warning: shutdown(fd=${fd}) failed errno=${err_no}')
			}
		}
	}
	return signaled
}

pub fn (mut infra_st ServerInfraState) run_serialized(work fn ()) {
	if infra_st.owner_run_barrier_fn != unsafe { nil } {
		infra_st.owner_run_barrier_fn(work)
	} else {
		infra_st.mu.@lock()
		defer {
			infra_st.mu.unlock()
		}
		work()
	}
}

fn (infra_st &ServerInfraState) check_loopback_dns_rebinding(req http.Request, path string) bool {
	if infra_st.check_loopback_fn == unsafe { nil } {
		return false
	}
	return infra_st.check_loopback_fn(req, path)
}

fn (infra_st &ServerInfraState) check_scoped_auth(req http.Request, path string) (bool, http.Status, string) {
	if infra_st.check_scoped_auth_fn == unsafe { nil } {
		return false, .service_unavailable, 'auth_unwired'
	}
	return infra_st.check_scoped_auth_fn(req, path)
}

fn (infra_st &ServerInfraState) check_supervisor_inference_gate(path string) ?http.Response {
	if infra_st.check_supervisor_inference_gate_fn == unsafe { nil } {
		return err_resp(.service_unavailable, 'Supervisor inference gate unavailable', 'supervisor_gate_unwired')
	}
	return infra_st.check_supervisor_inference_gate_fn(path)
}

fn (infra_st &ServerInfraState) check_post_auth_guards(req http.Request, path string) ?http.Response {
	if infra_st.check_post_auth_guards_fn == unsafe { nil } {
		return err_resp(.service_unavailable, 'Post-auth guard callback unavailable', 'post_auth_guards_unwired')
	}
	return infra_st.check_post_auth_guards_fn(req, path)
}

fn (mut infra_st ServerInfraState) live_cidr_rules() []security.CidrRule {
	if infra_st.live_cidr_rules_fn != unsafe { nil } {
		return infra_st.live_cidr_rules_fn()
	}
	infra_st.mu.@lock()
	defer {
		infra_st.mu.unlock()
	}
	if infra_st.cidr_rules.len == 0 {
		return []security.CidrRule{}
	}
	return infra_st.cidr_rules.clone()
}

fn (mut infra_st ServerInfraState) serve_prefill_websocket(req http.Request, mut reader io.BufferedReader, mut conn net.TcpConn) {
	if infra_st.serve_prefill_ws_fn == unsafe { nil } {
		write_http_response_pooled_logged(infra_st, mut conn, mut infra_st.buf_pool, sec_err_resp(.service_unavailable,
			'prefill websocket callback is not wired', 'ws_unwired'), false, 'ws_prefill_unwired')
		return
	}
	infra_st.serve_prefill_ws_fn(req, voidptr(&reader), mut conn)
}

fn (mut infra_st ServerInfraState) serve_responses_websocket(req http.Request, mut reader io.BufferedReader, mut conn net.TcpConn) {
	if infra_st.serve_responses_ws_fn == unsafe { nil } {
		write_http_response_pooled_logged(infra_st, mut conn, mut infra_st.buf_pool, sec_err_resp(.service_unavailable,
			'responses websocket callback is not wired', 'ws_unwired'), false, 'ws_responses_unwired')
		return
	}
	infra_st.serve_responses_ws_fn(req, voidptr(&reader), mut conn)
}

fn (mut infra_st ServerInfraState) handle_with_peer_admitted(req http.Request, peer_ip string, already_admitted bool) http.Response {
	if infra_st.handle_request_fn == unsafe { nil } {
		return sec_err_resp(.service_unavailable, 'request handler callback is not wired', 'handler_unwired')
	}
	return infra_st.handle_request_fn(req, peer_ip, already_admitted)
}

@[heap]
pub struct SseEmitState {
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

fn sec_err_resp(status http.Status, msg string, code string) http.Response {
	mut r := err_resp(status, msg, code)
	security.apply_http_security_headers(mut r, '', '')
	return r
}

fn sse_headers_string_for_req_cors(req http.Request, cors_allow string) string {
	raw_path := req.url.all_before('?')
	path := if raw_path.len > 1 { raw_path.trim_right('/') } else { raw_path }
	cors_hdr := if path.len == 0 || wire.is_sensitive_cors_path(path) {
		''
	} else {
		trimmed_allow := cors_allow.trim_space()
		orig := if trimmed_allow.len > 0 {
			wire.resolve_cors_origin_with_allowlist(req, trimmed_allow)
		} else {
			wire.resolve_cors_origin(req)
		}
		if orig.len > 0 && orig != '*' && !orig.contains('\r') && !orig.contains('\n') {
			'Access-Control-Allow-Origin: ${orig}\r\nVary: Origin\r\n'
		} else {
			''
		}
	}
	return "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache, no-transform\r\nX-Accel-Buffering: no\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nContent-Security-Policy: default-src 'none'; frame-ancestors 'none'; base-uri 'none'\r\nConnection: close\r\nTransfer-Encoding: chunked\r\n${cors_hdr}\r\n"
}

fn sse_headers_string_for_req(req http.Request) string {
	return sse_headers_string_for_req_cors(req, '')
}

pub fn sse_headers_string() string {
	return sse_headers_string_for_req(http.Request{})
}

pub fn write_sse_headers(box &RequestIdStateBox, mut conn net.TcpConn) ! {
	enable_tcp_nodelay(&conn)
	req_id, req := get_conn_request_context(box, conn.handle)
	cors_allow := get_box_cors_origin(box)
	hdr := sse_headers_string_for_req_with_id(req, req_id, cors_allow)
	conn.write_string(hdr) or {
		set_conn_sse_outcome(box, conn.handle, 499, 'sse_header_write_failed')
		return err
	}
	set_conn_sse_outcome_if_unset(box, conn.handle, 200, '')
}

pub fn write_sse_chunk(box &RequestIdStateBox, mut conn net.TcpConn, data string) ! {
	if data.len == 0 {
		return
	}
	conn.write_string('${data.len:x}\r\n${data}\r\n') or {
		set_conn_sse_outcome(box, conn.handle, 499, 'sse_write_failed')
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

pub fn write_sse_chunk_sb(box &RequestIdStateBox, mut conn net.TcpConn, mut sb strings.Builder) ! {
	if sb.len == 0 {
		return
	}
	defer {
		sb.go_back_to(0)
	}
	frame := encode_sse_chunk_frame(sb)!
	conn.write(frame) or {
		set_conn_sse_outcome(box, conn.handle, 499, 'sse_write_failed')
		return err
	}
}

pub fn write_sse_end(box &RequestIdStateBox, mut conn net.TcpConn) ! {
	conn.write_string('0\r\n\r\n') or {
		set_conn_sse_outcome(box, conn.handle, 499, 'sse_end_write_failed')
		return err
	}
	set_conn_sse_outcome_if_unset(box, conn.handle, 200, '')
}

pub fn finalize_sse_stream(mut conn net.TcpConn, mut emit SseEmitState) {
	if !emit.headers_sent || emit.ended || !emit.write_ok {
		return
	}
	emit.ended = true
	write_sse_end_logged(mut conn, 'sse_finalize')
}

fn write_http_response_pooled_logged(infra_st &ServerInfraState, mut conn net.TcpConn, mut pool ServerBufferPool, orig http.Response, keep_alive bool, ctx string) {
	write_http_response_pooled(infra_st.req_id_state, mut conn, mut pool, orig, keep_alive) or {
		infra_st.record_conn_write_error(mut conn, ctx)
		eprintln('[server] warning: ${ctx} write_http_response_pooled failed: ${err}')
	}
}

fn write_http_response_pooled_ex_logged(infra_st &ServerInfraState, mut conn net.TcpConn, mut pool ServerBufferPool, orig http.Response, keep_alive bool, omit_body bool, ctx string) bool {
	write_http_response_pooled_ex(infra_st.req_id_state, mut conn, mut pool, orig, keep_alive, omit_body) or {
		infra_st.record_conn_write_error(mut conn, ctx)
		eprintln('[server] warning: ${ctx} write_http_response_pooled_ex failed: ${err}')
		return false
	}
	return true
}

fn render_http_response_into_sb(mut sb strings.Builder, orig &http.Response, http_ver_str string, http_ver http.Version, status_code int, status_msg string, keep_alive bool, omit_body bool, need_cl bool, has_conn bool, force_close_hdr bool) {
	sb.write_string('HTTP/')
	sb.write_string(http_ver_str)
	sb.write_u8(` `)
	sb.write_u_decimal(u64(status_code))
	sb.write_u8(` `)
	sb.write_string(status_msg)
	sb.write_string('\r\n')
	if force_close_hdr {
		mut hdr := orig.header
		hdr.delete(.connection)
		hdr.set(.connection, 'close')
		hdr.render_into_sb(mut sb, version: http_ver)
	} else {
		orig.header.render_into_sb(mut sb, version: http_ver)
	}
	if need_cl {
		sb.write_string('Content-Length: ')
		sb.write_u_decimal(u64(orig.body.len))
		sb.write_string('\r\n')
	}
	if !has_conn {
		if keep_alive {
			sb.write_string('Connection: keep-alive\r\n')
		} else {
			sb.write_string('Connection: close\r\n')
		}
	}
	sb.write_string('\r\n')
	if !omit_body {
		sb.write_string(orig.body)
	}
}

pub fn write_http_response_pooled_ex(box &RequestIdStateBox, mut conn net.TcpConn, mut pool ServerBufferPool, orig http.Response, keep_alive bool, omit_body bool) ! {
	http_ver_str := match orig.http_version {
		'1.0', '1.1', '2.0' { orig.http_version }
		else { '1.1' }
	}
	http_ver := match http_ver_str {
		'1.0' { http.Version.v1_0 }
		'2.0' { http.Version.v2_0 }
		else { http.Version.v1_1 }
	}
	status_code := if orig.status_code >= 100 && orig.status_code <= 599 {
		orig.status_code
	} else if orig.status_code == 0 {
		200
	} else {
		500
	}
	status_msg := if orig.status_code >= 100 && orig.status_code <= 599 {
		if orig.status_msg != '' {
			orig.status_msg
		} else {
			http.status_from_int(status_code).str()
		}
	} else {
		http.status_from_int(status_code).str()
	}
	if status_code >= 400 {
		set_conn_sse_outcome(box, conn.handle, status_code, 'http_error')
	} else {
		set_conn_sse_outcome_if_unset(box, conn.handle, status_code, '')
	}
	// Render headers directly into the pooled buffer via render_into_sb so Header.render
	// never allocates a temporary 2.4 KiB strings.Builder + copy per response.
	need_cl := !orig.header.contains(.content_length)
	conn_vals := orig.header.values(.connection)
	has_conn := conn_vals.len > 0
	force_close_hdr := !keep_alive && has_conn
		&& (!header_values_have_token(orig.header, .connection, 'close')
			|| header_values_have_token(orig.header, .connection, 'keep-alive')
			|| conn_vals.len > 1)
	body_len := if omit_body { 0 } else { orig.body.len }
	if pool != unsafe { nil } && body_len >= 0 && body_len <= pool.max_buf_cap - 320 {
		est_len := 320 + body_len
		mut buf := pool.acquire(est_len)
		unsafe { buf.flags.set(.noslices) }
		mut sb := strings.Builder(buf)
		render_http_response_into_sb(mut sb, &orig, http_ver_str, http_ver, status_code,
			status_msg, keep_alive, omit_body, need_cl, has_conn, force_close_hdr)
		buf = unsafe { sb.reuse_as_plain_u8_array() }
		defer {
			pool.release(mut buf)
		}
		conn.write(buf) or { return err }
		return
	}
	fallback_cap := if body_len > max_int - 320 { max_int } else { 320 + body_len }
	mut sb := strings.new_builder(fallback_cap)
	render_http_response_into_sb(mut sb, &orig, http_ver_str, http_ver, status_code, status_msg,
		keep_alive, omit_body, need_cl, has_conn, force_close_hdr)
	conn.write_string(sb.str())!
}

pub fn write_http_response_pooled(box &RequestIdStateBox, mut conn net.TcpConn, mut pool ServerBufferPool, orig http.Response, keep_alive bool) ! {
	write_http_response_pooled_ex(box, mut conn, mut pool, orig, keep_alive, false)!
}

pub fn write_http_response(box &RequestIdStateBox, mut conn net.TcpConn, orig http.Response, keep_alive bool) ! {
	mut nil_pool := &ServerBufferPool(unsafe { nil })
	write_http_response_pooled(box, mut conn, mut nil_pool, orig, keep_alive)!
}

fn rt_hex_digit_val(b u8) int {
	if b >= `0` && b <= `9` {
		return int(b - `0`)
	}
	if b >= `a` && b <= `f` {
		return 10 + int(b - `a`)
	}
	if b >= `A` && b <= `F` {
		return 10 + int(b - `A`)
	}
	return -1
}

pub fn parse_chunk_size_strict(size_hex string, max_val u64) !u64 {
	if size_hex.len == 0 || size_hex.len > 16 {
		return error('invalid chunk size')
	}
	mut val := u64(0)
	for b in size_hex.bytes() {
		d := rt_hex_digit_val(b)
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

pub fn http_read_deadline_ns_from_sec(read_deadline_sec int) u64 {
	sec := if read_deadline_sec > 0 && read_deadline_sec <= 300 { read_deadline_sec } else { 30 }
	return u64(sec) * u64(1_000_000_000)
}

pub fn http_write_timeout_from_sec(write_timeout_sec int) time.Duration {
	sec := if write_timeout_sec > 0 && write_timeout_sec <= 600 { write_timeout_sec } else { 30 }
	return time.Duration(sec) * time.second
}

// header_values_have_token checks every field line for `key` (RFC 9110 §5.3/§7.6.1).
pub fn header_values_have_token(h http.Header, key http.CommonHeader, target_lower string) bool {
	if target_lower.len == 0 {
		return false
	}
	for val in h.values(key) {
		if wire.has_header_token(val, target_lower) {
			return true
		}
	}
	return false
}

fn collect_connection_hop_by_hop_headers(h http.Header) []string {
	mut out := []string{}
	for val in h.values(.connection) {
		for part in val.split(',') {
			tok := part.trim_space().to_lower()
			if tok.len == 0 || tok == 'close' || tok == 'keep-alive' || tok == 'upgrade'
				|| tok == 'connection' {
				continue
			}
			if tok !in out {
				out << tok
			}
		}
	}
	return out
}

fn is_protected_connection_header(name string) bool {
	return name in ['connection', 'host', 'content-length', 'transfer-encoding', 'authorization',
		'proxy-authorization', 'cookie', 'content-type', 'origin', 'referer', 'x-api-key',
		'x-forwarded-for', 'x-forwarded-host', 'x-forwarded-proto', 'x-real-ip', 'x-request-id',
		'access-control-request-headers', 'access-control-request-method', 'accept', 'last-event-id',
		'idempotency-key', 'mcp-session-id', 'x-es-include-progress']
}

// strip_connection_hop_by_hop_headers removes custom headers nominated across
// every Connection field line (RFC 9110 §7.6.1) while protecting end-to-end,
// auth, routing, framing, and security headers from client stripping.
pub fn strip_connection_hop_by_hop_headers(mut h http.Header) []string {
	names := collect_connection_hop_by_hop_headers(h)
	mut stripped := []string{}
	for name in names {
		if is_protected_connection_header(name) {
			continue
		}
		h.delete_custom(name)
		stripped << name
	}
	return stripped
}

// is_websocket_upgrade validates an RFC-6455 GET WebSocket upgrade on supported paths.
pub fn is_websocket_upgrade(req http.Request, path string) bool {
	if req.method != .get || (path != '/v1/responses' && path != '/v1/ws/prefill') {
		return false
	}
	upgrade_vals := req.header.values(.upgrade)
	if upgrade_vals.len != 1 {
		return false
	}
	mut has_ws_token := false
	for part in upgrade_vals[0].split(',') {
		tok := part.trim_space().to_lower()
		if tok.len == 0 {
			continue
		}
		if tok != 'websocket' {
			return false
		}
		has_ws_token = true
	}
	if !has_ws_token {
		return false
	}
	if !header_values_have_token(req.header, .connection, 'upgrade')
		|| header_values_have_token(req.header, .connection, 'close') {
		return false
	}
	ws_ver := header_get_custom_opt(req.header, 'Sec-WebSocket-Version')
	if ws_ver.trim_space() != '13' {
		return false
	}
	ws_key := header_get_custom_opt(req.header, 'Sec-WebSocket-Key').trim_space()
	if ws_key.len != 24 {
		return false
	}
	decoded_key := base64.decode(ws_key)
	return decoded_key.len == 16 && base64.encode(decoded_key) == ws_key
}

const http_idle_keepalive_timeout_ms = 5000
const http_idle_keepalive_min_ms = 1000
const http_idle_keepalive_max_ms = 15000

fn resolve_idle_keepalive_timeout_ms(infra_st &ServerInfraState) int {
	read_sec := infra_st.transport_cfg.read_deadline_sec
	if read_sec > 0 {
		read_ms := read_sec * 1000
		if read_ms < http_idle_keepalive_timeout_ms {
			return if read_ms < http_idle_keepalive_min_ms {
				http_idle_keepalive_min_ms
			} else {
				read_ms
			}
		}
	}
	if http_idle_keepalive_timeout_ms > http_idle_keepalive_max_ms {
		return http_idle_keepalive_max_ms
	}
	return http_idle_keepalive_timeout_ms
}

fn wait_for_idle_keepalive_data(infra_st &ServerInfraState, fd int, timeout_ms int) bool {
	if fd < 0 {
		return false
	}
	mut remaining := if timeout_ms > 0 { timeout_ms } else { http_idle_keepalive_timeout_ms }
	if remaining < http_idle_keepalive_min_ms {
		remaining = http_idle_keepalive_min_ms
	} else if remaining > http_idle_keepalive_max_ms {
		remaining = http_idle_keepalive_max_ms
	}
	for remaining > 0 {
		if infra_st.is_shutdown_requested() {
			return false
		}
		slice := if remaining < 250 { remaining } else { 250 }
		rc, revents := sys.poll_single(fd, sys.pollin | sys.pollerr | sys.pollhup | sys.pollrdhup,
			slice)
		if rc > 0 {
			if (revents & sys.pollin) != 0 {
				return true
			}
			return false
		}
		if rc < 0 {
			if sys.last_errno() == sys.eintr {
				continue
			}
			return false
		}
		remaining -= slice
	}
	return false
}

fn read_http1_request_checked_ex(mut infra_st ServerInfraState, mut reader io.BufferedReader, mut conn net.TcpConn, peer_ip string, is_idle_keepalive bool) (http.Request, ?http.Response, bool) {
	max_body_size := 64 * 1024 * 1024
	if is_idle_keepalive && reader.buffered() == 0 {
		idle_ms := resolve_idle_keepalive_timeout_ms(infra_st)
		if !wait_for_idle_keepalive_data(infra_st, conn.handle, idle_ms) {
			return http.Request{}, none, false
		}
	}
	read_budget_ns := infra_st.read_deadline_ns()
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
	wire.validate_request_path(path) or {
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
	if !infra_st.check_loopback_dns_rebinding(req, path) {
		return req, wire.strip_cors_if_sensitive(err_resp(.forbidden, 'Forbidden: non-loopback Host/Origin on loopback-bound endpoint', 'dns_rebinding_blocked'),
			path), true
	}
	auth_ok, auth_status, auth_code := infra_st.check_scoped_auth(req, path)
	if !auth_ok {
		auth_msg := if auth_status == .forbidden {
			'Forbidden: insufficient API key scope'
		} else {
			'Unauthorized'
		}
		return req, wire.strip_cors_if_sensitive(err_resp(auth_status, auth_msg, auth_code),
			path), true
	}
	if path != '/health' && infra_st.rate_limiter != unsafe { nil }
		&& !security.rate_limit_allow_client_with_state(mut infra_st.rate_limiter,
			security.request_client_key_trusted(req, peer_ip, infra_st.trusted_proxies),
			infra_st.rate_limit_rps) {
		return req, wire.strip_cors_if_sensitive(err_resp(.too_many_requests, 'Rate limit exceeded', 'rate_limit_exceeded'),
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

pub fn read_http1_request_checked(mut infra_st ServerInfraState, mut reader io.BufferedReader, mut conn net.TcpConn, peer_ip string) (http.Request, ?http.Response, bool) {
	return read_http1_request_checked_ex(mut infra_st, mut reader, mut conn, peer_ip, false)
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

pub fn detect_streaming_sse_request(req http.Request, path string) (bool, map[string]json2.Any) {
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
		} else if eb := m['extra_body'] {
			if eb is map[string]json2.Any {
				if esv := eb['stream'] {
					match esv {
						bool {
							if esv {
								return true, m
							}
						}
						else {}
					}
				}
			}
		}
	}
	return false, map[string]json2.Any{}
}

pub struct TcpConnDeadlineReader {
pub mut:
	conn &net.TcpConn
}

fn (mut r TcpConnDeadlineReader) read(mut buf []u8) !int {
	return r.conn.read(mut buf)
}

pub fn serve_tcp_conn(mut infra_st ServerInfraState, mut conn net.TcpConn) {
	_ = serve_tcp_conn_status(mut infra_st, mut conn)
}

pub fn serve_tcp_conn_status(mut infra_st ServerInfraState, mut conn net.TcpConn) int {
	defer {
		conn.close() or {
			eprintln('[server] warn=conn_close_failed err=${err}')
		}
	}
	enable_tcp_nodelay(&conn)
	tid := sys.current_thread_id()
	infra_st.register_conn_fd(tid, conn.handle)
	defer {
		infra_st.unregister_conn_fd(tid)
	}
	conn.set_read_timeout(time.Duration(i64(infra_st.read_deadline_ns())))
	conn.set_write_timeout(http_write_timeout_from_sec(infra_st.write_timeout_sec()))
	peer_ip := conn.peer_ip() or { 'local' }
	cidr_rules := infra_st.live_cidr_rules()
	if cidr_rules.len > 0 && !security.cidr_allows_ip(cidr_rules, peer_ip) {
		write_http_response_pooled_logged(infra_st, mut conn, mut infra_st.buf_pool, sec_err_resp(.forbidden, 'Forbidden: client IP not allowed', 'ip_not_allowed'), false, 'cidr_reject')
		return 403
	}

	mut conn_reader := TcpConnDeadlineReader{
		conn: conn
	}
	mut reader := io.new_buffered_reader(reader: conn_reader, cap: 8192)
	defer {
		unsafe {
			reader.free()
		}
	}

	mut req_count := 0
	mut last_status := 0
	for {
		if infra_st.is_shutdown_requested() {
			return last_status
		}
		mut req, err_opt, ok := if req_count == 0 {
			read_http1_request_checked(mut infra_st, mut reader, mut conn, peer_ip)
		} else {
			read_http1_request_checked_ex(mut infra_st, mut reader, mut conn, peer_ip, true)
		}
		if !ok {
			return last_status
		}
		if err_r := err_opt {
			mut sec_r := err_r
			security.apply_http_security_headers(mut sec_r, '', '')
			if write_http_response_pooled_ex_logged(infra_st, mut conn, mut infra_st.buf_pool, sec_r, false, req.method == .head, 'parse_err') {
				drain_before_close_checked(infra_st, mut conn, 65536)
			}
			return sec_r.status_code
		}
		req_count++
		raw_path := req.url.all_before('?')
		path := if raw_path.len > 1 { raw_path.trim_right('/') } else { raw_path }

		if is_websocket_upgrade(req, path) {
			if !infra_st.check_loopback_dns_rebinding(req, path) {
				write_http_response_logged(mut conn, sec_err_resp(.forbidden, 'Forbidden: non-loopback Host/Origin on loopback-bound endpoint', 'dns_rebinding_blocked'), false, 'ws_dns_rebinding')
				drain_before_close_checked(infra_st, mut conn, 65536)
				return 403
			}
			ws_auth_ok, ws_auth_status, ws_auth_code := infra_st.check_scoped_auth(req, path)
			if !ws_auth_ok {
				ws_auth_msg := if ws_auth_status == .forbidden {
					'Forbidden: insufficient API key scope'
				} else {
					'Unauthorized'
				}
				write_http_response_logged(mut conn, sec_err_resp(ws_auth_status, ws_auth_msg, ws_auth_code),
					false, 'ws_auth')
				drain_before_close_checked(infra_st, mut conn, 65536)
				return int(ws_auth_status)
			}
			if guard_resp := infra_st.check_post_auth_guards(req, path) {
				mut sec_g := guard_resp
				security.apply_http_security_headers(mut sec_g, path, '')
				write_http_response_logged(mut conn, sec_g, false, 'ws_post_auth_guard')
				drain_before_close_checked(infra_st, mut conn, 65536)
				return sec_g.status_code
			}
			mut ws_tenant_key := ''
			defer {
				if ws_tenant_key.len > 0 {
					infra_st.tenant_quotas.release_slot(ws_tenant_key)
				}
			}
			if infra_st.tenant_quotas.tenants.len > 0 {
				presented := wire.extract_presented_api_key(req)
				if presented.len == 0 {
					write_http_response_logged(mut conn, sec_err_resp(.unauthorized, 'Tenant API key required', 'missing_api_key'), false, 'ws_tenant_missing')
					drain_before_close_checked(infra_st, mut conn, 65536)
					return 401
				}
				dec := infra_st.tenant_quotas.authenticate_and_acquire_at(presented, '', i64(time.sys_mono_now()))
				if !dec.allowed {
					write_http_response_logged(mut conn, sec_err_resp(dec.status, 'Tenant quota or authentication rejected', dec.error_code), false, 'ws_tenant_denied')
					drain_before_close_checked(infra_st, mut conn, 65536)
					return int(dec.status)
				}
				ws_tenant_key = presented
			}
			mut ws_lane := LaneAdmissionReservation{
				released: true
			}
			defer {
				if infra_st.lane_admission != unsafe { nil } && !ws_lane.released {
					infra_st.lane_admission.release(mut ws_lane)
				}
			}
			if infra_st.lane_admission != unsafe { nil } {
				if res := infra_st.lane_admission.admit('inference', 1) {
					ws_lane = res
					if ws_lane.outcome == .shed_enforced {
						write_http_response_logged(mut conn, sec_err_resp(.too_many_requests, 'Inference lane overloaded', 'lane_admission_shed'), false, 'ws_lane_shed')
						drain_before_close_checked(infra_st, mut conn, 65536)
						return 429
					}
				}
			}
			if sup_resp := infra_st.check_supervisor_inference_gate(path) {
				mut sec_sup := sup_resp
				security.apply_http_security_headers(mut sec_sup, path, '')
				write_http_response_logged(mut conn, sec_sup, false, 'ws_supervisor_gate')
				drain_before_close_checked(infra_st, mut conn, 65536)
				return sec_sup.status_code
			}
			if path == '/v1/ws/prefill' {
				infra_st.serve_prefill_websocket(req, mut reader, mut conn)
			} else {
				infra_st.serve_responses_websocket(req, mut reader, mut conn)
			}
			ws_st, _ := get_conn_sse_outcome(infra_st.req_id_state, conn.handle)
			return if ws_st > 0 { ws_st } else { 101 }
		}

		strip_connection_hop_by_hop_headers(mut req.header)
		is_sse, mut sse_map := detect_streaming_sse_request(req, path)
		if is_sse {
			if !infra_st.check_loopback_dns_rebinding(req, path) {
				write_http_response_pooled_logged(infra_st, mut conn, mut infra_st.buf_pool, sec_err_resp(.forbidden, 'Forbidden: non-loopback Host/Origin on loopback-bound endpoint', 'dns_rebinding_blocked'), false, 'sse_dns_rebinding')
				drain_before_close_checked(infra_st, mut conn, 65536)
				return 403
			}
			sse_auth_ok, sse_auth_status, sse_auth_code := infra_st.check_scoped_auth(req, path)
			if !sse_auth_ok {
				sse_auth_msg := if sse_auth_status == .forbidden {
					'Forbidden: insufficient API key scope'
				} else {
					'Unauthorized'
				}
				write_http_response_pooled_logged(infra_st, mut conn, mut infra_st.buf_pool, sec_err_resp(sse_auth_status, sse_auth_msg, sse_auth_code),
					false, 'sse_auth')
				drain_before_close_checked(infra_st, mut conn, 65536)
				return int(sse_auth_status)
			}
			if path == '/v1/image/agent/edit' {
				if _ := sse_map['__es_invalid_json'] {
					write_http_response_pooled_logged(infra_st, mut conn, mut infra_st.buf_pool, sec_err_resp(.bad_request, 'Invalid JSON body', 'invalid_json'), false, 'sse_invalid_json')
					drain_before_close_checked(infra_st, mut conn, 65536)
					return 400
				}
			}
			if guard_resp := infra_st.check_post_auth_guards(req, path) {
				mut sec_g := guard_resp
				security.apply_http_security_headers(mut sec_g, path, '')
				write_http_response_pooled_logged(infra_st, mut conn, mut infra_st.buf_pool, sec_g, false, 'sse_post_auth_guard')
				drain_before_close_checked(infra_st, mut conn, 65536)
				return sec_g.status_code
			}
			mut sse_tenant_key := ''
			if infra_st.tenant_quotas.tenants.len > 0 {
				presented := wire.extract_presented_api_key(req)
				if presented.len == 0 {
					write_http_response_pooled_logged(infra_st, mut conn, mut infra_st.buf_pool, sec_err_resp(.unauthorized, 'Tenant API key required', 'missing_api_key'), false, 'sse_tenant_missing')
					drain_before_close_checked(infra_st, mut conn, 65536)
					return 401
				}
				dec := infra_st.tenant_quotas.authenticate_and_acquire_at(presented, '', i64(time.sys_mono_now()))
				if !dec.allowed {
					write_http_response_pooled_logged(infra_st, mut conn, mut infra_st.buf_pool, sec_err_resp(dec.status, 'Tenant quota or authentication rejected', dec.error_code), false, 'sse_tenant_denied')
					drain_before_close_checked(infra_st, mut conn, 65536)
					return int(dec.status)
				}
				sse_tenant_key = presented
			}
			mut sse_lane := LaneAdmissionReservation{
				released: true
			}
			if infra_st.lane_admission != unsafe { nil }
				&& path in ['/v1/chat/completions', '/v1/completions', '/v1/responses', '/v1/messages',
					'/v1/v1/messages'] {
				if res := infra_st.lane_admission.admit('inference', 1) {
					sse_lane = res
					if sse_lane.outcome == .shed_enforced {
						if sse_tenant_key.len > 0 {
							infra_st.tenant_quotas.release_slot(sse_tenant_key)
						}
						write_http_response_pooled_logged(infra_st, mut conn, mut infra_st.buf_pool, sec_err_resp(.too_many_requests, 'Inference lane overloaded', 'lane_admission_shed'), false, 'sse_lane_shed')
						drain_before_close_checked(infra_st, mut conn, 65536)
						return 429
					}
				}
			}
			if sup_resp := infra_st.check_supervisor_inference_gate(path) {
				if infra_st.lane_admission != unsafe { nil } && !sse_lane.released {
					infra_st.lane_admission.release(mut sse_lane)
				}
				if sse_tenant_key.len > 0 {
					infra_st.tenant_quotas.release_slot(sse_tenant_key)
				}
				mut sec_sup := sup_resp
				security.apply_http_security_headers(mut sec_sup, path, '')
				write_http_response_pooled_logged(infra_st, mut conn, mut infra_st.buf_pool, sec_sup, false, 'sse_supervisor_gate')
				drain_before_close_checked(infra_st, mut conn, 65536)
				return sec_sup.status_code
			}
			if prog_hdr := req.header.get_custom('X-ES-Include-Progress') {
				hv := prog_hdr.trim_space().to_lower()
				if hv == '1' || hv == 'true' || hv == 'yes' {
					sse_map['return_progress'] = json2.Any(true)
				}
			}
			infra_st.dispatch_sse_with_req_id(req, path, sse_map, mut conn)
			if infra_st.lane_admission != unsafe { nil } && !sse_lane.released {
				infra_st.lane_admission.release(mut sse_lane)
			}
			if sse_tenant_key.len > 0 {
				infra_st.tenant_quotas.release_slot(sse_tenant_key)
			}
			if !infra_st.is_shutdown_requested() {
				drain_before_close_checked(infra_st, mut conn, 65536)
			}
			sse_st, _ := get_conn_sse_outcome(infra_st.req_id_state, conn.handle)
			return if sse_st > 0 { sse_st } else { 200 }
		}

		resp := infra_st.handle_with_peer_admitted(req, peer_ip, true)
		last_status = resp.status_code
		shutting_down := infra_st.is_shutdown_requested()
		under_pressure := resp.status_code == 429 || resp.status_code == 503
		keep_alive := if req_count >= 100 || shutting_down || under_pressure {
			false
		} else if header_values_have_token(resp.header, .connection, 'close') {
			false
		} else if header_values_have_token(req.header, .connection, 'close') {
			false
		} else if header_values_have_token(req.header, .connection, 'keep-alive') {
			true
		} else {
			req.version == .v1_1
		}
		if !write_http_response_pooled_ex_logged(infra_st, mut conn, mut infra_st.buf_pool, resp, keep_alive, req.method == .head, 'http_resp') {
			return last_status
		}
		if !keep_alive || shutting_down {
			return last_status
		}
	}
	return last_status
}
