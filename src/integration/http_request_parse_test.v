// Scope: Bounded streaming HTTP header reader and localhost Origin-header CSRF enforcement.
// Targets: read_http_header_line_bounded_with_pool, read_http_header_block_with_leftover_and_pool, validate_localhost_origin_csrf.
// Invariants: Oversized header lines/blocks, invalid UTF-8, timeouts, and cross-origin localhost requests fail closed.
module integration

import config
import io
import json2
import net.http
import strings
import time
import kv.core
import server.http as srv_http
import server.infra
import server.wire

struct SliceReader {
	data []u8
mut:
	pos int
}

fn (mut r SliceReader) read(mut buf []u8) !int {
	if r.pos >= r.data.len {
		return io.Eof{}
	}
	mut n := r.data.len - r.pos
	if n > buf.len {
		n = buf.len
	}
	for i in 0 .. n {
		buf[i] = r.data[r.pos + i]
	}
	r.pos += n
	return n
}

fn hrp_read_line_with_pool(mut pool infra.HttpBytesPool, mut r io.Reader, max_line_bytes int, deadline_ns i64) !string {
	mut br := infra.new_buffered_header_reader(mut pool)
	defer {
		br.release(mut pool)
	}
	return br.read_line(mut r, max_line_bytes, deadline_ns)
}

fn test_read_http_header_block_bounded_valid_and_caps() {
	raw := 'HTTP/1.1 200 OK\r\nHost: localhost\r\nX-Test: ok\r\n\r\nbody'
	mut r := SliceReader{
		data: raw.bytes()
	}
	lines := wire.read_http_header_block_bounded(mut r, 1024, 4096, 16, time.sys_mono_now() +
		i64(5 * time.second)) or { panic(err) }
	assert lines.len == 3
	assert lines[0] == 'HTTP/1.1 200 OK'
	assert lines[1] == 'Host: localhost'
	assert lines[2] == 'X-Test: ok'

	mut pool := &infra.HttpBytesPool{}
	// Per-line cap exceeded -> header_line_too_long
	long_line := 'X-Big: ' + strings.repeat(`A`, 128) + '\r\n\r\n'
	mut r_long := SliceReader{
		data: long_line.bytes()
	}
	if _ := wire.read_http_header_line_bounded(mut r_long, 64, 0) {
		assert false, 'oversized header line must fail'
	} else {
		assert err.msg().starts_with('header_line_too_long:')
	}

	// Total block cap exceeded -> header_block_too_large
	mut r_blk := SliceReader{
		data: 'GET / HTTP/1.1\r\nH1: 1234567890\r\nH2: 1234567890\r\n\r\n'.bytes()
	}
	if _ := wire.read_http_header_block_bounded(mut r_blk, 128, 32, 16, 0) {
		assert false, 'oversized header block must fail'
	} else {
		assert err.msg().starts_with('header_block_too_large:')
	}

	// Header count cap exceeded -> header_count_exceeded
	mut r_cnt := SliceReader{
		data: 'GET / HTTP/1.1\r\nH1: a\r\nH2: b\r\nH3: c\r\n\r\n'.bytes()
	}
	if _ := wire.read_http_header_block_bounded(mut r_cnt, 128, 4096, 2, 0) {
		assert false, 'excess header count must fail'
	} else {
		assert err.msg().starts_with('header_count_exceeded:')
	}

	// Invalid UTF-8 bytes -> header_invalid_utf8
	mut r_utf8 := SliceReader{
		data: [u8(`X`), `:`, ` `, 0xff, 0xfe, `\r`, `\n`]
	}
	if _ := hrp_read_line_with_pool(mut pool, mut r_utf8, 128, 0) {
		assert false, 'invalid UTF-8 header must fail'
	} else {
		assert err.msg().starts_with('header_invalid_utf8:')
	}

	// Finding 3: bare embedded CR or NUL inside header line -> header_invalid_ctl
	mut r_cr := SliceReader{
		data: 'ETag: "v1"\rX-Injected: bad\r\n'.bytes()
	}
	if _ := hrp_read_line_with_pool(mut pool, mut r_cr, 128, 0) {
		assert false, 'embedded bare CR must fail'
	} else {
		assert err.msg().starts_with('header_invalid_ctl:')
	}
	mut r_nul := SliceReader{
		data: [u8(`X`), `:`, ` `, 0x00, `a`, `\r`, `\n`]
	}
	if _ := hrp_read_line_with_pool(mut pool, mut r_nul, 128, 0) {
		assert false, 'embedded NUL must fail'
	} else {
		assert err.msg().starts_with('header_invalid_ctl:')
	}

	// Expired deadline -> header_read_timeout
	mut r_to := SliceReader{
		data: 'GET / HTTP/1.1\r\n\r\n'.bytes()
	}
	if _ := hrp_read_line_with_pool(mut pool, mut r_to, 128, time.sys_mono_now() - 1) {
		assert false, 'expired deadline must fail'
	} else {
		assert err.msg().starts_with('header_read_timeout:')
	}
}

fn test_validate_localhost_origin_csrf() {
	// No Origin header (CLI/SDK) -> allowed
	req_no_origin := http.Request{
		method: .post
		header: http.new_header()
	}
	srv_http.validate_localhost_origin_csrf(req_no_origin, true) or { panic(err) }

	// Loopback Origins -> allowed (including trailing dot and IPv6)
	for good in ['http://localhost:8080', 'https://localhost.', 'http://127.0.0.1:8889',
		'http://[::1]:8889'] {
		mut hdr := http.new_header()
		hdr.set_custom('Origin', good) or {}
		srv_http.validate_localhost_origin_csrf(http.Request{
			method: .post
			header: hdr
		}, true) or { panic('expected allow for ${good}: ${err}') }
	}

	// Cross-origin, null, subdomain spoof, userinfo '@', IPv6 trailing junk, and malformed Origins -> blocked
	for bad in ['null', 'https://evil.example', 'http://127.0.0.1.evil.example',
		'http://localhost:80@evil.com', 'http://[::1]@evil.com', 'http://[::1]evil.com',
		'http://localhost:notaport', 'ftp://localhost', 'not-a-url'] {
		mut hdr := http.new_header()
		hdr.set_custom('Origin', bad) or {}
		if _ := srv_http.validate_localhost_origin_csrf(http.Request{
			method: .post
			header: hdr
		}, true) {
			assert false, 'expected CSRF block for Origin=${bad}'
		} else {
			assert err.msg().starts_with('csrf_origin_blocked:')
		}
	}

	// Cross-site Sec-Fetch-Site on mutating POST -> blocked
	mut sfs_hdr := http.new_header()
	sfs_hdr.set_custom('Sec-Fetch-Site', 'cross-site') or {}
	if _ := srv_http.validate_localhost_origin_csrf(http.Request{
		method: .post
		header: sfs_hdr
	}, true) {
		assert false, 'cross-site POST must be blocked'
	} else {
		assert err.msg().starts_with('csrf_origin_blocked:')
	}

	// Non-loopback binding allows external Origin
	mut ext_hdr := http.new_header()
	ext_hdr.set_custom('Origin', 'https://app.example') or {}
	srv_http.validate_localhost_origin_csrf(http.Request{
		method: .post
		header: ext_hdr
	}, false) or { panic(err) }
}

fn test_parse_decode_mode_opt_and_budget_extras() {
	// Absent / null / empty / valid modes succeed.
	for tc in [
		['{}', 'default'],
		['{"decode_mode":null}', 'default'],
		['{"decode_mode":""}', 'default'],
		['{"decode_mode":"default"}', 'default'],
		['{"decode_mode":"spec"}', 'spec'],
		['{"decode_mode":"nospec"}', 'nospec'],
		['{"decode_mode":"  NoSpec  "}', 'nospec'],
	] {
		m := infra.decode_json_object(tc[0]) or { panic(err) }
		got := srv_http.parse_decode_mode_opt(m) or { panic('unexpected err for ${tc[0]}: ${err}') }
		assert got == tc[1], 'for ${tc[0]} expected ${tc[1]}, got ${got}'
		_ = srv_http.parse_request_budget_extras_with_draft_confidence(m, map[int]f32{}, false, 0, '') or {
			panic('parse_request_budget_extras failed for ${tc[0]}: ${err}')
		}
	}
	// Invalid string or non-string modes fail closed.
	for bad in ['{"decode_mode":"turbo"}', '{"decode_mode":123}', '{"decode_mode":true}'] {
		m := infra.decode_json_object(bad) or { panic(err) }
		if _ := srv_http.parse_decode_mode_opt(m) {
			assert false, 'expected decode_mode rejection for ${bad}'
		}
		if _ := srv_http.parse_request_budget_extras_with_draft_confidence(m, map[int]f32{}, false, 0, '') {
			assert false, 'expected budget extras rejection for ${bad}'
		}
	}
}

fn test_telemetry_latency_ms_status_lockfree_and_vram_reserve() {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name:       'test-model'
		max_seq_len:       4096
		chunk_size:        1024
		shared_chunk_size: 512
		page_size:         256
	})
	mut pt := core.new_page_table(8, 256, false, false)
	mut h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{})
	defer {
		h.close_resources()
	}
	// 1. /v1/telemetry emits latency_ms on recent_requests.
	h.record_recent_request(128, 50, 25.0, 100.0, 'stop')
	tel_resp := h.handle_telemetry(http.Request{ method: .get, url: '/v1/telemetry' })
	assert tel_resp.status_code == 200
	tel_m := infra.decode_json_object(tel_resp.body) or { panic(err) }
	recent_arr := (tel_m['recent_requests'] or { panic('missing recent_requests') }).as_array()
	assert recent_arr.len == 1
	rec0 := recent_arr[0].as_map()
	lat_ms := (rec0['latency_ms'] or { panic('missing latency_ms') }).f64()
	// 25.0ms ttft + 50 / 100.0 * 1000.0 = 525.0ms
	assert lat_ms > 524.9 && lat_ms < 525.1, 'expected ~525.0ms latency_ms, got ${lat_ms}'

	// 2. /v1/status reads lock-free TelemetrySnapshot directly.
	h.infra_st.tel_bus.publish(&infra.TelemetrySnapshot{
		seq:         7
		total_pages: 64
		used_pages:  12
		disk_bytes:  4096
	})
	st_resp := h.handle_props_status(http.Request{ method: .get, url: '/v1/status' })
	assert st_resp.status_code == 200
	st_m := infra.decode_json_object(st_resp.body) or { panic(err) }
	assert (st_m['kv_pages_total'] or { json2.Any(0) }).int() == 64
	assert (st_m['kv_pages_used'] or { json2.Any(0) }).int() == 12
	assert (st_m['kv_pages_free'] or { json2.Any(0) }).int() == 52
	assert (st_m['disk_tier_bytes'] or { json2.Any(0) }).i64() == 4096

	// 3. POST /v1/vram accepts and applies vram_reserve_gib with applied summary, rejects invalid.
	epoch_before := h.cfg_store.snapshot().epoch
	vram_ok := h.admin_st.handle_p3_vram(http.Request{
		method: .post
		url:    '/v1/vram'
		data:   '{"vram_reserve_gib":3.5,"non_draining":true}'
	})
	assert vram_ok.status_code == 200
	vm := infra.decode_json_object(vram_ok.body) or { panic(err) }
	assert (vm['vram_reserve_gib'] or { json2.Any(0.0) }).f64() == 3.5
	assert (vm['epoch'] or { json2.Any(0) }).int() == epoch_before + 1
	applied := (vm['applied'] or { panic('missing applied') }).as_map()
	assert (applied['vram_reserve_gib'] or { json2.Any(false) }).bool() == true
	assert h.cfg_store.snapshot().vram_reserve_gib == 3.5

	for bad_body in ['{"vram_reserve_gib":-1.0}', '{"vram_reserve_gib":"nope"}'] {
		vram_bad := h.admin_st.handle_p3_vram(http.Request{
			method: .post
			url:    '/v1/vram'
			data:   bad_body
		})
		assert vram_bad.status_code == 400
		assert h.cfg_store.snapshot().vram_reserve_gib == 3.5
	}
}

fn test_parse_video_fps_opt_bounds() {
	m_zero := infra.decode_json_object('{"fps":0.0}') or { panic(err) }
	assert infra.parse_video_fps_opt(m_zero, f32(2.0)) == f32(2.0)
	m_neg := infra.decode_json_object('{"fps":-3.0}') or { panic(err) }
	assert infra.parse_video_fps_opt(m_neg, f32(2.0)) == f32(2.0)
	m_hi := infra.decode_json_object('{"fps":61.0}') or { panic(err) }
	assert infra.parse_video_fps_opt(m_hi, f32(2.0)) == f32(2.0)
	m_ok := infra.decode_json_object('{"fps":12.5}') or { panic(err) }
	assert infra.parse_video_fps_opt(m_ok, f32(2.0)) == f32(12.5)

	// parse_tools skips tools with empty/whitespace-only names.
	tm := infra.decode_json_object('{"tools":[{"type":"function","function":{"name":"   ","description":"blank"}},{"type":"function","function":{"name":"get_weather","description":"ok"}}]}') or {
		panic(err)
	}
	tools := infra.parse_tools(tm)
	assert tools.len == 1
	assert tools[0].function.name == 'get_weather'
}

fn test_http_bytes_pool_multibuffer_dynbuf_and_leftover() {
	// 4-tier pool free-list caps stay strictly bounded.
	mut pool := infra.HttpBytesPool{}
	for tier_idx, cap_sz in infra.http_pool_tier_sizes {
		max_free := infra.http_pool_tier_max_free[tier_idx]
		mut held := [][]u8{}
		for _ in 0 .. max_free + 10 {
			held << pool.acquire(cap_sz)
		}
		for i := 0; i < held.len; i++ {
			pool.release(mut held[i])
		}
		assert pool.tiers[tier_idx].len == max_free
	}

	// MultiBuffer tracks aggregate bytes and releases cleanly back to pool.
	mut mb := infra.MultiBuffer{}
	mut c1 := pool.acquire(2048)
	c1 << 'hello '.bytes()
	mut c2 := pool.acquire(2048)
	c2 << 'world'.bytes()
	mb.push_chunk(c1)
	mb.push_chunk(c2)
	assert mb.total_len == 11
	mb.release_all(mut pool)
	assert mb.total_len == 0
	assert mb.chunks.len == 0

	// BoundedDynBuf enforces hard dynbuf_toobig rejection.
	mut db := infra.BoundedDynBuf{
		data:      []u8{cap: 16}
		max_bytes: 8
	}
	db.append_bytes('12345'.bytes()) or { panic(err) }
	if _ := db.append_bytes('6789'.bytes()) {
		assert false, 'BoundedDynBuf must reject append exceeding max_bytes'
	} else {
		assert err.msg().contains('dynbuf_toobig')
	}

	// Buffered header reader preserves body bytes read in the same chunk.
	raw := 'HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nHELLO'
	mut r := SliceReader{
		data: raw.bytes()
	}
	mut hdr_pool := &infra.HttpBytesPool{}
	lines, leftover := infra.read_http_header_block_with_leftover_and_pool(mut hdr_pool, mut r, 1024, 4096, 16, 0) or {
		panic(err)
	}
	assert lines.len == 2
	assert lines[0] == 'HTTP/1.1 200 OK'
	assert lines[1] == 'Content-Length: 5'
	assert leftover.bytestr() == 'HELLO'

	// writev_all_fd rejects negative descriptor fail-closed.
	if _ := infra.writev_all_fd(-1, ['abc'.bytes()]) {
		assert false, 'writev_all_fd must reject negative fd'
	} else {
		assert err.msg().contains('writev_invalid_fd')
	}
}
