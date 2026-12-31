// Scope: Unit and live-host/loopback tests for L1 sys hardware_resource_guard, http_pinned, posix_fs, and profiler.
// Targets: parse_proc_meminfo, read_cgroup_mem_for_root, guard_host_ram_alloc, reserve/release,
//          clamp_host_ram_budget_bytes, probe_hardware_resources_with_gpu, trigger_host_gc_and_malloc_trim,
//          trigger_host_gc_and_malloc_trim_bounded, trigger_host_gc_unmap, validate_outbound_url,
//          validate_outbound_redirect, is_private_or_reserved_ip, http_post_json_pinned_capped, ProfilerConfig.
// Invariants: Corrupt meminfo fails closed, GPU device stats merge cleanly, and SSRF/size/encoding caps reject unsafe targets.
module sys

import io
import net
import os
import time

fn C.GC_get_free_space_divisor() uint
fn C.GC_get_force_unmap_on_gcollect() int

struct SysSliceReader {
	data []u8
mut:
	pos int
}

fn (mut r SysSliceReader) read(mut buf []u8) !int {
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

fn test_hardware_resource_guard_parsing_cgroup_and_reservations() {
	valid := 'MemTotal:       65536000 kB\nMemFree:        12000000 kB\nMemAvailable:   32768000 kB\nSwapTotal:       8192000 kB\nSwapFree:        4096000 kB\n'
	m := parse_proc_meminfo(valid)
	assert m.ok
	assert m.total_bytes == u64(65536000) * 1024
	assert m.available_bytes == u64(32768000) * 1024
	assert !parse_proc_meminfo('MemTotal: 65536000 kB\n').ok
	assert !parse_proc_meminfo('MemTotal: 65536000 kB\nMemAvailable: 0 kB\n').ok
	assert !parse_proc_meminfo('MemTotal: bad\nMemAvailable: bad\n').ok

	assert parse_cgroup_v2_path('0::/user.slice/app.service\n') == 'user.slice/app.service'
	assert parse_cgroup_v2_path('0::/../../etc/passwd\n') == ''
	assert parse_cgroup_v1_memory_path('6:cpu,memory:/kubepods/pod1\n') == 'kubepods/pod1'

	tmp_root := os.join_path(os.temp_dir(), 'esv_sys_cg_${os.getpid()}')
	os.rmdir_all(tmp_root) or {}
	leaf_dir := os.join_path(tmp_root, 'user.slice', 'app.service')
	os.mkdir_all(leaf_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_root) or {}
	}
	parent_dir := os.join_path(tmp_root, 'user.slice')
	os.write_file(os.join_path(parent_dir, 'memory.max'), '17179869184\n') or { panic(err) }
	os.write_file(os.join_path(parent_dir, 'memory.current'), '4294967296\n') or { panic(err) }
	os.write_file(os.join_path(leaf_dir, 'memory.max'), 'max\n') or { panic(err) }
	cg := read_cgroup_mem_for_root('0::/user.slice/app.service\n', tmp_root)
	assert cg.active
	assert cg.limit_bytes == u64(16) * 1024 * 1024 * 1024
	assert cg.available_bytes == u64(12) * 1024 * 1024 * 1024

	assert classify_hardware_bottleneck(&HardwareResourceSnapshot{
		meminfo_ok:              true
		host_ram_total_bytes:    100
		allocatable_bytes:       50
		host_ram_headroom_ratio: 0.5
	}) == .none
	assert classify_hardware_bottleneck(&HardwareResourceSnapshot{
		meminfo_ok: false
	}) == .host_ram

	configure_host_ram_guard(2048, 0)
	defer {
		configure_host_ram_guard(2048, 0)
	}
	hw := probe_hardware_resources_with_gpu('/', [
		GpuDeviceMemInfo{
			device_id:   0
			free_bytes:  u64(6) * 1024 * 1024 * 1024
			total_bytes: u64(8) * 1024 * 1024 * 1024
		},
	])
	assert hw.meminfo_ok
	assert hw.host_ram_total_bytes > 0
	assert hw.process_rss_bytes > 0
	assert hw.disk_total_bytes > 0
	assert hw.gpu_devices.len == 1
	assert hw.gpu_vram_free_bytes == u64(6) * 1024 * 1024 * 1024
	assert hw.gpu_vram_total_bytes == u64(8) * 1024 * 1024 * 1024
	assert hw.gpu_device_live_bytes == u64(2) * 1024 * 1024 * 1024

	guard_host_ram_alloc(4096, 'sys_test.small') or { panic(err) }
	denials0, _, _ := host_ram_guard_stats()
	if _ := guard_host_ram_alloc(u64(1) << 50, 'sys_test.impossible') {
		assert false, '1 PiB allocation must be denied'
	}
	denials1, _, _ := host_ram_guard_stats()
	assert denials1 == denials0 + 1
	sixty_pct := (hw.allocatable_bytes * 6) / 10
	assert sixty_pct > 0
	r1 := reserve_host_ram(sixty_pct, 'sys_test.a') or { panic(err) }
	if _ := reserve_host_ram(sixty_pct, 'sys_test.b') {
		release_host_ram_reservation(r1)
		assert false, 'overlapping 60% reservation must be denied'
	}
	denials2, _, _ := host_ram_guard_stats()
	assert denials2 == denials1 + 1
	release_host_ram_reservation(r1)
	_, inflight, _ := host_ram_guard_stats()
	assert inflight == 0
	// Verify cgroup v2 memory.high < memory.max, memory.high="max", nested slice memory.high,
	// memory.swap.max not added to available_bytes, cgroup v1 parent walk + soft_limit_in_bytes,
	// read_host_gc_usage, and probe_hardware_resources_cached.
	os.write_file(os.join_path(parent_dir, 'memory.high'), '10737418240\n') or { panic(err) } // 10 GiB
	os.write_file(os.join_path(parent_dir, 'memory.swap.max'), '2147483648\n') or { panic(err) } // 2 GiB
	os.write_file(os.join_path(leaf_dir, 'memory.high'), 'max\n') or { panic(err) }
	cg_hi := read_cgroup_mem_for_root('0::/user.slice/app.service\n', tmp_root)
	assert cg_hi.active
	assert cg_hi.high_bytes == u64(10) * 1024 * 1024 * 1024
	assert cg_hi.max_bytes == u64(16) * 1024 * 1024 * 1024
	assert cg_hi.limit_bytes == u64(10) * 1024 * 1024 * 1024
	assert cg_hi.swap_limit_bytes == u64(2) * 1024 * 1024 * 1024
	assert cg_hi.available_bytes == u64(6) * 1024 * 1024 * 1024 // swap NOT added

	// Leaf memory.high tighter than parent memory.max.
	os.write_file(os.join_path(parent_dir, 'memory.high'), 'max\n') or { panic(err) }
	os.write_file(os.join_path(leaf_dir, 'memory.high'), '8589934592\n') or { panic(err) } // 8 GiB
	os.write_file(os.join_path(leaf_dir, 'memory.current'), '1073741824\n') or { panic(err) } // 1 GiB
	cg_nested_hi := read_cgroup_mem_for_root('0::/user.slice/app.service\n', tmp_root)
	assert cg_nested_hi.active
	assert cg_nested_hi.high_bytes == u64(8) * 1024 * 1024 * 1024
	assert cg_nested_hi.max_bytes == u64(16) * 1024 * 1024 * 1024
	assert cg_nested_hi.limit_bytes == u64(8) * 1024 * 1024 * 1024
	assert cg_nested_hi.available_bytes == u64(7) * 1024 * 1024 * 1024

	// Cgroup v2 memory.high="max" falls back cleanly to memory.max.
	os.write_file(os.join_path(leaf_dir, 'memory.high'), 'max\n') or { panic(err) }
	cg_max_only := read_cgroup_mem_for_root('0::/user.slice/app.service\n', tmp_root)
	assert cg_max_only.active
	assert cg_max_only.high_bytes == 0
	assert cg_max_only.max_bytes == u64(16) * 1024 * 1024 * 1024
	assert cg_max_only.level_high_bytes == 0
	assert cg_max_only.level_max_bytes == u64(16) * 1024 * 1024 * 1024
	assert cg_max_only.limit_bytes == u64(16) * 1024 * 1024 * 1024
	assert cg_max_only.available_bytes == u64(12) * 1024 * 1024 * 1024

	// Nested mismatch regression: parent (max=16G, cur=12G, high=max) wins over leaf
	// (high=10G, cur=1G, max=max). Level fields must match winning parent so ratio is
	// 12/16 = 0.75, NOT 12/10 = 1.20.
	os.write_file(os.join_path(parent_dir, 'memory.high'), 'max\n') or { panic(err) }
	os.write_file(os.join_path(parent_dir, 'memory.max'), '17179869184\n') or { panic(err) } // 16 GiB
	os.write_file(os.join_path(parent_dir, 'memory.current'), '12884901888\n') or { panic(err) } // 12 GiB
	os.write_file(os.join_path(leaf_dir, 'memory.high'), '10737418240\n') or { panic(err) } // 10 GiB
	os.write_file(os.join_path(leaf_dir, 'memory.max'), 'max\n') or { panic(err) }
	os.write_file(os.join_path(leaf_dir, 'memory.current'), '1073741824\n') or { panic(err) } // 1 GiB
	cg_win_parent := read_cgroup_mem_for_root('0::/user.slice/app.service\n', tmp_root)
	assert cg_win_parent.active
	assert cg_win_parent.current_bytes == u64(12) * 1024 * 1024 * 1024
	assert cg_win_parent.high_bytes == u64(10) * 1024 * 1024 * 1024
	assert cg_win_parent.max_bytes == u64(16) * 1024 * 1024 * 1024
	assert cg_win_parent.level_high_bytes == 0
	assert cg_win_parent.level_max_bytes == u64(16) * 1024 * 1024 * 1024
	assert cg_win_parent.limit_bytes == u64(16) * 1024 * 1024 * 1024
	win_lim := min_nonzero_u64(cg_win_parent.level_high_bytes, cg_win_parent.level_max_bytes)
	win_ratio := f64(cg_win_parent.current_bytes) / f64(win_lim)
	assert win_ratio > 0.74 && win_ratio < 0.76

	// Cgroup v1 nested parent soft_limit_in_bytes walk.
	v1_parent := os.join_path(tmp_root, 'memory', 'kubepods')
	v1_leaf := os.join_path(v1_parent, 'pod1')
	os.mkdir_all(v1_leaf) or { panic(err) }
	os.write_file(os.join_path(v1_parent, 'memory.soft_limit_in_bytes'), '6442450944\n') or { panic(err) } // 6 GiB
	os.write_file(os.join_path(v1_parent, 'memory.limit_in_bytes'), '17179869184\n') or { panic(err) } // 16 GiB
	os.write_file(os.join_path(v1_parent, 'memory.usage_in_bytes'), '2147483648\n') or { panic(err) } // 2 GiB
	os.write_file(os.join_path(v1_leaf, 'memory.limit_in_bytes'), '9223372036854771712\n') or { panic(err) }
	cg_v1 := read_cgroup_mem_for_root('6:cpu,memory:/kubepods/pod1\n', tmp_root)
	assert cg_v1.active
	assert cg_v1.high_bytes == u64(6) * 1024 * 1024 * 1024
	assert cg_v1.max_bytes == u64(16) * 1024 * 1024 * 1024
	assert cg_v1.limit_bytes == u64(6) * 1024 * 1024 * 1024
	assert cg_v1.available_bytes == u64(4) * 1024 * 1024 * 1024

	assert min_nonzero_u64(0, 42) == 42
	assert min_nonzero_u64(42, 0) == 42
	assert min_nonzero_u64(10, 20) == 10
	assert min_nonzero_u64(0, 0) == 0

	gc_usage := read_host_gc_usage()
	$if gcboehm ? {
		assert gc_usage.heap_bytes > 0
		assert gc_usage.total_bytes >= gc_usage.heap_bytes || gc_usage.total_bytes > 0
	} $else {
		assert gc_usage.heap_bytes == 0
	}

	c1 := probe_hardware_resources_cached('/', 60_000)
	c2 := probe_hardware_resources_cached('/', 60_000)
	assert c1.meminfo_ok && c2.meminfo_ok
	assert c1.host_ram_total_bytes == c2.host_ram_total_bytes
	assert c1.process_rss_bytes == c2.process_rss_bytes
	c0 := probe_hardware_resources_cached('/', 0)
	assert c0.meminfo_ok && c0.host_ram_total_bytes == c1.host_ram_total_bytes

	clamped := clamp_host_ram_budget_bytes(u64(1) << 50, 'sys_test.clamp') or { panic(err) }
	assert clamped > 0 && clamped <= hw.effective_available_bytes
}

fn test_http_pinned_url_guards_and_loopback_caps() {
	assert !has_control_or_unsafe_url_bytes_swar('https://example.com/v1/chat')
	assert has_control_or_unsafe_url_bytes_swar('https://example.com/\r\nbad')
	red := redact_url_for_log('https://user:pass@example.com/secret?token=123#frag')
	assert red.starts_with('https://example.com#')
	assert !red.contains('pass') && !red.contains('secret') && !red.contains('token')

	assert is_private_or_reserved_ip('10.0.0.1')
	assert is_private_or_reserved_ip('169.254.169.254')
	assert is_private_or_reserved_ip('127.0.0.1')
	assert is_private_or_reserved_ip('::1')
	assert !is_private_or_reserved_ip('93.184.216.34')

	validate_outbound_url('https://example.com/v1/chat') or { panic(err) }
	validate_outbound_redirect('https://example.com/a', 'https://cdn.example.com/b') or {
		panic(err)
	}
	if _ := validate_outbound_redirect('https://example.com/a', 'http://example.com/b') {
		assert false, 'HTTPS -> HTTP downgrade must be blocked'
	}
	for bad_u in [
		'http://user:pass@127.0.0.1:8080/v1',
		'http://[fe80::1%eth0]/v1',
		'http://127.0.0.1:6379/v1',
		'http://169.254.169.254/latest/meta-data/',
		'http://10.0.0.1:8080/v1',
		'http://127.0.0.1:8080/v1',
	] {
		if _ := http_post_json_pinned_capped(bad_u, '{}', OutboundPinnedPostOptions{
			timeout:        2 * time.second
			max_resp_bytes: 1024
			allow_loopback: false
		}) {
			assert false, 'must reject outbound POST target: ${bad_u}'
		}
	}

	mut listener := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	port := (listener.addr() or { panic(err) }).port() or { panic(err) }
	srv := spawn fn (mut l net.TcpListener) {
		for {
			mut conn := l.accept() or { break }
			mut buf := []u8{len: 4096}
			n := conn.read(mut buf) or { 0 }
			req := if n > 0 { buf[..n].bytestr() } else { '' }
			resp := if req.starts_with('POST /big ') {
				body := 'A'.repeat(256)
				'HTTP/1.1 200 OK\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
			} else if req.starts_with('POST /gzip ') {
				'HTTP/1.1 200 OK\r\nContent-Encoding: gzip\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok'
			} else if req.starts_with('POST /te ') {
				'HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip\r\nConnection: close\r\n\r\nok'
			} else {
				'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\nConnection: close\r\n\r\n{"ok":true}'
			}
			conn.write_string(resp) or {}
			conn.close() or {}
		}
	}(mut listener)
	defer {
		listener.close() or {}
		srv.wait()
	}

	ok := http_post_json_pinned_capped('http://127.0.0.1:${port}/ok', '{"x":1}', OutboundPinnedPostOptions{
		timeout:        2 * time.second
		max_resp_bytes: 64
		allow_loopback: true
	}) or { panic(err) }
	assert ok.status_code == 200
	assert ok.body == '{"ok":true}'

	if _ := http_post_json_pinned_capped('http://127.0.0.1:${port}/big', '{}', OutboundPinnedPostOptions{
		timeout:        2 * time.second
		max_resp_bytes: 64
		allow_loopback: true
	}) {
		assert false, 'oversized response must be rejected'
	}
	if _ := http_post_json_pinned_capped('http://127.0.0.1:${port}/gzip', '{}', OutboundPinnedPostOptions{
		timeout:        2 * time.second
		max_resp_bytes: 64
		allow_loopback: true
	}) {
		assert false, 'unexpected Content-Encoding must be rejected'
	}
	if _ := http_post_json_pinned_capped('http://127.0.0.1:${port}/te', '{}', OutboundPinnedPostOptions{
		timeout:        2 * time.second
		max_resp_bytes: 64
		allow_loopback: true
	}) {
		assert false, 'unexpected Transfer-Encoding must be rejected'
	}
}

fn test_http_pinned_parsing_redirect_and_chunked_helpers() {
	// Strict port parsing.
	assert (parse_strict_port('80') or { panic(err) }) == 80
	assert (parse_strict_port('443') or { panic(err) }) == 443
	assert (parse_strict_port('65535') or { panic(err) }) == 65535
	for bad_p in ['', '0', '65536', '80a', '123456'] {
		if _ := parse_strict_port(bad_p) {
			assert false, 'invalid port must be rejected: ${bad_p}'
		}
	}

	// Obfuscated IP literal detection.
	assert is_obfuscated_ip_literal('0x7f000001')
	assert is_obfuscated_ip_literal('2130706433')
	assert is_obfuscated_ip_literal('0177.0.0.1')
	assert is_obfuscated_ip_literal('0x7f.0.0.1')
	assert is_obfuscated_ip_literal('0177.0.0.1.')
	assert !is_obfuscated_ip_literal('93.184.216.34')
	assert !is_obfuscated_ip_literal('example.com')
	assert !is_obfuscated_ip_literal('::1')

	// Unconditionally denied outbound IPs (metadata, unspecified, multicast, link-local, zoneid).
	meta_ip := ['100', '100', '100', '200'].join('.')
	for denied in ['0.0.0.0', '169.254.169.254', meta_ip, '224.0.0.1', '::', '::ffff:169.254.169.254',
		'fe80::1', 'fec0::1', 'ff02::1', 'fd00:ec2::254', '', 'fe80::1%eth0'] {
		assert is_unconditionally_denied_outbound_ip(denied), 'must deny: ${denied}'
	}
	assert !is_unconditionally_denied_outbound_ip('93.184.216.34')
	assert !is_unconditionally_denied_outbound_ip('127.0.0.1')

	// RFC 3986 redirect URL resolution.
	assert resolve_redirect_url('https://example.com/a/b/c.png', 'd.png') == 'https://example.com/a/b/d.png'
	assert resolve_redirect_url('https://example.com/a/b/c.png', '../x.png') == 'https://example.com/a/x.png'
	assert resolve_redirect_url('https://example.com/a/b/c.png', './e.png?v=2') == 'https://example.com/a/b/e.png?v=2'
	assert resolve_redirect_url('https://example.com/a/b/c.png', '/root/../img.png') == 'https://example.com/img.png'
	assert resolve_redirect_url('https://example.com/a/b/c.png', '//cdn.example.com/z.png') == 'https://cdn.example.com/z.png'
	assert resolve_redirect_url('https://example.com/a/b/c.png', '?next=1') == 'https://example.com/a/b/c.png?next=1'
	assert resolve_redirect_url('https://example.com/a/b/c.png', 'ftp://evil.example/a') == 'ftp://evil.example/a'
	assert resolve_redirect_url('https://example.com/a/b/c.png', 'javascript:alert(1)') == 'javascript:alert(1)'

	// Strict HTTP status line parsing.
	assert (parse_strict_http_status_line('HTTP/1.1 200 OK') or { panic(err) }) == 200
	assert (parse_strict_http_status_line('HTTP/2 404') or { panic(err) }) == 404
	for bad_sl in ['FTP/1.1 200 OK', 'HTTP/1.1', 'HTTP/1.1 20', 'HTTP/1.1 2000 OK', 'HTTP/1.1 2a0 OK',
		'HTTP/1.1 099 Low', 'HTTP/1.1 600 High'] {
		if _ := parse_strict_http_status_line(bad_sl) {
			assert false, 'invalid status line must be rejected: ${bad_sl}'
		}
	}

	// Strict Content-Length parsing.
	assert (parse_strict_content_length('0') or { panic(err) }) == 0
	assert (parse_strict_content_length('  1024  ') or { panic(err) }) == 1024
	for bad_cl in ['', '-1', '12a', '1234567890123456789', '9999999999999999'] {
		if _ := parse_strict_content_length(bad_cl) {
			assert false, 'invalid Content-Length must be rejected: ${bad_cl}'
		}
	}

	// Chunked body decoding (valid multi-chunk + extension + trailer, plus rejection paths).
	deadline := time.sys_mono_now() + i64(5 * time.second)
	mut r_ok := SysSliceReader{
		data: '5;ext=1\r\nhello\r\n6\r\n world\r\n0\r\nX-Tr: ok\r\n\r\n'.bytes()
	}
	decoded := decode_chunked_body_capped(mut r_ok, []u8{}, 64, deadline) or { panic(err) }
	assert decoded.bytestr() == 'hello world'
	mut r_init := SysSliceReader{
		data: 'ld\r\n0\r\n\r\n'.bytes()
	}
	decoded_init := decode_chunked_body_capped(mut r_init, '5\r\nwor'.bytes(), 64, deadline) or {
		panic(err)
	}
	assert decoded_init.bytestr() == 'world'
	for bad_chunk in [
		'10\r\n0123456789abcdef\r\n0\r\n\r\n',
		'zz\r\nhi\r\n0\r\n\r\n',
		'2\r\nhiXX0\r\n\r\n',
		'2\nhi\r\n0\r\n\r\n',
	] {
		mut r_bad := SysSliceReader{
			data: bad_chunk.bytes()
		}
		if _ := decode_chunked_body_capped(mut r_bad, []u8{}, 8, deadline) {
			assert false, 'invalid chunked body must be rejected: ${bad_chunk}'
		}
	}
}

fn test_sys_posix_io_ipc_shm_atomic_and_config_helpers() {
	tmp_dir := os.join_path(os.temp_dir(), 'esv_sys_cov_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	// File I/O: write_atomic_exclusive, read_all_regular_safe, pread_o_direct_aligned.
	io_path := os.join_path(tmp_dir, 'aligned.bin')
	mut payload := []u8{len: 4096}
	for i := 0; i < payload.len; i++ {
		payload[i] = u8((i * 37 + 13) & 0xff)
	}
	write_atomic_exclusive(io_path, payload, 'sys_test.write') or { panic(err) }
	read_back := read_all_regular_safe(io_path, 'sys_test.read') or { panic(err) }
	assert read_back == payload
	direct_back := pread_o_direct_aligned(io_path, 0, 4096, 4096, 'sys_test.odirect') or {
		panic(err)
	}
	assert direct_back == payload
	_ = is_fuse_fs(tmp_dir)

	// CRC32C (RFC 3720 test vector) and acquire/release atomics.
	check_bytes := '123456789'.bytes()
	hw_crc := crc32c_hw(check_bytes.data, u64(check_bytes.len))
	$if sse42_crc32c ?|| arm64_crc32c ? {
		assert hw_crc == u32(0xe3069283)
	} $else {
		assert hw_crc == u32(0) || hw_crc == u32(0xe3069283)
	}
	mut cell := u32(0)
	atomic_store_release_u32(&cell, u32(0x12345678))
	assert atomic_load_acquire_u32(&cell) == u32(0x12345678)

	// IP formatting helpers.
	assert (inet_ntop_v4([u8(127), 0, 0, 1]) or { panic('v4') }) == '127.0.0.1'
	assert (inet_ntop_v6([u8(0), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]) or {
		panic('v6')
	}) == '::1'

	// Syscall wrapper (invalid syscall number returns negative errno safely).
	assert uring_syscall(-1, 0, 0, 0, 0, 0, 0) < 0

	// pipe + writev (small stack path and >64 heap path).
	p_rc, rfd, wfd := pipe()
	assert p_rc == 0 && rfd >= 0 && wfd >= 0
	defer {
		_ = close(rfd)
		_ = close(wfd)
	}
	a := 'hello '
	b := 'world'
	assert writev(wfd, [
		SysIoVec{ base: a.str, len: u64(a.len) },
		SysIoVec{ base: b.str, len: u64(b.len) },
	]) == i64(a.len + b.len)
	mut many_iovs := []SysIoVec{cap: 65}
	ch := 'z'
	for _ in 0 .. 65 {
		many_iovs << SysIoVec{ base: ch.str, len: 1 }
	}
	assert writev(wfd, many_iovs) == 65

	// waitpid with a real spawned /bin/true child.
	spawn_rc, pid := posix_spawn_argv('/bin/true', [], [], '', -1, -1, [])
	assert spawn_rc == 0 && pid > 0
	wpid, wstatus := waitpid(pid, 0)
	assert wpid == pid && wstatus == 0

	// setsockopt_int + shutdown_fd on a loopback TCP pair.
	mut listener := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	port := (listener.addr() or { panic(err) }).port() or { panic(err) }
	mut cli := net.dial_tcp('127.0.0.1:${port}') or { panic(err) }
	mut srv := listener.accept() or { panic(err) }
	defer {
		srv.close() or {}
		cli.close() or {}
		listener.close() or {}
	}
	assert setsockopt_int(cli.sock.handle, ipproto_tcp, tcp_nodelay, 1) == 0
	assert shutdown_fd(cli.sock.handle, shut_wr) == 0

	// Unix domain socket helpers: listen, connect, accept, recv timeout, peer UID.
	sock_path := os.join_path(tmp_dir, 'u.sock')
	lfd := unix_listen(sock_path)
	assert lfd >= 0
	cfd := unix_connect(sock_path)
	assert cfd >= 0
	sfd := unix_accept(lfd)
	assert sfd >= 0
	defer {
		_ = close(sfd)
		_ = close(cfd)
		_ = close(lfd)
	}
	assert set_recv_timeout_ms(sfd, 250) == 0
	assert check_peer_uid(sfd) == 0

	// Dynamic loader wrappers (libc.so.6 symbol lookup + clean close).
	h := dlopen('libc.so.6', rtld_lazy_flag | rtld_local_flag)
	assert h != unsafe { nil }
	assert dlsym(h, 'malloc') != unsafe { nil }
	assert dlclose(h) == 0

	// Init-once startup profiler config cell.
	configure_profiler(ProfilerConfig{ enable_nvtx: false })
	tr := new_nvtx_tracer_with_config(false, ProfilerConfig{ enable_nvtx: false })
	assert !tr.enabled
}

fn test_profiler_config_nvtx_gate() {
	mut p_off := new_stage_profiler_with_config(false, ProfilerConfig{
		enable_nvtx: false
	})
	defer {
		p_off.nvtx.close()
	}
	assert !p_off.nvtx.enabled

	mut p_on := new_stage_profiler_with_config(false, ProfilerConfig{
		enable_nvtx: true
	})
	defer {
		p_on.nvtx.close()
	}
	assert p_on.nvtx.enabled

	mut t_direct := new_nvtx_tracer_with_config(false, ProfilerConfig{
		enable_nvtx: true
	})
	defer {
		t_direct.close()
	}
	assert t_direct.enabled
}

fn test_sys_remaining_coverage_helpers() {
	tmp_dir := os.join_path(os.temp_dir(), 'esv_sys_rem_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	// statvfs helpers.
	$if linux {
		assert sizeof(C.statvfs) == 112
	}
	vfs := statvfs_info('/') or { panic(err) }
	assert vfs.bsize > 0
	assert vfs.frsize > 0
	assert vfs.total_bytes > 0
	assert vfs.total_bytes >= vfs.free_bytes
	assert (statvfs_free_bytes('/') or { panic(err) }) > 0

	// Boehm GC 64-bit ABI stack-canary check (R1: in this V toolchain uint == size_t == 8B == GC_word; usize is deprecated).
	assert sizeof(uint) == sizeof(voidptr)
	canary_lo := u64(0xDEADBEEF_CAFEBABE)
	$if gcboehm ? {
		mut h_b := uint(0)
		mut f_b := uint(0)
		mut u_b := uint(0)
		mut s_b := uint(0)
		mut t_b := uint(0)
		c_mid := u64(0xA5A5A5A5_5A5A5A5A)
		C.GC_get_heap_usage_safe(&h_b, &f_b, &u_b, &s_b, &t_b)
		assert c_mid == u64(0xA5A5A5A5_5A5A5A5A)
		assert t_b >= h_b || t_b > 0
		assert h_b > 0
	}
	gc_u := read_host_gc_usage()
	canary_hi := u64(0x01234567_89ABCDEF)
	assert canary_lo == u64(0xDEADBEEF_CAFEBABE)
	assert canary_hi == u64(0x01234567_89ABCDEF)
	$if gcboehm ? {
		assert gc_u.heap_bytes > 0
		assert gc_u.total_bytes >= gc_u.heap_bytes || gc_u.total_bytes > 0
		// Guard against Boehm GC_alloc_large retry exhaustion: free_space_divisor
		// must stay at the safe default (3) while force_unmap_on_gcollect remains enabled.
		configure_host_gc_hygiene()
		assert C.GC_get_free_space_divisor() == uint(3)
		assert C.GC_get_force_unmap_on_gcollect() == 1
		unmapped_before := read_host_gc_usage().unmapped_bytes
		mut burst := [][]u8{}
		for i in 0 .. 8 {
			burst << []u8{len: 2 * 1024 * 1024, init: u8(i + 1)}
		}
		assert burst[0][0] == 1 && burst[7][0] == 8
		burst = [][]u8{}
		// Single call must perform the follow-up pass needed by bdwgc's hb_last_reclaimed check.
		assert trigger_host_gc_unmap() > 0
		unmapped_after := read_host_gc_usage().unmapped_bytes
		assert unmapped_after >= unmapped_before + u64(4 * 1024 * 1024), 'single trigger_host_gc_unmap() must unmap freed multi-MiB blocks to OS (before=${unmapped_before}, after=${unmapped_after})'
		for i in 0 .. 4 {
			mut ring := []f32{len: 1050 * 1024} // >= 4.1 MiB
			ring[0] = f32(i + 1)
			ring[ring.len - 1] = f32(i + 2)
			assert ring[0] == f32(i + 1) && ring[ring.len - 1] == f32(i + 2)
			ring = []f32{}
			assert trigger_host_gc_unmap() > 0
		}
	}

	// StageProfiler copy-by-value shares heap-backed mutex pointer safely (K6).
	mut sp1 := StageProfiler{}
	mut sp2 := sp1
	assert sp1.mu != unsafe { nil }
	assert voidptr(sp1.mu) == voidptr(sp2.mu)
	t1 := spawn fn (mut p StageProfiler) {
		for _ in 0 .. 200 {
			p.record_stage('copy_test', 1.0, 1)
		}
	}(mut sp1)
	t2 := spawn fn (mut p StageProfiler) {
		for _ in 0 .. 200 {
			p.record_stage('copy_test', 1.0, 1)
		}
	}(mut sp2)
	t1.wait()
	t2.wait()
	assert sp1.summary_json().contains('"calls":400')

	// HTTP header/IP/URL helpers.
	assert has_header_ctl_byte('bad\r\nval')
	assert !has_header_ctl_byte('clean-value')
	assert (inet_pton_v4('127.0.0.1') or { panic('v4') }) == [u8(127), 0, 0, 1]!
	v6 := inet_pton_v6('::1') or { panic('v6') }
	assert v6[15] == 1 && v6[0] == 0
	parts := parse_outbound_url_parts('https://example.com:443/path') or { panic(err) }
	assert parts.host == 'example.com' && parts.port == 443
	ips := resolve_host_ips('127.0.0.1') or { panic(err) }
	assert ips.len > 0

	// C heap & mmap helpers.
	p1 := c_malloc(64)
	p2 := c_malloc(64)
	assert p1 != unsafe { nil } && p2 != unsafe { nil }
	_ = c_memset(p1, 0x5a, 64)
	_ = c_memcpy(p2, p1, 64)
	prefetch_read(p2, 1)
	volatile_zero(p1, 64)
	assert unsafe { (&u8(p1))[0] } == 0
	assert unsafe { (&u8(p2))[0] } == 0x5a
	c_free(p1)
	c_free(p2)

	pg := mmap(unsafe { nil }, 4096, prot_read | prot_write, map_private | map_anonymous, -1, 0)
	assert pg != map_failed
	assert madvise(pg, 4096, madv_willneed) == 0
	_ = mlock(pg, 4096)
	_ = munlock(pg, 4096)
	_ = msync(pg, 4096, ms_async)
	assert munmap(pg, 4096) == 0

	// POSIX fs helpers.
	f1 := os.join_path(tmp_dir, 'f1.bin')
	f2 := os.join_path(tmp_dir, 'f2.bin')
	fd := open_mode(f1, o_rdwr | o_creat | o_cloexec, u32(0o600))
	assert fd >= 0
	assert ftruncate(fd, 128) == 0
	assert fdatasync(fd) == 0
	assert posix_fadvise(fd, 0, 128, 0) == 0
	st_rc, st := fstat(fd)
	assert st_rc == 0 && st.is_reg() && st.size == 128
	sta_rc, sta := fstatat(-100, f1, at_symlink_nofollow)
	assert sta_rc == 0 && sta.is_reg()
	fl := fcntl_getfl(fd)
	assert fl >= 0 && fcntl_setfl(fd, fl) == 0
	fdesc := fcntl_getfd(fd)
	assert fdesc >= 0 && fcntl_setfd(fd, fdesc) == 0
	assert fcntl_set_lock(fd, 6, 1, 0, 0, 0, 0) == 0 // F_SETLK, F_WRLCK, SEEK_SET
	_ = close(fd)
	assert renameat2(-100, f1, -100, f2, 0) == 0
	assert unlinkat(-100, f2, 0) == 0
	f3 := os.join_path(tmp_dir, 'f3.bin')
	fd3 := open_mode(f3, o_wronly | o_creat | o_cloexec, u32(0o600))
	assert fd3 >= 0
	_ = close(fd3)
	assert unlink(f3) == 0
	_ = last_errno()

	// Process, thread, poll, and recv helpers.
	ignore_sigpipe()
	assert current_thread_id() != 0
	assert poll_sleep_ms(0) == 0
	p_rc, rfd, wfd := pipe()
	assert p_rc == 0
	defer {
		_ = close(rfd)
		_ = close(wfd)
	}
	mut pfds := [SysPollFd{ fd: wfd, events: i16(0x0004) }] // POLLOUT
	assert poll(mut pfds, 10) >= 0
	prc, _ := poll_single(wfd, i16(0x0004), 10)
	assert prc >= 0
	mut ln := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	port := (ln.addr() or { panic(err) }).port() or { panic(err) }
	mut cli := net.dial_tcp('127.0.0.1:${port}') or { panic(err) }
	mut srv := ln.accept() or { panic(err) }
	defer {
		srv.close() or {}
		cli.close() or {}
		ln.close() or {}
	}
	cli.write_string('Z') or { panic(err) }
	mut rb := [4]u8{}
	assert recv(srv.sock.handle, &rb[0], 1, 0) == 1 && rb[0] == `Z`
	sp_rc, child_pid := posix_spawn_argv('/bin/sleep', ['5'], [], '', -1, -1, [])
	assert sp_rc == 0 && child_pid > 0
	assert kill_pid(child_pid, sigkill) == 0
	wpid, _ := waitpid(child_pid, 0)
	assert wpid == child_pid
	pg_rc, pg_pid := posix_spawn_argv_pgroup('/bin/sh', ['-c', 'exit 0'], [], '', -1, -1, [])
	assert pg_rc == 0 && pg_pid > 0
	pg_wpid, pg_status := waitpid(pg_pid, 0)
	assert pg_wpid == pg_pid
	assert (pg_status & 0x7F) == 0 && ((pg_status >> 8) & 0xFF) == 0
}

fn test_mmap_hugetlb_alignment_fallback_and_munmap_error() {
	assert parse_hugepagesize_bytes('MemTotal: 1024 kB\nHugepagesize:       2048 kB\n') == u64(2) * 1024 * 1024
	assert parse_hugepagesize_bytes('Hugepagesize: 1048576 kB\n') == u64(1) * 1024 * 1024 * 1024
	assert parse_hugepagesize_bytes('Hugepagesize: 3072 kB\n') == 0
	assert parse_hugepagesize_bytes('Hugepagesize: 2048 MB\n') == 0
	assert parse_hugepagesize_bytes('Hugepagesize: bad kB\n') == 0
	assert parse_hugepagesize_bytes('Hugepagesize: 2048xyz kB\n') == 0
	assert parse_hugepagesize_bytes('Hugepagesize: 0x800 kB\n') == 0
	assert parse_hugepagesize_bytes('Hugepagesize: 2_048 kB\n') == 0
	assert parse_hugepagesize_bytes('Hugepagesize: +2048 kB\n') == 0
	assert parse_hugepagesize_bytes('Hugepagesize: 2048\n') == 0
	assert parse_hugepagesize_bytes('Hugepagesize: 2048 kB extra\n') == 0
	assert parse_hugepagesize_bytes('Hugepagesize: 18014398509481984 kB\n') == 0
	assert parse_hugepagesize_bytes('Hugepagesize: 9223372036854775808 kB\n') == 0
	assert parse_hugepagesize_bytes('MemTotal: 1024 kB\n') == 0

	$if linux {
		assert map_hugetlb != 0
		base := map_private | map_anonymous
		two_mib := u64(2) * 1024 * 1024
		one_gib := u64(1) * 1024 * 1024 * 1024

		assert hugepage_size_for_flags(base | map_hugetlb, two_mib) == two_mib
		assert hugepage_size_for_flags(base | map_hugetlb | map_huge_2mb, one_gib) == two_mib
		assert hugepage_size_for_flags(base | map_hugetlb | map_huge_1gb, two_mib) == one_gib
		assert hugepage_size_for_flags(base, two_mib) == 0

		// Invalid explicit shifts must report hp_size == 0 and must NOT be stripped.
		shift_1_flags := base | map_hugetlb | int(u32(1) << u32(map_huge_shift))
		shift_63_flags := base | map_hugetlb | int(u32(63) << u32(map_huge_shift))
		assert hugepage_size_for_flags(shift_1_flags, two_mib) == 0
		assert hugepage_size_for_flags(shift_63_flags, two_mib) == 0
		f_s1, fb_s1, hp_s1 := sanitize_mmap_flags_with_default(4096, shift_1_flags, -1, two_mib)
		assert !fb_s1 && hp_s1 == 0 && f_s1 == shift_1_flags
		f_s63, fb_s63, hp_s63 := sanitize_mmap_flags_with_default(4096, shift_63_flags, -1, two_mib)
		assert !fb_s63 && hp_s63 == 0 && f_s63 == shift_63_flags

		// length == 0, file-backed fd >= 0, and non-anonymous must NOT strip MAP_HUGETLB.
		hugetlb_2m := base | map_hugetlb | map_huge_2mb
		f_zero, fb_zero, _ := sanitize_mmap_flags_with_default(0, hugetlb_2m, -1, two_mib)
		assert !fb_zero && f_zero == hugetlb_2m
		file_flags := map_private | map_hugetlb | map_huge_2mb
		f_file, fb_file, _ := sanitize_mmap_flags_with_default(4096, file_flags, 3, two_mib)
		assert !fb_file && f_file == file_flags
		f_fd_anon, fb_fd_anon, _ := sanitize_mmap_flags_with_default(4096, hugetlb_2m, 3, two_mib)
		assert !fb_fd_anon && f_fd_anon == hugetlb_2m
		f_nonanon, fb_nonanon, _ := sanitize_mmap_flags_with_default(4096, file_flags, -1, two_mib)
		assert !fb_nonanon && f_nonanon == file_flags

		f_unaligned, fb_unaligned, hp_unaligned := sanitize_mmap_flags_with_default(4096,
			hugetlb_2m, -1, two_mib)
		assert fb_unaligned
		assert hp_unaligned == two_mib
		assert f_unaligned == base

		f_1g_unaligned, fb_1g, hp_1g := sanitize_mmap_flags_with_default(two_mib,
			base | map_hugetlb | map_huge_1gb, -1, two_mib)
		assert fb_1g
		assert hp_1g == one_gib
		assert f_1g_unaligned == base

		f_aligned, fb_aligned, hp_aligned := sanitize_mmap_flags_with_default(two_mib, hugetlb_2m,
			-1, two_mib)
		assert !fb_aligned
		assert hp_aligned == two_mib
		assert f_aligned == hugetlb_2m

		// Unaligned anonymous hugepage mmap (explicit 2 MiB) falls back cleanly to regular pages.
		pg_fallback := mmap(unsafe { nil }, 4096, prot_read | prot_write, hugetlb_2m, -1, 0)
		assert pg_fallback != map_failed
		unsafe {
			(&u8(pg_fallback))[0] = u8(0x42)
			assert (&u8(pg_fallback))[0] == u8(0x42)
		}
		assert munmap(pg_fallback, 4096) == 0

		// Unaligned anonymous hugepage mmap (shift == 0 /proc/meminfo default) falls back cleanly.
		pg_def_fb := mmap(unsafe { nil }, 4096, prot_read | prot_write, base | map_hugetlb, -1, 0)
		assert pg_def_fb != map_failed
		unsafe {
			(&u8(pg_def_fb))[0] = u8(0x5a)
			assert (&u8(pg_def_fb))[0] == u8(0x5a)
		}
		assert munmap(pg_def_fb, 4096) == 0

		// Unaligned 1 GiB flag with 2 MiB size also falls back cleanly to regular pages.
		pg_1g_fb := mmap(unsafe { nil }, two_mib, prot_read | prot_write,
			base | map_hugetlb | map_huge_1gb, -1, 0)
		assert pg_1g_fb != map_failed
		assert munmap(pg_1g_fb, two_mib) == 0
	}

	// Invalid / unaligned munmap must return -1 and preserve EINVAL.
	assert munmap(unsafe { nil }, 0) < 0
	assert last_errno() == einval
	assert munmap(unsafe { voidptr(u64(1)) }, 4096) < 0
	assert last_errno() == einval
}

fn test_w7c3_17_harden_process_memory() {
	core_dis, dump_dis := harden_process_memory(false, false) or { panic(err) }
	$if linux {
		assert core_dis && !dump_dis
		mut lim := C.rlimit{}
		assert C.getrlimit(int(C.RLIMIT_CORE), &lim) == 0
		assert lim.rlim_cur == 0 && lim.rlim_max == 0
		// Default mode must preserve same-UID /proc/self/{exe,maps} readability for promote_prod.sh.
		maps := os.read_file('/proc/self/maps') or { panic('/proc/self/maps unreadable: ${err}') }
		assert maps.len > 0
		mut exe_f := os.open('/proc/self/exe') or { panic('/proc/self/exe unreadable: ${err}') }
		mut magic := []u8{len: 4}
		n_read := exe_f.read(mut magic) or { panic('/proc/self/exe read failed: ${err}') }
		exe_f.close()
		assert n_read == 4 && magic == [u8(0x7f), `E`, `L`, `F`]
		orig_dumpable := C.prctl(int(C.PR_GET_DUMPABLE), 0, 0, 0, 0)
		assert orig_dumpable == 1
		defer {
			assert C.prctl(int(C.PR_SET_DUMPABLE), u64(orig_dumpable), 0, 0, 0) == 0
		}

		// Explicit opt-in disable_dumpable=true sets PR_SET_DUMPABLE=0; defer restores orig_dumpable.
		_, opt_dump_dis := harden_process_memory(true, true) or { panic(err) }
		assert opt_dump_dis
		assert C.prctl(int(C.PR_GET_DUMPABLE), 0, 0, 0, 0) == 0
	}
}

fn test_w8c3_03_ensure_private_dir_fd() {
	// Streaming crc32c_update_ptr matches single-shot crc32c across split boundaries.
	part_a := '12345'.bytes()
	part_b := '6789'.bytes()
	chained := crc32c_update_ptr(crc32c_update_ptr(0, part_a.data, part_a.len), part_b.data,
		part_b.len)
	assert chained == u32(0xe3069283)
	assert chained == crc32c('123456789'.bytes())

	for bad in ['', '/', '///', 'relative/dir'] {
		if _ := ensure_private_dir_fd(bad) {
			assert false, 'invalid private dir path must fail: "${bad}"'
		}
	}
	base := os.join_path(os.temp_dir(), 'esv_priv_dir_fd_${os.getpid()}')
	os.rmdir_all(base) or {}
	defer {
		os.rmdir_all(base) or {}
	}
	nested := os.join_path(base, 'a', 'b', 'c')
	got := ensure_private_dir_fd(nested) or { panic(err) }
	assert got == nested
	rc, st := stat(nested)
	assert rc == 0 && st.is_dir() && st.uid == geteuid() && (st.mode & u32(0o7777)) == u32(0o700)

	// Trailing slash on real dir returns trimmed canonical path.
	assert (ensure_private_dir_fd(nested + '/') or { panic(err) }) == nested

	// Reject traversal ('..'), dot ('.'), and empty ('//') segments.
	for bad_seg in [
		base + '/a/../x',
		base + '/a/./x',
		base + '//x',
	] {
		if _ := ensure_private_dir_fd(bad_seg) {
			assert false, 'forbidden segment path must fail: "${bad_seg}"'
		}
	}

	// Existing permissive/sticky dir is tightened to exact 0700 (clearing 07777 special bits).
	wide := os.join_path(base, 'wide')
	os.mkdir(wide, mode: 0o755) or { panic(err) }
	assert chmod(wide, u32(0o1755)) == 0
	_ = ensure_private_dir_fd(wide) or { panic(err) }
	wrc, wst := stat(wide)
	assert wrc == 0 && wst.is_dir() && wst.uid == geteuid() && (wst.mode & u32(0o7777)) == u32(0o700)

	// Symlink to a directory (with or without trailing '/') and intermediate symlink must fail closed.
	sym := os.join_path(base, 'sym_dir')
	os.symlink(wide, sym) or { panic(err) }
	for bad_sym in [sym, sym + '/', os.join_path(sym, 'child')] {
		if _ := ensure_private_dir_fd(bad_sym) {
			assert false, 'symlink path must be rejected by ensure_private_dir_fd: ${bad_sym}'
		}
	}

	// Regular file must fail closed (O_DIRECTORY).
	reg := os.join_path(base, 'reg_file')
	os.write_file(reg, 'nope') or { panic(err) }
	if _ := ensure_private_dir_fd(reg) {
		assert false, 'regular file path must be rejected by ensure_private_dir_fd'
	}
}

fn test_safe_file_io_read_regular_nofollow_and_bounded() {
	base := os.join_path(os.temp_dir(), 'esv_safe_io_${os.getpid()}')
	os.rmdir_all(base) or {}
	sub := os.join_path(base, 'sub', 'dir')
	os.mkdir_all(sub) or { panic(err) }
	defer {
		os.rmdir_all(base) or {}
	}
	ok_path := os.join_path(sub, 'ok.txt')
	empty_path := os.join_path(base, 'empty.txt')
	os.write_file(ok_path, 'hello-safe') or { panic(err) }
	os.write_file(empty_path, '') or { panic(err) }

	// Happy path + exact cap + empty file on both APIs.
	rel_bytes := read_regular_relative_nofollow(base, 'sub/dir/ok.txt', 10, 't_rel') or {
		panic(err)
	}
	assert rel_bytes.bytestr() == 'hello-safe'
	rel_empty := read_regular_relative_nofollow(base, 'empty.txt', 0, 't_rel') or { panic(err) }
	assert rel_empty.len == 0
	bnd_bytes := read_regular_bounded_nofollow(ok_path, 10, 't_bnd') or { panic(err) }
	assert bnd_bytes.bytestr() == 'hello-safe'
	bnd_empty := read_regular_bounded_nofollow(empty_path, 0, 't_bnd') or { panic(err) }
	assert bnd_empty.len == 0

	// max_bytes cap rejection on both APIs.
	if _ := read_regular_relative_nofollow(base, 'sub/dir/ok.txt', 9, 't_rel') {
		assert false, 'relative read must reject file exceeding max_bytes'
	}
	if _ := read_regular_bounded_nofollow(ok_path, 9, 't_bnd') {
		assert false, 'bounded read must reject file exceeding max_bytes'
	}
	if _ := read_regular_relative_nofollow(base, 'empty.txt', u64(0x80000000), 't_rel') {
		assert false, 'relative read must reject max_bytes > 2 GiB - 1'
	}

	// Direct leaf symlink rejection on both APIs (plus trailing-slash symlink).
	leaf_sym := os.join_path(base, 'leaf_sym.txt')
	os.symlink(ok_path, leaf_sym) or { panic(err) }
	if _ := read_regular_relative_nofollow(base, 'leaf_sym.txt', 64, 't_rel') {
		assert false, 'relative read must reject direct symlink'
	}
	if _ := read_regular_bounded_nofollow(leaf_sym, 64, 't_bnd') {
		assert false, 'bounded read must reject direct symlink'
	}
	if _ := read_regular_bounded_nofollow(leaf_sym + '/', 64, 't_bnd') {
		assert false, 'bounded read must reject trailing-slash symlink'
	}

	// Intermediate-dir symlink rejection.
	dir_sym := os.join_path(base, 'dir_sym')
	os.symlink(sub, dir_sym) or { panic(err) }
	if _ := read_regular_relative_nofollow(base, 'dir_sym/ok.txt', 64, 't_rel') {
		assert false, 'relative read must reject intermediate directory symlink'
	}

	// base_dir symlink and trailing-slash base_dir bypass rejection.
	base_sym := os.join_path(os.temp_dir(), 'esv_safe_io_sym_${os.getpid()}')
	os.rm(base_sym) or {}
	os.symlink(base, base_sym) or { panic(err) }
	defer {
		os.rm(base_sym) or {}
	}
	for bad_base in [base_sym, base_sym + '/', base + '/'] {
		if _ := read_regular_relative_nofollow(bad_base, 'empty.txt', 64, 't_rel') {
			assert false, 'relative read must reject base_dir: ${bad_base}'
		}
	}

	// Non-regular entries: directory and FIFO (O_NONBLOCK prevents hang).
	fifo_path := os.join_path(base, 'test.fifo')
	mk := os.exec(['mkfifo', fifo_path])
	assert mk.exit_code == 0, 'mkfifo failed: ${mk.output}'
	for non_reg in ['sub', 'test.fifo'] {
		if _ := read_regular_relative_nofollow(base, non_reg, 64, 't_rel') {
			assert false, 'relative read must reject non-regular entry: ${non_reg}'
		}
	}
	for non_reg_abs in [sub, fifo_path] {
		if _ := read_regular_bounded_nofollow(non_reg_abs, 64, 't_bnd') {
			assert false, 'bounded read must reject non-regular path: ${non_reg_abs}'
		}
	}

	// Traversal, slash, backslash, empty, dot, and NUL rejection.
	for bad_rel in ['', '.', '..', '../ok.txt', 'sub/../empty.txt', 'sub/./empty.txt', 'sub//dir/ok.txt',
		'/empty.txt', 'sub/', 'sub\\dir\\ok.txt', 'empty.txt\x00x'] {
		if _ := read_regular_relative_nofollow(base, bad_rel, 64, 't_rel') {
			assert false, 'relative read must reject bad rel_path: ${bad_rel}'
		}
	}
	if _ := read_regular_bounded_nofollow(ok_path + '\x00x', 64, 't_bnd') {
		assert false, 'bounded read must reject NUL in path'
	}
	if _ := read_regular_relative_nofollow(base, 'does_not_exist.txt', 64, 't_rel') {
		assert false, 'relative read must fail on missing file'
	}
}

fn test_hw_timestamp_and_zstd_ffi_wrappers() {
	t0 := hw_rdtscp_raw()
	cpu_relax_pause()
	t1 := hw_rdtscp_raw()
	assert t1 >= t0

	if zstd_available() {
		cctx := zstd_create_cctx()
		dctx := zstd_create_dctx()
		assert cctx != unsafe { nil } && dctx != unsafe { nil }
		defer {
			assert !zstd_is_error(zstd_free_cctx(cctx))
			assert !zstd_is_error(zstd_free_dctx(dctx))
		}
		raw := []u8{len: 1024, init: 0x41}
		bound := zstd_compress_bound(u64(raw.len))
		assert bound > 0 && !zstd_is_error(bound)
		mut comp := []u8{len: int(bound)}
		clen := zstd_compress_cctx(cctx, comp.data, bound, raw.data, u64(raw.len), 1)
		assert !zstd_is_error(clen) && clen > 0 && clen < u64(raw.len)
		csz := zstd_frame_content_size(comp.data, clen)
		assert csz == u64(raw.len)
		mut dec := []u8{len: raw.len}
		dlen := zstd_decompress_dctx(dctx, dec.data, u64(dec.len), comp.data, clen)
		assert !zstd_is_error(dlen) && dlen == u64(raw.len) && dec == raw
		bad := [u8(0xff)]
		assert zstd_frame_content_size(bad.data, u64(bad.len)) == zstd_contentsize_error
		bad_rc := zstd_decompress_dctx(dctx, dec.data, u64(dec.len), bad.data, u64(bad.len))
		assert zstd_is_error(bad_rc)
		assert zstd_error_name(bad_rc).len > 0

		// Nil / zero-size fail-closed guards and sentinel contract with libzstd.
		assert zstd_is_error(zstd_contentsize_error)
		assert zstd_is_error(zstd_compress_cctx(unsafe { nil }, comp.data, bound, raw.data,
			u64(raw.len), 1))
		assert zstd_is_error(zstd_compress_cctx(cctx, unsafe { nil }, bound, raw.data,
			u64(raw.len), 1))
		assert zstd_is_error(zstd_compress_cctx(cctx, comp.data, 0, raw.data, u64(raw.len), 1))
		assert zstd_is_error(zstd_compress_cctx(cctx, comp.data, bound, unsafe { nil }, 1, 1))
		assert zstd_frame_content_size(unsafe { nil }, 8) == zstd_contentsize_error
		assert zstd_frame_content_size(comp.data, 0) == zstd_contentsize_error
		assert zstd_is_error(zstd_decompress_dctx(unsafe { nil }, dec.data, u64(dec.len),
			comp.data, clen))
		assert zstd_is_error(zstd_decompress_dctx(dctx, unsafe { nil }, u64(dec.len), comp.data,
			clen))
		assert zstd_is_error(zstd_decompress_dctx(dctx, dec.data, u64(dec.len), unsafe { nil },
			1))
		assert zstd_is_error(zstd_decompress_dctx(dctx, dec.data, u64(dec.len), comp.data, 0))
	} else {
		assert zstd_create_cctx() == unsafe { nil }
		assert zstd_create_dctx() == unsafe { nil }
		assert zstd_free_cctx(unsafe { nil }) == 0
		assert zstd_free_dctx(unsafe { nil }) == 0
		assert zstd_compress_bound(64) == 0
		assert zstd_is_error(zstd_compress_cctx(unsafe { nil }, unsafe { nil }, 0, unsafe { nil },
			0, 1))
		assert zstd_frame_content_size(unsafe { nil }, 0) == zstd_contentsize_error
		assert zstd_is_error(zstd_decompress_dctx(unsafe { nil }, unsafe { nil }, 0,
			unsafe { nil }, 0))
		assert zstd_error_name(1).contains('zstd unavailable')
	}
}

fn alloc_and_touch_256mib_churn_and_measure_anon() (u64, u64) {
	mut churn := [][]u8{cap: 64}
	mut checksum := u64(0)
	for i in 0 .. 64 {
		mut buf := []u8{len: 4 * 1024 * 1024}
		for off := 0; off < buf.len; off += 4096 {
			v := u8((i + (off >> 12)) & 0xff)
			buf[off] = if v == 0 { u8(1) } else { v }
		}
		checksum += u64(buf[0]) + u64(buf[buf.len - 4096])
		churn << buf
	}
	anon_peak := read_host_memory_breakdown().rss_anon_bytes
	for i in 0 .. churn.len {
		churn[i] = []u8{}
	}
	churn = [][]u8{}
	return anon_peak, checksum
}

fn test_boehm_gc_256mib_unmap_reclaims_rss_anon() {
	$if gcboehm ? {
		configure_host_gc_hygiene()
		base := read_host_memory_breakdown()
		assert base.gc_live_bytes == saturating_sub_u64(base.gc_heap_bytes, base.gc_free_bytes)
		peak_anon, checksum := alloc_and_touch_256mib_churn_and_measure_anon()
		assert checksum > 0
		assert peak_anon >= base.rss_anon_bytes + u64(200 * 1024 * 1024), 'expected 256 MiB churn to raise RssAnon by >= 200 MiB (base=${base.rss_anon_bytes}, peak=${peak_anon})'
		after, _ := trigger_host_gc_and_malloc_trim()
		assert after.gc_live_bytes == saturating_sub_u64(after.gc_heap_bytes, after.gc_free_bytes)
		reclaimed := saturating_sub_u64(peak_anon, after.rss_anon_bytes)
		assert reclaimed >= u64(192 * 1024 * 1024), 'trigger_host_gc_and_malloc_trim() must reclaim >= 192 MiB RssAnon after 256 MiB churn (peak=${peak_anon}, after=${after.rss_anon_bytes}, reclaimed=${reclaimed}, gc_heap=${after.gc_heap_bytes}, gc_free=${after.gc_free_bytes}, gc_unmapped=${after.gc_unmapped_bytes})'

		// Bounded emergency GC API clamps safely and respects operator env opt-outs.
		bounded, _ := trigger_host_gc_and_malloc_trim_bounded(2)
		assert bounded.rss_bytes > 0
		assert bounded.gc_live_bytes == saturating_sub_u64(bounded.gc_heap_bytes, bounded.gc_free_bytes)

		prev_unmap := os.getenv('GC_UNMAP_THRESHOLD')
		prev_force := os.getenv('GC_FORCE_UNMAP_ON_GCOLLECT')
		prev_force_flag := C.GC_get_force_unmap_on_gcollect()
		defer {
			if prev_unmap.len > 0 {
				os.setenv('GC_UNMAP_THRESHOLD', prev_unmap, true)
			} else {
				os.unsetenv('GC_UNMAP_THRESHOLD')
			}
			if prev_force.len > 0 {
				os.setenv('GC_FORCE_UNMAP_ON_GCOLLECT', prev_force, true)
			} else {
				os.unsetenv('GC_FORCE_UNMAP_ON_GCOLLECT')
			}
			C.GC_set_force_unmap_on_gcollect(prev_force_flag)
			mut g_rst := g_host_ram_guard
			g_rst.mu.lock()
			g_rst.gc_unmap_disabled_warned = false
			g_rst.mu.unlock()
		}
		os.setenv('GC_UNMAP_THRESHOLD', '0', true)
		os.setenv('GC_FORCE_UNMAP_ON_GCOLLECT', '0', true)
		assert !should_force_boehm_unmap()
		C.GC_set_force_unmap_on_gcollect(0)
		// With GC_UNMAP_THRESHOLD=0 and GC_FORCE_UNMAP_ON_GCOLLECT=0, run_boehm_gcollect_unmap_passes
		// logs warning once and does NOT force GC_force_unmap_on_gcollect back to 1.
		run_boehm_gcollect_unmap_passes(2)
		assert C.GC_get_force_unmap_on_gcollect() == 0
		mut g_chk := g_host_ram_guard
		g_chk.mu.lock()
		warned_flag := g_chk.gc_unmap_disabled_warned
		g_chk.mu.unlock()
		assert warned_flag
		// Second call stays quiet (flag remains true) and still keeps opt-out intact.
		run_boehm_gcollect_unmap_passes(3)
		assert C.GC_get_force_unmap_on_gcollect() == 0
	}
}
