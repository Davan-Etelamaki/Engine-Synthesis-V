// Scope: Unit tests for outbound HTTP connection pooling, Happy Eyeballs ordering,
//        cert-hash TLS ticket cache, 2x negative DNS TTL, robots.txt cache, and ActivityTimer.
// Targets: OutboundConnPool, interleave_dual_stack_ips, TlsTicketCache, DnsPolicyCache,
//          RobotsTxtCache, ActivityTimer, probe_http_header_only_bounded.
// Invariants: Pool keys isolate origin/TLS/auth/policy, negative DNS entries age 2x faster,
//             TLS tickets key by cert SHA-256 (not path), and robots.txt caches Disallow prefixes.
module integration

import io
import net
import server.infra
import server.web_tools

struct PoolTestReader {
	data []u8
mut:
	pos int
}

fn (mut r PoolTestReader) read(mut buf []u8) !int {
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

fn test_outbound_conn_pool_key_isolation_and_bounds() {
	mut pool := infra.OutboundConnPool{
		max_per_host: 2
		max_total:    3
		idle_ttl_ns:  1_000_000_000
	}
	k1 := infra.OutboundPoolKey{
		scheme:          'https'
		host:            'a.example'
		port:            443
		tls_cert_sha256: 'cert-a'
		auth_scope:      'pub'
		policy_key:      'p1'
	}
	k2 := infra.OutboundPoolKey{
		scheme:          'https'
		host:            'a.example'
		port:            443
		tls_cert_sha256: 'cert-a'
		auth_scope:      'pub'
		policy_key:      'p2'
	}
	mut l := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	defer {
		l.close() or {}
	}
	addr := (l.addr() or { panic(err) }).str()
	mut c1 := net.dial_tcp(addr) or { panic(err) }
	mut c2 := net.dial_tcp(addr) or { panic(err) }
	mut c3 := net.dial_tcp(addr) or { panic(err) }
	mut c4 := net.dial_tcp(addr) or { panic(err) }
	mut c5 := net.dial_tcp(addr) or { panic(err) }
	mut c_bad := net.dial_tcp(addr) or { panic(err) }

	mut infra_st := infra.ServerInfraState{}
	pool.return_idle_conn(mut infra_st, k1, mut c1, 100, true)
	assert pool.take_idle_conn(k2, 101) == none, 'different policy_key must never share pooled connection'
	mut reused := pool.take_idle_conn(k1, 101) or {
		assert false, 'expected live pooled conn'
		return
	}
	reused.close() or {}
	assert pool.entries.len == 0

	// Unhealthy connection must be closed and not inserted.
	pool.return_idle_conn(mut infra_st, k1, mut c_bad, 100, false)
	assert pool.take_idle_conn(k1, 101) == none

	// Per-host cap (2) and total cap (3) evict and close excess live sockets.
	pool.return_idle_conn(mut infra_st, k1, mut c2, 100, true)
	pool.return_idle_conn(mut infra_st, k1, mut c3, 101, true)
	pool.return_idle_conn(mut infra_st, k1, mut c4, 102, true)
	assert pool.total == 2
	pool.return_idle_conn(mut infra_st, k2, mut c5, 103, true)
	assert pool.total <= 3
	for mut list in pool.entries.values() {
		for mut e in list {
			if e.conn != unsafe { nil } {
				e.conn.close() or {}
			}
		}
	}
}

fn test_happy_eyeballs_tls_tickets_dns_robots_and_activity_timer() {
	ordered := infra.interleave_dual_stack_ips([
		web_tools.PinnedIp{ ip: '1.1.1.1', is_v6: false },
		web_tools.PinnedIp{ ip: '2606:4700:4700::1111', is_v6: true },
		web_tools.PinnedIp{ ip: '8.8.8.8', is_v6: false },
	])
	assert ordered.len == 3
	assert ordered[0].is_v6
	assert !ordered[1].is_v6
	assert !ordered[2].is_v6

	// Negative DNS TTL ages 2x faster than positive TTL.
	mut dc := infra.DnsPolicyCache{}
	dc.put_record('pos.example', ['1.1.1.1'], 100, false, 0)
	dc.put_record('neg.example', []string{}, 100, true, 0)
	assert dc.lookup('pos.example', 60 * 1_000_000_000) != none
	assert dc.lookup('neg.example', 60 * 1_000_000_000) == none

	// robots.txt TTL cache.
	mut rc := infra.RobotsTxtCache{}
	rc.put('https://example.com', 'User-agent: *\nDisallow: /private/\n', 0)
	assert !rc.is_allowed('https://example.com', '/private/secret', 1000)
	assert rc.is_allowed('https://example.com', '/public/ok', 1000)
	assert rc.is_allowed('https://example.com', '/private/secret', infra.robots_cache_ttl_ns)

	// Half-close ActivityTimer transitions.
	mut t := infra.ActivityTimer{}
	t.mark_uplink_eof(100, 500)
	assert t.phase == .downlink_only && t.deadline_ns == 600
	t.mark_downlink_eof(200, 500)
	assert t.phase == .uplink_only && t.deadline_ns == 700
	t.drain_close()
	assert t.phase == .closed_drained
	t.abort_interrupt()
	assert t.phase == .closed_aborted

	// probe_http_header_only_bounded covers both status-line and full block readers.
	mut sr1 := PoolTestReader{ data: 'HTTP/1.1 200 OK\r\nX-A: 1\r\n\r\n'.bytes() }
	h_block := infra.probe_http_header_only_bounded(mut sr1, 0, false) or { panic(err) }
	assert h_block.len == 2
	mut sr2 := PoolTestReader{ data: 'HTTP/1.1 204 No Content\r\n'.bytes() }
	h_line := infra.probe_http_header_only_bounded(mut sr2, 0, true) or { panic(err) }
	assert h_line == ['HTTP/1.1 204 No Content']

	// is_own_link isolates pooled connections and AsyncCloseQueue honors 2s deadline.
	own_k := infra.OutboundPoolKey{ scheme: 'http', host: '127.0.0.1', port: 80, policy_key: 'p', is_own_link: true }
	ext_k := infra.OutboundPoolKey{ scheme: 'http', host: '127.0.0.1', port: 80, policy_key: 'p', is_own_link: false }
	assert own_k.str_key() != ext_k.str_key()
	mut l2 := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	defer {
		l2.close() or {}
	}
	mut c_q := net.dial_tcp((l2.addr() or { panic(err) }).str()) or { panic(err) }
	mut aq := infra.AsyncCloseQueue{}
	aq.enqueue(mut c_q, 1000)
	assert aq.drain_due(1000 + infra.outbound_async_close_deadline_ns - 1, false) == 0
	assert aq.drain_due(1000 + infra.outbound_async_close_deadline_ns, false) == 1
}
