module server

import io
import net
import sync

const outbound_pool_max_per_host = 8
const outbound_pool_max_total = 64
const outbound_pool_idle_ttl_ns = i64(60) * 1_000_000_000
const outbound_async_close_deadline_ns = i64(2) * 1_000_000_000
const outbound_async_close_max_pending = 128
const dns_policy_max_ttl_sec = i64(86400)
const dns_policy_max_entries = 1024
const robots_cache_max_entries = 256
const robots_cache_ttl_ns = i64(3600) * 1_000_000_000

struct OutboundPoolKey {
	scheme          string
	host            string
	port            int
	tls_cert_sha256 string
	auth_scope      string
	policy_key      string
	is_own_link     bool
}

fn (k OutboundPoolKey) str_key() string {
	own_tag := if k.is_own_link { 'own' } else { 'ext' }
	return '${k.scheme}|${k.host}|${k.port}|${k.tls_cert_sha256}|${k.auth_scope}|${k.policy_key}|${own_tag}'
}

struct OutboundPoolEntry {
mut:
	key          string
	host_key     string
	last_used_ns i64
	healthy      bool = true
	is_own_link  bool
	conn         &net.TcpConn = unsafe { nil }
}

struct AsyncCloseEntry {
mut:
	deadline_ns i64
	conn        &net.TcpConn = unsafe { nil }
}

@[heap]
struct AsyncCloseQueue {
mut:
	mu      sync.Mutex
	pending []AsyncCloseEntry
}

const global_async_close_queue = &AsyncCloseQueue{}

fn (mut q AsyncCloseQueue) enqueue(mut conn net.TcpConn, now_ns i64) {
	if conn == unsafe { nil } {
		return
	}
	mut to_close_now := []&net.TcpConn{}
	q.mu.@lock()
	mut kept := []AsyncCloseEntry{cap: q.pending.len + 1}
	for e in q.pending {
		if e.conn == unsafe { nil } {
			continue
		}
		if now_ns >= e.deadline_ns {
			to_close_now << e.conn
		} else {
			kept << e
		}
	}
	if kept.len >= outbound_async_close_max_pending {
		to_close_now << kept[0].conn
		kept.delete(0)
	}
	kept << AsyncCloseEntry{
		deadline_ns: now_ns + outbound_async_close_deadline_ns
		conn:        conn
	}
	q.pending = kept
	q.mu.unlock()
	for mut c in to_close_now {
		close_pooled_conn_logged(mut c)
	}
}

fn (mut q AsyncCloseQueue) drain_due(now_ns i64, force_all bool) int {
	mut to_close := []&net.TcpConn{}
	q.mu.@lock()
	mut kept := []AsyncCloseEntry{}
	for e in q.pending {
		if e.conn == unsafe { nil } {
			continue
		}
		if force_all || now_ns >= e.deadline_ns {
			to_close << e.conn
		} else {
			kept << e
		}
	}
	q.pending = kept
	q.mu.unlock()
	for mut c in to_close {
		close_pooled_conn_logged(mut c)
	}
	return to_close.len
}

@[heap]
struct OutboundConnPool {
mut:
	mu           sync.Mutex
	max_per_host int = outbound_pool_max_per_host
	max_total    int = outbound_pool_max_total
	idle_ttl_ns  i64 = outbound_pool_idle_ttl_ns
	entries      map[string][]OutboundPoolEntry
	total        int
}

const global_outbound_conn_pool = &OutboundConnPool{}

fn close_pooled_conn_logged(mut c net.TcpConn) {
	c.close() or {
		eprintln('[outbound_pool] warn=conn_close_failed err=${err}')
	}
}

fn (mut p OutboundConnPool) prune_locked(now_ns i64) []&net.TcpConn {
	mut dead_keys := []string{}
	mut evicted_conns := []&net.TcpConn{}
	mut new_total := 0
	for k, mut list in p.entries {
		mut kept := []OutboundPoolEntry{}
		for mut e in list {
			if e.healthy && (now_ns - e.last_used_ns) < p.idle_ttl_ns {
				kept << e
			} else if e.conn != unsafe { nil } {
				evicted_conns << e.conn
				e.conn = unsafe { nil }
			}
		}
		if kept.len == 0 {
			dead_keys << k
		} else {
			p.entries[k] = kept
			new_total += kept.len
		}
	}
	for dk in dead_keys {
		p.entries.delete(dk)
	}
	p.total = new_total
	if p.entries.len == 0 {
		p.entries = map[string][]OutboundPoolEntry{}
	}
	return evicted_conns
}

fn enqueue_evicted_conns(conns []&net.TcpConn, now_ns i64) {
	if conns.len == 0 {
		return
	}
	mut cq := unsafe { global_async_close_queue }
	for i in 0 .. conns.len {
		mut c := conns[i]
		if c != unsafe { nil } {
			cq.enqueue(mut c, now_ns)
		}
	}
	drained := cq.drain_due(now_ns, false)
	if drained > 0 {
		eprintln('[outbound_pool] closed_evicted=${drained}')
	}
}

fn (mut p OutboundConnPool) take_idle_conn(key OutboundPoolKey, now_ns i64) ?&net.TcpConn {
	sk := key.str_key()
	p.mu.@lock()
	evicted := p.prune_locked(now_ns)
	mut found := &net.TcpConn(unsafe { nil })
	if mut list := p.entries[sk] {
		for list.len > 0 {
			e := list.pop()
			if p.total > 0 {
				p.total--
			}
			if list.len == 0 {
				p.entries.delete(sk)
			} else {
				p.entries[sk] = list
			}
			if p.entries.len == 0 {
				p.entries = map[string][]OutboundPoolEntry{}
			}
			if e.healthy && e.conn != unsafe { nil } {
				found = e.conn
				break
			}
			if e.conn != unsafe { nil } {
				mut dead := e.conn
				close_pooled_conn_logged(mut dead)
			}
		}
	}
	p.mu.unlock()
	enqueue_evicted_conns(evicted, now_ns)
	if found != unsafe { nil } {
		return found
	}
	return none
}

fn (mut p OutboundConnPool) return_idle_conn(key OutboundPoolKey, mut conn net.TcpConn, now_ns i64, healthy bool) {
	if !healthy {
		mut cq := unsafe { global_async_close_queue }
		cq.enqueue(mut conn, now_ns)
		drained := cq.drain_due(now_ns, false)
		if drained > 0 {
			eprintln('[outbound_pool] closed_unhealthy_due=${drained}')
		}
		return
	}
	sk := key.str_key()
	hk := '${key.host}:${key.port}'
	p.mu.@lock()
	mut evicted_all := p.prune_locked(now_ns)
	if p.total >= p.max_total {
		mut oldest_k := ''
		mut oldest_ns := now_ns
		for k, list in p.entries {
			if list.len > 0 && (oldest_k.len == 0 || list[0].last_used_ns < oldest_ns) {
				oldest_k = k
				oldest_ns = list[0].last_used_ns
			}
		}
		if oldest_k.len > 0 {
			mut ol := p.entries[oldest_k] or { []OutboundPoolEntry{} }
			if ol.len > 0 {
				evicted := ol[0]
				ol.delete(0)
				if ol.len == 0 {
					p.entries.delete(oldest_k)
				} else {
					p.entries[oldest_k] = ol
				}
				p.total--
				if evicted.conn != unsafe { nil } {
					evicted_all << evicted.conn
				}
			}
		}
	}
	mut cur := p.entries[sk] or { []OutboundPoolEntry{} }
	if cur.len >= p.max_per_host {
		evicted := cur[0]
		cur.delete(0)
		p.total--
		if evicted.conn != unsafe { nil } {
			evicted_all << evicted.conn
		}
	}
	cur << OutboundPoolEntry{
		key:          sk
		host_key:     hk
		last_used_ns: now_ns
		healthy:      true
		is_own_link:  key.is_own_link
		conn:         conn
	}
	p.entries[sk] = cur
	p.total++
	p.mu.unlock()
	enqueue_evicted_conns(evicted_all, now_ns)
}

// interleave_dual_stack_ips implements Happy Eyeballs candidate ordering
// (IPv6 first, alternating IPv4/IPv6 with zero dropped candidates).
fn interleave_dual_stack_ips(cands []PinnedIp) []PinnedIp {
	mut v6 := []PinnedIp{}
	mut v4 := []PinnedIp{}
	for c in cands {
		if c.is_v6 {
			v6 << c
		} else {
			v4 << c
		}
	}
	mut out := []PinnedIp{cap: cands.len}
	mut i := 0
	for i < v6.len || i < v4.len {
		if i < v6.len {
			out << v6[i]
		}
		if i < v4.len {
			out << v4[i]
		}
		i++
	}
	return out
}

// Note: V's net.mbedtls.SSLConn does not currently expose raw TLS session-ticket
// callbacks, so TLS session-ticket caching is intentionally omitted here.

// DnsPolicyCache enforces record TTL (capped 86400s) with 2x faster-aging negative entries.
struct DnsPolicyEntry {
	ips        []string
	negative   bool
	expires_ns i64
}

@[heap]
struct DnsPolicyCache {
mut:
	mu      sync.Mutex
	entries map[string]DnsPolicyEntry
}

const global_outbound_dns_policy = &DnsPolicyCache{}

fn (mut d DnsPolicyCache) put_record(host string, ips []string, ttl_sec i64, negative bool, now_ns i64) {
	k := host.trim_space().to_lower()
	if k.len == 0 {
		return
	}
	mut eff_ttl := if ttl_sec > 0 { ttl_sec } else { i64(60) }
	if eff_ttl > dns_policy_max_ttl_sec {
		eff_ttl = dns_policy_max_ttl_sec
	}
	if negative {
		// Negative entries age 2x faster than positive TTLs (min 1s).
		eff_ttl = eff_ttl / 2
		if eff_ttl < 1 {
			eff_ttl = 1
		}
	}
	d.mu.@lock()
	defer {
		d.mu.unlock()
	}
	if d.entries.len >= dns_policy_max_entries {
		mut dead := []string{}
		for ek, ev in d.entries {
			if now_ns >= ev.expires_ns {
				dead << ek
			}
		}
		for dk in dead {
			d.entries.delete(dk)
		}
		if d.entries.len >= dns_policy_max_entries {
			ks := d.entries.keys()
			if ks.len > 0 {
				d.entries.delete(ks[0])
			}
		}
	}
	d.entries[k] = DnsPolicyEntry{
		ips:        ips.clone()
		negative:   negative
		expires_ns: now_ns + eff_ttl * 1_000_000_000
	}
}

fn (mut d DnsPolicyCache) lookup(host string, now_ns i64) ?DnsPolicyEntry {
	k := host.trim_space().to_lower()
	d.mu.@lock()
	defer {
		d.mu.unlock()
	}
	ev := d.entries[k] or { return none }
	if now_ns >= ev.expires_ns {
		d.entries.delete(k)
		if d.entries.len == 0 {
			d.entries = map[string]DnsPolicyEntry{}
		}
		return none
	}
	return ev
}

// RobotsTxtCache stores parsed Disallow prefixes per origin with bounded TTL.
struct RobotsCacheEntry {
	disallowed []string
	expires_ns i64
}

@[heap]
struct RobotsTxtCache {
mut:
	mu      sync.Mutex
	entries map[string]RobotsCacheEntry
}

const global_outbound_robots_cache = &RobotsTxtCache{}

fn (mut rc RobotsTxtCache) put(origin string, body string, now_ns i64) {
	k := origin.trim_space().to_lower()
	if k.len == 0 {
		return
	}
	mut disallowed := []string{}
	mut in_wildcard := false
	for raw_ln in body.split_into_lines() {
		ln := raw_ln.all_before('#').trim_space()
		low := ln.to_lower()
		if low.starts_with('user-agent:') {
			ua := ln['user-agent:'.len..].trim_space()
			in_wildcard = ua == '*'
		} else if in_wildcard && low.starts_with('disallow:') {
			p := ln['disallow:'.len..].trim_space()
			if p.len > 0 {
				disallowed << p
			}
		}
	}
	rc.mu.@lock()
	defer {
		rc.mu.unlock()
	}
	if rc.entries.len >= robots_cache_max_entries {
		mut dead := []string{}
		for ek, ev in rc.entries {
			if now_ns >= ev.expires_ns {
				dead << ek
			}
		}
		for dk in dead {
			rc.entries.delete(dk)
		}
		if rc.entries.len >= robots_cache_max_entries {
			ks := rc.entries.keys()
			if ks.len > 0 {
				rc.entries.delete(ks[0])
			}
		}
	}
	rc.entries[k] = RobotsCacheEntry{
		disallowed: disallowed
		expires_ns: now_ns + robots_cache_ttl_ns
	}
}

fn (mut rc RobotsTxtCache) is_allowed(origin string, path string, now_ns i64) bool {
	k := origin.trim_space().to_lower()
	rc.mu.@lock()
	defer {
		rc.mu.unlock()
	}
	ev := rc.entries[k] or { return true }
	if now_ns >= ev.expires_ns {
		rc.entries.delete(k)
		if rc.entries.len == 0 {
			rc.entries = map[string]RobotsCacheEntry{}
		}
		return true
	}
	for pref in ev.disallowed {
		if path.starts_with(pref) {
			return false
		}
	}
	return true
}

enum ConnActivityPhase {
	conn_idle
	downlink_only
	uplink_only
	closed_drained
	closed_aborted
}

struct ActivityTimer {
mut:
	phase       ConnActivityPhase = .conn_idle
	deadline_ns i64
}

fn (mut t ActivityTimer) mark_uplink_eof(now_ns i64, half_close_ns i64) {
	if t.phase == .closed_drained || t.phase == .closed_aborted {
		return
	}
	t.phase = .downlink_only
	t.deadline_ns = now_ns + half_close_ns
}

fn (mut t ActivityTimer) mark_downlink_eof(now_ns i64, half_close_ns i64) {
	if t.phase == .closed_drained || t.phase == .closed_aborted {
		return
	}
	t.phase = .uplink_only
	t.deadline_ns = now_ns + half_close_ns
}

fn (mut t ActivityTimer) drain_close() {
	if t.phase != .closed_aborted {
		t.phase = .closed_drained
	}
}

fn (mut t ActivityTimer) abort_interrupt() {
	t.phase = .closed_aborted
}

// send_outbound_http_request_fd writes header and body chunks via MultiBuffer + writev_all_fd.
fn send_outbound_http_request_fd(fd int, req_head []u8, req_body []u8) !int {
	mut pool := unsafe { global_http_bytes_pool }
	mut mb := MultiBuffer{}
	defer {
		mb.release_all(mut pool)
	}
	if req_head.len > 0 {
		mut hbuf := pool.acquire(req_head.len)
		hbuf << req_head
		mb.push_chunk(hbuf)
	}
	if req_body.len > 0 {
		mut bbuf := pool.acquire(req_body.len)
		bbuf << req_body
		mb.push_chunk(bbuf)
	}
	return writev_all_fd(fd, mb.chunks)
}

// probe_http_header_only_bounded reads a header-only response (e.g. HEAD / robots.txt check)
// using the canonical bounded header block and line readers.
fn probe_http_header_only_bounded(mut r io.Reader, deadline_ns i64, check_status_only bool) ![]string {
	if check_status_only {
		line := read_http_header_line_bounded(mut r, http_max_header_line_bytes, deadline_ns)!
		return [line]
	}
	return read_http_header_block_bounded(mut r, http_max_header_line_bytes,
		http_max_header_block_bytes, http_max_header_count, deadline_ns)
}
