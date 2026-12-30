module infra

import io
import net
import server.security
import server.wire
import sync
import sys

const outbound_pool_max_per_host = 8
const outbound_pool_max_total = 64
const outbound_pool_idle_ttl_ns = i64(60) * 1_000_000_000
const outbound_cooldown_max_hosts = 256
const outbound_max_i64 = i64(9223372036854775807)
pub const outbound_async_close_deadline_ns = i64(2) * 1_000_000_000
const outbound_async_close_max_pending = 128
const dns_policy_max_ttl_sec = i64(86400)
const dns_policy_max_entries = 1024
const robots_cache_max_entries = 256
const robots_cache_max_disallowed = 256
pub const robots_cache_ttl_ns = i64(3600) * 1_000_000_000

pub struct OutboundPoolKey {
pub:
	scheme          string
	host            string
	port            int
	tls_cert_sha256 string
	auth_scope      string
	policy_key      string
	is_own_link     bool
}

pub fn (k OutboundPoolKey) str_key() string {
	own_tag := if k.is_own_link { 'own' } else { 'ext' }
	return '${k.scheme}|${k.host}|${k.port}|${k.tls_cert_sha256}|${k.auth_scope}|${k.policy_key}|${own_tag}'
}

pub struct OutboundPoolEntry {
mut:
	key          string
	host_key     string
	last_used_ns i64
	healthy      bool = true
	is_own_link  bool
pub mut:
	conn &net.TcpConn = unsafe { nil }
}

struct AsyncCloseEntry {
mut:
	deadline_ns i64
	conn        &net.TcpConn = unsafe { nil }
}

@[heap]
pub struct AsyncCloseQueue {
mut:
	mu      sync.Mutex
	pending []AsyncCloseEntry
}

pub fn (mut q AsyncCloseQueue) enqueue(mut conn net.TcpConn, now_ns i64) {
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

pub fn (mut q AsyncCloseQueue) drain_due(now_ns i64, force_all bool) int {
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
pub struct OutboundConnPool {
pub mut:
	async_close_queue &AsyncCloseQueue = &AsyncCloseQueue{}
	max_per_host      int              = outbound_pool_max_per_host
	max_total         int              = outbound_pool_max_total
	idle_ttl_ns       i64              = outbound_pool_idle_ttl_ns
	entries           map[string][]OutboundPoolEntry
	cooldown_until    map[string]i64
	total             int
mut:
	mu sync.Mutex
}

fn backend_cooldown_key(key OutboundPoolKey) string {
	host_part := if key.host.contains(':') && !key.host.starts_with('[') {
		'[${key.host}]'
	} else {
		key.host
	}
	return '${key.scheme}://${host_part}:${key.port}'
}

fn (p &OutboundConnPool) distinct_backend_count_locked() int {
	mut seen := map[string]bool{}
	for _, list in p.entries {
		for e in list {
			if e.host_key.len > 0 {
				seen[e.host_key] = true
			}
		}
	}
	return seen.len
}

// should_trip_backend_cooldown_ex excludes client-input 4XX (e.g. 400/422) and
// caller-auth 401 from tripping shared per-backend cooldowns. HTTP 401 only
// trips cooldown during explicit operator-credential health probes.
// Missing/timeout/rate-limit (404/408/429) and 5XX still trip when pool_size > 1.
// Single-deployment pools never self-eject.
pub fn should_trip_backend_cooldown_ex(status_code int, pool_size int, is_operator_health_probe bool) bool {
	if pool_size <= 1 {
		return false
	}
	if status_code >= 500 && status_code <= 599 {
		return true
	}
	if status_code == 401 {
		return is_operator_health_probe
	}
	return status_code in [404, 408, 429]
}

// should_trip_backend_cooldown applies the default caller-traffic policy where
// caller-auth 401 responses never trip shared per-backend cooldown.
pub fn should_trip_backend_cooldown(status_code int, pool_size int) bool {
	return should_trip_backend_cooldown_ex(status_code, pool_size, false)
}

// record_backend_status_ex updates per-backend cooldown deadlines while protecting
// single-deployment pools from self-ejection and restricting 401 cooldown tripping
// to explicit operator-credential health probes.
// Passing pool_size <= 0 derives the distinct backend count from live entries.
pub fn (mut p OutboundConnPool) record_backend_status_ex(key OutboundPoolKey, status_code int, pool_size int, now_ns i64, cooldown_ns i64, is_operator_health_probe bool) bool {
	if cooldown_ns <= 0 {
		return false
	}
	hk := backend_cooldown_key(key)
	deadline := if now_ns >= 0 && cooldown_ns > outbound_max_i64 - now_ns {
		outbound_max_i64
	} else if now_ns < 0 && cooldown_ns > outbound_max_i64 {
		outbound_max_i64
	} else {
		now_ns + cooldown_ns
	}
	p.mu.@lock()
	defer {
		p.mu.unlock()
	}
	eff_pool_size := if pool_size > 0 { pool_size } else { p.distinct_backend_count_locked() }
	should_trip := if is_operator_health_probe {
		should_trip_backend_cooldown_ex(status_code, eff_pool_size, true)
	} else {
		should_trip_backend_cooldown(status_code, eff_pool_size)
	}
	if !should_trip {
		return false
	}
	if p.cooldown_until.len >= outbound_cooldown_max_hosts && hk !in p.cooldown_until {
		mut dead := []string{}
		for ck, until_ns in p.cooldown_until {
			if now_ns >= until_ns {
				dead << ck
			}
		}
		for dk in dead {
			p.cooldown_until.delete(dk)
		}
		if p.cooldown_until.len >= outbound_cooldown_max_hosts {
			mut evict_k := ''
			mut evict_ns := outbound_max_i64
			for ck, until_ns in p.cooldown_until {
				if evict_k.len == 0 || until_ns < evict_ns
					|| (until_ns == evict_ns && ck < evict_k) {
					evict_k = ck
					evict_ns = until_ns
				}
			}
			if evict_k.len > 0 {
				p.cooldown_until.delete(evict_k)
			}
		}
	}
	if prev := p.cooldown_until[hk] {
		if prev > deadline {
			return true
		}
	}
	p.cooldown_until[hk] = deadline
	return true
}

// record_backend_status updates per-backend cooldown deadlines for caller traffic
// (is_operator_health_probe = false, so caller-auth 401 never trips cooldown).
pub fn (mut p OutboundConnPool) record_backend_status(key OutboundPoolKey, status_code int, pool_size int, now_ns i64, cooldown_ns i64) bool {
	return p.record_backend_status_ex(key, status_code, pool_size, now_ns, cooldown_ns, false)
}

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
	if p.cooldown_until.len > 0 {
		mut expired_cd := []string{}
		for ck, until_ns in p.cooldown_until {
			if now_ns >= until_ns {
				expired_cd << ck
			}
		}
		for dk in expired_cd {
			p.cooldown_until.delete(dk)
		}
		if p.cooldown_until.len == 0 {
			p.cooldown_until = map[string]i64{}
		}
	}
	return evicted_conns
}

fn enqueue_evicted_conns(mut cq AsyncCloseQueue, conns []&net.TcpConn, now_ns i64) {
	if conns.len == 0 {
		return
	}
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

pub fn (mut p OutboundConnPool) close_all() {
	mut to_close := []&net.TcpConn{}
	p.mu.@lock()
	for _, list in p.entries {
		for e in list {
			if e.conn != unsafe { nil } {
				to_close << e.conn
			}
		}
	}
	p.entries = map[string][]OutboundPoolEntry{}
	p.cooldown_until = map[string]i64{}
	p.total = 0
	mut cq := p.async_close_queue
	p.mu.unlock()
	for mut c in to_close {
		close_pooled_conn_logged(mut c)
	}
	if cq != unsafe { nil } {
		cq.drain_due(0, true)
	}
}

pub fn (mut p OutboundConnPool) take_idle_conn(key OutboundPoolKey, now_ns i64) ?&net.TcpConn {
	sk := key.str_key()
	p.mu.@lock()
	evicted := p.prune_locked(now_ns)
	mut skip_cooldown := false
	if p.cooldown_until.len > 0 && p.distinct_backend_count_locked() > 1 {
		hk := backend_cooldown_key(key)
		if until_ns := p.cooldown_until[hk] {
			if now_ns < until_ns {
				skip_cooldown = true
			}
		}
	}
	mut dead_conns := []&net.TcpConn{}
	mut found := &net.TcpConn(unsafe { nil })
	if !skip_cooldown {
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
					dead_conns << e.conn
				}
			}
		}
	}
	if p.async_close_queue == unsafe { nil } {
		p.async_close_queue = &AsyncCloseQueue{}
	}
	mut cq := p.async_close_queue
	p.mu.unlock()
	for mut dead in dead_conns {
		close_pooled_conn_logged(mut dead)
	}
	enqueue_evicted_conns(mut cq, evicted, now_ns)
	if found != unsafe { nil } {
		return found
	}
	return none
}

pub fn (mut p OutboundConnPool) return_idle_conn(mut infra_st ServerInfraState, key OutboundPoolKey, mut conn net.TcpConn, now_ns i64, healthy bool) {
	if !healthy {
		mut cq := infra_st.async_close_queue
		if cq == unsafe { nil } {
			p.mu.@lock()
			if p.async_close_queue == unsafe { nil } {
				p.async_close_queue = &AsyncCloseQueue{}
			}
			cq = p.async_close_queue
			p.mu.unlock()
		}
		cq.enqueue(mut conn, now_ns)
		drained := cq.drain_due(now_ns, false)
		if drained > 0 {
			eprintln('[outbound_pool] closed_unhealthy_due=${drained}')
		}
		return
	}
	sk := key.str_key()
	hk := backend_cooldown_key(key)
	p.mu.@lock()
	mut evicted_all := p.prune_locked(now_ns)
	if p.total >= p.max_total {
		mut oldest_k := ''
		mut oldest_ns := i64(0)
		mut found_oldest := false
		for k, list in p.entries {
			if list.len > 0 && (!found_oldest || list[0].last_used_ns < oldest_ns) {
				oldest_k = k
				oldest_ns = list[0].last_used_ns
				found_oldest = true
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
	mut cq := infra_st.async_close_queue
	if cq == unsafe { nil } {
		if p.async_close_queue == unsafe { nil } {
			p.async_close_queue = &AsyncCloseQueue{}
		}
		cq = p.async_close_queue
	}
	p.mu.unlock()
	enqueue_evicted_conns(mut cq, evicted_all, now_ns)
}

// PinnedIp represents a validated outbound IP candidate for dual-stack dialing.
pub struct PinnedIp {
pub:
	ip    string
	is_v6 bool
}

// interleave_dual_stack_ips implements Happy Eyeballs candidate ordering
// (IPv6 first, alternating IPv4/IPv6 with zero dropped candidates).
pub fn interleave_dual_stack_ips(cands []PinnedIp) []PinnedIp {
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
pub struct DnsPolicyEntry {
pub:
	ips        []string
	negative   bool
	expires_ns i64
}

@[heap]
pub struct DnsPolicyCache {
mut:
	mu      sync.Mutex
	entries map[string]DnsPolicyEntry
}

pub fn (mut d DnsPolicyCache) put_record(host string, ips []string, ttl_sec i64, negative bool, now_ns i64) {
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

pub fn (mut d DnsPolicyCache) lookup(host string, now_ns i64) ?DnsPolicyEntry {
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
pub struct RobotsTxtCache {
mut:
	mu      sync.Mutex
	entries map[string]RobotsCacheEntry
}

pub fn (mut rc RobotsTxtCache) put(origin string, body string, now_ns i64) {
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
				if disallowed.len >= robots_cache_max_disallowed {
					break
				}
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

pub fn (mut rc RobotsTxtCache) is_allowed(origin string, path string, now_ns i64) bool {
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

pub struct ActivityTimer {
pub mut:
	phase       ConnActivityPhase = .conn_idle
	deadline_ns i64
}

pub fn (mut t ActivityTimer) mark_uplink_eof(now_ns i64, half_close_ns i64) {
	if t.phase == .closed_drained || t.phase == .closed_aborted {
		return
	}
	t.phase = .downlink_only
	t.deadline_ns = now_ns + half_close_ns
}

pub fn (mut t ActivityTimer) mark_downlink_eof(now_ns i64, half_close_ns i64) {
	if t.phase == .closed_drained || t.phase == .closed_aborted {
		return
	}
	t.phase = .uplink_only
	t.deadline_ns = now_ns + half_close_ns
}

pub fn (mut t ActivityTimer) drain_close() {
	if t.phase != .closed_aborted {
		t.phase = .closed_drained
	}
}

pub fn (mut t ActivityTimer) abort_interrupt() {
	t.phase = .closed_aborted
}

// send_outbound_http_request_fd writes header and body chunks via MultiBuffer + writev_all_fd.
pub fn send_outbound_http_request_fd(mut infra_st ServerInfraState, fd int, req_head []u8, req_body []u8) !int {
	mut pool := infra_st.http_bytes_pool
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
pub fn probe_http_header_only_bounded(mut r io.Reader, deadline_ns i64, check_status_only bool) ![]string {
	if check_status_only {
		line := wire.read_http_header_line_bounded(mut r, wire.http_max_header_line_bytes, deadline_ns)!
		return [line]
	}
	return wire.read_http_header_block_bounded(mut r, wire.http_max_header_line_bytes,
		wire.http_max_header_block_bytes, wire.http_max_header_count, deadline_ns)
}

// ============================================================================
// Shared SSRF / URL / IP / Policy-Manifest Helpers
// ============================================================================

pub struct IpAddr {
pub:
	is_v6 bool
	v4    [4]u8
	v6    [16]u8
	raw   string
}

pub struct IpNet {
pub:
	is_v6      bool
	v4         [4]u8
	v6         [16]u8
	prefix_len int
}

pub fn parse_strict_port(p_str string) !int {
	return sys.parse_strict_port(p_str)
}

pub fn is_obfuscated_ip_literal(host string) bool {
	return sys.is_obfuscated_ip_literal(host)
}

pub fn has_unsafe_header_or_uri_bytes(s string) bool {
	for b in s.bytes() {
		if b <= 0x20 || b >= 0x7f {
			return true
		}
	}
	return false
}

pub fn parse_ip_addr(raw_in string) !IpAddr {
	// Strip %scope zone ID if present
	clean := if idx := raw_in.index('%') { raw_in[..idx] } else { raw_in }
	if v4 := sys.inet_pton_v4(clean) {
		return IpAddr{
			is_v6: false
			v4:    v4
			raw:   clean
		}
	}
	if v6 := sys.inet_pton_v6(clean) {
		// Unwrap IPv4-mapped IPv6 (::ffff:a.b.c.d)
		mut is_v4_mapped := true
		for i in 0 .. 10 {
			if v6[i] != 0 {
				is_v4_mapped = false
				break
			}
		}
		if is_v4_mapped && v6[10] == 0xff && v6[11] == 0xff {
			mapped := [v6[12], v6[13], v6[14], v6[15]]!
			return IpAddr{
				is_v6: false
				v4:    mapped
				raw:   '${mapped[0]}.${mapped[1]}.${mapped[2]}.${mapped[3]}'
			}
		}
		return IpAddr{
			is_v6: true
			v6:    v6
			raw:   clean
		}
	}
	return error('invalid IP address: ${raw_in}')
}

pub fn parse_ip_net(cidr string) !IpNet {
	s := cidr.trim_space()
	if s.len == 0 {
		return error('empty CIDR')
	}
	slash := s.index('/') or {
		ip := parse_ip_addr(s)!
		return IpNet{
			is_v6:      ip.is_v6
			v4:         ip.v4
			v6:         ip.v6
			prefix_len: if ip.is_v6 { 128 } else { 32 }
		}
	}
	addr_part := s[..slash].trim_space()
	prefix_str := s[slash + 1..].trim_space()
	if prefix_str.len == 0 || prefix_str.len > 3 {
		return error('invalid prefix length')
	}
	for ch in prefix_str.bytes() {
		if ch < `0` || ch > `9` {
			return error('invalid prefix length')
		}
	}
	mut prefix := prefix_str.int()
	ip := parse_ip_addr(addr_part)!
	// If addr_part was an IPv4-mapped IPv6 CIDR (e.g. ::ffff:10.0.0.0/104),
	// parse_ip_addr unwrapped it to IPv4; adjust /96..128 prefix to IPv4 /0..32.
	if !ip.is_v6 && addr_part.contains(':') {
		if prefix < 96 || prefix > 128 {
			return error('prefix length out of range for IPv4-mapped IPv6 CIDR')
		}
		prefix -= 96
	}
	max_bits := if ip.is_v6 { 128 } else { 32 }
	if prefix < 0 || prefix > max_bits {
		return error('prefix length out of range')
	}
	return IpNet{
		is_v6:      ip.is_v6
		v4:         ip.v4
		v6:         ip.v6
		prefix_len: prefix
	}
}

pub fn ip_in_net(ip IpAddr, ip_net IpNet) bool {
	if ip.is_v6 != ip_net.is_v6 {
		return false
	}
	full_bytes := ip_net.prefix_len / 8
	rem_bits := ip_net.prefix_len % 8
	if !ip.is_v6 {
		for i in 0 .. full_bytes {
			if ip.v4[i] != ip_net.v4[i] {
				return false
			}
		}
		if rem_bits > 0 {
			mask := u8(0xff) << u8(8 - rem_bits)
			if (ip.v4[full_bytes] & mask) != (ip_net.v4[full_bytes] & mask) {
				return false
			}
		}
		return true
	}
	for i in 0 .. full_bytes {
		if ip.v6[i] != ip_net.v6[i] {
			return false
		}
	}
	if rem_bits > 0 {
		mask := u8(0xff) << u8(8 - rem_bits)
		if (ip.v6[full_bytes] & mask) != (ip_net.v6[full_bytes] & mask) {
			return false
		}
	}
	return true
}

fn is_ip_loopback(ip IpAddr) bool {
	if !ip.is_v6 {
		return ip.v4[0] == 127
	}
	for i in 0 .. 15 {
		if ip.v6[i] != 0 {
			return false
		}
	}
	return ip.v6[15] == 1
}

fn is_ip_unspecified(ip IpAddr) bool {
	if !ip.is_v6 {
		return ip.v4[0] == 0 && ip.v4[1] == 0 && ip.v4[2] == 0 && ip.v4[3] == 0
	}
	for i in 0 .. 16 {
		if ip.v6[i] != 0 {
			return false
		}
	}
	return true
}

fn is_ip_unconditionally_denied(ip IpAddr) bool {
	// Metadata endpoints outside link-local: cloud metadata IPv4 (100/100/100/200) and AWS IPv6 (fd00:ec2::254/128)
	if !ip.is_v6 {
		if ip.v4[0] == 100 && ip.v4[1] == 100 && ip.v4[2] == 100 && ip.v4[3] == 200 {
			return true
		}
		if is_ip_loopback(ip) {
			return false
		}
		// Unspecified 0.0.0.0/8, link-local 169.254.0.0/16, multicast 224.0.0.0/4, reserved 240.0.0.0/4
		if is_ip_unspecified(ip) || ip.v4[0] == 0 {
			return true
		}
		if ip.v4[0] == 169 && ip.v4[1] == 254 {
			return true
		}
		if ip.v4[0] >= 224 {
			return true
		}
		return false
	}
	// IPv6 fd00:ec2::254/128
	if ip.v6[0] == 0xfd && ip.v6[1] == 0x00 && ip.v6[2] == 0x0e && ip.v6[3] == 0xc2
		&& ip.v6[4] == 0 && ip.v6[5] == 0 && ip.v6[6] == 0 && ip.v6[7] == 0
		&& ip.v6[8] == 0 && ip.v6[9] == 0 && ip.v6[10] == 0 && ip.v6[11] == 0
		&& ip.v6[12] == 0 && ip.v6[13] == 0 && ip.v6[14] == 0x02 && ip.v6[15] == 0x54 {
		return true
	}
	if is_ip_loopback(ip) {
		return false
	}
	// Unspecified ::
	if is_ip_unspecified(ip) {
		return true
	}
	// Link-local fe80::/10
	if ip.v6[0] == 0xfe && (ip.v6[1] & 0xc0) == 0x80 {
		return true
	}
	// Multicast ff00::/8
	if ip.v6[0] == 0xff {
		return true
	}
	return false
}

fn is_ip_global(ip IpAddr) bool {
	if !ip.is_v6 {
		b0 := ip.v4[0]
		b1 := ip.v4[1]
		if b0 == 0 || b0 == 10 || b0 == 127 || b0 >= 224 {
			return false
		}
		// CGNAT (RFC 6598 shared address space, /10)
		if b0 == 100 && (b1 & 0xc0) == 64 {
			return false
		}
		// Link-local 169.254.0.0/16
		if b0 == 169 && b1 == 254 {
			return false
		}
		// RFC1918 172.16.0.0/12
		if b0 == 172 && b1 >= 16 && b1 <= 31 {
			return false
		}
		// RFC1918 class-C private /16
		if b0 == 192 && b1 == 168 {
			return false
		}
		// Benchmarking 198.18.0.0/15
		if b0 == 198 && (b1 == 18 || b1 == 19) {
			return false
		}
		return true
	}
	// IPv6 ULA fc00::/7
	if (ip.v6[0] & 0xfe) == 0xfc {
		return false
	}
	// IPv6 6to4 (2002::/16) and Teredo (2001:0000::/32) transition ranges can embed non-global IPv4
	if ip.v6[0] == 0x20 && ip.v6[1] == 0x02 {
		return false
	}
	if ip.v6[0] == 0x20 && ip.v6[1] == 0x01 && ip.v6[2] == 0x00 && ip.v6[3] == 0x00 {
		return false
	}
	// IPv6 documentation range 2001:db8::/32 (RFC 3849)
	if ip.v6[0] == 0x20 && ip.v6[1] == 0x01 && ip.v6[2] == 0x0d && ip.v6[3] == 0xb8 {
		return false
	}
	// Only global unicast 2000::/3 is globally routable
	return (ip.v6[0] & 0xe0) == 0x20
}

pub fn parse_allowed_nets(allowed_nets string) []IpNet {
	mut nets := []IpNet{}
	for chunk in allowed_nets.split(',') {
		c := chunk.trim_space()
		if c.len == 0 {
			continue
		}
		if ip_net := parse_ip_net(c) {
			nets << ip_net
		}
	}
	return nets
}

pub fn validate_resolved_ip(ip IpAddr, _hostname string, allowed []IpNet) ! {
	if is_ip_unconditionally_denied(ip) {
		return error('ssrf_refused: refusing to fetch internal/private address (${ip.raw})')
	}
	for ip_net in allowed {
		if ip_in_net(ip, ip_net) {
			return
		}
	}
	if !is_ip_global(ip) {
		return error('ssrf_refused: refusing to fetch non-global address (${ip.raw})')
	}
}

pub fn resolve_host_ips(hostname string) ![]string {
	resolved := sys.resolve_host_ips(hostname) or {
		return error('ssrf_refused: could not resolve host ${hostname}')
	}
	mut ips := []string{cap: resolved.len}
	for r in resolved {
		ips << r.ip
	}
	if ips.len == 0 {
		return error('ssrf_refused: no addresses resolved for ${hostname}')
	}
	return ips
}

pub fn verify_dir_sha256_manifest(dir_path string, expected_hex string) ! {
	security.verify_dir_sha256_manifest(dir_path, expected_hex)!
}
