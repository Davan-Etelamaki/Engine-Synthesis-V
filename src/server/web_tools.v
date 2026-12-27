module server

import json2
import net.http
import os
import strings
import sync
import time

#include <netdb.h>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <signal.h>

struct C.addrinfo {
	ai_flags     int
	ai_family    int
	ai_socktype  int
	ai_protocol  int
	ai_addrlen   u32
	ai_addr      &C.sockaddr
	ai_canonname &char
	ai_next      &C.addrinfo
}

struct C.sockaddr {
	sa_family u16
}

struct C.sockaddr_in {
	sin_family u16
	sin_port   u16
	sin_addr   C.in_addr
}

struct C.in_addr {
	s_addr u32
}

struct C.sockaddr_in6 {
	sin6_family   u16
	sin6_port     u16
	sin6_flowinfo u32
	sin6_addr     C.in6_addr
	sin6_scope_id u32
}

struct C.in6_addr {
	s6_addr [16]u8
}

fn C.getaddrinfo(node &char, service &char, hints &C.addrinfo, res &&C.addrinfo) int
fn C.freeaddrinfo(res &C.addrinfo)
fn C.inet_pton(af int, src &char, dst voidptr) int
fn C.kill(pid int, sig int) int

const web_search_cache_ttl_sec = i64(60)
const web_search_cache_max_entries = 256
const web_search_max_results = 5
const web_search_max_bytes = 2 * 1024 * 1024
const web_fetch_max_bytes = 1_000_000
const web_fetch_max_chars = 8_000
const web_fetch_max_redirects = 10
const web_block_visible_ceiling = 600
const web_min_readable_chars = 200
const web_search_ua = 'esv-web-search/1.0'
const web_fetch_ua = 'esv-web-fetch/1.0'

pub struct WebToolsConfig {
pub mut:
	searxng_url  string
	allowed_nets string
	obscura_bin  string
}

struct WebSearchCacheEntry {
	result    string
	stored_at i64
}

pub struct WebSearchCache {
mut:
	mu      sync.Mutex
	entries map[string]WebSearchCacheEntry
	order   []string
}

fn (mut c WebSearchCache) prune_expired_unlocked(now i64) {
	mut kept := []string{cap: c.order.len}
	for k in c.order {
		if entry := c.entries[k] {
			if now - entry.stored_at < web_search_cache_ttl_sec {
				kept << k
				continue
			}
			c.entries.delete(k)
		}
	}
	c.order = kept
}

fn (mut c WebSearchCache) get(key string) ?string {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	entry := c.entries[key] or { return none }
	now := time.now().unix()
	if now - entry.stored_at >= web_search_cache_ttl_sec {
		c.entries.delete(key)
		c.order = c.order.filter(it != key)
		return none
	}
	return entry.result
}

fn (mut c WebSearchCache) set(key string, val string) {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	now := time.now().unix()
	if key !in c.entries {
		c.prune_expired_unlocked(now)
		for c.entries.len >= web_search_cache_max_entries && c.order.len > 0 {
			evict := c.order[0]
			c.order = c.order[1..].clone()
			c.entries.delete(evict)
		}
		c.order << key
	}
	c.entries[key] = WebSearchCacheEntry{
		result:    val
		stored_at: now
	}
}

fn (mut c WebSearchCache) evict_for_pressure() int {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	before := c.entries.len
	c.entries.clear()
	c.order = []string{}
	return before
}

// ============================================================================
// Web Search (SearXNG)
// ============================================================================

fn normalize_search_queries(args_json string) []string {
	raw_any := json2.decode[json2.Any](args_json) or { return []string{} }
	if raw_any !is map[string]json2.Any {
		return []string{}
	}
	obj := raw_any.as_map()
	mut use_queries := false
	mut raw_val := json2.Any(json2.null)
	if qv := obj['query'] {
		match qv {
			json2.Null {
				use_queries = true
			}
			string {
				if qv.trim_space().len == 0 {
					use_queries = true
				} else {
					raw_val = qv
				}
			}
			else {
				raw_val = qv
			}
		}
	} else {
		use_queries = true
	}
	if use_queries {
		if qsv := obj['queries'] {
			raw_val = qsv
		} else {
			return []string{}
		}
	}

	mut items := []json2.Any{}
	match raw_val {
		[]json2.Any {
			items = raw_val.clone()
		}
		json2.Null {
			return []string{}
		}
		else {
			s := raw_val.str().trim_space()
			if s.len == 0 {
				return []string{}
			}
			items << raw_val
		}
	}

	mut out := []string{}
	for item in items {
		if item is json2.Null {
			continue
		}
		s := item.str().trim_space()
		if s.len > 0 {
			out << s
			if out.len >= 4 {
				break
			}
		}
	}
	return out
}

fn url_encode_query_component(s string) string {
	mut sb := strings.new_builder(s.len * 3)
	for b in s.bytes() {
		if (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`)
			|| b == `-` || b == `_` || b == `.` || b == `~` {
			sb.write_u8(b)
		} else if b == ` ` {
			sb.write_u8(`+`)
		} else {
			sb.write_string('%${b:02X}')
		}
	}
	return sb.str()
}

struct SearchResultItem {
	title   string
	url     string
	snippet string
}

fn searxng_effective_allowed_nets(allowed_nets string) string {
	lan_cidr := ['192', '168', '0', '0/16'].join('.')
	op_nets := '127.0.0.0/8,::1/128,10.0.0.0/8,172.16.0.0/12,${lan_cidr},fc00::/7'
	if allowed_nets.trim_space().len > 0 {
		return '${allowed_nets},${op_nets}'
	}
	return op_nets
}

fn query_searxng(searxng_url string, allowed_nets string, query string) ![]SearchResultItem {
	base := searxng_url.trim_space().trim_right('/')
	if base.len == 0 {
		return error('searxng_url is not configured')
	}
	req_url := '${base}/search?q=${url_encode_query_component(query)}&format=json'
	eff_allowed := searxng_effective_allowed_nets(allowed_nets)
	fetched := fetch_url_pinned_ex(req_url, eff_allowed, web_search_ua, web_search_max_bytes) or {
		return error('HTTP request failed: ${err}')
	}
	resp := fetched.resp
	if resp.status_code >= 400 {
		return error('HTTP Error ${resp.status_code}')
	}
	if fetched.truncated {
		return error('SearXNG response exceeded ${web_search_max_bytes} byte cap')
	}
	raw_body := resp.body
	parsed := json2.decode[json2.Any](raw_body) or {
		return error('SearXNG returned invalid JSON: ${err}')
	}
	if parsed !is map[string]json2.Any {
		return error('SearXNG returned non-object JSON')
	}
	obj := parsed.as_map()
	mut items := []SearchResultItem{}
	if res_any := obj['results'] {
		if res_any is []json2.Any {
			for r in res_any {
				if items.len >= web_search_max_results {
					break
				}
				if r !is map[string]json2.Any {
					continue
				}
				rm := r.as_map()
				title := if t := rm['title'] {
					if t is json2.Null { '' } else { t.str() }
				} else {
					''
				}
				u := if uv := rm['url'] {
					if uv is json2.Null { '' } else { uv.str() }
				} else {
					''
				}
				content := if cv := rm['content'] {
					if cv is json2.Null { '' } else { cv.str() }
				} else {
					''
				}
				snippet := if content.len > 500 {
					content[..utf8_safe_floor_idx(content, 500)]
				} else {
					content
				}
				items << SearchResultItem{
					title:   title
					url:     u
					snippet: snippet
				}
			}
		}
	}
	return items
}

fn encode_json_error(code string, msg string, extra map[string]json2.Any) string {
	mut m := map[string]json2.Any{}
	m['success'] = json2.Any(false)
	m['error_code'] = json2.Any(code)
	for k, v in extra {
		m[k] = v
	}
	m['error'] = json2.Any(msg)
	return json2.Any(m).json_str()
}

pub fn execute_web_search(args_json string, cfg WebToolsConfig, mut cache WebSearchCache) string {
	queries := normalize_search_queries(args_json)
	if queries.len == 0 {
		return encode_json_error('invalid_request', 'query is required', map[string]json2.Any{})
	}
	// Length-prefixed JSON encoding eliminates \x00 cache-key collisions.
	mut key_parts := []string{cap: queries.len + 2}
	key_parts << cfg.searxng_url
	key_parts << cfg.allowed_nets
	for q in queries {
		key_parts << q
	}
	cache_key := json2.encode(key_parts)
	if cached := cache.get(cache_key) {
		return cached
	}

	mut errors := []string{}
	mut seen := map[string]bool{}
	mut results := []json2.Any{}
	for q in queries {
		items := query_searxng(cfg.searxng_url, cfg.allowed_nets, q) or {
			errors << err.msg()
			continue
		}
		for item in items {
			if item.url.len == 0 || item.url in seen {
				continue
			}
			seen[item.url] = true
			mut rm := map[string]json2.Any{}
			rm['title'] = json2.Any(item.title)
			rm['url'] = json2.Any(item.url)
			rm['snippet'] = json2.Any(item.snippet)
			results << json2.Any(rm)
		}
	}

	if errors.len == queries.len {
		return encode_json_error('search_failed', 'search failed: ${errors[0]}', map[string]json2.Any{})
	}

	mut out := map[string]json2.Any{}
	out['success'] = json2.Any(true)
	out['query'] = json2.Any(queries[0])
	out['results'] = json2.Any(results)
	res_json := json2.Any(out).json_str()
	cache.set(cache_key, res_json)
	return res_json
}

// ============================================================================
// SSRF / Scheme / DNS-Rebinding Guard
// ============================================================================

struct IpAddr {
	is_v6 bool
	v4    [4]u8
	v6    [16]u8
	raw   string
}

struct IpNet {
	is_v6      bool
	v4         [4]u8
	v6         [16]u8
	prefix_len int
}

fn parse_ip_addr(raw_in string) !IpAddr {
	// Strip %scope zone ID if present
	clean := if idx := raw_in.index('%') { raw_in[..idx] } else { raw_in }
	mut v4 := [4]u8{}
	if C.inet_pton(C.AF_INET, clean.str, &v4[0]) == 1 {
		return IpAddr{
			is_v6: false
			v4:    v4
			raw:   clean
		}
	}
	mut v6 := [16]u8{}
	if C.inet_pton(C.AF_INET6, clean.str, &v6[0]) == 1 {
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

fn parse_ip_net(cidr string) !IpNet {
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

fn ip_in_net(ip IpAddr, net IpNet) bool {
	if ip.is_v6 != net.is_v6 {
		return false
	}
	full_bytes := net.prefix_len / 8
	rem_bits := net.prefix_len % 8
	if !ip.is_v6 {
		for i in 0 .. full_bytes {
			if ip.v4[i] != net.v4[i] {
				return false
			}
		}
		if rem_bits > 0 {
			mask := u8(0xff) << u8(8 - rem_bits)
			if (ip.v4[full_bytes] & mask) != (net.v4[full_bytes] & mask) {
				return false
			}
		}
		return true
	}
	for i in 0 .. full_bytes {
		if ip.v6[i] != net.v6[i] {
			return false
		}
	}
	if rem_bits > 0 {
		mask := u8(0xff) << u8(8 - rem_bits)
		if (ip.v6[full_bytes] & mask) != (net.v6[full_bytes] & mask) {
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

fn parse_allowed_nets(allowed_nets string) []IpNet {
	mut nets := []IpNet{}
	for chunk in allowed_nets.split(',') {
		c := chunk.trim_space()
		if c.len == 0 {
			continue
		}
		if net := parse_ip_net(c) {
			nets << net
		}
	}
	return nets
}

fn validate_resolved_ip(ip IpAddr, _hostname string, allowed []IpNet) ! {
	if is_ip_unconditionally_denied(ip) {
		return error('ssrf_refused: refusing to fetch internal/private address (${ip.raw})')
	}
	for net in allowed {
		if ip_in_net(ip, net) {
			return
		}
	}
	if !is_ip_global(ip) {
		return error('ssrf_refused: refusing to fetch non-global address (${ip.raw})')
	}
}

fn resolve_host_ips(hostname string) ![]string {
	mut hints := C.addrinfo{}
	hints.ai_family = C.AF_UNSPEC
	hints.ai_socktype = C.SOCK_STREAM
	mut res := &C.addrinfo(unsafe { nil })
	rc := C.getaddrinfo(hostname.str, unsafe { nil }, &hints, &res)
	if rc != 0 || res == unsafe { nil } {
		return error('ssrf_refused: could not resolve host ${hostname}')
	}
	defer {
		C.freeaddrinfo(res)
	}
	mut ips := []string{}
	mut cur := res
	mut buf := [64]u8{}
	for cur != unsafe { nil } {
		if cur.ai_family == C.AF_INET {
			sa := unsafe { &C.sockaddr_in(cur.ai_addr) }
			if C.inet_ntop(C.AF_INET, &sa.sin_addr, &char(&buf[0]), i32(buf.len)) != unsafe { nil } {
				ips << unsafe { cstring_to_vstring(&char(&buf[0])) }
			}
		} else if cur.ai_family == C.AF_INET6 {
			sa6 := unsafe { &C.sockaddr_in6(cur.ai_addr) }
			if C.inet_ntop(C.AF_INET6, &sa6.sin6_addr, &char(&buf[0]), i32(buf.len)) != unsafe { nil } {
				ips << unsafe { cstring_to_vstring(&char(&buf[0])) }
			}
		}
		cur = cur.ai_next
	}
	if ips.len == 0 {
		return error('ssrf_refused: no addresses resolved for ${hostname}')
	}
	return ips
}

fn extract_scheme_and_host(raw_url string) !(string, string) {
	u := raw_url.trim_space()
	scheme_end := u.index('://') or {
		return error('unsupported URL scheme (only http/https allowed)')
	}
	scheme := u[..scheme_end].to_lower()
	if scheme != 'http' && scheme != 'https' {
		return error('unsupported URL scheme: ${scheme} (only http/https allowed)')
	}
	rest := u[scheme_end + 3..]
	mut auth_end := rest.len
	for i, ch in rest.bytes() {
		if ch == `/` || ch == `?` || ch == `#` {
			auth_end = i
			break
		}
	}
	mut authority := rest[..auth_end]
	if at_idx := authority.last_index('@') {
		authority = authority[at_idx + 1..]
	}
	if authority.len == 0 {
		return error('URL has no host')
	}
	mut host := ''
	if authority.starts_with('[') {
		close_idx := authority.index(']') or { return error('invalid IPv6 host in URL') }
		host = authority[1..close_idx]
	} else if colon_idx := authority.last_index(':') {
		host = authority[..colon_idx]
	} else {
		host = authority
	}
	host = host.trim_space()
	if host.len == 0 {
		return error('URL has no host')
	}
	return scheme, host
}

pub fn validate_fetch_url(raw_url string, allowed_nets string) !string {
	norm_url := unwrap_and_normalize_fetch_url(raw_url)!
	_, host := extract_scheme_and_host(norm_url)!
	ips := resolve_host_ips_cached(host)!
	allowed := parse_allowed_nets(allowed_nets)
	for ip_str in ips {
		ip := parse_ip_addr(ip_str) or {
			return error('ssrf_refused: invalid resolved address (${ip_str})')
		}
		validate_resolved_ip(ip, host, allowed)!
	}
	return host
}

// ============================================================================
// HTML Entity Decoding & Block-Page Detection
// ============================================================================

fn decode_html_entities(s string) string {
	mut sb := strings.new_builder(s.len)
	mut i := 0
	for i < s.len {
		if s[i] == `&` {
			if semi := s.index_after(';', i + 1) {
				if semi - i <= 12 {
					ent := s[i + 1..semi]
					if ent == 'amp' {
						sb.write_u8(`&`)
						i = semi + 1
						continue
					} else if ent == 'lt' {
						sb.write_u8(`<`)
						i = semi + 1
						continue
					} else if ent == 'gt' {
						sb.write_u8(`>`)
						i = semi + 1
						continue
					} else if ent == 'quot' {
						sb.write_u8(`"`)
						i = semi + 1
						continue
					} else if ent == 'apos' || ent == '#39' {
						sb.write_u8(`'`)
						i = semi + 1
						continue
					} else if ent == 'nbsp' {
						sb.write_u8(` `)
						i = semi + 1
						continue
					} else if ent.starts_with('#x') || ent.starts_with('#X') {
						hex_part := ent[2..]
						if hex_part.len > 0 {
							code := ('0x' + hex_part).int()
							if code > 0 && code <= 0x10ffff {
								sb.write_string(rune(code).str())
								i = semi + 1
								continue
							}
						}
					} else if ent.starts_with('#') && ent.len > 1 {
						code := ent[1..].int()
						if code > 0 && code <= 0x10ffff {
							sb.write_string(rune(code).str())
							i = semi + 1
							continue
						}
					}
				}
			}
		}
		sb.write_u8(s[i])
		i++
	}
	return sb.str()
}

fn collapse_whitespace(s string) string {
	mut sb := strings.new_builder(s.len)
	mut in_ws := true
	for b in s.bytes() {
		if b == ` ` || b == `\t` || b == `\n` || b == `\r` || b == `\f` || b == `\v` {
			if !in_ws {
				sb.write_u8(` `)
				in_ws = true
			}
		} else {
			sb.write_u8(b)
			in_ws = false
		}
	}
	res := sb.str()
	return res.trim_space()
}

fn extract_page_title(raw string) string {
	lower := raw.to_lower()
	start := lower.index('<title') or { return '' }
	gt := lower.index_after('>', start) or { return '' }
	end := lower.index_after('</title>', gt + 1) or { return '' }
	return collapse_whitespace(decode_html_entities(raw[gt + 1..end])).to_lower()
}

const challenge_title_patterns = [
	'just a moment',
	'attention required',
	'you have been blocked',
	'access denied',
	'access restricted',
	'access to this page has been denied',
	'pardon our interruption',
	'unusual traffic',
	'verify you are human',
	'are you a human',
	'are you a robot',
	'not a robot',
	'please enable javascript and cookies',
	'bot or automated tool',
	'request blocked',
	'security check',
]

const challenge_structure_markers = [
	'/cdn-cgi/challenge-platform/',
	'window._cf_chl_opt',
	'cf_chl_opt',
	'cf-chl-widget',
	'cf-turnstile',
	'challenges.cloudflare.com/turnstile',
	'px-captcha',
	'perimeterx',
	'_pxhd',
	'datadome',
	'hcaptcha.com',
	'recaptcha/api.js',
]

const challenge_phrases = [
	'just a moment',
	'verify you are',
	'are you a human',
	'not a robot',
	'unusual traffic',
	'enable javascript',
	'enable js and',
	'continue shopping',
	'enter the characters',
	'type the characters',
	'access denied',
	'access restricted',
	'request blocked',
	'security check',
	'temporarily unavailable',
]

pub fn detect_fetch_block(status int, headers map[string]string, raw_html string, visible_text string) (bool, string, string) {
	// 1. cf-mitigated header (case-insensitive)
	for k, v in headers {
		if k.to_lower() == 'cf-mitigated' && v.trim_space().len > 0 {
			return true, 'cloudflare_challenge', 'cf-mitigated: ${v.trim_space()}'
		}
	}

	// 2. Decisive <title> patterns
	title := extract_page_title(raw_html)
	if title.len > 0 {
		for pat in challenge_title_patterns {
			if title.contains(pat) {
				return true, 'challenge_page', "title='${title}'"
			}
		}
	}

	// 3. HTTP 401 / 403 / 429
	if status == 401 {
		return true, 'http_401_auth_required', 'HTTP 401'
	}
	if status == 403 {
		return true, 'http_403_forbidden', 'HTTP 403'
	}
	if status == 429 {
		return true, 'http_429_rate_limited', 'HTTP 429'
	}

	// 4. Structural markers or challenge phrases
	raw_lower := raw_html.to_lower()
	text_lower := visible_text.to_lower()
	mut has_marker := false
	for m in challenge_structure_markers {
		if raw_lower.contains(m) {
			has_marker = true
			break
		}
	}
	if !has_marker {
		for p in challenge_phrases {
			if text_lower.contains(p) {
				has_marker = true
				break
			}
		}
	}
	if !has_marker {
		return false, '', ''
	}
	if visible_text.len < web_block_visible_ceiling {
		return true, 'challenge_shell', 'HTTP ${status}, ${visible_text.len} readable chars'
	}
	if status >= 500 {
		return true, 'challenge_shell', 'HTTP ${status} with challenge markers'
	}
	return false, '', ''
}

// ============================================================================
// Web Fetch + Headless Render Ladder (Obscura)
// ============================================================================

fn resolve_obscura_bin(cfg WebToolsConfig) string {
	if cfg.obscura_bin.trim_space().len > 0 {
		p := cfg.obscura_bin.trim_space()
		if os.is_executable(p) {
			return p
		}
	}
	if found := os.find_abs_path_of_executable('obscura') {
		if found.len > 0 && os.is_executable(found) {
			return found
		}
	}
	home := os.getenv('HOME')
	if home.len > 0 {
		local_bin := os.join_path(home, '.local', 'bin', 'obscura')
		if os.is_executable(local_bin) {
			return local_bin
		}
	}
	opt_bin := '/opt/obscura/obscura'
	if os.is_executable(opt_bin) {
		return opt_bin
	}
	return ''
}

struct ObscuraRenderResult {
	code   int
	stdout string
}

const obscura_max_timeout_s = 30

fn wait_obscura_proc(mut p os.Process, ch chan ObscuraRenderResult) {
	stdout := p.stdout_slurp()
	p.wait()
	code := p.code
	p.close()
	ch <- ObscuraRenderResult{
		code:   code
		stdout: stdout
	}
}

fn render_with_obscura(url string, cfg WebToolsConfig) ?string {
	// Require explicit opt-in and non-empty allowed_nets plus URL/SSRF validation
	// before invoking the headless renderer.
	if os.getenv('ESV_ENABLE_OBSCURA').trim_space() != '1' {
		return none
	}
	if cfg.allowed_nets.trim_space().len == 0 {
		return none
	}
	validate_fetch_url(url, cfg.allowed_nets) or { return none }
	binp := resolve_obscura_bin(cfg)
	if binp.len == 0 {
		return none
	}
	tmp_home := os.join_path(os.temp_dir(), 'obscura-${os.getpid()}-${time.now().unix_nano()}')
	os.mkdir_all(tmp_home) or { return none }
	os.chmod(tmp_home, 0o700) or {
		eprintln('[web_tools] warning: chmod(0o700) failed on obscura tmp_home: ${err}')
	}
	defer {
		os.rmdir_all(tmp_home) or {}
	}
	mut p := os.new_process(binp)
	p.set_args(['fetch', url, '--dump', 'markdown', '--timeout', '${obscura_max_timeout_s}'])
	p.set_environment({
		'PATH':   '/usr/local/bin:/usr/bin:/bin'
		'LANG':   'C.UTF-8'
		'LC_ALL': 'C.UTF-8'
		'HOME':   tmp_home
	})
	p.set_redirect_stdio()
	p.use_pgroup = true
	p.run()
	pid := p.pid
	ch := chan ObscuraRenderResult{cap: 1}
	spawn wait_obscura_proc(mut p, ch)
	mut res := ObscuraRenderResult{
		code: -1
	}
	mut finished := false
	select {
		r := <-ch {
			res = r
			finished = true
		}
		obscura_max_timeout_s * time.second {
			if pid > 0 {
				if C.kill(-pid, 9) != 0 {
					C.kill(pid, 9)
				}
			}
			finished = false
		}
	}
	if finished && res.code == 0 {
		trimmed := res.stdout.trim_space()
		if trimmed.len > 0 {
			return trimmed
		}
	}
	return none
}

pub fn execute_web_fetch(args_json string, cfg WebToolsConfig) string {
	raw_any := json2.decode[json2.Any](args_json) or {
		return encode_json_error('invalid_request', 'url is required', map[string]json2.Any{})
	}
	if raw_any !is map[string]json2.Any {
		return encode_json_error('invalid_request', 'url is required', map[string]json2.Any{})
	}
	obj := raw_any.as_map()
	raw_url := if uv := obj['url'] {
		if uv is json2.Null { '' } else { uv.str().trim_space() }
	} else {
		''
	}
	if raw_url.len == 0 {
		return encode_json_error('invalid_request', 'url is required', map[string]json2.Any{})
	}
	url := unwrap_and_normalize_fetch_url(raw_url) or {
		msg := err.msg()
		code := if msg.starts_with('ssrf_refused:') { 'ssrf_refused' } else { 'fetch_failed' }
		return encode_json_error(code, 'fetch refused: ${msg}', {
			'url': json2.Any(redact_url_for_log(raw_url))
		})
	}
	mut cancel_state := new_fetch_cancel_state()
	check_robots_for_fetch(url, cfg, cancel_state) or {
		_ = cancel_state.cancel_if_pending()
		msg := err.msg()
		if msg.starts_with('ssrf_refused:') {
			return encode_json_error('ssrf_refused', 'fetch refused: ${msg}', {
				'url': json2.Any(redact_url_for_log(url))
			})
		}
		if msg.starts_with('robots_disallowed:') {
			return encode_json_error('robots_disallowed', msg, {
				'url': json2.Any(redact_url_for_log(url))
			})
		}
	}

	mut cur_url := url
	mut resp := http.Response{}
	mut fetch_truncated := false
	mut got_final := false
	mut active_token := FetchWriterToken{}
	for _ in 0 .. web_fetch_max_redirects + 1 {
		if cancel_state.is_cancelled() {
			return encode_json_error('fetch_cancelled', 'fetch cancelled', {
				'url': json2.Any(redact_url_for_log(url))
			})
		}
		active_token = cancel_state.begin_attempt()
		fetched := fetch_url_pinned_ex(cur_url, cfg.allowed_nets, web_fetch_ua, web_fetch_max_bytes) or {
			_ = cancel_state.cancel_if_pending()
			msg := err.msg()
			if msg.starts_with('ssrf_refused:') {
				return encode_json_error('ssrf_refused', 'fetch refused: ${msg}', {
					'url': json2.Any(redact_url_for_log(url))
				})
			}
			return encode_json_error('fetch_failed', 'fetch failed: ${msg}', {
				'url': json2.Any(redact_url_for_log(url))
			})
		}
		resp = fetched.resp
		fetch_truncated = fetched.truncated
		if resp.status_code in [301, 302, 303, 307, 308] {
			loc := header_get_opt(resp.header, .location)
			if loc.trim_space().len == 0 {
				got_final = true
				break
			}
			next_url := resolve_redirect_url(cur_url, loc)
			if cur_url.to_lower().starts_with('https://') && next_url.to_lower().starts_with('http://') {
				_ = cancel_state.cancel_if_pending()
				return encode_json_error('ssrf_refused', 'fetch refused: HTTPS to HTTP redirect downgrade blocked', {
					'url': json2.Any(redact_url_for_log(url))
				})
			}
			check_robots_for_fetch(next_url, cfg, cancel_state) or {
				_ = cancel_state.cancel_if_pending()
				rmsg := err.msg()
				rc := if rmsg.starts_with('ssrf_refused:') { 'ssrf_refused' } else { 'robots_disallowed' }
				return encode_json_error(rc, rmsg, {
					'url': json2.Any(redact_url_for_log(url))
				})
			}
			cur_url = next_url
			continue
		}
		got_final = true
		break
	}
	safe_url := redact_url_for_log(url)
	if !got_final || active_token.is_stale() || !active_token.try_commit()
		|| cancel_state.current_state() != fetch_cancel_committed {
		_ = cancel_state.cancel_if_pending()
		return encode_json_error('fetch_failed', 'fetch failed: too many redirects', {
			'url': json2.Any(safe_url)
		})
	}

	mut hdr_map := map[string]string{}
	for k in resp.header.keys() {
		if v := resp.header.get_custom(k) {
			hdr_map[k.to_lower()] = v
		}
	}
	ct := header_get_opt(resp.header, .content_type)
	truncated_bytes := fetch_truncated || resp.body.len > web_fetch_max_bytes
	raw := if resp.body.len > web_fetch_max_bytes {
		resp.body[..utf8_safe_floor_idx(resp.body, web_fetch_max_bytes)]
	} else {
		resp.body
	}
	is_html := ct.to_lower().contains('html')
	mut text := if is_html { html_to_markdown_synth(raw) } else { raw.trim_space() }

	is_blocked, block_reason, block_detail := detect_fetch_block(resp.status_code, hdr_map,
		raw, text)
	if is_blocked {
		return encode_json_error('blocked', 'origin returned an anti-bot interstitial instead of the page (${block_detail}) — the content was NOT retrieved, do not summarize it',
			{
				'block_reason': json2.Any(block_reason)
				'http_status':  json2.Any(resp.status_code)
				'url':          json2.Any(safe_url)
			})
	}
	if resp.status_code >= 400 {
		return encode_json_error('fetch_failed', 'fetch failed: HTTP Error ${resp.status_code}',
			{
				'url': json2.Any(safe_url)
			})
	}

	has_script := raw.to_lower().contains('<script')
	mut rendered := false
	if is_html && has_script && text.len < web_min_readable_chars {
		if md := render_with_obscura(cur_url, cfg) {
			if md.len > text.len {
				text = md
				rendered = true
			}
		}
	}

	if is_html && has_script && text.len < web_min_readable_chars {
		suffix := if rendered { ' after rendering' } else { ' (renderer unavailable or failed)' }
		return encode_json_error('empty_response', 'no readable content: HTML response yielded ${text.len} readable chars${suffix} — nothing to read, the content was NOT retrieved',
			{
				'url': json2.Any(safe_url)
			})
	}

	truncated_chars := text.len > web_fetch_max_chars
	if truncated_chars {
		text = text[..utf8_safe_floor_idx(text, web_fetch_max_chars)]
	}
	if truncated_bytes || truncated_chars {
		text += '\n\n[content truncated]'
	}

	mut out := map[string]json2.Any{}
	out['success'] = json2.Any(true)
	out['url'] = json2.Any(safe_url)
	out['content'] = json2.Any(text)
	return json2.Any(out).json_str()
}

// ============================================================================
// Datetime Tool
// ============================================================================

pub fn execute_get_current_datetime() string {
	tz := os.getenv_opt('TZ') or { 'UTC' }
	tz_name := if tz.trim_space().len > 0 { tz.trim_space() } else { 'UTC' }
	now_utc := time.utc()
	now_local := time.now()
	utc_iso := '${now_utc.year:04d}-${now_utc.month:02d}-${now_utc.day:02d}T${now_utc.hour:02d}:${now_utc.minute:02d}:${now_utc.second:02d}+00:00'
	local_iso := '${now_local.year:04d}-${now_local.month:02d}-${now_local.day:02d}T${now_local.hour:02d}:${now_local.minute:02d}:${now_local.second:02d}'
	mut out := map[string]json2.Any{}
	out['success'] = json2.Any(true)
	out['utc'] = json2.Any(utc_iso)
	out['local'] = json2.Any(local_iso)
	out['timezone'] = json2.Any(tz_name)
	out['day_of_week'] = json2.Any(now_local.long_weekday_str())
	out['unix_timestamp'] = json2.Any(now_utc.unix())
	return json2.Any(out).json_str()
}

// ============================================================================
// Tool Auto-Injection (web_search, web_fetch, get_current_datetime)
// ============================================================================

const native_dead_search_types = [
	'web_search',
	'web_search_preview',
	'web_search_2025_08_26',
	'web_search_preview_2025_03_11',
	'url_context',
	'urlcontext',
]

const web_search_exact_names = [
	'search',
	'web_search',
	'websearch',
	'search_web',
	'litellm_web_search',
]

const web_search_substrings = [
	'web_search',
	'websearch',
	'search_web',
	'google_search',
	'brave_search',
	'tavily',
	'bing_search',
	'perplexity',
	'serp_search',
	'duckduckgo',
	'searxng',
	'internet_search',
	'search_internet',
]

const web_fetch_exact_names = [
	'web_fetch',
	'fetch_url',
	'fetch',
	'url_fetch',
]

const web_fetch_substrings = [
	'web_fetch',
	'fetch_url',
	'url_fetch',
]

const datetime_exact_names = [
	'get_current_datetime',
	'current_datetime',
	'get_current_time',
	'current_time',
	'datetime',
	'now',
]

fn extract_tool_name(tool json2.Any) string {
	if tool !is map[string]json2.Any {
		return ''
	}
	m := tool.as_map()
	if fn_any := m['function'] {
		if fn_any is map[string]json2.Any {
			fm := fn_any.as_map()
			if nv := fm['name'] {
				if nv !is json2.Null {
					s := nv.str().trim_space()
					if s.len > 0 {
						return s
					}
				}
			}
		}
	}
	if nv := m['name'] {
		if nv !is json2.Null {
			return nv.str().trim_space()
		}
	}
	return ''
}

fn is_dead_native_search_tool(tool json2.Any) bool {
	if tool !is map[string]json2.Any {
		return false
	}
	m := tool.as_map()
	if tv := m['type'] {
		if tv !is json2.Null {
			t := tv.str().trim_space().to_lower()
			if t in native_dead_search_types || t.starts_with('web_search_2025') {
				return true
			}
		}
	}
	name := extract_tool_name(tool).to_lower()
	if name == 'litellm_web_search' {
		return true
	}
	return false
}

fn has_functional_tool_name(tools []json2.Any, exact []string, substrings []string) bool {
	for tool in tools {
		if is_dead_native_search_tool(tool) {
			continue
		}
		name := extract_tool_name(tool).to_lower()
		if name.len == 0 || name == 'litellm_web_search' {
			continue
		}
		if name in exact {
			return true
		}
		for sub in substrings {
			if name.contains(sub) {
				return true
			}
		}
	}
	return false
}

fn build_tool_def(name string, description string, params json2.Any, call_type string) json2.Any {
	ct := call_type.trim_space().to_lower()
	if ct == 'anthropic' {
		mut m := map[string]json2.Any{}
		m['name'] = json2.Any(name)
		m['description'] = json2.Any(description)
		m['input_schema'] = params
		return json2.Any(m)
	}
	if ct == 'responses' || ct == 'aresponses' {
		mut m := map[string]json2.Any{}
		m['type'] = json2.Any('function')
		m['name'] = json2.Any(name)
		m['description'] = json2.Any(description)
		m['parameters'] = params
		return json2.Any(m)
	}
	mut fn_obj := map[string]json2.Any{}
	fn_obj['name'] = json2.Any(name)
	fn_obj['description'] = json2.Any(description)
	fn_obj['parameters'] = params
	mut outer := map[string]json2.Any{}
	outer['type'] = json2.Any('function')
	outer['function'] = json2.Any(fn_obj)
	return json2.Any(outer)
}

fn web_search_params_schema() json2.Any {
	mut q_prop := map[string]json2.Any{}
	q_prop['type'] = json2.Any('string')
	q_prop['description'] = json2.Any('The search query to execute')
	mut props := map[string]json2.Any{}
	props['query'] = json2.Any(q_prop)
	mut schema := map[string]json2.Any{}
	schema['type'] = json2.Any('object')
	schema['properties'] = json2.Any(props)
	schema['required'] = json2.Any([json2.Any('query')])
	return json2.Any(schema)
}

fn web_fetch_params_schema() json2.Any {
	mut u_prop := map[string]json2.Any{}
	u_prop['type'] = json2.Any('string')
	u_prop['description'] = json2.Any('The URL to fetch')
	mut props := map[string]json2.Any{}
	props['url'] = json2.Any(u_prop)
	mut schema := map[string]json2.Any{}
	schema['type'] = json2.Any('object')
	schema['properties'] = json2.Any(props)
	schema['required'] = json2.Any([json2.Any('url')])
	return json2.Any(schema)
}

fn datetime_params_schema() json2.Any {
	mut schema := map[string]json2.Any{}
	schema['type'] = json2.Any('object')
	schema['properties'] = json2.Any(map[string]json2.Any{})
	return json2.Any(schema)
}

const web_search_tool_desc = 'Search the web for information. Use this when you need current information or answers to questions that require up-to-date data.'
const web_fetch_tool_desc = 'Fetch the contents of a specific web page URL. Use this to read the full content of a page, e.g. one found via web_search.'

fn canonical_web_tool_schema_entries(include_search bool, include_fetch bool) []string {
	mut entries := []string{}
	if include_search {
		entries << build_tool_def('web_search', web_search_tool_desc, web_search_params_schema(),
			'openai').json_str()
	}
	if include_fetch {
		entries << build_tool_def('web_fetch', web_fetch_tool_desc, web_fetch_params_schema(),
			'openai').json_str()
	}
	return entries
}

pub fn inject_web_and_datetime_tools(mut tools []json2.Any, call_type string) {
	// Strip dead native/hosted search types
	mut filtered := []json2.Any{cap: tools.len + 3}
	for t in tools {
		if !is_dead_native_search_tool(t) {
			filtered << t
		}
	}

	if !has_functional_tool_name(filtered, web_search_exact_names, web_search_substrings) {
		filtered << build_tool_def('web_search', web_search_tool_desc, web_search_params_schema(),
			call_type)
	}
	if !has_functional_tool_name(filtered, web_fetch_exact_names, web_fetch_substrings) {
		filtered << build_tool_def('web_fetch', web_fetch_tool_desc, web_fetch_params_schema(),
			call_type)
	}
	if !has_functional_tool_name(filtered, datetime_exact_names, []string{}) {
		filtered << build_tool_def('get_current_datetime', "Get the current real-world date and time. Use this whenever you need to know today's date, the current time, or the day of the week — never guess or rely on a date mentioned earlier in the conversation, since it may be stale or inaccurate.",
			datetime_params_schema(), call_type)
	}
	tools = filtered.clone()
}
