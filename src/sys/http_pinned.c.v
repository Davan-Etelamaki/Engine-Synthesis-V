module sys

import crypto.sha256
import io
import net
import net.ssl
import strings
import time

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

struct C.addrinfo {
	ai_flags     int
	ai_family    int
	ai_socktype  int
	ai_protocol  int
	ai_addrlen   u32
	ai_addr      voidptr
	ai_canonname &char
	ai_next      &C.addrinfo
}

@[nonnull: 'src, dst']
@[noescape: 'src, dst']
fn C.inet_pton(af i32, src &char, dst voidptr) i32

@[nonnull: 'node, hints, res']
@[noescape: 'node, service, hints, res']
fn C.getaddrinfo(node &char, service &char, hints &C.addrinfo, res &&C.addrinfo) i32

fn C.freeaddrinfo(res &C.addrinfo)

@[nonnull: 'sa, host']
@[noescape: 'sa, host, serv']
fn C.getnameinfo(sa voidptr, salen u32, host &char, hostlen u32, serv &char, servlen u32, flags i32) i32

fn C.socket(domain i32, typ i32, protocol i32) i32

@[nonnull: 'addr']
@[noescape: 'addr']
fn C.connect(sockfd i32, addr voidptr, addrlen u32) i32

@[nonnull: 'optval, optlen']
@[noescape: 'optval, optlen']
fn C.getsockopt(sockfd i32, level i32, optname i32, optval voidptr, optlen &u32) i32

// has_control_or_unsafe_url_bytes_swar scans 8 bytes per word for any control,
// whitespace, DEL, or non-ASCII byte (b <= 0x20 || b >= 0x7f) without heap allocs.
pub fn has_control_or_unsafe_url_bytes_swar(s string) bool {
	hi_mask := u64(0x8080808080808080)
	lo_sub := u64(0x2121212121212121)
	del_add := u64(0x0101010101010101)
	n := s.len
	mut i := 0
	for i + 8 <= n {
		w := unsafe {
			u64(s.str[i]) | (u64(s.str[i + 1]) << 8) | (u64(s.str[i + 2]) << 16) | (u64(s.str[i + 3]) << 24) | (u64(s.str[i + 4]) << 32) | (u64(s.str[i + 5]) << 40) | (u64(s.str[i + 6]) << 48) | (u64(s.str[i + 7]) << 56)
		}
		if (w & hi_mask) != 0 {
			return true
		}
		if ((w - lo_sub) & (~w) & hi_mask) != 0 {
			return true
		}
		if ((w + del_add) & (~w) & hi_mask) != 0 {
			return true
		}
		i += 8
	}
	for i < n {
		b := s[i]
		if b <= 0x20 || b >= 0x7f {
			return true
		}
		i++
	}
	return false
}

// redact_url_for_log returns only `origin#hhh` (12-bit SHA-256 digest) so raw paths,
// queries, fragments, or embedded credentials are never emitted to logs or errors.
pub fn redact_url_for_log(raw_url string) string {
	digest := sha256.sum(raw_url.bytes())
	tag12 := (u16(digest[0]) << 4) | u16(digest[1] >> 4)
	trimmed := raw_url.trim_space()
	se := trimmed.index('://') or { return 'invalid_url#${tag12:03x}' }
	scheme := trimmed[..se].to_lower()
	rest := trimmed[se + 3..]
	mut auth_end := rest.len
	for i := 0; i < rest.len; i++ {
		if rest[i] == `/` || rest[i] == `?` || rest[i] == `#` {
			auth_end = i
			break
		}
	}
	mut auth := rest[..auth_end]
	if at_i := auth.last_index('@') {
		auth = auth[at_i + 1..]
	}
	if auth.len == 0 || has_control_or_unsafe_url_bytes_swar(auth) {
		return '${scheme}://invalid#${tag12:03x}'
	}
	return '${scheme}://${auth}#${tag12:03x}'
}

pub struct OutboundUrlParts {
pub:
	scheme      string
	host        string
	port        int
	host_header string
	request_uri string
}

struct OutboundPinnedTarget {
	scheme      string
	host        string
	port        int
	host_header string
	request_uri string
	pinned_ip   string
	is_v6       bool
}

pub struct OutboundPinnedPostOptions {
pub:
	timeout        time.Duration = 10 * time.second
	max_resp_bytes int           = 1024 * 1024
	allow_loopback bool
}

pub struct PinnedHttpResponse {
pub:
	status_code int
	body        string
	truncated   bool
}

fn is_private_or_reserved_ipv4(a u8, b u8, c u8, d u8) bool {
	if is_unconditionally_denied_ipv4(a, b, c, d) {
		return true
	}
	if a == 10 {
		return true
	}
	if a == 100 && b >= 64 && b <= 127 {
		return true
	}
	if a == 127 {
		return true
	}
	if a == 169 && b == 254 {
		return true
	}
	if a == 172 && b >= 16 && b <= 31 {
		return true
	}
	if a == 192 && b == 0 && (c == 0 || c == 2) {
		return true
	}
	if a == 192 && b == 168 {
		return true
	}
	if a == 198 && (b == 18 || b == 19) {
		return true
	}
	if (a == 198 && b == 51 && c == 100) || (a == 203 && b == 0 && c == 113) {
		return true
	}
	if a >= 224 {
		return true
	}
	return false
}

fn is_v4_translated_prefix(bytes [16]u8) bool {
	return bytes[0] == 0 && bytes[1] == 0 && bytes[2] == 0 && bytes[3] == 0 && bytes[4] == 0
		&& bytes[5] == 0 && bytes[6] == 0 && bytes[7] == 0 && bytes[8] == 0xFF
		&& bytes[9] == 0xFF && bytes[10] == 0 && bytes[11] == 0
}

fn is_zero_range(b [16]u8, start int, end int) bool {
	for i := start; i < end; i++ {
		if b[i] != 0 {
			return false
		}
	}
	return true
}

fn is_unconditionally_denied_ipv4(a u8, b u8, c u8, d u8) bool {
	// Unspecified, multicast/reserved, link-local (incl. 169.254.169.254, 169.254.170.23,
	// 169.254.42.42), Alibaba metadata, Azure WireServer, and OCI Classic metadata.
	return a == 0 || a >= 224 || (a == 169 && b == 254)
		|| (a == 100 && b == 100 && c == 100 && d == 200)
		|| (a == 168 && b == 63 && c == 129 && d == 16)
		|| (a == 192 && b == 0 && c == 0 && d == 192)
}

fn is_unconditionally_denied_meta_ipv6(b [16]u8) bool {
	if b[0] != 0xfd {
		return false
	}
	// fd00:ec2::254, fd00:ec2::23, fd20:ce::254, fd00:42::42
	if b[1] == 0x00 && b[2] == 0x0e && b[3] == 0xc2 && is_zero_range(b, 4, 14) {
		return (b[14] == 0x02 && b[15] == 0x54) || (b[14] == 0x00 && b[15] == 0x23)
	}
	if b[1] == 0x20 && b[2] == 0x00 && b[3] == 0xce && is_zero_range(b, 4, 14) {
		return b[14] == 0x02 && b[15] == 0x54
	}
	return b[1] == 0x00 && b[2] == 0x00 && b[3] == 0x42 && is_zero_range(b, 4, 15) && b[15] == 0x42
}

fn is_isatap_ipv6(b [16]u8) bool {
	// RFC 5214 section 6.1: IID bytes[8..11] = 0000:5efe with u/g bits masked in byte 8.
	return (b[8] & 0xfc) == 0x00 && b[9] == 0x00 && b[10] == 0x5e && b[11] == 0xfe
}

fn check_ipv4_rule(a u8, b u8, c u8, d u8, deny_private bool) bool {
	return if deny_private {
		is_private_or_reserved_ipv4(a, b, c, d)
	} else {
		is_unconditionally_denied_ipv4(a, b, c, d)
	}
}

fn is_nat64_rfc6052_hit(b [16]u8, deny_private bool) bool {
	if !(b[0] == 0x00 && b[1] == 0x64 && b[2] == 0xff && b[3] == 0x9b) {
		return false
	}
	// RFC 6052 WKP 64:ff9b::/96.
	if is_zero_range(b, 4, 12) {
		return check_ipv4_rule(b[12], b[13], b[14], b[15], deny_private)
	}
	// RFC 8215 local-use 64:ff9b:1::/48.
	if b[4] == 0x00 && b[5] == 0x01 {
		return true
	}
	// RFC 6052 section 2.2 offsets /32, /40, /48, /56, /64 (skipping reserved byte 8 for /40../64).
	if is_zero_range(b, 8, 16) {
		return check_ipv4_rule(b[4], b[5], b[6], b[7], deny_private)
	}
	if b[4] == 0 && b[8] == 0 && is_zero_range(b, 10, 16) {
		return check_ipv4_rule(b[5], b[6], b[7], b[9], deny_private)
	}
	if is_zero_range(b, 4, 6) && b[8] == 0 && is_zero_range(b, 11, 16) {
		return check_ipv4_rule(b[6], b[7], b[9], b[10], deny_private)
	}
	if is_zero_range(b, 4, 7) && b[8] == 0 && is_zero_range(b, 12, 16) {
		return check_ipv4_rule(b[7], b[9], b[10], b[11], deny_private)
	}
	if is_zero_range(b, 4, 9) && is_zero_range(b, 13, 16) {
		return check_ipv4_rule(b[9], b[10], b[11], b[12], deny_private)
	}
	// Non-canonical 64:ff9b::/32 (outside /96 and RFC 8215 /48): conservatively check all 6 RFC 6052 offsets (incl. /96).
	return check_ipv4_rule(b[4], b[5], b[6], b[7], deny_private)
		|| check_ipv4_rule(b[5], b[6], b[7], b[9], deny_private)
		|| check_ipv4_rule(b[6], b[7], b[9], b[10], deny_private)
		|| check_ipv4_rule(b[7], b[9], b[10], b[11], deny_private)
		|| check_ipv4_rule(b[9], b[10], b[11], b[12], deny_private)
		|| check_ipv4_rule(b[12], b[13], b[14], b[15], deny_private)
}

fn check_ipv6_rule(b [16]u8, deny_private bool) bool {
	if is_zero_range(b, 0, 16) {
		return true
	}
	if is_zero_range(b, 0, 15) && b[15] == 1 {
		return deny_private
	}
	if is_zero_range(b, 0, 10) && ((b[10] == 0xff && b[11] == 0xff)
		|| (b[10] == 0 && b[11] == 0)) {
		return check_ipv4_rule(b[12], b[13], b[14], b[15], deny_private)
	}
	// RFC 2765 IPv4-translated prefix ::ffff:0:0:0/96.
	if is_v4_translated_prefix(b) {
		return check_ipv4_rule(b[12], b[13], b[14], b[15], deny_private)
	}
	if is_isatap_ipv6(b) && check_ipv4_rule(b[12], b[13], b[14], b[15], deny_private) {
		return true
	}
	if is_nat64_rfc6052_hit(b, deny_private) {
		return true
	}
	// 6to4 prefix 2002::/16 embeds IPv4 in bytes[2..5].
	if b[0] == 0x20 && b[1] == 0x02 {
		return check_ipv4_rule(b[2], b[3], b[4], b[5], deny_private)
	}
	// Teredo 2001:0000::/32 embeds inverted IPv4 client address in bytes[12..15].
	if b[0] == 0x20 && b[1] == 0x01 && b[2] == 0x00 && b[3] == 0x00 {
		return check_ipv4_rule(b[12] ^ 0xff, b[13] ^ 0xff, b[14] ^ 0xff, b[15] ^ 0xff, deny_private)
	}
	if is_unconditionally_denied_meta_ipv6(b) {
		return true
	}
	if deny_private && ((b[0] == 0x20 && b[1] == 0x01 && b[2] == 0x0d && b[3] == 0xb8)
		|| (b[0] & 0xfe) == 0xfc) {
		return true
	}
	if b[0] == 0xfe && ((b[1] & 0xc0) == 0x80 || (b[1] & 0xc0) == 0xc0) {
		return true
	}
	return b[0] == 0xff
}

fn is_private_or_reserved_ipv6(bytes [16]u8) bool {
	return check_ipv6_rule(bytes, true)
}

fn strip_ip_brackets_and_trailing_dot(raw string) string {
	mut s := raw.trim_space()
	if s.starts_with('[') {
		if s.ends_with(']') && s.len >= 2 {
			return s[1..s.len - 1]
		}
		return s
	}
	if s.len > 1 && s.ends_with('.') && !s.ends_with('..') {
		s = s[..s.len - 1]
	}
	return s
}

fn is_embedded_ipv4_ipv6(bytes [16]u8) bool {
	if is_zero_range(bytes, 0, 10) {
		if bytes[10] == 0xFF && bytes[11] == 0xFF {
			return true
		}
		if bytes[10] == 0 && bytes[11] == 0 {
			is_unspec_or_loop := bytes[12] == 0 && bytes[13] == 0 && bytes[14] == 0
				&& (bytes[15] == 0 || bytes[15] == 1)
			return !is_unspec_or_loop
		}
	}
	if is_v4_translated_prefix(bytes) || is_isatap_ipv6(bytes) {
		return true
	}
	if bytes[0] == 0x00 && bytes[1] == 0x64 && bytes[2] == 0xFF && bytes[3] == 0x9B {
		return true
	}
	return (bytes[0] == 0x20 && bytes[1] == 0x02)
		|| (bytes[0] == 0x20 && bytes[1] == 0x01 && bytes[2] == 0x00 && bytes[3] == 0x00)
}

fn has_obfuscated_host_chars(host string) bool {
	for ch in host.bytes() {
		if ch < 0x20 || ch == 0x7f || ch >= 0x80 || ch == `@` || ch == `\\` {
			return true
		}
	}
	return false
}

pub fn is_private_or_reserved_ip(ip_str string) bool {
	mut s := strip_ip_brackets_and_trailing_dot(ip_str)
	if pct := s.index('%') {
		s = s[..pct]
	}
	if s.len == 0 || s.starts_with('[') {
		return true
	}
	mut v4 := [4]u8{}
	if C.inet_pton(C.AF_INET, s.str, &v4[0]) == 1 {
		return is_private_or_reserved_ipv4(v4[0], v4[1], v4[2], v4[3])
	}
	mut v6 := [16]u8{}
	if C.inet_pton(C.AF_INET6, s.str, &v6[0]) == 1 {
		return is_private_or_reserved_ipv6(v6)
	}
	return false
}

pub fn parse_strict_port(p_str string) !int {
	if p_str.len == 0 || p_str.len > 5 {
		return error('invalid port in URL')
	}
	mut p := 0
	for ch in p_str.bytes() {
		if ch < `0` || ch > `9` {
			return error('invalid port in URL')
		}
		p = p * 10 + int(ch - `0`)
	}
	if p <= 0 || p > 65535 {
		return error('invalid port in URL')
	}
	return p
}

pub fn is_obfuscated_ip_literal(host string) bool {
	if host.len == 0 {
		return false
	}
	// Reject raw non-ASCII (Unicode dots \u3002/\uff0e/\uff61, fullwidth digits
	// \uff10..\uff19, non-punycode IDNs), control/tab/CRLF, userinfo '@', and '\'.
	if has_obfuscated_host_chars(host) {
		return true
	}
	mut h := host.trim(' ').to_lower()
	if h.len == 0 {
		return false
	}
	if h.contains(' ') {
		return true
	}
	if h.starts_with('[') && h.ends_with('].') {
		return true
	}
	if h.starts_with('[') && h.ends_with(']') && h.len >= 2 {
		h = h[1..h.len - 1]
	}
	if h.ends_with('..') {
		return true
	}
	if h.ends_with('.') && h.len > 1 {
		h = h[..h.len - 1]
	}
	if h.len == 0 {
		return false
	}
	if h.contains(':') {
		mut v6 := [16]u8{}
		if C.inet_pton(C.AF_INET6, h.str, &v6[0]) == 1 {
			return is_embedded_ipv4_ipv6(v6)
		}
		return h.contains('ffff:') || h.contains('ff9b:') || h.contains('5efe:')
			|| h.starts_with('2002:') || h.starts_with('2001:0:') || h.starts_with('2001:0000:')
			|| h.contains('.')
	}
	parts := h.split('.')
	if parts.len == 1 {
		if h.starts_with('0x') {
			mut all_hex := h.len > 2
			for ch in h[2..].bytes() {
				if !((ch >= `0` && ch <= `9`) || (ch >= `a` && ch <= `f`)) {
					all_hex = false
					break
				}
			}
			return all_hex
		}
		mut all_digits := true
		for ch in h.bytes() {
			if ch < `0` || ch > `9` {
				all_digits = false
				break
			}
		}
		return all_digits
	}
	mut all_numeric_parts := true
	mut has_hex_or_octal := false
	for part in parts {
		if part.len == 0 {
			return false
		}
		if part.starts_with('0x') && part.len > 2 {
			mut ok_hex := true
			for ch in part[2..].bytes() {
				if !((ch >= `0` && ch <= `9`) || (ch >= `a` && ch <= `f`)) {
					ok_hex = false
					break
				}
			}
			if ok_hex {
				has_hex_or_octal = true
				continue
			}
			all_numeric_parts = false
			break
		}
		mut ok_dec := true
		for ch in part.bytes() {
			if ch < `0` || ch > `9` {
				ok_dec = false
				break
			}
		}
		if !ok_dec {
			all_numeric_parts = false
			break
		}
		if part.len > 1 && part[0] == `0` {
			has_hex_or_octal = true
		}
	}
	return all_numeric_parts && (parts.len != 4 || has_hex_or_octal)
}

fn is_disallowed_outbound_port(port int) bool {
	return port in [21, 22, 23, 25, 110, 135, 137, 138, 139, 143, 389, 445, 465, 587, 636, 993,
		995, 1433, 1521, 2375, 2376, 3306, 3389, 5432, 5900, 6379, 6443, 11211, 27017]
}

pub fn parse_outbound_url_parts(raw_url string) !OutboundUrlParts {
	for ch in raw_url.bytes() {
		if ch < 0x20 || ch == 0x7f || ch >= 0x80 {
			return error('invalid outbound URL: control or non-ASCII bytes (${redact_url_for_log(raw_url)})')
		}
	}
	u := raw_url.trim_space()
	if u.len == 0 || has_control_or_unsafe_url_bytes_swar(u) {
		return error('invalid outbound URL: empty or unsafe bytes (${redact_url_for_log(raw_url)})')
	}
	se := u.index('://') or {
		return error('unsupported outbound URL scheme (${redact_url_for_log(raw_url)})')
	}
	scheme := u[..se].to_lower()
	if scheme != 'http' && scheme != 'https' {
		return error('unsupported outbound URL scheme: ${scheme} (${redact_url_for_log(raw_url)})')
	}
	rest := u[se + 3..]
	mut auth_end := rest.len
	for i := 0; i < rest.len; i++ {
		c := rest[i]
		if c == `/` || c == `?` || c == `#` {
			auth_end = i
			break
		}
	}
	authority := rest[..auth_end]
	if authority.contains('@') || authority.contains('\\') {
		return error('blocked outbound URL with embedded userinfo or backslash (${redact_url_for_log(raw_url)})')
	}
	if authority.contains('%') {
		return error('blocked outbound URL with percent/zoneid in authority (${redact_url_for_log(raw_url)})')
	}
	if authority.len == 0 {
		return error('invalid outbound URL: empty host (${redact_url_for_log(raw_url)})')
	}
	default_port := if scheme == 'https' { 443 } else { 80 }
	mut host := ''
	mut port := default_port
	if authority.starts_with('[') {
		close_idx := authority.index(']') or {
			return error('invalid IPv6 host in outbound URL (${redact_url_for_log(raw_url)})')
		}
		host = authority[1..close_idx].trim_space().to_lower()
		after := authority[close_idx + 1..]
		if after.len > 0 {
			if !after.starts_with(':') {
				return error('invalid authority suffix in outbound URL (${redact_url_for_log(raw_url)})')
			}
			port = parse_strict_port(after[1..])!
		}
	} else if colon_idx := authority.last_index(':') {
		host = authority[..colon_idx].trim_space().to_lower()
		port = parse_strict_port(authority[colon_idx + 1..])!
	} else {
		host = authority.trim_space().to_lower()
	}
	if host.len == 0 || host.contains('..') || is_obfuscated_ip_literal(host) {
		return error('blocked obfuscated or empty outbound host (${redact_url_for_log(raw_url)})')
	}
	if is_disallowed_outbound_port(port) {
		return error('blocked disallowed outbound port ${port} (${redact_url_for_log(raw_url)})')
	}
	mut uri := if auth_end < rest.len { rest[auth_end..] } else { '/' }
	if hash_idx := uri.index('#') {
		uri = uri[..hash_idx]
	}
	if uri.len == 0 {
		uri = '/'
	} else if uri.starts_with('?') {
		uri = '/' + uri
	}
	if has_control_or_unsafe_url_bytes_swar(uri) {
		return error('invalid outbound request URI (${redact_url_for_log(raw_url)})')
	}
	host_base := if host.contains(':') { '[${host}]' } else { host }
	host_header := if port == default_port { host_base } else { '${host_base}:${port}' }
	return OutboundUrlParts{
		scheme:      scheme
		host:        host
		port:        port
		host_header: host_header
		request_uri: uri
	}
}

// validate_outbound_url checks scheme (http/https only), rejects embedded userinfo,
// percent/zoneid in authority, disallowed service ports, SWAR control-byte safety,
// host/port validity, obfuscated IP rejection, and request URI safety.
pub fn validate_outbound_url(raw_url string) ! {
	parts := parse_outbound_url_parts(raw_url)!
	if parts.host.len == 0 || parts.port <= 0 {
		return error('invalid outbound URL parts (${redact_url_for_log(raw_url)})')
	}
}

fn is_loopback_ip_str(ip_str string) bool {
	s := strip_ip_brackets_and_trailing_dot(ip_str)
	if s.len == 0 || s.contains('%') {
		return false
	}
	mut v4 := [4]u8{}
	if C.inet_pton(C.AF_INET, s.str, &v4[0]) == 1 {
		return v4[0] == 127
	}
	mut v6 := [16]u8{}
	if C.inet_pton(C.AF_INET6, s.str, &v6[0]) == 1 {
		mut z15 := true
		for i := 0; i < 15; i++ {
			if v6[i] != 0 {
				z15 = false
				break
			}
		}
		if z15 && v6[15] == 1 {
			return true
		}
		mut z10 := true
		for i := 0; i < 10; i++ {
			if v6[i] != 0 {
				z10 = false
				break
			}
		}
		return z10 && v6[10] == 0xff && v6[11] == 0xff && v6[12] == 127
	}
	return false
}

pub fn is_unconditionally_denied_outbound_ip(ip_str string) bool {
	s := strip_ip_brackets_and_trailing_dot(ip_str)
	if s.len == 0 || s.contains('%') || s.starts_with('[') {
		return true
	}
	mut v4 := [4]u8{}
	if C.inet_pton(C.AF_INET, s.str, &v4[0]) == 1 {
		return is_unconditionally_denied_ipv4(v4[0], v4[1], v4[2], v4[3])
	}
	mut v6 := [16]u8{}
	if C.inet_pton(C.AF_INET6, s.str, &v6[0]) == 1 {
		return check_ipv6_rule(v6, false)
	}
	return false
}

fn is_literal_loopback_host(host string) bool {
	h := if host.ends_with('.') && host.len > 1 { host[..host.len - 1] } else { host }
	return h == 'localhost' || is_loopback_ip_str(host)
}

fn resolve_and_pin_outbound_target(raw_url string, allow_loopback bool) !OutboundPinnedTarget {
	parts := parse_outbound_url_parts(raw_url)!
	host_clean := if parts.host.ends_with('.') && parts.host.len > 1 {
		parts.host[..parts.host.len - 1]
	} else {
		parts.host
	}
	host_is_loop := allow_loopback && is_literal_loopback_host(parts.host)
	if !host_is_loop && (host_clean == 'localhost' || host_clean == 'localhost.localdomain'
		|| host_clean.ends_with('.localhost')) {
		return error('ssrf_refused: blocked outbound host (${redact_url_for_log(raw_url)})')
	}
	if !host_is_loop && is_private_or_reserved_ip(parts.host) {
		return error('ssrf_refused: blocked private/reserved outbound IP (${redact_url_for_log(raw_url)})')
	}
	if is_unconditionally_denied_outbound_ip(parts.host) {
		return error('ssrf_refused: blocked reserved/metadata outbound IP (${redact_url_for_log(raw_url)})')
	}
	mut hints := C.addrinfo{
		ai_family:   C.AF_UNSPEC
		ai_socktype: C.SOCK_STREAM
	}
	mut res := &C.addrinfo(unsafe { nil })
	rc := C.getaddrinfo(parts.host.str, unsafe { nil }, &hints, &res)
	if rc != 0 || res == unsafe { nil } {
		return error('ssrf_refused: DNS resolution failed for outbound host (${redact_url_for_log(raw_url)})')
	}
	defer {
		C.freeaddrinfo(res)
	}
	mut cur := res
	mut pinned_ip := ''
	mut pinned_v6 := false
	for cur != unsafe { nil } {
		if cur.ai_family == C.AF_INET || cur.ai_family == C.AF_INET6 {
			mut ip_buf := [64]u8{}
			gni_rc := C.getnameinfo(cur.ai_addr, cur.ai_addrlen, unsafe { &char(&ip_buf[0]) },
				u32(ip_buf.len), unsafe { nil }, 0, C.NI_NUMERICHOST)
			if gni_rc != 0 {
				return error('ssrf_refused: failed to format resolved IP (${redact_url_for_log(raw_url)})')
			}
			mut ip_s := unsafe { cstring_to_vstring(&char(&ip_buf[0])) }
			if cur.ai_family == C.AF_INET {
				if v4 := inet_pton_v4(ip_s) {
					if canon := inet_ntop_v4(v4) {
						ip_s = canon
					}
				}
			} else if v6 := inet_pton_v6(ip_s) {
				if canon := inet_ntop_v6(v6) {
					ip_s = canon
				}
			}
			if is_unconditionally_denied_outbound_ip(ip_s) {
				return error('ssrf_refused: resolved to reserved/metadata IP (${redact_url_for_log(raw_url)})')
			}
			if host_is_loop {
				if !is_loopback_ip_str(ip_s) {
					return error('ssrf_refused: loopback host resolved to non-loopback IP (${redact_url_for_log(raw_url)})')
				}
			} else if is_private_or_reserved_ip(ip_s) {
				return error('ssrf_refused: resolved to private/reserved IP (${redact_url_for_log(raw_url)})')
			}
			if pinned_ip.len == 0 {
				pinned_ip = ip_s
				pinned_v6 = cur.ai_family == C.AF_INET6
			}
		}
		cur = cur.ai_next
	}
	if pinned_ip.len == 0 {
		return error('ssrf_refused: DNS resolution returned no addresses (${redact_url_for_log(raw_url)})')
	}
	return OutboundPinnedTarget{
		scheme:      parts.scheme
		host:        parts.host
		port:        parts.port
		host_header: parts.host_header
		request_uri: parts.request_uri
		pinned_ip:   pinned_ip
		is_v6:       pinned_v6
	}
}

fn read_pinned_http_response_capped(mut r io.Reader, max_body_bytes int, deadline_ns i64) !PinnedHttpResponse {
	max_hdr := 65536
	mut hdr_buf := []u8{cap: 4096}
	mut chunk := [8192]u8{}
	mut hdr_end := -1
	for hdr_end < 0 {
		if time.sys_mono_now() >= deadline_ns {
			return error('outbound HTTP header read deadline exceeded')
		}
		if hdr_buf.len >= max_hdr {
			return error('outbound HTTP response header exceeds 64 KiB limit')
		}
		rem := max_hdr - hdr_buf.len
		want := if rem < chunk.len { rem } else { chunk.len }
		n := r.read(mut chunk[..want]) or {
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
		start_scan := if hdr_buf.len >= 3 { hdr_buf.len - 3 } else { 0 }
		hdr_buf << chunk[..n]
		for i := start_scan; i + 3 < hdr_buf.len; i++ {
			if hdr_buf[i] == `\r` && hdr_buf[i + 1] == `\n` && hdr_buf[i + 2] == `\r`
				&& hdr_buf[i + 3] == `\n` {
				hdr_end = i + 4
				break
			}
		}
	}
	if hdr_end < 0 {
		return error('outbound HTTP returned empty or incomplete header')
	}
	hdr_text := hdr_buf[..hdr_end - 4].bytestr()
	lines := hdr_text.split('\r\n')
	if lines.len == 0 || has_header_ctl_byte(lines[0]) {
		return error('outbound HTTP returned missing or unsafe status line')
	}
	status_code := parse_strict_http_status_line(lines[0])!
	mut cl := i64(-1)
	mut has_cl := false
	mut has_te := false
	mut is_chunked := false
	for i := 1; i < lines.len; i++ {
		ln := lines[i]
		if has_header_ctl_byte(ln) {
			return error('outbound HTTP response header contains control bytes')
		}
		colon := ln.index(':') or { continue }
		k := ln[..colon].trim_space().to_lower()
		v := ln[colon + 1..].trim_space()
		match k {
			'content-length' {
				parsed_cl := parse_strict_content_length(v)!
				if has_cl && parsed_cl != cl {
					return error('outbound HTTP returned conflicting Content-Length headers')
				}
				cl = parsed_cl
				has_cl = true
			}
			'transfer-encoding' {
				if has_te {
					return error('outbound HTTP returned duplicate Transfer-Encoding headers')
				}
				has_te = true
				te_low := v.to_lower()
				if te_low == 'chunked' {
					is_chunked = true
				} else if te_low != 'identity' && te_low.len > 0 {
					return error('outbound HTTP returned unsupported Transfer-Encoding')
				}
			}
			'content-encoding' {
				ce_low := v.to_lower()
				if ce_low.len > 0 && ce_low != 'identity' {
					return error('outbound HTTP returned unsupported Content-Encoding')
				}
			}
			else {}
		}
	}
	if has_te && has_cl {
		return error('outbound HTTP returned both Transfer-Encoding and Content-Length headers')
	}
	if has_cl && cl > i64(max_body_bytes) {
		return error('outbound HTTP Content-Length exceeds ${max_body_bytes} byte limit')
	}
	if status_code in [204, 304] || (status_code >= 100 && status_code < 200) {
		return PinnedHttpResponse{
			status_code: status_code
		}
	}
	initial := if hdr_end < hdr_buf.len { hdr_buf[hdr_end..] } else { []u8{} }
	if has_te && is_chunked {
		body := decode_chunked_body_capped(mut r, initial, max_body_bytes, deadline_ns)!
		return PinnedHttpResponse{
			status_code: status_code
			body:        body.bytestr()
		}
	}
	mut body := []u8{cap: if has_cl && cl <= i64(max_body_bytes) { int(cl) } else { 4096 }}
	if initial.len > 0 {
		if initial.len > max_body_bytes {
			return error('outbound HTTP response body exceeds ${max_body_bytes} byte limit')
		}
		body << initial
	}
	for {
		if has_cl && i64(body.len) >= cl {
			break
		}
		if time.sys_mono_now() >= deadline_ns {
			return error('outbound HTTP response read deadline exceeded')
		}
		rem := max_body_bytes - body.len
		want := if rem <= 0 {
			1
		} else if rem < chunk.len {
			rem
		} else {
			chunk.len
		}
		n := r.read(mut chunk[..want]) or {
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
			return error('outbound HTTP response body exceeds ${max_body_bytes} byte limit')
		}
		body << chunk[..n]
	}
	return PinnedHttpResponse{
		status_code: status_code
		body:        body.bytestr()
	}
}

// dial_tcp_pinned_timeout performs a non-blocking TCP connect bounded by deadline_ns
// using O_NONBLOCK + poll(POLLOUT) + SO_ERROR verification instead of blocking ~127s.
fn dial_tcp_pinned_timeout(ip string, port int, is_v6 bool, deadline_ns i64) !&net.TcpConn {
	mut hints := C.addrinfo{
		ai_flags:    C.AI_NUMERICHOST | C.AI_NUMERICSERV
		ai_family:   if is_v6 { C.AF_INET6 } else { C.AF_INET }
		ai_socktype: C.SOCK_STREAM
	}
	port_str := '${port}'
	mut res := &C.addrinfo(unsafe { nil })
	gai_rc := C.getaddrinfo(&char(ip.str), &char(port_str.str), &hints, &res)
	if gai_rc != 0 || res == unsafe { nil } {
		return error('outbound TCP address parse failed (rc=${gai_rc})')
	}
	defer {
		C.freeaddrinfo(res)
	}
	sock_type := $if linux {
		res.ai_socktype | C.SOCK_CLOEXEC
	} $else {
		res.ai_socktype
	}
	fd := int(C.socket(res.ai_family, sock_type, res.ai_protocol))
	if fd < 0 {
		return error('outbound TCP socket creation failed (errno=${last_errno()})')
	}
	mut committed := false
	defer {
		if !committed {
			if close(fd) < 0 {
				eprintln('[sys/http_pinned] WARN: dial_tcp_pinned_timeout close(fd=${fd}) failed (errno=${last_errno()})')
			}
		}
	}
	$if !linux {
		fd_flags := fcntl_getfd(fd)
		if fd_flags < 0 || fcntl_setfd(fd, fd_flags | C.FD_CLOEXEC) < 0 {
			err_no := last_errno()
			return error('outbound TCP failed to set FD_CLOEXEC (errno=${err_no})')
		}
	}
	orig_flags := fcntl_getfl(fd)
	if orig_flags < 0 || fcntl_setfl(fd, orig_flags | C.O_NONBLOCK) < 0 {
		err_no := last_errno()
		return error('outbound TCP failed to set O_NONBLOCK (errno=${err_no})')
	}
	rc := int(C.connect(i32(fd), res.ai_addr, res.ai_addrlen))
	if rc != 0 {
		err_no := last_errno()
		if err_no != C.EINPROGRESS && err_no != C.EINTR {
			return error('outbound TCP connect failed (errno=${err_no})')
		}
		for {
			rem_ns := deadline_ns - time.sys_mono_now()
			if rem_ns <= 0 {
				return error('outbound TCP connect timed out')
			}
			mut rem_ms_i64 := (rem_ns + 999_999) / 1_000_000
			if rem_ms_i64 < 1 {
				rem_ms_i64 = 1
			} else if rem_ms_i64 > i64(0x7fffffff) {
				rem_ms_i64 = i64(0x7fffffff)
			}
			rem_ms := int(rem_ms_i64)
			prc, revents := poll_single(fd, i16(C.POLLOUT), rem_ms)
			if prc < 0 {
				if last_errno() == eintr {
					continue
				}
				poll_err := last_errno()
				return error('outbound TCP connect poll failed (errno=${poll_err})')
			}
			if prc == 0 {
				return error('outbound TCP connect timed out')
			}
			if (revents & i16(C.POLLNVAL)) != 0 {
				return error('outbound TCP connect socket invalid')
			}
			mut so_err := i32(0)
			mut so_len := u32(sizeof(i32))
			if C.getsockopt(i32(fd), C.SOL_SOCKET, C.SO_ERROR, &so_err, &so_len) != 0 {
				gs_err := last_errno()
				return error('outbound TCP connect SO_ERROR check failed (errno=${gs_err})')
			}
			if so_err != 0 {
				return error('outbound TCP connect failed (so_error=${so_err})')
			}
			break
		}
	}
	$if !net_nonblocking_sockets ? {
		if fcntl_setfl(fd, orig_flags & ~C.O_NONBLOCK) < 0 {
			err_no := last_errno()
			return error('outbound TCP failed to restore blocking mode (errno=${err_no})')
		}
	}
	mut conn := &net.TcpConn{
		sock:   net.tcp_socket_from_handle_raw(fd)
		handle: fd
	}
	$if net_nonblocking_sockets ? {
		conn.is_blocking = false
	}
	committed = true
	return conn
}

// http_post_json_pinned_capped validates the target URL, resolves DNS once, pins the
// TCP dial to the validated IP literal, enforces TLS verification with SNI, rejects
// unexpected Content-Encoding/Transfer-Encoding, and enforces hard response-byte and
// deadline caps without following redirects.
pub fn http_post_json_pinned_capped(raw_url string, json_body string, opts OutboundPinnedPostOptions) !PinnedHttpResponse {
	if opts.max_resp_bytes <= 0 {
		return error('max_resp_bytes must be positive')
	}
	if opts.timeout <= 0 {
		return error('timeout must be positive')
	}
	target := resolve_and_pin_outbound_target(raw_url, opts.allow_loopback)!
	deadline_ns := time.sys_mono_now() + i64(opts.timeout)
	mut conn := dial_tcp_pinned_timeout(target.pinned_ip, target.port, target.is_v6, deadline_ns)!
	defer {
		conn.close() or {
			eprintln('[sys/http_pinned] WARN: conn.close failed: ${err}')
		}
	}
	conn.set_read_timeout(opts.timeout)
	conn.set_write_timeout(opts.timeout)
	mut req_sb := strings.new_builder(256 + json_body.len)
	req_sb.write_string('POST ${target.request_uri} HTTP/1.1\r\n')
	req_sb.write_string('Host: ${target.host_header}\r\n')
	req_sb.write_string('Content-Type: application/json\r\n')
	req_sb.write_string('Content-Length: ${json_body.len}\r\n')
	req_sb.write_string('Accept-Encoding: identity\r\n')
	req_sb.write_string('Connection: close\r\n\r\n')
	req_sb.write_string(json_body)
	req_bytes := req_sb.str().bytes()
	if target.scheme == 'https' {
		mut ssl_conn := ssl.new_ssl_conn(validate: true)!
		defer {
			ssl_conn.shutdown() or {
				eprintln('[sys/http_pinned] WARN: ssl_conn.shutdown failed: ${err}')
			}
		}
		ssl_conn.connect(mut conn, target.host)!
		ssl_conn.write(req_bytes)!
		return read_pinned_http_response_capped(mut ssl_conn, opts.max_resp_bytes, deadline_ns)
	}
	conn.write(req_bytes)!
	return read_pinned_http_response_capped(mut conn, opts.max_resp_bytes, deadline_ns)
}

// validate_outbound_redirect enforces scheme allowlist (http/https only), blocks
// HTTPS -> HTTP downgrades, and validates the redirect target URL.
pub fn validate_outbound_redirect(prev_url string, next_url string) ! {
	validate_outbound_url(next_url)!
	prev_se := prev_url.trim_space().index('://') or {
		return error('invalid redirect source URL (${redact_url_for_log(prev_url)})')
	}
	next_se := next_url.trim_space().index('://') or {
		return error('invalid redirect target URL (${redact_url_for_log(next_url)})')
	}
	prev_scheme := prev_url.trim_space()[..prev_se].to_lower()
	next_scheme := next_url.trim_space()[..next_se].to_lower()
	if prev_scheme == 'https' && next_scheme == 'http' {
		return error('blocked HTTPS to HTTP redirect downgrade: ${redact_url_for_log(prev_url)} -> ${redact_url_for_log(next_url)}')
	}
}

pub const af_inet = int(C.AF_INET)
pub const af_inet6 = int(C.AF_INET6)
pub const af_unspec = int(C.AF_UNSPEC)
pub const sock_stream = int(C.SOCK_STREAM)
pub const ni_numerichost = int(C.NI_NUMERICHOST)

pub struct SysResolvedIp {
pub:
	ip    string
	is_v6 bool
}

// resolve_host_ips resolves `hostname` via getaddrinfo(AF_UNSPEC, SOCK_STREAM)
// and formats each address with getnameinfo(NI_NUMERICHOST) into pure-V records.
pub fn resolve_host_ips(hostname string) ![]SysResolvedIp {
	mut hints := C.addrinfo{
		ai_family:   C.AF_UNSPEC
		ai_socktype: C.SOCK_STREAM
	}
	mut res := &C.addrinfo(unsafe { nil })
	rc := C.getaddrinfo(&char(hostname.str), unsafe { nil }, &hints, &res)
	if rc != 0 || res == unsafe { nil } {
		return error('dns resolution failed for host ${hostname} (rc=${rc})')
	}
	defer {
		C.freeaddrinfo(res)
	}
	mut out := []SysResolvedIp{}
	mut cur := res
	mut ip_buf := [64]u8{}
	for cur != unsafe { nil } {
		if cur.ai_family == C.AF_INET || cur.ai_family == C.AF_INET6 {
			gni_rc := C.getnameinfo(cur.ai_addr, cur.ai_addrlen, unsafe { &char(&ip_buf[0]) },
				u32(ip_buf.len), unsafe { nil }, 0, C.NI_NUMERICHOST)
			if gni_rc != 0 {
				return error('failed to format resolved IP for host ${hostname} (rc=${gni_rc})')
			}
			out << SysResolvedIp{
				ip:    unsafe { cstring_to_vstring(&char(&ip_buf[0])) }
				is_v6: cur.ai_family == C.AF_INET6
			}
		}
		cur = cur.ai_next
	}
	if out.len == 0 {
		return error('dns resolution returned no addresses for host ${hostname}')
	}
	return out
}

pub fn inet_pton_v4(ip string) ?[4]u8 {
	mut out := [4]u8{}
	if C.inet_pton(C.AF_INET, &char(ip.str), &out[0]) == 1 {
		return out
	}
	return none
}

pub fn inet_pton_v6(ip string) ?[16]u8 {
	mut out := [16]u8{}
	if C.inet_pton(C.AF_INET6, &char(ip.str), &out[0]) == 1 {
		return out
	}
	return none
}

pub fn inet_ntop_v4(addr [4]u8) ?string {
	mut buf := [64]u8{}
	if C.inet_ntop(C.AF_INET, &addr[0], unsafe { &char(&buf[0]) }, i32(buf.len)) != unsafe { nil } {
		return unsafe { cstring_to_vstring(&char(&buf[0])) }
	}
	return none
}

pub fn inet_ntop_v6(addr [16]u8) ?string {
	mut buf := [64]u8{}
	if C.inet_ntop(C.AF_INET6, &addr[0], unsafe { &char(&buf[0]) }, i32(buf.len)) != unsafe { nil } {
		return unsafe { cstring_to_vstring(&char(&buf[0])) }
	}
	return none
}

fn normalize_url_dot_segments(path string) string {
	mut segs := []string{}
	leading := path.starts_with('/')
	trailing := path.ends_with('/') || path.ends_with('/.') || path.ends_with('/..')
	for part in path.split('/') {
		if part.len == 0 || part == '.' {
			continue
		}
		if part == '..' {
			if segs.len > 0 {
				segs.delete(segs.len - 1)
			}
			continue
		}
		segs << part
	}
	mut out := if leading { '/' } else { '' }
	out += segs.join('/')
	if trailing && !out.ends_with('/') {
		out += '/'
	}
	return if out.len == 0 && leading { '/' } else { out }
}

pub fn resolve_redirect_url(base_url string, location string) string {
	loc := location.trim_space()
	for i := 0; i < loc.len; i++ {
		c := loc[i]
		if c == `:` {
			if i > 0 {
				return loc
			}
			break
		}
		if c == `/` || c == `?` || c == `#` {
			break
		}
	}
	scheme_end := base_url.index('://') or { return loc }
	scheme := base_url[..scheme_end]
	if loc.starts_with('//') {
		return '${scheme}:${loc}'
	}
	rest := base_url[scheme_end + 3..]
	mut auth_end := rest.len
	for i := 0; i < rest.len; i++ {
		if rest[i] == `/` || rest[i] == `?` || rest[i] == `#` {
			auth_end = i
			break
		}
	}
	origin := '${scheme}://${rest[..auth_end]}'
	base_tail := rest[auth_end..]
	mut qf_idx := base_tail.len
	for i := 0; i < base_tail.len; i++ {
		if base_tail[i] == `?` || base_tail[i] == `#` {
			qf_idx = i
			break
		}
	}
	base_path := if qf_idx > 0 { base_tail[..qf_idx] } else { '/' }
	if loc.starts_with('?') {
		return '${origin}${base_path}${loc}'
	}
	if loc.starts_with('#') {
		return '${origin}${base_tail.all_before('#')}${loc}'
	}
	mut loc_qf := loc.len
	for i := 0; i < loc.len; i++ {
		if loc[i] == `?` || loc[i] == `#` {
			loc_qf = i
			break
		}
	}
	loc_path := loc[..loc_qf]
	loc_suffix := loc[loc_qf..]
	merged := if loc_path.starts_with('/') {
		loc_path
	} else {
		parent := if slash_i := base_path.last_index('/') {
			base_path[..slash_i + 1]
		} else {
			'/'
		}
		'${parent}${loc_path}'
	}
	return '${origin}${normalize_url_dot_segments(merged)}${loc_suffix}'
}

pub fn has_header_ctl_byte(s string) bool {
	for i := 0; i < s.len; i++ {
		b := s[i]
		if (b < 0x20 && b != `\t`) || b == 0x7f {
			return true
		}
	}
	return false
}

pub fn parse_strict_http_status_line(line string) !int {
	if !line.starts_with('HTTP/1.') && !line.starts_with('HTTP/2') {
		return error('HTTP response returned invalid status line protocol')
	}
	sp := line.index(' ') or {
		return error('HTTP response returned malformed status line')
	}
	rest := line[sp + 1..]
	if rest.len < 3 {
		return error('HTTP response returned truncated HTTP status code')
	}
	code_s := rest[..3]
	if rest.len > 3 && rest[3] != ` ` {
		return error('HTTP response returned non-3-digit HTTP status code')
	}
	mut code := 0
	for i := 0; i < 3; i++ {
		c := code_s[i]
		if c < `0` || c > `9` {
			return error('HTTP response returned non-numeric HTTP status code')
		}
		code = code * 10 + int(c - `0`)
	}
	if code < 100 || code > 599 {
		return error('HTTP response returned out-of-range HTTP status code: ${code}')
	}
	return code
}

pub fn parse_strict_content_length(raw string) !i64 {
	s := raw.trim_space()
	if s.len == 0 || s.len > 18 {
		return error('HTTP response returned invalid Content-Length')
	}
	mut val := i64(0)
	for i := 0; i < s.len; i++ {
		c := s[i]
		if c < `0` || c > `9` {
			return error('HTTP response returned non-numeric Content-Length')
		}
		val = val * 10 + i64(c - `0`)
		if val > i64(1) << 50 {
			return error('HTTP response Content-Length overflow')
		}
	}
	return val
}

fn parse_strict_chunk_size_hex(raw string, max_body_bytes int) !i64 {
	mut s := raw.all_before(';').trim_space()
	if s.len == 0 || s.len > 16 {
		return error('HTTP response returned invalid chunk size')
	}
	mut val := i64(0)
	for i := 0; i < s.len; i++ {
		c := s[i]
		mut d := i64(-1)
		if c >= `0` && c <= `9` {
			d = i64(c - `0`)
		} else if c >= `a` && c <= `f` {
			d = i64(c - `a` + 10)
		} else if c >= `A` && c <= `F` {
			d = i64(c - `A` + 10)
		} else {
			return error('HTTP response returned non-hex chunk size')
		}
		if val > (i64(max_body_bytes) - d) / 16 {
			return error('HTTP response chunk size exceeds ${max_body_bytes} byte limit')
		}
		val = val * 16 + d
	}
	return val
}

fn chunk_read_more(mut r io.Reader, mut buf []u8, mut tmp []u8, deadline_ns i64) !int {
	if time.sys_mono_now() >= deadline_ns {
		return error('HTTP chunked read deadline exceeded')
	}
	n := r.read(mut tmp) or {
		if err is io.Eof {
			return 0
		}
		emsg := err.msg().to_lower()
		if emsg.contains('eof') || emsg.contains('closed') {
			return 0
		}
		return err
	}
	if n > 0 {
		buf << tmp[..n]
	}
	return n
}

fn chunk_read_line(mut r io.Reader, mut buf []u8, mut pos &int, mut tmp []u8, max_len int, deadline_ns i64) !string {
	for {
		mut p := unsafe { *pos }
		for i := p; i + 1 < buf.len; i++ {
			if buf[i] == `\r` && buf[i + 1] == `\n` {
				line := buf[p..i].bytestr()
				if has_header_ctl_byte(line) {
					return error('HTTP chunk line contains control bytes')
				}
				unsafe {
					*pos = i + 2
				}
				return line
			}
			if buf[i] == `\n` || buf[i] == `\r` {
				return error('HTTP chunk line has bare CR/LF')
			}
		}
		if buf.len - p > max_len {
			return error('HTTP chunk line exceeds ${max_len} byte limit')
		}
		if p > 4096 {
			rem := buf[p..].clone()
			buf.clear()
			buf << rem
			unsafe {
				*pos = 0
			}
		}
		n := chunk_read_more(mut r, mut buf, mut tmp, deadline_ns)!
		if n <= 0 {
			return error('HTTP truncated chunked line')
		}
	}
	return error('unreachable')
}

pub fn decode_chunked_body_capped(mut r io.Reader, initial []u8, max_body_bytes int, deadline_ns i64) ![]u8 {
	mut buf := []u8{cap: if initial.len > 4096 { initial.len } else { 4096 }}
	buf << initial
	mut pos := 0
	mut tmp := []u8{len: 8192}
	mut body := []u8{cap: 16384}
	mut trailer_bytes := 0
	for {
		size_line := chunk_read_line(mut r, mut buf, mut &pos, mut tmp, 4096, deadline_ns)!
		chunk_len := parse_strict_chunk_size_hex(size_line, max_body_bytes)!
		if chunk_len == 0 {
			for {
				tr := chunk_read_line(mut r, mut buf, mut &pos, mut tmp, 8192, deadline_ns)!
				if tr.len == 0 {
					return body
				}
				trailer_bytes += tr.len + 2
				if trailer_bytes > 65536 {
					return error('HTTP chunked trailers exceed 64 KiB limit')
				}
			}
		}
		if i64(body.len) + chunk_len > i64(max_body_bytes) {
			return error('HTTP chunked body exceeds ${max_body_bytes} byte limit')
		}
		mut need := int(chunk_len)
		for need > 0 {
			avail := buf.len - pos
			if avail > 0 {
				take := if avail < need { avail } else { need }
				body << buf[pos..pos + take]
				pos += take
				need -= take
				continue
			}
			buf.clear()
			pos = 0
			n := chunk_read_more(mut r, mut buf, mut tmp, deadline_ns)!
			if n <= 0 {
				return error('HTTP truncated chunked payload')
			}
		}
		for buf.len - pos < 2 {
			if pos > 0 {
				rem := buf[pos..].clone()
				buf.clear()
				buf << rem
				pos = 0
			}
			n := chunk_read_more(mut r, mut buf, mut tmp, deadline_ns)!
			if n <= 0 {
				return error('HTTP missing CRLF after chunk payload')
			}
		}
		if buf[pos] != `\r` || buf[pos + 1] != `\n` {
			return error('HTTP malformed CRLF after chunk payload')
		}
		pos += 2
	}
	return error('unreachable')
}
