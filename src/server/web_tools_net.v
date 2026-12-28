module server

import crypto.sha256
import io
import net
import net.http
import net.ssl
import os
import strings
import substrate
import time

fn http_fetch_policy_key(allowed_nets string) string {
	mut cidrs := []string{}
	for chunk in allowed_nets.split(',') {
		c := chunk.trim_space().to_lower()
		if c.len > 0 {
			cidrs << c
		}
	}
	cidrs.sort()
	return sha256.sum256(cidrs.join(',').bytes()).hex()
}

struct PinnedIp {
	ip    string
	is_v6 bool
}

struct PinnedUrlTarget {
	scheme      string
	host        string
	port        int
	host_header string
	request_uri string
	pinned_ip   string
	is_v6       bool
	pinned_ips  []PinnedIp
}

struct PinnedFetchResult {
	resp      http.Response
	truncated bool
}

fn is_disallowed_outbound_port(port int) bool {
	return port in [21, 22, 23, 25, 110, 135, 137, 138, 139, 143, 389, 445, 465, 587, 636, 993,
		995, 1433, 1521, 2375, 2376, 3306, 3389, 5432, 5900, 6379, 6443, 11211, 27017]
}

fn parse_validated_authority_host_port(authority string, default_port int) !(string, int) {
	if authority.contains('@') {
		return error('ssrf_refused: URL userinfo rejected')
	}
	if authority.contains('\\') {
		return error('ssrf_refused: backslash in URL authority rejected')
	}
	if authority.contains('%') {
		return error('ssrf_refused: URL percent/zoneid in authority rejected')
	}
	if authority.len == 0 {
		return error('URL has no host')
	}
	mut host := ''
	mut port := default_port
	if authority.starts_with('[') {
		close_idx := authority.index(']') or { return error('invalid IPv6 host in URL') }
		host = authority[1..close_idx].trim_space()
		after := authority[close_idx + 1..]
		if after.len > 0 {
			if !after.starts_with(':') {
				return error('invalid authority suffix in URL')
			}
			port = parse_strict_port(after[1..])!
		}
	} else if colon_idx := authority.last_index(':') {
		host = authority[..colon_idx].trim_space()
		port = parse_strict_port(authority[colon_idx + 1..])!
	} else {
		host = authority.trim_space()
	}
	if host.len == 0 {
		return error('URL has no host')
	}
	if is_disallowed_outbound_port(port) {
		return error('ssrf_refused: disallowed outbound port ${port}')
	}
	return host, port
}

fn validate_outbound_redirect_target(prev_url string, next_url string) ! {
	prev_se := prev_url.trim_space().index('://') or {
		return error('ssrf_refused: invalid redirect source URL')
	}
	next_trim := next_url.trim_space()
	next_se := next_trim.index('://') or {
		return error('ssrf_refused: unsupported redirect URL scheme')
	}
	prev_scheme := prev_url.trim_space()[..prev_se].to_lower()
	next_scheme := next_trim[..next_se].to_lower()
	if next_scheme != 'http' && next_scheme != 'https' {
		return error('ssrf_refused: disallowed redirect protocol: ${next_scheme}')
	}
	if prev_scheme == 'https' && next_scheme == 'http' {
		return error('ssrf_refused: HTTPS to HTTP redirect downgrade blocked')
	}
	raw_auth := next_trim[next_se + 3..].all_before('/').all_before('?').all_before('#')
	if raw_auth.contains('\\') {
		return error('ssrf_refused: backslash in redirect URL authority rejected')
	}
	_ = parse_validated_authority_host_port(raw_auth,
		if next_scheme == 'https' { 443 } else { 80 })!
}

struct ParsedHeaderMeta {
	status_code int
	status_msg  string
	http_ver    http.Version
	has_cl      bool
	cl          i64
	is_chunked  bool
	conn_close  bool
	headers     map[string]string
}

fn parse_inbound_response_headers_direct(header_lines []string) !ParsedHeaderMeta {
	if header_lines.len == 0 {
		return error('empty response from origin')
	}
	status_line := header_lines[0]
	if !status_line.starts_with('HTTP/1.') && !status_line.starts_with('HTTP/2') {
		return error('invalid HTTP status line protocol')
	}
	sp := status_line.index(' ') or { return error('malformed HTTP status line') }
	ver_str := status_line[..sp]
	http_ver := match ver_str {
		'HTTP/1.0' { http.Version.v1_0 }
		'HTTP/2', 'HTTP/2.0' { http.Version.v2_0 }
		else { http.Version.v1_1 }
	}
	rest := status_line[sp + 1..]
	if rest.len < 3 {
		return error('truncated HTTP status code')
	}
	code_s := rest[..3]
	mut code := 0
	for i := 0; i < 3; i++ {
		c := code_s[i]
		if c < `0` || c > `9` {
			return error('non-numeric HTTP status code')
		}
		code = code * 10 + int(c - `0`)
	}
	if code < 100 || code > 599 {
		return error('out-of-range HTTP status code: ${code}')
	}
	status_msg := if rest.len > 4 { rest[4..].trim_space() } else { '' }
	mut has_cl := false
	mut cl := i64(-1)
	mut is_chunked := false
	mut conn_close := http_ver == .v1_0
	mut hdrs := map[string]string{}
	for i := 1; i < header_lines.len; i++ {
		ln := header_lines[i]
		colon := ln.index(':') or { continue }
		k := ln[..colon].trim_space()
		kl := k.to_lower()
		v := ln[colon + 1..].trim_space()
		if kl == 'transfer-encoding' {
			if v.to_lower() == 'chunked' {
				is_chunked = true
			}
		} else if kl == 'content-length' {
			if v.len == 0 {
				return error('empty Content-Length header')
			}
			mut parsed_cl := i64(0)
			for ch in v.bytes() {
				if ch < `0` || ch > `9` {
					return error('invalid Content-Length header')
				}
				parsed_cl = parsed_cl * 10 + i64(ch - `0`)
				if parsed_cl > i64(1) << 50 {
					return error('Content-Length overflow')
				}
			}
			cl = parsed_cl
			has_cl = true
		} else if kl == 'connection' {
			vl := v.to_lower()
			if vl.contains('close') {
				conn_close = true
			} else if vl.contains('keep-alive') {
				conn_close = false
			}
		}
		hdrs[k] = v
	}
	return ParsedHeaderMeta{
		status_code: code
		status_msg:  status_msg
		http_ver:    http_ver
		has_cl:      has_cl
		cl:          cl
		is_chunked:  is_chunked
		conn_close:  conn_close
		headers:     hdrs
	}
}

fn read_exact_cl_capped_with_initial(mut r io.Reader, initial []u8, cl i64, max_bytes int, deadline_ns i64) !([]u8, bool, bool) {
	if cl <= 0 {
		return []u8{}, false, initial.len == 0
	}
	target_len := if cl > i64(max_bytes) { max_bytes } else { int(cl) }
	mut out := []u8{cap: target_len}
	mut truncated := cl > i64(max_bytes)
	if initial.len > 0 {
		take := if initial.len < target_len { initial.len } else { target_len }
		out << initial[..take]
		if i64(initial.len) > cl {
			return out, truncated, false
		}
	}
	mut buf := [8192]u8{}
	for out.len < target_len {
		if time.sys_mono_now() >= deadline_ns {
			return error('response read deadline exceeded')
		}
		rem := target_len - out.len
		want := if rem < buf.len { rem } else { buf.len }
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
		out << buf[..n]
	}
	exact_done := !truncated && i64(out.len) == cl
	return out, truncated, exact_done
}

fn read_chunked_capped_with_initial(mut r io.Reader, initial []u8, max_bytes int, deadline_ns i64) !([]u8, bool, bool) {
	mut raw := initial.clone()
	mut raw_total := i64(raw.len)
	mut max_raw := i64(max_bytes) * 2 + 65536
	if max_raw < 65536 {
		max_raw = 65536
	}
	if max_raw > i64(64) * 1024 * 1024 {
		max_raw = i64(64) * 1024 * 1024
	}
	mut out := []u8{}
	mut truncated := false
	mut pos := 0
	mut buf := [8192]u8{}
	for {
		// Compact consumed prefix periodically to keep buffer bounded.
		if pos > 0 && pos >= 4096 {
			raw = raw[pos..].clone()
			pos = 0
		}
		mut line_end := -1
		for i := pos; i + 1 < raw.len; i++ {
			if raw[i] == `\r` && raw[i + 1] == `\n` {
				line_end = i
				break
			}
		}
		if line_end < 0 {
			if raw.len - pos > 65536 {
				return error('malformed chunked response: oversized chunk header')
			}
			if time.sys_mono_now() >= deadline_ns {
				return error('response read deadline exceeded')
			}
			n := r.read(mut buf) or {
				if err is io.Eof {
					return error('malformed chunked response: unexpected EOF')
				}
				return err
			}
			if n <= 0 {
				return error('malformed chunked response: unexpected EOF')
			}
			raw_total += i64(n)
			if raw_total > max_raw {
				return error('malformed chunked response: raw framing cap exceeded')
			}
			raw << buf[..n]
			continue
		}
		sz_raw := raw[pos..line_end].bytestr().all_before(';').trim_space()
		if sz_raw.len == 0 {
			return error('malformed chunked response: empty chunk size')
		}
		mut chunk_sz := i64(0)
		for ch in sz_raw.to_lower().bytes() {
			if chunk_sz > (i64(1) << 26) {
				return error('malformed chunked response: chunk size overflow')
			}
			chunk_sz <<= 4
			if ch >= `0` && ch <= `9` {
				chunk_sz |= i64(ch - `0`)
			} else if ch >= `a` && ch <= `f` {
				chunk_sz |= i64(ch - `a`) + 10
			} else {
				return error('malformed chunked response: invalid chunk size')
			}
		}
		pos = line_end + 2
		if chunk_sz == 0 {
			// Consume terminating CRLF (or bounded trailer section ending in CRLFCRLF).
			mut trailer_bytes := 0
			mut done_trailer := false
			for !done_trailer {
				if pos + 1 < raw.len && raw[pos] == `\r` && raw[pos + 1] == `\n` {
					pos += 2
					done_trailer = true
					break
				}
				mut tend := -1
				for i := pos; i + 1 < raw.len; i++ {
					if raw[i] == `\r` && raw[i + 1] == `\n` {
						tend = i
						break
					}
				}
				if tend >= 0 {
					trailer_bytes += tend - pos + 2
					pos = tend + 2
					if trailer_bytes > 65536 {
						return error('malformed chunked response: oversized trailers')
					}
					continue
				}
				if raw.len - pos + trailer_bytes > 65536 {
					return error('malformed chunked response: oversized trailers')
				}
				if time.sys_mono_now() >= deadline_ns {
					return error('response read deadline exceeded')
				}
				n := r.read(mut buf) or {
					if err is io.Eof {
						break
					}
					return err
				}
				if n <= 0 {
					break
				}
				raw_total += i64(n)
				if raw_total > max_raw {
					return error('malformed chunked response: raw framing cap exceeded')
				}
				raw << buf[..n]
			}
			return out, truncated, done_trailer && pos == raw.len
		}
		mut rem := chunk_sz
		for rem > 0 {
			avail := raw.len - pos
			if avail <= 0 {
				if time.sys_mono_now() >= deadline_ns {
					return error('response read deadline exceeded')
				}
				n := r.read(mut buf) or {
					if err is io.Eof {
						return error('malformed chunked response: truncated chunk payload')
					}
					return err
				}
				if n <= 0 {
					return error('malformed chunked response: truncated chunk payload')
				}
				raw_total += i64(n)
				if raw_total > max_raw {
					return error('malformed chunked response: raw framing cap exceeded')
				}
				raw = buf[..n].clone()
				pos = 0
				continue
			}
			take := if i64(avail) < rem { avail } else { int(rem) }
			room := max_bytes - out.len
			if room > 0 {
				copy_n := if take < room { take } else { room }
				out << raw[pos..pos + copy_n]
				if take > room {
					truncated = true
					return out, truncated, false
				}
			} else {
				truncated = true
				return out, truncated, false
			}
			pos += take
			rem -= i64(take)
		}
		for raw.len - pos < 2 {
			if time.sys_mono_now() >= deadline_ns {
				return error('response read deadline exceeded')
			}
			n := r.read(mut buf) or {
				if err is io.Eof {
					return error('malformed chunked response: missing chunk CRLF')
				}
				return err
			}
			if n <= 0 {
				return error('malformed chunked response: missing chunk CRLF')
			}
			raw_total += i64(n)
			if raw_total > max_raw {
				return error('malformed chunked response: raw framing cap exceeded')
			}
			raw << buf[..n]
		}
		if raw[pos] != `\r` || raw[pos + 1] != `\n` {
			return error('malformed chunked response: bad chunk terminator')
		}
		pos += 2
	}
	return out, truncated, false
}

fn dial_pinned_target_failover(target PinnedUrlTarget, timeout time.Duration, mut dns_policy DnsPolicyCache, now_ns i64) !&net.TcpConn {
	mut last_dial_err := ''
	interleaved := interleave_dual_stack_ips(target.pinned_ips)
	mut preferred := []PinnedIp{cap: interleaved.len}
	mut deferred := []PinnedIp{}
	for cand in interleaved {
		if neg := dns_policy.lookup('${target.host}:${cand.ip}', now_ns) {
			if neg.negative {
				deferred << cand
				continue
			}
		}
		preferred << cand
	}
	mut ordered_ips := preferred.clone()
	ordered_ips << deferred
	for cand in ordered_ips {
		dial_addr := if cand.is_v6 {
			'[${cand.ip}]:${target.port}'
		} else {
			'${cand.ip}:${target.port}'
		}
		if mut c := net.dial_tcp(dial_addr) {
			c.set_read_timeout(timeout)
			c.set_write_timeout(timeout)
			dns_policy.put_record(target.host, [cand.ip], 300, false, now_ns)
			return c
		} else {
			last_dial_err = err.msg()
			dns_policy.put_record('${target.host}:${cand.ip}', []string{}, 60, true, now_ns)
		}
	}
	return error('tcp dial failed: ${last_dial_err}')
}

fn validate_inbound_http_encoding_headers(header_lines []string) ! {
	mut has_te := false
	mut has_cl := false
	mut cl_val := ''
	for i := 1; i < header_lines.len; i++ {
		ln := header_lines[i]
		colon := ln.index(':') or { continue }
		k := ln[..colon].trim_space().to_lower()
		v := ln[colon + 1..].trim_space()
		match k {
			'content-encoding' {
				ce := v.to_lower()
				if ce.len > 0 && ce != 'identity' {
					return error('unsupported Content-Encoding: ${ce}')
				}
			}
			'transfer-encoding' {
				if has_te {
					return error('duplicate Transfer-Encoding header rejected')
				}
				has_te = true
				te := v.to_lower()
				if te.len > 0 && te != 'identity' && te != 'chunked' {
					return error('unsupported Transfer-Encoding: ${te}')
				}
			}
			'content-length' {
				if has_cl && v != cl_val {
					return error('conflicting Content-Length headers rejected')
				}
				has_cl = true
				cl_val = v
			}
			else {}
		}
	}
	if has_te && has_cl {
		return error('ambiguous Transfer-Encoding and Content-Length headers rejected')
	}
}

fn parse_strict_port(p_str string) !int {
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

fn has_unsafe_header_or_uri_bytes(s string) bool {
	for b in s.bytes() {
		if b <= 0x20 || b >= 0x7f {
			return true
		}
	}
	return false
}

fn is_safe_outbound_header_val(s string) bool {
	for b in s.bytes() {
		if b == `\r` || b == `\n` || b == 0 || (b < 0x20 && b != `\t`) || b == 0x7f {
			return false
		}
	}
	return true
}

fn is_obfuscated_ip_literal(host string) bool {
	mut h := host.trim_space().to_lower()
	if h.ends_with('.') && h.len > 1 {
		h = h[..h.len - 1]
	}
	if h.len == 0 || h.contains(':') {
		return false
	}
	parts := h.split('.')
	if parts.len == 1 {
		// Pure decimal integer IP (e.g. 2852039166) or hex integer IP (e.g. 0xa9fea9fe)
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
	// Dotted shorthand (e.g. 127.1, 169.254.43518) or octal/hex octets (e.g. 0177.0.0.1, 0x7f.0.0.1)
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
	if all_numeric_parts && (parts.len != 4 || has_hex_or_octal) {
		return true
	}
	return false
}

fn parse_pinned_url_target(raw_url string, allowed_nets string) !PinnedUrlTarget {
	u := unwrap_and_normalize_fetch_url(raw_url)!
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
	authority := rest[..auth_end]
	default_port := if scheme == 'https' { 443 } else { 80 }
	host, port := parse_validated_authority_host_port(authority, default_port)!
	if is_obfuscated_ip_literal(host) {
		return error('ssrf_refused: obfuscated numeric IP literal rejected (${host})')
	}
	if has_unsafe_header_or_uri_bytes(host) {
		return error('invalid control/whitespace/non-ASCII character in URL host')
	}
	// Resolve once via partitioned lazy-expiry DNS cache + singleflight coalescing,
	// and validate ALL resolved addresses before pinning the first IP.
	ips := resolve_host_ips_cached(host)!
	allowed := parse_allowed_nets(allowed_nets)
	mut pinned_ips := []PinnedIp{cap: ips.len}
	for ip_str in ips {
		ip := parse_ip_addr(ip_str) or {
			return error('ssrf_refused: invalid resolved address (${ip_str})')
		}
		validate_resolved_ip(ip, host, allowed)!
		pinned_ips << PinnedIp{
			ip:    ip_str
			is_v6: ip.is_v6
		}
	}
	if pinned_ips.len == 0 {
		return error('ssrf_refused: no validated addresses resolved for ${host}')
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
	if has_unsafe_header_or_uri_bytes(uri) {
		return error('invalid control/whitespace/non-ASCII character in URL request URI')
	}
	is_host_v6 := host.contains(':')
	host_base := if is_host_v6 { '[${host}]' } else { host }
	host_header := if port == default_port { host_base } else { '${host_base}:${port}' }
	return PinnedUrlTarget{
		scheme:      scheme
		host:        host
		port:        port
		host_header: host_header
		request_uri: uri
		pinned_ip:   pinned_ips[0].ip
		is_v6:       pinned_ips[0].is_v6
		pinned_ips:  pinned_ips
	}
}

fn read_all_capped_ex(mut r io.Reader, max_bytes int, deadline_ns i64) !([]u8, bool) {
	return read_all_capped_with_initial(mut r, []u8{}, max_bytes, deadline_ns)
}

fn read_all_capped_with_initial(mut r io.Reader, initial []u8, max_bytes int, deadline_ns i64) !([]u8, bool) {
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

// fetch_url_pinned validates DNS once and connects directly to the pinned IP literal,
// eliminating DNS-rebinding TOCTOU while preserving Host header and TLS SNI/cert verification.
fn fetch_url_pinned_ex(raw_url string, allowed_nets string, user_agent string, max_bytes int) !PinnedFetchResult {
	target := parse_pinned_url_target(raw_url, allowed_nets)!
	policy_key := http_fetch_policy_key(allowed_nets)
	cache_key := '${policy_key}|${target.scheme}://${target.host_header}${target.request_uri}'
	no_proxy_env := os.getenv('NO_PROXY')
	eff_no_proxy := if no_proxy_env.len > 0 { no_proxy_env } else { os.getenv('no_proxy') }
	is_own_link := substrate.should_bypass_proxy_for_host(target.host, eff_no_proxy)
		|| substrate.should_bypass_proxy_for_host(target.pinned_ip, eff_no_proxy)
	pool_key := OutboundPoolKey{
		scheme:          target.scheme
		host:            target.host
		port:            target.port
		tls_cert_sha256: ''
		auth_scope:      'public'
		policy_key:      policy_key
		is_own_link:     is_own_link
	}
	mut conn_pool := unsafe { global_outbound_conn_pool }
	mut dns_policy := unsafe { global_outbound_dns_policy }
	now_ns := i64(time.sys_mono_now())
	origin := '${target.scheme}://${target.host_header}'
	mut robots := unsafe { global_outbound_robots_cache }
	if !robots.is_allowed(origin, target.request_uri, now_ns) {
		return error('robots_disallowed: path blocked by cached robots.txt for ${origin}')
	}
	mut http_cache := unsafe { global_http_fetch_cache }
	cached_opt := http_cache.get(cache_key)
	timeout := 10 * time.second
	deadline_ns := now_ns + i64(timeout)
	mut act_timer := ActivityTimer{
		deadline_ns: deadline_ns
	}
	mut conn := &net.TcpConn(unsafe { nil })
	mut reused_from_pool := false
	if target.scheme == 'http' {
		if pooled := conn_pool.take_idle_conn(pool_key, now_ns) {
			conn = pooled
			reused_from_pool = true
		}
	}
	if conn == unsafe { nil } {
		conn = dial_pinned_target_failover(target, timeout, mut dns_policy, now_ns) or {
			act_timer.abort_interrupt()
			return err
		}
	}
	mut reuse_conn := false
	defer {
		act_timer.drain_close()
		if reuse_conn && target.scheme == 'http' {
			conn_pool.return_idle_conn(pool_key, mut conn, i64(time.sys_mono_now()), true)
		} else {
			conn.close() or {
				eprintln('[web_tools_net] warn=conn_close_failed err=${err}')
			}
		}
	}
	conn.set_read_timeout(timeout)
	conn.set_write_timeout(timeout)
	is_head := max_bytes == 0
	req_method := if is_head { 'HEAD' } else { 'GET' }
	req_nonce := next_rfc9421_nonce()
	mut req_sb := strings.new_builder(320)
	req_sb.write_string('${req_method} ${target.request_uri} HTTP/1.1\r\n')
	req_sb.write_string('Host: ${target.host_header}\r\n')
	req_sb.write_string('User-Agent: ${user_agent}\r\n')
	req_sb.write_string('X-ESV-Request-Nonce: ${req_nonce}\r\n')
	if ce := cached_opt {
		if ce.etag.len > 0 && is_safe_outbound_header_val(ce.etag) {
			req_sb.write_string('If-None-Match: ${ce.etag}\r\n')
		}
		if ce.last_modified.len > 0 && is_safe_outbound_header_val(ce.last_modified) {
			req_sb.write_string('If-Modified-Since: ${ce.last_modified}\r\n')
		}
	}
	conn_hdr_val := if target.scheme == 'http' { 'keep-alive' } else { 'close' }
	req_sb.write_string('Accept-Encoding: identity\r\n')
	req_sb.write_string('Connection: ${conn_hdr_val}\r\n\r\n')
	req_bytes := req_sb.str().bytes()
	mut header_lines := []string{}
	mut leftover := []u8{}
	mut body_bytes := []u8{}
	mut raw_truncated := false
	mut hdr_meta := ParsedHeaderMeta{}
	mut clean_eof_or_exact := false
	if target.scheme == 'https' {
		mut ssl_conn := ssl.new_ssl_conn(validate: true)!
		defer {
			ssl_conn.shutdown() or {
				eprintln('[web_tools_net] warning: TLS shutdown failed: ${err}')
			}
		}
		ssl_conn.connect(mut conn, target.host)!
		ssl_conn.write(req_bytes)!
		act_timer.mark_uplink_eof(i64(time.sys_mono_now()), i64(timeout))
		if is_head {
			header_lines = probe_http_header_only_bounded(mut ssl_conn, deadline_ns, false)!
			validate_inbound_http_encoding_headers(header_lines)!
			hdr_meta = parse_inbound_response_headers_direct(header_lines)!
		} else {
			header_lines, leftover = read_http_header_block_with_leftover(mut ssl_conn,
				http_max_header_line_bytes, http_max_header_block_bytes, http_max_header_count,
				deadline_ns)!
			validate_inbound_http_encoding_headers(header_lines)!
			hdr_meta = parse_inbound_response_headers_direct(header_lines)!
			if hdr_meta.status_code in [204, 304] || (hdr_meta.status_code >= 100 && hdr_meta.status_code < 200) {
				clean_eof_or_exact = leftover.len == 0
			} else if hdr_meta.is_chunked {
				body_bytes, raw_truncated, clean_eof_or_exact = read_chunked_capped_with_initial(mut ssl_conn,
					leftover, max_bytes, deadline_ns)!
			} else if hdr_meta.has_cl {
				body_bytes, raw_truncated, clean_eof_or_exact = read_exact_cl_capped_with_initial(mut ssl_conn,
					leftover, hdr_meta.cl, max_bytes, deadline_ns)!
			} else {
				body_bytes, raw_truncated = read_all_capped_with_initial(mut ssl_conn, leftover,
					max_bytes, deadline_ns)!
			}
		}
		act_timer.mark_downlink_eof(i64(time.sys_mono_now()), i64(timeout))
	} else {
		for attempt := 0; attempt < 2; attempt++ {
			send_res := send_outbound_http_request_fd(conn.sock.handle, req_bytes, []u8{}) or {
				if reused_from_pool && attempt == 0 {
					conn.close() or {
						eprintln('[web_tools_net] warn=stale_pool_close_failed err=${err}')
					}
					reused_from_pool = false
					conn = dial_pinned_target_failover(target, timeout, mut dns_policy,
						i64(time.sys_mono_now()))!
					continue
				}
				return err
			}
			if send_res <= 0 {
				if reused_from_pool && attempt == 0 {
					conn.close() or {
						eprintln('[web_tools_net] warn=stale_pool_close_failed err=${err}')
					}
					reused_from_pool = false
					conn = dial_pinned_target_failover(target, timeout, mut dns_policy,
						i64(time.sys_mono_now()))!
					continue
				}
				return error('outbound HTTP request sent 0 bytes')
			}
			act_timer.mark_uplink_eof(i64(time.sys_mono_now()), i64(timeout))
			if is_head {
				hl_res := probe_http_header_only_bounded(mut conn, deadline_ns, false) or {
					if reused_from_pool && attempt == 0 {
						conn.close() or {
							eprintln('[web_tools_net] warn=stale_pool_close_failed err=${err}')
						}
						reused_from_pool = false
						conn = dial_pinned_target_failover(target, timeout, mut dns_policy,
							i64(time.sys_mono_now()))!
						continue
					}
					return err
				}
				header_lines = hl_res.clone()
				break
			}
			hl_res_lines, hl_res_leftover := read_http_header_block_with_leftover(mut conn,
				http_max_header_line_bytes, http_max_header_block_bytes, http_max_header_count,
				deadline_ns) or {
				if reused_from_pool && attempt == 0 {
					conn.close() or {
						eprintln('[web_tools_net] warn=stale_pool_close_failed err=${err}')
					}
					reused_from_pool = false
					conn = dial_pinned_target_failover(target, timeout, mut dns_policy,
						i64(time.sys_mono_now()))!
					continue
				}
				return err
			}
			header_lines = hl_res_lines.clone()
			leftover = hl_res_leftover.clone()
			break
		}
		validate_inbound_http_encoding_headers(header_lines)!
		hdr_meta = parse_inbound_response_headers_direct(header_lines)!
		if is_head || hdr_meta.status_code in [204, 304]
			|| (hdr_meta.status_code >= 100 && hdr_meta.status_code < 200) {
			clean_eof_or_exact = leftover.len == 0
		} else if hdr_meta.is_chunked {
			body_bytes, raw_truncated, clean_eof_or_exact = read_chunked_capped_with_initial(mut conn,
				leftover, max_bytes, deadline_ns)!
		} else if hdr_meta.has_cl {
			body_bytes, raw_truncated, clean_eof_or_exact = read_exact_cl_capped_with_initial(mut conn,
				leftover, hdr_meta.cl, max_bytes, deadline_ns)!
		} else {
			body_bytes, raw_truncated = read_all_capped_with_initial(mut conn, leftover, max_bytes,
				deadline_ns)!
		}
		if !hdr_meta.conn_close && clean_eof_or_exact {
			reuse_conn = true
		}
		act_timer.mark_downlink_eof(i64(time.sys_mono_now()), i64(timeout))
	}
	// Construct http.Response directly from parsed header lines + single body string conversion
	// (eliminates raw_resp_sb full-body duplication).
	mut resp_hdr := http.new_header()
	mut resp_hdrs := map[string]string{}
	for hk, hv in hdr_meta.headers {
		header_set_custom_logged(mut resp_hdr, hk, hv)
		resp_hdrs[hk.to_lower()] = hv
	}
	mut resp := http.Response{
		body:        body_bytes.bytestr()
		header:      resp_hdr
		status_code: hdr_meta.status_code
		status_msg:  hdr_meta.status_msg
		http_version: hdr_meta.http_ver.str()
	}
	if resp.status_code == 304 {
		if reval := http_cache.revalidate_304(cache_key, resp_hdrs) {
			resp.status_code = reval.status_code
			resp.body = reval.body
			for k, v in reval.headers {
				header_set_custom_logged(mut resp.header, k, v)
			}
			return PinnedFetchResult{
				resp:      resp
				truncated: reval.body.len > max_bytes
			}
		}
	} else if resp.status_code == 200 && !raw_truncated {
		if target.request_uri == '/robots.txt' {
			robots.put(origin, resp.body, i64(time.sys_mono_now()))
		}
		etag := resp_hdrs['etag'] or { '' }
		last_mod := resp_hdrs['last-modified'] or { '' }
		if etag.len > 0 || last_mod.len > 0 {
			http_cache.put(&HttpCacheEntry{
				url:           cache_key
				status_code:   resp.status_code
				headers:       resp_hdrs
				body:          resp.body
				etag:          etag
				last_modified: last_mod
				byte_size:     resp.body.len + cache_key.len
				protected:     false
			})
		}
	}
	return PinnedFetchResult{
		resp:      resp
		truncated: raw_truncated || resp.body.len > max_bytes
	}
}
