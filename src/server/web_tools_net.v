module server

import io
import net
import net.http
import net.ssl
import strings
import time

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
	mut authority := rest[..auth_end]
	if at_idx := authority.last_index('@') {
		authority = authority[at_idx + 1..]
	}
	if authority.len == 0 {
		return error('URL has no host')
	}
	default_port := if scheme == 'https' { 443 } else { 80 }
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
		p_str := authority[colon_idx + 1..]
		port = parse_strict_port(p_str)!
	} else {
		host = authority.trim_space()
	}
	if host.len == 0 {
		return error('URL has no host')
	}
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
	mut out := []u8{cap: 4096}
	mut buf := [8192]u8{}
	mut truncated := false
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
	cache_key := '${target.scheme}://${target.host_header}${target.request_uri}'
	mut http_cache := unsafe { global_http_fetch_cache }
	cached_opt := http_cache.get(cache_key)
	timeout := 10 * time.second
	deadline_ns := time.sys_mono_now() + i64(timeout)
	mut conn := &net.TcpConn(unsafe { nil })
	mut last_dial_err := ''
	for cand in target.pinned_ips {
		dial_addr := if cand.is_v6 {
			'[${cand.ip}]:${target.port}'
		} else {
			'${cand.ip}:${target.port}'
		}
		if c := net.dial_tcp(dial_addr) {
			conn = c
			break
		} else {
			last_dial_err = err.msg()
		}
	}
	if conn == unsafe { nil } {
		return error('tcp dial failed: ${last_dial_err}')
	}
	defer {
		conn.close() or {}
	}
	conn.set_read_timeout(timeout)
	conn.set_write_timeout(timeout)
	req_nonce := next_rfc9421_nonce()
	mut req_sb := strings.new_builder(320)
	req_sb.write_string('GET ${target.request_uri} HTTP/1.1\r\n')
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
	req_sb.write_string('Accept-Encoding: identity\r\n')
	req_sb.write_string('Connection: close\r\n\r\n')
	req_bytes := req_sb.str().bytes()
	mut header_lines := []string{}
	mut body_bytes := []u8{}
	mut raw_truncated := false
	if target.scheme == 'https' {
		mut ssl_conn := ssl.new_ssl_conn(validate: true)!
		defer {
			ssl_conn.shutdown() or {
				eprintln('[web_tools_net] warning: TLS shutdown failed: ${err}')
			}
		}
		ssl_conn.connect(mut conn, target.host)!
		ssl_conn.write(req_bytes)!
		header_lines = read_http_header_block_bounded(mut ssl_conn, http_max_header_line_bytes,
			http_max_header_block_bytes, http_max_header_count, deadline_ns)!
		body_bytes, raw_truncated = read_all_capped_ex(mut ssl_conn, max_bytes, deadline_ns)!
	} else {
		conn.write(req_bytes)!
		header_lines = read_http_header_block_bounded(mut conn, http_max_header_line_bytes,
			http_max_header_block_bytes, http_max_header_count, deadline_ns)!
		body_bytes, raw_truncated = read_all_capped_ex(mut conn, max_bytes, deadline_ns)!
	}
	if header_lines.len == 0 {
		return error('empty response from origin')
	}
	mut raw_resp_sb := strings.new_builder(header_lines.len * 32 + body_bytes.len + 8)
	for hl in header_lines {
		raw_resp_sb.write_string(hl)
		raw_resp_sb.write_string('\r\n')
	}
	raw_resp_sb.write_string('\r\n')
	raw_resp_sb.write_string(body_bytes.bytestr())
	mut resp := http.parse_response(raw_resp_sb.str())!
	mut resp_hdrs := map[string]string{}
	for k in resp.header.keys() {
		if v := resp.header.get_custom(k) {
			resp_hdrs[k.to_lower()] = v
		}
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
