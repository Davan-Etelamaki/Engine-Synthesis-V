module substrate

import crypto.hmac
import crypto.sha256
import os
import sync

// D11-06: Enterprise auth & remote ops:
// - Hot-reloaded SHA-256 http-token + separate METRICS_TOKEN
// - Strict IPv4/IPv6 + IPv4-mapped IPv6 CIDR allowlist
// - HMAC-SHA256 dashboard session cookies with expiry
// - Sliding-window 5/min login rate limiter
// - Native TLS configuration validator
// - SPAKE2-style LAN pairing transcript verifier + mDNS service descriptor
// - Remote SSH control plane (engine-ctl-v1) safe argv builder

pub fn constant_time_eq(a string, b string) bool {
	// Compare fixed-size SHA-256 digests so comparison avoids early length-mismatch return.
	ha := sha256.sum256(a.bytes())
	hb := sha256.sum256(b.bytes())
	mut diff := u8(0)
	for i := 0; i < 32; i++ {
		diff |= ha[i] ^ hb[i]
	}
	return diff == 0
}

pub fn sha256_hex_str(s string) string {
	return sha256.hexhash(s)
}

pub const min_named_admin_key_len = 32
pub const max_named_admin_keys = 64

pub struct HotTokenStore {
pub mut:
	http_token_hash      string
	http_token_hashes    []string
	metrics_token_hash   string
	metrics_token_hashes []string
	admin_write_keys     map[string]string
	admin_read_keys      map[string]string
	reload_count         u64
}

pub fn new_hot_token_store(http_token string, metrics_token string) HotTokenStore {
	http_h := if http_token.len > 0 { sha256_hex_str(http_token) } else { '' }
	metrics_h := if metrics_token.len > 0 { sha256_hex_str(metrics_token) } else { '' }
	return HotTokenStore{
		http_token_hash:      http_h
		http_token_hashes:    if http_h.len > 0 { [http_h] } else { []string{} }
		metrics_token_hash:   metrics_h
		metrics_token_hashes: if metrics_h.len > 0 { [metrics_h] } else { []string{} }
		admin_write_keys:     map[string]string{}
		admin_read_keys:      map[string]string{}
		reload_count:         0
	}
}

fn match_token_hashes_ct(cand_hash string, primary string, extras []string) bool {
	mut matched := false
	if primary.len > 0 && constant_time_eq(cand_hash, primary) {
		matched = true
	}
	for h in extras {
		if h.len > 0 && constant_time_eq(cand_hash, h) {
			matched = true
		}
	}
	return matched
}

pub fn (mut s HotTokenStore) rotate_http_tokens(tokens []string) ! {
	if tokens.len == 0 {
		return error('rotate_http_tokens requires at least one token')
	}
	mut hashes := []string{cap: tokens.len}
	for tok in tokens {
		t := tok.trim_space()
		if t.len == 0 {
			return error('rotate_http_tokens rejects empty token entry')
		}
		hashes << sha256_hex_str(t)
	}
	s.http_token_hash = hashes[0]
	s.http_token_hashes = hashes
	s.reload_count++
}

pub fn (mut s HotTokenStore) rotate_metrics_tokens(tokens []string) ! {
	if tokens.len == 0 {
		return error('rotate_metrics_tokens requires at least one token')
	}
	mut hashes := []string{cap: tokens.len}
	for tok in tokens {
		t := tok.trim_space()
		if t.len == 0 {
			return error('rotate_metrics_tokens rejects empty token entry')
		}
		hashes << sha256_hex_str(t)
	}
	s.metrics_token_hash = hashes[0]
	s.metrics_token_hashes = hashes
	s.reload_count++
}

pub fn (mut s HotTokenStore) register_named_admin_key(name string, raw_key string, writable bool) ! {
	n := name.trim_space()
	k := raw_key.trim_space()
	if n.len == 0 {
		return error('named admin key requires non-empty name')
	}
	if k.len < min_named_admin_key_len {
		return error('named admin key must be at least ${min_named_admin_key_len} characters')
	}
	digest := sha256_hex_str(k)
	if writable {
		if n !in s.admin_write_keys && s.admin_write_keys.len >= max_named_admin_keys {
			return error('named admin write key count exceeds limit ${max_named_admin_keys}')
		}
		s.admin_read_keys.delete(n)
		s.admin_write_keys[n] = digest
	} else {
		if n !in s.admin_read_keys && s.admin_read_keys.len >= max_named_admin_keys {
			return error('named admin read key count exceeds limit ${max_named_admin_keys}')
		}
		s.admin_write_keys.delete(n)
		s.admin_read_keys[n] = digest
	}
}

pub fn (s &HotTokenStore) has_named_admin_keys() bool {
	return s.admin_write_keys.len > 0 || s.admin_read_keys.len > 0
}

// verify_named_admin_key checks candidate against named 32-char admin.{write,read}_keys.
// Write keys satisfy both read and write checks; read keys satisfy read-only checks.
pub fn (s &HotTokenStore) verify_named_admin_key(candidate string, require_write bool) (bool, string) {
	if candidate.len == 0 || (s.admin_write_keys.len == 0 && s.admin_read_keys.len == 0) {
		return false, ''
	}
	cand_hash := sha256_hex_str(candidate)
	mut matched := false
	mut matched_name := ''
	for name, digest in s.admin_write_keys {
		if constant_time_eq(cand_hash, digest) {
			matched = true
			matched_name = name
		}
	}
	if !require_write {
		for name, digest in s.admin_read_keys {
			if constant_time_eq(cand_hash, digest) && !matched {
				matched = true
				matched_name = name
			}
		}
	}
	return matched, matched_name
}

pub fn (s &HotTokenStore) verify_http_token(candidate string) bool {
	if (s.http_token_hash.len == 0 && s.http_token_hashes.len == 0) || candidate.len == 0 {
		return false
	}
	return match_token_hashes_ct(sha256_hex_str(candidate), s.http_token_hash, s.http_token_hashes)
}

pub fn (s &HotTokenStore) verify_metrics_token(candidate string) bool {
	if s.metrics_token_hash.len == 0 && s.metrics_token_hashes.len == 0 {
		return s.verify_http_token(candidate)
	}
	if candidate.len == 0 {
		return false
	}
	return match_token_hashes_ct(sha256_hex_str(candidate), s.metrics_token_hash, s.metrics_token_hashes)
}

pub fn (mut s HotTokenStore) reload_http_token_from_file(path string) ! {
	raw := os.read_file(path)!
	tok := raw.trim_space()
	if tok.len == 0 {
		return error('empty token file: ${path}')
	}
	h := sha256_hex_str(tok)
	s.http_token_hash = h
	s.http_token_hashes = [h]
	s.reload_count++
}

pub struct CidrRule {
pub:
	network  u32
	mask     u32
	prefix   int
	is_v6    bool
	v6_bytes [16]u8
}

fn parse_ipv4_groups(ip string) ![4]u8 {
	parts := ip.trim_space().split('.')
	if parts.len != 4 {
		return error('invalid IPv4 address: ${ip}')
	}
	mut out := [4]u8{}
	for idx, p in parts {
		if p.len == 0 || p.len > 3 {
			return error('invalid IPv4 octet: ${p}')
		}
		for ch in p {
			if ch < `0` || ch > `9` {
				return error('non-digit in IPv4 octet: ${p}')
			}
		}
		v := p.int()
		if v < 0 || v > 255 {
			return error('IPv4 octet out of range: ${p}')
		}
		out[idx] = u8(v)
	}
	return out
}

pub fn parse_ipv4_u32(ip string) !u32 {
	b := parse_ipv4_groups(ip)!
	return (u32(b[0]) << 24) | (u32(b[1]) << 16) | (u32(b[2]) << 8) | u32(b[3])
}

fn parse_ipv6_hextet(seg string) !u16 {
	if seg.len == 0 || seg.len > 4 {
		return error('invalid IPv6 hextet: ${seg}')
	}
	mut val := u16(0)
	for ch in seg {
		d := if ch >= `0` && ch <= `9` {
			u16(ch - `0`)
		} else if ch >= `a` && ch <= `f` {
			u16(ch - `a` + 10)
		} else if ch >= `A` && ch <= `F` {
			u16(ch - `A` + 10)
		} else {
			return error('invalid hex digit in IPv6 hextet: ${seg}')
		}
		val = (val << 4) | d
	}
	return val
}

fn parse_ipv6_side(side string) ![]u16 {
	if side.len == 0 {
		return []u16{}
	}
	parts := side.split(':')
	mut out := []u16{cap: parts.len + 1}
	for idx, p in parts {
		if idx == parts.len - 1 && p.contains('.') {
			v4 := parse_ipv4_groups(p)!
			out << (u16(v4[0]) << 8) | u16(v4[1])
			out << (u16(v4[2]) << 8) | u16(v4[3])
		} else {
			out << parse_ipv6_hextet(p)!
		}
	}
	return out
}

pub fn parse_ipv6_bytes(ip string) ![16]u8 {
	mut s := ip.trim_space()
	if s.starts_with('[') && s.ends_with(']') && s.len >= 2 {
		s = s[1..s.len - 1]
	}
	if z := s.index('%') {
		s = s[..z]
	}
	if s.len == 0 || !s.contains(':') {
		return error('invalid IPv6 address: ${ip}')
	}
	mut hextets := [8]u16{}
	if dbl := s.index('::') {
		if s.index_after('::', dbl + 2) != none {
			return error('multiple :: in IPv6 address: ${ip}')
		}
		left := parse_ipv6_side(s[..dbl])!
		right := parse_ipv6_side(s[dbl + 2..])!
		if left.len + right.len >= 8 {
			return error('too many groups in IPv6 address: ${ip}')
		}
		for i, h in left {
			hextets[i] = h
		}
		rstart := 8 - right.len
		for i, h in right {
			hextets[rstart + i] = h
		}
	} else {
		all := parse_ipv6_side(s)!
		if all.len != 8 {
			return error('expected 8 groups in IPv6 address: ${ip}')
		}
		for i, h in all {
			hextets[i] = h
		}
	}
	mut out := [16]u8{}
	for i := 0; i < 8; i++ {
		out[i * 2] = u8(hextets[i] >> 8)
		out[i * 2 + 1] = u8(hextets[i] & 0xff)
	}
	return out
}

fn is_ipv4_mapped_v6(b [16]u8) bool {
	for i := 0; i < 10; i++ {
		if b[i] != 0 {
			return false
		}
	}
	return b[10] == 0xff && b[11] == 0xff
}

fn ipv4_mapped_u32(b [16]u8) u32 {
	return (u32(b[12]) << 24) | (u32(b[13]) << 16) | (u32(b[14]) << 8) | u32(b[15])
}

fn ipv4_to_mapped_v6(ip u32) [16]u8 {
	mut out := [16]u8{}
	out[10] = 0xff
	out[11] = 0xff
	out[12] = u8((ip >> 24) & 0xff)
	out[13] = u8((ip >> 16) & 0xff)
	out[14] = u8((ip >> 8) & 0xff)
	out[15] = u8(ip & 0xff)
	return out
}

fn v6_prefix_match(addr [16]u8, net_bytes [16]u8, prefix int) bool {
	full_bytes := prefix / 8
	rem_bits := prefix % 8
	for i := 0; i < full_bytes; i++ {
		if addr[i] != net_bytes[i] {
			return false
		}
	}
	if rem_bits > 0 {
		mask := u8(0xff << (8 - rem_bits))
		if (addr[full_bytes] & mask) != (net_bytes[full_bytes] & mask) {
			return false
		}
	}
	return true
}

pub fn parse_cidr(cidr string) !CidrRule {
	trimmed := cidr.trim_space()
	if !trimmed.contains('/') {
		if trimmed.contains(':') {
			b := parse_ipv6_bytes(trimmed)!
			return CidrRule{
				prefix:   128
				is_v6:    true
				v6_bytes: b
			}
		}
		ip := parse_ipv4_u32(trimmed)!
		return CidrRule{
			network: ip
			mask:    u32(0xffffffff)
			prefix:  32
		}
	}
	ip_part := trimmed.all_before('/')
	pref_part := trimmed.all_after('/')
	if pref_part.len == 0 || pref_part.len > 3 {
		return error('invalid CIDR prefix: ${cidr}')
	}
	for ch in pref_part {
		if ch < `0` || ch > `9` {
			return error('non-digit CIDR prefix: ${cidr}')
		}
	}
	prefix := pref_part.int()
	if ip_part.contains(':') {
		if prefix < 0 || prefix > 128 {
			return error('IPv6 CIDR prefix out of range: ${prefix}')
		}
		b := parse_ipv6_bytes(ip_part)!
		mut masked := [16]u8{}
		full_bytes := prefix / 8
		rem_bits := prefix % 8
		for i := 0; i < full_bytes; i++ {
			masked[i] = b[i]
		}
		if rem_bits > 0 {
			m := u8(0xff << (8 - rem_bits))
			masked[full_bytes] = b[full_bytes] & m
		}
		return CidrRule{
			prefix:   prefix
			is_v6:    true
			v6_bytes: masked
		}
	}
	if prefix < 0 || prefix > 32 {
		return error('CIDR prefix out of range: ${prefix}')
	}
	ip := parse_ipv4_u32(ip_part)!
	mask := if prefix == 0 { u32(0) } else { u32(0xffffffff) << u32(32 - prefix) }
	return CidrRule{
		network: ip & mask
		mask:    mask
		prefix:  prefix
	}
}

pub fn parse_cidr_list(csv string) ![]CidrRule {
	if csv.trim_space().len == 0 {
		return []CidrRule{}
	}
	mut out := []CidrRule{}
	for item in csv.split(',') {
		t := item.trim_space()
		if t.len == 0 {
			continue
		}
		out << parse_cidr(t)!
	}
	return out
}

pub fn cidr_allows_ip(rules []CidrRule, ip string) bool {
	if rules.len == 0 {
		return true
	}
	mut clean := ip.trim_space()
	if clean.starts_with('[') && clean.ends_with(']') && clean.len >= 2 {
		clean = clean[1..clean.len - 1]
	}
	if clean.contains(':') {
		v6 := parse_ipv6_bytes(clean) or {
			eprintln('[auth] err=invalid_ipv6_cidr_probe')
			return false
		}
		mapped_v4 := is_ipv4_mapped_v6(v6)
		v4_addr := if mapped_v4 { ipv4_mapped_u32(v6) } else { u32(0) }
		for r in rules {
			if r.is_v6 {
				if v6_prefix_match(v6, r.v6_bytes, r.prefix) {
					return true
				}
			} else if mapped_v4 && (v4_addr & r.mask) == r.network {
				return true
			}
		}
		return false
	}
	addr := parse_ipv4_u32(clean) or {
		eprintln('[auth] err=invalid_ipv4_cidr_probe')
		return false
	}
	mapped := ipv4_to_mapped_v6(addr)
	for r in rules {
		if r.is_v6 {
			if v6_prefix_match(mapped, r.v6_bytes, r.prefix) {
				return true
			}
		} else if (addr & r.mask) == r.network {
			return true
		}
	}
	return false
}

pub struct HmacCookieSigner {
pub:
	secret       string
	prev_secrets []string
}

pub fn (s &HmacCookieSigner) sign_session(user string, expires_unix i64) !string {
	if s.secret.len < 16 {
		return error('HMAC cookie secret must be >= 16 bytes')
	}
	payload := '${user}:${expires_unix}'
	mac := hmac.new(s.secret.bytes(), payload.bytes(), sha256.sum, sha256.block_size)
	return '${payload}.${mac.hex()}'
}

pub fn (s &HmacCookieSigner) verify_session(cookie string, now_unix i64) bool {
	if s.secret.len < 16 || !cookie.contains('.') {
		return false
	}
	payload := cookie.all_before_last('.')
	sig := cookie.all_after_last('.')
	if payload.len == 0 || sig.len != 64 {
		return false
	}
	mut matched := false
	expected := hmac.new(s.secret.bytes(), payload.bytes(), sha256.sum, sha256.block_size).hex()
	if constant_time_eq(sig, expected) {
		matched = true
	}
	for prev in s.prev_secrets {
		if prev.len >= 16 {
			prev_exp := hmac.new(prev.bytes(), payload.bytes(), sha256.sum, sha256.block_size).hex()
			if constant_time_eq(sig, prev_exp) {
				matched = true
			}
		}
	}
	if !matched {
		return false
	}
	if !payload.contains(':') {
		return false
	}
	exp_str := payload.all_after_last(':')
	exp := exp_str.i64()
	return exp > now_unix
}

const max_login_rate_limiter_ips = 16384

pub struct LoginRateLimiter {
mut:
	mu sync.Mutex
pub mut:
	max_attempts int = 5
	window_s     i64 = 60
	max_ips      int = max_login_rate_limiter_ips
	attempts     map[string][]i64
}

pub fn new_login_rate_limiter(max_attempts int, window_s i64) LoginRateLimiter {
	return LoginRateLimiter{
		max_attempts: if max_attempts > 0 { max_attempts } else { 5 }
		window_s:     if window_s > 0 { window_s } else { 60 }
		max_ips:      max_login_rate_limiter_ips
		attempts:     map[string][]i64{}
	}
}

pub fn (mut l LoginRateLimiter) allow_attempt(client_ip string, now_s i64) bool {
	l.mu.@lock()
	defer {
		l.mu.unlock()
	}
	cutoff := now_s - l.window_s
	ip_cap := if l.max_ips > 0 { l.max_ips } else { max_login_rate_limiter_ips }
	if client_ip !in l.attempts && l.attempts.len >= ip_cap {
		mut expired_keys := []string{}
		for ip, list in l.attempts {
			mut any_live := false
			for ts in list {
				if ts > cutoff {
					any_live = true
					break
				}
			}
			if !any_live {
				expired_keys << ip
			}
		}
		for ek in expired_keys {
			l.attempts.delete(ek)
		}
		if l.attempts.len >= ip_cap {
			return false
		}
	}
	prev := l.attempts[client_ip]
	mut kept := []i64{cap: prev.len + 1}
	for ts in prev {
		if ts > cutoff {
			kept << ts
		}
	}
	if kept.len >= l.max_attempts {
		l.attempts[client_ip] = kept
		return false
	}
	kept << now_s
	l.attempts[client_ip] = kept
	return true
}

pub struct TlsConfig {
pub:
	cert_path    string
	key_path     string
	ca_path      string
	min_version  string = '1.3'
	require_mtls bool
}

pub fn validate_tls_config(cfg TlsConfig) ! {
	if cfg.cert_path.len == 0 && cfg.key_path.len == 0 {
		if cfg.require_mtls {
			return error('mTLS requires cert_path and key_path')
		}
		return
	}
	if cfg.cert_path.len == 0 || cfg.key_path.len == 0 {
		return error('both tls_cert_path and tls_key_path must be set together')
	}
	if cfg.min_version !in ['1.2', '1.3'] {
		return error('unsupported TLS min_version: ${cfg.min_version}')
	}
	if cfg.require_mtls && cfg.ca_path.len == 0 {
		return error('mTLS enabled without ca_path')
	}
}

pub struct Spake2PairingSession {
pub:
	pin_code     string
	client_nonce string
	server_nonce string
	service_name string
	port         int
}

pub fn (p &Spake2PairingSession) transcript_commitment() !string {
	if p.pin_code.len != 6 {
		return error('SPAKE2 pairing PIN must be 6 digits')
	}
	for ch in p.pin_code {
		if ch < `0` || ch > `9` {
			return error('SPAKE2 pairing PIN must be numeric')
		}
	}
	if p.client_nonce.len < 8 || p.server_nonce.len < 8 {
		return error('SPAKE2 nonces must be >= 8 chars')
	}
	return sha256_hex_str('esv-spake2-v1|${p.pin_code}|${p.client_nonce}|${p.server_nonce}')
}

pub fn (p &Spake2PairingSession) verify_peer_commitment(peer_hex string) bool {
	mine := p.transcript_commitment() or {
		eprintln('[auth] err=spake2_commitment_failed')
		return false
	}
	return constant_time_eq(mine, peer_hex)
}

pub fn (p &Spake2PairingSession) mdns_service_record() string {
	return '${p.service_name}._esv._tcp.local. SRV 0 0 ${p.port} ${p.service_name}.local.'
}

pub enum RemoteCtlAction {
	status
	health
	reload
	drain
	version
}

pub fn build_engine_ctl_ssh_args(host string, user string, port int, action RemoteCtlAction) ![]string {
	h := host.trim_space()
	u := user.trim_space()
	if h.len == 0 || u.len == 0 {
		return error('host and user are required for remote SSH control')
	}
	if port < 1 || port > 65535 {
		return error('invalid SSH port: ${port}')
	}
	for s in [h, u] {
		for ch in s {
			ok := (ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) || (ch >= `0` && ch <= `9`) || ch in [
				`.`,
				`-`,
				`_`,
			]
			if !ok {
				return error('rejected unsafe character in SSH target: ${s}')
			}
		}
	}
	subcmd := match action {
		.status { 'status' }
		.health { 'health' }
		.reload { 'reload' }
		.drain { 'drain' }
		.version { 'version' }
	}
	return [
		'-o',
		'BatchMode=yes',
		'-o',
		'StrictHostKeyChecking=yes',
		'-o',
		'ConnectTimeout=5',
		'-p',
		'${port}',
		'${u}@${h}',
		'engine-ctl-v1',
		subcmd,
	]
}

pub enum ApiKeyScope {
	read
	inference
	admin
}

pub struct ScopedApiKey {
pub:
	key_hash string
	scopes   []ApiKeyScope
	label    string
}

pub const max_scoped_api_keys = 1024

pub struct ScopedApiKeyStore {
pub mut:
	keys []ScopedApiKey
}

pub fn new_scoped_api_key_store() ScopedApiKeyStore {
	return ScopedApiKeyStore{
		keys: []ScopedApiKey{}
	}
}

pub fn (mut s ScopedApiKeyStore) register_key(raw_key string, scopes []ApiKeyScope, label string) {
	trimmed := raw_key.trim_space()
	if trimmed.len == 0 || scopes.len == 0 {
		return
	}
	if s.keys.len >= max_scoped_api_keys {
		s.keys.delete(0)
	}
	s.keys << ScopedApiKey{
		key_hash: sha256_hex_str(trimmed)
		scopes:   scopes.clone()
		label:    label
	}
}

pub fn (s &ScopedApiKeyStore) is_configured() bool {
	return s.keys.len > 0
}

fn scope_satisfies(granted ApiKeyScope, required ApiKeyScope) bool {
	return match granted {
		.admin { true }
		.inference { required == .inference || required == .read }
		.read { required == .read }
	}
}

// authorize_status checks `presented_key` against registered scoped keys.
// Returns (key_recognized, scope_allowed).
pub fn (s &ScopedApiKeyStore) authorize_status(presented_key string, required ApiKeyScope) (bool, bool) {
	if s.keys.len == 0 {
		return true, true
	}
	trimmed := presented_key.trim_space()
	if trimmed.len == 0 {
		return false, false
	}
	cand_hash := sha256_hex_str(trimmed)
	for k in s.keys {
		if constant_time_eq(cand_hash, k.key_hash) {
			for sc in k.scopes {
				if scope_satisfies(sc, required) {
					return true, true
				}
			}
			return true, false
		}
	}
	return false, false
}

pub fn (s &ScopedApiKeyStore) authorize(presented_key string, required ApiKeyScope) bool {
	recognized, allowed := s.authorize_status(presented_key, required)
	return recognized && allowed
}

pub fn required_scope_for_route(method string, raw_path string) ApiKeyScope {
	m := method.trim_space().to_upper()
	p := if raw_path.len > 1 { raw_path.trim_right('/') } else { raw_path }
	if p.starts_with('/admin') || p.starts_with('/v1/admin') || p.starts_with('/v1/runtime')
		|| p.starts_with('/v1/mcp/hub')
		|| p in ['/knobs', '/v1/knobs', '/loop_count', '/sleep', '/wake', '/v1/cache/clear',
			'/v1/cache/release', '/v1/kv/import', '/v1/kv/pivot', '/v1/supervisor/pause',
			'/v1/supervisor/resume', '/v1/supervisor/restart', '/settings', '/config', '/load',
			'/unload', '/sleep/checkpoint', '/wake/checkpoint', '/v1/vram', '/v1/proxy/learn-400',
			'/debug/kernel-coverage/reset', '/v1/laya/control', '/v1/narrator/control',
			'/v1/shadow/control'] {
		return .admin
	}
	if p.starts_with('/slots/') && m == 'POST' {
		return .admin
	}
	if p.starts_with('/v1/cache/run/') && m == 'DELETE' {
		return .admin
	}
	if p.starts_with('/api/v1/instances') && m in ['POST', 'PUT', 'PATCH', 'DELETE'] {
		return .admin
	}
	if p == '/api/download' && m == 'POST' {
		return .admin
	}
	if p.starts_with('/tool-media/') && m == 'POST' {
		return .admin
	}
	if p == '/v1/extensions' && m == 'POST' {
		return .admin
	}
	if p == '/v1/snapshots' && m in ['POST', 'DELETE'] {
		return .admin
	}
	if p.starts_with('/v1/responses/') && m == 'DELETE' {
		return .admin
	}
	if p in ['/v1/image/assets/upload', '/v1/image/models/load', '/v1/image/models/unload',
		'/v1/image/refresh', '/sdapi/v1/interrupt', '/v1/kv/export'] {
		return .admin
	}
	if (p == '/v1/image/assets' || p == '/sdapi/v1/options') && m != 'GET' && m != 'HEAD' {
		return .admin
	}
	if p in ['/v1/chat/completions', '/v1/completions', '/v1/responses', '/v1/messages',
		'/v1/v1/messages', '/v1/embeddings', '/v1/rerank', '/v1/decisions', '/v1/systemone', '/evaluate',
		'/v1/prewarm', '/compact', '/v1/compact', '/v1/ws/prefill', '/v1/responses/compact',
		'/v1/consensus/select', '/v1/audio/transcriptions', '/v1/audio/speech', '/v1/images/generations',
		'/v1/images/edits', '/v1/image/preprocess', '/v1/image/postprocess', '/v1/image/loopback',
		'/v1/image/prompt-assist', '/v1/image/tokenize', '/v1/image/ops', '/v1/image/agent/edit',
		'/v1/image/agent/commit', '/v1/image/agent/steer', '/doc/extract', '/sdapi/v1/txt2img',
		'/sdapi/v1/img2img'] {
		return .inference
	}
	// /mcp enforces per-tool scopes inside dispatch_mcp_tool (.admin for esv_knobs_set/esv_benchmark,
	// .inference for esv_prewarm, .read for read-only tools and discovery methods).
	if p in ['/mcp', '/tokenize', '/v1/tokenize', '/detokenize', '/v1/detokenize', '/apply-template',
		'/v1/apply-template', '/v1/responses/input_tokens', '/v1/messages/count_tokens',
		'/v1/v1/messages/count_tokens', '/v1/cache/peek', '/api/show', '/api/hf/search',
		'/api/hf/models', '/v1/proxy/route', '/v1/image/prompt-assist/status'] {
		return .read
	}
	if m in ['POST', 'PUT', 'PATCH', 'DELETE'] {
		return .admin
	}
	return .read
}

// ============================================================================
// Security Subset (A1-#111): Policy Dir SHA-256 Integrity, AF_VSOCK Deny,
// Dual-Cuckoo AntiReplayWindow, and NO_PROXY Loopback Bypass
// ============================================================================

fn collect_policy_dir_files(base string, rel string, mut out []string) ! {
	cur := if rel.len == 0 { base } else { os.join_path(base, rel) }
	entries := os.ls(cur)!
	for name in entries {
		child_rel := if rel.len == 0 { name } else { '${rel}/${name}' }
		full := os.join_path(base, child_rel)
		if os.is_link(full) {
			return error('policy directory rejects symlink: ${child_rel}')
		}
		if os.is_dir(full) {
			collect_policy_dir_files(base, child_rel, mut out)!
		} else if os.is_file(full) {
			out << child_rel
		}
	}
}

// compute_dir_sha256_manifest hashes every regular file under dir_path in sorted
// relative path order, rejecting symlinks fail-closed.
pub fn compute_dir_sha256_manifest(dir_path string) !string {
	if dir_path.trim_space().len == 0 || !os.is_dir(dir_path) {
		return error('policy directory does not exist: ${dir_path}')
	}
	if os.is_link(dir_path) {
		return error('policy directory root must not be a symlink: ${dir_path}')
	}
	mut files := []string{}
	collect_policy_dir_files(dir_path, '', mut files)!
	files.sort()
	mut agg := sha256.new()
	for rel in files {
		full := os.join_path(dir_path, rel)
		data := os.read_bytes(full)!
		fh := sha256.sum256(data).hex()
		rec := '${rel}\x00${data.len}\x00${fh}\n'
		agg.write(rec.bytes())!
	}
	return agg.sum([]).hex()
}

pub fn verify_dir_sha256_manifest(dir_path string, expected_hex string) ! {
	exp := expected_hex.trim_space().to_lower()
	if exp.len != 64 {
		return error('expected policy manifest SHA-256 must be 64 hex chars')
	}
	actual := compute_dir_sha256_manifest(dir_path)!
	if !constant_time_eq(actual, exp) {
		return error('policy directory integrity check failed')
	}
}

pub const af_vsock_family = 40

pub fn validate_socket_family_allowed(family int) ! {
	if family == af_vsock_family {
		return error('seccomp_denied: AF_VSOCK sockets are forbidden')
	}
}

pub fn seccomp_af_vsock_deny_rule_json() string {
	return '{"names":["socket"],"action":"SCMP_ACT_ERRNO","errnoRet":1,"args":[{"index":0,"value":${af_vsock_family},"op":"SCMP_CMP_EQ"}]}'
}

fn cuckoo_alt_index_hash(fp u64) u64 {
	mut z := fp + u64(0x9e3779b97f4a7c15)
	z = (z ^ (z >> 30)) * u64(0xbf58476d1ce4e5b9)
	z = (z ^ (z >> 27)) * u64(0x94d049bb133111eb)
	z = z ^ (z >> 31)
	return if z == 0 { u64(1) } else { z }
}

fn cuckoo_fingerprint(nonce string, tag u8) u64 {
	mut pre := []u8{cap: nonce.len + 2}
	pre << tag
	pre << u8(0)
	pre << nonce.bytes()
	d := sha256.sum256(pre)
	mut h0 := u64(0)
	for i in 0 .. 8 {
		h0 = (h0 << 8) | u64(d[i])
	}
	return if h0 == 0 { u64(1) } else { h0 }
}

// AntiReplayWindow implements a bounded dual-table cuckoo nonce filter with
// generation rotation (prevents unbounded map growth while blocking active replays).
pub struct AntiReplayWindow {
mut:
	mu   sync.Mutex
	mask u64
	t0   []u64
	t1   []u64
	p0   []u64
	p1   []u64
	used int
	cap  int
}

pub fn new_anti_replay_window(capacity int) AntiReplayWindow {
	mut sz := 16
	target := if capacity > 16 { capacity } else { 16 }
	for sz < target {
		sz <<= 1
	}
	return AntiReplayWindow{
		mask: u64(sz - 1)
		t0:   []u64{len: sz}
		t1:   []u64{len: sz}
		p0:   []u64{len: sz}
		p1:   []u64{len: sz}
		cap:  sz
	}
}

fn cuckoo_contains(t0 []u64, t1 []u64, mask u64, fp u64) bool {
	i0 := int(fp & mask)
	i1 := int(cuckoo_alt_index_hash(fp) & mask)
	return t0[i0] == fp || t1[i1] == fp
}

// check_and_insert returns false if nonce was seen in the current or previous window.
pub fn (mut w AntiReplayWindow) check_and_insert(nonce string) bool {
	if nonce.len == 0 {
		return false
	}
	fp := cuckoo_fingerprint(nonce, 1)
	w.mu.@lock()
	defer {
		w.mu.unlock()
	}
	if cuckoo_contains(w.t0, w.t1, w.mask, fp)
		|| cuckoo_contains(w.p0, w.p1, w.mask, fp) {
		return false
	}
	if w.used >= w.cap / 2 {
		w.p0 = w.t0.clone()
		w.p1 = w.t1.clone()
		w.t0 = []u64{len: w.cap}
		w.t1 = []u64{len: w.cap}
		w.t0[int(fp & w.mask)] = fp
		w.used = 1
		return true
	}
	i0_fast := int(fp & w.mask)
	if w.t0[i0_fast] == 0 {
		w.t0[i0_fast] = fp
		w.used++
		return true
	}
	i1_fast := int(cuckoo_alt_index_hash(fp) & w.mask)
	if w.t1[i1_fast] == 0 {
		w.t1[i1_fast] = fp
		w.used++
		return true
	}
	// Snapshot before kicking so failed cuckoo placement rotates with zero dropped nonces.
	orig_t0 := w.t0.clone()
	orig_t1 := w.t1.clone()
	mut cur_fp := fp
	mut placed := false
	for kick := 0; kick < 8; kick++ {
		i0 := int(cur_fp & w.mask)
		if w.t0[i0] == 0 {
			w.t0[i0] = cur_fp
			placed = true
			break
		}
		i1 := int(cuckoo_alt_index_hash(cur_fp) & w.mask)
		if w.t1[i1] == 0 {
			w.t1[i1] = cur_fp
			placed = true
			break
		}
		ev := w.t0[i0]
		w.t0[i0] = cur_fp
		cur_fp = ev
	}
	if !placed {
		w.p0 = orig_t0
		w.p1 = orig_t1
		w.t0 = []u64{len: w.cap}
		w.t1 = []u64{len: w.cap}
		w.t0[int(fp & w.mask)] = fp
		w.used = 1
		return true
	}
	w.used++
	return true
}

fn strip_host_port_for_noproxy(raw string) string {
	mut h := raw.trim_space().to_lower()
	if h.starts_with('[') {
		if close := h.index(']') {
			return h[1..close]
		}
		return h
	}
	if colon := h.last_index(':') {
		if first_colon := h.index(':') {
			if first_colon == colon {
				return h[..colon]
			}
		}
	}
	return h
}

// should_bypass_proxy_for_host always bypasses literal loopback hosts and matches
// NO_PROXY wildcard, exact, leading-dot domain suffix, and CIDR rules.
pub fn should_bypass_proxy_for_host(raw_host string, no_proxy_env string) bool {
	h := strip_host_port_for_noproxy(raw_host).trim_right('.')
	if h.len == 0 {
		return false
	}
	if h == 'localhost' || h == '::1' || h == '127.0.0.1' {
		return true
	}
	if v4 := parse_ipv4_u32(h) {
		if (v4 >> 24) == 127 {
			return true
		}
	}
	for raw_item in no_proxy_env.split(',') {
		item := raw_item.trim_space().to_lower()
		if item.len == 0 {
			continue
		}
		if item == '*' {
			return true
		}
		if item.contains('/') {
			if rule := parse_cidr(item) {
				if cidr_allows_ip([rule], h) {
					return true
				}
			}
			continue
		}
		pat := strip_host_port_for_noproxy(item).trim_right('.')
		if h == pat {
			return true
		}
		if pat.starts_with('.') {
			if h.ends_with(pat) || h == pat[1..] {
				return true
			}
		} else if h.ends_with('.${pat}') {
			return true
		}
	}
	return false
}
