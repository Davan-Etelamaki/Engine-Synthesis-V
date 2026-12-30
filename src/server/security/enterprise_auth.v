module security

import contracts
import crypto.hmac
import crypto.pbkdf2
import crypto.rand as crand
import crypto.sha256
import os
import strings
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
	mut ab := a.bytes()
	mut bb := b.bytes()
	defer {
		shred_bytes(mut ab)
		shred_bytes(mut bb)
	}
	ha := sha256.sum256(ab)
	hb := sha256.sum256(bb)
	mut diff := u8(0)
	for i := 0; i < 32; i++ {
		diff |= ha[i] ^ hb[i]
	}
	return diff == 0
}

pub fn sha256_hex_str(s string) string {
	mut sb := s.bytes()
	defer {
		shred_bytes(mut sb)
	}
	return sha256.sum256(sb).hex()
}

pub const min_named_admin_key_len = 32
pub const max_named_admin_keys = 64

pub struct HotTokenStore {
mut:
	mu &sync.Mutex = sync.new_mutex()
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
		mu:                   sync.new_mutex()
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
	mut mu := s.mu
	mu.@lock()
	s.http_token_hash = hashes[0]
	s.http_token_hashes = hashes
	s.reload_count++
	mu.unlock()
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
	mut mu := s.mu
	mu.@lock()
	s.metrics_token_hash = hashes[0]
	s.metrics_token_hashes = hashes
	s.reload_count++
	mu.unlock()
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
	mut mu := s.mu
	mu.@lock()
	defer {
		mu.unlock()
	}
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
	mut mu := s.mu
	mu.@lock()
	has_any := s.admin_write_keys.len > 0 || s.admin_read_keys.len > 0
	mu.unlock()
	return has_any
}

// verify_named_admin_key checks candidate against named 32-char admin.{write,read}_keys.
// Write keys satisfy both read and write checks; read keys satisfy read-only checks.
pub fn (s &HotTokenStore) verify_named_admin_key(candidate string, require_write bool) (bool, string) {
	if candidate.len == 0 {
		return false, ''
	}
	mut mu := s.mu
	mu.@lock()
	if s.admin_write_keys.len == 0 && s.admin_read_keys.len == 0 {
		mu.unlock()
		return false, ''
	}
	write_snap := s.admin_write_keys.clone()
	read_snap := if require_write { map[string]string{} } else { s.admin_read_keys.clone() }
	mu.unlock()
	cand_hash := sha256_hex_str(candidate)
	mut matched := false
	mut matched_name := ''
	for name, digest in write_snap {
		if constant_time_eq(cand_hash, digest) {
			matched = true
			matched_name = name
		}
	}
	if !require_write {
		for name, digest in read_snap {
			if constant_time_eq(cand_hash, digest) && !matched {
				matched = true
				matched_name = name
			}
		}
	}
	return matched, matched_name
}

pub fn (s &HotTokenStore) verify_http_token(candidate string) bool {
	if candidate.len == 0 {
		return false
	}
	mut mu := s.mu
	mu.@lock()
	primary := s.http_token_hash
	extras := s.http_token_hashes.clone()
	mu.unlock()
	if primary.len == 0 && extras.len == 0 {
		return false
	}
	return match_token_hashes_ct(sha256_hex_str(candidate), primary, extras)
}

pub fn (s &HotTokenStore) verify_metrics_token(candidate string) bool {
	if candidate.len == 0 {
		return false
	}
	mut mu := s.mu
	mu.@lock()
	m_primary := s.metrics_token_hash
	m_extras := s.metrics_token_hashes.clone()
	mu.unlock()
	if m_primary.len == 0 && m_extras.len == 0 {
		return s.verify_http_token(candidate)
	}
	return match_token_hashes_ct(sha256_hex_str(candidate), m_primary, m_extras)
}

pub fn (mut s HotTokenStore) reload_http_token_from_file(path string) ! {
	raw := os.read_file(path)!
	tok := raw.trim_space()
	if tok.len == 0 {
		return error('empty token file: ${path}')
	}
	h := sha256_hex_str(tok)
	mut mu := s.mu
	mu.@lock()
	s.http_token_hash = h
	s.http_token_hashes = [h]
	s.reload_count++
	mu.unlock()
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
	return contracts.parse_ipv4_groups(ip)
}

pub fn parse_ipv4_u32(ip string) !u32 {
	b := parse_ipv4_groups(ip)!
	return (u32(b[0]) << 24) | (u32(b[1]) << 16) | (u32(b[2]) << 8) | u32(b[3])
}

pub fn parse_ipv6_bytes(ip string) ![16]u8 {
	return contracts.parse_ipv6_bytes(ip)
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
	r := contracts.parse_cidr_dto(cidr)!
	return CidrRule{
		network:  r.network
		mask:     r.mask
		prefix:   r.prefix
		is_v6:    r.is_v6
		v6_bytes: r.v6_bytes
	}
}

pub fn parse_cidr_list(csv string) ![]CidrRule {
	dtos := contracts.parse_cidr_list_dto(csv)!
	mut out := []CidrRule{cap: dtos.len}
	for r in dtos {
		out << CidrRule{
			network:  r.network
			mask:     r.mask
			prefix:   r.prefix
			is_v6:    r.is_v6
			v6_bytes: r.v6_bytes
		}
	}
	return out
}

// cidr_allows_ip checks whether `ip` matches any CIDR allowlist rule.
// Fails closed (returns false) quietly on unparseable/non-IP inputs such as DNS hostnames
// from NO_PROXY checks or untrusted X-Forwarded-For hops; literal peer-IP callers
// (main_bootstrap.v, router_transport.v) enforce 403 rejection and log peer_ip/denial diagnostics.
pub fn cidr_allows_ip(rules []CidrRule, ip string) bool {
	if rules.len == 0 {
		return true
	}
	mut clean := ip.trim_space()
	if clean.starts_with('[') && clean.ends_with(']') && clean.len >= 2 {
		clean = clean[1..clean.len - 1]
	}
	if clean.contains(':') {
		if v6 := parse_ipv6_bytes(clean) {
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
		}
		return false
	}
	if addr := parse_ipv4_u32(clean) {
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
	}
	return false
}

const hmac_cookie_version = 'v1'
const hmac_cookie_max_payload_bytes = 512
const hmac_cookie_max_total_bytes = hmac_cookie_max_payload_bytes + 1 + 64
const max_i64_u = u64(0x7fffffffffffffff)
const pairing_kdf_iterations = 100_000
const pairing_max_failed_attempts = 5
pub const default_anti_replay_ttl_s = i64(300)

fn enterprise_csprng_bytes(n int) []u8 {
	if n <= 0 {
		return []u8{}
	}
	return crand.bytes(n) or {
		mut f := os.open('/dev/urandom') or {
			panic('enterprise_auth: CSPRNG unavailable')
		}
		defer {
			f.close()
		}
		mut buf := []u8{len: n}
		mut off := 0
		for off < n {
			got := f.read(mut buf[off..]) or {
				panic('enterprise_auth: CSPRNG read failed')
			}
			if got <= 0 {
				panic('enterprise_auth: unexpected EOF reading /dev/urandom')
			}
			off += got
		}
		buf
	}
}

fn parse_strict_ascii_u64(s string) !u64 {
	if s.len == 0 || s.len > 20 {
		return error('invalid integer length')
	}
	if s.len > 1 && s[0] == `0` {
		return error('leading zero rejected')
	}
	mut v := u64(0)
	max_u := ~u64(0)
	for b in s.bytes() {
		if b < `0` || b > `9` {
			return error('non-ASCII digit')
		}
		d := u64(b - `0`)
		if v > (max_u - d) / 10 {
			return error('integer overflow')
		}
		v = v * 10 + d
	}
	return v
}

fn parse_strict_ascii_i64(s string) !i64 {
	if s.len == 0 || s.len > 19 {
		return error('invalid integer length')
	}
	if s.len > 1 && s[0] == `0` {
		return error('leading zero rejected')
	}
	mut v := u64(0)
	for b in s.bytes() {
		if b < `0` || b > `9` {
			return error('non-ASCII digit')
		}
		d := u64(b - `0`)
		if v > (max_i64_u - d) / 10 {
			return error('integer overflow')
		}
		v = v * 10 + d
	}
	return i64(v)
}

fn validate_cookie_user(user string) ! {
	if user.len == 0 || user.trim_space().len == 0 {
		return error('cookie user must be non-empty')
	}
	for b in user.bytes() {
		// Reject payload delimiters, CRLF/NUL/CTL, and non-ASCII/RFC 6265 Set-Cookie bytes.
		if b == `:` || b == `|` || b == `;` || b == `=` || b == `,` || b == ` `
			|| b == `"` || b == `\\` || b == `\r` || b == `\n` || b == 0 || b < 0x20
			|| b >= 0x7f {
			return error('cookie user contains forbidden delimiter or control byte')
		}
	}
}

fn is_valid_hex_str(s string) bool {
	if s.len == 0 || (s.len & 1) != 0 {
		return false
	}
	for b in s.bytes() {
		ok := (b >= `0` && b <= `9`) || (b >= `a` && b <= `f`) || (b >= `A` && b <= `F`)
		if !ok {
			return false
		}
	}
	return true
}

// HmacCookieSigner signs and verifies versioned `v1|epoch|user|exp.<mac>` cookies.
// Single-epoch semantics: `epoch` applies across both `secret` and `prev_secrets`,
// so bumping `epoch` immediately revokes cookies signed under prior secrets too.
pub struct HmacCookieSigner {
pub:
	secret       string
	prev_secrets []string
	epoch        u64
}

pub fn (s &HmacCookieSigner) sign_session(user string, expires_unix i64) !string {
	if s.secret.len < 16 {
		return error('HMAC cookie secret must be >= 16 bytes')
	}
	if expires_unix <= 0 {
		return error('session expiry must be positive')
	}
	validate_cookie_user(user)!
	payload := '${hmac_cookie_version}|${s.epoch}|${user}|${expires_unix}'
	if payload.len > hmac_cookie_max_payload_bytes {
		return error('session cookie payload exceeds ${hmac_cookie_max_payload_bytes} bytes')
	}
	mut key_bytes := s.secret.bytes()
	defer {
		shred_bytes(mut key_bytes)
	}
	mut mac := hmac.new(key_bytes, payload.bytes(), sha256.sum, sha256.block_size)
	defer {
		shred_bytes(mut mac)
	}
	return '${payload}.${mac.hex()}'
}

pub fn (s &HmacCookieSigner) verify_session(cookie string, now_unix i64) bool {
	if s.secret.len < 16 || cookie.len == 0 || cookie.len > hmac_cookie_max_total_bytes
		|| !cookie.contains('.') {
		return false
	}
	payload := cookie.all_before_last('.')
	sig := cookie.all_after_last('.')
	if payload.len == 0 || payload.len > hmac_cookie_max_payload_bytes || sig.len != 64 {
		return false
	}
	mut matched := false
	mut key_bytes := s.secret.bytes()
	mut exp_mac := hmac.new(key_bytes, payload.bytes(), sha256.sum, sha256.block_size)
	shred_bytes(mut key_bytes)
	expected := exp_mac.hex()
	shred_bytes(mut exp_mac)
	if constant_time_eq(sig, expected) {
		matched = true
	}
	for prev in s.prev_secrets {
		if prev.len >= 16 {
			mut prev_bytes := prev.bytes()
			mut prev_mac := hmac.new(prev_bytes, payload.bytes(), sha256.sum, sha256.block_size)
			shred_bytes(mut prev_bytes)
			prev_exp := prev_mac.hex()
			shred_bytes(mut prev_mac)
			if constant_time_eq(sig, prev_exp) {
				matched = true
			}
		}
	}
	if !matched {
		return false
	}
	for b in payload.bytes() {
		if b == `:` || b == `\r` || b == `\n` || b == 0 || b < 0x20 || b == 0x7f {
			return false
		}
	}
	parts := payload.split('|')
	if parts.len != 4 || parts[0] != hmac_cookie_version {
		return false
	}
	cookie_epoch := parse_strict_ascii_u64(parts[1]) or {
		eprintln('[auth] err=cookie_epoch_invalid')
		return false
	}
	if cookie_epoch != s.epoch {
		return false
	}
	validate_cookie_user(parts[2]) or {
		eprintln('[auth] err=cookie_user_invalid')
		return false
	}
	exp := parse_strict_ascii_i64(parts[3]) or {
		eprintln('[auth] err=cookie_exp_invalid')
		return false
	}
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

pub enum PairingRole {
	server
	client
}

@[heap]
struct PairingAttemptTracker {
mut:
	mu              sync.Mutex
	failed_attempts int
	locked_out      bool
}

// Spake2PairingSession performs directional role-tagged, PBKDF2-HMAC-SHA256
// stretched pairing commitment verification with attempt lockout and optional
// TLS exporter channel binding. Pure-V stdlib does not expose group point
// addition for RFC 9382 SPAKE2+, so callers MUST run pairing over TLS and
// supply `tls_exporter_hex` for active MITM resistance. Note: `derived` is
// volatile-zeroed on return, though internal HMAC scratch inside V's stdlib
// `crypto.pbkdf2` is not volatile-wiped.
pub struct Spake2PairingSession {
pub:
	pin_code         string
	client_nonce     string
	server_nonce     string
	service_name     string
	port             int
	role             PairingRole = .server
	tls_exporter_hex string
	attempts         &PairingAttemptTracker = &PairingAttemptTracker{}
}

fn (p &Spake2PairingSession) transcript_commitment_for_role(role PairingRole) !string {
	if p.port < 1 || p.port > 65535 {
		return error('pairing port must be in 1..65535')
	}
	if p.pin_code.len != 6 {
		return error('pairing PIN must be 6 digits')
	}
	for ch in p.pin_code {
		if ch < `0` || ch > `9` {
			return error('pairing PIN must be numeric')
		}
	}
	if p.client_nonce.len < 8 || p.server_nonce.len < 8 {
		return error('pairing nonces must be >= 8 chars')
	}
	if p.client_nonce == p.server_nonce {
		return error('pairing client and server nonces must differ')
	}
	mut tls_bind := 'none'
	if p.tls_exporter_hex.len > 0 {
		if p.tls_exporter_hex.len < 32 || !is_valid_hex_str(p.tls_exporter_hex) {
			return error('pairing tls_exporter_hex must be >= 32 hex chars')
		}
		tls_bind = p.tls_exporter_hex.to_lower()
	}
	salt_in := 'esv-pairing-v2-salt|${p.client_nonce.len}:${p.client_nonce}|${p.server_nonce.len}:${p.server_nonce}|${p.service_name.len}:${p.service_name}|${p.port}|${tls_bind}'
	salt := sha256.sum256(salt_in.bytes())
	mut pin_bytes := p.pin_code.bytes()
	defer {
		shred_bytes(mut pin_bytes)
	}
	mut derived := pbkdf2.key(pin_bytes, salt, pairing_kdf_iterations, 32, sha256.new())!
	defer {
		shred_bytes(mut derived)
	}
	role_tag := if role == .server { 'server->client' } else { 'client->server' }
	msg := 'esv-pairing-v2|${role_tag}|${p.client_nonce.len}:${p.client_nonce}|${p.server_nonce.len}:${p.server_nonce}|${p.service_name.len}:${p.service_name}|${p.port}|${tls_bind}'
	mut mac := hmac.new(derived, msg.bytes(), sha256.sum, sha256.block_size)
	defer {
		shred_bytes(mut mac)
	}
	return mac.hex()
}

pub fn (p &Spake2PairingSession) transcript_commitment() !string {
	return p.transcript_commitment_for_role(p.role)
}

pub fn (p &Spake2PairingSession) verify_peer_commitment(peer_hex string) bool {
	if p.attempts == unsafe { nil } {
		return false
	}
	mut tr := p.attempts
	tr.mu.@lock()
	defer {
		tr.mu.unlock()
	}
	if tr.locked_out {
		return false
	}
	peer_role := if p.role == .server { PairingRole.client } else { PairingRole.server }
	expected := p.transcript_commitment_for_role(peer_role) or {
		eprintln('[auth] err=pairing_commitment_failed')
		tr.failed_attempts++
		if tr.failed_attempts >= pairing_max_failed_attempts {
			tr.locked_out = true
		}
		return false
	}
	if constant_time_eq(expected, peer_hex.trim_space().to_lower()) {
		return true
	}
	tr.failed_attempts++
	if tr.failed_attempts >= pairing_max_failed_attempts {
		tr.locked_out = true
	}
	return false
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
	key_hash := sha256_hex_str(trimmed)
	// Deduplicate in place across all entries so narrowing (e.g. .admin -> .read)
	// revokes prior higher scopes immediately without leaking match position.
	mut found_idx := -1
	mut i := 0
	for i < s.keys.len {
		if constant_time_eq(key_hash, s.keys[i].key_hash) {
			if found_idx < 0 {
				s.keys[i] = ScopedApiKey{
					key_hash: key_hash
					scopes:   scopes.clone()
					label:    label
				}
				found_idx = i
				i++
			} else {
				s.keys.delete(i)
			}
			continue
		}
		i++
	}
	if found_idx >= 0 {
		return
	}
	if s.keys.len >= max_scoped_api_keys {
		eprintln('[auth] err=scoped_key_register_rejected')
		return
	}
	s.keys << ScopedApiKey{
		key_hash: key_hash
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

const policy_dir_max_depth = 16
const policy_dir_max_dirs = 1024
const policy_dir_max_files = 4096
const policy_dir_max_file_bytes = u64(16 * 1024 * 1024)
const policy_dir_max_total_bytes = u64(64 * 1024 * 1024)
const policy_dir_read_chunk_bytes = 64 * 1024

fn collect_policy_dir_files_with_limits(base string, rel string, depth int, max_depth int, mut dir_count &int, max_dirs int, max_files int, max_file_bytes u64, mut out []string) ! {
	if depth > max_depth {
		return error('policy directory exceeds max depth ${max_depth}')
	}
	cur := if rel.len == 0 { base } else { os.join_path(base, rel) }
	entries := os.ls(cur)!
	for name in entries {
		child_rel := if rel.len == 0 { name } else { '${rel}/${name}' }
		full := os.join_path(base, child_rel)
		st := os.lstat(full)!
		ftype := st.mode & 0o170000
		if ftype == 0o120000 {
			return error('policy directory rejects symlink: ${child_rel}')
		}
		if ftype == 0o040000 {
			if *dir_count >= max_dirs {
				return error('policy directory exceeds max directory count ${max_dirs}')
			}
			unsafe {
				*dir_count += 1
			}
			collect_policy_dir_files_with_limits(base, child_rel, depth + 1, max_depth,
				mut dir_count, max_dirs, max_files, max_file_bytes, mut out)!
		} else if ftype == 0o100000 {
			if out.len >= max_files {
				return error('policy directory exceeds max file count ${max_files}')
			}
			if st.size > max_file_bytes {
				return error('policy file exceeds max size ${max_file_bytes}: ${child_rel}')
			}
			out << child_rel
		} else {
			return error('policy directory rejects non-regular entry: ${child_rel}')
		}
	}
}

fn collect_policy_dir_files(base string, rel string, mut out []string) ! {
	mut dir_count := 0
	collect_policy_dir_files_with_limits(base, rel, 0, policy_dir_max_depth, mut &dir_count,
		policy_dir_max_dirs, policy_dir_max_files, policy_dir_max_file_bytes, mut out)!
}

fn hash_policy_file_bounded(full string, rel string, max_file_bytes u64, mut total_bytes &u64, max_total_bytes u64) !(u64, string) {
	st := os.lstat(full)!
	if (st.mode & 0o170000) != 0o100000 {
		return error('policy file changed to non-regular entry: ${rel}')
	}
	if st.size > max_file_bytes {
		return error('policy file exceeds max size ${max_file_bytes}: ${rel}')
	}
	mut f := os.open(full)!
	defer {
		f.close()
	}
	mut h := sha256.new()
	mut buf := []u8{len: policy_dir_read_chunk_bytes}
	mut read_bytes := u64(0)
	for {
		n := f.read(mut buf) or {
			if err is os.Eof {
				break
			}
			return error('policy file read failed: ${rel}')
		}
		if n <= 0 {
			break
		}
		got := u64(n)
		if got > max_file_bytes || read_bytes > max_file_bytes - got {
			return error('policy file exceeds max size ${max_file_bytes}: ${rel}')
		}
		if got > max_total_bytes || *total_bytes > max_total_bytes - got {
			return error('policy directory exceeds max total size ${max_total_bytes}')
		}
		read_bytes += got
		unsafe {
			*total_bytes += got
		}
		h.write(buf[..n])!
	}
	return read_bytes, h.sum([]).hex()
}

// compute_dir_sha256_manifest hashes every regular file under dir_path in sorted
// relative path order, rejecting symlinks, special files, and oversized trees fail-closed.
pub fn compute_dir_sha256_manifest(dir_path string) !string {
	if dir_path.trim_space().len == 0 {
		return error('policy directory does not exist: ${dir_path}')
	}
	root_st := os.lstat(dir_path) or {
		return error('policy directory does not exist: ${dir_path}')
	}
	root_type := root_st.mode & 0o170000
	if root_type == 0o120000 {
		return error('policy directory root must not be a symlink: ${dir_path}')
	}
	if root_type != 0o040000 {
		return error('policy directory does not exist: ${dir_path}')
	}
	mut files := []string{}
	collect_policy_dir_files(dir_path, '', mut files)!
	files.sort()
	mut agg := sha256.new()
	mut total_bytes := u64(0)
	for rel in files {
		full := os.join_path(dir_path, rel)
		flen, fh := hash_policy_file_bounded(full, rel, policy_dir_max_file_bytes,
			mut &total_bytes, policy_dir_max_total_bytes)!
		rec := '${rel}\x00${flen}\x00${fh}\n'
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

fn cuckoo_fingerprint(key []u8, nonce string, tag u8) u64 {
	mut pre := []u8{cap: nonce.len + 2}
	pre << tag
	pre << u8(0)
	pre << nonce.bytes()
	mut d := hmac.new(key, pre, sha256.sum, sha256.block_size)
	defer {
		shred_bytes(mut pre)
		shred_bytes(mut d)
	}
	mut h0 := u64(0)
	for i in 0 .. 8 {
		h0 = (h0 << 8) | u64(d[i])
	}
	return if h0 == 0 { u64(1) } else { h0 }
}

const cuckoo_max_kicks = 64

// AntiReplayWindow implements a bounded dual-table cuckoo nonce filter keyed
// with a per-boot CSPRNG PRF key, alternating victim tables on kicks to avoid
// 2-cycles, and generation rotation to retain active + prior window replays.
pub struct AntiReplayWindow {
mut:
	mu        sync.Mutex
	mask      u64
	prf_key   []u8
	t0        []u64
	t1        []u64
	p0        []u64
	p1        []u64
	used      int
	cap       int
	rotations u64
}

pub fn new_anti_replay_window(capacity int) AntiReplayWindow {
	mut sz := 16
	target := if capacity > 16 { capacity } else { 16 }
	for sz < target {
		sz <<= 1
	}
	return AntiReplayWindow{
		mask:    u64(sz - 1)
		prf_key: enterprise_csprng_bytes(32)
		t0:      []u64{len: sz}
		t1:      []u64{len: sz}
		p0:      []u64{len: sz}
		p1:      []u64{len: sz}
		cap:     sz
	}
}

fn cuckoo_contains(t0 []u64, t1 []u64, mask u64, fp u64) bool {
	i0 := int(fp & mask)
	i1 := int(cuckoo_alt_index_hash(fp) & mask)
	return t0[i0] == fp || t1[i1] == fp
}

fn (mut w AntiReplayWindow) ensure_initialized_locked() {
	bad_cap := w.cap < 16 || (w.cap & (w.cap - 1)) != 0
	if bad_cap || w.mask != u64(w.cap - 1) || w.t0.len != w.cap || w.t1.len != w.cap
		|| w.p0.len != w.cap || w.p1.len != w.cap {
		sz := 16
		w.cap = sz
		w.mask = u64(sz - 1)
		w.t0 = []u64{len: sz}
		w.t1 = []u64{len: sz}
		w.p0 = []u64{len: sz}
		w.p1 = []u64{len: sz}
		w.used = 0
	}
	if w.prf_key.len != 32 {
		w.prf_key = enterprise_csprng_bytes(32)
	}
}

// check_and_insert_with_ts rejects nonces outside |now_unix - ts_unix| <= ttl_s
// before probing or inserting into the cuckoo tables.
pub fn (mut w AntiReplayWindow) check_and_insert_with_ts(nonce string, ts_unix i64, now_unix i64, ttl_s i64) bool {
	if nonce.len == 0 || ttl_s <= 0 || ts_unix <= 0 || now_unix <= 0 {
		return false
	}
	diff := if now_unix >= ts_unix { now_unix - ts_unix } else { ts_unix - now_unix }
	if diff > ttl_s {
		return false
	}
	return w.check_and_insert(nonce)
}

// check_and_insert returns false if nonce was seen in the current or previous window.
pub fn (mut w AntiReplayWindow) check_and_insert(nonce string) bool {
	if nonce.len == 0 {
		return false
	}
	w.mu.@lock()
	defer {
		w.mu.unlock()
	}
	w.ensure_initialized_locked()
	fp := cuckoo_fingerprint(w.prf_key, nonce, 1)
	if cuckoo_contains(w.t0, w.t1, w.mask, fp)
		|| cuckoo_contains(w.p0, w.p1, w.mask, fp) {
		return false
	}
	// Dual tables hold 2 * w.cap total slots; rotate at 50% total load (w.cap items).
	if w.used >= w.cap {
		w.p0 = w.t0.clone()
		w.p1 = w.t1.clone()
		w.t0 = []u64{len: w.cap}
		w.t1 = []u64{len: w.cap}
		w.t0[int(fp & w.mask)] = fp
		w.used = 1
		w.rotations++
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
	for kick := 0; kick < cuckoo_max_kicks; kick++ {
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
		// Alternate victim table (t0 on even kicks, t1 on odd kicks) to break 2-cycles.
		if (kick & 1) == 0 {
			ev := w.t0[i0]
			w.t0[i0] = cur_fp
			cur_fp = ev
		} else {
			ev := w.t1[i1]
			w.t1[i1] = cur_fp
			cur_fp = ev
		}
	}
	if !placed {
		w.p0 = orig_t0
		w.p1 = orig_t1
		w.t0 = []u64{len: w.cap}
		w.t1 = []u64{len: w.cap}
		w.t0[int(fp & w.mask)] = fp
		w.used = 1
		w.rotations++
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

// Diagnostic escaping helpers for C0/C1, Cf, Cs, Zl/Zp, Default_Ignorable_Code_Point,
// and invalid UTF-8 bytes (used by input_security_guards.v).
fn is_unsafe_diagnostic_cp(cp u32) bool {
	if cp <= 0x1f || (cp >= 0x7f && cp <= 0x9f) || cp == 0x2028 || cp == 0x2029
		|| (cp >= 0xd800 && cp <= 0xdfff) {
		return true
	}
	return cp in [u32(0x00ad), 0x034f, 0x061c, 0x06dd, 0x070f, 0x08e2, 0x180e, 0x3164, 0xfeff,
		0xffa0, 0x110bd, 0x110cd] || (cp >= 0x0600 && cp <= 0x0605)
		|| (cp >= 0x0890 && cp <= 0x0891) || (cp >= 0x115f && cp <= 0x1160)
		|| (cp >= 0x17b4 && cp <= 0x17b5) || (cp >= 0x200b && cp <= 0x200f)
		|| (cp >= 0x202a && cp <= 0x202e) || (cp >= 0x2060 && cp <= 0x206f)
		|| (cp >= 0xfe00 && cp <= 0xfe0f) || (cp >= 0xfff9 && cp <= 0xfffb)
		|| (cp >= 0x13430 && cp <= 0x1343f) || (cp >= 0x1bca0 && cp <= 0x1bca3)
		|| (cp >= 0x1d173 && cp <= 0x1d17a) || (cp >= 0xe0000 && cp <= 0xe0fff)
}

fn decode_diag_utf8(raw string, i int) (u32, int) {
	b0 := raw[i]
	if (b0 & 0xe0) == 0xc0 && b0 >= 0xc2 && i + 1 < raw.len && (raw[i + 1] & 0xc0) == 0x80 {
		return (u32(b0 & 0x1f) << 6) | u32(raw[i + 1] & 0x3f), 2
	}
	if (b0 & 0xf0) == 0xe0 && i + 2 < raw.len && (raw[i + 1] & 0xc0) == 0x80
		&& (raw[i + 2] & 0xc0) == 0x80 {
		cp := (u32(b0 & 0x0f) << 12) | (u32(raw[i + 1] & 0x3f) << 6) | u32(raw[i + 2] & 0x3f)
		return if cp >= 0x0800 { cp, 3 } else { u32(0), 0 }
	}
	if (b0 & 0xf8) == 0xf0 && b0 <= 0xf4 && i + 3 < raw.len && (raw[i + 1] & 0xc0) == 0x80
		&& (raw[i + 2] & 0xc0) == 0x80 && (raw[i + 3] & 0xc0) == 0x80 {
		cp := (u32(b0 & 0x07) << 18) | (u32(raw[i + 1] & 0x3f) << 12) |
			(u32(raw[i + 2] & 0x3f) << 6) | u32(raw[i + 3] & 0x3f)
		return if cp >= 0x10000 && cp <= 0x10ffff { cp, 4 } else { u32(0), 0 }
	}
	return 0, 0
}

fn escape_unsafe_diagnostic_runes(raw string, max_chars int, keep_ws bool) string {
	if raw.len == 0 {
		return raw
	}
	mut sb := strings.new_builder(raw.len)
	mut i := 0
	mut emitted := 0
	mut truncated := false
	for i < raw.len {
		b0 := raw[i]
		mut tok := ''
		mut chars := 1
		if b0 < 0x80 {
			tok = if is_unsafe_diagnostic_cp(u32(b0)) && !(keep_ws && b0 in [`\n`, `\t`]) {
				'\\u${u32(b0):04x}'
			} else {
				raw[i..i + 1]
			}
			chars = tok.len
			i++
		} else {
			cp, n := decode_diag_utf8(raw, i)
			if n == 0 {
				tok = '\\x${b0:02x}'
				chars = 4
				i++
			} else if is_unsafe_diagnostic_cp(cp) {
				tok = if cp <= 0xffff { '\\u${cp:04x}' } else { '\\u{${cp:x}}' }
				chars = tok.len
				i += n
			} else {
				tok = raw[i..i + n]
				i += n
			}
		}
		if max_chars > 0 && emitted + chars > max_chars {
			truncated = true
			break
		}
		sb.write_string(tok)
		emitted += chars
	}
	if truncated {
		sb.write_string('...')
	}
	return sb.str()
}
