module web_tools

import config
import contracts
import crypto.sha512
import encoding.base64
import os
import server.infra
import strings
import sync
import sync.stdatomic
import time

// ============================================================================
// 1. O(N) ReDoS-Free RFC 9309 robots.txt Matcher
// ============================================================================

pub struct RobotsRule {
pub:
	allow    bool
	pattern  string
	norm_len int
}

pub struct RobotsPolicy {
pub:
	rules        []RobotsRule
	fetch_status int = 200
}

fn hex_nibble_val(b u8) int {
	if b >= `0` && b <= `9` {
		return int(b - `0`)
	}
	if b >= `a` && b <= `f` {
		return int(b - `a`) + 10
	}
	if b >= `A` && b <= `F` {
		return int(b - `A`) + 10
	}
	return -1
}

const robots_hex_digits = '0123456789ABCDEF'

fn write_pct_hex(mut sb strings.Builder, b u8) {
	sb.write_u8(`%`)
	sb.write_u8(robots_hex_digits[b >> 4])
	sb.write_u8(robots_hex_digits[b & 0x0f])
}

// normalize_robots_percent canonicalizes percent-encoding to uppercase hex and
// percent-encodes raw non-ASCII bytes per RFC 9309 §2.2.2.
fn normalize_robots_percent(s string) string {
	mut sb := strings.new_builder(s.len + 16)
	bytes := s.bytes()
	mut i := 0
	for i < bytes.len {
		b := bytes[i]
		if b == `%` && i + 2 < bytes.len {
			hi := hex_nibble_val(bytes[i + 1])
			lo := hex_nibble_val(bytes[i + 2])
			if hi >= 0 && lo >= 0 {
				val := u8((hi << 4) | lo)
				write_pct_hex(mut sb, val)
				i += 3
				continue
			}
		}
		if b >= 0x80 || b <= 0x20 {
			write_pct_hex(mut sb, b)
		} else {
			sb.write_u8(b)
		}
		i++
	}
	return sb.str()
}

// robots_pattern_match executes linear O(N) non-backtracking wildcard matching
// per RFC 9309 §2.2.2 (zero ReDoS risk on adversarial `*a*a*...*b` patterns).
fn robots_pattern_match(pattern string, target string) bool {
	if pattern.len == 0 {
		return false
	}
	norm_pat := normalize_robots_percent(pattern)
	norm_tgt := normalize_robots_percent(target)
	anchored_end := norm_pat.ends_with('$')
	core := if anchored_end { norm_pat[..norm_pat.len - 1] } else { norm_pat }
	if !core.contains('*') {
		return if anchored_end { norm_tgt == core } else { norm_tgt.starts_with(core) }
	}
	segs := core.split('*')
	// Segment 0 must match prefix at index 0.
	first := segs[0]
	if first.len > 0 && !norm_tgt.starts_with(first) {
		return false
	}
	mut pos := first.len
	last_idx := segs.len - 1
	// Interior segments matched greedily left-to-right.
	for i in 1 .. last_idx {
		seg := segs[i]
		if seg.len == 0 {
			continue
		}
		found := norm_tgt.index_after(seg, pos) or { return false }
		pos = found + seg.len
	}
	last_seg := segs[last_idx]
	if anchored_end {
		if last_seg.len == 0 {
			return true
		}
		if norm_tgt.len - pos < last_seg.len {
			return false
		}
		return norm_tgt[norm_tgt.len - last_seg.len..] == last_seg
	}
	if last_seg.len == 0 {
		return true
	}
	_ = norm_tgt.index_after(last_seg, pos) or { return false }
	return true
}

fn robots_ua_matches(group_ua string, req_ua string) int {
	g := group_ua.trim_space().to_lower()
	if g.len == 0 {
		return 0
	}
	if g == '*' {
		return 1
	}
	// RFC 9309 §2.2.1: compare case-insensitively against the product token
	// (prefix before '/' or whitespace), never an arbitrary substring match.
	r := req_ua.trim_space().to_lower()
	mut prod_end := r.len
	for i, ch in r.bytes() {
		if ch == `/` || ch == ` ` || ch == `\t` {
			prod_end = i
			break
		}
	}
	if r[..prod_end] == g {
		return 100 + g.len
	}
	return 0
}

// parse_robots_txt parses a robots.txt body per RFC 9309, selecting the most
// specific matching User-agent group (falling back to `*`).
pub fn parse_robots_txt(body string, user_agent string, fetch_status int) RobotsPolicy {
	if fetch_status >= 500 || fetch_status == 0 {
		return RobotsPolicy{
			rules:        []RobotsRule{}
			fetch_status: fetch_status
		}
	}
	if fetch_status >= 400 && fetch_status < 500 {
		return RobotsPolicy{
			rules:        []RobotsRule{}
			fetch_status: fetch_status
		}
	}
	mut best_score := 0
	mut best_rules := []RobotsRule{}
	mut cur_score := 0
	mut cur_rules := []RobotsRule{}
	mut saw_rule := false

	for raw_line in body.split('\n') {
		mut line := raw_line.trim_right('\r')
		if hash := line.index('#') {
			line = line[..hash]
		}
		line = line.trim_space()
		if line.len == 0 {
			continue
		}
		colon := line.index(':') or { continue }
		field := line[..colon].trim_space().to_lower()
		val := line[colon + 1..].trim_space()
		if field == 'user-agent' {
			if saw_rule {
				if cur_score > best_score {
					best_score = cur_score
					best_rules = cur_rules.clone()
				}
				cur_score = 0
				cur_rules = []RobotsRule{}
				saw_rule = false
			}
			sc := robots_ua_matches(val, user_agent)
			if sc > cur_score {
				cur_score = sc
			}
		} else if field == 'allow' || field == 'disallow' {
			saw_rule = true
			if cur_score == 0 {
				continue
			}
			if val.len == 0 {
				// Empty Disallow means allow all; ignore empty Allow.
				continue
			}
			norm := normalize_robots_percent(val)
			cur_rules << RobotsRule{
				allow:    field == 'allow'
				pattern:  val
				norm_len: norm.len
			}
		}
	}
	if cur_score > best_score {
		best_score = cur_score
		best_rules = cur_rules.clone()
	}
	return RobotsPolicy{
		rules:        best_rules
		fetch_status: fetch_status
	}
}

// robots_is_allowed evaluates path_and_query against a parsed RFC 9309 policy:
//   - 5xx/0 fetch_status fails closed (false)
//   - 4xx fetch_status allows (true)
//   - Longest matching normalized pattern wins; Allow beats Disallow on ties.
pub fn robots_is_allowed(policy RobotsPolicy, path_and_query string) bool {
	if policy.fetch_status >= 500 || policy.fetch_status == 0 {
		return false
	}
	if policy.fetch_status >= 400 && policy.fetch_status < 500 {
		return true
	}
	target := if path_and_query.starts_with('/') { path_and_query } else { '/' + path_and_query }
	mut best_len := -1
	mut best_allow := true
	for rule in policy.rules {
		if robots_pattern_match(rule.pattern, target) {
			if rule.norm_len > best_len || (rule.norm_len == best_len && rule.allow) {
				best_len = rule.norm_len
				best_allow = rule.allow
			}
		}
	}
	return best_allow
}

// ============================================================================
// 2. All-Address SSRF & URL Hardening Helpers
// ============================================================================

// unwrap_and_normalize_fetch_url blocks data:/blob: URLs (unwrapping blob inner
// origin for diagnostics) and strips trailing FQDN dots from hostnames.
pub fn unwrap_and_normalize_fetch_url(raw_url string) !string {
	u := raw_url.trim_space()
	lower := u.to_lower()
	if lower.starts_with('data:') {
		return error('ssrf_refused: data: URL scheme blocked')
	}
	if lower.starts_with('blob:') {
		inner := u[5..].trim_space()
		inner_redacted := redact_url_for_log(inner)
		return error('ssrf_refused: blob: URL scheme blocked (inner: ${inner_redacted})')
	}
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
	tail := rest[auth_end..]
	mut userinfo := ''
	if at_idx := authority.last_index('@') {
		userinfo = authority[..at_idx + 1]
		authority = authority[at_idx + 1..]
	}
	mut host := ''
	mut port_part := ''
	if authority.starts_with('[') {
		close_idx := authority.index(']') or { return error('invalid IPv6 host in URL') }
		host = authority[..close_idx + 1]
		port_part = authority[close_idx + 1..]
	} else if colon_idx := authority.last_index(':') {
		host = authority[..colon_idx].trim_right('.')
		port_part = authority[colon_idx..]
	} else {
		host = authority.trim_right('.')
	}
	if host.len == 0 {
		return error('URL has no host')
	}
	return '${scheme}://${userinfo}${host}${port_part}${tail}'
}

// redact_url_for_log strips userinfo, query string, and fragment so tokens or
// credentials in URLs never leak into logs or error diagnostics.
pub fn redact_url_for_log(raw_url string) string {
	mut u := raw_url.trim_space()
	if hash := u.index('#') {
		u = u[..hash]
	}
	if q := u.index('?') {
		u = u[..q]
	}
	scheme_end := u.index('://') or { return u }
	rest := u[scheme_end + 3..]
	mut auth_end := rest.len
	for i, ch in rest.bytes() {
		if ch == `/` {
			auth_end = i
			break
		}
	}
	authority := rest[..auth_end]
	if at_idx := authority.last_index('@') {
		return u[..scheme_end + 3] + authority[at_idx + 1..] + rest[auth_end..]
	}
	return u
}

// ============================================================================
// 3. Partitioned O(expired) Lazy-Expiry DNS Cache + Singleflight Coalescing
// ============================================================================

pub const dns_cache_shards = 16
const dns_cache_default_ttl_ms = i64(30_000)
pub const dns_cache_max_entries_per_shard = 64

struct DnsCacheEntry {
	ips           []string
	expires_at_ms i64
}

struct DnsInflightCall {
mut:
	done    chan bool
	ips     []string
	err_msg string
}

pub struct DnsCacheShard {
pub mut:
	mu      sync.Mutex
	entries map[string]DnsCacheEntry
	buckets map[i64][]string
mut:
	expiry_order []i64
	inflight     map[string]&DnsInflightCall
}

@[heap]
pub struct PartitionedDnsCache {
pub mut:
	shards [16]DnsCacheShard
	ttl_ms i64 = dns_cache_default_ttl_ms
mut:
	hash_seed &DnsHashSeedState = &DnsHashSeedState{}
}

@[heap]
struct DnsHashSeedState {
mut:
	ready i64
	mu    sync.Mutex
	seed  u64
}

@[heap]
pub struct WebToolsState {
pub mut:
	dns_hash_seed    &DnsHashSeedState    = &DnsHashSeedState{}
	dns_cache        &PartitionedDnsCache = &PartitionedDnsCache{}
	http_fetch_cache &HysteresisHttpCache = &HysteresisHttpCache{}
	rfc9421_nonce    &Rfc9421NonceGen     = &Rfc9421NonceGen{}
	cfg_store                           &config.ConfigStore                                                                                                                   = unsafe { nil }
	infra_st                            &infra.ServerInfraState                                                                                                               = unsafe { nil }
	tool_cfg                            WebToolsConfig
	tool_parser_hooks                   infra.ToolParserHooks
	tool_ctx_mu                         sync.Mutex
	tool_ctx                            &ServerToolContext                                                                                                                    = unsafe { nil }
	run_scheduled_request_with_cache_fn fn (string, &contracts.SamplerParams, contracts.LoopDecision, bool, string, string, string) ([]contracts.StreamDelta, int, int, string) = unsafe { nil }
	stream_scheduled_request_with_cache_fn fn (string, &contracts.SamplerParams, contracts.LoopDecision, bool, string, string, string, fn (int) bool, fn (contracts.StreamDelta) bool) (int, int, int, int, string) = unsafe { nil }
	next_hex_id_fn                         fn (string) !string                                                                                                                                                = unsafe { nil }
	thinking_sig_fn                        fn (string, string, string) string                                                                                                                                 = unsafe { nil }
}

pub fn new_web_tools_state() &WebToolsState {
	return &WebToolsState{
		dns_hash_seed:    &DnsHashSeedState{}
		dns_cache:        &PartitionedDnsCache{}
		http_fetch_cache: &HysteresisHttpCache{}
		rfc9421_nonce:    &Rfc9421NonceGen{}
	}
}

fn dns_shard_hash_seed_in(mut st DnsHashSeedState) u64 {
	if stdatomic.load_i64(&st.ready) == 1 {
		return st.seed
	}
	st.mu.@lock()
	defer {
		st.mu.unlock()
	}
	if stdatomic.load_i64(&st.ready) == 1 {
		return st.seed
	}
	mut s := u64(0xcbf29ce484222325)
	if mut f := os.open('/dev/urandom') {
		mut buf := []u8{len: 8}
		if n := f.read(mut buf) {
			if n == 8 {
				mut v := u64(0)
				for i in 0 .. 8 {
					v = (v << 8) | u64(buf[i])
				}
				s ^= v
			}
		}
		f.close()
	} else {
		s ^= u64(time.now().unix_nano()) ^ (u64(os.getpid()) << 32)
	}
	st.seed = if s == 0 { u64(0x9e3779b97f4a7c15) } else { s }
	stdatomic.store_i64(&st.ready, 1)
	return st.seed
}

fn fnv1a_u64_with_seed(seed u64, s string) u64 {
	mut h := seed
	for b in s.bytes() {
		h ^= u64(b)
		h *= u64(0x100000001b3)
	}
	h ^= h >> 30
	h *= u64(0xbf58476d1ce4e5b9)
	h ^= h >> 27
	return h
}

pub fn fnv1a_u64(s string) u64 {
	return fnv1a_u64_with_seed(u64(0xcbf29ce484222325), s)
}

fn fnv1a_u64_in(mut st DnsHashSeedState, s string) u64 {
	return fnv1a_u64_with_seed(dns_shard_hash_seed_in(mut st), s)
}

fn heap_push_i64(mut h []i64, v i64) {
	h << v
	mut i := h.len - 1
	for i > 0 {
		p := (i - 1) / 2
		if h[p] <= h[i] {
			break
		}
		tmp := h[p]
		h[p] = h[i]
		h[i] = tmp
		i = p
	}
}

fn heap_pop_i64(mut h []i64) i64 {
	min_v := h[0]
	last := h.pop()
	if h.len > 0 {
		h[0] = last
		mut i := 0
		for {
			l := i * 2 + 1
			r := l + 1
			mut smallest := i
			if l < h.len && h[l] < h[smallest] {
				smallest = l
			}
			if r < h.len && h[r] < h[smallest] {
				smallest = r
			}
			if smallest == i {
				break
			}
			tmp := h[i]
			h[i] = h[smallest]
			h[smallest] = tmp
			i = smallest
		}
	}
	return min_v
}

fn (mut s DnsCacheShard) evict_expired_unlocked(now_ms i64) int {
	now_sec := now_ms / 1000
	mut evicted := 0
	for s.expiry_order.len > 0 && s.expiry_order[0] <= now_sec {
		sec := heap_pop_i64(mut s.expiry_order)
		if keys := s.buckets[sec] {
			for k in keys {
				if entry := s.entries[k] {
					if entry.expires_at_ms <= now_ms {
						s.entries.delete(k)
						evicted++
					}
				}
			}
			s.buckets.delete(sec)
		}
	}
	return evicted
}

fn (mut s DnsCacheShard) evict_oldest_unlocked() bool {
	for s.expiry_order.len > 0 {
		sec := s.expiry_order[0]
		if mut keys := s.buckets[sec] {
			mut ki := 0
			for ki < keys.len {
				k := keys[ki]
				ki++
				if entry := s.entries[k] {
					if entry.expires_at_ms / 1000 == sec {
						s.entries.delete(k)
						if ki < keys.len {
							s.buckets[sec] = keys[ki..].clone()
						} else {
							s.buckets.delete(sec)
							_ = heap_pop_i64(mut s.expiry_order)
						}
						return true
					}
				}
			}
			s.buckets.delete(sec)
		}
		_ = heap_pop_i64(mut s.expiry_order)
	}
	if s.entries.len == 0 {
		return false
	}
	mut oldest_key := ''
	mut oldest_exp := i64(0)
	mut has_oldest := false
	for k, e in s.entries {
		if !has_oldest || e.expires_at_ms < oldest_exp {
			oldest_key = k
			oldest_exp = e.expires_at_ms
			has_oldest = true
		}
	}
	if has_oldest {
		s.entries.delete(oldest_key)
		return true
	}
	return false
}

fn (mut s DnsCacheShard) insert_unlocked(key string, ips []string, expires_at_ms i64, now_ms i64) {
	_ = s.evict_expired_unlocked(now_ms)
	if key !in s.entries {
		for s.entries.len >= dns_cache_max_entries_per_shard {
			if !s.evict_oldest_unlocked() {
				break
			}
		}
	}
	s.entries[key] = DnsCacheEntry{
		ips:           ips.clone()
		expires_at_ms: expires_at_ms
	}
	sec := expires_at_ms / 1000
	if sec !in s.buckets {
		s.buckets[sec] = [key]
		heap_push_i64(mut s.expiry_order, sec)
	} else if key !in s.buckets[sec] {
		s.buckets[sec] << key
	}
}

pub fn (mut c PartitionedDnsCache) resolve(hostname string, resolver fn (string) ![]string) ![]string {
	norm := hostname.trim_space().trim_right('.').to_lower()
	if norm.len == 0 {
		return error('ssrf_refused: empty hostname')
	}
	// RFC 6761 §6.4: short-circuit .invalid locally without touching OS DNS.
	if norm == 'invalid' || norm.ends_with('.invalid') {
		return error('ssrf_refused: RFC 6761 .invalid domain blocked (${norm})')
	}
	shard_idx := int(fnv1a_u64_in(mut c.hash_seed, norm) % u64(dns_cache_shards))
	now_ms := time.sys_mono_now() / 1_000_000

	c.shards[shard_idx].mu.@lock()
	_ = c.shards[shard_idx].evict_expired_unlocked(now_ms)
	if entry := c.shards[shard_idx].entries[norm] {
		if entry.expires_at_ms > now_ms {
			ips := entry.ips.clone()
			c.shards[shard_idx].mu.unlock()
			return ips
		}
	}
	if existing := c.shards[shard_idx].inflight[norm] {
		c.shards[shard_idx].mu.unlock()
		_ = <-existing.done
		if existing.err_msg.len > 0 {
			return error(existing.err_msg)
		}
		return existing.ips.clone()
	}
	mut call := &DnsInflightCall{
		done: chan bool{cap: 1}
	}
	c.shards[shard_idx].inflight[norm] = call
	c.shards[shard_idx].mu.unlock()

	// Resolve outside shard mutex so concurrent lookups on other hosts proceed.
	res := resolver(norm) or {
		call.err_msg = err.msg()
		c.shards[shard_idx].mu.@lock()
		c.shards[shard_idx].inflight.delete(norm)
		c.shards[shard_idx].mu.unlock()
		call.done.close()
		return error(call.err_msg)
	}
	call.ips = res.clone()
	done_now := time.sys_mono_now() / 1_000_000
	ttl := if c.ttl_ms > 0 { c.ttl_ms } else { dns_cache_default_ttl_ms }
	c.shards[shard_idx].mu.@lock()
	c.shards[shard_idx].insert_unlocked(norm, res, done_now + ttl, done_now)
	c.shards[shard_idx].inflight.delete(norm)
	c.shards[shard_idx].mu.unlock()
	call.done.close()
	return res
}

pub fn resolve_host_ips_cached_in(mut cache PartitionedDnsCache, hostname string) ![]string {
	return cache.resolve(hostname, infra.resolve_host_ips)
}

// ============================================================================
// 4. RFC 9111 304 Not Modified Header Merge + Hysteresis Eviction HTTP Cache
// ============================================================================

const static_hop_by_hop_headers = [
	'connection',
	'keep-alive',
	'proxy-authenticate',
	'proxy-authorization',
	'te',
	'trailer',
	'transfer-encoding',
	'upgrade',
	'content-length',
]

// merge_not_modified_headers implements RFC 9111 §3.2 / §4.3.4 header merging:
// strips static hop-by-hop headers, Content-Length, and any headers dynamically
// nominated by the 304 response's Connection header.
pub fn merge_not_modified_headers(cached map[string]string, resp_304 map[string]string) map[string]string {
	mut excluded := map[string]bool{}
	for h in static_hop_by_hop_headers {
		excluded[h] = true
	}
	for k, v in resp_304 {
		if k.to_lower() == 'connection' {
			for tok in v.split(',') {
				t := tok.trim_space().to_lower()
				if t.len > 0 {
					excluded[t] = true
				}
			}
		}
	}
	mut merged := map[string]string{}
	for k, v in cached {
		merged[k.to_lower()] = v
	}
	for k, v in resp_304 {
		lk := k.to_lower()
		if lk in excluded {
			continue
		}
		merged[lk] = v
	}
	return merged
}

pub struct HttpCacheEntry {
pub mut:
	url           string
	status_code   int
	headers       map[string]string
	body          string
	etag          string
	last_modified string
	byte_size     int
	used_at_ms    i64
	protected     bool
}

@[heap]
pub struct HysteresisHttpCache {
mut:
	mu                sync.Mutex
	entries           map[string]HttpCacheEntry
	used_bytes        int
	max_bytes         int = 16 * 1024 * 1024
	trim_target_bytes int = 12 * 1024 * 1024
}

pub fn (mut c HysteresisHttpCache) get(url string) ?HttpCacheEntry {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	mut e := c.entries[url] or { return none }
	e.used_at_ms = time.sys_mono_now() / 1_000_000
	c.entries[url] = e
	return e
}

pub fn (mut c HysteresisHttpCache) put(entry &HttpCacheEntry) {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	mut e := *entry
	if e.byte_size <= 0 {
		e.byte_size = e.body.len + e.url.len
	}
	if e.used_at_ms == 0 {
		e.used_at_ms = time.sys_mono_now() / 1_000_000
	}
	if old := c.entries[e.url] {
		c.used_bytes -= old.byte_size
	}
	c.entries[e.url] = e
	c.used_bytes += e.byte_size
	if c.used_bytes > c.max_bytes {
		c.prune_hysteresis_unlocked()
	}
}

pub fn (mut c HysteresisHttpCache) revalidate_304(url string, resp_304_headers map[string]string) ?HttpCacheEntry {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	mut e := c.entries[url] or { return none }
	e.headers = merge_not_modified_headers(e.headers, resp_304_headers)
	if et := e.headers['etag'] {
		if et.len > 0 {
			e.etag = et
		}
	}
	if lm := e.headers['last-modified'] {
		if lm.len > 0 {
			e.last_modified = lm
		}
	}
	e.used_at_ms = time.sys_mono_now() / 1_000_000
	c.entries[url] = e
	return e
}

fn (mut c HysteresisHttpCache) prune_hysteresis_unlocked() {
	target := if c.trim_target_bytes > 0 && c.trim_target_bytes <= c.max_bytes {
		c.trim_target_bytes
	} else {
		c.max_bytes * 3 / 4
	}
	if c.used_bytes <= target {
		return
	}
	mut keys := []string{cap: c.entries.len}
	for k, e in c.entries {
		if !e.protected {
			keys << k
		}
	}
	// Sort unprotected candidates by oldest used_at_ms first.
	keys.sort_with_compare(fn [c] (a &string, b &string) int {
		ea := c.entries[*a] or { HttpCacheEntry{} }
		eb := c.entries[*b] or { HttpCacheEntry{} }
		if ea.used_at_ms < eb.used_at_ms {
			return -1
		}
		if ea.used_at_ms > eb.used_at_ms {
			return 1
		}
		return 0
	})
	for k in keys {
		if c.used_bytes <= target {
			break
		}
		if e := c.entries[k] {
			c.used_bytes -= e.byte_size
			c.entries.delete(k)
		}
	}
}

pub fn (mut c HysteresisHttpCache) evict_for_pressure() int {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	mut evicted := 0
	for k in c.entries.keys() {
		if e := c.entries[k] {
			if !e.protected {
				c.used_bytes -= e.byte_size
				if c.used_bytes < 0 {
					c.used_bytes = 0
				}
				c.entries.delete(k)
				evicted++
			}
		}
	}
	return evicted
}

// ============================================================================
// 5. RFC 9421 Lock-Free Domain-Separated Counter Nonces
// ============================================================================

@[heap]
struct Rfc9421NonceGen {
mut:
	seed_ready i64
	seed_mu    sync.Mutex
	seed       [32]u8
	counter    i64
}

fn init_nonce_seed(mut g Rfc9421NonceGen) {
	if stdatomic.load_i64(&g.seed_ready) == 1 {
		return
	}
	g.seed_mu.@lock()
	defer {
		g.seed_mu.unlock()
	}
	if stdatomic.load_i64(&g.seed_ready) == 1 {
		return
	}
	mut filled := false
	if mut f := os.open('/dev/urandom') {
		mut buf := []u8{len: 32}
		mut n := 0
		if read_n := f.read(mut buf) {
			n = read_n
		} else {
			eprintln('[web_fetch] warning: /dev/urandom read failed: ${err}')
		}
		f.close()
		if n == 32 {
			for i in 0 .. 32 {
				g.seed[i] = buf[i]
			}
			filled = true
		}
	}
	if !filled {
		t := u64(time.now().unix_nano()) ^ (u64(os.getpid()) << 32)
		digest := sha512.sum512('esv-fallback-seed:${t}'.bytes())
		for i in 0 .. 32 {
			g.seed[i] = digest[i]
		}
	}
	stdatomic.store_i64(&g.seed_ready, 1)
}

// next_rfc9421_nonce generates a lock-free 64-byte cryptographic nonce using
// SHA-512("esv-rfc9421-nonce\0" || 32B_seed || be64(atomic_counter)).
pub fn next_rfc9421_nonce_in(mut gen Rfc9421NonceGen) string {
	init_nonce_seed(mut gen)
	seq := u64(stdatomic.add_i64(&gen.counter, 1))
	mut preimage := []u8{cap: 18 + 32 + 8}
	preimage << 'esv-rfc9421-nonce'.bytes()
	preimage << u8(0)
	for i in 0 .. 32 {
		preimage << gen.seed[i]
	}
	for shift in [56, 48, 40, 32, 24, 16, 8, 0] {
		preimage << u8((seq >> u64(shift)) & 0xff)
	}
	digest := sha512.sum512(preimage)
	return base64.url_encode(digest[..])
}

// ============================================================================
// 6. Atomic PENDING -> COMMITTED / CANCELLED CAS Cancellation State Machine
//    + Generational Writer Tokens
// ============================================================================

pub const fetch_cancel_pending = u64(0)
pub const fetch_cancel_committed = u64(1)
pub const fetch_cancel_cancelled = u64(2)

@[heap]
pub struct FetchCancelState {
mut:
	state      u64
	generation i64
	parent     &FetchCancelState = unsafe { nil }
}

pub struct FetchWriterToken {
pub:
	state      &FetchCancelState = unsafe { nil }
	generation i64
}

pub fn new_fetch_cancel_state() &FetchCancelState {
	return &FetchCancelState{
		state:      fetch_cancel_pending
		generation: 0
		parent:     unsafe { nil }
	}
}

pub fn (s &FetchCancelState) child_for_subrequest() &FetchCancelState {
	return &FetchCancelState{
		state:      fetch_cancel_pending
		generation: 0
		parent:     unsafe { s }
	}
}

pub fn (s &FetchCancelState) is_cancelled() bool {
	if stdatomic.load_u64(&s.state) == fetch_cancel_cancelled {
		return true
	}
	if s.parent != unsafe { nil } {
		return s.parent.is_cancelled()
	}
	return false
}

fn (s &FetchCancelState) current_state() u64 {
	return stdatomic.load_u64(&s.state)
}

// cancel_if_pending atomically arbitrates PENDING -> CANCELLED via CAS.
// Returns true iff this call transitioned PENDING -> CANCELLED.
pub fn (mut s FetchCancelState) cancel_if_pending() bool {
	return stdatomic.compare_and_swap_u64(&s.state, fetch_cancel_pending, fetch_cancel_cancelled)
}

// begin_attempt mints an owned generational writer token; any prior attempt's
// token immediately becomes stale and can never commit.
pub fn (mut s FetchCancelState) begin_attempt() FetchWriterToken {
	gen := stdatomic.add_i64(&s.generation, 1)
	return FetchWriterToken{
		state:      s
		generation: gen
	}
}

pub fn (t FetchWriterToken) is_stale() bool {
	if t.state == unsafe { nil } {
		return true
	}
	if stdatomic.load_i64(&t.state.generation) != t.generation {
		return true
	}
	return t.state.is_cancelled()
}

// try_commit atomically transitions PENDING -> COMMITTED iff this token is
// still the active generation and neither this state nor any parent is cancelled.
pub fn (t FetchWriterToken) try_commit() bool {
	if t.is_stale() {
		return false
	}
	return stdatomic.compare_and_swap_u64(&t.state.state, fetch_cancel_pending, fetch_cancel_committed)
}

fn resolve_redirect_url(base_url string, location string) string {
	loc := location.trim_space()
	loc_lower := loc.to_lower()
	if loc_lower.starts_with('http://') || loc_lower.starts_with('https://') {
		return loc
	}
	mut clean_base := base_url
	if h := clean_base.index('#') {
		clean_base = clean_base[..h]
	}
	if q := clean_base.index('?') {
		clean_base = clean_base[..q]
	}
	scheme_end := clean_base.index('://') or { return loc }
	scheme := clean_base[..scheme_end]
	if loc.starts_with('//') {
		return '${scheme}:${loc}'
	}
	rest := clean_base[scheme_end + 3..]
	slash_idx := rest.index('/') or { rest.len }
	origin := clean_base[..scheme_end + 3 + slash_idx]
	if loc.starts_with('/') {
		return '${origin}${loc}'
	}
	last_slash := clean_base.last_index('/') or { return '${origin}/${loc}' }
	if last_slash < scheme_end + 3 {
		return '${origin}/${loc}'
	}
	return clean_base[..last_slash + 1] + loc
}

fn check_robots_for_fetch(target_url string, cfg WebToolsConfig, parent_cancel &FetchCancelState, mut wt_st WebToolsState, mut infra_st infra.ServerInfraState) ! {
	child_cancel := parent_cancel.child_for_subrequest()
	tok := child_cancel.begin_attempt()
	scheme_end := target_url.index('://') or {
		eprintln('[web_fetch] warning: check_robots_for_fetch missing URL scheme')
		return
	}
	rest := target_url[scheme_end + 3..]
	slash_idx := rest.index('/') or { rest.len }
	origin := target_url[..scheme_end + 3 + slash_idx]
	path_and_query := if slash_idx < rest.len { rest[slash_idx..] } else { '/' }
	robots_url := '${origin}/robots.txt'
	fetched := fetch_url_pinned_ex(robots_url, cfg.allowed_nets, web_fetch_ua, 65536, cfg.no_proxy,
		mut wt_st, mut infra_st) or {
		_ = child_cancel.cancel_if_pending()
		if err.msg().starts_with('ssrf_refused:') {
			return err
		}
		return
	}
	if tok.is_stale() || !tok.try_commit() {
		return error('fetch cancelled during robots.txt check')
	}
	policy := parse_robots_txt(fetched.resp.body, web_fetch_ua, fetched.resp.status_code)
	if !robots_is_allowed(policy, path_and_query) {
		return error('robots_disallowed: origin robots.txt disallows ${redact_url_for_log(target_url)}')
	}
}
