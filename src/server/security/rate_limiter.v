// Per-client token-bucket rate limiter shared by AuthSecurityState and server.http.
module security

import net.http
import sync
import time

pub struct ClientTokenBucket {
pub mut:
	tokens_milli i64
	last_refill  u64
}

pub const rate_limit_max_buckets = 4096

@[heap]
pub struct RateLimiter {
pub mut:
	mu        sync.Mutex
	buckets   map[string]ClientTokenBucket
	ring      []string
	ring_head int
}

pub fn new_rate_limiter() &RateLimiter {
	return &RateLimiter{}
}

pub fn parse_rate_limit_rps_int(raw string) i64 {
	t := raw.trim_space()
	if t.len == 0 || t.len > 9 {
		return 0
	}
	mut v := i64(0)
	for ch in t.bytes() {
		if ch < `0` || ch > `9` {
			return 0
		}
		v = v * 10 + i64(ch - `0`)
	}
	return if v > 0 { v } else { 0 }
}

pub fn rate_limit_allow_client_with_state(mut rl RateLimiter, client_key string, rps i64) bool {
	key := if client_key.len > 0 { client_key } else { 'local' }
	if rps <= 0 {
		return true
	}
	now_ns := time.sys_mono_now()
	rl.mu.@lock()
	defer {
		rl.mu.unlock()
	}
	burst_milli := if rps < 1 { i64(1000) } else { rps * 1000 }
	if key !in rl.buckets {
		if rl.buckets.len >= rate_limit_max_buckets && rl.ring.len > 0 {
			// O(1) FIFO ring eviction under lock (avoids O(N) scan DoS).
			old_key := rl.ring[rl.ring_head]
			rl.buckets.delete(old_key)
			rl.ring[rl.ring_head] = key
			rl.ring_head = (rl.ring_head + 1) % rl.ring.len
		} else {
			rl.ring << key
		}
	}
	mut b := rl.buckets[key] or {
		ClientTokenBucket{
			tokens_milli: burst_milli
			last_refill:  now_ns
		}
	}
	if now_ns > b.last_refill {
		elapsed_ms := i64((now_ns - b.last_refill) / 1_000_000)
		if elapsed_ms > 0 {
			b.last_refill += u64(elapsed_ms) * 1_000_000
			if elapsed_ms >= burst_milli / rps {
				b.tokens_milli = burst_milli
			} else {
				b.tokens_milli += elapsed_ms * rps
				if b.tokens_milli > burst_milli {
					b.tokens_milli = burst_milli
				}
			}
		}
	}
	if b.tokens_milli < 1000 {
		rl.buckets[key] = b
		return false
	}
	b.tokens_milli -= 1000
	rl.buckets[key] = b
	return true
}

pub fn rate_limit_reset_state(mut rl RateLimiter) {
	rl.mu.@lock()
	rl.buckets.clear()
	rl.ring.clear()
	rl.ring_head = 0
	rl.mu.unlock()
}

pub fn request_client_key_trusted(req http.Request, peer_ip string, trusted_proxies []CidrRule) string {
	if trusted_proxies.len > 0 && peer_ip.len > 0 && cidr_allows_ip(trusted_proxies, peer_ip) {
		if xff := req.header.get_custom('X-Forwarded-For') {
			// Walk right-to-left skipping trusted proxy hops so an attacker-supplied
			// left-most X-Forwarded-For value cannot spoof the rate-limit key.
			parts := xff.split(',')
			mut last_non_empty := ''
			for i := parts.len - 1; i >= 0; i-- {
				hop := parts[i].trim_space()
				if hop.len == 0 {
					continue
				}
				if last_non_empty.len == 0 {
					last_non_empty = hop
				}
				if !cidr_allows_ip(trusted_proxies, hop) {
					return hop
				}
			}
			if last_non_empty.len > 0 {
				return last_non_empty
			}
		}
		if xri := req.header.get_custom('X-Real-IP') {
			t := xri.trim_space()
			if t.len > 0 {
				return t
			}
		}
	}
	return if peer_ip.len > 0 { peer_ip } else { 'local' }
}
