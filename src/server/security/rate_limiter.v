// Per-client token-bucket rate limiter shared by AuthSecurityState and server.http.
module security

import net.http
import sync
import time

pub enum RateLimitKind {
	rpm
	tpm
	per_model
	concurrency
}

pub struct RateLimitDescriptor {
pub:
	kind             RateLimitKind
	key              string
	limit            i64
	cost             i64 = 1
	refill_window_ms i64 = 60_000
}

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
	inflight  map[string]i64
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

fn descriptor_bucket_key(d &RateLimitDescriptor) string {
	eff_key := if d.key.len > 0 { d.key } else { 'local' }
	return match d.kind {
		.rpm { 'rpm:${eff_key}' }
		.tpm { 'tpm:${eff_key}' }
		.per_model { 'per_model:${eff_key}' }
		.concurrency { 'concurrency:${eff_key}' }
	}
}

fn u128_mul(a u64, b u64) (u64, u64) {
	a_lo := a & u64(0xffffffff)
	a_hi := a >> 32
	b_lo := b & u64(0xffffffff)
	b_hi := b >> 32
	p0 := a_lo * b_lo
	p1 := a_lo * b_hi
	p2 := a_hi * b_lo
	p3 := a_hi * b_hi
	mid := (p0 >> 32) + (p1 & u64(0xffffffff)) + (p2 & u64(0xffffffff))
	lo := (p0 & u64(0xffffffff)) | (mid << 32)
	hi := p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32)
	return hi, lo
}

// u128_div_u64 divides the 128-bit integer (hi:lo) by d (d > 0), returning (quot, rem).
// If hi >= d (quotient would exceed u64), returns (max_u64, 0) safely without trapping.
fn u128_div_u64(hi u64, lo u64, d u64) (u64, u64) {
	if d == 0 || hi >= d {
		return max_u64, 0
	}
	mut rem := hi
	mut quot := u64(0)
	for i := 63; i >= 0; i-- {
		bit := (lo >> u64(i)) & u64(1)
		top := rem >> 63
		rem = (rem << 1) | bit
		if top != 0 || rem >= d {
			rem -= d
			quot |= u64(1) << u64(i)
		}
	}
	return quot, rem
}

fn mul_div_u64_floor(a u64, b u64, d u64) u64 {
	if d == 0 {
		return 0
	}
	hi, lo := u128_mul(a, b)
	q, _ := u128_div_u64(hi, lo, d)
	return q
}

fn mul_div_u64_ceil(a u64, b u64, d u64) u64 {
	if d == 0 {
		return 0
	}
	hi, lo := u128_mul(a, b)
	q, r := u128_div_u64(hi, lo, d)
	if r > 0 && q < max_u64 {
		return q + 1
	}
	return q
}

fn refill_bucket_milli(existing ClientTokenBucket, burst_milli i64, window_ms i64, now_ns u64) ClientTokenBucket {
	mut b := existing
	if b.tokens_milli < 0 {
		b.tokens_milli = 0
	}
	if b.tokens_milli > burst_milli {
		b.tokens_milli = burst_milli
	}
	if now_ns <= b.last_refill || window_ms <= 0 || burst_milli <= 0 {
		return b
	}
	elapsed_ms := (now_ns - b.last_refill) / 1_000_000
	if elapsed_ms == 0 {
		return b
	}
	if elapsed_ms >= u64(window_ms) {
		b.tokens_milli = burst_milli
		b.last_refill = now_ns
		return b
	}
	added_u := mul_div_u64_floor(elapsed_ms, u64(burst_milli), u64(window_ms))
	if added_u == 0 {
		return b
	}
	remaining := u64(burst_milli - b.tokens_milli)
	if added_u >= remaining {
		b.tokens_milli = burst_milli
		b.last_refill = now_ns
	} else {
		b.tokens_milli += i64(added_u)
		// Ceil division guarantees granted tokens never exceed the configured rate on sub-token steps.
		consumed_ms := mul_div_u64_ceil(added_u, u64(window_ms), u64(burst_milli))
		if consumed_ms >= elapsed_ms {
			b.last_refill += elapsed_ms * 1_000_000
		} else {
			b.last_refill += consumed_ms * 1_000_000
		}
	}
	return b
}

// try_acquire_all atomically validates and commits every descriptor under rl.mu.
// If any descriptor fails capacity checks (including duplicate keys within the
// same batch), zero buckets, ring slots, or inflight counters are modified.
// Concurrency descriptors fail closed until callers wire a paired release hook.
pub fn (mut rl RateLimiter) try_acquire_all(descriptors []RateLimitDescriptor) bool {
	if descriptors.len == 0 {
		return true
	}
	now_ns := time.sys_mono_now()
	rl.mu.@lock()
	defer {
		rl.mu.unlock()
	}
	mut staged_buckets := map[string]ClientTokenBucket{}

	// Phase 1: validate all descriptors against staged copies without mutating rl.
	for d in descriptors {
		if d.kind == .concurrency {
			// Fail closed: no production release_all caller is wired yet, so granting
			// concurrency slots would leak permanently until reset.
			eprintln('[rate_limiter] warn=concurrency_descriptor_rejected_no_release_hook')
			return false
		}
		if d.limit <= 0 {
			continue
		}
		cost := if d.cost > 0 { d.cost } else { i64(1) }
		if d.limit > max_i64 / 1000 || cost > d.limit {
			return false
		}
		bkey := descriptor_bucket_key(&d)
		burst_milli := d.limit * 1000
		cost_milli := cost * 1000
		window_ms := if d.refill_window_ms > 0 { d.refill_window_ms } else { i64(60_000) }
		mut b := if sb := staged_buckets[bkey] {
			if sb.tokens_milli > burst_milli {
				ClientTokenBucket{
					tokens_milli: burst_milli
					last_refill:  sb.last_refill
				}
			} else {
				sb
			}
		} else if eb := rl.buckets[bkey] {
			refill_bucket_milli(eb, burst_milli, window_ms, now_ns)
		} else {
			ClientTokenBucket{
				tokens_milli: burst_milli
				last_refill:  now_ns
			}
		}
		if b.tokens_milli < cost_milli {
			return false
		}
		b.tokens_milli -= cost_milli
		staged_buckets[bkey] = b
	}

	// Phase 2: commit all validated updates atomically under rl.mu.
	for bkey, b in staged_buckets {
		if bkey !in rl.buckets {
			if rl.buckets.len >= rate_limit_max_buckets && rl.ring.len > 0 {
				// O(1) FIFO ring eviction under lock (avoids O(N) scan DoS).
				old_key := rl.ring[rl.ring_head]
				rl.buckets.delete(old_key)
				rl.ring[rl.ring_head] = bkey
				rl.ring_head = (rl.ring_head + 1) % rl.ring.len
			} else {
				rl.ring << bkey
			}
		}
		rl.buckets[bkey] = b
	}
	return true
}

pub fn rate_limit_allow_client_with_state(mut rl RateLimiter, client_key string, rps i64) bool {
	if rps <= 0 {
		return true
	}
	return rl.try_acquire_all([
		RateLimitDescriptor{
			kind:             .rpm
			key:              if client_key.len > 0 { client_key } else { 'local' }
			limit:            rps
			cost:             1
			refill_window_ms: 1_000
		},
	])
}

pub fn rate_limit_reset_state(mut rl RateLimiter) {
	rl.mu.@lock()
	rl.buckets.clear()
	rl.inflight.clear()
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
