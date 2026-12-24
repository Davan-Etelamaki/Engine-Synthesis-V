module scheduler

import math

// Latency-hiding scheduling policies:
// 1. LateCommitPacer: adaptive overlap lead estimator that shrinks lead_factor
//    by 0.9 on overrun so newly arrived prompts slip in behind step N.
// 2. BatchPrefixHoldback: chained 32-token block hash holdback deferring
//    same-round duplicate uncached prefixes by 1 round to convert duplicate
//    prefills into prefix-cache hits.
// 3. should_admit_refill: batch-aware freed-slot refill gate (max_running / 8
//    when max_running >= 128) avoiding 1-by-1 prefill/decode mode switches.

pub const holdback_prefix_block_tokens = 32
const fnv1a_64_offset = u64(14695981039346656037)
const fnv1a_64_prime = u64(1099511628211)

// LateCommitPacer estimates the host-side launch lead time before step N ends:
//   lead_ns = lead_factor * host_launch + lead_margin + lead_share * step_dur
// On overrun, lead_factor shrinks by 0.9 so late-arriving prompts slip into
// the next step boundary without waiting two full steps.
pub struct LateCommitPacer {
pub mut:
	lead_factor      f64 = 1.0
	lead_margin_ns   i64 = 250_000
	lead_share       f64 = 0.15
	ema_host_launch  f64
	ema_step_dur     f64
	ema_alpha        f64 = 0.2
	min_lead_factor  f64 = 0.25
	max_lead_factor  f64 = 2.0
	overrun_count    u64
	on_time_count    u64
}

pub fn new_late_commit_pacer() LateCommitPacer {
	return LateCommitPacer{}
}

// estimate_lead_ns computes the host launch lead window in nanoseconds.
pub fn (p &LateCommitPacer) estimate_lead_ns(host_launch_ns i64, step_dur_ns i64) i64 {
	hl := if host_launch_ns > 0 { f64(host_launch_ns) } else { p.ema_host_launch }
	sd := if step_dur_ns > 0 { f64(step_dur_ns) } else { p.ema_step_dur }
	margin := if p.lead_margin_ns > 0 { f64(p.lead_margin_ns) } else { 0.0 }
	raw := p.lead_factor * hl + margin + p.lead_share * sd
	if math.is_nan(raw) || math.is_inf(raw, 0) || raw <= 0.0 {
		return 0
	}
	return i64(math.round(raw))
}

// observe_step records host launch and step durations, shrinking lead_factor by
// 0.9 on overrun and recovering gently on on-time completions.
pub fn (mut p LateCommitPacer) observe_step(host_launch_ns i64, step_dur_ns i64, overrun bool) i64 {
	alpha := if p.ema_alpha > 0.0 && p.ema_alpha <= 1.0 { p.ema_alpha } else { 0.2 }
	if host_launch_ns > 0 {
		if p.ema_host_launch <= 0.0 {
			p.ema_host_launch = f64(host_launch_ns)
		} else {
			p.ema_host_launch = (1.0 - alpha) * p.ema_host_launch + alpha * f64(host_launch_ns)
		}
	}
	if step_dur_ns > 0 {
		if p.ema_step_dur <= 0.0 {
			p.ema_step_dur = f64(step_dur_ns)
		} else {
			p.ema_step_dur = (1.0 - alpha) * p.ema_step_dur + alpha * f64(step_dur_ns)
		}
	}
	min_f := if p.min_lead_factor > 0.0 { p.min_lead_factor } else { 0.25 }
	max_f := if p.max_lead_factor >= min_f { p.max_lead_factor } else { 2.0 }
	if overrun {
		p.lead_factor *= 0.9
		if p.lead_factor < min_f {
			p.lead_factor = min_f
		}
		p.overrun_count++
	} else {
		p.on_time_count++
		if p.lead_factor < 1.0 {
			p.lead_factor *= 1.02
			if p.lead_factor > 1.0 {
				p.lead_factor = 1.0
			}
		} else if p.lead_factor > max_f {
			p.lead_factor = max_f
		}
	}
	return p.estimate_lead_ns(host_launch_ns, step_dur_ns)
}

// can_late_commit returns true when remaining_step_ns is large enough to stage
// a newly arrived prompt behind step N without causing a two-step bubble.
pub fn (p &LateCommitPacer) can_late_commit(remaining_step_ns i64, host_launch_ns i64, step_dur_ns i64) bool {
	if remaining_step_ns <= 0 {
		return false
	}
	return remaining_step_ns >= p.estimate_lead_ns(host_launch_ns, step_dur_ns)
}

@[inline]
fn fnv1a_mix_u32(h u64, v u32) u64 {
	mut acc := h
	acc = (acc ^ u64(v & 0xff)) * fnv1a_64_prime
	acc = (acc ^ u64((v >> 8) & 0xff)) * fnv1a_64_prime
	acc = (acc ^ u64((v >> 16) & 0xff)) * fnv1a_64_prime
	acc = (acc ^ u64((v >> 24) & 0xff)) * fnv1a_64_prime
	return acc
}

// chained_block_hashes_32 computes chained 64-bit FNV-1a block hashes for every
// full 32-token block in tokens.
pub fn chained_block_hashes_32(tokens []u32) []u64 {
	n_blocks := tokens.len / holdback_prefix_block_tokens
	if n_blocks <= 0 {
		return []u64{}
	}
	mut hashes := []u64{cap: n_blocks}
	mut h := fnv1a_64_offset
	for b := 0; b < n_blocks; b++ {
		base := b * holdback_prefix_block_tokens
		h = fnv1a_mix_u32(h, u32(b))
		for i := 0; i < holdback_prefix_block_tokens; i++ {
			h = fnv1a_mix_u32(h, tokens[base + i])
		}
		hashes << if h == 0 { u64(1) } else { h }
	}
	return hashes
}

// uncached_leading_block_hash returns a chained 64-bit hash covering the prefix
// through the first full 32-token uncached block starting at cached_prefix_tokens.
// Returns 0 when fewer than 32 uncached tokens remain.
pub fn uncached_leading_block_hash(tokens []u32, cached_prefix_tokens int) u64 {
	start := if cached_prefix_tokens > 0 { cached_prefix_tokens } else { 0 }
	if tokens.len - start < holdback_prefix_block_tokens {
		return 0
	}
	if start == 0 {
		hashes := chained_block_hashes_32(tokens[..holdback_prefix_block_tokens])
		return if hashes.len > 0 { hashes[0] } else { u64(0) }
	}
	mut h := fnv1a_64_offset
	for i := 0; i < start; i++ {
		h = fnv1a_mix_u32(h, tokens[i])
	}
	h = fnv1a_mix_u32(h, u32(start))
	for i := 0; i < holdback_prefix_block_tokens; i++ {
		h = fnv1a_mix_u32(h, tokens[start + i])
	}
	return if h == 0 { u64(1) } else { h }
}

// BatchPrefixHoldback defers a waiting request by at most 1 round when it shares
// >= 32 uncached leading tokens with a request already admitted in the same round,
// converting redundant same-round prefills into prefix-cache hits.
pub struct BatchPrefixHoldback {
pub mut:
	held_at_step map[int]u64
	held_count   u64
}

pub fn new_batch_prefix_holdback() BatchPrefixHoldback {
	return BatchPrefixHoldback{
		held_at_step: map[int]u64{}
	}
}

// should_hold_back returns true if job_id should wait 1 round because an
// already-admitted job in this round shares the same uncached 32-token block.
pub fn (mut h BatchPrefixHoldback) should_hold_back(job_id int, uncached_block_hash u64, admitted_block_hashes map[u64]bool, step_index u64) bool {
	if uncached_block_hash == 0 {
		h.held_at_step.delete(job_id)
		return false
	}
	if prev_step := h.held_at_step[job_id] {
		if step_index > prev_step {
			// 1-round holdback expired: release on the next round.
			h.held_at_step.delete(job_id)
			return false
		}
		return true
	}
	if admitted_block_hashes[uncached_block_hash] {
		h.held_at_step[job_id] = step_index
		h.held_count++
		return true
	}
	return false
}

pub fn (mut h BatchPrefixHoldback) retire(job_id int) {
	h.held_at_step.delete(job_id)
}

// should_admit_refill batches freed-slot refills (max_running / 8 when
// max_running >= 128) to avoid 1-by-1 prefill/decode mode switches.
// Always admits when the engine is idle or a waiting job is starving.
pub fn should_admit_refill(running_count int, max_running int, waiting_count int, has_starving bool) bool {
	if waiting_count <= 0 || max_running <= 0 || running_count >= max_running {
		return false
	}
	if running_count <= 0 || has_starving {
		return true
	}
	if max_running < 128 {
		return true
	}
	free_slots := max_running - running_count
	min_refill_batch := max_running / 8
	return free_slots >= min_refill_batch
}
