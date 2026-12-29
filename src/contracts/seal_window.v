module contracts

import sync.stdatomic

// Pure L0 atomic seal-window slot and bounded-backoff RAII guard shared across
// kv and recovery without creating an L2 -> recovery dependency.

pub const seal_window_max_retries = 32

// SealWindowSlot packs bit 0 (active seal bit) and bits 1..63 (monotonic slot generation)
// into a single atomic word so concurrent demote/eviction cannot bump generation mid-seal.
pub struct SealWindowSlot {
pub mut:
	state u64
}

pub fn new_seal_window_slot() SealWindowSlot {
	return SealWindowSlot{}
}

pub struct SealWindowGuard {
pub mut:
	slot        &SealWindowSlot = unsafe { nil }
	claimed     bool
	claimed_gen u64
	attempts    int
}

pub fn (s &SealWindowSlot) generation() u64 {
	return stdatomic.load_u64(&s.state) >> 1
}

// try_claim_seal attempts an atomic seal claim with a bounded retry cap (default 32).
// Fails open cleanly with claimed=false without deadlock when contended beyond cap.
pub fn (mut s SealWindowSlot) try_claim_seal(max_retries int) SealWindowGuard {
	cap := if max_retries > 0 && max_retries <= seal_window_max_retries {
		max_retries
	} else {
		seal_window_max_retries
	}
	for attempt := 0; attempt < cap; attempt++ {
		cur := stdatomic.load_u64(&s.state)
		if (cur & u64(1)) == 0 {
			if stdatomic.compare_and_swap_u64(&s.state, cur, cur | u64(1)) {
				return SealWindowGuard{
					slot:        &s
					claimed:     true
					claimed_gen: cur >> 1
					attempts:    attempt + 1
				}
			}
		}
	}
	return SealWindowGuard{
		slot:        &s
		claimed:     false
		claimed_gen: 0
		attempts:    cap
	}
}

// try_bump_generation atomically advances the victim slot generation iff unsealed.
// Returns false when a SealWindowGuard holds the seal bit or CAS loses to a seal claim.
pub fn (mut s SealWindowSlot) try_bump_generation() bool {
	cur := stdatomic.load_u64(&s.state)
	if (cur & u64(1)) != 0 {
		return false
	}
	next := ((cur >> 1) + u64(1)) << 1
	return stdatomic.compare_and_swap_u64(&s.state, cur, next)
}

// release clears the active seal bit while preserving the exact claimed generation.
pub fn (mut g SealWindowGuard) release() {
	if !g.claimed || g.slot == unsafe { nil } {
		return
	}
	expected := (g.claimed_gen << 1) | u64(1)
	unsealed := g.claimed_gen << 1
	stdatomic.compare_and_swap_u64(&g.slot.state, expected, unsealed)
	g.claimed = false
}
