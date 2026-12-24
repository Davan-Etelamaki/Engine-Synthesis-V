module recovery

import sync.stdatomic

// O(1) allocation-free coherence watchdog, lock-free SPSC seqlock control plane,
// and bounded-backoff RAII seal window guard for speculative decode recovery.

pub const watchdog_ring_cap = 64
pub const watchdog_ring_mask = 63
pub const watchdog_max_period = 8
pub const watchdog_min_repeats = 3
pub const watchdog_default_run_len = 16
pub const watchdog_default_accept_window = 32
pub const watchdog_default_accept_min_ratio = 0.15
pub const watchdog_default_max_rollbacks = 2
pub const watchdog_default_cooldown_steps = u64(16)
pub const seal_window_max_retries = 32

pub enum WatchdogReason {
	none
	single_token_collapse
	ngram_period_loop
	spec_accept_collapse
}

pub struct WatchdogDecision {
pub:
	triggered         bool
	reason            WatchdogReason
	detected_period   int
	run_len           int
	accept_ratio      f64
	rollback_allowed  bool
	should_quarantine bool
}

// CoherenceWatchdog uses a fixed 64-slot stack ring buffer (zero heap allocations
// per step) to detect single-token collapse, period-p n-gram loops (p in 1..8,
// min_repeats=3), and 64-bit bitset speculative-acceptance collapse.
pub struct CoherenceWatchdog {
pub mut:
	ring              [64]u32
	head              int
	count             int
	total_steps       u64
	last_token        u32
	run_len           int
	accept_hist       u64
	accept_count      int
	draft_credits     int
	rollbacks_used    int
	max_rollbacks     int = watchdog_default_max_rollbacks
	run_len_threshold int = watchdog_default_run_len
	min_repeats       int = watchdog_min_repeats
	accept_window     int = watchdog_default_accept_window
	accept_min_ratio  f64 = watchdog_default_accept_min_ratio
	cooldown_steps    [4]u64
	cooldown_until    [4]u64
}

pub fn new_coherence_watchdog() CoherenceWatchdog {
	mut w := CoherenceWatchdog{}
	w.cooldown_steps[int(WatchdogReason.single_token_collapse)] = watchdog_default_cooldown_steps
	w.cooldown_steps[int(WatchdogReason.ngram_period_loop)] = watchdog_default_cooldown_steps
	w.cooldown_steps[int(WatchdogReason.spec_accept_collapse)] = watchdog_default_cooldown_steps
	return w
}

@[inline]
fn popcount_u64(x u64) int {
	mut v := x
	v = v - ((v >> 1) & u64(0x5555555555555555))
	v = (v & u64(0x3333333333333333)) + ((v >> 2) & u64(0x3333333333333333))
	v = (v + (v >> 4)) & u64(0x0f0f0f0f0f0f0f0f)
	return int((v * u64(0x0101010101010101)) >> 56)
}

@[inline]
fn (w &CoherenceWatchdog) ring_at_back(offset int) u32 {
	return w.ring[(w.head - 1 - offset) & watchdog_ring_mask]
}

fn (w &CoherenceWatchdog) detect_ngram_period() int {
	reps := if w.min_repeats >= 2 { w.min_repeats } else { watchdog_min_repeats }
	for p := 1; p <= watchdog_max_period; p++ {
		if w.count < p * reps {
			continue
		}
		mut matched := true
		for r := 1; r < reps && matched; r++ {
			base := r * p
			for j := 0; j < p; j++ {
				if w.ring_at_back(j) != w.ring_at_back(base + j) {
					matched = false
					break
				}
			}
		}
		if matched {
			return p
		}
	}
	return 0
}

fn (w &CoherenceWatchdog) current_accept_ratio() (f64, bool) {
	win := if w.accept_window < 1 {
		1
	} else if w.accept_window > 64 {
		64
	} else {
		w.accept_window
	}
	if w.accept_count < win {
		return 1.0, false
	}
	mask := if win >= 64 { ~u64(0) } else { (u64(1) << u64(win)) - u64(1) }
	hits := popcount_u64(w.accept_hist & mask)
	return f64(hits) / f64(win), true
}

pub fn (w &CoherenceWatchdog) can_rollback() bool {
	return w.rollbacks_used < w.max_rollbacks
}

// observe_step records one decoded token and optional speculative-acceptance outcome
// in O(1) time with zero heap allocations, applying per-reason cooldowns.
pub fn (mut w CoherenceWatchdog) observe_step(token_id u32, spec_checked bool, spec_accepted bool) WatchdogDecision {
	w.ring[w.head] = token_id
	w.head = (w.head + 1) & watchdog_ring_mask
	if w.count < watchdog_ring_cap {
		w.count++
	}
	w.total_steps++
	if w.count == 1 {
		w.last_token = token_id
		w.run_len = 1
	} else if token_id == w.last_token {
		w.run_len++
	} else {
		w.last_token = token_id
		w.run_len = 1
	}
	if spec_checked {
		w.accept_hist = (w.accept_hist << 1) | if spec_accepted { u64(1) } else { u64(0) }
		if w.accept_count < 64 {
			w.accept_count++
		}
		if spec_accepted {
			w.draft_credits++
		}
	}
	ratio, ratio_ready := w.current_accept_ratio()
	run_thresh := if w.run_len_threshold > 0 { w.run_len_threshold } else { watchdog_default_run_len }

	// 1. Single-token collapse (run_len >= threshold).
	if w.run_len >= run_thresh {
		ridx := int(WatchdogReason.single_token_collapse)
		if w.total_steps >= w.cooldown_until[ridx] {
			w.cooldown_until[ridx] = w.total_steps + w.cooldown_steps[ridx]
			allow_rb := w.can_rollback()
			return WatchdogDecision{
				triggered:         true
				reason:            .single_token_collapse
				detected_period:   1
				run_len:           w.run_len
				accept_ratio:      ratio
				rollback_allowed:  allow_rb
				should_quarantine: !allow_rb
			}
		}
	}

	// 2. Period-p n-gram loop (p in 1..8, min_repeats=3).
	period := w.detect_ngram_period()
	if period > 0 {
		ridx := int(WatchdogReason.ngram_period_loop)
		if w.total_steps >= w.cooldown_until[ridx] {
			w.cooldown_until[ridx] = w.total_steps + w.cooldown_steps[ridx]
			allow_rb := w.can_rollback()
			return WatchdogDecision{
				triggered:         true
				reason:            .ngram_period_loop
				detected_period:   period
				run_len:           w.run_len
				accept_ratio:      ratio
				rollback_allowed:  allow_rb
				should_quarantine: !allow_rb
			}
		}
	}

	// 3. 64-bit bitset speculative acceptance collapse (popcount(accept_hist & mask) / w < 0.15).
	if ratio_ready && ratio < w.accept_min_ratio {
		ridx := int(WatchdogReason.spec_accept_collapse)
		if w.total_steps >= w.cooldown_until[ridx] {
			w.cooldown_until[ridx] = w.total_steps + w.cooldown_steps[ridx]
			allow_rb := w.can_rollback()
			return WatchdogDecision{
				triggered:         true
				reason:            .spec_accept_collapse
				detected_period:   0
				run_len:           w.run_len
				accept_ratio:      ratio
				rollback_allowed:  allow_rb
				should_quarantine: !allow_rb
			}
		}
	}

	return WatchdogDecision{
		triggered:         false
		reason:            .none
		detected_period:   0
		run_len:           w.run_len
		accept_ratio:      ratio
		rollback_allowed:  w.can_rollback()
		should_quarantine: false
	}
}

// rewind revokes up to n trailing tokens from the fixed ring, revokes draft credits,
// recomputes run_len from the surviving suffix, and enforces the max_rollbacks cap.
pub fn (mut w CoherenceWatchdog) rewind(n int) int {
	if n <= 0 || w.count <= 0 || !w.can_rollback() {
		return 0
	}
	actual := if n < w.count { n } else { w.count }
	w.count -= actual
	w.head = (w.head - actual) & watchdog_ring_mask
	w.draft_credits = if w.draft_credits > actual { w.draft_credits - actual } else { 0 }
	w.rollbacks_used++
	if w.count == 0 {
		w.last_token = 0
		w.run_len = 0
		return actual
	}
	w.last_token = w.ring_at_back(0)
	mut rl := 1
	for k := 1; k < w.count; k++ {
		if w.ring_at_back(k) == w.last_token {
			rl++
		} else {
			break
		}
	}
	w.run_len = rl
	return actual
}

// reset clears watchdog ring history, rollback budget, and cooldowns for a fresh sequence.
pub fn (mut w CoherenceWatchdog) reset() {
	w.head = 0
	w.count = 0
	w.last_token = 0
	w.run_len = 0
	w.accept_hist = 0
	w.accept_count = 0
	w.draft_credits = 0
	w.rollbacks_used = 0
	for i := 0; i < 4; i++ {
		w.cooldown_until[i] = 0
	}
}

// ControlPlaneAdvice carries lock-free policy parameters published by the SPSC control plane.
pub struct ControlPlaneAdvice {
pub:
	max_draft_width  int
	spec_enabled     bool
	temp_scale_milli int
	valid_until_step u64
}

pub fn default_local_control_advice() ControlPlaneAdvice {
	return ControlPlaneAdvice{
		max_draft_width:  8
		spec_enabled:     true
		temp_scale_milli: 1000
		valid_until_step: 0
	}
}

@[inline]
fn pack_control_advice(a ControlPlaneAdvice) u64 {
	w := u64(if a.max_draft_width < 0 {
		0
	} else if a.max_draft_width > 65535 {
		65535
	} else {
		a.max_draft_width
	})
	sp := if a.spec_enabled { u64(1) } else { u64(0) }
	ts := u64(if a.temp_scale_milli < 0 {
		0
	} else if a.temp_scale_milli > 65535 {
		65535
	} else {
		a.temp_scale_milli
	})
	return w | (sp << 16) | (ts << 17)
}

@[inline]
fn unpack_control_advice(packed u64, valid_until u64) ControlPlaneAdvice {
	return ControlPlaneAdvice{
		max_draft_width:  int(packed & u64(0xffff))
		spec_enabled:     ((packed >> 16) & u64(1)) != 0
		temp_scale_milli: int((packed >> 17) & u64(0xffff))
		valid_until_step: valid_until
	}
}

pub struct SeqlockReadResult {
pub:
	advice             ControlPlaneAdvice
	from_control_plane bool
	torn_or_odd        bool
	ttl_expired        bool
	loads_used         int
}

// SeqlockControlSlot implements a lock-free SPSC seqlock control plane.
// Reader executes at most 4 atomic loads (<= 5 guaranteed) with zero spinning:
// any odd/torn sequence or expired valid_until_step TTL fails open to local fallback.
pub struct SeqlockControlSlot {
pub mut:
	seq              u64
	valid_until_step u64
	packed_policy    u64
}

pub fn new_seqlock_control_slot() SeqlockControlSlot {
	return SeqlockControlSlot{}
}

// publish writes a consistent snapshot using the SPSC seqlock protocol (even -> odd -> even).
pub fn (mut s SeqlockControlSlot) publish(advice ControlPlaneAdvice) {
	cur := stdatomic.load_u64(&s.seq)
	odd := if (cur & u64(1)) == 0 { cur + u64(1) } else { cur }
	stdatomic.store_u64(&s.seq, odd)
	stdatomic.store_u64(&s.valid_until_step, advice.valid_until_step)
	stdatomic.store_u64(&s.packed_policy, pack_control_advice(advice))
	stdatomic.store_u64(&s.seq, odd + u64(1))
}

// t2_read_begin performs the initial seqlock sequence load (1 atomic load).
// Returns ok=false if the slot is uninitialized (0) or mid-write (odd).
@[inline]
pub fn (s &SeqlockControlSlot) t2_read_begin() (u64, bool) {
	seq := stdatomic.load_u64(&s.seq)
	if seq == 0 || (seq & u64(1)) != 0 {
		return seq, false
	}
	return seq, true
}

// t2_read_end validates that the sequence counter did not advance during payload reads.
@[inline]
pub fn (s &SeqlockControlSlot) t2_read_end(start_seq u64) bool {
	return stdatomic.load_u64(&s.seq) == start_seq
}

// read_or_fallback performs a zero-spin bounded read (<= 4 atomic loads).
// Falls open immediately to `fallback` on uninitialized, odd/torn read, or expired TTL.
pub fn (s &SeqlockControlSlot) read_or_fallback(current_step u64, fallback ControlPlaneAdvice) SeqlockReadResult {
	start_seq, ok := s.t2_read_begin()
	if !ok {
		return SeqlockReadResult{
			advice:             fallback
			from_control_plane: false
			torn_or_odd:        start_seq != 0
			ttl_expired:        false
			loads_used:         1
		}
	}
	valid_until := stdatomic.load_u64(&s.valid_until_step)
	packed := stdatomic.load_u64(&s.packed_policy)
	if !s.t2_read_end(start_seq) {
		return SeqlockReadResult{
			advice:             fallback
			from_control_plane: false
			torn_or_odd:        true
			ttl_expired:        false
			loads_used:         4
		}
	}
	if current_step > valid_until {
		return SeqlockReadResult{
			advice:             fallback
			from_control_plane: false
			torn_or_odd:        false
			ttl_expired:        true
			loads_used:         4
		}
	}
	return SeqlockReadResult{
		advice:             unpack_control_advice(packed, valid_until)
		from_control_plane: true
		torn_or_odd:        false
		ttl_expired:        false
		loads_used:         4
	}
}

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
