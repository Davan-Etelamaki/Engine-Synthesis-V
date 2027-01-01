// Scope: O(1) allocation-free coherence watchdog, SPSC seqlock control plane, and bounded-backoff seal guard.
// Targets: CoherenceWatchdog collapse/loop/accept/cooldown/rewind, SeqlockControlSlot, SealWindowGuard, RecoveryManager wiring.
// Invariants: zero-spin fail-open seqlock <=5 loads, max_rollbacks=2 cap, run_len recompute on rewind, no mid-seal gen bump.
module recovery

import sync.stdatomic

fn test_watchdog_single_token_collapse_and_cooldown() {
	mut w := new_coherence_watchdog()
	mut ngram_hits := 0
	mut single_hits := 0
	for step in 1 .. 17 {
		d := w.observe_step(42, false, false)
		if step == 3 {
			// Period-1 n-gram loop (min_repeats=3) fires and enters cooldown.
			assert d.triggered
			assert d.reason == .ngram_period_loop
			assert d.detected_period == 1
			ngram_hits++
		} else if step < 16 {
			assert !d.triggered
		} else {
			assert d.triggered
			assert d.reason == .single_token_collapse
			assert d.run_len == 16
			assert d.rollback_allowed
			assert !d.should_quarantine
			single_hits++
		}
	}
	assert ngram_hits == 1
	assert single_hits == 1
	// Immediate next step is suppressed by single_token_collapse cooldown.
	d_cool := w.observe_step(42, false, false)
	assert !d_cool.triggered
}

fn test_watchdog_ngram_period_loops_1_to_8() {
	for period in 2 .. 9 {
		mut w := new_coherence_watchdog()
		mut fired := false
		for rep in 0 .. 3 {
			for j in 0 .. period {
				tok := u32(1000 + period * 32 + j)
				d := w.observe_step(tok, false, false)
				if rep == 2 && j == period - 1 {
					assert d.triggered
					assert d.reason == .ngram_period_loop
					assert d.detected_period == period
					assert d.rollback_allowed
					fired = true
				} else {
					assert !d.triggered
				}
			}
		}
		assert fired
	}
}

fn test_watchdog_spec_accept_collapse_bitset() {
	mut w := new_coherence_watchdog()
	// Default window = 32, threshold = 0.15 -> 4/32 = 0.125 < 0.15 triggers; 5/32 = 0.15625 does not.
	for i in 0 .. 31 {
		accepted := i < 4
		d := w.observe_step(u32(500 + i), true, accepted)
		assert !d.triggered
	}
	d32 := w.observe_step(u32(600), true, false)
	assert d32.triggered
	assert d32.reason == .spec_accept_collapse
	assert d32.accept_ratio < 0.15
	assert w.draft_credits == 4

	// Cooldown suppresses immediate re-trigger on next rejected step.
	d33 := w.observe_step(u32(601), true, false)
	assert !d33.triggered
}

fn test_watchdog_rewind_credits_run_len_and_max_rollbacks() {
	mut w := new_coherence_watchdog()
	// Push 5x token 7, then 3x token 9 with spec_accepted=true.
	for _ in 0 .. 5 {
		_ = w.observe_step(7, true, true)
	}
	for _ in 0 .. 3 {
		_ = w.observe_step(9, true, true)
	}
	assert w.count == 8
	assert w.run_len == 3
	assert w.last_token == 9
	assert w.draft_credits == 8

	// Rewind 3 tokens -> back to 5x token 7, credits reduced by 3.
	rew1 := w.rewind(3)
	assert rew1 == 3
	assert w.count == 5
	assert w.last_token == 7
	assert w.run_len == 5
	assert w.draft_credits == 5
	assert w.rollbacks_used == 1
	assert w.can_rollback()

	// Rewind 2 more tokens -> 3x token 7, rollbacks_used reaches max_rollbacks=2.
	rew2 := w.rewind(2)
	assert rew2 == 2
	assert w.count == 3
	assert w.last_token == 7
	assert w.run_len == 3
	assert w.draft_credits == 3
	assert w.rollbacks_used == 2
	assert !w.can_rollback()

	// Third rewind is blocked by max_rollbacks=2 cap.
	rew3 := w.rewind(1)
	assert rew3 == 0
	assert w.count == 3
	assert w.rollbacks_used == 2

	// Reset restores rollback budget.
	w.reset()
	assert w.can_rollback()
	assert w.count == 0
	assert w.run_len == 0
	assert w.draft_credits == 0
}

fn test_seqlock_control_slot_happy_odd_torn_and_ttl() {
	mut slot := new_seqlock_control_slot()
	fb := default_local_control_advice()

	// Uninitialized slot fails open with 1 load.
	r0 := slot.read_or_fallback(10, fb)
	assert !r0.from_control_plane
	assert !r0.torn_or_odd
	assert !r0.ttl_expired
	assert r0.loads_used == 1
	assert r0.advice.max_draft_width == fb.max_draft_width

	// Publish valid advice with TTL=100.
	pub_adv := ControlPlaneAdvice{
		max_draft_width:  12
		spec_enabled:     false
		temp_scale_milli: 850
		valid_until_step: 100
	}
	slot.publish(pub_adv)

	// Happy path within TTL (<= 5 loads).
	r1 := slot.read_or_fallback(50, fb)
	assert r1.from_control_plane
	assert !r1.torn_or_odd
	assert !r1.ttl_expired
	assert r1.loads_used <= 5
	assert r1.advice.max_draft_width == 12
	assert !r1.advice.spec_enabled
	assert r1.advice.temp_scale_milli == 850
	assert r1.advice.valid_until_step == 100

	// Expired TTL fails open cleanly.
	r_exp := slot.read_or_fallback(101, fb)
	assert !r_exp.from_control_plane
	assert r_exp.ttl_expired
	assert r_exp.loads_used <= 5
	assert r_exp.advice.max_draft_width == fb.max_draft_width

	// Simulated mid-write odd sequence fails open immediately with 1 load.
	stdatomic.store_u64(&slot.seq, 3)
	r_odd := slot.read_or_fallback(50, fb)
	assert !r_odd.from_control_plane
	assert r_odd.torn_or_odd
	assert r_odd.loads_used == 1

	// Simulated torn read between t2_read_begin and t2_read_end.
	slot.publish(pub_adv)
	s0, ok := slot.t2_read_begin()
	assert ok
	slot.publish(ControlPlaneAdvice{
		max_draft_width:  4
		spec_enabled:     true
		temp_scale_milli: 1200
		valid_until_step: 200
	})
	assert !slot.t2_read_end(s0)
}

fn test_seal_window_guard_blocks_gen_bump_and_fails_open() {
	mut slot := new_seal_window_slot()
	assert slot.generation() == 0

	// Generation bump succeeds when unsealed.
	assert slot.try_bump_generation()
	assert slot.generation() == 1

	// Claim seal window: concurrent bump must be blocked.
	mut g1 := slot.try_claim_seal(seal_window_max_retries)
	assert g1.claimed
	assert g1.claimed_gen == 1
	assert g1.attempts == 1
	assert !slot.try_bump_generation()
	assert slot.generation() == 1

	// Second claim while sealed fails open cleanly after bounded 32 attempts (no deadlock).
	g2 := slot.try_claim_seal(seal_window_max_retries)
	assert !g2.claimed
	assert g2.attempts == seal_window_max_retries

	// Release seal: generation preserved, subsequent bump succeeds.
	g1.release()
	assert !g1.claimed
	assert slot.generation() == 1
	assert slot.try_bump_generation()
	assert slot.generation() == 2
}

fn test_recovery_manager_wiring_with_control_and_seal() {
	mut rm := new_recovery_manager('')
	_ = rm.handle_graph_capture_failure('capture timeout')
	ctrl_off := rm.control_slot.read_or_fallback(rm.watchdog.total_steps, default_local_control_advice())
	assert ctrl_off.from_control_plane
	assert !ctrl_off.advice.spec_enabled
	assert rm.stats().eager_fallback

	rm.clear_eager_fallback()
	ctrl_on := rm.control_slot.read_or_fallback(rm.watchdog.total_steps, default_local_control_advice())
	assert ctrl_on.from_control_plane
	assert ctrl_on.advice.spec_enabled
	assert !rm.stats().eager_fallback

	// Fault containment + clear bumps seal generation without feeding bogus job_id tokens into watchdog.
	steps_before_fault := rm.watchdog.total_steps
	_ = rm.contain_job_fault(7, 'decode_step', 'loop')
	assert rm.watchdog.total_steps == steps_before_fault
	gen_before := rm.seal_slot.generation()
	rm.clear_job_fault(7)
	assert rm.seal_slot.generation() == gen_before + 1

	// Real decoded tokens feed CoherenceWatchdog via observe_decoded_token_for_job.
	_ = rm.observe_decoded_token_for_job(7, 101, true, true)
	_ = rm.observe_decoded_token_for_job(7, 101, true, true)
	d3 := rm.observe_decoded_token_for_job(7, 101, true, true)
	assert d3.triggered
	assert d3.reason == .ngram_period_loop
	assert rm.watchdog_rollbacks >= 1
	assert rm.stats().watchdog_rollbacks == rm.watchdog_rollbacks
	assert rm.watchdog.total_steps == steps_before_fault + 3

	// A-4: Advancing step clock past valid_until_step expires control_slot advice cleanly.
	_ = rm.handle_graph_capture_failure('ttl expiry test')
	ctrl_active := rm.control_slot.read_or_fallback(rm.watchdog.total_steps, default_local_control_advice())
	assert ctrl_active.from_control_plane
	for i in 0 .. 70 {
		_ = rm.observe_decoded_token_for_job(99, u32(10 + i), false, true)
	}
	ctrl_expired := rm.control_slot.read_or_fallback(rm.watchdog.total_steps, default_local_control_advice())
	assert !ctrl_expired.from_control_plane, 'control_slot TTL must expire once global total_steps advances'

	// Clear/reuse cycles must keep job_watchdog_order bounded and clean.
	for i in 0 .. 20 {
		_ = rm.observe_decoded_token_for_job(500, u32(i + 1), false, true)
		rm.clear_job_watchdog(500)
	}
	assert 500 !in rm.job_watchdogs
	assert rm.job_watchdog_order.len == rm.job_watchdogs.len
}
