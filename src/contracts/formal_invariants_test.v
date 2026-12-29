// Scope: Executable property-based formal invariant proofs for rollback, rejection sampling, EMA bandit, and seqlock.
// Targets: VerifyCacheCommitted/dedup_idempotent, single_use/trim_balance, mass conservation, EMA invariance, seqlock no_tear.
// Invariants: exact probability mass conservation, zero torn reads, bounded <=5-load fallback, and exact rollback accounting.
module contracts

import draft.control
import draft.methods
import draft.replay
import math
import recovery

struct LcgRng {
mut:
	state u64
}

fn (mut r LcgRng) next_u64() u64 {
	r.state = r.state * u64(6364136223846793005) + u64(1442695040888963407)
	return r.state
}

fn (mut r LcgRng) next_int(bound int) int {
	if bound <= 1 {
		return 0
	}
	return int((r.next_u64() >> 16) % u64(bound))
}

fn (mut r LcgRng) next_f64() f64 {
	return f64(r.next_u64() >> 11) / f64(u64(1) << 53)
}

// (i) Property-based proof: VerifyCacheCommitted & dedup_idempotent.
// For any sequence of speculative pushes, commits, duplicate commits, and rollbacks:
// - Every committed slot p <= committed_pos preserves its exact (token_id, conv_window).
// - Every speculative tail slot p > accepted_pos is invalidated after rollback_to(accepted_pos).
// - Re-committing an already-committed watermark is strictly idempotent.
fn test_formal_rollback_verify_cache_committed_and_dedup_idempotent() {
	mut rng := LcgRng{
		state: u64(0x123456789abcdef1)
	}
	for trial in 0 .. 120 {
		mut ring := replay.new_gdn_replay_ring(64)
		mut oracle_tokens := []u32{}
		mut oracle_windows := [][4]f32{}
		mut cur_win := [4]f32{}
		steps := 8 + rng.next_int(24)
		for pos in 0 .. steps {
			tok := u32(10 + rng.next_int(500))
			sample := f32(trial) * 0.01 + f32(pos) * 0.25 + f32(rng.next_f64())
			assert ring.push_spec_step(pos, tok, sample)
			cur_win = [cur_win[1], cur_win[2], cur_win[3], sample]!
			oracle_tokens << tok
			oracle_windows << cur_win
		}

		// Commit a prefix [0 .. commit_pos].
		commit_pos := rng.next_int(steps)
		assert ring.commit_up_to(commit_pos)
		snap_committed := ring.committed_pos
		snap_head := ring.head_pos
		snap_conv := ring.conv_state

		// dedup_idempotent: duplicate commit of same watermark leaves state bit-identical.
		assert ring.commit_up_to(commit_pos)
		assert ring.committed_pos == snap_committed
		assert ring.head_pos == snap_head
		assert ring.conv_state == snap_conv

		// Rollback to accepted_pos in [commit_pos .. steps - 1].
		accepted_pos := commit_pos + rng.next_int(steps - commit_pos)
		assert ring.rollback_to(accepted_pos)
		assert ring.head_pos == accepted_pos
		assert ring.committed_pos == commit_pos
		assert ring.conv_state == oracle_windows[accepted_pos]

		// VerifyCacheCommitted: all committed slots <= commit_pos remain valid and exact.
		for p := 0; p <= commit_pos; p++ {
			idx := p & (ring.capacity - 1)
			slot := ring.slots[idx]
			assert slot.valid
			assert slot.seq_pos == p
			assert slot.token_id == oracle_tokens[p]
			assert slot.conv_window == oracle_windows[p]
		}
		// Speculative tail strictly beyond accepted_pos is invalidated.
		for p := accepted_pos + 1; p < steps; p++ {
			idx := p & (ring.capacity - 1)
			assert !ring.slots[idx].valid
		}
	}
}

// (ii) Property-based proof: recurrent-state rollback ring single_use budget reset & trim_balance.
fn test_formal_recurrent_ring_single_use_budget_reset_and_trim_balance() {
	mut rng := LcgRng{
		state: u64(0xfeedfacecafebeef)
	}
	for _ in 0 .. 100 {
		mut ring := replay.new_gdn_replay_ring(64)
		mut wd := recovery.new_coherence_watchdog()
		mut history := []u32{}

		n_push := 6 + rng.next_int(24)
		for pos in 0 .. n_push {
			tok := u32(1 + rng.next_int(5))
			assert ring.push_spec_step(pos, tok, f32(tok))
			_ = wd.observe_step(tok, true, true)
			history << tok
		}
		assert wd.count == n_push
		assert wd.draft_credits == n_push

		// Perform two rollbacks (exhausting max_rollbacks=2), verifying trim_balance each time.
		mut remaining := n_push
		for rb in 0 .. 2 {
			trim := 1 + rng.next_int(remaining / 2 + 1)
			target_pos := remaining - trim - 1
			if target_pos < 0 {
				break
			}
			assert ring.rollback_to(target_pos)
			// single_use on discarded speculative slot: rolling back to discarded pos > target_pos must fail.
			assert !ring.rollback_to(remaining - 1)

			rewound := wd.rewind(trim)
			assert rewound == trim
			remaining -= trim
			history = history[..remaining].clone()

			// trim_balance: count, credits, and exact recomputed run_len match oracle history.
			assert wd.count == remaining
			assert wd.draft_credits == remaining
			assert wd.rollbacks_used == rb + 1
			if remaining == 0 {
				assert wd.run_len == 0
			} else {
				tail_tok := history[remaining - 1]
				mut expected_rl := 1
				for k := remaining - 2; k >= 0; k-- {
					if history[k] == tail_tok {
						expected_rl++
					} else {
						break
					}
				}
				assert wd.last_token == tail_tok
				assert wd.run_len == expected_rl
			}
		}

		// Once budget is exhausted, further rewind returns 0 until explicit reset().
		if wd.rollbacks_used == wd.max_rollbacks {
			assert !wd.can_rollback()
			assert wd.rewind(1) == 0
			wd.reset()
			assert wd.can_rollback()
			assert wd.rollbacks_used == 0
			assert wd.count == 0
		}
	}
}

// (iii) Property-based proof: exact rejection-sampling mass conservation
// mass(p) = mass(accepted) + mass(residual) and exact marginal recovery
// min(p[i], q[i]) + mass(residual) * resid[i] == p[i] under metacontroller width cap.
fn test_formal_rejection_sampling_mass_conservation_under_width_cap() {
	mut rng := LcgRng{
		state: u64(0x9e3779b97f4a7c15)
	}
	for trial in 0 .. 150 {
		vocab := 4 + rng.next_int(48)
		mut target_p := []f64{len: vocab}
		mut p_sum := 0.0
		for i in 0 .. vocab {
			w := 0.01 + rng.next_f64()
			target_p[i] = w
			p_sum += w
		}
		for i in 0 .. vocab {
			target_p[i] /= p_sum
		}

		// Build sparse draft support of size k in 1..vocab.
		support_k := 1 + rng.next_int(vocab)
		mut support_ids := []int{cap: support_k}
		mut support_probs := []f64{cap: support_k}
		mut q_full := []f64{len: vocab}
		mut q_sum := 0.0
		for m in 0 .. support_k {
			idx := (m * 7 + trial) % vocab
			// Avoid duplicate support indices.
			if q_full[idx] > 0.0 {
				continue
			}
			w := 0.01 + rng.next_f64()
			support_ids << idx
			support_probs << w
			q_full[idx] = w
			q_sum += w
		}
		for m in 0 .. support_probs.len {
			support_probs[m] /= q_sum
			q_full[support_ids[m]] = support_probs[m]
		}

		// Metacontroller width cap contract check.
		base_r := 16 + rng.next_int(512)
		hybrid_h := 1 + rng.next_int(if base_r < 16 { base_r } else { 16 })
		n_replay := rng.next_int(8)
		total_rows := 1 + rng.next_int(16)
		eff_cap := effective_replay_cap_bound(base_r, hybrid_h, n_replay, total_rows, true)
		snapped := snap_replay_width_to_bucket(1 + rng.next_int(base_r), eff_cap)
		assert snapped >= 1 && snapped <= eff_cap && snapped <= base_r

		// Compute analytical accepted mass = sum_i min(p_i, q_i) and residual mass z.
		resid, z_resid, used_fallback := methods.sparse_rejection_residual_dist(target_p,
			support_ids, support_probs, support_ids[0], true)
		mut mass_p := 0.0
		mut mass_acc := 0.0
		for i in 0 .. vocab {
			mass_p += target_p[i]
			mass_acc += if target_p[i] < q_full[i] { target_p[i] } else { q_full[i] }
		}

		// Mass conservation: mass(p) == mass(accepted) + mass(residual).
		assert math.abs(mass_p - 1.0) < 1e-12
		assert math.abs(mass_p - (mass_acc + z_resid)) < 1e-11

		// Exact marginal distribution identity for every token i.
		if !used_fallback {
			for i in 0 .. vocab {
				acc_i := if target_p[i] < q_full[i] { target_p[i] } else { q_full[i] }
				reconstructed_i := acc_i + z_resid * resid[i]
				assert math.abs(reconstructed_i - target_p[i]) < 1e-11
			}
		}

		// Verify division-free accept step boundary at u = 0 and u = 1.
		for m in 0 .. support_ids.len {
			tok := support_ids[m]
			assert methods.sparse_rejection_accept_step(target_p[tok], support_probs[m], 0.0)
			if target_p[tok] <= support_probs[m] {
				assert !methods.sparse_rejection_accept_step(target_p[tok], support_probs[m],
					1.0)
			}
		}
	}
}

// (iv) Property-based proof: EMA bandit scale-invariance & regime-shift mean preservation.
fn test_formal_ema_bandit_scale_invariance_and_regime_shift() {
	mut rng := LcgRng{
		state: u64(0x3141592653589793)
	}
	scales := [0.01, 0.25, 3.75, 100.0, 10000.0]

	// Scale-invariance across positive sample sequences.
	for _ in 0 .. 40 {
		mut samples := []f64{cap: 32}
		for _ in 0 .. 32 {
			samples << (0.5 + 50.0 * rng.next_f64())
		}
		mut base_ema := control.AsymmetricCostEma{}
		for x in samples {
			_ = base_ema.update(x)
		}
		for s in scales {
			mut scaled_ema := control.AsymmetricCostEma{}
			for x in samples {
				_ = scaled_ema.update(s * x)
			}
			expected := s * base_ema.value
			rel_err := math.abs(scaled_ema.value - expected) / expected
			assert rel_err < 1e-11
		}
	}

	// Regime-shift mean preservation & asymmetric convergence speed.
	mu1 := 10.0
	mu2_up := 20.0
	mu2_dn := 10.0

	mut ema_up := control.AsymmetricCostEma{}
	for _ in 0 .. 20 {
		_ = ema_up.update(mu1)
	}
	assert math.abs(ema_up.value - mu1) < 1e-12

	mut prev := ema_up.value
	mut steps_up_90 := 0
	for step in 1 .. 80 {
		v := ema_up.update(mu2_up)
		assert v >= prev && v <= mu2_up
		if steps_up_90 == 0 && v >= mu1 + 0.9 * (mu2_up - mu1) {
			steps_up_90 = step
		}
		prev = v
	}
	assert math.abs(ema_up.value - mu2_up) < 1e-6

	// Downward shift of equal magnitude must preserve bounds and converge strictly faster.
	prev = ema_up.value
	mut steps_dn_90 := 0
	for step in 1 .. 80 {
		v := ema_up.update(mu2_dn)
		assert v <= prev && v >= mu2_dn
		if steps_dn_90 == 0 && v <= mu2_up - 0.9 * (mu2_up - mu2_dn) {
			steps_dn_90 = step
		}
		prev = v
	}
	assert math.abs(ema_up.value - mu2_dn) < 1e-6
	assert steps_dn_90 > 0 && steps_up_90 > 0
	assert steps_dn_90 < steps_up_90
}

// (v) Property-based proof: seqlock no_tear under concurrent SPSC stress + fallback_bound (<= 5 loads).
fn test_formal_seqlock_no_tear_and_fallback_bound() {
	mut slot := recovery.new_seqlock_control_slot()
	mut slot_ptr := &slot
	fb := recovery.default_local_control_advice()
	total_writes := 4000

	writer := spawn fn (mut s recovery.SeqlockControlSlot, n int) {
		for k in 1 .. n + 1 {
			w := (k % 64) + 1
			s.publish(recovery.ControlPlaneAdvice{
				max_draft_width:  w
				spec_enabled:     (w % 2) == 0
				temp_scale_milli: 500 + w
				valid_until_step: u64(100000 + w)
			})
		}
	}(mut slot_ptr, total_writes)

	mut consistent_reads := 0
	mut fallback_reads := 0
	for _ in 0 .. 8000 {
		res := slot.read_or_fallback(50000, fb)
		// fallback_bound: every read uses <= 5 atomic loads and never spins.
		assert res.loads_used >= 1 && res.loads_used <= 5
		if res.from_control_plane {
			// no_tear: all four fields must satisfy the writer's exact correlation invariant.
			w := res.advice.max_draft_width
			assert w >= 1 && w <= 64
			assert res.advice.spec_enabled == ((w % 2) == 0)
			assert res.advice.temp_scale_milli == 500 + w
			assert res.advice.valid_until_step == u64(100000 + w)
			consistent_reads++
		} else {
			assert res.advice.max_draft_width == fb.max_draft_width
			assert res.advice.spec_enabled == fb.spec_enabled
			assert res.advice.temp_scale_milli == fb.temp_scale_milli
			fallback_reads++
		}
	}
	writer.wait()

	// Final quiescent read after writer finishes must succeed cleanly with <= 5 loads.
	final_res := slot.read_or_fallback(50000, fb)
	assert final_res.from_control_plane
	assert final_res.loads_used <= 5
	assert consistent_reads + fallback_reads == 8000

	// Expired TTL must fail open with <= 5 loads.
	exp_res := slot.read_or_fallback(u64(200000), fb)
	assert !exp_res.from_control_plane
	assert exp_res.ttl_expired
	assert exp_res.loads_used <= 5
}
