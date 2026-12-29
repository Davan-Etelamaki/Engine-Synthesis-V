// Scope: Pure L0 atomic SealWindowSlot and SealWindowGuard synchronization contracts.
// Targets: new_seal_window_slot, generation, try_claim_seal, try_bump_generation, release.
// Invariants: bounded retry fail-open at seal_window_max_retries, generation frozen while sealed, preserved on release.
module contracts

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
