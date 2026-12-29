// Proof test for DFlashPrimeQueue reclaiming completed (.primed) entries so
// max_entries cannot permanently lock out park_prefill.
module control

fn test_dflash_prime_queue_reclaims_primed_entries() {
	mut q := new_dflash_prime_queue(2, 4096)
	assert q.park_prefill(1, 16, 2, 512, u64(0x111), 1, 1)
	assert q.park_prefill(2, 16, 2, 512, u64(0x222), 2, 1)
	assert q.claim_prime(1, u64(0x111)) != none
	assert q.complete_prime(1)
	assert q.claim_prime(2, u64(0x222)) != none
	assert q.complete_prime(2)
	assert q.entries.len == 2

	// Both slots are .primed; parking a new slot MUST succeed by reclaiming one.
	assert q.park_prefill(3, 16, 2, 512, u64(0x333), 3, 1)
	assert q.entries.len == 2
	assert q.evictions >= 1
}
