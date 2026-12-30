// Scope: White-box unit tests for RateLimiter atomic all-or-nothing multi-descriptor acquisition,
//        ceil-division refill safety, 128-bit overflow-safe math, ring preservation, and fail-closed concurrency.
// Targets: new_rate_limiter, parse_rate_limit_rps_int, try_acquire_all, rate_limit_allow_client_with_state, rate_limit_reset_state, request_client_key_trusted.
// Invariants: failed descriptor leaves all buckets/ring/ring_head unchanged, duplicate descriptors share staged state, ceil refill never mints free tokens, concurrency fails closed without a release hook.
module security

fn test_rate_limiter_try_acquire_all_atomic_rollback() {
	mut rl := new_rate_limiter()
	assert parse_rate_limit_rps_int('42') == 42
	assert parse_rate_limit_rps_int('bad') == 0

	// Empty descriptors succeed with zero mutation; limit <= 0 skips bucket creation.
	assert rl.try_acquire_all([]RateLimitDescriptor{})
	assert rl.try_acquire_all([
		RateLimitDescriptor{
			kind:  .rpm
			key:   'unlimited'
			limit: 0
		},
	])
	assert rl.buckets.len == 0 && rl.ring.len == 0

	// Seed descriptor 1 (rpm:tenant_a) with cost <= 0 defaulting to 1.
	d_rpm := RateLimitDescriptor{
		kind:             .rpm
		key:              'tenant_a'
		limit:            5
		cost:             0
		refill_window_ms: 60_000
	}
	d_tpm_fail := RateLimitDescriptor{
		kind:             .tpm
		key:              'tenant_a'
		limit:            100
		cost:             150
		refill_window_ms: 60_000
	}
	assert rl.try_acquire_all([d_rpm])
	before_b := rl.buckets['rpm:tenant_a']
	assert before_b.tokens_milli == 4000
	ring_before := rl.ring.clone()
	head_before := rl.ring_head

	// Descriptor 2 fails: descriptor 1, ring, and ring_head stay completely unchanged.
	assert !rl.try_acquire_all([d_rpm, d_tpm_fail])
	after_b := rl.buckets['rpm:tenant_a']
	assert after_b.tokens_milli == before_b.tokens_milli
	assert after_b.last_refill == before_b.last_refill
	assert rl.ring == ring_before && rl.ring_head == head_before
	assert 'tpm:tenant_a' !in rl.buckets

	// Concurrency descriptor fails closed (no release hook wired yet) without mutating siblings.
	d_model := RateLimitDescriptor{
		kind:             .per_model
		key:              'tenant_a:m1'
		limit:            3
		cost:             1
		refill_window_ms: 60_000
	}
	d_conc := RateLimitDescriptor{
		kind:  .concurrency
		key:   'tenant_a'
		limit: 2
		cost:  1
	}
	assert !rl.try_acquire_all([d_rpm, d_model, d_conc])
	assert !rl.try_acquire_all([d_conc, d_conc])
	assert rl.buckets['rpm:tenant_a'].tokens_milli == before_b.tokens_milli
	assert 'per_model:tenant_a:m1' !in rl.buckets
	assert rl.inflight.len == 0
	assert rl.ring == ring_before && rl.ring_head == head_before

	// Valid multi-descriptor acquire commits rpm, tpm, and per_model atomically without collisions.
	d_tpm_ok := RateLimitDescriptor{
		kind:             .tpm
		key:              'tenant_a'
		limit:            100
		cost:             40
		refill_window_ms: 60_000
	}
	assert rl.try_acquire_all([d_rpm, d_tpm_ok, d_model])
	assert rl.buckets['rpm:tenant_a'].tokens_milli == 3000
	assert rl.buckets['tpm:tenant_a'].tokens_milli == 60_000
	assert rl.buckets['per_model:tenant_a:m1'].tokens_milli == 2000

	// Duplicate descriptors exceeding capacity fail atomically with zero mutation.
	d_dup_1 := RateLimitDescriptor{
		kind:             .rpm
		key:              'dup_client'
		limit:            2
		cost:             2
		refill_window_ms: 60_000
	}
	d_dup_2 := RateLimitDescriptor{
		kind:             .rpm
		key:              'dup_client'
		limit:            2
		cost:             1
		refill_window_ms: 60_000
	}
	assert !rl.try_acquire_all([d_dup_1, d_dup_2])
	assert 'rpm:dup_client' !in rl.buckets

	// Ring preservation at full capacity when descriptor 2 fails.
	for i in 0 .. rate_limit_max_buckets {
		assert rl.try_acquire_all([
			RateLimitDescriptor{
				kind:             .rpm
				key:              'fill_${i}'
				limit:            10
				cost:             1
				refill_window_ms: 60_000
			},
		])
	}
	full_ring := rl.ring.clone()
	full_head := rl.ring_head
	assert !rl.try_acquire_all([
		RateLimitDescriptor{
			kind:             .rpm
			key:              'new_evictor'
			limit:            10
			cost:             1
			refill_window_ms: 60_000
		},
		d_tpm_fail,
	])
	assert 'rpm:new_evictor' !in rl.buckets
	assert rl.ring == full_ring && rl.ring_head == full_head

	// rate_limit_allow_client_with_state delegates to try_acquire_all and enforces burst.
	assert rate_limit_allow_client_with_state(mut rl, 'burst_client', 2)
	assert rate_limit_allow_client_with_state(mut rl, 'burst_client', 2)
	assert !rate_limit_allow_client_with_state(mut rl, 'burst_client', 2)

	rate_limit_reset_state(mut rl)
	assert rl.buckets.len == 0 && rl.inflight.len == 0 && rl.ring.len == 0 && rl.ring_head == 0
}

fn test_rate_limiter_refill_ceil_no_free_tokens_and_128bit_overflow_safety() {
	// Sub-token ceil division: burst=2000 (2 tok), window=3000ms, elapsed=2ms -> added=1, consumed_ms=ceil(3000/2000)=2.
	b0 := ClientTokenBucket{
		tokens_milli: 0
		last_refill:  1_000_000_000
	}
	b1 := refill_bucket_milli(b0, 2000, 3000, 1_002_000_000)
	assert b1.tokens_milli == 1
	assert b1.last_refill == 1_002_000_000, 'ceil consumed_ms must prevent free-token minting, got ${b1.last_refill}'

	// High-limit .tpm (10B tokens / 60s) over 500ms without 64-bit multiplication overflow.
	high_burst := i64(10_000_000_000) * 1000
	bh := refill_bucket_milli(ClientTokenBucket{
		tokens_milli: 0
		last_refill:  0
	}, high_burst, 60_000, 500_000_000)
	want_high := mul_div_u64_floor(500, u64(high_burst), 60_000)
	assert u64(bh.tokens_milli) == want_high && bh.tokens_milli > 0

	// Near max_i64/1000 overflow safety on refill and descriptor check.
	max_lim := max_i64 / 1000
	max_burst := max_lim * 1000
	bm := refill_bucket_milli(ClientTokenBucket{
		tokens_milli: max_burst - 5
		last_refill:  0
	}, max_burst, 60_000, 1_000_000_000)
	assert bm.tokens_milli == max_burst

	mut rl := new_rate_limiter()
	assert !rl.try_acquire_all([
		RateLimitDescriptor{
			kind:  .tpm
			key:   'overflow_lim'
			limit: max_lim + 1
			cost:  1
		},
	])
	assert rl.try_acquire_all([
		RateLimitDescriptor{
			kind:  .tpm
			key:   'max_ok'
			limit: max_lim
			cost:  1
		},
	])
	assert mul_div_u64_ceil(1, 3000, 2000) == 2
	assert mul_div_u64_ceil(2, 3000, 2000) == 3
}
