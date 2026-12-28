// Scope: GPU budget ledger leases, scratch pools, zero-copy views, DST oracle, and SPLADE pooling.
// Targets: OFD orphan reclaim, 32-bucket scratch, JSON degeneration caps, prefix arena rollback, and Aho-Corasick.
// Invariants: clean detection of all six broadcast violations and leftmost-longest generational cache safety.
module main

import cognition
import math
import os
import scheduler

fn test_gpu_budget_ledger_ofd_leases_and_orphan_reclaim() {
	assert scheduler.sanitize_pci_bus_id(' 0000:01:00.0 ') == '0000_01_00_0'
	assert scheduler.sanitize_pci_bus_id('') == 'unknown_pci'

	tmp_dir := os.join_path(os.temp_dir(), 'gpu_budget_ledger_proof_${os.getpid()}')
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	lock_path := scheduler.gpu_budget_lock_path(tmp_dir, '0000:01:00.0')
	assert lock_path.ends_with('/gpu-physical-budget-0000_01_00_0.lock')

	budget := u64(1024 * 1024 * 1024) // 1 GiB
	mut ledger_a := scheduler.new_gpu_budget_ledger(tmp_dir, '0000:01:00.0', budget, 8) or {
		panic(err)
	}
	mut ledger_b := scheduler.new_gpu_budget_ledger(tmp_dir, '0000:01:00.0', budget, 8) or {
		panic(err)
	}
	defer {
		ledger_a.close()
		ledger_b.close()
	}

	// Calibration OFD lock contention across independent open file descriptions.
	assert (ledger_a.try_acquire_calibration_lease() or { panic(err) }) == true
	// Sabotage arm: second OFD must NOT acquire calibration lease while first holds it.
	assert (ledger_b.try_acquire_calibration_lease() or { panic(err) }) == false
	ledger_a.release_calibration_lease() or { panic(err) }
	assert (ledger_b.try_acquire_calibration_lease() or { panic(err) }) == true
	ledger_b.release_calibration_lease() or { panic(err) }

	// Pool leases: acquire pool 0 (will simulate crash) and pool 1 (stays alive).
	lease_0 := ledger_a.try_acquire_pool_lease(0) or { panic(err) }
	lease_1 := ledger_a.try_acquire_pool_lease(1) or { panic(err) }
	defer {
		scheduler.release_pool_lease_fd(lease_1)
	}
	assert ledger_a.is_pool_lease_alive(0)
	assert ledger_a.is_pool_lease_alive(1)

	// Sabotage arm: duplicate acquisition of an already-held pool lease must fail.
	if _ := ledger_b.try_acquire_pool_lease(0) {
		assert false, 'expected pool 0 lease contention failure'
	}

	// Pending vs charged accounting with inode-keyed GrantKey.
	gk0 := scheduler.GrantKey{
		dev: 42
		ino: 1001
	}
	assert gk0.str() == '42:1001'
	gk1 := scheduler.GrantKey{
		dev: 42
		ino: 1002
	}
	gk_abort := scheduler.GrantKey{
		dev: 42
		ino: 1003
	}

	ledger_a.begin_pending_grant(0, gk0, u64(256 * 1024 * 1024)) or { panic(err) }
	assert ledger_a.used_bytes() == u64(256 * 1024 * 1024)
	assert ledger_a.available_bytes() == budget - u64(256 * 1024 * 1024)
	ledger_a.commit_pending_grant(0, gk0) or { panic(err) }
	assert ledger_a.pools[0].charged_bytes == u64(256 * 1024 * 1024)
	assert ledger_a.pools[0].pending_bytes == 0

	// Abort pending grant must release pending bytes without touching charged bytes.
	ledger_a.begin_pending_grant(1, gk_abort, u64(128 * 1024 * 1024)) or { panic(err) }
	ledger_a.abort_pending_grant(1, gk_abort) or { panic(err) }
	assert ledger_a.pools[1].pending_bytes == 0
	assert ledger_a.pools[1].charged_bytes == 0

	// Charge pool 1 and partially release.
	ledger_a.begin_pending_grant(1, gk1, u64(200 * 1024 * 1024)) or { panic(err) }
	ledger_a.commit_pending_grant(1, gk1) or { panic(err) }
	ledger_a.release_charged(1, u64(50 * 1024 * 1024)) or { panic(err) }
	assert ledger_a.pools[1].charged_bytes == u64(150 * 1024 * 1024)

	// Sabotage arm: over-budget grant must be rejected.
	if _ := ledger_a.begin_pending_grant(1, scheduler.GrantKey{ dev: 42, ino: 9999 }, budget) {
		assert false, 'expected over-budget grant rejection'
	}

	// Simulate process death of pool 0 by closing its lease fd (kernel releases OFD lock).
	scheduler.release_pool_lease_fd(lease_0)
	assert !ledger_a.is_pool_lease_alive(0)
	assert ledger_a.is_pool_lease_alive(1)

	reclaimed := ledger_a.recalibrate_reclaim_orphans() or { panic(err) }
	assert reclaimed == u64(256 * 1024 * 1024)
	assert !ledger_a.pools[0].active
	assert ledger_a.pools[0].charged_bytes == 0
	assert ledger_a.pools[1].active
	assert ledger_a.pools[1].charged_bytes == u64(150 * 1024 * 1024)
	assert ledger_a.available_bytes() == budget - u64(150 * 1024 * 1024)
}

fn test_sparse_block_gate_and_32_bucket_scratch_pool() {
	// Short context: (prefix + suffix) / C <= token_budget / C -> bypass ranking, keep K cache update.
	d_bypass := scheduler.evaluate_sparse_block_gate(512, 128, 16, 1024, 32) or { panic(err) }
	assert !d_bypass.requires_block_ranking
	assert d_bypass.total_blocks == 40
	assert d_bypass.block_budget == 64
	assert d_bypass.query_heads == 0
	assert !d_bypass.allocate_ranking_scratch
	assert d_bypass.update_k_cache

	// Exact boundary: total_blocks == block_budget -> still bypasses ranking.
	d_edge := scheduler.evaluate_sparse_block_gate(1024, 0, 16, 1024, 32) or { panic(err) }
	assert !d_edge.requires_block_ranking

	// Over budget: total_blocks > block_budget -> engages ranking and allocates scratch.
	d_active := scheduler.evaluate_sparse_block_gate(1024, 16, 16, 1024, 32) or { panic(err) }
	assert d_active.requires_block_ranking
	assert d_active.total_blocks == 65
	assert d_active.query_heads == 32
	assert d_active.allocate_ranking_scratch
	assert d_active.update_k_cache

	// Sabotage arm: invalid compression_ratio <= 0 rejected.
	if _ := scheduler.evaluate_sparse_block_gate(100, 10, 0, 1024, 8) {
		assert false, 'expected compression_ratio=0 rejection'
	}

	// 32-bucket power-of-two scratch pool math & O(1) reuse.
	assert scheduler.scratch_pool_bucket_index(1) == 0
	assert scheduler.scratch_pool_bucket_capacity(0) == 1
	assert scheduler.scratch_pool_bucket_index(2) == 1
	assert scheduler.scratch_pool_bucket_capacity(1) == 2
	assert scheduler.scratch_pool_bucket_index(3) == 2
	assert scheduler.scratch_pool_bucket_capacity(2) == 4
	assert scheduler.scratch_pool_bucket_index(4096) == 12
	assert scheduler.scratch_pool_bucket_capacity(12) == 4096
	assert scheduler.scratch_pool_bucket_index(4097) == 13
	assert scheduler.scratch_pool_bucket_capacity(13) == 8192

	mut pool := scheduler.new_power_of_two_scratch_pool()
	mut h1 := pool.acquire(1000) // bucket 10 -> 1024 bytes
	assert h1.bucket == 10
	assert h1.capacity == 1024
	assert h1.data.len == 1024
	assert pool.alloc_misses == 1
	assert pool.alloc_hits == 0

	pool.release(mut h1)
	assert pool.free_count(10) == 1
	// Sabotage arm: double release must be a safe no-op.
	pool.release(mut h1)
	assert pool.free_count(10) == 1

	mut h2 := pool.acquire(700) // same bucket 10 -> O(1) hit, zero new alloc
	assert h2.bucket == 10
	assert pool.alloc_hits == 1
	assert pool.alloc_misses == 1
	assert pool.free_count(10) == 0
	pool.release(mut h2)
	assert pool.free_count(10) == 1
}

fn test_zero_copy_slice_view_and_lock_free_counters_table() {
	mut backing := []u8{len: 64}
	// Write known little-endian u32 at offset 8 and u64 at offset 16.
	backing[8] = 0x78
	backing[9] = 0x56
	backing[10] = 0x34
	backing[11] = 0x12
	for i in 0 .. 8 {
		backing[16 + i] = u8(i + 1)
	}

	view := scheduler.new_zero_copy_slice_view(backing, 8, 24, 8) or { panic(err) }
	assert (view.read_byte(0) or { panic(err) }) == 0x78
	assert (view.read_u32_le(0) or { panic(err) }) == u32(0x12345678)
	assert (view.read_u64_le(8) or { panic(err) }) == u64(0x0807060504030201)

	// Sabotage arms: unaligned offset, non-power-of-two alignment, out-of-bounds read.
	if _ := scheduler.new_zero_copy_slice_view(backing, 3, 16, 8) {
		assert false, 'expected misaligned offset rejection'
	}
	if _ := scheduler.new_zero_copy_slice_view(backing, 0, 16, 6) {
		assert false, 'expected non-power-of-two alignment rejection'
	}
	if _ := view.read_u64_le(20) {
		assert false, 'expected out-of-bounds u64 read rejection'
	}

	// Lock-free 64-byte padded CountersTable.
	assert sizeof(scheduler.CounterSlot) == scheduler.counter_slot_bytes
	mut ct := scheduler.new_counters_table(16) or { panic(err) }
	ct.register_counter(0, 101, 1, 'tokens_emitted') or { panic(err) }
	assert ct.label_of(0) == 'tokens_emitted'
	assert ct.load_relaxed(0) == 0
	assert ct.add_relaxed(0, 5) == 5
	assert ct.add_relaxed(0, 7) == 12
	assert ct.load_relaxed(0) == 12

	// Detached mode is a zero-mutation no-op.
	ct.attached = false
	assert ct.add_relaxed(0, 100) == 0
	assert ct.load_relaxed(0) == 12
}

fn test_dst_broadcast_oracle_clean_and_six_violation_classes() {
	seed := u64(1337)
	p0 := scheduler.dst_generate_payload(0, 32, seed)
	p1 := scheduler.dst_generate_payload(1, 32, seed)
	p2 := scheduler.dst_generate_payload(2, 32, seed)
	assert p0 == scheduler.dst_generate_payload(0, 32, seed)
	assert scheduler.dst_fnv1a_64(p0) != scheduler.dst_fnv1a_64(p1)

	// Clean delivery across 2 consumers -> 0 violations.
	mut clean := scheduler.new_broadcast_message_oracle(2, 7) or { panic(err) }
	clean.record_publish(0, p0, 100)
	clean.record_publish(1, p1, 200)
	clean.record_publish(2, p2, 300)
	for cid in 0 .. 2 {
		clean.record_observe(cid, 7, 0, p0)
		clean.record_observe(cid, 7, 1, p1)
		clean.record_observe(cid, 7, 2, p2)
	}
	assert clean.verify_complete().len == 0

	// Sabotage arm 1: ordering violation (deliver 0, 2, 1).
	mut o_ord := scheduler.new_broadcast_message_oracle(1, 7) or { panic(err) }
	o_ord.record_publish(0, p0, 100)
	o_ord.record_publish(1, p1, 200)
	o_ord.record_publish(2, p2, 300)
	o_ord.record_observe(0, 7, 0, p0)
	o_ord.record_observe(0, 7, 2, p2)
	o_ord.record_observe(0, 7, 1, p1)
	v_ord := o_ord.verify_complete()
	assert v_ord.any(it.kind == .ordering)

	// Sabotage arm 2: duplicate violation (deliver 0 twice).
	mut o_dup := scheduler.new_broadcast_message_oracle(1, 7) or { panic(err) }
	o_dup.record_publish(0, p0, 100)
	o_dup.record_observe(0, 7, 0, p0)
	o_dup.record_observe(0, 7, 0, p0)
	v_dup := o_dup.verify_complete()
	assert v_dup.any(it.kind == .duplicate)

	// Sabotage arm 3: gap violation (skip 1, deliver 0 then 2).
	mut o_gap := scheduler.new_broadcast_message_oracle(1, 7) or { panic(err) }
	o_gap.record_publish(0, p0, 100)
	o_gap.record_publish(1, p1, 200)
	o_gap.record_publish(2, p2, 300)
	o_gap.record_observe(0, 7, 0, p0)
	o_gap.record_observe(0, 7, 2, p2)
	v_gap := o_gap.verify_complete()
	assert v_gap.any(it.kind == .gap)

	// Sabotage arm 4: corruption violation (flip 1 payload byte).
	mut bad_p1 := p1.clone()
	bad_p1[5] ^= 0xff
	mut o_cor := scheduler.new_broadcast_message_oracle(1, 7) or { panic(err) }
	o_cor.record_publish(1, p1, 200)
	o_cor.record_observe(0, 7, 1, bad_p1)
	v_cor := o_cor.verify_complete()
	assert v_cor.any(it.kind == .corruption)

	// Sabotage arm 5: liveness violation (drop tail message 2).
	mut o_liv := scheduler.new_broadcast_message_oracle(1, 7) or { panic(err) }
	o_liv.record_publish(0, p0, 100)
	o_liv.record_publish(1, p1, 200)
	o_liv.record_observe(0, 7, 0, p0)
	v_liv := o_liv.verify_complete()
	assert v_liv.any(it.kind == .liveness && it.sequence == 1)

	// Sabotage arm 6: isolation violation (foreign channel_id 99).
	mut o_iso := scheduler.new_broadcast_message_oracle(1, 7) or { panic(err) }
	o_iso.record_publish(0, p0, 100)
	o_iso.record_observe(0, 99, 0, p0)
	v_iso := o_iso.verify_complete()
	assert v_iso.any(it.kind == .isolation)

	// Real channel transport round-trip across 3 consumers -> 0 violations.
	rt_violations := scheduler.verify_broadcast_roundtrip(3, 42, 64, 9001) or { panic(err) }
	assert rt_violations.len == 0
}

fn mask_has_byte(m [4]u64, b u8) bool {
	return (m[int(b >> 6)] & (u64(1) << u64(b & 63))) != 0
}

fn test_json_degeneration_caps_whitespace_and_array_length() {
	assert cognition.is_json_whitespace_byte(` `)
	assert cognition.is_json_whitespace_byte(`\t`)
	assert cognition.is_json_whitespace_byte(`\n`)
	assert cognition.is_json_whitespace_byte(`\r`)
	assert !cognition.is_json_whitespace_byte(`{`)

	assert cognition.effective_array_length_cap(128, -1, 0) == 128
	assert cognition.effective_array_length_cap(128, -1, 200) == 200
	assert cognition.effective_array_length_cap(128, 16, 4) == 16

	mut guard := cognition.new_json_degeneration_guard(cognition.JsonDegenerationGuardConfig{
		max_consecutive_whitespaces: 4
		max_json_array_length:       2
	})
	all_bytes := [max_u64, max_u64, max_u64, max_u64]!

	for _ in 0 .. 4 {
		assert guard.whitespace_allowed()
		guard.advance_byte(` `)
	}
	assert !guard.whitespace_allowed()
	filtered := guard.filter_allowed_bytes(all_bytes)
	assert !mask_has_byte(filtered, ` `)
	assert !mask_has_byte(filtered, `\t`)
	assert !mask_has_byte(filtered, `\n`)
	assert !mask_has_byte(filtered, `\r`)
	assert mask_has_byte(filtered, `{`)
	assert mask_has_byte(filtered, `"`)

	// Non-whitespace byte resets consecutive counter.
	guard.advance_byte(`[`)
	assert guard.whitespace_allowed()

	// Array length cap masks out ',' once limit is reached.
	guard.enter_array(-1, 0)
	assert guard.array_comma_allowed()
	guard.record_array_item() or { panic(err) }
	guard.record_array_item() or { panic(err) }
	assert !guard.array_comma_allowed()
	arr_filtered := guard.filter_allowed_bytes(all_bytes)
	assert !mask_has_byte(arr_filtered, `,`)
	assert mask_has_byte(arr_filtered, `]`)

	// Sabotage arm: recording an item beyond cap must fail.
	if _ := guard.record_array_item() {
		assert false, 'expected array length cap error'
	}
	guard.exit_array() or { panic(err) }
	assert guard.array_comma_allowed()
}

fn test_prefix_parser_arena_speculative_rollback_and_cache_keys() {
	root_mask := [u64(0xff), 0, 0, 0]!
	mut arena := cognition.new_prefix_parser_arena(1, root_mask, 'root')

	advance := fn (fsm u64, tok int) (u64, [4]u64, string) {
		next_fsm := (fsm * 31) ^ u64(tok + 7)
		next_mask := [next_fsm, ~next_fsm, u64(tok), 0]!
		return next_fsm, next_mask, 's:${next_fsm}'
	}

	// Branch A: [10, 20, 30, 40]
	a1 := arena.step(0, 10, advance) or { panic(err) }
	a2 := arena.step(a1, 20, advance) or { panic(err) }
	a3 := arena.step(a2, 30, advance) or { panic(err) }
	a4 := arena.step(a3, 40, advance) or { panic(err) }
	assert arena.transitions_evaluated == 4
	assert arena.cache_hits == 0

	// Branch B shares prefix [10, 20, 30] then diverges to 99: prefix evaluated 0 extra times!
	b1 := arena.step(0, 10, advance) or { panic(err) }
	b2 := arena.step(b1, 20, advance) or { panic(err) }
	b3 := arena.step(b2, 30, advance) or { panic(err) }
	b4 := arena.step(b3, 99, advance) or { panic(err) }
	assert b1 == a1 && b2 == a2 && b3 == a3 && b4 != a4
	assert arena.transitions_evaluated == 5
	assert arena.cache_hits == 3

	// Rollback from depth 4 to depth 2 matches fresh state a2 identically.
	rb := arena.rollback_to_depth(a4, 2) or { panic(err) }
	assert rb == a2
	st_rb := arena.state_at(rb) or { panic(err) }
	st_a2 := arena.state_at(a2) or { panic(err) }
	assert st_rb.fsm_state == st_a2.fsm_state
	assert st_rb.allowed_mask == st_a2.allowed_mask

	// Sabotage arm: rollback beyond current depth must fail.
	if _ := arena.rollback_to_depth(a2, 5) {
		assert false, 'expected invalid target_depth error'
	}

	// Compositional cache keys: null/empty child invalidates composite key.
	assert cognition.compose_union_cache_key(['k1', 'k2']) == 'U(k1|k2)'
	assert cognition.compose_union_cache_key(['k1', '']) == ''
	assert cognition.compose_sequence_cache_key(['a', 'b', 'c']) == 'S(a,b,c)'
	assert cognition.compose_sequence_cache_key(['a', '', 'c']) == ''
}

fn test_aho_corasick_leftmost_longest_and_generational_cache() {
	patterns := [
		cognition.AddedTokenPattern{
			text:     '<|'
			token_id: 10
		},
		cognition.AddedTokenPattern{
			text:     '<|im_start|>'
			token_id: 11
		},
		cognition.AddedTokenPattern{
			text:     '<|im_start|>system'
			token_id: 12
		},
		cognition.AddedTokenPattern{
			text:     'ab'
			token_id: 20
		},
		cognition.AddedTokenPattern{
			text:     'bcd'
			token_id: 21
		},
	]
	ac := cognition.new_aho_corasick_matcher(patterns) or { panic(err) }

	// Leftmost-longest tie-break: must pick '<|im_start|>system' over shorter prefixes.
	m1 := ac.find_all_leftmost_longest('<|im_start|>system hi <|im_start|> user')
	assert m1.len == 2
	assert m1[0].start == 0 && m1[0].end == 18 && m1[0].token_id == 12
	assert m1[1].start == 22 && m1[1].end == 34 && m1[1].token_id == 11

	// Leftmost wins over longer later match: 'ab' at [0,2) beats 'bcd' at [1,4).
	m2 := ac.find_all_leftmost_longest('abcd')
	assert m2.len == 1
	assert m2[0].start == 0 && m2[0].end == 2 && m2[0].token_id == 20

	// Generational cache budget & O(1) wipe without growing past budget.
	budget := cognition.derive_generational_cache_budget(4096, 32) or { panic(err) }
	assert u64(budget.capacity) * budget.entry_bytes <= (budget.total_bytes * 7) / 10
	assert budget.max_seed_entries <= (budget.capacity * 5) / 8
	assert budget.max_load_entries == (budget.capacity * 3) / 4

	mut cache := cognition.new_generational_token_cache(budget)
	assert cache.seed('hot_0', [u32(1)])
	assert cache.seed('hot_1', [u32(2)])

	mut wipe_seen := false
	for i in 0 .. (budget.capacity + 10) {
		if cache.put('k_${i}', [u32(100 + i)]) {
			wipe_seen = true
		}
		assert cache.entries.len <= budget.max_load_entries
		assert cache.peak_bytes <= budget.total_bytes
	}
	assert wipe_seen
	assert cache.wipes >= 1
	assert cache.generation == cache.wipes + 1
	// Seeds survive generational wipes.
	assert (cache.get('hot_0') or { []u32{} }) == [u32(1)]
	assert (cache.get('hot_1') or { []u32{} }) == [u32(2)]
}

fn test_splade_monotone_pooling_f16_multivector_and_text_prep() {
	// Compensated FP32 log1p accuracy vs f64 math.log1p across tiny to large inputs.
	xs := [f32(0.0), f32(1e-7), f32(1e-4), f32(1.0), f32(100.0)]
	for x in xs {
		got := cognition.compensated_log1p_f32(x)
		ref := f32(math.log1p(f64(x)))
		ulp_diff := math.abs(i64(math.f32_bits(got)) - i64(math.f32_bits(ref)))
		assert ulp_diff <= 1, 'log1p(${x}): got=${got}, ref=${ref}, ulp=${ulp_diff}'
	}
	// +Inf preserved for finite-check validation.
	assert math.is_inf(f64(cognition.compensated_log1p_f32(f32(math.inf(1)))), 1)

	// Monotone equivalence: max_then_log1p == log1p_then_max_ref bitwise.
	seq_len := 6
	vocab_size := 8
	mut logits := []f32{len: seq_len * vocab_size}
	for t in 0 .. seq_len {
		for v in 0 .. vocab_size {
			raw := f32(((t * 13 + v * 7) % 19) - 9) * f32(0.37)
			logits[t * vocab_size + v] = raw
		}
	}
	fast := cognition.pool_splade_max_then_log1p(logits, seq_len, vocab_size) or { panic(err) }
	ref := cognition.pool_splade_log1p_then_max_ref(logits, seq_len, vocab_size) or { panic(err) }
	assert fast.len == ref.len
	assert fast.len > 0
	for i in 0 .. fast.len {
		assert fast[i].token_id == ref[i].token_id
		assert math.f32_bits(fast[i].weight) == math.f32_bits(ref[i].weight)
	}

	// Production-scale parity check (64 * 512 = 32,768 elements) covering negatives,
	// zeros, tiny subnormal-adjacent values, and larger positive activations.
	prod_seq := 64
	prod_vocab := 512
	mut prod_logits := []f32{len: prod_seq * prod_vocab}
	for t in 0 .. prod_seq {
		for v in 0 .. prod_vocab {
			bucket := (t * 31 + v * 17) % 23
			prod_logits[t * prod_vocab + v] = match bucket {
				0 { f32(0.0) }
				1 { f32(1e-7) }
				2 { f32(-2.5) }
				3 { f32(42.25) }
				else { f32(bucket - 11) * f32(0.3125) }
			}
		}
	}
	prod_fast := cognition.pool_splade_max_then_log1p(prod_logits, prod_seq, prod_vocab) or {
		panic(err)
	}
	prod_ref := cognition.pool_splade_log1p_then_max_ref(prod_logits, prod_seq, prod_vocab) or {
		panic(err)
	}
	assert prod_fast.len == prod_ref.len
	assert prod_fast.len == prod_vocab
	for i in 0 .. prod_fast.len {
		assert prod_fast[i].token_id == prod_ref[i].token_id
		assert math.f32_bits(prod_fast[i].weight) == math.f32_bits(prod_ref[i].weight)
	}

	// Shared-buffer F16 multivector packing + round-trip fidelity.
	assert cognition.f16_bits_to_f32(cognition.f32_to_f16_bits(f32(0.0))) == f32(0.0)
	assert cognition.f16_bits_to_f32(cognition.f32_to_f16_bits(f32(-1.5))) == f32(-1.5)

	mut mv := cognition.new_packed_f16_multivector_batch()
	item0 := [f32(1.0), f32(-0.5), f32(0.25), f32(3.5)]
	item1 := [f32(2.0), f32(0.125)]
	d0 := mv.append_item_f32(item0, 2, 2) or { panic(err) }
	d1 := mv.append_item_f32(item1, 1, 2) or { panic(err) }
	assert d0.byte_offset == 0 && d0.byte_len == 8
	assert d1.byte_offset == 8 && d1.byte_len == 4
	assert mv.buffer.len == 12 // 6 elements * 2 bytes (half of FP32)
	u0 := mv.unpack_item_f32(0) or { panic(err) }
	u1 := mv.unpack_item_f32(1) or { panic(err) }
	assert u0 == item0
	assert u1 == item1

	// Zero-regex TextPrep normalization & template formatting.
	cfg := cognition.TextPrepConfig{
		query_template:      'Instruct: {instruction}\nQuery: {text} {{v1}}'
		doc_template:        'Doc: {text}'
		trim_whitespace:     true
		collapse_whitespace: true
	}
	q_out := cognition.apply_text_prep(cfg, true, '  hello   world \n ', 'retrieve') or {
		panic(err)
	}
	assert q_out == 'Instruct: retrieve\nQuery: hello world {v1}'
	d_out := cognition.apply_text_prep(cfg, false, '  alpha\t\tbeta  ', '') or { panic(err) }
	assert d_out == 'Doc: alpha beta'
	assert (cognition.format_text_prep_template('{{{text}}}', 'ok', '') or { panic(err) }) == '{ok}'

	// Sabotage arms: unknown placeholder & unmatched brace must error.
	if _ := cognition.format_text_prep_template('bad {unknown}', 'x', 'y') {
		assert false, 'expected unknown placeholder rejection'
	}
	if _ := cognition.format_text_prep_template('unclosed {text', 'x', 'y') {
		assert false, 'expected unclosed brace rejection'
	}
}

fn test_prefix_parser_arena_node_cap_fails_closed_preserving_ids() {
	mut arena := cognition.new_prefix_parser_arena(0, [u64(0xffffffffffffffff), 0, 0, 0]!, 'root')
	adv := fn (st u64, tok int) (u64, [4]u64, string) {
		return st ^ u64(tok), [u64(0xffffffffffffffff), 0, 0, 0]!, 'n_${tok}'
	}
	mut first_id := 0
	for i in 1 .. 65536 {
		id := arena.step(0, i, adv) or { panic('unexpected cap before full at i=${i}: ${err}') }
		if i == 1 {
			first_id = id
		}
	}
	assert arena.nodes.len == 65536
	// Both parent_id == 0 and parent_id > 0 must fail closed without clearing existing IDs.
	mut root_cap_err := false
	_ := arena.step(0, 999999, adv) or {
		root_cap_err = true
		-1
	}
	assert root_cap_err, 'expected root step at arena cap to fail closed'
	mut child_cap_err := false
	_ := arena.step(first_id, 999999, adv) or {
		child_cap_err = true
		-1
	}
	assert child_cap_err, 'expected child step at arena cap to fail closed'
	// Existing external state_id remains valid and intact.
	assert arena.nodes.len == 65536
	st := arena.state_at(first_id) or { panic(err) }
	assert st.state_id == first_id
	assert st.token_id == 1
	assert (arena.rollback_to_depth(first_id, 0) or { panic(err) }) == 0
}
