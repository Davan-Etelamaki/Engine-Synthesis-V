// Scope: Two-phase VMM transactions, SHM disruptor layout, liveness supervision, and grammar FSM rollback.
// Targets: atomic commit/quarantine, block alignment, dead-copy aliasing, FNV-1a checksums, and trigger FSM.
// Invariants: exact known FNV-1a vector match, zero partial commit leaks, and lossless FSM rollback.
module integration

import cognition.dfa
import kv.alloc
import scheduler.infra

fn test_vmm_two_phase_atomic_tx_and_quarantine() {
	page_sz := alloc.default_vmm_page_bytes
	num_layers := 8
	tx_bytes := alloc.checked_transaction_bytes(num_layers, page_sz) or { panic(err) }
	assert tx_bytes == u64(num_layers) * page_sz

	// Sabotage arm: overflow detection in checked_transaction_bytes.
	if _ := alloc.checked_transaction_bytes(16, max_u64 / 4) {
		assert false, 'expected u64 overflow to be rejected'
	}

	mut pool := alloc.new_vmm_atomic_tx_pool(num_layers, 16, page_sz, u64(16) * tx_bytes,
		alloc.default_vmm_min_reserved_pages, alloc.default_vmm_max_reserved_pages) or { panic(err) }
	defer {
		_ = pool.close()
	}

	// Phase 1 create failure: zero VA mutation, clean refund, no quarantine.
	pool.set_fault_injection(alloc.VmmFaultInjection{
		fail_create_at_layer: 3
	})
	r_p1 := pool.allocate_page_atomic(0)
	assert !r_p1.committed
	assert !r_p1.quarantined
	assert !r_p1.transaction_failed
	assert pool.budget_used_bytes == 0
	assert !pool.is_page_quarantined(0)
	assert pool.retained_cleanup_count() == 0

	// Phase 2 map failure with clean rollback: budget refunded, page remains reusable.
	pool.set_fault_injection(alloc.VmmFaultInjection{
		fail_map_at_layer: 4
	})
	r_p2_clean := pool.allocate_page_atomic(0)
	assert !r_p2_clean.committed
	assert r_p2_clean.mapped_layers == 4
	assert r_p2_clean.rolled_back_layers == 4
	assert !r_p2_clean.quarantined
	assert !r_p2_clean.transaction_failed
	assert pool.budget_used_bytes == 0
	assert !pool.is_page_quarantined(0)

	// Clear faults and prove page 0 commits cleanly after clean rollback.
	pool.set_fault_injection(alloc.VmmFaultInjection{})
	r_ok := pool.allocate_page_atomic(0)
	assert r_ok.committed
	assert r_ok.mapped_layers == num_layers
	assert pool.budget_used_bytes == tx_bytes

	// Phase 2 map failure at L/2 (layer 4) AND rollback unmap failure at L/2 - 1 (layer 3):
	// must quarantine page 1, latch transaction_failed, and retain damaged handle until close().
	pool.set_fault_injection(alloc.VmmFaultInjection{
		fail_map_at_layer:            4
		fail_rollback_unmap_at_layer: 3
	})
	r_dmg := pool.allocate_page_atomic(1)
	assert !r_dmg.committed
	assert r_dmg.quarantined
	assert r_dmg.transaction_failed
	assert pool.transaction_failed
	assert pool.is_page_quarantined(1)
	assert pool.retained_cleanup_count() == 1
	assert r_dmg.rolled_back_layers == 3

	// Sabotage arm: quarantined page and latched pool must refuse further allocation.
	pool.set_fault_injection(alloc.VmmFaultInjection{})
	r_retry_q := pool.allocate_page_atomic(1)
	assert !r_retry_q.committed && r_retry_q.transaction_failed
	if _ := pool.fast_alloc_page() {
		assert false, 'latched pool must reject fast_alloc_page'
	}

	// Teardown releases live handles (8 for page 0) + 1 retained damaged handle = 9.
	released_on_close := pool.close()
	assert released_on_close == num_layers + 1
	assert pool.retained_cleanup_count() == 0
}

fn test_vmm_prealloc_hysteresis_and_exact_block_alignment() {
	page_sz := alloc.default_vmm_page_bytes
	num_layers := 4
	tx_bytes := alloc.checked_transaction_bytes(num_layers, page_sz) or { panic(err) }
	mut pool := alloc.new_vmm_atomic_tx_pool(num_layers, 32, page_sz, u64(32) * tx_bytes, 5, 10) or {
		panic(err)
	}
	defer {
		_ = pool.close()
	}

	// Background preallocator warms reserved pool up to max_reserved=10.
	warmed := pool.prealloc_background_step()
	assert warmed == 10
	assert pool.reserved_page_ids.len == 10

	creates_after_warmup := pool.total_creates
	unmaps_after_warmup := pool.total_unmaps

	// Alternate 1000 alloc/free cycles inside the [5, 10] hysteresis band:
	// zero physical creates and zero unmaps must occur on the critical path.
	for _ in 0 .. 1000 {
		p0 := pool.fast_alloc_page() or { panic(err) }
		p1 := pool.fast_alloc_page() or { panic(err) }
		p2 := pool.fast_alloc_page() or { panic(err) }
		assert !pool.fast_free_page(p2) or { panic(err) }
		assert !pool.fast_free_page(p1) or { panic(err) }
		assert !pool.fast_free_page(p0) or { panic(err) }
	}
	assert pool.total_creates == creates_after_warmup
	assert pool.total_unmaps == unmaps_after_warmup
	assert pool.prealloc_signals == 0

	// Drop below min_reserved (5) to prove background prealloc signal fires.
	mut held := []int{}
	for _ in 0 .. 6 {
		held << pool.fast_alloc_page() or { panic(err) }
	}
	assert pool.reserved_page_ids.len == 4
	assert pool.prealloc_signals == 1

	// Refill reserved pool up to 10 via background step, then free a held page:
	// freeing when reserved.len == max_reserved must physically unmap.
	refilled := pool.prealloc_background_step()
	assert refilled == 6
	assert pool.reserved_page_ids.len == 10
	did_unmap := pool.fast_free_page(held.pop()) or { panic(err) }
	assert did_unmap
	assert pool.total_unmaps == unmaps_after_warmup + u64(num_layers)

	// Exact block-to-2MiB-page range math for non-power-of-two GQA block size:
	// 6 KV heads * 256 head_dim * 16 tokens * 2 bytes (FP16) * 2 (K+V) = 98304 bytes.
	block_mem := u64(6 * 256 * 16 * 2 * 2)
	assert page_sz % block_mem != 0
	mut claimed := map[u64]int{}
	for p in 0 .. 16 {
		rng := alloc.vmm_page_block_range(p, page_sz, block_mem) or { panic(err) }
		assert rng.end_block > rng.start_block
		p_start := u64(p) * page_sz
		p_end := (u64(p) + 1) * page_sz
		for b := rng.start_block; b < rng.end_block; b++ {
			// Assert no two pages claim the same block_id.
			assert b !in claimed
			claimed[b] = p
			// Assert every claimed block lies strictly within [p*S_page, (p+1)*S_page).
			assert b * block_mem >= p_start
			assert (b + 1) * block_mem <= p_end
		}
	}

	// Reclaimability check on page 0: all owned blocks free -> true; 1 live -> false.
	r0 := alloc.vmm_page_block_range(0, page_sz, block_mem) or { panic(err) }
	mut free_map := map[u64]bool{}
	for b := r0.start_block; b < r0.end_block; b++ {
		free_map[b] = true
	}
	assert alloc.vmm_page_is_reclaimable(r0, free_map)
	free_map[r0.start_block] = false
	assert !alloc.vmm_page_is_reclaimable(r0, free_map)

	// Sabotage arm: naive floor-based start_block on page 1 double-claims a straddling block.
	naive_p1_start := (u64(1) * page_sz) / block_mem
	assert (naive_p1_start * block_mem) < page_sz // straddles boundary into page 0
}

fn test_speculative_kv_accept_dead_copy_and_raw_aliasing() {
	// Circular ring C=4 with accepted batch size m=7 (wraps around ring).
	// Indices 0, 1, 2 are overwritten by indices 4, 5, 6 in the same batch -> 3 dead copies eliminated.
	plan := alloc.plan_speculative_kv_accept([0, 1, 2, 3, 4, 5, 6], 2, 16, 4) or { panic(err) }
	assert plan.dead_copies_eliminated == 3
	assert plan.ops.len <= 4
	assert plan.ops.len == 4
	assert plan.next_ctx_len == 9
	assert alloc.verify_kv_copy_unique_destinations(plan.ops)
	assert alloc.verify_kv_copy_raw_aliasing(plan.ops)

	// Linear mode with self-copy elimination: ctx_len=5, suffix_base=5, accepted=[0, 2].
	// j=0 -> src=5, dst=5 (self-copy eliminated); j=1 -> src=7, dst=6 (kept).
	lin := alloc.plan_speculative_kv_accept([0, 2], 5, 5, 0) or { panic(err) }
	assert lin.self_copies_eliminated == 1
	assert lin.dead_copies_eliminated == 0
	assert lin.ops.len == 1
	assert lin.ops[0].src == 7 && lin.ops[0].dst == 6
	assert alloc.verify_kv_copy_raw_aliasing(lin.ops)

	// Sabotage arm 1: omitting dead-copy filter for C=4, m=7 yields duplicate destinations.
	mut naive_ops := []alloc.KvBatchCopyOp{}
	for j in 0 .. 7 {
		naive_ops << alloc.KvBatchCopyOp{
			src: 16 + j
			dst: (2 + j) % 4
		}
	}
	assert !alloc.verify_kv_copy_unique_destinations(naive_ops)

	// Sabotage arm 2: RAW hazard where op 1 reads a slot written by op 0.
	hazard_ops := [
		alloc.KvBatchCopyOp{
			src: 10
			dst: 5
		},
		alloc.KvBatchCopyOp{
			src: 5
			dst: 6
		},
	]
	assert !alloc.verify_kv_copy_raw_aliasing(hazard_ops)
}

fn test_shm_layout_header_checksum_and_disruptor_topology() {
	// Verify FNV-1a 32-bit known test vector ("hello" -> 0x4f9f2cab).
	assert infra.fnv1a_32('hello'.bytes()) == u32(0x4f9f2cab)

	hdr := infra.new_shm_layout_header(infra.shm_layout_kind_ring, 64, 64, 1024) or {
		panic(err)
	}
	encoded := hdr.encode_bytes()
	assert encoded.len == 64

	decoded := infra.decode_and_validate_shm_header(encoded, infra.shm_layout_kind_ring,
		64, 1024) or { panic(err) }
	assert decoded.checksum == hdr.checksum
	assert decoded.payload_size == u64(64 * 1024)

	// Sabotage arm: flip EVERY single bit in the 64-byte header (512 bit-flip trials)
	// and assert decode_and_validate_shm_header rejects every corruption.
	for byte_idx in 0 .. 64 {
		for bit in 0 .. 8 {
			mut corrupted := encoded.clone()
			corrupted[byte_idx] ^= u8(1 << bit)
			if _ := infra.decode_and_validate_shm_header(corrupted, infra.shm_layout_kind_ring,
				64, 1024)
			{
				assert false, 'single-bit flip at byte=${byte_idx} bit=${bit} was not rejected'
			}
		}
	}

	// Fixed 1-scheduler / 4-worker topology: 1 broadcast RPC ring + 4 SPSC response rings.
	mut topo := infra.new_shm_cluster_topology(4, infra.shm_default_rpc_depth,
		infra.shm_default_resp_depth, 16) or { panic(err) }
	assert topo.worker_count == 4
	assert topo.response_rings.len == 4

	// Publish 100,000 events across 4 consumers in batches of 512:
	// zero drops, zero reorders, and cached sequence_clear_of_consumers avoids per-publish scans.
	total_events := 100000
	batch := 512
	mut expected_seq := [u64(0), 0, 0, 0]
	mut sent := 0
	for sent < total_events {
		chunk := if total_events - sent < batch { total_events - sent } else { batch }
		for _ in 0 .. chunk {
			seq := topo.rpc_ring.try_publish([u8(sent & 0xff), u8((sent >> 8) & 0xff)]) or {
				panic(err)
			}
			assert seq == u64(sent)
			sent++
		}
		for c in 0 .. 4 {
			for _ in 0 .. chunk {
				slot := topo.rpc_ring.try_consume(c) or { panic('missing broadcast slot') }
				assert slot.seq == expected_seq[c]
				expected_seq[c]++
			}
		}
	}
	assert topo.rpc_ring.min_consumer_sequence() == i64(total_events - 1)
	// With capacity=1024 and batch=512, cached clearance skips >99% of per-publish barrier scans.
	assert topo.rpc_ring.barrier_scans > 0 && topo.rpc_ring.barrier_scans < 500

	// Exercise worker SPSC response ring round-trip.
	rseq := topo.response_rings[2].try_publish([u8(0xAA), 0x55]) or { panic(err) }
	assert rseq == 0
	rslot := topo.response_rings[2].try_consume(0) or { panic('expected worker response') }
	assert rslot.seq == 0 && rslot.payload == [u8(0xAA), 0x55]

	// Direct ring creation & full-ring backpressure check.
	mut small := infra.new_shm_disruptor_ring(4, 8, 2) or { panic(err) }
	for i in 0 .. 4 {
		_ = small.try_publish([u8(i)]) or { panic(err) }
	}
	if _ := small.try_publish([u8(99)]) {
		assert false, 'expected full ring to reject 5th publish'
	}

	// Sabotage arm: invalid worker counts (1 and 9) rejected.
	if _ := infra.new_shm_cluster_topology(1, 1024, 256, 16) {
		assert false, 'worker_count=1 must be rejected'
	}
	if _ := infra.new_shm_cluster_topology(9, 1024, 256, 16) {
		assert false, 'worker_count=9 must be rejected'
	}
}

fn test_required_consumer_liveness_supervisor() {
	cfg := infra.RequiredConsumerLivenessConfig{
		progress_check_interval_ms: 5
		progress_timeout_ms:        250
		shutdown_grace_period_ms:   1000
	}
	mut sup := infra.new_required_consumer_supervisor(4, 1000, cfg) or { panic(err) }
	assert !sup.is_shutdown_triggered()

	// All 4 consumers advance at t=1050ms -> healthy.
	r0 := sup.evaluate_blocked(200, [i64(100), 100, 100, 100], 1050) or { panic(err) }
	assert r0.status == .healthy
	assert sup.eval_count == 1

	// Throttled check at t=1052ms (< 5ms interval) -> zero scan cost.
	r_throt := sup.evaluate_blocked(200, [i64(100), 100, 100, 100], 1052) or { panic(err) }
	assert r_throt.status == .throttled
	assert sup.eval_count == 1

	// Freeze consumer 1 at seq=100 while consumers 0, 2, 3 advance.
	// At t=1299ms (249ms since last progress) -> still healthy.
	r_pre := sup.evaluate_blocked(300, [i64(250), 100, 250, 250], 1299) or { panic(err) }
	assert r_pre.status == .healthy

	// At t=1305ms (255ms >= 250ms) -> alert fires once for consumer 1.
	r_alert := sup.evaluate_blocked(300, [i64(280), 100, 280, 280], 1305) or { panic(err) }
	assert r_alert.status == .alert_emitted
	assert r_alert.alerted_consumers == [1]
	assert !sup.is_shutdown_triggered()

	// Same-ID recovery within grace period (t=1700ms): consumer 1 resumes to seq=150 -> zero error!
	r_rec := sup.evaluate_blocked(300, [i64(295), 150, 295, 295], 1700) or { panic(err) }
	assert r_rec.status == .healthy
	assert r_rec.recovered_consumers == [1]
	assert !sup.is_shutdown_triggered()

	// Now freeze consumer 1 permanently at seq=150 past progress_timeout + shutdown_grace_period:
	// Alert fires at t=1950ms (1700 + 250).
	r_alert2 := sup.evaluate_blocked(400, [i64(350), 150, 350, 350], 1950) or { panic(err) }
	assert r_alert2.status == .alert_emitted
	assert r_alert2.alerted_consumers == [1]

	// Just before grace period ends (t=2940ms, 990ms into grace) -> not yet shutdown.
	r_grace := sup.evaluate_blocked(400, [i64(390), 150, 390, 390], 2940) or { panic(err) }
	assert r_grace.status == .healthy
	assert !sup.is_shutdown_triggered()

	// Grace period expires at t=2950ms (1950 + 1000) -> GracefulShutdownEvent naming consumer 1.
	r_shut := sup.evaluate_blocked(400, [i64(395), 150, 395, 395], 2950) or { panic(err) }
	assert r_shut.status == .graceful_shutdown
	assert r_shut.shutdown.triggered
	assert r_shut.shutdown.consumer_id == 1
	assert r_shut.shutdown.last_sequence == 150
	assert r_shut.shutdown.stalled_for_ms == 1250
	assert sup.is_shutdown_triggered()

	// Sabotage arm: caught-up consumers (obs >= producer_seq) never trigger false shutdown.
	mut sup_idle := infra.new_required_consumer_supervisor(2, 0, cfg) or { panic(err) }
	r_idle := sup_idle.evaluate_blocked(50, [i64(50), 50], 10000) or { panic(err) }
	assert r_idle.status == .healthy
	assert !sup_idle.is_shutdown_triggered()
}

fn test_trigger_grammar_fsm_rollback_exactness() {
	// Direct KMP transition check with overlapping prefix [10, 20, 10, 30].
	trig := [10, 20, 10, 30]
	assert dfa.trigger_kmp_advance(trig, 0, 10) == 1
	assert dfa.trigger_kmp_advance(trig, 3, 20) == 2 // overlap fallback: [10, 20, 10] + 20 -> [10, 20]
	assert dfa.trigger_kmp_advance(trig, 3, 30) == 4 // completes trigger
	assert dfa.trigger_kmp_advance(trig, 4, 99) == 4 // latched once engaged

	mut fsm := dfa.new_trigger_grammar_fsm(trig) or { panic(err) }
	assert !fsm.is_engaged()
	assert fsm.current_match_len() == 0

	// Accept overlapping prefix + trigger completion + 2 grammar tokens [99, 100].
	fed := fsm.accept_batch([10, 20, 10, 20, 10, 30, 99, 100])
	assert fed == 2 // ONLY 99 and 100 were fed to grammar; 30 completed the trigger!
	assert fsm.is_engaged()
	assert fsm.current_match_len() == 4
	assert fsm.grammar_tokens_fed == 2

	// Speculative rollback of 3 tokens (unwinds 100, 99, and trigger-completing 30):
	// Must return 2 (NOT 3), disengage grammar, and restore match_history.last() == 3.
	rb := fsm.rollback(3) or { panic(err) }
	assert rb == 2
	assert !fsm.is_engaged()
	assert fsm.current_match_len() == 3
	assert fsm.grammar_tokens_fed == 0

	// Re-complete trigger with 30 (not fed to grammar), then accept 77 (fed to grammar).
	assert !fsm.accept_token(30)
	assert fsm.is_engaged()
	assert fsm.accept_token(77)
	assert fsm.grammar_tokens_fed == 1

	// Always-engaged mode check.
	mut always_fsm := dfa.new_trigger_grammar_always()
	assert always_fsm.is_engaged()
	assert always_fsm.current_match_len() == 0
	assert always_fsm.accept_batch([1, 2, 3]) == 3
	rb_always := always_fsm.rollback(2) or { panic(err) }
	assert rb_always == 2 && always_fsm.grammar_tokens_fed == 1

	// Sabotage arm: naive rollback checking popped state == |S| (instead of pre-token state)
	// over-counts trigger-completing token 30 as 3 instead of 2.
	mut history_snapshot := [0, 1, 2, 3, 2, 3, 4, 4, 4]
	mut naive_count := 0
	for _ in 0 .. 3 {
		popped := history_snapshot.pop()
		if popped == trig.len {
			naive_count++
		}
	}
	assert naive_count == 3 && naive_count != rb
}
