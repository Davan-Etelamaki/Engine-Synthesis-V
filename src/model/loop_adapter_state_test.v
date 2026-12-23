module model

// Scope: loop adapter per-(slot, pass) recurrent state recording/readback,
// rollback on slot recycle, consecutive pass updates, and sidecar checksum/cache key.
// Targets: record_pass_state, reset_slot_pass_state, new_loop_adapter_runtime.
// Invariants: pass state isolated per (slot, pass), checksum/epoch/token counters
// round-trip, rollback clears every pass of one slot without touching siblings.

import kv as kvmod

fn test_loop_adapter_sidecar_checksum_and_cache_key() {
	r1 := new_loop_adapter_runtime(2, 3, 8, 0.5)
	r2 := new_loop_adapter_runtime(2, 3, 8, 0.5)
	r3 := new_loop_adapter_runtime(2, 3, 16, 0.5)
	r4 := new_loop_adapter_runtime(2, 3, 8, 0.75)
	// Sidecar checksum is the real SHA-256 digest of the encoded header, never the
	// placeholder string 'default'.
	assert r1.sidecar.checksum_sha256.len == 64
	assert r1.sidecar.checksum_sha256 != 'default'
	assert r1.sidecar.version == 1
	assert r1.sidecar.num_streams == 4
	assert r1.sidecar.num_passes == 3
	assert r1.sidecar.hidden_dim == 8
	assert r1.sidecar.checksum_sha256 == r2.sidecar.checksum_sha256
	assert r1.cache_key == r2.cache_key
	// Hidden dim, num_passes and omega are all bound into the content hash/key.
	assert r3.sidecar.checksum_sha256 != r1.sidecar.checksum_sha256
	assert r3.cache_key != r1.cache_key
	assert r4.cache_key != r1.cache_key
	// Defaults and clamps.
	r0 := new_loop_adapter_runtime(0, 0, 4, 0.25)
	assert r0.num_passes == 1
	assert r0.sidecar.num_passes == 1
	assert r0.sidecar.num_streams == 4
	assert r0.sidecar.checksum_sha256.len == 64
	assert r0.state_pool.max_slots == 1
	assert r0.state_pool.max_passes == 1
	// Pass slot/page isolation derives from the pool geometry.
	assert r1.pass_kv_slot(1, 2) == 5
	assert r1.pass_qsa_page_base(1, 2) == 20
}

fn test_loop_adapter_record_and_reset_pass_state_lifecycle() {
	mut r := new_loop_adapter_runtime(2, 3, 8, 0.5)
	// Initial state: clean slots, zero epochs/tokens.
	init := r.record_pass_state(0, 0, 5, u64(111)) or { panic(err) }
	assert init.slot_id == 0
	assert init.pass_idx == 0
	assert init.gdn_epoch == 1
	assert init.qsa_tokens == 5
	assert init.dirty == true
	assert init.checksum == u64(111)
	back := r.state_pool.get_pass(0, 0) or { panic(err) }
	assert back.gdn_epoch == 1
	assert back.qsa_tokens == 5
	assert back.dirty == true
	assert back.checksum == u64(111)
	assert r.state_pool.active_pass == 0

	// Consecutive update on the same (slot, pass) accumulates delta & epoch.
	second := r.record_pass_state(0, 0, 3, u64(222)) or { panic(err) }
	assert second.gdn_epoch == 2
	assert second.qsa_tokens == 8
	assert second.checksum == u64(222)
	assert second.dirty == true
	// Other passes of the same slot stay untouched.
	untouched := r.state_pool.get_pass(0, 1) or { panic(err) }
	assert untouched.gdn_epoch == 0
	assert untouched.qsa_tokens == 0
	assert untouched.dirty == false
	assert untouched.checksum == u64(0)

	// Distinct pass and distinct slot are isolated.
	p1 := r.record_pass_state(0, 1, 2, u64(333)) or { panic(err) }
	assert p1.pass_idx == 1
	assert p1.gdn_epoch == 1
	assert p1.qsa_tokens == 2
	assert r.state_pool.active_pass == 1
	s1 := r.record_pass_state(1, 2, 4, u64(444)) or { panic(err) }
	assert s1.slot_id == 1
	assert s1.pass_idx == 2
	assert s1.gdn_epoch == 1
	assert s1.qsa_tokens == 4
	assert r.state_pool.active_pass == 2
	// Earlier state unchanged by later writes.
	p0 := r.state_pool.get_pass(0, 0) or { panic(err) }
	assert p0.qsa_tokens == 8
	assert p0.checksum == u64(222)

	// Negative delta clamps token count at zero but still updates epoch/checksum.
	clamped := r.record_pass_state(0, 1, -100, u64(555)) or { panic(err) }
	assert clamped.gdn_epoch == 2
	assert clamped.qsa_tokens == 0
	assert clamped.checksum == u64(555)

	// Out-of-range indices fail closed and leave state unchanged.
	if _ := r.record_pass_state(-1, 0, 1, u64(1)) {
		assert false, 'negative slot id must fail'
	}
	if _ := r.record_pass_state(2, 0, 1, u64(1)) {
		assert false, 'out-of-range slot id must fail'
	}
	if _ := r.record_pass_state(0, -1, 1, u64(1)) {
		assert false, 'negative pass idx must fail'
	}
	if _ := r.record_pass_state(0, 3, 1, u64(1)) {
		assert false, 'out-of-range pass idx must fail'
	}
	still := r.state_pool.get_pass(0, 0) or { panic(err) }
	assert still.gdn_epoch == 2
	assert still.qsa_tokens == 8
	assert still.checksum == u64(222)

	// Reset slot 0 rolls all 3 passes back to clean state; slot 1 untouched.
	rollbacks_before := r.state_pool.rollbacks
	cleared := r.reset_slot_pass_state(0) or { panic(err) }
	assert cleared == 3
	assert r.state_pool.rollbacks == rollbacks_before + 1
	for pass_i in 0 .. 3 {
		slot := r.state_pool.get_pass(0, pass_i) or { panic(err) }
		assert slot.slot_id == 0
		assert slot.pass_idx == pass_i
		assert slot.gdn_epoch == 0
		assert slot.qsa_tokens == 0
		assert slot.dirty == false
		assert slot.checksum == u64(0)
	}
	slot1 := r.state_pool.get_pass(1, 2) or { panic(err) }
	assert slot1.gdn_epoch == 1
	assert slot1.qsa_tokens == 4
	assert slot1.dirty == true
	assert slot1.checksum == u64(444)

	// Reset is idempotent across consecutive calls.
	again := r.reset_slot_pass_state(0) or { panic(err) }
	assert again == 3
	assert r.state_pool.rollbacks == rollbacks_before + 2
	// Invalid slot resets fail closed.
	if _ := r.reset_slot_pass_state(-1) {
		assert false, 'negative reset slot must fail'
	}
	if _ := r.reset_slot_pass_state(2) {
		assert false, 'out-of-range reset slot must fail'
	}
	assert r.state_pool.rollbacks == rollbacks_before + 2

	// After rollback the slot accepts fresh state from epoch 1.
	fresh := r.record_pass_state(0, 2, 7, u64(777)) or { panic(err) }
	assert fresh.gdn_epoch == 1
	assert fresh.qsa_tokens == 7
	assert fresh.checksum == u64(777)
	assert fresh.dirty == true
	assert r.state_pool.active_pass == 2
	// Slot 1 still intact after resetting slot 0.
	assert (r.state_pool.get_pass(1, 2) or { panic(err) }).qsa_tokens == 4
	// The runtime's pool geometry is intact after resets.
	assert r.state_pool.slots.len == 6
	assert r.state_pool.max_slots == 2
	assert r.state_pool.max_passes == 3
	// Pool type is the shared canonical one.
	_ := kvmod.LoopPassStateSlot{}
}
