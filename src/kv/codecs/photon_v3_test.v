// Scope: PHOTON v3 prefill compression planning and guest-mode spill capacity enforcement.
// Targets: plan_photon_v3_prefill across pinned/middle/tail regions and guest-mode 90 MiB spill store.
// Invariants: exact prefix/tail preservation, 8x middle alignment, duplicate rejection, and byte-exact restore.
module codecs

fn test_plan_photon_v3_prefill_disabled_and_short() {
	off_cfg := PhotonV3Config{
		enabled:              false
		compress_ratio:       8
		exact_prefix_layers:  3
		exact_tail_tokens:    512
		pinned_system_tokens: 1024
	}
	p_off := plan_photon_v3_prefill(16384, off_cfg)
	assert p_off.exact_prefix_end == 16384
	assert p_off.compressed_chunks == 0
	assert p_off.exact_tail_start == 16384
	assert p_off.effective_kv_tokens == 16384
	assert off_cfg.is_exact_layer(0)
	assert off_cfg.is_exact_layer(10)

	on_cfg := PhotonV3Config{
		enabled:              true
		compress_ratio:       8
		exact_prefix_layers:  3
		exact_tail_tokens:    512
		pinned_system_tokens: 1024
	}
	// Exact prefix layers 0, 1, 2 stay uncompressed; post-L2 layers >= 3 compress
	assert on_cfg.is_exact_layer(0)
	assert on_cfg.is_exact_layer(1)
	assert on_cfg.is_exact_layer(2)
	assert !on_cfg.is_exact_layer(3)

	// Sequence shorter than pinned + tail stays 100% uncompressed
	p_short := plan_photon_v3_prefill(1200, on_cfg)
	assert p_short.exact_prefix_end == 1024
	assert p_short.compressed_chunks == 0
	assert p_short.exact_tail_start == 1024
	assert p_short.effective_kv_tokens == 1200
}

fn test_plan_photon_v3_prefill_8x_middle_compression() {
	cfg := PhotonV3Config{
		enabled:              true
		compress_ratio:       8
		exact_prefix_layers:  3
		exact_tail_tokens:    512
		pinned_system_tokens: 1024
	}
	// 16384 = 1024 (pinned exact) + 14848 (middle, 1856 * 8) + 512 (tail exact)
	plan := plan_photon_v3_prefill(16384, cfg)
	assert plan.exact_prefix_end == 1024
	assert plan.compressed_chunks == 1856
	assert plan.exact_tail_start == 15872
	assert plan.effective_kv_tokens == 1024 + 1856 + 512
	assert plan.compressed_chunks * 8 == plan.exact_tail_start - plan.exact_prefix_end

	// Non-multiple-of-8 middle: 1024 pinned + 29 middle + 512 tail = 1565
	// 29 / 8 = 3 full chunks (24 tokens), remaining 5 tokens stay exact at tail start
	plan2 := plan_photon_v3_prefill(1565, cfg)
	assert plan2.exact_prefix_end == 1024
	assert plan2.compressed_chunks == 3
	assert plan2.exact_tail_start == 1024 + 24
	assert plan2.effective_kv_tokens == 1024 + 3 + (1565 - 1048)
}

fn test_guest_mode_guard_spill_restore_and_90mib_cap() {
	mut guard := new_guest_mode_guard(0)
	assert guard.max_spill_bytes == u64(90) * 1024 * 1024
	assert !guard.active
	assert guard.spilled_bytes == 0

	// Spill two pages and verify exact roundtrip restoration
	page_a := []u8{len: 4096, init: u8(0xA5)}
	page_b := []u8{len: 8192, init: u8(0x5A)}
	guard.spill_page(7, page_a) or {
		assert false, 'spill_page 7 failed: ${err}'
		return
	}
	guard.spill_page(42, page_b) or {
		assert false, 'spill_page 42 failed: ${err}'
		return
	}
	assert guard.active
	assert guard.spilled_page_count() == 2
	assert guard.spilled_bytes == 4096 + 8192

	// Duplicate page_id must fail
	if _ := guard.spill_page(7, page_a) {
		assert false, 'expected duplicate page_id error'
	}

	// Exceeding the 90 MiB cap must fail cleanly without mutating state
	assert !guard.can_spill(u64(90) * 1024 * 1024)
	if _ := guard.spill_device_page(99, unsafe { nil }, u64(90) * 1024 * 1024, unsafe { nil }) {
		assert false, 'expected 90 MiB cap error'
	}
	assert guard.spilled_page_count() == 2
	assert guard.spilled_bytes == 4096 + 8192

	// Restore all pages and verify byte-exact contents + clean reset
	restored := guard.restore_all()
	assert !guard.active
	assert guard.spilled_bytes == 0
	assert guard.spilled_page_count() == 0
	assert restored.len == 2
	assert restored[7] == page_a
	assert restored[42] == page_b
}
