// Scope: Qwen4 MTP KV length accounting across commit_verify_state_slot and resync_mtp_kv.
// Targets: commit_verify_state_slot, resync_mtp_kv, mtp_kv_len, mtp_last_draft_steps.
// Invariants: post-verify MTP KV length advances by exact 1 + accepted (never double-advanced).
module model

import loader

fn test_mtp_kv_no_double_advance_across_commit_and_resync() {
	mut m := Qwen4ExpModel{
		device_arena: loader.DeviceArena{
			dry_run: true
		}
	}
	m.mtp_head.active = true
	m.reset_mtp_kv(0)
	m.prefill_mtp_kv(0, [u32(10), 11, 12, 13], [i32(0), 1, 2, 3], [i32(0)], 0, true) or {
		assert false, 'prefill_mtp_kv failed: ${err}'
	}
	assert m.mtp_kv_len(0) == 4

	// Simulate drafting 3 tokens, accepting 2 (keep_n = 1 + 2 = 3).
	m.set_mtp_last_draft_steps(0, 3)
	m.commit_verify_state_slot(0, 3, 2, [u32(20), 21, 22]) or {
		assert false, 'commit_verify_state_slot failed: ${err}'
	}
	// commit_verify_state_slot must leave MTP KV accounting to resync_mtp_kv.
	assert m.mtp_kv_len(0) == 4
	assert m.mtp_last_draft_steps(0) == 3

	m.resync_mtp_kv(0, 2, [u32(20), 21, 22], 4, [i32(0)], true) or {
		assert false, 'resync_mtp_kv failed: ${err}'
	}
	assert m.mtp_kv_len(0) == 7 // 4 + (1 + 2) == 7, NOT 4 + 2*3 == 10
	assert m.mtp_last_draft_steps(0) == 0
}
