// Scope: Qwen4 MTP KV length accounting across commit_verify_state_slot and resync_mtp_kv.
// Targets: commit_verify_state_slot, resync_mtp_kv, mtp_kv_len, mtp_last_draft_steps.
// Invariants: post-verify MTP KV length advances by exact 1 + accepted (never double-advanced).
module runtime

import loader.runtime
import model.qwen4.infra

fn test_mtp_kv_no_double_advance_across_commit_and_resync() {
	mut a := &Qwen4Arenas{
		device_arena: runtime.DeviceArena{
			dry_run: true
		}
	}
	a.mtp_head.active = true
	mut rt := &Qwen4MtpRuntime{
		arenas: a
	}
	mut sb := &Qwen4SlotBank{
		arenas: a
		mtp_rt: rt
	}
	sb.clear_sgf_slot_cb = fn (_ int) {}
	rt.slot_bank = sb
	rt.reset_mtp_kv(0)
	rt.prefill_mtp_kv(0, [u32(10), 11, 12, 13], [i32(0), 1, 2, 3], [i32(0)], 0, true) or {
		assert false, 'prefill_mtp_kv failed: ${err}'
	}
	assert rt.mtp_kv_len(0) == 4

	// Simulate drafting 3 tokens, accepting 2 (keep_n = 1 + 2 = 3).
	rt.set_mtp_last_draft_steps(0, 3)
	sb.commit_verify_state_slot(0, 3, 2, [u32(20), 21, 22]) or {
		assert false, 'commit_verify_state_slot failed: ${err}'
	}
	// commit_verify_state_slot must leave MTP KV accounting to resync_mtp_kv.
	assert rt.mtp_kv_len(0) == 4
	assert rt.mtp_last_draft_steps(0) == 3

	rt.resync_mtp_kv(0, 2, [u32(20), 21, 22], 4, [i32(0)], true) or {
		assert false, 'resync_mtp_kv failed: ${err}'
	}
	assert rt.mtp_kv_len(0) == 7 // 4 + (1 + 2) == 7, NOT 4 + 2*3 == 10
	assert rt.mtp_last_draft_steps(0) == 0
}

fn test_mtp_kv_populate_missing_reason_and_prefill_guards() {
	mut a := &Qwen4Arenas{
		device_arena: runtime.DeviceArena{
			dry_run: true
		}
	}
	a.mtp_head.active = true
	mut rt := Qwen4MtpRuntime{
		arenas: a
	}
	assert rt.mtp_kv_populate_missing_reason() == 'fc_hidden_lin.w'
	mut dummy := u8(1)
	a.mtp_head.fc_hidden_lin = infra.LinearTensor{
		w: voidptr(&dummy)
	}
	a.mtp_head.fc_embed_lin = infra.LinearTensor{
		w: voidptr(&dummy)
	}
	a.mtp_head.layer0 = infra.LayerRuntimeWeights{
		k_proj: voidptr(&dummy)
		v_proj: voidptr(&dummy)
	}
	a.mtp_head.streams_f32 = unsafe { &f32(&dummy) }
	a.mtp_head.d_tok_buf = unsafe { &i32(&dummy) }
	a.mtp_head.tok_emb_buf = voidptr(&dummy)
	a.act.embed_w = voidptr(&dummy)
	a.kv_bufs.k_nvfp4 = voidptr(&dummy)
	assert rt.mtp_kv_populate_missing_reason() == 'kv_bufs.d_block_table'
	a.kv_bufs.d_block_table = unsafe { &i32(&dummy) }
	assert rt.mtp_kv_populate_missing_reason() == ''
}

fn test_replay_proj_keep_many_slots_fail_closed() {
	mut a := &Qwen4Arenas{
		device_arena: runtime.DeviceArena{
			dry_run: true
		}
	}
	mut sb := Qwen4SlotBank{
		arenas:           a
		clear_sgf_slot_cb: fn (_ int) {}
	}
	// Mismatched lengths must fail closed.
	mut mismatch_err := false
	sb.replay_proj_keep_many_slots([i32(0), 1], [i32(2)], 4) or { mismatch_err = true }
	assert mismatch_err, 'replay_proj_keep_many_slots must reject mismatched slice lengths'

	// More than 16 lanes must fail closed rather than silently dropping lanes 16+.
	slots_17 := []i32{len: 17, init: 0}
	keeps_17 := []i32{len: 17, init: 1}
	mut over16_err := false
	sb.replay_proj_keep_many_slots(slots_17, keeps_17, 4) or { over16_err = true }
	assert over16_err, 'replay_proj_keep_many_slots must reject num_lanes > 16'
}

fn test_gdn_milestone_bf16_sizing_invariants() {
	assert gdn_milestone_bf16_enabled(false, 'gdn_bf16', 1024)
	assert !gdn_milestone_bf16_enabled(true, 'gdn_bf16', 1024)
	assert !gdn_milestone_bf16_enabled(false, 'fp32', 1024)
	assert !gdn_milestone_bf16_enabled(false, 'gdn_bf16', 0)
	assert !gdn_milestone_bf16_enabled(false, 'gdn_bf16', 1026)
	assert gdn_milestone_ssm_store_bytes(false, 'gdn_bf16', 1024) == 512
	assert gdn_milestone_ssm_store_bytes(true, 'gdn_bf16', 1024) == 1024
	assert gdn_milestone_ssm_store_bytes(false, 'fp32', 1024) == 1024
}
