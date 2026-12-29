// Scope: Cold prefix frame verification tests for scheduler HostChatsPool integration.
// Targets: scheduler_prefix_attach.v + kv.HostChatsPool.get_radix_cold_frame.
// Invariants: valid 160-byte SHA-256-bound cold frames restore byte-identically,
//   and tampered payloads fail closed with a SHA-256 mismatch error.
module core

import kv.alloc
import kv.core as kv_core

fn test_scheduler_cold_frame_restore_and_tamper_reject() {
	mut rt := kv_core.new_radix_tree()
	toks := [u32(10), 11, 12, 13, 14, 15, 16, 17]
	nidx := rt.insert_prefix_with_state(toks, [0, 1], 4, 9, 0)
	assert nidx > 0

	mut pool := alloc.new_host_chats_pool(16)
	chat_key := 'job_42'
	kv_pay := [u8(1), 2, 3, 4]
	idx_pay := [u8(5), 6]
	rec_pay := [u8(7), 8, 9]
	kv_core.put_radix_cold_frame(mut pool, chat_key, &rt, nidx, 4, kv_pay, idx_pay, rec_pay) or {
		panic(err.msg())
	}

	got := kv_core.get_radix_cold_frame(mut pool, chat_key, &rt, nidx) or { panic(err.msg()) }
	assert got.kv_bytes == kv_pay
	assert got.index_bytes == idx_pay
	assert got.recurrent_bytes == rec_pay

	orig := pool.chats[chat_key] or { panic('missing ${chat_key}') }
	mut tampered_state := orig.gdn_state_bytes.clone()
	tampered_state[tampered_state.len - 1] ^= u8(0xff)
	pool.chats[chat_key] = alloc.ChatStateSnapshot{
		...orig
		gdn_state_bytes: tampered_state
	}
	mut tamper_err := ''
	if _ := kv_core.get_radix_cold_frame(mut pool, chat_key, &rt, nidx) {
		assert false, 'tampered cold-frame payload must fail SHA-256 verification'
	} else {
		tamper_err = err.msg()
	}
	assert tamper_err.contains('SHA-256')
}
