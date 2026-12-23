// Scope: Persistent io_uring ring reuse, batched page reads, and clean teardown in DiskTier.
// Targets: DiskTier put_page and read_pages_batch_uring across repeated batches.
// Invariants: byte-exact 4 KiB page payloads restored while reusing the persistent ring until close.
module storage

import os

fn test_persistent_io_uring_ring_reuse_and_close() {
	tmp_dir := os.join_path(os.temp_dir(), 'esv_uring_persist_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut dt := new_disk_tier(tmp_dir, 16)
	p1 := []u8{len: 4096, init: u8((index * 7 + 3) & 0xff)}
	p2 := []u8{len: 4096, init: u8((index * 13 + 11) & 0xff)}
	dt.put_page(u64(101), p1) or { panic(err) }
	dt.put_page(u64(202), p2) or { panic(err) }

	pages1, used1 := dt.read_pages_batch_uring([u64(101), u64(202)])
	assert pages1.len == 2
	assert pages1[0] == p1
	assert pages1[1] == p2
	fd_after_first := dt.uring.fd
	if used1 {
		assert fd_after_first >= 0
	}

	pages2, used2 := dt.read_pages_batch_uring([u64(202), u64(101)])
	assert pages2.len == 2
	assert pages2[0] == p2
	assert pages2[1] == p1
	if used1 && used2 {
		assert dt.uring.fd == fd_after_first
	}

	dt.close_all()
	assert dt.uring.fd == -1
	assert dt.uring.sq_ptr == unsafe { nil }
	assert dt.uring.cq_ptr == unsafe { nil }
	assert dt.uring.sqes_ptr == unsafe { nil }
}

fn test_q4state_auto_restore_inserts_sessions_and_replays_anchor_namespace() {
	tmp_dir := os.join_path(os.temp_dir(), 'esv_q4state_boot_${os.getpid()}')
	spill_dir := os.join_path(tmp_dir, 'session_spill')
	os.rmdir_all(tmp_dir) or {}
	os.mkdir_all(spill_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	mut dt := new_disk_tier(tmp_dir, 16)
	defer {
		dt.close_all()
	}
	model_fp := '${dt.namespace_hash:016x}'
	ph := u64(0x0102030405060708)
	sid := 'anchor_${ph:016x}'
	toks := [u32(11), 22, 33]
	payload := []u8{len: 128, init: u8((index * 5 + 1) & 0xff)}
	q4_path := os.join_path(spill_dir, '${sid}.q4state')
	write_q4state_vault(q4_path, model_fp, '', 'v1', toks, payload) or { panic(err) }

	// auto_restore_on_boot must insert restored records into v.sessions and v.block_store.
	mut vault := new_session_spill_vault(spill_dir)
	restored := vault.auto_restore_on_boot(model_fp) or { panic(err) }
	assert restored.len == 1
	assert restored[0].session_id == sid
	assert restored[0].reconstructed.len == 1
	assert restored[0].reconstructed[0] == payload
	assert sid in vault.sessions
	assert vault.sessions[sid].token_ids == toks
	assert vault.sessions[sid].block_hashes.len == 1
	h0 := vault.sessions[sid].block_hashes[0]
	assert h0 in vault.block_store

	// replay_harness_prefixes_on_boot must find <dir>/session_spill/anchor_<ph>.q4state.
	assert !dt.has_page(ph)
	warmed := dt.replay_harness_prefixes_on_boot([ph])
	assert warmed == 1
	assert dt.has_page(ph)
	got := dt.get_page(ph) or { panic(err) }
	assert got == payload
}

fn test_q4state_multiblock_spill_survives_restart() {
	spill_dir := os.join_path(os.temp_dir(), 'esv_q4state_multiblock_${os.getpid()}')
	os.rmdir_all(spill_dir) or {}
	os.mkdir_all(spill_dir) or { panic(err) }
	defer {
		os.rmdir_all(spill_dir) or {}
	}

	model_fp := 'model_fp_multiblock_v2'
	sid := 'sess_multi_3'
	toks := [u32(101), 202, 303, 404]
	b0 := []u8{len: 64, init: u8((index * 3 + 7) & 0xff)}
	b1 := []u8{len: 96, init: u8((index * 11 + 19) & 0xff)}
	b2 := []u8{len: 48, init: u8((index * 17 + 29) & 0xff)}

	mut writer := new_session_spill_vault(spill_dir)
	written := writer.spill_session(SessionSpillInput{
		session_id:        sid
		model_fingerprint: model_fp
		token_ids:         toks
		blocks:            [b0, b1, b2]
	}) or { panic(err) }
	assert written.block_hashes.len == 3
	assert written.block_hashes[0] != written.block_hashes[1]
	assert written.block_hashes[1] != written.block_hashes[2]
	assert written.block_hashes[0] != written.block_hashes[2]

	// Fresh vault simulating process restart must restore all 3 blocks and hashes.
	mut reader := new_session_spill_vault(spill_dir)
	restored := reader.auto_restore_on_boot(model_fp) or { panic(err) }
	assert restored.len == 1
	assert restored[0].session_id == sid
	assert restored[0].token_ids == toks
	assert restored[0].block_hashes == written.block_hashes
	assert restored[0].reconstructed.len == 3
	assert restored[0].reconstructed[0] == b0
	assert restored[0].reconstructed[1] == b1
	assert restored[0].reconstructed[2] == b2

	assert sid in reader.sessions
	assert reader.sessions[sid].block_hashes == written.block_hashes
	for h in written.block_hashes {
		assert h in reader.block_store
	}
}
