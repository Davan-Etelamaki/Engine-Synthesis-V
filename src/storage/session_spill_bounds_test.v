// Adversarial memory-bound tests for SessionSpillVault in storage module.
// Verifies strict session count, block count, and compressed byte caps across
// multi-thousand spill operations without unbounded map growth.
module storage

import os

fn test_session_spill_vault_enforces_session_and_block_caps() {
	mut vault := new_session_spill_vault('')
	vault.max_sessions = 32
	vault.max_blocks = 48
	vault.max_block_bytes = 64 * 1024

	for i in 0 .. 1200 {
		mut blk := []u8{len: 256}
		for j in 0 .. 256 {
			blk[j] = u8((i * 31 + j * 17) & 0xff)
		}
		_ = vault.spill_session(SessionSpillInput{
			session_id:        'sess_${i}'
			model_fingerprint: 'fp_v1'
			token_ids:         [u32(i), u32(i + 1)]
			blocks:            [blk]
		}) or { panic(err) }
		assert vault.sessions.len <= 32
		assert vault.block_store.len <= 48
		assert vault.block_store_bytes <= 64 * 1024
	}
	assert vault.sessions.len == 32
	assert vault.block_store.len <= 48
	assert vault.block_store_bytes <= 64 * 1024
}

fn test_session_spill_vault_pins_active_spill_blocks() {
	mut vault := new_session_spill_vault('')
	vault.max_blocks = 4
	vault.max_block_bytes = 4096
	mut blocks := [][]u8{}
	for i in 0 .. 4 {
		mut blk := []u8{len: 64}
		for j in 0 .. 64 {
			blk[j] = u8((i * 53 + j * 11) & 0xff)
		}
		blocks << blk
	}
	rec := vault.spill_session(SessionSpillInput{
		session_id:        'pin_sess'
		model_fingerprint: 'fp_pin'
		token_ids:         [u32(1), u32(2)]
		blocks:            blocks
	}) or { panic(err) }
	assert rec.block_hashes.len == 4
	// Every block belonging to the active spill must remain present (zero mid-spill self-eviction).
	for h in rec.block_hashes {
		assert h in vault.block_store, 'block 0x${h:016x} was evicted mid-spill'
	}
	// After spill returns, pin counts must be fully released.
	assert vault.pinned_blocks.len == 0
}

fn test_session_spill_vault_rejects_oversized_and_over_max_blocks() {
	mut vault := new_session_spill_vault('')
	vault.max_blocks = 2
	vault.max_block_bytes = 128

	small_blk := [u8(1), 2, 3, 4, 5, 6, 7, 8]
	rec := vault.spill_session(SessionSpillInput{
		session_id:        'small_sess'
		model_fingerprint: 'fp_cap'
		token_ids:         [u32(1)]
		blocks:            [small_blk]
	}) or { panic(err) }
	assert vault.block_store.len == 1
	old_bytes := vault.block_store_bytes

	// Oversized block (> max_block_bytes) must fail closed without evicting existing block.
	mut big_blk := []u8{len: 512}
	for i in 0 .. big_blk.len {
		big_blk[i] = u8((i * 37 + 13) & 0xfe)
	}
	mut oversized_err := false
	_ := vault.spill_session(SessionSpillInput{
		session_id:        'big_sess'
		model_fingerprint: 'fp_cap'
		token_ids:         [u32(2)]
		blocks:            [big_blk]
	}) or {
		oversized_err = true
		SessionSpillRecord{}
	}
	assert oversized_err, 'expected oversized block to fail closed'
	assert vault.block_store.len == 1
	assert vault.block_store_bytes == old_bytes
	assert rec.block_hashes[0] in vault.block_store

	// Exceeding max_blocks with pinned blocks inside one spill must fail closed.
	mut three_blocks := [][]u8{}
	for i in 0 .. 3 {
		three_blocks << [u8(i + 10), u8(i + 20), u8(i + 30), u8(i + 40)]
	}
	mut cap_err := false
	_ := vault.spill_session(SessionSpillInput{
		session_id:        'over_blocks'
		model_fingerprint: 'fp_cap'
		token_ids:         [u32(3)]
		blocks:            three_blocks
	}) or {
		cap_err = true
		SessionSpillRecord{}
	}
	assert cap_err, 'expected max_blocks overflow with pinned blocks to fail closed'
	assert vault.block_store.len == 1, 'transactional spill failure must leave existing block_store unchanged'
	assert vault.block_store_bytes == old_bytes, 'transactional spill failure must leave block_store_bytes unchanged'
	assert rec.block_hashes[0] in vault.block_store, 'existing block must not be evicted by rejected batch'
	assert vault.pinned_blocks.len == 0
}

fn test_session_spill_vault_concurrent_spill_restore_drain() {
	mut vault := new_session_spill_vault('')
	vault.max_blocks = 128
	vault.max_block_bytes = 64 * 1024
	mut threads := []thread{}
	for w in 0 .. 4 {
		mut vptr := &vault
		threads << spawn fn [mut vptr, w] () {
			for i in 0 .. 10 {
				sid := 'conc_${w}_${i}'
				blk := [u8(w + 1), u8(i + 1), u8(w * 17 + i), u8(42)]
				_ = vptr.spill_session(SessionSpillInput{
					session_id:        sid
					model_fingerprint: 'fp_conc'
					token_ids:         [u32(w * 100 + i)]
					blocks:            [blk]
				}) or { panic(err) }
			}
			_ = vptr.auto_restore_on_boot('fp_conc') or { panic(err) }
			_ = vptr.drain_on_sigterm([
				SessionSpillInput{
					session_id:        'drain_${w}'
					model_fingerprint: 'fp_conc'
					token_ids:         [u32(w)]
					blocks:            [[u8(9), u8(w), u8(7), u8(6)]]
				},
			]) or { panic(err) }
		}()
	}
	for t in threads {
		t.wait()
	}
	assert vault.sessions.len >= 4
	assert vault.block_store.len <= vault.max_blocks
	assert vault.pinned_blocks.len == 0
}

fn test_l11a_unique_tmp_mode_0600_and_nofollow_symlink_reject() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_l11a_hardening_${os.getpid()}')
	if os.exists(tmp_dir) {
		os.rmdir_all(tmp_dir) or { panic(err) }
	}
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		if os.exists(tmp_dir) {
			os.rmdir_all(tmp_dir) or { panic(err) }
		}
	}

	// Unique PID + nonce sibling temp filenames (.pid.hex12.tmp) stay well within NAME_MAX=255.
	target_file := os.join_path(tmp_dir, 'file.bin')
	t1 := unique_temp_path(target_file)
	t2 := unique_temp_path(target_file)
	assert t1 != t2
	assert os.dir(t1) == os.dir(target_file)
	assert os.file_name(t1).starts_with('.${os.getpid()}.')
	assert t1.contains('.${os.getpid()}.')
	assert t1.ends_with('.tmp')
	assert os.file_name(t1).len <= 255
	// Trailing '/' in target_path must still produce a sibling inside the parent directory.
	t_slash := unique_temp_path(os.join_path(tmp_dir, 'nested_dir') + '/')
	assert os.dir(t_slash) == tmp_dir
	assert os.file_name(t_slash).starts_with('.${os.getpid()}.') && t_slash.ends_with('.tmp')
	t_root := unique_temp_path('///')
	assert os.dir(t_root) == '/'
	assert os.file_name(t_root).starts_with('.${os.getpid()}.') && t_root.ends_with('.tmp')

	// 250-byte target basename must succeed atomically with zero .tmp leftovers.
	long_250_name := 'a'.repeat(242) + '.q4state'
	assert long_250_name.len == 250
	long_250_path := os.join_path(tmp_dir, long_250_name)
	write_q4state_vault(long_250_path, 'fp_l', 'tool_l', 'v1', [u32(7)], [u8(1), 2, 3, 4]) or {
		panic(err)
	}
	st_250 := os.stat(long_250_path) or { panic(err) }
	assert (st_250.mode & 0o777) == 0o600
	for name in os.ls(tmp_dir) or { panic(err) } {
		assert !name.ends_with('.tmp'), 'leftover temp file after 250B target write: ${name}'
	}

	// >255-byte target basename must fail cleanly with zero .tmp leftovers.
	long_256_name := 'b'.repeat(248) + '.q4state'
	assert long_256_name.len == 256
	long_256_path := os.join_path(tmp_dir, long_256_name)
	mut too_long_err := false
	write_q4state_vault(long_256_path, 'fp_l', 'tool_l', 'v1', [u32(7)], [u8(1), 2, 3, 4]) or {
		too_long_err = true
	}
	assert too_long_err, 'expected >255-byte basename write to fail cleanly'
	for name in os.ls(tmp_dir) or { panic(err) } {
		assert !name.ends_with('.tmp'), 'leftover temp file after >255B target error: ${name}'
	}

	// Atomic q4state write must enforce 0600 permissions and leave zero .tmp files.
	q4_path := os.join_path(tmp_dir, 'state.q4state')
	write_q4state_vault(q4_path, 'fp_a', 'tool_a', 'v1', [u32(1), 2], [u8(9), 8, 7, 6]) or {
		panic(err)
	}
	st := os.stat(q4_path) or { panic(err) }
	assert (st.mode & 0o777) == 0o600, 'expected mode 0600, got 0o${st.mode & 0o777:o}'
	for name in os.ls(tmp_dir) or { panic(err) } {
		assert !name.ends_with('.tmp'), 'leftover temp file: ${name}'
	}

	// O_NOFOLLOW must reject symlink target on snapshot read.
	snap_real := os.join_path(tmp_dir, 'snap_real.odir')
	snap_link := os.join_path(tmp_dir, 'snap_link.odir')
	_ = write_o_direct_snapshot_checked(snap_real, [u8(1), 2, 3, 4]) or { panic(err) }
	os.symlink(snap_real, snap_link) or { panic(err) }
	mut sym_err := false
	_ := read_o_direct_snapshot_checked(snap_link) or {
		sym_err = true
		[]u8{}
	}
	assert sym_err, 'expected O_NOFOLLOW to reject symlink on read_o_direct_snapshot_checked'

	// O_NOFOLLOW must reject symlink WAL on new_native_memory_store.
	wal_dir := os.join_path(tmp_dir, 'wal_sym')
	os.mkdir_all(wal_dir) or { panic(err) }
	wal_real := os.join_path(tmp_dir, 'wal_real.jsonl')
	os.write_file(wal_real, '') or { panic(err) }
	os.symlink(wal_real, os.join_path(wal_dir, 'memories.jsonl')) or { panic(err) }
	mut wal_sym_err := false
	_ := new_native_memory_store(wal_dir) or {
		wal_sym_err = true
		unsafe { nil }
	}
	assert wal_sym_err, 'expected O_NOFOLLOW to reject symlink WAL'
}
