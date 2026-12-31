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

fn test_session_spill_vault_sweep_compacts_block_order() {
	mut vault := new_session_spill_vault('')
	vault.max_sessions = 64
	vault.max_blocks = 512
	vault.max_block_bytes = 256 * 1024
	// Keep resident_bytes above high_water_bytes with a pinned sentinel so every
	// spill_session drives residency.sweep_pressure() -> evict_block_locked().
	vault.residency = new_parkable_residency_machine(ResidencyPolicy{
		high_water_bytes: 1024
		low_water_bytes:  256
		max_parked_bytes: 2048
		hysteresis_ticks: 0
		restore_cooldown: 0
	})
	vault.residency.register_resident(u64(0xdeadbeef), 2048, 0) or { panic(err) }
	vault.residency.pin(u64(0xdeadbeef)) or { panic(err) }

	for i in 0 .. 450 {
		mut blk := []u8{len: 256}
		for j in 0 .. 256 {
			blk[j] = u8(((i * 97 + j * 41) ^ (i >> 1)) & 0xfe)
		}
		_ = vault.spill_session(SessionSpillInput{
			session_id:        'sw_${i}'
			model_fingerprint: 'fp_sw'
			token_ids:         [u32(i)]
			blocks:            [blk]
		}) or { panic(err) }
		assert vault.block_order.len <= 2 * vault.max_blocks + 64
		assert vault.block_order.len <= vault.block_store.len * 2 + 64
	}
	assert vault.block_store.len < 64, 'expected sweep_pressure to evict old blocks, got ${vault.block_store.len}'
	assert vault.block_order.len < 200, 'expected block_order compaction, got ${vault.block_order.len}'
}

fn test_session_spill_vault_auto_restore_enforces_caps() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_spill_boot_caps_${os.getpid()}')
	if os.exists(tmp_dir) {
		os.rmdir_all(tmp_dir) or { panic(err) }
	}
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		if os.exists(tmp_dir) {
			os.rmdir_all(tmp_dir) or { panic(err) }
		}
	}
	mut valid_files := []string{}
	// 1. Valid, oversized, and corrupt .q4state
	for i in 0 .. 2 {
		mut blk := []u8{len: 32}
		for j in 0 .. 32 {
			blk[j] = u8((i * 29 + j * 7 + 3) & 0xfe)
		}
		p := os.join_path(tmp_dir, 'q4_${i}.q4state')
		write_q4state_vault(p, 'fp_boot', '', 'v1', [u32(i)], blk) or { panic(err) }
		valid_files << p
	}
	mut huge := []u8{len: 512}
	for j in 0 .. 512 {
		huge[j] = u8((j * 53 + 11) & 0xfe)
	}
	write_q4state_vault(os.join_path(tmp_dir, 'q4_huge.q4state'), 'fp_boot', '', 'v1', [u32(99)],
		huge) or { panic(err) }
	os.write_bytes(os.join_path(tmp_dir, 'q4_bad.q4state'), [u8(1), 2, 3, 4, 5, 6, 7, 8, 9]) or {
		panic(err)
	}
	// 2. Valid, oversized, and corrupt .bf16kv
	mut small_f32 := []f32{len: 8, init: f32(index) * f32(0.5) + f32(1.0)}
	mut big_f32 := []f32{len: 128, init: f32(index) * f32(0.125) + f32(3.0)}
	for i in 0 .. 2 {
		mut vals := small_f32.clone()
		vals[0] = f32(i + 1) * f32(1.25)
		p := os.join_path(tmp_dir, 'bf_${i}.bf16kv')
		_ = write_bf16_kv_spill_atomic(p, 'fp_boot', 'bf_${i}', 1, vals.len, vals) or { panic(err) }
		valid_files << p
	}
	_ = write_bf16_kv_spill_atomic(os.join_path(tmp_dir, 'bf_huge.bf16kv'), 'fp_boot', 'bf_huge',
		1, big_f32.len, big_f32) or { panic(err) }
	os.write_bytes(os.join_path(tmp_dir, 'bf_bad.bf16kv'), [u8(0xff), 0xee, 0xdd, 0xcc]) or {
		panic(err)
	}
	// 3. Valid, oversized, and corrupt .ckpt
	for i in 0 .. 2 {
		mut vals := small_f32.clone()
		vals[0] = f32(i + 5) * f32(0.75)
		p := os.join_path(tmp_dir, 'ck_${i}.ckpt')
		_ = write_cold_session_ckpt_atomic(p, ColdSessionCkptSpec{
			model_fp:     'fp_boot'
			session_id:   'ck_${i}'
			num_layers:   1
			num_kv_heads: 1
			head_dim:     u32(vals.len)
			seq_len:      1
			rope_layout:  .neox
			flags:        cold_ckpt_flag_bf16_gist
		}, [u32(i + 10)], vals) or { panic(err) }
		valid_files << p
	}
	_ = write_cold_session_ckpt_atomic(os.join_path(tmp_dir, 'ck_huge.ckpt'), ColdSessionCkptSpec{
		model_fp:     'fp_boot'
		session_id:   'ck_huge'
		num_layers:   1
		num_kv_heads: 1
		head_dim:     u32(big_f32.len)
		seq_len:      1
		rope_layout:  .neox
		flags:        cold_ckpt_flag_bf16_gist
	}, [u32(77)], big_f32) or { panic(err) }
	os.write_bytes(os.join_path(tmp_dir, 'ck_bad.ckpt'), [u8(9), 8, 7, 6, 5]) or { panic(err) }
	// 4. Valid, oversized, and corrupt .cdc
	cdc_cfg := CdcChunkConfig{
		min_bytes:              64 * 1024
		avg_bytes:              256 * 1024
		max_bytes:              1024 * 1024
		max_decompressed_bytes: 64 * 1024 * 1024
	}
	cdc_ok_p := os.join_path(tmp_dir, 'cd_0.cdc')
	_ = write_cdc_archive_atomic(cdc_ok_p, [
		CdcArchiveEntry{ name: 'cd_0/model_fp', group: 'cd_0', data: 'fp_boot'.bytes() },
		CdcArchiveEntry{
			name:  'cd_0/blk_0000'
			group: 'cd_0'
			data:  [u8(3), 5, 7, 9, 11, 13, 15, 17]
		},
	], cdc_cfg) or { panic(err) }
	valid_files << cdc_ok_p
	_ = write_cdc_archive_atomic(os.join_path(tmp_dir, 'cd_huge.cdc'), [
		CdcArchiveEntry{ name: 'cd_huge/model_fp', group: 'cd_huge', data: 'fp_boot'.bytes() },
		CdcArchiveEntry{ name: 'cd_huge/blk_0000', group: 'cd_huge', data: huge },
	], cdc_cfg) or { panic(err) }
	os.write_bytes(os.join_path(tmp_dir, 'cd_bad.cdc'), [u8(0xaa), 0xbb, 0xcc]) or { panic(err) }

	mut vault := new_session_spill_vault(tmp_dir)
	vault.max_sessions = 3
	vault.max_blocks = 4
	vault.max_block_bytes = 256
	restored := vault.auto_restore_on_boot('fp_boot') or { panic(err) }
	assert restored.len == 3, 'expected out capped at max_sessions=3, got ${restored.len}'
	assert vault.sessions.len == 3
	assert vault.block_store.len <= 4
	assert vault.block_store_bytes <= 256
	assert vault.block_order.len <= vault.block_store.len * 2 + 64
	for bad_sid in ['q4_huge', 'q4_bad', 'bf_huge', 'bf_bad', 'ck_huge', 'ck_bad', 'cd_huge', 'cd_bad'] {
		assert bad_sid !in vault.sessions, '${bad_sid} should not be restored'
	}
	// Boot restore must never unlink valid cold files evicted from in-memory map.
	for p in valid_files {
		assert os.is_file(p), 'boot restore deleted valid cold file ${p}'
	}
}

fn test_session_spill_vault_tx_rollback_fifo_and_packed_refcounts() {
	mut vault := new_session_spill_vault('')
	vault.max_sessions = 16
	vault.max_blocks = 4
	vault.max_block_bytes = 256
	make_blk := fn (seed int, n int) []u8 {
		mut out := []u8{len: n}
		for i in 0 .. n {
			out[i] = u8(((seed * 67 + i * 19) ^ ((seed >> 5) * 31 + i)) & 0xfe)
		}
		if n >= 2 {
			out[0] = u8(seed & 0xff)
			out[1] = u8((seed >> 8) & 0xff)
		}
		return out
	}
	// Seed 2 blocks then fail a multi-block batch (1 valid + 1 oversized); verify zero state drift.
	b0 := make_blk(1, 24)
	b1 := make_blk(2, 24)
	rec0 := vault.spill_session(SessionSpillInput{
		session_id:        's0'
		model_fingerprint: 'fp_tx'
		blocks:            [b0, b1]
	}) or { panic(err) }
	snap_len := vault.block_store.len
	snap_bytes := vault.block_store_bytes
	snap_order := vault.block_order.clone()
	snap_dedup := vault.dedup_saved
	snap_hits := vault.packed_index_hits
	snap_pk_len := vault.packed_index.len

	mut fail_batch := false
	_ := vault.spill_session(SessionSpillInput{
		session_id:        's_fail'
		model_fingerprint: 'fp_tx'
		blocks:            [b0, make_blk(3, 24), make_blk(4, 300)]
	}) or {
		fail_batch = true
		SessionSpillRecord{}
	}
	assert fail_batch
	assert vault.block_store.len == snap_len && vault.block_store_bytes == snap_bytes
	assert vault.block_order == snap_order && vault.dedup_saved == snap_dedup
	assert vault.packed_index_hits == snap_hits && vault.packed_index.len == snap_pk_len
	assert vault.pinned_blocks.len == 0

	// Pinning existing b0 + batch exceeding max_blocks fails closed without evicting b0 or b1.
	vault.pinned_blocks[rec0.block_hashes[0]] = 1
	mut fail_pin := false
	_ := vault.spill_session(SessionSpillInput{
		session_id:        's_pin_over'
		model_fingerprint: 'fp_tx'
		blocks:            [make_blk(10, 24), make_blk(11, 24), make_blk(12, 24), make_blk(13, 24)]
	}) or {
		fail_pin = true
		SessionSpillRecord{}
	}
	assert fail_pin
	assert rec0.block_hashes[0] in vault.block_store && rec0.block_hashes[1] in vault.block_store
	assert vault.block_store_bytes == snap_bytes && vault.dedup_saved == snap_dedup
	vault.pinned_blocks.delete(rec0.block_hashes[0])

	// FIFO preservation across enforce_block_caps() when oldest entry h0 is pinned.
	rec1 := vault.spill_session(SessionSpillInput{
		session_id:        's1'
		model_fingerprint: 'fp_tx'
		blocks:            [make_blk(20, 24), make_blk(21, 24)]
	}) or { panic(err) }
	h0, h1 := rec0.block_hashes[0], rec0.block_hashes[1]
	h2, h3 := rec1.block_hashes[0], rec1.block_hashes[1]
	vault.pinned_blocks[h0] = 1
	rec2 := vault.spill_session(SessionSpillInput{
		session_id:        's2'
		model_fingerprint: 'fp_tx'
		blocks:            [make_blk(22, 24)]
	}) or { panic(err) }
	h4 := rec2.block_hashes[0]
	vault.pinned_blocks.delete(h0)
	assert h0 in vault.block_store && h1 !in vault.block_store
	assert vault.block_order == [h0, h2, h3, h4]

	// Exact [N0, X] self-eviction guard with max_blocks == 2: Y must be evicted, never X.
	mut pair_vault := new_session_spill_vault('')
	pair_vault.max_sessions = 8
	pair_vault.max_blocks = 2
	pair_vault.max_block_bytes = 256
	blk_y := make_blk(501, 24)
	blk_x := make_blk(502, 24)
	blk_n0 := make_blk(503, 24)
	seed_pair := pair_vault.spill_session(SessionSpillInput{
		session_id:        'pair_seed'
		model_fingerprint: 'fp_pair'
		blocks:            [blk_x, blk_y]
	}) or { panic(err) }
	pair_rec := pair_vault.spill_session(SessionSpillInput{
		session_id:        'pair_next'
		model_fingerprint: 'fp_pair'
		blocks:            [blk_n0, blk_x]
	}) or { panic(err) }
	assert pair_vault.block_store.len == 2
	assert seed_pair.block_hashes[0] in pair_vault.block_store
	assert seed_pair.block_hashes[1] !in pair_vault.block_store
	assert pair_rec.block_hashes[0] in pair_vault.block_store
	assert pair_rec.block_hashes[1] == seed_pair.block_hashes[0]
	assert pair_vault.pinned_blocks.len == 0

	// Beyond packed_index101_max_keys (320): non-authoritative packed filter must never false-fail.
	mut big_vault := new_session_spill_vault('')
	big_vault.max_sessions = 400
	big_vault.max_blocks = 400
	big_vault.max_block_bytes = 256 * 1024
	for i in 0 .. 360 {
		_ = big_vault.spill_session(SessionSpillInput{
			session_id:        'pk_${i}'
			model_fingerprint: 'fp_pk'
			blocks:            [make_blk(1000 + i, 32)]
		}) or { panic('spill pk_${i} failed: ${err}') }
	}
	assert big_vault.block_store.len == 360
	assert big_vault.packed_index.len <= packed_index101_max_keys
	k1 := make_spill_packed_key(u64(0x12345), 64)
	k2 := make_spill_packed_key(u64(0x12345) | (u64(1) << 50), 64)
	assert k1.side != k2.side
}

fn test_disk_tier_prefetch_sparse_pages_bounded_chunks_and_caps() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_prefetch_bounded_${os.getpid()}')
	if os.exists(tmp_dir) {
		os.rmdir_all(tmp_dir) or { panic(err) }
	}
	os.mkdir_all(tmp_dir) or { panic(err) }
	mut dt := new_disk_tier(tmp_dir, 64)
	defer {
		dt.close_all()
		if os.exists(tmp_dir) {
			os.rmdir_all(tmp_dir) or {}
		}
	}
	// Write 5 real 1024-byte pages (5120 B total).
	hashes := [u64(0x101), u64(0x102), u64(0x103), u64(0x104), u64(0x105)]
	for i, h in hashes {
		mut data := []u8{len: 1024}
		for j in 0 .. data.len {
			data[j] = u8(((i + 1) * 37 + j * 13) & 0xff)
		}
		dt.put_page(h, data) or { panic(err) }
	}
	// Empty hashes and zero caps return (0, 0) without altering stats.
	w0, c0 := dt.prefetch_sparse_pages_bounded([]u64{}, 2048, 4096)
	w1, c1 := dt.prefetch_sparse_pages_bounded(hashes, 0, 4096)
	w2, c2 := dt.prefetch_sparse_pages_bounded(hashes, 2048, 0)
	assert w0 == 0 && c0 == 0 && w1 == 0 && c1 == 0 && w2 == 0 && c2 == 0
	assert dt.echo_stats.requested == 0 && dt.echo_stats.resident == 0 && dt.echo_stats.misses == 0

	// Cap at 3072 B with 2048 B chunks: 1 missing + deduped h0 + 3 pages fit across 2 chunks; stops before h3.
	missing_h := u64(0xdead)
	w_cap, c_cap := dt.prefetch_sparse_pages_bounded([missing_h, hashes[0], hashes[0], hashes[1],
		hashes[2], hashes[3], hashes[4]], 2048, 3072)
	assert w_cap == 3 && c_cap == 2
	assert dt.echo_stats.requested == 4
	assert dt.echo_stats.resident == 3
	assert dt.echo_stats.misses == 1

	// Multi-chunk prefetch reads all 5 pages accurately across 3 chunks when chunk_bytes (2048) < total (5120) <= max (8192).
	w_all, c_all := dt.prefetch_sparse_pages_bounded(hashes, 2048, 8192)
	assert w_all == 5 && c_all == 3
	assert dt.echo_stats.requested == 9
	assert dt.echo_stats.resident == 8
	assert dt.echo_stats.misses == 1

	// Oversize page (> eff_chunk, both <= max and > max) is skipped as miss while smaller pages still warm.
	h_small := u64(0x201)
	dt.put_page(h_small, []u8{len: 256, init: u8(0x5a)}) or { panic(err) }
	w_ov1, c_ov1 := dt.prefetch_sparse_pages_bounded([hashes[0], h_small], 512, 2048)
	assert w_ov1 == 1 && c_ov1 == 1
	assert dt.echo_stats.requested == 11 && dt.echo_stats.resident == 9 && dt.echo_stats.misses == 2
	w_ov2, c_ov2 := dt.prefetch_sparse_pages_bounded([hashes[0], h_small], 512, 512)
	assert w_ov2 == 1 && c_ov2 == 1
	assert dt.echo_stats.requested == 13 && dt.echo_stats.resident == 10 && dt.echo_stats.misses == 3

	// Zero-length page_index entry must never count as resident/warmed.
	h_zero := u64(0x301)
	dt.mu.@lock()
	dt.page_index[h_zero] = PageLoc{ seg_id: 0, offset: 0, length: 0 }
	dt.mu.unlock()
	w_z, c_z := dt.prefetch_sparse_pages_bounded([h_zero, h_small], 512, 2048)
	assert w_z == 1 && c_z == 1
	assert dt.echo_stats.requested == 15 && dt.echo_stats.resident == 11 && dt.echo_stats.misses == 4

	// Corrupt/CRC-failed page counts as miss and must not warm or bump last_access.
	h_bad := u64(0x401)
	dt.put_page(h_bad, []u8{len: 256, init: u8(0x7c)}) or { panic(err) }
	dt.mu.@lock()
	bad_loc := dt.page_index[h_bad] or { panic('missing h_bad') }
	prev_bad_la := bad_loc.last_access
	dt.page_index[h_bad] = PageLoc{
		...bad_loc
		crc32:   bad_loc.crc32 ^ u32(0xffffffff)
		has_crc: true
	}
	dt.mu.unlock()
	w_bad, c_bad := dt.prefetch_sparse_pages_bounded([h_bad], 2048, 2048)
	assert w_bad == 0 && c_bad == 1
	assert dt.echo_stats.requested == 16 && dt.echo_stats.resident == 11 && dt.echo_stats.misses == 5
	dt.mu.@lock()
	after_bad_loc := dt.page_index[h_bad] or { panic('missing h_bad after prefetch') }
	dt.mu.unlock()
	assert after_bad_loc.last_access == prev_bad_la

	// Direct O_DIRECT prefetch_budget_bytes checks (2x 4 KiB-aligned + overflow guard).
	assert (prefetch_budget_bytes(100, true) or { panic('100 failed') }) == u64(8192)
	assert (prefetch_budget_bytes(4096, true) or { panic('4096 failed') }) == u64(8192)
	assert (prefetch_budget_bytes(4097, true) or { panic('4097 failed') }) == u64(16384)
	if _ := prefetch_budget_bytes(~u64(0) / 2, true) {
		assert false, 'expected overflow guard for ~u64(0) / 2'
	}

	// read_pages_batch_uring enforces per-slot max_lens without bumping last_access.
	dt.mu.@lock()
	small_loc_before := dt.page_index[h_small] or { panic('missing h_small') }
	prev_small_la := small_loc_before.last_access
	prev_misses := dt.misses
	dt.mu.unlock()
	out_cap, _ := dt.read_pages_batch_uring([h_small], [u64(100)])
	assert out_cap.len == 1 && out_cap[0].len == 0
	dt.mu.@lock()
	small_loc_after := dt.page_index[h_small] or { panic('missing h_small after cap') }
	misses_after := dt.misses
	dt.mu.unlock()
	assert misses_after == prev_misses + 1
	assert small_loc_after.last_access == prev_small_la

	// Default bounded entrypoint warms 2 valid pages + counts missing hash cleanly.
	w_def := dt.prefetch_sparse_pages([hashes[0], u64(0xbeef), hashes[4]])
	assert w_def == 2
	assert dt.echo_stats.requested == 19
	assert dt.echo_stats.resident == 13
	assert dt.echo_stats.misses == 6
}
