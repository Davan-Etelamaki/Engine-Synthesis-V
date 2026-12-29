// Test suite for O_DIRECT unlinked NVMe KV spill store, atomic cold session
// checkpoints, and 101-bit unaligned packed sorted index: verifies 4 KiB page
// run coalescing, whole+windowed CRC-32C, 2 GiB free-disk floor refusal,
// atomic prefix rollback with handle poisoning, mode-0600 bomb-capped ckpts,
// and two-pass atomic O(m+n) symmetric-difference merges up to 320 keys.
module storage

import math
import os
import sys

fn test_coalesce_aligned_page_runs_and_validation() {
	// Unsorted offsets with two contiguous runs: [4096..16384) (3 pages) and [32768..40960) (2 pages).
	offs := [u64(8192), u64(36864), u64(4096), u64(32768), u64(12288)]
	runs := coalesce_aligned_page_runs(offs, 4096) or {
		panic('coalesce_aligned_page_runs failed: ${err}')
	}
	assert runs.len == 2
	assert runs[0].start_offset == 4096
	assert runs[0].byte_len == 12288
	assert runs[0].page_indices == [2, 0, 4]
	assert runs[1].start_offset == 32768
	assert runs[1].byte_len == 8192
	assert runs[1].page_indices == [3, 1]

	// Reject unaligned page size, unaligned offset, and duplicate offset.
	mut bad_sz := false
	_ = coalesce_aligned_page_runs([u64(0)], 1024) or {
		bad_sz = true
		[]KvPageRun{}
	}
	assert bad_sz

	mut bad_off := false
	_ = coalesce_aligned_page_runs([u64(4096), u64(5000)], 4096) or {
		bad_off = true
		[]KvPageRun{}
	}
	assert bad_off

	mut dup_off := false
	_ = coalesce_aligned_page_runs([u64(8192), u64(8192)], 4096) or {
		dup_off = true
		[]KvPageRun{}
	}
	assert dup_off
}

fn test_unlinked_kv_spill_store_roundtrip_floor_and_poison_rollback() {
	tmp_dir := '/tmp/es_odirect_kv_spill_nms1_${os.getpid()}'
	os.mkdir_all(tmp_dir) or { panic('mkdir failed: ${err}') }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	// Free-disk floor refusal against real statvfs (request impossibly high floor).
	mut floor_refused := false
	_ = open_unlinked_kv_spill_store(UnlinkedKvSpillConfig{
		dir:            tmp_dir
		min_free_bytes: u64(1) << 62
	}) or {
		floor_refused = true
		unsafe { nil }
	}
	assert floor_refused

	// Open with 4 KiB CRC window to test multi-window CRC-32C across 10 KiB+ layers.
	mut store := open_unlinked_kv_spill_store(UnlinkedKvSpillConfig{
		dir:              tmp_dir
		min_free_bytes:   kv_spill_default_free_floor_bytes
		crc_window_bytes: 4096
	}) or { panic('open_unlinked_kv_spill_store failed: ${err}') }
	defer {
		store.close()
	}

	// Unlinked invariant: directory contains zero visible spill files.
	entries := os.ls(tmp_dir) or { panic('ls failed: ${err}') }
	assert entries.len == 0

	// Spill 3 layers spanning multiple 4 KiB CRC windows.
	mut layer0 := []u8{len: 9000}
	mut layer1 := []u8{len: 5000}
	mut layer2 := []u8{len: 4096}
	for i := 0; i < layer0.len; i++ {
		layer0[i] = u8((i * 17 + 3) & 0xff)
	}
	for i := 0; i < layer1.len; i++ {
		layer1[i] = u8((i * 31 + 11) & 0xff)
	}
	for i := 0; i < layer2.len; i++ {
		layer2[i] = u8((i * 7 + 5) & 0xff)
	}
	prefix_id := u64(0x1234_5678_9abc_def0)
	handle := store.spill_prefix_layers(prefix_id, [layer0, layer1, layer2]) or {
		panic('spill_prefix_layers failed: ${err}')
	}
	assert handle.coalesced_runs == 1
	assert handle.aligned_bytes % 4096 == 0
	assert handle.layers.len == 3
	assert handle.layers[0].window_crcs.len == 3 // ceil(9000 / 4096)
	assert handle.layers[1].window_crcs.len == 2 // ceil(5000 / 4096)
	assert !handle.poisoned

	restored := store.restore_prefix_layers(prefix_id) or {
		panic('restore_prefix_layers failed: ${err}')
	}
	assert restored.len == 3
	assert restored[0] == layer0
	assert restored[1] == layer1
	assert restored[2] == layer2

	// Inject a single-bit corruption in layer 1 on the unlinked fd (aligned write).
	pm_rc, cor_buf := sys.posix_memalign(u64(4096), u64(handle.aligned_bytes))
	assert pm_rc == 0 && cor_buf != unsafe { nil }
	defer {
		C.free(cor_buf)
	}
	nr := pread_all(store.fd, cor_buf, int(handle.aligned_bytes), handle.file_offset)
	assert nr == int(handle.aligned_bytes)
	flip_pos := handle.layers[1].rel_offset + 123
	unsafe {
		p := &u8(cor_buf) + flip_pos
		*p ^= u8(0x01)
	}
	nw := pwrite_all(store.fd, cor_buf, int(handle.aligned_bytes), handle.file_offset)
	assert nw == int(handle.aligned_bytes)

	// Restore must fail closed, return zero partial layers, and poison the handle.
	mut crc_failed := false
	_ = store.restore_prefix_layers(prefix_id) or {
		crc_failed = true
		[][]u8{}
	}
	assert crc_failed
	assert store.poisoned_count == 1
	assert store.records[prefix_id].poisoned

	// Even after restoring the flipped byte on disk, the poisoned handle stays fail-closed.
	unsafe {
		p := &u8(cor_buf) + flip_pos
		*p ^= u8(0x01)
	}
	assert pwrite_all(store.fd, cor_buf, int(handle.aligned_bytes), handle.file_offset) == int(handle.aligned_bytes)
	mut still_poisoned := false
	_ = store.restore_prefix_layers(prefix_id) or {
		still_poisoned = err.msg().contains('poisoned')
		[][]u8{}
	}
	assert still_poisoned
}

fn test_cold_session_ckpt_atomic_bf16_fp32_and_fail_closed_checks() {
	tmp_dir := '/tmp/es_cold_ckpt_nms1_${os.getpid()}'
	os.mkdir_all(tmp_dir) or { panic('mkdir failed: ${err}') }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	tokens := [u32(101), 202, 303, 404]
	// 2 layers * 2 kv_heads * 4 head_dim * 4 seq_len = 64 floats
	mut vals := []f32{len: 64}
	for i := 0; i < vals.len; i++ {
		vals[i] = f32((i % 9) - 4) * f32(0.25)
	}
	fp32_spec := ColdSessionCkptSpec{
		model_fp:         'model-fp-v1'
		session_id:       'sess-alpha'
		num_layers:       2
		num_kv_heads:     2
		head_dim:         4
		seq_len:          4
		rope_layout:      .yarn_neox
		flags:            0
		max_decode_count: 1024
	}
	fp32_path := os.join_path(tmp_dir, 'alpha_fp32.ckpt')
	fp32_meta := write_cold_session_ckpt_atomic(fp32_path, fp32_spec, tokens, vals) or {
		panic('write fp32 ckpt failed: ${err}')
	}
	assert fp32_meta.payload_bytes == 64 * 4
	assert !os.exists('${fp32_path}.tmp.${os.getpid()}')
	st := os.stat(fp32_path) or { panic('stat failed: ${err}') }
	assert (st.mode & 0o777) == 0o600

	loaded_fp32 := read_cold_session_ckpt_verified(fp32_path, fp32_spec) or {
		panic('read fp32 ckpt failed: ${err}')
	}
	assert loaded_fp32.token_ids == tokens
	assert loaded_fp32.kv_values == vals
	assert loaded_fp32.meta.spec.rope_layout == .yarn_neox

	// BF16 gist compression cuts payload in half with exact roundtrip for dyadic values.
	bf16_spec := ColdSessionCkptSpec{
		model_fp:         'model-fp-v1'
		session_id:       'sess-alpha'
		num_layers:       2
		num_kv_heads:     2
		head_dim:         4
		seq_len:          4
		rope_layout:      .yarn_neox
		flags:            cold_ckpt_flag_bf16_gist
		max_decode_count: 1024
	}
	bf16_path := os.join_path(tmp_dir, 'alpha_bf16.ckpt')
	bf16_meta := write_cold_session_ckpt_atomic(bf16_path, bf16_spec, tokens, vals) or {
		panic('write bf16 ckpt failed: ${err}')
	}
	assert bf16_meta.payload_bytes == 64 * 2
	assert bf16_meta.payload_bytes * 2 == fp32_meta.payload_bytes

	loaded_bf16 := read_cold_session_ckpt_verified(bf16_path, bf16_spec) or {
		panic('read bf16 ckpt failed: ${err}')
	}
	assert loaded_bf16.kv_values.len == vals.len
	for i := 0; i < vals.len; i++ {
		assert math.abs(f64(loaded_bf16.kv_values[i] - vals[i])) < 1e-6
	}

	// Fail-closed: RoPE layout mismatch.
	mut rope_err := false
	_ = read_cold_session_ckpt_verified(bf16_path, ColdSessionCkptSpec{
		...bf16_spec
		rope_layout: .interleaved
	}) or {
		rope_err = true
		ColdSessionCkptData{}
	}
	assert rope_err

	// Fail-closed: shape mismatch.
	mut shape_err := false
	_ = read_cold_session_ckpt_verified(bf16_path, ColdSessionCkptSpec{
		...bf16_spec
		head_dim: 8
	}) or {
		shape_err = true
		ColdSessionCkptData{}
	}
	assert shape_err

	// Fail-closed: max_decode_count bomb cap.
	mut bomb_err := false
	_ = read_cold_session_ckpt_verified(bf16_path, ColdSessionCkptSpec{
		...bf16_spec
		max_decode_count: 32
	}) or {
		bomb_err = true
		ColdSessionCkptData{}
	}
	assert bomb_err

	// Fail-closed: payload bit-flip caught by CRC.
	mut raw := os.read_bytes(bf16_path) or { panic('read_bytes failed: ${err}') }
	raw[raw.len - 1] ^= u8(0x80)
	os.write_file_array(bf16_path, raw) or { panic('write tampered failed: ${err}') }
	mut crc_err := false
	_ = read_cold_session_ckpt_verified(bf16_path, bf16_spec) or {
		crc_err = true
		ColdSessionCkptData{}
	}
	assert crc_err

	// Fail-closed: bad magic.
	raw[0] = `X`
	os.write_file_array(bf16_path, raw) or { panic('write bad magic failed: ${err}') }
	mut magic_err := false
	_ = read_cold_session_ckpt_verified(bf16_path, bf16_spec) or {
		magic_err = true
		ColdSessionCkptData{}
	}
	assert magic_err
}

fn test_packed_sorted_index101_bit_boundaries_rank_and_atomic_symdiff() {
	mut idx := PackedSortedIndex101{}
	assert idx.buf.len == packed_index101_buf_bytes
	assert idx.buf.len == 4048

	// Build 320 sorted keys covering all 8 unaligned bit-shift positions and 50-bit extremes.
	mut all_keys := []PackedKey101{cap: packed_index101_max_keys}
	for i := 0; i < packed_index101_max_keys; i++ {
		off := if i == packed_index101_max_keys - 1 {
			packed_key101_max_50bit
		} else {
			(u64(i) << 40) | u64(i * 131)
		}
		bank := if i % 2 == 0 {
			packed_key101_max_50bit - u64(i)
		} else {
			u64(i) * u64(0x1_0000_0001)
		}
		all_keys << PackedKey101{
			offset: off
			bank:   bank & packed_key101_max_50bit
			side:   u8(i & 1)
		}
	}

	// Insert first 319 keys atomically.
	n1 := idx.apply_symdiff_atomic(all_keys[0..319]) or {
		panic('initial 319-key symdiff failed: ${err}')
	}
	assert n1 == 319
	assert idx.len == 319

	// Verify exact unpack and O(log N) rank_before across all 319 slots.
	for i := 0; i < 319; i++ {
		got := idx.get(i) or { panic('get(${i}) failed: ${err}') }
		assert got == all_keys[i]
		assert idx.rank_before(all_keys[i]) == i
	}
	assert idx.rank_before(all_keys[319]) == 319

	// Insert slot 319 (fills capacity 320, exercising tail slack at bytes 4027..4042).
	n2 := idx.apply_symdiff_atomic([all_keys[319]]) or {
		panic('320th key symdiff failed: ${err}')
	}
	assert n2 == 320
	last := idx.get(319) or { panic('get(319) failed: ${err}') }
	assert last == all_keys[319]

	// Snapshot entire buffer to prove two-pass validation mutates ZERO bytes on error.
	snap_buf := idx.buf
	snap_len := idx.len

	// 1. Capacity overflow (> 320 keys) must fail with zero mutation.
	extra := PackedKey101{
		offset: 77
		bank:   99
		side:   1
	}
	mut cap_err := false
	_ = idx.apply_symdiff_atomic([extra]) or {
		cap_err = true
		-1
	}
	assert cap_err
	assert idx.len == snap_len
	assert idx.buf == snap_buf

	// 2. Unsorted delta must fail with zero mutation.
	mut order_err := false
	_ = idx.apply_symdiff_atomic([all_keys[10], all_keys[5]]) or {
		order_err = true
		-1
	}
	assert order_err
	assert idx.buf == snap_buf

	// 3. Duplicate key in delta must fail with zero mutation.
	mut dup_err := false
	_ = idx.apply_symdiff_atomic([all_keys[5], all_keys[5]]) or {
		dup_err = true
		-1
	}
	assert dup_err
	assert idx.buf == snap_buf

	// 4. Out-of-range 51-bit offset must fail with zero mutation.
	mut range_err := false
	_ = idx.apply_symdiff_atomic([PackedKey101{
		offset: u64(1) << 50
		bank:   0
		side:   0
	}]) or {
		range_err = true
		-1
	}
	assert range_err
	assert idx.buf == snap_buf

	// 5. Simultaneous remove (all_keys[1]) + insert (extra) keeps len == 320 and succeeds!
	// extra.offset=77 sits between all_keys[0] (offset=0) and all_keys[1] (offset=1<<40).
	n3 := idx.apply_symdiff_atomic([extra, all_keys[1]]) or {
		panic('swap symdiff at 320 capacity failed: ${err}')
	}
	assert n3 == 320
	k1 := idx.get(1) or { panic('get(1) failed: ${err}') }
	assert k1 == extra
	assert idx.rank_before(extra) == 1

	// 6. Symmetric difference with itself cancels out to empty set.
	mut full_cur := []PackedKey101{cap: idx.len}
	for i := 0; i < idx.len; i++ {
		full_cur << idx.get(i) or { panic('get(${i}) failed: ${err}') }
	}
	n4 := idx.apply_symdiff_atomic(full_cur) or {
		panic('self-cancel symdiff failed: ${err}')
	}
	assert n4 == 0
	assert idx.len == 0
}

fn test_session_spill_vault_wired_odirect_ckpt_and_packed_index() {
	tmp_dir := '/tmp/es_vault_nms1_${os.getpid()}'
	os.mkdir_all(tmp_dir) or { panic('mkdir failed: ${err}') }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut vault := new_session_spill_vault(tmp_dir)
	// 16 floats across 2 tokens => head_dim == 8 (!= 1), proving boot restore reads stored head_dim.
	vals := [
		f32(1.0),
		-2.5,
		3.25,
		0.5,
		-1.5,
		2.0,
		0.25,
		-0.75,
		4.0,
		-3.0,
		1.25,
		-0.5,
		0.75,
		2.5,
		-1.25,
		3.0,
	]
	mut f32_raw := []u8{len: vals.len * 4}
	unsafe {
		C.memcpy(f32_raw.data, vals.data, u64(f32_raw.len))
	}
	rec_ckpt := vault.spill_session(SessionSpillInput{
		session_id:        'sess_cold_alpha'
		model_fingerprint: 'fp-wired'
		token_ids:         [u32(10), 20]
		blocks:            [f32_raw]
		format:            .cold_ckpt
		has_format:        true
	}) or { panic('spill .cold_ckpt failed: ${err}') }
	assert rec_ckpt.format == .cold_ckpt
	assert os.is_file(os.join_path(tmp_dir, 'sess_cold_alpha.ckpt'))
	assert vault.packed_index.len >= 1

	// Re-spilling the same block must hit packed_index via rank_before dedup.
	rec_bf16 := vault.spill_session(SessionSpillInput{
		session_id:        'sess_bf16_beta'
		model_fingerprint: 'fp-wired'
		token_ids:         [u32(10), 20]
		blocks:            [f32_raw]
		format:            .bf16_kv
		has_format:        true
	}) or { panic('spill .bf16_kv failed: ${err}') }
	assert rec_bf16.format == .bf16_kv
	assert rec_bf16.dedup_hits == 1
	assert vault.packed_index_hits >= 1
	assert os.is_file(os.join_path(tmp_dir, 'sess_bf16_beta.bf16kv'))

	rec_odir := vault.spill_session(SessionSpillInput{
		session_id:        'sess_odir_gamma'
		model_fingerprint: 'fp-wired'
		token_ids:         [u32(7), 8]
		blocks:            [[]u8{len: 4096, init: u8(0x5a)}, []u8{len: 4096, init: u8(0xa5)}]
		format:            .odirect_ephemeral
		has_format:        true
	}) or { panic('spill .odirect_ephemeral failed: ${err}') }
	assert rec_odir.format == .odirect_ephemeral
	assert vault.coalesced_io_runs >= 1

	restored := vault.auto_restore_on_boot('fp-wired') or {
		panic('auto_restore_on_boot failed: ${err}')
	}
	assert restored.len == 3

	// Fresh vault simulating process restart: must restore both .ckpt (head_dim=8) and .bf16kv from disk.
	mut fresh_vault := new_session_spill_vault(tmp_dir)
	disk_restored := fresh_vault.auto_restore_on_boot('fp-wired') or {
		panic('fresh auto_restore_on_boot failed: ${err}')
	}
	assert disk_restored.len == 2
	mut saw_ckpt := false
	mut saw_bf16 := false
	for r in disk_restored {
		if r.session_id == 'sess_cold_alpha' {
			assert r.format == .cold_ckpt
			assert r.token_ids == [u32(10), 20]
			assert r.reconstructed.len == 1 && r.reconstructed[0] == f32_raw
			saw_ckpt = true
		} else if r.session_id == 'sess_bf16_beta' {
			assert r.format == .bf16_kv
			assert r.reconstructed.len == 1 && r.reconstructed[0] == f32_raw
			saw_bf16 = true
		}
	}
	assert saw_ckpt && saw_bf16
	assert fresh_vault.packed_index.len >= 1

	drained := vault.drain_on_sigterm([]) or { panic('drain_on_sigterm failed: ${err}') }
	assert drained == 0
	assert vault.ephemeral_spill == unsafe { nil }
}
