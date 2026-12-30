// Scope: Rolling CDC chunking, SHA-256 deduplication, name-grouped compressed
// pack archives, dry-run ArchiveMeter parity, and bomb-cap/tamper rejection.
module storage

import compress.zlib
import os
import sys

fn C.dup(oldfd int) int
fn C.dup2(oldfd int, newfd int) int

fn make_deterministic_bytes(length int, seed u32) []u8 {
	mut out := []u8{len: length}
	mut x := seed ^ u32(0x6d2b79f5)
	for i := 0; i < length; i++ {
		x ^= x << 13
		x ^= x >> 17
		x ^= x << 5
		out[i] = u8(x & u32(0xff))
	}
	return out
}

fn test_cdc_archive_roundtrip_shift_invariance_and_meter_parity() {
	dir := os.join_path(os.temp_dir(), 'es_cdc_archive_test_${os.getpid()}')
	os.rmdir_all(dir) or { eprintln('cleanup warning: ${err}') }
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or { eprintln('cleanup warning: ${err}') }
	}

	cfg := CdcChunkConfig{
		min_bytes:              4096
		avg_bytes:              16384
		max_bytes:              65536
		max_decompressed_bytes: 8 * 1024 * 1024
	}
	base := make_deterministic_bytes(192 * 1024, 17)
	// Insert 73 bytes at the front: rolling CDC must resynchronize and dedup most trailing chunks.
	mut shifted := []u8{cap: 73 + base.len}
	shifted << make_deterministic_bytes(73, 999)
	shifted << base

	entries := [
		CdcArchiveEntry{
			name: 'models/base.bin'
			data: base
		},
		CdcArchiveEntry{
			name: 'models/shifted.bin'
			data: shifted
		},
		CdcArchiveEntry{
			name: 'meta/empty.bin'
			data: []u8{}
		},
		CdcArchiveEntry{
			name: 'meta/small.txt'
			data: 'small-metadata-record'.bytes()
		},
	]

	// Dry-run ArchiveMeter must touch zero files on disk.
	meter_dir := os.join_path(dir, 'dry')
	os.mkdir_all(meter_dir) or { panic(err) }
	mut meter := new_archive_meter(cfg) or { panic(err) }
	for e in entries {
		meter.add(e) or { panic(err) }
	}
	est := meter.estimate() or { panic(err) }
	assert (os.ls(meter_dir) or { panic(err) }).len == 0
	assert est.entry_count == 4
	assert est.pack_count == 2
	assert est.dedup_chunks > 0
	assert est.dedup_saved_bytes > u64(64 * 1024)

	// Write archive and confirm exact parity with ArchiveMeter estimate.
	arch_path := os.join_path(dir, 'bundle.cdc')
	stats := write_cdc_archive_atomic(arch_path, entries, cfg) or { panic(err) }
	assert stats.entry_count == est.entry_count
	assert stats.pack_count == est.pack_count
	assert stats.total_chunks == est.total_chunks
	assert stats.unique_chunks == est.unique_chunks
	assert stats.dedup_chunks == est.dedup_chunks
	assert stats.raw_bytes == est.raw_bytes
	assert stats.dedup_saved == est.dedup_saved_bytes
	assert stats.packed_bytes == est.estimated_packed_bytes

	st := os.stat(arch_path) or { panic(err) }
	assert (st.mode & 0o777) == 0o600

	arch := read_cdc_archive_verified(arch_path, cfg) or { panic(err) }
	assert (arch.extract_entry('models/base.bin') or { panic(err) }) == base
	assert (arch.extract_entry('models/shifted.bin') or { panic(err) }) == shifted
	assert (arch.extract_entry('meta/empty.bin') or { panic(err) }).len == 0
	assert (arch.extract_entry('meta/small.txt') or { panic(err) }) == 'small-metadata-record'.bytes()

	// Bomb cap failure when max_decompressed_bytes is below pack size.
	mut bomb_err := false
	_ = read_cdc_archive_verified(arch_path, CdcChunkConfig{
		min_bytes:              4096
		avg_bytes:              16384
		max_bytes:              65536
		max_decompressed_bytes: 1024
	}) or {
		bomb_err = err.msg().contains('bomb cap')
		CdcArchive{}
	}
	assert bomb_err

	// Direct streaming decompression bomb-cap sabotage (bypasses archive header check).
	highly_compressible := []u8{len: 64 * 1024, init: u8(0x41)}
	bomb_comp := zlib.compress(highly_compressible) or { panic(err) }
	mut cb_bomb_err := false
	_ = zlib_decompress_bounded(bomb_comp, 4096) or {
		cb_bomb_err = err.msg().contains('bomb cap')
		[]u8{}
	}
	assert cb_bomb_err

	// Symlink read refusal and invalid entry name / config checks.
	sym_path := os.join_path(dir, 'sym.cdc')
	os.symlink(arch_path, sym_path) or { panic(err) }
	mut sym_err := false
	_ = read_cdc_archive_verified(sym_path, cfg) or {
		sym_err = true
		CdcArchive{}
	}
	assert sym_err

	mut trav_err := false
	_ = write_cdc_archive_atomic(os.join_path(dir, 'bad.cdc'), [
		CdcArchiveEntry{
			name: '../escape.bin'
			data: 'x'.bytes()
		},
	], cfg) or {
		trav_err = true
		CdcArchiveStats{}
	}
	assert trav_err

	mut cfg_err := false
	_ = cdc_chunk_bytes(base, CdcChunkConfig{
		min_bytes: 8192
		avg_bytes: 4096
		max_bytes: 16384
	}) or {
		cfg_err = true
		[]CdcChunkSpan{}
	}
	assert cfg_err

	// Trailer bit-flip caught loudly.
	mut raw := os.read_bytes(arch_path) or { panic(err) }
	raw[raw.len - 1] ^= u8(0x01)
	os.write_file_array(arch_path, raw) or { panic(err) }
	mut crc_err := false
	_ = read_cdc_archive_verified(arch_path, cfg) or {
		crc_err = true
		CdcArchive{}
	}
	assert crc_err
}

fn test_session_spill_vault_cdc_archive_roundtrip_and_fp_isolation() {
	dir := os.join_path(os.temp_dir(), 'es_spill_cdc_wired_${os.getpid()}')
	os.rmdir_all(dir) or { eprintln('cleanup warning: ${err}') }
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or { eprintln('cleanup warning: ${err}') }
	}
	b0 := make_deterministic_bytes(70000, 101)
	b1 := b0.clone() // duplicate block triggers CDC dedup savings
	mut vault := new_session_spill_vault(dir)
	rec := vault.spill_session(SessionSpillInput{
		session_id:        'sess_cdc_01'
		model_fingerprint: 'fp-cdc-v1'
		token_ids:         [u32(1), 2, 3]
		blocks:            [b0, b1]
		format:            .cdc_archive
		has_format:        true
	}) or { panic(err) }
	assert rec.format == .cdc_archive
	cdc_path := os.join_path(dir, 'sess_cdc_01.cdc')
	assert os.is_file(cdc_path)
	assert vault.dedup_saved >= u64(70000)

	// Wrong model_fp must skip restoring the CDC session cleanly.
	mut wrong_vault := new_session_spill_vault(dir)
	wrong_res := wrong_vault.auto_restore_on_boot('fp-wrong') or { panic(err) }
	assert wrong_res.len == 0

	// Matching model_fp restores exact multi-block contents.
	mut ok_vault := new_session_spill_vault(dir)
	ok_res := ok_vault.auto_restore_on_boot('fp-cdc-v1') or { panic(err) }
	assert ok_res.len == 1
	assert ok_res[0].format == .cdc_archive
	assert ok_res[0].token_ids == [u32(1), 2, 3]
	assert ok_res[0].reconstructed.len == 2
	assert ok_res[0].reconstructed[0] == b0
	assert ok_res[0].reconstructed[1] == b1

	// Corrupt .cdc trailer must be rejected cleanly on boot restore.
	mut bad := os.read_bytes(cdc_path) or { panic(err) }
	bad[bad.len - 1] ^= u8(0x80)
	os.write_file_array(cdc_path, bad) or { panic(err) }
	mut rot_vault := new_session_spill_vault(dir)
	rot_res := rot_vault.auto_restore_on_boot('fp-cdc-v1') or { panic(err) }
	assert rot_res.len == 0
}

fn test_cdc_build_state_bounds_and_release_buffers() {
	cfg := CdcChunkConfig{
		min_bytes: 64
		avg_bytes: 128
		max_bytes: 256
	}
	mut st := new_cdc_build_state(cfg) or { panic(err) }
	st.add_entry(CdcArchiveEntry{
		name:  'grp/item.bin'
		group: 'grp'
		data:  make_deterministic_bytes(128, 7)
	}) or { panic(err) }
	assert st.entries.len == 1
	assert st.chunks.len >= 1
	assert st.group_order.len == 1
	st.release_buffers()
	assert st.group_order.len == 0
	assert st.group_raw.len == 0
	assert st.chunk_by_sha.len == 0
	assert st.chunks.len == 0
	assert st.entries.len == 0
	assert st.seen_names.len == 0

	// Entry cap guard fails closed.
	st.entries = []CdcEntryMeta{len: cdc_max_entries}
	mut entry_cap_hit := false
	st.add_entry(CdcArchiveEntry{
		name: 'g/over.bin'
		data: [u8(1)]
	}) or {
		entry_cap_hit = err.msg().contains('entry count exceeds limit')
	}
	assert entry_cap_hit
	st.release_buffers()

	// Unique chunk cap guard fails closed.
	st.chunks = []CdcChunkRef{len: cdc_max_unique_chunks}
	mut chunk_cap_hit := false
	st.add_entry(CdcArchiveEntry{
		name: 'g/chunk_over.bin'
		data: [u8(2), 3]
	}) or {
		chunk_cap_hit = err.msg().contains('unique chunk count exceeds limit')
	}
	assert chunk_cap_hit
	st.release_buffers()

	// Group cap guard fails closed.
	st.group_order = []string{len: cdc_max_groups}
	mut group_cap_hit := false
	st.add_entry(CdcArchiveEntry{
		name:  'newgrp/item.bin'
		group: 'newgrp'
		data:  [u8(4), 5]
	}) or {
		group_cap_hit = err.msg().contains('group count exceeds limit')
	}
	assert group_cap_hit
	st.release_buffers()
}

fn sign_cdc_body_for_test(body []u8) []u8 {
	mut out := body.clone()
	crc := crc32c(body)
	sha := sha256_bytes32(body)
	append_u32_le(mut out, crc)
	for b in sha {
		out << b
	}
	return out
}

fn test_b3_cdc_archive_count_caps_and_dedup_bomb_rejected() {
	dir := os.join_path(os.temp_dir(), 'es_cdc_b3_caps_${os.getpid()}')
	os.rmdir_all(dir) or { eprintln('cleanup warning: ${err}') }
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or { eprintln('cleanup warning: ${err}') }
	}
	cfg := CdcChunkConfig{
		min_bytes:              64
		avg_bytes:              128
		max_bytes:              256
		max_decompressed_bytes: 1024
	}
	p := os.join_path(dir, 'crafted.cdc')

	// 1. Oversized pack_count rejected before cap allocation.
	mut b_pack := []u8{}
	b_pack << cdc_archive_magic.bytes()
	append_u32_le(mut b_pack, cdc_archive_version)
	append_u32_le(mut b_pack, u32(cdc_max_groups + 1))
	os.write_file_array(p, sign_cdc_body_for_test(b_pack)) or { panic(err) }
	mut pack_err := false
	_ = read_cdc_archive_verified(p, cfg) or {
		pack_err = err.msg().contains('invalid pack count')
		CdcArchive{}
	}
	assert pack_err

	// 2. Oversized chunk_count rejected before cap allocation.
	mut b_chunk := []u8{}
	b_chunk << cdc_archive_magic.bytes()
	append_u32_le(mut b_chunk, cdc_archive_version)
	append_u32_le(mut b_chunk, u32(0)) // pack_count
	append_u32_le(mut b_chunk, u32(cdc_max_unique_chunks + 1))
	os.write_file_array(p, sign_cdc_body_for_test(b_chunk)) or { panic(err) }
	mut chunk_err := false
	_ = read_cdc_archive_verified(p, cfg) or {
		chunk_err = err.msg().contains('invalid chunk count')
		CdcArchive{}
	}
	assert chunk_err

	// 3. Oversized entry_count rejected before cap allocation.
	mut b_entry := []u8{}
	b_entry << cdc_archive_magic.bytes()
	append_u32_le(mut b_entry, cdc_archive_version)
	append_u32_le(mut b_entry, u32(0)) // pack_count
	append_u32_le(mut b_entry, u32(0)) // chunk_count
	append_u32_le(mut b_entry, u32(cdc_max_entries + 1))
	os.write_file_array(p, sign_cdc_body_for_test(b_entry)) or { panic(err) }
	mut entry_err := false
	_ = read_cdc_archive_verified(p, cfg) or {
		entry_err = err.msg().contains('invalid entry count')
		CdcArchive{}
	}
	assert entry_err

	// 4. Dedup chunk reuse bomb: one 100 B pack chunk referenced 12 times = 1200 B > 1024 B cap.
	chunk_raw := []u8{len: 100, init: u8(0x5a)}
	chunk_comp := zlib.compress(chunk_raw) or { panic(err) }
	chunk_sha := sha256_bytes32(chunk_raw)
	mut b_dedup := []u8{}
	b_dedup << cdc_archive_magic.bytes()
	append_u32_le(mut b_dedup, cdc_archive_version)
	append_u32_le(mut b_dedup, u32(1)) // pack_count
	append_u32_le(mut b_dedup, u32(1)) // gname len
	b_dedup << `g`
	append_u64_le(mut b_dedup, u64(chunk_raw.len))
	append_u64_le(mut b_dedup, u64(chunk_comp.len))
	append_u32_le(mut b_dedup, cdc_pack_crc32c('g', u64(chunk_raw.len), u64(chunk_comp.len),
		chunk_comp))
	b_dedup << chunk_comp
	append_u32_le(mut b_dedup, u32(1)) // chunk_count
	for b in chunk_sha {
		b_dedup << b
	}
	append_u32_le(mut b_dedup, u32(0)) // pack_idx
	append_u32_le(mut b_dedup, u32(0)) // pack_off
	append_u32_le(mut b_dedup, u32(chunk_raw.len))
	append_u32_le(mut b_dedup, u32(1)) // entry_count
	append_u32_le(mut b_dedup, u32(4)) // name len
	b_dedup << 'bomb'.bytes()
	append_u32_le(mut b_dedup, u32(1)) // group len
	b_dedup << `g`
	append_u64_le(mut b_dedup, u64(1200))
	append_u32_le(mut b_dedup, u32(12))
	for _ in 0 .. 12 {
		append_u32_le(mut b_dedup, u32(0))
	}
	os.write_file_array(p, sign_cdc_body_for_test(b_dedup)) or { panic(err) }
	mut dedup_bomb_err := false
	_ = read_cdc_archive_verified(p, cfg) or {
		dedup_bomb_err = err.msg().contains('bomb cap')
		CdcArchive{}
	}
	assert dedup_bomb_err

	// 5. Direct extract_entry enforces max_decompressed_bytes even on in-memory CdcArchive.
	arch_big := CdcArchive{
		packs:                  [chunk_raw]
		chunks:                 [CdcChunkRef{ pack_idx: 0, pack_off: 0, raw_len: 100 }]
		entries:                [CdcEntryMeta{ name: 'bomb', group: 'g', raw_size: 1200, chunk_idxs: []int{len: 12, init: 0} }]
		max_decompressed_bytes: 1024
	}
	mut ext_err := false
	_ = arch_big.extract_entry('bomb') or {
		ext_err = err.msg().contains('bomb cap')
		[]u8{}
	}
	assert ext_err
}

fn test_b2_cdc_archive_rejects_duplicate_entry_names() {
	dir := os.join_path(os.temp_dir(), 'es_cdc_b2_dup_name_${os.getpid()}')
	os.rmdir_all(dir) or { eprintln('cleanup warning: ${err}') }
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or { eprintln('cleanup warning: ${err}') }
	}
	cfg := CdcChunkConfig{
		min_bytes:              64
		avg_bytes:              128
		max_bytes:              256
		max_decompressed_bytes: 1024
	}
	p := os.join_path(dir, 'dup_entries.cdc')
	mut body := []u8{}
	body << cdc_archive_magic.bytes()
	append_u32_le(mut body, cdc_archive_version)
	append_u32_le(mut body, u32(0)) // pack_count
	append_u32_le(mut body, u32(0)) // chunk_count
	append_u32_le(mut body, u32(2)) // entry_count
	for _ in 0 .. 2 {
		dup_name := 'dup/item.bin'
		append_u32_le(mut body, u32(dup_name.len))
		body << dup_name.bytes()
		body_grp := 'g'
		append_u32_le(mut body, u32(body_grp.len))
		body << body_grp.bytes()
		append_u64_le(mut body, u64(0)) // raw_size
		append_u32_le(mut body, u32(0)) // n_cidx
	}
	os.write_file_array(p, sign_cdc_body_for_test(body)) or { panic(err) }
	mut dup_err_msg := ''
	_ = read_cdc_archive_verified(p, cfg) or {
		dup_err_msg = err.msg()
		CdcArchive{}
	}
	assert dup_err_msg.contains('duplicate entry name "dup/item.bin"'), 'expected duplicate entry rejection, got: ${dup_err_msg}'
}

fn test_w8c3_02_cdc_per_pack_crc32c_and_isolation_salvage() {
	dir := os.join_path(os.temp_dir(), 'es_cdc_pack_crc_${os.getpid()}')
	os.rmdir_all(dir) or { eprintln('cleanup warning: ${err}') }
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or { eprintln('cleanup warning: ${err}') }
	}
	cfg := CdcChunkConfig{
		min_bytes:              64
		avg_bytes:              128
		max_bytes:              256
		max_decompressed_bytes: 2 * 1024 * 1024
	}
	d0 := make_deterministic_bytes(1024, 11)
	d1 := make_deterministic_bytes(1024, 22)
	d2 := make_deterministic_bytes(1024, 33)
	mut shared := d0.clone()
	shared << d1
	arch_path := os.join_path(dir, 'packs.cdc')
	_ = write_cdc_archive_atomic(arch_path, [
		CdcArchiveEntry{ name: 'p0/a.bin', group: 'p0', data: d0 },
		CdcArchiveEntry{ name: 'p1/b.bin', group: 'p1', data: d1 },
		CdcArchiveEntry{ name: 'p2/c.bin', group: 'p2', data: d2 },
		CdcArchiveEntry{ name: 'p0/shared.bin', group: 'p0', data: shared },
	], cfg) or { panic(err) }

	// Clean archive reports trailer_valid=true and zero corrupt packs/entries.
	clean_s := decode_cdc_archive_internal(arch_path, cfg, true) or { panic(err) }
	assert clean_s.trailer_valid
	assert clean_s.corrupt_packs.len == 0
	assert clean_s.corrupt_entries.len == 0

	// Locate byte offset of pack 0's raw_len field and pack 1's compressed payload.
	raw := os.read_bytes(arch_path) or { panic(err) }
	body_len := raw.len - cdc_archive_trailer_bytes
	mut pos := 16
	mut pack_raw_len_offs := []int{}
	mut pack_comp_offs := []int{}
	for _ in 0 .. 3 {
		glen := int(read_u32_le(raw, pos))
		pos += 4 + glen
		pack_raw_len_offs << pos
		pos += 8
		comp_len := int(read_u64_le(raw, pos))
		pos += 8 + 4
		pack_comp_offs << pos
		pos += comp_len
	}

	// 1-bit flip inside pack 1 compressed bytes: strict reader fails, salvage isolates to pack 1.
	mut flip_p1 := raw.clone()
	flip_p1[pack_comp_offs[1] + 2] ^= u8(0x01)
	p1_path := os.join_path(dir, 'flip_p1.cdc')
	os.write_file_array(p1_path, flip_p1) or { panic(err) }
	mut p1_err := ''
	_ = read_cdc_archive_verified(p1_path, cfg) or {
		p1_err = err.msg()
		CdcArchive{}
	}
	assert p1_err.contains('corrupt_packs=[1]'), 'expected isolated corrupt_packs=[1], got: ${p1_err}'
	// Even with a re-signed trailer, per-pack CRC32C rejects pack 1 explicitly.
	resigned_p1 := sign_cdc_body_for_test(flip_p1[..body_len])
	resigned_path := os.join_path(dir, 'resigned_p1.cdc')
	os.write_file_array(resigned_path, resigned_p1) or { panic(err) }
	mut resign_err := ''
	_ = read_cdc_archive_verified(resigned_path, cfg) or {
		resign_err = err.msg()
		CdcArchive{}
	}
	assert resign_err.contains('pack 1 CRC32C mismatch'), 'got: ${resign_err}'

	salv1 := decode_cdc_archive_internal(p1_path, cfg, true) or { panic(err) }
	assert !salv1.trailer_valid
	assert salv1.corrupt_packs == [1]
	assert salv1.archive.stats.packed_bytes < clean_s.archive.stats.packed_bytes
	assert 'p1/b.bin' in salv1.corrupt_entries
	assert 'p0/shared.bin' in salv1.corrupt_entries
	assert (salv1.archive.extract_entry('p0/a.bin') or { panic(err) }) == d0
	assert (salv1.archive.extract_entry('p2/c.bin') or { panic(err) }) == d2
	if _ := salv1.archive.extract_entry('p1/b.bin') {
		assert false, 'corrupted pack 1 entry must not be extractable'
	}
	if _ := salv1.archive.extract_entry('p0/shared.bin') {
		assert false, 'entry referencing corrupted pack 1 must not be extractable'
	}

	// 1-bit flip in pack 0 raw_len header isolates to pack 0; packs 1 and 2 salvage intact.
	mut flip_p0_hdr := raw.clone()
	flip_p0_hdr[pack_raw_len_offs[0]] ^= u8(0x01)
	p0_path := os.join_path(dir, 'flip_p0_hdr.cdc')
	os.write_file_array(p0_path, flip_p0_hdr) or { panic(err) }
	salv0 := decode_cdc_archive_internal(p0_path, cfg, true) or { panic(err) }
	assert !salv0.trailer_valid
	assert salv0.corrupt_packs == [0]
	assert 'p0/a.bin' in salv0.corrupt_entries
	assert 'p0/shared.bin' in salv0.corrupt_entries
	assert (salv0.archive.extract_entry('p1/b.bin') or { panic(err) }) == d1
	assert (salv0.archive.extract_entry('p2/c.bin') or { panic(err) }) == d2
}

fn test_cdc_archive_fd0_open_and_max_groups_crc_scan_boundaries() {
	dir := os.join_path(os.temp_dir(), 'es_cdc_bounds_${os.getpid()}')
	os.rmdir_all(dir) or { eprintln('cleanup warning: ${err}') }
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or { eprintln('cleanup warning: ${err}') }
	}
	cfg := CdcChunkConfig{
		min_bytes:              64
		avg_bytes:              128
		max_bytes:              256
		max_decompressed_bytes: 1024 * 1024
	}
	payload := make_deterministic_bytes(256, 77)
	fd0_path := os.join_path(dir, 'fd0.cdc')

	// Close fd 0 temporarily so sys.open_mode assigns fd == 0 (kills cdc_archive.v:494 `<` -> `<=`).
	saved_stdin := C.dup(0)
	if saved_stdin >= 0 {
		_ = sys.close(0)
	}
	fd0_res := write_cdc_archive_atomic(fd0_path, [
		CdcArchiveEntry{ name: 'g/item.bin', group: 'g', data: payload },
	], cfg)
	if saved_stdin >= 0 {
		_ = C.dup2(saved_stdin, 0)
		_ = sys.close(saved_stdin)
	}
	_ = fd0_res or { panic('write_cdc_archive_atomic must succeed when open_mode returns fd 0: ${err}') }
	fd0_arch := read_cdc_archive_verified(fd0_path, cfg) or { panic(err) }
	assert (fd0_arch.extract_entry('g/item.bin') or { panic(err) }) == payload

	// Exact pack_count == cdc_max_groups (4096) with exact 25 B/pack body and invalid trailer
	// kills cdc_archive.v:687 `pc <= u32(cdc_max_groups)` -> `<` (and body_len/25 equality).
	valid_empty_crc := cdc_pack_crc32c('g', u64(0), u64(0), []u8{})
	mut max_body := []u8{cap: 16 + cdc_max_groups * cdc_pack_min_header_bytes + cdc_archive_trailer_bytes}
	max_body << cdc_archive_magic.bytes()
	append_u32_le(mut max_body, cdc_archive_version)
	append_u32_le(mut max_body, u32(cdc_max_groups))
	for pi in 0 .. cdc_max_groups {
		append_u32_le(mut max_body, u32(1))
		max_body << `g`
		append_u64_le(mut max_body, u64(0))
		append_u64_le(mut max_body, u64(0))
		append_u32_le(mut max_body, if pi == 0 { valid_empty_crc ^ u32(1) } else { valid_empty_crc })
	}
	for _ in 0 .. cdc_archive_trailer_bytes {
		max_body << u8(0)
	}
	max_path := os.join_path(dir, 'max_groups_bad_crc.cdc')
	os.write_file_array(max_path, max_body) or { panic(err) }
	mut max_err := ''
	_ = read_cdc_archive_verified(max_path, cfg) or {
		max_err = err.msg()
		CdcArchive{}
	}
	assert max_err.contains('corrupt_packs=[0]'), 'expected CRC scan at exact cdc_max_groups=${cdc_max_groups}, got: ${max_err}'
}
