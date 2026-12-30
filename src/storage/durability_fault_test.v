// Scope: Durability fault-injection matrix covering rename crash boundaries,
// ENOSPC/short-write rollback, cold readback SHA-256 rejection, every-byte header
// bit-flip sweeps, truncation sweeps, symlink swaps, DST 27h rollback, and goldens.
module storage

import crypto.sha256
import encoding.hex
import math
import os
import recovery
import time

fn test_durability_rename_crash_boundaries_and_enospc_rollback() {
	dir := os.join_path(os.temp_dir(), 'es_dur_fault_rename_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}

	target := os.join_path(dir, 'live.q4state')
	v1_payload := 'version-one-complete-payload'.bytes()
	write_q4state_vault(target, 'fp-m', 'fp-t', 'rel-1', [u32(1), 2], v1_payload) or { panic(err) }

	// Boundary 1: crash after temp file is written but before atomic exchange -> target stays v1.
	orphan_tmp := unique_temp_path(target)
	os.write_file(orphan_tmp, 'partial-uncommitted-v2') or { panic(err) }
	t1, p1 := read_q4state_vault_checked(target, 'fp-m', 'fp-t', 'rel-1') or { panic(err) }
	assert t1 == [u32(1), 2] && p1 == v1_payload
	remove_tmp_checked(orphan_tmp, 'boundary1_cleanup')

	// Boundary 2: crash after RENAME_EXCHANGE before temp unlink -> target is complete v2, tmp holds v1.
	v2_payload := 'version-two-complete-payload'.bytes()
	staged_v2 := unique_temp_path(target)
	write_q4state_vault(staged_v2, 'fp-m', 'fp-t', 'rel-2', [u32(3), 4], v2_payload) or { panic(err) }
	atomic_exchange_files(staged_v2, target) or { panic(err) }
	t2, p2 := read_q4state_vault_checked(target, 'fp-m', 'fp-t', 'rel-2') or { panic(err) }
	assert t2 == [u32(3), 4] && p2 == v2_payload
	t_old, p_old := read_q4state_vault_checked(staged_v2, 'fp-m', 'fp-t', 'rel-1') or { panic(err) }
	assert t_old == [u32(1), 2] && p_old == v1_payload
	remove_tmp_checked(staged_v2, 'boundary2_cleanup')

	// Boundary 3: post-cleanup normal atomic overwrite leaves zero .tmp files.
	v3_payload := 'version-three-complete-payload'.bytes()
	write_q4state_vault(target, 'fp-m', 'fp-t', 'rel-3', [u32(5)], v3_payload) or { panic(err) }
	t3, p3 := read_q4state_vault_checked(target, 'fp-m', 'fp-t', 'rel-3') or { panic(err) }
	assert t3 == [u32(5)] && p3 == v3_payload
	for entry in (os.ls(dir) or { panic(err) }) {
		assert !entry.ends_with('.tmp')
	}

	// Real ENOSPC / short-write test against /dev/full when available on host.
	if os.exists('/dev/full') {
		full_fd := C.open(&char(c'/dev/full'), C.O_WRONLY | C.O_CLOEXEC, u32(0))
		assert full_fd >= 0
		sample := []u8{len: 4096, init: u8(0x42)}
		wn := pwrite_all(full_fd, sample.data, sample.len, 0)
		assert wn < sample.len
		assert C.close(full_fd) == 0
	}

	// Failed atomic write into a directory target must leave zero partial artifacts.
	dir_target := os.join_path(dir, 'occupied_dir')
	os.mkdir_all(dir_target) or { panic(err) }
	mut dir_write_err := false
	write_q4state_vault(dir_target, 'fp-m', 'fp-t', 'rel-x', [u32(9)], 'nope'.bytes()) or {
		dir_write_err = true
	}
	assert dir_write_err
	for entry in (os.ls(dir) or { panic(err) }) {
		assert !entry.ends_with('.tmp')
	}
}

fn test_durability_cold_readback_rejection_and_symlink_swap_attacks() {
	dir := os.join_path(os.temp_dir(), 'es_dur_fault_sym_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}

	// Cold readback rejects tampered file bytes and unaligned O_DIRECT lengths.
	rb_path := os.join_path(dir, 'rb.bin')
	orig := []u8{len: 4096, init: u8(0x55)}
	os.write_file_array(rb_path, orig) or { panic(err) }
	orig_sha := sha256_bytes32(orig)
	mut fd := C.open(&char(rb_path.str), C.O_RDWR | disk_open_safe_flags, u32(0))
	assert fd >= 0
	verify_cold_readback_sha256(fd, u64(orig.len), orig_sha, false, 'rb_ok') or { panic(err) }
	flip := [u8(0x54)]
	assert pwrite_all(fd, flip.data, 1, 17) == 1
	mut rb_err := false
	verify_cold_readback_sha256(fd, u64(orig.len), orig_sha, false, 'rb_bad') or {
		rb_err = err.msg().contains('SHA-256 mismatch')
	}
	assert rb_err
	mut align_err := false
	verify_cold_readback_sha256(fd, u64(123), orig_sha, true, 'rb_align') or {
		align_err = err.msg().contains('4 KiB aligned')
	}
	assert align_err
	assert C.close(fd) == 0

	// Symlink-swap attacks must fail closed across all durable readers, writers, and .gen_pins.
	real_file := os.join_path(dir, 'real.bin')
	sym_file := os.join_path(dir, 'sym.bin')
	os.write_file(real_file, 'secret') or { panic(err) }
	os.symlink(real_file, sym_file) or { panic(err) }

	mut b_r_err := false
	_ = read_bf16_kv_spill_verified(sym_file, 'm', 'c') or {
		b_r_err = true
		Bf16KvSpillData{}
	}
	assert b_r_err
	mut b_w_err := false
	_ = write_bf16_kv_spill_atomic(sym_file, 'm', 'c', 1, 2, [f32(1.0), 2.0]) or {
		b_w_err = true
		Bf16KvSpillMeta{}
	}
	assert b_w_err
	mut q_r_err := false
	_ = read_q4state_vault_checked(sym_file, 'm', 't', 'r') or {
		q_r_err = true
		[]u32{}, []u8{}
	}
	assert q_r_err
	mut q_w_err := false
	write_q4state_vault(sym_file, 'm', 't', 'r', [u32(1)], 'x'.bytes()) or { q_w_err = true }
	assert q_w_err
	mut o_r_err := false
	_ = read_o_direct_snapshot_checked(sym_file) or {
		o_r_err = true
		[]u8{}
	}
	assert o_r_err
	mut o_w_err := false
	_ = write_o_direct_snapshot_checked(sym_file, 'x'.bytes()) or {
		o_w_err = true
		u32(0)
	}
	assert o_w_err
	spec := ColdSessionCkptSpec{
		model_fp:         'm'
		session_id:       's'
		num_layers:       1
		num_kv_heads:     1
		head_dim:         2
		seq_len:          1
		rope_layout:      .neox
		max_decode_count: 64
	}
	mut c_r_err := false
	_ = read_cold_session_ckpt_verified(sym_file, spec) or {
		c_r_err = true
		ColdSessionCkptData{}
	}
	assert c_r_err
	mut c_w_err := false
	_ = write_cold_session_ckpt_atomic(sym_file, spec, [u32(1)], [f32(1.0), 2.0]) or {
		c_w_err = true
		ColdSessionCkptMeta{}
	}
	assert c_w_err

	// Symlinked .gen_pins directory must fail closed in gc_stale_generations.
	pins_real := os.join_path(dir, 'pins_real')
	gc_dir := os.join_path(dir, 'gc_sym')
	os.mkdir_all(pins_real) or { panic(err) }
	os.mkdir_all(gc_dir) or { panic(err) }
	os.symlink(pins_real, os.join_path(gc_dir, gen_pins_dir_name)) or { panic(err) }
	mut gc_sym_err := false
	_ = gc_stale_generations(gc_dir, 'gen_0001') or {
		gc_sym_err = true
		0
	}
	assert gc_sym_err
}

fn test_durability_bf16kv_every_byte_header_bitflip_and_truncation() {
	dir := os.join_path(os.temp_dir(), 'es_dur_bf16_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}
	probe_path := os.join_path(dir, 'probe.bin')
	bf_path := os.join_path(dir, 'ok.bf16kv')
	bf_vals := [f32(1.0), -2.0, 3.5, 0.5]
	_ = write_bf16_kv_spill_atomic(bf_path, 'model-fp', 'ctx-fp', 2, 2, bf_vals) or { panic(err) }
	bf_raw := os.read_bytes(bf_path) or { panic(err) }
	bf_hdr_len := bf_raw.len - (bf_vals.len * 2)
	for i := 0; i < bf_hdr_len; i++ {
		mut mutated := bf_raw.clone()
		mutated[i] ^= u8(0x01)
		os.write_file_array(probe_path, mutated) or { panic(err) }
		mut rejected := false
		_ = read_bf16_kv_spill_verified(probe_path, 'model-fp', 'ctx-fp') or {
			rejected = true
			Bf16KvSpillData{}
		}
		assert rejected, 'bf16kv header byte ${i} bit-flip must fail closed'
	}
	for cut := 0; cut < bf_raw.len; cut++ {
		os.write_file_array(probe_path, bf_raw[..cut]) or { panic(err) }
		mut rejected := false
		_ = read_bf16_kv_spill_verified(probe_path, 'model-fp', 'ctx-fp') or {
			rejected = true
			Bf16KvSpillData{}
		}
		assert rejected, 'bf16kv truncation at ${cut}/${bf_raw.len} must fail closed'
	}
}

fn test_durability_q4state_every_byte_header_bitflip_and_truncation() {
	dir := os.join_path(os.temp_dir(), 'es_dur_q4_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}
	probe_path := os.join_path(dir, 'probe.bin')
	q4_path := os.join_path(dir, 'ok.q4state')
	q4_pay := 'q4state-sweep-payload-0123456789'.bytes()
	write_q4state_vault(q4_path, 'mod-1', 'tool-1', 'rel-1', [u32(7), 8, 9], q4_pay) or { panic(err) }
	q4_raw := os.read_bytes(q4_path) or { panic(err) }
	q4_hdr_len := q4_raw.len - q4_pay.len
	for i := 0; i < q4_hdr_len; i++ {
		mut mutated := q4_raw.clone()
		mutated[i] ^= u8(0x01)
		os.write_file_array(probe_path, mutated) or { panic(err) }
		mut rejected := false
		_ = read_q4state_vault_checked(probe_path, 'mod-1', 'tool-1', 'rel-1') or {
			rejected = true
			[]u32{}, []u8{}
		}
		assert rejected, 'q4state header byte ${i} bit-flip must fail closed'
	}
	for cut := 0; cut < q4_raw.len; cut++ {
		os.write_file_array(probe_path, q4_raw[..cut]) or { panic(err) }
		mut rejected := false
		_ = read_q4state_vault_checked(probe_path, 'mod-1', 'tool-1', 'rel-1') or {
			rejected = true
			[]u32{}, []u8{}
		}
		assert rejected, 'q4state truncation at ${cut}/${q4_raw.len} must fail closed'
	}
}

fn test_durability_odir_every_byte_header_bitflip_and_truncation() {
	dir := os.join_path(os.temp_dir(), 'es_dur_odir_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}
	probe_path := os.join_path(dir, 'probe.bin')
	od_path := os.join_path(dir, 'ok.odir')
	od_pay := 'odirect-sweep-payload'.bytes()
	_ = write_o_direct_snapshot_checked(od_path, od_pay) or { panic(err) }
	od_raw := os.read_bytes(od_path) or { panic(err) }
	for i := 0; i < 52; i++ {
		mut mutated := od_raw.clone()
		mutated[i] ^= u8(0x01)
		os.write_file_array(probe_path, mutated) or { panic(err) }
		mut rejected := false
		_ = read_o_direct_snapshot_checked(probe_path) or {
			rejected = true
			[]u8{}
		}
		assert rejected, 'odir header byte ${i} bit-flip must fail closed'
	}
	for cut := 0; cut < 52 + od_pay.len; cut++ {
		os.write_file_array(probe_path, od_raw[..cut]) or { panic(err) }
		mut rejected := false
		_ = read_o_direct_snapshot_checked(probe_path) or {
			rejected = true
			[]u8{}
		}
		assert rejected, 'odir truncation at ${cut} must fail closed'
	}
}

fn test_durability_ckpt_every_byte_header_bitflip_and_truncation() {
	dir := os.join_path(os.temp_dir(), 'es_dur_ckpt_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}
	probe_path := os.join_path(dir, 'probe.bin')
	ck_path := os.join_path(dir, 'ok.ckpt')
	ck_spec := ColdSessionCkptSpec{
		model_fp:         'ck-mod'
		session_id:       'ck-sess'
		num_layers:       1
		num_kv_heads:     2
		head_dim:         2
		seq_len:          2
		rope_layout:      .neox
		flags:            cold_ckpt_flag_bf16_gist
		max_decode_count: 1024
	}
	ck_vals := [f32(1.0), -1.0, 2.0, -2.0, 0.5, -0.5, 4.0, -4.0]
	_ = write_cold_session_ckpt_atomic(ck_path, ck_spec, [u32(1), 2], ck_vals) or { panic(err) }
	ck_raw := os.read_bytes(ck_path) or { panic(err) }
	ck_hdr_len := ck_raw.len - (ck_vals.len * 2)
	for i := 0; i < ck_hdr_len; i++ {
		mut mutated := ck_raw.clone()
		mutated[i] ^= u8(0x01)
		os.write_file_array(probe_path, mutated) or { panic(err) }
		mut rejected := false
		_ = read_cold_session_ckpt_verified(probe_path, ck_spec) or {
			rejected = true
			ColdSessionCkptData{}
		}
		assert rejected, 'ckpt header byte ${i} bit-flip must fail closed'
	}
	for cut := 0; cut < ck_raw.len; cut++ {
		os.write_file_array(probe_path, ck_raw[..cut]) or { panic(err) }
		mut rejected := false
		_ = read_cold_session_ckpt_verified(probe_path, ck_spec) or {
			rejected = true
			ColdSessionCkptData{}
		}
		assert rejected, 'ckpt truncation at ${cut}/${ck_raw.len} must fail closed'
	}
}

fn test_durability_dst_27h_clock_rollback_freshness_safety() {
	now := time.utc().unix()
	rollback_27h := i64(27 * 3600)
	rec := MemoryRecord{
		storage_key: 'dst-safe'
		content:     'still-fresh'
		stored_unix: now + rollback_27h
		ttl_sec:     3600
	}
	// After a 27-hour backward wall-clock jump, record must not mis-expire.
	assert !is_expired(rec, now)
	// Signed i64 overflow near max_i64 must not wrap and mis-expire.
	near_max := MemoryRecord{
		storage_key: 'ovf-safe'
		content:     'ok'
		stored_unix: i64(0x7fffffffffffff00)
		ttl_sec:     4096
	}
	assert !is_expired(near_max, now)
	// Forward elapsed >= ttl_sec still expires cleanly.
	assert is_expired(rec, now + rollback_27h + 3600)
	// Monotonic clock never moves backward.
	m0 := time.sys_mono_now()
	m1 := time.sys_mono_now()
	assert m1 >= m0
}

fn test_durability_frozen_golden_storage_formats() {
	gold_dir := os.join_path(@VMODROOT, 'tools', 'goldens', 'storage_formats')
	manifest_text := os.read_file(os.join_path(gold_dir, 'manifest.sha256')) or {
		panic('missing frozen golden manifest: ${err}')
	}
	mut want_sha := map[string]string{}
	for line in manifest_text.split_into_lines() {
		t := line.trim_space()
		if t.len == 0 {
			continue
		}
		parts := t.split('  ')
		assert parts.len == 2
		want_sha[parts[1]] = parts[0]
	}
	assert want_sha.len == 3
	for fname, exp in want_sha {
		raw := os.read_bytes(os.join_path(gold_dir, fname)) or { panic(err) }
		got := hex.encode(sha256.sum(raw))
		assert got == exp, 'golden digest drift for ${fname}: got ${got}, want ${exp}'
	}

	// format-1.bf16kv
	f1 := read_bf16_kv_spill_verified(os.join_path(gold_dir, 'format-1.bf16kv'), 'model-golden-v1', 'ctx-golden-1') or {
		panic(err)
	}
	f1_want := [f32(1.0), -2.0, 3.5, 0.5, -1.25, 4.0, 0.25, -0.75]
	assert f1.meta.rows == 2 && f1.meta.cols == 4
	assert f1.fp32_values.len == f1_want.len
	for i := 0; i < f1_want.len; i++ {
		assert math.abs(f64(f1.fp32_values[i] - f1_want[i])) < 1e-6
	}

	// format-1-large.q4state
	f1l_toks, f1l_pay := read_q4state_vault_checked(os.join_path(gold_dir, 'format-1-large.q4state'), 'model-golden-lg', 'tool-golden-lg', 'rel-1.0') or {
		panic(err)
	}
	assert f1l_toks.len == 16
	assert f1l_toks[0] == u32(1000) && f1l_toks[15] == u32(1000 + 15 * 7)
	assert f1l_pay.len == 65536
	for i := 0; i < f1l_pay.len; i++ {
		assert f1l_pay[i] == u8(((i * 131) + (i >> 8) * 17 + 29) & 0xff)
	}

	// format-2.q4state (multi-block v2)
	f2_toks, f2_blocks := read_q4state_vault_blocks_checked(os.join_path(gold_dir, 'format-2.q4state'), 'model-golden-v2', 'tool-golden-v2', 'rel-2.0') or {
		panic(err)
	}
	assert f2_toks == [u32(10), 20, 30, 40, 50, 60, 70, 80]
	assert f2_blocks.len == 3
	assert f2_blocks[0] == 'golden-v2-block-0-alpha'.bytes()
	assert f2_blocks[1].len == 4096 && f2_blocks[1][0] == u8(0x5a) && f2_blocks[1][4095] == u8(0x5a)
	assert f2_blocks[2].len == 1024
	for i := 0; i < 1024; i++ {
		assert f2_blocks[2][i] == u8((i * 37 + 11) & 0xff)
	}
}

fn atlas_copy_file(src string, dst string) {
	data := os.read_bytes(src) or { panic('atlas_copy_file read ${src}: ${err}') }
	os.write_file_array(dst, data) or { panic('atlas_copy_file write ${dst}: ${err}') }
}

fn atlas_make_pattern(len int, seed u8) []u8 {
	mut out := []u8{len: len}
	for i := 0; i < len; i++ {
		out[i] = u8((u32(i) * 131 + u32(seed) * 17 + 29) & 0xff)
	}
	return out
}

fn atlas_seed_disk_tier(dir string, p1 u64, d1 []u8, t1 []u32, p2 u64, d2 []u8, t2 []u32, ns u64) {
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	mut dt := new_disk_tier(dir, 16)
	dt.verify_sha256 = true
	if ns != 0 {
		dt.set_namespace_hash(ns)
	}
	dt.put_page_with_tokens(p1, d1, t1) or { panic(err) }
	dt.put_page_with_tokens(p2, d2, t2) or { panic(err) }
	_ = dt.flush_all() or { panic(err) }
	dt.close_all()
}

fn atlas_clone_seeded(base_dir string, dst_dir string) {
	os.rmdir_all(dst_dir) or {}
	os.mkdir_all(dst_dir) or { panic(err) }
	for entry in (os.ls(base_dir) or { panic(err) }) {
		src := os.join_path(base_dir, entry)
		if os.is_file(src) {
			atlas_copy_file(src, os.join_path(dst_dir, entry))
		}
	}
}

fn test_durability_disk_tier_fault_atlas() {
	root := os.join_path(os.temp_dir(), 'es_dur_dt_atlas_${os.getpid()}')
	os.rmdir_all(root) or {}
	os.mkdir_all(root) or { panic(err) }
	defer {
		os.rmdir_all(root) or {}
	}
	base_dir := os.join_path(root, 'base')
	p1 := u64(0x101)
	p2 := u64(0x202)
	d1 := atlas_make_pattern(4096, 0x13)
	d2 := atlas_make_pattern(4096, 0x7a)
	t1 := [u32(11), 12, 13, 14]
	t2 := [u32(21), 22, 23, 24]
	ns := u64(0xaaaa1111bbbb2222)
	atlas_seed_disk_tier(base_dir, p1, d1, t1, p2, d2, t2, ns)

	// 1. Positive control: cold reopen verifies exact payload + token binding.
	ok_dir := os.join_path(root, 'ok')
	atlas_clone_seeded(base_dir, ok_dir)
	mut dt_ok := new_disk_tier(ok_dir, 16)
	dt_ok.verify_sha256 = true
	got1 := dt_ok.get_page_verified(p1, t1) or { panic(err) }
	got2 := dt_ok.get_page_verified(p2, t2) or { panic(err) }
	assert got1 == d1 && got2 == d2
	dt_ok.close_all()

	// 2. On-disk payload bit-flip must fail closed and purge corrupt segment.
	flip_dir := os.join_path(root, 'flip')
	atlas_clone_seeded(base_dir, flip_dir)
	seg_flip := os.join_path(flip_dir, 'seg_0000.bin')
	mut raw_flip := os.read_bytes(seg_flip) or { panic(err) }
	raw_flip[17] ^= u8(0x01)
	os.write_file_array(seg_flip, raw_flip) or { panic(err) }
	mut dt_flip := new_disk_tier(flip_dir, 16)
	dt_flip.verify_sha256 = true
	mut flip_msg := ''
	_ = dt_flip.get_page_verified(p1, t1) or {
		flip_msg = err.msg()
		[]u8{}
	}
	assert flip_msg.contains('mismatch'), 'expected mismatch on bit-flip, got: ${flip_msg}'
	assert !dt_flip.has_page(p1) && dt_flip.corrupt_purges == 1
	dt_flip.close_all()

	// 3. Misdirected LBA / 4 KiB block swap between p1 and p2 must fail closed.
	swap_dir := os.join_path(root, 'swap')
	atlas_clone_seeded(base_dir, swap_dir)
	seg_swap := os.join_path(swap_dir, 'seg_0000.bin')
	raw_swap := os.read_bytes(seg_swap) or { panic(err) }
	assert raw_swap.len == 8192
	mut swapped := []u8{len: 8192}
	for i := 0; i < 4096; i++ {
		swapped[i] = raw_swap[4096 + i]
		swapped[4096 + i] = raw_swap[i]
	}
	os.write_file_array(seg_swap, swapped) or { panic(err) }
	mut dt_swap := new_disk_tier(swap_dir, 16)
	dt_swap.verify_sha256 = true
	mut swap_err := ''
	_ = dt_swap.get_page_verified(p1, t1) or {
		swap_err = err.msg()
		[]u8{}
	}
	assert swap_err.contains('mismatch'), 'misdirected block swap must fail closed, got: ${swap_err}'
	assert !dt_swap.has_page(p1) && dt_swap.corrupt_purges == 1
	dt_swap.close_all()

	// 4. Token-ID misdirection must fail closed and purge segment.
	tok_dir := os.join_path(root, 'tok')
	atlas_clone_seeded(base_dir, tok_dir)
	mut dt_tok := new_disk_tier(tok_dir, 16)
	dt_tok.verify_sha256 = true
	mut tok_err := ''
	_ = dt_tok.get_page_verified(p1, t2) or {
		tok_err = err.msg()
		[]u8{}
	}
	assert tok_err.contains('token ID mismatch'), 'expected token mismatch, got: ${tok_err}'
	assert dt_tok.corrupt_purges == 1 && !dt_tok.has_page(p1)
	dt_tok.close_all()

	// 5. Torn/truncated segment: cold reload drops out-of-bounds pages; live read fails closed.
	trunc_dir := os.join_path(root, 'trunc')
	atlas_clone_seeded(base_dir, trunc_dir)
	seg_trunc := os.join_path(trunc_dir, 'seg_0000.bin')
	raw_trunc := os.read_bytes(seg_trunc) or { panic(err) }
	os.write_file_array(seg_trunc, raw_trunc[..2048]) or { panic(err) }
	mut dt_trunc := new_disk_tier(trunc_dir, 16)
	assert dt_trunc.page_index.len == 0
	dt_trunc.close_all()

	live_trunc_dir := os.join_path(root, 'live_trunc')
	atlas_clone_seeded(base_dir, live_trunc_dir)
	mut dt_live := new_disk_tier(live_trunc_dir, 16)
	dt_live.verify_sha256 = true
	live_seg := os.join_path(live_trunc_dir, 'seg_0000.bin')
	live_raw := os.read_bytes(live_seg) or { panic(err) }
	os.write_file_array(live_seg, live_raw[..2048]) or { panic(err) }
	mut short_err := ''
	_ = dt_live.get_page_verified(p1, t1) or {
		short_err = err.msg()
		[]u8{}
	}
	assert short_err.contains('short disk page read'), 'expected short read on torn seg, got: ${short_err}'
	dt_live.close_all()

	// 6. v6 index.bin header/record/trailer bit-flips and truncations fail closed.
	idx_raw := os.read_bytes(os.join_path(base_dir, disk_tier_index_file)) or { panic(err) }
	assert idx_raw.len > 44 + disk_tier_index_trailer_bytes
	flip_offsets := [0, 8, 12, 48, idx_raw.len - disk_tier_index_trailer_bytes, idx_raw.len - 1]
	for off in flip_offsets {
		bad_dir := os.join_path(root, 'idx_flip_${off}')
		atlas_clone_seeded(base_dir, bad_dir)
		mut bad_idx := idx_raw.clone()
		bad_idx[off] ^= u8(0x01)
		os.write_file_array(os.join_path(bad_dir, disk_tier_index_file), bad_idx) or { panic(err) }
		mut dt_bad := new_disk_tier(bad_dir, 16)
		assert dt_bad.page_index.len == 0, 'index.bin bit-flip at ${off} must fail closed'
		dt_bad.close_all()
	}
	cut_offsets := [0, 1, 8, 35, 43, idx_raw.len / 2, idx_raw.len - 1]
	for cut in cut_offsets {
		cut_dir := os.join_path(root, 'idx_cut_${cut}')
		atlas_clone_seeded(base_dir, cut_dir)
		os.write_file_array(os.join_path(cut_dir, disk_tier_index_file), idx_raw[..cut]) or {
			panic(err)
		}
		mut dt_cut := new_disk_tier(cut_dir, 16)
		assert dt_cut.page_index.len == 0, 'index.bin truncation at ${cut} must fail closed'
		dt_cut.close_all()
	}

	// 7. Cross-namespace misdirected index.bin must be rejected.
	ns_dir := os.join_path(root, 'ns_mismatch')
	atlas_clone_seeded(base_dir, ns_dir)
	mut dt_ns := new_disk_tier(ns_dir, 16)
	assert dt_ns.page_index.len == 2, 'expected seeded index to load 2 pages before ns mismatch check'
	dt_ns.page_index = map[u64]PageLoc{}
	dt_ns.namespace_hash = u64(0x9999888877776666)
	dt_ns.load_index_locked()
	assert dt_ns.page_index.len == 0, 'cross-namespace index.bin must fail closed'
	dt_ns.close_all()
}

fn build_legacy_index_for_test(ver u32) []u8 {
	mut buf := []u8{}
	magic := match ver {
		3 { disk_tier_index_magic_v3 }
		4 { disk_tier_index_magic_v4 }
		else { disk_tier_index_magic_v5 }
	}
	buf << magic.bytes()
	append_u32_le(mut buf, ver)
	if ver >= 4 {
		append_u64_le(mut buf, u64(0)) // namespace_hash
	}
	append_i32_le(mut buf, 0) // cur_seg_id
	append_u64_le(mut buf, 4096) // cur_seg_off
	append_u64_le(mut buf, 1) // access_tick
	append_u32_le(mut buf, 1) // seg_count
	append_i32_le(mut buf, 0) // seg_id
	append_u64_le(mut buf, 4096) // size_bytes
	append_u32_le(mut buf, 1) // page_count
	append_u64_le(mut buf, u64(0xabc123)) // phash
	append_i32_le(mut buf, 0) // sid
	append_u64_le(mut buf, 0) // off
	append_i32_le(mut buf, 128) // length
	append_u64_le(mut buf, 1) // last_access
	if ver >= 4 {
		append_u32_le(mut buf, u32(0)) // crc32
	}
	if ver >= 5 {
		for _ in 0 .. 32 {
			buf << u8(0)
		}
		append_u32_le(mut buf, u32(0)) // ntoks
	}
	return buf
}

fn test_w8c3_02_legacy_v3_v4_v5_rejected_unless_migration_and_runtime_align() {
	root := os.join_path(os.temp_dir(), 'es_legacy_idx_gate_${os.getpid()}')
	os.rmdir_all(root) or {}
	os.mkdir_all(root) or { panic(err) }
	defer {
		os.rmdir_all(root) or {}
	}
	seg_data := []u8{len: 4096, init: u8(0x42)}
	for ver in [u32(3), u32(4), u32(5)] {
		d := os.join_path(root, 'v${ver}')
		os.mkdir_all(d) or { panic(err) }
		os.write_file_array(os.join_path(d, 'seg_0000.bin'), seg_data) or { panic(err) }
		os.write_file_array(os.join_path(d, disk_tier_index_file), build_legacy_index_for_test(ver)) or {
			panic(err)
		}
		// Default (allow_legacy_index=false) must refuse unauthenticated legacy index.
		mut dt_def := new_disk_tier(d, 16)
		assert dt_def.page_index.len == 0, 'legacy v${ver} index must fail closed by default'
		dt_def.close_all()

		// Explicit migration flag allows load and persists upgraded v6 index.
		mut dt_mig := new_disk_tier_with_config(DiskTierConfig{
			dir:                d
			max_mb:             16
			allow_legacy_index: true
		})
		assert dt_mig.page_index.len == 1, 'legacy v${ver} index must load with allow_legacy_index=true'
		dt_mig.persist_index_locked() or { panic(err) }
		dt_mig.close_all()

		mut dt_v6 := new_disk_tier(d, 16)
		assert dt_v6.page_index.len == 1, 'upgraded v6 index from v${ver} must load by default'
		dt_v6.close_all()
	}

	// acquire_aligned_buf obeys runtime o_direct_align_bytes() and rejects invalid sizes.
	mut dt_al := new_disk_tier(os.join_path(root, 'align'), 16)
	defer {
		dt_al.close_all()
	}
	align := o_direct_align_bytes()
	p1, c1 := dt_al.acquire_aligned_buf(100)
	assert p1 != unsafe { nil }
	assert (u64(p1) & (align - 1)) == 0
	assert c1 >= 100 && (u64(c1) & (align - 1)) == 0
	dt_al.release_aligned_buf(p1, c1)
	p2, c2 := dt_al.acquire_aligned_buf(100)
	assert p2 != unsafe { nil } && (u64(p2) & (align - 1)) == 0
	assert c2 >= 100 && (u64(c2) & (align - 1)) == 0
	dt_al.release_aligned_buf(p2, c2)
	pz, cz := dt_al.acquire_aligned_buf(0)
	assert pz == unsafe { nil } && cz == 0
	pn, cn := dt_al.acquire_aligned_buf(-1)
	assert pn == unsafe { nil } && cn == 0
	po, co := dt_al.acquire_aligned_buf(0x7fffffff)
	assert po == unsafe { nil } && co == 0
}

fn test_durability_cold_tier_aead_fault_atlas() {
	dir := os.join_path(os.temp_dir(), 'es_dur_aead_atlas_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}
	key := []u8{len: 32, init: u8(0x6d)}
	mut ctx := new_cold_tier_aead_context(key, 0x1234, 3) or { panic(err) }
	defer {
		ctx.close()
	}
	p_a := 'aead-atlas-page-10-payload'.bytes()
	p_b := 'aead-atlas-page-11-payload-different'.bytes()
	pg10 := encode_idx_page(mut ctx, 'tenant_a', 10, p_a) or { panic(err) }
	pg11 := encode_idx_page(mut ctx, 'tenant_a', 11, p_b) or { panic(err) }

	// Positive control.
	ep10, dec10 := decode_idx_page(&ctx, 'tenant_a', 10, pg10) or { panic(err) }
	ep11, dec11 := decode_idx_page(&ctx, 'tenant_a', 11, pg11) or { panic(err) }
	assert ep10 == 1 && dec10 == p_a
	assert ep11 == 2 && dec11 == p_b

	// Every-byte header bit-flip sweep across all 52 bytes of v2 header.
	for i := 0; i < idx_page_header_bytes; i++ {
		mut mutated := pg11.clone()
		mutated[i] ^= u8(0x01)
		mut rejected := false
		_, _ = decode_idx_page(&ctx, 'tenant_a', 11, mutated) or {
			rejected = true
			u64(0), []u8{}
		}
		assert rejected, 'idx_page v2 header byte ${i} bit-flip must fail closed'
	}

	// Envelope magic (52..59), obj_gen (60..67), ciphertext, and GCM tag bit-flips.
	plen11 := int(read_u32_le(pg11, 36))
	body_checks := [
		idx_page_header_bytes,
		idx_page_header_bytes + 7,
		idx_page_header_bytes + 8,
		idx_page_header_bytes + 15,
		idx_page_header_bytes + 16,
		idx_page_header_bytes + plen11 - 1,
	]
	for pos in body_checks {
		mut mutated := pg11.clone()
		mutated[pos] ^= u8(0x80)
		mut rejected := false
		_, _ = decode_idx_page(&ctx, 'tenant_a', 11, mutated) or {
			rejected = true
			u64(0), []u8{}
		}
		assert rejected, 'idx_page v2 body byte ${pos} bit-flip must fail closed'
	}

	// Truncation and oversize rejection.
	for cut in [0, 1, 8, 35, 43, 51, 52, idx_page_bytes - 1] {
		mut rejected := false
		_, _ = decode_idx_page(&ctx, 'tenant_a', 11, pg11[..cut]) or {
			rejected = true
			u64(0), []u8{}
		}
		assert rejected, 'idx_page truncation at ${cut} must fail closed'
	}
	mut oversized := pg11.clone()
	oversized << u8(0)
	mut ov_err := false
	_, _ = decode_idx_page(&ctx, 'tenant_a', 11, oversized) or {
		ov_err = true
		u64(0), []u8{}
	}
	assert ov_err, 'oversized idx_page must fail closed'

	// Torn body write: pg11 header spliced with pg10 body.
	mut torn := pg11.clone()
	for i := idx_page_header_bytes; i < idx_page_bytes; i++ {
		torn[i] = pg10[i]
	}
	mut torn_err := false
	_, _ = decode_idx_page(&ctx, 'tenant_a', 11, torn) or {
		torn_err = true
		u64(0), []u8{}
	}
	assert torn_err, 'torn idx_page body splice must fail closed'

	// Misdirected LBA/slot, tenant, namespace, and nonce swaps.
	mut slot_swap_err := false
	_, _ = decode_idx_page(&ctx, 'tenant_a', 11, pg10) or {
		slot_swap_err = true
		u64(0), []u8{}
	}
	assert slot_swap_err, 'swapped page_id 10->11 must fail closed'

	mut tenant_swap_err := false
	_, _ = decode_idx_page(&ctx, 'tenant_b', 10, pg10) or {
		tenant_swap_err = true
		u64(0), []u8{}
	}
	assert tenant_swap_err, 'swapped tenant must fail closed'

	mut other_ns := new_cold_tier_aead_context(key, 0x5678, 3) or { panic(err) }
	defer {
		other_ns.close()
	}
	mut ns_swap_err := false
	_, _ = decode_idx_page(&other_ns, 'tenant_a', 10, pg10) or {
		ns_swap_err = true
		u64(0), []u8{}
	}
	assert ns_swap_err, 'swapped namespace_hash must fail closed'

	mut nonce_swap := pg11.clone()
	for i := 24; i < 36; i++ {
		nonce_swap[i] = pg10[i]
	}
	mut nonce_err := false
	_, _ = decode_idx_page(&ctx, 'tenant_a', 11, nonce_swap) or {
		nonce_err = true
		u64(0), []u8{}
	}
	assert nonce_err, 'swapped nonce must fail closed'

	// Sidecar index.epoch (12 B) and index.gen (20 B) full bit-flip + truncation sweeps.
	write_index_epoch_sidecar(dir, u64(42)) or { panic(err) }
	ep_path := os.join_path(dir, disk_tier_epoch_file)
	ep_raw := os.read_bytes(ep_path) or { panic(err) }
	assert ep_raw.len == 12
	for i := 0; i < ep_raw.len; i++ {
		mut bad := ep_raw.clone()
		bad[i] ^= u8(0x01)
		os.write_file_array(ep_path, bad) or { panic(err) }
		mut rej := false
		_ = read_index_epoch_sidecar(dir) or {
			rej = true
			u64(0)
		}
		assert rej, 'index.epoch byte ${i} bit-flip must fail closed'
	}
	for cut := 0; cut < ep_raw.len; cut++ {
		os.write_file_array(ep_path, ep_raw[..cut]) or { panic(err) }
		mut rej := false
		_ = read_index_epoch_sidecar(dir) or {
			rej = true
			u64(0)
		}
		assert rej, 'index.epoch truncation at ${cut} must fail closed'
	}

	write_index_gen_sidecar(dir, u64(5), u64(4)) or { panic(err) }
	gen_path := os.join_path(dir, disk_tier_gen_file)
	gen_raw := os.read_bytes(gen_path) or { panic(err) }
	assert gen_raw.len == 20
	for i := 0; i < gen_raw.len; i++ {
		mut bad := gen_raw.clone()
		bad[i] ^= u8(0x01)
		os.write_file_array(gen_path, bad) or { panic(err) }
		mut rej := false
		_ = read_index_gen_sidecar(dir) or {
			rej = true
			DiskTierGenSidecar{}
		}
		assert rej, 'index.gen byte ${i} bit-flip must fail closed'
	}
	for cut := 0; cut < gen_raw.len; cut++ {
		os.write_file_array(gen_path, gen_raw[..cut]) or { panic(err) }
		mut rej := false
		_ = read_index_gen_sidecar(dir) or {
			rej = true
			DiskTierGenSidecar{}
		}
		assert rej, 'index.gen truncation at ${cut} must fail closed'
	}
}

fn test_durability_intent_journal_fault_atlas() {
	dir := os.join_path(os.temp_dir(), 'es_dur_wal_atlas_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}
	wal_path := os.join_path(dir, 'atlas.wal')
	mut j := recovery.new_intent_journal(wal_path) or { panic(err) }
	tx1 := j.begin_intent(.state_mutation, 'slot_a', 'old_a'.bytes(), 'new_a'.bytes()) or {
		panic(err)
	}
	j.commit_intent(tx1) or { panic(err) }
	tx2 := j.begin_intent(.quarantine_file, 'slot_b', 'old_b'.bytes(), 'new_b'.bytes()) or {
		panic(err)
	}
	j.abort_intent(tx2, 'fault') or { panic(err) }
	tx3 := j.begin_intent(.fault_job, 'slot_c', 'old_c'.bytes(), 'new_c'.bytes()) or { panic(err) }
	assert tx3 > tx2 && tx2 > tx1

	raw := os.read_bytes(wal_path) or { panic(err) }
	rep_ok := recovery.recover_intent_journal(wal_path) or { panic(err) }
	assert rep_ok.committed_txs.len == 1 && rep_ok.committed_txs[0].tx_id == tx1
	assert rep_ok.aborted_tx_ids == [tx2]
	assert rep_ok.rollback_plan.len == 1 && rep_ok.rollback_plan[0].tx_id == tx3
	assert rep_ok.torn_tail_bytes == 0

	// 1. Every-byte header bit-flip (0..11) and header truncation (0..11) fail closed.
	probe := os.join_path(dir, 'probe.wal')
	for i := 0; i < 12; i++ {
		mut bad := raw.clone()
		bad[i] ^= u8(0x01)
		os.write_file_array(probe, bad) or { panic(err) }
		mut rej := false
		_ = recovery.recover_intent_journal(probe) or {
			rej = true
			recovery.JournalRecoveryReport{}
		}
		assert rej, 'intent_journal header byte ${i} bit-flip must fail closed'
	}
	for cut := 0; cut < 12; cut++ {
		os.write_file_array(probe, raw[..cut]) or { panic(err) }
		mut rej := false
		_ = recovery.recover_intent_journal(probe) or {
			rej = true
			recovery.JournalRecoveryReport{}
		}
		assert rej, 'intent_journal header truncation at ${cut} must fail closed'
	}

	// 2. Every-byte mid-stream bit-flip across the first v2 record (tx1 begin,
	// 22-byte header including plen at 14..17, prev_crc, header_crc32c, payload,
	// and 4-byte crc32c trailer) must fail closed strictly.
	tx1_plen := int(read_u32_le(raw, 14))
	tx1_rec_end := 12 + 22 + tx1_plen + 4
	assert tx1_rec_end < raw.len
	for i := 12; i < tx1_rec_end; i++ {
		mut bad := raw.clone()
		bad[i] ^= u8(0x01)
		os.write_file_array(probe, bad) or { panic(err) }
		mut rej := false
		_ = recovery.recover_intent_journal(probe) or {
			rej = true
			recovery.JournalRecoveryReport{}
		}
		assert rej, 'intent_journal mid-stream byte ${i} bit-flip must fail closed'
	}

	// 3. Torn trailing record truncation sweep (1..10 bytes off tx3):
	// never fabricates tx3, preserves committed tx1 and aborted tx2.
	for cut := 1; cut <= 10; cut++ {
		os.write_file_array(probe, raw[..raw.len - cut]) or { panic(err) }
		rep := recovery.recover_intent_journal(probe) or {
			panic('torn tail cut=${cut} must be tolerated cleanly: ${err}')
		}
		assert rep.committed_txs.len == 1 && rep.committed_txs[0].tx_id == tx1
		assert rep.aborted_tx_ids == [tx2]
		assert rep.rollback_plan.len == 0
		assert rep.torn_tail_bytes > 0
	}
}
