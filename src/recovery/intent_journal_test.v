// Intent-logged crash recovery WAL journal unit & crash-replay proofs.
// Targets: new_intent_journal, begin_intent, commit_intent, abort_intent,
// recover_intent_journal (LIFO rollback + torn tail vs mid-stream corruption),
// compact (.tmp+fsync+rename), and live wiring in RecoveryManager.
module recovery

import os

fn make_temp_wal_path(tag string) string {
	dir := os.join_path(os.temp_dir(), 'es_intent_wal_test_${os.getpid()}_${tag}')
	os.mkdir_all(dir) or {}
	return os.join_path(dir, 'intent.wal')
}

fn test_intent_journal_commit_abort_and_lifo_crash_rollback() {
	path := make_temp_wal_path('lifo')
	defer {
		os.rmdir_all(os.dir(path)) or {}
	}
	mut j := new_intent_journal(path) or { panic(err) }

	// tx1: committed.
	tx1 := j.begin_intent(.state_mutation, 'key_a', 'old_a'.bytes(), 'new_a'.bytes()) or {
		panic(err)
	}
	j.commit_intent(tx1) or { panic(err) }

	// tx2: aborted.
	tx2 := j.begin_intent(.state_mutation, 'key_b', 'old_b'.bytes(), 'new_b'.bytes()) or {
		panic(err)
	}
	j.abort_intent(tx2, 'io_error') or { panic(err) }

	// tx3 & tx4: uncommitted (simulated crash before commit/abort).
	tx3 := j.begin_intent(.quarantine_file, 'shard_0', 'before_0'.bytes(), 'after_0'.bytes()) or {
		panic(err)
	}
	tx4 := j.begin_intent(.quarantine_file, 'shard_1', 'before_1'.bytes(), 'after_1'.bytes()) or {
		panic(err)
	}
	assert tx4 > tx3

	// Double commit/abort fails closed.
	mut dup_commit := false
	j.commit_intent(tx1) or { dup_commit = true }
	assert dup_commit

	rep := recover_intent_journal(path) or { panic(err) }
	assert rep.committed_txs.len == 1 && rep.committed_txs[0].tx_id == tx1
	assert rep.aborted_tx_ids.len == 1 && rep.aborted_tx_ids[0] == tx2
	assert rep.torn_tail_bytes == 0
	assert rep.highest_tx_id == tx4
	// Deterministic LIFO rollback order: tx4 first, then tx3.
	assert rep.rollback_plan.len == 2
	assert rep.rollback_plan[0].tx_id == tx4
	assert rep.rollback_plan[0].target_key == 'shard_1'
	assert rep.rollback_plan[0].restore_state.bytestr() == 'before_1'
	assert rep.rollback_plan[1].tx_id == tx3
	assert rep.rollback_plan[1].target_key == 'shard_0'
	assert rep.rollback_plan[1].restore_state.bytestr() == 'before_0'
}

fn test_intent_journal_torn_tail_tolerated_but_midstream_corruption_fails_closed() {
	path := make_temp_wal_path('torn')
	defer {
		os.rmdir_all(os.dir(path)) or {}
	}
	mut j := new_intent_journal(path) or { panic(err) }
	tx1 := j.begin_intent(.fault_job, 'job_1', 'v0'.bytes(), 'v1'.bytes()) or { panic(err) }
	j.commit_intent(tx1) or { panic(err) }
	tx2 := j.begin_intent(.fault_job, 'job_2', 'v2'.bytes(), 'v3'.bytes()) or { panic(err) }
	j.commit_intent(tx2) or { panic(err) }

	// Append 7 bytes of torn partial tail record -> recovery tolerates tail cleanly.
	mut raw := os.read_bytes(path) or { panic(err) }
	valid_len := raw.len
	raw << [u8(1), 2, 100, 0, 0, 0, 9]
	os.write_file_array(path, raw) or { panic(err) }
	rep := recover_intent_journal(path) or { panic(err) }
	assert rep.committed_txs.len == 2
	assert rep.valid_bytes == u64(valid_len)
	assert rep.torn_tail_bytes == 7

	// Corrupt a byte in the FIRST record (mid-stream) -> must fail closed!
	mut bad := raw[..valid_len].clone()
	bad[intent_wal_header_len + 15] ^= u8(0xff)
	os.write_file_array(path, bad) or { panic(err) }
	mut failed := false
	_ = recover_intent_journal(path) or {
		failed = true
		JournalRecoveryReport{}
	}
	assert failed
}

fn test_intent_journal_atomic_compaction_and_live_recovery_manager_wiring() {
	path := make_temp_wal_path('compact')
	dir := os.dir(path)
	defer {
		os.rmdir_all(dir) or {}
	}
	mut mgr := new_recovery_manager_durable(dir, path) or { panic(err) }
	_ = mgr.contain_job_fault(42, 'decode', 'nan_detected')
	mgr.clear_job_fault(42)

	// Log and abort several noisy transactions to bloat WAL before compaction.
	for i := 0; i < 6; i++ {
		tx := mgr.journal.begin_intent(.state_mutation, 'tmp_${i}', []u8{len: 128, init: u8(0x41)},
			[]u8{len: 128, init: u8(0x42)}) or { panic(err) }
		mgr.journal.abort_intent(tx, 'aborted_noise') or { panic(err) }
	}
	cstats := mgr.compact_intent_journal() or { panic(err) }
	assert cstats.kept_committed == 2
	assert cstats.dropped_records == 6
	assert cstats.after_bytes < cstats.before_bytes
	assert cstats.compaction_count == 1

	// Re-recover compacted WAL: 2 committed, 0 aborted, 0 rollback, 0 torn tail.
	rep := recover_intent_journal(path) or { panic(err) }
	assert rep.committed_txs.len == 2
	assert rep.aborted_tx_ids.len == 0
	assert rep.rollback_plan.len == 0
	assert rep.torn_tail_bytes == 0
}

fn test_intent_journal_rejects_crafted_overflow_lengths() {
	// Crafted klen = 0x7fffffff (would wrap pos + klen negative in unchecked 32-bit int).
	mut p_klen := []u8{}
	wal_append_u32_le(mut p_klen, u32(0x7fffffff))
	wal_append_u32_le(mut p_klen, u32(0))
	wal_append_u32_le(mut p_klen, u32(0))
	mut err_k := false
	_, _, _ = decode_begin_payload(p_klen) or {
		err_k = true
		'', []u8{}, []u8{}
	}
	assert err_k

	// Crafted blen = 0x7fffffff after valid 1-byte key.
	mut p_blen := []u8{}
	wal_append_u32_le(mut p_blen, u32(1))
	p_blen << u8(`k`)
	wal_append_u32_le(mut p_blen, u32(0x7fffffff))
	wal_append_u32_le(mut p_blen, u32(0))
	mut err_b := false
	_, _, _ = decode_begin_payload(p_blen) or {
		err_b = true
		'', []u8{}, []u8{}
	}
	assert err_b

	// Crafted alen = 0xffffffff after valid key and before_state.
	mut p_alen := []u8{}
	wal_append_u32_le(mut p_alen, u32(1))
	p_alen << u8(`k`)
	wal_append_u32_le(mut p_alen, u32(1))
	p_alen << u8(`b`)
	wal_append_u32_le(mut p_alen, u32(0xffffffff))
	mut err_a := false
	_, _, _ = decode_begin_payload(p_alen) or {
		err_a = true
		'', []u8{}, []u8{}
	}
	assert err_a
}

fn test_intent_journal_reopen_repairs_torn_tail_before_subsequent_append() {
	path := make_temp_wal_path('torn_reopen')
	defer {
		os.rmdir_all(os.dir(path)) or {}
	}
	mut j1 := new_intent_journal(path) or { panic(err) }
	tx1 := j1.begin_intent(.state_mutation, 'k1', 'b1'.bytes(), 'a1'.bytes()) or { panic(err) }
	j1.commit_intent(tx1) or { panic(err) }

	// Append torn partial tail bytes simulating crash mid-write.
	mut raw := os.read_bytes(path) or { panic(err) }
	raw << [u8(1), 5, 64, 0, 0, 0, 0xab]
	os.write_file_array(path, raw) or { panic(err) }

	// Reopen via new_intent_journal must repair/truncate the torn tail BEFORE
	// appending new intents so the next recovery sees both intents cleanly.
	mut j2 := new_intent_journal(path) or { panic(err) }
	tx2 := j2.begin_intent(.state_mutation, 'k2', 'b2'.bytes(), 'a2'.bytes()) or { panic(err) }
	j2.commit_intent(tx2) or { panic(err) }

	rep := recover_intent_journal(path) or { panic(err) }
	assert rep.torn_tail_bytes == 0
	assert rep.committed_txs.len == 2
	assert rep.committed_txs[0].target_key == 'k1'
	assert rep.committed_txs[1].target_key == 'k2'
}

fn test_intent_journal_committed_history_cap_across_1500_commits() {
	path := make_temp_wal_path('cap1500')
	defer {
		os.rmdir_all(os.dir(path)) or {}
	}
	// First verify in-memory journal cap across 1,600 commits without disk overhead.
	mut mem_j := new_intent_journal('') or { panic(err) }
	for i in 0 .. 1600 {
		tx := mem_j.begin_intent(.state_mutation, 'k_${i}', 'b'.bytes(), 'a'.bytes()) or {
			panic(err)
		}
		mem_j.commit_intent(tx) or { panic(err) }
		assert mem_j.committed_txs.len <= max_committed_history
	}
	assert mem_j.committed_txs.len == max_committed_history
	assert mem_j.committed_txs[0].target_key == 'k_${1600 - max_committed_history}'
	assert mem_j.committed_txs[max_committed_history - 1].target_key == 'k_1599'

	// Verify on-disk WAL + compact() keeps both RAM and compacted WAL strictly bounded.
	mut disk_j := new_intent_journal(path) or { panic(err) }
	for i in 0 .. max_committed_history + 40 {
		tx := disk_j.begin_intent(.state_mutation, 'd_${i}', 'b'.bytes(), 'a'.bytes()) or {
			panic(err)
		}
		disk_j.commit_intent(tx) or { panic(err) }
	}
	assert disk_j.committed_txs.len == max_committed_history
	cstats := disk_j.compact() or { panic(err) }
	assert cstats.kept_committed == max_committed_history
	rep := recover_intent_journal(path) or { panic(err) }
	assert rep.committed_txs.len == max_committed_history
	assert rep.committed_txs[0].target_key == 'd_40'
	assert rep.committed_txs[max_committed_history - 1].target_key == 'd_${max_committed_history + 39}'
}

fn test_l11b_symlink_reject_mode_0600_and_atomic_quarantine() {
	dir := os.join_path(os.temp_dir(), 'es_l11b_test_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}

	// Fresh WAL file must be created with mode 0600 and zero leftover .tmp files.
	wal_path := os.join_path(dir, 'journal.wal')
	mut j := new_intent_journal(wal_path) or { panic(err) }
	tx := j.begin_intent(.state_mutation, 'k', 'b'.bytes(), 'a'.bytes()) or { panic(err) }
	j.commit_intent(tx) or { panic(err) }
	st := os.stat(wal_path) or { panic(err) }
	assert (st.mode & 0o777) == 0o600, 'expected mode 0600, got 0o${st.mode & 0o777:o}'
	for name in os.ls(dir) or { panic(err) } {
		assert !name.ends_with('.tmp'), 'leftover temp file: ${name}'
	}

	// Symlink WAL must be rejected fail-closed by O_NOFOLLOW.
	wal_link := os.join_path(dir, 'journal_link.wal')
	os.symlink(wal_path, wal_link) or { panic(err) }
	mut wal_sym_err := false
	_ := recover_intent_journal(wal_link) or {
		wal_sym_err = true
		JournalRecoveryReport{}
	}
	assert wal_sym_err, 'expected O_NOFOLLOW to reject symlink WAL'

	// Symlink quarantine target must be rejected without moving target.
	real_file := os.join_path(dir, 'real.bin')
	os.write_file(real_file, 'payload') or { panic(err) }
	sym_file := os.join_path(dir, 'sym.bin')
	os.symlink(real_file, sym_file) or { panic(err) }
	backup_dir := os.join_path(dir, 'quarantine')
	mut q_sym_err := false
	_ := quarantine_corrupt_file(sym_file, backup_dir) or {
		q_sym_err = true
		''
	}
	assert q_sym_err, 'expected quarantine_corrupt_file to reject symlink'
	assert os.exists(real_file)
	assert os.exists(sym_file)

	// Valid unique temp paths must never collide across consecutive calls.
	t1 := wal_unique_temp_path(wal_path) or { panic(err) }
	t2 := wal_unique_temp_path(wal_path) or { panic(err) }
	assert t1 != t2
	assert t1.ends_with('.tmp')
}

fn build_raw_wal_header() []u8 {
	mut raw := intent_wal_magic.bytes()
	wal_append_u32_le(mut raw, intent_wal_version)
	return raw
}

fn append_raw_wal_rec_hdr(mut raw []u8, kind u8, op u8, plen u32, tx_id u64) {
	raw << kind
	raw << op
	wal_append_u32_le(mut raw, plen)
	wal_append_u64_le(mut raw, tx_id)
}

struct WalBadCase {
	payload  []u8
	want_err string
}

fn test_intent_journal_truncated_begin_prefix_and_directory_read_error() {
	dir := os.join_path(os.temp_dir(), 'es_intent_wal_prefix_test_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}

	// Reading a directory triggers sys.read EISDIR; sys.close succeeds so close_errno must be absent.
	mut dir_err_msg := ''
	_ := recover_intent_journal(dir) or {
		dir_err_msg = err.msg()
		JournalRecoveryReport{}
	}
	assert dir_err_msg.contains('read failed')
	assert !dir_err_msg.contains('close_errno=')

	path := os.join_path(dir, 'prefix.wal')
	// Valid truncated begin record (>= 18 bytes): klen=1, blen=1, alen=1, plen=15 (12+1+1+1).
	mut valid_torn := build_raw_wal_header()
	append_raw_wal_rec_hdr(mut valid_torn, wal_rec_begin, u8(IntentOpKind.state_mutation), u32(15),
		u64(1))
	wal_append_u32_le(mut valid_torn, u32(1))
	valid_torn << u8(`k`)
	wal_append_u32_le(mut valid_torn, u32(1))
	valid_torn << u8(`b`)
	wal_append_u32_le(mut valid_torn, u32(1))
	os.write_file_array(path, valid_torn) or { panic(err) }
	rep := recover_intent_journal(path) or { panic(err) }
	assert rep.torn_tail_bytes == u64(intent_rec_hdr_len + 14)

	// Mismatched declared plen=16 vs 12+1+1+1=15 must fail closed.
	mut bad_mismatch := build_raw_wal_header()
	append_raw_wal_rec_hdr(mut bad_mismatch, wal_rec_begin, u8(IntentOpKind.state_mutation), u32(16),
		u64(1))
	wal_append_u32_le(mut bad_mismatch, u32(1))
	bad_mismatch << u8(`k`)
	wal_append_u32_le(mut bad_mismatch, u32(1))
	bad_mismatch << u8(`b`)
	wal_append_u32_le(mut bad_mismatch, u32(1))
	os.write_file_array(path, bad_mismatch) or { panic(err) }
	mut mismatch_err := false
	_ := recover_intent_journal(path) or {
		mismatch_err = err.msg().contains('length mismatch')
		JournalRecoveryReport{}
	}
	assert mismatch_err

	// plen < 12, klen overflow, blen overflow, unknown kind, commit plen != 0, plen > max.
	mut c_short := build_raw_wal_header()
	append_raw_wal_rec_hdr(mut c_short, wal_rec_begin, u8(1), u32(11), u64(1))
	c_short << [u8(0), 0, 0, 0]

	mut c_klen := build_raw_wal_header()
	append_raw_wal_rec_hdr(mut c_klen, wal_rec_begin, u8(1), u32(15), u64(1))
	wal_append_u32_le(mut c_klen, u32(5))

	mut c_blen := build_raw_wal_header()
	append_raw_wal_rec_hdr(mut c_blen, wal_rec_begin, u8(1), u32(15), u64(1))
	wal_append_u32_le(mut c_blen, u32(1))
	c_blen << u8(`k`)
	wal_append_u32_le(mut c_blen, u32(4))

	mut c_kind := build_raw_wal_header()
	append_raw_wal_rec_hdr(mut c_kind, u8(99), u8(1), u32(0), u64(1))
	c_kind << [u8(0), 0, 0, 0]

	mut c_commit := build_raw_wal_header()
	append_raw_wal_rec_hdr(mut c_commit, wal_rec_commit, u8(1), u32(1), u64(1))
	c_commit << [u8(0), 0, 0, 0]

	mut c_max := build_raw_wal_header()
	append_raw_wal_rec_hdr(mut c_max, wal_rec_begin, u8(1), intent_max_payload_bytes + u32(1), u64(1))
	c_max << [u8(0), 0, 0, 0]

	bad_cases := [
		WalBadCase{
			payload:  c_short
			want_err: 'corrupt begin payload length 11 (< 12)'
		},
		WalBadCase{
			payload:  c_klen
			want_err: 'corrupt begin target_key length 5 exceeds payload_len 15'
		},
		WalBadCase{
			payload:  c_blen
			want_err: 'corrupt begin before_state length 4 exceeds payload_len 15'
		},
		WalBadCase{
			payload:  c_kind
			want_err: 'unknown record kind 99'
		},
		WalBadCase{
			payload:  c_commit
			want_err: 'corrupt commit payload length 1'
		},
		WalBadCase{
			payload:  c_max
			want_err: 'corrupt payload length ${intent_max_payload_bytes + u32(1)} > max ${intent_max_payload_bytes}'
		},
	]
	for bc in bad_cases {
		os.write_file_array(path, bc.payload) or { panic(err) }
		mut got_err := ''
		_ := recover_intent_journal(path) or {
			got_err = err.msg()
			JournalRecoveryReport{}
		}
		assert got_err.contains(bc.want_err), 'expected error containing "${bc.want_err}", got "${got_err}"'
	}
}

fn test_intent_journal_invalid_op_raw_abort_cap_and_broken_backup() {
	dir := os.join_path(os.temp_dir(), 'es_intent_wal_op_cap_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}

	// 1. Valid-CRC32C begin record with op_raw=255 MUST fail closed before IntentOpKind conversion.
	bad_op_path := os.join_path(dir, 'bad_op.wal')
	mut bad_op := build_raw_wal_header()
	bad_payload := encode_begin_payload('k', 'b'.bytes(), 'a'.bytes())
	bad_op << encode_wal_record(wal_rec_begin, u8(255), u64(1), bad_payload)
	os.write_file_array(bad_op_path, bad_op) or { panic(err) }
	mut bad_op_err := ''
	_ := recover_intent_journal(bad_op_path) or {
		bad_op_err = err.msg()
		JournalRecoveryReport{}
	}
	assert bad_op_err.contains('invalid op_kind 255'), 'got: ${bad_op_err}'

	// 2. Corrupt WAL opened via new_intent_journal writes a .broken backup and fails closed.
	mut opened_bad := false
	_ := new_intent_journal(bad_op_path) or {
		opened_bad = err.msg().contains('invalid op_kind 255')
		IntentJournal{}
	}
	assert opened_bad
	broken_path := '${bad_op_path}.broken'
	assert os.exists(broken_path)
	assert (os.read_bytes(broken_path) or { panic(err) }) == bad_op

	// 3. Oversized wal_rec_abort reason is rejected on replay; abort_intent caps writes cleanly.
	abort_bad_path := os.join_path(dir, 'bad_abort.wal')
	mut bad_abort := build_raw_wal_header()
	bad_abort << encode_wal_record(wal_rec_abort, u8(IntentOpKind.state_mutation), u64(1),
		[]u8{len: int(intent_max_abort_reason_bytes) + 1, init: u8(`x`)})
	os.write_file_array(abort_bad_path, bad_abort) or { panic(err) }
	mut abort_err := ''
	_ := recover_intent_journal(abort_bad_path) or {
		abort_err = err.msg()
		JournalRecoveryReport{}
	}
	assert abort_err.contains('corrupt abort reason length'), 'got: ${abort_err}'

	abort_ok_path := os.join_path(dir, 'ok_abort.wal')
	mut j := new_intent_journal(abort_ok_path) or { panic(err) }
	tx := j.begin_intent(.state_mutation, 'k', 'b'.bytes(), 'a'.bytes()) or { panic(err) }
	// Multi-byte UTF-8 reason crossing intent_max_abort_reason_bytes must truncate on a rune boundary.
	utf8_reason := 'a'.repeat(int(intent_max_abort_reason_bytes) - 1) + '😀' + 'z'.repeat(100)
	trunc_utf8 := wal_truncate_utf8_safe(utf8_reason, int(intent_max_abort_reason_bytes))
	assert trunc_utf8.len == int(intent_max_abort_reason_bytes) - 1
	assert trunc_utf8.ends_with('a')
	j.abort_intent(tx, utf8_reason) or { panic(err) }
	rep_ok := recover_intent_journal(abort_ok_path) or { panic(err) }
	assert rep_ok.aborted_tx_ids == [tx]

	// 4. Torn tail WAL rotates bounded .broken..broken.3 backups preserving exact newest-first contents.
	torn_path := os.join_path(dir, 'torn.wal')
	mut jt := new_intent_journal(torn_path) or { panic(err) }
	tx_t := jt.begin_intent(.state_mutation, 'kt', 'b'.bytes(), 'a'.bytes()) or { panic(err) }
	jt.commit_intent(tx_t) or { panic(err) }
	mut rounds := [][]u8{}
	for round in 0 .. intent_max_broken_backups + 2 {
		mut raw := os.read_bytes(torn_path) or { panic(err) }
		raw << [u8(wal_rec_begin), u8(IntentOpKind.state_mutation), 64, 0, 0, 0, u8(round)]
		rounds << raw.clone()
		os.write_file_array(torn_path, raw) or { panic(err) }
		_ = new_intent_journal(torn_path) or { panic(err) }
		assert os.exists('${torn_path}.broken')
		assert (os.read_bytes('${torn_path}.broken') or { panic(err) }) == raw
	}
	assert (os.read_bytes('${torn_path}.broken') or { panic(err) }) == rounds[rounds.len - 1]
	assert (os.read_bytes('${torn_path}.broken.1') or { panic(err) }) == rounds[rounds.len - 2]
	assert (os.read_bytes('${torn_path}.broken.2') or { panic(err) }) == rounds[rounds.len - 3]
	assert (os.read_bytes('${torn_path}.broken.3') or { panic(err) }) == rounds[rounds.len - 4]
	assert !os.exists('${torn_path}.broken.${intent_max_broken_backups}')
	rep_t := recover_intent_journal(torn_path) or { panic(err) }
	assert rep_t.torn_tail_bytes == 0
	assert rep_t.committed_txs.len == 1

	// 5. Symlink .broken slot fails closed without touching symlink target.
	sym_dir := os.join_path(dir, 'sym_slot')
	os.mkdir_all(sym_dir) or { panic(err) }
	victim := os.join_path(sym_dir, 'victim.dat')
	os.write_file(victim, 'keep-me') or { panic(err) }
	sym_wal := os.join_path(sym_dir, 's.wal')
	os.symlink(victim, '${sym_wal}.broken') or { panic(err) }
	mut sym_err := ''
	_ := wal_save_broken_backup(sym_wal, sym_dir, 'new-bad'.bytes()) or {
		sym_err = err.msg()
		''
	}
	assert sym_err.contains('symlink backup slot'), 'got: ${sym_err}'
	assert (os.read_file(victim) or { panic(err) }) == 'keep-me'

	// 6. Over-32 MiB WAL fails closed in new_intent_journal and caps .broken backup to 32 MiB.
	big_path := os.join_path(dir, 'big.wal')
	mut big_data := []u8{len: intent_max_broken_backup_bytes + 1024, init: u8(0x41)}
	os.write_file_array(big_path, big_data) or { panic(err) }
	mut big_err := ''
	_ := new_intent_journal(big_path) or {
		big_err = err.msg()
		IntentJournal{}
	}
	assert big_err.contains('byte cap'), 'got: ${big_err}'
	assert os.exists('${big_path}.broken')
	assert os.file_size('${big_path}.broken') == u64(intent_max_broken_backup_bytes)
}
