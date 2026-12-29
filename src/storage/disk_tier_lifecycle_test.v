// Scope: L1.3a storage lifecycle tests for baseline-relative WAL compaction valve,
// bounded LRU segment FD pool with (st_dev, st_ino) validation, and flock-coordinated
// stale generation garbage collection.
module storage

import os
import sys

fn test_wal_compaction_valve_baseline_relative_and_overflow_safe() {
	mut valve := new_wal_compaction_valve(1024, 2, 1)
	assert valve.threshold_bytes() == 1024
	assert !valve.should_compact(1023)
	assert valve.should_compact(1024)

	// After compacting a large 10 MiB valid store, threshold scales relative to baseline.
	ten_mb := u64(10 * 1024 * 1024)
	valve.record_compacted(ten_mb)
	assert valve.threshold_bytes() == ten_mb * 2
	assert !valve.should_compact(ten_mb + 1024)
	assert valve.should_compact(ten_mb * 2)

	// Overflow-safe saturating math near u64 max.
	valve.record_compacted(~u64(0) - 10)
	assert valve.threshold_bytes() == ~u64(0)
	assert valve.should_compact(~u64(0))

	// Non-divisible ratio uses exact ceil(baseline * extra_num / den): ceil(10 * 1 / 3) = 4.
	mut ceil_valve := new_wal_compaction_valve(1, 4, 3)
	ceil_valve.record_compacted(10)
	assert ceil_valve.threshold_bytes() == 14
}

fn test_bounded_seg_fd_pool_lru_and_inode_replacement_detection() {
	dir := os.join_path(os.temp_dir(), 'es_l13a_fdpool_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}

	mut pool := new_bounded_seg_fd_pool(2)
	in_flight := map[int]int{}
	mut paths := []string{}
	mut fds := []int{}
	for i in 0 .. 3 {
		p := os.join_path(dir, 'seg_${i}.bin')
		os.write_file(p, 'seg_${i}_data') or { panic(err) }
		fd := C.open(&char(p.str), C.O_RDONLY | disk_open_safe_flags, u32(0))
		assert fd >= 0
		dev, ino := stat_fd_identity(fd) or { panic(err) }
		ev := pool.insert(i, fd, dev, ino, in_flight)
		if i == 2 {
			assert ev.len == 1
			assert ev[0] == 0
		}
		paths << p
		fds << fd
	}
	assert pool.entries.len == 2
	assert 0 !in pool.entries
	assert 1 in pool.entries
	assert 2 in pool.entries
	assert (pool.get_validated(1, paths[1]) or { -1 }) == fds[1]

	// Replace seg_1 on disk via atomic rename -> new inode must invalidate cached FD.
	tmp_rep := os.join_path(dir, 'seg_1_new.bin')
	os.write_file(tmp_rep, 'seg_1_replaced_payload') or { panic(err) }
	os.mv(tmp_rep, paths[1]) or { panic(err) }
	assert (pool.get_validated(1, paths[1]) or { -1 }) == -1
	assert 1 !in pool.entries
	assert pool.stale == 1

	// Clean up via evict_lru_one (which closes fds[2]), then verify clear_unlocked empties remaining pool entries.
	assert pool.evict_lru_one(in_flight) == 2
	assert pool.entries.len == 0
	pool.entries[99] = FdPoolEntry{
		seg_id: 99
		fd:     -1
	}
	assert pool.entries.len == 1
	pool.clear_unlocked()
	assert pool.entries.len == 0
	assert 99 !in pool.entries
}

fn test_gc_stale_generations_flock_preserves_active_and_skips_when_locked() {
	dir := os.join_path(os.temp_dir(), 'es_l13a_gengc_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}

	active := 'gen_0000000000000002'
	os.write_file(os.join_path(dir, 'gen_0000000000000001.bin'), 'stale1') or { panic(err) }
	os.write_file(os.join_path(dir, 'gen_0000000000000002.bin'), 'active_main') or { panic(err) }
	os.write_file(os.join_path(dir, 'gen_0000000000000002'), 'active_exact') or { panic(err) }
	os.write_file(os.join_path(dir, 'keep_other.bin'), 'other') or { panic(err) }

	// When another holder holds .gen_gc.lock, GC skips cleanly (returns 0, removes nothing).
	lock_path := os.join_path(dir, '.gen_gc.lock')
	lfd := C.open(&char(lock_path.str), C.O_RDWR | C.O_CREAT | disk_open_safe_flags, u32(0o600))
	assert lfd >= 0
	assert sys.flock(lfd, disk_lock_ex | disk_lock_nb) == 0
	skipped := gc_stale_generations(dir, active) or { panic(err) }
	assert skipped == 0
	assert os.exists(os.join_path(dir, 'gen_0000000000000001.bin'))
	assert sys.flock(lfd, disk_lock_un) == 0
	assert C.close(lfd) == 0

	// Once lock released, stale gen removed, active gen and non-gen files preserved.
	removed := gc_stale_generations(dir, active) or { panic(err) }
	assert removed == 1
	assert !os.exists(os.join_path(dir, 'gen_0000000000000001.bin'))
	assert os.exists(os.join_path(dir, 'gen_0000000000000002.bin'))
	assert os.exists(os.join_path(dir, 'gen_0000000000000002'))
	assert os.exists(os.join_path(dir, 'keep_other.bin'))
}

fn test_wal_compaction_valve_pause_truncate_and_abort() {
	mut valve := new_wal_compaction_valve(1024, 2, 1)
	ten_mb := u64(10 * 1024 * 1024)
	valve.record_compacted(ten_mb)
	assert valve.pause_threshold_bytes() == ten_mb * 2
	assert valve.truncate_threshold_bytes() == ten_mb * 4

	assert (valve.gate_writer(ten_mb * 2 - 1) or { panic(err) }) == .normal
	assert !valve.writers_paused
	assert (valve.gate_writer(ten_mb * 2) or { panic(err) }) == .pause_writers
	assert valve.writers_paused
	assert (valve.gate_writer(ten_mb * 4) or { panic(err) }) == .force_truncate
	assert valve.writers_paused

	// Post-truncate WAL remaining >= 4x latches WAL_VALVE_ABORT fail-closed.
	mut stuck_abort := false
	valve.record_truncate_result(true, ten_mb, ten_mb * 4) or {
		stuck_abort = err.msg().contains(wal_valve_abort_code)
	}
	assert stuck_abort
	assert valve.aborted
	assert valve.evaluate(0) == .abort_fail_closed
	mut gated_err := false
	_ = valve.gate_writer(0) or {
		gated_err = err.msg().contains(wal_valve_abort_code)
		WalValveState.normal
	}
	assert gated_err
	// record_compacted must not clear an aborted latch silently.
	valve.record_compacted(1024)
	assert valve.aborted

	// Explicit successful truncate recovers valve to normal.
	valve.record_truncate_result(true, 1024, 512) or { panic(err) }
	assert !valve.aborted
	assert !valve.writers_paused
	assert (valve.gate_writer(512) or { panic(err) }) == .normal

	// Truncate error also latches WAL_VALVE_ABORT.
	mut fail_abort := false
	valve.record_truncate_result(false, 1024, 1024) or {
		fail_abort = err.msg().contains(wal_valve_abort_code)
	}
	assert fail_abort
	assert valve.aborted
}

fn test_session_generation_pin_protects_live_and_reaps_dead_or_stale_boot() {
	dir := os.join_path(os.temp_dir(), 'es_gen_pin_test_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}

	active := 'gen_0000000000000010'
	live_gen := 'gen_0000000000000001'
	dead_gen := 'gen_0000000000000002'
	boot_gen := 'gen_0000000000000003'
	for g in [active, live_gen, dead_gen, boot_gen] {
		os.write_file(os.join_path(dir, '${g}.bin'), g) or { panic(err) }
	}

	// Acquire a live pin for live_gen (current PID + current boot_id).
	mut pin := acquire_session_generation_pin(dir, live_gen) or { panic(err) }
	assert os.is_file(pin.pin_path)
	st := os.stat(pin.pin_path) or { panic(err) }
	assert (st.mode & 0o777) == 0o600

	// Write a dead-PID pin for dead_gen, a stale-boot-id pin (with current live PID)
	// for boot_gen, and a malformed pin file.
	pins_dir := os.join_path(dir, gen_pins_dir_name)
	cur_boot := read_linux_boot_id()
	dead_pin := os.join_path(pins_dir, '${dead_gen}.999999.dead.pin')
	stale_boot_pin := os.join_path(pins_dir, '${boot_gen}.${os.getpid()}.oldboot.pin')
	bad_pin := os.join_path(pins_dir, 'corrupt.pin')
	os.write_file(dead_pin, 'gen=${dead_gen}\npid=999999\nboot_id=${cur_boot}\n') or { panic(err) }
	os.write_file(stale_boot_pin, 'gen=${boot_gen}\npid=${os.getpid()}\nboot_id=00000000-0000-0000-0000-000000000000\n') or {
		panic(err)
	}
	os.write_file(bad_pin, 'garbage-without-fields\n') or { panic(err) }

	// GC must preserve active + live_gen, reap dead/stale/malformed pins, and remove dead_gen + boot_gen.
	removed := gc_stale_generations(dir, active) or { panic(err) }
	assert removed == 2
	assert os.exists(os.join_path(dir, '${active}.bin'))
	assert os.exists(os.join_path(dir, '${live_gen}.bin'))
	assert !os.exists(os.join_path(dir, '${dead_gen}.bin'))
	assert !os.exists(os.join_path(dir, '${boot_gen}.bin'))
	assert os.exists(pin.pin_path)
	assert !os.exists(dead_pin)
	assert !os.exists(stale_boot_pin)
	assert !os.exists(bad_pin)

	// Releasing live pin allows subsequent GC to reclaim live_gen.
	pin.release() or { panic(err) }
	assert pin.released
	assert !os.exists(pin.pin_path)
	removed2 := gc_stale_generations(dir, active) or { panic(err) }
	assert removed2 == 1
	assert !os.exists(os.join_path(dir, '${live_gen}.bin'))

	// DiskTier namespace hash wiring acquires and releases generation pin cleanly.
	mut dt := new_disk_tier(dir, 4)
	dt.set_namespace_hash(u64(0x42))
	assert !dt.gen_pin.released
	assert os.is_file(dt.gen_pin.pin_path)
	pinned_path := dt.gen_pin.pin_path
	dt.close_all()
	assert dt.gen_pin.released
	assert !os.exists(pinned_path)
}

fn test_atomic_exchange_files_and_safe_spill_verification() {
	dir := os.join_path(os.temp_dir(), 'es_swap_and_safe_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}

	path_a := os.join_path(dir, 'a.bin')
	path_b := os.join_path(dir, 'b.bin')
	os.write_file(path_a, 'alpha-payload') or { panic(err) }
	os.write_file(path_b, 'beta-payload') or { panic(err) }
	atomic_exchange_files(path_a, path_b) or { panic(err) }
	assert (os.read_file(path_a) or { panic(err) }) == 'beta-payload'
	assert (os.read_file(path_b) or { panic(err) }) == 'alpha-payload'

	// Reject self-exchange, missing file, symlink, and directory.
	mut self_err := false
	atomic_exchange_files(path_a, path_a) or { self_err = true }
	assert self_err

	mut miss_err := false
	atomic_exchange_files(path_a, os.join_path(dir, 'missing.bin')) or { miss_err = true }
	assert miss_err

	sym_path := os.join_path(dir, 'sym.bin')
	os.symlink(path_a, sym_path) or { panic(err) }
	mut sym_err := false
	atomic_exchange_files(path_a, sym_path) or { sym_err = true }
	assert sym_err

	sub_dir := os.join_path(dir, 'subdir')
	os.mkdir_all(sub_dir) or { panic(err) }
	mut dir_err := false
	atomic_exchange_files(path_a, sub_dir) or { dir_err = true }
	assert dir_err

	// Safe q4state write (mode 0600 + cold readback verify) and symlink read refusal.
	q4_path := os.join_path(dir, 'sess.q4state')
	write_q4state_vault(q4_path, 'fp-m', 'fp-t', 'rel-1', [u32(1), 2], 'payload-ok'.bytes()) or {
		panic(err)
	}
	q4_st := os.stat(q4_path) or { panic(err) }
	assert (q4_st.mode & 0o777) == 0o600
	q4_sym := os.join_path(dir, 'sym.q4state')
	os.symlink(q4_path, q4_sym) or { panic(err) }
	mut q4_sym_err := false
	_ = read_q4state_vault_checked(q4_sym, 'fp-m', 'fp-t', 'rel-1') or {
		q4_sym_err = true
		[]u32{}, []u8{}
	}
	assert q4_sym_err

	// Direct negative test for verify_cold_readback_sha256 digest mismatch.
	vfd := C.open(&char(q4_path.str), C.O_RDONLY | disk_open_safe_flags, u32(0))
	assert vfd >= 0
	bad_sha := [32]u8{}
	mut bad_rb_err := false
	verify_cold_readback_sha256(vfd, u64(q4_st.size), bad_sha, false, 'neg_test') or {
		bad_rb_err = err.msg().contains('SHA-256 mismatch')
	}
	assert C.close(vfd) == 0
	assert bad_rb_err

	// probe_volume must leave zero leftover temporary probe files.
	_ = probe_volume(dir)
	for entry in (os.ls(dir) or { panic(err) }) {
		assert !entry.starts_with('.disk_tier_probe')
	}

	// write_o_direct_snapshot_checked + cold readback verify + overwrite + tamper reject.
	snap_path := os.join_path(dir, 'snap.odir')
	snap_payload := 'odirect-cold-readback-check-0123456789abcdef'.bytes()
	_ = write_o_direct_snapshot_checked(snap_path, snap_payload) or { panic(err) }
	snap_st := os.stat(snap_path) or { panic(err) }
	assert (snap_st.mode & 0o777) == 0o600
	got_snap := read_o_direct_snapshot_checked(snap_path) or { panic(err) }
	assert got_snap == snap_payload
	// Overwrite existing snapshot exercises RENAME_EXCHANGE path.
	snap_payload2 := 'odirect-cold-readback-overwrite-payload'.bytes()
	_ = write_o_direct_snapshot_checked(snap_path, snap_payload2) or { panic(err) }
	got_snap2 := read_o_direct_snapshot_checked(snap_path) or { panic(err) }
	assert got_snap2 == snap_payload2
	for entry in (os.ls(dir) or { panic(err) }) {
		assert !entry.ends_with('.tmp')
	}
	mut bad_snap := os.read_bytes(snap_path) or { panic(err) }
	bad_snap[56] ^= u8(0x04)
	os.write_file_array(snap_path, bad_snap) or { panic(err) }
	mut snap_tamper_err := false
	_ = read_o_direct_snapshot_checked(snap_path) or {
		snap_tamper_err = true
		[]u8{}
	}
	assert snap_tamper_err
}
