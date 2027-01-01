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

	// Exact division boundary: baseline == ~u64(0) / extra_num must NOT saturate early.
	exact_boundary := WalCompactionValve{
		baseline_bytes:   ~u64(0) / 2
		growth_ratio_num: 6
		growth_ratio_den: 4
		min_growth_bytes: default_wal_valve_min_growth_bytes
	}
	assert exact_boundary.threshold_bytes() == u64(0xbfff_ffff_ffff_ffff)

	// min_growth_bytes == 0 must fall back to default_wal_valve_min_growth_bytes (kills line 89 > -> >=).
	zero_min := WalCompactionValve{
		baseline_bytes:   1000
		growth_ratio_num: 1
		growth_ratio_den: 1
		min_growth_bytes: 0
	}
	assert zero_min.threshold_bytes() == 1000 + default_wal_valve_min_growth_bytes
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

	// Verify remove_without_close drops the entry while leaving the underlying FD open.
	rwc_path := os.join_path(dir, 'seg_rwc.bin')
	os.write_file(rwc_path, 'rwc_payload') or { panic(err) }
	rwc_fd := C.open(&char(rwc_path.str), C.O_RDONLY | disk_open_safe_flags, u32(0))
	assert rwc_fd >= 0
	rwc_dev, rwc_ino := stat_fd_identity(rwc_fd) or { panic(err) }
	pool.insert(7, rwc_fd, rwc_dev, rwc_ino, in_flight)
	assert 7 in pool.entries
	pool.remove_without_close(7)
	assert 7 !in pool.entries
	still_dev, still_ino := stat_fd_identity(rwc_fd) or { panic('remove_without_close must not close fd: ${err}') }
	assert still_dev == rwc_dev && still_ino == rwc_ino
	assert C.close(rwc_fd) == 0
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
	// Removing pin file externally before release() must remain ENOENT-idempotent.
	mut ghost_pin := acquire_session_generation_pin(dir, live_gen) or { panic(err) }
	os.rm(ghost_pin.pin_path) or { panic(err) }
	assert !ghost_pin.released
	ghost_pin.release() or { panic(err) }
	assert ghost_pin.released
	mut fsync_pin_err := ''
	fsync_pins_dir_checked(-1, dir) or { fsync_pin_err = err.msg() }
	assert fsync_pin_err.contains('SessionGenerationPin.release: fsync pins dir failed')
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

	// Reject self-exchange, missing file, symlink, and directory — naming the exact bad path.
	mut self_err := false
	atomic_exchange_files(path_a, path_a) or { self_err = true }
	assert self_err

	missing_path := os.join_path(dir, 'missing.bin')
	mut miss_err_b := ''
	atomic_exchange_files(path_a, missing_path) or { miss_err_b = err.msg() }
	assert miss_err_b.contains(missing_path) && !miss_err_b.contains(path_a)
	mut miss_err_a := ''
	atomic_exchange_files(missing_path, path_b) or { miss_err_a = err.msg() }
	assert miss_err_a.contains(missing_path) && !miss_err_a.contains(path_b)

	sym_path := os.join_path(dir, 'sym.bin')
	os.symlink(path_a, sym_path) or { panic(err) }
	mut sym_err_b := ''
	atomic_exchange_files(path_a, sym_path) or { sym_err_b = err.msg() }
	assert sym_err_b.contains(sym_path) && !sym_err_b.contains(path_a)
	mut sym_err_a := ''
	atomic_exchange_files(sym_path, path_b) or { sym_err_a = err.msg() }
	assert sym_err_a.contains(sym_path) && !sym_err_a.contains(path_b)

	sub_dir := os.join_path(dir, 'subdir')
	os.mkdir_all(sub_dir) or { panic(err) }
	mut dir_err_b := ''
	atomic_exchange_files(path_a, sub_dir) or { dir_err_b = err.msg() }
	assert dir_err_b.contains(sub_dir) && !dir_err_b.contains(path_a)
	mut dir_err_a := ''
	atomic_exchange_files(sub_dir, path_b) or { dir_err_a = err.msg() }
	assert dir_err_a.contains(sub_dir) && !dir_err_a.contains(path_b)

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

fn test_unlinked_kv_spill_evicted_error_and_in_flight_fd_pin() {
	dir := '/tmp/es_kv_spill_k2_${os.getpid()}'
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}
	mut store := open_unlinked_kv_spill_store(UnlinkedKvSpillConfig{
		dir:               dir
		min_free_bytes:    u64(4096)
		crc_window_bytes:  u64(4096)
		segment_max_bytes: u64(4096)
	}) or { panic(err) }
	defer {
		store.close()
	}
	payload := []u8{len: 4096, init: u8(0x5a)}
	// Fill segment 0 and rotate past kv_spill_default_max_segments to evict prefix 100.
	_ = store.spill_prefix_layers(u64(100), [payload]) or { panic(err) }
	for i := 1; i <= kv_spill_default_max_segments; i++ {
		_ = store.spill_prefix_layers(u64(100 + i), [payload]) or { panic(err) }
	}
	// Evicted prefix must return a distinguishable 'evicted' error, distinct from unknown prefix.
	mut got_evicted := false
	_ = store.restore_prefix_layers(u64(100)) or {
		got_evicted = err.msg().contains('evicted')
		[][]u8{}
	}
	assert got_evicted, 'expected distinguishable evicted error for evicted prefix 100'
	mut got_unknown := false
	_ = store.restore_prefix_layers(u64(999999)) or {
		got_unknown = err.msg().contains('unknown prefix_id') && !err.msg().contains('evicted')
		[][]u8{}
	}
	assert got_unknown, 'expected unknown prefix_id error for never-spilled prefix'

	// Re-spilling an evicted prefix clears its evicted tombstone and restores cleanly.
	_ = store.spill_prefix_layers(u64(100), [payload]) or { panic(err) }
	restored := store.restore_prefix_layers(u64(100)) or { panic(err) }
	assert restored.len == 1 && restored[0] == payload

	// Simulate an in-flight restore pinning the active segment across close_segment_fd_locked.
	store.mu.@lock()
	sid := store.active_seg_id
	mut seg := store.segments[sid] or { panic('missing active segment') }
	sgen := seg.generation
	seg.in_flight = 1
	store.segments[sid] = seg
	store.close_segment_fd_locked(sid)
	pinned := store.segments[sid] or { panic('segment closed while in_flight > 0') }
	assert pinned.pending_close && pinned.in_flight == 1
	store.release_segment_read_locked(sid, sgen)
	assert sid !in store.segments, 'segment must close once final in_flight reader releases'
	store.mu.unlock()
}

fn test_unlinked_kv_spill_no_ftruncate_while_in_flight_and_evict_gen_isolation() {
	dir := '/tmp/es_kv_spill_k2_gen_${os.getpid()}'
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}
	mut store := open_unlinked_kv_spill_store(UnlinkedKvSpillConfig{
		dir:               dir
		min_free_bytes:    u64(4096)
		crc_window_bytes:  u64(4096)
		segment_max_bytes: u64(16384)
	}) or { panic(err) }
	defer {
		store.close()
	}
	payload := []u8{len: 4096, init: u8(0x3c)}
	_ = store.spill_prefix_layers(u64(42), [payload]) or { panic(err) }

	// Empty records while active segment has next_offset > 0 and in_flight > 0:
	// spill must rotate instead of calling ftruncate(0) under the active reader.
	store.mu.@lock()
	old_sid := store.active_seg_id
	mut old_seg := store.segments[old_sid] or { panic('missing active segment') }
	old_gen := old_seg.generation
	old_fd := old_seg.fd
	old_seg.in_flight = 1
	store.segments[old_sid] = old_seg
	store.records.delete(u64(42))
	store.record_seg_ids.delete(u64(42))
	store.mu.unlock()

	_ = store.spill_prefix_layers(u64(43), [payload]) or { panic(err) }
	store.mu.@lock()
	assert store.active_seg_id != old_sid, 'spill must rotate when empty active segment has in_flight > 0'
	still_open := store.segments[old_sid] or { panic('old active segment closed while in_flight > 0') }
	assert still_open.pending_close && still_open.in_flight == 1
	rc_st, st := sys.fstat(old_fd)
	assert rc_st == 0 && st.size == 4096, 'active segment must not be ftruncated while in_flight > 0 (got size=${st.size})'
	store.release_segment_read_locked(old_sid, old_gen)
	assert old_sid !in store.segments, 'old active segment must close once final reader releases'

	// Generation isolation: stale wrap-around entry for prefix 42 must NOT evict newer gen tombstone.
	store.evicted_prefixes.clear()
	store.evicted_order.clear()
	store.evicted_head = 0
	store.evict_gen = 0
	store.mark_prefix_evicted_locked(u64(42))
	g1 := store.evicted_prefixes[u64(42)] or { panic('missing gen1 tombstone') }
	store.evicted_prefixes.delete(u64(42)) // simulated re-spill
	store.mark_prefix_evicted_locked(u64(42))
	g2 := store.evicted_prefixes[u64(42)] or { panic('missing gen2 tombstone') }
	assert g2 > g1
	// Pad ring to cap so next eviction wraps onto slot 0 (which holds stale {42, g1}).
	for store.evicted_order.len < kv_spill_default_max_records {
		store.evicted_order << EvictedPrefixSlot{
			prefix_id: u64(1000000 + store.evicted_order.len)
			gen:       u64(0)
		}
	}
	store.evicted_head = 0
	store.mark_prefix_evicted_locked(u64(999))
	assert (store.evicted_prefixes[u64(42)] or { 0 }) == g2, 'stale ring slot must not delete newer eviction generation'
	store.mu.unlock()
}

fn test_h53_scrub_cursor_checkpoint_resume_and_corrupt_fail_closed() {
	dir := os.join_path(os.temp_dir(), 'es_h53_scrub_ckpt_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}

	active := 'gen_99'
	os.write_file(os.join_path(dir, '${active}.bin'), 'keep-active') or { panic(err) }
	for i := 0; i < 10; i++ {
		os.write_file(os.join_path(dir, 'gen_${i:02}.bin'), 'stale_${i}') or { panic(err) }
	}

	// Pass 1: stop after 2 chunks (chunk_size=2 => gen_00..gen_03 deleted, cursor persisted).
	p1 := gc_stale_generations_with_chunk_limit(dir, active, 2, 2) or { panic(err) }
	assert !p1.completed
	assert !p1.resumed
	assert !p1.corrupt_reset
	assert p1.removed == 4
	assert p1.chunks_done == 2
	assert p1.next_chunk == 2
	assert p1.inspected_names == ['gen_00.bin', 'gen_01.bin', 'gen_02.bin', 'gen_03.bin']
	ckpt_path := os.join_path(dir, scrub_cursor_file)
	assert os.is_file(ckpt_path)
	st := os.stat(ckpt_path) or { panic(err) }
	assert (st.mode & 0o777) == 0o600
	for entry in (os.ls(dir) or { panic(err) }) {
		assert !entry.ends_with('.tmp'), 'leftover tmp file after checkpoint: ${entry}'
	}
	assert !os.exists(os.join_path(dir, 'gen_00.bin'))
	assert !os.exists(os.join_path(dir, 'gen_03.bin'))
	assert os.exists(os.join_path(dir, 'gen_04.bin'))

	// Simulate mid-chunk crash inside chunk 2: gen_04.bin deleted before cursor advanced past gen_03.bin.
	os.rm(os.join_path(dir, 'gen_04.bin')) or { panic(err) }
	// Plant an entry <= 'gen_03.bin' strictly to prove recovery resumes after the checkpointed cursor.
	os.write_file(os.join_path(dir, 'gen_02_marker.bin'), 'before-cursor') or { panic(err) }

	// Pass 2: resume after crash; only entries > 'gen_03.bin' are inspected (<= 1 chunk repeated).
	p2 := gc_stale_generations_with_chunk_limit(dir, active, 2, 0) or { panic(err) }
	assert p2.completed
	assert p2.resumed
	assert !p2.corrupt_reset
	assert 'gen_02_marker.bin' !in p2.inspected_names
	assert p2.inspected_names == ['gen_05.bin', 'gen_06.bin', 'gen_07.bin', 'gen_08.bin', 'gen_09.bin',
		'gen_99.bin']
	assert p2.removed == 5
	assert os.exists(os.join_path(dir, '${active}.bin'))
	assert os.exists(os.join_path(dir, 'gen_02_marker.bin'))

	// Corrupt checkpoint cases must ALL fail closed and trigger a safe rescan from 0.
	dir_st_rc, dir_st := sys.stat(dir)
	assert dir_st_rc == 0
	scope_h := scrub_scope_hash(active, dir_st.dev, dir_st.ino)
	valid_cursor := ScrubCursor{
		completed:      false
		chunk_size:     2
		next_chunk:     2
		total_chunks:   5
		scope_hash:     scope_h
		items_scrubbed: 4
		last_name:      'gen_03.bin'
	}
	valid_bytes := encode_scrub_cursor(valid_cursor) or { panic(err) }

	// 1. Flipped byte (CRC32C + SHA-256 mismatch).
	mut flipped := valid_bytes.clone()
	flipped[24] ^= u8(0x01)
	os.write_file_array(ckpt_path, flipped) or { panic(err) }
	l_flip := load_scrub_cursor_or_reset(dir, scope_h)
	assert l_flip.corrupt_reset && !l_flip.resumed && l_flip.cursor.next_chunk == 0

	// 1b. Flipped payload byte with recomputed valid CRC32C: only SHA-256 catches tampering.
	mut crc_forged := valid_bytes.clone()
	crc_forged[24] ^= u8(0x01)
	forged_crc_off := 56 + valid_cursor.last_name.len
	new_crc := crc32c(crc_forged[..forged_crc_off])
	crc_forged[forged_crc_off + 0] = u8(new_crc & 0xff)
	crc_forged[forged_crc_off + 1] = u8((new_crc >> 8) & 0xff)
	crc_forged[forged_crc_off + 2] = u8((new_crc >> 16) & 0xff)
	crc_forged[forged_crc_off + 3] = u8((new_crc >> 24) & 0xff)
	mut sha_err := ''
	_ = decode_scrub_cursor(crc_forged) or {
		sha_err = err.msg()
		ScrubCursor{}
	}
	assert sha_err.contains('SHA-256 mismatch'), 'expected SHA-256 mismatch, got: ${sha_err}'

	// 2. Truncated checkpoint file.
	os.write_file_array(ckpt_path, valid_bytes[..16]) or { panic(err) }
	l_trunc := load_scrub_cursor_or_reset(dir, scope_h)
	assert l_trunc.corrupt_reset && !l_trunc.resumed

	// 3. Explicit decode_scrub_cursor rejections: magic, version, flags, chunk_size, name_len, traversal, bounds, canonicality.
	mut bad_magic := valid_bytes.clone()
	bad_magic[0] = u8(`X`)
	mut err_seen := false
	_ = decode_scrub_cursor(bad_magic) or {
		err_seen = true
		ScrubCursor{}
	}
	assert err_seen
	for case_idx in 0 .. 5 {
		mut mutated := valid_bytes.clone()
		match case_idx {
			0 { mutated[8] = u8(2) } // unsupported version
			1 { mutated[12] = u8(0x80) } // unknown flag bit
			2 { mutated[16] = u8(0) } // zero chunk_size
			3 {
				mutated[20] = u8(0)
				mutated[21] = u8(1)
			} // name_len == 256 (> 255)
			4 { mutated[56] = u8(`/`) } // traversal slash in last_name
			else {}
		}
		mut c_off := 56 + valid_cursor.last_name.len
		mcrc := crc32c(mutated[..c_off])
		mutated[c_off + 0] = u8(mcrc & 0xff)
		mutated[c_off + 1] = u8((mcrc >> 8) & 0xff)
		mutated[c_off + 2] = u8((mcrc >> 16) & 0xff)
		mutated[c_off + 3] = u8((mcrc >> 24) & 0xff)
		msha := sha256_bytes32(mutated[..c_off + 4])
		for bi := 0; bi < 32; bi++ {
			mutated[c_off + 4 + bi] = msha[bi]
		}
		mut case_err := false
		_ = decode_scrub_cursor(mutated) or {
			case_err = true
			ScrubCursor{}
		}
		assert case_err, 'decode_scrub_cursor must reject case_idx=${case_idx}'
	}
	for bad_cursor in [
		ScrubCursor{
			completed:  false
			chunk_size: 2
			next_chunk: 1
			last_name:  ''
		},
		ScrubCursor{
			completed:    false
			chunk_size:   2
			next_chunk:   1
			total_chunks: 0
			last_name:    'gen_01.bin'
		},
		ScrubCursor{
			completed:    false
			chunk_size:   2
			next_chunk:   3
			total_chunks: 2
			last_name:    'gen_01.bin'
		},
		ScrubCursor{
			completed:    true
			chunk_size:   2
			next_chunk:   1
			total_chunks: 1
		},
		ScrubCursor{
			completed:    false
			chunk_size:   2
			next_chunk:   1
			total_chunks: 2
			last_name:    '../escape'
		},
		ScrubCursor{
			completed:    false
			chunk_size:   2
			next_chunk:   1
			total_chunks: 2
			last_name:    'bad\x00name'
		},
	] {
		mut enc_err := false
		_ = encode_scrub_cursor(bad_cursor) or {
			enc_err = true
			[]u8{}
		}
		assert enc_err, 'encode_scrub_cursor must reject invalid cursor: ${bad_cursor}'
	}

	// Verify decode_scrub_cursor rejects next_chunk > total_chunks, next_chunk > 0 && total_chunks == 0, and non-canonical completed directly.
	for raw_case in 0 .. 3 {
		mut buf := []u8{cap: scrub_cursor_fixed_bytes + 4}
		buf << scrub_cursor_magic.bytes()
		append_u32_le(mut buf, scrub_cursor_version)
		append_u32_le(mut buf, if raw_case == 2 { scrub_cursor_flag_completed } else { u32(0) })
		append_u32_le(mut buf, u32(2))
		append_u32_le(mut buf, if raw_case == 2 { u32(0) } else { u32(4) })
		append_u64_le(mut buf, if raw_case == 0 { u64(3) } else { u64(1) })
		append_u64_le(mut buf, if raw_case == 1 {
			u64(0)
		} else if raw_case == 0 {
			u64(2)
		} else {
			u64(1)
		})
		append_u64_le(mut buf, scope_h)
		append_u64_le(mut buf, u64(1))
		if raw_case != 2 {
			buf << 'g001'.bytes()
		}
		rcrc := crc32c(buf)
		append_u32_le(mut buf, rcrc)
		rsha := sha256_bytes32(buf)
		buf << rsha[..]
		mut dec_err := false
		_ = decode_scrub_cursor(buf) or {
			dec_err = true
			ScrubCursor{}
		}
		assert dec_err, 'decode_scrub_cursor must reject invalid bounds raw_case=${raw_case}'
	}

	// 4. Scope mismatch (different active_gen or copied across directories with different dev/ino) fails closed.
	save_scrub_cursor_atomic(dir, valid_cursor) or { panic(err) }
	l_scope := load_scrub_cursor_or_reset(dir, scrub_scope_hash('gen_other', dir_st.dev, dir_st.ino))
	assert l_scope.corrupt_reset && !l_scope.resumed
	dir_b := os.join_path(os.temp_dir(), 'es_h53_scrub_other_${os.getpid()}')
	os.rmdir_all(dir_b) or {}
	os.mkdir_all(dir_b) or { panic(err) }
	defer {
		os.rmdir_all(dir_b) or {}
	}
	dir_b_rc, dir_b_st := sys.stat(dir_b)
	assert dir_b_rc == 0
	os.write_file_array(os.join_path(dir_b, scrub_cursor_file), valid_bytes) or { panic(err) }
	l_copy := load_scrub_cursor_or_reset(dir_b, scrub_scope_hash(active, dir_b_st.dev, dir_b_st.ino))
	assert l_copy.corrupt_reset && !l_copy.resumed

	// 5. Corrupt cursor triggers full safe rescan in gc_stale_generations_with_chunk_limit (reclaims gen_02_marker.bin).
	os.write_file_array(ckpt_path, flipped) or { panic(err) }
	p_rescan := gc_stale_generations_with_chunk_limit(dir, active, 2, 0) or { panic(err) }
	assert p_rescan.completed
	assert p_rescan.corrupt_reset
	assert !p_rescan.resumed
	assert !os.exists(os.join_path(dir, 'gen_02_marker.bin'))
	assert os.exists(os.join_path(dir, '${active}.bin'))

	// 6. Symlink at checkpoint path fails closed on both load (O_NOFOLLOW) and save (refuses overwrite).
	victim_path := os.join_path(dir, 'victim.txt')
	os.write_file(victim_path, 'do-not-clobber') or { panic(err) }
	os.rm(ckpt_path) or { panic(err) }
	os.symlink(victim_path, ckpt_path) or { panic(err) }
	l_sym := load_scrub_cursor_or_reset(dir, scope_h)
	assert l_sym.corrupt_reset && !l_sym.resumed
	mut sym_save_err := false
	save_scrub_cursor_atomic(dir, valid_cursor) or { sym_save_err = true }
	assert sym_save_err
	assert (os.read_file(victim_path) or { panic(err) }) == 'do-not-clobber'
	for entry in (os.ls(dir) or { panic(err) }) {
		assert !entry.ends_with('.tmp'), 'leftover tmp file after symlink refusal: ${entry}'
	}
}

fn test_o_direct_transient_vs_permanent_error_classification() {
	aligned := unsafe { voidptr(u64(0x10000)) }
	unaligned := unsafe { voidptr(u64(0x10001)) }
	// Transient alignment/buffer/IO errors must never disable O_DIRECT permanently.
	assert !is_permanent_o_direct_unsupported(sys.einval, unsafe { nil }, 0, 4096)
	assert !is_permanent_o_direct_unsupported(sys.einval, unaligned, 0, 4096)
	assert !is_permanent_o_direct_unsupported(sys.einval, aligned, 512, 4096)
	assert !is_permanent_o_direct_unsupported(sys.einval, aligned, 0, 1024)
	assert !is_permanent_o_direct_unsupported(sys.einval, aligned, u64(1) << 63, 4096)
	assert !is_permanent_o_direct_unsupported(0, aligned, 0, 4096)
	assert !is_permanent_o_direct_unsupported(sys.eagain, aligned, 0, 4096)
	assert !is_permanent_o_direct_unsupported(sys.emfile, aligned, 0, 4096)
	// True FS non-support (EOPNOTSUPP, or EINVAL with page-aligned non-negative args) flips fallback.
	assert o_direct_align_bytes() >= u64(4096)
	page_al := int(o_direct_align_bytes())
	assert is_permanent_o_direct_unsupported(sys.eopnotsupp, aligned, 0, page_al)
	assert is_permanent_o_direct_unsupported(sys.einval, aligned, 0, page_al)
	assert !is_permanent_o_direct_unsupported(sys.einval, unsafe { voidptr(u64(aligned) + 512) },
		512, page_al - 512)

	// Real DiskTier integration: transient EBADF on a valid regular-file O_RDONLY fd must
	// fall back for that write only and preserve dt.use_o_direct == true.
	dir := os.join_path(os.temp_dir(), 'es_odirect_transient_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}
	mut dt := new_disk_tier_with_o_direct(dir, 16, true)
	defer {
		dt.close_all()
		dt.release_process_lock()
	}
	seg0 := dt.segment_path(0)
	os.write_file(seg0, '') or { panic(err) }
	ro_fd := sys.open(seg0, sys.o_rdonly | disk_open_safe_flags)
	assert ro_fd >= 0
	dev, ino := stat_fd_identity(ro_fd) or { panic(err) }
	dt.seg_fds[0] = ro_fd
	dt.fd_pool.insert(0, ro_fd, dev, ino, dt.in_flight_reads)
	payload := []u8{len: 4096, init: u8(0x55)}
	dt.put_page(0xdeadbeef, payload) or { panic('buffered fallback write must succeed: ${err}') }
	assert dt.has_page(0xdeadbeef)
	assert dt.use_o_direct, 'transient write failure must preserve dt.use_o_direct == true'
	assert !dt.o_direct_fallback, 'transient write failure must not set o_direct_fallback'
	assert !dt.stats().o_direct_fallback

	// Verify pwrite_all_errno returns (written, errno, permanent=false) on live read-only fd.
	pw_n, pw_err, pw_perm := pwrite_all_errno(ro_fd, payload.data, payload.len, 0)
	assert pw_n == 0 && pw_err == sys.ebadf && !pw_perm

	// Permanent fallback / disable_o_direct_locked must drain idle FDs and defer in-flight FDs.
	seg1 := dt.segment_path(1)
	os.write_file(seg1, '') or { panic(err) }
	fd1 := sys.open(seg1, sys.o_rdwr | disk_open_safe_flags)
	assert fd1 >= 0
	d1, i1 := stat_fd_identity(fd1) or { panic(err) }
	dt.seg_fds[1] = fd1
	dt.fd_pool.insert(1, fd1, d1, i1, dt.in_flight_reads)
	dt.acquire_seg_ref_locked(1)
	dt.disable_o_direct_locked(true)
	assert !dt.use_o_direct && dt.o_direct_fallback
	assert dt.stats().o_direct_fallback
	assert 0 !in dt.seg_fds && 0 !in dt.fd_pool.entries
	assert 1 !in dt.seg_fds && 1 !in dt.fd_pool.entries
	assert fd1 in (dt.deferred_close_fds[1] or { []int{} })
	dt.release_seg_ref_locked(1)
	assert 1 !in dt.deferred_close_fds
	// Reopen during deferred_close_fds[1] + second drain must keep both old FDs deferred
	// (no overwrite leak) and preserve a newly reopened FD on release.
	fd1_a := sys.open(seg1, sys.o_rdwr | disk_open_safe_flags)
	fd1_b := sys.open(seg1, sys.o_rdwr | disk_open_safe_flags)
	assert fd1_a >= 0 && fd1_b >= 0 && fd1_a != fd1_b
	dt.acquire_seg_ref_locked(1)
	dt.seg_fds[1] = fd1_a
	dt.fd_pool.insert(1, fd1_b, d1, i1, dt.in_flight_reads)
	dt.drain_seg_fds_locked()
	def1 := dt.deferred_close_fds[1] or { []int{} }
	assert fd1_a in def1 && fd1_b in def1 && def1.len == 2
	// Duplicate defer of fd1_a must not double-append or double-close.
	dt.defer_or_close_fd_locked(1, fd1_a, true, 'dup_check')
	assert (dt.deferred_close_fds[1] or { []int{} }).len == 2
	// Reopen fd1_new while fd1_a/fd1_b are deferred; release must close only old FDs and keep fd1_new live.
	fd1_new := sys.open(seg1, sys.o_rdwr | disk_open_safe_flags)
	assert fd1_new >= 0 && fd1_new !in def1
	dt.seg_fds[1] = fd1_new
	dt.fd_pool.insert(1, fd1_new, d1, i1, dt.in_flight_reads)
	dt.release_seg_ref_locked(1)
	assert 1 !in dt.deferred_close_fds
	assert (dt.seg_fds[1] or { -1 }) == fd1_new
	assert (dt.fd_pool.entries[1] or { FdPoolEntry{} }).fd == fd1_new
	// Confirm fd1_new is still a valid open descriptor while old fd1_a/fd1_b are closed.
	_, _ = stat_fd_identity(fd1_new) or { panic('newly reopened fd1_new must remain open: ${err}') }
	assert sys.fcntl_getfl(fd1_a) < 0 && sys.fcntl_getfl(fd1_b) < 0
	// Subsequent unaligned buffered write must succeed after draining O_DIRECT FDs.
	dt.put_page(0xbeef1234, [u8(1), 2, 3, 4, 5]) or {
		panic('unaligned buffered write after fallback must succeed: ${err}')
	}
	assert dt.has_page(0xbeef1234)
	dt.set_o_direct(true)
	dt.set_o_direct(false)
	assert !dt.use_o_direct && !dt.o_direct_fallback
	assert !dt.stats().o_direct_fallback
	// Verify permanent fallback on open(O_DIRECT) when filesystem lacks O_DIRECT (e.g. /dev/shm).
	if os.is_dir('/dev/shm') {
		shm_dir := os.join_path('/dev/shm', 'es_odirect_fs_${os.getpid()}')
		os.rmdir_all(shm_dir) or {}
		os.mkdir_all(shm_dir) or { panic(err) }
		defer {
			os.rmdir_all(shm_dir) or {}
		}
		probe_fd := sys.open_mode(os.join_path(shm_dir, 'probe.seg'),
			sys.o_rdwr | sys.o_creat | disk_open_safe_flags | disk_o_direct, u32(0o600))
		if probe_fd < 0 {
			perr := sys.last_errno()
			if perr == sys.einval || perr == sys.eopnotsupp {
				mut dt_shm := new_disk_tier_with_o_direct(shm_dir, 16, true)
				defer {
					dt_shm.close_all()
					dt_shm.release_process_lock()
				}
				dt_shm.put_page(0xcafe, payload) or { panic(err) }
				assert !dt_shm.use_o_direct && dt_shm.o_direct_fallback
			}
		} else {
			sys.close(probe_fd)
		}
	}
}
