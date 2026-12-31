// Scope: Persistent io_uring ring reuse, batched page reads, and clean teardown in DiskTier.
// Targets: DiskTier put_page and read_pages_batch_uring across repeated batches.
// Invariants: byte-exact 4 KiB page payloads restored while reusing the persistent ring until close.
module storage

import os
import sys

fn test_io_uring_single_issuer_and_noatime_flags_and_fallbacks() {
	assert uring_setup_single_issuer == u32(1 << 12)
	assert uring_setup_flag_candidates(false, true) == [u32(0)]
	assert uring_setup_flag_candidates(false, false) == [u32(0)]
	assert uring_setup_flag_candidates(true, false) == [
		uring_setup_coop_taskrun,
		u32(0),
	]
	assert uring_setup_flag_candidates(true, true) == [
		uring_setup_coop_taskrun | uring_setup_single_issuer,
		uring_setup_coop_taskrun,
		u32(0),
	]
	$if linux {
		assert uring_o_noatime == (1 << 18)
	}

	// Simulate older kernel rejecting SINGLE_ISSUER with EINVAL, then accepting COOP_TASKRUN.
	mut setup_seen := []u32{}
	setup_seen_ptr := &setup_seen
	fd1, params1, err1 := uring_setup_with_fallback(16, true, true, fn [setup_seen_ptr] (_ u32, p &IoUringParams) (int, int) {
		unsafe {
			(*setup_seen_ptr) << p.flags
		}
		if (p.flags & uring_setup_single_issuer) != 0 {
			return -1, sys.einval
		}
		return 7, 0
	})
	assert fd1 == 7 && err1 == 0
	assert params1.flags == uring_setup_coop_taskrun
	assert setup_seen == [
		uring_setup_coop_taskrun | uring_setup_single_issuer,
		uring_setup_coop_taskrun,
	]

	// Simulate oldest kernel rejecting both COOP_TASKRUN and SINGLE_ISSUER with EINVAL -> falls back to 0.
	mut setup_seen2 := []u32{}
	setup_seen2_ptr := &setup_seen2
	fd2, params2, err2 := uring_setup_with_fallback(16, true, true, fn [setup_seen2_ptr] (_ u32, p &IoUringParams) (int, int) {
		unsafe {
			(*setup_seen2_ptr) << p.flags
		}
		if p.flags != 0 {
			return -1, sys.einval
		}
		return 9, 0
	})
	assert fd2 == 9 && err2 == 0
	assert params2.flags == 0
	assert setup_seen2 == [
		uring_setup_coop_taskrun | uring_setup_single_issuer,
		uring_setup_coop_taskrun,
		u32(0),
	]

	// Non-EINVAL setup error (e.g. ENOSYS) must fail fast without retrying.
	mut setup_seen3 := []u32{}
	setup_seen3_ptr := &setup_seen3
	fd3, _, err3 := uring_setup_with_fallback(16, true, true, fn [setup_seen3_ptr] (_ u32, p &IoUringParams) (int, int) {
		unsafe {
			(*setup_seen3_ptr) << p.flags
		}
		return -1, sys.enosys
	})
	assert fd3 == -1 && err3 == sys.enosys
	assert setup_seen3.len == 1

	// O_NOATIME EPERM fallback retries without O_NOATIME; non-EPERM (ELOOP) fails fast.
	$if linux {
		base_flags := sys.o_rdonly | disk_open_safe_flags
		mut open_seen := []int{}
		open_seen_ptr := &open_seen
		ofd, oerr, used_noatime := open_readonly_noatime_with_fallback('/tmp/fake', base_flags, fn [open_seen_ptr] (_ string, flags int) (int, int) {
			unsafe {
				(*open_seen_ptr) << flags
			}
			if (flags & uring_o_noatime) != 0 {
				return -1, sys.eperm
			}
			return 11, 0
		})
		assert ofd == 11 && oerr == 0 && !used_noatime
		assert open_seen == [base_flags | uring_o_noatime, base_flags]

		mut open_seen2 := []int{}
		open_seen2_ptr := &open_seen2
		ofd2, oerr2, used_noatime2 := open_readonly_noatime_with_fallback('/tmp/sym', base_flags, fn [open_seen2_ptr] (_ string, flags int) (int, int) {
			unsafe {
				(*open_seen2_ptr) << flags
			}
			return -1, sys.eloop
		})
		assert ofd2 == -1 && oerr2 == sys.eloop && !used_noatime2
		assert open_seen2.len == 1
	}

	// Live host kernel check: open_shard_readonly reads regular files, rejects symlinks, and io_uring_read_batch works with fd=-1.
	tmp_dir := os.join_path(os.temp_dir(), 'esv_uring_harden_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	shard_path := os.join_path(tmp_dir, 'shard.bin')
	sym_path := os.join_path(tmp_dir, 'shard_sym.bin')
	payload := []u8{len: 4096, init: u8((index * 17 + 5) & 0xff)}
	os.write_file_array(shard_path, payload) or { panic(err) }
	os.symlink(shard_path, sym_path) or { panic(err) }

	sfd := open_shard_readonly(shard_path)
	assert sfd >= 0
	assert sys.close(sfd) == 0
	assert open_shard_readonly(sym_path) == -1

	mut dst := []u8{len: 4096}
	res := io_uring_read_batch([
		IoUringReadReq{
			fd:     -1
			path:   shard_path
			offset: 0
			length: dst.len
			dst:    dst.data
		},
	])
	assert res.bytes_read == [4096]
	assert dst == payload
	if res.used_io_uring {
		assert res.fallback_reason == ''
	} else {
		assert res.fallback_reason.len > 0
	}
}

fn test_shared_persistent_io_uring_cross_thread_no_teardown() {
	tmp_dir := os.join_path(os.temp_dir(), 'esv_uring_xthread_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut dt := new_disk_tier(tmp_dir, 16)
	defer {
		dt.close_all()
	}
	p1 := []u8{len: 4096, init: u8((index * 3 + 9) & 0xff)}
	dt.put_page(u64(303), p1) or { panic(err) }

	pages_main, used_main := dt.read_pages_batch_uring([u64(303)], []u64{})
	assert pages_main == [p1]
	fd_main := dt.uring.fd
	flags_main := dt.uring.flags_used
	assert !dt.uring.single_issuer
	if used_main {
		assert fd_main >= 0
		assert (flags_main & uring_setup_single_issuer) == 0
		assert flags_main == uring_setup_coop_taskrun || flags_main == 0
	}

	dt_ptr := &dt
	worker := spawn fn [dt_ptr, p1] () (bool, int, u32) {
		mut d := unsafe { dt_ptr }
		pages_w, used_w := d.read_pages_batch_uring([u64(303)], []u64{})
		assert pages_w == [p1]
		return used_w, d.uring.fd, d.uring.flags_used
	}()
	used_w, fd_w, flags_w := worker.wait()
	if used_main && used_w {
		assert fd_w == fd_main, 'shared PersistentIoUring must not tear down across threads'
		assert flags_w == flags_main, 'shared PersistentIoUring must preserve COOP_TASKRUN across threads'
	}
}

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

	pages1, used1 := dt.read_pages_batch_uring([u64(101), u64(202)], []u64{})
	assert pages1.len == 2
	assert pages1[0] == p1
	assert pages1[1] == p2
	fd_after_first := dt.uring.fd
	if used1 {
		assert fd_after_first >= 0
		assert (dt.uring.flags_used & uring_setup_single_issuer) == 0
		assert dt.uring.flags_used == uring_setup_coop_taskrun || dt.uring.flags_used == 0
	}

	pages2, used2 := dt.read_pages_batch_uring([u64(202), u64(101)], []u64{})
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
