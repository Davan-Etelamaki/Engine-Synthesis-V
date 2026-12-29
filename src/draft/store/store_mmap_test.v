// Scope: Unit tests for MmapStore capacity, replay-cap scaling, and mmap persistence.
// Targets: next_pow2_cap, effective_replay_cap, ramp_initial_cap, new_mmap_store, open_mmap_file,
//   open_mmap_file_with_mutex, ngram_key, insert/lookup (incl. Boyer-Moore majority vote),
//   ingest_sequence, predict_chain, record_attribution, gs_hit_rate, gs_stats, bump_epoch, sync,
//   close, and close_discard.
// Invariants: power-of-2 sizing, clamped replay caps, separated I-5 counters, durable reopen, fail-closed corruption checks.
module store

import os
import sync

fn test_next_pow2_cap_bounds_and_exact_powers() {
	assert next_pow2_cap(0) == 1024
	assert next_pow2_cap(-1) == 1024
	assert next_pow2_cap(-4096) == 1024
	assert next_pow2_cap(1) == 1
	assert next_pow2_cap(2) == 2
	assert next_pow2_cap(3) == 4
	assert next_pow2_cap(5) == 8
	assert next_pow2_cap(8) == 8
	assert next_pow2_cap(64) == 64
	assert next_pow2_cap(65) == 128
	assert next_pow2_cap(1024) == 1024
	assert next_pow2_cap(1025) == 2048
	assert next_pow2_cap((1 << 29) + 1) == (1 << 30)
	assert next_pow2_cap(1 << 30) == (1 << 30)
}

fn test_effective_replay_cap_scaling_and_clamps() {
	assert effective_replay_cap(256, 8, 1, 4, false) == 256
	assert effective_replay_cap(0, 7, 1, 4, true) == 0
	assert effective_replay_cap(256, 8, 0, 4, true) == 256
	assert effective_replay_cap(256, 8, 1, 0, true) == 256
	assert effective_replay_cap(7, 16, 1, 4, true) == 7
	assert effective_replay_cap(255, 7, 1, 4, true) == 63
	assert effective_replay_cap(256, 8, 1, 4, true) == 64
	assert effective_replay_cap(256, 8, 2, 4, true) == 128
	assert effective_replay_cap(256, 8, 4, 4, true) == 256
	assert effective_replay_cap(256, 8, 1, 1, true) == 256
	assert effective_replay_cap(64, 16, 1, 8, true) == 16
	assert effective_replay_cap(256, 0, 1, 4, true) == 64
	assert effective_replay_cap(256, 200, 1, 4, true) == 200
	assert effective_replay_cap(5000, 8, 1, 2, true) == 2048
	assert effective_replay_cap(100, 8, 1, 2000, true) == 8
}

fn test_ramp_initial_cap_bounds_and_toggle() {
	assert ramp_initial_cap(255, 0, false) == 255
	assert ramp_initial_cap(255, 2, false) == 255
	assert ramp_initial_cap(255, 0, true) == 32
	assert ramp_initial_cap(255, 5, true) == 32
	assert ramp_initial_cap(255, 8, true) == 32
	assert ramp_initial_cap(255, 16, true) == 64
	assert ramp_initial_cap(255, 100, true) == 255
	assert ramp_initial_cap(16, 2, true) == 16
}

fn test_mmap_store_in_memory_insert_majority_chain_and_attribution() {
	mut s := new_mmap_store('', 3)
	defer {
		s.close()
	}
	assert !s.is_file
	assert s.cap == 4
	assert s.slots.len == 4
	assert s.gs_hit_rate() == 0.0

	assert ngram_key([u32(10), 20, 30], 0) == u64(0)
	assert ngram_key([u32(10)], 2) == u64(0)
	k_zero := u64(0)
	s.insert(k_zero, u32(9))
	assert s.inserts == u64(0)
	if _ := s.lookup(k_zero) {
		assert false, 'zero key must not be stored'
	}

	// Boyer-Moore majority vote: 2x token 100, 1x conflict 200 keeps 100 (count 1), 2nd conflict replaces with 200.
	k := ngram_key([u32(1), 2], 2)
	assert k != u64(0)
	s.insert(k, u32(100))
	s.insert(k, u32(100))
	s.insert(k, u32(200))
	if tok := s.lookup(k) {
		assert tok == u32(100), 'conflict must decrement count before replacing'
	} else {
		assert false, 'expected key to remain present after single conflict'
	}
	s.insert(k, u32(200))
	if tok := s.lookup(k) {
		assert tok == u32(200), 'second conflict must replace token at count 1'
	} else {
		assert false, 'expected updated token after replacement'
	}

	// Sequence ingestion, chain prediction, read-only vs mutating counters, and I-5 unit separation.
	mut seq_store := new_mmap_store('', 64)
	defer {
		seq_store.close()
	}
	seq_store.ingest_sequence([u32(10), 20, 30, 40, 50])
	ro := seq_store.predict_chain_readonly([u32(10), 20], 3)
	assert ro == [u32(30), 40, 50]
	h0, m0, c0 := seq_store.gs_stats()
	assert h0 == u64(0) && m0 == u64(0) && c0 == u64(0)

	hit_chain := seq_store.predict_chain([u32(10), 20], 3)
	assert hit_chain == [u32(30), 40, 50]
	miss_chain := seq_store.predict_chain([u32(999999)], 3)
	assert miss_chain.len == 0
	assert seq_store.gs_hit_rate() == 0.5
	seq_store.record_attribution(u64(5), u64(2))
	h1, m1, c1 := seq_store.gs_stats()
	assert h1 == u64(1) && m1 == u64(3) && c1 == u64(8)

	// Epoch bump wraps 65535 -> 1 -> 2.
	seq_store.epoch = 65535
	assert seq_store.bump_epoch() == u16(1)
	assert seq_store.bump_epoch() == u16(2)
}

fn test_mmap_store_file_lifecycle_reopen_and_corruption_guards() {
	pid := os.getpid()
	path := os.join_path(os.vtmp_dir(), 'es_store_mmap_test_${pid}.bin')
	bad_magic_path := os.join_path(os.vtmp_dir(), 'es_store_mmap_magic_${pid}.bin')
	trunc_path := os.join_path(os.vtmp_dir(), 'es_store_mmap_trunc_${pid}.bin')
	defer {
		os.rm(path) or {}
		os.rm(bad_magic_path) or {}
		os.rm(trunc_path) or {}
	}

	// Non-power-of-2 and non-positive capacities must fail closed.
	for bad_cap in [0, -1, 3, 6] {
		if _ := open_mmap_file(path, bad_cap) {
			assert false, 'expected open_mmap_file to reject cap=${bad_cap}'
		}
	}

	// Create, insert, bump epoch, sync, close, and reopen with intact state.
	key := ngram_key([u32(7), 8, 9], 3)
	mut s := open_mmap_file(path, 8) or {
		assert false, 'open_mmap_file failed: ${err}'
		return
	}
	assert s.is_file && s.cap == 8 && s.fd >= 0 && s.map_ptr != unsafe { nil }
	s.insert(key, u32(42))
	assert s.bump_epoch() == u16(2)
	s.sync()
	s.close()
	assert s.fd == -1 && s.map_ptr == unsafe { nil }
	// Idempotent second close must remain safe.
	s.close()

	mut reopened := open_mmap_file(path, 8) or {
		assert false, 'reopen failed: ${err}'
		return
	}
	assert reopened.epoch == u16(2)
	assert reopened.inserts == u64(1)
	if tok := reopened.lookup(key) {
		assert tok == u32(42)
	} else {
		assert false, 'expected persisted token after reopen'
	}
	reopened.close()

	// Capacity mismatch on reopen must fail closed.
	if _ := open_mmap_file(path, 4) {
		assert false, 'expected open_mmap_file to reject mismatched capacity'
	}

	// Corrupt header checksum must fail closed.
	mut raw := os.read_bytes(path) or {
		assert false, 'read_bytes failed: ${err}'
		return
	}
	raw[32] ^= 0xff
	os.write_file_array(path, raw) or {
		assert false, 'write_file_array failed: ${err}'
		return
	}
	if _ := open_mmap_file(path, 8) {
		assert false, 'expected open_mmap_file to reject corrupt header checksum'
	}

	// Corrupt magic on correctly sized file (64 + 4*16 = 128 bytes) must fail closed.
	os.write_file(bad_magic_path, 'BADMAGIC' + 'x'.repeat(120)) or {
		assert false, 'write_file bad_magic failed: ${err}'
		return
	}
	if _ := open_mmap_file(bad_magic_path, 4) {
		assert false, 'expected open_mmap_file to reject corrupt magic'
	}

	// Truncated file (16 bytes < 128 bytes) must fail closed.
	os.write_file(trunc_path, 'GSMMAP01'.repeat(2)) or {
		assert false, 'write_file trunc failed: ${err}'
		return
	}
	if _ := open_mmap_file(trunc_path, 4) {
		assert false, 'expected open_mmap_file to reject truncated file'
	}
}

fn test_mmap_store_close_discard_and_mutex_reuse() {
	pid := os.getpid()
	path := os.join_path(os.vtmp_dir(), 'es_store_mmap_discard_${pid}.bin')
	nil_path := os.join_path(os.vtmp_dir(), 'es_store_mmap_nilmu_${pid}.bin')
	defer {
		os.rm(path) or {}
		os.rm(nil_path) or {}
	}

	// Reuse caller-supplied mutex and mutate in-memory metadata without syncing.
	shared_mu := sync.new_mutex()
	mut s := open_mmap_file_with_mutex(path, 8, shared_mu) or {
		assert false, 'open_mmap_file_with_mutex failed: ${err}'
		return
	}
	assert voidptr(s.mu) == voidptr(shared_mu)
	key := ngram_key([u32(3), 4, 5], 3)
	s.insert(key, u32(99))
	s.epoch = 0x1234
	s.inserts = 0x55aa1122

	// Overwrite header bytes on disk in-place with a distinct non-zero poison pattern.
	// If close_discard() ever flushed via write_header()/sync_unlocked(), these bytes
	// would be zeroed and overwritten with GSMMAP01 + epoch 0x1234 + inserts 0x55aa1122.
	mut poison := []u8{len: gs_mmap_header_bytes}
	for i := 0; i < poison.len; i++ {
		poison[i] = u8(0xa5 ^ u8(i + 1))
	}
	mut f := os.open_file(path, 'r+') or {
		s.close_discard()
		assert false, 'open_file r+ failed: ${err}'
		return
	}
	f.write(poison) or {
		f.close()
		s.close_discard()
		assert false, 'write poison failed: ${err}'
		return
	}
	f.close()
	before := os.read_bytes(path) or {
		s.close_discard()
		assert false, 'read_bytes before failed: ${err}'
		return
	}
	assert before.len == gs_mmap_header_bytes + 8 * gs_mmap_slot_bytes
	assert before[..gs_mmap_header_bytes] == poison

	// close_discard() must unmap and close without clobbering on-disk header bytes.
	s.close_discard()
	assert s.map_ptr == unsafe { nil }
	assert s.map_len == 0
	assert s.fd == -1
	after := os.read_bytes(path) or {
		assert false, 'read_bytes after failed: ${err}'
		return
	}
	assert after == before
	assert after[..8].bytestr() != gs_mmap_magic

	// Second close_discard() must remain idempotent and leave disk bytes intact.
	s.close_discard()
	assert s.map_ptr == unsafe { nil }
	assert s.map_len == 0
	assert s.fd == -1
	after2 := os.read_bytes(path) or {
		assert false, 'read_bytes after2 failed: ${err}'
		return
	}
	assert after2 == before

	// Nil mutex guard in open_mmap_file_with_mutex must allocate a fresh non-nil mutex.
	mut s_nil := open_mmap_file_with_mutex(nil_path, 8, unsafe { nil }) or {
		assert false, 'open_mmap_file_with_mutex(nil) failed: ${err}'
		return
	}
	defer {
		s_nil.close()
	}
	assert s_nil.mu != unsafe { nil }
	mut s_disc := open_mmap_file_with_mutex(nil_path, 8, unsafe { nil }) or { panic(err) }
	s_disc.close_discard_unlocked()
}
