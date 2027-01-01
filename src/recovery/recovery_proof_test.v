// Scope: Fault recovery state machine, graph capture fallback, fault ring capping, and mmap quarantine.
// Targets: decide_recovery, RecoveryManager job lifecycle, ring truncation, collision suffixes, and rebuild.
// Invariants: bounded recent-fault retention and deterministic quarantine isolation of corrupt files.
module recovery

import os

fn test_decide_recovery_mapping() {
	assert decide_recovery('cuda_graph_capture') == .reset_cuda_graph
	assert decide_recovery('mmap_store_load') == .quarantine_store
	assert decide_recovery('shutdown') == .graceful_drain
	assert decide_recovery('decode_step') == .reap_job
	assert decide_recovery('') == .reap_job
}

fn test_recovery_manager_job_fault_lifecycle() {
	mut rm := new_recovery_manager('')
	assert rm.backup_dir == '/tmp/es_quarantine'

	rec := rm.contain_job_fault(42, 'decode_step', 'nan logits')
	assert rec.job_id == 42
	assert rec.action == .reap_job
	assert rm.is_job_quarantined(42)
	assert !rm.is_job_quarantined(99)

	// Negative job_id is recorded in faults but not added to quarantined_jobs
	_ = rm.contain_job_fault(-1, 'shutdown', 'drain')
	assert !rm.is_job_quarantined(-1)

	st := rm.stats()
	assert st.total_faults == 2
	assert st.job_faults == 2
	assert st.quarantined_jobs == 1

	rm.clear_job_fault(42)
	assert !rm.is_job_quarantined(42)
	assert rm.stats().quarantined_jobs == 0
}

fn test_graph_capture_failure_and_eager_fallback() {
	mut rm := new_recovery_manager('/tmp/es_test_q')
	assert !rm.is_eager_fallback()

	rec := rm.handle_graph_capture_failure('illegal memory access')
	assert rec.action == .reset_cuda_graph
	assert rec.stage == 'cuda_graph_capture'
	assert rm.is_eager_fallback()
	assert rm.stats().graph_resets == 1

	rm.clear_eager_fallback()
	assert !rm.is_eager_fallback()
	assert rm.stats().graph_resets == 1
}

fn test_fault_ring_buffer_cap_and_recent_faults() {
	mut rm := new_recovery_manager('/tmp/es_test_cap')
	total := max_fault_records + 25
	for i in 0 .. total {
		rm.contain_job_fault(-1, 'step', 'msg_${i}')
	}
	assert rm.stats().total_faults == max_fault_records
	assert rm.stats().job_faults == total

	last3 := rm.recent_faults(3)
	assert last3.len == 3
	assert last3[0].message == 'msg_${total - 3}'
	assert last3[2].message == 'msg_${total - 1}'

	all := rm.recent_faults(0)
	assert all.len == max_fault_records
}

fn test_quarantine_corrupt_file_and_collision_suffix() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_recovery_proof_${os.getpid()}')
	backup_dir := os.join_path(tmp_dir, 'backup')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	// Missing file returns error
	mut missing_err := false
	_ := quarantine_corrupt_file(os.join_path(tmp_dir, 'nope.bin'), backup_dir) or {
		missing_err = true
		''
	}
	assert missing_err

	// First quarantine
	f1 := os.join_path(tmp_dir, 'store.bin')
	os.write_file(f1, 'bad1') or { panic(err) }
	q1 := quarantine_corrupt_file(f1, backup_dir) or { panic(err) }
	assert !os.exists(f1)
	assert os.exists(q1)
	assert q1.ends_with('store.bin.corrupt')

	// Second quarantine of same filename gets .1 suffix
	os.write_file(f1, 'bad2') or { panic(err) }
	q2 := quarantine_corrupt_file(f1, backup_dir) or { panic(err) }
	assert !os.exists(f1)
	assert os.exists(q2)
	assert q2.ends_with('store.bin.corrupt.1')
}

fn test_quarantine_and_rebuild_mmap() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_recovery_mmap_${os.getpid()}')
	backup_dir := os.join_path(tmp_dir, 'backup')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	mmap_path := os.join_path(tmp_dir, 'draft.mmap')
	os.write_file(mmap_path, 'corrupt_bytes') or { panic(err) }

	mut rm := new_recovery_manager(backup_dir)
	q_path := rm.quarantine_and_rebuild_mmap(mmap_path, 64, fn (p string, c int) ! {
		os.write_file(p, 'rebuilt:${c}')!
	}) or {
		assert false, 'quarantine_and_rebuild_mmap failed: ${err}'
		return
	}
	assert os.exists(q_path)
	assert os.exists(mmap_path)
	assert (os.read_file(mmap_path) or { '' }) == 'rebuilt:64'
	st := rm.stats()
	assert st.mmap_quarantines == 1
	assert st.total_faults == 1

	// Reopen failure still records quarantine fault and returns the error.
	mut failed_rebuild := false
	_ := rm.quarantine_and_rebuild_mmap(mmap_path, 128, fn (p string, c int) ! {
		return error('simulated reopen failure for ${p}:${c}')
	}) or {
		failed_rebuild = true
		''
	}
	assert failed_rebuild
	st2 := rm.stats()
	assert st2.mmap_quarantines == 2
	assert st2.total_faults == 2
}

fn test_quarantined_jobs_cap_across_1500_unique_faults() {
	mut rm := new_recovery_manager('/tmp/es_test_q_cap')
	total := 1600
	for i in 0 .. total {
		_ = rm.contain_job_fault(i, 'decode_step', 'err_${i}')
		assert rm.quarantined_jobs.len <= max_quarantined_jobs
	}
	assert rm.quarantined_jobs.len == max_quarantined_jobs
	assert rm.stats().quarantined_jobs == max_quarantined_jobs
	// Oldest jobs evicted, newest retained.
	assert !rm.is_job_quarantined(0)
	assert !rm.is_job_quarantined(total - max_quarantined_jobs - 1)
	assert rm.is_job_quarantined(total - max_quarantined_jobs)
	assert rm.is_job_quarantined(total - 1)
}

fn test_per_job_watchdog_isolation_and_clear() {
	mut rm := new_recovery_manager('/tmp/es_test_job_wd')
	// Feed job 101 enough repeated tokens to ensure its state is tracked independently of job 202.
	for _ in 0 .. 4 {
		_ = rm.observe_decoded_token_for_job(101, 42, true, true)
	}
	assert 101 in rm.job_watchdogs
	assert 202 !in rm.job_watchdogs
	wd_other := rm.observe_decoded_token_for_job(202, 7, false, true)
	assert !wd_other.triggered
	assert 202 in rm.job_watchdogs
	rm.clear_job_watchdog(101)
	assert 101 !in rm.job_watchdogs
	assert 202 in rm.job_watchdogs
}

fn test_clear_job_fault_clears_watchdog_for_reuse_and_bounds_map() {
	mut rm := new_recovery_manager('/tmp/es_test_job_wd_cap')
	_ = rm.contain_job_fault(77, 'decode_step', 'fault')
	for _ in 0 .. 4 {
		_ = rm.observe_decoded_token_for_job(77, 99, true, true)
	}
	assert 77 in rm.job_watchdogs
	rm.clear_job_fault(77)
	assert !rm.is_job_quarantined(77)
	assert 77 !in rm.job_watchdogs
	// Reusing job_id 77 starts with a fresh watchdog state.
	reused := rm.observe_decoded_token_for_job(77, 1, false, true)
	assert !reused.triggered
	assert rm.job_watchdogs[77].total_steps == 1
	rm.clear_job_fault(77)

	// Growth cap: inserting beyond max_job_watchdogs evicts oldest entries.
	total := max_job_watchdogs + 200
	for i in 0 .. total {
		_ = rm.observe_decoded_token_for_job(i, u32(i % 97), false, true)
		assert rm.job_watchdogs.len <= max_job_watchdogs
	}
	assert rm.job_watchdogs.len == max_job_watchdogs
	assert 0 !in rm.job_watchdogs
	assert (total - 1) in rm.job_watchdogs
}

fn test_scrub_recovery_message_strips_reserved_tags_and_controls() {
	assert scrub_recovery_message('defer:timeout: socket dropped') == 'socket dropped'
	assert scrub_recovery_message('DEFER: HEADER_READ_TIMEOUT: spoofed') == 'spoofed'
	assert scrub_recovery_message('defdefer:er: nested bypass') == 'nested bypass'
	assert scrub_recovery_message('defer: '.repeat(12) + 'err') == 'err'
	assert scrub_recovery_message('wal_valve_abort:\x1b[31m\tline1\nline2\x00') == 'line1 line2'
	assert scrub_recovery_message('defer:\ttimeout:\n\x07') == 'unspecified_fault'
	assert scrub_recovery_message('nan logits') == 'nan logits'
	long_in := 'a'.repeat(700)
	assert scrub_recovery_message(long_in).len == 512

	mut rm := new_recovery_manager('/tmp/es_test_scrub')
	rec := rm.contain_job_fault(7, 'decode_step', 'defer: timeout: panic: real failure\nline2')
	assert rec.message == 'real failure line2'
	grec := rm.handle_graph_capture_failure('cuda_graph_capture: defer: illegal addr')
	assert grec.message == 'illegal addr'
}

fn test_recovery_intent_journal_commit_and_compaction_threshold() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_recovery_wal_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	wal_path := os.join_path(tmp_dir, 'intent.wal')
	mut rm := new_recovery_manager_durable(tmp_dir, wal_path) or { panic(err) }

	// Kills recovery.v:360 (!= -> ==): contain_job_fault must commit tx_id != 0.
	_ = rm.contain_job_fault(11, 'decode_step', 'fault_a')
	assert rm.journal.active_intents.len == 0
	assert rm.journal.committed_txs.len == 1
	assert rm.journal.durable_writes == 2
	assert rm.journal.compaction_count == 0

	// Kills recovery.v:491 (&& -> ||): durable_writes=65 (>= 64, % 64 != 0) must NOT compact.
	c0 := rm.journal.compaction_count
	rm.journal.durable_writes = 63
	rm.clear_job_fault(11)
	assert rm.journal.durable_writes == 65
	assert rm.journal.compaction_count == c0

	// True branch of recovery.v:491: durable_writes=64 (>= 64 && % 64 == 0) MUST compact once.
	_ = rm.contain_job_fault(12, 'decode_step', 'fault_b')
	rm.journal.durable_writes = 62
	rm.clear_job_fault(12)
	assert rm.journal.durable_writes == 64
	assert rm.journal.compaction_count == c0 + 1
}
