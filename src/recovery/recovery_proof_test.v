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
	q_path, mut store := rm.quarantine_and_rebuild_mmap(mmap_path, 64) or {
		assert false, 'quarantine_and_rebuild_mmap failed: ${err}'
		return
	}
	defer {
		store.close()
	}
	assert os.exists(q_path)
	assert os.exists(mmap_path)
	st := rm.stats()
	assert st.mmap_quarantines == 1
	assert st.total_faults == 1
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
