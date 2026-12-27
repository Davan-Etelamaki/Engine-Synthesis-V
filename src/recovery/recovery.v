module recovery

import draft
import os
import sync

pub enum FaultAction {
	reap_job
	quarantine_store
	reset_cuda_graph
	graceful_drain
}

pub struct FaultRecord {
pub:
	job_id  int
	stage   string
	message string
	action  FaultAction
}

pub struct RecoveryStats {
pub:
	total_faults     int
	job_faults       int
	mmap_quarantines int
	graph_resets     int
	eager_fallback   bool
	quarantined_jobs int
	sealed_gen       u64
}

pub struct RecoveryManager {
pub:
	backup_dir string = '/tmp/es_quarantine'
pub mut:
	faults                 []FaultRecord
	quarantined_jobs       map[int]FaultRecord
	eager_fallback         bool
	graph_resets           int
	mmap_quarantines       int
	job_faults             int
	watchdog_rollbacks     int
	last_sealed_gen        u64
	watchdog               CoherenceWatchdog = new_coherence_watchdog()
	control_slot           SeqlockControlSlot
	seal_slot              SealWindowSlot
	journal                IntentJournal
	mu                     &sync.Mutex = sync.new_mutex()
mut:
	quarantined_order      []int
	quarantined_order_head int
}

pub fn new_recovery_manager(backup_dir string) RecoveryManager {
	dir := if backup_dir.trim_space().len > 0 { backup_dir } else { '/tmp/es_quarantine' }
	return new_recovery_manager_durable(dir, '') or {
		RecoveryManager{
			backup_dir:       dir
			faults:           []FaultRecord{}
			quarantined_jobs: map[int]FaultRecord{}
			watchdog:         new_coherence_watchdog()
			control_slot:     new_seqlock_control_slot()
			seal_slot:        new_seal_window_slot()
			mu:               sync.new_mutex()
		}
	}
}

// Creates a RecoveryManager backed by a durable on-disk WAL intent journal.
fn new_recovery_manager_durable(backup_dir string, journal_path string) !RecoveryManager {
	dir := if backup_dir.trim_space().len > 0 { backup_dir } else { '/tmp/es_quarantine' }
	journal := new_intent_journal(journal_path)!
	return RecoveryManager{
		backup_dir:       dir
		faults:           []FaultRecord{}
		quarantined_jobs: map[int]FaultRecord{}
		watchdog:         new_coherence_watchdog()
		control_slot:     new_seqlock_control_slot()
		seal_slot:        new_seal_window_slot()
		journal:          journal
		mu:               sync.new_mutex()
	}
}

pub fn quarantine_corrupt_file(path string, backup_dir string) !string {
	if !os.exists(path) {
		return error('missing target to quarantine: ${path}')
	}
	os.mkdir_all(backup_dir)!
	base := os.join_path(backup_dir, os.file_name(path) + '.corrupt')
	mut dst := base
	mut suffix := 1
	for os.exists(dst) {
		dst = '${base}.${suffix}'
		suffix++
	}
	os.mv(path, dst) or {
		eprintln('[recovery] quarantine_corrupt_file mv failed (${path} -> ${dst}): ${err}')
		return err
	}
	return dst
}

pub fn decide_recovery(stage string) FaultAction {
	return match stage {
		'cuda_graph_capture' { .reset_cuda_graph }
		'mmap_store_load' { .quarantine_store }
		'shutdown' { .graceful_drain }
		else { .reap_job }
	}
}

pub const max_fault_records = 1024
pub const max_quarantined_jobs = 1024

fn (mut r RecoveryManager) append_fault_locked(rec FaultRecord) {
	if r.faults.len >= max_fault_records {
		drop := r.faults.len - max_fault_records + 1
		r.faults = r.faults[drop..].clone()
	}
	r.faults << rec
}

fn (mut r RecoveryManager) quarantine_job_locked(job_id int, rec FaultRecord) {
	if job_id in r.quarantined_jobs {
		r.quarantined_jobs[job_id] = rec
		return
	}
	for r.quarantined_jobs.len >= max_quarantined_jobs
		&& r.quarantined_order_head < r.quarantined_order.len {
		oldest := r.quarantined_order[r.quarantined_order_head]
		r.quarantined_order_head++
		if oldest in r.quarantined_jobs {
			r.quarantined_jobs.delete(oldest)
		}
	}
	for r.quarantined_jobs.len >= max_quarantined_jobs {
		mut evicted := false
		for k, _ in r.quarantined_jobs {
			r.quarantined_jobs.delete(k)
			evicted = true
			break
		}
		if !evicted {
			break
		}
	}
	if r.quarantined_order_head >= 512
		&& r.quarantined_order_head * 2 >= r.quarantined_order.len {
		r.quarantined_order = r.quarantined_order[r.quarantined_order_head..].clone()
		r.quarantined_order_head = 0
	}
	r.quarantined_jobs[job_id] = rec
	r.quarantined_order << job_id
}

pub fn (mut r RecoveryManager) contain_job_fault(job_id int, stage string, message string) FaultRecord {
	r.mu.@lock()
	defer {
		r.mu.unlock()
	}
	mut guard := r.seal_slot.try_claim_seal(seal_window_max_retries)
	defer {
		guard.release()
	}
	if guard.claimed {
		r.last_sealed_gen = guard.claimed_gen
	}
	action := decide_recovery(stage)
	tx_id := r.journal.begin_intent(.fault_job, 'job:${job_id}:${stage}', []u8{}, message.bytes()) or {
		u64(0)
	}
	rec := FaultRecord{
		job_id: job_id
		stage: stage
		message: message
		action: action
	}
	r.append_fault_locked(rec)
	match action {
		.reset_cuda_graph {
			r.eager_fallback = true
			r.graph_resets++
			r.control_slot.publish(ControlPlaneAdvice{
				max_draft_width:  1
				spec_enabled:     false
				temp_scale_milli: 1000
				valid_until_step: r.watchdog.total_steps + 64
			})
		}
		.quarantine_store {
			r.mmap_quarantines++
		}
		.graceful_drain {}
		.reap_job {
			if job_id >= 0 {
				r.quarantine_job_locked(job_id, rec)
			}
		}
	}
	r.job_faults++
	if tx_id != 0 {
		r.journal.commit_intent(tx_id) or {
			eprintln('[recovery] WARN: record_fault commit_intent(${tx_id}) failed: ${err}')
		}
		if r.journal.durable_writes >= 64 && r.journal.durable_writes % 64 == 0 {
			_ = r.journal.compact() or { CompactionStats{} }
		}
	}
	return rec
}

// observe_decoded_token feeds a real decoded token and speculative acceptance
// outcome into the O(1) CoherenceWatchdog, applying bounded rollback if tripped.
pub fn (mut r RecoveryManager) observe_decoded_token(tok_id u32, is_spec bool, accepted bool) WatchdogDecision {
	r.mu.@lock()
	defer {
		r.mu.unlock()
	}
	wd := r.watchdog.observe_step(tok_id, is_spec, accepted)
	if wd.triggered && wd.rollback_allowed {
		rewound := r.watchdog.rewind(1)
		r.watchdog_rollbacks += rewound
	}
	return wd
}

pub fn (mut r RecoveryManager) is_job_quarantined(job_id int) bool {
	r.mu.@lock()
	defer {
		r.mu.unlock()
	}
	return job_id in r.quarantined_jobs
}

pub fn (mut r RecoveryManager) clear_job_fault(job_id int) {
	mut should_compact := false
	r.mu.@lock()
	tx_id := r.journal.begin_intent(.clear_fault, 'job:${job_id}', []u8{}, []u8{}) or { u64(0) }
	r.quarantined_jobs.delete(job_id)
	if r.seal_slot.try_bump_generation() {
		r.last_sealed_gen = r.seal_slot.generation()
	}
	if r.quarantined_jobs.len == 0 {
		r.quarantined_order.clear()
		r.quarantined_order_head = 0
		r.watchdog.reset()
	}
	if tx_id != 0 {
		r.journal.commit_intent(tx_id) or {
			eprintln('[recovery] WARN: clear_job_fault commit_intent(${tx_id}) failed: ${err}')
		}
		should_compact = r.journal.durable_writes >= 64 && r.journal.durable_writes % 64 == 0
	}
	r.mu.unlock()
	if should_compact {
		_ = r.compact_intent_journal() or { CompactionStats{} }
	}
}

pub fn (mut r RecoveryManager) quarantine_and_rebuild_mmap(path string, cap int) !(string, draft.MmapStore) {
	backup_dir := r.backup_dir
	r.mu.@lock()
	tx_id := r.journal.begin_intent(.quarantine_file, path, path.bytes(), backup_dir.bytes()) or {
		u64(0)
	}
	r.mu.unlock()
	mut quarantined := ''
	if os.exists(path) {
		quarantined = quarantine_corrupt_file(path, backup_dir) or {
			eprintln('[recovery] quarantine_corrupt_file failed for ${path} -> ${backup_dir}: ${err}')
			if tx_id != 0 {
				r.mu.@lock()
				r.journal.abort_intent(tx_id, 'quarantine_mv_failed') or {
					eprintln('[recovery] WARN: abort_intent(${tx_id}, quarantine_mv_failed) failed: ${err}')
				}
				r.mu.unlock()
			}
			return err
		}
	}
	store := draft.open_mmap_file(path, cap) or {
		eprintln('[recovery] open_mmap_file failed after quarantine for ${path} (quarantined=${quarantined}): ${err}')
		r.mu.@lock()
		if tx_id != 0 {
			r.journal.abort_intent(tx_id, 'reopen_failed') or {
				eprintln('[recovery] WARN: abort_intent(${tx_id}, reopen_failed) failed: ${err}')
			}
		}
		r.mmap_quarantines++
		r.append_fault_locked(FaultRecord{
			job_id: -1
			stage: 'mmap_store_load'
			message: 'quarantined ${path} -> ${quarantined}; reopen failed: ${err}'
			action: .quarantine_store
		})
		r.mu.unlock()
		return err
	}
	r.mu.@lock()
	if tx_id != 0 {
		r.journal.commit_intent(tx_id) or {
			eprintln('[recovery] WARN: quarantine commit_intent(${tx_id}) failed: ${err}')
		}
	}
	r.mmap_quarantines++
	r.append_fault_locked(FaultRecord{
		job_id: -1
		stage: 'mmap_store_load'
		message: 'quarantined ${path} -> ${quarantined}'
		action: .quarantine_store
	})
	r.mu.unlock()
	return quarantined, store
}

fn (mut r RecoveryManager) compact_intent_journal() !CompactionStats {
	r.mu.@lock()
	defer {
		r.mu.unlock()
	}
	return r.journal.compact()
}

pub fn (mut r RecoveryManager) handle_graph_capture_failure(err_msg string) FaultRecord {
	r.mu.@lock()
	defer {
		r.mu.unlock()
	}
	r.eager_fallback = true
	r.graph_resets++
	r.control_slot.publish(ControlPlaneAdvice{
		max_draft_width:  1
		spec_enabled:     false
		temp_scale_milli: 1000
		valid_until_step: r.watchdog.total_steps + 64
	})
	rec := FaultRecord{
		job_id: -1
		stage: 'cuda_graph_capture'
		message: err_msg
		action: .reset_cuda_graph
	}
	r.append_fault_locked(rec)
	return rec
}

pub fn (mut r RecoveryManager) is_eager_fallback() bool {
	r.mu.@lock()
	defer {
		r.mu.unlock()
	}
	return r.eager_fallback
}

pub fn (mut r RecoveryManager) clear_eager_fallback() {
	r.mu.@lock()
	defer {
		r.mu.unlock()
	}
	r.eager_fallback = false
	r.control_slot.publish(ControlPlaneAdvice{
		max_draft_width:  8
		spec_enabled:     true
		temp_scale_milli: 1000
		valid_until_step: r.watchdog.total_steps + 64
	})
}

pub fn (mut r RecoveryManager) recent_faults(limit int) []FaultRecord {
	r.mu.@lock()
	defer {
		r.mu.unlock()
	}
	if limit <= 0 || r.faults.len <= limit {
		return r.faults.clone()
	}
	return r.faults[r.faults.len - limit..].clone()
}

pub fn (mut r RecoveryManager) stats() RecoveryStats {
	r.mu.@lock()
	defer {
		r.mu.unlock()
	}
	ctrl := r.control_slot.read_or_fallback(r.watchdog.total_steps, default_local_control_advice())
	eager := r.eager_fallback || (ctrl.from_control_plane && !ctrl.advice.spec_enabled && r.graph_resets > 0)
	return RecoveryStats{
		total_faults:     r.faults.len
		job_faults:       r.job_faults
		mmap_quarantines: r.mmap_quarantines
		graph_resets:     r.graph_resets
		eager_fallback:   eager
		quarantined_jobs: r.quarantined_jobs.len
		sealed_gen:       r.last_sealed_gen
	}
}
