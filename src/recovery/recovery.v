module recovery

import draft
import os
import sync

#flag linux -D_GNU_SOURCE
#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>

fn C.openat(dirfd int, pathname &char, flags int, mode u32) int
fn C.renameat2(olddirfd int, oldpath &char, newdirfd int, newpath &char, flags u32) int

const quarantine_rename_noreplace = u32(1)
const quarantine_max_suffix = 1024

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
	job_watchdogs          map[int]CoherenceWatchdog
	control_slot           SeqlockControlSlot
	seal_slot              SealWindowSlot
	journal                IntentJournal
	mu                     &sync.Mutex = sync.new_mutex()
mut:
	quarantined_order        []int
	quarantined_order_head   int
	job_watchdog_order       []int
	job_watchdog_order_head  int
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
	if path.len == 0 || backup_dir.len == 0 {
		return error('quarantine_corrupt_file: path and backup_dir must be non-empty')
	}
	os.mkdir_all(backup_dir)!
	src_dir := if os.dir(path).len > 0 { os.dir(path) } else { '.' }
	src_name := os.file_name(path)
	if src_name.len == 0 || src_name == '.' || src_name == '..' {
		return error('quarantine_corrupt_file: invalid target filename in ${path}')
	}
	src_dfd := C.open(&char(src_dir.str), wal_dir_safe_flags, u32(0))
	if src_dfd < 0 {
		return error('quarantine_corrupt_file: open source dir failed ${src_dir} (errno=${C.errno})')
	}
	defer {
		if C.close(src_dfd) != 0 {
			eprintln('[recovery] WARN: close failed on source dirfd ${src_dir} (errno=${C.errno})')
		}
	}
	// Verify source target exists and is not a symlink using dirfd-relative O_NOFOLLOW.
	probe_fd := C.openat(src_dfd, &char(src_name.str), C.O_RDONLY | wal_open_safe_flags, u32(0))
	if probe_fd < 0 {
		if C.errno == C.ENOENT {
			return error('missing target to quarantine: ${path}')
		}
		if C.errno == C.ELOOP {
			return error('quarantine_corrupt_file: refusing symlink target ${path}')
		}
		return error('quarantine_corrupt_file: openat probe failed for ${path} (errno=${C.errno})')
	}
	if C.close(probe_fd) != 0 {
		return error('quarantine_corrupt_file: close failed on probe fd for ${path} (errno=${C.errno})')
	}
	dst_dfd := C.open(&char(backup_dir.str), wal_dir_safe_flags, u32(0))
	if dst_dfd < 0 {
		return error('quarantine_corrupt_file: open backup dir failed ${backup_dir} (errno=${C.errno})')
	}
	defer {
		if C.close(dst_dfd) != 0 {
			eprintln('[recovery] WARN: close failed on backup dirfd ${backup_dir} (errno=${C.errno})')
		}
	}
	base_name := src_name + '.corrupt'
	for suffix := 0; suffix < quarantine_max_suffix; suffix++ {
		dst_name := if suffix == 0 { base_name } else { '${base_name}.${suffix}' }
		rc := C.renameat2(src_dfd, &char(src_name.str), dst_dfd, &char(dst_name.str),
			quarantine_rename_noreplace)
		if rc == 0 {
			if C.fsync(dst_dfd) != 0 {
				eprintln('[recovery] WARN: fsync failed on backup dir ${backup_dir} (errno=${C.errno})')
			}
			if C.fsync(src_dfd) != 0 {
				eprintln('[recovery] WARN: fsync failed on source dir ${src_dir} (errno=${C.errno})')
			}
			return os.join_path(backup_dir, dst_name)
		}
		if C.errno == C.EEXIST {
			continue
		}
		err_no := C.errno
		eprintln('[recovery] quarantine_corrupt_file renameat2 failed (${path} -> ${os.join_path(backup_dir, dst_name)}, errno=${err_no})')
		return error('quarantine_corrupt_file: renameat2 failed for ${path} (errno=${err_no})')
	}
	return error('quarantine_corrupt_file: exhausted ${quarantine_max_suffix} collision suffixes for ${path}')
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
pub const max_job_watchdogs = 1024
const recovery_max_message_bytes = 512

const recovery_reserved_tags = [
	'header_read_timeout:',
	'cuda_graph_capture:',
	'wal_valve_abort:',
	'mmap_store_load:',
	'shutdown:',
	'timeout:',
	'internal:',
	'sigterm:',
	'sigkill:',
	'defer:',
	'panic:',
	'fatal:',
	'retry:',
	'abort:',
	'admin:',
	'auth:',
	'oom:',
]

fn truncate_utf8_safe(s string, max_bytes int) string {
	if s.len <= max_bytes {
		return s
	}
	mut end := max_bytes
	for end > 0 && (s[end] & 0xc0) == 0x80 {
		end--
	}
	return s[..end]
}

// scrub_recovery_message strips ASCII control characters, ANSI escapes, and
// reserved internal classification tag prefixes (such as `defer:` / `timeout:`)
// so unexpected panic or error text cannot spoof upstream recovery handlers.
pub fn scrub_recovery_message(raw string) string {
	mut clean := []u8{cap: raw.len}
	mut i := 0
	for i < raw.len {
		b := raw[i]
		// Drop ANSI CSI escape sequences (\x1b[ ... <final byte>).
		if b == 0x1b && i + 1 < raw.len && raw[i + 1] == `[` {
			i += 2
			for i < raw.len && raw[i] >= 0x20 && raw[i] <= 0x3f {
				i++
			}
			if i < raw.len && raw[i] >= 0x40 && raw[i] <= 0x7e {
				i++
			}
			continue
		}
		if b == `\n` || b == `\r` || b == `\t` {
			if clean.len > 0 && clean[clean.len - 1] != ` ` {
				clean << ` `
			}
			i++
			continue
		}
		if b < 0x20 || b == 0x7f {
			i++
			continue
		}
		clean << b
		i++
	}
	mut msg := clean.bytestr().trim_space()
	for {
		lower := msg.to_lower()
		mut changed := false
		for tag in recovery_reserved_tags {
			idx := lower.index(tag) or { continue }
			msg = (msg[..idx] + msg[idx + tag.len..]).trim_space()
			changed = true
			break
		}
		if !changed {
			break
		}
	}
	// Collapse repeated ASCII spaces introduced by stripping embedded tags.
	mut collapsed := []u8{cap: msg.len}
	mut prev_space := false
	for b in msg.bytes() {
		if b == ` ` {
			if !prev_space {
				collapsed << b
			}
			prev_space = true
		} else {
			collapsed << b
			prev_space = false
		}
	}
	final_msg := truncate_utf8_safe(collapsed.bytestr().trim_space(), recovery_max_message_bytes)
	if final_msg.len == 0 {
		return 'unspecified_fault'
	}
	return final_msg
}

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
	safe_msg := scrub_recovery_message(message)
	tx_id := r.journal.begin_intent(.fault_job, 'job:${job_id}:${stage}', []u8{}, safe_msg.bytes()) or {
		u64(0)
	}
	rec := FaultRecord{
		job_id: job_id
		stage: stage
		message: safe_msg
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

fn (mut r RecoveryManager) store_job_watchdog_locked(job_id int, wd CoherenceWatchdog) {
	if job_id in r.job_watchdogs {
		r.job_watchdogs[job_id] = wd
		return
	}
	for r.job_watchdogs.len >= max_job_watchdogs
		&& r.job_watchdog_order_head < r.job_watchdog_order.len {
		oldest := r.job_watchdog_order[r.job_watchdog_order_head]
		r.job_watchdog_order_head++
		if oldest in r.job_watchdogs {
			r.job_watchdogs.delete(oldest)
		}
	}
	for r.job_watchdogs.len >= max_job_watchdogs {
		mut evicted := false
		for k, _ in r.job_watchdogs {
			r.job_watchdogs.delete(k)
			evicted = true
			break
		}
		if !evicted {
			break
		}
	}
	if r.job_watchdog_order_head >= 512
		&& r.job_watchdog_order_head * 2 >= r.job_watchdog_order.len {
		r.job_watchdog_order = r.job_watchdog_order[r.job_watchdog_order_head..].clone()
		r.job_watchdog_order_head = 0
	}
	r.job_watchdogs[job_id] = wd
	r.job_watchdog_order << job_id
}

fn (mut r RecoveryManager) remove_job_watchdog_order_locked(job_id int) {
	mut idx := r.job_watchdog_order_head
	for idx < r.job_watchdog_order.len {
		if r.job_watchdog_order[idx] == job_id {
			r.job_watchdog_order.delete(idx)
			continue
		}
		idx++
	}
	if r.job_watchdog_order_head >= r.job_watchdog_order.len {
		r.job_watchdog_order.clear()
		r.job_watchdog_order_head = 0
	} else if r.job_watchdog_order_head >= 512
		&& r.job_watchdog_order_head * 2 >= r.job_watchdog_order.len {
		r.job_watchdog_order = r.job_watchdog_order[r.job_watchdog_order_head..].clone()
		r.job_watchdog_order_head = 0
	}
}

// observe_decoded_token_for_job feeds a decoded token and speculative acceptance
// outcome into a job-scoped CoherenceWatchdog so unrelated concurrent jobs cannot
// cross-trigger rollback or acceptance collapse alarms.
pub fn (mut r RecoveryManager) observe_decoded_token_for_job(job_id int, tok_id u32, is_spec bool, accepted bool) WatchdogDecision {
	r.mu.@lock()
	defer {
		r.mu.unlock()
	}
	// Advance the authoritative global step clock so control_slot TTL expiry fires.
	r.watchdog.total_steps++
	mut wd_state := r.job_watchdogs[job_id] or { new_coherence_watchdog() }
	wd := wd_state.observe_step(tok_id, is_spec, accepted)
	if wd.triggered && wd.rollback_allowed {
		rewound := wd_state.rewind(1)
		r.watchdog_rollbacks += rewound
	}
	r.store_job_watchdog_locked(job_id, wd_state)
	return wd
}

// clear_job_watchdog removes per-job watchdog state when a job finishes.
pub fn (mut r RecoveryManager) clear_job_watchdog(job_id int) {
	r.mu.@lock()
	defer {
		r.mu.unlock()
	}
	if job_id in r.job_watchdogs {
		mut wd := r.job_watchdogs[job_id]
		wd.reset()
		r.job_watchdogs.delete(job_id)
	}
	r.remove_job_watchdog_order_locked(job_id)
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
	if job_id in r.job_watchdogs {
		mut wd := r.job_watchdogs[job_id]
		wd.reset()
		r.job_watchdogs.delete(job_id)
	}
	r.remove_job_watchdog_order_locked(job_id)
	if r.seal_slot.try_bump_generation() {
		r.last_sealed_gen = r.seal_slot.generation()
	}
	if r.quarantined_jobs.len == 0 {
		r.quarantined_order.clear()
		r.quarantined_order_head = 0
	}
	if r.job_watchdogs.len == 0 {
		r.job_watchdog_order.clear()
		r.job_watchdog_order_head = 0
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
			message: scrub_recovery_message('quarantined ${path} -> ${quarantined}; reopen failed: ${err}')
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
		message: scrub_recovery_message('quarantined ${path} -> ${quarantined}')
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
		message: scrub_recovery_message(err_msg)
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
