module draft

// D6-03: MTP KV-only prefill + verify bridge-only single-row finish &
// deferred host-parked DFlash prefill priming.

pub struct MtpVerifySplitPlan {
pub:
	base_pos           int
	draft_len          int
	accepted_len       int
	kv_start_pos       int
	kv_only_rows       int
	bridge_pos         int
	bridge_rows        int
	skip_lm_head_kv    bool
	run_lm_head_bridge bool
	saved_lm_head_rows int
	saved_ms           f64
	is_noop            bool
}

// plan_mtp_verify_split splits MTP verification into:
//   Phase 1 (KV-only prefill): [base_pos .. base_pos + accepted_len - 1] with skip_lm_head = true
//   Phase 2 (bridge finish):   single row at base_pos + accepted_len with run_lm_head = true
// Invariant for draft_len > 0: kv_only_rows + bridge_rows == accepted_len + 1,
// bridge_pos == base_pos + accepted_len, and saved_lm_head_rows == kv_only_rows.
pub fn plan_mtp_verify_split(base_pos int, draft_len int, accepted_len int, lm_head_row_ms f64) MtpVerifySplitPlan {
	if draft_len <= 0 {
		return MtpVerifySplitPlan{
			base_pos:           if base_pos >= 0 { base_pos } else { 0 }
			draft_len:          0
			accepted_len:       0
			kv_start_pos:       if base_pos >= 0 { base_pos } else { 0 }
			kv_only_rows:       0
			bridge_pos:         if base_pos >= 0 { base_pos } else { 0 }
			bridge_rows:        0
			skip_lm_head_kv:    false
			run_lm_head_bridge: false
			saved_lm_head_rows: 0
			saved_ms:           0.0
			is_noop:            true
		}
	}
	pos := if base_pos >= 0 { base_pos } else { 0 }
	acc := if accepted_len < 0 {
		0
	} else if accepted_len > draft_len {
		draft_len
	} else {
		accepted_len
	}
	row_ms := if lm_head_row_ms > 0.0 { lm_head_row_ms } else { 0.0 }
	kv_rows := acc
	return MtpVerifySplitPlan{
		base_pos:           pos
		draft_len:          draft_len
		accepted_len:       acc
		kv_start_pos:       pos
		kv_only_rows:       kv_rows
		bridge_pos:         pos + acc
		bridge_rows:        1
		skip_lm_head_kv:    kv_rows > 0
		run_lm_head_bridge: true
		saved_lm_head_rows: kv_rows
		saved_ms:           f64(kv_rows) * row_ms
		is_noop:            false
	}
}

pub enum DFlashPrimeStatus {
	idle
	parked
	priming
	primed
	invalidated
}

pub struct DFlashPrimeEntry {
pub:
	slot_id      int
	prompt_len   int
	tap_layers   int
	host_bytes   u64
	context_hash u64
	parked_at_ms i64
	priority     int
pub mut:
	status DFlashPrimeStatus = .parked
}

pub struct DFlashPrimeQueue {
pub:
	max_entries      int = 32
	max_parked_bytes u64 = 256 * 1024 * 1024 // 256 MiB host staging budget
pub mut:
	entries      []DFlashPrimeEntry
	parked_bytes u64
	evictions    u64
	primes_done  u64
}

pub fn new_dflash_prime_queue(max_entries int, max_parked_bytes u64) DFlashPrimeQueue {
	me := if max_entries > 0 { max_entries } else { 32 }
	mb := if max_parked_bytes > 0 { max_parked_bytes } else { u64(256 * 1024 * 1024) }
	return DFlashPrimeQueue{
		max_entries:      me
		max_parked_bytes: mb
		entries:          []DFlashPrimeEntry{cap: me}
	}
}

fn (mut q DFlashPrimeQueue) remove_at(idx int) {
	if idx < 0 || idx >= q.entries.len {
		return
	}
	e := q.entries[idx]
	if e.status == .parked || e.status == .priming {
		if q.parked_bytes >= e.host_bytes {
			q.parked_bytes -= e.host_bytes
		} else {
			q.parked_bytes = 0
		}
	}
	q.entries.delete(idx)
}

fn (mut q DFlashPrimeQueue) evict_one_lowest() bool {
	if q.entries.len == 0 {
		return false
	}
	// First reclaim completed/invalidated entries so they never lock out park_prefill.
	for i, e in q.entries {
		if e.status == .primed || e.status == .invalidated || e.status == .idle {
			q.remove_at(i)
			q.evictions++
			return true
		}
	}
	mut victim := -1
	for i, e in q.entries {
		if e.status != .parked {
			continue
		}
		if victim < 0 || e.priority < q.entries[victim].priority
			|| (e.priority == q.entries[victim].priority && e.parked_at_ms < q.entries[victim].parked_at_ms) {
			victim = i
		}
	}
	if victim < 0 {
		return false
	}
	q.remove_at(victim)
	q.evictions++
	return true
}

// park_prefill defers DFlash priming by parking host-side hidden-state tap metadata.
// Returns false if a single entry exceeds max_parked_bytes or has invalid dimensions.
pub fn (mut q DFlashPrimeQueue) park_prefill(slot_id int, prompt_len int, tap_layers int, host_bytes u64, context_hash u64, now_ms i64, priority int) bool {
	if slot_id < 0 || prompt_len <= 0 || tap_layers <= 0 || host_bytes == 0
		|| host_bytes > q.max_parked_bytes {
		return false
	}
	// Replace any existing entry for the same slot_id.
	q.invalidate_slot(slot_id)
	for q.entries.len >= q.max_entries || q.parked_bytes + host_bytes > q.max_parked_bytes {
		if !q.evict_one_lowest() {
			return false
		}
	}
	q.entries << DFlashPrimeEntry{
		slot_id:      slot_id
		prompt_len:   prompt_len
		tap_layers:   tap_layers
		host_bytes:   host_bytes
		context_hash: context_hash
		parked_at_ms: now_ms
		priority:     priority
		status:       .parked
	}
	q.parked_bytes += host_bytes
	return true
}

// claim_prime transitions a parked entry for `slot_id` into `.priming` only if its
// context_hash matches `expected_hash`. Mismatched hashes are invalidated and evicted.
pub fn (mut q DFlashPrimeQueue) claim_prime(slot_id int, expected_hash u64) ?DFlashPrimeEntry {
	for i := 0; i < q.entries.len; i++ {
		if q.entries[i].slot_id == slot_id {
			if q.entries[i].status != .parked {
				return none
			}
			if q.entries[i].context_hash != expected_hash {
				q.remove_at(i)
				return none
			}
			q.entries[i].status = .priming
			return q.entries[i]
		}
	}
	return none
}

// complete_prime marks a `.priming` entry as `.primed` and releases its host-parked byte accounting.
pub fn (mut q DFlashPrimeQueue) complete_prime(slot_id int) bool {
	for i := 0; i < q.entries.len; i++ {
		if q.entries[i].slot_id == slot_id && q.entries[i].status == .priming {
			if q.parked_bytes >= q.entries[i].host_bytes {
				q.parked_bytes -= q.entries[i].host_bytes
			} else {
				q.parked_bytes = 0
			}
			q.entries[i].status = .primed
			q.primes_done++
			return true
		}
	}
	return false
}

pub fn (mut q DFlashPrimeQueue) invalidate_slot(slot_id int) bool {
	for i := 0; i < q.entries.len; i++ {
		if q.entries[i].slot_id == slot_id {
			q.remove_at(i)
			return true
		}
	}
	return false
}

pub fn (q &DFlashPrimeQueue) status_of(slot_id int) DFlashPrimeStatus {
	for e in q.entries {
		if e.slot_id == slot_id {
			return e.status
		}
	}
	return .idle
}
