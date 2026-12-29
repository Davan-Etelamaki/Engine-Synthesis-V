module core

fn (mut j Job) ingest_sam_delta(target_len int) {
	n := if target_len < j.tokens.len { target_len } else { j.tokens.len }
	if n < j.sam_ingested {
		j.sam.reset()
		j.sam_ingested = 0
	}
	if n <= j.sam_ingested {
		return
	}
	mut start := j.sam_ingested
	if j.sam.max_window > 0 && n - start > j.sam.max_window {
		j.sam.reset()
		start = n - j.sam.max_window
		j.sam.ingest(j.tokens[start..n])
	} else if start == j.sam.ingested {
		j.sam.ingest(j.tokens[..n])
	} else {
		for i := start; i < n; i++ {
			j.sam.extend(j.tokens[i])
		}
	}
	j.sam_ingested = n
}

// flush_before_cancel commits any queued disk persistence items before a
// cancelled job's state is released. Logs loudly if pending items remain.
fn (mut s Scheduler) flush_before_cancel(job_id int) int {
	if s.pending_disk_persists.len == 0 {
		return 0
	}
	flushed := s.flush_pending_disk_persistence(s.pending_disk_persists.len)
	if s.pending_disk_persists.len > 0 {
		eprintln('[scheduler] WARN: flush_before_cancel job=${job_id} left ${s.pending_disk_persists.len} pending disk persist item(s)')
	}
	return flushed
}
