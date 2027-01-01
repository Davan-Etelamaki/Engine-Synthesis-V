module core

import draft.control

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

const max_pending_disk_persist_retries = 3

// flush_one_pending_disk_persist attempts to persist a single queued prefix item.
// Returns (item_ok, transient_busy); callers re-queue only on transient busy while
// retries remain below max_pending_disk_persist_retries.
fn (mut s Scheduler) flush_one_pending_disk_persist(item PendingDiskPersist) (bool, bool) {
	mut item_ok := true
	mut perm_fail := false
	if !s.gdn_milestones.has_disk_hash(item.nch) {
		if slab := s.gdn_milestones.get_slot_pinned(item.ckpt_id) {
			ok := s.gdn_milestones.persist_slab_by_hash(item.nch, slab)
			s.gdn_milestones.unpin_slot(item.ckpt_id)
			if !ok {
				item_ok = false
				perm_fail = true
				eprintln('[scheduler] WARN: persist_slab_by_hash failed for nch=${item.nch} ckpt_id=${item.ckpt_id}')
			}
		} else {
			item_ok = false
			perm_fail = true
			eprintln('[scheduler] WARN: gdn checkpoint slot unavailable for nch=${item.nch} ckpt_id=${item.ckpt_id}')
		}
	}
	if exp_fn := s.on_export_kv_page {
		for pi := 0; pi < item.chashes.len && pi < item.page_ids.len; pi++ {
			ch := item.chashes[pi]
			if ch != 0 && !s.pt.has_disk_page(ch) {
				if payload := exp_fn(item.page_ids[pi]) {
					if payload.len > 0 {
						if s.pt.dual_stream_dma {
							wrote := s.pt.put_disk_page_background(ch, payload) or {
								eprintln('[scheduler] WARN: put_disk_page_background failed for ch=${ch} page_id=${item.page_ids[pi]}: ${err}')
								return false, false
							}
							if !wrote {
								eprintln('[scheduler] WARN: put_disk_page_background deferred (busy) for ch=${ch} page_id=${item.page_ids[pi]}')
								return false, !perm_fail
							}
						} else {
							s.pt.put_disk_page(ch, payload) or {
								item_ok = false
								perm_fail = true
								eprintln('[scheduler] WARN: put_disk_page failed for ch=${ch} page_id=${item.page_ids[pi]}: ${err}')
							}
						}
					}
				} else {
					item_ok = false
					perm_fail = true
					eprintln('[scheduler] WARN: on_export_kv_page returned none for ch=${ch} page_id=${item.page_ids[pi]}')
				}
			}
		}
	} else if item.chashes.len > 0 {
		item_ok = false
		eprintln('[scheduler] WARN: on_export_kv_page unavailable for nch=${item.nch} pages=${item.chashes.len}')
	}
	return item_ok, false
}

fn (mut s Scheduler) restore_dflash_prime_consumer(prev_sc ?fn (control.DFlashPrimeEntry) !) {
	if cb := s.on_dflash_prime {
		s.spec_ctrl.set_dflash_prime_consumer(cb)
	} else if cb := prev_sc {
		s.spec_ctrl.set_dflash_prime_consumer(cb)
	}
}
