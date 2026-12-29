module core

// release_prefix_ring_record removes ckpt_id from prefix_ring_records and
// releases its ring slot when that slot still holds the record's digest.
fn (mut s Scheduler) release_prefix_ring_record(ckpt_id int) {
	if ckpt_id < 0 {
		return
	}
	rec := s.prefix_ring_records[ckpt_id] or { return }
	s.prefix_ring_records.delete(ckpt_id)
	if s.pt != unsafe { nil } && rec.slot_id >= 0 && rec.slot_id < s.pt.prefix_ring.slots.len {
		sl := s.pt.prefix_ring.slots[rec.slot_id]
		if sl.digest_hi == rec.digest_hi && sl.digest_lo == rec.digest_lo {
			s.pt.prefix_ring.release_slot(rec.slot_id)
		}
	}
}

// capture_prefix_ring_record packs the live multi-layer KV pages and GDN
// milestone state of a captured prefix into the PageTable double-buffered ring.
// It requires both model page hooks and packs exactly the representation that
// restore_prefix_ring_record consumes; any missing hook/slab/state fails closed.
fn (mut s Scheduler) capture_prefix_ring_record(ckpt_id int, slot int, prefix_pages []int, ps int, tokens []u32) bool {
	if ckpt_id >= 0 {
		s.release_prefix_ring_record(ckpt_id)
	}
	if ckpt_id < 0 || prefix_pages.len == 0 || ps <= 0 || tokens.len == 0 {
		eprintln('[scheduler] WARN: prefix ring capture rejected invalid args ckpt=${ckpt_id}')
		return false
	}
	if s.pt == unsafe { nil } {
		eprintln('[scheduler] WARN: prefix ring capture rejected nil PageTable ckpt=${ckpt_id}')
		return false
	}
	if s.on_export_kv_page == none || s.on_import_kv_page == none {
		eprintln('[scheduler] WARN: prefix ring capture requires both KV export and import hooks ckpt=${ckpt_id}')
		return false
	}
	export_hook := s.on_export_kv_page or {
		eprintln('[scheduler] WARN: prefix ring export hook unavailable ckpt=${ckpt_id}')
		return false
	}
	mut kv_layers := [][]u8{cap: prefix_pages.len}
	for pid in prefix_pages {
		if pid < 0 || pid >= s.pt.pages.len || s.pt.pages[pid].state == .free_page {
			eprintln('[scheduler] WARN: prefix ring capture invalid page pid=${pid} ckpt=${ckpt_id}')
			return false
		}
		data := export_hook(pid) or {
			eprintln('[scheduler] WARN: prefix ring export failed ckpt=${ckpt_id} pid=${pid}: ${err}')
			return false
		}
		if data.len == 0 {
			eprintln('[scheduler] WARN: prefix ring export returned empty page ckpt=${ckpt_id} pid=${pid}')
			return false
		}
		kv_layers << data
	}
	slab := s.gdn_milestones.get_slot(ckpt_id) or {
		eprintln('[scheduler] WARN: prefix ring capture missing GDN slab ckpt=${ckpt_id} slot=${slot}')
		return false
	}
	if slab.gdn_ptr == unsafe { nil } || slab.gdn_bytes == 0 || slab.gdn_bytes > u64(max_int)
		|| slab.ple_ptr == unsafe { nil } || slab.ple_bytes == 0 || slab.ple_bytes > u64(max_int) {
		eprintln('[scheduler] WARN: prefix ring capture incomplete GDN slab ckpt=${ckpt_id} slot=${slot} gdn_bytes=${slab.gdn_bytes} ple_bytes=${slab.ple_bytes}')
		return false
	}
	mut gdn := []u8{len: int(slab.gdn_bytes)}
	unsafe { vmemcpy(gdn.data, slab.gdn_ptr, gdn.len) }
	mut ple := []u8{len: int(slab.ple_bytes)}
	unsafe { vmemcpy(ple.data, slab.ple_ptr, ple.len) }
	ssm_layers := [gdn, ple]
	salt := s.prefix_ring_salt ^ u64(ckpt_id)
	sid, dhi, dlo := s.pt.prefix_ring.pack_all_layers(tokens, salt, kv_layers, ssm_layers) or {
		eprintln('[scheduler] WARN: prefix ring pack failed ckpt=${ckpt_id}: ${err}')
		return false
	}
	s.prefix_ring_records[ckpt_id] = PrefixRingRecord{
		slot_id:     sid
		digest_hi:   dhi
		digest_lo:   dlo
		page_ids:    prefix_pages.clone()
		page_size:   ps
		token_count: tokens.len
		salt:        salt
	}
	s.prune_prefix_ring_records()
	return true
}

// evict_gdn_milestone_and_ring evicts a GDN milestone slot and removes any
// corresponding prefix_ring_records entry so the map can never leak.
fn (mut s Scheduler) evict_gdn_milestone_and_ring(ckpt_id int) {
	if ckpt_id < 0 {
		return
	}
	s.gdn_milestones.evict_slot(ckpt_id)
	s.release_prefix_ring_record(ckpt_id)
}

// clear_gdn_checkpoint_and_ring clears a radix-tree GDN checkpoint and removes
// any corresponding prefix_ring_records entry.
fn (mut s Scheduler) clear_gdn_checkpoint_and_ring(ckpt_id int) {
	if ckpt_id < 0 {
		return
	}
	s.radix_tree.clear_gdn_checkpoint(ckpt_id)
	s.release_prefix_ring_record(ckpt_id)
}

// prune_prefix_ring_records enforces a hard cap matching min(gdn_milestones max
// slots, prefix_ring.ring_cap) and removes entries whose checkpoint is no longer resident.
fn (mut s Scheduler) prune_prefix_ring_records() {
	mut max_cap := if s.gdn_milestones.slabs.len > 0 {
		s.gdn_milestones.slabs.len
	} else if s.gdn_milestones.capacity > 0 {
		s.gdn_milestones.capacity
	} else {
		64
	}
	if s.pt != unsafe { nil } && s.pt.prefix_ring.ring_cap > 0 && s.pt.prefix_ring.ring_cap < max_cap {
		max_cap = s.pt.prefix_ring.ring_cap
	}
	if s.prefix_ring_records.len <= max_cap {
		return
	}
	mut stale := []int{}
	for cid, _ in s.prefix_ring_records {
		if !s.gdn_milestones.contains(cid) {
			stale << cid
		}
	}
	for cid in stale {
		s.release_prefix_ring_record(cid)
	}
	for s.prefix_ring_records.len > max_cap {
		mut oldest := -1
		for cid, _ in s.prefix_ring_records {
			if oldest < 0 || cid < oldest {
				oldest = cid
			}
		}
		if oldest < 0 {
			break
		}
		s.release_prefix_ring_record(oldest)
	}
}

// restore_prefix_ring_record unpacks a captured prefix ring slot and imports
// every KV layer page back through the real model page import hook. Every
// destination page and every SSM payload length is validated; any mismatch or
// missing hook fails closed and is reported to the caller.
fn (mut s Scheduler) restore_prefix_ring_record(ckpt_id int, dst_pages []int) bool {
	if s.pt == unsafe { nil } || ckpt_id !in s.prefix_ring_records {
		eprintln('[scheduler] WARN: prefix ring restore missing record ckpt=${ckpt_id}')
		return false
	}
	if s.on_import_kv_page == none || s.on_export_kv_page == none {
		eprintln('[scheduler] WARN: prefix ring restore requires both KV export and import hooks ckpt=${ckpt_id}')
		return false
	}
	imp_fn := s.on_import_kv_page or {
		eprintln('[scheduler] WARN: prefix ring import hook unavailable ckpt=${ckpt_id}')
		return false
	}
	exp_fn := s.on_export_kv_page or {
		eprintln('[scheduler] WARN: prefix ring export hook unavailable ckpt=${ckpt_id}')
		return false
	}
	rec := s.prefix_ring_records[ckpt_id]
	if rec.page_ids.len == 0 || rec.page_size <= 0 || dst_pages.len == 0 || dst_pages.len != rec.page_ids.len {
		eprintln('[scheduler] WARN: prefix ring restore page count mismatch ckpt=${ckpt_id} dst=${dst_pages.len} recorded=${rec.page_ids.len}')
		return false
	}
	for pid in dst_pages {
		if pid < 0 || pid >= s.pt.pages.len || s.pt.pages[pid].state == .free_page {
			eprintln('[scheduler] WARN: prefix ring restore destination page not live ckpt=${ckpt_id} pid=${pid}')
			return false
		}
	}
	slab := s.gdn_milestones.get_slot(ckpt_id) or {
		eprintln('[scheduler] WARN: prefix ring restore missing GDN slab ckpt=${ckpt_id}')
		return false
	}
	if slab.gdn_ptr == unsafe { nil } || slab.gdn_bytes == 0 || slab.ple_ptr == unsafe { nil }
		|| slab.ple_bytes == 0 {
		eprintln('[scheduler] WARN: prefix ring restore incomplete GDN slab ckpt=${ckpt_id}')
		return false
	}
	kv_out, ssm_out := s.pt.prefix_ring.unpack_all_layers(rec.slot_id, rec.digest_hi, rec.digest_lo) or {
		eprintln('[scheduler] WARN: prefix ring unpack failed ckpt=${ckpt_id}: ${err}')
		return false
	}
	// unpack_all_layers consumes and releases rec.slot_id; remove the record now
	// so neither success nor mid-import rollback leaves a dangling slot reference.
	s.prefix_ring_records.delete(ckpt_id)
	if kv_out.len != dst_pages.len {
		eprintln('[scheduler] WARN: prefix ring KV layer count mismatch ckpt=${ckpt_id} got=${kv_out.len} expected=${dst_pages.len}')
		return false
	}
	if ssm_out.len != 2 || u64(ssm_out[0].len) != slab.gdn_bytes || u64(ssm_out[1].len) != slab.ple_bytes {
		eprintln('[scheduler] WARN: prefix ring SSM layer/length mismatch ckpt=${ckpt_id} layers=${ssm_out.len} gdn=${slab.gdn_bytes} ple=${slab.ple_bytes}')
		return false
	}
	// Snapshot destination pages before mutating any page so a mid-import failure
	// rolls back cleanly and never leaves half-restored KV state.
	mut backups := [][]u8{cap: dst_pages.len}
	for pid in dst_pages {
		prev_data := exp_fn(pid) or {
			eprintln('[scheduler] WARN: prefix ring restore backup export failed ckpt=${ckpt_id} pid=${pid}: ${err}')
			return false
		}
		backups << prev_data
	}
	for i, data in kv_out {
		if data.len == 0 {
			eprintln('[scheduler] WARN: prefix ring restore empty KV layer ckpt=${ckpt_id} layer=${i}')
			for j := i - 1; j >= 0; j-- {
				rpid := dst_pages[j]
				imp_fn(rpid, backups[j]) or {
					eprintln('[scheduler] ERROR: prefix ring rollback import failed ckpt=${ckpt_id} pid=${rpid}: ${err}')
				}
			}
			return false
		}
		pid := dst_pages[i]
		imp_fn(pid, data) or {
			eprintln('[scheduler] WARN: prefix ring import failed ckpt=${ckpt_id} pid=${pid}: ${err}')
			for j := i - 1; j >= 0; j-- {
				rpid := dst_pages[j]
				imp_fn(rpid, backups[j]) or {
					eprintln('[scheduler] ERROR: prefix ring rollback import failed ckpt=${ckpt_id} pid=${rpid}: ${err}')
				}
			}
			return false
		}
	}
	unsafe { vmemcpy(slab.gdn_ptr, ssm_out[0].data, ssm_out[0].len) }
	unsafe { vmemcpy(slab.ple_ptr, ssm_out[1].data, ssm_out[1].len) }
	return true
}
