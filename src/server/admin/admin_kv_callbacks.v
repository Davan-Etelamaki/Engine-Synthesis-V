// Pure KV, snapshot, slot-save, sleep/wake, radix, and hibernate helpers
// invoked by server/http/http_wiring_callbacks.v using scheduler.* and
// contracts.* types only (zero kv/storage/model/cognition direct imports).
module admin

import contracts
import net.http
import scheduler
import server.infra

pub fn encode_page_meta_bytes(phash u64, seq_id int, tok_count int) []u8 {
	mut out := []u8{len: 16}
	for i := 0; i < 8; i++ {
		out[i] = u8((phash >> u64(i * 8)) & 0xff)
	}
	s_u := u32(seq_id)
	t_u := u32(tok_count)
	for i := 0; i < 4; i++ {
		out[8 + i] = u8((s_u >> u32(i * 8)) & 0xff)
		out[12 + i] = u8((t_u >> u32(i * 8)) & 0xff)
	}
	return out
}

pub fn capture_gdn_milestone_for_slot(mut sched_ref scheduler.Scheduler, gdn_slot int, num_toks int, job_idx int) !int {
	if snap_fn := sched_ref.on_snapshot_milestone {
		ckpt_id := sched_ref.next_ckpt_id
		sched_ref.next_ckpt_id++
		mut slab := sched_ref.gdn_milestones.alloc_slot(ckpt_id, num_toks, []i64{}, 0) or {
			for cid in sched_ref.gdn_milestones.drain_evicted_ckpts() {
				if cid >= 0 && !sched_ref.gdn_milestones.contains(cid) {
					sched_ref.radix_tree.clear_gdn_checkpoint(cid)
				}
			}
			return error('failed to allocate GDN milestone slab for slot ${gdn_slot}')
		}
		for cid in sched_ref.gdn_milestones.drain_evicted_ckpts() {
			if cid >= 0 && !sched_ref.gdn_milestones.contains(cid) {
				sched_ref.radix_tree.clear_gdn_checkpoint(cid)
			}
		}
		hist, plen := snap_fn(gdn_slot, slab.gdn_ptr, slab.ple_ptr) or {
			sched_ref.gdn_milestones.evict_slot(ckpt_id)
			return error('failed to capture GDN milestone for slot ${gdn_slot}: ${err.msg()}')
		}
		slab.slot_id_hist = hist
		slab.photon_coarse_len = plen
		return ckpt_id
	}
	mut matched_idx := -1
	if job_idx >= 0 && job_idx < sched_ref.jobs.len && sched_ref.jobs[job_idx].gdn_slot == gdn_slot {
		matched_idx = job_idx
	} else {
		for idx, j in sched_ref.jobs {
			if j.gdn_slot == gdn_slot && !j.finished && !j.cancelled && !j.faulted {
				matched_idx = idx
				break
			}
		}
	}
	if matched_idx >= 0 {
		j := sched_ref.jobs[matched_idx]
		if j.gdn_state.conv_state.len > 0 || j.gdn_state.ssm_state.len > 0 {
			mut slot_for_save := j.gdn_state
			if num_toks > 0 {
				slot_for_save.base_seq_pos = num_toks
			}
			if sched_ref.next_ckpt_id > sched_ref.gdn_milestones.next_ckpt_id {
				sched_ref.gdn_milestones.next_ckpt_id = sched_ref.next_ckpt_id
			}
			ms_id := sched_ref.gdn_milestones.save_slot(&slot_for_save)
			if ms_id >= 0 {
				sched_ref.next_ckpt_id = ms_id + 1
			}
			return ms_id
		}
	}
	return error('cannot capture GDN milestone for slot ${gdn_slot}: no snapshot hook or host GDN state available')
}

pub fn admin_snapshot_create(mut pt_ref scheduler.PageTable, mut sched_ref scheduler.Scheduler, page_ids []int, num_toks int, gdn_slot int, gdn_milestone_id int) http.Response {
	if pt_ref == unsafe { nil } {
		return infra.err_resp(.service_unavailable, 'PageTable unavailable', 'pagetable_unavailable')
	}
	for pid in page_ids {
		if pid < 0 || pid >= pt_ref.pages.len {
			return infra.err_resp(.bad_request, 'Invalid page_id ${pid}', 'invalid_page_id')
		}
	}
	mut ms_id := gdn_milestone_id
	if gdn_slot >= 0 {
		if sched_ref == unsafe { nil } {
			return infra.err_resp(.conflict, 'Scheduler unavailable to capture GDN milestone for slot ${gdn_slot}', 'gdn_milestone_unavailable')
		}
		if ms_id >= 0 {
			if !sched_ref.gdn_milestones.contains(ms_id)
				&& ms_id !in sched_ref.gdn_milestones.id_to_slot {
				return infra.err_resp(.bad_request, 'GDN milestone ${ms_id} not found', 'missing_gdn_milestone')
			}
		} else {
			ms_id = capture_gdn_milestone_for_slot(mut sched_ref, gdn_slot, num_toks, -1) or {
				return infra.err_resp(.conflict, err.msg(), 'gdn_milestone_unavailable')
			}
		}
	}
	snap_id := pt_ref.create_snapshot_with_milestone(page_ids, num_toks, gdn_slot, ms_id)
	snap_page_count := if snap := pt_ref.snapshots[snap_id] { snap.page_ids.len } else { 0 }
	return infra.json_resp(.ok, '{"snapshot_id":${snap_id},"num_toks":${num_toks},"gdn_slot":${gdn_slot},"gdn_milestone_id":${ms_id},"page_count":${snap_page_count},"active_snapshots":${pt_ref.snapshots.len}}')
}

pub fn admin_snapshot_release(mut pt_ref scheduler.PageTable, sid int) http.Response {
	if pt_ref == unsafe { nil } || sid !in pt_ref.snapshots {
		return infra.err_resp(.not_found, 'Snapshot ${sid} not found', 'snapshot_not_found')
	}
	pt_ref.release_snapshot(sid)
	return infra.json_resp(.ok, '{"released":${sid},"active_snapshots":${pt_ref.snapshots.len}}')
}

pub fn admin_snapshot_list(pt_ref &scheduler.PageTable) http.Response {
	if pt_ref == unsafe { nil } {
		return infra.err_resp(.service_unavailable, 'PageTable unavailable', 'pagetable_unavailable')
	}
	mut items := []string{}
	mut keys := pt_ref.snapshots.keys()
	keys.sort()
	for sid in keys {
		snap := pt_ref.snapshots[sid] or { continue }
		mut pids_s := []string{cap: snap.page_ids.len}
		for pid in snap.page_ids {
			pids_s << pid.str()
		}
		items << '{"id":${snap.id},"num_toks":${snap.num_toks},"gdn_slot":${snap.gdn_slot},"gdn_milestone_id":${snap.gdn_milestone_id},"page_ids":[${pids_s.join(',')}]}'
	}
	return infra.json_resp(.ok, '{"active_snapshots":${pt_ref.snapshots.len},"snapshots":[${items.join(',')}]}')
}

pub fn admin_kv_export(pt_ref &scheduler.PageTable, snap_id int, job_id int) http.Response {
	if pt_ref == unsafe { nil } {
		return infra.err_resp(.service_unavailable, 'PageTable unavailable', 'pagetable_unavailable')
	}
	mut page_ids := []int{}
	mut seq_len := 0
	if snap_id > 0 {
		snap := pt_ref.snapshots[snap_id] or {
			return infra.err_resp(.not_found, 'Snapshot ${snap_id} not found', 'snapshot_not_found')
		}
		page_ids = snap.page_ids.clone()
		seq_len = snap.num_toks
	} else {
		pids := pt_ref.seq_pages[job_id] or {
			return infra.err_resp(.not_found, 'Job ${job_id} not found', 'job_not_found')
		}
		page_ids = pids.clone()
		seq_len = pt_ref.seq_lens[job_id] or { 0 }
	}
	mut hashes_json := []string{cap: page_ids.len}
	for pid in page_ids {
		if pid >= 0 && pid < pt_ref.pages.len {
			hashes_json << infra.jstr('${pt_ref.pages[pid].phash:016x}')
		} else {
			hashes_json << infra.jstr('0000000000000000')
		}
	}
	return infra.json_resp(.ok, '{"snapshot_id":${snap_id},"job_id":${job_id},"page_size":${pt_ref.page_size},"seq_len":${seq_len},"page_count":${hashes_json.len},"page_hashes":[${hashes_json.join(',')}]}')
}

pub fn admin_rollback_slot_save(mut pt_ref scheduler.PageTable, mut sched_ref scheduler.Scheduler, snapshot_id int, gdn_milestone_id int, delete_disk_hashes []u64, tape_before []contracts.RecurrentTapeFrame) {
	if snapshot_id > 0 && pt_ref != unsafe { nil } {
		if snap := pt_ref.snapshots[snapshot_id] {
			for pid in snap.page_ids {
				if pid >= 0 && pid < pt_ref.pages.len && pt_ref.pages[pid].ref_count > 0 {
					pt_ref.pages[pid].ref_count--
				}
			}
			pt_ref.snapshots.delete(snapshot_id)
			pt_ref.recurrent_tape.frames = tape_before.clone()
		}
	}
	if gdn_milestone_id >= 0 && sched_ref != unsafe { nil } {
		sched_ref.gdn_milestones.evict_slot(gdn_milestone_id)
	}
	if pt_ref != unsafe { nil } && pt_ref.disk_tier != unsafe { nil } {
		mut dt := pt_ref.disk_tier
		for ph in delete_disk_hashes {
			if !dt.delete_page(ph) {
				eprintln('[admin] warning: rollback delete_page missed phash=${ph:016x}')
			}
		}
	}
}

pub fn admin_sleep_spill(mut gg scheduler.GuestModeGuard, mut pt_ref scheduler.PageTable, mut mdl_ref scheduler.Qwen4ExpModel) (int, u64, bool) {
	if gg == unsafe { nil } || pt_ref == unsafe { nil } {
		return 0, u64(0), false
	}
	gg.active = true
	mut used_gpu_spill := false
	has_gpu_kv := mdl_ref != unsafe { nil } && mdl_ref.kv_bufs.k_nvfp4 != unsafe { nil }
	mut k_b := u64(0)
	if has_gpu_kv {
		_, kb, _, _, _, _, _ := mdl_ref.kv_page_byte_layout()
		k_b = kb
	}
	for pid, p in pt_ref.pages {
		if p.state == .free_page {
			continue
		}
		if has_gpu_kv && k_b > 0 && u64(pid + 1) * k_b <= mdl_ref.kv_bufs.layer_k_stride {
			if gg.can_spill(k_b) {
				dev_ptr := unsafe { voidptr(u64(mdl_ref.kv_bufs.k_nvfp4) + u64(pid) * k_b) }
				gg.spill_device_page(pid, dev_ptr, k_b, mdl_ref.streams.compute) or {
					eprintln('[engine-synthesis] warning: /sleep device spill failed on page ${pid}: ${err}')
					break
				}
				used_gpu_spill = true
			}
		} else {
			payload := if p.data.len > 0 { p.data } else { encode_page_meta_bytes(p.phash, p.seq_id, p.tok_count) }
			if gg.can_spill(u64(payload.len)) {
				gg.spill_page(pid, payload) or {
					eprintln('[engine-synthesis] warning: /sleep host spill failed on page ${pid}: ${err}')
					break
				}
			}
		}
	}
	return gg.spilled_page_count(), gg.spilled_bytes, used_gpu_spill
}

pub fn admin_wake_restore(mut gg scheduler.GuestModeGuard, mut pt_ref scheduler.PageTable, mut mdl_ref scheduler.Qwen4ExpModel) (int, bool) {
	if gg == unsafe { nil } || pt_ref == unsafe { nil } {
		return 0, false
	}
	mut restored_cnt := 0
	mut used_gpu_restore := false
	has_gpu_kv := mdl_ref != unsafe { nil } && mdl_ref.kv_bufs.k_nvfp4 != unsafe { nil }
	if has_gpu_kv {
		_, k_b, _, _, _, _, _ := mdl_ref.kv_page_byte_layout()
		mut pids := []int{cap: gg.slices.len}
		for s in gg.slices {
			pids << s.page_id
		}
		for pid in pids {
			if k_b > 0 && pid >= 0 && u64(pid + 1) * k_b <= mdl_ref.kv_bufs.layer_k_stride {
				dev_ptr := unsafe { voidptr(u64(mdl_ref.kv_bufs.k_nvfp4) + u64(pid) * k_b) }
				ok := gg.restore_device_page(pid, dev_ptr, mdl_ref.streams.compute) or {
					eprintln('[engine-synthesis] warning: /wake device restore failed on page ${pid}: ${err}')
					false
				}
				if ok {
					restored_cnt++
					used_gpu_restore = true
				}
			}
		}
	}
	rem := gg.restore_all()
	for pid, buf in rem {
		if pid >= 0 && pid < pt_ref.pages.len && pt_ref.pages[pid].data.len == 0 && buf.len > 0 {
			pt_ref.pages[pid].data = buf.clone()
		}
	}
	restored_cnt += rem.len
	return restored_cnt, used_gpu_restore
}

pub fn admin_cache_memory(pt_ref &scheduler.PageTable, sched_ref &scheduler.Scheduler) CacheMemoryStats {
	if pt_ref == unsafe { nil } {
		return CacheMemoryStats{}
	}
	mut used_pages := 0
	for p in pt_ref.pages {
		if p.state != .free_page {
			used_pages++
		}
	}
	mut pinned_pages := 0
	for k in pt_ref.sys_stash.keys() {
		if entry := pt_ref.get_pinned_sys(k) {
			pinned_pages += entry.page_ids.len
		}
	}
	disk_bytes := if pt_ref.disk_tier != unsafe { nil } { pt_ref.disk_tier.stats().used_bytes } else { u64(0) }
	stc := if sched_ref != unsafe { nil } { sched_ref.gdn_mgr.state_tier_cache.resident_count() } else { 0 }
	return CacheMemoryStats{
		used_pages:          used_pages
		total_pages:         pt_ref.pages.len
		ram_pages:           pt_ref.ram_pages.len
		disk_pages:          pt_ref.disk_prefix_pages_count()
		disk_bytes:          disk_bytes
		host_kv_stats:       pt_ref.host_kv_pool_stats()
		photon_eff:          pt_ref.photon_effective_tokens()
		photon_save:         pt_ref.photon_bandwidth_savings()
		photon_compress:     pt_ref.photon_hier.should_compress_prefill(pt_ref.photon_hier.total_tokens)
		pinned_sys_pages:    pinned_pages
		rc_entries:          pt_ref.response_cache.entries.len
		rc_hits:             pt_ref.response_cache.hits
		rc_misses:           pt_ref.response_cache.misses
		rc_bypass:           pt_ref.response_cache.bypass
		state_tier_resident: stc
	}
}

pub fn admin_attach_snapshot(mut pt_ref scheduler.PageTable, snap_id int) (int, string) {
	if pt_ref == unsafe { nil } {
		return 0, 'pagetable_unavailable'
	}
	pids := pt_ref.attach_snapshot(snap_id) or { return 0, err.msg() }
	return pids.len, ''
}

pub fn admin_slot_save(mut pt_ref scheduler.PageTable, mut sched_ref scheduler.Scheduler, sid int, _ int) (int, int, int, int, []string, int, []u64, [][]u8, []contracts.RecurrentTapeFrame, string) {
	if pt_ref == unsafe { nil } || sched_ref == unsafe { nil } {
		return 0, 0, -1, -1, []string{}, 0, []u64{}, [][]u8{}, []contracts.RecurrentTapeFrame{}, 'scheduler_or_pagetable_unavailable'
	}
	mut page_ids := []int{}
	mut nt := 0
	mut gs := -1
	mut job_idx := -1
	for idx, j in sched_ref.jobs {
		if j.id == sid {
			page_ids = j.page_ids.clone()
			nt = j.seq_len
			gs = j.gdn_slot
			job_idx = idx
			break
		}
	}
	if page_ids.len == 0 {
		if pids := pt_ref.seq_pages[sid] {
			page_ids = pids.clone()
			nt = pt_ref.seq_lens[sid] or { 0 }
		} else {
			for pid, p in pt_ref.pages {
				if p.state != .free_page && p.seq_id == sid {
					page_ids << pid
					nt += p.tok_count
				}
			}
		}
	}
	mut ms_id := -1
	if gs >= 0 {
		ms_id = capture_gdn_milestone_for_slot(mut sched_ref, gs, nt, job_idx) or {
			return 0, 0, -1, -1, []string{}, 0, []u64{}, [][]u8{}, []contracts.RecurrentTapeFrame{}, err.msg()
		}
	}
	tape_before := pt_ref.recurrent_tape.frames.clone()
	sn_id := pt_ref.create_snapshot_with_milestone(page_ids, nt, gs, ms_id)
	mut hashes := []string{cap: page_ids.len}
	mut pd_hashes := []u64{cap: page_ids.len}
	mut pd_payloads := [][]u8{cap: page_ids.len}
	for pid in page_ids {
		if pid >= 0 && pid < pt_ref.pages.len {
			p := pt_ref.pages[pid]
			hashes << '${p.phash:016x}'
			if p.phash != 0 {
				payload := if p.data.len > 0 { p.data.clone() } else { encode_page_meta_bytes(p.phash, p.seq_id, p.tok_count) }
				pd_hashes << p.phash
				pd_payloads << payload
			}
		}
	}
	return sn_id, nt, gs, ms_id, hashes, 0, pd_hashes, pd_payloads, tape_before, ''
}

pub fn admin_disk_persist_slot_pages(pt_ref &scheduler.PageTable, pending_hashes []u64, pending_payloads [][]u8) (int, []u64, string) {
	if pt_ref == unsafe { nil } || pt_ref.disk_tier == unsafe { nil } {
		return 0, []u64{}, ''
	}
	mut dt := pt_ref.disk_tier
	mut needed_new := u64(0)
	mut seen_new := map[u64]bool{}
	for pi, ph in pending_hashes {
		if ph in seen_new {
			continue
		}
		seen_new[ph] = true
		if !dt.has_page(ph) {
			needed_new += u64(pending_payloads[pi].len)
		}
	}
	dstats := dt.stats()
	if dstats.max_bytes > 0 && dstats.used_bytes + needed_new > dstats.max_bytes {
		return 0, []u64{}, 'disk cache capacity exceeded for slot save (need ${needed_new} new bytes)'
	}
	mut disk_persisted := 0
	mut newly_persisted := []u64{}
	for pi, ph in pending_hashes {
		existed := dt.has_page(ph)
		dt.put_page(ph, pending_payloads[pi]) or {
			return disk_persisted, newly_persisted, 'disk page persist failed: ${err}'
		}
		disk_persisted++
		if !existed && ph !in newly_persisted {
			newly_persisted << ph
		}
	}
	return disk_persisted, newly_persisted, ''
}

pub fn admin_radix_peek(mut pt_ref scheduler.PageTable, mut sched_ref scheduler.Scheduler, toks []u32, ps int, eff_ns u64, has_salt bool) (int, int, int, int, string) {
	if pt_ref == unsafe { nil } || sched_ref == unsafe { nil } {
		return 0, 0, 0, 0, 'miss'
	}
	res := if has_salt {
		mut salted_keys := []u64{cap: toks.len}
		for t in toks {
			salted_keys << (eff_ns ^ (u64(t) * 0x9e3779b97f4a7c15) ^ 0x8000000000000000)
		}
		sched_ref.radix_tree.match_prefix_with_keys_u64(salted_keys, ps)
	} else {
		sched_ref.radix_tree.match_prefix_full(toks, ps)
	}
	mut vp := 0
	mut rp := 0
	mut dp := 0
	for i, pid in res.page_ids {
		if pid >= 0 {
			vp++
		} else if i < res.offloaded_hashes.len && res.offloaded_hashes[i] != 0 {
			ph := res.offloaded_hashes[i]
			if ph in pt_ref.ram_pages {
				rp++
			} else if ph in pt_ref.disk_pages {
				dp++
			}
		}
	}
	tier := if vp > 0 && rp == 0 && dp == 0 {
		'vram'
	} else if rp > 0 && dp == 0 {
		'ram'
	} else if dp > 0 {
		'disk'
	} else if vp > 0 {
		'vram'
	} else {
		'miss'
	}
	return res.matched_tokens, vp, rp, dp, tier
}

pub fn admin_radix_release(mut pt_ref scheduler.PageTable, mut sched_ref scheduler.Scheduler, snap_id int, seq_id int, sys_key string, evict_pages int) (int, bool) {
	if pt_ref == unsafe { nil } || sched_ref == unsafe { nil } {
		return 0, false
	}
	mut freed := 0
	mut rel_sys := false
	if snap_id > 0 && snap_id in pt_ref.snapshots {
		freed += pt_ref.snapshots[snap_id].page_ids.len
		pt_ref.release_snapshot(snap_id)
	}
	if seq_id >= 0 && seq_id in pt_ref.seq_pages {
		freed += pt_ref.seq_pages[seq_id].len
		pt_ref.free_sequence(seq_id)
	}
	if sys_key.len > 0 && pt_ref.release_pinned_sys(sys_key) {
		rel_sys = true
	}
	if evict_pages > 0 {
		ub_nodes := sched_ref.radix_tree.user_branch_nodes_for_pages(pt_ref.user_branch_pages)
		ev, ev_ckpts := sched_ref.radix_tree.evict_value_per_byte_with_checkpoints(evict_pages,
			scheduler.PrefixEvictPolicy{}, ub_nodes)
		for cid in ev_ckpts {
			sched_ref.gdn_milestones.evict_slot(cid)
		}
		for pid in ev {
			pt_ref.free_page(pid)
		}
		freed += ev.len
	}
	return freed, rel_sys
}

pub fn admin_radix_clear(mut pt_ref scheduler.PageTable, mut sched_ref scheduler.Scheduler, include_pinned bool) (int, int, int) {
	if pt_ref == unsafe { nil } || sched_ref == unsafe { nil } {
		return 0, 0, 0
	}
	ram_cnt := pt_ref.clear_ram_and_host_kv()
	pt_ref.response_cache.entries = map[u64]contracts.ResponseCacheEntry{}
	pt_ref.response_cache.order = []u64{}
	pt_ref.response_cache.total_bytes = 0
	pt_ref.response_cache.tick = 0
	pt_ref.response_cache.hits = 0
	pt_ref.response_cache.misses = 0
	pt_ref.response_cache.bypass = 0
	for pi := 0; pi < pt_ref.pages.len; pi++ {
		pt_ref.pages[pi].offloaded_to_ram = false
	}
	if include_pinned {
		for k in pt_ref.sys_stash.keys() {
			_ = pt_ref.release_pinned_sys(k)
		}
	}
	ev, ev_ckpts := sched_ref.radix_tree.evict_lru_with_checkpoints(sched_ref.radix_tree.cached_pages())
	for cid in ev_ckpts {
		sched_ref.gdn_milestones.evict_slot(cid)
	}
	for pid in ev {
		if !pt_ref.is_page_pinned_sys(pid) {
			pt_ref.free_page(pid)
		}
	}
	mut cleared_offloaded := 0
	for i := 1; i < sched_ref.radix_tree.nodes.len; i++ {
		if !sched_ref.radix_tree.nodes[i].alive || sched_ref.radix_tree.nodes[i].page_id >= 0
			|| sched_ref.radix_tree.nodes[i].ref_count > 0
			|| sched_ref.radix_tree.nodes[i].disk_persisted
			|| sched_ref.radix_tree.nodes[i].compacted_page_ids.len > 0 {
			continue
		}
		if sched_ref.radix_tree.nodes[i].offloaded_phash != 0
			|| sched_ref.radix_tree.nodes[i].offloaded_to_ram
			|| sched_ref.radix_tree.nodes[i].compacted_offloaded_phashes.len > 0 {
			if sched_ref.radix_tree.nodes[i].gdn_checkpoint_id >= 0 {
				sched_ref.gdn_milestones.evict_slot(sched_ref.radix_tree.nodes[i].gdn_checkpoint_id)
				sched_ref.radix_tree.nodes[i].gdn_checkpoint_id = -1
			}
			sched_ref.radix_tree.nodes[i].offloaded_phash = 0
			sched_ref.radix_tree.nodes[i].offloaded_to_ram = false
			sched_ref.radix_tree.nodes[i].compacted_offloaded_phashes = []u64{}
			cleared_offloaded++
		}
	}
	mut dropped := true
	for dropped {
		dropped = false
		for i := sched_ref.radix_tree.nodes.len - 1; i >= 1; i-- {
			if sched_ref.radix_tree.nodes[i].alive
				&& sched_ref.radix_tree.nodes[i].page_id < 0
				&& sched_ref.radix_tree.nodes[i].children.len == 0
				&& sched_ref.radix_tree.nodes[i].ref_count == 0
				&& !sched_ref.radix_tree.nodes[i].disk_persisted
				&& sched_ref.radix_tree.nodes[i].gdn_checkpoint_id < 0
				&& sched_ref.radix_tree.nodes[i].compacted_page_ids.len == 0 {
				sched_ref.radix_tree.drop_offloaded_node(i)
				dropped = true
			}
		}
	}
	return ram_cnt, ev.len + cleared_offloaded, pt_ref.pinned_sys_count()
}

pub fn admin_hibernate_spill(mut gg scheduler.GuestModeGuard, mut pt_ref scheduler.PageTable) (int, u64, int, string) {
	if pt_ref == unsafe { nil } {
		return 0, u64(0), 0, 'pagetable_unavailable'
	}
	flushed := pt_ref.flush_ram_to_disk()
	mut sp := 0
	mut sb := u64(0)
	mut first_err := ''
	if gg != unsafe { nil } {
		for pid, p in pt_ref.pages {
			if p.state == .free_page || p.ref_count > 1 || pt_ref.is_page_pinned_sys(pid) {
				continue
			}
			payload := if p.data.len > 0 { p.data } else { encode_page_meta_bytes(p.phash, p.seq_id, p.tok_count) }
			if gg.can_spill(u64(payload.len)) {
				gg.spill_page(pid, payload) or {
					first_err = 'page=${pid}: ${err.msg()}'
					break
				}
				sp++
				sb += u64(payload.len)
			}
		}
	}
	return sp, sb, flushed, first_err
}
