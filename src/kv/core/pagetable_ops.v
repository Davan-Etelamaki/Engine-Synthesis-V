module core

import kv.alloc
import kv.codecs
import kv.gdn

// reset re-initializes the page table in-place to num_pages free pages,
// clearing active sequence/snapshot mappings while preserving config and
// tier attachments. Callers must hold the server lock with 0 active jobs.
pub fn (mut pt PageTable) reset(num_pages int) {
	if pt.on_free_page != unsafe { nil } {
		for p in pt.pages {
			if p.state != .free_page {
				pt.on_free_page(p.page_id)
			}
		}
	}
	n := if num_pages > 0 { num_pages } else { 1 }
	mut pages := []PageMeta{len: n}
	mut free_list := []int{cap: n}
	for i := 0; i < n; i++ {
		pages[i] = PageMeta{
			page_id: i
		}
		free_list << (n - 1 - i)
	}
	pt.pages = pages
	pt.free_list = free_list
	pt.snapshots = map[int]Snapshot{}
	pt.next_snap_id = 1
	pt.seq_pages = map[int][]int{}
	pt.seq_lens = map[int]int{}
	pt.seq_hashes = map[int]u64{}
	pt.page_bounds = map[int]QuestPageBounds{}
	pt.page_token_keys = map[int][]u32{}
	pt.prefix_store_failures = 0
	pt.retrieval_query = []f32{}
	for mut old_pool in pt.vmm_tx_pools {
		old_pool.close()
	}
	pt.vmm_tx_pools = []alloc.VmmAtomicTxPool{}
	pt.vmm_tx_page_bytes = 0
	pt.vmm_tx_layers = 0
	pt.vmm_tx_geometry_key = 0
	pt.photon_hier.reset()
	pt.disk_synced_queue = []int{}
	pt.disk_synced_head = 0
	_ = pt.clear_ram_and_host_kv()
	pt.disk_pages = map[u64]ArchivedPage{}
	pt.sys_stash = map[string]PinnedSysEntry{}
	pt.pinned_sys_pages = map[int]int{}
	pt.user_branch_pages = map[int]bool{}
	pt.provenance = new_page_provenance_table()
	pt.prefix_ring = new_double_buffered_prefix_ring(pt.prefix_ring.slot_cap_bytes)
	pt.branch_wb = new_branch_write_behind_queue()
	pt.typed_history = gdn.new_typed_kv_history()
	pt.recurrent_tape = gdn.new_unified_recurrent_tape(pt.recurrent_tape.max_frames)
	pt.response_cache = new_response_cache(pt.response_cache.capacity)
	pt.host_chats_pool = alloc.new_host_chats_pool_bytes(pt.host_chats_pool.max_bytes)
	pt.vmm_pool.close()
	eff_ps := if pt.page_size > 0 { pt.page_size } else { 256 }
	bpt := pt.bytes_per_token(pt.vmm_num_kv_layers, pt.vmm_num_kv_heads, pt.vmm_head_dim)
	bpt_ceil := if bpt <= 0.0 {
		u64(0)
	} else if bpt > f64(i64(bpt)) {
		u64(i64(bpt) + 1)
	} else {
		u64(i64(bpt))
	}
	vmm_bytes := u64(n) * u64(eff_ps) * bpt_ceil
	pt.vmm_pool = alloc.new_elastic_vmm_pool(vmm_bytes)
}

pub fn (mut pt PageTable) set_sealkv_tail_pages(n int) {
	if n >= 1 {
		pt.sealkv_tail_pages = n
	}
}

pub fn (mut pt PageTable) set_cow_snapshots(enabled bool) {
	pt.cow_snapshots = enabled
}

@[inline]
fn chain_token_hash(prev_h u64, tok u32) u64 {
	return codecs.splitmix64(prev_h ^ (u64(tok) + 0x517cc1b727220a95))
}

pub fn (mut pt PageTable) alloc_page(is_sink bool) !int {
	if pt.vram_free_count() == 0 {
		return error('no free KV pages')
	}
	pid := pt.free_list.pop()
	_ = pt.provenance.issue_stamp(pid)
	pt.access_tick++
	pt.pages[pid].ref_count = 1
	pt.pages[pid].tier = .vram
	pt.pages[pid].disk_synced = false
	pt.pages[pid].offloaded_to_ram = false
	pt.pages[pid].phash = 0
	pt.pages[pid].seq_id = -1
	pt.pages[pid].tok_count = 0
	pt.pages[pid].last_access = pt.access_tick
	pt.pages[pid].access_count = 0
	pt.pages[pid].fence_epoch = 0
	pt.pages[pid].gdsf_base_l = pt.gdsf_clock
	pt.pages[pid].data = []u8{}
	pt.pages[pid].state = if pt.sealkv_enabled && is_sink {
		.fp16_sink
	} else if pt.sealkv_enabled {
		.fp16_tail
	} else {
		.nvfp4_sealed
	}
	if pt.vmm_pool.max_slabs > 0 {
		used_pages := pt.vram_used_count()
		want_slabs := (used_pages + 63) / 64
		if want_slabs > pt.vmm_pool.active_slabs {
			_ = pt.vmm_pool.reserve_slabs(want_slabs - pt.vmm_pool.active_slabs) or { pt.vmm_pool.active_slabs }
		}
	}
	return pid
}

pub fn (mut pt PageTable) pin_pages(pids []int) {
	for pid in pids {
		if pid >= 0 && pid < pt.pages.len && pt.pages[pid].state != .free_page {
			pt.pages[pid].ref_count++
		}
	}
}

fn (pt &PageTable) is_page_owned_by_active_seq(pid int) bool {
	if pid < 0 || pid >= pt.pages.len {
		return false
	}
	return pt.pages[pid].owner_count > 0
}

pub fn (mut pt PageTable) unpin_pages(pids []int) {
	for pid in pids {
		if pid < 0 || pid >= pt.pages.len {
			continue
		}
		if pt.pages[pid].ref_count > 0 {
			pt.pages[pid].ref_count--
		}
		if pt.pages[pid].ref_count == 0 && pt.pages[pid].state != .free_page
			&& !pt.is_page_owned_by_active_seq(pid) {
			pt.reset_page_to_free(pid)
		}
	}
}

pub fn (mut pt PageTable) attach_prefix_pages(seq_id int, pids []int, seq_len int) ! {
	if seq_id < 0 {
		return error('attach_prefix_pages seq_id must be >= 0, got ${seq_id}')
	}
	if seq_len < 0 {
		return error('attach_prefix_pages seq_len must be >= 0, got ${seq_len}')
	}
	mut seen_pids := map[int]bool{}
	for pid in pids {
		if pid < 0 || pid >= pt.pages.len || pt.pages[pid].state == .free_page {
			return error('cannot attach invalid or free prefix page ${pid}')
		}
		if pid in seen_pids {
			return error('attach_prefix_pages: duplicate page id ${pid}')
		}
		seen_pids[pid] = true
	}
	if !pt.provenance.shares.is_conserved() {
		tq := pt.provenance.shares.tenant_quanta(u64(seq_id))
		tb := pt.provenance.shares.tenant_bytes(u64(seq_id), pt.vmm_tx_page_bytes)
		return error('fractional share drift before attach_prefix_pages: seq=${seq_id} tenant_q=${tq} tenant_b=${tb}')
	}
	// Save old_pids and commit new seq_pages BEFORE releasing displaced pages so
	// reset_page_to_free never sees a stale live reference in pt.seq_pages[seq_id].
	old_pids := (pt.seq_pages[seq_id] or { []int{} }).clone()
	// Increment ref_count/owner_count on new pages BEFORE releasing old_pids so
	// any page shared between old_pids and pids stays alive without resetting.
	for pid in pids {
		pt.pages[pid].ref_count++
		pt.pages[pid].owner_count++
		pt.share_page_checked(pid, u64(seq_id))
	}
	pt.seq_pages[seq_id] = pids.clone()
	pt.seq_lens[seq_id] = seq_len
	pt.seq_hashes[seq_id] = if pids.len > 0 { pt.pages[pids[pids.len - 1]].phash } else { u64(0) }
	for pi, opid in old_pids {
		if opid >= 0 && opid < pt.pages.len && pt.pages[opid].owner_count > 0 {
			pt.pages[opid].owner_count--
		}
		if opid !in seen_pids {
			pt.unshare_page_checked(opid, u64(seq_id))
		}
		pt.delete_host_kv_owner(alloc.host_kv_page_key(u64(seq_id), pi))
		pt.free_page(opid)
	}
	for pi, pid in pids {
		pt.set_host_kv_owner(alloc.host_kv_page_key(u64(seq_id), pi), HostKvOwnerLoc{
			seq_id:   seq_id
			page_idx: pi
			pid:      pid
		})
	}
	pt.typed_history.put(gdn.KvDomainEntry{
		domain:    .block
		key:       u64(seq_id)
		start_pos: 0
		end_pos:   seq_len
		page_ids:  pids.clone()
		pinned:    true
	})
}

pub fn (mut pt PageTable) free_page(pid int) {
	if pid < 0 || pid >= pt.pages.len {
		return
	}
	if pt.pages[pid].ref_count > 0 {
		pt.pages[pid].ref_count--
	}
	if pt.pages[pid].ref_count == 0 && pt.pages[pid].state != .free_page
		&& !pt.is_page_owned_by_active_seq(pid) {
		pt.reset_page_to_free(pid)
	}
}

fn (mut pt PageTable) remove_host_kv_pid_owner(pid int, key u64) {
	mut keys := pt.host_kv_pid_owners[pid] or { return }
	for i := keys.len - 1; i >= 0; i-- {
		if keys[i] == key {
			keys.delete(i)
		}
	}
	if keys.len == 0 {
		pt.host_kv_pid_owners.delete(pid)
	} else {
		pt.host_kv_pid_owners[pid] = keys
	}
}

fn (mut pt PageTable) set_host_kv_owner(key u64, loc HostKvOwnerLoc) {
	if prev := pt.host_kv_owners[key] {
		if prev.pid != loc.pid {
			pt.remove_host_kv_pid_owner(prev.pid, key)
		}
	}
	pt.host_kv_owners[key] = loc
	mut keys := pt.host_kv_pid_owners[loc.pid] or { []u64{} }
	if key !in keys {
		keys << key
		pt.host_kv_pid_owners[loc.pid] = keys
	}
}

fn (mut pt PageTable) delete_host_kv_owner(key u64) {
	prev := pt.host_kv_owners[key] or { return }
	pt.host_kv_owners.delete(key)
	pt.remove_host_kv_pid_owner(prev.pid, key)
}

fn (mut pt PageTable) reset_page_to_free(pid int) {
	if pid < 0 || pid >= pt.pages.len || pt.pages[pid].state == .free_page {
		return
	}
	pt.pages[pid].state = .free_page
	pt.pages[pid].tier = .vram
	pt.pages[pid].ref_count = 0
	pt.pages[pid].owner_count = 0
	pt.pages[pid].phash = 0
	pt.pages[pid].disk_synced = false
	pt.pages[pid].offloaded_to_ram = false
	pt.pages[pid].fp16_slot = -1
	pt.pages[pid].seq_id = -1
	pt.pages[pid].tok_count = 0
	pt.pages[pid].access_count = 0
	pt.pages[pid].fence_epoch = 0
	pt.pages[pid].gdsf_base_l = 0.0
	pt.pages[pid].data = []u8{}
	pt.page_bounds.delete(pid)
	pt.page_token_keys.delete(pid)
	pt.provenance.invalidate_page(pid)
	mut live_seq_ref := false
	for _, sp in pt.seq_pages {
		if pid in sp {
			live_seq_ref = true
			break
		}
	}
	assert !live_seq_ref, 'reset_page_to_free called while seq_pages still references page ${pid}'
	if !live_seq_ref {
		pt.provenance.shares.drop_page(pid)
	}
	if owner_keys := pt.host_kv_pid_owners[pid] {
		pt.host_kv_pid_owners.delete(pid)
		for k in owner_keys {
			if loc := pt.host_kv_owners[k] {
				if loc.pid == pid {
					pt.host_kv_owners.delete(k)
				}
			}
		}
	}
	if pt.on_free_page != unsafe { nil } {
		pt.on_free_page(pid)
	}
	pt.free_list << pid
	if pt.vmm_pool.active_slabs > 0 {
		used_pages := pt.vram_used_count()
		want_slabs := (used_pages + 63) / 64
		if pt.vmm_pool.active_slabs > want_slabs {
			_ = pt.vmm_pool.release_slabs(pt.vmm_pool.active_slabs - want_slabs)
			_ = pt.vmm_pool.reclaim_to_budget(want_slabs + 2)
		}
	}
}

pub fn (mut pt PageTable) seal_page(pid int) bool {
	if pid < 0 || pid >= pt.pages.len {
		return false
	}
	if !pt.sealkv_enabled {
		return false
	}
	if pt.pages[pid].state == .fp16_tail {
		pt.pages[pid].state = .nvfp4_sealed
		return true
	}
	return false
}

pub fn (mut pt PageTable) unseal_page(pid int) bool {
	if pid < 0 || pid >= pt.pages.len {
		return false
	}
	if pt.pages[pid].state == .nvfp4_sealed {
		pt.pages[pid].state = .fp16_tail
		return true
	}
	return false
}

pub fn (mut pt PageTable) create_snapshot(page_ids []int, num_toks int, gdn_slot int) int {
	return pt.create_snapshot_with_milestone(page_ids, num_toks, gdn_slot, -1)
}

pub fn (mut pt PageTable) create_snapshot_with_milestone(page_ids []int, num_toks int, gdn_slot int, gdn_milestone_id int) int {
	mut valid_pids := []int{cap: page_ids.len}
	mut snap_h := u64(0)
	for pid in page_ids {
		if pid < 0 || pid >= pt.pages.len || pt.pages[pid].state == .free_page {
			continue
		}
		pt.pages[pid].ref_count++
		snap_h = pt.pages[pid].phash
		valid_pids << pid
	}
	id := pt.next_snap_id
	pt.next_snap_id++
	pt.snapshots[id] = Snapshot{
		id:               id
		page_ids:         valid_pids
		num_toks:         num_toks
		gdn_slot:         gdn_slot
		gdn_milestone_id: gdn_milestone_id
		phash:            snap_h
	}
	pt.recurrent_tape.record(.ssm_tape, num_toks, []f32{})
	return id
}

pub fn (mut pt PageTable) attach_snapshot(snap_id int) ![]int {
	snap := pt.snapshots[snap_id] or { return error('unknown snapshot ${snap_id}') }
	// Transactional pre-validation: verify every snapshot page is allocated before bumping ref_counts.
	for pid in snap.page_ids {
		if pid < 0 || pid >= pt.pages.len || pt.pages[pid].state == .free_page {
			return error('snapshot ${snap_id} references invalid or free page ${pid}')
		}
	}
	for pid in snap.page_ids {
		pt.pages[pid].ref_count++
	}
	return snap.page_ids.clone()
}

pub fn (mut pt PageTable) fork_sequence(snap_id int, new_seq_id int) ![]int {
	if new_seq_id < 0 {
		return error('fork_sequence new_seq_id must be >= 0, got ${new_seq_id}')
	}
	if !pt.provenance.shares.is_conserved() {
		tq := pt.provenance.shares.tenant_quanta(u64(new_seq_id))
		tb := pt.provenance.shares.tenant_bytes(u64(new_seq_id), pt.vmm_tx_page_bytes)
		return error('fractional share drift before fork_sequence: seq=${new_seq_id} tenant_q=${tq} tenant_b=${tb}')
	}
	snap := pt.snapshots[snap_id] or { return error('unknown snapshot ${snap_id}') }
	// Transactional pre-validation: verify all referenced pages before mutating any state.
	for pid in snap.page_ids {
		if pid < 0 || pid >= pt.pages.len || pt.pages[pid].state == .free_page {
			return error('snapshot ${snap_id} references invalid or free page ${pid}')
		}
	}
	if !pt.cow_snapshots && pt.free_list.len < snap.page_ids.len {
		return error('no free KV pages for non-CoW fork of snapshot ${snap_id} (need ${snap.page_ids.len}, have ${pt.free_list.len})')
	}
	mut out := []int{cap: snap.page_ids.len}
	if pt.cow_snapshots {
		for pid in snap.page_ids {
			pt.pages[pid].ref_count++
			out << pid
		}
	} else {
		for i, src_pid in snap.page_ids {
			new_pid := pt.alloc_page(i == 0) or {
				for allocated in out {
					pt.free_page(allocated)
				}
				return err
			}
			pt.pages[new_pid].state = pt.pages[src_pid].state
			pt.pages[new_pid].phash = pt.pages[src_pid].phash
			pt.pages[new_pid].tok_count = pt.pages[src_pid].tok_count
			pt.pages[new_pid].data = pt.pages[src_pid].data.clone()
			pt.pages[new_pid].seq_id = new_seq_id
			out << new_pid
		}
	}
	if old_pids := pt.seq_pages[new_seq_id] {
		for pi, opid in old_pids {
			if opid >= 0 && opid < pt.pages.len && pt.pages[opid].owner_count > 0 {
				pt.pages[opid].owner_count--
			}
			pt.delete_host_kv_owner(alloc.host_kv_page_key(u64(new_seq_id), pi))
		}
	}
	for pi, pid in out {
		pt.pages[pid].owner_count++
		pt.share_page_checked(pid, u64(new_seq_id))
		pt.set_host_kv_owner(alloc.host_kv_page_key(u64(new_seq_id), pi), HostKvOwnerLoc{
			seq_id:   new_seq_id
			page_idx: pi
			pid:      pid
		})
	}
	if old_pids := pt.seq_pages[new_seq_id] {
		for opid in old_pids {
			if opid !in out {
				pt.unshare_page_checked(opid, u64(new_seq_id))
			}
		}
	}
	pt.seq_pages[new_seq_id] = out.clone()
	pt.seq_lens[new_seq_id] = snap.num_toks
	pt.seq_hashes[new_seq_id] = snap.phash
	return out
}

pub fn (mut pt PageTable) mark_disk_synced(pid int) {
	if pid >= 0 && pid < pt.pages.len {
		if !pt.pages[pid].disk_synced {
			pt.disk_synced_queue << pid
		}
		pt.pages[pid].disk_synced = true
	}
}

pub fn (mut pt PageTable) reclaim_disk_synced() ?int {
	if !pt.xpool_reclaim {
		return none
	}
	for pt.disk_synced_head < pt.disk_synced_queue.len {
		pid := pt.disk_synced_queue[pt.disk_synced_head]
		pt.disk_synced_head++
		if pid < 0 || pid >= pt.pages.len {
			continue
		}
		if pt.pages[pid].disk_synced && pt.pages[pid].ref_count == 0
			&& pt.pages[pid].state != .free_page && !pt.is_page_owned_by_active_seq(pid) {
			pt.reset_page_to_free(pid)
			if pt.disk_synced_head >= pt.disk_synced_queue.len {
				pt.disk_synced_queue = []int{}
				pt.disk_synced_head = 0
			} else if pt.disk_synced_head > 1024 && pt.disk_synced_head * 2 >= pt.disk_synced_queue.len {
				pt.disk_synced_queue = pt.disk_synced_queue[pt.disk_synced_head..].clone()
				pt.disk_synced_head = 0
			}
			return pid
		}
	}
	pt.disk_synced_queue = []int{}
	pt.disk_synced_head = 0
	return none
}

pub fn (mut pt PageTable) extend_cow_tail(seq_pages []int, is_sink bool) ![]int {
	mut out := seq_pages.clone()
	if out.len > 0 {
		last := out[out.len - 1]
		if pt.pages[last].ref_count > 1 && pt.pages[last].tok_count < pt.page_size {
			// Copy-on-write split for shared partial tail page
			new_pid := pt.alloc_page(is_sink)!
			pt.pages[last].ref_count--
			pt.pages[new_pid].phash = pt.pages[last].phash
			pt.pages[new_pid].tok_count = pt.pages[last].tok_count
			pt.pages[new_pid].data = pt.pages[last].data.clone()
			out[out.len - 1] = new_pid
			return out
		}
	}
	out << pt.alloc_page(is_sink)!
	return out
}

pub fn (mut pt PageTable) release_snapshot(snap_id int) {
	snap := pt.snapshots[snap_id] or { return }
	for pid in snap.page_ids {
		if pid >= 0 && pid < pt.pages.len && pt.pages[pid].ref_count > 0 {
			pt.pages[pid].ref_count--
			if pt.pages[pid].ref_count == 0 && !pt.is_page_owned_by_active_seq(pid) {
				pt.reset_page_to_free(pid)
			}
		}
	}
	pt.snapshots.delete(snap_id)
}

pub fn (mut pt PageTable) free_sequence(seq_id int) {
	if seq_id >= 0 {
		_ = pt.typed_history.remove(u64(seq_id))
	}
	pids := pt.seq_pages[seq_id] or { return }
	pt.seq_pages.delete(seq_id)
	for pi, pid in pids {
		if pid >= 0 && pid < pt.pages.len && pt.pages[pid].owner_count > 0 {
			pt.pages[pid].owner_count--
		}
		// Keep snapshot-pinned page accounted under fractional_snapshot_owner_key so
		// reusing seq_id before release_snapshot never mixes live and snapshot shares.
		if pid >= 0 && pid < pt.pages.len {
			if pt.pages[pid].owner_count > 0 || pt.pages[pid].ref_count <= 1 {
				pt.unshare_page_checked(pid, u64(seq_id))
			} else {
				pt.share_page_checked(pid, fractional_snapshot_owner_key)
				pt.unshare_page_checked(pid, u64(seq_id))
			}
		}
		pt.delete_host_kv_owner(alloc.host_kv_page_key(u64(seq_id), pi))
		pt.free_page(pid)
	}
	pt.seq_lens.delete(seq_id)
	pt.seq_hashes.delete(seq_id)
}

pub fn (mut pt PageTable) append_tokens_kv(seq_id int, tokens []u32) ![]int {
	if pt.page_size <= 0 {
		return error('invalid page_size ${pt.page_size}')
	}
	if !pt.provenance.shares.is_conserved() {
		tq := pt.provenance.shares.tenant_quanta(u64(seq_id))
		tb := pt.provenance.shares.tenant_bytes(u64(seq_id), pt.vmm_tx_page_bytes)
		return error('fractional share drift before append_tokens_kv: seq=${seq_id} tenant_q=${tq} tenant_b=${tb}')
	}
	if tokens.len == 0 {
		return pt.seq_pages[seq_id] or { []int{} }
	}
	orig_pids := (pt.seq_pages[seq_id] or { []int{} }).clone()
	orig_tail_pid := if orig_pids.len > 0 { orig_pids[orig_pids.len - 1] } else { -1 }
	orig_tail_tok_count := if orig_tail_pid >= 0 { pt.pages[orig_tail_pid].tok_count } else { 0 }
	orig_tail_data_len := if orig_tail_pid >= 0 { pt.pages[orig_tail_pid].data.len } else { 0 }
	orig_tail_phash := if orig_tail_pid >= 0 { pt.pages[orig_tail_pid].phash } else { u64(0) }
	orig_tail_ref := if orig_tail_pid >= 0 { pt.pages[orig_tail_pid].ref_count } else { 0 }
	orig_tail_last_access := if orig_tail_pid >= 0 {
		pt.pages[orig_tail_pid].last_access
	} else {
		u64(0)
	}
	orig_access_tick := pt.access_tick
	mut pids := orig_pids.clone()
	mut seq_len := pt.seq_lens[seq_id] or { 0 }
	mut h := pt.seq_hashes[seq_id] or { u64(0) }

	// Transactional pre-check: compute exact page allocations required before mutating state.
	mut cur_tail_free := 0
	mut need_cow := 0
	if pids.len > 0 {
		last := pids[pids.len - 1]
		rem := pt.page_size - pt.pages[last].tok_count
		if rem > 0 {
			cur_tail_free = rem
			if pt.pages[last].ref_count > 1 {
				need_cow = 1
			}
		}
	}
	extra_toks := if tokens.len > cur_tail_free { tokens.len - cur_tail_free } else { 0 }
	new_pages := if extra_toks > 0 { (extra_toks + pt.page_size - 1) / pt.page_size } else { 0 }
	total_allocs := need_cow + new_pages
	if total_allocs > pt.free_list.len {
		return error('no free KV pages (need ${total_allocs}, have ${pt.free_list.len})')
	}

	for tok in tokens {
		h = chain_token_hash(h, tok)
		need_new_page := pids.len == 0 || pt.pages[pids[pids.len - 1]].tok_count >= pt.page_size
		if need_new_page {
			is_sink := pids.len == 0
			pids = pt.extend_cow_tail(pids, is_sink)!
			tail_pid := pids[pids.len - 1]
			pt.pages[tail_pid].seq_id = seq_id
		} else {
			last := pids[pids.len - 1]
			if pt.pages[last].ref_count > 1 {
				// CoW split before mutating shared tail page
				new_pid := pt.alloc_page(pids.len == 1)!
				pt.pages[last].ref_count--
				pt.pages[new_pid].phash = pt.pages[last].phash
				pt.pages[new_pid].tok_count = pt.pages[last].tok_count
				pt.pages[new_pid].data = pt.pages[last].data.clone()
				pt.pages[new_pid].seq_id = seq_id
				pids[pids.len - 1] = new_pid
			}
		}
		tail_pid := pids[pids.len - 1]
		pt.access_tick++
		pt.pages[tail_pid].tok_count++
		pt.pages[tail_pid].phash = h
		pt.pages[tail_pid].last_access = pt.access_tick
		// Record deterministic 4-byte token footprint in CPU payload for XPool/DiskTier roundtrips
		pt.pages[tail_pid].data << u8(tok & 0xff)
		pt.pages[tail_pid].data << u8((tok >> 8) & 0xff)
		pt.pages[tail_pid].data << u8((tok >> 16) & 0xff)
		pt.pages[tail_pid].data << u8((tok >> 24) & 0xff)
		seq_len++
	}
	// Run fallible host_kv_pool offload BEFORE committing owner_count, shares,
	// host_kv_owners, seq_pages, seq_lens, seq_hashes, or photon_hier.
	mut offloaded_keys := []HostKvOwnerLoc{}
	if pt.host_kv_pool.resident_budget_pages > 0 {
		for pi, pid in pids {
			_, evicted := pt.host_kv_pool.touch_hot_slot(u64(seq_id), pi)
			if ev_key := evicted {
				mut offloaded := false
				mut off_loc := HostKvOwnerLoc{}
				mut has_loc := false
				if loc := pt.host_kv_owners[ev_key] {
					off_loc = loc
					has_loc = true
				} else {
					for j, jpid in pids {
						if alloc.host_kv_page_key(u64(seq_id), j) == ev_key {
							off_loc = HostKvOwnerLoc{
								seq_id:   seq_id
								page_idx: j
								pid:      jpid
							}
							has_loc = true
							break
						}
					}
				}
				if has_loc && off_loc.pid >= 0 && off_loc.pid < pt.pages.len
					&& pt.pages[off_loc.pid].data.len > 0 {
					had_prev := pt.host_kv_pool.has_page(u64(off_loc.seq_id), off_loc.page_idx)
					pt.host_kv_pool.put_page(u64(off_loc.seq_id), off_loc.page_idx,
						pt.pages[off_loc.pid].data) or {
						pt.rollback_append_tokens(orig_pids, pids, orig_tail_pid,
							orig_tail_tok_count, orig_tail_data_len, orig_tail_phash,
							orig_tail_ref, orig_tail_last_access, orig_access_tick,
							offloaded_keys)
						return error('host KV offload failed for evicted seq=${off_loc.seq_id} page=${off_loc.page_idx}: ${err.msg()}')
					}
					if !had_prev {
						offloaded_keys << off_loc
					}
					offloaded = true
				}
				if !offloaded && pid >= 0 && pid < pt.pages.len && pt.pages[pid].data.len > 0 {
					had_prev := pt.host_kv_pool.has_page(u64(seq_id), pi)
					pt.host_kv_pool.put_page(u64(seq_id), pi, pt.pages[pid].data) or {
						pt.rollback_append_tokens(orig_pids, pids, orig_tail_pid,
							orig_tail_tok_count, orig_tail_data_len, orig_tail_phash,
							orig_tail_ref, orig_tail_last_access, orig_access_tick,
							offloaded_keys)
						return error('host KV offload failed for seq=${seq_id} page=${pi}: ${err.msg()}')
					}
					if !had_prev {
						offloaded_keys << HostKvOwnerLoc{
							seq_id:   seq_id
							page_idx: pi
							pid:      pid
						}
					}
				}
			}
		}
	}
	pt.apply_sealkv_window(pids)
	for ok in offloaded_keys {
		if ok.pid >= 0 && ok.pid < pt.pages.len {
			pt.pages[ok.pid].offloaded_to_ram = true
		}
	}
	for pi, opid in orig_pids {
		if pi >= pids.len || pids[pi] != opid {
			if opid >= 0 && opid < pt.pages.len && pt.pages[opid].owner_count > 0 {
				pt.pages[opid].owner_count--
			}
		}
	}
	for pi, pid in pids {
		if pi >= orig_pids.len || orig_pids[pi] != pid {
			pt.pages[pid].owner_count++
			pt.share_page_checked(pid, u64(seq_id))
		}
		pt.set_host_kv_owner(alloc.host_kv_page_key(u64(seq_id), pi), HostKvOwnerLoc{
			seq_id:   seq_id
			page_idx: pi
			pid:      pid
		})
	}
	for pi, opid in orig_pids {
		if (pi >= pids.len || pids[pi] != opid) && opid !in pids {
			pt.unshare_page_checked(opid, u64(seq_id))
		}
	}
	pt.seq_pages[seq_id] = pids.clone()
	pt.seq_lens[seq_id] = seq_len
	pt.seq_hashes[seq_id] = h
	pt.photon_hier.advance(tokens.len)
	return pids
}

fn (mut pt PageTable) rollback_append_tokens(orig_pids []int, pids []int, orig_tail_pid int, orig_tail_tok_count int, orig_tail_data_len int, orig_tail_phash u64, orig_tail_ref int, orig_tail_last_access u64, orig_access_tick u64, offloaded_keys []HostKvOwnerLoc) {
	pt.access_tick = orig_access_tick
	if orig_tail_pid >= 0 {
		pt.pages[orig_tail_pid].tok_count = orig_tail_tok_count
		pt.pages[orig_tail_pid].data.trim(orig_tail_data_len)
		pt.pages[orig_tail_pid].phash = orig_tail_phash
		pt.pages[orig_tail_pid].ref_count = orig_tail_ref
		pt.pages[orig_tail_pid].last_access = orig_tail_last_access
	}
	for ok in offloaded_keys {
		if !pt.host_kv_pool.remove_page(u64(ok.seq_id), ok.page_idx) {
			eprintln('WARN: rollback_append_tokens remove_page missed seq=${ok.seq_id} page=${ok.page_idx}')
		}
	}
	for np in pids {
		if np !in orig_pids {
			pt.free_page(np)
		}
	}
}

fn (mut pt PageTable) apply_sealkv_window(pids []int) {
	if !pt.sealkv_enabled || pids.len == 0 {
		return
	}
	tail_start := if pids.len > pt.sealkv_tail_pages { pids.len - pt.sealkv_tail_pages } else { 0 }
	for i, pid in pids {
		if pid < 0 || pid >= pt.pages.len {
			continue
		}
		if i == 0 {
			pt.pages[pid].state = .fp16_sink
		} else if i >= tail_start {
			pt.unseal_page(pid)
		} else if pt.pages[pid].tok_count >= pt.page_size {
			pt.seal_page(pid)
		}
	}
}

pub fn (mut pt PageTable) rewind(seq_id int, num_tokens int) !int {
	if pt.page_size <= 0 {
		return error('invalid page_size ${pt.page_size}')
	}
	if num_tokens < 0 {
		return error('rewind num_tokens must be >= 0, got ${num_tokens}')
	}
	cur_len := pt.seq_lens[seq_id] or { return error('unknown sequence ${seq_id}') }
	if num_tokens > cur_len {
		return error('cannot rewind ${num_tokens} tokens from seq_len ${cur_len}')
	}
	if num_tokens == 0 {
		return cur_len
	}
	mut pids := (pt.seq_pages[seq_id] or { []int{} }).clone()
	new_len := cur_len - num_tokens
	new_num_pages := if new_len == 0 { 0 } else { (new_len + pt.page_size - 1) / pt.page_size }

	// Transactional CoW: allocate replacement tail page BEFORE freeing trailing pages.
	mut cow_new_pid := -1
	mut cow_tail_idx := -1
	if new_num_pages > 0 {
		tail_idx := new_num_pages - 1
		tail_pid := pids[tail_idx]
		if pt.pages[tail_pid].ref_count > 1 {
			cow_new_pid = pt.alloc_page(tail_idx == 0)!
			cow_tail_idx = tail_idx
		}
	}

	// Detach dropped trailing pages from pt.seq_pages BEFORE calling free_page so
	// reset_page_to_free never observes a stale live reference in pt.seq_pages[seq_id].
	mut drop_pis := []int{}
	mut drop_pids := []int{}
	for pids.len > new_num_pages {
		drop_pis << pids.len - 1
		drop_pids << pids.pop()
	}
	pt.seq_pages[seq_id] = pids.clone()
	for i, drop_pid in drop_pids {
		drop_pi := drop_pis[i]
		if drop_pid >= 0 && drop_pid < pt.pages.len && pt.pages[drop_pid].owner_count > 0 {
			pt.pages[drop_pid].owner_count--
		}
		if drop_pid !in pids {
			pt.unshare_page_checked(drop_pid, u64(seq_id))
		}
		pt.delete_host_kv_owner(alloc.host_kv_page_key(u64(seq_id), drop_pi))
		pt.free_page(drop_pid)
	}
	if new_num_pages > 0 {
		tail_idx := new_num_pages - 1
		mut tail_pid := pids[tail_idx]
		rem := new_len % pt.page_size
		tail_toks := if rem == 0 { pt.page_size } else { rem }
		if cow_new_pid >= 0 && cow_tail_idx == tail_idx {
			if pt.pages[tail_pid].owner_count > 0 {
				pt.pages[tail_pid].owner_count--
			}
			pt.pages[tail_pid].ref_count--
			pt.pages[cow_new_pid].owner_count++
			pt.share_page_checked(cow_new_pid, u64(seq_id))
			if tail_pid !in pids[..tail_idx] {
				pt.unshare_page_checked(tail_pid, u64(seq_id))
			}
			need_bytes := tail_toks * 4
			src_data := pt.pages[tail_pid].data
			pt.pages[cow_new_pid].data = if src_data.len >= need_bytes {
				src_data[..need_bytes].clone()
			} else {
				src_data.clone()
			}
			pt.pages[cow_new_pid].seq_id = seq_id
			pt.pages[cow_new_pid].phash = pt.pages[tail_pid].phash
			pids[tail_idx] = cow_new_pid
			pt.set_host_kv_owner(alloc.host_kv_page_key(u64(seq_id), tail_idx), HostKvOwnerLoc{
				seq_id:   seq_id
				page_idx: tail_idx
				pid:      cow_new_pid
			})
			tail_pid = cow_new_pid
		} else {
			need_bytes := tail_toks * 4
			if pt.pages[tail_pid].data.len > need_bytes {
				pt.pages[tail_pid].data = pt.pages[tail_pid].data[..need_bytes].clone()
			}
		}
		pt.pages[tail_pid].tok_count = tail_toks
		if tail_idx > 0 {
			pt.unseal_page(tail_pid)
		}
		mut base_h := if tail_idx > 0 { pt.pages[pids[tail_idx - 1]].phash } else { u64(0) }
		tail_data := pt.pages[tail_pid].data
		n_hash := if tail_toks < tail_data.len / 4 { tail_toks } else { tail_data.len / 4 }
		for ti := 0; ti < n_hash; ti++ {
			off := ti * 4
			tok := u32(tail_data[off]) | (u32(tail_data[off + 1]) << 8) | (u32(tail_data[off + 2]) << 16) | (u32(tail_data[off + 3]) << 24)
			base_h = chain_token_hash(base_h, tok)
		}
		pt.pages[tail_pid].phash = base_h
		pt.seq_hashes[seq_id] = base_h
	} else {
		pt.seq_hashes[seq_id] = 0
	}
	pt.apply_sealkv_window(pids)
	pt.seq_pages[seq_id] = pids
	pt.seq_lens[seq_id] = new_len
	if seq_id >= 0 {
		pt.branch_wb.cancel_fence(u64(seq_id))
	}
	pt.photon_hier.rewind(num_tokens)
	_ = pt.recurrent_tape.rewind_to(new_len)
	return new_len
}

// finalize_host_h2d_restore completes an async H2D host-tier restore after the
// caller's device finish hook succeeds, achieving tier-removal parity with
// restore_page / promote_from_ram.
pub fn (mut pt PageTable) finalize_host_h2d_restore(phash u64, pid int, is_sink bool) {
	mut was_sink := is_sink
	mut tok_count := 0
	if rp := pt.ram_pages[phash] {
		was_sink = rp.was_sink || is_sink
		tok_count = rp.tok_count
		pt.ram_delete_page(phash)
	}
	pt.host_kv_pool.remove_page(phash, 0)
	if pid >= 0 && pid < pt.pages.len {
		if tok_count > 0 {
			pt.pages[pid].tok_count = tok_count
		}
		if was_sink && pt.sealkv_enabled {
			pt.pages[pid].state = .fp16_sink
		}
	}
}

pub const branch_wb_max_pending_entries = 64
pub const branch_wb_max_pending_bytes = u64(64 * 1024 * 1024)
pub const branch_wb_max_cancelled_fences = 1024

fn (mut q BranchWriteBehindQueue) prune_cancelled_pending() {
	if q.pending.len == 0 || q.cancelled_fence.len == 0 {
		return
	}
	mut kept := []BranchWriteTask{cap: q.pending.len}
	mut kept_bytes := u64(0)
	for t in q.pending {
		if q.cancelled_fence[t.fence_id] or { false } {
			q.cancelled_count++
			continue
		}
		kept_bytes += u64(t.payload.len)
		kept << t
	}
	q.pending = kept
	q.pending_bytes = kept_bytes
}

pub fn (mut q BranchWriteBehindQueue) enqueue(fence_id u64, branch_id u64, stamp PageStamp, payload []u8) u64 {
	need := u64(payload.len)
	if need > branch_wb_max_pending_bytes {
		q.dropped_count++
		return 0
	}
	if q.pending.len >= branch_wb_max_pending_entries
		|| q.pending_bytes + need > branch_wb_max_pending_bytes {
		q.prune_cancelled_pending()
		mut drop_n := 0
		mut cur_bytes := q.pending_bytes
		for q.pending.len - drop_n >= branch_wb_max_pending_entries
			|| (cur_bytes + need > branch_wb_max_pending_bytes && drop_n < q.pending.len) {
			dlen := u64(q.pending[drop_n].payload.len)
			cur_bytes = if cur_bytes >= dlen { cur_bytes - dlen } else { 0 }
			drop_n++
			q.dropped_count++
		}
		if drop_n > 0 {
			if drop_n >= q.pending.len {
				q.pending = []BranchWriteTask{}
				q.pending_bytes = 0
			} else {
				q.pending = q.pending[drop_n..].clone()
				q.pending_bytes = cur_bytes
			}
		}
	}
	tid := q.next_task_id
	q.next_task_id++
	q.pending << BranchWriteTask{
		task_id:   tid
		fence_id:  fence_id
		branch_id: branch_id
		stamp:     stamp
		payload:   payload.clone()
	}
	q.pending_bytes += need
	return tid
}

pub fn (mut q BranchWriteBehindQueue) cancel_fence(fence_id u64) {
	if fence_id !in q.cancelled_fence && q.cancelled_fence.len >= branch_wb_max_cancelled_fences {
		mut active_fences := map[u64]bool{}
		for t in q.pending {
			if q.cancelled_fence[t.fence_id] or { false } {
				active_fences[t.fence_id] = true
			}
		}
		q.cancelled_fence = active_fences.move()
		if q.cancelled_fence.len >= branch_wb_max_cancelled_fences {
			q.cancelled_fence = map[u64]bool{}
		}
	}
	q.cancelled_fence[fence_id] = true
}

pub fn (mut q BranchWriteBehindQueue) drain_valid(prov &PageProvenanceTable) []BranchWriteTask {
	mut ready := []BranchWriteTask{}
	for t in q.pending {
		if q.cancelled_fence[t.fence_id] or { false } {
			q.cancelled_count++
			continue
		}
		if !prov.verify_stamp(t.stamp) {
			q.cancelled_count++
			continue
		}
		ready << t
		q.committed_count++
	}
	q.pending = []BranchWriteTask{}
	q.pending_bytes = 0
	q.cancelled_fence = map[u64]bool{}
	return ready
}

pub struct PageStamp {
pub:
	page    int
	cookie  u64
	version u64
}

struct ProvenanceOrderEntry {
	page_id int
	cookie  u64
}

pub struct PageShareRecord {
mut:
	holders    []u64
	holder_idx map[u64]int
	charges    map[u64]u64
	rr_cursor  int
}

// FractionalPageLedger implements O(1) 1/2^shift dyadic fractional shared-page
// accounting (Beancounters-style) using exact integer fixed-point quanta.
// Conservation invariant: sum(tenant_totals) == total_tenant_quanta == total_page_quanta == pages.len * (1 << shift).
pub struct FractionalPageLedger {
pub:
	shift       u8 = 16
	initialized bool
pub mut:
	pages               map[int]PageShareRecord
	tenant_totals       map[u64]u64
	total_page_quanta   u64
	total_tenant_quanta u64
}

pub const fractional_share_default_shift = u8(16)
pub const fractional_share_max_shift = u8(30)
pub const fractional_snapshot_owner_key = u64(0xffffffffffffffff)

pub fn new_fractional_page_ledger(shift u8) !FractionalPageLedger {
	if shift > fractional_share_max_shift {
		return error('fractional page ledger: shift=${shift} exceeds max ${fractional_share_max_shift}')
	}
	return FractionalPageLedger{
		shift:         shift
		initialized:   true
		pages:         map[int]PageShareRecord{}
		tenant_totals: map[u64]u64{}
	}
}

@[inline]
fn (l &FractionalPageLedger) shift_valid() bool {
	return !l.initialized || l.shift <= fractional_share_max_shift
}

@[inline]
fn (l &FractionalPageLedger) eff_shift() u8 {
	return if l.initialized { l.shift } else { fractional_share_default_shift }
}

@[inline]
fn (l &FractionalPageLedger) page_quanta() u64 {
	if !l.shift_valid() {
		return 0
	}
	return u64(1) << l.eff_shift()
}

@[inline]
fn sat_add_u64(a u64, b u64) u64 {
	max_u64 := u64(0xffffffffffffffff)
	return if b > max_u64 - a { max_u64 } else { a + b }
}

@[inline]
fn sat_mul_u64(a u64, b u64) u64 {
	if a == 0 || b == 0 {
		return 0
	}
	max_u64 := u64(0xffffffffffffffff)
	return if a > max_u64 / b { max_u64 } else { a * b }
}

// share adds tenant to pid in O(1), halving the round-robin donor's dyadic
// share so total charged quanta for pid remains strictly equal to 1 << shift.
pub fn (mut l FractionalPageLedger) share(pid int, tenant u64) bool {
	if !l.shift_valid() {
		return false
	}
	q := l.page_quanta()
	mut rec := l.pages[pid] or {
		l.pages[pid] = PageShareRecord{
			holders:    [tenant]
			holder_idx: {
				tenant: 0
			}
			charges:    {
				tenant: q
			}
			rr_cursor:  0
		}
		l.tenant_totals[tenant] = (l.tenant_totals[tenant] or { u64(0) }) + q
		l.total_page_quanta += q
		l.total_tenant_quanta += q
		return true
	}
	if rec.holders.len == 0 {
		l.pages[pid] = PageShareRecord{
			holders:    [tenant]
			holder_idx: {
				tenant: 0
			}
			charges:    {
				tenant: q
			}
			rr_cursor:  0
		}
		l.tenant_totals[tenant] = (l.tenant_totals[tenant] or { u64(0) }) + q
		l.total_page_quanta += q
		l.total_tenant_quanta += q
		return true
	}
	if tenant in rec.holder_idx {
		return false
	}
	old_len := rec.holders.len
	donor_slot := rec.rr_cursor % old_len
	donor := rec.holders[donor_slot]
	donor_q := rec.charges[donor] or { u64(0) }
	split_q := donor_q >> 1
	rec.holders << tenant
	rec.holder_idx[tenant] = old_len
	rec.charges[donor] = donor_q - split_q
	rec.charges[tenant] = split_q
	rec.rr_cursor = (donor_slot + 1) % old_len
	l.pages[pid] = rec
	if split_q > 0 {
		donor_tot := l.tenant_totals[donor] or { u64(0) }
		next_donor_tot := if donor_tot >= split_q { donor_tot - split_q } else { u64(0) }
		if next_donor_tot == 0 {
			l.tenant_totals.delete(donor)
		} else {
			l.tenant_totals[donor] = next_donor_tot
		}
		l.tenant_totals[tenant] = (l.tenant_totals[tenant] or { u64(0) }) + split_q
	}
	return true
}

// unshare removes tenant from pid in O(1) via swap-remove, returning its
// released quanta to a surviving holder (or retiring 1 << shift on last release).
pub fn (mut l FractionalPageLedger) unshare(pid int, tenant u64) bool {
	if !l.shift_valid() {
		return false
	}
	mut rec := l.pages[pid] or { return false }
	idx := rec.holder_idx[tenant] or { return false }
	released := rec.charges[tenant] or { u64(0) }
	last_idx := rec.holders.len - 1
	last_t := rec.holders[last_idx]
	if idx != last_idx {
		rec.holders[idx] = last_t
		rec.holder_idx[last_t] = idx
	}
	rec.holders.pop()
	rec.holder_idx.delete(tenant)
	rec.charges.delete(tenant)
	if released > 0 {
		cur_tot := l.tenant_totals[tenant] or { u64(0) }
		next_tot := if cur_tot >= released { cur_tot - released } else { u64(0) }
		if next_tot == 0 {
			l.tenant_totals.delete(tenant)
		} else {
			l.tenant_totals[tenant] = next_tot
		}
	}
	if rec.holders.len == 0 {
		l.pages.delete(pid)
		q := l.page_quanta()
		l.total_page_quanta = if l.total_page_quanta >= q {
			l.total_page_quanta - q
		} else {
			u64(0)
		}
		l.total_tenant_quanta = if l.total_tenant_quanta >= released {
			l.total_tenant_quanta - released
		} else {
			u64(0)
		}
		return true
	}
	survivor := rec.holders[0]
	rec.charges[survivor] = (rec.charges[survivor] or { u64(0) }) + released
	if released > 0 {
		l.tenant_totals[survivor] = (l.tenant_totals[survivor] or { u64(0) }) + released
	}
	rec.rr_cursor = rec.rr_cursor % rec.holders.len
	l.pages[pid] = rec
	return true
}

fn (mut pt PageTable) share_page_checked(pid int, tenant u64) {
	if !pt.provenance.shares.share(pid, tenant) && !pt.provenance.shares.shift_valid() {
		eprintln('WARN: fractional_share invalid shift on share pid=${pid} tenant=${tenant}')
	}
}

fn (mut pt PageTable) unshare_page_checked(pid int, tenant u64) {
	if !pt.provenance.shares.unshare(pid, tenant) {
		if !pt.provenance.shares.shift_valid() {
			eprintln('WARN: fractional_share invalid shift on unshare pid=${pid} tenant=${tenant}')
		} else if pid in pt.provenance.shares.pages {
			eprintln('WARN: fractional_share missing holder on unshare pid=${pid} tenant=${tenant}')
		}
	}
}

pub fn (mut l FractionalPageLedger) drop_page(pid int) {
	if !l.shift_valid() {
		return
	}
	rec := l.pages[pid] or { return }
	for tenant, ch in rec.charges {
		if ch > 0 {
			cur_tot := l.tenant_totals[tenant] or { u64(0) }
			next_tot := if cur_tot >= ch { cur_tot - ch } else { u64(0) }
			if next_tot == 0 {
				l.tenant_totals.delete(tenant)
			} else {
				l.tenant_totals[tenant] = next_tot
			}
			l.total_tenant_quanta = if l.total_tenant_quanta >= ch {
				l.total_tenant_quanta - ch
			} else {
				u64(0)
			}
		}
	}
	q := l.page_quanta()
	l.total_page_quanta = if l.total_page_quanta >= q { l.total_page_quanta - q } else { u64(0) }
	l.pages.delete(pid)
}

pub fn (l &FractionalPageLedger) tenant_quanta(tenant u64) u64 {
	return l.tenant_totals[tenant] or { u64(0) }
}

// tenant_bytes converts a tenant's fixed-point quanta into exact floored bytes
// with checked/saturating arithmetic (zero u64 wrap; returns 0 on invalid shift).
pub fn (l &FractionalPageLedger) tenant_bytes(tenant u64, page_bytes u64) u64 {
	if !l.shift_valid() {
		return 0
	}
	s := l.eff_shift()
	mask := (u64(1) << s) - 1
	q := l.tenant_quanta(tenant)
	q_hi := q >> s
	q_lo := q & mask
	p_hi := page_bytes >> s
	p_lo := page_bytes & mask
	term1 := sat_mul_u64(q_hi, page_bytes)
	term2 := sat_mul_u64(q_lo, p_hi)
	term3 := sat_mul_u64(q_lo, p_lo) >> s
	return sat_add_u64(sat_add_u64(term1, term2), term3)
}

pub fn (l &FractionalPageLedger) is_conserved() bool {
	if !l.shift_valid() {
		return false
	}
	return l.total_tenant_quanta == l.total_page_quanta
		&& l.total_page_quanta == sat_mul_u64(u64(l.pages.len), l.page_quanta())
}

pub struct PageProvenanceTable {
pub mut:
	next_cookie u64 = 1
	stamps      map[int]PageStamp
	shares      FractionalPageLedger
mut:
	order       []ProvenanceOrderEntry
	order_head  int
	stale_count int
}

pub fn new_page_provenance_table() PageProvenanceTable {
	shares := new_fractional_page_ledger(fractional_share_default_shift) or {
		FractionalPageLedger{
			initialized:   true
			pages:         map[int]PageShareRecord{}
			tenant_totals: map[u64]u64{}
		}
	}
	return PageProvenanceTable{
		next_cookie: 1
		stamps:      map[int]PageStamp{}
		shares:      shares
		order:       []ProvenanceOrderEntry{}
	}
}

fn (mut t PageProvenanceTable) compact_order() {
	mut write_idx := 0
	for i := t.order_head; i < t.order.len; i++ {
		e := t.order[i]
		if cur := t.stamps[e.page_id] {
			if (e.cookie == 0 && cur.cookie == 0) || (e.cookie != 0 && cur.cookie == e.cookie) {
				t.order[write_idx] = e
				write_idx++
			}
		}
	}
	t.order.trim(write_idx)
	t.order_head = 0
}

fn (mut t PageProvenanceTable) maybe_compact_order() {
	if (t.order_head >= 1024 && t.order_head * 2 >= t.order.len)
		|| (t.order.len >= 1024 && t.order.len > (t.stamps.len + t.stale_count) * 2) {
		t.compact_order()
	}
}

pub fn (mut t PageProvenanceTable) evict_one_for_cap() {
	// Pass 1: prefer evicting stale/invalidated entries (cookie == 0) in FIFO order
	// so live write-behind stamps are preserved whenever stale entries exist.
	if t.stale_count > 0 {
		for i := t.order_head; i < t.order.len; i++ {
			e := t.order[i]
			if e.cookie != 0 {
				continue
			}
			if cur := t.stamps[e.page_id] {
				if cur.cookie == 0 {
					t.stamps.delete(e.page_id)
					if t.stale_count > 0 {
						t.stale_count--
					}
					t.maybe_compact_order()
					return
				}
			}
		}
	}
	// Pass 2: no stale entry in queue; evict oldest live entry matching its exact cookie.
	for t.order_head < t.order.len {
		e := t.order[t.order_head]
		t.order_head++
		if e.cookie == 0 {
			continue
		}
		if cur := t.stamps[e.page_id] {
			if cur.cookie == e.cookie {
				t.stamps.delete(e.page_id)
				break
			}
		}
	}
	t.maybe_compact_order()
	// Fallback if stamps was populated directly without issue_stamp.
	if t.stamps.len >= 131072 {
		mut stale_pid := -1
		mut has_stale := false
		for pid, cur in t.stamps {
			if cur.cookie == 0 {
				stale_pid = pid
				has_stale = true
				break
			}
		}
		if has_stale {
			t.stamps.delete(stale_pid)
			if t.stale_count > 0 {
				t.stale_count--
			}
		} else {
			mut victim := -1
			mut oldest_cookie := u64(0xffffffffffffffff)
			for pid, cur in t.stamps {
				if cur.cookie < oldest_cookie {
					oldest_cookie = cur.cookie
					victim = pid
				}
			}
			if victim != -1 {
				t.stamps.delete(victim)
			}
		}
	}
}

pub fn (mut t PageProvenanceTable) issue_stamp(page_id int) PageStamp {
	is_new := page_id !in t.stamps
	if is_new && t.stamps.len >= 131072 {
		t.evict_one_for_cap()
	}
	prev := t.stamps[page_id] or { PageStamp{ page: page_id } }
	if !is_new && prev.cookie == 0 && t.stale_count > 0 {
		t.stale_count--
	}
	t.next_cookie++
	st := PageStamp{
		page:    page_id
		cookie:  t.next_cookie
		version: prev.version + 1
	}
	t.stamps[page_id] = st
	t.order << ProvenanceOrderEntry{
		page_id: page_id
		cookie:  st.cookie
	}
	t.maybe_compact_order()
	return st
}

pub fn (t &PageProvenanceTable) verify_stamp(st PageStamp) bool {
	cur := t.stamps[st.page] or { return false }
	return cur.cookie == st.cookie && cur.version == st.version && cur.cookie != 0
}

pub fn (mut t PageProvenanceTable) invalidate_page(page_id int) {
	if prev := t.stamps[page_id] {
		if prev.cookie != 0 {
			t.stale_count++
			t.order << ProvenanceOrderEntry{
				page_id: page_id
				cookie:  0
			}
		}
		t.stamps[page_id] = PageStamp{
			page:    page_id
			cookie:  0
			version: prev.version + 1
		}
		t.maybe_compact_order()
	}
}
