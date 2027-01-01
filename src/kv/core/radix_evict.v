module core

import contracts
import kv.codecs
import math

struct EvictHeapEntry {
	node_idx int
	worth    u64
	tick     u64
}

@[inline]
fn evict_heap_less(a EvictHeapEntry, b EvictHeapEntry) bool {
	if a.worth != b.worth {
		return a.worth < b.worth
	}
	if a.tick != b.tick {
		return a.tick < b.tick
	}
	return a.node_idx < b.node_idx
}

fn evict_heap_sift_down(mut heap []EvictHeapEntry, start int) {
	n := heap.len
	mut idx := start
	for {
		left := idx * 2 + 1
		if left >= n {
			break
		}
		right := left + 1
		mut smallest := left
		if right < n && evict_heap_less(heap[right], heap[left]) {
			smallest = right
		}
		if !evict_heap_less(heap[smallest], heap[idx]) {
			break
		}
		tmp := heap[idx]
		heap[idx] = heap[smallest]
		heap[smallest] = tmp
		idx = smallest
	}
}

// Indexed min-heap helpers for persistent O(log N) VRAM-leaf LRU eviction on RadixTree.

@[inline]
fn (mut rt RadixTree) lru_heap_swap(i int, j int) {
	if i == j {
		return
	}
	tmp := rt.lru_heap[i]
	rt.lru_heap[i] = rt.lru_heap[j]
	rt.lru_heap[j] = tmp
	rt.lru_heap_pos[rt.lru_heap[i].node_idx] = i
	rt.lru_heap_pos[rt.lru_heap[j].node_idx] = j
}

fn (mut rt RadixTree) lru_heap_sift_up(start int) {
	mut idx := start
	for idx > 0 {
		parent := (idx - 1) / 2
		if !evict_heap_less(rt.lru_heap[idx], rt.lru_heap[parent]) {
			break
		}
		rt.lru_heap_swap(idx, parent)
		idx = parent
	}
}

fn (mut rt RadixTree) lru_heap_sift_down(start int) {
	n := rt.lru_heap.len
	mut idx := start
	for {
		left := idx * 2 + 1
		if left >= n {
			break
		}
		right := left + 1
		mut smallest := left
		if right < n && evict_heap_less(rt.lru_heap[right], rt.lru_heap[left]) {
			smallest = right
		}
		if !evict_heap_less(rt.lru_heap[smallest], rt.lru_heap[idx]) {
			break
		}
		rt.lru_heap_swap(idx, smallest)
		idx = smallest
	}
}

fn (mut rt RadixTree) lru_heap_upsert(node_idx int) {
	if node_idx <= 0 || node_idx >= rt.nodes.len {
		return
	}
	n := rt.nodes[node_idx]
	if !n.alive || n.page_id < 0 || n.vram_child_count > 0 {
		rt.lru_heap_remove(node_idx)
		return
	}
	item := EvictHeapEntry{
		node_idx: node_idx
		worth:    u64(1) + u64(n.access_count)
		tick:     n.last_access
	}
	if pos := rt.lru_heap_pos[node_idx] {
		if pos >= 0 && pos < rt.lru_heap.len && rt.lru_heap[pos].node_idx == node_idx {
			rt.lru_heap[pos] = item
			rt.lru_heap_sift_up(pos)
			rt.lru_heap_sift_down(rt.lru_heap_pos[node_idx])
			return
		}
	}
	pos := rt.lru_heap.len
	rt.lru_heap << item
	rt.lru_heap_pos[node_idx] = pos
	rt.lru_heap_sift_up(pos)
}

fn (mut rt RadixTree) lru_heap_remove(node_idx int) {
	pos := rt.lru_heap_pos[node_idx] or { return }
	rt.lru_heap_pos.delete(node_idx)
	if pos < 0 || pos >= rt.lru_heap.len {
		return
	}
	last_idx := rt.lru_heap.len - 1
	if pos == last_idx {
		rt.lru_heap.pop()
		return
	}
	last := rt.lru_heap.pop()
	rt.lru_heap[pos] = last
	rt.lru_heap_pos[last.node_idx] = pos
	rt.lru_heap_sift_up(pos)
	if cur := rt.lru_heap_pos[last.node_idx] {
		rt.lru_heap_sift_down(cur)
	}
}

fn (mut rt RadixTree) lru_heap_pop_min() EvictHeapEntry {
	top := rt.lru_heap[0]
	rt.lru_heap_pos.delete(top.node_idx)
	last := rt.lru_heap.pop()
	if rt.lru_heap.len > 0 {
		rt.lru_heap[0] = last
		rt.lru_heap_pos[last.node_idx] = 0
		rt.lru_heap_sift_down(0)
	}
	return top
}

fn (mut rt RadixTree) ensure_lru_heap() {
	if rt.lru_heap_ready {
		return
	}
	rt.rebuild_lru_heap()
}

fn (mut rt RadixTree) rebuild_lru_heap() {
	n_nodes := rt.nodes.len
	for i := 0; i < n_nodes; i++ {
		rt.nodes[i].vram_child_count = 0
	}
	for i := 1; i < n_nodes; i++ {
		if rt.nodes[i].alive && rt.nodes[i].page_id >= 0 {
			p := rt.nodes[i].parent
			if p > 0 && p < n_nodes {
				rt.nodes[p].vram_child_count++
			}
		}
	}
	rt.lru_heap = []EvictHeapEntry{}
	rt.lru_heap_pos = map[int]int{}
	for i := 1; i < n_nodes; i++ {
		n := rt.nodes[i]
		if !n.alive || n.page_id < 0 || n.vram_child_count > 0 {
			continue
		}
		rt.lru_heap << EvictHeapEntry{
			node_idx: i
			worth:    u64(1) + u64(n.access_count)
			tick:     n.last_access
		}
	}
	for i := (rt.lru_heap.len / 2) - 1; i >= 0; i-- {
		evict_heap_sift_down(mut rt.lru_heap, i)
	}
	for i, e in rt.lru_heap {
		rt.lru_heap_pos[e.node_idx] = i
	}
	rt.lru_heap_ready = true
}

fn (mut rt RadixTree) on_node_vram_added(node_idx int) {
	if node_idx <= 0 || node_idx >= rt.nodes.len || !rt.nodes[node_idx].alive {
		return
	}
	p := rt.nodes[node_idx].parent
	if p > 0 && p < rt.nodes.len {
		rt.nodes[p].vram_child_count++
		if rt.lru_heap_ready {
			rt.lru_heap_remove(p)
		}
	}
	if rt.lru_heap_ready {
		rt.lru_heap_upsert(node_idx)
	}
}

fn (mut rt RadixTree) on_node_vram_removed(node_idx int) {
	if node_idx <= 0 || node_idx >= rt.nodes.len {
		return
	}
	if rt.lru_heap_ready {
		rt.lru_heap_remove(node_idx)
	}
	p := rt.nodes[node_idx].parent
	if p > 0 && p < rt.nodes.len {
		if rt.nodes[p].vram_child_count > 0 {
			rt.nodes[p].vram_child_count--
		}
		if rt.lru_heap_ready && rt.nodes[p].vram_child_count == 0
			&& rt.nodes[p].alive && rt.nodes[p].page_id >= 0 {
			rt.lru_heap_upsert(p)
		}
	}
}

pub fn (mut rt RadixTree) evict_vram_lru_to_offload(need_pages int, phash_fn fn (int, u64) u64) []RadixEvictVictim {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		mut a := rt.lookup_tenant_arena_synced() or { return []RadixEvictVictim{} }
		return a.evict_vram_lru_to_offload(need_pages, phash_fn)
	}
	if need_pages <= 0 || rt.total_pages <= 0 {
		return []RadixEvictVictim{}
	}
	// Reclaim stale/orphaned offloaded nodes BEFORE marking new victims so the
	// caller's subsequent store_offloaded_prefix_page(phash, data) sees intact phashes.
	_ = rt.prune_orphaned_offloaded_nodes(radix_max_offloaded_nodes)
	// Offload-aware GDSF eviction is the canonical leaf-victim selector; single-block
	// victims are then marked RAM-offloaded with their caller-supplied content hash,
	// while multi-block compacted nodes refuse single-hash offload so distinct pages
	// never collide under one offloaded_phash.
	gres := rt.evict_vram_gdsf_core(need_pages, GdsfEvictConfig{}, true)
	mut victims := []RadixEvictVictim{cap: gres.victims.len}
	mut drop_comp_nodes := []int{}
	for v in gres.victims {
		if v.node_idx <= 0 || v.node_idx >= rt.nodes.len || !rt.nodes[v.node_idx].alive {
			continue
		}
		if rt.nodes[v.node_idx].size_pages > 1 {
			rt.nodes[v.node_idx].offloaded_phash = 0
			rt.nodes[v.node_idx].offloaded_to_ram = false
			victims << v
			if v.node_idx !in drop_comp_nodes {
				drop_comp_nodes << v.node_idx
			}
			continue
		}
		raw_ph := phash_fn(v.node_idx, v.block_hash)
		ph := if raw_ph == 0 { u64(1) } else { raw_ph }
		if !rt.mark_node_offloaded_ram(v.node_idx, ph) {
			continue
		}
		victims << v
	}
	for nidx in drop_comp_nodes {
		rt.drop_offloaded_node(nidx)
	}
	return victims
}

pub fn (mut rt RadixTree) promote_node_to_vram(node_idx int, pid int) {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		mut a := rt.lookup_tenant_arena_synced() or { return }
		a.promote_node_to_vram(node_idx, pid)
		return
	}
	if node_idx <= 0 || node_idx >= rt.nodes.len || pid < 0 {
		return
	}
	if !rt.nodes[node_idx].alive || rt.nodes[node_idx].page_id >= 0 {
		return
	}
	rt.access_tick++
	rt.nodes[node_idx].page_id = pid
	rt.nodes[node_idx].offloaded_phash = 0
	rt.nodes[node_idx].last_access = rt.access_tick
	rt.total_pages++
	rt.on_node_vram_added(node_idx)
}

pub const radix_max_offloaded_nodes = 4096

pub fn (mut rt RadixTree) drop_offloaded_by_phash(phash u64) int {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		mut a := rt.lookup_tenant_arena_synced() or { return 0 }
		return a.drop_offloaded_by_phash(phash)
	}
	if phash == 0 {
		return 0
	}
	scoped, active_slot := rt.active_tenant_slot_key()
	if scoped && (active_slot.len == 0 || (rt.tenant_node_counts[active_slot] or { 0 }) <= 0) {
		return 0
	}
	mut dropped := 0
	for i := 1; i < rt.nodes.len; i++ {
		if scoped && (rt.node_tenant_slots[i] or { '' }) != active_slot {
			continue
		}
		n := rt.nodes[i]
		if !n.alive || n.page_id >= 0 || n.offloaded_phash != phash {
			continue
		}
		rt.nodes[i].offloaded_to_ram = false
		rt.nodes[i].offloaded_phash = 0
		if rt.nodes[i].children.len == 0 && rt.nodes[i].compacted_page_ids.len == 0 {
			rt.drop_offloaded_node(i)
		}
		dropped++
	}
	return dropped
}

pub fn (mut rt RadixTree) prune_orphaned_offloaded_nodes(max_offloaded int) int {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		mut a := rt.lookup_tenant_arena_synced() or { return 0 }
		return a.prune_orphaned_offloaded_nodes(max_offloaded)
	}
	cap_n := if max_offloaded > 0 { max_offloaded } else { radix_max_offloaded_nodes }
	scoped, active_slot := rt.active_tenant_slot_key()
	if scoped && (active_slot.len == 0 || (rt.tenant_node_counts[active_slot] or { 0 }) <= 0) {
		return 0
	}
	mut pruned := 0
	// Pass 1: reclaim nodes whose offloaded phash is no longer present in RAM/Disk tiers.
	if rt.tier_pt != unsafe { nil } {
		for i := 1; i < rt.nodes.len; i++ {
			if scoped && (rt.node_tenant_slots[i] or { '' }) != active_slot {
				continue
			}
			n := rt.nodes[i]
			if !n.alive || n.page_id >= 0 || (!n.offloaded_to_ram && n.offloaded_phash == 0) {
				continue
			}
			if n.offloaded_phash == 0 || !rt.tier_pt.has_offloaded_prefix_page(n.offloaded_phash) {
				if n.offloaded_phash != 0 {
					pruned += rt.drop_offloaded_by_phash(n.offloaded_phash)
				} else {
					rt.nodes[i].offloaded_to_ram = false
					if rt.nodes[i].children.len == 0 && rt.nodes[i].compacted_page_ids.len == 0 {
						rt.drop_offloaded_node(i)
					}
					pruned++
				}
			}
		}
	}
	// Pass 2: enforce bounded cap on remaining unpinned offloaded leaf nodes by oldest last_access.
	mut off_leaves := []EvictHeapEntry{}
	for i := 1; i < rt.nodes.len; i++ {
		if scoped && (rt.node_tenant_slots[i] or { '' }) != active_slot {
			continue
		}
		n := rt.nodes[i]
		if !n.alive || n.page_id >= 0 || (!n.offloaded_to_ram && n.offloaded_phash == 0) {
			continue
		}
		if n.ref_count > 0 {
			continue
		}
		if n.children.len == 0 && n.compacted_page_ids.len == 0 {
			off_leaves << EvictHeapEntry{
				node_idx: i
				worth:    u64(0)
				tick:     n.last_access
			}
		}
	}
	if off_leaves.len > cap_n {
		off_leaves.sort_with_compare(fn (a &EvictHeapEntry, b &EvictHeapEntry) int {
			if a.tick < b.tick {
				return -1
			}
			if a.tick > b.tick {
				return 1
			}
			return if a.node_idx < b.node_idx {
				-1
			} else if a.node_idx > b.node_idx {
				1
			} else {
				0
			}
		})
		excess := off_leaves.len - cap_n
		for k := 0; k < excess; k++ {
			idx := off_leaves[k].node_idx
			if rt.nodes[idx].ref_count > 0 {
				continue
			}
			ckpt_id := rt.nodes[idx].gdn_checkpoint_id
			rt.nodes[idx].offloaded_to_ram = false
			rt.nodes[idx].offloaded_phash = 0
			rt.drop_offloaded_node(idx)
			if ckpt_id >= 0 && rt.on_evict_gdn_ckpt != unsafe { nil } {
				rt.on_evict_gdn_ckpt(ckpt_id)
			}
			pruned++
		}
	}
	return pruned
}

pub fn (mut rt RadixTree) drop_offloaded_node(node_idx int) {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		mut a := rt.lookup_tenant_arena_synced() or { return }
		a.drop_offloaded_node(node_idx)
		return
	}
	if node_idx <= 0 || node_idx >= rt.nodes.len {
		return
	}
	scoped, active_slot := rt.active_tenant_slot_key()
	if scoped
		&& (active_slot.len == 0 || (rt.node_tenant_slots[node_idx] or { '' }) != active_slot) {
		return
	}
	if !rt.nodes[node_idx].alive || rt.nodes[node_idx].page_id >= 0
		|| rt.nodes[node_idx].children.len > 0 || rt.nodes[node_idx].compacted_page_ids.len > 0 {
		return
	}
	parent_idx := rt.nodes[node_idx].parent
	h := rt.nodes[node_idx].block_hash
	if parent_idx >= 0 && parent_idx < rt.nodes.len {
		rt.nodes[parent_idx].children.delete(h)
	}
	rt.nodes[node_idx].alive = false
	rt.nodes[node_idx].chained_hash = 0
	rt.nodes[node_idx].offloaded_phash = 0
	rt.nodes[node_idx].tokens = []u32{}
	rt.nodes[node_idx].gdn_checkpoint_id = -1
	rt.nodes[node_idx].photon_coarse_len = 0
	rt.nodes[node_idx].access_count = 0
	rt.nodes[node_idx].reuse_hits = 0
	rt.nodes[node_idx].disk_persisted = false
	rt.nodes[node_idx].vram_child_count = 0
	rt.remove_portfolio_entry(node_idx)
	rt.on_tenant_node_freed(node_idx)
	rt.free_nodes << node_idx
	rt.prune_empty_interior_ancestors(parent_idx)
}

fn (mut rt RadixTree) prune_empty_interior_ancestors(start_idx int) {
	mut cur := start_idx
	for cur > 0 && cur < rt.nodes.len {
		if !rt.nodes[cur].alive || rt.nodes[cur].page_id >= 0
			|| rt.nodes[cur].offloaded_phash != 0 || rt.nodes[cur].children.len > 0
			|| rt.nodes[cur].ref_count > 0 || rt.nodes[cur].gdn_checkpoint_id >= 0
			|| rt.nodes[cur].disk_persisted || rt.nodes[cur].compacted_page_ids.len > 0 {
			break
		}
		p := rt.nodes[cur].parent
		if p < 0 {
			if !rt.release_tenant_root_idx(cur) {
				break
			}
		} else if p < rt.nodes.len {
			ch := rt.nodes[cur].block_hash
			rt.nodes[p].children.delete(ch)
		}
		rt.nodes[cur].alive = false
		rt.nodes[cur].chained_hash = 0
		rt.nodes[cur].key_sha256 = zero_radix_key_sha256
		rt.nodes[cur].tokens = []u32{}
		rt.nodes[cur].keys_u64 = []u64{}
		rt.nodes[cur].photon_coarse_len = 0
		rt.nodes[cur].access_count = 0
		rt.nodes[cur].reuse_hits = 0
		rt.nodes[cur].vram_child_count = 0
		rt.remove_portfolio_entry(cur)
		rt.on_tenant_node_freed(cur)
		rt.free_nodes << cur
		cur = p
	}
}

fn (mut rt RadixTree) evict_node_vram_with_checkpoints(node_idx int, mut evicted []int, mut evicted_ckpts []int) {
	if node_idx <= 0 || node_idx >= rt.nodes.len {
		return
	}
	n_nodes := rt.nodes.len
	pid := rt.nodes[node_idx].page_id
	ckpt_id := rt.nodes[node_idx].gdn_checkpoint_id
	parent_idx := rt.nodes[node_idx].parent
	h := rt.nodes[node_idx].block_hash
	has_offloaded_children := rt.nodes[node_idx].children.len > 0
	compacted_ev := rt.nodes[node_idx].compacted_page_ids.clone()
	rt.nodes[node_idx].page_id = -1
	rt.nodes[node_idx].compacted_page_ids = []int{}
	rt.nodes[node_idx].compacted_offloaded_phashes = []u64{}
	rt.nodes[node_idx].gdn_checkpoint_id = -1
	rt.nodes[node_idx].photon_coarse_len = 0
	rt.on_node_vram_removed(node_idx)
	rt.remove_portfolio_entry(node_idx)
	if !has_offloaded_children {
		if parent_idx >= 0 && parent_idx < n_nodes {
			rt.nodes[parent_idx].children.delete(h)
		}
		rt.nodes[node_idx].alive = false
		rt.nodes[node_idx].chained_hash = 0
		rt.nodes[node_idx].offloaded_phash = 0
		rt.nodes[node_idx].tokens = []u32{}
		rt.nodes[node_idx].keys_u64 = []u64{}
		rt.nodes[node_idx].access_count = 0
		rt.nodes[node_idx].reuse_hits = 0
		rt.nodes[node_idx].disk_persisted = false
		rt.nodes[node_idx].vram_child_count = 0
		rt.on_tenant_node_freed(node_idx)
		rt.free_nodes << node_idx
		rt.prune_empty_interior_ancestors(parent_idx)
	}
	for cpid in compacted_ev {
		if cpid >= 0 {
			evicted << cpid
			if rt.total_pages > 0 {
				rt.total_pages--
			}
		}
	}
	if pid >= 0 {
		evicted << pid
		if rt.total_pages > 0 {
			rt.total_pages--
		}
	}
	if ckpt_id >= 0 {
		evicted_ckpts << ckpt_id
	}
}

pub fn (mut rt RadixTree) evict_lru_with_checkpoints(need_pages int) ([]int, []int) {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		mut a := rt.lookup_tenant_arena_synced() or { return []int{}, []int{} }
		return a.evict_lru_with_checkpoints(need_pages)
	}
	if need_pages <= 0 || rt.total_pages <= 0 {
		return []int{}, []int{}
	}
	scoped, active_slot := rt.active_tenant_slot_key()
	if scoped && (active_slot.len == 0 || (rt.tenant_node_counts[active_slot] or { 0 }) <= 0) {
		return []int{}, []int{}
	}
	if rt.seal_slot != unsafe { nil } {
		mut slot := unsafe { rt.seal_slot }
		if !slot.try_bump_generation() {
			return []int{}, []int{}
		}
	}
	if rt.portfolio_evict_enabled && rt.has_portfolio_demand() {
		bpp := rt.portfolio_bytes_per_page()
		return rt.evict_portfolio_with_checkpoints(need_pages, rt.active_shape_hash, rt.active_prompt_tokens,
			bpp)
	}
	rt.ensure_lru_heap()
	n_nodes := rt.nodes.len
	mut evicted := []int{cap: need_pages}
	mut evicted_ckpts := []int{}
	mut skipped_pinned := []int{}
	for evicted.len < need_pages && rt.lru_heap.len > 0 {
		top := rt.lru_heap_pop_min()
		best_idx := top.node_idx
		if best_idx <= 0 || best_idx >= n_nodes {
			continue
		}
		// Offloaded children (page_id < 0) never pin a VRAM parent; only vram_child_count > 0 does.
		if !rt.nodes[best_idx].alive || rt.nodes[best_idx].page_id < 0
			|| rt.nodes[best_idx].vram_child_count > 0 {
			continue
		}
		if scoped && (rt.node_tenant_slots[best_idx] or { '' }) != active_slot {
			skipped_pinned << best_idx
			continue
		}
		if rt.nodes[best_idx].ref_count > 0 {
			skipped_pinned << best_idx
			continue
		}
		rt.evict_node_vram_with_checkpoints(best_idx, mut evicted, mut evicted_ckpts)
	}
	for sidx in skipped_pinned {
		rt.lru_heap_upsert(sidx)
	}
	return evicted, evicted_ckpts
}

pub fn (rt &RadixTree) cached_pages() int {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		return (rt.lookup_tenant_arena() or { return 0 }).cached_pages()
	}
	return rt.total_pages
}

// has_planned_tap_in_range reports whether any planned exponential-ladder tap
// falls in (prev_pos, cur_pos], guiding checkpoint/prefix milestone selection.
pub fn (rt &RadixTree) has_planned_tap_in_range(prev_pos int, cur_pos int) bool {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		return (rt.lookup_tenant_arena() or { return false }).has_planned_tap_in_range(prev_pos,
			cur_pos)
	}
	if rt.planned_taps.len == 0 || cur_pos <= prev_pos {
		return false
	}
	for tap in rt.planned_taps {
		if tap > prev_pos && tap <= cur_pos {
			return true
		}
	}
	return false
}

fn (rt &RadixTree) should_preserve_tap_node(node_idx int) bool {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		return (rt.lookup_tenant_arena() or { return false }).should_preserve_tap_node(node_idx)
	}
	if rt.planned_taps.len == 0 || node_idx <= 0 || node_idx >= rt.nodes.len {
		return false
	}
	mut depth_toks := 0
	mut cur := node_idx
	mut hops := 0
	for cur > 0 && cur < rt.nodes.len && hops < rt.nodes.len {
		depth_toks += rt.nodes[cur].tokens.len
		cur = rt.nodes[cur].parent
		hops++
	}
	for tap in rt.planned_taps {
		if tap == depth_toks {
			return true
		}
	}
	return false
}

pub fn (mut rt RadixTree) remove_portfolio_entry(node_idx int) {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		mut a := rt.lookup_tenant_arena_synced() or { return }
		a.remove_portfolio_entry(node_idx)
		return
	}
	for i := rt.portfolio.entries.len - 1; i >= 0; i-- {
		if rt.portfolio.entries[i].id == node_idx {
			last := rt.portfolio.entries.len - 1
			if i != last {
				rt.portfolio.entries[i] = rt.portfolio.entries[last]
			}
			rt.portfolio.entries.pop()
		}
	}
}

fn (mut rt RadixTree) ensure_portfolio_entries(node_indices []int) {
	mut existing := map[int]bool{}
	for entry in rt.portfolio.entries {
		existing[entry.id] = true
	}
	bpp := rt.portfolio_bytes_per_page()
	for nidx in node_indices {
		if nidx <= 0 || nidx >= rt.nodes.len || !rt.nodes[nidx].alive || existing[nidx] {
			continue
		}
		n := rt.nodes[nidx]
		toks := if n.tokens.len > 0 { n.tokens.len } else { 1 }
		pages := if n.size_pages > 0 { n.size_pages } else { 1 }
		rt.portfolio.entries << codecs.PortfolioEntry{
			id:            nidx
			prefix_tokens: toks
			kv_bytes:      u64(pages) * bpp
			shape_hash:    n.shape_hash
			turn_count:    n.turn_count
			pinned:        n.ref_count > 0
			last_access:   n.last_access
		}
		existing[nidx] = true
	}
}

fn (rt &RadixTree) has_portfolio_demand() bool {
	for entry in rt.portfolio.entries {
		if entry.demand_mask != 0 {
			return true
		}
	}
	for i := 1; i < rt.nodes.len; i++ {
		if rt.nodes[i].alive && rt.nodes[i].shape_hash != 0 && rt.nodes[i].turn_count >= 2 {
			return true
		}
	}
	return false
}

fn (rt &RadixTree) portfolio_bytes_per_page() u64 {
	if rt.tier_pt != unsafe { nil } {
		b := rt.tier_pt.mixed_precision_page_bytes()
		if b > 0 {
			return b
		}
	}
	return u64(262144)
}

// tag_node_request_shape records the FNV-1a system/tool request-shape hash and
// conversation turn count on a RadixTree node, and updates exponential-ladder
// message-boundary tap planning when boundaries are supplied.
fn (mut rt RadixTree) tag_node_request_shape(node_idx int, system_tokens []u32, tool_schema_tokens []u32, turn_count int, msg_boundaries []int) u64 {
	shape := codecs.compute_request_shape_hash(system_tokens, tool_schema_tokens)
	if node_idx > 0 && node_idx < rt.nodes.len && rt.nodes[node_idx].alive {
		rt.nodes[node_idx].shape_hash = shape
		rt.nodes[node_idx].turn_count = turn_count
	}
	if msg_boundaries.len > 0 {
		rt.planned_taps = codecs.plan_message_boundary_taps(msg_boundaries, 64, 16)
	}
	return shape
}

// evict_portfolio_with_checkpoints evicts VRAM leaf pages using the 64-request
// demand-bitmask portfolio evaluator and request-shape auxiliary gating,
// delegating physical removal to the canonical evict_node_vram_with_checkpoints.
fn (mut rt RadixTree) evict_portfolio_with_checkpoints(need_pages int, incoming_shape_hash u64, incoming_prompt_tokens int, bytes_per_page u64) ([]int, []int) {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		mut a := rt.lookup_tenant_arena_synced() or { return []int{}, []int{} }
		return a.evict_portfolio_with_checkpoints(need_pages, incoming_shape_hash,
			incoming_prompt_tokens, bytes_per_page)
	}
	if need_pages <= 0 || rt.total_pages <= 0 {
		return []int{}, []int{}
	}
	scoped, active_slot := rt.active_tenant_slot_key()
	if scoped && (active_slot.len == 0 || (rt.tenant_node_counts[active_slot] or { 0 }) <= 0) {
		return []int{}, []int{}
	}
	bpp := if bytes_per_page > 0 { bytes_per_page } else { u64(262144) }
	mut prev_masks := map[int]u64{}
	for entry in rt.portfolio.entries {
		prev_masks[entry.id] = entry.demand_mask
	}
	mut evicted := []int{cap: need_pages}
	mut evicted_ckpts := []int{}
	mut candidates := []codecs.PortfolioEntry{}
	for evicted.len < need_pages {
		candidates.clear()
		for i := 1; i < rt.nodes.len; i++ {
			if scoped && (rt.node_tenant_slots[i] or { '' }) != active_slot {
				continue
			}
			n := rt.nodes[i]
			if !n.alive || n.page_id < 0 || n.vram_child_count > 0 {
				continue
			}
			if !rt.is_node_fence_retired(i) {
				continue
			}
			toks := if n.tokens.len > 0 { n.tokens.len } else { 1 }
			pages := if n.size_pages > 0 { n.size_pages } else { 1 }
			candidates << codecs.PortfolioEntry{
				id:            i
				prefix_tokens: toks
				kv_bytes:      u64(pages) * bpp
				shape_hash:    n.shape_hash
				turn_count:    n.turn_count
				demand_mask:   prev_masks[i] or { u64(0) }
				pinned:        n.ref_count > 0
				last_access:   n.last_access
			}
		}
		if candidates.len == 0 {
			break
		}
		eval := codecs.KvPortfolioEvaluator{
			cost_model:    rt.portfolio.cost_model
			entries:       candidates
			next_req_slot: rt.portfolio.next_req_slot
			tick:          rt.portfolio.tick
		}
		victim_idx := eval.select_eviction_victim(incoming_shape_hash, incoming_prompt_tokens)
		if victim_idx <= 0 || victim_idx >= rt.nodes.len {
			break
		}
		rt.evict_node_vram_with_checkpoints(victim_idx, mut evicted, mut evicted_ckpts)
	}
	return evicted, evicted_ckpts
}

// ---- Offload-Aware GDSF Clock VRAM Eviction, Interior Compaction & Fence Retirement ----

pub struct GdsfEvictConfig {
pub:
	recompute_cost_ns   f64 = 100000.0 // High cost for VRAM-only unoffloaded pages
	ram_reload_cost_ns  f64 = 5000.0   // Low cost when already offloaded to host RAM
	disk_reload_cost_ns f64 = 25000.0  // Medium cost when persisted to NVMe/disk
}

pub struct GdsfEvictResult {
pub:
	victims        []RadixEvictVictim
	clock_after    f64
	skipped_fenced int
}

pub struct InteriorCompactionResult {
pub:
	compacted_nodes     int
	retained_milestones int
	skipped_fenced      int
}

pub fn (mut rt RadixTree) mark_node_offloaded_ram(node_idx int, phash u64) bool {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		mut a := rt.lookup_tenant_arena_synced() or { return false }
		return a.mark_node_offloaded_ram(node_idx, phash)
	}
	if node_idx <= 0 || node_idx >= rt.nodes.len || !rt.nodes[node_idx].alive {
		return false
	}
	rt.nodes[node_idx].offloaded_to_ram = true
	if phash != 0 {
		rt.nodes[node_idx].offloaded_phash = phash
	}
	return true
}

pub fn (mut rt RadixTree) set_node_fence_epoch(node_idx int, fence_epoch u64) bool {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		mut a := rt.lookup_tenant_arena_synced() or { return false }
		return a.set_node_fence_epoch(node_idx, fence_epoch)
	}
	if node_idx <= 0 || node_idx >= rt.nodes.len || !rt.nodes[node_idx].alive {
		return false
	}
	rt.nodes[node_idx].fence_epoch = fence_epoch
	return true
}

pub fn (mut rt RadixTree) advance_fence_epoch(completed_epoch u64) u64 {
	if completed_epoch > rt.completed_fence_epoch {
		rt.completed_fence_epoch = completed_epoch
	}
	if rt.tenant_isolation_mode2 {
		if rt.tenant_id.len > 0 {
			if mut a := rt.lookup_tenant_arena_synced() {
				return a.advance_fence_epoch(completed_epoch)
			}
			return rt.completed_fence_epoch
		}
		for _, mut a in rt.tenant_arenas {
			_ = a.advance_fence_epoch(completed_epoch)
		}
	}
	return rt.completed_fence_epoch
}

pub fn (rt &RadixTree) is_node_fence_retired(node_idx int) bool {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		return (rt.lookup_tenant_arena() or { return false }).is_node_fence_retired(node_idx)
	}
	if node_idx <= 0 || node_idx >= rt.nodes.len || !rt.nodes[node_idx].alive {
		return false
	}
	fe := rt.nodes[node_idx].fence_epoch
	return fe == 0 || fe <= rt.completed_fence_epoch
}

struct GdsfHeapEntry {
	node_idx int
	h_p      f64
	tick     u64
}

@[inline]
fn gdsf_heap_less(a GdsfHeapEntry, b GdsfHeapEntry) bool {
	if a.h_p != b.h_p {
		return a.h_p < b.h_p
	}
	if a.tick != b.tick {
		return a.tick < b.tick
	}
	return a.node_idx < b.node_idx
}

fn gdsf_heap_push(mut heap []GdsfHeapEntry, item GdsfHeapEntry) {
	heap << item
	mut idx := heap.len - 1
	for idx > 0 {
		parent := (idx - 1) / 2
		if !gdsf_heap_less(heap[idx], heap[parent]) {
			break
		}
		tmp := heap[parent]
		heap[parent] = heap[idx]
		heap[idx] = tmp
		idx = parent
	}
}

fn gdsf_heap_sift_down(mut heap []GdsfHeapEntry, start int) {
	n := heap.len
	mut idx := start
	for {
		left := idx * 2 + 1
		if left >= n {
			break
		}
		right := left + 1
		mut smallest := left
		if right < n && gdsf_heap_less(heap[right], heap[left]) {
			smallest = right
		}
		if !gdsf_heap_less(heap[smallest], heap[idx]) {
			break
		}
		tmp := heap[idx]
		heap[idx] = heap[smallest]
		heap[smallest] = tmp
		idx = smallest
	}
}

fn gdsf_heap_pop(mut heap []GdsfHeapEntry) GdsfHeapEntry {
	top := heap[0]
	last := heap.pop()
	if heap.len > 0 {
		heap[0] = last
		gdsf_heap_sift_down(mut heap, 0)
	}
	return top
}

@[inline]
fn gdsf_node_priority(n &RadixNode, cfg GdsfEvictConfig) f64 {
	cost_p := if n.offloaded_to_ram || n.offloaded_phash != 0 {
		cfg.ram_reload_cost_ns
	} else if n.disk_persisted {
		cfg.disk_reload_cost_ns
	} else {
		cfg.recompute_cost_ns
	}
	freq := u32(1) + n.access_count + n.reuse_hits
	size_p := if n.size_pages > 0 { n.size_pages } else { 1 }
	return codecs.compute_gdsf_priority(n.gdsf_base_l, freq, cost_p, size_p)
}

// evict_vram_gdsf evicts up to need_pages leaf VRAM nodes using offload-aware
// Greedy-Dual-Size-Frequency (GDSF) clock priority H_p = L + (freq * cost_p) / size_p
// using the persistent VRAM-leaf candidate set and vram_child_count.
pub fn (mut rt RadixTree) evict_vram_gdsf(need_pages int, cfg GdsfEvictConfig) GdsfEvictResult {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		mut a := rt.lookup_tenant_arena_synced() or {
			return GdsfEvictResult{
				victims:     []RadixEvictVictim{}
				clock_after: rt.gdsf_clock
			}
		}
		return a.evict_vram_gdsf(need_pages, cfg)
	}
	return rt.evict_vram_gdsf_core(need_pages, cfg, false)
}

fn (mut rt RadixTree) evict_vram_gdsf_core(need_pages int, cfg GdsfEvictConfig, keep_for_offload bool) GdsfEvictResult {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		mut a := rt.lookup_tenant_arena_synced() or {
			return GdsfEvictResult{
				victims:     []RadixEvictVictim{}
				clock_after: rt.gdsf_clock
			}
		}
		return a.evict_vram_gdsf_core(need_pages, cfg, keep_for_offload)
	}
	if need_pages <= 0 || rt.total_pages <= 0 {
		return GdsfEvictResult{
			victims:     []RadixEvictVictim{}
			clock_after: rt.gdsf_clock
		}
	}
	scoped, active_slot := rt.active_tenant_slot_key()
	if scoped && (active_slot.len == 0 || (rt.tenant_node_counts[active_slot] or { 0 }) <= 0) {
		return GdsfEvictResult{
			victims:     []RadixEvictVictim{}
			clock_after: rt.gdsf_clock
		}
	}
	if rt.seal_slot != unsafe { nil } {
		mut slot := unsafe { rt.seal_slot }
		if !slot.try_bump_generation() {
			return GdsfEvictResult{
				victims:     []RadixEvictVictim{}
				clock_after: rt.gdsf_clock
			}
		}
	}
	rt.ensure_lru_heap()
	n_nodes := rt.nodes.len
	mut heap := []GdsfHeapEntry{cap: rt.lru_heap.len}
	mut skipped_fenced := 0
	for entry in rt.lru_heap {
		i := entry.node_idx
		if i <= 0 || i >= n_nodes {
			continue
		}
		if scoped && (rt.node_tenant_slots[i] or { '' }) != active_slot {
			continue
		}
		n := rt.nodes[i]
		if !n.alive || n.page_id < 0 || n.ref_count > 0 || n.vram_child_count > 0 {
			continue
		}
		if !rt.is_node_fence_retired(i) {
			skipped_fenced++
			continue
		}
		heap << GdsfHeapEntry{
			node_idx: i
			h_p:      gdsf_node_priority(&n, cfg)
			tick:     n.last_access
		}
	}
	for i := (heap.len / 2) - 1; i >= 0; i-- {
		gdsf_heap_sift_down(mut heap, i)
	}
	mut victims := []RadixEvictVictim{cap: need_pages}
	for victims.len < need_pages && heap.len > 0 {
		top := gdsf_heap_pop(mut heap)
		best_idx := top.node_idx
		best_h := top.h_p
		if best_h > rt.gdsf_clock {
			rt.gdsf_clock = best_h
		}
		pid := rt.nodes[best_idx].page_id
		bh := rt.nodes[best_idx].block_hash
		ckpt_id := rt.nodes[best_idx].gdn_checkpoint_id
		parent_idx := rt.nodes[best_idx].parent
		is_multi_block := rt.nodes[best_idx].compacted_page_ids.len > 0 || rt.nodes[best_idx].size_pages > 1
		if !keep_for_offload || is_multi_block {
			rt.nodes[best_idx].gdn_checkpoint_id = -1
			rt.nodes[best_idx].photon_coarse_len = 0
		}
		for cpid in rt.nodes[best_idx].compacted_page_ids {
			if cpid >= 0 {
				victims << RadixEvictVictim{
					node_idx:          best_idx
					page_id:           cpid
					block_hash:        bh
					gdn_checkpoint_id: -1
				}
				if rt.total_pages > 0 {
					rt.total_pages--
				}
			}
		}
		rt.nodes[best_idx].compacted_page_ids = []int{}
		dropped_comp_ph := rt.nodes[best_idx].compacted_offloaded_phashes
		rt.nodes[best_idx].compacted_offloaded_phashes = []u64{}
		if rt.tier_pt != unsafe { nil } {
			for cph in dropped_comp_ph {
				unsafe {
					rt.tier_pt.notify_offloaded_evicted(cph)
				}
			}
		}
		victims << RadixEvictVictim{
			node_idx:          best_idx
			page_id:           pid
			block_hash:        bh
			gdn_checkpoint_id: ckpt_id
		}
		rt.nodes[best_idx].page_id = -1
		if is_multi_block {
			// Never collapse a multi-block compacted node onto a single offloaded_phash.
			rt.nodes[best_idx].offloaded_phash = 0
			rt.nodes[best_idx].offloaded_to_ram = false
		} else if rt.nodes[best_idx].offloaded_phash == 0 && rt.nodes[best_idx].offloaded_to_ram {
			rt.nodes[best_idx].offloaded_phash = if bh != 0 { bh } else { u64(1) }
		}
		if rt.total_pages > 0 {
			rt.total_pages--
		}
		rt.gdsf_evictions++
		rt.on_node_vram_removed(best_idx)
		if !keep_for_offload && !rt.nodes[best_idx].offloaded_to_ram
			&& rt.nodes[best_idx].offloaded_phash == 0 && rt.nodes[best_idx].children.len == 0 {
			if parent_idx >= 0 && parent_idx < n_nodes {
				rt.nodes[parent_idx].children.delete(bh)
			}
			rt.nodes[best_idx].alive = false
			rt.nodes[best_idx].chained_hash = 0
			rt.nodes[best_idx].tokens = []u32{}
			rt.nodes[best_idx].keys_u64 = []u64{}
			rt.nodes[best_idx].access_count = 0
			rt.nodes[best_idx].reuse_hits = 0
			rt.nodes[best_idx].disk_persisted = false
			rt.nodes[best_idx].vram_child_count = 0
			rt.remove_portfolio_entry(best_idx)
			rt.on_tenant_node_freed(best_idx)
			rt.free_nodes << best_idx
			rt.prune_empty_interior_ancestors(parent_idx)
		}
		if parent_idx > 0 && parent_idx < n_nodes && rt.nodes[parent_idx].vram_child_count == 0 {
			pn := rt.nodes[parent_idx]
			if pn.alive && pn.page_id >= 0 && pn.ref_count <= 0 {
				if !rt.is_node_fence_retired(parent_idx) {
					skipped_fenced++
				} else {
					gdsf_heap_push(mut heap, GdsfHeapEntry{
						node_idx: parent_idx
						h_p:      gdsf_node_priority(&pn, cfg)
						tick:     pn.last_access
					})
				}
			}
		}
	}
	return GdsfEvictResult{
		victims:        victims
		clock_after:    rt.gdsf_clock
		skipped_fenced: skipped_fenced
	}
}

// compact_interior_checkpoints compresses redundant single-child unpinned interior
// nodes into their sole child while keeping checkpoint milestones (gdn_checkpoint_id >= 0),
// branch points (children.len > 1), pinned nodes (ref_count > 0), and fence-active nodes
// intact so prefix sharing never fragments and prefix lookup remains exact.
pub fn (mut rt RadixTree) compact_interior_checkpoints() InteriorCompactionResult {
	if rt.tenant_isolation_mode2 && rt.tenant_id.len > 0 {
		mut a := rt.lookup_tenant_arena_synced() or { return InteriorCompactionResult{} }
		return a.compact_interior_checkpoints()
	}
	scoped, active_slot := rt.active_tenant_slot_key()
	if scoped && (active_slot.len == 0 || (rt.tenant_node_counts[active_slot] or { 0 }) <= 0) {
		return InteriorCompactionResult{}
	}
	mut compacted := 0
	mut retained_milestones := 0
	mut skipped_fenced := 0
	mut changed := true
	for changed {
		changed = false
		for i := 1; i < rt.nodes.len; i++ {
			if scoped && (rt.node_tenant_slots[i] or { '' }) != active_slot {
				continue
			}
			if !rt.nodes[i].alive {
				continue
			}
			if rt.nodes[i].children.len != 1 {
				continue
			}
			if rt.nodes[i].gdn_checkpoint_id >= 0 || rt.should_preserve_tap_node(i) {
				continue
			}
			if rt.nodes[i].ref_count > 0 {
				continue
			}
			if rt.nodes[i].offloaded_to_ram || rt.nodes[i].offloaded_phash != 0 {
				continue
			}
			if !rt.is_node_fence_retired(i) {
				skipped_fenced++
				continue
			}
			mut only_child := -1
			for _, cidx in rt.nodes[i].children {
				only_child = cidx
				break
			}
			if only_child <= 0 || only_child >= rt.nodes.len || !rt.nodes[only_child].alive {
				continue
			}
			if rt.nodes[only_child].offloaded_to_ram || rt.nodes[only_child].offloaded_phash != 0 {
				continue
			}
			if !rt.is_node_fence_retired(only_child) {
				skipped_fenced++
				continue
			}
			parent_idx := rt.nodes[i].parent
			if parent_idx < 0 || parent_idx >= rt.nodes.len || !rt.nodes[parent_idx].alive {
				continue
			}
			i_has_keys := rt.nodes[i].keys_u64.len > 0
			c_has_keys := rt.nodes[only_child].keys_u64.len > 0
			if (i_has_keys || c_has_keys)
				&& (rt.nodes[i].keys_u64.len != rt.nodes[i].tokens.len
					|| rt.nodes[only_child].keys_u64.len != rt.nodes[only_child].tokens.len) {
				continue
			}
			mut merged_tokens := []u32{cap: rt.nodes[i].tokens.len + rt.nodes[only_child].tokens.len}
			merged_tokens << rt.nodes[i].tokens
			merged_tokens << rt.nodes[only_child].tokens
			mut merged_keys := []u64{}
			if i_has_keys && c_has_keys {
				merged_keys = []u64{cap: rt.nodes[i].keys_u64.len + rt.nodes[only_child].keys_u64.len}
				merged_keys << rt.nodes[i].keys_u64
				merged_keys << rt.nodes[only_child].keys_u64
			}
			mut merged_pids := []int{cap: rt.nodes[i].compacted_page_ids.len + 1 + rt.nodes[only_child].compacted_page_ids.len}
			merged_pids << rt.nodes[i].compacted_page_ids
			merged_pids << rt.nodes[i].page_id
			merged_pids << rt.nodes[only_child].compacted_page_ids
			mut merged_phashes := []u64{cap: rt.nodes[i].compacted_offloaded_phashes.len + 1 + rt.nodes[only_child].compacted_offloaded_phashes.len}
			for ci := 0; ci < rt.nodes[i].compacted_page_ids.len; ci++ {
				merged_phashes << if ci < rt.nodes[i].compacted_offloaded_phashes.len {
					rt.nodes[i].compacted_offloaded_phashes[ci]
				} else {
					u64(0)
				}
			}
			merged_phashes << rt.nodes[i].offloaded_phash
			for ci := 0; ci < rt.nodes[only_child].compacted_page_ids.len; ci++ {
				merged_phashes << if ci < rt.nodes[only_child].compacted_offloaded_phashes.len {
					rt.nodes[only_child].compacted_offloaded_phashes[ci]
				} else {
					u64(0)
				}
			}
			old_i_vram := rt.nodes[i].page_id >= 0
			old_c_vram := rt.nodes[only_child].page_id >= 0
			rt.nodes[only_child].tokens = merged_tokens
			rt.nodes[only_child].keys_u64 = merged_keys
			rt.nodes[only_child].compacted_page_ids = merged_pids
			rt.nodes[only_child].compacted_offloaded_phashes = merged_phashes
			rt.nodes[only_child].block_hash = rt.nodes[i].block_hash
			rt.nodes[only_child].parent = parent_idx
			rt.nodes[only_child].size_pages += if rt.nodes[i].size_pages > 0 {
				rt.nodes[i].size_pages
			} else {
				1
			}
			rt.nodes[parent_idx].children[rt.nodes[i].block_hash] = only_child
			if parent_idx > 0 {
				if old_c_vram && !old_i_vram {
					rt.nodes[parent_idx].vram_child_count++
				} else if old_i_vram && !old_c_vram && rt.nodes[parent_idx].vram_child_count > 0 {
					rt.nodes[parent_idx].vram_child_count--
				}
			}
			rt.nodes[i].alive = false
			rt.nodes[i].children = map[u64]int{}
			rt.nodes[i].tokens = []u32{}
			rt.nodes[i].keys_u64 = []u64{}
			rt.nodes[i].compacted_page_ids = []int{}
			rt.nodes[i].compacted_offloaded_phashes = []u64{}
			rt.nodes[i].page_id = -1
			rt.nodes[i].offloaded_phash = 0
			rt.nodes[i].offloaded_to_ram = false
			rt.nodes[i].fence_epoch = 0
			rt.nodes[i].gdn_checkpoint_id = -1
			rt.nodes[i].photon_coarse_len = 0
			rt.nodes[i].size_pages = 1
			rt.nodes[i].vram_child_count = 0
			if rt.lru_heap_ready {
				rt.lru_heap_remove(i)
			}
			rt.remove_portfolio_entry(i)
			rt.on_tenant_node_freed(i)
			rt.free_nodes << i
			rt.compacted_interior_nodes++
			compacted++
			changed = true
			break
		}
	}
	if compacted > 0 && rt.lru_heap_ready {
		rt.rebuild_lru_heap()
	}
	for i := 1; i < rt.nodes.len; i++ {
		if rt.nodes[i].alive && rt.nodes[i].gdn_checkpoint_id >= 0 {
			retained_milestones++
		}
	}
	return InteriorCompactionResult{
		compacted_nodes:     compacted
		retained_milestones: retained_milestones
		skipped_fenced:      skipped_fenced
	}
}

// ---- D7-13: Deterministic Greedy ResponseCache (O(1) lookup for identical (prompt, params)) ----
// Note: Callers must pass all output-affecting fields including grammar_hash and penalties.
// Not auto-populated by Scheduler until grammar_hash is carried on SubmitReq/Job.

pub type GreedyResponseParams = contracts.GreedyResponseParams

@[inline]
fn f32_hash_bits(v f32) u64 {
	if v == 0.0 {
		return u64(0)
	}
	return u64(math.f32_bits(v))
}

pub const response_cache_max_bytes = u64(32) * 1024 * 1024

pub type ResponseCacheEntry = contracts.ResponseCacheEntry

@[inline]
fn response_cache_entry_bytes(entry &ResponseCacheEntry) u64 {
	return u64(entry.prompt_tokens.len) * 4 + u64(entry.output_tokens.len) * 4 +
		u64(entry.finish_reason.len)
}

pub struct ResponseCache {
pub:
	capacity int = 256
pub mut:
	entries     map[u64]ResponseCacheEntry
	order       []u64
	total_bytes u64
	tick        u64
	hits        u64
	misses      u64
	bypass      u64
}

pub fn new_response_cache(capacity int) ResponseCache {
	return ResponseCache{
		capacity: if capacity > 0 { capacity } else { 256 }
		entries:  map[u64]ResponseCacheEntry{}
		order:    []u64{}
	}
}

pub fn (mut c ResponseCache) clear() int {
	evicted := c.entries.len
	c.entries = map[u64]ResponseCacheEntry{}
	c.order = []u64{}
	c.total_bytes = 0
	c.tick = 0
	return evicted
}

pub fn is_deterministic_greedy(params GreedyResponseParams) bool {
	return params.temperature <= 0.0
}

pub fn response_cache_key(prompt_tokens []u32, params GreedyResponseParams) (u64, u64) {
	mut h0 := u64(0xcbf29ce484222325) ^ params.model_fp_hash
	mut h1 := u64(0x9e3779b97f4a7c15) ^ params.grammar_hash
	think_bit := if params.enable_thinking { u64(1) } else { u64(0) }
	passes := if params.loop_passes > 0 { u64(params.loop_passes) } else { u64(1) }
	h0 = codecs.splitmix64(h0 ^ u64(params.max_tokens) ^ (u64(params.top_k) << 32) ^ (think_bit << 63))
	h1 = codecs.splitmix64(h1 ^ u64(params.seed) ^ params.stop_words_hash ^ (passes * 0xbf58476d1ce4e5b9))
	// Include all sampling and penalty parameters that can alter greedy output selection.
	h0 = codecs.splitmix64(h0 ^ f32_hash_bits(params.top_p) ^ (f32_hash_bits(params.min_p) << 32))
	h1 = codecs.splitmix64(h1 ^ f32_hash_bits(params.rep_penalty) ^ (f32_hash_bits(params.freq_penalty) << 32))
	h0 = codecs.splitmix64(h0 ^ f32_hash_bits(params.pres_penalty) ^ 0x94d049bb133111eb)
	for tok in prompt_tokens {
		h0 = codecs.splitmix64(h0 ^ u64(tok) ^ 0x517cc1b727220a95)
		h1 = codecs.splitmix64(h1 ^ (u64(tok) * 0xbf58476d1ce4e5b9) ^ h0)
	}
	return h0, h1
}

pub fn (mut c ResponseCache) get(prompt_tokens []u32, params &GreedyResponseParams) ?ResponseCacheEntry {
	if !is_deterministic_greedy(*params) {
		c.bypass++
		return none
	}
	khi, klo := response_cache_key(prompt_tokens, *params)
	entry := c.entries[khi] or {
		c.misses++
		return none
	}
	// Exact collision guard: verify both 128-bit digest halves and exact prompt token sequence.
	if entry.key_lo != klo || entry.prompt_tokens.len != prompt_tokens.len {
		c.misses++
		return none
	}
	for i := 0; i < prompt_tokens.len; i++ {
		if entry.prompt_tokens[i] != prompt_tokens[i] {
			c.misses++
			return none
		}
	}
	for idx := 0; idx < c.order.len; idx++ {
		if c.order[idx] == khi {
			c.order.delete(idx)
			c.order << khi
			break
		}
	}
	c.hits++
	return entry
}

pub fn (mut c ResponseCache) put(prompt_tokens []u32, params &GreedyResponseParams, output_tokens []u32, finish_reason string) bool {
	if !is_deterministic_greedy(*params) || prompt_tokens.len == 0 {
		c.bypass++
		return false
	}
	new_bytes := u64(prompt_tokens.len) * 4 + u64(output_tokens.len) * 4 +
		u64(finish_reason.len)
	if new_bytes > response_cache_max_bytes {
		c.bypass++
		return false
	}
	if c.entries.len == 0 {
		c.total_bytes = 0
	}
	khi, klo := response_cache_key(prompt_tokens, *params)
	mut old_bytes := u64(0)
	replacing := khi in c.entries
	if replacing {
		old := c.entries[khi]
		old_bytes = response_cache_entry_bytes(&old)
	}
	if c.total_bytes >= old_bytes {
		c.total_bytes -= old_bytes
	} else {
		c.total_bytes = 0
	}
	if replacing {
		for idx := 0; idx < c.order.len; idx++ {
			if c.order[idx] == khi {
				c.order.delete(idx)
				break
			}
		}
	}
	for c.order.len > 0 && ((!replacing && c.entries.len >= c.capacity)
		|| c.total_bytes > response_cache_max_bytes - new_bytes) {
		oldest := c.order[0]
		c.order.delete(0)
		if ev := c.entries[oldest] {
			eb := response_cache_entry_bytes(&ev)
			if c.total_bytes >= eb {
				c.total_bytes -= eb
			} else {
				c.total_bytes = 0
			}
			c.entries.delete(oldest)
		}
	}
	c.tick++
	c.order << khi
	c.entries[khi] = contracts.ResponseCacheEntry{
		key_hi:        khi
		key_lo:        klo
		prompt_tokens: prompt_tokens.clone()
		output_tokens: output_tokens.clone()
		finish_reason: finish_reason
		inserted_tick: c.tick
	}
	c.total_bytes += new_bytes
	return true
}
