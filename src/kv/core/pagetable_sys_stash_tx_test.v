// Focused regression proofs for kv PageTable review fixes and H462 Beancounters:
// transactional stash_pinned_sys same-key replacement, close_pools closing
// vmm_tx_pools cleanly, finalize_host_h2d_restore, and O(1) 1/2^shift
// FractionalPageLedger zero-drift conservation across multi-tenant share/unshare.
module core

import kv.alloc
import kv.codecs
import math

fn test_stash_pinned_sys_transactional_same_key_replacement() {
	mut pt := new_page_table(16, 4, false, false)
	p0 := pt.alloc_page(false) or { panic(err) }
	p1 := pt.alloc_page(false) or { panic(err) }
	p2 := pt.alloc_page(false) or { panic(err) }

	// Initial stash pins [p0, p1]. Drop caller's allocation ref so stash holds
	// the ONLY reference (ref_count == 1) on p0 and p1.
	_ = pt.stash_pinned_sys('sys_main', [p0, p1], [u32(1), 2, 3, 4], 0) or { panic(err) }
	pt.free_page(p0)
	pt.free_page(p1)
	assert pt.pages[p0].state != .free_page && pt.pages[p0].ref_count == 1
	assert pt.pages[p1].state != .free_page && pt.pages[p1].ref_count == 1

	// Failed replacement (invalid page id 999) MUST leave old entry untouched.
	if _ := pt.stash_pinned_sys('sys_main', [p0, 999], [u32(1), 2], 0) {
		assert false, 'expected error for invalid page id'
	}
	assert pt.pages[p0].state != .free_page && pt.pages[p0].ref_count == 1
	assert pt.pages[p1].state != .free_page && pt.pages[p1].ref_count == 1
	old_e := pt.get_pinned_sys('sys_main') or {
		assert false, 'old entry destroyed on failed replacement'
		return
	}
	assert old_e.page_ids == [p0, p1]

	// Valid same-key replacement [p0, p2]: p0 is reused (must NOT be freed onto
	// free_list), p2 is newly pinned, p1 (old_only) is released and freed.
	free_before := pt.vram_free_count()
	_ = pt.stash_pinned_sys('sys_main', [p0, p2], [u32(5), 6, 7, 8], 0) or { panic(err) }
	assert pt.pages[p0].state != .free_page && pt.pages[p0].ref_count == 1
	assert pt.is_page_pinned_sys(p0)
	assert pt.pages[p0].page_id !in pt.free_list
	assert pt.pages[p1].state == .free_page && pt.pages[p1].ref_count == 0
	assert !pt.is_page_pinned_sys(p1)
	assert pt.pages[p2].state != .free_page && pt.pages[p2].ref_count == 2
	assert pt.is_page_pinned_sys(p2)
	assert pt.vram_free_count() == free_before + 1
}

fn test_stash_pinned_sys_evicts_single_other_entry_on_capacity() {
	mut pt := new_page_table(max_pinned_sys_pages + 16, 4, false, false)
	mut first := []int{cap: max_pinned_sys_pages}
	for _ in 0 .. max_pinned_sys_pages {
		first << pt.alloc_page(false) or { panic(err) }
	}
	_ = pt.stash_pinned_sys('only_other', first, [u32(1)], 0) or { panic(err) }
	assert pt.pinned_sys_count() == 1

	p_new := pt.alloc_page(false) or { panic(err) }
	// With sys_stash.len == 1, adding a new key must evict 'only_other' down to 0
	// other entries so the new key fits within max_pinned_sys_pages.
	_ = pt.stash_pinned_sys('fresh_key', [p_new], [u32(2)], 0) or {
		assert false, 'expected eviction of single other entry: ${err}'
		return
	}
	assert pt.get_pinned_sys('only_other') == none
	assert pt.get_pinned_sys('fresh_key') != none
	assert pt.pinned_sys_count() == 1
}

fn test_close_pools_clears_vmm_tx_pools() {
	mut pt := new_page_table(8, 4, false, false)
	pt.vmm_num_kv_layers = 2
	pt.vmm_num_kv_heads = 2
	pt.vmm_head_dim = 64
	pt.ensure_vmm_tx_pools() or { panic(err) }
	assert pt.vmm_tx_pools.len == 2
	pt.close_pools()
	assert pt.vmm_tx_pools.len == 0
	assert pt.vmm_tx_layers == 0
}

fn test_finalize_host_h2d_restore_removes_host_and_ram_tiers() {
	mut pt := new_page_table(8, 4, true, false)
	pid := pt.alloc_page(false) or { panic(err) }
	phash := u64(0x1234abcd5678ef01)
	pt.host_kv_pool.put_page(phash, 0, [u8(1), 2, 3, 4]) or { panic(err) }
	pt.ram_pages[phash] = ArchivedPage{
		data:      [u8(1), 2, 3, 4]
		was_sink:  true
		tok_count: 3
	}
	assert pt.host_kv_pool.has_page(phash, 0)
	assert phash in pt.ram_pages
	pt.finalize_host_h2d_restore(phash, pid, false)
	assert !pt.host_kv_pool.has_page(phash, 0)
	assert phash !in pt.ram_pages
	assert pt.pages[pid].tok_count == 3
	assert pt.pages[pid].state == .fp16_sink
}

fn test_sync_vmm_tx_pools_and_reclaim_zero_slab_guards() {
	mut pt := new_page_table(8, 4, false, false)
	pt.vmm_num_kv_layers = 1
	pt.vmm_num_kv_heads = 2
	pt.vmm_head_dim = 64
	pt.ensure_vmm_tx_pools() or { panic(err) }
	defer {
		pt.close_pools()
	}

	// Kills pagetable.v:655 (slab_bytes == 0 -> false): when slab_bytes == 0,
	// reclaim_free_vmm_slabs must return 0 before running sync_vmm_tx_pools().
	pt.vmm_pool = alloc.ElasticVmmPool{
		slab_bytes: 0
	}
	pt.vmm_tx_pools[0].reserved_page_ids = [0]
	pt.vmm_tx_pools[0].reserved_set[0] = true
	assert pt.reclaim_free_vmm_slabs() == 0
	assert pt.vmm_tx_pools[0].reserved_page_ids.len == 1

	// Kills pagetable.v:554 (transaction_failed || quarantined -> &&):
	// either condition alone must fail sync_vmm_tx_pools().
	pt.vmm_tx_pools[0].transaction_failed = true
	pt.vmm_tx_pools[0].quarantined_page_ids = map[int]bool{}
	if _ := pt.sync_vmm_tx_pools() {
		assert false, 'sync_vmm_tx_pools must fail when transaction_failed is latched'
	}
	pt.vmm_tx_pools[0].transaction_failed = false
	pt.vmm_tx_pools[0].quarantined_page_ids = {
		0: true
	}
	if _ := pt.sync_vmm_tx_pools() {
		assert false, 'sync_vmm_tx_pools must fail when quarantined_page_ids is non-empty'
	}
}

fn test_fractional_page_ledger_dyadic_split_and_exact_conservation() {
	if _ := new_fractional_page_ledger(31) {
		assert false, 'shift > 30 must fail closed'
	}
	mut l := new_fractional_page_ledger(16) or { panic(err) }
	q := u64(1) << 16
	assert l.is_conserved()
	assert l.share(10, 1)
	assert !l.share(10, 1) // duplicate share is idempotent
	assert l.tenant_quanta(1) == q
	assert l.share(10, 2) // 1/2, 1/2
	assert l.tenant_quanta(1) == q / 2 && l.tenant_quanta(2) == q / 2
	assert l.share(10, 3) // donor=t1 -> 1/4, 1/2, 1/4
	assert l.share(10, 4) // donor=t2 -> 1/4, 1/4, 1/4, 1/4
	assert l.tenant_quanta(1) == q / 4 && l.tenant_quanta(2) == q / 4
	assert l.tenant_quanta(3) == q / 4 && l.tenant_quanta(4) == q / 4
	assert l.is_conserved()

	// Exact byte conversion (65536B page and large overflow-prone page_bytes).
	assert l.tenant_bytes(1, 65536) == 16384
	assert l.tenant_bytes(1, u64(1) << 50) == (u64(1) << 48)
	assert !l.unshare(10, 999) // non-holder no-op

	// Multi-tenant stress across 16 pages x 24 tenants with interleaved share/unshare.
	mut s := new_fractional_page_ledger(12) or { panic(err) }
	pq := u64(1) << 12
	for pid := 0; pid < 16; pid++ {
		for t := u64(1); t <= 24; t++ {
			assert s.share(pid, t)
			assert s.is_conserved()
		}
		assert s.total_page_quanta == u64(pid + 1) * pq
	}
	for pid := 0; pid < 16; pid++ {
		for step := 0; step < 24; step++ {
			t := u64((pid * 7 + step * 5) % 24 + 1)
			assert s.unshare(pid, t)
			assert s.is_conserved()
			mut sum_t := u64(0)
			for _, v in s.tenant_totals {
				sum_t += v
			}
			assert sum_t == s.total_tenant_quanta
		}
	}
	assert s.total_page_quanta == 0
	assert s.total_tenant_quanta == 0
	assert s.tenant_totals.len == 0
	assert s.pages.len == 0

	// Shift=0 whole-page integer edge (donor=1 quantum cannot split below 1; still conserved).
	mut z := new_fractional_page_ledger(0) or { panic(err) }
	assert z.share(5, 1) && z.share(5, 2) && z.share(5, 3)
	assert z.is_conserved() && z.total_page_quanta == 1
	assert z.unshare(5, 1) && z.is_conserved() && z.total_page_quanta == 1
	assert z.unshare(5, 2) && z.unshare(5, 3)
	assert z.is_conserved() && z.total_page_quanta == 0 && z.tenant_totals.len == 0
}

fn test_pagetable_live_fractional_share_lifecycle_cow_fork_rewind_free() {
	mut pt := new_page_table(16, 4, false, false)
	pt.set_cow_snapshots(true)
	pt.append_tokens_kv(1, [u32(10), 11, 12, 13]) or { panic(err) }
	p_seq1 := pt.seq_pages[1].clone()
	assert p_seq1.len == 1
	assert pt.provenance.shares.is_conserved()
	assert pt.provenance.shares.tenant_quanta(1) == u64(1) << 16

	snap := pt.create_snapshot(p_seq1, 4, -1)
	_ = pt.fork_sequence(snap, 2) or { panic(err) }
	assert pt.provenance.shares.is_conserved()
	assert pt.provenance.shares.tenant_quanta(1) == (u64(1) << 15)
	assert pt.provenance.shares.tenant_quanta(2) == (u64(1) << 15)

	// Rewind on seq 2 triggers CoW tail split: seq 1 regains full share of original page,
	// seq 2 holds full share of its newly split page.
	_ = pt.rewind(2, 1) or { panic(err) }
	assert pt.provenance.shares.is_conserved()
	assert pt.provenance.shares.tenant_quanta(1) == u64(1) << 16
	assert pt.provenance.shares.tenant_quanta(2) == u64(1) << 16

	// Freeing seq 1 while snapshot still holds p0 transfers attribution to
	// fractional_snapshot_owner_key so reusing seq 1 does not mix shares.
	pt.free_sequence(2)
	assert pt.provenance.shares.is_conserved()
	assert pt.provenance.shares.pages.len == 1
	pt.free_sequence(1)
	assert pt.provenance.shares.is_conserved()
	assert pt.provenance.shares.pages.len == 1 // snapshot still pins p0
	assert pt.provenance.shares.tenant_quanta(1) == 0
	assert pt.provenance.shares.tenant_quanta(fractional_snapshot_owner_key) == u64(1) << 16
	pt.append_tokens_kv(1, [u32(20), 21, 22, 23]) or { panic(err) }
	assert pt.provenance.shares.is_conserved()
	assert pt.provenance.shares.tenant_quanta(1) == u64(1) << 16
	assert pt.provenance.shares.tenant_quanta(fractional_snapshot_owner_key) == u64(1) << 16
	pt.free_sequence(1)
	pt.release_snapshot(snap)
	assert pt.provenance.shares.is_conserved()
	assert pt.provenance.shares.total_page_quanta == 0
	assert pt.provenance.shares.total_tenant_quanta == 0
	assert pt.provenance.shares.pages.len == 0
	assert pt.provenance.shares.tenant_totals.len == 0

	// attach_prefix_pages replacement (displacing p_a) and rewind drop must NOT panic
	// on reset_page_to_free's !live_seq_ref assertion; duplicate pids fail closed.
	p_a := pt.alloc_page(false) or { panic(err) }
	p_b := pt.alloc_page(false) or { panic(err) }
	if _ := pt.attach_prefix_pages(3, [p_a, p_a], 8) {
		assert false, 'duplicate pids must fail closed in attach_prefix_pages'
	}
	pt.attach_prefix_pages(3, [p_a], 4) or { panic(err) }
	pt.free_page(p_a) // seq 3 now holds sole ref on p_a
	pt.attach_prefix_pages(3, [p_b], 4) or { panic(err) }
	pt.free_page(p_b)
	assert pt.pages[p_a].state == .free_page
	pt.free_sequence(3)
	assert pt.pages[p_b].state == .free_page
	pt.append_tokens_kv(4, [u32(1), 2, 3, 4, 5, 6, 7, 8]) or { panic(err) }
	_ = pt.rewind(4, 4) or { panic(err) }
	assert pt.provenance.shares.is_conserved()
	pt.free_sequence(4)

	// Negative seq_id fails closed in attach_prefix_pages and fork_sequence.
	p_tmp := pt.alloc_page(false) or { panic(err) }
	if _ := pt.attach_prefix_pages(-1, [p_tmp], 4) {
		assert false, 'negative seq_id must fail in attach_prefix_pages'
	}
	snap_neg := pt.create_snapshot([p_tmp], 4, -1)
	if _ := pt.fork_sequence(snap_neg, -2) {
		assert false, 'negative new_seq_id must fail in fork_sequence'
	}
	pt.release_snapshot(snap_neg)
	pt.free_page(p_tmp)

	// Kills release_snapshot owner guard (!pt.is_page_owned_by_active_seq(pid)):
	// when ref_count reaches 0 while owner_count > 0, release_snapshot must keep page live.
	p_own := pt.alloc_page(false) or { panic(err) }
	pt.attach_prefix_pages(5, [p_own], 4) or { panic(err) }
	snap_own := pt.create_snapshot([p_own], 4, -1)
	pt.free_page(p_own)
	pt.pages[p_own].ref_count = 1
	pt.release_snapshot(snap_own)
	assert pt.pages[p_own].state != .free_page && pt.pages[p_own].owner_count == 1
	// free_page must likewise refuse to reset a page while owner_count > 0.
	pt.free_page(p_own)
	assert pt.pages[p_own].state != .free_page && pt.pages[p_own].owner_count == 1
	pt.free_sequence(5)
	assert pt.pages[p_own].state == .free_page
}

fn test_fractional_ledger_invalid_shift_and_append_tx_rollback() {
	// Struct-literal shift > 30 must fail closed everywhere without shift UB.
	mut bad := FractionalPageLedger{
		shift:         64
		initialized:   true
		pages:         map[int]PageShareRecord{}
		tenant_totals: map[u64]u64{}
	}
	assert !bad.is_conserved()
	assert !bad.share(1, 1)
	assert !bad.unshare(1, 1)
	bad.drop_page(1)
	assert bad.tenant_bytes(1, 4096) == 0

	// Direct drop_page coverage: missing pid no-op and multi-owner pid full retirement.
	mut dl := new_fractional_page_ledger(16) or { panic(err) }
	dl.drop_page(999)
	assert dl.is_conserved() && dl.pages.len == 0
	assert dl.share(7, 10) && dl.share(7, 20) && dl.share(7, 30)
	assert dl.share(8, 10)
	assert dl.is_conserved() && dl.pages.len == 2
	dl.drop_page(7)
	assert dl.is_conserved()
	assert dl.pages.len == 1
	assert dl.tenant_quanta(20) == 0 && dl.tenant_quanta(30) == 0
	assert dl.tenant_quanta(10) == u64(1) << 16
	assert dl.total_page_quanta == u64(1) << 16
	assert dl.total_tenant_quanta == u64(1) << 16
	dl.drop_page(8)
	assert dl.is_conserved() && dl.pages.len == 0 && dl.tenant_totals.len == 0

	// Saturating tenant_bytes prevents wrap past max_u64.
	mut hi := new_fractional_page_ledger(16) or { panic(err) }
	assert hi.share(1, 1) && hi.share(2, 1)
	assert hi.tenant_bytes(1, u64(0xffffffffffffffff)) == u64(0xffffffffffffffff)

	// Transactional append_tokens_kv rollback when host_kv_pool.put_page fails.
	mut pt := new_page_table(16, 4, false, false)
	pt.append_tokens_kv(1, [u32(1), 2, 3, 4]) or { panic(err) }
	p0 := pt.seq_pages[1][0]
	free_before := pt.vram_free_count()
	q_before := pt.provenance.shares.tenant_quanta(1)
	owner_before := pt.pages[p0].owner_count
	pt.host_kv_pool = alloc.new_host_kv_stream_pool(1, 1)
	if _ := pt.append_tokens_kv(1, [u32(5), 6, 7, 8]) {
		assert false, 'expected host_kv_pool.put_page failure'
	}
	assert pt.seq_pages[1] == [p0]
	assert pt.seq_lens[1] == 4
	assert pt.pages[p0].owner_count == owner_before
	assert pt.provenance.shares.tenant_quanta(1) == q_before
	assert pt.provenance.shares.is_conserved()
	assert pt.vram_free_count() == free_before

	// Multi-page partial offload rollback: page 0 (16B) succeeds in host_kv_pool (cap=16B),
	// then page 1 (20B > 16B) fails -> page 0 must be removed from host_kv_pool and tick restored.
	mut pt2 := new_page_table(16, 6, false, false)
	p2_0 := pt2.alloc_page(true) or { panic(err) }
	p2_1 := pt2.alloc_page(false) or { panic(err) }
	pt2.pages[p2_0].tok_count = 6
	pt2.pages[p2_0].data = []u8{len: 16, init: u8(0x11)}
	pt2.pages[p2_1].tok_count = 6
	pt2.pages[p2_1].data = []u8{len: 20, init: u8(0x22)}
	pt2.attach_prefix_pages(1, [p2_0, p2_1], 12) or { panic(err) }
	pt2.free_page(p2_0)
	pt2.free_page(p2_1)
	tick_before := pt2.access_tick
	la_before := pt2.pages[p2_1].last_access
	free2_before := pt2.vram_free_count()
	pt2.host_kv_pool = alloc.HostKvStreamPool{
		resident_budget_pages: 1
		max_host_bytes:        16
		slab_bytes:            16
		slabs:                 []alloc.HostSlab{}
		pages:                 map[u64]alloc.HostPageEntry{}
		free_slots:            []alloc.HostKvSlabEntry{}
		extent_alloc:          alloc.new_extent_allocator()
		hot_tracker:           alloc.new_hot_slot_tracker(1)
	}
	defer {
		pt2.host_kv_pool.free_all()
	}
	if _ := pt2.append_tokens_kv(1, [u32(99)]) {
		assert false, 'expected multi-page host_kv_pool.put_page failure on 2nd offload'
	}
	assert !pt2.host_kv_pool.has_page(1, 0)
	assert !pt2.host_kv_pool.has_page(1, 1)
	assert pt2.host_kv_pool.puts == 1 // confirms offload #1 actually wrote before offload #2 failed!
	assert pt2.access_tick == tick_before
	assert pt2.pages[p2_1].last_access == la_before
	assert pt2.seq_pages[1] == [p2_0, p2_1]
	assert pt2.seq_lens[1] == 12
	assert pt2.vram_free_count() == free2_before
	assert pt2.provenance.shares.is_conserved()
}

fn test_mixed_precision_page_bytes_unit_boundary() {
	// Verify per_page == 1.0 boundary and full IEEE-754 truth table for finite_page_bytes.
	pt := PageTable{
		page_size:         1
		mixed_prec_policy: codecs.MixedPrecisionKvPolicy{
			num_layers:      1
			default_codec:   .polar_quant
			layer_overrides: {
				0: .polar_quant
			}
		}
		vmm_num_kv_layers: 1
		vmm_num_kv_heads:  1
		vmm_head_dim:      1
	}
	assert pt.mixed_precision_page_bytes() == u64(1)
	// vmm_num_kv_heads == 0 must fall back to default 4 heads, never 0 (kills > -> >= mutant).
	pt_zero_heads := PageTable{
		page_size:         1
		mixed_prec_policy: codecs.MixedPrecisionKvPolicy{
			num_layers:      1
			default_codec:   .polar_quant
			layer_overrides: {
				0: .polar_quant
			}
		}
		vmm_num_kv_layers: 1
		vmm_num_kv_heads:  0
		vmm_head_dim:      1
	}
	pt_four_heads := PageTable{
		...pt_zero_heads
		vmm_num_kv_heads: 4
	}
	got_zero_heads := pt_zero_heads.mixed_precision_page_bytes()
	assert got_zero_heads > 0
	assert got_zero_heads == pt_four_heads.mixed_precision_page_bytes()
	assert finite_page_bytes(math.nan()) == u64(0)
	assert finite_page_bytes(math.inf(1)) == u64(0)
	assert finite_page_bytes(math.inf(-1)) == u64(0)
	assert finite_page_bytes(-1.0) == u64(0)
	assert finite_page_bytes(0.0) == u64(0)
	assert finite_page_bytes(0.5) == u64(0)
	assert finite_page_bytes(1.0) == u64(1)
	assert finite_page_bytes(2.9) == u64(2)
	// vmm_tx_layer_budget with pages.len == 0 (total == 0) must use cap_bytes (kills pagetable.v:483 mutant).
	pt_empty := PageTable{
		page_size:         256
		kv_codec:          .fp16
		vmm_num_kv_layers: 2
		vmm_num_kv_heads:  4
		vmm_head_dim:      256
		vmm_pool:          alloc.ElasticVmmPool{
			max_slabs:  8
			slab_bytes: u64(2 * 1024 * 1024)
		}
	}
	assert pt_empty.vmm_tx_layer_budget(u64(1024 * 1024)) == u64(8 * 1024 * 1024)
}

fn test_pagetable_configure_host_kv_evicts_non_disk_and_resets_state() {
	mut pt := new_page_table(4, 16, false, false)
	pt.configure_host_kv(64, 4)
	defer {
		pt.close_pools()
	}
	ph_ram := u64(0xaaa111)
	ph_disk := u64(0xbbb222)
	payload := []u8{len: 2048, init: u8(0x33)}
	pt.store_offloaded_prefix_page(ph_ram, payload) or { panic(err) }
	pt.store_offloaded_prefix_page(ph_disk, payload) or { panic(err) }
	pt.disk_pages[ph_disk] = ArchivedPage{
		phash: ph_disk
		tier:  .disk
	}
	pt.pending_ram_demotions << ph_ram
	pt.host_kv_owners[ph_ram] = HostKvOwnerLoc{
		seq_id:   1
		page_idx: 0
		pid:      0
	}
	pt.host_kv_pid_owners[0] = [ph_ram]
	pt.host_kv_pool.alloc_slabs_count = 5
	mut evicted := []u64{}
	ev_ptr := &evicted
	pt.on_evict_offloaded = fn [ev_ptr] (ph u64) {
		unsafe {
			(*ev_ptr) << ph
		}
	}

	pt.configure_host_kv(64, 0)
	assert pt.max_ram_bytes == 0
	assert pt.ram_pages.len == 0
	assert pt.ram_lru_prev.len == 0
	assert pt.ram_lru_next.len == 0
	assert pt.ram_lru_head == 0
	assert pt.ram_lru_tail == 0
	assert pt.ram_lru_len == 0
	assert pt.ram_bytes_used == 0
	assert pt.pending_ram_demotions.len == 0
	assert pt.host_kv_owners.len == 0
	assert pt.host_kv_pid_owners.len == 0
	assert pt.host_kv_pool.pages.len == 0
	assert pt.host_kv_pool.alloc_slabs_count == 0
	assert evicted == [ph_ram]

	evicted.clear()
	mut disabled_err := ''
	pt.store_offloaded_prefix_page(ph_ram, payload) or { disabled_err = err.msg() }
	assert disabled_err.contains('RAM tier disabled')

	pt.configure_host_kv(64, 2)
	assert pt.max_ram_bytes == u64(2) * 1024 * 1024
	pt.store_offloaded_prefix_page(ph_ram, payload) or { panic(err) }
	pt.pending_ram_demotions << ph_ram
	pt.host_kv_owners[ph_ram] = HostKvOwnerLoc{
		seq_id:   2
		page_idx: 0
		pid:      1
	}
	pt.host_kv_pid_owners[1] = [ph_ram]
	pt.host_kv_pool.alloc_slabs_count = 2
	pt.configure_host_kv(64, 3)
	assert pt.max_ram_bytes == u64(3) * 1024 * 1024
	assert pt.ram_pages.len == 0
	assert pt.pending_ram_demotions.len == 0
	assert pt.host_kv_owners.len == 0
	assert pt.host_kv_pid_owners.len == 0
	assert pt.host_kv_pool.alloc_slabs_count == 0
	assert evicted == [ph_ram]
}
