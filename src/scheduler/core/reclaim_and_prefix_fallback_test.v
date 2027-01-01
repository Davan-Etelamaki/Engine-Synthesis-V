// Scope: Scheduler VMM slab-reclaim gating + host-KV hook fallback/prefix restore.
// Targets: ensure_free_pages_protecting/maybe_reclaim_vmm_slabs, restore_host_kv_page.
// Invariants: normal growth with enough free pages never scans layers x pages for slab reclaim;
//   a rejecting model hook (NemoChonk DSA style) falls back to synchronous restore with a warning
//   instead of losing the prefix hit.
module core

import config
import draft.store
import kv.alloc
import kv.core as kv_core

fn ncr_prepare_reject() !HostKvStage {
	return error('nemochonk DSA pages use the slice import path')
}

fn ncr_finish_reject(_ int, _ u64) ! {
	return error('nemochonk DSA pages use the slice import path')
}

fn test_ensure_free_pages_skips_vmm_reclaim_in_normal_growth() {
	page_size := 4
	mut cs := config.new_config_store(config.RuntimeConfig{
		page_size:      page_size
		chunk_size:     64
		max_batch_size: 8
		draft_mode:     'off'
	})
	mut ms := store.new_mmap_store('', 64)
	mut pt := kv_core.new_page_table(128, page_size, false, false)
	pt.vmm_num_kv_layers = 2
	pt.vmm_num_kv_heads = 2
	pt.vmm_head_dim = 64
	pt.vmm_pool = alloc.new_elastic_vmm_pool(u64(16) * 2 * 1024 * 1024)
	pid := pt.alloc_page_atomic(false) or { panic(err) }
	assert pt.vmm_pool.active_slabs >= 2
	// Mark the page free without unmapping its VMM slabs yet (the transaction
	// pool still owns them), so a reclaim scan has real work to do.
	pt.pages[pid].state = .free_page
	pt.free_list << pid
	assert pt.free_list.len >= 1
	assert pt.vmm_pool.active_slabs > 0
	mut sched := new_scheduler(cs, unsafe { &ms }, &pt)
	// Fast path: free_list.len >= need -> no slab-reclaim scan, slabs untouched.
	assert sched.ensure_free_pages(1)
	assert sched.vmm_slabs_reclaimed == 0
	assert sched.export_prometheus().contains('es_vmm_slabs_reclaimed_total 0')
	assert pt.vmm_pool.active_slabs > 0
	// Pressure path: free_list.len < need -> reclaim actually runs and releases
	// the now-free slabs.
	need := pt.free_list.len + 1
	_ = sched.ensure_free_pages(need)
	assert sched.vmm_slabs_reclaimed > 0
	assert sched.export_prometheus().contains('es_vmm_slabs_reclaimed_total ${sched.vmm_slabs_reclaimed}')
	assert pt.vmm_pool.active_slabs == 0
}

fn test_restore_host_kv_page_falls_back_when_nemochonk_hooks_reject() {
	page_size := 4
	mut cs := config.new_config_store(config.RuntimeConfig{
		page_size:      page_size
		chunk_size:     64
		max_batch_size: 8
		draft_mode:     'off'
	})
	mut ms := store.new_mmap_store('', 64)
	mut pt := kv_core.new_page_table(32, page_size, false, false)
	phash := u64(0x12345678)
	payload := []u8{len: 16, init: u8(0x5a)}
	pt.host_kv_pool.put_page(phash, 0, payload) or { panic(err) }
	pt.host_kv_pool.set_page_phash(phash, 0, phash)
	mut sched := new_scheduler(cs, unsafe { &ms }, &pt)
	sched.set_kv_host_stage_hooks(ncr_prepare_reject, ncr_finish_reject)
	assert sched.on_kv_host_stage_prepare != none
	pid := sched.restore_host_kv_page(phash, false) or { panic(err) }
	assert pid >= 0 && pid < pt.pages.len
	assert pt.pages[pid].state != .free_page
	assert pt.pages[pid].phash == phash
	assert !pt.host_kv_pool.has_page(phash, 0)
	assert pt.prefix_ram_hits >= 1
	// Without hooks the same synchronous restore path also succeeds (NemoChonk installs none).
	phash2 := u64(0x87654321)
	pt.host_kv_pool.put_page(phash2, 0, payload) or { panic(err) }
	pt.host_kv_pool.set_page_phash(phash2, 0, phash2)
	sched.set_kv_host_stage_hooks(ncr_prepare_reject, ncr_finish_reject)
	// Clear hooks to represent the http.v family gate (no hooks installed for NemoChonk).
	sched.on_kv_host_stage_prepare = none
	sched.on_kv_host_stage_finish = none
	pid2 := sched.restore_host_kv_page(phash2, false) or { panic(err) }
	assert pid2 >= 0 && pid2 < pt.pages.len
	assert pt.pages[pid2].phash == phash2
}
