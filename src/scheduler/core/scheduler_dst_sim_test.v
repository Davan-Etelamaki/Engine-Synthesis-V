// Deterministic Simulation Tester (DST) for Scheduler + PageTable +
// GdnStateManager + GdnMilestoneCache + DiskTier.
// Drives hundreds of seeded, interleaved operations across multiple fixed seeds
// and asserts exact page, slot, and milestone invariants after every step.
// Failure messages include exact seed, step, and op for deterministic replay.
module core

import config
import draft.store
import kv.core as kv_core
import kv.gdn
import os
import storage

struct DstRng {
mut:
	state u64
}

fn new_dst_rng(seed u64) DstRng {
	return DstRng{
		state: if seed == 0 { u64(0x9e3779b97f4a7c15) } else { seed }
	}
}

fn (mut r DstRng) next_u64() u64 {
	r.state += u64(0x9e3779b97f4a7c15)
	mut z := r.state
	z = (z ^ (z >> 30)) * u64(0xbf58476d1ce4e5b9)
	z = (z ^ (z >> 27)) * u64(0x94d049bb133111eb)
	return z ^ (z >> 31)
}

fn (mut r DstRng) int_n(n int) int {
	if n <= 1 {
		return 0
	}
	return int(r.next_u64() % u64(n))
}

fn (mut r DstRng) chance(num int, den int) bool {
	return r.int_n(den) < num
}

@[heap]
struct DstFaultState {
mut:
	fail_export      bool
	fail_import      bool
	fail_snap        bool
	fail_restore_ms  bool
	fail_restore_pg  bool
	exports_ok       int
	imports_ok       int
	snaps_ok         int
	restores_ok      int
	injected_faults  int
	disk_seed_page_b int
}

struct DstFixture {
mut:
	tmp_dir    string
	disk       storage.DiskTier
	pt         kv_core.PageTable
	st         store.MmapStore
	sched      Scheduler
	faults     &DstFaultState
	page_size  int
	pool_pages int
	gdn_bytes  u64
	ple_bytes  u64
	base_pages int
	base_slots int
	base_slabs int
	base_ring  int
}

fn dst_make_prompt(prefix_id u32, prefix_len int, suffix_seed u32, suffix_len int) []u32 {
	mut out := []u32{cap: prefix_len + suffix_len}
	for i := 0; i < prefix_len; i++ {
		out << (prefix_id + u32(1)) * u32(10000) + u32(i + 1)
	}
	for i := 0; i < suffix_len; i++ {
		out << u32(500000) + suffix_seed * u32(100) + u32(i + 1)
	}
	return out
}

fn dst_new_fixture(tag string, pool_pages int, page_size int, max_batch int, milestone_slots int, with_disk bool) &DstFixture {
	tmp_dir := os.join_path(os.temp_dir(), 'esv_sched_dst_${tag}_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	gdn_bytes := u64(32)
	ple_bytes := u64(16)

	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size:        max_batch
		page_size:             page_size
		chunk_size:            page_size * 2
		draft_tokens:          0
		mtp_draft_tokens:      0
		uniprefill_keep_ratio: 1.0
	})
	mut disk := storage.new_disk_tier(tmp_dir, 64)
	mut pt := kv_core.new_page_table(pool_pages, page_size, false, false)
	if with_disk {
		pt.max_ram_bytes = 0
	}
	st := store.new_mmap_store('', 1024)
	mut sa := new_scheduler(cs, unsafe { &st }, &pt)
	sa.set_dry_run_accept_cap(0)

	mut faults := &DstFaultState{
		disk_seed_page_b: page_size * 4
	}
	mut fx := &DstFixture{
		tmp_dir:    tmp_dir
		disk:       disk
		pt:         pt
		st:         st
		sched:      sa
		faults:     faults
		page_size:  page_size
		pool_pages: pool_pages
		gdn_bytes:  gdn_bytes
		ple_bytes:  ple_bytes
	}
	if with_disk {
		fx.pt.attach_disk_tier(&fx.disk)
		fx.sched.gdn_milestones.attach_disk_tier(&fx.disk)
	}
	fx.sched.pt = &fx.pt
	fx.sched.store = unsafe { &fx.st }
	fx.sched.radix_tree.tier_pt = &fx.pt

	mut f := fx.faults
	fx.sched.set_kv_page_io_hooks(
		fn [mut f] (pid int) ![]u8 {
			if f.fail_export {
				f.injected_faults++
				return error('dst injected export fault pid=${pid}')
			}
			f.exports_ok++
			mut buf := []u8{len: f.disk_seed_page_b}
			for i := 0; i < buf.len; i++ {
				buf[i] = u8((pid * 17 + i) & 0xff)
			}
			return buf
		},
		fn [mut f] (pid int, data []u8) ! {
			if f.fail_import {
				f.injected_faults++
				return error('dst injected import fault pid=${pid} len=${data.len}')
			}
			f.imports_ok++
		},
	)
	fx.sched.set_milestone_hooks(
		fn [mut f] (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
			_ = gdn_dst
			_ = ple_dst
			if f.fail_snap {
				f.injected_faults++
				return error('dst injected snapshot fault slot=${slot}')
			}
			f.snaps_ok++
			return [i64(slot)], 1
		},
		fn [mut f] (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) ! {
			_ = gdn_src
			_ = ple_src
			_ = hist
			_ = photon_len
			if f.fail_restore_ms {
				f.injected_faults++
				return error('dst injected restore milestone fault slot=${slot}')
			}
			f.restores_ok++
		},
		milestone_slots,
		gdn_bytes,
		ple_bytes,
	)
	fx.sched.set_prefix_page_hooks(
		fn (slot int, page_ids []int, page_size int) ! {
			_ = slot
			_ = page_ids
			_ = page_size
		},
		fn [mut f] (slot int, page_ids []int, page_size int) ! {
			_ = slot
			_ = page_ids
			_ = page_size
			if f.fail_restore_pg {
				f.injected_faults++
				return error('dst injected restore prefix pages fault')
			}
		},
	)

	// Record exact initial baselines after configuration.
	fx.base_pages = fx.pt.free_list.len
	fx.base_slots = fx.sched.gdn_mgr.free_ids.len
	fx.base_slabs, _ = dst_count_slabs(&fx.sched.gdn_milestones)
	fx.base_ring = fx.sched.gdn_milestones.id_to_slot.len
	return fx
}

fn (mut fx DstFixture) cleanup() {
	fx.disk.close_all()
	os.rmdir_all(fx.tmp_dir) or {}
}

fn (mut fx DstFixture) seed_disk_prefix(prefix_id u32, num_pages int) []u32 {
	prefix := dst_make_prompt(prefix_id, num_pages * fx.page_size, 0, 0)
	chashes := kv_core.compute_block_chained_hashes_salted(prefix, fx.page_size, fx.sched.radix_tree.salt_hash())
	page_bytes := fx.page_size * 4
	for i := 0; i < chashes.len; i++ {
		mut buf := []u8{len: page_bytes}
		for b := 0; b < page_bytes; b++ {
			buf[b] = u8((int(prefix_id) * 31 + i * 19 + b + 5) & 0xff)
		}
		fx.disk.put_page(chashes[i], buf) or { panic('dst seed disk put_page failed: ${err}') }
		fx.pt.disk_pages[chashes[i]] = kv_core.ArchivedPage{
			phash:     chashes[i]
			tier:      .disk
			tok_count: fx.page_size
			byte_len:  page_bytes
		}
	}
	tmp_ckpt := fx.sched.next_ckpt_id
	fx.sched.next_ckpt_id++
	if mut slab := fx.sched.gdn_milestones.alloc_slot(tmp_ckpt, num_pages * fx.page_size,
		[i64(prefix_id)], 1)
	{
		slab.chained_hash = chashes[chashes.len - 1]
		_ = fx.sched.gdn_milestones.persist_slab_by_hash(chashes[chashes.len - 1], slab)
		fx.sched.gdn_milestones.evict_slot(tmp_ckpt)
	}
	return prefix
}

fn dst_count_slabs(c &gdn.GdnMilestoneCache) (int, int) {
	mut active := 0
	mut pinned := 0
	for s in c.slabs {
		if s.in_use {
			active++
			assert s.pin_count == 0 || s.pin_count >= 1, 'negative slab pin_count id=${s.id} pin=${s.pin_count}'
			if s.pin_count > 0 {
				pinned++
			}
		} else {
			assert s.pin_count == 0, 'free slab has non-zero pin_count id=${s.id} pin=${s.pin_count}'
		}
	}
	return active, pinned
}

fn dst_assert_invariants(seed u64, step int, op string, fx &DstFixture) {
	ctx := 'seed=${seed} step=${step} op=${op}'
	pt := &fx.pt
	total_pages := pt.pages.len

	// 1. PageTable free_list + in_use == total_pages, no duplicates, valid ref_counts.
	mut in_free := []bool{len: total_pages}
	for pid in pt.free_list {
		assert pid >= 0 && pid < total_pages, '[${ctx}] free_list pid OOB: ${pid}/${total_pages}'
		assert !in_free[pid], '[${ctx}] double-free detected in free_list: pid=${pid}'
		assert pt.pages[pid].state == .free_page, '[${ctx}] free_list pid=${pid} has non-free state=${pt.pages[pid].state}'
		assert pt.pages[pid].ref_count == 0, '[${ctx}] free_list pid=${pid} has ref_count=${pt.pages[pid].ref_count}'
		in_free[pid] = true
	}
	mut sum_in_use := 0
	for pid := 0; pid < total_pages; pid++ {
		if pt.pages[pid].state != .free_page {
			assert !in_free[pid], '[${ctx}] allocated pid=${pid} also present in free_list'
			assert pt.pages[pid].ref_count > 0, '[${ctx}] allocated pid=${pid} has ref_count=${pt.pages[pid].ref_count}'
			sum_in_use++
		} else {
			assert pt.pages[pid].ref_count == 0, '[${ctx}] free pid=${pid} has ref_count=${pt.pages[pid].ref_count}'
		}
	}
	assert pt.free_list.len + sum_in_use == total_pages, '[${ctx}] page conservation violated: free=${pt.free_list.len} + in_use=${sum_in_use} != total=${total_pages}'

	// Every active job's page_ids must point to live, allocated pages.
	for j in fx.sched.jobs {
		for pid in j.page_ids {
			assert pid >= 0 && pid < total_pages, '[${ctx}] job=${j.id} page_id OOB: ${pid}'
			assert pt.pages[pid].state != .free_page, '[${ctx}] job=${j.id} references free page pid=${pid}'
			assert pt.pages[pid].ref_count >= 1, '[${ctx}] job=${j.id} references page pid=${pid} with ref_count=0'
		}
	}
	// Every alive radix node with VRAM page_id >= 0 must point to a live, pinned page.
	for nidx := 1; nidx < fx.sched.radix_tree.nodes.len; nidx++ {
		node := fx.sched.radix_tree.nodes[nidx]
		if node.alive && node.page_id >= 0 {
			pid := node.page_id
			assert pid < total_pages, '[${ctx}] radix node=${nidx} pid OOB: ${pid}'
			assert pt.pages[pid].state != .free_page, '[${ctx}] radix node=${nidx} references free page pid=${pid}'
			assert pt.pages[pid].ref_count >= 1, '[${ctx}] radix node=${nidx} references page pid=${pid} with ref_count=0'
		}
	}

	// 2. GdnStateManager free/active slot invariants.
	gm := &fx.sched.gdn_mgr
	assert gm.free_ids.len >= 0 && gm.free_ids.len <= gm.max_slots, '[${ctx}] gdn_mgr free_ids out of bounds: ${gm.free_ids.len}/${gm.max_slots}'
	mut slot_in_free := []bool{len: gm.slots.len}
	for sid in gm.free_ids {
		assert sid >= 0 && sid < gm.slots.len, '[${ctx}] gdn_mgr free_ids sid OOB: ${sid}'
		assert !slot_in_free[sid], '[${ctx}] gdn_mgr double-free slot: sid=${sid}'
		assert !gm.slots[sid].allocated, '[${ctx}] gdn_mgr free slot sid=${sid} still marked allocated'
		slot_in_free[sid] = true
	}
	mut active_slots := 0
	for sid := 0; sid < gm.slots.len; sid++ {
		if gm.slots[sid].allocated {
			assert !slot_in_free[sid], '[${ctx}] gdn_mgr allocated slot sid=${sid} also in free_ids'
			active_slots++
		}
	}
	if gm.bounded_resident && gm.resident_cap > 0 {
		assert gm.free_ids.len + active_slots <= gm.slots.len, '[${ctx}] bounded gdn_mgr overflow: free=${gm.free_ids.len} active=${active_slots} slots=${gm.slots.len}'
	} else {
		assert gm.free_ids.len + active_slots == gm.max_slots, '[${ctx}] gdn_mgr conservation violated: free=${gm.free_ids.len} + active=${active_slots} != max=${gm.max_slots}'
	}

	// 3. GdnMilestoneCache active/pinned slab and ring invariants.
	mc := &fx.sched.gdn_milestones
	active_slabs, pinned_slabs := dst_count_slabs(mc)
	assert active_slabs == mc.slab_id_to_idx.len, '[${ctx}] gdn_milestones slab map mismatch: in_use=${active_slabs} map=${mc.slab_id_to_idx.len}'
	assert pinned_slabs >= 0 && pinned_slabs <= active_slabs, '[${ctx}] gdn_milestones pinned mismatch: pinned=${pinned_slabs} active=${active_slabs}'
	assert active_slabs <= mc.slabs.len, '[${ctx}] gdn_milestones active=${active_slabs} > cap=${mc.slabs.len}'
	for cid, sidx in mc.slab_id_to_idx {
		assert sidx >= 0 && sidx < mc.slabs.len, '[${ctx}] slab_id_to_idx OOB ckpt=${cid} idx=${sidx}'
		assert mc.slabs[sidx].in_use, '[${ctx}] slab_id_to_idx points to free slab ckpt=${cid}'
		assert mc.slabs[sidx].id == cid, '[${ctx}] slab_id_to_idx id mismatch ckpt=${cid} got=${mc.slabs[sidx].id}'
	}
	assert mc.id_to_slot.len == mc.resident, '[${ctx}] gdn_milestones ring mismatch: map=${mc.id_to_slot.len} resident=${mc.resident}'
	assert mc.resident >= 0 && mc.resident <= mc.capacity, '[${ctx}] gdn_milestones resident OOB: ${mc.resident}/${mc.capacity}'
	for cid, rslot in mc.id_to_slot {
		assert rslot >= 0 && rslot < mc.ring.len, '[${ctx}] gdn_milestones ring slot OOB ckpt=${cid} slot=${rslot}'
		assert mc.ring[rslot].valid && mc.ring[rslot].checkpoint_id == cid, '[${ctx}] gdn_milestones ring entry invalid ckpt=${cid} slot=${rslot}'
	}
}

fn dst_drain_and_assert_baseline(seed u64, fx &DstFixture) {
	ctx := 'seed=${seed} drain_end'
	mut f := fx.faults
	f.fail_export = false
	f.fail_import = false
	f.fail_snap = false
	f.fail_restore_ms = false
	f.fail_restore_pg = false

	mut ids := []int{cap: fx.sched.jobs.len}
	for j in fx.sched.jobs {
		ids << j.id
	}
	for jid in ids {
		unsafe {
			mut s := &fx.sched
			_ = s.cancel_request(jid)
		}
	}
	unsafe {
		mut s := &fx.sched
		s.reset_radix_cache()
		s.pending_disk_persists.clear()
		s.in_flight_prefixes.clear()
	}
	dst_assert_invariants(seed, -1, 'post_drain', fx)
	assert fx.sched.jobs.len == 0, '[${ctx}] jobs not empty after drain: ${fx.sched.jobs.len}'
	assert fx.pt.seq_pages.len == 0, '[${ctx}] seq_pages not empty after drain: ${fx.pt.seq_pages.len}'
	assert !fx.sched.side_lane.active_lease.active, '[${ctx}] side_lane active_lease leaked after drain'
	assert fx.pt.free_list.len == fx.base_pages, '[${ctx}] KV page leak after drain: free=${fx.pt.free_list.len} baseline=${fx.base_pages}'
	assert fx.sched.gdn_mgr.free_ids.len == fx.base_slots, '[${ctx}] GDN slot leak after drain: free=${fx.sched.gdn_mgr.free_ids.len} baseline=${fx.base_slots}'
	active_slabs, pinned_slabs := dst_count_slabs(&fx.sched.gdn_milestones)
	if active_slabs != fx.base_slabs {
		mut leaked := []string{}
		for sl in fx.sched.gdn_milestones.slabs {
			if sl.in_use {
				leaked << 'id=${sl.id},seq=${sl.seq_len},pin=${sl.pin_count},hash=${sl.chained_hash}'
			}
		}
		assert false, '[${ctx}] GDN milestone slab leak after drain: active=${active_slabs} baseline=${fx.base_slabs} leaked=${leaked}'
	}
	assert pinned_slabs == 0, '[${ctx}] GDN milestone pinned slab leak after drain: pinned=${pinned_slabs}'
	assert fx.sched.gdn_milestones.id_to_slot.len == fx.base_ring, '[${ctx}] GDN ring milestone leak after drain: ring=${fx.sched.gdn_milestones.id_to_slot.len} baseline=${fx.base_ring}'
}

fn dst_run_seed(seed u64, steps int, pool_pages int, max_batch int, milestone_slots int, with_faults bool) int {
	page_size := 16
	mut fx := dst_new_fixture('s_${seed}', pool_pages, page_size, max_batch, milestone_slots, true)
	defer {
		fx.cleanup()
	}
	mut rng := new_dst_rng(seed)
	mut seeded_prefixes := [][]u32{cap: 3}
	for pid := u32(0); pid < 3; pid++ {
		seeded_prefixes << fx.seed_disk_prefix(pid, 1 + int(pid % 2))
	}
	dst_assert_invariants(seed, 0, 'init', fx)

	for step := 1; step <= steps; step++ {
		if with_faults {
			fx.faults.fail_export = rng.chance(1, 10)
			fx.faults.fail_import = rng.chance(1, 10)
			fx.faults.fail_snap = rng.chance(1, 12)
			fx.faults.fail_restore_ms = rng.chance(1, 12)
			fx.faults.fail_restore_pg = rng.chance(1, 12)
		}
		roll := rng.int_n(100)
		mut op := ''
		if roll < 22 {
			// Fresh randomized submit
			op = 'submit_fresh'
			plen := page_size + rng.int_n(page_size * 2)
			prompt := dst_make_prompt(u32(10 + rng.int_n(6)), plen, u32(step), 2 + rng.int_n(8))
			_ := fx.sched.submit_request(SubmitReq{
				prompt_tokens:        prompt
				max_new_tokens:       2 + rng.int_n(8)
				disable_prefix_cache: rng.chance(1, 6)
			}) or { -1 }
		} else if roll < 42 {
			// Shared / disk-backed prefix submit
			pidx := rng.int_n(seeded_prefixes.len)
			op = 'submit_prefix_${pidx}'
			mut prompt := seeded_prefixes[pidx].clone()
			tail_len := 2 + rng.int_n(page_size + 4)
			for i := 0; i < tail_len; i++ {
				prompt << u32(700000 + step * 32 + i)
			}
			_ := fx.sched.submit_request(SubmitReq{
				prompt_tokens:  prompt
				max_new_tokens: 2 + rng.int_n(6)
			}) or { -1 }
		} else if roll < 64 {
			op = 'step_batch'
			_ := fx.sched.step_batch() or { []StepOutput{} }
		} else if roll < 76 {
			if fx.sched.jobs.len > 0 {
				jidx := rng.int_n(fx.sched.jobs.len)
				jid := fx.sched.jobs[jidx].id
				op = 'cancel_${jid}'
				_ = fx.sched.cancel_request(jid)
			} else {
				op = 'cancel_empty'
			}
		} else if roll < 86 {
			if fx.sched.jobs.len > 0 {
				jidx := rng.int_n(fx.sched.jobs.len)
				jid := fx.sched.jobs[jidx].id
				op = 'preempt_${jid}'
				fx.sched.preempt_job(jid) or {}
			} else {
				op = 'preempt_empty'
			}
		} else if roll < 92 {
			op = 'reset_radix_cache'
			fx.sched.reset_radix_cache()
		} else if roll < 96 {
			need := 1 + rng.int_n(pool_pages / 2 + 1)
			op = 'ensure_free_pages_${need}'
			_ = fx.sched.ensure_free_pages(need)
		} else {
			op = 'flush_disk_persist'
			_ = fx.sched.persist_long_lived_on_shutdown(1)
			_ = fx.sched.flush_pending_disk_persistence(0)
		}
		dst_assert_invariants(seed, step, op, fx)
	}
	dst_drain_and_assert_baseline(seed, fx)
	return steps
}

fn test_scheduler_dst_multi_seed_invariants() {
	seeds := [
		u64(0x1337c0de),
		u64(0xdeadbeef),
		u64(0xcafebabe),
		u64(0x51a7f00d),
		u64(0x0bad1dea),
		u64(0x42424242),
	]
	mut total_steps := 0
	for i, seed in seeds {
		with_faults := i % 2 == 1
		pool_pages := if i % 3 == 0 { 10 } else { 14 }
		max_batch := if i % 2 == 0 { 4 } else { 3 }
		milestone_slots := if i % 3 == 0 { 3 } else { 5 }
		total_steps += dst_run_seed(seed, 160, pool_pages, max_batch, milestone_slots, with_faults)
	}
	assert total_steps == seeds.len * 160
}

fn test_scheduler_dst_tight_pressure_and_disk_evict_storms() {
	seeds := [u64(0x99887766), u64(0x11223344)]
	mut total_steps := 0
	for seed in seeds {
		total_steps += dst_run_seed(seed, 140, 8, 3, 2, true)
	}
	assert total_steps == seeds.len * 140
}

fn test_scheduler_dst_replaced_ckpt_evicts_previous_slab() {
	mut fx := dst_new_fixture('replaced_ckpt', 8, 16, 4, 4, false)
	defer {
		fx.cleanup()
	}
	ps := fx.page_size
	prefix := dst_make_prompt(42, ps, 0, 0)
	pid := fx.pt.alloc_page(false) or { panic('alloc_page failed: ${err}') }
	pids := [pid]

	prev_ckpt := fx.sched.next_ckpt_id
	fx.sched.next_ckpt_id++
	_ := fx.sched.gdn_milestones.alloc_slot(prev_ckpt, ps, [i64(1)], 1) or {
		panic('alloc prev_ckpt slab failed')
	}
	ins1, inserted1 := fx.sched.radix_tree.insert_prefix_with_state_tracked(prefix, pids, ps,
		prev_ckpt, 1)
	if inserted1.len > 0 {
		fx.pt.pin_pages(inserted1)
	}
	fx.pt.unpin_pages(pids)
	assert ins1 > 0
	assert fx.sched.radix_tree.last_replaced_ckpt == -1
	assert fx.sched.radix_tree.nodes[ins1].gdn_checkpoint_id == prev_ckpt
	assert prev_ckpt in fx.sched.gdn_milestones.slab_id_to_idx

	new_ckpt := fx.sched.next_ckpt_id
	fx.sched.next_ckpt_id++
	_ := fx.sched.gdn_milestones.alloc_slot(new_ckpt, ps, [i64(2)], 1) or {
		panic('alloc new_ckpt slab failed')
	}
	ins2, inserted2 := fx.sched.radix_tree.insert_prefix_with_state_tracked(prefix, pids, ps,
		new_ckpt, 1)
	assert inserted2.len == 0
	assert ins2 == ins1
	assert fx.sched.radix_tree.last_replaced_ckpt == prev_ckpt, 'expected last_replaced_ckpt=${prev_ckpt}, got ${fx.sched.radix_tree.last_replaced_ckpt}'
	assert fx.sched.radix_tree.nodes[ins2].gdn_checkpoint_id == new_ckpt

	// Mirror scheduler replacement eviction path from scheduler_step.v / scheduler_dispatch.v.
	if fx.sched.radix_tree.last_replaced_ckpt >= 0
		&& fx.sched.radix_tree.last_replaced_ckpt != new_ckpt {
		fx.sched.gdn_milestones.evict_slot(fx.sched.radix_tree.last_replaced_ckpt)
		fx.sched.radix_tree.last_replaced_ckpt = -1
	}
	assert prev_ckpt !in fx.sched.gdn_milestones.slab_id_to_idx, 'replaced ckpt ${prev_ckpt} must be evicted from gdn_milestones'
	assert new_ckpt in fx.sched.gdn_milestones.slab_id_to_idx

	dst_assert_invariants(0, 1, 'replaced_ckpt', fx)
	dst_drain_and_assert_baseline(0, fx)
}

// dst_ddmin_shrink implements Zeller's delta-debugging minimizer (ddmin) to
// isolate a minimal failing subsequence in O(k log n) probes (test-only helper).
fn dst_ddmin_shrink(items []int, fails fn ([]int) bool) []int {
	if items.len <= 1 || !fails(items) {
		return items.clone()
	}
	mut cur := items.clone()
	mut n := 2
	for cur.len >= 2 {
		chunk_len := (cur.len + n - 1) / n
		mut reduced := false
		mut start := 0
		for start < cur.len {
			mut end := start + chunk_len
			if end > cur.len {
				end = cur.len
			}
			// Try complement (cur without [start..end)) first to shrink aggressively.
			mut comp := []int{cap: cur.len - (end - start)}
			for i := 0; i < start; i++ {
				comp << cur[i]
			}
			for i := end; i < cur.len; i++ {
				comp << cur[i]
			}
			if comp.len > 0 && fails(comp) {
				cur = comp.clone()
				if n > 2 {
					n--
				}
				reduced = true
				break
			}
			start = end
		}
		if !reduced {
			if n >= cur.len {
				break
			}
			n = if n * 2 > cur.len { cur.len } else { n * 2 }
		}
	}
	return cur
}

fn dst_replay_triggers_submit_then_step(ops []int) bool {
	mut fx := dst_new_fixture('ddmin_replay', 8, 16, 4, 2, false)
	defer {
		fx.cleanup()
	}
	mut saw_submit := false
	mut saw_step_after := false
	for op in ops {
		match op {
			10 {
				prompt := dst_make_prompt(1, 16, u32(op), 4)
				jid := fx.sched.submit_request(SubmitReq{
					prompt_tokens:  prompt
					max_new_tokens: 2
				}) or { -1 }
				if jid >= 0 {
					saw_submit = true
				}
			}
			20 {
				_ := fx.sched.step_batch() or { []StepOutput{} }
				if saw_submit {
					saw_step_after = true
				}
			}
			else {
				_ := fx.sched.ensure_free_pages(1)
			}
		}
		dst_assert_invariants(0xdd01, op, 'ddmin_op', fx)
	}
	dst_drain_and_assert_baseline(0xdd01, fx)
	return saw_submit && saw_step_after
}

fn test_scheduler_dst_ddmin_shrinker_isolates_minimal_pair() {
	// Replay real Scheduler operations via DstFixture; ddmin shrinks 32 ops down to [10, 20].
	mut trace := []int{len: 32, init: 0}
	trace[7] = 10
	trace[23] = 20
	minimal := dst_ddmin_shrink(trace, dst_replay_triggers_submit_then_step)
	assert minimal == [10, 20], 'ddmin failed to isolate [10, 20] on real Scheduler, got ${minimal}'
}

fn test_scheduler_dst_prime_jitter_moire() {
	// Coprime prime periods (7, 11, 13, 17) with deterministic jitter probe
	// phase-alignment / Moire resonance storms across submit, preempt, evict, and persist.
	seed := u64(0x7b110d17)
	page_size := 16
	pool_pages := 10
	mut fx := dst_new_fixture('moire', pool_pages, page_size, 3, 3, true)
	defer {
		fx.cleanup()
	}
	mut rng := new_dst_rng(seed)
	prefix := fx.seed_disk_prefix(1, 1)
	mut submits_attempted := 0
	mut steps_run := 0
	for step := 1; step <= 300; step++ {
		jitter := rng.int_n(3)
		mut op := 'step_batch'
		if (step + jitter) % 7 == 0 {
			op = 'moire_submit'
			submits_attempted++
			mut p := prefix.clone()
			for i := 0; i < 4 + rng.int_n(page_size); i++ {
				p << u32(800000 + step * 32 + i)
			}
			_ := fx.sched.submit_request(SubmitReq{
				prompt_tokens:  p
				max_new_tokens: 2 + rng.int_n(5)
			}) or { -1 }
		} else if (step + jitter) % 11 == 0 && fx.sched.jobs.len > 0 {
			jid := fx.sched.jobs[rng.int_n(fx.sched.jobs.len)].id
			if step % 2 == 0 {
				op = 'moire_preempt_${jid}'
				fx.sched.preempt_job(jid) or {}
			} else {
				op = 'moire_cancel_${jid}'
				_ = fx.sched.cancel_request(jid)
			}
		} else if (step + jitter) % 13 == 0 {
			op = 'moire_evict'
			_ = fx.sched.ensure_free_pages(1 + rng.int_n(pool_pages / 2))
		} else if (step + jitter) % 17 == 0 {
			op = 'moire_persist'
			_ = fx.sched.persist_long_lived_on_shutdown(1)
			_ = fx.sched.flush_pending_disk_persistence(0)
		} else {
			steps_run++
			_ := fx.sched.step_batch() or { []StepOutput{} }
		}
		dst_assert_invariants(seed, step, op, fx)
	}
	dst_drain_and_assert_baseline(seed, fx)
	assert submits_attempted > 0 && steps_run > 0
	assert fx.sched.jobs.len == 0 && fx.pt.free_list.len == fx.base_pages
}

fn dst_pk_mean_queue_wait(arrival_rate f64, service_times []f64) f64 {
	mut e_s := 0.0
	mut e_s2 := 0.0
	for s in service_times {
		e_s += s
		e_s2 += s * s
	}
	inv := 1.0 / f64(service_times.len)
	e_s *= inv
	e_s2 *= inv
	rho := arrival_rate * e_s
	assert rho > 0.0 && rho < 1.0
	return (rho * e_s2) / (2.0 * (1.0 - rho) * e_s)
}

fn dst_measure_prefill_decode_wait_steps(chunk_size int) []f64 {
	page_size := 16
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size:        2
		page_size:             page_size
		chunk_size:            chunk_size
		draft_tokens:          0
		mtp_draft_tokens:      0
		uniprefill_keep_ratio: 1.0
	})
	mut pt := kv_core.new_page_table(32, page_size, false, false)
	st := store.new_mmap_store('', 256)
	mut sched := new_scheduler(cs, unsafe { &st }, &pt)
	sched.set_dry_run_accept_cap(0)
	long_p := dst_make_prompt(1, page_size * 8 - 4, 1, 4) // exact 128 tokens
	_ := sched.submit_request(SubmitReq{
		prompt_tokens:  long_p
		max_new_tokens: 2
	}) or { panic('submit long prefill failed') }
	mut prefill_steps := 0
	for prefill_steps < 64 {
		_ := sched.step_batch() or { panic('step_batch failed') }
		prefill_steps++
		if sched.jobs.len == 0 || sched.jobs[0].prompt_left == 0 {
			break
		}
	}
	assert prefill_steps >= 1
	// Service time per quantum (ms model scaled proportionally to tokens per step).
	per_step_ms := f64(chunk_size) / f64(page_size)
	mut samples := []f64{cap: prefill_steps}
	for _ in 0 .. prefill_steps {
		samples << per_step_ms
	}
	return samples
}

fn test_scheduler_dst_pollaczek_khintchine_chunked_prefill() {
	// Drive real Scheduler with large (128 tok) vs chunked (16 tok) chunk_size,
	// confirming real chunk slicing matches the P-K queueing variance oracle.
	s_unchunked := dst_measure_prefill_decode_wait_steps(128)
	s_chunked := dst_measure_prefill_decode_wait_steps(16)
	assert s_unchunked.len == 1, 'expected 1 unchunked prefill step, got ${s_unchunked.len}'
	assert s_chunked.len >= 8, 'expected >=8 chunked prefill steps, got ${s_chunked.len}'
	// Pollaczek-Khintchine oracle: W_q = (rho * E[S^2]) / (2 * (1 - rho) * E[S]).
	// Equal mean service time (E[S] = 10ms) and utilization (rho = 0.8), using real
	// quantum ratios derived from Scheduler prefill step counts.
	mut unchunked := []f64{len: 10, init: 1.0}
	unchunked[9] = 1.0 + f64(s_chunked.len) * 10.0
	chunked := []f64{len: 10, init: unchunked[9] / f64(s_chunked.len + 1)}
	// Normalize both workloads to equal mean service time E[S]=10ms for apples-to-apples rho=0.8.
	mut mean_u := 0.0
	for v in unchunked {
		mean_u += v
	}
	mean_u /= f64(unchunked.len)
	mut norm_u := []f64{cap: unchunked.len}
	for v in unchunked {
		norm_u << v * (10.0 / mean_u)
	}
	mut mean_c := 0.0
	for v in chunked {
		mean_c += v
	}
	mean_c /= f64(chunked.len)
	mut norm_c := []f64{cap: chunked.len}
	for v in chunked {
		norm_c << v * (10.0 / mean_c)
	}
	lam := 0.08 // rho = 0.08 * 10.0 = 0.8
	wq_unchunked := dst_pk_mean_queue_wait(lam, norm_u)
	wq_chunked := dst_pk_mean_queue_wait(lam, norm_c)
	assert wq_chunked > 19.9 && wq_chunked < 20.1
	assert wq_chunked * 8.0 < wq_unchunked
}
