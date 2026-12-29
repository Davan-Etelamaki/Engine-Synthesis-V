// Regression tests for concurrent prefix-hit and disk-tier eviction/promotion:
// (a) canonical.page_ids != new_pids race, (b) ensure_free_pages failure mid-promotion,
// (c) on_import_kv_page failure on page k > 0 with zero leaked pages/milestones,
// (d) on_restore_prefix_pages failure after on_restore_milestone succeeded.
module core

import config
import draft.store
import kv.core as kv_core
import kv.gdn
import os
import storage

struct DiskRaceFixture {
mut:
	tmp_dir    string
	disk       storage.DiskTier
	pt         kv_core.PageTable
	st         store.MmapStore
	sched      Scheduler
	page_size  int
	pool_pages int
	prefix     []u32
	chashes    []u64
	payloads   [][]u8
	gdn_bytes  u64
	ple_bytes  u64
}

@[heap]
struct RaceHookCounters {
mut:
	imports          int
	restores         int
	ms_restored      int
	pg_restore_calls int
}

fn race_test_prompt(seed u32, length int) []u32 {
	mut p := []u32{cap: length}
	for i in 0 .. length {
		p << seed * u32(1000) + u32(i + 1)
	}
	return p
}

fn count_race_active_slabs(c &gdn.GdnMilestoneCache) int {
	mut n := 0
	for s in c.slabs {
		if s.in_use {
			n++
		}
	}
	assert n == c.slab_id_to_idx.len, 'gdn_milestones slab map mismatch: in_use=${n} map=${c.slab_id_to_idx.len}'
	return n
}

fn new_disk_race_fixture(tag string, pool_pages int, num_prefix_pages int, page_size int) &DiskRaceFixture {
	tmp_dir := os.join_path(os.temp_dir(), 'esv_prefix_race_${tag}_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	page_bytes := page_size * 4
	gdn_bytes := u64(32)
	ple_bytes := u64(16)

	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size:        4
		page_size:             page_size
		chunk_size:            64
		draft_tokens:          0
		mtp_draft_tokens:      0
		uniprefill_keep_ratio: 1.0
	})
	mut disk := storage.new_disk_tier(tmp_dir, 16)
	mut pt := kv_core.new_page_table(pool_pages, page_size, false, false)
	pt.attach_disk_tier(&disk)
	pt.max_ram_bytes = 0
	st := store.new_mmap_store('', 1024)
	mut sa := new_scheduler(cs, unsafe { &st }, &pt)
	sa.set_dry_run_accept_cap(0)
	sa.gdn_milestones.attach_disk_tier(&disk)

	prefix := race_test_prompt(700, num_prefix_pages * page_size)
	chashes := kv_core.compute_block_chained_hashes_salted(prefix, page_size, sa.radix_tree.salt_hash())
	assert chashes.len == num_prefix_pages

	mut payloads := [][]u8{cap: num_prefix_pages}
	for i := 0; i < num_prefix_pages; i++ {
		mut buf := []u8{len: page_bytes}
		for b := 0; b < page_bytes; b++ {
			buf[b] = u8((i * 37 + b + 11) & 0xff)
		}
		payloads << buf
		disk.put_page(chashes[i], buf) or { panic('seed disk put_page ${i} failed: ${err}') }
	}
	// Persist a matching GDN milestone slab on disk for the last prefix page hash.
	sa.gdn_milestones.configure_slabs(4, gdn_bytes, ple_bytes)
	mut seed_slab := sa.gdn_milestones.alloc_slot(1, num_prefix_pages * page_size, [i64(7)], 1) or {
		panic('seed milestone alloc failed')
	}
	seed_slab.chained_hash = chashes[num_prefix_pages - 1]
	if !sa.gdn_milestones.persist_slab_by_hash(chashes[num_prefix_pages - 1], seed_slab) {
		panic('seed persist_slab_by_hash failed')
	}
	// Clear chained_hash before evict_slot so only the in-memory slab is freed
	// and the persisted disk-tier milestone hash entry remains for promotion.
	seed_slab.chained_hash = 0
	sa.gdn_milestones.evict_slot(1)
	disk.flush_on_unload()
	assert sa.gdn_milestones.has_disk_hash(chashes[num_prefix_pages - 1])

	mut fx := &DiskRaceFixture{
		tmp_dir:    tmp_dir
		disk:       disk
		pt:         pt
		st:         st
		sched:      sa
		page_size:  page_size
		pool_pages: pool_pages
		prefix:     prefix
		chashes:    chashes
		payloads:   payloads
		gdn_bytes:  gdn_bytes
		ple_bytes:  ple_bytes
	}
	fx.pt.attach_disk_tier(&fx.disk)
	fx.sched.pt = &fx.pt
	fx.sched.store = unsafe { &fx.st }
	fx.sched.radix_tree.tier_pt = &fx.pt
	fx.sched.gdn_milestones.attach_disk_tier(&fx.disk)
	return fx
}

fn (mut fx DiskRaceFixture) cleanup() {
	fx.disk.close_all()
	os.rmdir_all(fx.tmp_dir) or {}
}

fn test_prefix_disk_race_canonical_pids_differ_from_new_pids() {
	mut fx := new_disk_race_fixture('canonical_diff', 10, 2, 16)
	defer {
		fx.cleanup()
	}
	base_pages := fx.pt.free_list.len

	mut c := &RaceHookCounters{}
	fx.sched.set_kv_page_io_hooks(
		fn (pid int) ![]u8 {
			return error('unexpected export ${pid}')
		},
		fn [mut c] (pid int, data []u8) ! {
			_ = pid
			_ = data
			c.imports++
		},
	)
	fx.sched.set_milestone_hooks(
		fn (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
			return [i64(slot)], 1
		},
		fn [mut c] (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) ! {
			_ = slot
			_ = gdn_src
			_ = ple_src
			_ = hist
			_ = photon_len
			c.restores++
		},
		4,
		fx.gdn_bytes,
		fx.ple_bytes,
	)
	base_slots := fx.sched.gdn_mgr.free_ids.len

	// Pre-populate radix tree with canonical VRAM pages (no GDN checkpoint yet),
	// so the disk-promotion path runs, allocates new_pids != canon_pids, and must
	// attach canon_pids while releasing local alloc refs on new_pids.
	c0 := fx.pt.alloc_page(true) or { panic('alloc c0 failed') }
	c1 := fx.pt.alloc_page(false) or { panic('alloc c1 failed') }
	fx.pt.pages[c0].phash = fx.chashes[0]
	fx.pt.pages[c0].tok_count = fx.page_size
	fx.pt.pages[c1].phash = fx.chashes[1]
	fx.pt.pages[c1].tok_count = fx.page_size
	canon_pids := [c0, c1]
	_, inserted := fx.sched.radix_tree.insert_prefix_with_state_tracked(fx.prefix, canon_pids,
		fx.page_size, -1, 0)
	assert inserted.len == 2
	fx.pt.pin_pages(inserted)
	fx.pt.free_page(c0)
	fx.pt.free_page(c1)

	mut prompt := fx.prefix.clone()
	prompt << [u32(9001), u32(9002), u32(9003), u32(9004)]

	j1 := fx.sched.submit_request(SubmitReq{
		prompt_tokens:  prompt
		max_new_tokens: 2
	}) or { panic('j1 submit failed: ${err}') }
	assert c.imports == 2
	assert c.restores == 1
	assert fx.sched.radix_prefix_hits == 1
	assert fx.sched.jobs[0].id == j1
	assert fx.sched.jobs[0].page_ids == canon_pids, 'j1 must attach canonical.page_ids, got ${fx.sched.jobs[0].page_ids} vs ${canon_pids}'
	// Local alloc refs on new_pids must already be freed: only c0, c1 remain allocated.
	assert fx.pt.free_list.len == base_pages - 2, 'new_pids leaked during canonical swap: free=${fx.pt.free_list.len} expect=${base_pages - 2}'

	// Second job racing on the same prefix must hit canonical VRAM pages directly.
	j2 := fx.sched.submit_request(SubmitReq{
		prompt_tokens:  prompt
		max_new_tokens: 2
	}) or { panic('j2 submit failed: ${err}') }
	assert fx.sched.jobs[1].id == j2
	assert fx.sched.jobs[1].page_ids == canon_pids
	assert fx.sched.radix_prefix_hits == 2

	assert fx.sched.cancel_request(j1)
	assert fx.sched.cancel_request(j2)
	fx.sched.reset_radix_cache()
	assert fx.pt.free_list.len == base_pages, 'canonical race leaked KV pages: ${fx.pt.free_list.len}/${base_pages}'
	assert fx.sched.gdn_mgr.free_ids.len == base_slots, 'canonical race leaked GDN slots'
	assert count_race_active_slabs(&fx.sched.gdn_milestones) == 0, 'canonical race leaked milestone slabs'
}

fn test_prefix_disk_ensure_free_pages_fails_mid_promotion() {
	mut fx := new_disk_race_fixture('ensure_free_fail', 4, 2, 16)
	defer {
		fx.cleanup()
	}
	base_pages := fx.pt.free_list.len

	mut c := &RaceHookCounters{}
	fx.sched.set_kv_page_io_hooks(
		fn (pid int) ![]u8 {
			return error('unexpected export ${pid}')
		},
		fn [mut c] (pid int, data []u8) ! {
			_ = pid
			_ = data
			c.imports++
		},
	)
	fx.sched.set_milestone_hooks(
		fn (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
			return [i64(slot)], 1
		},
		fn (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) ! {},
		4,
		fx.gdn_bytes,
		fx.ple_bytes,
	)
	base_slots := fx.sched.gdn_mgr.free_ids.len

	// Hold 3 of 4 pages so ensure_free_pages(1) succeeds but ensure_free_pages(2) fails mid-promotion.
	h0 := fx.pt.alloc_page(true) or { panic('alloc h0') }
	h1 := fx.pt.alloc_page(false) or { panic('alloc h1') }
	h2 := fx.pt.alloc_page(false) or { panic('alloc h2') }
	assert fx.pt.free_list.len == 1

	mut prompt := fx.prefix.clone()
	prompt << [u32(9101), u32(9102)]
	jid := fx.sched.submit_request(SubmitReq{
		prompt_tokens:  prompt
		max_new_tokens: 2
	}) or { panic('submit should fall back cleanly when ensure_free_pages(2) fails: ${err}') }
	assert c.imports == 0, 'must not import pages when ensure_free_pages(2) fails'
	assert fx.sched.radix_prefix_hits == 0
	assert fx.sched.jobs[0].prefix_synced_len == 0
	assert fx.sched.jobs[0].seq_len == 0
	assert count_race_active_slabs(&fx.sched.gdn_milestones) == 0, 'failed ensure_free_pages leaked milestone slab'

	assert fx.sched.cancel_request(jid)
	fx.pt.free_page(h0)
	fx.pt.free_page(h1)
	fx.pt.free_page(h2)
	fx.sched.reset_radix_cache()
	assert fx.pt.free_list.len == base_pages, 'ensure_free failure leaked KV pages: ${fx.pt.free_list.len}/${base_pages}'
	assert fx.sched.gdn_mgr.free_ids.len == base_slots, 'ensure_free failure leaked GDN slots'
}

fn test_prefix_disk_import_failure_on_second_page_leaves_zero_leaks() {
	mut fx := new_disk_race_fixture('import_fail_k1', 8, 3, 16)
	defer {
		fx.cleanup()
	}
	base_pages := fx.pt.free_list.len

	mut c := &RaceHookCounters{}
	fx.sched.set_kv_page_io_hooks(
		fn (pid int) ![]u8 {
			return error('unexpected export ${pid}')
		},
		fn [mut c] (pid int, data []u8) ! {
			_ = pid
			_ = data
			c.imports++
			if c.imports == 2 {
				return error('injected import fault on page k=1')
			}
		},
	)
	fx.sched.set_milestone_hooks(
		fn (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
			return [i64(slot)], 1
		},
		fn (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) ! {},
		4,
		fx.gdn_bytes,
		fx.ple_bytes,
	)
	base_slots := fx.sched.gdn_mgr.free_ids.len

	mut prompt := fx.prefix.clone()
	prompt << [u32(9201), u32(9202)]
	jid := fx.sched.submit_request(SubmitReq{
		prompt_tokens:  prompt
		max_new_tokens: 2
	}) or { panic('submit should fall back cleanly on import fault: ${err}') }

	assert c.imports == 2, 'expected import to fail on second page (k=1), got ${c.imports}'
	assert fx.sched.radix_prefix_hits == 0
	assert fx.sched.jobs[0].prefix_synced_len == 0
	assert fx.sched.jobs[0].seq_len == 0
	assert fx.sched.jobs[0].page_ids.len == 0
	assert fx.pt.free_list.len == base_pages, 'partial import failure leaked page 0: ${fx.pt.free_list.len}/${base_pages}'
	assert count_race_active_slabs(&fx.sched.gdn_milestones) == 0, 'partial import failure leaked milestone slab'

	assert fx.sched.cancel_request(jid)
	fx.sched.reset_radix_cache()
	assert fx.pt.free_list.len == base_pages
	assert fx.sched.gdn_mgr.free_ids.len == base_slots
}

fn test_prefix_restore_pages_failure_after_milestone_keeps_prefix_synced_zero() {
	// Subcase 1: Disk-tier promotion path.
	{
		mut fx := new_disk_race_fixture('rest_pg_fail_disk', 8, 2, 16)
		defer {
			fx.cleanup()
		}
		base_pages := fx.pt.free_list.len

		mut c := &RaceHookCounters{}
		fx.sched.set_kv_page_io_hooks(
			fn (pid int) ![]u8 {
				return error('unexpected export ${pid}')
			},
			fn (pid int, data []u8) ! {},
		)
		fx.sched.set_milestone_hooks(
			fn (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
				return [i64(slot)], 1
			},
			fn [mut c] (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) ! {
				_ = slot
				_ = gdn_src
				_ = ple_src
				_ = hist
				_ = photon_len
				c.ms_restored++
			},
			4,
			fx.gdn_bytes,
			fx.ple_bytes,
		)
		base_slots := fx.sched.gdn_mgr.free_ids.len
		fx.sched.set_prefix_page_hooks(
			fn (slot int, page_ids []int, page_size int) ! {},
			fn [mut c] (slot int, page_ids []int, page_size int) ! {
				_ = slot
				_ = page_ids
				_ = page_size
				c.pg_restore_calls++
				return error('injected prefix page restore fault')
			},
		)

		mut prompt := fx.prefix.clone()
		prompt << [u32(9301), u32(9302)]
		jid := fx.sched.submit_request(SubmitReq{
			prompt_tokens:  prompt
			max_new_tokens: 2
		}) or { panic('submit should fall back cleanly on prefix page restore fault: ${err}') }

		assert c.ms_restored == 1, 'expected on_restore_milestone to succeed first'
		assert c.pg_restore_calls == 1, 'expected on_restore_prefix_pages to be invoked'
		assert fx.sched.radix_prefix_hits == 0
		assert fx.sched.jobs[0].prefix_synced_len == 0, 'prefix_synced_len must NOT be bumped after failed page restore'
		assert fx.sched.jobs[0].seq_len == 0
		assert fx.sched.jobs[0].page_ids.len == 0
		assert count_race_active_slabs(&fx.sched.gdn_milestones) == 0, 'disk restore page failure leaked milestone slab'

		assert fx.sched.cancel_request(jid)
		fx.sched.reset_radix_cache()
		assert fx.pt.free_list.len == base_pages, 'disk restore page failure leaked KV pages: ${fx.pt.free_list.len}/${base_pages}'
		assert fx.sched.gdn_mgr.free_ids.len == base_slots, 'disk restore page failure leaked GDN slots'
	}

	// Subcase 2: VRAM radix-hit path.
	{
		mut cs := config.new_config_store(config.RuntimeConfig{
			max_batch_size:        4
			page_size:             16
			chunk_size:            64
			draft_tokens:          0
			mtp_draft_tokens:      0
			uniprefill_keep_ratio: 1.0
		})
		mut pt := kv_core.new_page_table(8, 16, false, false)
		mut st := store.new_mmap_store('', 1024)
		mut sa := new_scheduler(cs, unsafe { &st }, &pt)
		sa.set_dry_run_accept_cap(0)
		base_pages := pt.free_list.len

		mut c := &RaceHookCounters{}
		sa.set_milestone_hooks(
			fn (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
				return [i64(slot)], 1
			},
			fn [mut c] (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) ! {
				_ = slot
				_ = gdn_src
				_ = ple_src
				_ = hist
				_ = photon_len
				c.ms_restored++
			},
			4,
			32,
			16,
		)
		base_slots := sa.gdn_mgr.free_ids.len
		sa.set_prefix_page_hooks(
			fn (slot int, page_ids []int, page_size int) ! {},
			fn [mut c] (slot int, page_ids []int, page_size int) ! {
				_ = slot
				_ = page_ids
				_ = page_size
				c.pg_restore_calls++
				return error('injected vram prefix page restore fault')
			},
		)

		prefix := race_test_prompt(750, 32)
		mut prompt := prefix.clone()
		prompt << [u32(9401), u32(9402)]
		_ := sa.submit_request(SubmitReq{
			prompt_tokens:  prompt
			max_new_tokens: 2
		}) or { panic('seed submit failed: ${err}') }
		for _ in 0 .. 20 {
			_ = sa.step_batch() or { panic('seed step failed: ${err}') }
			if sa.jobs.len == 0 {
				break
			}
		}
		assert sa.radix_tree.cached_pages() == 2

		jid := sa.submit_request(SubmitReq{
			prompt_tokens:  prompt
			max_new_tokens: 2
		}) or { panic('vram hit fallback submit failed: ${err}') }
		assert c.ms_restored == 1
		assert c.pg_restore_calls == 1
		assert sa.radix_prefix_hits == 0
		assert sa.jobs[0].prefix_synced_len == 0, 'vram prefix_synced_len must NOT be bumped after failed page restore'
		assert sa.jobs[0].seq_len == 0
		assert sa.jobs[0].page_ids.len == 0

		assert sa.cancel_request(jid)
		sa.reset_radix_cache()
		assert pt.free_list.len == base_pages, 'vram restore page failure leaked KV pages: ${pt.free_list.len}/${base_pages}'
		assert sa.gdn_mgr.free_ids.len == base_slots, 'vram restore page failure leaked GDN slots'
		assert count_race_active_slabs(&sa.gdn_milestones) == 0, 'vram restore page failure leaked milestone slabs'
	}
}
