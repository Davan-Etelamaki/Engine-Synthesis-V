// Focused regression proofs for scheduler review fixes: exact-length staged draft
// transfer for non-power-of-two counts (3, 5, 7), post-done copy UAF prevention,
// prefix_ring_wiring with slot != ckpt_id, prefix-attach VRAM rollback on failure,
// async H2D host-tier restore parity, and SharedGraphPoolGuard key/shape invariants.
module core

import config
import contracts
import cuda
import draft.store
import kv.core as kv_core

fn make_review_test_scheduler(num_pages int, page_size int) Scheduler {
	mut pt := &kv_core.PageTable{}
	unsafe {
		*pt = kv_core.new_page_table(num_pages, page_size, false, false)
	}
	cfg_store := config.new_config_store(config.RuntimeConfig{
		page_size:      page_size
		chunk_size:     page_size
		max_batch_size: 4
		max_seq_len:    1024
	})
	return new_scheduler(cfg_store, &store.MmapStore{}, pt)
}

fn test_stage_transfer_draft_tokens_non_power_of_two_exact_length() {
	mut s := make_review_test_scheduler(8, 4)
	for proposed in [3, 5, 7] {
		mut src := []u32{cap: proposed}
		for i in 0 .. proposed {
			src << u32(0x10203000 + proposed * 100 + i)
		}
		out := s.stage_transfer_draft_tokens(42, src) or {
			assert false, 'stage_transfer_draft_tokens(${proposed}) failed: ${err}'
			return
		}
		assert out.len == proposed
		for i in 0 .. proposed {
			assert out[i] == src[i]
		}
	}
}

fn test_post_done_copy_does_not_insert_freed_pages_into_radix_tree() {
	for disable_pc in [false, true] {
		mut s := make_review_test_scheduler(16, 4)
		s.set_forward_fn(fn (inp ForwardVerifyInput) !ForwardVerifyOutput {
			return ForwardVerifyOutput{
				next_token: u32(99)
			}
		})
		jid := s.submit_request(SubmitReq{
			prompt_tokens:        [u32(10), 11, 12, 13, 14]
			max_new_tokens:       3
			disable_prefix_cache: disable_pc
		}) or {
			assert false, 'submit_request failed: ${err}'
			return
		}
		assert jid > 0
		for _ in 0 .. 12 {
			outs := s.step_batch() or {
				assert false, 'step_batch failed: ${err}'
				return
			}
			if outs.any(it.finished) {
				break
			}
		}
		assert s.completed_jobs == 1
		if disable_pc {
			assert s.pt.vram_free_count() == 16
			assert s.radix_tree.cached_pages() == 0
		} else {
			// Every page referenced by radix_tree must be live and pinned (ref_count > 0);
			// post-done archival must never insert freed/unpinned decode pages.
			for node in s.radix_tree.nodes {
				if node.alive && node.page_id >= 0 {
					assert s.pt.pages[node.page_id].state != .free_page
					assert s.pt.pages[node.page_id].ref_count > 0
				}
			}
			// Only the 1 pinned prefill page (tokens[0..4]) may be cached, not the freed 2nd page.
			assert s.radix_tree.cached_pages() <= 1
			assert s.pt.vram_free_count() == 16 - s.radix_tree.cached_pages()
		}
	}
}

fn test_prefix_ring_wiring_uses_ckpt_id_not_slot() {
	mut s := make_review_test_scheduler(8, 4)
	s.gdn_milestones.configure_slabs(8, 16, 16)
	mut exported := map[int][]u8{}
	mut imported := map[int][]u8{}
	exported_ref := &exported
	imported_ref := &imported
	s.set_kv_page_io_hooks(fn [exported_ref] (pid int) ![]u8 {
		return unsafe { (*exported_ref)[pid] or { return error('missing export pid=${pid}') } }
	}, fn [imported_ref] (pid int, data []u8) ! {
		unsafe {
			(*imported_ref)[pid] = data.clone()
		}
	})

	p0 := s.pt.alloc_page(false) or { panic(err) }
	p1 := s.pt.alloc_page(false) or { panic(err) }
	exported[p0] = [u8(0xAA), 0xBB, 0xCC, 0xDD]
	exported[p1] = [u8(0x11), 0x22, 0x33, 0x44]

	// Allocate milestone slab at ckpt_id=5 while job gdn_slot=0 has NO slab.
	ckpt_id := 5
	slot := 0
	mut slab := s.gdn_milestones.alloc_slot(ckpt_id, 8, []i64{}, 0) or {
		assert false, 'alloc_slot(${ckpt_id}) failed'
		return
	}
	assert s.gdn_milestones.get_slot(slot) == none
	mut gdn_pattern := []u8{len: 16, init: u8(0x30 + index)}
	mut ple_pattern := []u8{len: 16, init: u8(0x70 + index)}
	unsafe {
		vmemcpy(slab.gdn_ptr, gdn_pattern.data, 16)
		vmemcpy(slab.ple_ptr, ple_pattern.data, 16)
	}

	toks := [u32(1), 2, 3, 4, 5, 6, 7, 8]
	assert s.capture_prefix_ring_record(ckpt_id, slot, [p0, p1], 4, toks)

	// Poison slab bytes and verify restore_prefix_ring_record restores exact bytes.
	unsafe {
		vmemset(slab.gdn_ptr, 0, 16)
		vmemset(slab.ple_ptr, 0, 16)
	}
	d0 := s.pt.alloc_page(false) or { panic(err) }
	d1 := s.pt.alloc_page(false) or { panic(err) }
	exported[d0] = [u8(0), 0, 0, 0]
	exported[d1] = [u8(0), 0, 0, 0]
	assert s.restore_prefix_ring_record(ckpt_id, [d0, d1])
	assert imported[d0] == exported[p0]
	assert imported[d1] == exported[p1]
	mut gdn_got := []u8{len: 16}
	mut ple_got := []u8{len: 16}
	unsafe {
		vmemcpy(gdn_got.data, slab.gdn_ptr, 16)
		vmemcpy(ple_got.data, slab.ple_ptr, 16)
	}
	assert gdn_got == gdn_pattern
	assert ple_got == ple_pattern
}

fn test_prefix_attach_rolls_back_restored_vram_pages_on_failure() {
	mut s := make_review_test_scheduler(8, 4)
	s.pt.configure_host_kv(4096, 8)
	s.set_milestone_hooks(fn (slot int, gdn_ptr voidptr, ple voidptr) !([]i64, int) {
		return []i64{}, 0
	}, fn (slot int, gdn_ptr voidptr, ple voidptr, hist []i64, plen int) ! {
		return error('injected milestone restore failure')
	}, 4, 16, 16)

	// Populate a host-offloaded prefix page and radix entry pointing to it.
	phash := u64(0x9876543210fedcba)
	payload := []u8{len: 16, init: u8(index + 1)}
	s.pt.host_kv_pool.put_page(phash, 0, payload) or { panic(err) }
	s.pt.host_kv_pool.set_page_phash(phash, 0, phash)

	toks := [u32(100), 101, 102, 103, 104, 105]
	// Insert a 1-page prefix with offloaded page_id=-1 and a live milestone slab.
	_ = s.gdn_milestones.alloc_slot(1, 4, []i64{}, 0) or { panic('alloc_slot failed') }
	_ = s.radix_tree.insert_prefix_with_state(toks[..4], [0], 4, 1, 0)
	m0 := s.radix_tree.match_prefix_full(toks, 4)
	assert m0.node_indices.len == 1
	nidx := m0.node_indices[0]
	s.radix_tree.nodes[nidx].page_id = -1
	s.radix_tree.nodes[nidx].offloaded_phash = phash

	jid := s.submit_request(SubmitReq{
		prompt_tokens:  toks
		max_new_tokens: 2
	}) or { panic(err) }
	assert jid > 0
	// Ensure job has a valid gdn_slot so it reaches on_restore_milestone and fails.
	s.jobs[0].gdn_slot = 0

	free_before := s.pt.vram_free_count()
	ok := s.try_attach_cached_prefix_to_waiter(0, 4)
	assert !ok
	// Every VRAM page restored by restore_host_kv_page must be freed on failure.
	assert s.pt.vram_free_count() == free_before
}

fn test_restore_host_kv_page_async_h2d_tier_parity() {
	mut s := make_review_test_scheduler(8, 4)
	s.pt.configure_host_kv(4096, 8)
	// Demote a real page to RAM/host_kv_pool so both ram_pages and host_kv_pool hold it.
	orig_pid := s.pt.alloc_page(false) or { panic(err) }
	s.pt.pages[orig_pid].data = []u8{len: 16, init: u8(0x40 + index)}
	s.pt.pages[orig_pid].tok_count = 4
	s.pt.pages[orig_pid].ref_count = 0
	phash := s.pt.demote_to_ram(orig_pid) or { panic(err) }
	assert s.pt.host_kv_pool.has_page(phash, 0)
	assert phash in s.pt.ram_pages

	mut finish_called := [0]
	s.set_kv_host_stage_hooks(fn () !HostKvStage {
		return HostKvStage{
			dev: unsafe { nil }
		}
	}, fn [mut finish_called] (pid int, nbytes u64) ! {
		finish_called[0]++
		if pid < 0 || nbytes == 0 {
			return error('invalid finish args')
		}
	})

	hits_before := s.pt.prefix_ram_hits
	restores_before := s.pt.restores
	pid := s.restore_host_kv_page(phash, false) or {
		assert false, 'restore_host_kv_page failed: ${err}'
		return
	}
	assert pid >= 0
	assert finish_called[0] == 1
	assert !s.pt.host_kv_pool.has_page(phash, 0)
	assert phash !in s.pt.ram_pages
	assert s.pt.prefix_ram_hits == hits_before + 1
	assert s.pt.restores == restores_before + 1
}

fn test_shared_graph_pool_guard_full_key_and_shapes() {
	mut g := contracts.new_shared_graph_pool_guard(0, 0x1001, 0x2002, 512, 4, [0, 2]) or {
		assert false, 'new_shared_graph_pool_guard failed: ${err}'
		return
	}
	g.capture_key = 'mode=decode'
	d1 := g.request_capture(16, 0x1001, 0x2002) or { panic(err) }
	assert d1.should_capture && !d1.cache_hit && d1.graph_id == 1
	assert g.captured_shapes[16] == d1.graph_id

	// Different capture_key with same token_count must NOT collide with d1.
	g.capture_key = 'mode=verify'
	d2 := g.request_capture(16, 0x1001, 0x2002) or { panic(err) }
	assert d2.should_capture && !d2.cache_hit && d2.graph_id == 2
	assert d2.graph_id != d1.graph_id

	// Same capture_key hits cache.
	g.capture_key = 'mode=decode'
	d3 := g.request_capture(16, 0x1001, 0x2002) or { panic(err) }
	assert d3.cache_hit && d3.graph_id == d1.graph_id
	g.validate_pool_invariants() or {
		assert false, 'validate_pool_invariants failed: ${err}'
	}
}

fn test_enqueue_post_done_snapshot_skips_empty_payload_and_keeps_real_payload() {
	mut s := make_review_test_scheduler(8, 4)
	job := Job{
		id:     77
		tokens: [u32(10), 11, 12, 13]
	}
	// Empty page_ids and empty state bytes must not enqueue a hollow copy.
	s.enqueue_post_done_snapshot(&job, 'stop', []int{}, []u8{})
	assert s.deferred_copies.pending.len == 0
	s.finalize_step_batch_epilogue(0, 1_000_000, 0, 0, 0, 0, 0, 0, 0, 0, 4)
	assert s.deferred_copies.committed_count == 0
	assert s.deferred_copies.bytes_copied == 0
	assert s.host_chats.len() == 0

	// Real state bytes must still enqueue and drain into host_chats.
	payload := [u8(0x11), 0x22, 0x33, 0x44]
	s.enqueue_post_done_snapshot(&job, 'stop', []int{}, payload)
	assert s.deferred_copies.pending.len == 1
	s.finalize_step_batch_epilogue(0, 1_000_000, 0, 0, 0, 0, 0, 0, 0, 0, 4)
	assert s.deferred_copies.pending.len == 0
	assert s.deferred_copies.committed_count == 1
	assert s.deferred_copies.bytes_copied == u64(payload.len * 2)
	assert s.host_chats.len() == 1
}

fn test_gpu_health_check_stall_should_log_edge_and_rate_limit() {
	mut probe := cuda.new_gpu_health_probe(5, 10, false, '')
	base_ns := i64(1_000_000_000_000)
	sec_ns := i64(1_000_000_000)
	probe.set_active_requests(2)
	probe.set_activity_ns(base_ns)

	// Before stall threshold: no log.
	log0, el0, act0 := probe.check_stall_should_log_at(base_ns + 9 * sec_ns)
	assert !log0 && el0 == 0.0 && act0 == 2

	// If check_stall_at transitioned to .stalled first, the first stderr check still logs once.
	assert probe.check_stall_at(base_ns + 10 * sec_ns)
	log1, el1, act1 := probe.check_stall_should_log_at(base_ns + 12 * sec_ns)
	assert log1 && el1 >= 11.9 && el1 <= 12.1 && act1 == 2
	assert probe.snapshot().stall_count == 1

	// Within 30s window: suppressed.
	log2, el2, act2 := probe.check_stall_should_log_at(base_ns + 41 * sec_ns)
	assert !log2 && el2 >= 40.9 && el2 <= 41.1 && act2 == 2

	// At 30s elapsed since previous log: logs again without bumping stall_count.
	log3, el3, act3 := probe.check_stall_should_log_at(base_ns + 42 * sec_ns)
	assert log3 && el3 >= 41.9 && el3 <= 42.1 && act3 == 2
	assert probe.snapshot().stall_count == 1

	// Activity clears stall and resets rate-limit so a new stall logs immediately.
	probe.record_activity()
	probe.set_activity_ns(base_ns + 50 * sec_ns)
	log4, el4, act4 := probe.check_stall_should_log_at(base_ns + 60 * sec_ns)
	assert log4 && el4 >= 9.9 && el4 <= 10.1 && act4 == 2
	assert probe.snapshot().stall_count == 2
}

struct DraftTransferSuffixProbe {
mut:
	draft_lens []int
	reply_tok  u32 = 10
}

fn test_draft_transfer_suffix_failed_pair_suppression() {
	mut pt := kv_core.new_page_table(16, 16, false, false)
	mut st := store.new_mmap_store('', 2048)
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size:        4
		page_size:             16
		chunk_size:            64
		draft_tokens:          4
		hybrid_tokens:         4
		mtp_draft_tokens:      0
		gs_mmap_enabled:       false
		suffix_replay_enabled: false
	})
	mut sa := new_scheduler(cs, unsafe { &st }, &pt)
	for _ in 0 .. 5 {
		sa.suffix_drafter.ingest([u32(10), 20, 30, 40, 50])
		sa.suffix_drafter.ingest([u32(11), 21, 31, 41, 51])
	}
	mut probe := &DraftTransferSuffixProbe{
		reply_tok: 20
	}
	sa.set_forward_fn(fn [mut probe] (r ForwardVerifyInput) !ForwardVerifyOutput {
		if !r.is_prefill {
			probe.draft_lens << r.draft_tokens.len
		}
		return ForwardVerifyOutput{
			accepted_count: 0
			next_token:     probe.reply_tok
		}
	})
	j1 := sa.submit_request(SubmitReq{
		prompt_tokens:  [u32(10), 20, 10]
		max_new_tokens: 4
		temperature:    0.7
	}) or { panic(err) }
	_ = sa.step_batch() or { panic(err) }
	_ = sa.step_batch() or { panic(err) }
	assert probe.draft_lens.len == 1 && probe.draft_lens[0] > 0
	assert sa.failed_pairs.is_failed_pair(10, 20)
	sa.preempt_job(j1) or { panic(err) }

	probe.draft_lens.clear()
	j2 := sa.submit_request(SubmitReq{
		prompt_tokens:  [u32(10), 20]
		max_new_tokens: 4
		temperature:    0.7
	}) or { panic(err) }
	_ = sa.step_batch() or { panic(err) }
	j2_idx := sa.find_job_idx(j2)
	assert j2_idx >= 0 && sa.jobs[j2_idx].tokens.len == 2
	_ = sa.step_batch() or { panic(err) }
	assert probe.draft_lens.len == 1 && probe.draft_lens[0] == 0
	sa.preempt_job(j2) or { panic(err) }

	probe.draft_lens.clear()
	probe.reply_tok = 21
	j3 := sa.submit_request(SubmitReq{
		prompt_tokens:  [u32(11), 21]
		max_new_tokens: 4
		temperature:    0.7
	}) or { panic(err) }
	_ = sa.step_batch() or { panic(err) }
	_ = sa.step_batch() or { panic(err) }
	assert probe.draft_lens.len == 1 && probe.draft_lens[0] > 0
	sa.preempt_job(j3) or { panic(err) }

	sa.reset_radix_cache()
	probe.draft_lens.clear()
	probe.reply_tok = 20
	_ := sa.submit_request(SubmitReq{
		prompt_tokens:  [u32(10), 20]
		max_new_tokens: 4
		temperature:    0.7
	}) or { panic(err) }
	_ = sa.step_batch() or { panic(err) }
	_ = sa.step_batch() or { panic(err) }
	assert probe.draft_lens.len == 1 && probe.draft_lens[0] > 0
}
