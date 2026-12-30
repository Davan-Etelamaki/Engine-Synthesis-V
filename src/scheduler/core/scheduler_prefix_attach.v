module core

import contracts
import kv.core as kv_core
import sync.stdatomic
import time

fn is_transient_prefix_restore_error(msg string) bool {
	low := msg.to_lower()
	return low.contains('oom') || low.contains('out of memory') || low.contains('no free')
		|| low.contains('slot busy') || low.contains('slot exhausted')
		|| low.contains('temporar') || low.contains('retry') || low.contains('busy')
		|| low.contains('device busy') || low.contains('stream_synchronize')
		|| low.contains('alloc') || low.contains('capacity') || low.contains('pool full')
}

fn (mut s Scheduler) drain_evicted_milestone_ckpts() {
	for cid in s.gdn_milestones.drain_evicted_ckpts() {
		if cid >= 0 && !s.gdn_milestones.contains(cid) {
			s.clear_gdn_checkpoint_and_ring(cid)
		}
	}
}

fn (mut s Scheduler) try_attach_cached_prefix_to_waiter(job_idx int, ps int) bool {
	if job_idx < 0 || job_idx >= s.jobs.len || ps <= 0 {
		return false
	}
	j := s.jobs[job_idx]
	if j.seq_len != 0 || j.prompt_left <= 0 || j.disable_prefix_cache || j.snapshot_id >= 0
		|| j.tokens.len <= ps {
		return false
	}
	prefix_keys := if j.radix_tokens.len > 0 { j.radix_tokens } else { j.tokens }
	m := s.radix_tree.match_prefix_full(prefix_keys, ps)
	if m.matched_tokens < ps {
		return false
	}
	mut skip_toks := if s.on_restore_milestone != none {
		if m.matched_tokens < m.gdn_matched_tokens {
			m.matched_tokens
		} else {
			m.gdn_matched_tokens
		}
	} else {
		m.matched_tokens
	}
	skip_toks = (skip_toks / ps) * ps
	max_skip := ((j.tokens.len - 1) / ps) * ps
	if skip_toks > max_skip {
		skip_toks = max_skip
	}
	if skip_toks < ps {
		return false
	}
	num_pages := contracts.kv_page_index_bound(skip_toks, ps)
	if num_pages <= 0 || num_pages > m.page_ids.len {
		return false
	}
	mut prefix_pids := m.page_ids[..num_pages].clone()
	mut restored_pids := []int{}
	mut imported_pids := []int{}
	// Release the temporary allocation ref acquired by restore_host_kv_page on every
	// exit path: on failure paths this frees the restored VRAM page back to free_list
	// (0 leaks); on success attach_prefix_pages holds the sequence's live ref.
	defer {
		for rpid in restored_pids {
			was_live := rpid >= 0 && rpid < s.pt.pages.len && s.pt.pages[rpid].state != .free_page
			s.pt.free_page(rpid)
			// When was_live is true and free_page drops ref_count 1->0, reset_page_to_free
			// already invokes pt.on_free_page(rpid) once (pagetable_ops.v:232-233).
			// Only invoke manually here if the page was already .free_page before free_page.
			if !was_live && rpid in imported_pids && rpid >= 0 && rpid < s.pt.pages.len
				&& s.pt.pages[rpid].ref_count == 0 && s.pt.on_free_page != unsafe { nil } {
				s.pt.on_free_page(rpid)
			}
		}
	}
	for i in 0 .. num_pages {
		pid := prefix_pids[i]
		if pid < 0 || pid >= s.pt.pages.len || s.pt.pages[pid].state == .free_page {
			nidx := if i < m.node_indices.len { m.node_indices[i] } else { -1 }
			if nidx > 0 && nidx < s.radix_tree.nodes.len
				&& s.radix_tree.nodes[nidx].offloaded_phash != 0 {
				phash := s.radix_tree.nodes[nidx].offloaded_phash
				restored_pid := s.restore_host_kv_page(phash, false) or {
					eprintln('[scheduler] WARN: prefix host page restore failed job=${j.id} nidx=${nidx} phash=${phash}: ${err.msg()}')
					return false
				}
				restored_pids << restored_pid
				if imp_fn := s.on_import_kv_page {
					mut page_bytes := []u8{}
					if restored_pid >= 0 && restored_pid < s.pt.pages.len
						&& s.pt.pages[restored_pid].data.len > 0 {
						page_bytes = s.pt.pages[restored_pid].data
					} else {
						payloads, _, _ := s.pt.load_offloaded_prefix_pages_batch([phash])
						if payloads.len == 1 && payloads[0].len > 0 {
							page_bytes = payloads[0]
						}
					}
					if page_bytes.len == 0 {
						eprintln('[scheduler] WARN: waiter prefix page bytes missing after restore job=${j.id} nidx=${nidx} pid=${restored_pid} phash=${phash}')
						return false
					}
					imp_fn(restored_pid, page_bytes) or {
						eprintln('[scheduler] WARN: waiter prefix page import failed job=${j.id} nidx=${nidx} pid=${restored_pid} phash=${phash}: ${err.msg()}')
						return false
					}
					imported_pids << restored_pid
				}
				prefix_pids[i] = restored_pid
			} else {
				eprintln('[scheduler] WARN: prefix page unavailable without offloaded phash job=${j.id} pid=${pid} i=${i} nidx=${nidx}')
				return false
			}
		}
	}
	// Consistency with the fast prefix matcher for the same live prefix keys.
	mp_matched, mp_pids := s.radix_tree.match_prefix(prefix_keys, ps)
	if mp_matched < skip_toks || mp_pids.len < num_pages {
		return false
	}
	last_nidx := if num_pages - 1 < m.node_indices.len { m.node_indices[num_pages - 1] } else { -1 }
	if last_nidx > 0 && s.host_chats.len() > 0 {
		chat_key := 'job_${j.id}'
		if frame := kv_core.get_radix_cold_frame(mut s.host_chats, chat_key, &s.radix_tree, last_nidx) {
			if frame.kv_bytes.len == 0 && frame.index_bytes.len == 0
				&& frame.recurrent_bytes.len == 0 {
				eprintln('[scheduler_prefix_attach] WARN: cold prefix frame empty job=${j.id} node=${last_nidx}')
			}
		} else {
			err_msg := err.msg()
			if !err_msg.contains('missing chat_id') {
				eprintln('[scheduler_prefix_attach] WARN: cold prefix frame verification failed job=${j.id} node=${last_nidx}: ${err_msg}')
				return false
			}
		}
	}
	for i in 0 .. num_pages {
		if mp_pids[i] >= 0 && mp_pids[i] < s.pt.pages.len
			&& s.pt.pages[mp_pids[i]].state != .free_page {
			prefix_pids[i] = mp_pids[i]
		}
	}
	if rest_fn := s.on_restore_milestone {
		if j.gdn_slot < 0 || m.gdn_checkpoint_id < 0 {
			return false
		}
		slab := s.gdn_milestones.get_slot_pinned(m.gdn_checkpoint_id) or { return false }
		defer {
			s.gdn_milestones.unpin_slot(m.gdn_checkpoint_id)
		}
		if slab.seq_len != skip_toks {
			return false
		}
		// Attach prefix pages before mutating GDN/page slot state; on any restore
		// failure, roll back the page-table attachment so no partial state leaks.
		s.pt.attach_prefix_pages(j.id, prefix_pids, skip_toks) or {
			eprintln('[scheduler] WARN: attach_prefix_pages failed job=${j.id} skip_toks=${skip_toks} ctx=waiter_prefix: ${err.msg()}')
			return false
		}
		rest_fn(j.gdn_slot, slab.gdn_ptr, slab.ple_ptr, slab.slot_id_hist,
			slab.photon_coarse_len) or {
			s.pt.free_sequence(j.id)
			eprintln('[scheduler] ERROR: waiter milestone restore failed; rolled back prefix pages job=${j.id} slot=${j.gdn_slot} skip_toks=${skip_toks}: ${err.msg()}')
			return false
		}
		if rest_pg_fn := s.on_restore_prefix_pages {
			rest_pg_fn(j.gdn_slot, prefix_pids, ps) or {
				s.pt.free_sequence(j.id)
				if !is_transient_prefix_restore_error(err.msg())
					&& s.gdn_milestones.evict_slot_if_unpinned(m.gdn_checkpoint_id, true) {
					s.clear_gdn_checkpoint_and_ring(m.gdn_checkpoint_id)
				}
				eprintln('[scheduler] ERROR: waiter prefix page restore failed; rolled back prefix pages job=${j.id} slot=${j.gdn_slot} skip_toks=${skip_toks} pages=${prefix_pids.len}: ${err.msg()}')
				return false
			}
		}
		if (m.gdn_checkpoint_id in s.prefix_ring_records) && !s.restore_prefix_ring_record(m.gdn_checkpoint_id, prefix_pids) {
			eprintln('[scheduler] ERROR: waiter prefix ring restore failed ckpt=${m.gdn_checkpoint_id} job=${j.id}; rolling back prefix restore')
			s.pt.free_sequence(j.id)
			return false
		}
		for k, rpid in prefix_pids {
			off := k * ps
			mut end := off + ps
			if end > skip_toks {
				end = skip_toks
			}
			if off < end && off < j.tokens.len {
				key_end := if end > j.tokens.len { j.tokens.len } else { end }
				s.pt.set_page_token_key(rpid, j.tokens[off..key_end]) or {
					eprintln('[scheduler] WARN: page token key store failed job=${j.id} pid=${rpid}: ${err}')
				}
			}
			s.pt.index_page_retrieval_bounds(rpid) or {
				eprintln('[scheduler] WARN: retrieval bounds index failed job=${j.id} pid=${rpid}: ${err}')
			}
		}
	} else {
		s.pt.attach_prefix_pages(j.id, prefix_pids, skip_toks) or {
			eprintln('[scheduler] WARN: attach_prefix_pages failed job=${j.id} skip_toks=${skip_toks} ctx=waiter_prefix: ${err.msg()}')
			return false
		}
	}
	mut wj := &s.jobs[job_idx]
	wj.page_ids = prefix_pids.clone()
	wj.seq_len = skip_toks
	wj.prefill_ingested = skip_toks
	wj.prefix_synced_len = skip_toks
	wj.prompt_left = wj.tokens.len - skip_toks
	wj.kv_noop_limit = prefix_pids.len * ps
	wj.sam.rewind_to(wj.tokens[..skip_toks])
	wj.sam_ingested = skip_toks
	wj.suffix_idx.update(wj.tokens[..skip_toks])
	if num_pages - 1 < m.node_indices.len {
		ckpt_nidx := m.node_indices[num_pages - 1]
		if ckpt_nidx > 0 && ckpt_nidx < s.radix_tree.nodes.len
			&& s.radix_tree.nodes[ckpt_nidx].alive {
			s.radix_tree.nodes[ckpt_nidx].reuse_hits++
		}
	}
	s.radix_prefix_hits++
	stdatomic.add_i64(&s.radix_prefix_tokens, skip_toks)
	s.prefix_coalesce_hits++
	return true
}

fn (mut s Scheduler) ensure_free_pages(need int) bool {
	return s.ensure_free_pages_for(need, 0)
}

fn (mut s Scheduler) ensure_free_pages_for(need int, protect_jid int) bool {
	if protect_jid != 0 {
		return s.ensure_free_pages_protecting(need, [protect_jid])
	}
	return s.ensure_free_pages_protecting(need, []int{})
}

// maybe_reclaim_vmm_slabs releases physically-free VMM slabs only when the
// allocation actually needs free pages. The normal growth path (free_list has
// enough pages) skips the O(layers*pages) reclaim scan entirely.
fn (mut s Scheduler) maybe_reclaim_vmm_slabs(need int) {
	if s.pt.free_list.len >= need || s.pt.vmm_pool.slab_bytes == 0 {
		return
	}
	s.vmm_slabs_reclaimed += u64(s.pt.reclaim_free_vmm_slabs())
}

fn (mut s Scheduler) ensure_free_pages_protecting(need int, protect_jids []int) bool {
	if s.pt.free_list.len >= need {
		return true
	}
	s.maybe_reclaim_vmm_slabs(need)
	pressure_target := s.cluster_ctrl.residency.active_model_id
	vram_adjusted := s.cluster_ctrl.on_vram_pressure(s.cluster_ctrl.residency.vram_reserve_mb,
		pressure_target, time.now().unix())
	if vram_adjusted {
		eprintln('[scheduler] INFO: vram pressure handler adjusted residency reserve_mb=${s.cluster_ctrl.residency.vram_reserve_mb} need_pages=${need}')
	}
	for s.pt.free_list.len < need && s.radix_tree.cached_pages() > 0 {
		deficit := need - s.pt.free_list.len
		if exp_fn := s.on_export_kv_page {
			if s.pt.max_ram_bytes > 0 || s.pt.disk_tier != unsafe { nil } {
				rt_ptr := &s.radix_tree
				victims := s.radix_tree.evict_vram_lru_to_offload(deficit, fn [rt_ptr] (nidx int, bh u64) u64 {
					h := rt_ptr.node_chained_hash(nidx)
					return if h != 0 { h } else { bh }
				})
				if victims.len == 0 {
					break
				}
				for v in victims {
					phash := s.radix_tree.nodes[v.node_idx].offloaded_phash
					mut offloaded_ok := false
					if data := exp_fn(v.page_id) {
						_ = s.cluster_ctrl.check_kv_p2p_offload(u64(v.page_id) * 4096, u64(data.len))
						mut stored := true
						s.pt.store_offloaded_prefix_page(phash, data) or {
							stored = false
						}
						if stored
							&& (phash in s.pt.ram_pages || (s.pt.disk_tier != unsafe { nil } && phash in s.pt.disk_pages)) {
							offloaded_ok = true
						}
					}
					s.pt.unpin_pages([v.page_id])
					if !offloaded_ok {
						s.radix_tree.drop_offloaded_node(v.node_idx)
						if v.gdn_checkpoint_id >= 0 {
							s.evict_gdn_milestone_and_ring(v.gdn_checkpoint_id)
						}
					}
				}
				continue
			}
		}
		if !s.radix_tree.portfolio_evict_enabled {
			gres := s.radix_tree.evict_vram_gdsf(deficit, kv_core.GdsfEvictConfig{})
			if gres.victims.len == 0 {
				break
			}
			for v in gres.victims {
				s.pt.unpin_pages([v.page_id])
				if v.gdn_checkpoint_id >= 0 {
					s.evict_gdn_milestone_and_ring(v.gdn_checkpoint_id)
				}
			}
			continue
		}
		ev_pages, ev_ckpts := s.radix_tree.evict_lru_with_checkpoints(deficit)
		if ev_pages.len == 0 {
			break
		}
		s.pt.unpin_pages(ev_pages)
		for cid in ev_ckpts {
			s.evict_gdn_milestone_and_ring(cid)
		}
	}
	if s.pt.free_list.len >= need {
		return true
	}
	// Offload-aware VRAM pressure relief: GDSF victim first, then LRU.
	// Use zero-filter fast path when protect_jids is empty; never demote protected
	// jobs' pages, and stop immediately if a demotion does not reclaim any free_list page.
	for s.pt.free_list.len < need {
		before_free := s.pt.free_list.len
		if protect_jids.len == 0 {
			if gdsf_pid := s.pt.evict_vram_gdsf_to_ram(kv_core.GdsfEvictConfig{}) {
				if gdsf_pid < 0 || s.pt.free_list.len <= before_free {
					break
				}
			} else if lru_pid := s.pt.evict_lru_to_ram() {
				if lru_pid < 0 || s.pt.free_list.len <= before_free {
					break
				}
			} else {
				break
			}
		} else {
			if gdsf_pid := s.pt.evict_vram_gdsf_to_ram_excluding(kv_core.GdsfEvictConfig{}, protect_jids) {
				if gdsf_pid < 0 || s.pt.free_list.len <= before_free {
					break
				}
			} else if lru_pid := s.pt.evict_lru_to_ram_excluding(protect_jids) {
				if lru_pid < 0 || s.pt.free_list.len <= before_free {
					break
				}
			} else {
				break
			}
		}
	}
	if s.pt.free_list.len >= need {
		return true
	}
	if mut bmgr := s.active_braid_mgr() {
		if s.jobs.len > 1 {
			used_blocks := s.pt.pages.len - s.pt.free_list.len
			valve_rids := bmgr.check_lru_safety_valve(used_blocks, s.pt.pages.len)
			for rid in valve_rids {
				if s.pt.free_list.len >= need || s.jobs.len <= 1 {
					break
				}
				if jid := parse_braid_job_id(rid) {
					if jid in protect_jids {
						continue
					}
					if _ := s.preempt_job(jid) {
						s.braid_evictions++
					}
				}
			}
			for s.pt.free_list.len < need && s.jobs.len > 1 {
				cand := bmgr.select_eviction(.vram) or { break }
				jid := parse_braid_job_id(cand.req_id) or { break }
				if jid in protect_jids {
					break
				}
				t0 := time.now().unix_micro()
				s.preempt_job(jid) or {
					eprintln('[scheduler_prefix_attach] WARN: preempt_job(${jid}) failed: ${err}')
					break
				}
				elapsed_us := f64(time.now().unix_micro() - t0)
				bmgr.ml.update_observed(cand.to_tier, 1, elapsed_us)
				s.braid_evictions++
			}
		}
	}
	if s.pt.free_list.len >= need {
		return true
	}
	for s.pt.free_list.len < need {
		if _ := s.pt.reclaim_disk_synced() {
			continue
		}
		break
	}
	return s.pt.free_list.len >= need
}

