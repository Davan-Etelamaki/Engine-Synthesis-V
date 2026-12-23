module scheduler

import contracts
import sync.stdatomic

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
	// Release the temporary allocation ref acquired by restore_host_kv_page on every
	// exit path: on failure paths this frees the restored VRAM page back to free_list
	// (0 leaks); on success attach_prefix_pages holds the sequence's live ref.
	defer {
		for rpid in restored_pids {
			s.pt.free_page(rpid)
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

