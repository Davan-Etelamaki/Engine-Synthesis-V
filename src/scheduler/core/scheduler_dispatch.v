module core

import cognition.policy as cog_policy
import config
import contracts
import draft.control
import draft.replay
import draft.template
import kv.core as kv_core
import kv.gdn
import scheduler.infra
import scheduler.policy
import sync.stdatomic
import time

pub fn (mut s Scheduler) sync_runtime_knobs(cfg config.RuntimeConfig) {
	s.set_smart_tree_enabled(cfg.spec_tree_enabled)
	s.prefix_wait_ms = effective_prefix_wait_ms(i64(cfg.prefix_wait_ms))
	s.cognition_step_cfg = cog_policy.CognitionStepConfig{
		...s.cognition_step_cfg
		factorspec: cog_policy.CognitionFactorSpecConfig{
			...s.cognition_step_cfg.factorspec
			enabled: cfg.factorspec_fast_forward
		}
	}
	s.ev_draft.enabled = cfg.ev_draft_enabled
	if cfg.replay_max_tokens > s.ev_draft.depth_accepts.len {
		for s.ev_draft.depth_accepts.len < cfg.replay_max_tokens {
			s.ev_draft.depth_accepts << 0.5
			s.ev_draft.depth_trials << 1.0
		}
	}
	s.spec_pv.enabled = cfg.sparse_spec_enabled
	s.adapt_k_enabled = cfg.spec_adapt_k
	has_dflash_cfg := cfg.draft_mode == 'dflash' || cfg.draft_model_dir.len > 0
	has_mtp_cfg := cfg.draft_mode != 'off'
	mut spec_max_w := if cfg.mtp_draft_tokens > 0 { cfg.mtp_draft_tokens } else { 8 }
	if cfg.draft_tokens > spec_max_w {
		spec_max_w = cfg.draft_tokens
	}
	if has_dflash_cfg && spec_max_w < 15 {
		spec_max_w = 15
	}
	if s.spec_ctrl.max_width != spec_max_w || s.spec_ctrl.has_dflash != has_dflash_cfg
		|| s.spec_ctrl.has_mtp != has_mtp_cfg {
		prev_consumer := s.spec_ctrl.dflash_prime_consumer
		s.spec_ctrl = control.new_spec_controller(spec_max_w, has_dflash_cfg, has_mtp_cfg)
		s.spec_ctrl.dflash_prime_consumer = prev_consumer
	} else {
		s.spec_ctrl.spec_armed = has_dflash_cfg || has_mtp_cfg
	}
	s.spec_ctrl.awq_mtp_active = detect_awq_quant_config(cfg.model_dir)
	s.set_dry_run_accept_cap(spec_max_w)
}

pub fn (mut s Scheduler) submit_request(req SubmitReq) !int {
	// Legacy handler-driven entry (toggle-off path): auto id + soft batch cap.
	return s.submit_request_at(req, -1, true)
}

// reserve_job_id — monotone id allocation for the owner loop's queueing path
// (contract §2 deferred-admit). Bumps next_job_id so no later auto submit
// collides with the reserved id. Owner-thread use only (I1).
pub fn (mut s Scheduler) reserve_job_id() int {
	id := s.next_job_id
	s.next_job_id++
	return id
}

// submit_request_at — admission-boundary execution. `wanted_id` < 0 keeps
// auto numbering; >= 0 pins the id reserved upfront. `enforce_cap` gates the
// soft max_batch_size refusal: batch sizing is owned by step-boundary
// admission (contract §2), so the owner loop's deferred submits must not be
// secondarily refused by the transport layer — capacity fights are settled
// by admission (with §2 forced-admit preemption), never by silent drops.
pub fn (mut s Scheduler) submit_request_at(req SubmitReq, wanted_id int, enforce_cap bool) !int {
	cfg := s.cfg_store.snapshot()
	return s.submit_request_at_with_cfg(req, wanted_id, enforce_cap, cfg)
}

pub fn (mut s Scheduler) submit_request_at_with_cfg(req SubmitReq, wanted_id int, enforce_cap bool, cfg config.RuntimeConfig) !int {
	if req.prompt_tokens.len == 0 {
		return error('prompt_tokens must not be empty')
	}
	if req.prompt_tokens.len > cfg.max_seq_len {
		return error('prompt length ${req.prompt_tokens.len} exceeds max_seq_len ${cfg.max_seq_len}')
	}
	ps_check := if cfg.page_size > 0 { cfg.page_size } else { 256 }
	if s.pt.duo_attn.enabled {
		mut ret_heads := 0
		layers := if s.pt.vmm_num_kv_layers > 0 { s.pt.vmm_num_kv_layers } else { 1 }
		for l in 0 .. layers {
			ret_heads += s.pt.retrieval_head_count(l, s.pt.vmm_num_kv_heads)
		}
		if ret_heads == 0 {
			eprintln('[scheduler] WARN: duo_attn enabled with zero retrieval heads (layers=${layers} heads=${s.pt.vmm_num_kv_heads})')
		}
	}
	s.pt.set_retrieval_query(req.prompt_tokens)
	prompt_pages_check := (req.prompt_tokens.len + ps_check - 1) / ps_check
	if s.pt.pages.len > 0 && prompt_pages_check > s.pt.pages.len {
		return error('prompt pages ${prompt_pages_check} exceeds total KV pool ${s.pt.pages.len}')
	}
	if enforce_cap {
		alloc_slots := if s.gdn_mgr.bounded_resident && s.gdn_mgr.resident_cap >= 2 {
			s.gdn_mgr.resident_cap - 1
		} else {
			s.gdn_mgr.max_slots
		}
		eff_cap := if cfg.swarm_dynamic_batch_enabled && alloc_slots > cfg.max_batch_size {
			alloc_slots
		} else if alloc_slots > 0 && alloc_slots < cfg.max_batch_size {
			alloc_slots
		} else {
			cfg.max_batch_size
		}
		if s.jobs.len >= eff_cap {
			return error('scheduler batch full (${s.jobs.len}/${eff_cap})')
		}
		if s.pt != unsafe { nil } && s.pt.pages.len > 0 {
			n_star := s.compute_pool_admission_cap(prompt_pages_check, eff_cap)
			if n_star > 0 && n_star < eff_cap && s.jobs.len >= n_star && s.admission_hint < 1 {
				// Non-pausing backpressure: clamp the next prefill chunk to page_size
				// when working sets exceed pool capacity, guarding prefix-cache hit rate.
				s.admission_hint = 1
			}
		}
	}

	// Run prefix cache match BEFORE ensure_free_pages so cached prefix pages are not evicted.
	ps := if cfg.page_size > 0 { cfg.page_size } else { 256 }
	prefix_keys := if req.radix_tokens.len > 0 { req.radix_tokens } else { req.prompt_tokens }
	mut matched_prefix := kv_core.RadixPrefixMatch{}
	mut has_prefix_match := false
	if !req.disable_prefix_cache && req.snapshot_id < 0 && s.on_restore_milestone != none
		&& req.prompt_tokens.len > ps {
		max_prefix_toks := ((req.prompt_tokens.len - 1) / ps) * ps
		if max_prefix_toks >= ps {
			matched_prefix = s.radix_tree.match_prefix_full(prefix_keys[..max_prefix_toks], ps)
			has_prefix_match = matched_prefix.gdn_checkpoint_id >= 0
				&& matched_prefix.gdn_matched_tokens > 0
				&& s.gdn_milestones.contains(matched_prefix.gdn_checkpoint_id)
		}
	}

	if has_prefix_match {
		for nidx in matched_prefix.node_indices {
			if nidx > 0 && nidx < s.radix_tree.nodes.len {
				s.radix_tree.nodes[nidx].ref_count++
			}
		}
	}
	has_free := s.ensure_free_pages(1)
	if !has_free {
		if has_prefix_match {
			for nidx in matched_prefix.node_indices {
				if nidx > 0 && nidx < s.radix_tree.nodes.len && s.radix_tree.nodes[nidx].ref_count > 0 {
					s.radix_tree.nodes[nidx].ref_count--
				}
			}
		}
		return KvOutOfPagesError{
			message: 'no KV pages available for new request'
		}
	}
	mut job_id := wanted_id
	if job_id < 0 {
		job_id = s.next_job_id
	}
	if job_id >= s.next_job_id {
		s.next_job_id = job_id + 1
	}
	if s.recovery.is_job_quarantined(job_id) {
		s.recovery.clear_job_fault(job_id)
	}
	if cfg.log_prompt || cfg.log_chat_requests {
		eprintln('[scheduler] submit job=${job_id} prompt_toks=${req.prompt_tokens.len} max_new=${req.max_new_tokens} temp=${req.temperature:.2f} thinking=${cfg.default_enable_thinking}')
	}
	mut active_allocs := []int{}
	mut active_max_needs := []int{}
	for j in s.jobs {
		if !j.finished && !j.cancelled && !j.faulted {
			alloc_i := j.page_ids.len
			mut max_i := if j.reserved_pages > 0 {
				j.reserved_pages
			} else if j.max_context_tokens > 0 {
				int((i64(j.max_context_tokens) + i64(ps) - 1) / i64(ps))
			} else {
				alloc_i + if j.max_new_tokens > 0 { (j.max_new_tokens + ps - 1) / ps } else { 0 }
			}
			if max_i < alloc_i {
				max_i = alloc_i
			}
			active_allocs << alloc_i
			active_max_needs << max_i
		}
	}
	if s.pt != unsafe { nil } && s.pt.pages.len > 0 {
		req_pages := (req.prompt_tokens.len + ps - 1) / ps
		eff_max_new := if req.max_new_tokens > 0 { req.max_new_tokens } else { 128 }
		new_max_i64 := i64(req.prompt_tokens.len) + i64(eff_max_new)
		new_max_pages := int((new_max_i64 + i64(ps) - 1) / i64(ps))
		leased := policy.apply_kv_lease_bound_for_slots(req_pages, new_max_pages, active_allocs,
			active_max_needs, s.pt.free_list.len, 1)
		if leased == 0 && s.should_throttle_prefix_admission(0.0) {
			eprintln('[scheduler] WARN: kv lease zero job=${job_id}')
		}
	}
	route := s.cluster_ctrl.on_request_admit(req.prefix_hash, req.prompt_tokens.len, 4096, time.now().unix())
	if route.used_failover {
		eprintln('[scheduler] WARN: failover replica=${route.replica_id} job=${job_id}')
	}
	mut borrowed_side_lane := false
	mut gdn_slot := if s.gdn_mgr.bounded_resident {
		s.gdn_mgr.alloc_slot_bounded() or {
			s.bounded_slot_exhausted++
			if s.on_restore_prefix_pages != none {
				if has_prefix_match {
					for nidx in matched_prefix.node_indices {
						if nidx > 0 && nidx < s.radix_tree.nodes.len
							&& s.radix_tree.nodes[nidx].ref_count > 0 {
							s.radix_tree.nodes[nidx].ref_count--
						}
					}
				}
				eprintln('[scheduler] WARN: bounded_resident GDN pool exhausted for per-slot KV backend job=${job_id}; deferring')
				return KvOutOfPagesError{
					message: 'bounded_resident GDN pool exhausted for per-slot KV backend; deferring job'
				}
			}
			eprintln('[scheduler] ALARM: bounded_resident GDN pool exhausted for job=${job_id}; prefix cache disabled for this request')
			-1
		}
	} else {
		s.gdn_mgr.alloc_slot() or {
			mut entries := []infra.SlotAffinityEntry{}
			for j in s.jobs {
				if j.gdn_slot >= 0 && !s.side_lane.is_slot_borrowed(j.gdn_slot) {
					entries << infra.SlotAffinityEntry{
						slot_id:        j.gdn_slot
						job_id:         j.id
						prefix_hash:    j.prefix_hash
						last_used_step: j.last_active_step
						pinned:         s.side_lane.is_owner_borrowed(j.id)
						active:         !j.finished && !j.cancelled && !j.faulted
					}
				}
			}
			ev_slot := infra.rank_eviction_slot(entries, req.prefix_hash)
			if ev_slot >= 0 {
				mut victim_idx := -1
				for ji := 0; ji < s.jobs.len; ji++ {
					if s.jobs[ji].gdn_slot == ev_slot {
						victim_idx = ji
						break
					}
				}
				mut can_free := true
				if victim_idx >= 0 {
					v := s.jobs[victim_idx]
					is_active := !v.finished && !v.cancelled && !v.faulted
					if is_active && v.seq_len > 0 {
						if snap_fn := s.on_snapshot_milestone {
							ckpt_id := s.next_ckpt_id
							s.next_ckpt_id++
							if mut slab := s.gdn_milestones.alloc_slot(ckpt_id, v.seq_len, []i64{}, 0) {
								s.drain_evicted_milestone_ckpts()
								if hist, plen := snap_fn(ev_slot, slab.gdn_ptr, slab.ple_ptr) {
									slab.slot_id_hist = hist
									slab.photon_coarse_len = plen
									if s.jobs[victim_idx].swap_ckpt_id >= 0 {
										s.evict_gdn_milestone_and_ring(s.jobs[victim_idx].swap_ckpt_id)
									}
									s.jobs[victim_idx].swap_ckpt_id = ckpt_id
								} else {
									s.evict_gdn_milestone_and_ring(ckpt_id)
									can_free = false
									eprintln('[scheduler] WARN: slot eviction snapshot failed job=${v.id} slot=${ev_slot}: ${err}')
								}
							} else {
								s.drain_evicted_milestone_ckpts()
								can_free = false
							}
						} else {
							can_free = false
							eprintln('[scheduler] WARN: refusing to free active gdn_slot=${ev_slot} (job=${v.id} seq_len=${v.seq_len}) without on_snapshot_milestone')
						}
					}
				}
				if can_free {
					s.gdn_mgr.free_slot(ev_slot) or {
						eprintln('[scheduler] WARN: free_slot failed job=${job_id} slot=${ev_slot} ctx=evict: ${err.msg()}')
					}
					if victim_idx >= 0 {
						s.jobs[victim_idx].gdn_slot = -1
					}
				}
			}
			s.gdn_mgr.alloc_slot() or {
				if lease := s.borrow_side_lane_slot(job_id, req.prompt_tokens.len, req.max_new_tokens) {
					borrowed_side_lane = true
					lease.saved_gdn_slot
				} else {
					if has_prefix_match {
						for nidx in matched_prefix.node_indices {
							if nidx > 0 && nidx < s.radix_tree.nodes.len
								&& s.radix_tree.nodes[nidx].ref_count > 0 {
								s.radix_tree.nodes[nidx].ref_count--
							}
						}
					}
					return err
				}
			}
		}
	}
	mut gdn_state := gdn.new_gdn_slot_state(gdn_slot, unsafe { nil }, unsafe { nil })
	gdn_state.staged_mode = cfg.gdn_staged

	mut page_ids := []int{}
	mut initial_seq := 0
	if req.snapshot_id >= 0 {
		page_ids = s.pt.fork_sequence(req.snapshot_id, job_id) or {
			s.release_submit_gdn_slot(borrowed_side_lane, gdn_slot, job_id, 'fork_sequence')
			return err
		}
		initial_seq = s.pt.seq_lens[job_id] or {
			s.pt.free_sequence(job_id)
			s.release_submit_gdn_slot(borrowed_side_lane, gdn_slot, job_id, 'fork_missing_seq_len')
			eprintln('[scheduler] ERROR: seq_lens missing after fork_sequence job=${job_id} snapshot=${req.snapshot_id}')
			return error('fork_sequence succeeded without seq_lens entry for job ${job_id} (snapshot ${req.snapshot_id})')
		}
		snap := s.pt.snapshots[req.snapshot_id] or {
			s.pt.free_sequence(job_id)
			s.release_submit_gdn_slot(borrowed_side_lane, gdn_slot, job_id, 'snapshot_missing')
			return error('snapshot ${req.snapshot_id} missing after fork_sequence for job ${job_id}')
		}
		if snap.gdn_milestone_id < 0 {
			s.pt.free_sequence(job_id)
			s.release_submit_gdn_slot(borrowed_side_lane, gdn_slot, job_id, 'missing_gdn_milestone_id')
			return error('snapshot ${req.snapshot_id} has no gdn_milestone_id (${snap.gdn_milestone_id})')
		}
		mut restored_ms := true
		s.gdn_milestones.restore_into_slot(snap.gdn_milestone_id, mut gdn_state) or {
			restored_ms = false
			0
		}
		if !restored_ms {
			gdn_state.restore_checkpoint(snap.gdn_milestone_id) or {
				s.pt.free_sequence(job_id)
				s.release_submit_gdn_slot(borrowed_side_lane, gdn_slot, job_id, 'restore_checkpoint')
				return error('failed to restore GDN milestone ${snap.gdn_milestone_id} for snapshot ${req.snapshot_id}: ${err.msg()}')
			}
		}
	} else {
		mut vram_usable_toks := 0
		if has_prefix_match {
			mut vt := if matched_prefix.matched_tokens < matched_prefix.gdn_matched_tokens {
				matched_prefix.matched_tokens
			} else {
				matched_prefix.gdn_matched_tokens
			}
			vt = (vt / ps) * ps
			max_skip := ((req.prompt_tokens.len - 1) / ps) * ps
			if vt > max_skip {
				vt = max_skip
			}
			vram_usable_toks = vt
		}
		if gdn_slot >= 0 && !req.disable_prefix_cache
			&& (s.pt.disk_tier != unsafe { nil } || s.pt.host_kv_pool.max_host_bytes > 0
				|| s.pt.ram_pages.len > 0)
			&& s.on_import_kv_page != none && s.on_restore_milestone != none
			&& req.prompt_tokens.len > ps {
			max_prefix_toks := ((req.prompt_tokens.len - 1) / ps) * ps
			if max_prefix_toks >= ps && max_prefix_toks > vram_usable_toks {
				chashes := kv_core.compute_block_chained_hashes_salted(prefix_keys[..max_prefix_toks], ps,
					s.radix_tree.salt_hash())
				mut best_k := 0
				for k := vram_usable_toks / ps; k < chashes.len; k++ {
					if !s.pt.has_offloaded_prefix_page(chashes[k]) {
						break
					}
					if s.gdn_milestones.has_disk_hash(chashes[k]) {
						best_k = k + 1
					}
				}
				if best_k * ps > vram_usable_toks {
					want_hashes := chashes[..best_k]
					payloads, _, _ := s.pt.load_offloaded_prefix_pages_batch(want_hashes)
					mut all_present := payloads.len == best_k
					if all_present {
						for p in payloads {
							if p.len == 0 {
								all_present = false
								break
							}
						}
					}
					if all_present {
						if imp_fn := s.on_import_kv_page {
							if rest_fn := s.on_restore_milestone {
								ckpt_id := s.next_ckpt_id
								s.next_ckpt_id++
								if slab := s.gdn_milestones.restore_slab_by_hash(chashes[best_k - 1],
									ckpt_id) {
									skip_toks := best_k * ps
									if slab.seq_len == skip_toks && s.ensure_free_pages(best_k) {
										mut new_pids := []int{cap: best_k}
										mut import_ok := true
										for i := 0; i < best_k; i++ {
											pid := s.pt.alloc_page(i == 0) or {
												import_ok = false
												break
											}
											imp_fn(pid, payloads[i]) or {
												s.pt.free_page(pid)
												import_ok = false
												break
											}
											s.pt.pages[pid].phash = want_hashes[i]
											s.pt.pages[pid].tok_count = ps
											new_pids << pid
										}
										if import_ok {
											ins_node, newly_inserted := s.radix_tree.insert_prefix_with_state_tracked(prefix_keys[..skip_toks], new_pids, ps, ckpt_id,
												slab.photon_coarse_len)
											if newly_inserted.len > 0 {
												s.pt.pin_pages(newly_inserted)
											}
											if ins_node < 0 {
												s.evict_gdn_milestone_and_ring(ckpt_id)
											} else if s.radix_tree.last_replaced_ckpt >= 0
												&& s.radix_tree.last_replaced_ckpt != ckpt_id {
												s.evict_gdn_milestone_and_ring(s.radix_tree.last_replaced_ckpt)
												s.radix_tree.last_replaced_ckpt = -1
											}
											canonical := s.radix_tree.match_prefix_full(prefix_keys[..skip_toks], ps)
											attach_pids := if canonical.page_ids.len == best_k {
												canonical.page_ids
											} else {
												new_pids
											}
											mut attached := true
											s.pt.attach_prefix_pages(job_id, attach_pids, skip_toks) or {
												eprintln('[scheduler] WARN: attach_prefix_pages failed job=${job_id} skip_toks=${skip_toks} ctx=disk_prefix: ${err.msg()}')
												attached = false
											}
											// Release local allocation refs only AFTER attach_prefix_pages
											// has bumped ref_count on attach_pids (prevents UAF on new_pids).
											for pid in new_pids {
												s.pt.free_page(pid)
											}
											if attached {
												mut restored := gdn_slot >= 0
												if restored {
													rest_fn(gdn_slot, slab.gdn_ptr, slab.ple_ptr,
														slab.slot_id_hist, slab.photon_coarse_len) or {
														restored = false
														eprintln('[scheduler] WARN: disk prefix milestone restore failed job=${job_id} slot=${gdn_slot} skip_toks=${skip_toks}: ${err.msg()}')
													}
												}
												if restored {
													if rest_pg_fn := s.on_restore_prefix_pages {
														rest_pg_fn(gdn_slot, attach_pids, ps) or {
															restored = false
															eprintln('[scheduler] WARN: disk prefix page restore failed job=${job_id} slot=${gdn_slot} skip_toks=${skip_toks} pages=${attach_pids.len}: ${err.msg()}')
														}
													}
												}
												if restored && (ckpt_id in s.prefix_ring_records) && !s.restore_prefix_ring_record(ckpt_id, attach_pids) {
													eprintln('[scheduler] ERROR: disk prefix ring restore failed ckpt=${ckpt_id} job=${job_id}; rolling back prefix restore')
													restored = false
												}
												if restored {
													for k, rpid in attach_pids {
														off := k * ps
														mut end := off + ps
														if end > skip_toks {
															end = skip_toks
														}
														if off < end {
															s.pt.set_page_token_key(rpid, prefix_keys[off..end]) or {
																eprintln('[scheduler] WARN: page token key store failed job=${job_id} pid=${rpid}: ${err}')
															}
														}
														s.pt.index_page_retrieval_bounds(rpid) or {
															eprintln('[scheduler] WARN: retrieval bounds index failed job=${job_id} pid=${rpid}: ${err}')
														}
													}
													page_ids = attach_pids.clone()
													initial_seq = skip_toks
													s.radix_prefix_hits++
													stdatomic.add_i64(&s.radix_prefix_tokens, skip_toks)
												} else {
													s.pt.free_sequence(job_id)
													s.clear_gdn_checkpoint_and_ring(ckpt_id)
													s.evict_gdn_milestone_and_ring(ckpt_id)
												}
											} else {
												s.clear_gdn_checkpoint_and_ring(ckpt_id)
												s.evict_gdn_milestone_and_ring(ckpt_id)
											}
										} else {
											for pid in new_pids {
												s.pt.free_page(pid)
											}
											s.evict_gdn_milestone_and_ring(ckpt_id)
										}
									} else {
										s.evict_gdn_milestone_and_ring(ckpt_id)
									}
								}
							}
						}
					}
				}
			}
		}
		if gdn_slot >= 0 && initial_seq == 0 && has_prefix_match {
			if rest_fn := s.on_restore_milestone {
				m := matched_prefix
				mut skip_toks := if m.matched_tokens < m.gdn_matched_tokens {
					m.matched_tokens
				} else {
					m.gdn_matched_tokens
				}
				skip_toks = (skip_toks / ps) * ps
				max_skip := ((req.prompt_tokens.len - 1) / ps) * ps
				if skip_toks > max_skip {
					skip_toks = max_skip
				}
				if skip_toks > 0 && m.gdn_checkpoint_id >= 0 {
					num_pages := contracts.kv_page_index_bound(skip_toks, ps)
					if num_pages > 0 && num_pages <= m.page_ids.len && num_pages <= m.node_indices.len
						&& num_pages <= m.offloaded_hashes.len {
						if slab := s.gdn_milestones.get_slot(m.gdn_checkpoint_id) {
							s.gdn_milestones.pin_slot(m.gdn_checkpoint_id)
							defer {
								s.gdn_milestones.unpin_slot(m.gdn_checkpoint_id)
							}
							if slab.seq_len == skip_toks {
								mut off_pos := []int{}
								mut need_hashes := []u64{}
								for i := 0; i < num_pages; i++ {
									if m.page_ids[i] < 0 && m.offloaded_hashes[i] != 0 {
										off_pos << i
										need_hashes << m.offloaded_hashes[i]
									}
								}
								mut prefix_pids := m.page_ids[..num_pages].clone()
								mut all_vram_ok := true
								if need_hashes.len > 0 {
									all_vram_ok = false
									if imp_fn := s.on_import_kv_page {
										payloads, _, _ := s.pt.load_offloaded_prefix_pages_batch(need_hashes)
										mut all_present := payloads.len == need_hashes.len
										if all_present {
											for p in payloads {
												if p.len == 0 {
													all_present = false
													break
												}
											}
										}
										if !all_present {
											for k := off_pos.len - 1; k >= 0; k-- {
												if k >= payloads.len || payloads[k].len == 0 {
													s.radix_tree.drop_offloaded_node(m.node_indices[off_pos[k]])
												}
											}
										} else {
											have_pages := s.ensure_free_pages(need_hashes.len)
											mut promoted_pids := []int{cap: need_hashes.len}
											mut promoted_nidxs := []int{cap: need_hashes.len}
											mut promoted_ok := have_pages
											if promoted_ok {
												for k, pos in off_pos {
													new_pid := s.pt.alloc_page(pos == 0) or {
														promoted_ok = false
														break
													}
													imp_fn(new_pid, payloads[k]) or {
														s.pt.free_page(new_pid)
														promoted_ok = false
														break
													}
													s.pt.pages[new_pid].phash = need_hashes[k]
													s.pt.pages[new_pid].tok_count = ps
													promoted_pids << new_pid
													promoted_nidxs << m.node_indices[pos]
													prefix_pids[pos] = new_pid
												}
											}
											if promoted_ok {
												mut kept_all := true
												for k := 0; k < promoted_pids.len; k++ {
													nidx := promoted_nidxs[k]
													if nidx > 0 && nidx < s.radix_tree.nodes.len
														&& s.radix_tree.nodes[nidx].alive
														&& s.radix_tree.nodes[nidx].page_id < 0 {
														s.radix_tree.promote_node_to_vram(nidx,
															promoted_pids[k])
													} else {
														s.pt.free_page(promoted_pids[k])
														if nidx > 0 && nidx < s.radix_tree.nodes.len
															&& s.radix_tree.nodes[nidx].alive
															&& s.radix_tree.nodes[nidx].page_id >= 0 {
															prefix_pids[off_pos[k]] = s.radix_tree.nodes[nidx].page_id
														} else {
															kept_all = false
														}
													}
												}
												all_vram_ok = kept_all
											} else {
												for pid in promoted_pids {
													s.pt.free_page(pid)
												}
											}
										}
									}
								}
								if all_vram_ok {
									for i := 0; i < num_pages; i++ {
										nidx := m.node_indices[i]
										if nidx <= 0 || nidx >= s.radix_tree.nodes.len
											|| !s.radix_tree.nodes[nidx].alive {
											all_vram_ok = false
											break
										}
									}
								}
								if all_vram_ok {
									mut attached := true
									s.pt.attach_prefix_pages(job_id, prefix_pids, skip_toks) or {
										eprintln('[scheduler] WARN: attach_prefix_pages failed job=${job_id} skip_toks=${skip_toks} ctx=vram_prefix: ${err.msg()}')
										attached = false
									}
									if attached {
										mut restored := gdn_slot >= 0
										if restored {
											rest_fn(gdn_slot, slab.gdn_ptr, slab.ple_ptr, slab.slot_id_hist,
												slab.photon_coarse_len) or {
												restored = false
												eprintln('[scheduler] WARN: prefix milestone restore failed job=${job_id} slot=${gdn_slot} skip_toks=${skip_toks}: ${err.msg()}')
											}
										}
										if restored {
											mut rest_pg_err := ''
											if rest_pg_fn := s.on_restore_prefix_pages {
												rest_pg_fn(gdn_slot, prefix_pids, ps) or {
													restored = false
													rest_pg_err = err.msg()
													eprintln('[scheduler] WARN: prefix page restore failed job=${job_id} slot=${gdn_slot} skip_toks=${skip_toks} pages=${prefix_pids.len}: ${rest_pg_err}')
												}
											}
											if rest_pg_err.len > 0
												&& !is_transient_prefix_restore_error(rest_pg_err)
												&& s.gdn_milestones.evict_slot_if_unpinned(m.gdn_checkpoint_id, true) {
												s.clear_gdn_checkpoint_and_ring(m.gdn_checkpoint_id)
											}
										}
										if restored && (m.gdn_checkpoint_id in s.prefix_ring_records) && !s.restore_prefix_ring_record(m.gdn_checkpoint_id, prefix_pids) {
											eprintln('[scheduler] ERROR: vram prefix ring restore failed ckpt=${m.gdn_checkpoint_id} job=${job_id}; rolling back prefix restore')
											restored = false
										}
										if restored {
											for k, rpid in prefix_pids {
												off := k * ps
												mut end := off + ps
												if end > skip_toks {
													end = skip_toks
												}
												if off < end {
													s.pt.set_page_token_key(rpid, prefix_keys[off..end]) or {
														eprintln('[scheduler] WARN: page token key store failed job=${job_id} pid=${rpid}: ${err}')
													}
												}
												s.pt.index_page_retrieval_bounds(rpid) or {
													eprintln('[scheduler] WARN: retrieval bounds index failed job=${job_id} pid=${rpid}: ${err}')
												}
											}
											page_ids = prefix_pids.clone()
											initial_seq = skip_toks
											s.radix_prefix_hits++
											stdatomic.add_i64(&s.radix_prefix_tokens, skip_toks)
											ckpt_nidx := m.node_indices[num_pages - 1]
											if ckpt_nidx > 0 && ckpt_nidx < s.radix_tree.nodes.len
												&& s.radix_tree.nodes[ckpt_nidx].alive {
												s.radix_tree.nodes[ckpt_nidx].reuse_hits++
												if s.radix_tree.nodes[ckpt_nidx].reuse_hits >= 2
													&& !s.radix_tree.nodes[ckpt_nidx].disk_persisted
													&& s.pt.disk_tier != unsafe { nil } {
													nch := s.radix_tree.node_chained_hash(ckpt_nidx)
													if nch != 0 && !s.gdn_milestones.has_disk_hash(nch) {
														mut persist_chashes := []u64{cap: num_pages}
														for i := 0; i < num_pages; i++ {
															persist_chashes << s.radix_tree.nodes[m.node_indices[i]].chained_hash
														}
														// Leave disk_persisted = false until flush_pending_disk_persistence succeeds.
														s.enqueue_pending_disk_persist(nch,
															s.radix_tree.nodes[ckpt_nidx].gdn_checkpoint_id,
															prefix_pids, persist_chashes)
													}
												}
											}
										} else {
											s.pt.free_sequence(job_id)
										}
									}
								}
							}
						}
					}
				}
			}
		}
	}
	if has_prefix_match {
		for nidx in matched_prefix.node_indices {
			if nidx > 0 && nidx < s.radix_tree.nodes.len && s.radix_tree.nodes[nidx].ref_count > 0 {
				s.radix_tree.nodes[nidx].ref_count--
			}
		}
	}

	if mut submit_bmgr := s.active_braid_mgr() {
		req_key := 'job_${job_id}'
		num_blocks := if page_ids.len > 0 {
			page_ids.len
		} else if ps > 0 {
			(req.prompt_tokens.len + ps - 1) / ps
		} else {
			1
		}
		layout := submit_bmgr.register_request(req_key, req.prompt_tokens.len, num_blocks, []string{}, 1.0)
		if layout.hbm_blocks + layout.dram_blocks + layout.ssd_blocks != num_blocks {
			eprintln('[scheduler] WARN: braid layout mismatch job=${job_id}')
		}
		if initial_seq > 0 {
			if submit_bmgr.promote_request(req_key, page_ids.len) < 0 {
				eprintln('[scheduler] WARN: braid promote failed job=${job_id}')
			}
			submit_bmgr.touch_request(req_key)
		}
	}

	mut sam := replay.new_replay_sam(replay.default_sam_window)
	mut sidx := replay.new_suffix_index(cfg.hybrid_tokens)
	mut tokens := req.prompt_tokens.clone()
	mut prompt_left := tokens.len
	mut sam_ingested := 0
	if initial_seq > 0 && initial_seq < tokens.len {
		// Prefix covered by CoW snapshot; only remaining tail needs prefill
		sam_start := if sam.max_window > 0 && initial_seq > sam.max_window {
			initial_seq - sam.max_window
		} else {
			0
		}
		for i := sam_start; i < initial_seq; i++ {
			sam.extend(tokens[i])
		}
		sam_ingested = initial_seq
		sidx.update(tokens[..initial_seq])
		prompt_left = tokens.len - initial_seq
	}

	passes := if req.loop_passes in [1, 2] { req.loop_passes } else { cfg.loop_passes }
	eff_thinking := match cfg.default_enable_thinking {
		'true' { true }
		'false' { false }
		else { req.enable_thinking }
	}
	mut parked_leader := -1
	mut parked_until := i64(0)
	if !req.disable_prefix_cache && req.snapshot_id < 0 && prompt_left > 0 {
		seed_hash := if has_prefix_match { matched_prefix.last_chained_hash } else { u64(0) }
		seed_len := if has_prefix_match { matched_prefix.matched_tokens } else { 0 }
		pf_hash, pf_target := compute_prefix_fill_key_from(prefix_keys, ps, req.prefix_hash,
			seed_hash, seed_len)
		min_gap := if s.prefix_coalesce_min_gap > 0 { s.prefix_coalesce_min_gap } else { ps }
		if pf_target >= ps && pf_target - initial_seq >= min_gap {
			now_ms := time.now().unix_milli()
			if leader_id := s.find_in_flight_leader(req.prefix_hash, pf_hash, initial_seq, now_ms) {
				parked_leader = leader_id
				wait_ms := effective_prefix_wait_ms(s.prefix_wait_ms)
				parked_until = now_ms + wait_ms
				s.prefix_coalesce_parks++
			} else {
				if !s.register_in_flight_prefix(job_id, req.prefix_hash, pf_hash, pf_target, now_ms) {
					eprintln('[scheduler] WARN: prefix register failed job=${job_id}')
				}
			}
		}
	}

	sp := req.sample_params()
	s.jobs << Job{
		id:                   job_id
		prompt_left:          prompt_left
		is_generating:        prompt_left == 0
		seq_len:              initial_seq
		tokens:               tokens
		radix_tokens:         if req.radix_tokens.len > 0 {
			req.radix_tokens.clone()
		} else {
			[]u32{}
		}
		bandit:               replay.new_replay_bandit(cfg.hybrid_tokens)
		suffix_idx:           sidx
		sam:                  sam
		gdn_state:            gdn_state
		gdn_slot:             gdn_slot
		page_ids:             page_ids
		kv_noop_limit:        page_ids.len * ps
		max_new_tokens:       if req.max_new_tokens > 0 { req.max_new_tokens } else { 128 }
		temperature:          sp.temperature
		top_p:                sp.top_p
		top_k:                sp.top_k
		min_p:                sp.min_p
		rep_penalty:          sp.rep_penalty
		freq_penalty:         sp.freq_penalty
		pres_penalty:         sp.pres_penalty
		seed:                 sp.seed
		stop_tokens:          req.stop_tokens.clone()
		snapshot_id:          req.snapshot_id
		enable_thinking:      eff_thinking
		loop_passes:          passes
		reserved_pages:       req.reserved_pages
		max_context_tokens:   req.max_context_tokens
		disable_prefix_cache: req.disable_prefix_cache
		checkpoint_positions: req.checkpoint_positions.clone()
		prefill_ingested:     initial_seq
		sam_ingested:         sam_ingested
		prefix_synced_len:    initial_seq
		priority:             req.priority
		prefix_hash:          req.prefix_hash
		grammar_hash:         req.grammar_hash
		model_fp_hash:        req.model_fp_hash
		image_spans:          req.image_spans.clone()
		parked_leader_job_id: parked_leader
		parked_until_ms:      parked_until
		decode_mode:          req.decode_mode
		want_logprobs:        req.want_logprobs
	}
	return job_id
}

// Pool-sized non-pausing admission cap n* guarding against the ~1.0055x
// prefix-cache thrashing cliff when active working sets barely exceed the
// resident KV pool. Leaves single/low-utilization admissions untouched.
fn (s &Scheduler) compute_pool_admission_cap(incoming_pages int, configured_cap int) int {
	total_pages := s.pt.pages.len
	if total_pages <= 0 || configured_cap <= 1 {
		return configured_cap
	}
	mut ws := []int{cap: s.jobs.len + 1}
	mut sum_ws := 0
	for j in s.jobs {
		if j.finished || j.cancelled || j.faulted {
			continue
		}
		jp := if j.page_ids.len > 0 {
			j.page_ids.len
		} else {
			ps := if s.pt.page_size > 0 { s.pt.page_size } else { 256 }
			(j.tokens.len + ps - 1) / ps
		}
		if jp > 0 {
			ws << jp
			sum_ws += jp
		}
	}
	if ws.len < 2 {
		return configured_cap
	}
	if incoming_pages > 0 {
		ws << incoming_pages
		sum_ws += incoming_pages
	}
	// Engage only once the exact projected working set exceeds resident KV pool capacity.
	if sum_ws <= total_pages {
		return configured_cap
	}
	ws.sort()
	median_ws := ws[ws.len / 2]
	if median_ws <= 0 {
		return configured_cap
	}
	// Reserve 5% headroom so admitted sessions stay below the thrashing cliff.
	mut n_star := (total_pages * 19) / (20 * median_ws)
	if n_star < 1 {
		n_star = 1
	}
	return if n_star < configured_cap { n_star } else { configured_cap }
}

fn compute_prefix_fill_key_from(tokens []u32, ps int, salt_hash u64, seed_hash u64, seed_len int) (u64, int) {
	if ps <= 0 || tokens.len <= ps {
		return 0, 0
	}
	target_len := ((tokens.len - 1) / ps) * ps
	if target_len < ps {
		return 0, 0
	}
	start_pos := if seed_hash != 0 && seed_len >= ps && seed_len <= target_len
		&& seed_len % ps == 0 {
		seed_len
	} else {
		0
	}
	mut h := if start_pos > 0 { seed_hash } else { salt_hash }
	for b := start_pos / ps; b < target_len / ps; b++ {
		off := b * ps
		mut bh := u64(0xcbf29ce484222325)
		for i := off; i < off + ps; i++ {
			bh ^= u64(tokens[i])
			bh *= u64(0x100000001b3)
		}
		h = kv_core.chain_page_hash(h, bh)
	}
	if h == 0 {
		h = 1
	}
	return h, target_len
}

fn (s &Scheduler) is_leader_prefilling(job_id int) bool {
	for j in s.jobs {
		if j.id == job_id {
			return !j.cancelled && !j.faulted && !j.finished && j.prompt_left > 0
		}
	}
	return false
}

fn (s &Scheduler) find_in_flight_leader(salt_hash u64, prefix_hash u64, have_len int, now_ms i64) ?int {
	min_gap := if s.prefix_coalesce_min_gap > 0 { s.prefix_coalesce_min_gap } else { 256 }
	max_age := effective_prefix_wait_ms(s.prefix_wait_ms) * 4
	for f in s.in_flight_prefixes {
		if f.salt_hash == salt_hash && f.prefix_hash == prefix_hash
			&& f.target_len - have_len >= min_gap && now_ms - f.started_ms <= max_age
			&& s.is_leader_prefilling(f.job_id) {
			return f.job_id
		}
	}
	return none
}

fn (mut s Scheduler) register_in_flight_prefix(job_id int, salt_hash u64, prefix_hash u64, target_len int, now_ms i64) bool {
	max_age := effective_prefix_wait_ms(s.prefix_wait_ms) * 4
	mut pruned := []InFlightPrefixFill{cap: s.in_flight_prefixes.len}
	for f in s.in_flight_prefixes {
		if f.job_id == job_id {
			continue
		}
		if now_ms - f.started_ms <= max_age && s.is_leader_prefilling(f.job_id) {
			pruned << f
		}
	}
	s.in_flight_prefixes = pruned
	cap_n := if s.prefix_registry_cap > 0 { s.prefix_registry_cap } else { 64 }
	if s.in_flight_prefixes.len >= cap_n {
		return false
	}
	s.in_flight_prefixes << InFlightPrefixFill{
		job_id:      job_id
		salt_hash:   salt_hash
		prefix_hash: prefix_hash
		target_len:  target_len
		started_ms:  now_ms
	}
	return true
}

fn (mut s Scheduler) complete_in_flight_prefix(leader_job_id int, leader_succeeded bool) {
	mut kept := []InFlightPrefixFill{cap: s.in_flight_prefixes.len}
	for f in s.in_flight_prefixes {
		if f.job_id != leader_job_id {
			kept << f
		}
	}
	s.in_flight_prefixes = kept
	ps := if s.pt.page_size > 0 { s.pt.page_size } else { 256 }
	for i := 0; i < s.jobs.len; i++ {
		if s.jobs[i].parked_leader_job_id == leader_job_id {
			s.jobs[i].parked_leader_job_id = -1
			s.jobs[i].parked_until_ms = 0
			if leader_succeeded {
				if !s.try_attach_cached_prefix_to_waiter(i, ps) {
					s.prefix_coalesce_fallbacks++
				}
			} else {
				s.prefix_coalesce_fallbacks++
			}
		}
	}
}

pub fn (s &Scheduler) is_job_parked_on_prefix(job_id int) bool {
	for j in s.jobs {
		if j.id == job_id {
			return j.parked_leader_job_id >= 0
		}
	}
	return false
}

pub fn (s &Scheduler) active_in_flight_prefixes() int {
	return s.in_flight_prefixes.len
}

pub fn (mut s Scheduler) cancel_request(id int) bool {
	for i := 0; i < s.jobs.len; i++ {
		if s.jobs[i].id == id {
			if s.is_job_parked_on_prefix(id) { s.prefix_coalesce_fallbacks++ }
			flushed := s.flush_before_cancel(id)
			if flushed > 0 {
				eprintln('[scheduler] cancel job=${id}: flushed ${flushed} pending disk persist item(s)')
			}
			s.release_job_resources(&s.jobs[i])
			s.jobs[i].cancelled = true
			s.jobs[i].finished = true
			s.jobs[i].finish_reason = 'cancelled'
			s.jobs.delete(i)
			s.cancelled_jobs++
			s.transfer_ring.advance_cancel_epoch()
			s.counters.add_relaxed(counter_slot_cancels, 1)
			return true
		}
	}
	return false
}

pub fn (mut s Scheduler) preempt_job(id int) ! {
	for i := 0; i < s.jobs.len; i++ {
		if s.jobs[i].id == id {
			mut victim := s.jobs[i]
			if victim.gdn_slot >= 0 {
				if snap_fn := s.on_snapshot_milestone {
					ckpt_id := s.next_ckpt_id
					s.next_ckpt_id++
					mut slab := s.gdn_milestones.alloc_slot(ckpt_id, victim.seq_len, []i64{}, 0) or {
						s.drain_evicted_milestone_ckpts()
						return error('preempt_job id=${id}: failed to allocate GDN milestone slab')
					}
					s.drain_evicted_milestone_ckpts()
					hist, plen := snap_fn(victim.gdn_slot, slab.gdn_ptr, slab.ple_ptr) or {
						s.evict_gdn_milestone_and_ring(ckpt_id)
						return err
					}
					slab.slot_id_hist = hist
					slab.photon_coarse_len = plen
					if victim.swap_ckpt_id >= 0 {
						s.evict_gdn_milestone_and_ring(victim.swap_ckpt_id)
					}
					victim.swap_ckpt_id = ckpt_id
				} else if victim.gdn_state.conv_state.len > 0 || victim.gdn_state.ssm_state.len > 0 {
					s.gdn_milestones.save_with_id(id, victim.gdn_state.conv_state,
						victim.gdn_state.ssm_state, victim.seq_len, unsafe { nil }, false)
					if victim.swap_ckpt_id >= 0 && victim.swap_ckpt_id != id {
						s.evict_gdn_milestone_and_ring(victim.swap_ckpt_id)
					}
					victim.swap_ckpt_id = id
				} else if victim.seq_len > 0 {
					eprintln('[scheduler] WARN: preempt_job id=${id} seq_len=${victim.seq_len} without on_snapshot_milestone or host GDN state — cannot snapshot live GDN state')
				}
			}
			victim.gdn_state.stash_checkpoint(id)
			victim.gdn_state.stage_discard()
			for pid in victim.page_ids {
				if pid >= 0 && pid < s.pt.pages.len && s.pt.pages[pid].ref_count == 1
					&& s.pt.pages[pid].state != .fp16_sink {
					if s.pt.max_ram_bytes > 0 {
						s.pt.demote_to_ram(pid) or {
							eprintln('[scheduler] WARN: preempt_job id=${id} demote_to_ram failed pid=${pid}: ${err.msg()}')
						}
					} else if s.pt.disk_tier != unsafe { nil } {
						s.pt.demote_to_disk(pid) or {
							eprintln('[scheduler] WARN: preempt_job id=${id} demote_to_disk failed pid=${pid}: ${err.msg()}')
						}
					} else {
						s.pt.demote_to_ram(pid) or {
							eprintln('[scheduler] WARN: preempt_job id=${id} demote_to_ram failed pid=${pid}: ${err.msg()}')
						}
					}
				}
			}
			// Real preemption: release VRAM pages, GDN slot, and swap checkpoint
			// so preempted victims never leak milestone slabs indefinitely.
			s.jobs.delete(i)
			s.complete_in_flight_prefix(victim.id, false)
			if mut rel_bmgr := s.active_braid_mgr() {
				if !rel_bmgr.unregister_request('job_${victim.id}') {
					eprintln('[scheduler] WARN: braid unregister failed job=${victim.id}')
				}
			}
			s.pt.free_sequence(victim.id)
			if victim.swap_ckpt_id >= 0 {
				s.evict_gdn_milestone_and_ring(victim.swap_ckpt_id)
				victim.swap_ckpt_id = -1
			}
			if s.side_lane.active_lease.active && s.side_lane.active_lease.borrower_job_id == victim.id {
				if restored := s.restore_side_lane_slot() {
					if restored.active {
						eprintln('[scheduler] WARN: lease active after restore job=${victim.id}')
					}
				} else {
					eprintln('[scheduler] WARN: restore_side_lane_slot failed job=${victim.id} ctx=preempt: ${err.msg()}')
				}
			} else if s.side_lane.is_owner_borrowed(victim.id) {
				s.release_exiting_owner_lease(victim.id, 'preempt_side_lane')
			} else if victim.gdn_slot >= 0 {
				s.release_backend_gdn_slot(victim.gdn_slot, victim.id, 'preempt')
			}
			victim.gdn_slot = -1
			victim.page_ids = []int{}
			// Strip large slices/state on archived preempted records so they never retain heap.
			victim.tokens = []u32{}
			victim.radix_tokens = []u32{}
			victim.last_mtp_tokens = []u32{}
			victim.last_mtp_parents = []i32{}
			victim.forced_draft_tokens = []u32{}
			victim.stop_tokens = []u32{}
			victim.checkpoint_positions = []int{}
			victim.image_spans = []multimodal.ImageSpanMeta{}
			victim.gdn_state = gdn.GdnSlotState{}
			victim.sam = replay.ReplaySAM{}
			victim.suffix_idx = replay.SuffixIndex{}
			victim.tpl_extrap = template.TemplateExtrapolator{}
			s.spec_ctrl.session_patterns.remove('job_' + victim.id.str())
			victim.finished = true
			victim.finish_reason = 'preempted'
			if s.preempted_jobs.len >= 32 {
				s.preempted_jobs.delete(0)
			}
			s.preempted_jobs << victim
			s.preemptions++
			s.admission_hint = 2
			return
		}
	}
	return error('unknown job ${id}')
}

fn (mut s Scheduler) release_job_resources(j &Job) {
	// Remove bounded per-job session pattern entry immediately on retire.
	s.spec_ctrl.session_patterns.remove('job_' + j.id.str())
	mut jm_rel := unsafe { &Job(j) }
	jm_rel.sam = replay.ReplaySAM{}
	jm_rel.suffix_idx = replay.SuffixIndex{}
	s.complete_in_flight_prefix(j.id, false)
	s.recovery.clear_job_watchdog(j.id)
	if mut rel_bmgr := s.active_braid_mgr() {
		if !rel_bmgr.unregister_request('job_${j.id}') {
			eprintln('[scheduler] WARN: braid unregister failed job=${j.id}')
		}
	}
	s.pt.free_sequence(j.id)
	if j.swap_ckpt_id >= 0 {
		s.evict_gdn_milestone_and_ring(j.swap_ckpt_id)
		mut jm_sw := unsafe { &Job(j) }
		jm_sw.swap_ckpt_id = -1
	}
	if s.side_lane.active_lease.active && s.side_lane.active_lease.borrower_job_id == j.id {
		if restored := s.restore_side_lane_slot() {
			if restored.active {
				eprintln('[scheduler] WARN: lease active after restore job=${j.id}')
			}
		} else {
			eprintln('[scheduler] WARN: restore_side_lane_slot failed job=${j.id} ctx=release: ${err.msg()}')
		}
	} else if s.side_lane.is_owner_borrowed(j.id) {
		s.release_exiting_owner_lease(j.id, 'release_side_lane')
	} else if j.gdn_slot >= 0 {
		slot_to_free := j.gdn_slot
		mut jm_sl := unsafe { &Job(j) }
		jm_sl.gdn_slot = -1
		s.release_backend_gdn_slot(slot_to_free, j.id, 'release')
	}
}

pub fn (mut s Scheduler) next_prefill_batch() ([]int, int) {
	cfg := s.cfg_store.snapshot()
	return s.next_prefill_batch_with_cfg(&cfg)
}

pub fn (mut s Scheduler) next_prefill_batch_with_cfg(cfg &config.RuntimeConfig) ([]int, int) {
	mut chunk := cfg.chunk_size
	if s.admission_hint > 0 {
		s.admission_hint--
		chunk = if cfg.page_size < chunk { cfg.page_size } else { chunk }
	}
	ps := if s.pt.page_size > 0 { s.pt.page_size } else { 256 }
	now_ms := time.now().unix_milli()
	mut prefilling := []int{}
	mut active_decodes := 0
	mut max_pre_prompt := 0
	for i := 0; i < s.jobs.len; i++ {
		if s.jobs[i].cancelled || s.jobs[i].faulted || s.jobs[i].finished
			|| s.side_lane.is_owner_borrowed(s.jobs[i].id) {
			continue
		}
		if s.jobs[i].prompt_left > 0 {
			if s.jobs[i].parked_leader_job_id >= 0 {
				leader_id := s.jobs[i].parked_leader_job_id
				if now_ms >= s.jobs[i].parked_until_ms || !s.is_leader_prefilling(leader_id) {
					s.jobs[i].parked_leader_job_id = -1
					s.jobs[i].parked_until_ms = 0
					if !s.try_attach_cached_prefix_to_waiter(i, ps) {
						s.prefix_coalesce_fallbacks++
					}
				} else {
					continue
				}
			}
			prefilling << s.jobs[i].id
			if s.jobs[i].prompt_left > max_pre_prompt {
				max_pre_prompt = s.jobs[i].prompt_left
			}
		} else if s.jobs[i].is_generating {
			active_decodes++
		}
	}
	has_gen := active_decodes > 0
	if prefilling.len == 0 {
		s.prefill_chunk_streak = 0
		s.decode_age_steps = 0
		if s.time_share.decode_debt_ns < 0 {
			s.time_share.decode_debt_ns = 0
		}
		return []int{}, chunk
	}
	if s.cohort_fair_enabled && has_gen {
		decode_dur_ms := if s.last_step_ms > 1.0 { f64(s.last_step_ms) } else { 10.0 }
		prefill_dur_ms := decode_dur_ms + f64(chunk) * 0.01
		cur_price := s.service_price.price()
		eff_age := if s.decode_age_steps > 0 {
			f64(s.decode_age_steps)
		} else if cur_price > 2.0 {
			1.0
		} else {
			0.0
		}
		decode_cand := cog_policy.CohortCandidate{
			cohort_id:        0
			expected_value:   f64(active_decodes)
			duration_ms:      decode_dur_ms
			decode_age_price: 0.0
		}
		prefill_cand := cog_policy.CohortCandidate{
			cohort_id:        1
			expected_value:   f64(active_decodes) + f64(chunk) / 64.0
			duration_ms:      prefill_dur_ms
			decode_age_price: cur_price * 0.005 * eff_age
		}
		best_cohort := cog_policy.select_best_cohort([decode_cand, prefill_cand]) or {
			eprintln('[scheduler] WARN: select_best_cohort failed decodes=${active_decodes} prefilling=${prefilling.len}: ${err.msg()}')
			1
		}
		if best_cohort == 0 {
			s.decode_age_steps = 0
			s.cohort_prefill_yields++
			return []int{}, chunk
		}
		s.decode_age_steps++
	} else {
		s.decode_age_steps = 0
	}
	// D8-02: Time-share decode-debt yielding and short-prompt interval coalescing.
	s.time_share.decode_share = f64(cfg.time_share_decode_share)
	s.time_share.window_cap = cfg.time_share_window_cap
	if s.time_share.should_yield_prefill(active_decodes) {
		return []int{}, chunk
	}
	s.time_share.short_prompt_threshold = cfg.time_share_short_prompt_threshold
	if s.time_share.should_coalesce_short_prefill(prefilling.len, max_pre_prompt, active_decodes) {
		return []int{}, chunk
	}
	if has_gen && cfg.sloweave_target_itl_ms > 0 && s.last_step_ms > f32(cfg.sloweave_target_itl_ms) {
		s.prefill_chunk_streak = 0
		return []int{}, chunk
	}
	if has_gen && cfg.prefill_yield_chunks > 0 {
		if s.prefill_chunk_streak >= cfg.prefill_yield_chunks {
			s.prefill_chunk_streak = 0
			return []int{}, chunk
		}
		s.prefill_chunk_streak++
	} else {
		s.prefill_chunk_streak = 0
	}
	if s.ecu_chunk_scale > 0.0 && s.ecu_chunk_scale < 1.0 {
		scaled := int(f32(chunk) * s.ecu_chunk_scale)
		chunk = if scaled >= 64 { scaled } else { 64 }
	}
	if s.pf_auto_enabled && s.pt != unsafe { nil } {
		auto_c := policy.pf_auto(max_pre_prompt, active_decodes, s.pt.free_list.len, cfg.page_size,
			64, chunk)
		if auto_c > 0 && auto_c < chunk {
			chunk = auto_c
		}
	}
	chunk = s.time_share.apply_window_cap(chunk, active_decodes)
	if prefilling.len > 0 && active_decodes > 0 {
		tail_plan := infra.plan_round_tail_split(chunk, active_decodes, cfg.chunk_size)
		if tail_plan.head_prefill_toks > 0 && tail_plan.head_prefill_toks < chunk {
			chunk = tail_plan.head_prefill_toks
		}
	}
	dg_verdict := s.dispatch_guard.check_dispatch(active_decodes + prefilling.len, 0, chunk)
	if dg_verdict.allowed && dg_verdict.clamped_prefill > 0 && dg_verdict.clamped_prefill < chunk {
		chunk = dg_verdict.clamped_prefill
	}
	if cfg.sloweave_target_itl_ms > 0 {
		s.slo_weave.target_itl_ms = f32(cfg.sloweave_target_itl_ms)
		s.slo_weave.max_chunk = if has_gen && cfg.shared_chunk_size > 0 && cfg.shared_chunk_size < cfg.chunk_size {
			cfg.shared_chunk_size
		} else {
			cfg.chunk_size
		}
		s.slo_weave.min_chunk = if cfg.shared_chunk_size >= 1024 {
			1024
		} else if cfg.shared_chunk_size >= 64 {
			cfg.shared_chunk_size
		} else {
			64
		}
		mut sw_chunk := s.slo_weave.adaptive_chunk_size(active_decodes, s.last_step_ms, s.streams_row_cap)
		if cfg.page_size > 0 && sw_chunk >= cfg.page_size {
			sw_chunk = (sw_chunk / cfg.page_size) * cfg.page_size
		}
		if sw_chunk > 0 && sw_chunk < chunk {
			chunk = sw_chunk
		}
	}
	// Pick batch BEFORE dividing streams_row_cap so shared-chunk single-job
	// dispatch does not get divided by the total number of waiting prefill jobs.
	mut batch := prefilling
	mut coalesced_short := false
	if prefilling.len >= 2 && max_pre_prompt <= 512 {
		mut short_batch := []int{cap: 8}
		mut tok_sum := 0
		for pid in prefilling {
			if short_batch.len >= 8 {
				break
			}
			mut pleft := 0
			for j in s.jobs {
				if j.id == pid {
					pleft = j.prompt_left
					break
				}
			}
			if pleft <= 0 || pleft > 512 {
				continue
			}
			if tok_sum + pleft <= 512 {
				short_batch << pid
				tok_sum += pleft
			}
		}
		if short_batch.len >= 2 {
			batch = short_batch.clone()
			coalesced_short = true
		}
	}
	if !coalesced_short && has_gen {
		if cfg.shared_chunk_size > 0 && cfg.shared_chunk_size < chunk {
			chunk = cfg.shared_chunk_size
		}
		idx := s.prefill_rot % prefilling.len
		s.prefill_rot++
		batch = [prefilling[idx]]
	}
	if s.streams_row_cap > 0 && batch.len > 0 {
		mut per_job := s.streams_row_cap / batch.len
		if per_job < 1 {
			per_job = 1
		}
		if per_job < chunk {
			chunk = per_job
		}
	}
	return batch, chunk
}

// Preserved signature used by truth conformance.
pub fn (mut s Scheduler) step(mtp_short []u32, simulated_accept int) StepSummary {
	cfg := s.cfg_store.snapshot()
	pre_ids, chunk := s.next_prefill_batch()
	for mut j in s.jobs {
		if j.id in pre_ids && j.prompt_left > 0 {
			take := if j.prompt_left < chunk { j.prompt_left } else { chunk }
			j.prompt_left -= take
			j.prefill_ingested += take
			j.seq_len += take
			if j.prompt_left == 0 {
				j.is_generating = true
				if !j.disable_prefix_cache {
					j_prefix_keys := if j.radix_tokens.len > 0 { j.radix_tokens } else { j.tokens }
					_, inserted := s.radix_tree.insert_prefix_with_state_tracked(j_prefix_keys[..j.prefill_ingested],
						j.page_ids, cfg.page_size, -1, 0)
					if inserted.len > 0 {
						s.pt.pin_pages(inserted)
					}
				}
			}
		}
	}
	eff_replay_max := if cfg.replay_max_tokens > 1023 {
		1023
	} else {
		cfg.replay_max_tokens
	}
	rcfg := replay.ReplayConfig{
		hybrid_tokens: cfg.hybrid_tokens
		max_tokens:    eff_replay_max
		gate_rounds:   cfg.replay_gate_rounds
		relax_veto:    cfg.replay_relax_veto
		skip_mtp:      cfg.replay_skip_mtp
		batch_cap:     cfg.replay_batch_cap
		ramp_cap:      cfg.replay_ramp_cap
		hyst:          cfg.replay_hyst
		anchor_chunk:  cfg.replay_anchor_chunk
	}
	mut dec_n := 0
	mut replay_n := 0
	for j in s.jobs {
		if j.is_generating {
			dec_n++
			if j.bandit.streak >= rcfg.gate_rounds {
				replay_n++
			}
		}
	}
	skip_mtp := rcfg.skip_mtp && dec_n > 0 && replay_n == dec_n
	mut max_w := cfg.draft_tokens
	if skip_mtp {
		max_w = cfg.hybrid_tokens
	}
	mut staged_toks := []u32{}
	for mut j in s.jobs {
		if !j.is_generating {
			continue
		}
		j.gdn_state.stage_begin()
		sm := j.suffix_idx.match_fast(j.tokens, rcfg.max_tokens)
		w := if sm.matched >= cfg.hybrid_tokens {
			j.bandit.target_width(rcfg, sm.matched, replay_n, dec_n)
		} else {
			cfg.draft_tokens
		}
		if w > max_w {
			max_w = w
		}
		acc := if simulated_accept < w { simulated_accept } else { w }
		if sm.matched >= cfg.hybrid_tokens && j.bandit.mtp_agrees(rcfg, mtp_short, sm.draft, sm.matched) {
			j.bandit.observe(rcfg, w, acc)
		}
		if acc > 0 {
			staged_toks.clear()
			for ti := 0; ti < acc; ti++ {
				staged_toks << if ti < sm.draft.len {
					sm.draft[ti]
				} else if j.tokens.len > 0 {
					j.tokens[j.tokens.len - 1]
				} else {
					u32(0)
				}
			}
			j.gdn_state.advance_tokens(staged_toks)
			j.gdn_state.stage_commit(acc)
		} else {
			j.gdn_state.stage_discard()
		}
		if j.tokens.len >= 2 {
			s.store.insert(u64(j.tokens[j.tokens.len - 2]), j.tokens[j.tokens.len - 1])
		}
	}
	total_rows := dec_n * (max_w + 1)
	bucket := if s.recovery.is_eager_fallback() {
		0
	} else {
		select_graph_bucket(total_rows, cfg.graph_buckets)
	}
	s.last_graph_bucket = bucket
	return StepSummary{
		prefill_jobs: pre_ids
		prefill_toks: if pre_ids.len > 0 { chunk } else { 0 }
		decode_jobs:  dec_n
		graph_bucket: bucket
		draft_width:  max_w
		skipped_mtp:  skip_mtp
	}
}
