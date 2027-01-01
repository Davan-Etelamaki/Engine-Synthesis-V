module core

import cognition.policy as cog_policy
import config
import draft.control
import draft.methods
import draft.replay
import draft.store
import draft.template
import kv.alloc
import multimodal
import recovery
import scheduler.infra
import scheduler.policy
import time

pub fn (mut s Scheduler) step_batch() ![]StepOutput {
	cfg := s.cfg_store.snapshot()
	return s.step_batch_with_cfg(&cfg)
}

pub fn (mut s Scheduler) step_batch_with_cfg(cfg &config.RuntimeConfig) ![]StepOutput {
	step_t0 := time.sys_mono_now()
	s.step_counter++
	s.counters.add_relaxed(counter_slot_steps, 1)
	// Sparse-attention block gate evaluated from live job context lengths.
	mut max_active_seq := 0
	for j in s.jobs {
		if !j.cancelled && !j.faulted && !j.finished && j.seq_len > max_active_seq {
			max_active_seq = j.seq_len
		}
	}
	gate_ratio := if cfg.page_size > 0 { cfg.page_size } else { 1 }
	gate_budget := if cfg.mtp_shortlist_blocks > 0 {
		cfg.mtp_shortlist_blocks * gate_ratio
	} else {
		cfg.max_seq_len
	}
	s.last_sparse_block_gate = infra.evaluate_sparse_block_gate(max_active_seq, cfg.chunk_size,
		gate_ratio, gate_budget, 0) or {
		return error('sparse block gate evaluation failed: ${err.msg()}')
	}
	// Periodic cross-process GPU budget orphan reclamation (zero reservation).
	if s.gpu_budget_ledger_ready && (s.step_counter & 63) == 0 {
		gkey := infra.GrantKey{ dev: s.gpu_budget_grant_dev, ino: s.gpu_budget_grant_ino }
		s.gpu_budget_ledger.execute_grant_lifecycle(s.gpu_budget_grant_pool, gkey, 0, false) or {
			eprintln('[scheduler] WARN: gpu budget orphan reclamation failed: ${err.msg()}')
			s.counters.add_relaxed(counter_slot_policy_errors, 1)
		}
		s.gpu_budget_grant_ino++
	}
	if s.cognition_step_cfg.factorspec.enabled || s.cognition_step_cfg.loop_gear.enabled
		|| s.cognition_step_cfg.head_packed.enabled || s.cognition_step_cfg.cohort_ctrl.enabled {
		plan := cog_policy.plan_cognition_step(s.cognition_step_cfg) or {
			s.counters.add_relaxed(counter_slot_policy_errors, 1)
			return err
		}
		s.last_cognition_plan = plan
	}
	if s.radix_tree.seal_slot == unsafe { nil } {
		s.radix_tree.seal_slot = &s.recovery.seal_slot
	}
	if s.cognition_guard_cfg.margin_enabled || s.cognition_guard_cfg.ppr_enabled
		|| s.cognition_guard_cfg.gdn_audit_enabled || s.cognition_guard_cfg.moe_audit_enabled
		|| s.cognition_guard_cfg.quant_audit_enabled || s.cognition_guard_cfg.cert_enabled
		|| s.cognition_guard_cfg.retrieval_sketch_enabled {
		guard_res := cog_policy.cognition_policy_guard(s.cognition_guard_cfg) or {
			s.counters.add_relaxed(counter_slot_policy_errors, 1)
			return err
		}
		s.last_cognition_guard = guard_res
		if s.cognition_guard_cfg.gdn_audit_enabled && !guard_res.gdn_zero_write_ok {
			s.counters.add_relaxed(counter_slot_policy_errors, 1)
			return error('cognition gdn zero-write decay audit failed')
		}
	}
	s.set_ev_draft_enabled(cfg.ev_draft_enabled)
	s.set_adapt_k_enabled(cfg.spec_adapt_k)
	s.set_spec_pv_enabled(cfg.sparse_spec_enabled)
	if s.ecu_sup.enabled && (s.decode_age_steps & 255) == 0 {
		cg := policy.read_cgroup_mem_stats()
		ecu_verdict := s.apply_ecu_supervision(&policy.EcuInputSnapshot{
			cgroup: cg
		})
		if ecu_verdict.pause_admissions {
			eprintln('[scheduler] WARN: ecu paused admissions pressure=${ecu_verdict.pressure}')
		}
	}
	if s.placement_solver.enabled && cfg.sloweave_target_itl_ms > 0
		&& s.placement_solver.last_solution.optimal_batch == 0 {
		sol := s.solve_placement_budget(policy.SolverConstraints{
			max_batch_upper: cfg.max_batch_size
			min_chunk:       if cfg.chunk_size > 0 { cfg.chunk_size } else { 64 }
			max_chunk:       cfg.chunk_size
			target_itl_ms:   f64(cfg.sloweave_target_itl_ms)
		})
		if !sol.feasible {
			eprintln('[scheduler] WARN: placement infeasible: ${sol.infeasible_reason}')
		}
	}
	if s.cluster_ctrl.pp_plan.shards.len > 1 {
		if !s.cluster_ctrl.sync_stage_peer(u64(s.decode_age_steps), '', '') {
			eprintln('[scheduler] WARN: stage peer sync rejected step=${s.decode_age_steps}')
		}
		workers := s.cluster_ctrl.pp_plan.shards.len
		if (s.step_counter & 63) == 0 && workers >= infra.shm_min_workers && workers <= infra.shm_max_workers {
			rpc_payload := 'step=${s.step_counter};jobs=${s.jobs.len};age=${s.decode_age_steps}'.bytes()
			liveness, rpc_shutdown := infra.supervise_cluster_rpc_step(workers, rpc_payload,
				time.now().unix_milli()) or {
				return error('cluster RPC supervision failed: ${err.msg()}')
			}
			if liveness.alerted_consumers.len > 0 {
				eprintln('[scheduler] WARN: cluster RPC alerted consumers=${liveness.alerted_consumers.len}')
			}
			if rpc_shutdown {
				return error('cluster RPC supervision entered graceful shutdown')
			}
		}
	}
	for j in s.jobs {
		if j.faulted {
			if !s.cluster_ctrl.on_replica_fault(0) {
				eprintln('[scheduler] WARN: replica fault auto-heal failed replica=0')
			}
			break
		}
	}
	mut pre_ids, mut chunk := s.next_prefill_batch_with_cfg(cfg)
	if s.gdn_mgr.bounded_resident && s.gdn_mgr.resident_cap >= 2 {
		usable_res := s.gdn_mgr.resident_cap - 1
		if pre_ids.len > usable_res {
			pre_ids = pre_ids[..usable_res].clone()
		}
	}
	if s.placement_solver.enabled && s.placement_solver.last_solution.feasible
		&& s.placement_solver.last_solution.optimal_chunk > 0
		&& chunk > s.placement_solver.last_solution.optimal_chunk {
		chunk = s.placement_solver.last_solution.optimal_chunk
	}
	ps := if cfg.page_size > 0 { cfg.page_size } else { 256 }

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
	mut batchable_dec_n := 0
	for j in s.jobs {
		if !j.cancelled && !j.faulted && !j.finished && j.is_generating {
			dec_n++
			if j.bandit.streak >= rcfg.gate_rounds {
				replay_n++
			}
			if !s.side_lane.is_owner_borrowed(j.id) && j.loop_passes == 1
				&& j.forced_draft_tokens.len == 0 {
				batchable_dec_n++
			}
		}
	}
	ctrl := s.recovery.control_slot.read_or_fallback(s.step_counter, recovery.default_local_control_advice())
	ctrl_spec_off := ctrl.from_control_plane && !ctrl.advice.spec_enabled
	draft_enabled := !ctrl_spec_off && cfg.draft_mode != 'off'
		&& (cfg.draft_mode == 'ngram' || cfg.draft_mode == 'dflash' || cfg.draft_mode == 'hybrid' || cfg.draft_tokens > 0 || cfg.mtp_draft_tokens > 0)
	dflash_active := cfg.draft_mode == 'dflash' || cfg.dflash_model_dir.len > 0
		|| cfg.draft_model_dir.len > 0
	batch_spec_supported := cfg.batch_spec_enabled && dflash_active && cfg.gdn_staged
		&& batchable_dec_n >= 2 && batchable_dec_n <= 8
	batch_suppress_spec := s.forward_batch_fn != none
		&& (cfg.max_batch_size <= 0 || cfg.max_batch_size >= 2) && batchable_dec_n >= 2
		&& !batch_spec_supported
	skip_mtp := (draft_enabled && cfg.draft_mode == 'ngram') || batch_suppress_spec
	if skip_mtp {
		s.mtp_skipped_steps++
	}
	if batch_suppress_spec {
		s.batch_spec_suppressed_steps++
	}

	// Estimate graph bucket for this batch step
	mut max_w := if !draft_enabled || batch_suppress_spec {
		0
	} else if skip_mtp {
		cfg.hybrid_tokens
	} else if dflash_active && cfg.draft_tokens > cfg.mtp_draft_tokens {
		cfg.draft_tokens
	} else {
		cfg.mtp_draft_tokens
	}
	if draft_enabled && !batch_suppress_spec {
		for j in s.jobs {
			if j.is_generating && j.bandit.cap > max_w {
				max_w = j.bandit.cap
			}
		}
	}
	if ctrl.from_control_plane && ctrl.advice.max_draft_width > 0 && max_w > ctrl.advice.max_draft_width {
		max_w = ctrl.advice.max_draft_width
	}
	total_rows := dec_n * (max_w + 1) + pre_ids.len * (if chunk > 0 { chunk } else { 1 })
	bucket := if s.recovery.is_eager_fallback() || ctrl_spec_off {
		0
	} else {
		select_graph_bucket(total_rows, cfg.graph_buckets)
	}
	s.last_graph_bucket = bucket

	mut outputs := []StepOutput{cap: s.jobs.len}
	mut did_prefill_jids := map[int]bool{}
	// Eviction-only dual-channel recall gate (opt-in, default off).
	// ForwardVerifyOutput carries no logit distribution, so evaluate() receives
	// live evicted_tokens and match_len only, never fabricated entropy/margin/p_stop.
	recall_cfg := methods.ExactRecallGateConfig{}
	recall_cfg.validate() or {
		return error('exact recall gate config invalid: ${err.msg()}')
	}
	ev_pages := s.pt.evictions_to_ram + s.pt.demotions_to_disk
	evicted_toks := if ev_pages > ~u64(0) / u64(ps) { ~u64(0) } else { ev_pages * u64(ps) }
	mut recall_gate_state := methods.ExactRecallGateState{}

	// Pass 1: Prefill jobs
	empty_u32 := []u32{}
	empty_i32 := []i32{}
	empty_f64 := []f64{}
	empty_int := []int{}
	empty_u8 := []u8{}
	prefill_t0 := time.sys_mono_now()
	mut prefill_toks_step := 0
	if pre_ids.len >= 2 {
		if fwd_b := s.forward_batch_fn {
			mut cand_jids := []int{cap: 8}
			mut cand_takes := []int{cap: 8}
			mut cand_aligned := []int{cap: 8}
			for idx := 0; idx < s.jobs.len; idx++ {
				j := &s.jobs[idx]
				if j.cancelled || j.faulted || j.finished || s.side_lane.is_owner_borrowed(j.id) {
					continue
				}
				if j.id in pre_ids && j.prompt_left > 0 && j.loop_passes == 1 && j.image_spans.len == 0 {
					aligned_toks := if j.tokens.len > ps {
						((j.tokens.len - 1) / ps) * ps
					} else {
						0
					}
					mut take := if j.prompt_left < chunk { j.prompt_left } else { chunk }
					start_pos := j.prefill_ingested
					if cfg.uniprefill_keep_ratio >= f32(0.999) && s.on_snapshot_milestone != none && aligned_toks >= ps {
						if start_pos < aligned_toks && start_pos + take > aligned_toks {
							take = aligned_toks - start_pos
						}
						for cp in j.checkpoint_positions {
							if cp > start_pos {
								cp_aligned := ((cp + ps - 1) / ps) * ps
								if cp_aligned >= ps && cp_aligned <= aligned_toks
									&& start_pos < cp_aligned && start_pos + take > cp_aligned {
									take = cp_aligned - start_pos
								}
							}
						}
					}
					if take > 0 && take <= 512 && cand_jids.len < 8 {
						cand_jids << j.id
						cand_takes << take
						cand_aligned << aligned_toks
					}
				}
			}
			if cand_jids.len >= 2 {
				mut common_len := cand_takes[0]
				for t in cand_takes {
					if t < common_len {
						common_len = t
					}
				}
				mut max_group := cand_jids.len
				for max_group > 1 && max_group * common_len > 512 {
					max_group--
				}
				if max_group >= 2 && common_len > 0 {
					group_jids := cand_jids[..max_group].clone()
					mut prep_jids := []int{cap: max_group}
					mut prep_starts := []int{cap: max_group}
					mut prep_aligned := []int{cap: max_group}
					mut batch_inps := []ForwardVerifyInput{cap: max_group}
					for gi := 0; gi < max_group; gi++ {
						cur_jid := group_jids[gi]
						mut j_idx := -1
						for si, sj in s.jobs {
							if sj.id == cur_jid {
								j_idx = si
								break
							}
						}
						if j_idx < 0 {
							continue
						}
						mut j := &s.jobs[j_idx]
						start_pos := j.prefill_ingested
						end_pos := start_pos + common_len
						chunk_toks := unsafe { j.tokens[start_pos..end_pos] }
						if j.kv_noop_limit <= 0 || j.seq_len + common_len > j.kv_noop_limit {
							need_pages := (common_len + ps - 1) / ps + 1
							s.ensure_free_pages_protecting(need_pages, group_jids)
							j_idx = -1
							for si, sj in s.jobs {
								if sj.id == cur_jid {
									j_idx = si
									break
								}
							}
							if j_idx < 0 {
								continue
							}
							j = &s.jobs[j_idx]
						}
						j.page_ids = s.pt.append_tokens_kv(j.id, chunk_toks) or {
							did_prefill_jids[j.id] = true
							outputs << s.fault_job(j_idx, 'prefill_kv', err.msg(), bucket)
							continue
						}
						j.kv_noop_limit = j.page_ids.len * ps
						ensured_slot := s.ensure_resident_gdn_slot(j_idx, group_jids) or {
							did_prefill_jids[j.id] = true
							outputs << s.fault_job(j_idx, 'gdn_swap', err.msg(), bucket)
							continue
						}
						if ensured_slot < 0 {
							did_prefill_jids[j.id] = true
							outputs << s.fault_job(j_idx, 'gdn_swap', 'invalid resident gdn slot', bucket)
							continue
						}
						j.gdn_state.advance_tokens(chunk_toks)
						did_prefill_jids[j.id] = true
						prep_jids << j.id
						prep_starts << start_pos
						prep_aligned << cand_aligned[gi]
						batch_inps << ForwardVerifyInput{
							job_id:             j.id
							gdn_slot:           j.gdn_slot
							prefix:             unsafe { j.tokens[..end_pos] }
							draft_tokens:       empty_u32
							is_prefill:         true
							prefill_len:        common_len
							prefill_synced_len: j.prefix_synced_len
							prefill_has_more:   end_pos < j.tokens.len
							loop_passes:        j.loop_passes
						}
					}
					if batch_inps.len > 0 {
						if batch_outs := fwd_b(batch_inps) {
							if batch_outs.len != prep_jids.len {
								mismatch_msg := 'batched prefill returned ${batch_outs.len} outputs for ${prep_jids.len} inputs'
								eprintln('[scheduler] FATAL: ${mismatch_msg}')
								for pjid in prep_jids {
									for si, sj in s.jobs {
										if sj.id == pjid {
											outputs << s.fault_job(si, 'prefill_forward_mismatch', mismatch_msg, bucket)
											break
										}
									}
								}
							} else {
								for pi, pjid in prep_jids {
									mut j_idx := -1
									for si, sj in s.jobs {
										if sj.id == pjid {
											j_idx = si
											break
										}
									}
									if j_idx < 0 {
										continue
									}
									if term_out := s.handle_terminal_verify_outcome(j_idx, &batch_outs[pi], bucket) {
										outputs << term_out
										continue
									}
									mut j := &s.jobs[j_idx]
									start_pos := prep_starts[pi]
									end_pos := start_pos + common_len
									outputs << s.finish_prefill_job(mut j, cfg, ps, start_pos, end_pos, common_len, prep_aligned[pi], bucket)
									prefill_toks_step += common_len
								}
							}
						} else {
							for pjid in prep_jids {
								for si, sj in s.jobs {
									if sj.id == pjid {
										outputs << s.fault_job(si, 'prefill_forward', err.msg(), bucket)
										break
									}
								}
							}
						}
					}
				}
			}
		}
	}
	for idx := 0; idx < s.jobs.len; idx++ {
		mut j := &s.jobs[idx]
		if did_prefill_jids[j.id] || j.cancelled || j.faulted || j.finished || s.side_lane.is_owner_borrowed(j.id) {
			continue
		}
		if j.id in pre_ids && j.prompt_left > 0 {
			did_prefill_jids[j.id] = true
			aligned_toks := if j.tokens.len > ps { ((j.tokens.len - 1) / ps) * ps } else { 0 }
			mut take := if j.prompt_left < chunk { j.prompt_left } else { chunk }
			start_pos := j.prefill_ingested
			if cfg.uniprefill_keep_ratio >= f32(0.999) && s.on_snapshot_milestone != none && aligned_toks >= ps {
				if start_pos < aligned_toks && start_pos + take > aligned_toks {
					take = aligned_toks - start_pos
				}
				for cp in j.checkpoint_positions {
					if cp > start_pos {
						cp_aligned := ((cp + ps - 1) / ps) * ps
						if cp_aligned >= ps && cp_aligned <= aligned_toks
							&& start_pos < cp_aligned && start_pos + take > cp_aligned {
							take = cp_aligned - start_pos
						}
					}
				}
			}
			if j.image_spans.len > 0 {
				adj_end := multimodal.adjust_chunk_end_for_image_spans(start_pos, start_pos + take,
					j.tokens.len, j.image_spans)
				if adj_end > start_pos {
					take = adj_end - start_pos
				}
			}
			end_pos := start_pos + take
			chunk_toks := unsafe { j.tokens[start_pos..end_pos] }
			if j.kv_noop_limit <= 0 || j.seq_len + take > j.kv_noop_limit {
				need_pages := (take + ps - 1) / ps + 1
				cur_jid := j.id
				s.ensure_free_pages_protecting(need_pages, pre_ids)
				mut new_idx := -1
				for si, sj in s.jobs {
					if sj.id == cur_jid {
						new_idx = si
						break
					}
				}
				if new_idx < 0 {
					continue
				}
				idx = new_idx
				j = &s.jobs[idx]
			}
			j.page_ids = s.pt.append_tokens_kv(j.id, chunk_toks) or {
				outputs << s.fault_job(idx, 'prefill_kv', err.msg(), bucket)
				continue
			}
			j.kv_noop_limit = j.page_ids.len * ps
			ensured_slot := s.ensure_resident_gdn_slot(idx, pre_ids) or {
				outputs << s.fault_job(idx, 'gdn_swap', err.msg(), bucket)
				continue
			}
			if ensured_slot < 0 {
				outputs << s.fault_job(idx, 'gdn_swap', 'invalid resident gdn slot', bucket)
				continue
			}
			j.gdn_state.advance_tokens(chunk_toks)
			if fwd := s.forward_fn {
				if fwd_out := fwd(ForwardVerifyInput{
					job_id:             j.id
					gdn_slot:           j.gdn_slot
					prefix:             unsafe { j.tokens[..end_pos] }
					draft_tokens:       empty_u32
					is_prefill:         true
					prefill_len:        take
					prefill_synced_len: j.prefix_synced_len
					prefill_has_more:   end_pos < j.tokens.len
					loop_passes:        j.loop_passes
				}) {
					if term_out := s.handle_terminal_verify_outcome(idx, &fwd_out, bucket) {
						outputs << term_out
						continue
					}
					if fwd_out.finished && end_pos < j.tokens.len {
						eprintln('[scheduler] WARN: prefill forward finished early job=${j.id}')
					}
				} else {
					outputs << s.fault_job(idx, 'prefill_forward', err.msg(), bucket)
					continue
				}
			}
			outputs << s.finish_prefill_job(mut j, cfg, ps, start_pos, end_pos, take, aligned_toks, bucket)
			prefill_toks_step += take
		}
	}

	prefill_ns := if prefill_toks_step > 0 { time.sys_mono_now() - prefill_t0 } else { i64(0) }
	if prefill_toks_step > 0 {
		s.counters.add_relaxed(counter_slot_prefill_toks, u64(prefill_toks_step))
		pf_us := f64(prefill_ns) / 1000.0
		s.stage_prof.record_stage('prefill_step', pf_us, prefill_toks_step)
		s.kernel_cov.record_kernel_launch('prefill_batch', prefill_toks_step, pf_us)
	}

	// Pass 2a: Prepare decode jobs (propose -> merge -> speculative KV/GDN advance)
	decode_t0 := time.sys_mono_now()
	mut decode_toks_step := 0
	mut all_dec_ids := []int{cap: dec_n}
	for idx := 0; idx < s.jobs.len; idx++ {
		if !did_prefill_jids[s.jobs[idx].id] && !s.jobs[idx].cancelled && !s.jobs[idx].faulted
			&& !s.jobs[idx].finished && s.jobs[idx].is_generating
			&& !s.side_lane.is_owner_borrowed(s.jobs[idx].id) {
			all_dec_ids << s.jobs[idx].id
		}
	}
	mut active_dec_ids := all_dec_ids.clone()
	if s.gdn_mgr.bounded_resident && s.gdn_mgr.resident_cap >= 2 {
		usable_res := s.gdn_mgr.resident_cap - 1
		if all_dec_ids.len > usable_res {
			mut picked := []int{cap: usable_res}
			rot := int(u64(s.step_counter) % u64(all_dec_ids.len))
			for k := 0; k < usable_res; k++ {
				picked << all_dec_ids[(rot + k) % all_dec_ids.len]
			}
			active_dec_ids = picked.clone()
		}
	}
	mut preps := []DecodePrep{cap: active_dec_ids.len}
	mut gs_cand := []u32{}
	for idx := 0; idx < s.jobs.len; idx++ {
		if did_prefill_jids[s.jobs[idx].id] {
			continue
		}
		mut j := &s.jobs[idx]
		if j.cancelled || j.faulted || j.finished || !j.is_generating
			|| s.side_lane.is_owner_borrowed(j.id) || j.id !in active_dec_ids {
			continue
		}
		ensured_slot := s.ensure_resident_gdn_slot(idx, active_dec_ids) or {
			outputs << s.fault_job(idx, 'gdn_swap', err.msg(), bucket)
			continue
		}
		if ensured_slot < 0 {
			outputs << s.fault_job(idx, 'gdn_swap', 'invalid resident gdn slot', bucket)
			continue
		}

		// Enforce per-request context limit before proposing/decoding.
		ctx_limit := if j.max_context_tokens > 0 && j.max_context_tokens < cfg.max_seq_len {
			j.max_context_tokens
		} else {
			cfg.max_seq_len
		}
		if j.seq_len >= ctx_limit {
			j.finished = true
			j.finish_reason = 'length'
			s.completed_jobs++
			s.release_job_resources(j)
			outputs << StepOutput{
				job_id:        j.id
				finished:      true
				finish_reason: 'length'
				graph_bucket:  bucket
			}
			continue
		}

		// Decode phase: propose -> merge -> speculative KV/GDN advance -> verify -> accept/rewind
		mut draft_tokens := fresh_u32_buf()
		mut used_replay := false
		mut used_template := false
		mut draft_source := replay.DraftSource.none
		mut job_bypass_mtp := false
		mut replay_matched := 0
		draft_t0 := time.sys_mono_now()
		job_nospec := j.decode_mode == 'nospec'
		j_sp := j.sample_params()
		fixed_greedy := should_use_fixed_greedy_spec_width(j_sp, j.want_logprobs)
		job_draft_on := !job_nospec && (draft_enabled || (j.decode_mode == 'spec' && !ctrl_spec_off && (dflash_active || cfg.draft_tokens > 0 || cfg.mtp_draft_tokens > 0 || cfg.suffix_replay_enabled)))
		if !job_nospec && j.forced_draft_tokens.len > 0 {
			replace_u32_slice(mut draft_tokens, j.forced_draft_tokens)
			j.forced_draft_tokens.clear()
			draft_source = .replay
		} else if job_draft_on && batch_suppress_spec && j.loop_passes == 1 {
			// Multi-lane decode: batch normal lanes into one forward_batch_fn call
			// instead of serializing per-lane speculation. Only peel off a lane for
			// proven high-confidence long literal context replay (>= 16 matched tokens),
			// routed through target_width / effective_replay_cap / merge_drafts.
			j.ingest_sam_delta(j.tokens.len)
			if !fixed_greedy && cfg.suffix_replay_enabled {
				min_match := if j.bandit.streak >= rcfg.gate_rounds {
					cfg.hybrid_tokens
				} else {
					12
				}
				mut sm := replay.SuffixMatch{}
				if j.sam.follow_pos >= 0 && j.tokens.len >= 4 {
					recent_start := if j.tokens.len > 128 { j.tokens.len - 128 } else { 0 }
					sm = j.sam.match_sticky_follow(j.tokens[recent_start..], rcfg.max_tokens)
				}
				if sm.matched < min_match {
					sm = j.sam.match_suffix_sam_tiled_seeded(min_match, rcfg.max_tokens)
				}
				if sm.matched < min_match {
					sm = j.suffix_idx.match_fast(j.tokens, rcfg.max_tokens)
					if sm.matched >= min_match && sm.match_pos >= 0 {
						j.sam.seed_follow(sm.match_pos)
					}
				}
				if sm.matched >= min_match && sm.draft.len > 0 {
					peel_w := j.bandit.target_width(rcfg, sm.matched, replay_n, dec_n)
					policy_ok := !fixed_greedy && s.spec_ctrl.should_select_suffix(sm.matched, peel_w, dec_n)
					peel_state := replay.RowDraftState{
						row_id:               idx
						bandit:               j.bandit
						cfg:                  rcfg
						gs_mtp_ride:          false
						gs_union:             false
						matched:              sm.matched
						n_replay_rows:        replay_n
						total_rows:           dec_n
						replay_cap:           j.bandit.cap
						replay_streak:        j.bandit.streak
						replay_ramp_cap:      cfg.replay_ramp_cap
						replay_relax_veto:    cfg.replay_relax_veto
						replay_batch_cap:     cfg.replay_batch_cap
						replay_skip_mtp:      cfg.replay_skip_mtp
						suffix_policy_active: policy_ok
					}
					peel_mtp := if s.forward_fn != none { j.last_mtp_tokens } else { empty_u32 }
					merged_peel := replay.merge_drafts(peel_mtp, empty_u32, sm.draft, peel_state)
					if merged_peel.used_replay && merged_peel.tokens.len > 0 {
						draft_tokens = merged_peel.tokens
						used_replay = true
						draft_source = merged_peel.source
						replay_matched = sm.matched
					}
				}
			}
		} else if job_draft_on {
			is_dflash := cfg.draft_mode == 'dflash'
			if !is_dflash && j.adapt_bypass_steps > 0 {
				j.adapt_bypass_steps--
				job_bypass_mtp = true
			}
			j.ingest_sam_delta(j.tokens.len)
			mut sm := replay.SuffixMatch{}
			mut sticky_relock := false
			if !fixed_greedy && cfg.suffix_replay_enabled {
				if j.sam.follow_pos >= 0 && j.tokens.len >= 4 {
					recent_start := if j.tokens.len > 128 { j.tokens.len - 128 } else { 0 }
					sm = j.sam.match_sticky_follow(j.tokens[recent_start..], rcfg.max_tokens)
					if sm.matched >= 4 && sm.draft.len > 0 && j.sam.follow_streak >= 1 {
						sticky_relock = true
					}
				}
				if !sticky_relock && sm.matched < cfg.hybrid_tokens {
					sm = j.sam.match_suffix_sam_tiled_seeded(cfg.hybrid_tokens, rcfg.max_tokens)
				}
				if !sticky_relock && sm.matched < cfg.hybrid_tokens {
					sm = j.suffix_idx.match_fast(j.tokens, rcfg.max_tokens)
					if sm.matched >= cfg.hybrid_tokens && sm.match_pos >= 0 {
						j.sam.seed_follow(sm.match_pos)
					}
				}
			}
			replay_matched = sm.matched
			mtp_cand := if skip_mtp || job_bypass_mtp {
				empty_u32
			} else if s.forward_fn != none {
				j.last_mtp_tokens
			} else {
				// No live forward backend: propose no MTP tokens rather than fabricating them.
				empty_u32
			}
			min_gs := if cfg.min_gs_draft_len > 0 { cfg.min_gs_draft_len } else { 3 }
			mut has_gs_multitok_match := false
			if !fixed_greedy && !is_dflash && cfg.gs_mmap_enabled && j.tokens.len >= min_gs {
				for k in store.gs_ladder {
					if k >= min_gs && j.tokens.len >= k {
						if _ := s.store.lookup(store.ngram_key(j.tokens, k)) {
							has_gs_multitok_match = true
							break
						}
					}
				}
			}
			gs_cand.clear()
			if !fixed_greedy && !is_dflash && cfg.gs_mmap_enabled && (has_gs_multitok_match || (cfg.gs_union && mtp_cand.len > 0)) {
				raw_gs := s.store.predict_chain(j.tokens, cfg.hybrid_tokens)
				if raw_gs.len >= min_gs
					&& (has_gs_multitok_match || (mtp_cand.len > 0 && raw_gs[0] == mtp_cand[0])) {
					replace_u32_slice(mut gs_cand, raw_gs)
				}
			}
			suffix_w := if sm.matched >= cfg.hybrid_tokens && sm.draft.len >= 3 {
				j.bandit.target_width(rcfg, sm.matched, replay_n, dec_n)
			} else {
				0
			}
			policy_ok := !fixed_greedy && suffix_w > 0 && s.spec_ctrl.should_select_suffix(sm.matched, suffix_w, dec_n)
			row_state := replay.RowDraftState{
				row_id:               idx
				bandit:               j.bandit
				cfg:                  rcfg
				gs_mtp_ride:          cfg.gs_mtp_ride
				gs_union:             cfg.gs_union
				matched:              sm.matched
				n_replay_rows:        replay_n
				total_rows:           dec_n
				replay_cap:           j.bandit.cap
				replay_streak:        j.bandit.streak
				replay_ramp_cap:      cfg.replay_ramp_cap
				replay_relax_veto:    cfg.replay_relax_veto
				replay_batch_cap:     cfg.replay_batch_cap
				replay_skip_mtp:      cfg.replay_skip_mtp
				suffix_policy_active: policy_ok
				sticky_relock_active: sticky_relock
			}
			merged := replay.merge_drafts(mtp_cand, gs_cand, sm.draft, row_state)
			draft_tokens = merged.tokens
			used_replay = merged.used_replay
			draft_source = merged.source
			if !fixed_greedy && s.digit_vocab_map.ready && cfg.suffix_replay_enabled {
				tpl_draft := j.tpl_extrap.try_propose_over_replay(j.tokens, &s.digit_vocab_map, mtp_cand, draft_tokens, used_replay, j.bandit.full_copy_streak, eff_replay_max)
				if tpl_draft.len > 0 {
					replace_u32_slice(mut draft_tokens, tpl_draft)
					used_replay, used_template, draft_source = true, true, .replay
					s.template_hits++
				}
			}
			if !fixed_greedy && !is_dflash && !used_replay && !used_template && draft_tokens.len > 0 && cfg.suffix_replay_enabled {
				vtail_cap := if eff_replay_max >= 31 { 31 } else { 15 }
				draft_tokens = replay.splice_virtual_tail_suffix(j.tokens, draft_tokens, &j.sam, vtail_cap)
			}
			if !fixed_greedy && !is_dflash && sm.draft.len == 0 && gs_cand.len == 0 && draft_tokens.len == 0 {
				st_cand := s.suffix_drafter.draft(j.tokens, cfg.hybrid_tokens, 0.5)
				if st_cand.len > 0 {
					replace_u32_slice(mut draft_tokens, st_cand)
					draft_source = .ngram
				}
			}
			if draft_tokens.len > 0 && !used_replay {
				if !is_dflash {
					// Live lookup-session splice / PLD leaf graft over the verified token context.
					if !fixed_greedy && cfg.suffix_replay_enabled {
						pipeline_out := s.spec_ctrl.execute_pipeline_mode(control.DraftPipelineRequest{
							mode:            .lookup_session
							corpus:          j.tokens
							verified_prefix: j.tokens
							neural_spine:    draft_tokens
							expected_pos:    j.seq_len
							max_draft:       rcfg.max_tokens
							eos_tokens:      j.stop_tokens
							session_id:      'job_' + j.id.str()
							now_ms:          time.now().unix_milli()
							ttl_ms:          template.lookup_session_default_ttl_ms
						}, mut j.sam) or {
							outputs << s.fault_job(idx, 'lookup_pipeline', 'lookup pipeline step failed job=' + j.id.str() + ': ' + err.msg(), bucket)
							continue
						}
						if pipeline_out.lookup.splice.spliced
							&& pipeline_out.lookup.splice.tokens.len > draft_tokens.len {
							draft_tokens = pipeline_out.lookup.splice.tokens
						}
						if pipeline_out.lookup.grafted.grafted
							&& pipeline_out.lookup.grafted.tokens.len > draft_tokens.len {
							draft_tokens = pipeline_out.lookup.grafted.tokens
						}
						if pipeline_out.lookup.session_hits.len > draft_tokens.len {
							draft_tokens = pipeline_out.lookup.session_hits
						}
					}
					has_lkp := sm.draft.len > 0 || gs_cand.len > 0
					lkp_len := if sm.draft.len > gs_cand.len { sm.draft.len } else { gs_cand.len }
					spec_dec := if fixed_greedy {
						fixed_w := fixed_greedy_spec_width(cfg, draft_enabled, skip_mtp, dflash_active,
							ctrl_spec_off, ctrl.advice.max_draft_width, ctrl.from_control_plane)
						control.SpecDecision{
							policy:      if fixed_w <= 0 { .plain } else if draft_source == .gs_mtp_ride { .lookup } else { .mtp }
							draft_width: fixed_w
						}
					} else if j_sp.is_greedy() {
						s.spec_ctrl.recommend_deterministic(dec_n, has_lkp, lkp_len)
					} else if mtp_cand.len > 0 || sm.draft.len > 0 {
						last_tok := if j.tokens.len > 0 {
							j.tokens[j.tokens.len - 1]
						} else {
							u32(0)
						}
						neural_cand := replay.DraftCandidate{
							kind:       .neural
							tokens:     mtp_cand
							confidence: f32(s.spec_ctrl.obs_pred_ema)
							matched:    mtp_cand.len
						}
						suffix_cand := replay.DraftCandidate{
							kind:       .suffix
							tokens:     sm.draft
							confidence: f32(s.spec_ctrl.lookup_accept_ema)
							matched:    sm.matched
						}
						session_cand := replay.DraftCandidate{
							kind:       .session
							tokens:     empty_u32
							confidence: 0.0
						}
						sel := s.spec_ctrl.select_candidate_policy(dec_n, neural_cand, suffix_cand,
							session_cand, replay.TriUnionConfig{
								max_width:        max_w
								bypass_threshold: cfg.hybrid_tokens
								min_confidence:   0.25
								eos_tokens:       j.stop_tokens
							}, s.smart_tree.enabled, int(last_tok), none, empty_f64, empty_f64, 0, 0.0, 0.0,
							0.0) or {
							return error('select_candidate_policy failed job=${j.id}: ${err.msg()}')
						}
						if sel.merged.bypass_gpu_drafter && sel.merged.tokens.len > draft_tokens.len {
							draft_tokens = sel.merged.tokens
						}
						// Keep the controller's primary speculative-width recommendation; the
						// tri-union result above only extends lookup drafts when it bypasses GPU drafting.
						s.spec_ctrl.recommend(dec_n, has_lkp, lkp_len)
					} else {
						s.spec_ctrl.recommend(dec_n, has_lkp, lkp_len)
					}
					if spec_dec.policy == .plain || spec_dec.draft_width <= 0 {
						draft_tokens.clear()
					} else if spec_dec.draft_width < draft_tokens.len {
						draft_tokens = draft_tokens[..spec_dec.draft_width]
					}
					// Registry drafter dispatch constrains the proposal to the selected profile width.
					if !fixed_greedy && s.spec_ctrl.drafter_registry.profiles.len > 0 && draft_tokens.len > 0 {
						last_tok_d := if j.tokens.len > 0 {
							j.tokens[j.tokens.len - 1]
						} else {
							u32(0)
						}
						first_tok_d := draft_tokens[0]
						dres := s.spec_ctrl.drafter_registry.dispatch_registered_drafter(&s.smart_tree,
							s.spec_ctrl.base_decode_ms, s.smart_tree.enabled, &control.DrafterDispatchConfig{
								dfly2_cfg:         control.Dfly2CrossQsaConfig{
									tap_layers:    empty_int
									graph_buckets: cfg.graph_buckets
									zero_kv:       true
								}
								requested_width:   draft_tokens.len
								batch_size:        dec_n
								markov_max_steps:  draft_tokens.len
								markov_min_conf:   f32(s.spec_ctrl.obs_pred_ema)
								markov_from_tok:   last_tok_d
								markov_to_tok:     first_tok_d
								markov_prob:       f32(s.spec_ctrl.obs_acc_ema)
								tree_root_tok:     last_tok_d
								tree_max_nodes:    draft_tokens.len + 1
								tree_max_depth:    draft_tokens.len
								expected_accept:   s.spec_ctrl.obs_acc_ema
								base_verify_ms:    s.spec_ctrl.base_decode_ms
								latency_budget_ms: f64(cfg.sloweave_target_itl_ms)
							})
						if prof := dres.selected_profile {
							if prof.max_width > 0 && draft_tokens.len > prof.max_width {
								draft_tokens = draft_tokens[..prof.max_width]
							}
						}
					}
				}
				if !is_dflash {
					if !fixed_greedy && s.ev_draft.enabled {
						opt_w := s.ev_draft.optimal_width(draft_tokens.len)
						if opt_w < draft_tokens.len {
							draft_tokens = draft_tokens[..opt_w]
						}
					}
					if !fixed_greedy && s.adapt_k_enabled && draft_tokens.len > 0 {
						if !j_sp.is_greedy() && s.cohort_bandit.arms.len > 0 && s.counterfactual_evals >= 16 {
							acc_ratio := if s.acc_w > 0 { f64(s.acc_a) / f64(s.acc_w) } else { 0.5 }
							ctx_x := [1.0, f64(dec_n) / 8.0, f64(j.seq_len) / 4096.0, acc_ratio]!
							if arm_idx, _ := s.cohort_bandit.select_arm(ctx_x) {
								bandit_k := arm_idx + 1
								if bandit_k > 0 && bandit_k < draft_tokens.len {
									draft_tokens = draft_tokens[..bandit_k]
								}
							}
						} else {
							max_k := if draft_tokens.len > 8 { 8 } else { draft_tokens.len }
							target_k := j.cached_or_recommend_adapt_k(max_k)
							if target_k > 0 && target_k < draft_tokens.len {
								draft_tokens = draft_tokens[..target_k]
							}
						}
					}
					if !fixed_greedy && s.ev_draft.enabled && s.smart_tree.enabled && draft_tokens.len > 0 {
						mut keep := 1
						mut p_acc := f32(1.0)
						for d := 0; d < draft_tokens.len; d++ {
							p_acc *= f32(s.ev_draft.cond_accept_prob(d))
							if !s.smart_tree.should_expand(d, dec_n, p_acc) {
								break
							}
							if d + 1 > keep {
								keep = d + 1
							}
						}
						if keep < draft_tokens.len {
							draft_tokens = draft_tokens[..keep]
						}
					}
				}
			}
		}
		// Cap speculative draft_tokens.len to remaining_budget, ctx_limit, and reserved_pages.
		if draft_tokens.len > 0 {
			mut cap_d := j.max_new_tokens - j.generated_tokens
			rem_ctx := ctx_limit - j.seq_len
			if rem_ctx < cap_d {
				cap_d = rem_ctx
			}
			if j.reserved_pages > 0 {
				rem_res := j.prefix_synced_len + j.reserved_pages * ps - j.seq_len
				if rem_res < cap_d {
					cap_d = rem_res
				}
			}
			if cap_d < 0 {
				cap_d = 0
			}
			if draft_tokens.len > cap_d {
				draft_tokens = draft_tokens[..cap_d]
			}
		}
		proposed := draft_tokens.len
		draft_ms := if proposed > 0 { f64(time.sys_mono_now() - draft_t0) / 1e6 } else { 0.0 }
		if proposed > 0 {
			draft_tokens = s.stage_transfer_draft_tokens(j.id, draft_tokens)!
		}
		if used_replay {
			s.replay_hits++
		}
		j.last_draft_source = draft_source

		j.gdn_state.stage_begin()
		if proposed > 0 {
			if j.kv_noop_limit <= 0 || j.seq_len + proposed > j.kv_noop_limit {
				need_pages := (proposed + ps - 1) / ps + 1
				cur_jid := j.id
				s.ensure_free_pages_protecting(need_pages, active_dec_ids)
				mut new_idx := -1
				for si, sj in s.jobs {
					if sj.id == cur_jid {
						new_idx = si
						break
					}
				}
				if new_idx < 0 {
					continue
				}
				idx = new_idx
				j = &s.jobs[idx]
			}
			j.page_ids = s.pt.append_tokens_kv(j.id, draft_tokens) or {
				outputs << s.fault_job(idx, 'decode_kv_speculate', err.msg(), bucket)
				continue
			}
			fence_epoch := s.step_counter + 1
			if !s.tag_decode_page_fences(idx, j.page_ids, fence_epoch, bucket, mut outputs) {
				continue
			}
			j.kv_noop_limit = j.page_ids.len * ps
			j.gdn_state.advance_tokens(draft_tokens)
		}

		use_partial := proposed > 0 && s.spec_pv.should_use_partial_verify(j.generated_tokens, j.seq_len)
		inp := ForwardVerifyInput{
			job_id:             j.id
			gdn_slot:           j.gdn_slot
			prefix:             j.tokens
			draft_tokens:       draft_tokens
			draft_parents:      if draft_source == .mtp && j.last_mtp_parents.len == draft_tokens.len {
				j.last_mtp_parents
			} else {
				empty_i32
			}
			is_prefill:         false
			prefill_synced_len: j.prefix_synced_len
			loop_passes:        j.loop_passes
			use_partial_kv:     use_partial
			partial_kv_ratio:   if use_partial { s.spec_pv.partial_kv_ratio } else { f32(1.0) }
			skip_mtp:           skip_mtp || job_bypass_mtp || job_nospec
				|| (used_template && j.tpl_extrap.streak >= 1)
				|| (used_replay && cfg.replay_skip_mtp
					&& (j.bandit.full_copy_streak >= 1 || replay_matched >= 16))
			sample_params:      j.sample_params()
		}
		eligible := s.forward_batch_fn != none && (proposed == 0 || batch_spec_supported) && j.loop_passes == 1 && !use_partial
		preps << DecodePrep{
			idx:           idx
			jid:           j.id
			draft_tokens:  draft_tokens
			used_replay:   used_replay
			used_template: used_template
			draft_source:  draft_source
			proposed:      proposed
			draft_ms:      draft_ms
			matched:       replay_matched
			use_partial:   use_partial
			input:         inp
			eligible:      eligible
		}
	}

	// Pass 2b: Multi-lane batched decode for >= 2 eligible non-speculative jobs
	if batch_fn := s.forward_batch_fn {
		mut elig_indices := []int{cap: preps.len}
		for pi, p in preps {
			if p.eligible {
				elig_indices << pi
			}
		}
		if elig_indices.len >= 2 {
			mut batch_inps := []ForwardVerifyInput{cap: elig_indices.len}
			mut elig_jids := []int{cap: elig_indices.len}
			for pi in elig_indices {
				batch_inps << preps[pi].input
				elig_jids << preps[pi].jid
			}
			job_sps, job_hetero := s.batch_sample_params_for_jobs(elig_jids)
			batch_sps, is_hetero := build_batch_sample_params(batch_inps)
			for bi := 0; bi < batch_inps.len; bi++ {
				if bi < job_sps.len {
					resolved := resolve_lane_sample_params(job_sps, bi)
					prev := batch_inps[bi]
					batch_inps[bi] = ForwardVerifyInput{
						job_id:             prev.job_id
						gdn_slot:           prev.gdn_slot
						prefix:             prev.prefix
						draft_tokens:       prev.draft_tokens
						draft_parents:      prev.draft_parents
						is_prefill:         prev.is_prefill
						prefill_len:        prev.prefill_len
						prefill_synced_len: prev.prefill_synced_len
						prefill_has_more:   prev.prefill_has_more
						loop_passes:        prev.loop_passes
						use_partial_kv:     prev.use_partial_kv
						partial_kv_ratio:   prev.partial_kv_ratio
						skip_mtp:           prev.skip_mtp
						sample_params:      resolved
					}
				}
			}
			s.last_batch_sample_params = batch_sps
			s.last_batch_hetero = is_hetero || job_hetero
			if batch_outs := batch_fn(batch_inps) {
				if batch_outs.len == elig_indices.len {
					for bi, pi in elig_indices {
						preps[pi].vout = batch_outs[bi]
						preps[pi].has_vout = true
					}
				} else {
					fault_msg := 'forward_batch_fn returned ${batch_outs.len} outputs for ${elig_indices.len} inputs'
					eprintln('[scheduler] FATAL batch mismatch: ${fault_msg}')
					for pi in elig_indices {
						preps[pi].batch_faulted = true
						preps[pi].batch_fault_msg = fault_msg
					}
				}
			} else {
				fault_msg := 'forward_batch_fn failed: ${err}'
				eprintln('[scheduler] FATAL batch error: ${fault_msg}')
				for pi in elig_indices {
					preps[pi].batch_faulted = true
					preps[pi].batch_fault_msg = fault_msg
				}
			}
		}
	}

	// Pass 2c: Per-job verify fallback (if not batched) + commit/rewind/emit
	mut prep_jids := []int{cap: preps.len}
	for p in preps {
		prep_jids << p.jid
	}
	mut total_proposed_step := 0
	mut acc_idxs := []int{}
	mut q_cal_buf := []f64{}
	for p in preps {
		mut idx := s.find_job_idx(p.jid)
		if idx < 0 {
			continue
		}
		mut j := &s.jobs[idx]
		draft_tokens := p.draft_tokens
		used_replay := p.used_replay
		draft_source := p.draft_source
		proposed := p.proposed
		total_proposed_step += proposed

		if p.batch_faulted {
			outputs << s.fault_job(idx, 'forward_batch_mismatch', p.batch_fault_msg, bucket)
			continue
		}
		mut vout := ForwardVerifyOutput{}
		if p.has_vout {
			vout = p.vout
		} else if fwd := s.forward_fn {
			vout = fwd(p.input) or {
				outputs << s.fault_job(idx, 'forward_verify', err.msg(), bucket)
				continue
			}
		} else if s.forward_batch_fn != none {
			outputs << s.fault_job(idx, 'forward_batch_missing', 'live backend configured without batch output or per-job forward_fn', bucket)
			continue
		} else {
			// Fail closed: absence of a real forward backend is a job fault, never synthetic tokens.
			outputs << s.fault_job(idx, 'forward_backend_missing', 'no live forward backend configured (set_forward_fn or set_forward_batch_fn)', bucket)
			continue
		}
		if term_out := s.handle_terminal_verify_outcome(idx, &vout, bucket) {
			outputs << term_out
			continue
		}

		mut accepted := if vout.accepted_count < 0 {
			0
		} else if vout.accepted_count > proposed {
			proposed
		} else {
			vout.accepted_count
		}
		if accepted > 0 {
			acc_idxs.clear()
			for ai in 0 .. accepted {
				acc_idxs << ai
			}
			accept_plan := alloc.plan_speculative_kv_accept(acc_idxs, j.seq_len, j.seq_len,
				0) or {
				return error('speculative kv accept plan failed job=${j.id}: ${err.msg()}')
			}
			if accept_plan.next_ctx_len != j.seq_len + accepted {
				return error('speculative kv accept plan context mismatch job=${j.id}')
			}
		}

		// Collect emitted tokens (accepted drafts + bonus next_token unless stopped earlier),
		// then cap at max_new_tokens & ctx_limit BEFORE committing/rewinding KV and GDN.
		emitted, hit_stop, accepted_kept, has_bonus, extra_start := collect_verified_emitted_tokens(vout, draft_tokens, accepted, j.stop_tokens)
		if hit_stop {
			s.stop_hits++
		}
		recall_dec := recall_gate_state.evaluate(recall_cfg, methods.ExactRecallGateInput{
			evicted_tokens:             evicted_toks
			match_len:                  p.matched
			cand_id:                    int(vout.next_token)
			cand_is_stop:               hit_stop
			suppress_verbatim_override: hit_stop
		})
		if recall_dec.allow && recall_dec.alpha > 0.0 && evicted_toks == 0 {
			return error('exact recall gate invariant violated under full-KV job=${j.id}')
		}
		recall_gate_state.on_emitted_token(recall_cfg, hit_stop)

		// Cap emitted tokens at max_new_tokens and per-request context limit
		ctx_limit := if j.max_context_tokens > 0 && j.max_context_tokens < cfg.max_seq_len {
			j.max_context_tokens
		} else {
			cfg.max_seq_len
		}
		mut remaining_budget := j.max_new_tokens - j.generated_tokens
		rem_ctx := ctx_limit - j.seq_len
		if rem_ctx < remaining_budget {
			remaining_budget = rem_ctx
		}
		if remaining_budget < 0 {
			remaining_budget = 0
		}
		if emitted.len > remaining_budget {
			emitted.trim(remaining_budget)
		}
		kept_drafts := if emitted.len < accepted_kept { emitted.len } else { accepted_kept }
		kept_bonus := has_bonus && emitted.len > kept_drafts
		kept_extra := if emitted.len > extra_start {
			emitted[extra_start..]
		} else {
			empty_u32
		}
		rewound := proposed - kept_drafts

		if rewound > 0 {
			s.pt.rewind(j.id, rewound) or {
				outputs << s.fault_job(idx, 'kv_rewind', err.msg(), bucket)
				continue
			}
			rewound_pages := s.pt.seq_pages[j.id] or {
				eprintln('[scheduler] ERROR: seq_pages missing after kv_rewind job=${j.id} rewound=${rewound}')
				outputs << s.fault_job(idx, 'kv_rewind_missing_pages', 'seq_pages missing for job ' + j.id.str() + ' after rewind', bucket)
				continue
			}
			j.page_ids.clear()
			for rp in rewound_pages {
				j.page_ids << rp
			}
			j.kv_noop_limit = j.page_ids.len * ps
			if j.gdn_state.staged_active {
				if kept_drafts > 0 {
					j.gdn_state.stage_commit(kept_drafts)
				} else {
					j.gdn_state.stage_discard()
				}
			} else {
				j.gdn_state.rewind(rewound) or {
					outputs << s.fault_job(idx, 'gdn_rewind', err.msg(), bucket)
					continue
				}
			}
			s.rewinds += u64(rewound)
		} else {
			if j.gdn_state.staged_active && j.gdn_state.stage_tok_count != kept_drafts {
				outputs << s.fault_job(idx, 'gdn_stage_mismatch', 'stage_tok_count=' + j.gdn_state.stage_tok_count.str() + ' != kept_drafts=' + kept_drafts.str(), bucket)
				continue
			}
			j.gdn_state.stage_commit(kept_drafts)
		}

		if kept_bonus {
			// Append bonus token into KV and GDN; fault cleanly on OOM instead of swallowing.
			if j.kv_noop_limit <= 0 || j.seq_len + kept_drafts + 1 > j.kv_noop_limit {
				s.ensure_free_pages_protecting(1, prep_jids)
				idx = s.find_job_idx(p.jid)
				if idx < 0 {
					continue
				}
				j = &s.jobs[idx]
			}
			j.page_ids = s.pt.append_tokens_kv(j.id, [vout.next_token]) or {
				outputs << s.fault_job(idx, 'decode_kv_bonus', err.msg(), bucket)
				continue
			}
			j.kv_noop_limit = j.page_ids.len * ps
			j.gdn_state.advance_tokens([vout.next_token])
		}
		if kept_extra.len > 0 {
			if j.kv_noop_limit <= 0 || j.seq_len + emitted.len > j.kv_noop_limit {
				need_ex := (kept_extra.len + ps - 1) / ps + 1
				s.ensure_free_pages_protecting(need_ex, prep_jids)
				idx = s.find_job_idx(p.jid)
				if idx < 0 {
					continue
				}
				j = &s.jobs[idx]
			}
			j.page_ids = s.pt.append_tokens_kv(j.id, kept_extra) or {
				outputs << s.fault_job(idx, 'decode_kv_extra', err.msg(), bucket)
				continue
			}
			j.kv_noop_limit = j.page_ids.len * ps
			j.gdn_state.advance_tokens(kept_extra)
		}

		for ti, t in emitted {
			j.tokens << t
			j.seq_len++
			j.generated_tokens++
			is_spec_draft := proposed > 0 && ti < kept_drafts
			wd := s.recovery.observe_decoded_token_for_job(j.id, t, is_spec_draft, is_spec_draft)
			if wd.triggered && wd.should_quarantine {
				eprintln('[scheduler] WARN: coherence watchdog triggered job=${j.id} reason=${wd.reason}')
			}
		}
		j.last_mtp_tokens.clear()
		for mt in vout.mtp_tokens {
			j.last_mtp_tokens << mt
		}
		j.last_mtp_parents.clear()
		for mp in vout.mtp_parents {
			j.last_mtp_parents << mp
		}
		if !(batch_suppress_spec && proposed == 0) {
			j.ingest_sam_delta(j.tokens.len)
			j.suffix_idx.update(j.tokens)
			// Greedy freeze (decode side): same rule as the prefill site — a
			// temperature==0 request must not mutate the shared n-gram store.
			if cfg.gs_mmap_enabled && !j.sample_params().is_greedy() {
				s.store.ingest_ladder(j.tokens)
			}
			if !j.sample_params().is_greedy() && emitted.len > 0 {
				if s.suffix_drafter.nodes.len >= replay.suffix_tree_max_nodes {
					s.suffix_drafter.reset()
				}
				win_len := emitted.len + replay.suffix_tree_max_depth
				win_start := if j.tokens.len > win_len { j.tokens.len - win_len } else { 0 }
				s.suffix_drafter.ingest(j.tokens[win_start..])
			}
		}
		if proposed > 0 {
			split_plan := control.plan_mtp_verify_split(j.seq_len, proposed, accepted, s.spec_ctrl.mtp_draft_cost_ms)
			if !split_plan.is_noop && split_plan.bridge_rows != 1 {
				eprintln('[scheduler] WARN: unexpected mtp split bridge_rows=${split_plan.bridge_rows} job=${j.id}')
			}
			j.accept_hist_mask = ((j.accept_hist_mask << 1) & u16(0x0fff)) | u16(if accepted > 0 {
				1
			} else {
				0
			})
			if j.accept_hist_count < 12 {
				j.accept_hist_count++
			}
			if cfg.draft_mode != 'dflash' && j.accept_hist_count >= 12 && popcount_u16(j.accept_hist_mask) <= 1 {
				j.adapt_bypass_steps = 8
			}
			if used_replay {
				if p.used_template {
					j.tpl_extrap.observe(proposed, accepted, eff_replay_max)
				} else {
					j.bandit.observe(rcfg, proposed, accepted)
					follow_adv := kept_drafts + if kept_bonus { 1 } else { 0 }
					j.sam.commit_follow(follow_adv)
					if !j.sample_params().is_greedy() {
						s.spec_ctrl.observe_suffix(p.matched, proposed, accepted)
					}
				}
			} else {
				j.bandit.reset_non_replay(cfg.hybrid_tokens)
				j.sam.commit_follow(0)
				if s.adapt_k_enabled && !should_use_fixed_greedy_spec_width(j.sample_params(), j.want_logprobs) {
					max_k := if cfg.mtp_draft_tokens > 0 {
						if cfg.mtp_draft_tokens > 8 { 8 } else { cfg.mtp_draft_tokens }
					} else {
						8
					}
					j.observe_adapt_k(proposed, accepted, max_k)
				}
			}
			if !used_replay && !should_use_fixed_greedy_spec_width(j.sample_params(), j.want_logprobs) {
				s.ev_draft.observe_accept(proposed, accepted)
			}
			tel_vetoed := used_replay && accepted == 0 && proposed > 0
			tel_hits := if draft_source == .gs_mtp_ride { u64(accepted) } else { u64(0) }
			tel_misses := if draft_source == .gs_mtp_ride && accepted == 0 {
				u64(1)
			} else {
				u64(0)
			}
			// Do not mix unmeasured constant mtp_draft_cost_ms with total wall-clock step_ms.
			control.record_draft_telemetry(mut j.bandit, mut s.ev_draft, mut s.store, tel_vetoed,
				0.0, 0.0, tel_hits, tel_misses)
			if s.gdn_mgr.staged_mode && j.gdn_slot >= 0 && j.gdn_slot < s.gdn_mgr.slots.len
				&& s.gdn_mgr.slots[j.gdn_slot].allocated && s.gdn_mgr.slots[j.gdn_slot].staged_active {
				if accepted > 0 {
					s.gdn_mgr.stage_commit(j.gdn_slot, accepted) or {
						eprintln('[scheduler] WARN: gdn stage_commit failed slot=${j.gdn_slot}: ${err}')
					}
				} else {
					s.gdn_mgr.stage_discard(j.gdn_slot) or {
						eprintln('[scheduler] WARN: gdn stage_discard failed slot=${j.gdn_slot}: ${err}')
					}
				}
			}
			if !j.sample_params().is_greedy() {
				obs_policy := if used_replay {
					control.SpecPolicy.lookup
				} else if cfg.draft_mode == 'dflash' || s.spec_ctrl.has_dflash {
					control.SpecPolicy.dflash
				} else {
					control.SpecPolicy.mtp
				}
				obs_ms := if s.last_step_ms > 0.0 { f64(s.last_step_ms) } else { 10.0 }
				s.spec_ctrl.observe_at_pos(obs_policy, proposed, accepted, obs_ms, j.seq_len)
				if p.draft_ms > 0.0 {
					s.spec_ctrl.observe_draft_cost(obs_policy, p.draft_ms, proposed)
				}
				if s.spec_ctrl.q.len > 0 && proposed > 0 {
					cal_n := if proposed < s.spec_ctrl.q.len { proposed } else { s.spec_ctrl.q.len }
					q_cal_buf.clear()
					for qi in 0 .. cal_n {
						q_cal_buf << s.spec_ctrl.q[qi]
					}
					s.spec_ctrl.update_calibration(q_cal_buf, accepted)
				}
				if accepted == 0 && proposed > 0 && j.tokens.len >= 2 {
					s.failed_pairs.record_failed_pair(j.tokens[j.tokens.len - 2], j.tokens[j.tokens.len - 1])
				}
				if j.tokens.len >= 2 && s.failed_pairs.is_failed_pair(j.tokens[j.tokens.len - 2], j.tokens[j.tokens.len - 1]) {
					// Already recorded in negative ring; skip duplicate suffix re-proposal.
				}
				if s.cohort_bandit.arms.len > 0 {
					ctx_x := [
						1.0,
						f64(dec_n) / 8.0,
						f64(j.seq_len) / 4096.0,
						f64(accepted) / f64(proposed),
					]!
					cf_n := s.cohort_bandit.observe_counterfactual_narrow_blocks(ctx_x, proposed,
						accepted, obs_ms)
					s.counterfactual_evals += u64(cf_n)
					if s.accept_drift.max_window >= 4 {
						drifted := s.accept_drift.observe(f64(accepted) / f64(proposed)) or {
							eprintln('[scheduler] WARN: accept_drift.observe failed: ${err}')
							false
						}
						if drifted {
							s.cohort_bandit.reset_all()
						}
					}
				}
			}
		} else {
			j.bandit.reset_non_replay(cfg.hybrid_tokens)
			j.sam.commit_follow(0)
			if !j.sample_params().is_greedy() && s.last_step_ms > 0.0 {
				s.spec_ctrl.observe(.plain, 0, 0, f64(s.last_step_ms))
			}
		}

		acc_counted := if hit_stop { accepted_kept } else { accepted }
		s.acc_a += u64(acc_counted)
		s.acc_w += u64(proposed)
		// I-5 rider tap (both registers, §4bis rule 2). Label = this round's merged
		// draft source (j.last_draft_source = merged.source, written once/round) —
		// winner label; losing sources' candidates price under it (gauge-text caveat).
		src_i := int(j.last_draft_source)
		if src_i >= 0 && src_i < 5 {
			s.acc_src_a[src_i] += u64(acc_counted)
			s.acc_src_w[src_i] += u64(proposed)
		}
		s.total_decode_tokens += u64(emitted.len)
		decode_toks_step += emitted.len

		mut finished := false
		mut reason := ''
		if hit_stop {
			finished = true
			reason = 'stop'
		} else if j.generated_tokens >= j.max_new_tokens || j.seq_len >= ctx_limit {
			finished = true
			reason = 'length'
		}
		if finished {
			j.finished = true
			j.finish_reason = reason
			if !j.disable_prefix_cache {
				// Pass empty page_ids: release_job_resources frees j.page_ids immediately
				// below, so post-done archival must never insert freed/unpinned pages into
				// the live radix_tree.
				s.enqueue_post_done_snapshot(j, reason, empty_int, empty_u8)
			}
			s.completed_jobs++
			s.release_job_resources(j)
		}
		outputs << StepOutput{
			job_id:          j.id
			new_tokens:      emitted
			finished:        finished
			finish_reason:   reason
			accepted_drafts: accepted
			proposed_drafts: proposed
			rewound_toks:    rewound
			draft_source:    draft_source
			graph_bucket:    bucket
		}
	}

	// Reap finished/faulted/cancelled jobs
	mut any_reap := false
	for rj in s.jobs {
		if rj.finished || rj.cancelled || rj.faulted {
			any_reap = true
			break
		}
	}
	if any_reap {
		mut active := []Job{cap: s.jobs.len}
		for rj in s.jobs {
			if !rj.finished && !rj.cancelled && !rj.faulted {
				active << rj
			}
		}
		s.jobs = active
	}
	step_now := time.sys_mono_now()
	s.finalize_step_batch_epilogue(step_t0, step_now, decode_t0, prefill_ns, prefill_toks_step,
		decode_toks_step, pre_ids.len, dec_n, bucket, total_proposed_step, ps)
	return outputs
}
