module core

import config
import contracts
import draft.control
import draft.replay
import kv.alloc
import kv.core as kv_core
import scheduler.infra
import time

// effective_prefix_wait_ms is the single source for prefix-wait semantics:
// configured 0 means "use the default 250 ms coalesce wait", never "no wait".
pub fn effective_prefix_wait_ms(configured i64) i64 {
	return if configured > 0 { configured } else { i64(250) }
}

// tokens_context_hash hashes the raw little-endian token bytes of a verified
// prefix into a stable 64-bit context identity for the DFlash prime queue.
fn tokens_context_hash(tokens []u32) u64 {
	mut bytes := []u8{cap: tokens.len * 4}
	for t in tokens {
		bytes << u8(t & 0xff)
		bytes << u8((t >> 8) & 0xff)
		bytes << u8((t >> 16) & 0xff)
		bytes << u8((t >> 24) & 0xff)
	}
	return infra.dst_fnv1a_64(bytes)
}

fn (mut s Scheduler) finish_prefill_job(mut j Job, cfg &config.RuntimeConfig, ps int, start_pos int, end_pos int, take int, aligned_toks int, bucket int) StepOutput {
	chunk_toks := unsafe { j.tokens[start_pos..end_pos] }
	// Greedy freeze: greedy requests (temp<=0 or top_k==1) must not mutate the
	// shared n-gram store, so greedy text stays independent of store history.
	is_greedy := j.sample_params().is_greedy()
	if cfg.gs_mmap_enabled && !is_greedy {
		s.store.ingest_sequence(chunk_toks)
	}
	if !is_greedy {
		if s.suffix_drafter.nodes.len >= replay.suffix_tree_max_nodes {
			s.suffix_drafter.reset()
		}
		s.suffix_drafter.ingest(chunk_toks)
	}
	prev_ingested := start_pos
	j.prefill_ingested = end_pos
	j.prompt_left -= take
	j.seq_len += take
	s.total_prefill_tokens += u64(take)
	if !j.disable_prefix_cache && cfg.uniprefill_keep_ratio >= f32(0.999) {
		if snap_fn := s.on_snapshot_milestone {
			snap_toks := j.prefill_ingested
			if snap_toks >= ps && snap_toks <= aligned_toks && (snap_toks % ps) == 0 {
				mut hit_cp := s.radix_tree.has_planned_tap_in_range(prev_ingested, snap_toks)
				for cp in j.checkpoint_positions {
					if cp <= snap_toks && cp > prev_ingested {
						hit_cp = true
						break
					}
				}
				should_snap_interval := hit_cp
					|| cfg.recurrent_checkpoint_interval_pp <= 0
					|| j.prompt_left <= cfg.chunk_size
					|| (snap_toks == aligned_toks && j.prompt_left <= 2 * cfg.chunk_size)
					|| (snap_toks % cfg.recurrent_checkpoint_interval_pp) == 0
					|| j.prompt_left == 0
				if should_snap_interval {
					aligned_pages := contracts.kv_page_index_bound(snap_toks, ps)
					if aligned_pages > 0 && aligned_pages <= j.page_ids.len {
						j_prefix_keys := if j.radix_tokens.len > 0 {
							j.radix_tokens
						} else {
							j.tokens
						}
						existing := s.radix_tree.match_prefix_full(j_prefix_keys[..snap_toks], ps)
						already_cached := existing.page_ids.len == aligned_pages
							&& existing.gdn_checkpoint_id >= 0
							&& s.gdn_milestones.contains(existing.gdn_checkpoint_id)
						if !already_cached {
							ckpt_id := s.next_ckpt_id
							s.next_ckpt_id++
							if mut slab := s.gdn_milestones.alloc_slot(ckpt_id, snap_toks,
								[]i64{}, 0) {
								s.drain_evicted_milestone_ckpts()
								if hist, plen := snap_fn(j.gdn_slot, slab.gdn_ptr, slab.ple_ptr) {
									prefix_pages := unsafe { j.page_ids[..aligned_pages] }
									mut pages_ok := true
									if cap_fn := s.on_capture_prefix_pages {
										cap_fn(j.gdn_slot, prefix_pages, ps) or {
											eprintln('[scheduler] WARN: prefix page capture failed job=${j.id} slot=${j.gdn_slot} ckpt=${ckpt_id}: ${err}')
											s.evict_gdn_milestone_and_ring(ckpt_id)
											pages_ok = false
										}
									}
									if pages_ok && s.pt.disk_tier == unsafe { nil } && s.on_export_kv_page != none && s.on_import_kv_page != none {
										// The ring is an optional multi-layer mirror; core prefix capture
										// stays authoritative when hooks/slabs are not available.
										if !s.capture_prefix_ring_record(ckpt_id, j.gdn_slot, prefix_pages,
											ps, j_prefix_keys[..snap_toks]) {
											eprintln('[scheduler] WARN: prefix ring capture skipped job=${j.id} ckpt=${ckpt_id}')
										}
									}
									if pages_ok {
										for k, pid in prefix_pages {
											off := k * ps
											mut end := off + ps
											if end > snap_toks {
												end = snap_toks
											}
											if off < end {
												s.pt.set_page_token_key(pid, j_prefix_keys[off..end]) or {
													eprintln('[scheduler] WARN: page token key store failed job=${j.id} pid=${pid}: ${err}')
												}
											}
											s.pt.index_page_retrieval_bounds(pid) or {
												eprintln('[scheduler] WARN: retrieval bounds index failed job=${j.id} pid=${pid}: ${err}')
											}
										}
										slab.slot_id_hist = hist
										slab.photon_coarse_len = plen
										ins_node, newly_inserted := s.radix_tree.insert_prefix_with_state_tracked(j_prefix_keys[..snap_toks], prefix_pages, ps, ckpt_id, plen)
										if ins_node > 0 {
											s.radix_tree.set_node_fence_epoch(ins_node, s.step_counter + 1)
										}
										if newly_inserted.len > 0 {
											s.pt.pin_pages(newly_inserted)
										}
										if ins_node < 0 {
											if s.gdn_milestones.evict_slot_if_unpinned(ckpt_id, false) {
												s.release_prefix_ring_record(ckpt_id)
											}
										} else if s.radix_tree.last_replaced_ckpt >= 0
											&& s.radix_tree.last_replaced_ckpt != ckpt_id {
											s.evict_gdn_milestone_and_ring(s.radix_tree.last_replaced_ckpt)
											s.radix_tree.last_replaced_ckpt = -1
										}
										mut need_phash := false
										for k := 0; k < prefix_pages.len; k++ {
											pid := prefix_pages[k]
											if pid >= 0 && pid < s.pt.pages.len
												&& s.pt.pages[pid].phash == 0 {
												need_phash = true
												break
											}
										}
										if need_phash {
											chashes := kv_core.compute_block_chained_hashes_salted(j_prefix_keys[..snap_toks],
												ps, s.radix_tree.salt_hash())
											for k := 0; k < prefix_pages.len
												&& k < chashes.len; k++ {
												pid := prefix_pages[k]
												if pid >= 0 && pid < s.pt.pages.len
													&& chashes[k] != 0 {
													s.pt.pages[pid].phash = chashes[k]
												}
											}
										}
									}
								} else {
									eprintln('[scheduler] WARN: milestone snapshot failed job=${j.id} slot=${j.gdn_slot} ckpt=${ckpt_id}: ${err}')
									s.evict_gdn_milestone_and_ring(ckpt_id)
								}
							} else {
								s.drain_evicted_milestone_ckpts()
							}
						}
					}
				}
			}
		}
	}
	if j.prompt_left == 0 {
		j.ingest_sam_delta(j.prefill_ingested)
		j.suffix_idx.update(j.tokens[..j.prefill_ingested])
		j.is_generating = true
		if !j.disable_prefix_cache && cfg.uniprefill_keep_ratio >= f32(0.999)
			&& s.on_snapshot_milestone == none {
			j_prefix_keys := if j.radix_tokens.len > 0 { j.radix_tokens } else { j.tokens }
			_, newly_inserted := s.radix_tree.insert_prefix_with_state_tracked(j_prefix_keys[..j.prefill_ingested], j.page_ids, ps, -1, 0)
			if newly_inserted.len > 0 {
				s.pt.pin_pages(newly_inserted)
			}
			full_pages := j.prefill_ingested / ps
			check_pages := if j.page_ids.len < full_pages {
				j.page_ids.len
			} else {
				full_pages
			}
			mut need_phash := false
			for k := 0; k < check_pages; k++ {
				pid := j.page_ids[k]
				if pid >= 0 && pid < s.pt.pages.len && s.pt.pages[pid].phash == 0 {
					need_phash = true
					break
				}
			}
			if need_phash {
				chashes := kv_core.compute_block_chained_hashes_salted(j_prefix_keys[..j.prefill_ingested],
					ps, s.radix_tree.salt_hash())
				for k := 0; k < j.page_ids.len && k < chashes.len; k++ {
					pid := j.page_ids[k]
					if pid >= 0 && pid < s.pt.pages.len && chashes[k] != 0 {
						s.pt.pages[pid].phash = chashes[k]
					}
				}
			}
		}
		final_prefix_keys := if j.radix_tokens.len > 0 { j.radix_tokens } else { j.tokens }
		for k, pid in j.page_ids {
			off := k * ps
			mut end := off + ps
			if end > j.prefill_ingested {
				end = j.prefill_ingested
			}
			if off < end && off < final_prefix_keys.len {
				key_end := if end > final_prefix_keys.len { final_prefix_keys.len } else { end }
				s.pt.set_page_token_key(pid, final_prefix_keys[off..key_end]) or {
					eprintln('[scheduler] WARN: page token key store failed job=${j.id} pid=${pid}: ${err}')
				}
			}
			s.pt.index_page_retrieval_bounds(pid) or {
				eprintln('[scheduler] WARN: retrieval bounds index failed job=${j.id} pid=${pid}: ${err}')
			}
		}
		s.complete_in_flight_prefix(j.id, true)
		if j.gdn_slot >= 0 && (cfg.draft_mode == 'dflash' || cfg.dflash_model_dir.len > 0)
			&& s.spec_ctrl.has_dflash_prime_consumer() {
			// Host stage the prefix token bytes through the scheduler scratch pool and
			// advance the DFlash prime lifecycle for this slot. The registered DFlash
			// prime consumer receives the claimed payload and primes the drafter state;
			// the lifecycle never reports success without that consumer.
			prefix_toks := unsafe { j.tokens[..j.prefill_ingested] }
			ctx_hash := tokens_context_hash(prefix_toks)
			required_u64 := u64(prefix_toks.len) * 4
			if required_u64 == 0 || required_u64 > u64(max_int) || required_u64 > u64(max_u32) {
				eprintln('[scheduler] ERROR: DFlash prime prefix staging size invalid job=${j.id} tokens=${prefix_toks.len}')
			} else {
				required_bytes := int(required_u64)
				mut scratch := s.scratch_pool.acquire(u32(required_bytes))
				if !scratch.active || scratch.data.len < required_bytes {
					eprintln('[scheduler] ERROR: DFlash prime scratch staging insufficient job=${j.id} required=${required_bytes} available=${scratch.data.len}')
					s.scratch_pool.release(mut scratch)
				} else {
					for ti in 0 .. prefix_toks.len {
						off := ti * 4
						tv := prefix_toks[ti]
						scratch.data[off] = u8(tv & 0xff)
						scratch.data[off + 1] = u8((tv >> 8) & 0xff)
						scratch.data[off + 2] = u8((tv >> 16) & 0xff)
						scratch.data[off + 3] = u8((tv >> 24) & 0xff)
					}
					tap_layers := if cfg.dflash_target_layer_offset > 0 {
						cfg.dflash_target_layer_offset
					} else {
						1
					}
					// Keep the staged buffer alive across the consumer lifecycle and
					// account the exact written byte length (not bucket capacity).
					host_bytes := required_u64
					_, dflash_status, primed := s.spec_ctrl.step_dflash_prime_lifecycle_with_data(j.gdn_slot,
						j.prefill_ingested, tap_layers, host_bytes, ctx_hash, time.now().unix_milli(),
						int(j.priority), scratch.data[..required_bytes])
					s.scratch_pool.release(mut scratch)
					if !primed || dflash_status != control.DFlashPrimeStatus.primed {
						eprintln('[scheduler] WARN: DFlash prime lifecycle did not complete job=${j.id} slot=${j.gdn_slot} primed=${primed}')
					}
				}
			}
		}
	}
	return StepOutput{
		job_id:       j.id
		prefill_toks: take
		graph_bucket: bucket
	}
}

// stage_transfer_draft_tokens stages exact proposed*4 bytes through the scratch
// pool (whose backing block is rounded up to a power-of-two capacity) and transfers
// strictly proposed*4 bytes into a fresh u32 slice so non-power-of-two lengths
// never overflow the destination buffer.
fn (mut s Scheduler) stage_transfer_draft_tokens(job_id int, draft_tokens []u32) ![]u32 {
	proposed := draft_tokens.len
	if proposed == 0 {
		return []u32{}
	}
	byte_len := proposed * 4
	mut stage := s.scratch_pool.acquire(u32(byte_len))
	if stage.data.len < byte_len {
		s.scratch_pool.release(mut stage)
		return error('draft token scratch buffer too small job=${job_id}: got=${stage.data.len} need=${byte_len}')
	}
	for ti in 0 .. proposed {
		off := ti * 4
		tv := draft_tokens[ti]
		stage.data[off] = u8(tv & 0xff)
		stage.data[off + 1] = u8((tv >> 8) & 0xff)
		stage.data[off + 2] = u8((tv >> 16) & 0xff)
		stage.data[off + 3] = u8((tv >> 24) & 0xff)
	}
	mut transferred_draft := []u32{len: proposed}
	transfer_seq, tu, tn, tb := s.transfer_ring.execute_transfer_lifecycle(.normal,
		.host_to_dev, u64(stage.data.data), u64(transferred_draft.data), u64(byte_len),
		false) or {
		s.scratch_pool.release(mut stage)
		return error('draft token transfer lifecycle failed job=${job_id}: ${err.msg()}')
	}
	s.scratch_pool.release(mut stage)
	if transfer_seq == 0 || tu != 0 || tn != 0 || tb != 0 {
		return error('draft token transfer lifecycle invariant broken job=${job_id}')
	}
	return transferred_draft
}

// tag_decode_page_fences tags every speculative decode page and faults the job
// at most once; false means the caller must skip the rest of this job iteration.
fn (mut s Scheduler) tag_decode_page_fences(job_idx int, page_ids []int, fence_epoch u64, bucket int, mut outputs []StepOutput) bool {
	for pid in page_ids {
		if !s.pt.tag_page_fence_epoch(pid, fence_epoch) {
			outputs << s.fault_job(job_idx, 'kv_fence_tag', 'failed to tag page fence epoch pid=' + pid.str(),
				bucket)
			return false
		}
	}
	return true
}

fn (mut s Scheduler) finalize_step_batch_epilogue(step_t0 i64, step_now i64, decode_t0 i64, prefill_ns i64, prefill_toks_step int, decode_toks_step int, pre_count int, dec_n int, bucket int, total_proposed_step int, ps int) {
	decode_ns := if decode_toks_step > 0 { step_now - decode_t0 } else { i64(0) }
	if decode_toks_step > 0 {
		s.counters.add_relaxed(counter_slot_decode_toks, u64(decode_toks_step))
		dec_us := f64(decode_ns) / 1000.0
		s.stage_prof.record_stage('decode_step', dec_us, decode_toks_step)
		s.kernel_cov.record_kernel_launch('decode_verify', decode_toks_step * 16, dec_us)
	}
	if bucket > 0 {
		s.kernel_cov.record_graph_hit()
	} else if s.recovery.is_eager_fallback() {
		s.kernel_cov.record_eager_fallback()
	} else if prefill_toks_step > 0 || decode_toks_step > 0 {
		s.kernel_cov.record_graph_miss()
	}
	s.time_share.record_step(prefill_ns, decode_ns)
	step_ms := f32(step_now - step_t0) / f32(1e6)
	s.last_step_ms = step_ms
	concurrent_active := pre_count + dec_n
	suffix_toks := prefill_toks_step + decode_toks_step
	if s.stage_prof.enabled && s.should_sample_telemetry(s.step_counter, 0.25) {
		s.stage_prof.record_stage('step_qmc_sample', f64(step_ms) * 1000.0, suffix_toks)
	}
	if step_ms > 0.0 && concurrent_active == 1 && suffix_toks > 0 && s.jobs.len == 1 {
		if mut bmgr := s.active_braid_mgr() {
			raw_prefix := s.jobs[0].tokens.len - suffix_toks
			prefix_toks := if raw_prefix > 0 { raw_prefix } else { 0 }
			_ = bmgr.mc.observe_compute(prefix_toks, suffix_toks, f64(step_ms) * 1000.0,
				concurrent_active)
		}
	}
	if s.cohort_fair_enabled && (prefill_toks_step > 0 || decode_toks_step > 0) {
		demand_rate := f64(pre_count + dec_n)
		cap_rate := f64(if decode_toks_step + prefill_toks_step / 64 > 0 {
			decode_toks_step + prefill_toks_step / 64
		} else {
			1
		})
		dt := if step_ms > 0.001 { f64(step_ms) * 0.001 } else { 0.01 }
		new_price := s.service_price.observe(demand_rate, cap_rate, dt) or {
			eprintln('[scheduler] WARN: service_price observe failed: ${err.msg()}')
			s.service_price.price()
		}
		if new_price < 0.0 {
			eprintln('[scheduler] WARN: negative service_price=${new_price}')
		}
	}
	if total_proposed_step < 0 {
		eprintln('[scheduler] WARN: negative total_proposed_step=${total_proposed_step}')
	}
	// Retire page/node fence epochs for the completed step and drain post-decode
	// host snapshots into the live HostChatsPool + RadixTree.
	s.pt.advance_page_fence_epoch(s.step_counter)
	s.radix_tree.advance_fence_epoch(s.step_counter)
	bytes_before := s.deferred_copies.bytes_copied
	drained := kv_core.drain_post_done_copies(mut s.deferred_copies, mut s.host_chats, mut s.radix_tree,
		ps)
	if drained > 0 && s.deferred_copies.bytes_copied > bytes_before && s.host_chats.len() == 0 {
		eprintln('[scheduler] WARN: drained ${drained} post-done copies (${s.deferred_copies.bytes_copied - bytes_before}B) but host_chats pool is empty')
	}
}

fn collect_verified_emitted_tokens(vout ForwardVerifyOutput, draft_tokens []u32, accepted int, stop_tokens []u32) ([]u32, bool, int, bool, int) {
	mut emitted := []u32{cap: accepted + 1 + vout.extra_emitted_tokens.len}
	mut hit_stop := vout.finished
	mut accepted_kept := 0
	for i := 0; i < accepted; i++ {
		t := if i < vout.accepted_tokens.len {
			vout.accepted_tokens[i]
		} else {
			draft_tokens[i]
		}
		if t in stop_tokens {
			hit_stop = true
			break
		}
		emitted << t
		accepted_kept++
	}
	mut has_bonus := false
	if !hit_stop {
		if vout.next_token in stop_tokens {
			hit_stop = true
		} else {
			emitted << vout.next_token
			has_bonus = true
		}
	}
	extra_start := emitted.len
	if !hit_stop && vout.extra_emitted_tokens.len > 0 {
		for et in vout.extra_emitted_tokens {
			if et in stop_tokens {
				hit_stop = true
				break
			}
			emitted << et
		}
	}
	return emitted, hit_stop, accepted_kept, has_bonus, extra_start
}

fn (mut s Scheduler) enqueue_post_done_snapshot(j &Job, reason string, empty_int []int, empty_u8 []u8) {
	// Skip empty snapshots: callers pass empty page_ids after freeing j.page_ids,
	// so enqueueing them wastes a token clone and triggers a false committed count.
	if empty_int.len == 0 && empty_u8.len == 0 {
		return
	}
	hygiene := alloc.DecodeHygieneInput{
		finish_reason:   reason
		decoded_tokens:  j.tokens.len
		min_keep_tokens: 1
	}
	verdict := s.deferred_copies.enqueue_post_done_copy(alloc.PostDecodeSnapshot{
		chat_id:         'job_' + j.id.str()
		full_tokens:     j.tokens.clone()
		page_ids:        empty_int
		gdn_state_bytes: empty_u8
		indexer_bytes:   empty_u8
		hygiene:         hygiene
	})
	if s.deferred_copies.last_drop_delta > 0 {
		eprintln('[scheduler] WARN: deferred post-done copy dropped ${s.deferred_copies.last_drop_delta} snapshot(s) for job_${j.id} reason=${verdict.reason} cap_evictions=${s.deferred_copies.dropped_cap_evictions} oversized=${s.deferred_copies.dropped_oversized}')
	}
}

fn replace_u32_slice(mut dst []u32, src []u32) {
	dst.clear()
	for v in src {
		dst << v
	}
}

fn fresh_u32_buf() []u32 {
	return []u32{}
}

// handle_terminal_verify_outcome applies cancellation and terminal error/fault outcomes
// returned in ForwardVerifyOutput. Invalid client candidate token IDs finish as 'error'
// without faulting the scheduler health counter.
fn (mut s Scheduler) handle_terminal_verify_outcome(idx int, vout &ForwardVerifyOutput, bucket int) ?StepOutput {
	if vout.cancelled {
		jid := s.jobs[idx].id
		if s.is_job_parked_on_prefix(jid) {
			s.prefix_coalesce_fallbacks++
		}
		flushed := s.flush_before_cancel(jid)
		if flushed > 0 {
			eprintln('[scheduler] cancel job=${jid}: flushed ${flushed} pending disk persist item(s)')
		}
		s.release_job_resources(&s.jobs[idx])
		s.jobs[idx].cancelled = true
		s.jobs[idx].finished = true
		s.jobs[idx].finish_reason = 'cancelled'
		s.cancelled_jobs++
		s.transfer_ring.advance_cancel_epoch()
		s.counters.add_relaxed(counter_slot_cancels, 1)
		return StepOutput{
			job_id:        jid
			finished:      true
			finish_reason: 'cancelled'
			graph_bucket:  bucket
		}
	}
	mut j := &s.jobs[idx]
	if vout.fault_stage == 'invalid_candidate_token_ids' {
		j.finished = true
		j.finish_reason = 'error'
		s.release_job_resources(j)
		return StepOutput{
			job_id:        j.id
			finished:      true
			finish_reason: 'error'
			error_msg:     vout.error_msg
			graph_bucket:  bucket
		}
	}
	if vout.fault_stage.len > 0 || vout.error_msg.len > 0 {
		stage := if vout.fault_stage.len > 0 {
			vout.fault_stage
		} else {
			'forward_verify'
		}
		msg := if vout.error_msg.len > 0 {
			vout.error_msg
		} else {
			stage
		}
		return s.fault_job(idx, stage, msg, bucket)
	}
	return none
}

// should_use_fixed_greedy_spec_width keeps greedy+logprobs proposals independent of mutable
// global spec_ctrl, ev_draft, session_patterns, mmap n-gram, suffix_drafter, and sibling
// replay/bandit state so solo and concurrent greedy+logprobs runs produce repeatable widths.
fn should_use_fixed_greedy_spec_width(sp SampleParams, want_logprobs bool) bool {
	return sp.is_greedy() && want_logprobs
}

// fixed_greedy_spec_width computes a request-local, config-derived speculative draft width
// without folding in sibling jobs' bandit.cap values or mutable controller state.
fn fixed_greedy_spec_width(cfg &config.RuntimeConfig, draft_enabled bool, skip_mtp bool, dflash_active bool, ctrl_spec_off bool, ctrl_max_draft_width int, has_ctrl bool) int {
	if !draft_enabled || ctrl_spec_off {
		return 0
	}
	mut w := if skip_mtp {
		cfg.hybrid_tokens
	} else if dflash_active && cfg.draft_tokens > cfg.mtp_draft_tokens {
		cfg.draft_tokens
	} else {
		cfg.mtp_draft_tokens
	}
	if has_ctrl && ctrl_max_draft_width > 0 && w > ctrl_max_draft_width {
		w = ctrl_max_draft_width
	}
	return w
}

fn (mut j Job) cached_or_recommend_adapt_k(max_k int) int {
	if j.adapt_k_target > 0 && j.adapt_k_target <= max_k {
		return j.adapt_k_target
	}
	return j.recommend_adapt_k(max_k)
}
