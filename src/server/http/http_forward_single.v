module http
import contracts

import config
import math
import scheduler
import server.admin
import server.infra
import server.web_tools
import sys.telemetry
import time
import tokenizer

pub fn prefill_chunk_forward_len(unsynced_len int, has_more bool) int {
	if unsynced_len <= 0 {
		return 0
	}
	if has_more {
		return unsynced_len
	}
	return unsynced_len - 1
}

// record_forward_hidden_taps records one hidden-row tap per processed token row so the
// draft-window ring carries exact logical-position stamps for every prompt/interior/draft
// verify row, not only the batch's last row. Rows are indexed 0..row_count-1 in the
// forward batch's hidden buffer and mapped to contiguous logical positions start_pos+k.
pub fn record_forward_hidden_taps(mut dw &scheduler.DraftWindowRuntime, mdl &scheduler.Qwen4ExpModel, slot int, start_pos i64, row_count int) {
	if dw == unsafe { nil } || slot < 0 || row_count <= 0 || start_pos < 0 {
		return
	}
	for row_idx in 0 .. row_count {
		dw.record_hidden_tap(mdl, slot, start_pos + i64(row_idx), row_idx)
	}
}

fn build_single_forward_fn(mdl_in &scheduler.Qwen4ExpModel, mut pt_ref scheduler.PageTable, sched_in &scheduler.Scheduler, fwd_state_in &LiveForwardState, metrics_in &infra.ServerMetrics, watchdog_in &telemetry.KernelCoverageWatchdog, heat_in &telemetry.ExpertHeatTracker, heatmap_in &telemetry.ExpertHeatmap, admin_in &admin.AdminHandler, cancel_in &infra.CancelPipe, cs_ref &config.ConfigStore, is_dry bool, stop_ids []u32, tok_opt ?&tokenizer.BpeTokenizer, vocab_strs []string, vocab_sig u64, vocab_trie scheduler.TokenizerPrefixTree) scheduler.ForwardFn {
	// Capture raw single pointers (T*) by value in the closure context instead of
	// `mut &T` (which V lowers to T** pointing at the caller's stack frame, causing
	// use-after-free once new_handler() returns and the owner loop thread runs).
	tok_val := if tk := tok_opt {
		?tokenizer.BpeTokenizer(*tk)
	} else {
		?tokenizer.BpeTokenizer(none)
	}
	tok_ptr := if tk := tok_opt { tk } else { unsafe { &tokenizer.BpeTokenizer(nil) } }
	return fn [mdl_in, mut pt_ref, sched_in, fwd_state_in, metrics_in, watchdog_in, heat_in, heatmap_in, admin_in, cancel_in, cs_ref, is_dry, stop_ids, tok_opt, tok_val, tok_ptr, vocab_strs, vocab_sig, vocab_trie] (inp scheduler.ForwardVerifyInput) !scheduler.ForwardVerifyOutput {
		mut mdl := unsafe { mdl_in }
		mut sched_ref_fwd := unsafe { sched_in }
		mut fwd_state := unsafe { fwd_state_in }
		mut metrics_ptr := unsafe { metrics_in }
		mut kernel_watchdog := unsafe { watchdog_in }
		mut expert_heat := unsafe { heat_in }
		mut expert_heat_map := unsafe { heatmap_in }
		mut admin_ref := unsafe { admin_in }
		mut cancel_pipe := unsafe { cancel_in }
		// Seeded state is registered by the submitting handler thread;
		// under the armed owner loop this read runs on the owner thread,
		// so the map access is its own critical section (not h.mu).
		fwd_state.mu.@lock()
		mut st := fwd_state.jobs[inp.job_id] or { JobForwardState{} }
		fwd_state.mu.unlock()
		if st.cancel_epoch > 0 && cancel_pipe.is_cancelled(inp.job_id, st.cancel_epoch) {
			return scheduler.ForwardVerifyOutput{
				finished:  true
				cancelled: true
			}
		}
		// Per-boundary knob snapshot: gdn_staged / graph_buckets /
		// mtp_draft_tokens below all reflect the config as of THIS forward pass.
		cfg := cs_ref.snapshot()
		prev_draft_mode := mdl.cfg.draft_mode
		mdl.cfg.draft_mode = cfg.draft_mode
		defer {
			mdl.cfg.draft_mode = prev_draft_mode
		}
		mut seeded_prefix := false
		if st.kv_synced_len == 0 && inp.prefill_synced_len > 0 {
			check_nemochonk_prefill_sync(mdl, &inp)!
			st.kv_synced_len = inp.prefill_synced_len
			seeded_prefix = true
			if !is_dry {
				if mdl.active_arch.family != .nemochonk {
					mdl.reset_mtp_kv(inp.gdn_slot)
				}
				mdl.reset_dflash2_kv(inp.gdn_slot)
				if fwd_state_in.draft_windows != unsafe { nil } {
					_ = fwd_state_in.draft_windows.restore_for_prefix(inp.gdn_slot, inp.prefill_synced_len,
						inp.prefix, cfg.page_size)
				}
			}
		}
		if st.kv_synced_len > inp.prefix.len {
			st.kv_synced_len = 0
		}
		is_first_prefill := st.kv_synced_len == 0 && inp.prefix.len > 1
		if !st.mrope_delta_ready && st.image_spans.len > 0 {
			st.mrope_pos_delta = compute_mrope_pos_delta_for_model(st.image_spans, mdl)
			st.mrope_delta_ready = true
		}
		unsynced := if st.kv_synced_len < inp.prefix.len {
			inp.prefix[st.kv_synced_len..]
		} else {
			[]u32{}
		}
		if st.gbnf_completed {
			return scheduler.ForwardVerifyOutput{
				finished: true
			}
		}
		if st.has_gbnf && st.gbnf_grammar_sig == 0 {
			st.gbnf_grammar_sig = scheduler.gbnf_grammar_signature(&st.gbnf_grammar)
		}
		if st.has_gbnf && !st.trigger_init_done {
			st.trigger_init_done = true
			if (st.has_think_ctrl && st.think_ctrl.in_thinking) || st.in_think {
				mut trig_seq := []int{}
				if tk := tok_opt {
					xml_close := tk.encode_readonly('</think>')
					br_close := tk.encode_readonly('[/THINK]')
					chosen := if st.has_tok_close_think {
						[st.tok_close_think]
					} else if br_close.len == 1 && xml_close.len != 1 {
						br_close
					} else {
						xml_close
					}
					for tid in chosen { trig_seq << int(tid) }
				}
				if trig_seq.len > 0 {
					if tfsm := scheduler.new_trigger_grammar_fsm(trig_seq) {
						st.trigger_fsm, st.has_trigger_fsm = tfsm, true
					}
				}
			}
			if !st.has_trigger_fsm {
				st.trigger_fsm, st.has_trigger_fsm = scheduler.new_trigger_grammar_always(), true
			}
		}
		if cfg.xgrammar_cache_enabled && !st.tag_dispatch_init_done
			&& (st.has_gbnf || st.tag_gbnf_grammars.len > 0 || (st.has_tpl && st.tpl_ctrl.templates.len > 0)) {
			st.tag_dispatch_init_done = true
			if st.tag_dispatcher.rules.len == 0 {
				st.tag_dispatcher = scheduler.new_default_tag_dispatcher()
			}
			if (st.has_think_ctrl && st.think_ctrl.in_thinking) || st.in_think {
				mut close_think_tag := '</think>'
				if tk := tok_opt {
					if st.has_tok_close_think {
						dec := tk.decode([st.tok_close_think])
						if dec == '[/THINK]' || dec == '</think>' {
							close_think_tag = dec
						}
					} else if (st.has_tok_open_think && tk.decode([st.tok_open_think]) == '[THINK]')
						|| (tk.encode_readonly('[THINK]').len == 1 && tk.encode_readonly('[/THINK]').len == 1
							&& tk.encode_readonly('</think>').len != 1) {
						close_think_tag = '[/THINK]'
					}
				}
				st.tag_dispatcher.set_suppressed(true, close_think_tag)
			}
			if st.tag_close_tag.len > 0 || '' in st.tag_gbnf_grammars {
				close_t := if st.tag_close_tag.len > 0 { st.tag_close_tag } else { '</tool_call>' }
				st.tag_dispatcher.add_rule(contracts.TagDispatchRule{
					open_tag:  '<tool_call>'
					close_tag: close_t
					action:    .activate_gbnf
				})
			}
			st.has_tag_dispatcher = true
		}
		gbnf_engaged := is_gbnf_engaged(&st, cfg.xgrammar_cache_enabled)
		gbnf_forced := if !inp.is_prefill && gbnf_engaged && vocab_trie.nodes.len > 0 {
			vocab_trie.forced_tokens_gbnf(&st.gbnf_grammar, st.gbnf_state, 32)
		} else {
			[]int{}
		}
		mut active_mask := if !inp.is_prefill && gbnf_engaged && vocab_strs.len > 0 {
			raw_mask := if gbnf_forced.len >= 1 && gbnf_forced[0] >= 0 && gbnf_forced[0] < vocab_strs.len {
				scheduler.single_token_bitmask_words(vocab_strs.len, gbnf_forced[0])
			} else if cfg.xgrammar_cache_enabled {
				scheduler.compile_gbnf_mask_words_cached(&st.gbnf_grammar, st.gbnf_state,
					&vocab_trie, vocab_strs, st.gbnf_grammar_sig, vocab_sig)
			} else if vocab_trie.nodes.len > 0 {
				m, _ := vocab_trie.compile_gbnf_mask_trie(&st.gbnf_grammar, st.gbnf_state)
				if m.allowed_count() == 0 {
					eprintln('[engine-synthesis] warn=gbnf_empty_mask job_id=${inp.job_id}')
				}
				m.as_u32_words()
			} else {
				st.gbnf_grammar.build_allowed_bitmask(st.gbnf_state, vocab_strs)
			}
			if gbnf_should_allow_stop_on_complete(&st) {
				allow_stop_tokens_if_gbnf_complete(raw_mask, &st.gbnf_grammar, st.gbnf_state,
					stop_ids, vocab_strs.len)
			} else {
				raw_mask.clone()
			}
		} else if !inp.is_prefill && st.has_tpl && vocab_strs.len > 0 {
			if cfg.xgrammar_cache_enabled {
				scheduler.compile_active_mask_words_cached_sig(&st.tpl_ctrl, vocab_strs, vocab_sig)
			} else if !st.tpl_ctrl.active && st.tpl_ctrl.auto_activate_name.len > 0
				&& !st.tpl_ctrl.in_think && vocab_trie.nodes.len > 0 {
				m_json, _ := vocab_trie.compile_json_mask_trie(scheduler.new_json_grammar_fsm())
				m_json.as_u32_words()
			} else {
				scheduler.compile_active_mask_words(&st.tpl_ctrl, vocab_strs)
			}
		} else {
			[]u32{}
		}
		active_mask_row_words := active_mask.len
		is_decision := st.is_decision_only || st.candidate_token_ids.len > 0
		mut eff_draft_tokens := if is_decision {
			[]u32{}
		} else if gbnf_engaged && inp.draft_tokens.len > 0 {
			if inp.draft_parents.len > 0 {
				mut branches := [][]int{cap: 2}
				mut linear_br := []int{cap: inp.draft_tokens.len}
				for dt in inp.draft_tokens {
					linear_br << int(dt)
				}
				branches << linear_br
				if inp.draft_tokens.len > 1 {
					branches << [int(inp.draft_tokens[0])]
				}
				branch_lens := st.gbnf_grammar.preview_draft_branches(st.gbnf_state, branches,
					vocab_strs)
				mut best_len := 0
				for bl in branch_lens {
					if bl > best_len {
						best_len = bl
					}
				}
				if best_len < inp.draft_tokens.len {
					inp.draft_tokens[..best_len].clone()
				} else {
					inp.draft_tokens
				}
			} else {
				filter_draft_tokens_by_grammar(&st.gbnf_grammar, st.gbnf_state, inp.draft_tokens,
					vocab_strs)
			}
		} else if active_mask.len > 0 && inp.draft_tokens.len > 0 {
			// Template masks are 1-row only; disable speculative draft rows so bonus row is never unmasked.
			dropped_drafts := inp.draft_tokens.len - filter_draft_tokens_by_mask(inp.draft_tokens, active_mask).len
			if dropped_drafts > 0 {
				eprintln('[engine-synthesis] template_mask_disabled_drafts job_id=${inp.job_id} dropped=${dropped_drafts} total=${inp.draft_tokens.len}')
			}
			[]u32{}
		} else {
			inp.draft_tokens
		}
		if gbnf_engaged && eff_draft_tokens.len > 0 && active_mask.len > 0 {
			// Compile per-row grammar bitmasks for rows 1..eff_draft_tokens.len so every
			// speculative verify row (including the bonus token row) is strictly masked.
			row_words := active_mask.len
			mut row_masks := []u32{cap: row_words * (1 + eff_draft_tokens.len)}
			row_masks << active_mask
			mut tmp_gbnf_st := st.gbnf_state
			mut tmp_gbnf_utf8 := st.gbnf_utf8_buf.clone()
			mut masked_drafts := []u32{cap: eff_draft_tokens.len}
			mut arena := scheduler.new_prefix_parser_arena(st.gbnf_grammar_sig, [4]u64{},
				'${st.gbnf_grammar_sig:016x}')
			mut arena_node_id := 0
			for dt in eff_draft_tokens {
				if int(dt) < 0 || int(dt) >= vocab_strs.len {
					break
				}
				if !advance_gbnf_utf8_buffered(&st.gbnf_grammar, mut tmp_gbnf_st, mut tmp_gbnf_utf8,
					vocab_strs[int(dt)].bytes()) {
					break
				}
				next_sig := scheduler.gbnf_grammar_signature(&st.gbnf_grammar)
				next_key := scheduler.gbnf_state_cache_key(tmp_gbnf_st, next_sig, vocab_sig)
				if cid := arena.step(arena_node_id, int(dt), fn [next_sig, next_key] (_ u64, _ int) (u64, [4]u64, string) {
					return next_sig, [4]u64{}, next_key
				}) {
					arena_node_id = cid
					if st_node := arena.state_at(arena_node_id) {
						if st_node.cache_key.len == 0 {
							break
						}
					}
				}
				next_mask_raw := if cfg.xgrammar_cache_enabled {
					scheduler.compile_gbnf_mask_words_cached(&st.gbnf_grammar, tmp_gbnf_st,
						&vocab_trie, vocab_strs, st.gbnf_grammar_sig, vocab_sig)
				} else if vocab_trie.nodes.len > 0 {
					m_next, _ := vocab_trie.compile_gbnf_mask_trie(&st.gbnf_grammar, tmp_gbnf_st)
					m_next.as_u32_words()
				} else {
					st.gbnf_grammar.build_allowed_bitmask(tmp_gbnf_st, vocab_strs)
				}
				next_mask := if gbnf_should_allow_stop_on_complete(&st) {
					allow_stop_tokens_if_gbnf_complete(next_mask_raw, &st.gbnf_grammar,
						tmp_gbnf_st, stop_ids, vocab_strs.len)
				} else {
					next_mask_raw
				}
				if next_mask.len != row_words {
					break
				}
				row_masks << next_mask
				masked_drafts << dt
			}
			if arena_node_id > 0 {
				rb_id := arena.rollback_to_depth(arena_node_id, masked_drafts.len) or { -1 }
				if rb_id < 0 {
					eprintln('[engine-synthesis] warn=prefix_arena_rollback_failed job_id=${inp.job_id} depth=${masked_drafts.len}')
				}
			}
			active_mask = row_masks.clone()
			eff_draft_tokens = masked_drafts.clone()
		}
		mut batch_toks := []u32{cap: unsynced.len + eff_draft_tokens.len}
		batch_toks << unsynced
		batch_toks << eff_draft_tokens
		mut start_pos := st.kv_synced_len
		if inp.is_prefill {
			// Intermediate prefill chunks (prefill_has_more) forward all unsynced tokens
			// so milestone snapshots land on exact page boundaries. The final prefill chunk
			// leaves the last prompt token unsynced for the first decode step.
			if inp.prefill_has_more {
				if unsynced.len == 0 {
					if seeded_prefix {
						fwd_state.mu.@lock()
						fwd_state.jobs[inp.job_id] = st
						fwd_state.mu.unlock()
					}
					return scheduler.ForwardVerifyOutput{}
				}
			} else if unsynced.len <= 1 {
				if seeded_prefix {
					fwd_state.mu.@lock()
					fwd_state.jobs[inp.job_id] = st
					fwd_state.mu.unlock()
				}
				return scheduler.ForwardVerifyOutput{}
			}
			pre_len := prefill_chunk_forward_len(unsynced.len, inp.prefill_has_more)
			pre_toks := unsynced[..pre_len]
			mut pre_positions := []i32{cap: pre_toks.len}
			for k := 0; k < pre_toks.len; k++ {
				pre_positions << i32(start_pos + k)
			}
			page_ids := pt_ref.seq_pages[inp.job_id] or { []int{} }
			mut block_table := []i32{cap: page_ids.len}
			for pid in page_ids {
				block_table << i32(pid)
			}
			step_seed := compute_step_rng_seed(st.params.temperature, st.params.seed, inp.job_id,
				st.rng_step)
			st.rng_step++
			prev_lcd_omega := mdl.cfg.loopcd_omega
			prev_lcd_ref := mdl.cfg.loopcd_ref
			if st.has_loopcd_omega {
				mdl.cfg.loopcd_omega = st.loopcd_omega
			}
			if st.has_loopcd_ref {
				mdl.cfg.loopcd_ref = st.loopcd_ref
			}
			mdl.ephemeral_patch.set_edits_for_job(u64(inp.job_id), st.weight_edits)
			if st.prompt_logprobs_n > 0 && pre_toks.len > 0 {
				// Prefill full pre_toks in a single transformer pass; forward_step chunks
				// only the LM head + sampling pass internally when sample_last_n > chunk_cap.
				mut unique_next_toks := []u32{}
				mut next_tok_seen := map[u32]bool{}
				for k := 0; k < pre_toks.len; k++ {
					t_pos := start_pos + k + 1
					if t_pos < inp.prefix.len {
						tt := inp.prefix[t_pos]
						if tt !in next_tok_seen {
							next_tok_seen[tt] = true
							unique_next_toks << tt
						}
					}
				}
				// Prefill prompt-logprob path stays eager: graph replay is decode-only by model contract.
				sub_res := mdl.forward_step(&contracts.ForwardBatch{
					token_ids:           pre_toks
					positions:           pre_positions
					seq_lens:            [i32(start_pos)]
					block_table:         block_table
					slot_ids:            [i32(inp.gdn_slot)]
					extra_tokens:        pre_toks.len
					sample_last_n:       pre_toks.len
					is_prefill:          true
					staged_gdn:          cfg.gdn_staged
					loop_passes:         inp.loop_passes
					temperature:         f32(0.0)
					top_k:               0
					top_p:               f32(1.0)
					rep_penalty:         f32(1.0)
					freq_penalty:        f32(0.0)
					pres_penalty:        f32(0.0)
					want_logprobs:       true
					top_logprobs:        st.prompt_logprobs_n
					candidate_token_ids: unique_next_toks
					rng_seed:            u64(0)
					dry_run:             is_dry
					use_cuda_graph:      false
					dflash_active:       cfg.draft_mode == 'dflash'
					image_spans:         st.image_spans
				}) or {
					mdl.cfg.loopcd_omega = prev_lcd_omega
					mdl.cfg.loopcd_ref = prev_lcd_ref
					return err
				}
				if start_pos == 0 && st.prompt_logprobs.len == 0 && inp.prefix.len > 0 {
					st.prompt_logprobs << infra.TokenLogprob{
						token_id: inp.prefix[0]
						logprob:  f32(0.0)
						rank:     1
					}
				}
				mut cand_pos_map := map[u32]int{}
				for ci, cid in unique_next_toks {
					cand_pos_map[cid] = ci
				}
				vocab_size_lp := mdl.manifest.cfg.vocab_size
				logits_chunk_cap := lm_head_logits_chunk_cap(mdl, vocab_size_lp)
				for k := 0; k < pre_toks.len; k++ {
					t_pos := start_pos + k + 1
					if t_pos >= inp.prefix.len {
						break
					}
					target_tok := inp.prefix[t_pos]
					top1_tok := if k < sub_res.next_tokens.len && sub_res.next_tokens[k] >= 0 {
						u32(sub_res.next_tokens[k])
					} else {
						target_tok
					}
					top1_lp := if k < sub_res.logprobs.len {
						infra.sanitize_f32(sub_res.logprobs[k])
					} else {
						f32(0.0)
					}
					mut actual_lp := top1_lp
					mut actual_rank := 1
					mut tops := []infra.TopLogprobEntry{}
					mut used_full_row := false
					if can_read_full_prompt_logits_row(is_dry, scheduler.gpu_is_cuda_enabled(), mdl.act.logits,
						mdl.streams.compute, vocab_size_lp, pre_toks.len, logits_chunk_cap, start_pos,
						k) {
						mut dense_row := []f32{len: vocab_size_lp}
						src_row := voidptr(u64(mdl.act.logits) + u64(k) * u64(vocab_size_lp) * 4)
						rc_lp := scheduler.gpu_memcpy_async(dense_row.data, src_row, u64(vocab_size_lp) * 4,
							scheduler.gpu_cuda_memcpy_device_to_host, mdl.streams.compute)
						if rc_lp == 0 && scheduler.gpu_stream_synchronize(mdl.streams.compute) == 0 {
							gathered := gather_prompt_logprobs_from_logits(inp.prefix, start_pos + k,
								[dense_row], st.prompt_logprobs_n)
							want_idx := if start_pos + k == 0 { 1 } else { 0 }
							if gathered.len > want_idx {
								st.prompt_logprobs << gathered[want_idx]
								used_full_row = true
							}
						}
					}
					if used_full_row {
						continue
					}
					if k < sub_res.batch_candidate_logits.len
						&& sub_res.batch_candidate_logits[k].len == unique_next_toks.len {
						row_c := sub_res.batch_candidate_logits[k]
						if ci := cand_pos_map[target_tok] {
							mut mx := row_c[0]
							for v in row_c {
								if v > mx {
									mx = v
								}
							}
							mut se := f64(0.0)
							for v in row_c {
								se += math.exp(f64(v - mx))
							}
							lse := f64(mx) + math.log(if se > 0.0 { se } else { 1.0 })
							actual_lp = f32(f64(row_c[ci]) - lse)
							mut r_cnt := 1
							for v in row_c {
								if v > row_c[ci] {
									r_cnt++
								}
							}
							actual_rank = r_cnt
						}
					} else if top1_tok != target_tok {
						// Model's argmax differs from the actual next prompt token; bound
						// target logprob strictly below top-1 using remaining probability mass.
						p1 := math.exp(f64(if top1_lp > f32(0.0) { f32(0.0) } else { top1_lp }))
						rem := if 1.0 - p1 > 1e-7 { 1.0 - p1 } else { 1e-7 }
						rem_lp := f32(math.log(rem))
						actual_lp = if rem_lp < top1_lp { rem_lp } else { top1_lp - f32(1e-3) }
						actual_rank = 2
					}
					if st.prompt_logprobs_n > 0 {
						tops << infra.TopLogprobEntry{
							token_id: top1_tok
							logprob:  top1_lp
						}
						if top1_tok != target_tok && st.prompt_logprobs_n > 1 {
							tops << infra.TopLogprobEntry{
								token_id: target_tok
								logprob:  actual_lp
							}
						}
					}
					st.prompt_logprobs << infra.TokenLogprob{
						token_id:   target_tok
						logprob:    actual_lp
						rank:       actual_rank
						top_tokens: tops
					}
				}
				if st.capture != unsafe { nil } {
					fwd_state.mu.@lock()
					st.capture.prompt_logprobs = st.prompt_logprobs.clone()
					fwd_state.mu.unlock()
				}
			} else {
				pre_res := mdl.forward_step(&contracts.ForwardBatch{
					token_ids:      pre_toks
					positions:      pre_positions
					seq_lens:       [i32(start_pos)]
					block_table:    block_table
					slot_ids:       [i32(inp.gdn_slot)]
					extra_tokens:   pre_toks.len
					sample_last_n:  1
					is_prefill:     true
					staged_gdn:     cfg.gdn_staged
					loop_passes:    inp.loop_passes
					temperature:    st.params.temperature
					top_k:          st.params.top_k
					top_p:          st.params.top_p
					rep_penalty:    st.params.repetition_penalty
					freq_penalty:   st.params.frequency_penalty
					pres_penalty:   st.params.presence_penalty
					rng_seed:       step_seed
					dry_run:        is_dry
					// Prefill is never CUDA-graph eligible: can_use_cuda_graph_for_rows requires !is_prefill.
					use_cuda_graph: false
					dflash_active:  cfg.draft_mode == 'dflash'
					image_spans:    st.image_spans
				}) or {
					mdl.cfg.loopcd_omega = prev_lcd_omega
					mdl.cfg.loopcd_ref = prev_lcd_ref
					return err
				}
				if pre_toks.len > 0 && pre_res.next_tokens.len == 0 && !is_dry {
					eprintln('[engine-synthesis] warn=prefill_empty_next_tokens job_id=${inp.job_id} pre_len=${pre_toks.len}')
				}
			}
			mdl.cfg.loopcd_omega = prev_lcd_omega
			mdl.cfg.loopcd_ref = prev_lcd_ref
			if !is_dry && fwd_state_in.draft_windows != unsafe { nil } && inp.gdn_slot >= 0 {
				mut dw_ptr := fwd_state_in.draft_windows
				record_forward_hidden_taps(mut dw_ptr, mdl, inp.gdn_slot, i64(start_pos), pre_toks.len)
			}
			if mdl.active_arch.family != .nemochonk && cfg.mtp_draft_tokens > 0 && !is_dry {
				mdl.prefill_mtp_kv(inp.gdn_slot, pre_toks, pre_positions, block_table, start_pos,
					is_dry)!
			}
			if !is_dry && metrics_ptr.gpu_health != unsafe { nil } {
				mut gh := metrics_ptr.gpu_health
				gh.record_activity()
			}
			st.kv_synced_len = start_pos + pre_toks.len
			fwd_state.mu.@lock()
			fwd_state.jobs[inp.job_id] = st
			fwd_state.mu.unlock()
			return scheduler.ForwardVerifyOutput{}
		}
		if batch_toks.len == 0 {
			if inp.prefix.len > 0 {
				batch_toks << inp.prefix[inp.prefix.len - 1]
				if start_pos >= inp.prefix.len {
					start_pos = inp.prefix.len - 1
				}
			} else {
				batch_toks << u32(0)
			}
		}
		mut positions := []i32{cap: batch_toks.len}
		for k := 0; k < batch_toks.len; k++ {
			positions << i32(start_pos + k)
		}
		mut rope_positions := []i32{}
		if !(is_first_prefill || inp.is_prefill) && st.mrope_pos_delta != 0 {
			rope_positions = []i32{cap: batch_toks.len}
			for k := 0; k < batch_toks.len; k++ {
				p_adj := start_pos + k + st.mrope_pos_delta
				rope_positions << i32(if p_adj >= 0 { p_adj } else { 0 })
			}
		}
		page_ids := pt_ref.seq_pages[inp.job_id] or { []int{} }
		mut block_table := []i32{cap: page_ids.len}
		for pid in page_ids {
			block_table << i32(pid)
		}
		sample_n := 1 + eff_draft_tokens.len
		step_seed := compute_step_rng_seed(st.params.temperature, st.params.seed, inp.job_id,
			st.rng_step)
		st.rng_step++
		eff_logit_bias := effective_logit_bias_with_min_tokens(st.logit_bias, st.min_tokens,
			st.decoded_tokens, stop_ids)
		if st.prompt_len == 0 && inp.prefix.len > 0 {
			st.prompt_len = inp.prefix.len
		}
		hist_toks := web_tools.penalty_history_slice(inp.prefix, st.prompt_len, st.params.repetition_penalty)
		gen_hist_toks := web_tools.penalty_gen_history_slice(inp.prefix, st.prompt_len, st.params.repetition_penalty, st.params.frequency_penalty, st.params.presence_penalty)
		eff_temp := if st.has_think_ctrl {
			st.think_ctrl.effective_temperature(st.params.temperature)
		} else {
			st.params.temperature
		}
		if !is_decision && scheduler.should_dispatch_dflash_tree_verify(cfg.spec_tree_enabled, cfg.kv_codec, is_dry,
			is_first_prefill || inp.is_prefill, eff_draft_tokens.len, inp.draft_parents.len, inp.loop_passes,
			st.want_logprobs, eff_logit_bias.len, gbnf_engaged, st.params.temperature, eff_temp,
			st.params.repetition_penalty, st.params.presence_penalty, st.params.frequency_penalty,
			st.has_think_ctrl, st.think_ctrl.in_thinking, st.think_ctrl.budget_tokens, st.think_ctrl.think_tokens, batch_toks.len) {
			raw_acc, raw_bonus, _ := mdl.verify_dflash_tree_step(inp.gdn_slot, batch_toks[0], eff_draft_tokens, inp.draft_parents, start_pos, block_table, is_dry)!
			acc_tree, bonus_tree, mut stop_tree := scheduler.truncate_tree_accepted_on_stop(raw_acc, raw_bonus, stop_ids)
			st.kv_synced_len = inp.prefix.len + acc_tree.len
			mut extra_tree := []u32{}
			if !stop_tree && observe_step_guards(mut st, acc_tree, acc_tree.len, bonus_tree, f32(0.0), false, tok_ptr, mut extra_tree) {
				stop_tree = true
			}
			if stop_tree { flush_step_guards(mut st, tok_ptr) }
			if st.has_gbnf && !stop_tree && st.has_trigger_fsm {
				if !advance_trigger_grammar_with_spec(mut st.trigger_fsm, &st.gbnf_grammar, mut st.gbnf_state, mut st.gbnf_state_history, mut st.gbnf_pending_toks, mut st.gbnf_utf8_buf, acc_tree, acc_tree.len, bonus_tree, tok_val) {
					stop_tree = true
				}
				if !stop_tree && gbnf_should_allow_stop_on_complete(&st)
					&& st.trigger_fsm.is_engaged() && st.gbnf_grammar.is_complete(st.gbnf_state) {
					stop_tree = true
				}
			}
			st.decoded_tokens += acc_tree.len + 1
			if mdl.dflash_ready() {
				for tok in acc_tree {
					mdl.dflash.note_mid_vocab(inp.gdn_slot, tok)
				}
				mdl.dflash.note_mid_vocab(inp.gdn_slot, bonus_tree)
			}
			mut tree_mtp_toks, mut tree_mtp_parents := []u32{}, []i32{}
			gbnf_engaged_tree := is_gbnf_engaged(&st, cfg.xgrammar_cache_enabled)
			if !stop_tree && !gbnf_engaged_tree && extra_tree.len == 0 && !inp.skip_mtp && cfg.draft_mode == 'dflash' && mdl.dflash_ready() {
				if tr := mdl.propose_dflash2_tree(i32(bonus_tree), i32(inp.gdn_slot), i32(st.kv_synced_len), i32(st.kv_synced_len), 15, 4) {
					if tr.tokens.len > 1 {
						tree_mtp_toks, tree_mtp_parents = tr.tokens[1..].clone(), tr.parents[1..].clone()
					}
				}
				metrics_ptr.sync_dflash_metrics(mdl.dflash.metrics_snapshot())
			}
			if !is_dry && metrics_ptr.gpu_health != unsafe { nil } {
				mut gh := metrics_ptr.gpu_health
				gh.record_activity()
			}
			fwd_state.mu.@lock()
			fwd_state.jobs[inp.job_id] = st
			fwd_state.mu.unlock()
			return scheduler.ForwardVerifyOutput{ accepted_count: acc_tree.len, accepted_tokens: acc_tree, next_token: bonus_tree, extra_emitted_tokens: extra_tree, mtp_tokens: tree_mtp_toks, mtp_parents: tree_mtp_parents, finished: stop_tree }
		}
		if st.candidate_token_ids.len > 0 {
			validate_candidate_token_ids(st.candidate_token_ids, mdl.manifest.cfg.vocab_size) or {
				return scheduler.ForwardVerifyOutput{
					finished:    true
					fault_stage: 'invalid_candidate_token_ids'
					error_msg:   err.msg()
				}
			}
		}
		is_spec_verify := !is_dry && batch_toks.len > 1 && !(is_first_prefill || inp.is_prefill)
			&& cfg.gdn_staged
		if is_spec_verify {
			mdl.snapshot_ple_slot(inp.gdn_slot)
		}
		mut verify_draft_i32 := []i32{}
		if eff_draft_tokens.len > 0 && eff_temp > 0.0 && !(is_first_prefill || inp.is_prefill) {
			verify_draft_i32 = []i32{cap: eff_draft_tokens.len}
			for dt in eff_draft_tokens {
				verify_draft_i32 << i32(dt)
			}
		}
		prev_dec_omega := mdl.cfg.loopcd_omega
		prev_dec_ref := mdl.cfg.loopcd_ref
		if st.has_loopcd_omega {
			mdl.cfg.loopcd_omega = st.loopcd_omega
		}
		if st.has_loopcd_ref {
			mdl.cfg.loopcd_ref = st.loopcd_ref
		}
		t_step_fwd0 := time.sys_mono_now()
		res := mdl.forward_step(&contracts.ForwardBatch{
			token_ids:           batch_toks
			positions:           positions
			rope_positions:      rope_positions
			seq_lens:            [i32(start_pos)]
			block_table:         block_table
			slot_ids:            [i32(inp.gdn_slot)]
			extra_tokens:        batch_toks.len
			sample_last_n:       sample_n
			verify_draft_tokens: verify_draft_i32
			is_prefill:          is_first_prefill || inp.is_prefill
			staged_gdn:          cfg.gdn_staged && is_spec_verify
			loop_passes:         inp.loop_passes
			temperature:         eff_temp
			top_k:               st.params.top_k
			top_p:               st.params.top_p
			min_p:               st.params.min_p
			rep_penalty:         st.params.repetition_penalty
			freq_penalty:        st.params.frequency_penalty
			pres_penalty:        st.params.presence_penalty
			history_tokens:      hist_toks
			gen_history_tokens:  gen_hist_toks
			logit_bias:          eff_logit_bias
			want_logprobs:       st.want_logprobs
			top_logprobs:        st.top_logprobs
			candidate_token_ids: st.candidate_token_ids
			rng_seed:            step_seed
			token_bitmask:       active_mask
			dry_run:             is_dry
			use_cuda_graph:      cfg.graph_buckets.len > 0 && !is_first_prefill && !inp.is_prefill && st.candidate_token_ids.len == 0
			dflash_active:       cfg.draft_mode == 'dflash'
			image_spans:         if is_first_prefill || inp.is_prefill {
				st.image_spans
			} else {
				[]contracts.ImageEmbedSpan{}
			}
		}) or {
			mdl.cfg.loopcd_omega = prev_dec_omega
			mdl.cfg.loopcd_ref = prev_dec_ref
			return err
		}
		mdl.cfg.loopcd_omega = prev_dec_omega
		mdl.cfg.loopcd_ref = prev_dec_ref
		if !is_dry && fwd_state_in.draft_windows != unsafe { nil } && inp.gdn_slot >= 0 {
			mut dw_ptr := fwd_state_in.draft_windows
			record_forward_hidden_taps(mut dw_ptr, mdl, inp.gdn_slot, i64(start_pos), batch_toks.len)
		}
		t_step_fwd_us := f64(time.sys_mono_now() - t_step_fwd0) / 1000.0
		mut t_step_commit_us := f64(0.0)
		mut t_step_aux_us := f64(0.0)
		mut t_step_draft_us := f64(0.0)
		if res.graph_replayed {
			kernel_watchdog.record_graph_hit()
		} else if !is_dry && !(is_first_prefill || inp.is_prefill) {
			if cfg.graph_buckets.len > 0 && st.candidate_token_ids.len == 0 && !st.want_logprobs
				&& st.prompt_logprobs_n <= 0 {
				kernel_watchdog.record_graph_miss()
			}
			kernel_watchdog.record_eager_fallback()
		}
		if res.moe_steps > 0 {
			if res.routed_experts_by_layer.len > 0 {
				if admin_ref != unsafe { nil } {
					admin_ref.record_expert_heat_by_layer(res.routed_experts_by_layer)
				}
			} else if !res.graph_replayed && mdl.last_routed_experts.len > 0 {
				expert_heat.record_route(0, mdl.last_routed_experts)
				for expert_id in mdl.last_routed_experts {
					expert_heat_map.record_route(0, expert_id, 1)
				}
			}
		}
		mut cand_err := ''
		if st.candidate_token_ids.len > 0 {
			st.candidate_logits = resolve_single_candidate_logits(res.candidate_logits,
				res.batch_candidate_logits, st.candidate_token_ids,
				mdl.active_arch.family == .nemochonk, mdl.manifest.cfg.vocab_size) or {
				cand_err = err.msg()
				eprintln('[engine-synthesis] job=${inp.job_id} candidate logits extraction failed: ${cand_err}')
				[]f32{}
			}
		} else if res.candidate_logits.len > 0 {
			st.candidate_logits = res.candidate_logits.clone()
		}
		if cand_err.len > 0 {
			fail_single_candidate_logits(mut fwd_state, st.capture, mdl, inp.gdn_slot, is_dry)
			return error(cand_err)
		}
		mut accepted := 0
		mut stop_hit := false
		mut next_tok := u32(0)
		if res.leviathan_used {
			max_acc := if res.leviathan_accepted < eff_draft_tokens.len {
				res.leviathan_accepted
			} else {
				eff_draft_tokens.len
			}
			for k := 0; k < max_acc; k++ {
				accepted++
				if eff_draft_tokens[k] in stop_ids {
					stop_hit = true
					break
				}
			}
			next_tok = if res.leviathan_bonus >= 0 {
				u32(res.leviathan_bonus)
			} else {
				u32(0)
			}
		} else {
			for k := 0; k < eff_draft_tokens.len && k < res.next_tokens.len; k++ {
				if res.next_tokens[k] >= 0 && u32(res.next_tokens[k]) == eff_draft_tokens[k] {
					accepted++
					if eff_draft_tokens[k] in stop_ids {
						stop_hit = true
						break
					}
				} else {
					break
				}
			}
			next_tok = if accepted < res.next_tokens.len && res.next_tokens[accepted] >= 0 {
				u32(res.next_tokens[accepted])
			} else if res.next_tokens.len > 0 && res.next_tokens[0] >= 0 {
				u32(res.next_tokens[0])
			} else {
				u32(0)
			}
			if next_tok == 0 && res.next_tokens.len == 0 && gbnf_engaged && active_mask.len > 0
				&& res.candidate_logits.len == vocab_strs.len {
				mut ns := scheduler.extract_narrow_allowed_ids(active_mask, vocab_strs.len)
				if !ns.use_narrow {
					eos_fallback := if stop_ids.len > 0 { int(stop_ids[0]) } else { -1 }
					ns = st.gbnf_grammar.narrow_allowed_ids(st.gbnf_state, vocab_strs,
						eos_fallback)
				}
				if ns.use_narrow {
					n_id, _ := scheduler.narrow_sample_softmax(res.candidate_logits, ns, eff_temp,
						st.params.top_p, st.params.top_k, st.params.min_p, 0.5)
					if n_id >= 0 {
						next_tok = u32(n_id)
					}
				}
			}
		}
		// Speculative GDN + PLE state commit/replay for multi-row verify batches:
		// for batch_toks.len <= 8, commit directly from the per-step GDN+PLE verify ring
		// without replaying rejected prefixes; for larger batches, fall back to full commit
		// or PLE restore + accepted-prefix replay.
		mut replay_used := false
		mut replay_logprob := f32(0.0)
		mut has_replay_logprob := false
		mut replay_top_tokens := []infra.TopLogprobEntry{}
		if is_spec_verify {
			t_cm0 := time.sys_mono_now()
			keep_n := unsynced.len + accepted
			keep_end := if keep_n > 0 && keep_n <= batch_toks.len { keep_n } else { 1 }
			// The verify forward advanced SGF last-pos over every speculative row.
			// This commit/rollback boundary restores the slot to the accepted
			// position, so reset SGF delta state for both qwen4 and nemochonk
			// before any family-specific commit/replay path runs (a stale
			// last-pos would make the next chunk rerope new K rows by a negative
			// delta).
			mdl.clear_sgf_slot_state(inp.gdn_slot)
			if mdl.active_arch.family == .nemochonk && (batch_toks.len <= 8 || accepted == eff_draft_tokens.len || (inp.gdn_slot >= 0 && inp.gdn_slot < mdl.nc_engine.nc.slots.proj_keep_slot_stride.len && mdl.nc_engine.nc.slots.proj_keep_slot_stride[inp.gdn_slot] >= keep_end)) {
				mdl.commit_nemochonk_verify_slot(inp.gdn_slot, keep_end, start_pos)!
			} else if mdl.active_arch.family != .nemochonk && mdl.gdn_bufs.proj_keep_active {
				mdl.commit_or_replay_proj_keep_slot(inp.gdn_slot, keep_end, accepted == eff_draft_tokens.len)!
				mdl.commit_ple_verify_slot(inp.gdn_slot, keep_end, keep_end - 1,
					batch_toks[..keep_end])!
			} else if mdl.active_arch.family != .nemochonk && (batch_toks.len <= 8 || mdl.gdn_bufs.deltalog_verify_active) {
				mdl.commit_verify_state_slot(inp.gdn_slot, keep_end, keep_end - 1,
					batch_toks[..keep_end])!
			} else if accepted == eff_draft_tokens.len {
				mdl.commit_gdn_stage(1, false)!
			} else {
				if mdl.active_arch.family == .nemochonk {
					mdl.restore_nemochonk_slot(inp.gdn_slot)!
				} else {
					mdl.restore_ple_slot(inp.gdn_slot)
				}
				replay_toks := batch_toks[..keep_end].clone()
				replay_pos := positions[..keep_end].clone()
				replay_seed := compute_step_rng_seed(eff_temp, st.params.seed, inp.job_id,
					st.rng_step + 0xA5A5A5A5A5A5A5A5)
				st.rng_step++
				mut replay_rope_pos := []i32{}
				if st.mrope_pos_delta != 0 {
					replay_rope_pos = []i32{cap: replay_pos.len}
					for rp in replay_pos {
						p_adj := int(rp) + st.mrope_pos_delta
						replay_rope_pos << i32(if p_adj >= 0 { p_adj } else { 0 })
					}
				}
				replay_mask := if active_mask_row_words > 0 && active_mask.len >= active_mask_row_words {
					row_idx := if accepted >= 0 && (accepted + 1) * active_mask_row_words <= active_mask.len {
						accepted
					} else {
						0
					}
					active_mask[row_idx * active_mask_row_words..(row_idx + 1) * active_mask_row_words]
				} else {
					active_mask
				}
				rep := mdl.forward_step(&contracts.ForwardBatch{
					token_ids:          replay_toks
					positions:          replay_pos
					rope_positions:     replay_rope_pos
					seq_lens:           [i32(start_pos)]
					block_table:        block_table
					slot_ids:           [i32(inp.gdn_slot)]
					extra_tokens:       replay_toks.len
					sample_last_n:      1
					is_prefill:         false
					staged_gdn:         false
					loop_passes:        inp.loop_passes
					temperature:        eff_temp
					top_k:              st.params.top_k
					top_p:              st.params.top_p
					min_p:              st.params.min_p
					rep_penalty:        st.params.repetition_penalty
					freq_penalty:       st.params.frequency_penalty
					pres_penalty:       st.params.presence_penalty
					history_tokens:     hist_toks
					gen_history_tokens: gen_hist_toks
					logit_bias:         eff_logit_bias
					want_logprobs:      st.want_logprobs
					top_logprobs:       st.top_logprobs
					rng_seed:           replay_seed
					token_bitmask:      replay_mask
					dry_run:            false
					use_cuda_graph:     cfg.graph_buckets.len > 0
					dflash_active:      cfg.draft_mode == 'dflash'
				})!
				if !is_dry && fwd_state_in.draft_windows != unsafe { nil } && inp.gdn_slot >= 0 {
					mut dw_ptr := fwd_state_in.draft_windows
					record_forward_hidden_taps(mut dw_ptr, mdl, inp.gdn_slot, i64(start_pos), replay_toks.len)
				}
				if rep.next_tokens.len > 0 && rep.next_tokens[0] >= 0 {
					next_tok = u32(rep.next_tokens[0])
					replay_used = true
					if rep.logprobs.len > 0 {
						replay_logprob = rep.logprobs[0]
						has_replay_logprob = true
					}
					if rep.top_logprobs.len > 0 {
						replay_top_tokens = to_server_top_logprobs(rep.top_logprobs[0])
					}
				}
			}
			t_step_commit_us = f64(time.sys_mono_now() - t_cm0) / 1000.0
		}
		if st.want_logprobs && (res.logprobs.len > 0 || has_replay_logprob) {
			for k := 0; k < accepted && k < res.logprobs.len; k++ {
				tops_k := if k < res.top_logprobs.len {
					to_server_top_logprobs(res.top_logprobs[k])
				} else {
					[]infra.TopLogprobEntry{}
				}
				st.logprobs << infra.TokenLogprob{
					token_id:   eff_draft_tokens[k]
					logprob:    res.logprobs[k]
					top_tokens: tops_k
				}
			}
			if !stop_hit {
				if replay_used && has_replay_logprob {
					st.logprobs << infra.TokenLogprob{
						token_id:   next_tok
						logprob:    replay_logprob
						top_tokens: replay_top_tokens
					}
				} else if accepted < res.logprobs.len {
					tops_a := if accepted < res.top_logprobs.len {
						to_server_top_logprobs(res.top_logprobs[accepted])
					} else {
						[]infra.TopLogprobEntry{}
					}
					st.logprobs << infra.TokenLogprob{
						token_id:   next_tok
						logprob:    res.logprobs[accepted]
						top_tokens: tops_a
					}
				}
			}
		}
		if next_tok in stop_ids {
			stop_hit = true
		}
		if st.has_gbnf && !stop_hit {
			if st.has_trigger_fsm {
				if st.trigger_fsm.mode == .triggered && !st.trigger_fsm.is_engaged()
					&& st.trigger_fsm.current_match_len() == 0 && accepted > 0 {
					mut acc_ints := []int{cap: accepted}
					for k := 0; k < accepted; k++ {
						acc_ints << int(eff_draft_tokens[k])
					}
					fed_cnt := st.trigger_fsm.accept_batch(acc_ints)
					if fed_cnt > 0 && gbnf_should_allow_stop_on_complete(&st)
						&& st.gbnf_grammar.is_complete(st.gbnf_state) {
						st.gbnf_completed = true
					}
				}
				if !advance_trigger_grammar_with_spec(mut st.trigger_fsm, &st.gbnf_grammar,
					mut st.gbnf_state, mut st.gbnf_state_history, mut st.gbnf_pending_toks,
					mut st.gbnf_utf8_buf, eff_draft_tokens, accepted, next_tok, tok_val) {
					stop_hit = true
				}
				if !stop_hit && gbnf_should_allow_stop_on_complete(&st)
					&& st.trigger_fsm.is_engaged()
					&& st.gbnf_grammar.is_complete(st.gbnf_state) {
					st.gbnf_completed = true
				}
			} else {
				mut gbnf_step_toks := []u32{cap: accepted + 1}
				for k := 0; k < accepted; k++ {
					gbnf_step_toks << eff_draft_tokens[k]
				}
				gbnf_step_toks << next_tok
				if !advance_gbnf_tokens_buffered(&st.gbnf_grammar, mut st.gbnf_state,
					mut st.gbnf_pending_toks, mut st.gbnf_utf8_buf, gbnf_step_toks, tok_val) {
					stop_hit = true
				}
				if !stop_hit && gbnf_should_allow_stop_on_complete(&st)
					&& st.gbnf_grammar.is_complete(st.gbnf_state) {
					st.gbnf_completed = true
				}
			}
		}
		if cfg.xgrammar_cache_enabled && st.has_tag_dispatcher && !stop_hit {
			mut td_toks := []u32{cap: accepted + 1}
			for k := 0; k < accepted; k++ {
				td_toks << eff_draft_tokens[k]
			}
			td_toks << next_tok
			td_txt := if tk := tok_opt { tk.decode(td_toks) } else { '' }
			if td_txt.len > 0 {
				if st.tag_gbnf_engaged {
					if st.tag_close_tag.len > 0 && td_txt.contains(st.tag_close_tag) {
						st.tag_gbnf_engaged = false
						st.tag_dispatcher.reset_buffer()
						st.gbnf_pending_toks.clear()
						st.gbnf_utf8_buf.clear()
						st.gbnf_state = st.gbnf_grammar.new_state()
						if c_idx := td_txt.index(st.tag_close_tag) {
							after := td_txt[c_idx + st.tag_close_tag.len..]
							if after.len > 0 {
								after_ev := st.tag_dispatcher.feed(after, st.tpl_ctrl.templates)
								if after_ev.matched {
									eprintln('[engine-synthesis] warn=tag_dispatcher_nested_match job_id=${inp.job_id} target=${after_ev.target_name}')
								}
							}
						}
					}
				} else {
					ev := st.tag_dispatcher.feed(td_txt, st.tpl_ctrl.templates)
					if ev.matched {
						if ev.action == .activate_gbnf {
							if g_def := st.tag_gbnf_grammars[''] {
								st.gbnf_grammar = g_def
								st.gbnf_grammar_sig = scheduler.gbnf_grammar_signature(&st.gbnf_grammar)
							}
							st.gbnf_state = st.gbnf_grammar.new_state()
							st.gbnf_pending_toks.clear()
							st.gbnf_utf8_buf.clear()
							st.has_gbnf = true
							st.gbnf_completed = false
							st.tag_gbnf_engaged = true
							st.tag_close_tag = ev.target_name
							if ev.tail.len > 0 {
								if !advance_gbnf_utf8_buffered(&st.gbnf_grammar, mut st.gbnf_state,
									mut st.gbnf_utf8_buf, ev.tail.bytes()) {
									eprintln('[engine-synthesis] warn=gbnf_tail_advance_failed job_id=${inp.job_id} target=${ev.target_name} tail_len=${ev.tail.len}')
								}
							}
						} else if g_named := st.tag_gbnf_grammars[ev.target_name] {
							st.gbnf_grammar = g_named
							st.gbnf_grammar_sig = scheduler.gbnf_grammar_signature(&st.gbnf_grammar)
							st.gbnf_state = st.gbnf_grammar.new_state()
							st.gbnf_pending_toks.clear()
							st.gbnf_utf8_buf.clear()
							st.has_gbnf = true
							st.gbnf_completed = false
							st.tag_gbnf_engaged = true
							st.tag_close_tag = if ev.in_tool_call { '</tool_call>' } else { '' }
							if ev.tail.len > 0 {
								if !advance_gbnf_utf8_buffered(&st.gbnf_grammar, mut st.gbnf_state,
									mut st.gbnf_utf8_buf, ev.tail.bytes()) {
									eprintln('[engine-synthesis] warn=gbnf_tail_advance_failed job_id=${inp.job_id} target=${ev.target_name} tail_len=${ev.tail.len}')
								}
							}
						}
					}
				}
			}
		}
		mut extra_emitted := []u32{}
		if !stop_hit {
			mut step_lp := f32(0.0)
			mut has_step_lp := false
			if replay_used && has_replay_logprob {
				step_lp, has_step_lp = replay_logprob, true
			} else if accepted < res.logprobs.len {
				step_lp, has_step_lp = res.logprobs[accepted], true
			}
			if observe_step_guards(mut st, eff_draft_tokens, accepted, next_tok, step_lp,
				has_step_lp, tok_ptr, mut extra_emitted) {
				stop_hit = true
			}
		}
		st.decoded_tokens += accepted + 1
		st.kv_synced_len = inp.prefix.len + accepted
		if stop_hit {
			flush_step_guards(mut st, tok_ptr)
			if finalize_decoded_stream_kv_policy(mut st, 'stop') {
				mut reply_full := []u32{cap: inp.prefix.len + accepted + 1}
				reply_full << inp.prefix
				for k := 0; k < accepted; k++ {
					reply_full << eff_draft_tokens[k]
				}
				reply_full << next_tok
				synced_end := if st.kv_synced_len < reply_full.len {
					st.kv_synced_len
				} else {
					reply_full.len
				}
				offered_toks := offer_reply_prefix_to_radix_multimodal(mut sched_ref_fwd, mut pt_ref, inp.job_id,
					reply_full[..synced_end], st.image_spans, inp.gdn_slot, cfg.page_size)
				if offered_toks < 0 {
					eprintln('[engine-synthesis] warn=radix_reply_prefix_offer_failed job_id=${inp.job_id} rc=${offered_toks}')
				}
			}
		}
		keep_n_mtp := unsynced.len + accepted
		keep_end_mtp := if keep_n_mtp > 0 && keep_n_mtp <= batch_toks.len { keep_n_mtp } else { 1 }
		if !is_dry && mdl.dflash_ready() {
			for k := 0; k < accepted; k++ {
				mdl.dflash.note_mid_vocab(inp.gdn_slot, eff_draft_tokens[k])
			}
			mdl.dflash.note_mid_vocab(inp.gdn_slot, next_tok)
		}
		t_aux0 := time.sys_mono_now()
		mut deferred_dflash_append := false
		if !is_dry && cfg.draft_mode == 'dflash' && mdl.dflash_ready() && is_spec_verify && !inp.is_prefill && !is_first_prefill {
			tap_cap := scheduler.dflash_effective_tap_cap(mdl.dflash.tap_cap_rows)
			if batch_toks.len <= tap_cap {
				if !stop_hit && extra_emitted.len == 0 && !inp.skip_mtp && keep_end_mtp >= 1 && keep_end_mtp <= 8 {
					deferred_dflash_append = true
				} else {
					mdl.append_dflash2_context_kv([i32(inp.gdn_slot)], [i32(start_pos)], keep_end_mtp)!
				}
			} else if keep_end_mtp == batch_toks.len {
				mdl.append_dflash2_context_kv([i32(inp.gdn_slot)], [i32(start_pos + keep_end_mtp - tap_cap)], tap_cap)!
			} else {
				mdl.reset_dflash2_kv(inp.gdn_slot)
			}
		}
		if mdl.active_arch.family != .nemochonk && (cfg.draft_mode == 'mtp' || cfg.draft_mode == 'hybrid') && cfg.mtp_draft_tokens > 0 && !is_dry {
			mdl.resync_mtp_kv(inp.gdn_slot, accepted, batch_toks[..keep_end_mtp], start_pos,
				block_table, is_dry)!
		}
		t_step_aux_us = f64(time.sys_mono_now() - t_aux0) / 1000.0
		if !is_dry && mdl.dflash_ready() {
			metrics_ptr.sync_dflash_metrics(mdl.dflash.metrics_snapshot())
		}
		mut ff_toks := []u32{}
		mut ff_is_gbnf := false
		mut tpl_before_ff := st.tpl_ctrl
		if st.has_tpl && !st.has_gbnf && !stop_hit {
			mut step_toks := []u32{cap: accepted + 1}
			for k := 0; k < accepted; k++ { step_toks << eff_draft_tokens[k] }
			step_toks << next_tok
			step_txt := if tk := tok_opt { tk.decode(step_toks) } else { '' }
			if step_txt.len > 0 {
				if st.tpl_ctrl.active {
					st.tpl_ctrl.advance_after_model_token(step_txt)
				} else {
					latched_tpl := st.tpl_ctrl.on_text_emitted(step_txt)
					if latched_tpl.len > 0 {
						eprintln('[engine-synthesis] template_latched job_id=${inp.job_id} template=${latched_tpl}')
					}
				}
			}
			if st.tpl_ctrl.active {
				tpl_before_ff = st.tpl_ctrl
				ff := if st.tpl_ctrl.active_syntax == .qwen_xml && st.tpl_ctrl.awaiting_value
					&& step_txt.contains('</parameter>') {
					st.tpl_ctrl.close_current_xml_parameter()
				} else if cfg.factorspec_fast_forward && !inp.is_prefill {
					mut ff_fsm := scheduler.new_json_grammar_fsm()
					scheduler.try_fast_forward_template(mut st.tpl_ctrl, mut ff_fsm)
				} else {
					st.tpl_ctrl.next_fast_forward_chunk()
				}
				if ff.len > 0 { ff_toks = lookup_or_encode_ff_tokens(mut fwd_state, ff, tok_opt) }
			}
		} else if st.has_gbnf && !stop_hit && !st.gbnf_completed && vocab_trie.nodes.len > 0 && (!st.has_trigger_fsm || st.trigger_fsm.is_engaged()) {
			f_run := vocab_trie.forced_tokens_gbnf(&st.gbnf_grammar, st.gbnf_state, 32)
			if f_run.len >= 2 {
				for ft in f_run {
					if ft >= 0 && ft < vocab_strs.len { ff_toks << u32(ft) } else { break }
				}
				if ff_toks.len >= 2 { ff_is_gbnf = true } else { ff_toks.clear() }
			}
		}
		if ff_toks.len > 0 {
			ff_start_pos := st.kv_synced_len
			mut ingest_toks := []u32{cap: ff_toks.len}
			ingest_toks << next_tok
			for k := 0; k < ff_toks.len - 1; k++ { ingest_toks << ff_toks[k] }
			ps := if cfg.page_size > 0 { cfg.page_size } else { 256 }
			need_ff_pages := (ff_start_pos + ingest_toks.len + ps - 1) / ps
			if !is_dry && need_ff_pages > block_table.len {
				if !ff_is_gbnf { st.tpl_ctrl = tpl_before_ff }
			} else {
				if ff_is_gbnf {
					if !advance_gbnf_tokens_buffered(&st.gbnf_grammar, mut st.gbnf_state,
						mut st.gbnf_pending_toks, mut st.gbnf_utf8_buf, ff_toks, tok_val) {
						eprintln('[engine-synthesis] warn=gbnf_ff_advance_failed job_id=${inp.job_id} ff_len=${ff_toks.len}')
					}
					if gbnf_should_allow_stop_on_complete(&st)
						&& st.gbnf_grammar.is_complete(st.gbnf_state) {
						st.gbnf_completed = true
					}
				}
				mut ff_positions := []i32{cap: ingest_toks.len}
				for k := 0; k < ingest_toks.len; k++ { ff_positions << i32(ff_start_pos + k) }
				mut ff_rope_positions := []i32{}
				if st.mrope_pos_delta != 0 {
					ff_rope_positions = []i32{cap: ingest_toks.len}
					for k := 0; k < ingest_toks.len; k++ {
						p_ff := ff_start_pos + k + st.mrope_pos_delta
						ff_rope_positions << i32(if p_ff >= 0 { p_ff } else { 0 })
					}
				}
				if deferred_dflash_append {
					mdl.append_dflash2_context_kv([i32(inp.gdn_slot)], [i32(start_pos)], keep_end_mtp)!
					deferred_dflash_append = false
				}
				// FF-ingest prefill stays eager: graph replay is decode-only by model contract.
				ff_res := mdl.forward_step(&contracts.ForwardBatch{
					token_ids:      ingest_toks
					positions:      ff_positions
					rope_positions: ff_rope_positions
					seq_lens:       [i32(ff_start_pos)]
					block_table:    block_table
					slot_ids:       [i32(inp.gdn_slot)]
					extra_tokens:   ingest_toks.len
					sample_last_n:  1
					is_prefill:     true
					staged_gdn:     false
					loop_passes:    inp.loop_passes
					temperature:    st.params.temperature
					top_k:          st.params.top_k
					top_p:          st.params.top_p
					min_p:          st.params.min_p
					rep_penalty:    st.params.repetition_penalty
					freq_penalty:   st.params.frequency_penalty
					pres_penalty:   st.params.presence_penalty
					rng_seed:       step_seed
					dry_run:        is_dry
					use_cuda_graph: false
					dflash_active:  cfg.draft_mode == 'dflash'
				})!
				if !is_dry && fwd_state_in.draft_windows != unsafe { nil } && inp.gdn_slot >= 0 {
					mut dw_ptr := fwd_state_in.draft_windows
					record_forward_hidden_taps(mut dw_ptr, mdl, inp.gdn_slot, i64(ff_start_pos), ingest_toks.len)
				}
				if ingest_toks.len > 0 && ff_res.next_tokens.len == 0 && !is_dry {
					eprintln('[engine-synthesis] warn=ff_ingest_empty_next_tokens job_id=${inp.job_id} ff_len=${ingest_toks.len}')
				}
				if mdl.active_arch.family != .nemochonk && cfg.mtp_draft_tokens > 0 && !is_dry {
					mdl.prefill_mtp_kv(inp.gdn_slot, ingest_toks, ff_positions, block_table, ff_start_pos, is_dry)!
				}
				st.kv_synced_len += ff_toks.len
				extra_emitted = ff_toks.clone()
				metrics_ptr.mu.@lock()
				metrics_ptr.tpl_ff_chunks++
				metrics_ptr.tpl_ff_tokens += u64(ff_toks.len)
				metrics_ptr.mu.unlock()
			}
		}
		fwd_state.mu.@lock()
		if st.capture != unsafe { nil } {
			if st.candidate_logits.len > 0 {
				st.capture.candidate_logits = st.candidate_logits.clone()
			}
			if st.logprobs.len > st.capture.logprobs.len {
				st.capture.logprobs << st.logprobs[st.capture.logprobs.len..]
			} else if st.logprobs.len < st.capture.logprobs.len {
				st.capture.logprobs = st.logprobs.clone()
			}
			st.capture.first_forced_at = st.first_forced_at
			st.capture.kv_prefix_preserved = st.keep_decoded_kv
			st.capture.adaptive_tier = st.think_ctrl.auto_tier
			st.capture.adaptive_promotions = st.think_ctrl.adaptive.promotions
		}
		fwd_state.jobs[inp.job_id] = st
		fwd_state.mu.unlock()
		mut mtp_toks, mut mtp_parents := []u32{}, []i32{}
		allow_draft_prop := !is_decision && cfg.draft_mode != 'off' && cfg.draft_mode != 'ngram'
			&& (cfg.draft_mode == 'dflash' || cfg.mtp_draft_tokens > 0 || cfg.draft_tokens > 0)
		if !stop_hit && extra_emitted.len == 0 && !inp.skip_mtp && allow_draft_prop && !is_dry {
			t_dr0 := time.sys_mono_now()
			if cfg.draft_mode == 'dflash' && mdl.dflash_ready() {
				max_df := if mdl.dflash.cfg.block_size > 1 {
					2 * (mdl.dflash.cfg.block_size - 1)
				} else {
					14
				}
				df_cap := if cfg.draft_mode == 'dflash' || cfg.draft_tokens >= max_df || cfg.draft_tokens <= 0 {
					max_df
				} else {
					cfg.draft_tokens
				}
				gbnf_engaged_post := is_gbnf_engaged(&st, cfg.xgrammar_cache_enabled)
				if !is_decision && scheduler.should_dispatch_dflash_tree_verify(cfg.spec_tree_enabled, cfg.kv_codec, is_dry, false,
					2, 2, 1, st.want_logprobs, st.logit_bias.len, gbnf_engaged_post, st.params.temperature, eff_temp,
					st.params.repetition_penalty, st.params.presence_penalty, st.params.frequency_penalty,
					st.has_think_ctrl, st.think_ctrl.in_thinking, st.think_ctrl.budget_tokens, st.think_ctrl.think_tokens, 1) {
					if deferred_dflash_append {
						mdl.append_dflash2_context_kv([i32(inp.gdn_slot)], [i32(start_pos)], keep_end_mtp)!
						deferred_dflash_append = false
					}
					if tree_res := mdl.propose_dflash2_tree(i32(next_tok), i32(inp.gdn_slot), i32(st.kv_synced_len), i32(st.kv_synced_len), 15, 4) {
						if tree_res.tokens.len > 1 {
							mtp_toks, mtp_parents = tree_res.tokens[1..].clone(), tree_res.parents[1..].clone()
						}
					} else {
						eprintln('[engine-synthesis] dflash2 tree proposal failed: ${err}')
					}
				} else {
					if st.params.presence_penalty != 0.0 {
						mut df_gen := []u32{}
						if st.prompt_len >= 0 && st.prompt_len < inp.prefix.len {
							df_gen << inp.prefix[st.prompt_len..]
						}
						for k := 0; k < accepted; k++ {
							df_gen << eff_draft_tokens[k]
						}
						df_gen << next_tok
						mdl.set_dflash2_presence_penalty(df_gen, st.params.presence_penalty)
					} else {
						mdl.set_dflash2_presence_penalty([]u32{}, f32(0.0))
					}
					mut df_res_ok := false
					mut df_res := contracts.DFlashChainResult{}
					if deferred_dflash_append {
						deferred_dflash_append = false
						if r := mdl.propose_dflash2_append_and_block(i32(next_tok), i32(inp.gdn_slot),
							i32(start_pos), keep_end_mtp, i32(st.kv_synced_len), i32(st.kv_synced_len)) {
							df_res = r
							df_res_ok = true
						} else {
							eprintln('[engine-synthesis] dflash2 fused append+block proposal failed: ${err}')
						}
					} else {
						if r := mdl.propose_dflash2_block([i32(next_tok)], [i32(inp.gdn_slot)],
							[i32(st.kv_synced_len)], [i32(st.kv_synced_len)]) {
							df_res = r
							df_res_ok = true
						} else {
							eprintln('[engine-synthesis] dflash2 block proposal failed: ${err}')
						}
					}
					if df_res_ok {
						if df_res.tokens.len > 0 && df_res.tokens[0].len > 0 {
							rc := if cfg.dflash_tree_row_cost > 0 {
								cfg.dflash_tree_row_cost
							} else {
								f32(0.055)
							}
							kept_toks, _ := scheduler.ev_rowcost_trim(df_res.tokens[0],
								df_res.probs[0], rc, mdl.dflash.confidence_thresh)
							if df_res.tokens[0].len > kept_toks.len {
								mdl.dflash.trimmed_tokens += u64(df_res.tokens[0].len - kept_toks.len)
							}
							raw_limit := if df_cap > 0 && kept_toks.len > df_cap {
								df_cap
							} else {
								kept_toks.len
							}
							quant_limit := quantize_dflash_draft_limit(raw_limit)
							limit := if quant_limit > df_res.tokens[0].len {
								df_res.tokens[0].len
							} else {
								quant_limit
							}
							for ti := 0; ti < limit; ti++ {
								mtp_toks << df_res.tokens[0][ti]
							}
						}
					}
				}
				metrics_ptr.sync_dflash_metrics(mdl.dflash.metrics_snapshot())
			} else if mdl.active_arch.family == .nemochonk && mdl.nc_engine.nc.weights.mtp.active {
				nc_k := if cfg.mtp_draft_tokens > 0 {
					cfg.mtp_draft_tokens
				} else if cfg.draft_tokens > 0 {
					cfg.draft_tokens
				} else {
					1
				}
				if nc_toks := mdl.propose_nemochonk_mtp_draft(next_tok, nc_k, inp.gdn_slot) {
					mtp_toks << nc_toks
				} else {
					eprintln('[engine-synthesis] nemochonk mtp draft proposal failed: ${err}')
				}
			} else if mdl.mtp_head.active && mdl.act.hidden != unsafe { nil } {
				if mtp_res := mdl.forward_mtp_draft(mdl.act.hidden, [next_tok], cfg.mtp_draft_tokens, is_dry, st.kv_synced_len, inp.gdn_slot) {
					for dt in mtp_res.draft_tokens {
						if dt >= 0 { mtp_toks << u32(dt) }
					}
				}
			}
			t_step_draft_us = f64(time.sys_mono_now() - t_dr0) / 1000.0
		}
		if deferred_dflash_append {
			mdl.append_dflash2_context_kv([i32(inp.gdn_slot)], [i32(start_pos)], keep_end_mtp)!
			deferred_dflash_append = false
		}
		if !is_dry && !(is_first_prefill || inp.is_prefill) {
			metrics_ptr.record_step_us_ema(t_step_fwd_us, t_step_commit_us, t_step_aux_us, t_step_draft_us)
		}
		if !is_dry && metrics_ptr.gpu_health != unsafe { nil } {
			mut gh := metrics_ptr.gpu_health
			gh.record_activity()
		}
		return scheduler.ForwardVerifyOutput{
			accepted_count:       accepted
			next_token:           next_tok
			extra_emitted_tokens: extra_emitted
			mtp_tokens:           mtp_toks
			mtp_parents:          mtp_parents
			finished:             stop_hit
		}
	}
}

// lm_head_logits_chunk_cap mirrors scheduler.Qwen4ExpModel.forward_step's LM-head
// chunk capacity bound so callers never index past the single-chunk logits buffer
// when a prefill spans multiple LM-head chunks.
pub fn lm_head_logits_chunk_cap(mdl &scheduler.Qwen4ExpModel, vocab_size int) int {
	if vocab_size <= 0 {
		return 0
	}
	mut chunk_cap := (32 * 1024 * 1024) / (vocab_size * 4)
	if chunk_cap < 1 {
		chunk_cap = 1
	}
	if mdl != unsafe { nil } && mdl.arenas != unsafe { nil } && mdl.arenas.prefill_head_alias_plan.enabled
		&& mdl.arenas.prefill_head_alias_plan.aliased {
		alias_rows := int(mdl.arenas.prefill_head_alias_plan.scratch_bytes / (u64(vocab_size) * 2 + 1))
		if alias_rows > 0 && alias_rows < chunk_cap {
			chunk_cap = alias_rows
		}
	}
	return chunk_cap
}

// can_read_full_prompt_logits_row returns true iff row k of mdl.act.logits holds
// the live, non-overwritten f32 logits for prefill position start_pos + k.
pub fn can_read_full_prompt_logits_row(is_dry bool, cuda_enabled bool, logits_ptr voidptr, stream voidptr, vocab_size int, pre_toks_len int, chunk_cap int, start_pos int, k int) bool {
	if is_dry || !cuda_enabled || logits_ptr == unsafe { nil } || stream == unsafe { nil } {
		return false
	}
	if vocab_size <= 0 || chunk_cap <= 0 || pre_toks_len <= 0 || pre_toks_len > chunk_cap {
		return false
	}
	if k < 0 || k >= pre_toks_len || start_pos + k < 0 {
		return false
	}
	return true
}

// gbnf_should_allow_stop_on_complete returns false while a tag-scoped grammar
// awaits its closing tag (e.g. `</tool_call>`) so inner completion never allows
// EOS or terminates generation early.
pub fn gbnf_should_allow_stop_on_complete(st &JobForwardState) bool {
	return !(st.tag_gbnf_engaged && st.tag_close_tag.len > 0)
}

// allow_stop_tokens_if_gbnf_complete enables EOS/stop token IDs once a GBNF state
// is accepting (e.g. trailing optional whitespace after `}` in JSON grammars),
// cloning `mask` before setting bits so cached bitmask slices remain immutable.
pub fn allow_stop_tokens_if_gbnf_complete(mask []u32, g &scheduler.GbnfGrammar, st scheduler.GbnfState, stop_ids []u32, vocab_len int) []u32 {
	if mask.len == 0 || stop_ids.len == 0 || vocab_len <= 0 || g == unsafe { nil }
		|| !g.is_complete(st) {
		return mask
	}
	mut out := mask.clone()
	for sid in stop_ids {
		if sid < u32(vocab_len) {
			idx := int(sid)
			word_idx := idx >> 5
			if word_idx < out.len {
				out[word_idx] |= u32(1) << u32(idx & 31)
			}
		}
	}
	return out
}
