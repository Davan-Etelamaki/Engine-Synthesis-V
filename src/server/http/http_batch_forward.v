module http

import contracts
import config
import scheduler
import server.admin
import server.infra
import server.web_tools
import sys.telemetry
import sync
import time
import tokenizer

@[heap]
struct BatchVramThrottle {
mut:
	mu            sync.Mutex
	last_probe_ns i64
	used_bytes    u64
	total_bytes   u64
}

const batch_vram_probe_interval_ns = i64(2_000_000_000)

pub fn check_nemochonk_prefill_sync(mdl &scheduler.Qwen4ExpModel, inp &scheduler.ForwardVerifyInput) ! {
	if mdl.active_arch.family == .nemochonk && (inp.gdn_slot < 0
		|| inp.gdn_slot >= mdl.nc_engine.nc.dsa.dsa_kv_lens.len
		|| mdl.nc_engine.nc.dsa.dsa_kv_lens[inp.gdn_slot] != inp.prefill_synced_len) {
		return error('nemochonk prefix_synced_len=${inp.prefill_synced_len} does not match restored dsa_kv_lens')
	}
}

pub fn batch_lane_eligible_for_multi(st &JobForwardState) bool {
	return st.weight_edits.len == 0 && st.image_spans.len == 0 && !st.has_trigger_fsm
		&& st.logit_bias.len == 0 && !(st.min_tokens > 0 && st.decoded_tokens < st.min_tokens)
		&& !st.has_loopcd_omega && !st.has_loopcd_ref
		&& (!st.want_logprobs || (st.is_decision_only && st.candidate_token_ids.len > 0))
		&& st.prompt_logprobs_n <= 0 && !st.has_gbnf && !st.has_tpl
		&& st.tag_gbnf_grammars.len == 0
}

fn apply_host_candidate_logit_guards(mut job_cands []f32, prefix []u32, st &JobForwardState, dry_multiplier f32) {
	if job_cands.len == 0 || job_cands.len != st.candidate_token_ids.len {
		return
	}
	mut slots_by_tid := map[u32][]int{}
	for ci, tid in st.candidate_token_ids {
		slots_by_tid[tid] << ci
	}
	if dry_multiplier > 0.0 && prefix.len >= 2 {
		// Remap only candidate IDs to slot indices; non-candidate IDs become -1 breakers.
		mut slot_hist := []int{cap: prefix.len}
		for t in prefix {
			if slots := slots_by_tid[t] {
				slot_hist << slots[0]
			} else {
				slot_hist << -1
			}
		}
		dry_n := scheduler.apply_dry_penalty(mut job_cands, slot_hist, contracts.DrySamplerConfig{
			multiplier:        dry_multiplier
			sequence_breakers: [-1]
		})
		if dry_n < 0 {
			eprintln('[server] WARN: apply_dry_penalty returned negative count=${dry_n}')
		}
		for _, slots in slots_by_tid {
			for k := 1; k < slots.len; k++ {
				job_cands[slots[k]] = job_cands[slots[0]]
			}
		}
	}
	has_pen := (st.params.repetition_penalty > 0.0 && st.params.repetition_penalty != 1.0)
		|| st.params.frequency_penalty != 0.0 || st.params.presence_penalty != 0.0
	if has_pen && !st.want_logprobs && prefix.len > 0 {
		mut slot_hist := []int{cap: prefix.len}
		for t in prefix {
			if slots := slots_by_tid[t] {
				slot_hist << slots[0]
			} else {
				slot_hist << -1
			}
		}
		penalized_n := scheduler.apply_windowed_penalties(mut job_cands, slot_hist, 64,
			st.params.repetition_penalty, st.params.frequency_penalty, st.params.presence_penalty)
		if penalized_n < 0 {
			eprintln('[server] WARN: apply_windowed_penalties returned negative count=${penalized_n}')
		}
		for _, slots in slots_by_tid {
			for k := 1; k < slots.len; k++ {
				job_cands[slots[k]] = job_cands[slots[0]]
			}
		}
	}
	if st.logit_bias.len > 0 {
		mut biases := []contracts.ResolvedLogitBias{}
		for tid, bias in st.logit_bias {
			if tid < 0 {
				continue
			}
			if slots := slots_by_tid[u32(tid)] {
				for ci in slots {
					biases << contracts.ResolvedLogitBias{
						token_id: ci
						bias:     bias
					}
				}
			}
		}
		scheduler.apply_resolved_logit_bias(mut job_cands, biases)
	}
}

pub fn build_batch_forward_fn(mdl_in &scheduler.Qwen4ExpModel, mut pt_ref scheduler.PageTable, sched_ref_in &scheduler.Scheduler, fwd_state_in &LiveForwardState, kernel_watchdog_in &telemetry.KernelCoverageWatchdog, expert_heat_in &telemetry.ExpertHeatTracker, expert_heat_map_in &telemetry.ExpertHeatmap, metrics_in &infra.ServerMetrics, tel_bus_in &infra.TelemetrySnapshotBus, disk_ref_in &scheduler.DiskTier, cancel_in &infra.CancelPipe, cs_ref &config.ConfigStore, is_dry bool, stop_ids []u32, tok_opt ?&tokenizer.BpeTokenizer, fwd fn (scheduler.ForwardVerifyInput) !scheduler.ForwardVerifyOutput) fn ([]scheduler.ForwardVerifyInput) ![]scheduler.ForwardVerifyOutput {
	mut mdl := unsafe { mdl_in }
	mut sched_ref_batch := unsafe { sched_ref_in }
	mut fwd_state := unsafe { fwd_state_in }
	mut kernel_watchdog := unsafe { kernel_watchdog_in }
	mut expert_heat := unsafe { expert_heat_in }
	mut expert_heat_map := unsafe { expert_heat_map_in }
	mut metrics_ptr := unsafe { metrics_in }
	mut tel_bus_ref := unsafe { tel_bus_in }
	_ = disk_ref_in
	tok_val := if tk := tok_opt {
		?tokenizer.BpeTokenizer(*tk)
	} else {
		?tokenizer.BpeTokenizer(none)
	}
	tok_ptr := if tk := tok_opt { tk } else { unsafe { &tokenizer.BpeTokenizer(nil) } }
	mut vram_throttle := &BatchVramThrottle{}
	return fn [mut mdl, mut pt_ref, mut sched_ref_batch, mut fwd_state, mut kernel_watchdog, mut expert_heat, mut expert_heat_map, mut metrics_ptr, mut tel_bus_ref, mut vram_throttle, cancel_in, cs_ref, is_dry, stop_ids, tok_opt, tok_val, tok_ptr, fwd] (inputs []scheduler.ForwardVerifyInput) ![]scheduler.ForwardVerifyOutput {
		mut cancel_pipe := unsafe { cancel_in }
		if inputs.len == 0 {
			return []scheduler.ForwardVerifyOutput{}
		}
		defer {
			now_ns := time.sys_mono_now()
			vram_throttle.mu.@lock()
			need_probe := vram_throttle.last_probe_ns == 0
				|| now_ns - vram_throttle.last_probe_ns >= batch_vram_probe_interval_ns
			prev_used := vram_throttle.used_bytes
			prev_total := vram_throttle.total_bytes
			vram_throttle.mu.unlock()
			next_used, next_total := admin.refresh_telemetry_bus_from_refs_ex(mut tel_bus_ref,
				sched_ref_batch, cs_ref, need_probe, prev_used, prev_total)
			if need_probe {
				vram_throttle.mu.@lock()
				vram_throttle.last_probe_ns = now_ns
				vram_throttle.used_bytes = next_used
				vram_throttle.total_bytes = next_total
				vram_throttle.mu.unlock()
			}
		}
		cfg := cs_ref.snapshot()
		prev_draft_mode := mdl.cfg.draft_mode
		mdl.cfg.draft_mode = cfg.draft_mode
		defer {
			mdl.cfg.draft_mode = prev_draft_mode
		}
		mut results := []scheduler.ForwardVerifyOutput{len: inputs.len}
		mut cand_idx := []int{cap: inputs.len}
		mut cand_states := []JobForwardState{cap: inputs.len}
		mut cand_synced := []int{cap: inputs.len}
		mut cand_pages := [][]int{cap: inputs.len}
		mut fallback_orig_idx := []int{cap: inputs.len}
		mut used_slots := map[int]bool{}
		graph_max_pages := mdl.graph_runner.max_seq_pages
		vocab_sz := if mdl.manifest.cfg.vocab_size > 0 {
			mdl.manifest.cfg.vocab_size
		} else {
			151936
		}
		max_batch_logit_rows := if vocab_sz > 0 {
			(32 * 1024 * 1024) / (vocab_sz * 4)
		} else {
			64
		}
		mut n_draft_cand := 0
		fwd_state.mu.@lock()
		mut input_states := []JobForwardState{cap: inputs.len}
		for inp in inputs {
			input_states << fwd_state.jobs[inp.job_id] or { JobForwardState{} }
		}
		fwd_state.mu.unlock()
		mut cancelled_mask := []bool{len: inputs.len}
		mut any_cancelled := false
		if cancel_pipe != unsafe { nil } {
			for i, inp in inputs {
				st := input_states[i]
				if st.cancel_epoch > 0 && cancel_pipe.is_cancelled(inp.job_id, st.cancel_epoch) {
					cancelled_mask[i] = true
					any_cancelled = true
					results[i] = scheduler.ForwardVerifyOutput{
						finished:  true
						cancelled: true
					}
				}
			}
		}
		if inputs.len >= 2 && inputs.len <= 8 && inputs[0].is_prefill && inputs[0].prefill_len > 0 {
			bsz_p := inputs.len
			prefill_l := inputs[0].prefill_len
			first_has_more := inputs[0].prefill_has_more
			eff_prefill_l := prefill_chunk_forward_len(prefill_l, first_has_more)
			mut can_coalesce_prefill := !any_cancelled && eff_prefill_l >= 1
				&& bsz_p * eff_prefill_l <= 512 && !mdl.cfg.async_attn_enabled
			mut pre_synced := []int{cap: bsz_p}
			mut pre_pages := [][]int{cap: bsz_p}
			mut pre_slots := map[int]bool{}
			mut pre_max_pages := graph_max_pages
			if can_coalesce_prefill {
				for i, inp in inputs {
					st := input_states[i]
					if st.kv_synced_len == 0 && inp.prefill_synced_len > 0 {
						check_nemochonk_prefill_sync(mdl, &inp)!
					}
					mut kv_synced := if st.kv_synced_len == 0 && inp.prefill_synced_len > 0 {
						inp.prefill_synced_len
					} else {
						st.kv_synced_len
					}
					if kv_synced > inp.prefix.len {
						kv_synced = 0
					}
					page_ids := pt_ref.seq_pages[inp.job_id] or { []int{} }
					if !inp.is_prefill || inp.prefill_len != prefill_l
						|| inp.prefill_has_more != first_has_more || inp.loop_passes != 1
						|| inp.use_partial_kv || kv_synced + eff_prefill_l > inp.prefix.len
						|| st.want_logprobs || !batch_lane_eligible_for_multi(&st)
						|| inp.gdn_slot < 0
						|| (mdl.cfg.max_batch_size > 0 && inp.gdn_slot >= mdl.cfg.max_batch_size)
						|| inp.gdn_slot in pre_slots {
						can_coalesce_prefill = false
						break
					}
					pre_slots[inp.gdn_slot] = true
					pre_synced << kv_synced
					pre_pages << page_ids
					if page_ids.len > pre_max_pages {
						pre_max_pages = page_ids.len
					}
				}
			}
			if can_coalesce_prefill {
				if pre_max_pages <= 0 {
					pre_max_pages = 1
				}
				mut p_toks := []u32{cap: bsz_p * eff_prefill_l}
				mut p_pos := []i32{cap: bsz_p * eff_prefill_l}
				mut p_seq_lens := []i32{cap: bsz_p}
				mut p_slot_ids := []i32{cap: bsz_p}
				mut p_bt := []i32{len: bsz_p * pre_max_pages, init: i32(-1)}
				for b := 0; b < bsz_p; b++ {
					inp := inputs[b]
					kv_synced := pre_synced[b]
					if input_states[b].kv_synced_len == 0 && inp.prefill_synced_len > 0 {
						check_nemochonk_prefill_sync(mdl, &inp)!
					}
					if input_states[b].kv_synced_len == 0 && inp.prefill_synced_len > 0 && !is_dry {
						if mdl.active_arch.family != .nemochonk {
							mdl.reset_mtp_kv(inp.gdn_slot)
						}
						mdl.reset_dflash2_kv(inp.gdn_slot)
					}
					for k := 0; k < eff_prefill_l; k++ {
						p_toks << inp.prefix[kv_synced + k]
						p_pos << i32(kv_synced + k)
					}
					p_seq_lens << i32(kv_synced)
					p_slot_ids << i32(inp.gdn_slot)
					row_base := b * pre_max_pages
					for p, pid in pre_pages[b] {
						if p < pre_max_pages {
							p_bt[row_base + p] = i32(pid)
						}
					}
				}
				if mdl.ephemeral_patch.active {
					mdl.ephemeral_patch.clear()
				}
				_ = mdl.forward_step(&contracts.ForwardBatch{
					token_ids:      p_toks
					positions:      p_pos
					seq_lens:       p_seq_lens
					block_table:    p_bt
					slot_ids:       p_slot_ids
					extra_tokens:   eff_prefill_l
					sample_last_n:  0
					is_prefill:     true
					staged_gdn:     false
					loop_passes:    1
					dry_run:        is_dry
					// Prefill is never CUDA-graph eligible: can_use_cuda_graph_for_rows requires !is_prefill.
					use_cuda_graph: false
					dflash_active:  cfg.draft_mode == 'dflash'
				})!
				if !is_dry && metrics_ptr.gpu_health != unsafe { nil } {
					mut gh := metrics_ptr.gpu_health
					gh.record_activity()
				}
				fwd_state.mu.@lock()
				for b := 0; b < bsz_p; b++ {
					inp := inputs[b]
					mut st_upd := fwd_state.jobs[inp.job_id] or { input_states[b] }
					st_upd.kv_synced_len = pre_synced[b] + eff_prefill_l
					fwd_state.jobs[inp.job_id] = st_upd
				}
				fwd_state.mu.unlock()
				return []scheduler.ForwardVerifyOutput{len: bsz_p}
			}
		}
		for i, inp in inputs {
			if cancelled_mask[i] {
				continue
			}
			st := input_states[i]
			if st.kv_synced_len == 0 && inp.prefill_synced_len > 0 {
				check_nemochonk_prefill_sync(mdl, &inp)!
			}
			mut kv_synced := if st.kv_synced_len == 0 && inp.prefill_synced_len > 0 {
				inp.prefill_synced_len
			} else {
				st.kv_synced_len
			}
			if kv_synced > inp.prefix.len {
				kv_synced = 0
			}
			is_first_prefill := kv_synced == 0 && inp.prefix.len > 1
			unsynced_len := if kv_synced < inp.prefix.len {
				inp.prefix.len - kv_synced
			} else {
				0
			}
			page_ids := pt_ref.seq_pages[inp.job_id] or { []int{} }
			latent_cfg := contracts.LoopLatentConfig{}
			reuse_base_kv := latent_cfg.should_reuse_base_kv(inp.loop_passes - 1)
			ok := !inp.is_prefill && !is_first_prefill && (inp.loop_passes == 1 || !reuse_base_kv)
				&& !inp.use_partial_kv && unsynced_len == 1 && !mdl.cfg.async_attn_enabled
				&& batch_lane_eligible_for_multi(&st) && inp.gdn_slot >= 0
				&& (mdl.cfg.max_batch_size <= 0 || inp.gdn_slot < mdl.cfg.max_batch_size)
				&& inp.gdn_slot !in used_slots
				&& (graph_max_pages <= 0 || page_ids.len <= graph_max_pages)
			if ok {
				used_slots[inp.gdn_slot] = true
				cand_idx << i
				cand_states << st
				cand_synced << kv_synced
				cand_pages << page_ids
				is_decision_lane := st.is_decision_only || st.candidate_token_ids.len > 0
				if inp.draft_tokens.len > 0 && !is_decision_lane {
					n_draft_cand++
				}
			} else {
				fallback_orig_idx << i
			}
		}
		// run_nemochonk_forward records verify checkpoints and per-slot last_hidden_f16
		// only for bsz==1 when stride>1; route NemoChonk draft-verify lanes to fwd (bsz==1).
		use_draft_batch := n_draft_cand >= 2 && mdl.active_arch.family != .nemochonk
		mut elig_orig_idx := []int{cap: cand_idx.len}
		mut elig_states := []JobForwardState{cap: cand_idx.len}
		mut elig_synced := []int{cap: cand_idx.len}
		mut elig_pages := [][]int{cap: cand_idx.len}
		mut elig_draft_lens := []int{cap: cand_idx.len}
		for ci, orig_i in cand_idx {
			if cand_states[ci].candidate_token_ids.len > 0 {
				validate_cand := cand_states[ci].candidate_token_ids
				admin.validate_candidate_token_ids(validate_cand,
					mdl.manifest.cfg.vocab_size) or {
					eprintln('[engine-synthesis] job=${inputs[orig_i].job_id} invalid candidate_token_ids: ${err.msg()}')
					if cand_states[ci].capture != unsafe { nil } {
						fwd_state.mu.@lock()
						mut cap_ptr := unsafe { cand_states[ci].capture }
						cap_ptr.candidate_logits = []f32{}
						fwd_state.mu.unlock()
					}
					results[orig_i] = scheduler.ForwardVerifyOutput{
						finished:    true
						fault_stage: 'invalid_candidate_token_ids'
						error_msg:   err.msg()
					}
					continue
				}
			}
			is_decision_ci := cand_states[ci].is_decision_only
				|| cand_states[ci].candidate_token_ids.len > 0
			has_d := inputs[orig_i].draft_tokens.len > 0 && !is_decision_ci
			take := if use_draft_batch {
				has_d && elig_orig_idx.len < 8
			} else {
				!has_d
			}
			if take {
				elig_orig_idx << orig_i
				elig_states << cand_states[ci]
				elig_synced << cand_synced[ci]
				elig_pages << cand_pages[ci]
				elig_draft_lens << inputs[orig_i].draft_tokens.len
			} else {
				fallback_orig_idx << orig_i
			}
		}
		mut hetero_samplers := false
		mut ref_temp := f32(0.0)
		mut ref_top_k := 0
		mut ref_top_p := f32(1.0)
		mut ref_min_p := f32(0.0)
		for b, st in elig_states {
			has_pen := (st.params.repetition_penalty > 0.0 && st.params.repetition_penalty != 1.0)
				|| st.params.frequency_penalty != 0.0 || st.params.presence_penalty != 0.0
			eff_t := if st.has_think_ctrl {
				st.think_ctrl.effective_temperature(st.params.temperature)
			} else {
				st.params.temperature
			}
			think_needs_mask := st.has_think_ctrl && st.think_ctrl.in_thinking
				&& st.think_ctrl.budget_tokens > 0
				&& st.think_ctrl.think_tokens >= st.think_ctrl.budget_tokens
			if has_pen || think_needs_mask || (eff_t > 0.0 && st.params.seed >= 0) {
				hetero_samplers = true
			}
			if b == 0 {
				ref_temp, ref_top_k, ref_top_p, ref_min_p = eff_t, st.params.top_k, st.params.top_p, st.params.min_p
			} else if (ref_temp <= 0.0 && eff_t > 0.0)
				|| (ref_temp > 0.0 && (eff_t != ref_temp || st.params.top_k != ref_top_k
					|| st.params.top_p != ref_top_p || st.params.min_p != ref_min_p)) {
				hetero_samplers = true
			}
		}

		if elig_orig_idx.len < 2 {
			if inputs.len == 1 {
				if !cancelled_mask[0]
					&& results[0].fault_stage != 'invalid_candidate_token_ids' {
					results[0] = fwd(inputs[0])!
				}
				return results
			}
			mut last_err := ''
			mut ok_cnt := 0
			for i, inp in inputs {
				if cancelled_mask[i]
					|| results[i].fault_stage == 'invalid_candidate_token_ids' {
					ok_cnt++
					continue
				}
				if out := fwd(inp) {
					results[i] = out
					ok_cnt++
				} else {
					kernel_watchdog.record_faulted_job()
					last_err = err.msg()
					results[i] = scheduler.ForwardVerifyOutput{
						finished:    true
						fault_stage: 'forward_verify'
						error_msg:   last_err
					}
				}
			}
			if ok_cnt == 0 && last_err.len > 0 {
				return error(last_err)
			}
			return results
		}

		bsz := elig_orig_idx.len
		raw_min_draft := if use_draft_batch {
			compute_batch_spec_draft_width(elig_draft_lens, max_batch_logit_rows)
		} else {
			0
		}
		min_draft := if use_draft_batch && mdl.active_arch.family == .nemochonk && raw_min_draft > 7 {
			7
		} else {
			raw_min_draft
		}
		stride := min_draft + 1
		mut eff_max_pages := graph_max_pages
		if eff_max_pages <= 0 {
			for pids in elig_pages {
				if pids.len > eff_max_pages {
					eff_max_pages = pids.len
				}
			}
			if eff_max_pages <= 0 {
				eff_max_pages = 1
			}
		}
		fwd_state.reset_batch_scratch()
		mut any_mrope_delta := false
		for b := 0; b < bsz; b++ {
			if !elig_states[b].mrope_delta_ready && elig_states[b].image_spans.len > 0 {
				elig_states[b].mrope_pos_delta = compute_mrope_pos_delta_for_model(elig_states[b].image_spans,
					mdl)
				elig_states[b].mrope_delta_ready = true
			}
			if elig_states[b].mrope_pos_delta != 0 {
				any_mrope_delta = true
				break
			}
		}
		need_bt := bsz * eff_max_pages
		if fwd_state.batch_bt_scratch.len < need_bt
			|| fwd_state.batch_bt_prev_stride != eff_max_pages {
			fwd_state.batch_bt_scratch = []i32{len: need_bt, init: i32(-1)}
			fwd_state.batch_bt_prev_lens = []int{len: bsz, init: 0}
			fwd_state.batch_bt_prev_stride = eff_max_pages
		} else {
			for ob := bsz; ob < fwd_state.batch_bt_prev_lens.len; ob++ {
				ob_base := ob * eff_max_pages
				ob_len := fwd_state.batch_bt_prev_lens[ob]
				for p := 0; p < ob_len; p++ {
					fwd_state.batch_bt_scratch[ob_base + p] = i32(-1)
				}
			}
			if fwd_state.batch_bt_prev_lens.len > bsz {
				fwd_state.batch_bt_prev_lens.trim(bsz)
			} else {
				for fwd_state.batch_bt_prev_lens.len < bsz {
					fwd_state.batch_bt_prev_lens << 0
				}
			}
		}
		for b := 0; b < bsz; b++ {
			orig_i := elig_orig_idx[b]
			inp := inputs[orig_i]
			kv_synced := elig_synced[b]
			if elig_states[b].kv_synced_len == 0 && inp.prefill_synced_len > 0 {
				check_nemochonk_prefill_sync(mdl, &inp)!
			}
			if elig_states[b].kv_synced_len == 0 && inp.prefill_synced_len > 0 && !is_dry {
				if mdl.active_arch.family != .nemochonk {
					mdl.reset_mtp_kv(inp.gdn_slot)
				}
				mdl.reset_dflash2_kv(inp.gdn_slot)
			}
			fwd_state.batch_toks_scratch << inp.prefix[kv_synced]
			for k := 0; k < min_draft; k++ {
				fwd_state.batch_toks_scratch << inp.draft_tokens[k]
			}
			for k := 0; k < stride; k++ {
				fwd_state.batch_pos_scratch << i32(kv_synced + k)
				if any_mrope_delta {
					b_pos := kv_synced + k + elig_states[b].mrope_pos_delta
					fwd_state.batch_rope_pos_scratch << i32(if b_pos >= 0 { b_pos } else { 0 })
				}
			}
			fwd_state.batch_seq_lens_scratch << i32(kv_synced)
			fwd_state.batch_slot_ids_scratch << i32(inp.gdn_slot)
			row_base := b * eff_max_pages
			n_cur := if elig_pages[b].len < eff_max_pages {
				elig_pages[b].len
			} else {
				eff_max_pages
			}
			for p := 0; p < n_cur; p++ {
				fwd_state.batch_bt_scratch[row_base + p] = i32(elig_pages[b][p])
			}
			prev_len := fwd_state.batch_bt_prev_lens[b]
			for p := n_cur; p < prev_len; p++ {
				fwd_state.batch_bt_scratch[row_base + p] = i32(-1)
			}
			fwd_state.batch_bt_prev_lens[b] = n_cur
		}
		batch_bt := unsafe { fwd_state.batch_bt_scratch[..need_bt] }
		batch_seed := compute_step_rng_seed(ref_temp, elig_states[0].params.seed,
			inputs[elig_orig_idx[0]].job_id, elig_states[0].rng_step)
		mut union_cands := []u32{}
		mut cand_idx_map := map[u32]int{}
		for b := 0; b < bsz; b++ {
			for tid in elig_states[b].candidate_token_ids {
				if tid !in cand_idx_map {
					cand_idx_map[tid] = union_cands.len
					union_cands << tid
				}
			}
		}
		mut row_samplers := []contracts.RowSamplerSpec{}
		if hetero_samplers {
			row_samplers = []contracts.RowSamplerSpec{cap: bsz * stride}
			for b := 0; b < bsz; b++ {
				st_b := elig_states[b]
				r_seed := compute_step_rng_seed(st_b.params.temperature, st_b.params.seed,
					inputs[elig_orig_idx[b]].job_id, st_b.rng_step)
				eff_temp_b := if st_b.has_think_ctrl {
					st_b.think_ctrl.effective_temperature(st_b.params.temperature)
				} else {
					st_b.params.temperature
				}
				hist_b := web_tools.penalty_history_slice(inputs[elig_orig_idx[b]].prefix, st_b.prompt_len,
					st_b.params.repetition_penalty)
				gen_hist_b := web_tools.penalty_gen_history_slice(inputs[elig_orig_idx[b]].prefix,
					st_b.prompt_len, st_b.params.repetition_penalty, st_b.params.frequency_penalty,
					st_b.params.presence_penalty)
				for k := 0; k < stride; k++ {
					row_samplers << contracts.RowSamplerSpec{
						temperature:        eff_temp_b
						top_k:              st_b.params.top_k
						top_p:              st_b.params.top_p
						min_p:              st_b.params.min_p
						rep_penalty:        st_b.params.repetition_penalty
						freq_penalty:       st_b.params.frequency_penalty
						pres_penalty:       st_b.params.presence_penalty
						history_tokens:     hist_b
						gen_history_tokens: gen_hist_b
						rng_seed:           if r_seed == 0 { u64(0) } else { r_seed + u64(k) }
					}
				}
			}
		}
		if min_draft > 0 && cfg.gdn_staged && !is_dry {
			for b := 0; b < bsz; b++ {
				mdl.snapshot_ple_slot(int(fwd_state.batch_slot_ids_scratch[b]))
			}
		}
		if mdl.ephemeral_patch.active {
			mdl.ephemeral_patch.clear()
		}
		row_cjk := elig_states.map(it.prompt_has_cjk)
		res := mdl.forward_step(&contracts.ForwardBatch{
			token_ids:           fwd_state.batch_toks_scratch
			positions:           fwd_state.batch_pos_scratch
			rope_positions:      fwd_state.batch_rope_pos_scratch
			seq_lens:            fwd_state.batch_seq_lens_scratch
			block_table:         batch_bt
			slot_ids:            fwd_state.batch_slot_ids_scratch
			extra_tokens:        stride
			sample_last_n:       bsz * stride
			is_prefill:          false
			staged_gdn:          min_draft > 0 && cfg.gdn_staged
			loop_passes:         1
			temperature:         ref_temp
			top_k:               ref_top_k
			top_p:               ref_top_p
			min_p:               ref_min_p
			rep_penalty:         f32(1.0)
			freq_penalty:        f32(0.0)
			pres_penalty:        f32(0.0)
			candidate_token_ids: union_cands
			row_prompt_has_cjk:  row_cjk
			rng_seed:            batch_seed
			row_samplers:        row_samplers
			dry_run:             is_dry
			use_cuda_graph:      cfg.graph_buckets.len > 0 && union_cands.len == 0
			dflash_active:       cfg.draft_mode == 'dflash'
				&& (min_draft > 0 || (cfg.batch_spec_enabled && bsz <= contracts.dflash_max_batch))
		})!
		if !is_dry && metrics_ptr.gpu_health != unsafe { nil } {
			mut gh := metrics_ptr.gpu_health
			gh.record_activity()
		}
		if res.graph_replayed {
			kernel_watchdog.record_graph_hit()
		} else if !is_dry {
			if cfg.graph_buckets.len > 0 && union_cands.len == 0 {
				kernel_watchdog.record_graph_miss()
			}
			kernel_watchdog.record_eager_fallback()
		}
		if res.moe_steps > 0 {
			if res.routed_experts_by_layer.len > 0 {
				for layer_idx, layer_ids in res.routed_experts_by_layer {
					if layer_ids.len == 0 {
						continue
					}
					expert_heat.record_route(layer_idx, layer_ids)
					for expert_id in layer_ids {
						expert_heat_map.record_route(layer_idx, expert_id, 1)
					}
				}
			} else if !res.graph_replayed && mdl.last_routed_experts.len > 0 {
				expert_heat.record_route(0, mdl.last_routed_experts)
				for expert_id in mdl.last_routed_experts {
					expert_heat_map.record_route(0, expert_id, 1)
				}
			}
		}
		for b := 0; b < bsz; b++ {
			acc_b, nt_b, sh_b, kc_b := verify_batch_spec_lane(res.next_tokens, b, stride,
				inputs[elig_orig_idx[b]].draft_tokens, min_draft, stop_ids)
			fwd_state.batch_accepted_scratch << acc_b
			fwd_state.batch_next_tok_scratch << nt_b
			fwd_state.batch_stop_hit_scratch << sh_b
			fwd_state.batch_keep_cnt_scratch << kc_b
		}
		if min_draft > 0 {
			// Verify batches advance SGF last-pos over all speculative rows;
			// reset each lane's SGF state at the commit/rollback boundary so
			// the next chunk never observes a stale (often negative) delta.
			for b := 0; b < bsz; b++ {
				mdl.clear_sgf_slot_state(int(fwd_state.batch_slot_ids_scratch[b]))
			}
			if mdl.active_arch.family == .nemochonk {
				for b := 0; b < bsz; b++ {
					kc := int(fwd_state.batch_keep_cnt_scratch[b])
					sid := int(fwd_state.batch_slot_ids_scratch[b])
					base_pos := int(fwd_state.batch_seq_lens_scratch[b])
					mdl.commit_nemochonk_verify_slot(sid, kc, base_pos)!
				}
			} else {
				if mdl.gdn_bufs.proj_keep_active {
					mdl.replay_proj_keep_many_slots(fwd_state.batch_slot_ids_scratch,
						fwd_state.batch_keep_cnt_scratch, stride)!
				}
				for b := 0; b < bsz; b++ {
					kc := int(fwd_state.batch_keep_cnt_scratch[b])
					mdl.commit_ple_verify_slot_offset(int(fwd_state.batch_slot_ids_scratch[b]), kc,
						kc - 1, b * stride, fwd_state.batch_toks_scratch[b * stride..b * stride + kc])!
				}
				if !is_dry && cfg.draft_mode == 'dflash' && mdl.dflash_ready() && cfg.gdn_staged {
					tap_cap := scheduler.dflash_effective_tap_cap(mdl.dflash.tap_cap_rows)
					if bsz * stride > tap_cap {
						for sid in fwd_state.batch_slot_ids_scratch {
							mdl.reset_dflash2_kv(int(sid))
						}
					} else {
						mdl.append_dflash2_context_kv(fwd_state.batch_slot_ids_scratch,
							fwd_state.batch_seq_lens_scratch, stride)!
					}
				}
			}
		}
		hidden_dim := if mdl.manifest.cfg.hidden_size > 0 {
			mdl.manifest.cfg.hidden_size
		} else {
			2048
		}
		mut batch_tpl_ff_chunks := u64(0)
		mut batch_tpl_ff_tokens := u64(0)
		mut deferred_ff_b := []int{}
		mut deferred_ff_orig := []int{}
		mut deferred_ff_toks := [][]u32{}
		mut deferred_ff_next := []u32{}
		for b := 0; b < bsz; b++ {
			orig_i := elig_orig_idx[b]
			inp := inputs[orig_i]
			mut st := elig_states[b]
			st.rng_step++
			accepted_b := fwd_state.batch_accepted_scratch[b]
			cand_row := b * stride + accepted_b
			if st.candidate_token_ids.len > 0 {
				mut cand_fail_msg := ''
				if cand_row >= res.batch_candidate_logits.len {
					cand_fail_msg = 'batch candidate logits missing row ${cand_row} (len ${res.batch_candidate_logits.len})'
				} else {
					row_logits := res.batch_candidate_logits[cand_row]
					mut job_cands := extract_candidate_logits_for_ids(row_logits,
						st.candidate_token_ids, cand_idx_map, union_cands.len, false) or {
						cand_fail_msg = err.msg()
						[]f32{}
					}
					if cand_fail_msg.len == 0 {
						apply_host_candidate_logit_guards(mut job_cands, inp.prefix, &st, f32(0.0))
						st.candidate_logits = job_cands
					}
				}
				if cand_fail_msg.len > 0 {
					eprintln('[engine-synthesis] job=${inp.job_id} batch candidate logits extraction failed: ${cand_fail_msg}')
					kernel_watchdog.record_faulted_job()
					st.candidate_logits = []f32{}
					st.kv_synced_len = 0
					fwd_state.mu.@lock()
					if st.capture != unsafe { nil } {
						mut cap_ptr := unsafe { st.capture }
						cap_ptr.candidate_logits = []f32{}
					}
					fwd_state.jobs[inp.job_id] = st
					fwd_state.mu.unlock()
					if mdl.active_arch.family != .nemochonk && !is_dry {
						mdl.reset_mtp_kv(inp.gdn_slot)
					}
					elig_states[b] = st
					results[orig_i] = scheduler.ForwardVerifyOutput{
						finished:    true
						fault_stage: 'batch_candidate_logits'
						error_msg:   cand_fail_msg
					}
					continue
				}
			}
			next_tok := fwd_state.batch_next_tok_scratch[b]
			mut stop_hit := fwd_state.batch_stop_hit_scratch[b]
			eff_drafts_b := if min_draft > 0 { inp.draft_tokens[..min_draft] } else { []u32{} }
			if st.has_gbnf && !stop_hit {
				if st.has_trigger_fsm {
					if !advance_trigger_grammar_with_spec(mut st.trigger_fsm, &st.gbnf_grammar,
						mut st.gbnf_state, mut st.gbnf_state_history, mut st.gbnf_pending_toks,
						mut st.gbnf_utf8_buf, eff_drafts_b, accepted_b, next_tok, tok_val) {
						stop_hit = true
					}
					if !stop_hit && st.trigger_fsm.is_engaged()
						&& st.gbnf_grammar.is_complete(st.gbnf_state) {
						stop_hit = true
					}
				} else {
					mut gbnf_toks := []u32{cap: accepted_b + 1}
					for k := 0; k < accepted_b; k++ {
						gbnf_toks << eff_drafts_b[k]
					}
					gbnf_toks << next_tok
					if !advance_gbnf_tokens_buffered(&st.gbnf_grammar, mut st.gbnf_state,
						mut st.gbnf_pending_toks, mut st.gbnf_utf8_buf, gbnf_toks, tok_val) {
						stop_hit = true
					}
					if !stop_hit && st.gbnf_grammar.is_complete(st.gbnf_state) {
						stop_hit = true
					}
				}
			}
			mut extra_emitted_b := []u32{}
			if !stop_hit && observe_step_guards(mut st, eff_drafts_b, accepted_b, next_tok,
				f32(0.0), false, tok_ptr, mut extra_emitted_b) {
				stop_hit = true
			}
			st.decoded_tokens += accepted_b + 1
			st.kv_synced_len = inp.prefix.len + accepted_b
			if stop_hit {
				if finalize_decoded_stream_kv_policy(mut st, 'stop') {
					mut reply_full_b := []u32{cap: inp.prefix.len + accepted_b + 1}
					reply_full_b << inp.prefix
					for k := 0; k < accepted_b; k++ {
						reply_full_b << eff_drafts_b[k]
					}
					reply_full_b << next_tok
					synced_end_b := if st.kv_synced_len < reply_full_b.len {
						st.kv_synced_len
					} else {
						reply_full_b.len
					}
					_ = offer_reply_prefix_to_radix_multimodal(mut sched_ref_batch, mut pt_ref,
						inp.job_id, reply_full_b[..synced_end_b], st.image_spans, inp.gdn_slot,
						cfg.page_size)
				}
			}
			if st.has_tpl && !st.has_gbnf && !stop_hit && extra_emitted_b.len == 0 {
				mut tpl_toks_b := []u32{cap: accepted_b + 1}
				for k := 0; k < accepted_b; k++ {
					tpl_toks_b << eff_drafts_b[k]
				}
				tpl_toks_b << next_tok
				step_txt_b := if tk := tok_opt { tk.decode(tpl_toks_b) } else { '' }
				if step_txt_b.len > 0 {
					if st.tpl_ctrl.active {
						st.tpl_ctrl.advance_after_model_token(step_txt_b)
					} else {
						_ = st.tpl_ctrl.on_text_emitted(step_txt_b)
					}
				}
				if st.tpl_ctrl.active {
					tpl_before_ff_b := st.tpl_ctrl
					ff_b := if cfg.factorspec_fast_forward && !inp.is_prefill {
						mut ff_fsm_b := scheduler.new_json_grammar_fsm()
						scheduler.try_fast_forward_template(mut st.tpl_ctrl, mut ff_fsm_b)
					} else {
						st.tpl_ctrl.next_fast_forward_chunk()
					}
					if ff_b.len > 0 {
						ff_toks_b := lookup_or_encode_ff_tokens(mut fwd_state, ff_b, tok_opt)
						if ff_toks_b.len > 0 {
							ff_start_pos_b := st.kv_synced_len
							mut ingest_toks_b := []u32{cap: ff_toks_b.len}
							ingest_toks_b << next_tok
							for k := 0; k < ff_toks_b.len - 1; k++ {
								ingest_toks_b << ff_toks_b[k]
							}
							ps_b := if cfg.page_size > 0 { cfg.page_size } else { 256 }
							need_ff_pages_b := (ff_start_pos_b + ingest_toks_b.len + ps_b - 1) / ps_b
							pids_ff := elig_pages[b]
							if !is_dry && need_ff_pages_b > pids_ff.len {
								st.tpl_ctrl = tpl_before_ff_b
							} else if bsz > 1 {
								// Defer template FF prefill out of the bsz loop so one lane does not stall peers.
								deferred_ff_b << b
								deferred_ff_orig << orig_i
								deferred_ff_toks << ff_toks_b.clone()
								deferred_ff_next << next_tok
								st.kv_synced_len += ff_toks_b.len
								extra_emitted_b = ff_toks_b.clone()
								batch_tpl_ff_chunks++
								batch_tpl_ff_tokens += u64(ff_toks_b.len)
							} else {
								mut job_bt_ff := []i32{cap: pids_ff.len}
								for pid in pids_ff {
									job_bt_ff << i32(pid)
								}
								mut ff_positions_b := []i32{cap: ingest_toks_b.len}
								for k := 0; k < ingest_toks_b.len; k++ {
									ff_positions_b << i32(ff_start_pos_b + k)
								}
								mut ff_rope_positions_b := []i32{}
								if st.mrope_pos_delta != 0 {
									ff_rope_positions_b = []i32{cap: ingest_toks_b.len}
									for k := 0; k < ingest_toks_b.len; k++ {
										p_ff_b := ff_start_pos_b + k + st.mrope_pos_delta
										ff_rope_positions_b << i32(if p_ff_b >= 0 {
											p_ff_b
										} else {
											0
										})
									}
								}
								s_base_ff := if st.params.seed >= 0 {
									u64(st.params.seed)
								} else {
									u64(1)
								}
								step_seed_ff := if st.params.temperature <= 0.0 {
									u64(0)
								} else {
									s_base_ff ^ (u64(inp.job_id) * 0x9E3779B97F4A7C15) ^ st.rng_step
								}
								if mdl.ephemeral_patch.active {
									mdl.ephemeral_patch.clear()
								}
								_ = mdl.forward_step(&contracts.ForwardBatch{
									token_ids:      ingest_toks_b
									positions:      ff_positions_b
									rope_positions: ff_rope_positions_b
									seq_lens:       [i32(ff_start_pos_b)]
									block_table:    job_bt_ff
									slot_ids:       [i32(inp.gdn_slot)]
									extra_tokens:   ingest_toks_b.len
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
									rng_seed:       step_seed_ff
									dry_run:        is_dry
									// Prefill is never CUDA-graph eligible: can_use_cuda_graph_for_rows requires !is_prefill.
									use_cuda_graph: false
									dflash_active:  cfg.draft_mode == 'dflash'
								})!
								if mdl.active_arch.family != .nemochonk && cfg.mtp_draft_tokens > 0
									&& !is_dry {
									if !inp.skip_mtp {
										mdl.prefill_mtp_kv(inp.gdn_slot, ingest_toks_b,
											ff_positions_b, job_bt_ff, ff_start_pos_b, is_dry)!
									} else {
										mdl.reset_mtp_kv(inp.gdn_slot)
									}
								}
								st.kv_synced_len += ff_toks_b.len
								extra_emitted_b = ff_toks_b.clone()
								batch_tpl_ff_chunks++
								batch_tpl_ff_tokens += u64(ff_toks_b.len)
							}
						}
					}
				}
			}
			elig_states[b] = st
			mut mtp_resync_ok := true
			if mdl.active_arch.family != .nemochonk && !inp.skip_mtp
				&& (cfg.draft_mode == 'mtp' || cfg.draft_mode == 'hybrid')
				&& cfg.mtp_draft_tokens > 0 && !is_dry {
				pids := elig_pages[b]
				mut job_bt := []i32{cap: pids.len}
				for pid in pids {
					job_bt << i32(pid)
				}
				lane_base := b * stride
				kc_b := int(fwd_state.batch_keep_cnt_scratch[b])
				mdl.resync_mtp_kv(inp.gdn_slot, accepted_b,
					fwd_state.batch_toks_scratch[lane_base..lane_base + kc_b],
					int(fwd_state.batch_seq_lens_scratch[b]), job_bt, is_dry) or {
					mdl.reset_mtp_kv(inp.gdn_slot)
					mtp_resync_ok = false
				}
			} else if cfg.mtp_draft_tokens > 0 && !is_dry {
				mdl.reset_mtp_kv(inp.gdn_slot)
				mtp_resync_ok = false
			}
			mut mtp_toks := []u32{}
			is_decision_b := st.is_decision_only || st.candidate_token_ids.len > 0
			allow_draft_b := !is_decision_b && cfg.draft_mode != 'off' && cfg.draft_mode != 'ngram'
				&& (cfg.draft_mode == 'dflash' || cfg.mtp_draft_tokens > 0 || cfg.draft_tokens > 0)
			if !stop_hit && extra_emitted_b.len == 0 && !inp.skip_mtp && allow_draft_b && !is_dry {
				if cfg.draft_mode == 'dflash' && mdl.dflash_ready() {
					if fwd_state.batch_df_orig_scratch.len < contracts.dflash_max_batch {
						fwd_state.batch_df_orig_scratch << orig_i
						fwd_state.batch_df_roots_scratch << i32(next_tok)
						fwd_state.batch_df_slots_scratch << i32(inp.gdn_slot)
						fwd_state.batch_df_ctx_scratch << i32(st.kv_synced_len)
					}
				} else if mtp_resync_ok && mdl.mtp_head.active && mdl.act.hidden != unsafe { nil } {
					row_hidden := unsafe {
						voidptr(u64(mdl.act.hidden) + u64(cand_row) * u64(hidden_dim) * 2)
					}
					if mtp_res := mdl.forward_mtp_draft(row_hidden, [next_tok],
						cfg.mtp_draft_tokens, is_dry, st.kv_synced_len, inp.gdn_slot) {
						for dt in mtp_res.draft_tokens {
							if dt >= 0 {
								mtp_toks << u32(dt)
							}
						}
					}
				}
			}
			results[orig_i] = scheduler.ForwardVerifyOutput{
				accepted_count:       accepted_b
				next_token:           next_tok
				extra_emitted_tokens: extra_emitted_b
				mtp_tokens:           mtp_toks
				finished:             stop_hit
			}
		}
		for di := 0; di < deferred_ff_b.len; di++ {
			db := deferred_ff_b[di]
			dorig := deferred_ff_orig[di]
			dinp := inputs[dorig]
			dst := elig_states[db]
			dff_toks := deferred_ff_toks[di]
			dnext := deferred_ff_next[di]
			dff_start := dst.kv_synced_len - dff_toks.len
			mut d_ingest := []u32{cap: dff_toks.len}
			d_ingest << dnext
			for k := 0; k < dff_toks.len - 1; k++ {
				d_ingest << dff_toks[k]
			}
			dpids := elig_pages[db]
			mut dbt := []i32{cap: dpids.len}
			for pid in dpids {
				dbt << i32(pid)
			}
			mut dpos := []i32{cap: d_ingest.len}
			for k := 0; k < d_ingest.len; k++ {
				dpos << i32(dff_start + k)
			}
			mut drope := []i32{}
			if dst.mrope_pos_delta != 0 {
				drope = []i32{cap: d_ingest.len}
				for k := 0; k < d_ingest.len; k++ {
					pv := dff_start + k + dst.mrope_pos_delta
					drope << i32(if pv >= 0 { pv } else { 0 })
				}
			}
			ds_base := if dst.params.seed >= 0 { u64(dst.params.seed) } else { u64(1) }
			ds_seed := if dst.params.temperature <= 0.0 {
				u64(0)
			} else {
				ds_base ^ (u64(dinp.job_id) * 0x9E3779B97F4A7C15) ^ dst.rng_step
			}
			if mdl.ephemeral_patch.active {
				mdl.ephemeral_patch.clear()
			}
			_ = mdl.forward_step(&contracts.ForwardBatch{
				token_ids:      d_ingest
				positions:      dpos
				rope_positions: drope
				seq_lens:       [i32(dff_start)]
				block_table:    dbt
				slot_ids:       [i32(dinp.gdn_slot)]
				extra_tokens:   d_ingest.len
				sample_last_n:  1
				is_prefill:     true
				staged_gdn:     false
				loop_passes:    dinp.loop_passes
				temperature:    dst.params.temperature
				top_k:          dst.params.top_k
				top_p:          dst.params.top_p
				min_p:          dst.params.min_p
				rep_penalty:    dst.params.repetition_penalty
				freq_penalty:   dst.params.frequency_penalty
				pres_penalty:   dst.params.presence_penalty
				rng_seed:       ds_seed
				dry_run:        is_dry
				// Prefill is never CUDA-graph eligible: can_use_cuda_graph_for_rows requires !is_prefill.
				use_cuda_graph: false
				dflash_active:  cfg.draft_mode == 'dflash'
			})!
			if !is_dry && metrics_ptr.gpu_health != unsafe { nil } {
				mut gh := metrics_ptr.gpu_health
				gh.record_activity()
			}
			if mdl.active_arch.family != .nemochonk && cfg.mtp_draft_tokens > 0 && !is_dry {
				if !dinp.skip_mtp {
					mdl.prefill_mtp_kv(dinp.gdn_slot, d_ingest, dpos, dbt, dff_start, is_dry)!
				} else {
					mdl.reset_mtp_kv(dinp.gdn_slot)
				}
			}
		}
		if batch_tpl_ff_chunks > 0 {
			metrics_ptr.mu.@lock()
			metrics_ptr.tpl_ff_chunks += batch_tpl_ff_chunks
			metrics_ptr.tpl_ff_tokens += batch_tpl_ff_tokens
			metrics_ptr.mu.unlock()
		}
		fwd_state.mu.@lock()
		for b := 0; b < bsz; b++ {
			inp := inputs[elig_orig_idx[b]]
			mut st := elig_states[b]
			if st.capture != unsafe { nil } {
				if st.candidate_logits.len > 0 {
					st.capture.candidate_logits = st.candidate_logits.clone()
				}
				st.capture.first_forced_at = st.first_forced_at
				st.capture.kv_prefix_preserved = st.keep_decoded_kv
				st.capture.adaptive_tier = st.think_ctrl.auto_tier
				st.capture.adaptive_promotions = st.think_ctrl.adaptive.promotions
			}
			fwd_state.jobs[inp.job_id] = st
		}
		fwd_state.mu.unlock()
		if fwd_state.batch_df_orig_scratch.len > 0 && cfg.draft_mode == 'dflash'
			&& mdl.dflash_ready() {
			// Clear any stale bsz==1 presence-penalty state before batched DFlash2 drafting.
			mdl.set_dflash2_presence_penalty([]u32{}, f32(0.0))
			max_df_b := if mdl.dflash.cfg.block_size > 1 {
				mdl.dflash.cfg.block_size - 1
			} else {
				7
			}
			df_cap_b := if cfg.draft_mode == 'dflash' || cfg.draft_tokens >= max_df_b
				|| cfg.draft_tokens <= 0 {
				max_df_b
			} else {
				cfg.draft_tokens
			}
			if df_res := mdl.propose_dflash2_block(fwd_state.batch_df_roots_scratch,
				fwd_state.batch_df_slots_scratch, fwd_state.batch_df_ctx_scratch,
				fwd_state.batch_df_ctx_scratch) {
				for bi, oi in fwd_state.batch_df_orig_scratch {
					if bi < df_res.tokens.len && df_res.tokens[bi].len > 0 {
						rc_b := if cfg.dflash_tree_row_cost > 0 {
							cfg.dflash_tree_row_cost
						} else {
							f32(0.055)
						}
						kept_toks, _ := scheduler.ev_rowcost_trim(df_res.tokens[bi], df_res.probs[bi],
							rc_b, mdl.dflash.confidence_thresh)
						if df_res.tokens[bi].len > kept_toks.len {
							mdl.dflash.trimmed_tokens += u64(df_res.tokens[bi].len - kept_toks.len)
						}
						limit := if df_cap_b > 0 && kept_toks.len > df_cap_b {
							df_cap_b
						} else {
							kept_toks.len
						}
						mut lane_mtp := []u32{cap: limit}
						for ti := 0; ti < limit; ti++ {
							lane_mtp << kept_toks[ti]
						}
						results[oi] = scheduler.ForwardVerifyOutput{
							...results[oi]
							mtp_tokens: lane_mtp
						}
					}
				}
			} else {
				eprintln('[engine-synthesis] dflash2 batch proposal failed (bsz=${fwd_state.batch_df_orig_scratch.len}): ${err}')
			}
			metrics_ptr.sync_dflash_metrics(mdl.dflash.metrics_snapshot())
		}
		for orig_i in fallback_orig_idx {
			results[orig_i] = fwd(inputs[orig_i]) or {
				kernel_watchdog.record_faulted_job()
				scheduler.ForwardVerifyOutput{
					finished:    true
					fault_stage: 'forward_verify'
					error_msg:   err.msg()
				}
			}
		}
		return results
	}
}
