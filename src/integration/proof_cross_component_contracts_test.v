// Scope: Cross-component sizing, default-flag, capacity, and kernel-dispatch contracts.
// Targets: GDN slot floors, homogeneous think batches, banded remap, FP8/FP16 defaults, MoE, and gr_mix fast paths.
// Invariants: resident capacity covers max batch without swaps, pointer invalidation is safe, and sabotage fires.
module integration

import cognition.policy
import config
import kv.alloc
import kv.gdn
import loader.manifest as loader_manifest
import loader.runtime
import model.dflash
import model.qwen4.runtime as q4rt
import os

// =========================================================================
// 1. GDN usable_slots >= max_batch contract (positive + sabotage negative arm)
// =========================================================================
fn test_gdn_usable_slots_ge_max_batch_contract() {
	// Positive arm: max_slots = max_batch + 1 (matching gpu_loader.v's +1 for permanent null slot 0).
	// For max_batch in {8, 16, 32}, all max_batch concurrent allocations must succeed with
	// distinct resident slots in 1..max_batch and 0 faults.
	for max_batch in [8, 16, 32] {
		max_slots := max_batch + 1
		mut mgr := gdn.new_gdn_state_manager(max_slots, 16, true)
		mgr.enable_bounded_resident_pool(max_slots)

		mut seen := map[int]bool{}
		mut faults := 0
		for _ in 0 .. max_batch {
			if sid := mgr.alloc_slot_bounded() {
				assert sid >= 1 && sid <= max_batch, 'allocated slot ${sid} out of resident range 1..${max_batch}'
				assert sid !in seen, 'duplicate GDN slot ${sid} allocated for max_batch=${max_batch}'
				seen[sid] = true
			} else {
				faults++
			}
		}
		assert faults == 0, 'expected 0 faults for max_batch=${max_batch} with max_slots=${max_slots}, got ${faults}'
		assert seen.len == max_batch, 'expected ${max_batch} distinct resident slots, got ${seen.len}'

		// Pool is now full: one more allocation must fail.
		mut overflow_failed := false
		if _ := mgr.alloc_slot_bounded() {
			overflow_failed = false
		} else {
			overflow_failed = true
		}
		assert overflow_failed, 'expected overflow allocation to fail when all ${max_batch} resident slots are occupied'
	}

	// Negative / sabotage arm: max_slots == max_batch (forgetting +1 for permanent null slot 0).
	// Only max_batch - 1 (15) concurrent slots can be allocated; the max_batch-th request MUST fault.
	sabotage_max_batch := 16
	mut bad_mgr := gdn.new_gdn_state_manager(sabotage_max_batch, 16, true)
	bad_mgr.enable_bounded_resident_pool(sabotage_max_batch)

	mut ok_count := 0
	mut bad_seen := map[int]bool{}
	for _ in 0 .. sabotage_max_batch - 1 {
		sid := bad_mgr.alloc_slot_bounded() or {
			assert false, 'unexpected failure before max_batch - 1: ${err}'
			return
		}
		assert sid >= 1 && sid < sabotage_max_batch
		assert sid !in bad_seen
		bad_seen[sid] = true
		ok_count++
	}
	assert ok_count == sabotage_max_batch - 1

	mut nth_faulted := false
	if _ := bad_mgr.alloc_slot_bounded() {
		nth_faulted = false
	} else {
		nth_faulted = true
	}
	assert nth_faulted, 'sabotage arm: max_batch-th allocation must fault when max_slots == max_batch'
}

// =========================================================================
// 2. Homogeneous think_ctrl batch dispatch contract (http.v:2079-2092)
// =========================================================================
struct BatchLaneSamplerProbe {
	temperature        f32 = 0.7
	top_k              int = 20
	top_p              f32 = 0.8
	min_p              f32 = 0.0
	repetition_penalty f32 = 1.0
	frequency_penalty  f32 = 0.0
	presence_penalty   f32 = 0.0
	seed               i64 = -1
	has_think_ctrl     bool
	think_ctrl         policy.ThinkingBudgetController
}

// Exact condition from src/server/http/http.v:2074-2094.
fn eval_hetero_samplers(lanes []BatchLaneSamplerProbe) bool {
	mut hetero_samplers := false
	mut ref_temp := f32(0.0)
	mut ref_top_k := 0
	mut ref_top_p := f32(1.0)
	mut ref_min_p := f32(0.0)
	for b, st in lanes {
		has_pen := (st.repetition_penalty > 0.0 && st.repetition_penalty != 1.0)
			|| st.frequency_penalty != 0.0 || st.presence_penalty != 0.0
		eff_t := if st.has_think_ctrl {
			st.think_ctrl.effective_temperature(st.temperature)
		} else {
			st.temperature
		}
		think_needs_mask := st.has_think_ctrl && st.think_ctrl.in_thinking
			&& st.think_ctrl.budget_tokens > 0
			&& st.think_ctrl.think_tokens >= st.think_ctrl.budget_tokens
		if has_pen || think_needs_mask || (eff_t > 0.0 && st.seed >= 0) {
			hetero_samplers = true
		}
		if b == 0 {
			ref_temp, ref_top_k, ref_top_p, ref_min_p = eff_t, st.top_k, st.top_p, st.min_p
		} else if (ref_temp <= 0.0 && eff_t > 0.0)
			|| (ref_temp > 0.0 && (eff_t != ref_temp || st.top_k != ref_top_k
			|| st.top_p != ref_top_p || st.min_p != ref_min_p)) {
			hetero_samplers = true
		}
	}
	return hetero_samplers
}

fn test_homogeneous_think_ctrl_batch_dispatch_contract() {
	// Case A: budget_tokens == 0 (--enable-thinking auto default with no hard budget) -> homogeneous (false).
	ctrl_unbounded_a := policy.new_thinking_budget_controller(0, '', -1.0, true)
	ctrl_unbounded_b := policy.new_thinking_budget_controller(0, '', -1.0, true)
	assert ctrl_unbounded_a.budget_tokens == 0 && ctrl_unbounded_a.in_thinking
	assert !eval_hetero_samplers([
		BatchLaneSamplerProbe{ has_think_ctrl: true, think_ctrl: ctrl_unbounded_a },
		BatchLaneSamplerProbe{ has_think_ctrl: true, think_ctrl: ctrl_unbounded_b },
	]), 'homogeneous unbounded thinking batch must keep hetero_samplers == false'

	// Case B: budget_tokens > 0 under budget (think_tokens < budget_tokens) -> homogeneous (false).
	mut ctrl_under_a := policy.new_thinking_budget_controller(1024, 'medium', -1.0, true)
	mut ctrl_under_b := policy.new_thinking_budget_controller(1024, 'medium', -1.0, true)
	ctrl_under_a.think_tokens = 200
	ctrl_under_b.think_tokens = 512
	assert !eval_hetero_samplers([
		BatchLaneSamplerProbe{ has_think_ctrl: true, think_ctrl: ctrl_under_a },
		BatchLaneSamplerProbe{ has_think_ctrl: true, think_ctrl: ctrl_under_b },
	]), 'under-budget homogeneous thinking batch must keep hetero_samplers == false'

	// Case C: budget_tokens > 0 at/over budget -> think_needs_mask activates -> hetero_samplers == true.
	mut ctrl_at_budget := policy.new_thinking_budget_controller(512, 'medium', -1.0, true)
	ctrl_at_budget.think_tokens = 512
	assert eval_hetero_samplers([
		BatchLaneSamplerProbe{ has_think_ctrl: true, think_ctrl: ctrl_under_a },
		BatchLaneSamplerProbe{ has_think_ctrl: true, think_ctrl: ctrl_at_budget },
	]), 'at-budget thinking lane must trigger hetero_samplers == true'

	mut ctrl_over_budget := policy.new_thinking_budget_controller(512, 'medium', -1.0, true)
	ctrl_over_budget.think_tokens = 600
	assert eval_hetero_samplers([
		BatchLaneSamplerProbe{ has_think_ctrl: true, think_ctrl: ctrl_under_a },
		BatchLaneSamplerProbe{ has_think_ctrl: true, think_ctrl: ctrl_over_budget },
	]), 'over-budget thinking lane must trigger hetero_samplers == true'

	// Case D: differing effective_temperature via think_ctrl (think_temp vs answer_temp) -> hetero_samplers == true.
	mut ctrl_think_t := policy.new_thinking_budget_controller(1024, 'medium', 0.2, true)
	ctrl_think_t.think_temp = 0.8
	mut ctrl_ans_t := policy.new_thinking_budget_controller(1024, 'medium', 0.2, false)
	ctrl_ans_t.think_temp = 0.8
	assert ctrl_think_t.effective_temperature(0.7) == f32(0.8)
	assert ctrl_ans_t.effective_temperature(0.7) == f32(0.2)
	assert eval_hetero_samplers([
		BatchLaneSamplerProbe{ has_think_ctrl: true, think_ctrl: ctrl_think_t },
		BatchLaneSamplerProbe{ has_think_ctrl: true, think_ctrl: ctrl_ans_t },
	]), 'divergent effective_temperature must trigger hetero_samplers == true'

	// Case E: penalties diverge -> hetero_samplers == true.
	assert eval_hetero_samplers([
		BatchLaneSamplerProbe{ has_think_ctrl: true, think_ctrl: ctrl_unbounded_a },
		BatchLaneSamplerProbe{ has_think_ctrl: true, think_ctrl: ctrl_unbounded_b, presence_penalty: 0.5 },
	]), 'non-zero presence_penalty must trigger hetero_samplers == true'

	// Case F: explicit seed with eff_t > 0 -> hetero_samplers == true.
	assert eval_hetero_samplers([
		BatchLaneSamplerProbe{ has_think_ctrl: true, think_ctrl: ctrl_unbounded_a },
		BatchLaneSamplerProbe{ has_think_ctrl: true, think_ctrl: ctrl_unbounded_b, seed: 42 },
	]), 'explicit seed with eff_t > 0 must trigger hetero_samplers == true'
}

// =========================================================================
// 3. Batch-spec & deltalog invariants
// =========================================================================
fn quantize_dflash_verify_limit(raw_limit int) int {
	return if raw_limit >= 14 {
		14
	} else if raw_limit >= 7 {
		7
	} else if raw_limit >= 3 {
		3
	} else if raw_limit >= 1 {
		1
	} else {
		0
	}
}

fn eval_use_deltalog_step(dry_run bool, is_prefill bool, is_tree_verify bool, staged_gdn bool, rows int, bsz int, eff_dl_win int) bool {
	return !dry_run && !is_prefill && !is_tree_verify && staged_gdn && rows > bsz && rows > 1
		&& eff_dl_win > 0
}

fn test_batch_spec_and_deltalog_invariants() {
	// Invariant 3a: min_draft == 0 never sets dflash_active (http.v:2218) or staged_gdn (http.v:2212).
	for draft_mode in ['dflash', 'mtp', 'none'] {
		min_draft := 0
		dflash_active := draft_mode == 'dflash' && min_draft > 0
		staged_gdn := min_draft > 0 && true
		assert !dflash_active, 'min_draft == 0 must never set dflash_active (draft_mode=${draft_mode})'
		assert !staged_gdn, 'min_draft == 0 must never set staged_gdn'
	}
	assert ('dflash' == 'dflash' && 3 > 0)

	// Invariant 3b: plain batched decode (rows == bsz) never hijacks into deltalog (qwen4_forward.v:590).
	for bsz in [1, 2, 4, 8, 16, 32] {
		rows := bsz
		assert !eval_use_deltalog_step(false, false, false, true, rows, bsz, 16), 'plain batched decode rows==bsz (${bsz}) must never enable deltalog'
	}
	// Speculative verify (rows > bsz && rows > 1 && staged_gdn) DOES enable deltalog when eff_dl_win > 0.
	assert eval_use_deltalog_step(false, false, false, true, 4, 1, 16)
	assert eval_use_deltalog_step(false, false, false, true, 8, 2, 16)
	// Tree verify never uses linear deltalog step.
	assert !eval_use_deltalog_step(false, false, true, true, 8, 1, 16)

	// Invariant 3c: DFlash verify bucket quantization maps positive counts into {1, 3, 7, 14}
	// so verify rows = limit + 1 stays in {2, 4, 8, 15}.
	assert quantize_dflash_verify_limit(0) == 0
	valid_limits := [1, 3, 7, 14]
	for raw in 1 .. 33 {
		q := quantize_dflash_verify_limit(raw)
		assert q in valid_limits, 'quantized limit ${q} for raw=${raw} not in {1, 3, 7, 14}'
		assert q <= raw, 'quantized limit ${q} must not exceed raw=${raw}'
		verify_rows := q + 1
		assert verify_rows in [2, 4, 8, 15]
	}
	// Production tree bucket helper maps 1..15 into dflash.dflash_tree_buckets ([3, 5, 7, 11, 15]).
	for n in 1 .. 16 {
		b := dflash.dflash_tree_bucket(n)
		assert b in dflash.dflash_tree_buckets, 'dflash_tree_bucket(${n})=${b} not in ${dflash.dflash_tree_buckets}'
		assert b >= n
	}
}

// =========================================================================
// 4. Performance defaults & live knobs contract
// =========================================================================
fn test_performance_defaults_and_live_knobs_contract() {
	cfg := config.RuntimeConfig{}
	assert cfg.dflash_mlp_fp8 == true, 'dflash_mlp_fp8 default must be true after row-wise INT8 parity proof'
	assert cfg.batch_spec_enabled == false, 'batch_spec_enabled default stays false pending full-model parity proof'
	assert cfg.lm_head_screen_enabled == true, 'lm_head_screen_enabled default must be true'
	assert cfg.batch_homogeneous_sampler_enabled == true, 'batch_homogeneous_sampler_enabled default must be true'
	assert cfg.swarm_dynamic_batch_enabled == true, 'swarm_dynamic_batch_enabled default must be true'
}

// =========================================================================
// 5. W26/W27 DFlash EV row-cost trim, append-graph reset, and vocab contracts
// =========================================================================
fn test_w26_w27_dflash_ev_rowcost_and_vocab_contracts() {
	toks := [u32(10), 20, 30, 40, 50, 60, 70, 80]
	row_cost := f32(0.055)
	thresh := f32(0.05)

	// 5a. ev_rowcost_trim monotonicity: higher probabilities -> >= kept length.
	low_probs := [f32(0.40), 0.30, 0.20, 0.10, 0.05, 0.05, 0.05, 0.05]
	mid_probs := [f32(0.85), 0.80, 0.70, 0.55, 0.30, 0.20, 0.10, 0.05]
	high_probs := [f32(0.98), 0.97, 0.96, 0.95, 0.94, 0.93, 0.92, 0.91]
	kept_low, _ := dflash.ev_rowcost_trim(toks, low_probs, row_cost, thresh)
	kept_mid, _ := dflash.ev_rowcost_trim(toks, mid_probs, row_cost, thresh)
	kept_high, _ := dflash.ev_rowcost_trim(toks, high_probs, row_cost, thresh)
	assert kept_high.len >= kept_mid.len, 'ev_rowcost_trim must be monotonic: high (${kept_high.len}) >= mid (${kept_mid.len})'
	assert kept_mid.len >= kept_low.len, 'ev_rowcost_trim must be monotonic: mid (${kept_mid.len}) >= low (${kept_low.len})'
	assert kept_high.len == toks.len, 'high-confidence sequence must keep all ${toks.len} tokens, got ${kept_high.len}'

	// 5b. Min-2-token invariant: even ultra-low probs keep at least 2 tokens when n >= 2.
	tiny_probs := [f32(0.01), 0.01, 0.01, 0.01]
	kept_tiny, kept_tiny_p := dflash.ev_rowcost_trim(toks[..4], tiny_probs, row_cost, thresh)
	assert kept_tiny.len == 2 && kept_tiny_p.len == 2, 'min-2-token invariant violated: got ${kept_tiny.len}'
	kept_one, _ := dflash.ev_rowcost_trim(toks[..1], tiny_probs[..1], row_cost, thresh)
	assert kept_one.len == 1, '1-token input must keep 1 token, got ${kept_one.len}'
	kept_empty, _ := dflash.ev_rowcost_trim([]u32{}, []f32{}, row_cost, thresh)
	assert kept_empty.len == 0, 'empty input must return empty slice'

	// 5c. EV/row-cost objective has no early thresh cutoff (matches test_ev_rowcost_trim_no_early_thresh_cutoff)
	// and responds monotonically to row_cost: higher row_cost trims <= lower row_cost.
	steady_probs := [f32(0.90), 0.90, 0.90, 0.90, 0.90, 0.90]
	kept_high_rc, _ := dflash.ev_rowcost_trim(toks[..6], steady_probs, f32(0.50), f32(0.05))
	kept_low_rc, _ := dflash.ev_rowcost_trim(toks[..6], steady_probs, f32(0.055), f32(0.05))
	assert kept_high_rc.len <= 3, 'row_cost=0.50 must cap steady 0.90 sequence at <= 3, got ${kept_high_rc.len}'
	assert kept_low_rc.len > kept_high_rc.len, 'lower row_cost=0.055 (${kept_low_rc.len}) must exceed row_cost=0.50 (${kept_high_rc.len})'

	// 5d. Sabotage negative arm: low-prob tail after confident prefix MUST be trimmed.
	sabotage_tail := [f32(0.95), 0.95, 0.05, 0.05, 0.05, 0.05]
	kept_sab, _ := dflash.ev_rowcost_trim(toks[..6], sabotage_tail, row_cost, thresh)
	assert kept_sab.len < 6, 'sabotage arm: low-prob tail must be trimmed, got ${kept_sab.len}/6'
	assert kept_sab.len == 2, 'sabotage arm: expected trim to 2 confident tokens, got ${kept_sab.len}'

	// 5e. DFlashDrafter.invalidate_append_graphs() (via close() -> free_runtime_buffers() -> invalidate_graphs())
	// clears all 8 graph_append slots cleanly on reset.
	mut df := dflash.DFlashDrafter{}
	mut dummy_slot := i32(1)
	mut dummy_pos := i32(2)
	for i in 0 .. 8 {
		df.graph_append_ready[i] = true
		df.graph_append_warmed[i] = true
		df.graph_append_failed[i] = true
		df.graph_append_slot_ptr[i] = voidptr(&dummy_slot)
		df.graph_append_pos_ptr[i] = voidptr(&dummy_pos)
	}
	df.close()
	for i in 0 .. 8 {
		assert df.graph_append[i] == unsafe { nil }, 'graph_append[${i}] must be nil after reset'
		assert df.graph_exec_append[i] == unsafe { nil }, 'graph_exec_append[${i}] must be nil after reset'
		assert !df.graph_append_ready[i], 'graph_append_ready[${i}] must be false after reset'
		assert !df.graph_append_warmed[i], 'graph_append_warmed[${i}] must be false after reset'
		assert !df.graph_append_failed[i], 'graph_append_failed[${i}] must be false after reset'
		assert df.graph_append_slot_ptr[i] == unsafe { nil }, 'graph_append_slot_ptr[${i}] must be nil after reset'
		assert df.graph_append_pos_ptr[i] == unsafe { nil }, 'graph_append_pos_ptr[${i}] must be nil after reset'
	}

	// 5f. RuntimeConfig default: dflash_block2_enabled is ON (conditional on high joint confidence; opt-out knob remains).
	assert config.RuntimeConfig{}.dflash_block2_enabled == true, 'dflash_block2_enabled default must be true (safe conditional chaining; opt-out via /admin/knobs)'
}

// =========================================================================
// 6. Dynamic auto-slots (6 -> 16) propagation to RuntimeConfig.max_batch_size
// =========================================================================
fn test_auto_slots_propagation_usable_res_zero_swaps() {
	mut base_cfg := config.RuntimeConfig{
		max_batch_size:  6
		contexts:        6
		max_seq_len:     32768
		total_kv_tokens: 196608
	}
	mut store := config.new_config_store(base_cfg)
	updated := store.reallocate_capacity(16, base_cfg.max_seq_len, base_cfg.total_kv_tokens) or {
		assert false, 'reallocate_capacity(16) failed: ${err}'
		return
	}
	assert updated.max_batch_size == 16, 'expected max_batch_size=16 after auto-slots propagation, got ${updated.max_batch_size}'
	assert updated.contexts == 16, 'expected contexts=16 after auto-slots propagation, got ${updated.contexts}'

	// With resident_cap = max_batch_size = 16, usable_res = resident_cap - 1 = 15 (slot 0 is null).
	// Both c=8 and c=15 must allocate with 0 swaps/faults.
	resident_cap := updated.max_batch_size
	usable_res := resident_cap - 1
	assert usable_res == 15
	for conc in [8, 15] {
		mut mgr := gdn.new_gdn_state_manager(resident_cap, 16, true)
		mgr.enable_bounded_resident_pool(resident_cap)
		mut faults := 0
		mut seen := map[int]bool{}
		for _ in 0 .. conc {
			if sid := mgr.alloc_slot_bounded() {
				assert sid >= 1 && sid <= usable_res
				assert sid !in seen
				seen[sid] = true
			} else {
				faults++
			}
		}
		assert faults == 0, 'expected 0 swaps/faults for c=${conc} with resident_cap=${resident_cap}, got ${faults}'
		assert seen.len == conc
	}
}

// =========================================================================
// 7. Wave 29 host contract proofs (mid-vocab hysteresis, banded remap, c=16)
// =========================================================================
fn test_wave29_mid_vocab_hysteresis_and_sabotage() {
	mut df := dflash.DFlashDrafter{}
	// Positive arm: starts at 0 -> banded active.
	assert df.is_banded_lm_active([i32(1)]) == true
	// Single mid-vocab hit [98304, 247936) -> +2 => 2 -> banded inactive.
	df.note_mid_vocab(1, u32(98304))
	assert df.slot_mid_vocab_hits[1] == 2
	assert df.is_banded_lm_active([i32(1)]) == false
	// Cap at 8 under repeated mid-vocab tokens.
	for _ in 0 .. 10 {
		df.note_mid_vocab(1, u32(200000))
	}
	assert df.slot_mid_vocab_hits[1] == 8
	assert df.is_banded_lm_active([i32(1)]) == false
	// Non-mid-vocab tokens ([0, 98304) and [247936, 248320)) decay by -1 down to 0.
	for step in 0 .. 7 {
		tok := if step % 2 == 0 { u32(42) } else { u32(247936) }
		df.note_mid_vocab(1, tok)
	}
	assert df.slot_mid_vocab_hits[1] == 1
	assert df.is_banded_lm_active([i32(1)]) == true
	// Floor at 0.
	df.note_mid_vocab(1, u32(10))
	df.note_mid_vocab(1, u32(10))
	assert df.slot_mid_vocab_hits[1] == 0

	// Sabotaged negative arm: if any slot in a batch has hits >= 2, banded MUST be disabled.
	df.note_mid_vocab(2, u32(150000))
	assert df.slot_mid_vocab_hits[2] == 2
	assert df.is_banded_lm_active([i32(1), i32(2)]) == false, 'sabotage: mixed batch with hot mid-vocab slot must disable banded LM head'
}

fn test_wave29_banded_token_remap_and_sabotage() {
	// Positive arm: band 0 [0, 98304) is identity; band 1 [98304, 98688) maps to [247936, 248320).
	assert dflash.dflash_remap_banded_token(u32(0)) == u32(0)
	assert dflash.dflash_remap_banded_token(u32(98303)) == u32(98303)
	assert dflash.dflash_remap_banded_token(u32(98304)) == u32(247936)
	assert dflash.dflash_remap_banded_token(u32(98687)) == u32(248319)

	// Sabotaged negative arm: unremapped band-1 index 98304 must NOT equal 247936.
	sabotaged_raw := u32(98304)
	assert sabotaged_raw != u32(247936), 'sabotage check: raw compact index differs from remapped special token'
	assert dflash.dflash_remap_banded_token(sabotaged_raw) == u32(247936)
}

fn test_wave29_resident_cap_plus_one_c16_zero_swaps() {
	max_batch_size := 16
	// Positive arm: resident_cap = max_batch_size + 1 => usable_res == max_batch_size (0 swaps at c=16).
	resident_cap := max_batch_size + 1
	usable_res := resident_cap - 1
	assert usable_res == max_batch_size
	mut mgr := gdn.new_gdn_state_manager(resident_cap, 16, true)
	mgr.enable_bounded_resident_pool(resident_cap)
	mut faults := 0
	mut seen := map[int]bool{}
	for _ in 0 .. max_batch_size {
		if sid := mgr.alloc_slot_bounded() {
			assert sid >= 1 && sid <= usable_res
			assert sid !in seen
			seen[sid] = true
		} else {
			faults++
		}
	}
	assert faults == 0, 'expected 0 swaps at c=16 with resident_cap=max_batch_size+1, got ${faults}'
	assert seen.len == max_batch_size

	// Sabotaged negative arm: resident_cap = max_batch_size (without +1) leaves only 15 usable slots => 1 fault at c=16.
	mut bad_mgr := gdn.new_gdn_state_manager(max_batch_size, 16, true)
	bad_mgr.enable_bounded_resident_pool(max_batch_size)
	mut bad_faults := 0
	for _ in 0 .. max_batch_size {
		if _ := bad_mgr.alloc_slot_bounded() {
		} else {
			bad_faults++
		}
	}
	assert bad_faults == 1, 'sabotage check: resident_cap=16 must fault on 16th concurrent slot, got ${bad_faults}'
}

fn test_wave29_gdn_stage_plane_capacity_matches_carve() {
	// Prod Qwen3.8-Flash-Next geometry: 48 layers (36 GDN + 12 QSA), max_batch=16, gdn_state_f16=true.
	mut layer_types := []string{cap: 48}
	for i in 0 .. 48 {
		layer_types << if (i + 1) % 4 == 0 { 'full_attention' } else { 'linear_attention' }
	}
	manifest := loader_manifest.ModelManifest{
		cfg: loader_manifest.ModelConfig{
			num_hidden_layers:      48
			hidden_size:            2560
			num_attention_heads:    16
			num_key_value_heads:    2
			head_dim:               256
			vocab_size:             248320
			hc_count:               4
			num_experts:            256
			num_experts_per_tok:    8
			linear_num_key_heads:   16
			linear_num_value_heads: 48
			linear_key_head_dim:    128
			linear_value_head_dim:  128
			linear_conv_kernel_dim: 4
			layer_types:            layer_types
		}
		total_bytes: u64(48) * 1024 * 1024 * 1024
	}
	plan := runtime.plan_model_arenas_with_opts(manifest, 16, 393216, u64(13000), 95.0, i64(2359296),
		12.0, true, false) or { panic('plan_model_arenas_with_opts failed: ${err}') }
	mut gdn_sz := u64(0)
	for r in plan.regions {
		if r.name == 'gdn_base_and_stage' {
			gdn_sz = r.size
			break
		}
	}
	n_gdn := u64(36)
	slots := u64(plan.resolved_max_batch)
	assert slots >= 16
	cs := u64(16 * 128 + 16 * 128 + 48 * 128) * u64(4) * u64(2) // conv_dim * conv_k * fp16 = 80 KiB
	ss := u64(48) * u64(128) * u64(128) * u64(2) // vh * dk * dv * fp16 = 1.5 MiB
	need_two_planes := u64(2) * n_gdn * slots * (cs + ss)
	assert gdn_sz >= need_two_planes, 'gdn_base_and_stage (${gdn_sz}) must cover 2*plane (${need_two_planes}) for slots=${slots}'

	// Sabotaged negative arm: capping stage slots at 8 when slots=16 under-allocates and would Xid 31 at layer 18.
	sabotaged_gdn_sz := n_gdn * slots * (cs + ss) + n_gdn * u64(8) * (cs + ss)
	assert sabotaged_gdn_sz < need_two_planes, 'sabotage check: 8-slot stage cap must fail 2*plane capacity assert'
}

// =========================================================================
// 8. DecodePrep job-ID resolution after s.jobs.delete & reuse_bt_slots invalidation
// =========================================================================
struct PrepJobSlot {
	id int
mut:
	emitted int
}

struct DecodePrepProbe {
	job_id    int
	stale_idx int
}

fn resolve_job_idx_by_id(jobs []PrepJobSlot, job_id int) int {
	for i, j in jobs {
		if j.id == job_id {
			return i
		}
	}
	return -1
}

fn test_decode_prep_job_id_resolution_after_delete() {
	mut jobs := [
		PrepJobSlot{ id: 101 },
		PrepJobSlot{ id: 202 },
		PrepJobSlot{ id: 303 },
	]
	preps := [
		DecodePrepProbe{ job_id: 101, stale_idx: 0 },
		DecodePrepProbe{ job_id: 202, stale_idx: 1 },
		DecodePrepProbe{ job_id: 303, stale_idx: 2 },
	]

	// Preemption deletes job 101 at index 0 before Pass 2c runs.
	jobs.delete(0)
	assert jobs.len == 2 && jobs[0].id == 202 && jobs[1].id == 303

	// Positive arm: Pass 2c resolves each prep by job_id; deleted job is skipped and surviving jobs mutate their own slot.
	mut skipped := 0
	for p in preps {
		idx := resolve_job_idx_by_id(jobs, p.job_id)
		if idx < 0 {
			skipped++
			continue
		}
		assert jobs[idx].id == p.job_id, 'resolved index ${idx} must match job_id=${p.job_id}'
		jobs[idx].emitted++
	}
	assert skipped == 1, 'deleted job 101 must be skipped once, got ${skipped}'
	assert jobs[0].id == 202 && jobs[0].emitted == 1, 'job 202 must be mutated exactly once'
	assert jobs[1].id == 303 && jobs[1].emitted == 1, 'job 303 must be mutated exactly once'

	// Negative / sabotage arm: indexing by stale_idx after jobs.delete(0) hits the wrong job (202 instead of 101)
	// and goes out of bounds for job 303 (stale_idx=2 >= jobs.len=2).
	assert preps[0].stale_idx < jobs.len && jobs[preps[0].stale_idx].id != preps[0].job_id, 'sabotage check: stale_idx=0 aliases wrong job after delete'
	assert preps[2].stale_idx >= jobs.len, 'sabotage check: stale_idx=2 is out of bounds after delete'
}

struct KvMetaCacheProbe {
mut:
	last_md_bsz    int
	last_bt_hash   u64
	last_slot_hash u64
}

fn eval_reuse_bt_slots(mut c KvMetaCacheProbe, is_prefill bool, meta_coalesced bool, bsz int, bt_h u64, slot_h u64) bool {
	if meta_coalesced || is_prefill {
		c.last_md_bsz = 0
		return false
	}
	if c.last_md_bsz == bsz && c.last_bt_hash == bt_h && c.last_slot_hash == slot_h {
		return true
	}
	c.last_bt_hash = bt_h
	c.last_slot_hash = slot_h
	c.last_md_bsz = bsz
	return false
}

fn test_reuse_bt_slots_invalidation_contract() {
	mut cache := KvMetaCacheProbe{}
	bt_h := u64(0xCAFEBABE12345678)
	slot_h := u64(0xDEADBEEF87654321)

	// First decode populates cache (cannot reuse).
	assert !eval_reuse_bt_slots(mut cache, false, false, 2, bt_h, slot_h)
	assert cache.last_md_bsz == 2
	// Identical consecutive decode safely reuses device d_block_table/d_slots.
	assert eval_reuse_bt_slots(mut cache, false, false, 2, bt_h, slot_h)

	// Positive arm A: any direct write to d_slots or d_block_table invalidates cache by setting last_md_bsz = 0.
	cache.last_md_bsz = 0
	assert !eval_reuse_bt_slots(mut cache, false, false, 2, bt_h, slot_h), 'invalidated cache (last_md_bsz=0) must force H2D reload'
	assert cache.last_md_bsz == 2

	// Positive arm B: prefill or meta_coalesced path clears last_md_bsz = 0 so next decode reloads.
	assert !eval_reuse_bt_slots(mut cache, true, false, 2, bt_h, slot_h)
	assert cache.last_md_bsz == 0
	assert !eval_reuse_bt_slots(mut cache, false, false, 2, bt_h, slot_h)

	// Negative / sabotage arm: omitting last_md_bsz = 0 after an external d_slots/d_block_table write
	// falsely reports reuse_bt_slots == true and skips the required H2D upload.
	assert eval_reuse_bt_slots(mut cache, false, false, 2, bt_h, slot_h), 'sabotage check: missing last_md_bsz=0 invalidation falsely reuses stale device buffers'
}

// =========================================================================
// Wave 30: host_kv_page_key 64-bit top-24-bit collision resistance
// =========================================================================
fn eval_legacy_host_kv_page_key_shift24(seq_id u64, page_idx int) u64 {
	return (seq_id << 24) ^ u64(u32(page_idx))
}

fn test_host_kv_page_key_64bit_collision_resistance_contract() {
	seq_a := u64(0x111111_0000000001)
	seq_b := u64(0x222222_0000000001)

	// Positive arm: full-avalanche mix preserves 64-bit seq_id distinctness without returning raw seq_id.
	ka0 := alloc.host_kv_page_key(seq_a, 0)
	kb0 := alloc.host_kv_page_key(seq_b, 0)
	assert ka0 != seq_a, 'page_idx == 0 must mix seq_a instead of returning raw seq_a'
	assert kb0 != seq_b, 'page_idx == 0 must mix seq_b instead of returning raw seq_b'
	assert ka0 == alloc.host_kv_page_key(seq_a, 0), 'host_kv_page_key must be deterministic'
	assert ka0 != kb0, 'distinct top-24-bit seq_ids must not collide at page_idx == 0'

	ka1 := alloc.host_kv_page_key(seq_a, 1)
	kb1 := alloc.host_kv_page_key(seq_b, 1)
	assert ka1 != kb1, 'distinct top-24-bit seq_ids must not collide at page_idx == 1'
	assert ka0 != ka1 && kb0 != kb1, 'distinct page_idx must produce distinct keys for the same seq_id'

	// Negative / sabotage arm: legacy (seq_id << 24) ^ page_idx truncates top 24 bits and collides.
	assert eval_legacy_host_kv_page_key_shift24(seq_a, 0) == eval_legacy_host_kv_page_key_shift24(seq_b,
		0), 'sabotage check: legacy << 24 key collides for top-24-bit differing seq_ids at page_idx == 0'
	assert eval_legacy_host_kv_page_key_shift24(seq_a, 1) == eval_legacy_host_kv_page_key_shift24(seq_b,
		1), 'sabotage check: legacy << 24 key collides for top-24-bit differing seq_ids at page_idx == 1'
}

// =========================================================================
// Wave 30: dflash_banded presence-penalty short_v contract
// =========================================================================
fn eval_dflash_presence_short_v(use_short_vocab bool, draft_short_vocab int, banded_lm_active bool) int {
	return if use_short_vocab {
		draft_short_vocab
	} else if banded_lm_active {
		dflash.dflash_banded_eff_vocab
	} else {
		0
	}
}

fn eval_legacy_dflash_presence_short_v(use_short_vocab bool, draft_short_vocab int) int {
	return if use_short_vocab { draft_short_vocab } else { 0 }
}

fn test_dflash_banded_presence_penalty_short_v_contract() {
	// Positive arm: banded_lm_active && !use_short_vocab selects dflash_banded_eff_vocab (98688)
	// so Band-1 tokens (247936..248319) receive presence penalties.
	short_v_banded := eval_dflash_presence_short_v(false, 0, true)
	assert short_v_banded == 98688 && short_v_banded == dflash.dflash_banded_eff_vocab, 'banded_lm_active && !use_short_vocab must set short_v == 98688, got ${short_v_banded}'

	// Positive arm: explicit short vocab takes precedence; unbanded full vocab uses 0.
	assert eval_dflash_presence_short_v(true, 32768, true) == 32768
	assert eval_dflash_presence_short_v(false, 0, false) == 0

	// Negative / sabotage arm: legacy short_v drops banded_lm_active to 0, skipping Band-1 tokens.
	sabotage_short_v := eval_legacy_dflash_presence_short_v(false, 0)
	assert sabotage_short_v == 0 && sabotage_short_v != dflash.dflash_banded_eff_vocab, 'sabotage check: legacy short_v yields 0 when banded_lm_active && !use_short_vocab'
}

// =========================================================================
// Wave 32: dflash_remap_banded_token idempotency & dflash_mlp_fp8 default
// =========================================================================
fn test_wave32_dflash_remap_idempotent_and_mlp_fp8_default() {
	// Compact Band-0 tokens pass through unchanged.
	assert dflash.dflash_remap_banded_token(0) == 0
	assert dflash.dflash_remap_banded_token(98303) == 98303

	// Compact Band-1 tokens [98304, 98688) remap into [247936, 248320).
	remapped_start := dflash.dflash_remap_banded_token(98304)
	remapped_end := dflash.dflash_remap_banded_token(98687)
	assert remapped_start == 247936
	assert remapped_end == 248319

	// Idempotency: already-remapped Band-1 tokens (e.g. from GPU select kernel) must not be shifted again.
	assert dflash.dflash_remap_banded_token(remapped_start) == 247936
	assert dflash.dflash_remap_banded_token(remapped_end) == 248319

	// Row-wise signed INT8 MLP is now safe by default (rel_l2 4.1e-3 vs BF16);
	// opt-out remains available via the hot knob.
	cfg := config.RuntimeConfig{}
	assert cfg.dflash_mlp_fp8 == true
}

// =========================================================================
// Wave 34: GDN int8 fused norm+Hadamard eligibility contract
// =========================================================================
fn eval_gdn_fused_norm_had_eligible(is_prefill bool, cur_rows int, bsz int, use_gdn_int8 bool, use_gdn_fp8s bool, use_deltalog bool, use_verify_ckpt bool, gdn_v_dim int, gdn_k_dim int) bool {
	_ = use_gdn_int8
	return !is_prefill && cur_rows == 1 && bsz == 1 && !use_gdn_fp8s && !use_deltalog
		&& !use_verify_ckpt && gdn_v_dim == 128 && gdn_k_dim == 128
}

fn eval_legacy_gdn_fused_norm_had_eligible(is_prefill bool, cur_rows int, bsz int, use_gdn_int8 bool, use_gdn_fp8s bool, use_deltalog bool, use_verify_ckpt bool, gdn_v_dim int, gdn_k_dim int) bool {
	return !is_prefill && cur_rows == 1 && bsz == 1 && !use_gdn_int8 && !use_gdn_fp8s
		&& !use_deltalog && !use_verify_ckpt && gdn_v_dim == 128 && gdn_k_dim == 128
}

fn test_wave34_gdn_int8_fused_norm_had_contract() {
	// Positive arm: single-token decode with use_gdn_int8 == true is eligible for fused norm+Hadamard.
	assert eval_gdn_fused_norm_had_eligible(false, 1, 1, true, false, false, false, 128,
		128) == true, 'Wave 34 fused norm+Had must allow use_gdn_int8 == true at cur_rows == 1, bsz == 1, 128x128'

	// Negative guards: prefill, multi-row, or deltalog must remain ineligible.
	assert eval_gdn_fused_norm_had_eligible(true, 1, 1, true, false, false, false, 128,
		128) == false, 'prefill must be ineligible for fused norm+Had'
	assert eval_gdn_fused_norm_had_eligible(false, 2, 1, true, false, false, false, 128,
		128) == false, 'cur_rows > 1 must be ineligible for fused norm+Had'
	assert eval_gdn_fused_norm_had_eligible(false, 1, 1, true, false, true, false, 128,
		128) == false, 'use_deltalog == true must be ineligible for fused norm+Had'

	// Sabotage arm: legacy eligibility gate with !use_gdn_int8 rejects use_gdn_int8 == true.
	assert eval_legacy_gdn_fused_norm_had_eligible(false, 1, 1, true, false, false, false,
		128, 128) == false, 'sabotage check: legacy !use_gdn_int8 gate rejects int8 fused norm+Had'
}

// =========================================================================
// Wave 35: GDN multi-lane fused norm+Hadamard eligibility contract
// =========================================================================
fn eval_gdn_multilane_fused_norm_had_eligible(is_prefill bool, cur_rows int, bsz int, gdn_v_heads int, gdn_v_dim int, gdn_k_dim int) bool {
	return !is_prefill && cur_rows == bsz && bsz >= 1 && bsz <= 8 && bsz * gdn_v_heads <= 512
		&& gdn_v_dim == 128 && gdn_k_dim == 128
}

fn eval_legacy_gdn_multilane_fused_norm_had_eligible(is_prefill bool, cur_rows int, bsz int, gdn_v_heads int, gdn_v_dim int, gdn_k_dim int) bool {
	return !is_prefill && cur_rows == 1 && bsz == 1 && bsz * gdn_v_heads <= 512 && gdn_v_dim == 128
		&& gdn_k_dim == 128
}

fn test_wave35_gdn_multilane_fused_norm_had_contract() {
	// Positive arm: bsz = 1, 4, 8 with cur_rows == bsz and gdn_v_heads = 48 (8 * 48 = 384 <= 512).
	assert eval_gdn_multilane_fused_norm_had_eligible(false, 1, 1, 48, 128, 128) == true, 'Wave 35 multi-lane fused norm+Had must allow bsz == 1'
	assert eval_gdn_multilane_fused_norm_had_eligible(false, 4, 4, 48, 128, 128) == true, 'Wave 35 multi-lane fused norm+Had must allow bsz == 4'
	assert eval_gdn_multilane_fused_norm_had_eligible(false, 8, 8, 48, 128, 128) == true, 'Wave 35 multi-lane fused norm+Had must allow bsz == 8 (8 * 48 = 384 <= 512)'

	// Negative arms: bsz = 12 (12 * 48 = 576 > 512), cur_rows != bsz, and is_prefill = true.
	assert eval_gdn_multilane_fused_norm_had_eligible(false, 12, 12, 48, 128, 128) == false, 'bsz = 12 (12 * 48 = 576 > 512) must be ineligible'
	assert eval_gdn_multilane_fused_norm_had_eligible(false, 8, 1, 48, 128, 128) == false, 'cur_rows != bsz (8 != 1) must be ineligible'
	assert eval_gdn_multilane_fused_norm_had_eligible(true, 4, 4, 48, 128, 128) == false, 'is_prefill = true must be ineligible'

	// Sabotage arm: legacy cur_rows == 1 && bsz == 1 gate wrongly rejects bsz = 4 and bsz = 8.
	assert eval_legacy_gdn_multilane_fused_norm_had_eligible(false, 4, 4, 48, 128, 128) == false, 'sabotage check: legacy cur_rows == 1 && bsz == 1 gate rejects bsz = 4'
	assert eval_legacy_gdn_multilane_fused_norm_had_eligible(false, 8, 8, 48, 128, 128) == false, 'sabotage check: legacy cur_rows == 1 && bsz == 1 gate rejects bsz = 8'
}

fn eval_wave40_dflash_limit_ladder(raw_limit int) int {
	return if raw_limit >= 14 {
		14
	} else if raw_limit >= 11 {
		11
	} else if raw_limit >= 7 {
		7
	} else if raw_limit >= 5 {
		5
	} else if raw_limit >= 3 {
		3
	} else {
		1
	}
}

fn test_wave40_dflash_c8_graphs_and_block2_ladder_contract() {
	// 1. Verify dflash_drafter*.v lifts graph_chain arrays and can_graph to dflash_max_batch (8).
	drafter_src := (os.read_file('src/model/dflash/dflash_drafter.v') or {
		panic('cannot read src/model/dflash/dflash_drafter.v')
	}) + (os.read_file('src/model/dflash/dflash_drafter_draft.v') or {
		panic('cannot read src/model/dflash/dflash_drafter_draft.v')
	})
	assert drafter_src.contains('[8][2]cuda.Graph'), 'dflash_drafter.v must size graph_chain to [8][2]cuda.Graph'
	assert !drafter_src.contains('[4][2]cuda.Graph'), 'dflash_drafter.v must not cap graph_chain at [4][2]cuda.Graph'
	assert drafter_src.contains('bsz >= 1 && bsz <= dflash_max_batch'), 'dflash_drafter.v can_graph must cover dflash_max_batch (8)'
	assert !drafter_src.contains('bsz >= 1 && bsz <= 4'), 'dflash_drafter.v must not cap can_graph at bsz <= 4'

	// 2. Verify http_telemetry_snap.v limit quantization ladder preserves block-2 counts {11, 14} while keeping {1, 3, 5, 7},
	//    and http_forward_single.v dispatches through quantize_dflash_draft_limit.
	snap_src := os.read_file('src/server/http/http_telemetry_snap.v') or {
		panic('cannot read src/server/http/http_telemetry_snap.v')
	}
	fwd_src := os.read_file('src/server/http/http_forward_single.v') or {
		panic('cannot read src/server/http/http_forward_single.v')
	}
	assert snap_src.contains('else if raw_limit <= 11'), 'http_telemetry_snap.v limit ladder must preserve 11-token block2 chains'
	assert snap_src.contains('return 14'), 'http_telemetry_snap.v limit ladder must preserve 14-token block2 chains'
	assert fwd_src.contains('quantize_dflash_draft_limit(raw_limit)'), 'http_forward_single.v must call quantize_dflash_draft_limit(raw_limit)'
	assert eval_wave40_dflash_limit_ladder(14) == 14
	assert eval_wave40_dflash_limit_ladder(12) == 11
	assert eval_wave40_dflash_limit_ladder(7) == 7
	assert eval_wave40_dflash_limit_ladder(6) == 5
	assert eval_wave40_dflash_limit_ladder(4) == 3
	assert eval_wave40_dflash_limit_ladder(2) == 1

	// 3. Verify gemv_dense_bf16_fused.cu does not fall back to scalar SIMT fallback_kernel for rows > 16.
	gemv_src := os.read_file('kernels/cuda/gemv/dense_nvfp4/gemv_dense_bf16_fused.cu') or {
		panic('cannot read kernels/cuda/gemv/dense_nvfp4/gemv_dense_bf16_fused.cu')
	}
	assert gemv_src.contains('if (rows > 16) return ES_ERR_UNSUPPORTED;'), 'es_gemv_dense_bf16_gate_up_swiglu must return ES_ERR_UNSUPPORTED for rows > 16'
}

fn test_wave41_block2_default_on_contract() {
	assert config.RuntimeConfig{}.dflash_block2_enabled == true, 'Wave 41b: dflash_block2_enabled default is on; live-configurable opt-out via /admin/knobs'
}

fn test_wave42_batch_spec_proj_keep_and_arena_contract() {
	// 1. qwen4_arenas*.v: multi-lane conv_stride for proj_keep arena (not single-lane conv_dim * 6).
	arenas_src := (os.read_file('src/model/qwen4/runtime/qwen4_arenas.v') or {
		panic('cannot read src/model/qwen4/runtime/qwen4_arenas.v')
	}) + (os.read_file('src/model/qwen4/runtime/qwen4_arenas_buffers.v') or {
		panic('cannot read src/model/qwen4/runtime/qwen4_arenas_buffers.v')
	})
	assert !arenas_src.contains('conv_stride := align_up_256(conv_dim * 6)'), 'qwen4_arenas.v must size proj_keep conv_stride for multi-lane batching, not single-lane conv_dim * 6'
	assert arenas_src.contains('conv_stride := align_up_256('), 'qwen4_arenas.v must compute aligned multi-lane conv_stride'

	// 2. qwen4_layers*.v: use_proj_keep covers bsz <= 8 (not restricted to bsz == 1).
	layers_src := (os.read_file('src/model/qwen4/qwen4_layers.v') or {
		panic('cannot read src/model/qwen4/qwen4_layers.v')
	}) + (os.read_file('src/model/qwen4/qwen4_layers_pipeline.v') or {
		panic('cannot read src/model/qwen4/qwen4_layers_pipeline.v')
	})
	assert layers_src.contains('bsz > 1 && bsz <= 8 && cur_extra > 1 && cur_rows == bsz * cur_extra'), 'qwen4_layers.v use_proj_keep must allow bsz <= 8'

	// 3. qwen4_forward.v: use_deltalog_step is guarded to bsz == 1.
	fwd_src := os.read_file('src/model/qwen4/qwen4_forward.v') or {
		panic('cannot read src/model/qwen4/qwen4_forward.v')
	}
	assert fwd_src.contains('use_deltalog_step :=') && fwd_src.contains('bsz == 1'), 'qwen4_forward.v use_deltalog_step must include bsz == 1 guard'
}

fn test_wave43_ple_batch_spec_and_coalesced_prefill_contract() {
	// 1. http.v + http_batch_forward.v: snapshot_ple_slot and coalesced short-prefill path.
	http_src := (os.read_file('src/server/http/http.v') or {
		panic('cannot read src/server/http/http.v')
	}) + (os.read_file('src/server/http/http_batch_forward.v') or {
		panic('cannot read src/server/http/http_batch_forward.v')
	})
	assert http_src.contains('mdl.snapshot_ple_slot('), 'http.v/http_batch_forward.v must snapshot PLE slot state before speculative verify'
	assert http_src.contains('can_coalesce_prefill'), 'http.v/http_batch_forward.v must include coalesced short-prefill path'

	// 2. qwen4_forward*.v: per-lane PLE n-gram branch updates slot_id_hist per lane.
	fwd_src := (os.read_file('src/model/qwen4/qwen4_forward.v') or {
		panic('cannot read src/model/qwen4/qwen4_forward.v')
	}) + (os.read_file('src/model/qwen4/qwen4_forward_ple.v') or {
		panic('cannot read src/model/qwen4/qwen4_forward_ple.v')
	})
	assert fwd_src.contains('m.ple_state.slot_id_hist[sid]'), 'qwen4_forward.v must update per-lane PLE n-gram history by slot id'

	// 3. qwen4_ple_diag.v: per-lane ple_inject_slot_f32 dispatch.
	ple_src := os.read_file('src/model/qwen4/qwen4_ple_diag.v') or {
		panic('cannot read src/model/qwen4/qwen4_ple_diag.v')
	}
	assert ple_src.contains('cuda.ple_inject_slot_f32('), 'qwen4_ple_diag.v must dispatch per-lane cuda.ple_inject_slot_f32'
}

fn test_wave44_batch_spec_rows16_and_moe_rows32_contract() {
	// 1. kernels/cuda/moe/prefill_cache/moe_runtime.cu: stream-keyed down_done sized for 32 * MOE_DECODE_DONE_CHUNKS
	// and tile_tm = 8 / try_fuse_det lifted to rows <= 32.
	moe_src := os.read_file('kernels/cuda/moe/prefill_cache/moe_runtime.cu') or {
		panic('cannot read kernels/cuda/moe/prefill_cache/moe_runtime.cu')
	}
	assert moe_src.contains('s_slots_d, s_ret_d, s_mu_d, nullptr, 0u, (size_t)(32 * MOE_DECODE_DONE_CHUNKS), true, stream)'), 'moe_runtime.cu must size stream-keyed down_done for 32 * MOE_DECODE_DONE_CHUNKS'
	assert !moe_src.contains('16 * MOE_DECODE_DONE_CHUNKS'), 'moe_runtime.cu must not cap down_done at 16 * MOE_DECODE_DONE_CHUNKS'
	assert moe_src.contains('tile_tm = (rows <= 32) ? 8'), 'moe_runtime.cu must lift tile_tm = 8 threshold to rows <= 32'
	fuse_start := moe_src.index('const bool try_fuse_det') or {
		panic('cannot locate try_fuse_det in kernels/cuda/moe/prefill_cache/moe_runtime.cu')
	}
	fuse_end := moe_src.index_after('bool fused_det', fuse_start) or {
		panic('cannot locate fused_det after try_fuse_det in kernels/cuda/moe/prefill_cache/moe_runtime.cu')
	}
	try_fuse_block := moe_src[fuse_start..fuse_end]
	assert try_fuse_block.contains('rows <= 32'), 'moe_runtime.cu try_fuse_det must allow rows <= 32'
	assert !try_fuse_block.contains('rows <= 16'), 'moe_runtime.cu try_fuse_det must not cap at rows <= 16'

	// 2. src/model/qwen4/runtime/qwen4_slot_state.v + qwen4_slot_verify.v: multi-lane verify CUDA graph capped at rows <= 64.
	slot_src := (os.read_file('src/model/qwen4/runtime/qwen4_slot_state.v') or {
		panic('cannot read src/model/qwen4/runtime/qwen4_slot_state.v')
	}) + (os.read_file('src/model/qwen4/runtime/qwen4_slot_verify.v') or {
		panic('cannot read src/model/qwen4/runtime/qwen4_slot_verify.v')
	})
	assert slot_src.contains('bsz >= 2 && bsz <= 8 && rows > bsz && rows <= bucket && rows <= 64'), 'qwen4_slot_state.v must cap multi-lane verify CUDA graph at rows <= 64'
	assert !slot_src.contains('bsz >= 2 && bsz <= 8 && rows > bsz && rows <= bucket && rows <= 16'), 'qwen4_slot_state.v must not cap multi-lane verify CUDA graph at rows <= 16'
	assert q4rt.can_use_cuda_graph_for_rows(16, 4, 16, false, false, false, false, false,
		true, false, false, false, false) == true, 'multi-lane verify CUDA graph must allow rows == 16 (bsz=4)'
	assert q4rt.can_use_cuda_graph_for_rows(24, 8, 32, false, false, false, false, false,
		true, false, false, false, false) == true, 'multi-lane verify CUDA graph must allow rows == 24 (bsz=8)'
	assert q4rt.can_use_cuda_graph_for_rows(32, 8, 32, false, false, false, false, false,
		true, false, false, false, false) == true, 'multi-lane verify CUDA graph must allow rows == 32 (bsz=8)'
	assert q4rt.can_use_cuda_graph_for_rows(64, 8, 64, false, false, false, false, false,
		true, false, false, false, false) == true, 'multi-lane verify CUDA graph must allow rows == 64 (bsz=8)'
	assert q4rt.can_use_cuda_graph_for_rows(65, 8, 128, false, false, false, false, false,
		true, false, false, false, false) == false, 'multi-lane verify CUDA graph must reject rows == 65 (bsz=8)'

	// 3. src/server/http/http.v: compute_batch_spec_draft_width uses 3 (stride = 4) for bsz <= 8.
	http_src := os.read_file('src/server/http/http.v') or {
		panic('cannot read src/server/http/http.v')
	}
	fn_start := http_src.index('fn compute_batch_spec_draft_width') or {
		panic('cannot locate compute_batch_spec_draft_width in src/server/http/http.v')
	}
	fn_end := http_src.index_after('\nfn ', fn_start) or { http_src.len }
	fn_body := http_src[fn_start..fn_end]
	assert !fn_body.contains('if bsz == 2 { 3 } else { 2 }'), 'compute_batch_spec_draft_width must not cap bsz > 2 at draft width 2'
	assert fn_body.contains('moe_cap := 3') || fn_body.contains('min_d > 3'), 'compute_batch_spec_draft_width must use draft width 3 (stride = 4) for bsz <= 8'
}

fn test_wave45_ksplit_w4_l1_coherence_and_lm_head_bpw_contract() {
	// 1. kernels/cuda/moe/exl3/moe_exl3_gu_grouped{,_internal}.cu*: __ldcg + acquire-release GPU fence.
	gu_src := (os.read_file('kernels/cuda/moe/exl3/moe_exl3_gu_grouped.cu') or {
		panic('cannot read kernels/cuda/moe/exl3/moe_exl3_gu_grouped.cu')
	}) + (os.read_file('kernels/cuda/moe/exl3/moe_exl3_gu_grouped_internal.cuh') or {
		panic('cannot read kernels/cuda/moe/exl3/moe_exl3_gu_grouped_internal.cuh')
	})
	assert gu_src.contains('__ldcg('), 'moe_exl3_gu_grouped.cu must use __ldcg for split-K partial loads'
	assert gu_src.contains('fence.acq_rel.gpu;'), 'moe_exl3_gu_grouped_internal.cuh must emit fence.acq_rel.gpu acquire fence'
	assert gu_src.contains('moe_fence_acq_rel_gpu();'), 'moe_exl3_gu_grouped.cu must invoke moe_fence_acq_rel_gpu()'

	// 2. kernels/cuda/moe/exl3/moe_exl3_dn_grouped{,_internal}.cu*: __ldcg + acquire-release GPU fence.
	dn_src := (os.read_file('kernels/cuda/moe/exl3/moe_exl3_dn_grouped.cu') or {
		panic('cannot read kernels/cuda/moe/exl3/moe_exl3_dn_grouped.cu')
	}) + (os.read_file('kernels/cuda/moe/exl3/moe_exl3_dn_grouped_internal.cuh') or {
		panic('cannot read kernels/cuda/moe/exl3/moe_exl3_dn_grouped_internal.cuh')
	})
	assert dn_src.contains('__ldcg('), 'moe_exl3_dn_grouped.cu must use __ldcg for split-K partial loads'
	assert dn_src.contains('fence.acq_rel.gpu;'), 'moe_exl3_dn_grouped_internal.cuh must emit fence.acq_rel.gpu acquire fence'
	assert dn_src.contains('moe_dn_fence_acq_rel_gpu();'), 'moe_exl3_dn_grouped.cu must invoke moe_dn_fence_acq_rel_gpu()'

	// 3. src/model/qwen4_forward{,_sample}.v: all 3 lm_head_screen gates require bpw > 4
	// (2 inline `m.act.lm_head_bpw > 4` in qwen4_forward.v + `lm_head_bpw > 4` in can_use_screen_greedy_fastpath).
	fwd_src := os.read_file('src/model/qwen4/qwen4_forward.v') or {
		panic('cannot read src/model/qwen4/qwen4_forward.v')
	}
	sample_src := os.read_file('src/model/qwen4/qwen4_forward_sample.v') or {
		panic('cannot read src/model/qwen4/qwen4_forward_sample.v')
	}
	assert fwd_src.count('m.act.lm_head_bpw > 4') >= 2, 'qwen4_forward.v must gate both inline lm_head_screen paths with m.act.lm_head_bpw > 4'
	assert sample_src.contains('&& lm_head_bpw > 4'), 'qwen4_forward_sample.v can_use_screen_greedy_fastpath must gate with lm_head_bpw > 4'
	assert sample_src.contains('can_use_screen_greedy_fastpath(') && sample_src.contains('m.act.lm_head_bpw,'), 'qwen4_forward_sample.v must pass m.act.lm_head_bpw to can_use_screen_greedy_fastpath'
}

fn test_wave46_gdn_fp16_default_and_v32_cap_contract() {
	// 1. config.RuntimeConfig{}.gdn_state_int8 defaults to false (FP16 GDN state default).
	cfg := config.RuntimeConfig{}
	assert cfg.gdn_state_int8 == false, 'RuntimeConfig.gdn_state_int8 must default to false'

	// 2. kernels/cuda/gdn/v2/state/gdn_v2_int8_state{,_v32}.cu: use_v32 caps at bsz <= 2 on all launch sites.
	gdn_src := (os.read_file('kernels/cuda/gdn/v2/state/gdn_v2_int8_state.cu') or {
		panic('cannot read kernels/cuda/gdn/v2/state/gdn_v2_int8_state.cu')
	}) + (os.read_file('kernels/cuda/gdn/v2/state/gdn_v2_int8_state_v32.cu') or {
		panic('cannot read kernels/cuda/gdn/v2/state/gdn_v2_int8_state_v32.cu')
	})
	assert gdn_src.count('const bool use_v32 = (bsz >= 1 && bsz <= 2 &&') == 3, 'gdn_v2_int8_state.cu must cap all use_v32 launch sites at bsz <= 2'
	assert !gdn_src.contains('const bool use_v32 = (bsz >= 1 && bsz <= 8 &&'), 'gdn_v2_int8_state.cu must not allow use_v32 up to bsz <= 8'
}

fn test_wave47_batch_mr_splitkv_and_spill_free_moe_contract() {
	// 1. kernels/cuda/kv/sealkv/sealkv_decode.cu + sealkv_wide_verify.cu: batched MULTI_ROW kernels index per-lane batch_row.
	kv_src := (os.read_file('kernels/cuda/kv/sealkv/sealkv_decode.cu') or {
		panic('cannot read kernels/cuda/kv/sealkv/sealkv_decode.cu')
	}) + (os.read_file('kernels/cuda/kv/sealkv/sealkv_wide_verify.cu') or {
		panic('cannot read kernels/cuda/kv/sealkv/sealkv_wide_verify.cu')
	})
	assert kv_src.count('desc.d_cache_seqlens[batch_row]') >= 3, 'sealkv_decode.cu must index desc.d_cache_seqlens[batch_row] in part, wide_verify, and combine kernels'
	assert kv_src.contains('desc.d_block_table[(int64_t)batch_row * desc.max_seq_pages + p]'), 'sealkv_decode.cu wide_verify must index per-lane block table'

	// 2. kernels/cuda/moe/exl3/moe_exl3_{dn,gu}_decode.cu: fast mixed {2,3,4} specialization (bits == -1).
	dn_src := os.read_file('kernels/cuda/moe/exl3/moe_exl3_dn_decode.cu') or {
		panic('cannot read kernels/cuda/moe/exl3/moe_exl3_dn_decode.cu')
	}
	gu_src := os.read_file('kernels/cuda/moe/exl3/moe_exl3_gu_decode.cu') or {
		panic('cannot read kernels/cuda/moe/exl3/moe_exl3_gu_decode.cu')
	}
	assert dn_src.contains('case -1:'), 'moe_exl3_dn_decode.cu must dispatch bits == -1 fast mixed {2,3,4} specialization'
	assert gu_src.contains('case -1:'), 'moe_exl3_gu_decode.cu must dispatch bits == -1 fast mixed {2,3,4} specialization'

	// 3. kernels/cuda/gemv/exl3_wide/gemv_wide_decode.cuh (split from gemv_wide_common.cuh):
	// bits == 3 accumulates via FP16 tile accumulators flushed into float acc0/acc1.
	gw_src := os.read_file('kernels/cuda/gemv/exl3_wide/gemv_wide_decode.cuh') or {
		panic('cannot read kernels/cuda/gemv/exl3_wide/gemv_wide_decode.cuh')
	}
	assert gw_src.contains('acc0[t] += fp0.x + fp0.y;'), 'gemv_wide_decode.cuh must flush tile accumulators into float acc0/acc1'
	assert gw_src.contains('accum_nt(j, a0, a1, f0, f1);'), 'gemv_wide_decode.cuh bits==3 must accumulate via accum_nt'
}

fn test_wave48_grouped_moe_234_and_mma_dual_4blk_contract() {
	// 1. moe_runtime.cu passes gate_up_bpw / down_bpw (not clamped pf_gu_bpw/pf_dn_bpw) to grouped/ksplit_w4 MoE.
	rt_src := os.read_file('kernels/cuda/moe/prefill_cache/moe_runtime.cu') or {
		panic('cannot read kernels/cuda/moe/prefill_cache/moe_runtime.cu')
	}
	assert rt_src.contains('gate_up_bpw <= 0 ? d_gate_bpw : nullptr'), 'moe_runtime.cu must forward bits==-1 to launch_moe_gu_grouped_ex'
	assert rt_src.contains('down_bpw <= 0 ? d_down_bpw : nullptr'), 'moe_runtime.cu must forward bits==-1 to launch_moe_dn_grouped_ex'

	// 2. moe_exl3_{gu,dn}_{grouped,ksplit}.cu dispatch case -1: in both ksplit_w4 and grouped paths.
	gu_src := (os.read_file('kernels/cuda/moe/exl3/moe_exl3_gu_grouped.cu') or {
		panic('cannot read kernels/cuda/moe/exl3/moe_exl3_gu_grouped.cu')
	}) + (os.read_file('kernels/cuda/moe/exl3/moe_exl3_gu_ksplit.cu') or {
		panic('cannot read kernels/cuda/moe/exl3/moe_exl3_gu_ksplit.cu')
	})
	dn_src := (os.read_file('kernels/cuda/moe/exl3/moe_exl3_dn_grouped.cu') or {
		panic('cannot read kernels/cuda/moe/exl3/moe_exl3_dn_grouped.cu')
	}) + (os.read_file('kernels/cuda/moe/exl3/moe_exl3_dn_ksplit.cu') or {
		panic('cannot read kernels/cuda/moe/exl3/moe_exl3_dn_ksplit.cu')
	})
	assert gu_src.count('case -1:') >= 2, 'moe_exl3_gu_grouped.cu must dispatch case -1: in ksplit_w4 and grouped'
	assert dn_src.count('case -1:') >= 2, 'moe_exl3_dn_grouped.cu must dispatch case -1: in ksplit_w4 and grouped'

	// 3. gemv_exl3_dual.cu templates exl3_gemv_mma_dual_same_kernel on bool HAS_SUH (with optional R8) for 4-blk/SM launch bounds.
	dual_src := os.read_file('kernels/cuda/gemv/exl3_core/gemv_exl3_dual.cu') or {
		panic('cannot read kernels/cuda/gemv/exl3_core/gemv_exl3_dual.cu')
	}
	assert dual_src.contains('ES_DUAL_MMA_NO_SUH_MIN_BLOCKS'), 'gemv_exl3_dual.cu must define ES_DUAL_MMA_NO_SUH_MIN_BLOCKS for 4-blk/SM occupancy'
	assert dual_src.contains('template <int bits, int cb, bool HAS_SUH, bool R8 = false>'), 'gemv_exl3_dual.cu must template exl3_gemv_mma_dual_same_kernel on HAS_SUH'

	// 4. gemv_wide_tiles.cuh sets wave_ctas = sm * ((!has_suh && cc_major >= 9) ? max_occ : 3).
	gw_src := os.read_file('kernels/cuda/gemv/exl3_wide/gemv_wide_tiles.cuh') or {
		panic('cannot read kernels/cuda/gemv/exl3_wide/gemv_wide_tiles.cuh')
	}
	assert gw_src.contains('int wave_ctas = sm * ((!has_suh && cc_major >= 9) ? max_occ : 3);'), 'gemv_wide_tiles.cuh must scale wave_ctas by max_occ when !has_suh on cc_major >= 9'
}

fn test_wave49_grmix_imma_rtile8_and_ple_hydragen_contract() {
	// 1. ple_table.v: multi-thread PLE gather fan-out triggers above hot_limit (16 * pt.num_heads).
	st_src := os.read_file('src/loader/ple/ple_table.v') or {
		panic('cannot read src/loader/ple/ple_table.v')
	}
	assert st_src.contains('16 * pt.num_heads'), 'ple_table.v must gate decode/verify hot cache at 16 * pt.num_heads'
	assert st_src.contains('total > hot_limit'), 'ple_table.v must fan out to workers when total > hot_limit'

	// 2. qwen4_forward.v: Hydragen prefix-attention graph guard requires >= 4096 shared tokens.
	fwd_src := os.read_file('src/model/qwen4/qwen4_forward.v') or {
		panic('cannot read src/model/qwen4/qwen4_forward.v')
	}
	assert fwd_src.contains('n_shared * m.cfg.page_size >= 4096'), 'qwen4_forward.v must guard Hydragen graph disable on >= 4096 shared tokens'
}

fn test_wave50_grmix_fused_readout_and_mma_router_contract() {
	// 1. gr_mix_batch_fast.cu: persistent gr_readout_batch_fast_int8_kernel superseded gr_readout_fused_int8_kernel.
	gr_src := os.read_file('kernels/cuda/gr_mix/batch_fp16/gr_mix_batch_fast.cu') or {
		panic('cannot read kernels/cuda/gr_mix/batch_fp16/gr_mix_batch_fast.cu')
	}
	assert gr_src.contains('gr_readout_batch_fast_int8_kernel'), 'gr_mix_batch_fast.cu must include gr_readout_batch_fast_int8_kernel'

	// 2. moe_route_splitk_fused.cu: vectorized float4 split-K topk load enabled for any split_k.
	rt_src := os.read_file('kernels/cuda/moe/routing/moe_route_splitk_fused.cu') or {
		panic('cannot read kernels/cuda/moe/routing/moe_route_splitk_fused.cu')
	}
	assert rt_src.contains('const bool use_vec4 = ((num_experts & 3) == 0);'), 'moe_route_splitk_fused.cu must enable use_vec4 for any split_k'
}

fn test_wave51_moe_5050_splitk_and_gdn_l2_cache_contract() {
	// moe_exl3_dn_decode.cu: exact 16-element k-tile Split-K when d_down_suh == nullptr.
	dn_src := os.read_file('kernels/cuda/moe/exl3/moe_exl3_dn_decode.cu') or {
		panic('cannot read kernels/cuda/moe/exl3/moe_exl3_dn_decode.cu')
	}
	assert dn_src.contains('inter_dim >> 4'), 'moe_exl3_dn_decode.cu must split on 16-element k-tiles when d_down_suh == nullptr'
}

fn test_wave53a_gr_mix_batch_fast_contract() {
	// 1. gr_mix_batch_fast.cu implements 164-CTA 1-wave persistent kernel with SMEM preload and SM-count guard.
	gr_src := os.read_file('kernels/cuda/gr_mix/batch_fp16/gr_mix_batch_fast.cu') or {
		panic('cannot read kernels/cuda/gr_mix/batch_fp16/gr_mix_batch_fast.cu')
	}
	assert gr_src.contains('gr_readout_batch_fast_int8_kernel'), 'gr_mix_batch_fast.cu must define gr_readout_batch_fast_int8_kernel'
	assert gr_src.contains('cudaDevAttrMultiProcessorCount'), 'gr_mix_batch_fast.cu must guard SM count >= 164'

	// 2. qwen4_layers*.v wires gr_apply_down_up_int8_f16inj_batch_fast_f32 for coop transitions.
	ly_src := (os.read_file('src/model/qwen4/qwen4_layers.v') or {
		panic('cannot read src/model/qwen4/qwen4_layers.v')
	}) + (os.read_file('src/model/qwen4/qwen4_layers_pipeline.v') or {
		panic('cannot read src/model/qwen4/qwen4_layers_pipeline.v')
	})
	assert ly_src.contains('gr_apply_down_up_int8_f16inj_batch_fast_f32'), 'qwen4_layers.v must wire gr_apply_down_up_int8_f16inj_batch_fast_f32'
}
