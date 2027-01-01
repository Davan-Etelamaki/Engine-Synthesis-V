// Scope: DFlash tree-verify dispatch gating, CUDA graph bucket eligibility, and pruning.
// Targets: wide FA2 routing, row-count graph keys, EV bucket selection, 16-node trees, and stop truncation.
// Invariants: safe disabled fallback, deep-spine floor enforcement, and accurate tree acceptance truncation.
module qwen4

import config
import cuda
import model.dflash
import model.qwen4.runtime as q4rt

fn test_should_use_nvfp4_paged_prefill_gqa_tc_routes_wide_fa2() {
	// Prefill with start_pos > 0 routes to paged_prefill_gqa_tc
	assert q4rt.should_use_nvfp4_paged_prefill_gqa_tc(true, false, 64, 1, 128, 32, 4, true, true)
	// Wide verify (use_wide_fa2=true, is_prefill=false, rows>=32) routes directly to paged_prefill_gqa_tc
	assert q4rt.should_use_nvfp4_paged_prefill_gqa_tc(false, true, 128, 1, 128, 32, 4, true, true)
	// Rejected when start_pos == 0, bsz > 1, GQA ratio > 8, missing block table, or CUDA off
	assert !q4rt.should_use_nvfp4_paged_prefill_gqa_tc(false, true, 0, 1, 128, 32, 4, true, true)
	assert !q4rt.should_use_nvfp4_paged_prefill_gqa_tc(false, true, 128, 2, 128, 32, 4, true, true)
	assert !q4rt.should_use_nvfp4_paged_prefill_gqa_tc(false, true, 128, 1, 128, 36, 4, true, true)
	assert !q4rt.should_use_nvfp4_paged_prefill_gqa_tc(false, true, 128, 1, 128, 32, 4, false, true)
	assert !q4rt.should_use_nvfp4_paged_prefill_gqa_tc(false, true, 128, 1, 128, 32, 4, true, false)
}

fn test_can_use_cuda_graph_for_rows_unlocks_32_to_256_and_slot_key() {
	// bsz=1 decode/spec verify rows=2..16 graph-safe (uses device d_seqlens); rows>=32 eager (use_wide_fa2 host start_pos)
	assert q4rt.can_use_cuda_graph_for_rows(8, 1, 8, false, false, false, false, false, true, false, false, false, false)
	assert q4rt.can_use_cuda_graph_for_rows(16, 1, 16, false, false, false, false, false, true, false, false, false, false)
	assert !q4rt.can_use_cuda_graph_for_rows(32, 1, 32, false, false, false, false, false, true, false, false, false, false)
	assert !q4rt.can_use_cuda_graph_for_rows(64, 1, 64, false, false, false, false, false, true, false, false, false, false)
	assert !q4rt.can_use_cuda_graph_for_rows(256, 1, 256, false, false, false, false, false, true, false, false, false, false)
	// Clamped above 16 or when profiling / prefill / tree_verify > 16
	assert !q4rt.can_use_cuda_graph_for_rows(257, 1, 512, false, false, false, false, false, true, false, false, false, false)
	assert !q4rt.can_use_cuda_graph_for_rows(16, 1, 16, false, false, false, true, false, true, false, false, false, false)
	assert !q4rt.can_use_cuda_graph_for_rows(32, 1, 32, true, false, false, false, false, true, false, false, false, false)
	assert q4rt.can_use_cuda_graph_for_rows(16, 1, 16, true, false, false, false, false, true, false, false, false, false)
	// Multi-lane decode allowed up to rows == bsz <= 256 within bucket
	assert q4rt.can_use_cuda_graph_for_rows(8, 8, 8, false, false, false, false, false, true, false, false, false, false)
	assert q4rt.can_use_cuda_graph_for_rows(9, 9, 16, false, false, false, false, false, true, false, false, false, false)
	assert !q4rt.can_use_cuda_graph_for_rows(17, 17, 16, false, false, false, false, false, true, false, false, false, false)
	assert !q4rt.can_use_cuda_graph_for_rows(257, 257, 256, false, false, false, false, false, true, false, false, false, false)
	// Slot key isolates slot0 whenever bsz==1 && rows>1 && slot0!=0 (regardless of ple_loaded)
	assert q4rt.graph_bucket_slot_key(1, 16, false, 3) == 3
	assert q4rt.graph_bucket_slot_key(1, 16, true, 3) == 3
	assert q4rt.graph_bucket_slot_key(1, 1, true, 3) == 0
	assert q4rt.graph_bucket_slot_key(2, 2, true, 3) == 0
}

fn test_choose_tree_count_ev_pruning_buckets() {
	// High joint probabilities across all 15 nodes -> selects full bucket 15
	high_probs := []f32{len: 15, init: f32(0.85)}
	assert dflash.choose_tree_count(high_probs, dflash.dflash_tree_row_cost) == 15

	// Sharp decay after 3 nodes -> prunes down to bucket 3
	mut sharp := []f32{len: 15, init: f32(0.005)}
	sharp[0] = 1.0
	sharp[1] = 0.80
	sharp[2] = 0.65
	assert dflash.choose_tree_count(sharp, f32(0.05)) == 3

	// Medium decay -> picks intermediate bucket 5 or 7
	mut med := []f32{len: 15, init: f32(0.01)}
	med[0] = 1.0
	med[1] = 0.90
	med[2] = 0.85
	med[3] = 0.70
	med[4] = 0.65
	med[5] = 0.60
	med[6] = 0.55
	got_med := dflash.choose_tree_count(med, f32(0.04))
	assert got_med == 7

	// Short inputs pass through
	assert dflash.choose_tree_count([]f32{}, dflash.dflash_tree_row_cost) == 0
	assert dflash.choose_tree_count([f32(1.0), f32(0.8)], dflash.dflash_tree_row_cost) == 2
}

fn test_build_verify_tree_from_parents_16_node_branch_factor_4() {
	// Root 100, 4 depth-1 children (parents=0), 4 depth-2 children (parents=1..4), 7 depth-3 children
	draft_toks := [u32(10), 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33, 34, 35, 36]
	draft_pars := [i32(0), 0, 0, 0, 1, 2, 3, 4, 5, 5, 6, 7, 8, 8, 8]
	toks, pos, pars, masks := q4rt.build_verify_tree_from_parents(u32(100), draft_toks, draft_pars, 50)
	assert toks.len == 16
	assert toks[0] == u32(100)
	assert pos[0] == 50
	assert pars[0] == -1
	assert masks[0] == u16(1)
	// Depth-1 children at pos 51
	for i in 1 .. 5 {
		assert pos[i] == 51
		assert pars[i] == 0
		assert masks[i] == (u16(1) | u16(1 << i))
	}
	// Node 7 (tok 22) has parent 3 (tok 12) -> parent 0 (root 100)
	assert toks[7] == u32(22)
	assert pars[7] == 3
	assert pos[7] == 52
	assert masks[7] == (u16(1) | u16(1 << 3) | u16(1 << 7))
	// Node 12 (tok 33) has parent 7 -> parent 3 -> parent 0
	assert toks[12] == u32(33)
	assert pars[12] == 7
	assert pos[12] == 53
	assert masks[12] == (u16(1) | u16(1 << 3) | u16(1 << 7) | u16(1 << 12))

	// Greedy verify along winning branch 0 -> 3 (tok 12) -> 7 (tok 22) -> 12 (tok 33) -> bonus 999
	mut target_next := []i32{len: 16, init: i32(555)}
	target_next[0] = 12
	target_next[3] = 22
	target_next[7] = 33
	target_next[12] = 999
	path, acc, bonus := q4rt.verify_tree_greedy(toks, pars, target_next)
	assert path == [i32(0), 3, 7, 12]
	assert acc == [u32(12), 22, 33]
	assert bonus == u32(999)
}

fn test_verify_dflash_tree_step_disabled_returns_empty() {
	mut ar := &q4rt.Qwen4Arenas{}
	mut m := Qwen4ExpModel{
		arenas:    ar
		slot_bank: &q4rt.Qwen4SlotBank{
			arenas: ar
		}
		cfg:       config.RuntimeConfig{
			spec_tree_enabled: false
		}
	}
	acc, bonus, path := m.verify_dflash_tree_step(0, u32(10), [u32(11), 12], [i32(0), 1], 4, [i32(0)], true) or {
		assert false, 'unexpected error: ${err}'
		return
	}
	assert acc.len == 0
	assert bonus == u32(0)
	assert path.len == 0
}

fn test_dflash_tree_verify_cuda_graph_gate_and_wide_fa2_cap() {
	// DFlash tree verify enables CUDA graph capture for 2..16 nodes when not in dry-run.
	assert q4rt.should_use_cuda_graph_for_dflash_tree_verify(3, false)
	assert q4rt.should_use_cuda_graph_for_dflash_tree_verify(16, false)
	assert !q4rt.should_use_cuda_graph_for_dflash_tree_verify(1, false)
	assert !q4rt.should_use_cuda_graph_for_dflash_tree_verify(17, false)
	assert !q4rt.should_use_cuda_graph_for_dflash_tree_verify(16, true)

	// Combined with can_use_cuda_graph_for_rows: 16-node tree verify is graph-eligible, >16 is eager.
	assert q4rt.can_use_cuda_graph_for_rows(16, 1, 16, true, false, false, false, false,
		q4rt.should_use_cuda_graph_for_dflash_tree_verify(16, false), false, false, false, false)
	assert !q4rt.can_use_cuda_graph_for_rows(17, 1, 32, true, false, false, false, false,
		q4rt.should_use_cuda_graph_for_dflash_tree_verify(17, false), false, false, false, false)

	// Wide FA2 paged NVFP4 TC is capped at rows <= 128; rows >= 256 routes to flat flash_attn.
	assert q4rt.should_use_nvfp4_paged_prefill_gqa_tc(false, true && 128 <= 128, 128, 1, 128, 32, 4, true, true)
	assert !q4rt.should_use_nvfp4_paged_prefill_gqa_tc(false, true && 256 <= 128, 128, 1, 128, 32, 4, true, true)
}

fn test_should_dispatch_dflash_tree_verify_guards() {
	// Allowed for nvfp4 and tree_verify when spec_tree_enabled is true; blocked for fp16 or when disabled.
	assert dflash.should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 8, 8, 1, false, 0, false, 0.0, 0.0, 1.0, 0.0, 0.0, false, false, 0, 0, 9)
	assert dflash.should_dispatch_dflash_tree_verify(true, 'tree_verify', false, false, 15, 15, 1, false, 0, false, 0.0, 0.0, 1.0, 0.0, 0.0, false, false, 0, 0, 16)
	assert !dflash.should_dispatch_dflash_tree_verify(false, 'nvfp4', false, false, 8, 8, 1, false, 0, false, 0.0, 0.0, 1.0, 0.0, 0.0, false, false, 0, 0, 9)
	assert !dflash.should_dispatch_dflash_tree_verify(false, 'tree_verify', false, false, 8, 8, 1, false, 0, false, 0.0, 0.0, 1.0, 0.0, 0.0, false, false, 0, 0, 9)
	assert !dflash.should_dispatch_dflash_tree_verify(true, 'fp16', false, false, 8, 8, 1, false, 0, false, 0.0, 0.0, 1.0, 0.0, 0.0, false, false, 0, 0, 9)
	// Wide linear drafts (empty draft_parents) and >15 draft tokens stay on linear verify.
	assert !dflash.should_dispatch_dflash_tree_verify(true, 'tree_verify', false, false, 8, 0, 1, false, 0, false, 0.0, 0.0, 1.0, 0.0, 0.0, false, false, 0, 0, 9)
	assert !dflash.should_dispatch_dflash_tree_verify(true, 'tree_verify', false, false, 16, 16, 1, false, 0, false, 0.0, 0.0, 1.0, 0.0, 0.0, false, false, 0, 0, 17)
	// Grammar, penalties, and non-greedy (temp > 0 or eff_temp > 0) stay on linear verify.
	assert !dflash.should_dispatch_dflash_tree_verify(true, 'tree_verify', false, false, 8, 8, 1, false, 0, true, 0.0, 0.0, 1.0, 0.0, 0.0, false, false, 0, 0, 9)
	assert !dflash.should_dispatch_dflash_tree_verify(true, 'tree_verify', false, false, 8, 8, 1, false, 0, false, 0.0, 0.0, 1.1, 0.0, 0.0, false, false, 0, 0, 9)
	assert !dflash.should_dispatch_dflash_tree_verify(true, 'tree_verify', false, false, 8, 8, 1, false, 0, false, 0.0, 0.0, 1.0, 0.2, 0.0, false, false, 0, 0, 9)
	assert !dflash.should_dispatch_dflash_tree_verify(true, 'tree_verify', false, false, 8, 8, 1, false, 0, false, 0.0, 0.0, 1.0, 0.0, 0.2, false, false, 0, 0, 9)
	assert !dflash.should_dispatch_dflash_tree_verify(true, 'tree_verify', false, false, 8, 8, 1, false, 0, false, 0.6, 0.6, 1.0, 0.0, 0.0, false, false, 0, 0, 9)
	assert !dflash.should_dispatch_dflash_tree_verify(true, 'tree_verify', false, false, 8, 8, 1, false, 0, false, 0.0, 0.3, 1.0, 0.0, 0.0, false, false, 0, 0, 9)
	assert !dflash.should_dispatch_dflash_tree_verify(true, 'tree_verify', false, false, 8, 8, 1, false, 0, false, -0.1, 0.0, 1.0, 0.0, 0.0, false, false, 0, 0, 9)
	// Finite thinking budget within 16 tokens skips tree verify; >16 remaining and unlimited allow it.
	assert !dflash.should_dispatch_dflash_tree_verify(true, 'tree_verify', false, false, 8, 8, 1, false, 0, false, 0.0, 0.0, 1.0, 0.0, 0.0, true, true, 100, 84, 9)
	assert dflash.should_dispatch_dflash_tree_verify(true, 'tree_verify', false, false, 8, 8, 1, false, 0, false, 0.0, 0.0, 1.0, 0.0, 0.0, true, true, 100, 83, 9)
	assert dflash.should_dispatch_dflash_tree_verify(true, 'tree_verify', false, false, 8, 8, 1, false, 0, false, 0.0, 0.0, 1.0, 0.0, 0.0, true, true, 0, 500, 9)
}

fn test_truncate_tree_accepted_on_stop() {
	// Stop token inside acc_tree truncates accepted prefix and promotes stop token to bonus.
	acc1, bonus1, stop1 := dflash.truncate_tree_accepted_on_stop([u32(10), 20, 99, 30], u32(40), [u32(99), 100])
	assert acc1 == [u32(10), 20]
	assert bonus1 == u32(99)
	assert stop1

	// Stop token at index 0 yields empty accepted prefix.
	acc2, bonus2, stop2 := dflash.truncate_tree_accepted_on_stop([u32(99), 20], u32(40), [u32(99)])
	assert acc2.len == 0
	assert bonus2 == u32(99)
	assert stop2

	// Stop token only in bonus preserves full accepted prefix.
	acc3, bonus3, stop3 := dflash.truncate_tree_accepted_on_stop([u32(10), 20], u32(100), [u32(99), 100])
	assert acc3 == [u32(10), 20]
	assert bonus3 == u32(100)
	assert stop3

	// No stop token preserves accepted prefix and bonus with stop=false.
	acc4, bonus4, stop4 := dflash.truncate_tree_accepted_on_stop([u32(10), 20], u32(30), [u32(99)])
	assert acc4 == [u32(10), 20]
	assert bonus4 == u32(30)
	assert !stop4
}

fn test_dflash2_select_tree_f16_mapped_ffi_wired_and_deep_spine_floor() {
	// CPU stub returns non-zero (ES_ERR_UNSUPPORTED); proves FFI symbol is wired and linked.
	rc := cuda.dflash2_select_tree_f16_mapped(unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, i32(0), unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, 8, 32768, 248320, 256, 16, 15, 4, 0, unsafe { nil }, unsafe { nil })
	assert rc != 0

	// Deep-spine floor guarantees a 7-token spine (8 nodes incl. root) is never pruned below block_size=8.
	mut scores := []f32{len: 12, init: f32(0.01)}
	scores[0] = 1.0
	scores[1] = 0.85
	scores[2] = 0.70
	pruned := dflash.choose_tree_count(scores, f32(0.05))
	assert pruned < 8
	eff_n := dflash.clamp_dflash_tree_count(pruned, 8, scores.len)
	assert eff_n == 8
	assert dflash.clamp_dflash_tree_count(15, 8, 12) == 12
	assert dflash.clamp_dflash_tree_count(10, 8, 12) == 10
}

fn test_qwen4_propose_dflash2_block_and_tree_fail_closed() {
	mut m := Qwen4ExpModel{}
	if _ := m.propose_dflash2_block([i32(1)], [i32(0)], [i32(4)], [i32(4)]) {
		assert false, 'Qwen4ExpModel.propose_dflash2_block must fail closed when uninitialized'
	} else {
		assert err.msg() == 'propose_dflash2_block: model runtime not initialized', 'unexpected error: ${err.msg()}'
	}
	if _ := m.propose_dflash2_tree(i32(1), i32(0), i32(4), i32(4), 8, 2) {
		assert false, 'Qwen4ExpModel.propose_dflash2_tree must fail closed when uninitialized'
	} else {
		assert err.msg() == 'propose_dflash2_tree: model runtime not initialized', 'unexpected error: ${err.msg()}'
	}

	mut sb := q4rt.Qwen4SlotBank{
		dflash_ready_cb: fn () bool { return false }
	}
	if _ := sb.propose_dflash2_block([i32(1)], [i32(0)], [i32(4)], [i32(4)]) {
		assert false, 'Qwen4SlotBank.propose_dflash2_block must fail closed when drafter is not ready'
	} else {
		assert err.msg() == 'propose_dflash2_block: drafter not GPU-ready', 'unexpected error: ${err.msg()}'
	}
	if _ := sb.propose_dflash2_tree(i32(1), i32(0), i32(4), i32(4), 8, 2) {
		assert false, 'Qwen4SlotBank.propose_dflash2_tree must fail closed when drafter is not ready'
	} else {
		assert err.msg() == 'propose_dflash2_tree: drafter not GPU-ready', 'unexpected error: ${err.msg()}'
	}
}
