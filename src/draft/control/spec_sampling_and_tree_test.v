// Scope: Deterministic T>0 Philox Gumbel-Max, top-p pre-filter, point-mass rejection,
// OLS economics gate, dual-drafter arbitration, greedy tree + MoE pruning, suffix table, dedup,
// and H263 trim_reasoning_for_advance contract + controller wiring.
// Targets: philox4x32_10, exact_log1p_f32, gumbel_max_sample_f32, top_p_lower_bound_filter_f32,
// SpecEconGate, HybridDrafterArbitrator, SpecTreeBuilder, SuffixDraftTable, prune_moe_tree_leaves,
// StepVerdictDedup, trim_reasoning_for_advance.
// Invariants: bit-exact RNG/log1p, lossless sampling, exact OLS/state transitions, valid pruned trees,
// exactly-once verdicts, dialect-matched reasoning trimming, and diffusion bonus-bitmask bypass.
module control

import draft.replay
import math

fn test_philox_namespaces_unit_bounds_and_exact_log1p() {
	// Unit mapping strictly in (0, 1) even at extreme 32-bit word boundaries.
	u_min := philox_u32_to_unit_f32(u32(0))
	u_max := philox_u32_to_unit_f32(u32(0xFFFF_FFFF))
	assert u_min > f32(0.0) && u_min < f32(1e-6)
	assert u_max < f32(1.0) && u_max > f32(0.999999)

	// Bit-disjoint proposal RNG namespaces produce distinct outputs.
	key := [u32(0x1234_5678), u32(0x9ABC_DEF0)]!
	w_tgt := philox4x32_10([u32(7), u32(42), rng_stream_target, u32(0)]!, key)
	w_mtp := philox4x32_10([u32(7), u32(42), rng_stream_mtp, u32(0)]!, key)
	w_chp := philox4x32_10([u32(7), u32(42), rng_stream_cheap, u32(0)]!, key)
	assert w_tgt != w_mtp
	assert w_tgt != w_chp
	assert w_mtp != w_chp
	// Determinism check.
	assert w_tgt == philox4x32_10([u32(7), u32(42), rng_stream_target, u32(0)]!, key)

	// Frozen hex-exact FP32 log1p accuracy against f64 math.log(1 + x).
	samples := [f32(-0.99), -0.5, -0.29, -0.01, -1e-6, 0.0, 1e-6, 0.01, 0.41, 1.0, 10.0, 1000.0]
	for x in samples {
		got := exact_log1p_f32(x)
		ref := f32(math.log(1.0 + f64(x)))
		diff := math.abs(f64(got) - f64(ref))
		tol := 2e-6 * (1.0 + math.abs(f64(ref)))
		assert diff <= tol, 'exact_log1p_f32(${x})=${got}, ref=${ref}, diff=${diff}'
	}
	assert math.is_inf(f64(exact_log1p_f32(f32(-1.0))), -1)
	assert math.is_nan(f64(exact_log1p_f32(f32(-1.5))))
}

fn test_gumbel_max_determinism_and_softmax_distribution() {
	logits := [f32(0.0), 1.0, 2.0]
	// T <= 0 -> deterministic argmax.
	assert gumbel_max_sample_f32(logits, f32(0.0), 1, 0, rng_stream_target, 99) == 2

	// T > 0 -> deterministic across repeated calls with identical coordinates.
	t1 := gumbel_max_sample_f32(logits, f32(1.0), 3, 17, rng_stream_target, 0xCAFE_BABE)
	t2 := gumbel_max_sample_f32(logits, f32(1.0), 3, 17, rng_stream_target, 0xCAFE_BABE)
	assert t1 == t2

	// Empirical frequencies over 8000 positions match exact softmax distribution.
	mut counts := [3]int{}
	n := 8000
	for pos in 0 .. n {
		tok := gumbel_max_sample_f32(logits, f32(1.0), 0, u32(pos), rng_stream_target, 0x1337_BEEF)
		assert tok >= 0 && tok < 3
		counts[tok]++
	}
	e0 := math.exp(0.0)
	e1 := math.exp(1.0)
	e2 := math.exp(2.0)
	z := e0 + e1 + e2
	expected := [e0 / z, e1 / z, e2 / z]
	for i in 0 .. 3 {
		emp := f64(counts[i]) / f64(n)
		assert math.abs(emp - expected[i]) < 0.025, 'tok ${i}: emp=${emp}, exp=${expected[i]}'
	}
}

fn test_top_p_lower_bound_prefilter_and_point_mass_rejection() {
	// 100-token distribution: 4 heavy tokens summing to 0.96, 96 tiny tail tokens of 0.04/96 = 0.0004167.
	// With top_p = 0.90, floor = (1 - 0.90) * 1.0 / 100 = 0.001 -> all 96 tiny tail tokens provably excluded!
	mut probs := []f32{len: 100, init: f32(0.04 / 96.0)}
	probs[0] = f32(0.50)
	probs[1] = f32(0.25)
	probs[2] = f32(0.15)
	probs[3] = f32(0.06)
	kept := top_p_lower_bound_filter_f32(probs, f32(0.90))
	assert kept.len == 4
	assert kept == [0, 1, 2, 3]
	assert top_p_lower_bound_filter_f32(probs, f32(0.0)) == [0]
	assert top_p_lower_bound_filter_f32([]f32{}, f32(0.9)).len == 0

	// One-uniform point-mass rejection preserves exact target distribution [0.10, 0.30, 0.60].
	target := [f32(0.10), 0.30, 0.60]
	draft_tok := 1
	mut accepted := 0
	mut emitted := [3]int{}
	n := 8000
	for pos in 0 .. n {
		res := point_mass_reject_verify_f32(target, draft_tok, 5, u32(pos), 0xABCD_1234)
		assert res.uniform_used > f32(0.0) && res.uniform_used < f32(1.0)
		assert res.emitted_tok >= 0 && res.emitted_tok < 3
		if res.accepted {
			assert res.emitted_tok == draft_tok
			accepted++
		} else {
			assert res.emitted_tok != draft_tok
		}
		emitted[res.emitted_tok]++
	}
	assert math.abs(f64(accepted) / f64(n) - 0.30) < 0.025
	assert math.abs(f64(emitted[0]) / f64(n) - 0.10) < 0.025
	assert math.abs(f64(emitted[1]) / f64(n) - 0.30) < 0.025
	assert math.abs(f64(emitted[2]) / f64(n) - 0.60) < 0.025
}

fn test_spec_econ_gate_ols_anchor_disable_and_probe() {
	mut g := new_spec_econ_gate()
	assert g.should_draft()

	// Calibrate true linear model: verify_us = 800 + 200 * verify_rows -> W=1 pace = 1000 us.
	mut saw_anchor := false
	for r in 0 .. 32 {
		if g.is_anchor_round() {
			saw_anchor = true
			assert !g.should_draft()
			g.observe(1, 1, 1000.0)
		} else {
			rows := if r % 2 == 0 { 4 } else { 8 }
			g.observe(rows, rows, 800.0 + 200.0 * f64(rows))
		}
	}
	assert saw_anchor
	assert g.ols_valid
	assert math.abs(g.fitted_w1_us() - 1000.0) < 15.0
	assert g.state == .enabled

	// Feed losing rounds (>5% slower than W=1 baseline: 1800 us for 1 token vs 1000 us baseline)
	// until the 64-round window trips the gate to .disabled.
	for _ in 0 .. 64 {
		g.observe(5, 1, 1800.0)
		if g.state == .disabled {
			break
		}
	}
	assert g.state == .disabled
	assert g.off_rounds == 0
	assert !g.should_draft()

	// Run 63 off-rounds: still disabled.
	for _ in 0 .. 63 {
		g.observe(1, 1, 1000.0)
	}
	assert g.state == .disabled
	// 64th off-round transitions into 8-round probe.
	g.observe(1, 1, 1000.0)
	assert g.state == .probing
	assert g.should_draft()
	assert g.probe_rounds_left == 8

	// Probe fails (still >5% loss) -> returns to disabled.
	for _ in 0 .. 8 {
		g.observe(5, 1, 1800.0)
	}
	assert g.state == .disabled

	// Next 64 off-rounds -> probe again, this time winning -> re-enables.
	for _ in 0 .. 64 {
		g.observe(1, 1, 1000.0)
	}
	assert g.state == .probing
	for _ in 0 .. 8 {
		g.observe(5, 4, 1800.0) // 1800 us for 4 tokens vs 4000 us baseline -> big win!
	}
	assert g.state == .enabled
	assert g.should_draft()
}

fn test_hybrid_drafter_arbitrator_edge_probe_hysteresis_and_cooldown() {
	mut arb := new_hybrid_drafter_arbitrator(2048)
	// Below window edge: always cheap, shadow probes rejected.
	assert arb.select_drafter(1024) == .cheap
	assert !arb.trigger_shadow_probe(1024)
	assert arb.observe(1024, .cheap, 1.0) == .cheap

	// Past window edge: seed cheap EWMA at 1.0 tok/ms.
	for _ in 0 .. 5 {
		arb.observe(2100, .cheap, 1.0)
	}
	assert arb.select_drafter(2100) == .cheap

	// Trigger 6-step shadow probe where MTP is only +2% better (< 3% hysteresis) -> no switch.
	assert arb.trigger_shadow_probe(2100)
	for step in 0 .. 6 {
		assert arb.select_drafter(2100) == .mtp, 'step ${step} must probe inactive mtp'
		arb.observe(2100, .mtp, 1.02)
	}
	assert arb.active == .cheap
	assert arb.switches == 0
	assert arb.cooldown_remaining == 24
	assert !arb.trigger_shadow_probe(2100)

	// Drain 24-step cooldown.
	for _ in 0 .. 24 {
		arb.observe(2100, .cheap, 1.0)
	}
	assert arb.cooldown_remaining == 0

	// Trigger 6-step shadow probe where MTP is +25% better (> 3% hysteresis) -> switches to MTP.
	assert arb.trigger_shadow_probe(2100)
	for _ in 0 .. 6 {
		arb.observe(2100, .mtp, 1.25)
	}
	assert arb.active == .mtp
	assert arb.switches == 1
	assert arb.cooldown_remaining == 24
}

fn test_spec_tree_builder_suffix_table_moe_prune_and_dedup() {
	// 1. Greedy DP tree builder beats a naive single-chain of equal budget when rank-1 is strong.
	builder := SpecTreeBuilder{
		max_nodes:     8
		max_depth:     6
		branch_factor: 3
	}
	rank_probs := [0.60, 0.35, 0.05]
	nodes := builder.build(rank_probs)
	assert nodes.len == 8
	assert nodes[0].parent == -1 && nodes[0].depth == 0
	for i := 1; i < nodes.len; i++ {
		assert nodes[i].parent >= 0 && nodes[i].parent < i
		assert nodes[i].depth == nodes[nodes[i].parent].depth + 1
	}
	// Compare against 7-token linear chain expected tokens: sum_{d=1..7} 0.6^d = 1.4580...
	mut chain_exp := 0.0
	mut p := 0.60
	for _ in 0 .. 7 {
		chain_exp += p
		p *= 0.60
	}
	assert spec_tree_expected_tokens(nodes) > chain_exp

	// 2. Lossless MoE leaf pruning keeps unique experts <= 2.0x best chain and preserves best chain.
	// Build a small 6-node tree: root(0), chain 0->1->2 (experts {0,1}), off-chain leaves 3,4,5 (experts {2,3},{4,5},{6,7}).
	moe_nodes := [
		SpecTreeNode{ parent: -1, depth: 0, rank: 0, survival: 1.0 },
		SpecTreeNode{ parent: 0, depth: 1, rank: 0, survival: 0.8 },
		SpecTreeNode{ parent: 1, depth: 2, rank: 0, survival: 0.64 },
		SpecTreeNode{ parent: 0, depth: 1, rank: 1, survival: 0.15 },
		SpecTreeNode{ parent: 0, depth: 1, rank: 2, survival: 0.05 },
		SpecTreeNode{ parent: 1, depth: 2, rank: 1, survival: 0.10 },
	]
	node_experts := [
		[0],
		[0, 1],
		[1],
		[2, 3],
		[4, 5],
		[6, 7],
	]
	pruned := prune_moe_tree_leaves(moe_nodes, node_experts, 2.0)
	assert pruned.best_chain_experts == 2
	assert pruned.unique_experts <= 4
	assert pruned.pruned_count == 2
	// Lowest-survival off-chain leaves (4 and 5) pruned; highest-survival off-chain leaf (3) + best chain (0,1,2) kept!
	assert pruned.kept_indices == [0, 1, 2, 3]
	assert pruned.nodes.len == 4
	assert pruned.nodes[0].parent == -1
	assert pruned.nodes[1].parent == 0
	assert pruned.nodes[2].parent == 1
	assert pruned.nodes[3].parent == 0

	// 3. Order-8 rolling-hash SuffixDraftTable disambiguates longest suffix.
	mut st := new_suffix_draft_table(256)
	// Sequence A ends with [10,20,30,40,50,60,70,80] -> 999
	// Sequence B ends with [11,20,30,40,50,60,70,80] -> 888 (shares order-7 suffix!)
	st.ingest([u32(10), 20, 30, 40, 50, 60, 70, 80, 999, 1000])
	st.ingest([u32(11), 20, 30, 40, 50, 60, 70, 80, 888, 889])
	p_a := st.propose([u32(10), 20, 30, 40, 50, 60, 70, 80], 2)
	p_b := st.propose([u32(11), 20, 30, 40, 50, 60, 70, 80], 2)
	assert p_a == [u32(999), 1000]
	assert p_b == [u32(888), 889]
	assert st.propose([u32(77777)], 4).len == 0

	// 4. Exactly-once step_id StepVerdictDedup cache with bounded eviction.
	mut dedup := new_step_verdict_dedup(3)
	v1 := StepVerdict{ step_id: 101, accepted_count: 3, bonus_token: 42, drafter_tag: rng_stream_mtp }
	got1, applied1 := dedup.commit_once(v1)
	assert applied1 && got1.bonus_token == 42
	// Duplicate step_id with different payload must NOT overwrite and must return applied=false.
	v1_dup := StepVerdict{ step_id: 101, accepted_count: 9, bonus_token: 99, drafter_tag: rng_stream_cheap }
	got2, applied2 := dedup.commit_once(v1_dup)
	assert !applied2 && got2.bonus_token == 42 && got2.accepted_count == 3
	if lk := dedup.lookup(101) {
		assert lk.bonus_token == 42
	} else {
		assert false, 'expected cached step_id 101'
	}
	// Evict step_id 101 after 3 newer commits.
	_, _ = dedup.commit_once(StepVerdict{ step_id: 102, accepted_count: 1, bonus_token: 1 })
	_, _ = dedup.commit_once(StepVerdict{ step_id: 103, accepted_count: 1, bonus_token: 2 })
	_, _ = dedup.commit_once(StepVerdict{ step_id: 104, accepted_count: 1, bonus_token: 3 })
	assert dedup.lookup(101) == none
}

fn test_trim_reasoning_for_advance_h263_oracle_parity() {
	// 1. Empty input stays empty and computes bonus_apply truthfully.
	e0 := trim_reasoning_for_advance(ReasoningAdvanceInput{
		should_fill_bitmask: false
		apply_bitmask:       true
	})
	assert e0.trimmed_token_ids.len == 0
	assert e0.dropped_count == 0
	assert e0.end_token_index == -1
	assert !e0.reasoning_ended && !e0.in_reasoning
	assert e0.bonus_apply_bitmask

	// 2. Explicit reasoning_end_token_index drops [0..idx] inclusive and clamps OOB.
	exp := trim_reasoning_for_advance(ReasoningAdvanceInput{
		all_token_ids:             [u32(10), 11, 12, 13, 14]
		reasoning_end_token_index: 2
		in_reasoning:              true
		should_fill_bitmask:       true
	})
	assert exp.trimmed_token_ids == [u32(13), 14]
	assert exp.dropped_count == 3
	assert exp.end_token_index == 2
	assert exp.reasoning_ended && !exp.in_reasoning
	assert exp.bonus_apply_bitmask

	exp_clamp := trim_reasoning_for_advance(ReasoningAdvanceInput{
		all_token_ids:             [u32(1), 2]
		reasoning_end_token_index: 99
		is_diffusion_llm:          true
		should_fill_bitmask:       true
		apply_bitmask:             true
	})
	assert exp_clamp.trimmed_token_ids.len == 0
	assert exp_clamp.dropped_count == 2
	assert exp_clamp.end_token_index == 1
	assert !exp_clamp.bonus_apply_bitmask // Diffusion LLM always skips bonus bitmask.

	// 3. Split <think>...</think> and [THINK]...[/THINK] blocks across tokens.
	split_xml := trim_reasoning_for_advance(ReasoningAdvanceInput{
		all_token_ids:       [u32(1), 2, 3, 4, 5, 6]
		token_pieces:        ['<th', 'ink>', 'plan', '</th', 'ink>', 'answer']
		should_fill_bitmask: true
	})
	assert split_xml.reasoning_ended && !split_xml.in_reasoning
	assert split_xml.end_token_index == 4
	assert split_xml.dropped_count == 5
	assert split_xml.trimmed_token_ids == [u32(6)]
	assert !split_xml.used_full_delta_fb

	split_br := trim_reasoning_for_advance(ReasoningAdvanceInput{
		all_token_ids: [u32(7), 8, 9, 10]
		token_pieces:  ['[THINK]', 'x', '[/THINK]', 'ok']
		apply_bitmask: true
	})
	assert split_br.reasoning_ended && split_br.end_token_index == 2
	assert split_br.trimmed_token_ids == [u32(10)]
	assert split_br.bonus_apply_bitmask

	// 4. Open <think> without close keeps tokens untouched with in_reasoning=true.
	open_blk := trim_reasoning_for_advance(ReasoningAdvanceInput{
		all_token_ids:       [u32(20), 21, 22]
		token_pieces:        ['<think>', 'still', ' thinking']
		should_fill_bitmask: true
	})
	assert !open_blk.reasoning_ended && open_blk.in_reasoning
	assert open_blk.dropped_count == 0
	assert open_blk.trimmed_token_ids == [u32(20), 21, 22]
	assert open_blk.bonus_apply_bitmask

	// 5. Multi-token marker only visible on full delta falls back to len(all_token_ids) - 1.
	fb := trim_reasoning_for_advance(ReasoningAdvanceInput{
		all_token_ids:       [u32(30), 31, 32]
		delta_text:          '<think>done</think>'
		should_fill_bitmask: true
	})
	assert fb.reasoning_ended && fb.used_full_delta_fb
	assert fb.end_token_index == 2
	assert fb.dropped_count == 3
	assert fb.trimmed_token_ids.len == 0

	// 6. Malformed/partial tags and stray closer outside reasoning.
	part_open := trim_reasoning_for_advance(ReasoningAdvanceInput{
		all_token_ids: [u32(40)]
		token_pieces:  ['<thi']
	})
	assert !part_open.in_reasoning && !part_open.reasoning_ended && part_open.has_partial_open_tag
	part_close := trim_reasoning_for_advance(ReasoningAdvanceInput{
		all_token_ids: [u32(41), 42]
		token_pieces:  ['abc', '</thi']
		in_reasoning:  true
	})
	assert part_close.in_reasoning && !part_close.reasoning_ended && part_close.has_partial_open_tag
	assert part_close.dropped_count == 0
	stray_close := trim_reasoning_for_advance(ReasoningAdvanceInput{
		all_token_ids: [u32(43), 44]
		token_pieces:  ['hello', '</think>']
		in_reasoning:  false
	})
	assert !stray_close.reasoning_ended && stray_close.dropped_count == 0
	assert stray_close.trimmed_token_ids == [u32(43), 44]

	// 7. Nested <think> inside reasoning closes cleanly on </think>.
	nested := trim_reasoning_for_advance(ReasoningAdvanceInput{
		all_token_ids: [u32(50), 51, 52, 53, 54]
		token_pieces:  ['<think>', 'a', '<think>', 'b</think>', 'final']
	})
	assert nested.reasoning_ended && nested.end_token_index == 3
	assert nested.trimmed_token_ids == [u32(54)]

	// 7b. Cross-dialect mismatch: [/THINK] must NOT close <think>, and </think> must NOT close [THINK].
	cross_xml := trim_reasoning_for_advance(ReasoningAdvanceInput{
		all_token_ids: [u32(70), 71, 72, 73, 74]
		token_pieces:  ['<think>', 'a', '[/THINK]', 'b</think>', 'out']
	})
	assert cross_xml.reasoning_ended && cross_xml.end_token_index == 3
	assert cross_xml.trimmed_token_ids == [u32(74)]

	cross_br := trim_reasoning_for_advance(ReasoningAdvanceInput{
		all_token_ids: [u32(80), 81, 82, 83, 84]
		token_pieces:  ['[THINK]', 'a', '</think>', 'b[/THINK]', 'out']
	})
	assert cross_br.reasoning_ended && cross_br.end_token_index == 3
	assert cross_br.trimmed_token_ids == [u32(84)]

	// 7c. Split-token open with delta_text close carries active_dialect end state into fallback.
	split_open_fb := trim_reasoning_for_advance(ReasoningAdvanceInput{
		all_token_ids: [u32(90), 91, 92]
		token_pieces:  ['<th', 'ink>', 'wait']
		delta_text:    '</think>'
	})
	assert split_open_fb.reasoning_ended && split_open_fb.used_full_delta_fb
	assert split_open_fb.end_token_index == 2
	assert split_open_fb.dropped_count == 3

	split_open_wrong_dial := trim_reasoning_for_advance(ReasoningAdvanceInput{
		all_token_ids: [u32(93), 94, 95]
		token_pieces:  ['<th', 'ink>', 'wait']
		delta_text:    '[/THINK]'
	})
	assert !split_open_wrong_dial.reasoning_ended
	assert split_open_wrong_dial.in_reasoning
	assert split_open_wrong_dial.active_dialect == .xml_think
	assert split_open_wrong_dial.dropped_count == 0

	// 8. UTF-8 multi-byte boundaries (CJK, split 4-byte emoji, lone invalid lead byte).
	half_a := [u8(0xf0), 0x9f].bytestr()
	half_b := [u8(0xa7), 0xa0].bytestr()
	utf8_ok := trim_reasoning_for_advance(ReasoningAdvanceInput{
		all_token_ids: [u32(60), 61, 62, 63, 64]
		token_pieces:  ['<think>日本語', half_a, half_b, '</think>', '🧠ok']
	})
	assert utf8_ok.reasoning_ended && utf8_ok.end_token_index == 3
	assert utf8_ok.trimmed_token_ids == [u32(64)]

	lone_lead := [u8(0x3c), 0x74, 0xf0].bytestr() // '<t' + incomplete 4-byte lead
	utf8_part := trim_reasoning_for_advance(ReasoningAdvanceInput{
		all_token_ids: [u32(65)]
		token_pieces:  [lone_lead]
	})
	assert !utf8_part.reasoning_ended && !utf8_part.has_partial_open_tag

	// 9. End-to-end production caller wiring through SpeculationController.execute_pipeline_mode.
	mut sc := new_spec_controller(4, false, false)
	mut sam := replay.new_replay_sam(64)
	out := sc.execute_pipeline_mode(DraftPipelineRequest{
		mode:          .sampling_tree_plan
		sampling_tree: SamplingTreePlanConfig{
			logits:                [f32(1.0), 2.0, 0.5]
			probs:                 [f32(0.2), 0.7, 0.1]
			temperature:           0.0
			draft_tok:             1
			has_reasoning_advance: true
			reasoning_advance:     ReasoningAdvanceInput{
				all_token_ids:       [u32(100), 101, 102]
				token_pieces:        ['<think>x', '</think>', 'yes']
				should_fill_bitmask: true
			}
		}
	}, mut sam) or { panic(err) }
	assert out.executed
	ra := out.sampling_tree.reasoning_advance or { panic('expected reasoning_advance outcome') }
	assert ra.reasoning_ended && ra.dropped_count == 2 && ra.trimmed_token_ids == [u32(102)]
}

fn test_controller_sampling_tree_pipeline_wired() {
	mut sc := new_spec_controller(8, true, true)
	mut sam := replay.new_replay_sam(256)
	sc.observe(.plain, 0, 0, 1.0)
	sc.observe(.dflash, 4, 3, 1.6)
	req := DraftPipelineRequest{
		mode:          .sampling_tree_plan
		sampling_tree: SamplingTreePlanConfig{
			logits:           [f32(0.1), 2.5, 0.3]
			probs:            [f32(0.05), 0.85, 0.10]
			temperature:      f32(0.8)
			top_p:            f32(0.9)
			block_id:         1
			pos:              10
			stream_tag:       rng_stream_target
			seed:             42
			draft_tok:        1
			seq_pos:          2200
			obs_drafter:      .cheap
			obs_tok_per_ms:   1.5
			trigger_shadow:   true
			tree_builder:     SpecTreeBuilder{ max_nodes: 5, max_depth: 3, branch_factor: 2 }
			rank_probs:       [0.7, 0.2]
			node_experts:     [[0], [0, 1], [1], [2, 3], [4, 5]]
			max_expert_ratio: 2.0
			suffix_ingest:    [u32(1), 2, 3, 4, 5]
			suffix_context:   [u32(1), 2, 3]
			suffix_max_len:   2
			verdict:          StepVerdict{ step_id: 55, accepted_count: 2, bonus_token: 9 }
			has_verdict:      true
		}
	}
	out1 := sc.execute_pipeline_mode(req, mut sam) or { panic(err) }
	assert out1.executed
	assert out1.sampling_tree.sampled_tok >= 0 && out1.sampling_tree.sampled_tok < 3
	assert out1.sampling_tree.top_p_kept.len >= 1
	assert out1.sampling_tree.shadow_started
	assert out1.sampling_tree.selected_drafter == .mtp
	assert out1.sampling_tree.tree_nodes.len == 5
	assert out1.sampling_tree.tree_expected_tok > 0.0
	assert out1.sampling_tree.moe_pruned.unique_experts <= 2 * out1.sampling_tree.moe_pruned.best_chain_experts
	assert out1.sampling_tree.suffix_draft == [u32(4), 5]
	assert out1.sampling_tree.verdict_applied

	// Second call with same step_id returns verdict_applied == false.
	out2 := sc.execute_pipeline_mode(req, mut sam) or { panic(err) }
	assert !out2.sampling_tree.verdict_applied
}

fn test_filter_top_p_nucleus_f32_lossless_parity_with_full_sort() {
	mut probs := []f32{len: 100, init: f32(0.04 / 96.0)}
	probs[0] = f32(0.45)
	probs[1] = f32(0.30)
	probs[2] = f32(0.15)
	probs[3] = f32(0.06)

	for tp in [f32(0.0), f32(0.50), f32(0.85), f32(0.90), f32(0.95), f32(1.0)] {
		got_probs, got_idx := filter_top_p_nucleus_f32(probs, tp)
		// Naive full-vocab sort oracle (no pre-filter).
		mut all_idx := []int{len: probs.len, init: index}
		all_idx.sort_with_compare(fn [probs] (a &int, b &int) int {
			pa := probs[*a]
			pb := probs[*b]
			if pa > pb {
				return -1
			}
			if pa < pb {
				return 1
			}
			return if *a < *b {
				-1
			} else if *a > *b {
				1
			} else {
				0
			}
		})
		mut total := f32(0.0)
		for p in probs {
			total += p
		}
		mut exp_idx := []int{}
		mut acc := f32(0.0)
		for i in all_idx {
			exp_idx << i
			acc += probs[i]
			if acc >= tp * total {
				break
			}
		}
		assert got_idx == exp_idx, 'top_p=${tp}: got ${got_idx}, want ${exp_idx}'
		assert got_probs.len == probs.len
		mut sum_out := f32(0.0)
		for i in 0 .. probs.len {
			sum_out += got_probs[i]
			if i in exp_idx {
				want_p := probs[i] / acc
				assert math.abs(f64(got_probs[i] - want_p)) < 1e-6
			} else {
				assert got_probs[i] == f32(0.0)
			}
		}
		assert math.abs(f64(sum_out) - 1.0) < 1e-5
	}
}

fn test_spec_econ_gate_fitted_w1_uses_intercept_and_slope() {
	g := SpecEconGate{
		ols_valid:    true
		intercept_us: 40.0
		slope_us:     12.5
		w1_pace_us:   999.0
	}
	assert g.fitted_w1_us() == 52.5

	// When OLS sum is <= 0.0, positive w1_pace_us is returned before anchor EMA fallback.
	g_pace := SpecEconGate{
		ols_valid:     true
		intercept_us:  -10.0
		slope_us:      10.0
		w1_pace_us:    64.0
		anchor_obs:    1
		anchor_ema_us: 77.0
	}
	assert g_pace.fitted_w1_us() == 64.0

	// Zero OLS sum and zero w1_pace_us fall back to anchor EMA.
	g0 := SpecEconGate{
		ols_valid:     true
		intercept_us:  -10.0
		slope_us:      10.0
		w1_pace_us:    0.0
		anchor_obs:    1
		anchor_ema_us: 77.0
	}
	assert g0.fitted_w1_us() == 77.0
}
