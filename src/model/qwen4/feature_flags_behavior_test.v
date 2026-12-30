// Scope: Behavioral tests for default-off model/efficiency flags from runtime_config.
// Targets: spec_tree_enabled, dflash_block2_enabled, dflash_mlp_fp8, async_attn_enabled, photon_enabled, gdn_state_int8, loop_cd_enabled.
// Invariants: disabled flags reject/skip accelerated branches; graph keys distinguish flag state; loop-CD early-exit/credit boundaries exact; photon compression only when enabled and past thresholds.
// Roofline: host-only pure/state tests, O(1) per helper call, zero device allocations.
module qwen4

import config
import contracts
import cuda
import kv.codecs
import model.dflash
import model.qwen4.infra
import model.qwen4.runtime as q4rt

fn spec_tree_call(spec_tree_enabled bool, kv_codec string, is_dry bool, is_prefill bool, draft_len int, parents_len int, loop_passes int, want_logprobs bool, logit_bias_len int, has_grammar bool, temp f32, eff_temp f32, rep_pen f32, pres_pen f32, freq_pen f32, has_think_ctrl bool, in_thinking bool, think_budget int, think_used int, batch_len int) bool {
	return dflash.should_dispatch_dflash_tree_verify(spec_tree_enabled, kv_codec, is_dry, is_prefill,
		draft_len, parents_len, loop_passes, want_logprobs, logit_bias_len, has_grammar, temp,
		eff_temp, rep_pen, pres_pen, freq_pen, has_think_ctrl, in_thinking, think_budget,
		think_used, batch_len)
}

fn test_spec_tree_enabled_dispatch_branches_and_early_skip() {
	// Baseline accepted: greedy nvfp4/tree_verify with 2..15 matching drafts.
	assert dflash.should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 2, 2, 1, false, 0,
		false, 0.0, 0.0, 1.0, 0.0, 0.0, false, false, 0, 0, 1)
	assert dflash.should_dispatch_dflash_tree_verify(true, 'tree_verify', false, false, 15, 15, 1,
		false, 0, false, 0.0, 0.0, 1.0, 0.0, 0.0, false, false, 0, 0, 4)
	// Disabled flag always rejects.
	assert !dflash.should_dispatch_dflash_tree_verify(false, 'nvfp4', false, false, 2, 2, 1, false, 0,
		false, 0.0, 0.0, 1.0, 0.0, 0.0, false, false, 0, 0, 1)
	// Codec, dry-run, prefill, draft bounds, batch bounds, loop passes, logprobs/bias/grammar.
	assert !dflash.should_dispatch_dflash_tree_verify(true, 'fp16', false, false, 2, 2, 1, false, 0,
		false, 0.0, 0.0, 1.0, 0.0, 0.0, false, false, 0, 0, 1)
	assert !dflash.should_dispatch_dflash_tree_verify(true, 'nvfp4', true, false, 2, 2, 1, false, 0,
		false, 0.0, 0.0, 1.0, 0.0, 0.0, false, false, 0, 0, 1)
	assert !dflash.should_dispatch_dflash_tree_verify(true, 'nvfp4', false, true, 2, 2, 1, false, 0,
		false, 0.0, 0.0, 1.0, 0.0, 0.0, false, false, 0, 0, 1)
	assert !dflash.should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 1, 1, 1, false, 0,
		false, 0.0, 0.0, 1.0, 0.0, 0.0, false, false, 0, 0, 1)
	assert !dflash.should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 16, 16, 1, false, 0,
		false, 0.0, 0.0, 1.0, 0.0, 0.0, false, false, 0, 0, 1)
	assert !dflash.should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 3, 2, 1, false, 0,
		false, 0.0, 0.0, 1.0, 0.0, 0.0, false, false, 0, 0, 1)
	assert !dflash.should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 2, 2, 2, false, 0,
		false, 0.0, 0.0, 1.0, 0.0, 0.0, false, false, 0, 0, 1)
	assert !dflash.should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 2, 2, 1, true, 0,
		false, 0.0, 0.0, 1.0, 0.0, 0.0, false, false, 0, 0, 1)
	assert !dflash.should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 2, 2, 1, false, 1,
		false, 0.0, 0.0, 1.0, 0.0, 0.0, false, false, 0, 0, 1)
	assert !dflash.should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 2, 2, 1, false, 0,
		true, 0.0, 0.0, 1.0, 0.0, 0.0, false, false, 0, 0, 1)
	assert !dflash.should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 2, 2, 1, false, 0,
		false, 0.0, 0.0, 1.1, 0.0, 0.0, false, false, 0, 0, 1)
	assert !dflash.should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 2, 2, 1, false, 0,
		false, 0.0, 0.0, 1.0, 0.1, 0.0, false, false, 0, 0, 1)
	// Non-greedy temperatures reject.
	assert !dflash.should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 2, 2, 1, false, 0,
		false, 0.5, 0.5, 1.0, 0.0, 0.0, false, false, 0, 0, 1)
	assert !dflash.should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 2, 2, 1, false, 0,
		false, 0.0, 0.5, 1.0, 0.0, 0.0, false, false, 0, 0, 1)
	// Thinking-control suppression only when in thinking and remaining budget <= 16.
	assert !dflash.should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 2, 2, 1, false, 0,
		false, 0.0, 0.0, 1.0, 0.0, 0.0, true, true, 100, 84, 1)
	assert dflash.should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 2, 2, 1, false, 0,
		false, 0.0, 0.0, 1.0, 0.0, 0.0, true, true, 100, 83, 1)
	assert dflash.should_dispatch_dflash_tree_verify(true, 'nvfp4', false, false, 2, 2, 1, false, 0,
		false, 0.0, 0.0, 1.0, 0.0, 0.0, true, false, 100, 99, 1)
	assert spec_tree_call(true, 'tree_verify', false, false, 2, 2, 1, false, 0, false, 0.0, 0.0,
		1.0, 0.0, 0.0, false, false, 0, 0, 1)

	// Model-level early skip: disabled or <2 draft tokens returns empty without touching GPU.
	mut ar_off := &q4rt.Qwen4Arenas{}
	mut m_off := Qwen4ExpModel{
		arenas:    ar_off
		slot_bank: &q4rt.Qwen4SlotBank{
			arenas: ar_off
		}
		cfg:       config.RuntimeConfig{
			spec_tree_enabled: false
		}
	}
	mut draft_toks := [u32(1), u32(2), u32(3)]
	mut draft_parents := [i32(0), i32(0), i32(1)]
	mut block_table := [i32(0)]
	toks_off, bonus_off, parents_off := m_off.verify_dflash_tree_step(0, u32(5), draft_toks, draft_parents, 10, block_table, true) or { panic(err) }
	assert toks_off.len == 0
	assert bonus_off == u32(0)
	assert parents_off.len == 0
	mut ar_on := &q4rt.Qwen4Arenas{}
	mut m_on := Qwen4ExpModel{
		arenas:    ar_on
		slot_bank: &q4rt.Qwen4SlotBank{
			arenas: ar_on
		}
		cfg:       config.RuntimeConfig{
			spec_tree_enabled: true
		}
	}
	mut one_tok := [u32(1)]
	mut no_parents := []i32{}
	toks_one, bonus_one, parents_one := m_on.verify_dflash_tree_step(0, u32(5), one_tok, no_parents, 10, block_table, true) or { panic(err) }
	assert toks_one.len == 0
	assert bonus_one == u32(0)
	assert parents_one.len == 0
}

fn test_dflash_block2_and_mlp_fp8_flag_behavior() {
	// Explicit config toggles drive the drafter flags independently of the shipped default.
	mut cfg_off := config.RuntimeConfig{
		dflash_block2_enabled: false
		dflash_mlp_fp8:        false
	}
	assert cfg_off.dflash_block2_enabled == false
	assert cfg_off.dflash_mlp_fp8 == false
	cfg_on := config.RuntimeConfig{
		dflash_block2_enabled: true
		dflash_mlp_fp8:        true
	}
	assert cfg_on.dflash_block2_enabled == true
	assert cfg_on.dflash_mlp_fp8 == true

	// Block-2 joint-confidence gate: empty, non-positive, boundary, high and low.
	assert !dflash.dflash_should_chain_block2([]f32{}, 0.75)
	assert !dflash.dflash_should_chain_block2([f32(0.0), f32(0.9)], 0.0)
	assert !dflash.dflash_should_chain_block2([f32(0.9), f32(-0.1)], 0.0)
	assert dflash.dflash_should_chain_block2([f32(0.5), f32(0.5)], 0.25)
	assert !dflash.dflash_should_chain_block2([f32(0.5), f32(0.5)], 0.26)
	assert dflash.dflash_should_chain_block2([f32(0.9), f32(0.95)], 0.8)
	assert !dflash.dflash_should_chain_block2([f32(0.9), f32(0.95)], 0.9)
	assert dflash.dflash_should_chain_block2([f32(1.0), f32(1.0)], 1.0)

	// MLP fp8 toggle invalidates only mismatched graph entries and is idempotent on same value.
	mut d := dflash.DFlashDrafter{}
	d.graph_chain_ready[0][0] = true
	d.graph_chain_mlp_fp8[0][0] = false
	d.graph_fused_chain_ok[3][0] = true
	d.graph_fused_chain_mlp_fp8[3][0] = false
	d.graph_tree_ready[1] = true
	d.graph_tree_mlp_fp8[1] = false
	// Same value (false) keeps all matching existing entries.
	d.set_mlp_fp8_enabled(false)
	assert !d.mlp_fp8_enabled
	assert d.graph_chain_ready[0][0]
	assert d.graph_fused_chain_ok[3][0]
	assert d.graph_tree_ready[1]
	// Enabling invalidates entries recorded with false.
	d.set_mlp_fp8_enabled(true)
	assert d.mlp_fp8_enabled
	assert !d.graph_chain_ready[0][0]
	assert !d.graph_fused_chain_ok[3][0]
	assert !d.graph_tree_ready[1]
	// A true-recorded entry survives a same-value toggle to true, then is invalidated on false.
	d.graph_chain_ready[2][1] = true
	d.graph_chain_mlp_fp8[2][1] = true
	d.set_mlp_fp8_enabled(true)
	assert d.graph_chain_ready[2][1]
	d.set_mlp_fp8_enabled(false)
	assert !d.mlp_fp8_enabled
	assert !d.graph_chain_ready[2][1]
}

fn test_async_attn_enabled_graph_gate_and_bsz_rejection() {
	// Graph eligibility rejects async_attn regardless of other satisfied conditions.
	assert !q4rt.can_use_cuda_graph_for_rows(1, 1, 8, false, false, false, false, true, true, false,
		false, false, false)
	assert q4rt.can_use_cuda_graph_for_rows(1, 1, 8, false, false, false, false, false, true, false,
		false, false, false)
	assert !q4rt.can_use_cuda_graph_for_rows(1, 1, 8, false, true, false, false, false, true, false,
		false, false, false)
	assert q4rt.can_use_cuda_graph_for_rows(4, 1, 8, false, false, false, false, false, true, false,
		false, false, false)
	// Forward step with async_attn + bsz>1 is cleanly inactive (no hard error).
	mut m_on := Qwen4ExpModel{
		arenas: &q4rt.Qwen4Arenas{}
		cfg:    config.RuntimeConfig{
			async_attn_enabled: true
		}
	}
	mut m_off := Qwen4ExpModel{
		arenas: &q4rt.Qwen4Arenas{}
		cfg:    config.RuntimeConfig{
			async_attn_enabled: false
		}
	}
	mut on_ok := true
	_ = m_on.forward_step(&infra.ForwardBatch{
		token_ids: [u32(1), 2]
		seq_lens:  [i32(1), 1]
		positions: [i32(0), 0]
		dry_run:   true
	}) or {
		on_ok = false
		infra.ForwardResult{}
	}
	mut off_ok := true
	_ = m_off.forward_step(&infra.ForwardBatch{
		token_ids: [u32(1), 2]
		seq_lens:  [i32(1), 1]
		positions: [i32(0), 0]
		dry_run:   true
	}) or {
		off_ok = false
		infra.ForwardResult{}
	}
	assert on_ok, 'async_attn_enabled bsz=2 should be inactive, not an error'
	assert off_ok
	// Graph eligibility for the effective per-step async flag rejects graph replay.
	assert !q4rt.can_use_cuda_graph_for_rows(2, 2, 8, false, false, false, false, true, true, false,
		false, false, false)
}

fn test_photon_enabled_hierarchy_and_plan_behavior() {
	rows := 4096
	off_cfg := codecs.PhotonConfig{
		enabled: false
	}
	assert off_cfg.compressed_row_count(rows) == rows
	assert !off_cfg.should_compress_prefill(rows)
	assert !off_cfg.should_compress_at_layer(100, rows)
	mut h_off := codecs.new_photon_hierarchy(off_cfg)
	h_off.advance(rows)
	assert h_off.total_tokens == rows
	assert h_off.l1_tokens == 0 && h_off.l2_tokens == 0
	assert h_off.effective_decode_kv_tokens() == rows
	assert h_off.bandwidth_savings_ratio() == f32(1.0)

	on_cfg := codecs.PhotonConfig{
		enabled: true
	}
	compressed := on_cfg.compressed_row_count(rows)
	assert compressed > 0 && compressed < rows
	assert on_cfg.should_compress_prefill(rows)
	assert on_cfg.should_compress_at_layer(on_cfg.compress_after_layer, rows)
	assert !on_cfg.should_compress_at_layer(on_cfg.compress_after_layer - 1, rows)
	mut h_on := codecs.new_photon_hierarchy(on_cfg)
	h_on.advance(rows)
	assert h_on.total_tokens == rows
	assert h_on.l1_tokens > 0 && h_on.l2_tokens > 0
	eff := h_on.effective_decode_kv_tokens()
	assert eff > 0 && eff < rows
	assert h_on.bandwidth_savings_ratio() > f32(1.0)
	// Below l0 window no compression rows are dropped.
	mut small_cfg := codecs.PhotonConfig{
		enabled: true
	}
	assert small_cfg.compressed_row_count(512) == 512
	assert !small_cfg.should_compress_prefill(512)

	// Photon v3 plan: disabled layout is identity; enabled compresses middle and keeps exact layers.
	v3_off := codecs.PhotonV3Config{
		enabled: false
	}
	plan_off := codecs.plan_photon_v3_prefill(4096, v3_off)
	assert plan_off.exact_prefix_end == 4096
	assert plan_off.compressed_chunks == 0
	assert plan_off.exact_tail_start == 4096
	assert plan_off.effective_kv_tokens == 4096
	assert v3_off.is_exact_layer(0)
	assert v3_off.is_exact_layer(99)
	v3_on := codecs.PhotonV3Config{
		enabled: true
		pinned_system_tokens: 128
	}
	plan_on := codecs.plan_photon_v3_prefill(4096, v3_on)
	assert plan_on.exact_prefix_end == 128
	assert plan_on.compressed_chunks > 0
	assert plan_on.effective_kv_tokens < 4096
	assert plan_on.effective_kv_tokens > 0
	assert v3_on.is_exact_layer(0)
	assert v3_on.is_exact_layer(2)
	assert !v3_on.is_exact_layer(3)
}

fn test_gdn_state_int8_and_loop_cd_graph_key_discrimination() {
	base := cuda.GraphBucketKey{
		bucket_rows:   4
		max_seq_pages: 16
		kv_codec:      'nvfp4'
	}
	key_off := base.str_key()
	d := cuda.GraphBucketKey{
		bucket_rows:   4
		max_seq_pages: 16
		kv_codec:      'nvfp4'
		gdn_state_int8: true
	}
	key_i8 := d.str_key()
	assert key_i8 != key_off
	assert key_i8.contains(':gi8')
	assert !key_off.contains(':gi8')
	// gdn_state_f16 is a separate key dimension from int8.
	f16 := cuda.GraphBucketKey{
		bucket_rows:    4
		max_seq_pages:  16
		kv_codec:       'nvfp4'
		gdn_state_f16:  true
		gdn_state_int8: true
	}
	assert f16.str_key().contains(':gi8')
	assert f16.str_key().contains(':gf16')
	assert f16.str_key() != key_i8

	// Loop-CD flag and loop pass count participate in graph cache keys.
	lcd_off := cuda.GraphBucketKey{
		bucket_rows:   4
		max_seq_pages: 16
		kv_codec:      'nvfp4'
		loop_passes:   2
	}
	lcd_on := cuda.GraphBucketKey{
		bucket_rows:    4
		max_seq_pages:  16
		kv_codec:       'nvfp4'
		loop_passes:    2
		loop_cd_enabled: true
	}
	assert lcd_on.str_key().contains(':lcd')
	assert !lcd_off.str_key().contains(':lcd')
	assert lcd_on.str_key() != lcd_off.str_key()
	assert lcd_on.str_key().contains(':lp2')
}

fn test_graph_bucket_key_all_new_fields_discriminate() {
	base := cuda.GraphBucketKey{
		bucket_rows:   4
		max_seq_pages: 16
	}
	base_str := base.str_key()
	base_shape := base.shape_key()
	variants := [
		cuda.GraphBucketKey{
			...base
			lm_head_screen: true
		},
		cuda.GraphBucketKey{
			...base
			moe_conf_topk: true
		},
		cuda.GraphBucketKey{
			...base
			moe_conf_thresh: f32(0.25)
		},
		cuda.GraphBucketKey{
			...base
			moe_budget_tokens: 128
		},
		cuda.GraphBucketKey{
			...base
			moe_budget_tokens: 128
			moe_budget_rows:   6
		},
		cuda.GraphBucketKey{
			...base
			moe_budget_tokens: 128
			moe_budget_rows:   6
			moe_budget_top_k:  8
		},
		cuda.GraphBucketKey{
			...base
			moe_budget_tokens:      128
			moe_budget_rows:        6
			moe_budget_top_k:       8
			moe_budget_root_stride: 3
		},
		cuda.GraphBucketKey{
			...base
			aqua_active: true
		},
		cuda.GraphBucketKey{
			...base
			sgf_active: true
		},
		cuda.GraphBucketKey{
			...base
			lora_id: 'adapter_a'
		},
	]
	mut seen_str := map[string]bool{}
	mut seen_shape := map[string]bool{}
	seen_str[base_str] = true
	seen_shape[base_shape] = true
	for v in variants {
		sk := v.str_key()
		shk := v.shape_key()
		assert sk != base_str
		assert shk != base_shape
		assert sk !in seen_str
		assert shk !in seen_shape
		seen_str[sk] = true
		seen_shape[shk] = true
	}
	lora_b := cuda.GraphBucketKey{
		...base
		lora_id: 'adapter_b'
	}
	assert lora_b.str_key() !in seen_str
	assert lora_b.shape_key() !in seen_shape
}

fn test_loop_cd_enabled_state_machine_boundaries() {
	// Default loop_passes is 1 (loop-CD inactive unless explicitly raised).
	def_cfg := config.RuntimeConfig{}
	assert def_cfg.loop_passes == 1
	assert def_cfg.loop_cd_enabled == false

	// Credit-based continuation across passes until max_passes.
	mut s := contracts.new_loop_cd_state(3, 1, f32(0.02), f32(0.92))
	assert s.max_passes == 3 && s.min_passes == 1
	assert s.credits == f32(2.0)
	assert s.should_continue(0, f32(0.5), f32(0.1))
	assert s.passes_run == 1
	assert !s.early_exited
	assert s.should_continue(1, f32(0.5), f32(0.1))
	assert s.passes_run == 2
	assert !s.early_exited
	assert !s.should_continue(2, f32(0.5), f32(0.1))
	assert s.passes_run == 3

	// Converged hidden state + high confidence exits early.
	mut conv := contracts.new_loop_cd_state(4, 1, f32(0.02), f32(0.92))
	assert !conv.should_continue(0, f32(0.02), f32(0.92))
	assert conv.early_exited
	// Boundary just outside convergence keeps running.
	mut conv_edge := contracts.new_loop_cd_state(4, 1, f32(0.02), f32(0.92))
	assert conv_edge.should_continue(0, f32(0.0201), f32(0.92))
	assert conv_edge.should_continue(1, f32(0.01), f32(0.919))
	// min_passes forces at least min passes even when converged.
	mut min2 := contracts.new_loop_cd_state(4, 2, f32(0.02), f32(0.92))
	assert min2.should_continue(0, f32(0.0), f32(1.0))
	assert min2.passes_run == 1
	assert !min2.early_exited
	assert !min2.should_continue(1, f32(0.0), f32(1.0))
	assert min2.early_exited
	// Invalid max/min clamp safely to 1 pass.
	mut clamped := contracts.new_loop_cd_state(0, 5, f32(0.02), f32(0.92))
	assert clamped.max_passes == 1 && clamped.min_passes == 1
	assert !clamped.should_continue(0, f32(0.0), f32(1.0))
	// Probability clamping: top_prob >1 and <0 stay finite, credits decrease.
	mut prob := contracts.new_loop_cd_state(6, 1, f32(0.01), f32(0.92))
	c0 := prob.credits
	assert prob.should_continue(0, f32(0.5), f32(2.0))
	assert prob.credits < c0
	c1 := prob.credits
	assert prob.should_continue(1, f32(0.5), f32(-1.0))
	assert prob.credits < c1
}
