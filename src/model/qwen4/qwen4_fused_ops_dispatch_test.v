// Scope: Unarmed and null-pointer safety guards for Qwen4 fused-op GPU dispatchers.
// Targets: dispatch_fused_quant_exl3, dispatch_fused_moe_gdn_lru, dispatch_fused_norm_lora_gumbel, and cumulant trie.
// Invariants: mode 0 and armed modes 1..8 with null pointers return 0 without launching kernels.
module qwen4

import cuda
import model.adapters
import model.qwen4.dispatch
import model.qwen4.runtime as q4rt
import kv.codecs
import kv.core
import loader.manifest
import loader.runtime
import math

fn test_fused_ops_dispatch_unarmed_noops() {
	s := cuda.Stream(unsafe { nil })
	assert dispatch.dispatch_fused_quant_exl3(&dispatch.FusedQuantExl3Args{}, s) == 0
	assert dispatch.dispatch_fused_moe_gdn_lru(&dispatch.FusedMoeGdnLruArgs{}, s) == 0
	assert dispatch.dispatch_fused_norm_lora_gumbel(&dispatch.FusedNormLoraGumbelArgs{}, s) == 0
	assert dispatch.dispatch_fused_cumulant_trie(&dispatch.FusedCumulantTrieArgs{}, s) == 0

	// Armed modes with null pointers safely fall through to 0 without launching.
	for mode in 1 .. 9 {
		assert dispatch.dispatch_fused_quant_exl3(&dispatch.FusedQuantExl3Args{ mode: mode }, s) == 0
		assert dispatch.dispatch_fused_moe_gdn_lru(&dispatch.FusedMoeGdnLruArgs{ mode: mode }, s) == 0
		assert dispatch.dispatch_fused_norm_lora_gumbel(&dispatch.FusedNormLoraGumbelArgs{ mode: mode }, s) == 0
		assert dispatch.dispatch_fused_cumulant_trie(&dispatch.FusedCumulantTrieArgs{ mode: mode }, s) == 0
	}

	mut m := Qwen4ExpModel{}
	m.cfg.kv_codec = 'fused_exl3_quant'
	m.fused_ops_step_dispatch(1, 1, false, true)
	assert m.cfg.kv_codec == 'fused_exl3_quant'
	assert m.act.d_token_ids == unsafe { nil }
	assert m.act.normed == unsafe { nil }
	assert m.act.residual == unsafe { nil }
	assert m.act.hidden == unsafe { nil }
	assert m.act.d_expert_ids == unsafe { nil }
	assert m.streams.compute == unsafe { nil }
	m.fused_ops_step_dispatch(0, 1, false, false)
	assert m.act.hidden == unsafe { nil }
	assert m.streams.compute == unsafe { nil }

	// Mode 1 dependency contract must reject half-configured dep_target/counter/epoch fail-closed.
	dummy_x := voidptr(u64(0x1000))
	mut dummy_ws := f32(0.0)
	mut dummy_cnt := i32(0)
	assert dispatch.dispatch_fused_norm_lora_gumbel(&dispatch.FusedNormLoraGumbelArgs{
		mode:          1
		x:             dummy_x
		w_folded:      dummy_x
		d_workspace:   &dummy_ws
		y:             dummy_x
		rows:          1
		k_dim:         16
		n_dim:         16
		split_k:       1
		dep_target:    1
		d_dep_counter: unsafe { nil }
		epoch:         1
	}, s) == cuda.es_err_invalid_arg
	assert dispatch.dispatch_fused_norm_lora_gumbel(&dispatch.FusedNormLoraGumbelArgs{
		mode:          1
		x:             dummy_x
		w_folded:      dummy_x
		d_workspace:   &dummy_ws
		y:             dummy_x
		rows:          1
		k_dim:         16
		n_dim:         16
		split_k:       1
		dep_target:    0
		d_dep_counter: &dummy_cnt
		epoch:         1
	}, s) == cuda.es_err_invalid_arg
	assert dispatch.dispatch_fused_norm_lora_gumbel(&dispatch.FusedNormLoraGumbelArgs{
		mode:          1
		x:             dummy_x
		w_folded:      dummy_x
		d_workspace:   &dummy_ws
		y:             dummy_x
		rows:          1
		k_dim:         16
		n_dim:         16
		split_k:       1
		dep_target:    1
		d_dep_counter: &dummy_cnt
		epoch:         0
	}, s) == cuda.es_err_invalid_arg

	// Cooperative mode 3 must reject CUDA stream capture before calling kernel launch.
	assert dispatch.ext_dispatch_moe_sm120_mma_pdl(&dispatch.ExtMoeSm120Args{
		mode:               3
		sm_arch:            120
		stream_capturing:   true
		x_f16:              dummy_x
		norm_w_f16:         dummy_x
		gate_w_f16:         dummy_x
		up_w_f16:           dummy_x
		down_w_f16:         dummy_x
		out_f16:            dummy_x
		scratch_inter_f32:  &dummy_ws
		sentinel_epoch_buf: unsafe { &u32(&dummy_cnt) }
		rows:               1
		hidden_dim:         16
		inter_dim:          16
		step_epoch:         1
	}, s) == cuda.es_err_unsupported

	// Analytical FP64 parity for fold_rmsnorm_into_linear_f16: W_folded[r, c] = W[r, c] * gamma[c].
	gamma := [f32(1.5), f32(-0.5), f32(2.0), f32(0.25)]
	mut w_f16 := []u16{len: 8}
	for i := 0; i < 8; i++ {
		w_f16[i] = adapters.f32_to_f16_bits(f32(i + 1) * f32(0.5))
	}
	folded := dispatch.fold_rmsnorm_into_linear_f16(gamma, w_f16, 2, 4) or { panic(err.msg()) }
	for r := 0; r < 2; r++ {
		for c := 0; c < 4; c++ {
			got := adapters.f16_bits_to_f32(folded[r * 4 + c])
			want := f32(f64(adapters.f16_bits_to_f32(w_f16[r * 4 + c])) * f64(gamma[c]))
			assert math.abs(f64(got - want)) <= 1e-3
		}
	}
	if _ := dispatch.fold_rmsnorm_into_linear_f16([f32(math.nan()), 1.0, 1.0, 1.0], w_f16, 2, 4) {
		assert false, 'NaN gamma must fail closed'
	}

	// Default-OFF L4 hooks are no-ops; opt-in exercises tomography, wavefront budget, and tombstones.
	mut ml := Qwen4ExpModel{
		manifest: manifest.ModelManifest{
			cfg: manifest.ModelConfig{
				num_key_value_heads: 2
				eos_token_id:        10
			}
		}
		qsa_layers:    [0, 1, 2, 3]
		tomography_rt: core.new_radix_tree()
	}
	assert (ml.run_optional_l4_step_hooks(4, 16, [u32(1), 2, 3, 4], 0, 0) or { panic(err.msg()) }) == ''
	ml.cfg.radix_tomography_refresh_interval = 4
	ml.cfg.kv_wavefront_budget_enabled = true
	ml.cfg.think_tombstone_rope_enabled = true
	note := ml.run_optional_l4_step_hooks(6, 64, [u32(5), 11, 20, 21, 12, 6], 0, 0) or {
		panic(err.msg())
	}
	assert note.contains('tomo_refresh=1')
	assert note.contains('wf_budget=')
	assert note.contains('tomb_skipped=no_think_markers')
	note_explicit := ml.run_optional_l4_step_hooks(6, 64, [u32(5), 11, 20, 21, 12, 6], u32(11),
		u32(12)) or { panic(err.msg()) }
	assert note_explicit.contains('tomb_live=4,tomb_spill=0')
	tomo_refresh := ml.plan_tomography_refresh_step(0, 4, 2) or { panic(err.msg()) }
	assert tomo_refresh.len == 1
	ts_exp, rp_exp := codecs.compact_think_spans_with_tombstones([u32(5), 11, 20, 21, 12, 6],
		u32(11), u32(12), 3, ml.cfg.think_tombstone_rope_enabled) or { panic(err.msg()) }
	assert ts_exp.closed_spans == 1
	assert ts_exp.live_erased_tokens == 4
	assert rp_exp == [0, 1]

	// coupled_probs_from_logits normalizes to 1.0 and preserves argmax ordering.
	cp := q4rt.coupled_probs_from_logits([f32(1.0), 3.0, 2.0], f32(1.0))
	assert cp.len == 3
	assert cp[1] > cp[2] && cp[2] > cp[0]
	assert math.abs((cp[0] + cp[1] + cp[2]) - 1.0) <= 1e-12

	// resolve_coupled_tree_verify_step uses per-node rows when len == toks.len * vocab_size,
	// and falls back cleanly to greedy verify on mismatched shape.
	toks := [u32(0), 2]
	parents := [i32(-1), 0]
	// Node 0 strongly favors token 2 (accepts child node 1); node 1 strongly favors token 3 (bonus).
	per_node_logits := [
		f32(-20.0), -20.0, 20.0, -20.0,
		f32(-20.0), -20.0, -20.0, 20.0,
	]
	c_path, c_acc, c_bonus, c_used := q4rt.resolve_coupled_tree_verify_step(toks, parents,
		[i32(1), 1], per_node_logits, 4, f32(1.0), 7)
	assert c_used
	assert c_path == [i32(0), 1]
	assert c_acc == [u32(2)]
	assert c_bonus == u32(3)

	// Mismatched candidate_logits length (4 != 2 * 4) must fall back to greedy verify.
	f_path, f_acc, f_bonus, f_used := q4rt.resolve_coupled_tree_verify_step(toks, parents,
		[i32(2), 1], [f32(0.0), 0.0, 0.0, 0.0], 4, f32(1.0), 7)
	assert !f_used
	assert f_path == [i32(0), 1]
	assert f_acc == [u32(2)]
	assert f_bonus == u32(1)
}

fn test_load_folded_norm_lora_weights_dry_run() {
	mut ml := Qwen4ExpModel{
		device_arena: runtime.DeviceArena{
			dry_run: true
		}
	}
	gamma := [f32(1.25), f32(-0.75)]
	w_f16 := [
		adapters.f32_to_f16_bits(f32(2.0)),
		adapters.f32_to_f16_bits(f32(4.0)),
		adapters.f32_to_f16_bits(f32(-1.0)),
		adapters.f32_to_f16_bits(f32(3.0)),
	]
	folded := dispatch.load_folded_norm_lora_weights(mut ml.fused_lora, ml.device_arena.dry_run, ml.streams.compute, fn [mut ml] () { ml.graph_runner.invalidate_captured() }, gamma, w_f16, 2, 2, 4) or { panic(err.msg()) }
	assert folded.len == 4
	for r := 0; r < 2; r++ {
		for c := 0; c < 2; c++ {
			got := adapters.f16_bits_to_f32(folded[r * 2 + c])
			want := f32(f64(adapters.f16_bits_to_f32(w_f16[r * 2 + c])) * f64(gamma[c]))
			assert math.abs(f64(got - want)) <= 1e-3
		}
	}
	assert ml.fused_lora.w_folded == unsafe { nil }
	if _ := dispatch.load_folded_norm_lora_weights(mut ml.fused_lora, ml.device_arena.dry_run, ml.streams.compute, fn [mut ml] () { ml.graph_runner.invalidate_captured() }, [f32(math.nan()), f32(1.0)], w_f16, 2, 2, 4) {
		assert false, 'NaN gamma must fail closed in load_folded_norm_lora_weights'
	}
	ctx := ml.dispatch_ctx()
	dispatch.maybe_load_folded_norm_lora_at_boot(&ctx, mut ml.fused_lora, true) or { panic(err) }
	assert ml.fused_lora.w_folded == unsafe { nil }
}
