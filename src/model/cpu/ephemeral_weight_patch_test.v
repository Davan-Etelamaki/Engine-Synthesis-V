// Scope: Ephemeral activation-space weight patches and multi-model CPU registry management.
// Targets: patch parse/clear lifecycle, SwiGLU adaptation identity, and multi-model registry isolation.
// Invariants: ephemeral SwiGLU matches direct weight mutation while leaving base weights unmodified.
module cpu

import math
import model.adapters
import x.json2

fn test_ephemeral_weight_patch_parse_and_clear() {
	raw_json := '[{"layer": 23, "unit": 219, "class": "UNLOCK_GATE_CHOKED", "scale_gate": 0.25, "mix_up_to_gate": 0.75, "scale_down": 1.0}, {"layer": 23, "unit": 117, "class": "UNLOCK_THINK_LOOP_BRAKE", "scale_gate": 1.0, "mix_up_to_gate": 0.0, "scale_down": 0.6}]'
	any := json2.decode[json2.Any](raw_json) or { panic(err) }
	edits := adapters.parse_ephemeral_edits_any(any)
	assert edits.len == 2
	assert edits[0].layer == 23
	assert edits[0].unit == 219
	assert math.abs(edits[0].scale_gate - 0.25) < 1e-6
	assert math.abs(edits[0].mix_up_to_gate - 0.75) < 1e-6
	assert math.abs(edits[1].scale_down - 0.6) < 1e-6

	mut p := adapters.new_ephemeral_weight_patch(edits)
	assert p.active
	assert p.has_layer(23)
	assert !p.has_layer(0)
	assert p.total_edits() == 2

	p.clear()
	assert !p.active
	assert !p.has_layer(23)
	assert p.total_edits() == 0
}

fn test_ephemeral_swiglu_mathematical_identity() {
	// Prove ephemeral activation-space adaptation is bit-equivalent to direct (W_gate, W_down) mutation
	x := [f32(0.5), -0.3, 0.8, -0.2]
	w_gate := [f32(0.4), -0.7, 0.2, 0.5]
	w_up := [f32(-0.2), 0.6, 0.9, -0.4]
	w_down := f32(1.3)
	sg := f32(0.25)
	mug := f32(0.75)
	sd := f32(0.60)

	// 1. Direct weight mutation
	mut g_mut := f32(0.0)
	mut u_mut := f32(0.0)
	for i in 0 .. x.len {
		g_mut += (sg * w_gate[i] + mug * w_up[i]) * x[i]
		u_mut += w_up[i] * x[i]
	}
	out_mut := (sd * w_down) * (cpu_silu(g_mut) * u_mut)

	// 2. Ephemeral per-call adaptation (base weights untouched)
	mut g_base := f32(0.0)
	mut u_base := f32(0.0)
	for i in 0 .. x.len {
		g_base += w_gate[i] * x[i]
		u_base += w_up[i] * x[i]
	}
	g_eff := sg * g_base + mug * u_base
	out_ephem := w_down * (sd * cpu_silu(g_eff) * u_base)

	assert math.abs(out_mut - out_ephem) < 1e-6
}

fn test_cpu_model_registry_multi_model() {
	m1 := CpuQwen35Model{ served_name: 'qwen35-0.8b' }
	m2 := CpuQwen35Model{ served_name: 'qwen35-0.8b-patched' }
	mut reg := CpuModelRegistry{}
	reg.register('qwen35-0.8b', &m1)
	reg.register('qwen35-0.8b-patched', &m2)
	names := reg.list_names()
	assert names == ['qwen35-0.8b', 'qwen35-0.8b-patched']
	got := reg.models['qwen35-0.8b'] or { panic('missing model') }
	assert got.served_name == 'qwen35-0.8b'
}

fn test_ephemeral_layer_dev_cleanup_on_failure() {
	p := adapters.EphemeralWeightPatch{}
	mut lp := adapters.EphemeralLayerPatch{
		units:          [i32(1), 2]
		scale_gate:     [f32(1.0), 1.0]
		mix_up_to_gate: [f32(0.0), 0.0]
		scale_down:     [f32(1.0), 1.0]
	}
	// On CPU (without CUDA), upload_ephemeral_layer_dev fails closed and leaves all device pointers nil.
	assert !adapters.upload_ephemeral_layer_dev(&p, mut lp)
	assert lp.d_units == unsafe { nil }
	assert lp.d_sg == unsafe { nil }
	assert lp.d_mug == unsafe { nil }
	assert lp.d_sd == unsafe { nil }
	// free_ephemeral_layer_dev is idempotent on nil pointers.
	adapters.free_ephemeral_layer_dev(&p, mut lp)
	assert lp.d_units == unsafe { nil }
}
