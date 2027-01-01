module infra

// Scope: CPU-offloaded MoE expert host store loading (F32/F16/BF16, both tensor
// naming variants), SwiGLU execute_expert oracle, expert_weight_bytes geometry,
// and fail-closed load/execute negatives.
// Targets: load_host_expert_store, execute_expert, expert_weight_bytes.
// Invariants: y = W_down (silu(W_gate x) * (W_up x)) against an independent FP64
// reference; shape/dtype/payload corruption and malformed stores fail closed.

import cuda
import loader.manifest as loader_manifest
import loader.runtime
import math
import model.adapters
import os

struct EoTensorSpec {
	name  string
	dtype string
	shape []int
	data  []u8
}

fn eo_f32_bytes(v f32) []u8 {
	bits := math.f32_bits(v)
	return [u8(bits & 0xff), u8((bits >> 8) & 0xff), u8((bits >> 16) & 0xff), u8((bits >> 24) & 0xff)]
}

fn eo_f16_bytes(v f32) []u8 {
	b := adapters.f32_to_f16_bits(v)
	return [u8(b & 0xff), u8((b >> 8) & 0xff)]
}

fn eo_bf16_bytes(v f32) []u8 {
	bits := math.f32_bits(v)
	return [u8((bits >> 16) & 0xff), u8((bits >> 24) & 0xff)]
}

fn eo_write_safetensors(path string, tensors []EoTensorSpec) ! {
	mut parts := []string{}
	mut offset := u64(0)
	for t in tensors {
		mut dims := []string{}
		for d in t.shape {
			dims << d.str()
		}
		end := offset + u64(t.data.len)
		parts << '"${t.name}":{"dtype":"${t.dtype}","shape":[${dims.join(',')}],"data_offsets":[${offset},${end}]}'
		offset = end
	}
	hdr := '{${parts.join(',')}}'
	hb := hdr.bytes()
	mut out := []u8{len: 8 + hb.len + int(offset), init: u8(0)}
	hlen := u64(hb.len)
	for i in 0 .. 8 {
		out[i] = u8((hlen >> u64(i * 8)) & 0xff)
	}
	for i in 0 .. hb.len {
		out[8 + i] = hb[i]
	}
	mut pos := 8 + hb.len
	for t in tensors {
		for b in t.data {
			out[pos] = b
			pos++
		}
	}
	os.write_file_array(path, out)!
}

fn eo_write_config(dir string) ! {
	cfg := '{"architectures":["Qwen4ExpForCausalLM"],"model_type":"qwen4_exp","num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,"rotary_dim":64,"hidden_size":128,"intermediate_size":32,"moe_intermediate_size":32,"shared_expert_intermediate_size":32,"num_experts":2,"num_experts_per_tok":1,"full_attention_interval":1,"linear_num_key_heads":0,"linear_num_value_heads":0,"vocab_size":128,"eos_token_id":1,"max_position_embeddings":128,"original_max_position_embeddings":128,"rms_norm_eps":1e-6,"rope_theta":10000.0,"hc_count":0,"hc_lowrank":0,"ple_layer_ids":[],"mtp_num_hidden_layers":0,"layer_types":["full_attention"]}'
	os.write_file(os.join_path(dir, 'config.json'), cfg)!
	os.write_file(os.join_path(dir, 'tokenizer.json'), '{}')!
}

// Expert 0 (language_model naming, F32): gate/up 3x4, down 4x3.
fn eo_expert0_gate() [][]f32 {
	return [
		[f32(0.5), -0.25, 1.0, 0.75],
		[f32(-1.0), 0.5, 0.25, 0.125],
		[f32(0.25), 1.5, -0.5, 2.0],
	]
}

fn eo_expert0_up() [][]f32 {
	return [
		[f32(1.0), 0.5, -0.5, 0.25],
		[f32(0.25), -1.0, 2.0, 0.5],
		[f32(-0.5), 0.75, 1.0, -1.5],
	]
}

fn eo_expert0_down() [][]f32 {
	return [
		[f32(1.0), -0.5, 0.25],
		[f32(0.5), 1.0, -1.0],
		[f32(-0.25), 0.75, 0.5],
		[f32(2.0), -0.125, 1.5],
	]
}

// Expert 1 (model.layers naming, mixed F16 gate / BF16 up / F32 down).
fn eo_expert1_gate() [][]f32 {
	return [
		[f32(1.5), -0.5, 0.25, 0.75],
		[f32(0.5), 0.5, -1.0, 1.25],
		[f32(-0.75), 1.0, 0.5, -0.25],
	]
}

fn eo_expert1_up() [][]f32 {
	return [
		[f32(0.5), 1.0, 0.25, -0.5],
		[f32(-1.0), 0.25, 0.75, 1.5],
		[f32(0.75), -0.5, 1.25, 0.5],
	]
}

fn eo_expert1_down() [][]f32 {
	return [
		[f32(0.5), 1.0, -0.5],
		[f32(-1.0), 0.25, 0.75],
		[f32(1.5), -0.75, 0.5],
		[f32(0.25), 1.25, -1.0],
	]
}

fn eo_matrix_f32_bytes(rows [][]f32) []u8 {
	mut out := []u8{}
	for row in rows {
		for v in row {
			out << eo_f32_bytes(v)
		}
	}
	return out
}

fn eo_matrix_f16_bytes(rows [][]f32) []u8 {
	mut out := []u8{}
	for row in rows {
		for v in row {
			out << eo_f16_bytes(v)
		}
	}
	return out
}

fn eo_matrix_bf16_bytes(rows [][]f32) []u8 {
	mut out := []u8{}
	for row in rows {
		for v in row {
			out << eo_bf16_bytes(v)
		}
	}
	return out
}

fn eo_make_model_dir(tag string) string {
	dir := os.join_path(os.temp_dir(), 'es_eo_${tag}_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	return dir
}

fn eo_make_fixture() !string {
	dir := eo_make_model_dir('store')
	eo_write_config(dir)!
	e0g := eo_expert0_gate()
	e0u := eo_expert0_up()
	e0d := eo_expert0_down()
	e1g := eo_expert1_gate()
	e1u := eo_expert1_up()
	e1d := eo_expert1_down()
	abl := 'model.language_model.layers.0.mlp.experts.0'
	n1 := 'model.layers.0.mlp.experts.1'
	eo_write_safetensors(os.join_path(dir, 'model.safetensors'), [
		EoTensorSpec{ name: '${abl}.gate_proj.weight', dtype: 'F32', shape: [3, 4], data: eo_matrix_f32_bytes(e0g) },
		EoTensorSpec{ name: '${abl}.up_proj.weight', dtype: 'F32', shape: [3, 4], data: eo_matrix_f32_bytes(e0u) },
		EoTensorSpec{ name: '${abl}.down_proj.weight', dtype: 'F32', shape: [4, 3], data: eo_matrix_f32_bytes(e0d) },
		EoTensorSpec{ name: '${n1}.gate_proj.weight', dtype: 'F16', shape: [3, 4], data: eo_matrix_f16_bytes(e1g) },
		EoTensorSpec{ name: '${n1}.up_proj.weight', dtype: 'BF16', shape: [3, 4], data: eo_matrix_bf16_bytes(e1u) },
		EoTensorSpec{ name: '${n1}.down_proj.weight', dtype: 'F32', shape: [4, 3], data: eo_matrix_f32_bytes(e1d) },
	])!
	return dir
}

// Independent FP64 SwiGLU oracle.
fn eo_matvec_oracle(w [][]f32, x []f32) []f64 {
	mut out := []f64{len: w.len}
	for o in 0 .. w.len {
		mut acc := 0.0
		for i in 0 .. x.len {
			acc += f64(w[o][i]) * f64(x[i])
		}
		out[o] = acc
	}
	return out
}

fn eo_swiglu_oracle(gate [][]f32, up [][]f32, down [][]f32, x []f32) []f64 {
	g := eo_matvec_oracle(gate, x)
	u := eo_matvec_oracle(up, x)
	mut act := []f64{len: g.len}
	for i in 0 .. g.len {
		silu := g[i] / (1.0 + math.exp(-g[i]))
		act[i] = silu * u[i]
	}
	mut y := []f64{len: down.len}
	for o in 0 .. down.len {
		mut acc := 0.0
		for i in 0 .. act.len {
			acc += f64(down[o][i]) * act[i]
		}
		y[o] = acc
	}
	return y
}

fn test_expert_store_load_and_execute_oracle() {
	dir := eo_make_fixture() or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}
	manifest := runtime.load_model_manifest(dir) or { panic(err) }
	store := load_host_expert_store(manifest, 0, 4, 3, 2) or { panic(err) }
	assert store.loaded == true
	assert store.layer_idx == 0
	assert store.hidden_dim == 4
	assert store.inter_dim == 3
	assert store.num_experts == 2
	assert store.experts.len == 2
	assert store.experts[0].gate.len == 3
	assert store.experts[0].gate[0].len == 4
	assert store.experts[0].down.len == 4
	assert store.experts[0].down[0].len == 3
	assert store.experts[1].gate.len == 3
	assert store.experts[1].down.len == 4
	// 3 matrices * hidden(4) * inter(3) * 4 bytes = 144 per expert geometry.
	assert store.expert_weight_bytes() == u64(144)

	x0 := [f32(0.5), -1.0, 2.0, 0.25]
	y0 := store.execute_expert(0, x0) or { panic(err) }
	exp0 := eo_swiglu_oracle(eo_expert0_gate(), eo_expert0_up(), eo_expert0_down(), x0)
	assert y0.len == 4
	for i in 0 .. 4 {
		assert math.abs(f64(y0[i]) - exp0[i]) <= 1e-4
	}
	x1 := [f32(1.0), -0.5, 0.75, 2.0]
	y1 := store.execute_expert(1, x1) or { panic(err) }
	exp1 := eo_swiglu_oracle(eo_expert1_gate(), eo_expert1_up(), eo_expert1_down(), x1)
	assert y1.len == 4
	for i in 0 .. 4 {
		assert math.abs(f64(y1[i]) - exp1[i]) <= 1e-3
	}
	// Experts are distinct; same input must not collapse to one output.
	assert y0 != y1
	// Consecutive call is deterministic.
	y0b := store.execute_expert(0, x0) or { panic(err) }
	assert y0b == y0
	// Input vector is not mutated.
	assert x0 == [f32(0.5), -1.0, 2.0, 0.25]

	// Execute negatives.
	if _ := store.execute_expert(-1, x0) {
		assert false, 'negative expert id must fail'
	}
	if _ := store.execute_expert(2, x0) {
		assert false, 'out-of-range expert id must fail'
	}
	if _ := store.execute_expert(0, [f32(1.0), 2.0]) {
		assert false, 'input dim mismatch must fail'
	}
	if _ := store.execute_expert(0, [f32(math.nan()), 0.0, 0.0, 0.0]) {
		assert false, 'NaN input must fail'
	}
	if _ := store.execute_expert(0, [f32(math.inf(1)), 0.0, 0.0, 0.0]) {
		assert false, 'Inf input must fail'
	}
	empty := HostExpertStore{}
	if _ := empty.execute_expert(0, x0) {
		assert false, 'unloaded store must fail'
	}
	assert empty.expert_weight_bytes() == u64(0)
	neg_geom := HostExpertStore{
		hidden_dim: -4
		inter_dim:  3
	}
	assert neg_geom.expert_weight_bytes() == u64(0)

	// Malformed store must fail closed without panicking.
	bad := HostExpertStore{
		loaded:      true
		hidden_dim:  2
		inter_dim:   2
		num_experts: 1
		experts:     [
			HostExpertWeights{
				gate: [
					[f32(1.0), 0.0],
				]
				up:   [
					[f32(1.0), 0.0],
					[f32(0.0), 1.0],
				]
				down: [
					[f32(1.0), 0.0],
					[f32(0.0), 1.0],
				]
			},
		]
	}
	if _ := bad.execute_expert(0, [f32(1.0), 1.0]) {
		assert false, 'malformed gate row count must fail'
	}
	nan_store := HostExpertStore{
		loaded:      true
		hidden_dim:  2
		inter_dim:   1
		num_experts: 1
		experts:     [
			HostExpertWeights{
				gate: [
					[f32(math.nan()), 0.0],
				]
				up:   [
					[f32(1.0), 0.0],
				]
				down: [
					[f32(1.0), 0.0],
					[f32(0.0), 1.0],
				]
			},
		]
	}
	if _ := nan_store.execute_expert(0, [f32(1.0), 1.0]) {
		assert false, 'NaN weights producing NaN output must fail'
	}

	// Load negatives.
	if _ := load_host_expert_store(manifest, -1, 4, 3, 2) {
		assert false, 'negative layer must fail'
	}
	if _ := load_host_expert_store(manifest, 0, 0, 3, 2) {
		assert false, 'zero hidden_dim must fail'
	}
	if _ := load_host_expert_store(manifest, 0, 4, 0, 2) {
		assert false, 'zero inter_dim must fail'
	}
	if _ := load_host_expert_store(manifest, 0, 4, 3, 0) {
		assert false, 'zero num_experts must fail'
	}
	if _ := load_host_expert_store(manifest, 0, 4, 3, 3) {
		assert false, 'missing expert tensor must fail'
	}
	// Swapped hidden/inter (same element count) must still fail on shape mismatch:
	// tensors are stored 3x4 (gate/up) and 4x3 (down), never 4x3/3x4.
	if _ := load_host_expert_store(manifest, 0, 3, 4, 1) {
		assert false, 'transposed tensor shape must fail closed'
	}
}

fn test_expert_store_quantized_and_nonfinite_payload_fail_closed() {
	// Quantized (I8) expert tensors must be refused by the host bake path.
	qdir := eo_make_model_dir('quant')
	defer {
		os.rmdir_all(qdir) or {}
	}
	eo_write_config(qdir) or { panic(err) }
	mut qbytes := []u8{len: 12, init: u8(7)}
	prefix := 'model.language_model.layers.0.mlp.experts.0'
	eo_write_safetensors(os.join_path(qdir, 'model.safetensors'), [
		EoTensorSpec{ name: '${prefix}.gate_proj.weight', dtype: 'I8', shape: [3, 4], data: qbytes },
		EoTensorSpec{ name: '${prefix}.up_proj.weight', dtype: 'I8', shape: [3, 4], data: qbytes },
		EoTensorSpec{ name: '${prefix}.down_proj.weight', dtype: 'I8', shape: [4, 3], data: qbytes },
	]) or { panic(err) }
	qman := runtime.load_model_manifest(qdir) or { panic(err) }
	if _ := load_host_expert_store(qman, 0, 4, 3, 1) {
		assert false, 'quantized I8 expert tensor must fail closed'
	}

	// Non-finite F32 payload must fail closed instead of feeding NaN into inference.
	ndir := eo_make_model_dir('nan')
	defer {
		os.rmdir_all(ndir) or {}
	}
	eo_write_config(ndir) or { panic(err) }
	mut bad_gate := eo_expert0_gate()
	bad_gate[1][2] = math.nan()
	eo_write_safetensors(os.join_path(ndir, 'model.safetensors'), [
		EoTensorSpec{ name: '${prefix}.gate_proj.weight', dtype: 'F32', shape: [3, 4], data: eo_matrix_f32_bytes(bad_gate) },
		EoTensorSpec{ name: '${prefix}.up_proj.weight', dtype: 'F32', shape: [3, 4], data: eo_matrix_f32_bytes(eo_expert0_up()) },
		EoTensorSpec{ name: '${prefix}.down_proj.weight', dtype: 'F32', shape: [4, 3], data: eo_matrix_f32_bytes(eo_expert0_down()) },
	]) or { panic(err) }
	nman := runtime.load_model_manifest(ndir) or { panic(err) }
	if _ := load_host_expert_store(nman, 0, 4, 3, 1) {
		assert false, 'non-finite expert payload must fail closed'
	}
}

fn test_expert_offload_runtime_lifecycle_and_disabled_paths() {
	mut rt := new_expert_offload_runtime(8, 2, false, false, 2, 1)
	assert rt.core_count_for_expert([]MoEMissDecision{}, 0) == 0
	assert rt.core_count_for_expert([MoEMissDecision{ expert_id: 3, target: .cpu_execute, token_count: 2 }], 3) == 2
	assert rt.core_count_for_expert([MoEMissDecision{ expert_id: 3, target: .gpu_fetch, token_count: 2 }], 3) == 0
	man := loader_manifest.ModelManifest{}
	act := ActivationScratch{}
	lw := LayerRuntimeWeights{}
	sp := cuda.StreamPair{}
	part := rt.moe_offload_partition(&man, sp, &act, &lw, 'L0', 0, 4, 4, 8, 2) or { panic(err) }
	assert part == 0
	rt.moe_offload_finish(sp, &act, 'L0', 0, 4) or { panic(err) }
	reord := rt.moe_reorder_observe_and_apply(sp, &act, &lw, 'L0', 0, 8, 2, fn () {}) or { panic(err) }
	assert !reord
	rt.moe_reorder_steps[0] = 3
	rt.moe_reorder_applied[0] = true
	rt.clear_reorder_state()
	assert rt.moe_reorder_steps.len == 0 && rt.moe_reorder_applied.len == 0
	assert rt.moe_reorder_counts.len == 0 && rt.reordered_experts.len == 0
}

fn test_host_embed_table_gather_rows_and_lookups() {
	mut tbl := new_host_embed_table(4, 2, 2, true) or { panic(err) }
	defer {
		tbl.free()
	}
	r0 := [u8(1), 2, 3, 4]
	r1 := [u8(5), 6, 7, 8]
	r3 := [u8(9), 10, 11, 12]
	tbl.write_row(0, r0) or { panic(err) }
	tbl.write_row(1, r1) or { panic(err) }
	tbl.write_row(3, r3) or { panic(err) }
	assert tbl.lookups == 0
	assert !tbl.has_lookups()
	g1 := tbl.gather_rows([3, 1]) or { panic(err) }
	assert g1 == [u8(9), 10, 11, 12, 5, 6, 7, 8]
	assert tbl.lookups == 2
	assert tbl.has_lookups()
	g2 := tbl.gather_rows([0]) or { panic(err) }
	assert g2 == r0
	assert tbl.lookups == 3
	if _ := tbl.gather_rows([4]) {
		assert false, 'out-of-range token_id must fail'
	}
	assert tbl.lookups == 3
}
