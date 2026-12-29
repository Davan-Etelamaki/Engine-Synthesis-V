module qwen4

// Scope: AQUA/SGF real GPU paths: per-layer SGF rerotation state, stream-keyed
// reusable AQUA scratch (reuse/grow/teardown), mandatory fused predictor load.
// Targets: apply_aqua_kv_pipeline, sgf_rerope_key, ensure_aqua_scratch,
// load_aqua_predictors, release_aqua_kv_resources.
// Invariants: two QSA layers sharing slot 0 each rerope from delta 0 once per
// step; scratch is allocated once per (device, stream) and reused; old scratch
// is freed only after stream sync; fused predictors are required and freed on
// release.

import cuda
import loader.manifest
import math
import model.adapters
import model.qwen4.infra
import model.qwen4.runtime as q4rt
import os

fn aqua_gpu_write_safetensors(path string, header string, data []u8) ! {
	mut out := []u8{}
	hl := u64(header.len)
	for i in 0..8 {
		out << u8((hl >> (i * 8)) & 0xff)
	}
	out << header.bytes()
	out << data
	os.write_file(path, out.bytestr())!
}

fn aqua_gpu_complete_predictor_file(path string, hidden_dim int, kv_dim int) ! {
	mut parts := []string{}
	mut off := 0
	// One predict + fused pair per two QSA layers.
	for layer in 0..2 {
		pw := kv_dim * hidden_dim * 2 * 2
		pb := kv_dim * 2
		fw := kv_dim * hidden_dim * 2
		fb := kv_dim * 2
		parts << '"layers.${layer}.predict.weight":{"dtype":"F16","shape":[${kv_dim},${hidden_dim * 2}],"data_offsets":[${off},${off + pw}]}'
		off += pw
		parts << '"layers.${layer}.predict.bias":{"dtype":"F16","shape":[1,${kv_dim}],"data_offsets":[${off},${off + pb}]}'
		off += pb
		parts << '"layers.${layer}.fused.weight":{"dtype":"F16","shape":[${kv_dim},${hidden_dim}],"data_offsets":[${off},${off + fw}]}'
		off += fw
		parts << '"layers.${layer}.fused.bias":{"dtype":"F16","shape":[1,${kv_dim}],"data_offsets":[${off},${off + fb}]}'
		off += fb
	}
	header := '{' + parts.join(',') + '}'
	mut data := []u8{len: off}
	val := adapters.f32_to_f16_bits(f32(0.0625))
	for i := 0; i < off; i += 2 {
		data[i] = u8(val & 0xff)
		data[i + 1] = u8((val >> 8) & 0xff)
	}
	aqua_gpu_write_safetensors(path, header, data)!
}

fn aqua_test_wire(mut m Qwen4ExpModel) {
	mut ar := &q4rt.Qwen4Arenas{
		manifest:      m.manifest
		streams:       m.streams
		layer_weights: m.layer_weights
		act:           m.act
	}
	mut wl := &q4rt.Qwen4WeightLoader{
		arenas: ar
	}
	mut rt := &q4rt.Qwen4MtpRuntime{
		arenas:          ar
		dflash_ready_cb: fn () bool { return false }
	}
	mut sb := &q4rt.Qwen4SlotBank{
		arenas: ar
		mtp_rt: rt
	}
	sb.clear_sgf_slot_cb = fn [mut wl] (s int) {
		wl.clear_sgf_slot_state(s)
	}
	m.arenas = ar
	m.weight_loader = wl
	m.mtp_rt = rt
	m.slot_bank = sb
}

fn aqua_gpu_model(sp cuda.StreamPair, predictor_path string) Qwen4ExpModel {
	mut m := Qwen4ExpModel{
		manifest: manifest.ModelManifest{
			cfg: manifest.ModelConfig{
				hidden_size:         16
				num_attention_heads: 1
				num_key_value_heads: 1
				head_dim:            8
				rotary_dim:          8
			}
		}
		streams:  sp
		yarn_fac: f32(1.0)
	}
	m.layer_weights = [
		infra.LayerRuntimeWeights{
			idx:  0
			kind: .qsa_full_attention
		},
		infra.LayerRuntimeWeights{
			idx:  1
			kind: .qsa_full_attention
		},
	]
	aqua_test_wire(mut m)
	m.weight_loader.aqua_state.enabled = true
	m.weight_loader.aqua_state.predictor_path = predictor_path
	return m
}

fn test_sgf_rerope_state_keyed_by_layer_and_slot_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	mut sp := cuda.new_stream_pair()
	defer {
		sp.destroy()
	}
	rows := 2
	kv_heads := 1
	head_dim := 8
	elems := rows * kv_heads * head_dim
	k_dev := cuda.malloc_device(u64(elems) * 2) or { panic(err) }
	v_dev := cuda.malloc_device(u64(elems) * 2) or { panic(err) }
	defer {
		cuda.free_device(k_dev)
		cuda.free_device(v_dev)
	}
	mut host := []u16{len: elems}
	for i in 0..elems {
		host[i] = adapters.f32_to_f16_bits(f32(0.25) + f32(i) * f32(0.125))
	}
	assert sp.dma_h2d_sync(k_dev, host.data, u64(elems) * 2) == 0
	assert sp.dma_h2d_sync(v_dev, host.data, u64(elems) * 2) == 0
	mut m := Qwen4ExpModel{
		streams:  sp
		yarn_fac: f32(1.0)
	}
	m.act.k_buf = k_dev
	m.act.v_buf = v_dev
	aqua_test_wire(mut m)
	m.weight_loader.aqua_state.sgf_enabled = true
	// First step: both QSA layers share slot 0 but own distinct K planes.
	m.weight_loader.apply_aqua_kv_pipeline(0, 0, rows, 8, kv_heads, head_dim, head_dim, f32(10000.0), 0, []i32{}, []i32{}, 0)!
	m.weight_loader.apply_aqua_kv_pipeline(1, 0, rows, 8, kv_heads, head_dim, head_dim, f32(10000.0), 0, []i32{}, []i32{}, 0)!
	k0 := q4rt.sgf_rerope_key(0, 0)
	k1 := q4rt.sgf_rerope_key(1, 0)
	assert k0 != k1
	assert q4rt.sgf_rerope_key(0, 1) != q4rt.sgf_rerope_key(0, 0)
	assert m.weight_loader.aqua_state.sgf_last_pos.len == 2
	assert m.weight_loader.aqua_state.sgf_last_pos[k0] == rows
	assert m.weight_loader.aqua_state.sgf_last_pos[k1] == rows
	d0 := m.weight_loader.aqua_state.sgf_delta_dev[k0] or { panic('missing SGF layer0 delta buffer') }
	d1 := m.weight_loader.aqua_state.sgf_delta_dev[k1] or { panic('missing SGF layer1 delta buffer') }
	assert d0 != unsafe { nil } && d1 != unsafe { nil } && d0 != d1
	// First-step delta must be 0.0 for BOTH layers (old slot-only key made the
	// second layer compute delta = -rows and double-rerope layer 0's tokens).
	mut dv := [f32(99.0)]
	assert sp.dma_d2h_sync(dv.data, d0, 4) == 0
	assert dv[0] == 0.0
	assert sp.dma_d2h_sync(dv.data, d1, 4) == 0
	assert dv[0] == 0.0
	// Second step at position 4: each layer computes its own +2 delta from its
	// own previous end (2), proving the state is not shared through slot 0.
	m.weight_loader.apply_aqua_kv_pipeline(0, 0, rows, 8, kv_heads, head_dim, head_dim, f32(10000.0), 4, []i32{}, []i32{}, 0)!
	m.weight_loader.apply_aqua_kv_pipeline(1, 0, rows, 8, kv_heads, head_dim, head_dim, f32(10000.0), 4, []i32{}, []i32{}, 0)!
	assert m.weight_loader.aqua_state.sgf_last_pos[k0] == 6
	assert m.weight_loader.aqua_state.sgf_last_pos[k1] == 6
	assert sp.dma_d2h_sync(dv.data, d0, 4) == 0
	assert dv[0] == 2.0
	assert sp.dma_d2h_sync(dv.data, d1, 4) == 0
	assert dv[0] == 2.0
	m.weight_loader.release_aqua_kv_resources()
	assert m.weight_loader.aqua_state.sgf_delta_dev.len == 0
	assert m.weight_loader.aqua_state.sgf_last_pos.len == 0
}

fn test_aqua_scratch_reuse_growth_teardown_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	mut sp := cuda.new_stream_pair()
	defer {
		sp.destroy()
	}
	mut m := Qwen4ExpModel{
		streams: sp
	}
	aqua_test_wire(mut m)
	sc1 := m.weight_loader.ensure_aqua_scratch(0, 64, 32, 16, 64)!
	assert sc1.primed
	assert sc1.pred_out != unsafe { nil } && sc1.codes != unsafe { nil }
	assert sc1.scales != unsafe { nil } && sc1.rec_k != unsafe { nil }
	assert sc1.anc_codes != unsafe { nil } && sc1.anc_scales != unsafe { nil }
	assert sc1.anc_mins != unsafe { nil } && sc1.rec_v != unsafe { nil }
	assert sc1.fused_v != unsafe { nil }
	assert m.weight_loader.aqua_state.scratch_allocs == 9
	assert m.weight_loader.aqua_state.scratch_reuses == 0
	assert m.weight_loader.aqua_state.scratch_grows == 0
	assert m.weight_loader.aqua_state.scratch.len == 1
	// Another layer on the same stream reuses the exact same nine buffers.
	sc2 := m.weight_loader.ensure_aqua_scratch(1, 64, 32, 16, 64)!
	assert sc2.pred_out == sc1.pred_out && sc2.codes == sc1.codes
	assert sc2.scales == sc1.scales && sc2.rec_k == sc1.rec_k
	assert sc2.anc_codes == sc1.anc_codes && sc2.anc_scales == sc1.anc_scales
	assert sc2.anc_mins == sc1.anc_mins && sc2.rec_v == sc1.rec_v
	assert sc2.fused_v == sc1.fused_v
	assert m.weight_loader.aqua_state.scratch_allocs == 9
	assert m.weight_loader.aqua_state.scratch_reuses == 1
	// Larger request grows transactionally and retires the old buffers after sync.
	sc3 := m.weight_loader.ensure_aqua_scratch(2, 128, 64, 32, 128)!
	assert sc3.pred_out != sc1.pred_out
	assert sc3.fused_v != sc1.fused_v
	assert m.weight_loader.aqua_state.scratch_allocs == 18
	assert m.weight_loader.aqua_state.scratch_grows == 1
	assert m.weight_loader.aqua_state.scratch_reuses == 1
	assert m.weight_loader.aqua_state.scratch.len == 1
	// Stream and device are part of the scratch key.
	assert q4rt.aqua_scratch_key(0, sp.compute) == q4rt.aqua_scratch_key(0, sp.compute)
	assert q4rt.aqua_scratch_key(0, sp.compute) != q4rt.aqua_scratch_key(1, sp.compute)
	assert q4rt.aqua_scratch_key(0, sp.compute) != q4rt.aqua_scratch_key(0, sp.aux)
	// Idempotent teardown frees every owned buffer exactly once.
	m.weight_loader.release_aqua_kv_resources()
	assert m.weight_loader.aqua_state.scratch.len == 0
	assert m.weight_loader.aqua_state.scratch_releases == 1
	m.weight_loader.release_aqua_kv_resources()
	assert m.weight_loader.aqua_state.scratch_releases == 1
}

fn test_aqua_mandatory_fused_load_and_full_pipeline_scratch_reuse_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	mut sp := cuda.new_stream_pair()
	defer {
		sp.destroy()
	}
	tmp := os.join_path(os.temp_dir(), 'es_aqua_gpu_pred_${os.getpid()}.safetensors')
	aqua_gpu_complete_predictor_file(tmp, 16, 8) or { panic(err) }
	defer {
		os.rm(tmp) or {}
	}
	mut m := aqua_gpu_model(sp, tmp)
	m.weight_loader.load_aqua_predictors() or { panic(err) }
	assert m.weight_loader.aqua_state.loaded
	assert m.weight_loader.aqua_state.predictors.len == 2
	assert m.weight_loader.aqua_state.fused.len == 2
	p0 := m.weight_loader.aqua_state.predictors[0] or { panic('missing predictor 0') }
	p1 := m.weight_loader.aqua_state.predictors[1] or { panic('missing predictor 1') }
	f0 := m.weight_loader.aqua_state.fused[0] or { panic('missing fused 0') }
	f1 := m.weight_loader.aqua_state.fused[1] or { panic('missing fused 1') }
	assert p0.loaded && f0.loaded && p1.loaded && f1.loaded
	rows := 2
	hidden_dim := 16
	kv_dim := 8
	norm_bytes := u64(rows * hidden_dim) * 2
	kv_bytes := u64(rows * kv_dim) * 2
	normed := cuda.malloc_device(norm_bytes) or { panic(err) }
	hidden := cuda.malloc_device(norm_bytes) or { panic(err) }
	k_dev := cuda.malloc_device(kv_bytes) or { panic(err) }
	v_dev := cuda.malloc_device(kv_bytes) or { panic(err) }
	defer {
		cuda.free_device(normed)
		cuda.free_device(hidden)
		cuda.free_device(k_dev)
		cuda.free_device(v_dev)
	}
	mut x := []u16{len: rows * hidden_dim}
	for i in 0..x.len {
		x[i] = adapters.f32_to_f16_bits(f32(0.5) + f32(i % 5) * f32(0.0625))
	}
	mut kx := []u16{len: rows * kv_dim}
	for i in 0..kx.len {
		kx[i] = adapters.f32_to_f16_bits(f32(0.25) + f32(i % 3) * f32(0.125))
	}
	assert sp.dma_h2d_sync(normed, x.data, norm_bytes) == 0
	assert sp.dma_h2d_sync(hidden, x.data, norm_bytes) == 0
	assert sp.dma_h2d_sync(k_dev, kx.data, kv_bytes) == 0
	assert sp.dma_h2d_sync(v_dev, kx.data, kv_bytes) == 0
	m.act.normed = normed
	m.act.hidden = hidden
	m.act.k_buf = k_dev
	m.act.v_buf = v_dev
	m.sync_to_arenas()
	// Two layers, two forwards: scratch allocated once then reused, never freed live.
	// Layer 0 is the anchor QSA layer (4-bit anchor quant+dequant on V); layer 1 is
	// a non-anchor predicted QSA layer (2-bit residual + fused predict-dequant on V).
	m.weight_loader.apply_aqua_kv_pipeline(0, 0, rows, hidden_dim, 1, 8, 8, f32(10000.0), 0, []i32{}, []i32{}, 0)!
	mut v_anchor := []u16{len: rows * kv_dim}
	assert sp.dma_d2h_sync(v_anchor.data, v_dev, kv_bytes) == 0
	for i, v in v_anchor {
		fv := adapters.f16_bits_to_f32(v)
		ref_v := adapters.f16_bits_to_f32(kx[i])
		assert !math.is_nan(fv) && !math.is_inf(fv, 0)
		assert math.abs(f64(fv - ref_v)) <= 0.05, 'anchor V mismatch at ${i}: got ${fv} ref ${ref_v}'
	}
	assert sp.dma_h2d_sync(v_dev, kx.data, kv_bytes) == 0
	m.weight_loader.apply_aqua_kv_pipeline(1, 0, rows, hidden_dim, 1, 8, 8, f32(10000.0), 0, []i32{}, []i32{}, 0)!
	mut v_pred := []u16{len: rows * kv_dim}
	assert sp.dma_d2h_sync(v_pred.data, v_dev, kv_bytes) == 0
	for i, v in v_pred {
		fv := adapters.f16_bits_to_f32(v)
		ref_v := adapters.f16_bits_to_f32(kx[i])
		assert !math.is_nan(fv) && !math.is_inf(fv, 0)
		assert math.abs(f64(fv - ref_v)) <= 0.15, 'predicted V mismatch at ${i}: got ${fv} ref ${ref_v}'
	}
	m.weight_loader.apply_aqua_kv_pipeline(0, 0, rows, hidden_dim, 1, 8, 8, f32(10000.0), 2, []i32{}, []i32{}, 0)!
	m.weight_loader.apply_aqua_kv_pipeline(1, 0, rows, hidden_dim, 1, 8, 8, f32(10000.0), 2, []i32{}, []i32{}, 0)!
	assert m.weight_loader.aqua_state.scratch_allocs == 9
	assert m.weight_loader.aqua_state.scratch_reuses == 3
	assert m.weight_loader.aqua_state.scratch_grows == 0
	assert m.weight_loader.aqua_state.scratch.len == 1
	// Reconstructed K must be finite after the lossy codec.
	mut kout := []u16{len: rows * kv_dim}
	assert sp.dma_d2h_sync(kout.data, k_dev, kv_bytes) == 0
	for v in kout {
		fv := adapters.f16_bits_to_f32(v)
		assert !math.is_nan(fv) && !math.is_inf(fv, 0)
	}
	m.weight_loader.release_aqua_kv_resources()
	assert m.weight_loader.aqua_state.predictors.len == 0
	assert m.weight_loader.aqua_state.fused.len == 0
	assert m.weight_loader.aqua_state.scratch.len == 0
	assert m.weight_loader.aqua_state.scratch_releases == 1
	assert !m.weight_loader.aqua_state.loaded
}

// Independent CPU oracle for the SGF NeoX rotate-half delta-RoPE (Yarn disabled).
fn sgf_cpu_rerope_rows(h_k []u16, rows int, heads int, head_dim int, rot_dim int, deltas []f32, theta f32) []u16 {
	mut out := h_k.clone()
	half_rot := rot_dim / 2
	for r in 0..rows {
		delta := deltas[r]
		if math.abs(f64(delta)) < 1e-7 {
			continue
		}
		for hh in 0..heads {
			base := (r * heads + hh) * head_dim
			for pair in 0..half_rot {
				freq := 1.0 / math.pow(f64(theta), f64(2 * pair) / f64(rot_dim))
				ang := f64(delta) * freq
				sv := f32(math.sin(ang))
				cv := f32(math.cos(ang))
				x0 := adapters.f16_bits_to_f32(h_k[base + pair])
				x1 := adapters.f16_bits_to_f32(h_k[base + pair + half_rot])
				out[base + pair] = adapters.f32_to_f16_bits(x0 * cv - x1 * sv)
				out[base + pair + half_rot] = adapters.f32_to_f16_bits(x1 * cv + x0 * sv)
			}
		}
	}
	return out
}

fn sgf_test_input(rows int, heads int, head_dim int) []u16 {
	mut h := []u16{len: rows * heads * head_dim}
	for r in 0..rows {
		for hh in 0..heads {
			for d in 0..head_dim {
				idx := (r * heads + hh) * head_dim + d
				val := f32(math.sin(f64(r * 23 + hh * 7 + d * 5 + 1) * 0.37)) * f32(0.75) + f32(0.2)
				h[idx] = adapters.f32_to_f16_bits(val)
			}
		}
	}
	return h
}

fn sgf_test_max_diff(a []u16, b []u16, from int, to int) f32 {
	mut mx := f32(0.0)
	for i in from..to {
		d := math.abs(adapters.f16_bits_to_f32(a[i]) - adapters.f16_bits_to_f32(b[i]))
		if d > mx {
			mx = d
		}
	}
	return mx
}

// Multi-row prefill chunk: every token row (not only row 0) reropes on a prefix
// jump, proven against an independent CPU delta-RoPE oracle.
fn test_sgf_rerope_multi_row_prefill_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	mut sp := cuda.new_stream_pair()
	defer {
		sp.destroy()
	}
	rows := 4
	heads := 2
	head_dim := 8
	rot_dim := 8
	elems := rows * heads * head_dim
	theta := f32(10000.0)
	k_dev := cuda.malloc_device(u64(elems) * 2) or { panic(err) }
	v_dev := cuda.malloc_device(u64(elems) * 2) or { panic(err) }
	defer {
		cuda.free_device(k_dev)
		cuda.free_device(v_dev)
	}
	orig := sgf_test_input(rows, heads, head_dim)
	assert sp.dma_h2d_sync(k_dev, orig.data, u64(elems) * 2) == 0
	assert sp.dma_h2d_sync(v_dev, orig.data, u64(elems) * 2) == 0
	mut m := Qwen4ExpModel{
		streams:  sp
		yarn_fac: f32(1.0)
	}
	m.act.k_buf = k_dev
	m.act.v_buf = v_dev
	aqua_test_wire(mut m)
	m.weight_loader.aqua_state.sgf_enabled = true
	slot_ids := [i32(0)]
	pos0 := [i32(0)]
	assert sp.dma_h2d_sync(k_dev, orig.data, u64(elems) * 2) == 0
	m.weight_loader.apply_aqua_kv_pipeline(0, 0, rows, 8, heads, head_dim, rot_dim, theta, 0, slot_ids, pos0, rows)!
	k0 := q4rt.sgf_rerope_key(0, 0)
	assert m.weight_loader.aqua_state.sgf_last_pos[k0] == rows
	mut after_first := []u16{len: elems}
	assert sp.dma_d2h_sync(after_first.data, k_dev, u64(elems) * 2) == 0
	// First step delta is zero: every row must be byte-identical.
	assert after_first == orig, 'delta=0 SGF pass must not alter any K row'
	// Prefix jump to position 9: prev end = 4, delta = 5 for every row of the chunk.
	assert sp.dma_h2d_sync(k_dev, orig.data, u64(elems) * 2) == 0
	pos1 := [i32(9)]
	m.weight_loader.apply_aqua_kv_pipeline(0, 0, rows, 8, heads, head_dim, rot_dim, theta, 9, slot_ids, pos1, rows)!
	assert m.weight_loader.aqua_state.sgf_last_pos[k0] == 13
	assert m.weight_loader.aqua_state.sgf_delta_bytes[k0] == rows * 4
	d_dev := m.weight_loader.aqua_state.sgf_delta_dev[k0] or { panic('missing delta staging') }
	mut d_host := []f32{len: rows}
	assert sp.dma_d2h_sync(d_host.data, d_dev, u64(rows) * 4) == 0
	for r in 0..rows {
		assert d_host[r] == 5.0, 'row ${r} delta was ${d_host[r]}, expected 5.0'
	}
	mut got := []u16{len: elems}
	assert sp.dma_d2h_sync(got.data, k_dev, u64(elems) * 2) == 0
	ref := sgf_cpu_rerope_rows(orig, rows, heads, head_dim, rot_dim, [f32(5.0), 5.0, 5.0, 5.0], theta)
	assert !math.is_nan(adapters.f16_bits_to_f32(got[0]))
	for i in 0..elems {
		dv := math.abs(adapters.f16_bits_to_f32(got[i]) - adapters.f16_bits_to_f32(ref[i]))
		assert dv < 0.02, 'multi-row prefill mismatch at ${i}: got=${adapters.f16_bits_to_f32(got[i])} ref=${adapters.f16_bits_to_f32(ref[i])}'
	}
	row_stride := heads * head_dim
	for r in 0..rows {
		assert sgf_test_max_diff(got, orig, r * row_stride, (r + 1) * row_stride) > 0.05, 'row ${r} was not rotated'
	}
	m.weight_loader.release_aqua_kv_resources()
}

fn sgf_test_apply_bad_layout(mut m Qwen4ExpModel, heads int, head_dim int, rot_dim int, theta f32, slots []i32, extra int) bool {
	m.weight_loader.apply_aqua_kv_pipeline(0, 3, 3, 8, heads, head_dim, rot_dim, theta, 0, slots, []i32{}, extra) or { return true }
	return false
}

// Batched (>1) slots: each slot uses its own position/delta and its own rows;
// a mismatched layout is rejected; slot reset clears last-pos/delta state even
// with SGF toggled off, and a recycled slot starts from a clean zero delta.
fn test_sgf_rerope_batch_slots_and_reset_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	mut sp := cuda.new_stream_pair()
	defer {
		sp.destroy()
	}
	bsz := 2
	extra := 2
	rows := bsz * extra
	heads := 2
	head_dim := 8
	rot_dim := 8
	elems := rows * heads * head_dim
	theta := f32(10000.0)
	k_dev := cuda.malloc_device(u64(elems) * 2) or { panic(err) }
	v_dev := cuda.malloc_device(u64(elems) * 2) or { panic(err) }
	defer {
		cuda.free_device(k_dev)
		cuda.free_device(v_dev)
	}
	orig := sgf_test_input(rows, heads, head_dim)
	assert sp.dma_h2d_sync(k_dev, orig.data, u64(elems) * 2) == 0
	assert sp.dma_h2d_sync(v_dev, orig.data, u64(elems) * 2) == 0
	mut m := Qwen4ExpModel{
		streams:  sp
		yarn_fac: f32(1.0)
	}
	m.act.k_buf = k_dev
	m.act.v_buf = v_dev
	aqua_test_wire(mut m)
	m.weight_loader.aqua_state.sgf_enabled = true
	slots := [i32(3), i32(7)]
	pos0 := [i32(0), 1, 2, 3]
	m.weight_loader.apply_aqua_kv_pipeline(0, 3, rows, 8, heads, head_dim, rot_dim, theta, 0, slots, pos0, extra)!
	k3 := q4rt.sgf_rerope_key(0, 3)
	k7 := q4rt.sgf_rerope_key(0, 7)
	assert m.weight_loader.aqua_state.sgf_last_pos[k3] == 2
	assert m.weight_loader.aqua_state.sgf_last_pos[k7] == 4
	// Slot 0 rows 0..1 jump to 6/7 (delta 4); slot 1 rows 2..3 jump to 9/10 (delta 5).
	assert sp.dma_h2d_sync(k_dev, orig.data, u64(elems) * 2) == 0
	pos1 := [i32(6), 7, 9, 10]
	m.weight_loader.apply_aqua_kv_pipeline(0, 3, rows, 8, heads, head_dim, rot_dim, theta, 6, slots, pos1, extra)!
	assert m.weight_loader.aqua_state.sgf_last_pos[k3] == 8
	assert m.weight_loader.aqua_state.sgf_last_pos[k7] == 11
	d3 := m.weight_loader.aqua_state.sgf_delta_dev[k3] or { panic('missing slot3 delta') }
	d7 := m.weight_loader.aqua_state.sgf_delta_dev[k7] or { panic('missing slot7 delta') }
	mut dv3 := []f32{len: 2}
	mut dv7 := []f32{len: 2}
	assert sp.dma_d2h_sync(dv3.data, d3, 8) == 0
	assert sp.dma_d2h_sync(dv7.data, d7, 8) == 0
	assert dv3[0] == 4.0 && dv3[1] == 4.0
	assert dv7[0] == 5.0 && dv7[1] == 5.0
	mut got := []u16{len: elems}
	assert sp.dma_d2h_sync(got.data, k_dev, u64(elems) * 2) == 0
	ref := sgf_cpu_rerope_rows(orig, rows, heads, head_dim, rot_dim, [f32(4.0), 4.0, 5.0, 5.0], theta)
	for i in 0..elems {
		dv := math.abs(adapters.f16_bits_to_f32(got[i]) - adapters.f16_bits_to_f32(ref[i]))
		assert dv < 0.02, 'batch slot rerope mismatch at ${i}: got=${adapters.f16_bits_to_f32(got[i])} ref=${adapters.f16_bits_to_f32(ref[i])}'
	}
	row_stride := heads * head_dim
	for r in 0..rows {
		assert sgf_test_max_diff(got, orig, r * row_stride, (r + 1) * row_stride) > 0.05, 'batch row ${r} was not rotated'
	}
	// Silently wrong batch layout must be rejected (not rotate the wrong rows).
	assert sgf_test_apply_bad_layout(mut m, heads, head_dim, rot_dim, theta, slots, extra), 'inconsistent batch layout must fail closed'
	// Recycle slot 3: SGF state (last-pos + staged delta) must clear.
	m.reset_slot_state(3)
	assert k3 !in m.weight_loader.aqua_state.sgf_last_pos
	assert k7 in m.weight_loader.aqua_state.sgf_last_pos
	assert cuda.stream_synchronize(m.streams.compute) == 0
	mut cleared := []f32{len: 2, init: f32(9.0)}
	assert sp.dma_d2h_sync(cleared.data, d3, 8) == 0
	assert cleared[0] == 0.0 && cleared[1] == 0.0, 'recycled slot delta staging must be cleared'
	// Reused slot 3 begins a fresh sequence at 20: delta must be 0, K untouched.
	assert sp.dma_h2d_sync(k_dev, orig.data, u64(elems) * 2) == 0
	single_slot := [i32(3)]
	single_pos := [i32(20), 21]
	before_reuse := orig.clone()
	m.weight_loader.apply_aqua_kv_pipeline(0, 3, 2, 8, heads, head_dim, rot_dim, theta, 20, single_slot, single_pos, 2)!
	assert m.weight_loader.aqua_state.sgf_last_pos[k3] == 22
	mut reuse_got := []u16{len: 2 * row_stride}
	assert sp.dma_d2h_sync(reuse_got.data, k_dev, u64(reuse_got.len) * 2) == 0
	for i in 0..reuse_got.len {
		assert reuse_got[i] == before_reuse[i], 'reused slot must not rerope the first token with a stale delta'
	}
	// Now a real jump on the reused slot rotates both rows.
	pos_jump := [i32(25), 26]
	m.weight_loader.apply_aqua_kv_pipeline(0, 3, 2, 8, heads, head_dim, rot_dim, theta, 25, single_slot, pos_jump, 2)!
	assert m.weight_loader.aqua_state.sgf_last_pos[k3] == 27
	mut jump_got := []u16{len: 2 * row_stride}
	assert sp.dma_d2h_sync(jump_got.data, k_dev, u64(jump_got.len) * 2) == 0
	jump_ref := sgf_cpu_rerope_rows(before_reuse, 2, heads, head_dim, rot_dim, [f32(3.0), 3.0], theta)
	for i in 0..jump_got.len {
		dv := math.abs(adapters.f16_bits_to_f32(jump_got[i]) - adapters.f16_bits_to_f32(jump_ref[i]))
		assert dv < 0.02, 'reused slot jump mismatch at ${i}'
	}
	// Reset with the feature flag off still clears SGF tracking state (Rule 22).
	m.weight_loader.aqua_state.sgf_enabled = false
	assert k7 in m.weight_loader.aqua_state.sgf_last_pos
	m.reset_slot_state(7)
	assert k7 !in m.weight_loader.aqua_state.sgf_last_pos, 'slot reset must clear SGF state independently of sgf_enabled'
	m.weight_loader.release_aqua_kv_resources()
}

// Prefix-milestone restore is a lifecycle reset: SGF last-pos for the slot must
// be cleared so the next chunk does not apply a stale/negative delta.
fn test_sgf_rerope_prefix_restore_clears_state_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	mut sp := cuda.new_stream_pair()
	defer {
		sp.destroy()
	}
	mut m := Qwen4ExpModel{
		streams:  sp
		yarn_fac: f32(1.0)
	}
	aqua_test_wire(mut m)
	m.weight_loader.aqua_state.sgf_enabled = true
	m.weight_loader.aqua_state.sgf_last_pos[q4rt.sgf_rerope_key(0, 5)] = 19
	m.weight_loader.aqua_state.sgf_last_pos[q4rt.sgf_rerope_key(1, 5)] = 19
	m.weight_loader.aqua_state.sgf_last_pos[q4rt.sgf_rerope_key(0, 6)] = 7
	m.restore_slot_milestone(5, unsafe { nil }, unsafe { nil }, []i64{}, 0)!
	assert q4rt.sgf_rerope_key(0, 5) !in m.weight_loader.aqua_state.sgf_last_pos
	assert q4rt.sgf_rerope_key(1, 5) !in m.weight_loader.aqua_state.sgf_last_pos
	assert m.weight_loader.aqua_state.sgf_last_pos[q4rt.sgf_rerope_key(0, 6)] == 7
}
