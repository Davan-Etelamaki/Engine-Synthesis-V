module qwen4

// Scope: Block AttnRes observation for prefill rows > 16 (no silent disable).
// Targets: depth_attn_reset, depth_attn_observe.
// Invariants: rows > 16 observes and blends in row tiles, applying the same
// convex block-attention math as decode rows; single-block blend is identity.

import cuda
import math

fn test_depth_attn_observe_rows_gt_16_chunked_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	mut sp := cuda.new_stream_pair()
	defer {
		sp.destroy()
	}
	rows := 20
	dim := 4
	elems := rows * dim
	mut h := []f32{len: elems}
	for i in 0..elems {
		h[i] = f32(i % 7 + 1) * f32(0.25)
	}
	dev := cuda.malloc_device(u64(elems) * 4) or { panic(err) }
	defer {
		cuda.free_device(dev)
	}
	assert sp.dma_h2d_sync(dev, h.data, u64(elems) * 4) == 0
	mut m := Qwen4ExpModel{
		streams: sp
	}
	m.depth_attn_state.enabled = true
	m.depth_attn_state.temp = f32(1.0)
	m.hc_slots.streams_f32 = dev
	m.depth_attn_state.reset(false, &m.hc_slots, &m.act, rows, dim, 1)
	assert m.depth_attn_state.rows == rows
	assert m.depth_attn_state.dim == dim
	st := m.depth_attn_state.observe(0, &m.hc_slots, &m.act, m.streams)!
	assert st.applied, 'rows>16 must apply Block AttnRes, never return unapplied stats'
	assert st.layer_idx == 0
	assert st.block_count == 1
	assert st.weights.len == 1
	assert math.abs(st.weights[0] - f32(1.0)) < f32(1e-5)
	// Single block => convex blend is the identity on the live tile.
	mut out := []f32{len: elems}
	assert sp.dma_d2h_sync(out.data, dev, u64(elems) * 4) == 0
	for i in 0..elems {
		assert math.abs(out[i] - h[i]) < f32(1e-5)
	}
	// Second observation blends two blocks; finite convex combination.
	st2 := m.depth_attn_state.observe(1, &m.hc_slots, &m.act, m.streams)!
	assert st2.applied
	assert st2.block_count == 2
	assert st2.weights.len == 2
	assert math.abs(st2.weights[0] + st2.weights[1] - f32(1.0)) < f32(1e-5)
	assert sp.dma_d2h_sync(out.data, dev, u64(elems) * 4) == 0
	for v in out {
		assert !math.is_nan(v) && !math.is_inf(v, 0)
	}
}
