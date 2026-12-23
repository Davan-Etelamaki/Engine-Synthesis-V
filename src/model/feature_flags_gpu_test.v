// Scope: GPU behavioral tests for default-off MoE efficiency flags in qwen4_layers/qwen4_mtp.
// Targets: moe_conf_topk -> es_moe_topk_f32 confidence pruning; moe_spec_budget -> es_moe_spec_budget_f32 expert budget pruning/renormalization.
// Invariants: prune=0/thresh>=1/top_k<=2 unchanged; enabled prune drops tail to (-1,0) and rescales survivors; budget pins row0, drops unpinned slots; D2H finite; fails closed without CUDA.
// Roofline: tiny fixed dims (<=32 hidden, <=8 experts), one launch per case, device sync per readback.
module model

import cuda
import math

fn ffgpu_f32_to_f16_bits(x f32) u16 {
	if x == 0.0 {
		return u16(0)
	}
	u := math.f32_bits(x)
	sign := u16((u >> 16) & 0x8000)
	exp := int((u >> 23) & 0xff) - 127 + 15
	mant := u & 0x007fffff
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | u16(0x7c00)
	}
	return sign | u16(exp << 10) | u16(mant >> 13)
}

fn ffgpu_upload_u16(vals []u16) !voidptr {
	d := cuda.malloc_device(u64(vals.len) * 2)!
	rc := cuda.memcpy_sync(d, vals.data, u64(vals.len) * 2, cuda.cuda_memcpy_host_to_device)
	if rc != 0 {
		cuda.free_device(d)
		return error('upload_u16 failed rc=${rc}')
	}
	return d
}

fn ffgpu_upload_i32(vals []i32) !voidptr {
	d := cuda.malloc_device(u64(vals.len) * 4)!
	rc := cuda.memcpy_sync(d, vals.data, u64(vals.len) * 4, cuda.cuda_memcpy_host_to_device)
	if rc != 0 {
		cuda.free_device(d)
		return error('upload_i32 failed rc=${rc}')
	}
	return d
}

fn ffgpu_upload_f32(vals []f32) !voidptr {
	d := cuda.malloc_device(u64(vals.len) * 4)!
	rc := cuda.memcpy_sync(d, vals.data, u64(vals.len) * 4, cuda.cuda_memcpy_host_to_device)
	if rc != 0 {
		cuda.free_device(d)
		return error('upload_f32 failed rc=${rc}')
	}
	return d
}

fn ffgpu_read_i32(d voidptr, n int) []i32 {
	mut out := []i32{len: n}
	rc := cuda.memcpy_sync(out.data, d, u64(n) * 4, cuda.cuda_memcpy_device_to_host)
	assert rc == 0
	return out
}

fn ffgpu_read_f32(d voidptr, n int) []f32 {
	mut out := []f32{len: n}
	rc := cuda.memcpy_sync(out.data, d, u64(n) * 4, cuda.cuda_memcpy_device_to_host)
	assert rc == 0
	return out
}

fn ffgpu_finite(x f32) bool {
	return !math.is_nan(f64(x)) && !math.is_inf(f64(x), 0)
}

fn test_gpu_moe_conf_topk_prune_kernel_enabled_disabled() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA required for MoE kernel oracle'
	hidden_dim := 32
	num_experts := 4
	top_k := 3
	rows := 2
	stream := cuda.Stream(unsafe { nil })
	mut hidden := []u16{len: rows * hidden_dim, init: ffgpu_f32_to_f16_bits(1.0)}
	// Expert gate logits (hidden=all 1.0): 32, 31, 30, 0 -> normalized top3 .665/.245/.090.
	mut gate := []u16{len: num_experts * hidden_dim}
	gate_scales := [f32(1.0), f32(0.96875), f32(0.9375), f32(0.0)]
	for e in 0 .. num_experts {
		for d in 0 .. hidden_dim {
			gate[e * hidden_dim + d] = ffgpu_f32_to_f16_bits(gate_scales[e])
		}
	}
	d_hidden := ffgpu_upload_u16(hidden) or { panic(err) }
	defer { cuda.free_device(d_hidden) }
	d_gate := ffgpu_upload_u16(gate) or { panic(err) }
	defer { cuda.free_device(d_gate) }
	d_ids := cuda.malloc_device(u64(rows * top_k) * 4) or { panic(err) }
	defer { cuda.free_device(d_ids) }
	d_wts := cuda.malloc_device(u64(rows * top_k) * 4) or { panic(err) }
	defer { cuda.free_device(d_wts) }
	d_shared := cuda.malloc_device(u64(rows) * 4) or { panic(err) }
	defer { cuda.free_device(d_shared) }

	run_route := fn [d_hidden, d_gate, d_ids, d_wts, d_shared, stream, hidden_dim, num_experts, top_k, rows](thresh f32, tk int) ([]i32, []f32) {
		// Poison outputs before every launch so stale values cannot masquerade as results.
		poison_ids := []i32{len: rows * top_k, init: i32(12345)}
		poison_wts := []f32{len: rows * top_k, init: f32(-7.0)}
		assert cuda.memcpy_sync(d_ids, poison_ids.data, u64(poison_ids.len) * 4,
			cuda.cuda_memcpy_host_to_device) == 0
		assert cuda.memcpy_sync(d_wts, poison_wts.data, u64(poison_wts.len) * 4,
			cuda.cuda_memcpy_host_to_device) == 0
		rc := cuda.moe_topk_f32(d_hidden, d_gate, unsafe { &i32(d_ids) }, unsafe { &f32(d_wts) }, unsafe { &f32(d_shared) },
			unsafe { nil }, i32(rows), i32(hidden_dim), i32(num_experts), i32(tk), thresh, stream)
		assert rc == 0
		assert cuda.stream_synchronize(stream) == 0
		return ffgpu_read_i32(d_ids, rows * top_k), ffgpu_read_f32(d_wts, rows * top_k)
	}

	// Disabled: threshold 0.0 keeps all 3 routed experts per row.
	ids_off, wts_off := run_route(f32(0.0), top_k)
	for r in 0 .. rows {
		mut sum := f32(0.0)
		for k in 0 .. top_k {
			idx := r * top_k + k
			assert ids_off[idx] >= 0 && ids_off[idx] < num_experts
			assert ffgpu_finite(wts_off[idx]) && wts_off[idx] > 0.0
			sum += wts_off[idx]
		}
		assert math.abs(f64(sum) - 1.0) < 1e-4
	}
	// Enabled: top1 mass .665 then top2 crosses .85 target, so the third expert is pruned.
	ids_on, wts_on := run_route(f32(0.85), top_k)
	for r in 0 .. rows {
		base := r * top_k
		assert ids_on[base] >= 0 && ids_on[base] < num_experts
		assert ids_on[base + 1] >= 0 && ids_on[base + 1] < num_experts
		assert ids_on[base + 2] == i32(-1), 'third expert must be pruned to -1 (row ${r})'
		assert wts_on[base + 2] == f32(0.0), 'pruned weight must be zero (row ${r})'
		assert ffgpu_finite(wts_on[base]) && wts_on[base] > wts_off[base]
		assert ffgpu_finite(wts_on[base + 1]) && wts_on[base + 1] > 0.0
		// Surviving weights are rescaled upward (L1 or LDA RMS-preserving) without exceeding the original mass.
		sum := wts_on[base] + wts_on[base + 1]
		assert sum >= wts_off[base] + wts_off[base + 1] - 1e-4
		assert sum <= 1.0 + 1e-4
		assert ids_on[base] == ids_off[base] && ids_on[base + 1] == ids_off[base + 1]
	}
	// Boundary threshold 1.0 is outside the prune domain and must leave routing unchanged.
	ids_one, wts_one := run_route(f32(1.0), top_k)
	for i in 0 .. rows * top_k {
		assert ids_one[i] == ids_off[i]
		assert math.abs(f64(wts_one[i] - wts_off[i])) < 1e-6
	}
	// top_k <= 2 disables pruning even with an aggressive threshold.
	ids_two, wts_two := run_route(f32(0.85), 2)
	for i in 0 .. rows * 2 {
		assert ids_two[i] >= 0 && ids_two[i] < num_experts
		assert ffgpu_finite(wts_two[i]) && wts_two[i] > 0.0
	}
}

fn test_gpu_moe_spec_budget_kernel_prune_and_renormalize() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA required for MoE budget oracle'
	rows := 3
	stride := 3
	top_k := 2
	num_experts := 4
	stream := cuda.Stream(unsafe { nil })
	orig_ids := [
		i32(0), i32(1), i32(-1),
		i32(0), i32(2), i32(-1),
		i32(2), i32(3), i32(-1),
	]
	orig_wts := [
		f32(0.6), f32(0.4), f32(0.0),
		f32(0.5), f32(0.5), f32(0.0),
		f32(0.7), f32(0.3), f32(0.0),
	]
	d_ids := ffgpu_upload_i32(orig_ids) or { panic(err) }
	defer { cuda.free_device(d_ids) }
	d_wts := ffgpu_upload_f32(orig_wts) or { panic(err) }
	defer { cuda.free_device(d_wts) }

	reset_buffers := fn [d_ids, d_wts, orig_ids, orig_wts]() {
		assert cuda.memcpy_sync(d_ids, orig_ids.data, u64(orig_ids.len) * 4,
			cuda.cuda_memcpy_host_to_device) == 0
		assert cuda.memcpy_sync(d_wts, orig_wts.data, u64(orig_wts.len) * 4,
			cuda.cuda_memcpy_host_to_device) == 0
	}

	// budget_b=2 keeps row0 pinned experts {0,1}; rows 1..2 are pruned and renormalized.
	reset_buffers()
	mut rc := cuda.moe_spec_budget_f32(unsafe { &i32(d_ids) }, unsafe { &f32(d_wts) }, i32(rows), i32(stride), i32(top_k),
		i32(num_experts), i32(2), stream)
	assert rc == 0
	assert cuda.stream_synchronize(stream) == 0
	ids_out := ffgpu_read_i32(d_ids, rows * stride)
	wts_out := ffgpu_read_f32(d_wts, rows * stride)
	// Row 0 is pinned and untouched.
	for k in 0 .. top_k {
		assert ids_out[k] == orig_ids[k]
		assert math.abs(f64(wts_out[k] - orig_wts[k])) < 1e-6
	}
	// Row 1: expert 2 dropped, expert 0 weight scaled from .5 to 1.0 (orig_sum/kept_sum).
	assert ids_out[3] == i32(0)
	assert math.abs(f64(wts_out[3]) - 1.0) < 1e-5
	assert ids_out[4] == i32(-1)
	assert wts_out[4] == f32(0.0)
	// Row 2: both experts dropped (2,3 unpinned), zeroed slots.
	assert ids_out[6] == i32(-1) && wts_out[6] == f32(0.0)
	assert ids_out[7] == i32(-1) && wts_out[7] == f32(0.0)
	for i in 0 .. rows * stride {
		assert ffgpu_finite(wts_out[i])
	}

	// budget_b >= num_experts is a no-op; verify ids/weights remain identical.
	reset_buffers()
	rc = cuda.moe_spec_budget_f32(unsafe { &i32(d_ids) }, unsafe { &f32(d_wts) }, i32(rows), i32(stride), i32(top_k),
		i32(num_experts), i32(num_experts), stream)
	assert rc == 0
	assert cuda.stream_synchronize(stream) == 0
	ids_noop := ffgpu_read_i32(d_ids, rows * stride)
	wts_noop := ffgpu_read_f32(d_wts, rows * stride)
	for i in 0 .. rows * stride {
		assert ids_noop[i] == orig_ids[i]
		assert math.abs(f64(wts_noop[i] - orig_wts[i])) < 1e-6
	}

	// budget_b = 0 is disabled (no-op).
	reset_buffers()
	rc = cuda.moe_spec_budget_f32(unsafe { &i32(d_ids) }, unsafe { &f32(d_wts) }, i32(rows), i32(stride), i32(top_k),
		i32(num_experts), i32(0), stream)
	assert rc == 0
	assert cuda.stream_synchronize(stream) == 0
	ids_zero := ffgpu_read_i32(d_ids, rows * stride)
	wts_zero := ffgpu_read_f32(d_wts, rows * stride)
	for i in 0 .. rows * stride {
		assert ids_zero[i] == orig_ids[i]
		assert math.abs(f64(wts_zero[i] - orig_wts[i])) < 1e-6
	}

	// rows <= 1 is a no-op (row 0 has nothing to prune).
	reset_buffers()
	rc = cuda.moe_spec_budget_f32(unsafe { &i32(d_ids) }, unsafe { &f32(d_wts) }, i32(1), i32(stride), i32(top_k),
		i32(num_experts), i32(2), stream)
	assert rc == 0
	assert cuda.stream_synchronize(stream) == 0
	ids_row1 := ffgpu_read_i32(d_ids, rows * stride)
	for i in 0 .. rows * stride {
		assert ids_row1[i] == orig_ids[i]
	}

	// Invalid top_k > stride must fail closed with a non-zero status.
	rc_bad := cuda.moe_spec_budget_f32(unsafe { &i32(d_ids) }, unsafe { &f32(d_wts) }, i32(rows), i32(stride),
		i32(stride + 1), i32(num_experts), i32(2), stream)
	assert rc_bad != 0
}
