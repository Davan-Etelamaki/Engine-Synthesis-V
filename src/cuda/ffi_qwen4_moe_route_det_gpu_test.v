// Qwen4 MoE 1-wave fused c1 routing, hidden2048 fastpaths, c1 wnt8 down
// decode, and deterministic grouped gate/up sk1 GPU verification.
module cuda

import math

// =============================================================================
// Source section: ffi_wave220b_gpu_test.v
// =============================================================================

fn wave220b_f32_to_f16(v f32) u16 {
	bits := math.f32_bits(v)
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xff) - 127 + 15
	mant := bits & 0x7fffff
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7c00
	}
	return sign | u16(exp << 10) | u16(mant >> 13)
}

fn wave220b_f16_to_f32(h u16) f32 {
	sign := u32(h & 0x8000) << 16
	exp := int((h >> 10) & 0x1f)
	mant := u32(h & 0x03ff)
	if exp == 0 {
		if mant == 0 {
			return math.f32_from_bits(sign)
		}
		mut m := mant
		mut e := -14
		for (m & 0x0400) == 0 {
			m <<= 1
			e--
		}
		m &= 0x03ff
		return math.f32_from_bits(sign | u32(e + 127) << 23 | (m << 13))
	}
	if exp == 31 {
		return math.f32_from_bits(sign | 0x7f800000 | (mant << 13))
	}
	return math.f32_from_bits(sign | u32(exp - 15 + 127) << 23 | (mant << 13))
}

fn wave220b_cpu_ref(
	h_hidden []u16,
	h_gate_w []u16,
	h_sg_w []u16,
	hidden_dim int,
	num_experts int,
	top_k int,
	norm_topk_prob bool
) ([]i32, []f32, f32) {
	mut h_f32 := []f32{len: hidden_dim}
	for j in 0 .. hidden_dim {
		h_f32[j] = wave220b_f16_to_f32(h_hidden[j])
	}
	mut logits := []f32{len: num_experts}
	for e in 0 .. num_experts {
		mut acc := f32(0.0)
		base := e * hidden_dim
		for j in 0 .. hidden_dim {
			acc += h_f32[j] * wave220b_f16_to_f32(h_gate_w[base + j])
		}
		logits[e] = acc
	}
	mut sg_dot := f32(0.0)
	for j in 0 .. hidden_dim {
		sg_dot += h_f32[j] * wave220b_f16_to_f32(h_sg_w[j])
	}
	sg_val := f32(1.0 / (1.0 + math.exp(f64(-sg_dot))))

	mut used := []bool{len: num_experts, init: false}
	mut ref_ids := []i32{len: top_k + 1}
	mut top_vals := []f32{len: top_k}
	for k in 0 .. top_k {
		mut best_e := -1
		mut best_v := f32(-1e30)
		for e in 0 .. num_experts {
			if used[e] {
				continue
			}
			if best_e < 0 || logits[e] > best_v {
				best_e = e
				best_v = logits[e]
			}
		}
		used[best_e] = true
		ref_ids[k] = i32(best_e)
		top_vals[k] = best_v
	}
	ref_ids[top_k] = i32(num_experts)

	max_l := top_vals[0]
	mut sum_top := f64(0.0)
	for k in 0 .. top_k {
		sum_top += math.exp(f64(top_vals[k] - max_l))
	}
	mut denom := sum_top
	if !norm_topk_prob {
		mut sum_all := f64(0.0)
		for e in 0 .. num_experts {
			sum_all += math.exp(f64(logits[e] - max_l))
		}
		denom = sum_all
	}
	mut ref_wts := []f32{len: top_k + 1}
	for k in 0 .. top_k {
		ref_wts[k] = f32(math.exp(f64(top_vals[k] - max_l)) / (denom + 1e-20))
	}
	ref_wts[top_k] = sg_val
	return ref_ids, ref_wts, sg_val
}

fn wave220b_poison_outputs(
	d_ids voidptr,
	d_wts voidptr,
	d_sg voidptr,
	out_stride int,
	canary_n int,
	canary_i32 i32,
	canary_f32_bits u32,
	stream Stream
) {
	qnan_f32 := math.f32_from_bits(u32(0x7fc00000))
	canary_f32 := math.f32_from_bits(canary_f32_bits)

	mut p_ids := []i32{len: out_stride + canary_n, init: i32(-999)}
	mut p_wts := []f32{len: out_stride + canary_n, init: qnan_f32}
	mut p_sg := []f32{len: 1 + canary_n, init: qnan_f32}
	for i in 0 .. canary_n {
		p_ids[out_stride + i] = canary_i32
		p_wts[out_stride + i] = canary_f32
		p_sg[1 + i] = canary_f32
	}
	assert memcpy_async(d_ids, p_ids.data, u64(p_ids.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_wts, p_wts.data, u64(p_wts.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_sg, p_sg.data, u64(p_sg.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert stream_synchronize(stream) == 0
}

fn wave220b_check_canaries(
	ids []i32,
	wts []f32,
	sg []f32,
	out_stride int,
	canary_n int,
	canary_i32 i32,
	canary_f32_bits u32,
	label string
) {
	for i in 0 .. canary_n {
		assert ids[out_stride + i] == canary_i32, 'wave220b ${label} ids trailing canary clobbered at +${i}'
		assert math.f32_bits(wts[out_stride + i]) == canary_f32_bits, 'wave220b ${label} wts trailing canary clobbered at +${i}'
		assert math.f32_bits(sg[1 + i]) == canary_f32_bits, 'wave220b ${label} sg trailing canary clobbered at +${i}'
	}
}

fn test_gpu_wave220b_moe_route_1wave_fused_c1() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	rows := 1
	hidden_dim := 2560
	num_experts := 512
	top_k := 10
	out_stride := top_k + 1
	canary_n := 32
	canary_i32 := i32(0x13572468)
	canary_f32_bits := u32(0x3f123456)

	mut h_hidden := []u16{len: hidden_dim}
	for j in 0 .. hidden_dim {
		v := f32(((j * 37 + 13) % 251) - 125) * f32(0.015)
		h_hidden[j] = wave220b_f32_to_f16(v)
	}

	mut h_gate_w := []u16{len: num_experts * hidden_dim}
	for e in 0 .. num_experts {
		// Deterministic distinct expert bias so top-10 ordering is well-separated.
		bias := f32(((e * 73 + 19) % 512) - 256) * f32(0.0004)
		base := e * hidden_dim
		for j in 0 .. hidden_dim {
			v := f32((((e * 17 + j * 29 + 7) % 199) - 99)) * f32(0.002) + bias
			h_gate_w[base + j] = wave220b_f32_to_f16(v)
		}
	}

	mut h_sg_w := []u16{len: hidden_dim}
	for j in 0 .. hidden_dim {
		v := f32(((j * 53 + 11) % 197) - 98) * f32(0.003)
		h_sg_w[j] = wave220b_f32_to_f16(v)
	}

	d_hidden := malloc_device(u64(h_hidden.len) * 2) or { panic(err) }
	d_gate_w := malloc_device(u64(h_gate_w.len) * 2) or { panic(err) }
	d_sg_w := malloc_device(u64(h_sg_w.len) * 2) or { panic(err) }
	d_ids := malloc_device(u64(out_stride + canary_n) * 4) or { panic(err) }
	d_wts := malloc_device(u64(out_stride + canary_n) * 4) or { panic(err) }
	d_sg := malloc_device(u64(1 + canary_n) * 4) or { panic(err) }
	assert d_hidden != unsafe { nil } && d_gate_w != unsafe { nil } && d_sg_w != unsafe { nil }
	assert d_ids != unsafe { nil } && d_wts != unsafe { nil } && d_sg != unsafe { nil }
	defer {
		free_device(d_hidden)
		free_device(d_gate_w)
		free_device(d_sg_w)
		free_device(d_ids)
		free_device(d_wts)
		free_device(d_sg)
	}

	assert memcpy_async(d_hidden, h_hidden.data, u64(h_hidden.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_gate_w, h_gate_w.data, u64(h_gate_w.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_sg_w, h_sg_w.data, u64(h_sg_w.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert stream_synchronize(stream) == 0

	for norm_flag in [1, 0] {
		ref_ids, ref_wts, ref_sg := wave220b_cpu_ref(h_hidden, h_gate_w, h_sg_w, hidden_dim, num_experts,
			top_k, norm_flag != 0)

		wave220b_poison_outputs(d_ids, d_wts, d_sg, out_stride, canary_n, canary_i32, canary_f32_bits, stream)
		rc := moe_topk_with_shared_f32(d_hidden, d_gate_w, d_sg_w, unsafe { &i32(d_ids) },
			unsafe { &f32(d_wts) }, unsafe { &f32(d_sg) }, i32(rows), i32(hidden_dim),
			i32(num_experts), i32(top_k), i32(norm_flag), stream)
		assert rc == 0, 'wave220b eager moe_topk_with_shared_f32 failed norm=${norm_flag}: rc=${rc}'
		assert stream_synchronize(stream) == 0

		mut eager_ids := []i32{len: out_stride + canary_n}
		mut eager_wts := []f32{len: out_stride + canary_n}
		mut eager_sg := []f32{len: 1 + canary_n}
		assert memcpy_async(eager_ids.data, d_ids, u64(eager_ids.len) * 4, cuda_memcpy_device_to_host, stream) == 0
		assert memcpy_async(eager_wts.data, d_wts, u64(eager_wts.len) * 4, cuda_memcpy_device_to_host, stream) == 0
		assert memcpy_async(eager_sg.data, d_sg, u64(eager_sg.len) * 4, cuda_memcpy_device_to_host, stream) == 0
		assert stream_synchronize(stream) == 0

		wave220b_check_canaries(eager_ids, eager_wts, eager_sg, out_stride, canary_n, canary_i32,
			canary_f32_bits, 'eager_norm=${norm_flag}')

		for k in 0 .. out_stride {
			assert eager_ids[k] == ref_ids[k], 'wave220b norm=${norm_flag} id mismatch k=${k}: got=${eager_ids[k]} want=${ref_ids[k]}'
			assert !math.is_nan(f64(eager_wts[k])) && !math.is_inf(f64(eager_wts[k]), 0), 'wave220b non-finite weight k=${k}'
			diff := math.abs(f64(eager_wts[k]) - f64(ref_wts[k]))
			assert diff < 1e-3, 'wave220b norm=${norm_flag} weight mismatch k=${k}: got=${eager_wts[k]} want=${ref_wts[k]} diff=${diff}'
		}
		assert !math.is_nan(f64(eager_sg[0])) && !math.is_inf(f64(eager_sg[0]), 0), 'wave220b non-finite sg'
		assert math.abs(f64(eager_sg[0]) - f64(ref_sg)) < 1e-3, 'wave220b sg mismatch: got=${eager_sg[0]} want=${ref_sg}'

		assert stream_begin_capture(stream) == 0
		rc_cap := moe_topk_with_shared_f32(d_hidden, d_gate_w, d_sg_w, unsafe { &i32(d_ids) },
			unsafe { &f32(d_wts) }, unsafe { &f32(d_sg) }, i32(rows), i32(hidden_dim),
			i32(num_experts), i32(top_k), i32(norm_flag), stream)
		assert rc_cap == 0, 'wave220b graph capture failed norm=${norm_flag}: rc=${rc_cap}'
		mut gr := voidptr(unsafe { nil })
		mut ex := voidptr(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0

		mut rep_ids := []i32{len: out_stride + canary_n}
		mut rep_wts := []f32{len: out_stride + canary_n}
		mut rep_sg := []f32{len: 1 + canary_n}
		for rep in 0 .. 10 {
			wave220b_poison_outputs(d_ids, d_wts, d_sg, out_stride, canary_n, canary_i32, canary_f32_bits, stream)
			assert graph_launch(ex, stream) == 0, 'wave220b graph_launch failed norm=${norm_flag} rep=${rep}'
			assert stream_synchronize(stream) == 0, 'wave220b graph sync failed norm=${norm_flag} rep=${rep}'

			assert memcpy_async(rep_ids.data, d_ids, u64(rep_ids.len) * 4, cuda_memcpy_device_to_host, stream) == 0
			assert memcpy_async(rep_wts.data, d_wts, u64(rep_wts.len) * 4, cuda_memcpy_device_to_host, stream) == 0
			assert memcpy_async(rep_sg.data, d_sg, u64(rep_sg.len) * 4, cuda_memcpy_device_to_host, stream) == 0
			assert stream_synchronize(stream) == 0

			wave220b_check_canaries(rep_ids, rep_wts, rep_sg, out_stride, canary_n, canary_i32,
				canary_f32_bits, 'rep=${rep}_norm=${norm_flag}')

			for k in 0 .. out_stride {
				assert rep_ids[k] == eager_ids[k], 'wave220b replay id drift norm=${norm_flag} rep=${rep} k=${k}'
				assert math.f32_bits(rep_wts[k]) == math.f32_bits(eager_wts[k]), 'wave220b replay wt bit drift norm=${norm_flag} rep=${rep} k=${k}'
			}
			assert math.f32_bits(rep_sg[0]) == math.f32_bits(eager_sg[0]), 'wave220b replay sg bit drift norm=${norm_flag} rep=${rep}'
		}
		graph_destroy_pair(gr, ex)
	}
}

// Wave 247 GPU verification test (Law 49 + Law 33):
// Verifies generalized hidden_dim == 2048 fast paths:
//   - rows=1: 1-wave 171-CTA kernel (`moe_router_gemv_1wave_f16_kernel<2048, 1, NORM_TOPK, HAS_PRUNE>`)
//   - rows in [4, 8]: Split-K=4 260-CTA kernel (`moe_router_tf_v2_splitk5_fused_kernel<4, NORM_TOPK, HAS_PRUNE>`)
// Across norm_topk_prob in [1, 0] with Law 33 qNaN/sentinel output poisoning, trailing canaries,
// exact CPU FP32 reference parity, and 10-replay CUDA-graph bit-exact determinism.
fn test_gpu_wave247_moe_route_hidden2048_fastpaths() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	hidden_dim := 2048
	num_experts := 512
	top_k := 10
	out_stride := top_k + 1
	max_rows := 8
	canary_n := 32
	canary_i32 := i32(0x13572468)
	canary_f32_bits := u32(0x3f123456)
	qnan_f32 := math.f32_from_bits(u32(0x7fc00000))
	canary_f32 := math.f32_from_bits(canary_f32_bits)

	mut h_hidden_all := []u16{len: max_rows * hidden_dim}
	for r in 0 .. max_rows {
		row_base := r * hidden_dim
		for j in 0 .. hidden_dim {
			v := f32((((r * 41 + j * 37 + 13) % 251) - 125)) * f32(0.015)
			h_hidden_all[row_base + j] = wave220b_f32_to_f16(v)
		}
	}

	mut h_gate_w := []u16{len: num_experts * hidden_dim}
	for e in 0 .. num_experts {
		bias := f32(((e * 73 + 19) % 512) - 256) * f32(0.0004)
		base := e * hidden_dim
		for j in 0 .. hidden_dim {
			v := f32((((e * 17 + j * 29 + 7) % 199) - 99)) * f32(0.002) + bias
			h_gate_w[base + j] = wave220b_f32_to_f16(v)
		}
	}

	mut h_sg_w := []u16{len: hidden_dim}
	for j in 0 .. hidden_dim {
		v := f32(((j * 53 + 11) % 197) - 98) * f32(0.003)
		h_sg_w[j] = wave220b_f32_to_f16(v)
	}

	d_hidden := malloc_device(u64(h_hidden_all.len) * 2) or { panic(err) }
	d_gate_w := malloc_device(u64(h_gate_w.len) * 2) or { panic(err) }
	d_sg_w := malloc_device(u64(h_sg_w.len) * 2) or { panic(err) }
	d_ids := malloc_device(u64(max_rows * out_stride + canary_n) * 4) or { panic(err) }
	d_wts := malloc_device(u64(max_rows * out_stride + canary_n) * 4) or { panic(err) }
	d_sg := malloc_device(u64(max_rows + canary_n) * 4) or { panic(err) }
	assert d_hidden != unsafe { nil } && d_gate_w != unsafe { nil } && d_sg_w != unsafe { nil }
	assert d_ids != unsafe { nil } && d_wts != unsafe { nil } && d_sg != unsafe { nil }
	defer {
		free_device(d_hidden)
		free_device(d_gate_w)
		free_device(d_sg_w)
		free_device(d_ids)
		free_device(d_wts)
		free_device(d_sg)
	}

	assert memcpy_async(d_hidden, h_hidden_all.data, u64(h_hidden_all.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_gate_w, h_gate_w.data, u64(h_gate_w.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_sg_w, h_sg_w.data, u64(h_sg_w.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert stream_synchronize(stream) == 0

	for rows in [1, 4, 8] {
		out_elems := rows * out_stride
		for norm_flag in [1, 0] {
			mut ref_ids_all := []i32{len: out_elems}
			mut ref_wts_all := []f32{len: out_elems}
			mut ref_sg_all := []f32{len: rows}
			for r in 0 .. rows {
				h_row := unsafe { h_hidden_all[r * hidden_dim..(r + 1) * hidden_dim] }
				r_ids, r_wts, r_sg := wave220b_cpu_ref(h_row, h_gate_w, h_sg_w, hidden_dim,
					num_experts, top_k, norm_flag != 0)
				for k in 0 .. out_stride {
					ref_ids_all[r * out_stride + k] = r_ids[k]
					ref_wts_all[r * out_stride + k] = r_wts[k]
				}
				ref_sg_all[r] = r_sg
			}

			poison := fn [d_ids, d_wts, d_sg, out_elems, rows, canary_n, canary_i32, qnan_f32, canary_f32, stream] () {
				mut p_ids := []i32{len: out_elems + canary_n, init: i32(-999)}
				mut p_wts := []f32{len: out_elems + canary_n, init: qnan_f32}
				mut p_sg := []f32{len: rows + canary_n, init: qnan_f32}
				for i in 0 .. canary_n {
					p_ids[out_elems + i] = canary_i32
					p_wts[out_elems + i] = canary_f32
					p_sg[rows + i] = canary_f32
				}
				assert memcpy_async(d_ids, p_ids.data, u64(p_ids.len) * 4, cuda_memcpy_host_to_device, stream) == 0
				assert memcpy_async(d_wts, p_wts.data, u64(p_wts.len) * 4, cuda_memcpy_host_to_device, stream) == 0
				assert memcpy_async(d_sg, p_sg.data, u64(p_sg.len) * 4, cuda_memcpy_host_to_device, stream) == 0
				assert stream_synchronize(stream) == 0
			}

			poison()
			rc := moe_topk_with_shared_f32(d_hidden, d_gate_w, d_sg_w, unsafe { &i32(d_ids) },
				unsafe { &f32(d_wts) }, unsafe { &f32(d_sg) }, i32(rows), i32(hidden_dim),
				i32(num_experts), i32(top_k), i32(norm_flag), stream)
			assert rc == 0, 'wave247 eager moe_topk_with_shared_f32 failed rows=${rows} norm=${norm_flag}: rc=${rc}'
			assert stream_synchronize(stream) == 0

			mut eager_ids := []i32{len: out_elems + canary_n}
			mut eager_wts := []f32{len: out_elems + canary_n}
			mut eager_sg := []f32{len: rows + canary_n}
			assert memcpy_async(eager_ids.data, d_ids, u64(eager_ids.len) * 4, cuda_memcpy_device_to_host, stream) == 0
			assert memcpy_async(eager_wts.data, d_wts, u64(eager_wts.len) * 4, cuda_memcpy_device_to_host, stream) == 0
			assert memcpy_async(eager_sg.data, d_sg, u64(eager_sg.len) * 4, cuda_memcpy_device_to_host, stream) == 0
			assert stream_synchronize(stream) == 0

			for i in 0 .. canary_n {
				assert eager_ids[out_elems + i] == canary_i32, 'wave247 eager rows=${rows} norm=${norm_flag} ids canary clobbered at +${i}'
				assert math.f32_bits(eager_wts[out_elems + i]) == canary_f32_bits, 'wave247 eager rows=${rows} norm=${norm_flag} wts canary clobbered at +${i}'
				assert math.f32_bits(eager_sg[rows + i]) == canary_f32_bits, 'wave247 eager rows=${rows} norm=${norm_flag} sg canary clobbered at +${i}'
			}

			for idx in 0 .. out_elems {
				assert eager_ids[idx] == ref_ids_all[idx], 'wave247 rows=${rows} norm=${norm_flag} id mismatch idx=${idx}: got=${eager_ids[idx]} want=${ref_ids_all[idx]}'
				assert !math.is_nan(f64(eager_wts[idx])) && !math.is_inf(f64(eager_wts[idx]), 0), 'wave247 non-finite weight rows=${rows} idx=${idx}'
				diff := math.abs(f64(eager_wts[idx]) - f64(ref_wts_all[idx]))
				assert diff < 1e-3, 'wave247 rows=${rows} norm=${norm_flag} wt mismatch idx=${idx}: got=${eager_wts[idx]} want=${ref_wts_all[idx]} diff=${diff}'
			}
			for r in 0 .. rows {
				assert !math.is_nan(f64(eager_sg[r])) && !math.is_inf(f64(eager_sg[r]), 0), 'wave247 non-finite sg rows=${rows} r=${r}'
				assert math.abs(f64(eager_sg[r]) - f64(ref_sg_all[r])) < 1e-3, 'wave247 sg mismatch rows=${rows} r=${r}: got=${eager_sg[r]} want=${ref_sg_all[r]}'
			}

			assert stream_begin_capture(stream) == 0
			rc_cap := moe_topk_with_shared_f32(d_hidden, d_gate_w, d_sg_w, unsafe { &i32(d_ids) },
				unsafe { &f32(d_wts) }, unsafe { &f32(d_sg) }, i32(rows), i32(hidden_dim),
				i32(num_experts), i32(top_k), i32(norm_flag), stream)
			assert rc_cap == 0, 'wave247 graph capture failed rows=${rows} norm=${norm_flag}: rc=${rc_cap}'
			mut gr := voidptr(unsafe { nil })
			mut ex := voidptr(unsafe { nil })
			assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0

			mut rep_ids := []i32{len: out_elems + canary_n}
			mut rep_wts := []f32{len: out_elems + canary_n}
			mut rep_sg := []f32{len: rows + canary_n}
			for rep in 0 .. 10 {
				poison()
				assert graph_launch(ex, stream) == 0, 'wave247 graph_launch failed rows=${rows} norm=${norm_flag} rep=${rep}'
				assert stream_synchronize(stream) == 0, 'wave247 graph sync failed rows=${rows} norm=${norm_flag} rep=${rep}'

				assert memcpy_async(rep_ids.data, d_ids, u64(rep_ids.len) * 4, cuda_memcpy_device_to_host, stream) == 0
				assert memcpy_async(rep_wts.data, d_wts, u64(rep_wts.len) * 4, cuda_memcpy_device_to_host, stream) == 0
				assert memcpy_async(rep_sg.data, d_sg, u64(rep_sg.len) * 4, cuda_memcpy_device_to_host, stream) == 0
				assert stream_synchronize(stream) == 0

				for i in 0 .. canary_n {
					assert rep_ids[out_elems + i] == canary_i32, 'wave247 rep=${rep} rows=${rows} norm=${norm_flag} ids canary clobbered at +${i}'
					assert math.f32_bits(rep_wts[out_elems + i]) == canary_f32_bits, 'wave247 rep=${rep} rows=${rows} norm=${norm_flag} wts canary clobbered at +${i}'
					assert math.f32_bits(rep_sg[rows + i]) == canary_f32_bits, 'wave247 rep=${rep} rows=${rows} norm=${norm_flag} sg canary clobbered at +${i}'
				}

				for idx in 0 .. out_elems {
					assert rep_ids[idx] == eager_ids[idx], 'wave247 replay id drift rows=${rows} norm=${norm_flag} rep=${rep} idx=${idx}'
					assert math.f32_bits(rep_wts[idx]) == math.f32_bits(eager_wts[idx]), 'wave247 replay wt bit drift rows=${rows} norm=${norm_flag} rep=${rep} idx=${idx}'
				}
				for r in 0 .. rows {
					assert math.f32_bits(rep_sg[r]) == math.f32_bits(eager_sg[r]), 'wave247 replay sg bit drift rows=${rows} norm=${norm_flag} rep=${rep} r=${r}'
				}
			}
			graph_destroy_pair(gr, ex)
		}
	}
}

fn test_gpu_moe_route_needle_position_batch_invariance() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	hidden_dim := 2048
	num_experts := 512
	top_k := 10
	out_stride := top_k + 1
	max_rows := 8
	canary_n := 32
	canary_i32 := i32(0x13572468)
	canary_f32_bits := u32(0x3f123456)
	qnan_f32 := math.f32_from_bits(u32(0x7fc00000))
	canary_f32 := math.f32_from_bits(canary_f32_bits)

	mut needle_hidden := []u16{len: hidden_dim}
	for j in 0 .. hidden_dim {
		v := f32(((j * 43 + 17) % 251) - 125) * f32(0.015)
		needle_hidden[j] = wave220b_f32_to_f16(v)
	}
	mut h_gate_w := []u16{len: num_experts * hidden_dim}
	for e in 0 .. num_experts {
		bias := f32(((e * 73 + 19) % 512) - 256) * f32(0.0004)
		base := e * hidden_dim
		for j in 0 .. hidden_dim {
			v := f32((((e * 17 + j * 29 + 7) % 199) - 99)) * f32(0.002) + bias
			h_gate_w[base + j] = wave220b_f32_to_f16(v)
		}
	}
	mut h_sg_w := []u16{len: hidden_dim}
	for j in 0 .. hidden_dim {
		v := f32(((j * 53 + 11) % 197) - 98) * f32(0.003)
		h_sg_w[j] = wave220b_f32_to_f16(v)
	}

	d_hidden := malloc_device(u64(max_rows * hidden_dim) * 2) or { panic(err) }
	d_gate_w := malloc_device(u64(h_gate_w.len) * 2) or { panic(err) }
	d_sg_w := malloc_device(u64(h_sg_w.len) * 2) or { panic(err) }
	d_ids := malloc_device(u64(max_rows * out_stride + canary_n) * 4) or { panic(err) }
	d_wts := malloc_device(u64(max_rows * out_stride + canary_n) * 4) or { panic(err) }
	d_sg := malloc_device(u64(max_rows + canary_n) * 4) or { panic(err) }
	defer {
		free_device(d_hidden)
		free_device(d_gate_w)
		free_device(d_sg_w)
		free_device(d_ids)
		free_device(d_wts)
		free_device(d_sg)
	}

	assert memcpy_async(d_gate_w, h_gate_w.data, u64(h_gate_w.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_sg_w, h_sg_w.data, u64(h_sg_w.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	for norm_flag in [1, 0] {
		assert memcpy_async(d_hidden, needle_hidden.data, u64(hidden_dim) * 2, cuda_memcpy_host_to_device, stream) == 0
		wave220b_poison_outputs(d_ids, d_wts, d_sg, out_stride, canary_n, canary_i32, canary_f32_bits, stream)
		assert moe_topk_with_shared_f32(d_hidden, d_gate_w, d_sg_w, unsafe { &i32(d_ids) },
			unsafe { &f32(d_wts) }, unsafe { &f32(d_sg) }, 1, i32(hidden_dim), i32(num_experts),
			i32(top_k), i32(norm_flag), stream) == 0
		assert stream_synchronize(stream) == 0
		mut ref_ids := []i32{len: out_stride + canary_n}
		mut ref_wts := []f32{len: out_stride + canary_n}
		mut ref_sg := []f32{len: 1 + canary_n}
		assert memcpy_async(ref_ids.data, d_ids, u64(ref_ids.len) * 4, cuda_memcpy_device_to_host, stream) == 0
		assert memcpy_async(ref_wts.data, d_wts, u64(ref_wts.len) * 4, cuda_memcpy_device_to_host, stream) == 0
		assert memcpy_async(ref_sg.data, d_sg, u64(ref_sg.len) * 4, cuda_memcpy_device_to_host, stream) == 0
		assert stream_synchronize(stream) == 0
		wave220b_check_canaries(ref_ids, ref_wts, ref_sg, out_stride, canary_n, canary_i32, canary_f32_bits, 'needle_solo_norm=${norm_flag}')
		for k in 0 .. top_k {
			assert ref_ids[k] >= 0 && ref_ids[k] < num_experts, 'invalid solo expert id k=${k}: ${ref_ids[k]}'
			assert !math.is_nan(f64(ref_wts[k])) && !math.is_inf(f64(ref_wts[k]), 0), 'non-finite solo weight k=${k}'
		}
		assert ref_ids[top_k] == i32(num_experts), 'unexpected shared expert sentinel: ${ref_ids[top_k]}'
		assert !math.is_nan(f64(ref_sg[0])) && !math.is_inf(f64(ref_sg[0]), 0), 'non-finite solo sg'

		for bsz in [2, 4, 8] {
			out_elems := bsz * out_stride
			mut h_batch := []u16{len: bsz * hidden_dim}
			mut p_ids := []i32{len: out_elems + canary_n, init: i32(-999)}
			mut p_wts := []f32{len: out_elems + canary_n, init: qnan_f32}
			mut p_sg := []f32{len: bsz + canary_n, init: qnan_f32}
			for i in 0 .. canary_n {
				p_ids[out_elems + i] = canary_i32
				p_wts[out_elems + i] = canary_f32
				p_sg[bsz + i] = canary_f32
			}
			mut got_ids := []i32{len: out_elems + canary_n}
			mut got_wts := []f32{len: out_elems + canary_n}
			mut got_sg := []f32{len: bsz + canary_n}
			for needle_pos in 0 .. bsz {
				for r in 0 .. bsz {
					rbase := r * hidden_dim
					if r == needle_pos {
						for j in 0 .. hidden_dim {
							h_batch[rbase + j] = needle_hidden[j]
						}
					} else {
						for j in 0 .. hidden_dim {
							v := f32((((r * 59 + j * 31 + bsz * 7) % 241) - 120)) * f32(0.014)
							h_batch[rbase + j] = wave220b_f32_to_f16(v)
						}
					}
				}
				assert memcpy_async(d_hidden, h_batch.data, u64(h_batch.len) * 2, cuda_memcpy_host_to_device, stream) == 0
				assert memcpy_async(d_ids, p_ids.data, u64(p_ids.len) * 4, cuda_memcpy_host_to_device, stream) == 0
				assert memcpy_async(d_wts, p_wts.data, u64(p_wts.len) * 4, cuda_memcpy_host_to_device, stream) == 0
				assert memcpy_async(d_sg, p_sg.data, u64(p_sg.len) * 4, cuda_memcpy_host_to_device, stream) == 0
				assert moe_topk_with_shared_f32(d_hidden, d_gate_w, d_sg_w, unsafe { &i32(d_ids) },
					unsafe { &f32(d_wts) }, unsafe { &f32(d_sg) }, i32(bsz), i32(hidden_dim),
					i32(num_experts), i32(top_k), i32(norm_flag), stream) == 0
				assert memcpy_async(got_ids.data, d_ids, u64(got_ids.len) * 4, cuda_memcpy_device_to_host, stream) == 0
				assert memcpy_async(got_wts.data, d_wts, u64(got_wts.len) * 4, cuda_memcpy_device_to_host, stream) == 0
				assert memcpy_async(got_sg.data, d_sg, u64(got_sg.len) * 4, cuda_memcpy_device_to_host, stream) == 0
				assert stream_synchronize(stream) == 0
				for i in 0 .. canary_n {
					assert got_ids[out_elems + i] == canary_i32
					assert math.f32_bits(got_wts[out_elems + i]) == canary_f32_bits
					assert math.f32_bits(got_sg[bsz + i]) == canary_f32_bits
				}
				for k in 0 .. out_stride {
					assert got_ids[needle_pos * out_stride + k] == ref_ids[k], 'norm=${norm_flag} bsz=${bsz} needle_pos=${needle_pos} k=${k} id mismatch'
					diff := math.abs(f64(got_wts[needle_pos * out_stride + k]) - f64(ref_wts[k]))
					assert diff < 1e-4, 'norm=${norm_flag} bsz=${bsz} needle_pos=${needle_pos} k=${k} wt drift=${diff}'
				}
				assert math.abs(f64(got_sg[needle_pos]) - f64(ref_sg[0])) < 1e-4, 'norm=${norm_flag} bsz=${bsz} needle_pos=${needle_pos} sg drift'
			}
		}
	}
}

// =============================================================================
// Source section: ffi_wave223c_gpu_test.v
// =============================================================================

fn w223c_f32_to_f16(v f32) u16 {
	bits := math.f32_bits(v)
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xFF) - 127 + 15
	mant := bits & 0x007FFFFF
	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		m := (mant | 0x00800000) >> u32(1 - exp + 13)
		return sign | u16(m)
	}
	if exp >= 31 {
		return sign | u16(0x7C00)
	}
	return sign | u16(exp << 10) | u16(mant >> 13)
}

fn w223c_f16_to_f32(h u16) f32 {
	sign := u32(h & 0x8000) << 16
	exp := int((h >> 10) & 0x1F)
	mant := u32(h & 0x03FF)
	if exp == 0 {
		if mant == 0 {
			return math.f32_from_bits(sign)
		}
		mut e := -14
		mut m := mant
		for (m & 0x0400) == 0 {
			m <<= 1
			e--
		}
		m &= 0x03FF
		return math.f32_from_bits(sign | u32(e + 127) << 23 | (m << 13))
	}
	if exp == 31 {
		return math.f32_from_bits(sign | u32(0x7F800000) | (mant << 13))
	}
	return math.f32_from_bits(sign | u32(exp - 15 + 127) << 23 | (mant << 13))
}

fn w223c_rel_l2_f16(got []u16, ref []u16, n int) f64 {
	mut num := f64(0.0)
	mut den := f64(0.0)
	for i in 0 .. n {
		va := f64(w223c_f16_to_f32(got[i]))
		vb := f64(w223c_f16_to_f32(ref[i]))
		d := va - vb
		num += d * d
		den += vb * vb
	}
	if den < 1e-12 {
		return math.sqrt(num)
	}
	return math.sqrt(num / den)
}

fn test_wave223c_moe_dn_decode_c1_wnt8_parity_and_graph_replays() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	defer {
		stream_destroy(stream)
	}

	num_exp := 12
	hidden_dim := 2560
	inter_dim := 640
	top_k := 10
	ref_rows := 4
	canary_n := 64
	canary_h := u16(0xCAFE)
	nan_h := u16(0x7E00)

	assert moe_prealloc_workspace(ref_rows, hidden_dim, top_k, stream) == 0
	assert stream_synchronize(stream) == 0

	mut h_x := []u16{len: ref_rows * hidden_dim}
	for r in 0 .. ref_rows {
		for d in 0 .. hidden_dim {
			v := f32(math.sin(f64(d) * 0.017 + f64(r) * 0.37 + 0.11) * 0.05)
			h_x[r * hidden_dim + d] = w223c_f32_to_f16(v)
		}
	}
	mut h_ids := []i32{len: ref_rows * top_k}
	mut h_wts := []f32{len: ref_rows * top_k}
	for r in 0 .. ref_rows {
		for k in 0 .. top_k {
			h_ids[r * top_k + k] = i32((r * 5 + k) % num_exp)
			h_wts[r * top_k + k] = f32(0.08 + f64(k) * 0.015)
		}
	}
	mut h_suh_h := []u16{len: hidden_dim}
	mut h_svh_i := []u16{len: inter_dim}
	mut h_suh_i := []u16{len: inter_dim}
	mut h_svh_h := []u16{len: hidden_dim}
	for i in 0 .. hidden_dim {
		h_suh_h[i] = w223c_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		h_svh_h[i] = w223c_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. inter_dim {
		h_svh_i[i] = w223c_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		h_suh_i[i] = w223c_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	max_bpw := 4
	max_gu_u32 := (hidden_dim / 16) * (inter_dim / 16) * (8 * max_bpw)
	max_dn_u32 := (inter_dim / 16) * (hidden_dim / 16) * (8 * max_bpw)
	mut h_gate := []u32{len: num_exp * max_gu_u32}
	mut h_up := []u32{len: num_exp * max_gu_u32}
	mut h_dn := []u32{len: num_exp * max_dn_u32}
	mut seed := u32(0x223C0001)
	for i in 0 .. h_gate.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_gate[i] = seed
	}
	for i in 0 .. h_up.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_up[i] = seed
	}
	for i in 0 .. h_dn.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_dn[i] = seed
	}

	d_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
	d_ids := malloc_device(u64(h_ids.len) * 4) or { panic(err) }
	d_wts := malloc_device(u64(h_wts.len) * 4) or { panic(err) }
	d_suh_h := malloc_device(u64(hidden_dim) * 2) or { panic(err) }
	d_svh_i := malloc_device(u64(inter_dim) * 2) or { panic(err) }
	d_suh_i := malloc_device(u64(inter_dim) * 2) or { panic(err) }
	d_svh_h := malloc_device(u64(hidden_dim) * 2) or { panic(err) }
	d_gate_all := malloc_device(u64(h_gate.len) * 4) or { panic(err) }
	d_up_all := malloc_device(u64(h_up.len) * 4) or { panic(err) }
	d_dn_all := malloc_device(u64(h_dn.len) * 4) or { panic(err) }
	d_scratch := malloc_device(u64(ref_rows * top_k * inter_dim) * 4) or { panic(err) }
	d_out := malloc_device(u64(ref_rows * hidden_dim + canary_n) * 2) or { panic(err) }
	d_ptrs_gate := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_up := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_dn := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_suh_h := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_svh_i := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_suh_i := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_svh_h := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	defer {
		free_device(d_x)
		free_device(d_ids)
		free_device(d_wts)
		free_device(d_suh_h)
		free_device(d_svh_i)
		free_device(d_suh_i)
		free_device(d_svh_h)
		free_device(d_gate_all)
		free_device(d_up_all)
		free_device(d_dn_all)
		free_device(d_scratch)
		free_device(d_out)
		free_device(d_ptrs_gate)
		free_device(d_ptrs_up)
		free_device(d_ptrs_dn)
		free_device(d_ptrs_suh_h)
		free_device(d_ptrs_svh_i)
		free_device(d_ptrs_suh_i)
		free_device(d_ptrs_svh_h)
	}

	assert memcpy_async(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_ids, h_ids.data, u64(h_ids.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_wts, h_wts.data, u64(h_wts.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_suh_h, h_suh_h.data, u64(hidden_dim) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_svh_i, h_svh_i.data, u64(inter_dim) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_suh_i, h_suh_i.data, u64(inter_dim) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_svh_h, h_svh_h.data, u64(hidden_dim) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_gate_all, h_gate.data, u64(h_gate.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_up_all, h_up.data, u64(h_up.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_dn_all, h_dn.data, u64(h_dn.len) * 4, cuda_memcpy_host_to_device, stream) == 0

	mut h_ptrs_suh_h := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_svh_i := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_suh_i := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_svh_h := []voidptr{len: num_exp, init: unsafe { nil }}
	for e in 0 .. num_exp {
		h_ptrs_suh_h[e] = d_suh_h
		h_ptrs_svh_i[e] = d_svh_i
		h_ptrs_suh_i[e] = d_suh_i
		h_ptrs_svh_h[e] = d_svh_h
	}
	assert memcpy_async(d_ptrs_suh_h, h_ptrs_suh_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_ptrs_svh_i, h_ptrs_svh_i.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_ptrs_suh_i, h_ptrs_suh_i.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_ptrs_svh_h, h_ptrs_svh_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device, stream) == 0
	assert stream_synchronize(stream) == 0

	bpw_ptr := unsafe { &u8(nil) }
	null_suh := unsafe { &voidptr(nil) }

	mut h_poison_ref := []u16{len: ref_rows * hidden_dim + canary_n, init: nan_h}
	for c in 0 .. canary_n {
		h_poison_ref[ref_rows * hidden_dim + c] = canary_h
	}
	mut h_poison_c1 := []u16{len: hidden_dim + canary_n, init: nan_h}
	for c in 0 .. canary_n {
		h_poison_c1[hidden_dim + c] = canary_h
	}

	mut ref_out := []u16{len: ref_rows * hidden_dim + canary_n}
	mut eager_out := []u16{len: hidden_dim + canary_n}
	mut rep_out := []u16{len: hidden_dim + canary_n}

	for bpw in [3, 4] {
		gu_u32 := (hidden_dim / 16) * (inter_dim / 16) * (8 * bpw)
		dn_u32 := (inter_dim / 16) * (hidden_dim / 16) * (8 * bpw)
		mut h_ptrs_gate := []voidptr{len: num_exp, init: unsafe { nil }}
		mut h_ptrs_up := []voidptr{len: num_exp, init: unsafe { nil }}
		mut h_ptrs_dn := []voidptr{len: num_exp, init: unsafe { nil }}
		for e in 0 .. num_exp {
			h_ptrs_gate[e] = unsafe { voidptr(&u8(d_gate_all) + u64(e) * u64(gu_u32) * 4) }
			h_ptrs_up[e] = unsafe { voidptr(&u8(d_up_all) + u64(e) * u64(gu_u32) * 4) }
			h_ptrs_dn[e] = unsafe { voidptr(&u8(d_dn_all) + u64(e) * u64(dn_u32) * 4) }
		}
		assert memcpy_async(d_ptrs_gate, h_ptrs_gate.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device, stream) == 0
		assert memcpy_async(d_ptrs_up, h_ptrs_up.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device, stream) == 0
		assert memcpy_async(d_ptrs_dn, h_ptrs_dn.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device, stream) == 0
		assert stream_synchronize(stream) == 0

		for cb in [0, 1, 2] {
			for use_dn_suh in [false, true] {
				dn_suh_arg := if use_dn_suh { unsafe { &voidptr(d_ptrs_suh_i) } } else { null_suh }

				// Reference run: rows = 4.
				assert memcpy_async(d_out, h_poison_ref.data, u64(h_poison_ref.len) * 2, cuda_memcpy_host_to_device, stream) == 0
				rc_ref := unsafe {
					moe_experts_exl3_mixed(d_x, &i32(d_ids), &f32(d_wts),
						&voidptr(d_ptrs_gate), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
						&voidptr(d_ptrs_up), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
						&voidptr(d_ptrs_dn), dn_suh_arg, &voidptr(d_ptrs_svh_h),
						d_scratch, d_out, ref_rows, hidden_dim, inter_dim, top_k,
						bpw, bpw, bpw_ptr, bpw_ptr, bpw_ptr, cb, stream)
				}
				assert rc_ref == 0, 'wave223c ref rows=4 failed bpw=${bpw} cb=${cb} suh=${use_dn_suh}: rc=${rc_ref}'
				assert memcpy_async(ref_out.data, d_out, u64(ref_out.len) * 2, cuda_memcpy_device_to_host, stream) == 0
				assert stream_synchronize(stream) == 0
				for c in 0 .. canary_n {
					assert ref_out[ref_rows * hidden_dim + c] == canary_h, 'wave223c ref canary corrupted bpw=${bpw} cb=${cb} suh=${use_dn_suh} c=${c}'
				}

				// Eager c=1 run (single-barrier WNT=8, SPLIT_K=1 Down decode).
				assert memcpy_async(d_out, h_poison_c1.data, u64(h_poison_c1.len) * 2, cuda_memcpy_host_to_device, stream) == 0
				rc_c1 := unsafe {
					moe_experts_exl3_mixed(d_x, &i32(d_ids), &f32(d_wts),
						&voidptr(d_ptrs_gate), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
						&voidptr(d_ptrs_up), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
						&voidptr(d_ptrs_dn), dn_suh_arg, &voidptr(d_ptrs_svh_h),
						d_scratch, d_out, 1, hidden_dim, inter_dim, top_k,
						bpw, bpw, bpw_ptr, bpw_ptr, bpw_ptr, cb, stream)
				}
				assert rc_c1 == 0, 'wave223c c=1 failed bpw=${bpw} cb=${cb} suh=${use_dn_suh}: rc=${rc_c1}'
				assert memcpy_async(eager_out.data, d_out, u64(eager_out.len) * 2, cuda_memcpy_device_to_host, stream) == 0
				assert stream_synchronize(stream) == 0

				for c in 0 .. canary_n {
					assert eager_out[hidden_dim + c] == canary_h, 'wave223c eager canary corrupted bpw=${bpw} cb=${cb} suh=${use_dn_suh} c=${c}'
				}
				mut nonzero := 0
				for i in 0 .. hidden_dim {
					v := f64(w223c_f16_to_f32(eager_out[i]))
					assert !math.is_nan(v) && !math.is_inf(v, 0), 'wave223c non-finite bpw=${bpw} cb=${cb} suh=${use_dn_suh} i=${i}'
					if math.abs(v) > 1e-6 {
						nonzero++
					}
				}
				assert nonzero > hidden_dim / 2, 'wave223c output unexpectedly sparse bpw=${bpw} cb=${cb} suh=${use_dn_suh}: nonzero=${nonzero}'

				// 2-stage GU+SiLU+DN FP16 intermediate rounding between c=1 and rows=4 MMA.
				rel := w223c_rel_l2_f16(eager_out, ref_out, hidden_dim)
				assert rel < 2e-3, 'wave223c c=1 vs rows=4 rel_l2=${rel} >= 2e-3 bpw=${bpw} cb=${cb} suh=${use_dn_suh}'

				// Capture CUDA graph at rows=1 and replay 10x with Law 33 NaN poisoning before each replay.
				assert stream_begin_capture(stream) == 0
				rc_cap := unsafe {
					moe_experts_exl3_mixed(d_x, &i32(d_ids), &f32(d_wts),
						&voidptr(d_ptrs_gate), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
						&voidptr(d_ptrs_up), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
						&voidptr(d_ptrs_dn), dn_suh_arg, &voidptr(d_ptrs_svh_h),
						d_scratch, d_out, 1, hidden_dim, inter_dim, top_k,
						bpw, bpw, bpw_ptr, bpw_ptr, bpw_ptr, cb, stream)
				}
				assert rc_cap == 0, 'wave223c capture failed bpw=${bpw} cb=${cb} suh=${use_dn_suh}: rc=${rc_cap}'
				mut gr := Graph(unsafe { nil })
				mut ex := GraphExec(unsafe { nil })
				assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0

				for rep in 0 .. 10 {
					assert memcpy_async(d_out, h_poison_c1.data, u64(h_poison_c1.len) * 2, cuda_memcpy_host_to_device, stream) == 0
					assert graph_launch(ex, stream) == 0
					assert memcpy_async(rep_out.data, d_out, u64(rep_out.len) * 2, cuda_memcpy_device_to_host, stream) == 0
					assert stream_synchronize(stream) == 0
					for c in 0 .. canary_n {
						assert rep_out[hidden_dim + c] == canary_h, 'wave223c replay ${rep} canary corrupted bpw=${bpw} cb=${cb} suh=${use_dn_suh} c=${c}'
					}
					for i in 0 .. hidden_dim {
						assert rep_out[i] == eager_out[i], 'wave223c replay ${rep} mismatch bpw=${bpw} cb=${cb} suh=${use_dn_suh} i=${i}'
					}
				}
				graph_destroy_pair(gr, ex)
			}
		}
	}
}

// =============================================================================
// Source section: ffi_wave226a_gpu_test.v
// =============================================================================

fn w226a_f32_to_f16(v f32) u16 {
	bits := math.f32_bits(v)
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xFF) - 127 + 15
	mant := bits & 0x007FFFFF
	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		m := (mant | 0x00800000) >> u32(1 - exp + 13)
		return sign | u16(m)
	}
	if exp >= 31 {
		return sign | u16(0x7C00)
	}
	return sign | u16(exp << 10) | u16(mant >> 13)
}

fn w226a_f16_to_f32(h u16) f32 {
	sign := u32(h & 0x8000) << 16
	exp := int((h >> 10) & 0x1F)
	mant := u32(h & 0x03FF)
	if exp == 0 {
		if mant == 0 {
			return math.f32_from_bits(sign)
		}
		mut e := -14
		mut m := mant
		for (m & 0x0400) == 0 {
			m <<= 1
			e--
		}
		m &= 0x03FF
		return math.f32_from_bits(sign | u32(e + 127) << 23 | (m << 13))
	}
	if exp == 31 {
		return math.f32_from_bits(sign | u32(0x7F800000) | (mant << 13))
	}
	return math.f32_from_bits(sign | u32(exp - 15 + 127) << 23 | (mant << 13))
}

fn w226a_silu(x f32) f32 {
	return x / (f32(1.0) + f32(math.exp(-f64(x))))
}

fn w226a_rel_l2_f32(got []u16, want []f32, n int, label string) f64 {
	mut num := f64(0.0)
	mut den := f64(0.0)
	for i in 0 .. n {
		va := f64(w226a_f16_to_f32(got[i]))
		vb := f64(want[i])
		assert !math.is_nan(va) && !math.is_inf(va, 0), 'wave226a ${label} non-finite at i=${i}: bits=0x${got[i]:04x}'
		d := va - vb
		num += d * d
		den += vb * vb
	}
	if den < 1e-12 {
		return math.sqrt(num)
	}
	return math.sqrt(num / den)
}

fn w226a_cpu_moe_ref(h_x []u16, h_ids []i32, h_wts []f32, w_gate [][]f32, w_up [][]f32, w_dn [][]f32, rows int, hidden_dim int, inter_dim int, top_k int) []f32 {
	mut out := []f32{len: rows * hidden_dim}
	mut act := []f32{len: inter_dim}
	mut x_f32 := []f32{len: rows * hidden_dim}
	for i in 0 .. rows * hidden_dim {
		x_f32[i] = w226a_f16_to_f32(h_x[i])
	}
	unsafe {
		xp := &f32(x_f32.data)
		ap := &f32(act.data)
		op := &f32(out.data)
		for r in 0 .. rows {
			xr := xp + r * hidden_dim
			orow := op + r * hidden_dim
			for k in 0 .. top_k {
				eid := int(h_ids[r * top_k + k])
				wt := h_wts[r * top_k + k]
				wgp := &f32(w_gate[eid].data)
				wup := &f32(w_up[eid].data)
				wdp := &f32(w_dn[eid].data)
				for j in 0 .. inter_dim {
					mut g_acc := f32(0.0)
					mut u_acc := f32(0.0)
					gu_off := j * hidden_dim
					wgr := wgp + gu_off
					wur := wup + gu_off
					for d in 0 .. hidden_dim {
						xv := xr[d]
						g_acc += xv * wgr[d]
						u_acc += xv * wur[d]
					}
					ap[j] = w226a_silu(g_acc) * u_acc
				}
				for d in 0 .. hidden_dim {
					mut d_acc := f32(0.0)
					wdr := wdp + d * inter_dim
					for j in 0 .. inter_dim {
						d_acc += ap[j] * wdr[j]
					}
					orow[d] += wt * d_acc
				}
			}
		}
	}
	return out
}

fn test_wave226a_moe_grouped_use_det_and_gu_sk1_parity_and_graph_replays() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	prev_ballot := get_moe_ballot_verify_enabled()
	set_moe_ballot_verify_enabled(0)
	defer {
		set_moe_ballot_verify_enabled(prev_ballot)
	}

	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	num_exp := 8
	hidden_dim := 512
	inter_dim := 640
	top_k := 10
	max_rows := 8
	canary_n := 64
	canary_h := u16(0xCAFE)
	nan_h := u16(0x7E00)

	assert moe_prealloc_workspace(max_rows, hidden_dim, top_k, stream) == 0
	assert stream_synchronize(stream) == 0

	mut h_x := []u16{len: max_rows * hidden_dim}
	for r in 0 .. max_rows {
		for d in 0 .. hidden_dim {
			v := f32(math.sin(f64(d) * 0.023 + f64(r) * 0.41 + 0.13) * 0.06)
			h_x[r * hidden_dim + d] = w226a_f32_to_f16(v)
		}
	}
	mut h_ids := []i32{len: max_rows * top_k}
	mut h_wts := []f32{len: max_rows * top_k}
	for r in 0 .. max_rows {
		for k in 0 .. top_k {
			h_ids[r * top_k + k] = i32((r * 3 + k) % num_exp)
			h_wts[r * top_k + k] = f32(0.07 + f64(k) * 0.012)
		}
	}

	mut h_suh_h := []u16{len: hidden_dim}
	mut h_svh_i := []u16{len: inter_dim}
	mut h_suh_i := []u16{len: inter_dim}
	mut h_svh_h := []u16{len: hidden_dim}
	for i in 0 .. hidden_dim {
		h_suh_h[i] = w226a_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		h_svh_h[i] = w226a_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. inter_dim {
		h_svh_i[i] = w226a_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		h_suh_i[i] = w226a_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	max_bpw := 4
	max_gu_u32 := (hidden_dim / 16) * (inter_dim / 16) * (8 * max_bpw)
	max_dn_u32 := (inter_dim / 16) * (hidden_dim / 16) * (8 * max_bpw)
	mut h_gate := []u32{len: num_exp * max_gu_u32}
	mut h_up := []u32{len: num_exp * max_gu_u32}
	mut h_dn := []u32{len: num_exp * max_dn_u32}
	mut seed := u32(0x226A0001)
	for i in 0 .. h_gate.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_gate[i] = seed
	}
	for i in 0 .. h_up.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_up[i] = seed
	}
	for i in 0 .. h_dn.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_dn[i] = seed
	}

	d_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
	d_ids := malloc_device(u64(h_ids.len) * 4) or { panic(err) }
	d_wts := malloc_device(u64(h_wts.len) * 4) or { panic(err) }
	d_suh_h := malloc_device(u64(hidden_dim) * 2) or { panic(err) }
	d_svh_i := malloc_device(u64(inter_dim) * 2) or { panic(err) }
	d_suh_i := malloc_device(u64(inter_dim) * 2) or { panic(err) }
	d_svh_h := malloc_device(u64(hidden_dim) * 2) or { panic(err) }
	d_gate_all := malloc_device(u64(h_gate.len) * 4) or { panic(err) }
	d_up_all := malloc_device(u64(h_up.len) * 4) or { panic(err) }
	d_dn_all := malloc_device(u64(h_dn.len) * 4) or { panic(err) }
	d_scratch := malloc_device(u64(max_rows * top_k * inter_dim) * 4) or { panic(err) }
	d_out := malloc_device(u64(max_rows * hidden_dim + canary_n) * 2) or { panic(err) }
	d_deq_gu := malloc_device(u64(hidden_dim * inter_dim) * 4) or { panic(err) }
	d_deq_dn := malloc_device(u64(inter_dim * hidden_dim) * 4) or { panic(err) }
	d_ptrs_gate := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_up := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_dn := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_suh_h := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_svh_i := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_suh_i := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_svh_h := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	defer {
		free_device(d_x)
		free_device(d_ids)
		free_device(d_wts)
		free_device(d_suh_h)
		free_device(d_svh_i)
		free_device(d_suh_i)
		free_device(d_svh_h)
		free_device(d_gate_all)
		free_device(d_up_all)
		free_device(d_dn_all)
		free_device(d_scratch)
		free_device(d_out)
		free_device(d_deq_gu)
		free_device(d_deq_dn)
		free_device(d_ptrs_gate)
		free_device(d_ptrs_up)
		free_device(d_ptrs_dn)
		free_device(d_ptrs_suh_h)
		free_device(d_ptrs_svh_i)
		free_device(d_ptrs_suh_i)
		free_device(d_ptrs_svh_h)
	}

	assert memcpy_async(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_ids, h_ids.data, u64(h_ids.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_wts, h_wts.data, u64(h_wts.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_suh_h, h_suh_h.data, u64(hidden_dim) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_svh_i, h_svh_i.data, u64(inter_dim) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_suh_i, h_suh_i.data, u64(inter_dim) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_svh_h, h_svh_h.data, u64(hidden_dim) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_gate_all, h_gate.data, u64(h_gate.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_up_all, h_up.data, u64(h_up.len) * 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_dn_all, h_dn.data, u64(h_dn.len) * 4, cuda_memcpy_host_to_device, stream) == 0

	mut h_ptrs_suh_h := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_svh_i := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_suh_i := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_svh_h := []voidptr{len: num_exp, init: unsafe { nil }}
	for e in 0 .. num_exp {
		h_ptrs_suh_h[e] = d_suh_h
		h_ptrs_svh_i[e] = d_svh_i
		h_ptrs_suh_i[e] = d_suh_i
		h_ptrs_svh_h[e] = d_svh_h
	}
	assert memcpy_async(d_ptrs_suh_h, h_ptrs_suh_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_ptrs_svh_i, h_ptrs_svh_i.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_ptrs_suh_i, h_ptrs_suh_i.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_ptrs_svh_h, h_ptrs_svh_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device, stream) == 0
	assert stream_synchronize(stream) == 0

	bpw_ptr := unsafe { &u8(nil) }

	for bpw in [3, 4] {
		gu_u32 := (hidden_dim / 16) * (inter_dim / 16) * (8 * bpw)
		dn_u32 := (inter_dim / 16) * (hidden_dim / 16) * (8 * bpw)
		mut h_ptrs_gate := []voidptr{len: num_exp, init: unsafe { nil }}
		mut h_ptrs_up := []voidptr{len: num_exp, init: unsafe { nil }}
		mut h_ptrs_dn := []voidptr{len: num_exp, init: unsafe { nil }}
		for e in 0 .. num_exp {
			h_ptrs_gate[e] = unsafe { voidptr(&u8(d_gate_all) + u64(e) * u64(gu_u32) * 4) }
			h_ptrs_up[e] = unsafe { voidptr(&u8(d_up_all) + u64(e) * u64(gu_u32) * 4) }
			h_ptrs_dn[e] = unsafe { voidptr(&u8(d_dn_all) + u64(e) * u64(dn_u32) * 4) }
		}
		assert memcpy_async(d_ptrs_gate, h_ptrs_gate.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device, stream) == 0
		assert memcpy_async(d_ptrs_up, h_ptrs_up.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device, stream) == 0
		assert memcpy_async(d_ptrs_dn, h_ptrs_dn.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device, stream) == 0
		assert stream_synchronize(stream) == 0

		for cb in [0, 1, 2] {
			mut w_gate := [][]f32{len: num_exp}
			mut w_up := [][]f32{len: num_exp}
			mut w_dn := [][]f32{len: num_exp}
			for e in 0 .. num_exp {
				w_gate[e] = []f32{len: hidden_dim * inter_dim}
				w_up[e] = []f32{len: hidden_dim * inter_dim}
				w_dn[e] = []f32{len: inter_dim * hidden_dim}
				assert eg2_dequant_exl3_had_f32(h_ptrs_gate[e], d_suh_h, d_svh_i, d_deq_gu, hidden_dim, inter_dim, bpw, cb, stream) == 0
				assert memcpy_async(w_gate[e].data, d_deq_gu, u64(hidden_dim * inter_dim) * 4, cuda_memcpy_device_to_host, stream) == 0
				assert eg2_dequant_exl3_had_f32(h_ptrs_up[e], d_suh_h, d_svh_i, d_deq_gu, hidden_dim, inter_dim, bpw, cb, stream) == 0
				assert memcpy_async(w_up[e].data, d_deq_gu, u64(hidden_dim * inter_dim) * 4, cuda_memcpy_device_to_host, stream) == 0
				assert eg2_dequant_exl3_had_f32(h_ptrs_dn[e], d_suh_i, d_svh_h, d_deq_dn, inter_dim, hidden_dim, bpw, cb, stream) == 0
				assert memcpy_async(w_dn[e].data, d_deq_dn, u64(inter_dim * hidden_dim) * 4, cuda_memcpy_device_to_host, stream) == 0
				assert stream_synchronize(stream) == 0
			}

			cpu_ref := w226a_cpu_moe_ref(h_x, h_ids, h_wts, w_gate, w_up, w_dn, max_rows, hidden_dim, inter_dim, top_k)
			for rows in [4, 8] {
				out_n := rows * hidden_dim

				mut h_poison := []u16{len: out_n + canary_n, init: nan_h}
				for c in 0 .. canary_n {
					h_poison[out_n + c] = canary_h
				}
				mut eager_out := []u16{len: out_n + canary_n}
				mut rep_out := []u16{len: out_n + canary_n}

				// Eager run with Law 33 NaN poisoning + trailing canaries.
				assert memcpy_async(d_out, h_poison.data, u64(h_poison.len) * 2, cuda_memcpy_host_to_device, stream) == 0
				rc_eager := unsafe {
					moe_experts_exl3_mixed(d_x, &i32(d_ids), &f32(d_wts),
						&voidptr(d_ptrs_gate), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
						&voidptr(d_ptrs_up), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
						&voidptr(d_ptrs_dn), &voidptr(d_ptrs_suh_i), &voidptr(d_ptrs_svh_h),
						d_scratch, d_out, rows, hidden_dim, inter_dim, top_k,
						bpw, bpw, bpw_ptr, bpw_ptr, bpw_ptr, cb, stream)
				}
				assert rc_eager == 0, 'wave226a eager failed rows=${rows} bpw=${bpw} cb=${cb}: rc=${rc_eager}'
				assert memcpy_async(eager_out.data, d_out, u64(eager_out.len) * 2, cuda_memcpy_device_to_host, stream) == 0
				assert stream_synchronize(stream) == 0

				for c in 0 .. canary_n {
					assert eager_out[out_n + c] == canary_h, 'wave226a eager canary corrupted rows=${rows} bpw=${bpw} cb=${cb} c=${c}'
				}
				rel := w226a_rel_l2_f32(eager_out, cpu_ref, out_n, 'eager rows=${rows} bpw=${bpw} cb=${cb}')
				assert rel < 5e-3, 'wave226a eager vs CPU FP32 ref rel_l2=${rel} >= 5e-3 rows=${rows} bpw=${bpw} cb=${cb}'

				// Capture CUDA graph and replay 10x with Law 33 NaN poisoning before each replay.
				assert stream_begin_capture(stream) == 0
				rc_cap := unsafe {
					moe_experts_exl3_mixed(d_x, &i32(d_ids), &f32(d_wts),
						&voidptr(d_ptrs_gate), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
						&voidptr(d_ptrs_up), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
						&voidptr(d_ptrs_dn), &voidptr(d_ptrs_suh_i), &voidptr(d_ptrs_svh_h),
						d_scratch, d_out, rows, hidden_dim, inter_dim, top_k,
						bpw, bpw, bpw_ptr, bpw_ptr, bpw_ptr, cb, stream)
				}
				assert rc_cap == 0, 'wave226a capture failed rows=${rows} bpw=${bpw} cb=${cb}: rc=${rc_cap}'
				mut gr := Graph(unsafe { nil })
				mut ex := GraphExec(unsafe { nil })
				assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0

				for rep in 0 .. 10 {
					assert memcpy_async(d_out, h_poison.data, u64(h_poison.len) * 2, cuda_memcpy_host_to_device, stream) == 0
					assert graph_launch(ex, stream) == 0
					assert memcpy_async(rep_out.data, d_out, u64(rep_out.len) * 2, cuda_memcpy_device_to_host, stream) == 0
					assert stream_synchronize(stream) == 0
					for c in 0 .. canary_n {
						assert rep_out[out_n + c] == canary_h, 'wave226a replay ${rep} canary corrupted rows=${rows} bpw=${bpw} cb=${cb} c=${c}'
					}
					for i in 0 .. out_n {
						assert rep_out[i] == eager_out[i], 'wave226a replay ${rep} mismatch rows=${rows} bpw=${bpw} cb=${cb} i=${i}'
					}
				}
				graph_destroy_pair(gr, ex)
			}
		}
	}
}
