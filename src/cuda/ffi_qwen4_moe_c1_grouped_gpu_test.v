// Qwen4 MoE shared-expert 1-wave top-k, c1 decode no-down-suh, wnt4/wk4
// L2 128B hints, and grouped b3 c4/c8 CPU-ref parity GPU verification.
module cuda

import math

// =============================================================================
// Source section: ffi_wave212a_gpu_test.v
// =============================================================================

fn wave212a_f32_to_f16(v f32) u16 {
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

fn wave212a_f16_to_f32(h u16) f32 {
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

fn wave212a_rel_l2_f32(got []f32, want []f32, n int, label string) f64 {
	mut diff_sq := f64(0.0)
	mut ref_sq := f64(0.0)
	for i in 0 .. n {
		g := f64(got[i])
		w := f64(want[i])
		assert !math.is_nan(g) && !math.is_inf(g, 0), 'wave212a ${label} non-finite output at idx=${i}: bits=0x${math.f32_bits(got[i]):08x}'
		d := g - w
		diff_sq += d * d
		ref_sq += w * w
	}
	if ref_sq == 0.0 {
		return math.sqrt(diff_sq)
	}
	return math.sqrt(diff_sq / ref_sq)
}

fn wave212a_cpu_ref(
	h_f16 []u16,
	w_f16 []u16,
	sg_f16 []u16,
	rows int,
	hidden_dim int,
	num_experts int,
	top_k int,
	norm_topk bool,
) ([]i32, []f32, []f32) {
	out_stride := top_k + 1
	mut ref_ids := []i32{len: rows * out_stride}
	mut ref_wts := []f32{len: rows * out_stride}
	mut ref_sg := []f32{len: rows}

	mut logits := []f64{len: num_experts}
	mut used := []bool{len: num_experts}

	for r in 0 .. rows {
		h_off := r * hidden_dim
		mut max_l := -1e30
		for e in 0 .. num_experts {
			w_off := e * hidden_dim
			mut acc := f64(0.0)
			for k in 0 .. hidden_dim {
				acc += f64(wave212a_f16_to_f32(h_f16[h_off + k])) * f64(wave212a_f16_to_f32(w_f16[w_off + k]))
			}
			logits[e] = acc
			used[e] = false
			if acc > max_l {
				max_l = acc
			}
		}

		mut sg_acc := f64(0.0)
		for k in 0 .. hidden_dim {
			sg_acc += f64(wave212a_f16_to_f32(h_f16[h_off + k])) * f64(wave212a_f16_to_f32(sg_f16[k]))
		}
		sg_val := f32(1.0 / (1.0 + math.exp(-sg_acc)))
		ref_sg[r] = sg_val

		mut sum_all := f64(0.0)
		for e in 0 .. num_experts {
			sum_all += math.exp(logits[e] - max_l)
		}

		mut sum_topk := f64(0.0)
		mut top_evs := []f64{len: top_k}
		for k in 0 .. top_k {
			mut best_v := -1e30
			mut best_e := -1
			for e in 0 .. num_experts {
				if !used[e] && (best_e < 0 || logits[e] > best_v || (logits[e] == best_v && e < best_e)) {
					best_v = logits[e]
					best_e = e
				}
			}
			used[best_e] = true
			ref_ids[r * out_stride + k] = i32(best_e)
			ev := math.exp(best_v - max_l)
			top_evs[k] = ev
			sum_topk += ev
		}

		denom := if norm_topk { sum_topk } else { sum_all }
		for k in 0 .. top_k {
			ref_wts[r * out_stride + k] = f32(top_evs[k] / (denom + 1e-20))
		}
		ref_ids[r * out_stride + top_k] = i32(num_experts)
		ref_wts[r * out_stride + top_k] = sg_val
	}
	return ref_ids, ref_wts, ref_sg
}

fn wave212a_poison_outputs(
	d_ids voidptr,
	d_wts voidptr,
	d_sg voidptr,
	out_elems int,
	rows int,
	canary_n int,
	canary_i32 i32,
	canary_f32 f32,
	stream Stream,
) {
	f32_qnan := math.f32_from_bits(u32(0x7fc00000))
	mut p_ids := []i32{len: out_elems + canary_n, init: i32(-999)}
	mut p_wts := []f32{len: out_elems + canary_n, init: f32_qnan}
	mut p_sg := []f32{len: rows + canary_n, init: f32_qnan}
	for i in 0 .. canary_n {
		p_ids[out_elems + i] = canary_i32
		p_wts[out_elems + i] = canary_f32
		p_sg[rows + i] = canary_f32
	}
	assert memcpy_sync(d_ids, p_ids.data, u64(p_ids.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_wts, p_wts.data, u64(p_wts.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_sg, p_sg.data, u64(p_sg.len) * 4, cuda_memcpy_host_to_device) == 0
	assert stream_synchronize(stream) == 0
}

fn wave212a_check_canaries(
	ids []i32,
	wts []f32,
	sg []f32,
	out_elems int,
	rows int,
	canary_n int,
	canary_i32 i32,
	canary_f32 f32,
	label string,
) {
	canary_bits := math.f32_bits(canary_f32)
	for i in 0 .. canary_n {
		assert ids[out_elems + i] == canary_i32, 'wave212a ${label} ids canary clobbered at +${i}'
		assert math.f32_bits(wts[out_elems + i]) == canary_bits, 'wave212a ${label} wts canary clobbered at +${i}'
		assert math.f32_bits(sg[rows + i]) == canary_bits, 'wave212a ${label} sg canary clobbered at +${i}'
	}
}

fn test_gpu_wave212a_moe_topk_with_shared_1wave_parity_and_graph() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	hidden_dim := 2560
	num_experts := 512
	top_k := 10
	out_stride := top_k + 1
	max_rows := 8
	canary_n := 32
	canary_i32 := i32(0x5a5a5a5a)
	canary_f32 := math.f32_from_bits(u32(0x3f812345))

	// Deterministic well-separated synthetic inputs so top-K ordering is unambiguous.
	mut h_f16 := []u16{len: max_rows * hidden_dim}
	for r in 0 .. max_rows {
		for k in 0 .. hidden_dim {
			v := f32(math.sin(f64((r + 1) * 31 + k * 7) * 0.013) * 0.25)
			h_f16[r * hidden_dim + k] = wave212a_f32_to_f16(v)
		}
	}
	mut w_f16 := []u16{len: num_experts * hidden_dim}
	for e in 0 .. num_experts {
		// Give each expert a distinct scale + phase so logits have clean separation.
		scale := f64(0.04 + 0.08 * f64((e * 37) % 19) / 19.0)
		for k in 0 .. hidden_dim {
			v := f32(math.cos(f64((e + 3) * 17 + k * 11) * 0.019) * scale)
			w_f16[e * hidden_dim + k] = wave212a_f32_to_f16(v)
		}
	}
	mut sg_f16 := []u16{len: hidden_dim}
	for k in 0 .. hidden_dim {
		v := f32(math.sin(f64(k * 23 + 5) * 0.017) * 0.07)
		sg_f16[k] = wave212a_f32_to_f16(v)
	}

	d_h := malloc_device(u64(h_f16.len) * 2) or { panic('malloc_device d_h failed') }
	d_w := malloc_device(u64(w_f16.len) * 2) or { panic('malloc_device d_w failed') }
	d_sg_w := malloc_device(u64(sg_f16.len) * 2) or { panic('malloc_device d_sg_w failed') }
	d_ids := malloc_device(u64(max_rows * out_stride + canary_n) * 4) or { panic('malloc_device d_ids failed') }
	d_wts := malloc_device(u64(max_rows * out_stride + canary_n) * 4) or { panic('malloc_device d_wts failed') }
	d_sg := malloc_device(u64(max_rows + canary_n) * 4) or { panic('malloc_device d_sg failed') }
	defer {
		free_device(d_h)
		free_device(d_w)
		free_device(d_sg_w)
		free_device(d_ids)
		free_device(d_wts)
		free_device(d_sg)
	}

	assert memcpy_sync(d_h, h_f16.data, u64(h_f16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_w, w_f16.data, u64(w_f16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_sg_w, sg_f16.data, u64(sg_f16.len) * 2, cuda_memcpy_host_to_device) == 0

	for rows in [1, 4, 8] {
		out_elems := rows * out_stride
		for norm_topk_i in [0, 1] {
			norm_topk := norm_topk_i != 0
			label := 'rows=${rows}_norm=${norm_topk_i}'
			ref_ids, ref_wts, ref_sg := wave212a_cpu_ref(h_f16, w_f16, sg_f16, rows, hidden_dim, num_experts, top_k, norm_topk)

			wave212a_poison_outputs(d_ids, d_wts, d_sg, out_elems, rows, canary_n, canary_i32, canary_f32, stream)
			rc := moe_topk_with_shared_f32(d_h, d_w, d_sg_w, d_ids, d_wts, d_sg, i32(rows), i32(hidden_dim), i32(num_experts), i32(top_k), i32(norm_topk_i), stream)
			assert rc == 0, 'wave212a ${label} eager rc=${rc}'
			assert stream_synchronize(stream) == 0

			mut got_ids := []i32{len: out_elems + canary_n}
			mut got_wts := []f32{len: out_elems + canary_n}
			mut got_sg := []f32{len: rows + canary_n}
			assert memcpy_sync(got_ids.data, d_ids, u64(got_ids.len) * 4, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(got_wts.data, d_wts, u64(got_wts.len) * 4, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(got_sg.data, d_sg, u64(got_sg.len) * 4, cuda_memcpy_device_to_host) == 0

			wave212a_check_canaries(got_ids, got_wts, got_sg, out_elems, rows, canary_n, canary_i32, canary_f32, '${label}_eager')

			if rows == 1 {
				for i in 0 .. out_elems {
					assert got_ids[i] == ref_ids[i], 'wave212a ${label} id mismatch at idx=${i}: got=${got_ids[i]} want=${ref_ids[i]}'
				}
				rel_wts := wave212a_rel_l2_f32(got_wts, ref_wts, out_elems, '${label}_wts')
				assert rel_wts < 1e-4, 'wave212a ${label} weights rel_l2=${rel_wts} >= 1e-4'
				rel_sg := wave212a_rel_l2_f32(got_sg, ref_sg, rows, '${label}_sg')
				assert rel_sg < 1e-4, 'wave212a ${label} shared_gate rel_l2=${rel_sg} >= 1e-4'
			} else {
				for r in 0 .. rows {
					row_off := r * out_stride
					for k in 0 .. top_k {
						eid := got_ids[row_off + k]
						w := got_wts[row_off + k]
						assert eid >= 0 && eid < i32(num_experts), 'wave212a ${label} invalid expert id at r=${r} k=${k}: ${eid}'
						assert !math.is_nan(f64(w)) && !math.is_inf(f64(w), 0) && w >= 0.0, 'wave212a ${label} invalid weight at r=${r} k=${k}: ${w}'
						if k > 0 {
							assert w <= got_wts[row_off + k - 1], 'wave212a ${label} weights not sorted descending at r=${r} k=${k}: ${w} > ${got_wts[row_off + k - 1]}'
						}
					}
					assert got_ids[row_off + top_k] == i32(num_experts), 'wave212a ${label} shared id mismatch at r=${r}: got=${got_ids[row_off + top_k]}'
					assert math.f32_bits(got_wts[row_off + top_k]) == math.f32_bits(got_sg[r]), 'wave212a ${label} shared weight mismatch at r=${r}'
				}
				rel_sg := wave212a_rel_l2_f32(got_sg, ref_sg, rows, '${label}_sg')
				assert rel_sg < 5e-3, 'wave212a ${label} shared_gate rel_l2=${rel_sg} >= 5e-3'
			}

			// 3x bit-exact CUDA graph replays with Law 33 NaN poisoning before each replay.
			assert stream_begin_capture(stream) == 0
			rc_cap := moe_topk_with_shared_f32(d_h, d_w, d_sg_w, d_ids, d_wts, d_sg, i32(rows), i32(hidden_dim), i32(num_experts), i32(top_k), i32(norm_topk_i), stream)
			assert rc_cap == 0
			mut gr := voidptr(unsafe { nil })
			mut ex := voidptr(unsafe { nil })
			assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0

			for rep in 0 .. 3 {
				wave212a_poison_outputs(d_ids, d_wts, d_sg, out_elems, rows, canary_n, canary_i32, canary_f32, stream)
				assert graph_launch(ex, stream) == 0
				assert stream_synchronize(stream) == 0

				mut r_ids := []i32{len: out_elems + canary_n}
				mut r_wts := []f32{len: out_elems + canary_n}
				mut r_sg := []f32{len: rows + canary_n}
				assert memcpy_sync(r_ids.data, d_ids, u64(r_ids.len) * 4, cuda_memcpy_device_to_host) == 0
				assert memcpy_sync(r_wts.data, d_wts, u64(r_wts.len) * 4, cuda_memcpy_device_to_host) == 0
				assert memcpy_sync(r_sg.data, d_sg, u64(r_sg.len) * 4, cuda_memcpy_device_to_host) == 0

				wave212a_check_canaries(r_ids, r_wts, r_sg, out_elems, rows, canary_n, canary_i32, canary_f32, '${label}_rep${rep}')
				for i in 0 .. out_elems {
					assert r_ids[i] == got_ids[i], 'wave212a ${label} rep=${rep} id drift at idx=${i}'
					assert math.f32_bits(r_wts[i]) == math.f32_bits(got_wts[i]), 'wave212a ${label} rep=${rep} wt drift at idx=${i}'
				}
				for r in 0 .. rows {
					assert math.f32_bits(r_sg[r]) == math.f32_bits(got_sg[r]), 'wave212a ${label} rep=${rep} sg drift at row=${r}'
				}
			}

			graph_destroy_pair(gr, ex)
		}
	}
}

// =============================================================================
// Source section: ffi_wave216b_gpu_test.v
// =============================================================================

fn w216b_f32_to_f16(v f32) u16 {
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

fn w216b_f16_to_f32(h u16) f32 {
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

fn w216b_rel_l2(a []u16, b []u16) f64 {
	mut num := f64(0.0)
	mut den := f64(0.0)
	for i in 0 .. a.len {
		va := f64(w216b_f16_to_f32(a[i]))
		vb := f64(w216b_f16_to_f32(b[i]))
		d := va - vb
		num += d * d
		den += vb * vb
	}
	if den < 1e-12 {
		return math.sqrt(num)
	}
	return math.sqrt(num / den)
}

fn test_wave216b_moe_c1_decode_no_down_suh() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	defer {
		stream_destroy(stream)
	}

	num_exp := 16
	hidden_dim := 2560
	inter_dim := 640
	top_k := 10
	max_rows := 4
	canary_n := 64
	canary_h := u16(0xCAFE)
	nan_h := u16(0x7E00)

	assert moe_prealloc_workspace(max_rows, hidden_dim, top_k, stream) == 0
	assert stream_synchronize(stream) == 0

	mut h_x := []u16{len: max_rows * hidden_dim}
	for r in 0 .. max_rows {
		for d in 0 .. hidden_dim {
			v := f32(math.sin(f64(d) * 0.017 + f64(r) * 0.31 + 0.05) * 0.03)
			h_x[r * hidden_dim + d] = w216b_f32_to_f16(v)
		}
	}
	mut h_ids := []i32{len: max_rows * top_k}
	mut h_wts := []f32{len: max_rows * top_k}
	for r in 0 .. max_rows {
		for k in 0 .. top_k {
			h_ids[r * top_k + k] = i32((r * 5 + k * 3) % num_exp)
			h_wts[r * top_k + k] = f32(0.08 + f64(k) * 0.012)
		}
	}
	mut h_suh_h := []u16{len: hidden_dim}
	mut h_svh_i := []u16{len: inter_dim}
	mut h_svh_h := []u16{len: hidden_dim}
	for i in 0 .. hidden_dim {
		h_suh_h[i] = w216b_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		h_svh_h[i] = w216b_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. inter_dim {
		h_svh_i[i] = w216b_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	max_bpw := 4
	max_gu_u32 := (hidden_dim / 16) * (inter_dim / 16) * (8 * max_bpw)
	max_dn_u32 := (inter_dim / 16) * (hidden_dim / 16) * (8 * max_bpw)
	mut h_gu := []u32{len: num_exp * max_gu_u32}
	mut h_dn := []u32{len: num_exp * max_dn_u32}
	mut seed := u32(0x216B0001)
	for i in 0 .. h_gu.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_gu[i] = seed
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
	d_svh_h := malloc_device(u64(hidden_dim) * 2) or { panic(err) }
	d_gu_all := malloc_device(u64(h_gu.len) * 4) or { panic(err) }
	d_dn_all := malloc_device(u64(h_dn.len) * 4) or { panic(err) }
	d_scratch := malloc_device(u64(max_rows * top_k * inter_dim) * 4) or { panic(err) }
	d_out := malloc_device(u64(max_rows * hidden_dim + canary_n) * 2) or { panic(err) }
	d_ptrs_gu := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_dn := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_suh_h := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_svh_i := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_svh_h := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	defer {
		free_device(d_x)
		free_device(d_ids)
		free_device(d_wts)
		free_device(d_suh_h)
		free_device(d_svh_i)
		free_device(d_svh_h)
		free_device(d_gu_all)
		free_device(d_dn_all)
		free_device(d_scratch)
		free_device(d_out)
		free_device(d_ptrs_gu)
		free_device(d_ptrs_dn)
		free_device(d_ptrs_suh_h)
		free_device(d_ptrs_svh_i)
		free_device(d_ptrs_svh_h)
	}

	assert memcpy_sync(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ids, h_ids.data, u64(h_ids.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_wts, h_wts.data, u64(h_wts.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh_h, h_suh_h.data, u64(hidden_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_i, h_svh_i.data, u64(inter_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_h, h_svh_h.data, u64(hidden_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_gu_all, h_gu.data, u64(h_gu.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_dn_all, h_dn.data, u64(h_dn.len) * 4, cuda_memcpy_host_to_device) == 0

	mut h_ptrs_gu := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_dn := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_suh_h := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_svh_i := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_svh_h := []voidptr{len: num_exp, init: unsafe { nil }}
	for e in 0 .. num_exp {
		h_ptrs_gu[e] = unsafe { voidptr(&u8(d_gu_all) + u64(e) * u64(max_gu_u32) * 4) }
		h_ptrs_dn[e] = unsafe { voidptr(&u8(d_dn_all) + u64(e) * u64(max_dn_u32) * 4) }
		h_ptrs_suh_h[e] = d_suh_h
		h_ptrs_svh_i[e] = d_svh_i
		h_ptrs_svh_h[e] = d_svh_h
	}
	assert memcpy_sync(d_ptrs_gu, h_ptrs_gu.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_dn, h_ptrs_dn.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_suh_h, h_ptrs_suh_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_svh_i, h_ptrs_svh_i.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_svh_h, h_ptrs_svh_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0

	bpw_ptr := unsafe { &u8(nil) }
	null_suh := unsafe { &voidptr(nil) }
	for bpw in [3, 4] {
		for cb in [0, 1, 2] {
			// Reference run: rows=4 grouped path with d_down_suh == nullptr
			ref_elems := max_rows * hidden_dim
			mut h_ref_poison := []u16{len: ref_elems + canary_n, init: nan_h}
			for c in 0 .. canary_n {
				h_ref_poison[ref_elems + c] = canary_h
			}
			assert memcpy_sync(d_out, h_ref_poison.data, u64(h_ref_poison.len) * 2, cuda_memcpy_host_to_device) == 0
			rc_ref := unsafe {
				moe_experts_exl3_mixed(
					d_x, &i32(d_ids), &f32(d_wts),
					&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
					&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
					&voidptr(d_ptrs_dn), null_suh, &voidptr(d_ptrs_svh_h),
					d_scratch, d_out, max_rows, hidden_dim, inter_dim, top_k,
					bpw, bpw, bpw_ptr, bpw_ptr, bpw_ptr, cb, stream)
			}
			assert rc_ref == 0, 'wave216b ref failed bpw=${bpw} cb=${cb}: rc=${rc_ref}'
			assert stream_synchronize(stream) == 0
			mut ref_out := []u16{len: ref_elems + canary_n}
			assert memcpy_sync(ref_out.data, d_out, u64(ref_out.len) * 2, cuda_memcpy_device_to_host) == 0
			for c in 0 .. canary_n {
				assert ref_out[ref_elems + c] == canary_h, 'wave216b ref canary corrupted bpw=${bpw} cb=${cb} c=${c}'
			}

			// Target run: c=1 decode with d_down_suh == nullptr + Law 33 NaN poisoning + trailing canaries
			n_elems := hidden_dim
			mut h_poison := []u16{len: n_elems + canary_n, init: nan_h}
			for c in 0 .. canary_n {
				h_poison[n_elems + c] = canary_h
			}
			assert memcpy_sync(d_out, h_poison.data, u64(h_poison.len) * 2, cuda_memcpy_host_to_device) == 0
			rc := unsafe {
				moe_experts_exl3_mixed(
					d_x, &i32(d_ids), &f32(d_wts),
					&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
					&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
					&voidptr(d_ptrs_dn), null_suh, &voidptr(d_ptrs_svh_h),
					d_scratch, d_out, 1, hidden_dim, inter_dim, top_k,
					bpw, bpw, bpw_ptr, bpw_ptr, bpw_ptr, cb, stream)
			}
			assert rc == 0, 'wave216b c=1 eager failed bpw=${bpw} cb=${cb}: rc=${rc}'
			assert stream_synchronize(stream) == 0

			mut eager_out := []u16{len: n_elems + canary_n}
			assert memcpy_sync(eager_out.data, d_out, u64(eager_out.len) * 2, cuda_memcpy_device_to_host) == 0
			for c in 0 .. canary_n {
				assert eager_out[n_elems + c] == canary_h, 'wave216b eager canary corrupted bpw=${bpw} cb=${cb} c=${c}'
			}
			mut nonzero := 0
			for i in 0 .. n_elems {
				v := f64(w216b_f16_to_f32(eager_out[i]))
				assert !math.is_nan(v) && !math.is_inf(v, 0), 'wave216b non-finite bpw=${bpw} cb=${cb} i=${i}'
				if math.abs(v) > 1e-6 {
					nonzero++
				}
			}
			assert nonzero > n_elems / 2, 'wave216b output mostly zero bpw=${bpw} cb=${cb}: nonzero=${nonzero}'

			// Reference parity check: c=1 decode vs rows=4 grouped row 0
			rel := w216b_rel_l2(eager_out[..n_elems], ref_out[..n_elems])
			assert rel < 1e-3, 'wave216b parity failed bpw=${bpw} cb=${cb}: rel_l2=${rel}'

			// 3 consecutive CUDA-graph replays asserting bit-exactness with eager output
			assert stream_begin_capture(stream) == 0
			rc_cap := unsafe {
				moe_experts_exl3_mixed(
					d_x, &i32(d_ids), &f32(d_wts),
					&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
					&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
					&voidptr(d_ptrs_dn), null_suh, &voidptr(d_ptrs_svh_h),
					d_scratch, d_out, 1, hidden_dim, inter_dim, top_k,
					bpw, bpw, bpw_ptr, bpw_ptr, bpw_ptr, cb, stream)
			}
			assert rc_cap == 0, 'wave216b graph capture failed bpw=${bpw} cb=${cb}: rc=${rc_cap}'
			mut gr := Graph(unsafe { nil })
			mut ex := GraphExec(unsafe { nil })
			assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
			for rep in 0 .. 3 {
				assert memcpy_sync(d_out, h_poison.data, u64(h_poison.len) * 2, cuda_memcpy_host_to_device) == 0
				assert graph_launch(ex, stream) == 0
				assert stream_synchronize(stream) == 0
				mut g_out := []u16{len: n_elems + canary_n}
				assert memcpy_sync(g_out.data, d_out, u64(g_out.len) * 2, cuda_memcpy_device_to_host) == 0
				for c in 0 .. canary_n {
					assert g_out[n_elems + c] == canary_h, 'wave216b graph canary corrupted bpw=${bpw} cb=${cb} rep=${rep} c=${c}'
				}
				for i in 0 .. n_elems {
					assert g_out[i] == eager_out[i], 'wave216b graph mismatch bpw=${bpw} cb=${cb} rep=${rep} i=${i}'
				}
			}
			graph_destroy_pair(gr, ex)
		}
	}
}

// =============================================================================
// Source section: ffi_wave217a_gpu_test.v
// =============================================================================

fn w217a_f32_to_f16(v f32) u16 {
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

fn w217a_f16_to_f32(h u16) f32 {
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

fn w217a_rel_l2(a []u16, b []u16) f64 {
	mut num := f64(0.0)
	mut den := f64(0.0)
	for i in 0 .. a.len {
		va := f64(w217a_f16_to_f32(a[i]))
		vb := f64(w217a_f16_to_f32(b[i]))
		d := va - vb
		num += d * d
		den += vb * vb
	}
	if den < 1e-12 {
		return math.sqrt(num)
	}
	return math.sqrt(num / den)
}

fn test_wave217a_moe_c1_wnt4_wk4_and_gu_l2_128b() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	defer {
		stream_destroy(stream)
	}

	num_exp := 16
	hidden_dim := 2560
	inter_dim := 640
	top_k := 10
	max_rows := 4
	canary_n := 64
	canary_h := u16(0xCAFE)
	nan_h := u16(0x7E00)

	assert moe_prealloc_workspace(max_rows, hidden_dim, top_k, stream) == 0
	assert stream_synchronize(stream) == 0

	mut h_x := []u16{len: max_rows * hidden_dim}
	for r in 0 .. max_rows {
		for d in 0 .. hidden_dim {
			v := f32(math.sin(f64(d) * 0.019 + f64(r) * 0.29 + 0.07) * 0.03)
			h_x[r * hidden_dim + d] = w217a_f32_to_f16(v)
		}
	}
	mut h_ids := []i32{len: max_rows * top_k}
	mut h_wts := []f32{len: max_rows * top_k}
	for r in 0 .. max_rows {
		for k in 0 .. top_k {
			h_ids[r * top_k + k] = i32((r * 5 + k * 3) % num_exp)
			h_wts[r * top_k + k] = f32(0.08 + f64(k) * 0.012)
		}
	}
	mut h_suh_h := []u16{len: hidden_dim}
	mut h_suh_i := []u16{len: inter_dim}
	mut h_svh_i := []u16{len: inter_dim}
	mut h_svh_h := []u16{len: hidden_dim}
	for i in 0 .. hidden_dim {
		h_suh_h[i] = w217a_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		h_svh_h[i] = w217a_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. inter_dim {
		h_suh_i[i] = w217a_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
		h_svh_i[i] = w217a_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	max_bpw := 4
	max_gu_u32 := (hidden_dim / 16) * (inter_dim / 16) * (8 * max_bpw)
	max_dn_u32 := (inter_dim / 16) * (hidden_dim / 16) * (8 * max_bpw)
	mut h_gu := []u32{len: num_exp * max_gu_u32}
	mut h_dn := []u32{len: num_exp * max_dn_u32}
	mut seed := u32(0x217A0001)
	for i in 0 .. h_gu.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_gu[i] = seed
	}
	for i in 0 .. h_dn.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_dn[i] = seed
	}

	d_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
	d_ids := malloc_device(u64(h_ids.len) * 4) or { panic(err) }
	d_wts := malloc_device(u64(h_wts.len) * 4) or { panic(err) }
	d_suh_h := malloc_device(u64(hidden_dim) * 2) or { panic(err) }
	d_suh_i := malloc_device(u64(inter_dim) * 2) or { panic(err) }
	d_svh_i := malloc_device(u64(inter_dim) * 2) or { panic(err) }
	d_svh_h := malloc_device(u64(hidden_dim) * 2) or { panic(err) }
	d_gu_all := malloc_device(u64(h_gu.len) * 4) or { panic(err) }
	d_dn_all := malloc_device(u64(h_dn.len) * 4) or { panic(err) }
	d_scratch := malloc_device(u64(max_rows * top_k * inter_dim) * 4) or { panic(err) }
	d_out := malloc_device(u64(max_rows * hidden_dim + canary_n) * 2) or { panic(err) }
	d_ptrs_gu := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_dn := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_suh_h := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_suh_i := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_svh_i := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_svh_h := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	defer {
		free_device(d_x)
		free_device(d_ids)
		free_device(d_wts)
		free_device(d_suh_h)
		free_device(d_suh_i)
		free_device(d_svh_i)
		free_device(d_svh_h)
		free_device(d_gu_all)
		free_device(d_dn_all)
		free_device(d_scratch)
		free_device(d_out)
		free_device(d_ptrs_gu)
		free_device(d_ptrs_dn)
		free_device(d_ptrs_suh_h)
		free_device(d_ptrs_suh_i)
		free_device(d_ptrs_svh_i)
		free_device(d_ptrs_svh_h)
	}

	assert memcpy_sync(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ids, h_ids.data, u64(h_ids.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_wts, h_wts.data, u64(h_wts.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh_h, h_suh_h.data, u64(hidden_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh_i, h_suh_i.data, u64(inter_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_i, h_svh_i.data, u64(inter_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_h, h_svh_h.data, u64(hidden_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_gu_all, h_gu.data, u64(h_gu.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_dn_all, h_dn.data, u64(h_dn.len) * 4, cuda_memcpy_host_to_device) == 0

	mut h_ptrs_gu := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_dn := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_suh_h := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_suh_i := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_svh_i := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_svh_h := []voidptr{len: num_exp, init: unsafe { nil }}
	for e in 0 .. num_exp {
		h_ptrs_gu[e] = unsafe { voidptr(&u8(d_gu_all) + u64(e) * u64(max_gu_u32) * 4) }
		h_ptrs_dn[e] = unsafe { voidptr(&u8(d_dn_all) + u64(e) * u64(max_dn_u32) * 4) }
		h_ptrs_suh_h[e] = d_suh_h
		h_ptrs_suh_i[e] = d_suh_i
		h_ptrs_svh_i[e] = d_svh_i
		h_ptrs_svh_h[e] = d_svh_h
	}
	assert memcpy_sync(d_ptrs_gu, h_ptrs_gu.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_dn, h_ptrs_dn.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_suh_h, h_ptrs_suh_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_suh_i, h_ptrs_suh_i.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_svh_i, h_ptrs_svh_i.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_svh_h, h_ptrs_svh_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0

	bpw_ptr := unsafe { &u8(nil) }
	null_ptr := unsafe { &voidptr(nil) }

	for bpw in [3, 4] {
		for cb in [0, 1, 2] {
			for with_dn_suh in [false, true] {
				dn_suh_arg := if with_dn_suh { unsafe { &voidptr(d_ptrs_suh_i) } } else { null_ptr }

				// Reference run: rows=4 grouped path
				ref_elems := max_rows * hidden_dim
				mut h_ref_poison := []u16{len: ref_elems + canary_n, init: nan_h}
				for c in 0 .. canary_n {
					h_ref_poison[ref_elems + c] = canary_h
				}
				assert memcpy_sync(d_out, h_ref_poison.data, u64(h_ref_poison.len) * 2, cuda_memcpy_host_to_device) == 0
				rc_ref := unsafe {
					moe_experts_exl3_mixed(
						d_x, &i32(d_ids), &f32(d_wts),
						&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
						&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
						&voidptr(d_ptrs_dn), dn_suh_arg, &voidptr(d_ptrs_svh_h),
						d_scratch, d_out, max_rows, hidden_dim, inter_dim, top_k,
						bpw, bpw, bpw_ptr, bpw_ptr, bpw_ptr, cb, stream)
				}
				assert rc_ref == 0, 'wave217a ref failed bpw=${bpw} cb=${cb} suh=${with_dn_suh}: rc=${rc_ref}'
				assert stream_synchronize(stream) == 0
				mut ref_out := []u16{len: ref_elems + canary_n}
				assert memcpy_sync(ref_out.data, d_out, u64(ref_out.len) * 2, cuda_memcpy_device_to_host) == 0
				for c in 0 .. canary_n {
					assert ref_out[ref_elems + c] == canary_h, 'wave217a ref canary corrupted bpw=${bpw} cb=${cb} c=${c}'
				}

				// Target run: c=1 decode (SPLIT_K=1, WNT=4, WK=4 Down + B==3 L2::128B GU) + Law 33 NaN poisoning
				n_elems := hidden_dim
				mut h_poison := []u16{len: n_elems + canary_n, init: nan_h}
				for c in 0 .. canary_n {
					h_poison[n_elems + c] = canary_h
				}
				assert memcpy_sync(d_out, h_poison.data, u64(h_poison.len) * 2, cuda_memcpy_host_to_device) == 0
				rc := unsafe {
					moe_experts_exl3_mixed(
						d_x, &i32(d_ids), &f32(d_wts),
						&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
						&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
						&voidptr(d_ptrs_dn), dn_suh_arg, &voidptr(d_ptrs_svh_h),
						d_scratch, d_out, 1, hidden_dim, inter_dim, top_k,
						bpw, bpw, bpw_ptr, bpw_ptr, bpw_ptr, cb, stream)
				}
				assert rc == 0, 'wave217a c=1 eager failed bpw=${bpw} cb=${cb} suh=${with_dn_suh}: rc=${rc}'
				assert stream_synchronize(stream) == 0

				mut eager_out := []u16{len: n_elems + canary_n}
				assert memcpy_sync(eager_out.data, d_out, u64(eager_out.len) * 2, cuda_memcpy_device_to_host) == 0
				for c in 0 .. canary_n {
					assert eager_out[n_elems + c] == canary_h, 'wave217a eager canary corrupted bpw=${bpw} cb=${cb} c=${c}'
				}
				mut nonzero := 0
				for i in 0 .. n_elems {
					v := f64(w217a_f16_to_f32(eager_out[i]))
					assert !math.is_nan(v) && !math.is_inf(v, 0), 'wave217a non-finite bpw=${bpw} cb=${cb} suh=${with_dn_suh} i=${i}'
					if math.abs(v) > 1e-6 {
						nonzero++
					}
				}
				assert nonzero > n_elems / 2, 'wave217a output mostly zero bpw=${bpw} cb=${cb}: nonzero=${nonzero}'

				rel := w217a_rel_l2(eager_out[..n_elems], ref_out[..n_elems])
				assert rel < 1e-3, 'wave217a parity failed bpw=${bpw} cb=${cb} suh=${with_dn_suh}: rel_l2=${rel}'

				// 3 consecutive CUDA-graph replays asserting bit-exactness with eager output
				assert stream_begin_capture(stream) == 0
				rc_cap := unsafe {
					moe_experts_exl3_mixed(
						d_x, &i32(d_ids), &f32(d_wts),
						&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
						&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
						&voidptr(d_ptrs_dn), dn_suh_arg, &voidptr(d_ptrs_svh_h),
						d_scratch, d_out, 1, hidden_dim, inter_dim, top_k,
						bpw, bpw, bpw_ptr, bpw_ptr, bpw_ptr, cb, stream)
				}
				assert rc_cap == 0, 'wave217a graph capture failed bpw=${bpw} cb=${cb} suh=${with_dn_suh}: rc=${rc_cap}'
				mut gr := Graph(unsafe { nil })
				mut ex := GraphExec(unsafe { nil })
				assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
				for rep in 0 .. 3 {
					assert memcpy_sync(d_out, h_poison.data, u64(h_poison.len) * 2, cuda_memcpy_host_to_device) == 0
					assert graph_launch(ex, stream) == 0
					assert stream_synchronize(stream) == 0
					mut g_out := []u16{len: n_elems + canary_n}
					assert memcpy_sync(g_out.data, d_out, u64(g_out.len) * 2, cuda_memcpy_device_to_host) == 0
					for c in 0 .. canary_n {
						assert g_out[n_elems + c] == canary_h, 'wave217a graph canary corrupted bpw=${bpw} cb=${cb} rep=${rep} c=${c}'
					}
					for i in 0 .. n_elems {
						assert g_out[i] == eager_out[i], 'wave217a graph mismatch bpw=${bpw} cb=${cb} suh=${with_dn_suh} rep=${rep} i=${i}'
					}
				}
				graph_destroy_pair(gr, ex)
			}
		}
	}
}

// =============================================================================
// Source section: ffi_wave217b_gpu_test.v
// =============================================================================

fn w217b_f32_to_f16(v f32) u16 {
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

fn w217b_f16_to_f32(h u16) f32 {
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

fn w217b_fwht128_inplace(mut v []f32) {
	inv_sqrt128 := f32(1.0 / math.sqrt(128.0))
	for base := 0; base < v.len; base += 128 {
		mut len := 1
		for len < 128 {
			for i := 0; i < 128; i += len * 2 {
				for j in 0 .. len {
					a := v[base + i + j]
					b := v[base + i + j + len]
					v[base + i + j] = a + b
					v[base + i + j + len] = a - b
				}
			}
			len <<= 1
		}
		for i in 0 .. 128 {
			v[base + i] *= inv_sqrt128
		}
	}
}

fn w217b_rel_l2_f32(got_f16 []u16, ref_f32 []f32) f64 {
	mut num := f64(0.0)
	mut den := f64(0.0)
	for i in 0 .. ref_f32.len {
		va := f64(w217b_f16_to_f32(got_f16[i]))
		vb := f64(ref_f32[i])
		d := va - vb
		num += d * d
		den += vb * vb
	}
	if den < 1e-12 {
		return math.sqrt(num)
	}
	return math.sqrt(num / den)
}

fn test_wave217b_moe_grouped_b3_c4_c8_cpu_ref() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	defer {
		stream_destroy(stream)
	}

	num_exp := 8
	hidden_dim := 512
	inter_dim := 256
	top_k := 4
	max_rows := 8
	bpw := 3
	canary_n := 64
	canary_h := u16(0xCAFE)
	nan_h := u16(0x7E00)

	assert moe_prealloc_workspace(max_rows, hidden_dim, top_k, stream) == 0
	assert stream_synchronize(stream) == 0

	mut h_x := []u16{len: max_rows * hidden_dim}
	for r in 0 .. max_rows {
		for d in 0 .. hidden_dim {
			v := f32(math.sin(f64(d) * 0.023 + f64(r) * 0.41 + 0.07) * 0.05)
			h_x[r * hidden_dim + d] = w217b_f32_to_f16(v)
		}
	}
	mut h_ids := []i32{len: max_rows * top_k}
	mut h_wts := []f32{len: max_rows * top_k}
	for r in 0 .. max_rows {
		for k in 0 .. top_k {
			h_ids[r * top_k + k] = i32((r * 3 + k * 2) % num_exp)
			h_wts[r * top_k + k] = f32(0.15 + f64(k) * 0.05)
		}
	}
	mut h_suh_h := []u16{len: hidden_dim}
	mut h_svh_i := []u16{len: inter_dim}
	mut h_svh_h := []u16{len: hidden_dim}
	for i in 0 .. hidden_dim {
		h_suh_h[i] = w217b_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		h_svh_h[i] = w217b_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. inter_dim {
		h_svh_i[i] = w217b_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	gu_u32 := (hidden_dim / 16) * (inter_dim / 16) * (8 * bpw)
	dn_u32 := (inter_dim / 16) * (hidden_dim / 16) * (8 * bpw)
	mut h_gate := []u32{len: num_exp * gu_u32}
	mut h_up := []u32{len: num_exp * gu_u32}
	mut h_dn := []u32{len: num_exp * dn_u32}
	mut seed := u32(0x217B0001)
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
	d_svh_h := malloc_device(u64(hidden_dim) * 2) or { panic(err) }
	d_gate_all := malloc_device(u64(h_gate.len) * 4) or { panic(err) }
	d_up_all := malloc_device(u64(h_up.len) * 4) or { panic(err) }
	d_dn_all := malloc_device(u64(h_dn.len) * 4) or { panic(err) }
	d_scratch := malloc_device(u64(max_rows * top_k * inter_dim) * 4) or { panic(err) }
	d_out := malloc_device(u64(max_rows * hidden_dim + canary_n) * 2) or { panic(err) }
	d_w_f32 := malloc_device(u64(hidden_dim * inter_dim) * 4) or { panic(err) }
	d_ptrs_gate := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_up := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_dn := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_suh_h := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_svh_i := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_svh_h := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	defer {
		free_device(d_x)
		free_device(d_ids)
		free_device(d_wts)
		free_device(d_suh_h)
		free_device(d_svh_i)
		free_device(d_svh_h)
		free_device(d_gate_all)
		free_device(d_up_all)
		free_device(d_dn_all)
		free_device(d_scratch)
		free_device(d_out)
		free_device(d_w_f32)
		free_device(d_ptrs_gate)
		free_device(d_ptrs_up)
		free_device(d_ptrs_dn)
		free_device(d_ptrs_suh_h)
		free_device(d_ptrs_svh_i)
		free_device(d_ptrs_svh_h)
	}

	assert memcpy_sync(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ids, h_ids.data, u64(h_ids.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_wts, h_wts.data, u64(h_wts.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh_h, h_suh_h.data, u64(hidden_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_i, h_svh_i.data, u64(inter_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_h, h_svh_h.data, u64(hidden_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_gate_all, h_gate.data, u64(h_gate.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_up_all, h_up.data, u64(h_up.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_dn_all, h_dn.data, u64(h_dn.len) * 4, cuda_memcpy_host_to_device) == 0

	mut h_ptrs_gate := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_up := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_dn := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_suh_h := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_svh_i := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_svh_h := []voidptr{len: num_exp, init: unsafe { nil }}
	for e in 0 .. num_exp {
		h_ptrs_gate[e] = unsafe { voidptr(&u8(d_gate_all) + u64(e) * u64(gu_u32) * 4) }
		h_ptrs_up[e] = unsafe { voidptr(&u8(d_up_all) + u64(e) * u64(gu_u32) * 4) }
		h_ptrs_dn[e] = unsafe { voidptr(&u8(d_dn_all) + u64(e) * u64(dn_u32) * 4) }
		h_ptrs_suh_h[e] = d_suh_h
		h_ptrs_svh_i[e] = d_svh_i
		h_ptrs_svh_h[e] = d_svh_h
	}
	assert memcpy_sync(d_ptrs_gate, h_ptrs_gate.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_up, h_ptrs_up.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_dn, h_ptrs_dn.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_suh_h, h_ptrs_suh_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_svh_i, h_ptrs_svh_i.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_svh_h, h_ptrs_svh_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0

	bpw_ptr := unsafe { &u8(nil) }
	null_suh := unsafe { &voidptr(nil) }
	null_ptr := unsafe { nil }

	for cb in [0, 1, 2] {
		// Dequantize all expert weights to FP32 on host for exact CPU FP32 reference.
		mut w_gate_cpu := [][]f32{len: num_exp}
		mut w_up_cpu := [][]f32{len: num_exp}
		mut w_dn_cpu := [][]f32{len: num_exp}
		for e in 0 .. num_exp {
			w_gate_cpu[e] = []f32{len: hidden_dim * inter_dim}
			w_up_cpu[e] = []f32{len: hidden_dim * inter_dim}
			w_dn_cpu[e] = []f32{len: inter_dim * hidden_dim}

			assert eg2_dequant_exl3_had_f32(h_ptrs_gate[e], d_suh_h, d_svh_i, d_w_f32, hidden_dim, inter_dim, bpw, cb, stream) == 0
			assert stream_synchronize(stream) == 0
			assert memcpy_sync(w_gate_cpu[e].data, d_w_f32, u64(hidden_dim * inter_dim) * 4, cuda_memcpy_device_to_host) == 0

			assert eg2_dequant_exl3_had_f32(h_ptrs_up[e], d_suh_h, d_svh_i, d_w_f32, hidden_dim, inter_dim, bpw, cb, stream) == 0
			assert stream_synchronize(stream) == 0
			assert memcpy_sync(w_up_cpu[e].data, d_w_f32, u64(hidden_dim * inter_dim) * 4, cuda_memcpy_device_to_host) == 0

			assert eg2_dequant_exl3_had_f32(h_ptrs_dn[e], null_ptr, d_svh_h, d_w_f32, inter_dim, hidden_dim, bpw, cb, stream) == 0
			assert stream_synchronize(stream) == 0
			assert memcpy_sync(w_dn_cpu[e].data, d_w_f32, u64(inter_dim * hidden_dim) * 4, cuda_memcpy_device_to_host) == 0
		}

		// Compute CPU FP32 reference for all max_rows.
		mut cpu_ref := []f32{len: max_rows * hidden_dim, init: f32(0.0)}
		for r in 0 .. max_rows {
			mut x_f32 := []f32{len: hidden_dim}
			for d in 0 .. hidden_dim {
				x_f32[d] = w217b_f16_to_f32(h_x[r * hidden_dim + d])
			}
			for k_idx in 0 .. top_k {
				eid := int(h_ids[r * top_k + k_idx])
				rw := h_wts[r * top_k + k_idx]
				mut act := []f32{len: inter_dim}
				for j in 0 .. inter_dim {
					mut g_sum := f32(0.0)
					mut u_sum := f32(0.0)
					row_off := j * hidden_dim
					for d in 0 .. hidden_dim {
						xv := x_f32[d]
						g_sum += xv * w_gate_cpu[eid][row_off + d]
						u_sum += xv * w_up_cpu[eid][row_off + d]
					}
					silu_g := f32(f64(g_sum) / (1.0 + math.exp(-f64(g_sum))))
					act[j] = silu_g * u_sum
				}
				// eg2_dequant_exl3_had_f32 applies H_K even when suh==nil, while
				// moe_dn_ksplit_w4 (d_down_suh==nil) skips H_K. Since H_K * H_K = I,
				// (act * H_K) * (H_K * W_trellis * H_N * svh) = act * (W_trellis * H_N * svh).
				w217b_fwht128_inplace(mut act)
				for h in 0 .. hidden_dim {
					mut d_sum := f32(0.0)
					row_off := h * inter_dim
					for j in 0 .. inter_dim {
						d_sum += act[j] * w_dn_cpu[eid][row_off + j]
					}
					cpu_ref[r * hidden_dim + h] += rw * d_sum
				}
			}
		}

		for rows in [4, 8] {
			n_elems := rows * hidden_dim
			mut h_poison := []u16{len: n_elems + canary_n, init: nan_h}
			for c in 0 .. canary_n {
				h_poison[n_elems + c] = canary_h
			}
			assert memcpy_sync(d_out, h_poison.data, u64(h_poison.len) * 2, cuda_memcpy_host_to_device) == 0

			rc := unsafe {
				moe_experts_exl3_mixed(
					d_x, &i32(d_ids), &f32(d_wts),
					&voidptr(d_ptrs_gate), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
					&voidptr(d_ptrs_up), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
					&voidptr(d_ptrs_dn), null_suh, &voidptr(d_ptrs_svh_h),
					d_scratch, d_out, rows, hidden_dim, inter_dim, top_k,
					bpw, bpw, bpw_ptr, bpw_ptr, bpw_ptr, cb, stream)
			}
			assert rc == 0, 'wave217b grouped failed rows=${rows} cb=${cb}: rc=${rc}'
			assert stream_synchronize(stream) == 0

			mut got_out := []u16{len: n_elems + canary_n}
			assert memcpy_sync(got_out.data, d_out, u64(got_out.len) * 2, cuda_memcpy_device_to_host) == 0
			for c in 0 .. canary_n {
				assert got_out[n_elems + c] == canary_h, 'wave217b canary corrupted rows=${rows} cb=${cb} c=${c}'
			}
			mut nonzero := 0
			for i in 0 .. n_elems {
				v := f64(w217b_f16_to_f32(got_out[i]))
				assert !math.is_nan(v) && !math.is_inf(v, 0), 'wave217b non-finite rows=${rows} cb=${cb} i=${i}'
				if math.abs(v) > 1e-6 {
					nonzero++
				}
			}
			assert nonzero > n_elems / 2, 'wave217b output unexpectedly sparse rows=${rows} cb=${cb}: nonzero=${nonzero}'

			rel := w217b_rel_l2_f32(got_out[..n_elems], cpu_ref[..n_elems])
			assert rel < 1.5e-2, 'wave217b CPU FP32 ref mismatch rows=${rows} cb=${cb}: rel_l2=${rel}'
		}
	}
}
