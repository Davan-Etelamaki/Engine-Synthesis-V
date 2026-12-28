// Qwen4 MoE fused rotation/group ballot reduction, ksplit w4 b3 ldg128,
// and rows1 down splitk1 parity GPU verification.
module cuda

import math

// --- Shared helpers (ffi_waves40_94_parity_gpu_test.v) ---

fn q4moe_w95_f32_to_f16(v f32) u16 {
	bits := math.f32_bits(v)
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xff) - 127 + 15
	frac := bits & 0x7fffff
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | u16(0x7c00)
	}
	return sign | u16(exp << 10) | u16(frac >> 13)
}

fn q4moe_w95_f16_to_f32(h u16) f32 {
	sign := u32(h & 0x8000) << 16
	exp := int((h >> 10) & 0x1f)
	frac := u32(h & 0x03ff)
	if exp == 0 {
		if frac == 0 {
			return math.f32_from_bits(sign)
		}
		mut f := f32(frac) / f32(1024.0)
		f *= f32(math.pow(2.0, -14.0))
		return if sign != 0 { -f } else { f }
	}
	if exp == 31 {
		return math.f32_from_bits(sign | u32(0x7f800000) | (frac << 13))
	}
	e := u32(exp - 15 + 127) << 23
	return math.f32_from_bits(sign | e | (frac << 13))
}

// Waves 186/187/190/191 proof: LJF tile order + fused rot_x/group_1cta +
// bits==-1 mixed-bpw {2,3,4} STACK:0 + __ballot_sync moe_det_reduce with
// invalid eid=-1 and zero-weight w=0.0 slots across cb={0, 1, 2}, rows={1, 4, 8},
// NaN-poisoned scratch & output before every launch, and CUDA-graph capture+replay.

fn test_gpu_wave187_191_moe_fused_rot_group_and_ballot_det_reduce_proof() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }, 'stream_create_non_blocking returned nil'
	defer {
		stream_destroy(stream)
	}
	max_rows := 8
	hidden_dim := 2560
	inter_dim := 512
	top_k := 11
	num_experts := 16
	canary_n := 64
	canary_h := u16(0x5A3C)
	nan_h := u16(0x7E00)

	gu_tiles := (hidden_dim / 16) * (inter_dim / 16)
	dn_tiles := (inter_dim / 16) * (hidden_dim / 16)
	mut d_gu_b := []voidptr{len: 3, init: unsafe { nil }}
	mut d_dn_b := []voidptr{len: 3, init: unsafe { nil }}
	for bi, b in [2, 3, 4] {
		mut h_gu := []u32{len: gu_tiles * 8 * b}
		mut h_dn := []u32{len: dn_tiles * 8 * b}
		for i in 0 .. h_gu.len {
			h_gu[i] = u32((i * 2654435761) ^ (b * 0x5A5A5A5A))
		}
		for i in 0 .. h_dn.len {
			h_dn[i] = u32((i * 2246822519) ^ (b * 0xA5A5A5A5))
		}
		d_gu_b[bi] = unsafe { malloc(u64(h_gu.len) * 4) }
		d_dn_b[bi] = unsafe { malloc(u64(h_dn.len) * 4) }
		assert memcpy_sync(d_gu_b[bi], h_gu.data, u64(h_gu.len) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_dn_b[bi], h_dn.data, u64(h_dn.len) * 4, cuda_memcpy_host_to_device) == 0
	}
	defer {
		for bi in 0 .. 3 {
			unsafe { free(d_gu_b[bi]) }
			unsafe { free(d_dn_b[bi]) }
		}
	}

	mut h_suh_h := []u16{len: hidden_dim, init: q4moe_w95_f32_to_f16(0.05)}
	mut h_svh_i := []u16{len: inter_dim, init: q4moe_w95_f32_to_f16(0.05)}
	d_suh_h := unsafe { malloc(u64(hidden_dim) * 2) }
	defer { unsafe { free(d_suh_h) } }
	d_svh_i := unsafe { malloc(u64(inter_dim) * 2) }
	defer { unsafe { free(d_svh_i) } }
	assert memcpy_sync(d_suh_h, h_suh_h.data, u64(hidden_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_i, h_svh_i.data, u64(inter_dim) * 2, cuda_memcpy_host_to_device) == 0

	mut ptrs_gu := []voidptr{len: num_experts, init: unsafe { nil }}
	mut ptrs_dn := []voidptr{len: num_experts, init: unsafe { nil }}
	mut ptrs_suh_h := []voidptr{len: num_experts, init: d_suh_h}
	mut ptrs_svh_i := []voidptr{len: num_experts, init: d_svh_i}
	mut h_bpw := []u8{len: num_experts}
	for e in 0 .. num_experts {
		bi := e % 3
		ptrs_gu[e] = d_gu_b[bi]
		ptrs_dn[e] = d_dn_b[bi]
		h_bpw[e] = u8(2 + bi)
	}
	d_ptrs_gu := unsafe { malloc(u64(num_experts) * sizeof(voidptr)) }
	defer { unsafe { free(d_ptrs_gu) } }
	d_ptrs_dn := unsafe { malloc(u64(num_experts) * sizeof(voidptr)) }
	defer { unsafe { free(d_ptrs_dn) } }
	d_ptrs_suh_h := unsafe { malloc(u64(num_experts) * sizeof(voidptr)) }
	defer { unsafe { free(d_ptrs_suh_h) } }
	d_ptrs_svh_i := unsafe { malloc(u64(num_experts) * sizeof(voidptr)) }
	defer { unsafe { free(d_ptrs_svh_i) } }
	d_bpw := unsafe { malloc(u64(num_experts)) }
	defer { unsafe { free(d_bpw) } }
	assert memcpy_sync(d_ptrs_gu, ptrs_gu.data, u64(num_experts) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_dn, ptrs_dn.data, u64(num_experts) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_suh_h, ptrs_suh_h.data, u64(num_experts) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_svh_i, ptrs_svh_i.data, u64(num_experts) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_bpw, h_bpw.data, u64(num_experts), cuda_memcpy_host_to_device) == 0

	mut h_x := []u16{len: max_rows * hidden_dim}
	for i in 0 .. h_x.len {
		h_x[i] = q4moe_w95_f32_to_f16(f32(((i * 19 + 5) % 37) - 18) * 0.03)
	}
	mut h_ids := []i32{len: max_rows * top_k}
	mut h_wts := []f32{len: max_rows * top_k}
	for r in 0 .. max_rows {
		for k in 0 .. top_k {
			if k == 2 {
				h_ids[r * top_k + k] = i32(-1)
				h_wts[r * top_k + k] = f32(0.15)
			} else if k == 5 {
				h_ids[r * top_k + k] = i32((r + 3) % (num_experts - 1))
				h_wts[r * top_k + k] = f32(0.0)
			} else if k == top_k - 1 {
				h_ids[r * top_k + k] = i32(num_experts - 1)
				h_wts[r * top_k + k] = f32(0.25)
			} else {
				h_ids[r * top_k + k] = i32((r * 3 + k) % (num_experts - 1))
				h_wts[r * top_k + k] = f32(0.05 + f32(k) * 0.01)
			}
		}
	}
	d_x := unsafe { malloc(u64(h_x.len) * 2) }
	defer { unsafe { free(d_x) } }
	d_ids := unsafe { malloc(u64(h_ids.len) * 4) }
	defer { unsafe { free(d_ids) } }
	d_wts := unsafe { malloc(u64(h_wts.len) * 4) }
	defer { unsafe { free(d_wts) } }
	d_scratch := unsafe { malloc(u64(max_rows * top_k * inter_dim) * 2) }
	defer { unsafe { free(d_scratch) } }
	d_out := unsafe { malloc(u64(max_rows * hidden_dim + canary_n) * 2) }
	defer { unsafe { free(d_out) } }
	assert memcpy_sync(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ids, h_ids.data, u64(h_ids.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_wts, h_wts.data, u64(h_wts.len) * 4, cuda_memcpy_host_to_device) == 0

	scratch_bytes := u64(max_rows * top_k * inter_dim) * 2
	for cb_val in [0, 1, 2] {
		cb := i32(cb_val)
		mut ref_r0 := []u16{len: hidden_dim}
		for rows in [1, 4, 8] {
			elems := rows * hidden_dim
			mut h_init := []u16{len: elems + canary_n, init: nan_h}
			for c in 0 .. canary_n {
				h_init[elems + c] = canary_h
			}
			mut first := []u16{}
			for iter in 0 .. 5 {
				assert memset_async(d_scratch, 0xFF, scratch_bytes, stream) == 0
				assert memcpy_sync(d_out, h_init.data, u64(h_init.len) * 2, cuda_memcpy_host_to_device) == 0
				rc := moe_experts_exl3_mixed(d_x, &i32(d_ids), &f32(d_wts),
					&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
					&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
					&voidptr(d_ptrs_dn), &voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_suh_h),
					d_scratch, d_out, i32(rows), i32(hidden_dim), i32(inter_dim), i32(top_k),
					i32(-1), i32(-1), &u8(d_bpw), &u8(d_bpw), &u8(d_bpw), cb, stream)
				assert rc == 0, 'moe mixed-bpw (-1) failed cb=${cb} rows=${rows} iter=${iter}: rc=${rc}'
				assert stream_synchronize(stream) == 0
				mut cur := []u16{len: elems + canary_n}
				assert memcpy_sync(cur.data, d_out, u64(cur.len) * 2, cuda_memcpy_device_to_host) == 0
				for c in 0 .. canary_n {
					assert cur[elems + c] == canary_h, 'moe mixed-bpw canary corrupted cb=${cb} rows=${rows} c=${c}'
				}
				if iter == 0 {
					first = cur[0..elems].clone()
					if rows == 1 {
						ref_r0 = cur[0..hidden_dim].clone()
						for d in 0 .. hidden_dim {
							rv := f64(q4moe_w95_f16_to_f32(ref_r0[d]))
							assert !math.is_nan(rv) && !math.is_inf(rv, 0), 'moe mixed-bpw non-finite cb=${cb} rows=1 d=${d}'
						}
					} else {
						for d in 0 .. hidden_dim {
							gv := f64(q4moe_w95_f16_to_f32(first[d]))
							rv := f64(q4moe_w95_f16_to_f32(ref_r0[d]))
							assert !math.is_nan(gv) && !math.is_inf(gv, 0), 'moe mixed-bpw non-finite cb=${cb} rows=${rows} d=${d}'
							assert math.abs(gv - rv) <= 0.05, 'moe mixed-bpw row0 parity failed cb=${cb} rows=${rows} d=${d}: got=${gv} ref=${rv}'
						}
					}
				} else {
					for i in 0 .. elems {
						assert cur[i] == first[i], 'moe mixed-bpw non-deterministic cb=${cb} rows=${rows} iter=${iter} i=${i}'
					}
				}
			}
			// CUDA-graph capture+replay bit-exactness with NaN-poisoned scratch & output
			mut g := Graph{}
			mut ge := GraphExec{}
			assert stream_begin_capture(stream) == 0
			assert moe_experts_exl3_mixed(d_x, &i32(d_ids), &f32(d_wts),
				&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
				&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
				&voidptr(d_ptrs_dn), &voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_suh_h),
				d_scratch, d_out, i32(rows), i32(hidden_dim), i32(inter_dim), i32(top_k),
				i32(-1), i32(-1), &u8(d_bpw), &u8(d_bpw), &u8(d_bpw), cb, stream) == 0
			assert stream_end_capture_and_instantiate(stream, &g, &ge) == 0
			assert memset_async(d_scratch, 0xFF, scratch_bytes, stream) == 0
			assert memcpy_sync(d_out, h_init.data, u64(h_init.len) * 2, cuda_memcpy_host_to_device) == 0
			assert graph_launch(ge, stream) == 0
			assert stream_synchronize(stream) == 0
			mut graph_out := []u16{len: elems + canary_n}
			assert memcpy_sync(graph_out.data, d_out, u64(graph_out.len) * 2, cuda_memcpy_device_to_host) == 0
			graph_destroy_pair(g, ge)
			for c in 0 .. canary_n {
				assert graph_out[elems + c] == canary_h, 'moe mixed-bpw graph canary corrupted cb=${cb} rows=${rows} c=${c}'
			}
			for i in 0 .. elems {
				assert graph_out[i] == first[i], 'moe mixed-bpw graph replay mismatch cb=${cb} rows=${rows} i=${i}'
			}
		}
	}
}

// =============================================================================
// Source section: ffi_wave192b_gpu_test.v
// =============================================================================

fn w192b_f32_to_f16(v f32) u16 {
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

fn w192b_f16_to_f32(h u16) f32 {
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

fn w192b_run_uniform_case(bpw int, cb int, stream Stream) {
	num_exp := 16
	hidden_dim := 512
	inter_dim := 256
	top_k := 4
	max_rows := 8
	canary_n := 64
	canary_h := u16(0xBEEF)
	nan_h := u16(0x7E00)

	assert moe_prealloc_workspace(max_rows, hidden_dim, top_k, stream) == 0

	gu_u32 := (hidden_dim / 16) * (inter_dim / 16) * (8 * bpw)
	dn_u32 := (inter_dim / 16) * (hidden_dim / 16) * (8 * bpw)

	mut h_x := []u16{len: max_rows * hidden_dim}
	for r in 0 .. max_rows {
		for d in 0 .. hidden_dim {
			v := f32(math.sin(f64(d) * 0.017 + f64(r) * 0.31 + f64(cb) * 0.11) * 0.04)
			h_x[r * hidden_dim + d] = w192b_f32_to_f16(v)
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
		h_suh_h[i] = w192b_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		h_svh_h[i] = w192b_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. inter_dim {
		h_svh_i[i] = w192b_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	mut h_gu := []u32{len: num_exp * gu_u32}
	mut h_dn := []u32{len: num_exp * dn_u32}
	mut seed := u32(0x9E3779B9) ^ u32(bpw * 0x10001 + cb * 0x101)
	for i in 0 .. h_gu.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_gu[i] = seed
	}
	for i in 0 .. h_dn.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_dn[i] = seed
	}

	scratch_elems := max_rows * top_k * inter_dim * 2
	d_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
	d_ids := malloc_device(u64(h_ids.len) * 4) or { panic(err) }
	d_wts := malloc_device(u64(h_wts.len) * 4) or { panic(err) }
	d_suh_h := malloc_device(u64(hidden_dim) * 2) or { panic(err) }
	d_svh_i := malloc_device(u64(inter_dim) * 2) or { panic(err) }
	d_svh_h := malloc_device(u64(hidden_dim) * 2) or { panic(err) }
	d_gu_all := malloc_device(u64(h_gu.len) * 4) or { panic(err) }
	d_dn_all := malloc_device(u64(h_dn.len) * 4) or { panic(err) }
	d_scratch := malloc_device(u64(scratch_elems) * 2) or { panic(err) }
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
		h_ptrs_gu[e] = unsafe { voidptr(&u8(d_gu_all) + u64(e) * u64(gu_u32) * 4) }
		h_ptrs_dn[e] = unsafe { voidptr(&u8(d_dn_all) + u64(e) * u64(dn_u32) * 4) }
		h_ptrs_suh_h[e] = d_suh_h
		h_ptrs_svh_i[e] = d_svh_i
		h_ptrs_svh_h[e] = d_svh_h
	}
	assert memcpy_sync(d_ptrs_gu, h_ptrs_gu.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_dn, h_ptrs_dn.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_suh_h, h_ptrs_suh_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_svh_i, h_ptrs_svh_i.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_svh_h, h_ptrs_svh_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0

	h_nan_scratch := []u16{len: scratch_elems, init: nan_h}
	mut ref_r0 := []u16{}
	for rows in [1, 4, 8] {
		out_elems := rows * hidden_dim
		mut h_init := []u16{len: out_elems + canary_n, init: nan_h}
		for c in 0 .. canary_n {
			h_init[out_elems + c] = canary_h
		}
		assert memcpy_sync(d_scratch, h_nan_scratch.data, u64(h_nan_scratch.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_out, h_init.data, u64(h_init.len) * 2, cuda_memcpy_host_to_device) == 0

		rc := moe_experts_exl3_mixed(d_x, &i32(d_ids), &f32(d_wts),
			&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
			&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
			&voidptr(d_ptrs_dn), &voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_svh_h),
			d_scratch, d_out, rows, hidden_dim, inter_dim, top_k,
			bpw, bpw, unsafe { nil }, unsafe { nil }, unsafe { nil }, cb, stream)
		assert rc == 0, 'wave192b uniform failed bpw=${bpw} cb=${cb} rows=${rows}: rc=${rc}'
		assert stream_synchronize(stream) == 0

		mut cur := []u16{len: out_elems + canary_n}
		assert memcpy_sync(cur.data, d_out, u64(cur.len) * 2, cuda_memcpy_device_to_host) == 0
		for c in 0 .. canary_n {
			assert cur[out_elems + c] == canary_h, 'wave192b canary corrupted bpw=${bpw} cb=${cb} rows=${rows} c=${c}'
		}
		for i in 0 .. out_elems {
			vf := f64(w192b_f16_to_f32(cur[i]))
			assert !math.is_nan(vf) && !math.is_inf(vf, 0), 'wave192b NaN/Inf bpw=${bpw} cb=${cb} rows=${rows} i=${i}'
		}
		if rows == 1 {
			ref_r0 = cur[0..hidden_dim].clone()
		} else {
			for d in 0 .. hidden_dim {
				v1 := f64(w192b_f16_to_f32(ref_r0[d]))
				vr := f64(w192b_f16_to_f32(cur[d]))
				assert math.abs(vr - v1) <= 0.05 + 0.015 * math.abs(v1), 'wave192b row0 parity failed bpw=${bpw} cb=${cb} rows=${rows} d=${d}: got=${vr} ref=${v1}'
			}
		}

		// CUDA-graph capture + replay bit-exactness on 3-bit LDG.128 path (rows=4, bpw=3).
		if bpw == 3 && rows == 4 {
			assert stream_begin_capture(stream) == 0
			rc_cap := moe_experts_exl3_mixed(d_x, &i32(d_ids), &f32(d_wts),
				&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
				&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
				&voidptr(d_ptrs_dn), &voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_svh_h),
				d_scratch, d_out, rows, hidden_dim, inter_dim, top_k,
				bpw, bpw, unsafe { nil }, unsafe { nil }, unsafe { nil }, cb, stream)
			assert rc_cap == 0, 'wave192b graph capture failed cb=${cb}: rc=${rc_cap}'
			mut gr := Graph(unsafe { nil })
			mut ex := GraphExec(unsafe { nil })
			assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
			defer {
				graph_destroy_pair(gr, ex)
			}

			for rep in 0 .. 2 {
				assert memcpy_sync(d_scratch, h_nan_scratch.data, u64(h_nan_scratch.len) * 2, cuda_memcpy_host_to_device) == 0
				assert memcpy_sync(d_out, h_init.data, u64(h_init.len) * 2, cuda_memcpy_host_to_device) == 0
				assert graph_launch(ex, stream) == 0
				assert stream_synchronize(stream) == 0
				mut g_out := []u16{len: out_elems + canary_n}
				assert memcpy_sync(g_out.data, d_out, u64(g_out.len) * 2, cuda_memcpy_device_to_host) == 0
				for c in 0 .. canary_n {
					assert g_out[out_elems + c] == canary_h, 'wave192b graph canary corrupted cb=${cb} rep=${rep} c=${c}'
				}
				for i in 0 .. out_elems {
					assert g_out[i] == cur[i], 'wave192b graph replay mismatch cb=${cb} rep=${rep} i=${i}'
				}
			}
		}
	}
}

fn test_gpu_wave192b_moe_ksplit_w4_b3_ldg128_and_mixed() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }, 'stream_create_non_blocking returned nil'
	defer {
		stream_destroy(stream)
	}

	// Uniform bpw in {2, 3, 4} across cb in {0, 1, 2} (exercises 3-bit LDG.128 + graph replay).
	for bpw in [2, 3, 4] {
		for cb in [0, 1, 2] {
			w192b_run_uniform_case(bpw, cb, stream)
		}
	}

	// Mixed-bitwidth (bits == -1) with per-expert bpw in {2, 3, 4} across cb in {0, 1, 2}.
	num_exp := 12
	hidden_dim := 512
	inter_dim := 256
	top_k := 4
	max_rows := 8
	canary_n := 64
	canary_h := u16(0xBEEF)
	nan_h := u16(0x7E00)

	assert moe_prealloc_workspace(max_rows, hidden_dim, top_k, stream) == 0

	mut h_bpw := []u8{len: num_exp}
	bpw_cycle := [u8(2), u8(3), u8(4)]
	mut gu_off := []u64{len: num_exp}
	mut dn_off := []u64{len: num_exp}
	mut total_gu_u32 := u64(0)
	mut total_dn_u32 := u64(0)
	for e in 0 .. num_exp {
		b := bpw_cycle[e % 3]
		h_bpw[e] = b
		gu_off[e] = total_gu_u32
		dn_off[e] = total_dn_u32
		total_gu_u32 += u64((hidden_dim / 16) * (inter_dim / 16) * (8 * int(b)))
		total_dn_u32 += u64((inter_dim / 16) * (hidden_dim / 16) * (8 * int(b)))
	}

	mut h_x := []u16{len: max_rows * hidden_dim}
	for r in 0 .. max_rows {
		for d in 0 .. hidden_dim {
			h_x[r * hidden_dim + d] = w192b_f32_to_f16(f32(math.sin(f64(d) * 0.013 + f64(r) * 0.23) * 0.04))
		}
	}
	mut h_ids := []i32{len: max_rows * top_k}
	mut h_wts := []f32{len: max_rows * top_k}
	for r in 0 .. max_rows {
		for k in 0 .. top_k {
			h_ids[r * top_k + k] = i32((r * 3 + k) % num_exp)
			h_wts[r * top_k + k] = f32(0.2 + f64(k) * 0.05)
		}
	}
	mut h_suh_h := []u16{len: hidden_dim}
	mut h_svh_i := []u16{len: inter_dim}
	mut h_svh_h := []u16{len: hidden_dim}
	for i in 0 .. hidden_dim {
		h_suh_h[i] = w192b_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		h_svh_h[i] = w192b_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. inter_dim {
		h_svh_i[i] = w192b_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	mut h_gu := []u32{len: int(total_gu_u32)}
	mut h_dn := []u32{len: int(total_dn_u32)}
	mut seed := u32(0x13579BDF)
	for i in 0 .. h_gu.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_gu[i] = seed
	}
	for i in 0 .. h_dn.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_dn[i] = seed
	}

	scratch_elems := max_rows * top_k * inter_dim * 2
	d_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
	d_ids := malloc_device(u64(h_ids.len) * 4) or { panic(err) }
	d_wts := malloc_device(u64(h_wts.len) * 4) or { panic(err) }
	d_suh_h := malloc_device(u64(hidden_dim) * 2) or { panic(err) }
	d_svh_i := malloc_device(u64(inter_dim) * 2) or { panic(err) }
	d_svh_h := malloc_device(u64(hidden_dim) * 2) or { panic(err) }
	d_gu_all := malloc_device(total_gu_u32 * 4) or { panic(err) }
	d_dn_all := malloc_device(total_dn_u32 * 4) or { panic(err) }
	d_bpw := malloc_device(u64(num_exp)) or { panic(err) }
	d_scratch := malloc_device(u64(scratch_elems) * 2) or { panic(err) }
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
		free_device(d_bpw)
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
	assert memcpy_sync(d_gu_all, h_gu.data, total_gu_u32 * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_dn_all, h_dn.data, total_dn_u32 * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_bpw, h_bpw.data, u64(num_exp), cuda_memcpy_host_to_device) == 0

	mut h_ptrs_gu := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_dn := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_suh_h := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_svh_i := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_svh_h := []voidptr{len: num_exp, init: unsafe { nil }}
	for e in 0 .. num_exp {
		h_ptrs_gu[e] = unsafe { voidptr(&u8(d_gu_all) + gu_off[e] * 4) }
		h_ptrs_dn[e] = unsafe { voidptr(&u8(d_dn_all) + dn_off[e] * 4) }
		h_ptrs_suh_h[e] = d_suh_h
		h_ptrs_svh_i[e] = d_svh_i
		h_ptrs_svh_h[e] = d_svh_h
	}
	assert memcpy_sync(d_ptrs_gu, h_ptrs_gu.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_dn, h_ptrs_dn.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_suh_h, h_ptrs_suh_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_svh_i, h_ptrs_svh_i.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_svh_h, h_ptrs_svh_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0

	h_nan_scratch := []u16{len: scratch_elems, init: nan_h}
	for cb in [0, 1, 2] {
		mut ref_r0 := []u16{}
		for rows in [1, 4, 8] {
			out_elems := rows * hidden_dim
			mut h_init := []u16{len: out_elems + canary_n, init: nan_h}
			for c in 0 .. canary_n {
				h_init[out_elems + c] = canary_h
			}
			assert memcpy_sync(d_scratch, h_nan_scratch.data, u64(h_nan_scratch.len) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_out, h_init.data, u64(h_init.len) * 2, cuda_memcpy_host_to_device) == 0

			rc := moe_experts_exl3_mixed(d_x, &i32(d_ids), &f32(d_wts),
				&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
				&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
				&voidptr(d_ptrs_dn), &voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_svh_h),
				d_scratch, d_out, rows, hidden_dim, inter_dim, top_k,
				-1, -1, &u8(d_bpw), &u8(d_bpw), &u8(d_bpw), cb, stream)
			assert rc == 0, 'wave192b mixed failed cb=${cb} rows=${rows}: rc=${rc}'
			assert stream_synchronize(stream) == 0

			mut cur := []u16{len: out_elems + canary_n}
			assert memcpy_sync(cur.data, d_out, u64(cur.len) * 2, cuda_memcpy_device_to_host) == 0
			for c in 0 .. canary_n {
				assert cur[out_elems + c] == canary_h, 'wave192b mixed canary corrupted cb=${cb} rows=${rows} c=${c}'
			}
			for i in 0 .. out_elems {
				vf := f64(w192b_f16_to_f32(cur[i]))
				assert !math.is_nan(vf) && !math.is_inf(vf, 0), 'wave192b mixed NaN/Inf cb=${cb} rows=${rows} i=${i}'
			}
			if rows == 1 {
				ref_r0 = cur[0..hidden_dim].clone()
			} else {
				for d in 0 .. hidden_dim {
					v1 := f64(w192b_f16_to_f32(ref_r0[d]))
					vr := f64(w192b_f16_to_f32(cur[d]))
					assert math.abs(vr - v1) <= 0.05 + 0.015 * math.abs(v1), 'wave192b mixed row0 parity failed cb=${cb} rows=${rows} d=${d}: got=${vr} ref=${v1}'
				}
			}
		}
	}
}

// =============================================================================
// Source section: ffi_wave195a_gpu_test.v
// =============================================================================

fn w195a_f32_to_f16(v f32) u16 {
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

fn w195a_f16_to_f32(h u16) f32 {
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

fn w195a_run_uniform_case(bpw int, cb int, stream Stream) {
	num_exp := 16
	hidden_dim := 2560
	inter_dim := 512
	top_k := 8
	max_rows := 8
	canary_n := 64
	canary_h := u16(0xBEEF)
	nan_h := u16(0x7E00)

	assert moe_prealloc_workspace(max_rows, hidden_dim, top_k, stream) == 0

	gu_u32 := (hidden_dim / 16) * (inter_dim / 16) * (8 * bpw)
	dn_u32 := (inter_dim / 16) * (hidden_dim / 16) * (8 * bpw)

	mut h_x := []u16{len: max_rows * hidden_dim}
	for r in 0 .. max_rows {
		for d in 0 .. hidden_dim {
			v := f32(math.sin(f64(d) * 0.013 + f64(r) * 0.29 + f64(cb) * 0.17) * 0.035)
			h_x[r * hidden_dim + d] = w195a_f32_to_f16(v)
		}
	}
	mut h_ids := []i32{len: max_rows * top_k}
	mut h_wts := []f32{len: max_rows * top_k}
	for r in 0 .. max_rows {
		for k in 0 .. top_k {
			h_ids[r * top_k + k] = i32((r * 3 + k * 2) % num_exp)
			h_wts[r * top_k + k] = f32(0.08 + f64(k) * 0.015)
		}
	}
	mut h_suh_h := []u16{len: hidden_dim}
	mut h_svh_i := []u16{len: inter_dim}
	mut h_svh_h := []u16{len: hidden_dim}
	for i in 0 .. hidden_dim {
		h_suh_h[i] = w195a_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		h_svh_h[i] = w195a_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. inter_dim {
		h_svh_i[i] = w195a_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	mut h_gu := []u32{len: num_exp * gu_u32}
	mut h_dn := []u32{len: num_exp * dn_u32}
	mut seed := u32(0x9E3779B9) ^ u32(bpw * 0x10001 + cb * 0x101 + 195)
	for i in 0 .. h_gu.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_gu[i] = seed
	}
	for i in 0 .. h_dn.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_dn[i] = seed
	}

	scratch_elems := max_rows * top_k * inter_dim * 2
	d_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
	d_ids := malloc_device(u64(h_ids.len) * 4) or { panic(err) }
	d_wts := malloc_device(u64(h_wts.len) * 4) or { panic(err) }
	d_suh_h := malloc_device(u64(hidden_dim) * 2) or { panic(err) }
	d_svh_i := malloc_device(u64(inter_dim) * 2) or { panic(err) }
	d_svh_h := malloc_device(u64(hidden_dim) * 2) or { panic(err) }
	d_gu_all := malloc_device(u64(h_gu.len) * 4) or { panic(err) }
	d_dn_all := malloc_device(u64(h_dn.len) * 4) or { panic(err) }
	d_scratch := malloc_device(u64(scratch_elems) * 2) or { panic(err) }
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
		h_ptrs_gu[e] = unsafe { voidptr(&u8(d_gu_all) + u64(e) * u64(gu_u32) * 4) }
		h_ptrs_dn[e] = unsafe { voidptr(&u8(d_dn_all) + u64(e) * u64(dn_u32) * 4) }
		h_ptrs_suh_h[e] = d_suh_h
		h_ptrs_svh_i[e] = d_svh_i
		h_ptrs_svh_h[e] = d_svh_h
	}
	assert memcpy_sync(d_ptrs_gu, h_ptrs_gu.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_dn, h_ptrs_dn.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_suh_h, h_ptrs_suh_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_svh_i, h_ptrs_svh_i.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_svh_h, h_ptrs_svh_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0

	h_nan_scratch := []u16{len: scratch_elems, init: nan_h}
	mut ref_r0 := []u16{}
	for rows in [1, 4, 8] {
		out_elems := rows * hidden_dim
		mut h_init := []u16{len: out_elems + canary_n, init: nan_h}
		for c in 0 .. canary_n {
			h_init[out_elems + c] = canary_h
		}
		assert memcpy_sync(d_scratch, h_nan_scratch.data, u64(h_nan_scratch.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_out, h_init.data, u64(h_init.len) * 2, cuda_memcpy_host_to_device) == 0

		rc := moe_experts_exl3_mixed(d_x, &i32(d_ids), &f32(d_wts),
			&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
			&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
			&voidptr(d_ptrs_dn), &voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_svh_h),
			d_scratch, d_out, rows, hidden_dim, inter_dim, top_k,
			bpw, bpw, unsafe { nil }, unsafe { nil }, unsafe { nil }, cb, stream)
		assert rc == 0, 'wave195a uniform failed bpw=${bpw} cb=${cb} rows=${rows}: rc=${rc}'
		assert stream_synchronize(stream) == 0

		mut cur := []u16{len: out_elems + canary_n}
		assert memcpy_sync(cur.data, d_out, u64(cur.len) * 2, cuda_memcpy_device_to_host) == 0
		for c in 0 .. canary_n {
			assert cur[out_elems + c] == canary_h, 'wave195a canary corrupted bpw=${bpw} cb=${cb} rows=${rows} c=${c}'
		}
		for i in 0 .. out_elems {
			vf := f64(w195a_f16_to_f32(cur[i]))
			assert !math.is_nan(vf) && !math.is_inf(vf, 0), 'wave195a NaN/Inf bpw=${bpw} cb=${cb} rows=${rows} i=${i}'
		}
		if rows == 1 {
			ref_r0 = cur[0..hidden_dim].clone()
		} else {
			mut diff_sq := f64(0.0)
			mut ref_sq := f64(0.0)
			for d in 0 .. hidden_dim {
				v1 := f64(w195a_f16_to_f32(ref_r0[d]))
				vr := f64(w195a_f16_to_f32(cur[d]))
				diff := vr - v1
				diff_sq += diff * diff
				ref_sq += v1 * v1
				assert math.abs(diff) <= 0.25 + 0.05 * math.abs(v1), 'wave195a row0 outlier bpw=${bpw} cb=${cb} rows=${rows} d=${d}: got=${vr} ref=${v1}'
			}
			rel_l2 := math.sqrt(diff_sq / math.max(ref_sq, 1e-12))
			assert rel_l2 < 5e-3, 'wave195a row0 rel_l2 failed bpw=${bpw} cb=${cb} rows=${rows}: rel_l2=${rel_l2}'
		}

		// CUDA-graph capture + replay bit-exactness on rows=1 (dn_split_k=1) and rows=4.
		if rows == 1 || rows == 4 {
			assert stream_begin_capture(stream) == 0
			rc_cap := moe_experts_exl3_mixed(d_x, &i32(d_ids), &f32(d_wts),
				&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
				&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
				&voidptr(d_ptrs_dn), &voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_svh_h),
				d_scratch, d_out, rows, hidden_dim, inter_dim, top_k,
				bpw, bpw, unsafe { nil }, unsafe { nil }, unsafe { nil }, cb, stream)
			assert rc_cap == 0, 'wave195a graph capture failed bpw=${bpw} cb=${cb} rows=${rows}: rc=${rc_cap}'
			mut gr := Graph(unsafe { nil })
			mut ex := GraphExec(unsafe { nil })
			assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
			defer {
				graph_destroy_pair(gr, ex)
			}

			for rep in 0 .. 2 {
				assert memcpy_sync(d_scratch, h_nan_scratch.data, u64(h_nan_scratch.len) * 2, cuda_memcpy_host_to_device) == 0
				assert memcpy_sync(d_out, h_init.data, u64(h_init.len) * 2, cuda_memcpy_host_to_device) == 0
				assert graph_launch(ex, stream) == 0
				assert stream_synchronize(stream) == 0
				mut g_out := []u16{len: out_elems + canary_n}
				assert memcpy_sync(g_out.data, d_out, u64(g_out.len) * 2, cuda_memcpy_device_to_host) == 0
				for c in 0 .. canary_n {
					assert g_out[out_elems + c] == canary_h, 'wave195a graph canary corrupted bpw=${bpw} cb=${cb} rows=${rows} rep=${rep} c=${c}'
				}
				for i in 0 .. out_elems {
					assert g_out[i] == cur[i], 'wave195a graph mismatch bpw=${bpw} cb=${cb} rows=${rows} rep=${rep} i=${i}: got=${g_out[i]} eager=${cur[i]}'
				}
			}
		}
	}
}

fn w195a_run_mixed_case(cb int, stream Stream) {
	num_exp := 16
	hidden_dim := 2560
	inter_dim := 512
	top_k := 8
	max_rows := 8
	canary_n := 64
	canary_h := u16(0xBEEF)
	nan_h := u16(0x7E00)

	assert moe_prealloc_workspace(max_rows, hidden_dim, top_k, stream) == 0

	mut h_bpw := []u8{len: num_exp}
	bpw_cycle := [u8(2), u8(3), u8(4), u8(3)]
	for e in 0 .. num_exp {
		h_bpw[e] = bpw_cycle[e % bpw_cycle.len]
	}

	mut gu_offs := []u64{len: num_exp}
	mut dn_offs := []u64{len: num_exp}
	mut total_gu_u32 := u64(0)
	mut total_dn_u32 := u64(0)
	for e in 0 .. num_exp {
		b := u64(h_bpw[e])
		gu_offs[e] = total_gu_u32
		dn_offs[e] = total_dn_u32
		total_gu_u32 += u64((hidden_dim / 16) * (inter_dim / 16)) * (8 * b)
		total_dn_u32 += u64((inter_dim / 16) * (hidden_dim / 16)) * (8 * b)
	}

	mut h_x := []u16{len: max_rows * hidden_dim}
	for r in 0 .. max_rows {
		for d in 0 .. hidden_dim {
			v := f32(math.cos(f64(d) * 0.011 + f64(r) * 0.23 + f64(cb) * 0.19) * 0.035)
			h_x[r * hidden_dim + d] = w195a_f32_to_f16(v)
		}
	}
	mut h_ids := []i32{len: max_rows * top_k}
	mut h_wts := []f32{len: max_rows * top_k}
	for r in 0 .. max_rows {
		for k in 0 .. top_k {
			h_ids[r * top_k + k] = i32((r * 5 + k) % num_exp)
			h_wts[r * top_k + k] = f32(0.08 + f64(k) * 0.015)
		}
	}
	mut h_suh_h := []u16{len: hidden_dim}
	mut h_svh_i := []u16{len: inter_dim}
	mut h_svh_h := []u16{len: hidden_dim}
	for i in 0 .. hidden_dim {
		h_suh_h[i] = w195a_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		h_svh_h[i] = w195a_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. inter_dim {
		h_svh_i[i] = w195a_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	mut h_gu := []u32{len: int(total_gu_u32)}
	mut h_dn := []u32{len: int(total_dn_u32)}
	mut seed := u32(0x243F6A88) ^ u32(cb * 0x101 + 195)
	for i in 0 .. h_gu.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_gu[i] = seed
	}
	for i in 0 .. h_dn.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_dn[i] = seed
	}

	scratch_elems := max_rows * top_k * inter_dim * 2
	d_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
	d_ids := malloc_device(u64(h_ids.len) * 4) or { panic(err) }
	d_wts := malloc_device(u64(h_wts.len) * 4) or { panic(err) }
	d_bpw := malloc_device(u64(num_exp)) or { panic(err) }
	d_suh_h := malloc_device(u64(hidden_dim) * 2) or { panic(err) }
	d_svh_i := malloc_device(u64(inter_dim) * 2) or { panic(err) }
	d_svh_h := malloc_device(u64(hidden_dim) * 2) or { panic(err) }
	d_gu_all := malloc_device(total_gu_u32 * 4) or { panic(err) }
	d_dn_all := malloc_device(total_dn_u32 * 4) or { panic(err) }
	d_scratch := malloc_device(u64(scratch_elems) * 2) or { panic(err) }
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
		free_device(d_bpw)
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
	assert memcpy_sync(d_bpw, h_bpw.data, u64(num_exp), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh_h, h_suh_h.data, u64(hidden_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_i, h_svh_i.data, u64(inter_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_h, h_svh_h.data, u64(hidden_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_gu_all, h_gu.data, total_gu_u32 * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_dn_all, h_dn.data, total_dn_u32 * 4, cuda_memcpy_host_to_device) == 0

	mut h_ptrs_gu := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_dn := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_suh_h := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_svh_i := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_svh_h := []voidptr{len: num_exp, init: unsafe { nil }}
	for e in 0 .. num_exp {
		h_ptrs_gu[e] = unsafe { voidptr(&u8(d_gu_all) + gu_offs[e] * 4) }
		h_ptrs_dn[e] = unsafe { voidptr(&u8(d_dn_all) + dn_offs[e] * 4) }
		h_ptrs_suh_h[e] = d_suh_h
		h_ptrs_svh_i[e] = d_svh_i
		h_ptrs_svh_h[e] = d_svh_h
	}
	assert memcpy_sync(d_ptrs_gu, h_ptrs_gu.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_dn, h_ptrs_dn.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_suh_h, h_ptrs_suh_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_svh_i, h_ptrs_svh_i.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_svh_h, h_ptrs_svh_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0

	h_nan_scratch := []u16{len: scratch_elems, init: nan_h}
	mut ref_r0 := []u16{}
	for rows in [1, 4, 8] {
		out_elems := rows * hidden_dim
		mut h_init := []u16{len: out_elems + canary_n, init: nan_h}
		for c in 0 .. canary_n {
			h_init[out_elems + c] = canary_h
		}
		assert memcpy_sync(d_scratch, h_nan_scratch.data, u64(h_nan_scratch.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_out, h_init.data, u64(h_init.len) * 2, cuda_memcpy_host_to_device) == 0

		rc := moe_experts_exl3_mixed(d_x, &i32(d_ids), &f32(d_wts),
			&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
			&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
			&voidptr(d_ptrs_dn), &voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_svh_h),
			d_scratch, d_out, rows, hidden_dim, inter_dim, top_k,
			-1, -1, &u8(d_bpw), &u8(d_bpw), &u8(d_bpw), cb, stream)
		assert rc == 0, 'wave195a mixed(-1) failed cb=${cb} rows=${rows}: rc=${rc}'
		assert stream_synchronize(stream) == 0

		mut cur := []u16{len: out_elems + canary_n}
		assert memcpy_sync(cur.data, d_out, u64(cur.len) * 2, cuda_memcpy_device_to_host) == 0
		for c in 0 .. canary_n {
			assert cur[out_elems + c] == canary_h, 'wave195a mixed(-1) canary corrupted cb=${cb} rows=${rows} c=${c}'
		}
		for i in 0 .. out_elems {
			vf := f64(w195a_f16_to_f32(cur[i]))
			assert !math.is_nan(vf) && !math.is_inf(vf, 0), 'wave195a mixed(-1) NaN/Inf cb=${cb} rows=${rows} i=${i}'
		}
		if rows == 1 {
			ref_r0 = cur[0..hidden_dim].clone()
		} else {
			mut diff_sq := f64(0.0)
			mut ref_sq := f64(0.0)
			for d in 0 .. hidden_dim {
				v1 := f64(w195a_f16_to_f32(ref_r0[d]))
				vr := f64(w195a_f16_to_f32(cur[d]))
				diff := vr - v1
				diff_sq += diff * diff
				ref_sq += v1 * v1
				assert math.abs(diff) <= 0.25 + 0.05 * math.abs(v1), 'wave195a mixed(-1) row0 outlier cb=${cb} rows=${rows} d=${d}: got=${vr} ref=${v1}'
			}
			rel_l2 := math.sqrt(diff_sq / math.max(ref_sq, 1e-12))
			assert rel_l2 < 5e-3, 'wave195a mixed(-1) row0 rel_l2 failed cb=${cb} rows=${rows}: rel_l2=${rel_l2}'
		}

		if rows == 1 {
			assert stream_begin_capture(stream) == 0
			rc_cap := moe_experts_exl3_mixed(d_x, &i32(d_ids), &f32(d_wts),
				&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
				&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
				&voidptr(d_ptrs_dn), &voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_svh_h),
				d_scratch, d_out, rows, hidden_dim, inter_dim, top_k,
				-1, -1, &u8(d_bpw), &u8(d_bpw), &u8(d_bpw), cb, stream)
			assert rc_cap == 0, 'wave195a mixed(-1) graph capture failed cb=${cb}: rc=${rc_cap}'
			mut gr := Graph(unsafe { nil })
			mut ex := GraphExec(unsafe { nil })
			assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
			defer {
				graph_destroy_pair(gr, ex)
			}

			assert memcpy_sync(d_scratch, h_nan_scratch.data, u64(h_nan_scratch.len) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_out, h_init.data, u64(h_init.len) * 2, cuda_memcpy_host_to_device) == 0
			assert graph_launch(ex, stream) == 0
			assert stream_synchronize(stream) == 0
			mut g_out := []u16{len: out_elems + canary_n}
			assert memcpy_sync(g_out.data, d_out, u64(g_out.len) * 2, cuda_memcpy_device_to_host) == 0
			for c in 0 .. canary_n {
				assert g_out[out_elems + c] == canary_h, 'wave195a mixed(-1) graph canary corrupted cb=${cb} c=${c}'
			}
			for i in 0 .. out_elems {
				assert g_out[i] == cur[i], 'wave195a mixed(-1) graph mismatch cb=${cb} i=${i}: got=${g_out[i]} eager=${cur[i]}'
			}
		}
	}
}

fn test_gpu_wave195a_moe_rows1_dn_splitk1_and_parity() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }, 'stream_create_non_blocking returned nil'
	defer {
		stream_destroy(stream)
	}

	for bpw in [2, 3, 4] {
		for cb in [0, 1, 2] {
			w195a_run_uniform_case(bpw, cb, stream)
		}
	}
	for cb in [0, 1, 2] {
		w195a_run_mixed_case(cb, stream)
	}
}
