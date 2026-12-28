// Qwen4 MoE down splitk2 ticket-fused gate/up, router splitk5 graph replay,
// and down ksplit w4 deterministic ticket-fused GPU verification.
module cuda

import math

// =============================================================================
// Source section: ffi_wave196a_gpu_test.v
// =============================================================================

fn w196a_f32_to_f16(v f32) u16 {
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

fn w196a_f16_to_f32(h u16) f32 {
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

fn w196a_run_uniform_case(bpw int, cb int, stream Stream) {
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
			h_x[r * hidden_dim + d] = w196a_f32_to_f16(v)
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
		h_suh_h[i] = w196a_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		h_svh_h[i] = w196a_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. inter_dim {
		h_svh_i[i] = w196a_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	mut h_gu := []u32{len: num_exp * gu_u32}
	mut h_dn := []u32{len: num_exp * dn_u32}
	mut seed := u32(0x9E3779B9) ^ u32(bpw * 0x10001 + cb * 0x101 + 196)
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
		assert rc == 0, 'wave196a uniform failed bpw=${bpw} cb=${cb} rows=${rows}: rc=${rc}'
		assert stream_synchronize(stream) == 0

		mut cur := []u16{len: out_elems + canary_n}
		assert memcpy_sync(cur.data, d_out, u64(cur.len) * 2, cuda_memcpy_device_to_host) == 0
		for c in 0 .. canary_n {
			assert cur[out_elems + c] == canary_h, 'wave196a canary corrupted bpw=${bpw} cb=${cb} rows=${rows} c=${c}'
		}
		for i in 0 .. out_elems {
			vf := f64(w196a_f16_to_f32(cur[i]))
			assert !math.is_nan(vf) && !math.is_inf(vf, 0), 'wave196a NaN/Inf bpw=${bpw} cb=${cb} rows=${rows} i=${i}'
		}
		if rows == 1 {
			ref_r0 = cur[0..hidden_dim].clone()
		} else {
			mut diff_sq := f64(0.0)
			mut ref_sq := f64(0.0)
			for d in 0 .. hidden_dim {
				v1 := f64(w196a_f16_to_f32(ref_r0[d]))
				vr := f64(w196a_f16_to_f32(cur[d]))
				diff := vr - v1
				diff_sq += diff * diff
				ref_sq += v1 * v1
				assert math.abs(diff) <= 0.25 + 0.05 * math.abs(v1), 'wave196a row0 outlier bpw=${bpw} cb=${cb} rows=${rows} d=${d}: got=${vr} ref=${v1}'
			}
			rel_l2 := math.sqrt(diff_sq / math.max(ref_sq, 1e-12))
			assert rel_l2 < 5e-3, 'wave196a row0 rel_l2 failed bpw=${bpw} cb=${cb} rows=${rows}: rel_l2=${rel_l2}'
		}

		// 3 consecutive CUDA-graph replays asserting bit-exactness (proves atomic ticket counters reset cleanly).
		assert stream_begin_capture(stream) == 0
		rc_cap := moe_experts_exl3_mixed(d_x, &i32(d_ids), &f32(d_wts),
			&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
			&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
			&voidptr(d_ptrs_dn), &voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_svh_h),
			d_scratch, d_out, rows, hidden_dim, inter_dim, top_k,
			bpw, bpw, unsafe { nil }, unsafe { nil }, unsafe { nil }, cb, stream)
		assert rc_cap == 0, 'wave196a graph capture failed bpw=${bpw} cb=${cb} rows=${rows}: rc=${rc_cap}'
		mut gr := Graph(unsafe { nil })
		mut ex := GraphExec(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
		defer {
			graph_destroy_pair(gr, ex)
		}

		for rep in 0 .. 3 {
			assert memcpy_sync(d_scratch, h_nan_scratch.data, u64(h_nan_scratch.len) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_out, h_init.data, u64(h_init.len) * 2, cuda_memcpy_host_to_device) == 0
			assert graph_launch(ex, stream) == 0
			assert stream_synchronize(stream) == 0
			mut g_out := []u16{len: out_elems + canary_n}
			assert memcpy_sync(g_out.data, d_out, u64(g_out.len) * 2, cuda_memcpy_device_to_host) == 0
			for c in 0 .. canary_n {
				assert g_out[out_elems + c] == canary_h, 'wave196a graph canary corrupted bpw=${bpw} cb=${cb} rows=${rows} rep=${rep} c=${c}'
			}
			for i in 0 .. out_elems {
				assert g_out[i] == cur[i], 'wave196a graph mismatch bpw=${bpw} cb=${cb} rows=${rows} rep=${rep} i=${i}: got=${g_out[i]} eager=${cur[i]}'
			}
		}
	}
}

fn w196a_run_mixed_case(cb int, stream Stream) {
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
			h_x[r * hidden_dim + d] = w196a_f32_to_f16(v)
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
		h_suh_h[i] = w196a_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		h_svh_h[i] = w196a_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. inter_dim {
		h_svh_i[i] = w196a_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	mut h_gu := []u32{len: int(total_gu_u32)}
	mut h_dn := []u32{len: int(total_dn_u32)}
	mut seed := u32(0x243F6A88) ^ u32(cb * 0x101 + 196)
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
		assert rc == 0, 'wave196a mixed(-1) failed cb=${cb} rows=${rows}: rc=${rc}'
		assert stream_synchronize(stream) == 0

		mut cur := []u16{len: out_elems + canary_n}
		assert memcpy_sync(cur.data, d_out, u64(cur.len) * 2, cuda_memcpy_device_to_host) == 0
		for c in 0 .. canary_n {
			assert cur[out_elems + c] == canary_h, 'wave196a mixed(-1) canary corrupted cb=${cb} rows=${rows} c=${c}'
		}
		for i in 0 .. out_elems {
			vf := f64(w196a_f16_to_f32(cur[i]))
			assert !math.is_nan(vf) && !math.is_inf(vf, 0), 'wave196a mixed(-1) NaN/Inf cb=${cb} rows=${rows} i=${i}'
		}
		if rows == 1 {
			ref_r0 = cur[0..hidden_dim].clone()
		} else {
			mut diff_sq := f64(0.0)
			mut ref_sq := f64(0.0)
			for d in 0 .. hidden_dim {
				v1 := f64(w196a_f16_to_f32(ref_r0[d]))
				vr := f64(w196a_f16_to_f32(cur[d]))
				diff := vr - v1
				diff_sq += diff * diff
				ref_sq += v1 * v1
				assert math.abs(diff) <= 0.25 + 0.05 * math.abs(v1), 'wave196a mixed(-1) row0 outlier cb=${cb} rows=${rows} d=${d}: got=${vr} ref=${v1}'
			}
			rel_l2 := math.sqrt(diff_sq / math.max(ref_sq, 1e-12))
			assert rel_l2 < 5e-3, 'wave196a mixed(-1) row0 rel_l2 failed cb=${cb} rows=${rows}: rel_l2=${rel_l2}'
		}

		// 3 consecutive CUDA-graph replays asserting bit-exactness (proves atomic ticket counters reset cleanly).
		assert stream_begin_capture(stream) == 0
		rc_cap := moe_experts_exl3_mixed(d_x, &i32(d_ids), &f32(d_wts),
			&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
			&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
			&voidptr(d_ptrs_dn), &voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_svh_h),
			d_scratch, d_out, rows, hidden_dim, inter_dim, top_k,
			-1, -1, &u8(d_bpw), &u8(d_bpw), &u8(d_bpw), cb, stream)
		assert rc_cap == 0, 'wave196a mixed(-1) graph capture failed cb=${cb} rows=${rows}: rc=${rc_cap}'
		mut gr := Graph(unsafe { nil })
		mut ex := GraphExec(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
		defer {
			graph_destroy_pair(gr, ex)
		}

		for rep in 0 .. 3 {
			assert memcpy_sync(d_scratch, h_nan_scratch.data, u64(h_nan_scratch.len) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_out, h_init.data, u64(h_init.len) * 2, cuda_memcpy_host_to_device) == 0
			assert graph_launch(ex, stream) == 0
			assert stream_synchronize(stream) == 0
			mut g_out := []u16{len: out_elems + canary_n}
			assert memcpy_sync(g_out.data, d_out, u64(g_out.len) * 2, cuda_memcpy_device_to_host) == 0
			for c in 0 .. canary_n {
				assert g_out[out_elems + c] == canary_h, 'wave196a mixed(-1) graph canary corrupted cb=${cb} rows=${rows} rep=${rep} c=${c}'
			}
			for i in 0 .. out_elems {
				assert g_out[i] == cur[i], 'wave196a mixed(-1) graph mismatch cb=${cb} rows=${rows} rep=${rep} i=${i}: got=${g_out[i]} eager=${cur[i]}'
			}
		}
	}
}

fn test_gpu_wave196a_moe_dn_splitk2_and_ticket_fused_gu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }, 'stream_create_non_blocking returned nil'
	defer {
		stream_destroy(stream)
	}

	for bpw in [2, 3, 4] {
		for cb in [0, 1, 2] {
			w196a_run_uniform_case(bpw, cb, stream)
		}
	}
	for cb in [0, 1, 2] {
		w196a_run_mixed_case(cb, stream)
	}
}

// =============================================================================
// Source section: ffi_wave200a_gpu_test.v
// =============================================================================

fn wave200a_f32_to_f16(v f32) u16 {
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

fn wave200a_f16_to_f32(h u16) f32 {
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

fn wave200a_poison_outputs(d_ids voidptr, d_wts voidptr, d_sg voidptr, rows int, out_stride int, stream Stream) {
	mut p_ids := []i32{len: rows * out_stride, init: i32(-77777)}
	qnan := math.f32_from_bits(0x7fc00000)
	mut p_wts := []f32{len: rows * out_stride, init: qnan}
	mut p_sg := []f32{len: rows, init: qnan}
	assert memcpy_sync(d_ids, p_ids.data, u64(p_ids.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_wts, p_wts.data, u64(p_wts.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_sg, p_sg.data, u64(p_sg.len) * 4, cuda_memcpy_host_to_device) == 0
	assert stream_synchronize(stream) == 0
}

struct Wave200aRefOut {
	ids []i32
	wts []f32
	sg  []f32
}

// Independent CPU FP32 reference: exact FP16-decoded dot product + softmax + top-K + shared-gate sigmoid.
fn wave200a_cpu_moe_router_ref(
	h_f16 []u16,
	w_f16 []u16,
	sgw_f16 []u16,
	rows int,
	hidden_dim int,
	num_experts int,
	top_k int,
	norm_topk_prob bool
) Wave200aRefOut {
	mut ids := []i32{len: rows * top_k}
	mut wts := []f32{len: rows * top_k}
	mut sg := []f32{len: rows}

	for r in 0 .. rows {
		mut sg_dot := f32(0.0)
		for d in 0 .. hidden_dim {
			hv := wave200a_f16_to_f32(h_f16[r * hidden_dim + d])
			sv := wave200a_f16_to_f32(sgw_f16[d])
			sg_dot += hv * sv
		}
		sg[r] = f32(1.0 / (1.0 + math.exp(f64(-sg_dot))))

		mut logits := []f32{len: num_experts}
		mut max_l := f32(-1e30)
		for e in 0 .. num_experts {
			mut acc := f32(0.0)
			w_off := e * hidden_dim
			h_off := r * hidden_dim
			for d in 0 .. hidden_dim {
				acc += wave200a_f16_to_f32(h_f16[h_off + d]) * wave200a_f16_to_f32(w_f16[w_off + d])
			}
			logits[e] = acc
			if acc > max_l {
				max_l = acc
			}
		}

		mut used := []bool{len: num_experts, init: false}
		mut top_vals := []f32{len: top_k}
		for k in 0 .. top_k {
			mut best_v := f32(-1e30)
			mut best_e := -1
			for e in 0 .. num_experts {
				if used[e] {
					continue
				}
				v := logits[e]
				if best_e < 0 || v > best_v || (v == best_v && e < best_e) {
					best_v = v
					best_e = e
				}
			}
			used[best_e] = true
			ids[r * top_k + k] = i32(best_e)
			top_vals[k] = best_v
		}

		mut denom := f64(0.0)
		if norm_topk_prob {
			for k in 0 .. top_k {
				denom += math.exp(f64(top_vals[k] - max_l))
			}
		} else {
			for e in 0 .. num_experts {
				denom += math.exp(f64(logits[e] - max_l))
			}
		}
		for k in 0 .. top_k {
			wts[r * top_k + k] = f32(math.exp(f64(top_vals[k] - max_l)) / (denom + 1e-20))
		}
	}

	return Wave200aRefOut{
		ids: ids
		wts: wts
		sg:  sg
	}
}

fn test_gpu_wave200a_moe_router_splitk5_ticket_fused_parity_and_graph_replays() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	hidden_dim := 2560
	num_experts := 512
	top_k := 8
	out_stride := top_k + 1 // moe_topk_with_shared_f32 appends shared expert at slot top_k
	max_rows := 8

	// Deterministic well-separated router weights so top-K expert IDs have unambiguous margins.
	mut h_x := []u16{len: max_rows * hidden_dim}
	for r in 0 .. max_rows {
		for d in 0 .. hidden_dim {
			val := f32(math.sin(f64((r + 1) * 17 + d * 13) * 0.011)) * 0.25
			h_x[r * hidden_dim + d] = wave200a_f32_to_f16(val)
		}
	}
	mut h_w := []u16{len: num_experts * hidden_dim}
	for e in 0 .. num_experts {
		// Give each expert a distinct frequency + slight bias so top-K ordering is crisp.
		base := f32(math.cos(f64((e + 1) * 31) * 0.07)) * 0.15
		for d in 0 .. hidden_dim {
			val := base * f32(math.sin(f64((e + 3) * 7 + d * 13) * 0.011)) * 0.12
			h_w[e * hidden_dim + d] = wave200a_f32_to_f16(val)
		}
	}
	mut h_sgw := []u16{len: hidden_dim}
	for d in 0 .. hidden_dim {
		val := f32(math.cos(f64(d * 19 + 5) * 0.013)) * 0.10
		h_sgw[d] = wave200a_f32_to_f16(val)
	}

	d_x := malloc_device(u64(h_x.len) * 2) or { panic('malloc_device d_x failed') }
	d_w := malloc_device(u64(h_w.len) * 2) or { panic('malloc_device d_w failed') }
	d_sgw := malloc_device(u64(h_sgw.len) * 2) or { panic('malloc_device d_sgw failed') }
	d_ids := malloc_device(u64(max_rows * out_stride) * 4) or { panic('malloc_device d_ids failed') }
	d_wts := malloc_device(u64(max_rows * out_stride) * 4) or { panic('malloc_device d_wts failed') }
	d_sg := malloc_device(u64(max_rows) * 4) or { panic('malloc_device d_sg failed') }
	defer {
		free_device(d_x)
		free_device(d_w)
		free_device(d_sgw)
		free_device(d_ids)
		free_device(d_wts)
		free_device(d_sg)
	}

	assert memcpy_sync(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_w, h_w.data, u64(h_w.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_sgw, h_sgw.data, u64(h_sgw.len) * 2, cuda_memcpy_host_to_device) == 0

	for rows in [1, 2, 4, 8] {
		ref := wave200a_cpu_moe_router_ref(h_x, h_w, h_sgw, rows, hidden_dim, num_experts, top_k,
			true)

		// 1. Eager launch with Law 33 NaN/sentinel poisoning.
		wave200a_poison_outputs(d_ids, d_wts, d_sg, rows, out_stride, stream)
		rc := unsafe {
			moe_topk_with_shared_f32(d_x, d_w, d_sgw, &i32(d_ids), &f32(d_wts), &f32(d_sg),
				i32(rows), i32(hidden_dim), i32(num_experts), i32(top_k), 1, stream)
		}
		assert rc == 0, 'wave200a eager moe_topk_with_shared_f32 failed rows=${rows}: rc=${rc}'
		assert stream_synchronize(stream) == 0

		mut eager_ids := []i32{len: rows * out_stride}
		mut eager_wts := []f32{len: rows * out_stride}
		mut eager_sg := []f32{len: rows}
		assert memcpy_sync(eager_ids.data, d_ids, u64(eager_ids.len) * 4, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(eager_wts.data, d_wts, u64(eager_wts.len) * 4, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(eager_sg.data, d_sg, u64(eager_sg.len) * 4, cuda_memcpy_device_to_host) == 0

		for r in 0 .. rows {
			assert !math.is_nan(f64(eager_sg[r])) && !math.is_inf(f64(eager_sg[r]), 0)
			sg_err := math.abs(f64(eager_sg[r]) - f64(ref.sg[r]))
			assert sg_err < 2e-3, 'wave200a shared_gate parity mismatch rows=${rows} r=${r}: gpu=${eager_sg[r]} cpu=${ref.sg[r]} err=${sg_err}'

			mut w_sum := f64(0.0)
			for k in 0 .. top_k {
				gpu_idx := r * out_stride + k
				ref_idx := r * top_k + k
				assert eager_ids[gpu_idx] == ref.ids[ref_idx], 'wave200a topk id mismatch rows=${rows} r=${r} k=${k}: gpu=${eager_ids[gpu_idx]} cpu=${ref.ids[ref_idx]}'
				assert !math.is_nan(f64(eager_wts[gpu_idx])) && !math.is_inf(f64(eager_wts[gpu_idx]), 0)
				w_err := math.abs(f64(eager_wts[gpu_idx]) - f64(ref.wts[ref_idx]))
				assert w_err < 2e-3, 'wave200a topk weight mismatch rows=${rows} r=${r} k=${k}: gpu=${eager_wts[gpu_idx]} cpu=${ref.wts[ref_idx]} err=${w_err}'
				w_sum += f64(eager_wts[gpu_idx])
			}
			assert math.abs(w_sum - 1.0) < 1e-3, 'wave200a weight sum != 1 rows=${rows} r=${r}: sum=${w_sum}'
			// Verify appended shared expert slot at top_k.
			sh_idx := r * out_stride + top_k
			assert eager_ids[sh_idx] == i32(num_experts), 'wave200a appended shared id mismatch rows=${rows} r=${r}: got=${eager_ids[sh_idx]}'
			assert math.f32_bits(eager_wts[sh_idx]) == math.f32_bits(eager_sg[r]), 'wave200a appended shared weight mismatch rows=${rows} r=${r}'
		}

		// 2. Capture CUDA graph and run 3 consecutive replays, re-poisoning outputs before each replay.
		assert stream_begin_capture(stream) == 0
		rc_cap := unsafe {
			moe_topk_with_shared_f32(d_x, d_w, d_sgw, &i32(d_ids), &f32(d_wts), &f32(d_sg),
				i32(rows), i32(hidden_dim), i32(num_experts), i32(top_k), 1, stream)
		}
		assert rc_cap == 0, 'wave200a graph capture failed rows=${rows}: rc=${rc_cap}'
		mut gr := voidptr(unsafe { nil })
		mut ex := voidptr(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0

		mut rep_ids := []i32{len: rows * out_stride}
		mut rep_wts := []f32{len: rows * out_stride}
		mut rep_sg := []f32{len: rows}
		for rep in 0 .. 3 {
			wave200a_poison_outputs(d_ids, d_wts, d_sg, rows, out_stride, stream)
			assert graph_launch(ex, stream) == 0, 'wave200a graph_launch failed rows=${rows} rep=${rep}'
			assert stream_synchronize(stream) == 0, 'wave200a graph sync failed rows=${rows} rep=${rep}'
			assert memcpy_sync(rep_ids.data, d_ids, u64(rep_ids.len) * 4, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(rep_wts.data, d_wts, u64(rep_wts.len) * 4, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(rep_sg.data, d_sg, u64(rep_sg.len) * 4, cuda_memcpy_device_to_host) == 0

			for i in 0 .. rep_ids.len {
				assert rep_ids[i] == eager_ids[i], 'wave200a graph replay id drift rows=${rows} rep=${rep} i=${i}'
				assert math.f32_bits(rep_wts[i]) == math.f32_bits(eager_wts[i]), 'wave200a graph replay weight bit drift rows=${rows} rep=${rep} i=${i}'
			}
			for r in 0 .. rows {
				assert math.f32_bits(rep_sg[r]) == math.f32_bits(eager_sg[r]), 'wave200a graph replay sg bit drift rows=${rows} rep=${rep} r=${r}'
			}
		}
		graph_destroy_pair(gr, ex)
	}
}

// =============================================================================
// Source section: ffi_wave202a_gpu_test.v
// =============================================================================

fn w202a_f32_to_f16(v f32) u16 {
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

fn w202a_f16_to_f32(h u16) f32 {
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

fn w202a_run_uniform_case(bpw int, cb int, with_invalid_slot bool, stream Stream) {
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
			h_x[r * hidden_dim + d] = w202a_f32_to_f16(v)
		}
	}
	mut h_ids := []i32{len: max_rows * top_k}
	mut h_wts := []f32{len: max_rows * top_k}
	for r in 0 .. max_rows {
		for k in 0 .. top_k {
			if with_invalid_slot && k == top_k - 1 {
				h_ids[r * top_k + k] = i32(-1)
				h_wts[r * top_k + k] = f32(0.0)
			} else {
				h_ids[r * top_k + k] = i32((r * 3 + k * 2) % num_exp)
				h_wts[r * top_k + k] = f32(0.08 + f64(k) * 0.015)
			}
		}
	}
	mut h_suh_h := []u16{len: hidden_dim}
	mut h_svh_i := []u16{len: inter_dim}
	mut h_svh_h := []u16{len: hidden_dim}
	for i in 0 .. hidden_dim {
		h_suh_h[i] = w202a_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		h_svh_h[i] = w202a_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. inter_dim {
		h_svh_i[i] = w202a_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	mut h_gu := []u32{len: num_exp * gu_u32}
	mut h_dn := []u32{len: num_exp * dn_u32}
	mut seed := u32(0x9E3779B9) ^ u32(bpw * 0x10001 + cb * 0x101 + 202)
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
		assert rc == 0, 'wave202a uniform failed bpw=${bpw} cb=${cb} rows=${rows}: rc=${rc}'
		assert stream_synchronize(stream) == 0

		mut cur := []u16{len: out_elems + canary_n}
		assert memcpy_sync(cur.data, d_out, u64(cur.len) * 2, cuda_memcpy_device_to_host) == 0
		for c in 0 .. canary_n {
			assert cur[out_elems + c] == canary_h, 'wave202a canary corrupted bpw=${bpw} cb=${cb} rows=${rows} c=${c}'
		}
		for i in 0 .. out_elems {
			vf := f64(w202a_f16_to_f32(cur[i]))
			assert !math.is_nan(vf) && !math.is_inf(vf, 0), 'wave202a NaN/Inf bpw=${bpw} cb=${cb} rows=${rows} i=${i}'
		}
		if rows == 1 {
			ref_r0 = cur[0..hidden_dim].clone()
		} else {
			mut diff_sq := f64(0.0)
			mut ref_sq := f64(0.0)
			for d in 0 .. hidden_dim {
				v1 := f64(w202a_f16_to_f32(ref_r0[d]))
				vr := f64(w202a_f16_to_f32(cur[d]))
				diff := vr - v1
				diff_sq += diff * diff
				ref_sq += v1 * v1
			}
			rel_l2 := math.sqrt(diff_sq / math.max(ref_sq, 1e-12))
			assert rel_l2 < 5e-3, 'wave202a row0 rel_l2 failed bpw=${bpw} cb=${cb} rows=${rows}: rel_l2=${rel_l2}'
		}

		// 3 consecutive CUDA-graph replays asserting bit-exactness (proves fused_done resets cleanly).
		assert stream_begin_capture(stream) == 0
		rc_cap := moe_experts_exl3_mixed(d_x, &i32(d_ids), &f32(d_wts),
			&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
			&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
			&voidptr(d_ptrs_dn), &voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_svh_h),
			d_scratch, d_out, rows, hidden_dim, inter_dim, top_k,
			bpw, bpw, unsafe { nil }, unsafe { nil }, unsafe { nil }, cb, stream)
		assert rc_cap == 0, 'wave202a graph capture failed bpw=${bpw} cb=${cb} rows=${rows}: rc=${rc_cap}'
		mut gr := Graph(unsafe { nil })
		mut ex := GraphExec(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
		defer {
			graph_destroy_pair(gr, ex)
		}

		for rep in 0 .. 3 {
			assert memcpy_sync(d_scratch, h_nan_scratch.data, u64(h_nan_scratch.len) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_out, h_init.data, u64(h_init.len) * 2, cuda_memcpy_host_to_device) == 0
			assert graph_launch(ex, stream) == 0
			assert stream_synchronize(stream) == 0
			mut g_out := []u16{len: out_elems + canary_n}
			assert memcpy_sync(g_out.data, d_out, u64(g_out.len) * 2, cuda_memcpy_device_to_host) == 0
			for c in 0 .. canary_n {
				assert g_out[out_elems + c] == canary_h, 'wave202a graph canary corrupted bpw=${bpw} cb=${cb} rows=${rows} rep=${rep} c=${c}'
			}
			for i in 0 .. out_elems {
				assert g_out[i] == cur[i], 'wave202a graph mismatch bpw=${bpw} cb=${cb} rows=${rows} rep=${rep} i=${i}: got=${g_out[i]} eager=${cur[i]}'
			}
		}
	}
}

fn w202a_run_mixed_case(cb int, stream Stream) {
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
	mut gu_total := u64(0)
	mut dn_total := u64(0)
	for e in 0 .. num_exp {
		gu_offs[e] = gu_total
		dn_offs[e] = dn_total
		gu_total += u64((hidden_dim / 16) * (inter_dim / 16) * (8 * int(h_bpw[e])))
		dn_total += u64((inter_dim / 16) * (hidden_dim / 16) * (8 * int(h_bpw[e])))
	}

	mut h_x := []u16{len: max_rows * hidden_dim}
	for r in 0 .. max_rows {
		for d in 0 .. hidden_dim {
			v := f32(math.sin(f64(d) * 0.011 + f64(r) * 0.31 + f64(cb) * 0.23) * 0.035)
			h_x[r * hidden_dim + d] = w202a_f32_to_f16(v)
		}
	}
	mut h_ids := []i32{len: max_rows * top_k}
	mut h_wts := []f32{len: max_rows * top_k}
	for r in 0 .. max_rows {
		for k in 0 .. top_k {
			h_ids[r * top_k + k] = i32((r * 5 + k * 3) % num_exp)
			h_wts[r * top_k + k] = f32(0.07 + f64(k) * 0.018)
		}
	}
	mut h_suh_h := []u16{len: hidden_dim}
	mut h_svh_i := []u16{len: inter_dim}
	mut h_svh_h := []u16{len: hidden_dim}
	for i in 0 .. hidden_dim {
		h_suh_h[i] = w202a_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		h_svh_h[i] = w202a_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. inter_dim {
		h_svh_i[i] = w202a_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	mut h_gu := []u32{len: int(gu_total)}
	mut h_dn := []u32{len: int(dn_total)}
	mut seed := u32(0xA5A55A5A) ^ u32(cb * 0x303 + 202)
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
	d_gu_all := malloc_device(gu_total * 4) or { panic(err) }
	d_dn_all := malloc_device(dn_total * 4) or { panic(err) }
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
	assert memcpy_sync(d_gu_all, h_gu.data, gu_total * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_dn_all, h_dn.data, dn_total * 4, cuda_memcpy_host_to_device) == 0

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
		assert rc == 0, 'wave202a mixed failed cb=${cb} rows=${rows}: rc=${rc}'
		assert stream_synchronize(stream) == 0

		mut cur := []u16{len: out_elems + canary_n}
		assert memcpy_sync(cur.data, d_out, u64(cur.len) * 2, cuda_memcpy_device_to_host) == 0
		for c in 0 .. canary_n {
			assert cur[out_elems + c] == canary_h, 'wave202a mixed canary corrupted cb=${cb} rows=${rows} c=${c}'
		}
		for i in 0 .. out_elems {
			vf := f64(w202a_f16_to_f32(cur[i]))
			assert !math.is_nan(vf) && !math.is_inf(vf, 0), 'wave202a mixed NaN/Inf cb=${cb} rows=${rows} i=${i}'
		}
		if rows == 1 {
			ref_r0 = cur[0..hidden_dim].clone()
		} else {
			mut diff_sq := f64(0.0)
			mut ref_sq := f64(0.0)
			for d in 0 .. hidden_dim {
				v1 := f64(w202a_f16_to_f32(ref_r0[d]))
				vr := f64(w202a_f16_to_f32(cur[d]))
				diff := vr - v1
				diff_sq += diff * diff
				ref_sq += v1 * v1
			}
			rel_l2 := math.sqrt(diff_sq / math.max(ref_sq, 1e-12))
			assert rel_l2 < 5e-3, 'wave202a mixed row0 rel_l2 failed cb=${cb} rows=${rows}: rel_l2=${rel_l2}'
		}

		// 3 consecutive CUDA-graph replays asserting bit-exactness.
		assert stream_begin_capture(stream) == 0
		rc_cap := moe_experts_exl3_mixed(d_x, &i32(d_ids), &f32(d_wts),
			&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
			&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
			&voidptr(d_ptrs_dn), &voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_svh_h),
			d_scratch, d_out, rows, hidden_dim, inter_dim, top_k,
			-1, -1, &u8(d_bpw), &u8(d_bpw), &u8(d_bpw), cb, stream)
		assert rc_cap == 0, 'wave202a mixed graph capture failed cb=${cb} rows=${rows}: rc=${rc_cap}'
		mut gr := Graph(unsafe { nil })
		mut ex := GraphExec(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
		defer {
			graph_destroy_pair(gr, ex)
		}

		for rep in 0 .. 3 {
			assert memcpy_sync(d_scratch, h_nan_scratch.data, u64(h_nan_scratch.len) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_out, h_init.data, u64(h_init.len) * 2, cuda_memcpy_host_to_device) == 0
			assert graph_launch(ex, stream) == 0
			assert stream_synchronize(stream) == 0
			mut g_out := []u16{len: out_elems + canary_n}
			assert memcpy_sync(g_out.data, d_out, u64(g_out.len) * 2, cuda_memcpy_device_to_host) == 0
			for c in 0 .. canary_n {
				assert g_out[out_elems + c] == canary_h, 'wave202a mixed graph canary corrupted cb=${cb} rows=${rows} rep=${rep} c=${c}'
			}
			for i in 0 .. out_elems {
				assert g_out[i] == cur[i], 'wave202a mixed graph mismatch cb=${cb} rows=${rows} rep=${rep} i=${i}: got=${g_out[i]} eager=${cur[i]}'
			}
		}
	}
}

fn test_gpu_wave202a_moe_dn_ksplit_w4_ticket_fused_det() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	for cb in [0, 1, 2] {
		for bpw in [2, 3, 4] {
			w202a_run_uniform_case(bpw, cb, bpw == 3 && cb == 0, stream)
		}
		w202a_run_mixed_case(cb, stream)
	}
}
