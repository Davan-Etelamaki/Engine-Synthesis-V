// Qwen4 MoE grouped b4 u32x4 packing and next-expert L2 prefetch
// parity and CUDA graph replay GPU verification.
module cuda

import math

// =============================================================================
// Source section: ffi_wave233b_gpu_test.v
// =============================================================================

fn w233b_f32_to_f16(v f32) u16 {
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

fn w233b_f16_to_f32(h u16) f32 {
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

fn w233b_silu(x f32) f32 {
	return x / (f32(1.0) + f32(math.exp(-f64(x))))
}

fn w233b_rel_l2_f32(got []u16, want []f32, n int, label string) f64 {
	mut num := f64(0.0)
	mut den := f64(0.0)
	for i in 0 .. n {
		va := f64(w233b_f16_to_f32(got[i]))
		vb := f64(want[i])
		assert !math.is_nan(va) && !math.is_inf(va, 0), 'wave233b ${label} non-finite at i=${i}: bits=0x${got[i]:04x}'
		d := va - vb
		num += d * d
		den += vb * vb
	}
	if den < 1e-12 {
		return math.sqrt(num)
	}
	return math.sqrt(num / den)
}

fn w233b_cpu_moe_ref(h_x []u16, h_ids []i32, h_wts []f32, w_gate [][]f32, w_up [][]f32, w_dn [][]f32, rows int, hidden_dim int, inter_dim int, top_k int) []f32 {
	mut out := []f32{len: rows * hidden_dim}
	mut act := []f32{len: inter_dim}
	mut x_f32 := []f32{len: rows * hidden_dim}
	for i in 0 .. rows * hidden_dim {
		x_f32[i] = w233b_f16_to_f32(h_x[i])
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
					ap[j] = w233b_silu(g_acc) * u_acc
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

fn test_wave233b_moe_grouped_b4_u32x4_parity_and_graph_replays() {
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
	bpw := 4
	canary_n := 64
	canary_h := u16(0xCAFE)
	nan_h := u16(0x7E00)

	assert moe_prealloc_workspace(max_rows, hidden_dim, top_k, stream) == 0
	assert stream_synchronize(stream) == 0

	mut h_x := []u16{len: max_rows * hidden_dim}
	for r in 0 .. max_rows {
		for d in 0 .. hidden_dim {
			v := f32(math.sin(f64(d) * 0.029 + f64(r) * 0.43 + 0.17) * 0.06)
			h_x[r * hidden_dim + d] = w233b_f32_to_f16(v)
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
		h_suh_h[i] = w233b_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		h_svh_h[i] = w233b_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. inter_dim {
		h_svh_i[i] = w233b_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		h_suh_i[i] = w233b_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	gu_u32 := (hidden_dim / 16) * (inter_dim / 16) * (8 * bpw)
	dn_u32 := (inter_dim / 16) * (hidden_dim / 16) * (8 * bpw)
	mut h_gate := []u32{len: num_exp * gu_u32}
	mut h_up := []u32{len: num_exp * gu_u32}
	mut h_dn := []u32{len: num_exp * dn_u32}
	mut seed := u32(0x233B0001)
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

	mut h_ptrs_gate := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_up := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_dn := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_suh_h := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_svh_i := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_suh_i := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_svh_h := []voidptr{len: num_exp, init: unsafe { nil }}
	for e in 0 .. num_exp {
		h_ptrs_gate[e] = unsafe { voidptr(&u8(d_gate_all) + u64(e) * u64(gu_u32) * 4) }
		h_ptrs_up[e] = unsafe { voidptr(&u8(d_up_all) + u64(e) * u64(gu_u32) * 4) }
		h_ptrs_dn[e] = unsafe { voidptr(&u8(d_dn_all) + u64(e) * u64(dn_u32) * 4) }
		h_ptrs_suh_h[e] = d_suh_h
		h_ptrs_svh_i[e] = d_svh_i
		h_ptrs_suh_i[e] = d_suh_i
		h_ptrs_svh_h[e] = d_svh_h
	}
	assert memcpy_async(d_ptrs_gate, h_ptrs_gate.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_ptrs_up, h_ptrs_up.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_ptrs_dn, h_ptrs_dn.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_ptrs_suh_h, h_ptrs_suh_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_ptrs_svh_i, h_ptrs_svh_i.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_ptrs_suh_i, h_ptrs_suh_i.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_ptrs_svh_h, h_ptrs_svh_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device, stream) == 0
	assert stream_synchronize(stream) == 0

	bpw_ptr := unsafe { &u8(nil) }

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

		cpu_ref := w233b_cpu_moe_ref(h_x, h_ids, h_wts, w_gate, w_up, w_dn, max_rows, hidden_dim, inter_dim, top_k)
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
			assert rc_eager == 0, 'wave233b eager failed rows=${rows} bpw=${bpw} cb=${cb}: rc=${rc_eager}'
			assert memcpy_async(eager_out.data, d_out, u64(eager_out.len) * 2, cuda_memcpy_device_to_host, stream) == 0
			assert stream_synchronize(stream) == 0

			for c in 0 .. canary_n {
				assert eager_out[out_n + c] == canary_h, 'wave233b eager canary corrupted rows=${rows} bpw=${bpw} cb=${cb} c=${c}'
			}
			rel := w233b_rel_l2_f32(eager_out, cpu_ref, out_n, 'eager rows=${rows} bpw=${bpw} cb=${cb}')
			assert rel < 5e-3, 'wave233b eager vs CPU FP32 ref rel_l2=${rel} >= 5e-3 rows=${rows} bpw=${bpw} cb=${cb}'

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
			assert rc_cap == 0, 'wave233b capture failed rows=${rows} bpw=${bpw} cb=${cb}: rc=${rc_cap}'
			mut gr := Graph(unsafe { nil })
			mut ex := GraphExec(unsafe { nil })
			assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0

			for rep in 0 .. 10 {
				assert memcpy_async(d_out, h_poison.data, u64(h_poison.len) * 2, cuda_memcpy_host_to_device, stream) == 0
				assert graph_launch(ex, stream) == 0
				assert memcpy_async(rep_out.data, d_out, u64(rep_out.len) * 2, cuda_memcpy_device_to_host, stream) == 0
				assert stream_synchronize(stream) == 0
				for c in 0 .. canary_n {
					assert rep_out[out_n + c] == canary_h, 'wave233b replay ${rep} canary corrupted rows=${rows} bpw=${bpw} cb=${cb} c=${c}'
				}
				for i in 0 .. out_n {
					assert rep_out[i] == eager_out[i], 'wave233b replay ${rep} mismatch rows=${rows} bpw=${bpw} cb=${cb} i=${i}'
				}
			}
			graph_destroy_pair(gr, ex)
		}
	}
}

// =============================================================================
// Source section: ffi_wave235b_gpu_test.v
// =============================================================================

fn w235b_f32_to_f16(v f32) u16 {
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

fn w235b_f16_to_f32(h u16) f32 {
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

fn w235b_silu(x f32) f32 {
	return x / (f32(1.0) + f32(math.exp(-f64(x))))
}

fn w235b_rel_l2_f32(got []u16, want []f32, n int, label string) f64 {
	mut num := f64(0.0)
	mut den := f64(0.0)
	for i in 0 .. n {
		va := f64(w235b_f16_to_f32(got[i]))
		vb := f64(want[i])
		assert !math.is_nan(va) && !math.is_inf(va, 0), 'wave235b ${label} non-finite at i=${i}: bits=0x${got[i]:04x}'
		d := va - vb
		num += d * d
		den += vb * vb
	}
	if den < 1e-12 {
		return math.sqrt(num)
	}
	return math.sqrt(num / den)
}

fn w235b_cpu_moe_ref(h_x []u16, h_ids []i32, h_wts []f32, w_gate [][]f32, w_up [][]f32, w_dn [][]f32, rows int, hidden_dim int, inter_dim int, top_k int) []f32 {
	mut out := []f32{len: rows * hidden_dim}
	mut act := []f32{len: inter_dim}
	mut x_f32 := []f32{len: rows * hidden_dim}
	for i in 0 .. rows * hidden_dim {
		x_f32[i] = w235b_f16_to_f32(h_x[i])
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
					ap[j] = w235b_silu(g_acc) * u_acc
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

fn test_wave235b_moe_next_expert_l2_prefetch_parity_and_graph_replays() {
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

	num_exp := 16
	hidden_dim := 512
	inter_dim := 640
	top_k := 10
	max_rows := 8
	cb := 0
	canary_n := 64
	canary_h := u16(0xCAFE)
	nan_h := u16(0x7E00)

	assert moe_prealloc_workspace(max_rows, hidden_dim, top_k, stream) == 0
	assert stream_synchronize(stream) == 0

	mut h_x := []u16{len: max_rows * hidden_dim}
	for r in 0 .. max_rows {
		for d in 0 .. hidden_dim {
			v := f32(math.sin(f64(d) * 0.031 + f64(r) * 0.47 + 0.19) * 0.06)
			h_x[r * hidden_dim + d] = w235b_f32_to_f16(v)
		}
	}
	mut h_ids := []i32{len: max_rows * top_k}
	mut h_wts := []f32{len: max_rows * top_k}
	for r in 0 .. max_rows {
		for k in 0 .. top_k {
			h_ids[r * top_k + k] = i32((r * 5 + k) % num_exp)
			h_wts[r * top_k + k] = f32(0.06 + f64(k) * 0.011)
		}
	}

	mut h_suh_h := []u16{len: hidden_dim}
	mut h_svh_i := []u16{len: inter_dim}
	mut h_suh_i := []u16{len: inter_dim}
	mut h_svh_h := []u16{len: hidden_dim}
	for i in 0 .. hidden_dim {
		h_suh_h[i] = w235b_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		h_svh_h[i] = w235b_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. inter_dim {
		h_svh_i[i] = w235b_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		h_suh_i[i] = w235b_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	d_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
	d_ids := malloc_device(u64(h_ids.len) * 4) or { panic(err) }
	d_wts := malloc_device(u64(h_wts.len) * 4) or { panic(err) }
	d_suh_h := malloc_device(u64(hidden_dim) * 2) or { panic(err) }
	d_svh_i := malloc_device(u64(inter_dim) * 2) or { panic(err) }
	d_suh_i := malloc_device(u64(inter_dim) * 2) or { panic(err) }
	d_svh_h := malloc_device(u64(hidden_dim) * 2) or { panic(err) }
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

	mut h_ptrs_suh_h := []voidptr{len: num_exp, init: d_suh_h}
	mut h_ptrs_svh_i := []voidptr{len: num_exp, init: d_svh_i}
	mut h_ptrs_suh_i := []voidptr{len: num_exp, init: d_suh_i}
	mut h_ptrs_svh_h := []voidptr{len: num_exp, init: d_svh_h}
	assert memcpy_async(d_ptrs_suh_h, h_ptrs_suh_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_ptrs_svh_i, h_ptrs_svh_i.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_ptrs_suh_i, h_ptrs_suh_i.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_ptrs_svh_h, h_ptrs_svh_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device, stream) == 0
	assert stream_synchronize(stream) == 0

	bpw_ptr := unsafe { &u8(nil) }

	for bpw in [3, 4] {
		gu_u32 := (hidden_dim / 16) * (inter_dim / 16) * (8 * bpw)
		dn_u32 := (inter_dim / 16) * (hidden_dim / 16) * (8 * bpw)
		mut h_gate := []u32{len: num_exp * gu_u32}
		mut h_up := []u32{len: num_exp * gu_u32}
		mut h_dn := []u32{len: num_exp * dn_u32}
		mut seed := u32(0x235B0000) ^ u32(bpw * 0x1020304)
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

		d_gate_all := malloc_device(u64(h_gate.len) * 4) or { panic(err) }
		d_up_all := malloc_device(u64(h_up.len) * 4) or { panic(err) }
		d_dn_all := malloc_device(u64(h_dn.len) * 4) or { panic(err) }

		assert memcpy_async(d_gate_all, h_gate.data, u64(h_gate.len) * 4, cuda_memcpy_host_to_device, stream) == 0
		assert memcpy_async(d_up_all, h_up.data, u64(h_up.len) * 4, cuda_memcpy_host_to_device, stream) == 0
		assert memcpy_async(d_dn_all, h_dn.data, u64(h_dn.len) * 4, cuda_memcpy_host_to_device, stream) == 0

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

		cpu_ref := w235b_cpu_moe_ref(h_x, h_ids, h_wts, w_gate, w_up, w_dn, max_rows, hidden_dim, inter_dim, top_k)
		for rows in [4, 8] {
			out_n := rows * hidden_dim

			mut h_poison := []u16{len: out_n + canary_n, init: nan_h}
			for c in 0 .. canary_n {
				h_poison[out_n + c] = canary_h
			}
			mut eager_out := []u16{len: out_n + canary_n}
			mut rep_out := []u16{len: out_n + canary_n}

			assert memcpy_async(d_out, h_poison.data, u64(h_poison.len) * 2, cuda_memcpy_host_to_device, stream) == 0
			rc_eager := unsafe {
				moe_experts_exl3_mixed(d_x, &i32(d_ids), &f32(d_wts),
					&voidptr(d_ptrs_gate), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
					&voidptr(d_ptrs_up), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
					&voidptr(d_ptrs_dn), &voidptr(d_ptrs_suh_i), &voidptr(d_ptrs_svh_h),
					d_scratch, d_out, rows, hidden_dim, inter_dim, top_k,
					bpw, bpw, bpw_ptr, bpw_ptr, bpw_ptr, cb, stream)
			}
			assert rc_eager == 0, 'wave235b eager failed rows=${rows} bpw=${bpw}: rc=${rc_eager}'
			assert memcpy_async(eager_out.data, d_out, u64(eager_out.len) * 2, cuda_memcpy_device_to_host, stream) == 0
			assert stream_synchronize(stream) == 0

			for c in 0 .. canary_n {
				assert eager_out[out_n + c] == canary_h, 'wave235b eager canary corrupted rows=${rows} bpw=${bpw} c=${c}'
			}
			rel := w235b_rel_l2_f32(eager_out, cpu_ref, out_n, 'eager rows=${rows} bpw=${bpw}')
			assert rel < 5e-3, 'wave235b eager vs CPU FP32 ref rel_l2=${rel} >= 5e-3 rows=${rows} bpw=${bpw}'

			assert stream_begin_capture(stream) == 0
			rc_cap := unsafe {
				moe_experts_exl3_mixed(d_x, &i32(d_ids), &f32(d_wts),
					&voidptr(d_ptrs_gate), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
					&voidptr(d_ptrs_up), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
					&voidptr(d_ptrs_dn), &voidptr(d_ptrs_suh_i), &voidptr(d_ptrs_svh_h),
					d_scratch, d_out, rows, hidden_dim, inter_dim, top_k,
					bpw, bpw, bpw_ptr, bpw_ptr, bpw_ptr, cb, stream)
			}
			assert rc_cap == 0, 'wave235b capture failed rows=${rows} bpw=${bpw}: rc=${rc_cap}'
			mut gr := Graph(unsafe { nil })
			mut ex := GraphExec(unsafe { nil })
			assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0

			for rep in 0 .. 10 {
				assert memcpy_async(d_out, h_poison.data, u64(h_poison.len) * 2, cuda_memcpy_host_to_device, stream) == 0
				assert graph_launch(ex, stream) == 0
				assert memcpy_async(rep_out.data, d_out, u64(rep_out.len) * 2, cuda_memcpy_device_to_host, stream) == 0
				assert stream_synchronize(stream) == 0
				for c in 0 .. canary_n {
					assert rep_out[out_n + c] == canary_h, 'wave235b replay ${rep} canary corrupted rows=${rows} bpw=${bpw} c=${c}'
				}
				for i in 0 .. out_n {
					assert rep_out[i] == eager_out[i], 'wave235b replay ${rep} mismatch rows=${rows} bpw=${bpw} i=${i}'
				}
			}
			graph_destroy_pair(gr, ex)
		}

		free_device(d_gate_all)
		free_device(d_up_all)
		free_device(d_dn_all)
	}
}
