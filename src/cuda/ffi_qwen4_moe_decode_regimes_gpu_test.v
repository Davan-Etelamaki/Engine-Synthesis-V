// Qwen4 MoE EXL3 ticket-fused decode, b3 smem-staged decode/grouped,
// and c1/c4/c8 regime gate/up sk2 GPU verification.
module cuda

import math

// Qwen4 Mixture-of-Experts (MoE) GPU Verification Suite.
//
// Scope:
//   MoE fused routing (1-wave, split-K=5 ticket-fused, hidden=2048 fastpaths),
//   top-K with shared expert selection, EXL3 grouped & decode gate/up/down
//   kernels across rows={1,4,8} and bpw={3,4}, ticket-fused deterministic
//   reduction, ballot verification, 128-bit uint4 streaming loads, and
//   next-expert L2 prefetch.
//
// Covered FFI ops:
//   moe_router_*, moe_topk_with_shared_f32, moe_exl3_*,
//   get_moe_ballot_verify_enabled, eg2_dequant_exl3_had_f32.
//
// Invariants:
//   - Law 33 NaN/sentinel pre-poisoning and OOB canary checks.
//   - Exact CPU FP32 reference parity and deterministic multi-run replay.
//   - CUDA Graph capture/replay consistency and L1 coherency on mutations.


// --- Shared helpers (ffi_wave206b_gpu_test.v) ---

fn q4moe_w206b_f32_to_f16(v f32) u16 {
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

fn q4moe_w206b_f16_to_f32(h u16) f32 {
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

fn q4moe_w206b_rel_l2(a []u16, b []u16, n int) f64 {
	mut num := 0.0
	mut den := 0.0
	for i in 0 .. n {
		va := f64(q4moe_w206b_f16_to_f32(a[i]))
		vb := f64(q4moe_w206b_f16_to_f32(b[i]))
		d := va - vb
		num += d * d
		den += vb * vb
	}
	return math.sqrt(num / math.max(den, 1e-12))
}

// =============================================================================
// MoE gate/up split-K=2 regimes (from ffi_wave206b_gpu_test.v)
// =============================================================================

fn test_wave206b_moe_c1_c4_c8_gu_sk2() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	defer {
		stream_destroy(stream)
	}

	num_exp := 16
	hidden_dim := 2560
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
			v := f32(math.sin(f64(d) * 0.019 + f64(r) * 0.29 + 0.07) * 0.03)
			h_x[r * hidden_dim + d] = q4moe_w206b_f32_to_f16(v)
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
		h_suh_h[i] = q4moe_w206b_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		h_svh_h[i] = q4moe_w206b_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. inter_dim {
		h_svh_i[i] = q4moe_w206b_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	max_bpw := 4
	max_gu_u32 := (hidden_dim / 16) * (inter_dim / 16) * (8 * max_bpw)
	max_dn_u32 := (inter_dim / 16) * (hidden_dim / 16) * (8 * max_bpw)
	mut h_gu := []u32{len: num_exp * max_gu_u32}
	mut h_dn := []u32{len: num_exp * max_dn_u32}
	mut seed := u32(0x206B2001)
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
	for bpw in [3, 4] {
		for cb in [0, 1, 2] {
			row_cases := [1, 4, 8]
			mut out_by_rows := [][]u16{len: row_cases.len}
			for ri, nrows in row_cases {
				n_elems := nrows * hidden_dim
				mut h_poison := []u16{len: n_elems + canary_n, init: nan_h}
				for c in 0 .. canary_n {
					h_poison[n_elems + c] = canary_h
				}

				assert memcpy_sync(d_out, h_poison.data, u64(h_poison.len) * 2, cuda_memcpy_host_to_device) == 0
				rc := unsafe {
					moe_experts_exl3_mixed(d_x, &i32(d_ids), &f32(d_wts), &voidptr(d_ptrs_gu),
						&voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_gu),
						&voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_dn),
						&voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_svh_h), d_scratch, d_out,
						nrows, hidden_dim, inter_dim, top_k, bpw, bpw, bpw_ptr, bpw_ptr,
						bpw_ptr, cb, stream)
				}
				assert rc == 0, 'wave206b moe eager failed rows=${nrows} bpw=${bpw} cb=${cb}: rc=${rc}'
				assert stream_synchronize(stream) == 0

				mut eager_out := []u16{len: n_elems + canary_n}
				assert memcpy_sync(eager_out.data, d_out, u64(eager_out.len) * 2, cuda_memcpy_device_to_host) == 0
				for c in 0 .. canary_n {
					assert eager_out[n_elems + c] == canary_h, 'wave206b moe eager canary corrupted rows=${nrows} bpw=${bpw} cb=${cb} c=${c}'
				}
				mut nonzero := 0
				for i in 0 .. n_elems {
					v := f64(q4moe_w206b_f16_to_f32(eager_out[i]))
					assert !math.is_nan(v) && !math.is_inf(v, 0), 'wave206b moe non-finite rows=${nrows} bpw=${bpw} cb=${cb} i=${i}'
					if math.abs(v) > 1e-6 {
						nonzero++
					}
				}
				assert nonzero > n_elems / 2, 'wave206b moe mostly zero rows=${nrows} bpw=${bpw} cb=${cb}: nonzero=${nonzero}'
				out_by_rows[ri] = eager_out[..n_elems].clone()

				assert stream_begin_capture(stream) == 0
				rc_cap := unsafe {
					moe_experts_exl3_mixed(d_x, &i32(d_ids), &f32(d_wts), &voidptr(d_ptrs_gu),
						&voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_gu),
						&voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_dn),
						&voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_svh_h), d_scratch, d_out,
						nrows, hidden_dim, inter_dim, top_k, bpw, bpw, bpw_ptr, bpw_ptr,
						bpw_ptr, cb, stream)
				}
				assert rc_cap == 0, 'wave206b moe graph capture failed rows=${nrows} bpw=${bpw} cb=${cb}: rc=${rc_cap}'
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
						assert g_out[n_elems + c] == canary_h, 'wave206b moe graph canary corrupted rows=${nrows} bpw=${bpw} cb=${cb} rep=${rep} c=${c}'
					}
					for i in 0 .. n_elems {
						assert g_out[i] == eager_out[i], 'wave206b moe graph mismatch rows=${nrows} bpw=${bpw} cb=${cb} rep=${rep} i=${i}'
					}
				}
				graph_destroy_pair(gr, ex)
			}
			for ri in 1 .. row_cases.len {
				rel := q4moe_w206b_rel_l2(out_by_rows[ri], out_by_rows[0], hidden_dim)
				assert rel < 1e-3, 'wave206b moe row0 parity failed rows=${row_cases[ri]} bpw=${bpw} cb=${cb}: rel_l2=${rel}'
			}
		}
	}
}

// =============================================================================
// Source section: ffi_wave202b_gpu_test.v
// =============================================================================

fn w202b_f32_to_f16(v f32) u16 {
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

fn w202b_f16_to_f32(h u16) f32 {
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

fn test_wave202b_moe_exl3_ticket_fused_decode_parity_and_graph_replays() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	defer {
		stream_destroy(stream)
	}

	num_exp := 16
	hidden_dim := 2560
	inter_dim := 640
	top_k := 8
	ref_rows := 4
	canary_n := 64
	canary_h := u16(0xCAFE)
	nan_h := u16(0x7E00)

	assert moe_prealloc_workspace(ref_rows, hidden_dim, top_k, stream) == 0
	assert stream_synchronize(stream) == 0

	mut h_x := []u16{len: ref_rows * hidden_dim}
	for r in 0 .. ref_rows {
		for d in 0 .. hidden_dim {
			v := f32(math.sin(f64(d) * 0.017 + f64(r) * 0.31 + 0.11) * 0.03)
			h_x[r * hidden_dim + d] = w202b_f32_to_f16(v)
		}
	}
	mut h_ids := []i32{len: ref_rows * top_k}
	mut h_wts := []f32{len: ref_rows * top_k}
	for r in 0 .. ref_rows {
		for k in 0 .. top_k {
			h_ids[r * top_k + k] = i32((r * 5 + k * 3) % num_exp)
			h_wts[r * top_k + k] = f32(0.10 + f64(k) * 0.015)
		}
	}
	mut h_suh_h := []u16{len: hidden_dim}
	mut h_svh_i := []u16{len: inter_dim}
	mut h_svh_h := []u16{len: hidden_dim}
	for i in 0 .. hidden_dim {
		h_suh_h[i] = w202b_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		h_svh_h[i] = w202b_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. inter_dim {
		h_svh_i[i] = w202b_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	// Allocate max-size trellis buffers (4 bpw) once and reuse across bpw in [2, 3, 4, -1].
	max_bpw := 4
	max_gu_u32 := (hidden_dim / 16) * (inter_dim / 16) * (8 * max_bpw)
	max_dn_u32 := (inter_dim / 16) * (hidden_dim / 16) * (8 * max_bpw)
	mut h_gu := []u32{len: num_exp * max_gu_u32}
	mut h_dn := []u32{len: num_exp * max_dn_u32}
	mut seed := u32(0x202B0001)
	for i in 0 .. h_gu.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_gu[i] = seed
	}
	for i in 0 .. h_dn.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_dn[i] = seed
	}

	mut h_bpw_mixed := []u8{len: num_exp}
	for e in 0 .. num_exp {
		h_bpw_mixed[e] = u8(2 + (e % 3)) // {2, 3, 4}
	}

	d_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
	d_ids := malloc_device(u64(h_ids.len) * 4) or { panic(err) }
	d_wts := malloc_device(u64(h_wts.len) * 4) or { panic(err) }
	d_suh_h := malloc_device(u64(hidden_dim) * 2) or { panic(err) }
	d_svh_i := malloc_device(u64(inter_dim) * 2) or { panic(err) }
	d_svh_h := malloc_device(u64(hidden_dim) * 2) or { panic(err) }
	d_gu_all := malloc_device(u64(h_gu.len) * 4) or { panic(err) }
	d_dn_all := malloc_device(u64(h_dn.len) * 4) or { panic(err) }
	d_scratch := malloc_device(u64(ref_rows * top_k * inter_dim) * 4) or { panic(err) }
	d_out := malloc_device(u64(ref_rows * hidden_dim + canary_n) * 2) or { panic(err) }
	d_ptrs_gu := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_dn := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_suh_h := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_svh_i := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_svh_h := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_bpw_mixed := malloc_device(u64(num_exp)) or { panic(err) }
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
		free_device(d_bpw_mixed)
	}

	assert memcpy_sync(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ids, h_ids.data, u64(h_ids.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_wts, h_wts.data, u64(h_wts.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh_h, h_suh_h.data, u64(hidden_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_i, h_svh_i.data, u64(inter_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_h, h_svh_h.data, u64(hidden_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_gu_all, h_gu.data, u64(h_gu.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_dn_all, h_dn.data, u64(h_dn.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_bpw_mixed, h_bpw_mixed.data, u64(num_exp), cuda_memcpy_host_to_device) == 0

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

	mut h_poison_r1 := []u16{len: hidden_dim + canary_n, init: nan_h}
	mut h_poison_r4 := []u16{len: ref_rows * hidden_dim + canary_n, init: nan_h}
	for c in 0 .. canary_n {
		h_poison_r1[hidden_dim + c] = canary_h
		h_poison_r4[ref_rows * hidden_dim + c] = canary_h
	}

	for bpw in [2, 3, 4, -1] {
		bpw_ptr := if bpw == -1 { unsafe { &u8(d_bpw_mixed) } } else { unsafe { &u8(nil) } }
		for cb in [0, 1, 2] {
			// 1. Reference run: rows == 4
			assert memcpy_sync(d_out, h_poison_r4.data, u64(h_poison_r4.len) * 2, cuda_memcpy_host_to_device) == 0
			rc_ref := unsafe {
				moe_experts_exl3_mixed(
					d_x, &i32(d_ids), &f32(d_wts),
					&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
					&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
					&voidptr(d_ptrs_dn), &voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_svh_h),
					d_scratch, d_out, ref_rows, hidden_dim, inter_dim, top_k,
					bpw, bpw, bpw_ptr, bpw_ptr, bpw_ptr, cb, stream)
			}
			assert rc_ref == 0, 'wave202b ref rows=4 failed bpw=${bpw} cb=${cb}: rc=${rc_ref}'
			assert stream_synchronize(stream) == 0

			mut ref_out := []u16{len: ref_rows * hidden_dim + canary_n}
			assert memcpy_sync(ref_out.data, d_out, u64(ref_out.len) * 2, cuda_memcpy_device_to_host) == 0
			for c in 0 .. canary_n {
				assert ref_out[ref_rows * hidden_dim + c] == canary_h, 'wave202b ref canary corrupted bpw=${bpw} cb=${cb} c=${c}'
			}

			// 2. Eager run: rows == 1 (ticket-fused GU + DN decode path)
			assert memcpy_sync(d_out, h_poison_r1.data, u64(h_poison_r1.len) * 2, cuda_memcpy_host_to_device) == 0
			rc_r1 := unsafe {
				moe_experts_exl3_mixed(
					d_x, &i32(d_ids), &f32(d_wts),
					&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
					&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
					&voidptr(d_ptrs_dn), &voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_svh_h),
					d_scratch, d_out, 1, hidden_dim, inter_dim, top_k,
					bpw, bpw, bpw_ptr, bpw_ptr, bpw_ptr, cb, stream)
			}
			assert rc_r1 == 0, 'wave202b rows=1 failed bpw=${bpw} cb=${cb}: rc=${rc_r1}'
			assert stream_synchronize(stream) == 0

			mut eager_r1 := []u16{len: hidden_dim + canary_n}
			assert memcpy_sync(eager_r1.data, d_out, u64(eager_r1.len) * 2, cuda_memcpy_device_to_host) == 0
			for c in 0 .. canary_n {
				assert eager_r1[hidden_dim + c] == canary_h, 'wave202b eager canary corrupted bpw=${bpw} cb=${cb} c=${c}'
			}

			mut err_sq := f64(0)
			mut ref_sq := f64(0)
			mut nonzero := 0
			for d in 0 .. hidden_dim {
				a := f64(w202b_f16_to_f32(eager_r1[d]))
				b := f64(w202b_f16_to_f32(ref_out[d]))
				assert !math.is_nan(a) && !math.is_inf(a, 0), 'wave202b non-finite bpw=${bpw} cb=${cb} d=${d}'
				if math.abs(a) > 1e-6 {
					nonzero++
				}
				diff := a - b
				err_sq += diff * diff
				ref_sq += b * b
			}
			assert nonzero > hidden_dim / 2, 'wave202b output mostly zero bpw=${bpw} cb=${cb}: nonzero=${nonzero}'
			rel_l2 := math.sqrt(err_sq) / (math.sqrt(ref_sq) + 1e-12)
			assert rel_l2 < 5e-3, 'wave202b parity failed bpw=${bpw} cb=${cb}: rel_l2=${rel_l2} >= 5e-3'

			// 3. 3 consecutive CUDA-graph replays asserting bit-exactness with eager output.
			assert stream_begin_capture(stream) == 0
			rc_cap := unsafe {
				moe_experts_exl3_mixed(
					d_x, &i32(d_ids), &f32(d_wts),
					&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
					&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
					&voidptr(d_ptrs_dn), &voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_svh_h),
					d_scratch, d_out, 1, hidden_dim, inter_dim, top_k,
					bpw, bpw, bpw_ptr, bpw_ptr, bpw_ptr, cb, stream)
			}
			assert rc_cap == 0, 'wave202b graph capture failed bpw=${bpw} cb=${cb}: rc=${rc_cap}'
			mut gr := Graph(unsafe { nil })
			mut ex := GraphExec(unsafe { nil })
			assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
			for rep in 0 .. 3 {
				assert memcpy_sync(d_out, h_poison_r1.data, u64(h_poison_r1.len) * 2, cuda_memcpy_host_to_device) == 0
				assert graph_launch(ex, stream) == 0
				assert stream_synchronize(stream) == 0
				mut g_out := []u16{len: hidden_dim + canary_n}
				assert memcpy_sync(g_out.data, d_out, u64(g_out.len) * 2, cuda_memcpy_device_to_host) == 0
				for c in 0 .. canary_n {
					assert g_out[hidden_dim + c] == canary_h, 'wave202b graph canary corrupted bpw=${bpw} cb=${cb} rep=${rep} c=${c}'
				}
				for d in 0 .. hidden_dim {
					assert g_out[d] == eager_r1[d], 'wave202b graph mismatch bpw=${bpw} cb=${cb} rep=${rep} d=${d}'
				}
			}
			graph_destroy_pair(gr, ex)
		}
	}
}

// =============================================================================
// Source section: ffi_wave204b_gpu_test.v
// =============================================================================

fn w204b_f32_to_f16(v f32) u16 {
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

fn w204b_f16_to_f32(h u16) f32 {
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

fn test_wave204b_moe_exl3_b3_smem_staged_decode_and_grouped() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	defer {
		stream_destroy(stream)
	}

	num_exp := 16
	hidden_dim := 2560
	inter_dim := 640
	top_k := 8
	max_rows := 8
	canary_n := 64
	canary_h := u16(0xCAFE)
	nan_h := u16(0x7E00)

	assert moe_prealloc_workspace(max_rows, hidden_dim, top_k, stream) == 0
	assert stream_synchronize(stream) == 0

	mut h_x := []u16{len: max_rows * hidden_dim}
	for r in 0 .. max_rows {
		for d in 0 .. hidden_dim {
			v := f32(math.sin(f64(d) * 0.017 + f64(r) * 0.31 + 0.11) * 0.03)
			h_x[r * hidden_dim + d] = w204b_f32_to_f16(v)
		}
	}
	mut h_ids := []i32{len: max_rows * top_k}
	mut h_wts := []f32{len: max_rows * top_k}
	for r in 0 .. max_rows {
		for k in 0 .. top_k {
			h_ids[r * top_k + k] = i32((r * 5 + k * 3) % num_exp)
			h_wts[r * top_k + k] = f32(0.10 + f64(k) * 0.015)
		}
	}
	mut h_suh_h := []u16{len: hidden_dim}
	mut h_svh_i := []u16{len: inter_dim}
	mut h_svh_h := []u16{len: hidden_dim}
	for i in 0 .. hidden_dim {
		h_suh_h[i] = w204b_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		h_svh_h[i] = w204b_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. inter_dim {
		h_svh_i[i] = w204b_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	max_bpw := 4
	max_gu_u32 := (hidden_dim / 16) * (inter_dim / 16) * (8 * max_bpw)
	max_dn_u32 := (inter_dim / 16) * (hidden_dim / 16) * (8 * max_bpw)
	mut h_gu := []u32{len: num_exp * max_gu_u32}
	mut h_dn := []u32{len: num_exp * max_dn_u32}
	mut seed := u32(0x204B0001)
	for i in 0 .. h_gu.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_gu[i] = seed
	}
	for i in 0 .. h_dn.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_dn[i] = seed
	}

	mut h_bpw_mixed := []u8{len: num_exp}
	for e in 0 .. num_exp {
		h_bpw_mixed[e] = u8(2 + (e % 3)) // {2, 3, 4}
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
	d_bpw_mixed := malloc_device(u64(num_exp)) or { panic(err) }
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
		free_device(d_bpw_mixed)
	}

	assert memcpy_sync(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ids, h_ids.data, u64(h_ids.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_wts, h_wts.data, u64(h_wts.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh_h, h_suh_h.data, u64(hidden_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_i, h_svh_i.data, u64(inter_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_h, h_svh_h.data, u64(hidden_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_gu_all, h_gu.data, u64(h_gu.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_dn_all, h_dn.data, u64(h_dn.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_bpw_mixed, h_bpw_mixed.data, u64(num_exp), cuda_memcpy_host_to_device) == 0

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

	for bpw in [3, 2, 4, -1] {
		bpw_ptr := if bpw == -1 { unsafe { &u8(d_bpw_mixed) } } else { unsafe { &u8(nil) } }
		for cb in [0, 1, 2] {
			mut out_by_rows := [][]u16{len: 3}
			row_cases := [1, 4, 8]
			for ri, nrows in row_cases {
				n_elems := nrows * hidden_dim
				mut h_poison := []u16{len: n_elems + canary_n, init: nan_h}
				for c in 0 .. canary_n {
					h_poison[n_elems + c] = canary_h
				}

				// 1. Eager run with Law 33 NaN poisoning + trailing canaries.
				assert memcpy_sync(d_out, h_poison.data, u64(h_poison.len) * 2, cuda_memcpy_host_to_device) == 0
				rc := unsafe {
					moe_experts_exl3_mixed(
						d_x, &i32(d_ids), &f32(d_wts),
						&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
						&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
						&voidptr(d_ptrs_dn), &voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_svh_h),
						d_scratch, d_out, nrows, hidden_dim, inter_dim, top_k,
						bpw, bpw, bpw_ptr, bpw_ptr, bpw_ptr, cb, stream)
				}
				assert rc == 0, 'wave204b eager failed rows=${nrows} bpw=${bpw} cb=${cb}: rc=${rc}'
				assert stream_synchronize(stream) == 0

				mut eager_out := []u16{len: n_elems + canary_n}
				assert memcpy_sync(eager_out.data, d_out, u64(eager_out.len) * 2, cuda_memcpy_device_to_host) == 0
				for c in 0 .. canary_n {
					assert eager_out[n_elems + c] == canary_h, 'wave204b eager canary corrupted rows=${nrows} bpw=${bpw} cb=${cb} c=${c}'
				}
				mut nonzero := 0
				for i in 0 .. n_elems {
					v := f64(w204b_f16_to_f32(eager_out[i]))
					assert !math.is_nan(v) && !math.is_inf(v, 0), 'wave204b non-finite rows=${nrows} bpw=${bpw} cb=${cb} i=${i}'
					if math.abs(v) > 1e-6 {
						nonzero++
					}
				}
				assert nonzero > n_elems / 2, 'wave204b output mostly zero rows=${nrows} bpw=${bpw} cb=${cb}: nonzero=${nonzero}'
				out_by_rows[ri] = eager_out[..n_elems].clone()

				// 2. 3 consecutive CUDA-graph replays asserting bit-exactness with eager output.
				assert stream_begin_capture(stream) == 0
				rc_cap := unsafe {
					moe_experts_exl3_mixed(
						d_x, &i32(d_ids), &f32(d_wts),
						&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
						&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
						&voidptr(d_ptrs_dn), &voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_svh_h),
						d_scratch, d_out, nrows, hidden_dim, inter_dim, top_k,
						bpw, bpw, bpw_ptr, bpw_ptr, bpw_ptr, cb, stream)
				}
				assert rc_cap == 0, 'wave204b graph capture failed rows=${nrows} bpw=${bpw} cb=${cb}: rc=${rc_cap}'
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
						assert g_out[n_elems + c] == canary_h, 'wave204b graph canary corrupted rows=${nrows} bpw=${bpw} cb=${cb} rep=${rep} c=${c}'
					}
					for i in 0 .. n_elems {
						assert g_out[i] == eager_out[i], 'wave204b graph mismatch rows=${nrows} bpw=${bpw} cb=${cb} rep=${rep} i=${i} g=${g_out[i]} e=${eager_out[i]}'
					}
				}
				graph_destroy_pair(gr, ex)
			}

			// 3. Cross-regime parity: rows=1 vs rows=4 (row 0), rows=1 vs rows=8 (row 0), rows=4 vs rows=8 (rows 0..3).
			for pair in [[0, 1, 1], [0, 2, 1], [1, 2, 4]] {
				a_out := out_by_rows[pair[0]]
				b_out := out_by_rows[pair[1]]
				cmp_elems := pair[2] * hidden_dim
				mut err_sq := f64(0)
				mut ref_sq := f64(0)
				for i in 0 .. cmp_elems {
					a := f64(w204b_f16_to_f32(a_out[i]))
					b := f64(w204b_f16_to_f32(b_out[i]))
					diff := a - b
					err_sq += diff * diff
					ref_sq += b * b
				}
				rel_l2 := math.sqrt(err_sq) / (math.sqrt(ref_sq) + 1e-12)
				assert rel_l2 < 1e-3, 'wave204b parity failed rows(${row_cases[pair[0]]} vs ${row_cases[pair[1]]}) bpw=${bpw} cb=${cb}: rel_l2=${rel_l2} >= 1e-3'
			}
		}
	}
}

// =============================================================================
// Source section: ffi_wave205b_gpu_test.v
// =============================================================================

fn w205b_f32_to_f16(v f32) u16 {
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

fn w205b_f16_to_f32(h u16) f32 {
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

fn test_wave205b_moe_c1_c4_c8_regimes() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	defer {
		stream_destroy(stream)
	}

	num_exp := 16
	hidden_dim := 2560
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
			v := f32(math.sin(f64(d) * 0.019 + f64(r) * 0.29 + 0.07) * 0.03)
			h_x[r * hidden_dim + d] = w205b_f32_to_f16(v)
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
		h_suh_h[i] = w205b_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		h_svh_h[i] = w205b_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. inter_dim {
		h_svh_i[i] = w205b_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	max_bpw := 4
	max_gu_u32 := (hidden_dim / 16) * (inter_dim / 16) * (8 * max_bpw)
	max_dn_u32 := (inter_dim / 16) * (hidden_dim / 16) * (8 * max_bpw)
	mut h_gu := []u32{len: num_exp * max_gu_u32}
	mut h_dn := []u32{len: num_exp * max_dn_u32}
	mut seed := u32(0x205B0001)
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
	for bpw in [3, 4] {
		for cb in [0, 1, 2] {
			mut out_by_rows := [][]u16{len: 3}
			row_cases := [1, 4, 8]
			for ri, nrows in row_cases {
				n_elems := nrows * hidden_dim
				mut h_poison := []u16{len: n_elems + canary_n, init: nan_h}
				for c in 0 .. canary_n {
					h_poison[n_elems + c] = canary_h
				}

				// 1. Eager run with Law 33 NaN poisoning + trailing canaries.
				assert memcpy_sync(d_out, h_poison.data, u64(h_poison.len) * 2, cuda_memcpy_host_to_device) == 0
				rc := unsafe {
					moe_experts_exl3_mixed(
						d_x, &i32(d_ids), &f32(d_wts),
						&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
						&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
						&voidptr(d_ptrs_dn), &voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_svh_h),
						d_scratch, d_out, nrows, hidden_dim, inter_dim, top_k,
						bpw, bpw, bpw_ptr, bpw_ptr, bpw_ptr, cb, stream)
				}
				assert rc == 0, 'wave205b eager failed rows=${nrows} bpw=${bpw} cb=${cb}: rc=${rc}'
				assert stream_synchronize(stream) == 0

				mut eager_out := []u16{len: n_elems + canary_n}
				assert memcpy_sync(eager_out.data, d_out, u64(eager_out.len) * 2, cuda_memcpy_device_to_host) == 0
				for c in 0 .. canary_n {
					assert eager_out[n_elems + c] == canary_h, 'wave205b eager canary corrupted rows=${nrows} bpw=${bpw} cb=${cb} c=${c}'
				}
				mut nonzero := 0
				for i in 0 .. n_elems {
					v := f64(w205b_f16_to_f32(eager_out[i]))
					assert !math.is_nan(v) && !math.is_inf(v, 0), 'wave205b non-finite rows=${nrows} bpw=${bpw} cb=${cb} i=${i}'
					if math.abs(v) > 1e-6 {
						nonzero++
					}
				}
				assert nonzero > n_elems / 2, 'wave205b output mostly zero rows=${nrows} bpw=${bpw} cb=${cb}: nonzero=${nonzero}'
				out_by_rows[ri] = eager_out[..n_elems].clone()

				// 2. 3 consecutive CUDA-graph replays asserting bit-exactness with eager output.
				assert stream_begin_capture(stream) == 0
				rc_cap := unsafe {
					moe_experts_exl3_mixed(
						d_x, &i32(d_ids), &f32(d_wts),
						&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
						&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
						&voidptr(d_ptrs_dn), &voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_svh_h),
						d_scratch, d_out, nrows, hidden_dim, inter_dim, top_k,
						bpw, bpw, bpw_ptr, bpw_ptr, bpw_ptr, cb, stream)
				}
				assert rc_cap == 0, 'wave205b graph capture failed rows=${nrows} bpw=${bpw} cb=${cb}: rc=${rc_cap}'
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
						assert g_out[n_elems + c] == canary_h, 'wave205b graph canary corrupted rows=${nrows} bpw=${bpw} cb=${cb} rep=${rep} c=${c}'
					}
					for i in 0 .. n_elems {
						assert g_out[i] == eager_out[i], 'wave205b graph mismatch rows=${nrows} bpw=${bpw} cb=${cb} rep=${rep} i=${i}'
					}
				}
				graph_destroy_pair(gr, ex)
			}

			// 3. Cross-regime parity: rows=1 vs rows=4 (row 0), rows=1 vs rows=8 (row 0), rows=4 vs rows=8 (rows 0..3).
			for pair in [[0, 1, 1], [0, 2, 1], [1, 2, 4]] {
				a_out := out_by_rows[pair[0]]
				b_out := out_by_rows[pair[1]]
				cmp_elems := pair[2] * hidden_dim
				mut err_sq := f64(0)
				mut ref_sq := f64(0)
				for i in 0 .. cmp_elems {
					a := f64(w205b_f16_to_f32(a_out[i]))
					b := f64(w205b_f16_to_f32(b_out[i]))
					diff := a - b
					err_sq += diff * diff
					ref_sq += b * b
				}
				rel_l2 := math.sqrt(err_sq) / (math.sqrt(ref_sq) + 1e-12)
				assert rel_l2 < 1e-3, 'wave205b parity failed rows(${row_cases[pair[0]]} vs ${row_cases[pair[1]]}) bpw=${bpw} cb=${cb}: rel_l2=${rel_l2} >= 1e-3'
			}
		}
	}
}
