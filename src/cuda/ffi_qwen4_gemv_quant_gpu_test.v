// Qwen4 wide/BF16/banded GEMV, dense/dual coherency, and EXL3 QKV/row1
// MMA-Z parity and determinism GPU verification.
module cuda

import math

// Qwen4 GEMV & Quantization GPU Verification Suite.
//
// Scope:
//   EXL3 Hadamard GEMV (prescale smem/const, banded BF16/FP16, wide/narrow,
//   uint4 streaming, dual & dual-AB inline-suh/prerot/parallel-FWHT/split-K,
//   QKV deinterleave), dense FP16/BF16/FP8 split-K & dual GEMV, fused gate-up
//   SwiGLU, MMA-Z argmax, and 4-bit LM-head screening pass 1.
//
// Covered FFI ops:
//   gemv_exl3_had*, gemv_exl3_argmax_f16, gemv_dense*, lm_head_screen*.
//
// Invariants:
//   - Law 33 NaN/sentinel pre-poisoning and OOB canary verification.
//   - Parity vs CPU FP32 reference, cuBLAS reference, or bit-exact paths.
//   - CUDA Graph replay determinism and zero stale L1/__ldg on mutations.

// --- Shared helpers (ffi_wave206b_gpu_test.v) ---

fn q4gemv_w206b_f32_to_f16(v f32) u16 {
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

fn q4gemv_w206b_f16_to_f32(h u16) f32 {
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

fn q4gemv_w206b_rel_l2(a []u16, b []u16, n int) f64 {
	mut num := 0.0
	mut den := 0.0
	for i in 0 .. n {
		va := f64(q4gemv_w206b_f16_to_f32(a[i]))
		vb := f64(q4gemv_w206b_f16_to_f32(b[i]))
		d := va - vb
		num += d * d
		den += vb * vb
	}
	return math.sqrt(num / math.max(den, 1e-12))
}

// =============================================================================
// Wide GEMV & Had128 small-N (from ffi_wave206b_gpu_test.v)
// =============================================================================

fn test_wave206b_wide_gemv_and_had128_small_n() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	defer {
		stream_destroy(stream)
	}

	k_dim := 2048
	n_dim := 1024
	max_rows := 8
	canary_n := 64
	canary_h := u16(0xCAFE)
	nan_h := u16(0x7E00)

	mut h_x := []u16{len: max_rows * k_dim}
	for r in 0 .. max_rows {
		for d in 0 .. k_dim {
			v := f32(math.sin(f64(d) * 0.023 + f64(r) * 0.31 + 0.11) * 0.04)
			h_x[r * k_dim + d] = q4gemv_w206b_f32_to_f16(v)
		}
	}
	mut h_suh := []u16{len: k_dim}
	mut h_svh := []u16{len: n_dim}
	for i in 0 .. k_dim {
		h_suh[i] = q4gemv_w206b_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. n_dim {
		h_svh[i] = q4gemv_w206b_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	max_bpw := 4
	max_trellis_u32 := (k_dim / 16) * (n_dim / 16) * (8 * max_bpw)
	mut h_trellis := []u32{len: max_trellis_u32}
	mut seed := u32(0x206B1001)
	for i in 0 .. h_trellis.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_trellis[i] = seed
	}

	d_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
	d_trellis := malloc_device(u64(h_trellis.len) * 4) or { panic(err) }
	d_suh := malloc_device(u64(k_dim) * 2) or { panic(err) }
	d_svh := malloc_device(u64(n_dim) * 2) or { panic(err) }
	d_work_x := malloc_device(u64(max_rows * k_dim) * 2) or { panic(err) }
	d_y := malloc_device(u64(max_rows * n_dim + canary_n) * 2) or { panic(err) }
	defer {
		free_device(d_x)
		free_device(d_trellis)
		free_device(d_suh)
		free_device(d_svh)
		free_device(d_work_x)
		free_device(d_y)
	}

	assert memcpy_sync(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_trellis, h_trellis.data, u64(h_trellis.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh, h_suh.data, u64(k_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh, h_svh.data, u64(n_dim) * 2, cuda_memcpy_host_to_device) == 0

	for bpw in [3, 4] {
		for cb in [0, 1, 2] {
			row_cases := [1, 4, 8]
			mut out_by_rows := [][]u16{len: row_cases.len}
			for ri, nrows in row_cases {
				n_elems := nrows * n_dim
				mut h_poison := []u16{len: n_elems + canary_n, init: nan_h}
				for c in 0 .. canary_n {
					h_poison[n_elems + c] = canary_h
				}

				assert memcpy_sync(d_y, h_poison.data, u64(h_poison.len) * 2, cuda_memcpy_host_to_device) == 0
				rc := gemv_exl3_had(d_x, d_trellis, d_suh, d_svh, d_work_x, d_y, i32(nrows),
					i32(k_dim), i32(n_dim), i32(bpw), i32(cb), stream)
				assert rc == 0, 'wave206b wide gemv eager failed rows=${nrows} bpw=${bpw} cb=${cb}: rc=${rc}'
				assert stream_synchronize(stream) == 0

				mut eager_out := []u16{len: n_elems + canary_n}
				assert memcpy_sync(eager_out.data, d_y, u64(eager_out.len) * 2, cuda_memcpy_device_to_host) == 0
				for c in 0 .. canary_n {
					assert eager_out[n_elems + c] == canary_h, 'wave206b wide gemv eager canary corrupted rows=${nrows} bpw=${bpw} cb=${cb} c=${c}'
				}
				mut nonzero := 0
				for i in 0 .. n_elems {
					v := f64(q4gemv_w206b_f16_to_f32(eager_out[i]))
					assert !math.is_nan(v) && !math.is_inf(v, 0), 'wave206b wide gemv non-finite rows=${nrows} bpw=${bpw} cb=${cb} i=${i}'
					if math.abs(v) > 1e-6 {
						nonzero++
					}
				}
				assert nonzero > n_elems / 2, 'wave206b wide gemv mostly zero rows=${nrows} bpw=${bpw} cb=${cb}: nonzero=${nonzero}'
				out_by_rows[ri] = eager_out[..n_elems].clone()

				assert stream_begin_capture(stream) == 0
				rc_cap := gemv_exl3_had(d_x, d_trellis, d_suh, d_svh, d_work_x, d_y, i32(nrows),
					i32(k_dim), i32(n_dim), i32(bpw), i32(cb), stream)
				assert rc_cap == 0, 'wave206b wide gemv graph capture failed rows=${nrows} bpw=${bpw} cb=${cb}: rc=${rc_cap}'
				mut gr := Graph(unsafe { nil })
				mut ex := GraphExec(unsafe { nil })
				assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
				for rep in 0 .. 3 {
					assert memcpy_sync(d_y, h_poison.data, u64(h_poison.len) * 2, cuda_memcpy_host_to_device) == 0
					assert graph_launch(ex, stream) == 0
					assert stream_synchronize(stream) == 0
					mut g_out := []u16{len: n_elems + canary_n}
					assert memcpy_sync(g_out.data, d_y, u64(g_out.len) * 2, cuda_memcpy_device_to_host) == 0
					for c in 0 .. canary_n {
						assert g_out[n_elems + c] == canary_h, 'wave206b wide gemv graph canary corrupted rows=${nrows} bpw=${bpw} cb=${cb} rep=${rep} c=${c}'
					}
					for i in 0 .. n_elems {
						assert g_out[i] == eager_out[i], 'wave206b wide gemv graph mismatch rows=${nrows} bpw=${bpw} cb=${cb} rep=${rep} i=${i}'
					}
				}
				graph_destroy_pair(gr, ex)
			}
			for ri in 1 .. row_cases.len {
				rel := q4gemv_w206b_rel_l2(out_by_rows[ri], out_by_rows[0], n_dim)
				assert rel < 1e-3, 'wave206b wide gemv row0 parity failed rows=${row_cases[ri]} bpw=${bpw} cb=${cb}: rel_l2=${rel}'
			}
		}
	}
}

// --- Shared helpers (ffi_wave236a_gpu_test.v) ---

fn q4gemv_w236a_f32_to_bf16(v f32) u16 {
	bits := math.f32_bits(v)
	rounding := u32(0x7FFF) + ((bits >> 16) & u32(1))
	return u16((bits + rounding) >> 16)
}

fn q4gemv_w236a_bf16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

fn q4gemv_w236a_silu(x f32) f32 {
	return x / (f32(1.0) + f32(math.exp(-f64(x))))
}

fn q4gemv_w236a_rel_l2_bf16(got []u16, want []f32, n int, label string) f64 {
	mut num := f64(0.0)
	mut den := f64(0.0)
	for i in 0 .. n {
		va := f64(q4gemv_w236a_bf16_to_f32(got[i]))
		vb := f64(want[i])
		assert !math.is_nan(va) && !math.is_inf(va, 0), 'wave236a ${label} non-finite at i=${i}: bits=0x${got[i]:04x}'
		d := va - vb
		num += d * d
		den += vb * vb
	}
	if den < 1e-12 {
		return math.sqrt(num)
	}
	return math.sqrt(num / den)
}

// =============================================================================
// BF16 GEMV/SwiGLU & banded EXL3 bit-exact (from ffi_wave236a_gpu_test.v)
// =============================================================================

fn test_wave236a_bf16_gemv_and_gate_up_swiglu_m8_parity_and_graph_replays() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	rows := 8
	k_dim := 1024
	n_dim := 512
	canary_n := 32
	nan_h := u16(0x7E00)
	canary_h := u16(0xCAFE)

	mut h_x := []u16{len: rows * k_dim}
	for r in 0 .. rows {
		for k in 0 .. k_dim {
			v := f32(((r * 131 + k * 17) % 97) - 48) * f32(0.015)
			h_x[r * k_dim + k] = q4gemv_w236a_f32_to_bf16(v)
		}
	}

	mut h_wg := []u16{len: n_dim * k_dim}
	mut h_wu := []u16{len: n_dim * k_dim}
	for n in 0 .. n_dim {
		for k in 0 .. k_dim {
			vg := f32(((n * 73 + k * 29 + 11) % 89) - 44) * f32(0.012)
			vu := f32(((n * 53 + k * 37 + 7) % 83) - 41) * f32(0.012)
			h_wg[n * k_dim + k] = q4gemv_w236a_f32_to_bf16(vg)
			h_wu[n * k_dim + k] = q4gemv_w236a_f32_to_bf16(vu)
		}
	}

	out_n := rows * n_dim
	mut ref_gemv := []f32{len: out_n}
	mut ref_swiglu := []f32{len: out_n}
	for r in 0 .. rows {
		for n in 0 .. n_dim {
			mut acc_g := f32(0.0)
			mut acc_u := f32(0.0)
			x_off := r * k_dim
			w_off := n * k_dim
			for k in 0 .. k_dim {
				xv := q4gemv_w236a_bf16_to_f32(h_x[x_off + k])
				acc_g += xv * q4gemv_w236a_bf16_to_f32(h_wg[w_off + k])
				acc_u += xv * q4gemv_w236a_bf16_to_f32(h_wu[w_off + k])
			}
			ref_gemv[r * n_dim + n] = acc_g
			ref_swiglu[r * n_dim + n] = q4gemv_w236a_silu(acc_g) * acc_u
		}
	}

	d_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
	d_wg := malloc_device(u64(h_wg.len) * 2) or { panic(err) }
	d_wu := malloc_device(u64(h_wu.len) * 2) or { panic(err) }
	d_out := malloc_device(u64(out_n + canary_n) * 2) or { panic(err) }
	defer {
		free_device(d_x)
		free_device(d_wg)
		free_device(d_wu)
		free_device(d_out)
	}

	assert memcpy_async(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_wg, h_wg.data, u64(h_wg.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_wu, h_wu.data, u64(h_wu.len) * 2, cuda_memcpy_host_to_device, stream) == 0

	mut h_poison := []u16{len: out_n + canary_n, init: nan_h}
	for c in 0 .. canary_n {
		h_poison[out_n + c] = canary_h
	}
	mut eager_out := []u16{len: out_n + canary_n}
	mut rep_out := []u16{len: out_n + canary_n}

	// 1. gemv_dense BF16 (M=8, K=1024, N=512)
	assert memcpy_async(d_out, h_poison.data, u64(h_poison.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert gemv_dense(d_x, d_wg, d_out, i32(rows), i32(k_dim), i32(n_dim), 1, stream) == 0
	assert memcpy_async(eager_out.data, d_out, u64(eager_out.len) * 2, cuda_memcpy_device_to_host, stream) == 0
	assert stream_synchronize(stream) == 0

	for c in 0 .. canary_n {
		assert eager_out[out_n + c] == canary_h, 'wave236a gemv_dense eager canary corrupted c=${c}'
	}
	rel_g := q4gemv_w236a_rel_l2_bf16(eager_out, ref_gemv, out_n, 'gemv_dense_bf16')
	assert rel_g < 2e-2, 'wave236a gemv_dense_bf16 rel_l2=${rel_g} >= 2e-2'

	assert stream_begin_capture(stream) == 0
	assert gemv_dense(d_x, d_wg, d_out, i32(rows), i32(k_dim), i32(n_dim), 1, stream) == 0
	mut gr1 := Graph(unsafe { nil })
	mut ex1 := GraphExec(unsafe { nil })
	assert stream_end_capture_and_instantiate(stream, &gr1, &ex1) == 0

	for rep in 0 .. 10 {
		assert memcpy_async(d_out, h_poison.data, u64(h_poison.len) * 2, cuda_memcpy_host_to_device, stream) == 0
		assert graph_launch(ex1, stream) == 0
		assert memcpy_async(rep_out.data, d_out, u64(rep_out.len) * 2, cuda_memcpy_device_to_host, stream) == 0
		assert stream_synchronize(stream) == 0
		for c in 0 .. canary_n {
			assert rep_out[out_n + c] == canary_h, 'wave236a gemv_dense replay ${rep} canary corrupted c=${c}'
		}
		for i in 0 .. out_n {
			assert rep_out[i] == eager_out[i], 'wave236a gemv_dense replay ${rep} mismatch at i=${i}'
		}
	}
	graph_destroy_pair(gr1, ex1)

	// 2. gemv_dense_bf16_gate_up_swiglu (M=8, K=1024, inter_dim=512)
	assert memcpy_async(d_out, h_poison.data, u64(h_poison.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	assert gemv_dense_bf16_gate_up_swiglu(d_x, d_wg, d_wu, d_out, i32(rows), i32(k_dim), i32(n_dim), stream) == 0
	assert memcpy_async(eager_out.data, d_out, u64(eager_out.len) * 2, cuda_memcpy_device_to_host, stream) == 0
	assert stream_synchronize(stream) == 0

	for c in 0 .. canary_n {
		assert eager_out[out_n + c] == canary_h, 'wave236a gate_up_swiglu eager canary corrupted c=${c}'
	}
	rel_s := q4gemv_w236a_rel_l2_bf16(eager_out, ref_swiglu, out_n, 'gate_up_swiglu_bf16')
	assert rel_s < 2e-2, 'wave236a gate_up_swiglu_bf16 rel_l2=${rel_s} >= 2e-2'

	assert stream_begin_capture(stream) == 0
	assert gemv_dense_bf16_gate_up_swiglu(d_x, d_wg, d_wu, d_out, i32(rows), i32(k_dim), i32(n_dim), stream) == 0
	mut gr2 := Graph(unsafe { nil })
	mut ex2 := GraphExec(unsafe { nil })
	assert stream_end_capture_and_instantiate(stream, &gr2, &ex2) == 0

	for rep in 0 .. 10 {
		assert memcpy_async(d_out, h_poison.data, u64(h_poison.len) * 2, cuda_memcpy_host_to_device, stream) == 0
		assert graph_launch(ex2, stream) == 0
		assert memcpy_async(rep_out.data, d_out, u64(rep_out.len) * 2, cuda_memcpy_device_to_host, stream) == 0
		assert stream_synchronize(stream) == 0
		for c in 0 .. canary_n {
			assert rep_out[out_n + c] == canary_h, 'wave236a gate_up_swiglu replay ${rep} canary corrupted c=${c}'
		}
		for i in 0 .. out_n {
			assert rep_out[i] == eager_out[i], 'wave236a gate_up_swiglu replay ${rep} mismatch at i=${i}'
		}
	}
	graph_destroy_pair(gr2, ex2)
}

fn test_wave263a_gemv_exl3_had_banded_bf16_bit_exact() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	defer {
		stream_destroy(stream)
	}

	max_rows := 15
	k_dim := 512
	full_n_dim := 1024
	band0_end := 384
	band1_start := 640
	band1_end := 1024
	out_n_dim := band0_end + (band1_end - band1_start)
	bpw := 4
	cb := 0
	canary_n := 64
	canary_h := u16(0xCAFE)
	nan_h := u16(0x7E00)

	mut h_x_bf16 := []u16{len: max_rows * k_dim}
	for r in 0 .. max_rows {
		for d in 0 .. k_dim {
			v := f32(math.sin(f64(d) * 0.019 + f64(r) * 0.41 + 0.13) * 0.05)
			h_x_bf16[r * k_dim + d] = u16(math.f32_bits(v) >> 16)
		}
	}

	mut h_suh := []u16{len: k_dim}
	mut h_svh := []u16{len: full_n_dim}
	for i in 0 .. k_dim {
		h_suh[i] = if (i & 1) == 0 { u16(0x3C00) } else { u16(0xBC00) }
	}
	for i in 0 .. full_n_dim {
		h_svh[i] = if (i & 2) == 0 { u16(0x3C00) } else { u16(0xBC00) }
	}

	max_u32 := (k_dim / 16) * (full_n_dim / 16) * (8 * bpw)
	mut h_trellis := []u32{len: max_u32}
	mut seed := u32(0x263A0001)
	for i in 0 .. h_trellis.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_trellis[i] = seed
	}

	d_x_bf16 := malloc_device(u64(h_x_bf16.len) * 2) or { panic(err) }
	d_x_f16 := malloc_device(u64(h_x_bf16.len) * 2) or { panic(err) }
	d_work_x := malloc_device(u64(h_x_bf16.len) * 2) or { panic(err) }
	d_suh := malloc_device(u64(k_dim) * 2) or { panic(err) }
	d_svh := malloc_device(u64(full_n_dim) * 2) or { panic(err) }
	d_trellis := malloc_device(u64(h_trellis.len) * 4) or { panic(err) }
	d_y_ref := malloc_device(u64(max_rows * out_n_dim + canary_n) * 2) or { panic(err) }
	d_y_bf16 := malloc_device(u64(max_rows * out_n_dim + canary_n) * 2) or { panic(err) }
	defer {
		free_device(d_x_bf16)
		free_device(d_x_f16)
		free_device(d_work_x)
		free_device(d_suh)
		free_device(d_svh)
		free_device(d_trellis)
		free_device(d_y_ref)
		free_device(d_y_bf16)
	}

	assert memcpy_sync(d_x_bf16, h_x_bf16.data, u64(h_x_bf16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh, h_suh.data, u64(k_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh, h_svh.data, u64(full_n_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_trellis, h_trellis.data, u64(h_trellis.len) * 4, cuda_memcpy_host_to_device) == 0

	for rows in [4, 15] {
		out_n := rows * out_n_dim
		mut h_poison := []u16{len: out_n + canary_n, init: nan_h}
		for c in 0 .. canary_n {
			h_poison[out_n + c] = canary_h
		}

		// Reference: standalone dflash2_cast_bf16_to_f16 + FP16 banded LM head
		assert memcpy_sync(d_y_ref, h_poison.data, u64(h_poison.len) * 2, cuda_memcpy_host_to_device) == 0
		assert dflash2_cast_bf16_to_f16(d_x_bf16, d_x_f16, i32(rows * k_dim), stream) == 0
		gemv_exl3_had_banded(d_x_f16, d_trellis, d_suh, d_svh, d_work_x, d_y_ref,
			i32(rows), i32(k_dim), i32(full_n_dim),
			i32(band0_end), i32(band1_start), i32(band1_end),
			i32(bpw), i32(cb), i32(0), stream) or {
			panic('wave263a ref failed rows=${rows}: ${err}')
		}
		assert stream_synchronize(stream) == 0
		mut ref_y := []u16{len: out_n + canary_n}
		assert memcpy_sync(ref_y.data, d_y_ref, u64(ref_y.len) * 2, cuda_memcpy_device_to_host) == 0

		// Fused BF16-in banded LM head (no standalone cast)
		assert memcpy_sync(d_y_bf16, h_poison.data, u64(h_poison.len) * 2, cuda_memcpy_host_to_device) == 0
		gemv_exl3_had_banded(d_x_bf16, d_trellis, d_suh, d_svh, d_work_x, d_y_bf16,
			i32(rows), i32(k_dim), i32(full_n_dim),
			i32(band0_end), i32(band1_start), i32(band1_end),
			i32(bpw), i32(cb), i32(1), stream) or {
			panic('wave263a bf16 failed rows=${rows}: ${err}')
		}
		assert stream_synchronize(stream) == 0
		mut bf16_y := []u16{len: out_n + canary_n}
		assert memcpy_sync(bf16_y.data, d_y_bf16, u64(bf16_y.len) * 2, cuda_memcpy_device_to_host) == 0

		for c in 0 .. canary_n {
			assert bf16_y[out_n + c] == canary_h, 'wave263a canary corrupted rows=${rows} c=${c}'
		}
		for i in 0 .. out_n {
			assert bf16_y[i] == ref_y[i], 'wave263a bit-exact mismatch rows=${rows} i=${i}: got=0x${bf16_y[i]:04x} ref=0x${ref_y[i]:04x}'
		}

		// 3x bit-exact CUDA graph replays with Law 33 NaN poisoning
		assert stream_begin_capture(stream) == 0
		gemv_exl3_had_banded(d_x_bf16, d_trellis, d_suh, d_svh, d_work_x, d_y_bf16,
			i32(rows), i32(k_dim), i32(full_n_dim),
			i32(band0_end), i32(band1_start), i32(band1_end),
			i32(bpw), i32(cb), i32(1), stream) or {
			panic('wave263a graph capture failed rows=${rows}: ${err}')
		}
		mut gr := Graph(unsafe { nil })
		mut ex := GraphExec(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
		for rep in 0 .. 3 {
			assert memcpy_sync(d_y_bf16, h_poison.data, u64(h_poison.len) * 2, cuda_memcpy_host_to_device) == 0
			assert graph_launch(ex, stream) == 0
			assert stream_synchronize(stream) == 0
			mut rep_y := []u16{len: out_n + canary_n}
			assert memcpy_sync(rep_y.data, d_y_bf16, u64(rep_y.len) * 2, cuda_memcpy_device_to_host) == 0
			for c in 0 .. canary_n {
				assert rep_y[out_n + c] == canary_h, 'wave263a replay=${rep} canary corrupted rows=${rows} c=${c}'
			}
			for i in 0 .. out_n {
				assert rep_y[i] == ref_y[i], 'wave263a replay=${rep} mismatch rows=${rows} i=${i}'
			}
		}
		graph_destroy_pair(gr, ex)
	}
}

// --- Shared RNG helper (ffi_waves40_94_parity_gpu_test.v) ---

struct Q4gemvW95Rng {
mut:
	state u64
}

fn (mut r Q4gemvW95Rng) next_f32() f32 {
	r.state = r.state * 6364136223846793005 + 1442695040888963407
	// Map to [-1.0, 1.0]
	u := u32((r.state >> 33) & 0x7fffffff)
	return (f32(u) / f32(0x7fffffff)) * 2.0 - 1.0
}

// --- Shared helpers (ffi_waves40_94_parity_gpu_test.v) ---

fn q4gemv_w95_f32_to_f16(v f32) u16 {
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

fn q4gemv_w95_f16_to_f32(h u16) f32 {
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

// =============================================================================
// GEMV & EXL3 parity/coherency proofs (from ffi_waves40_94_parity_gpu_test.v)
// =============================================================================

fn test_gpu_gemv_dense_dual_coherency_parity() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }, 'stream_create_non_blocking returned nil'
	defer {
		stream_destroy(stream)
	}

	k_dim := 2560
	n_a := 32
	n_b := 32
	max_rows := 16

	mut rng := Q4gemvW95Rng{ state: u64(0x95c3d0ef11223344) }
	mut h_wa := []u16{len: n_a * k_dim}
	mut h_wa_f := []f32{len: n_a * k_dim}
	for i in 0 .. h_wa.len {
		h_wa[i] = q4gemv_w95_f32_to_f16(rng.next_f32() * 0.1)
		h_wa_f[i] = q4gemv_w95_f16_to_f32(h_wa[i])
	}
	mut h_wb := []u16{len: n_b * k_dim}
	mut h_wb_f := []f32{len: n_b * k_dim}
	for i in 0 .. h_wb.len {
		h_wb[i] = q4gemv_w95_f32_to_f16(rng.next_f32() * 0.1)
		h_wb_f[i] = q4gemv_w95_f16_to_f32(h_wb[i])
	}

	d_x := malloc_device(u64(max_rows * k_dim) * 2) or {
		assert false, '${err}'
		return
	}
	d_wa := malloc_device(u64(h_wa.len) * 2) or {
		assert false, '${err}'
		return
	}
	d_wb := malloc_device(u64(h_wb.len) * 2) or {
		assert false, '${err}'
		return
	}
	d_ya := malloc_device(u64(max_rows * n_a) * 2) or {
		assert false, '${err}'
		return
	}
	d_yb := malloc_device(u64(max_rows * n_b) * 2) or {
		assert false, '${err}'
		return
	}
	defer {
		free_device(d_x)
		free_device(d_wa)
		free_device(d_wb)
		free_device(d_ya)
		free_device(d_yb)
	}

	assert memcpy_sync(d_wa, h_wa.data, u64(h_wa.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_wb, h_wb.data, u64(h_wb.len) * 2, cuda_memcpy_host_to_device) == 0

	// Run 2 back-to-back mutations on the same d_x buffer per row count to verify zero stale __ldg
	test_rows := [1, 4, 8]
	for rows in test_rows {
		for mut_iter in 0 .. 2 {
			mut h_x := []u16{len: rows * k_dim}
			mut h_x_f := []f32{len: rows * k_dim}
			for i in 0 .. h_x.len {
				h_x[i] = q4gemv_w95_f32_to_f16(rng.next_f32() * 0.25)
				h_x_f[i] = q4gemv_w95_f16_to_f32(h_x[i])
			}
			assert memcpy_sync(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device) == 0
			rc := gemv_dense_dual(d_x, d_wa, d_ya, i32(n_a), d_wb, d_yb, i32(n_b), i32(rows), i32(k_dim), stream)
			assert rc == 0, 'gemv_dense_dual failed rows=${rows} iter=${mut_iter}: rc=${rc}'
			assert stream_synchronize(stream) == 0

			mut h_ya := []u16{len: rows * n_a}
			mut h_yb := []u16{len: rows * n_b}
			assert memcpy_sync(h_ya.data, d_ya, u64(h_ya.len) * 2, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(h_yb.data, d_yb, u64(h_yb.len) * 2, cuda_memcpy_device_to_host) == 0

			for r in 0 .. rows {
				for col in 0 .. n_a {
					mut acc := f32(0.0)
					for k in 0 .. k_dim {
						acc += h_x_f[r * k_dim + k] * h_wa_f[col * k_dim + k]
					}
					got := q4gemv_w95_f16_to_f32(h_ya[r * n_a + col])
					assert math.abs(got - acc) < 2e-2, 'gemv_dense_dual y_a mismatch rows=${rows} iter=${mut_iter} r=${r} col=${col}: got=${got} ref=${acc}'
				}
				for col in 0 .. n_b {
					mut acc := f32(0.0)
					for k in 0 .. k_dim {
						acc += h_x_f[r * k_dim + k] * h_wb_f[col * k_dim + k]
					}
					got := q4gemv_w95_f16_to_f32(h_yb[r * n_b + col])
					assert math.abs(got - acc) < 2e-2, 'gemv_dense_dual y_b mismatch rows=${rows} iter=${mut_iter} r=${r} col=${col}: got=${got} ref=${acc}'
				}
			}
		}
	}
}

// Wave 102 proof: es_gemv_exl3_had_dual & es_gemv_exl3_had_qkv_deinterleave rows==1 vs rows==2
// row-0 parity, 5x bit-exact determinism, and canary OOB proof.

fn test_gpu_exl3_qkv_and_dual_row1_parity_and_determinism() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	canary_n := 64
	canary_h := u16(0xBEEF)
	k_dim := 2560
	cb := 2

	// 1. gemv_exl3_had_dual (n_a=512 bpw=3, n_b=512 bpw=4)
	{
		n_a := 512
		n_b := 512
		bpw_a := 3
		bpw_b := 4
		ta_u32 := (k_dim / 16) * (n_a / 16) * (8 * bpw_a)
		tb_u32 := (k_dim / 16) * (n_b / 16) * (8 * bpw_b)
		mut h_x2 := []u16{len: 2 * k_dim}
		mut h_suh := []u16{len: k_dim}
		mut h_svh_a := []u16{len: n_a}
		mut h_svh_b := []u16{len: n_b}
		mut h_ta := []u32{len: ta_u32}
		mut h_tb := []u32{len: tb_u32}
		for i in 0 .. k_dim {
			h_x2[i] = q4gemv_w95_f32_to_f16(f32(math.sin(f64(i) * 0.011 + 0.3) * 0.5))
			h_x2[k_dim + i] = q4gemv_w95_f32_to_f16(f32(math.cos(f64(i) * 0.019) * 0.4))
			h_suh[i] = q4gemv_w95_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		}
		for i in 0 .. n_a {
			h_svh_a[i] = q4gemv_w95_f32_to_f16(f32(0.05 + f64(i % 13) * 0.01))
		}
		for i in 0 .. n_b {
			h_svh_b[i] = q4gemv_w95_f32_to_f16(f32(0.04 + f64(i % 11) * 0.01))
		}
		mut rng := u32(0xCAFEBABE)
		for i in 0 .. ta_u32 {
			rng = rng * u32(1664525) + u32(1013904223)
			h_ta[i] = rng
		}
		for i in 0 .. tb_u32 {
			rng = rng * u32(1664525) + u32(1013904223)
			h_tb[i] = rng
		}
		d_x := malloc_device(u64(2 * k_dim) * 2) or {
			assert false, '${err}'
			return
		}
		d_suh := malloc_device(u64(k_dim) * 2) or {
			assert false, '${err}'
			return
		}
		d_svh_a := malloc_device(u64(n_a) * 2) or {
			assert false, '${err}'
			return
		}
		d_svh_b := malloc_device(u64(n_b) * 2) or {
			assert false, '${err}'
			return
		}
		d_ta := malloc_device(u64(ta_u32) * 4) or {
			assert false, '${err}'
			return
		}
		d_tb := malloc_device(u64(tb_u32) * 4) or {
			assert false, '${err}'
			return
		}
		d_ya1 := malloc_device(u64(n_a + canary_n) * 2) or {
			assert false, '${err}'
			return
		}
		d_yb1 := malloc_device(u64(n_b + canary_n) * 2) or {
			assert false, '${err}'
			return
		}
		d_ya2 := malloc_device(u64(2 * n_a + canary_n) * 2) or {
			assert false, '${err}'
			return
		}
		d_yb2 := malloc_device(u64(2 * n_b + canary_n) * 2) or {
			assert false, '${err}'
			return
		}
		defer {
			free_device(d_x)
			free_device(d_suh)
			free_device(d_svh_a)
			free_device(d_svh_b)
			free_device(d_ta)
			free_device(d_tb)
			free_device(d_ya1)
			free_device(d_yb1)
			free_device(d_ya2)
			free_device(d_yb2)
		}
		assert memcpy_sync(d_x, h_x2.data, u64(2 * k_dim) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_suh, h_suh.data, u64(k_dim) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_svh_a, h_svh_a.data, u64(n_a) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_svh_b, h_svh_b.data, u64(n_b) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_ta, h_ta.data, u64(ta_u32) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_tb, h_tb.data, u64(tb_u32) * 4, cuda_memcpy_host_to_device) == 0
		mut hc1 := []u16{len: n_a + canary_n, init: canary_h}
		mut hc2 := []u16{len: 2 * n_a + canary_n, init: canary_h}
		assert memcpy_sync(d_ya1, hc1.data, u64(hc1.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_yb1, hc1.data, u64(hc1.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_ya2, hc2.data, u64(hc2.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_yb2, hc2.data, u64(hc2.len) * 2, cuda_memcpy_host_to_device) == 0

		assert gemv_exl3_had_dual(d_x, d_ta, d_suh, d_svh_a, d_ya2, n_a, bpw_a, d_tb, d_suh, d_svh_b, d_yb2, n_b, bpw_b, 2, k_dim, cb, Stream{}) == 0
		mut ya2 := []u16{len: 2 * n_a + canary_n}
		mut yb2 := []u16{len: 2 * n_b + canary_n}
		assert memcpy_sync(ya2.data, d_ya2, u64(ya2.len) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(yb2.data, d_yb2, u64(yb2.len) * 2, cuda_memcpy_device_to_host) == 0

		mut first_a := []u16{}
		mut first_b := []u16{}
		for iter in 0 .. 5 {
			assert gemv_exl3_had_dual(d_x, d_ta, d_suh, d_svh_a, d_ya1, n_a, bpw_a, d_tb, d_suh, d_svh_b, d_yb1, n_b, bpw_b, 1, k_dim, cb, Stream{}) == 0
			mut cur_a := []u16{len: n_a + canary_n}
			mut cur_b := []u16{len: n_b + canary_n}
			assert memcpy_sync(cur_a.data, d_ya1, u64(cur_a.len) * 2, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(cur_b.data, d_yb1, u64(cur_b.len) * 2, cuda_memcpy_device_to_host) == 0
			for c in 0 .. canary_n {
				assert cur_a[n_a + c] == canary_h, 'dual ya1 canary corrupted'
				assert cur_b[n_b + c] == canary_h, 'dual yb1 canary corrupted'
			}
			if iter == 0 {
				first_a = cur_a.clone()
				first_b = cur_b.clone()
				for i in 0 .. n_a {
					assert math.abs(f64(q4gemv_w95_f16_to_f32(cur_a[i])) - f64(q4gemv_w95_f16_to_f32(ya2[i]))) <= 0.05
				}
				for i in 0 .. n_b {
					assert math.abs(f64(q4gemv_w95_f16_to_f32(cur_b[i])) - f64(q4gemv_w95_f16_to_f32(yb2[i]))) <= 0.05
				}
			} else {
				for i in 0 .. n_a {
					assert cur_a[i] == first_a[i]
				}
				for i in 0 .. n_b {
					assert cur_b[i] == first_b[i]
				}
			}
		}
	}

	// 2. gemv_exl3_had_qkv_deinterleave (q_n=512, k_n=256, v_n=256, head_dim=128, bpw=3)
	{
		q_n := 512
		k_n := 256
		v_n := 256
		bpw := 3
		head_dim := 128
		tq_u32 := (k_dim / 16) * (q_n / 16) * (8 * bpw)
		tk_u32 := (k_dim / 16) * (k_n / 16) * (8 * bpw)
		mut h_x2 := []u16{len: 2 * k_dim}
		mut h_suh := []u16{len: k_dim}
		mut h_svh_q := []u16{len: q_n}
		mut h_svh_k := []u16{len: k_n}
		mut h_tq := []u32{len: tq_u32}
		mut h_tk := []u32{len: tk_u32}
		for i in 0 .. k_dim {
			h_x2[i] = q4gemv_w95_f32_to_f16(f32(math.sin(f64(i) * 0.009 + 0.1) * 0.5))
			h_x2[k_dim + i] = q4gemv_w95_f32_to_f16(f32(math.cos(f64(i) * 0.015) * 0.4))
			h_suh[i] = q4gemv_w95_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		}
		for i in 0 .. q_n {
			h_svh_q[i] = q4gemv_w95_f32_to_f16(f32(0.05 + f64(i % 13) * 0.01))
		}
		for i in 0 .. k_n {
			h_svh_k[i] = q4gemv_w95_f32_to_f16(f32(0.04 + f64(i % 11) * 0.01))
		}
		mut rng := u32(0xDEADBEEF)
		for i in 0 .. tq_u32 {
			rng = rng * u32(1664525) + u32(1013904223)
			h_tq[i] = rng
		}
		for i in 0 .. tk_u32 {
			rng = rng * u32(1664525) + u32(1013904223)
			h_tk[i] = rng
		}
		d_x := malloc_device(u64(2 * k_dim) * 2) or {
			assert false, '${err}'
			return
		}
		d_suh := malloc_device(u64(k_dim) * 2) or {
			assert false, '${err}'
			return
		}
		d_svh_q := malloc_device(u64(q_n) * 2) or {
			assert false, '${err}'
			return
		}
		d_svh_k := malloc_device(u64(k_n) * 2) or {
			assert false, '${err}'
			return
		}
		d_tq := malloc_device(u64(tq_u32) * 4) or {
			assert false, '${err}'
			return
		}
		d_tk := malloc_device(u64(tk_u32) * 4) or {
			assert false, '${err}'
			return
		}
		q_half := q_n / 2
		d_q1 := malloc_device(u64(q_half + canary_n) * 2) or {
			assert false, '${err}'
			return
		}
		d_g1 := malloc_device(u64(q_half + canary_n) * 2) or {
			assert false, '${err}'
			return
		}
		d_k1 := malloc_device(u64(k_n + canary_n) * 2) or {
			assert false, '${err}'
			return
		}
		d_v1 := malloc_device(u64(v_n + canary_n) * 2) or {
			assert false, '${err}'
			return
		}
		d_q2 := malloc_device(u64(2 * q_half + canary_n) * 2) or {
			assert false, '${err}'
			return
		}
		d_g2 := malloc_device(u64(2 * q_half + canary_n) * 2) or {
			assert false, '${err}'
			return
		}
		d_k2 := malloc_device(u64(2 * k_n + canary_n) * 2) or {
			assert false, '${err}'
			return
		}
		d_v2 := malloc_device(u64(2 * v_n + canary_n) * 2) or {
			assert false, '${err}'
			return
		}
		defer {
			free_device(d_x)
			free_device(d_suh)
			free_device(d_svh_q)
			free_device(d_svh_k)
			free_device(d_tq)
			free_device(d_tk)
			free_device(d_q1)
			free_device(d_g1)
			free_device(d_k1)
			free_device(d_v1)
			free_device(d_q2)
			free_device(d_g2)
			free_device(d_k2)
			free_device(d_v2)
		}
		assert memcpy_sync(d_x, h_x2.data, u64(2 * k_dim) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_suh, h_suh.data, u64(k_dim) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_svh_q, h_svh_q.data, u64(q_n) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_svh_k, h_svh_k.data, u64(k_n) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_tq, h_tq.data, u64(tq_u32) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_tk, h_tk.data, u64(tk_u32) * 4, cuda_memcpy_host_to_device) == 0
		mut hc1 := []u16{len: k_n + canary_n, init: canary_h}
		mut hc2 := []u16{len: 2 * k_n + canary_n, init: canary_h}
		assert memcpy_sync(d_q1, hc1.data, u64(hc1.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_g1, hc1.data, u64(hc1.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_k1, hc1.data, u64(hc1.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_v1, hc1.data, u64(hc1.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_q2, hc2.data, u64(hc2.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_g2, hc2.data, u64(hc2.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_k2, hc2.data, u64(hc2.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_v2, hc2.data, u64(hc2.len) * 2, cuda_memcpy_host_to_device) == 0

		assert gemv_exl3_had_qkv_deinterleave(d_x, d_tq, d_suh, d_svh_q, d_q2, d_g2, q_n, bpw, head_dim, d_tk, d_suh, d_svh_k, d_k2, k_n, bpw, d_tk, d_suh, d_svh_k, d_v2, v_n, bpw, 2, k_dim, cb, Stream{}) == 0
		mut q2 := []u16{len: 2 * q_half + canary_n}
		mut g2 := []u16{len: 2 * q_half + canary_n}
		mut k2 := []u16{len: 2 * k_n + canary_n}
		mut v2 := []u16{len: 2 * v_n + canary_n}
		assert memcpy_sync(q2.data, d_q2, u64(q2.len) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(g2.data, d_g2, u64(g2.len) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(k2.data, d_k2, u64(k2.len) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(v2.data, d_v2, u64(v2.len) * 2, cuda_memcpy_device_to_host) == 0

		mut fq1 := []u16{}
		mut fg1 := []u16{}
		for iter in 0 .. 5 {
			assert gemv_exl3_had_qkv_deinterleave(d_x, d_tq, d_suh, d_svh_q, d_q1, d_g1, q_n, bpw, head_dim, d_tk, d_suh, d_svh_k, d_k1, k_n, bpw, d_tk, d_suh, d_svh_k, d_v1, v_n, bpw, 1, k_dim, cb, Stream{}) == 0
			mut cq1 := []u16{len: q_half + canary_n}
			mut cg1 := []u16{len: q_half + canary_n}
			mut ck1 := []u16{len: k_n + canary_n}
			mut cv1 := []u16{len: v_n + canary_n}
			assert memcpy_sync(cq1.data, d_q1, u64(cq1.len) * 2, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(cg1.data, d_g1, u64(cg1.len) * 2, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(ck1.data, d_k1, u64(ck1.len) * 2, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(cv1.data, d_v1, u64(cv1.len) * 2, cuda_memcpy_device_to_host) == 0
			for c in 0 .. canary_n {
				assert cq1[q_half + c] == canary_h
				assert cg1[q_half + c] == canary_h
				assert ck1[k_n + c] == canary_h
				assert cv1[v_n + c] == canary_h
			}
			if iter == 0 {
				fq1 = cq1.clone()
				fg1 = cg1.clone()
				for i in 0 .. q_half {
					assert math.abs(f64(q4gemv_w95_f16_to_f32(cq1[i])) - f64(q4gemv_w95_f16_to_f32(q2[i]))) <= 0.05
					assert math.abs(f64(q4gemv_w95_f16_to_f32(cg1[i])) - f64(q4gemv_w95_f16_to_f32(g2[i]))) <= 0.05
				}
				for i in 0 .. k_n {
					assert math.abs(f64(q4gemv_w95_f16_to_f32(ck1[i])) - f64(q4gemv_w95_f16_to_f32(k2[i]))) <= 0.05
					assert math.abs(f64(q4gemv_w95_f16_to_f32(cv1[i])) - f64(q4gemv_w95_f16_to_f32(v2[i]))) <= 0.05
				}
			} else {
				for i in 0 .. q_half {
					assert cq1[i] == fq1[i]
					assert cg1[i] == fg1[i]
				}
			}
		}
	}
}

// Wave 101 proof B: es_gemv_exl3_had rows==1 (exl3_gemv_mma_z_had_kernel) vs rows==2 (row 0)
// parity, 5x bit-exact determinism, and canary OOB proof.

fn test_gpu_exl3_had_row1_mma_z_parity_and_determinism() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	cases := [
		[2560, 2560, 3, 2],
		[4096, 2560, 4, 2],
	]
	canary_n := 64
	canary_h := u16(0xBEEF)
	for cs in cases {
		k_dim := cs[0]
		n_dim := cs[1]
		bpw := cs[2]
		cb := cs[3]
		tile_u32 := 8 * bpw
		trellis_u32 := (k_dim / 16) * (n_dim / 16) * tile_u32

		mut h_x2 := []u16{len: 2 * k_dim}
		mut h_suh := []u16{len: k_dim}
		mut h_svh := []u16{len: n_dim}
		mut h_trellis := []u32{len: trellis_u32}
		for i in 0 .. k_dim {
			v := f32(math.sin(f64(i) * 0.013 + 0.2) * 0.5)
			h_x2[i] = q4gemv_w95_f32_to_f16(v)
			h_x2[k_dim + i] = q4gemv_w95_f32_to_f16(f32(math.cos(f64(i) * 0.017) * 0.4))
			h_suh[i] = q4gemv_w95_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		}
		for i in 0 .. n_dim {
			h_svh[i] = q4gemv_w95_f32_to_f16(f32(0.05 + f64(i % 17) * 0.01))
		}
		mut rng := u32(0x12345678 ^ u32(bpw * 997 + k_dim))
		for i in 0 .. trellis_u32 {
			rng = rng * u32(1664525) + u32(1013904223)
			h_trellis[i] = rng
		}

		d_x := malloc_device(u64(2 * k_dim) * 2) or {
			assert false, '${err}'
			return
		}
		d_suh := malloc_device(u64(k_dim) * 2) or {
			assert false, '${err}'
			return
		}
		d_svh := malloc_device(u64(n_dim) * 2) or {
			assert false, '${err}'
			return
		}
		d_trellis := malloc_device(u64(trellis_u32) * 4) or {
			assert false, '${err}'
			return
		}
		d_work := malloc_device(u64(2 * k_dim) * 2) or {
			assert false, '${err}'
			return
		}
		d_y1 := malloc_device(u64(n_dim + canary_n) * 2) or {
			assert false, '${err}'
			return
		}
		d_y2 := malloc_device(u64(2 * n_dim + canary_n) * 2) or {
			assert false, '${err}'
			return
		}
		defer {
			free_device(d_x)
			free_device(d_suh)
			free_device(d_svh)
			free_device(d_trellis)
			free_device(d_work)
			free_device(d_y1)
			free_device(d_y2)
		}
		assert memcpy_sync(d_x, h_x2.data, u64(2 * k_dim) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_suh, h_suh.data, u64(k_dim) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_svh, h_svh.data, u64(n_dim) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_trellis, h_trellis.data, u64(trellis_u32) * 4, cuda_memcpy_host_to_device) == 0

		mut h_canary1 := []u16{len: n_dim + canary_n, init: canary_h}
		mut h_canary2 := []u16{len: 2 * n_dim + canary_n, init: canary_h}
		assert memcpy_sync(d_y1, h_canary1.data, u64(h_canary1.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_y2, h_canary2.data, u64(h_canary2.len) * 2, cuda_memcpy_host_to_device) == 0

		// Reference: rows=2 (row 0)
		rc2 := gemv_exl3_had(d_x, d_trellis, d_suh, d_svh, d_work, d_y2, 2, k_dim, n_dim, bpw, cb, Stream{})
		assert rc2 == 0, 'gemv_exl3_had rows=2 failed: rc=${rc2}'
		mut out_y2 := []u16{len: 2 * n_dim + canary_n}
		assert memcpy_sync(out_y2.data, d_y2, u64(out_y2.len) * 2, cuda_memcpy_device_to_host) == 0
		for c in 0 .. canary_n {
			assert out_y2[2 * n_dim + c] == canary_h, 'gemv_exl3_had rows=2 canary corrupted at ${c}'
		}

		// Candidate: rows=1 (5x determinism + parity vs rows=2 row 0)
		mut first_y1 := []u16{}
		for iter in 0 .. 5 {
			rc1 := gemv_exl3_had(d_x, d_trellis, d_suh, d_svh, d_work, d_y1, 1, k_dim, n_dim, bpw, cb, Stream{})
			assert rc1 == 0, 'gemv_exl3_had rows=1 failed: rc=${rc1}'
			mut cur_y1 := []u16{len: n_dim + canary_n}
			assert memcpy_sync(cur_y1.data, d_y1, u64(cur_y1.len) * 2, cuda_memcpy_device_to_host) == 0
			for c in 0 .. canary_n {
				assert cur_y1[n_dim + c] == canary_h, 'gemv_exl3_had rows=1 canary corrupted at ${c}'
			}
			if iter == 0 {
				first_y1 = cur_y1.clone()
				mut max_err := f64(0.0)
				for i in 0 .. n_dim {
					v1 := f64(q4gemv_w95_f16_to_f32(cur_y1[i]))
					v2 := f64(q4gemv_w95_f16_to_f32(out_y2[i]))
					assert !math.is_nan(v1) && !math.is_inf(v1, 0), 'gemv_exl3_had rows=1 produced NaN/Inf at ${i}'
					err := math.abs(v1 - v2)
					if err > max_err {
						max_err = err
					}
				}
				assert max_err <= 0.05, 'gemv_exl3_had rows=1 vs rows=2 parity failed (k=${k_dim},n=${n_dim},bpw=${bpw}): max_err=${max_err}'
			} else {
				for i in 0 .. n_dim {
					assert cur_y1[i] == first_y1[i], 'gemv_exl3_had rows=1 non-deterministic at iter=${iter} idx=${i}'
				}
			}
		}
	}
}
