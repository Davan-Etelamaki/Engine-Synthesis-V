// Qwen4 narrow GDN outproj b3/b4 loaders, dual QKV z_prerot r6,
// banded r8, and BF16 dense split-K in-kernel GPU verification.
module cuda

import math

// =============================================================================
// Source section: ffi_wave205a_gpu_test.v
// =============================================================================

fn w205a_f32_to_f16(v f32) u16 {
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

fn w205a_f16_to_f32(h u16) f32 {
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

fn test_wave205a_narrow_gdn_out_sk24_and_b3_b4_loaders() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	defer {
		stream_destroy(stream)
	}

	max_rows := 8
	k_dim := 6144
	n_dim := 2560 // blocks_x = 2560 / 128 = 20 (gdn_out shape)
	max_bpw := 4
	canary_n := 64
	canary_h := u16(0xCAFE)
	nan_h := u16(0x7E00)

	mut h_x := []u16{len: max_rows * k_dim}
	for r in 0 .. max_rows {
		for d in 0 .. k_dim {
			v := f32(math.sin(f64(d) * 0.013 + f64(r) * 0.41 + 0.07) * 0.03)
			h_x[r * k_dim + d] = w205a_f32_to_f16(v)
		}
	}

	mut h_suh := []u16{len: k_dim}
	mut h_svh := []u16{len: n_dim}
	for i in 0 .. k_dim {
		h_suh[i] = w205a_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. n_dim {
		h_svh[i] = w205a_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	max_u32 := (k_dim / 16) * (n_dim / 16) * (8 * max_bpw)
	mut h_trellis := []u32{len: max_u32}
	mut seed := u32(0x205A0001)
	for i in 0 .. h_trellis.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_trellis[i] = seed
	}

	d_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
	d_work_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
	d_suh := malloc_device(u64(k_dim) * 2) or { panic(err) }
	d_svh := malloc_device(u64(n_dim) * 2) or { panic(err) }
	d_trellis := malloc_device(u64(h_trellis.len) * 4) or { panic(err) }
	d_y := malloc_device(u64(max_rows * n_dim + canary_n) * 2) or { panic(err) }
	d_ref_y := malloc_device(u64(max_rows * n_dim + canary_n) * 2) or { panic(err) }
	defer {
		free_device(d_x)
		free_device(d_work_x)
		free_device(d_suh)
		free_device(d_svh)
		free_device(d_trellis)
		free_device(d_y)
		free_device(d_ref_y)
	}

	assert memcpy_sync(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh, h_suh.data, u64(k_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh, h_svh.data, u64(n_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_trellis, h_trellis.data, u64(h_trellis.len) * 4, cuda_memcpy_host_to_device) == 0

	for bpw in [3, 4] {
		for cb in [0, 1] {
			// Per-row (rows=1) reference for all max_rows
			mut ref_all := []u16{len: max_rows * n_dim}
			for r in 0 .. max_rows {
				mut h_p1 := []u16{len: n_dim + canary_n, init: nan_h}
				for c in 0 .. canary_n {
					h_p1[n_dim + c] = canary_h
				}
				assert memcpy_sync(d_ref_y, h_p1.data, u64(h_p1.len) * 2, cuda_memcpy_host_to_device) == 0
				x_row_ptr := unsafe { voidptr(&u8(d_x) + r * k_dim * 2) }
				rc_r1 := gemv_exl3_had(
					x_row_ptr, d_trellis, d_suh, d_svh, d_work_x, d_ref_y,
					i32(1), i32(k_dim), i32(n_dim), i32(bpw), i32(cb), stream)
				assert rc_r1 == 0, 'wave205a gdn_out ref row=${r} bpw=${bpw} cb=${cb}: rc=${rc_r1}'
				assert stream_synchronize(stream) == 0
				mut row_out := []u16{len: n_dim + canary_n}
				assert memcpy_sync(row_out.data, d_ref_y, u64(row_out.len) * 2, cuda_memcpy_device_to_host) == 0
				for c in 0 .. canary_n {
					assert row_out[n_dim + c] == canary_h, 'wave205a gdn_out ref canary corrupted row=${r} c=${c}'
				}
				for i in 0 .. n_dim {
					ref_all[r * n_dim + i] = row_out[i]
				}
			}

			for rows in [1, 4, 8] {
				out_n := rows * n_dim
				mut h_poison := []u16{len: out_n + canary_n, init: nan_h}
				for c in 0 .. canary_n {
					h_poison[out_n + c] = canary_h
				}

				// Eager run
				assert memcpy_sync(d_y, h_poison.data, u64(h_poison.len) * 2, cuda_memcpy_host_to_device) == 0
				rc := gemv_exl3_had(
					d_x, d_trellis, d_suh, d_svh, d_work_x, d_y,
					i32(rows), i32(k_dim), i32(n_dim), i32(bpw), i32(cb), stream)
				assert rc == 0, 'wave205a gdn_out eager failed rows=${rows} bpw=${bpw} cb=${cb}: rc=${rc}'
				assert stream_synchronize(stream) == 0

				mut eager_y := []u16{len: out_n + canary_n}
				assert memcpy_sync(eager_y.data, d_y, u64(eager_y.len) * 2, cuda_memcpy_device_to_host) == 0
				for c in 0 .. canary_n {
					assert eager_y[out_n + c] == canary_h, 'wave205a gdn_out eager canary corrupted rows=${rows} bpw=${bpw} cb=${cb} c=${c}'
				}

				mut err_sq := f64(0)
				mut ref_sq := f64(0)
				mut nonzero := 0
				for i in 0 .. out_n {
					a := f64(w205a_f16_to_f32(eager_y[i]))
					b := f64(w205a_f16_to_f32(ref_all[i]))
					assert !math.is_nan(a) && !math.is_inf(a, 0), 'wave205a gdn_out non-finite rows=${rows} bpw=${bpw} cb=${cb} i=${i}'
					if math.abs(a) > 1e-6 {
						nonzero++
					}
					diff := a - b
					err_sq += diff * diff
					ref_sq += b * b
				}
				assert nonzero > out_n / 2, 'wave205a gdn_out mostly zero rows=${rows} bpw=${bpw} cb=${cb}: nonzero=${nonzero}'
				rel_l2 := math.sqrt(err_sq) / (math.sqrt(ref_sq) + 1e-12)
				assert rel_l2 < 1e-3, 'wave205a gdn_out parity failed rows=${rows} bpw=${bpw} cb=${cb}: rel_l2=${rel_l2} >= 1e-3'

				// 3x bit-exact CUDA graph replays
				assert stream_begin_capture(stream) == 0
				rc_cap := gemv_exl3_had(
					d_x, d_trellis, d_suh, d_svh, d_work_x, d_y,
					i32(rows), i32(k_dim), i32(n_dim), i32(bpw), i32(cb), stream)
				assert rc_cap == 0, 'wave205a gdn_out graph capture failed rows=${rows} bpw=${bpw} cb=${cb}: rc=${rc_cap}'
				mut gr := Graph(unsafe { nil })
				mut ex := GraphExec(unsafe { nil })
				assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
				for rep in 0 .. 3 {
					assert memcpy_sync(d_y, h_poison.data, u64(h_poison.len) * 2, cuda_memcpy_host_to_device) == 0
					assert graph_launch(ex, stream) == 0
					assert stream_synchronize(stream) == 0
					mut rep_y := []u16{len: out_n + canary_n}
					assert memcpy_sync(rep_y.data, d_y, u64(rep_y.len) * 2, cuda_memcpy_device_to_host) == 0
					for c in 0 .. canary_n {
						assert rep_y[out_n + c] == canary_h, 'wave205a gdn_out replay=${rep} canary corrupted rows=${rows} bpw=${bpw} cb=${cb} c=${c}'
					}
					for i in 0 .. out_n {
						assert rep_y[i] == eager_y[i], 'wave205a gdn_out replay=${rep} mismatch rows=${rows} bpw=${bpw} cb=${cb} i=${i}'
					}
				}
				graph_destroy_pair(gr, ex)
			}
		}
	}
}

fn test_wave205a_dual_qkv_z_prerot_r6_parity_and_graph_replays() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	defer {
		stream_destroy(stream)
	}

	max_rows := 8
	k_dim := 2560
	n_a := 2560
	n_b := 2560
	max_bpw := 4
	canary_n := 64
	canary_h := u16(0xCAFE)
	nan_h := u16(0x7E00)

	mut h_x := []u16{len: max_rows * k_dim}
	for r in 0 .. max_rows {
		for d in 0 .. k_dim {
			v := f32(math.sin(f64(d) * 0.017 + f64(r) * 0.29 + 0.11) * 0.04)
			h_x[r * k_dim + d] = w205a_f32_to_f16(v)
		}
	}

	mut h_suh_a := []u16{len: k_dim}
	mut h_suh_b := []u16{len: k_dim}
	mut h_svh_a := []u16{len: n_a}
	mut h_svh_b := []u16{len: n_b}
	for i in 0 .. k_dim {
		h_suh_a[i] = w205a_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		h_suh_b[i] = w205a_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. n_a {
		h_svh_a[i] = w205a_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. n_b {
		h_svh_b[i] = w205a_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	max_u32_a := (k_dim / 16) * (n_a / 16) * (8 * max_bpw)
	max_u32_b := (k_dim / 16) * (n_b / 16) * (8 * max_bpw)
	mut h_trellis_a := []u32{len: max_u32_a}
	mut h_trellis_b := []u32{len: max_u32_b}
	mut seed := u32(0x205A0002)
	for i in 0 .. h_trellis_a.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_trellis_a[i] = seed
	}
	for i in 0 .. h_trellis_b.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_trellis_b[i] = seed
	}

	d_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
	d_work_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
	d_suh_a := malloc_device(u64(k_dim) * 2) or { panic(err) }
	d_suh_b := malloc_device(u64(k_dim) * 2) or { panic(err) }
	d_svh_a := malloc_device(u64(n_a) * 2) or { panic(err) }
	d_svh_b := malloc_device(u64(n_b) * 2) or { panic(err) }
	d_trellis_a := malloc_device(u64(h_trellis_a.len) * 4) or { panic(err) }
	d_trellis_b := malloc_device(u64(h_trellis_b.len) * 4) or { panic(err) }
	d_ya := malloc_device(u64(max_rows * n_a + canary_n) * 2) or { panic(err) }
	d_yb := malloc_device(u64(max_rows * n_b + canary_n) * 2) or { panic(err) }
	d_ref_ya := malloc_device(u64(max_rows * n_a + canary_n) * 2) or { panic(err) }
	d_ref_yb := malloc_device(u64(max_rows * n_b + canary_n) * 2) or { panic(err) }
	defer {
		free_device(d_x)
		free_device(d_work_x)
		free_device(d_suh_a)
		free_device(d_suh_b)
		free_device(d_svh_a)
		free_device(d_svh_b)
		free_device(d_trellis_a)
		free_device(d_trellis_b)
		free_device(d_ya)
		free_device(d_yb)
		free_device(d_ref_ya)
		free_device(d_ref_yb)
	}

	assert memcpy_sync(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh_a, h_suh_a.data, u64(k_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh_b, h_suh_b.data, u64(k_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_a, h_svh_a.data, u64(n_a) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_b, h_svh_b.data, u64(n_b) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_trellis_a, h_trellis_a.data, u64(h_trellis_a.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_trellis_b, h_trellis_b.data, u64(h_trellis_b.len) * 4, cuda_memcpy_host_to_device) == 0

	for rows in [1, 4, 8] {
		out_a_n := rows * n_a
		out_b_n := rows * n_b
		mut h_poison_a := []u16{len: out_a_n + canary_n, init: nan_h}
		mut h_poison_b := []u16{len: out_b_n + canary_n, init: nan_h}
		for c in 0 .. canary_n {
			h_poison_a[out_a_n + c] = canary_h
			h_poison_b[out_b_n + c] = canary_h
		}

		for bpw in [3, 4] {
			for cb in [0, 1] {
				// Independent reference calls
				assert memcpy_sync(d_ref_ya, h_poison_a.data, u64(h_poison_a.len) * 2, cuda_memcpy_host_to_device) == 0
				assert memcpy_sync(d_ref_yb, h_poison_b.data, u64(h_poison_b.len) * 2, cuda_memcpy_host_to_device) == 0
				rc_ref_a := gemv_exl3_had(
					d_x, d_trellis_a, d_suh_a, d_svh_a, d_work_x, d_ref_ya,
					i32(rows), i32(k_dim), i32(n_a), i32(bpw), i32(cb), stream)
				assert rc_ref_a == 0, 'wave205a dual ref_a failed rows=${rows} bpw=${bpw} cb=${cb}: rc=${rc_ref_a}'
				rc_ref_b := gemv_exl3_had(
					d_x, d_trellis_b, d_suh_b, d_svh_b, d_work_x, d_ref_yb,
					i32(rows), i32(k_dim), i32(n_b), i32(bpw), i32(cb), stream)
				assert rc_ref_b == 0, 'wave205a dual ref_b failed rows=${rows} bpw=${bpw} cb=${cb}: rc=${rc_ref_b}'
				assert stream_synchronize(stream) == 0

				mut ref_ya := []u16{len: out_a_n + canary_n}
				mut ref_yb := []u16{len: out_b_n + canary_n}
				assert memcpy_sync(ref_ya.data, d_ref_ya, u64(ref_ya.len) * 2, cuda_memcpy_device_to_host) == 0
				assert memcpy_sync(ref_yb.data, d_ref_yb, u64(ref_yb.len) * 2, cuda_memcpy_device_to_host) == 0

				// Eager dual run
				assert memcpy_sync(d_ya, h_poison_a.data, u64(h_poison_a.len) * 2, cuda_memcpy_host_to_device) == 0
				assert memcpy_sync(d_yb, h_poison_b.data, u64(h_poison_b.len) * 2, cuda_memcpy_host_to_device) == 0
				rc_dual := gemv_exl3_had_dual(
					d_x,
					d_trellis_a, d_suh_a, d_svh_a, d_ya, i32(n_a), i32(bpw),
					d_trellis_b, d_suh_b, d_svh_b, d_yb, i32(n_b), i32(bpw),
					i32(rows), i32(k_dim), i32(cb), stream)
				assert rc_dual == 0, 'wave205a dual failed rows=${rows} bpw=${bpw} cb=${cb}: rc=${rc_dual}'
				assert stream_synchronize(stream) == 0

				mut eager_ya := []u16{len: out_a_n + canary_n}
				mut eager_yb := []u16{len: out_b_n + canary_n}
				assert memcpy_sync(eager_ya.data, d_ya, u64(eager_ya.len) * 2, cuda_memcpy_device_to_host) == 0
				assert memcpy_sync(eager_yb.data, d_yb, u64(eager_yb.len) * 2, cuda_memcpy_device_to_host) == 0
				for c in 0 .. canary_n {
					assert eager_ya[out_a_n + c] == canary_h, 'wave205a dual eager_ya canary corrupted rows=${rows} bpw=${bpw} cb=${cb} c=${c}'
					assert eager_yb[out_b_n + c] == canary_h, 'wave205a dual eager_yb canary corrupted rows=${rows} bpw=${bpw} cb=${cb} c=${c}'
				}

				mut err_sq_a := f64(0)
				mut ref_sq_a := f64(0)
				mut nonzero_a := 0
				for i in 0 .. out_a_n {
					a := f64(w205a_f16_to_f32(eager_ya[i]))
					b := f64(w205a_f16_to_f32(ref_ya[i]))
					assert !math.is_nan(a) && !math.is_inf(a, 0), 'wave205a dual non-finite ya rows=${rows} bpw=${bpw} cb=${cb} i=${i}'
					if math.abs(a) > 1e-6 {
						nonzero_a++
					}
					diff := a - b
					err_sq_a += diff * diff
					ref_sq_a += b * b
				}
				assert nonzero_a > out_a_n / 2, 'wave205a dual ya mostly zero rows=${rows} bpw=${bpw} cb=${cb}: nonzero=${nonzero_a}'
				rel_l2_a := math.sqrt(err_sq_a) / (math.sqrt(ref_sq_a) + 1e-12)
				assert rel_l2_a < 1e-3, 'wave205a dual ya parity failed rows=${rows} bpw=${bpw} cb=${cb}: rel_l2=${rel_l2_a} >= 1e-3'

				mut err_sq_b := f64(0)
				mut ref_sq_b := f64(0)
				mut nonzero_b := 0
				for i in 0 .. out_b_n {
					a := f64(w205a_f16_to_f32(eager_yb[i]))
					b := f64(w205a_f16_to_f32(ref_yb[i]))
					assert !math.is_nan(a) && !math.is_inf(a, 0), 'wave205a dual non-finite yb rows=${rows} bpw=${bpw} cb=${cb} i=${i}'
					if math.abs(a) > 1e-6 {
						nonzero_b++
					}
					diff := a - b
					err_sq_b += diff * diff
					ref_sq_b += b * b
				}
				assert nonzero_b > out_b_n / 2, 'wave205a dual yb mostly zero rows=${rows} bpw=${bpw} cb=${cb}: nonzero=${nonzero_b}'
				rel_l2_b := math.sqrt(err_sq_b) / (math.sqrt(ref_sq_b) + 1e-12)
				assert rel_l2_b < 1e-3, 'wave205a dual yb parity failed rows=${rows} bpw=${bpw} cb=${cb}: rel_l2=${rel_l2_b} >= 1e-3'

				// 3x bit-exact CUDA graph replays
				assert stream_begin_capture(stream) == 0
				rc_cap := gemv_exl3_had_dual(
					d_x,
					d_trellis_a, d_suh_a, d_svh_a, d_ya, i32(n_a), i32(bpw),
					d_trellis_b, d_suh_b, d_svh_b, d_yb, i32(n_b), i32(bpw),
					i32(rows), i32(k_dim), i32(cb), stream)
				assert rc_cap == 0, 'wave205a dual graph capture failed rows=${rows} bpw=${bpw} cb=${cb}: rc=${rc_cap}'
				mut gr := Graph(unsafe { nil })
				mut ex := GraphExec(unsafe { nil })
				assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
				for rep in 0 .. 3 {
					assert memcpy_sync(d_ya, h_poison_a.data, u64(h_poison_a.len) * 2, cuda_memcpy_host_to_device) == 0
					assert memcpy_sync(d_yb, h_poison_b.data, u64(h_poison_b.len) * 2, cuda_memcpy_host_to_device) == 0
					assert graph_launch(ex, stream) == 0
					assert stream_synchronize(stream) == 0
					mut rep_ya := []u16{len: out_a_n + canary_n}
					mut rep_yb := []u16{len: out_b_n + canary_n}
					assert memcpy_sync(rep_ya.data, d_ya, u64(rep_ya.len) * 2, cuda_memcpy_device_to_host) == 0
					assert memcpy_sync(rep_yb.data, d_yb, u64(rep_yb.len) * 2, cuda_memcpy_device_to_host) == 0
					for c in 0 .. canary_n {
						assert rep_ya[out_a_n + c] == canary_h, 'wave205a dual replay=${rep} ya canary corrupted rows=${rows} bpw=${bpw} cb=${cb} c=${c}'
						assert rep_yb[out_b_n + c] == canary_h, 'wave205a dual replay=${rep} yb canary corrupted rows=${rows} bpw=${bpw} cb=${cb} c=${c}'
					}
					for i in 0 .. out_a_n {
						assert rep_ya[i] == eager_ya[i], 'wave205a dual replay=${rep} ya mismatch rows=${rows} bpw=${bpw} cb=${cb} i=${i}'
					}
					for i in 0 .. out_b_n {
						assert rep_yb[i] == eager_yb[i], 'wave205a dual replay=${rep} yb mismatch rows=${rows} bpw=${bpw} cb=${cb} i=${i}'
					}
				}
				graph_destroy_pair(gr, ex)
			}
		}
	}
}

// =============================================================================
// Source section: ffi_wave208b_gpu_test.v
// =============================================================================

fn w208b_f32_to_f16(v f32) u16 {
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

fn w208b_f16_to_f32(h u16) f32 {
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

fn test_wave208b_gemv_exl3_had_banded_r8_parity_and_graph_replays() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	defer {
		stream_destroy(stream)
	}

	max_rows := 12
	k_dim := 512
	full_n_dim := 1024
	band0_end := 384
	band1_start := 640
	band1_end := 1024
	out_n_dim := band0_end + (band1_end - band1_start)
	max_bpw := 6
	canary_n := 64
	canary_h := u16(0xCAFE)
	nan_h := u16(0x7E00)

	mut h_x := []u16{len: max_rows * k_dim}
	for r in 0 .. max_rows {
		for d in 0 .. k_dim {
			v := f32(math.sin(f64(d) * 0.017 + f64(r) * 0.37 + 0.11) * 0.04)
			h_x[r * k_dim + d] = w208b_f32_to_f16(v)
		}
	}

	mut h_suh := []u16{len: k_dim}
	mut h_svh := []u16{len: full_n_dim}
	for i in 0 .. k_dim {
		h_suh[i] = w208b_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. full_n_dim {
		h_svh[i] = w208b_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	max_u32 := (k_dim / 16) * (full_n_dim / 16) * (8 * max_bpw)
	mut h_trellis := []u32{len: max_u32}
	mut seed := u32(0x208B0001)
	for i in 0 .. h_trellis.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_trellis[i] = seed
	}

	d_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
	d_work_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
	d_suh := malloc_device(u64(k_dim) * 2) or { panic(err) }
	d_svh := malloc_device(u64(full_n_dim) * 2) or { panic(err) }
	d_trellis := malloc_device(u64(h_trellis.len) * 4) or { panic(err) }
	d_y := malloc_device(u64(max_rows * out_n_dim + canary_n) * 2) or { panic(err) }
	d_ref_y := malloc_device(u64(max_rows * full_n_dim + canary_n) * 2) or { panic(err) }
	defer {
		free_device(d_x)
		free_device(d_work_x)
		free_device(d_suh)
		free_device(d_svh)
		free_device(d_trellis)
		free_device(d_y)
		free_device(d_ref_y)
	}

	assert memcpy_sync(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh, h_suh.data, u64(k_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh, h_svh.data, u64(full_n_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_trellis, h_trellis.data, u64(h_trellis.len) * 4, cuda_memcpy_host_to_device) == 0

	for bpw in [3, 4, 5, 6] {
		for cb in [0, 1] {
			// Build full-width reference per row and extract banded slices
			mut ref_banded := []u16{len: max_rows * out_n_dim}
			for r in 0 .. max_rows {
				mut h_p1 := []u16{len: full_n_dim + canary_n, init: nan_h}
				for c in 0 .. canary_n {
					h_p1[full_n_dim + c] = canary_h
				}
				assert memcpy_sync(d_ref_y, h_p1.data, u64(h_p1.len) * 2, cuda_memcpy_host_to_device) == 0
				x_row_ptr := unsafe { voidptr(&u8(d_x) + r * k_dim * 2) }
				rc_r1 := gemv_exl3_had(
					x_row_ptr, d_trellis, d_suh, d_svh, d_work_x, d_ref_y,
					i32(1), i32(k_dim), i32(full_n_dim), i32(bpw), i32(cb), stream)
				assert rc_r1 == 0, 'wave208b ref row=${r} bpw=${bpw} cb=${cb}: rc=${rc_r1}'
				assert stream_synchronize(stream) == 0
				mut row_out := []u16{len: full_n_dim + canary_n}
				assert memcpy_sync(row_out.data, d_ref_y, u64(row_out.len) * 2, cuda_memcpy_device_to_host) == 0
				for c in 0 .. canary_n {
					assert row_out[full_n_dim + c] == canary_h, 'wave208b ref canary corrupted row=${r} c=${c}'
				}
				for i in 0 .. band0_end {
					ref_banded[r * out_n_dim + i] = row_out[i]
				}
				for i in 0 .. (band1_end - band1_start) {
					ref_banded[r * out_n_dim + band0_end + i] = row_out[band1_start + i]
				}
			}

			for rows in [1, 4, 7, 8, 12] {
				out_n := rows * out_n_dim
				mut h_poison := []u16{len: out_n + canary_n, init: nan_h}
				for c in 0 .. canary_n {
					h_poison[out_n + c] = canary_h
				}

				// Eager run
				assert memcpy_sync(d_y, h_poison.data, u64(h_poison.len) * 2, cuda_memcpy_host_to_device) == 0
				gemv_exl3_had_banded(
					d_x, d_trellis, d_suh, d_svh, d_work_x, d_y,
					i32(rows), i32(k_dim), i32(full_n_dim),
					i32(band0_end), i32(band1_start), i32(band1_end),
					i32(bpw), i32(cb), i32(0), stream) or {
					panic('wave208b eager failed rows=${rows} bpw=${bpw} cb=${cb}: ${err}')
				}
				assert stream_synchronize(stream) == 0

				mut eager_y := []u16{len: out_n + canary_n}
				assert memcpy_sync(eager_y.data, d_y, u64(eager_y.len) * 2, cuda_memcpy_device_to_host) == 0
				for c in 0 .. canary_n {
					assert eager_y[out_n + c] == canary_h, 'wave208b eager canary corrupted rows=${rows} bpw=${bpw} cb=${cb} c=${c}'
				}

				mut err_sq := f64(0)
				mut ref_sq := f64(0)
				mut nonzero := 0
				for i in 0 .. out_n {
					a := f64(w208b_f16_to_f32(eager_y[i]))
					b := f64(w208b_f16_to_f32(ref_banded[i]))
					assert !math.is_nan(a) && !math.is_inf(a, 0), 'wave208b non-finite rows=${rows} bpw=${bpw} cb=${cb} i=${i}'
					if math.abs(a) > 1e-6 {
						nonzero++
					}
					diff := a - b
					err_sq += diff * diff
					ref_sq += b * b
				}
				assert nonzero > out_n / 2, 'wave208b mostly zero rows=${rows} bpw=${bpw} cb=${cb}: nonzero=${nonzero}'
				rel_l2 := math.sqrt(err_sq) / (math.sqrt(ref_sq) + 1e-12)
				assert rel_l2 < 1e-3, 'wave208b parity failed rows=${rows} bpw=${bpw} cb=${cb}: rel_l2=${rel_l2} >= 1e-3'

				// 3x bit-exact CUDA graph replays
				assert stream_begin_capture(stream) == 0
				gemv_exl3_had_banded(
					d_x, d_trellis, d_suh, d_svh, d_work_x, d_y,
					i32(rows), i32(k_dim), i32(full_n_dim),
					i32(band0_end), i32(band1_start), i32(band1_end),
					i32(bpw), i32(cb), i32(0), stream) or {
					panic('wave208b graph capture failed rows=${rows} bpw=${bpw} cb=${cb}: ${err}')
				}
				mut gr := Graph(unsafe { nil })
				mut ex := GraphExec(unsafe { nil })
				assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
				for rep in 0 .. 3 {
					assert memcpy_sync(d_y, h_poison.data, u64(h_poison.len) * 2, cuda_memcpy_host_to_device) == 0
					assert graph_launch(ex, stream) == 0
					assert stream_synchronize(stream) == 0
					mut rep_y := []u16{len: out_n + canary_n}
					assert memcpy_sync(rep_y.data, d_y, u64(rep_y.len) * 2, cuda_memcpy_device_to_host) == 0
					for c in 0 .. canary_n {
						assert rep_y[out_n + c] == canary_h, 'wave208b replay=${rep} canary corrupted rows=${rows} bpw=${bpw} cb=${cb} c=${c}'
					}
					for i in 0 .. out_n {
						assert rep_y[i] == eager_y[i], 'wave208b replay=${rep} mismatch rows=${rows} bpw=${bpw} cb=${cb} i=${i}'
					}
				}
				graph_destroy_pair(gr, ex)
			}
		}
	}
}

// =============================================================================
// Source section: ffi_wave208c_gpu_test.v
// =============================================================================

struct W208cShape {
	k_dim int
	n_dim int
}

fn w208c_f32_to_bf16(v f32) u16 {
	bits := math.f32_bits(v)
	rounding_bias := u32(0x7FFF) + ((bits >> 16) & 1)
	return u16((bits + rounding_bias) >> 16)
}

fn w208c_bf16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

fn w208c_rel_l2_bf16_vs_f32(got []u16, ref_f32 []f32, n int) f64 {
	mut diff_sq := f64(0.0)
	mut ref_sq := f64(0.0)
	for i in 0 .. n {
		g := f64(w208c_bf16_to_f32(got[i]))
		r := f64(ref_f32[i])
		d := g - r
		diff_sq += d * d
		ref_sq += r * r
	}
	return math.sqrt(diff_sq / math.max(ref_sq, 1e-12))
}

fn w208c_run_shape(stream Stream, rows int, k_dim int, n_dim int, seed_init u32) {
	canary_n := 64
	nan_bf16 := u16(0x7FC0)
	canary_bf16 := u16(0xCAFE)
	out_elems := rows * n_dim

	mut seed := seed_init
	mut h_x := []u16{len: rows * k_dim}
	mut h_x_f32 := []f32{len: rows * k_dim}
	for i in 0 .. h_x.len {
		seed = seed * 1664525 + 1013904223
		v := (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.5
		b := w208c_f32_to_bf16(v)
		h_x[i] = b
		h_x_f32[i] = w208c_bf16_to_f32(b)
	}

	mut h_w := []u16{len: n_dim * k_dim}
	mut h_w_f32 := []f32{len: n_dim * k_dim}
	for i in 0 .. h_w.len {
		seed = seed * 1664525 + 1013904223
		v := (f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.05
		b := w208c_f32_to_bf16(v)
		h_w[i] = b
		h_w_f32[i] = w208c_bf16_to_f32(b)
	}

	// CPU FP32 reference: Y[r, n] = sum_k X[r, k] * W[n, k]
	mut h_ref := []f32{len: out_elems}
	for r in 0 .. rows {
		x_off := r * k_dim
		y_off := r * n_dim
		for n in 0 .. n_dim {
			w_off := n * k_dim
			mut acc := f32(0.0)
			for k in 0 .. k_dim {
				acc += h_x_f32[x_off + k] * h_w_f32[w_off + k]
			}
			h_ref[y_off + n] = acc
		}
	}

	d_x := malloc_device(u64(rows * k_dim) * 2) or { panic(err) }
	d_w := malloc_device(u64(n_dim * k_dim) * 2) or { panic(err) }
	d_y := malloc_device(u64(out_elems + canary_n) * 2) or { panic(err) }
	defer {
		free_device(d_x)
		free_device(d_w)
		free_device(d_y)
	}

	assert memcpy_sync(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_w, h_w.data, u64(h_w.len) * 2, cuda_memcpy_host_to_device) == 0

	mut poison_y := []u16{len: out_elems + canary_n, init: nan_bf16}
	for i in out_elems .. poison_y.len {
		poison_y[i] = canary_bf16
	}

	// 1. Direct launch with Law 33 NaN poisoning + trailing canaries
	assert memcpy_sync(d_y, poison_y.data, u64(poison_y.len) * 2, cuda_memcpy_host_to_device) == 0
	assert gemv_dense(d_x, d_w, d_y, i32(rows), i32(k_dim), i32(n_dim), 1, stream) == 0
	assert stream_synchronize(stream) == 0

	mut got_y := []u16{len: out_elems + canary_n}
	assert memcpy_sync(got_y.data, d_y, u64(got_y.len) * 2, cuda_memcpy_device_to_host) == 0

	for i in 0 .. out_elems {
		assert !math.is_nan(f64(w208c_bf16_to_f32(got_y[i])))
	}
	for i in out_elems .. got_y.len {
		assert got_y[i] == canary_bf16
	}

	rel_l2 := w208c_rel_l2_bf16_vs_f32(got_y, h_ref, out_elems)
	assert rel_l2 < 5e-3

	// 2. 3x bit-exact CUDA Graph replays (verifies atomic split-K ticket reset)
	assert stream_begin_capture(stream) == 0
	assert gemv_dense(d_x, d_w, d_y, i32(rows), i32(k_dim), i32(n_dim), 1, stream) == 0
	mut graph := Graph(unsafe { nil })
	mut graph_exec := GraphExec(unsafe { nil })
	assert stream_end_capture_and_instantiate(stream, &graph, &graph_exec) == 0
	defer {
		graph_destroy_pair(graph, graph_exec)
	}

	mut replay_y := []u16{len: out_elems + canary_n}
	for _ in 0 .. 3 {
		assert memcpy_sync(d_y, poison_y.data, u64(poison_y.len) * 2, cuda_memcpy_host_to_device) == 0
		assert graph_launch(graph_exec, stream) == 0
		assert stream_synchronize(stream) == 0
		assert memcpy_sync(replay_y.data, d_y, u64(replay_y.len) * 2, cuda_memcpy_device_to_host) == 0
		for i in 0 .. out_elems {
			assert replay_y[i] == got_y[i]
		}
		for i in out_elems .. replay_y.len {
			assert replay_y[i] == canary_bf16
		}
	}
}

fn test_wave208c_gemv_dense_bf16_splitk_in_kernel_and_rows1() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	defer {
		stream_destroy(stream)
	}

	shapes := [
		W208cShape{
			k_dim: 2048
			n_dim: 512
		},
		W208cShape{
			k_dim: 2048
			n_dim: 6144
		},
		W208cShape{
			k_dim: 6144
			n_dim: 2048
		},
		W208cShape{
			k_dim: 10240
			n_dim: 2048
		},
	]
	row_counts := [1, 2, 4, 8]

	mut case_idx := u32(0)
	for s in shapes {
		for r in row_counts {
			case_idx++
			w208c_run_shape(stream, r, s.k_dim, s.n_dim, u32(0x208C0000) + case_idx * u32(0x101))
		}
	}
}
